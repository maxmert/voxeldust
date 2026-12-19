//! The `ShardIo` seam: the ONLY way simulation code touches the outside world.
//!
//! Landed with SPIKE-0a (the `Transport` half); `Clock`, `Store`, `DetRng`, and
//! `Provisioner` land with task P0.5. Production implementations live in `vd-io-prod`
//! (quinn/tokio/redb); deterministic test implementations live in [`mem`].
//!
//! Design: `docs/design/test_harness.md` §1–§2. The contract corrections that came out
//! of the adversarial review are load-bearing:
//! - `Transport::send` is **enqueue-only**. It can report exactly one synchronous,
//!   testable failure — back-pressure (`SendError::QueueFull`). It does NOT and CANNOT
//!   report whether the peer received anything: QUIC send completion is asynchronous,
//!   so a synchronous success/failure claim would either lie or buffer unboundedly.
//! - Hard delivery failures surface LATER, in-band, as [`Inbound::NodeUnreachable`]
//!   drained on a subsequent tick. The saga's error handling is therefore reachable in
//!   two distinct, separately-tested ways (sync `QueueFull` + async `NodeUnreachable`)
//!   — the structural cure for the old fire-and-forget `try_send` (R9).

pub mod mem;

use serde::{Deserialize, Serialize};
use vd_core::realm_coord::RealmCoord;
use vd_core::{MsgId, NodeId, UniverseTick};

/// Opaque wire payload. Always produced by a `vd-wire` encoder — never hand-rolled
/// bytes (HR1: the closed flow taxonomies are the only byte producers).
///
/// `Arc<[u8]>` (not `Vec<u8>`): a snapshot fanned out to S sessions, or a frame
/// cloned to N mesh peers, is a refcount bump — never an O(payload) copy. The
/// gateway holds ONE body and shares it across every subscriber (SCALE-1).
pub type Bytes = std::sync::Arc<[u8]>;

/// Build [`Bytes`] from any byte container (a `vd-wire` encoder's `Vec<u8>`).
#[must_use]
pub fn bytes(v: Vec<u8>) -> Bytes {
    Bytes::from(v)
}

/// Coarse message class. Used by the transport for prioritization (control/saga ahead
/// of bulk) and by the fault fabric to target faults at a class of traffic. The class
/// also DETERMINES the carrier reliability ([`MsgClass::reliability`]) — the design's
/// channel table is enforced by the type, not by per-call-site choice.
///
/// ⚠️ WIRE-FROZEN, APPEND-ONLY. This enum rides EVERY postcard frame (`ReliableFrame`/`DatagramFrame`) via
/// its implicit variant index AND the R-6d durable outbox key's stable class byte. NEVER reorder or remove a
/// variant, and never add explicit `#[repr]`/discriminants that diverge from declaration order — either would
/// silently shift the on-wire class identity of live traffic and every retained-on-disk outbox row. ADD new
/// variants at the END ONLY. Pinned by `msgclass_wire_discriminant_is_frozen_append_only` (a reorder fails the
/// build), mirroring the `class_to_byte` golden pin (io-prod `outbox.rs`) and the `intershard.rs` append-only
/// arms — the three encodings of `MsgClass` identity must never drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MsgClass {
    /// Reliable control-plane traffic (session lifecycle, subscriptions).
    Control,
    /// Transfer-saga envelopes and acks.
    Saga,
    /// Per-tick world-state snapshots (latest-wins, UNRELIABLE — `connection_plane.md`
    /// channel table: a fresh frame must never head-of-line-block behind a stale one).
    Snapshot,
    /// Player input frames (latest-wins, UNRELIABLE).
    Input,
    /// Liveness / lease / membership traffic.
    Membership,
    /// Ghost LIFECYCLE (`InterShardFlow::Ghost(GhostFlow::Spawn|Despawn)`, `wire/intershard.rs`):
    /// the reliable+acked spawn/despawn of a cross-shard collider ghost. RELIABLE — a dropped
    /// Spawn would strand a never-spawned collider; a dropped Despawn would leak a ghost forever.
    /// (Producer/consumer land at 1d.5b.3b; the variant is UNROUTED until then.)
    GhostReliable,
    /// Ghost POSE FEED (`InterShardFlow::Ghost(GhostFlow::Delta)`): the 20Hz latest-wins kinematic
    /// pose stream that keeps a fed source-ghost a live collider. UNRELIABLE — a fresh ghost pose
    /// must never head-of-line-block behind a stale one (identical contract to `Snapshot`/`Input`).
    /// (Producer/consumer land at 1d.5b.3b; the variant is UNROUTED until then.)
    GhostDelta,
    /// REALM-placement observer feed (`RealmSnapshotDatagram`, D-45(a) realm-unification FA-2c): the
    /// 20Hz latest-wins stream of a shard's authored placements for the moving REALMS it parents (an
    /// orbiting planet/station/ship box), keyed by `RealmId` not `EntityId`. UNRELIABLE — a fresh
    /// realm pose must never head-of-line-block behind a stale one (identical contract to `Snapshot`).
    /// A SEPARATE class from `Snapshot` so the client routes a realm datagram to its own `RealmScene`
    /// consumer (postcard is non-self-describing — the carrier class is the discriminator). UNROUTED
    /// through FA-2b; FA-2c wires the shard emit + gateway forward + client consume.
    RealmSnapshot,
    /// Cross-shard SIGNAL DELTAs (the SL7 `ChildLive` bit + the up-observation lanes): the UNRELIABLE
    /// child→parent latest-wins datagrams (a lost one self-heals on the next cadence/tick) — and, down one
    /// hop, the parent's per-tick told row (`PlacementTold`'s `Told::Row`, ruling B137 Q3), restated whole
    /// each tick by the same rule. A dedicated lane, sent shard→shard directly (never to a gateway).
    /// APPEND-ONLY (see the header).
    SignalDelta,
    /// ★ THE BULK LANE (the voxel foundation, slice 4; SL6 row R-3, owner YES, ruling V6): the
    /// GATEWAY→CLIENT class of the diff lane's chunk rows and manifests
    /// (`vd_wire::channels::BulkMsg::ChunkRows`). The owning realm states its rows to the gateway as
    /// `ShardToGateway::BulkFor` on the Control class; the gateway re-emits the bytes to the named
    /// sessions on THIS class. A shard never sends or receives on it.
    /// RELIABLE and PACED — an edit must never be lost (a dropped row is a vanished placement), and a
    /// city's catch-up must never head-of-line-block the 20 Hz pose datagrams, which ride their own
    /// classes. The carrier class is the decoder's discriminator (postcard is non-self-describing), so
    /// the bulk family needs its own. UNROUTED until slice 9 turns the first producer on. APPENDED
    /// (wire byte 9; outbox key byte 9 pinned separately in io-prod).
    Bulk,
}

/// Carrier reliability: whether a class rides a reliable ordered stream or a
/// best-effort latest-wins datagram. THE binding mapping (`connection_plane.md` §1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reliability {
    /// Reliable ordered delivery (QUIC uni stream): never dropped, never reordered.
    Reliable,
    /// Best-effort latest-wins (QUIC datagram): may be dropped on loss or overflow,
    /// newest supersedes oldest. Dropping is correct by design, not a failure.
    Unreliable,
}

/// Per-send producer-intent marker (R-6d): does this reliable one-shot need to survive a SOURCE process
/// crash? A property of the INDIVIDUAL send, stated at the [`push_flow`](crate::runtime::OutboundBox) site —
/// NEVER inferred from [`MsgClass`] (`Saga`/`GhostReliable` each carry BOTH kinds) and NEVER a match on a
/// shard kind (HR3). Consumed ONLY by the io-prod mesh reliable lane (write-through to the durable outbox +
/// boot replay); every other `Transport` impl (mem/fabric/prod/mock) accepts and IGNORES it, behavior-
/// identical to `Ephemeral`. The `Unreliable` datagram path ignores it unconditionally. Distinct from the
/// per-entity `DurabilityClass` (the Durable-vs-Transient KIND, HR2) and the per-flow `FlowDurabilityClass`
/// (`vd_wire`, the re-drive classifier that decides which sends carry `Retained`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Durability {
    /// RAM retry buffer only; lost on a source crash, re-driven (if at all) by the producer. The default —
    /// every existing reliable flow whose producer re-drives via `scan_deadlines`.
    #[default]
    Ephemeral,
    /// Write-through to the durable outbox before send, replayed on boot. Producer-less reliable one-shots
    /// ONLY (`FlowDurabilityClass::ProducerLessReliable`): `TransientBatch` + `GhostFlow::Despawn` + `GhostFlow::SpawnV2` (slice F).
    Retained,
}

impl MsgClass {
    /// The carrier this class MUST ride. Snapshot/Input are unreliable latest-wins;
    /// everything else is reliable. (`connection_plane.md` channel table.)
    #[must_use]
    pub fn reliability(self) -> Reliability {
        match self {
            MsgClass::Snapshot
            | MsgClass::Input
            | MsgClass::GhostDelta
            | MsgClass::RealmSnapshot
            // The SL7 `ChildLive` bit + the up/down observation cascades are per-tick latest-wins
            // datagrams (a lost beat is bridged by the retain TTL; a lost frame self-heals next
            // tick) — the UNRELIABLE lane, like the ghost pose delta.
            | MsgClass::SignalDelta => Reliability::Unreliable,
            // The bulk lane is reliable: a lost chunk row is a vanished placement (R-3).
            MsgClass::Control
            | MsgClass::Saga
            | MsgClass::Membership
            | MsgClass::GhostReliable
            | MsgClass::Bulk => Reliability::Reliable,
        }
    }
}

/// The only SYNCHRONOUS transport failure: the bounded outbound queue is saturated.
/// The refused payload is RETURNED so the caller can requeue without cloning — a
/// refusal is back-pressure, never a loss (the R9 drop-on-full is unrepresentable).
///
/// Everything else (peer death, link partition, write failure) is asynchronous by
/// nature and surfaces as [`Inbound::NodeUnreachable`] on a later drain.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SendError {
    #[error("outbound queue full (back-pressure); payload returned")]
    QueueFull(Bytes),
    /// ★ THE PEER BOOK'S TRIGGER (D-RLM-6 mechanism C): this process holds NO lane and NO address for
    /// `to` — not a full lane, an absent one. The node runtime keeps the frame and asks the orchestrator
    /// where the peer listens; the answer books it and the next send dials. Only the mesh produces
    /// this; the in-memory fabrics route by id and never do.
    #[error("no lane and no address for the destination; payload returned")]
    UnknownPeer(Bytes),
}

/// Everything a node can observe from the outside world on a tick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inbound {
    /// A delivered peer message.
    Wire {
        from: NodeId,
        class: MsgClass,
        bytes: Bytes,
    },
    /// An asynchronous delivery failure: a previously-accepted `send` could not be
    /// delivered. `undelivered` is the transport-assigned FIFO sequence of that send,
    /// so callers that track their own send count can correlate exactly which message
    /// failed without the transport peeking into opaque payloads.
    NodeUnreachable {
        to: NodeId,
        class: MsgClass,
        undelivered: MsgId,
    },
    /// A LOCAL send was SHED by the transport — refused at THIS node's sender before it
    /// reached the wire, so it says NOTHING about `to`'s liveness (the peer may be alive).
    /// DISTINCT from [`Inbound::NodeUnreachable`] precisely so a liveness tracker never
    /// counts a local shed as evidence a peer is dead (R-4d M3: the false-confirm cure — a
    /// shed routed to `record_unreachable` would trip a destructive re-home of a
    /// live-but-ack-stalled peer). Both causes come from the io-prod mesh's bounded retry
    /// buffer (R-4b). Reliable feedback, like `NodeUnreachable` — never dropped to make
    /// inbox room. `undelivered` obeys the same FIFO-correlation contract as
    /// `NodeUnreachable.undelivered`.
    SendShed {
        to: NodeId,
        class: MsgClass,
        undelivered: MsgId,
        /// Why it was shed — lets a consumer/metric tell a permanent oversize reject from
        /// transient dead-ack-path backpressure without peeking at opaque payloads.
        reason: ShedReason,
    },
    /// THE TRANSPORT'S RELATIONSHIP WITH A PEER ENDED (2026-09-05, the vanished-client wedge). Two
    /// causes, one meaning for a consumer that binds a SESSION to a peer: whatever it held for that
    /// peer's process is over. A consumer that binds durable flows to a NODE (the saga runtime) ignores
    /// it — a restarted shard is the same node, and its at-least-once flows replay to it by design.
    ///
    /// Only the io-prod mesh produces this. The in-memory fabrics route by id, never restart a peer's
    /// process, and never emit it; consumers are proven on a synthesised notice.
    PeerReset { node: NodeId, cause: PeerResetCause },
}

/// Why the transport's relationship with a peer ended (the [`Inbound::PeerReset`] cause). A CLOSED
/// taxonomy, kept in `sim::io` like [`ShedReason`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerResetCause {
    /// The peer dialed in, its accepted connection died, and it cannot be re-dialed (it has no
    /// booked address). Nothing more will ever reach that process.
    ConnectionLost,
    /// The peer's frames now carry a STRICTLY HIGHER process incarnation: a new process speaks for
    /// the same node id. Everything held for the previous process belongs to nobody.
    Reincarnated,
}

/// Why the transport shed a local send (the [`Inbound::SendShed`] cause). A CLOSED taxonomy.
/// Kept in `sim::io` (the seam owns its taxonomy): the io-prod mesh maps its private
/// `AssignReject` onto it, so `AssignReject` never leaks across the crate boundary. Never
/// serialized (`Inbound` is a local runtime enum), so it belongs here, not in `vd-wire`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShedReason {
    /// The framed frame exceeds the stream frame cap — a PERMANENT reject (a partitioner/
    /// budget defect). Retrying is futile; the send can NEVER be delivered as framed.
    Unframable,
    /// The per-lane retry buffer hit its byte ceiling — the ack drain stalled (a dead ack
    /// path; the peer MAY be alive). Producer backpressure, never a retained-frame drop.
    RetryBufferFull,
}

impl Inbound {
    /// The carrier reliability of this inbound event (a `NodeUnreachable`/`SendShed` notice
    /// is reliable control feedback — it must never be dropped to make room).
    #[must_use]
    pub fn reliability(&self) -> Reliability {
        match self {
            Inbound::Wire { class, .. } => class.reliability(),
            // An unreachability notice is a reliable signal regardless of the failed
            // message's class: losing it would strand the sender's error handling.
            Inbound::NodeUnreachable { .. } => Reliability::Reliable,
            // A shed notice is reliable feedback for the same reason (losing it strands the
            // sender's accounting), independent of `ShedReason`.
            Inbound::SendShed { .. } => Reliability::Reliable,
            // A peer reset is the fact a session consumer closes on; dropping it would leave a
            // dead session open until the cluster restarts (the measured wedge).
            Inbound::PeerReset { .. } => Reliability::Reliable,
        }
    }
}

/// Why a bounded inbox dropped a message (counted, never silent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InboxDrop {
    /// An unreliable (Snapshot/Input) message was evicted to bound the queue —
    /// correct by design (latest-wins): a newer frame supersedes it.
    Unreliable,
    /// A RELIABLE message was dropped because the inbox was full of reliable traffic.
    ///
    /// ★ THE CLAIM THAT USED TO BE HERE WAS FALSE, AND IT COST A DAY (corrected 2026-08-29). It read
    /// "the sender's at-least-once redelivery (fabric) or QUIC stream flow-control (mesh) is the
    /// recovery path". On the MESH there is NO recovery path, and the code says so two files away:
    /// `MeshTransport`'s sender replays a lane only when `owes_redelivery()` is true, and that reads
    /// `self.stream.is_none() && !self.retry.is_empty()`. An inbox drop leaves the stream perfectly
    /// HEALTHY, so nothing is owed, the retransmit timer disarms, and the frame is never sent again.
    ///
    /// MEASURED on a live cluster: ONE reliable drop during the gateway's boot, then a contiguity-gap
    /// warning about four hundred times every eight seconds, forever. The receiver correctly refuses
    /// to advance its watermark past a frame it never got, so the two nodes talk past a hole for the
    /// rest of the process's life and a player can never enter the world.
    ///
    /// So on the mesh this variant is UNRECOVERABLE, which is exactly why the mesh must never produce
    /// it: its reliable reader waits for room instead of discarding (QUIC flow control then slows the
    /// sender, and the frame stays safe inside the transport). The fabric tier keeps its own
    /// at-least-once redelivery and may still produce this.
    Reliable,
}

/// A bounded inbound queue with a reliability-aware overflow policy — the deterministic
/// analog of a real node falling behind (TRANSPORT-5). Shared by every in-process
/// transport so the fault model can reproduce inbound overflow.
///
/// Policy on a full push:
/// 1. evict the OLDEST unreliable entry to make room (latest-wins: newest snapshots
///    survive, reliable traffic is never displaced); else
/// 2. if the queue is entirely reliable, drop the INCOMING message — if it is
///    unreliable that is latest-wins; if it is reliable that is the loud overload case.
///
/// The queue therefore never exceeds `capacity`, and reliable messages are dropped
/// ONLY when the inbox is saturated with reliable traffic (genuine overload).
#[derive(Debug)]
pub struct BoundedInbox {
    queue: std::collections::VecDeque<Inbound>,
    capacity: usize,
    dropped_unreliable: u64,
    dropped_reliable: u64,
}

impl BoundedInbox {
    #[must_use]
    pub fn new(capacity: usize) -> BoundedInbox {
        BoundedInbox {
            queue: std::collections::VecDeque::new(),
            capacity: capacity.max(1),
            dropped_unreliable: 0,
            dropped_reliable: 0,
        }
    }

    /// Push one inbound event, applying the overflow policy. Returns the drop that
    /// happened (if any) so the caller can surface a metric.
    pub fn push(&mut self, event: Inbound) -> Option<InboxDrop> {
        if self.queue.len() < self.capacity {
            self.queue.push_back(event);
            return None;
        }
        // Full: try to evict the oldest unreliable entry to admit the newcomer.
        if let Some(idx) = self
            .queue
            .iter()
            .position(|e| e.reliability() == Reliability::Unreliable)
        {
            self.queue.remove(idx);
            self.queue.push_back(event);
            self.dropped_unreliable += 1;
            return Some(InboxDrop::Unreliable);
        }
        // Entirely reliable and full: the incoming message is dropped.
        let drop = match event.reliability() {
            Reliability::Unreliable => InboxDrop::Unreliable,
            Reliability::Reliable => InboxDrop::Reliable,
        };
        match drop {
            InboxDrop::Unreliable => self.dropped_unreliable += 1,
            InboxDrop::Reliable => self.dropped_reliable += 1,
        }
        Some(drop)
    }

    /// Drain everything queued (FIFO).
    pub fn drain(&mut self) -> Vec<Inbound> {
        self.queue.drain(..).collect()
    }

    /// Clear without draining (crash modeling: undrained inbound is wiped).
    pub fn clear(&mut self) -> usize {
        let n = self.queue.len();
        self.queue.clear();
        n
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
    #[must_use]
    pub fn dropped_unreliable(&self) -> u64 {
        self.dropped_unreliable
    }
    #[must_use]
    pub fn dropped_reliable(&self) -> u64 {
        self.dropped_reliable
    }
}

/// The time half of `ShardIo`: simulation code NEVER reads wall clocks (clippy-
/// enforced); it sees time only through this trait. Production: an io-prod
/// implementation disciplined toward the orchestrator's analytic clock (monotonic,
/// never stepped backward). Test: [`mem::VirtualClock`], advanced explicitly by the
/// topology driver — 12,000 ticks run in milliseconds with zero real sleeping.
pub trait Clock {
    /// This node's committed local simulation tick (NOT globally synchronized;
    /// every cross-shard message carries the sender's `source_tick`).
    fn local_tick(&self) -> vd_core::TickId;
    /// This node's view of the analytic universe clock (synced, monotonic).
    fn universe_tick(&self) -> vd_core::UniverseTick;
    /// The persisted universe epoch this node is participating in.
    fn epoch(&self) -> vd_core::EpochId;
}

/// ★ THE ENTROPY SEAM (the weather design WQ8 (a), ruling B131): a source of numbers nobody can predict from the world's
/// facts — the ONE way sim and node code reach randomness that is not a counter hash of a seed (the seed ruling's S3: live
/// state is not seed-derived). Production: the operating system's own random source (`vd_io_prod::entropy::OsEntropy`).
/// Test: [`mem::FixedEntropy`]. Drawn once per planet ever, for its weather epoch, and kept in its realm store.
pub trait Entropy {
    /// One fresh 64-bit draw; `None` when the source cannot answer (the caller waits and says so).
    fn draw_u64(&mut self) -> Option<u64>;
}

/// ★ THE LIFE'S DRAW (D10, ruling PH48; F8-4, ruling PH63; the step 1 plan's §3.60 item 2.1 and §3.93): the one 64-bit
/// number that each life of a process draws from an [`Entropy`] source at its boot, before it mints or adopts anything.
/// Each mint of the life starts from it: a shard's adopt ids, a shard's player ids and a gateway's session ids. So a
/// new life of a process mints no id of an earlier life, except with a chance of about one in 2^64 for each pair of
/// ids. Each later mint of a process (a loose thing's id at a spawn, a block's id) takes the same rule. Production
/// draws it from the operating system's own random source, and a process that cannot draw refuses to boot; a rig states
/// it. Refused as its source: a boot count in a store (a process with no store has none), the universe tick (0 until
/// the first clock sync) and a lease fence (a mint needs no lease, and a fence starts again after a revoke).
///
/// **Example.** The galaxy's shard restarts and draws a new number. The players that log in there after the restart get
/// ids that no player of its first life had.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LifeDraw(pub u64);

/// The message-I/O half of `ShardIo`.
///
/// Contract (enforced by the SPIKE-0a tests against BOTH implementations):
/// 1. `send` never blocks and never performs network I/O on the calling thread.
/// 2. `send` returns `Err(QueueFull)` exactly when the bounded outbound queue is
///    saturated; an accepted send is assigned the next FIFO [`MsgId`].
/// 3. Messages accepted toward one peer WITHIN a single `MsgClass` (a `(peer,class)` lane) are
///    delivered in FIFO order (or surface as `NodeUnreachable`, also in order). **ACROSS classes there
///    is NO ordering guarantee** — the io-prod mesh rides one QUIC stream per `(peer,class)` so a stalled
///    class never head-of-line-blocks another, so every reliable consumer MUST be order-INDEPENDENT
///    across classes (a cross-class ordering dependence must ride the SAME class). CAVEAT: the mem
///    `FaultFabric` still drains one node-wide FIFO across all classes, so a cross-class-order-dependent
///    consumer passes in-process yet reorders on the real mesh — R-5' pins this with a parity test
///    (audit `wf_d0a91a43` H1).
/// 4. `drain_inbound` returns everything delivered since the previous drain, in
///    delivery order, without blocking.
/// 5. A LOCAL send the transport refuses at THIS node's sender (never reached the wire)
///    surfaces as [`Inbound::SendShed`] — NOT [`Inbound::NodeUnreachable`]: a shed is
///    orthogonal to `to`'s liveness (R-4d M3). Async local-failure feedback, like
///    `NodeUnreachable`; a consumer that tracks peer liveness MUST route the two
///    differently (a shed to a metric, an unreachability to the liveness tracker).
///
/// ⚠️ DELIVERY SEMANTICS (R-3' UPDATE, DEFERRED.md D-6): the io-prod `MeshTransport` is now AT-LEAST-ONCE
/// across a connection blip FOR A `(peer,class)` LANE THAT KEEPS CARRYING TRAFFIC (per-lane seq +
/// retry-buffer replay + a receiver contiguity ledger). Two residuals keep the
/// saga-must-not-depend-on-transport-redelivery rule BINDING until R-4'/R-5': (a) an IDLE-after-blip lane's
/// un-acked tail is RETAINED but not re-driven without the R-4' retransmit timer; (b) the receiver dedup
/// ledger is RAM-only, so a receiver restart wipes it. So transport dedup is BEST-EFFORT WITHIN A RECEIVER
/// INCARNATION — durable cross-restart exactly-once is the APPLICATION's job (the redb-persisted
/// `(correlation_id, step_id)` `applied_steps`; the HR2 decode-to-Default ban). The harness `FaultFabric` is
/// unconditionally at-least-once (redelivery-until-acked, surviving a receiver crash) — the STRICTER oracle.
/// Saga forward progress must therefore NOT depend on this trait redelivering a message lost to a peer
/// restart or an idle-after-blip lane — `scan_deadlines` re-drives every saga phase that HAS orchestrator
/// egress. The D-37 re-home ADOPT
/// gained that egress in Slice 2d (a re-homed `Promoting` carries `rehome_target`, so its Timeout
/// re-drives `A::ReHomeAdopt → target` — not `Promote → ctx.dest`), leaving `BatchHandoff::AwaitAdopt`
/// (the dest adopts off the source's envelope) as the ONE remaining producer-less phase (DEFERRED.md
/// D-6 precondition 1), whose owed cure (the same re-solicit-egress pattern, or a sender-side durable
/// outbox) is owed before the redb backend / a real rolling deploy.
pub trait Transport {
    /// Enqueue an outbound message toward `to` with its per-send [`Durability`] (R-6d). `durability` is a
    /// producer-intent hint consumed ONLY by the io-prod mesh reliable lane (a `Retained` producer-less
    /// one-shot is write-through-mirrored to the durable outbox + replayed on boot); every other impl
    /// (mem/fabric/prod/mock) accepts and IGNORES it — behavior-identical to `Ephemeral` — and the
    /// `Unreliable` datagram path ignores it unconditionally. This is the required method.
    fn send_durable(
        &mut self,
        to: NodeId,
        class: MsgClass,
        bytes: Bytes,
        durability: Durability,
    ) -> Result<MsgId, SendError>;

    /// Enqueue with the DEFAULT [`Durability::Ephemeral`] — the common case (every reliable flow whose
    /// producer re-drives it). Only a producer-less one-shot needs [`send_durable`](Transport::send_durable)
    /// with `Retained`; that deliberate exception is enforced by the `durability_class` conformance test, so
    /// the 99% of sends stay a clean 3-arg call (DRY) rather than repeating `Durability::Ephemeral` everywhere.
    fn send(&mut self, to: NodeId, class: MsgClass, bytes: Bytes) -> Result<MsgId, SendError> {
        self.send_durable(to, class, bytes, Durability::Ephemeral)
    }

    /// Drain everything delivered to this node since the last drain.
    fn drain_inbound(&mut self) -> Vec<Inbound>;

    /// This node's identity.
    fn local_id(&self) -> NodeId;

    /// ★ THE PEER BOOK (D-RLM-6 mechanism C): record where `node` listens, so a later send can dial it.
    /// Sixteen octets (IPv4 rides IPv4-mapped) and a port, so this seam names no platform type. The
    /// default is a no-op: every in-memory fabric routes by id and books nothing; the mesh updates its
    /// address book and dials lazily on the next send.
    fn book_peer(&mut self, node: NodeId, ip: [u8; 16], port: u16) {
        let _ = (node, ip, port);
    }
}

/// The persistence half of `ShardIo` (D-6): durable state that survives a process kill-9 — the
/// orchestrator's saga WAL + directory + clock ceiling. Simulation/node code NEVER touches a disk
/// directly (clippy-enforced); durability is seen ONLY through this trait. Production: an io-prod
/// redb-backed impl with an off-tick fsync thread (DEFERRED — the backend redb-vs-sled-vs-custom is a
/// joint investigation). Test: [`mem::MemStore`], a staged/committed two-tier map whose `committed`
/// survives a node rebuild (the harness retains the handle) while `staged` is dropped on a crash —
/// modeling the fsync window the kill-9 cells must crash ACROSS.
///
/// Contract (the durability barrier, asserted by the contract tests):
/// 1. `put`/`delete` STAGE a mutation; neither is durable until `commit`.
/// 2. `commit` makes every staged mutation durable ATOMICALLY (the group-commit fsync point). A crash
///    BEFORE `commit` loses the staged batch; a crash AFTER it keeps the whole batch.
/// 3. `scan(prefix)` returns every COMMITTED `(key, value)` whose key starts with `prefix`, in ascending
///    key order — the rehydrate primitive (one prefix tag per key family); staged writes are invisible.
/// 4. LAST-WRITE-WINS within one fsync window: of several staged `put`/`delete`s at the SAME key before a
///    `commit`, only the last takes effect (a `delete` then `put` nets to the put; a `put` then `delete`
///    nets to the delete). The directory RECONCILE (delete-all-then-put-current in one barrier) relies on
///    this: a still-present record nets to a put, a revoked one to a lone delete (the audit COMP-2 cure).
/// 5. `get(key)` returns the COMMITTED value at exactly `key`, or `None`; staged writes are invisible,
///    exactly as in `scan`. THE VOXEL FOUNDATION (slice 1, 2026-09-07): a chunk's rows are read by their
///    key. A prefix scan over a realm's whole chunk family for one chunk would grow with everything ever
///    built in the realm, which SL9 forbids.
/// 6. `range(from, to, limit)` returns every COMMITTED `(key, value)` with `from <= key < to`, ascending
///    by key, at most `limit` of them; staged writes are invisible. An inverted range (`from >= to`) and
///    a zero `limit` return nothing and never panic. To read on, a caller passes the last key it received
///    plus one trailing zero byte as the next `from` — the smallest key above it.
///
/// OBJECT-SAFE by construction (used as `&mut dyn Store`), so there is NO per-monomorphization region
/// gotcha (HR5); ALL postcard encode/decode lives at the monomorphic call sites, never in the trait body.
pub trait Store {
    /// Stage a durable write of `value` at `key` (overwrites any staged/committed value at the key).
    fn put(&mut self, key: &[u8], value: &Bytes);
    /// Stage a durable delete of `key` (idempotent; a no-op at `commit` if the key is absent).
    fn delete(&mut self, key: &[u8]);
    /// Every COMMITTED `(key, value)` whose key starts with `prefix`, ascending by key.
    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Bytes)>;
    /// The COMMITTED value at exactly `key`, or `None` (contract item 5): the point read.
    fn get(&self, key: &[u8]) -> Option<Bytes>;
    /// Every COMMITTED `(key, value)` with `from <= key < to`, ascending, at most `limit` (contract
    /// item 6): the bounded range read.
    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, Bytes)>;
    /// THE durability barrier: make every staged `put`/`delete` durable atomically (group-commit).
    fn commit(&mut self);
    /// BLOCK until every already-`commit`ted write is durable on disk (fsync'd), not merely submitted.
    /// `commit` is block-on-PRIOR (it stages the current batch to an off-tick writer and returns before
    /// THAT batch's own fsync), so a caller that must not proceed until its LAST commit is durable — RLM
    /// Step 5e's write-ahead-BEFORE-fork (`spawn_realm` must not fork a child until the launch intent is on
    /// disk, else a crash orphans a child with no recoverable record) — calls `flush` after `commit`. The
    /// synchronous MemStore is durable at `commit`, so `flush` is a no-op there; the redb backend parks
    /// until its last submitted batch fsyncs.
    fn flush(&mut self);
}

/// Closed spawn/kill failure taxonomy (thiserror), mirroring [`SendError`]. NO `BadProfile` arm:
/// `profile_for` is infallible for every kind `RealmCoord::profile_kind` produces, so profile selection
/// cannot fail. `UnknownNode`/`AlreadyKilled` are `kill_realm` outcomes; `LaunchFailed`
/// is a REAL `spawn_realm` failure — a process fork/exec or (future) k8s admission that actually failed
/// (RLM Step 5, decision OQ-1). It carries an operator-facing reason and drives the reconciler's
/// exponential backoff (`exec_spinup`, `BACKOFF_CAP`); the in-process `MemSpawner` never produces it (its
/// spawn is infallible), only the real `SpawnCore`/`ProcLaunchBackend` do. Each variant is independently
/// reachable — no dead region (HR5).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpawnError {
    /// `kill_realm` named an id this spawner never minted.
    #[error("unknown realm node: {0}")]
    UnknownNode(NodeId),
    /// `kill_realm` named an id already torn down (F2: never resurrected under the same id).
    #[error("realm node already killed: {0}")]
    AlreadyKilled(NodeId),
    /// `spawn_realm` could not launch the shard (fork/exec / admission failure). The reconciler backs off
    /// and retries; the reserved id/port are NOT reclaimed (F2 monotonicity beats port thrift at dev scale).
    #[error("realm launch failed: {reason}")]
    LaunchFailed { reason: String },
}

/// The sealed spawn/kill port (RLM Step 1). Lives OUTSIDE the sealed shard (HR1): a shard cannot
/// spin up a sibling — only the lifecycle authority (the orchestrator, or the harness twin) holds a
/// `RealmSpawner`. OBJECT-SAFE (used as `&dyn RealmSpawner`), so there is NO per-monomorphization
/// region gotcha (HR5) — like [`Store`]. The real-process impl (Step 5) launches a `vd-shard` and
/// registers a `MeshTransport`; the [`crate::io::mem::MemSpawner`] twin plants a `MemHub` node.
pub trait RealmSpawner {
    /// Spin up `coord` as a sealed shard at `at_tick`, returning its FRESH `NodeId` (F2: monotone,
    /// NEVER reused — a torn-down realm's id is retired forever, so a dead-node latch can never
    /// shadow a new incarnation). The profile is derived from `coord.profile_kind()` (HR3: a
    /// capability config, never a feature match-on-kind).
    fn spawn_realm(&self, coord: &RealmCoord, at_tick: UniverseTick) -> Result<NodeId, SpawnError>;

    /// Tear down a running realm shard by its minted id.
    fn kill_realm(&self, node: NodeId) -> Result<(), SpawnError>;

    /// The nodes this spawner currently believes are LIVE (minted, not yet torn down) — the RLM Step-3
    /// launch-reconcile bridge. The reconciler reads it to distinguish "spawned but not yet leased" (still
    /// live) from "silently died" (fell out of the set), so it neither double-spawns nor leaks; and a
    /// rebuilt orchestrator recognizes its pre-crash pods through it. The mem twin returns its in-process
    /// set; the real k8s launcher lists pods by label (Step 5).
    fn live_nodes(&self) -> std::collections::BTreeSet<NodeId>;

    /// ★ A LIVE REALM MOVED HOUSE (the ruler switch, slice 4): its coordinate is now `coord`, and the
    /// launch record that would re-adopt it under its OLD parent on a restart must say so. The
    /// default is a no-op for a spawner that keeps no launch record (the memory spawner of every
    /// test rig); the process launcher rewrites its persisted intent and its path index.
    /// ★ THE PEER BOOK'S SOURCE OF TRUTH: where a node this spawner launched listens, as sixteen octets
    /// and a port. `None` for a node it never launched, and always `None` for a spawner that keeps no
    /// addresses (the memory spawner of every test rig).
    fn addr_of(&self, node: NodeId) -> Option<([u8; 16], u16)> {
        let _ = node;
        None
    }

    fn reparent_realm(&self, node: NodeId, coord: &RealmCoord) -> Result<(), SpawnError> {
        let _ = (node, coord);
        Ok(())
    }

    /// ★ A NODE THIS LAUNCHER MINTED THAT IS NO LONGER LIVE — RETIRED FOR GOOD (foundation slice 5,
    /// 2026-09-06). Ids are monotone and never reused, so a minted node that is not in the live set
    /// has been torn down, has crashed, or died with the launcher itself; it can never come back.
    ///
    /// This is the launcher's OWN truth about a shard, and the reconcile reads it beside the wire
    /// liveness latch. MEASURED in k3d: a pod restart takes the orchestrator and every shard it
    /// forked down together. The rebuilt orchestrator's durable directory still shows each realm's
    /// head at a shard that no longer exists; nothing is ever sent to a node with no address, so the
    /// latch never confirms it dead, the head stays "running", and every login waits on a peer
    /// locate that no launch record can answer — forever. A node an anchor or a static config
    /// booked (below the mint band) is never retired here; the latch alone judges those.
    fn retired(&self, node: NodeId) -> bool {
        let _ = node;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire(class: MsgClass) -> Inbound {
        Inbound::Wire {
            from: NodeId(1),
            class,
            bytes: vec![0].into(),
        }
    }

    /// A launcher that never says which nodes it minted (a static topology's, say) retires nobody:
    /// the wire liveness latch alone judges its peers.
    struct SilentLauncher;
    impl RealmSpawner for SilentLauncher {
        fn spawn_realm(
            &self,
            _coord: &RealmCoord,
            _at: UniverseTick,
        ) -> Result<NodeId, SpawnError> {
            Err(SpawnError::LaunchFailed {
                reason: "static".into(),
            })
        }
        fn kill_realm(&self, _node: NodeId) -> Result<(), SpawnError> {
            Ok(())
        }
        fn live_nodes(&self) -> std::collections::BTreeSet<NodeId> {
            std::collections::BTreeSet::new()
        }
    }

    #[test]
    fn a_launcher_with_no_mint_band_retires_nobody() {
        use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
        assert!(!SilentLauncher.retired(NodeId(1)));
        assert!(!SilentLauncher.retired(NodeId(1_000)));
        // The stub's own arms, so the launcher shape it stands for is whole: it launches nothing,
        // kills without complaint, and lists nobody.
        let coord = RealmCoord::from_path(RealmPath::from_levels(vec![RealmLevel::new(
            RealmKindTag::System,
            7,
        )]))
        .expect("a one-level path has a leaf");
        assert!(SilentLauncher.spawn_realm(&coord, UniverseTick(1)).is_err());
        assert!(SilentLauncher.kill_realm(NodeId(1)).is_ok());
        assert!(SilentLauncher.live_nodes().is_empty());
    }

    #[test]
    fn msgclass_wire_discriminant_is_frozen_append_only() {
        // MsgClass is wire-frozen: it rides every postcard frame (ReliableFrame/DatagramFrame) via its
        // variant index. Pin each variant's ACTUAL postcard byte so a REORDER or REMOVAL fails the build
        // (postcard encodes a fieldless enum as its 0-based variant index, a single varint byte for 0..=6).
        // NOTE: io-prod `outbox.rs` `class_to_byte` is a SEPARATE, INDEPENDENT mapping (the durable outbox
        // KEY byte), deliberately DECOUPLED from this wire discriminant so a variant REORDER never re-maps
        // on-disk keys. The two currently COINCIDE (both 0..=6 in declaration order) but are NOT required to
        // agree — each is pinned SEPARATELY (this test + io-prod `class_byte_round_trips_for_every_variant`).
        // Do NOT add a cross-crate guard forcing them equal: it would defeat class_to_byte's reorder-immunity.
        let pc = |c: MsgClass| postcard::to_allocvec(&c).expect("MsgClass encodes");
        assert_eq!(pc(MsgClass::Control), vec![0]);
        assert_eq!(pc(MsgClass::Saga), vec![1]);
        assert_eq!(pc(MsgClass::Snapshot), vec![2]);
        assert_eq!(pc(MsgClass::Input), vec![3]);
        assert_eq!(pc(MsgClass::Membership), vec![4]);
        assert_eq!(pc(MsgClass::GhostReliable), vec![5]);
        assert_eq!(pc(MsgClass::GhostDelta), vec![6]);
        assert_eq!(pc(MsgClass::RealmSnapshot), vec![7]);
        assert_eq!(pc(MsgClass::SignalDelta), vec![8]);
        assert_eq!(pc(MsgClass::Bulk), vec![9]);
        // Round-trip closes the loop: the byte decodes back to the same variant.
        for (b, c) in [
            (0u8, MsgClass::Control),
            (1, MsgClass::Saga),
            (2, MsgClass::Snapshot),
            (3, MsgClass::Input),
            (4, MsgClass::Membership),
            (5, MsgClass::GhostReliable),
            (6, MsgClass::GhostDelta),
            (7, MsgClass::RealmSnapshot),
            (8, MsgClass::SignalDelta),
            (9, MsgClass::Bulk),
        ] {
            assert_eq!(
                postcard::from_bytes::<MsgClass>(&[b]).expect("decodes"),
                c,
                "byte {b} must decode to {c:?}"
            );
        }
    }

    #[test]
    fn reliability_maps_the_channel_table() {
        assert_eq!(MsgClass::Snapshot.reliability(), Reliability::Unreliable);
        assert_eq!(MsgClass::Input.reliability(), Reliability::Unreliable);
        assert_eq!(MsgClass::Control.reliability(), Reliability::Reliable);
        assert_eq!(MsgClass::Saga.reliability(), Reliability::Reliable);
        assert_eq!(MsgClass::Membership.reliability(), Reliability::Reliable);
        // 1d.5b.3a: ghost lifecycle is reliable (a lost Spawn/Despawn strands/leaks a collider);
        // the ghost pose feed is unreliable latest-wins (a fresh pose must never HOL-block).
        assert_eq!(MsgClass::GhostReliable.reliability(), Reliability::Reliable);
        assert_eq!(MsgClass::GhostDelta.reliability(), Reliability::Unreliable);
        // FA-2c: the realm-placement observer feed is unreliable latest-wins (like Snapshot).
        assert_eq!(
            MsgClass::RealmSnapshot.reliability(),
            Reliability::Unreliable
        );
        // Slice 4: the bulk lane is reliable — a lost chunk row is a vanished placement.
        assert_eq!(MsgClass::Bulk.reliability(), Reliability::Reliable);
        assert_eq!(MsgClass::SignalDelta.reliability(), Reliability::Unreliable);
        // A NodeUnreachable notice is reliable feedback regardless of failed class.
        assert_eq!(
            Inbound::NodeUnreachable {
                to: NodeId(2),
                class: MsgClass::Input,
                undelivered: MsgId(0),
            }
            .reliability(),
            Reliability::Reliable
        );
        // A SendShed notice is reliable for BOTH shed reasons (constructs each variant,
        // covering the closed ShedReason enum + the new reliability() arm — R-4d M3).
        assert_eq!(
            Inbound::SendShed {
                to: NodeId(2),
                class: MsgClass::Saga,
                undelivered: MsgId(0),
                reason: ShedReason::Unframable,
            }
            .reliability(),
            Reliability::Reliable
        );
        assert_eq!(
            Inbound::SendShed {
                to: NodeId(2),
                class: MsgClass::Saga,
                undelivered: MsgId(0),
                reason: ShedReason::RetryBufferFull,
            }
            .reliability(),
            Reliability::Reliable
        );
        // A peer reset is reliable for BOTH causes (constructs each variant of the closed
        // PeerResetCause enum + the reliability() arm).
        assert_eq!(
            Inbound::PeerReset {
                node: NodeId(2),
                cause: PeerResetCause::ConnectionLost,
            }
            .reliability(),
            Reliability::Reliable
        );
        assert_eq!(
            Inbound::PeerReset {
                node: NodeId(2),
                cause: PeerResetCause::Reincarnated,
            }
            .reliability(),
            Reliability::Reliable
        );
        assert_eq!(
            wire(MsgClass::Snapshot).reliability(),
            Reliability::Unreliable
        );
    }

    #[test]
    fn bounded_inbox_admits_up_to_capacity_in_fifo_order() {
        let mut inbox = BoundedInbox::new(3);
        assert!(inbox.is_empty());
        for class in [MsgClass::Control, MsgClass::Saga, MsgClass::Membership] {
            assert_eq!(inbox.push(wire(class)), None);
        }
        assert_eq!(inbox.len(), 3);
        let drained = inbox.drain();
        assert_eq!(drained.len(), 3);
        assert!(inbox.is_empty());
        assert_eq!(drained[0], wire(MsgClass::Control));
    }

    #[test]
    fn full_inbox_evicts_oldest_unreliable_first() {
        // [snapshot, control, input] full; a new control evicts the OLDEST unreliable
        // (the snapshot), keeping reliable traffic and the newest unreliable.
        let mut inbox = BoundedInbox::new(3);
        inbox.push(wire(MsgClass::Snapshot));
        inbox.push(wire(MsgClass::Control));
        inbox.push(wire(MsgClass::Input));
        assert_eq!(
            inbox.push(wire(MsgClass::Saga)),
            Some(InboxDrop::Unreliable)
        );
        assert_eq!(inbox.dropped_unreliable(), 1);
        let drained = inbox.drain();
        // The first snapshot is gone; order is [control, input, saga].
        assert_eq!(
            drained,
            vec![
                wire(MsgClass::Control),
                wire(MsgClass::Input),
                wire(MsgClass::Saga),
            ]
        );
    }

    #[test]
    fn all_reliable_full_drops_the_newcomer_by_its_class() {
        let mut inbox = BoundedInbox::new(2);
        inbox.push(wire(MsgClass::Control));
        inbox.push(wire(MsgClass::Saga));
        // An incoming UNRELIABLE message can't displace reliable traffic: dropped
        // as latest-wins.
        assert_eq!(
            inbox.push(wire(MsgClass::Snapshot)),
            Some(InboxDrop::Unreliable)
        );
        // An incoming RELIABLE message into an all-reliable full inbox: the loud
        // overload case.
        assert_eq!(
            inbox.push(wire(MsgClass::Control)),
            Some(InboxDrop::Reliable)
        );
        assert_eq!(inbox.dropped_unreliable(), 1);
        assert_eq!(inbox.dropped_reliable(), 1);
        assert_eq!(inbox.len(), 2, "never exceeds capacity");
    }

    #[test]
    fn clear_wipes_without_draining() {
        let mut inbox = BoundedInbox::new(4);
        inbox.push(wire(MsgClass::Control));
        inbox.push(wire(MsgClass::Snapshot));
        assert_eq!(inbox.clear(), 2);
        assert!(inbox.is_empty());
        // Capacity floors at 1 even if constructed with 0.
        let mut tiny = BoundedInbox::new(0);
        assert_eq!(tiny.push(wire(MsgClass::Control)), None);
        assert_eq!(
            tiny.push(wire(MsgClass::Control)),
            Some(InboxDrop::Reliable)
        );
    }

    /// A carrier that routes by node id takes a peer's address and does nothing with it.
    ///
    /// Example: the orchestrator tells a star system's shard where a freshly launched hull listens.
    /// The in-memory fabric of every test rig already reaches every node by its id, so it keeps no
    /// address book: it accepts the sixteen octets and the port and books nothing. Only the real mesh
    /// dials on them. This pins the default body as a no-op, so a carrier that never overrides it
    /// stays silent instead of failing.
    #[test]
    fn a_carrier_that_routes_by_id_accepts_a_peer_address_and_books_nothing() {
        let hub = mem::MemHub::new();
        let mut carrier = hub.register(NodeId(1), 8);
        carrier.book_peer(NodeId(2), [0; 16], 4242);
        // Nothing was queued, nothing was delivered, and the next send still routes by id.
        assert!(carrier.drain_inbound().is_empty());
        let mut peer = hub.register(NodeId(2), 8);
        carrier
            .send(NodeId(2), MsgClass::Control, vec![7].into())
            .expect("accepted");
        hub.pump();
        assert_eq!(peer.drain_inbound().len(), 1);
    }

    /// A launcher that keeps no addresses answers "I do not know" for every node.
    ///
    /// Example: the orchestrator asks its in-process launcher where a star system's shard listens, so
    /// it can pass the address on to a hull that must reach it. The memory launcher of every test rig
    /// plants nodes in a shared fabric and records no address at all, so the honest answer is nothing.
    /// The real process launcher overrides this and answers from its own launch record.
    #[test]
    fn a_launcher_that_keeps_no_addresses_answers_nothing_for_every_node() {
        let spawner = mem::MemSpawner::new(mem::MemHub::new(), NodeId(900), 8);
        assert_eq!(spawner.addr_of(NodeId(900)), None);
        assert_eq!(spawner.addr_of(NodeId(1)), None);
    }
}
