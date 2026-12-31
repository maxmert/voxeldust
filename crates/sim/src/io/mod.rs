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

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::RealmPath;
use vd_core::{MsgId, NodeId, UniverseTick};

/// Opaque wire payload. Always produced by a `vd-wire` encoder — never hand-rolled
/// bytes (HR1: the closed flow taxonomies are the only byte producers).
///
/// `Arc<[u8]>` (not `Vec<u8>`): a snapshot fanned out to S sessions, or a frame
/// cloned to N mesh peers, is a refcount bump — never an O(payload) copy. The
/// gateway holds ONE body and shares it across every subscriber (SCALE-1).
pub type Bytes = std::sync::Arc<[u8]>;

/// One row for a store's commit: its key, and its value, or `None` for a delete.
pub type StoreRow = (Vec<u8>, Option<Bytes>);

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
    /// ★ THE BULK LANE (the voxel foundation, slice 4; SL6 row R-3, owner YES, ruling V6): what a player's program
    /// draws and can wait for. ★ Since F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (n)) it carries the ground:
    /// the gateway sends a client the ground's tiles, the stars and the weather on it
    /// (`vd_wire::channels::ServerControlMsg::{ArtifactPart, StarCatalogue}`), and a shard answers a gateway's wants on
    /// it (`vd_wire::session_flow::ShardToGateway::BulkFor`). A shard never receives on it. Slice 9's rows of placed
    /// blocks come to it too.
    ///
    /// RELIABLE, and each producer asks for room first ([`crate::runtime::OutboundBox::bulk_room`]). So a tile waits
    /// for the line, and no pose and no word of the game waits for a tile. A message on this class and a message on
    /// [`Control`](MsgClass::Control) keep no order between them. The class names the lane alone: both lanes toward a
    /// client carry the same message type.
    ///
    /// **Example.** A player lands over a slow line, and two megabytes of the ground wait. A ship arrives, and the word
    /// that names it is there in the next packets.
    ///
    /// APPENDED (wire byte 9; outbox key byte 9 pinned separately in io-prod).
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
/// crash, or is it worth nothing after the next one of its kind ([`Passing`](Durability::Passing))? A property of the
/// INDIVIDUAL send, stated at the [`push_flow`](crate::runtime::OutboundBox) site —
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
    /// ★ A PASSING WORD (F8-15d, ruling PH83; the step 1 plan's §3.122): the next one of its kind replaces it, and one
    /// that never comes costs nothing but time. Every carrier takes it as [`Ephemeral`](Durability::Ephemeral). Where
    /// too much waits for one peer, the node's staging throws the oldest passing words away before any other reliable
    /// word ([`OutboundStagingCap`](crate::runtime::OutboundStagingCap)).
    ///
    /// **Example.** The gateway says twice a second where each of its nine hundred players looks at a planet. The cable
    /// toward the planet's computer is cut for ten seconds. The oldest views go, and the word that a player stands on
    /// the planet now stays.
    Passing,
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

    /// ★ WHETHER A FRAME OF THIS CLASS IS A PART OF A PICTURE (F8-17c, ruling PH86; the step 1 plan's §3.129): its sender says all
    /// of it anew at the next tick, so a whole tick of it can be left out. A player's input, the pose of a copy and a word of a
    /// child are none: each of them is small, and an input counts once.
    #[must_use]
    pub fn is_a_picture(self) -> bool {
        (self == MsgClass::Snapshot) | (self == MsgClass::RealmSnapshot)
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
    /// live-but-ack-stalled peer). Reliable feedback, like `NodeUnreachable` — never dropped to make
    /// inbox room. `undelivered` obeys the same FIFO-correlation contract as
    /// `NodeUnreachable.undelivered`.
    SendShed {
        to: NodeId,
        class: MsgClass,
        undelivered: MsgId,
        /// Why it was shed.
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
    /// ★ A NOTICE IS TAKEN BACK (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (o)): a link with `node` stands
    /// again after at least one [`NodeUnreachable`](Inbound::NodeUnreachable) named it. So what a liveness tracker
    /// counted against the node counts no more. It says nothing about what the node does. The io-prod mesh says it once
    /// for each such link, and so does the harness's fabric.
    ///
    /// **Example.** Nobody plays, and the gateway's cable is out for 6 s. The orchestrator hears twice that the gateway
    /// is not reached. Then the cable is back, and the gateway has nothing to say. Before this word the orchestrator
    /// kept the two notices until the next login.
    NodeReachable { node: NodeId },
}

/// Why the transport's relationship with a peer ended (the [`Inbound::PeerReset`] cause). A CLOSED
/// taxonomy, kept in `sim::io` like [`ShedReason`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerResetCause {
    /// The link between a client and its gateway ended (F8-15a). That link is the session, so both ends hear this word:
    /// the gateway of its client and the client of its gateway. It comes behind the last frame of the session, and no
    /// word of the session comes after it. A link between two computers of the cluster never says it: it comes back,
    /// and each class goes on where it stopped. What waits for it in the game has a bound
    /// ([`crate::runtime::OutboundStagingCap`]).
    ConnectionLost,
    /// The peer's frames now carry a STRICTLY HIGHER process incarnation: a new process speaks for
    /// the same node id. Everything held for the previous process belongs to nobody.
    Reincarnated,
}

/// Why the transport shed a local send (the [`Inbound::SendShed`] cause). A CLOSED taxonomy.
/// Kept in `sim::io` (the seam owns its taxonomy). Never serialized (`Inbound` is a local
/// runtime enum), so it belongs here, not in `vd-wire`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShedReason {
    /// The framed frame exceeds the stream frame cap — a PERMANENT reject (a partitioner/ budget defect). Retrying is
    /// futile; the send can NEVER be delivered as framed. ★ It is the only cause (F8-15a): where a peer takes its
    /// frames slowly, the transport refuses the next one and hands it back ([`SendError::QueueFull`]), and it sheds
    /// nothing.
    Unframable,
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
            // A notice that is taken back is as reliable as the notice: without it a healthy node stays suspect.
            Inbound::NodeReachable { .. } => Reliability::Reliable,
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
    /// recovery path". On the MESH there is NO recovery path: a lane sends its frames again only where its
    /// LINK ended. An inbox drop leaves the link perfectly HEALTHY, so the frame is never sent again.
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

    /// Drop each message of `node` that nobody drained yet, and say how many they were. A session with that node ended,
    /// and nothing of an ended session may come behind the word of its end (F8-15a).
    pub fn forget(&mut self, node: NodeId) -> usize {
        let before = self.queue.len();
        self.queue.retain(|event| !is_from(event, node));
        before - self.queue.len()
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

/// Whether this is a message that `node` sent.
fn is_from(event: &Inbound, node: NodeId) -> bool {
    matches!(event, Inbound::Wire { from, .. } if *from == node)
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

/// ★ HOW A TRANSPORT STANDS TO ANOTHER NODE (F8-15b, ruling PH83; the step 1 plan's §3.119 item 3 (a)): what the node
/// runtime reads before it asks the orchestrator about a computer that it lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerLink {
    /// A link with it stands, whichever of the two dialed it, and this node waits for no other one.
    Up,
    /// This node has something for it and no link of its own to it. Or no link with it stands, and the transport still
    /// holds something of it: where it listens, or the memory of what it said.
    ///
    /// **Example.** The planet's computer started again at another port and spoke to the star system first, so one link
    /// stands. The star system's own message for the planet still waits for the old port.
    Down,
    /// The transport holds nothing of it.
    Unknown,
}

/// ★ WHAT THE SMALLEST FRAME COUNTS FOR WHILE IT WAITS ([`Transport::waiting`]; F8-16c, ruling PH83; the step 1 plan's §3.126, rule
/// C-5), in bytes: a frame counts its payload and so much more, the most that a frame of the mesh adds on the wire. So where fewer than
/// `n` times this number of bytes wait, fewer than `n` frames wait.
pub const WAITING_FRAME_BYTES: usize = 64;

/// ★ WHAT A FRAME WEIGHS WHILE IT WAITS, wherever it waits: its payload and [`WAITING_FRAME_BYTES`]. Each queue between two computers is
/// bounded by what its frames weigh together, and never by their number (F8-17c, ruling PH86; the step 1 plan's §3.129).
#[must_use]
pub const fn waiting_weight(payload: usize) -> usize {
    payload.saturating_add(WAITING_FRAME_BYTES)
}

/// The message-I/O half of `ShardIo`.
///
/// Contract (enforced by the SPIKE-0a tests against BOTH implementations):
/// 1. `send` never blocks and never performs network I/O on the calling thread.
/// 2. `send` returns `Err(QueueFull)` exactly when the bounded outbound queue is
///    saturated; an accepted send is assigned the next FIFO [`MsgId`].
/// 3. Messages accepted toward one peer WITHIN a single `MsgClass` (a `(peer,class)` lane) are delivered in FIFO
///    order (or surface as `NodeUnreachable`, also in order). **ACROSS classes there is NO ordering guarantee**: the
///    io-prod mesh gives each `(peer,class)` its own queue, its own task and its own QUIC stream (F8-15a), so a slow
///    class never blocks another. So every reliable consumer MUST be order-INDEPENDENT across classes; an order that
///    two messages need rides ONE class. The harness's `FaultFabric` delivers more than that by default (one order for
///    all classes of a node), so a consumer that breaks this rule can pass there. A run with `VD_FABRIC_LANES=1` gives
///    each scenario the contract alone, and the consumer fails (audit `wf_d0a91a43` H1, closed by F8-15a).
/// 4. `drain_inbound` returns everything delivered since the previous drain, in
///    delivery order, without blocking.
/// 5. A LOCAL send the transport refuses at THIS node's sender (never reached the wire)
///    surfaces as [`Inbound::SendShed`] — NOT [`Inbound::NodeUnreachable`]: a shed is
///    orthogonal to `to`'s liveness (R-4d M3). Async local-failure feedback, like
///    `NodeUnreachable`; a consumer that tracks peer liveness MUST route the two
///    differently (a shed to a metric, an unreachability to the liveness tracker).
/// 6. A reliable frame that [`waiting`](Transport::waiting) counts no more was TAKEN BY THE PEER: the peer's next `drain_inbound` gives
///    it, or gave it already, or the peer's process died. The clock that a lease is read on rests on it
///    ([`LeaseClock`](crate::runtime::LeaseClock); the physics track's F8-16c). So a transport acknowledges a frame behind the moment
///    at which it lies where a drain finds it, and never before.
///
/// ⚠️ DELIVERY SEMANTICS (F8-15a; DEFERRED.md D-6). Between two COMPUTERS the io-prod `MeshTransport` delivers each
/// reliable message at least once while both processes live, however often and however long the link between them is
/// cut, and the receiver drops each copy. Between a CLIENT and its GATEWAY it delivers in order while their link
/// stands; the end of that link is the end of the session, and both sides hear it ([`PeerResetCause::ConnectionLost`]).
/// One residual keeps the saga-must-not-depend-on-transport-redelivery rule BINDING: what a receiver took is remembered
/// in RAM alone, so a receiver restart wipes it, and a message that its last life took but did not apply does not come
/// again. So durable cross-restart exactly-once is the APPLICATION's job (the redb-persisted
/// `(correlation_id, step_id)` `applied_steps`; the HR2 decode-to-Default ban). The harness `FaultFabric` is
/// unconditionally at-least-once (redelivery-until-acked, surviving a receiver crash) — the STRICTER oracle. Saga
/// forward progress must therefore NOT depend on this trait redelivering a message lost to a peer restart —
/// `scan_deadlines` re-drives every saga phase that HAS orchestrator egress. The D-37 re-home ADOPT gained that egress
/// in Slice 2d (a re-homed `Promoting` carries `rehome_target`, so its Timeout re-drives `A::ReHomeAdopt → target` —
/// not `Promote → ctx.dest`), leaving `BatchHandoff::AwaitAdopt` (the dest adopts off the source's envelope) as the ONE
/// remaining producer-less phase (DEFERRED.md D-6 precondition 1), whose owed cure (the same re-solicit-egress pattern,
/// or a sender-side durable outbox) is owed before the redb backend / a real rolling deploy.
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
    ///
    /// ★ WHAT A PROGRAM SAYS BETWEEN TWO OF THESE CALLS IS ONE TICK OF IT (F8-17c, ruling PH86; the step 1 plan's §3.129). A
    /// line that cannot carry each tick's pictures leaves those of whole ticks out ([`MsgClass::is_a_picture`]). So a
    /// program that says pictures calls this once in each tick, as each program of the game does.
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

    /// ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (a)): how this transport stands to `node` now. The
    /// default is that of a transport with no links: nobody is ever lost.
    fn peer_link(&self, node: NodeId) -> PeerLink {
        let _ = node;
        PeerLink::Up
    }

    /// ★ F8-15b: each computer with which a link ended since the last call, once, whichever of the two dialed it. It
    /// says nothing about the computer: it can live, and another link with it can stand
    /// ([`peer_link`](Transport::peer_link)). A client's link is its session, so its end comes as
    /// [`Inbound::PeerReset`].
    fn take_lost_links(&mut self) -> Vec<NodeId> {
        Vec::new()
    }

    /// ★ F8-15b (the step 1 plan's §3.119 item 3 (c)): the process of `node` ended for good, by the certain word of the
    /// one that started it. The transport drops what it holds of the node: where it listens, what it is owed, and the
    /// memory of what it said. A connection over which the node spoke is not cut, so its last words still come.
    ///
    /// **Example.** A ship's computer ended. The gateway forgets its address, the words that it never took and their
    /// rows on the disk, and it dials that computer no more.
    fn forget_peer(&mut self, node: NodeId) {
        let _ = node;
    }

    /// ★ F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (n)): how many bytes this transport holds for `to` on
    /// `class`, taken from the game and not acknowledged yet. Each frame counts its payload and [`WAITING_FRAME_BYTES`].
    /// The node runtime reads it for the [`Bulk`](MsgClass::Bulk) lane at each flush, (F8-15e) for the words of a client
    /// that was told a whole picture, and (F8-16c) for the words of the clock. The default is that of a transport that
    /// delivers at once.
    ///
    /// **Example.** A player lands over a line of 10 Mbit a second. Two megabytes of tiles wait in the lane, so the
    /// gateway adds half a megabyte at this beat and no more.
    fn waiting(&self, to: NodeId, class: MsgClass) -> usize {
        let _ = (to, class);
        0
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
    /// THAT batch's own fsync), so a caller that must not proceed until its LAST commit is durable (a realm's
    /// boot, before it reads its rows) calls `flush` after `commit`. The
    /// synchronous MemStore is durable at `commit`, so `flush` is a no-op there; the redb backend parks
    /// until its last submitted batch fsyncs. ★ F8-14b: the realm launcher does not call it: it starts a process at the
    /// tick at which the disk has the process's record, and it never waits.
    fn flush(&mut self);
}

/// Closed spawn/kill failure taxonomy (thiserror), mirroring [`SendError`]. NO `BadProfile` arm:
/// `profile_for` is infallible for every kind `RealmCoord::profile_kind` produces, so profile selection
/// cannot fail. `UnknownNode`/`AlreadyKilled` are `kill_realm` outcomes; `LaunchFailed`
/// is an ORDER that the launcher cannot take (its band of ports is exhausted). It carries an operator-facing reason and
/// drives the reconciler's exponential backoff (`exec_spinup`, `BACKOFF_CAP`); the in-process `MemSpawner` never
/// produces it. ★ F8-14b: a start whose process does not come up is no error of the order: it is the word of the node's
/// end ([`RealmSpawner::take_ended`]). Each variant is independently reachable — no dead region (HR5).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpawnError {
    /// `kill_realm` named an id this spawner never minted.
    #[error("unknown realm node: {0}")]
    UnknownNode(NodeId),
    /// `kill_realm` named an id already torn down (F2: never resurrected under the same id).
    #[error("realm node already killed: {0}")]
    AlreadyKilled(NodeId),
    /// `spawn_realm` could not take the order (no port is left in the band). The reconciler backs off and retries.
    #[error("realm launch failed: {reason}")]
    LaunchFailed { reason: String },
}

/// ★ F8-14b (ruling PH83; the step 1 plan's §3.116 item 3 (a)): THE WORD OF AN END: a node whose process ended, or never
/// started. Certain: the node never runs again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndedNode {
    /// The node.
    pub node: NodeId,
    /// Why, for the log line.
    pub reason: String,
}

/// The sealed spawn/kill port (RLM Step 1). Lives OUTSIDE the sealed shard (HR1): a shard cannot
/// spin up a sibling — only the lifecycle authority (the orchestrator, or the harness twin) holds a
/// `RealmSpawner`. OBJECT-SAFE (used as `&dyn RealmSpawner`), so there is NO per-monomorphization
/// region gotcha (HR5) — like [`Store`]. The real-process impl (Step 5) launches a `vd-shard` and
/// registers a `MeshTransport`; the [`crate::io::mem::MemSpawner`] twin plants a `MemHub` node.
///
/// ★ F8-14b (ruling PH83; the step 1 plan's §3.116 item 3 (a)): THE TICK GIVES ORDERS AND READS WORDS. A start and a stop
/// are orders: the calls return at once and hold nothing. A node lives here from its order until its process ENDED, and
/// [`take_ended`](RealmSpawner::take_ended) names each end once. So a caller never asks "does it still live", and no
/// late or missing answer is taken for an end.
///
/// **Example.** The planet's computer needs 11 seconds to close its store. The realm manager orders its stop and goes on
/// at once; 11 seconds later the word comes, and only then a new computer of the planet can start.
pub trait RealmSpawner {
    /// AN ORDER: spin up `coord` as a sealed shard at `at_tick`. Returns its FRESH `NodeId` at once (F2: monotone,
    /// NEVER reused — a torn-down realm's id is retired forever, so a dead-node latch can never
    /// shadow a new incarnation). The profile is derived from `coord.profile_kind()` (HR3: a
    /// capability config, never a feature match-on-kind). A start that fails is a word of its end.
    fn spawn_realm(&self, coord: &RealmCoord, at_tick: UniverseTick) -> Result<NodeId, SpawnError>;

    /// AN ORDER: end a launched shard by its minted id. The node leaves [`live_nodes`](RealmSpawner::live_nodes) at
    /// once, and it retires with the word of its end.
    fn kill_realm(&self, node: NodeId) -> Result<(), SpawnError>;

    /// The nodes of this launcher that run or start: each one from its order until its stop is ordered or the word of
    /// its end is taken. It reads the launcher's memory alone and asks no process. A rebuilt orchestrator recognizes its
    /// pre-crash shards through it.
    fn live_nodes(&self) -> std::collections::BTreeSet<NodeId>;

    /// ★ F8-14b: THE WORDS: each node whose process ended since the last call, once. This call, and nothing else, makes
    /// [`retired`](RealmSpawner::retired) true for them. Empty for a launcher that launches nothing.
    fn take_ended(&self) -> Vec<EndedNode> {
        Vec::new()
    }

    /// ★ F8-14b: the end of the tick's orders: the launcher gives its work of this tick to what runs beside the tick (its
    /// store's writer, its processes). Called once at each tick. Nothing for a launcher whose orders act at once.
    ///
    /// ★ It returns the rows of the launcher's own records that this tick changed (the step 1 plan's §3.116 item 8). The
    /// caller puts them into the tick's one commit of the orchestrator's own store, so the records stand on two disks,
    /// and a lost one gives up no shard. Empty for a launcher that keeps no record.
    fn send_orders(&self) -> Vec<StoreRow> {
        Vec::new()
    }

    /// ★ THE PEER BOOK'S SOURCE OF TRUTH: where a node this spawner launched listens, as sixteen octets
    /// and a port. `None` for a node it never launched, and always `None` for a spawner that keeps no
    /// addresses (the memory spawner of every test rig).
    fn addr_of(&self, node: NodeId) -> Option<([u8; 16], u16)> {
        let _ = node;
        None
    }

    /// ★ THE PATH THAT A NODE'S LAUNCH RECORD NAMES (F8-14a; ruling PH83; the step 1 plan's §3.115 item 3 (a)): the
    /// lineage of the one realm that this launcher started the node for. It is exact by node, and a move of the realm
    /// writes it again ([`RealmSpawner::move_realms`]). A node whose stop is ordered keeps its record until the word of
    /// its end (F8-14b). `None` for a node with no record here (an anchor, a static peer,
    /// a node that ended), and always `None` for a launcher that keeps no record.
    fn path_of(&self, node: NodeId) -> Option<RealmPath> {
        let _ = node;
        None
    }

    /// ★ F8-14a (the step 1 plan's §3.115 item 3 (c)): each path of `realm` that a launch record names: the part of a
    /// live node's path that ends at `realm`. The caller asks only about a realm that can move (a realm with an exterior
    /// key). Empty for a launcher that keeps no record.
    fn paths_of(&self, realm: RealmId) -> BTreeSet<RealmPath> {
        let _ = realm;
        BTreeSet::new()
    }

    /// ★ REALMS MOVED (F8-14a; the step 1 plan's §3.115 item 3 (c)): each launch record whose path runs through a realm of
    /// `landed` names the new place from now on ([`RealmPath::moved`]), so a new orchestrator adopts each shard under its
    /// true parent. Nothing for a launcher that keeps no record.
    ///
    /// **Example.** A carrier flew from System 7 to System 8 with a small ship in its bay. The records of the carrier's
    /// shard and of the small ship's shard name System 8.
    fn move_realms(&self, landed: &BTreeMap<RealmId, RealmPath>) {
        let _ = landed;
    }

    /// ★ A NODE THIS LAUNCHER MINTED AND WHOSE PROCESS ENDED — RETIRED FOR GOOD (foundation slice 5,
    /// 2026-09-06). Ids are monotone and never reused, so a minted node with no process
    /// has been torn down, has crashed, or died with the launcher itself; it can never come back. ★ F8-14b: certain, and
    /// changed by [`take_ended`](RealmSpawner::take_ended) alone; a node whose stop still runs is not retired.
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
        // ★ F8-14a: it keeps no launch record, so it names no path, and a move changes nothing.
        SilentLauncher.move_realms(&BTreeMap::from([(coord.lowered(), coord.path().clone())]));
        assert_eq!(SilentLauncher.path_of(NodeId(1)), None);
        // ★ F8-14b: nothing of it ends, and it has no work and no row at the end of a tick.
        assert_eq!(SilentLauncher.send_orders(), Vec::new());
        assert_eq!(SilentLauncher.take_ended(), Vec::new());
        assert_eq!(SilentLauncher.paths_of(coord.lowered()), BTreeSet::new());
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

    /// ★ The two pictures alone can be left out for a tick (F8-17c).
    #[test]
    fn two_classes_are_pictures() {
        let all = (0..10).map(|n| postcard::from_bytes::<MsgClass>(&[n]).expect("a class"));
        let pictures = all.filter(|class| class.is_a_picture());
        assert_eq!(
            pictures.collect::<Vec<_>>(),
            [MsgClass::Snapshot, MsgClass::RealmSnapshot]
        );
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
                reason: ShedReason::Unframable,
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
        // A notice that is taken back is reliable, as the notice was.
        assert_eq!(
            Inbound::NodeReachable { node: NodeId(2) }.reliability(),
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

    #[test]
    fn forget_drops_the_messages_of_one_node_and_nothing_else() {
        // The session of the client 7 ended. Its last input goes, and the word of the client 8 stays in its place, with
        // this node's own notice about 7: a notice is not a message of 7.
        let of = |node: u64, byte: u8| Inbound::Wire {
            from: NodeId(node),
            class: MsgClass::Input,
            bytes: vec![byte].into(),
        };
        let gone = Inbound::NodeUnreachable {
            to: NodeId(7),
            class: MsgClass::Control,
            undelivered: MsgId(3),
        };
        let mut inbox = BoundedInbox::new(8);
        for event in [of(7, 1), of(8, 2), gone.clone(), of(7, 3)] {
            assert_eq!(inbox.push(event), None);
        }
        assert_eq!(inbox.forget(NodeId(7)), 2);
        assert_eq!(inbox.forget(NodeId(7)), 0);
        assert_eq!(inbox.drain(), vec![of(8, 2), gone]);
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
        // ★ F8-15a: it delivers at once, so nothing waits in it for the line.
        assert_eq!(carrier.waiting(NodeId(2), MsgClass::Bulk), 0);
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
