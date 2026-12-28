//! The `FaultFabric`: deterministic, seed-driven message delivery with first-class
//! faults (`docs/design/test_harness.md` §3).
//!
//! Contract (binding for everything built on it):
//! - AT-LEAST-ONCE: "delivered" means the receiver SURVIVED the step that drained
//!   the message (the topology acks on its behalf). An unacked message is redelivered
//!   after `retry_delay_ticks` — so a crash with a message sitting in the inbound
//!   queue forces redelivery, never silent loss (the mechanical guard for R1/R9).
//! - Faults are deterministic draws from the fabric's seeded RNG: a seed reproduces
//!   the exact fault tape, which is what makes chaos failures replayable.
//! - `drop` perturbs ONE delivery attempt; eventual delivery still holds through
//!   redelivery (loss-forever exists only via `kill` — permanent death — which
//!   surfaces as `NodeUnreachable` to senders).
//! - CONSERVATION: every accepted send is at all times exactly one of {acked,
//!   in flight, awaiting redelivery, returned unreachable} — asserted by tests and
//!   the oracle every step; nothing can leak.
//! - ★ THE TRANSPORT'S CONTRACT AND NOTHING MORE ([`FaultFabric::with_lane_order`]; S0, the physics track's step 1 plan
//!   §3.87 section 5): one lane (a sender, a receiver and a class) delivers in the order of its sends through a cut, a
//!   crash of its receiver, a dropped attempt and a delay, and the seed draws the order between two lanes. A fabric
//!   made by [`FaultFabric::new`] keeps today's delivery: one order for all classes, and each message retries on its
//!   own (so a cut can reorder a lane). A run with `VD_FABRIC_LANES=1` gives every scenario the contract's lanes: the
//!   audit of the order across classes (the step 1 plan's §3.118).

use std::collections::{BTreeMap, VecDeque};

use vd_core::rng::SplitMix64;
use vd_core::{MsgId, NodeId, TickId};
use vd_sim::io::{
    Bytes, Inbound, MsgClass, PeerLink, Reliability, SendError, Transport, WAITING_FRAME_BYTES,
};

/// Per-link fault policy. Default: a perfect link (no faults, next-tick delivery).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinkPolicy {
    /// Probability one delivery ATTEMPT is dropped (redelivery still happens).
    pub drop_p: f64,
    /// Probability an attempt is duplicated (receivers must dedup at their layer).
    pub dup_p: f64,
    /// Extra delivery delay drawn uniformly from `[0, max_extra_delay_ticks]`.
    pub max_extra_delay_ticks: u64,
    /// A partitioned link delivers nothing (attempts requeue until healed).
    pub partitioned: bool,
    /// Probability `Transport::send` synchronously refuses (`QueueFull`) —
    /// the deterministic trigger for the back-pressure code path.
    pub send_reject_p: f64,
    /// D-3 FLAP fault: while `now < flap_until_tick`, a delivery ATTEMPT toward a still-ALIVE receiver
    /// bounces `NodeUnreachable` to the sender (modeling a transport idle-reap/redial of a LIVE peer),
    /// but the subject message is RETAINED + auto-redelivered after the window. `None` = no flap (the
    /// default perfect link). DETERMINISTIC (a tick deadline, not a probability) so it never races the
    /// liveness-confirmation deadline gate it exists to test (CSCALE-1, Slice 3).
    pub flap_until_tick: Option<TickId>,
}

impl Default for LinkPolicy {
    fn default() -> LinkPolicy {
        LinkPolicy {
            drop_p: 0.0,
            dup_p: 0.0,
            max_extra_delay_ticks: 0,
            partitioned: false,
            send_reject_p: 0.0,
            flap_until_tick: None,
        }
    }
}

/// When, within a topology step, a scheduled crash fires
/// (the third matrix dimension — `docs/design/test_harness.md` §2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CrashWhen {
    /// Before messages are injected: the node misses this tick's deliveries.
    PreInject,
    /// After injection, before stepping: deliveries sit UNACKED in its inbound —
    /// they MUST redeliver after resurrection.
    PostInject,
    /// After stepping: the node processed the tick but its effects-in-queues
    /// survive; subsequent ticks see it dead.
    PostStep,
}

/// A message the fabric is responsible for.
#[derive(Clone, Debug)]
struct Tracked {
    from: NodeId,
    to: NodeId,
    class: MsgClass,
    bytes: Bytes,
    msg_id: MsgId,
    /// Global, monotonically increasing send sequence (stable ordering key).
    global_seq: u64,
    kind: TrackedKind,
}

/// Typed payload kind — never smuggled through payload bytes (an in-band tag would
/// collide with user payloads that happen to start with it; found by coverage).
#[derive(Clone, Copy, Debug)]
enum TrackedKind {
    Wire,
    /// An unreachable notice bounced to the sender: `to` here is the DEAD node.
    Notice {
        dead: NodeId,
        undelivered: MsgId,
    },
    /// ★ F8-15a: a notice taken back: the sender's lanes reach `peer` again.
    Reached {
        peer: NodeId,
    },
}

#[derive(Debug, Default)]
struct NodeEndpoint {
    /// Released deliveries awaiting drain (and then ack-on-survival).
    inbound: VecDeque<Tracked>,
    /// Receiver buffer bound: a delivery that would overflow it is held in the
    /// unacked ledger and redelivered later (receiver back-pressure — the
    /// deterministic analog of a full OS socket buffer; 0 = unbounded). This
    /// NEVER drops a message (conservation holds): it just defers delivery.
    inbound_capacity: usize,
    /// Drained this step; acked when the node survives the step.
    drained_pending_ack: Vec<u64>,
    next_msg_id: u64,
    /// Crashed nodes neither send nor receive (until resurrected).
    crashed: bool,
    /// Killed nodes are permanently gone: sends toward them bounce as unreachable.
    killed: bool,
    /// WIRE TRUTH accounting: everything ever pushed into this inbound...
    delivered_total: u64,
    /// ...everything the node actually drained...
    drained_total: u64,
    /// ...and everything a crash wiped undrained.
    cleared_by_crash: u64,
}

/// Per-node delivery accounting — the ground truth the WireMonitor checks node
/// CLAIMS against (`delivered == drained + cleared + pending`, exactly).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeliveryAccounting {
    pub delivered: u64,
    pub drained: u64,
    pub cleared_by_crash: u64,
    pub pending: u64,
}

/// Counters proving conservation (and feeding the oracle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FabricStats {
    pub accepted: u64,
    pub acked: u64,
    pub unreachable_returned: u64,
    pub send_rejected: u64,
    pub attempts_dropped: u64,
    pub attempts_duplicated: u64,
    /// Unreachable notices that could not be returned because the SENDER was
    /// crashed at bounce time (counted, never silent).
    pub notices_missed_by_crashed_sender: u64,
    /// Delivery attempts deferred because the receiver buffer was full (receiver
    /// back-pressure — held in the unacked ledger, redelivered later, never lost).
    pub receiver_buffer_full: u64,
    /// ★ S0's H20: the notices that the re-dials of a [`Redial`] gave to senders whose peer they could not reach.
    pub redial_notices: u64,
    /// ★ S0's H22: the messages that a sender's lanes still held when its process died or was rebuilt, with a
    /// [`Redial`]: they died with the process's memory (the shipped bins wire no durable outbox), so no receiver takes
    /// them.
    pub dropped_with_sender: u64,
    /// ★ F8-16c: the messages that a scenario took off the lanes for good ([`FaultFabric::lose_what_waits`]).
    pub lost_for_good: u64,
}

/// ★ THE SHIPPED MESH'S RE-DIALS (S0's H20; the physics track's step 1 plan, §3.88; ★ H32, F8-15a, §3.118 item 3 (c)
/// and (d)): when a sender holds a message for a peer (the link is cut, or the peer is crashed or dead) and no link to
/// it stands, its transport dials the peer again at these ticks after the first such attempt. From the re-dial
/// `first_notice` on, each re-dial gives the sender one `NodeUnreachable` notice for the peer, with the head of its
/// first reliable lane that holds a message (`vd_io_prod::mesh`, the evidence of a link). The messages stay on their
/// lanes; a delivery toward the peer starts the count again, and the sender hears one `NodeReachable` where at least
/// one notice named the peer.
///
/// A cut cable says nothing by itself: a link that stood lives on for `link_lives` ticks after its peer went silent,
/// and no re-dial comes in that time. Toward a peer without a link the re-dials count from the first held attempt.
///
/// **Example.** At 20 ticks a second on the shipped cloud set, a cut hides the galaxy from System 7, which has a word
/// for it at each tick. The link lives on for 100 ticks. Then the mesh's backoff of 50 ms that doubles up to 5 s dials
/// again after 1, 3, 7, 15, 31, 63, 127 and 227 ticks, and then every 100 ticks. From the third re-dial on System 7
/// gets one notice for each: about 107, 115 and 131 ticks after the cut, and so on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Redial {
    /// The ticks of the re-dials after the first held attempt with no link, first to last; each is larger than the one
    /// before it.
    pub fires: Vec<u64>,
    /// The spacing of the re-dials after the last of `fires` (the backoff's cap); at least 1.
    pub then_every: u64,
    /// The first re-dial, counted from 1, that gives notices (the mesh's confirmation retry).
    pub first_notice: usize,
    /// ★ H32: the ticks for which a link that stood lives on after its peer went silent (the transport's idle time).
    /// `0`: a cut is known at the first held attempt, as this fabric had it before F8-15a.
    pub link_lives: u64,
    /// ★ H32: whether each reliable lane that holds a message gets its own notice, as the mesh gave it before F8-15a,
    /// which took no notice back either. `false`: one notice for the peer.
    pub each_lane: bool,
}

impl Redial {
    /// How many re-dials fell within `elapsed` ticks after the first held attempt.
    ///
    /// **Example.** With the re-dials at 1, 3 and 7 ticks and then every 100: 0 within 0 ticks, 2 within 3, 3 within 99,
    /// 4 within 107.
    #[must_use]
    pub fn fired_within(&self, elapsed: u64) -> usize {
        let listed = self.fires.iter().take_while(|at| **at <= elapsed).count();
        let last = self.fires.last().copied().unwrap_or(0);
        let past_the_list = (listed == self.fires.len()) & (elapsed > last);
        let beyond =
            u64::from(past_the_list) * (elapsed.saturating_sub(last) / self.then_every.max(1));
        listed + usize::try_from(beyond).unwrap_or(usize::MAX)
    }
}

/// ★ A MESSAGE THAT A SENDER SENT, KEPT FOR A SCENARIO (the physics track's slice 2, part 2d; G-RETIRED): its sender, its
/// receiver, its class and its bytes.
///
/// **Example.** A player's hand-over from System 7 into the galaxy sends its request, its flush and its batch. A scenario
/// keeps them, and sends one of them again five seconds after the hand-over ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SentCopy {
    /// The node that sent it.
    pub from: NodeId,
    /// The node it was sent to.
    pub to: NodeId,
    /// Its class.
    pub class: MsgClass,
    /// Its bytes, as they were sent.
    pub bytes: Bytes,
}

/// One lane of the transport's contract: the sender, the receiver and the class.
type LaneKey = (NodeId, NodeId, MsgClass);

/// ★ THE LANES OF THE TRANSPORT'S CONTRACT (S0, G-SWEEP; the physics track's step 1 plan, §3.87 section 5): a fabric
/// made by [`FaultFabric::with_lane_order`] gives the contract of [`Transport`] and nothing more. One lane delivers in
/// the order of its sends, through a cut, a crash of its receiver, a dropped attempt and a delay. The order between two
/// lanes is a draw of the fabric's seed.
///
/// **Example.** System 7's shard sends two flushes (class `Saga`) and a membership beat (class `Membership`) to the
/// orchestrator during a cut. After the cut, the two flushes come in the order of their sends, but the beat can come
/// before them, between them or after them, as the seed draws.
#[derive(Debug, Default)]
struct Lanes {
    /// Each lane's accepted messages that are not in the receiver's inbound, in the order of their sends: the message's
    /// global sequence and the earliest tick of its delivery (the tick after its send, and the link's delay draw).
    waiting: BTreeMap<LaneKey, VecDeque<(u64, TickId)>>,
    /// Each lane's messages that are in the receiver's inbound or drained, and not acked yet, in the order of their
    /// sends. A crash of the receiver puts them back at the front of the lane, so the lane sends them again first.
    landed: BTreeMap<LaneKey, VecDeque<u64>>,
    /// The tick at which a lane tries its head again after an attempt that did not deliver (the transport's retry).
    retry_at: BTreeMap<LaneKey, TickId>,
    /// ★ S0's H20 ([`FaultFabric::with_lane_order_and_redial`]): the shipped mesh's re-dials. `None`: a peer that cannot
    /// be reached gives no notice, and a dead peer bounces each message once (the lanes before H20).
    redial: Option<Redial>,
    /// ★ S0's H20: each sender and peer whose lanes cannot reach it now and that have no link (H32).
    unreachable: BTreeMap<(NodeId, NodeId), OutOfReach>,
    /// ★ H32: each sender and peer with a link, and the tick at which the sender heard the peer last. A link stands
    /// from the first message that the peer took. Empty where a link has no life of its own ([`Redial::link_lives`] is
    /// nought).
    links: BTreeMap<(NodeId, NodeId), TickId>,
    /// ★ H32: the peers whose links a silence ended, for each sender that has not read them yet
    /// ([`Transport::take_lost_links`]).
    lost: BTreeMap<NodeId, Vec<NodeId>>,
}

impl Lanes {
    /// How long a link that stood lives on after its peer went silent; nought without a redial (H32).
    fn link_lives(&self) -> u64 {
        self.redial.as_ref().map_or(0, |redial| redial.link_lives)
    }
}

/// What one attempt of a lane's head did.
enum LaneAttempt {
    /// The receiver is gone for good: the sender got the notice, and the message left the ledger.
    Bounced,
    /// The attempt did not deliver (a drop, a full receiver or a flap): the lane waits for its retry.
    Held,
    /// ★ S0's H20: the attempt did not reach the peer (the link is cut, or the peer is crashed, or dead in the redial):
    /// the lane waits for its retry, and the re-dials count from the first such attempt without a link (H32).
    Unreachable,
    /// The receiver takes this many copies of the message (two when the link duplicates it).
    Delivered(usize),
}

/// ★ WHAT IS ACCEPTED AND NOT ACKNOWLEDGED YET, the at-least-once ledger, by the number of the send; and how many bytes of it wait on each
/// lane (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5). The one place that changes either of the two, so they always agree.
#[derive(Debug, Default)]
struct Unacked {
    messages: BTreeMap<u64, Tracked>,
    /// No row for a lane on which nothing waits.
    waits: BTreeMap<LaneKey, usize>,
}

impl Unacked {
    /// The lane of `msg`, and how much it counts there, as the mesh counts it.
    fn weight(msg: &Tracked) -> (LaneKey, usize) {
        let bytes = msg.bytes.len() + WAITING_FRAME_BYTES;
        ((msg.from, msg.to, msg.class), bytes)
    }

    fn insert(&mut self, msg: Tracked) {
        let (lane, bytes) = Unacked::weight(&msg);
        *self.waits.entry(lane).or_default() += bytes;
        self.messages.insert(msg.global_seq, msg);
    }

    fn remove(&mut self, seq: u64) -> Option<Tracked> {
        let msg = self.messages.remove(&seq)?;
        let (lane, bytes) = Unacked::weight(&msg);
        let waits = self.waits.entry(lane).or_default();
        *waits -= bytes;
        if *waits == 0 {
            self.waits.remove(&lane);
        }
        Some(msg)
    }
}

#[derive(Debug)]
struct FabricInner {
    endpoints: BTreeMap<NodeId, NodeEndpoint>,
    policies: BTreeMap<(NodeId, NodeId), LinkPolicy>,
    /// (deliver_tick, global_seq) -> attempt. BTreeMap = deterministic release order.
    inflight: BTreeMap<(TickId, u64), Tracked>,
    /// Accepted, not yet acked: the at-least-once ledger (keyed by global_seq).
    unacked: Unacked,
    /// global_seq -> when to redeliver if still unacked.
    redeliver_at: BTreeMap<u64, TickId>,
    rng: SplitMix64,
    now: TickId,
    next_global_seq: u64,
    retry_delay_ticks: u64,
    stats: FabricStats,
    /// The messages kept for a scenario, in the order of their sends, with the one class that is kept. `None`: no
    /// scenario keeps them (the default).
    kept: Option<(MsgClass, Vec<SentCopy>)>,
    /// ★ The lanes of the transport's contract ([`FaultFabric::with_lane_order`]). `None`: today's delivery, through
    /// `inflight` and `redeliver_at`.
    lanes: Option<Lanes>,
}

/// ★ S0's H20: a peer that a sender's lanes cannot reach now, and to which no link stands (H32).
#[derive(Clone, Copy, Debug)]
struct OutOfReach {
    /// The tick of the first held attempt without a link: the re-dials count from it.
    since: TickId,
    /// How many of the re-dials gave their notices.
    given: usize,
    /// ★ F8-15a: whether at least one notice went to the sender, so a delivery takes it back.
    told: bool,
}

/// The fabric: cloneable handle (one shared instance per topology).
#[derive(Clone, Debug)]
pub struct FaultFabric {
    inner: std::sync::Arc<std::sync::Mutex<FabricInner>>,
}

/// ★ THE AUDIT OF THE ORDER ACROSS CLASSES (the physics track's F8-15a; the step 1 plan's §3.118; D-PHYS-1): with this
/// environment key set, each [`FaultFabric::new`] of the run gives the transport's contract alone.
const LANES_KEY: &str = "VD_FABRIC_LANES";

impl FaultFabric {
    /// The fabric that most scenarios run on. On a link with no fault it delivers every message of a sender in the
    /// order of the sends, also across two classes: that is more than the transport's contract, which keeps the order
    /// inside one class only.
    ///
    /// ★ So a consumer that needs the order of two classes stays green here and fails on the real mesh.
    /// `VD_FABRIC_LANES=1` is the audit: each fabric of the run is [`with_lane_order`](Self::with_lane_order)'s, which
    /// draws the order between two classes from its seed. A scenario that goes red then depends on an order that
    /// nothing promises.
    ///
    /// **Example.** A star system states its planets' charters on `Control` and its level on `RealmSnapshot`. Here the
    /// level always came first; on the real programs 23 charters came before it (G-CHARTER-FIRST).
    #[must_use]
    pub fn new(seed: u64, retry_delay_ticks: u64) -> FaultFabric {
        let audit = std::env::var_os(LANES_KEY).is_some();
        FaultFabric::build(seed, retry_delay_ticks, audit.then(Lanes::default))
    }

    /// ★ [`new`](Self::new)'s fabric in the audit too: after a cut each held message tries again on its own, so one can
    /// overtake an older one of its own class. No real lane does that, and this harness loses no message. So a scenario
    /// takes this fabric where its fixture IS such an overtaking, as the stand-in for a message that was lost.
    ///
    /// **Example.** The orchestrator dies between its store's write and the send of a crate's grant. Its next life asks
    /// about that grant, and System 7 gets the question and never the grant. The scenario holds the grant back and lets
    /// the question pass it (G-LOST-GRANT).
    #[must_use]
    pub fn with_own_retries(seed: u64, retry_delay_ticks: u64) -> FaultFabric {
        FaultFabric::build(seed, retry_delay_ticks, None)
    }

    /// ★ A FABRIC THAT GIVES THE TRANSPORT'S CONTRACT AND NOTHING MORE (S0, G-SWEEP; the physics track's step 1 plan,
    /// §3.87 section 5; it closes D-PHYS-1 (ppppp) for the sweep): one lane (a sender, a receiver and a class) keeps the
    /// order of its sends through a cut, a crash of its receiver, a dropped attempt and a delay, and the seed draws the
    /// order between two lanes. It is at least once, as [`new`](Self::new)'s fabric is: a message that a crash of its
    /// receiver lost is sent again, in its lane's order.
    ///
    /// **Example.** A player's hand-over from System 7 into the galaxy sends a request and then a flush on the `Saga`
    /// lane to the orchestrator while the link is cut. Today's fabric can deliver the flush first after the cut, because
    /// each message retries on its own; this fabric delivers the request first, as the real mesh's one stream for each
    /// lane does.
    #[must_use]
    pub fn with_lane_order(seed: u64, retry_delay_ticks: u64) -> FaultFabric {
        FaultFabric::build(seed, retry_delay_ticks, Some(Lanes::default()))
    }

    /// ★ S0's H20 (the physics track's step 1 plan, §3.88): [`with_lane_order`](Self::with_lane_order)'s fabric, whose
    /// sender learns of a peer that it cannot reach as the shipped mesh tells it (`vd_sim::io`'s contract: a peer's
    /// death, a link's partition "surfaces as `Inbound::NodeUnreachable` on a later drain"). While a sender's lanes
    /// cannot reach a peer, the sender gets the notices of `redial`'s re-dials; the messages stay on their lanes and land
    /// after the heal or the restart. A dead peer is held the same way: the mesh keeps its window and dials again.
    ///
    /// **Example.** A cut hides the galaxy from the orchestrator for 400 ticks. With the shipped re-dials at 20 ticks a
    /// second and a link that lives 100 ticks in a silence, the orchestrator gets one notice for the galaxy about 107,
    /// 115, 131, 163, 227 and 327 ticks after the cut. It latches the galaxy dead at the third one, about 131 ticks
    /// after the cut (H32; before F8-15a each held lane gave its own notices, and they came from the cut on).
    #[must_use]
    pub fn with_lane_order_and_redial(
        seed: u64,
        retry_delay_ticks: u64,
        redial: Redial,
    ) -> FaultFabric {
        FaultFabric::build(
            seed,
            retry_delay_ticks,
            Some(Lanes {
                redial: Some(redial),
                ..Lanes::default()
            }),
        )
    }

    fn build(seed: u64, retry_delay_ticks: u64, lanes: Option<Lanes>) -> FaultFabric {
        FaultFabric {
            inner: std::sync::Arc::new(std::sync::Mutex::new(FabricInner {
                endpoints: BTreeMap::new(),
                policies: BTreeMap::new(),
                inflight: BTreeMap::new(),
                unacked: Unacked::default(),
                redeliver_at: BTreeMap::new(),
                rng: SplitMix64::new(seed),
                now: TickId(0),
                next_global_seq: 0,
                retry_delay_ticks: retry_delay_ticks.max(1),
                stats: FabricStats::default(),
                kept: None,
                lanes,
            })),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FabricInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Register a node endpoint.
    ///
    /// # Panics
    /// On duplicate registration (a harness bug, not a runtime condition).
    #[must_use]
    pub fn register(&self, id: NodeId) -> FabricTransport {
        self.register_bounded(id, 0)
    }

    /// Register with a receiver inbound bound (0 = unbounded). A bounded receiver
    /// applies back-pressure: deliveries that would overflow are deferred and
    /// redelivered, never dropped — the deterministic inbound-overflow scenario.
    ///
    /// # Panics
    /// On duplicate registration (a harness bug, not a runtime condition).
    #[must_use]
    pub fn register_bounded(&self, id: NodeId, inbound_capacity: usize) -> FabricTransport {
        let mut inner = self.lock();
        assert!(
            !inner.endpoints.contains_key(&id),
            "duplicate fabric registration: {id}"
        );
        inner.endpoints.insert(
            id,
            NodeEndpoint {
                inbound_capacity,
                ..NodeEndpoint::default()
            },
        );
        FabricTransport {
            local: id,
            fabric: self.clone(),
        }
    }

    /// Set the policy for the directed link `from -> to`.
    pub fn set_policy(&self, from: NodeId, to: NodeId, policy: LinkPolicy) {
        self.lock().policies.insert((from, to), policy);
    }

    /// D-3: FLAP the directed link `from -> to` until `until` — a RECOVERABLE blip toward a still-ALIVE
    /// receiver (each attempt before `until` bounces `NodeUnreachable` to the sender, the subject auto-
    /// redelivers after the window). The in-process deterministic stand-in for an io-prod QUIC idle-reap /
    /// VXLAN drop of a LIVE peer — the fault the FaultFabric could not model (only a permanent `kill`
    /// emitted `NodeUnreachable`), so the CSCALE-1 blip→healthy-dest false-confirm path was gate-invisible.
    /// Preserves any other fault on the link, then sets the flap window.
    pub fn flap(&self, from: NodeId, to: NodeId, until: TickId) {
        let mut inner = self.lock();
        let policy = inner.policies.entry((from, to)).or_default();
        policy.flap_until_tick = Some(until);
    }

    /// ★ WHAT WAITS FROM `from` TO `to` IS LOST FOR GOOD (F8-16c): the end of a cut of some minutes, where the window of the
    /// mesh and the room of the node are full, and the oldest words are thrown away. It returns how many words went; they
    /// leave the ledger, counted ([`FabricStats::lost_for_good`]).
    ///
    /// **Example.** The cable of System 7's computer is out for ten minutes. What the orchestrator said to it in the first
    /// ones is gone, and behind the heal only the newest words come.
    ///
    /// # Panics
    /// On a fabric with no lanes ([`Self::with_lane_order`]): there each message tries again on its own.
    pub fn lose_what_waits(&self, from: NodeId, to: NodeId) -> usize {
        self.lock().lanes_lose(from, to)
    }

    /// Permanently kill a node: pending and future traffic toward it bounces back
    /// to senders as `NodeUnreachable`.
    pub fn kill(&self, id: NodeId) {
        let mut inner = self.lock();
        if let Some(ep) = inner.endpoints.get_mut(&id) {
            ep.killed = true;
            ep.crashed = true;
        }
        inner.lanes_back_to_waiting(id);
        inner.lanes_die_with_sender(id);
    }

    /// Crash a node (volatile; resurrectable). The topology decides WHEN within a
    /// step this fires (`CrashWhen`).
    pub fn crash(&self, id: NodeId) {
        let mut inner = self.lock();
        if let Some(ep) = inner.endpoints.get_mut(&id) {
            ep.crashed = true;
            // Whatever sat undrained or un-acked in its inbound is NOT lost: the
            // unacked ledger redelivers it after resurrection.
            ep.cleared_by_crash += ep.inbound.len() as u64;
            ep.inbound.clear();
            ep.drained_pending_ack.clear();
        }
        inner.lanes_back_to_waiting(id);
    }

    /// Re-attach a FRESH transport for an already-registered node — the kill-9-REBUILD analog (D-6): the
    /// process died (its undrained inbound is LOST with the dead process — the at-least-once unacked
    /// ledger redelivers it) and a fresh process reclaims the same identity + peer links. Resets the
    /// inbound + `drained_pending_ack` + `crashed`/`killed` (like `crash` then `resurrect`), and hands a
    /// new `FabricTransport` (the old one dropped with the dead node's World). The node's DURABLE state
    /// survives SEPARATELY via its retained `Store` — that is what the rebuilt World re-hydrates from.
    ///
    /// # Panics
    /// If `id` was never registered — a rebuild RECLAIMS a prior identity.
    #[must_use]
    pub fn reregister(&self, id: NodeId) -> FabricTransport {
        let mut inner = self.lock();
        let ep = inner
            .endpoints
            .get_mut(&id)
            .expect("reregister reclaims a prior registration");
        ep.cleared_by_crash += ep.inbound.len() as u64;
        ep.inbound.clear();
        ep.drained_pending_ack.clear();
        ep.crashed = false;
        ep.killed = false;
        inner.lanes_back_to_waiting(id);
        inner.lanes_die_with_sender(id);
        inner.lanes_fresh_dials(id);
        FabricTransport {
            local: id,
            fabric: self.clone(),
        }
    }

    /// Bring a crashed (not killed) node back.
    pub fn resurrect(&self, id: NodeId) {
        let mut inner = self.lock();
        if let Some(ep) = inner.endpoints.get_mut(&id)
            && !ep.killed
        {
            ep.crashed = false;
        }
    }

    #[must_use]
    pub fn is_crashed(&self, id: NodeId) -> bool {
        self.lock().endpoints.get(&id).is_some_and(|e| e.crashed)
    }

    /// Is this node currently DOWN — killed permanently OR crashed and not yet resurrected (i.e. not
    /// delivering, not authoritative)? The dead-node-aware oracle filter (P3 crash matrix) excludes a
    /// dead node's authority claim so a corpse cannot FALSE-PASS AUTHORITY-UNIQUE (held@a dead node)
    /// nor a legitimate mid-flight park FALSE-RED. NB `kill` sets `crashed` too, so this is equivalent
    /// to `is_crashed`; spelled `killed || crashed` to document the intent at the call site.
    #[must_use]
    pub fn is_dead(&self, id: NodeId) -> bool {
        self.lock()
            .endpoints
            .get(&id)
            .is_some_and(|e| e.killed || e.crashed)
    }

    #[must_use]
    pub fn stats(&self) -> FabricStats {
        self.lock().stats
    }

    /// ★ KEEP A COPY OF EACH MESSAGE OF `class` THAT A NODE SENDS FROM NOW ON, in the order of the sends, until
    /// [`take_sent`](Self::take_sent) (G-RETIRED). It changes no delivery.
    pub fn keep_sent(&self, class: MsgClass) {
        self.lock().kept = Some((class, Vec::new()));
    }

    /// The copies kept since [`keep_sent`](Self::keep_sent), and the end of the keeping.
    #[must_use]
    pub fn take_sent(&self) -> Vec<SentCopy> {
        self.lock()
            .kept
            .take()
            .map(|(_, copies)| copies)
            .unwrap_or_default()
    }

    /// ★ SEND A KEPT MESSAGE AGAIN, as a new send from the same sender: the link's policy, the delivery and the count of
    /// the sends are the ordinary ones, so conservation holds (G-RETIRED: a late copy of a step).
    ///
    /// # Panics
    /// When the copy's sender was never registered on this fabric.
    pub fn send_again(&self, copy: &SentCopy) -> MsgId {
        self.lock()
            .accept(copy.from, copy.to, copy.class, copy.bytes.clone())
    }

    /// Advance the fabric one tick: release due attempts (policy-faulted,
    /// deterministically), schedule redeliveries for overdue unacked messages.
    /// Returns the number of deliveries released into inbound queues this tick.
    pub fn pump(&self, now: TickId) -> usize {
        let mut inner = self.lock();
        inner.now = now;
        if inner.lanes.is_some() {
            return inner.pump_lanes(now);
        }

        // 1. Schedule redeliveries for unacked messages whose retry came due
        //    (deadlines for already-acked messages are simply discarded here).
        let due_retries: Vec<u64> = inner
            .redeliver_at
            .iter()
            .filter(|(_, at)| **at <= now)
            .map(|(seq, _)| *seq)
            .collect();
        for seq in due_retries {
            inner.redeliver_at.remove(&seq);
            if let Some(msg) = inner.unacked.messages.get(&seq).cloned() {
                inner.schedule_attempt(msg, now);
            }
        }

        // 2. Release every attempt due at or before `now`, in (tick, seq) order.
        let mut released = 0usize;
        loop {
            let key = match inner.inflight.first_key_value() {
                Some((k, _)) if k.0 <= now => *k,
                _ => break,
            };
            let msg = inner
                .inflight
                .remove(&key)
                .expect("first key just observed under the same lock");
            released += inner.deliver_attempt(msg, now);
        }
        released
    }
}

impl FabricInner {
    /// Take one send into the at-least-once ledger and queue its first delivery attempt: a node's own send, and a kept
    /// message sent again.
    fn accept(&mut self, from: NodeId, to: NodeId, class: MsgClass, bytes: Bytes) -> MsgId {
        let endpoint = self
            .endpoints
            .get_mut(&from)
            .expect("registered endpoint present");
        let msg_id = MsgId(endpoint.next_msg_id);
        endpoint.next_msg_id += 1;
        let global_seq = self.next_global_seq;
        self.next_global_seq += 1;
        if let Some((kept, copies)) = &mut self.kept
            && *kept == class
        {
            copies.push(SentCopy {
                from,
                to,
                class,
                bytes: bytes.clone(),
            });
        }
        let msg = Tracked {
            from,
            to,
            class,
            bytes,
            msg_id,
            global_seq,
            kind: TrackedKind::Wire,
        };
        self.stats.accepted += 1;
        self.unacked.insert(msg.clone());
        let now = self.now;
        if self.lanes.is_some() {
            let ready_at = self.draw_ready_at(from, to, now);
            self.lanes
                .as_mut()
                .expect("the lane mode was just checked")
                .waiting
                .entry((from, to, class))
                .or_default()
                .push_back((global_seq, ready_at));
        } else {
            self.schedule_attempt(msg, now);
        }
        msg_id
    }

    /// Queue one delivery attempt, applying delay policy.
    fn schedule_attempt(&mut self, msg: Tracked, now: TickId) {
        let deliver_at = self.draw_ready_at(msg.from, msg.to, now);
        self.inflight.insert((deliver_at, msg.global_seq), msg);
    }

    /// The tick of an attempt's delivery: the next tick, and the link's delay drawn from the seed.
    fn draw_ready_at(&mut self, from: NodeId, to: NodeId, now: TickId) -> TickId {
        let policy = self.policies.get(&(from, to)).copied().unwrap_or_default();
        let extra = if policy.max_extra_delay_ticks > 0 {
            self.rng.range_u64(0, policy.max_extra_delay_ticks + 1)
        } else {
            0
        };
        TickId(now.0 + 1 + extra)
    }

    /// ★ ONE TICK OF THE LANES (the transport's contract; [`FaultFabric::with_lane_order`]): each lane whose retry is due
    /// delivers its due messages in the order of its sends until an attempt does not deliver. Then each receiver takes the
    /// tick's deliveries of its lanes in an order that the seed draws, and each lane's own order is kept. Returns the
    /// number of copies that reached an inbound.
    fn pump_lanes(&mut self, now: TickId) -> usize {
        let mut lanes = self.lanes.take().expect("the lane mode");
        // ★ S0's H22: with a redial, a crashed or dead sender sends nothing: its process does not run.
        let hold_down_senders = lanes.redial.is_some();
        let due: Vec<LaneKey> = lanes
            .waiting
            .keys()
            .copied()
            .filter(|key| lanes.retry_at.get(key).is_none_or(|at| *at <= now))
            .filter(|key| !(hold_down_senders & self.is_down(key.0)))
            .collect();
        self.keep_links(&mut lanes, now);
        let mut parts: BTreeMap<NodeId, Vec<VecDeque<(Tracked, usize)>>> = BTreeMap::new();
        let mut incoming: BTreeMap<NodeId, usize> = BTreeMap::new();
        for key in due {
            let collected = incoming.entry(key.1).or_default();
            let part = self.pump_lane(&mut lanes, key, now, collected);
            parts.entry(key.1).or_default().push(part);
        }
        self.redial_notices(&mut lanes, now);
        self.lanes = Some(lanes);
        let mut released = 0usize;
        for (to, mut queues) in parts {
            queues.retain(|queue| !queue.is_empty());
            while !queues.is_empty() {
                let pick = usize::try_from(self.rng.range_u64(0, queues.len() as u64))
                    .expect("a pick among the lanes fits a usize");
                let (msg, copies) = queues[pick]
                    .pop_front()
                    .expect("a lane in the draw holds a delivery");
                let receiver = self
                    .endpoints
                    .get_mut(&to)
                    .expect("a delivery's receiver is registered");
                receiver.delivered_total += copies as u64;
                for _ in 0..copies {
                    receiver.inbound.push_back(msg.clone());
                }
                released += copies;
                queues.retain(|queue| !queue.is_empty());
            }
        }
        released
    }

    /// ★ H32 (F8-15a; the physics track's step 1 plan, §3.118 item 3 (d)): THE LINKS OF THIS TICK. A sender with a link
    /// hears its peer at each tick at which neither direction is cut and the peer runs. The link ends
    /// [`Redial::link_lives`] ticks after it heard the peer last, and the sender can read that it is lost.
    ///
    /// **Example.** The galaxy's computer loses its power at tick 400. System 7's link to it ends at tick 499.
    fn keep_links(&self, lanes: &mut Lanes, now: TickId) {
        let lives = lanes.link_lives();
        let cut = |from: NodeId, to: NodeId| {
            self.policies
                .get(&(from, to))
                .is_some_and(|policy| policy.partitioned)
        };
        lanes.links.retain(|(from, to), heard| {
            let silent = cut(*from, *to) | cut(*to, *from) | self.is_down(*to);
            *heard = if silent { *heard } else { now };
            let stands = now.0.saturating_sub(heard.0) < lives;
            if !stands {
                lanes.lost.entry(*from).or_default().push(*to);
            }
            stands
        });
    }

    /// One lane's due messages of this tick, in the order of its sends: its head is tried while it is due, and an
    /// attempt that does not deliver holds the lane until its retry. `collected` counts the copies that the receiver
    /// takes from all its lanes this tick (the receiver's bound counts them).
    fn pump_lane(
        &mut self,
        lanes: &mut Lanes,
        key: LaneKey,
        now: TickId,
        collected: &mut usize,
    ) -> VecDeque<(Tracked, usize)> {
        let policy = self
            .policies
            .get(&(key.0, key.1))
            .copied()
            .unwrap_or_default();
        let mut part = VecDeque::new();
        let hold_the_dead = lanes.redial.is_some();
        let pair = (key.0, key.1);
        let links_live = lanes.link_lives() > 0;
        let queue = lanes.waiting.entry(key).or_default();
        while let Some(&(seq, ready_at)) = queue.front() {
            if ready_at > now {
                break;
            }
            let msg = self
                .unacked
                .messages
                .get(&seq)
                .cloned()
                .expect("a waiting message of a lane is in the ledger");
            match self.lane_attempt(&policy, &msg, now, *collected, hold_the_dead) {
                LaneAttempt::Bounced => {
                    queue.pop_front();
                }
                LaneAttempt::Held => {
                    lanes
                        .retry_at
                        .insert(key, TickId(now.0 + self.retry_delay_ticks));
                    break;
                }
                LaneAttempt::Unreachable => {
                    lanes
                        .retry_at
                        .insert(key, TickId(now.0 + self.retry_delay_ticks));
                    if !lanes.links.contains_key(&pair) {
                        lanes.unreachable.entry(pair).or_insert(OutOfReach {
                            since: now,
                            given: 0,
                            told: false,
                        });
                    }
                    break;
                }
                LaneAttempt::Delivered(copies) => {
                    queue.pop_front();
                    let was = lanes.unreachable.remove(&pair);
                    if was.is_some_and(|was| was.told) {
                        self.say_reached_again(&msg);
                    }
                    if links_live {
                        lanes.links.insert(pair, now);
                    }
                    lanes.landed.entry(key).or_default().push_back(seq);
                    *collected += copies;
                    part.push_back((msg, copies));
                }
            }
        }
        if queue.is_empty() {
            lanes.waiting.remove(&key);
            lanes.retry_at.remove(&key);
        }
        part
    }

    /// ★ S0's H20: THE NOTICES OF THIS TICK'S RE-DIALS ([`Redial`]). For each sender and peer that its lanes cannot
    /// reach, each re-dial from `first_notice` on that fell since the last notices gives the sender one notice for the
    /// peer, with the head of the first reliable lane that holds a message (H32; one for each such lane with
    /// [`Redial::each_lane`]). Nothing without a redial.
    ///
    /// **Example.** The orchestrator holds a promote and a clock beat for the galaxy, and its link to the galaxy ended
    /// at tick 500. At tick 507 (the third re-dial) it gets one notice for the galaxy, and one more at each of the
    /// ticks 515 and 531.
    fn redial_notices(&mut self, lanes: &mut Lanes, now: TickId) {
        let Some(redial) = lanes.redial.clone() else {
            return;
        };
        let pairs: Vec<((NodeId, NodeId), OutOfReach)> = lanes
            .unreachable
            .iter()
            .map(|(pair, was)| (*pair, *was))
            .collect();
        for (pair, was) in pairs {
            let fired = redial.fired_within(now.0.saturating_sub(was.since.0));
            let first = was.given.max(redial.first_notice.saturating_sub(1));
            let heads: Vec<u64> = lanes
                .waiting
                .iter()
                .filter(|((from, to, class), _)| {
                    (*from == pair.0)
                        & (*to == pair.1)
                        & (class.reliability() == Reliability::Reliable)
                })
                .filter_map(|(_, queue)| queue.front().map(|(seq, _)| *seq))
                .take(if redial.each_lane { usize::MAX } else { 1 })
                .collect();
            for _ in first..fired {
                for seq in &heads {
                    let msg = self
                        .unacked
                        .messages
                        .get(seq)
                        .cloned()
                        .expect("a waiting message of a lane is in the ledger");
                    let notice_seq = self.next_global_seq;
                    self.next_global_seq += 1;
                    self.stats.redial_notices += 1;
                    self.bounce_unreachable(&msg, notice_seq);
                }
            }
            let told_now = (first < fired) & !heads.is_empty() & !redial.each_lane;
            let is = OutOfReach {
                given: fired.max(was.given),
                told: was.told | told_now,
                ..was
            };
            lanes.unreachable.insert(pair, is);
        }
    }

    /// ★ F8-15a (the physics track's step 1 plan, §3.118 item 3 (o)): A NOTICE IS TAKEN BACK. The sender of `msg`,
    /// which is delivered now, hears that its peer is reached again.
    ///
    /// **Example.** The orchestrator's cable is out for six seconds, and it hears twice that the gateway is not
    /// reached. Its next clock beat lands, and it hears that the gateway is reached.
    fn say_reached_again(&mut self, msg: &Tracked) {
        let global_seq = self.next_global_seq;
        self.next_global_seq += 1;
        let sender = self
            .endpoints
            .get_mut(&msg.from)
            .expect("a sender that delivers is registered");
        sender.delivered_total += 1;
        sender.inbound.push_back(Tracked {
            from: msg.to,
            to: msg.from,
            class: msg.class,
            bytes: vd_sim::io::bytes(Vec::new()),
            msg_id: msg.msg_id,
            global_seq,
            kind: TrackedKind::Reached { peer: msg.to },
        });
    }

    /// One attempt of a lane's head: the faults of [`deliver_attempt`](Self::deliver_attempt), in its order and with its
    /// draws, for a message that waits at the front of its lane. `hold_the_dead` (S0's H20, the redial): a dead receiver
    /// holds the message as a cut does, and the re-dials give the notices.
    fn lane_attempt(
        &mut self,
        policy: &LinkPolicy,
        msg: &Tracked,
        now: TickId,
        collected: usize,
        hold_the_dead: bool,
    ) -> LaneAttempt {
        let receiver_killed = self.endpoints.get(&msg.to).is_none_or(|e| e.killed);
        if receiver_killed & hold_the_dead {
            return LaneAttempt::Unreachable;
        }
        if receiver_killed {
            self.unacked.remove(msg.global_seq);
            self.stats.unreachable_returned += 1;
            self.bounce_unreachable(msg, msg.global_seq);
            return LaneAttempt::Bounced;
        }
        if policy.flap_until_tick.is_some_and(|until| now.0 < until.0) {
            let notice_seq = self.next_global_seq;
            self.next_global_seq += 1;
            self.bounce_unreachable(msg, notice_seq);
            return LaneAttempt::Held;
        }
        let receiver = self
            .endpoints
            .get(&msg.to)
            .expect("a receiver that is not killed is registered");
        if policy.partitioned || receiver.crashed {
            return LaneAttempt::Unreachable;
        }
        let full = receiver.inbound_capacity > 0
            && receiver.inbound.len() + collected >= receiver.inbound_capacity;
        if self.rng.chance(policy.drop_p) {
            self.stats.attempts_dropped += 1;
            return LaneAttempt::Held;
        }
        if full {
            self.stats.receiver_buffer_full += 1;
            return LaneAttempt::Held;
        }
        if self.rng.chance(policy.dup_p) {
            self.stats.attempts_duplicated += 1;
            return LaneAttempt::Delivered(2);
        }
        LaneAttempt::Delivered(1)
    }

    /// ★ A CRASH, A DEATH OR A REBUILD OF A RECEIVER PUTS ITS LANES' LANDED MESSAGES BACK AT THE FRONTS OF THEIR LANES
    /// (the transport's contract): the process lost them, so each lane sends them again first, in their order, after
    /// the transport's retry. A receiver that is gone for good bounces them to their senders, in their order; with the
    /// re-dials of a [`Redial`] it holds them, as the shipped mesh keeps its window, and the re-dials give the notices.
    /// Nothing in today's mode.
    fn lanes_back_to_waiting(&mut self, id: NodeId) {
        let now = self.now;
        let retry = TickId(now.0 + self.retry_delay_ticks);
        let Some(lanes) = self.lanes.as_mut() else {
            return;
        };
        let keys: Vec<LaneKey> = lanes
            .landed
            .keys()
            .copied()
            .filter(|key| key.1 == id)
            .collect();
        for key in keys {
            let landed = lanes.landed.remove(&key).unwrap_or_default();
            let waiting = lanes.waiting.entry(key).or_default();
            for seq in landed.into_iter().rev() {
                waiting.push_front((seq, now));
            }
            lanes.retry_at.insert(key, retry);
        }
    }

    /// ★ S0's H20: A REBUILT PROCESS DIALS WITH A FRESH BACKOFF — its transport is new, so the re-dials toward each peer
    /// that it cannot reach count again from its next held attempt. Nothing in today's mode.
    ///
    /// **Example.** System 7's shard has been held from a cut galaxy for 300 ticks when its process is rebuilt. Its next
    /// held message starts the count again, so its next notices come 7, 15 and 31 ticks later, not 100 ticks apart.
    fn lanes_fresh_dials(&mut self, id: NodeId) {
        let Some(lanes) = self.lanes.as_mut() else {
            return;
        };
        lanes.unreachable.retain(|(from, _), _| *from != id);
        lanes.links.retain(|(from, _), _| *from != id);
        lanes.lost.remove(&id);
    }

    /// ★ S0's H22: A PROCESS THAT DIES TAKES ITS HELD MESSAGES WITH IT (the transport's contract, with a [`Redial`]):
    /// the messages that `id`'s lanes still hold were in its writer's memory, and the shipped bins wire no durable
    /// outbox, so nobody sends them again — not the dead process, and not a rebuilt one, which sends again from its own
    /// durable state. They leave the ledger, counted. A delivered message stays: its receiver holds it. Nothing without
    /// a redial.
    ///
    /// **Example.** A cut hides System 7's shard from the galaxy while it sends three messages, and then System 7's
    /// process dies. When the cut heals, the galaxy takes none of the three.
    fn lanes_die_with_sender(&mut self, id: NodeId) {
        let Some(lanes) = self.lanes.as_mut() else {
            return;
        };
        if lanes.redial.is_none() {
            return;
        }
        let keys: Vec<LaneKey> = lanes
            .waiting
            .keys()
            .copied()
            .filter(|key| key.0 == id)
            .collect();
        for key in keys {
            let held = lanes.waiting.remove(&key).unwrap_or_default();
            lanes.retry_at.remove(&key);
            for (seq, _) in held {
                self.unacked.remove(seq);
                self.stats.dropped_with_sender += 1;
            }
        }
        lanes.unreachable.retain(|(from, _), _| *from != id);
        lanes.links.retain(|(from, _), _| *from != id);
    }

    /// Take each waiting message of the lanes from `from` to `to` off its lane and off the ledger
    /// ([`FaultFabric::lose_what_waits`]).
    fn lanes_lose(&mut self, from: NodeId, to: NodeId) -> usize {
        let lanes = self.lanes.as_mut().expect("a fabric with lanes");
        let keys = lanes.waiting.keys().copied();
        let keys: Vec<LaneKey> = keys.filter(|key| (key.0 == from) & (key.1 == to)).collect();
        let mut lost = 0;
        for key in keys {
            for (seq, _) in lanes.waiting.remove(&key).unwrap_or_default() {
                self.unacked.remove(seq);
                lost += 1;
            }
            lanes.retry_at.remove(&key);
        }
        self.stats.lost_for_good += lost as u64;
        lost
    }

    /// Is `id` down now: crashed, or killed.
    fn is_down(&self, id: NodeId) -> bool {
        self.endpoints.get(&id).is_some_and(|ep| ep.crashed)
    }

    /// An acked message leaves its lane's landed messages (nothing in today's mode).
    fn lane_acked(&mut self, msg: &Tracked) {
        let Some(lanes) = self.lanes.as_mut() else {
            return;
        };
        let key = (msg.from, msg.to, msg.class);
        let landed = lanes
            .landed
            .get_mut(&key)
            .expect("an acked message of a lane landed first");
        landed.retain(|seq| *seq != msg.global_seq);
        if landed.is_empty() {
            lanes.landed.remove(&key);
        }
    }

    /// Attempt delivery now: apply partition/drop/dup/death policies. Returns how
    /// many copies landed in the receiver's inbound.
    /// Bounce a `NodeUnreachable` notice for `msg` back to its sender (if alive; a crashed sender just
    /// misses it — counted, never silent). `notice_seq` is the bounced notice's OWN global_seq: the kill
    /// path passes the subject's seq (the subject is dropped, so there is nothing to evict); the flap path
    /// passes a FRESH seq (the subject is retained for redelivery, so its seq must survive the notice's ack).
    fn bounce_unreachable(&mut self, msg: &Tracked, notice_seq: u64) {
        let sender_alive = self
            .endpoints
            .get(&msg.from)
            .is_some_and(|sender| !sender.crashed);
        if sender_alive {
            let sender = self
                .endpoints
                .get_mut(&msg.from)
                .expect("sender liveness just checked");
            sender.delivered_total += 1;
            sender.inbound.push_back(Tracked {
                from: msg.to,
                to: msg.from,
                class: msg.class,
                bytes: vd_sim::io::bytes(Vec::new()),
                msg_id: msg.msg_id,
                global_seq: notice_seq,
                kind: TrackedKind::Notice {
                    dead: msg.to,
                    undelivered: msg.msg_id,
                },
            });
        } else {
            self.stats.notices_missed_by_crashed_sender += 1;
        }
    }

    fn deliver_attempt(&mut self, msg: Tracked, now: TickId) -> usize {
        let policy = self
            .policies
            .get(&(msg.from, msg.to))
            .copied()
            .unwrap_or_default();
        let seq = msg.global_seq;

        let receiver_killed = self.endpoints.get(&msg.to).is_none_or(|e| e.killed);
        if receiver_killed {
            // Permanent death: bounce NodeUnreachable to the sender + DROP the subject (loss-forever is a
            // kill-only property). The Notice reuses the subject's `seq` — safe BECAUSE the subject is
            // removed from `unacked` here, so there is no live seq for an ack to evict. (★ F8-16c: an attempt that was still on
            // its way when its message was acknowledged comes back too, and it is no message of the ledger any more: G-CLOCK-WAITS 2
            // found it counted twice.)
            let is_held = self.unacked.remove(seq).is_some();
            self.redeliver_at.remove(&seq);
            self.stats.unreachable_returned += u64::from(is_held);
            self.bounce_unreachable(&msg, seq);
            return 0;
        }

        // D-3 FLAP: a RECOVERABLE blip toward a still-ALIVE receiver (kill took precedence above). Bounce
        // NodeUnreachable to the sender but RETAIN the subject in `unacked` + reschedule it, so it
        // auto-redelivers once the window passes. The Notice carries a FRESH global_seq (NOT the subject's)
        // so draining+acking it cannot evict the subject's seq from `unacked` (else the redelivery the flap
        // promises would never fire — graft D).
        if policy.flap_until_tick.is_some_and(|until| now.0 < until.0) {
            self.redeliver_at
                .insert(seq, TickId(now.0 + self.retry_delay_ticks));
            let notice_seq = self.next_global_seq;
            self.next_global_seq += 1;
            self.bounce_unreachable(&msg, notice_seq);
            return 0;
        }

        let receiver_crashed = self.endpoints.get(&msg.to).is_none_or(|e| e.crashed);
        let blocked = policy.partitioned || receiver_crashed;
        let dropped = !blocked && self.rng.chance(policy.drop_p);
        if blocked || dropped {
            if dropped {
                self.stats.attempts_dropped += 1;
            }
            // Not delivered: leave in the unacked ledger; retry later.
            self.redeliver_at
                .insert(seq, TickId(now.0 + self.retry_delay_ticks));
            return 0;
        }

        // Receiver back-pressure: a full inbound buffer defers the delivery (held in
        // the unacked ledger, redelivered later) — the deterministic analog of a
        // full OS socket buffer. Never drops: conservation/wire-truth hold.
        let receiver_cap = self
            .endpoints
            .get(&msg.to)
            .map_or(0, |e| e.inbound_capacity);
        let receiver_len = self.endpoints.get(&msg.to).map_or(0, |e| e.inbound.len());
        if receiver_cap > 0 && receiver_len >= receiver_cap {
            self.stats.receiver_buffer_full += 1;
            self.redeliver_at
                .insert(seq, TickId(now.0 + self.retry_delay_ticks));
            return 0;
        }

        let copies = if self.rng.chance(policy.dup_p) {
            self.stats.attempts_duplicated += 1;
            2
        } else {
            1
        };
        // Delivered-but-not-acked still carries a redelivery deadline: if the
        // receiver crashes with this sitting undrained (PostInject), the retry
        // fires after resurrection — delivery is only final at ack_survivor.
        self.redeliver_at
            .insert(seq, TickId(now.0 + self.retry_delay_ticks));
        for _ in 0..copies {
            let receiver = self
                .endpoints
                .get_mut(&msg.to)
                .expect("receiver verified alive above");
            receiver.delivered_total += 1;
            receiver.inbound.push_back(msg.clone());
        }
        copies
    }
}

/// ★ THE LONGEST RELIABLE WORD (F8-15e, a review's finding; ruling PH83; the step 1 plan's §3.123 item 3 (e)): the frame of
/// a stream less what the mesh writes beside a word, each number of it at its longest. The mesh never sends a longer word.
/// No law bounds the children of a realm (SL9), so a word that names each of them can become too long. So a scenario that
/// sends such a word ends there, with the word's class and its two ends.
///
/// **Example.** Nine thousand ships stand round a planet, and the gateway tells a pilot the picture in one word. On the
/// real network the word never leaves, and the pilot sees the old picture for good.
pub const LONGEST_WORD_BYTES: usize = vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize - 64;

/// The most bytes that one message of the class `class` may have.
fn longest(class: MsgClass) -> usize {
    match class.reliability() {
        Reliability::Reliable => LONGEST_WORD_BYTES,
        Reliability::Unreliable => usize::MAX,
    }
}

/// One node's transport endpoint into the fabric.
#[derive(Debug)]
pub struct FabricTransport {
    local: NodeId,
    fabric: FaultFabric,
}

impl Transport for FabricTransport {
    // `_durability`: the fabric models the at-least-once oracle already — a Retained one-shot needs no extra
    // durable outbox here (behavior-identical to Ephemeral); R-6d durability is io-prod-only.
    fn send_durable(
        &mut self,
        to: NodeId,
        class: MsgClass,
        bytes: Bytes,
        _durability: vd_sim::io::Durability,
    ) -> Result<MsgId, SendError> {
        let (from, long) = (self.local, bytes.len());
        assert!(
            long <= longest(class),
            "no frame of the mesh holds this {class:?} word of {long} bytes from {from:?} to {to:?}"
        );
        let mut inner = self.fabric.lock();
        let policy = inner
            .policies
            .get(&(self.local, to))
            .copied()
            .unwrap_or_default();
        if inner.rng.chance(policy.send_reject_p) {
            inner.stats.send_rejected += 1;
            return Err(SendError::QueueFull(bytes));
        }
        Ok(inner.accept(self.local, to, class, bytes))
    }

    fn drain_inbound(&mut self) -> Vec<Inbound> {
        let mut inner = self.fabric.lock();
        let endpoint = inner
            .endpoints
            .get_mut(&self.local)
            .expect("transport endpoints are registered for life");
        let drained: Vec<Tracked> = endpoint.inbound.drain(..).collect();
        endpoint.drained_total += drained.len() as u64;
        let mut out = Vec::with_capacity(drained.len());
        let mut acks = Vec::new();
        for t in drained {
            acks.push(t.global_seq);
            out.push(decode_tracked(t));
        }
        endpoint.drained_pending_ack.extend(acks);
        out
    }

    fn local_id(&self) -> NodeId {
        self.local
    }

    /// ★ F8-16c: as the mesh counts it ([`FaultFabric::waits`]).
    fn waiting(&self, to: NodeId, class: MsgClass) -> usize {
        self.fabric.waits(self.local, to, class)
    }

    /// As the mesh reads its links: none with a node that is down, and none over a link that a fault cuts in one of its
    /// two directions.
    fn peer_link(&self, node: NodeId) -> PeerLink {
        let inner = self.fabric.lock();
        let Some(endpoint) = inner.endpoints.get(&node) else {
            return PeerLink::Unknown;
        };
        let cut = |from: NodeId, to: NodeId| {
            let policy = inner.policies.get(&(from, to)).copied().unwrap_or_default();
            let flaps = policy
                .flap_until_tick
                .is_some_and(|until| inner.now < until);
            policy.partitioned | flaps
        };
        if endpoint.crashed | cut(self.local, node) | cut(node, self.local) {
            PeerLink::Down
        } else {
            PeerLink::Up
        }
    }

    /// ★ H32: as the mesh says them, each link of this node that a silence ended since the last call. Nothing where a
    /// link has no life of its own.
    fn take_lost_links(&mut self) -> Vec<NodeId> {
        let mut inner = self.fabric.lock();
        let lanes = inner.lanes.as_mut();
        lanes
            .and_then(|lanes| lanes.lost.remove(&self.local))
            .unwrap_or_default()
    }
}

/// Reconstruct the typed Inbound from a tracked record.
fn decode_tracked(t: Tracked) -> Inbound {
    match t.kind {
        TrackedKind::Wire => Inbound::Wire {
            from: t.from,
            class: t.class,
            bytes: t.bytes,
        },
        TrackedKind::Notice { dead, undelivered } => Inbound::NodeUnreachable {
            to: dead,
            class: t.class,
            undelivered,
        },
        TrackedKind::Reached { peer } => Inbound::NodeReachable { node: peer },
    }
}

impl FaultFabric {
    /// The topology calls this after a node SURVIVED its step: everything it
    /// drained this step becomes durably acked (the at-least-once commit point).
    pub fn ack_survivor(&self, id: NodeId) {
        let mut inner = self.lock();
        let endpoint = inner
            .endpoints
            .get_mut(&id)
            .expect("ack target is a registered endpoint");
        let acks = std::mem::take(&mut endpoint.drained_pending_ack);
        for seq in acks {
            if let Some(msg) = inner.unacked.remove(seq) {
                inner.stats.acked += 1;
                inner.lane_acked(&msg);
            }
            // The redeliver_at deadline is left in place: the pump's due-retry scan
            // finds the seq acked (absent from `unacked`) and discards the deadline —
            // one cleanup path instead of two racing ones.
        }
    }

    /// ★ HOW MANY BYTES WAIT from `from` to `to` on `class` (the physics track's F8-16c, ruling PH83; the step 1 plan's §3.126, rule
    /// C-5): each message counts its payload and [`WAITING_FRAME_BYTES`](vd_sim::io::WAITING_FRAME_BYTES), from its send to the end of
    /// the step in which its receiver took it, as the mesh counts it.
    #[must_use]
    pub fn waits(&self, from: NodeId, to: NodeId, class: MsgClass) -> usize {
        let inner = self.lock();
        let waits = inner.unacked.waits.get(&(from, to, class));
        waits.copied().unwrap_or_default()
    }

    /// Ground-truth delivery accounting for one node (the WireMonitor's source).
    #[must_use]
    pub fn delivery_accounting(&self, id: NodeId) -> DeliveryAccounting {
        let inner = self.lock();
        inner
            .endpoints
            .get(&id)
            .map(|ep| DeliveryAccounting {
                delivered: ep.delivered_total,
                drained: ep.drained_total,
                cleared_by_crash: ep.cleared_by_crash,
                pending: ep.inbound.len() as u64,
            })
            .unwrap_or_default()
    }

    /// CONSERVATION: accepted == acked + unreachable + outstanding (in flight or
    /// awaiting retry or sitting undrained/unacked in an inbound). Checked by the
    /// oracle every step; a leak is a fabric bug, loudly.
    #[must_use]
    pub fn conservation_holds(&self) -> bool {
        let inner = self.lock();
        let outstanding = inner.unacked.messages.len() as u64;
        inner.stats.accepted
            == inner.stats.acked
                + inner.stats.unreachable_returned
                + inner.stats.dropped_with_sender
                + inner.stats.lost_for_good
                + outstanding
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: NodeId = NodeId(1);
    const B: NodeId = NodeId(2);

    fn perfect_pair() -> (FaultFabric, FabricTransport, FabricTransport) {
        let fabric = FaultFabric::new(11, 2);
        let a = fabric.register(A);
        let b = fabric.register(B);
        (fabric, a, b)
    }

    /// ★ G-WORD-FITS (F8-15e, a review's finding): the network takes the longest word that the mesh sends, and a datagram
    /// of any length; a reliable word that is one byte longer ends the scenario.
    #[test]
    fn g_word_fits_the_longest_word_of_the_mesh_passes() {
        let (fabric, mut a, mut b) = perfect_pair();
        let words = [
            (MsgClass::Control, LONGEST_WORD_BYTES),
            (MsgClass::RealmSnapshot, LONGEST_WORD_BYTES + 1),
        ];
        for (class, long) in words {
            a.send(B, class, vec![0; long].into()).expect("accepted");
        }
        assert_eq!(fabric.pump(TickId(1)), 2);
        assert_eq!(b.drain_inbound().len(), 2);
    }

    #[test]
    #[should_panic(expected = "no frame of the mesh holds this Saga word of 1048513 bytes")]
    fn g_word_fits_a_longer_word_ends_the_scenario() {
        let (_fabric, mut a, _b) = perfect_pair();
        let _ = a.send(B, MsgClass::Saga, vec![0; LONGEST_WORD_BYTES + 1].into());
    }

    #[test]
    fn perfect_link_delivers_next_tick_and_acks_on_survival() {
        let (fabric, mut a, mut b) = perfect_pair();
        a.send(B, MsgClass::Control, vec![7].into())
            .expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 1);
        let got = b.drain_inbound();
        assert_eq!(
            got,
            vec![Inbound::Wire {
                from: A,
                class: MsgClass::Control,
                bytes: vec![7].into()
            }]
        );
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
        assert_eq!(fabric.stats().acked, 1);
        // The acked message's redelivery deadline is discarded when it comes due —
        // no ghost retry of something already final.
        assert_eq!(fabric.pump(TickId(3)), 0);
        assert!(b.drain_inbound().is_empty());
    }

    /// ★ G-CLOCK-WAITS 2, THE FABRIC SAYS WHAT WAITS (the physics track's F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a);
    /// written before its run), as the mesh does, in both of its orders. Required, exact, in bytes of each class toward each peer: a
    /// message counts its payload and 64 bytes from its send to the end of the step in which its receiver took it. A receiver that
    /// crashes in that step did not take it. What is lost for good, and what comes back from a dead receiver, waits no more.
    ///
    /// PREDICTED before the rule: FAILS at the first reading: nothing waits.
    #[test]
    fn g_clock_waits_2_the_fabric_says_what_waits() {
        for fabric in [
            FaultFabric::build(11, 2, None),
            FaultFabric::with_lane_order(11, 2),
        ] {
            let (mut a, mut b) = (fabric.register(A), fabric.register(B));
            let waits = |a: &FabricTransport, b: &FabricTransport| {
                [
                    a.waiting(B, MsgClass::Membership),
                    a.waiting(B, MsgClass::Saga),
                    b.waiting(A, MsgClass::Membership),
                ]
            };
            let mut read = vec![waits(&a, &b)];
            for (class, long) in [
                (MsgClass::Membership, 10),
                (MsgClass::Membership, 20),
                (MsgClass::Saga, 5),
            ] {
                a.send(B, class, vec![7; long].into()).expect("accepted");
            }
            read.push(waits(&a, &b));
            fabric.pump(TickId(1));
            assert_eq!(b.drain_inbound().len(), 3);
            read.push(waits(&a, &b));
            fabric.ack_survivor(B);
            read.push(waits(&a, &b));
            // The receiver crashes in the step in which it takes the next one, and comes back.
            a.send(B, MsgClass::Membership, vec![7].into())
                .expect("accepted");
            fabric.pump(TickId(2));
            assert_eq!(b.drain_inbound().len(), 1);
            fabric.crash(B);
            read.push(waits(&a, &b));
            fabric.resurrect(B);
            for tick in 9..13 {
                fabric.pump(TickId(tick));
            }
            assert_eq!(b.drain_inbound().len(), 1, "it comes again");
            fabric.ack_survivor(B);
            read.push(waits(&a, &b));
            // The receiver dies for good, and what was for it comes back.
            a.send(B, MsgClass::Membership, vec![7].into())
                .expect("accepted");
            read.push(waits(&a, &b));
            fabric.kill(B);
            fabric.pump(TickId(20));
            read.push(waits(&a, &b));
            assert_eq!(
                read,
                [
                    [0, 0, 0],
                    [158, 69, 0],
                    [158, 69, 0],
                    [0, 0, 0],
                    [65, 0, 0],
                    [0, 0, 0],
                    [65, 0, 0],
                    [0, 0, 0],
                ],
                "[G-CLOCK-WAITS 2] at the start; three sent; taken; the step ended; taken in a crash; taken again; one more; its \
                 receiver died"
            );
            assert!(fabric.conservation_holds());
        }
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let _b = fabric.register(B);
        a.send(B, MsgClass::Membership, vec![7].into())
            .expect("accepted");
        let before = a.waiting(B, MsgClass::Membership);
        assert_eq!(fabric.lose_what_waits(A, B), 1);
        assert_eq!(
            (before, a.waiting(B, MsgClass::Membership)),
            (65, 0),
            "[G-CLOCK-WAITS 2] what waits before and behind a loss for good"
        );
    }

    /// ★ A KEPT MESSAGE SENT AGAIN (the physics track's slice 2, part 2d; G-RETIRED's harness): only the messages of the
    /// kept class are kept, in their order, until they are taken; a kept one sent again arrives as its sender's own
    /// message, and every send is counted.
    #[test]
    fn a_kept_message_is_sent_again_as_its_senders_own() {
        let (fabric, mut a, mut b) = perfect_pair();
        let wire = |from: NodeId, class: MsgClass, byte: u8| Inbound::Wire {
            from,
            class,
            bytes: vec![byte].into(),
        };
        // Nothing is kept before a scenario asks for it, and nothing after the copies are taken.
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        assert_eq!(fabric.take_sent(), vec![]);
        fabric.keep_sent(MsgClass::Saga);
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        a.send(B, MsgClass::Control, vec![3].into())
            .expect("accepted");
        b.send(A, MsgClass::Saga, vec![4].into()).expect("accepted");
        let kept = fabric.take_sent();
        a.send(B, MsgClass::Saga, vec![5].into()).expect("accepted");
        assert_eq!(fabric.take_sent(), vec![]);
        assert_eq!(
            kept,
            vec![
                SentCopy {
                    from: A,
                    to: B,
                    class: MsgClass::Saga,
                    bytes: vec![2].into()
                },
                SentCopy {
                    from: B,
                    to: A,
                    class: MsgClass::Saga,
                    bytes: vec![4].into()
                },
            ],
            "the two messages of the kept class, in the order of their sends"
        );

        fabric.pump(TickId(1));
        assert_eq!(b.drain_inbound().len(), 4);
        assert_eq!(a.drain_inbound(), vec![wire(B, MsgClass::Saga, 4)]);
        fabric.ack_survivor(A);
        fabric.ack_survivor(B);

        // The first kept message again: B gets it from A, and the counts of the sends and the acknowledgements agree.
        let again = fabric.send_again(&kept[0]);
        fabric.pump(TickId(2));
        assert_eq!(b.drain_inbound(), vec![wire(A, MsgClass::Saga, 2)]);
        fabric.ack_survivor(B);
        assert_eq!(
            (again, fabric.stats().accepted, fabric.stats().acked),
            (MsgId(4), 6, 6)
        );
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn reregister_rebuilds_a_node_for_a_kill_9() {
        // D-6: a rebuilt node reclaims its identity + peer links. Its undrained inbound is cleared (lost
        // with the dead process — the at-least-once ledger redelivers separately), `killed`/`crashed`
        // are reset, and a FRESH transport sends/receives anew. (The durable state survives in the
        // node's retained `Store` — what the rebuilt World re-hydrates from.)
        let (fabric, mut a, mut b) = perfect_pair();
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        fabric.pump(TickId(1)); // delivered to B's inbound (undrained)
        fabric.kill(B); // the orchestrator process dies
        let mut b2 = fabric.reregister(B); // a fresh process reclaims B
        assert!(
            b.drain_inbound().is_empty(),
            "the rebuild cleared the dead process's undrained inbound"
        );
        // The rebuilt endpoint is alive (un-killed) and sends.
        b2.send(A, MsgClass::Saga, vec![9].into())
            .expect("post-rebuild send accepted");
        fabric.pump(TickId(10));
        assert_eq!(
            a.drain_inbound().len(),
            1,
            "the rebuilt node sends + delivers over its fresh transport"
        );
    }

    #[test]
    fn crashed_sender_misses_the_notice_counted_never_silent() {
        // B is permanently dead AND A is crashed when the bounce fires: the notice
        // has nowhere to go — it is counted, and conservation still holds.
        let (fabric, mut a, _b) = perfect_pair();
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        fabric.kill(B);
        fabric.crash(A);
        fabric.pump(TickId(1));
        assert_eq!(fabric.stats().notices_missed_by_crashed_sender, 1);
        assert_eq!(fabric.stats().unreachable_returned, 1);
        assert!(fabric.conservation_holds());
        fabric.resurrect(A);
        assert!(a.drain_inbound().is_empty(), "the notice was never queued");
    }

    #[test]
    fn unacked_messages_redeliver_after_a_post_inject_crash() {
        // THE at-least-once guarantee: B crashes WITH the message in its inbound
        // (PostInject); after resurrection the message arrives again.
        let (fabric, mut a, mut b) = perfect_pair();
        a.send(B, MsgClass::Saga, vec![9].into()).expect("accepted");
        fabric.pump(TickId(1));
        // Delivered into B's inbound, but B crashes before stepping/acking.
        fabric.crash(B);
        assert!(fabric.is_crashed(B));
        assert!(b.drain_inbound().is_empty(), "crashed node has nothing");
        // Retry comes due; B resurrects; the message arrives again.
        fabric.resurrect(B);
        let mut redelivered = Vec::new();
        for t in 2..8 {
            fabric.pump(TickId(t));
            redelivered.extend(b.drain_inbound());
            if !redelivered.is_empty() {
                break;
            }
        }
        assert_eq!(
            redelivered,
            vec![Inbound::Wire {
                from: A,
                class: MsgClass::Saga,
                bytes: vec![9].into()
            }]
        );
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn is_dead_tracks_killed_crashed_and_resurrected() {
        // The dead-node-aware-oracle predicate (P3 crash matrix): dead while killed (permanent),
        // dead while crashed, NOT dead after resurrect. Both `killed || crashed` operands covered.
        let (fabric, _a, _b) = perfect_pair();
        assert!(!fabric.is_dead(A), "a live node is not dead");
        fabric.kill(A);
        assert!(fabric.is_dead(A), "a killed node is dead (permanent)");
        fabric.crash(B);
        assert!(fabric.is_dead(B), "a crashed node is dead");
        fabric.resurrect(B);
        assert!(
            !fabric.is_dead(B),
            "a resurrected (not-killed) node is no longer dead"
        );
        // A killed node STAYS dead through a resurrect attempt (kill is permanent).
        fabric.resurrect(A);
        assert!(fabric.is_dead(A), "resurrect does not revive a killed node");
    }

    #[test]
    fn killed_receiver_bounces_unreachable_to_the_sender() {
        let (fabric, mut a, _b) = perfect_pair();
        let sent = a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        fabric.kill(B);
        fabric.pump(TickId(1));
        let notices = a.drain_inbound();
        assert_eq!(
            notices,
            vec![Inbound::NodeUnreachable {
                to: B,
                class: MsgClass::Saga,
                undelivered: sent
            }]
        );
        fabric.ack_survivor(A);
        assert!(fabric.conservation_holds());
        assert_eq!(fabric.stats().unreachable_returned, 1);
    }

    #[test]
    fn partition_holds_messages_until_healed() {
        let (fabric, mut a, mut b) = perfect_pair();
        fabric.set_policy(
            A,
            B,
            LinkPolicy {
                partitioned: true,
                ..LinkPolicy::default()
            },
        );
        a.send(B, MsgClass::Control, vec![3].into())
            .expect("accepted");
        for t in 1..6 {
            fabric.pump(TickId(t));
            assert!(b.drain_inbound().is_empty(), "partitioned at tick {t}");
        }
        // Heal: delivery resumes via redelivery.
        fabric.set_policy(A, B, LinkPolicy::default());
        let mut got = Vec::new();
        for t in 6..12 {
            fabric.pump(TickId(t));
            got.extend(b.drain_inbound());
            if !got.is_empty() {
                break;
            }
        }
        assert_eq!(got.len(), 1, "healed partition delivers");
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn flap_bounces_unreachable_then_auto_redelivers_after_the_window() {
        // D-3 flap: a RECOVERABLE blip toward a still-ALIVE receiver. During the window each delivery
        // attempt bounces NodeUnreachable to the SENDER, but the subject is RETAINED and delivered to the
        // receiver once the window heals (the fresh-seq fix: the bounce never evicts the subject from the
        // unacked ledger). The deterministic in-process stand-in for an io-prod QUIC blip of a live peer.
        let (fabric, mut a, mut b) = perfect_pair();
        fabric.flap(A, B, TickId(4));
        // A B->A Wire (perfect link) so A's inbound carries a non-Notice too (covers both Inbound arms).
        b.send(A, MsgClass::Control, vec![1, 2].into()).expect("ok");
        a.send(B, MsgClass::Control, vec![7].into()).expect("ok");
        let mut notices = 0u32;
        for t in 1..4 {
            fabric.pump(TickId(t));
            assert!(
                b.drain_inbound().is_empty(),
                "the receiver is blocked during the flap at tick {t}"
            );
            for m in a.drain_inbound() {
                match m {
                    Inbound::NodeUnreachable { to, .. } => {
                        assert_eq!(to, B, "the bounce names the flapping peer");
                        notices += 1;
                    }
                    // The FaultFabric has no retry buffer, so it never sheds (R-4d M3) — a SendShed
                    // cannot arise. Folded with the delivered-normally arm (the B->A message): neither
                    // is a flap-notice, and a new Inbound variant still forces reconsideration.
                    Inbound::Wire { .. }
                    | Inbound::SendShed { .. }
                    | Inbound::PeerReset { .. }
                    | Inbound::NodeReachable { .. } => {}
                }
            }
            assert!(
                fabric.conservation_holds(),
                "conservation during flap at {t}"
            );
            assert!(
                !fabric.is_dead(B),
                "B stays ALIVE through the flap (recover, not kill)"
            );
        }
        assert!(
            notices >= 1,
            "the sender observed at least one NodeUnreachable blip"
        );
        // After the window heals: the SAME subject auto-redelivers to the receiver EXACTLY once (recover,
        // not loss). Ack what the receiver drains each tick (the at-least-once commit), so it is not
        // re-delivered — a fixed loop (no early break) keeps every iteration's branch covered.
        let mut delivered = 0usize;
        for t in 4..10 {
            fabric.pump(TickId(t));
            delivered += b.drain_inbound().len();
            fabric.ack_survivor(B);
        }
        assert_eq!(
            delivered, 1,
            "the subject delivers exactly once after the flap heals"
        );
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn a_kill_takes_precedence_over_a_flap_window() {
        // A receiver that is BOTH killed and flapping takes the PERMANENT kill path (subject dropped,
        // unreachable_returned increments) — flap is the recoverable case, kill is not.
        let (fabric, mut a, _b) = perfect_pair();
        fabric.flap(A, B, TickId(100));
        fabric.kill(B);
        a.send(B, MsgClass::Control, vec![1].into()).expect("ok");
        fabric.pump(TickId(1));
        assert_eq!(
            fabric.stats().unreachable_returned,
            1,
            "the kill path fired (not the flap, which would retain the subject)"
        );
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn drop_policy_loses_attempts_never_messages() {
        let (fabric, mut a, mut b) = perfect_pair();
        fabric.set_policy(
            A,
            B,
            LinkPolicy {
                drop_p: 0.7,
                ..LinkPolicy::default()
            },
        );
        a.send(B, MsgClass::Input, vec![5].into())
            .expect("accepted");
        let mut got = Vec::new();
        for t in 1..64 {
            fabric.pump(TickId(t));
            got.extend(b.drain_inbound());
            if !got.is_empty() {
                break;
            }
        }
        assert_eq!(got.len(), 1, "eventual delivery through redelivery");
        assert!(
            fabric.stats().attempts_dropped > 0,
            "drops actually happened"
        );
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn duplication_delivers_extra_copies() {
        let (fabric, mut a, mut b) = perfect_pair();
        fabric.set_policy(
            A,
            B,
            LinkPolicy {
                dup_p: 1.0,
                ..LinkPolicy::default()
            },
        );
        a.send(B, MsgClass::Control, vec![8].into())
            .expect("accepted");
        fabric.pump(TickId(1));
        assert_eq!(b.drain_inbound().len(), 2, "dup_p=1.0 doubles the attempt");
        assert_eq!(fabric.stats().attempts_duplicated, 1);
    }

    #[test]
    fn send_reject_policy_backpressures_synchronously() {
        let (fabric, mut a, _b) = perfect_pair();
        fabric.set_policy(
            A,
            B,
            LinkPolicy {
                send_reject_p: 1.0,
                ..LinkPolicy::default()
            },
        );
        let err = a
            .send(B, MsgClass::Input, vec![4].into())
            .expect_err("rejected");
        assert_eq!(
            err,
            SendError::QueueFull(vec![4].into()),
            "payload returned"
        );
        assert_eq!(fabric.stats().send_rejected, 1);
        assert!(
            fabric.conservation_holds(),
            "a rejection never enters the ledger"
        );
    }

    #[test]
    fn delay_policy_postpones_delivery_deterministically() {
        let (fabric, mut a, mut b) = perfect_pair();
        fabric.set_policy(
            A,
            B,
            LinkPolicy {
                max_extra_delay_ticks: 5,
                ..LinkPolicy::default()
            },
        );
        a.send(B, MsgClass::Control, vec![6].into())
            .expect("accepted");
        let mut arrival = None;
        for t in 1..10 {
            fabric.pump(TickId(t));
            if !b.drain_inbound().is_empty() {
                arrival = Some(t);
                break;
            }
        }
        let t = arrival.expect("delivered");
        assert!((1..=6).contains(&t), "within 1 + max extra delay");
    }

    #[test]
    fn same_seed_same_fault_tape() {
        let run = |seed: u64| -> (u64, u64) {
            let fabric = FaultFabric::new(seed, 2);
            let mut a = fabric.register(A);
            let mut b = fabric.register(B);
            fabric.set_policy(
                A,
                B,
                LinkPolicy {
                    drop_p: 0.5,
                    dup_p: 0.3,
                    max_extra_delay_ticks: 3,
                    ..LinkPolicy::default()
                },
            );
            for n in 0..16u8 {
                let _ = a.send(B, MsgClass::Input, vec![n].into());
            }
            let mut delivered = 0u64;
            for t in 1..32 {
                fabric.pump(TickId(t));
                delivered += b.drain_inbound().len() as u64;
                fabric.ack_survivor(B);
            }
            (delivered, fabric.stats().attempts_dropped)
        };
        assert_eq!(run(99), run(99), "identical fault tape from one seed");
    }

    #[test]
    fn a_bounded_receiver_defers_delivery_without_loss() {
        // B's inbound holds at most 2; A floods 5 — the overflow is held in the
        // unacked ledger and redelivered, NEVER dropped (conservation holds).
        let fabric = FaultFabric::new(7, 1);
        let mut a = fabric.register(A);
        let mut b = fabric.register_bounded(B, 2);
        for n in 0..5u8 {
            a.send(B, MsgClass::Snapshot, vec![n].into())
                .expect("accepted");
        }
        // First pump delivers up to the buffer cap; the rest defer.
        fabric.pump(TickId(1));
        let first = b.drain_inbound();
        assert!(first.len() <= 2);
        assert!(
            fabric.stats().receiver_buffer_full > 0,
            "back-pressure was exercised"
        );
        fabric.ack_survivor(B);
        // Drain over many ticks: every one of the 5 eventually arrives (no loss).
        let mut all = first;
        for t in 2..40 {
            fabric.pump(TickId(t));
            all.extend(b.drain_inbound());
            fabric.ack_survivor(B);
        }
        // No faults, no dup, no loss: exactly the 5 sent messages arrive (the
        // deferred ones via redelivery). All are Wire (this link never kills).
        assert_eq!(all.len(), 5, "all delivered, none lost, none duplicated");
        assert!(fabric.conservation_holds());
    }

    #[test]
    fn resurrect_does_not_revive_the_killed_and_unknowns_are_noops() {
        let (fabric, _a, _b) = perfect_pair();
        fabric.kill(B);
        fabric.resurrect(B);
        assert!(fabric.is_crashed(B), "killed is permanent");
        fabric.crash(NodeId(99));
        fabric.resurrect(NodeId(99));
        fabric.kill(NodeId(99));
        assert!(!fabric.is_crashed(NodeId(99)), "unknown nodes are no-ops");
    }

    #[test]
    #[should_panic(expected = "duplicate fabric registration")]
    fn duplicate_registration_panics() {
        let fabric = FaultFabric::new(1, 1);
        let _x = fabric.register(A);
        let _y = fabric.register(A);
    }

    // ★ THE TRANSPORT'S CONTRACT (S0, G-SWEEP; the physics track's step 1 plan, §3.87 section 5): the lane mode.

    const C: NodeId = NodeId(3);

    /// A wire message from `from` on `class` that carries one byte.
    fn wire(from: NodeId, class: MsgClass, byte: u8) -> Inbound {
        Inbound::Wire {
            from,
            class,
            bytes: vec![byte].into(),
        }
    }

    /// Two sends on one lane during a cut, the heal, and the order in which the receiver gets them.
    fn order_across_a_cut(fabric: &FaultFabric) -> Vec<Inbound> {
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        let cut = LinkPolicy {
            partitioned: true,
            ..LinkPolicy::default()
        };
        fabric.set_policy(A, B, cut);
        fabric.pump(TickId(1));
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        for t in 2..=4 {
            fabric.pump(TickId(t));
        }
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        for t in 5..=8 {
            fabric.pump(TickId(t));
        }
        fabric.set_policy(A, B, LinkPolicy::default());
        let mut got = Vec::new();
        for t in 9..=20 {
            fabric.pump(TickId(t));
            got.extend(b.drain_inbound());
            fabric.ack_survivor(B);
        }
        assert!(fabric.conservation_holds());
        got
    }

    /// ★ ONE LANE KEEPS ITS ORDER THROUGH A CUT, and today's fabric does not (the control): there each message retries on
    /// its own phase, so the second send comes first after the heal.
    #[test]
    fn a_lane_keeps_its_order_through_a_cut_and_todays_fabric_does_not() {
        let first = wire(A, MsgClass::Saga, 1);
        let second = wire(A, MsgClass::Saga, 2);
        assert_eq!(
            order_across_a_cut(&FaultFabric::with_lane_order(11, 5)),
            vec![first.clone(), second.clone()],
            "the lane's order"
        );
        // By its name, so that the audit's key (`VD_FABRIC_LANES`) does not change the control.
        assert_eq!(
            order_across_a_cut(&FaultFabric::with_own_retries(11, 5)),
            vec![second, first],
            "today's fabric reorders the lane"
        );
    }

    /// ★ A CRASH OF THE RECEIVER: the two messages that it lost come again first, in their order, and the one sent while it
    /// was down comes after them; the head's attempt while the receiver is down holds the lane.
    #[test]
    fn a_lane_keeps_its_order_through_a_crash_of_its_receiver() {
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 2, "both reach B's inbound");
        fabric.crash(B);
        a.send(B, MsgClass::Saga, vec![3].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(2)), 0, "the lane waits for its retry");
        assert_eq!(fabric.pump(TickId(3)), 0, "the head's attempt: B is down");
        fabric.resurrect(B);
        assert_eq!(fabric.pump(TickId(4)), 0, "the next retry is not due");
        assert_eq!(
            fabric.pump(TickId(5)),
            3,
            "the lost two first, then the third"
        );
        assert_eq!(
            b.drain_inbound(),
            vec![
                wire(A, MsgClass::Saga, 1),
                wire(A, MsgClass::Saga, 2),
                wire(A, MsgClass::Saga, 3)
            ]
        );
        fabric.ack_survivor(B);
        assert_eq!(fabric.delivery_accounting(B).cleared_by_crash, 2);
        assert_eq!(fabric.stats().acked, 3);
        assert!(fabric.conservation_holds());
    }

    /// ★ TWO LANES HAVE NO ORDER BETWEEN THEM: across seeds the receiver gets the three lanes in many orders, and each lane
    /// in its own order.
    #[test]
    fn two_lanes_have_no_order_between_them_and_each_keeps_its_own() {
        let control: Vec<Inbound> = (1..=3).map(|n| wire(A, MsgClass::Control, n)).collect();
        let saga: Vec<Inbound> = (11..=13).map(|n| wire(A, MsgClass::Saga, n)).collect();
        let other: Vec<Inbound> = (21..=23).map(|n| wire(C, MsgClass::Control, n)).collect();
        let mut places = std::collections::BTreeSet::new();
        for seed in 0..32 {
            let fabric = FaultFabric::with_lane_order(seed, 2);
            let mut a = fabric.register(A);
            let mut b = fabric.register(B);
            let mut c = fabric.register(C);
            for n in 0..3u8 {
                a.send(B, MsgClass::Control, vec![1 + n].into())
                    .expect("accepted");
                a.send(B, MsgClass::Saga, vec![11 + n].into())
                    .expect("accepted");
                c.send(B, MsgClass::Control, vec![21 + n].into())
                    .expect("accepted");
            }
            assert_eq!(fabric.pump(TickId(1)), 9);
            let got = b.drain_inbound();
            fabric.ack_survivor(B);
            let lane = |sent: &[Inbound]| -> Vec<Inbound> {
                got.iter().filter(|m| sent.contains(m)).cloned().collect()
            };
            assert_eq!(
                (lane(&control), lane(&saga), lane(&other)),
                (control.clone(), saga.clone(), other.clone()),
                "seed {seed}: each lane in its order"
            );
            places.insert(got.iter().position(|m| *m == control[0]));
            assert!(fabric.conservation_holds());
        }
        assert!(
            places.len() > 2,
            "the seeds draw many places for a lane's first message: {places:?}"
        );
    }

    /// ★ A RECEIVER GONE FOR GOOD: each message of its lane comes back to the sender as a notice, in the order of the
    /// sends, the one that was in its inbound first.
    #[test]
    fn a_receiver_gone_for_good_bounces_each_message_of_its_lane_in_order() {
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let _b = fabric.register(B);
        let notice = |undelivered| Inbound::NodeUnreachable {
            to: B,
            class: MsgClass::Saga,
            undelivered,
        };
        let first = a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 1, "the first reaches B's inbound");
        fabric.kill(B);
        let second = a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        let third = a.send(B, MsgClass::Saga, vec![3].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(2)), 0);
        assert_eq!(a.drain_inbound(), vec![], "the lane waits for its retry");
        assert_eq!(fabric.pump(TickId(3)), 0);
        assert_eq!(
            a.drain_inbound(),
            vec![notice(first), notice(second), notice(third)],
            "each message of the lane, in its order"
        );
        fabric.ack_survivor(A);
        assert_eq!(fabric.stats().unreachable_returned, 3);
        assert!(fabric.conservation_holds());
    }

    /// ★ A DROPPED ATTEMPT AND A FULL RECEIVER HOLD THE LANE: the second message waits behind the head, and comes after it.
    #[test]
    fn a_dropped_attempt_or_a_full_receiver_holds_its_lane() {
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let mut b = fabric.register_bounded(B, 1);
        let drop_all = LinkPolicy {
            drop_p: 1.0,
            ..LinkPolicy::default()
        };
        fabric.set_policy(A, B, drop_all);
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 0, "the head's attempt dropped");
        assert_eq!(
            fabric.stats().attempts_dropped,
            1,
            "one attempt: the second waits behind the head"
        );
        fabric.set_policy(A, B, LinkPolicy::default());
        assert_eq!(fabric.pump(TickId(2)), 0, "the retry is not due");
        assert_eq!(fabric.pump(TickId(3)), 1, "the bound of one takes the head");
        assert_eq!(fabric.stats().receiver_buffer_full, 1);
        assert_eq!(b.drain_inbound(), vec![wire(A, MsgClass::Saga, 1)]);
        fabric.ack_survivor(B);
        assert_eq!(fabric.pump(TickId(4)), 0);
        assert_eq!(fabric.pump(TickId(5)), 1);
        assert_eq!(b.drain_inbound(), vec![wire(A, MsgClass::Saga, 2)]);
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
    }

    /// ★ THE DELAY DRAW AND A DUPLICATE NEVER REORDER A LANE: twenty sends with delays of up to ten ticks come in their
    /// order, a duplicate right after its original.
    #[test]
    fn the_delay_draw_and_a_duplicate_never_reorder_a_lane() {
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        let slow = LinkPolicy {
            max_extra_delay_ticks: 10,
            dup_p: 0.5,
            ..LinkPolicy::default()
        };
        fabric.set_policy(A, B, slow);
        let mut got = Vec::new();
        let mut last_arrival = 0;
        for t in 1..=60u8 {
            if t <= 20 {
                a.send(B, MsgClass::Saga, vec![t].into()).expect("accepted");
            }
            fabric.pump(TickId(u64::from(t)));
            let drained = b.drain_inbound();
            last_arrival = if drained.is_empty() { last_arrival } else { t };
            got.extend(drained);
            fabric.ack_survivor(B);
        }
        got.dedup();
        let sent: Vec<Inbound> = (1..=20).map(|n| wire(A, MsgClass::Saga, n)).collect();
        assert_eq!(
            got, sent,
            "each message once, the duplicates folded, in the order of the sends"
        );
        assert!(
            fabric.stats().attempts_duplicated > 0,
            "the link duplicated"
        );
        assert!(
            last_arrival > 21,
            "the delays held the lane: the last came at {last_arrival}"
        );
        assert!(fabric.conservation_holds());
    }

    /// ★ A FLAP: the head's attempt bounces one notice to the sender, and after the window the lane comes in its order.
    #[test]
    fn a_flap_bounces_the_head_and_the_lane_resumes_in_order() {
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        fabric.flap(A, B, TickId(3));
        let first = a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 0);
        assert_eq!(
            a.drain_inbound(),
            vec![Inbound::NodeUnreachable {
                to: B,
                class: MsgClass::Saga,
                undelivered: first
            }],
            "one notice: the head's attempt"
        );
        fabric.ack_survivor(A);
        assert_eq!(fabric.pump(TickId(2)), 0);
        assert_eq!(
            fabric.pump(TickId(3)),
            2,
            "after the window, the lane in its order"
        );
        assert_eq!(
            b.drain_inbound(),
            vec![wire(A, MsgClass::Saga, 1), wire(A, MsgClass::Saga, 2)]
        );
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
    }

    /// ★ A REBUILT RECEIVER: the messages that the old process lost come again on each lane in their order; a lane toward
    /// another node keeps what it delivered.
    #[test]
    fn a_rebuilt_receiver_takes_its_lanes_again_in_order() {
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        a.send(B, MsgClass::Control, vec![2].into())
            .expect("accepted");
        b.send(A, MsgClass::Saga, vec![9].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 3);
        let mut b2 = fabric.reregister(B);
        a.send(B, MsgClass::Saga, vec![3].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(2)), 0, "the lanes wait for their retry");
        assert_eq!(fabric.pump(TickId(3)), 3);
        let got = b2.drain_inbound();
        fabric.ack_survivor(B);
        let saga: Vec<Inbound> = got
            .iter()
            .filter(|m| **m != wire(A, MsgClass::Control, 2))
            .cloned()
            .collect();
        assert_eq!(
            (got.len(), saga),
            (
                3,
                vec![wire(A, MsgClass::Saga, 1), wire(A, MsgClass::Saga, 3)]
            )
        );
        assert_eq!(a.drain_inbound(), vec![wire(B, MsgClass::Saga, 9)]);
        fabric.ack_survivor(A);
        assert_eq!(fabric.delivery_accounting(B).cleared_by_crash, 2);
        assert!(fabric.conservation_holds());
    }

    /// ★ A LOSS FOR GOOD (F8-16c): what waits on the lanes of one link in a cut never comes, the other direction and another
    /// peer lose nothing, and each later word comes behind the heal.
    #[test]
    fn what_a_long_cut_threw_away_never_comes() {
        const C: NodeId = NodeId(3);
        let fabric = FaultFabric::with_lane_order(11, 2);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        let mut c = fabric.register(C);
        let cut = |is_cut: bool| LinkPolicy {
            partitioned: is_cut,
            ..LinkPolicy::default()
        };
        fabric.set_policy(A, B, cut(true));
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        a.send(B, MsgClass::Control, vec![2].into())
            .expect("accepted");
        a.send(C, MsgClass::Saga, vec![3].into()).expect("accepted");
        b.send(A, MsgClass::Saga, vec![4].into()).expect("accepted");
        fabric.pump(TickId(1));
        assert_eq!(fabric.lose_what_waits(A, B), 2);
        assert_eq!(fabric.lose_what_waits(A, B), 0, "nothing waits any more");
        a.send(B, MsgClass::Saga, vec![5].into()).expect("accepted");
        fabric.set_policy(A, B, cut(false));
        for t in 2..6 {
            fabric.pump(TickId(t));
        }
        assert_eq!(b.drain_inbound(), vec![wire(A, MsgClass::Saga, 5)]);
        assert_eq!(c.drain_inbound(), vec![wire(A, MsgClass::Saga, 3)]);
        assert_eq!(a.drain_inbound(), vec![wire(B, MsgClass::Saga, 4)]);
        assert_eq!(fabric.stats().lost_for_good, 2);
        assert!(fabric.conservation_holds());
    }

    /// One seed, one order: the lane mode replays its draws.
    #[test]
    fn the_same_seed_draws_the_same_lane_order() {
        let run = |seed: u64| -> Vec<Inbound> {
            let fabric = FaultFabric::with_lane_order(seed, 2);
            let mut a = fabric.register(A);
            let mut b = fabric.register(B);
            fabric.set_policy(
                A,
                B,
                LinkPolicy {
                    drop_p: 0.3,
                    dup_p: 0.3,
                    max_extra_delay_ticks: 3,
                    ..LinkPolicy::default()
                },
            );
            for n in 0..8u8 {
                a.send(B, MsgClass::Saga, vec![n].into()).expect("accepted");
                a.send(B, MsgClass::Control, vec![100 + n].into())
                    .expect("accepted");
            }
            let mut got = Vec::new();
            for t in 1..40 {
                fabric.pump(TickId(t));
                got.extend(b.drain_inbound());
                fabric.ack_survivor(B);
            }
            got
        };
        assert_eq!(run(99), run(99), "one seed, one order");
    }

    // ★ S0's H20: THE SHIPPED MESH'S RE-DIALS (the physics track's step 1 plan, §3.88).

    /// The re-dials of the tests: 1, 3, 7 and 15 ticks after the first held attempt, then every 10 ticks; the notices
    /// from the third re-dial on. A cut is known at the first held attempt, and the peer gets one notice.
    fn test_redial() -> Redial {
        Redial {
            fires: vec![1, 3, 7, 15],
            then_every: 10,
            first_notice: 3,
            link_lives: 0,
            each_lane: false,
        }
    }

    /// A cut of one direction of a link.
    fn cut() -> LinkPolicy {
        LinkPolicy {
            partitioned: true,
            ..LinkPolicy::default()
        }
    }

    /// Pump the ticks `from..=to`, and collect each notice that A drains, with its tick.
    fn notices_of_a(
        fabric: &FaultFabric,
        a: &mut FabricTransport,
        from: u64,
        to: u64,
    ) -> Vec<(u64, Inbound)> {
        let mut got = Vec::new();
        for t in from..=to {
            fabric.pump(TickId(t));
            got.extend(a.drain_inbound().into_iter().map(|notice| (t, notice)));
            fabric.ack_survivor(A);
        }
        got
    }

    /// ★ A REDIAL COUNTS ITS LISTED RE-DIALS, THEN ONE AT EACH CAP; with no list, one at each cap from the first held
    /// attempt, and a cap of nought counts as one tick.
    #[test]
    fn a_redial_counts_its_listed_fires_and_then_its_cap() {
        let redial = Redial {
            fires: vec![1, 3, 7],
            then_every: 100,
            ..test_redial()
        };
        let counts: Vec<usize> = [0, 1, 2, 3, 6, 7, 106, 107, 307]
            .iter()
            .map(|elapsed| redial.fired_within(*elapsed))
            .collect();
        assert_eq!(counts, vec![0, 1, 1, 2, 2, 3, 3, 4, 6]);
        let bare = Redial {
            fires: Vec::new(),
            then_every: 0,
            first_notice: 1,
            ..test_redial()
        };
        assert_eq!((bare.fired_within(0), bare.fired_within(5)), (0, 5));
    }

    /// ★ H32 (F8-15a; the physics track's step 1 plan, §3.118 item 3 (c) and (d)): A LINK THAT STOOD OUTLIVES THE
    /// SILENCE OF ITS PEER, AND THE PEER GETS ONE NOTICE FOR ALL ITS LANES. A cut shorter than the link's life gives no
    /// notice. Where the silence ended the link, the re-dials count from the next held attempt; a crashed peer is as
    /// silent as a cut one. ★ And part (o): the first delivery after a notice takes the notice back, once.
    #[test]
    fn a_link_that_stood_outlives_the_silence_of_its_peer() {
        let redial = Redial {
            link_lives: 20,
            ..test_redial()
        };
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, redial);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 1, "the link stands");
        fabric.set_policy(A, B, cut());
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        let control = a
            .send(B, MsgClass::Control, vec![3].into())
            .expect("accepted");
        let notice = |undelivered| Inbound::NodeUnreachable {
            to: B,
            class: MsgClass::Control,
            undelivered,
        };
        assert_eq!(
            notices_of_a(&fabric, &mut a, 2, 48),
            vec![
                (29, notice(control)),
                (37, notice(control)),
                (47, notice(control))
            ],
            "the link ends at tick 21, the next attempt at tick 22; the re-dials 7, 15 and 25 ticks after it"
        );
        assert_eq!(
            (
                a.take_lost_links(),
                a.take_lost_links(),
                b.take_lost_links()
            ),
            (vec![B], vec![], vec![]),
            "the lost link is said once, to the one that had it"
        );
        fabric.set_policy(A, B, LinkPolicy::default());
        assert_eq!(fabric.pump(TickId(49)), 0, "the retry is not due");
        assert_eq!(fabric.pump(TickId(50)), 2, "the link stands again");
        let reached = || vec![Inbound::NodeReachable { node: B }];
        assert_eq!(a.drain_inbound(), reached(), "the notices are taken back");
        fabric.ack_survivor(A);
        assert_eq!(b.drain_inbound().len(), 3);
        fabric.ack_survivor(B);
        fabric.set_policy(B, A, cut());
        a.send(B, MsgClass::Control, vec![4].into())
            .expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a, 51, 60),
            vec![],
            "the way back is cut: the message lands, and nobody is told"
        );
        assert_eq!(b.drain_inbound().len(), 1);
        fabric.ack_survivor(B);
        fabric.set_policy(B, A, LinkPolicy::default());
        fabric.pump(TickId(61));
        fabric.crash(B);
        let last = a
            .send(B, MsgClass::Control, vec![5].into())
            .expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a, 62, 89),
            vec![(89, notice(last))],
            "a crashed peer: the link ends at tick 81, the next attempt at tick 82"
        );
        fabric.resurrect(B);
        assert_eq!(fabric.pump(TickId(90)), 1);
        assert_eq!(a.drain_inbound(), reached());
        fabric.ack_survivor(A);
        assert_eq!(b.drain_inbound().len(), 1);
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
    }

    /// ★ NO NOTICE, NO WORD THAT TAKES IT BACK (F8-15a, part (o)): a cut that ends before the third re-dial gave no
    /// notice, and poses alone, which are lost and never missed, give none however long the cut is. The delivery after
    /// either says nothing to the sender.
    #[test]
    fn a_peer_that_no_notice_named_is_not_said_to_be_reached_again() {
        for (class, length) in [(MsgClass::Saga, 6), (MsgClass::Snapshot, 40)] {
            let fabric = FaultFabric::with_lane_order_and_redial(11, 2, test_redial());
            let mut a = fabric.register(A);
            let mut b = fabric.register(B);
            fabric.set_policy(A, B, cut());
            a.send(B, class, vec![1].into()).expect("accepted");
            assert_eq!(notices_of_a(&fabric, &mut a, 1, length), vec![]);
            fabric.set_policy(A, B, LinkPolicy::default());
            assert_eq!(
                notices_of_a(&fabric, &mut a, length + 1, length + 3),
                vec![]
            );
            assert_eq!(b.drain_inbound(), vec![wire(A, class, 1)], "it landed");
        }
    }

    /// ★ A CUT IN THE REDIAL, IN THE FORM BEFORE F8-15a ([`Redial::each_lane`]): from the third re-dial on, the sender
    /// gets one notice for each reliable lane that holds a message, and the notice names the lane's head (the
    /// snapshot's lane gives none); the messages stay and land after the heal, each lane in its order; a delivery
    /// starts the count again. The control: the lanes without a redial give no notice.
    #[test]
    fn a_cut_in_the_redial_notices_each_held_reliable_lane_and_holds_its_messages() {
        let each_lane = Redial {
            each_lane: true,
            ..test_redial()
        };
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, each_lane);
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        fabric.set_policy(A, B, cut());
        let saga = a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        let control = a
            .send(B, MsgClass::Control, vec![3].into())
            .expect("accepted");
        a.send(B, MsgClass::Snapshot, vec![4].into())
            .expect("accepted");
        let notice = |class, undelivered| Inbound::NodeUnreachable {
            to: B,
            class,
            undelivered,
        };
        let round = |t: u64| {
            vec![
                (t, notice(MsgClass::Control, control)),
                (t, notice(MsgClass::Saga, saga)),
            ]
        };
        assert_eq!(
            notices_of_a(&fabric, &mut a, 1, 26),
            [round(8), round(16), round(26)].concat(),
            "the first held attempt at tick 1; the re-dials 7, 15 and 25 ticks after it"
        );
        assert_eq!(b.drain_inbound(), vec![], "the cut holds every lane");
        assert_eq!(fabric.stats().redial_notices, 6);
        fabric.set_policy(A, B, LinkPolicy::default());
        assert_eq!(
            fabric.pump(TickId(27)),
            4,
            "the next retry delivers each lane"
        );
        let got = b.drain_inbound();
        fabric.ack_survivor(B);
        let sent_saga = [wire(A, MsgClass::Saga, 1), wire(A, MsgClass::Saga, 2)];
        let saga_lane: Vec<Inbound> = got
            .iter()
            .filter(|m| sent_saga.contains(m))
            .cloned()
            .collect();
        assert_eq!((got.len(), saga_lane), (4, sent_saga.to_vec()));
        assert_eq!(
            notices_of_a(&fabric, &mut a, 28, 60),
            vec![],
            "a delivery ends the re-dials, and that form took no notice back"
        );
        fabric.set_policy(A, B, cut());
        let again = a.send(B, MsgClass::Saga, vec![5].into()).expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a, 61, 68),
            vec![(68, notice(MsgClass::Saga, again))],
            "the count starts again at the next held attempt"
        );
        assert!(fabric.conservation_holds());
        let lanes_only = FaultFabric::with_lane_order(11, 2);
        let mut a2 = lanes_only.register(A);
        let _b2 = lanes_only.register(B);
        lanes_only.set_policy(A, B, cut());
        a2.send(B, MsgClass::Saga, vec![1].into())
            .expect("accepted");
        assert_eq!(
            notices_of_a(&lanes_only, &mut a2, 1, 26),
            vec![],
            "the control: no redial, no notice"
        );
    }

    /// ★ A CRASHED RECEIVER IN THE REDIAL: its lane is held and noticed as a cut's lane is, and lands after the receiver
    /// comes back.
    #[test]
    fn a_crashed_receiver_in_the_redial_is_noticed_and_takes_its_lane_after_it_comes_back() {
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, test_redial());
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        fabric.crash(B);
        let first = a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a, 1, 8),
            vec![(
                8,
                Inbound::NodeUnreachable {
                    to: B,
                    class: MsgClass::Saga,
                    undelivered: first
                }
            )]
        );
        fabric.resurrect(B);
        assert_eq!(fabric.pump(TickId(9)), 1, "the retry at tick 9 delivers");
        assert_eq!(a.drain_inbound(), vec![Inbound::NodeReachable { node: B }]);
        fabric.ack_survivor(A);
        assert_eq!(b.drain_inbound(), vec![wire(A, MsgClass::Saga, 1)]);
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
    }

    /// ★ A DEAD RECEIVER IN THE REDIAL: nothing bounces — the lane is held and noticed, as the shipped mesh keeps its
    /// window — and a rebuilt process takes the lane in its order. The control is
    /// `a_receiver_gone_for_good_bounces_each_message_of_its_lane_in_order`: the lanes without a redial bounce it.
    #[test]
    fn a_dead_receiver_in_the_redial_holds_its_lane_until_a_rebuild() {
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, test_redial());
        let mut a = fabric.register(A);
        let _b = fabric.register(B);
        let first = a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        assert_eq!(fabric.pump(TickId(1)), 1, "the first reaches B's inbound");
        fabric.kill(B);
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a, 2, 10),
            vec![(
                10,
                Inbound::NodeUnreachable {
                    to: B,
                    class: MsgClass::Saga,
                    undelivered: first
                }
            )],
            "the lost first heads the lane: held at tick 3, noticed 7 ticks later"
        );
        assert_eq!(fabric.stats().unreachable_returned, 0, "nothing bounced");
        let mut b2 = fabric.reregister(B);
        assert_eq!(
            fabric.pump(TickId(11)),
            2,
            "the rebuilt process takes the lane at its retry"
        );
        assert_eq!(
            b2.drain_inbound(),
            vec![wire(A, MsgClass::Saga, 1), wire(A, MsgClass::Saga, 2)]
        );
        fabric.ack_survivor(B);
        assert!(fabric.conservation_holds());
    }

    /// ★ A CRASHED SENDER MISSES THE NOTICES OF ITS RE-DIALS (counted, never silent), as it misses a bounce.
    #[test]
    fn a_crashed_sender_misses_the_notices_of_its_redials() {
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, test_redial());
        let mut a = fabric.register(A);
        let _b = fabric.register(B);
        fabric.set_policy(A, B, cut());
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        fabric.pump(TickId(1));
        fabric.crash(A);
        for t in 2..=8 {
            fabric.pump(TickId(t));
        }
        let stats = fabric.stats();
        assert_eq!(
            (stats.redial_notices, stats.notices_missed_by_crashed_sender),
            (1, 1),
            "the re-dial gave its notice, and the crashed sender missed it"
        );
        fabric.resurrect(A);
        assert_eq!(a.drain_inbound(), vec![]);
        assert!(fabric.conservation_holds());
    }

    /// ★ A REBUILT SENDER DIALS WITH A FRESH BACKOFF: its next held attempt starts the count again. (S0's H22: the old
    /// process's held message died with it, so the new process's own message heads the lane.)
    #[test]
    fn a_rebuilt_sender_counts_its_redials_again() {
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, test_redial());
        let mut a = fabric.register(A);
        let _b = fabric.register(B);
        fabric.set_policy(A, B, cut());
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a, 1, 20).len(),
            2,
            "the re-dials 7 and 15 ticks after tick 1"
        );
        let mut a2 = fabric.reregister(A);
        assert_eq!(
            fabric.stats().dropped_with_sender,
            1,
            "the old process's message died with it"
        );
        let second = a2
            .send(B, MsgClass::Saga, vec![2].into())
            .expect("accepted");
        assert_eq!(
            notices_of_a(&fabric, &mut a2, 21, 28),
            vec![(
                28,
                Inbound::NodeUnreachable {
                    to: B,
                    class: MsgClass::Saga,
                    undelivered: second
                }
            )],
            "held again at tick 21; the third re-dial 7 ticks later, not the old count's at tick 26"
        );
        assert!(fabric.conservation_holds());
    }

    /// ★ S0's H22: A KILLED SENDER IN THE REDIAL TAKES ITS HELD MESSAGES WITH IT: after the heal its receiver takes none
    /// of them, and the ledger counts them. The control: the lanes without a redial deliver them after the heal (the
    /// lanes before H22).
    #[test]
    fn a_killed_sender_in_the_redial_takes_its_held_messages_with_it() {
        let held_and_healed = |fabric: &FaultFabric| {
            let mut a = fabric.register(A);
            let mut b = fabric.register(B);
            fabric.set_policy(A, B, cut());
            a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
            a.send(B, MsgClass::Membership, vec![2].into())
                .expect("accepted");
            for t in 1..=3 {
                fabric.pump(TickId(t));
            }
            fabric.kill(A);
            fabric.set_policy(A, B, LinkPolicy::default());
            for t in 4..=8 {
                fabric.pump(TickId(t));
            }
            let got = b.drain_inbound();
            fabric.ack_survivor(B);
            assert!(fabric.conservation_holds());
            (got.len(), fabric.stats().dropped_with_sender)
        };
        assert_eq!(
            held_and_healed(&FaultFabric::with_lane_order_and_redial(
                11,
                2,
                test_redial()
            )),
            (0, 2),
            "the redial: the dead process's two messages never land"
        );
        assert_eq!(
            held_and_healed(&FaultFabric::with_lane_order(11, 2)),
            (2, 0),
            "the control: the lanes without a redial deliver them after the heal"
        );
    }

    /// ★ S0's H22: A CRASHED SENDER IN THE REDIAL SENDS NOTHING WHILE IT IS DOWN: a process that comes back with its
    /// memory sends its held message then, and a rebuilt process never sends it.
    #[test]
    fn a_crashed_sender_in_the_redial_sends_nothing_while_it_is_down() {
        let fabric = FaultFabric::with_lane_order_and_redial(11, 2, test_redial());
        let mut a = fabric.register(A);
        let mut b = fabric.register(B);
        a.send(B, MsgClass::Saga, vec![1].into()).expect("accepted");
        fabric.crash(A);
        for t in 1..=3 {
            assert_eq!(fabric.pump(TickId(t)), 0, "a crashed sender sends nothing");
        }
        fabric.resurrect(A);
        assert_eq!(
            fabric.pump(TickId(4)),
            1,
            "the process came back with its memory"
        );
        assert_eq!(b.drain_inbound(), vec![wire(A, MsgClass::Saga, 1)]);
        fabric.ack_survivor(B);
        a.send(B, MsgClass::Saga, vec![2].into()).expect("accepted");
        fabric.crash(A);
        assert_eq!(fabric.pump(TickId(5)), 0);
        let _a2 = fabric.reregister(A);
        assert_eq!(
            fabric.pump(TickId(6)),
            0,
            "the rebuilt process never sends the old one's message"
        );
        assert_eq!(fabric.stats().dropped_with_sender, 1);
        assert!(fabric.conservation_holds());
    }
}
