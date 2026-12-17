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

use std::collections::{BTreeMap, VecDeque};

use vd_core::rng::SplitMix64;
use vd_core::{MsgId, NodeId, TickId};
use vd_sim::io::{Bytes, Inbound, MsgClass, SendError, Transport};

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

#[derive(Debug)]
struct FabricInner {
    endpoints: BTreeMap<NodeId, NodeEndpoint>,
    policies: BTreeMap<(NodeId, NodeId), LinkPolicy>,
    /// (deliver_tick, global_seq) -> attempt. BTreeMap = deterministic release order.
    inflight: BTreeMap<(TickId, u64), Tracked>,
    /// Accepted, not yet acked: the at-least-once ledger (keyed by global_seq).
    unacked: BTreeMap<u64, Tracked>,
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
}

/// The fabric: cloneable handle (one shared instance per topology).
#[derive(Clone, Debug)]
pub struct FaultFabric {
    inner: std::sync::Arc<std::sync::Mutex<FabricInner>>,
}

impl FaultFabric {
    #[must_use]
    pub fn new(seed: u64, retry_delay_ticks: u64) -> FaultFabric {
        FaultFabric {
            inner: std::sync::Arc::new(std::sync::Mutex::new(FabricInner {
                endpoints: BTreeMap::new(),
                policies: BTreeMap::new(),
                inflight: BTreeMap::new(),
                unacked: BTreeMap::new(),
                redeliver_at: BTreeMap::new(),
                rng: SplitMix64::new(seed),
                now: TickId(0),
                next_global_seq: 0,
                retry_delay_ticks: retry_delay_ticks.max(1),
                stats: FabricStats::default(),
                kept: None,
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

    /// Permanently kill a node: pending and future traffic toward it bounces back
    /// to senders as `NodeUnreachable`.
    pub fn kill(&self, id: NodeId) {
        let mut inner = self.lock();
        if let Some(ep) = inner.endpoints.get_mut(&id) {
            ep.killed = true;
            ep.crashed = true;
        }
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
            if let Some(msg) = inner.unacked.get(&seq).cloned() {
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
        self.unacked.insert(global_seq, msg.clone());
        let now = self.now;
        self.schedule_attempt(msg, now);
        msg_id
    }

    /// Queue one delivery attempt, applying delay policy.
    fn schedule_attempt(&mut self, msg: Tracked, now: TickId) {
        let policy = self
            .policies
            .get(&(msg.from, msg.to))
            .copied()
            .unwrap_or_default();
        let extra = if policy.max_extra_delay_ticks > 0 {
            self.rng.range_u64(0, policy.max_extra_delay_ticks + 1)
        } else {
            0
        };
        let deliver_at = TickId(now.0 + 1 + extra);
        self.inflight.insert((deliver_at, msg.global_seq), msg);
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
            // removed from `unacked` here, so there is no live seq for an ack to evict.
            self.unacked.remove(&seq);
            self.redeliver_at.remove(&seq);
            self.stats.unreachable_returned += 1;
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
            if inner.unacked.remove(&seq).is_some() {
                inner.stats.acked += 1;
            }
            // The redeliver_at deadline is left in place: the pump's due-retry scan
            // finds the seq acked (absent from `unacked`) and discards the deadline —
            // one cleanup path instead of two racing ones.
        }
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
        let outstanding = inner.unacked.len() as u64;
        inner.stats.accepted == inner.stats.acked + inner.stats.unreachable_returned + outstanding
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
                    Inbound::Wire { .. } | Inbound::SendShed { .. } | Inbound::PeerReset { .. } => {
                    }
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
}
