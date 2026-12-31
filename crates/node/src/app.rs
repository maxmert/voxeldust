//! `build_app(NodeKind, cfg, io)` and THE deterministic unit of progress:
//! `ShardNode::step_tick` (`docs/design/test_harness.md` §0/§2).
//!
//! ONE library constructs every node kind (HR3). A node is a private
//! `bevy_ecs::World` + a single-threaded `Schedule` + the injected I/O — its only
//! public surface is `step_tick() -> TickReport`. There is NO async here and NO
//! pacing: production pacing lives behind the io-prod seam; the test topology calls
//! `step_tick` directly on a virtual clock.
//!
//! Per the user mandate, P0 registers ZERO gameplay systems: kinds differ only in
//! their (validated) capability configuration. Feature systems attach by capability
//! in later phases through the same `build_app` — never by matching on a kind.
//!
//! Tick shape (fixed): drain inbound → run schedule → flush outbound. The schedule
//! reads `InboundBox` and writes `OutboundBox`; the transport is never visible to
//! systems (sealed shards: the flow encoder + `Transport::send` are the only egress).
//!
//! COVERAGE NOTE: `ShardNode<T>` is generic; per the branchless-shim discipline all
//! branching lives in monomorphic helpers over `&mut dyn Transport`.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::{Schedule, World};
use bevy_ecs::schedule::SystemKey;
use vd_core::{NodeId, TickId};
use vd_sim::capability::NodeKind;
use vd_sim::io::{
    Bytes, Durability, Inbound, MsgClass, Reliability, SendError, Transport, waiting_weight,
};
// The per-tick runtime resources live in vd-sim (shared with feature systems and
// the connection plane); re-exported here so node-level callers keep one path.
pub use vd_sim::runtime::{
    ClockSample, EndedPeers, InboundBox, LostWord, LostWords, NodeIdentity, OutboundBox,
    OutboundStagingCap,
};

use crate::peer_book::PeerBook;

/// Static node configuration (operational values arrive via config structs, never
/// inline literals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeConfig {
    pub node_id: NodeId,
    pub kind: NodeKind,
}

/// What one tick did — the per-tick observability record (R10: structured signals,
/// not log archaeology) and the harness's per-step observation hook.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TickReport {
    pub tick: TickId,
    /// How many computers have a frame that waits because the transport has no address of them. The orchestrator is
    /// asked about each of them ([`PeerBook`]).
    pub unknown_peers: usize,
    /// Inbound messages drained at tick start.
    pub drained: usize,
    /// Outbound messages accepted by the transport.
    pub sent: usize,
    /// Outbound messages refused with `QueueFull` and CARRIED OVER for retry next
    /// tick (back-pressure; counted, never silent). Excludes any frames shed to the
    /// staging cap — see `staging_shed`.
    pub backpressured: usize,
    /// Outbound frames SHED because the carried-over staging exceeded
    /// [`OutboundStagingCap`] of its peer (the loud overload-ALERT drop; oldest-first). Nonzero
    /// only where a peer takes nothing for many ticks — never in healthy operation, and never
    /// a frame of the Bulk lane (F8-15d). This is the TOTAL shed (the frames that pass and the reliable
    /// ones); the reliable subset is broken out as [`Self::reliable_shed`].
    pub staging_shed: usize,
    /// The RELIABLE subset of `staging_shed` — a catastrophic drop of a Saga/Control/
    /// Membership frame (a lost transfer command, a stranded post-commit `OpenInputSlot`,
    /// a dropped resume `SessionInput`), NOT a benign latest-wins Snapshot/Input shed, nor a passing word's.
    /// Surfaced as its OWN machine-observable counter (matching `BoundedInbox`'s
    /// `dropped_reliable`/`dropped_unreliable` split) so an oracle/admin can gate
    /// `reliable_shed == 0` on any healthy run — a reliable post-commit shed must never
    /// be indistinguishable from a dropped snapshot. MUST be 0 in zero-fault operation.
    pub reliable_shed: usize,
    /// Staged frames DROPPED because their peer was forgotten this tick ([`OutboundBox::forget_peer`]):
    /// a consumer ended its relationship with that peer (a gateway closed a dead client's session),
    /// so the frames were for nobody. ★ F8-15b: and the frames toward a computer that ended ([`PeerBook`]). Deliberate
    /// and counted; distinct from `staging_shed`, which is an overload alert.
    pub forgotten: usize,
    /// `NodeUnreachable` notices observed among the drained inbound.
    pub unreachable: usize,
    /// `SendShed` notices observed among the drained inbound (R-4d M3): a LOCAL send the
    /// transport refused for good — a frame past the size of a frame (F8-15a: a full lane makes its
    /// sender wait and sheds nothing). Counted SEPARATELY
    /// from `unreachable` because a shed is NOT a peer-unreachability (the peer may be alive):
    /// conflating them here would re-introduce, at the reporting layer, the exact ambiguity M3
    /// removes at the routing layer. MUST be 0 on a healthy run.
    pub shed: usize,
}

/// A node: private world, single-threaded schedule, injected transport.
pub struct ShardNode<T: Transport> {
    world: World,
    schedule: Schedule,
    transport: T,
    tick: TickId,
    /// How many periods passed since the last tick ([`ShardNode::periods_passed`]).
    passed: u64,
}

/// Construct a node. Kinds carry VALIDATED capability profiles (`ShardProfile::build`
/// already failed loud on incoherence); P0 attaches no systems for any kind.
pub fn build_app<T: Transport>(cfg: NodeConfig, transport: T) -> ShardNode<T> {
    let mut world = World::new();
    world.insert_resource(InboundBox::default());
    world.insert_resource(OutboundBox::default());
    world.insert_resource(PeerBook::default());
    world.insert_resource(EndedPeers::default());
    world.insert_resource(LostWords::default());
    world.insert_resource(OutboundStagingCap::default());
    world.insert_resource(ClockSample::default());
    world.insert_resource(NodeIdentity {
        node_id: cfg.node_id,
        kind: cfg.kind,
    });

    let schedule = vd_sim::schedule::tick_schedule();

    ShardNode {
        world,
        schedule,
        transport,
        tick: TickId(0),
        passed: 1,
    }
}

/// The mid-tick handoff (D-beta): the [`TickReport`] fields FIXED by
/// [`run_schedule`](ShardNode::run_schedule) before the outbox is flushed. Opaque by design — a
/// durability-aware bin holds it across a wait-for-durable, then hands it to
/// [`flush_outbox`](ShardNode::flush_outbox), without inspecting it. No derives: it is never formatted
/// or compared, so it adds no coverable surface (HR5).
pub struct TickPrologue {
    tick: TickId,
    drained: usize,
    unreachable: usize,
    shed: usize,
}

impl<T: Transport> ShardNode<T> {
    /// ★ THE NEXT TICK COMES `passed` PERIODS BEHIND THE LAST ONE (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2): the
    /// program that paces this node says so where a tick ran over its period or the computer hung. Nobody says it on schedule:
    /// then it is one.
    ///
    /// **Example.** A planet's computer reads a slow disk for 300 ms at 20 ticks a second. The next tick is six periods behind
    /// the last one, and the planet and each player on it go on by six. Before, that time was lost, and the planet's clock
    /// stood until the orchestrator's next word.
    pub fn periods_passed(&mut self, passed: u32) {
        self.passed = u64::from(passed);
    }

    /// The FIRST half of a tick (D-beta): advance the local tick, drain inbound, and run the schedule —
    /// which, on the orchestrator, includes the group-commit barrier that STAGES + submits this tick's
    /// durable batch. The outbox is NOT sent here; that is [`flush_outbox`](Self::flush_outbox), split out
    /// so a durability-aware bin can interpose a wait-for-durable between the two (persist-before-effect:
    /// no effect leaves the node before the state authorizing it is durable — D-gamma's parked-flush). The
    /// returned [`TickPrologue`] carries the report fields fixed before the flush.
    pub fn run_schedule(&mut self) -> TickPrologue {
        self.tick = self.tick.next();
        let passed = std::mem::replace(&mut self.passed, 1);
        set_local_time(&mut self.world, self.tick, passed);
        let (drained, unreachable, shed) = drain_phase(&mut self.transport, &mut self.world);
        self.schedule.run(&mut self.world);
        TickPrologue {
            tick: self.tick,
            drained,
            unreachable,
            shed,
        }
    }

    /// The SECOND half of a tick (D-beta): flush the outbox the schedule staged and assemble the
    /// [`TickReport`]. Takes the [`TickPrologue`] from [`run_schedule`](Self::run_schedule). Split so a
    /// durability-aware bin can wait for the prior tick's batch to be durable BEFORE this send.
    pub fn flush_outbox(&mut self, prologue: TickPrologue) -> TickReport {
        let flushed = flush_phase(&mut self.transport, &mut self.world);
        TickReport {
            tick: prologue.tick,
            unknown_peers: flushed.unknown_peers,
            drained: prologue.drained,
            sent: flushed.sent,
            backpressured: flushed.backpressured,
            staging_shed: flushed.staging_shed,
            reliable_shed: flushed.reliable_shed,
            forgotten: flushed.forgotten,
            unreachable: prologue.unreachable,
            shed: prologue.shed,
        }
    }

    /// THE deterministic unit of progress. Synchronous by construction. A thin wrapper running
    /// [`run_schedule`](Self::run_schedule) then [`flush_outbox`](Self::flush_outbox) back-to-back —
    /// byte-for-byte the pre-split single phase (the in-process harness + MemStore path, which needs no
    /// durability interposition). The durable-orchestrator bin calls the two halves directly instead.
    pub fn step_tick(&mut self) -> TickReport {
        let prologue = self.run_schedule();
        self.flush_outbox(prologue)
    }

    #[must_use]
    pub fn tick(&self) -> TickId {
        self.tick
    }

    #[must_use]
    pub fn node_id(&self) -> NodeId {
        self.transport.local_id()
    }

    /// World access for the harness's ground-truth oracle and for capability-based
    /// feature registration in later phases. Tests and monitors only — gameplay
    /// never reaches a foreign node's world (HR1; crate-graph enforced).
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Schedule access for capability-based system registration (P1+).
    pub fn schedule_mut(&mut self) -> &mut Schedule {
        &mut self.schedule
    }

    /// Split borrow for registration helpers that install resources AND systems.
    pub fn parts_mut(&mut self) -> (&mut World, &mut Schedule) {
        (&mut self.world, &mut self.schedule)
    }
}

/// ★ THE ORDER RECORD (the move to Bevy 0.20, phase UP3; ruling B175; the migration design §4.6 items 2–3): the built
/// schedule's systems in the order its single-threaded executor runs them, then every pair whose access conflicts with no
/// stated order between them (Bevy's own report on the built schedule), each pair's two names sorted and the pairs sorted.
/// Each server binary writes it at boot under `VD_ORDER_RECORD` (`vd_bins::order_record`); a build with the `order-record`
/// feature carries the systems' names (Bevy's `debug` names). The record before the shards' move and after it must read
/// the same, so a newer Bevy cannot reorder a tick in silence (R1). A schedule that cannot build records its error.
///
/// **Example.** A shard registers `observe_clock_syncs` with no edge to `emit_realm_frames`; Bevy 0.18 runs it after; the
/// record lists the two in that order and names the pair as a conflict, so a swap on Bevy 0.20 is a changed line.
pub fn order_record(world: &mut World, schedule: &mut Schedule) -> String {
    match schedule.initialize(world) {
        Ok(_) => order_lines(schedule),
        Err(e) => format!("error {e}\n"),
    }
}

/// [`order_record`]'s lines of an initialized schedule.
fn order_lines(schedule: &Schedule) -> String {
    let mut names: BTreeMap<SystemKey, String> = BTreeMap::new();
    let mut out = String::new();
    for (rank, (key, system)) in schedule.systems().into_iter().flatten().enumerate() {
        let name = system.name().to_string();
        out.push_str(&format!("system {rank} {name}\n"));
        names.insert(key, name);
    }
    let mut pairs: Vec<String> = schedule
        .graph()
        .conflicting_systems()
        .0
        .iter()
        .map(|(a, b, _)| {
            let mut two = [
                names.get(a).cloned().unwrap_or_default(),
                names.get(b).cloned().unwrap_or_default(),
            ];
            two.sort();
            format!("conflict {} | {}\n", two[0], two[1])
        })
        .collect();
    pairs.sort();
    out.extend(pairs);
    out
}

/// Monomorphic per-tick clock refresh: systems read time only via `ClockSample`.
fn set_local_time(world: &mut World, tick: TickId, passed: u64) {
    let mut sample = world.resource_mut::<ClockSample>();
    (sample.local_tick, sample.passed) = (tick, passed);
    sample.hung += passed.saturating_sub(1);
}

/// Monomorphic drain: pull everything delivered since last tick into the world. Counts the two
/// async delivery-failure notices SEPARATELY (R-4d M3): `unreachable` (peer down) vs `shed` (a
/// local send refused — orthogonal to peer liveness). The full inbound vec (both included) still
/// goes to the `InboundBox` for the schedule's consumers.
fn drain_phase(transport: &mut dyn Transport, world: &mut World) -> (usize, usize, usize) {
    let mut inbound = transport.drain_inbound();
    // ★ F8-15b: an address is the node runtime's business, so the peer book takes its answers out here.
    crate::peer_book::hear(transport, world, &mut inbound);
    let drained = inbound.len();
    let unreachable = inbound
        .iter()
        .filter(|m| matches!(m, Inbound::NodeUnreachable { .. }))
        .count();
    let shed = inbound
        .iter()
        .filter(|m| matches!(m, Inbound::SendShed { .. }))
        .count();
    // ★ F8-15e: a word that no frame holds is lost too, and the game hears of it as of one that the flush dropped.
    let long = inbound.iter().filter_map(|m| match m {
        Inbound::SendShed { to, class, .. } => (*class == MsgClass::Control).then_some(*to),
        _ => None,
    });
    let long = long.map(|peer| (peer, LostWord::TooLong));
    world.resource_mut::<LostWords>().0.extend(long);
    let mut inbox = world.resource_mut::<InboundBox>();
    inbox.0 = inbound;
    (drained, unreachable, shed)
}

/// Monomorphic flush: push system-emitted messages in order, each LANE by itself.
///
/// A `QueueFull` is the word of one lane. io-prod gives each peer its own lanes, one for each reliable class and one
/// for the datagrams, so a refusal holds back neither a healthy peer (SCALE-F1: the old break-on-first-refusal coupled
/// all destinations) nor (★ F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (c)) another class of the same peer.
/// Once a lane back-pressures this tick we requeue the rest of ITS frames untried, so a later frame never jumps ahead
/// of an earlier refused one of its class, and we keep flushing every other lane. An `UnknownPeer` is the word of the
/// whole peer: all its frames wait for its address.
///
/// **Example.** A player lands on a planet over a slow line, and the lane of the ground's tiles is full. The poses of
/// the ships around the player and the words of the gateway still go in the same tick.
///
/// The carried-over staging is bounded PER PEER by [`OutboundStagingCap`] (SCALE-F4, made
/// per-peer 2026-09-05, in bytes since F8-17c): past the cap a peer's OLDEST staged frames are shed with a loud counted
/// drop, so sustained congestion toward an unreachable peer can never grow the buffer without
/// limit — and can never spend another peer's share. The cap used to be ONE number for the whole
/// box: a dead client's backlog filled it, and the shed then took every LIVE client's reliable
/// frames (the measured wedge — "a RELIABLE frame was SHED" on a gateway with one dead peer).
///
/// Before anything is sent, the frames toward every FORGOTTEN peer ([`OutboundBox::forget_peer`]) are dropped and
/// counted: a consumer said those frames are for nobody. ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (c)):
/// the transport forgets each computer whose end this tick heard, and a frame for a computer that ended is dropped and
/// counted too.
///
/// Returns a [`Flushed`] — `reliable_shed` is the reliable subset of `staging_shed`, surfaced
/// distinctly so the loss of a transfer/control frame is machine-observable, never lumped with
/// benign latest-wins snapshot shedding.
fn flush_phase(transport: &mut dyn Transport, world: &mut World) -> Flushed {
    let (pending, mut forgotten) = {
        let mut outbox = world.resource_mut::<OutboundBox>();
        (std::mem::take(&mut outbox.0), std::mem::take(&mut outbox.1))
    };
    report_forgotten(forgotten);
    for node in world.resource_mut::<PeerBook>().take_ended() {
        transport.forget_peer(node);
    }
    let book = world.resource::<PeerBook>();
    let cap = world.resource::<OutboundStagingCap>().bytes;
    let mut sent = 0usize;
    // The lanes that back-pressured THIS tick; their remaining frames requeue untried.
    let mut full: BTreeSet<(NodeId, MsgClass)> = BTreeSet::new();
    // Peers this process has no lane and no address for: their frames wait, and the book is asked.
    let mut unknown: BTreeSet<NodeId> = BTreeSet::new();
    let mut requeued: Vec<(NodeId, MsgClass, Bytes, Durability)> = Vec::new();
    for (to, class, bytes, durability) in pending {
        if book.has_ended(to) {
            forgotten += 1;
            continue;
        }
        if unknown.contains(&to) | full.contains(&(to, class)) {
            requeued.push((to, class, bytes, durability));
            continue;
        }
        match transport.send_durable(to, class, bytes, durability) {
            Ok(_) => sent += 1,
            Err(SendError::QueueFull(returned)) => {
                full.insert((to, class));
                requeued.push((to, class, returned, durability));
            }
            Err(SendError::UnknownPeer(returned)) => {
                unknown.insert(to);
                requeued.push((to, class, returned, durability));
            }
        }
    }
    let (staging_shed, reliable_shed, lost) = shed_over_cap(&mut requeued, cap);
    // ★ F8-15e (ruling PH83; the step 1 plan's §3.123 item 3 (e)): the game hears in the next tick who lost a word.
    let lost = lost.into_iter();
    let lost = lost.map(|peer| (peer, LostWord::LineTooSlow)).collect();
    world.resource_mut::<LostWords>().0 = lost;
    let backpressured = requeued.len();
    let mut outbox = world.resource_mut::<OutboundBox>();
    outbox.0 = requeued;
    // ★ F8-15a (item 3 (n)): what still waits for each peer on its Bulk lane, for the producers of the next tick.
    outbox.count_bulk(&|peer| transport.waiting(peer, MsgClass::Bulk));
    // ★ F8-15e: and which clients are behind with their words.
    outbox.count_words(&|peer| transport.waiting(peer, MsgClass::Control));
    // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): and for whom the clock's words wait.
    outbox.count_clock(&|peer| transport.waiting(peer, MsgClass::Membership));
    let unknown_peers = unknown.len();
    crate::peer_book::ask(transport, world, &unknown);
    Flushed {
        sent,
        backpressured,
        staging_shed,
        reliable_shed,
        unknown_peers,
        forgotten,
    }
}

/// What one flush did (the flush half of a [`TickReport`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Flushed {
    sent: usize,
    backpressured: usize,
    staging_shed: usize,
    reliable_shed: usize,
    unknown_peers: usize,
    forgotten: usize,
}

/// Say how many staged frames the tick forgot (`OutboundBox::forget_peer` dropped them the moment
/// their peer's session ended; this is the report). Monomorphic; silent when nothing was forgotten.
fn report_forgotten(forgotten: usize) {
    if forgotten == 0 {
        return;
    }
    tracing::info!(
        forgotten,
        "forgot the staged frames toward peers whose sessions ended"
    );
}

/// Whether a staged frame is one that the next one of its kind replaces: it rides a best-effort class, or its producer
/// said that it is a passing word ([`Durability::Passing`]).
fn passes(class: MsgClass, durability: Durability) -> bool {
    (class.reliability() == Reliability::Unreliable) | (durability == Durability::Passing)
}

/// Bound the carried-over staging to `cap` bytes PER PEER ([`waiting_weight`]), shedding OLDEST-first but the frames that PASS first
/// (the ROB-2 reliability-aware discipline, matching `BoundedInbox`): latest-wins
/// Snapshot/Input frames and passing words ([`passes`]) are the disposable casualties; a RELIABLE Saga/Control/
/// Membership frame is sacrificed ONLY when shedding every droppable frame
/// of THAT peer still leaves its backlog over cap — and that reliable loss is its own distinct
/// `error!`-level ALERT, never quietly lumped with snapshots. Survivors keep FIFO order.
/// Per peer, because one peer's congestion must never spend another peer's share: a dead
/// client's backlog used to shed a live client's reliable frames under the one shared cap.
///
/// ★ F8-15d (ruling PH83; the step 1 plan's §3.122): THE BULK LANE'S FRAMES ALL STAY, and the cap does not count them.
/// A tile is sent once, so one that went here lacked for ever; its producers have their own bound
/// ([`OutboundBox::bulk_room`]).
///
/// Returns `(total_shed, reliable_shed, the peers that lost a reliable frame)`. Monomorphic (the generic flush stays a
/// shim).
fn shed_over_cap(
    requeued: &mut Vec<(NodeId, MsgClass, Bytes, Durability)>,
    cap: usize,
) -> (usize, usize, BTreeSet<NodeId>) {
    // Per peer: what its frames weigh, and what the passing ones of them weigh.
    let mut held: BTreeMap<NodeId, (usize, usize)> = BTreeMap::new();
    let words = requeued
        .iter()
        .filter(|(_, class, ..)| *class != MsgClass::Bulk);
    for (to, class, bytes, durability) in words {
        let e = held.entry(*to).or_insert((0, 0));
        e.0 += waiting_weight(bytes.len());
        e.1 += waiting_weight(bytes.len()) * usize::from(passes(*class, *durability));
    }
    // Per peer: how many bytes of passing and how many of reliable frames to drop (oldest first).
    let mut budgets: BTreeMap<NodeId, (usize, usize)> = BTreeMap::new();
    for (to, (total, passing_total)) in held {
        let over = total.saturating_sub(cap);
        if over == 0 {
            continue;
        }
        let pd = over.min(passing_total);
        let rd = over - pd;
        budgets.insert(to, (pd, rd));
    }
    if budgets.is_empty() {
        return (0, 0, BTreeSet::new());
    }
    let lose_a_word = budgets.iter().filter(|(_, (_, reliable))| *reliable > 0);
    let lost = lose_a_word.map(|(peer, _)| *peer).collect();
    // Drop each peer's oldest passing frames until `pd` bytes of them went, and its oldest reliable ones until `rd` bytes
    // went (front-to-back walk = oldest-first); retain keeps the rest in FIFO order.
    let mut passing_shed = 0usize;
    let mut reliable_shed = 0usize;
    requeued.retain(|(to, class, bytes, durability)| {
        let budget = budgets.get_mut(to);
        let Some((pd, rd)) = budget.filter(|_| *class != MsgClass::Bulk) else {
            return true;
        };
        let (left, shed) = if passes(*class, *durability) {
            (pd, &mut passing_shed)
        } else {
            (rd, &mut reliable_shed)
        };
        let goes = *left > 0;
        *left = left.saturating_sub(waiting_weight(bytes.len()));
        *shed += usize::from(goes);
        !goes
    });
    if passing_shed > 0 {
        tracing::warn!(
            shed = passing_shed,
            cap,
            "OutboundBox staging over cap: shed the oldest frames that the next ones replace (latest-wins \
             Snapshot/Input, passing words) toward sustained-congested peer(s)"
        );
    }
    if reliable_shed > 0 {
        tracing::error!(
            shed = reliable_shed,
            cap,
            "OutboundBox staging over cap: a RELIABLE frame was SHED (overload ALERT — that peer's \
             unreliable backlog was exhausted; the peer takes nothing, and its lease or the end of its link \
             judges it; no other peer's share was spent; this is never silent)"
        );
    }
    (passing_shed + reliable_shed, reliable_shed, lost)
}

#[cfg(test)]
mod order_record_tests {
    use super::order_record;
    use bevy_ecs::prelude::{IntoScheduleConfigs, Res, ResMut, Resource, World};

    #[derive(Resource, Default)]
    struct Count(u32);

    fn first(mut c: ResMut<Count>) {
        c.0 += 1;
    }
    fn second(mut c: ResMut<Count>) {
        c.0 *= 2;
    }
    fn third(c: Res<Count>) {
        let _ = c.0;
    }

    /// Three systems, two ordered: the record holds the three in run order and the two unordered conflicts of `third`.
    #[test]
    fn the_record_lists_the_run_order_and_the_unordered_conflicts() {
        let mut world = World::new();
        world.init_resource::<Count>();
        let mut schedule = vd_sim::schedule::tick_schedule();
        schedule.add_systems((first, second.after(first), third));
        let record = order_record(&mut world, &mut schedule);
        let lines: Vec<&str> = record.lines().collect();
        assert_eq!(lines.len(), 5, "{record}");
        assert_eq!(lines.iter().filter(|l| l.starts_with("system ")).count(), 3);
        assert_eq!(
            lines.iter().filter(|l| l.starts_with("conflict ")).count(),
            2
        );
        assert_eq!(&lines[0][..9], "system 0 ");
    }

    /// A schedule that cannot build (a cycle) records its error instead.
    #[test]
    fn a_schedule_that_cannot_build_records_its_error() {
        let mut world = World::new();
        world.init_resource::<Count>();
        let mut schedule = vd_sim::schedule::tick_schedule();
        schedule.add_systems((first.after(second), second.after(first)));
        let record = order_record(&mut world, &mut schedule);
        assert_eq!(&record[..6], "error ");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::{Res, ResMut};
    use vd_sim::capability::profiles;
    use vd_sim::io::mem::MemHub;

    const A: NodeId = NodeId(1);
    const B: NodeId = NodeId(2);

    /// What a word of one byte weighs while it waits.
    const WORD: usize = waiting_weight(1);

    fn stub_cfg(id: NodeId) -> NodeConfig {
        NodeConfig {
            node_id: id,
            kind: NodeKind::StubShard,
        }
    }

    /// An infrastructure echo system: forwards every Wire payload back to a fixed
    /// peer. NOT game logic — it exists to exercise the tick pipeline.
    fn echo_system(inbox: Res<InboundBox>, mut outbox: ResMut<OutboundBox>) {
        for msg in &inbox.0 {
            if let Inbound::Wire { from, class, bytes } = msg {
                outbox.0.push((
                    *from,
                    *class,
                    bytes.clone(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
        }
    }

    #[test]
    fn tick_pipeline_drains_runs_and_flushes() {
        let hub = MemHub::new();
        let mut a = build_app(stub_cfg(A), hub.register(A, 8));
        let mut b = build_app(stub_cfg(B), hub.register(B, 8));
        b.schedule_mut().add_systems(echo_system);

        // A sends one message by writing the outbox directly (no systems on A).
        a.world_mut().resource_mut::<OutboundBox>().0.push((
            B,
            MsgClass::Control,
            vec![42].into(),
            vd_sim::io::Durability::Ephemeral,
        ));
        let report_a = a.step_tick();
        assert_eq!(report_a.tick, TickId(1));
        assert_eq!((report_a.sent, report_a.backpressured), (1, 0));

        hub.pump();
        let report_b = b.step_tick();
        assert_eq!((report_b.drained, report_b.sent), (1, 1), "echo replied");

        hub.pump();
        let report_a = a.step_tick();
        assert_eq!(report_a.drained, 1, "echo arrived back");
        assert_eq!(report_a.unreachable, 0);
        assert_eq!(a.tick(), TickId(2));
        assert_eq!(a.node_id(), A);
    }

    /// ★ G-LEASE-AGES at the node (F8-16b): a computer's own time goes on by each period that passed, those of its hangs too,
    /// and what it reads behind a hang can have come at the hang's beginning. Example: five periods passed behind the first
    /// tick, so the second one is at the time 6, and a word that it reads can be of the time 2.
    #[test]
    fn a_nodes_own_time_counts_the_periods_of_its_hangs() {
        let hub = MemHub::new();
        let mut node = build_app(stub_cfg(A), hub.register(A, 8));
        let read = [1, 5, 1, 3].map(|passed| {
            node.periods_passed(passed);
            let _ = node.step_tick();
            let clock = node.world_mut().resource::<ClockSample>();
            (
                clock.local_tick.0,
                clock.own_time().0,
                clock.heard_since().0,
            )
        });
        assert_eq!(
            read,
            [(1, 1, 1), (2, 6, 2), (3, 7, 7), (4, 10, 8)],
            "(its tick, its own time, since when it can have heard)"
        );
    }

    #[test]
    fn backpressure_requeues_in_fifo_order_and_recovers() {
        let hub = MemHub::new();
        // Capacity 2: the third message backpressures; 4th stays untried behind it.
        let mut a = build_app(stub_cfg(A), hub.register(A, 2));
        let _b = hub.register(B, 8);

        {
            let mut outbox = a.world_mut().resource_mut::<OutboundBox>();
            for n in 0..4u8 {
                outbox.0.push((
                    B,
                    MsgClass::Input,
                    vec![n].into(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
        }
        let report = a.step_tick();
        assert_eq!((report.sent, report.backpressured), (2, 2));
        // The refused payloads are intact and ordered (returned, not lost).
        assert_eq!(
            a.world_mut().resource::<OutboundBox>().0,
            vec![
                (
                    B,
                    MsgClass::Input,
                    vec![2].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
                (
                    B,
                    MsgClass::Input,
                    vec![3].into(),
                    vd_sim::io::Durability::Ephemeral
                )
            ]
        );

        // Drain the hub; the next tick sends the remainder in order.
        hub.pump();
        let report = a.step_tick();
        assert_eq!((report.sent, report.backpressured), (2, 0));
    }

    #[test]
    fn unreachable_notices_are_counted() {
        let hub = MemHub::new();
        let mut a = build_app(stub_cfg(A), hub.register(A, 8));
        // The echo system also drains the NodeUnreachable notice (non-Wire path).
        a.schedule_mut().add_systems(echo_system);
        let _b = hub.register(B, 8);
        hub.kill(B);
        a.world_mut().resource_mut::<OutboundBox>().0.push((
            B,
            MsgClass::Saga,
            vec![1].into(),
            vd_sim::io::Durability::Ephemeral,
        ));
        let r1 = a.step_tick();
        assert_eq!(r1.sent, 1, "enqueue succeeded; failure is async");
        hub.pump();
        let r2 = a.step_tick();
        assert_eq!((r2.drained, r2.unreachable), (1, 1));
    }

    #[test]
    fn identity_resource_reflects_config() {
        let hub = MemHub::new();
        let kind = NodeKind::Shard(profiles::ship().expect("ship"));
        let mut node = build_app(NodeConfig { node_id: A, kind }, hub.register(A, 8));
        let identity = *node.world_mut().resource::<NodeIdentity>();
        assert_eq!(identity, NodeIdentity { node_id: A, kind });
    }

    // ---- SCALE-F1 / SCALE-F4: per-peer-resilient, bounded flush ----------------
    //
    // The canonical `MemHub` has ONE shared outbound queue, so it cannot express
    // "peer X congested while peer Y still has room" — the exact condition the
    // head-of-line fix guards. `PerPeerLanes` models io-prod's INDEPENDENT per-peer
    // lanes (each peer its own bounded lane) so the harness can actually catch this
    // class of bug. Lanes live behind a shared handle so the test inspects what each
    // peer received after `step_tick` (the node owns the transport privately).

    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;
    use vd_core::MsgId;

    #[derive(Default)]
    struct LaneState {
        caps: BTreeMap<NodeId, usize>,
        /// The classes whose own queue is full now: the mesh has one queue for each class toward a peer.
        refused: BTreeSet<(NodeId, MsgClass)>,
        /// The peers for which there is no address, so no queue at all.
        unknown: BTreeSet<NodeId>,
        /// The bytes that wait for the line in a peer's queue of one class.
        waiting: BTreeMap<(NodeId, MsgClass), usize>,
        delivered: BTreeMap<NodeId, Vec<Bytes>>,
        next: u64,
        /// Inbound to hand back on the NEXT `drain_inbound` (drained once). Lets a test inject an
        /// arbitrary notice — e.g. an `Inbound::SendShed` the MemHub cannot produce (R-4d M3).
        inbound: Vec<Inbound>,
    }

    struct PerPeerLanes {
        local: NodeId,
        state: Rc<RefCell<LaneState>>,
    }

    impl PerPeerLanes {
        fn with_caps(local: NodeId, caps: &[(NodeId, usize)]) -> (Self, Rc<RefCell<LaneState>>) {
            let state = Rc::new(RefCell::new(LaneState {
                caps: caps.iter().copied().collect(),
                ..LaneState::default()
            }));
            (
                PerPeerLanes {
                    local,
                    state: state.clone(),
                },
                state,
            )
        }
    }

    impl Transport for PerPeerLanes {
        fn send_durable(
            &mut self,
            to: NodeId,
            class: MsgClass,
            bytes: Bytes,
            _durability: vd_sim::io::Durability,
        ) -> Result<MsgId, SendError> {
            let mut st = self.state.borrow_mut();
            if st.unknown.contains(&to) {
                return Err(SendError::UnknownPeer(bytes));
            }
            if st.refused.contains(&(to, class)) {
                return Err(SendError::QueueFull(bytes));
            }
            let cap = st.caps.get(&to).copied().unwrap_or(0);
            let lane = st.delivered.entry(to).or_default();
            if lane.len() >= cap {
                return Err(SendError::QueueFull(bytes));
            }
            lane.push(bytes);
            let id = MsgId(st.next);
            st.next += 1;
            Ok(id)
        }
        fn drain_inbound(&mut self) -> Vec<Inbound> {
            std::mem::take(&mut self.state.borrow_mut().inbound)
        }
        fn local_id(&self) -> NodeId {
            self.local
        }
        fn waiting(&self, to: NodeId, class: MsgClass) -> usize {
            let state = self.state.borrow();
            state.waiting.get(&(to, class)).copied().unwrap_or_default()
        }
    }

    /// What `to` actually received this flush, as plain byte vecs (readable asserts).
    fn lane_bytes(state: &Rc<RefCell<LaneState>>, to: NodeId) -> Vec<Vec<u8>> {
        state
            .borrow()
            .delivered
            .get(&to)
            .map(|lane| lane.iter().map(|b| b.to_vec()).collect())
            .unwrap_or_default()
    }

    #[test]
    fn flush_is_per_peer_resilient_a_congested_peer_never_starves_a_healthy_one() {
        const X: NodeId = NodeId(10); // cap 1 — congests on its second frame
        const Y: NodeId = NodeId(11); // cap 8 — always has room

        let (transport, state) = PerPeerLanes::with_caps(A, &[(X, 1), (Y, 8)]);
        let mut node = build_app(stub_cfg(A), transport);
        assert_eq!(
            node.node_id(),
            A,
            "the node reports its transport's local id"
        );
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            // Interleave X,Y,X,Y,X. A break-on-first-QueueFull would strand the
            // SECOND Y frame (idx 3) behind X's refusal at idx 2 — even though Y has room.
            outbox.0.push((
                X,
                MsgClass::Input,
                vec![0].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                Y,
                MsgClass::Input,
                vec![1].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                X,
                MsgClass::Input,
                vec![2].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                Y,
                MsgClass::Input,
                vec![3].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                X,
                MsgClass::Input,
                vec![4].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
        }
        let report = node.step_tick();

        // The healthy peer is FULLY delivered (both frames, in order) while X back-pressures.
        assert_eq!(lane_bytes(&state, Y), vec![vec![1u8], vec![3u8]]);
        // X accepted exactly its 1-deep lane.
        assert_eq!(lane_bytes(&state, X), vec![vec![0u8]]);
        assert_eq!(report.sent, 3); // 1 to X + 2 to Y
        assert_eq!(report.backpressured, 2); // X's two un-accepted frames carry over
        assert_eq!(report.staging_shed, 0);
        // The congested peer's FIFO is preserved — a later frame never jumps an earlier
        // refused one, and no other peer's frame leaks into its requeue.
        assert_eq!(
            node.world_mut().resource::<OutboundBox>().0,
            vec![
                (
                    X,
                    MsgClass::Input,
                    vec![2].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
                (
                    X,
                    MsgClass::Input,
                    vec![4].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
            ]
        );
    }

    /// ★ G-FLUSH-CLASS (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): the transport
    /// has one queue for each class toward a peer, so a full class holds back its own frames and those of no other
    /// class. A peer with no address has no queue at all, so each of its classes waits.
    ///
    /// Example: a player lands on the planet, and the ground's tiles fill their queue. The player's pose and the words
    /// of the game go out in the same tick. The tiles go on at the next one, in their order.
    #[test]
    fn g_flush_class_a_full_class_holds_back_its_own_frames_alone() {
        const PLAYER: NodeId = NodeId(9_001);
        const STRANGER: NodeId = NodeId(1_007);
        let (transport, state) = PerPeerLanes::with_caps(A, &[(PLAYER, 8), (STRANGER, 8)]);
        state.borrow_mut().refused = BTreeSet::from([(PLAYER, MsgClass::Bulk)]);
        state.borrow_mut().unknown = BTreeSet::from([STRANGER]);
        let mut node = build_app(stub_cfg(A), transport);
        let durability = vd_sim::io::Durability::Ephemeral;
        let staged = [
            (PLAYER, MsgClass::Bulk, vec![1].into(), durability),
            (PLAYER, MsgClass::Snapshot, vec![2].into(), durability),
            (PLAYER, MsgClass::Bulk, vec![3].into(), durability),
            (STRANGER, MsgClass::Control, vec![4].into(), durability),
            (PLAYER, MsgClass::Control, vec![5].into(), durability),
            (STRANGER, MsgClass::Saga, vec![6].into(), durability),
        ];
        node.world_mut()
            .resource_mut::<OutboundBox>()
            .0
            .extend(staged);
        // What each peer has after one more tick, and the tick's sent and waiting frames and its unknown peers.
        let mut read = || {
            let report = node.step_tick();
            (
                lane_bytes(&state, PLAYER),
                lane_bytes(&state, STRANGER),
                [report.sent, report.backpressured, report.unknown_peers],
            )
        };
        let full = read();
        state.borrow_mut().refused.clear();
        let room = read();
        state.borrow_mut().unknown.clear();
        let known = read();
        let frames = |numbers: &[u8]| numbers.iter().map(|n| vec![*n]).collect::<Vec<_>>();
        assert_eq!(
            [full, room, known],
            [
                (frames(&[2, 5]), frames(&[]), [2, 4, 1]),
                (frames(&[2, 5, 1, 3]), frames(&[]), [2, 2, 1]),
                (frames(&[2, 5, 1, 3]), frames(&[4, 6]), [2, 0, 0]),
            ]
        );
    }

    /// ★ G-FLUSH-COUNTS (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): at the end of
    /// each tick the box knows what waits for each peer on its Bulk lane: what the transport holds, and what the lane
    /// did not take. The bytes of another class are not in it, and a peer whose tiles all arrived has no row.
    ///
    /// Example: a player lands over a slow line. The first tick sends two tiles, and the line still holds 90 000 bytes
    /// of them. In the second tick the lane is full, so one more tile stays staged. Then all of it arrives.
    #[test]
    fn g_flush_counts_what_still_waits_for_a_peer() {
        const PLAYER: NodeId = NodeId(9_001);
        const STRANGER: NodeId = NodeId(1_007);
        let (transport, state) = PerPeerLanes::with_caps(A, &[(PLAYER, 8), (STRANGER, 8)]);
        let mut node = build_app(stub_cfg(A), transport);
        let tile = |len: usize| vd_sim::io::bytes(vec![1; len]);
        let waits = |node: &mut ShardNode<PerPeerLanes>| {
            let world = node.world_mut();
            world.resource::<OutboundBox>().2.clone()
        };
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            outbox.push_bulk(PLAYER, tile(50_000));
            outbox.push_bulk(PLAYER, tile(60_000));
            outbox.push_bulk(STRANGER, tile(3_000));
        }
        // The transport has no address of the stranger, so its tile waits whole.
        state.borrow_mut().unknown = BTreeSet::from([STRANGER]);
        state.borrow_mut().waiting = BTreeMap::from([
            ((PLAYER, MsgClass::Bulk), 90_000),
            ((PLAYER, MsgClass::Control), 7_000),
        ]);
        let _ = node.step_tick();
        let slow = waits(&mut node);
        state.borrow_mut().refused = BTreeSet::from([(PLAYER, MsgClass::Bulk)]);
        let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
        outbox.push_bulk(PLAYER, tile(20_000));
        let _ = node.step_tick();
        let full = waits(&mut node);
        state.borrow_mut().refused.clear();
        state.borrow_mut().unknown.clear();
        state.borrow_mut().waiting.clear();
        let _ = node.step_tick();
        let through = waits(&mut node);
        assert_eq!(
            [slow, full, through],
            [
                BTreeMap::from([(PLAYER, 90_000), (STRANGER, 3_000)]),
                BTreeMap::from([(PLAYER, 110_000), (STRANGER, 3_000)]),
                BTreeMap::new(),
            ]
        );
    }

    #[test]
    fn a_send_shed_is_counted_separately_from_an_unreachable() {
        use vd_sim::io::ShedReason;
        // MemHub can never produce a SendShed (it frames nothing), so inject via the lane-state seam.
        let (transport, state) = PerPeerLanes::with_caps(A, &[]);
        // One shed + one unreachable toward the same peer, in one drain: drain_phase must tally them
        // into the DISTINCT report fields (R-4d M3 — a shed is NOT a peer-unreachability, so conflating
        // them at the reporting layer would re-introduce the ambiguity M3 removes at routing).
        state.borrow_mut().inbound = vec![
            Inbound::SendShed {
                to: B,
                class: MsgClass::Saga,
                undelivered: MsgId(0),
                reason: ShedReason::Unframable,
            },
            Inbound::NodeUnreachable {
                to: B,
                class: MsgClass::Saga,
                undelivered: MsgId(1),
            },
        ];
        let mut node = build_app(stub_cfg(A), transport);
        let report = node.step_tick();
        assert_eq!(report.drained, 2);
        assert_eq!(report.shed, 1, "the SendShed is counted as a shed");
        assert_eq!(
            report.unreachable, 1,
            "the NodeUnreachable is counted separately, not folded into shed"
        );
    }

    #[test]
    fn staging_over_cap_sheds_oldest_unreliable_with_a_counted_drop() {
        const X: NodeId = NodeId(10); // cap 0 — refuses everything; all frames stage

        let (transport, _state) = PerPeerLanes::with_caps(A, &[(X, 0)]);
        let mut node = build_app(stub_cfg(A), transport);
        // Tighten the staging cap to two words so the test does not need thousands of frames.
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: 2 * WORD });
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            // All UNRELIABLE (Input) — the disposable class; oldest-first shed.
            for n in 0..5u8 {
                outbox.0.push((
                    X,
                    MsgClass::Input,
                    vec![n].into(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
        }
        let report = node.step_tick();

        assert_eq!(report.sent, 0); // cap-0 lane accepts nothing
        assert_eq!(report.staging_shed, 3); // 5 staged, room for 2 ⇒ 3 oldest shed
        assert_eq!(
            report.reliable_shed, 0,
            "an all-unreliable shed surfaces ZERO reliable_shed — the disposable-class drop is NOT an alert",
        );
        assert_eq!(report.backpressured, 2); // exactly what the cap holds carries over
        // The OLDEST (0,1,2) are shed; the NEWEST (3,4) survive, in order.
        assert_eq!(
            node.world_mut().resource::<OutboundBox>().0,
            vec![
                (
                    X,
                    MsgClass::Input,
                    vec![3].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
                (
                    X,
                    MsgClass::Input,
                    vec![4].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
            ]
        );
    }

    #[test]
    fn the_staging_cap_is_per_peer_so_a_dead_peer_never_spends_a_live_peers_share() {
        // The measured wedge: ONE shared cap, a dead client's backlog filled it, and the shed
        // took a LIVE client's reliable frames. Per peer: the dead peer sheds its own oldest
        // frames; the live peer's backlog, under cap, is untouched — even when the SUM of the
        // two is far over cap.
        const DEAD: NodeId = NodeId(10);
        const LIVE: NodeId = NodeId(11);
        let (transport, _state) = PerPeerLanes::with_caps(A, &[(DEAD, 0), (LIVE, 0)]);
        let mut node = build_app(stub_cfg(A), transport);
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: 4 * WORD });
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            for n in 0..6u8 {
                outbox.0.push((
                    DEAD,
                    MsgClass::Input,
                    vec![n].into(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
            for n in 0..3u8 {
                outbox.0.push((
                    LIVE,
                    MsgClass::Control,
                    vec![100 + n].into(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
        }
        let report = node.step_tick();
        // 9 staged under a cap of 4 words: a shared cap would shed 5, and 2 of those would be LIVE's
        // reliable frames. Per peer: DEAD sheds 6 - 4 = 2, LIVE sheds nothing.
        assert_eq!(report.staging_shed, 2);
        assert_eq!(report.reliable_shed, 0);
        assert_eq!(report.backpressured, 7);
        let kept: Vec<(NodeId, Vec<u8>)> = node
            .world_mut()
            .resource::<OutboundBox>()
            .0
            .iter()
            .map(|(to, _, b, _)| (*to, b.to_vec()))
            .collect();
        assert_eq!(
            kept,
            vec![
                (DEAD, vec![2]),
                (DEAD, vec![3]),
                (DEAD, vec![4]),
                (DEAD, vec![5]),
                (LIVE, vec![100]),
                (LIVE, vec![101]),
                (LIVE, vec![102]),
            ],
            "DEAD lost its two oldest; LIVE kept all three, FIFO order preserved"
        );
    }

    #[test]
    fn a_forgotten_peers_staged_frames_are_dropped_before_the_flush_and_counted() {
        // A gateway closed a dead client's session and forgot the peer: the levels and beats it
        // had staged for that process are for nobody. They are dropped at the flush (never sent,
        // never shed by the cap) and the other peer's frames go out untouched.
        const GONE: NodeId = NodeId(10);
        const LIVE: NodeId = NodeId(11);
        crate::init_test_tracing(); // the forget line's lazy fields must evaluate (HR5)
        let (transport, state) = PerPeerLanes::with_caps(A, &[(GONE, 0), (LIVE, 8)]);
        let mut node = build_app(stub_cfg(A), transport);
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            for n in 0..3u8 {
                outbox.0.push((
                    GONE,
                    MsgClass::Control,
                    vec![n].into(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
            outbox.0.push((
                LIVE,
                MsgClass::Control,
                vec![7].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.forget_peer(GONE);
            // The relogin's `Welcome`: staged toward the SAME node id after the forget, in the
            // same tick — the next process's frame, never the corpse's.
            outbox.0.push((
                GONE,
                MsgClass::Control,
                vec![9].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
        }
        let report = node.step_tick();
        assert_eq!(
            report.forgotten, 3,
            "the three frames toward the forgotten peer"
        );
        assert_eq!(report.sent, 1, "the live peer's frame went out");
        assert_eq!(report.staging_shed, 0);
        // GONE's lane has no capacity in this rig, so the frame staged AFTER the forget is not
        // sent — but it SURVIVED the forget: it is carried over, never dropped with the corpse's.
        assert_eq!(
            report.backpressured, 1,
            "the frame staged after the forget waits for its lane; it was not forgotten"
        );
        assert_eq!(
            state.borrow().delivered.get(&LIVE).map(|v| v.len()),
            Some(1)
        );
        assert!(
            node.world_mut().resource::<OutboundBox>().1 == 0,
            "the forget list is taken by the flush; a later frame toward GONE is not dropped"
        );
        // A second tick with nothing forgotten reports zero (the empty-list arm).
        let report = node.step_tick();
        assert_eq!(report.forgotten, 0);
    }

    #[test]
    fn staging_shed_sacrifices_unreliable_before_any_reliable_frame() {
        // SCALE-F4 / SHED-CLASS-BLIND: a RELIABLE frame must outlive a disposable one.
        // Stage Saga(reliable), Input, Input, Saga(reliable), Input under a cap of 2 words ⇒ 3 to
        // shed; all three Inputs go and BOTH Saga frames survive in FIFO order.
        const X: NodeId = NodeId(10); // cap 0 — everything stages
        let (transport, _state) = PerPeerLanes::with_caps(A, &[(X, 0)]);
        let mut node = build_app(stub_cfg(A), transport);
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: 2 * WORD });
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            outbox.0.push((
                X,
                MsgClass::Saga,
                vec![0].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                X,
                MsgClass::Input,
                vec![1].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                X,
                MsgClass::Input,
                vec![2].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                X,
                MsgClass::Saga,
                vec![3].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
            outbox.0.push((
                X,
                MsgClass::Input,
                vec![4].into(),
                vd_sim::io::Durability::Ephemeral,
            ));
        }
        let report = node.step_tick();

        assert_eq!(report.staging_shed, 3); // the three Inputs
        assert_eq!(
            report.reliable_shed, 0,
            "the reliable frames survived, so reliable_shed is 0 even though 3 frames were shed",
        );
        assert_eq!(
            node.world_mut().resource::<OutboundBox>().0,
            vec![
                (
                    X,
                    MsgClass::Saga,
                    vec![0].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
                (
                    X,
                    MsgClass::Saga,
                    vec![3].into(),
                    vd_sim::io::Durability::Ephemeral
                ),
            ],
            "both reliable frames survive; only the disposable unreliable ones are shed"
        );
    }

    #[test]
    fn staging_shed_sacrifices_reliable_only_when_no_unreliable_remain() {
        // When the backlog is ALL reliable and still over cap, reliable frames ARE shed
        // (oldest-first) — the distinct error-level ALERT path. Stage 3 Saga frames under
        // a cap of 1 word ⇒ 2 oldest reliable shed, the newest survives.
        const X: NodeId = NodeId(10); // cap 0 — everything stages
        let (transport, _state) = PerPeerLanes::with_caps(A, &[(X, 0)]);
        let mut node = build_app(stub_cfg(A), transport);
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: WORD });
        {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            for n in 0..3u8 {
                outbox.0.push((
                    X,
                    MsgClass::Saga,
                    vec![n].into(),
                    vd_sim::io::Durability::Ephemeral,
                ));
            }
        }
        let report = node.step_tick();

        assert_eq!(report.staging_shed, 2); // 3 reliable staged, room for 1 ⇒ 2 shed
        assert_eq!(
            report.reliable_shed, 2,
            "the reliable shed is surfaced DISTINCTLY (== staging_shed here) — a transfer/control \
             loss is machine-observable, an oracle/admin can gate reliable_shed == 0",
        );
        assert_eq!(
            node.world_mut().resource::<OutboundBox>().0,
            vec![(
                X,
                MsgClass::Saga,
                vec![2].into(),
                vd_sim::io::Durability::Ephemeral
            )],
            "the newest reliable frame survives; the two oldest are the reliable casualties"
        );
    }

    /// One tick of a node whose staging holds `cap` words for a peer that takes nothing, after `frames` were staged for
    /// it: how many frames went, how many of them were reliable ones, and the first byte of each one that waits.
    fn waits(
        node: &mut ShardNode<PerPeerLanes>,
        cap: usize,
        frames: &[(MsgClass, vd_sim::io::Durability, u8)],
    ) -> (usize, usize, Vec<u8>) {
        const X: NodeId = NodeId(10);
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: cap * WORD });
        let staged = frames
            .iter()
            .map(|(class, durability, n)| (X, *class, vec![*n].into(), *durability));
        let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
        outbox.0.extend(staged);
        let report = node.step_tick();
        let outbox = node.world_mut().resource::<OutboundBox>();
        let left = outbox.0.iter().map(|(_, _, bytes, _)| bytes[0]).collect();
        (report.staging_shed, report.reliable_shed, left)
    }

    /// ★ G-LINE 7 (F8-17c, ruling PH86; the step 1 plan's §3.129; written before its run): WHAT WAITS FOR A PEER IS BOUNDED BY
    /// ITS BYTES, NEVER BY THE NUMBER OF WORDS. Example: beside ten thousand parked ships System 7's computer asks in one tick
    /// who serves each of them. The lane toward the orchestrator takes nothing in that tick. All ten thousand questions
    /// wait, 1.4 MB of them. In the next tick they go, in their order.
    ///
    /// PREDICTED on the text before: FAILS (4 096 words waited at the most, so 5 904 questions were lost).
    #[test]
    fn g_line_7_ten_thousand_words_of_one_tick_wait_and_none_is_lost() {
        const ORCHESTRATOR: NodeId = NodeId(10);
        const QUESTIONS: u32 = 10_000;
        let (transport, state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        let question = |n: u32| {
            let mut bytes = vec![0; 75];
            bytes[..4].copy_from_slice(&n.to_le_bytes());
            let durability = vd_sim::io::Durability::Ephemeral;
            (ORCHESTRATOR, MsgClass::Saga, bytes.into(), durability)
        };
        let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
        outbox.0.extend((0..QUESTIONS).map(question));
        let report = node.step_tick();
        assert_eq!((report.staging_shed, report.reliable_shed), (0, 0));
        assert_eq!(report.backpressured, QUESTIONS as usize);
        state.borrow_mut().caps = BTreeMap::from([(ORCHESTRATOR, usize::MAX)]);
        let report = node.step_tick();
        assert_eq!((report.sent, report.backpressured), (QUESTIONS as usize, 0));
        let went = lane_bytes(&state, ORCHESTRATOR);
        let numbers = went.iter().map(|bytes| {
            let n = bytes[..4].try_into().expect("four bytes");
            u32::from_le_bytes(n)
        });
        assert!(numbers.eq(0..QUESTIONS), "each one once, in its order");
    }

    /// ★ G-LINE 9 (F8-17c, ruling PH86; the step 1 plan's §3.129; written before its run): IN AN OUTAGE THE QUESTIONS GO, AND THE
    /// WORDS OF THE HAND-OVERS STAY. Example: a hundred pilots fly beside a port. At each beat the computer of their star
    /// system asks the orchestrator who serves each of 1 000 ships, it renews 1 000 leases, and it wishes that the ships'
    /// computers stay. The cable toward the orchestrator is cut for ten beats, and in each tick of them one word of a hand-over
    /// is said. Each of those hundred words is there at the end, in its order, though the box has room for one beat alone.
    ///
    /// PREDICTED on the text before: FAILS (the oldest words went, whatever they said).
    #[test]
    fn g_line_9_in_an_outage_the_questions_go_and_the_words_of_the_hand_overs_stay() {
        use vd_core::pose::RealmId;
        use vd_core::realm_coord::RealmCoord;
        use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
        use vd_core::{EntityId, Fence, TransferId, UniverseTick};
        use vd_wire::intershard::{DemandVerb, InterShardFlow, RealmDemand, TransientHandoff};
        use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};
        const ORCHESTRATOR: NodeId = NodeId(10);
        const SHIPS: u64 = 1_000;
        let (transport, _state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        let system = RealmLevel {
            kind: RealmKindTag::System,
            seed: 7,
        };
        let beat = (0..SHIPS).flat_map(|n| {
            let ship = RealmLevel {
                kind: RealmKindTag::Ship,
                seed: u128::from(n),
            };
            let coord = RealmCoord::from_path(RealmPath::from_levels(vec![system, ship]));
            let key = DirectoryKey::Realm(RealmId::Ship(EntityId(u128::from(n))));
            let fence = Fence(1);
            [
                InterShardFlow::Directory(DirectoryOp::HeadRead { key }),
                InterShardFlow::Directory(DirectoryOp::LeaseRenew { key, fence }),
                InterShardFlow::RealmDemand(RealmDemand {
                    child: coord.expect("a path with two levels"),
                    parent_fence: fence,
                    verb: DemandVerb::KeepAlive,
                    universe_tick: UniverseTick(n),
                }),
            ]
        });
        let beat: Vec<InterShardFlow> = beat.collect();
        let word = |tick: u64| {
            InterShardFlow::ReleaseComplete(TransientHandoff {
                transfer: TransferId(u128::from(tick)),
                step_id: 1,
                fence: Fence(1),
            })
        };
        let weighs = |flow: &InterShardFlow| {
            let bytes =
                postcard::to_allocvec(flow).expect("closed wire enums serialize infallibly");
            waiting_weight(bytes.len())
        };
        let room = beat.iter().map(weighs).sum();
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: room });
        let (mut went, mut counted) = (0, 0);
        for tick in 0..100 {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            let questions = beat.iter().filter(|_| tick % 10 == 0);
            questions.for_each(|flow| outbox.push_flow(ORCHESTRATOR, MsgClass::Saga, flow));
            outbox.push_flow(ORCHESTRATOR, MsgClass::Saga, &word(tick));
            let report = node.step_tick();
            went += report.staging_shed;
            counted += report.reliable_shed;
        }
        assert_eq!(counted, 0, "how many words went that count");
        assert!(
            went > 9 * beat.len(),
            "{went}: the box had room for more than one beat"
        );
        let waits = &node.world_mut().resource::<OutboundBox>().0;
        let weight: usize = waits
            .iter()
            .map(|(_, _, bytes, _)| waiting_weight(bytes.len()))
            .sum();
        assert!(weight <= room, "{weight} of {room} bytes");
        let flows = waits.iter().map(|(_, _, bytes, _)| {
            postcard::from_bytes::<InterShardFlow>(bytes).expect("a flow of this test")
        });
        let words: Vec<InterShardFlow> = flows
            .filter(|flow| matches!(flow, InterShardFlow::ReleaseComplete(_)))
            .collect();
        assert_eq!(words, (0..100).map(word).collect::<Vec<_>>());
    }

    /// ★ THE OLDEST WORDS GO UNTIL THE REST FITS (F8-17c): what goes is counted by its weight, the passing words first. Example:
    /// the box holds a thousand bytes for one computer. A word of 400 bytes, a view of 300, a word of 100 and a view of 100 wait
    /// for it, 1 156 bytes with their frames. The older view goes. Then a word of 500 comes: the other view goes too, and it is
    /// not enough, so the oldest word goes.
    #[test]
    fn the_oldest_words_go_until_the_rest_fits_by_weight() {
        use vd_sim::io::Durability::{Ephemeral, Passing};
        const X: NodeId = NodeId(10);
        let (transport, _state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        node.world_mut()
            .insert_resource(OutboundStagingCap { bytes: 1_000 });
        let mut tick = |words: &[(usize, vd_sim::io::Durability)]| {
            let words = words.iter();
            let words = words.map(|(len, as_what)| {
                let bytes = vec![0; *len].into();
                (X, MsgClass::Control, bytes, *as_what)
            });
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            outbox.0.extend(words);
            let report = node.step_tick();
            let outbox = node.world_mut().resource::<OutboundBox>();
            let left: Vec<usize> = outbox
                .0
                .iter()
                .map(|(_, _, bytes, _)| bytes.len())
                .collect();
            (report.staging_shed, report.reliable_shed, left)
        };
        let first = [
            (400, Ephemeral),
            (300, Passing),
            (100, Ephemeral),
            (100, Passing),
        ];
        assert_eq!(tick(&first), (1, 0, vec![400, 100, 100]));
        assert_eq!(tick(&[(500, Ephemeral)]), (2, 1, vec![100, 500]));
        assert_eq!(tick(&[]), (0, 0, vec![100, 500]));
    }

    /// ★ G-PASSING (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run): WHERE TOO MUCH WAITS FOR A
    /// PEER, THE WORDS THAT PASS GO BEFORE ANY WORD THAT COUNTS, the oldest ones first. Only where no passing word is
    /// left, the oldest word that counts goes, and the report says so.
    ///
    /// Example: the cable toward the planet's computer is cut. The views of the gateway's players wait there, and with
    /// them the word that a pilot's stick moved to a hull. The oldest views go; the pilot's word stays.
    ///
    /// PREDICTED on the text before: does not compile (no word was a passing one). There the oldest word went, whatever
    /// it was.
    #[test]
    fn g_passing_the_words_that_pass_go_before_any_word_that_counts() {
        use vd_sim::io::Durability::{Ephemeral, Passing};
        let (transport, _state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        let word = MsgClass::Control;
        let first = [
            (word, Ephemeral, 0),
            (word, Passing, 1),
            (word, Passing, 2),
            (word, Ephemeral, 3),
            (word, Passing, 4),
        ];
        assert_eq!(waits(&mut node, 3, &first), (2, 0, vec![0, 3, 4]));
        let then = [(word, Ephemeral, 5), (word, Ephemeral, 6)];
        assert_eq!(waits(&mut node, 3, &then), (2, 1, vec![3, 5, 6]));
    }

    /// ★ G-WORD-LOST at the node (F8-15e, ruling PH83; the step 1 plan's §3.123 item 4 (e); written before its run): THE
    /// TICK AFTER A LOST WORD KNOWS WHICH COMPUTER LOST IT. A passing word that goes names nobody, and the tick after
    /// that one names nobody again.
    ///
    /// Example: five words wait for a player whose line takes nothing, and the box holds two. The three oldest go; in
    /// the next tick the gateway finds the player's client, and it ends the session.
    ///
    /// PREDICTED on the text before: FAILS where the first word that counts goes (nobody was named).
    #[test]
    fn g_word_lost_the_next_tick_names_the_computer_that_lost_a_word() {
        use vd_sim::io::Durability::{Ephemeral, Passing};
        let (transport, _state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        let lost = |node: &mut ShardNode<PerPeerLanes>| {
            let lost = node.world_mut().resource::<LostWords>();
            let slow = lost
                .0
                .iter()
                .filter(|(_, loss)| **loss == LostWord::LineTooSlow);
            slow.map(|(peer, _)| *peer).collect::<Vec<NodeId>>()
        };
        let word = MsgClass::Control;
        let views = [(word, Ephemeral, 0), (word, Passing, 1), (word, Passing, 2)];
        assert_eq!(waits(&mut node, 2, &views), (1, 0, vec![0, 2]));
        assert_eq!(lost(&mut node), Vec::<NodeId>::new());
        let words = [(word, Ephemeral, 3), (word, Ephemeral, 4)];
        assert_eq!(waits(&mut node, 2, &words), (2, 1, vec![3, 4]));
        assert_eq!(lost(&mut node), vec![NodeId(10)]);
        assert_eq!(waits(&mut node, 2, &[]), (0, 0, vec![3, 4]));
        assert_eq!(lost(&mut node), Vec::<NodeId>::new());
    }

    /// ★ G-WORD-LONG at the node (F8-15e, a review's finding; ruling PH83; the step 1 plan's §3.123; written before its run):
    /// the transport refuses a word that no frame holds, and says so. The game hears in that tick which peer misses it,
    /// beside the ones that the flush named. A tile and a pose are no words.
    ///
    /// PREDICTED on the text before: FAILS (the notice was counted, and nobody was named).
    #[test]
    fn g_word_long_the_tick_of_the_notice_names_the_peer_that_misses_the_word() {
        use vd_sim::io::ShedReason::Unframable;
        let (transport, state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        let notice = |to: u64, class: MsgClass| Inbound::SendShed {
            to: NodeId(to),
            class,
            undelivered: MsgId(0),
            reason: Unframable,
        };
        let classes = [MsgClass::Control, MsgClass::Bulk, MsgClass::Snapshot];
        let notices = (20..).zip(classes);
        state.borrow_mut().inbound = notices.map(|(to, class)| notice(to, class)).collect();
        let slow = (NodeId(10), LostWord::LineTooSlow);
        node.world_mut()
            .resource_mut::<LostWords>()
            .0
            .extend([slow]);
        let mut line = PerPeerLanes { local: A, state };
        assert_eq!(drain_phase(&mut line, node.world_mut()), (3, 0, 3));
        let named = &node.world_mut().resource::<LostWords>().0;
        assert_eq!(*named, [slow, (NodeId(20), LostWord::TooLong)].into());
        // The flush of the tick writes the book anew.
        let _ = node.step_tick();
        assert_eq!(
            *node.world_mut().resource::<LostWords>(),
            LostWords::default()
        );
    }

    /// ★ G-BEHIND at the node (F8-15e; written before its run): the flush asks the transport what waits on the lane OF
    /// THE WORDS, and only for a client that was told a whole picture. PREDICTED on the text before: FAILS at the first
    /// flush.
    #[test]
    fn g_behind_the_flush_asks_what_waits_of_the_words() {
        const X: NodeId = NodeId(10);
        const Y: NodeId = NodeId(11);
        let (transport, state) = PerPeerLanes::with_caps(A, &[(X, 8), (Y, 8)]);
        let mut node = build_app(stub_cfg(A), transport);
        let much = vd_sim::runtime::WORDS_AHEAD_BYTES;
        for (peer, class, bytes) in [
            (X, MsgClass::Control, much),
            (Y, MsgClass::Control, much - 1),
            (Y, MsgClass::Bulk, much),
        ] {
            state.borrow_mut().waiting.insert((peer, class), bytes);
        }
        let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
        outbox.push_picture(X, vec![1].into());
        outbox.push_picture(Y, vec![2].into());
        let _ = node.step_tick();
        let behind = |node: &mut ShardNode<PerPeerLanes>| {
            let outbox = node.world_mut().resource::<OutboundBox>();
            [X, Y].map(|to| outbox.is_behind(to))
        };
        assert_eq!(behind(&mut node), [true, false]);
        state.borrow_mut().waiting.clear();
        let _ = node.step_tick();
        assert_eq!(behind(&mut node), [false, false]);
    }

    /// ★ G-CLOCK-WAITS 4 at the node (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a); written before its run): the flush
    /// asks the transport what waits on the lane OF THE CLOCK'S WORDS, for each peer of the clock. Four of the smallest frames wait
    /// there for X, a byte less for Y, and much waits for Y on another lane. Required: the next word goes to Y alone, and to both when
    /// the lanes are empty again. PREDICTED before the rule: FAILS at the first flush: both are told.
    #[test]
    fn g_clock_waits_4_the_flush_asks_what_waits_of_the_clocks_words() {
        use vd_wire::intershard::InterShardFlow;
        use vd_wire::seams::directory::DirectoryOp;
        const X: NodeId = NodeId(10);
        const Y: NodeId = NodeId(11);
        let (transport, state) = PerPeerLanes::with_caps(A, &[(X, 8), (Y, 8)]);
        let mut node = build_app(stub_cfg(A), transport);
        let four = vd_sim::runtime::CLOCK_WORDS_AHEAD * vd_sim::io::WAITING_FRAME_BYTES;
        for (peer, class, bytes) in [
            (X, MsgClass::Membership, four),
            (Y, MsgClass::Membership, four - 1),
            (Y, MsgClass::Control, four),
        ] {
            state.borrow_mut().waiting.insert((peer, class), bytes);
        }
        let word = InterShardFlow::Directory(DirectoryOp::ClockSync {
            universe_tick: vd_core::UniverseTick(41),
            epoch: vd_core::EpochId(7),
        });
        // One tick: it says the clock's word, and its flush counts. Who was told?
        let says = |node: &mut ShardNode<PerPeerLanes>| {
            let mut outbox = node.world_mut().resource_mut::<OutboundBox>();
            outbox.push_clock(&mut [X, Y].into_iter(), &word);
            let told: Vec<NodeId> = outbox.0.iter().map(|(to, ..)| *to).collect();
            let _ = node.step_tick();
            told
        };
        let first = [says(&mut node), says(&mut node)];
        state.borrow_mut().waiting.clear();
        let then = [says(&mut node), says(&mut node)];
        assert_eq!(
            (first, then),
            ([vec![X, Y], vec![Y]], [vec![Y], vec![X, Y]]),
            "[G-CLOCK-WAITS 4] who is told the word of each tick, before and behind the moment in which the lanes are empty"
        );
    }

    /// ★ G-BULK-STAYS (F8-15d, ruling PH83; written before its run): A TILE THAT WAITS IS NEVER THROWN AWAY, and it
    /// takes no room from the words. A tile goes once, so one that was thrown away here would lack for good.
    ///
    /// Example: a player lands over a slow line, and the gateway had 256 megabytes of an older planet's messages for
    /// them. Every tile comes in the end, and the words of the game have their own room beside them.
    ///
    /// PREDICTED on the text before: FAILS (five frames over the number go: the four tiles and the first word).
    #[test]
    fn g_bulk_stays_a_tile_that_waits_is_never_thrown_away() {
        use vd_sim::io::Durability::Ephemeral;
        let (transport, _state) = PerPeerLanes::with_caps(A, &[]);
        let mut node = build_app(stub_cfg(A), transport);
        let (tile, word) = (MsgClass::Bulk, MsgClass::Control);
        let frames = [
            (tile, 0),
            (tile, 1),
            (tile, 2),
            (word, 3),
            (tile, 4),
            (word, 5),
            (word, 6),
        ];
        let frames = frames.map(|(class, n)| (class, Ephemeral, n));
        let all = waits(&mut node, 2, &frames);
        assert_eq!(all, (1, 1, vec![0, 1, 2, 4, 5, 6]));
        // With room for every word nothing goes, however many tiles wait.
        assert_eq!(waits(&mut node, 2, &[]), (0, 0, all.2));
    }
}
