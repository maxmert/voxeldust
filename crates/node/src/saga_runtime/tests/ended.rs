//! ★ F8-14c (ruling PH83; the step 1 plan's §3.117): WHAT A HAND-OVER AND THE LIVENESS TRACKER DO WITH THE LAUNCHER'S
//! CERTAIN WORD that a process ended. Gates 2 and 3 of §3.117 item 4, and the tracker's own gate of the horizon's end.
//! Each prediction was written before its run.
//!
//! The rig of gate 2 is F8-1's one ([`n9`](super::n9)): the shipped cloud set at 20 ticks a second with the reaper off, so
//! D-3's reassign horizon is 140 ticks; the hand-over is stored at tick 0, so its deadlines fall at ticks 8, 16, 24 and so
//! on; its abort budget is 24 ticks. The realm manager hears the launcher's words after the saga system of its tick, so
//! what happens in tick 10 is read from tick 11 on.

use super::*;
use crate::rlm_runtime::{RlmReconcilerRes, reconcile_realm_lifecycle};
use bevy_ecs::prelude::World;
use bevy_ecs::schedule::IntoScheduleConfigs;
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
use vd_sim::io::RealmSpawner;
use vd_sim::io::mem::MemSpawner;
use vd_sim::rlm::RlmTuning;

/// The last tick that a gate drives.
const LAST: u64 = 400;

/// The shard that takes System 7's realm after its first holder ended.
const THIRD: NodeId = NodeId(5);

/// The rigs' directory: the shipped cloud set at 20 ticks a second, the reaper off.
fn cloud_directory() -> DirectoryCore {
    DirectoryCore::new(DirectoryTuning {
        reaper_interval_ticks: 0,
        ..DirectoryTuning::cloud(20)
    })
}

/// What the launcher says about one node: the tick in which its stop was ordered, and the tick in which its process ended.
#[derive(Clone, Copy)]
struct Fate {
    node: NodeId,
    stopped_at: Option<u64>,
    ended_at: Option<u64>,
}

/// The process of `node` ends in tick `at` by itself.
fn ends(node: NodeId, at: u64) -> Fate {
    Fate {
        node,
        stopped_at: None,
        ended_at: Some(at),
    }
}

/// Drives the deadline scan of `runtime` from tick 1 to [`LAST`] with the launcher's words about `fates`, and gives
/// System 7's realm to [`THIRD`] in the tick `new_owner_at`. After the scan of the tick of an end, the tracker forgets the
/// node, as the realm manager's system does at the word. Returns each tick in which `flow` goes to `to`.
fn drive(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    fates: &[Fate],
    new_owner_at: Option<u64>,
    to: NodeId,
    flow: &InterShardFlow,
) -> Vec<u64> {
    let mut ticks = Vec::new();
    for t in 1..=LAST {
        let past = |at: Option<u64>| at.is_some_and(|at| t > at);
        let ended = |node| {
            let mut of_it = fates.iter().filter(|fate| fate.node == node);
            of_it.any(|fate| past(fate.ended_at))
        };
        let retired = |node| {
            let mut of_it = fates.iter().filter(|fate| fate.node == node);
            of_it.any(|fate| past(fate.stopped_at) | past(fate.ended_at))
        };
        let mut outbox = OutboundBox::default();
        scan_deadlines_with(
            runtime,
            dir,
            &mut outbox,
            EpochId(1),
            UniverseTick(t),
            &retired,
            &ended,
        );
        ticks.extend(flows_to_node(&outbox, to).contains(flow).then_some(t));
        for fate in fates.iter().filter(|fate| fate.ended_at == Some(t)) {
            let _ = runtime.liveness.forget(fate.node);
        }
        if new_owner_at == Some(t) {
            let key = DirectoryKey::Realm(FROM_REALM);
            let fence = dir.head(key).expect("System 7 has a holder").fence;
            let _ = dir.commit_cas(key, fence, AuthorityRef::Shard(THIRD), UniverseTick(t));
        }
    }
    ticks
}

/// A runtime with the hand-over `state` stored at tick 0 after its commit at `fence`, a player's flushed bytes, and a
/// directory in which the player's session stands, the destination holds the player at that fence, and the source holds
/// System 7, the realm of the player's flushed place.
fn hand_over(state: SagaState, fence: Fence) -> (SagaRuntimeRes, DirectoryCore) {
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    inject_saga(&mut runtime, state, UniverseTick(0));
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let mut dir = cloud_directory();
    session_head(&mut dir);
    let system = DirectoryKey::Realm(FROM_REALM);
    for (key, node, fence) in [(subject(), DEST, fence), (system, SOURCE, Fence(1))] {
        let _ = dir.grant(key, AuthorityRef::Shard(node), fence, UniverseTick(0));
    }
    (runtime, dir)
}

/// The first tick in which the player's re-home goes to `to`, with the launcher's words about `fates`, and how many nodes
/// the tracker knows something about at the end: the hand-over committed at fence 1, and it waits for the destination's
/// promote.
fn rehome_to(to: NodeId, fates: &[Fate], new_owner_at: Option<u64>) -> (Option<u64>, usize) {
    let promoting = SagaState::Promoting {
        new_fence: Fence(1),
        promote_acked: false,
        dest_delivered: false,
        rehome_target: None,
    };
    let (mut runtime, mut dir) = hand_over(promoting, Fence(1));
    let rehome = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    let ticks = drive(&mut runtime, &mut dir, fates, new_owner_at, to, &rehome);
    (ticks.first().copied(), runtime.liveness.lengths()[0])
}

/// ★ GATE 2, G-ENDED-PARTY, the durable cases (a) to (e): a player's hand-over from System 7 into System 8, with the
/// launcher's words about its two shards. Required, exact, as the first tick of each step:
/// - (a) the destination's process ends in tick 10: the re-home to System 7 at tick 40, the first deadline past the abort
///   budget (the deadline at 16 is the first one that reads the word);
/// - (b) the destination's stop is ordered in tick 10, and its process closes for the whole run: the re-home at tick 160,
///   past the budget and the horizon of the latch at tick 16, as before F8-14c;
/// - (c) its stop is ordered in tick 10 and its process ends in tick 60: the re-home at tick 64, the first deadline that
///   reads the end;
/// - (d) the source's process ends in tick 10 while the hand-over waits for its demote: the destination's promote at
///   tick 16;
/// - (e) the source, which holds System 7, ended too, and another shard takes System 7 in tick 100: no re-home goes to the
///   source, and the re-home goes to the new holder at tick 104;
/// - at the end of each run the tracker knows nothing about a shard that ended, and in (b) it knows the one that closes.
///
/// PREDICTED on the code before F8-14c: FAILS in (a), (c), (d) and (e) (160 in each of them: the word waited for the
/// horizon as a run of notices does, and the tracker keeps each ended party), and (b) reads the same.
///
/// **Example.** A player walks from System 7 into System 8, and System 8's computer crashes. The launcher sees the end of
/// the process at once, and the player stands in System 7 again after two seconds. Before, it was eight seconds.
#[test]
fn g_ended_party_a_hand_over_never_waits_for_a_process_that_ended() {
    let a = rehome_to(SOURCE, &[ends(DEST, 10)], None);
    let closes = Fate {
        node: DEST,
        stopped_at: Some(10),
        ended_at: None,
    };
    let b = rehome_to(SOURCE, &[closes], None);
    let closed = Fate {
        ended_at: Some(60),
        ..closes
    };
    let c = rehome_to(SOURCE, &[closed], None);
    let demoting = SagaState::Demoting {
        new_fence: Fence(2),
        dest_delivered: false,
    };
    let (mut runtime, mut dir) = hand_over(demoting, Fence(2));
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: subject(),
        new_fence: Fence(2),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    });
    let gone = [ends(SOURCE, 10)];
    let promotes = drive(&mut runtime, &mut dir, &gone, None, DEST, &promote);
    let d = (promotes.first().copied(), runtime.liveness.lengths()[0]);
    let both = [ends(SOURCE, 10), ends(DEST, 10)];
    let e = [SOURCE, THIRD].map(|to| rehome_to(to, &both, Some(100)));
    assert_eq!(
        (a, b, c, d, e),
        (
            (Some(40), 0),
            (Some(160), 1),
            (Some(64), 0),
            (Some(16), 0),
            [(None, 0), (Some(104), 0)]
        ),
        "[G-ENDED-PARTY] (the first tick, the nodes that the tracker knows at the end) of: the re-home (a) after the destination's end, (b) with a stop that never ends, \
         (c) with a stop that ends in tick 60; (d) the promote after the source's end; (e) the re-home to the ended holder \
         of System 7 and to its next one"
    );
}

/// ★ GATE 2, the loose lane: a crate's hand-over waits for its destination's adopt. Required, exact: where the
/// destination's process ends in tick 10, one abandon goes to the source at tick 40; where the source's process ends in
/// tick 10, one discard goes to the destination at tick 40 and one lost crate is counted (its records were in the ended
/// shard alone, PH35). PREDICTED on the code before F8-14c: FAILS (160 in both).
///
/// **Example.** A crate floats from System 7 toward the galaxy, and System 7's computer crashes. The orchestrator ends the
/// hand-over after two seconds.
#[test]
fn g_ended_party_a_loose_hand_over_ends_at_its_budget() {
    let run =
        |ended: NodeId, to: NodeId, step_id: u32, arm: fn(TransientHandoff) -> InterShardFlow| {
            let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
            let waits = SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitAdopt,
                new_fence: Fence(2),
            };
            inject_saga(&mut runtime, waits, UniverseTick(0));
            let mut dir = cloud_directory();
            let flow = handoff(arm, step_id, Fence(2));
            let ticks = drive(&mut runtime, &mut dir, &[ends(ended, 10)], None, to, &flow);
            let counts = (
                runtime.dest_unreachable_resolutions(),
                runtime.batch_lost_source_crash(),
                runtime.live(),
            );
            (ticks, counts)
        };
    let abandon = run(
        DEST,
        SOURCE,
        TRANSIENT_ABANDON_STEP,
        InterShardFlow::TransientAbandon,
    );
    let discard = run(
        SOURCE,
        DEST,
        TRANSIENT_DISCARD_STEP,
        InterShardFlow::TransientDiscard,
    );
    assert_eq!(
        (abandon, discard),
        ((vec![40], (1, 0, 0)), (vec![40], (0, 1, 0))),
        "[G-ENDED-PARTY, loose] (the ticks of the end; the dead destinations, the lost things, the live hand-overs) after \
         the destination's end, and after the source's end"
    );
}

/// The coord of the star system `seed` (a launcher mints a node for a coord).
fn star(seed: u64) -> RealmCoord {
    let level = RealmLevel::new(RealmKindTag::System, seed);
    RealmCoord::from_path(RealmPath::from_levels(vec![level])).expect("one level has a leaf")
}

/// ★ GATE 2 (f): a player, a hull and a crate ask to cross into System 8, whose shard's process ended and whose key still
/// stands in the directory; no message to that shard has failed yet. Required, exact: no hand-over starts, nothing is
/// asked of anybody, and each request is counted as one toward a dead shard. With the launcher's word taken back (another
/// orchestrator that knows nothing about the end) the same requests start their three hand-overs. PREDICTED on the code
/// before F8-14c: FAILS (each request starts a hand-over, because only a latch stopped it).
///
/// **Example.** System 8's computer crashed 60 ms ago. A ship at the edge of System 7 asks to leave toward System 8. It
/// flies on in System 7 until the next computer of System 8 runs, and it never waits in a hand-over that nobody can end.
#[test]
fn g_ended_party_f_nothing_starts_to_cross_toward_a_process_that_ended() {
    let ask = |knows: bool| {
        let mut rig = Rig::new();
        rig.grant_subject(Fence(1));
        rig.grant_key(hull_key(), AuthorityRef::Shard(SOURCE), Fence(1));
        rig.grant_key(
            DirectoryKey::Realm(TO_REALM),
            AuthorityRef::Shard(DEST),
            Fence(5),
        );
        rig.grant_key(
            DirectoryKey::Session(CROSSING_SESSION),
            AuthorityRef::Gateway(GATEWAY),
            Fence(3),
        );
        // ★ F8-16c (the step 1 plan's §3.125, rule B-9): the source holds the realm that its crate leaves.
        rig.grant_key(
            DirectoryKey::Realm(FROM_REALM),
            AuthorityRef::Shard(SOURCE),
            Fence(2),
        );
        // The launcher minted the shards 2 and 3; the second one's process ended with no word on the wire.
        let launcher = MemSpawner::new(MemHub::new(), SOURCE, 8);
        for seed in [7, 8] {
            let _ = launcher
                .spawn_realm(&star(seed), UniverseTick(1))
                .expect("minted");
        }
        if knows {
            launcher.crash(DEST);
        }
        let rlm = RlmReconcilerRes::new(RlmTuning::default(), Box::new(launcher));
        rig.orch.world_mut().insert_resource(rlm);
        rig.settle(); // the realm manager hears the word
        let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
        rig.crossing_request(crossing_req(Fence(1)));
        rig.exterior_request(exterior_req(Fence(1)), false);
        rig.transient_crossing_request(TransientCrossingRequest {
            subject: loose_subject(),
            ..transient_req(Fence(2))
        });
        rig.settle();
        let quiet = [rig.drain_source(), rig.drain_dest(), rig.drain_gateway()]
            .iter()
            .all(Vec::is_empty);
        let dead = rig.count(SagaRuntimeRes::crossing_dest_dead);
        (rig.live(), quiet, dead)
    };
    assert_eq!(
        (ask(true), ask(false)),
        ((0, true, 3), (3, false, 0)),
        "[G-ENDED-PARTY (f)] (the live hand-overs, whether nothing was asked of anybody, the requests toward a dead \
         shard) with the word of the end, and without it"
    );
}

/// ★ G-HORIZON-NAMED (§3.117 item 3 (b)): THE TRACKER NAMES THE END OF EACH LATCHED NODE'S HORIZON ONCE, AND NO OTHER ONE.
/// The horizon is 10 ticks; two notices within 30 ticks latch. Node 5 is latched in tick 3 with its first notice in tick
/// 1, node 6 in tick 5 with its first in tick 4, node 7 by the launcher's order in tick 6; node 8 is latched in tick 7 and
/// answers in tick 9; node 9 is latched in tick 7 and forgotten in tick 9 (its process ended). Required, exact, asked at
/// each tick: each latch in its tick; node 8's answer in its tick; the horizon's end of 5 in tick 12, of 6 in tick 15 and
/// of 7 in tick 17 (strictly past the first notice's tick and the horizon); nothing about 8 and 9 after tick 9. With a
/// horizon of 0 the end is named strictly after the first notice's tick: in the tick of the latch where the first notice came
/// before it (nodes 5, 6, 8 and 9), and one tick later for node 7, whose order is its first notice. PREDICTED on the code
/// before F8-14c: does not build (that tracker takes no horizon).
///
/// **Example.** A planet's computer that the launcher did not start answers no more. The sweep looks at the planet when
/// the death is seen, and once more seven seconds later, when that computer has paused by itself. Between the two no sweep
/// reads the planet for it.
#[test]
fn g_horizon_named_the_tracker_names_each_end_of_a_horizon_once() {
    let run = |horizon: u64| {
        let mut lv = LivenessTracker::new(LivenessTuning {
            n_consecutive_unreachable: 2,
        });
        let notices = [
            (1, 5),
            (3, 5),
            (4, 6),
            (5, 6),
            (6, 8),
            (7, 8),
            (6, 9),
            (7, 9),
        ];
        let mut named: Vec<(u64, Vec<u64>)> = Vec::new();
        for t in 1..=40 {
            let now = UniverseTick(t);
            for (_, node) in notices.iter().filter(|(at, _)| *at == t) {
                lv.record_unreachable(NodeId(*node), now);
            }
            lv.latch_retired(NodeId(7), now, t == 6);
            if t == 9 {
                lv.record_ack(NodeId(8));
                assert!(lv.forget(NodeId(9)), "(a latch stood)");
            }
            let names: Vec<u64> = lv.take_changed(now, horizon).iter().map(|n| n.0).collect();
            named.extend((!names.is_empty()).then_some((t, names)));
        }
        (named, lv.lengths())
    };
    assert_eq!(
        run(10),
        (
            vec![
                (3, vec![5]),
                (5, vec![6]),
                (6, vec![7]),
                (7, vec![8, 9]),
                (9, vec![8]),
                (12, vec![5]),
                (15, vec![6]),
                (17, vec![7]),
            ],
            [3, 0]
        ),
        "[G-HORIZON-NAMED] (the tick, the nodes named), and at the end (the nodes it knows, the horizons it waits for)"
    );
    assert_eq!(
        run(0),
        (
            vec![
                (3, vec![5]),
                (5, vec![6]),
                (6, vec![7]),
                (7, vec![7, 8, 9]),
                (9, vec![8]),
            ],
            [3, 0]
        ),
        "[G-HORIZON-NAMED] the same with the renewals off (a horizon of 0)"
    );
}

/// ★ G-HEARS-NOBODY (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4): THE TRACKER JUDGES NO DEATH WHILE EACH
/// COMPUTER THAT THE CLOCK NAMES IS SILENT, AND EACH OF THEM FROM THE FIRST WORD ON. The horizon is 10 ticks; two
/// notices within 30 ticks latch; node 5 is latched in tick 2 with its first notice in tick 1. Required, exact, asked
/// at each tick:
/// - the clock names 1, 2 and 5, and the first notices of 1 and 2 come in tick 8: the state starts there; the word of 1
///   in tick 20 ends it. Node 5 is named at its latch, at both changes, and in tick 31, where its death first counts
///   (20 + 10, and strictly past it). Node 2, whose second notice comes in tick 22, is latched from tick 20 on too, so
///   its horizon ends in tick 31;
/// - the clock names 5 alone: the state never starts, and the death counts from tick 12 on;
/// - the clock names 1 and 5, and in tick 12 the launcher starts 6, which no notice names yet: the state ends there, it
///   starts again at the first notice of 6 in tick 14, and the word of 1 in tick 20 ends it. No death counts before
///   tick 31.
///
/// PREDICTED on the code before F8-15a: does not build (that tracker knows no such state).
///
/// **Example.** The orchestrator's cable is out. Each planet's computer and each gateway go silent for it in one
/// second. It takes nothing from any of them, and when one of them answers, the others get seven seconds to answer too.
#[test]
fn g_hears_nobody_the_tracker_judges_from_the_first_word_on() {
    type Names = Vec<(u64, Vec<u64>)>;
    let run = |fixed: &[u64], started: Option<u64>, notices: &[(u64, u64)], word_of_1: u64| {
        let mut lv = LivenessTracker::new(LivenessTuning {
            n_consecutive_unreachable: 2,
        });
        let fixed: Vec<NodeId> = fixed.iter().copied().map(NodeId).collect();
        let (mut changes, mut named, mut counts) = (Vec::new(), Names::new(), None);
        for t in 1..=60 {
            let now = UniverseTick(t);
            for (_, node) in notices.iter().filter(|(at, _)| *at == t) {
                lv.record_unreachable(NodeId(*node), now);
            }
            if t == word_of_1 {
                lv.record_ack(NodeId(1));
            }
            let mut launched = BTreeSet::from([NodeId(5)]);
            launched.extend(started.filter(|at| *at <= t).map(|_| NodeId(6)));
            changes.extend(lv.judge_own_link(&fixed, &launched, now).map(|to| (t, to)));
            let names: Vec<u64> = lv.take_changed(now, 10).iter().map(|n| n.0).collect();
            named.extend((!names.is_empty()).then_some((t, names)));
            counts = counts.or(lv.past_reassign_horizon(NodeId(5), now, 10).then_some(t));
        }
        (changes, named, counts)
    };
    let of_5 = |ticks: &[u64]| -> Names { ticks.iter().map(|t| (*t, vec![5])).collect() };
    let its_cable = run(
        &[1, 2],
        None,
        &[(1, 5), (2, 5), (8, 1), (8, 2), (22, 2)],
        20,
    );
    let mut names = of_5(&[2, 8, 20]);
    names.extend([(22, vec![2]), (31, vec![2, 5])]);
    assert_eq!(
        its_cable,
        (vec![(8, true), (20, false)], names, Some(31)),
        "[G-HEARS-NOBODY] (the changes of the state; the tick, the nodes named; the tick from which 5's death counts)"
    );
    assert_eq!(
        run(&[], None, &[(1, 5), (2, 5)], 20),
        (vec![], of_5(&[2, 12]), Some(12)),
        "[G-HEARS-NOBODY] the same with one computer named"
    );
    assert_eq!(
        run(&[1], Some(12), &[(1, 5), (2, 5), (8, 1), (14, 6)], 20),
        (
            vec![(8, true), (12, false), (14, true), (20, false)],
            of_5(&[2, 8, 12, 14, 20, 31]),
            Some(31)
        ),
        "[G-HEARS-NOBODY] the same with a computer that the launcher starts in tick 12"
    );
}

/// ★ GATE 3, G-TRACKER-BOUNDED, through the saga system and the realm manager's system, in their order: 1 000 launched
/// shards crash one after another, one in each tick. Three notices about each one come before the word of its end, one in
/// the tick of the word, and two after it; meanwhile a gateway of a fixed number answers nothing and stays latched.
/// Required, exact: at the end the tracker knows the gateway alone, with its first notice as at the start, it waits for no
/// horizon of a node that ended, and each notice is counted. PREDICTED on the code before F8-14c: FAILS (1 001 entries).
///
/// **Example.** The cluster runs for a year, and a thousand computers end each day. The orchestrator's memory names the
/// ones that run now, and not the ones of last spring.
#[test]
fn g_tracker_bounded_it_knows_nothing_about_a_process_that_ended() {
    const SHARDS: u64 = 1_000;
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1_000), 8);
    let shards: Vec<NodeId> = (0..SHARDS)
        .map(|i| launcher.spawn_realm(&star(i), UniverseTick(1)))
        .collect::<Result<_, _>>()
        .expect("minted");
    let mut world = World::new();
    world.insert_resource(ClockSample::default());
    world.insert_resource(InboundBox::default());
    world.insert_resource(OutboundBox::default());
    world.insert_resource(DirectoryRes(cloud_directory()));
    let liveness = LivenessTuning {
        n_consecutive_unreachable: 3,
    };
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.set_liveness_tuning(liveness);
    world.insert_resource(runtime);
    world.insert_resource(crate::orchestrator::DynamicClockPeers::default());
    world.insert_resource(crate::peer_book::PeerBook::default());
    world.insert_resource(RlmReconcilerRes::new(
        RlmTuning::cloud(20),
        Box::new(launcher.clone()),
    ));
    let mut tick = vd_sim::schedule::tick_schedule();
    tick.add_systems((drive_sagas_core, reconcile_realm_lifecycle).chain());
    let notice = |to: NodeId| Inbound::NodeUnreachable {
        to,
        class: MsgClass::Membership,
        undelivered: MsgId(0),
    };
    let mut said = 0;
    for t in 1..=SHARDS + 40 {
        // The shard `i` is named by notices in the ticks `i + 7` to `i + 12`, and it crashes in the tick `i + 10`; the realm
        // manager hears the word in that tick, after the saga system read the notices of the tick.
        let shard = |back: u64| shards.get(t.checked_sub(back)? as usize).copied();
        let mut about: Vec<NodeId> = (7..=12).filter_map(shard).collect();
        about.extend((t <= 3).then_some(GATEWAY));
        said += about.len() as u64;
        world.resource_mut::<ClockSample>().universe_tick = UniverseTick(t);
        world.resource_mut::<InboundBox>().0 = about.into_iter().map(notice).collect();
        shard(10).into_iter().for_each(|node| launcher.crash(node));
        tick.run(&mut world);
    }
    let runtime = world.resource::<SagaRuntimeRes>();
    assert_eq!(
        (
            runtime.liveness.lengths(),
            runtime.liveness.latched_since(GATEWAY),
            runtime.liveness_notices,
            said
        ),
        (
            [1, 0],
            Some(UniverseTick(1)),
            6 * SHARDS + 3,
            6 * SHARDS + 3
        ),
        "[G-TRACKER-BOUNDED] (the nodes that the tracker knows and the horizons that it waits for; the first notice of the \
         gateway's death; the notices counted and said)"
    );
}
