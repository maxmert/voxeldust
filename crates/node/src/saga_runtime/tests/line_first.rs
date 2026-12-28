//! ★ F8-16b (ruling PH83; the step 1 plan's §3.124 part A2, rule 1): THE ORCHESTRATOR READS ITS LINE, AND THEN IT JUDGES,
//! AND A DEADLINE COUNTS THE TICKS THAT THE ORCHESTRATOR LIVED. Behind a hang of its computer the clock of the universe goes on by
//! the ticks of the hang in one step. The orchestrator scanned the deadlines before it read its line, so each hand-over
//! that waited for an answer was over its deadline in that step, although the answer lay in the line: the orchestrator gave
//! it up, or read the other computer as dead for the whole hang. Where the whole program stood, and not its tick alone, the
//! line is still empty in that step, and the answers come a moment later.
//!
//! Each gate runs the orchestrator's own tick (the saga runtime's rig), with the game's clock (a window of 57 ticks).
//!
//! **Example.** A player flies from System 7 into the galaxy, and System 7 says where the player is. In that moment the
//! orchestrator's computer reads a slow disk for five seconds. When it goes on, the word of System 7 lies in its line, and
//! the player goes over. Before, the orchestrator called the flight off and began it again.

use super::no_copy::{clock, head_of, no_copy, player, realm_grant, send, waiting};
use super::*;

/// How many periods pass until the next step of an orchestrator that hangs for 100 ticks, five seconds.
const HUNG: u32 = 101;

/// The orchestrator hangs, and takes its next step: what lies in its line comes with it.
fn hangs(rig: &mut Rig) {
    rig.hub.pump();
    rig.orch.periods_passed(HUNG);
    let _ = rig.orch.step_tick();
    rig.hub.pump();
}

/// One step on schedule, or behind a hang.
fn steps(rig: &mut Rig, is_hung: bool) {
    if is_hung {
        hangs(rig);
    } else {
        rig.settle();
    }
}

/// The word of the source that answers a flush.
fn flushed() -> InterShardFlow {
    record(42, flushed_pose())
}

/// The same with the player's record at `pose`, which holds the player's inputs up to `held`.
fn record(held: u64, pose: StampedPose) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::SourceFlushed {
        transfer_id: XFER,
        step_id: FLUSH_SOURCE_STEP,
        pose,
        drained_seq: held,
        state: vec![],
    })
}

/// The places of the records that cross to the destination in `heard`.
fn crossed(heard: Vec<Inbound>) -> Vec<StampedPose> {
    let words = heard.into_iter().filter_map(|word| match word {
        Inbound::Wire { bytes, .. } => postcard::from_bytes(&bytes).ok(),
        _ => None,
    });
    let poses = words.filter_map(|word| match word {
        InterShardFlow::Transfer(TransferEnvelope {
            payload: TransitionPayload::StubCrossing { pose, .. },
            ..
        }) => Some(pose),
        _ => None,
    });
    poses.collect()
}

/// A player's hand-over that waits for the flush alone, by the shipped words of each step before it.
fn waits_for_its_flush() -> Rig {
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
    );
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 42,
    });
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 42,
    });
    assert_eq!(
        rig.saga_state(XFER),
        SagaState::Freezing {
            marker_seq: 42,
            frozen_drained: Some(42),
            flushed: false
        },
        "the fixture: the hand-over waits for the flush alone"
    );
    rig
}

/// ★ G-LINE-FIRST (1): the flush comes in the hang (it lies in the line of the next step), or one to five steps behind it
/// (the whole program stood, and the word comes a moment later). PREDICTED: on the text before the cure the hand-over is
/// given up in the hang's step in each case (`Aborting`); with the cure it goes on to its commit in the step that reads the
/// flush, and the player's record names the galaxy at fence 2.
#[test]
fn g_line_first_a_flush_that_waited_behind_a_hang_moves_its_hand_over() {
    let moved = [0, 1, 5].map(|behind| {
        let mut rig = waits_for_its_flush();
        for step in 0..=behind {
            if step == behind {
                send(&mut rig, false, &flushed());
            }
            steps(&mut rig, step == 0);
        }
        (rig.saga_state(XFER), head_of(&mut rig, subject()))
    });
    let new_fence = Fence(2);
    let committed = (
        SagaState::Swapping { new_fence },
        Some((AuthorityRef::Shard(DEST), new_fence)),
    );
    assert_eq!(
        moved, [committed; 3],
        "(the hand-over's state, the player's record) where the flush comes 0, 1 and 5 steps behind the hang"
    );
}

/// ★ G-LOOKS, AT THE ORCHESTRATOR: THE WORDS OF THE WIN, AND ONE RECORD FOR ONE HAND-OVER (F8-16a, rule 18; the step 1 plan's
/// §3.124 item 3b; written before its run). The player's record holds the inputs up to 40, and the gateway's cut stands behind
/// the 42. Required: the gateway hears that the cut goes back to the 40, and then the commit, in one tick on one lane. Behind
/// the win System 7's answer comes a second time, from another place and with the 43 in it, as a line can bring it. Required: each
/// record that crosses to the galaxy, also the one that is said again, is the first one, whose number the gateway heard.
///
/// PREDICTED on the text before: FAILS at both (the gateway hears the commit alone, and the second record crosses).
///
/// **Example.** A player flies out of System 7 and turns the mouse, and the orchestrator's line stutters. The player comes to the
/// galaxy at the place where the record left, and hears the two looks behind it there.
#[test]
fn g_looks_the_win_says_the_records_own_number_and_one_record_crosses() {
    let mut rig = waits_for_its_flush();
    let _ = rig.drain_gateway();
    send(&mut rig, false, &record(40, flushed_pose()));
    rig.settle();
    let goes_back = TransferControl::FreezeSource {
        transfer: XFER,
        session: SESSION,
        marker_seq: 40,
        dest: DEST,
    };
    let commits = TransferControl::CommitAuthority {
        transfer: XFER,
        session: SESSION,
        new_fence: Fence(2),
        subject: subject(),
    };
    assert_eq!(rig.drain_gateway(), [goes_back, commits].map(saga_wire));
    let elsewhere = StampedPose {
        universe_tick: UniverseTick(flushed_pose().universe_tick.0 + 3),
        ..flushed_pose()
    };
    send(&mut rig, false, &record(43, elsewhere));
    for _ in 0..20 {
        rig.settle();
    }
    assert_eq!(crossed(rig.drain_dest()), [flushed_pose(); 3]);
}

/// ★ G-LINE-FIRST (2): the flush never comes. The hand-over is given up in the step in which the abort's budget of 24 ticks
/// is over, as the orchestrator lived them, with a hang in the first step, in the tenth one, or with none. PREDICTED: on the
/// text before the cure in the step of the hang.
#[test]
fn g_line_first_a_deadline_counts_the_ticks_that_the_orchestrator_lived() {
    let given_up = [None, Some(1), Some(10)].map(|hang| {
        let mut rig = waits_for_its_flush();
        (1..=60).find(|step| {
            steps(&mut rig, hang == Some(*step));
            matches!(rig.saga_state(XFER), SagaState::Aborting { .. })
        })
    });
    assert_eq!(
        given_up,
        [Some(24); 3],
        "the step that gives the hand-over up: no hang, one in the first step, one in the tenth"
    );
}

/// ★ G-LINE-FIRST (3): the galaxy says once that it holds no copy of the player, because the player's bytes came later than
/// the promote. The orchestrator hangs, and meanwhile the galaxy takes the player and says so. PREDICTED: on the text before
/// the cure the one answer is as old as the hang, so the orchestrator orders the galaxy to give the player up and lands them
/// at System 7 again, at the place where they left; with the cure the player stays in the galaxy.
#[test]
fn g_line_first_one_answer_no_copy_before_a_hang_is_no_run_of_answers() {
    let (mut rig, t0) = waiting(&player());
    send(&mut rig, false, &realm_grant());
    while clock(&mut rig) < t0 + 8 {
        rig.settle();
    }
    send(&mut rig, true, &no_copy());
    rig.settle();
    send(
        &mut rig,
        true,
        &InterShardFlow::SagaAck(TransferControlAck::PromoteAck { transfer: XFER }),
    );
    let mut re_homed = 0;
    for step in 0..60 {
        steps(&mut rig, step == 0);
        let to_dest = decoded(&rig.drain_dest());
        let ordered = |flow: &InterShardFlow| matches!(flow, InterShardFlow::Demote(_));
        re_homed += to_dest.iter().filter(|flow| ordered(flow)).count();
    }
    assert_eq!(
        (re_homed, head_of(&mut rig, subject())),
        (0, Some((AuthorityRef::Shard(DEST), Fence(2)))),
        "(the orders to the galaxy to give the player up, the player's record)"
    );
}

/// ★ G-LINE-FIRST (3b): the galaxy answers "no copy" one step behind each promote, and the orchestrator hangs in the step
/// behind the first answer. Required: the player comes back to System 7 after as many steps as with no hang, 40: the run is
/// as old as the abort's budget in ticks that the orchestrator lived. (The first form of the cure moved each other time of a
/// hand-over, and no gate held this one.) PREDICTED: PASS; where the run counts the ticks of the hang, at step 16.
#[test]
fn g_line_first_a_run_of_answers_counts_the_ticks_that_the_orchestrator_lived() {
    let comes_back = [None, Some(10)].map(|hang| {
        let (mut rig, _) = waiting(&player());
        send(&mut rig, false, &realm_grant());
        let mut answers = false;
        (1..=60).find(|step| {
            if answers {
                send(&mut rig, true, &no_copy());
            }
            steps(&mut rig, hang == Some(*step));
            let to_dest = decoded(&rig.drain_dest());
            let says = |is: fn(&InterShardFlow) -> bool| to_dest.iter().any(is);
            answers = says(|flow| matches!(flow, InterShardFlow::Promote(_)));
            says(|flow| matches!(flow, InterShardFlow::Demote(_)))
        })
    });
    assert_eq!(
        comes_back,
        [Some(40); 2],
        "the step that orders the galaxy to give the player up: with no hang, and with one behind the first answer"
    );
}

/// A crate's hand-over that waits for its adopt, with its source latched dead, driven to the step whose scan finds the
/// source dead for the first time. ★ F8-16c (the step 1 plan's §3.125, rule B-9): another computer holds the realm that the
/// crate left, so its first one can hold no crate any more, and the loss can come.
fn waits_for_its_adopt_beside_a_dead_source() -> Rig {
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.grant_key(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(THIRD),
        Fence(1),
    );
    let now = clock(&mut rig);
    let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
    inject_saga_ctx(
        &mut runtime,
        transient_ctx(Fence(2)),
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: Fence(2),
        },
        UniverseTick(now),
    );
    runtime
        .liveness
        .record_unreachable(SOURCE, UniverseTick(now));
    for _ in 0..8 {
        rig.settle();
    }
    rig
}

/// Whether the crate's hand-over still lives, and how many crates the orchestrator counted as lost with their source.
fn crates(rig: &mut Rig) -> (usize, u64) {
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    (runtime.live(), runtime.batch_lost_source_crash())
}

/// ★ G-LINE-FIRST (4), CA-1's guarantee through the orchestrator's own tick: a crate's source died, and the destination says
/// that it took the crate in the very step in which the budget of the loss is over. No crate is counted as lost, and its
/// hand-over goes on. PREDICTED: PASS on both texts (before, a pass of its own read that one word ahead of the scan); FAILS
/// where the scan runs before the line. The twin with no such word counts the loss in that step.
#[test]
fn g_line_first_a_crate_that_was_taken_in_the_last_step_is_not_lost() {
    let ends = [true, false].map(|is_taken| {
        let mut rig = waits_for_its_adopt_beside_a_dead_source();
        for _ in 1..saga::DEFAULT_ABORT_DEADLINE_TICKS {
            rig.settle();
        }
        let before = crates(&mut rig);
        if is_taken {
            rig.batch_adopted(XFER);
        } else {
            rig.settle();
        }
        (before, crates(&mut rig))
    });
    assert_eq!(
        ends,
        [((1, 0), (1, 0)), ((1, 0), (0, 1))],
        "(live, lost) before the last step and behind it: with the word of the destination, and without it"
    );
}

/// ★ G-LINE-FIRST (5), A LOSS: a crate's source died, and the orchestrator hangs in the step behind the one in which it saw
/// so. The destination says at each tick that it took the crate, but the word is not in the line yet. PREDICTED: on the text
/// before the cure the orchestrator counts the crate as lost in the hang's step, and orders the destination to destroy it;
/// with the cure the loss comes only where the word is missing for 24 ticks that the orchestrator lived.
#[test]
fn g_line_first_no_crate_is_lost_by_a_hang_of_the_orchestrator() {
    let lost_at = [None, Some(1)].map(|hang| {
        let mut rig = waits_for_its_adopt_beside_a_dead_source();
        (1..=60).find(|step| {
            steps(&mut rig, hang == Some(*step));
            crates(&mut rig).1 == 1
        })
    });
    assert_eq!(
        lost_at,
        [Some(24); 2],
        "the step that counts the crate as lost: with no hang, and with one in the first step"
    );
}

/// ★ G-LINE-FIRST (6): the realm that somebody flies to is held running for as long as the age of a hand-over allows, in
/// ticks that the orchestrator lived. PREDICTED: on the text before the cure the realm is let go in the hang's step.
#[test]
fn g_line_first_a_hang_lets_no_realm_go_that_somebody_flies_to() {
    let max_age = crate::universe_clock::GAME.window_ticks - 1;
    let lets_go = [None, Some(1)].map(|hang| {
        let mut rig = waits_for_its_flush();
        let opened = rig.orch.world_mut().resource::<SagaRuntimeRes>().sagas[&XFER].opened;
        let lived = clock(&mut rig) - opened.0;
        let gone = (1..=200).find(|step| {
            steps(&mut rig, hang == Some(*step));
            // (The hand-over is kept alive: this gate reads its age alone.)
            let now = UniverseTick(clock(&mut rig));
            let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
            runtime.sagas.get_mut(&XFER).expect("the hand-over").since = now;
            !runtime
                .arriving_dest_realms(now, max_age)
                .0
                .contains(&TO_REALM)
        });
        gone.map(|step| step + lived)
    });
    assert_eq!(
        lets_go,
        [Some(max_age + 1); 2],
        "the age, in steps, at which the realm is let go: with no hang, and with one in the first step"
    );
}

/// ★ G-LINE-FIRST (7), both computers of a crate's hand-over die: its source first, and its destination right behind the
/// word that it took the crate. The hand-over ends, and it counts the destination's death once and no loss with the source.
/// PREDICTED: PASS on both texts. (The older form of this case set CA-1's flag by hand.)
#[test]
fn g_line_first_a_hand_over_whose_two_computers_died_ends_by_the_second_death() {
    let mut rig = waits_for_its_adopt_beside_a_dead_source();
    rig.batch_adopted(XFER);
    let now = UniverseTick(clock(&mut rig));
    let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
    runtime.liveness.record_unreachable(DEST, now);
    for _ in 0..100 {
        rig.settle();
    }
    let ends = crates(&mut rig);
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    let resolved = (
        runtime.source_unreachable_resolutions(),
        runtime.dest_unreachable_resolutions(),
    );
    assert_eq!(
        (ends, resolved),
        ((0, 0), (1, 1)),
        "((live, lost with its source), (the source's death resolved, the destination's))"
    );
}
