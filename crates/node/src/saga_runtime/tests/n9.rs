//! ★ F8-1, N9's CURE (ruling PH59; the step 1 plan's §3.89): THE DEAD-SHARD RULES OF A HAND-OVER READ THE LATCH, PAST
//! D-3's REASSIGN HORIZON. Five gates through the deadline scan. Each prediction was written before its run (§3.89 item
//! 4), and each gate drives the scan with the API of `a5cfb0f0`, so it runs on the build before the cure and after it.
//!
//! Each gate stands on the rigs' D-3 set (S0's H21): a lease of 40 ticks renewed each 10, a self-fence grace of 60 and a
//! reassign horizon of 140 ticks; three notices within 30 ticks latch a death. The hand-over is stored at tick 0, so its
//! deadlines fall at ticks 8, 16, 24 and so on. A node dies at tick 0; the re-dials' notices toward it come at ticks 7,
//! 15, 31, 63, 127, 227 and 327 (S0's H20), each one after the scan of its tick, as in `drive_sagas`.

use super::*;

/// The ticks of the re-dials' notices toward a node that died at tick 0 (S0's H20: the re-dials at 1, 3, 7, 15, 31, 63,
/// 127 and 227 ticks, then each 100 ticks; the notices from the third re-dial).
pub(super) const NOTICES: [u64; 7] = [7, 15, 31, 63, 127, 227, 327];

/// The last tick that a gate drives.
pub(super) const LAST: u64 = 400;

/// The first deadline past the reassign horizon of a death whose first notice came at tick 7: 7 + 40 + 100 = 147, and
/// the deadlines fall each 8 ticks.
const PAST_THE_HORIZON: u64 = 152;

/// The rigs' directory (S0's H21): the shipped cloud set at 20 ticks a second, the reaper off.
pub(super) fn rig_directory() -> DirectoryCore {
    DirectoryCore::new(DirectoryTuning {
        reaper_interval_ticks: 0,
        ..DirectoryTuning::cloud(20)
    })
}

/// The rigs' liveness (S0's H21): three notices within 30 ticks latch a death.
pub(super) fn rig_liveness() -> LivenessTuning {
    LivenessTuning {
        n_consecutive_unreachable: 3,
    }
}

/// A runtime with `liveness`, and the hand-over `state` stored at tick 0.
pub(super) fn runtime_with(state: SagaState, liveness: LivenessTuning) -> SagaRuntimeRes {
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.set_liveness_tuning(liveness);
    inject_saga(&mut runtime, state, UniverseTick(0));
    runtime
}

/// Drive the deadline scan at each tick from 1 to [`LAST`]. After the scan of each tick come the re-dials' notices
/// toward `dead` ([`NOTICES`]), and, at `speaks_at`, one inbound from `dead` (a new life speaks; no notice comes after
/// it). Returns each tick at which `seen` reads true on the runtime and on that tick's messages.
fn drive(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    dead: NodeId,
    speaks_at: Option<u64>,
    seen: impl Fn(&SagaRuntimeRes, &OutboundBox) -> bool,
) -> Vec<u64> {
    let mut ticks = Vec::new();
    for t in 1..=LAST {
        let mut outbox = OutboundBox::default();
        scan_deadlines(runtime, dir, &mut outbox, EpochId(1), UniverseTick(t));
        if seen(runtime, &outbox) {
            ticks.push(t);
        }
        let spoke = speaks_at.is_some_and(|s| t >= s);
        if NOTICES.contains(&t) & !spoke {
            runtime.liveness.record_unreachable(dead, UniverseTick(t));
        }
        if speaks_at == Some(t) {
            runtime.liveness.record_ack(dead);
        }
    }
    ticks
}

/// The abandon of the test's loose hand-over, as the orchestrator sends it to the source.
fn abandon() -> InterShardFlow {
    InterShardFlow::TransientAbandon(TransientHandoff {
        transfer: XFER,
        step_id: TRANSIENT_ABANDON_STEP,
        fence: Fence(2),
    })
}

/// A loose hand-over that waits for its destination's adopt.
fn awaits_adopt() -> SagaState {
    SagaState::BatchHandoff {
        phase: BatchHandoffPhase::AwaitAdopt,
        new_fence: Fence(2),
    }
}

/// ★ G-N9-ABANDON (F8-1; §3.89 item 4). A crate's hand-over from System 7 waits for the galaxy's adopt, and the galaxy's
/// shard dies. PREDICTED before the run: one abandon (the count of dead destinations 1, the abandon to the source) at
/// tick 152, the first deadline past the reassign horizon, and nothing before; on `a5cfb0f0` no abandon in 400 ticks
/// (N9: the rule reads the pulse, which ends 7 ticks after the latch).
///
/// **Example.** A crate floats from System 7 toward the galaxy, and the galaxy's computer dies. About 7.6 s after the
/// death the hand-over ends, and System 7 drops its copy of the crate (an accounted loss, (oooo)).
#[test]
fn g_n9_abandon_a_dead_destination_ends_the_hand_over_past_the_horizon() {
    let mut runtime = runtime_with(awaits_adopt(), rig_liveness());
    let mut dir = rig_directory();
    let abandons = drive(&mut runtime, &mut dir, DEST, None, |_, outbox| {
        flows_to_node(outbox, SOURCE).contains(&abandon())
    });
    assert_eq!(
        (
            abandons,
            runtime.dest_unreachable_resolutions(),
            runtime.live()
        ),
        (vec![PAST_THE_HORIZON], 1, 0),
        "(the ticks of an abandon, the dead destinations, the live hand-overs)"
    );
}

/// ★ G-N9-REHOME (F8-1; §3.89 item 4). A player's hand-over into the galaxy committed and waits in `Promoting`, and the
/// galaxy's shard dies. PREDICTED before the run: the re-home to System 7 (the owner of the flushed pose's realm) at
/// tick 152, and nothing before; the player's head then names System 7 at the next fence; on `a5cfb0f0` no re-home.
///
/// **Example.** A player walks from System 7 into the galaxy, and the galaxy's computer dies after the commit. About
/// 7.6 s after the death System 7 lands the player again from its bytes at its flushed place.
#[test]
fn g_n9_rehome_a_dead_destination_re_homes_the_thing_past_the_horizon() {
    let mut runtime = runtime_with(
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        rig_liveness(),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let mut dir = rig_directory();
    session_head(&mut dir); // the player's session stands (its client is connected)
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(DEST),
        Fence(1),
        UniverseTick(0),
    );
    let _ = dir.grant(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(SOURCE),
        Fence(1),
        UniverseTick(0),
    );
    let rehome = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    let rehomes = drive(&mut runtime, &mut dir, DEST, None, |_, outbox| {
        flows_to_node(outbox, SOURCE).contains(&rehome)
    });
    let head = dir.head(subject()).map(|r| (r.authority, r.fence));
    assert_eq!(
        (rehomes.first().copied(), head),
        (
            Some(PAST_THE_HORIZON),
            Some((AuthorityRef::Shard(SOURCE), Fence(2)))
        ),
        "(the first re-home, the player's head)"
    );
}

/// ★ G-N9-CELL1 (F8-1; §3.89 item 4). A player's hand-over from System 7 committed and waits in `Demoting`, and System
/// 7's shard dies. PREDICTED before the run: the destination's promote (the count of dead sources 1) at tick 152, and
/// nothing before; on `a5cfb0f0` at tick 32, inside the pulse and before the horizon (the new holder before the old one
/// fenced its realm: N10's mechanism).
///
/// **Example.** A player walks from System 7 into the galaxy, and System 7's computer dies before it gave the player up.
/// The galaxy takes the player when System 7 has fenced its realm by D-3's own bound, never before.
#[test]
fn g_n9_cell1_a_dead_source_promotes_the_destination_past_the_horizon() {
    let mut runtime = runtime_with(
        SagaState::Demoting {
            new_fence: Fence(2),
            dest_delivered: false,
        },
        rig_liveness(),
    );
    let mut dir = rig_directory();
    session_head(&mut dir); // the player's session stands (its client is connected)
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: subject(),
        new_fence: Fence(2),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    });
    let promotes = drive(&mut runtime, &mut dir, SOURCE, None, |_, outbox| {
        flows_to_node(outbox, DEST).contains(&promote)
    });
    assert_eq!(
        (
            promotes.first().copied(),
            runtime.source_unreachable_resolutions()
        ),
        (Some(PAST_THE_HORIZON), 1),
        "(the first promote, the dead sources)"
    );
}

/// ★ G-N9-COMEBACK (F8-1; §3.89 item 4), THE GUARD: as G-N9-ABANDON, but the galaxy's new life speaks at tick 100,
/// before the horizon, and no notice comes after it. PREDICTED before the run: no abandon in 400 ticks; the latch read
/// after each scan from tick 32 (the notice at tick 31 comes after that tick's scan) to tick 100 (the inbound comes after
/// that tick's scan), and never after it; it passes on both builds (F8-1 drops nothing for a shard that came back).
///
/// **Example.** The galaxy's computer starts again 5 s after its crash. The crate's hand-over goes on with the galaxy's
/// new life, and System 7 keeps its copy.
#[test]
fn g_n9_comeback_a_destination_that_speaks_again_keeps_the_hand_over() {
    let mut runtime = runtime_with(awaits_adopt(), rig_liveness());
    let mut dir = rig_directory();
    let latched = drive(&mut runtime, &mut dir, DEST, Some(100), |runtime, _| {
        runtime.liveness.is_latched_dead(DEST)
    });
    assert_eq!(
        (
            latched.first().copied(),
            latched.last().copied(),
            latched.len(),
            runtime.dest_unreachable_resolutions(),
            runtime.live(),
        ),
        (Some(32), Some(100), 69, 0, 1),
        "(the first and the last latched tick, the latched ticks, the dead destinations, the live hand-overs)"
    );
}

/// ★ G-N9-INERT (F8-1; §3.89 item 4), THE GUARD WHERE D-3 IS OFF: as G-N9-ABANDON with the renewals off (the default
/// directory) and the default liveness (one notice latches). PREDICTED before the run: the abandon at tick 32 (the latch
/// at the first notice, tick 7; the budget from the deadline at tick 8; its 24 ticks at tick 32); it passes on both
/// builds.
///
/// **Example.** On a dev cluster with no lease renewals, a crate's hand-over toward a dead galaxy ends 1.6 s after the
/// death, as before F8-1.
#[test]
fn g_n9_inert_with_the_renewals_off_the_budget_alone_decides() {
    let mut runtime = runtime_with(awaits_adopt(), LivenessTuning::default());
    let mut dir = DirectoryCore::new(DirectoryTuning::default());
    let abandons = drive(&mut runtime, &mut dir, DEST, None, |_, outbox| {
        flows_to_node(outbox, SOURCE).contains(&abandon())
    });
    assert_eq!(
        (abandons, runtime.dest_unreachable_resolutions()),
        (vec![32], 1),
        "(the ticks of an abandon, the dead destinations)"
    );
}

/// ★ F8-10: a loose hand-over that keeps its thing at its source (the destination refused its batch).
fn keeps_at_source() -> SagaState {
    SagaState::BatchHandoff {
        phase: BatchHandoffPhase::KeepAtSource,
        new_fence: Fence(2),
    }
}

/// ★ F8-10: the keep of the test's loose hand-over, as the orchestrator sends it to the source.
pub(super) fn keep() -> InterShardFlow {
    InterShardFlow::CrossingAborted(vd_wire::intershard::CrossingAborted {
        subject: subject(),
        transfer: XFER,
    })
}

/// ★ F8-10: the discard of the test's loose hand-over, as the orchestrator sends it to the destination.
fn discard() -> InterShardFlow {
    InterShardFlow::TransientDiscard(TransientHandoff {
        transfer: XFER,
        step_id: TRANSIENT_DISCARD_STEP,
        fence: Fence(2),
    })
}

/// ★ G-KEEP-RUNTIME (v) (F8-10; ruling PH79; the step 1 plan's §3.109 item 4 (4), written before its run). A crate's
/// hand-over keeps the crate at its source, and the destination's shard dies. PREDICTED: no abandon at any tick (no
/// dead destination counted), the keep again at each deadline (ticks 8, 16, ..., 400), and the hand-over stays live:
/// the destination refused the batch and holds nothing, so its death changes nothing. On the scaffold it does not build
/// (the phase is new).
///
/// **Example.** System 7 refused a crate that floated out of a hull, and then System 7's computer dies. The ship's
/// shard still holds the crate, and the orchestrator keeps telling it to keep the crate until it answers.
#[test]
fn g_keep_runtime_v_a_dead_destination_never_abandons_a_thing_kept_at_its_source() {
    let mut runtime = runtime_with(keeps_at_source(), rig_liveness());
    let mut dir = rig_directory();
    let keeps = drive(&mut runtime, &mut dir, DEST, None, |_, outbox| {
        flows_to_node(outbox, SOURCE).contains(&keep())
    });
    assert_eq!(
        (
            keeps,
            runtime.dest_unreachable_resolutions(),
            runtime.live()
        ),
        ((8..=LAST).step_by(8).collect::<Vec<u64>>(), 0, 1),
        "(the ticks of a keep, the dead destinations, the live hand-overs)"
    );
}

/// ★ G-KEEP-RUNTIME (vi) (F8-10; §3.109 item 4 (4), written before its run). A crate's hand-over keeps the crate at its
/// source, and the source's shard dies. PREDICTED: the discard to the destination at tick 152, the first deadline past
/// the reassign horizon (as the loss before the adopt), one counted loss, and no live hand-over; the keep goes at each
/// deadline before it. On the scaffold it does not build (the phase is new).
///
/// ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): the notices alone say only that nobody hears the
/// source, and a source behind a broken cable holds the crate, so nothing is discarded and nothing is counted as lost. The
/// loss comes where the source can hold no crate any more. Here another shard holds the ship's realm from tick 0 on, so no
/// latch and no horizon is needed: the discard comes at the first deadline past the budget of 24 ticks, tick 32.
///
/// **Example.** The ship's shard dies while System 7 refuses its crate. The crate was in the ship's shard alone, so it
/// is lost with the shard (P7). The orchestrator counts the loss when the cluster gives the ship's realm to another shard.
#[test]
fn g_keep_runtime_vi_a_source_that_can_hold_no_copy_ends_the_keep_with_the_counted_loss() {
    let ends = [None, Some(THIRD)].map(|holder| {
        let mut runtime = runtime_with(keeps_at_source(), rig_liveness());
        let mut dir = rig_directory();
        if let Some(node) = holder {
            let realm = DirectoryKey::Realm(FROM_REALM);
            let _ = dir.grant(realm, AuthorityRef::Shard(node), Fence(1), UniverseTick(0));
        }
        let discards = drive(&mut runtime, &mut dir, SOURCE, None, |_, outbox| {
            flows_to_node(outbox, DEST).contains(&discard())
        });
        (discards, runtime.batch_lost_source_crash(), runtime.live())
    });
    assert_eq!(
        ends,
        [(vec![], 0, 1), (vec![32], 1, 0)],
        "(the ticks of a discard, the counted losses, the live hand-overs): with the notices alone, and with the realm at \
         another shard"
    );
}

/// ★ F8-11's rig of G-REHOME-FENCED-DEAD: a player's re-home by a run of "no copy" answers committed at fence 3 toward
/// System 7 (SOURCE, the owner of the flushed pose's realm), and it waits in `ReHomeDemoting` from tick 0 for the
/// galaxy's (DEST's, the first destination's) answer to the order to demote; the player's session stands, its head
/// names System 7 at fence 3, and System 7 holds the realm of the flushed pose.
fn waits_for_the_first_destination() -> (SagaRuntimeRes, DirectoryCore) {
    let mut runtime = runtime_with(
        SagaState::ReHomeDemoting {
            new_fence: Fence(3),
            target: SOURCE,
        },
        rig_liveness(),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let mut dir = rig_directory();
    session_head(&mut dir); // the player's session stands (its client is connected)
    let _ = dir.grant(
        subject(),
        AuthorityRef::Shard(SOURCE),
        Fence(3),
        UniverseTick(0),
    );
    let _ = dir.grant(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(SOURCE),
        Fence(1),
        UniverseTick(0),
    );
    (runtime, dir)
}

/// ★ G-REHOME-FENCED-DEAD (F8-11 part A; ruling PH80; the step 1 plan's §3.110 item 4 (2)). The rig of
/// [`waits_for_the_first_destination`]: no answer comes, and the galaxy's shard dies at tick 0. PREDICTED before the
/// run: the order again at each deadline before D-3's reassign horizon of that death (ticks 8 to 144, 18 orders); the
/// adopt at System 7 (the re-home at fence 3) at tick 152, the first deadline past the horizon, and nothing before; one
/// dead destination. On the scaffold the gate does not build (the state is new).
///
/// **Example.** A player's re-home to System 7 waits for the galaxy to demote its copy, and the galaxy's computer dies.
/// About 7.6 s after the death, when the dead shard has paused its realm by D-3's own bound, System 7 lands the player
/// from its bytes.
#[test]
fn g_rehome_fenced_dead_a_dead_first_destination_ends_the_wait_past_the_horizon() {
    let order = InterShardFlow::Demote(DemoteCmd {
        transfer: XFER,
        subject: subject(),
        new_owner_fence: Fence(3),
        step_id: DEMOTE_STEP,
    });
    let rehome = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(3),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    // One run reads the orders, one the adopts: the scan is deterministic, so both runs are the same run.
    let (mut runtime, mut dir) = waits_for_the_first_destination();
    let orders = drive(&mut runtime, &mut dir, DEST, None, |_, outbox| {
        flows_to_node(outbox, DEST).contains(&order)
    });
    let (mut again, mut dir_again) = waits_for_the_first_destination();
    let rehomes = drive(&mut again, &mut dir_again, DEST, None, |_, outbox| {
        flows_to_node(outbox, SOURCE).contains(&rehome)
    });
    let before: Vec<u64> = orders
        .iter()
        .copied()
        .filter(|t| *t < PAST_THE_HORIZON)
        .collect();
    assert_eq!(
        (
            before,
            rehomes.first().copied(),
            runtime.dest_unreachable_resolutions()
        ),
        (
            (1..=18).map(|k| 8 * k).collect::<Vec<u64>>(),
            Some(PAST_THE_HORIZON),
            1
        ),
        "(the orders before the horizon, the first adopt, the dead destinations)"
    );
}
