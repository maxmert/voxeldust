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
const NOTICES: [u64; 7] = [7, 15, 31, 63, 127, 227, 327];

/// The last tick that a gate drives.
const LAST: u64 = 400;

/// The first deadline past the reassign horizon of a death whose first notice came at tick 7: 7 + 40 + 100 = 147, and
/// the deadlines fall each 8 ticks.
const PAST_THE_HORIZON: u64 = 152;

/// The rigs' directory (S0's H21): the shipped cloud set at 20 ticks a second, the reaper off.
fn rig_directory() -> DirectoryCore {
    DirectoryCore::new(DirectoryTuning {
        reaper_interval_ticks: 0,
        ..DirectoryTuning::cloud(20)
    })
}

/// The rigs' liveness (S0's H21): three notices within 30 ticks latch a death.
fn rig_liveness() -> LivenessTuning {
    LivenessTuning {
        n_consecutive_unreachable: 3,
        unreachable_window_ticks: 30,
        retry_delay_ticks_hint: 10,
    }
}

/// A runtime with `liveness`, and the hand-over `state` stored at tick 0.
fn runtime_with(state: SagaState, liveness: LivenessTuning) -> SagaRuntimeRes {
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
