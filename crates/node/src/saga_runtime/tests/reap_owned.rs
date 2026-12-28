//! ★ F8-2, N6's CURE (ruling PH61; the step 1 plan's §3.91): A REAPER LEAVES A KEY THAT A LIVE HAND-OVER OWNS, AND THE
//! LAUNCHER'S WORD IS A DEATH THAT THE HAND-OVER READS. Each prediction was written before its run (§3.91 item 4).
//! G-REAP-OWNED, G-RETIRED-DEATH and G-REAP-COST use only the API of `2d38240f`, so they ran on the build before the cure
//! and after it; G-INDEX and G-RETIRED-HORIZON read the cure's own API, so they run after it only.

use super::no_copy::{Firsts, Thing, drive, head_of, hull, player, waiting};
use super::*;
use crate::rlm_runtime::{RlmReconcilerRes, reconcile_realm_lifecycle};
use bevy_ecs::prelude::World;
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
use vd_sim::io::RealmSpawner;
use vd_sim::io::mem::MemSpawner;
use vd_sim::rlm::RlmTuning;

/// The coord of System `seed` (a launcher mints a node for a coord).
fn system(seed: u64) -> RealmCoord {
    RealmCoord::from_path(RealmPath::from_levels(vec![RealmLevel::new(
        RealmKindTag::System,
        seed,
    )]))
    .expect("one-level path has a leaf")
}

/// The hand-over of a hull after its commit at fence 5: it waits in `Promoting` for its promote.
fn promoting_at_5() -> SagaState {
    SagaState::Promoting {
        new_fence: Fence(5),
        promote_acked: false,
        dest_delivered: true,
        rehome_target: None,
    }
}

/// ★ G-REAP-OWNED (F8-2; §3.91 item 4), THE LAUNCHER'S REAPER THROUGH THE RECONCILER'S OWN SYSTEM. A launcher mints a
/// node; the directory names that node as the holder of two hulls' keys (the first at fence 5, the second at fence 3)
/// and of System 7's realm; a live hand-over in `Promoting` names the first hull's key (its crossing into that node's
/// realm committed). The node dies with no wire evidence (the launcher's `crash`), and one sweep of the reconciler runs.
/// PREDICTED before the run: on `2d38240f` all three keys revoked and 3 reaped (FAILS); after the cure the owned key
/// stays at its holder and fence 5, the other two keys are revoked, and 2 reaped.
///
/// **Example.** A pilot flies a ship into System 7 as System 7's computer dies. The launcher takes System 7's realm and
/// a parked ship's key from the dead computer, but it leaves the flying ship's key to its hand-over, which brings the
/// ship back.
#[test]
fn g_reap_owned_the_launchers_reaper_leaves_a_key_that_a_live_hand_over_owns() {
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1_000), 8);
    let node = launcher
        .spawn_realm(&system(7), UniverseTick(1))
        .expect("minted");
    let mut world = World::new();
    world.insert_resource(ClockSample {
        universe_tick: UniverseTick(100),
        ..ClockSample::default()
    });
    world.insert_resource(DirectoryRes(DirectoryCore::new(DirectoryTuning::default())));
    world.insert_resource(SagaRuntimeRes::with_tuning(SagaTuning::default()));
    world.insert_resource(crate::orchestrator::DynamicClockPeers::default());
    world.insert_resource(crate::peer_book::PeerBook::default());
    world.insert_resource(OutboundBox::default());
    world.insert_resource(RlmReconcilerRes::new(
        RlmTuning::cloud(20),
        Box::new(launcher.clone()),
    ));
    let owned = hull_key();
    let parked = DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, 2, 0));
    let realm = DirectoryKey::Realm(FROM_REALM);
    {
        let dir = &mut world.resource_mut::<DirectoryRes>().0;
        for (key, fence) in [(owned, 5), (parked, 3), (realm, 1)] {
            let _ = dir.grant(
                key,
                AuthorityRef::Shard(node),
                Fence(fence),
                UniverseTick(1),
            );
        }
    }
    {
        let mut runtime = world.resource_mut::<SagaRuntimeRes>();
        inject_saga_ctx(
            &mut runtime,
            SagaCtx {
                subject: owned,
                session: SessionId::NONE,
                exterior: true,
                dest: node,
                ..ctx(DurabilityClass::Durable, Fence(4))
            },
            promoting_at_5(),
            UniverseTick(90),
        );
    }
    launcher.crash(node);
    let mut schedule = vd_sim::schedule::tick_schedule();
    schedule.add_systems(reconcile_realm_lifecycle);
    schedule.run(&mut world);
    let dir = &world.resource::<DirectoryRes>().0;
    let head = |key| dir.head(key).map(|r| (r.authority, r.fence));
    assert_eq!(
        (
            head(owned),
            head(parked),
            head(realm),
            world.resource::<RlmReconcilerRes>().retired_heads_reaped
        ),
        (Some((AuthorityRef::Shard(node), Fence(5))), None, None, 2),
        "(the owned key, the parked hull's key, the realm's head, the keys reaped)"
    );
}

/// The launcher of a G-RETIRED-DEATH run: it minted the rig's source and destination (ids 2 and 3), and the nodes of
/// `dead` died with no wire evidence. Its reconciler stays inert (the default tuning): only its word is read.
fn launcher_with(dead: &[NodeId]) -> RlmReconcilerRes {
    let launcher = MemSpawner::new(MemHub::new(), SOURCE, 8);
    for seed in [7, 8] {
        let _ = launcher
            .spawn_realm(&system(seed), UniverseTick(1))
            .expect("minted");
    }
    for node in dead {
        launcher.crash(*node);
    }
    RlmReconcilerRes::new(RlmTuning::default(), Box::new(launcher))
}

/// One G-RETIRED-DEATH run: `thing`'s hand-over waits in `Promoting` at fence 2 (F7-1's rig), the source's grant of
/// System 7's realm (the lower realm of the crossing) comes at the first step, the launcher states the nodes of `dead`
/// retired, and no peer answers. Returns the run's firsts and the thing's head after it.
fn retired_run(thing: &Thing, dead: &[NodeId]) -> (Firsts, Option<(AuthorityRef, Fence)>) {
    let (mut rig, t0) = waiting(thing);
    rig.orch.world_mut().insert_resource(launcher_with(dead));
    let firsts = drive(&mut rig, t0, thing, 1, |_| None);
    (firsts, head_of(&mut rig, thing.key))
}

/// ★ G-RETIRED-DEATH (F8-2; §3.91 item 4), THE LAUNCHER'S WORD IS A DEATH THAT THE HAND-OVER READS, through the
/// orchestrator's own tick. A hand-over in `Promoting` at fence 2 waits with no re-home; its thing's head names the
/// destination; the source holds System 7's realm; the launcher states the destination retired, so no notice comes and
/// no latch; the rig's reassign horizon is 0 (its renewals are off). For a player and for a hull. PREDICTED before the
/// run: on `2d38240f` the promote at t0 + 8 and no re-home in 400 steps (FAILS). After the cure: the deadline at t0 + 8
/// latches the destination; the abort budget (24 ticks) from that anchor passes at t0 + 32, and the re-home to the
/// source at fence 3 and the order to the destination to demote come at t0 + 32; the head names the source at fence 3.
/// With the source retired too (the owner of the lower realm): no re-home in 400 steps, before and after the cure (a
/// retired node is never the target).
///
/// **Example.** The orchestrator starts again after the cloud's pod went down, and the computer that took a player into
/// the galaxy died with that pod. No message can reach that computer, so no death is ever seen on the wire. The
/// launcher's word that the computer is gone ends the wait: about 1.6 s later System 7 lands the player again from its
/// bytes.
///
/// ★ AMENDED by F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (d)): the process ENDED here, so the deadline at
/// t0 + 8 reads the word itself and latches nothing; the budget starts at that deadline as before, and each tick above is
/// the same.
///
/// ★ CORRECTED by F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (d)): the orchestrator forgets a computer whose
/// end it heard, so neither the promote nor the order to demote leaves toward it any more (before: at t0 + 8 and t0 +
/// 32). The re-home and the head are the same.
#[test]
fn g_retired_death_a_hand_over_reads_the_launchers_word() {
    for thing in [player(), hull()] {
        assert_eq!(
            retired_run(&thing, &[DEST]),
            (
                Firsts {
                    promote: None,
                    rehome: Some(32),
                    demote: None,
                },
                Some((AuthorityRef::Shard(SOURCE), Fence(3)))
            ),
            "{:?}: the destination retired (the firsts; the head)",
            thing.key
        );
        assert_eq!(
            retired_run(&thing, &[SOURCE, DEST]),
            (
                Firsts {
                    promote: None,
                    rehome: None,
                    demote: None,
                },
                Some((AuthorityRef::Shard(DEST), Fence(2)))
            ),
            "{:?}: the source retired too (the firsts; the head)",
            thing.key
        );
    }
}

/// The wall time of `run`, ms.
// A hand-run measurement of WALL time, which is the thing it measures; the orchestrator's own clock is what this lint
// protects, and no orchestrator logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e3
}

/// ★ G-REAP-COST (F8-2; §3.91 item 4; a reading in a release build on this Mac, not a gate, its prediction written
/// before its run): one sweep of D-3's reaper with `n` live hand-overs after their commit and `n` dead-owner `Entity`
/// keys past the reassign deadline that no hand-over owns (each check reads every hand-over and finds none), for n =
/// 1 000 and 10 000. PREDICTED: at 10 000, 50 to 500 ms on `2d38240f` (the walk); under 10 ms after the cure (the
/// index). `cargo test --release -p vd-node --lib g_reap_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_reap_cost_one_sweep_of_d3s_reaper_with_many_live_hand_overs() {
    for n in [1_000_u32, 10_000] {
        let dead = NodeId(9);
        let mut dir = DirectoryCore::new(DirectoryTuning {
            lease_ttl_ticks: 10,
            reaper_interval_ticks: 8,
            ..DirectoryTuning::default()
        });
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        for i in 1..=n {
            let _ = dir.grant(
                DirectoryKey::Entity(EntityId::pack(EntityKind::Player, 1, u64::from(i), 0)),
                AuthorityRef::Shard(dead),
                Fence(3),
                UniverseTick(0),
            );
            inject_saga_ctx(
                &mut runtime,
                SagaCtx {
                    transfer: TransferId(u128::from(i)),
                    subject: DirectoryKey::Entity(EntityId::pack(
                        EntityKind::Player,
                        2,
                        u64::from(i),
                        0,
                    )),
                    ..ctx(DurabilityClass::Durable, Fence(1))
                },
                SagaState::Promoting {
                    new_fence: Fence(3),
                    promote_acked: false,
                    dest_delivered: false,
                    rehome_target: None,
                },
                UniverseTick(0),
            );
        }
        runtime.liveness.record_unreachable(dead, UniverseTick(50));
        let took = wall_ms(|| {
            reap_lapsed_leases(
                &mut runtime,
                &mut dir,
                UniverseTick(1_000),
                &|_n| false,
                &mut OutboundBox::default(),
            );
        });
        assert_eq!(
            runtime.pending_rehome.len(),
            n as usize,
            "each dead-owner key that no hand-over owns is armed for a re-home"
        );
        println!("G-REAP-COST, {n} live hand-overs and {n} keys: {took:.2} ms a sweep");
    }
}

/// ★ G-INDEX (F8-2; §3.91 item 4), THE INDEX OF THE LIVE HAND-OVERS BY THEIR THING follows each add, each replace with
/// another thing, each removal, two hand-overs of one thing, and the orchestrator's start, restart and end of a hand-over.
/// The key is owned while any live hand-over names it, and not after the last one ends; the index holds exactly one entry
/// for each live hand-over after each change. PREDICTED before the run: each reading as asserted.
///
/// **Example.** A player crosses from System 7 into System 8, and the orchestrator restarts during the crossing. The index
/// names the player's key before the restart, after it, and until the hand-over ends.
#[test]
fn g_index_the_index_follows_each_start_and_end_of_a_hand_over() {
    let (player, hull) = (subject(), hull_key());
    let read = |runtime: &SagaRuntimeRes| {
        (
            runtime.owns(player),
            runtime.owns(hull),
            runtime.live(),
            runtime.hand_overs_are_indexed(),
        )
    };
    let (one, two) = (TransferId(1), TransferId(2));
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    assert_eq!(read(&runtime), (false, false, 0, true), "no hand-over");
    for (transfer, thing, after, said) in [
        (
            one,
            player,
            (true, false, 1, true),
            "one hand-over of the player",
        ),
        (
            two,
            player,
            (true, false, 2, true),
            "two hand-overs of the player",
        ),
        (
            one,
            hull,
            (true, true, 2, true),
            "the first id now names the hull",
        ),
    ] {
        inject_saga_ctx(
            &mut runtime,
            SagaCtx {
                transfer,
                subject: thing,
                ..ctx(DurabilityClass::Durable, Fence(1))
            },
            SagaState::Preparing,
            UniverseTick(0),
        );
        assert_eq!(read(&runtime), after, "{said}");
    }
    assert!(
        runtime.sagas.remove(&two).is_some(),
        "the second hand-over ends"
    );
    assert_eq!(
        read(&runtime),
        (false, true, 1, true),
        "the player's last hand-over ended"
    );
    assert!(
        runtime.sagas.remove(&one).is_some(),
        "the hull's hand-over ends"
    );
    assert_eq!(
        read(&runtime),
        (false, false, 0, true),
        "the hull's hand-over ended"
    );
    assert!(
        runtime.sagas.remove(&one).is_none(),
        "an id with no hand-over removes nothing"
    );

    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    let owned = |rig: &mut Rig| {
        let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
        (runtime.owns(player), runtime.hand_overs_are_indexed())
    };
    rig.grant_key(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
    );
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    assert_eq!(
        owned(&mut rig),
        (true, true),
        "the start adds the hand-over"
    );
    for ack in [
        TransferControlAck::Prepared {
            transfer: XFER,
            result: PrepareResult::Ready,
        },
        TransferControlAck::CutConfirmed {
            transfer: XFER,
            marker_seq: 42,
        },
        TransferControlAck::SourceFrozen {
            transfer: XFER,
            drained_seq: 42,
        },
    ] {
        rig.ack(ack);
    }
    rig.flush();
    rig.ack(TransferControlAck::Committed { transfer: XFER });
    // The restart after the commit (a hand-over rebuilt before its commit aborts at its first deadline, by the
    // restart's own rule): the rebuilt hand-over re-drives its demote.
    rig.rebuild();
    assert_eq!(
        owned(&mut rig),
        (true, true),
        "the restart builds the index again"
    );
    rig.ack(TransferControlAck::DemoteAck { transfer: XFER });
    rig.ack(TransferControlAck::DeliveredToObservers { transfer: XFER });
    rig.promote_ack(XFER);
    rig.ack(TransferControlAck::Released { transfer: XFER });
    assert_eq!(
        (owned(&mut rig), rig.live()),
        ((false, true), 0),
        "the end removes the hand-over and its entry"
    );
}

/// ★ G-RETIRED-HORIZON (F8-2; §3.91 item 4), THE LAUNCHER'S WORD WAITS FOR THE REASSIGN HORIZON, through the deadline scan
/// with the launcher's reader. F8-1's rig: the shipped cloud set at 20 ticks a second with the reaper off (a horizon of
/// 140 ticks); a player's hand-over in `Promoting` at fence 1 stored at tick 0, so its deadlines fall each 8 ticks; its
/// head at the destination; System 7's realm (the realm of the flushed place) at the source; the destination retired by
/// the launcher's word, and no notice of a failed send. PREDICTED before the run: the deadline at tick 8 latches the
/// destination with its anchor at tick 8; the promote at each deadline from tick 8 to tick 144; the first re-home at tick
/// 152, the first deadline past 8 + 140; the player's head then names the source at fence 2.
///
/// **Example.** The galaxy's computer died with the cloud's pod after a player's crossing into the galaxy committed. The
/// hand-over waits about 7.6 s, as it waits for a death that a run of notices latched, then System 7 lands the player
/// from its bytes.
///
/// ★ AMENDED by F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (d)): this is the reading of a node whose STOP is
/// ordered and whose process still closes. A process that ended waits for no horizon (G-ENDED-PARTY, [`ended`](super::ended)).
#[test]
fn g_retired_horizon_the_launchers_word_waits_for_the_reassign_horizon() {
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    inject_saga(
        &mut runtime,
        SagaState::Promoting {
            new_fence: Fence(1),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        UniverseTick(0),
    );
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let mut dir = DirectoryCore::new(DirectoryTuning {
        reaper_interval_ticks: 0,
        ..DirectoryTuning::cloud(20)
    });
    session_head(&mut dir);
    for (key, node) in [(subject(), DEST), (DirectoryKey::Realm(FROM_REALM), SOURCE)] {
        let _ = dir.grant(key, AuthorityRef::Shard(node), Fence(1), UniverseTick(0));
    }
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: subject(),
        new_fence: Fence(1),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    });
    let rehome = InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: subject(),
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseOnly(flushed_pose()),
        source: SOURCE,
    });
    let (mut promotes, mut rehomes, mut latched_at) = (Vec::new(), Vec::new(), None);
    for t in 1..=400 {
        let mut outbox = OutboundBox::default();
        scan_deadlines_with(
            &mut runtime,
            &mut dir,
            &mut outbox,
            EpochId(1),
            UniverseTick(t),
            &|node| node == DEST,
            &|_node| false,
        );
        promotes.extend(flows_to_node(&outbox, DEST).contains(&promote).then_some(t));
        rehomes.extend(
            flows_to_node(&outbox, SOURCE)
                .contains(&rehome)
                .then_some(t),
        );
        latched_at = latched_at.or(runtime.liveness.latched_since(DEST));
    }
    assert_eq!(
        (
            latched_at,
            promotes,
            rehomes.first().copied(),
            dir.head(subject()).map(|r| (r.authority, r.fence))
        ),
        (
            Some(UniverseTick(8)),
            (8..=144).step_by(8).collect::<Vec<u64>>(),
            Some(152),
            Some((AuthorityRef::Shard(SOURCE), Fence(2)))
        ),
        "(the latch's anchor, the promotes, the first re-home, the player's head)"
    );
}

/// ★ G-LAUNCHER-PASS-COST (F8-2; §3.91 item 8; a reading in a release build on this Mac, not a gate). One pass of the
/// launcher's reaper (`revoke_holder_keys`) over a directory of `n` keys, all at live holders (a key in ten a
/// hull's, a key in ten a realm's, the rest players'), with the index of 1 000 live hand-overs as its reader and no
/// node retired: the pass that the cloud set runs at each tick (`RlmTuning::cloud`'s reconcile interval is one tick).
/// Three passes for each `n`. This reading was rewritten before its first run (the first form read no index); its
/// predictions were written before each run:
/// - THE FORM THAT ASKS BOTH READERS FOR EACH KEY (the first form of the cure, bitwise `&`): 30 to 150 ns a key, so 0.3
///   to 1.5 ms at 10 000 keys and 3 to 15 ms at 100 000 keys.
/// - THE FORM THAT ASKS THE LAUNCHER ONLY FOR A REALM'S OR A HULL'S KEY, AND THE INDEX ONLY FOR SUCH A KEY OF A DEAD
///   HOLDER (`2d38240f`'s pass in the steady state): 3 to 20 ns a key, so 0.03 to 0.2 ms at 10 000 keys and 0.3 to 2 ms
///   at 100 000 keys.
///
/// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (b)): the reaper reads only the keys of the nodes that retired
/// (the directory's index by holder), so with no node retired it reads no key at any `n`.
///
/// `cargo test --release -p vd-node --lib g_launcher_pass_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_launcher_pass_cost_one_pass_of_the_launchers_reaper_over_the_directory() {
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    for i in 1..=1_000_u32 {
        inject_saga_ctx(
            &mut runtime,
            SagaCtx {
                transfer: TransferId(u128::from(i)),
                subject: DirectoryKey::Entity(EntityId::pack(
                    EntityKind::Player,
                    2,
                    u64::from(i),
                    0,
                )),
                ..ctx(DurabilityClass::Durable, Fence(1))
            },
            promoting_at_5(),
            UniverseTick(0),
        );
    }
    for n in [10_000_u32, 100_000] {
        let mut dir = DirectoryCore::new(DirectoryTuning::default());
        for i in 1..=n {
            let key = match i % 10 {
                0 => DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, u64::from(i), 0)),
                5 => DirectoryKey::Realm(RealmId::System(u64::from(i))),
                _ => DirectoryKey::Entity(EntityId::pack(EntityKind::Player, 1, u64::from(i), 0)),
            };
            let _ = dir.grant(
                key,
                AuthorityRef::Shard(NodeId(3)),
                Fence(1),
                UniverseTick(0),
            );
        }
        for pass in 1..=3 {
            let mut revoked = (0, 0);
            let took = wall_ms(|| {
                let (attempts, read) = crate::rlm_runtime::revoke_holder_keys(
                    &mut dir,
                    &std::collections::BTreeSet::new(),
                    &|key| runtime.owns(key),
                );
                revoked = (attempts.len(), read);
            });
            assert_eq!(
                revoked,
                (0, 0),
                "no node is retired, so nothing is read or revoked"
            );
            let per_key_ns = took * 1.0e6 / f64::from(n);
            println!(
                "G-LAUNCHER-PASS-COST, {n} keys, pass {pass}: {took:.3} ms a pass, {per_key_ns:.1} ns a key"
            );
        }
    }
}
