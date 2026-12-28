//! The whole D-7 transient/debris batched-crossing machinery: status tiers, re-advance of held items, emit/adopt/release/promote/complete, discard/abandon poisoning, re-drive and re-solicit, and the inbound dispatch arms. Also carries the RLM Step-5a capability-inertness gate (504) and five lease/self-fence tests that observe the self-fence THROUGH transient loss (565, 580, 1206, 1247, 1314). Local helper decode_flows (492) travels.
//!
//! Split out of the single `stub::tests` module in slice S10 (the file had reached 16,139 lines).
//! The assertions are VERBATIM; only their module path changed. Every fixture they use still lives
//! in the parent, which is what `use super::*` reaches.

use super::*;

#[test]
fn shard_profile_swap_is_capability_inert_for_every_profile_kind() {
    // RLM Step 5a ACCEPTANCE GATE. The shard boot swaps `NodeKind::StubShard` →
    // `NodeKind::Shard(profile_for(coord.profile_kind()))`. That swap MUST be CAPABILITY-INERT at P1–P3:
    // no system reads the carried `ShardProfile` caps to decide behavior yet, so a shard carrying ANY
    // profile emits BYTE-IDENTICAL authored frames + grants to the zero-cap StubShard shard, at the same
    // synced tick, with identical inputs. PROVEN here (not asserted) over EVERY `ProfileKind` — incl.
    // `Galaxy` (the one that carries `signal_relay`, which will uncorner P9 Signals). A future
    // `match kind` / capability gate that changes authored output would break this guard.
    use vd_core::taxonomy::ProfileKind;
    let baseline = Rig::with_config_and_kind(config(), NodeKind::StubShard).tick(vec![]);
    assert!(
        !baseline.is_empty(),
        "a synced shard authors + self-grants on an empty tick — a non-vacuous inertness baseline"
    );
    for k in ProfileKind::ALL {
        let profile =
            crate::capability::profile_for(k).expect("every ProfileKind yields a profile");
        let out = Rig::with_config_and_kind(config(), NodeKind::Shard(profile)).tick(vec![]);
        assert_eq!(
            out, baseline,
            "Shard({k:?}) authored output diverged from StubShard — the profile swap is NOT inert"
        );
    }
}

#[test]
fn transient_status_is_held_excludes_arriving_and_departing() {
    // Held + the pre-emit Crossing are authoritatively held (counted); Arriving (dest mid-flight)
    // AND Departing (source released, retained) are the two UNCOUNTED tiers (D-7b).
    assert!(TransientStatus::Held { outbound: None }.is_held());
    assert!(
        TransientStatus::Held {
            outbound: Some(TransferId(1))
        }
        .is_held()
    );
    assert!(
        TransientStatus::Crossing {
            dest: DEST_NODE,
            to_realm: RealmId::System(8),
            dst_realm_fence: Fence(2),
            batch: TransferId(1),
            to_parent: None,
        }
        .is_held()
    );
    assert!(
        !TransientStatus::Arriving {
            batch: TransferId(1),
            adopt: 1,
        }
        .is_held()
    );
    assert!(
        !TransientStatus::Departing {
            batch: TransferId(1)
        }
        .is_held()
    );
}

#[test]
fn realm_lease_lapsed_requires_held_armed_channel_and_stale() {
    // The shared proactive self-fence predicate (HR5 branchless shim). Self-fence iff ALL hold: the
    // realm is HELD, the timer is ARMED (grace != 0), the confirmation CHANNEL exists (recheck != 0),
    // and the last confirmation is STALER than the grace. Each guard alone vetoes; the boundary
    // (`== grace`) is NOT lapsed (a strict `>`), so the holder keeps authority for the whole window.
    use crate::directory::lease_self_fence_due;
    let now = TickId(100);
    assert!(lease_self_fence_due(true, 5, 2, now, TickId(94))); // 6 > 5 ⇒ lapsed
    assert!(!lease_self_fence_due(false, 5, 2, now, TickId(94))); // not held
    assert!(!lease_self_fence_due(true, 0, 2, now, TickId(94))); // timer disarmed (pre-D-3 default)
    assert!(!lease_self_fence_due(true, 5, 0, now, TickId(94))); // no confirmation channel
    assert!(!lease_self_fence_due(true, 5, 2, now, TickId(95))); // 100-95 = 5 == grace ⇒ within, holds
}

#[test]
fn a_partitioned_holder_proactively_self_fences_then_re_arms_on_re_grant() {
    // D-3 Slice 5: the realm is granted (a round-trip confirmation at tick 1), then NO further
    // realm-head reply arrives (a partition from the orchestrator). Once `local_tick - confirmed`
    // exceeds the grace, the holder hard-stops its OWN authority — before the orchestrator's reassign
    // window opens — so a stale owner can never affect clients. A later re-grant re-arms the deadline,
    // so a re-granted realm never inherits the stale one.
    // ★ CORRECTED by F8-3 (ruling PH62; the step 1 plan's §3.92 item 4): the lapse PAUSES the realm and
    // KEEPS its held transients (before F8-3 it dropped them: N8, a crate lost to an outage of the
    // orchestrator); the re-grant resumes the realm with them.
    let mut rig = Rig::with_config(StubConfig {
        realm_recheck_interval: 2, // the round-trip confirmation channel is active
        self_fence_grace_ticks: 5, // rig-local; ttl < grace <= ttl + max is validated orch-side
        ..config()
    });
    rig.grant_realm(); // confirm at local_tick 1 ⇒ RealmConfirmedAt(1), authority Some(Fence(1))
    let debris = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        debris,
        Transient {
            pose: StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(98)),
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );

    // Within the grace (local 6 - confirmed 1 = 5, NOT > 5): the holder KEEPS authority.
    rig.set_local_tick(6);
    let _ = rig.tick(vec![]);
    assert_eq!(rig.world.resource::<RealmAuthority>().0, Some(Fence(1)));
    assert_eq!(
        rig.world.resource::<StubStats>().realm_self_fenced_lapsed,
        0
    );
    assert!(
        rig.world
            .resource::<OwnedTransients>()
            .0
            .contains_key(&debris)
    );

    // Past the grace (local 7 - confirmed 1 = 6 > 5): SELF-FENCE — authority hard-stopped, the realm
    // paused, the transient KEPT (F8-3).
    rig.set_local_tick(7);
    let _ = rig.tick(vec![]);
    assert_eq!(
        rig.world.resource::<RealmAuthority>().0,
        None,
        "authority hard-stopped"
    );
    assert_eq!(
        rig.world.resource::<StubStats>().realm_self_fenced_lapsed,
        1
    );
    assert!(
        rig.world
            .resource::<crate::stub::pause::RealmPause>()
            .is_paused()
    );
    assert_eq!(
        rig.world.resource::<StubStats>().transients_dropped,
        0,
        "the paused realm keeps its held transient"
    );
    assert!(
        rig.world
            .resource::<OwnedTransients>()
            .0
            .contains_key(&debris)
    );

    // A re-grant at local 7 re-confirms (RealmConfirmedAt ⇒ 7); at local 11 (11-7 = 4 <= 5) the
    // holder is STILL authoritative — proof the re-granted realm did NOT inherit the stale deadline
    // (had `confirmed` stayed 1, 11-1 = 10 > 5 would have re-fenced it immediately).
    rig.grant_realm();
    rig.set_local_tick(11);
    let _ = rig.tick(vec![]);
    assert_eq!(
        rig.world.resource::<RealmAuthority>().0,
        Some(Fence(1)),
        "re-grant re-armed the timer"
    );
    assert_eq!(
        (
            rig.world
                .resource::<crate::stub::pause::RealmPause>()
                .is_paused(),
            rig.world.resource::<StubStats>().realm_resumed,
        ),
        (false, 1),
        "the re-grant resumed the paused realm"
    );
    assert_eq!(
        rig.world.resource::<StubStats>().realm_self_fenced_lapsed,
        1,
        "no second self-fence"
    );
}

#[test]
fn readvance_advances_held_transients_and_skips_the_uncounted_tiers() {
    // D-7b: an AUTHORITATIVELY-held debris re-advances by its closed-form ballistic motion each
    // tick (vel·dt); the uncounted Arriving/Departing tiers are SKIPPED (not rendered, caught up
    // at promote). The Rig clock is universe_tick=100; a pose stamped at tick 98 advances dt =
    // (100-98)·tick_dt_s(0.05) = 0.1s.
    let mut rig = Rig::new();
    rig.grant_realm();
    let held = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let arriving = EntityId::pack(EntityKind::Debris, 1, 7, 2);
    let departing = EntityId::pack(EntityKind::Debris, 1, 7, 3);
    let moving = StampedPose {
        vel: DVec3::new(10.0, 0.0, 0.0),
        ..StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(98))
    };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        owned.0.insert(
            held,
            Transient {
                pose: moving,
                anchor_fence: Fence(1),
                status: TransientStatus::Held { outbound: None },
                prev_at: UniverseTick(0),
                prev_offset: LatticePos::ORIGIN,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
        owned.0.insert(
            arriving,
            Transient {
                pose: moving,
                anchor_fence: Fence(1),
                status: TransientStatus::Arriving {
                    batch: TransferId(1),
                    adopt: 1,
                },
                prev_at: UniverseTick(0),
                prev_offset: LatticePos::ORIGIN,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
        owned.0.insert(
            departing,
            Transient {
                pose: moving,
                anchor_fence: Fence(1),
                status: TransientStatus::Departing {
                    batch: TransferId(1),
                },
                prev_at: UniverseTick(0),
                prev_offset: LatticePos::ORIGIN,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
    }
    let _ = rig.tick(vec![]);
    let owned = rig.world.resource::<OwnedTransients>();
    assert_eq!(
        fm(owned.0[&held].pose.pos),
        DVec3::new(1.0, 0.0, 0.0),
        "the held debris advanced by vel·dt (10 · 0.1)"
    );
    assert_eq!(
        owned.0[&held].pose.universe_tick,
        UniverseTick(100),
        "re-stamped to now"
    );
    assert_eq!(
        fm(owned.0[&arriving].pose.pos),
        DVec3::ZERO,
        "the uncounted Arriving tier is NOT advanced"
    );
    assert_eq!(
        fm(owned.0[&departing].pose.pos),
        DVec3::ZERO,
        "the uncounted Departing tier is NOT advanced"
    );
}

/// ★ ONE STEP LENGTH (S1.4, the plan §3.22 part 4): a held piece of debris re-advances over the elapsed ticks
/// times the tick's length times the realm's time factor — the factor dilates the step, never the clock.
///
/// **Example.** Debris at 10 m/s, stamped two ticks back, in a shard whose time runs twice as fast: it moves
/// 2 × 0.05 s × 2 × 10 m/s = 2 m.
#[test]
fn readvance_dilates_a_held_transients_step_by_the_realms_time_factor() {
    let mut rig = Rig::with_config(StubConfig {
        time_multiplier: 2.0,
        ..config()
    });
    rig.grant_realm();
    let held = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        held,
        Transient {
            pose: StampedPose {
                vel: DVec3::new(10.0, 0.0, 0.0),
                ..StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(98))
            },
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let _ = rig.tick(vec![]);
    assert_eq!(
        fm(rig.world.resource::<OwnedTransients>().0[&held].pose.pos),
        DVec3::new(2.0, 0.0, 0.0),
        "the held debris advanced by vel · elapsed · dt · factor (10 · 2 · 0.05 · 2)"
    );
}

#[test]
fn emit_transient_batch_ships_one_envelope_and_marks_outbound() {
    let mut rig = Rig::new();
    rig.grant_realm(); // authority.0 = Some(Fence(1))
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let batch = TransferId(0xB3);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Crossing {
                dest: DEST_NODE,
                to_realm: RealmId::System(8),
                dst_realm_fence: Fence(2),
                batch,
                to_parent: None,
            },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let sent = rig.tick(vec![]);
    // Exactly ONE TransientBatch envelope to the dest (G-TIER: one per batch), at the dst fence.
    let to_dest: Vec<_> = sent
        .iter()
        .filter(|(to, _, _)| *to == DEST_NODE)
        .map(|(_, _, bytes)| postcard::from_bytes::<InterShardFlow>(bytes).expect("decode"))
        .collect();
    assert_eq!(
        to_dest,
        vec![InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: batch,
            universe_epoch: vd_core::EpochId(1),
            schema_version: TRANSFER_SCHEMA_VERSION,
            fence: Fence(2),
            step_id: TRANSIENT_BATCH_STEP,
            class: DurabilityClass::Transient,
            payload: TransitionPayload::TransientBatch {
                from_realm: config().realm,
                to_realm: RealmId::System(8),
                src_realm_fence: Fence(1),
                dst_realm_fence: Fence(2),
                source_tick: vd_core::TickId(1),
                items: vec![TransientItem {
                    entity,
                    // D-7b: `readvance_transients` ran BEFORE emit (Crossing is_held), re-stamping
                    // the pose to the source's current universe-tick (100); a rest pose's position
                    // is unchanged (vel ZERO), only the stamp moves.
                    //
                    // The pose then ships VERBATIM in THIS shard's own frame ({7}), because this rig
                    // plants no region forest and so `System(8)` is not one of its direct children —
                    // this shard has not been told where that realm is and has nothing to subtract.
                    // It used to ship stamped `{8}`: the frame flipped, the number did not move, and
                    // the receiver then read a source-frame position as if it were its own.
                    pose: StampedPose {
                        universe_tick: UniverseTick(100),
                        ..transient_pose()
                    },
                    state: vec![],
                }],
            },
        })],
    );
    // The emitted item is now Held{outbound} (still authoritative — adopt-before-drop).
    assert_eq!(
        rig.world.resource::<OwnedTransients>().0[&entity].status,
        TransientStatus::Held {
            outbound: Some(batch)
        }
    );
    assert_eq!(rig.world.resource::<StubStats>().transients_emitted, 1);
}

#[test]
fn a_transient_whose_flush_refuses_stays_held_and_its_batch_ships_with_no_item() {
    // Stage B1 reaches the TRANSIENT lane too: a crossing item whose re-read pose is still held
    // by this shard's own band (the departure is no longer true) is NOT shipped — it returns to
    // plain `Held`, this shard keeps authority, and the scan re-decides. Shipping anyway would
    // hand a peer a position nobody vouches for; dropping while marked sent would strand it.
    //
    // ★ CORRECTED by D-PHYS-1 (jjj)'s end, rule E-1 (ruling PH46; the step 1 plan's §3.58; this test was
    // `a_transient_whose_flush_refuses_returns_to_held_and_ships_nothing`): the item still stays here, but
    // its BATCH now ships, with no item, and the item takes the batch's id as its stay. Before E-1 nothing
    // shipped, so the saga that waited for the batch waited without end, and the item's next request
    // minted that waiting saga's id again (RUN: the step 1 plan's §3.58, a lost crate at R2's fourth leg).
    let mut rig = Rig::new();
    rig.grant_realm();
    // A roster whose OWN region still HOLDS the transient's pose (5 m inside a 1000 m shell).
    plant_aoi(&mut rig, vec![root_region(), own_region()]);
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Crossing {
                dest: DEST_NODE,
                to_realm: RealmId::System(8),
                dst_realm_fence: Fence(2),
                batch: TransferId(0xB3),
                to_parent: None,
            },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let sent = rig.tick(vec![]);
    assert_eq!(
        flows_to(&sent, DEST_NODE),
        vec![empty_batch(TransferId(0xB3), RealmId::System(8), Fence(2))],
        "the refused item does not ship; its batch ships with no item (E-1)"
    );
    let item = rig.world.resource::<OwnedTransients>().0[&entity];
    assert_eq!(
        (item.status, item.stay),
        (TransientStatus::Held { outbound: None }, TransferId(0xB3)),
        "the item is back to plain Held — this shard is still its authority — and the batch's id is its stay"
    );
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            stats.flush_stale_exit,
            stats.transients_emitted,
            stats.transient_batches_with_no_thing
        ),
        (1, 1, 1),
        "one stale exit, and one envelope shipped, which carries no item"
    );
}

#[test]
fn emit_transient_batch_ships_nothing_without_a_realm_lease() {
    let mut rig = Rig::new(); // NO grant_realm → authority.0 = None
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let crossing = TransientStatus::Crossing {
        dest: DEST_NODE,
        to_realm: RealmId::System(8),
        dst_realm_fence: Fence(2),
        batch: TransferId(0xB3),
        to_parent: None,
    };
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: crossing,
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let sent = rig.tick(vec![]);
    assert!(
        sent.iter().all(|(to, _, _)| *to != DEST_NODE),
        "a shard without its realm lease ships no transient batch"
    );
    // The Crossing item is UNCHANGED (it retries when the lease arrives).
    assert_eq!(
        rig.world.resource::<OwnedTransients>().0[&entity].status,
        crossing
    );
    assert_eq!(rig.world.resource::<StubStats>().transients_emitted, 0);
}

#[test]
fn adopt_transient_batch_adopts_arriving_acks_and_dedups() {
    let batch = TransferId(0xB1);
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 0);
    let cfg = config();
    let regions = RealmRegions::default();
    let placements = PlacementLedger::default();
    let mut owned = OwnedTransients::default();
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let mut outbox = OutboundBox::default();
    let items = vec![TransientItem {
        entity,
        pose: transient_pose(),
        state: vec![],
    }];

    // FIRST delivery: adopt as Arriving (uncounted) anchored to the dst fence + ack CopyAdopted (★ D10: the new
    // arm names the adopt id).
    // The pose is in the dest realm's OWN frame, so the receiver conversion's verbatim arm runs.
    adopt_transient_batch(
        batch,
        cfg.realm,
        Fence(5),
        items.clone(),
        &cfg,
        &regions,
        &placements,
        &mut owned,
        &mut applied,
        &mut stats,
        &mut outbox,
    );
    // ★ D10: the copy keeps the first id of a book with the default life's draw (0), so the id 1.
    assert_eq!(
        owned.0[&entity].status,
        TransientStatus::Arriving { batch, adopt: 1 }
    );
    assert_eq!(owned.0[&entity].anchor_fence, Fence(5));
    assert_eq!(stats.transients_adopted, 1);
    assert_eq!(stats.transient_arrivals_unplaceable, 0);
    assert_eq!(stats.transients_adopt_redelivered, 0);
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                transfer_id: batch,
                step_id: TRANSIENT_BATCH_STEP,
                adopt: 1,
            })
        )]
    );

    // REDELIVERY: no re-adopt, re-ack only (at-least-once — the ack may have been lost).
    adopt_transient_batch(
        batch,
        cfg.realm,
        Fence(5),
        items,
        &cfg,
        &regions,
        &placements,
        &mut owned,
        &mut applied,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(stats.transients_adopted, 1, "not re-adopted");
    assert_eq!(stats.transients_adopt_redelivered, 1);
    assert_eq!(decode_flows(&mut outbox).len(), 1, "re-acked exactly once");
}

#[test]
fn adopt_transient_batch_refuses_a_batch_whose_only_item_it_cannot_place() {
    // THE RECEIVER-SIDE FRAME GUARD on the transient tier (audit :105/:374/:384 — the adopt used
    // to store the wire pose VERBATIM): an item whose pose this shard cannot measure — here a
    // frame it holds no placement book for — is never inserted.
    // ★ CORRECTED by F8-10 (ruling PH79; the step 1 plan's §3.109 part (a) and gate 7; the older name was
    // `adopt_transient_batch_refuses_an_unplaceable_item_counted_still_acks`): before F8-10 the batch still journaled
    // and acknowledged (a kept batch, rule E-3), so its source released the thing and no shard held it. Now a batch
    // whose every item this shard cannot place, of which it holds nothing, is refused whole: no row, nothing kept, the
    // refusal to the orchestrator (which tells the source to keep the thing), and no unplaceable loss counted.
    let batch = TransferId(0xB4);
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 9);
    let cfg = config();
    let regions = RealmRegions::default();
    let placements = PlacementLedger::default();
    let mut owned = OwnedTransients::default();
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let mut outbox = OutboundBox::default();
    let misframed = StampedPose::at_rest(
        FrameRef::SystemSpace { system_seed: 99 }, // a sibling frame — nobody told us its placement
        DVec3::new(3.0, 0.0, 0.0),
        UniverseTick(5),
    );
    adopt_transient_batch(
        batch,
        cfg.realm,
        Fence(5),
        vec![TransientItem {
            entity,
            pose: misframed,
            state: vec![],
        }],
        &cfg,
        &regions,
        &placements,
        &mut owned,
        &mut applied,
        &mut stats,
        &mut outbox,
    );
    assert!(
        owned.0.is_empty(),
        "the mis-framed item is NOT adopted — nothing stored verbatim"
    );
    assert_eq!(
        (
            stats.transient_batches_refused,
            stats.transient_arrivals_unplaceable,
            stats.transients_adopted,
            stats.transient_batches_kept,
            owned.2.kept_id(batch),
            applied.is_applied(batch, TRANSIENT_BATCH_STEP),
        ),
        (1, 0, 0, 0, None, false),
        "(refused, unplaceable, adopted, kept, the kept id, the row): the batch is refused whole, nothing kept"
    );
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::Rejected {
                transfer_id: batch,
                step_id: TRANSIENT_BATCH_STEP,
                reason: vd_wire::intershard::TransferStepRejectReason::SpatialPrecondition,
            })
        )],
        "the refusal goes to the orchestrator, and no acknowledgement"
    );
}

/// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (a), written before its run): a batch whose items this shard can
/// place only in part keeps today's rule. The placeable item lands as `Arriving`, the other is counted as an
/// unplaceable loss, and the batch is acknowledged: the refusal acts only where no item can be placed. Today no batch
/// carries two things (§3.109 fact (d)); the rule stays for a batch of many things (§3.109 item 7). Example: a batch
/// with two crates, one in System 7's own frame and one in the frame of a sibling that System 7 was never told about.
/// PREDICTED: PASSES after the build.
#[test]
fn adopt_transient_batch_lands_the_placeable_items_of_a_mixed_batch_and_counts_the_rest() {
    let batch = TransferId(0xB5);
    let placeable = EntityId::pack(EntityKind::Debris, 1, 7, 10);
    let misframed = EntityId::pack(EntityKind::Debris, 1, 7, 11);
    let cfg = config();
    let regions = RealmRegions::default();
    let placements = PlacementLedger::default();
    let mut owned = OwnedTransients::default();
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let mut outbox = OutboundBox::default();
    let items = vec![
        TransientItem {
            entity: placeable,
            pose: StampedPose::at_rest(cfg.frame, DVec3::new(1.0, 0.0, 0.0), UniverseTick(5)),
            state: vec![],
        },
        TransientItem {
            entity: misframed,
            pose: StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 99 },
                DVec3::new(3.0, 0.0, 0.0),
                UniverseTick(5),
            ),
            state: vec![],
        },
    ];
    adopt_transient_batch(
        batch,
        cfg.realm,
        Fence(5),
        items,
        &cfg,
        &regions,
        &placements,
        &mut owned,
        &mut applied,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(
        (
            owned.0.get(&placeable).map(|t| t.status),
            owned.0.get(&misframed).is_some(),
            stats.transients_adopted,
            stats.transient_arrivals_unplaceable,
            stats.transient_batches_refused,
            applied.is_applied(batch, TRANSIENT_BATCH_STEP),
        ),
        (
            Some(TransientStatus::Arriving { batch, adopt: 1 }),
            false,
            1,
            1,
            0,
            true
        ),
        "(the placeable copy, a copy of the other, adopted, unplaceable, refused, the row)"
    );
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                transfer_id: batch,
                step_id: TRANSIENT_BATCH_STEP,
                adopt: 1,
            })
        )],
        "the batch is acknowledged with the landed copy's id"
    );
}

#[test]
fn transient_release_promote_complete_lifecycle_and_dedup() {
    // The full D-7b source/dest handler lifecycle on ONE mixed owned set (the handlers walk by
    // status; source-vs-dest is just which statuses are present in production): RELEASE flips
    // `Held{Some}→Departing` (uncounted), PROMOTE flips `Arriving→Held` (re-anchored), COMPLETE
    // retires `Departing` — each journaled/state idempotent (redelivery = counted no-op + re-ack).
    let this = TransferId(0xB2);
    let other = TransferId(0xB9);
    let held_this = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let held_other = EntityId::pack(EntityKind::Debris, 1, 7, 2);
    let held_settled = EntityId::pack(EntityKind::Debris, 1, 7, 3);
    let arriving_this = EntityId::pack(EntityKind::Debris, 1, 7, 4);
    let arriving_other = EntityId::pack(EntityKind::Debris, 1, 7, 5);
    let crossing = EntityId::pack(EntityKind::Debris, 1, 7, 6);
    let departing_other = EntityId::pack(EntityKind::Debris, 1, 7, 7);
    let mk = |status| Transient {
        pose: transient_pose(),
        anchor_fence: Fence(2),
        status,
        prev_at: UniverseTick(0),
        prev_offset: LatticePos::ORIGIN,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut owned = OwnedTransients::default();
    owned.0.insert(
        held_this,
        mk(TransientStatus::Held {
            outbound: Some(this),
        }),
    );
    owned.0.insert(
        held_other,
        mk(TransientStatus::Held {
            outbound: Some(other),
        }),
    );
    owned
        .0
        .insert(held_settled, mk(TransientStatus::Held { outbound: None }));
    // ★ D10: an `Arriving` copy keeps its adopt id, and its stay is its batch (the adopt sets both).
    owned.0.insert(
        arriving_this,
        Transient {
            stay: this,
            ..mk(TransientStatus::Arriving {
                batch: this,
                adopt: 1,
            })
        },
    );
    owned.0.insert(
        arriving_other,
        Transient {
            stay: other,
            ..mk(TransientStatus::Arriving {
                batch: other,
                adopt: 2,
            })
        },
    );
    owned.0.insert(
        crossing,
        mk(TransientStatus::Crossing {
            dest: DEST_NODE,
            to_realm: RealmId::System(8),
            dst_realm_fence: Fence(9),
            batch: other,
            to_parent: None,
        }),
    );
    owned.0.insert(
        departing_other,
        mk(TransientStatus::Departing { batch: other }),
    );
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let cfg = config();
    let mut outbox = OutboundBox::default();

    // RELEASE (SOURCE): `Held{Some(this)}` → uncounted `Departing`; `Held{Some(other)}` and every
    // other status untouched; ack `DropApplied`(RELEASE_STEP) to the orchestrator.
    let rel = TransientHandoff {
        transfer: this,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(5),
    };
    on_transient_release(rel, &mut owned, &mut applied, &mut stats, &cfg, &mut outbox);
    assert_eq!(
        owned.0[&held_this].status,
        TransientStatus::Departing { batch: this },
        "the source's Held item for THIS batch is released to the uncounted Departing tier"
    );
    assert_eq!(
        owned.0[&held_other].status,
        TransientStatus::Held {
            outbound: Some(other)
        },
        "a Held item for ANOTHER batch is untouched"
    );
    assert_eq!(
        owned.0[&held_settled].status,
        TransientStatus::Held { outbound: None }
    );
    assert_eq!(stats.transients_handed_off, 1);
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::DropApplied {
                transfer_id: this,
                step_id: TRANSIENT_RELEASE_STEP,
            })
        )]
    );
    // RELEASE REDELIVERY: re-ack, no re-flip.
    on_transient_release(rel, &mut owned, &mut applied, &mut stats, &cfg, &mut outbox);
    assert_eq!(stats.transient_release_noop, 1);
    assert_eq!(stats.transients_handed_off, 1, "not re-released");
    assert_eq!(decode_flows(&mut outbox).len(), 1, "re-acked exactly once");

    // PROMOTE (DEST): `Arriving{this}` → `Held{None}` re-anchored to the commit fence;
    // `Arriving{other}` untouched; ★ D10: the promote names the copy's adopt id, and its proof answers.
    let promote = TransientCopy {
        transfer: this,
        step_id: TRANSIENT_DROP_STEP,
        fence: Fence(5),
        adopt: 1,
    };
    on_transient_promote(
        promote,
        &mut owned,
        &mut applied,
        &mut stats,
        &cfg,
        (&RealmRegions::default(), &PlacementLedger::default()),
        &mut outbox,
    );
    assert_eq!(
        owned.0[&arriving_this].status,
        TransientStatus::Held { outbound: None },
        "THIS batch's Arriving is promoted to authoritative Held"
    );
    assert_eq!(
        owned.0[&arriving_this].anchor_fence,
        Fence(5),
        "the promoted item re-anchors to the batch's commit fence"
    );
    assert_eq!(
        owned.0[&arriving_other].status,
        TransientStatus::Arriving {
            batch: other,
            adopt: 2
        },
        "another batch's Arriving is untouched"
    );
    assert!(
        owned.0.contains_key(&crossing),
        "a pending Crossing is untouched"
    );
    assert_eq!(stats.transients_promoted, 1);
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::PromoteProof {
                transfer_id: this,
                step_id: TRANSIENT_DROP_STEP,
                adopt: 1,
                outcome: CopyOutcome::Promoted,
            })
        )]
    );
    // PROMOTE REDELIVERY: re-ack, no re-flip.
    on_transient_promote(
        promote,
        &mut owned,
        &mut applied,
        &mut stats,
        &cfg,
        (&RealmRegions::default(), &PlacementLedger::default()),
        &mut outbox,
    );
    assert_eq!(stats.transient_drop_noop, 1);
    assert_eq!(stats.transients_promoted, 1, "not re-promoted");
    // ★ ADDED with D10's rules (§3.62 item 2.3): the answer reads the state — the held copy's stay is this batch, so
    // the promote that came again proves "promoted" once more.
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::PromoteProof {
                transfer_id: this,
                step_id: TRANSIENT_DROP_STEP,
                adopt: 1,
                outcome: CopyOutcome::Promoted,
            })
        )],
        "re-acked exactly once, with the held copy's proof"
    );

    // COMPLETE (SOURCE): retire THIS batch's `Departing` copy (held_this); a `Departing` for
    // ANOTHER batch (departing_other) is untouched; D-7d: ALWAYS ack DropApplied(COMPLETE_STEP) —
    // the `SourceRetired` signal that drives the saga's BatchHandoff tail to Done.
    let rc = TransientHandoff {
        transfer: this,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(5),
    };
    on_release_complete(rc, &mut owned, &mut stats, &cfg, &mut outbox);
    assert!(
        !owned.0.contains_key(&held_this),
        "the retained Departing copy for THIS batch is retired"
    );
    assert_eq!(
        owned.0[&departing_other].status,
        TransientStatus::Departing { batch: other },
        "a Departing copy for ANOTHER batch is untouched"
    );
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(
            ORCH,
            InterShardFlow::TransferAck(TransferAck::DropApplied {
                transfer_id: this,
                step_id: TRANSIENT_COMPLETE_STEP,
            })
        )],
        "ReleaseComplete acks the retire-complete so the saga tail reaches Done (SourceRetired)"
    );
    // COMPLETE REDELIVERY: no Departing for THIS batch → counted no-op, but STILL acks
    // (at-least-once — the orchestrator's tombstoned saga absorbs the duplicate).
    on_release_complete(rc, &mut owned, &mut stats, &cfg, &mut outbox);
    assert_eq!(
        stats.transient_release_noop, 2,
        "the redelivered complete is a counted no-op"
    );
    assert_eq!(
        decode_flows(&mut outbox).len(),
        1,
        "the redelivery still acks (at-least-once)"
    );
}

#[test]
fn self_fence_drops_held_transients_as_a_counted_loss() {
    // A realm takeover (the lease now held by someone else) self-fences the shard AND drops its
    // transients (anchored to the now-lost lease) as a counted LOSS — durable dots are retained.
    let mut rig = Rig::new();
    rig.grant_realm();
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let takeover = DirectoryReply::Head {
        key: DirectoryKey::Realm(config().realm),
        record: Some(vd_wire::seams::directory::OwnerRecord {
            authority: AuthorityRef::Shard(NodeId(99)),
            fence: Fence(2),
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    };
    let _ = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(takeover),
    )]);
    assert!(
        rig.world.resource::<OwnedTransients>().0.is_empty(),
        "transients dropped on self-fence"
    );
    assert_eq!(rig.world.resource::<StubStats>().transients_dropped, 1);
    assert!(
        rig.world.resource::<RealmAuthority>().0.is_none(),
        "the shard self-fenced its realm"
    );
}

#[test]
fn self_fence_drops_held_transients_on_realm_revoke() {
    // The revoked arm (the realm record is GONE) self-fences. ★ CORRECTED by F8-3 (ruling PH62; the step 1
    // plan's §3.92 item 3 (c)): a realm that held its lease PAUSES and keeps its transients (before F8-3 it
    // dropped them); only a head that names another holder releases the realm and drops them. The test's
    // name stays (a scenario is never deleted); its reading changed.
    let mut rig = Rig::new();
    rig.grant_realm();
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 2);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let revoked = DirectoryReply::Head {
        key: DirectoryKey::Realm(config().realm),
        record: None,
    };
    let _ = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(revoked),
    )]);
    assert!(
        rig.world
            .resource::<OwnedTransients>()
            .0
            .contains_key(&entity),
        "the paused realm keeps its transient"
    );
    assert_eq!(rig.world.resource::<StubStats>().transients_dropped, 0);
    assert!(rig.world.resource::<RealmAuthority>().0.is_none());
    assert!(
        rig.world
            .resource::<crate::stub::pause::RealmPause>()
            .is_paused()
    );
}

/// One status of each tier of the hand-over `batch`, then the settled one (no hand-over).
fn one_of_each_tier(batch: TransferId) -> [TransientStatus; 5] {
    [
        TransientStatus::Crossing {
            dest: DEST_NODE,
            to_realm: RealmId::System(8),
            dst_realm_fence: Fence(2),
            batch,
            to_parent: None,
        },
        TransientStatus::Held {
            outbound: Some(batch),
        },
        TransientStatus::Departing { batch },
        TransientStatus::Arriving { batch, adopt: 1 },
        TransientStatus::Held { outbound: None },
    ]
}

/// ★ CORRECTED by slice 2's part 2g (the step 1 plan's §3.75 item 2): `is_in_handover` gave only a yes or no; the one
/// reading now names the copy's place and its hand-over.
#[test]
fn a_status_names_its_hand_over_and_only_a_settled_one_names_none() {
    // D-7b.3: every tier EXCEPT a settled `Held{outbound: None}` is a handover loss if dropped (a settled Held is a
    // resident eviction).
    let batch = TransferId(1);
    assert_eq!(
        one_of_each_tier(batch).map(|status| status.hand_over()),
        [
            Some((HandOverTier::Crossing, batch)),
            Some((HandOverTier::Outbound, batch)),
            Some((HandOverTier::Departing, batch)),
            Some((HandOverTier::Arriving, batch)),
            None,
        ]
    );
}

/// ★ Slice 2's part 2g: the emit reads only a copy that waits to leave; each other tier gives it nothing.
#[test]
fn the_emit_reads_only_a_copy_that_waits_to_leave() {
    let batch = TransferId(1);
    let entity = EntityId::pack(EntityKind::Debris, 1, 1, 0);
    let read = one_of_each_tier(batch).map(|status| {
        let pose = transient_pose();
        let copy = Transient {
            pose,
            anchor_fence: Fence(1),
            status,
            prev_at: pose.universe_tick,
            prev_offset: pose.pos,
            stay: vd_wire::intershard::GENESIS_STAY,
        };
        crate::stub::transient::leaving(entity, &copy)
            .map(|item| (item.entity, item.pose, item.batch, item.to))
    });
    let to = EmptyBatch {
        dest: DEST_NODE,
        to_realm: RealmId::System(8),
        dst_realm_fence: Fence(2),
    };
    assert_eq!(
        read,
        [
            Some((entity, transient_pose(), batch, to)),
            None,
            None,
            None,
            None
        ]
    );
}

/// ★ Slice 2's part 2g: a change of a tier, a change of a stay and a rest of a thing that this shard does not hold change
/// nothing, and the indexes stay exact.
#[test]
fn a_change_of_a_copy_that_is_not_here_changes_nothing() {
    let absent = EntityId::pack(EntityKind::Debris, 1, 1, 0);
    let batch = TransferId(1);
    let mut owned = OwnedTransients::default();
    owned
        .0
        .set_status(absent, TransientStatus::Departing { batch });
    owned.0.restay(absent, batch);
    owned.rest(absent, first_ground([1]));
    assert_eq!(
        (
            owned.0.is_empty(),
            owned.still().is_empty(),
            owned.0.in_hand_overs().count(),
            owned.with_stay(batch).count(),
            owned.indexes_are_exact()
        ),
        (true, true, 0, 0, true)
    );
}

#[test]
fn self_fence_buckets_handover_loss_per_kind_and_excludes_resident_and_corrupt() {
    // D-7b.3: a realm self-fence buckets ONLY handover-status items into the per-kind
    // handover-loss counter (the budget gate's input), keyed by kind; a settled `Held{None}` is a
    // resident eviction (NOT bucketed); a corrupt kind tag is counted GROSS but NOT bucketed (the
    // `from_tag` Err arm). The gross `transients_dropped` still counts EVERY tier.
    let t = TransferId(0xC0);
    let mk = |status| Transient {
        pose: transient_pose(),
        anchor_fence: Fence(2),
        status,
        prev_at: UniverseTick(0),
        prev_offset: LatticePos::ORIGIN,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut owned = OwnedTransients::default();
    // Four Debris in handover (one per tier).
    owned.0.insert(
        EntityId::pack(EntityKind::Debris, 1, 1, 0),
        mk(TransientStatus::Held { outbound: Some(t) }),
    );
    owned.0.insert(
        EntityId::pack(EntityKind::Debris, 1, 2, 0),
        mk(TransientStatus::Crossing {
            dest: DEST_NODE,
            to_realm: RealmId::System(8),
            dst_realm_fence: Fence(2),
            batch: t,
            to_parent: None,
        }),
    );
    owned.0.insert(
        EntityId::pack(EntityKind::Debris, 1, 3, 0),
        mk(TransientStatus::Arriving { batch: t, adopt: 1 }),
    );
    owned.0.insert(
        EntityId::pack(EntityKind::Debris, 1, 4, 0),
        mk(TransientStatus::Departing { batch: t }),
    );
    // A Projectile in handover (proves per-kind disentangling).
    owned.0.insert(
        EntityId::pack(EntityKind::Projectile, 1, 5, 0),
        mk(TransientStatus::Held { outbound: Some(t) }),
    );
    // A SETTLED Debris (resident eviction — NOT a handover loss).
    owned.0.insert(
        EntityId::pack(EntityKind::Debris, 1, 6, 0),
        mk(TransientStatus::Held { outbound: None }),
    );
    // A corrupt kind tag (99) in handover — counted gross, NOT bucketed (the from_tag Err arm).
    owned.0.insert(
        EntityId(99u128 << 120),
        mk(TransientStatus::Departing { batch: t }),
    );
    let mut stats = StubStats::default();

    self_fence_drop_transients(&mut owned, &mut stats);
    assert!(
        owned.0.is_empty(),
        "every transient is dropped on self-fence"
    );
    assert_eq!(stats.transients_dropped, 7, "gross counts EVERY tier");
    assert_eq!(
        stats.transients_lost_in_handover.get(&EntityKind::Debris),
        Some(&4),
        "4 Debris in handover bucketed (the settled one + the corrupt one excluded)"
    );
    assert_eq!(
        stats
            .transients_lost_in_handover
            .get(&EntityKind::Projectile),
        Some(&1),
        "the Projectile is bucketed under its OWN kind (per-kind disentangling)"
    );
}

#[test]
fn on_transient_abandon_drops_the_batch_as_accounted_loss_and_is_idempotent() {
    // D-7d dead-DEST resolution: abandon drops THIS batch's retained items — both `Departing{this}`
    // (already released) AND `Held{Some(this)}` (the dest died before release) — bucketing each into
    // the per-kind loss budget + counting departure_cancelled. A `Held{None}` resident, a
    // `Departing{other}` batch, and a `Held{Some(other)}` batch are UNTOUCHED. A corrupt kind tag is
    // removed but NOT bucketed (the from_tag Err arm). A redelivery is a journaled no-op.
    let this = TransferId(0xD7D);
    let other = TransferId(0xBEEF);
    let mk = |status| Transient {
        pose: transient_pose(),
        anchor_fence: Fence(3),
        status,
        prev_at: UniverseTick(0),
        prev_offset: LatticePos::ORIGIN,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut owned = OwnedTransients::default();
    let dep_this = EntityId::pack(EntityKind::Debris, 1, 1, 0);
    let held_this = EntityId::pack(EntityKind::Debris, 1, 2, 0);
    let resident = EntityId::pack(EntityKind::Debris, 1, 3, 0);
    let dep_other = EntityId::pack(EntityKind::Debris, 1, 4, 0);
    let held_other = EntityId::pack(EntityKind::Debris, 1, 5, 0);
    let corrupt = EntityId(99u128 << 120); // tag 99 → from_tag Err (removed, not bucketed)
    owned
        .0
        .insert(dep_this, mk(TransientStatus::Departing { batch: this }));
    owned.0.insert(
        held_this,
        mk(TransientStatus::Held {
            outbound: Some(this),
        }),
    );
    owned
        .0
        .insert(resident, mk(TransientStatus::Held { outbound: None }));
    owned
        .0
        .insert(dep_other, mk(TransientStatus::Departing { batch: other }));
    owned.0.insert(
        held_other,
        mk(TransientStatus::Held {
            outbound: Some(other),
        }),
    );
    owned
        .0
        .insert(corrupt, mk(TransientStatus::Departing { batch: this }));
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let abandon = TransientHandoff {
        transfer: this,
        step_id: TRANSIENT_ABANDON_STEP,
        fence: Fence(3),
    };

    on_transient_abandon(abandon, &mut owned, &mut applied, &mut stats);
    // THIS batch's Departing + Held{Some} + the corrupt one are dropped.
    assert!(!owned.0.contains_key(&dep_this));
    assert!(!owned.0.contains_key(&held_this));
    assert!(!owned.0.contains_key(&corrupt));
    // The resident + the OTHER batch's copies survive (not this batch).
    assert!(owned.0.contains_key(&resident));
    assert!(owned.0.contains_key(&dep_other));
    assert!(owned.0.contains_key(&held_other));
    assert_eq!(
        stats.transients_departure_cancelled, 3,
        "3 items abandoned (2 Debris + 1 corrupt)"
    );
    assert_eq!(
        stats.transients_lost_in_handover.get(&EntityKind::Debris),
        Some(&2),
        "only the 2 Debris are bucketed (the corrupt kind is removed but not attributable)"
    );

    // REDELIVERY: the journal short-circuits — no double-count, the survivors are untouched.
    on_transient_abandon(abandon, &mut owned, &mut applied, &mut stats);
    assert_eq!(
        stats.transients_departure_cancelled, 3,
        "the redelivery did not re-count"
    );
    assert_eq!(
        stats.transient_release_noop, 1,
        "the redelivery is a counted journal no-op"
    );
}

#[test]
fn on_transient_discard_removes_arriving_poisons_adopt_and_is_idempotent() {
    // R-6d3c NEVER-restart resolution (DEST role): the source died in AwaitAdopt pre-adopt, so the
    // discard REMOVES this batch's `Arriving{this}` items as an accounted loss — a decodable Debris
    // is bucketed, a corrupt kind tag is removed but NOT bucketed (the from_tag Err arm). An
    // `Arriving{other}` (batch mismatch), a `Held{None}` resident, and a `Departing{this}` (non-
    // Arriving) are UNTOUCHED — the false arms. A redelivery is a journaled no-op (loss counts once).
    let this = TransferId(0x6D3C);
    let other = TransferId(0xBEEF);
    let mk = |status| Transient {
        pose: transient_pose(),
        anchor_fence: Fence(4),
        status,
        prev_at: UniverseTick(0),
        prev_offset: LatticePos::ORIGIN,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut owned = OwnedTransients::default();
    let arr_this = EntityId::pack(EntityKind::Debris, 1, 1, 0);
    let corrupt = EntityId(99u128 << 120); // tag 99 → from_tag Err (removed, not bucketed)
    let arr_other = EntityId::pack(EntityKind::Debris, 1, 2, 0);
    let resident = EntityId::pack(EntityKind::Debris, 1, 3, 0);
    let dep_this = EntityId::pack(EntityKind::Debris, 1, 4, 0);
    owned.0.insert(
        arr_this,
        mk(TransientStatus::Arriving {
            batch: this,
            adopt: 1,
        }),
    );
    owned.0.insert(
        corrupt,
        mk(TransientStatus::Arriving {
            batch: this,
            adopt: 1,
        }),
    );
    owned.0.insert(
        arr_other,
        mk(TransientStatus::Arriving {
            batch: other,
            adopt: 2,
        }),
    );
    owned
        .0
        .insert(resident, mk(TransientStatus::Held { outbound: None }));
    owned
        .0
        .insert(dep_this, mk(TransientStatus::Departing { batch: this }));
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let discard = TransientHandoff {
        transfer: this,
        step_id: TRANSIENT_DISCARD_STEP,
        fence: Fence(4),
    };

    on_transient_discard(discard, &mut owned, &mut applied, &mut stats);
    // THIS batch's Arriving items (the decodable + the corrupt) are removed.
    assert!(!owned.0.contains_key(&arr_this));
    assert!(!owned.0.contains_key(&corrupt));
    // The OTHER batch's Arriving, the settled resident, and a Departing item survive (false arms).
    assert!(owned.0.contains_key(&arr_other));
    assert!(owned.0.contains_key(&resident));
    assert!(owned.0.contains_key(&dep_this));
    assert_eq!(
        stats.transients_discarded_source_crash, 2,
        "2 Arriving items discarded (1 Debris + 1 corrupt)"
    );
    assert_eq!(
        stats.transients_lost_in_handover.get(&EntityKind::Debris),
        Some(&1),
        "only the decodable Debris is bucketed (the corrupt kind is removed but not attributable)"
    );

    // REDELIVERY: the journal short-circuits — no double-count, the survivors are untouched.
    on_transient_discard(discard, &mut owned, &mut applied, &mut stats);
    assert_eq!(
        stats.transients_discarded_source_crash, 2,
        "the redelivery did not re-count"
    );
    assert_eq!(
        stats.transient_release_noop, 1,
        "the redelivery is a counted journal no-op"
    );
    assert_eq!(
        owned.0.len(),
        3,
        "the survivors are untouched by the redelivery"
    );
}

#[test]
fn discard_before_adopt_poisons_so_a_late_replay_never_orphans() {
    // THE target interleave (Defect A closed): the discard fires FIRST on an EMPTY owned set (the
    // dest never received the batch — the source died pre-adopt) → it removes nothing but POISONS
    // `(transfer, TRANSIENT_BATCH_STEP)`. A LATE outbox replay of the batch then adopts as
    // `AlreadyApplied` — inserting NOTHING — so no `Arriving` orphan is ever stranded.
    let this = TransferId(0x6D3C);
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 0);
    let mut owned = OwnedTransients::default();
    let mut applied = AppliedSteps::default();
    let mut stats = StubStats::default();
    let mut outbox = OutboundBox::default();

    let discard = TransientHandoff {
        transfer: this,
        step_id: TRANSIENT_DISCARD_STEP,
        fence: Fence(4),
    };
    on_transient_discard(discard, &mut owned, &mut applied, &mut stats);
    assert_eq!(
        stats.transients_discarded_source_crash, 0,
        "nothing to remove on an empty dest — the discard only poisons the adopt"
    );

    // The LATE batch replay: the adopt hits its `AlreadyApplied` arm (poisoned) — no insert.
    let cfg = config();
    adopt_transient_batch(
        this,
        cfg.realm,
        Fence(5),
        vec![TransientItem {
            entity,
            pose: transient_pose(),
            state: vec![],
        }],
        &cfg,
        &RealmRegions::default(),
        &PlacementLedger::default(),
        &mut owned,
        &mut applied,
        &mut stats,
        &mut outbox,
    );
    assert!(
        owned.0.is_empty(),
        "the poisoned adopt inserts nothing — no Arriving orphan"
    );
    assert_eq!(
        stats.transients_adopt_redelivered, 1,
        "the adopt short-circuited on the poisoned step"
    );
    assert_eq!(stats.transients_adopted, 0, "no item was ever adopted");
}

#[test]
fn transient_discard_flows_through_the_inbound_dispatch() {
    // Covers the `on_directory_reply` DISPATCH arm for `TransientDiscard` (the direct-call tests
    // above cover the handler itself): a DEST holding an `Arriving` copy receives the discard, drops
    // it as an accounted loss, and emits NOTHING (ack-FREE — the resolving saga is terminal).
    let mut rig = Rig::new();
    rig.grant_realm(); // authority.0 = Some(Fence(1))
    let debris = EntityId::pack(EntityKind::Debris, 1, 7, 0);
    let batch = TransferId(0xB7);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        debris,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Arriving { batch, adopt: 1 },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let discard = TransientHandoff {
        transfer: batch,
        step_id: TRANSIENT_DISCARD_STEP,
        fence: Fence(1),
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientDiscard(discard),
    )]);
    assert!(
        !rig.world
            .resource::<OwnedTransients>()
            .0
            .contains_key(&debris),
        "the Arriving copy was discarded"
    );
    assert_eq!(
        rig.world
            .resource::<StubStats>()
            .transients_discarded_source_crash,
        1
    );
    assert_eq!(sent, vec![], "the discard is ack-free (terminal saga)");
}

#[test]
fn redrive_pending_adoptions_re_emits_one_ack_per_distinct_arriving_batch() {
    // CA-1 S3/S4 LIVENESS: `redrive_pending_adoptions` re-emits `BatchAdopted` every tick for each
    // DISTINCT `Arriving` batch (dedup — a batch of N items yields ONE ack, the MMO-scale discipline),
    // and SKIPS settled `Held` items. Seed the tiers DIRECTLY + tick with an empty inbox so the ONLY
    // egress is the re-drive (adopt itself is not exercised here).
    let mut rig = Rig::new();
    rig.grant_realm();
    let batch = TransferId(0xB7);
    let other = TransferId(0xB8); // 0xB7 < 0xB8 → deterministic BTreeSet emit order
    // ★ D10: each copy keeps its adopt id; one batch has one id at one shard, so the dedup is by (batch, id).
    let arriving = |b, adopt| Transient {
        pose: transient_pose(),
        anchor_fence: Fence(1),
        status: TransientStatus::Arriving { batch: b, adopt },
        prev_at: UniverseTick(0),
        prev_offset: LatticePos::ORIGIN,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        owned.0.insert(
            EntityId::pack(EntityKind::Debris, 1, 7, 0),
            arriving(batch, 1),
        );
        // Second item, SAME batch → still ONE ack for `batch` (distinct-batch dedup).
        owned.0.insert(
            EntityId::pack(EntityKind::Debris, 1, 7, 1),
            arriving(batch, 1),
        );
        owned.0.insert(
            EntityId::pack(EntityKind::Debris, 1, 7, 2),
            arriving(other, 2),
        );
        // A SETTLED resident (Held) is NOT re-driven — the `if let Arriving` false arm.
        owned.0.insert(
            EntityId::pack(EntityKind::Debris, 1, 7, 3),
            Transient {
                pose: transient_pose(),
                anchor_fence: Fence(1),
                status: TransientStatus::Held { outbound: None },
                prev_at: UniverseTick(0),
                prev_offset: LatticePos::ORIGIN,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
    }
    let sent = rig.tick(vec![]);
    let ack = |t, adopt| {
        postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::CopyAdopted {
            transfer_id: t,
            step_id: TRANSIENT_BATCH_STEP,
            adopt,
        }))
        .expect("encode")
    };
    // Exactly ONE ack per DISTINCT (batch, id), in ascending BTreeSet order.
    assert_eq!(
        sent,
        vec![
            (ORCH, MsgClass::Saga, ack(batch, 1)),
            (ORCH, MsgClass::Saga, ack(other, 2)),
        ]
    );
    assert_eq!(rig.world.resource::<StubStats>().batch_adopts_redriven, 2);
}

#[test]
fn redrive_pending_adoptions_is_a_noop_when_nothing_is_arriving() {
    // The empty-`Arriving` path (the `for batch in batches` empty loop + `if let` all-false): a shard
    // holding only a settled `Held` transient re-drives nothing and emits no egress.
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        EntityId::pack(EntityKind::Debris, 1, 7, 0),
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let sent = rig.tick(vec![]);
    assert_eq!(sent, vec![], "nothing Arriving → no re-drive");
    assert_eq!(rig.world.resource::<StubStats>().batch_adopts_redriven, 0);
}

#[test]
fn re_solicit_batch_is_a_counted_noop_at_the_source() {
    // CA-1 S3: the orchestrator's AwaitAdopt liveness PROBE arriving at a (live) SOURCE is a counted
    // no-op — no state change, no egress (the probe's signal is its SEND outcome at the orchestrator,
    // not this handler). No `Arriving` items, so the re-drive adds nothing to `sent`.
    let mut rig = Rig::new();
    rig.grant_realm();
    let probe = TransientHandoff {
        transfer: TransferId(0xB7),
        step_id: RE_SOLICIT_STEP,
        fence: Fence(1),
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReSolicitBatch(probe),
    )]);
    assert_eq!(rig.world.resource::<StubStats>().re_solicits_received, 1);
    assert_eq!(
        sent,
        vec![],
        "the probe is a pure no-op — no reply, no state change"
    );
}

#[test]
fn transient_batch_and_drop_flow_through_the_inbound_dispatch() {
    // Covers the inbound DISPATCH into the transient handlers (the direct-call tests above cover
    // the handlers themselves): on_directory_reply → on_transfer_envelope's `TransientBatch` arm
    // (adopt + ack) AND on_directory_reply's `TransientPromote` arm (promote). The DEST adopts a
    // batch, acks CopyAdopted, then promotes Arriving→Held on the promote. ★ D10 (ruling PH48; the step 1
    // plan's §3.62 item 6.5): the old promote arm (`TransientDrop`) is counted and does nothing.
    let mut rig = Rig::new();
    rig.grant_realm(); // authority.0 = Some(Fence(1))
    let debris = EntityId::pack(EntityKind::Debris, 1, 7, 0);
    let batch = TransferId(0xB7);
    let env = TransferEnvelope {
        transfer_id: batch,
        universe_epoch: vd_core::EpochId(1),
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence: Fence(1),
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: RealmId::System(8),
            to_realm: config().realm,
            src_realm_fence: Fence(1),
            dst_realm_fence: Fence(1),
            source_tick: vd_core::TickId(1),
            items: vec![TransientItem {
                entity: debris,
                pose: transient_pose(),
                state: vec![],
            }],
        },
    };
    let sent = rig.tick(vec![wire_msg(
        NodeId(50),
        MsgClass::Saga,
        &InterShardFlow::Transfer(env),
    )]);
    // Adopted as the uncounted Arriving tier, anchored to the envelope's dst realm fence. ★ D10: the copy keeps the
    // first id of the rig's life.
    assert_eq!(
        rig.world.resource::<OwnedTransients>().0[&debris].status,
        TransientStatus::Arriving {
            batch,
            adopt: rig_adopt(1)
        }
    );
    assert_eq!(
        rig.world.resource::<OwnedTransients>().0[&debris].anchor_fence,
        Fence(1)
    );
    // The egress is the BatchAdopted ack TWICE (exact-vec equality — no filter/any closure with an
    // uncoverable short-circuit arm, the HR5 test discipline): the adopt handler acks it once (in
    // `process_inbound`), then CA-1 S3/S4's `redrive_pending_adoptions` re-emits it the SAME tick (the
    // item is now `Arriving`) — the liveness re-drive. Both are byte-identical; the orchestrator absorbs
    // the duplicate (idempotent). Order is adopt-ack THEN re-drive (chain order).
    let expected_ack =
        postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::CopyAdopted {
            transfer_id: batch,
            step_id: TRANSIENT_BATCH_STEP,
            adopt: rig_adopt(1),
        }))
        .expect("encode");
    assert_eq!(
        sent,
        vec![
            (ORCH, MsgClass::Saga, expected_ack.clone()),
            (ORCH, MsgClass::Saga, expected_ack.clone()),
        ]
    );

    // ★ D10: the old promote arm (`TransientDrop`, no id) is counted and changes nothing: no promote, no egress.
    let old_promote = TransientHandoff {
        transfer: batch,
        step_id: TRANSIENT_DROP_STEP,
        fence: Fence(1),
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientDrop(old_promote),
    )]);
    assert_eq!(
        (
            rig.world.resource::<OwnedTransients>().0[&debris].status,
            rig.world.resource::<StubStats>().transient_old_promotes,
            rig.world.resource::<StubStats>().transients_promoted,
        ),
        (
            TransientStatus::Arriving {
                batch,
                adopt: rig_adopt(1)
            },
            1,
            0
        ),
        "the old promote arm is counted and inert"
    );
    assert_eq!(
        sent,
        vec![(ORCH, MsgClass::Saga, expected_ack.clone())],
        "only the tick's re-drive of the waiting copy"
    );

    // The TransientPromote dispatch arm PROMOTES the Arriving item → Held + acks PromoteProof.
    let promote = TransientCopy {
        transfer: batch,
        step_id: TRANSIENT_DROP_STEP,
        fence: Fence(1),
        adopt: rig_adopt(1),
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientPromote(promote),
    )]);
    assert_eq!(
        rig.world.resource::<OwnedTransients>().0[&debris].status,
        TransientStatus::Held { outbound: None }
    );
    assert_eq!(rig.world.resource::<StubStats>().transients_promoted, 1);
    let promote_ack =
        postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::PromoteProof {
            transfer_id: batch,
            step_id: TRANSIENT_DROP_STEP,
            adopt: rig_adopt(1),
            outcome: CopyOutcome::Promoted,
        }))
        .expect("encode");
    assert_eq!(sent, vec![(ORCH, MsgClass::Saga, promote_ack)]);

    // The TransientRelease + ReleaseComplete dispatch arms (SOURCE role): seed a Held source item
    // for a 2nd batch, release it → Departing + DropApplied(RELEASE) ack, then complete → retired.
    let src_batch = TransferId(0xB8);
    let src_item = EntityId::pack(EntityKind::Debris, 1, 7, 9);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        src_item,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Held {
                outbound: Some(src_batch),
            },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let rel = TransientHandoff {
        transfer: src_batch,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(1),
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientRelease(rel),
    )]);
    assert_eq!(
        rig.world.resource::<OwnedTransients>().0[&src_item].status,
        TransientStatus::Departing { batch: src_batch }
    );
    let release_ack =
        postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::DropApplied {
            transfer_id: src_batch,
            step_id: TRANSIENT_RELEASE_STEP,
        }))
        .expect("encode");
    assert_eq!(sent, vec![(ORCH, MsgClass::Saga, release_ack)]);

    let rc = TransientHandoff {
        transfer: src_batch,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(1),
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReleaseComplete(rc),
    )]);
    assert!(
        !rig.world
            .resource::<OwnedTransients>()
            .0
            .contains_key(&src_item),
        "ReleaseComplete retired the Departing copy"
    );
    let complete_ack =
        postcard::to_allocvec(&InterShardFlow::TransferAck(TransferAck::DropApplied {
            transfer_id: src_batch,
            step_id: TRANSIENT_COMPLETE_STEP,
        }))
        .expect("encode");
    assert_eq!(
        sent,
        vec![(ORCH, MsgClass::Saga, complete_ack)],
        "D-7d: ReleaseComplete acks the retire-complete (SourceRetired drives the saga tail to Done)"
    );

    // The D-7d TransientAbandon dispatch arm (SOURCE role): seed a fresh Departing item for a 3rd
    // batch (the dead-dest case), abandon it → dropped + bucketed as an accounted loss, NO ack (the
    // resolving saga is already terminal).
    let abandon_batch = TransferId(0xB9);
    let abandon_item = EntityId::pack(EntityKind::Debris, 1, 8, 9);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        abandon_item,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Departing {
                batch: abandon_batch,
            },
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::ORIGIN,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientAbandon(TransientHandoff {
            transfer: abandon_batch,
            step_id: TRANSIENT_ABANDON_STEP,
            fence: Fence(1),
        }),
    )]);
    assert!(
        !rig.world
            .resource::<OwnedTransients>()
            .0
            .contains_key(&abandon_item),
        "TransientAbandon dropped the retained Departing copy"
    );
    assert_eq!(
        rig.world
            .resource::<StubStats>()
            .transients_lost_in_handover
            .get(&EntityKind::Debris),
        Some(&1),
        "the abandoned Debris is bucketed as an accounted loss"
    );
    assert!(sent.is_empty(), "TransientAbandon is terminal — no ack");
}

// ============ ★ THE END OF A HAND-OVER THAT MOVES NO THING (D-PHYS-1 (jjj)'s end; ruling PH46) ============
// The step 1 plan's §3.58 writes these gates and their predictions before the code. Each reads an exact
// flow, a status, a stay or a count: no tolerance.

/// The envelope of a batch with no item, as this rig's source ships it toward `to_realm` (rules E-1 and E-2).
fn empty_batch(batch: TransferId, to_realm: RealmId, dst_realm_fence: Fence) -> InterShardFlow {
    InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: batch,
        universe_epoch: vd_core::EpochId(1),
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence: dst_realm_fence,
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: config().realm,
            to_realm,
            src_realm_fence: Fence(1),
            dst_realm_fence,
            source_tick: vd_core::TickId(1),
            items: vec![],
        },
    })
}

/// What G-END-EMIT reads on one shard kind: the flows toward the destination's node, the crate's status and
/// stay after the tick, the source's count of stale entries and its count of shipped envelopes.
type EndEmitSeen = (Vec<InterShardFlow>, TransientStatus, TransferId, u64, u64);

/// G-END-EMIT's run: System 7 holds a crate at (1, 2, 3) in `Crossing` toward Planet 9, which stands 5 km out
/// with a radius of 500 m, so the emit's entry check refuses the crate.
fn end_emit_run(kind: NodeKind) -> EndEmitSeen {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let planet = region(
        RealmId::Planet(9),
        Some(OWN_REALM),
        DVec3::new(5000.0, 0.0, 0.0),
        500.0,
    );
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region(), planet]).with_own_realm(OWN_REALM);
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Crossing {
                dest: DEST_NODE,
                to_realm: RealmId::Planet(9),
                dst_realm_fence: Fence(2),
                batch: TransferId(0xE1),
                to_parent: Some(OWN_REALM),
            },
            prev_at: transient_pose().universe_tick,
            prev_offset: transient_pose().pos,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let sent = rig.tick(vec![]);
    let crate_now = rig.world.resource::<OwnedTransients>().0[&entity];
    let stats = rig.world.resource::<StubStats>();
    (
        flows_to(&sent, DEST_NODE),
        crate_now.status,
        crate_now.stay,
        stats.flush_stale_entry,
        stats.transients_emitted,
    )
}

/// ★ G-END-EMIT (rule E-1): a crate whose point the destination does not hold stays at its source, and its
/// batch still ships, with no item, so the saga that waits for it ends; the crate takes the batch's id as its
/// stay, so its next crossing has its own id. On both shard kinds, with equal readings (HR4). PREDICTED on the
/// tree before E-1: FAILED (no batch ships, and the stay stays the genesis value).
#[test]
fn g_end_emit_a_refused_crate_ships_an_empty_batch_and_takes_its_id_on_both_shard_kinds() {
    let system = end_emit_run(system_kind());
    let planet = end_emit_run(planet_kind());
    let batch = TransferId(0xE1);
    assert_eq!(
        system,
        (
            vec![empty_batch(batch, RealmId::Planet(9), Fence(2))],
            TransientStatus::Held { outbound: None },
            batch,
            1,
            1,
        ),
        "E-1: the refused crate stays settled, its batch ships with no item, and the batch's id is its stay",
    );
    assert_eq!(
        system, planet,
        "G-IDENTICAL: both shard kinds read the same"
    );
}

/// What G-END-GRANT reads: the flows toward the destination's node after each of its six ticks, the resting
/// crate's record at the end, and the settled crate's status and stay at the end.
type EndGrantSeen = (
    Vec<Vec<InterShardFlow>>,
    Option<Transient>,
    TransientStatus,
    TransferId,
);

/// The pose of G-END-GRANT's crates: the rig's point, stamped at the rig's tick.
fn end_grant_pose() -> StampedPose {
    StampedPose {
        universe_tick: UniverseTick(100),
        ..transient_pose()
    }
}

/// G-END-GRANT's run, six ticks on one rig:
/// - (ii) the grant of a resting crate's own stay;
/// - (i) another stay's grant to a settled crate;
/// - (iii) a grant for a crate that this shard does not hold;
/// - (iv) the grant of a crate's own hand-over, while the crate is `Crossing`, then `Held{Some}`, then
///   `Departing` in that hand-over.
fn end_grant_run(kind: NodeKind) -> EndGrantSeen {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let prior = TransferId(0x51); // the id of the hand-over that began each crate's stay here
    let resting = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let settled = EntityId::pack(EntityKind::Debris, 1, 7, 2);
    let absent = EntityId::pack(EntityKind::Debris, 1, 7, 3);
    let crossing = EntityId::pack(EntityKind::Debris, 1, 7, 4);
    // Stamped at the rig's tick, so the law takes no step and no rest clock runs.
    let pose = end_grant_pose();
    let thing = |status, stay| Transient {
        pose,
        anchor_fence: Fence(1),
        status,
        prev_at: pose.universe_tick,
        prev_offset: pose.pos,
        stay,
    };
    let settled_status = TransientStatus::Held { outbound: None };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        owned.1.rest(resting, thing(settled_status, prior), vec![]);
        owned.0.insert(settled, thing(settled_status, prior));
    }
    let id = |e: EntityId, stay| {
        vd_wire::intershard::transient_batch_id(
            DirectoryKey::Entity(e),
            config().realm,
            Fence(1),
            stay,
        )
    };
    let grant = |e: EntityId, batch| {
        wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
                subject: DirectoryKey::Entity(e),
                dest: DEST_NODE,
                to_realm: OTHER_REALM,
                dst_realm_fence: Fence(3),
                batch,
                to_parent: None,
            }),
        )
    };
    let mut seen = Vec::new();
    // (ii) the resting crate's own stay.
    seen.push(flows_to(
        &rig.tick(vec![grant(resting, id(resting, prior))]),
        DEST_NODE,
    ));
    // (i) another stay's grant: the id of the genesis stay, which the settled crate left behind.
    let other = id(settled, vd_wire::intershard::GENESIS_STAY);
    seen.push(flows_to(&rig.tick(vec![grant(settled, other)]), DEST_NODE));
    // (iii) a crate this shard does not hold.
    seen.push(flows_to(
        &rig.tick(vec![grant(absent, id(absent, prior))]),
        DEST_NODE,
    ));
    // (iv) the crate's own hand-over, three times: its batch ships once, from the emit.
    let own = id(crossing, prior);
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        crossing,
        thing(
            TransientStatus::Crossing {
                dest: DEST_NODE,
                to_realm: OTHER_REALM,
                dst_realm_fence: Fence(3),
                batch: own,
                to_parent: None,
            },
            prior,
        ),
    );
    seen.push(flows_to(&rig.tick(vec![grant(crossing, own)]), DEST_NODE));
    seen.push(flows_to(&rig.tick(vec![grant(crossing, own)]), DEST_NODE));
    rig.world
        .resource_mut::<OwnedTransients>()
        .0
        .set_status(crossing, TransientStatus::Departing { batch: own });
    seen.push(flows_to(&rig.tick(vec![grant(crossing, own)]), DEST_NODE));
    let owned = rig.world.resource::<OwnedTransients>();
    let settled_now = owned.0[&settled];
    (
        seen,
        owned.still().get(&resting).copied(),
        settled_now.status,
        settled_now.stay,
    )
}

/// ★ G-END-GRANT (rule E-2 as CORRECTED before any code, the step 1 plan's §3.58): the grant of a resting crate's
/// own stay ships one batch with no item at once, and the crate takes the grant's id as its stay and stays at
/// rest; another stay's grant, a grant for a crate this shard does not hold, and a grant sent again during the
/// crate's own hand-over ship nothing (the crate's own hand-over ships its one real batch from the emit). On
/// both shard kinds, with equal readings (HR4). PREDICTED on the tree before E-2: case (ii) FAILED (nothing
/// ships and the stay does not move); the other cases PASS.
#[test]
fn g_end_grant_only_a_resting_crates_own_grant_ends_with_an_empty_batch_on_both_shard_kinds() {
    let system = end_grant_run(system_kind());
    let planet = end_grant_run(planet_kind());
    let prior = TransferId(0x51);
    let resting = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let crossing = EntityId::pack(EntityKind::Debris, 1, 7, 4);
    let id = |e: EntityId| {
        vd_wire::intershard::transient_batch_id(
            DirectoryKey::Entity(e),
            config().realm,
            Fence(1),
            prior,
        )
    };
    // The crossing crate's one real batch: its pose re-stamped to the head book's instant, as the emit ships it.
    let real = InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: id(crossing),
        universe_epoch: vd_core::EpochId(1),
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence: Fence(3),
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: config().realm,
            to_realm: OTHER_REALM,
            src_realm_fence: Fence(1),
            dst_realm_fence: Fence(3),
            source_tick: vd_core::TickId(1),
            items: vec![TransientItem {
                entity: crossing,
                pose: end_grant_pose(),
                state: vec![],
            }],
        },
    });
    let resting_after = Transient {
        pose: end_grant_pose(),
        anchor_fence: Fence(1),
        status: TransientStatus::Held { outbound: None },
        prev_at: end_grant_pose().universe_tick,
        prev_offset: end_grant_pose().pos,
        stay: id(resting),
    };
    assert_eq!(
        system,
        (
            vec![
                vec![empty_batch(id(resting), OTHER_REALM, Fence(3))],
                vec![],
                vec![],
                vec![real],
                vec![],
                vec![],
            ],
            Some(resting_after),
            TransientStatus::Held { outbound: None },
            prior,
        ),
        "E-2: only the resting crate's own grant ships an empty batch and moves the crate's stay",
    );
    assert_eq!(
        system, planet,
        "G-IDENTICAL: both shard kinds read the same"
    );
}

/// Every acknowledgement in `sent` toward the orchestrator, in order.
fn acks_to_orch(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<InterShardFlow> {
    flows_to(sent, ORCH)
}

/// G-END-ACK's run, ten ticks on one destination: an empty batch, its promote and a late copy of it; then a batch
/// whose one item the destination cannot place (★ refused whole since F8-10), and its discard. Returns the flows
/// toward the orchestrator at each tick.
fn end_ack_run(kind: NodeKind) -> Vec<Vec<InterShardFlow>> {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let empty = TransferId(0xE1);
    let refused = TransferId(0xE2);
    let batch = |transfer, items| {
        wire_msg(
            NodeId(50),
            MsgClass::Saga,
            &InterShardFlow::Transfer(TransferEnvelope {
                transfer_id: transfer,
                universe_epoch: vd_core::EpochId(1),
                schema_version: TRANSFER_SCHEMA_VERSION,
                fence: Fence(1),
                step_id: TRANSIENT_BATCH_STEP,
                class: DurabilityClass::Transient,
                payload: TransitionPayload::TransientBatch {
                    from_realm: RealmId::System(8),
                    to_realm: config().realm,
                    src_realm_fence: Fence(1),
                    dst_realm_fence: Fence(1),
                    source_tick: vd_core::TickId(1),
                    items,
                },
            }),
        )
    };
    // A pose in a sibling's frame: nobody told this realm where that sibling is, so the item is refused.
    let misframed = TransientItem {
        entity: EntityId::pack(EntityKind::Debris, 1, 8, 9),
        pose: StampedPose::at_rest(
            FrameRef::SystemSpace { system_seed: 99 },
            DVec3::new(3.0, 0.0, 0.0),
            UniverseTick(5),
        ),
        state: vec![],
    };
    let order = |flow: InterShardFlow| wire_msg(ORCH, MsgClass::Saga, &flow);
    let handoff = |transfer, step_id| TransientHandoff {
        transfer,
        step_id,
        fence: Fence(1),
    };
    vec![
        acks_to_orch(&rig.tick(vec![batch(empty, vec![])])),
        acks_to_orch(&rig.tick(vec![])),
        acks_to_orch(&rig.tick(vec![order(InterShardFlow::TransientPromote(
            TransientCopy {
                transfer: empty,
                step_id: TRANSIENT_DROP_STEP,
                fence: Fence(1),
                adopt: rig_adopt(1),
            },
        ))])),
        acks_to_orch(&rig.tick(vec![])),
        acks_to_orch(&rig.tick(vec![batch(empty, vec![])])),
        // ★ CORRECTED with E-3 again (§3.63): the late copy is kept again with the rig's second id, so the
        // orchestrator's answer (no live saga) is the discard of that copy.
        acks_to_orch(&rig.tick(vec![order(InterShardFlow::TransientDiscardCopy(
            TransientCopy {
                transfer: empty,
                step_id: TRANSIENT_DISCARD_STEP,
                fence: Fence::GENESIS,
                adopt: rig_adopt(2),
            },
        ))])),
        acks_to_orch(&rig.tick(vec![batch(refused, vec![misframed])])),
        acks_to_orch(&rig.tick(vec![])),
        acks_to_orch(
            &rig.tick(vec![order(InterShardFlow::TransientDiscard(handoff(
                refused,
                TRANSIENT_DISCARD_STEP,
            )))]),
        ),
        acks_to_orch(&rig.tick(vec![])),
    ]
}

/// ★ G-END-ACK (rule E-3): a destination that applies a batch and adopts no item from it (the batch had none, or
/// the destination refused each item) acknowledges it at each tick until its promote or its discard, as it does a
/// batch whose things wait as `Arriving`; a late copy of a batch that ended gets one acknowledgement and starts
/// nothing. On both shard kinds, with equal readings (HR4). PREDICTED on the tree before E-3: FAILED (one
/// acknowledgement at the apply, and none after).
///
/// ★ CORRECTED by D10 (ruling PH48; the step 1 plan's §3.62 item 8): each acknowledgement names the kept batch's
/// adopt id (the rig's first and second ids), the promote names that id, and a late copy of a batch that ended gets
/// no acknowledgement (a kept batch that ended needs none) and starts nothing.
///
/// ★ CORRECTED AGAIN by E-3 again (the track's decision under PH30; the step 1 plan's §3.63): a late copy of a batch
/// with no item, whose kept id ended, is kept again with a new id (the rig's second) and acknowledged, and the
/// orchestrator's discard of that copy ends it at the next tick. The refused batch takes the rig's third id.
///
/// ★ CORRECTED BY F8-10 (part (a); the step 1 plan's §3.109 item 9; FAILED after the build, NOT PREDICTED by name): a
/// batch whose every item the destination cannot place, and of which it holds nothing, is refused whole. The
/// destination answers `Rejected` at the apply, keeps nothing, takes no adopt id and acknowledges nothing after it; the
/// discard of that batch changes nothing. E-3 still keeps a batch with no item (the first five ticks).
#[test]
fn g_end_ack_a_batch_that_adopts_no_thing_is_acknowledged_until_its_end_on_both_shard_kinds() {
    let system = end_ack_run(system_kind());
    let planet = end_ack_run(planet_kind());
    let (empty, refused) = (TransferId(0xE1), TransferId(0xE2));
    let adopted_as = |transfer, n| {
        InterShardFlow::TransferAck(TransferAck::CopyAdopted {
            transfer_id: transfer,
            step_id: TRANSIENT_BATCH_STEP,
            adopt: rig_adopt(n),
        })
    };
    let adopted = |transfer| adopted_as(transfer, 1);
    assert_eq!(
        system,
        vec![
            // The apply: the adopt's acknowledgement, then the tick's re-drive of the kept batch.
            vec![adopted(empty), adopted(empty)],
            vec![adopted(empty)],
            // The promote ends the keep: its own acknowledgement only. ★ CORRECTED by D10's rules (§3.62 item 2.2):
            // its proof says "ended" (the batch that moved no thing ended here), not "promoted".
            vec![InterShardFlow::TransferAck(TransferAck::PromoteProof {
                transfer_id: empty,
                step_id: TRANSIENT_DROP_STEP,
                adopt: rig_adopt(1),
                outcome: CopyOutcome::Ended,
            })],
            vec![],
            // ★ CORRECTED AGAIN by E-3 again: the late copy is kept again with the second id and acknowledged; the
            // discard of that copy ends it, and nothing goes out.
            vec![adopted_as(empty, 2), adopted_as(empty, 2)],
            vec![],
            // ★ CORRECTED BY F8-10 (part (a); the step 1 plan's §3.109): the destination refuses the batch whose one
            // item it cannot place, keeps nothing of it and re-drives nothing; the discard finds nothing to end.
            vec![InterShardFlow::TransferAck(TransferAck::Rejected {
                transfer_id: refused,
                step_id: TRANSIENT_BATCH_STEP,
                reason: vd_wire::intershard::TransferStepRejectReason::SpatialPrecondition,
            })],
            vec![],
            vec![],
            vec![],
        ],
        "E-3: a batch that adopts no thing is acknowledged at each tick until its promote or its discard",
    );
    assert_eq!(
        system, planet,
        "G-IDENTICAL: both shard kinds read the same"
    );
}

/// G-END-AGAIN's run, six ticks on one destination: an empty batch from System 8 and the promote of its id; the query
/// (the promote with the id 0); the batch again; the promote of the new id; an empty tick. Returns the flows toward
/// the orchestrator at each tick and the counts (batches kept, batches delivered again).
fn end_again_run(kind: NodeKind) -> (Vec<Vec<InterShardFlow>>, (u64, u64)) {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let empty = TransferId(0xE1);
    let batch = || {
        wire_msg(
            NodeId(50),
            MsgClass::Saga,
            &InterShardFlow::Transfer(TransferEnvelope {
                transfer_id: empty,
                universe_epoch: vd_core::EpochId(1),
                schema_version: TRANSFER_SCHEMA_VERSION,
                fence: Fence(1),
                step_id: TRANSIENT_BATCH_STEP,
                class: DurabilityClass::Transient,
                payload: TransitionPayload::TransientBatch {
                    from_realm: RealmId::System(8),
                    to_realm: config().realm,
                    src_realm_fence: Fence(1),
                    dst_realm_fence: Fence(1),
                    source_tick: vd_core::TickId(1),
                    items: vec![],
                },
            }),
        )
    };
    let promote = |adopt| {
        wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::TransientPromote(TransientCopy {
                transfer: empty,
                step_id: TRANSIENT_DROP_STEP,
                fence: Fence(1),
                adopt,
            }),
        )
    };
    let flows = vec![
        acks_to_orch(&rig.tick(vec![batch()])),
        acks_to_orch(&rig.tick(vec![promote(rig_adopt(1))])),
        acks_to_orch(&rig.tick(vec![promote(0)])),
        acks_to_orch(&rig.tick(vec![batch()])),
        acks_to_orch(&rig.tick(vec![promote(rig_adopt(2))])),
        acks_to_orch(&rig.tick(vec![])),
    ];
    let stats = rig.world.resource::<StubStats>();
    (
        flows,
        (
            stats.transient_batches_kept,
            stats.transients_adopt_redelivered,
        ),
    )
}

/// ★ G-END-AGAIN, THE DESTINATION'S PART (limit (d) of 2c's rules and its cure, E-3 again; the track's decision under
/// PH30; the step 1 plan's §3.63; ★ ADDED, written before its run). A hand-over B from System 8 moves no thing (its
/// batch holds no item). The destination keeps B with the rig's first id, and B's promote ends the keep. The
/// orchestrator loses that proof (it restarts), so its saga asks again with the query. Required, all exact, tick by
/// tick, on both shard kinds with equal readings (HR4):
/// 1. The batch: two acknowledgements of the first id (the adopt's, then the tick's re-drive).
/// 2. The promote of the first id: its proof "ended", and nothing more.
/// 3. The query (the id 0): its proof "no copy" (the keep ended, and no copy of B is here).
/// 4. The batch again (System 8's re-ship after the re-solicit): two acknowledgements of the rig's second id.
/// 5. The promote of the second id: its proof "ended".
/// 6. An empty tick: nothing (no keep of B stays).
/// 7. Two keeps and one batch delivered again are counted.
///
/// Predicted: PASS (the cure is built before this run). The control, the cure off (`keep_again`, the second part of `is_kept` since part 2d, gives no id): FAILS
/// at item 4, because nothing goes out (the row of the batch's step refuses the batch, and no keep names it), so the
/// saga would re-solicit without end.
#[test]
fn g_end_again_a_batch_with_no_item_whose_end_was_lost_is_kept_again_with_a_new_id_on_both_shard_kinds()
 {
    let system = end_again_run(system_kind());
    let planet = end_again_run(planet_kind());
    let empty = TransferId(0xE1);
    let adopted = |n| {
        InterShardFlow::TransferAck(TransferAck::CopyAdopted {
            transfer_id: empty,
            step_id: TRANSIENT_BATCH_STEP,
            adopt: rig_adopt(n),
        })
    };
    let proof = |adopt, outcome| {
        InterShardFlow::TransferAck(TransferAck::PromoteProof {
            transfer_id: empty,
            step_id: TRANSIENT_DROP_STEP,
            adopt,
            outcome,
        })
    };
    assert_eq!(
        system,
        (
            vec![
                vec![adopted(1), adopted(1)],
                vec![proof(rig_adopt(1), CopyOutcome::Ended)],
                vec![proof(0, CopyOutcome::NoCopy)],
                vec![adopted(2), adopted(2)],
                vec![proof(rig_adopt(2), CopyOutcome::Ended)],
                vec![],
            ],
            (2, 1),
        ),
        "E-3 again: the batch with no item is kept again with a new id after its keep ended",
    );
    assert_eq!(
        system, planet,
        "G-IDENTICAL: both shard kinds read the same"
    );
}

/// ★ (jjj)'s end (ruling PH46; the step 1 plan's §3.58): the book's third part counts the batches that wait and the
/// batches that are kept; a resting thing takes only its own stay's grant; and the realm's self-fence clears the third
/// part (it holds no thing, so nothing is lost).
#[test]
fn the_hand_overs_that_move_no_thing_are_counted_and_cleared_by_the_self_fence() {
    let cfg = config();
    let mut owned = OwnedTransients::default();
    let mut stats = StubStats::default();
    let resting = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let stay = TransferId(0x51);
    owned.1.rest(
        resting,
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: transient_pose().universe_tick,
            prev_offset: transient_pose().pos,
            stay,
        },
        vec![],
    );
    let grant = |batch| TransientCrossingGrant {
        subject: DirectoryKey::Entity(resting),
        dest: DEST_NODE,
        to_realm: OTHER_REALM,
        dst_realm_fence: Fence(3),
        batch,
        to_parent: None,
    };
    let own = vd_wire::intershard::transient_batch_id(
        DirectoryKey::Entity(resting),
        cfg.realm,
        Fence(1),
        stay,
    );
    // Another stay's grant: counted, and nothing waits.
    on_transient_crossing_grant(
        grant(TransferId(0x52)),
        cfg.realm,
        Some(Fence(1)),
        &mut owned,
        &mut stats,
    );
    // The resting thing's own grant: its batch with no item waits for the emit.
    on_transient_crossing_grant(
        grant(own),
        cfg.realm,
        Some(Fence(1)),
        &mut owned,
        &mut stats,
    );
    // A batch applied with no item: kept.
    let mut applied = AppliedSteps::default();
    let mut outbox = OutboundBox::default();
    adopt_transient_batch(
        TransferId(0xE1),
        cfg.realm,
        Fence(1),
        vec![],
        &cfg,
        &RealmRegions::default(),
        &PlacementLedger::default(),
        &mut owned,
        &mut applied,
        &mut stats,
        &mut outbox,
    );
    assert_eq!(
        (
            owned.2.waiting(),
            owned.2.kept(),
            stats.transient_grant_other_stay,
            stats.transient_grant_at_rest,
            stats.transient_batches_kept,
            owned.still().get(&resting).map(|t| t.stay),
        ),
        (1, 1, 1, 1, 1, Some(own)),
        "one batch waits, one is kept, and only the own grant moved the resting thing's stay"
    );
    self_fence_drop_transients(&mut owned, &mut stats);
    assert_eq!(
        (owned.2.waiting(), owned.2.kept()),
        (0, 0),
        "the self-fence clears the third part"
    );
}
