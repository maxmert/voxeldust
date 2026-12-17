//! ★ A LATE COPY OF A STEP (slice 2; the step 1 plan's §3.59 item 2, G-LATE-1 to G-LATE-4): a step of a
//! hand-over comes again after the shard dropped its row (a journal that a restart emptied, or a row that a
//! limit dropped). Each test asserts the result that the thing's own state gives (its tier, its stay, its
//! fence), never the row. Example: a crate rests in the galaxy, promoted there by its batch; the same batch
//! comes again one hour later, and the crate must stay where it is.

use super::*;
use vd_wire::intershard::TransientHandoff;

/// G-LATE-1: a loose thing's batch comes again to the destination that promoted it, and the destination has
/// no row for it. The held copy stays held, in its stay; the copy is not adopted again; no `Arriving` copy is
/// left to acknowledge the batch at each tick; the batch is still acknowledged once. ★ CORRECTED by D10 (ruling
/// PH48; the step 1 plan's §3.62 item 8): the late copy of a hand-over that ended here gets no acknowledgement.
#[test]
fn g_late_1_a_batch_again_after_its_row_leaves_the_held_thing_alone() {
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
    // The hand-over: the adopt, then the promote.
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
    // ★ D10: the promote names the waiting copy's adopt id.
    let adopt = waiting_id(&owned, batch);
    on_transient_promote(
        TransientCopy {
            transfer: batch,
            step_id: TRANSIENT_DROP_STEP,
            fence: Fence(5),
            adopt,
        },
        &mut owned,
        &mut applied,
        &mut stats,
        &cfg,
        &mut outbox,
    );
    let _ = decode_flows(&mut outbox);
    let held = (TransientStatus::Held { outbound: None }, batch);
    assert_eq!(
        (owned.0[&entity].status, owned.0[&entity].stay),
        held,
        "precondition: the crate rests here, held in the stay that the batch began"
    );

    // The row is gone (a restart emptied the journal, or a limit dropped the row), and the batch comes again.
    let mut applied = AppliedSteps::default();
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
    let arriving = owned
        .0
        .values()
        .filter(|t| matches!(t.status, TransientStatus::Arriving { .. }))
        .count();
    assert_eq!(
        (
            owned.0[&entity].status,
            owned.0[&entity].stay,
            stats.transients_adopted,
            arriving
        ),
        (held.0, held.1, 1, 0),
        "the late copy leaves the held crate alone: no second adopt, no Arriving copy"
    );
    // ★ CORRECTED by D10 (§3.62 item 8): the held copy needs no acknowledgement, and no copy waits.
    assert_eq!(
        decode_flows(&mut outbox),
        vec![],
        "the late copy of an ended hand-over is not acknowledged"
    );

    // D2's end: an acknowledgement of this hand-over that the shard sent before its promote reaches the orchestrator
    // after the saga ended, and the orchestrator answers it with the discard of that copy. ★ CORRECTED by D10's rules
    // (§3.62 item 9): the discard of one copy (B, a) removes only an `Arriving` copy of (B, a); the crate is held, so
    // the discard leaves it alone, ends no kept batch and counts no late copy and no loss.
    on_transient_discard_copy(
        TransientCopy {
            transfer: batch,
            step_id: TRANSIENT_DISCARD_STEP,
            fence: Fence::GENESIS,
            adopt,
        },
        &mut owned,
        &mut applied,
        &mut stats,
    );
    assert_eq!(
        (
            owned.0[&entity].status,
            owned.0[&entity].stay,
            owned.2.kept(),
            stats.transient_late_copies_discarded,
            stats.transients_discarded_source_crash,
            stats.transients_lost_in_handover.values().sum::<u64>(),
        ),
        (held.0, held.1, 0, 0, 0, 0),
        "the discard of the ended hand-over's copy keeps the crate held and counts no late copy and no loss"
    );
}

/// G-COUNT's readers (the census): the journal's rows and the waiting crossings, each counted.
#[test]
fn the_census_readers_count_the_journal_rows_and_the_waiting_crossings() {
    let mut journal = AppliedSteps::default();
    assert_eq!((journal.len(), journal.is_empty()), (0, true));
    let _ = journal.journal_step(TransferId(7), STUB_CROSSING_STEP);
    let _ = journal.journal_step(TransferId(7), STUB_CROSSING_STEP);
    assert_eq!(
        (journal.len(), journal.is_empty()),
        (1, false),
        "a step's copy adds no row"
    );
    let pending = PendingCrossings::default();
    assert_eq!((pending.len(), pending.is_empty()), (0, true));
}

/// The player's dot after a whole hand-over into this shard: the adopt, the crossing (step 8) and the
/// promote (step 10), Owned at `Fence(2)`.
fn promoted_player() -> (Rig, StampedPose) {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    let pose = crossing_pose();
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), pose)]);
    let _ = rig.tick(vec![promote_msg(Fence(2), NodeId(99))]);
    assert_eq!(
        rig.world.resource::<Dots>().0[&SESSION].authority,
        Authority::Owned { fence: Fence(2) },
        "precondition: the player is promoted here"
    );
    (rig, pose)
}

/// G-LATE-2: a player's crossing (step 8) comes again after the promote, and the shard has no row for it. The
/// dot is not moved back to the crossing's pose (a jump back is a seam); the copy is acknowledged.
#[test]
fn g_late_2_a_crossing_again_after_its_row_does_not_move_the_owned_player() {
    let (mut rig, pose) = promoted_player();
    rig.world.insert_resource(AppliedSteps::default());
    let sent = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), pose)]);
    assert_eq!(
        rig.world.resource::<StubStats>().crossings_applied,
        1,
        "the late crossing is not applied a second time to the owned player"
    );
    assert!(
        acked(&sent, TransferId(7)),
        "the late crossing is acknowledged"
    );
}

/// G-LATE-3: a Promote (step 10) comes again from another node, and the shard has the row of step 8 but not the
/// row of step 10. The shard does not stop; the dot stays owned at its fence; the Promote is acknowledged.
#[test]
fn g_late_3_a_promote_again_after_its_row_does_not_stop_the_shard() {
    let (mut rig, _) = promoted_player();
    let mut journal = AppliedSteps::default();
    let _ = journal.journal_step(TransferId(7), STUB_CROSSING_STEP);
    rig.world.insert_resource(journal);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rig.tick(vec![promote_msg(Fence(2), NodeId(99))])
    }))
    .map_err(|_| "the shard panicked");
    let sent = outcome.clone().unwrap_or_default();
    assert_eq!(
        outcome.map(|_| ()),
        Ok(()),
        "a late Promote never stops the shard"
    );
    assert_eq!(
        rig.world.resource::<Dots>().0[&SESSION].authority,
        Authority::Owned { fence: Fence(2) },
        "the dot stays owned at its fence"
    );
    assert!(saga_ack_to_orch(
        &sent,
        TransferControlAck::PromoteAck {
            transfer: TransferId(7)
        }
    ));
}

/// G-LATE-4: a Demote (step 9, which keeps no row) comes again after the player left and came back to this
/// shard at a newer fence. The shard does not stop; the dot stays owned at the newer fence; the Demote is
/// acknowledged.
#[test]
fn g_late_4_a_demote_again_after_the_player_came_back_does_not_stop_the_shard() {
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.set_local_tick(5);
    insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    // The player leaves (the Demote at Fence(2)), then comes back (a re-home here at Fence(3)).
    let _ = rig.tick(vec![demote_msg(SUBJECT, Fence(2))]);
    let _ = rig.tick(vec![re_home_msg(
        Fence(3),
        SHARD,
        DirectoryKey::Entity(SUBJECT),
    )]);
    let back = Authority::Owned { fence: Fence(3) };
    assert_eq!(
        rig.world.resource::<Dots>().0[&SESSION].authority,
        back,
        "precondition: the player came back, owned at the newer fence"
    );
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rig.tick(vec![demote_msg(SUBJECT, Fence(2))])
    }))
    .map_err(|_| "the shard panicked");
    let sent = outcome.clone().unwrap_or_default();
    assert_eq!(
        outcome.map(|_| ()),
        Ok(()),
        "a late Demote never stops the shard"
    );
    assert_eq!(
        rig.world.resource::<Dots>().0[&SESSION].authority,
        back,
        "the dot stays owned at the newer fence"
    );
    assert!(saga_ack_to_orch(
        &sent,
        TransferControlAck::DemoteAck {
            transfer: TransferId(7)
        }
    ));
}

/// ★ G-D1-GHOST (slice 2's D1; the step 1 plan's §3.61; written with the build): a Promote (step 10) comes again from
/// another node after the player left this shard again, and the shard has the row of step 8 but not the row of step 10.
/// The dot is a ghost at the newer fence. The shard does not stop (before D1 the ghost's stale promote panicked); the
/// dot stays a ghost at the newer fence; the Promote is acknowledged. Example: a player came into the galaxy at fence 2
/// and flew on into System 8 at fence 3; a copy of the galaxy's first Promote comes after that.
#[test]
fn g_d1_ghost_a_promote_again_after_the_player_left_again_does_not_stop_the_shard() {
    let (mut rig, _) = promoted_player();
    let _ = rig.tick(vec![demote_msg(SUBJECT, Fence(3))]);
    let left = rig.world.resource::<Dots>().0[&SESSION].authority;
    assert_eq!(
        left.fence(),
        Fence(3),
        "precondition: the player left, a ghost at the newer fence"
    );
    let mut journal = AppliedSteps::default();
    let _ = journal.journal_step(TransferId(7), STUB_CROSSING_STEP);
    rig.world.insert_resource(journal);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rig.tick(vec![promote_msg(Fence(2), NodeId(99))])
    }))
    .map_err(|_| "the shard panicked");
    let sent = outcome.clone().unwrap_or_default();
    assert_eq!(
        outcome.map(|_| ()),
        Ok(()),
        "a late Promote never stops the shard"
    );
    assert_eq!(
        (
            rig.world.resource::<Dots>().0[&SESSION].authority,
            rig.world.resource::<StubStats>().promotes_late,
        ),
        (left, 1),
        "(the dot's authority, the late Promotes counted): the ghost stays at the newer fence"
    );
    assert!(saga_ack_to_orch(
        &sent,
        TransferControlAck::PromoteAck {
            transfer: TransferId(7)
        }
    ));
}

/// The hull that the D1 gates adopt: a ship's exterior key on [`OWN_REALM`]'s own forest.
fn hull_rig() -> (Rig, RealmId, EntityId) {
    let entity = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    let mut rig = Rig::new();
    rig.grant_realm();
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    (rig, RealmId::Ship(entity), entity)
}

/// The hull's exterior bytes: its region row and no spin.
fn hull_bytes(hull: RealmId) -> Vec<u8> {
    vd_wire::intershard::ExteriorState {
        region: region(hull, None, DVec3::ZERO, 20.0),
        spin: DVec3::ZERO,
    }
    .encode()
}

/// The hull's place in [`OWN_REALM`]'s frame where an envelope or a re-home brings it: `x_m` along x, at rest.
fn hull_pose(x_m: f64) -> StampedPose {
    StampedPose::at_rest(config().frame, DVec3::new(x_m, 0.0, 0.0), UniverseTick(98))
}

/// The envelope of a hand-over `transfer` that brings the hull into [`OWN_REALM`] at `fence`, `x_m` along x.
fn hull_envelope(entity: EntityId, transfer: TransferId, fence: Fence, x_m: f64) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: transfer,
            universe_epoch: vd_core::EpochId(1),
            schema_version: vd_wire::intershard::TRANSFER_SCHEMA_VERSION,
            fence,
            step_id: STUB_CROSSING_STEP,
            class: vd_core::entity_kind::DurabilityClass::Durable,
            payload: TransitionPayload::StubCrossing {
                entity,
                from_realm: PARENT_REALM,
                to_realm: OWN_REALM,
                pose: hull_pose(x_m),
                state: hull_bytes(RealmId::Ship(entity)),
            },
        }),
    )
}

/// The Demote of the hand-over `transfer` that takes the hull out of [`OWN_REALM`] at `fence`.
fn hull_demote(entity: EntityId, transfer: TransferId, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer,
            subject: DirectoryKey::Ship(entity),
            new_owner_fence: fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// The place where the realm holds the hull now, in metres along x of its own frame.
fn hull_x_m(rig: &Rig, hull: RealmId) -> f64 {
    rig.world
        .resource::<RealmRegions>()
        .direct_child(OWN_REALM, hull)
        .expect("the hull is this realm's child")
        .center
        .in_parents_frame()
        .delta_m(LatticePos::ORIGIN, config().frame.tier())
        .x
}

/// ★ G-D1-HULL (slice 2's D1; the step 1 plan's §3.61; written with the build): a hull comes into this realm (fence 7),
/// leaves it (fence 8) and comes back (fence 9). A copy of the Demote at fence 8 then comes, and later a copy of the
/// first envelope at fence 7 after the realm's rows left. Neither moves the hull: the late Demote releases nothing (before
/// D1 it released the hull that came back, and no realm held it), and the late envelope does not adopt it again at its
/// old place. Both are acknowledged. Example: a cargo hull flies from the galaxy into System 7, out and back in.
#[test]
fn g_d1_hull_a_late_demote_and_a_late_envelope_leave_the_hull_where_it_is() {
    let (mut rig, hull, entity) = hull_rig();
    let _ = rig.tick(vec![hull_envelope(entity, TransferId(51), Fence(7), 300.0)]);
    let _ = rig.tick(vec![hull_demote(entity, TransferId(52), Fence(8))]);
    let _ = rig.tick(vec![hull_envelope(entity, TransferId(53), Fence(9), 500.0)]);
    let back = hull_x_m(&rig, hull);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.exterior_adopted,
            stats.exterior_released,
            rig.world
                .resource::<ExteriorAuthority>()
                .0
                .get(&hull)
                .copied(),
        ),
        (2, 1, Some(Fence(9))),
        "precondition: the hull came, left and came back at fence 9"
    );

    let sent = rig.tick(vec![hull_demote(entity, TransferId(52), Fence(8))]);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.demotes_late,
            stats.exterior_released,
            rig.world
                .resource::<ExteriorAuthority>()
                .0
                .get(&hull)
                .copied(),
            hull_x_m(&rig, hull) == back,
        ),
        (1, 1, Some(Fence(9)), true),
        "(late Demotes, releases, the lease, the hull at its place): the late Demote releases nothing"
    );
    assert!(
        to_orch(&sent).contains(&InterShardFlow::SagaAck(TransferControlAck::DemoteAck {
            transfer: TransferId(52)
        }))
    );

    rig.world.insert_resource(AppliedSteps::default());
    let sent = rig.tick(vec![hull_envelope(entity, TransferId(51), Fence(7), 300.0)]);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.exterior_envelopes_late,
            stats.exterior_adopted,
            rig.world
                .resource::<ExteriorAuthority>()
                .0
                .get(&hull)
                .copied(),
            hull_x_m(&rig, hull) == back,
        ),
        (1, 2, Some(Fence(9)), true),
        "(late envelopes, adopts, the lease, the hull at its place): the late envelope adopts nothing"
    );
    assert!(acked(&sent, TransferId(51)));
}

/// ★ G-D1-REHOME (slice 2's D1; the step 1 plan's §3.61; written with the build): a re-home (step 16) comes again after
/// its row left, to a shard that holds its thing at the re-home's fence: a player owned there, and a hull held as this
/// realm's child. It is acknowledged only: the player is not landed again, and the hull is not adopted again at the
/// re-home's place. Example: the galaxy's shard died, and System 7 took back a player and a hull at fence 3 and 7.
#[test]
fn g_d1_rehome_a_late_re_home_lands_nothing_again() {
    // The player: it leaves (fence 2) and the re-home brings it back (fence 3); then the row leaves and a copy comes.
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.set_local_tick(5);
    insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    let _ = rig.tick(vec![demote_msg(SUBJECT, Fence(2))]);
    let _ = rig.tick(vec![re_home_msg(
        Fence(3),
        SHARD,
        DirectoryKey::Entity(SUBJECT),
    )]);
    rig.world.insert_resource(AppliedSteps::default());
    let sent = rig.tick(vec![re_home_msg(
        Fence(3),
        SHARD,
        DirectoryKey::Entity(SUBJECT),
    )]);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.re_homes_late,
            stats.re_home_adopted,
            rig.world.resource::<Dots>().0[&SESSION].authority,
        ),
        (1, 1, Authority::Owned { fence: Fence(3) }),
        "(late re-homes, re-homes landed, the player's authority): the player is not landed again"
    );
    assert!(saga_ack_to_orch(
        &sent,
        TransferControlAck::PromoteAck {
            transfer: TransferId(7)
        }
    ));

    // The hull: held as this realm's child at fence 7; a re-home at fence 7 with its bytes comes with no row here.
    let (mut rig, hull, entity) = hull_rig();
    let _ = rig.tick(vec![hull_envelope(entity, TransferId(51), Fence(7), 300.0)]);
    let held = hull_x_m(&rig, hull);
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReHome(ReHomeCmd {
            transfer: TransferId(54),
            universe_epoch: vd_core::EpochId(1),
            subject: DirectoryKey::Ship(entity),
            new_fence: Fence(7),
            step_id: RE_HOME_STEP,
            state: ReHomeState::PoseAndState {
                pose: hull_pose(900.0),
                state: hull_bytes(hull),
            },
            source: NodeId(77),
        }),
    )]);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.re_homes_late,
            stats.exterior_adopted,
            hull_x_m(&rig, hull) == held,
        ),
        (1, 1, true),
        "(late re-homes, adopts, the hull at its place): the hull is not adopted again at the re-home's place"
    );
    assert!(saga_ack_to_orch(
        &sent,
        TransferControlAck::PromoteAck {
            transfer: TransferId(54)
        }
    ));
}

/// ★ G-D1-ITEM (slice 2's D1; the step 1 plan's §3.61; written with the build): an item of a loose batch lands only where
/// this shard holds no copy of its thing, or a moving copy that gives way — a `Departing` copy of another stay (the thing
/// came back before its old source retired the copy) or the source's own copy in this batch (the hand-over's two realms
/// share this shard). A copy at rest, a counted copy, an `Arriving` copy, and a `Departing` copy whose stay this batch
/// began refuse it. Example: a crate rests in the galaxy; a batch that carries it again lands nothing.
#[test]
fn g_d1_item_an_item_lands_only_where_no_copy_holds_the_thing() {
    let batch = TransferId(0xB1);
    let other = TransferId(0xB2);
    let entity = EntityId::pack(EntityKind::Debris, 1, 7, 0);
    let copy = |status: TransientStatus, stay: TransferId| Transient {
        pose: transient_pose(),
        anchor_fence: Fence(5),
        status,
        prev_offset: transient_pose().pos,
        stay,
    };
    let moving = |status: TransientStatus, stay: TransferId| {
        let mut owned = OwnedTransients::default();
        owned.0.insert(entity, copy(status, stay));
        item_may_land(&owned, entity, batch)
    };
    let mut at_rest = OwnedTransients::default();
    at_rest.1.rest(
        entity,
        copy(TransientStatus::Held { outbound: None }, other),
        vec![],
    );
    let crossing = TransientStatus::Crossing {
        dest: NodeId(99),
        to_realm: OWN_REALM,
        dst_realm_fence: Fence(6),
        batch: other,
        to_parent: None,
    };
    assert_eq!(
        [
            item_may_land(&OwnedTransients::default(), entity, batch),
            item_may_land(&at_rest, entity, batch),
            moving(TransientStatus::Departing { batch: other }, other),
            moving(TransientStatus::Departing { batch: other }, batch),
            moving(
                TransientStatus::Held {
                    outbound: Some(batch)
                },
                other
            ),
            moving(
                TransientStatus::Held {
                    outbound: Some(other)
                },
                other
            ),
            moving(TransientStatus::Held { outbound: None }, other),
            moving(crossing, other),
            moving(
                TransientStatus::Arriving {
                    batch: other,
                    adopt: 1
                },
                other
            ),
        ],
        [true, false, true, false, true, false, false, false, false],
        "(no copy, at rest, Departing of another stay, Departing of this stay, the source's own copy in this batch, \
         Held in another batch, Held, Crossing, Arriving): which copy lets the item land"
    );
}

/// ★ G-LATE-7 (the late double; added after the 2a runs on a review's finding): a loose thing's batch AND its
/// promote come again to a shard that has no row for them, after the thing left that shard in its next hand-over.
/// The shard must not hold the thing again: it is held in the realm it went to. Example: a crate rested in the
/// galaxy (batch B1 from System 7), then flew on into System 8 (batch B2); the galaxy restarted or its limit
/// dropped B1's rows; a late copy of B1's batch and a late copy of B1's promote come; the crate must stay only in
/// System 8. No local state tells this case from a first hand-over: the thing is unknown here in both. So D1–D3 do
/// not cure it, and the test stays red until a cure that needs new data (an SL6 question to the owner).
///
/// ★ D10 IS THAT CURE (ruling PH48's SL6 word; the step 1 plan's §3.62 items 2.4 and 9). The late batch's copy takes
/// a new adopt id (a2), and the late promote names the first adopt's id (a1). So the promote of a1 promotes nothing
/// and proves nothing, and the copy of a2 waits uncounted until the discard of that copy (the orchestrator's answer
/// to its acknowledgement with no live saga, D2) removes it. ★ CORRECTED with D10: the test asserts that the late
/// copy is not promoted (it stays `Arriving`), in place of "no copy here".
#[test]
fn g_late_7_a_late_batch_and_a_late_promote_never_hold_a_thing_that_left() {
    let first = TransferId(0xB1);
    let next = TransferId(0xB2);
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
    // B1: the crate comes here and rests.
    adopt_transient_batch(
        first,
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
    // ★ D10: the promote names the first adopt's id (a1); its late copy names the same id.
    let promote = TransientCopy {
        transfer: first,
        step_id: TRANSIENT_DROP_STEP,
        fence: Fence(5),
        adopt: waiting_id(&owned, first),
    };
    on_transient_promote(
        promote,
        &mut owned,
        &mut applied,
        &mut stats,
        &cfg,
        &mut outbox,
    );
    // B2: the crate leaves (the emit marks it sent; the release; the retire after the next realm's promote).
    owned.0.get_mut(&entity).expect("held here").status = TransientStatus::Held {
        outbound: Some(next),
    };
    on_transient_release(
        TransientHandoff {
            transfer: next,
            step_id: TRANSIENT_RELEASE_STEP,
            fence: Fence(6),
        },
        &mut owned,
        &mut applied,
        &mut stats,
        &cfg,
        &mut outbox,
    );
    on_release_complete(
        TransientHandoff {
            transfer: next,
            step_id: TRANSIENT_COMPLETE_STEP,
            fence: Fence(6),
        },
        &mut owned,
        &mut stats,
        &cfg,
        &mut outbox,
    );
    let _ = decode_flows(&mut outbox);
    assert_eq!(
        owned.0.get(&entity).map(|t| t.status),
        None,
        "precondition: the crate left this shard"
    );

    // The rows are gone (a restart, or the limit), and the two late copies come: the batch, then the promote.
    let mut applied = AppliedSteps::default();
    adopt_transient_batch(
        first,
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
    // ★ D10: the late batch's copy takes an id of this life that differs from a1.
    let late = waiting_id(&owned, first);
    on_transient_promote(
        promote,
        &mut owned,
        &mut applied,
        &mut stats,
        &cfg,
        &mut outbox,
    );
    assert_eq!(
        (
            owned.0.get(&entity).map(|t| t.status),
            stats.transients_promoted,
            late == promote.adopt,
            decode_flows(&mut outbox),
        ),
        (
            Some(TransientStatus::Arriving {
                batch: first,
                adopt: late
            }),
            1,
            false,
            vec![(
                ORCH,
                InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                    transfer_id: first,
                    step_id: TRANSIENT_BATCH_STEP,
                    adopt: late,
                })
            )],
        ),
        "(the crate's copy here, the promotes counted, the two ids equal, the flows): the late promote promotes \
         nothing and proves nothing"
    );
    // ★ ADDED with D10's rules (§3.62 items 2.4 and 9): the late promote is counted as one that found only another
    // id's copy, and the orchestrator answers the late copy's acknowledgement (no live saga) with the discard of that
    // copy. The shard removes it and counts a late copy, never a loss: the crate is held only in System 8.
    on_transient_discard_copy(
        TransientCopy {
            transfer: first,
            step_id: TRANSIENT_DISCARD_STEP,
            fence: Fence::GENESIS,
            adopt: late,
        },
        &mut owned,
        &mut applied,
        &mut stats,
    );
    assert_eq!(
        (
            owned.0.get(&entity).map(|t| t.status),
            stats.transient_promote_other_copy,
            stats.transient_late_copies_discarded,
            stats.transients_lost_in_handover.values().sum::<u64>(),
        ),
        (None, 1, 1, 0),
        "(the crate's copy here, the promotes of another id, the late copies, the losses): the discard of the late \
         copy leaves the crate nowhere here"
    );
}

/// The row's life that D3 proposes (§3.59: 256 ticks, about 5 s at 50 Hz). The build reads it from the transfer
/// tuning.
const W_PROPOSED: u64 = 256;

/// ★ G-LATE-8 (the durable twin of a late copy; added after the 2a runs on a review's finding): a player's crossing
/// (step 8) comes to a shard that has no dot for the player (the player left, or never came). The shard buffers it
/// to wait for the dot's adopt. With no adopt, the crossing must not wait for ever: a real crossing that waits is
/// sent again by its saga, so the wait needs no longer life than a row. Example: a player crossed from System 7 into
/// the galaxy and on into System 8; a late copy of the first crossing comes to the galaxy; the galaxy must not keep
/// it after W ticks.
#[test]
fn g_late_8_a_crossing_with_no_dot_does_not_wait_for_ever() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), crossing_pose())]);
    let waiting = rig.world.resource::<PendingCrossings>().len();
    for _ in 0..=W_PROPOSED {
        let _ = rig.tick(vec![]);
    }
    assert_eq!(
        (waiting, rig.world.resource::<PendingCrossings>().len()),
        (1, 0),
        "(the crossings that wait after the late copy, and W ticks later)"
    );
}
