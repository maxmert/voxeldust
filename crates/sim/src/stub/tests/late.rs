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
        (&regions, &placements),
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
    let arriving = owned.0.every_in_tier(HandOverTier::Arriving).count();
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
    // ★ CORRECTED by D10 (§3.62 item 8): the held copy needs no acknowledgement, and no copy waits. ★ RESTATED (F8-16c;
    // ruling PH83; the step 1 plan's §3.125, rule B-9): the shard says that the hand-over ended here (it said nothing).
    let ended_here = InterShardFlow::TransferAck(TransferAck::PromoteProof {
        transfer_id: batch,
        step_id: TRANSIENT_DROP_STEP,
        adopt: 0,
        outcome: CopyOutcome::Promoted,
    });
    assert_eq!(
        decode_flows(&mut outbox),
        vec![(cfg.orchestrator, ended_here)],
        "the late copy of an ended hand-over is not acknowledged: the shard proves the promote"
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
/// acknowledged. ★ CORRECTED by slice 2's part 2d: the re-home brings the head that its commit sends.
#[test]
fn g_late_4_a_demote_again_after_the_player_came_back_does_not_stop_the_shard() {
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.set_local_tick(5);
    insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    // The player leaves (the Demote at Fence(2)), then comes back (a re-home here at Fence(3)).
    let _ = rig.tick(vec![demote_msg(SUBJECT, Fence(2))]);
    let _ = rig.tick(re_home_and_head(
        Fence(3),
        SHARD,
        DirectoryKey::Entity(SUBJECT),
    ));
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

/// What ★ G-DEMOTE-FIRST reads at one shard kind (F6-1; ruling PH55; the step 1 plan's §3.86 item 4).
#[derive(Clone, Debug, PartialEq, Eq)]
struct DemoteFirstReading {
    /// The fence of the player's copy at the end.
    fence: Fence,
    /// Whether the copy simulated at any tick.
    simulated: bool,
    /// Whether the shard held a hold as the player's source at any tick (a hold makes a ghost emit, and makes the realm
    /// speak for the player).
    held: bool,
    /// (promotes late, copies fenced by a demote, demotes late).
    counts: (u64, u64, u64),
    /// (crossings applied, crossings late).
    crossings: (u64, u64),
    /// (the DemoteAck of the hand-over that demotes, the PromoteAck of the hand-over with id 7).
    acks: (bool, bool),
}

/// The order to demote `entity` at `new_owner_fence` in the hand-over `transfer`. Example: G-DEMOTE-FIRST's true source
/// gets the order of the hand-over with id 8, after the player came in by the hand-over with id 7.
fn demote_in(transfer: TransferId, entity: EntityId, new_owner_fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer,
            subject: DirectoryKey::Entity(entity),
            new_owner_fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// The authority of the player's copy at the rig's shard, where a copy is here.
fn subject_copy(rig: &Rig) -> Option<Authority> {
    rig.world
        .resource::<Dots>()
        .0
        .values()
        .find(|d| d.entity == SUBJECT)
        .map(|d| d.authority)
}

/// G-DEMOTE-FIRST's run at a shard of the kind `kind`: each of `messages` in a tick of its own; `demoted` is the id of
/// the hand-over whose order to demote comes. ★ CORRECTED after the third run, before the controls (the step 1 plan's
/// §3.86 item 4): the hand-over hold is armed as the shipped configuration arms it (the unit rig's configuration
/// disarms it, so no hold could open), and the copy is found by its thing (a re-home's copy has a key of its own).
fn demote_first_run(
    kind: NodeKind,
    demoted: TransferId,
    messages: Vec<Inbound>,
) -> DemoteFirstReading {
    let armed = StubConfig {
        handoff_hold_ttl_ticks: 1_000,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(armed, kind);
    rig.grant_realm();
    let (mut simulated, mut held, mut sent) = (false, false, Vec::new());
    for message in messages {
        sent.extend(rig.tick(vec![message]));
        simulated |= subject_copy(&rig).is_some_and(|authority| authority.simulates());
        held |= rig
            .world
            .resource::<HandoffHolds>()
            .0
            .contains_key(&(SUBJECT, HoldRole::Source));
    }
    let stats = rig.world.resource::<StubStats>();
    DemoteFirstReading {
        fence: subject_copy(&rig)
            .expect("a copy of the player is here at the end")
            .fence(),
        simulated,
        held,
        counts: (
            stats.promotes_late,
            stats.ghosts_fenced_by_demote,
            stats.demotes_late,
        ),
        crossings: (stats.crossings_applied, stats.crossings_late),
        acks: (
            saga_ack_to_orch(&sent, TransferControlAck::DemoteAck { transfer: demoted }),
            saga_ack_to_orch(
                &sent,
                TransferControlAck::PromoteAck {
                    transfer: TransferId(7),
                },
            ),
        ),
    }
}

/// ★ G-DEMOTE-FIRST (F6-1, the shard's guard; ruling PH55; the step 1 plan's §3.86 item 4, as its corrections after the
/// red run and after the build's first and second runs state it; written before its run). The galaxy's shard holds a
/// player's arrival that it never promoted, and the order to demote at fence 3 (a re-home took the player back to
/// System 7) comes before the held messages of the first hand-over at fence 2. The test fabric does not keep the order of
/// two held messages on one lane, so the guard must not need it. Two orders, each on a star system's and a planet's shard
/// kind with equal readings (HR4):
/// - (a) THE GRANTED ARRIVAL: the grant and the crossing came; then the order to demote at fence 3, the promote at fence
///   2 and a copy of the crossing. The copy keeps its crossing's row, so the copy of the crossing is a redelivery.
/// - (b) THE ARRIVAL BEFORE ITS GRANT: the crossing waits for the grant; then the order to demote at fence 3, the grant
///   at fence 2 and the promote at fence 2. The crossing that the grant drains is late.
///
/// Required in each order: the copy holds fence 3 at the end and never simulates; the shard never holds a hold as the
/// player's source (★ ADDED after the build's second run: a hold made the galaxy draw a ghost of the player at its
/// centre, where an arrival is made, for 55 ticks); one promote late and one copy fenced, no demote late; one crossing
/// applied and none late in (a), none applied and one late in (b); the DemoteAck and the PromoteAck sent.
///
/// Predicted: PASS on the build. The controls: with the guard off, the copy simulates at fence 2 in both orders; with the
/// arrival's finder off, it simulates in (b) only; with a hold for a fenced copy, `held` is true in both orders.
///
/// ★ CORRECTED after the third run, before the controls (the step 1 plan's §3.86 item 4, the third correction; written
/// before its run): the hold is armed in every case (it was disarmed, so the hold's clause could not fail), and four cases
/// are ADDED:
/// - (c) A REPEATED ORDER BEFORE THE GRANT: order (b) with the order to demote twice (the saga sends it again at each
///   re-drive). Required as in (b).
/// - (d) THE TRANSPORT'S ORDER (one lane keeps its order): the grant, the crossing and the promote at fence 2, then the
///   order at fence 3. Required: the copy simulates before the order, then holds fence 3; no hold; no promote late, no
///   copy fenced, no order late; one crossing applied; both acknowledgements.
/// - (e) A RE-HOME'S REPLACED TARGET: a re-home at fence 2 and its head place the player here, then a second re-home's
///   order at fence 3. Required as in (d), with no crossing.
/// - (f) THE TRUE SOURCE: the player came here by the hand-over with id 7 at fence 2 and leaves by the hand-over with id 8
///   at fence 3. Required as in (d), but the hold opens (the anti-vacuity of the hold's clause).
///
/// Predicted before the third cure: (a), (b) and (f) PASS, (c), (d) and (e) FAIL by the hold. After it: every case PASS.
#[test]
fn g_demote_first_a_demote_before_a_held_promote_fences_the_copy() {
    let pose = crossing_pose();
    let granted = || {
        vec![
            open_input_slot(SESSION, GATEWAY, 5),
            adopted_head(Fence(2)),
            crossing_msg(TransferId(7), Fence(2), pose),
            demote_msg(SUBJECT, Fence(3)),
            promote_msg(Fence(2), NodeId(99)),
            crossing_msg(TransferId(7), Fence(2), pose),
        ]
    };
    let before_grant = || {
        vec![
            open_input_slot(SESSION, GATEWAY, 5),
            crossing_msg(TransferId(7), Fence(2), pose),
            demote_msg(SUBJECT, Fence(3)),
            adopted_head(Fence(2)),
            promote_msg(Fence(2), NodeId(99)),
        ]
    };
    let repeated = || {
        vec![
            open_input_slot(SESSION, GATEWAY, 5),
            crossing_msg(TransferId(7), Fence(2), pose),
            demote_msg(SUBJECT, Fence(3)),
            demote_msg(SUBJECT, Fence(3)),
            adopted_head(Fence(2)),
            promote_msg(Fence(2), NodeId(99)),
        ]
    };
    let transport = || {
        vec![
            open_input_slot(SESSION, GATEWAY, 5),
            adopted_head(Fence(2)),
            crossing_msg(TransferId(7), Fence(2), pose),
            promote_msg(Fence(2), NodeId(99)),
            demote_msg(SUBJECT, Fence(3)),
        ]
    };
    let replaced = || {
        vec![
            re_home_msg(Fence(2), NodeId(99), DirectoryKey::Entity(SUBJECT)),
            head(DirectoryKey::Entity(SUBJECT), SHARD, Fence(2)),
            demote_msg(SUBJECT, Fence(3)),
        ]
    };
    let true_source = || {
        vec![
            open_input_slot(SESSION, GATEWAY, 5),
            adopted_head(Fence(2)),
            crossing_msg(TransferId(7), Fence(2), pose),
            promote_msg(Fence(2), NodeId(99)),
            demote_in(TransferId(8), SUBJECT, Fence(3)),
        ]
    };
    let fenced = |crossings| DemoteFirstReading {
        fence: Fence(3),
        simulated: false,
        held: false,
        counts: (1, 1, 0),
        crossings,
        acks: (true, true),
    };
    let demoted = |held, crossings| DemoteFirstReading {
        fence: Fence(3),
        simulated: true,
        held,
        counts: (0, 0, 0),
        crossings,
        acks: (true, true),
    };
    let readings = [system_kind(), planet_kind()].map(|kind| {
        [
            demote_first_run(kind, TransferId(7), granted()),
            demote_first_run(kind, TransferId(7), before_grant()),
            demote_first_run(kind, TransferId(7), repeated()),
            demote_first_run(kind, TransferId(7), transport()),
            demote_first_run(kind, TransferId(7), replaced()),
            demote_first_run(kind, TransferId(8), true_source()),
        ]
    });
    let required = [
        fenced((1, 0)),
        fenced((0, 1)),
        fenced((0, 1)),
        demoted(false, (1, 0)),
        demoted(false, (0, 0)),
        demoted(true, (1, 0)),
    ];
    assert_eq!(
        readings,
        [required.clone(), required],
        "(a star system's shard kind, a planet's shard kind) x (a) the granted arrival and (b) the arrival before its \
         grant take fence 3, and the promote at fence 2 is late; (c) a repeated order opens no hold; (d) a copy that the \
         hand-over promoted here and (e) a copy that a re-home placed here open no hold; (f) the true source holds"
    );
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
pub(super) fn hull_bytes(hull: RealmId) -> Vec<u8> {
    vd_wire::intershard::ExteriorState {
        region: region(hull, None, DVec3::ZERO, 20.0),
        spin: DVec3::ZERO,
    }
    .encode()
}

/// The hull's place in [`OWN_REALM`]'s frame where an envelope or a re-home brings it: `x_m` along x, at rest.
pub(super) fn hull_pose(x_m: f64) -> StampedPose {
    StampedPose::at_rest(config().frame, DVec3::new(x_m, 0.0, 0.0), UniverseTick(98))
}

/// The envelope of a hand-over `transfer` that brings the hull into [`OWN_REALM`] at `fence`, `x_m` along x.
pub(super) fn hull_envelope(
    entity: EntityId,
    transfer: TransferId,
    fence: Fence,
    x_m: f64,
) -> Inbound {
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
pub(super) fn hull_demote(entity: EntityId, transfer: TransferId, fence: Fence) -> Inbound {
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
pub(super) fn hull_x_m(rig: &Rig, hull: RealmId) -> f64 {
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
/// ★ CORRECTED by slice 2's part 2d: each envelope that lands the hull brings the head that its commit sends. The late
/// envelope needs none: D1 answers it before the wait.
#[test]
fn g_d1_hull_a_late_demote_and_a_late_envelope_leave_the_hull_where_it_is() {
    let (mut rig, hull, entity) = hull_rig();
    let named = |fence: Fence| head(DirectoryKey::Ship(entity), SHARD, fence);
    let _ = rig.tick(vec![
        hull_envelope(entity, TransferId(51), Fence(7), 300.0),
        named(Fence(7)),
    ]);
    let _ = rig.tick(vec![hull_demote(entity, TransferId(52), Fence(8))]);
    let _ = rig.tick(vec![
        hull_envelope(entity, TransferId(53), Fence(9), 500.0),
        named(Fence(9)),
    ]);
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
/// ★ CORRECTED by slice 2's part 2d: the player's first re-home and the hull's envelope bring the head that their
/// commits send. The late re-homes need none: D1 answers them before the wait.
#[test]
fn g_d1_rehome_a_late_re_home_lands_nothing_again() {
    // The player: it leaves (fence 2) and the re-home brings it back (fence 3); then the row leaves and a copy comes.
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.set_local_tick(5);
    insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    let _ = rig.tick(vec![demote_msg(SUBJECT, Fence(2))]);
    let _ = rig.tick(re_home_and_head(
        Fence(3),
        SHARD,
        DirectoryKey::Entity(SUBJECT),
    ));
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
    let _ = rig.tick(vec![
        hull_envelope(entity, TransferId(51), Fence(7), 300.0),
        head(DirectoryKey::Ship(entity), SHARD, Fence(7)),
    ]);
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
        prev_at: transient_pose().universe_tick,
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
        (&regions, &placements),
        &mut outbox,
    );
    // B2: the crate leaves (the emit marks it sent; the release; the retire after the next realm's promote).
    owned.0.set_status(
        entity,
        TransientStatus::Held {
            outbound: Some(next),
        },
    );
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
        (&regions, &placements),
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

/// What G-LATE-8 reads of one shard: the first local tick after which no crossing waits (`None`: one still waits after
/// tick 400), and the counts (buffered, refused as older, waited out).
type WaitingCrossing = (Option<u64>, (u64, u64, u64));

/// The player's crossing of the hand-over `transfer` at `fence`.
fn players_crossing((transfer, fence): (TransferId, Fence)) -> Inbound {
    crossing_msg(transfer, fence, crossing_pose())
}

/// The player's newer crossing in G-LATE-8: the hand-over 7 at fence 2.
const NEWER: (TransferId, Fence) = (TransferId(7), Fence(2));

/// The player's older crossing in G-LATE-8: the hand-over 6 at fence 1.
const OLDER: (TransferId, Fence) = (TransferId(6), Fence(1));

/// G-LATE-8's run on the shard kind `kind`: the newer crossing comes at the local tick 10, the shard has no dot for the
/// player, the crossing `then` (or none) comes at tick 100, and the shard ticks on to tick 400.
fn waiting_crossing_run(kind: NodeKind, then: Option<(TransferId, Fence)>) -> WaitingCrossing {
    let mut rig = rig_with_rows_life(kind);
    rig.set_local_tick(COMES_AT);
    let _ = rig.tick(vec![players_crossing(NEWER)]);
    let gone = (COMES_AT + 1..=400).find(|tick| {
        rig.set_local_tick(*tick);
        let comes = then.filter(|_| *tick == 100).map(players_crossing);
        let _ = rig.tick(comes.into_iter().collect());
        rig.world.resource::<PendingCrossings>().is_empty()
    });
    let stats = rig.world.resource::<StubStats>();
    (
        gone,
        (
            stats.crossings_buffered,
            stats.crossings_stale,
            stats.crossings_waited_out,
        ),
    )
}

/// ★ G-LATE-8 (the durable twin of a late copy; added after the 2a runs on a review's finding): a player's crossing
/// (step 8) comes to a shard that has no dot for the player (the player left, or never came). The shard buffers it
/// to wait for the dot's adopt. With no adopt, the crossing must not wait for ever: a real crossing that waits is
/// sent again by its saga, so the wait needs no longer life than a row. Example: a player crossed from System 7 into
/// the galaxy and on into System 8; a late copy of the first crossing comes to the galaxy; the galaxy must not keep
/// it after W ticks.
///
/// ★ CORRECTED before its run on the rows' life (the step 1 plan's §3.68 items 4 and 10): its rig stated no W (0,
/// disarmed) and its local tick did not move, so it could not pass after the build. The rig now states W = 256 and
/// moves the local tick; the crossing comes at tick 10. Required, all exact, on a star system's and a planet's shard
/// kind (HR4):
/// - (a) with nothing more: it waits after tick 265 and is gone after tick 266, counted once as waited out;
/// - (b) the same crossing again at tick 100 keeps the wait and its start: gone after tick 266, buffered once;
/// - (c) an older crossing at tick 100 does not take its place: refused, counted; gone after tick 266;
/// - (d) a newer crossing at tick 100 takes its place (the one that waited is counted as refused, as a placing step
///   is), and its own wait starts: gone after tick 356, two buffered.
///
/// Predicted on today's code: each FAILS (no crossing ever leaves; the older one takes the place and is not counted).
#[test]
fn g_late_8_a_crossing_with_no_dot_does_not_wait_for_ever() {
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            [
                ("a", waiting_crossing_run(kind, None)),
                ("b", waiting_crossing_run(kind, Some(NEWER))),
                ("c", waiting_crossing_run(kind, Some(OLDER))),
                (
                    "d",
                    waiting_crossing_run(kind, Some((TransferId(8), Fence(3))))
                ),
            ],
            [
                ("a", (Some(266), (1, 0, 1))),
                ("b", (Some(266), (1, 0, 1))),
                ("c", (Some(266), (1, 1, 1))),
                ("d", (Some(356), (2, 1, 1))),
            ],
            "{kind:?}: (the first tick with no waiting crossing, (buffered, refused as older, waited out))"
        );
    }
}

/// G-LATE-8's landing run on the shard kind `kind`: the newer crossing comes at tick 10, the older one at tick 20; then
/// the player's input slot opens, and the player's head names this shard at the newer crossing's fence. Returns whether
/// the shard acknowledged the newer crossing and the older one, and how many crossings it applied.
fn landing_after_an_older_crossing(kind: NodeKind) -> (bool, bool, u64) {
    let mut rig = rig_with_rows_life(kind);
    let mut sent = Vec::new();
    for (tick, comes) in [
        (COMES_AT, players_crossing(NEWER)),
        (20, players_crossing(OLDER)),
        (21, open_input_slot(SESSION, GATEWAY, 5)),
        (22, adopted_head(NEWER.1)),
    ] {
        rig.set_local_tick(tick);
        sent.extend(rig.tick(vec![comes]));
    }
    (
        acked(&sent, NEWER.0),
        acked(&sent, OLDER.0),
        rig.world.resource::<StubStats>().crossings_applied,
    )
}

/// ★ G-LATE-8, THE LANDING (the step 1 plan's §3.68 item 4; written before its run): a late copy of an older crossing never
/// takes the place of the newer crossing that waits. Required, exact, on a star system's and a planet's shard kind
/// (HR4): the player lands by the newer crossing, which is acknowledged; the older one is not; one crossing applied.
///
/// Example: a player went from System 7 into the galaxy and back, and leaves System 7 again. The galaxy holds the new
/// crossing until the player's head comes, and a late copy of the first crossing comes in that time. The player must
/// land in the galaxy where the new crossing says.
///
/// Predicted on today's code: FAILS (the older crossing takes the place, and the adopt then refuses it as stale, so no
/// crossing lands until the saga sends its crossing again).
#[test]
fn g_late_8_an_older_crossing_never_takes_the_place_of_a_waiting_newer_one() {
    assert_eq!(
        [
            landing_after_an_older_crossing(system_kind()),
            landing_after_an_older_crossing(planet_kind())
        ],
        [(true, false, 1); 2],
        "(the newer crossing acknowledged, the older one acknowledged, the crossings applied)"
    );
}

/// G-LATE-FLUSH's hull (slice 2's part 2d; the step 1 plan's §3.68 item 12): a realm holds it, and its pilot pushes it at
/// each tick.
struct PushedHull {
    rig: Rig,
    hull: RealmId,
    entity: EntityId,
}

impl PushedHull {
    /// The hull at its berth, at rest, in a realm of the shard kind `kind` with the config `cfg`.
    fn new(kind: NodeKind, cfg: StubConfig) -> PushedHull {
        let entity = EntityId::pack(EntityKind::Ship, 1, 1, 0);
        let hull = RealmId::Ship(entity);
        let mut rig = Rig::with_config_and_kind(cfg, kind);
        rig.grant_realm();
        super::containment::plant_escape_regions_with_hull(&mut rig, hull);
        rig.world
            .resource_mut::<ExteriorAuthority>()
            .0
            .insert(hull, Fence(5));
        super::containment::drive_hull(&mut rig, hull, DVec3::ZERO, DVec3::ZERO);
        let mut pushed = PushedHull { rig, hull, entity };
        pushed.tick(vec![]);
        pushed
    }

    /// One tick: the clocks move on, the pilot states a push of 10 m/s² along x, and `inbound` comes.
    fn tick(&mut self, inbound: Vec<Inbound>) {
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        clock.local_tick.0 += 1;
        clock.universe_tick.0 += 1;
        let now = clock.universe_tick;
        let mut book = self
            .rig
            .world
            .resource_mut::<crate::stub::authored::MovingChildren>();
        let held = book
            .integrator_mut()
            .0
            .get_mut(&self.hull)
            .expect("the realm holds the hull awake");
        held.drive = ([10_000_000, 0, 0], [0; 3]);
        held.drive_at = (Fence::GENESIS, now);
        let _ = self.rig.tick(inbound);
    }

    /// The hull's speed along x, m/s.
    fn speed_mps(&self) -> f64 {
        self.rig
            .world
            .resource::<crate::stub::authored::MovingChildren>()
            .motion_of(self.hull)
            .expect("the realm holds the hull")
            .vel_mps()
            .x
    }

    /// Whether the hull answers its pilot: the push of one more tick changes its speed.
    fn answers(&mut self) -> bool {
        let before = self.speed_mps();
        self.tick(vec![]);
        self.speed_mps() != before
    }

    /// The hull stands 4 km outside its realm's edge, and the realm asks for its crossing: the hand-over in flight.
    fn leaves(&mut self) -> TransferId {
        super::containment::drive_hull(
            &mut self.rig,
            self.hull,
            DVec3::new(4500.0, 0.0, 0.0),
            DVec3::ZERO,
        );
        self.tick(vec![]);
        *self
            .rig
            .world
            .resource::<RequestInFlight>()
            .0
            .get(&self.entity)
            .expect("the realm asked for the hull's crossing")
    }

    /// The orchestrator's flush of the hull for the hand-over `transfer`.
    fn flush_of(&self, transfer: TransferId) -> Inbound {
        let flush = InterShardFlow::FlushSource(FlushSource {
            transfer,
            subject: DirectoryKey::Ship(self.entity),
            step_id: FLUSH_SOURCE_STEP,
            to_realm: PARENT_REALM,
            to_parent: None,
        });
        wire_msg(ORCH, MsgClass::Saga, &flush)
    }

    /// The flush of the hull for the hand-over `transfer` comes.
    fn flushed(&mut self, transfer: TransferId) {
        let flush = self.flush_of(transfer);
        self.tick(vec![flush]);
    }

    /// The abort of the hull's hand-over `transfer` comes.
    fn aborted(&mut self, transfer: TransferId) {
        let abort = InterShardFlow::CrossingAborted(CrossingAborted {
            subject: DirectoryKey::Ship(self.entity),
            transfer,
        });
        self.tick(vec![wire_msg(ORCH, MsgClass::Saga, &abort)]);
    }

    fn stats(&self) -> &StubStats {
        self.rig.world.resource::<StubStats>()
    }
}

/// An older hand-over of the hull: it ended before the test starts.
const ENDED: TransferId = TransferId(40);

/// ★ G-LATE-FLUSH (a) (slice 2's part 2d; the step 1 plan's §3.68 items 10 and 12): a realm holds a hull, and a copy of
/// an older hand-over's flush comes. The hull still answers its pilot; the late flush is counted. ★ RESTATED (F8-16c, rule
/// B-10, named before its run): no place goes out, and the flush is refused at once; before, the place went out as for
/// each flush. Both shard kinds (HR4).
///
/// Example: a hull flew from the galaxy into System 7 and back into the galaxy, and now it leaves the galaxy again. A copy
/// of the galaxy's first flush comes one minute later. The pilot pushes the stick, and the hull must answer.
///
/// Predicted on the code before item 12: FAILS (the flush holds the hull, and nothing ends that hold). ★ CORRECTED BY F6-3
/// (the step 1 plan's §3.86 item 6; FAILED AS WRITTEN, of the class named before the run): the hull stood inside its realm,
/// so the flush is answered as not true and nothing ships; the place goes out only where the departure is true, so the
/// hull stands past its realm's edge, with its own crossing in flight (`leaves`).
#[test]
fn g_late_flush_a_a_flush_of_an_ended_hand_over_leaves_the_hulls_engine_on() {
    for kind in [system_kind(), planet_kind()] {
        let mut hull = PushedHull::new(kind, config());
        let _in_flight = hull.leaves();
        let before = hull.answers();
        hull.flushed(ENDED);
        let after = hull.answers();
        assert_eq!(
            (
                before,
                after,
                hull.stats().exterior_flushed,
                hull.stats().flushes_late,
                hull.stats().flush_not_true_answered,
            ),
            (true, true, 0, 1, 1),
            "{kind:?}: (the hull answers before the flush, and after it, the places sent, the late flushes, the refusals)"
        );
    }
}

/// ★ G-LATE-FLUSH (b): the flush of the crossing in flight holds the hull, as before item 12: the place that went out stays
/// true, because the hull coasts. Both shard kinds (HR4). Predicted on the code before item 12: PASSES.
#[test]
fn g_late_flush_b_the_flush_of_the_crossing_in_flight_holds_the_hull() {
    for kind in [system_kind(), planet_kind()] {
        let mut hull = PushedHull::new(kind, config());
        let crossing = hull.leaves();
        let before = hull.answers();
        hull.flushed(crossing);
        let after = hull.answers();
        assert_eq!(
            (
                before,
                after,
                hull.stats().exterior_flushed,
                hull.stats().flushes_late
            ),
            (true, false, 1, 0),
            "{kind:?}: (the hull answers before the flush, and after it, the places sent, the late flushes)"
        );
    }
}

/// ★ G-LATE-FLUSH (c): an abort ends the hold of its own hand-over only. A copy of an older abort frees nothing: the place
/// of the crossing in flight went out, and the hull must coast until that crossing ends. The abort of the crossing in
/// flight frees the hull. Both shard kinds (HR4).
///
/// Predicted on the code before item 12: FAILS (each abort of the hull frees it, also the older one).
#[test]
fn g_late_flush_c_only_the_abort_of_the_crossing_in_flight_frees_the_hull() {
    for kind in [system_kind(), planet_kind()] {
        let mut hull = PushedHull::new(kind, config());
        let crossing = hull.leaves();
        hull.flushed(crossing);
        hull.aborted(ENDED);
        let after_the_older = hull.answers();
        hull.aborted(crossing);
        let after_its_own = hull.answers();
        assert_eq!(
            (after_the_older, after_its_own),
            (false, true),
            "{kind:?}: the hull answers after (the abort of an ended hand-over, the abort of its crossing in flight)"
        );
    }
}

/// ★ G-LATE-FLUSH (d) (★ CORRECTED by F8-16a, the step 1 plan's §3.124 item 6; it stated the older rule: the source took
/// the hull back after its budget): THE SOURCE NEVER TAKES BACK A HULL WHOSE PLACE WENT OUT. The whole budget of repeated
/// requests passes with no answer; nothing is given up, the request is said on, and the hull still coasts. Then the
/// orchestrator's abort frees the hull. Both shard kinds (HR4).
///
/// Example: the orchestrator dies after the galaxy sent it a hull's place, and starts again. The hand-over can be
/// committed, so System 7 can hold the hull already. If the galaxy gave the engine back, the pilot would see the hull at
/// two places.
///
/// Predicted on the code before F8-16a: FAILS (one crossing given up, and the hull answers before any abort).
#[test]
fn g_late_flush_d_the_source_never_takes_back_a_hull_whose_place_went_out() {
    for kind in [system_kind(), planet_kind()] {
        let mut hull = PushedHull::new(kind, config_with_ttl_and_budget(XTTL, XBUDGET));
        let crossing = hull.leaves();
        hull.flushed(crossing);
        let held = !hull.answers();
        let said = past_the_budget(&mut hull);
        let still_held = !hull.answers();
        let gave_up = hull.stats().crossings_exhausted;
        hull.aborted(crossing);
        let freed = hull.answers();
        assert_eq!(
            (held, said, still_held, gave_up, freed),
            // (Said again once each ttl: two ticks before the budget's own, and the budget's.)
            (true, u64::from((2 + BUDGET_TICKS) / XTTL), true, 0, true),
            "{kind:?}: (the flush held the hull, the requests said again, held past the budget, the crossings that the \
             source gave up, free after the abort)"
        );
    }
}

/// The whole budget of repeated requests: the first send and each re-drive, one ttl each, and two ticks to spare.
const BUDGET_TICKS: u32 = XTTL * (XBUDGET + 1) + 2;

/// [`BUDGET_TICKS`] pass. How often the request was said again so far.
fn past_the_budget(hull: &mut PushedHull) -> u64 {
    for _ in 0..BUDGET_TICKS {
        hull.tick(vec![]);
    }
    hull.stats().crossings_redriven
}

/// ★ G-LATE-FLUSH (d2) (F8-16a; the step 1 plan's §3.124 item 6; written before its run): THE HULL'S OWN HEAD ENDS WHAT ITS
/// ORDER CANNOT END. A head of the hull's key that names another holder at a newer fence comes twice: while the order to
/// let the hull go can still be on its way, it changes nothing; past the budget of repeated requests, it releases the
/// hull. Both shard kinds (HR4).
///
/// Example: a hull's crossing out of the galaxy was committed, and the order to let it go was lost with a crash of the
/// orchestrator. The galaxy waits for the order for one budget. Then the next head, which names System 7, ends the
/// galaxy's hull.
///
/// Predicted on the code before F8-16a: the first head as required; the second one is never needed, because the source took
/// the hull back at that count. The control (the test of the count taken away): the second head releases nothing.
#[test]
fn g_late_flush_d2_a_head_of_another_holder_ends_the_hull_past_the_budget() {
    for kind in [system_kind(), planet_kind()] {
        let mut hull = PushedHull::new(kind, config_with_ttl_and_budget(XTTL, XBUDGET));
        let crossing = hull.leaves();
        hull.flushed(crossing);
        let names_another = || head(DirectoryKey::Ship(hull.entity), DEST_NODE, Fence(9));
        let (early, late) = (names_another(), names_another());
        hull.tick(vec![early]);
        let waits = holds_the_hull(&hull);
        let _ = past_the_budget(&mut hull);
        // ★ ADDED (F8-16c, rule B-10; written before its run): one more copy of the crossing's own flush comes in the tick of the
        // release. The crossing is in flight here until the next scan, but the realm holds the hull no more: no place goes out,
        // and the flush is counted. Predicted: PASS.
        let _ = hull.rig.tick(vec![late, hull.flush_of(crossing)]);
        let stats = hull.stats();
        assert_eq!(
            (
                waits,
                stats.stale_heads_in_flight,
                holds_the_hull(&hull),
                stats.stale_hulls_released,
                (stats.exterior_flushed, stats.exterior_flush_unheld),
            ),
            (true, 1, false, 1, (1, 1)),
            "{kind:?}: (held after the early head, the heads that waited, held after the late head, the hulls released, \
             (the places sent, the flushes of a hull that the realm does not hold))"
        );
    }
}

/// Whether the realm still steps the hull.
fn holds_the_hull(hull: &PushedHull) -> bool {
    hull.rig
        .world
        .resource::<crate::stub::authored::MovingChildren>()
        .motion_of(hull.hull)
        .is_some()
}

/// ★ G-LATE-FLUSH (e): the one rule for a player too: a copy of an older flush that comes while a newer crossing of the
/// player is in flight starts no hold; the newer crossing's own flush does. Both shard kinds (HR4).
///
/// Example: a player walked from System 7 into the galaxy and back, and leaves System 7 again. A copy of the first
/// crossing's flush comes between the new request and its flush. The player's suit must still push in these ticks.
///
/// Predicted on the code before item 12: FAILS (a player's hold reads any crossing of the player in flight).
#[test]
fn g_late_flush_e_a_players_hold_starts_with_its_own_crossings_flush_only() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = Rig::with_config_and_kind(config(), kind);
        rig.grant_realm();
        let _ = rig.attach();
        let entity = rig.world.resource::<Dots>().0[&SESSION].entity;
        // The player's newer crossing, the hand-over 7, is in flight; the older one is the hand-over 6.
        super::crossing::plant_crossing_in_flight(&mut rig, entity);
        let mut holds_after = |transfer: TransferId| {
            let flush = InterShardFlow::FlushSource(FlushSource {
                transfer,
                subject: DirectoryKey::Entity(entity),
                step_id: FLUSH_SOURCE_STEP,
                to_realm: ROOT_REALM,
                to_parent: None,
            });
            let _ = rig.tick(vec![wire_msg(ORCH, MsgClass::Saga, &flush)]);
            let _ = rig.tick(vec![]);
            let walker = rig.world.resource::<Dots>().0[&SESSION].walker();
            walker.hands_over.is_some()
        };
        let after_the_older = holds_after(TransferId(6));
        let after_its_own = holds_after(TransferId(7));
        let late = rig.world.resource::<StubStats>().flushes_late;
        assert_eq!(
            (after_the_older, after_its_own, late),
            (false, true, 1),
            "{kind:?}: the player is held after (an ended hand-over's flush, its crossing's flush); the late flushes"
        );
    }
}

/// What ★ G-NONE-HEAD reads at one shard kind (F6-2; ruling PH56; the step 1 plan's §3.86 item 5).
#[derive(Clone, Debug, PartialEq, Eq)]
struct NoneHeadReading {
    /// Whether a copy of the thing is here after the first head with no record.
    copy: bool,
    /// The `SessionDetached` replies of the first head: (to the rig's gateway, to any other node).
    detached: (usize, usize),
    /// The removals of the first head, as `(gateway, entity, at)`.
    removals: Vec<(NodeId, EntityId, UniverseTick)>,
    /// A second head with no record: (its `SessionDetached` replies, its removals).
    again: (usize, usize),
}

/// The bystander of G-NONE-HEAD: another player in the realm, whose gateway a removal reaches.
const NONE_HEAD_BYSTANDER: SessionId = SessionId(0xCE);

/// The `SessionDetached` replies that a tick sent: (to the rig's gateway, to any other node).
fn detached_replies(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> (usize, usize) {
    let detached: Vec<NodeId> = sent
        .iter()
        .filter(|(_, class, _)| *class == MsgClass::Control)
        .filter(|(_, _, bytes)| {
            matches!(
                postcard::from_bytes::<ShardToGateway>(bytes),
                Ok(ShardToGateway::SessionDetached { .. })
            )
        })
        .map(|(to, _, _)| *to)
        .collect();
    let to_the_gateway = detached.iter().filter(|to| **to == GATEWAY).count();
    (to_the_gateway, detached.len() - to_the_gateway)
}

/// The directory's head of `entity` with no record, as the orchestrator sends it when it ended the thing's hand-over and
/// revoked its record (F6-2), or when it answers the thing's own revoke.
fn no_record(entity: EntityId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(entity),
            record: None,
        }),
    )
}

/// G-NONE-HEAD's run at a shard of the kind `kind`: the hand-over hold armed as the shipped configuration arms it; the
/// realm granted; `fixture` makes the copy of a thing and names it; a bystander joins; then two heads of the thing with no
/// record, each in a tick of its own.
fn none_head_run(kind: NodeKind, fixture: fn(&mut Rig) -> EntityId) -> (EntityId, NoneHeadReading) {
    let armed = StubConfig {
        handoff_hold_ttl_ticks: 1_000,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(armed, kind);
    rig.grant_realm();
    let entity = fixture(&mut rig);
    assert_ne!(
        entity,
        player(9),
        "the fixture's thing is not the bystander"
    );
    insert_owned_dot(
        &mut rig,
        NONE_HEAD_BYSTANDER,
        player(9),
        DVec3::new(1.0, 0.0, 0.0),
    );
    let first = rig.tick(vec![no_record(entity)]);
    let copy = rig
        .world
        .resource::<Dots>()
        .0
        .values()
        .any(|d| d.entity == entity);
    let second = rig.tick(vec![no_record(entity)]);
    let (again_to_the_gateway, again_elsewhere) = detached_replies(&second);
    let reading = NoneHeadReading {
        copy,
        detached: detached_replies(&first),
        removals: entity_removals(&first),
        again: (
            again_to_the_gateway + again_elsewhere,
            entity_removals(&second).len(),
        ),
    };
    (entity, reading)
}

/// ★ G-NONE-HEAD (F6-2, the shard's rule; ruling PH56; the step 1 plan's §3.86 item 5; written before its run): a head
/// with no record removes each granted copy of the thing once, departing or not; it tells the copy's gateway
/// `SessionDetached` only where the copy has a client, and every remaining gateway one removal; a copy that is not granted
/// stays. Each case on a star system's and a planet's shard kind with equal readings (HR4), the bystander in the realm.
///
/// Example: a player logs out while the galaxy's shard is down. The orchestrator ends the hand-over, revokes the player's
/// record and sends the head with no record to System 7, which holds the player's body. System 7 removes the body, and
/// each bystander's screen loses the player's figure.
fn none_head_on_both_kinds(
    label: &str,
    fixture: fn(&mut Rig) -> EntityId,
    required: fn(EntityId) -> NoneHeadReading,
) {
    let readings = [system_kind(), planet_kind()].map(|kind| none_head_run(kind, fixture));
    let required = readings
        .clone()
        .map(|(entity, _)| (entity, required(entity)));
    assert_eq!(
        readings, required,
        "[{label}] (a star system's shard kind, a planet's shard kind) x (the thing, the copy after the head, its \
         SessionDetached replies, its removals and a second head's replies and removals)"
    );
}

/// The reading of a copy that the head removes: no copy; `detached` replies; one removal to the bystander's gateway at
/// the rig's tick; nothing at a second head.
fn removed(entity: EntityId, detached: (usize, usize)) -> NoneHeadReading {
    NoneHeadReading {
        copy: false,
        detached,
        removals: vec![(GATEWAY, entity, UniverseTick(100))],
        again: (0, 0),
    }
}

/// ★ ADDED by the correction before the build's run (the step 1 plan's §3.86 item 5): the reading of an input slot that
/// the head removes: no copy; one `SessionDetached` to its gateway; no removal (it was never granted, so it never
/// emitted); nothing at a second head.
fn slot_removed(_: EntityId) -> NoneHeadReading {
    NoneHeadReading {
        copy: false,
        detached: (1, 0),
        removals: vec![],
        again: (0, 0),
    }
}

/// The reading of a copy that the head leaves alone.
fn kept(_: EntityId) -> NoneHeadReading {
    NoneHeadReading {
        copy: true,
        detached: (0, 0),
        removals: vec![],
        again: (0, 0),
    }
}

/// The login copy: a player logged in here and its grant came.
fn a_login_copy(rig: &mut Rig) -> EntityId {
    let _ = rig.attach();
    rig.world.resource::<Dots>().0[&SESSION].entity
}

/// ★ G-NONE-HEAD (a): THE LOGIN COPY, granted and not departing (the destination's copy of a player that logged out after
/// the commit). Predicted on `c3a640a6`: FAIL (the copy stays; no reply and no removal). Required: removed, with one
/// `SessionDetached` to the gateway.
#[test]
fn g_none_head_a_a_head_with_no_record_removes_a_login_copy_once() {
    none_head_on_both_kinds("G-NONE-HEAD (a), the login copy", a_login_copy, |entity| {
        removed(entity, (1, 0))
    });
}

/// The retained copy: the player came here by the hand-over with id 7 at fence 2, and left by the hand-over with id 8 at
/// fence 3 (G-DEMOTE-FIRST's true source).
fn a_retained_copy(rig: &mut Rig) -> EntityId {
    let pose = crossing_pose();
    for message in [
        open_input_slot(SESSION, GATEWAY, 5),
        adopted_head(Fence(2)),
        crossing_msg(TransferId(7), Fence(2), pose),
        promote_msg(Fence(2), NodeId(99)),
        demote_in(TransferId(8), SUBJECT, Fence(3)),
    ] {
        let _ = rig.tick(vec![message]);
    }
    SUBJECT
}

/// ★ G-NONE-HEAD (b): THE RETAINED COPY at the source after its demote, with its client (the source's copy of a player that
/// logged out after the commit). Predicted on `c3a640a6`: FAIL (the copy stays). Required: removed, with one
/// `SessionDetached` to the gateway.
#[test]
fn g_none_head_b_a_head_with_no_record_removes_a_retained_copy_once() {
    none_head_on_both_kinds(
        "G-NONE-HEAD (b), the retained copy",
        a_retained_copy,
        |entity| removed(entity, (1, 0)),
    );
}

/// The body with no client: a re-home placed the player here at fence 2, and its client never came.
fn a_body_with_no_client(rig: &mut Rig) -> EntityId {
    for message in [
        re_home_msg(Fence(2), NodeId(99), DirectoryKey::Entity(SUBJECT)),
        head(DirectoryKey::Entity(SUBJECT), SHARD, Fence(2)),
    ] {
        let _ = rig.tick(vec![message]);
    }
    SUBJECT
}

/// ★ G-NONE-HEAD (c): THE BODY WITH NO CLIENT that a re-home placed here (D-PHYS-1 (rrrr)'s body). Predicted on `c3a640a6`:
/// FAIL (the body stays). Required: removed, with no `SessionDetached` (no gateway holds it).
#[test]
fn g_none_head_c_a_head_with_no_record_removes_a_body_with_no_client_once() {
    none_head_on_both_kinds(
        "G-NONE-HEAD (c), the body with no client",
        a_body_with_no_client,
        |entity| removed(entity, (0, 0)),
    );
}

/// The login before its grant: the player's attach came, its grant did not.
fn a_login_before_its_grant(rig: &mut Rig) -> EntityId {
    let _ = rig.attach_request(SESSION, GATEWAY);
    rig.world.resource::<Dots>().0[&SESSION].entity
}

/// ★ G-NONE-HEAD (d1): A LOGIN BEFORE ITS GRANT stays (its grant is in flight; it never emitted). Predicted on `c3a640a6`:
/// PASS.
#[test]
fn g_none_head_d1_a_head_with_no_record_leaves_a_login_before_its_grant() {
    none_head_on_both_kinds(
        "G-NONE-HEAD (d1), the login before its grant",
        a_login_before_its_grant,
        kept,
    );
}

/// The slot before its head: the player's input slot opened for a crossing, and the directory's head did not come.
fn a_slot_before_its_head(rig: &mut Rig) -> EntityId {
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    SUBJECT
}

/// ★ G-NONE-HEAD (d2): A SLOT BEFORE ITS HEAD. ★ CORRECTED BEFORE THE BUILD'S RUN (the step 1 plan's §3.86 item 5; the
/// track's decision under PH30): it was "stays (its head is in flight)", predicted on `c3a640a6` to PASS, and it PASSED.
/// A slot exists only after a commit (the gateway opens it at the commit), so a head with no record says that the
/// record went after it, and that the thing has no holder anywhere: the slot goes, with one `SessionDetached` to its
/// gateway and no removal. Else it asks for the head at each tick for ever and keeps its realm awake. The red run's
/// reading (the slot kept, nothing sent) does not meet this requirement.
///
/// Example: the player logs out at the commit, and the galaxy's input slot comes after the end's revoke; the galaxy's
/// shard asks for the head, gets no record, and drops the slot.
#[test]
fn g_none_head_d2_a_head_with_no_record_removes_a_slot_before_its_head() {
    none_head_on_both_kinds(
        "G-NONE-HEAD (d2), the slot before its head",
        a_slot_before_its_head,
        slot_removed,
    );
}

/// Today's log-out: the player logged in, then the gateway detached its session.
fn a_departing_copy(rig: &mut Rig) -> EntityId {
    let entity = a_login_copy(rig);
    let detach = GatewayToShard::DetachSession {
        session: SESSION,
        fence: Fence(1),
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &detach)]);
    entity
}

/// ★ G-NONE-HEAD (e): TODAY'S LOG-OUT, the departing copy (the guard of the rule that F6-2 widens). Predicted on
/// `c3a640a6`: PASS.
#[test]
fn g_none_head_e_a_head_with_no_record_removes_a_departing_copy_once() {
    none_head_on_both_kinds(
        "G-NONE-HEAD (e), the departing copy",
        a_departing_copy,
        |entity| removed(entity, (1, 0)),
    );
}
