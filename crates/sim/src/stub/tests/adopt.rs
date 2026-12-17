//! ★ D10's GATES AT ONE SHARD (ruling PH48; the step 1 plan's §3.60 item 4 and §3.62 item 12): each adopt of a batch
//! has its own id (G-ADOPT-ID); a late promote of a copy of an earlier life of the shard (G-LATE-10); the promote that
//! finds no copy, and the source's answer to the re-solicit (G-EXIT-3, the destination's part and the source's part).
//! Each prediction was written before its run.
//!
//! ★ ADDED after a review of 2c (the step 1 plan's §3.64): one batch keeps one id at one shard (G-ONE-ID); a refused
//! re-ship never takes back a thing that the hand-over shipped (rule R1); and each gate that runs a shard's schedule
//! runs on a star system's and a planet's shard kind with equal readings (HR4; they ran on one kind before).

use super::*;
use vd_wire::intershard::{GENESIS_STAY, TransientReSolicit, transient_batch_id};

/// The crate that each gate hands over.
fn the_crate() -> EntityId {
    EntityId::pack(EntityKind::Debris, 1, 7, 5)
}

/// The hand-over B: the crate's first hand-over out of System 8 (the id that the orchestrator mints from System 8, its
/// fence and the genesis stay).
fn hand_over_b() -> TransferId {
    transient_batch_id(
        DirectoryKey::Entity(the_crate()),
        RealmId::System(8),
        Fence(1),
        GENESIS_STAY,
    )
}

/// The batch of the hand-over `batch` that brings the crate from System 8 into the rig's realm (System 7), as System 8's
/// shard ships it (the envelope of `transient_batch_and_drop_flow_through_the_inbound_dispatch`).
fn batch_into_the_rig(batch: TransferId) -> Inbound {
    batch_with(
        batch,
        vec![TransientItem {
            entity: the_crate(),
            pose: transient_pose(),
            state: vec![],
        }],
    )
}

/// The batch of the hand-over `batch` from System 8 into the rig's realm with `items`: the crate's item, or none (the
/// batch of a hand-over that moves no thing).
fn batch_with(batch: TransferId, items: Vec<TransientItem>) -> Inbound {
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
            items,
        },
    };
    wire_msg(NodeId(50), MsgClass::Saga, &InterShardFlow::Transfer(env))
}

/// The orchestrator's promote of the copy `adopt` of the hand-over `batch`.
fn promote_of(batch: TransferId, adopt: u64) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientPromote(TransientCopy {
            transfer: batch,
            step_id: TRANSIENT_DROP_STEP,
            fence: Fence(5),
            adopt,
        }),
    )
}

/// The proof of a promote of the copy `adopt` of `batch`, as the destination sends it.
fn proof(batch: TransferId, adopt: u64, outcome: CopyOutcome) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::PromoteProof {
        transfer_id: batch,
        step_id: TRANSIENT_DROP_STEP,
        adopt,
        outcome,
    })
}

/// The acknowledgement of the copy `adopt` of `batch`, as the destination sends it.
fn copy_adopted(batch: TransferId, adopt: u64) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::CopyAdopted {
        transfer_id: batch,
        step_id: TRANSIENT_BATCH_STEP,
        adopt,
    })
}

/// System 7's shard of the kind `kind` in the life whose draw is `life`: a World built again for each life (its book
/// and its rows empty), with its realm's lease. ★ CORRECTED after a review (HR4): the kind is the gate's, a star
/// system's or a planet's (`system_kind`, `planet_kind`); it was the generic stub kind, one kind only.
fn system_7_in_life(kind: NodeKind, life: u64) -> Rig {
    let mut rig = Rig::with_life(config(), kind, AdoptLife(life));
    rig.grant_realm();
    rig
}

/// The tier of the crate's moving copy at the rig, if the rig holds one.
fn tier(rig: &Rig) -> Option<TransientStatus> {
    rig.world
        .resource::<OwnedTransients>()
        .0
        .get(&the_crate())
        .map(|t| t.status)
}

/// The adopt id of the crate's copy that waits at the rig in the hand-over `batch`.
fn waiting_at(rig: &Rig, batch: TransferId) -> u64 {
    waiting_id(rig.world.resource::<OwnedTransients>(), batch)
}

/// How many copies the rig promoted.
fn promoted(rig: &Rig) -> u64 {
    rig.world.resource::<StubStats>().transients_promoted
}

/// ★ G-ADOPT-ID (D10; ruling PH48; the step 1 plan's §3.60 item 4; written before the run). A gate of a new property,
/// so it has no red run. Required, all exact:
/// 1. In one life each new id differs from every id before it, and no id is 0 (1 000 ids of one life).
/// 2. At the wrap the mint skips 0: the life whose draw is 2^64 − 2 gives 2^64 − 1, then 1, then 2.
/// 3. A shard built again with a new draw gives a new id to the same batch: System 7's shard of the life 0x1111
///    adopts the crate's hand-over B as 0x1112, and System 7's shard of the life 0x2222 adopts the same B as 0x2223.
///    ★ ADDED after a review (HR4): on a star system's and a planet's shard kind, with equal readings.
///
/// Predicted: PASS.
#[test]
fn g_adopt_id_each_adopt_has_its_own_id_in_one_life_and_across_lives() {
    let mut one_life = AdoptIds::new(AdoptLife(0x5eed));
    let minted: BTreeSet<u64> = (0..1_000).map(|_| one_life.mint()).collect();
    assert_eq!(
        (minted.len(), minted.contains(&0)),
        (1_000, false),
        "1 000 distinct ids, none 0"
    );
    let mut at_the_wrap = AdoptIds::new(AdoptLife(u64::MAX - 1));
    assert_eq!(
        [at_the_wrap.mint(), at_the_wrap.mint(), at_the_wrap.mint()],
        [u64::MAX, 1, 2],
        "the mint skips 0"
    );
    let ids_of_b = |kind: NodeKind| -> Vec<u64> {
        [0x1111, 0x2222]
            .into_iter()
            .map(|life| {
                let mut rig = system_7_in_life(kind, life);
                let _ = rig.tick(vec![batch_into_the_rig(hand_over_b())]);
                waiting_at(&rig, hand_over_b())
            })
            .collect()
    };
    assert_eq!(
        [ids_of_b(system_kind()), ids_of_b(planet_kind())],
        [vec![0x1112, 0x2223], vec![0x1112, 0x2223]],
        "a new life, a new id, on both shard kinds"
    );
}

/// ★ G-LATE-10 (D10's second adopt; ruling PH48; the step 1 plan's §3.60 item 4, ★ CORRECTED by §3.62 item 2; written
/// before the run). System 7's shard adopts the crate's hand-over B in its first life (id a1). It restarts (a new World
/// and a new draw) and adopts B again (id a2). Then the promote of a1 comes, and then the promote of a2. Required, all
/// exact:
/// 1. The promote of a1 promotes nothing and sends no proof (§3.62 item 2.4): the copy stays `Arriving { B, a2 }`,
///    the shard counts no promote, and the tick sends to the orchestrator only the re-drive's acknowledgement of a2.
/// 2. The promote of a2 promotes the copy once (held, one promote counted), and its proof is (a2, "promoted").
///
/// ★ ADDED after a review (HR4): on a star system's and a planet's shard kind, with equal readings.
///
/// The restart builds the shard's World again here; no rig of the harness builds a shard again today, so the claim
/// across lives at the harness level stays NOT RUN (§3.60 item 4). Predicted with the arms and today's rules: FAILS at
/// item 1 (the promote of a1 promotes the a2 copy, and its proof says "promoted").
#[test]
fn g_late_10_a_late_promote_of_an_earlier_life_promotes_nothing() {
    late_10_on(system_kind());
    late_10_on(planet_kind());
}

/// G-LATE-10's run on the shard kind `kind`.
fn late_10_on(kind: NodeKind) {
    let b = hand_over_b();
    let mut first_life = system_7_in_life(kind, 0x1111_0000);
    let _ = first_life.tick(vec![batch_into_the_rig(b)]);
    let a1 = waiting_at(&first_life, b);
    let mut second_life = system_7_in_life(kind, 0x2222_0000);
    let _ = second_life.tick(vec![batch_into_the_rig(b)]);
    let a2 = waiting_at(&second_life, b);
    assert_eq!((a1, a2), (0x1111_0001, 0x2222_0001));
    let sent = second_life.tick(vec![promote_of(b, a1)]);
    assert_eq!(
        (
            tier(&second_life),
            promoted(&second_life),
            flows_to(&sent, ORCH)
        ),
        (
            Some(TransientStatus::Arriving {
                batch: b,
                adopt: a2
            }),
            0,
            vec![copy_adopted(b, a2)]
        ),
        "{kind:?}: the promote of a1 promotes nothing and sends no proof"
    );
    let sent = second_life.tick(vec![promote_of(b, a2)]);
    assert_eq!(
        (
            tier(&second_life),
            promoted(&second_life),
            flows_to(&sent, ORCH)
        ),
        (
            Some(TransientStatus::Held { outbound: None }),
            1,
            vec![proof(b, a2, CopyOutcome::Promoted)]
        ),
        "{kind:?}: the promote of a2 promotes the copy once"
    );
}

/// ★ G-EXIT-3, THE DESTINATION'S PART (D10's promote exit; ruling PH48; the step 1 plan's §3.62 item 12, case 3;
/// written before the run). System 7's shard adopts the crate's hand-over B (id a1) and restarts (a new World and a new
/// draw) before the promote; the promote of a1 comes before the batch's second delivery. Required, all exact:
/// 1. The proof is (a1, "no copy"), and the shard holds no copy of the crate.
/// 2. The batch comes again (the source's answer to the re-solicit): the shard adopts it with a new id a2.
/// 3. The promote of a2 promotes the copy once, and its proof is (a2, "promoted"). The row of the promote's step that
///    item 1 wrote stays: the answer reads the copy, never the row (§3.62 item 2).
///
/// ★ ADDED after a review (HR4): on a star system's and a planet's shard kind, with equal readings.
/// ★ ADDED after a review: the rig grants the second life the same realm fence as the first (1). A real restart grants a
/// newer fence, and the promote then anchors the copy at the saga's older fence; that point is NOT RUN (the step 1
/// plan's §3.64).
///
/// Predicted with the arms and today's rules: FAILS at item 1 (the proof says "promoted" with no copy).
#[test]
fn g_exit_3_the_destination_answers_no_copy_then_adopts_the_batch_again() {
    exit_3_destination_on(system_kind());
    exit_3_destination_on(planet_kind());
}

/// G-EXIT-3's destination part on the shard kind `kind`.
fn exit_3_destination_on(kind: NodeKind) {
    let b = hand_over_b();
    let mut first_life = system_7_in_life(kind, 0x1111_0000);
    let _ = first_life.tick(vec![batch_into_the_rig(b)]);
    let a1 = waiting_at(&first_life, b);
    let mut second_life = system_7_in_life(kind, 0x2222_0000);
    let sent = second_life.tick(vec![promote_of(b, a1)]);
    assert_eq!(
        (tier(&second_life), flows_to(&sent, ORCH)),
        (None, vec![proof(b, a1, CopyOutcome::NoCopy)]),
        "{kind:?}: the proof says no copy"
    );
    let _ = second_life.tick(vec![batch_into_the_rig(b)]);
    let a2 = waiting_at(&second_life, b);
    assert_eq!(
        a2, 0x2222_0001,
        "{kind:?}: the batch is adopted again with a new id"
    );
    let sent = second_life.tick(vec![promote_of(b, a2)]);
    assert_eq!(
        (
            tier(&second_life),
            promoted(&second_life),
            flows_to(&sent, ORCH)
        ),
        (
            Some(TransientStatus::Held { outbound: None }),
            1,
            vec![proof(b, a2, CopyOutcome::Promoted)]
        ),
        "{kind:?}: the promote of a2 promotes the copy once"
    );
}

/// ★ G-EXIT-3, THE SOURCE'S PART (D5's re-solicit; ruling PH47; the step 1 plan's §3.62 item 7; written before the
/// run). System 7's shard released the crate in its hand-over B toward System 8 (its copy `Departing { B }`), and
/// System 8's shard restarted before its promote. The orchestrator's re-solicit for B comes, with the thing's key, the
/// destination node, its realm and the realm's fence as the grant named them. Required, all exact:
/// 1. The shard ships B again to that destination: one batch envelope, with the crate at its copy's pose by the emit's
///    own conversion (here the pose verbatim: the rig plants no region, so System 8 is no child of its realm), from
///    System 7 at its lease fence 1, toward System 8 at fence 9, at the tick's instant.
/// 2. The copy stays `Departing { B }`: the re-ship moves no copy at the source.
///
/// Predicted with the arms and today's rules: FAILS at item 1 (the arm has no route, so the shard sends nothing).
///
/// ★ FAILED AT ITS FIRST RUN ON THE RULES, A DEFECT OF THE TEST (the step 1 plan's §3.63): the shipped pose's instant
/// read 100 against the written 5. The emit's conversion stamps the pose with the head book's instant (the tick's, 100
/// in the rig) and does not move it (the crate is still), as at a first ship; the written value kept the copy's old
/// instant. ★ CORRECTED: the expected pose is the copy's place at the tick's instant. The cost of that stamp for a
/// moving copy (the motion since the release is lost) is limit 11.2 of §3.62.
///
/// ★ ADDED after a review of 2c (the step 1 plan's §3.64; written before its run):
/// 3. HR4: items 1 and 2 on a star system's and a planet's shard kind, with equal readings (they ran on one kind).
/// 4. RULE R1: with System 7's own region planted (it still holds the crate's pose, so the emit's conversion refuses),
///    the shard ships nothing, the copy stays `Departing { B }` with its stay (the genesis stay), and one refused
///    re-solicit is counted, on both kinds. Reason: a copy of the crate in B can wait at System 8 (an earlier re-ship,
///    or a late copy of the first batch), so a crate taken back here could be held twice.
///
/// Predicted on today's rules: items 1 to 3 PASS; item 4 FAILS (rule E-1: the copy becomes `Held { None }` with the
/// stay B, and the batch ships with no item, counted as empty).
///
/// ★ CORRECTED at the build of slice 2's part 2d (the step 1 plan's §3.65 items 6 and 7): a copy that the hand-over
/// shipped now converts with no exit or entry re-check, so item 4's cause no longer refuses it (G-STRAND). Item 4 now
/// has R1's other cause: the shard holds no head book, so the conversion cannot run. Its required readings do not change.
#[test]
fn g_exit_3_the_source_ships_the_batch_again_on_the_re_solicit() {
    let b = hand_over_out();
    let again = shipped_again;
    let departing = Some((TransientStatus::Departing { batch: b }, GENESIS_STAY));
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            re_solicit_at_rig(kind, open_rig),
            (vec![again()], departing, (0, 0)),
            "{kind:?}: the source ships the batch again and keeps its copy"
        );
        assert_eq!(
            re_solicit_at_rig(kind, no_head_book),
            (vec![], departing, (0, 1)),
            "{kind:?}: a re-ship that cannot convert ships nothing and keeps the shipped copy (R1)"
        );
    }
}

/// The batch of the hand-over out of System 7 (B) shipped again to System 8 at fence 9, with the crate at its copy's place
/// at the tick's instant (the rig's clock) — G-EXIT-3's source part. ★ CORRECTED: the tick's instant, the place unchanged
/// (§3.63). A function since 2d (it was a closure in G-EXIT-3, unchanged), so G-STRAND reads the same batch.
fn shipped_again() -> InterShardFlow {
    InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: hand_over_out(),
        universe_epoch: vd_core::EpochId(1),
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence: Fence(9),
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: config().realm,
            to_realm: RealmId::System(8),
            src_realm_fence: Fence(1),
            dst_realm_fence: Fence(9),
            source_tick: vd_core::TickId(1),
            items: vec![TransientItem {
                entity: the_crate(),
                pose: StampedPose {
                    universe_tick: UniverseTick(100),
                    ..transient_pose()
                },
                state: vec![],
            }],
        },
    })
}

/// ★ G-STRAND (the end of R1's wait, D-PHYS-1 (bbbb); ruling PH49; the step 1 plan's §3.65 items 6 and 7; written before
/// its run). System 7's shard released the crate in its hand-over B toward System 8 (its copy `Departing { B }`), and the
/// crate's frozen place lies inside System 7's own realm again (the rig plants System 7's region), so the conversion's
/// exit re-check refuses it (a destination that moved away from the place refuses it at the entry re-check, skipped
/// the same way). The re-solicit for B comes. Required, all exact, on a star system's and a planet's shard kind with
/// equal readings (HR4): the shard ships B again with the crate at its converted place (here verbatim: System 8 is no
/// child of System 7), as G-EXIT-3's item 1; the copy stays `Departing { B }`; no re-solicit counted as refused or
/// empty. The destination's own scan then decides where the crate goes next.
///
/// Predicted on today's code: FAILS (rule R1: nothing ships, one refused re-solicit).
#[test]
fn g_strand_a_shipped_copy_ships_again_where_its_re_checks_refuse() {
    let departing = Some((
        TransientStatus::Departing {
            batch: hand_over_out(),
        },
        GENESIS_STAY,
    ));
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            re_solicit_at_rig(kind, own_region_planted),
            (vec![shipped_again()], departing, (0, 0)),
            "{kind:?}: a copy that the hand-over shipped ships again with no exit or entry re-check"
        );
    }
}

/// The hand-over that brings the crate into the rig's realm again after B: B2, from System 8 (the id that the
/// orchestrator mints from System 8, a later fence and the stay that B began).
fn hand_over_b2() -> TransferId {
    transient_batch_id(
        DirectoryKey::Entity(the_crate()),
        RealmId::System(8),
        Fence(2),
        hand_over_b(),
    )
}

/// What G-COMEBACK reads at one shard kind: the flows toward the orchestrator at each of its four ticks, B2's row after
/// the second tick, and at the end (the batches that waited, the crate's tier).
type ComebackReading = (
    Vec<Vec<InterShardFlow>>,
    bool,
    (u64, Option<TransientStatus>),
);

/// G-COMEBACK's run on the shard kind `kind`: a late copy of the crate's batch B waits at System 7 as (B, a1); the crate
/// comes in B2; the orchestrator discards (B, a1); B2 comes again.
fn comeback_run(kind: NodeKind) -> ComebackReading {
    let (b, b2) = (hand_over_b(), hand_over_b2());
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let first = flows_to(&rig.tick(vec![batch_into_the_rig(b)]), ORCH);
    let second = flows_to(&rig.tick(vec![batch_into_the_rig(b2)]), ORCH);
    let row = rig
        .world
        .resource::<AppliedSteps>()
        .is_applied(b2, TRANSIENT_BATCH_STEP);
    let third = flows_to(&rig.tick(vec![discard_of(b, rig_adopt(1))]), ORCH);
    let fourth = flows_to(&rig.tick(vec![batch_into_the_rig(b2)]), ORCH);
    let waited = rig.world.resource::<StubStats>().transient_items_waited;
    (
        vec![first, second, third, fourth],
        row,
        (waited, tier(&rig)),
    )
}

/// ★ G-COMEBACK (limit 11.1; ruling PH49; the step 1 plan's §3.65 items 3 and 7; written before its run). A late copy of
/// the crate's batch B waits at System 7's shard as (B, a1), and the crate comes back to System 7 in B2. Required, all
/// exact, tick by tick, on a star system's and a planet's shard kind with equal readings (HR4):
/// 1. B: two acknowledgements of a1 (the adopt's and the tick's re-drive).
/// 2. B2: B2 is not applied — no row, no copy, no acknowledgement of B2 (the re-drive still acknowledges a1); one batch
///    that waited.
/// 3. The discard of (B, a1): nothing (the discard sends no acknowledgement; no copy is left to acknowledge).
/// 4. B2 again: two acknowledgements of B2's adopt, the rig's second id; the crate `Arriving` under B2 with that id.
///
/// Predicted on today's code: FAILS at item 2 (D1 refuses the crate's item; B2 is kept with no item and acknowledged).
#[test]
fn g_comeback_a_thing_that_comes_back_waits_for_a_late_copy_s_discard() {
    let (b, b2) = (hand_over_b(), hand_over_b2());
    let (a1, a2) = (rig_adopt(1), rig_adopt(2));
    let system = comeback_run(system_kind());
    assert_eq!(
        system,
        (
            vec![
                vec![copy_adopted(b, a1), copy_adopted(b, a1)],
                vec![copy_adopted(b, a1)],
                vec![],
                vec![copy_adopted(b2, a2), copy_adopted(b2, a2)],
            ],
            false,
            (
                1,
                Some(TransientStatus::Arriving {
                    batch: b2,
                    adopt: a2
                })
            )
        ),
        "the crate's batch waits for the late copy's discard, then lands"
    );
    assert_eq!(
        system,
        comeback_run(planet_kind()),
        "G-IDENTICAL: both shard kinds read the same"
    );
}

/// What G-EXIT-3's source part reads at one shard kind: the flows to System 8's node, the crate's tier and stay, and
/// the counts (empty, refused). A named type for clippy's type complexity.
type SourceReading = (
    Vec<InterShardFlow>,
    Option<(TransientStatus, TransferId)>,
    (u64, u64),
);

/// A source's rig as it is: nothing refuses a conversion there.
fn open_rig(_: &mut Rig) {}

/// System 7's own region planted: it still holds the crate's pose, so an exit re-check refuses the conversion.
fn own_region_planted(source: &mut Rig) {
    *source.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region()]);
}

/// No head book: the shard's clock is not in sync, so its one placement writer authors nothing, and its ledger is empty.
/// No conversion can run there.
fn no_head_book(source: &mut Rig) {
    source.world.resource_mut::<ClockSample>().synced = false;
    source
        .world
        .insert_resource(Placements(PlacementLedger::new(64)));
}

/// G-EXIT-3's source part on the shard kind `kind`: System 7's shard holds the crate as `Departing { B }` (B the
/// hand-over out of System 7) in the state that `prepare` makes ([`open_rig`], [`own_region_planted`] or
/// [`no_head_book`]), and the re-solicit for B comes. Returns its [`SourceReading`].
fn re_solicit_at_rig(kind: NodeKind, prepare: fn(&mut Rig)) -> SourceReading {
    let mut source = Rig::with_config_and_kind(config(), kind);
    source.grant_realm();
    prepare(&mut source);
    let b = hand_over_out();
    source.world.resource_mut::<OwnedTransients>().0.insert(
        the_crate(),
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Departing { batch: b },
            prev_offset: LatticePos::ORIGIN,
            stay: GENESIS_STAY,
        },
    );
    let re_solicit = TransientReSolicit {
        transfer: b,
        step_id: RE_SOLICIT_STEP,
        subject: DirectoryKey::Entity(the_crate()),
        dest: DEST_NODE,
        to_realm: RealmId::System(8),
        dst_realm_fence: Fence(9),
    };
    let sent = source.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientReSolicit(re_solicit),
    )]);
    let stats = source.world.resource::<StubStats>();
    (
        flows_to(&sent, DEST_NODE),
        source
            .world
            .resource::<OwnedTransients>()
            .0
            .get(&the_crate())
            .map(|t| (t.status, t.stay)),
        (
            stats.transient_re_solicits_empty,
            stats.transient_re_solicits_refused,
        ),
    )
}

/// The orchestrator's discard of the copy `adopt` of the hand-over `batch`.
fn discard_of(batch: TransferId, adopt: u64) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientDiscardCopy(TransientCopy {
            transfer: batch,
            step_id: TRANSIENT_DISCARD_STEP,
            fence: Fence::GENESIS,
            adopt,
        }),
    )
}

/// ★ THE DISCARD OF ONE COPY, BY ITS ROUTE (D10; ruling PH48; wire minor 53; the step 1 plan's §3.62 item 9; ★ ADDED
/// with 2c's rules, written before its run). System 7's shard adopts the crate's hand-over B (id a1). Required, all
/// exact:
/// 1. The discard of (B, a1 + 7) removes nothing: the copy stays `Arriving { B, a1 }`, and the tick's re-drive
///    acknowledges it.
/// 2. The discard of (B, a1) removes the copy: no copy, one late copy counted, and nothing goes to the orchestrator.
/// 3. The batch comes again in the same life: the row of the batch's step refuses it, so no copy is added and
///    nothing goes to the orchestrator.
///
/// ★ ADDED after a review (HR4): on a star system's and a planet's shard kind, with equal readings.
///
/// Predicted: PASS.
#[test]
fn the_discard_of_one_copy_removes_only_that_copy_and_its_batch_adds_none_again() {
    discard_of_one_copy_on(system_kind());
    discard_of_one_copy_on(planet_kind());
}

/// The discard gate's run on the shard kind `kind`.
fn discard_of_one_copy_on(kind: NodeKind) {
    let b = hand_over_b();
    let mut rig = system_7_in_life(kind, 0x3333_0000);
    let _ = rig.tick(vec![batch_into_the_rig(b)]);
    let a1 = waiting_at(&rig, b);
    let late = |rig: &Rig| {
        rig.world
            .resource::<StubStats>()
            .transient_late_copies_discarded
    };
    let sent = rig.tick(vec![discard_of(b, a1 + 7)]);
    assert_eq!(
        (tier(&rig), late(&rig), flows_to(&sent, ORCH)),
        (
            Some(TransientStatus::Arriving {
                batch: b,
                adopt: a1
            }),
            0,
            vec![copy_adopted(b, a1)]
        ),
        "{kind:?}: the discard of another id removes nothing"
    );
    let sent = rig.tick(vec![discard_of(b, a1)]);
    assert_eq!(
        (tier(&rig), late(&rig), flows_to(&sent, ORCH)),
        (None, 1, vec![]),
        "{kind:?}: the discard of the copy's own id removes it, counted as a late copy"
    );
    let sent = rig.tick(vec![batch_into_the_rig(b)]);
    assert_eq!(
        (tier(&rig), flows_to(&sent, ORCH)),
        (None, vec![]),
        "{kind:?}: the batch again adds no copy in this life"
    );
}

/// What one re-solicit case reads: the flows, the crate's tier and stay, and the counts (re-shipped, empty, no lease,
/// refused).
type ReSolicitReading = (
    Vec<(NodeId, InterShardFlow)>,
    Option<(TransientStatus, TransferId)>,
    (u64, u64, u64, u64),
);

/// One re-solicit case at System 7's shard: the crate in `status` (none with `None`), the re-solicit's `subject`, the
/// realm lease `lease` and the realm roster `regions`, with the roster's head book at the tick's instant. Returns its
/// [`ReSolicitReading`].
fn re_solicit_case(
    status: Option<TransientStatus>,
    subject: DirectoryKey,
    lease: Option<Fence>,
    regions: &RealmRegions,
) -> ReSolicitReading {
    let book = ledger_at(regions, 1.0 / config().tick_dt_s, UniverseTick(5));
    re_solicit_case_at(status, subject, lease, regions, &book)
}

/// As [`re_solicit_case`], with the placement ledger `placements` (an empty one: no conversion can run).
fn re_solicit_case_at(
    status: Option<TransientStatus>,
    subject: DirectoryKey,
    lease: Option<Fence>,
    regions: &RealmRegions,
    placements: &PlacementLedger,
) -> ReSolicitReading {
    let cfg = config();
    let clock = ClockSample {
        local_tick: vd_core::TickId(3),
        universe_tick: UniverseTick(5),
        epoch: vd_core::EpochId(1),
        synced: true,
    };
    let mut owned = OwnedTransients::default();
    status.into_iter().for_each(|status| {
        owned.0.insert(
            the_crate(),
            Transient {
                pose: transient_pose(),
                anchor_fence: Fence(1),
                status,
                prev_offset: LatticePos::ORIGIN,
                stay: GENESIS_STAY,
            },
        );
    });
    let mut stats = StubStats::default();
    let mut outbox = OutboundBox::default();
    on_transient_re_solicit(
        TransientReSolicit {
            transfer: hand_over_out(),
            step_id: RE_SOLICIT_STEP,
            subject,
            dest: DEST_NODE,
            to_realm: RealmId::System(8),
            dst_realm_fence: Fence(9),
        },
        lease,
        &cfg,
        &clock,
        regions,
        placements,
        &mut owned,
        &mut stats,
        &mut outbox,
    );
    (
        decode_flows(&mut outbox),
        owned.0.get(&the_crate()).map(|t| (t.status, t.stay)),
        (
            stats.transient_re_solicits_reshipped,
            stats.transient_re_solicits_empty,
            stats.transient_re_solicits_no_lease,
            stats.transient_re_solicits_refused,
        ),
    )
}

/// The crate's hand-over out of System 7 toward System 8 (the id that the orchestrator mints from System 7, its fence
/// and the genesis stay).
fn hand_over_out() -> TransferId {
    transient_batch_id(
        DirectoryKey::Entity(the_crate()),
        config().realm,
        Fence(1),
        GENESIS_STAY,
    )
}

/// The batch of the hand-over out of System 7 as the re-solicit ships it, with `items`.
fn batch_out(items: Vec<TransientItem>) -> (NodeId, InterShardFlow) {
    (
        DEST_NODE,
        InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: hand_over_out(),
            universe_epoch: vd_core::EpochId(1),
            schema_version: TRANSFER_SCHEMA_VERSION,
            fence: Fence(9),
            step_id: TRANSIENT_BATCH_STEP,
            class: DurabilityClass::Transient,
            payload: TransitionPayload::TransientBatch {
                from_realm: config().realm,
                to_realm: RealmId::System(8),
                src_realm_fence: Fence(1),
                dst_realm_fence: Fence(9),
                source_tick: vd_core::TickId(3),
                items,
            },
        }),
    )
}

/// ★ D5's TIER TABLE AT THE SOURCE (ruling PH47; wire minor 52; the step 1 plan's §3.62 item 7; ★ ADDED with 2c's
/// rules, written before its run). System 7's shard holds the crate in one tier, and the orchestrator's re-solicit for
/// the crate's hand-over B toward System 8 comes. Required, all exact, case by case:
/// 1. `Crossing { B }`, `Held { Some(B) }` and `Departing { B }`: the batch ships again with the crate at its pose (one
///    re-ship counted); a `Crossing` copy becomes `Held { Some(B) }` (the emit does not ship it again), and the other
///    two keep their tier.
/// 2. `Departing { C }` (another hand-over), `Held { None }`, `Arriving { B, a }`, no copy, and a re-solicit whose
///    subject is a realm's key: the batch ships with no item (one empty re-solicit counted), and no copy changes.
/// 3. No realm lease: nothing ships (one counted), and the copy does not change.
/// 4. A refused conversion (System 7's own region still holds the crate's pose): rule E-1 — the crate stays here as
///    `Held { None }` with the stay B, and the batch ships with no item.
///
/// Predicted: PASS (the arm is new; it has no older form to run red).
///
/// ★ CORRECTED after a review of 2c (rule R1; the track's decision under PH30; the step 1 plan's §3.64; written
/// before its run): case 4 took back a thing that the hand-over shipped before, and a copy of it can wait at the
/// destination (an earlier re-ship, or a late copy of the first batch), whose promote then makes two holders. Case 4
/// now reads, all exact:
/// - `Departing { B }` and `Held { Some(B) }` (shipped in B before): nothing ships, the copy stays as it is (its tier
///   and its stay), and one refused re-solicit is counted;
/// - `Crossing { B }` (not shipped yet, so no copy of it in B exists elsewhere): rule E-1 as before.
///
/// The handler reads no shard kind, so this table calls it directly; its dispatch on both kinds is G-EXIT-3's source
/// part. Predicted on today's rules: FAILS at case 4 (`Departing { B }` becomes `Held { None }` with the stay B, and the
/// batch ships with no item).
///
/// ★ CORRECTED at the build of slice 2's part 2d (the step 1 plan's §3.65 item 6): a copy that the hand-over shipped
/// converts with no exit or entry re-check, so case 4 is now two cases, all exact:
/// - 4a, System 7's own region still holds the crate's pose: `Departing { B }` and `Held { Some(B) }` ship the batch
///   again and keep their tier (one re-ship counted); `Crossing { B }` keeps both re-checks, so it takes rule E-1 as
///   before;
/// - 4b, no head book, so no conversion can run: `Departing { B }` and `Held { Some(B) }` ship nothing and stay (R1, one
///   refused re-solicit); `Crossing { B }` takes rule E-1.
///
/// ★ CORRECTED at the build of slice 2's part 2f (rule R2; the step 1 plan's §3.73 item 3; written before its run): in
/// case 2 the free crate (`Held { None }`), whose own stay gives B, takes the stay B, because B left with no item and its
/// id is spent. The other copies of case 2 do not change. Predicted on today's rules: FAILS at case 2, the free crate
/// (its stay stays the genesis stay).
#[test]
fn the_re_solicit_ships_the_batch_again_only_where_the_source_holds_the_thing_in_it() {
    let b = hand_over_out();
    let crate_key = DirectoryKey::Entity(the_crate());
    let lease = Some(Fence(1));
    let open = RealmRegions::default();
    let item = vec![TransientItem {
        entity: the_crate(),
        pose: transient_pose(),
        state: vec![],
    }];
    let crossing = TransientStatus::Crossing {
        dest: DEST_NODE,
        to_realm: RealmId::System(8),
        dst_realm_fence: Fence(9),
        batch: b,
        to_parent: None,
    };
    let held_out = TransientStatus::Held { outbound: Some(b) };
    let departing = TransientStatus::Departing { batch: b };
    let other = TransientStatus::Departing {
        batch: TransferId(0xC0),
    };
    let held = TransientStatus::Held { outbound: None };
    let arriving = TransientStatus::Arriving { batch: b, adopt: 7 };
    let kept = |status| Some((status, GENESIS_STAY));
    assert_eq!(
        [crossing, held_out, departing].map(|status| re_solicit_case(
            Some(status),
            crate_key,
            lease,
            &open
        )),
        [
            (vec![batch_out(item.clone())], kept(held_out), (1, 0, 0, 0)),
            (vec![batch_out(item.clone())], kept(held_out), (1, 0, 0, 0)),
            (vec![batch_out(item.clone())], kept(departing), (1, 0, 0, 0)),
        ],
        "case 1: the thing in this hand-over ships again"
    );
    assert_eq!(
        [
            re_solicit_case(Some(other), crate_key, lease, &open),
            re_solicit_case(Some(held), crate_key, lease, &open),
            re_solicit_case(Some(arriving), crate_key, lease, &open),
            re_solicit_case(None, crate_key, lease, &open),
            re_solicit_case(
                Some(departing),
                DirectoryKey::Realm(RealmId::System(8)),
                lease,
                &open
            ),
        ],
        [
            (vec![batch_out(vec![])], kept(other), (0, 1, 0, 0)),
            (vec![batch_out(vec![])], Some((held, b)), (0, 1, 0, 0)),
            (vec![batch_out(vec![])], kept(arriving), (0, 1, 0, 0)),
            (vec![batch_out(vec![])], None, (0, 1, 0, 0)),
            (vec![batch_out(vec![])], kept(departing), (0, 1, 0, 0)),
        ],
        "case 2: no thing of this hand-over here, so the batch ships with no item, and a free crate whose own stay \
         gives B takes the stay B (R2)"
    );
    assert_eq!(
        re_solicit_case(Some(departing), crate_key, None, &open),
        (vec![], kept(departing), (0, 0, 1, 0)),
        "case 3: no lease, nothing ships"
    );
    let own = RealmRegions::new(vec![root_region(), own_region()]);
    assert_eq!(
        [departing, held_out, crossing].map(|status| re_solicit_case(
            Some(status),
            crate_key,
            lease,
            &own
        )),
        [
            (vec![batch_out(item.clone())], kept(departing), (1, 0, 0, 0)),
            (vec![batch_out(item)], kept(held_out), (1, 0, 0, 0)),
            (vec![batch_out(vec![])], Some((held, b)), (0, 1, 0, 0)),
        ],
        "case 4a: the exit re-check refuses only a copy that no batch carried yet (rule E-1); a copy that the \
         hand-over shipped ships again"
    );
    let no_book = PlacementLedger::new(64);
    assert_eq!(
        [departing, held_out, crossing].map(|status| re_solicit_case_at(
            Some(status),
            crate_key,
            lease,
            &open,
            &no_book
        )),
        [
            (vec![], kept(departing), (0, 0, 0, 1)),
            (vec![], kept(held_out), (0, 0, 0, 1)),
            (vec![batch_out(vec![])], Some((held, b)), (0, 1, 0, 0)),
        ],
        "case 4b: no conversion can run: a copy that the hand-over shipped stays and nothing ships (R1); a copy not \
         shipped yet takes rule E-1"
    );
}

/// What G-SPENT-ID reads after one tick: the batches toward System 8's shard (each batch's id and the things in it), the
/// crate's tier and stay in the moving part, its stay at rest, and the counts (questions answered with no item, grants of
/// another stay, grants that moved the crate, grants of the crate at rest).
type SpentIdSeen = (
    Vec<(TransferId, Vec<EntityId>)>,
    Option<(TransientStatus, TransferId)>,
    Option<TransferId>,
    [u64; 4],
);

/// The batches in `flows`, each with its id and the things in it.
fn batches_in(flows: &[InterShardFlow]) -> Vec<(TransferId, Vec<EntityId>)> {
    flows
        .iter()
        .filter_map(|flow| match flow {
            InterShardFlow::Transfer(TransferEnvelope {
                transfer_id,
                payload: TransitionPayload::TransientBatch { items, .. },
                ..
            }) => Some((*transfer_id, items.iter().map(|item| item.entity).collect())),
            _ => None,
        })
        .collect()
}

/// The id that the crate's next hand-over out of System 7 gets after B left with no item (its stay is B): C.
fn the_next_hand_over_out() -> TransferId {
    transient_batch_id(
        DirectoryKey::Entity(the_crate()),
        config().realm,
        Fence(1),
        hand_over_out(),
    )
}

/// G-SPENT-ID's run, four ticks at System 7's shard of the kind `kind`. It holds the crate free in the genesis stay, at
/// rest where `resting` says so. The ticks: the orchestrator's question of the hand-over B toward System 8; the same
/// question again (the saga asks at each timeout); a grant of B; a grant of C ([`the_next_hand_over_out`]).
fn spent_id_run(kind: NodeKind, resting: bool) -> Vec<SpentIdSeen> {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let subject = DirectoryKey::Entity(the_crate());
    // Stamped at the rig's tick, so the law takes no step and no rest clock runs.
    let pose = StampedPose {
        universe_tick: UniverseTick(100),
        ..transient_pose()
    };
    let thing = Transient {
        pose,
        anchor_fence: Fence(1),
        status: TransientStatus::Held { outbound: None },
        prev_offset: pose.pos,
        stay: GENESIS_STAY,
    };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        if resting {
            owned.1.rest(the_crate(), thing, vec![]);
        } else {
            owned.0.insert(the_crate(), thing);
        }
    }
    let question = InterShardFlow::TransientReSolicit(TransientReSolicit {
        transfer: hand_over_out(),
        step_id: RE_SOLICIT_STEP,
        subject,
        dest: DEST_NODE,
        to_realm: RealmId::System(8),
        dst_realm_fence: Fence(9),
    });
    let grant = |batch| {
        InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
            subject,
            dest: DEST_NODE,
            to_realm: RealmId::System(8),
            dst_realm_fence: Fence(9),
            batch,
            to_parent: None,
        })
    };
    let steps = [
        question.clone(),
        question,
        grant(hand_over_out()),
        grant(the_next_hand_over_out()),
    ];
    let mut seen = Vec::new();
    for step in steps {
        let sent = rig.tick(vec![wire_msg(ORCH, MsgClass::Saga, &step)]);
        let stats = rig.world.resource::<StubStats>();
        let owned = rig.world.resource::<OwnedTransients>();
        seen.push((
            batches_in(&flows_to(&sent, DEST_NODE)),
            owned.0.get(&the_crate()).map(|t| (t.status, t.stay)),
            owned.still().get(&the_crate()).map(|t| t.stay),
            [
                stats.transient_re_solicits_empty,
                stats.transient_grant_other_stay,
                stats.transient_grants_applied,
                stats.transient_grant_at_rest,
            ],
        ));
    }
    seen
}

/// ★ G-SPENT-ID (rule R2, a batch that leaves with no item spends its id; slice 2's part 2f; rulings PH46 to PH48; the
/// step 1 plan's §3.73 items 2, 3 and 9; ★ ADDED, written before its run). System 7's shard holds the crate free, and the
/// crate's own stay gives the id B. The grant of B is late, and the orchestrator's question of B comes first. Required,
/// all exact, on a star system's and a planet's shard kind with equal readings (HR4). The moving crate:
/// 1. the question: B leaves with no item, and the crate stays free and takes the stay B;
/// 2. the question again: B leaves with no item again, and nothing else changes;
/// 3. the late grant of B: nothing leaves, and the grant is counted as another stay's;
/// 4. the grant of C, the id that the stay B gives: C leaves with the crate.
///
/// The crate at rest: steps 1 to 3 alike; at step 4 C leaves with no item, and the crate rests with the stay C (E-2).
///
/// Predicted on today's rules: FAILS at step 1 (the stay stays the genesis stay). Then the grant of B moves the crate, so
/// B leaves a second time, with the crate in it; the crate at rest ships B with no item once more.
#[test]
fn g_spent_id_a_batch_that_left_with_no_item_never_leaves_with_its_thing_on_both_shard_kinds() {
    let (b, c) = (hand_over_out(), the_next_hand_over_out());
    let free = TransientStatus::Held { outbound: None };
    let out = TransientStatus::Held { outbound: Some(c) };
    let moving = |kind| spent_id_run(kind, false);
    let resting = |kind| spent_id_run(kind, true);
    println!(
        "G-SPENT-ID: moving {:?}, at rest {:?}",
        moving(system_kind()),
        resting(system_kind())
    );
    assert_eq!(
        moving(system_kind()),
        vec![
            (vec![(b, vec![])], Some((free, b)), None, [1, 0, 0, 0]),
            (vec![(b, vec![])], Some((free, b)), None, [2, 0, 0, 0]),
            (vec![], Some((free, b)), None, [2, 1, 0, 0]),
            (
                vec![(c, vec![the_crate()])],
                Some((out, b)),
                None,
                [2, 1, 1, 0]
            ),
        ],
        "the moving crate: one id leaves with its thing or without it, never both"
    );
    assert_eq!(
        resting(system_kind()),
        vec![
            (vec![(b, vec![])], None, Some(b), [1, 0, 0, 0]),
            (vec![(b, vec![])], None, Some(b), [2, 0, 0, 0]),
            (vec![], None, Some(b), [2, 1, 0, 0]),
            (vec![(c, vec![])], None, Some(c), [2, 1, 0, 1]),
        ],
        "the crate at rest: the same rule, and it stays at rest"
    );
    assert_eq!(
        (moving(system_kind()), resting(system_kind())),
        (moving(planet_kind()), resting(planet_kind())),
        "G-IDENTICAL: both shard kinds read the same"
    );
}

/// G-ONE-ID's run, five ticks on one destination of the kind `kind`: the crate's batch B from System 8; B again with
/// no item; the promote of the first id; B with no item once more; an empty tick. Returns the flows toward the
/// orchestrator at each tick, and the counts (batches kept, copies promoted) with the crate's tier.
fn one_id_run(
    kind: NodeKind,
) -> (
    Vec<Vec<InterShardFlow>>,
    (u64, u64, Option<TransientStatus>),
) {
    let b = hand_over_b();
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let flows = vec![
        flows_to(&rig.tick(vec![batch_into_the_rig(b)]), ORCH),
        flows_to(&rig.tick(vec![batch_with(b, vec![])]), ORCH),
        flows_to(&rig.tick(vec![promote_of(b, rig_adopt(1))]), ORCH),
        flows_to(&rig.tick(vec![batch_with(b, vec![])]), ORCH),
        flows_to(&rig.tick(vec![]), ORCH),
    ];
    let kept = rig.world.resource::<StubStats>().transient_batches_kept;
    (flows, (kept, promoted(&rig), tier(&rig)))
}

/// ★ G-ONE-ID (one batch, one id at one shard; a review of 2c; the track's decision under PH30; the step 1 plan's
/// §3.64; ★ ADDED, written before its run). System 7's shard adopts the crate's hand-over B from System 8 (the rig's
/// first id). Then B comes again with no item: the source's shard restarted after its first re-ship, so its second
/// re-solicit finds no copy of the crate in B. The adopted copy is the crate's only copy. Required, all exact, tick by
/// tick, on a star system's and a planet's shard kind with equal readings (HR4):
/// 1. The batch: two acknowledgements of the first id (the adopt's, then the tick's re-drive).
/// 2. B with no item: two acknowledgements of the first id (the copy of B that waits here gives the id), and no keep.
/// 3. The promote of the first id: its proof "promoted", and nothing more (the crate is held).
/// 4. B with no item once more: nothing (a copy of B is held here, so the hand-over ended here; no keep).
/// 5. An empty tick: nothing.
/// 6. No keep counted; one promote; the crate `Held { None }`.
///
/// Predicted on today's rules: FAILS at item 2. E-3 again keeps B with a new id (the rig's second), so the tick
/// acknowledges the second id, then both ids. The saga takes the newest id, and its promote ends the keep with the
/// proof "ended", so the saga ends. The next acknowledgement of the first id then gets the discard: the crate's only
/// copy goes, counted as a late copy, not as a loss.
#[test]
fn g_one_id_a_batch_with_no_item_takes_the_id_of_its_waiting_copy_on_both_shard_kinds() {
    let system = one_id_run(system_kind());
    let planet = one_id_run(planet_kind());
    let b = hand_over_b();
    let a1 = rig_adopt(1);
    assert_eq!(
        system,
        (
            vec![
                vec![copy_adopted(b, a1), copy_adopted(b, a1)],
                vec![copy_adopted(b, a1), copy_adopted(b, a1)],
                vec![proof(b, a1, CopyOutcome::Promoted)],
                vec![],
                vec![],
            ],
            (0, 1, Some(TransientStatus::Held { outbound: None }))
        ),
        "one batch, one id at one shard"
    );
    assert_eq!(
        system, planet,
        "G-IDENTICAL: both shard kinds read the same"
    );
}

// ===================== slice 2's part 2d-2: the rows have a life, and the state answers =====================

/// What G-TWO-IDS reads of one case: the flows toward the orchestrator in the tick where B comes again, the crate's tier
/// and stay, the id under which the shard keeps B, and the counts of that tick (things adopted, batches kept).
type TwoIdsReading = (
    Vec<InterShardFlow>,
    Option<(TransientStatus, TransferId)>,
    Option<u64>,
    (u64, u64),
);

/// G-TWO-IDS's cases (a) and (b): the crate's copy of B waits at the shard as (B, a1).
fn a_copy_of_b_waits(rig: &mut Rig) {
    let _ = rig.tick(vec![batch_into_the_rig(hand_over_b())]);
}

/// G-TWO-IDS's cases (c) and (d): the shard keeps B, which moved no thing, as a1.
fn b_is_kept(rig: &mut Rig) {
    let _ = rig.tick(vec![batch_with(hand_over_b(), vec![])]);
}

/// The crate held at the shard in the stay `stay`.
fn hold_the_crate(rig: &mut Rig, stay: TransferId) {
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        the_crate(),
        Transient {
            pose: transient_pose(),
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_offset: LatticePos::ORIGIN,
            stay,
        },
    );
}

/// G-TWO-IDS's case (e): the shard is B's source and its destination. It took the crate back at its emit (rule E-1), so
/// the crate is held here in the stay B, and B has not come yet.
fn the_source_took_the_crate_back_in_b(rig: &mut Rig) {
    hold_the_crate(rig, hand_over_b());
}

/// G-TWO-IDS's case (f): B brought the crate here and its promote ended the hand-over: the crate is held in the stay B.
fn b_ended_here(rig: &mut Rig) {
    let _ = rig.tick(vec![batch_into_the_rig(hand_over_b())]);
    let _ = rig.tick(vec![promote_of(hand_over_b(), rig_adopt(1))]);
}

/// G-TWO-IDS's case (g): the crate is held here in another stay (the genesis stay).
fn the_crate_held_in_another_stay(rig: &mut Rig) {
    hold_the_crate(rig, GENESIS_STAY);
}

/// The crate's item, as System 8's shard ships it in B.
fn the_crate_s_item() -> Vec<TransientItem> {
    vec![TransientItem {
        entity: the_crate(),
        pose: transient_pose(),
        state: vec![],
    }]
}

/// G-TWO-IDS's one case at System 7's shard of the kind `kind`: the state that `prepare` makes, then an empty journal (the
/// rows of B left), then B with `items`. Returns its [`TwoIdsReading`] and the count of items refused in that tick
/// because their thing was here already.
fn two_ids_case(
    kind: NodeKind,
    prepare: fn(&mut Rig),
    items: Vec<TransientItem>,
) -> (TwoIdsReading, u64) {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    prepare(&mut rig);
    rig.world.insert_resource(AppliedSteps::default());
    let counts = |rig: &Rig| {
        let stats = rig.world.resource::<StubStats>();
        [
            stats.transients_adopted,
            stats.transient_batches_kept,
            stats.transient_items_already_here,
        ]
    };
    let before = counts(&rig);
    let sent = rig.tick(vec![batch_with(hand_over_b(), items)]);
    let after = counts(&rig);
    let owned = rig.world.resource::<OwnedTransients>();
    (
        (
            flows_to(&sent, ORCH),
            owned.0.get(&the_crate()).map(|t| (t.status, t.stay)),
            owned.2.kept_id(hand_over_b()),
            (after[0] - before[0], after[1] - before[1]),
        ),
        after[2] - before[2],
    )
}

/// ★ G-TWO-IDS (ONE BATCH, ONE ID AT ONE SHARD, ALSO AFTER ITS ROW LEFT; ruling PH49; the step 1 plan's §3.68 items 3 and
/// 10; written before its run). System 7's shard has no row of the crate's hand-over B from System 8 (its life ended),
/// and B comes. Required, all exact, case by case, on a star system's and a planet's shard kind (HR4):
/// - (a) a copy of B waits here as (B, a1), and B comes with its item: a1 is acknowledged (by the adopt, then by the
///   tick's re-drive), and nothing else changes;
/// - (b) the same, and B comes with no item: as (a);
/// - (c) the shard keeps B as a1, and B comes with no item: as (a);
/// - (d) the shard keeps B as a1, and B comes with its item: as (a), and the item does not land;
/// - (e) the crate is held here in the stay B, which this shard gave it (it is B's source too, rule E-1), and B comes
///   with no item for the first time: B is kept and acknowledged (E-3), so the hand-over ends;
/// - (f) the crate is held here in the stay B, and B comes with its item: nothing is sent and nothing changes;
/// - (g) the crate is held here in another stay, and B comes with its item: the item is refused and counted, and B is
///   kept and acknowledged (E-3: a counted refusal ends its hand-over).
///
/// Example: System 7 holds a crate's copy that waits as (B, a1), and B's row left after W ticks. The orchestrator asks
/// System 8 for B again, and System 8 has restarted, so it ships B with no item. System 7 must answer with a1. With a
/// second id the saga would promote a kept batch that holds no crate, and the crate's only copy would get its discard.
///
/// Predicted on today's code: (a), (e), (f) and (g) PASS; (b), (c) and (d) FAIL with a second id.
#[test]
fn g_two_ids_a_batch_whose_row_left_keeps_its_one_id() {
    let (b, a1) = (hand_over_b(), rig_adopt(1));
    let again = vec![copy_adopted(b, a1), copy_adopted(b, a1)];
    let waits = Some((
        TransientStatus::Arriving {
            batch: b,
            adopt: a1,
        },
        b,
    ));
    let held_in = |stay| Some((TransientStatus::Held { outbound: None }, stay));
    for kind in [system_kind(), planet_kind()] {
        let case = |prepare: fn(&mut Rig), items| two_ids_case(kind, prepare, items).0;
        assert_eq!(
            [
                ("a", case(a_copy_of_b_waits, the_crate_s_item())),
                ("b", case(a_copy_of_b_waits, vec![])),
                ("c", case(b_is_kept, vec![])),
                ("d", case(b_is_kept, the_crate_s_item())),
                ("e", case(the_source_took_the_crate_back_in_b, vec![])),
                ("f", case(b_ended_here, the_crate_s_item())),
                (
                    "g",
                    case(the_crate_held_in_another_stay, the_crate_s_item())
                ),
            ],
            [
                ("a", (again.clone(), waits, None, (0, 0))),
                ("b", (again.clone(), waits, None, (0, 0))),
                ("c", (again.clone(), None, Some(a1), (0, 0))),
                ("d", (again.clone(), None, Some(a1), (0, 0))),
                ("e", (again.clone(), held_in(b), Some(a1), (0, 1))),
                ("f", (vec![], held_in(b), None, (0, 0))),
                (
                    "g",
                    (again.clone(), held_in(GENESIS_STAY), Some(a1), (0, 1))
                ),
            ],
            "{kind:?}: one batch, one id at one shard, with no row"
        );
        assert_eq!(
            two_ids_case(kind, the_crate_held_in_another_stay, the_crate_s_item()).1,
            1,
            "{kind:?}: case (g)'s refused item is counted"
        );
    }
}

/// G-ROWS-DROP's part (a): a journal alone gets the steps `steps` (the local tick, the hand-over, the step), each in the
/// drain of its tick, and each drain ends with the rows' life `life`. Returns how many rows it holds after each of the
/// ticks `at`.
fn rows_at(steps: &[(u64, TransferId, u32)], life: u32, at: &[u64]) -> Vec<usize> {
    let mut journal = AppliedSteps::default();
    let last = at.iter().copied().max().unwrap_or(0);
    (1..=last)
        .filter_map(|tick| {
            for (_, transfer, step) in steps.iter().filter(|(comes, _, _)| *comes == tick) {
                let _ = journal.journal_step(*transfer, *step);
            }
            journal.end_of_drain(tick, life);
            at.contains(&tick).then(|| journal.len())
        })
        .collect()
}

/// ★ G-ROWS-DROP, PART (a) (THE JOURNAL ALONE; D3; rulings PH48 and PH49; the step 1 plan's §3.68 items 1 and 10). A gate
/// of a new property, so it has no red run; its control (no row ever leaves) FAILS. Required, all exact, with W = 256:
/// 1. Two rows of the hand-over 7 written at the local tick 10 and one row of the hand-over 8 written at tick 50: three
///    rows after tick 265, one after tick 266 (both rows of 7 left together), one after 305, none after 306 (each
///    hand-over has its own life).
/// 2. Two rows of 7 at tick 10, a new row of 7 at tick 100 and a redelivery of its first step at tick 200: three rows
///    after ticks 266 and 355, none after 356 (the life counts from the last NEW row; the redelivery changes nothing).
/// 3. W = 0 (disarmed, the unit rigs only): the rows of item 1 are all there after tick 2 570.
///
/// Example: the galaxy's shard writes the rows of a crate's batch at tick 10 and of its promote at tick 100. Both leave
/// at tick 356, although System 7's shard sent the batch again at tick 200.
///
/// Predicted: PASS.
#[test]
fn g_rows_drop_the_rows_of_one_hand_over_leave_together() {
    let (seven, eight) = (TransferId(7), TransferId(8));
    let two_hand_overs = [(10, seven, 8), (10, seven, 10), (50, eight, 8)];
    let renewed = [
        (10, seven, 8),
        (10, seven, 10),
        (100, seven, 11),
        (200, seven, 8),
    ];
    assert_eq!(
        (
            rows_at(&two_hand_overs, WAIT_TICKS, &[265, 266, 305, 306]),
            rows_at(&renewed, WAIT_TICKS, &[266, 355, 356]),
            rows_at(&two_hand_overs, 0, &[2_570]),
        ),
        (vec![3, 1, 1, 0], vec![3, 3, 0], vec![3]),
        "(each hand-over's own life, a new row starts it again, W = 0)"
    );
}

/// G-ROWS-DROP's part (b) on the shard kind `kind`: the crate's batch B comes at the local tick 10, and the shard ticks on
/// to tick 400. Returns the rows after tick 10, and the first tick after which the shard holds no row.
fn rows_run(kind: NodeKind) -> (usize, Option<u64>) {
    let mut rig = rig_with_rows_life(kind);
    rig.set_local_tick(COMES_AT);
    let _ = rig.tick(vec![batch_into_the_rig(hand_over_b())]);
    let rows = |rig: &Rig| rig.world.resource::<AppliedSteps>().len();
    let first = rows(&rig);
    let gone = (COMES_AT + 1..=400).find(|tick| {
        rig.set_local_tick(*tick);
        let _ = rig.tick(vec![]);
        rows(&rig) == 0
    });
    (first, gone)
}

/// ★ G-ROWS-DROP, PART (b) (THE ROWS' LIFE THROUGH A SHARD; D3; rulings PH48 and PH49; the step 1 plan's §3.68 items 1 and
/// 10; written before its run). The crate's batch comes at the local tick 10 and W is 256 ticks. Required, exact, on a
/// star system's and a planet's shard kind (HR4): one row after tick 10; the row is there after tick 265 and gone after
/// tick 266.
///
/// Example: a projectile crosses from System 8 into System 7. System 7 keeps the batch's row for W ticks (5.12 s at 50
/// Hz), so a second copy of the batch in that time changes nothing, and then the row leaves.
///
/// Predicted on today's code: FAILS (the row never leaves).
#[test]
fn g_rows_drop_a_hand_over_s_row_leaves_after_w_ticks() {
    assert_eq!(
        [rows_run(system_kind()), rows_run(planet_kind())],
        [(1, Some(266)); 2],
        "(the rows after the batch, the first tick with no row), on both shard kinds"
    );
}

/// G-ROWS-COST's one run: the mean wall time of a tick (in µs) that writes the rows of `a_tick` new hand-overs (three rows
/// each) and ends the drain of the three books that have a life. It runs 1 000 ticks after one life of the rows, so as many
/// hand-overs leave a tick as come, and the books hold their full load. The ids are real ones, made before the clock starts.
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn end_of_drain_us(a_tick: u32) -> f64 {
    const TIMED: u64 = 1_000;
    let warm_up = u64::from(WAIT_TICKS);
    let ids: Vec<Vec<TransferId>> = (0..warm_up + TIMED)
        .map(|tick| {
            (0..a_tick)
                .map(|n| {
                    let thing = EntityId::pack(EntityKind::Debris, 1, tick, n);
                    transient_batch_id(
                        DirectoryKey::Entity(thing),
                        RealmId::System(8),
                        Fence(1),
                        GENESIS_STAY,
                    )
                })
                .collect()
        })
        .collect();
    let mut rows = AppliedSteps::default();
    let mut pending = PendingCrossings::default();
    let mut placing = crate::stub::placing::PlacingSteps::default();
    let (mut stats, mut outbox) = (StubStats::default(), OutboundBox::default());
    let mut started = std::time::Instant::now();
    for (tick, new) in (0_u64..).zip(&ids) {
        if tick == warm_up {
            started = std::time::Instant::now();
        }
        for transfer in new {
            for step in [8, 10, 11] {
                let _ = rows.journal_step(*transfer, step);
            }
        }
        rows.end_of_drain(tick, WAIT_TICKS);
        pending.end_of_drain(tick, WAIT_TICKS, &mut stats);
        placing.end_of_drain(tick, WAIT_TICKS, ORCH, &mut stats, &mut outbox);
    }
    let spent = started.elapsed();
    assert_eq!(
        (rows.len(), pending.len(), placing.len()),
        (3 * a_tick as usize * WAIT_TICKS as usize, 0, 0),
        "the journal holds one life of the rows, and no step waits"
    );
    spent.as_secs_f64() * 1.0e6 / TIMED as f64
}

/// ★ G-ROWS-COST (THE COST OF THE ROWS' LIFE, PH35; the step 1 plan's §3.70 item 11: a reading in a release build on this
/// Mac, written before its run). The end of a drain in the three books that have a life, alone: at rest (no hand-over), and
/// with 20 new hand-overs a tick of three rows each and 20 that leave a tick (1 000 a second, all on one shard: 5 120
/// hand-overs and 15 360 rows held). Five runs of 1 000 ticks; the middle one is the reading, and the spread is the noise.
/// Tolerances: 1 µs a tick at rest, 100 µs a tick busy. Predicted: under 0.1 µs, and about 40 µs.
/// `cargo test --release -p vd-sim --lib g_rows_cost -- --ignored --nocapture`
///
/// Example: a battle at System 7's edge throws 1 000 shells a second into the galaxy. The galaxy's shard writes and drops
/// 60 rows a tick for them, and its tick keeps the rest of its 20 ms.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_rows_cost_the_end_of_a_drain_at_rest_and_at_a_thousand_hand_overs_a_second() {
    for (label, a_tick) in [("at rest", 0), ("busy", 20)] {
        let mut runs: Vec<f64> = (0..5).map(|_| end_of_drain_us(a_tick)).collect();
        runs.sort_by(f64::total_cmp);
        println!(
            "G-ROWS-COST, {label}: {a_tick} hand-overs a tick: {:.4} µs a tick (five runs {runs:.4?}, the spread {:.4} µs)",
            runs[2],
            runs[4] - runs[0]
        );
    }
}

/// The period in which a live saga sends its step again (the transfer's default, 8 ticks).
const REDRIVE_TICKS: u64 = 8;

/// G-SELF-FENCE-BACK's run on the shard kind `kind`, as the gate says. Returns the first tick after the loss at which the
/// shard acknowledges a copy of B, with the acknowledgements and the crate's tier (`None`: nothing up to tick 778).
fn self_fence_back_run(
    kind: NodeKind,
) -> Option<(u64, Vec<InterShardFlow>, Option<TransientStatus>)> {
    let realm = DirectoryKey::Realm(config().realm);
    let mut rig = rig_with_rows_life(kind);
    rig.set_local_tick(COMES_AT);
    let _ = rig.tick(vec![batch_into_the_rig(hand_over_b())]);
    let lost = COMES_AT + 2;
    rig.set_local_tick(lost);
    let _ = rig.tick(vec![head(realm, NodeId(77), Fence(2))]);
    assert_eq!(tier(&rig), None, "the shard dropped its waiting copy");
    rig.set_local_tick(lost + 1);
    let _ = rig.tick(vec![head(realm, SHARD, Fence(3))]);
    (lost + 2..=COMES_AT + 3 * u64::from(WAIT_TICKS)).find_map(|tick| {
        rig.set_local_tick(tick);
        let comes = (tick - lost).is_multiple_of(REDRIVE_TICKS);
        let delivery = [batch_into_the_rig(hand_over_b())]
            .into_iter()
            .filter(|_| comes)
            .collect();
        let acks: Vec<InterShardFlow> = flows_to(&rig.tick(delivery), ORCH)
            .into_iter()
            .filter(|flow| {
                matches!(
                    flow,
                    InterShardFlow::TransferAck(TransferAck::CopyAdopted { .. })
                )
            })
            .collect();
        (!acks.is_empty()).then(|| (tick, acks, tier(&rig)))
    })
}

/// ★ G-SELF-FENCE-BACK (THE LIFE COUNTS FROM THE LAST NEW ROW; ruling PH49; the step 1 plan's §3.68 items 1 and 10;
/// written before its run). System 7's shard adopts the crate's batch B as (B, a1) at the local tick 10. At tick 12 its
/// realm's head names another node, so it drops its waiting copy (the self-fence); at tick 13 the head names this shard
/// again. The saga's re-solicit brings B with its item again in each re-drive period (ticks 20, 28, …). Required, all
/// exact, on a star system's and a planet's shard kind (HR4): nothing is acknowledged up to tick 265 (the row says
/// "applied"); the row leaves at the end of tick 266's drain, and the next delivery (tick 268) lands the crate with a
/// new id a2 and acknowledges a2 (by the adopt, then by the tick's re-drive).
///
/// Predicted on today's code: FAILS (nothing in 3 × W ticks: the row never leaves, so the hand-over never ends).
#[test]
fn g_self_fence_back_a_batch_lands_again_after_its_row_s_life() {
    let (b, a2) = (hand_over_b(), rig_adopt(2));
    let landed = Some((
        268,
        vec![copy_adopted(b, a2), copy_adopted(b, a2)],
        Some(TransientStatus::Arriving {
            batch: b,
            adopt: a2,
        }),
    ));
    assert_eq!(
        [
            self_fence_back_run(system_kind()),
            self_fence_back_run(planet_kind())
        ],
        [landed.clone(), landed],
        "the crate lands at the first delivery after its row's life, on both shard kinds"
    );
}
