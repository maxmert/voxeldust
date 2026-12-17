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
#[test]
fn g_exit_3_the_source_ships_the_batch_again_on_the_re_solicit() {
    let b = hand_over_out();
    let again = || {
        InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: b,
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
                    // ★ CORRECTED: the tick's instant (the rig's clock), the place unchanged.
                    pose: StampedPose {
                        universe_tick: UniverseTick(100),
                        ..transient_pose()
                    },
                    state: vec![],
                }],
            },
        })
    };
    let departing = Some((TransientStatus::Departing { batch: b }, GENESIS_STAY));
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            re_solicit_at_rig(kind, false),
            (vec![again()], departing, (0, 0)),
            "{kind:?}: the source ships the batch again and keeps its copy"
        );
        assert_eq!(
            re_solicit_at_rig(kind, true),
            (vec![], departing, (0, 1)),
            "{kind:?}: a refused re-ship of a shipped copy ships nothing and keeps the copy (R1)"
        );
    }
}

/// What G-EXIT-3's source part reads at one shard kind: the flows to System 8's node, the crate's tier and stay, and
/// the counts (empty, refused). A named type for clippy's type complexity.
type SourceReading = (
    Vec<InterShardFlow>,
    Option<(TransientStatus, TransferId)>,
    (u64, u64),
);

/// G-EXIT-3's source part on the shard kind `kind`: System 7's shard holds the crate as `Departing { B }` (B the
/// hand-over out of System 7), with System 7's own region planted when `own` (so the conversion refuses), and the
/// re-solicit for B comes. Returns its [`SourceReading`].
fn re_solicit_at_rig(kind: NodeKind, own: bool) -> SourceReading {
    let mut source = Rig::with_config_and_kind(config(), kind);
    source.grant_realm();
    if own {
        *source.world.resource_mut::<RealmRegions>() =
            RealmRegions::new(vec![root_region(), own_region()]);
    }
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
/// realm lease `lease` and the realm roster `regions`. Returns its [`ReSolicitReading`].
fn re_solicit_case(
    status: Option<TransientStatus>,
    subject: DirectoryKey,
    lease: Option<Fence>,
    regions: &RealmRegions,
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
        &ledger_at(regions, 1.0 / cfg.tick_dt_s, clock.universe_tick),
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
            (vec![batch_out(vec![])], kept(held), (0, 1, 0, 0)),
            (vec![batch_out(vec![])], kept(arriving), (0, 1, 0, 0)),
            (vec![batch_out(vec![])], None, (0, 1, 0, 0)),
            (vec![batch_out(vec![])], kept(departing), (0, 1, 0, 0)),
        ],
        "case 2: no thing of this hand-over here, so the batch ships with no item"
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
            (vec![], kept(departing), (0, 0, 0, 1)),
            (vec![], kept(held_out), (0, 0, 0, 1)),
            (vec![batch_out(vec![])], Some((held, b)), (0, 1, 0, 0)),
        ],
        "case 4: a refused conversion: a copy that the hand-over shipped stays and nothing ships (R1); a copy not \
         shipped yet takes rule E-1"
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
