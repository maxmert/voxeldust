//! ★ PH33's GATES: A THING CROSSES AS ITS OWN BYTES; THE CROSSING CODE NAMES NO KIND (the physics track's step 1; the step 1
//! plan's §3.33, every gate and every tolerance written before the build and the run; the owner's word, 2026-12-14). Each
//! tolerance is exact: bit for bit, or a count. G-KIND-FENCE is in `tests/tests/crate_isolation.rs`; G-REHOME-RESTORE e
//! (the orchestrator ships the bytes) is in `vd-node`'s saga runtime tests.
//!
//! The rigs play the real messages: the destination's input slot, the directory's head, the crossing, the forward
//! re-home, the source's flush.

use super::*;
use crate::stub::drive::Ambient;
use crate::stub::walker::{Intent, Walker, WalkerRealm, walker_step};
use vd_core::occupant::{EVA_SUIT, HUMAN_BODY, Records, Suit};

/// The records of a player whose suit's switch is on (it pressed `X` once): the human body, the EVA suit engaged, the
/// parity on.
fn switched_on() -> Records {
    Records {
        body: HUMAN_BODY,
        suit: Some(Suit {
            rating: EVA_SUIT,
            engaged: Some(true),
        }),
        switch_seen: Some(true),
    }
}

/// The tick of the records that land in these rigs.
const RECORD_AT: UniverseTick = UniverseTick(200);

/// How a body went on that came down into the realm of the rig.
pub(super) const CAME_DOWN: crate::stub::WentOn = crate::stub::WentOn {
    turns: None,
    at_the_seam: true,
};

/// The walker that a landing makes of `records`: all of it from the records, in an arrival's state (no boost, no wait, no
/// hand-over; it holds, steps its gap and takes the realm's up; its suit's fire a reading not taken yet). ★ The records of
/// these rigs stand in this realm's own frame, so the thing came down into it, turns against the realm's own turn and flies
/// straight on beside the realm (F8-16a, the step 1 plan's §3.124 item 4).
fn arrival_of(records: Records) -> Walker {
    Walker {
        body: records.body,
        suit: records.suit,
        fires: false,
        boost: false,
        switch_seen: records.switch_seen,
        waits: false,
        hands_over: None,
        arrives: Some(RECORD_AT),
        catches_up: true,
        went_on: CAME_DOWN,
        flies_until: None,
        waited: None,
        takes_up: true,
        window_travel_m: None,
        looked: None,
        pressed_early: false,
    }
}

/// The walker that a re-home lands of `records` in these rigs: an arrival whose catch-up flag the walker system took in the
/// same tick. A re-home makes the thing Owned at once, so the walker system catches it up in that tick. Here the record's
/// tick (200) lies after the rigs' tick (100): the gap is "ahead", so no step runs (`takes_up` stays set). CORRECTED after
/// the first run (the step 1 plan's §3.34): the gates first read `arrival_of` here. A true gap: G-REHOME-RESTORE f and g
/// (`walker/seam.rs`).
fn stepped_arrival_of(records: Records) -> Walker {
    Walker {
        catches_up: false,
        ..arrival_of(records)
    }
}

/// A forward re-home of `subject` at `fence` from `NodeId(99)`, carrying `state`.
fn re_home_with(subject: EntityId, fence: Fence, state: ReHomeState) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReHome(ReHomeCmd {
            transfer: TransferId(7),
            universe_epoch: vd_core::EpochId(1),
            subject: DirectoryKey::Entity(subject),
            new_fence: fence,
            step_id: RE_HOME_STEP,
            state,
            source: NodeId(99),
        }),
    )
}

/// ★ Slice 2's part 2d: [`re_home_with`] as the orchestrator sends it at the directory's commit: the re-home, then its
/// subject's head, which names this shard at the re-home's fence. Each re-home of these gates that reaches its landing
/// is CORRECTED to it (the step 1 plan's §3.65 item 7, predicted before the run).
fn re_home_with_head(subject: EntityId, fence: Fence, state: ReHomeState) -> Vec<Inbound> {
    vec![
        re_home_with(subject, fence, state),
        head(DirectoryKey::Entity(subject), SHARD, fence),
    ]
}

/// The re-home's bytes and pose: the crossing's pose, and `records` written for the tests' subject.
fn pose_and(records: Records) -> ReHomeState {
    ReHomeState::PoseAndState {
        pose: crossing_pose(),
        state: records.blob(SUBJECT),
    }
}

/// Whether the shard claimed the re-home landed (its `PromoteAck`).
fn re_home_acked(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> bool {
    saga_ack_to_orch(
        sent,
        TransferControlAck::PromoteAck {
            transfer: TransferId(7),
        },
    )
}

/// A dot's place and facing as bits, for an exact compare: the frame, the tick, the cell, the offset, the velocity, the
/// facing, the up, the look's two angles and the swept prior.
#[allow(clippy::type_complexity)]
fn exact(
    dot: &Dot,
) -> (
    FrameRef,
    UniverseTick,
    I64Vec3,
    [u64; 3],
    [u64; 3],
    [u64; 4],
    [u64; 3],
    [u64; 2],
    LatticePos,
) {
    (
        dot.pose.frame,
        dot.pose.universe_tick,
        dot.pose.pos.cell(),
        dot.pose.pos.offset().to_array().map(f64::to_bits),
        dot.pose.vel.to_array().map(f64::to_bits),
        dot.pose.orient.to_array().map(f64::to_bits),
        dot.up.to_array().map(f64::to_bits),
        [dot.yaw.to_bits(), dot.pitch.to_bits()],
        dot.prev_offset,
    )
}

/// A destination of `kind` with the input slot open and the directory's head flipped: the slot waits for its crossing.
fn slot_on(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    rig
}

/// The session's dot on `rig`.
fn dot_on(rig: &Rig) -> Dot {
    rig.world.resource::<Dots>().0[&SESSION]
}

/// ★ G-NO-BUILT-THING a and b (§3.33 gates 2a, 2b). (a) The destination's input slot holds no state for its thing. (b) An
/// input that comes before the bytes waits, and the state stays `None`; when the bytes land the
/// state is all theirs. ★ CORRECTED at the riders' run (§3.52 item 5, §3.53): the landing applies the input kept before
/// the bytes once (the rule (x)), so the press made meanwhile turns the switch over at the landing, the boost is on and
/// the look enters the walker's sum; the next input with the same bits turns nothing (that check is unchanged).
/// ★ RESTATED (F8-16a, rule 18): before, the input also set the stick and the look of the slot itself, which the landing threw
/// away; now it waits and changes nothing here, as on a copy of an earlier stay, whose figure others see.
#[test]
fn g_no_built_thing_a_b_the_slot_holds_no_state_and_an_early_input_waits_for_it() {
    use vd_core::controls::{BOOST_INDEX, SUIT_SWITCH_INDEX, mask_of};
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let slot = dot_on(&rig);
    assert_eq!(
        (slot.walker, slot.landed(), slot.adopting),
        (None, false, true),
        "(a) the slot holds no state"
    );
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    let granted = dot_on(&rig);
    // (b) The player holds W with the boost and looks a quarter radian right and an eighth up; the parity is off (the
    // player pressed X during the crossing: the source last read it on).
    let _ = rig.tick(vec![input_msg_bits(
        6,
        Fence(1),
        [1.0, 0.0, 0.0],
        [0.25, 0.125],
        mask_of(BOOST_INDEX),
    )]);
    let early = dot_on(&rig);
    assert_eq!(
        (
            early.walk_stick,
            exact(&early),
            early.before_bytes,
            early.last_applied_seq,
            early.walker
        ),
        (
            None,
            exact(&granted),
            Some(crate::stub::BeforeBytes {
                bits: mask_of(BOOST_INDEX),
                look: [0.25, 0.125],
            }),
            Some(6),
            None
        ),
        "(b) the keys and the look wait; the state stays None"
    );
    let _ = rig.tick(vec![crossing_msg_with(
        TransferId(7),
        Fence(2),
        crossing_pose(),
        switched_on().blob(SUBJECT),
    )]);
    let landed = dot_on(&rig);
    // CORRECTED (§3.53): before the riders this check read the records' state untouched ("the early boost and parity
    // touched nothing"); now the landing applies the kept input once.
    let applied = Walker {
        boost: true,
        suit: Some(Suit {
            rating: EVA_SUIT,
            engaged: Some(false),
        }),
        switch_seen: Some(false),
        looked: Some(crate::stub::walker::Looked {
            from: crossing_pose().orient,
            yaw: 0.25,
            pitch: 0.125,
        }),
        ..arrival_of(switched_on())
    };
    assert_eq!(
        (landed.walker, landed.walk_stick),
        (Some(applied), None),
        "the bytes' state, with the early input applied once: the boost on, the switch turned over, the look kept"
    );
    let _ = rig.tick(vec![input_msg_bits(
        7,
        Fence(1),
        [0.0; 3],
        [0.0, 0.0],
        mask_of(BOOST_INDEX) & !mask_of(SUIT_SWITCH_INDEX),
    )]);
    let after = dot_on(&rig).walker();
    assert_eq!(
        (
            after.suit.map(|s| s.engaged),
            after.switch_seen,
            after.arrives,
            after.boost
        ),
        (Some(Some(false)), Some(false), None, true),
        "the next input with the same bits turns nothing: the press made during the crossing turned the switch once"
    );
}

/// ★ G-NO-BUILT-THING c with G-IDENTICAL (§3.33 gates 2c and 5): the crossing lands the thing's records bit for bit (the
/// body, the suit with its switch on, the parity), in an arrival's state, on a star system's shard and on a planet's shard
/// with equal results, bit for bit.
#[test]
fn g_no_built_thing_c_the_crossing_lands_the_records_bit_for_bit_on_two_shard_kinds() {
    let landed: Vec<_> = [system_kind(), planet_kind()]
        .into_iter()
        .map(|kind| {
            let mut rig = slot_on(kind);
            let sent = rig.tick(vec![crossing_msg_with(
                TransferId(7),
                Fence(2),
                crossing_pose(),
                switched_on().blob(SUBJECT),
            )]);
            let dot = dot_on(&rig);
            let stats = rig.world.resource::<StubStats>();
            (
                dot.walker,
                exact(&dot),
                acked(&sent, TransferId(7)),
                stats.crossings_applied,
                stats.crossing_records_refused + stats.crossing_kind_refused,
            )
        })
        .collect();
    assert_eq!(
        (landed[0].0, landed[0].2, landed[0].3, landed[0].4),
        (Some(arrival_of(switched_on())), true, 1, 0),
        "the star system's shard lands the records whole, in an arrival's state"
    );
    assert_eq!(
        landed[0], landed[1],
        "G-IDENTICAL: the planet's shard lands the same, bit for bit"
    );
}

/// ★ G-NO-BUILT-THING d (§3.33 gate 2d): the law does not step an occupant with no state. An owned occupant whose state has
/// not landed, holding `W`, keeps its pose bit for bit over 10 ticks, and each tick is counted. The step itself refuses
/// it too.
#[test]
fn g_no_built_thing_d_the_law_steps_no_occupant_with_no_state() {
    let mut rig = Rig::with_config_and_kind(config(), planet_kind());
    rig.grant_realm();
    insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    rig.world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION)
        .expect("the dot")
        .walker = None;
    let before = exact(&dot_on(&rig));
    for seq in 1..=10 {
        let _ = rig.tick(vec![input_msg(seq, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    }
    let after = dot_on(&rig);
    assert_eq!(
        (
            exact(&after),
            after.walk_stick,
            rig.world.resource::<StubStats>().occupants_without_state
        ),
        (before, Some([1.0, 0.0, 0.0]), 10),
        "the pose stays bit for bit, the stick is held, each tick is counted"
    );
    let mut stateless = after;
    let ambient = Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    };
    let realm = WalkerRealm {
        ambient: &ambient,
        ground: None,
        coming: false,
        instants: (0.0, 0.05),
        dt_s: 0.05,
        catching_up: false,
        spin: DVec3::ZERO,
        at_the_seam: false,
    };
    assert_eq!(
        (
            walker_step(&mut stateless, Intent::Hold, &realm),
            exact(&stateless)
        ),
        (None, exact(&after)),
        "the step refuses an occupant with no state and moves nothing"
    );
}

/// ★ G-NO-BUILT-THING e (§3.33 gate 2e): a flush for an occupant with no state ships nothing and is counted once (never
/// kept for a retry): the saga times out and aborts, and the source keeps the thing. ★ RESTATED (F8-16c, rule B-10): the
/// crossing is in flight here, so its flush is not refused as another hand-over's.
#[test]
fn g_no_built_thing_e_a_flush_with_no_state_ships_nothing_and_is_counted_once() {
    let mut rig = slot_on(NodeKind::StubShard);
    super::crossing::plant_crossing_in_flight(&mut rig, SUBJECT);
    let sent = rig.tick(vec![flush_msg(SUBJECT)]);
    let first = (
        to_orch(&sent),
        rig.world.resource::<StubStats>().flush_without_state,
        rig.world.resource::<PendingFlushes>().0.len(),
    );
    let sent = rig.tick(vec![]);
    assert_eq!(
        (
            first,
            to_orch(&sent),
            rig.world.resource::<StubStats>().flush_without_state
        ),
        ((vec![], 1, 0), vec![], 1),
        "nothing ships, counted once, never kept"
    );
}

/// ★ G-REHOME-RESTORE a with G-IDENTICAL (§3.33 gates 3a and 5): a re-home to a fresh target with the pose and the bytes
/// lands the thing's records bit for bit (a suit with its switch on), Owned at the re-home's fence, at the pose the re-home
/// placed — equal, bit for bit, to the place a pose-only re-home gives a held thing — on a star system's shard and on a
/// planet's shard with equal results.
#[test]
fn g_rehome_restore_a_a_fresh_target_lands_the_thing_from_its_bytes_on_two_shard_kinds() {
    let restored: Vec<_> = [system_kind(), planet_kind()]
        .into_iter()
        .map(|kind| {
            let mut rig = Rig::with_config_and_kind(config(), kind);
            rig.grant_realm();
            let sent = rig.tick(re_home_with_head(
                SUBJECT,
                Fence(2),
                pose_and(switched_on()),
            ));
            let dot = rig.world.resource::<Dots>().0[&SessionId(SUBJECT.0)];
            let stats = rig.world.resource::<StubStats>();
            (
                dot.walker,
                dot.authority,
                exact(&dot),
                re_home_acked(&sent),
                (stats.re_home_adopted, stats.re_home_flipped),
            )
        })
        .collect();
    assert_eq!(
        (restored[0].0, restored[0].1, restored[0].3, restored[0].4),
        (
            Some(stepped_arrival_of(switched_on())),
            Authority::Owned { fence: Fence(2) },
            true,
            (1, 0)
        ),
        "the fresh target lands the thing whole from its bytes"
    );
    assert_eq!(
        restored[0], restored[1],
        "G-IDENTICAL: the planet's shard lands the same, bit for bit"
    );
    // The place a pose-only re-home gives a held thing (its retained ghost flips in place).
    let mut held = Rig::with_config_and_kind(config(), system_kind());
    held.grant_realm();
    insert_owned_dot(&mut held, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    let _ = held.tick(vec![demote_msg(SUBJECT, Fence(2))]);
    let _ = held.tick(re_home_with_head(
        SUBJECT,
        Fence(3),
        ReHomeState::PoseOnly(crossing_pose()),
    ));
    assert_eq!(
        exact(&dot_on(&held)),
        restored[0].2,
        "the place the re-home placed, bit for bit"
    );
}

/// ★ G-REHOME-RESTORE b and c (§3.33 gates 3b, 3c): a pose alone to a fresh target builds nothing — no occupant, no ack,
/// counted, never journaled (a redelivery is refused again); bytes that do not restore the thing — records that do not
/// read, and (added at the build, before the run) a dropped block's and a hull's id with a player's records, which find no
/// occupant row — build nothing, ack nothing, and count each.
#[test]
fn g_rehome_restore_b_c_a_pose_alone_or_unreadable_bytes_build_nothing() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let pose_only = || re_home_with_head(SUBJECT, Fence(2), ReHomeState::PoseOnly(crossing_pose()));
    let first = rig.tick(pose_only());
    let again = rig.tick(pose_only());
    let block = EntityId::pack(EntityKind::DroppedBlock, 1, 2, 3);
    let hull = EntityId::pack(EntityKind::Ship, 1, 2, 4);
    let unreadable = rig.tick(re_home_with_head(
        SUBJECT,
        Fence(2),
        ReHomeState::PoseAndState {
            pose: crossing_pose(),
            state: vec![1, 2, 3],
        },
    ));
    let no_row = rig.tick(
        [block, hull]
            .into_iter()
            .flat_map(|thing| re_home_with_head(thing, Fence(2), pose_and(switched_on())))
            .collect(),
    );
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            rig.world.resource::<Dots>().0.len(),
            [&first, &again, &unreadable, &no_row].map(|sent| re_home_acked(sent)),
            stats.re_home_without_state,
            stats.re_home_redelivered,
            stats.re_home_state_refused,
            stats.re_home_adopted
        ),
        (0, [false; 4], 2, 0, 3, 0),
        "nothing is built, nothing is acked, each refusal is counted, the pose-only refusal is not journaled"
    );
}

/// ★ G-REHOME-RESTORE d (§3.33 gate 3d): the flip of a held thing. (d1) With the bytes, the retained ghost takes the
/// bytes' records. (d2) With the pose alone, it keeps its own. (d3) With the pose alone onto a held slot with no state, the
/// re-home refuses, counts it and builds nothing. (d4, added at the build before the run) With the bytes onto a held slot
/// with no state, the slot takes the bytes' records.
#[test]
fn g_rehome_restore_d_a_held_thing_flips_with_the_bytes_or_its_own_state_never_with_none() {
    let ghost = || {
        let mut rig = Rig::new();
        rig.grant_realm();
        insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
        let _ = rig.tick(vec![demote_msg(SUBJECT, Fence(2))]);
        rig
    };
    let own = crate::stub::walker::Walker::login(&config()).records();
    let mut d1 = ghost();
    let sent1 = d1.tick(re_home_with_head(
        SUBJECT,
        Fence(3),
        pose_and(switched_on()),
    ));
    let mut d2 = ghost();
    let sent2 = d2.tick(re_home_with_head(
        SUBJECT,
        Fence(3),
        ReHomeState::PoseOnly(crossing_pose()),
    ));
    let flipped = |rig: &Rig, sent: &[(NodeId, MsgClass, Vec<u8>)]| {
        let dot = dot_on(rig);
        (
            dot.walker,
            dot.authority,
            re_home_acked(sent),
            rig.world.resource::<StubStats>().re_home_flipped,
        )
    };
    let owned = Authority::Owned { fence: Fence(3) };
    assert_eq!(
        (flipped(&d1, &sent1), flipped(&d2, &sent2)),
        (
            (Some(stepped_arrival_of(switched_on())), owned, true, 1),
            (Some(stepped_arrival_of(own)), owned, true, 1)
        ),
        "(d1) the bytes' records; (d2) its own"
    );
    let mut d3 = slot_on(NodeKind::StubShard);
    let slot = dot_on(&d3);
    let sent3 = d3.tick(re_home_with_head(
        SUBJECT,
        Fence(3),
        ReHomeState::PoseOnly(crossing_pose()),
    ));
    let stats3 = d3.world.resource::<StubStats>();
    assert_eq!(
        (
            dot_on(&d3),
            re_home_acked(&sent3),
            stats3.re_home_without_state,
            stats3.re_home_adopted
        ),
        (slot, false, 1, 0),
        "(d3) a held slot with no state and a pose alone: refused, counted, unchanged"
    );
    let mut d4 = slot_on(NodeKind::StubShard);
    let sent4 = d4.tick(re_home_with_head(
        SUBJECT,
        Fence(3),
        pose_and(switched_on()),
    ));
    assert_eq!(
        flipped(&d4, &sent4),
        (Some(stepped_arrival_of(switched_on())), owned, true, 1),
        "(d4) a held slot with no state takes the bytes' records"
    );
}

/// ★ G-KIND-ROUTE (§3.33 gate 4): a durable crossing of a kind with no row (a dropped block) is refused at the receiver —
/// counted, not buffered, not acked, nothing adopted — and a player lands through the same call on the same shard. (A
/// hull's landing through the same call is the exterior's older gates, unchanged.) ★ CORRECTED (§3.35): in the real flow a
/// dropped block is transient and crosses by the batch, never on this envelope; here it stands for any durable crossing
/// of a kind with no row that a source did not keep (the source keeps one first: G-KIND-HELD).
#[test]
fn g_kind_route_a_kind_with_no_row_is_refused_and_a_player_lands_through_the_same_call() {
    let mut rig = slot_on(NodeKind::StubShard);
    let block = EntityId::pack(EntityKind::DroppedBlock, 1, 2, 3);
    let refused = rig.tick(vec![crossing_msg_of(
        block,
        TransferId(8),
        Fence(2),
        crossing_pose(),
        switched_on().blob(SUBJECT),
    )]);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.crossing_kind_refused,
            stats.crossing_records_refused,
            stats.crossings_buffered,
            stats.crossings_applied,
            acked(&refused, TransferId(8)),
            rig.world
                .resource::<Dots>()
                .0
                .values()
                .filter(|d| d.entity == block)
                .count()
        ),
        (1, 0, 0, 0, false, 0),
        "the dropped block finds no row: refused, counted, not buffered, not acked"
    );
    let landed = rig.tick(vec![crossing_msg_with(
        TransferId(7),
        Fence(2),
        crossing_pose(),
        switched_on().blob(SUBJECT),
    )]);
    assert_eq!(
        (
            acked(&landed, TransferId(7)),
            rig.world.resource::<StubStats>().crossings_applied,
            dot_on(&rig).walker
        ),
        (true, 1, Some(arrival_of(switched_on()))),
        "a player lands through the same call"
    );
}

// ===================== §3.35: the source keeps a thing whose kind has no row =====================

/// A durable thing whose kind has no row on the table of kinds (the step 1 plan's §3.35): a named construction.
fn construction() -> EntityId {
    EntityId::pack(EntityKind::NamedConstruction, 10, 1, 9)
}

/// What a source of `kind` does with a dot of `entity` inside its child realm (the dock forest), over its first decision
/// and one more dwell: the durable requests it sent, the kept count after the first decision and at the end, whether a
/// latch stands for it, and the dot's entity and authority at the end.
type OccupantLane = (usize, u64, u64, bool, Option<(EntityId, Authority)>);

fn occupant_lane(kind: NodeKind, entity: EntityId) -> OccupantLane {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    plant_dock_regions(&mut rig);
    insert_owned_dot(&mut rig, TRIG_SESSION, entity, DVec3::ZERO);
    rig.set_local_tick(2);
    let mut sent = rig.tick(vec![]);
    let first = rig.world.resource::<StubStats>().crossing_kind_held;
    for tick in 3..=2 + u64::from(config().boundary.k_dwell) {
        rig.set_local_tick(tick);
        sent.extend(rig.tick(vec![]));
    }
    let dot = rig
        .world
        .resource::<Dots>()
        .0
        .get(&TRIG_SESSION)
        .map(|d| (d.entity, d.authority));
    (
        crossing_requests(&sent).len(),
        first,
        rig.world.resource::<StubStats>().crossing_kind_held,
        rig.world
            .resource::<RequestInFlight>()
            .0
            .contains_key(&entity),
        dot,
    )
}

/// What a source of `kind` does with a driven child of `entity`, whose exterior this realm holds, when it leaves its
/// parent's bound: the exterior requests it sent, the kept count, and whether a latch stands for it.
fn exterior_lane(kind: NodeKind, entity: EntityId) -> (usize, u64, bool) {
    use super::containment::{drive_hull, exterior_requests, plant_escape_regions_with_hull};
    let hull = RealmId::Ship(entity);
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    plant_escape_regions_with_hull(&mut rig, hull);
    rig.world
        .resource_mut::<ExteriorAuthority>()
        .0
        .insert(hull, Fence(5));
    drive_hull(&mut rig, hull, DVec3::ZERO, DVec3::ZERO);
    rig.set_local_tick(2);
    let _ = rig.tick(vec![]);
    drive_hull(&mut rig, hull, DVec3::new(4500.0, 0.0, 0.0), DVec3::ZERO);
    rig.set_local_tick(3);
    let sent = rig.tick(vec![]);
    (
        exterior_requests(&sent).len(),
        rig.world.resource::<StubStats>().crossing_kind_held,
        rig.world
            .resource::<RequestInFlight>()
            .0
            .contains_key(&entity),
    )
}

/// ★ G-KIND-HELD a and b, with G-IDENTICAL (§3.35 gates 1, 2 and 4). (a) On the occupant's lane, a named construction
/// inside a child realm gets no request and no latch; its source keeps it, owned, and counts each decision: one at the
/// first, two after one more dwell. A player at the same place gets one request. (b) On the exterior's lane, a driven
/// named construction that leaves its parent's bound gets no request and no latch, and is counted; a hull gets one
/// request. Both on a star system's shard and on a planet's shard, with equal results.
#[test]
fn g_kind_held_a_b_the_source_keeps_a_kind_with_no_row_on_both_durable_lanes() {
    let player = EntityId::pack(EntityKind::Player, 10, 1, 9);
    let hull = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    let construction = construction();
    let run = |kind: NodeKind| {
        (
            occupant_lane(kind, construction),
            occupant_lane(kind, player),
            exterior_lane(kind, construction),
            exterior_lane(kind, hull),
        )
    };
    let system = run(system_kind());
    let planet = run(planet_kind());
    let owned = Authority::Owned { fence: Fence(1) };
    assert_eq!(
        system,
        (
            (0, 1, 2, false, Some((construction, owned))),
            (1, 0, 0, true, Some((player, owned))),
            (0, 1, false),
            (1, 0, true),
        ),
        "a star system's shard keeps the construction on both lanes; the player and the hull are requested once"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard decides as a star system's shard does"
    );
}

/// ★ G-KIND-BOTH-SIDES (§3.35 gate 3): for each kind, and for a tag no kind has, the receiver refuses a durable crossing by
/// its kind if and only if the table says it does not cross; on the occupant's lane, a thing of a durable class gets a
/// request if and only if the table says it crosses, and is kept (two decisions over the run) if and only if it does not.
/// A thing of a transient class takes the transient lane, as before: no durable request, nothing kept.
#[test]
fn g_kind_both_sides_the_source_keeps_exactly_what_the_receiver_refuses() {
    let unknown = EntityId(99u128 << 120);
    let entities: Vec<EntityId> = EntityKind::ALL
        .iter()
        .map(|kind| EntityId::pack(*kind, 10, 1, 9))
        .chain([unknown])
        .collect();
    for entity in entities {
        let crosses = crate::stub::kinds::crosses(entity);
        let durable = vd_core::entity_kind::durability_of(entity) == DurabilityClass::Durable;
        let mut rig = slot_on(NodeKind::StubShard);
        let _ = rig.tick(vec![crossing_msg_of(
            entity,
            TransferId(8),
            Fence(2),
            crossing_pose(),
            switched_on().blob(SUBJECT),
        )]);
        let refused = rig.world.resource::<StubStats>().crossing_kind_refused;
        let (requests, _, kept, _, _) = occupant_lane(NodeKind::StubShard, entity);
        assert_eq!(
            (refused, requests, kept),
            (
                u64::from(!crosses),
                usize::from(durable & crosses),
                2 * u64::from(durable & !crosses)
            ),
            "kind tag {}: the source keeps exactly what the receiver refuses",
            entity.kind_tag()
        );
    }
}

// ===================== F1: a hull's re-home lands from its exterior bytes =====================

/// The hull that F1's gates re-home, and its realm.
pub(super) fn re_homed_hull() -> (RealmId, EntityId) {
    let entity = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    (RealmId::Ship(entity), entity)
}

/// A forward re-home of `entity`'s exterior (`Ship`) key at `fence`, carrying `state`, as the orchestrator sends it (F1).
fn hull_re_home(transfer: u128, entity: EntityId, fence: Fence, state: ReHomeState) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReHome(ReHomeCmd {
            transfer: TransferId(transfer),
            universe_epoch: vd_core::EpochId(1),
            subject: DirectoryKey::Ship(entity),
            new_fence: fence,
            step_id: RE_HOME_STEP,
            state,
            source: NodeId(99),
        }),
    )
}

/// ★ Slice 2's part 2d: [`hull_re_home`] as the orchestrator sends it at the directory's commit: the re-home, then the
/// `Ship` key's head, which names this shard at the re-home's fence. The gates e, f and g are CORRECTED to it (the step
/// 1 plan's §3.65 item 7, predicted before the run).
fn hull_re_home_with_head(
    transfer: u128,
    entity: EntityId,
    fence: Fence,
    state: ReHomeState,
) -> Vec<Inbound> {
    vec![
        hull_re_home(transfer, entity, fence, state),
        head(DirectoryKey::Ship(entity), SHARD, fence),
    ]
}

/// The hull's flushed pose, in this realm's own frame (an upward hand-off ships it verbatim in the old parent's frame): 300
/// m out along x at 100 m/s along x, turned 0.6 rad about y, stamped two ticks before the rigs' tick (100).
fn hull_pose() -> StampedPose {
    let own_frame = config().frame;
    StampedPose {
        frame: own_frame,
        pos: LatticePos::from_metres(DVec3::new(300.0, 0.0, 0.0), own_frame.tier()),
        vel: DVec3::new(100.0, 0.0, 0.0),
        orient: DQuat::from_rotation_y(0.6),
        universe_tick: UniverseTick(98),
    }
}

/// The hull's exterior bytes, as its old parent flushed them: its region row (a shell of 20 m) and its spin.
fn hull_bytes(hull: RealmId) -> Vec<u8> {
    vd_wire::intershard::ExteriorState {
        region: region(hull, None, DVec3::ZERO, 20.0),
        spin: DVec3::new(0.0, 0.25, 0.0),
    }
    .encode()
}

/// A shard of `kind` that runs System 7 under the root: the old parent that a hull's re-home targets. It holds its own
/// store in memory, so an adopted hull's berth row (the row that a restart re-plants) can be read back (ADDED after F1's
/// run, the step 1 plan's §3.39 item 7).
fn hull_target(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    *rig.world
        .resource_mut::<crate::stub::exterior::RealmStore>() =
        crate::stub::exterior::RealmStore(Some(Box::new(crate::io::mem::MemStore::new())));
    rig
}

/// The berth rows in a target's own store, as (child, fence, offset in metres as bits): what a restart of the target
/// re-plants.
fn berth_rows(rig: &Rig) -> Vec<(RealmId, Fence, [u64; 3])> {
    rig.world
        .resource::<crate::stub::exterior::RealmStore>()
        .0
        .as_ref()
        .expect("the target holds a store")
        .scan(&crate::stub::built_store::berth_prefix())
        .into_iter()
        .map(|(_, row)| crate::stub::built_store::decode_berth(&row).expect("a berth row decodes"))
        .map(|berth| {
            (
                berth.child,
                berth.fence,
                berth.offset_m.to_array().map(f64::to_bits),
            )
        })
        .collect()
}

/// How many `PromoteAck`s for `transfer` went to the orchestrator.
fn re_home_acks(sent: &[(NodeId, MsgClass, Vec<u8>)], transfer: u128) -> usize {
    let ack = InterShardFlow::SagaAck(TransferControlAck::PromoteAck {
        transfer: TransferId(transfer),
    });
    to_orch(sent).into_iter().filter(|f| *f == ack).count()
}

/// What a target holds of the hull after a tick, as bits: its centre on the roster (this realm's child), its motion in the
/// moving children's book (velocity, spin, facing), its lease, whether its lineage is owed, the tick's acks, whether the
/// directory was asked who runs the hull, and the counts (`re_home_adopted`, `exterior_adopted`, `re_home_redelivered`).
type HullLanding = (
    Option<[u64; 3]>,
    Option<([u64; 3], [u64; 3], [u64; 4])>,
    Option<Fence>,
    bool,
    usize,
    bool,
    (u64, u64, u64),
);

fn hull_landing(rig: &Rig, hull: RealmId, sent: &[(NodeId, MsgClass, Vec<u8>)]) -> HullLanding {
    let tier = config().frame.tier();
    let centre = rig
        .world
        .resource::<RealmRegions>()
        .direct_child(OWN_REALM, hull)
        .map(|row| {
            row.center
                .in_parents_frame()
                .delta_m(LatticePos::ORIGIN, tier)
                .to_array()
                .map(f64::to_bits)
        });
    let driven = rig
        .world
        .resource::<crate::stub::authored::MovingChildren>()
        .integrator_book()
        .0
        .get(&hull)
        .map(|held| {
            (
                held.state.vel_mps().to_array().map(f64::to_bits),
                held.state.spin_radps().to_array().map(f64::to_bits),
                held.state.orient().to_array().map(f64::to_bits),
            )
        });
    let stats = rig.world.resource::<StubStats>();
    (
        centre,
        driven,
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        rig.world
            .resource::<crate::stub::lineage::LineageOwed>()
            .0
            .contains(&hull),
        re_home_acks(sent, 7),
        to_orch(sent).contains(&InterShardFlow::Directory(DirectoryOp::HeadRead {
            key: DirectoryKey::Realm(hull),
        })),
        (
            stats.re_home_adopted,
            stats.exterior_adopted,
            stats.re_home_redelivered,
        ),
    )
}

/// ★ G-HULL-REHOME e, with G-IDENTICAL (F1; the step 1 plan's §3.37 gate 4, written before the run): a re-home of a hull's
/// `Ship` key with its exterior bytes adopts the hull. It is on the roster as this realm's child and in the moving
/// children's book, stepped over its gap of two ticks (310 m); its lease is at the re-home's fence; its lineage is owed;
/// the directory is asked who runs it; one `PromoteAck` goes out; `re_home_adopted` and `exterior_adopted` are 1. A
/// redelivery acks again and adopts nothing more (`re_home_redelivered` 1). A star system's shard and a planet's shard
/// land the same, bit for bit.
///
/// ADDED after the run (the step 1 plan's §3.39 item 7, written before its own run): the target's own store holds exactly
/// one berth row, for the hull, at the re-home's fence, its offset the hull's centre on the roster bit for bit; the
/// redelivery leaves the rows as they are; both shard kinds write the same rows.
///
/// Example: the galaxy's shard dies after a hull's commit. The orchestrator re-homes the hull to System 7, which adopts it
/// as its child again from the bytes it flushed, and keeps its berth row so that a restart of System 7 re-plants it.
#[test]
fn g_hull_rehome_e_a_hulls_re_home_lands_it_from_its_exterior_bytes_on_two_shard_kinds() {
    let (hull, entity) = re_homed_hull();
    let land = |kind: NodeKind| {
        let mut rig = hull_target(kind);
        let state = || ReHomeState::PoseAndState {
            pose: hull_pose(),
            state: hull_bytes(hull),
        };
        let first = rig.tick(hull_re_home_with_head(7, entity, Fence(9), state()));
        let landed = hull_landing(&rig, hull, &first);
        let rows = berth_rows(&rig);
        let again = rig.tick(hull_re_home_with_head(7, entity, Fence(9), state()));
        (
            landed,
            hull_landing(&rig, hull, &again),
            rows,
            berth_rows(&rig),
        )
    };
    let system = land(system_kind());
    let planet = land(planet_kind());
    let (landed, again, rows, rows_again) = system.clone();
    assert_eq!(
        (
            landed.0.is_some(),
            landed.1.is_some(),
            landed.2,
            landed.3,
            landed.4,
            landed.5,
            landed.6
        ),
        (true, true, Some(Fence(9)), true, 1, true, (1, 1, 0)),
        "the hull is adopted as this realm's child, leased at the re-home's fence, its lineage owed, acked once"
    );
    let centre = landed.0.map(|bits| bits.map(f64::from_bits));
    let x = centre.map_or(f64::NAN, |c| c[0]);
    assert!(
        (x - 310.0).abs() < 1e-6,
        "stepped over its gap of two ticks at 100 m/s (0.05 s each): {centre:?}"
    );
    assert_eq!(
        landed
            .1
            .map(|(vel, spin, _)| (vel.map(f64::from_bits), spin.map(f64::from_bits))),
        Some(([100.0, 0.0, 0.0], [0.0, 0.25, 0.0])),
        "the speed and the spin the bytes and the pose stated, unchanged"
    );
    assert_eq!(
        (again.0.is_some(), again.2, again.4, again.5, again.6),
        (true, Some(Fence(9)), 1, false, (1, 1, 1)),
        "a redelivery acks again and adopts nothing more"
    );
    let want = vec![(hull, Fence(9), landed.0.unwrap_or_default())];
    assert_eq!(
        (&rows, &rows_again),
        (&want, &want),
        "one berth row for the hull at the re-home's fence, its offset the roster's centre bit for bit; the \
         redelivery writes no other row"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard lands the hull as a star system's shard does, bit for bit"
    );
}

/// ★ G-HULL-REHOME f (F1; the step 1 plan's §3.37 gate 4, written before the run): the refusals of a hull's re-home. A
/// player's id under a `Ship` key is refused (`re_home_state_refused`): no child, no occupant, no ack. The hull's key with
/// the pose alone is refused (`re_home_without_state`), with no ack. With unreadable bytes it is refused
/// (`exterior_arrival_refused`), with no ack, and is not journaled: a later redelivery with good bytes adopts the hull
/// (`re_home_redelivered` stays 0).
///
/// ADDED after the run (the step 1 plan's §3.39 item 7, written before its own run): the refusals write no berth row; the
/// good bytes write one, for the hull, at the re-home's fence.
///
/// Example: an old build's orchestrator re-homes a hull with its pose alone. System 7 builds nothing and does not ack, so
/// the saga re-drives; the hull lands only when its bytes come.
#[test]
fn g_hull_rehome_f_a_re_home_with_no_bytes_bad_bytes_or_no_child_row_lands_nothing() {
    let (hull, entity) = re_homed_hull();
    let player = EntityId::pack(EntityKind::Player, 10, 1, 9);
    let mut rig = hull_target(NodeKind::StubShard);
    let with_bytes = |bytes: Vec<u8>| ReHomeState::PoseAndState {
        pose: hull_pose(),
        state: bytes,
    };
    let no_row = rig.tick(hull_re_home_with_head(
        8,
        player,
        Fence(9),
        with_bytes(hull_bytes(hull)),
    ));
    let pose_only = rig.tick(hull_re_home_with_head(
        7,
        entity,
        Fence(9),
        ReHomeState::PoseOnly(hull_pose()),
    ));
    let unreadable = rig.tick(hull_re_home_with_head(
        7,
        entity,
        Fence(9),
        with_bytes(vec![1, 2, 3]),
    ));
    let refused = (
        re_home_acks(&no_row, 8),
        re_home_acks(&pose_only, 7),
        re_home_acks(&unreadable, 7),
        rig.world.resource::<Dots>().0.len(),
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        rig.world
            .resource::<RealmRegions>()
            .direct_child(OWN_REALM, hull)
            .is_some(),
        berth_rows(&rig).len(),
    );
    assert_eq!(
        refused,
        (0, 0, 0, 0, None, false, 0),
        "nothing lands, nothing is acked and no berth row is written"
    );
    let good = rig.tick(hull_re_home_with_head(
        7,
        entity,
        Fence(9),
        with_bytes(hull_bytes(hull)),
    ));
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            re_home_acks(&good, 7),
            rig.world
                .resource::<ExteriorAuthority>()
                .0
                .get(&hull)
                .copied(),
            (
                stats.re_home_state_refused,
                stats.re_home_without_state,
                stats.exterior_arrival_refused
            ),
            (
                stats.re_home_adopted,
                stats.exterior_adopted,
                stats.re_home_redelivered
            ),
            berth_rows(&rig)
                .into_iter()
                .map(|(child, fence, _)| (child, fence))
                .collect::<Vec<_>>(),
        ),
        (
            1,
            Some(Fence(9)),
            (1, 1, 1),
            (1, 1, 0),
            vec![(hull, Fence(9))]
        ),
        "each refusal counted once; the good bytes land the hull, as a first delivery, with its berth row"
    );
}

/// ★ G-HULL-REHOME g (F1; ADDED after the run, the step 1 plan's §3.39 item 7, written before its own run): a re-home of a
/// hull whose pose is in a frame that this realm cannot place lands nothing. `arrivals_unplaceable` is 1; no `PromoteAck`
/// goes out; the hull is not on the roster, not in the moving children's book and holds no lease; no berth row is
/// written; `re_home_adopted` and `exterior_adopted` stay 0.
///
/// Example: a re-home brings a hull back to System 7 with a pose in a planet's frame that System 7 does not hold. System 7
/// cannot say where the hull is, so it lands nothing and does not ack, and the saga re-drives.
#[test]
fn g_hull_rehome_g_a_re_home_whose_pose_this_realm_cannot_place_lands_nothing() {
    let (hull, entity) = re_homed_hull();
    let mut rig = hull_target(NodeKind::StubShard);
    let foreign = StampedPose {
        frame: FrameRef::PlanetCentered { planet_seed: 999 },
        ..hull_pose()
    };
    let sent = rig.tick(hull_re_home_with_head(
        7,
        entity,
        Fence(9),
        ReHomeState::PoseAndState {
            pose: foreign,
            state: hull_bytes(hull),
        },
    ));
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            stats.arrivals_unplaceable,
            re_home_acks(&sent, 7),
            rig.world
                .resource::<RealmRegions>()
                .direct_child(OWN_REALM, hull)
                .is_some(),
            rig.world
                .resource::<crate::stub::authored::MovingChildren>()
                .integrator_book()
                .0
                .contains_key(&hull),
            rig.world
                .resource::<ExteriorAuthority>()
                .0
                .get(&hull)
                .copied(),
            berth_rows(&rig).len(),
            (stats.re_home_adopted, stats.exterior_adopted),
        ),
        (1, 0, false, false, None, 0, (0, 0)),
        "a pose this realm cannot place lands nothing and is not acked"
    );
}

// ===================== F1b: the stale copy of a hull =====================

/// The node that F1b's heads name when they name another node: the galaxy's shard after the hull crossed to it, or a
/// dead static node that held the hull.
const OTHER_NODE: NodeId = NodeId(4);

/// The berth row that a shard of System 7 holds for the re-planted hull at `fence`: parked 40 m out along x in this
/// realm's own frame, upright, a shell of 20 m.
fn stale_berth(hull: RealmId, fence: Fence) -> vd_core::built::Berth {
    vd_core::built::Berth {
        child: hull,
        offset_m: DVec3::new(40.0, 0.0, 0.0),
        facing: DQuat::IDENTITY,
        bound: vd_core::geometry::Boundary::Shell { r: 20.0 },
        look: vd_core::geometry::Boundary::Shell { r: 20.0 },
        fence,
    }
}

/// Write the hull's berth row at `fence` into `file`, committed, as the hull's last parent left it.
fn put_stale_row(file: &crate::io::mem::MemStore, hull: RealmId, fence: Fence) {
    let mut file = file.clone();
    crate::io::Store::put(
        &mut file,
        &crate::stub::built_store::berth_key(hull),
        &crate::io::bytes(crate::stub::built_store::encode_berth(&stale_berth(
            hull, fence,
        ))),
    );
    crate::io::Store::commit(&mut file);
}

/// A shard of `kind` that runs System 7 and came back from its file (F1b, the step 1 plan's §3.40): the hull's region
/// is on its roster from the start, as the boot re-plants a berth row (a built child, 40 m out, a shell of 20 m). Its
/// store is `file` (none: a shard with no file). It holds its own realm head when `realm_held`, and the hull's lease at
/// `lease` (none: the boot's re-plant holds no lease).
pub(super) fn restarted(
    kind: NodeKind,
    hull: RealmId,
    file: Option<&crate::io::mem::MemStore>,
    realm_held: bool,
    lease: Option<Fence>,
) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
        region(hull, Some(OWN_REALM), DVec3::new(40.0, 0.0, 0.0), 20.0),
    ])
    .with_own_realm(OWN_REALM);
    *rig.world
        .resource_mut::<crate::stub::exterior::RealmStore>() = crate::stub::exterior::RealmStore(
        file.map(|f| Box::new(f.clone()) as Box<dyn crate::io::Store + Send + Sync>),
    );
    if realm_held {
        rig.grant_realm();
    }
    if let Some(fence) = lease {
        rig.world
            .resource_mut::<ExteriorAuthority>()
            .0
            .insert(hull, fence);
    }
    rig
}

/// What a shard holds of the hull after a tick (F1b): on its roster, in its moving children's book, the berth row's
/// bytes in its file, its lease, the two counts, and whether it asked for the hull's key on that tick.
#[derive(Clone, Debug, PartialEq)]
struct StaleOutcome {
    on_roster: bool,
    in_book: bool,
    row: Option<Vec<u8>>,
    lease: Option<Fence>,
    stale_released: u64,
    restamped: u64,
    asks: bool,
}

/// Read [`StaleOutcome`] from `rig` after a tick that sent `sent`.
fn stale_outcome(
    rig: &Rig,
    hull: RealmId,
    entity: EntityId,
    sent: &[(NodeId, MsgClass, Vec<u8>)],
) -> StaleOutcome {
    let stats = rig.world.resource::<StubStats>();
    let ask = InterShardFlow::Directory(DirectoryOp::LeaseGrant {
        key: DirectoryKey::Ship(entity),
        owner: AuthorityRef::Shard(SHARD),
        fence: Fence::GENESIS.next(),
    });
    StaleOutcome {
        on_roster: rig
            .world
            .resource::<RealmRegions>()
            .direct_child(OWN_REALM, hull)
            .is_some(),
        in_book: rig
            .world
            .resource::<crate::stub::authored::MovingChildren>()
            .integrator_book()
            .0
            .contains_key(&hull),
        row: rig
            .world
            .resource::<crate::stub::exterior::RealmStore>()
            .0
            .as_ref()
            .and_then(|store| store.get(&crate::stub::built_store::berth_key(hull)))
            .map(|row| row.to_vec()),
        lease: rig
            .world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        stale_released: stats.exterior_stale_released,
        restamped: stats.berth_restamped,
        asks: to_orch(sent).contains(&ask),
    }
}

/// The directory's head of the hull's `Ship` key: held by `node` at `fence`, locked by a transfer when `locked`; `None`
/// node: no record (the key was revoked).
pub(super) fn ship_head(
    entity: EntityId,
    node: Option<NodeId>,
    fence: u64,
    locked: bool,
) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Ship(entity),
            record: node.map(|n| vd_wire::seams::directory::OwnerRecord {
                authority: AuthorityRef::Shard(n),
                fence: Fence(fence),
                lease_expires: UniverseTick(1_000),
                in_transfer: locked.then_some(TransferId(77)),
            }),
        }),
    )
}

/// One reply to a restarted shard (F1b): a quiet tick, the state BEFORE; the reply's tick; a quiet tick, the state
/// AFTER (whether the shard asks for the key again is read on the quiet tick after the reply).
fn one_head(
    rig: &mut Rig,
    hull: RealmId,
    entity: EntityId,
    head: Inbound,
) -> (StaleOutcome, StaleOutcome) {
    let quiet = rig.tick(vec![]);
    let before = stale_outcome(rig, hull, entity, &quiet);
    let _ = rig.tick(vec![head]);
    let quiet = rig.tick(vec![]);
    (before, stale_outcome(rig, hull, entity, &quiet))
}

/// What a release leaves of the hull, from the state `before` the reply: nothing on the roster, in the book or in the
/// file, no lease, the release counted, and no request for the key.
fn released(before: &StaleOutcome) -> StaleOutcome {
    StaleOutcome {
        on_roster: false,
        in_book: false,
        row: None,
        lease: None,
        stale_released: 1,
        asks: false,
        ..before.clone()
    }
}

/// ★ G-STALE-HULL rows 1–6 (F1b; the step 1 plan's §3.40, every tolerance written before the run): a re-planted hull
/// with no lease is released only when its realm holds its own realm head, the head names another node with no lock,
/// and the head's fence is past the larger of the row's fence and `GENESIS.next()`. Else the shard keeps today's rule:
/// the hull and its row stay bit for bit, and the shard asks for the key again. G-IDENTICAL on two shard kinds.
///
/// Example: System 7 comes back from its file with the hull that flew on to the galaxy. The directory says that the
/// galaxy holds it at fence 10, past the row's fence 9: System 7 releases its copy and deletes the row (row 2). When the
/// directory names the dead static node at the row's own fence 9, System 7 keeps the row (row 4).
#[test]
fn g_stale_hull_1_to_6_a_re_planted_hull_is_released_only_past_its_rows_fence_with_its_realm_held_and_no_lock()
 {
    let (hull, entity) = re_homed_hull();
    let row = |kind: NodeKind, row: u64, realm_held: bool, head: (u64, bool)| {
        let file = crate::io::mem::MemStore::new();
        put_stale_row(&file, hull, Fence(row));
        let mut rig = restarted(kind, hull, Some(&file), realm_held, None);
        one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), head.0, head.1),
        )
    };
    let rows = |kind: NodeKind| {
        [
            row(kind, 0, false, (1, false)),
            row(kind, 9, true, (10, false)),
            row(kind, 9, true, (10, true)),
            row(kind, 9, true, (9, false)),
            row(kind, 0, true, (1, false)),
            row(kind, 9, true, (2, false)),
        ]
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    for (n, (before, _)) in system.iter().enumerate() {
        assert_eq!(
            (
                before.on_roster,
                before.row.is_some(),
                before.lease,
                before.asks
            ),
            (true, true, None, true),
            "row {}: the boot's re-plant holds the hull and its row with no lease, and asks for the key",
            n + 1
        );
    }
    let [one, two, three, four, five, six] = &system;
    assert_eq!(
        one.1, one.0,
        "row 1: the realm head not held, so the shard decides nothing"
    );
    assert_eq!(
        two.1,
        released(&two.0),
        "row 2: the galaxy holds it past the row's fence: released"
    );
    assert_eq!(
        three.1, three.0,
        "row 3: a transfer locks the head, so the shard decides nothing"
    );
    assert_eq!(
        four.1, four.0,
        "row 4: the dead static node at the row's own fence: kept"
    );
    assert_eq!(
        five.1, five.0,
        "row 5: fence 1 is not past the floor GENESIS.next(): kept"
    );
    assert_eq!(
        six.1, six.0,
        "row 6: the RESIDUE R1, a fence that started again: kept"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard decides each row as a star system's shard does"
    );
}

/// ★ G-STALE-HULL rows 7–8 (F1b; the step 1 plan's §3.40): the lease affirmed at another fence re-stamps the row's
/// fence, every other field bit for bit (row 7). After a restart from that file, a head that names another node at the
/// next fence releases the hull (row 8). G-IDENTICAL on two shard kinds.
///
/// Example: System 7 adopted the hull at fence 9 and restarted; the reaper revoked the key, and System 7 got it again at
/// fence 1. It writes fence 1 into its row. The hull flies to the galaxy (fence 2), System 7 dies before its demote and
/// comes back: the head says "the galaxy at 2", past the row's 1, so System 7 releases its copy.
#[test]
fn g_stale_hull_7_8_the_lease_re_stamps_the_rows_fence_and_a_later_crossing_releases_the_copy() {
    let (hull, entity) = re_homed_hull();
    let rows = |kind: NodeKind| {
        let file = crate::io::mem::MemStore::new();
        put_stale_row(&file, hull, Fence(9));
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let seven = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(SHARD), 1, false),
        );
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let eight = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), 2, false),
        );
        (seven, eight)
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    let ((seven_before, seven), (eight_before, eight)) = system.clone();
    let restamped_row = crate::stub::built_store::encode_berth(&stale_berth(hull, Fence(1)));
    assert_eq!(
        seven,
        StaleOutcome {
            row: Some(restamped_row.clone()),
            lease: Some(Fence(1)),
            restamped: 1,
            asks: false,
            ..seven_before
        },
        "row 7: the lease at fence 1; the row's fence 1 and every other field bit for bit; counted once"
    );
    assert_eq!(
        eight_before.row,
        Some(restamped_row),
        "row 8: the restart re-plants the re-stamped row"
    );
    assert_eq!(
        eight,
        released(&eight_before),
        "row 8: the galaxy at 2, past the row's 1: released"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard re-stamps and releases as a star system's shard does"
    );
}

/// ★ G-STALE-HULL rows 9, 10 and 13 (F1b; the step 1 plan's §3.40): with no berth row, or with no file at all, the
/// shard makes no row and deletes nothing. A head that names another node keeps the hull; a head that names this shard
/// gives the lease and writes no row. G-IDENTICAL on two shard kinds.
///
/// Example: a shard with no file holds the hull on its roster. The directory says that the galaxy holds it: the shard
/// keeps today's rule. The directory says that the shard holds it: the shard takes the lease and writes nothing.
#[test]
fn g_stale_hull_9_10_13_with_no_row_or_no_file_the_shard_makes_and_deletes_no_row() {
    let (hull, entity) = re_homed_hull();
    let rows = |kind: NodeKind| {
        let file = crate::io::mem::MemStore::new();
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let nine = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), 10, false),
        );
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let ten = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(SHARD), 1, false),
        );
        let mut rig = restarted(kind, hull, None, true, None);
        let thirteen_other = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), 10, false),
        );
        let thirteen_self = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(SHARD), 1, false),
        );
        (nine, ten, thirteen_other, thirteen_self)
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    let (nine, ten, thirteen_other, thirteen_self) = system.clone();
    assert_eq!(
        nine.1, nine.0,
        "row 9: no row, so the shard decides nothing"
    );
    assert_eq!(
        ten.1,
        StaleOutcome {
            lease: Some(Fence(1)),
            asks: false,
            ..ten.0.clone()
        },
        "row 10: the lease at fence 1 and no row made"
    );
    assert_eq!(
        thirteen_other.1, thirteen_other.0,
        "row 13: no file, so the shard decides nothing"
    );
    assert_eq!(
        thirteen_self.1,
        StaleOutcome {
            lease: Some(Fence(1)),
            asks: false,
            ..thirteen_self.0.clone()
        },
        "row 13: no file, the lease at fence 1"
    );
    assert_eq!(
        (ten.1.row, thirteen_self.1.row),
        (None, None),
        "rows 10 and 13: no row made"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard does nothing more than a star system's shard"
    );
}

/// ★ G-STALE-HULL rows 11, 12 and 14 (F1b; the step 1 plan's §3.40): a held lease with a late head drops only the lease
/// (row 11); a head that names this shard at the row's own fence gives the lease and leaves the row bit for bit (row 12:
/// the realm's own restart under the same node id); an absent head keeps today's rule (row 14). G-IDENTICAL on two
/// shard kinds.
///
/// Example: System 7 restarts under its own node id. The directory still names System 7 at fence 6, the row's fence:
/// System 7 takes the lease and writes nothing (row 12).
///
/// ★ ROW 11 CORRECTED BY F7-4 (ruling PH66; the step 1 plan's §3.96 item 8; FAILED, NOT PREDICTED, at F7-4's build): a
/// head of another node at fence 7 is never late against a lease held at fence 6, as a key's fences only grow (F7-3).
/// It says that the directory gave the hull to another node after this realm's lease, and no crossing of the hull is in
/// flight here, so the stale holder's rule (`stub::stale`) releases the hull at this head. Before, the head dropped the
/// lease only, the hull asked again, and F1b's release came at the second head: the same end, one round trip later.
#[test]
fn g_stale_hull_11_12_14_a_held_lease_the_own_restart_and_an_absent_head_keep_todays_rule() {
    let (hull, entity) = re_homed_hull();
    let rows = |kind: NodeKind| {
        let row = |fence: u64| {
            let file = crate::io::mem::MemStore::new();
            put_stale_row(&file, hull, Fence(fence));
            file
        };
        let file = row(6);
        let mut rig = restarted(kind, hull, Some(&file), true, Some(Fence(6)));
        let eleven = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), 7, false),
        );
        let file = row(6);
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let twelve = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(SHARD), 6, false),
        );
        let file = row(9);
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let fourteen = one_head(&mut rig, hull, entity, ship_head(entity, None, 0, false));
        (eleven, twelve, fourteen)
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    let (eleven, twelve, fourteen) = system.clone();
    assert_eq!(
        (eleven.0.lease, eleven.0.asks),
        (Some(Fence(6)), false),
        "row 11: the lease held at fence 6 before the head, so the shard asks nothing"
    );
    assert_eq!(
        eleven.1,
        StaleOutcome {
            on_roster: false,
            in_book: false,
            row: None,
            lease: None,
            stale_released: 0,
            restamped: 0,
            asks: false,
        },
        "row 11 (F7-4): a head of another node at a newer fence than the held lease releases the hull and its row at \
         once (the stale holder's rule, not F1b's counter), and the shard asks nothing"
    );
    assert_eq!(
        twelve.1,
        StaleOutcome {
            lease: Some(Fence(6)),
            asks: false,
            ..twelve.0.clone()
        },
        "row 12: the own restart: the lease at the row's fence, the row bit for bit, no re-stamp"
    );
    assert_eq!(
        fourteen.1, fourteen.0,
        "row 14: an absent head keeps today's rule"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard keeps today's rule as a star system's shard does"
    );
}

/// ★ G-STALE-HULL row 15 (ADDED after the red run, before the cure's run; the step 1 plan's §3.40): a second head
/// after the release finds no child on the roster and changes nothing: no second release, no row made, no request.
/// G-IDENTICAL on two shard kinds.
///
/// Example: two replies to System 7's requests name the galaxy at fence 10. The first releases the stale hull; the
/// second finds nothing to release.
#[test]
fn g_stale_hull_15_a_second_head_after_the_release_changes_nothing() {
    let (hull, entity) = re_homed_hull();
    let rows = |kind: NodeKind| {
        let file = crate::io::mem::MemStore::new();
        put_stale_row(&file, hull, Fence(9));
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let first = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), 10, false),
        );
        let second = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(OTHER_NODE), 10, false),
        );
        (first, second)
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    let (first, second) = system.clone();
    assert_eq!(
        first.1,
        released(&first.0),
        "the first head releases the stale hull"
    );
    assert_eq!(second.1, first.1, "the second head changes nothing");
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard does as a star system's shard does"
    );
}

// ===================== F1b CORRECTED (the step 1 plan's §3.43): the re-stamp's writes =====================

/// ★ G-STALE-HULL rows 16 and 17 (F1b CORRECTED; the step 1 plan's §3.43, each tolerance written before the run): the
/// re-stamp writes nothing when the write would change no decision. Row 16: a hull built in place keeps its row at fence
/// 0 at its first lease, fence 1 (the release's test reads both as 1). Row 17: a reply for a lease that the realm
/// already holds re-stamps nothing, so a staged write that the store does not show yet is never written twice.
/// G-IDENTICAL on two shard kinds.
///
/// Example: System 7 boots with a hull that its ship builder put in place at fence 0. The directory gives System 7 the
/// lease at fence 1: System 7 takes the lease and leaves the row as it is.
#[test]
fn g_stale_hull_16_17_a_first_lease_over_fence_0_and_a_lease_already_held_write_no_row() {
    let (hull, entity) = re_homed_hull();
    let rows = |kind: NodeKind| {
        let file = crate::io::mem::MemStore::new();
        put_stale_row(&file, hull, Fence(0));
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        let sixteen = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(SHARD), 1, false),
        );
        let file = crate::io::mem::MemStore::new();
        put_stale_row(&file, hull, Fence(9));
        let mut rig = restarted(kind, hull, Some(&file), true, Some(Fence(1)));
        let seventeen = one_head(
            &mut rig,
            hull,
            entity,
            ship_head(entity, Some(SHARD), 1, false),
        );
        (sixteen, seventeen)
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    let ((sixteen_before, sixteen), (seventeen_before, seventeen)) = system.clone();
    assert_eq!(
        sixteen_before.row,
        Some(crate::stub::built_store::encode_berth(&stale_berth(
            hull,
            Fence(0)
        ))),
        "row 16: the row at fence 0 before the reply"
    );
    assert_eq!(
        sixteen,
        StaleOutcome {
            lease: Some(Fence(1)),
            asks: false,
            ..sixteen_before.clone()
        },
        "row 16: the lease at fence 1; the row bit for bit at fence 0; no re-stamp counted"
    );
    assert_eq!(
        seventeen_before.lease,
        Some(Fence(1)),
        "row 17: the lease held at fence 1 before the reply"
    );
    assert_eq!(
        seventeen_before.row,
        Some(crate::stub::built_store::encode_berth(&stale_berth(
            hull,
            Fence(9)
        ))),
        "row 17: the row at fence 9 before the reply"
    );
    assert_eq!(
        seventeen, seventeen_before,
        "row 17: a reply for a lease already held changes nothing"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard writes as a star system's shard writes"
    );
}

/// What G-ROW-FOLLOWS reads after one head: the fence in the hull's berth row, the lease that the realm holds, and the
/// re-stamps so far.
type RowReading = (Option<Fence>, Option<Fence>, u64);

/// One head of the hull's key in the gates of its berth row: the node that it names (none: the directory has no record of
/// the key), and its fence.
type RowHead = (Option<NodeId>, u64);

/// One run of G-ROW-FOLLOWS on a shard of the kind `kind`: System 7 holds the hull's lease at fence 9 with its berth
/// row at fence 9, and the hull's heads come one a tick. The reading at the start and after each head.
fn row_follows_run(kind: NodeKind) -> Vec<RowReading> {
    let (hull, entity) = re_homed_hull();
    let file = crate::io::mem::MemStore::new();
    put_stale_row(&file, hull, Fence(9));
    let mut rig = restarted(kind, hull, Some(&file), true, Some(Fence(9)));
    let read = |rig: &mut Rig, inbound: Vec<Inbound>| -> RowReading {
        let sent = rig.tick(inbound);
        let now = stale_outcome(rig, hull, entity, &sent);
        let row = now.row.map(|row| {
            crate::stub::built_store::decode_berth(&row)
                .expect("the hull's own row reads back")
                .fence
        });
        (row, now.lease, now.restamped)
    };
    let heads: [RowHead; 7] = [
        (Some(OTHER_NODE), 8),
        (None, 0),
        (Some(SHARD), 10),
        (Some(SHARD), 12),
        (Some(SHARD), 12),
        (Some(SHARD), 10),
        (Some(OTHER_NODE), 11),
    ];
    let mut readings = vec![read(&mut rig, vec![])];
    for (node, fence) in heads {
        readings.push(read(&mut rig, vec![ship_head(entity, node, fence, false)]));
    }
    readings
}

/// ★ G-ROW-FOLLOWS (F8-13; ruling PH83; the step 1 plan's §3.114 gate 8, written before its run; D-PHYS-1 (iiiiiii)):
/// the hull's berth row takes the fence of each lease that this realm takes, given or raised. System 7 holds the lease
/// and the row at fence 9.
/// - A late head of another node at fence 8 changes nothing.
/// - A head with no record takes the lease; the row stays at 9. This shard's head at fence 10 gives the lease again, and
///   the row takes 10. This shard's head at fence 12 raises the lease, and the row takes 12.
/// - The same head again, a late one at fence 10, and a late head of another node at fence 11 change nothing.
///
/// On two shard kinds (HR4). Predicted on the scaffold: FAILS at the head that raises the lease (the row stays).
///
/// ★ THE HEADS CORRECTED after the second review of F8-13's code (§3.114 item 9 (h), written before its run): the first
/// form took the lease with the late head of another node at fence 8 and gave it back at fence 6. A key's fences only
/// grow, so that head is older than the lease that this realm holds, and it must take nothing. Predicted before that
/// cure: FAILS after the heads of another node at fence 8 and at fence 11 (the lease is gone).
///
/// **Example.** A ship stands parked in System 7. Its key's record is lost and given again, and one old answer that names
/// the galaxy comes late. After them System 7's own file says the fence of the lease that System 7 holds, so System 7's
/// next restart keeps its ship and no older copy of it.
#[test]
fn g_row_follows_the_berth_row_takes_the_fence_of_each_lease_given_or_raised() {
    let (nine, ten, twelve) = (Some(Fence(9)), Some(Fence(10)), Some(Fence(12)));
    let wanted: Vec<RowReading> = vec![
        (nine, nine, 0),
        (nine, nine, 0),
        (nine, None, 0),
        (ten, ten, 1),
        (twelve, twelve, 2),
        (twelve, twelve, 2),
        (twelve, twelve, 2),
        (twelve, twelve, 2),
    ];
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            row_follows_run(kind),
            wanted,
            "{name}: (the row's fence, the lease, the re-stamps) at the start; after another node's late head at 8; \
             after a head with no record; after this shard's heads at 10, 12, 12 and 10; after another node's at 11"
        );
    }
}

/// The rows of a [`LateFile`] that no read shows yet: those staged since its last commit, and its last commit's own.
#[derive(Default)]
struct LateRows {
    staged: Vec<(Vec<u8>, Option<crate::io::Bytes>)>,
    flying: Vec<(Vec<u8>, Option<crate::io::Bytes>)>,
}

/// A file whose newest batch is not on the disk yet, as the production store's is right after each commit: a read shows
/// the rows on the disk alone, and a commit first waits for the batch before it. The newest batch lands at the next
/// commit, at a flush or at [`LateFile::land`]. Test code only.
#[derive(Clone, Default)]
struct LateFile {
    disk: crate::io::mem::MemStore,
    late: std::sync::Arc<std::sync::Mutex<LateRows>>,
}

impl LateFile {
    /// The newest batch reaches the disk.
    fn land(&self) {
        let flying = std::mem::take(&mut self.late.lock().expect("one thread").flying);
        let mut disk = self.disk.clone();
        for (key, row) in flying {
            match row {
                Some(row) => crate::io::Store::put(&mut disk, &key, &row),
                None => crate::io::Store::delete(&mut disk, &key),
            }
        }
        crate::io::Store::commit(&mut disk);
    }
}

impl crate::io::Store for LateFile {
    fn put(&mut self, key: &[u8], value: &crate::io::Bytes) {
        let row = (key.to_vec(), Some(value.clone()));
        self.late.lock().expect("one thread").staged.push(row);
    }

    fn delete(&mut self, key: &[u8]) {
        self.late
            .lock()
            .expect("one thread")
            .staged
            .push((key.to_vec(), None));
    }

    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, crate::io::Bytes)> {
        crate::io::Store::scan(&self.disk, prefix)
    }

    fn get(&self, key: &[u8]) -> Option<crate::io::Bytes> {
        crate::io::Store::get(&self.disk, key)
    }

    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, crate::io::Bytes)> {
        crate::io::Store::range(&self.disk, from, to, limit)
    }

    fn commit(&mut self) {
        self.land();
        let mut late = self.late.lock().expect("one thread");
        late.flying = std::mem::take(&mut late.staged);
    }

    fn flush(&mut self) {
        crate::io::Store::commit(self);
        self.land();
    }
}

/// What [`row_late_run`] reads at its end: the fence in the hull's berth row on the disk, the lease that the realm
/// holds, whether the hull is on the roster, and the stale copies that the realm released.
type LateReading = (Option<Fence>, Option<Fence>, bool, u64);

/// One run of G-ROW-OWN-WRITES on a shard of the kind `kind`: System 7 comes back from a file that says fence `row`, it
/// holds the hull's lease at `lease` (none: the boot's re-plant), and each of `drains` is the hull's heads that come in
/// one tick. The file's newest batch lands after the last of them.
fn row_late_run(
    kind: NodeKind,
    (row, lease): (u64, Option<Fence>),
    drains: &[&[RowHead]],
) -> LateReading {
    let (hull, entity) = re_homed_hull();
    let file = LateFile::default();
    put_stale_row(&file.disk, hull, Fence(row));
    let mut rig = restarted(kind, hull, Some(&file.disk), true, lease);
    *rig.world
        .resource_mut::<crate::stub::exterior::RealmStore>() =
        crate::stub::exterior::RealmStore(Some(Box::new(file.clone())));
    let mut sent = rig.tick(vec![]);
    for heads in drains {
        let heads = heads
            .iter()
            .map(|(node, fence)| ship_head(entity, *node, *fence, false))
            .collect();
        sent = rig.tick(heads);
    }
    file.land();
    let now = stale_outcome(&rig, hull, entity, &sent);
    let fence = now.row.map(|row| {
        crate::stub::built_store::decode_berth(&row)
            .expect("the hull's own row reads back")
            .fence
    });
    (fence, now.lease, now.on_roster, now.stale_released)
}

/// ★ G-ROW-OWN-WRITES (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (a), written before its
/// run): a realm reads its own last write of a berth row, although its file does not show that write yet (a read of the
/// store shows only what is on the disk). On two shard kinds (HR4). Four cases:
/// - (a) row and lease at fence 9; in one drain an old head with no record, this shard's late head at fence 6, and this
///   shard's head at fence 9: the lease and the row both end at 9;
/// - (b) the same heads, the last one a tick later, while the first tick's batch is not on the disk: the same end;
/// - (c) a restart: the row at fence 6 and no lease; in one drain this shard's head at fence 9, then an old head with no
///   record, then another node's late head at fence 8: System 7 keeps the hull, and the row says 9;
/// - (d) the same restart; in one drain this shard's head at fence 9, then another node's late head at fence 8 twice:
///   System 7 keeps the hull AND its lease, and the row says 9.
///
/// Predicted before the cure: (a) and (b) end with the lease at 9 and the row at 6; (c) RELEASES the hull and deletes its
/// row, because the late head at 8 is compared with the 6 on the disk.
///
/// ★ THE HEADS CORRECTED after the second review of F8-13's code (§3.114 item 9 (h), written before its run): in (a) to
/// (c) a head with no record takes the lease, because a late head of another node takes nothing now; (d) is ADDED, the
/// first form's case (c), where the lease was lost. Predicted before that cure: (a) to (c) PASS, (d) FAILS (no lease).
///
/// **Example.** System 7 restarts with a parked ship, and the directory gives it the ship at fence 9. Two old answers
/// that name the galaxy at fence 8 arrive in the same tick. System 7 wrote "fence 9" a moment ago, so both answers are
/// old, and the ship stays parked in System 7.
#[test]
fn g_row_own_writes_a_realm_reads_its_own_last_write_of_a_berth_row() {
    let nine = Some(Fence(9));
    let (gone, here, there): (RowHead, RowHead, RowHead) =
        ((None, 0), (Some(SHARD), 9), (Some(OTHER_NODE), 8));
    let old_here: RowHead = (Some(SHARD), 6);
    let runs = |kind: NodeKind| {
        [
            row_late_run(kind, (9, nine), &[&[gone, old_here, here]]),
            row_late_run(kind, (9, nine), &[&[gone, old_here], &[here]]),
            row_late_run(kind, (6, None), &[&[here, gone, there]]),
            row_late_run(kind, (6, None), &[&[here, there, there]]),
        ]
    };
    let system = runs(system_kind());
    let planet = runs(planet_kind());
    assert_eq!(
        system,
        [
            (nine, nine, true, 0),
            (nine, nine, true, 0),
            (nine, None, true, 0),
            (nine, nine, true, 0)
        ],
        "(the row's fence on the disk, the lease, on the roster, released) in the cases (a) to (d)"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard reads as a star system's shard reads"
    );
}

/// What G-BERTH-OWED reads at the end of a run: the fence in the hull's berth row on the disk, the lease that the realm
/// holds, whether the hull is on the roster, the stale copies that the realm released, and the harness's own check of the
/// row ([`crate::stub::exterior::rows_follow_leases`]).
type OwedReading = (Option<Fence>, Option<Fence>, bool, u64, bool);

/// One run of G-BERTH-OWED on a shard of the kind `kind` that runs System 7, with a file or with none: each of `ticks` is
/// what comes in one tick. The file's newest batch lands after the last of them.
fn berth_owed_run(kind: NodeKind, with_file: bool, ticks: Vec<Vec<Inbound>>) -> OwedReading {
    let (hull, entity) = re_homed_hull();
    let file = LateFile::default();
    let mut rig = hull_target(kind);
    *rig.world
        .resource_mut::<crate::stub::exterior::RealmStore>() = crate::stub::exterior::RealmStore(
        with_file.then(|| Box::new(file.clone()) as Box<dyn crate::io::Store + Send + Sync>),
    );
    let mut sent = Vec::new();
    for inbound in ticks {
        sent = rig.tick(inbound);
    }
    file.land();
    let now = stale_outcome(&rig, hull, entity, &sent);
    let fence = now.row.map(|row| {
        crate::stub::built_store::decode_berth(&row)
            .expect("the hull's own row reads back")
            .fence
    });
    (
        fence,
        now.lease,
        now.on_roster,
        now.stale_released,
        crate::stub::exterior::rows_follow_leases(rig.world.resource::<ExteriorAuthority>()),
    )
}

/// ★ G-BERTH-OWED (F8-13, ADDED after the second review of its code; the step 1 plan's §3.114 item 9 (h), written before
/// its run): the berth row of a hull that came in is written although the hull's lease is lost before the end of the
/// drain, and an older stay's row decides nothing about it. On two shard kinds (HR4), with a file and with none (the rows
/// read `None` there). Each case begins with the hull's arrival at fence 9 (a re-home, then the head that names this
/// shard):
/// - (a) in the arrival's drain a late head of another node at fence 8; one tick later this shard's head at fence 9: the
///   lease and the row at 9;
/// - (b) in the arrival's drain an old head with no record; one tick later this shard's head at fence 10: the lease and
///   the row at 10;
/// - (c) the hull stood here before, at fence 6, with its row, and left at fence 8; the delete of that row is not on the
///   disk yet. In the drain of its new arrival an old head with no record and then a late head of another node at fence 8:
///   System 7 keeps the hull. One tick later this shard's head at fence 10: the lease and the row at 10;
/// - (d) in the arrival's drain a head with no record; one tick later a head that names another node at fence 11: the
///   directory gave the hull away after this realm held it at fence 9, so System 7 releases its copy;
/// - (e) one tick after the arrival a head with no record, and then a late copy of the Demote at fence 8 that took the
///   hull out of System 7 before: System 7 keeps the hull.
///
/// Predicted before the cure, with a file: (a) and (b) FAIL (the lease with no row, for this life), (c) FAILS (System 7
/// RELEASES the hull: the head at 8 is newer than the 6 that the file still shows), (d) FAILS (the copy stays), (e) FAILS
/// (the late Demote releases the hull). With no file: (d) and (e) FAIL, and (a) to (c) PASS (the lease comes back one tick
/// later, and there is no row to miss).
///
/// **Example.** A ship flies from the galaxy back into System 7. In the same tick System 7 hears two old answers about the
/// ship. System 7 keeps the ship, and its file says where the ship stands, so a restart of System 7 one minute later finds
/// the ship at its berth.
#[test]
fn g_berth_owed_an_arrival_keeps_its_row_and_its_hull_when_its_lease_is_lost_on_two_shard_kinds() {
    let (hull, entity) = re_homed_hull();
    let arrives = |transfer: u128, fence: u64| {
        hull_re_home_with_head(
            transfer,
            entity,
            Fence(fence),
            ReHomeState::PoseAndState {
                pose: hull_pose(),
                state: hull_bytes(hull),
            },
        )
    };
    let gone = || ship_head(entity, None, 0, false);
    let at = |node: NodeId, fence: u64| ship_head(entity, Some(node), fence, false);
    let demote = || super::late::hull_demote(entity, TransferId(70), Fence(8));
    let and = |arrival: Vec<Inbound>, more: Vec<Inbound>| [arrival, more].concat();
    let runs = |kind: NodeKind, with_file: bool| {
        [
            vec![
                and(arrives(71, 9), vec![at(OTHER_NODE, 8)]),
                vec![at(SHARD, 9)],
            ],
            vec![and(arrives(71, 9), vec![gone()]), vec![at(SHARD, 10)]],
            vec![
                arrives(69, 6),
                vec![demote()],
                and(arrives(71, 9), vec![gone(), at(OTHER_NODE, 8)]),
                vec![at(SHARD, 10)],
            ],
            vec![and(arrives(71, 9), vec![gone()]), vec![at(OTHER_NODE, 11)]],
            vec![arrives(71, 9), vec![gone(), demote()]],
        ]
        .map(|ticks| berth_owed_run(kind, with_file, ticks))
    };
    let (nine, ten) = (Some(Fence(9)), Some(Fence(10)));
    let with_rows = |rows: [Option<Fence>; 3]| {
        [
            (rows[0], nine, true, 0, true),
            (rows[1], ten, true, 0, true),
            (rows[1], ten, true, 0, true),
            (None, None, false, 1, true),
            (rows[2], None, true, 0, true),
        ]
    };
    let system = [runs(system_kind(), true), runs(system_kind(), false)];
    let planet = [runs(planet_kind(), true), runs(planet_kind(), false)];
    assert_eq!(
        system,
        [with_rows([nine, ten, nine]), with_rows([None; 3])],
        "(the row's fence on the disk, the lease, on the roster, released, the harness's check) in the cases (a) to (e), \
         with a file and with none"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard keeps the hull and its row as a star system's shard does"
    );
}

/// The rig's file with a count of its commits (F1b's row 18, the step 1 plan's §3.43): each call passes through to the
/// `MemStore`, and `commit` adds one to the shared count. Test code only.
#[derive(Clone)]
struct CountingFile {
    file: crate::io::mem::MemStore,
    commits: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl CountingFile {
    fn new() -> CountingFile {
        CountingFile {
            file: crate::io::mem::MemStore::new(),
            commits: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    fn commits(&self) -> u64 {
        self.commits.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl crate::io::Store for CountingFile {
    fn put(&mut self, key: &[u8], value: &crate::io::Bytes) {
        crate::io::Store::put(&mut self.file, key, value);
    }

    fn delete(&mut self, key: &[u8]) {
        crate::io::Store::delete(&mut self.file, key);
    }

    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, crate::io::Bytes)> {
        crate::io::Store::scan(&self.file, prefix)
    }

    fn get(&self, key: &[u8]) -> Option<crate::io::Bytes> {
        crate::io::Store::get(&self.file, key)
    }

    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, crate::io::Bytes)> {
        crate::io::Store::range(&self.file, from, to, limit)
    }

    fn commit(&mut self) {
        self.commits
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::io::Store::commit(&mut self.file);
    }

    fn flush(&mut self) {
        crate::io::Store::flush(&mut self.file);
    }
}

/// A shard of `kind` that runs System 7 and came back from its file `file` with two re-planted hulls (F1b's row 18):
/// both regions on its roster (40 m out on either side, shells of 20 m), its own realm head held, no lease.
fn restarted_with_two(kind: NodeKind, hulls: [RealmId; 2], file: &CountingFile) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
        region(hulls[0], Some(OWN_REALM), DVec3::new(40.0, 0.0, 0.0), 20.0),
        region(hulls[1], Some(OWN_REALM), DVec3::new(-40.0, 0.0, 0.0), 20.0),
    ])
    .with_own_realm(OWN_REALM);
    *rig.world
        .resource_mut::<crate::stub::exterior::RealmStore>() =
        crate::stub::exterior::RealmStore(Some(Box::new(file.clone())));
    rig.grant_realm();
    rig
}

/// ★ G-STALE-HULL row 18 (F1b CORRECTED; the step 1 plan's §3.43, the tolerance written before the run): two leases
/// that come in one drain re-stamp both rows with ONE commit of the store. Before the correction each re-stamp
/// committed, and the production store's commit waits for the batch before it. G-IDENTICAL on two shard kinds.
///
/// Example: System 7 restarts on a new node with two hulls that crossed in at fence 9. Both leases come at fence 1 in
/// one drain: System 7 writes both rows at fence 1 and commits its store once.
#[test]
fn g_stale_hull_18_two_leases_in_one_drain_re_stamp_both_rows_with_one_commit() {
    let first = re_homed_hull();
    let second = {
        let entity = EntityId::pack(EntityKind::Ship, 1, 2, 0);
        (RealmId::Ship(entity), entity)
    };
    let rows = |kind: NodeKind| {
        let file = CountingFile::new();
        put_stale_row(&file.file, first.0, Fence(9));
        put_stale_row(&file.file, second.0, Fence(9));
        let mut rig = restarted_with_two(kind, [first.0, second.0], &file);
        let commits_at_start = file.commits();
        let quiet = rig.tick(vec![]);
        let commits_in_the_quiet_tick_before = file.commits() - commits_at_start;
        let before = [
            stale_outcome(&rig, first.0, first.1, &quiet),
            stale_outcome(&rig, second.0, second.1, &quiet),
        ];
        let commits_before = file.commits();
        let _ = rig.tick(vec![
            ship_head(first.1, Some(SHARD), 1, false),
            ship_head(second.1, Some(SHARD), 1, false),
        ]);
        let commits_in_the_drain = file.commits() - commits_before;
        let commits_after_the_drain = file.commits();
        let quiet = rig.tick(vec![]);
        let commits_in_the_quiet_tick_after = file.commits() - commits_after_the_drain;
        let after = [
            stale_outcome(&rig, first.0, first.1, &quiet),
            stale_outcome(&rig, second.0, second.1, &quiet),
        ];
        (
            before,
            after,
            commits_in_the_drain,
            [
                commits_in_the_quiet_tick_before,
                commits_in_the_quiet_tick_after,
            ],
        )
    };
    let system = rows(system_kind());
    let planet = rows(planet_kind());
    let (before, after, commits_in_the_drain, commits_in_the_quiet_ticks) = system.clone();
    let row_at = |hull: RealmId, fence: u64| {
        Some(crate::stub::built_store::encode_berth(&stale_berth(
            hull,
            Fence(fence),
        )))
    };
    let state = |hull: RealmId, fence: u64, lease: Option<Fence>, restamped: u64, asks: bool| {
        StaleOutcome {
            on_roster: true,
            in_book: false,
            row: row_at(hull, fence),
            lease,
            stale_released: 0,
            restamped,
            asks,
        }
    };
    assert_eq!(
        before,
        [
            state(first.0, 9, None, 0, true),
            state(second.0, 9, None, 0, true)
        ],
        "row 18: both hulls re-planted at fence 9 with no lease, each asking for its key"
    );
    assert_eq!(
        after,
        [
            state(first.0, 1, Some(Fence(1)), 2, false),
            state(second.0, 1, Some(Fence(1)), 2, false)
        ],
        "row 18: both leases at fence 1; both rows at fence 1, every other field bit for bit; two re-stamps"
    );
    assert_eq!(
        commits_in_the_drain, 1,
        "row 18: ONE commit of the store in the reply's tick"
    );
    // ADDED after the first runs, before its own run (§3.44): a drain with no re-stamp adds no commit.
    assert_eq!(
        commits_in_the_quiet_ticks,
        [0, 0],
        "row 18: no commit of the store in the quiet tick before the reply or in the quiet tick after it"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard commits as a star system's shard commits"
    );
}

/// ★ G-ONE-COMMIT (F8-13, ADDED after the second review of its code; the step 1 plan's §3.114 item 9 (i), written before
/// its run; D-PHYS-1 (xxxxxxxx)): hulls that cross in one tick cost the realm's file ONE commit, coming in or going out.
/// Three hulls come into System 7 in one drain, and later the three leave it in one drain. Each arrival writes its berth
/// row, each departure deletes its row, and a quiet tick commits nothing. The production store's commit waits until the
/// batch before it is on the disk, about 4 ms (F1b's G-RESTAMP-WRITE, §3.43), so a commit for each hull made the realm's
/// tick wait for each hull but the first. On two shard kinds (HR4). Predicted before the cure: FAILS, 3 commits for the
/// arrivals and 3 for the departures.
///
/// **Example.** A fleet of 10 ships jumps out of the galaxy into System 7 in one tick. System 7 writes the 10 berths in
/// one batch, and every player in System 7 plays on. Before the cure its tick waited about 36 ms for the disk.
#[test]
fn g_one_commit_hulls_that_cross_in_one_tick_cost_the_file_one_commit_on_two_shard_kinds() {
    let hulls: Vec<EntityId> = (1..=3)
        .map(|n| EntityId::pack(EntityKind::Ship, 1, n, 0))
        .collect();
    let run = |kind: NodeKind| {
        let file = CountingFile::new();
        let mut rig = hull_target(kind);
        *rig.world
            .resource_mut::<crate::stub::exterior::RealmStore>() =
            crate::stub::exterior::RealmStore(Some(Box::new(file.clone())));
        let mut commits = Vec::new();
        let mut step = |rig: &mut Rig, inbound: Vec<Inbound>| {
            let before = file.commits();
            let _ = rig.tick(inbound);
            commits.push((file.commits() - before, berth_rows(rig).len()));
        };
        step(&mut rig, vec![]);
        let arrivals = hulls
            .iter()
            .zip(0u32..)
            .flat_map(|(entity, n)| {
                let pose = StampedPose::at_rest(
                    config().frame,
                    DVec3::new(300.0, 100.0 * f64::from(n), 0.0),
                    UniverseTick(98),
                );
                hull_re_home_with_head(
                    71 + u128::from(n),
                    *entity,
                    Fence(9),
                    ReHomeState::PoseAndState {
                        pose,
                        state: hull_bytes(RealmId::Ship(*entity)),
                    },
                )
            })
            .collect();
        step(&mut rig, arrivals);
        step(&mut rig, vec![]);
        let departures = hulls
            .iter()
            .zip(81u128..)
            .map(|(entity, n)| super::late::hull_demote(*entity, TransferId(n), Fence(10)))
            .collect();
        step(&mut rig, departures);
        step(&mut rig, vec![]);
        commits
    };
    let system = run(system_kind());
    let planet = run(planet_kind());
    assert_eq!(
        system,
        vec![(0, 0), (1, 3), (0, 3), (1, 0), (0, 0)],
        "(the commits of the file in the tick, the berth rows after it): a quiet tick, three hulls in, a quiet tick, \
         three hulls out, a quiet tick"
    );
    assert_eq!(
        planet, system,
        "G-IDENTICAL: a planet's shard commits as a star system's shard does"
    );
}

/// [`exact`]'s readings: the frame, the tick, the cell, the offset, the velocity, the facing, the up, the look's two
/// angles and the swept prior.
type Exact = (
    FrameRef,
    UniverseTick,
    I64Vec3,
    [u64; 3],
    [u64; 3],
    [u64; 4],
    [u64; 3],
    [u64; 2],
    LatticePos,
);

/// The readings of G-INPUT-BEFORE-BYTES on a shard of `kind` (§3.52 gate 2): the walker and the dot's place and facing
/// right after the landing; after the same crossing came again; after the next input; and a landing with no input before
/// it, on a second rig.
fn before_bytes_run(kind: NodeKind) -> [(Option<Walker>, Exact); 4] {
    use vd_core::controls::{BOOST_INDEX, mask_of};
    let mut rig = slot_on(kind);
    // The player holds W with the boost and looks 0.25 rad right and 0.125 rad up; the parity is off (the records'
    // parity is on: the player pressed X while the crossing flew).
    let _ = rig.tick(vec![input_msg_bits(
        6,
        Fence(1),
        [1.0, 0.0, 0.0],
        [0.25, 0.125],
        mask_of(BOOST_INDEX),
    )]);
    let crossing = || {
        crossing_msg_with(
            TransferId(7),
            Fence(2),
            crossing_pose(),
            switched_on().blob(SUBJECT),
        )
    };
    let _ = rig.tick(vec![crossing()]);
    let landed = dot_on(&rig);
    let _ = rig.tick(vec![crossing()]);
    let again = dot_on(&rig);
    let _ = rig.tick(vec![input_msg_bits(
        7,
        Fence(1),
        [0.0; 3],
        [0.0, 0.0],
        mask_of(BOOST_INDEX),
    )]);
    let next = dot_on(&rig);
    let mut plain = slot_on(kind);
    let _ = plain.tick(vec![crossing()]);
    let bare = dot_on(&plain);
    [landed, again, next, bare].map(|dot| (dot.walker, exact(&dot)))
}

/// ★ G-INPUT-BEFORE-BYTES (S1.9 part 3, rider (x); the step 1 plan's §3.52 gate 2, every tolerance written before the
/// run). A star system's shard opens the slot; an input with the boost on, the switch parity off (the records' parity is
/// on) and a look of 0.25 rad of yaw and 0.125 rad of pitch reaches the slot before the bytes. The bytes land (the
/// records with the switch on) and no input follows: the walker's boost is on and its switch turned over once. The next
/// input with the same bits turns nothing. ★ ADDED: (b) right after the landing the facing is the crossed facing turned
/// by the kept look about the crossed up; (c) the same crossing delivered again turns nothing; (d) a landing with no
/// input before it is the landing before the rider. Exact, bit for bit.
#[test]
fn g_input_before_bytes_the_landing_applies_an_input_before_the_bytes_once() {
    let [landed, again, next, bare] = before_bytes_run(system_kind());
    let turned = Walker {
        boost: true,
        suit: Some(Suit {
            rating: EVA_SUIT,
            engaged: Some(false),
        }),
        switch_seen: Some(false),
        looked: Some(crate::stub::walker::Looked {
            from: crossing_pose().orient,
            yaw: 0.25,
            pitch: 0.125,
        }),
        ..arrival_of(switched_on())
    };
    assert_eq!(
        landed.0,
        Some(turned),
        "(a) the boost on and the switch turned over once, at the landing"
    );
    // (b) The crossed facing, turned by the kept look about the crossed up.
    let mut want = slice6_dot(
        SUBJECT,
        config().frame,
        Authority::Owned { fence: Fence(2) },
    );
    want.walker = None;
    want.adopt_pose(crossing_pose());
    let (up, yaw, pitch) = (
        want.up,
        want.yaw + 0.25,
        vd_core::kinematics::clamp_pitch(want.pitch + 0.125),
    );
    let orient = vd_core::kinematics::orient_in_frame(up, yaw, pitch);
    assert_eq!(
        (landed.1.5, landed.1.6, landed.1.7),
        (
            orient.to_array().map(f64::to_bits),
            up.to_array().map(f64::to_bits),
            [yaw.to_bits(), pitch.to_bits()]
        ),
        "(b) the kept look turns the crossed facing once"
    );
    assert_eq!(again, landed, "(c) the same crossing again turns nothing");
    assert_eq!(
        next.0
            .map(|w| (w.suit.map(|s| s.engaged), w.switch_seen, w.boost)),
        Some((Some(Some(false)), Some(false), true)),
        "the next input with the same bits turns nothing"
    );
    let mut today = slice6_dot(
        SUBJECT,
        config().frame,
        Authority::Owned { fence: Fence(2) },
    );
    today.walker = Some(crate::stub::walker::Walker::from_records(switched_on()));
    today.adopt_pose(crossing_pose());
    assert_eq!(
        (bare.0, &bare.1.5, &bare.1.6, &bare.1.7),
        (
            Some(arrival_of(switched_on())),
            &today.pose.orient.to_array().map(f64::to_bits),
            &today.up.to_array().map(f64::to_bits),
            &[today.yaw.to_bits(), today.pitch.to_bits()]
        ),
        "(d) a landing with no input before it is the landing before the rider"
    );
}

/// ★ G-IDENTICAL FOR G-INPUT-BEFORE-BYTES (HR4; §3.52 gate 4, ADDED and written before its run): gate 2's readings on a
/// star system's shard and on a planet's shard are the same, bit for bit.
#[test]
fn g_identical_g_input_before_bytes_gives_the_same_bits_on_two_shard_kinds() {
    assert_eq!(
        before_bytes_run(system_kind()),
        before_bytes_run(planet_kind())
    );
}

// ===================== F7-3: a hull's key that comes back after a revoke (the directory's water) =====================

/// ★ G-JJ, (jj) (F7-3; ruling PH65; the step 1 plan's §3.95 item 4 (c); written before its run): a real directory takes
/// (jj)'s steps. The galaxy holds the hull at fence 9, and the galaxy's shard dies. F1's re-home commits the hull to
/// System 7's old node at fence 10. That node dies too, and the launcher's reaper revokes the hull's key at fence 10.
/// System 7 starts again on a new node, which asks for the key at fence 1. The directory's head then goes to the
/// galaxy's restarted shard: its berth row at fence 9, its realm head held, no lease.
///
/// Required, all exact, on two shard kinds (G-IDENTICAL): the head names System 7's new node at fence 11, and the
/// galaxy's shard releases its copy (G-STALE-HULL's release).
///
/// Example: the galaxy's shard comes back from its file with the hull that it held at fence 9. System 7's new shard
/// holds the hull at fence 11. The galaxy reads "System 7's new node at fence 11", past its row, and releases its copy,
/// so one shard holds the hull.
///
/// Predicted on `48995629`: FAILS: the head names System 7's new node at fence 1, so the galaxy keeps its copy (row 6's
/// residue).
#[test]
fn g_jj_a_hull_key_that_comes_back_after_a_revoke_releases_the_older_copy() {
    let (hull, entity) = re_homed_hull();
    let key = DirectoryKey::Ship(entity);
    let system_7_old_node = NodeId(5);
    let mut directory =
        crate::directory::DirectoryCore::new(crate::directory::DirectoryTuning::default());
    let now = UniverseTick(0);
    let steps = (
        directory.grant(key, AuthorityRef::Shard(SHARD), Fence(9), now),
        directory.commit_cas(key, Fence(9), AuthorityRef::Shard(system_7_old_node), now),
        directory.revoke(key, Fence(10)),
        directory.grant(
            key,
            AuthorityRef::Shard(OTHER_NODE),
            Fence::GENESIS.next(),
            now,
        ),
    );
    assert_eq!(
        steps,
        (
            crate::directory::GrantOutcome::Granted,
            vd_wire::seams::directory::CasOutcome::Won {
                new_fence: Fence(10)
            },
            crate::directory::RevokeOutcome::Revoked,
            crate::directory::GrantOutcome::Granted
        ),
        "[G-JJ] the fixture: the directory takes each of (jj)'s steps"
    );
    let head = directory.head(key);
    let galaxy = |kind: NodeKind| {
        let file = crate::io::mem::MemStore::new();
        put_stale_row(&file, hull, Fence(9));
        let mut rig = restarted(kind, hull, Some(&file), true, None);
        one_head(
            &mut rig,
            hull,
            entity,
            wire_msg(
                ORCH,
                MsgClass::Saga,
                &InterShardFlow::DirectoryReply(DirectoryReply::Head { key, record: head }),
            ),
        )
    };
    let system = galaxy(system_kind());
    let planet = galaxy(planet_kind());
    assert_eq!(
        (
            head.map(|record| (record.authority, record.fence)),
            system.1 == released(&system.0),
            system.1 == system.0
        ),
        (
            Some((AuthorityRef::Shard(OTHER_NODE), Fence(11))),
            true,
            false
        ),
        "[G-JJ] the head comes past the water, and the galaxy's shard releases its older copy"
    );
    assert_eq!(
        planet, system,
        "[G-JJ] G-IDENTICAL: a planet's shard decides as a star system's shard does"
    );
}
