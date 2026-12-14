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

/// The walker that a landing makes of `records`: all of it from the records, in an arrival's state (no boost, no wait, no
/// hand-over; it holds, steps its gap and takes the realm's up; its suit's fire a reading not taken yet).
fn arrival_of(records: Records) -> Walker {
    Walker {
        body: records.body,
        suit: records.suit,
        fires: false,
        boost: false,
        switch_seen: records.switch_seen,
        waits: false,
        hands_over: false,
        arrives: true,
        catches_up: true,
        takes_up: true,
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
/// input that comes before the bytes sets the stick and the look, and the state stays `None`; when the bytes land the
/// state is all theirs, and the switch key's press made meanwhile turns the switch over once at the first input after.
#[test]
fn g_no_built_thing_a_b_the_slot_holds_no_state_and_an_early_input_states_the_stick_and_the_look() {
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
            early.yaw.to_bits(),
            early.pitch.to_bits(),
            early.last_applied_seq,
            early.walker
        ),
        (
            Some([1.0, 0.0, 0.0]),
            0.25_f64.to_bits(),
            0.125_f64.to_bits(),
            Some(6),
            None
        ),
        "(b) the stick and the look are set; the state stays None"
    );
    let _ = rig.tick(vec![crossing_msg_with(
        TransferId(7),
        Fence(2),
        crossing_pose(),
        switched_on().blob(SUBJECT),
    )]);
    let landed = dot_on(&rig);
    assert_eq!(
        (landed.walker, landed.walk_stick),
        (Some(arrival_of(switched_on())), None),
        "the bytes' state, whole; the early boost and parity touched nothing"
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
        (Some(Some(false)), Some(false), false, true),
        "the press made during the crossing turns the switch over once, at the first input after the landing"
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
        now_s: 0.0,
    };
    let realm = WalkerRealm {
        ambient: &ambient,
        ground: None,
        coming: false,
        instants: (0.0, 0.05),
        dt_s: 0.05,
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
/// kept for a retry): the saga times out and aborts, and the source keeps the thing.
#[test]
fn g_no_built_thing_e_a_flush_with_no_state_ships_nothing_and_is_counted_once() {
    let mut rig = slot_on(NodeKind::StubShard);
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
            let sent = rig.tick(vec![re_home_with(
                SUBJECT,
                Fence(2),
                pose_and(switched_on()),
            )]);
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
    let _ = held.tick(vec![re_home_with(
        SUBJECT,
        Fence(3),
        ReHomeState::PoseOnly(crossing_pose()),
    )]);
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
    let pose_only = || re_home_with(SUBJECT, Fence(2), ReHomeState::PoseOnly(crossing_pose()));
    let first = rig.tick(vec![pose_only()]);
    let again = rig.tick(vec![pose_only()]);
    let block = EntityId::pack(EntityKind::DroppedBlock, 1, 2, 3);
    let hull = EntityId::pack(EntityKind::Ship, 1, 2, 4);
    let unreadable = rig.tick(vec![re_home_with(
        SUBJECT,
        Fence(2),
        ReHomeState::PoseAndState {
            pose: crossing_pose(),
            state: vec![1, 2, 3],
        },
    )]);
    let no_row = rig.tick(vec![
        re_home_with(block, Fence(2), pose_and(switched_on())),
        re_home_with(hull, Fence(2), pose_and(switched_on())),
    ]);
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
    let sent1 = d1.tick(vec![re_home_with(
        SUBJECT,
        Fence(3),
        pose_and(switched_on()),
    )]);
    let mut d2 = ghost();
    let sent2 = d2.tick(vec![re_home_with(
        SUBJECT,
        Fence(3),
        ReHomeState::PoseOnly(crossing_pose()),
    )]);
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
    let sent3 = d3.tick(vec![re_home_with(
        SUBJECT,
        Fence(3),
        ReHomeState::PoseOnly(crossing_pose()),
    )]);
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
    let sent4 = d4.tick(vec![re_home_with(
        SUBJECT,
        Fence(3),
        pose_and(switched_on()),
    )]);
    assert_eq!(
        flipped(&d4, &sent4),
        (Some(stepped_arrival_of(switched_on())), owned, true, 1),
        "(d4) a held slot with no state takes the bytes' records"
    );
}

/// ★ G-KIND-ROUTE (§3.33 gate 4): a durable crossing of a kind with no row (a dropped block) is refused at the receiver —
/// counted, not buffered, not acked, nothing adopted — and a player lands through the same call on the same shard. (A
/// hull's landing through the same call is the exterior's older gates, unchanged.)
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
