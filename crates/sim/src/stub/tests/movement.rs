//! Occupant input integration plus the client-session lane: the walker under the law (the physics track's S1.6: the rig's suit reaches the rig's speed in one tick, so a step from rest covers half a kinematic step and a stop the other half), yaw/pitch-clamp, per-axis clamp and diagonal normalization, the transient's speed, the realm time multiplier; then input-discard reasons, the finite gate, action_bits inertness, session-fence upgrade and stale-fence detach, per-tick snapshot frames and budget partitioning, entity minting and the bounded InputLog. Absorbs the one-test window-control registry run (3336-3404) by locality. Local helper clamped_forest (2836) travels.
//!
//! Split out of the single `stub::tests` module in slice S10 (the file had reached 16,139 lines).
//! The assertions are VERBATIM; only their module path changed. Every fixture they use still lives
//! in the parent, which is what `use super::*` reaches.

use super::*;

/// ★ ONE STEP OF THE RECORD'S PLACE GRID (S1.6): the walker's place is a point of the record's grid (a micrometre in the
/// tiered coordinate's cell, `vd_core::law::RECORD_PLACE_UNITS_PER_M`), read back as metres through the rig's system
/// tier, so a place is exact to the grid, not to the last bit (MEASURED: 0.25 µm off at 5 cm from the origin).
const PLACE_GRID_M: f64 = 1.0 / vd_core::law::RECORD_PLACE_UNITS_PER_M;

#[test]
fn applied_input_moves_the_dot_and_is_logged() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    // Forward input, yaw 0: heading is -Z. ★ S1.6: the rig's suit (40 m/s², `StubConfig::rig_suit`) reaches the rig's
    // 2 m/s in this one tick, so the step from rest is half the kinematic step: ½·a·dt² = ½·40·0.05² = 0.05 m.
    let _ = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    let expected_step = 0.5 * 2.0 * 0.05; // half of speed · dt
    assert!(
        (total_m(&dot.pose.pos).z + expected_step).abs() <= PLACE_GRID_M,
        "moved -Z"
    );
    assert_eq!(total_m(&dot.pose.pos).x, 0.0);
    assert_eq!(dot.last_applied_seq, Some(1));
    assert_eq!(
        rig.world.resource::<InputLog>().applied(),
        vec![(SESSION, 1)]
    );
    // The velocity is the rig's speed after the one tick.
    assert!((dot.pose.vel.z + 2.0).abs() < 1e-12);
}

/// ★ THE HELD STICK MOVES THE WALKER EVERY TICK (2026-10-01; ruling B27's first item; S1.6 by the law). An input sets
/// the stick; every tick after it the realm steps the walker once on it, with no newer input — the client states its
/// stick 20 times a second and the shard ticks 50. ★ S1.6: the first step from rest covers half the kinematic step (the
/// rig's suit reaches its speed in that tick), each later step the whole one, and a zero stick stops the walker in one
/// tick over the other half; then it stands.
#[test]
fn a_held_stick_walks_a_step_every_tick_until_a_newer_input() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let step = 2.0 * 0.05; // speed · dt
    let _ = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let _ = rig.tick(vec![]);
    let _ = rig.tick(vec![]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert!(
        (total_m(&dot.pose.pos).z + 2.5 * step).abs() <= PLACE_GRID_M,
        "three ticks, one input: half a step, then two whole steps"
    );
    assert_eq!(dot.walk_stick, Some([1.0, 0.0, 0.0]));
    let _ = rig.tick(vec![input_msg(2, Fence(1), [0.0, 0.0, 0.0], [0.0, 0.0])]);
    let _ = rig.tick(vec![]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert!(
        (total_m(&dot.pose.pos).z + 3.0 * step).abs() <= PLACE_GRID_M,
        "a zero stick stops the walker over the other half step, then it stands"
    );
    assert_eq!(dot.pose.vel, DVec3::ZERO);
}

/// ★ THE TICK IS THE WALK'S CLOCK, NOT THE INPUT COUNT: two inputs that arrive in one tick walk one
/// step (before, each input walked a step, so a burst of inputs was a jump).
#[test]
fn two_inputs_in_one_tick_walk_one_step() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let _ = rig.tick(vec![
        input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0]),
        input_msg(2, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0]),
    ]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    // One step from rest (S1.6): half the kinematic step.
    assert!((total_m(&dot.pose.pos).z + 0.5 * 2.0 * 0.05).abs() <= PLACE_GRID_M);
    assert_eq!(
        rig.world.resource::<InputLog>().applied(),
        vec![(SESSION, 1), (SESSION, 2)]
    );
}

/// A walker held for release (departing) stands on its held stick; an arrival drops the stick. ★ CORRECTED by S1.9 part 1
/// (the step 1 plan's §3.29 items 2 and 3, named before the run): the arrival holds its speed until the next input states
/// a stick, and its first step here steps its gap (nought ticks in this rig, whose clock stands at its tick).
#[test]
fn a_departing_walker_stands_and_an_arrival_drops_the_held_stick() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let _ = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    // An arrival: the pose is adopted whole, the stick with the realm left behind is dropped.
    let pose = rig.world.resource::<Dots>().0[&SESSION].pose;
    rig.world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION)
        .expect("the walker")
        .adopt_pose(pose);
    let _ = rig.tick(vec![]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(dot.walk_stick, None);
    assert_eq!(
        dot.pose.pos, pose.pos,
        "the arrival's gap is nought ticks: no step"
    );
    // The next tick takes one ordinary step by the hold: the speed held, the place moved by it.
    let _ = rig.tick(vec![]);
    let held_on = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(
        held_on.pose.vel, dot.pose.vel,
        "the hold keeps the arrival's speed"
    );
    assert_ne!(
        held_on.pose.pos, dot.pose.pos,
        "the hold steps the arrival on"
    );
    // A new stick walks again; then the detach holds the walker for release, standing.
    let _ = rig.tick(vec![input_msg(2, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let detach = GatewayToShard::DetachSession {
        session: SESSION,
        fence: Fence(1),
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &detach)]);
    let held = rig.world.resource::<Dots>().0[&SESSION];
    assert!(held.departing);
    let _ = rig.tick(vec![]);
    let after = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(after.pose.pos, held.pose.pos, "a departing walker stands");
}

#[test]
fn yaw_rotates_the_heading() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    // Look 90° left (yaw = +π/2), then walk forward: heading becomes -X.
    let half_pi = std::f32::consts::FRAC_PI_2;
    let _ = rig.tick(vec![input_msg(
        1,
        Fence(1),
        [1.0, 0.0, 0.0],
        [half_pi, 0.0],
    )]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    let expected_step = 0.5 * 2.0 * 0.05; // one step from rest (S1.6): half the kinematic step
    assert!(
        (total_m(&dot.pose.pos).x + expected_step).abs() < 1e-6,
        "moved -X"
    );
    assert!(total_m(&dot.pose.pos).z.abs() < 1e-6);
}

#[test]
fn pitch_is_clamped_at_the_gimbal_pole_never_wraps_past_vertical() {
    // WB-1: a huge look-up delta must NOT accumulate past ±π/2 (which would flip the
    // authoritative orientation). Two big up-pitches in a row stay clamped at the limit.
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let _ = rig.tick(vec![input_msg(1, Fence(1), [0.0, 0.0, 0.0], [0.0, 3.0])]);
    let _ = rig.tick(vec![input_msg(2, Fence(1), [0.0, 0.0, 0.0], [0.0, 3.0])]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(
        dot.pitch,
        vd_core::kinematics::PITCH_LIMIT,
        "accumulated pitch is held at the limit, never wrapped past vertical"
    );
}

#[test]
fn strafe_and_vertical_axes_integrate() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    // Strafe right + up, no forward; the per-axis clamp catches the out-of-range axis, and the
    // suit's stick is no longer than one (S1.6): the over-unit diagonal asks the suit's cruise,
    // never √2 times it. Per axis: half of (move_speed·dt)/√2 from rest; the TOTAL step is half
    // the kinematic move_speed·dt. The tolerance is one step of the record's place grid (1 µm):
    // the walker's place is a point of that grid, and this step is not.
    let _ = rig.tick(vec![input_msg(1, Fence(1), [0.0, 2.0, 1.0], [0.0, 0.0])]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    let expected_step = 0.5 * 2.0 * 0.05 / 2.0_f64.sqrt();
    let grid = PLACE_GRID_M;
    assert!(
        (total_m(&dot.pose.pos).x - expected_step).abs() <= grid,
        "clamped strafe, the stick no longer than one"
    );
    assert!(
        (total_m(&dot.pose.pos).y - expected_step).abs() <= grid,
        "vertical, the stick no longer than one"
    );
    assert!(
        (total_m(&dot.pose.pos).length() - 0.5 * 2.0 * 0.05).abs() <= grid,
        "the diagonal's TOTAL step is the cruise's — never √2× it"
    );
}

/// ★THE THROWAWAY OVERDRIVE INSTRUMENT, both arms. `set_cruise_overdrive` is the only way the
/// `VD_TEST_OVERDRIVE` knob reaches the sim, and its whole contract is one clamp: the instrument may
/// make a cruise FASTER and may never make it slower, so anything under the lawful `1.0` is refused
/// back to it and the caller is TOLD what was planted (the returned value, not the argument).
///
/// Covered here because it is reachable production code with no other caller inside this crate — the
/// shard binary is its only consumer, and a binary is outside the coverage domain. Without this the
/// clamp could invert and every gate would still be green while a test instrument silently GOVERNED
/// a flight it was only ever allowed to speed up.
#[test]
fn the_cruise_overdrive_instrument_may_only_ever_go_faster() {
    let mut regions = clamped_forest();
    // The default IS the law — an unset knob is inert.
    assert_eq!(regions.cruise_overdrive, 1.0);
    // The lawful arm: a factor above one is planted verbatim and reported back.
    assert_eq!(regions.set_cruise_overdrive(4.0), 4.0);
    assert_eq!(regions.cruise_overdrive, 4.0);
    // The refused arm: below the law it is clamped back to the law, not to the argument.
    assert_eq!(regions.set_cruise_overdrive(0.25), 1.0);
    assert_eq!(regions.cruise_overdrive, 1.0);
    // And the boundary itself is lawful rather than refused.
    assert_eq!(regions.set_cruise_overdrive(1.0), 1.0);
}

#[test]
fn a_walker_moves_by_the_same_bits_with_and_without_a_forest() {
    // ★ THE WALKER READS NO FOREST (S1.6: the speed law and its governed ceiling retired). The SAME
    // input flight on a forestless rig and on a rig with a planted forest lands the dot at
    // BIT-IDENTICAL poses — position, cell, velocity: the realm moves its walker by the law alone
    // (its field, its turn, its ground and the walker's own push), never by its children's bounds.
    let fly = |plant: bool| {
        let mut rig = Rig::new();
        if plant {
            rig.world.insert_resource(clamped_forest());
        }
        rig.grant_realm();
        let _ = rig.attach();
        // A fractional stick, a full stick, a diagonal and a look-turn — the input shapes the
        // landed battery flies.
        let _ = rig.tick(vec![input_msg(1, Fence(1), [0.6, 0.0, 0.0], [0.3, 0.1])]);
        let _ = rig.tick(vec![input_msg(2, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
        let _ = rig.tick(vec![input_msg(3, Fence(1), [0.0, 0.5, 0.5], [0.0, 0.0])]);
        rig.world.resource::<Dots>().0[&SESSION].pose
    };
    let (bare, planted) = (fly(false), fly(true));
    assert_eq!(bare.pos.cell(), planted.pos.cell());
    assert_eq!(bare.pos.offset(), planted.pos.offset());
    assert_eq!(bare.vel, planted.vel);
    assert_eq!(bare.orient, planted.orient);
}

#[test]
fn a_transient_keeps_the_speed_it_arrived_with_and_is_never_re_clamped() {
    // ★OQ-2 (owner-ruled): the realm's ceiling governs everything it contains, piloted or
    // not. On a clamped-scale forest (ceiling = foot = 2 m/s) a 10 m/s debris is cut to the
    // ceiling before its advance; a slower one is untouched BIT-FOR-BIT. (The forestless
    // no-clamp arm is `readvance_advances_held_transients_and_skips_the_uncounted_tiers`.)
    let mut rig = Rig::new();
    rig.world.insert_resource(clamped_forest());
    rig.grant_realm();
    let fast = EntityId::pack(EntityKind::Debris, 1, 7, 1);
    let slow = EntityId::pack(EntityKind::Debris, 1, 7, 2);
    let pose_with = |vel: DVec3| StampedPose {
        vel,
        ..StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(99))
    };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        for (id, vel) in [
            (fast, DVec3::new(10.0, 0.0, 0.0)),
            (slow, DVec3::new(0.0, 1.5, 0.0)),
        ] {
            owned.0.insert(
                id,
                Transient {
                    pose: pose_with(vel),
                    anchor_fence: Fence(1),
                    status: TransientStatus::Held { outbound: None },
                    prev_at: UniverseTick(0),
                    prev_offset: LatticePos::ORIGIN,
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
        }
    }
    let _ = rig.tick(vec![]);
    let owned = rig.world.resource::<OwnedTransients>();
    // ★ 2026-09-05 (owner ruling 2026-08-27): a transfer never changes a speed — the 10 m/s debris
    // arrives at 10 m/s and keeps it; the per-tick re-clamp to the governed ceiling is deleted.
    assert_eq!(
        owned.0[&fast].pose.vel,
        DVec3::new(10.0, 0.0, 0.0),
        "a fast transient keeps the speed it arrived with — never re-clamped",
    );
    assert_eq!(
        owned.0[&fast].pose.universe_tick,
        UniverseTick(100),
        "…and it is advanced",
    );
    assert_eq!(
        owned.0[&slow].pose.vel,
        DVec3::new(0.0, 1.5, 0.0),
        "a sub-ceiling transient is untouched bit-for-bit",
    );
}

#[test]
fn occupant_movement_dilates_with_the_realm_time_multiplier() {
    // A realm's SUBJECTIVE time factor scales OCCUPANT movement: a slow-time realm (0.5) advances the
    // dot HALF as far per tick. ★ S1.6: the law's step length is the tick's times the factor, so the
    // walker covers half as far per tick at the same speed; the step is read once the walker holds its
    // speed (the rig's suit reaches it in one tick at the factor 1, in two at 0.5).
    let step_len_at = |mult: f64| {
        let mut rig = Rig::with_config(StubConfig {
            time_multiplier: mult,
            ..config()
        });
        rig.grant_realm();
        let _ = rig.attach();
        // Pure forward input (movement = [forward, strafe, up]), held.
        let _ = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
        for _ in 0..9 {
            let _ = rig.tick(vec![]);
        }
        let before = total_m(&rig.world.resource::<Dots>().0[&SESSION].pose.pos);
        let _ = rig.tick(vec![]);
        (total_m(&rig.world.resource::<Dots>().0[&SESSION].pose.pos) - before).length()
    };
    // The factor 1.0: the whole kinematic step (`move_speed 2.0 · dt 0.05` = 0.1), within two reads of the place grid.
    assert!((step_len_at(1.0) - 2.0 * 0.05).abs() <= 2.0 * PLACE_GRID_M);
    // The 0.5-multiplier realm moved half as far (time dilation), within the same two reads.
    assert!((step_len_at(0.5) - 0.5 * 2.0 * 0.05).abs() <= 2.0 * PLACE_GRID_M);
}

#[test]
fn every_discard_reason_is_logged() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let _ = rig.tick(vec![input_msg(5, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);

    // DuplicateSeq: same seq again.
    let _ = rig.tick(vec![input_msg(5, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    // StaleFence: fence below the session's.
    let _ = rig.tick(vec![input_msg(
        6,
        Fence::GENESIS,
        [1.0, 0.0, 0.0],
        [0.0, 0.0],
    )]);
    // MalformedInput: undecodable payload.
    let bad = GatewayToShard::SessionInput {
        session: SESSION,
        fence: Fence(1),
        input_bytes: vec![0xFF],
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Input, &bad)]);
    // UnknownSession.
    let unknown = GatewayToShard::SessionInput {
        session: SessionId(0xBB),
        fence: Fence(1),
        input_bytes: vec![],
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Input, &unknown)]);
    // PendingAuthority: input for a provisional (ungranted) dot.
    let _ = rig.attach_request(SessionId(0xCC), GATEWAY);
    let pending = GatewayToShard::SessionInput {
        session: SessionId(0xCC),
        fence: Fence(1),
        input_bytes: vec![],
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Input, &pending)]);
    // NonFiniteInput: a forged NaN component is caught by the finite gate.
    let _ = rig.tick(vec![input_msg(
        6,
        Fence(1),
        [f32::NAN, 0.0, 0.0],
        [0.0, 0.0],
    )]);

    let log = rig.world.resource::<InputLog>();
    assert_eq!(log.applied(), vec![(SESSION, 5)]);
    assert_eq!(
        log.discarded(),
        vec![
            (SESSION, Some(5), DiscardReason::DuplicateSeq),
            (SESSION, None, DiscardReason::StaleFence),
            (SESSION, None, DiscardReason::MalformedInput),
            (SessionId(0xBB), None, DiscardReason::UnknownSession),
            (SessionId(0xCC), None, DiscardReason::PendingAuthority),
            (SESSION, Some(6), DiscardReason::NonFiniteInput),
        ]
    );
}

#[test]
fn non_finite_input_is_discarded_and_never_poisons_the_pose() {
    // ROB-1 (whole-codebase audit): a forged/corrupt NaN or Inf input must NEVER
    // integrate — NaN sticks in the authoritative pose forever and fans out to every
    // observer. The finite gate discards + counts it, the pose stays untouched, and
    // the seq does NOT advance (the input was never applied), so a subsequent FINITE
    // datagram at the same seq applies normally — the session is not wedged.
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let _ = rig.tick(vec![input_msg(
        1,
        Fence(1),
        [f32::NAN, 0.0, 0.0],
        [f32::INFINITY, 0.0],
    )]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(
        total_m(&dot.pose.pos),
        vd_core::glam::DVec3::ZERO,
        "pose untouched"
    );
    // Split asserts (no `&&` short-circuit branch — the HR5 coverage discipline).
    assert_eq!(dot.yaw, 0.0, "yaw untouched");
    assert_eq!(dot.pitch, 0.0, "pitch untouched");

    // The same seq, now finite: applies (the poisoned datagram never consumed it).
    let _ = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let log = rig.world.resource::<InputLog>();
    assert_eq!(log.applied(), vec![(SESSION, 1)]);
    assert_eq!(
        log.discarded(),
        vec![(SESSION, Some(1), DiscardReason::NonFiniteInput)]
    );
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert!(
        total_m(&dot.pose.pos).is_finite(),
        "authoritative pose finite"
    );
    assert!(
        total_m(&dot.pose.pos).z < 0.0,
        "the finite input integrated (moved -Z)"
    );
}

#[test]
fn action_bits_are_inert_two_datagrams_differing_only_in_action_bits_integrate_identically() {
    // D-41 / D-39.1 MECHANICAL-GUARD TRIPWIRE (exists-to-be-flipped). Every action bit EXCEPT THE
    // STICK'S OWN is INERT in the current integrator, so two inputs identical EXCEPT for those bits
    // MUST integrate to the identical authoritative pose today. ★ The stick's own bits (the pilot's
    // pitch keys and, since the physics track's S1.6, the boost: `vd_core::controls`) are part of the
    // stick: a held key, latest wins, nothing in the world changes by them. ★ The suit's switch bit
    // (the step 1 plan's §3.27 item 3) is excepted too: it is the parity of the switch key's presses, a
    // level that every datagram carries, so a lost datagram cannot lose a press. This flips RED the day the
    // reliable client→shard discrete-action arm makes the sim consume another bit (its named
    // consumers: P6 block-edit-forward + P11 PvP fire-registration, DEFERRED D-39.1) — a hard guard
    // that world-mutating actions (esp. PvP fire-reg) can NEVER be silently gated onto the lossy
    // UNRELIABLE input datagram that `action_bits` rides.
    use vd_core::controls::{
        BOOST_INDEX, PILOT_PITCH_DOWN_INDEX, PILOT_PITCH_UP_INDEX, SUIT_SWITCH_INDEX, mask_of,
    };
    let stick_bits = mask_of(BOOST_INDEX)
        | mask_of(PILOT_PITCH_UP_INDEX)
        | mask_of(PILOT_PITCH_DOWN_INDEX)
        | mask_of(SUIT_SWITCH_INDEX);
    let mut inert = Rig::new();
    inert.grant_realm();
    let _ = inert.attach();
    let mut set = Rig::new();
    set.grant_realm();
    let _ = set.attach();

    // A non-trivial input (movement + look both non-zero) so the pose actually MOVES — proving the
    // two agree on a REAL integration, not on a shared do-nothing origin.
    let movement = [1.0f32, 0.5, -0.25];
    let look = [0.3f32, 0.1];
    let _ = inert.tick(vec![input_msg_bits(1, Fence(1), movement, look, 0)]);
    let _ = set.tick(vec![input_msg_bits(
        1,
        Fence(1),
        movement,
        look,
        !stick_bits,
    )]);

    let dot_inert = inert.world.resource::<Dots>().0[&SESSION];
    let dot_set = set.world.resource::<Dots>().0[&SESSION];
    // Dot is Copy + PartialEq (pose + yaw + pitch + vel): ONE equality assert is the strongest,
    // HR5-coverage-safe identical-pose check (no `matches!` false-arm, no `&&` short-circuit).
    assert_eq!(
        dot_inert, dot_set,
        "action_bits is inert: 0 vs every bit but the stick's must not change the integrated pose"
    );
}

/// ★ THE BOOST IS THE STICK'S (S1.6, decision 4): the `Shift` bit asks the suit's top speed, held until a newer input.
/// In the rig the suit's top is its cruise, so the bit changes the walker's record and never its pose.
#[test]
fn the_boost_bit_is_held_on_the_walker_until_a_newer_input() {
    use vd_core::controls::{BOOST_INDEX, mask_of};
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    assert!(!rig.world.resource::<Dots>().0[&SESSION].walker().boost);
    let _ = rig.tick(vec![input_msg_bits(
        1,
        Fence(1),
        [1.0, 0.0, 0.0],
        [0.0, 0.0],
        mask_of(BOOST_INDEX),
    )]);
    let _ = rig.tick(vec![]);
    assert!(rig.world.resource::<Dots>().0[&SESSION].walker().boost);
    let _ = rig.tick(vec![input_msg(2, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    assert!(!rig.world.resource::<Dots>().0[&SESSION].walker().boost);
}

/// ★ G-SWITCH 8, THE SWITCH'S LANE (the step 1 plan's §3.27 item 3, written before the run): the first datagram notes the
/// switch bit and turns nothing; a changed bit turns the suit's switch over once; the same bit again changes nothing; two
/// presses inside lost datagrams change nothing; the seq gate refuses an older datagram. ★ CORRECTED by S1.9 part 2 (the
/// step 1 plan's §3.31 item 4 and gate 8, named before the run): an arrival KEEPS the bit (the parity crosses with the
/// records, and the window keeps its parity over the scene swap), so a press made while the crossing flew turns the
/// switch over once; before, an arrival forgot the bit and that press was lost.
#[test]
fn g_switch_8_the_switch_bit_turns_the_suit_over_once_per_change_and_its_first_read_only_notes_it()
{
    use vd_core::controls::{SUIT_SWITCH_INDEX, mask_of};
    use vd_core::occupant::{EVA_SUIT, Suit};
    let on = mask_of(SUIT_SWITCH_INDEX);
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    rig.world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION)
        .expect("the dot")
        .walker_mut()
        .suit = Some(Suit {
        engaged: Some(false),
        ..Suit::worn(EVA_SUIT)
    });
    let engaged = |rig: &Rig| {
        rig.world.resource::<Dots>().0[&SESSION]
            .walker()
            .suit
            .and_then(|s| s.engaged)
    };
    let send = |rig: &mut Rig, seq: u64, bits: u32| {
        let _ = rig.tick(vec![input_msg_bits(
            seq,
            Fence(1),
            [0.0; 3],
            [0.0, 0.0],
            bits,
        )]);
    };
    // The first read notes the bit.
    send(&mut rig, 1, on);
    assert_eq!(
        engaged(&rig),
        Some(false),
        "the first read only notes the bit"
    );
    send(&mut rig, 2, on);
    assert_eq!(engaged(&rig), Some(false), "the same bit changes nothing");
    // A press: the bit changes, the switch turns on once.
    send(&mut rig, 3, 0);
    assert_eq!(
        engaged(&rig),
        Some(true),
        "a changed bit turns the switch over"
    );
    send(&mut rig, 4, 0);
    assert_eq!(engaged(&rig), Some(true), "and only once");
    // Two presses inside the lost datagrams 5 and 6: datagram 7 carries the same parity.
    send(&mut rig, 7, 0);
    assert_eq!(engaged(&rig), Some(true), "two presses change nothing");
    // An older datagram is refused by the seq gate.
    send(&mut rig, 6, on);
    assert_eq!(engaged(&rig), Some(true), "an older datagram turns nothing");
    // An arrival keeps the bit: a press made while the crossing flew turns the switch over once.
    {
        let mut dots = rig.world.resource_mut::<Dots>();
        let dot = dots.0.get_mut(&SESSION).expect("the dot");
        let pose = dot.pose;
        dot.adopt_pose(pose);
        assert_eq!(dot.walker().switch_seen, Some(false));
    }
    send(&mut rig, 8, on);
    assert_eq!(
        engaged(&rig),
        Some(false),
        "after an arrival a press made in flight turns the switch over"
    );
    send(&mut rig, 9, on);
    assert_eq!(
        engaged(&rig),
        Some(false),
        "and the same bit again changes nothing"
    );
}

#[test]
fn a_higher_input_fence_upgrades_the_session() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let _ = rig.tick(vec![input_msg(1, Fence(4), [0.0, 0.0, 0.0], [0.0, 0.0])]);
    assert_eq!(
        rig.world.resource::<Dots>().0[&SESSION].session_fence,
        Fence(4)
    );
    assert_eq!(
        rig.world.resource::<InputLog>().applied(),
        vec![(SESSION, 1)]
    );
}

#[test]
fn detach_is_two_phase_release_via_the_directory() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let entity = rig.world.resource::<Dots>().0[&SESSION].entity;
    let detach = GatewayToShard::DetachSession {
        session: SESSION,
        fence: Fence(1),
    };
    // Phase 1: the dot stays HELD (departing); the retry driver sends the
    // revoke on the following tick (and every tick until confirmed).
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &detach)]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert!(dot.departing, "held until the directory releases it");
    let sent = rig.tick(vec![]);
    let revokes: Vec<InterShardFlow> = sent
        .iter()
        .filter(|(to, _, _)| *to == ORCH)
        .map(|(_, _, bytes)| postcard::from_bytes(bytes).expect("decode"))
        .collect();
    assert!(
        revokes.contains(&InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
            key: DirectoryKey::Entity(entity),
            fence: Fence(1),
        })),
        "the entity revoke is on its way"
    );
    // Departing dots no longer consume input.
    let _ = rig.tick(vec![input_msg(9, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    assert_eq!(
        rig.world.resource::<InputLog>().discarded().last().copied(),
        Some((SESSION, None, DiscardReason::Departing))
    );
    // Phase 2: the headless entity head confirms the revoke — despawn + reply.
    let gone = DirectoryReply::Head {
        key: DirectoryKey::Entity(entity),
        record: None,
    };
    let sent = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(gone),
    )]);
    assert_eq!(rig.world.resource::<Dots>().0.len(), 0);
    let confirms: Vec<ShardToGateway> = sent
        .iter()
        .filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Control))
        .map(|(_, _, bytes)| postcard::from_bytes(bytes).expect("decode"))
        .collect();
    assert_eq!(
        confirms,
        vec![ShardToGateway::SessionDetached { session: SESSION }]
    );
    // Unknown-session detach still confirms immediately (idempotent).
    let sent = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &detach)]);
    let confirm: ShardToGateway = postcard::from_bytes(&sent[0].2).expect("decode");
    assert_eq!(
        confirm,
        ShardToGateway::SessionDetached { session: SESSION }
    );
    assert_eq!(
        confirm.into_snapshot_bytes(),
        None,
        "only frames carry snapshot bytes"
    );
    // A provisional (ungranted) dot: its ask is on its way, so the directory makes its record. ★ RESTATED (F8-16c, rule B-16;
    // ruling PH83; the step 1 plan's §3.125): it detached immediately, and that record stayed for good. Now the confirmation
    // comes when the record is given back.
    let _ = rig.attach_request(SessionId(0xDD), GATEWAY);
    let detach_pending = GatewayToShard::DetachSession {
        session: SessionId(0xDD),
        fence: Fence(1),
    };
    let key = DirectoryKey::Entity(rig.world.resource::<Dots>().0[&SessionId(0xDD)].entity);
    let revoke = InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
        key,
        fence: Fence(3),
    });
    let no_record = DirectoryReply::Head { key, record: None };
    let steps = [
        vec![wire_msg(GATEWAY, MsgClass::Control, &detach_pending)],
        vec![head(key, SHARD, Fence(3))],
        vec![],
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::DirectoryReply(no_record),
        )],
    ];
    let told: Vec<(usize, bool, bool)> = steps
        .into_iter()
        .map(|words| {
            let sent = rig.tick(words);
            let confirms = sent
                .iter()
                .filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Control))
                .count();
            let stays = rig
                .world
                .resource::<Dots>()
                .0
                .contains_key(&SessionId(0xDD));
            (confirms, to_orch(&sent).contains(&revoke), stays)
        })
        .collect();
    assert_eq!(
        told,
        [
            (0, false, true),
            (0, false, true),
            (0, true, true),
            (1, true, false)
        ],
        "(the confirmations, whether the record is given back, whether the copy stays) at the log-out, at the grant's answer, \
         one tick later, and at the head with no record"
    );
}

#[test]
fn window_control_registers_refreshes_and_closes_the_registry_idempotently() {
    // THE WINDOW LANE, Slice A (rebased from the Slice-0 fail-closed drop — the registry this
    // control lane was owed now EXISTS): an open REGISTERS under (opener, id); a duplicate
    // open of the same scope is the keep-alive (refreshes the TTL, counted apart); a re-used
    // id under a NEW scope replaces the window whole; a close removes it; a close of an
    // unknown id is a COUNTED no-op (the polite fast path racing the TTL backstop). Never
    // `undecodable`, never a reply, never a dot.
    let mut rig = Rig::new();
    rig.grant_realm();
    let open = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    let sent = rig.tick(vec![
        wire_msg(GATEWAY, MsgClass::Control, &open),
        wire_msg(GATEWAY, MsgClass::Control, &open), // the keep-alive re-assert
    ]);
    // A registered Occupants window on a region-less rig: the emitter runs (empty roster ⇒
    // an empty-rows WindowFrame each tick — the leaf's per-tick stamp) — nothing else.
    let control_replies = sent
        .iter()
        .filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Control))
        .count();
    // ★ RE-BASED IN S10: a window open now DOES draw one reliable reply — the static roster, stated
    // once instead of riding every tick's frame. The point this guarded (a window open mints nothing
    // and starts no session) is asserted directly below and is untouched. (★ RESTATED by F8-17b, stage S4t: the whole list has a beginning and an end, and
    // nobody is in it here.)
    assert_eq!(
        control_replies, 2,
        "the static roster, said once: its beginning and its end"
    );
    assert_eq!(rig.world.resource::<Dots>().0.len(), 0, "no dot minted");
    {
        let stats = rig.world.resource::<StubStats>();
        assert_eq!(stats.windows_opened, 1, "one window registered");
        assert_eq!(stats.window_reasserted, 1, "the duplicate refreshed it");
        assert_eq!(stats.windows_open, 1, "the gauge reads the registry");
        assert_eq!(stats.undecodable, 0, "window control is NOT garbage");
    }
    let held = rig.world.resource::<OpenWindows>();
    assert_eq!(held.len(), 1);
    let place = (GATEWAY, WindowId(1));
    assert_eq!(held.scope_of(place), Some(WindowScope::Occupants));
    // A re-used id under a NEW scope replaces the window (fresh baselines, counted as opened).
    let rescope = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Child(RealmId::Planet(9)),
        static_held: None,
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &rescope)]);
    assert_eq!(rig.world.resource::<StubStats>().windows_opened, 2);
    let held = rig.world.resource::<OpenWindows>();
    let round = WindowScope::Child(RealmId::Planet(9));
    assert_eq!(held.scope_of(place), Some(round));
    assert_eq!(held.len(), 1, "the older window is gone");
    // Close removes it; a second close of the now-unknown id is a counted no-op.
    let close = GatewayToShard::WindowClose {
        window: WindowId(1),
    };
    let _ = rig.tick(vec![
        wire_msg(GATEWAY, MsgClass::Control, &close),
        wire_msg(GATEWAY, MsgClass::Control, &close),
    ]);
    let held = rig.world.resource::<OpenWindows>();
    assert_eq!((held.len(), held.scope_of(place)), (0, None));
    {
        let stats = rig.world.resource::<StubStats>();
        assert_eq!(stats.window_close_unknown, 1, "the second close counted");
        assert_eq!(stats.windows_open, 0, "zero subscribers ⇒ zero windows");
    }
}

#[test]
fn stale_fence_detach_is_discarded_with_reason() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    // Upgrade the session fence, then detach with the old one.
    let _ = rig.tick(vec![input_msg(1, Fence(4), [0.0, 0.0, 0.0], [0.0, 0.0])]);
    let stale = GatewayToShard::DetachSession {
        session: SESSION,
        fence: Fence(1),
    };
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &stale)]);
    assert_eq!(rig.world.resource::<Dots>().0.len(), 1, "dot survives");
    let log = rig.world.resource::<InputLog>();
    assert_eq!(
        log.discarded().last().copied(),
        Some((SESSION, None, DiscardReason::StaleFence))
    );
}

#[test]
fn frames_carry_all_dots_and_count_monotonically() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    // A second session through the same gateway (full grant flow).
    let _ = rig.attach_request(SessionId(0xBB), GATEWAY);
    let _ = rig.confirm_entity_grant(SessionId(0xBB));
    let sent = rig.tick(vec![]);
    let frames = decode_frames(&sent);
    assert_eq!(frames.len(), 1, "one gateway, one frame");
    let snap = &frames[0];
    assert_eq!(snap.sub, SubId(0));
    assert_eq!(snap.entities.len(), 2, "both dots present");
    assert_eq!(snap.source_tick, vd_core::TickId(1));
    assert_eq!(snap.universe_tick, UniverseTick(100));
    // Frame ids increment.
    let next = decode_frames(&rig.tick(vec![]));
    assert_eq!(next[0].frame_id, snap.frame_id + 1);
}

#[test]
fn a_large_world_partitions_into_multiple_under_budget_frames() {
    // GW-1: many dots exceed the datagram budget, so the snapshot ships as
    // several same-frame_id sibling chunks, each encoding under the budget,
    // together carrying EVERY entity (no silent MTU drop).
    let mut rig = Rig::with_config(StubConfig {
        snapshot_datagram_budget: 300,
        ..config()
    });
    rig.grant_realm();
    // Insert 12 granted dots directly (bypassing the attach handshake).
    {
        let mut dots = rig.world.resource_mut::<Dots>();
        for n in 0..12u64 {
            dots.0.insert(
                SessionId(u128::from(n) + 1),
                Dot {
                    last_stick: None,
                    walk_stick: None,
                    stick_at: vd_core::TickId(0),
                    stick_said: vd_core::UniverseTick(0),
                    session_ask_at: vd_core::TickId(0),
                    walker: Some(crate::stub::walker::Walker::login(&config())),
                    entity: EntityId::pack(EntityKind::Player, 10, n, n as u32),
                    account: AccountId(n as u128),
                    session_fence: Fence(1),
                    gateway: GATEWAY,
                    granted: true,
                    input_active: false,
                    adopting: false,
                    authority: Authority::Owned { fence: Fence(1) },
                    departing: false,
                    entity_fence: Fence(1),
                    pose: StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(100)),
                    yaw: 0.0,
                    pitch: 0.0,
                    up: vd_core::glam::DVec3::Y,
                    last_applied_seq: None,
                    look_extent_m: vd_core::look::OCCUPANT_FIGURE_EXTENT_M,
                    prev_at: UniverseTick(0),
                    prev_offset: LatticePos::ORIGIN,
                    before_bytes: None,
                    placed_by: None,
                },
            );
        }
    }
    let frames = decode_frames(&rig.tick(vec![]));
    assert!(
        frames.len() > 1,
        "12 dots must partition into multiple frames"
    );
    // Every chunk is under budget and the union is all 12 entities.
    let mut all_entities = std::collections::BTreeSet::new();
    for f in &frames {
        let encoded = postcard::to_allocvec(f).expect("encode").len();
        assert!(encoded <= 300, "chunk encodes to {encoded} > 300");
        for e in &f.entities {
            all_entities.insert(e.entity);
        }
    }
    assert_eq!(all_entities.len(), 12, "no entity lost across chunks");
    // §6.3: every chunk of ONE tick shares the SAME frame_id (each self-contained
    // latest-wins) so a reordered sibling chunk is never dropped as stale.
    let ids: std::collections::BTreeSet<u64> = frames.iter().map(|f| f.frame_id).collect();
    assert_eq!(ids.len(), 1, "all chunks of one tick share a frame_id");
    let tick0_id = *ids.iter().next().expect("at least one chunk");
    // The next tick's chunks all share a STRICTLY GREATER frame_id: the counter
    // advances exactly once per tick (monotonic between ticks, stable within one).
    let next = decode_frames(&rig.tick(vec![]));
    assert!(next.len() > 1, "still partitioned the next tick");
    let next_ids: std::collections::BTreeSet<u64> = next.iter().map(|f| f.frame_id).collect();
    assert_eq!(
        next_ids.len(),
        1,
        "next tick's chunks also share one frame_id"
    );
    assert_eq!(
        *next_ids.iter().next().expect("chunk"),
        tick0_id + 1,
        "frame_id advances exactly once per tick"
    );
}

#[test]
fn two_gateways_each_get_the_frame() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let _ = rig.attach();
    let other_gateway = NodeId(21);
    let _ = rig.attach_request(SessionId(0xBB), other_gateway);
    let _ = rig.confirm_entity_grant(SessionId(0xBB));
    let sent = rig.tick(vec![]);
    let snapshot_targets: Vec<NodeId> = sent
        .iter()
        .filter(|(_, class, _)| *class == MsgClass::Snapshot)
        .map(|(to, _, _)| *to)
        .collect();
    assert_eq!(snapshot_targets, vec![GATEWAY, other_gateway]);
}

#[test]
fn minted_entities_are_unique_and_structured() {
    let mut mint = EntityMint::new(LifeDraw(0), 1);
    let a = mint_entity(&mut mint, SHARD);
    let b = mint_entity(&mut mint, SHARD);
    assert_ne!(a, b);
    assert_eq!(a.seq(), 0);
    assert_eq!(b.seq(), 1);
    assert_eq!(a.kind_tag(), EntityKind::Player as u8);
    assert_eq!(a.mint_shard(), 10);
}

#[test]
fn input_log_is_a_bounded_window_with_exact_totals() {
    // SCALE-3: a small window holds only the NEWEST entries (no unbounded
    // growth), while the totals are EXACT and evictions are counted.
    let mut log = InputLog::new(3);
    for seq in 0..10u64 {
        log.record_applied(SessionId(1), seq);
    }
    for seq in 0..4u64 {
        log.record_discarded(SessionId(2), Some(seq), DiscardReason::DuplicateSeq);
    }
    // Window holds the last 3 of each; totals count everything.
    assert_eq!(log.applied().len(), 3);
    assert_eq!(
        log.applied(),
        vec![(SessionId(1), 7), (SessionId(1), 8), (SessionId(1), 9)]
    );
    assert_eq!(log.discarded().len(), 3);
    assert_eq!(log.applied_total, 10);
    assert_eq!(log.discarded_total, 4);
    // 7 applied + 1 discarded evicted from the windows.
    assert_eq!(log.window_evictions, 8);
    // Capacity floors at 1.
    let mut tiny = InputLog::new(0);
    tiny.record_applied(SessionId(9), 1);
    tiny.record_applied(SessionId(9), 2);
    assert_eq!(tiny.applied(), vec![(SessionId(9), 2)]);
}

// ===== ★ THE HULL SPEAKS FOR ITSELF (D-MOVE-2; owner rulings 2026-08-31 / 2026-09-01) =========

/// The stored row a built hull is: what it weighs, how wide it is to the air, and how hard it pushes.
fn a_built_hull() -> vd_core::built::BuiltBody {
    vd_core::built::BuiltBody {
        realm: config().realm,
        owner: AccountId(1000),
        blueprint: vd_core::built::BlueprintId(0),
        bound: vd_core::geometry::Boundary::Shell { r: 20.0 },
        look: vd_core::geometry::Boundary::Shell { r: 20.0 },
        facts: vd_core::built::BuiltFacts {
            mass_g: 50_000_000,
            cross_section_mm2: 12_000_000,
            drag_micro: 820_000,
            max_push_micro_mps2: 98_100_000,
            max_turn_micro_radps2: 800_000,
        },
        fence: Fence::GENESIS,
    }
}

/// Every `ChildDrive` a tick sent, with the node it went to — what this realm is DOING.
fn child_drives(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
) -> Vec<(NodeId, vd_wire::intershard::ChildDrive)> {
    sent.iter()
        .filter_map(
            |(to, _, bytes)| match postcard::from_bytes::<InterShardFlow>(bytes) {
                Ok(InterShardFlow::ChildDrive(d)) => Some((*to, d)),
                _ => None,
            },
        )
        .collect()
}

/// Every `ChildFacts` a tick sent, with the node it went to — what this realm IS.
fn child_facts(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
) -> Vec<(NodeId, vd_wire::intershard::ChildFacts)> {
    sent.iter()
        .filter_map(
            |(to, _, bytes)| match postcard::from_bytes::<InterShardFlow>(bytes) {
                Ok(InterShardFlow::ChildFacts(f)) => Some((*to, f)),
                _ => None,
            },
        )
        .collect()
}

/// ★ A HULL WITH NO STORED ROW SAYS NOTHING, AND THE SAME HULL WITH ONE FLIES (owner, 2026-09-01).
///
/// A hull whose facts nobody wrote is a hull nobody knows the mass of. Guessing one flies it wrong
/// for ever with nothing to say so, so silence is the honest answer — the same silence a realm with
/// no engines gives. The moment the row lands, the same pilot's stick reaches the parent.
///
/// ★ AND THE SWITCH DECIDES, NOT THE KIND. This rig's realm is unchanged; only the shard's carried
/// profile and its stored body differ. Written as "is this a ship?", a station with thrusters could
/// never fly (HR3: never match on a shard kind in a feature).
#[test]
fn a_hull_states_nothing_until_a_body_says_what_it_is_and_then_it_states_its_push() {
    let profile = crate::capability::profiles::ship().expect("a hull that pushes itself");
    let mut rig = Rig::with_config_and_kind(config(), NodeKind::Shard(profile));
    rig.grant_realm();
    rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    let _ = rig.attach();

    // A pilot holds the stick full forward. No stored row yet, so the hull states nothing at all.
    let quiet = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let (drives, facts) = (child_drives(&quiet), child_facts(&quiet));
    assert_eq!(
        drives,
        vec![],
        "a hull nobody knows the mass of says nothing"
    );
    assert_eq!(facts, vec![], "and it declares nothing either");

    // The row lands. Now the same stick reaches the parent.
    *rig.world.resource_mut::<crate::stub::drive::OwnBody>() =
        crate::stub::drive::OwnBody(Some(a_built_hull()));
    let sent = rig.tick(vec![input_msg(2, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let (drives, facts) = (child_drives(&sent), child_facts(&sent));

    assert_eq!(drives.len(), 1, "one hull, one drive: {drives:?}");
    let (to, drive) = &drives[0];
    assert_eq!(
        *to, ANCESTOR,
        "it went to the node holding the parent realm"
    );
    assert_eq!(drive.child, config().own_coord, "and it named itself");
    assert_eq!(
        drive.child_fence,
        Fence(1),
        "carrying the granted incarnation"
    );
    assert_eq!(
        drive.push,
        [0, 0, -98_100_000],
        "the hull's OWN rated push, straight along its nose"
    );

    assert_eq!(facts.len(), 1, "and it stated what it IS, once: {facts:?}");
    let (to, what_i_am) = &facts[0];
    assert_eq!(*to, ANCESTOR);
    assert_eq!(what_i_am.mass_g, 50_000_000);
    assert_eq!(what_i_am.cross_section_mm2, 12_000_000);
    assert_eq!(what_i_am.drag_micro, 820_000);

    // The next tick restates the push and NOT the facts: a declared property says nothing twice.
    let again = rig.tick(vec![input_msg(3, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let (drives, facts) = (child_drives(&again), child_facts(&again));
    assert_eq!(drives.len(), 1, "the push is per tick");
    assert_eq!(facts.len(), 0, "the facts are on change only");
}
