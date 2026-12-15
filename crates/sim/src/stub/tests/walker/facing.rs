//! ★ S1.9 PART 2's GATES OF THE FACING (PH32; the step 1 plan's §3.31 gates 1 and 2, every stand and every tolerance
//! written before the build and the run): the facing is carried by the smallest turn of the up (G-HEADING, cure 2), and
//! an arrival takes the realm's up (G-LOOK-ARRIVAL, cure 4). The rigs run the pure step (`stub::walker::walker_step`) on
//! the home planet's field, its told turn, its level and its plain ground, at the game's step.

use super::*;

/// The stand `d` metres of arc from the realm's −Y point, on the equator of the turn's axis (the direction
/// `(sin θ, −cos θ, 0)` with `θ = d / R`), with the walker's feet on the floor.
fn near_minus_y(d: f64) -> DVec3 {
    let theta = d / HOME_LEVEL_M;
    let dir = DVec3::new(theta.sin(), -theta.cos(), 0.0);
    dir * floor_at(&Round::PLAIN, dir * HOME_LEVEL_M)
}

/// A walker at `at` with `walker`'s records, its look toward −Z (the yaw derived in its up's frame), then turned `turn`
/// rad more about its up and pitched `pitch` rad.
fn looking_minus_z(at: DVec3, walker: Walker, turn: f64, pitch: f64) -> Dot {
    let mut dot = walker_at(at, walker);
    let (yaw, _) = kinematics::yaw_pitch_in_frame(dot.up, DQuat::IDENTITY);
    dot.yaw = yaw + turn;
    dot.pitch = pitch;
    dot.pose.orient = kinematics::orient_in_frame(dot.up, dot.yaw, dot.pitch);
    dot
}

/// The gaze of a walker: its facing's forward.
fn gaze(dot: &Dot) -> DVec3 {
    dot.pose.orient * DVec3::NEG_Z
}

/// The look's pitch against the walker's level: `asin(gaze · up)`.
fn pitch_on_level(dot: &Dot) -> f64 {
    gaze(dot).dot(dot.up).clamp(-1.0, 1.0).asin()
}

/// The angle between two directions, radians (exact for small angles, unlike `acos`).
fn angle(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// What a walk reads: the worst distance of a place from the plane of the first step (through the realm's centre, the
/// place and the velocity after the first step), the worst change of the look's pitch against the level from its first
/// value, and the distance travelled.
fn heading_of(mut dot: Dot, stick: [f32; 3], steps: u64) -> (f64, f64, f64) {
    let ambient = home();
    let pitch0 = pitch_on_level(&dot);
    let start = at_of(&dot);
    step(&mut dot, 1, stick, &ambient, Some(&Round::PLAIN)).expect("the walker steps");
    let normal = at_of(&dot).cross(dot.pose.vel).normalize();
    let mut pitch_off = (pitch_on_level(&dot) - pitch0).abs();
    let mut off = 0.0_f64;
    for k in 2..=steps {
        step(&mut dot, k, stick, &ambient, Some(&Round::PLAIN)).expect("the walker steps");
        off = off.max(normal.dot(at_of(&dot)).abs());
        pitch_off = pitch_off.max((pitch_on_level(&dot) - pitch0).abs());
    }
    (off, pitch_off, (at_of(&dot) - start).length())
}

/// ★ G-HEADING (§3.31 gate 1; cure 2). On the home planet's floor, 10 m, 100 m and 1 km from the realm's −Y point on the
/// equator of the turn's axis, a walker looks toward −Z and walks the full stick forward with the switch off for 500
/// steps; at 100 m a walk with the look turned 0.7 rad and pitched 0.3 rad, and a cruise 10 m over the floor with the
/// switch on, the same look, 100 steps. THE TOLERANCES: every place within 1 mm of the plane of the first step; the
/// look's pitch against the level within 10⁻⁹ rad of its first value at every step. Every row is read before one
/// assertion; each case travels at least 10 m (the rig's own guard).
#[test]
fn g_heading_a_still_look_walks_a_great_circle_at_every_place() {
    let cruise_start = {
        let floor = near_minus_y(100.0);
        floor + floor.normalize() * 10.0
    };
    let cases: [(&str, Dot, u64); 5] = [
        (
            "a walk 10 m from −Y",
            looking_minus_z(near_minus_y(10.0), login(), 0.0, 0.0),
            500,
        ),
        (
            "a walk 100 m from −Y",
            looking_minus_z(near_minus_y(100.0), login(), 0.0, 0.0),
            500,
        ),
        (
            "a walk 1 km from −Y",
            looking_minus_z(near_minus_y(1_000.0), login(), 0.0, 0.0),
            500,
        ),
        (
            "a walk 100 m from −Y, the look turned 0.7 rad and pitched 0.3 rad",
            looking_minus_z(near_minus_y(100.0), login(), 0.7, 0.3),
            500,
        ),
        (
            "a cruise 10 m up, 100 m from −Y, the look turned 0.7 rad and pitched 0.3 rad",
            looking_minus_z(cruise_start, switched_on(), 0.7, 0.3),
            100,
        ),
    ];
    let rows: Vec<(String, bool)> = cases
        .into_iter()
        .map(|(name, dot, steps)| {
            let (off, pitch_off, travel) = heading_of(dot, [1.0, 0.0, 0.0], steps);
            let row = format!(
                "{name}: off the plane {off:.3e} m (1 mm); the pitch {pitch_off:.3e} rad (1e-9); travelled {travel:.3} m"
            );
            eprintln!("G-HEADING READING: {row}");
            (row, (off <= 1.0e-3) & (pitch_off <= 1.0e-9) & (travel >= 10.0))
        })
        .collect();
    let over: Vec<&String> = rows
        .iter()
        .filter(|(_, within)| !within)
        .map(|(row, _)| row)
        .collect();
    assert_eq!(
        over,
        Vec::<&String>::new(),
        "G-HEADING: the rows past the tolerance"
    );
}

/// ★ G-LOOK-ARRIVAL (§3.31 gate 2; cure 4). A walker hovers 10 m over the plain at the gate's place (`+X`), its switch on
/// and still. It adopts the facing `orient_in_frame(level_up, 2.5, 0.4)` by `Dot::adopt_pose` (`level_up` the realm's
/// up at the step's first instant) and takes one hold step. THE TOLERANCES: the forward turns by at most 10⁻⁹ rad; the
/// pitch against the level is 0.4 rad within 10⁻⁹ rad.
#[test]
fn g_look_arrival_an_arrival_keeps_its_look_on_the_realms_level() {
    let ambient = home();
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let at = floor + DVec3::X * 10.0;
    let mut dot = walker_at(at, switched_on());
    let instants = (
        kinematics::secs_since_epoch(100, 1.0 / GAME_DT),
        kinematics::secs_since_epoch(101, 1.0 / GAME_DT),
    );
    let level_up = -(ambient.pull_at_time(at, instants.0)
        + vd_core::law::centrifugal(home_turn(), at))
    .normalize();
    let look = kinematics::orient_in_frame(level_up, 2.5, 0.4);
    let record = StampedPose {
        orient: look,
        ..dot.pose
    };
    dot.adopt_pose(record);
    let realm = WalkerRealm {
        ambient: &ambient,
        ground: Some(&Round::PLAIN),
        coming: false,
        instants,
        dt_s: GAME_DT,
        // An arrival's first step is a step of its catch-up.
        catching_up: true,
    };
    walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
    let turned = angle(look * DVec3::NEG_Z, gaze(&dot));
    let pitch = pitch_on_level(&dot);
    eprintln!(
        "G-LOOK-ARRIVAL READING: the forward turned {turned:.3e} rad (1e-9); the pitch against the level {pitch:.12} rad \
         (0.4 ± 1e-9); the walker moved {:.3e} m",
        (at_of(&dot) - at).length()
    );
    assert_eq!(
        ((turned <= 1.0e-9), ((pitch - 0.4).abs() <= 1.0e-9)),
        (true, true),
        "the forward turned {turned} rad, the pitch {pitch} rad"
    );
}

/// The two instants of an arrival's first step in these rigs (the gate's ticks 100 and 101).
fn promote_instants() -> (f64, f64) {
    (
        kinematics::secs_since_epoch(100, 1.0 / GAME_DT),
        kinematics::secs_since_epoch(101, 1.0 / GAME_DT),
    )
}

/// One arrival of G-LOOK-PROMOTE: a walker at `at`, its switch on and still, adopts `crossed` (`Dot::adopt_pose`), takes
/// `look` before its first step when one is given (`stub::dot::apply_look`, the one path of an input's look), forgets the
/// look's sum when `forget` holds (the rule before the rider), and takes one hold step of its catch-up in `ambient` on
/// `ground`. The dot after the look (before the step), and after the step.
fn promote_arrival(
    ambient: &Ambient,
    ground: Option<&dyn Ground>,
    at: DVec3,
    crossed: DQuat,
    look: Option<[f64; 2]>,
    forget: bool,
) -> (Dot, Dot) {
    let mut dot = walker_at(at, switched_on());
    let record = StampedPose {
        orient: crossed,
        ..dot.pose
    };
    dot.adopt_pose(record);
    if let Some(look) = look {
        crate::stub::dot::apply_look(&mut dot, look);
    }
    if forget {
        dot.walker_mut().looked = None;
    }
    let looked = dot;
    let realm = WalkerRealm {
        ambient,
        ground,
        coming: false,
        instants: promote_instants(),
        dt_s: GAME_DT,
        // An arrival's first step is a step of its catch-up.
        catching_up: true,
    };
    walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
    (looked, dot)
}

/// A dot's place, velocity and facing as bits: the cell, the offset, the velocity, the facing, the up and the look's two
/// angles.
#[allow(clippy::type_complexity)]
fn step_bits(dot: &Dot) -> (I64Vec3, [u64; 3], [u64; 3], [u64; 4], [u64; 3], [u64; 2]) {
    (
        dot.pose.pos.cell(),
        dot.pose.pos.offset().to_array().map(f64::to_bits),
        dot.pose.vel.to_array().map(f64::to_bits),
        dot.pose.orient.to_array().map(f64::to_bits),
        dot.up.to_array().map(f64::to_bits),
        [dot.yaw.to_bits(), dot.pitch.to_bits()],
    )
}

/// ★ G-LOOK-PROMOTE (S1.9 part 3, rider (t); the step 1 plan's §3.52 gate 1, every tolerance written before the run).
/// The home planet's field: a walker 10 m over the plain at `+X`, its switch on and still, adopts a facing whose own up
/// stands 30° off the realm's up. Walker A takes no look; walker B takes +10° of yaw (an `f32`, as the window sends it)
/// before its first step. (a) After that step B's forward and B's own up are A's, turned by that yaw about A's up: each
/// within 10⁻¹² rad. (b) With +5° of pitch beside the yaw, B is
/// `orient_in_frame(A's up, A's yaw + yaw, clamp(A's pitch + pitch))` within 10⁻¹² rad. (c) The look is live: right
/// after it, before any step, B's facing is the look about the crossed up (today's rule), bit for bit. (d) In open
/// space (no pull) B's step is the step of a walker that keeps no sum, bit for bit.
#[test]
fn g_look_promote_a_look_before_the_first_step_turns_about_the_realms_up() {
    let ambient = home();
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let at = floor + DVec3::X * 10.0;
    let level_up = -(ambient.pull_at_time(at, promote_instants().0)
        + vd_core::law::centrifugal(home_turn(), at))
    .normalize();
    let crossed_up = DQuat::from_axis_angle(DVec3::Z, 30.0_f64.to_radians()) * level_up;
    let crossed = kinematics::orient_in_frame(crossed_up, 2.5, 0.0);
    let off = angle(crossed * DVec3::Y, level_up);
    let yaw = f64::from(10.0_f32.to_radians());
    let pitch = f64::from(5.0_f32.to_radians());
    let plain: Option<&dyn Ground> = Some(&Round::PLAIN);
    let (_, a) = promote_arrival(&ambient, plain, at, crossed, None, false);
    let (looked, b) = promote_arrival(&ambient, plain, at, crossed, Some([yaw, 0.0]), false);
    let (_, b2) = promote_arrival(&ambient, plain, at, crossed, Some([yaw, pitch]), false);
    // (a) B is A turned by the yaw about A's up.
    let turn = DQuat::from_axis_angle(a.up, yaw);
    let fwd = angle(
        b.pose.orient * DVec3::NEG_Z,
        turn * (a.pose.orient * DVec3::NEG_Z),
    );
    let own_up = angle(b.pose.orient * DVec3::Y, turn * (a.pose.orient * DVec3::Y));
    // (b) With the pitch: the angles summed in A's frame, the pitch clamped after the sum.
    let want =
        kinematics::orient_in_frame(a.up, a.yaw + yaw, kinematics::clamp_pitch(a.pitch + pitch));
    let fwd2 = angle(b2.pose.orient * DVec3::NEG_Z, want * DVec3::NEG_Z);
    let up2 = angle(b2.pose.orient * DVec3::Y, want * DVec3::Y);
    // (c) The look is live, about the crossed up.
    let mut arrived = walker_at(at, switched_on());
    arrived.adopt_pose(StampedPose {
        orient: crossed,
        ..arrived.pose
    });
    let live = kinematics::orient_in_frame(
        arrived.up,
        arrived.yaw + yaw,
        kinematics::clamp_pitch(arrived.pitch + 0.0),
    );
    // (d) Open space: the sum changes no step.
    let space = vacuum();
    let (_, kept) = promote_arrival(&space, None, at, crossed, Some([yaw, pitch]), false);
    let (_, dropped) = promote_arrival(&space, None, at, crossed, Some([yaw, pitch]), true);
    // ★ ADDED after the run (a reading, no tolerance; the step 1 plan's §3.53): how far the take-up step itself turns the
    // forward, against the facing just before it. The rule before the rider kept the forward; A took no look.
    let (_, b_before_rider) = promote_arrival(&ambient, plain, at, crossed, Some([yaw, 0.0]), true);
    let step_b = angle(
        looked.pose.orient * DVec3::NEG_Z,
        b.pose.orient * DVec3::NEG_Z,
    );
    let step_b_before_rider = angle(
        looked.pose.orient * DVec3::NEG_Z,
        b_before_rider.pose.orient * DVec3::NEG_Z,
    );
    let step_a = angle(crossed * DVec3::NEG_Z, a.pose.orient * DVec3::NEG_Z);
    eprintln!(
        "G-LOOK-PROMOTE READING: the crossed up {:.6}° off the realm's up; (a) the forward {fwd:.3e} rad, the own up \
         {own_up:.3e} rad (1e-12); (b) the forward {fwd2:.3e} rad, the own up {up2:.3e} rad (1e-12); A's up turned \
         {:.6}° at the take-up; the take-up step turned B's forward {step_b:.3e} rad (the rule before the rider \
         {step_b_before_rider:.3e} rad; A with no look {step_a:.3e} rad)",
        off.to_degrees(),
        angle(crossed * DVec3::Y, a.up).to_degrees()
    );
    assert_eq!(
        ((fwd <= 1.0e-12), (own_up <= 1.0e-12)),
        (true, true),
        "(a) the forward {fwd} rad, the own up {own_up} rad"
    );
    assert_eq!(
        ((fwd2 <= 1.0e-12), (up2 <= 1.0e-12)),
        (true, true),
        "(b) the forward {fwd2} rad, the own up {up2} rad"
    );
    assert_eq!(
        looked.pose.orient.to_array().map(f64::to_bits),
        live.to_array().map(f64::to_bits),
        "(c) the look turns the facing at once, about the crossed up"
    );
    assert_eq!(
        step_bits(&kept),
        step_bits(&dropped),
        "(d) in open space the sum changes no step"
    );
}
