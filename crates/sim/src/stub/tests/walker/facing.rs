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
