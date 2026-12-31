//! ★ THE CURE OF S1.6's DOWNHILL DEFECT: THE WALKER ON A SLOPE (the physics track's step 1; the step 1 plan's §3.25, every
//! fixture and every tolerance written before the build; the owner's word "Proceed with the cure", 2026-12-13).
//!
//! The fixtures stand on the home planet's field, its told turn and its level. `Slope` (in the parent module) is a smooth
//! ramp. `Cells` holds one height for each rung-0 cell, from a profile along `ahead`, and reads it through part A's read
//! (`vd_seed::bend::between_cells`), as the shard reads its ground; or, for step 0's reading, one height a cell (a
//! staircase), as the shard read it before the cure. A step is counted from the first step that reads the stick (step 1).

use super::*;
use crate::stub::stand::{BodyFloor, Patch};
use vd_core::grid::bend;

/// The home planet's rung-0 cells along a face's edge, for the fixtures: the radius is `2N/π`, so a cell at the face's
/// centre is one metre.
fn home_cells() -> u32 {
    (HOME_LEVEL_M * std::f64::consts::FRAC_PI_2).round() as u32
}

/// The direction of the centre of the rung-0 cell that `dir` falls in (`n0` cells along a face's edge).
fn cell_centre(dir: DVec3, n0: u32) -> DVec3 {
    let d = dir.to_array();
    let face = bend::face_of(d);
    let (t, s) = bend::face_coords(face, d);
    let n = f64::from(n0);
    let index = |a: f64| ((a + 1.0) * 0.5 * n).floor().clamp(0.0, n - 1.0);
    let (i, j) = (index(bend::unbend(t)), index(bend::unbend(s)));
    DVec3::from_array(bend::direction(
        face,
        (i + 0.5) / n * 2.0 - 1.0,
        (j + 0.5) / n * 2.0 - 1.0,
    ))
}

/// A ground's height over the level, metres, as a function of the metres along the fixture's `ahead`.
type Profile = Box<dyn Fn(f64) -> f64 + Send + Sync>;

/// A straight ramp that falls `grade` metres a metre along `ahead` (rises where the grade is negative).
fn ramp(grade: f64) -> Profile {
    Box::new(move |x| -grade * x)
}

/// ★ THE CREST (§3.25 item 5): level to `start` metres along `ahead`, then a circle arc of radius `rho` that rounds over
/// into a 60 % slope down (31°), then that slope.
fn crest(start: f64, rho: f64) -> Profile {
    let sin1 = 0.6 / 1.36_f64.sqrt();
    let x1 = rho * sin1;
    let h1 = -(rho - (rho * rho - x1 * x1).sqrt());
    Box::new(move |x| {
        let x = x - start;
        if x <= 0.0 {
            0.0
        } else if x <= x1 {
            -(rho - (rho * rho - x * x).sqrt())
        } else {
            h1 - 0.6 * (x - x1)
        }
    })
}

/// ★ THE WALL (§3.25 item 5): level to `start` metres along `ahead`, then a smooth rise of 10 m over 4 m (`3t² − 2t³`; its
/// steepest part 75°), then level again 10 m higher.
fn wall(start: f64) -> Profile {
    Box::new(move |x| {
        let t = ((x - start) / 4.0).clamp(0.0, 1.0);
        10.0 * (3.0 * t * t - 2.0 * t * t * t)
    })
}

/// ★ THE FIXTURE `Cells` (§3.25 item 5): a profile along `ahead`, held as one height for each rung-0 cell — the profile at
/// the cell's centre — and read through part A's read (the curve between the cells), as the shard reads its ground; with
/// `smooth` off, one height at every point in the cell (a staircase), as the shard read it before the cure.
struct Cells {
    ahead: DVec3,
    n0: u32,
    smooth: bool,
    profile: Profile,
}

impl Cells {
    /// The profile read as the shard reads its ground (part A's read).
    fn read(ahead: DVec3, profile: Profile) -> Cells {
        Cells {
            ahead,
            n0: home_cells(),
            smooth: true,
            profile,
        }
    }

    /// The profile's own radius along a direction.
    fn height(&self, dir: DVec3) -> f64 {
        HOME_LEVEL_M + (self.profile)(dir.dot(self.ahead) * HOME_LEVEL_M)
    }
}

impl Ground for Cells {
    fn grip(&self, _: DVec3) -> f64 {
        BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        if self.smooth {
            bend::between_cells(dir.to_array(), self.n0, &mut |d| {
                Some(self.height(DVec3::from_array(d)))
            })
        } else {
            Some(self.height(cell_centre(dir, self.n0)))
        }
    }
    fn patches(&self, _: DVec3) -> Vec<Patch> {
        vec![Patch { id: 0, word: 1 }]
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// The walker's forward at its start (the frame's `+X`), the direction every fixture's profile runs along.
fn start_ahead() -> DVec3 {
    kinematics::orient_in_frame(DVec3::X, 0.0, 0.0) * DVec3::NEG_Z
}

/// The walker's floor as its step reads it: its box, standing up along the radial, no clearance, the legs its friction.
fn walker_floor(ground: &dyn Ground) -> BodyFloor<'_> {
    BodyFloor {
        ground,
        shape: Boundary::Aabb {
            half: DVec3::new(
                HUMAN_BODY.half_width_m,
                HUMAN_BODY.reach_m,
                HUMAN_BODY.half_width_m,
            ),
        },
        facing: None,
        clearance_m: 0.0,
        friction: false,
        comes: std::cell::Cell::default(),
    }
}

/// The floor's own normal under the walker at `at` (the law's read, part B).
fn normal_at(ground: &dyn Ground, at: DVec3) -> DVec3 {
    vd_core::law::contact_at(&walker_floor(ground), at)
        .expect("the ground is held")
        .up
}

/// Everything but the contact and the push that accelerates a body at `at` moving at `vel`: the home planet's pull (its
/// field and its level) and the turning terms of its told turn.
fn other_at(at: DVec3, vel: DVec3) -> DVec3 {
    home().pull_at(at) + vd_core::law::turning_terms(home_turn(), at, vel)
}

/// A velocity's direction laid onto the plane of the normal `n`, its length kept: the legs' own target on a slope.
fn laid(v: DVec3, n: DVec3) -> DVec3 {
    let flat = v - n * v.dot(n);
    if flat.length() > 0.0 {
        flat * (v.length() / flat.length())
    } else {
        DVec3::ZERO
    }
}

/// The stick's pace as the legs ask it: the stick's level direction in the walker's frame, at `pace`, laid onto the floor's
/// plane.
fn pace_target(dot: &Dot, stick: [f32; 3], pace: f64, n: DVec3) -> DVec3 {
    let local = kinematics::local_axes_from_movement([stick[0], stick[1], 0.0]);
    laid(
        kinematics::orient_in_frame(dot.up, dot.yaw, 0.0) * local * pace,
        n,
    )
}

/// ★ THE LAW'S RATE OF A CHANGE OF SPEED along `dir` on a slope (§3.25 part C, derived from the law, not read off the
/// code): the legs hold the slope's pull first and change the speed at their rating, within the grip — the largest `s` up
/// to the rating with `|hold + s·dir| ≤ μ·N`.
fn legs_rate(at: DVec3, n: DVec3, dir: DVec3) -> f64 {
    let other = other_at(at, DVec3::ZERO);
    let hold = -(other - n * other.dot(n));
    let grip = BYERLEE_FRICTION_LOW_STRESS * (-other.dot(n));
    let b = hold.dot(dir);
    let s = -b + (b * b - (hold.length_squared() - grip * grip)).sqrt();
    s.min(HUMAN_BODY.legs.push_mps2)
}

/// The step at which a change of speed of `by` at `rate` comes within the held speed's tolerance.
fn due_step(by: f64, rate: f64) -> u64 {
    ((by - SPEED_TOL) / (rate * GAME_DT)).ceil() as u64
}

/// ★ STEP 0, A READING (§3.25 item 4, step 0; NOT A GATE): the walker 500 steps down and up 10 % and 30 % ramps of one
/// height a cell, at the walk and the run. Run first on S1.6's code (its result in §3.25's run: the falls down the ramp,
/// the one-step lifts up it); it stays as a reading of the cured law on a staircase ground, which the game's ground no
/// longer is. It prints the steps that start on the floor, each stretch in the air (its count and the longest), and each
/// lift in one step (its count and the highest). It asserts only that the walker ends on or over its floor.
#[test]
fn step_0_reading_the_walker_on_a_ground_of_one_height_a_cell() {
    let ahead = start_ahead();
    for grade in [0.1_f64, 0.3, -0.1, -0.3] {
        for (boost, pace) in [(false, 1.4_f64), (true, 6.0)] {
            let cells = Cells {
                smooth: false,
                ..Cells::read(ahead, ramp(grade))
            };
            let start = DVec3::X * floor_at(&cells, DVec3::X * HOME_LEVEL_M);
            let mut dot = walker_at(start, Walker { boost, ..login() });
            let (mut on, mut run, mut stretches, mut longest) = (0_u64, 0_u64, 0_u64, 0_u64);
            let (mut lifts, mut highest) = (0_u64, 0.0_f64);
            for k in 1..=500_u64 {
                let at = at_of(&dot);
                if at.length() <= floor_at(&cells, at) + CONTACT_SLOP_M {
                    on += 1;
                    stretches += u64::from(run > 0);
                    run = 0;
                } else {
                    run += 1;
                    longest = longest.max(run);
                }
                let before = at.length();
                step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&cells));
                let rise = at_of(&dot).length() - before;
                if rise > 0.01 {
                    lifts += 1;
                    highest = highest.max(rise);
                }
            }
            let at = at_of(&dot);
            let walked = at.angle_between(start) * HOME_LEVEL_M;
            eprintln!(
                "STEP 0 READING: grade {grade:+.1}, {pace} m/s, {walked:.1} m walked: {on}/500 steps start on the \
                 floor; {stretches} stretches in the air, the longest {longest} steps; {lifts} lifts over 1 cm in one \
                 step, the highest {highest:.3} m; the speed along the ground at the end {:.4} m/s",
                along(&dot).length()
            );
            assert!(
                at.length() >= floor_at(&cells, at) - 1.0e-3,
                "the walker ends on or over its floor"
            );
        }
    }
}

/// What one walk on a slope gives: the step the pace is reached and the worst speed after it, the step it stops and the
/// worst speed after it, the worst gap to the floor after a step, and the radius at the start and at the release.
struct Walked {
    reached: u64,
    held_within: f64,
    stopped: u64,
    still_within: f64,
    gap: f64,
    radius: (f64, f64),
}

/// ★ ONE WALK OF G-SLOPE 1 AND 2: 500 steps with `stick` at `pace`, then 500 steps after the release. Every step starts on
/// the floor, and after every step the radius is within 1 µm of the floor (G-SLOPE 1). The pace, once reached, holds within
/// 1 mm/s to the release; the stop, once reached, holds under 1 mm/s to the end (G-SLOPE 2).
fn walk_on(ground: &dyn Ground, stick: [f32; 3], boost: bool, pace: f64, label: &str) -> Walked {
    let start = DVec3::X * floor_at(ground, DVec3::X * HOME_LEVEL_M);
    let mut dot = walker_at(start, Walker { boost, ..login() });
    let (mut reached, mut held_within) = (None, 0.0_f64);
    let (mut stopped, mut still_within) = (None, 0.0_f64);
    let (mut gap, mut released_at) = (0.0_f64, 0.0_f64);
    for k in 1..=1_000_u64 {
        let at = at_of(&dot);
        assert!(
            at.length() <= floor_at(ground, at) + CONTACT_SLOP_M,
            "{label}: step {k} starts on the floor ({} m over it)",
            at.length() - floor_at(ground, at)
        );
        let now = if k <= 500 { stick } else { [0.0; 3] };
        step(&mut dot, k, now, &home(), Some(ground));
        let at = at_of(&dot);
        let off_floor = (at.length() - floor_at(ground, at)).abs();
        gap = gap.max(off_floor);
        assert!(
            off_floor <= 1.0e-6,
            "{label}: step {k} ends {off_floor} m off its floor"
        );
        let vel = dot.pose.vel;
        if k <= 500 {
            let off = (vel - pace_target(&dot, stick, pace, normal_at(ground, at))).length();
            match reached {
                None if off <= SPEED_TOL => reached = Some(k),
                None => {}
                Some(_) => {
                    held_within = held_within.max(off);
                    assert!(
                        off <= SPEED_TOL,
                        "{label}: step {k}: the pace held within 1 mm/s ({off})"
                    );
                }
            }
            if k == 500 {
                released_at = at.length();
            }
        } else {
            let speed = vel.length();
            match stopped {
                None if speed < SPEED_TOL => stopped = Some(k - 500),
                None => {}
                Some(_) => {
                    still_within = still_within.max(speed);
                    assert!(
                        speed < SPEED_TOL,
                        "{label}: step {k}: the stop held under 1 mm/s ({speed})"
                    );
                }
            }
        }
    }
    Walked {
        reached: reached.unwrap_or_else(|| panic!("{label}: the legs reach the pace")),
        held_within,
        stopped: stopped.unwrap_or_else(|| panic!("{label}: the legs stop the walker")),
        still_within,
        gap,
        radius: (start.length(), released_at),
    }
}

/// The two grounds of G-SLOPE 1 and 3: the smooth `Slope` and the `Cells` read by part A.
fn both_grounds(grade: f64) -> [(&'static str, Box<dyn Ground>); 2] {
    let ahead = start_ahead();
    [
        ("Slope", Box::new(Slope { ahead, grade })),
        ("Cells", Box::new(Cells::read(ahead, ramp(grade)))),
    ]
}

/// The walker's direction for a stick of G-SLOPE 1: down the ramp, up it, along its contour.
const STICKS: [(&str, [f32; 3]); 3] = [
    ("down", [1.0, 0.0, 0.0]),
    ("up", [-1.0, 0.0, 0.0]),
    ("along", [0.0, 1.0, 0.0]),
];

/// ★ G-SLOPE 1 AND 2 (§3.25 item 5, written before the build). On `Slope` and `Cells`, 10 % and 30 %, down, up and along
/// the contour, at the walk and the run: 500 steps with the stick, then 500 after the release.
/// - G-SLOPE 1: every step starts on the floor, and the radius stays within 1 µm of the floor; along the contour the
///   radius changes less than 1 mm over the 500 steps.
/// - G-SLOPE 2: the pace (1.4 / 6 m/s) at step 24 / 100, within one step, held within 1 mm/s; after the release the speed
///   under 1 mm/s at step 24 / 100, within one step, held there. The due steps come from the law at the start place
///   ([`legs_rate`]): on these slopes the grip passes the hold and the rating, so they are the flat's.
#[test]
fn g_slope_1_and_2_the_walker_stays_on_a_slope_at_its_pace_and_stops_on_it() {
    for grade in [0.1_f64, 0.3] {
        for (ground_name, ground) in both_grounds(grade) {
            let start = DVec3::X * floor_at(&*ground, DVec3::X * HOME_LEVEL_M);
            let n = normal_at(&*ground, start);
            for (way, stick) in STICKS {
                for (boost, pace) in [(false, 1.4_f64), (true, 6.0)] {
                    let label = format!("{ground_name} {grade:+.1} {way} at {pace} m/s");
                    let walker = walker_at(start, login());
                    let dir = pace_target(&walker, stick, 1.0, n).normalize();
                    let (due_pace, due_stop) = (
                        due_step(pace, legs_rate(start, n, dir)),
                        due_step(pace, legs_rate(start, n, -dir)),
                    );
                    let walked = walk_on(&*ground, stick, boost, pace, &label);
                    eprintln!(
                        "G-SLOPE 1-2 READING: {label}: the pace at step {} (due {due_pace}), held within {:.3e} m/s; \
                         stopped at step {} (due {due_stop}), held under {:.3e} m/s; the radius within {:.3e} m of the \
                         floor; the radius changed {:+.3e} m with the stick",
                        walked.reached,
                        walked.held_within,
                        walked.stopped,
                        walked.still_within,
                        walked.gap,
                        walked.radius.1 - walked.radius.0
                    );
                    assert!(
                        walked.reached.abs_diff(due_pace) <= 1,
                        "{label}: the pace at step {}, due {due_pace} ±1",
                        walked.reached
                    );
                    assert!(
                        walked.stopped.abs_diff(due_stop) <= 1,
                        "{label}: the stop at step {}, due {due_stop} ±1",
                        walked.stopped
                    );
                    if way == "along" {
                        assert!(
                            (walked.radius.1 - walked.radius.0).abs() < 1.0e-3,
                            "{label}: along the contour the radius changed {} m",
                            walked.radius.1 - walked.radius.0
                        );
                    }
                }
            }
        }
    }
}

/// ★ G-SLOPE 2 ON A 70 % SLOPE (§3.25 item 5; the due steps from the field, as the build's reading of the gates says): up,
/// the pace at step 58 / 247; down, the stop at step 58 / 247; the start down and the stop up at step 24 / 100; each within
/// one step. On 70 % (35°) the hold and the rating pass the grip, so the legs change the speed up the slope at only
/// `μ·N − hold` (1.216 m/s²).
#[test]
fn g_slope_2_on_a_70_percent_slope_the_legs_climb_and_stop_within_the_grip() {
    let ground = Slope {
        ahead: start_ahead(),
        grade: 0.7,
    };
    let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    let n = normal_at(&ground, start);
    for (way, stick) in [("down", [1.0_f32, 0.0, 0.0]), ("up", [-1.0, 0.0, 0.0])] {
        for (boost, pace) in [(false, 1.4_f64), (true, 6.0)] {
            let label = format!("Slope +0.7 {way} at {pace} m/s");
            let dir = pace_target(&walker_at(start, login()), stick, 1.0, n).normalize();
            let (due_pace, due_stop) = (
                due_step(pace, legs_rate(start, n, dir)),
                due_step(pace, legs_rate(start, n, -dir)),
            );
            let walked = walk_on(&ground, stick, boost, pace, &label);
            eprintln!(
                "G-SLOPE 2 READING: {label}: the pace at step {} (due {due_pace}), stopped at step {} (due {due_stop}); \
                 the legs' rate up the slope {:.4} m/s²",
                walked.reached,
                walked.stopped,
                legs_rate(start, n, if way == "up" { dir } else { -dir })
            );
            assert!(
                walked.reached.abs_diff(due_pace) <= 1,
                "{label}: the pace at step {}, due {due_pace} ±1",
                walked.reached
            );
            assert!(
                walked.stopped.abs_diff(due_stop) <= 1,
                "{label}: the stop at step {}, due {due_stop} ±1",
                walked.stopped
            );
        }
    }
}

/// ★ G-SLOPE 3, THE STILL STICK (§3.25 item 5, written before the build). On 30 %, 50 % and 70 % slopes (`Slope` and
/// `Cells`), a walker with a still stick stands: its place moves less than 1 µm over 1 000 steps. On 100 % (45°, past the
/// grip) it slides down at `g·(sin θ − μ·cos θ)` — from the field at its place, 1.049 m/s² — within 0.1 % over 50 steps.
#[test]
fn g_slope_3_a_walker_with_a_still_stick_stands_on_a_slope_to_its_grip_and_slides_past_it() {
    for grade in [0.3_f64, 0.5, 0.7] {
        for (ground_name, ground) in both_grounds(grade) {
            let start = DVec3::X * floor_at(&*ground, DVec3::X * HOME_LEVEL_M);
            let mut dot = walker_at(start, login());
            let origin = at_of(&dot);
            let mut worst = 0.0_f64;
            for k in 1..=1_000_u64 {
                step(&mut dot, k, [0.0; 3], &home(), Some(&*ground));
                let moved = (at_of(&dot) - origin).length();
                worst = worst.max(moved);
                assert!(
                    moved < 1.0e-6,
                    "{ground_name} {grade}: step {k}: the walker moved {moved} m"
                );
            }
            eprintln!(
                "G-SLOPE 3 READING: {ground_name} {grade}: the still walker moved at most {worst:.3e} m"
            );
        }
    }
    for (ground_name, ground) in both_grounds(1.0) {
        let start = DVec3::X * floor_at(&*ground, DVec3::X * HOME_LEVEL_M);
        let n = normal_at(&*ground, start);
        let other = other_at(start, DVec3::ZERO);
        let due =
            (other - n * other.dot(n)).length() - BYERLEE_FRICTION_LOW_STRESS * (-other.dot(n));
        let mut dot = walker_at(start, login());
        for k in 1..=50_u64 {
            step(&mut dot, k, [0.0; 3], &home(), Some(&*ground));
        }
        let rate = dot.pose.vel.length() / (50.0 * GAME_DT);
        eprintln!(
            "G-SLOPE 3 READING: {ground_name} 1.0: the walker slides at {rate:.6} m/s², the law {due:.6} m/s² \
             ({:+.4} %)",
            (rate / due - 1.0) * 100.0
        );
        assert!(
            (rate / due - 1.0).abs() <= 1.0e-3,
            "{ground_name}: the slide {rate} m/s², the law {due} m/s²"
        );
    }
}

/// ★ G-SLOPE 4, THE CREST (§3.25 item 5, written before the build; the build's reading of the gates). A level plain rounds
/// over into a 60 % slope along an arc of radius ρ, read as cells through part A. With ρ = 10 m every step starts on the
/// floor at the walk and at the run; with ρ = 3 m at the walk too. With ρ = 3 m at the run the walker leaves its floor
/// within one step of the first place where F's curvature passes `g·cos θ/v²`, and it lands within two steps of the
/// closed-form flight's step (a projectile from where it left, against F, by bisection).
#[test]
fn g_slope_4_the_walker_holds_a_round_crest_and_leaves_a_sharp_one_where_the_law_says() {
    for (rho, boost, pace, start_m) in [
        (10.0_f64, false, 1.4_f64, 3.0_f64),
        (10.0, true, 6.0, 10.0),
        (3.0, false, 1.4, 3.0),
        (3.0, true, 6.0, 10.0),
    ] {
        let label = format!("crest ρ {rho} m at {pace} m/s");
        let ground = Cells::read(start_ahead(), crest(start_m, rho));
        let f = |p: DVec3| floor_at(&ground, p);
        let start = DVec3::X * f(DVec3::X * HOME_LEVEL_M);
        let mut dot = walker_at(start, Walker { boost, ..login() });
        let sharp = v_squared_passes(rho, pace);
        let (mut first_over, mut left, mut landed) = (None, None, None);
        let mut takeoff = (DVec3::ZERO, DVec3::ZERO);
        // F's curvature at a place, along the level direction `t`, against the law's bound for `speed`: whether it passes.
        let passes = |p: DVec3, t: DVec3, speed: f64| {
            let d = 0.05;
            let (fm, f0, fp) = (f(p - t * d), f(p), f(p + t * d));
            let slope = (fp - fm) / (2.0 * d);
            let curvature = -(fp - 2.0 * f0 + fm) / (d * d) / (1.0 + slope * slope).powf(1.5);
            let cos = 1.0 / (1.0 + slope * slope).sqrt();
            let g = -other_at(p, DVec3::ZERO).dot(p.normalize());
            curvature > g * cos / (speed * speed)
        };
        for k in 1..=500_u64 {
            let at = at_of(&dot);
            let vel = dot.pose.vel;
            let on = at.length() <= f(at) + CONTACT_SLOP_M;
            if !sharp {
                assert!(on, "{label}: step {k} starts on the floor");
            }
            match (on, left, landed) {
                (false, None, _) => {
                    left = Some(k);
                    takeoff = (at, vel);
                }
                (true, Some(_), None) => landed = Some(k),
                _ => {}
            }
            step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ground));
            // The first place on the walker's path where F's curvature passes the law's bound: read at eight places
            // along each step it starts on the floor.
            if on && left.is_none() && first_over.is_none() && vel.length() > 0.0 {
                let end = at_of(&dot);
                let up = at.normalize();
                let t = (vel - up * vel.dot(up)).normalize();
                if (0..8).any(|j| passes(at + (end - at) * (f64::from(j) / 8.0), t, vel.length())) {
                    first_over = Some(k);
                }
            }
        }
        if !sharp {
            eprintln!("G-SLOPE 4 READING: {label}: every step on the floor");
            continue;
        }
        let (first_over, left, landed) = (
            first_over.expect("F's curvature passes the law's bound"),
            left.expect("the walker leaves its floor"),
            landed.expect("the walker lands"),
        );
        // The closed-form flight: a projectile from where it left, against F.
        let (p0, v0) = takeoff;
        let a0 = other_at(p0, v0);
        let flight = |t: f64| p0 + v0 * t + a0 * (0.5 * t * t);
        let under = |t: f64| flight(t).length() <= f(flight(t));
        let mut hi = 1.0e-3;
        while !under(hi) {
            hi += 1.0e-3;
            assert!(hi < 10.0, "{label}: the closed form lands");
        }
        let mut lo = hi - 1.0e-3;
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if under(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let due_land = left + (hi / GAME_DT).ceil() as u64;
        eprintln!(
            "G-SLOPE 4 READING: {label}: F's curvature passes g·cos θ/v² at step {first_over}; left the floor at step \
             {left}; landed at step {landed}, the closed form {due_land} (a flight of {hi:.4} s)"
        );
        assert!(
            left.abs_diff(first_over) <= 1,
            "{label}: left at step {left}, the law's place at step {first_over} ±1"
        );
        assert!(
            landed.abs_diff(due_land) <= 2,
            "{label}: landed at step {landed}, the closed form {due_land} ±2"
        );
    }
}

/// Whether a crest of radius `rho` passed at `pace` throws the walker by the law (`v²/ρ > g` at its top): the only case of
/// G-SLOPE 4 that leaves the floor.
fn v_squared_passes(rho: f64, pace: f64) -> bool {
    let g = -other_at(DVec3::X * HOME_LEVEL_M, DVec3::ZERO).dot(DVec3::X);
    pace * pace / rho > g
}

/// ★ G-SLOPE 5, THE LEDGE AND THE WALL (§3.25 item 5, written before the build; the wall's bound corrected before its run).
/// S1.6's 10 m ledge: the fall takes 72 steps, within one step. At the 10 m wall (cells from a smooth rise of 10 m over
/// 4 m), 500 steps with a full stick into it at the walk and at the run: the walker does not climb it — its radius never
/// rises over the floor before the wall by more than 0.47 m at the walk and 3.0 m at the run (the legs' most work up the
/// face past the grip's 40.4°, plus 5 cm).
#[test]
fn g_slope_5_the_walker_falls_off_a_ledge_and_a_wall_stops_it_near_its_foot() {
    let ledge = Round {
        ahead: start_ahead(),
        edge_m: 5.0,
        drop_m: 10.0,
        held: true,
    };
    let mut dot = walker_at(
        DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M),
        login(),
    );
    let (mut off_at, mut landed_at) = (None, None);
    for k in 1..=1_000_u64 {
        let at = at_of(&dot);
        if at.length() > floor_at(&ledge, at) + CONTACT_SLOP_M && off_at.is_none() {
            off_at = Some(k);
        }
        step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ledge));
        let after = at_of(&dot);
        if off_at.is_some()
            && landed_at.is_none()
            && after.length() <= floor_at(&ledge, after) + CONTACT_SLOP_M
        {
            landed_at = Some(k);
        }
    }
    let (off, land) = (off_at.expect("it walks off"), landed_at.expect("it lands"));
    let fall = land - off + 1;
    eprintln!(
        "G-SLOPE 5 READING: the ledge: off at step {off}, landed at step {land}: a fall of {fall} steps"
    );
    assert!(
        fall.abs_diff(72) <= 1,
        "the fall lasts {fall} steps, due 72 ±1"
    );
    for (boost, pace, start_m, bound) in [(false, 1.4_f64, 3.0, 0.47), (true, 6.0, 10.0, 3.0)] {
        let ground = Cells::read(start_ahead(), wall(start_m));
        let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
        let mut dot = walker_at(start, Walker { boost, ..login() });
        let (mut highest, mut at_step) = (0.0_f64, 0_u64);
        for k in 1..=500_u64 {
            step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ground));
            let rise = at_of(&dot).length() - start.length();
            if rise > highest {
                highest = rise;
                at_step = k;
            }
        }
        eprintln!(
            "G-SLOPE 5 READING: the wall at {pace} m/s: the walker rose at most {highest:.4} m over the floor before \
             the wall (step {at_step}); the bound {bound} m"
        );
        assert!(
            highest <= bound,
            "the wall at {pace} m/s: the walker rose {highest} m, the bound {bound} m"
        );
    }
}

/// ★ G-SLOPE 7, THE LIFT-OFF, THE WALKER (§3.25 item 5, written before the build; the build's reading of the gates): a
/// walker on a 30 % slope of cells whose suit fires at a small up stick (0.01) leaves the floor at its first step and never
/// touches it again in 500 steps — the suit holds the pull and lifts it, so nothing presses it and the follow rule never
/// applies. (The hull's half is in the rest tests.) ★ Since §3.27 the suit pushes only with its switch on: the fixture
/// sets it on (with the switch off an up stick jumps).
#[test]
fn g_slope_7_a_walker_whose_suit_lifts_it_leaves_its_floor_and_is_never_put_back() {
    let ground = Cells::read(start_ahead(), ramp(0.3));
    let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    let mut dot = walker_at(start, switched_on());
    let mut first = None;
    for k in 1..=500_u64 {
        step(&mut dot, k, [0.0, 0.0, 0.01], &home(), Some(&ground));
        assert!(dot.walker().fires, "step {k}: the suit fires");
        let at = at_of(&dot);
        let over = at.length() - floor_at(&ground, at);
        first.get_or_insert(over);
        assert!(
            over > CONTACT_SLOP_M,
            "step {k}: the walker is {over} m over its floor"
        );
    }
    eprintln!(
        "G-SLOPE 7 READING: the suit lifted the walker {:.4} m over its floor in its first step",
        first.expect("a step")
    );
}

/// ★ G-SWITCH 7, THE HANDOVER (the step 1 plan's §3.27, written before the run): with the switch on, any loss of contact
/// gives the stick to the suit. 500 steps with a full stick on the walks of G-SLOPE 1–2 (`Slope` and `Cells`, 10 % and
/// 30 %, down, up and along, at the walk and at the run) and on the round crests of G-SLOPE 4 (ρ 10 m at both paces,
/// ρ 3 m at the walk): every step starts on the floor and the suit never pushes, at 0.02 s and at 0.05 s. On the sharp
/// crest (ρ 3 m at the run) a reading: the step at which the suit catches the walker and where it then stands.
#[test]
fn g_switch_7_the_switched_on_suit_never_takes_a_walk_from_the_legs_on_a_slope_or_a_round_crest() {
    let walk = |ground: &dyn Ground, stick: [f32; 3], boost: bool, dt: f64, label: &str| {
        let start = DVec3::X * floor_at(ground, DVec3::X * HOME_LEVEL_M);
        let mut dot = walker_at(
            start,
            Walker {
                boost,
                ..switched_on()
            },
        );
        for k in 1..=500_u64 {
            let at = at_of(&dot);
            assert!(
                at.length() <= floor_at(ground, at) + CONTACT_SLOP_M,
                "{label}: step {k} starts on the floor ({} m over it)",
                at.length() - floor_at(ground, at)
            );
            step_at(&mut dot, k, stick, &home(), Some(ground), false, dt);
            assert!(!dot.walker().fires, "{label}: step {k}: the suit pushes");
        }
    };
    let mut runs = 0_u32;
    for dt in [GAME_DT, 0.05] {
        for grade in [0.1_f64, 0.3] {
            for (ground_name, ground) in both_grounds(grade) {
                for (stick_name, stick) in STICKS {
                    for boost in [false, true] {
                        let label =
                            format!("{dt} s, {ground_name} {grade}, {stick_name}, boost {boost}");
                        walk(&*ground, stick, boost, dt, &label);
                        runs += 1;
                    }
                }
            }
        }
        for (rho, boost, start_m) in [
            (10.0_f64, false, 3.0_f64),
            (10.0, true, 10.0),
            (3.0, false, 3.0),
        ] {
            let ground = Cells::read(start_ahead(), crest(start_m, rho));
            let label = format!("{dt} s, the crest ρ {rho} m, boost {boost}");
            walk(&ground, [1.0, 0.0, 0.0], boost, dt, &label);
            runs += 1;
        }
        // The reading: the sharp crest at the run throws the walker by the law, and the suit catches it.
        let ground = Cells::read(start_ahead(), crest(10.0, 3.0));
        let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
        let mut dot = walker_at(
            start,
            Walker {
                boost: true,
                ..switched_on()
            },
        );
        let mut caught = None;
        for k in 1..=500_u64 {
            step_at(
                &mut dot,
                k,
                [1.0, 0.0, 0.0],
                &home(),
                Some(&ground),
                false,
                dt,
            );
            if caught.is_none() && dot.walker().fires {
                let at = at_of(&dot);
                caught = Some((
                    k,
                    at.length() - start.length(),
                    at.length() - floor_at(&ground, at),
                ));
            }
        }
        let at = at_of(&dot);
        eprintln!(
            "G-SWITCH 7 READING: {dt} s, the sharp crest at the run: the suit caught the walker at step, radius over the \
             plain, height over the floor: {caught:?}; at step 500 the radius {:+.3} m from the plain's and {:.3} m over \
             the floor",
            at.length() - start.length(),
            at.length() - floor_at(&ground, at)
        );
    }
    eprintln!(
        "G-SWITCH 7 READING: {runs} walks, the suit never pushed and every step started on the floor"
    );
}

/// ★ THE EYE ON A SLOPE, A READING (§3.25 item 5; NOT A GATE): the walker's eye over the ground under its centre on 10 %,
/// 30 % and 70 % slopes. The box's footprint stands the walker on the highest ground under it, so the eye stands
/// `0.3 m × grade` higher than its reach on a slope (derived: 9 cm at 30 %).
#[test]
fn reading_the_walkers_eye_over_the_ground_under_its_centre_on_a_slope() {
    for grade in [0.1_f64, 0.3, 0.7] {
        let ground = Cells::read(start_ahead(), ramp(grade));
        let at = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
        let under = ground.radius_m(DVec3::X).expect("held");
        let eye = at.length() - under;
        eprintln!(
            "EYE READING: grade {grade}: the eye {eye:.4} m over the ground under its centre, {:+.4} m over its reach \
             (derived {:+.4} m)",
            eye - HUMAN_BODY.reach_m,
            HUMAN_BODY.half_width_m * grade
        );
        assert!(eye >= HUMAN_BODY.reach_m);
    }
}

/// ★ G-IDENTICAL ON A SLOPE OF CELLS (§3.25 item 5, written before the build): S1.6's walker on a 30 % ramp of cells read
/// by part A, flown by a script of 1 000 ticks (down the ramp, up it, along its contour, still) on a star system's shard
/// and on a planet's shard: the walker's pose is equal byte for byte at every tick.
#[test]
fn g_identical_a_walker_on_a_slope_of_cells_moves_by_the_same_bits_on_both_shard_kinds() {
    let ground = || -> Box<dyn Ground> { Box::new(Cells::read(start_ahead(), ramp(0.3))) };
    let start = DVec3::X * floor_at(&*ground(), DVec3::X * HOME_LEVEL_M);
    let script = |i: u64| -> ([f32; 3], u32) {
        match i {
            0..250 => ([1.0, 0.0, 0.0], 0),
            250..500 => ([-1.0, 0.0, 0.0], 0),
            500..750 => ([0.0, 1.0, 0.0], 0),
            _ => ([0.0; 3], 0),
        }
    };
    let system = fly_walker(system_kind(), &ground, start, &script, 1_000);
    let planet = fly_walker(planet_kind(), &ground, start, &script, 1_000);
    let radius = |p: &StampedPose| p.pos.delta_m(LatticePos::ORIGIN, p.frame.tier()).length();
    assert!(
        radius(&system[249].0) < start.length() - 1.0,
        "it walked down the ramp"
    );
    assert!(system[999].0.vel.length() < SPEED_TOL, "it stands still");
    same_bits(&system, &planet);
}

/// ★ THE COST OF A WALKER'S STEP ON CELLS, A READING (§3.25 item 5; NOT A GATE; a release build on this Mac): as
/// `reading_the_cost_of_a_walker_step`, on a 30 % ramp of cells read by part A (sixteen cell reads a ground read, each a
/// call of the fixture's profile) and read as a staircase (one cell read).
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_a_walker_step_on_cells -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn reading_the_cost_of_a_walker_step_on_cells() {
    let ambient = home();
    for smooth in [true, false] {
        let cells = Cells {
            smooth,
            ..Cells::read(start_ahead(), ramp(0.3))
        };
        let mut runs = Vec::new();
        for _ in 0..5 {
            let start = DVec3::X * floor_at(&cells, DVec3::X * HOME_LEVEL_M);
            let mut dot = walker_at(start, login());
            let t0 = std::time::Instant::now();
            for k in 1..=2_000_u64 {
                step(&mut dot, k, [1.0, 0.0, 0.0], &ambient, Some(&cells));
            }
            runs.push(t0.elapsed().as_secs_f64() * 1.0e6 / 2_000.0);
        }
        runs.sort_by(f64::total_cmp);
        println!(
            "WALKER COST READING: a 30 % ramp of cells, {}: a step {:.3} µs (the median of five runs: {runs:.3?})",
            if smooth {
                "part A's read"
            } else {
                "a staircase"
            },
            runs[2]
        );
    }
}
