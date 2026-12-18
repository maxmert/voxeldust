//! ★ THE PHYSICS TRACK, STEP 1, SLICE S1.1 — THE GATES WITH KNOWN ANSWERS (`docs/investigation/2026-12-12/
//! physics_step1_plan.md` §3; each tolerance was written there before the gate ran, ruling PH-Q14).
//!
//! The fixtures are the home planet's pinned words (`crates/bins/tests/home_body_pin.rs`): the gravity word, the
//! stated radius, the datum and the day. Slice S1.2 builds the same field from the realm's told charter.
//!
//! - In the suite (fast): G-FALL, G-CORIOLIS and G-DRAG, at the tick and at half the tick, with their controls.
//! - Release readings (ignored in the suite; `just physics-step1-readings`): G-STEP, G-ORBIT and G-ROUND part 2.
//!   G-ROUND part 1 (the tie rule) is a unit test in `law.rs`.
//!
//! **Example.** A hull 100 m over the home planet's sea at the equator, at rest in the planet's frame, falls to the
//! sea in 4.496715 s and lands 7.2557 mm east of the point under its start. The gate reads both off the game's own
//! split step and record.

use glam::{DQuat, DVec3};
use vd_core::law::{
    LoneFacts, MotionRecord, RECORD_PLACE_UNITS_PER_M, RECORD_VELOCITY_UNITS_PER_MPS, centrifugal,
    drag_over, level_potential, level_pull, point_mass_pull, split_step,
};
use vd_core::pose::{LatticePos, Tier};

/// The home planet's gravity word at the stated radius, m/s² (the pin).
const G_STATED: f64 = 9.818;
/// The home planet's stated radius, m (the pin).
const R_STATED: f64 = 6_370_747.3;
/// The home planet's datum rounded to the metre, m, and its sea's height over the datum, m (the design's §4). The pinned
/// datum (the ladder's radius, `vd_core::grid::shell`) is 6 341 670.037 m; S1.1's fixture reads its own field and
/// its own known answers from this one number, so the 37 mm move neither. S1.2's gates use the pin.
const DATUM: f64 = 6_341_670.0;
const SEA_OVER_DATUM: f64 = 3_660.0;
/// The home planet's day, s (the pin).
const DAY: f64 = 259_597.0;
/// The game's tick, s.
const TICK: f64 = 0.02;
/// G-FALL's height over the sea, m.
const FALL_H: f64 = 100.0;

fn sea() -> f64 {
    DATUM + SEA_OVER_DATUM
}

fn gm() -> f64 {
    G_STATED * R_STATED * R_STATED
}

fn omega() -> f64 {
    std::f64::consts::TAU / DAY
}

fn turn() -> DVec3 {
    DVec3::new(0.0, 0.0, omega())
}

/// What the realm gives the step: the field without the frame's centrifugal term (the step adds that).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    /// The design's field (PH-Q2): the point mass and the level part.
    Level,
    /// A control: the point mass alone (the plane and the perigee do not turn).
    PointMass,
    /// A control: today's fold (the centrifugal's sideways part removed; `law::turning_terms`).
    Fold,
}

fn accel(field: Field, r: DVec3) -> DVec3 {
    let pull = point_mass_pull(gm(), r);
    match field {
        Field::Level => pull + level_pull(turn(), sea(), r),
        Field::PointMass => pull,
        Field::Fold => {
            let c = centrifugal(turn(), r);
            let up = r.normalize();
            pull - c + up * c.dot(up)
        }
    }
}

/// The energy in the turning frame (the Jacobi integral). The fold has no potential: its "energy" uses the point
/// mass and the whole centrifugal term, and it drifts (that is the control).
fn jacobi(field: Field, r: DVec3, v: DVec3) -> f64 {
    let level = if field == Field::Level {
        level_potential(turn(), sea(), r)
    } else {
        0.0
    };
    0.5 * v.length_squared() - gm() / r.length() + level - 0.5 * turn().cross(r).length_squared()
}

/// How a tick's end is written.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Grid {
    /// No rounding (G-STEP; the reference of G-ROUND).
    Off,
    /// The game's record (PH-Q4): the cell and the micrometre offset, the nanometre per second, ties to even.
    Record,
    /// A control: the same grids, ties away from zero (the spike's rule).
    AwayFromZero,
}

fn on_grid(grid: Grid, p: DVec3, v: DVec3, tick: u64) -> (DVec3, DVec3) {
    match grid {
        Grid::Off => (p, v),
        Grid::Record => {
            let fine = Tier::Fine;
            let rec = MotionRecord::write(
                LatticePos::from_metres(p, fine),
                v,
                DQuat::IDENTITY,
                DVec3::ZERO,
                fine,
                tick,
            );
            (
                rec.place().delta_m(LatticePos::ORIGIN, fine),
                rec.velocity(),
            )
        }
        Grid::AwayFromZero => {
            let edge = Tier::Fine.cell_edge_m();
            let cell = (p / edge).floor();
            let off =
                ((p - cell * edge) * RECORD_PLACE_UNITS_PER_M).round() / RECORD_PLACE_UNITS_PER_M;
            let vel = (v * RECORD_VELOCITY_UNITS_PER_MPS).round() / RECORD_VELOCITY_UNITS_PER_MPS;
            (cell * edge + off, vel)
        }
    }
}

/// One body alone, `ticks` steps of `dt` from `(p, v)`; `each` sees every tick's end.
fn run(
    field: Field,
    grid: Grid,
    dt: f64,
    start: (DVec3, DVec3),
    ticks: u64,
    mut each: impl FnMut(u64, DVec3, DVec3) -> bool,
) -> (DVec3, DVec3) {
    let accel_at = move |r: DVec3, _: f64| accel(field, r);
    let facts = LoneFacts {
        accel_at: &accel_at,
        turn: turn(),
        drag_k: 0.0,
        wind: DVec3::ZERO,
    };
    let (mut p, mut v) = start;
    for tick in 1..=ticks {
        let (np, nv) = split_step(&facts, DVec3::ZERO, p, v, (tick - 1) as f64 * dt, dt);
        (p, v) = on_grid(grid, np, nv, tick);
        if !each(tick, p, v) {
            break;
        }
    }
    (p, v)
}

// ───────────────────────────── G-FALL and G-CORIOLIS ─────────────────────────────

/// The known answers of a fall of `FALL_H` onto the sea's sphere from rest at latitude `lat`: the time under a pull
/// that grows as the body falls, and the eastward place at the landing.
fn known_fall(lat: f64) -> (f64, f64) {
    let at = DVec3::new(lat.cos(), 0.0, lat.sin()) * sea();
    let g0 = (accel(Field::Level, at) + centrifugal(turn(), at)).length();
    let gamma = 2.0 * gm() / (sea() * sea() * sea());
    let secs = (1.0 / (1.0 - gamma * FALL_H / g0)).acosh() / gamma.sqrt();
    let east = (2.0 / 3.0) * omega() * lat.cos() * (2.0 * FALL_H * FALL_H * FALL_H / g0).sqrt();
    (secs, east)
}

/// The fall on the game's step: the landing time and the eastward place, read on the cubic through the last tick's
/// two ends (Hermite).
fn fall(field: Field, grid: Grid, lat: f64, dt: f64) -> (f64, f64) {
    let start = (
        DVec3::new(lat.cos(), 0.0, lat.sin()) * (sea() + FALL_H),
        DVec3::ZERO,
    );
    let mut prev = start;
    let mut landing = (f64::NAN, f64::NAN);
    run(field, grid, dt, start, 10_000, |tick, p, v| {
        if p.length() > sea() {
            prev = (p, v);
            return true;
        }
        let (p0, v0) = prev;
        let (r0, r1) = (p0.length(), p.length());
        let (u0, u1) = (v0.dot(p0) / r0, v.dot(p) / r1);
        let hermite = |f: f64, a0: f64, b0: f64, a1: f64, b1: f64| {
            let (f2, f3) = (f * f, f * f * f);
            (2.0 * f3 - 3.0 * f2 + 1.0) * a0
                + (f3 - 2.0 * f2 + f) * dt * b0
                + (-2.0 * f3 + 3.0 * f2) * a1
                + (f3 - f2) * dt * b1
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..200 {
            let f = 0.5 * (lo + hi);
            if hermite(f, r0, u0, r1, u1) > sea() {
                lo = f;
            } else {
                hi = f;
            }
        }
        let f = 0.5 * (lo + hi);
        landing = (
            (tick - 1) as f64 * dt + f * dt,
            hermite(f, p0.y, v0.y, p.y, v.y),
        );
        false
    });
    landing
}

#[test]
fn g_fall_and_g_coriolis_on_the_game_step_and_record_at_the_tick_and_at_half_the_tick() {
    for lat_deg in [0.0_f64, 45.0] {
        let lat = lat_deg.to_radians();
        let (secs, east) = known_fall(lat);
        for dt in [TICK, 0.5 * TICK] {
            for grid in [Grid::Off, Grid::Record] {
                let (t, e) = fall(Field::Level, grid, lat, dt);
                // G-FALL: 1 µs.
                assert!(
                    (t - secs).abs() <= 1.0e-6,
                    "G-FALL {lat_deg}° dt {dt} {grid:?}: {t} s against {secs} s"
                );
                // G-CORIOLIS: 1 % of the known answer.
                assert!(
                    (e - east).abs() <= 0.01 * east,
                    "G-CORIOLIS {lat_deg}° dt {dt} {grid:?}: {e} m against {east} m"
                );
            }
        }
    }
}

#[test]
fn g_fall_refuses_the_field_without_its_level_part() {
    // At the equator the field without its level part is today's fold: the fall takes 423 µs less.
    let (secs, _) = known_fall(0.0);
    let (t, _) = fall(Field::PointMass, Grid::Record, 0.0, TICK);
    assert!(
        (t - secs).abs() > 1.0e-6,
        "the control must fail: {t} s against {secs} s"
    );
    let (t_fold, _) = fall(Field::Fold, Grid::Record, 0.0, TICK);
    assert!(
        (t_fold - secs).abs() > 1.0e-6,
        "the control must fail: {t_fold} s against {secs} s"
    );
}

// ───────────────────────────── G-DRAG ─────────────────────────────

#[test]
fn g_drag_a_hull_meets_the_sea_at_300_m_s_and_moves_at_120_m_s_after_one_tick_the_same_way() {
    let nothing = |_: DVec3, _: f64| DVec3::ZERO;
    let facts = LoneFacts {
        accel_at: &nothing,
        turn: DVec3::ZERO,
        drag_k: 0.25,
        wind: DVec3::ZERO,
    };
    let into = DVec3::new(0.0, 0.0, -300.0);
    let (_, one) = split_step(&facts, DVec3::ZERO, DVec3::ZERO, into, 0.0, TICK);
    assert!(
        (one - DVec3::new(0.0, 0.0, -120.0)).length() <= 1.0e-12 * 120.0,
        "{one}"
    );
    // Two half ticks: the same exact solution.
    let (p, half) = split_step(&facts, DVec3::ZERO, DVec3::ZERO, into, 0.0, 0.5 * TICK);
    let (_, two) = split_step(&facts, DVec3::ZERO, p, half, 0.5 * TICK, 0.5 * TICK);
    assert!(
        (two - one).length() <= 1.0e-12 * 120.0,
        "{two} against {one}"
    );
    // Two halves of the exact drag equal one whole.
    assert!(
        (drag_over(drag_over(into, 0.25, 0.01), 0.25, 0.01) - drag_over(into, 0.25, TICK)).length()
            <= 1.0e-12 * 120.0
    );
    // The control: today's explicit step turns the hull round at half its speed.
    let explicit = into - into * (0.25 * into.length() * TICK);
    assert!(
        (explicit - DVec3::new(0.0, 0.0, 150.0)).length() < 1.0e-9,
        "{explicit}"
    );
}

// ───────────────────────────── the orbits (release readings) ─────────────────────────────

/// The orbit's start: perigee `perigee_alt` over the sea, eccentricity `ecc`, inclination `inc`; inertial at t = 0
/// with the frames aligned, then written in the turning frame.
fn orbit_start(perigee_alt: f64, ecc: f64, inc: f64) -> (DVec3, DVec3) {
    let rp = sea() + perigee_alt;
    let vp = (gm() * (1.0 + ecc) / rp).sqrt();
    let p = DVec3::new(rp, 0.0, 0.0);
    let v_inertial = DVec3::new(0.0, vp * inc.cos(), vp * inc.sin());
    (p, v_inertial - turn().cross(p))
}

/// The inertial node and argument of perigee of the osculating orbit at `t`.
fn elements(p: DVec3, v: DVec3, t: f64) -> (f64, f64) {
    let to_inertial = DQuat::from_rotation_z(omega() * t);
    let r = to_inertial * p;
    let vel = to_inertial * (v + turn().cross(p));
    let h = r.cross(vel);
    let n = DVec3::new(-h.y, h.x, 0.0);
    let e = ((vel.length_squared() - gm() / r.length()) * r - r.dot(vel) * vel) / gm();
    let node = n.y.atan2(n.x);
    let cw = (n.dot(e) / (n.length() * e.length())).clamp(-1.0, 1.0);
    let peri = if e.z < 0.0 {
        std::f64::consts::TAU - cw.acos()
    } else {
        cw.acos()
    };
    (node, peri)
}

/// A least-squares slope of an angle against time, the angle unwrapped as it is added.
#[derive(Default)]
struct Fit {
    n: f64,
    st: f64,
    st2: f64,
    sy: f64,
    sty: f64,
    last: Option<f64>,
    off: f64,
}

impl Fit {
    fn add(&mut self, t: f64, y: f64) {
        if let Some(last) = self.last {
            let d = y + self.off - last;
            if d > std::f64::consts::PI {
                self.off -= std::f64::consts::TAU;
            }
            if d < -std::f64::consts::PI {
                self.off += std::f64::consts::TAU;
            }
        }
        let y = y + self.off;
        self.last = Some(y);
        self.n += 1.0;
        self.st += t;
        self.st2 += t * t;
        self.sy += y;
        self.sty += t * y;
    }

    fn slope(&self) -> f64 {
        (self.n * self.sty - self.st * self.sy) / (self.n * self.st2 - self.st * self.st)
    }
}

/// One day of G-ORBIT's orbit: the largest relative change of the energy, and the node's and the perigee's turns
/// over 86 400 s in degrees (the slopes of one sample a second).
fn one_day(field: Field, grid: Grid, dt: f64) -> (f64, f64, f64) {
    let start = orbit_start(400.0e3, 0.1, 45.0_f64.to_radians());
    let c0 = jacobi(field, start.0, start.1);
    let every = (1.0 / dt).round() as u64;
    let ticks = (86_400.0 / dt).round() as u64;
    let (mut worst, mut node, mut peri) = (0.0_f64, Fit::default(), Fit::default());
    run(field, grid, dt, start, ticks, |tick, p, v| {
        if tick % every == 0 {
            let t = tick as f64 * dt;
            worst = worst.max(((jacobi(field, p, v) - c0) / c0).abs());
            let (nd, pd) = elements(p, v, t);
            node.add(t, nd);
            peri.add(t, pd);
        }
        true
    });
    let per_day = 86_400.0_f64.to_degrees();
    (worst, node.slope() * per_day, peri.slope() * per_day)
}

/// The closed forms of the node's and the perigee's turns over 86 400 s for G-ORBIT's orbit, degrees.
fn known_turns() -> (f64, f64) {
    let j2 = -omega() * omega() * sea() * sea() * sea() / (3.0 * gm());
    let a = (sea() + 400.0e3) / 0.9;
    let p = a * (1.0 - 0.01);
    let n = (gm() / (a * a * a)).sqrt();
    let ci = 45.0_f64.to_radians().cos();
    let k = n * j2 * (sea() / p) * (sea() / p) * 86_400.0_f64.to_degrees();
    (-1.5 * k * ci, 0.75 * k * (5.0 * ci * ci - 1.0))
}

#[test]
#[ignore = "release reading: just physics-step1-readings"]
fn g_orbit_the_energy_holds_and_the_plane_and_the_perigee_turn_by_the_closed_forms() {
    let (node_known, peri_known) = known_turns();
    for dt in [TICK, 0.5 * TICK] {
        let (worst, node, peri) = one_day(Field::Level, Grid::Record, dt);
        println!(
            "G-ORBIT dt {dt}: energy {worst:.3e}; node {node:+.5}° ({node_known:+.5}°), perigee {peri:+.5}° ({peri_known:+.5}°)"
        );
        assert!(worst <= 2.0e-9, "the energy: {worst:e}");
        assert!(
            (node / node_known - 1.0).abs() <= 0.01,
            "the node: {node}° against {node_known}°"
        );
        assert!(
            (peri / peri_known - 1.0).abs() <= 0.01,
            "the perigee: {peri}° against {peri_known}°"
        );
    }
    // The controls: the point mass turns neither; today's fold does not keep the energy.
    let (_, node, peri) = one_day(Field::PointMass, Grid::Record, TICK);
    println!("G-ORBIT control, the point mass: node {node:+.5}°, perigee {peri:+.5}°");
    assert!(
        (node / node_known - 1.0).abs() > 0.01,
        "the control must fail: {node}°"
    );
    assert!(
        (peri / peri_known - 1.0).abs() > 0.01,
        "the control must fail: {peri}°"
    );
    let (worst, _, _) = one_day(Field::Fold, Grid::Record, TICK);
    println!("G-ORBIT control, the fold: energy {worst:.3e}");
    assert!(worst > 2.0e-9, "the control must fail: {worst:e}");
}

#[test]
#[ignore = "release reading: just physics-step1-readings"]
fn g_step_the_place_after_one_period_falls_by_four_at_half_the_tick() {
    let start = orbit_start(400.0e3, 0.1, 45.0_f64.to_radians());
    let a = (sea() + 400.0e3) / 0.9;
    let period = (std::f64::consts::TAU * (a * a * a / gm()).sqrt() / TICK).round() * TICK;
    let place = |dt: f64| {
        run(
            Field::Level,
            Grid::Off,
            dt,
            start,
            (period / dt).round() as u64,
            |_, _, _| true,
        )
        .0
    };
    let reference = place(TICK / 64.0);
    let e1 = (place(TICK) - reference).length();
    let e2 = (place(0.5 * TICK) - reference).length();
    println!(
        "G-STEP: {:.3} mm at the tick, {:.3} mm at half the tick; ratio {:.3}",
        e1 * 1e3,
        e2 * 1e3,
        e1 / e2
    );
    assert!((3.5..=4.5).contains(&(e1 / e2)), "the ratio {}", e1 / e2);
}

/// G-ROUND part 2 from one of the numerics review's twelve starts: the place against the unrounded path after 256
/// turns of a 400 km circle, and the energy's signed relative change (positive: the start gained energy).
fn round_reading(grid: Grid, start_no: u32) -> (f64, f64) {
    let rp = sea() + 400.0e3;
    let vp = (gm() / rp).sqrt();
    let period = std::f64::consts::TAU * (rp * rp * rp / gm()).sqrt();
    let ph = f64::from(start_no);
    let a0 = std::f64::consts::TAU * ph / 12.0 + 0.1234 * ph;
    let inc = 0.3 * ph;
    let p = DVec3::new(
        rp * a0.cos(),
        rp * a0.sin() * inc.cos(),
        rp * a0.sin() * inc.sin(),
    );
    let v = DVec3::new(
        -vp * a0.sin(),
        vp * a0.cos() * inc.cos(),
        vp * a0.cos() * inc.sin(),
    ) - turn().cross(p);
    let ticks = (256.0 * period / TICK).round() as u64;
    let c0 = jacobi(Field::Level, p, v);
    let (rounded, rv) = run(Field::Level, grid, TICK, (p, v), ticks, |_, _, _| true);
    let (plain, _) = run(Field::Level, Grid::Off, TICK, (p, v), ticks, |_, _, _| true);
    (
        (rounded - plain).length(),
        (jacobi(Field::Level, rounded, rv) - c0) / c0.abs(),
    )
}

fn round_readings(grid: Grid) -> Vec<(f64, f64)> {
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..12)
            .map(|k| scope.spawn(move || round_reading(grid, k)))
            .collect();
        runs.into_iter()
            .map(|run| run.join().expect("a start's run"))
            .collect()
    })
}

/// The three readings of G-ROUND part 2 over the twelve starts: the median place, the worst energy change, and how many
/// starts gained energy.
fn round_summary(readings: &[(f64, f64)]) -> (f64, f64, usize) {
    let mut places: Vec<f64> = readings.iter().map(|r| r.0).collect();
    places.sort_by(f64::total_cmp);
    let median = 0.5 * (places[5] + places[6]);
    let energy = readings.iter().map(|r| r.1.abs()).fold(0.0, f64::max);
    let gained = readings.iter().filter(|r| r.1 > 0.0).count();
    (median, energy, gained)
}

#[test]
#[ignore = "release reading: just physics-step1-readings"]
fn g_round_the_record_keeps_the_median_within_20_m_the_energy_within_6_5e_9_and_no_sign_over_256_turns()
 {
    let even = round_readings(Grid::Record);
    for (k, (place, energy)) in even.iter().enumerate() {
        println!("G-ROUND start {k}: {place:.2} m, energy {energy:+.2e}");
    }
    let (median, energy, gained) = round_summary(&even);
    println!(
        "G-ROUND: median {median:.2} m, energy's worst {energy:.2e}, {gained} of 12 gained energy"
    );
    assert!(median <= 20.0, "the median: {median} m");
    assert!(energy <= 6.5e-9, "the energy: {energy:e}");
    assert!(
        (1..=11).contains(&gained),
        "the sign: {gained} of 12 gained energy"
    );
    // The control: ties away from zero fail all three.
    let (median, energy, gained) = round_summary(&round_readings(Grid::AwayFromZero));
    println!(
        "G-ROUND control, ties away from zero: median {median:.2} m, energy's worst {energy:.2e}, {gained} of 12 gained"
    );
    assert!(median > 20.0, "the control must fail: {median} m");
    assert!(energy > 6.5e-9, "the control must fail: {energy:e}");
    assert!(
        !(1..=11).contains(&gained),
        "the control must fail: {gained} of 12"
    );
}
