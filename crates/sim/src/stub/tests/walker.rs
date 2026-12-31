//! ★ S1.6's GATES: THE WALKER'S BODY UNDER THE LAW (the physics track's step 1; the step 1 plan's §3.24, every fixture and
//! every tolerance written before the run). G-LEGS, G-SUIT and the five cases of decision 1 run the pure step
//! (`stub::walker::walker_step`) at the game's tick; G-IDENTICAL runs the realm's own system on a star system's shard and on
//! a planet's shard. ★ §3.27's gates (PH26–PH30: the suit's switch, the jump, the slide) are here too. A step is counted
//! from the first step that reads the stick (step 1).

use super::*;
use crate::stub::WentOn;
use crate::stub::drive::{Ambient, FrameTurn, RealmField, RealmLevel};
use crate::stub::stand::{Ground, GroundSource, Patch, floor_under};
use crate::stub::told::{HeldRow, ToldPlacement};
use crate::stub::walker::{Intent, Walker, WalkerRealm, walker_step};
use std::sync::Arc;
use vd_core::geometry::Boundary;
use vd_core::kinematics;
use vd_core::law::{BYERLEE_FRICTION_LOW_STRESS, CONTACT_SLOP_M};
use vd_core::occupant::{EVA_SUIT, HUMAN_BODY, Suit};

/// The home planet's `G·M` word, m³/s² (ruling PH15), its day, s, and its level, m — the words the bins pin.
const HOME_GM_WORD: u64 = 398_512_734_331_776;
const HOME_DAY_S: f64 = 259_597.0;
const HOME_LEVEL_M: f64 = 6_341_670.037 + 3_660.0;
/// The game's tick, s.
const GAME_DT: f64 = 0.02;
/// The tolerance of a held speed (§3.24): a millimetre a second.
const SPEED_TOL: f64 = 1.0e-3;

fn home_turn() -> DVec3 {
    DVec3::new(0.0, 0.0, std::f64::consts::TAU / HOME_DAY_S)
}

fn home_field() -> vd_core::law::FieldFn {
    let gm = vd_core::law::gm_of_word(HOME_GM_WORD);
    vd_core::law::FieldFn(Arc::new(move |at, _| vd_core::law::point_mass_pull(gm, at)))
}

/// "The home planet's floor": the field of its `G·M` word, its told turn and its level.
fn home() -> Ambient {
    Ambient {
        field: Some(home_field()),
        turn: Some(home_turn()),
        level_m: Some(HOME_LEVEL_M),
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    }
}

/// "The vacuum": no field, no turn, no level.
fn vacuum() -> Ambient {
    Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    }
}

/// A round ground at the level's radius; with a ledge, `drop_m` lower past `edge_m` along `ahead` (metres of arc).
struct Round {
    ahead: DVec3,
    edge_m: f64,
    drop_m: f64,
    held: bool,
}

impl Round {
    const PLAIN: Round = Round {
        ahead: DVec3::X,
        edge_m: f64::INFINITY,
        drop_m: 0.0,
        held: true,
    };
}

impl Ground for Round {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let past = dir.dot(self.ahead) * HOME_LEVEL_M > self.edge_m;
        self.held
            .then_some(HOME_LEVEL_M - if past { self.drop_m } else { 0.0 })
    }
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        vec![Patch {
            id: u64::from(dir.x > 0.0),
            word: 1,
        }]
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// The walker's floor at `at`, by the one rule the step reads.
fn floor_at(ground: &dyn Ground, at: DVec3) -> f64 {
    floor_under(
        ground,
        at,
        Boundary::Aabb {
            half: DVec3::new(
                HUMAN_BODY.half_width_m,
                HUMAN_BODY.reach_m,
                HUMAN_BODY.half_width_m,
            ),
        },
        kinematics::frame_from_up(at.normalize()),
    )
    .expect("the ground is held")
    .0
}

/// A walker at `at` in the rig's frame, its up the radial (or the frame's `+Y` at the origin), with `walker`'s records.
fn walker_at(at: DVec3, walker: Walker) -> Dot {
    let up = at.try_normalize().unwrap_or(DVec3::Y);
    let mut dot = slice6_dot(
        EntityId::pack(EntityKind::Player, 1, 1, 1),
        config().frame,
        Authority::Owned { fence: Fence(1) },
    );
    dot.pose = StampedPose::at_rest(config().frame, at, UniverseTick(100));
    dot.pose.orient = kinematics::orient_in_frame(up, 0.0, 0.0);
    dot.up = up;
    dot.walker = Some(walker);
    dot
}

/// The login records at the game: the human body and the EVA suit, its switch set by its first step (§3.27 item 2).
fn login() -> Walker {
    Walker {
        body: HUMAN_BODY,
        suit: Some(Suit::worn(EVA_SUIT)),
        fires: false,
        boost: false,
        switch_seen: None,
        waits: false,
        hands_over: None,
        arrives: None,
        catches_up: false,
        went_on: WentOn::NOWHERE,
        flies_until: None,
        waited: None,
        takes_up: false,
        window_travel_m: None,
        looked: None,
        pressed_early: false,
    }
}

/// The login records with the suit's switch on before the first step (PH28: the suit holds the walker's level).
fn switched_on() -> Walker {
    Walker {
        suit: Some(Suit {
            engaged: Some(true),
            ..Suit::worn(EVA_SUIT)
        }),
        ..login()
    }
}

/// The place in metres from the frame's centre, and the velocity.
fn at_of(dot: &Dot) -> DVec3 {
    dot.pose
        .pos
        .delta_m(LatticePos::ORIGIN, dot.pose.frame.tier())
}

/// The velocity along the ground (the tangent plane of the radial).
fn along(dot: &Dot) -> DVec3 {
    let up = at_of(dot).normalize();
    dot.pose.vel - up * dot.pose.vel.dot(up)
}

/// Step `k` (from 1) of a walker: the step's two instants at the game's rate.
fn step(
    dot: &mut Dot,
    k: u64,
    stick: [f32; 3],
    ambient: &Ambient,
    ground: Option<&dyn Ground>,
) -> Option<DVec3> {
    step_in(dot, k, stick, ambient, ground, false)
}

/// [`step`] in a realm whose ground comes (`coming`) or does not.
fn step_in(
    dot: &mut Dot,
    k: u64,
    stick: [f32; 3],
    ambient: &Ambient,
    ground: Option<&dyn Ground>,
    coming: bool,
) -> Option<DVec3> {
    step_at(dot, k, stick, ambient, ground, coming, GAME_DT)
}

/// [`step_in`] at a step of `dt_s` seconds (§3.27's gates at the game's 0.05 s).
fn step_at(
    dot: &mut Dot,
    k: u64,
    stick: [f32; 3],
    ambient: &Ambient,
    ground: Option<&dyn Ground>,
    coming: bool,
    dt_s: f64,
) -> Option<DVec3> {
    let realm = WalkerRealm {
        ambient,
        ground,
        coming,
        instants: (
            kinematics::secs_since_epoch(99 + k, 1.0 / dt_s),
            kinematics::secs_since_epoch(100 + k, 1.0 / dt_s),
        ),
        dt_s,
        catching_up: false,
        spin: DVec3::ZERO,
        at_the_seam: false,
    };
    walker_step(dot, Intent::Stick(stick), &realm)
}

/// The walker's forward along its ground, as the legs read it.
fn forward(dot: &Dot) -> DVec3 {
    kinematics::orient_in_frame(dot.up, dot.yaw, 0.0) * DVec3::NEG_Z
}

/// ★ G-LEGS (§3.24 gate 1): on the home planet's floor the full stick reaches the walk at step 24 ±1 and holds it within
/// 1 mm/s to step 3 000, the radius within the slop of the floor; the run reaches 6 m/s at step 100 ±1.
#[test]
fn g_legs_the_legs_walk_and_run_on_the_home_planets_floor_within_their_rating() {
    let ground = Round::PLAIN;
    let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    for (boost, pace, due) in [(false, 1.4, 24_u64), (true, 6.0, 100)] {
        let mut dot = walker_at(start, login());
        dot.walker_mut().boost = boost;
        let (mut reached, mut worst_off, mut worst_r) = (None, 0.0_f64, 0.0_f64);
        for k in 1..=3_000_u64 {
            step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ground));
            assert!(!dot.walker().fires, "the suit does not push on the floor");
            let at = at_of(&dot);
            let dr = (at.length() - floor_at(&ground, at)).abs();
            worst_r = worst_r.max(dr);
            assert!(
                dr <= CONTACT_SLOP_M,
                "step {k}: the walker stays on its floor"
            );
            let target = forward(&dot) * pace;
            let off =
                (along(&dot) - (target - at.normalize() * target.dot(at.normalize()))).length();
            match reached {
                None if off <= SPEED_TOL => reached = Some(k),
                None => {}
                Some(_) => {
                    worst_off = worst_off.max(off);
                    assert!(
                        off <= SPEED_TOL,
                        "step {k}: the pace held within 1 mm/s ({off})"
                    );
                }
            }
        }
        let reached = reached.expect("the legs reach their pace");
        eprintln!(
            "G-LEGS READING: {pace} m/s at step {reached}; then held within {worst_off:.3e} m/s; the radius within \
             {worst_r:.3e} m of the floor"
        );
        assert!(
            reached.abs_diff(due) <= 1,
            "the pace {pace} m/s at step {reached}, due {due} ±1"
        );
    }
}

/// ★ G-SLOPE 6, THE PLAIN (the cure of S1.6's tangent-plane finding; the step 1 plan's §3.25 item 5, written before the
/// build). The sphere bends the walker's place by `s·v·dt/R` a step after `s` metres; while that is under half the
/// record's 1 µm place grid the place moves on a straight line and its radius rises `s²/2R` over the floor (1 mm at about
/// 113 m). Before the cure the walker passed the contact's slop and was in the air for a step. The follow rule now puts
/// it back at every step: on `Round`, 10 000 steps at 1.4 m/s (280 m) and 25 000 steps at 0.35 m/s, every step starts
/// on the floor, and the radius stays within 1 µm of the floor.
#[test]
fn g_slope_6_the_walker_stays_on_a_curved_plain_past_the_record_grids_bend() {
    let ground = Round::PLAIN;
    let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    for (stick, steps) in [(1.0_f32, 10_000_u64), (0.25, 25_000)] {
        let mut dot = walker_at(start, login());
        let pace = 1.4 * f64::from(stick);
        let (mut reached, mut worst_off) = (false, 0.0_f64);
        let (mut high, mut low) = (0.0_f64, 0.0_f64);
        for k in 1..=steps {
            let before = at_of(&dot);
            assert!(
                before.length() <= floor_at(&ground, before) + CONTACT_SLOP_M,
                "{pace} m/s: step {k} starts on the floor"
            );
            step(&mut dot, k, [stick, 0.0, 0.0], &home(), Some(&ground));
            let at = at_of(&dot);
            let dr = at.length() - floor_at(&ground, at);
            high = high.max(dr);
            low = low.min(dr);
            assert!(
                dr.abs() <= 1.0e-6,
                "{pace} m/s: step {k} ends {dr} m off its floor"
            );
            let target = forward(&dot) * pace;
            let off =
                (along(&dot) - (target - at.normalize() * target.dot(at.normalize()))).length();
            reached |= off <= SPEED_TOL;
            if reached {
                worst_off = worst_off.max(off);
            }
        }
        let walked = at_of(&dot).angle_between(start) * HOME_LEVEL_M;
        eprintln!(
            "G-SLOPE 6 READING: {pace} m/s over {walked:.1} m: the radius {low:+.3e} to {high:+.3e} m off the floor; \
             after the pace the speed within {worst_off:.3e} m/s"
        );
        assert!(reached, "the legs reach {pace} m/s");
    }
}

/// ★ G-TREAD-SAYS, a walker (F8-15d; written before its run): the walker's step says where it reads its floor, within a
/// metre of the walker, at a still stick too; and so does the step of a newborn walker that waits for its final ground.
#[test]
fn g_tread_says_a_walker_names_the_ground_under_it() {
    let ball = Arc::new(super::rest::Ball::default());
    let ground = super::rest::Shared(Arc::clone(&ball));
    ball.watch();
    let start = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    let _ = ball.take_trodden();
    for (stick, waits) in [
        ([0.0; 3], false),
        ([1.0, 0.0, 0.0], false),
        ([0.0; 3], true),
    ] {
        let held = Final {
            inner: &ground,
            final_: std::sync::atomic::AtomicBool::new(!waits),
        };
        let mut dot = walker_at(start, Walker { waits, ..login() });
        for k in 1..=5_u64 {
            step(&mut dot, k, stick, &home(), Some(&held));
            let at = at_of(&dot);
            let trodden = ball.take_trodden();
            assert!(!trodden.is_empty(), "step {k}, waits: {waits}");
            let far = trodden.iter().filter(|p| p.distance(at) > 1.0).count();
            assert_eq!(far, 0, "step {k}, waits: {waits}");
        }
    }
}

/// A straight slope through the walker's start: the ground falls `grade` metres a metre along `ahead` (rises where the
/// grade is negative).
struct Slope {
    ahead: DVec3,
    grade: f64,
}

impl Ground for Slope {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        Some(HOME_LEVEL_M - self.grade * dir.dot(self.ahead) * HOME_LEVEL_M)
    }
    fn patches(&self, _: DVec3) -> Vec<Patch> {
        vec![Patch { id: 0, word: 1 }]
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// ★ THE WALKER ON A SLOPE, A READING (NOT A GATE; added after S1.6's run, 2026-12-12, at the review's ask: no gate walks
/// a slope). The floor's up is the radial, so the legs push level and the walker leaves a downhill floor until the field
/// brings it back: derived, about `2·v·grade/g` in the air each time. This reading walks 500 steps down and up 10 % and
/// 30 % slopes at the walk and the run, then releases the stick, and prints: the share of steps that start on the floor
/// (the legs can push only there), the longest stretch in the air, the speed along the ground at the end, and the steps
/// to a stop. It asserts only that the walker ends on or over its floor.
#[test]
fn reading_the_walker_on_a_slope_down_and_up() {
    let ahead = kinematics::orient_in_frame(DVec3::X, 0.0, 0.0) * DVec3::NEG_Z;
    let g = vd_core::law::gm_of_word(HOME_GM_WORD) / (HOME_LEVEL_M * HOME_LEVEL_M);
    for grade in [0.1_f64, 0.3, -0.3] {
        for (boost, pace) in [(false, 1.4_f64), (true, 6.0)] {
            let slope = Slope { ahead, grade };
            let start = DVec3::X * floor_at(&slope, DVec3::X * HOME_LEVEL_M);
            let mut dot = walker_at(start, Walker { boost, ..login() });
            let (mut on, mut run, mut longest) = (0_u64, 0_u64, 0_u64);
            for k in 1..=500_u64 {
                let at = at_of(&dot);
                if at.length() <= floor_at(&slope, at) + CONTACT_SLOP_M {
                    on += 1;
                    run = 0;
                } else {
                    run += 1;
                    longest = longest.max(run);
                }
                step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&slope));
            }
            let speed = along(&dot).length();
            let mut stop = None;
            for k in 501..=3_000_u64 {
                step(&mut dot, k, [0.0; 3], &home(), Some(&slope));
                if stop.is_none() && along(&dot).length() < SPEED_TOL {
                    stop = Some(k - 500);
                }
            }
            let at = at_of(&dot);
            let derived = 2.0 * pace * grade.max(0.0) / g / GAME_DT;
            eprintln!(
                "SLOPE READING: grade {grade:+.1}, {pace} m/s: {on}/500 steps start on the floor, the longest stretch \
                 in the air {longest} steps (derived {derived:.1}); the speed at the end {speed:.4} m/s; stopped \
                 {stop:?} steps after the release"
            );
            assert!(
                at.length() >= floor_at(&slope, at) - 1.0e-3,
                "the walker ends on or over its floor"
            );
        }
    }
}

/// ★ G-LEGS (§3.24 gate 1): a walker 100 m over its floor with no suit gets no push from its legs (exact); on a floor
/// with a weak pull the push never passes `μ·N` (exact up to the rounding of one length).
#[test]
fn g_legs_the_legs_push_nothing_in_the_air_and_never_past_the_grip() {
    let ground = Round::PLAIN;
    let floor = floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    let bare = Walker {
        suit: None,
        ..login()
    };
    let mut high = walker_at(DVec3::X * (floor + 100.0), bare);
    for k in 1..=100 {
        let push = step(&mut high, k, [1.0, 0.0, 0.0], &home(), Some(&ground));
        assert_eq!(
            push,
            Some(DVec3::ZERO),
            "step {k}: no legs' push in the air"
        );
        assert!(!high.walker().fires);
    }
    // A weak pull, 1 m/s² down: the grip 0.85 m/s² binds before the legs' 3 m/s².
    let weak = Ambient {
        field: Some(vd_core::law::FieldFn(Arc::new(|at, _| -at.normalize()))),
        ..vacuum()
    };
    let mut light = walker_at(
        DVec3::X * floor,
        Walker {
            boost: true,
            ..login()
        },
    );
    // `μ·N`: the weak pull presses the walker 1 m/s² into its floor.
    let grip = BYERLEE_FRICTION_LOW_STRESS * 1.0;
    for k in 1..=50 {
        let push = step(&mut light, k, [1.0, 0.0, 0.0], &weak, Some(&ground)).expect("held");
        assert!(
            push.length() <= grip * (1.0 + 4.0 * f64::EPSILON),
            "step {k}: the push {} within the grip {grip}",
            push.length()
        );
        assert!(push.length() > 0.8 * grip, "step {k}: the grip binds");
    }
}

/// ★ G-SUIT (§3.24 gate 2): in the vacuum the full stick reaches 15 m/s at step 15 ±1 and the boost 500 m/s at step 500 ±1,
/// each then held within 1 mm/s; a released stick stops the walker at step 16 ±1 after the release. A reading on the
/// home planet: the step at which the suit first reaches 15 m/s and the change of the walker's height over those steps.
#[test]
fn g_suit_the_suit_reaches_its_cruise_and_its_boost_and_stops_on_release() {
    let speed_by = |boost: bool, due: u64, pace: f64| {
        let mut dot = walker_at(DVec3::new(10.0, 20.0, 30.0), Walker { boost, ..login() });
        let (mut reached, mut worst) = (None, 0.0_f64);
        for k in 1..=due + 200 {
            step(&mut dot, k, [1.0, 0.0, 0.0], &vacuum(), None);
            let off = (dot.pose.vel - dot.pose.orient * DVec3::NEG_Z * pace).length();
            match reached {
                None if off <= SPEED_TOL => reached = Some(k),
                None => {}
                Some(_) => {
                    worst = worst.max(off);
                    assert!(off <= SPEED_TOL, "step {k}: held within 1 mm/s ({off})");
                }
            }
        }
        let reached = reached.expect("the suit reaches its pace");
        eprintln!("G-SUIT READING: {pace} m/s at step {reached}; then held within {worst:.3e} m/s");
        assert!(
            reached.abs_diff(due) <= 1,
            "{pace} m/s at step {reached}, due {due} ±1"
        );
        dot
    };
    let mut cruising = speed_by(false, 15, 15.0);
    let _ = speed_by(true, 500, 500.0);
    // The release: the stick still, from 15 m/s.
    let mut stopped = None;
    for k in 1..=40_u64 {
        step(&mut cruising, 1_000 + k, [0.0; 3], &vacuum(), None);
        if stopped.is_none() && cruising.pose.vel.length() < SPEED_TOL {
            stopped = Some(k);
        }
    }
    let stopped = stopped.expect("the suit stops the walker");
    eprintln!("G-SUIT READING: stopped at step {stopped} after the release");
    assert!(
        stopped.abs_diff(16) <= 1,
        "stopped at step {stopped} after the release, due 16 ±1"
    );
    assert!(
        cruising.pose.vel.length() < SPEED_TOL,
        "and it stays stopped"
    );
    // ★ THE READING on the home planet, 100 m over its floor (not a gate).
    let ground = Round::PLAIN;
    let start = DVec3::X * (floor_at(&ground, DVec3::X * HOME_LEVEL_M) + 100.0);
    let mut dot = walker_at(start, login());
    let mut first = None;
    for k in 1..=100_u64 {
        step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ground));
        if first.is_none() && along(&dot).length() >= 15.0 - SPEED_TOL {
            first = Some((k, at_of(&dot).length() - start.length()));
        }
    }
    let (k, sink) = first.expect("the suit reaches 15 m/s over the home planet");
    eprintln!(
        "G-SUIT READING: the home planet, 100 m up: 15 m/s at step {k}, the height changed {sink:+.9} m"
    );
    assert!(sink.is_finite());
}

/// ★ THE CASES of decision 1 (§3.24 gate 3), as the suit's switch changes them (G-SWITCH 1–5, §3.27): the switch is set at
/// the first step from the contact — off on the floor (case 1), on in the air (cases 2 and 4).
#[test]
fn the_suit_fires_on_an_up_stick_and_at_birth_and_stops_on_the_floor() {
    let plain = Round::PLAIN;
    let floor = floor_at(&plain, DVec3::X * HOME_LEVEL_M);
    // (1) A walker walks off a 10 m step: it falls under the field and lands at step 72 ±2, its suit never firing.
    let ahead = kinematics::orient_in_frame(DVec3::X, 0.0, 0.0) * DVec3::NEG_Z;
    let ledge = Round {
        ahead,
        edge_m: 5.0,
        drop_m: 10.0,
        held: true,
    };
    let mut dot = walker_at(DVec3::X * floor, login());
    let (mut off_at, mut landed_at) = (None, None);
    for k in 1..=1_000_u64 {
        let at = at_of(&dot);
        let on = at.length() <= floor_at(&ledge, at) + CONTACT_SLOP_M;
        if !on && off_at.is_none() {
            off_at = Some(k);
        }
        step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ledge));
        assert!(
            !dot.walker().fires,
            "step {k}: the suit does not fire on a fall"
        );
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
        "CASES READING: off the ledge at step {off}, landed at step {land}: a fall of {fall} steps"
    );
    assert!(
        fall.abs_diff(72) <= 2,
        "the fall lasts {fall} steps, due 72 ±2"
    );
    // (2) A walker born 100 m over its floor holds its place within 1.7 mm for 60 s.
    let start = DVec3::X * (floor + 100.0);
    let mut hover = walker_at(start, login());
    let (origin, mut worst) = (at_of(&hover), 0.0_f64);
    for k in 1..=3_000_u64 {
        step(&mut hover, k, [0.0; 3], &home(), Some(&plain));
        let drift = (at_of(&hover) - origin).length();
        worst = worst.max(drift);
        assert!(drift <= 1.7e-3, "step {k}: the hover drifted {drift} m");
    }
    eprintln!("CASES READING: the hover 100 m up drifted at most {worst:.3e} m in 60 s");
    // (3) The switch off: `Space` on the floor jumps (G-JUMP), the suit does not push. The switch on: `Space` makes the
    // suit push, and the walker leaves its floor in the step.
    let mut jump = walker_at(DVec3::X * floor, login());
    step(&mut jump, 1, [0.0; 3], &home(), Some(&plain));
    assert!(!jump.walker().fires, "on the floor the suit does not push");
    assert_eq!(jump.walker().suit.and_then(|s| s.engaged), Some(false));
    step(&mut jump, 2, [0.0, 0.0, 1.0], &home(), Some(&plain));
    assert!(!jump.walker().fires, "the switch off: Space jumps");
    let at = at_of(&jump);
    assert!(
        at.length() > floor_at(&plain, at) + CONTACT_SLOP_M,
        "the jump leaves its floor"
    );
    let mut lift = walker_at(DVec3::X * floor, switched_on());
    step(&mut lift, 1, [0.0; 3], &home(), Some(&plain));
    assert!(
        !lift.walker().fires,
        "on the floor the switched-on suit does not push"
    );
    step(&mut lift, 2, [0.0, 0.0, 1.0], &home(), Some(&plain));
    assert!(
        lift.walker().fires,
        "the switch on: Space makes the suit push"
    );
    let at = at_of(&lift);
    assert!(
        at.length() > floor_at(&plain, at) + CONTACT_SLOP_M,
        "it leaves its floor"
    );
    // (4) `Ctrl` in the air brings it down; at the touch its suit stops.
    let mut down = walker_at(DVec3::X * (floor + 5.0), login());
    let mut touched = None;
    for k in 1..=200_u64 {
        step(&mut down, k, [0.0, 0.0, -1.0], &home(), Some(&plain));
        let at = at_of(&down);
        if touched.is_none() && at.length() <= floor_at(&plain, at) + CONTACT_SLOP_M {
            touched = Some(k);
        } else if touched.is_some() {
            assert!(
                !down.walker().fires,
                "step {k}: after the touch the suit stops"
            );
            assert!(
                at.length() <= floor_at(&plain, at) + CONTACT_SLOP_M,
                "step {k}: on its floor"
            );
        }
    }
    let touched = touched.expect("Ctrl brings it down");
    eprintln!("CASES READING: Ctrl from 5 m up touched the floor at step {touched}");
    // (5) Over ground that is not held, the walker waits (exact).
    let unheld = Round {
        held: false,
        ..Round::PLAIN
    };
    let mut waits = walker_at(DVec3::X * floor, login());
    let before = waits;
    assert_eq!(
        step(&mut waits, 1, [1.0, 0.0, 0.0], &home(), Some(&unheld)),
        None
    );
    assert_eq!(
        waits, before,
        "a walker over ground not held is not stepped"
    );
}

/// ★ G-JUMP (the step 1 plan's §3.27, written before the run): the switch off, an up stick on the floor makes the legs
/// jump at the body's take-off speed within 1 mm/s; the apex is a reading; a held up stick jumps again at the touch; a
/// walker with no suit jumps the same, bit for bit; the switch on, the suit pushes and no jump is made. ★ ADDED under PH30
/// (the step 1 plan's §3.28, written after its run and before this clause's run): (f) at the game's 0.05 s the take-off
/// speed is the body's within 1 mm/s too; the apex there is a reading (the derived 0.572 m).
#[test]
fn g_jump_the_legs_jump_at_the_bodys_take_off_speed_where_the_suit_does_not_push() {
    let plain = Round::PLAIN;
    let start = DVec3::X * floor_at(&plain, DVec3::X * HOME_LEVEL_M);
    // (a) The first step on the floor sets the switch off; then one up step.
    let mut dot = walker_at(start, login());
    step(&mut dot, 1, [0.0; 3], &home(), Some(&plain));
    assert_eq!(dot.walker().suit.and_then(|s| s.engaged), Some(false));
    let up = dot.up;
    step(&mut dot, 2, [0.0, 0.0, 1.0], &home(), Some(&plain));
    assert!(!dot.walker().fires, "the suit does not push");
    let take_off = dot.pose.vel.dot(up);
    assert!(
        (take_off - HUMAN_BODY.jump_mps).abs() <= SPEED_TOL,
        "the take-off {take_off} m/s, the body's {} m/s",
        HUMAN_BODY.jump_mps
    );
    let at = at_of(&dot);
    assert!(
        at.length() > floor_at(&plain, at) + CONTACT_SLOP_M,
        "over its floor"
    );
    // (b) A reading: the apex and the touch at a still stick.
    let (mut apex, mut touch) = (0.0_f64, None);
    for k in 3..=200_u64 {
        step(&mut dot, k, [0.0; 3], &home(), Some(&plain));
        assert!(!dot.walker().fires, "step {k}: the suit does not push");
        let at = at_of(&dot);
        let over = at.length() - floor_at(&plain, at);
        apex = apex.max(over);
        if touch.is_none() && over <= CONTACT_SLOP_M {
            touch = Some(k);
        }
    }
    let touch = touch.expect("the walker lands");
    eprintln!(
        "G-JUMP READING: the take-off {take_off:.6} m/s; the apex {apex:.4} m over the floor (the corrected model 0.4848 m); \
         the touch at step {touch}"
    );
    // (c) The up stick held for 200 steps: it jumps again at the touch, the suit never pushes; (d) a walker with no suit
    // jumps the same, bit for bit.
    let mut held = walker_at(start, login());
    let mut bare = walker_at(
        start,
        Walker {
            suit: None,
            ..login()
        },
    );
    let (mut lifts, mut was_on) = (0_u32, true);
    for k in 1..=200_u64 {
        step(&mut held, k, [0.0, 0.0, 1.0], &home(), Some(&plain));
        step(&mut bare, k, [0.0, 0.0, 1.0], &home(), Some(&plain));
        assert!(!held.walker().fires, "step {k}: the suit never pushes");
        assert_eq!(held.pose, bare.pose, "step {k}: the walker with no suit");
        let at = at_of(&held);
        let on = at.length() <= floor_at(&plain, at) + CONTACT_SLOP_M;
        lifts += u32::from(was_on & !on);
        was_on = on;
    }
    eprintln!("G-JUMP READING: the up stick held 200 steps: {lifts} lift-offs");
    assert!(lifts >= 2, "it jumps again at the touch: {lifts} lift-offs");
    // (e) The switch on: the suit pushes, and no jump is made (its 50 m/s² gives at most 0.8 m/s up in one step).
    let mut lifted = walker_at(start, switched_on());
    let up = lifted.up;
    step(&mut lifted, 1, [0.0, 0.0, 1.0], &home(), Some(&plain));
    assert!(lifted.walker().fires, "the switch on: the suit pushes");
    assert!(
        lifted.pose.vel.dot(up) < HUMAN_BODY.jump_mps - 1.0,
        "no jump: {} m/s up",
        lifted.pose.vel.dot(up)
    );
    // (f) The game's step: the take-off speed, and a reading of the apex.
    let game_dt = 0.05;
    let mut slow = walker_at(start, login());
    step_at(
        &mut slow,
        1,
        [0.0; 3],
        &home(),
        Some(&plain),
        false,
        game_dt,
    );
    let up = slow.up;
    step_at(
        &mut slow,
        2,
        [0.0, 0.0, 1.0],
        &home(),
        Some(&plain),
        false,
        game_dt,
    );
    let take_off = slow.pose.vel.dot(up);
    assert!(
        (take_off - HUMAN_BODY.jump_mps).abs() <= SPEED_TOL,
        "at {game_dt} s: the take-off {take_off} m/s"
    );
    let mut apex = 0.0_f64;
    for k in 3..=80_u64 {
        step_at(
            &mut slow,
            k,
            [0.0; 3],
            &home(),
            Some(&plain),
            false,
            game_dt,
        );
        assert!(
            !slow.walker().fires,
            "{game_dt} s: step {k}: the suit does not push"
        );
        let at = at_of(&slow);
        apex = apex.max(at.length() - floor_at(&plain, at));
    }
    eprintln!(
        "G-JUMP READING at {game_dt} s: the take-off {take_off:.6} m/s; the apex {apex:.4} m over the floor (derived 0.572 m)"
    );
}

/// ★ G-SLIDE (PH29; the step 1 plan's §3.27, written before the run): on the plain, the switch off, a walker set at
/// 15 m/s along its floor with a still stick stops after 16.98 m within 0.5 m (the step's own model); while its speed
/// passes the margin (`top + push·dt`, 6.06 m/s) the legs push nothing and its speed falls by `μ·N·dt` a step within
/// 0.1 %. At the game's 0.05 s a reading (the model 16.55 m).
#[test]
fn g_slide_a_walker_whose_feet_slide_is_braked_by_the_grounds_grip() {
    let plain = Round::PLAIN;
    let start = DVec3::X * floor_at(&plain, DVec3::X * HOME_LEVEL_M);
    for (dt, due) in [(GAME_DT, Some(16.98_f64)), (0.05, None)] {
        let mut dot = walker_at(start, login());
        dot.pose.vel = forward(&dot) * 15.0;
        let margin = HUMAN_BODY.legs.top_mps + HUMAN_BODY.legs.push_mps2 * dt;
        let (mut stopped, mut slid, mut worst) = (None, 0_u64, 0.0_f64);
        for k in 1..=2_000_u64 {
            let (at, before) = (at_of(&dot), along(&dot).length());
            let t1 = kinematics::secs_since_epoch(100 + k, 1.0 / dt);
            let n = at.normalize();
            let other = home().pull_at_time(at, t1)
                + vd_core::law::turning_terms(home_turn(), at, dot.pose.vel);
            let push =
                step_at(&mut dot, k, [0.0; 3], &home(), Some(&plain), false, dt).expect("stepped");
            assert!(!dot.walker().fires, "step {k}: the suit does not push");
            if before > margin {
                slid += 1;
                assert_eq!(
                    push,
                    DVec3::ZERO,
                    "step {k}: the legs push nothing while the feet slide"
                );
                let brake = BYERLEE_FRICTION_LOW_STRESS * (-other.dot(n)) * dt;
                let fell = before - along(&dot).length();
                let off = (fell / brake - 1.0).abs();
                worst = worst.max(off);
                assert!(
                    off <= 1.0e-3,
                    "step {k}: the speed fell {fell} m/s, the brake {brake} m/s"
                );
            }
            if stopped.is_none() && dot.pose.vel.length() < SPEED_TOL {
                stopped = Some((k, at_of(&dot).angle_between(start) * start.length()));
            }
        }
        let (k, distance) = stopped.expect("the walker stops");
        eprintln!(
            "G-SLIDE READING: {dt} s: {slid} steps slid (the brake within {:.4} %), stopped at step {k} after \
             {distance:.3} m",
            worst * 100.0
        );
        if let Some(due) = due {
            assert!(
                (distance - due).abs() <= 0.5,
                "stopped after {distance} m, the model {due} m ±0.5"
            );
        }
    }
}

/// ★ G-SWITCH 6, THE LEDGE HOLD (PH28; the step 1 plan's §3.27, written before the run): the switch on, a full stick
/// toward the 10 m step. The walker leaves its floor at the brink; in 500 steps its radius never falls more than 1 mm
/// under its radius on the plain, and the suit pushes in every step after the brink.
#[test]
fn g_switch_6_the_switched_on_suit_holds_the_walkers_level_off_a_ledge() {
    let ahead = kinematics::orient_in_frame(DVec3::X, 0.0, 0.0) * DVec3::NEG_Z;
    let ledge = Round {
        ahead,
        edge_m: 5.0,
        drop_m: 10.0,
        held: true,
    };
    let start = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let mut dot = walker_at(start, switched_on());
    let (mut brink, mut lowest) = (None, 0.0_f64);
    for k in 1..=500_u64 {
        let at = at_of(&dot);
        if brink.is_none() && at.length() > floor_at(&ledge, at) + CONTACT_SLOP_M {
            brink = Some(k);
        }
        step(&mut dot, k, [1.0, 0.0, 0.0], &home(), Some(&ledge));
        if brink.is_some() {
            assert!(
                dot.walker().fires,
                "step {k}: the suit pushes after the brink"
            );
        } else {
            assert!(!dot.walker().fires, "step {k}: on the plain the legs walk");
        }
        let sink = start.length() - at_of(&dot).length();
        lowest = lowest.max(sink);
        assert!(sink <= 1.0e-3, "step {k}: the walker sank {sink} m");
    }
    let brink = brink.expect("the walker leaves its floor at the brink");
    eprintln!(
        "G-SWITCH 6 READING: off the brink at step {brink}; the most it sank under the plain {lowest:.3e} m; its speed \
         at the end {:.3} m/s",
        dot.pose.vel.length()
    );
}

/// ★ ONE WALKER FLOWN ON A SHARD OF `kind` (G-IDENTICAL's flight): the login records on the home planet's field, its told
/// turn, its level and `ground`, spawned at `start` facing the fixture's forward, flown by `script` for `ticks` ticks
/// through the realm's own system; the pose and the suit's state at every tick.
fn fly_walker(
    kind: NodeKind,
    ground: &dyn Fn() -> Box<dyn Ground>,
    start: DVec3,
    script: &dyn Fn(u64) -> ([f32; 3], u32),
    ticks: u64,
) -> Vec<(StampedPose, bool)> {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            login_suit: EVA_SUIT,
            tick_dt_s: GAME_DT,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    rig.world.insert_resource(RealmField(Some(home_field())));
    rig.world.insert_resource(RealmLevel(Some(HOME_LEVEL_M)));
    rig.world.insert_resource(GroundSource(Some(ground())));
    let mut spawn = StampedPose::at_rest(config().frame, start, UniverseTick(100));
    spawn.orient = kinematics::orient_in_frame(start.normalize(), 0.0, 0.0);
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(spawn));
    let _ = rig.confirm_entity_grant(SESSION);
    let mut flown = Vec::new();
    for i in 0..ticks {
        let now = UniverseTick(100 + i);
        {
            let mut clock = rig.world.resource_mut::<ClockSample>();
            clock.universe_tick = now;
            clock.local_tick = TickId(10 + i);
        }
        rig.world.resource_mut::<ToldPlacement>().0 = Some(HeldRow {
            placement: FramePlacement {
                angular_velocity: home_turn(),
                ..FramePlacement::identity()
            },
            parent_fence: Fence(1),
            at: now,
        });
        let (stick, bits) = script(i);
        let _ = rig.tick(vec![input_msg_bits(
            i + 1,
            Fence(1),
            stick,
            [0.0, 0.0],
            bits,
        )]);
        assert_eq!(
            rig.world.resource::<FrameTurn>().0,
            Some(home_turn()),
            "the realm reads its told turn"
        );
        let dot = rig.world.resource::<Dots>().0[&SESSION];
        flown.push((dot.pose, dot.walker().fires));
    }
    flown
}

/// G-IDENTICAL's check: two flights equal byte for byte at every tick (the place's cell and offset, the velocity, the
/// facing, the suit's state).
fn same_bits(system: &[(StampedPose, bool)], planet: &[(StampedPose, bool)]) {
    assert_eq!(system.len(), planet.len());
    for (i, (a, b)) in system.iter().zip(planet).enumerate() {
        assert_eq!(a.0.pos.cell(), b.0.pos.cell(), "tick {i}");
        assert_eq!(
            a.0.pos.offset().to_array().map(f64::to_bits),
            b.0.pos.offset().to_array().map(f64::to_bits),
            "tick {i}"
        );
        assert_eq!(
            a.0.vel.to_array().map(f64::to_bits),
            b.0.vel.to_array().map(f64::to_bits),
            "tick {i}"
        );
        assert_eq!(
            a.0.orient.to_array().map(f64::to_bits),
            b.0.orient.to_array().map(f64::to_bits),
            "tick {i}"
        );
        assert_eq!(a.1, b.1, "tick {i}");
    }
}

/// ★ G-IDENTICAL (HR4; §3.24 gate 4; the script changed by §3.27 before the run): one walker with the login records on
/// the home planet's field, turn, level and round ground, flown by one stick script of 3 000 ticks (walk, run, stop, jump
/// with the switch off, the switch on, lift, fly, land, walk), on a star system's shard and on a planet's shard: the
/// walker's pose is equal byte for byte at every tick.
#[test]
fn g_identical_a_walker_moves_by_the_same_bits_on_a_star_systems_shard_and_a_planets_shard() {
    use vd_core::controls::{BOOST_INDEX, SUIT_SWITCH_INDEX, mask_of};
    const TICKS: u64 = 3_000;
    let floor = floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let script = |i: u64| -> ([f32; 3], u32) {
        let on = mask_of(SUIT_SWITCH_INDEX);
        match i {
            0..300 => ([1.0, 0.0, 0.0], 0),
            300..600 => ([1.0, 0.0, 0.0], mask_of(BOOST_INDEX)),
            600..700 => ([0.0; 3], 0),
            700..760 => ([0.0, 0.0, 1.0], 0),
            760..900 => ([0.0; 3], 0),
            900..950 => ([0.0, 0.0, 1.0], on),
            950..1_500 => ([1.0, 0.0, 0.0], on),
            1_500..2_700 => ([0.0, 0.0, -1.0], on),
            _ => ([0.0, 1.0, 0.0], on),
        }
    };
    let ground = || -> Box<dyn Ground> { Box::new(Round::PLAIN) };
    let start = DVec3::X * floor;
    let system = fly_walker(system_kind(), &ground, start, &script, TICKS);
    let planet = fly_walker(planet_kind(), &ground, start, &script, TICKS);
    // The script did what it says: it walked, it jumped with the switch off, it fired, it flew, it landed.
    let radius = |p: &StampedPose| p.pos.delta_m(LatticePos::ORIGIN, p.frame.tier()).length();
    assert!(!system[100].1 && !system[730].1);
    assert!(system[920].1 && system[1_400].1 && !system[2_999].1);
    assert!(
        (700..760).any(|i| radius(&system[i].0) > floor + CONTACT_SLOP_M),
        "it jumped"
    );
    assert!(radius(&system[1_400].0) > floor + 5.0, "it flew");
    assert!(
        (radius(&system[2_999].0) - floor).abs() <= CONTACT_SLOP_M,
        "it landed and walks"
    );
    assert!(system[599].0.vel.length() > 5.9, "it ran");
    same_bits(&system, &planet);
}

/// A ground whose answer is the inner ground's, final only while `final_` holds (PH22's gates).
struct Final<'a> {
    inner: &'a dyn Ground,
    final_: std::sync::atomic::AtomicBool,
}

impl Final<'_> {
    fn set(&self, final_: bool) {
        self.final_
            .store(final_, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Ground for Final<'_> {
    fn grip(&self, dir: DVec3) -> f64 {
        self.inner.grip(dir)
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        self.inner.radius_m(dir)
    }
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        self.inner.patches(dir)
    }
    fn tread(&self, at: DVec3, own_m: f64) {
        self.inner.tread(at, own_m);
    }
    fn final_at(&self, _: DVec3) -> bool {
        self.final_.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn changed(&self) -> Vec<Patch> {
        self.inner.changed()
    }
    fn keep(&self, begins: &[u64], ends: &[u64]) {
        self.inner.keep(begins, ends);
    }
}

/// ★ G-FINAL 3 (PH22; the step 1 plan's §3.26, written before the run). A walker born at login (`waits`) on the home
/// planet's floor and 3 m over it, its ground answering but not final: for 120 steps it is not stepped (no push, its
/// pose bit for bit). When the ground is final it moves by the law: at each of 120 more steps its pose equals a walker born
/// on final ground at that instant, bit for bit, and its wait has ended. In a realm with no ground, and at the frame's
/// centre, a newborn walker is stepped bit for bit as a walker that does not wait, and its wait stays (CORRECTED after
/// G-FINAL 5's first run: the absence of a ground never ends the wait). ★ ADDED under PH30 (the step 1 plan's §3.28,
/// written after its run and before this clause's run): the suit's switch stays unset through the wait (the suit is never
/// asked), and the first step on final ground sets it from the contact — off on the floor, on at 3 m.
#[test]
fn g_final_3_a_walker_born_at_login_waits_for_its_final_ground_then_moves_by_the_law() {
    let round = Round::PLAIN;
    let ground = Final {
        inner: &round,
        final_: std::sync::atomic::AtomicBool::new(false),
    };
    let born = Walker {
        waits: true,
        ..login()
    };
    for over in [0.0, 3.0] {
        let start = DVec3::X * (floor_at(&round, DVec3::X * HOME_LEVEL_M) + over);
        let mut waiting = walker_at(start, born);
        ground.set(false);
        let pose = waiting.pose;
        for k in 1..=120_u64 {
            assert_eq!(
                step(&mut waiting, k, [0.0; 3], &home(), Some(&ground)),
                None,
                "{over} m: step {k} waits"
            );
            assert_eq!(waiting.pose, pose, "{over} m: step {k}");
            assert!(waiting.walker().waits, "{over} m: step {k}");
            assert_eq!(
                waiting.walker().suit.and_then(|s| s.engaged),
                None,
                "{over} m: step {k}: the switch unset while it waits"
            );
        }
        ground.set(true);
        let mut reference = walker_at(start, born);
        for k in 121..=240_u64 {
            let a = step(&mut waiting, k, [0.0; 3], &home(), Some(&ground));
            let b = step(&mut reference, k, [0.0; 3], &home(), Some(&ground));
            if k == 121 {
                assert_eq!(
                    waiting.walker().suit.and_then(|s| s.engaged),
                    Some(over > 0.0),
                    "{over} m: the first step on final ground sets the switch from the contact"
                );
            }
            assert_eq!(a, b, "{over} m: step {k}");
            assert_eq!(waiting.pose, reference.pose, "{over} m: step {k}");
            assert!(
                !waiting.walker().waits,
                "{over} m: step {k}: the wait ended"
            );
        }
        let off = at_of(&waiting).length() - floor_at(&round, at_of(&waiting));
        println!(
            "G-FINAL 3 at {over} m: waited 120 steps, then {off:+.3e} m over its floor after 120 steps, bit for bit"
        );
    }
    // No ground (three steps), and the frame's centre (its one step there: the up stick then carries it off the centre,
    // over the ground that is not final): stepped as a walker that does not wait, bit for bit; the wait stays.
    ground.set(false);
    for (at, with, steps) in [
        (DVec3::new(10.0, 20.0, 30.0), None, 3_u64),
        (DVec3::ZERO, Some(&ground as &dyn Ground), 1),
    ] {
        let mut newborn = walker_at(at, born);
        let mut reference = walker_at(at, login());
        for k in 1..=steps {
            let a = step(&mut newborn, k, [0.0, 0.0, 1.0], &vacuum(), with);
            let b = step(&mut reference, k, [0.0, 0.0, 1.0], &vacuum(), with);
            assert!(a.is_some(), "{at}: step {k}: stepped");
            assert_eq!(a, b, "{at}: step {k}");
            assert_eq!(newborn.pose, reference.pose, "{at}: step {k}");
            assert!(newborn.walker().waits, "{at}: step {k}: the wait stays");
        }
    }
}

/// ★ G-FINAL 6, THE RUN'S ORDER (PH22; the step 1 plan's §3.26, written after G-FINAL 5's first run and before this
/// test's run). A walker born at login on the home planet's floor: 60 steps in a realm with no field and no ground, then
/// 60 steps with the field and no ground — at each step its push and its pose equal those of the same walker with no
/// wait, bit for bit, and its wait stays; then 120 steps over a ground that answers but is not final — no push, its pose
/// bit for bit; then the ground is final — at each of 120 more steps its push and its pose equal those of the same walker
/// with no wait from that instant, bit for bit, and its wait ends at the first of them. ★ After the track's decision "the
/// ground that comes" (§3.26, RULED AS BUILT BY PH24): this is the realm whose ground does not come; a body realm before
/// its charter or its first solve is G-FINAL 11's case.
#[test]
fn g_final_6_a_walker_born_before_its_realm_holds_ground_waits_for_the_final_ground() {
    let round = Round::PLAIN;
    let ground = Final {
        inner: &round,
        final_: std::sync::atomic::AtomicBool::new(false),
    };
    let start = DVec3::X * floor_at(&round, DVec3::X * HOME_LEVEL_M);
    let mut newborn = walker_at(
        start,
        Walker {
            waits: true,
            ..login()
        },
    );
    let mut reference = walker_at(start, login());
    // The realm before its body starts (no field, no ground), then with its field and no ground yet.
    for k in 1..=120_u64 {
        let ambient = if k <= 60 { vacuum() } else { home() };
        let a = step(&mut newborn, k, [0.0; 3], &ambient, None);
        let b = step(&mut reference, k, [0.0; 3], &ambient, None);
        assert_eq!(a, b, "no ground: step {k}");
        assert_eq!(newborn.pose, reference.pose, "no ground: step {k}");
        assert!(
            newborn.walker().waits,
            "no ground: step {k}: the wait stays"
        );
    }
    let drift = (at_of(&newborn) - start).length();
    // The realm's ground armed, not final.
    ground.set(false);
    let pose = newborn.pose;
    for k in 121..=240_u64 {
        assert_eq!(
            step(&mut newborn, k, [0.0; 3], &home(), Some(&ground)),
            None,
            "not final: step {k} waits"
        );
        assert_eq!(newborn.pose, pose, "not final: step {k}");
        assert!(newborn.walker().waits, "not final: step {k}");
    }
    // The ground final: the same walker with no wait from that instant.
    ground.set(true);
    let mut from_here = Dot {
        walker: Some(Walker {
            waits: false,
            ..newborn.walker()
        }),
        ..newborn
    };
    for k in 241..=360_u64 {
        let a = step(&mut newborn, k, [0.0; 3], &home(), Some(&ground));
        let b = step(&mut from_here, k, [0.0; 3], &home(), Some(&ground));
        assert!(a.is_some(), "final: step {k}: stepped");
        assert_eq!(a, b, "final: step {k}");
        assert_eq!(newborn.pose, from_here.pose, "final: step {k}");
        assert!(!newborn.walker().waits, "final: step {k}: the wait ended");
    }
    let off = at_of(&newborn).length() - floor_at(&round, at_of(&newborn));
    println!(
        "G-FINAL 6: {drift:.3e} m off its birth place after 120 steps with no ground; held 120 steps; then {off:+.3e} m \
         over its floor after 120 steps on final ground, bit for bit"
    );
}

/// ★ G-FINAL 11, THE WALKER WHERE THE GROUND COMES (the track's decision after PH22; §3.26, written before the run). A
/// walker born at login on the home planet's floor, its realm's ground coming and not here: 60 steps with the told turn and
/// no field, then 60 steps with the field — no push, its pose bit for bit, its wait stays. Then the ground answers (it no
/// longer comes), not final, 60 steps: the same. Then final: at each of 120 more steps its push and its pose equal those of
/// the same walker with no wait from that instant, bit for bit, and its wait ends at the first. An arriving walker, in the
/// same realm with no ground: stepped bit for bit as in a realm whose ground does not come. ★ ADDED under PH30 (the step 1
/// plan's §3.28, written after its run and before this clause's run): the suit's switch stays unset while the ground comes
/// and while it is not final, and the first step on final ground sets it off (the walker stands on its floor) — so a
/// player who logs in on the home planet starts with the switch off, and `Space` jumps.
#[test]
fn g_final_11_a_walker_born_at_login_waits_while_its_realms_ground_comes() {
    let round = Round::PLAIN;
    let ground = Final {
        inner: &round,
        final_: std::sync::atomic::AtomicBool::new(false),
    };
    let start = DVec3::X * floor_at(&round, DVec3::X * HOME_LEVEL_M);
    let born = Walker {
        waits: true,
        ..login()
    };
    let mut newborn = walker_at(start, born);
    let pose = newborn.pose;
    // Before the charter: the told turn alone (`start_body` states the field and the level).
    let no_field = Ambient {
        field: None,
        level_m: None,
        ..home()
    };
    for k in 1..=120_u64 {
        let ambient = if k <= 60 { no_field.clone() } else { home() };
        assert_eq!(
            step_in(&mut newborn, k, [0.0; 3], &ambient, None, true),
            None,
            "coming: step {k} waits"
        );
        assert_eq!(newborn.pose, pose, "coming: step {k}");
        assert!(newborn.walker().waits, "coming: step {k}: the wait stays");
        assert_eq!(
            newborn.walker().suit.and_then(|s| s.engaged),
            None,
            "coming: step {k}: the switch unset"
        );
    }
    ground.set(false);
    for k in 121..=180_u64 {
        assert_eq!(
            step_in(&mut newborn, k, [0.0; 3], &home(), Some(&ground), false),
            None,
            "not final: step {k} waits"
        );
        assert_eq!(newborn.pose, pose, "not final: step {k}");
        assert!(newborn.walker().waits, "not final: step {k}");
        assert_eq!(
            newborn.walker().suit.and_then(|s| s.engaged),
            None,
            "not final: step {k}: the switch unset"
        );
    }
    ground.set(true);
    let mut from_here = Dot {
        walker: Some(Walker {
            waits: false,
            ..newborn.walker()
        }),
        ..newborn
    };
    for k in 181..=300_u64 {
        let a = step_in(&mut newborn, k, [0.0; 3], &home(), Some(&ground), false);
        let b = step_in(&mut from_here, k, [0.0; 3], &home(), Some(&ground), false);
        if k == 181 {
            assert_eq!(
                newborn.walker().suit.and_then(|s| s.engaged),
                Some(false),
                "final: the first step on its floor sets the switch off"
            );
        }
        assert!(a.is_some(), "final: step {k}: stepped");
        assert_eq!(a, b, "final: step {k}");
        assert_eq!(newborn.pose, from_here.pose, "final: step {k}");
        assert!(!newborn.walker().waits, "final: step {k}: the wait ended");
    }
    let off = at_of(&newborn).length() - floor_at(&round, at_of(&newborn));
    // The arrival: no wait, as where no ground comes.
    let over = DVec3::X * (start.length() + 3.0);
    let (mut arrived, mut reference) = (walker_at(over, born), walker_at(over, born));
    for dot in [&mut arrived, &mut reference] {
        let pose = dot.pose;
        dot.adopt_pose(pose);
    }
    for k in 1..=60_u64 {
        let a = step_in(&mut arrived, k, [0.0; 3], &home(), None, true);
        let b = step_in(&mut reference, k, [0.0; 3], &home(), None, false);
        assert!(a.is_some(), "the arrival: step {k}: stepped");
        assert_eq!(a, b, "the arrival: step {k}");
        assert_eq!(arrived.pose, reference.pose, "the arrival: step {k}");
    }
    println!(
        "G-FINAL 11: held its place 180 steps while its ground came and was not final; then {off:+.3e} m over its floor \
         after 120 steps on final ground, bit for bit; the arrival stepped bit for bit"
    );
}

/// ★ G-FINAL 4, THE ARRIVAL (PH22; §3.26). A walker that arrives (`Dot::adopt_pose`) over ground that is not final is
/// stepped as today: its wait ends with the arrival, and its pose equals a walker that never waited on final ground,
/// bit for bit, for 120 steps.
#[test]
fn g_final_4_an_arriving_walker_does_not_wait_for_its_final_ground() {
    let round = Round::PLAIN;
    let ground = Final {
        inner: &round,
        final_: std::sync::atomic::AtomicBool::new(false),
    };
    let start = DVec3::X * (floor_at(&round, DVec3::X * HOME_LEVEL_M) + 3.0);
    let mut arrived = walker_at(
        start,
        Walker {
            waits: true,
            ..login()
        },
    );
    let pose = arrived.pose;
    arrived.adopt_pose(pose);
    assert!(!arrived.walker().waits, "an arrival never waits");
    let mut reference = walker_at(start, login());
    reference.adopt_pose(pose);
    for k in 1..=120_u64 {
        let a = step(&mut arrived, k, [0.0; 3], &home(), Some(&ground));
        let b = step(&mut reference, k, [0.0; 3], &home(), Some(&round));
        assert!(a.is_some(), "step {k}: stepped");
        assert_eq!(a, b, "step {k}");
        assert_eq!(arrived.pose, reference.pose, "step {k}");
    }
}

mod facing;
/// ★ F4's GATES AT ONE SHARD (ruling PH50): G-ONE-BODY (the step 1 plan's §3.77 items 6 and 10).
mod one_body;
/// ★ S1.9 PART 3's REACH GATES: G-REACH-BOUND and G-REACH-STATED (the step 1 plan's §3.48 gates 2 and 3).
mod reach;
mod seam;
mod slope;

/// ★ THE COST OF A WALKER'S STEP, A READING (the cure of S1.6's downhill defect; the step 1 plan's §3.25 item 5; NOT A
/// GATE; a release build on this Mac): the median of five runs of 2 000 walker steps at the walk, on the plain and on a
/// 30 % slope, a step's time each.
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_a_walker_step -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn reading_the_cost_of_a_walker_step() {
    let ahead = kinematics::orient_in_frame(DVec3::X, 0.0, 0.0) * DVec3::NEG_Z;
    let grounds: [(&str, Box<dyn Ground>); 2] = [
        ("the plain", Box::new(Round::PLAIN)),
        ("a 30 % slope", Box::new(Slope { ahead, grade: 0.3 })),
    ];
    let ambient = home();
    for (name, ground) in grounds {
        let mut runs = Vec::new();
        for _ in 0..5 {
            let start = DVec3::X * floor_at(&*ground, DVec3::X * HOME_LEVEL_M);
            let mut dot = walker_at(start, login());
            let t0 = std::time::Instant::now();
            for k in 1..=2_000_u64 {
                step(&mut dot, k, [1.0, 0.0, 0.0], &ambient, Some(&*ground));
            }
            runs.push(t0.elapsed().as_secs_f64() * 1.0e6 / 2_000.0);
        }
        runs.sort_by(f64::total_cmp);
        println!(
            "WALKER COST READING: {name}: a step {:.3} µs (the median of five runs: {runs:.3?})",
            runs[2]
        );
    }
}

/// One login walker of G-SWITCH-EARLY (§3.52 gate 3) at `at`: its first input notes the switch key's parity, then
/// `presses` presses before its first step; one step with a still stick. The switch and whether the suit fired.
fn early_switch(at: DVec3, presses: u32) -> (Option<bool>, bool) {
    let mut dot = walker_at(at, login());
    let mut bit = false;
    dot.walker_mut().read_switch(bit);
    for _ in 0..presses {
        bit = !bit;
        dot.walker_mut().read_switch(bit);
    }
    step(&mut dot, 1, [0.0; 3], &home(), Some(&Round::PLAIN)).expect("the walker steps");
    let walker = dot.walker();
    (walker.suit.and_then(|s| s.engaged), walker.fires)
}

/// ★ G-SWITCH-EARLY (S1.9 part 3, PH30's rider (i); the step 1 plan's §3.52 gate 3, every tolerance written before the
/// run). A walker with the login records born 10 m over the plain, its switch not set: its first input notes the parity,
/// then one press before its first step. After that step its switch is off (the contact set it on, the press turned it
/// once) and its suit did not fire. With two presses it is on and the suit fired. (b) Born on the floor with one press,
/// the switch is on after its first step (the contact set it off). Exact.
#[test]
fn g_switch_early_a_press_before_the_suits_first_step_turns_the_switch_it_sets() {
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let air = floor + DVec3::X * 10.0;
    assert_eq!(
        early_switch(air, 1),
        (Some(false), false),
        "born in the air with one press: off, and the suit does not fire"
    );
    assert_eq!(
        early_switch(air, 2),
        (Some(true), true),
        "two presses cancel: on, and the suit fires"
    );
    assert_eq!(
        early_switch(floor, 1),
        (Some(true), false),
        "(b) born on the floor with one press: on"
    );
}

/// The clock and the told turn at tick `t` on a rig.
fn at_tick(rig: &mut Rig, t: u64) {
    {
        let mut clock = rig.world.resource_mut::<ClockSample>();
        clock.universe_tick = UniverseTick(t);
        clock.local_tick = TickId(t - 90);
    }
    rig.world.resource_mut::<ToldPlacement>().0 = Some(HeldRow {
        placement: FramePlacement {
            angular_velocity: home_turn(),
            ..FramePlacement::identity()
        },
        parent_fence: Fence(1),
        at: UniverseTick(t),
    });
}

/// A rig of `kind` that holds the home planet's field, its level and the plain ground, at the game's tick.
fn home_rig(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            login_suit: EVA_SUIT,
            tick_dt_s: GAME_DT,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    rig.world.insert_resource(RealmField(Some(home_field())));
    rig.world.insert_resource(RealmLevel(Some(HOME_LEVEL_M)));
    rig.world
        .insert_resource(GroundSource(Some(Box::new(Round::PLAIN))));
    rig
}

/// A walker's readings at a tick, as bits: the place's cell and offset, the velocity, the facing, the up, the look's two
/// angles, the switch and whether the suit fired.
type Reading = (
    I64Vec3,
    [u64; 3],
    [u64; 3],
    [u64; 4],
    [u64; 3],
    [u64; 2],
    Option<bool>,
    bool,
);

fn reading(dot: &Dot) -> Reading {
    let walker = dot.walker();
    (
        dot.pose.pos.cell(),
        dot.pose.pos.offset().to_array().map(f64::to_bits),
        dot.pose.vel.to_array().map(f64::to_bits),
        dot.pose.orient.to_array().map(f64::to_bits),
        dot.up.to_array().map(f64::to_bits),
        [dot.yaw.to_bits(), dot.pitch.to_bits()],
        walker.suit.and_then(|s| s.engaged),
        walker.fires,
    )
}

/// Gate 1 through the real path on a shard of `kind` (§3.52 gate 4): the slot opens, the head flips, the crossing lands a
/// walker with its switch on 10 m over the plain at `+X` facing `crossed` at tick 100, an input turns the look by `look`
/// (the parity as the records'), the promote flips it, and the walker system steps it. The readings at ticks 101–103.
fn promote_through_the_slot(kind: NodeKind, crossed: DQuat, look: [f32; 2]) -> Vec<Reading> {
    use vd_core::controls::{SUIT_SWITCH_INDEX, mask_of};
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let mut rig = home_rig(kind);
    at_tick(&mut rig, 100);
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    let pose = StampedPose {
        orient: crossed,
        ..StampedPose::at_rest(config().frame, floor + DVec3::X * 10.0, UniverseTick(100))
    };
    let records = vd_core::occupant::Records {
        body: HUMAN_BODY,
        suit: Some(Suit {
            rating: EVA_SUIT,
            engaged: Some(true),
        }),
        switch_seen: Some(true),
    };
    let _ = rig.tick(vec![crossing_msg_with(
        TransferId(7),
        Fence(2),
        pose,
        records.blob(SUBJECT),
    )]);
    let _ = rig.tick(vec![input_msg_bits(
        6,
        Fence(1),
        [0.0; 3],
        look,
        mask_of(SUIT_SWITCH_INDEX),
    )]);
    let _ = rig.tick(vec![promote_msg(Fence(2), NodeId(99))]);
    (101..=103)
        .map(|t| {
            at_tick(&mut rig, t);
            let _ = rig.tick(vec![]);
            reading(&rig.world.resource::<Dots>().0[&SESSION])
        })
        .collect()
}

/// Gate 3 through the walker system on a shard of `kind` (§3.52 gate 4): a player logs in 10 m over the plain at `+X`;
/// in its first tick its first input notes the parity and `presses` more inputs press the switch key before the step; a
/// still stick for 20 more ticks. The readings at each tick.
fn early_press_through_the_system(kind: NodeKind, presses: u64) -> Vec<Reading> {
    use vd_core::controls::{SUIT_SWITCH_INDEX, mask_of};
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let start = floor + DVec3::X * 10.0;
    let mut rig = home_rig(kind);
    let mut spawn = StampedPose::at_rest(config().frame, start, UniverseTick(100));
    spawn.orient = kinematics::orient_in_frame(start.normalize(), 0.0, 0.0);
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(spawn));
    let _ = rig.confirm_entity_grant(SESSION);
    let bits = |press: u64| {
        if press % 2 == 1 {
            mask_of(SUIT_SWITCH_INDEX)
        } else {
            0
        }
    };
    let mut readings = Vec::new();
    for i in 0..21_u64 {
        at_tick(&mut rig, 100 + i);
        let inputs = if i == 0 {
            (0..=presses)
                .map(|press| input_msg_bits(press + 1, Fence(1), [0.0; 3], [0.0, 0.0], bits(press)))
                .collect()
        } else {
            vec![input_msg_bits(
                presses + 1 + i,
                Fence(1),
                [0.0; 3],
                [0.0, 0.0],
                bits(presses),
            )]
        };
        let _ = rig.tick(inputs);
        readings.push(reading(&rig.world.resource::<Dots>().0[&SESSION]));
    }
    readings
}

/// ★ G-IDENTICAL FOR THE RIDERS (HR4; S1.9 part 3; the step 1 plan's §3.52 gate 4, ADDED and written before its run):
/// gate 1 through the real slot, landing, promote and step, and gate 3 through the walker system, on a star system's
/// shard and on a planet's shard: the same readings at every tick, bit for bit. Gate 3's first tick reads as the gate
/// states it: one press, the switch off and no fire; two presses, on and fired.
#[test]
fn g_identical_the_riders_give_the_same_bits_on_a_star_systems_shard_and_a_planets_shard() {
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let at = floor + DVec3::X * 10.0;
    let level_up = at.normalize();
    let crossed = kinematics::orient_in_frame(
        DQuat::from_axis_angle(DVec3::Z, 30.0_f64.to_radians()) * level_up,
        2.5,
        0.0,
    );
    let look = [10.0_f32.to_radians(), 5.0_f32.to_radians()];
    assert_eq!(
        promote_through_the_slot(system_kind(), crossed, look),
        promote_through_the_slot(planet_kind(), crossed, look),
        "gate 1 through the slot"
    );
    let (one, two) = (
        early_press_through_the_system(system_kind(), 1),
        early_press_through_the_system(system_kind(), 2),
    );
    assert_eq!(
        ((one[0].6, one[0].7), (two[0].6, two[0].7)),
        ((Some(false), false), (Some(true), true)),
        "gate 3's first tick through the system"
    );
    assert_eq!(
        one,
        early_press_through_the_system(planet_kind(), 1),
        "gate 3, one press"
    );
    assert_eq!(
        two,
        early_press_through_the_system(planet_kind(), 2),
        "gate 3, two presses"
    );
}
