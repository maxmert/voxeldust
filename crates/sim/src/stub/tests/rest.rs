//! ★ REST BY LAW (S1.5; rulings PH-Q3, PH-Q11; `docs/investigation/2026-12-12/physics_step1_plan.md` §3.23): G-REST items
//! 1, 2 and 5 and G-SCALE through the realm's own two passes — the stand, then the placement writer — on the home
//! planet's realm as its composition root composes it. Each fixture and each tolerance was written before the run.

use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::drive::{Ambient, FrameTurn, Place, RealmField, RealmLevel};
use crate::stub::stand::{
    BodyFloor, Ground, GroundSource, STAND_CLEARANCE_M, Standing, stand_on_ground,
};
use bevy_ecs::schedule::Schedule;
use bevy_ecs::system::{Res, ResMut};
use std::sync::{Arc, Mutex};
use vd_core::ids::EntityId;
use vd_core::law::{BYERLEE_FRICTION_LOW_STRESS, CONTACT_SLOP_M, ContactFloor};

const PLANET: RealmId = RealmId::Planet(9);
/// Hull 15, with its bound (half extents 6, 3, 20 m) in the realm's own axes.
const HULL: RealmId = RealmId::Ship(EntityId(15));
const HULL_HALF: DVec3 = DVec3::new(6.0, 3.0, 20.0);

/// The home planet's `G·M` word, m³/s² (ruling PH15), its day, s, and its level (its datum and its sea), m — the words
/// the bins pin (`crates/bins/tests/one_law_field.rs`).
const HOME_GM_WORD: u64 = 398_512_734_331_776;
const HOME_DAY_S: f64 = 259_597.0;
const HOME_LEVEL_M: f64 = 6_341_670.037 + 3_660.0;
/// The game's tick, s.
const GAME_DT: f64 = 0.02;

fn home_gm() -> f64 {
    vd_core::law::gm_of_word(HOME_GM_WORD)
}

fn home_turn() -> DVec3 {
    DVec3::new(0.0, 0.0, std::f64::consts::TAU / HOME_DAY_S)
}

/// The home planet's field as its composition root composes it: the point mass of its `G·M` word at its centre.
fn home_field() -> vd_core::law::FieldFn {
    let gm = home_gm();
    vd_core::law::FieldFn(Arc::new(move |at, _| vd_core::law::point_mass_pull(gm, at)))
}

/// The ambient the placement writer composes from the realm's field, its told turn and its level.
fn home_ambient() -> Ambient {
    Ambient {
        field: Some(home_field()),
        turn: Some(home_turn()),
        level_m: Some(HOME_LEVEL_M),
        density_kgpm3: 0.0,
        now_s: 0.0,
    }
}

/// How far a box in the realm's own axes reaches below its centre along `up`.
fn support(up: DVec3) -> f64 {
    up.x.abs() * HULL_HALF.x + up.y.abs() * HULL_HALF.y + up.z.abs() * HULL_HALF.z
}

/// The floor of a hull's centre over the level's sphere along `up`: the level, its support and the clearance.
fn floor_along(up: DVec3) -> f64 {
    HOME_LEVEL_M + support(up) + STAND_CLEARANCE_M
}

/// `n` directions spread over the sphere (a Fibonacci lattice; no direction at a pole).
fn spread(n: usize) -> Vec<DVec3> {
    (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
            let ring = (1.0 - z * z).sqrt();
            let phi = i as f64 * 2.399_963_229_728_653;
            DVec3::new(ring * phi.cos(), ring * phi.sin(), z)
        })
        .collect()
}

/// The test's ground: the level's sphere, its patches the stand rig's five, each patch dropped by a stated depth.
#[derive(Default)]
struct Ball {
    dropped: Mutex<BTreeMap<u64, f64>>,
    changed: Mutex<Vec<u64>>,
}

impl Ball {
    fn patch(dir: DVec3) -> u64 {
        if dir.x > 0.5 {
            1
        } else if dir.y > 0.5 {
            2
        } else if dir.z > 0.5 {
            3
        } else if dir.z < -0.5 {
            4
        } else {
            0
        }
    }

    fn drop_patch(&self, patch: u64, by: f64) {
        *self
            .dropped
            .lock()
            .expect("the ground's lock")
            .entry(patch)
            .or_default() += by;
        self.changed.lock().expect("the ground's lock").push(patch);
    }
}

struct Shared(Arc<Ball>);

impl Ground for Shared {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let dropped = self.0.dropped.lock().expect("the ground's lock");
        Some(HOME_LEVEL_M - dropped.get(&Ball::patch(dir)).copied().unwrap_or(0.0))
    }
    fn patches(&self, dir: DVec3) -> Vec<u64> {
        vec![Ball::patch(dir)]
    }
    fn changed(&self) -> Vec<u64> {
        std::mem::take(&mut *self.0.changed.lock().expect("the ground's lock"))
    }
    fn keep(&self, _: &[u64]) {}
}

/// ★ THE LAW'S PASS ALONE (G-SCALE's timed scope): the same function the placement writer runs first, with no book.
fn law_pass(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    mut regions: ResMut<RealmRegions>,
    mut driven: ResMut<MovingChildren>,
    mut standing: ResMut<Standing>,
    (field, turn, level, ground): (
        Res<RealmField>,
        Res<FrameTurn>,
        Res<RealmLevel>,
        Res<GroundSource>,
    ),
) {
    crate::stub::placement::step_children(
        &config,
        &clock,
        &mut regions,
        &mut driven,
        &mut standing,
        (&field, &turn, &level, &ground),
    );
}

/// The home planet's realm with its hulls, and its passes.
struct Rig {
    world: World,
    stand: Schedule,
    writer: Schedule,
    pass: Schedule,
    ball: Arc<Ball>,
}

impl Rig {
    /// The home planet's realm: the point mass of its `G·M` word, its told turn about z, its level, a ground that is the
    /// level's sphere and the game's tick; each hull berthed with its centre at its place, in the realm's own axes.
    fn home(hulls: &[(RealmId, DVec3)]) -> Rig {
        let ball = Arc::new(Ball::default());
        let faced: Vec<_> = hulls
            .iter()
            .map(|&(hull, at)| (hull, at, DQuat::IDENTITY))
            .collect();
        Rig::home_on(&faced, Box::new(Shared(Arc::clone(&ball))), ball)
    }

    /// The home planet's realm on `ground`, each hull berthed with its centre at its place and its own facing (the cure of
    /// S1.6's downhill defect: the hulls on a slope).
    fn home_on(hulls: &[(RealmId, DVec3, DQuat)], ground: Box<dyn Ground>, ball: Arc<Ball>) -> Rig {
        let mut forest = vec![region(PLANET, None, DVec3::ZERO, 2.0 * HOME_LEVEL_M)];
        forest.extend(
            hulls
                .iter()
                .map(|&(hull, at, _)| region_box(hull, Some(PLANET), at, HULL_HALF)),
        );
        let facings: BTreeMap<RealmId, DQuat> = hulls
            .iter()
            .map(|&(hull, _, facing)| (hull, facing))
            .collect();
        let mut world = World::new();
        world.insert_resource(StubConfig {
            tick_dt_s: GAME_DT,
            ..config()
        });
        world.insert_resource(ClockSample::default());
        world.insert_resource(
            RealmRegions::new(forest)
                .with_berthed_facings(facings)
                .with_own_realm(PLANET),
        );
        world.insert_resource(Placements::default());
        world.insert_resource(MovingChildren::default());
        world.insert_resource(RealmField(Some(home_field())));
        world.insert_resource(FrameTurn(Some(home_turn())));
        world.insert_resource(RealmLevel(Some(HOME_LEVEL_M)));
        world.insert_resource(GroundSource(Some(ground)));
        world.insert_resource(Standing::default());
        let (mut stand, mut writer, mut pass) = (
            Schedule::default(),
            Schedule::default(),
            Schedule::default(),
        );
        stand.add_systems(stand_on_ground);
        writer.add_systems(author_placements);
        pass.add_systems(law_pass);
        Rig {
            world,
            stand,
            writer,
            pass,
            ball,
        }
    }

    /// The stand's pass at universe tick `at`.
    fn stand_at(&mut self, at: u64) {
        self.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(at);
        self.stand.run(&mut self.world);
    }

    /// One whole tick: the stand, then the placement writer (the law's pass and the books).
    fn tick(&mut self, at: u64) {
        self.stand_at(at);
        self.writer.run(&mut self.world);
    }

    fn book(&self) -> &MovingChildren {
        self.world.resource::<MovingChildren>()
    }

    fn motion(&self, child: RealmId) -> AuthoredMotion {
        self.book().motion_of(child).expect("a motion")
    }

    /// The child's rest clock, while it is awake.
    fn slow_steps(&self, child: RealmId) -> Option<u32> {
        self.book()
            .integrator_book()
            .0
            .get(&child)
            .map(|held| held.slow_steps)
    }

    fn stepped(&self) -> u64 {
        self.book().integrator_book().stepped_last()
    }

    /// Where the realm stands a parked child before any tick: its berth, metres from the realm's centre.
    fn berth(&self, child: RealmId) -> DVec3 {
        let (stood, tier) = self.world.resource::<RealmRegions>().stood_place(child);
        stood.delta_m(vd_core::pose::LatticePos::ORIGIN, tier)
    }

    /// ★ THE FENCE-POST (PH-Q11): from tick `from` on, the child passes `N` steps in a row and rests at the end of the
    /// N-th. The ticks are counted from the first passing step of the run that rests it (read off its count, so a run
    /// that began before `from` is counted whole); the rest tick is returned. Once the run is found, each step's count is
    /// checked to be one more than the last, and it rests at N.
    fn rests_after_n_passing_steps(&mut self, child: RealmId, from: u64, limit: u64) -> u64 {
        let need = vd_core::law::rest_steps(GAME_DT);
        let mut first_pass = None;
        for now in from..from + limit {
            self.tick(now);
            if self.book().rests(child) {
                let first = first_pass.expect("it passed before it rested");
                assert_eq!(now - first + 1, u64::from(need), "the N-th passing step");
                return now;
            }
            let count = self.slow_steps(child).expect("awake");
            match first_pass {
                None if count >= 1 => first_pass = Some(now + 1 - u64::from(count)),
                None => {}
                Some(first) => assert_eq!(u64::from(count), now - first + 1, "tick {now}"),
            }
        }
        panic!("{child:?} never rested")
    }
}

/// The radial height and radial speed of a motion.
fn radial(m: &AuthoredMotion) -> (f64, f64) {
    let (p, v) = (m.metres(), m.vel_mps());
    (p.length(), v.dot(p) / p.length())
}

/// ★ G-REST ITEMS 1 AND 2 (S1.5; the plan §3.23, written before the run). Hull 15 berthed 200 m over its floor on the home
/// planet's level, at the equator and at 45°, nobody driving it.
///
/// 1. It falls by the law. The known answer is `t = arcosh(1/(1 − γh/g₀))/√γ` from the pinned words; the formula's own
///    error is +0.014 µs at the equator and −0.053 µs at 45° (a model against RK4 at 1 ms). The book redoes the landing
///    step as the floor step, so the time is read at the law's level: from the last state over the floor, one split step
///    with no contact and the crossing of `r_f` on the Hermite cubic, counted from the start of the hull's first step.
///    **Tolerance 1 µs.** Then it rests at the end of its N-th passing step on its floor (N = 50 at 0.02 s).
/// 2. At rest, 10 000 ticks more: its record (place, velocity, facing, spin) stays the same, bit for bit, at every tick,
///    and the law steps **0** bodies at every tick (exact).
#[test]
fn g_rest_a_hull_falls_by_the_known_answer_rests_on_its_floor_and_costs_nothing_at_rest() {
    let ambient = home_ambient();
    for lat_deg in [0.0_f64, 45.0] {
        let lat = lat_deg.to_radians();
        let up = DVec3::new(lat.cos(), 0.0, lat.sin());
        let r_f = floor_along(up);
        let mut rig = Rig::home(&[(HULL, up * (r_f + 200.0))]);
        // The known answer, from the pinned words alone.
        let (gm, om, r0, s) = (
            home_gm(),
            std::f64::consts::TAU / HOME_DAY_S,
            HOME_LEVEL_M,
            lat.sin(),
        );
        let g0 = gm / (r_f * r_f) - om * om * r_f * (1.0 - s * s)
            + om * om * r0.powi(5) * 0.5 * (3.0 * s * s - 1.0) / r_f.powi(4);
        let gamma = 2.0 * gm / r_f.powi(3);
        let h = rig.berth(HULL).length() - r_f;
        let known = (1.0 / (1.0 - gamma * h / g0)).acosh() / gamma.sqrt();
        // The fall: the stand enters it at its berth at the first statement, and the writer steps it from that tick.
        let first = 1_000_u64;
        let mut over = None;
        let mut landed = None;
        for now in first..first + 2_000 {
            rig.tick(now);
            assert!(rig.book().moves(HULL), "awake while it falls");
            let m = rig.motion(HULL);
            if m.metres().length() <= r_f + CONTACT_SLOP_M {
                landed = Some(now);
                break;
            }
            over = Some((now, m));
        }
        let landed = landed.expect("the hull landed");
        let (last, m0) = over.expect("a state over the floor");
        assert_eq!(landed, last + 1);
        // The landing step again, with no contact: the law's own split step from the last state over the floor.
        let instants = (
            vd_core::kinematics::secs_since_epoch(last, 1.0 / GAME_DT),
            vd_core::kinematics::secs_since_epoch(landed, 1.0 / GAME_DT),
        );
        let m1 = crate::stub::drive::advance_driven_between(
            &m0,
            [0; 3],
            [0; 3],
            None,
            &ambient,
            &Place::OPEN,
            instants,
            GAME_DT,
        );
        let ((ra, ua), (rb, ub)) = (radial(&m0), radial(&m1));
        assert!((ra > r_f) & (rb < r_f), "the free step crosses the floor");
        let hermite = |f: f64| {
            let (f2, f3) = (f * f, f * f * f);
            (2.0 * f3 - 3.0 * f2 + 1.0) * ra
                + (f3 - 2.0 * f2 + f) * GAME_DT * ua
                + (-2.0 * f3 + 3.0 * f2) * rb
                + (f3 - f2) * GAME_DT * ub
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..200 {
            let f = 0.5 * (lo + hi);
            if hermite(f) > r_f {
                lo = f;
            } else {
                hi = f;
            }
        }
        // Counted from the start of the hull's first step (the step that ends at `first`).
        let fell = (last - (first - 1)) as f64 * GAME_DT + 0.5 * (lo + hi) * GAME_DT;
        let error_us = (fell - known) * 1.0e6;
        println!(
            "G-REST item 1 at {lat_deg}°: h {h:.6} m, the law {fell:.9} s, the known answer {known:.9} s, \
             {error_us:+.4} µs"
        );
        assert!(error_us.abs() <= 1.0, "{error_us} µs at {lat_deg}°");
        // ★ IT RESTS at the end of its N-th passing step, on its floor, with nought speed and nought spin.
        let rested = rig.rests_after_n_passing_steps(HULL, landed + 1, 500);
        let at_rest = rig.motion(HULL);
        let record = at_rest.motion_record(0);
        assert_eq!(record.velocity, [0; 3]);
        assert_eq!(record.spin, [0; 3]);
        let off_floor = at_rest.metres().length() - r_f;
        assert!(
            off_floor.abs() <= CONTACT_SLOP_M,
            "{off_floor} m off its floor"
        );
        println!(
            "G-REST item 1 at {lat_deg}°: landed at tick {landed}, rested at tick {rested} \
             ({} ticks later), {off_floor:+.3e} m off its floor",
            rested - landed
        );
        // ★ ITEM 2: 10 000 ticks more at rest — the record bit for bit, and no body stepped.
        for now in rested + 1..=rested + 10_000 {
            rig.tick(now);
            assert!(rig.book().rests(HULL), "tick {now}");
            assert_eq!(rig.motion(HULL).motion_record(0), record, "tick {now}");
            assert_eq!(rig.stepped(), 0, "tick {now}");
        }
    }
}

/// ★ G-REST ITEM 5 (S1.5; the plan §3.23, written before the run). Hull 15 at rest on patch 1 of the test ground at the
/// equator; the patch drops 2 m at tick k.
/// - At the end of the stand's pass at tick k, the hull is not at rest (exact).
/// - The ramp carries it to its new floor in 0.5 s: at the ramp's end its place is within 1 µm of its new floor.
/// - It rests again N passing steps later.
#[test]
fn g_rest_the_ground_drops_under_a_resting_hull_the_ramp_carries_it_and_it_rests_again() {
    let r_f = floor_along(DVec3::X);
    // Its belly a metre in the ground: the first statement stands it at once on its floor and enters it awake.
    let mut rig = Rig::home(&[(HULL, DVec3::X * (r_f - 1.0))]);
    rig.tick(1_000);
    assert!(rig.book().moves(HULL));
    let stood = rig.motion(HULL).metres().length();
    assert!((stood - r_f).abs() <= 1.0e-6, "stood {stood} against {r_f}");
    let rested = rig.rests_after_n_passing_steps(HULL, 1_001, 500);
    // The patch under it drops 2 m.
    let k = rested + 10;
    for now in rested + 1..k {
        rig.tick(now);
    }
    rig.ball.drop_patch(1, 2.0);
    rig.stand_at(k);
    assert!(
        !rig.book().rests(HULL),
        "awake at the end of the stand's pass at tick k"
    );
    assert!(rig.book().carried(HULL), "its ground carries it");
    rig.writer.run(&mut rig.world);
    let ramp_ticks = (crate::stub::stand::STAND_RAMP_S / GAME_DT).round() as u64;
    let mut landed = None;
    for now in k + 1..k + 2 * ramp_ticks {
        rig.stand_at(now);
        if !rig.book().carried(HULL) {
            landed = Some(now);
            break;
        }
        rig.writer.run(&mut rig.world);
    }
    let landed = landed.expect("the ramp landed");
    assert_eq!(landed - k, ramp_ticks, "the ramp's 0.5 s");
    let off = rig.motion(HULL).metres().length() - (r_f - 2.0);
    println!(
        "G-REST item 5: the ramp landed {} ticks after the drop, {off:+.3e} m off its new floor",
        landed - k
    );
    assert!(off.abs() <= 1.0e-6, "{off} m off its new floor");
    // The writer's pass at the ramp's end is the first step the law holds it on its new floor.
    rig.writer.run(&mut rig.world);
    let first = rig.slow_steps(HULL).expect("awake");
    assert_eq!(first, 1, "the first step on its new floor passes");
    let again = rig.rests_after_n_passing_steps(HULL, landed + 1, 500);
    let need = u64::from(vd_core::law::rest_steps(GAME_DT));
    assert_eq!(
        again - landed + 1,
        need,
        "it rests again N passing steps later"
    );
}

/// ★ ONE LANE AT EACH TICK (S1.5): the window lane's two lanes are chosen by one set, the orbit's movers and the awake
/// children (`RealmRegions::moving_children_of`); both window systems read it after the tick's inbound. A station's pad
/// parked on its floor is in it while the law holds it awake, and leaves it at the tick it rests; then its static row
/// stands at its rest place.
#[test]
fn a_pad_at_rest_leaves_the_movers_and_its_static_row_stands_where_it_rests() {
    const PAD: RealmId = RealmId::Station(5);
    let r_f = floor_along(DVec3::X);
    let mut rig = Rig::home(&[(PAD, DVec3::X * (r_f - 1.0))]);
    let movers = |rig: &Rig| {
        rig.world
            .resource::<RealmRegions>()
            .moving_children_of(PLANET, rig.book())
    };
    rig.tick(1_000);
    assert!(movers(&rig).contains(&PAD), "awake: a mover");
    let rested = rig.rests_after_n_passing_steps(PAD, 1_001, 500);
    assert!(
        !movers(&rig).contains(&PAD),
        "at rest at tick {rested}: static"
    );
    let place = rig.motion(PAD).place();
    let rows = rig
        .world
        .resource::<RealmRegions>()
        .static_rows_of(PLANET)
        .expect("the planet's static rows")
        .clone();
    let row = rows
        .iter()
        .find(|(f, _)| *f == frame_for_realm(PAD, None).expect("a frame"))
        .expect("the pad's row");
    let tier = rig
        .world
        .resource::<RealmRegions>()
        .own_frame(PLANET)
        .tier();
    let off = vd_core::pose::LatticePos::at(row.1.origin_cell, row.1.origin).delta_m(place, tier);
    assert!(
        off.length() <= 1.0e-6,
        "the row stands at its rest place: {off:?}"
    );
}

/// The hulls of G-SCALE: `n` of them, each berthed 5 m over its own floor at a direction spread over the planet.
fn many_hulls(n: usize, over_m: f64) -> Vec<(RealmId, DVec3)> {
    spread(n)
        .into_iter()
        .enumerate()
        .map(|(i, up)| {
            (
                RealmId::Ship(EntityId(1_000 + i as u128)),
                up * (floor_along(up) + over_m),
            )
        })
        .collect()
}

/// Every hull rests: ticks from `from` until the book moves no child; the tick after the last one rested.
fn settle_all(rig: &mut Rig, from: u64, limit: u64) -> u64 {
    for now in from..from + limit {
        rig.tick(now);
        if rig.book().is_empty() {
            return now + 1;
        }
    }
    panic!("not every hull rested")
}

/// ★ A PUSH ADMITTED AT `at` (S1.5): what the drive's admission writes into the book (`drive::on_child_drive`): the push,
/// its fence and instant, and the wake.
fn admit_push(rig: &mut Rig, child: RealmId, at: u64) {
    let mut driven = rig.world.resource_mut::<MovingChildren>();
    let book = driven.integrator_mut();
    let held = book.held_mut(child).expect("held");
    held.drive = ([0, 1_000_000, 0], [0; 3]);
    held.drive_at = (vd_core::fence::Fence(1), UniverseTick(at));
    book.wake(child);
}

/// ★ G-SCALE, THE STRUCTURAL PART (S1.5; the plan §3.23, exact). 600 and 2 400 hulls, each berthed over its own floor on
/// the test ground. After they rest, the law steps **0** bodies at every tick for 100 ticks. With k of them woken by a
/// push, it steps **k**.
#[test]
fn g_scale_hulls_at_rest_cost_the_law_nothing_and_a_push_costs_one_body() {
    for n in [600_usize, 2_400] {
        let hulls = many_hulls(n, 5.0);
        let mut rig = Rig::home(&hulls);
        let quiet = settle_all(&mut rig, 1_000, 1_000);
        for now in quiet..quiet + 100 {
            rig.tick(now);
            assert_eq!(rig.stepped(), 0, "{n} hulls at tick {now}");
        }
        // The pushes are admitted at tick k, in the inbound after that tick's pass; the law steps them from k + 1.
        let at = quiet + 100;
        rig.tick(at);
        assert_eq!(rig.stepped(), 0);
        let woken: Vec<RealmId> = hulls
            .iter()
            .step_by(n / 7)
            .take(7)
            .map(|&(h, _)| h)
            .collect();
        for &hull in &woken {
            admit_push(&mut rig, hull, at);
        }
        rig.tick(at + 1);
        println!(
            "G-SCALE: {n} hulls rested by tick {quiet}; {} woken, the law stepped {}",
            woken.len(),
            rig.stepped()
        );
        assert_eq!(rig.stepped(), woken.len() as u64, "{n} hulls");
    }
}

/// The median of a run's tick times, µs.
fn median_us(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// One timed run: 1 000 ticks of the stand and `pass` (the law's pass alone, or the whole writer), each tick's time.
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn timed(rig: &mut Rig, from: u64, whole_writer: bool) -> f64 {
    let mut times = Vec::with_capacity(1_000);
    for now in from..from + 1_000 {
        rig.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(now);
        let start = std::time::Instant::now();
        rig.stand.run(&mut rig.world);
        if whole_writer {
            rig.writer.run(&mut rig.world);
        } else {
            rig.pass.run(&mut rig.world);
        }
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
    }
    median_us(times)
}

/// ★ G-SCALE, THE TIMING PART (S1.5; the plan §3.23: a reading for the owner, a release build on this Mac). THE TIMED
/// SCOPE: the stand's system and the law's pass with its rest handling, never the books. Five runs of 1 000 ticks with no
/// hull give the noise (the spread of their medians), stated first; then 600 and 2 400 hulls at rest; then 600 hulls in
/// orbit, with their growth. The whole writer's time beside each, a second reading.
/// `cargo test --release -p vd-sim --lib g_scale_timing -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_scale_timing_the_law_and_the_stand_cost_nothing_for_hulls_at_rest() {
    let mut empty: Vec<f64> = Vec::new();
    let mut empty_writer: Vec<f64> = Vec::new();
    for _ in 0..5 {
        let mut rig = Rig::home(&[]);
        rig.tick(999);
        empty.push(timed(&mut rig, 1_000, false));
        empty_writer.push(timed(&mut rig, 2_000, true));
    }
    let lo = empty.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = empty.iter().copied().fold(0.0_f64, f64::max);
    let (noise, base) = (hi - lo, median_us(empty.clone()));
    println!("G-SCALE timing: no hull, the five medians {empty:.3?} µs; the noise {noise:.3} µs");
    println!("G-SCALE timing: no hull, the whole writer's medians {empty_writer:.3?} µs");
    for n in [600_usize, 2_400] {
        let mut rig = Rig::home(&many_hulls(n, 5.0));
        let quiet = settle_all(&mut rig, 1_000, 1_000);
        let pass = timed(&mut rig, quiet, false);
        let whole = timed(&mut rig, quiet + 1_000, true);
        println!(
            "G-SCALE timing: {n} hulls at rest, the stand and the law {pass:.3} µs ({:+.3} µs over no hull; within \
             the noise: {}), the whole writer {whole:.3} µs",
            pass - base,
            (pass - base).abs() <= noise
        );
    }
    // 600 hulls 400 km up, each on a circular orbit (prograde, in the turning frame): the law steps every one.
    let gm = home_gm();
    let orbit: Vec<(RealmId, DVec3)> = spread(600)
        .into_iter()
        .enumerate()
        .map(|(i, up)| {
            (
                RealmId::Ship(EntityId(5_000 + i as u128)),
                up * (HOME_LEVEL_M + 4.0e5),
            )
        })
        .collect();
    let mut rig = Rig::home(&orbit);
    rig.tick(999);
    {
        let mut driven = rig.world.resource_mut::<MovingChildren>();
        let book = driven.integrator_mut();
        for &(hull, at) in &orbit {
            // The inertial circular speed less the frame's own speed there (Ω × r points east).
            let east = DVec3::Z.cross(at).normalize();
            let speed = (gm / at.length()).sqrt() - home_turn().z * DVec3::Z.cross(at).length();
            let held = book.held_mut(hull).expect("entered");
            held.state = held.state.with_velocity(east * speed);
        }
    }
    let pass = timed(&mut rig, 1_000, false);
    println!(
        "G-SCALE timing: 600 hulls in orbit, the stand and the law {pass:.3} µs ({:.4} µs a hull over no hull); \
         the law stepped {}",
        (pass - base) / 600.0,
        rig.stepped()
    );
}

/// ★ THE CURE OF S1.6's DOWNHILL DEFECT, PART D: THE HULLS ON A SLOPE (the step 1 plan's §3.25 item 5; every tolerance
/// written before the build). A straight ramp through the equator's `+X`: it falls `grade` metres a metre along the
/// realm's `+Y`, so the turn's terms push nothing across a slide along it.
struct Ramp {
    grade: f64,
}

impl Ground for Ramp {
    fn grip(&self, _: DVec3) -> f64 {
        BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        Some(HOME_LEVEL_M - self.grade * dir.y * HOME_LEVEL_M)
    }
    fn patches(&self, _: DVec3) -> Vec<u64> {
        vec![0]
    }
    fn changed(&self) -> Vec<u64> {
        Vec::new()
    }
    fn keep(&self, _: &[u64]) {}
}

/// Hull 15 standing up along the equator's radial: its `+Y` the radial `+X`, its length along the ramp's contour.
fn upright() -> DQuat {
    vd_core::kinematics::frame_from_up(DVec3::X)
}

/// Hull 15's floor on `ramp` as the realm reads it for a parked child (`placement::place_of`).
fn hull_floor(ramp: &Ramp) -> BodyFloor<'_> {
    BodyFloor {
        ground: ramp,
        shape: vd_core::geometry::Boundary::Aabb { half: HULL_HALF },
        facing: Some(upright()),
        clearance_m: STAND_CLEARANCE_M,
        friction: true,
    }
}

/// The home planet's realm with hull 15 upright on a ramp of `grade`, its centre `over_m` over its floor at the equator.
fn on_ramp(grade: f64, over_m: f64) -> Rig {
    let ramp = Ramp { grade };
    let floor = hull_floor(&ramp)
        .floor_at(DVec3::X * HOME_LEVEL_M)
        .expect("held")
        .floor_m;
    Rig::home_on(
        &[(HULL, DVec3::X * (floor + over_m), upright())],
        Box::new(Ramp { grade }),
        Arc::new(Ball::default()),
    )
}

/// ★ G-REST-SLOPE (§3.25 item 5, written before the build; the build's reading of the gates). Hull 15 let go 1 cm over a
/// 50 % ramp rests as on the flat: at the end of its N-th passing step in a row (N = 50), on its floor within the slop.
/// On a 100 % ramp it never rests in 300 ticks, and it slides at `g·(sin θ − μ·cos θ)` from the field at its place
/// (1.049 m/s²), within 0.1 %.
#[test]
fn g_rest_slope_a_hull_rests_on_a_slope_it_can_hold_and_slides_on_one_it_cannot() {
    let first = 1_000_u64;
    for grade in [0.5_f64, 1.0] {
        let ramp = Ramp { grade };
        let floor = hull_floor(&ramp);
        let floor_m = |p: DVec3| floor.floor_at(p).expect("held").floor_m;
        let mut rig = on_ramp(grade, 0.01);
        let mut landed = None;
        for now in first..first + 100 {
            rig.tick(now);
            let at = rig.motion(HULL).metres();
            if at.length() <= floor_m(at) + CONTACT_SLOP_M {
                landed = Some(now);
                break;
            }
        }
        let landed = landed.expect("the hull lands");
        if grade < 1.0 {
            let rested = rig.rests_after_n_passing_steps(HULL, landed + 1, 500);
            let at = rig.motion(HULL).metres();
            let off_floor = at.length() - floor_m(at);
            let slid = (at - DVec3::X * at.length()).length();
            println!(
                "G-REST-SLOPE READING: 50 %: landed at tick {landed}, rested at tick {rested} ({} ticks later), \
                 {off_floor:+.3e} m off its floor, slid {slid:.4} m across the radial of its berth",
                rested - landed
            );
            assert!(
                off_floor.abs() <= CONTACT_SLOP_M,
                "{off_floor} m off its floor"
            );
            continue;
        }
        let mut speeds = Vec::new();
        for now in landed + 1..=landed + 300 {
            rig.tick(now);
            assert!(!rig.book().rests(HULL), "tick {now}: it never rests");
            speeds.push((now, rig.motion(HULL)));
        }
        let (a, b) = (&speeds[49].1, &speeds[99].1);
        let rate = (b.vel_mps().length() - a.vel_mps().length()) / (50.0 * GAME_DT);
        let (mid, vel) = (speeds[74].1.metres(), speeds[74].1.vel_mps());
        let n = vd_core::law::contact_at(&floor, mid).expect("held").up;
        let other =
            home_ambient().pull_at(mid) + vd_core::law::turning_terms(home_turn(), mid, vel);
        let due =
            (other - n * other.dot(n)).length() - BYERLEE_FRICTION_LOW_STRESS * (-other.dot(n));
        println!(
            "G-REST-SLOPE READING: 100 %: landed at tick {landed}; slides at {rate:.6} m/s², the law {due:.6} m/s² \
             ({:+.4} %)",
            (rate / due - 1.0) * 100.0
        );
        assert!(
            (rate / due - 1.0).abs() <= 1.0e-3,
            "the slide {rate} m/s², the law {due} m/s²"
        );
    }
}

/// ★ G-SLOPE 7, THE LIFT-OFF, THE HULL (§3.25 item 5, written before the build; the build's reading of the gates). Hull 15
/// on its floor on a 50 % ramp; from tick k its engines push it up along its own `+Y` at its realm's pull plus 0.1 m/s².
/// Its height over its floor is over nought after its first pushed step and grows at every step for 500 steps (nothing
/// presses it, so the follow rule never puts it back); it passes the slop at its 7th step (the semi-implicit step lifts it
/// `a·dt²·k(k+1)/2`: 0.84 mm at step 6, 1.12 mm at step 7).
#[test]
fn g_slope_7_a_hull_whose_engines_lift_it_leaves_its_floor_and_is_never_put_back() {
    let ramp = Ramp { grade: 0.5 };
    let floor = hull_floor(&ramp);
    let floor_m = |p: DVec3| floor.floor_at(p).expect("held").floor_m;
    let mut rig = on_ramp(0.5, 0.0);
    let k = 1_000_u64;
    rig.tick(k - 1);
    let at = rig.motion(HULL).metres();
    let lift = -(home_ambient().pull_at(at)
        + vd_core::law::turning_terms(home_turn(), at, DVec3::ZERO))
    .dot(DVec3::X)
        + 0.1;
    let units = (lift * vd_wire::intershard::DRIVE_UNITS_PER_MPS2).round() as i64;
    let (mut last, mut past_slop) = (0.0_f64, None);
    for now in k..k + 500 {
        {
            let mut driven = rig.world.resource_mut::<MovingChildren>();
            let book = driven.integrator_mut();
            let held = book.held_mut(HULL).expect("held");
            held.drive = ([0, units, 0], [0; 3]);
            held.drive_at = (vd_core::fence::Fence(1), UniverseTick(now));
            book.wake(HULL);
        }
        rig.tick(now);
        let at = rig.motion(HULL).metres();
        let over = at.length() - floor_m(at);
        assert!(
            over > last,
            "tick {now}: {over} m over its floor, {last} m the step before"
        );
        if over > CONTACT_SLOP_M && past_slop.is_none() {
            past_slop = Some(now - k + 1);
        }
        last = over;
    }
    println!(
        "G-SLOPE 7 READING: the hull passed the slop at its pushed step {past_slop:?}; {last:.4} m over its floor after \
         500 steps"
    );
    assert_eq!(past_slop, Some(7), "past the slop at its 7th pushed step");
}

/// ★ THE COST OF SEVEN PUSHED HULLS ON THEIR FLOOR, A READING (the cure of S1.6's downhill defect; the step 1 plan's §3.25
/// item 5; NOT A GATE; a release build on this Mac): 600 hulls at rest on the test ground, seven of them pushed each tick
/// (1 m/s² along their own `+Y`, held by their friction); the stand and the law's pass, the median of 1 000 ticks.
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_seven_pushed_hulls -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn reading_the_cost_of_seven_pushed_hulls_on_their_floor() {
    let hulls = many_hulls(600, 5.0);
    let mut rig = Rig::home(&hulls);
    let quiet = settle_all(&mut rig, 1_000, 1_000);
    let mut times = Vec::new();
    for now in quiet..quiet + 1_000 {
        for &(hull, _) in hulls.iter().take(7) {
            admit_push(&mut rig, hull, now);
        }
        rig.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(now);
        let start = std::time::Instant::now();
        rig.stand.run(&mut rig.world);
        rig.pass.run(&mut rig.world);
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(
            rig.stepped(),
            7,
            "tick {now}: the law steps the seven pushed hulls"
        );
    }
    println!(
        "HULL COST READING: 600 hulls at rest, seven pushed on their floor: the stand and the law {:.3} µs a tick",
        median_us(times)
    );
}
