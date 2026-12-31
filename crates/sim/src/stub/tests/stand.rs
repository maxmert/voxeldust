//! ★ A BODY STANDS ON ITS REALM'S GROUND (ruling B81 Q6, built 2026-10-13): the planet's parked children read against a
//! ground the test holds — a sphere of 1 000 m with a height for each of five patches — through the system itself.

use super::*;
use crate::stub::authored::AuthoredMotion;
use crate::stub::drive::DrivenChild;
use crate::stub::stand::{GroundSource, Patch, STAND_CLEARANCE_M, Standing, stand_on_ground};
use bevy_ecs::system::RunSystemOnce;
use bevy_ecs::world::Mut;
use std::sync::{Arc, Mutex};
use vd_core::ids::EntityId;

mod fleet;

const PLANET: RealmId = RealmId::Planet(9);
/// Hull 15: parked with its belly a metre IN the ground (a berth written over a lower ground).
const HULL: RealmId = RealmId::Ship(EntityId(15));
/// A hull stopped 500 m over the ground: it hovers, and is never moved until its ground rises into it.
const HIGH: RealmId = RealmId::Ship(EntityId(16));
/// A pad whose row is static (a station's): parked within its clearance, so it stands and is lowered half a metre.
const PAD: RealmId = RealmId::Station(5);
/// A moon this realm moves by an orbit: its place is its motion's, never the ground's.
const MOON: RealmId = RealmId::Planet(10);
/// A hull parked at the planet's very centre: it stands on no ground.
const CORE: RealmId = RealmId::Ship(EntityId(18));
/// A hull over ground the test does not hold yet (patch 4).
const DARK: RealmId = RealmId::Ship(EntityId(19));
/// A parked attitude kept for a realm that is not one of this realm's direct children (a hull inside hull 15).
const NESTED: RealmId = RealmId::Ship(EntityId(20));

const GROUND_R: f64 = 1_000.0;
const HULL_HALF: DVec3 = DVec3::new(6.0, 3.0, 20.0);

/// The patches that began to be kept, and those that ended, in one statement of the realm.
type Kept = [Vec<u64>; 2];

/// The test's ground: each patch's height over the sphere with the number of its grounds so far, patch 4 dark until lit, the patches
/// changed since the last read, and every statement of the realm about what it keeps.
#[derive(Default)]
struct Sphere {
    raised: Mutex<BTreeMap<u64, (f64, u64)>>,
    lit: Mutex<bool>,
    changed: Mutex<Vec<u64>>,
    kept: Mutex<Vec<Kept>>,
    /// Where floors were read, each with how far the body reached from there.
    trodden: Mutex<Vec<(DVec3, f64)>>,
}

impl Sphere {
    fn patch(dir: DVec3) -> u64 {
        if dir.y > 0.5 {
            1
        } else if dir.x > 0.5 {
            2
        } else if dir.z > 0.5 {
            3
        } else if dir.z < -0.5 {
            4
        } else {
            0
        }
    }

    fn raise(&self, patch: u64, by: f64) {
        let mut raised = self.raised.lock().expect("the ground's lock");
        let (over_m, grounds) = raised.entry(patch).or_default();
        *over_m += by;
        *grounds += 1;
        self.changed.lock().expect("the ground's lock").push(patch);
    }

    fn is_dark(&self, patch: u64) -> bool {
        (patch == 4) & !*self.lit.lock().expect("the ground's lock")
    }

    /// How far the patch stands over the sphere, and the word of its ground.
    fn now(&self, patch: u64) -> (f64, u64) {
        let raised = self.raised.lock().expect("the ground's lock");
        let (over_m, grounds) = raised.get(&patch).copied().unwrap_or_default();
        (over_m, u64::from(!self.is_dark(patch)) * (1 + grounds))
    }

    /// The patch as the ground states it now.
    fn stated(&self, id: u64) -> Patch {
        let (_, word) = self.now(id);
        Patch { id, word }
    }
}

struct Shared(Arc<Sphere>);

impl crate::stub::stand::Ground for Shared {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let p = Sphere::patch(dir);
        (!self.0.is_dark(p)).then(|| GROUND_R + self.0.now(p).0)
    }
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        vec![self.0.stated(Sphere::patch(dir))]
    }
    fn changed(&self) -> Vec<Patch> {
        let changed = std::mem::take(&mut *self.0.changed.lock().expect("the ground's lock"));
        changed.into_iter().map(|id| self.0.stated(id)).collect()
    }
    fn keep(&self, begins: &[u64], ends: &[u64]) {
        let mut kept = self.0.kept.lock().expect("the ground's lock");
        kept.push([begins.to_vec(), ends.to_vec()]);
    }
    fn tread(&self, at: DVec3, own_m: f64) {
        let mut trodden = self.0.trodden.lock().expect("the ground's lock");
        trodden.push((at, own_m));
    }
}

/// The patch of the coarser ground in [`OverACoarser`].
const COARSER: u64 = 100;

/// The same ground over a coarser one: each floor is read from the finer patch alone, and a child that rests knows the coarser one too. So it is on a planet where the
/// ship came to rest before the finer tile under it was made.
struct OverACoarser(Shared);

impl crate::stub::stand::Ground for OverACoarser {
    fn grip(&self, dir: DVec3) -> f64 {
        self.0.grip(dir)
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        self.0.radius_m(dir)
    }
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        let finer = self.0.patches(dir).into_iter();
        finer.chain([self.0.0.stated(COARSER)]).collect()
    }
    fn final_ground(&self, dirs: &[DVec3]) -> (Vec<u64>, bool) {
        self.0.final_ground(dirs)
    }
    fn changed(&self) -> Vec<Patch> {
        self.0.changed()
    }
    fn keep(&self, begins: &[u64], ends: &[u64]) {
        self.0.keep(begins, ends);
    }
}

/// ★ G-STAND-RIDES (F8-17a, rule (t); the step 1 plan's §3.127): A SHIP THAT ITS GROUND CARRIES HEARS OF THE GROUND THAT IT IS CARRIED TO, AND OF NO OLDER ONE. The ground under hull 15
/// rises by two metres, and the ramp carries the hull for half a second. In the middle of the ramp the coarser ground, on which nobody stands any more, is made again.
/// The hull lands in the same tick as with no such news.
///
/// **Example.** A ship rests on the 128 m ground of a valley, the 16 m tile comes, and it lifts the ship by a metre. A tenth of a second later the 128 m tile is made again. The ship
/// lands half a second behind the coming of the 16 m tile.
///
/// PREDICTED before its run: PASSES; where a ship hears of its older patches too, its ramp begins anew, and it lands five ticks later. (Written behind a control that had no red gate.)
#[test]
fn g_stand_rides_a_ship_on_its_ramp_hears_of_no_older_ground() {
    let lands = [false, true].map(|is_made_again| {
        let sphere = Arc::new(Sphere::default());
        let mut world = world_over(&sphere);
        let ground = OverACoarser(Shared(Arc::clone(&sphere)));
        world.insert_resource(GroundSource(Some(Box::new(ground))));
        tick(&mut world, 100);
        rest(&mut world, HULL);
        sphere.raise(1, 2.0);
        let mut ticks = 0;
        for n in 1..=30 {
            if is_made_again & (n == 6) {
                sphere.raise(COARSER, 0.0);
            }
            tick(&mut world, 100 + n);
            ticks += u64::from(ramps(&world, HULL));
        }
        let need = GROUND_R + 2.0 + HULL_HALF.y + STAND_CLEARANCE_M;
        close(place(&world, HULL), DVec3::new(0.0, need, 0.0));
        ticks
    });
    println!("[STAND-RIDES] {lands:?} ticks on the ramp");
    assert_eq!(lands[0], lands[1]);
    assert!((9..=11).contains(&lands[0]), "half a second: {lands:?}");
}

/// ★ G-TREAD-REACH (F8-17a, rule (z); the step 1 plan's §3.127): A BODY THAT MOVES SAYS THAT IT NEEDS THE GROUND OF ITS NEXT QUARTER OF A SECOND, WHEREVER IT TURNS, and as far as it
/// reaches itself: round its place, and round the place where it is a second later. Who stands asks for the ground under them alone.
///
/// **Example.** A walker runs at 6 m/s: two metres and a half. A ship of a hundred metres at 7.9 km/s: two kilometres.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_tread_reach_a_body_needs_the_ground_of_its_next_quarter_of_a_second() {
    let sphere = Arc::new(Sphere::default());
    let ground = Shared(Arc::clone(&sphere));
    let at = DVec3::new(0.0, 1_050.0, 0.0);
    for (speed_mps, own_m, round_m) in [
        (0.0, 1.0, 1.0),
        (6.0, 1.0, 2.5),
        (1_000.0, 100.0, 350.0),
        (7_900.0, 100.0, 2_075.0),
    ] {
        let vel = DVec3::Z * speed_mps;
        crate::stub::stand::tread_path(&ground, at, vel, own_m);
        let trodden = std::mem::take(&mut *sphere.trodden.lock().expect("the ground's lock"));
        assert_eq!(trodden, [(at, round_m), (at + vel, round_m)]);
    }
}

fn forest() -> Vec<RealmRegion> {
    vec![
        region(PLANET, None, DVec3::ZERO, 2.0 * GROUND_R),
        region_box(HULL, Some(PLANET), DVec3::new(0.0, 1_002.0, 0.0), HULL_HALF),
        region_box(HIGH, Some(PLANET), DVec3::new(1_500.0, 0.0, 0.0), HULL_HALF),
        region_box(
            PAD,
            Some(PLANET),
            DVec3::new(0.0, 0.0, 1_003.5),
            DVec3::new(10.0, 10.0, 2.0),
        ),
        region(MOON, Some(PLANET), DVec3::new(5_000.0, 0.0, 0.0), 50.0),
        region_box(CORE, Some(PLANET), DVec3::ZERO, HULL_HALF),
        region_box(
            DARK,
            Some(PLANET),
            DVec3::new(0.0, 0.0, -1_002.0),
            HULL_HALF,
        ),
        region_box(NESTED, Some(HULL), DVec3::ZERO, DVec3::ONE),
    ]
}

/// A world holding the planet's children as its boot reads them, and the ground.
fn world_over(sphere: &Arc<Sphere>) -> World {
    let motion = MotionFn(std::sync::Arc::new(|_| FramePlacement::identity()));
    let parked: BTreeMap<RealmId, DQuat> = [HULL, HIGH, PAD, MOON, CORE, DARK, NESTED]
        .into_iter()
        .map(|c| (c, DQuat::IDENTITY))
        .collect();
    let mut world = World::new();
    world.insert_resource(config());
    world.insert_resource(ClockSample::default());
    world.insert_resource(GroundSource(Some(Box::new(Shared(Arc::clone(sphere))))));
    world.insert_resource(Standing::default());
    world.insert_resource(ChildLiveness::default());
    world.insert_resource(crate::stub::authored::MovingChildren::default());
    world.insert_resource(
        RealmRegions::new(forest())
            .with_berthed_facings(parked)
            .with_moving_children(BTreeMap::from([(MOON, motion)]))
            .with_own_realm(PLANET),
    );
    world
}

/// One tick at `tick` (the test config's 20 a second).
fn tick(world: &mut World, at: u64) {
    world.resource_mut::<ClockSample>().universe_tick = UniverseTick(at);
    world
        .run_system_once(stand_on_ground)
        .expect("the system runs");
}

fn lift(world: &World, child: RealmId) -> DVec3 {
    world.resource::<RealmRegions>().lift_of(child)
}

/// Where the realm stands a parked child: its authored centre and its lift.
fn place(world: &World, child: RealmId) -> DVec3 {
    let parked = world
        .resource::<RealmRegions>()
        .parked_at(child)
        .expect("a parked child");
    parked.centre + parked.lift
}

fn stands(world: &World, child: RealmId) -> bool {
    world.resource::<Standing>().stands(child)
}

fn close(a: DVec3, b: DVec3) {
    assert!((a - b).length() < 1e-6, "{a} against {b}");
}

/// A drive state still at its parked place (its facts arrived before its ground; no stick yet): awake, at its stood
/// place, its berth's centre moved by its lift.
fn held_at_berth(world: &mut World, child: RealmId) {
    let (stood, tier) = world.resource::<RealmRegions>().stood_place(child);
    let held = DrivenChild {
        state: AuthoredMotion::new(stood, DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, tier),
        drive: ([0; 3], [0; 3]),
        drive_at: (vd_core::fence::Fence::GENESIS, UniverseTick(0)),
        facts: None,
        facts_at: (vd_core::fence::Fence::GENESIS, UniverseTick(0)),
        frozen: false,
        slow_steps: 0,
        carried: false,
        in_law: false,
        owed: Default::default(),
    };
    world
        .resource_mut::<crate::stub::authored::MovingChildren>()
        .integrator_mut()
        .0
        .insert(child, held);
}

/// ★ THE CHILD RESTS (S1.5), as the placement writer rests it at the tick the law's rule is met: the book's rest set,
/// then its rest place folded into its centre and its patches read again there ([`crate::stub::stand::rested`]).
fn rest(world: &mut World, child: RealmId) {
    world.resource_scope(
        |world, mut driven: Mut<crate::stub::authored::MovingChildren>| {
            driven.integrator_mut().rest(child);
            world.resource_scope(|world, mut standing: Mut<Standing>| {
                world.resource_scope(|world, mut regions: Mut<RealmRegions>| {
                    let ground = world.resource::<GroundSource>().0.as_deref();
                    crate::stub::stand::rested(&mut standing, ground, &mut regions, &driven, child);
                });
            });
        },
    );
    assert!(book(world).rests(child), "{child:?} rests");
}

/// ★ A PILOT'S PUSH WAKES IT (S1.5): what the drive's admission does to the book (`drive::on_child_drive` wakes a child
/// whose push is not nought), with the speed the push gave it.
fn push_off(world: &mut World, child: RealmId, vel: DVec3) {
    let mut driven = world.resource_mut::<crate::stub::authored::MovingChildren>();
    let book = driven.integrator_mut();
    book.wake(child);
    book.0
        .get_mut(&child)
        .map(|held| held.state = held.state.with_velocity(vel))
        .expect("held");
}

fn book(world: &World) -> &crate::stub::authored::MovingChildren {
    world.resource::<crate::stub::authored::MovingChildren>()
}

fn ramps(world: &World, child: RealmId) -> bool {
    world.resource::<Standing>().ramps(child)
}

/// The drive state's place less the child's authored centre: its lift while it stands, nought once it landed.
fn pos_of(world: &World, child: RealmId) -> DVec3 {
    let state = world
        .resource::<crate::stub::authored::MovingChildren>()
        .integrator_book()
        .state_of(child)
        .expect("a drive state");
    let centre = world
        .resource::<RealmRegions>()
        .direct_child(PLANET, child)
        .expect("a rostered child")
        .center
        .in_parents_frame();
    state.place().delta_m(centre, state.tier())
}

/// ★ THE FIRST STATEMENT: with no ground nothing moves; once the ground is here, hull 15 (its belly a metre in the
/// ground) stands at once with its belly a metre over it, its drive state with it; the pad within its clearance is
/// lowered half a metre and its static row carries it; both enter the law awake at their stood places (S1.5). ★ THE HULL
/// 500 m UP NO LONGER HOVERS (PH-Q3): it enters the law awake at its berth (not stood, no lift), and falls by the law.
/// The moon, the hull at the centre, the hull over dark ground (it waits for its ground) and the nested hull are not
/// moved and do not enter the law.
#[test]
fn the_first_statement_stands_every_buried_or_touching_parked_child_on_its_ground_at_once() {
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    world.resource_mut::<GroundSource>().0 = None;
    held_at_berth(&mut world, HULL);
    tick(&mut world, 100);
    close(place(&world, HULL), DVec3::new(0.0, 1_002.0, 0.0));
    assert_eq!(
        format!("{:?}", world.resource::<GroundSource>()),
        "GroundSource { present: false }"
    );
    world.resource_mut::<GroundSource>().0 = Some(Box::new(Shared(Arc::clone(&sphere))));
    sphere.raise(0, 0.0); // a change before the first statement is read with it
    tick(&mut world, 101);
    let need = GROUND_R + HULL_HALF.y + STAND_CLEARANCE_M;
    close(place(&world, HULL), DVec3::new(0.0, need, 0.0));
    assert_eq!(
        lift(&world, HULL),
        DVec3::ZERO,
        "the stand landed in the centre"
    );
    // ★ ON THE RECORD'S GRID (S1.4, the plan §3.22 item 5): the stood place is written to the whole
    // micrometre, so it lies within half a micrometre of the centre in each axis.
    let off = pos_of(&world, HULL);
    assert!(
        off.abs().max_element() <= 0.5e-6,
        "its drive state at rest on that centre: {off:?}"
    );
    // (★ RESTATED by F8-17a's rule (t): who the law steps meets the ground at each step, and the book has nothing of it.)
    assert!(!stands(&world, HULL));
    close(place(&world, PAD), DVec3::new(0.0, 0.0, 1_003.0));
    let rows = world
        .resource::<RealmRegions>()
        .static_rows_of(PLANET)
        .expect("the planet's static rows")
        .clone();
    let pad_row = rows
        .iter()
        .find(|(f, _)| *f == frame_for_realm(PAD, None).expect("a frame"))
        .expect("the pad's row");
    // The row states a lattice cell and an offset inside it: the landed stand authors the centre again by its metres
    // ([`RealmRegions::fold_lift`]), so the whole position is the two together.
    let tier = world.resource::<RealmRegions>().own_frame(PLANET).tier();
    close(
        vd_core::pose::LatticePos::at(pad_row.1.origin_cell, pad_row.1.origin)
            .delta_m(vd_core::pose::LatticePos::ORIGIN, tier),
        DVec3::new(0.0, 0.0, 1_003.0),
    );
    // ★ ENTERED AWAKE (S1.5): hull 15 and the pad at their stood places, the hull 500 m up at its berth.
    for child in [HULL, PAD, HIGH] {
        assert!(book(&world).moves(child), "{child:?} enters the law awake");
    }
    close(place(&world, HIGH), DVec3::new(1_500.0, 0.0, 0.0));
    assert_eq!(lift(&world, HIGH), DVec3::ZERO, "not stood");
    let off = pos_of(&world, HIGH);
    assert!(off.abs().max_element() <= 0.5e-6, "at its berth: {off:?}");
    assert!(!stands(&world, HIGH), "the law steps it");
    // At the centre no ground is under it; over ground that is not held it waits at its berth (read for the change
    // that brings its ground). Neither enters the law.
    for (child, at) in [(CORE, DVec3::ZERO), (DARK, DVec3::new(0.0, 0.0, -1_002.0))] {
        close(place(&world, child), at);
        assert!(book(&world).motion_of(child).is_none(), "{child:?}");
    }
    assert!(!stands(&world, CORE));
    assert!(stands(&world, DARK));
    for child in [MOON, NESTED] {
        assert_eq!(
            lift(&world, child),
            DVec3::ZERO,
            "an orbit moves it, or it is not a direct child"
        );
        assert!(!stands(&world, child));
    }
    assert!(format!("{:?}", world.resource::<GroundSource>()).contains("true"));
}

/// ★ THE GROUND CHANGES UNDER A CHILD AT REST (S1.5; B81 Q6): it leaves the rest set at that tick and the rise is
/// followed over half a second (halfway at a quarter); at the ramp's end the law holds it again. At rest again, a fall
/// lowers it the same way, and a child over another patch is not read. ★ THE HULL 500 m UP IS AWAKE (PH-Q3): the law
/// moves it, and a rise of its ground changes nothing in the stand (the law's contact meets the ground). The dark
/// ground, once lit, stands its hull, which then enters the law.
#[test]
fn a_standing_child_follows_its_ground_over_the_ramp_and_a_hovering_one_moves_only_when_buried() {
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    tick(&mut world, 100);
    rest(&mut world, HULL);
    let start = place(&world, HULL);
    sphere.raise(1, 10.0);
    tick(&mut world, 200);
    assert!(
        !book(&world).rests(HULL),
        "its support changed: awake at this tick"
    );
    assert!(book(&world).carried(HULL), "its ground carries it");
    close(place(&world, HULL), start);
    tick(&mut world, 205);
    close(place(&world, HULL), start + DVec3::new(0.0, 5.0, 0.0));
    // Mid-ramp the lift carries it (a float sum: within the stand tests' micrometre).
    close(lift(&world, HULL), DVec3::new(0.0, 5.0, 0.0));
    tick(&mut world, 210);
    close(place(&world, HULL), start + DVec3::new(0.0, 10.0, 0.0));
    assert_eq!(lift(&world, HULL), DVec3::ZERO, "landed");
    assert!(
        book(&world).moves(HULL) & !book(&world).carried(HULL),
        "the law holds it"
    );
    tick(&mut world, 211);
    close(place(&world, HULL), start + DVec3::new(0.0, 10.0, 0.0));
    rest(&mut world, HULL);
    sphere.raise(1, -20.0);
    tick(&mut world, 300);
    tick(&mut world, 310);
    close(place(&world, HULL), start + DVec3::new(0.0, -10.0, 0.0));
    // The hull 500 m up is awake: neither a 400 m rise nor a 600 m one moves it in the stand.
    for (at, by) in [(400, 400.0), (500, 200.0)] {
        sphere.raise(2, by);
        tick(&mut world, at);
        tick(&mut world, at + 10);
        close(place(&world, HIGH), DVec3::new(1_500.0, 0.0, 0.0));
        assert!(!ramps(&world, HIGH));
        assert!(book(&world).moves(HIGH) & !book(&world).carried(HIGH));
    }
    // The dark ground is lit: its hull stands, following the ramp, and enters the law at its stood place.
    *sphere.lit.lock().expect("the ground's lock") = true;
    sphere.changed.lock().expect("the ground's lock").push(4);
    tick(&mut world, 600);
    assert!(stands(&world, DARK), "its ground carries it");
    tick(&mut world, 610);
    // Parked in the planet's own axes at −Z, the dark hull's length lies along its up: it stands on its half length.
    let need = GROUND_R + HULL_HALF.z + STAND_CLEARANCE_M;
    close(place(&world, DARK), DVec3::new(0.0, 0.0, -need));
    assert!(book(&world).moves(DARK));
    // A patch nobody stands over changes: nothing is read.
    sphere.changed.lock().expect("the ground's lock").push(99);
    tick(&mut world, 700);
}

/// ★ A CHILD THAT FLIES IS NOT CARRIED (S1.5): a pilot's push in the ramp wakes it and ends the ramp, and it keeps its
/// place; flying when its ground changes, nothing moves it in the stand. It keeps its patches until it rests again. One
/// the realm no longer holds leaves the book.
#[test]
fn a_child_that_flies_or_leaves_the_realm_leaves_the_standing_book() {
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    held_at_berth(&mut world, HULL);
    tick(&mut world, 100);
    rest(&mut world, HULL);
    let stood = place(&world, HULL);
    // Mid-ramp: the pilot pushes off.
    sphere.raise(1, 10.0);
    tick(&mut world, 200);
    assert!(ramps(&world, HULL));
    push_off(&mut world, HULL, DVec3::new(0.0, 3.0, 0.0));
    tick(&mut world, 205);
    assert!(!ramps(&world, HULL), "the push ended the ramp");
    assert!(stands(&world, HULL), "it keeps its patches until it rests");
    close(place(&world, HULL), stood);
    // Flying when its ground changes: nothing moves it in the stand.
    sphere.raise(1, 10.0);
    tick(&mut world, 300);
    close(place(&world, HULL), stood);
    assert!(!ramps(&world, HULL));
    // A child the realm no longer holds: its patch changes, and it leaves the book.
    rest(&mut world, PAD);
    assert!(stands(&world, PAD));
    let without: Vec<RealmRegion> = forest().into_iter().filter(|r| r.realm != PAD).collect();
    *world.resource_mut::<RealmRegions>() = RealmRegions::new(without).with_own_realm(PLANET);
    sphere.raise(3, 1.0);
    tick(&mut world, 400);
    assert!(!stands(&world, PAD));
}

/// ★ G-STAND-LEAVES (F8-15d, ruling PH83, the second review's point B6; written before its run): A CHILD THAT LEAVES
/// THE REALM TAKES ITS GROUND ALONG in the next tick, whatever its ground does: the standing book forgets it, a ramp
/// that carries it ends, and the realm keeps the ground of the ones that stayed.
///
/// Example: a hundred ships land at the spaceport in a day and fly away again. The planet's computer holds the ground
/// under the ones that are parked there now, and not under each one that ever stood on the planet.
///
/// PREDICTED before the cure: FAILS (the ground under the pad stays kept until it changes). ★ RESTATED by F8-17a's rule (i): the
/// realm keeps the ground of the ones that wait for it, or that it carries.
#[test]
fn g_stand_leaves_a_child_that_leaves_the_realm_takes_its_ground_along() {
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    let kept = |s: &Sphere| s.kept.lock().expect("the ground's lock").clone();
    held_at_berth(&mut world, HULL);
    tick(&mut world, 100);
    for child in [HULL, PAD, HIGH] {
        rest(&mut world, child);
    }
    assert_eq!(
        kept(&sphere),
        vec![[vec![4], vec![]]],
        "the dark hull waits"
    );
    // The pad leaves as a crossing takes it, while nothing happens to its ground.
    world.resource_mut::<RealmRegions>().release_child(PAD);
    tick(&mut world, 101);
    assert!(!stands(&world, PAD));
    // The hull leaves in the middle of a ramp.
    sphere.raise(1, 10.0);
    tick(&mut world, 200);
    assert!(ramps(&world, HULL));
    assert_eq!(kept(&sphere).last(), Some(&[vec![1], vec![]]));
    world.resource_mut::<RealmRegions>().release_child(HULL);
    tick(&mut world, 201);
    assert!(!ramps(&world, HULL) & !stands(&world, HULL));
    assert_eq!(kept(&sphere).last(), Some(&[vec![], vec![1]]));
    // The one that waits leaves.
    world.resource_mut::<RealmRegions>().release_child(DARK);
    tick(&mut world, 201);
    assert_eq!(kept(&sphere).last(), Some(&[vec![], vec![4]]));
    assert_eq!(kept(&sphere).len(), 4, "one statement for each change");
    // One that leaves and comes back before the next tick keeps its place in the book.
    let back = forest().into_iter().find(|r| r.realm == HIGH);
    let mut regions = world.resource_mut::<RealmRegions>();
    regions.release_child(HIGH);
    regions.adopt_child(back.expect("the high hull"));
    tick(&mut world, 202);
    assert!(stands(&world, HIGH));
    assert_eq!(kept(&sphere).len(), 4);
    // A realm that holds no ground takes the names of those that left too, so their list stays short.
    world.insert_resource(GroundSource(None));
    world.resource_mut::<RealmRegions>().release_child(HIGH);
    tick(&mut world, 203);
    let left = world.resource_mut::<RealmRegions>().take_left();
    assert_eq!(left, BTreeSet::new());
    assert!(!stands(&world, HIGH));
}

/// ★ THE REALM KEEPS THE GROUND THAT ITS CHILDREN WAIT FOR (2026-11-23, the stand's cure; S1.5; ★ RESTATED by F8-17a's rule (i): it kept
/// the ground under every child of the book before). The first statement keeps the patch of the hull over dark ground, which waits. The
/// others stand on their ground or fall toward it, and their own steps say where they are. A tick with no change states nothing. A hull
/// at rest has nothing kept; its ground carries it over the ramp, and its patch is kept until a pilot pushes off, or until it landed. A
/// child that rests elsewhere has its patches read again there. A ground that changes under a child of another realm states nothing.
#[test]
fn the_realm_keeps_the_ground_that_its_children_wait_for() {
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    let kept = |s: &Sphere| s.kept.lock().expect("the ground's lock").clone();
    held_at_berth(&mut world, HULL);
    tick(&mut world, 100);
    assert_eq!(kept(&sphere), vec![[vec![4], vec![]]]);
    tick(&mut world, 101);
    assert_eq!(kept(&sphere).len(), 1, "no change, no statement");
    // At rest where it stands.
    rest(&mut world, HULL);
    tick(&mut world, 102);
    assert_eq!(kept(&sphere).len(), 1, "at rest nothing is kept for it");
    // Its ground carries it, and mid-ramp the pilot pushes off.
    sphere.raise(1, 10.0);
    tick(&mut world, 200);
    assert_eq!(kept(&sphere).last(), Some(&[vec![1], vec![]]));
    push_off(&mut world, HULL, DVec3::new(0.0, 3.0, 0.0));
    tick(&mut world, 205);
    assert_eq!(kept(&sphere).last(), Some(&[vec![], vec![1]]), "it flies");
    // It rests over patch 2 (the law rests it there; the test moves its record): its patches are read at its rest place.
    {
        let tier = world.resource::<RealmRegions>().stood_place(HULL).1;
        let mut driven = world.resource_mut::<crate::stub::authored::MovingChildren>();
        let held = driven.integrator_mut().0.get_mut(&HULL).expect("held");
        held.state = AuthoredMotion::new(
            vd_core::pose::LatticePos::from_metres(DVec3::new(1_010.0, 0.0, 0.0), tier),
            DVec3::ZERO,
            DQuat::IDENTITY,
            DVec3::ZERO,
            tier,
        );
    }
    rest(&mut world, HULL);
    tick(&mut world, 206);
    assert_eq!(kept(&sphere).len(), 3);
    // The ground there rises by ten metres: it is kept from the change to the landing.
    sphere.raise(2, 10.0);
    tick(&mut world, 300);
    assert_eq!(kept(&sphere).last(), Some(&[vec![2], vec![]]));
    tick(&mut world, 310);
    assert_eq!(kept(&sphere).last(), Some(&[vec![], vec![2]]));
    // The pad leaves the realm, and its patch changes: nothing is said of it.
    let without: Vec<RealmRegion> = forest().into_iter().filter(|r| r.realm != PAD).collect();
    *world.resource_mut::<RealmRegions>() = RealmRegions::new(without).with_own_realm(PLANET);
    sphere.raise(3, 1.0);
    tick(&mut world, 400);
    assert!(!stands(&world, PAD));
    assert_eq!(kept(&sphere).len(), 5);
}

/// ★ G-STAND-TURNS (F8-17a, rule (j); ruling PH83; the step 1 plan's §3.127; written before its run): THE REALM STANDS ITS PARKED CHILDREN BY
/// TURNS, ten a tick at 20 ticks a second. Twenty-five ships are parked in a row on patch 1, their bellies in the ground.
/// 1. The planet starts: after one, two and three ticks 10, 20 and 25 ships stand. The others stand at their berths meanwhile.
/// 2. They rest, and the ground under all of them rises by 10 m, and by 5 m more in the next tick. After one, two and three ticks the ground
///    carries 10, 20 and 25 of them: the first ten do not take the turns of the others by the second change. At the end each one stands 15 m higher.
/// 3. They rest, and the ground rises by 1 m. A pilot pushes the stick of a ship whose turn comes in the next tick: it flies, and at its turn nothing carries
///    it. That turn reads no floor, so ten others have theirs in that tick.
///
/// **Example.** A thousand ships are parked at one port, and the planet's computer starts again. Without turns the law steps all of them in the
/// same second, and the players who land there see the planet's computer stand still for some seconds.
///
/// PREDICTED before its run: PASSES. By its controls: with everybody at once RED at item 1 (25 in the first tick); where the turns begin at the
/// first ship each time RED at item 2 (10, 10, 20). (★ Item 3 RESTATED with rule (t): the turns went on from the last one that had its turn before, and the one that flew took
/// a stand of the others.)
#[test]
fn g_stand_turns_the_realm_stands_its_parked_ships_by_turns() {
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    let fleet: Vec<RealmId> = (100..125).map(|n| RealmId::Ship(EntityId(n))).collect();
    let berth = |k: usize| {
        let lean = 0.03 * (k as f64 - 12.0);
        DVec3::new(lean.sin(), lean.cos(), 0.0) * 1_002.0
    };
    let parked =
        |(k, ship): (usize, &RealmId)| region_box(*ship, Some(PLANET), berth(k), HULL_HALF);
    let mut forest = vec![region(PLANET, None, DVec3::ZERO, 2.0 * GROUND_R)];
    forest.extend(fleet.iter().enumerate().map(parked));
    *world.resource_mut::<RealmRegions>() = RealmRegions::new(forest)
        .with_berthed_facings(fleet.iter().map(|ship| (*ship, DQuat::IDENTITY)).collect())
        .with_own_realm(PLANET);
    let radii = |world: &World| -> Vec<f64> {
        fleet
            .iter()
            .map(|ship| place(world, *ship).length())
            .collect()
    };
    // After each of these ticks: how many of the fleet are so.
    let after = |world: &mut World, ticks: [u64; 3], is_so: fn(&World, RealmId) -> bool| {
        ticks.map(|at| {
            tick(world, at);
            fleet.iter().filter(|ship| is_so(world, **ship)).count()
        })
    };
    tick(&mut world, 100);
    assert_eq!(
        fleet
            .iter()
            .filter(|ship| book(&world).in_law(**ship))
            .count(),
        10
    );
    close(place(&world, fleet[24]), berth(24));
    let stood = after(&mut world, [101, 102, 103], |world, ship| {
        book(world).in_law(ship)
    });
    assert_eq!(stood, [20, 25, 25]);
    fleet.iter().for_each(|ship| rest(&mut world, *ship));
    let before = radii(&world);
    sphere.raise(1, 10.0);
    tick(&mut world, 200);
    assert_eq!(
        fleet.iter().filter(|ship| ramps(&world, **ship)).count(),
        10
    );
    sphere.raise(1, 5.0);
    assert_eq!(after(&mut world, [201, 202, 203], ramps), [20, 25, 25]);
    assert_eq!(
        after(&mut world, [212, 213, 214], ramps)[2],
        0,
        "they landed"
    );
    for (now_m, before_m) in radii(&world).iter().zip(&before) {
        assert!(
            (now_m - before_m - 15.0).abs() < 1.0e-5,
            "{now_m} {before_m}"
        );
    }
    fleet.iter().for_each(|ship| rest(&mut world, *ship));
    sphere.raise(1, 1.0);
    tick(&mut world, 300);
    let flies = fleet[12];
    assert!(!ramps(&world, flies), "its turn has not come");
    push_off(&mut world, flies, DVec3::Y);
    let flies_from = place(&world, flies);
    assert_eq!(after(&mut world, [301, 302, 303], ramps), [20, 24, 24]);
    close(place(&world, flies), flies_from);
}

/// The regions' side: a lift for a realm the forest does not hold is kept and moves no row; the parked children are the
/// direct children with a parked attitude; a realm whose parent region is missing has no parked place.
#[test]
fn the_regions_answer_lifts_and_parked_places_only_for_their_own_direct_children() {
    let mut regions = RealmRegions::new(forest())
        .with_berthed_facings(BTreeMap::from([
            (HULL, DQuat::IDENTITY),
            (CORE, DQuat::IDENTITY),
        ]))
        .with_own_realm(PLANET);
    regions.set_lift(RealmId::Ship(EntityId(99)), DVec3::X);
    assert_eq!(regions.lift_of(RealmId::Ship(EntityId(99))), DVec3::X);
    // A stand that lands for a realm the forest does not hold drops its lift and adopts nothing; so does one on a shard
    // that names no realm of its own.
    regions.fold_lift(RealmId::Ship(EntityId(99)));
    assert_eq!(regions.lift_of(RealmId::Ship(EntityId(99))), DVec3::ZERO);
    let mut unnamed = RealmRegions::new(forest());
    unnamed.set_lift(HULL, DVec3::Y);
    unnamed.fold_lift(HULL);
    assert_eq!(unnamed.lift_of(HULL), DVec3::ZERO);
    assert_eq!(regions.parked_children(), vec![HULL, CORE]);
    assert!(regions.parked_at(RealmId::Ship(EntityId(99))).is_none());
    assert!(regions.parked_at(NESTED).is_none());
    assert!(
        regions.parked_at(MOON).is_some(),
        "not moving in this forest"
    );
    let orphaned = RealmRegions::new(vec![region_box(HULL, Some(PLANET), DVec3::ZERO, HULL_HALF)])
        .with_own_realm(PLANET);
    assert!(orphaned.parked_at(HULL).is_none());
    // An oriented box and a shell stand by their own extents.
    let shapes = RealmRegions::new(vec![
        region(PLANET, None, DVec3::ZERO, 2.0 * GROUND_R),
        RealmRegion {
            shape: Boundary::Obb {
                half: HULL_HALF,
                orient: DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2),
            },
            ..region_box(HULL, Some(PLANET), DVec3::new(0.0, 1_000.0, 0.0), HULL_HALF)
        },
        region(CORE, Some(PLANET), DVec3::new(0.0, 1_000.0, 0.0), 4.0),
    ]);
    let sphere = Arc::new(Sphere::default());
    let mut world = world_over(&sphere);
    *world.resource_mut::<RealmRegions>() = shapes
        .with_berthed_facings(BTreeMap::from([
            (HULL, DQuat::IDENTITY),
            (CORE, DQuat::IDENTITY),
        ]))
        .with_own_realm(PLANET);
    tick(&mut world, 100);
    // The box turned on its end reaches 20 m down; the shell 4 m.
    close(
        place(&world, HULL),
        DVec3::new(0.0, GROUND_R + 20.0 + STAND_CLEARANCE_M, 0.0),
    );
    close(
        place(&world, CORE),
        DVec3::new(0.0, GROUND_R + 4.0 + STAND_CLEARANCE_M, 0.0),
    );
}

/// ★ PH-Q2 — THE REALM'S LEVEL REACHES ITS INTEGRATOR through the one placement writer (`author_placements`): a hull at
/// rest in open air on the level sphere at 45° keeps no sideways velocity after one tick; with no level stated (a
/// turning station's case) the whole centrifugal term's sideways part, `Ω²r/2` at 45°, pushes it toward the equator.
#[test]
fn the_realms_level_reaches_its_integrator_through_the_placement_writer() {
    let (r0, g, omega) = (6.4e6_f64, 9.818, 2.42e-5);
    let at = DVec3::new(1.0, 0.0, 1.0).normalize() * r0;
    // The two sideways directions at the point: toward the pole along the meridian, and east.
    let (north, east) = (DVec3::new(-1.0, 0.0, 1.0).normalize(), DVec3::Y);
    let sideways_after_one_tick = |level: Option<f64>| -> (f64, f64) {
        let mut world = World::new();
        world.insert_resource(config());
        world.insert_resource(ClockSample {
            universe_tick: UniverseTick(1),
            ..ClockSample::default()
        });
        world.insert_resource(RealmRegions::default());
        world.insert_resource(Placements::default());
        world.insert_resource(crate::stub::authored::MovingChildren::default());
        let gm = g * r0 * r0;
        world.insert_resource(crate::stub::drive::RealmField(Some(vd_core::law::FieldFn(
            Arc::new(move |p, _| vd_core::law::point_mass_pull(gm, p)),
        ))));
        world.insert_resource(crate::stub::drive::FrameTurn(Some(DVec3::new(
            0.0, 0.0, omega,
        ))));
        world.insert_resource(crate::stub::drive::RealmLevel(level));
        world.insert_resource(GroundSource(None));
        world.insert_resource(crate::stub::stand::GroundComing::default());
        world.insert_resource(crate::stub::drive::RealmMedium::default());
        // ★ THE REALM'S PAUSE (F8-3; ruling PH62): the placement writer reads it. Not paused here.
        world.insert_resource(crate::stub::pause::RealmPause::default());
        world.insert_resource(crate::stub::drive::RealmBodies::default());
        world.insert_resource(crate::stub::containment::ExteriorScan::default());
        world.insert_resource(StubStats::default());
        world.insert_resource(crate::stub::stand::Standing::default());
        let held = DrivenChild {
            state: AuthoredMotion::new(
                vd_core::pose::LatticePos::from_metres(at, vd_core::pose::Tier::Fine),
                DVec3::ZERO,
                DQuat::IDENTITY,
                DVec3::ZERO,
                vd_core::pose::Tier::Fine,
            ),
            drive: ([0; 3], [0; 3]),
            drive_at: (vd_core::fence::Fence::GENESIS, UniverseTick(0)),
            facts: None,
            facts_at: (vd_core::fence::Fence::GENESIS, UniverseTick(0)),
            frozen: false,
            slow_steps: 0,
            carried: false,
            in_law: true,
            owed: Default::default(),
        };
        world
            .resource_mut::<crate::stub::authored::MovingChildren>()
            .integrator_mut()
            .0
            .insert(HIGH, held);
        world
            .run_system_once(author_placements)
            .expect("the system runs");
        let v = world
            .resource::<crate::stub::authored::MovingChildren>()
            .integrator_book()
            .state_of(HIGH)
            .expect("a drive state")
            .vel_mps();
        (v.dot(north).abs(), v.dot(east).abs())
    };
    let dt = config().tick_dt_s * config().time_multiplier;
    // ★ ON THE RECORD'S GRID (S1.4, the plan §3.22): the step writes the velocity to the whole nanometre per second,
    // so its x and z parts each move by at most ½ nm/s, and a sideways part by at most √2 × ½ nm/s.
    let grid = std::f64::consts::SQRT_2 * 0.5e-9;
    let (level, turned) = sideways_after_one_tick(Some(r0));
    assert!(
        level <= grid,
        "on its level: {level:e} m/s along the meridian"
    );
    // ★ THE EAST–WEST PART IS THE CORIOLIS TURN (S1.4, the plan §3.22 part 3 item 7): the split step turns the
    // half-kicked velocity by 2Ω·dt, so `|v_east| = Ω·g_x·dt²` with `g_x = g_e/√2` and `g_e = g − ¼·Ω²·r₀` (the pull,
    // the whole centrifugal term and the level part, radial together at 45°).
    let g_e = g - 0.25 * omega * omega * r0;
    let east_expected = omega * g_e / std::f64::consts::SQRT_2 * dt * dt;
    assert!(
        (turned - east_expected).abs() <= 1.0e-3 * east_expected + grid,
        "east: {turned:e} against {east_expected:e} m/s"
    );
    let (leaning, _) = sideways_after_one_tick(None);
    let expected = 0.5 * omega * omega * r0 * dt;
    assert!(
        (leaning - expected).abs() < 1.0e-6 * expected + grid,
        "no level: {leaning:e} against {expected:e} m/s"
    );
}

/// ★ G-BEAT 3 (F8-17b, rule (m); the step 1 plan's §3.128; written before its run): the realm names the ground under a parked ship with somebody in it once in each
/// beat of its computer's own time, also where one tick of the computer covers 3 or 10 periods.
///
/// PREDICTED on the text before: FAILS at 3 periods (once in 30).
///
/// **Example.** A pilot sits in their parked ship on a planet whose computer is too slow. The ground around the ship is at hand when they take off.
#[test]
fn g_beat_3_the_ground_under_a_crewed_ship_is_named_once_in_a_beat_of_time() {
    for slow in [1, 3, 10] {
        let sphere = Arc::new(Sphere::default());
        let mut world = world_over(&sphere);
        tick(&mut world, 1);
        rest(&mut world, HULL);
        let bit = crate::stub::aoi::ChildLiveEntry {
            home: SHARD,
            fence: Fence(1),
            at: UniverseTick(1),
            last_seen: vd_core::TickId(0),
        };
        world.resource_mut::<ChildLiveness>().0.insert(HULL, bit);
        let mut named = Vec::new();
        for n in 0..300 / slow {
            let mut clock = world.resource_mut::<ClockSample>();
            clock.local_tick = vd_core::TickId(1 + n);
            // (The first tick of a program covers one period.)
            (clock.passed, clock.hung) = (if n == 0 { 1 } else { slow }, n * (slow - 1));
            let own = clock.own_time().0;
            sphere.trodden.lock().expect("the ground's lock").clear();
            tick(&mut world, 2 + n * slow);
            let trodden = sphere.trodden.lock().expect("the ground's lock").len();
            named.extend((trodden > 0).then_some(own));
        }
        let beat = aoi_recheck_cadence(&config());
        let ticks = (0..300 / slow).map(|n| 1 + n * slow);
        let has_a_beat =
            |own: &u64| (own.saturating_sub(slow) + 1..=*own).any(|p| p.is_multiple_of(beat));
        let required: Vec<u64> = ticks.filter(has_a_beat).collect();
        assert_eq!(named, required, "[G-BEAT 3] a tick covers {slow} periods");
    }
}
