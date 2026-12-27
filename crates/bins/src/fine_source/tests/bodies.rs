//! ★ THE GROUND UNDER THE REALM'S BODIES, THE PROVIDER'S HALF OF RULE W (F8-15d, ruling PH83; the step 1 plan's §3.122;
//! each gate and its prediction were written before its run): a body's step waits while the finer ground under it is on
//! its way from the realm's own store, so what the ground says about that must be so.

use super::gates::*;
use super::*;
use crate::body_ground::{BodyGround, Records, load, word_of};
use crate::ground::ShardGround;
use vd_core::glam::DVec3;
use vd_sim::stub::stand::{Ground, Patch};

/// The realm's ground, as its bodies read it.
pub(super) fn ground_over(world: &World, rig: &Rig) -> ShardGround {
    let artifact = Arc::clone(&world.artifact);
    ShardGround::new(world.body, artifact, Some(rig.work.bodies()))
}

/// The disk has the finished records of `tiles`, as the world's laws give them.
pub(super) fn stores(rig: &mut Rig, tiles: &[LKey]) {
    for key in tiles {
        let record = rig.truth().record(FineForm::Finished, *key);
        let at = rig.place_of(FineForm::Finished, *key);
        rig.give(&at, &record.expect("no lake reaches it"));
    }
}

/// The tiles that a body at `at` holds.
pub(super) fn trodden(rig: &Rig, at: DVec3) -> Vec<LKey> {
    let rules = &rig.work.rules;
    let names = rules.tread(at.to_array(), at.length(), 0.0).into_iter();
    let tiles = names.flat_map(|name| place_of(rules, name).tiles.to_vec());
    tiles.filter_map(key_of).collect()
}

/// The realm's work with nobody who looks, in a realm that steps.
fn nobody_looks() -> GroundWork<'static> {
    GroundWork {
        ground: &[],
        plants: &[],
        finest: &|_| None,
        viewed: false,
        anchor: None,
        steps: true,
    }
}

/// The directions of the first `count` places of a spiral that goes evenly over the globe, from its north pole down to
/// the height `end` (one is the pole, minus one the other pole).
fn spiral(count: u32, end: f64) -> Vec<DVec3> {
    let places = (0..count).map(|n| {
        let y = 1.0 - (1.0 - end) * (f64::from(n) + 0.5) / f64::from(count);
        let (r, turn) = ((1.0 - y * y).sqrt(), f64::from(n) * 2.4);
        DVec3::new(r * turn.cos(), y, r * turn.sin())
    });
    places.collect()
}

/// Two directions: the middle of a face, where four tiles of each level meet, and a place inside its tiles.
fn directions() -> [DVec3; 2] {
    [DVec3::X, DVec3::new(1.0, 0.12, 0.083).normalize()]
}

/// ★ G-BODY-COMES: WHAT THE GROUND SAYS ABOUT A FINER GROUND ON ITS WAY, for a body that treads on a place whose ground
/// is out of the memory.
/// 1. The store has it: it is on its way until the tick in which it lands, two ticks after the tread, and then the
///    finest ground answers.
/// 2. The store has the 128 m tiles alone: the 16 m ones must be made, so the ground is on its way until the 128 m ones
///    are here, and not while the 16 m ones are made.
/// 3. The store has nothing: it is on its way until the store said so, one tick; then the coarser ground stands.
/// 4. The store has the 16 m tiles alone: once they are here the finest ground answers, and nobody waits for the 128 m
///    ones under them, not when they were made and are decoded either.
///
/// For a body over every ground it is never on its way; and a read gives the height that every other reader gets.
///
/// PREDICTED before the build: FAILS at item 1 (the ground says that nothing is on its way).
#[test]
fn g_body_comes_a_ground_that_is_read_back_is_on_its_way_and_one_that_must_be_made_is_not() {
    let world = small_world(&[]);
    let top_m = 100_000.0 + world.body.radius_m();
    for (dir, case) in directions()
        .into_iter()
        .flat_map(|dir| [(dir, 1), (dir, 2), (dir, 3), (dir, 4)])
    {
        let mut rig = dry_rig(&world);
        let at = dir * (world.body.radius_m() + 505.0);
        let tiles = trodden(&rig, at);
        assert!(tiles.len() <= 8, "one tick looks for all of them");
        let has = |key: &&LKey| match key.0 {
            FineLevel::L1 => matches!(case, 1 | 2),
            FineLevel::L2 => matches!(case, 1 | 4),
        };
        let stored: Vec<LKey> = tiles.iter().filter(has).copied().collect();
        stores(&mut rig, &stored);
        let ground = ground_over(&world, &rig);
        let mut ship = Ship::default();
        let says = |ground: &ShardGround| {
            let (radius, comes) = ground.read(dir, at.length());
            assert_eq!(radius, ground.radius_m(dir), "{case}");
            assert_eq!(ground.read(dir, top_m), (radius, false), "{case}");
            (radius.expect("some ground answers"), comes)
        };
        let coarse = says(&ground);
        assert!(!coarse.1, "{case}: nobody asked for it");
        rig.work.bodies().tread(at.to_array(), 0.0);
        assert_eq!(says(&ground), (coarse.0, true), "{case}: asked for");
        rig.tick(&mut ship);
        assert_eq!(says(&ground), (coarse.0, case != 3), "{case}: one tick");
        rig.tick(&mut ship);
        let (radius, comes) = says(&ground);
        assert!(!comes, "{case}: two ticks");
        assert_eq!(radius != coarse.0, case != 3, "{case}");
        assert_eq!(ground.final_at(dir), matches!(case, 1 | 4), "{case}");
        // While the finer ground is made nobody waits for it.
        for _ in 0..20 {
            rig.tick(&mut ship);
            assert_eq!(says(&ground), (radius, false), "{case}: it is made");
        }
        let bodies = rig.work.bodies();
        while !bodies.lacking(false, 1).is_empty() | !bodies.now().coming.is_empty() {
            // (This rig decodes a tile in the tick that it is made in.)
            rig.answer_all();
            rig.tick(&mut ship);
            assert!(!says(&ground).1, "{case}: it was made");
        }
        rig.run(&mut ship);
        assert!(!says(&ground).1, "{case}: at the end");
        assert!(ground.final_at(dir), "{case}: at the end");
    }
}

/// ★ G-PAUSE-HOLDS, the provider's half: A PAUSED REALM LETS GO OF NO BODY'S GROUND. A hull falls toward the plain, and
/// the realm is paused for four hundred ticks: its ground is held to the end, and at the resume it is there at once. A
/// realm that goes on, and whose hull flew away, lets the ground go in that time.
///
/// PREDICTED before the build: FAILS (the ground leaves after two hundred ticks of the pause).
#[test]
fn g_pause_holds_a_paused_realm_lets_go_of_no_bodys_ground() {
    let world = small_world(&[]);
    let at = DVec3::X * (world.body.radius_m() + 505.0);
    for paused in [true, false] {
        let mut rig = dry_rig(&world);
        let tiles = trodden(&rig, at);
        stores(&mut rig, &tiles);
        let ground = ground_over(&world, &rig);
        let mut ship = Ship::default();
        rig.work.bodies().tread(at.to_array(), 0.0);
        for _ in 0..3 {
            rig.tick(&mut ship);
        }
        assert!(ground.final_at(DVec3::X));
        rig.paused = paused;
        for _ in 0..400 {
            rig.tick(&mut ship);
        }
        assert_eq!(ground.final_at(DVec3::X), paused);
        rig.paused = false;
        rig.work.bodies().tread(at.to_array(), 0.0);
        let (_, comes) = ground.read(DVec3::X, at.length());
        assert_eq!(comes, !paused, "at the resume");
    }
}

/// The realm's records of G-BODY-FIRST: it has all of them or none, none of them decodes, and it notes in which order
/// it is asked.
struct Noted {
    has: bool,
    looked: Vec<LKey>,
    read: Vec<LKey>,
}

impl Records for Noted {
    fn stands(&mut self, key: LKey) -> bool {
        self.looked.push(key);
        self.has
    }

    fn whole(&mut self, key: LKey) -> Option<Arc<[u8]>> {
        self.read.push(key);
        Some(b"no ground".to_vec().into())
    }
}

/// ★ G-BODY-FIRST: THE GROUND THAT SOMETHING TREADS ON GOES BEFORE THE GROUND UNDER THE PARKED CHILDREN, AND NEITHER
/// WAITS FOR EVER. A planet's shard starts and reads the ground under a fleet of parked hulls: a thousand tiles. A
/// walker steps out of a hull: its own tiles are here after two ticks. And while a crowd waits for more new ground than
/// a tick looks for, or reads, the last look and the last read of each tick are the hulls', and no other one.
///
/// PREDICTED before the build: FAILS (the walker's tiles come after all of the hulls'). ★ The part of the crowd was
/// restated when a tick began to look for 64 tiles (it had counted the hulls' looks under a crowd that one tick served
/// whole).
#[test]
fn g_body_first_a_trodden_ground_goes_before_the_parked_childrens_and_neither_starves() {
    let world = small_world(&[]);
    let fleet = (0..1_000).map(|n| fine(Face::NegY, n % 32, n / 32));
    let fleet: BTreeSet<LKey> = fleet.collect();
    let mut rig = dry_rig(&world);
    let at = DVec3::X * (world.body.radius_m() + 505.0);
    let tiles = trodden(&rig, at);
    stores(&mut rig, &tiles);
    let bodies = rig.work.bodies();
    bodies.keep(fleet.clone());
    bodies.tread(at.to_array(), 0.0);
    let ground = ground_over(&world, &rig);
    let mut ship = Ship::default();
    let ticks = (1..).find(|_| {
        rig.tick(&mut ship);
        ground.final_at(DVec3::X)
    });
    assert_eq!(ticks, Some(2), "two ticks after the step");
    // (The crowd stands on none of the fleet's ground.)
    let crowd: Vec<DVec3> = spiral(2_000, -0.5);
    let crowd: Vec<DVec3> = crowd.into_iter().map(|dir| dir * at.length()).collect();
    let new: BTreeSet<LKey> = crowd.iter().flat_map(|at| trodden(&rig, *at)).collect();
    assert!((new.len() > 25 * 64) & new.is_disjoint(&fleet));
    let lattice = world.body.macro_lattice().expect("a lattice");
    let (sea_m, rules) = (world.artifact.sea_m, rig.work.rules.clone());
    for has in [false, true] {
        let no_ground = |_: &_, _: LKey, _: &[u8]| None;
        let (rules, threaded) = (rules.clone(), false);
        let bodies =
            BodyGround::decoding_by(no_ground, &world.body, &lattice, sea_m, rules, threaded);
        let bodies = bodies.expect("the levels nest");
        bodies.keep(fleet.clone());
        for at in &crowd {
            bodies.tread(at.to_array(), 0.0);
        }
        for tick in 0..25 {
            let mut asked = Noted {
                has,
                looked: Vec::new(),
                read: Vec::new(),
            };
            let _ = bodies.serve(&nobody_looks(), &mut asked);
            let hulls = |keys: &[LKey]| keys.iter().position(|key| fleet.contains(key));
            let looked = (asked.looked.len(), hulls(&asked.looked));
            assert_eq!(looked, (64, Some(63)), "tick {tick}: the looks");
            let read = (asked.read.len(), hulls(&asked.read));
            let expected = if has { (8, Some(7)) } else { (0, None) };
            assert_eq!(read, expected, "tick {tick}: the reads");
        }
    }
}

/// ★ G-BODY-CROWD (the second review's point B1; written before its run): NOBODY WAITS LONG FOR A GROUND THAT MUST BE
/// MADE, however many bodies tread somewhere new. A hundred and fifty bodies step on land all over a planet in one
/// tick, and one pilot after them lands on a plain that nobody ever saw.
/// 1. The store has none of the crowd's land, over four hundred tiles: after twelve ticks nobody waits any more.
/// 2. The store has all of it, and the loader decodes nothing for now: the pilot does not wait for the crowd's records,
///    and each body of the crowd still waits, because its ground is on its way.
///
/// Example: the home planet's computer starts again with a thousand players on it. A pilot who lands in a new valley
/// goes on at once on the coarser ground there; the others wait for their own valleys, which the store has.
///
/// PREDICTED before the cure: FAILS at item 1 (some 60 ticks: each empty look takes one of the tick's eight reads).
/// (RUN with three hundred bodies and sixteen ticks: it FAILED, and PASSES with the cure.)
#[test]
fn g_body_crowd_nobody_waits_long_for_a_ground_that_must_be_made() {
    let world = small_world(&[]);
    // (All over the globe, but for the cap round the pilot's plain.)
    let crowd = spiral(150, -0.9);
    let pilot = DVec3::new(0.05, -1.0, 0.04).normalize();
    for stored in [false, true] {
        let mut rig = dry_rig(&world);
        let bodies = rig.work.bodies();
        let loader = bodies.plays_the_loader();
        let at = |dir: DVec3| dir * (world.body.radius_m() + 505.0);
        let all = crowd.iter().flat_map(|dir| trodden(&rig, at(*dir)));
        let all: BTreeSet<LKey> = all.collect();
        assert!((401..700).contains(&all.len()), "{} tiles", all.len());
        assert!(all.is_disjoint(&trodden(&rig, at(pilot)).into_iter().collect()));
        if stored {
            stores(&mut rig, &all.iter().copied().collect::<Vec<LKey>>());
        }
        let ground = ground_over(&world, &rig);
        let waits = |dir: &DVec3| ground.read(*dir, at(*dir).length()).1;
        let all_tread = || {
            for dir in crowd.iter().chain([&pilot]) {
                bodies.tread(at(*dir).to_array(), 0.0);
            }
        };
        all_tread();
        assert!(crowd.iter().chain([&pilot]).all(waits), "asked for");
        let mut ship = Ship::default();
        for _ in 0..12 {
            rig.tick(&mut ship);
            all_tread();
        }
        assert!(!waits(&pilot), "stored {stored}: the pilot goes on");
        let waiting = crowd.iter().filter(|dir| waits(dir)).count();
        assert_eq!(waiting, if stored { crowd.len() } else { 0 });
        // Then the loader works, and each body of the crowd gets its own ground.
        for _ in 0..all.len().div_ceil(8) + 2 {
            loader.decodes(usize::MAX);
            rig.tick(&mut ship);
            all_tread();
        }
        assert!(!crowd.iter().any(waits), "stored {stored}");
        assert_eq!(crowd.iter().all(|dir| ground.final_at(*dir)), stored);
    }
}

/// ★ G-BODY-NEVER (the second review's point B5; written before its run): NOBODY WAITS FOR A GROUND THAT CAN NEVER BE
/// MADE. A hull is parked over land whose finest tiles the laws cannot make: their solves give nothing.
/// 1. While the work tries, the ground there is not final, so the hull waits at its berth (ruling PH22).
/// 2. When the work gave up the 16 m tiles, the 128 m ground is the final one there, and the hull hears of it: the
///    patch is news, with the word of a ground that is not held.
/// 3. Where the 128 m tiles cannot be made either, the ground of the rows is the final one.
/// 4. In a run that holds the solves nothing is final: the ground comes in another run, and the hull waits (PH24).
///
/// Example: on a moon of 167 km the 128 m solve panics (RUN). A hull that parks there waited at its berth for as long
/// as the moon's computer ran.
///
/// PREDICTED before the cure: FAILS at item 2 (the ground is never final).
#[test]
fn g_body_never_a_ground_that_can_never_be_made_is_waited_for_by_nobody() {
    let world = small_world(&[]);
    let dir = DVec3::new(1.0, 0.12, 0.083).normalize();
    for (case, refuses) in [
        (1, Some(FineLevel::L2)),
        (2, Some(FineLevel::L1)),
        (3, None),
    ] {
        let mut rig = dry_rig(&world);
        rig.work.solves_held = refuses.is_none();
        let ground = ground_over(&world, &rig);
        let kept: Vec<u64> = ground.patches(dir).iter().map(|patch| patch.id).collect();
        ground.keep(&kept);
        let mut ship = Ship::default();
        let (mut news, mut was_final) = (Vec::new(), false);
        for _ in 0..200 {
            rig.tick(&mut ship);
            let changed = ground.changed();
            let is_final = ground.final_at(dir);
            // (Whoever waits asks again when a patch under it is news.)
            assert!(!is_final | was_final | !changed.is_empty(), "case {case}");
            news.extend(changed);
            was_final = is_final;
            while !rig.given.is_empty() {
                match &rig.given[0] {
                    Job::Solve(key, ..) if Some(key.0) == refuses => {
                        let nothing = nothing_from(&rig.given.remove(0));
                        rig.answers.send(nothing).expect("the provider listens");
                    }
                    _ => rig.answer(0),
                }
            }
        }
        assert_eq!(was_final, case != 3, "case {case}");
        let not_held: Vec<u64> = news.iter().filter(|p| p.word == 0).map(|p| p.id).collect();
        let is_fine = |id: &&u64| **id >> 61 == u64::from(FineLevel::L2.id());
        let fine: Vec<u64> = kept.iter().filter(is_fine).copied().collect();
        let expected = match case {
            1 => fine,
            2 => kept,
            _ => Vec::new(),
        };
        assert_eq!(BTreeSet::from_iter(not_held), BTreeSet::from_iter(expected));
        let stands: Vec<Patch> = ground.patches(dir);
        let is_held = |level: FineLevel| {
            let mut of = stands
                .iter()
                .filter(|p| p.id >> 61 == u64::from(level.id()));
            of.all(|patch| patch.word != 0)
        };
        assert!(!is_held(FineLevel::L2), "case {case}");
        assert_eq!(is_held(FineLevel::L1), case == 1, "case {case}");
        assert!(ground.radius_m(dir).is_some(), "some ground answers");
    }
}

/// ★ G-BODY-LOADER: THE LOADER HOLDS FEW RECORDS, SO A WALKER'S GROUND WAITS FOR FEW OTHERS. The store has the ground
/// under sixty parked hulls, and the loader decodes nothing yet: two ticks' reads wait with it and no more. Then a
/// walker steps out of a hull, and the loader decodes four records a tick: the walker's ground is on its way, and it is
/// here after eight ticks at most. A ground that the work makes is on its way from then on until it is decoded. And
/// where the 16 m ground is here, nobody waits for the 128 m ground under it.
///
/// PREDICTED before its first run: PASSES; with no bound the walker waits for some seventeen ticks (the control).
#[test]
fn g_body_loader_a_slow_loader_holds_few_records_and_a_walkers_ground_is_here_soon() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let bodies = rig.work.bodies();
    let loader = bodies.plays_the_loader();
    let fleet: Vec<LKey> = (0..60).map(|n| fine(Face::NegY, n % 32, n / 32)).collect();
    let [walker, maker] = [DVec3::X, DVec3::NEG_Z];
    let at = |dir: DVec3| dir * (world.body.radius_m() + 505.0);
    let tiles = trodden(&rig, at(walker));
    stores(&mut rig, &fleet);
    stores(&mut rig, &tiles);
    let ground = ground_over(&world, &rig);
    let comes = |dir: DVec3| ground.read(dir, at(dir).length()).1;
    let mut ship = Ship::default();
    bodies.keep(fleet.into_iter().collect());
    for _ in 0..10 {
        rig.tick(&mut ship);
        assert!(loader.waiting() <= 16, "two ticks' reads");
    }
    assert_eq!(loader.waiting(), 16);
    bodies.tread(at(walker).to_array(), 0.0);
    let ticks = (1..).find(|_| {
        loader.decodes(4);
        rig.tick(&mut ship);
        let is_here = ground.final_at(walker);
        assert_eq!(comes(walker), !is_here, "on its way until it is here");
        is_here
    });
    assert!(ticks <= Some(8), "{ticks:?} ticks");
    // The store lacks the ground at the other place, so nobody waits for it, until the work made it.
    bodies.tread(at(maker).to_array(), 0.0);
    for _ in 0..4 {
        loader.decodes(usize::MAX);
        rig.tick(&mut ship);
    }
    assert!(!comes(maker) & !ground.final_at(maker));
    let made = |rig: &Rig, tiles: Vec<LKey>| {
        for key in tiles {
            let record = rig.truth().record(FineForm::Finished, key);
            let record: Arc<[u8]> = record.expect("no lake reaches it").into();
            bodies.made(key, word_of(&record), &record);
        }
    };
    made(&rig, trodden(&rig, at(maker)));
    for _ in 0..3 {
        assert!(comes(maker), "it is made, and not decoded");
        rig.tick(&mut ship);
    }
    loader.decodes(usize::MAX);
    rig.tick(&mut ship);
    assert!(ground.final_at(maker) & !comes(maker));
    // The store has the 16 m ground of the third place alone, and the work makes the 128 m ground under it.
    let is_coarse = |key: &LKey| key.0 == FineLevel::L1;
    let (coarse, whole): (Vec<LKey>, Vec<LKey>) =
        trodden(&rig, at(DVec3::Y)).into_iter().partition(is_coarse);
    stores(&mut rig, &whole);
    bodies.tread(at(DVec3::Y).to_array(), 0.0);
    for _ in 0..4 {
        loader.decodes(usize::MAX);
        rig.tick(&mut ship);
    }
    assert!(ground.final_at(DVec3::Y) & !comes(DVec3::Y));
    made(&rig, coarse);
    for _ in 0..3 {
        assert!(loader.waiting() > 0, "the 128 m ground is on its way");
        assert!(!comes(DVec3::Y), "and nobody waits for it");
        rig.tick(&mut ship);
    }
}

/// ★ G-BODY-GUARD: A RECORD WHOSE DECODE PANICS COSTS THAT RECORD ALONE. Two hulls stand on two tiles, and the decode
/// of the first tile's record panics: that tile is torn, so the work makes it again, and the second one is here. So it
/// is on the book's own thread, and in a book with none.
///
/// PREDICTED before its first run: PASSES; with no guard the test itself dies, and on the thread the second tile never
/// comes (the control). (RUN: of 60 000 damaged records none made the true decode panic.)
#[test]
fn g_body_guard_a_decode_that_panics_costs_that_record_alone() {
    let world = small_world(&[]);
    let rig = dry_rig(&world);
    let [faulty, sound] = [0, 1].map(|tx| fine(Face::NegY, tx, 0));
    let record = rig.truth().record(FineForm::Finished, sound);
    let record: Arc<[u8]> = record.expect("no lake reaches it").into();
    let word = word_of(&record);
    /// Two records: the faulty tile's, and every other one's.
    struct Two(LKey, Arc<[u8]>, Arc<[u8]>);
    impl Records for Two {
        fn stands(&mut self, _: LKey) -> bool {
            true
        }
        fn whole(&mut self, key: LKey) -> Option<Arc<[u8]>> {
            Some(Arc::clone(if key == self.0 { &self.1 } else { &self.2 }))
        }
    }
    let mut records = Two(faulty, b"a played fault".to_vec().into(), record);
    let lattice = world.body.macro_lattice().expect("a lattice");
    for threaded in [false, true] {
        let bodies = BodyGround::decoding_by(
            |levels, key, record| {
                assert_ne!(record, b"a played fault");
                load(levels, key, record)
            },
            &world.body,
            &lattice,
            world.artifact.sea_m,
            rig.work.rules.clone(),
            threaded,
        );
        let bodies = bodies.expect("the levels nest");
        bodies.keep(BTreeSet::from([faulty, sound]));
        let mut torn = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while torn.is_empty() | bodies.word(sound).is_none() {
            assert!(std::time::Instant::now() < deadline, "the thread goes on");
            torn.extend(bodies.serve(&nobody_looks(), &mut records));
            std::thread::yield_now();
        }
        assert_eq!(torn, [faulty], "with a thread: {threaded}");
        assert_eq!(bodies.word(sound), Some(word));
        assert_eq!(bodies.lacking(true, 8), [faulty], "it is made again");
        bodies.checks();
    }
}
