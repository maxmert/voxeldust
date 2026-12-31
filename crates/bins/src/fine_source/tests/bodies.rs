//! ★ THE GROUND UNDER THE REALM'S BODIES, THE PROVIDER'S HALF OF RULE W (F8-15d, ruling PH83; the step 1 plan's §3.122;
//! each gate and its prediction were written before its run): a body's step waits while the finer ground under it is on
//! its way from the realm's own store, so what the ground says about that must be so.

use super::cells::{Disk, NOBODY_LOOKS, rough_bodies};
use super::gates::*;
use super::reads::fine_ones;
use super::*;
use crate::body_ground::{BodyGround, Records, Source, load, word_of};
use crate::ground::ShardGround;
use vd_core::glam::DVec3;
use vd_sim::stub::built_store::{FinePart, encode_fine_part};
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

/// The tiles that a body at `at` can need: those of the finest level, the nearest one first, and the coarser ones that stand in where one of them lacks.
pub(super) fn trodden(rig: &Rig, at: DVec3) -> Vec<LKey> {
    needs(&rig.work.rules, &rig.work.bodies(), at)
}

/// The same, by the rules of the places and the bodies' book.
pub(super) fn needs(rules: &PlaceRules, bodies: &BodyGround, at: DVec3) -> Vec<LKey> {
    let name = rules.tread(at.to_array(), at.length(), 0.0).into_iter();
    let finest = name.flat_map(|name| place_of(rules, name).tiles.to_vec());
    let mut all: Vec<LKey> = finest.filter_map(key_of).collect();
    let under: BTreeSet<LKey> = all.iter().flat_map(|key| bodies.under(*key)).collect();
    all.extend(under);
    all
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
/// 4. The store has the 16 m tiles alone: once they are here the finest ground answers.
///
/// ★ G-FINEST 1 (F8-17a, rule (z); the step 1 plan's §3.127): where the finest ground is here nobody needs the 128 m tiles under it, whether the store has
/// them (1) or not (4). ★ G-FINEST 2: where it lacks (2, 3) the 128 m ones are asked for in the tick in which that is known, so nobody stands on
/// the rows in between. ★ G-FINEST 3: and when it was made at last, they leave.
///
/// For a body over every ground it is never on its way; and a read gives the height that every other reader gets.
///
/// PREDICTED before the build: FAILS at item 1 (the ground says that nothing is on its way). G-FINEST, before its build: FAILS at item 1 (the book holds the
/// 128 m tiles too).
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
        let bodies = rig.work.bodies();
        let needs_coarse = || {
            let mut coarse = tiles.iter().filter(|(level, _)| *level == FineLevel::L1);
            coarse.any(|key| bodies.needs(*key))
        };
        bodies.tread(at.to_array(), 0.0);
        rig.steps = vec![at.to_array()];
        assert_eq!(says(&ground), (coarse.0, true), "{case}: asked for");
        assert!(!needs_coarse(), "[G-FINEST] {case}: asked for");
        rig.tick(&mut ship);
        assert_eq!(says(&ground), (coarse.0, case != 3), "{case}: one tick");
        rig.tick(&mut ship);
        let (radius, comes) = says(&ground);
        assert!(!comes, "{case}: two ticks");
        assert_eq!(radius != coarse.0, case != 3, "{case}");
        assert_eq!(ground.final_at(dir), matches!(case, 1 | 4), "{case}");
        assert_eq!(needs_coarse(), matches!(case, 2 | 3), "[G-FINEST] {case}");
        // While the finer ground is made nobody waits for it.
        for _ in 0..20 {
            rig.tick(&mut ship);
            assert_eq!(says(&ground), (radius, false), "{case}: it is made");
        }
        while !bodies.lacking(false, 1).is_empty() | !bodies.now().coming().is_empty() {
            // (This rig decodes a tile in the tick that it is made in.)
            rig.answer_all();
            rig.tick(&mut ship);
            assert!(!says(&ground).1, "{case}: it was made");
        }
        rig.run(&mut ship);
        assert!(!says(&ground).1, "{case}: at the end");
        assert!(ground.final_at(dir), "{case}: at the end");
        assert!(!needs_coarse(), "[G-FINEST] {case}: at the end");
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
    fn stands(&mut self, key: LKey) -> Said<()> {
        self.looked.push(key);
        Said::of(self.has.then_some(()))
    }

    fn source(&mut self, key: LKey) -> Option<Source> {
        self.read.push(key);
        Some(Source::Here(b"no ground".to_vec().into()))
    }
}

/// ★ G-BODY-FIRST: THE GROUND THAT SOMETHING TREADS ON GOES BEFORE THE GROUND UNDER THE PARKED CHILDREN, AND NEITHER
/// WAITS FOR EVER. A planet's shard starts and reads the ground under a fleet of parked hulls: a thousand tiles. A
/// walker steps out of a hull: its own tiles are here after two ticks. And while a crowd waits for more new ground than
/// a tick looks for, or loads, each eighth look and each eighth load are the hulls', and no other one.
///
/// PREDICTED before the build: FAILS (the walker's tiles come after all of the hulls'). ★ The part of the crowd was
/// restated when a tick began to look for 64 tiles (it had counted the hulls' looks under a crowd that one tick served
/// whole), and again with rule (s) of F8-17a (256 looks and 32 loads, and each eighth one counted over all ticks: it was one of a tick's
/// eight reads, and one of its 64 looks).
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
    bodies.keeps_these(fleet.clone());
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
    assert!((new.len() > 8 * 256) & new.is_disjoint(&fleet));
    let lattice = world.body.macro_lattice().expect("a lattice");
    let (sea_m, rules) = (world.artifact.sea_m, rig.work.rules.clone());
    for has in [false, true] {
        let no_ground = |_: &_, _: LKey, _: &[u8]| None;
        let (rules, threaded) = (rules.clone(), false);
        let bodies =
            BodyGround::decoding_by(no_ground, &world.body, &lattice, sea_m, rules, threaded);
        let bodies = bodies.expect("the levels nest");
        bodies.keeps_these(fleet.clone());
        for at in &crowd {
            bodies.tread(at.to_array(), 0.0);
        }
        for tick in 0..8 {
            let mut asked = Noted {
                has,
                looked: Vec::new(),
                read: Vec::new(),
            };
            let _ = bodies.serve(&nobody_looks(), &mut asked);
            let hulls = |keys: &[LKey]| -> Vec<usize> {
                let places = (0..keys.len()).filter(|n| fleet.contains(&keys[*n]));
                places.collect()
            };
            let each_eighth = |count: usize| (7..count).step_by(8).collect::<Vec<usize>>();
            let looked = (asked.looked.len(), hulls(&asked.looked));
            assert_eq!(looked, (256, each_eighth(256)), "tick {tick}: the looks");
            let read = (asked.read.len(), hulls(&asked.read));
            let loads = if has { 32 } else { 0 };
            assert_eq!(read, (loads, each_eighth(loads)), "tick {tick}: the loads");
        }
    }
}

/// ★ G-BODY-CROWD (the second review's point B1; written before its run): NOBODY WAITS LONG FOR A GROUND THAT MUST BE
/// MADE, however many bodies tread somewhere new. Six hundred bodies step on land all over a planet in one
/// tick, and one pilot after them lands on a plain that nobody ever saw.
/// 1. The store has none of the crowd's land, over six hundred tiles: after four ticks nobody waits any more.
/// 2. The store has all of it, and the loader decodes nothing for now: the pilot does not wait for the crowd's records,
///    and each body of the crowd still waits, because its ground is on its way.
///
/// Example: the home planet's computer starts again with a thousand players on it. A pilot who lands in a new valley
/// goes on at once on the coarser ground there; the others wait for their own valleys, which the store has.
///
/// PREDICTED before the cure: FAILS at item 1 (some 60 ticks: each empty look takes one of the tick's eight reads).
/// (RUN with three hundred bodies and sixteen ticks: it FAILED, and PASSES with the cure. ★ RESTATED with rule (s) of F8-17a: a hundred and fifty bodies and
/// twelve ticks before it.)
#[test]
fn g_body_crowd_nobody_waits_long_for_a_ground_that_must_be_made() {
    let world = small_world(&[]);
    // (All over the globe, but for the cap round the pilot's plain, as wide as the 128 m tiles there.)
    let crowd = spiral(600, -0.7);
    let pilot = DVec3::new(0.05, -1.0, 0.04).normalize();
    for stored in [false, true] {
        let mut rig = dry_rig(&world);
        let bodies = rig.work.bodies();
        let loader = bodies.plays_the_loader();
        let at = |dir: DVec3| dir * (world.body.radius_m() + 505.0);
        let all = crowd.iter().flat_map(|dir| trodden(&rig, at(*dir)));
        let all: BTreeSet<LKey> = all.collect();
        assert!((601..1_000).contains(&all.len()), "{} tiles", all.len());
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
        for _ in 0..4 {
            rig.tick(&mut ship);
            all_tread();
        }
        assert!(!waits(&pilot), "stored {stored}: the pilot goes on");
        let waiting = crowd.iter().filter(|dir| waits(dir)).count();
        assert_eq!(waiting, if stored { crowd.len() } else { 0 });
        // Then the loader works, and each body of the crowd gets its own ground.
        for _ in 0..all.len().div_ceil(32) + 2 {
            loader.loads(usize::MAX, None);
            rig.tick(&mut ship);
            all_tread();
        }
        assert!(!crowd.iter().any(waits), "stored {stored}");
        assert_eq!(crowd.iter().all(|dir| ground.final_at(*dir)), stored);
    }
}

/// ★ G-BODY-CROWD 2 (F8-17a, rule (s); the step 1 plan's §3.127; an independent reader ran the text before red): A CROWD OVER GROUND THAT THE REALM HAS WALKS
/// ON SOON, HOWEVER MANY THEY ARE. Behind a start of the planet's computer seven hundred people step, each at a place of their own. The disk is asked once about
/// each tile, and only whether it stands: nothing is read before a loader takes it. Each tile goes to a loader once, thirty-two a tick; and two ticks after
/// the last one went all of them stand on their finest ground. The tick itself reads nothing that the disk must fetch (but for the list of the far lakes, once at the
/// start, as in G-NOTHING-COLD).
///
/// **Example.** The home planet's computer starts again with seven hundred players on foot. After a second and a half all of them walk.
///
/// PREDICTED before its run: PASSES. On the text before, each record was read for the tick into a memory with a bound; past that bound none of them ever landed.
#[test]
fn g_body_crowd_over_ground_that_the_realm_has_walks_on_soon() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let at = |dir: DVec3| dir * (world.body.radius_m() + 505.0);
    let crowd = spiral(700, -1.0);
    let tiles = crowd
        .iter()
        .flat_map(|dir| fine_ones(&trodden(&rig, at(*dir))));
    let tiles: BTreeSet<LKey> = tiles.collect();
    assert!(tiles.len() > 600, "{} tiles", tiles.len());
    stores(&mut rig, &tiles.iter().copied().collect::<Vec<LKey>>());
    let mut rig = rig.starts_again(&world);
    rig.plays_the_disk();
    rig.steps = crowd.iter().map(|dir| at(*dir).to_array()).collect();
    let ground = ground_over(&world, &rig);
    let list = far_lakes_key(rig.work.inputs[0]);
    let (mut asked, mut loads) = (Vec::new(), 0);
    let mut ship = Ship::default();
    let ticks = (1..200).find(|tick| {
        rig.tick(&mut ship);
        let store = rig.store.as_ref().expect("a store");
        let at_start: &[Vec<u8>] = &[list.clone()][usize::from(*tick > 1)..];
        assert_eq!(store.cold_reads().0, at_start, "tick {tick}");
        loads += rig.loads(usize::MAX);
        asked.extend(rig.disk_says().into_iter().flatten());
        crowd.iter().all(|dir| ground.final_at(*dir))
    });
    assert_eq!(ticks, Some(tiles.len().div_ceil(32) + 2), "[G-BODY-CROWD]");
    let warms = asked.iter().filter(|question| question.warms).count();
    let once = (asked.len(), warms, loads);
    assert_eq!(once, (tiles.len(), 0, tiles.len()), "[G-BODY-CROWD]");
}

/// ★ G-BODY-TICKET (F8-17a, rule (s)): THE NEWEST RECORD OF A TILE LANDS, WHICHEVER A LOADER ENDS FIRST. A ship is parked on a tile, and a loader has its record.
/// Meanwhile the work makes the tile again, and the other loader has that record. The newer ground is here once, whichever loader ends first, and the older one never
/// is: the ship hears of the newer one alone. And where the realm takes the record back while a loader has it, nothing lands, and the tile is work.
///
/// PREDICTED before its run: PASSES; and FAILS where each answer of a loader lands.
#[test]
fn g_body_ticket_the_newest_record_of_a_tile_lands() {
    let world = small_world(&[]);
    let berth = fine(Face::PosX, 5, 9);
    let [older, newer]: [Arc<[u8]>; 2] = [2, 4].map(|content| vec![content].into());
    for (is_backwards, is_lost) in [(false, false), (true, false), (false, true)] {
        let case = format!("backwards: {is_backwards}, taken back: {is_lost}");
        let bodies = rough_bodies(&world);
        let loader = bodies.plays_the_loader();
        let mut disk = Disk([(berth, older[0])].into());
        bodies.keeps_these([berth].into());
        assert_eq!(bodies.serve(&NOBODY_LOOKS, &mut disk), []);
        assert_eq!(
            loader.waiting(),
            1,
            "{case}: the older one is with a loader"
        );
        if is_lost {
            disk.0.clear();
            bodies.lost(berth);
        } else {
            disk.0.insert(berth, newer[0]);
            bodies.made(berth, word_of(&newer), &newer);
        }
        let ended = if is_backwards {
            loader.loads_backwards()
        } else {
            loader.loads(usize::MAX, None)
        };
        assert_eq!(ended, 2 - usize::from(is_lost), "{case}");
        assert_eq!(bodies.serve(&NOBODY_LOOKS, &mut disk), []);
        let (word, lacks) = if is_lost {
            (Patch::UNKNOWN, vec![berth])
        } else {
            (word_of(&newer), Vec::new())
        };
        assert_eq!(bodies.take_changed(), [(berth, word)], "{case}: the news");
        let here = (!is_lost).then_some(word);
        assert_eq!(bodies.word(berth), here, "{case}: what is here");
        assert_eq!(bodies.lacking(true, 8), lacks, "{case}: what is work");
        bodies.checks();
    }
}

/// ★ G-BODY-TORN (F8-17a, rule (s)): A RECORD THAT A LOADER CANNOT TAKE IS MADE AGAIN, AND NOBODY WAITS FOR IT FOR GOOD. The disk said that the tile under a parked ship
/// stands, and the tile went to a loader. When the loader reads it, the rows are gone; or the second of its two rows is missing; or its bytes are no ground. A tick later the
/// tile is work for the provider, with nobody who looks at the planet; then the ship stands on the new ground, and the store has the new record whole.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_body_torn_a_record_that_a_loader_cannot_take_is_made_again() {
    let world = small_world(&[]);
    let berth = fine(Face::PosX, 12, 9);
    for case in ["the rows are gone", "a row is missing", "no ground"] {
        let mut rig = dry_rig(&world);
        stores(&mut rig, &[berth]);
        rig.plays_the_disk();
        let bodies = rig.work.bodies();
        bodies.keeps_these([berth].into());
        let mut ship = Ship::default();
        rig.tick(&mut ship);
        assert_eq!(rig.disk_answers(), 1, "{case}: whether it stands");
        rig.tick(&mut ship);
        let truth = rig.truth().record(FineForm::Finished, berth);
        let truth = truth.expect("no lake reaches it");
        let at = rig.place_of(FineForm::Finished, berth);
        let store = rig.store.as_mut().expect("a store");
        let row = |parts: u32, bytes: &[u8]| -> Bytes {
            let bytes = bytes.to_vec();
            let part = FinePart {
                part: 0,
                parts,
                bytes,
            };
            encode_fine_part(&part).into()
        };
        match case {
            "the rows are gone" => store.delete(&fine_key(&at)),
            "a row is missing" => store.put(&fine_key(&at), &row(2, &truth)),
            _ => store.put(&fine_key(&at), &row(1, b"no ground")),
        }
        store.commit();
        store.flush();
        assert_eq!(rig.disk_answers(), 1, "{case}: a loader reads it");
        assert!(bodies.now().coming().contains(&berth), "{case}");
        rig.tick(&mut ship);
        assert_eq!(bodies.lacking(true, 8), [berth], "[G-BODY-TORN] {case}");
        let _ = rig.disk_run(&mut ship);
        assert_eq!(bodies.word(berth), Some(word_of(&truth)), "{case}");
        let store = rig.store.as_mut().expect("a store");
        store.flush();
        assert_eq!(read_fine_record(store, &at), Ok(Some(truth)), "{case}");
    }
}

/// ★ G-LOADERS (F8-17a, rule (s)): THE BOOK'S OWN TWO THREADS READ THE REALM'S STORE. A hundred ships are parked over ground that a real store has: each tile is here, with
/// the word of its record. Then the store closes while twenty more tiles are with the threads: the threads end, the realm's tick goes on, and the store
/// opens again.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_loaders_the_books_own_threads_read_the_store() {
    use vd_core::store_stamp::{StoreRole, StoreStamp};
    use vd_io_prod::store::{RedbStore, StoreTuning};
    /// The realm's store has each tile's record.
    struct OnDisk<'a>(&'a Rig);
    impl Records for OnDisk<'_> {
        fn stands(&mut self, _: LKey) -> Said<()> {
            Said::Here(())
        }
        fn source(&mut self, key: LKey) -> Option<Source> {
            Some(Source::OnDisk(self.0.place_of(FineForm::Finished, key)))
        }
    }
    let world = small_world(&[]);
    let rig = dry_rig(&world);
    let folder = std::env::temp_dir().join(format!("vd-body-ground-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder of its own");
    let open = || {
        let stamp = StoreStamp::new(StoreRole::RealmStore, 1, vd_core::EpochId(0), &[1.0]);
        let path = folder.join("ground.redb");
        let opened = RedbStore::open(&path, StoreTuning::default(), stamp);
        opened.expect("a store").0
    };
    let mut store = open();
    let tiles = (0..120).map(|n| fine(Face::NegY, n % 32, n / 32));
    let mut words = BTreeMap::new();
    for key in tiles {
        let record = rig.truth().record(FineForm::Finished, key);
        let record = record.expect("no lake reaches it");
        write_fine_record(&mut store, &rig.place_of(FineForm::Finished, key), &record);
        words.insert(key, word_of(&record));
    }
    store.commit();
    store.flush();
    let lattice = world.body.macro_lattice().expect("a lattice");
    let (sea_m, rules) = (world.artifact.sea_m, rig.work.rules.clone());
    let bodies = BodyGround::new(&world.body, &lattice, sea_m, rules, true);
    let bodies = bodies.expect("the levels nest");
    bodies.reads_by(&store.reader());
    bodies.keeps_these(words.keys().copied().take(100).collect());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !bodies.now().coming().is_empty() {
        assert!(std::time::Instant::now() < deadline, "the threads read");
        let torn = bodies.serve(&nobody_looks(), &mut OnDisk(&rig));
        assert_eq!(torn, []);
        std::thread::yield_now();
    }
    for (key, word) in words.iter().take(100) {
        assert_eq!(bodies.word(*key), Some(*word), "[G-LOADERS] {key:?}");
    }
    bodies.keeps_these(words.keys().copied().collect());
    let _ = bodies.serve(&nobody_looks(), &mut OnDisk(&rig));
    drop(store);
    let _ = bodies.serve(&nobody_looks(), &mut OnDisk(&rig));
    bodies.checks();
    drop(open());
    std::fs::remove_dir_all(&folder).expect("its own folder goes");
}

/// ★ G-FINEST 4 (F8-17a, rule (z)): A PARKED SHIP WHOSE FINEST GROUND LACKS CALLS NO COARSER ONE. It waits at its berth for the final ground (PH22), so no coarser ground would help
/// it. Somebody walks by: they need the coarser ground meanwhile, and it goes with them. The ship's own tiles are asked for the whole time.
///
/// **Example.** Eight hundred ships wait at their berths behind the start of a planet's computer, and somebody makes the ground under them. Each of them asks for a tile
/// of the 16 m ground, and not for the four times larger memory of the ground under that too.
///
/// PREDICTED before its run: PASSES; and FAILS where each needed tile that lacks calls the coarser ones.
#[test]
fn g_finest_a_parked_ship_calls_no_coarser_ground() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let at = directions()[1] * (world.body.radius_m() + 505.0);
    let is_coarse = |key: &LKey| key.0 == FineLevel::L1;
    let (coarse, finest): (Vec<LKey>, Vec<LKey>) =
        trodden(&rig, at).into_iter().partition(is_coarse);
    let bodies = rig.work.bodies();
    let needed =
        |tiles: &[LKey]| -> BTreeSet<bool> { tiles.iter().map(|key| bodies.needs(*key)).collect() };
    bodies.keeps_these(finest.iter().copied().collect());
    let mut ship = Ship::default();
    for _ in 0..5 {
        rig.tick(&mut ship);
        assert_eq!(needed(&coarse), [false].into(), "[G-FINEST] the ship");
    }
    assert_eq!(bodies.lacking(true, 100).len(), finest.len());
    bodies.tread(at.to_array(), 0.0);
    assert_eq!(needed(&coarse), [true].into(), "[G-FINEST] somebody treads");
    let left = (0..100).position(|_| {
        rig.tick(&mut ship);
        needed(&coarse) == [false].into()
    });
    let left = left.expect("it goes with them");
    assert!((50..=80).contains(&left), "[G-FINEST] {left} ticks");
    assert_eq!(needed(&finest), [true].into(), "the ship waits on");
}

/// ★ G-BODY-LOST 2 (F8-17a, rule (x)): A GROUND THAT CHANGED WHILE SOMEBODY STOOD ON THE OLDER ONE IS NEWS WHEN THEY LEAVE. A walker's tile is here, and a ship rests on it by its word
/// alone. Then one of three things happens to the tile, and the walker leaves.
/// 1. The realm takes its record back, and this run makes no new one: at the walker's leaving the ship hears that its ground is not known, so it asks for it.
/// 2. It is made again, and no loader ended with it when the walker leaves: the ship hears the word of the newer ground.
/// 3. It is made again and is here before the walker leaves: the ship hears that at once, and then nothing more.
///
/// **Example.** A lake drains while a player stands at the shore beside a parked ship. The player walks on, and the ship comes down onto the new shore.
///
/// PREDICTED before its run: PASSES; and FAILS at 1 and at 2 on the text before, which said nothing at a walker's leaving.
#[test]
fn g_body_lost_a_changed_ground_is_news_when_its_last_holder_leaves() {
    let world = small_world(&[]);
    let at = directions()[1] * (world.body.radius_m() + 505.0);
    let rules = provider(&world, false).rules.clone();
    let [older, newer]: [Arc<[u8]>; 2] = [2, 4].map(|content| vec![content].into());
    for case in 1..=3 {
        let bodies = rough_bodies(&world);
        let loader = bodies.plays_the_loader();
        let tile = needs(&rules, &bodies, at)[0];
        let mut disk = Disk([(tile, older[0])].into());
        let news_of = |disk: &mut Disk, ticks: usize| -> Vec<u64> {
            let all = (0..ticks).flat_map(|_| {
                assert_eq!(bodies.serve(&NOBODY_LOOKS, disk), []);
                bodies.checks();
                bodies.take_changed()
            });
            all.filter(|(key, _)| *key == tile)
                .map(|(_, word)| word)
                .collect()
        };
        bodies.tread(at.to_array(), 0.0);
        assert_eq!(news_of(&mut disk, 1), [0; 0]);
        loader.loads(usize::MAX, None);
        assert_eq!(news_of(&mut disk, 1), [word_of(&older)]);
        if case == 1 {
            disk.0.clear();
            bodies.lost(tile);
        } else {
            disk.0.insert(tile, newer[0]);
            bodies.made(tile, word_of(&newer), &newer);
        }
        if case == 3 {
            loader.loads(usize::MAX, None);
        }
        let [at_once, at_leaving] = [1, 100].map(|ticks| news_of(&mut disk, ticks));
        let expected = match case {
            1 => [vec![], vec![Patch::UNKNOWN]],
            2 => [vec![], vec![word_of(&newer)]],
            _ => [vec![word_of(&newer)], vec![]],
        };
        assert_eq!([at_once, at_leaving], expected, "[G-BODY-LOST] {case}");
        assert_eq!(bodies.word(tile), None, "nobody holds it any more");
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
        // (As the realm's stand does it: the hull keeps what its final ground is made of, and at each change under it it asks again.)
        let (mut kept, is_here) = ground.final_ground(&[dir]);
        assert!(!is_here);
        ground.keep(&kept, &[]);
        let mut ship = Ship::default();
        let (mut news, mut was_final) = (Vec::new(), false);
        for _ in 0..200 {
            rig.tick(&mut ship);
            let changed = ground.changed();
            let is_final = ground.final_at(dir);
            // (Whoever waits asks again when a patch under it is news.)
            assert!(!is_final | was_final | !changed.is_empty(), "case {case}");
            if !changed.is_empty() {
                let (needs, is_here) = ground.final_ground(&[dir]);
                assert_eq!(is_here, is_final, "case {case}");
                let more: Vec<u64> = needs
                    .iter()
                    .filter(|id| !kept.contains(id))
                    .copied()
                    .collect();
                assert_eq!(needs.len(), kept.len() + more.len(), "case {case}");
                ground.keep(&more, &[]);
                kept = needs;
            }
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

/// ★ G-BODY-LOADER: THE LOADER HAS FEW TILES AT ONE TIME, SO A WALKER'S GROUND WAITS FOR FEW OTHERS. The store has the ground
/// under sixty parked hulls, and the loader decodes nothing yet: thirty-two tiles wait with it and no more. Then a
/// walker steps out of a hull, and the loader decodes four records a tick: the walker's ground is on its way, and it is
/// here after nine ticks. A ground that the work makes is on its way from then on until it is decoded. And
/// where the 16 m ground is here, nobody needs the 128 m ground under it, also when the work makes it.
///
/// PREDICTED before its first run: PASSES; with no bound the walker waits for some seventeen ticks (the control). (★ RESTATED with rules (s) and (z) of
/// F8-17a: it was sixteen tiles and eight ticks, and the 128 m ground came too.)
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
    bodies.keeps_these(fleet.into_iter().collect());
    for _ in 0..10 {
        rig.tick(&mut ship);
        assert!(loader.waiting() <= 32, "what the loader has at one time");
    }
    assert_eq!(loader.waiting(), 32);
    bodies.tread(at(walker).to_array(), 0.0);
    let ticks = (1..).find(|_| {
        loader.loads(4, None);
        rig.tick(&mut ship);
        let is_here = ground.final_at(walker);
        assert_eq!(comes(walker), !is_here, "on its way until it is here");
        is_here
    });
    assert_eq!(ticks, Some(9), "the thirty-two before it, four a tick");
    // The store lacks the ground at the other place, so nobody waits for it, until the work made it.
    bodies.tread(at(maker).to_array(), 0.0);
    for _ in 0..4 {
        loader.loads(usize::MAX, None);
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
    loader.loads(usize::MAX, None);
    rig.tick(&mut ship);
    assert!(ground.final_at(maker) & !comes(maker));
    // The store has the 16 m ground of the third place alone, and the work makes the 128 m ground under it.
    let is_coarse = |key: &LKey| key.0 == FineLevel::L1;
    let (coarse, whole): (Vec<LKey>, Vec<LKey>) =
        trodden(&rig, at(DVec3::Y)).into_iter().partition(is_coarse);
    stores(&mut rig, &whole);
    bodies.tread(at(DVec3::Y).to_array(), 0.0);
    for _ in 0..4 {
        loader.loads(usize::MAX, None);
        rig.tick(&mut ship);
    }
    assert!(ground.final_at(DVec3::Y) & !comes(DVec3::Y));
    made(&rig, coarse);
    for _ in 0..3 {
        assert_eq!(loader.waiting(), 0, "nobody needs the 128 m ground");
        assert!(!comes(DVec3::Y), "and nobody waits for it");
        rig.tick(&mut ship);
    }
}

/// ★ G-BODY-AGAIN (F8-17a, the step 1 plan's §3.127, rules (b) and (s)): WHAT THE DISK WAS ASKED IS ASKED AGAIN AT EACH TICK, UNTIL ITS ANSWER IS USED. The disk
/// says twice that it does not know yet whether the tile stands; at the third tick a loader has it, and it is here a tick later.
///
/// **Example.** A ship is parked over a valley that nobody saw for a week, and the disk of the planet's computer is busy for a tenth of a second.
///
/// PREDICTED: PASSES; and FAILS where such a tile is not asked for again (it never comes, and the ship waits for ever). (★ RESTATED with rule (s): the tick asked
/// for the whole record too, and it had to be at hand when the tile's turn came.)
#[test]
fn g_body_again_what_the_disk_did_not_answer_yet_is_asked_again() {
    let world = small_world(&[]);
    let rig = dry_rig(&world);
    let berth = fine(Face::NegY, 0, 0);
    let record = rig.truth().record(FineForm::Finished, berth);
    let record: Arc<[u8]> = record.expect("no lake reaches it").into();
    /// The one record, and how often the disk is asked before it says that it stands.
    struct Slow(Arc<[u8]>, u32);
    impl Records for Slow {
        fn stands(&mut self, _: LKey) -> Said<()> {
            let left = self.1;
            self.1 = left.saturating_sub(1);
            if left > 0 {
                Said::Asked
            } else {
                Said::Here(())
            }
        }
        fn source(&mut self, _: LKey) -> Option<Source> {
            Some(Source::Here(Arc::clone(&self.0)))
        }
    }
    let lattice = world.body.macro_lattice().expect("a lattice");
    let rules = rig.work.rules.clone();
    let sea_m = world.artifact.sea_m;
    let bodies = BodyGround::decoding_by(load, &world.body, &lattice, sea_m, rules, false);
    let bodies = bodies.expect("the levels nest");
    bodies.keeps_these(BTreeSet::from([berth]));
    let mut records = Slow(Arc::clone(&record), 2);
    let mut comes = None;
    for tick in 1..=10 {
        assert_eq!(bodies.serve(&nobody_looks(), &mut records), []);
        assert_eq!(bodies.lacking(true, 8), [], "nobody has to make it");
        bodies.checks();
        comes = comes.or(bodies.word(berth).map(|word| (tick, word)));
    }
    assert_eq!(comes, Some((4, word_of(&record))), "[G-BODY-AGAIN]");
}

/// ★ G-BODY-DISK (F8-17a, rules (b) and (s); the step 1 plan's §3.127): THE GROUND UNDER A BODY COMES FROM THE REALM'S OWN DISK. A real store has the record of one tile. Something
/// treads there, and nobody looks at the planet. The shelf's threads say that the tile stands, the book's loader reads it through the same handle, and the ground is here,
/// with the word of that record.
///
/// **Example.** A walker steps onto a plain where nobody was for days, and stands on the ground that the planet's computer solved then.
///
/// PREDICTED before its run: PASSES; and FAILS where the provider gives the store's handle to its shelf alone. (Written behind a control that had no red gate: each other
/// gate plays the disk, or gives the book its handle by hand.)
#[test]
fn g_body_disk_the_ground_under_a_body_comes_from_the_realms_own_disk() {
    use vd_core::store_stamp::{StoreRole, StoreStamp};
    use vd_io_prod::store::{RedbStore, StoreTuning};
    let world = small_world(&[]);
    let rig = dry_rig(&world);
    let key = fine(Face::PosX, 12, 12);
    let record = rig.truth().record(FineForm::Finished, key);
    let record = record.expect("no lake reaches it");
    let folder = std::env::temp_dir().join(format!("vd-body-disk-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder of its own");
    let stamp = StoreStamp::new(StoreRole::RealmStore, 1, vd_core::EpochId(0), &[1.0]);
    let path = folder.join("ground.redb");
    let opened = RedbStore::open(&path, StoreTuning::default(), stamp);
    let (mut store, _durable) = opened.expect("a new store");
    let at = rig.place_of(FineForm::Finished, key);
    vd_sim::stub::built_store::write_fine_record(&mut store, &at, &record);
    store.commit();
    store.flush();
    rig.work.reads_by(&store.reader());
    let middle = (12 * 8_192 + 4_000, 12 * 8_192 + 4_000);
    let n0 = world.body.ladder().cells_per_edge(0);
    let there = DVec3::from(vd_seed::bend::cell_centre(Face::PosX, middle, n0));
    let there = (there * (world.body.radius_m() + 505.0)).to_array();
    let bodies = rig.work.bodies();
    let word = (0..5_000).find_map(|_| {
        bodies.tread(there, 0.0);
        let _ = rig
            .work
            .tick(Some(&mut store as &mut dyn Store), &nobody_looks());
        std::thread::sleep(std::time::Duration::from_millis(1));
        bodies.word(key)
    });
    assert_eq!(word, Some(word_of(&record)), "[G-BODY-DISK]");
    drop(store);
    std::fs::remove_dir_all(&folder).expect("its own folder goes");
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
        fn stands(&mut self, _: LKey) -> Said<()> {
            Said::Here(())
        }
        fn source(&mut self, key: LKey) -> Option<Source> {
            let record = if key == self.0 { &self.1 } else { &self.2 };
            Some(Source::Here(Arc::clone(record)))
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
        bodies.keeps_these(BTreeSet::from([faulty, sound]));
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
