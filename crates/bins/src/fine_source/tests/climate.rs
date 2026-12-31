//! ★ THE BODY'S CLIMATE AND THE GROUND'S WORK (F8-15d on the merged base; the step 1 plan's §3.122): what the provider
//! does while the climate of its body is computed again, and what a tile gets with it.
//!
//! WHY. A channel's water comes from the climate's seasons, and a 128 m tile's far words from the plants' laws, which
//! read the climate. A tile made before the climate is known would be stored for good under the same key, with other
//! channels than its neighbours and without its words.
//!
//! **Example.** A new build changes the form of the climate's record. The home planet's shard starts, and for eight
//! minutes a core computes the climate again. A player who logs in meanwhile stands on the stored valley with its trees
//! at once. A pilot who flies on to a valley that nobody saw gets the coarser ground there, and the fine one with its
//! creeks some seconds after the climate is known.

use super::bodies::ground_over;
use super::gates::*;
use super::*;
use crate::artifact_boot::{ArtifactBoot, SolveReason};
use crate::artifact_store::{words_digest, write_artifact, write_words};
use crate::artifact_worker::{ArtifactWorker, SolveDone, SolveJob};
use crate::body_start::{arm_sources, arm_without};
use bevy_ecs::world::World as Shard;
use vd_core::glam::DVec3;
use vd_sim::io::mem::MemStore;
use vd_sim::stub::artifact_ship::ArtifactSource;
use vd_sim::stub::fine_ship::FineSource;
use vd_sim::stub::stand::{Ground, GroundComing, GroundSource};
use vd_terrain::par::Cores;
use vd_terrain::sea_wind::SeaWind;
use vd_terrain::solve::SolveWords;

/// What no work can give.
const NEVER: Stored = Stored {
    finest: NONE_HELD,
    never: true,
};

impl Rig {
    /// Every job is answered in the tick after it began, `ticks` ticks long.
    fn works(&mut self, ship: &mut Ship, ticks: usize) {
        for _ in 0..ticks {
            self.tick(ship);
            self.answer_all();
        }
    }

    /// The store is given what the world's laws make of these records.
    fn is_given(&mut self, records: &[(FineForm, LKey)]) {
        for (form, key) in records {
            let record = self.truth().record(*form, *key).expect("no lake");
            let at = self.place_of(*form, *key);
            self.give(&at, &record);
        }
    }
}

/// A computer whose store has: a 128 m tile with its words, a 16 m tile with its plants, and the nine raw solves of
/// another 128 m tile and those of another 16 m tile. (The records are the same whether the climate is known or not,
/// but for the far words and the plants.)
fn half_made(world: &World, laws: &Arc<Laws>) -> (Rig, [LKey; 4]) {
    let mut whole = Rig::new(world, laws, 4, Some(LateStore::default()));
    let (near, leafy) = (base(Face::PosX, 1, 1), fine(Face::PosX, 12, 12));
    let (half, fine_half) = (base(Face::PosY, 1, 1), fine(Face::PosY, 20, 20));
    whole.is_given(&[
        (FineForm::Finished, near),
        (FineForm::FarWords, near),
        (FineForm::Finished, leafy),
        (FineForm::Plants, leafy),
    ]);
    for key in [half, fine_half] {
        let raws = whole.work.block_of(key).into_iter().flatten();
        let raws: Vec<_> = raws.map(|raw| (FineForm::Raw, raw)).collect();
        whole.is_given(&raws);
    }
    (whole, [near, leafy, half, fine_half])
}

/// ★ G-CLIMATE 1 (written before its run): NOTHING IS MADE BEFORE THE BODY'S CLIMATE IS KNOWN, and nothing is refused.
/// The store has: a 128 m tile, a 16 m tile with its plants, the nine raw solves of another 128 m tile and those of
/// another 16 m tile. A pilot reads all of them, and two tiles that nobody made, and a tile's plants that nobody made.
/// The pilot also reads a 16 m tile that nobody made in a valley whose 128 m tiles stand in the store, and the plants
/// that nobody made of a tile that stands there with all the tiles round it.
/// 1. While the climate is owed the first two go out whole with the plants, and the 16 m tile is finished from its raw
///    solves (its record holds nothing of the climate).
/// 2. The 128 m tile with its raw solves waits, because its far words are made with it; everything that nobody made
///    waits too. None of it is refused, and the memory holds nothing for it.
/// 3. When the climate lands all of them are made, by the same rules as ever, and each 128 m tile has its far words.
///
/// PREDICTED: PASSES. With the climate's wait taken out of the raw solves, of the 128 m tile's finish, or of the ask
/// for a tile's plants, FAILS.
#[test]
fn g_climate_nothing_is_made_before_the_climate_is_known() {
    let world = small_world(&[]);
    let laws = Arc::new(Laws::of(&world, 1));
    let (mut whole, [near, leafy, half, fine_half]) = half_made(&world, &laws);
    let (lacks, over) = (base(Face::PosZ, 1, 1), fine(Face::PosZ, 12, 12));
    let (valley, bare) = (fine(Face::NegX, 12, 12), fine(Face::NegY, 12, 12));
    let crossed = whole.work.block_of(valley).into_iter().flatten();
    let crossed: BTreeSet<LKey> = crossed.flat_map(|raw| whole.work.reads(raw)).collect();
    let stand = crossed.into_iter().chain(whole.work.rings(bare.1));
    let stand: Vec<_> = stand.map(|key| (FineForm::Finished, key)).collect();
    whole.is_given(&stand);
    let mut rig = Rig::before_climate(&world, &laws, 4, whole.store.take());
    let mut ship = Ship::whole(&[near, leafy, half, fine_half, lacks, over, valley]);
    ship.places[0].plants = vec![leafy, over, bare];
    rig.works(&mut ship, 40);
    assert!(rig.work.ctx.laws().is_none());
    let stands = [
        ground_of(near),
        ground_of(leafy),
        ground_of(fine_half),
        plants_of(leafy),
    ];
    for record in stands {
        assert_eq!(rig.stored(record).finest, 0, "{record:?}");
        assert!(rig.read(record, NONE_HELD, 0).is_some(), "{record:?}");
    }
    let waits = [
        ground_of(half),
        ground_of(lacks),
        ground_of(over),
        plants_of(over),
        ground_of(valley),
        plants_of(bare),
    ];
    for record in waits {
        assert_eq!(rig.stored(record), Stored::NOTHING, "{record:?} waits");
    }
    assert!(rig.holds_nothing(), "the memory holds nothing for them");
    rig.climate_lands();
    rig.run(&mut ship);
    for record in stands.into_iter().chain(waits) {
        assert_eq!(rig.stored(record).finest, 0, "{record:?}");
    }
    for key in [near, half, lacks] {
        assert_eq!(
            rig.read(ground_of(key), NONE_HELD, 0),
            Some(rig.whole_messages(key)),
            "{key:?} has its far words"
        );
    }
    rig.checks_every_record();
    // The first landing stands: a later one with no climate takes no law away.
    rig.work.climate().land(None);
    assert!(rig.work.ctx.plants().is_some());
}

/// ★ G-CLIMATE 2 (written before its run): A BODY WITH NO CLIMATE HAS NO PLANTS, and says so: its ground is made at
/// once, without far words; a tile's plants that a pilot reads are news that they never come; and from then on a view
/// names no plants. Before anybody knows it, a view names them, and they wait.
///
/// PREDICTED: PASSES.
#[test]
fn g_climate_a_body_with_no_climate_says_that_no_plants_come() {
    let world = small_world(&[]);
    let laws = Arc::new(Laws::of(&world, 1));
    let store = Some(LateStore::default());
    let mut rig = Rig::before_climate(&world, &laws, 4, store);
    let (near, key) = (base(Face::PosX, 1, 1), fine(Face::PosX, 12, 12));
    let dir = [1.0, 0.004, 0.003];
    let view = vd_wire::session_flow::ArtifactView {
        dir,
        radial_m: world.body.radius_m() + 502.0,
    };
    let names_plants = |rig: &Rig| !rig.work.places(&view).plants.is_empty();
    let mut ship = Ship::whole(&[near, key]);
    ship.places[0].plants = vec![key];
    rig.works(&mut ship, 3);
    assert!(names_plants(&rig));
    assert_eq!(ship.facts[&plants_of(key)], Stored::NOTHING);
    rig.work.climate().land(None);
    rig.run(&mut ship);
    assert!(!names_plants(&rig));
    assert_eq!(ship.facts[&plants_of(key)], NEVER, "it is news");
    for ground in [near, key] {
        assert_eq!(rig.stored(ground_of(ground)).finest, 0, "{ground:?}");
    }
    let forms: BTreeSet<FineForm> = rig.records().into_iter().map(|(form, _)| form).collect();
    assert_eq!(forms, BTreeSet::from([FineForm::Raw, FineForm::Finished]));
}

/// ★ G-CLIMATE 3 (F8-15d, the third reader's point 2; written before its run): A CLIMATE THAT NEVER COMES HOLDS NOBODY
/// BACK. The job that computes it panicked, and it is not begun again in this life of the shard.
/// 1. The ground and the plants of the store go out as ever, and a 16 m tile is finished from its stored raw solves.
/// 2. What nobody made never comes in this life, and that is news to the ship: a 128 m tile, also one whose raw solves
///    stand (its far words need the climate); a 16 m tile; a tile's plants. The store gets nothing of them.
/// 3. A hull is parked over land that nobody made. It waited, because the ground there was not final; now the coarser
///    ground is the final one, and the hull hears of it.
/// 4. The realm's own work rests: the advance keeps its list, and no list of the far lakes is kept without the lake
///    that it lacks.
/// 5. The realm's next start has the climate, and makes all that this life could not.
///
/// **Example.** The home planet's computer starts with a new build, and the climate's job panics. Before, a player who
/// logged in over a valley that nobody ever saw stood still at the login pose for as long as that computer ran.
///
/// PREDICTED on the text before the cure: FAILS at 2 (all of it waits for ever).
#[test]
fn g_climate_a_climate_that_never_comes_holds_nobody_back() {
    let world = small_world(&[(lake_at(Face::NegZ, (15, 15), 2), 300)]);
    let laws = Arc::new(Laws::of(&world, 1));
    let (mut whole, [near, leafy, half, fine_half]) = half_made(&world, &laws);
    let (lacks, over) = (base(Face::PosZ, 1, 1), fine(Face::PosZ, 12, 12));
    let mut rig = Rig::before_climate(&world, &laws, 4, whole.store.take());
    rig.work.advances = true;
    // (The realm's own work begins while nothing waits that somebody looks at.)
    rig.works(&mut Ship::whole(&[near]), 20);
    let own = |rig: &Rig| {
        let state = rig.work.lock();
        let ahead = state.ahead.len() + state.ahead_window.len();
        (state.advance.len(), ahead)
    };
    let own_before = own(&rig);
    assert!(own_before.0.min(own_before.1) > 0, "{own_before:?}");
    let ground = ground_over(&world, &rig);
    let berth = DVec3::NEG_X;
    let kept: Vec<u64> = ground.patches(berth).iter().map(|p| p.id).collect();
    ground.keep(&kept, &[]);
    let mut ship = Ship::whole(&[near, leafy, half, fine_half, lacks, over]);
    ship.places[0].plants = vec![leafy, over];
    rig.works(&mut ship, 20);
    assert!(!ground.final_at(berth), "the hull waits");
    let _ = ground.changed();
    let before = rig.records();
    assert!(!rig.work.climate().is_lost());
    rig.work.climate().lose();
    rig.run(&mut ship);
    let stands = [
        ground_of(near),
        ground_of(leafy),
        ground_of(fine_half),
        plants_of(leafy),
    ];
    for record in stands {
        assert_eq!(rig.stored(record).finest, 0, "{record:?}");
        assert!(rig.read(record, NONE_HELD, 0).is_some(), "{record:?}");
    }
    let never = [
        ground_of(half),
        ground_of(lacks),
        ground_of(over),
        plants_of(over),
    ];
    let heard = never.map(|record| ship.facts[&record]);
    assert_eq!(heard, [NEVER; 4], "[G-CLIMATE 3] it is news");
    assert_eq!(rig.records(), before, "the store gets nothing of them");
    assert!(ground.final_at(berth), "[G-CLIMATE 3] the hull stands");
    assert!(!ground.changed().is_empty(), "the hull hears of it");
    assert_eq!(own(&rig), own_before, "[G-CLIMATE 3] its own work rests");
    let list = far_lakes_key(rig.work.inputs[0]);
    let store = rig.store.as_ref().expect("a store");
    assert!(store.row(&list).is_none(), "no list without the lake");
    assert!(FineTiles::far_lakes(&rig.work).is_none());
    // A landing after it is another start's.
    rig.climate_lands();
    assert!(rig.work.climate().is_lost());
    let mut rig = rig.starts_again(&world);
    ship.facts.clear();
    rig.run(&mut ship);
    for (record, _) in ship.places[0].reads() {
        assert_eq!(rig.stored(record).finest, 0, "[G-CLIMATE 3] {record:?}");
    }
    rig.checks_the_far_list();
}

/// A worker whose every job ends with nothing: a step of it panicked.
struct Panicked;

impl ArtifactWorker for Panicked {
    fn start(&mut self, _: SolveJob) -> bool {
        true
    }

    fn start_wind(&mut self, _: SolveJob, _: Arc<Artifact>) -> bool {
        true
    }

    fn start_far(&mut self, _: SolveJob, _: Arc<Artifact>, _: Option<Arc<SeaWind>>) -> bool {
        true
    }

    fn poll(&mut self) -> Option<Option<SolveDone>> {
        Some(None)
    }

    fn busy(&self) -> bool {
        false
    }
}

/// The boot of a shard that reads `world` from its store while one more record is `owed`; the job for it ends with
/// nothing.
pub(super) fn boots(world: &World, seed: u64, owed: SolveReason) -> ArtifactBoot {
    // (A body with no day of its own has no climate: then the far shares alone are owed.)
    let day_s = home_solve_words()
        .day_s
        .filter(|_| owed == SolveReason::SeaWind);
    let words = SolveWords {
        day_s,
        ..home_solve_words()
    };
    let tag = vd_terrain::artifact_world_tag(seed);
    let mut store = MemStore::default();
    write_words(&mut store, words_digest(&words));
    write_artifact(&mut store, tag, &world.artifact);
    let boot = ArtifactBoot::begin(Some(&store), tag, &world.body, &words, Box::new(Panicked));
    let boot = boot.expect("the stored world is sound");
    assert_eq!(boot.solving, Some(owed));
    boot
}

/// A shard whose sources are not armed yet.
fn bare_shard() -> Shard {
    let mut shard = Shard::new();
    shard.insert_resource(ArtifactSource::default());
    shard.insert_resource(FineSource::default());
    shard.insert_resource(GroundSource::default());
    shard.insert_resource(GroundComing(true));
    shard
}

/// ★ G-READER-ARMED (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (b)): A SHARD THAT HAS A STORE READS ITS GROUND BESIDE
/// THE TICK, by the shard program's own two calls: it holds its store, and its ground is armed. The tick finds the store
/// too. A shard with no store has nobody else who reads.
///
/// PREDICTED before the build: FAILS (every cold look of the game was the tick's).
#[test]
fn g_reader_armed_a_shard_with_a_store_reads_its_ground_beside_the_tick() {
    use crate::body_start::holds_its_store;
    use vd_core::store_stamp::{StoreRole, StoreStamp};
    use vd_io_prod::store::{RedbStore, StoreTuning};
    use vd_sim::stub::exterior::RealmStore;
    const SEED: u64 = 7;
    let world = small_world(&[]);
    let folder = std::env::temp_dir().join(format!("vd-ground-armed-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder of its own");
    let reads = [true, false].map(|has_store| {
        let mut shard = bare_shard();
        shard.insert_resource(RealmStore::default());
        if has_store {
            let stamp = StoreStamp::new(StoreRole::RealmStore, 1, vd_core::EpochId(0), &[1.0]);
            let path = folder.join("ground.redb");
            let opened = RedbStore::open(path, StoreTuning::default(), stamp);
            holds_its_store(&mut shard, opened.expect("a store").0);
        }
        let boot = boots(&world, SEED, SolveReason::SeaWind);
        arm_sources(
            &mut shard,
            REALM,
            SEED,
            &world.body,
            &boot,
            Cores(0),
            &mut None,
        );
        let source = shard.resource::<FineSource>().0.as_deref();
        let source = source.expect("the fine ground is armed");
        (
            source.room_ahead() > 0,
            shard.resource::<RealmStore>().0.is_some(),
        )
    });
    std::fs::remove_dir_all(&folder).expect("its own folder goes");
    assert_eq!(reads, [(true, true), (false, false)], "[G-READER-ARMED]");
}

/// ★ G-LATE-NOTHING (F8-15d, the third reader's points 2 and 3; written before its run): A JOB THAT ENDS WITH NOTHING
/// HOLDS NO GROUND BACK. A shard reads its world from its store, and one more record is computed over it: the climate,
/// or the far shares alone. The job panics.
/// 1. The ground goes out: at once while the climate is computed; and when the far shares' job ended, without them.
/// 2. Where the climate was owed the ground's work hears that it never comes (G-CLIMATE 3). A body with no climate
///    hears nothing.
/// 3. The realm holds no work in hand any more, so it stops when nobody is there, and its next start computes it again.
///
/// **Example.** A panic in the fold of the far shares cost every player the whole planet: the ship waited for the fold.
///
/// PREDICTED on the text before the cure: FAILS (for the far shares no ground goes out; for the climate nobody hears).
#[test]
fn g_late_nothing_a_job_that_ends_with_nothing_holds_no_ground_back() {
    const SEED: u64 = 7;
    let world = small_world(&[]);
    let ends = [SolveReason::SeaWind, SolveReason::FarShares].map(|owed| {
        let mut boot = boots(&world, SEED, owed);
        let mut shard = bare_shard();
        let body = &world.body;
        arm_sources(&mut shard, REALM, SEED, body, &boot, Cores(0), &mut None);
        let goes = |shard: &Shard| shard.resource::<ArtifactSource>().0.is_some();
        let before = goes(&shard);
        assert_eq!(boot.poll(None), None);
        assert!(!boot.solving(), "no work in hand");
        arm_without(&mut shard, REALM, SEED, body, &boot, owed);
        let is_lost = shard.resource::<FineClimate>().is_lost();
        (before, goes(&shard), is_lost)
    });
    let expected = [(true, true, true), (false, true, false)];
    assert_eq!(ends, expected, "[G-LATE-NOTHING]");
}

/// ★ G-WORDS (written before its run): A 128 m TILE'S FAR WORDS STAND WITH IT.
/// 1. In the tick that a tile lands in, its far copies go out with its far words: for a tile that a pilot reads whole,
///    and for one that the advance made for its copies alone.
/// 2. The record and the words are one batch of the store.
/// 3. Where the words cannot be made, the row of an older making leaves, and the tile goes out with its run-on fold.
///
/// PREDICTED: PASSES; without the row's put it FAILS at 1, without its going at 3.
#[test]
fn g_words_a_tiles_far_words_stand_with_it() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    rig.work.advances = true;
    let key = base(Face::PosX, 1, 1);
    let mut ship = Ship::whole(&[key]);
    let far = FAR_FIRST_LEVEL as u8;
    let (mut whole, mut copies) = (0, 0);
    for _ in 0..2_000 {
        for ((tile, _), stored) in rig.tick(&mut ship) {
            let made = key_of(tile).expect("a tile of the world");
            let read = rig.read(ground_of(made), NONE_HELD, stored.finest);
            let messages = rig.truth().messages(made, stored.finest);
            assert_eq!(read, messages, "{made:?} in the tick that it lands in");
            let store = rig.store.as_ref().expect("a store");
            let is_there = |form| {
                store
                    .flying
                    .contains_key(&fine_key(&rig.place_of(form, made)))
            };
            let record = match stored.finest {
                0 => FineForm::Finished,
                _ => FineForm::Far,
            };
            assert!(is_there(record) & is_there(FineForm::FarWords), "one batch");
            whole += usize::from(stored.finest == 0);
            copies += usize::from(stored.finest == far);
        }
        rig.answer_all();
    }
    assert_eq!((whole, copies), (1, world.base_tiles().len() - 1));
    // The tile is made again, and its words cannot be made.
    let again = base(Face::NegY, 2, 1);
    let mut rig = dry_rig(&world);
    rig.is_given(&[(FineForm::FarWords, again)]);
    let mut ship = Ship::whole(&[again]);
    while !rig.given.iter().any(|job| matches!(job, Job::Finish(..))) {
        rig.answer_all();
        rig.tick(&mut ship);
    }
    let job = rig.given.remove(0);
    let Answer::Finished(made, Some(mut tile)) = rig.play(job) else {
        panic!("a finished tile");
    };
    tile.words = None;
    let answer = Answer::Finished(made, Some(tile));
    rig.answers.send(answer).expect("the provider listens");
    rig.run(&mut ship);
    let whole = rig.truth().record(FineForm::Finished, again);
    let fold = messages_before(again, &whole.expect("no lake"), None, (0, NONE_HELD));
    assert_eq!(rig.read(ground_of(again), NONE_HELD, 0), Some(fold));
    let forms: BTreeSet<FineForm> = rig.records().into_iter().map(|(form, _)| form).collect();
    assert_eq!(forms, BTreeSet::from([FineForm::Raw, FineForm::Finished]));
}

/// ★ G-RING (the owner: "Solve the ring", 2026-12-19; written before its run): THE ADVANCE MAKES THE TILES OF THE LAND
/// AND ONE RING OF TILES ROUND THEM, on their own face. A small body lies 5 km under its sea but for two nodes: one in
/// the middle of a face and one at the corner of another.
///
/// PREDICTED: PASSES; without the ring's step the list holds two tiles.
#[test]
fn g_ring_the_advance_makes_the_coasts_ring_too() {
    let mut world = small_world(&[]);
    let lattice = world.body.macro_lattice().expect("a lattice");
    let artifact = Arc::make_mut(&mut world.artifact);
    for row in &mut artifact.rows {
        row.z_m = -5_000;
    }
    for (face, i, j) in [(Face::PosX, 12, 13), (Face::NegZ, 0, 31)] {
        artifact.rows[lattice.index(face, i, j) as usize].z_m = 400;
    }
    let work = provider(&world, true);
    let (order, all) = ahead_tiles(&work.ctx, tile(Face::PosX, 1, 1));
    let around = |face, tx: std::ops::Range<i32>, ty: std::ops::Range<i32>| {
        ty.flat_map(move |ty| tx.clone().map(move |tx| tile(face, tx, ty)))
    };
    let island = around(Face::PosX, 0..3, 0..3);
    let corner = around(Face::NegZ, 0..2, 2..4);
    assert_eq!(all, island.chain(corner).collect::<BTreeSet<TileKey>>());
    assert_eq!(order.len(), all.len());
    // (The nearest one is served first: the last of the list.)
    assert_eq!(order.last(), Some(&tile(Face::PosX, 1, 1)));
}
