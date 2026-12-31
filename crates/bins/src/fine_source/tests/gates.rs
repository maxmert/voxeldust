//! The provider's gates, one mechanism each. The random story runs them all together ([`super::story`]).

use super::*;
use vd_sim::stub::fine_ship::NONE_HELD;
use vd_sim::stub::stand::Patch;

/// A body small enough to look at every tile of it.
pub(super) fn small_world(lakes: &[Lake]) -> World {
    World::new(small_body(32), lakes)
}

/// The nodes within `rings` steps of the node `(i, j)` of a face.
pub(super) fn lake_at(face: Face, (i, j): (i32, i32), rings: u32) -> BTreeSet<u32> {
    let lattice = small_body(32).macro_lattice().expect("a lattice");
    nodes_round(&lattice, lattice.index(face, i, j), rings)
}

pub(super) fn tile(face: Face, tx: i32, ty: i32) -> TileKey {
    TileKey { face, tx, ty }
}

pub(super) fn base(face: Face, tx: i32, ty: i32) -> LKey {
    (FineLevel::L1, tile(face, tx, ty))
}

pub(super) fn fine(face: Face, tx: i32, ty: i32) -> LKey {
    (FineLevel::L2, tile(face, tx, ty))
}

/// The tile's ground, and its plants, as records' names.
pub(super) fn ground_of(key: LKey) -> RecordName {
    (name_of(key), Kind::Ground)
}

pub(super) fn plants_of(key: LKey) -> RecordName {
    (name_of(key), Kind::Plants)
}

impl Rig {
    /// A record's place in the store.
    pub(super) fn place_of(&self, form: FineForm, key: LKey) -> FineAt {
        match form {
            FineForm::Raw => self.work.at(key, false),
            FineForm::Finished => self.work.at(key, true),
            FineForm::Far => self.work.far_at(key),
            FineForm::FarWords => self.work.words_at(key),
            FineForm::Plants => self.work.plants_at(key.1),
        }
    }

    /// The store is given a record, and the disk has it at once.
    pub(super) fn give(&mut self, at: &FineAt, record: &[u8]) {
        let store = self.store.as_mut().expect("a shard with a store");
        write_fine_record(store, at, record);
        store.commit();
        store.flush();
    }

    /// The shard starts again over the same store.
    pub(super) fn starts_again(self, world: &World) -> Rig {
        let threads = self.work.threads;
        let laws = Arc::clone(&self.laws);
        let store = self.store.map(|mut store| {
            store.dies(true);
            store
        });
        Rig::new(world, &laws, threads, store)
    }

    /// What the messages of a tile's whole ground must be.
    pub(super) fn whole_messages(&self, key: LKey) -> Vec<Bytes> {
        let messages = self.truth().messages(key, 0);
        messages.expect("no lake of it is open")
    }

    /// A record leaves the store, and the disk has it no more at once.
    pub(super) fn loses(&mut self, at: &FineAt) {
        let store = self.store.as_mut().expect("a shard with a store");
        vd_sim::stub::built_store::delete_fine_record(store, at);
        store.commit();
        store.flush();
    }

    /// ★ EVERY RECORD IN THE STORE is what the world's laws say, as the lakes stand.
    pub(super) fn checks_every_record(&self) {
        let truth = self.truth();
        for (form, made) in self.records() {
            let store = self.store.as_ref().expect("a store");
            let stored = read_fine_record(store, &self.place_of(form, made)).expect("it reads");
            assert_eq!(stored, truth.record(form, made), "{form:?} {made:?}");
        }
    }

    /// Ticks, with every job answered but those that `stays` holds back, until nothing else comes.
    fn run_but(&mut self, ship: &mut Ship, stays: &dyn Fn(&Job) -> bool) {
        let mut still = 0;
        while still < 4 {
            self.tick(ship);
            still += 1;
            while let Some(n) = self.given.iter().position(|job| !stays(job)) {
                self.answer(n);
                still = 0;
            }
        }
    }

    /// The job at `n` of those that were given, a raw solve, is answered by hand: its raster shows `lake` passing one
    /// step under the level that it was solved with.
    fn answer_lower(&mut self, n: usize, lake: u32) {
        let Job::Solve(key, _, levels) = self.given.remove(n) else {
            panic!("a raw solve");
        };
        let level = levels.get(&lake).copied();
        let level = level.unwrap_or(self.laws.words[&lake]);
        let content = solved(key.1, &levels);
        let (tile, record) = (Some(raw_tile(content)), Some(raw_record(content)));
        let checked = Some((levels, vec![(lake, level - STEP_Q)]));
        let answer = Answer::Raw(key, tile, record, checked);
        self.answers.send(answer).expect("the provider listens");
    }

    /// A lake's settled level, and the row of it that the disk will have.
    fn level_of(&self, lake: u32) -> (Option<i32>, Option<Bytes>) {
        let store = self.store.as_ref().expect("a store");
        let row = store.row(&fine_key(&self.work.lake_at(lake)));
        let level = self.work.lock().lake_level.get(&lake).copied();
        (level, row.cloned())
    }

    /// Whether the memory of the work is empty: no raw tile, no finished one in a book, no job.
    pub(super) fn holds_nothing(&self) -> bool {
        self.work.progress() == (0, 0, 0)
    }
}

/// ★ THE MESSAGES OF A TILE'S LEVELS `lo` up to `hi` as the text before F8-15d made them: ONE RECORD A LEVEL, the
/// coarsest first, each cut from the finished record, with the far words in place of the run-on fold where the realm
/// has them.
///
/// (A gateway files a record under the one level that its label names, and gives a session the coarsest level that it
/// lacks first. ★ F8-15d's first form made one record of all the levels: filed as the finest level alone, it never
/// reached a client that came in. A review found it and no test did, because the gates of each side played the other
/// side: [`super::joined`] joins the two now.)
pub(super) fn messages_before(
    key: LKey,
    whole: &[u8],
    words: Option<&[u8]>,
    (lo, hi): (u8, u8),
) -> Vec<Bytes> {
    let end = u32::from(hi).min(key.0.mean_levels() + 1);
    let levels = (u32::from(lo)..end).rev().flat_map(|level| {
        let record = water_range_record(whole, level, level + 1).expect("the level cuts");
        let row = words.filter(|_| level >= vd_terrain::plants::far_words::WORDS_LO);
        let worded = row.and_then(|row| far_words_range(&record, row));
        ground_messages(name_of(key), &worded.unwrap_or(record))
    });
    levels.collect()
}

/// The levels that the records among these messages state, the first one and their count, in the messages' order: a
/// record's first part holds its label.
fn levels_stated(messages: &[Bytes]) -> Vec<(u8, u8)> {
    let labels = messages
        .iter()
        .filter_map(|message| match postcard::from_bytes(message) {
            Ok(BulkMsg::FineTilePart { part: 0, bytes, .. }) => {
                vd_terrain::fine::tile::range_label(&bytes)
            }
            _ => None,
        });
    labels.collect()
}

/// The laws of a seed that `is_right` for the world's one lake.
fn laws_where(world: &World, is_right: impl Fn(&Laws, u32) -> bool) -> (Arc<Laws>, u32) {
    let mut laws = Laws::of(world, 0);
    let lake = *laws.words.keys().next().expect("one lake");
    let seed = (0..10_000).find(|seed| {
        laws.seed = *seed;
        is_right(&laws, lake)
    });
    laws.seed = seed.expect("some seed");
    (Arc::new(laws), lake)
}

/// Whether a lake passes under its 8 km level in a tile, while every lake stands at its own.
fn falls(laws: &Laws, lake: u32, tile: TileKey) -> bool {
    let mut passes = laws.passes(tile, &BTreeMap::new()).into_iter();
    passes.any(|(here, pass)| (here == lake) & (pass < laws.words[&lake]))
}

/// A rig with a new store and no lake.
pub(super) fn dry_rig(world: &World) -> Rig {
    let laws = Arc::new(Laws::of(world, 1));
    Rig::new(world, &laws, 4, Some(LateStore::default()))
}

/// ★ TILES ARE NEIGHBOURS BOTH WAYS, on every face, at every edge and corner: a lake that reopens finds what read a
/// tile by asking which tiles stand round it.
#[test]
fn every_tile_stands_round_the_tiles_that_stand_round_it() {
    let world = small_world(&[]);
    let work = provider(&world, false);
    for level in FineLevel::ALL {
        for tile in world.tiles(level) {
            let block = work.block_of((level, tile));
            assert_eq!(block[4], Some((level, tile)));
            for near in block.into_iter().flatten() {
                let back = work.block_of(near);
                assert!(back.contains(&Some((level, tile))), "{tile:?} and {near:?}");
            }
        }
    }
}

/// ★ G-BYTES-SAME: a gateway gets the messages that it got before F8-15d, byte for byte, one record a level, for every
/// run of levels of both levels' tiles: out of the shelf, out of the store, out of the far copies alone, and with the
/// far words.
#[test]
fn a_gateway_gets_the_messages_that_it_got_before() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let tiles = [base(Face::PosX, 1, 2), fine(Face::NegZ, 9, 30)];
    let mut ship = Ship::whole(&tiles);
    ship.places[0].plants = vec![tiles[1]];
    rig.run(&mut ship);
    let runs = |key: LKey| {
        let top = key.0.mean_levels() as u8 + 1;
        (0..top).flat_map(move |lo| (lo + 1..=top).chain([NONE_HELD]).map(move |hi| (lo, hi)))
    };
    let whole = tiles.map(|key| {
        rig.truth()
            .record(FineForm::Finished, key)
            .expect("no lake")
    });
    let words = rig.truth().record(FineForm::FarWords, tiles[0]);
    let words = words.expect("a 128 m tile is made with its far words");
    let checks = |rig: &Rig, words: Option<&[u8]>, least: u8| {
        for (key, whole) in tiles.iter().zip(&whole) {
            // (The far words are the 128 m tiles' alone.)
            let words = words.filter(|_| key.0 == FineLevel::L1);
            for (lo, hi) in runs(*key).filter(|(lo, _)| *lo >= least) {
                let expected = messages_before(*key, whole, words, (lo, hi));
                let read = rig.read(ground_of(*key), hi, lo);
                assert_eq!(read.as_ref(), Some(&expected), "{key:?} {lo} to {hi}");
                let top = hi.min(key.0.mean_levels() as u8 + 1);
                let one_a_level: Vec<_> = (lo..top).rev().map(|level| (level, 1)).collect();
                assert_eq!(levels_stated(&expected), one_a_level);
            }
        }
    };
    checks(&rig, Some(&words), 0);
    let plants = rig.truth().record(FineForm::Plants, tiles[1]);
    let plants = plants_messages(name_of(tiles[1]), &plants.expect("no lake"));
    assert_eq!(
        rig.read(plants_of(tiles[1]), NONE_HELD, 0),
        Some(plants.clone())
    );
    // A tile that was made before its far words were made with it goes out with its run-on fold; with them, where a
    // pass over the store made them since.
    let words_at = rig.place_of(FineForm::FarWords, tiles[0]);
    rig.loses(&words_at);
    let mut rig = rig.starts_again(&world);
    checks(&rig, None, 0);
    rig.give(&words_at, &words);
    let mut rig = rig.starts_again(&world);
    checks(&rig, Some(&words), 0);
    assert_eq!(rig.read(plants_of(tiles[1]), NONE_HELD, 0), Some(plants));
    // The far copies alone: the same bytes from their first level up.
    let truth = rig.truth().finished(tiles[0]).expect("no lake");
    let (far_at, whole_at) = (
        rig.place_of(FineForm::Far, tiles[0]),
        rig.place_of(FineForm::Finished, tiles[0]),
    );
    rig.give(&far_at, &far_record(truth));
    rig.loses(&whole_at);
    let rig = rig.starts_again(&world);
    assert_eq!(rig.read(ground_of(tiles[0]), NONE_HELD, 1), None);
    checks(&rig, Some(&words), FAR_FIRST_LEVEL as u8);
}

/// ★ G-FRESH: a record is read from the tick that it lands in and at every later tick, though the store shows it only
/// once the next commit has waited for it; in a shard with no store too.
#[test]
fn a_record_is_read_from_the_tick_that_it_lands_in() {
    let world = small_world(&[]);
    let key = fine(Face::PosY, 13, 13);
    for with_store in [true, false] {
        let mut rig = dry_rig(&world);
        rig.store = rig.store.filter(|_| with_store);
        let mut ship = Ship::whole(&[key]);
        ship.places[0].plants = vec![key];
        let records = [ground_of(key), plants_of(key)];
        let (mut stands, mut unseen) = ([0; 2], 0);
        while stands.iter().any(|ticks| *ticks < 5) {
            let news = rig.tick(&mut ship);
            for (record, stands) in records.iter().zip(&mut stands) {
                let landed = news.contains(&(
                    *record,
                    Stored {
                        finest: 0,
                        never: false,
                    },
                ));
                assert!(!landed | (*stands == 0), "{record:?} lands once");
                *stands += usize::from(landed | (*stands > 0));
                assert_eq!(rig.stored(*record).finest == 0, *stands > 0);
                assert_eq!(rig.read(*record, NONE_HELD, 0).is_some(), *stands > 0);
            }
            if stands[0] > 0 {
                let expected = rig.whole_messages(key);
                assert_eq!(rig.read(records[0], NONE_HELD, 0), Some(expected));
                let row = fine_key(&rig.place_of(FineForm::Finished, key));
                let shown = rig
                    .store
                    .as_ref()
                    .is_some_and(|s| s.shown.contains_key(&row));
                unseen += usize::from(!shown);
            }
            rig.answer_all();
        }
        assert!(unseen > 0, "the store never showed it late");
    }
}

/// ★ G-NO-STORE: a shard with no store holds the records that its open places name, and nothing else: neither the
/// ground that a tile was made from, nor a tile once its last place closed.
#[test]
fn a_shard_with_no_store_holds_what_its_places_name() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    rig.store = None;
    // (The 16 m tile is solved from nine 128 m tiles: the place names one of them.)
    let tiles = [base(Face::PosZ, 2, 2), fine(Face::PosZ, 16, 16)];
    let mut ship = Ship::whole(&tiles);
    rig.run(&mut ship);
    let truth = rig.truth();
    let records = tiles.iter().flat_map(|key| {
        let forms = [FineForm::Finished, FineForm::FarWords].into_iter();
        forms.filter_map(|form| truth.record(form, *key))
    });
    let bytes: Vec<usize> = records.map(|record| record.len()).collect();
    assert_eq!(bytes.len(), 3, "two tiles, and the far words of one");
    let all: usize = bytes.iter().sum();
    assert_eq!(rig.work.lock().shelf.held_bytes(), all);
    drop(truth);
    assert!(rig.holds_nothing());
    assert!(
        tiles
            .iter()
            .all(|key| rig.stored(ground_of(*key)).finest == 0)
    );
    ship.close(&rig, 0);
    assert_eq!(rig.work.lock().shelf.held_bytes(), 0);
    let gone = |key: &LKey| rig.stored(ground_of(*key)) == Stored::NOTHING;
    assert!(tiles.iter().all(gone));
}

/// ★ G-HOLE: a 16 m tile waits for the ground that each of its nine solves reads: at the corner of its 128 m tile that
/// is sixteen tiles of the 128 m level, in the middle of it nine. (A played worker that finds a hole in its book ends
/// the test.)
#[test]
fn a_16_m_tile_waits_for_the_ground_of_each_of_its_nine_solves() {
    let world = small_world(&[]);
    let cases = [
        (fine(Face::PosX, 16, 16), Some(16)),
        (fine(Face::PosX, 12, 12), Some(9)),
        // (At a corner of the cube: what the rule itself gives.)
        (fine(Face::PosX, 0, 0), None),
        (fine(Face::NegY, 31, 7), None),
    ];
    for (key, count) in cases {
        let mut rig = dry_rig(&world);
        rig.run(&mut Ship::whole(&[key]));
        let nine = rig.work.block_of(key).into_iter().flatten();
        let read: BTreeSet<LKey> = nine
            .flat_map(|raw| rig.work.block_of(rig.work.holder(raw)))
            .flatten()
            .collect();
        let made = rig.records().into_iter();
        let made: BTreeSet<LKey> = made
            .filter(|(form, made)| (*form == FineForm::Finished) & (made.0 == FineLevel::L1))
            .map(|(_, made)| made)
            .collect();
        assert_eq!(made, read, "{key:?}");
        assert!(count.is_none_or(|count| count == made.len()));
        assert_eq!(
            rig.read(ground_of(key), NONE_HELD, 0),
            Some(rig.whole_messages(key))
        );
    }
}

/// ★ G-ORDER (rulings B92, B117, B268): while a whole tile lacks that a view reads, every job is for it. Then the
/// copies that a view reads go first, on every thread; and the realm's own work fills the threads up to half of them
/// while anybody looks, and all of them with nobody.
#[test]
fn what_a_view_reads_goes_before_the_realms_own_work() {
    let world = small_world(&[(lake_at(Face::NegZ, (15, 15), 2), 300)]);
    let mut rig = dry_rig(&world);
    rig.work.advances = true;
    let (whole, copies) = (base(Face::PosX, 1, 1), base(Face::PosY, 2, 2));
    let mut ship = Ship::of(Open {
        ground: vec![(whole, 0), (copies, 2)],
        plants: Vec::new(),
    });
    let is_for = |rig: &Rig, key: LKey, job: &Job| match job {
        Job::Solve(raw, ..) | Job::LoadRaw(raw, _) => rig.work.block_of(key).contains(&Some(*raw)),
        Job::Finish(made, _) => *made == key,
        _ => false,
    };
    let mut widest = 0;
    for key in [whole, copies] {
        while rig.stored(ground_of(key)).finest == NONE_HELD {
            rig.tick(&mut ship);
            // (The realm's own work may begin in the tick that the last of a view's whole tiles lands in.)
            if rig.stored(ground_of(key)).finest == NONE_HELD {
                let first = rig.given.iter().take_while(|job| is_for(&rig, key, job));
                let first = first.count();
                let rest = &rig.given[first..];
                assert!(!rest.iter().any(|job| is_for(&rig, key, job)), "{key:?}");
                let room = if key == whole { 0 } else { 2 };
                assert!(rest.is_empty() | (rig.given.len() <= room), "{key:?}");
                widest = widest.max(first);
            }
            rig.answer_all();
        }
    }
    assert_eq!(widest, 4, "a view's tiles have every thread");
    let busiest = |rig: &mut Rig, ship: &mut Ship| {
        let ticks = (0..12).map(|_| {
            rig.answer_all();
            rig.tick(ship);
            rig.given.len()
        });
        ticks.max().expect("twelve ticks")
    };
    assert_eq!(busiest(&mut rig, &mut ship), 2, "half of them");
    ship.close(&rig, 0);
    assert_eq!(busiest(&mut rig, &mut ship), 4, "all of them");
}

/// ★ G-ORDER, the plants (F8-15d, ruling PH83, the second review's point B4; written before its run): A PLANTS RECORD
/// WAITS FOR HALF OF THE THREADS, AND NO COPY BEGINS BEFORE IT. While it is made the copies go on, and the next plants
/// record waits for it alone.
///
/// Example: a pilot flies toward a mountain range, and every thread solves the range's far copies. A walker stands in a
/// forest whose ground is here, but not its trees. The trees' record begins when half of the threads are free.
///
/// PREDICTED before the cure: FAILS (the copies take each thread that gets free, and the trees wait for the last copy).
#[test]
fn a_plants_record_waits_for_half_of_the_threads_and_no_copy_goes_before_it() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let forests = [12, 13].map(|tx| fine(Face::NegX, tx, 12));
    let rings: BTreeSet<LKey> = forests
        .iter()
        .flat_map(|forest| rig.work.rings(forest.1))
        .collect();
    super::bodies::stores(&mut rig, &rings.into_iter().collect::<Vec<_>>());
    let range = (0..16).map(|n| (base(Face::PosX, n % 4, n / 4), 2));
    let mut ship = Ship::of(Open {
        ground: range.collect(),
        plants: Vec::new(),
    });
    rig.tick(&mut ship);
    assert_eq!(rig.given.len(), 4, "the copies take every thread");
    ship.places.push(Open {
        ground: Vec::new(),
        plants: forests.to_vec(),
    });
    let is_plants = |job: &Job| matches!(job, Job::Plants(..));
    let is_load = |job: &Job| matches!(job, Job::LoadFinished(..));
    let mut before_it = 0;
    for tick in 1.. {
        assert!(tick < 400, "the trees never begin");
        let given = rig.given.len();
        rig.tick(&mut ship);
        let new = rig.given[given..].iter().take_while(|job| !is_plants(job));
        before_it += new.filter(|job| !is_load(job)).count();
        if rig.given.iter().any(is_plants) {
            break;
        }
        // A stored tile is read back at once; a solve ends at each fortieth tick, so three of them still run when the
        // forest's ground is here.
        while let Some(n) = rig.given.iter().position(is_load) {
            rig.answer(n);
        }
        if tick % 40 == 0 {
            rig.answer(0);
        }
    }
    assert_eq!(before_it, 0, "copies that began before the trees");
    // While the trees are made the other threads go on with the copies; the other forest waits for its turn.
    for _ in 0..3 {
        let plants = rig.given.iter().filter(|job| is_plants(job)).count();
        assert_eq!((rig.given.len(), plants), (4, 1));
        rig.tick(&mut ship);
    }
}

/// ★ G-QUIET: once everything stands that anybody reads, a tick asks the store for nothing, gives it nothing and holds
/// nothing in the memory.
#[test]
fn a_tick_with_nothing_to_do_does_nothing() {
    let world = small_world(&[(lake_at(Face::PosX, (12, 12), 1), 300)]);
    let mut rig = dry_rig(&world);
    rig.work.advances = true;
    let key = fine(Face::PosX, 12, 12);
    let mut ship = Ship::whole(&[key, base(Face::PosX, 1, 1)]);
    ship.places[0].plants = vec![key];
    rig.run(&mut ship);
    let asked = rig.asked_store();
    for _ in 0..500 {
        assert_eq!(rig.tick(&mut ship), []);
        assert_eq!(rig.given.len(), 0);
    }
    assert_eq!(rig.asked_store(), asked);
    assert!(rig.holds_nothing());
    assert_eq!(rig.work.lock().shelf.held_bytes(), 0);
}

/// ★ G-TORN: a record that does not read, or does not decode, is made again, whoever finds it: a gateway's read, a
/// solve that is finished from it, a book, or a plants record that is on its way.
#[test]
fn a_record_that_does_not_read_is_made_again() {
    let world = small_world(&[]);
    let (near, key) = (base(Face::PosX, 1, 1), fine(Face::PosX, 12, 12));
    let mut rig = dry_rig(&world);
    let mut ship = Ship::whole(&[near, key]);
    ship.places[0].plants = vec![key];
    rig.run(&mut ship);
    let whole = rig.store.take().expect("a store");
    let damages: [(FineForm, LKey, &[u8]); 5] = [
        (FineForm::Finished, near, b"no record"),
        (FineForm::Finished, key, b""),
        (FineForm::Raw, near, b"no raw solve"),
        (FineForm::Raw, key, b"nor this"),
        (FineForm::Plants, key, b"no plants"),
    ];
    let laws = Arc::clone(&rig.laws);
    let copy = |store: &LateStore| LateStore {
        shown: store
            .shown
            .iter()
            .chain(&BTreeMap::new())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
        ..LateStore::default()
    };
    let mut whole = whole;
    whole.flush();
    for (form, damaged, bytes) in damages {
        for cut in [false, true] {
            let mut rig = Rig::new(&world, &laws, 4, Some(copy(&whole)));
            let at = rig.place_of(form, damaged);
            if cut {
                // A part of it is gone from the disk.
                let rows = rig
                    .store
                    .as_ref()
                    .expect("a store")
                    .scan(&fine_tile_prefix(&at));
                let (last, _) = rows.last().expect("it stood");
                let store = rig.store.as_mut().expect("a store");
                store.shown.remove(last);
            } else {
                rig.give(&at, bytes);
            }
            // A raw solve is read again only where its finished tile is gone.
            if form == FineForm::Raw {
                let finished = rig.place_of(FineForm::Finished, damaged);
                rig.loses(&finished);
            }
            let mut ship = Ship::whole(&[near, key]);
            ship.places[0].plants = vec![key];
            for _ in 0..3 {
                rig.run(&mut ship);
                ship.reads_everything(&rig);
            }
            rig.run(&mut ship);
            let truth = rig.truth();
            for (form, made) in rig.records() {
                let at = rig.place_of(form, made);
                let store = rig.store.as_ref().expect("a store");
                let stored = read_fine_record(store, &at).expect("it reads");
                assert_eq!(stored, truth.record(form, made), "{form:?} {made:?}");
            }
            let mut reads = ship.places[0].reads();
            assert!(reads.all(|(record, need)| rig.read(record, NONE_HELD, need).is_some()));
        }
    }
}

impl Ship {
    /// Every record that a place reads goes to a gateway; what does not read lacks from now on.
    pub(super) fn reads_everything(&mut self, rig: &Rig) {
        let reads: Vec<(RecordName, u8)> = self.places.iter().flat_map(Open::reads).collect();
        for (record, need) in reads {
            if self.fact(rig, record).is_none_or(|fact| fact.finest > need) {
                continue;
            }
            let store = rig.store.as_ref().map(|store| store as &dyn Store);
            let read = match rig.work.read(store, record, NONE_HELD, need) {
                // (The disk is asked for it: the next time it is here.)
                Opened::NotYet if rig.disk.is_some() => {
                    rig.work.ahead(store, record, NONE_HELD, need);
                    continue;
                }
                read => opened(read),
            };
            if read.is_none() & rig.disk.is_none() {
                assert!(rig.stored(record).finest > need, "{record:?} stands");
            }
            let read = read.and_then(|mut cargo| unloaded(cargo.as_mut(), store).ok());
            if read.is_none() {
                self.facts.insert(record, Stored::NOTHING);
            }
        }
    }
}

/// ★ A PLANTS RECORD ON ITS WAY goes on as it was, whatever takes its place in the store meanwhile; and one that is
/// torn on the disk says so, and is made again.
#[test]
fn a_plants_record_on_its_way_goes_on_as_it_was() {
    let world = small_world(&[]);
    // (A tile whose plants are longer than a part.)
    let mut rig = dry_rig(&world);
    let keys = (0..32).map(|tx| fine(Face::PosX, tx, 12));
    let truth = rig.truth();
    let key = keys
        .into_iter()
        .find(|key| truth.plants(key.1).is_some_and(|content| content % 2 == 1))
        .expect("one in two is long");
    drop(truth);
    let mut ship = Ship::of(Open {
        ground: Vec::new(),
        plants: vec![key],
    });
    rig.run(&mut ship);
    let older = rig.truth().record(FineForm::Plants, key).expect("no lake");
    let messages = plants_messages(name_of(key), &older);
    assert!(messages.len() > 5, "a piece of it is longer than a part");
    let at = rig.place_of(FineForm::Plants, key);
    let open = |rig: &Rig| {
        let store = rig.store.as_ref().map(|store| store as &dyn Store);
        let read = rig.work.read(store, plants_of(key), NONE_HELD, 0);
        opened(read).expect("it stands")
    };
    let next = |rig: &Rig, cargo: &mut Box<dyn Cargo>| {
        cargo.next(rig.store.as_ref().map(|store| store as &dyn Store))
    };
    // Another record takes its place after the first two messages: the rest is the older one's.
    let mut cargo = open(&rig);
    let mut got: Vec<Bytes> = (0..2)
        .filter_map(|_| next(&rig, &mut cargo).ok()?)
        .collect();
    let newer = plants_record(12);
    {
        let state = &mut *rig.work.lock();
        let store = rig.store.as_mut().map(|store| store as &mut dyn Store);
        state.shelf.put(store, &at, newer.clone().into());
    }
    // (Two ticks later the store itself shows the newer one.)
    rig.tick(&mut ship);
    rig.tick(&mut ship);
    let store = rig.store.as_ref().expect("a store");
    let shown = read_fine_record(store, &at).expect("it reads");
    assert_eq!(shown.as_ref(), Some(&newer));
    while let Some(part) = next(&rig, &mut cargo).expect("it goes on") {
        got.push(part);
    }
    assert_eq!(got, messages);
    assert_eq!(
        rig.read(plants_of(key), NONE_HELD, 0),
        Some(plants_messages(name_of(key), &newer))
    );
    // The disk loses a part of the record under a gateway that is being sent it.
    let mut cargo = open(&rig);
    assert!(next(&rig, &mut cargo).is_ok_and(|part| part.is_some()));
    let store = rig.store.as_mut().expect("a store");
    let rows: Vec<Vec<u8>> = store
        .shown
        .keys()
        .filter(|row| row.starts_with(&fine_tile_prefix(&at)))
        .cloned()
        .collect();
    store.shown.remove(rows.last().expect("its rows"));
    let torn = (0..20).find_map(|_| next(&rig, &mut cargo).err());
    assert_eq!(torn, Some(Unread));
    ship.facts.insert(plants_of(key), Stored::NOTHING);
    rig.run(&mut ship);
    assert_eq!(rig.read(plants_of(key), NONE_HELD, 0), Some(messages));
}

/// ★ G-HELD-RUN (the run's control `VD_FINE_SOLVES=held`): what the store has is served and finished from its raw
/// solves, and nothing is solved; what lacks can never be made; and the run leaves no list of the far lakes behind.
#[test]
fn a_held_run_solves_nothing_and_writes_no_empty_list() {
    let world = small_world(&[(lake_at(Face::NegZ, (15, 15), 2), 300)]);
    let mut rig = dry_rig(&world);
    let (stored, half, lacks) = (
        base(Face::PosX, 1, 1),
        base(Face::PosY, 1, 1),
        base(Face::PosZ, 1, 1),
    );
    let over = fine(Face::PosZ, 12, 12);
    let truth = rig.truth();
    let mut given = vec![(
        rig.place_of(FineForm::Finished, stored),
        truth.record(FineForm::Finished, stored).expect("no lake"),
    )];
    for raw in rig.work.block_of(half).into_iter().flatten() {
        let record = truth.record(FineForm::Raw, raw).expect("no lake");
        given.push((rig.place_of(FineForm::Raw, raw), record));
    }
    drop(truth);
    for (at, record) in given {
        rig.give(&at, &record);
    }
    rig.work.solves_held = true;
    rig.work.advances = true;
    let mut ship = Ship::whole(&[stored, half, lacks, over]);
    for _ in 0..40 {
        rig.tick(&mut ship);
        assert!(rig.given.iter().all(|job| matches!(
            job,
            Job::LoadRaw(..) | Job::LoadFinished(..) | Job::Finish(..)
        )));
        rig.answer_all();
    }
    let never = Stored {
        finest: NONE_HELD,
        never: true,
    };
    for key in [stored, half] {
        assert_eq!(rig.stored(ground_of(key)).finest, 0, "{key:?}");
    }
    for key in [lacks, over] {
        assert_eq!(rig.stored(ground_of(key)), never, "{key:?}");
        assert_eq!(ship.facts[&ground_of(key)], never, "{key:?} is news");
    }
    assert!(FineTiles::far_lakes(&rig.work).is_none());
    let list = far_lakes_key(rig.work.inputs[0]);
    assert_eq!(rig.store.as_ref().expect("a store").row(&list), None);
    // A later run that solves folds the list.
    let mut rig = rig.starts_again(&world);
    rig.run(&mut Ship::default());
    assert!(FineTiles::far_lakes(&rig.work).is_some());
}

/// ★ G-ADVANCE-PACED (rulings B215 step 2, B377): the advance makes the far copies of every tile, and leaves no raw
/// solve behind; at a later start it finds them all by a few looks a tick, and then it asks for nothing.
#[test]
fn the_advance_makes_every_tiles_copies_and_finds_them_again() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    rig.work.advances = true;
    let key = base(Face::PosX, 1, 1);
    let mut ship = Ship::whole(&[key]);
    rig.run(&mut ship);
    let all = world.base_tiles().into_iter();
    let copies = all.flat_map(|tile| {
        let key = (FineLevel::L1, tile);
        [(FineForm::Far, key), (FineForm::FarWords, key)]
    });
    let mut expected: BTreeSet<(FineForm, LKey)> = copies.collect();
    // The one tile that a view reads whole stands whole, and its copies are cut from it.
    expected.remove(&(FineForm::Far, key));
    expected.insert((FineForm::Finished, key));
    assert_eq!(rig.records(), expected);
    let truth = rig.truth();
    for (form, made) in rig.records() {
        let store = rig.store.as_ref().expect("a store");
        let stored = read_fine_record(store, &rig.place_of(form, made)).expect("it reads");
        assert_eq!(stored, truth.record(form, made), "{form:?} {made:?}");
    }
    drop(truth);
    let mut rig = rig.starts_again(&world);
    rig.work.advances = true;
    // (A worker lists the tiles first, and another one finds that the far lakes' list lacks nothing.)
    rig.tick(&mut ship);
    assert!(matches!(
        rig.given[..],
        [Job::LakeTiles(_), Job::AheadTiles(_)]
    ));
    rig.answer_all();
    let (mut ticks, mut all) = (0, 0);
    loop {
        let asked = rig.asked_store();
        rig.tick(&mut ship);
        assert_eq!(rig.given.len(), 0, "nothing is made again");
        let looks = rig.asked_store() - asked;
        // (Three looks a tile: its own record, its copies, and the raw solve that an earlier life may have left. And
        // the list of the far lakes at the start. Sixty-four tiles a tick.)
        assert!(looks <= 3 * 64 + 4, "{looks}");
        if looks == 0 {
            break;
        }
        ticks += 1;
        all += looks;
    }
    assert!((2..=4).contains(&ticks), "96 tiles at 64 a tick: {ticks}");
    assert!(all <= 3 * 96 + 8, "{all}");
}

/// ★ G-WALKS (F8-15d): the two walks over every node of the body, for the tiles of the far lakes and for those of the
/// advance, are a worker's work: a tick only hands them out, each once, and each takes one of the threads. And where
/// the walk for the lakes gave nothing, the store never gets a list: an empty one would be read back in every later
/// life of the shard.
#[test]
fn the_walks_over_every_node_are_a_workers_work() {
    let world = small_world(&[(lake_at(Face::PosX, (12, 12), 1), 300)]);
    let mut rig = dry_rig(&world);
    rig.work.advances = true;
    let asked = Asked {
        viewed: true,
        anchor: Some(name_of((FineLevel::L1, HERE))),
        ..Asked::default()
    };
    for _ in 0..4 {
        rig.tick_on(&asked);
        assert!(matches!(
            rig.given[..],
            [Job::LakeTiles(_), Job::AheadTiles(HERE)]
        ));
    }
    // Of the four threads two are left for a pilot whose tile needs nine raw solves.
    let mut ship = Ship::whole(&[base(Face::PosX, 1, 1)]);
    rig.tick(&mut ship);
    assert_eq!(rig.given.len(), 4);
    ship.close(&rig, 0);
    // The first one panicked; the second one lists the tiles, and the advance makes them all.
    rig.given.remove(0);
    let nothing = Answer::LakeTiles(None);
    rig.answers.send(nothing).expect("the provider listens");
    rig.run(&mut ship);
    let list = far_lakes_key(rig.work.inputs[0]);
    assert_eq!(rig.store.as_ref().expect("a store").row(&list), None);
    assert!(FineTiles::far_lakes(&rig.work).is_none());
    assert_eq!(rig.work.lock().ahead_done.len(), world.base_tiles().len());
    // The next life of the shard makes the list.
    let mut rig = rig.starts_again(&world);
    rig.run(&mut Ship::default());
    rig.checks_the_far_list();
}

/// ★ G-OWED (F8-15d): the advance is owed from the first tick on in which a view reads tiles, also where that tick has
/// no thread for it and nobody looks any more in the next one.
#[test]
fn the_advance_is_owed_from_the_first_view_on() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    rig.work.advances = true;
    let copies = [0, 1, 2, 3].map(|t| (base(Face::PosX, t, t), 2));
    let mut ship = Ship::of(Open {
        ground: copies.into(),
        plants: Vec::new(),
    });
    rig.tick(&mut ship);
    assert_eq!(rig.given.len(), 4, "the copies take every thread");
    ship.close(&rig, 0);
    rig.run(&mut ship);
    assert_eq!(rig.work.lock().ahead_done.len(), world.base_tiles().len());
}

/// ★ G-REOPEN: a lake drains under the level that everything in the store was made with, at the start of a shard, so
/// nothing of it is in the memory. In that tick every record that read the level leaves the store, by the rules of
/// which tile reads which, and no other record does; then what a view reads is made again, and the far list with it.
///
/// (Before, a record that only the store held kept the lake's old level for ever: a wall of water at a tile's edge.)
#[test]
fn what_read_a_lakes_old_level_leaves_the_store_and_nothing_else_does() {
    let lakes = [
        // In the middle of a face, on the edge of two, at a corner of the cube, and a sea of half a face.
        lake_at(Face::PosX, (12, 12), 0),
        lake_at(Face::PosY, (31, 14), 1),
        lake_at(Face::NegX, (0, 0), 1),
        lake_at(Face::PosZ, (15, 16), 8),
    ];
    for lake in lakes {
        let world = small_world(&[(lake, 300)]);
        let laws = (0..).map(|seed| Laws::of(&world, seed));
        // (A seed whose lake passes lower in one of its tiles.)
        let none = BTreeMap::new();
        let falls = |laws: &Laws| {
            let (id, tiles) = laws.tiles.first_key_value().expect("one lake");
            let mut tiles = tiles.iter().copied();
            let low = tiles.find(|tile| laws.pass(*tile, *id, &none) < laws.words[id]);
            low.map(|tile| (*id, tile))
        };
        let (laws, (id, low)) = laws
            .filter_map(|laws| {
                let falls = falls(&laws)?;
                Some((laws, falls))
            })
            .next()
            .expect("some seed");
        let (laws, key) = (Arc::new(laws), (FineLevel::L1, low));
        let mut rig = Rig::new(&world, &laws, 4, Some(LateStore::default()));
        // The store holds every record of the world, made while the lake stood at its 8 km level.
        let word = laws.words[&id].to_le_bytes();
        let level_at = rig.work.lake_at(id);
        let level = [LAKE_LEVEL_FORM, word[0], word[1], word[2], word[3]];
        let mut given = vec![(level_at, level.to_vec())];
        for level in FineLevel::ALL {
            let mut forms = vec![FineForm::Raw, FineForm::Finished];
            forms.extend(match level {
                FineLevel::L1 => [FineForm::Far, FineForm::FarWords].to_vec(),
                FineLevel::L2 => vec![FineForm::Plants],
            });
            for tile in world.tiles(level) {
                for form in &forms {
                    let is_raw = (*form == FineForm::Raw) & (level == FineLevel::L1);
                    let record = if is_raw {
                        raw_record(solved(tile, &none))
                    } else {
                        b"old".to_vec()
                    };
                    given.push((rig.place_of(*form, (level, tile)), record));
                }
            }
        }
        // (But the tile that a view asks for, whose raw solve shows that the lake passes lower.)
        let asked = [FineForm::Raw, FineForm::Finished, FineForm::Far].map(|f| (f, key));
        let asked_at = asked.map(|(form, key)| rig.place_of(form, key));
        given.retain(|(at, _)| !asked_at.contains(at));
        let store = rig.store.as_mut().expect("a store");
        for (at, record) in &given {
            write_fine_record(store, at, record);
        }
        let rows = laws.shores.keys().flat_map(|tile| laws.far_rows(*tile, 1));
        let older = encode_far_nodes(&rows.collect::<Vec<_>>());
        store.put(&far_lakes_key(rig.work.inputs[0]), &older.into());
        store.commit();
        store.flush();
        let before = rig.records();
        assert_eq!(before.len(), given.len() - 1);
        let mut ship = Ship::whole(&[key]);
        let row = fine_key(&level_at);
        let list = far_lakes_key(rig.work.inputs[0]);
        while rig.store.as_ref().expect("a store").row(&row).is_some() {
            rig.tick(&mut ship);
            rig.answer_all();
        }
        // (The far list of the world's one lake has lost every row.)
        let left = rig.store.as_ref().expect("a store").row(&list).cloned();
        assert_eq!(left.as_deref(), Some(&encode_far_nodes(&[])[..]));
        // What read the level, tile by tile, by the rules alone.
        let work = &rig.work;
        let near = |from: Vec<LKey>, made: &BTreeSet<LKey>| from.iter().any(|t| made.contains(t));
        let block = |key: LKey| work.block_of(key).into_iter().flatten().collect::<Vec<_>>();
        let tiles = |level: FineLevel| world.tiles(level).into_iter().map(move |t| (level, t));
        let raws: BTreeSet<LKey> = tiles(FineLevel::L1)
            .filter(|(_, tile)| laws.domains[tile].contains(&id))
            .collect();
        let finished: BTreeSet<LKey> = tiles(FineLevel::L1)
            .filter(|key| near(block(*key), &raws))
            .collect();
        let fine_raws: BTreeSet<LKey> = tiles(FineLevel::L2)
            .filter(|key| near(work.reads(*key), &finished))
            .collect();
        let fine_finished: BTreeSet<LKey> = tiles(FineLevel::L2)
            .filter(|key| near(block(*key), &fine_raws))
            .collect();
        let gone = |form: FineForm, key: LKey| match (form, key.0) {
            (FineForm::Raw, FineLevel::L1) => raws.contains(&key),
            (FineForm::Raw, FineLevel::L2) => fine_raws.contains(&key),
            (FineForm::Finished, FineLevel::L2) => fine_finished.contains(&key),
            (FineForm::Plants, _) => near(work.rings(key.1), &fine_finished),
            _ => finished.contains(&key),
        };
        let stay = before
            .iter()
            .copied()
            .filter(|(form, key)| !gone(*form, *key));
        let after = rig.records();
        assert_eq!(after, stay.collect(), "the lake {id}");
        assert!(after.len() < before.len());
        // Then the tile is made again, and with it every tile of the lake, for the far list.
        rig.run(&mut ship);
        assert_eq!(
            rig.read(ground_of(key), NONE_HELD, 0),
            Some(rig.whole_messages(key))
        );
        rig.checks_the_far_list();
    }
}

impl Rig {
    /// The far lakes' list stands, holds every tile's rows as they must be, and is the one in the store.
    pub(super) fn checks_the_far_list(&self) {
        let truth = self.truth();
        let rows = self.laws.shores.keys().flat_map(|tile| {
            let content = truth.finished((FineLevel::L1, *tile));
            self.laws
                .far_rows(*tile, content.expect("every lake settled"))
        });
        let record = encode_far_nodes(&rows.collect::<Vec<_>>());
        let parts = FineTiles::far_lakes(&self.work).expect("the list is whole");
        assert_eq!(parts, self.work.far_parts_of(&record));
        if let Some(store) = &self.store {
            let row = store.row(&far_lakes_key(self.work.inputs[0]));
            assert_eq!(row.map(|row| row.to_vec()), Some(record));
        }
    }
}

/// ★ G-FAR-KEEPS (F8-15d, ruling PH83, the second review's point B5; written before its run): A LAKE THAT DRAINS TAKES
/// ITS OWN ROWS ALONE OUT OF THE FAR LAKES' LIST. Two lakes stand on two faces of a planet, and the store has their
/// list from an earlier life of the shard. One of them drains.
/// 1. The work folds the tiles again that hold a node under that lake or beside it, and no other tile.
/// 2. Until they are folded the gateways get the older list.
/// 3. A shard that dies meanwhile folds the same tiles, and no others.
/// 4. At the end the list is the one that the world's laws give.
///
/// Example: the list of the home planet's lakes took every thread of its computer for more than an hour. A pilot looks
/// at a valley whose lake passes six metres lower than its solves knew. The two tiles of that lake are folded again.
///
/// PREDICTED before the cure: FAILS at item 1 (the list goes, and the tiles of every lake are folded again).
#[test]
fn a_lake_that_drains_takes_its_own_rows_alone_out_of_the_far_list() {
    let lakes = [
        lake_at(Face::PosX, (7, 4), 0),
        lake_at(Face::NegZ, (20, 20), 1),
    ];
    let world = small_world(&lakes.map(|lake| (lake, 300)));
    let laws = Arc::new(Laws::of(&world, 1));
    let mut rig = Rig::new(&world, &laws, 4, Some(LateStore::default()));
    let mut nobody = Ship::default();
    rig.run(&mut nobody);
    rig.checks_the_far_list();
    let older = FineTiles::far_lakes(&rig.work);
    // A later life. The disk lost what stands of the first lake's own tile, so it is solved again.
    let (key, beside) = (base(Face::PosX, 0, 0), base(Face::PosX, 1, 0));
    let near = BTreeSet::from([key, beside]);
    let is_here = |(_, tiles): &(&u32, &BTreeSet<TileKey>)| tiles.contains(&key.1);
    let lake = *laws.tiles.iter().find(is_here).expect("the first lake").0;
    let mut rig = rig.starts_again(&world);
    for form in [FineForm::Raw, FineForm::Finished] {
        let gone = fine_tile_prefix(&rig.place_of(form, key));
        let store = rig.store.as_mut().expect("a store");
        store.shown.retain(|row, _| !row.starts_with(&gone));
    }
    let mut ship = Ship::whole(&[key]);
    let is_its = |job: &Job| matches!(job, Job::Solve(raw, ..) if *raw == key);
    let solve = loop {
        rig.tick(&mut ship);
        if let Some(n) = rig.given.iter().position(is_its) {
            break n;
        }
        rig.answer_all();
    };
    // Its raster shows that the lake passes lower.
    rig.answer_lower(solve, lake);
    rig.tick(&mut ship);
    assert_eq!(rig.work.lock().advance, near, "1: what is folded again");
    assert_eq!(FineTiles::far_lakes(&rig.work), older, "2: the older list");
    let mut rig = rig.starts_again(&world);
    let mut folds = BTreeSet::new();
    for tick in 0.. {
        if !rig.work.lock().advance.is_empty() {
            break;
        }
        assert!(tick < 20, "3: the next life sees what lacks");
        rig.tick(&mut nobody);
        rig.answer_all();
    }
    while !rig.work.lock().advance.is_empty() {
        folds.extend(rig.work.lock().advance.iter().copied());
        rig.tick(&mut nobody);
        rig.answer_all();
    }
    assert_eq!(folds, near, "3: what the next life folds");
    rig.run(&mut nobody);
    rig.checks_the_far_list();
}

impl Rig {
    /// ★ THE FAR GROUND that the tool folds (ruling B398, `examples/far_ground.rs`) where every 128 m tile of the world
    /// is solved: a row for each node, the lakes' own among them, and a bit for each tile.
    pub(super) fn far_ground(&self, world: &World, truth: &Truth<'_>) -> Vec<u8> {
        let edge = self.work.ctx.lattice.edge;
        let shift = FineLevel::L1.tile_nodes_shift();
        let mut solved = SolvedTiles::new(edge >> shift);
        let mut rows: BTreeMap<u32, FarNode> = BTreeMap::new();
        let land = |node| FarNode {
            node,
            share: 0,
            level_m: DRY_M,
            floor_m: DRY_M,
            dry_m: 500,
        };
        for tile in world.base_tiles() {
            solved.insert(tile);
            let nodes = self.work.nodes_of((FineLevel::L1, tile));
            rows.extend(nodes.map(|node| (node, land(node))));
        }
        for tile in self.laws.shores.keys() {
            let content = truth.finished((FineLevel::L1, *tile));
            let lake = content.expect("every lake settled");
            let lake = self.laws.far_rows(*tile, lake).into_iter();
            rows.extend(lake.map(|row| (row.node, row)));
        }
        let rows: Vec<FarNode> = rows.into_values().collect();
        encode_far_ground(&rows, &solved, edge, shift).expect("it codes")
    }

    /// The disk has `record` in the row of the far lakes' list: the tool ran while no shard did.
    pub(super) fn keeps_the_far_ground(&mut self, record: &[u8]) {
        let list = far_lakes_key(self.work.inputs[0]);
        let store = self.store.as_mut().expect("a shard with a store");
        store.put(&list, &record.to_vec().into());
        store.commit();
        store.flush();
    }
}

/// ★ G-FAR-GROUND (F8-15d, ruling PH83, the third review's point 1; written before its run): THE FAR GROUND THAT THE
/// TOOL MADE IS OFFERED AS IT STANDS, AND IT STAYS (ruling B398). The tool folds the whole solved ground of a planet
/// into one record, the lakes among it, and keeps it in the row of the far lakes' list. Two lakes stand on the planet.
/// 1. From the first tick on the gateways get that record, also in a run whose solves are held.
/// 2. No lake tile is folded for a list, and at the end of the work the record is the same.
/// 3. So it is where a lake drains: the shard's own rows are the lakes' alone, and they never take the place of it.
///
/// **Example.** The home planet's far ground holds 3.5 million nodes, and the tool takes minutes with the cluster down.
/// The planet's computer starts, and a pilot at 3 000 km sees the land and the forests that were solved. Before the
/// cure the pilot saw the 8 km rows, and after some hours the lakes' list alone stood in the store.
///
/// PREDICTED before the cure: FAILS at item 1, nothing is offered.
#[test]
fn the_far_ground_that_the_tool_made_is_offered_and_stays() {
    let lakes = [
        lake_at(Face::PosX, (7, 4), 0),
        lake_at(Face::NegZ, (20, 20), 1),
    ];
    let world = small_world(&lakes.map(|lake| (lake, 300)));
    let laws = Arc::new(Laws::of(&world, 1));
    let mut rig = Rig::new(&world, &laws, 4, Some(LateStore::default()));
    let mut nobody = Ship::default();
    rig.run(&mut nobody);
    rig.checks_the_far_list();
    let record = rig.far_ground(&world, &rig.truth());
    rig.keeps_the_far_ground(&record);
    let stands = |rig: &Rig, when: &str| {
        let parts = FineTiles::far_lakes(&rig.work);
        assert_eq!(parts, Some(rig.work.far_parts_of(&record)), "{when}");
        let list = far_lakes_key(rig.work.inputs[0]);
        let row = rig.store.as_ref().expect("a store").row(&list);
        assert_eq!(row.map(|row| row.to_vec()).as_ref(), Some(&record));
    };
    for is_held in [true, false] {
        rig = rig.starts_again(&world);
        rig.work.solves_held = is_held;
        rig.tick(&mut nobody);
        stands(&rig, "1: from the first tick on");
        assert_eq!(rig.given.len(), 0, "2: no walk for a list");
        rig.run(&mut nobody);
        stands(&rig, "2: at the end of the work");
    }
    // The disk loses what stands of the first lake's own tile, so it is solved again and shows a lower pass.
    let key = base(Face::PosX, 0, 0);
    let is_here = |(_, tiles): &(&u32, &BTreeSet<TileKey>)| tiles.contains(&key.1);
    let lake = *laws.tiles.iter().find(is_here).expect("the first lake").0;
    let mut rig = rig.starts_again(&world);
    for form in [FineForm::Raw, FineForm::Finished] {
        let gone = fine_tile_prefix(&rig.place_of(form, key));
        let store = rig.store.as_mut().expect("a store");
        store.shown.retain(|row, _| !row.starts_with(&gone));
    }
    let mut ship = Ship::whole(&[key]);
    let is_its = |job: &Job| matches!(job, Job::Solve(raw, ..) if *raw == key);
    let solve = loop {
        rig.tick(&mut ship);
        if let Some(n) = rig.given.iter().position(is_its) {
            break n;
        }
        rig.answer_all();
    };
    rig.answer_lower(solve, lake);
    rig.tick(&mut ship);
    stands(&rig, "3: in the tick in which the lake drains");
    rig.run(&mut ship);
    stands(&rig, "3: after it");
    let ground = rig.read(ground_of(key), NONE_HELD, 0);
    assert_eq!(ground, Some(rig.whole_messages(key)), "3: the near ground");
}

/// ★ AN OPEN LAKE HAS NO LEVEL IN THE STORE: a lake drains in the tick after its level settled, while the store does
/// not show the level yet, and once more later. A shard that dies then does not begin with the older level.
#[test]
fn an_open_lake_has_no_level_in_the_store() {
    let world = small_world(&[(lake_at(Face::PosX, (4, 4), 0), 300)]);
    let key = base(Face::PosX, 0, 0);
    // (A seed whose lake stands lower than its 8 km level: its tile is solved once more then.)
    let (laws, lake) = laws_where(&world, |laws, lake| falls(laws, lake, key.1));
    let mut rig = Rig::new(&world, &laws, 16, Some(LateStore::default()));
    let mut ship = Ship::whole(&[key]);
    // The eight tiles round it, which no lake reaches, and one more tick: the shelf holds nothing.
    for _ in 0..4 {
        rig.tick(&mut ship);
        let solves = |job: &Job| matches!(job, Job::Solve(..));
        while let Some(n) = rig.given.iter().position(solves) {
            rig.answer(n);
        }
    }
    for _ in 0..2 {
        while rig.level_of(lake).0.is_none() {
            rig.answer_all();
            rig.tick(&mut ship);
        }
        assert!(rig.level_of(lake).1.is_some());
        // The tile's last solve is on its way, and it shows a lower pass.
        assert_eq!(rig.given.len(), 1);
        rig.answer_lower(0, lake);
        rig.tick(&mut ship);
        assert_eq!(rig.level_of(lake), (None, None));
    }
    rig.run(&mut ship);
    let (Some(level), Some(row)) = rig.level_of(lake) else {
        panic!("it settled, and its level is stored");
    };
    let row = vd_sim::stub::built_store::decode_fine_part(&row).expect("a sound row");
    assert_eq!(row.bytes, level_record(level));
}

/// A lake's level as the store holds it.
fn level_record(level: i32) -> [u8; 5] {
    let b = level.to_le_bytes();
    [LAKE_LEVEL_FORM, b[0], b[1], b[2], b[3]]
}

/// ★ …NOR DOES A LAKE THAT SETTLES AND DRAINS IN ONE TICK: its last round says that it holds at its 8 km level, and in
/// the same tick the plain solve of the tile beside it, which another lake had asked for, shows a lower pass.
#[test]
fn a_lake_that_settles_and_drains_in_one_tick_leaves_no_level() {
    // (The lake's one node is the second of its tile: the tile beside it reads the lake's level and holds none of its
    // water.)
    let world = small_world(&[(lake_at(Face::PosX, (9, 4), 0), 300)]);
    let (own, beside) = (base(Face::PosX, 1, 0), base(Face::PosX, 0, 0));
    let (laws, lake) = laws_where(&world, |laws, lake| !falls(laws, lake, own.1));
    assert_eq!(laws.tiles[&lake], BTreeSet::from([own.1]));
    assert!(laws.domains[&beside.1].contains(&lake));
    let mut rig = Rig::new(&world, &laws, 16, Some(LateStore::default()));
    let lower = laws.words[&lake] - STEP_Q;
    rig.work.lock().plain.insert(beside.1, vec![(lake, lower)]);
    let mut ship = Ship::whole(&[beside]);
    let mut drained = false;
    for _ in 0..40 {
        rig.tick(&mut ship);
        let (level, row) = rig.level_of(lake);
        assert!(level.is_some() | row.is_none(), "an open lake has a level");
        let state = rig.work.lock();
        drained |= state.rounds.get(&lake).is_some_and(|r| r.level == lower);
        drop(state);
        rig.answer_all();
    }
    assert!(drained, "it drained");
    let (level, row) = rig.level_of(lake);
    assert_eq!(level, Some(lower));
    let row = vd_sim::stub::built_store::decode_fine_part(&row.expect("it is stored"));
    assert_eq!(row.expect("a sound row").bytes, level_record(lower));
    rig.checks_every_record();
}

/// ★ A ROUND'S ANSWER COUNTS FOR ITS OWN LEVEL ALONE: what a lake did at another level leaves the round as it is, and
/// the lake waits for the tile's own answer.
#[test]
fn a_rounds_answer_counts_for_its_own_level_alone() {
    // (A lake on the edge of two tiles that passes lower in one of them: its second round asks both.)
    let world = small_world(&[(lake_at(Face::PosX, (16, 12), 0), 300)]);
    let tiles = [tile(Face::PosX, 1, 1), tile(Face::PosX, 2, 1)];
    let (laws, lake) = laws_where(&world, |laws, lake| falls(laws, lake, tiles[0]));
    assert_eq!(laws.tiles[&lake], BTreeSet::from(tiles));
    let mut rig = Rig::new(&world, &laws, 16, Some(LateStore::default()));
    let mut ship = Ship::whole(&[(FineLevel::L1, tiles[0])]);
    let is_round = |job: &Job| matches!(job, Job::Round(..));
    rig.run_but(&mut ship, &is_round);
    let of_round = |rig: &Rig| {
        let state = rig.work.lock();
        let round = state.rounds.get(&lake).expect("the lake is open");
        (round.level, round.n, round.got.keys().copied().collect())
    };
    let (level, n, got): (i32, u32, Vec<TileKey>) = of_round(&rig);
    assert_eq!((rig.given.len(), n, got), (2, 1, Vec::new()));
    // The first tile's answer is of the level that the lake left; the second one answers what it was asked.
    let older = Answer::Round(lake, laws.words[&lake], tiles[0], None);
    rig.answers.send(older).expect("the provider listens");
    let second = |job: &Job| matches!(job, Job::Round(_, _, of, _) if *of == tiles[1]);
    let second = rig.given.iter().position(second).expect("its job");
    rig.answer(second);
    rig.tick(&mut ship);
    assert_eq!(of_round(&rig), (level, 1, vec![tiles[1]]));
    rig.run(&mut ship);
    rig.checks_every_record();
}

/// ★ WHAT IS BEING MADE UNDER A LAKE'S OLD LEVEL IS THROWN AWAY: a finished tile and a 16 m tile's plants are with the
/// workers when the lake drains. Neither is stored when it lands, and both are made again from the new solves.
#[test]
fn what_is_being_made_under_a_lakes_old_level_is_thrown_away() {
    // The lake stands on the edge of the tiles 3 and 4, and both of their solves name its level: the first one goes
    // into the finished tile and (by the finished ground that a 16 m solve reads) into the plants; the second one is
    // still with a worker, and shows the lower pass.
    let body = small_body(64);
    let lattice = body.macro_lattice().expect("a lattice");
    let lake = BTreeSet::from([lattice.index(Face::PosX, 32, 28)]);
    let world = World::new(body, &[(lake, 300)]);
    let (holds, drains) = (tile(Face::PosX, 3, 3), tile(Face::PosX, 4, 3));
    let (laws, lake) = laws_where(&world, |laws, lake| {
        !falls(laws, lake, holds) & falls(laws, lake, drains)
    });
    let mut rig = Rig::new(&world, &laws, 64, Some(LateStore::default()));
    let level_at = rig.work.lake_at(lake);
    rig.give(&level_at, &level_record(laws.words[&lake]));
    let finished = base(Face::PosX, 2, 4);
    let planted = fine(Face::PosX, 12, 12);
    let mut ship = Ship::whole(&[finished, base(Face::PosX, 5, 3)]);
    ship.places[0].plants = vec![planted];
    let is_solve = |job: &Job| matches!(job, Job::Solve((FineLevel::L1, of), ..) if *of == drains);
    let stays = |job: &Job| match job {
        Job::Finish(key, _) => *key == finished,
        Job::Plants(..) => true,
        job => is_solve(job),
    };
    rig.run_but(&mut ship, &stays);
    assert_eq!(rig.given.len(), 3, "the solve, the tile and the plants");
    assert!(rig.level_of(lake).0.is_some());
    let solve = rig.given.iter().position(is_solve).expect("the solve");
    rig.answer(solve);
    rig.tick(&mut ship);
    assert_eq!(rig.level_of(lake), (None, None), "it drains");
    // Now the two land that were made under the old level.
    let is_old = |job: &Job| matches!(job, Job::Finish(..) | Job::Plants(..));
    while let Some(n) = rig.given.iter().position(is_old) {
        rig.answer(n);
    }
    rig.tick(&mut ship);
    let records = [ground_of(finished), plants_of(planted)];
    for record in records {
        assert_eq!(rig.stored(record), Stored::NOTHING, "{record:?}");
    }
    rig.run(&mut ship);
    for record in records {
        assert_eq!(rig.stored(record).finest, 0, "{record:?}");
    }
    rig.checks_every_record();
}

/// ★ THE ADVANCE MAKES A DRAINED LAKE'S TILES AGAIN, with nobody looking at them: it was done, and then a solve for a
/// view shows that a lake passes lower. Every tile that was made under the old level stands again at the end.
#[test]
fn the_advance_makes_a_drained_lakes_tiles_again() {
    let world = small_world(&[(lake_at(Face::PosX, (12, 12), 0), 300)]);
    let own = tile(Face::PosX, 1, 1);
    let (laws, lake) = laws_where(&world, |laws, lake| !falls(laws, lake, own));
    let mut rig = Rig::new(&world, &laws, 4, Some(LateStore::default()));
    rig.work.advances = true;
    // (The advance begins at the first tile that anybody reads: here one on the other side of the body.)
    rig.run(&mut Ship::whole(&[base(Face::NegX, 1, 1)]));
    let standing = |rig: &Rig| -> BTreeSet<TileKey> {
        let records = rig.records().into_iter();
        let ground = records.filter(|(form, _)| *form != FineForm::Raw);
        ground.map(|(_, (_, tile))| tile).collect()
    };
    let all: BTreeSet<TileKey> = world.base_tiles().into_iter().collect();
    assert_eq!(standing(&rig), all);
    // A view reads a tile beside the lake's whole; the solve of the lake's tile left with the advance, so it is made
    // again.
    let mut ship = Ship::whole(&[base(Face::PosX, 2, 1)]);
    let is_own = |job: &Job| matches!(job, Job::Solve((_, of), ..) if *of == own);
    rig.run_but(&mut ship, &is_own);
    let solve = rig.given.iter().position(is_own).expect("the solve");
    rig.answer_lower(solve, lake);
    rig.tick(&mut ship);
    assert_eq!(rig.level_of(lake), (None, None), "it drains");
    assert_eq!(all.difference(&standing(&rig)).count(), 9);
    rig.run(&mut ship);
    assert_eq!(standing(&rig), all);
    rig.checks_every_record();
}

/// ★ G-GROUND-ALONE: the ground under a parked child is made with nobody looking, and it joins the bodies' book with
/// its word. Each tile that was made for it is news once, also those that no body stands on: a crate may rest on the
/// coarser ground there. (Such a crate wakes, and its step waits until the tile is read back: rule W, G-BODY-COMES.)
#[test]
fn the_ground_under_a_parked_child_is_made_with_nobody_looking() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let kept = [base(Face::PosX, 1, 1), fine(Face::PosX, 12, 12)];
    let bodies = rig.work.bodies();
    bodies.keeps_these(kept.into_iter().collect());
    let told = rig.run(&mut Ship::default());
    let truth = rig.truth();
    let word = |key: LKey| {
        let record = truth.record(FineForm::Finished, key).expect("no lake");
        crate::body_ground::word_of(&record)
    };
    let made = rig.records().into_iter();
    let made = made.filter(|(form, _)| *form == FineForm::Finished);
    let made: Vec<(LKey, u64)> = made.map(|(_, key)| (key, word(key))).collect();
    assert_eq!(
        made.len(),
        9 + 1,
        "the nine 128 m tiles round it, and the 16 m one"
    );
    // (The gateways' record keeper hears of each one too, in the tick that it lands in, though no window held it.)
    let whole = Stored {
        finest: 0,
        never: false,
    };
    let mut heard: Vec<LKey> = told
        .iter()
        .filter(|(_, stored)| *stored == whole)
        .filter_map(|((tile, _), _)| key_of(*tile))
        .collect();
    heard.sort_unstable();
    let names: Vec<LKey> = made.iter().map(|(key, _)| *key).collect();
    assert_eq!((heard, told.len()), (names, made.len()));
    assert_eq!(bodies.take_changed(), made);
    let news = kept.map(|key| (key, word(key)));
    for (key, word) in news {
        assert_eq!(bodies.word(key), Some(word));
    }
    let content = |book: &FineBook, tile| book.rivers(tile).and_then(carried);
    let now = bodies.now();
    let [base, finer] = now.books();
    assert_eq!(content(base, kept[0].1), truth.finished(kept[0]));
    assert_eq!(content(finer, kept[1].1), truth.finished(kept[1]));
    assert_eq!(bodies.held().0, 2);
    drop(truth);
    assert!(rig.holds_nothing(), "the work itself holds none of it");
    // It is let go when the child leaves, and that is no news; read back, it is the same ground.
    bodies.keeps_these(BTreeSet::new());
    assert_eq!(bodies.held(), (0, 0));
    assert_eq!(bodies.take_changed(), []);
    assert_eq!(
        bodies.first_kept(),
        Some(kept[0]),
        "where the advance begins"
    );
    bodies.keeps_these(BTreeSet::from([kept[1]]));
    rig.run(&mut Ship::default());
    assert_eq!(bodies.take_changed(), [news[1]]);
}

/// ★ THE BODIES' TURN: the ground under a parked child goes before the copies that a view reads, the ground under a
/// body that moves goes after them.
#[test]
fn a_parked_childs_ground_goes_before_the_copies_and_a_moving_bodys_after() {
    let world = small_world(&[]);
    let radius_m = world.body.radius_m();
    let copies = base(Face::PosY, 1, 1);
    let first_finished = |moving: bool| -> Vec<LKey> {
        let mut rig = dry_rig(&world);
        let bodies = rig.work.bodies();
        if moving {
            bodies.tread([radius_m + 900.0, 0.0, 0.0], 0.0);
        } else {
            bodies.keeps_these(BTreeSet::from([base(Face::PosX, 1, 1)]));
        }
        let mut ship = Ship::of(Open {
            ground: vec![(copies, 2)],
            plants: Vec::new(),
        });
        let mut made = Vec::new();
        for _ in 0..200 {
            rig.tick(&mut ship);
            made.extend(rig.given.iter().filter_map(|job| match job {
                Job::Finish(key, _) => Some(*key),
                _ => None,
            }));
            rig.answer_all();
        }
        made
    };
    let parked = first_finished(false);
    assert_eq!(parked, [base(Face::PosX, 1, 1), copies]);
    let moving = first_finished(true);
    assert_eq!(moving.first(), Some(&copies));
    assert!(moving.len() > 1, "the ground under the body follows");
}

/// ★ G-GROUND-LEAVES, the shard's half: the ground round a place where a body moved stays for three seconds after the
/// last step there, and leaves then; that is no news. When something comes back it is read from the store, and its word
/// is the same. (★ RESTATED with rule (z) of F8-17a: it was ten seconds, and the ground of both levels.)
#[test]
fn the_ground_of_a_body_that_left_leaves_without_a_change() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let bodies = rig.work.bodies();
    let at = [0.0, 0.0, world.body.radius_m() + 600.0];
    let mut ship = Ship::default();
    rig.steps = vec![at];
    rig.run(&mut ship);
    rig.steps.clear();
    let (held, _) = bodies.held();
    assert_eq!(
        held, 4,
        "the tiles of the finest level round the middle of a face"
    );
    // (Every tile that was made was news; the bodies hold some of them.)
    let mut first = bodies.take_changed();
    first.retain(|(key, word)| bodies.word(*key) == Some(*word));
    assert_eq!(first.len(), held);
    // A body that goes on moving there holds it; one that is high over the ground holds nothing.
    bodies.tread([0.0, 50_000.0 + world.body.radius_m(), 0.0], 0.0);
    for _ in 0..30 {
        bodies.tread(at, 0.0);
        for _ in 0..10 {
            rig.tick(&mut ship);
        }
        assert_eq!(bodies.held().0, held);
    }
    let left = (0..400).position(|_| {
        rig.tick(&mut ship);
        bodies.held() == (0, 0)
    });
    let left = left.expect("it leaves");
    assert!((50..=80).contains(&left), "{left} ticks");
    assert_eq!(bodies.take_changed(), []);
    let reads = rig.asked_store();
    bodies.tread(at, 0.0);
    rig.run(&mut ship);
    assert!(rig.asked_store() > reads);
    assert_eq!(bodies.take_changed(), first);
    assert_eq!(bodies.word(first[0].0), Some(first[0].1));
}

/// ★ A LAKE DRAINS UNDER A PARKED CHILD: the child stands on the ground that it has until the new one is made, and then
/// the ground is another one, by its word.
///
/// ★ And where the child is at rest, so that nobody holds its tile (G-BODY-LOST; F8-17a, rule (i); the step 1 plan's
/// §3.127): the realm takes the tile's record back, and that is news with the word that nobody knows. The child asks for
/// its ground, the tile is made with nobody looking, and it comes with its new word. PREDICTED before its run: PASSES.
#[test]
fn a_parked_child_keeps_its_ground_until_the_new_one_is_made() {
    for is_held in [true, false] {
        a_lake_drains_under_a_parked_child(is_held);
    }
}

fn a_lake_drains_under_a_parked_child(is_held: bool) {
    let world = small_world(&[(lake_at(Face::PosX, (15, 12), 1), 300)]);
    let none = BTreeMap::new();
    // (A seed whose lake holds in the child's tile and passes lower in the other one of its tiles.)
    let child = tile(Face::PosX, 1, 1);
    let mut laws = Laws::of(&world, 0);
    let seed = (0..1_000).find(|seed| {
        laws.seed = *seed;
        let (id, tiles) = laws.tiles.first_key_value().expect("one lake");
        let falls = |tile: &TileKey| laws.pass(*tile, *id, &none) < laws.words[id];
        !falls(&child) & tiles.iter().any(falls)
    });
    laws.seed = seed.expect("some seed");
    let laws = Arc::new(laws);
    let id = *laws.words.first_key_value().expect("one lake").0;
    let mut rig = Rig::new(&world, &laws, 4, Some(LateStore::default()));
    // The store has the lake's level at its 8 km word, as if its rounds had found no lower pass, and the child's tile
    // made with it.
    let word = laws.words[&id].to_le_bytes();
    let level = [LAKE_LEVEL_FORM, word[0], word[1], word[2], word[3]];
    let level_at = rig.work.lake_at(id);
    rig.give(&level_at, &level);
    let key = (FineLevel::L1, child);
    let older = rig.truth().record(FineForm::Finished, key);
    let older = older.expect("the lake's level is known");
    let finished_at = rig.place_of(FineForm::Finished, key);
    rig.give(&finished_at, &older);
    // The realm's own work, the far lakes' list, finds the lower pass.
    let bodies = rig.work.bodies();
    let asks = || bodies.keeps_these(BTreeSet::from([key]));
    if is_held {
        asks();
    }
    let is_known = |word: &u64| *word != Patch::UNKNOWN;
    let (mut ship, mut words) = (Ship::default(), Vec::new());
    for _ in 0..300 {
        rig.tick(&mut ship);
        let news = bodies.take_changed().into_iter();
        let news = news.filter(|(made, _)| *made == key).map(|(_, word)| word);
        let news: Vec<u64> = news.collect();
        if !news.iter().all(is_known) {
            asks();
        }
        words.extend(news);
        let last = words.last().copied().filter(is_known);
        assert_eq!(bodies.word(key), last, "it stands on the last news");
        rig.answer_all();
    }
    assert!(rig.holds_nothing(), "the work is done");
    let newer = rig.truth().record(FineForm::Finished, key);
    let newer = newer.expect("every lake settled");
    assert_ne!(newer, older);
    let word = crate::body_ground::word_of;
    let first = if is_held {
        word(&older)
    } else {
        Patch::UNKNOWN
    };
    assert_eq!(words, [first, word(&newer)]);
}

/// ★ A JOB THAT PANICS IS A REFUSAL, AND ITS WORKER GOES ON (F8-15d): the provider's own thread, and not a played one,
/// gets a block of rasters that hold no points, twice. Each time it answers that the tile cannot be made.
#[test]
fn a_job_that_panics_is_a_refusal_and_its_worker_goes_on() {
    let world = World::new(small_body(32), &[]);
    let artifact = Arc::clone(&world.artifact);
    let work = FineWork::new(REALM, world.body, artifact, 1).expect("the fine levels");
    let no_points = Field {
        gx0: 0,
        gy0: 0,
        w: 512,
        h: 512,
        v: Vec::new(),
    };
    let raw = Arc::new(RawTile {
        planes: std::array::from_fn(|_| no_points.clone()),
        links: Vec::new(),
    });
    let key = (FineLevel::L1, HERE);
    for round in 0..2 {
        let block = work.block_of(key);
        let block = block.map(|tile| tile.map(|(_, tile)| (tile, Arc::clone(&raw))));
        let job = Job::Finish(key, Box::new(block));
        FineWork::submit(&mut work.lock(), &work.ctx, &work.meter, job);
        let mut answers = Vec::new();
        for _ in 0..2_000 {
            answers.extend(FineWork::answers(&mut work.lock()));
            if !answers.is_empty() {
                break;
            }
            std::thread::park_timeout(std::time::Duration::from_millis(5));
        }
        let Some(Answer::Finished(at, made)) = answers.pop() else {
            panic!("round {round}: the job got no answer");
        };
        assert_eq!((at, made.is_some()), (key, false), "round {round}");
    }
}
