//! ★ THE READER'S GATES (F8-17a, ruling PH83; the step 1 plan's §3.127, rules (b) and (c); written before their run):
//! another one than the tick reads the disk for the ground, and the tick waits for no disk. The random story runs them
//! all together ([`super::story`]).

use super::gates::*;
use super::reader::{Found, Moment, Question, Reader, Turn, far_of};
use super::shelf::{KNOWN_KEPT, Said};
use super::*;
use vd_core::glam::DVec3;
use vd_core::rng::SplitMix64;
use vd_sim::stub::built_store::fine_part_key;

/// A shard that starts over the store of an earlier life, which made these tiles whole, and the plants of the 16 m ones;
/// with a disk that the test plays.
fn starts_cold(world: &World, tiles: &[LKey]) -> Rig {
    let mut rig = dry_rig(world);
    let mut ship = Ship::whole(tiles);
    ship.places[0].plants = fine_ones(tiles);
    rig.run(&mut ship);
    let mut rig = rig.starts_again(world);
    rig.plays_the_disk();
    rig
}

/// The 16 m tiles among these.
pub(super) fn fine_ones(tiles: &[LKey]) -> Vec<LKey> {
    let fine = tiles.iter().filter(|(level, _)| *level == FineLevel::L2);
    fine.copied().collect()
}

/// How many jobs run that make something (the two walks at the start only list tiles).
fn makes(rig: &Rig) -> usize {
    let walks = |job: &&Job| matches!(job, Job::LakeTiles(_) | Job::AheadTiles(_));
    rig.given.iter().filter(|job| !walks(job)).count()
}

const HERE_WHOLE: Stored = Stored {
    finest: 0,
    never: false,
};

/// ★ G-ASKED 1: WHAT THE STORE HAS IS ASKED ONCE, AND THE ANSWER IS NEWS ONCE. A place reads a tile that stands with its
/// plants, one that lacks, and one whose first row does not read. While the disk does not answer, nothing is news and
/// nothing is made, however many ticks go by. Then each answer is news in one tick; and what lacks, or does not read, is
/// made.
///
/// **Example.** A pilot comes over a valley that somebody saw a week ago, and the disk of the planet's computer is busy
/// for a fifth of a second. No tile of the valley is solved again meanwhile.
///
/// PREDICTED: PASSES; and FAILS where an asked tile counts as one that lacks (its solve begins).
#[test]
fn g_asked_each_answer_is_news_once() {
    let world = small_world(&[]);
    let (here, torn) = (fine(Face::PosX, 12, 12), fine(Face::PosX, 13, 12));
    let gone = fine(Face::PosY, 5, 5);
    let mut rig = starts_cold(&world, &[here, torn]);
    let at = fine_key(&rig.place_of(FineForm::Finished, torn));
    let store = rig.store.as_mut().expect("a store");
    store.shown.insert(at, b"no row".to_vec().into());
    let mut ship = Ship::whole(&[here, gone, torn]);
    ship.places[0].plants = vec![here, gone];
    for _ in 0..5 {
        assert_eq!(rig.tick(&mut ship), [], "the disk did not answer");
        assert_eq!(makes(&rig), 0, "nothing is made meanwhile");
    }
    assert_eq!(rig.disk_answers(), 5, "one question a record");
    let news: BTreeMap<RecordName, Stored> = rig.tick(&mut ship).into_iter().collect();
    let expected = [
        (ground_of(here), HERE_WHOLE),
        (plants_of(here), HERE_WHOLE),
        (ground_of(gone), Stored::NOTHING),
        (plants_of(gone), Stored::NOTHING),
        (ground_of(torn), Stored::NOTHING),
    ];
    assert_eq!(news, expected.into());
    let later = rig.run(&mut ship);
    for (record, made) in [ground_of(gone), plants_of(gone), ground_of(torn)]
        .map(|record| (record, 1))
        .into_iter()
        .chain([(ground_of(here), 0), (plants_of(here), 0)])
    {
        let times = later.iter().filter(|(name, _)| *name == record).count();
        assert_eq!(times, made, "{record:?}");
        assert_eq!(ship.facts[&record], HERE_WHOLE, "{record:?}");
        assert_eq!(rig.has(record), HERE_WHOLE, "{record:?}");
    }
}

/// The bytes of a large record of these tests: 100 MiB.
const LARGE_ONE: usize = 100 << 20;

/// A shelf over a store of its own, and a disk that the test plays; without one the shelf reads the store itself.
struct Shelved {
    shelf: Shelf,
    store: LateStore,
    disk: Option<PlayedDisk>,
}

impl Shelved {
    fn new(has_disk: bool) -> Shelved {
        let mut shelf = Shelf::default();
        let disk = has_disk.then(|| {
            let (reader, disk) = PlayedDisk::new();
            shelf.reads_by(reader);
            disk
        });
        let store = LateStore::default();
        Shelved { shelf, store, disk }
    }

    /// The disk has these records.
    fn holding(records: &[(FineAt, Vec<u8>)]) -> Shelved {
        let mut shelved = Shelved::new(true);
        for (at, record) in records {
            write_fine_record(&mut shelved.store, at, record);
        }
        shelved.store.commit();
        shelved.store.flush();
        shelved
    }

    /// A tick begins. What is news.
    fn begins(&mut self) -> Vec<FineAt> {
        self.shelf.turn(Some(&mut self.store as &mut dyn Store));
        self.shelf.hears()
    }

    /// It ends.
    fn ends(&mut self) {
        self.shelf.commit(Some(&mut self.store as &mut dyn Store));
    }

    fn look(&mut self, at: &FineAt) -> Said<bool> {
        self.shelf.look(Some(&self.store), at, How::VIEW)
    }

    fn nears(&mut self, at: &FineAt) -> Said<usize> {
        self.shelf.nears(Some(&self.store), at, How::OUT)
    }

    fn whole(&mut self, at: &FineAt) -> Said<Arc<[u8]>> {
        self.shelf.whole(Some(&self.store), at, How::OUT)
    }

    fn put(&mut self, at: &FineAt, record: &[u8]) {
        let store = Some(&mut self.store as &mut dyn Store);
        self.shelf.put(store, at, record.into());
    }

    fn take_back(&mut self, at: &FineAt) {
        let store = Some(&mut self.store as &mut dyn Store);
        self.shelf.take_back(store, at);
    }

    /// The disk reads what waits. How many questions that were.
    fn reads(&mut self) -> usize {
        let disk = self.disk.as_mut().expect("a played disk");
        disk.reads(&self.store, usize::MAX)
    }

    /// It tells the answer at `n` of those that it read, the first one that it took at nought.
    fn tells(&mut self, n: usize) {
        self.disk.as_mut().expect("a played disk").tells(n);
    }

    /// Every question gets its answer, and a tick begins.
    fn answers(&mut self) -> Vec<FineAt> {
        let disk = self.disk.as_mut().expect("a played disk");
        disk.answers(&self.store);
        self.begins()
    }

    /// All of a record is asked for, and the disk reads it and says that it has [`LARGE_ONE`] bytes.
    fn reads_a_large_one(&mut self, at: &FineAt) {
        assert_eq!(self.nears(at), Said::Asked);
        assert_eq!(self.reads(), 1);
        let large = Found::Stands {
            owes: false,
            parts: 1,
            bytes: LARGE_ONE,
        };
        self.disk.as_mut().expect("a disk").read[0].1 = (large, None);
        self.tells(0);
        self.begins();
    }

    /// Every row as the disk will have it once the batch in flight is there.
    fn rows(&self) -> BTreeMap<Vec<u8>, Bytes> {
        let keys = self.store.keys().into_iter();
        let rows = keys.filter_map(|key| Some((key.clone(), self.store.row(&key)?.clone())));
        rows.collect()
    }
}

/// The `n`-th place for a record of a form.
fn some_place(form: FineForm, n: u32) -> FineAt {
    FineAt {
        form,
        input: 7,
        level: 1,
        face: 0,
        tx: n,
        ty: 3,
    }
}

/// ★ G-ASKED 2: A LATE ANSWER CHANGES NOTHING, AND ONE QUESTION SERVES ALL. The disk says that a record lacks, and it was
/// written meanwhile; it says that one stands, and it was taken back meanwhile. Who asks for the whole of a record is not
/// served by the answer to a look. And where the work and a view ask for one record, one question goes, and its answer is
/// news.
///
/// **Example.** The disk looks for a tile of the home belt while a worker ends that very tile. The disk's "it is not
/// here" comes a tick later, and the pilot over the belt keeps the tile.
///
/// PREDICTED: PASSES; and FAILS where an answer counts whatever ticket it has.
#[test]
fn g_asked_a_late_answer_changes_nothing() {
    let [made, lost, wide, both] = [0, 1, 2, 3].map(|n| some_place(FineForm::Finished, n));
    let record = raw_record(1);
    let mut s = Shelved::holding(&[
        (lost, record.clone()),
        (wide, record.clone()),
        (both, record.clone()),
    ]);
    s.begins();
    assert_eq!([s.look(&made), s.look(&lost)], [Said::Asked; 2]);
    assert_eq!([s.look(&made), s.look(&lost)], [Said::Asked; 2]);
    assert_eq!(s.reads(), 2, "one question a record");
    s.put(&made, &record);
    s.take_back(&lost);
    s.ends();
    s.tells(0);
    s.tells(0);
    assert_eq!(s.begins(), [], "nobody waits for them any more");
    assert_eq!(
        [s.look(&made), s.look(&lost)],
        [Said::Here(false), Said::Gone]
    );
    assert_eq!(
        s.whole(&made),
        Said::Asked,
        "the store has it, and it was not read"
    );
    assert_eq!(s.answers(), [made]);
    assert_eq!(s.whole(&made), Said::Here(record.clone().into()));

    // A look, and then the whole of it. (That one is read first, because it goes out next. The look is told first.)
    assert_eq!((s.look(&wide), s.nears(&wide)), (Said::Asked, Said::Asked));
    assert_eq!(
        s.reads(),
        2,
        "a look does not serve who needs the whole of it"
    );
    s.tells(1);
    assert_eq!(s.begins(), []);
    assert_eq!(s.look(&wide), Said::Asked);
    s.tells(0);
    assert_eq!(s.begins(), [wide]);
    assert_eq!(s.nears(&wide), Said::Here(fine_rows_bytes(&record)));
    assert_eq!(s.look(&wide), Said::Here(false));

    // The work asks, and a view after it.
    let store = Some(&s.store as &dyn Store);
    let work = s.shelf.look(store, &both, How::work(Turn::Views));
    assert_eq!((work, s.look(&both)), (Said::Asked, Said::Asked));
    assert_eq!(s.reads(), 1, "one question serves both");
    s.tells(0);
    assert_eq!(s.begins(), [both], "a view waits for it");

    // A question that waits serves nobody who needs more of the record, and nobody whose turn is before its own.
    let goes_next = How::work(Turn::Next);
    for (n, first, then) in [
        (4, goes_next, How::OUT),
        (5, How::work(Turn::Idle), How::VIEW),
    ] {
        let at = some_place(FineForm::Finished, n);
        for how in [first, then, first] {
            let said = s.shelf.look(Some(&s.store), &at, how);
            assert_eq!(said, Said::Asked);
        }
        assert_eq!(s.reads(), 2, "{first:?}, and then {then:?}");
        assert_eq!(
            s.answers(),
            [at],
            "the answer to the second one is news, once"
        );
    }
}

/// How many bytes the rows of a record have.
fn fine_rows_bytes(record: &[u8]) -> usize {
    let mut store = LateStore::default();
    write_fine_record(&mut store, &some_place(FineForm::Raw, 0), record);
    store.commit();
    store.flush();
    store.shown.values().map(|row| row.len()).sum()
}

/// ★ G-ASKED 3: A SHELF WITH A SLOW DISK IS THE ONE WITH NONE. Two shelves over two stores that are the same get the same
/// orders in a random order: records of one to three rows are written and taken back, looked for and read. The tick reads
/// the one store itself; the disk of the other one answers some ticks later. What the slow one says is `Asked`, or it is
/// what the other one says; after each tick the two stores have the same rows; and once the disk has answered, the two
/// say the same of each record.
///
/// PREDICTED: PASSES; and FAILS where a record that is written over an older one leaves a row of that one.
#[test]
fn g_asked_a_shelf_with_a_slow_disk_is_the_one_with_none() {
    for seed in 0..60 {
        two_shelves(seed);
    }
}

fn two_shelves(seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let forms = [
        FineForm::Raw,
        FineForm::Finished,
        FineForm::Far,
        FineForm::Plants,
    ];
    let places = forms.map(|form| [0, 1, 2, 3].map(|n| some_place(form, n)));
    let places: Vec<FineAt> = places.into_iter().flatten().collect();
    let some = |rng: &mut SplitMix64| raw_record(rng.range_u64(1, 1 << 20) as i32);
    let mut both = [true, false].map(Shelved::new);
    for at in &places {
        if rng.chance(0.5) {
            let record = some(&mut rng);
            for s in &mut both {
                write_fine_record(&mut s.store, at, &record);
            }
        }
    }
    for s in &mut both {
        s.store.commit();
        s.store.flush();
    }
    let mut asked = 0;
    for tick in 0..100 {
        for s in &mut both {
            s.begins();
        }
        for _ in 0..rng.range_u64(0, 5) {
            let at = places[rng.range_u64(0, places.len() as u64) as usize];
            match rng.range_u64(0, 6) {
                0 | 1 => {
                    let record = some(&mut rng);
                    for s in &mut both {
                        s.put(&at, &record);
                    }
                }
                2 => {
                    for s in &mut both {
                        s.take_back(&at);
                    }
                }
                3 | 4 => {
                    // (Half of the looks for a finished tile look for its far copies too.)
                    let or_far = (at.form == FineForm::Finished) & rng.chance(0.5);
                    let how = How::VIEW.or_far(or_far);
                    let [slow, now] = both
                        .each_mut()
                        .map(|s| s.shelf.look(Some(&s.store), &at, how));
                    asked += usize::from(slow == Said::Asked);
                    assert!(
                        (slow == Said::Asked) | (slow == now),
                        "{seed}: {slow:?} {now:?}"
                    );
                }
                _ => {
                    let [slow, now] = both.each_mut().map(|s| s.whole(&at));
                    asked += usize::from(slow == Said::Asked);
                    assert!(
                        (slow == Said::Asked) | (slow == now),
                        "{seed}, {tick}: {at:?}"
                    );
                }
            }
        }
        for s in &mut both {
            s.ends();
        }
        assert_eq!(both[0].rows(), both[1].rows(), "seed {seed}, tick {tick}");
        if rng.chance(0.5) {
            for s in &mut both {
                s.store.land();
            }
        }
        let [Shelved { disk, store, .. }, _] = &mut both;
        let disk = disk.as_mut().expect("a played disk");
        disk.reads(store, rng.range_u64(0, 4) as usize);
        for n in (0..disk.read.len()).rev() {
            if rng.chance(0.4) {
                disk.tells(n);
            }
        }
    }
    // (The first time a record of the last tick can stand in the shelf's own hands.)
    for _ in 0..2 {
        for at in &places {
            let _ = both[0].whole(at);
        }
        both[0].answers();
        both[1].begins();
    }
    for at in &places {
        let [slow, now] = both.each_mut().map(|s| (s.look(at), s.whole(at)));
        assert_eq!(slow, now, "seed {seed}: {at:?}");
    }
    assert!(asked > 10, "seed {seed}: the disk is asked");
}

/// ★ G-ASKED 4: A RECORD THAT DOES NOT READ LEAVES THE STORE WHOLE. The first row of a long record does not read, or its last
/// row is gone. Somebody asks for it, and it is no record: each of its rows leaves the store, and a shorter one that
/// takes its place stands alone and reads.
///
/// **Example.** The planet's computer lost its power while its disk wrote a tile of the home belt. A pilot comes over the
/// belt a day later: the tile is made again, and nothing of the old one stays behind the new one.
///
/// PREDICTED: PASSES; and FAILS where a record whose first row does not read counts as one that is not there (its rows
/// stay, and the new record does not read).
#[test]
fn g_asked_what_does_not_read_leaves_the_store_whole() {
    let at = some_place(FineForm::Finished, 0);
    let (long, short) = (raw_record(2), raw_record(3));
    for is_first in [true, false] {
        let mut s = Shelved::holding(&[(at, long.clone())]);
        assert_eq!(s.rows().len(), 3);
        if is_first {
            let key = fine_part_key(&at, 0);
            s.store.shown.insert(key, b"no row".to_vec().into());
        } else {
            s.store.shown.remove(&fine_part_key(&at, 2));
        }
        s.begins();
        assert_eq!(s.look(&at), Said::Asked);
        for _ in 0..3 {
            s.answers();
            let _ = s.whole(&at);
            s.ends();
        }
        assert_eq!(
            (s.look(&at), s.whole(&at)),
            (Said::Gone, Said::Gone),
            "first: {is_first}"
        );
        assert_eq!(
            s.rows(),
            BTreeMap::new(),
            "first: {is_first}: no row of it stays"
        );
        s.put(&at, &short);
        s.ends();
        s.answers();
        assert_eq!(s.rows().len(), 1);
        let _ = s.whole(&at);
        s.answers();
        assert_eq!(
            s.whole(&at),
            Said::Here(short.clone().into()),
            "first: {is_first}"
        );
    }
}

/// ★ G-ASKED 5: WHAT STANDS IS READ BACK, AND NOBODY ASKS FOR WHAT IT WAS MADE FROM. A 16 m tile lacks, and the nine
/// 128 m tiles round it stand, which its solves read. The disk is asked for each of the nine: whether it stands, and then
/// for all of it. The raw tiles that they were made from are asked for by nobody.
///
/// **Example.** A pilot comes over a valley of the home planet that has its hills since a year ago and no 16 m ground yet.
/// Its first tile costs the disk eighteen questions about the hills, and nobody reads the megabytes that they were made
/// from.
///
/// PREDICTED: PASSES; and FAILS where a tile's making begins while the disk is asked whether it stands.
#[test]
fn g_asked_what_stands_is_read_back_and_nobody_asks_what_it_was_made_from() {
    let world = small_world(&[]);
    let mut rig = starts_cold(&world, &[fine(Face::PosX, 12, 12)]);
    let valley = fine(Face::PosX, 12, 9);
    let mut ship = Ship::whole(&[valley]);
    let ticks = rig.disk_run(&mut ship);
    assert_eq!(rig.has(ground_of(valley)), HERE_WHOLE);
    let level = rig
        .place_of(FineForm::Finished, base(Face::PosX, 1, 1))
        .level;
    let mut hills: BTreeMap<FineAt, Vec<bool>> = BTreeMap::new();
    for question in ticks.iter().flatten().flatten() {
        if question.at.level == level {
            hills.entry(question.at).or_default().push(question.warms);
        }
    }
    let forms: BTreeSet<FineForm> = hills.keys().map(|at| at.form).collect();
    assert_eq!(forms, [FineForm::Finished].into());
    let asked: Vec<Vec<bool>> = hills.into_values().collect();
    assert_eq!(
        asked,
        vec![vec![false, true]; 9],
        "each one is looked for, and then read"
    );
}

/// ★ G-RAWS-LEAVE: THE RAW TILES THAT THE ADVANCE NEEDS NO MORE LEAVE THE STORE OVER SOME TICKS. Ninety-six of them wait to
/// go, and three of them stand. No tick looks for more than sixty-four; and once the disk has said which ones stand, those
/// three are gone.
///
/// **Example.** The home planet's computer starts with the whole advance done: twenty-six thousand tiles, each with nine
/// raw ones. To look for all of them at once would hold up everybody on the planet.
///
/// PREDICTED: PASSES; and FAILS where one tick looks for all of them.
#[test]
fn g_raws_leave_the_store_over_some_ticks() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    let stand = [
        base(Face::PosX, 1, 1),
        base(Face::PosZ, 3, 0),
        base(Face::NegZ, 2, 2),
    ];
    for key in stand {
        rig.give(&rig.place_of(FineForm::Raw, key), &raw_record(5));
    }
    let mut rig = rig.starts_again(&world);
    rig.plays_the_disk();
    let raws = world.base_tiles().into_iter();
    let raws: BTreeSet<LKey> = raws.map(|tile| (FineLevel::L1, tile)).collect();
    assert_eq!(raws.len(), 96);
    rig.work.lock().raws_go = raws;
    let ticks = rig.disk_run(&mut Ship::default());
    let looks: Vec<usize> = ticks.iter().map(|[_, _, idle]| idle.len()).collect();
    assert_eq!(looks[..4], [64, 0, 32, 0], "[G-RAWS-LEAVE] {looks:?}");
    assert!(rig.work.lock().raws_go.is_empty());
    assert_eq!(rig.records(), BTreeSet::new(), "[G-RAWS-LEAVE] what stands");
}

/// ★ G-ASKED 6 (F8-17a, rule (u); an independent reader ran it on the text before: the views' ground stopped): A QUEUE LONGER THAN THE SHELF'S MEMORY COMES TO ITS
/// END. The views ask in one tick about seventy thousand tiles of the 128 m level, of which the store has nothing, and the disk answers two thousand
/// questions a tick. Each tile is known after thirty-six ticks, and the disk was asked once about each.
///
/// **Example.** Three hundred players log in over the home planet right behind its computer's start, on a disk that is no fast one. Each of them waits for
/// the disk, some seconds longer than one player alone, and then has their ground.
///
/// PREDICTED before its run: PASSES. Where a tile's two records are two questions, and the memory starts over when it is full, no more than some thousands are
/// ever known.
#[test]
fn g_asked_a_queue_longer_than_the_shelfs_memory_comes_to_its_end() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    rig.plays_the_disk();
    let edge = 110_u32;
    let faces = (0..6_u8).flat_map(|face| (0..edge * edge).map(move |n| (face, n)));
    let tiles = faces.map(|(face, n)| (LEVEL_L1, face, n % edge, n / edge));
    let tiles: Vec<RecordName> = tiles.take(70_000).map(|t| (t, Kind::Ground)).collect();
    assert!(tiles.len() > KNOWN_KEPT);
    assert!(tiles.iter().all(|tile| rig.asks(*tile).is_none()));
    let (mut known, mut looks) = (0, 0);
    let ticks = (1..100).find(|_| {
        let (disk, store) = (rig.disk.as_mut(), rig.store.as_ref());
        let (disk, store) = (disk.expect("a disk"), store.expect("a store"));
        looks += disk.reads(store, 2_000);
        (0..disk.read.len()).for_each(|_| disk.tells(0));
        let news = rig.tick_on(&Asked::default());
        assert!(news.iter().all(|(_, fact)| *fact == Stored::NOTHING));
        known += news.len();
        known == tiles.len()
    });
    assert_eq!((ticks, looks), (Some(35), tiles.len()), "[G-ASKED 6]");
}

/// ★ G-ASKED 7 (F8-17a, rule (u)): ONE QUESTION GIVES A TILE'S TWO RECORDS, AND BOTH ARE USED IN ONE TICK. A tile stands as its far copies alone. A view looks for
/// it: one question goes, and in the tick in which its answer comes the view knows the copies. While the question is on its way the copies are written, or
/// taken back, or do not read: then what the answer says of them is old, and what the shelf did counts.
///
/// PREDICTED before its run: PASSES; and FAILS where the answer about the copies counts whatever happened to them.
#[test]
fn g_asked_one_question_gives_a_tiles_two_records() {
    let at = |n: u32| some_place(FineForm::Finished, n);
    let record = raw_record(1);
    let far = [0, 1, 3].map(|n| (far_of(&at(n)), record.clone()));
    let mut s = Shelved::holding(&far);
    s.begins();
    let both = |s: &mut Shelved, n: u32| {
        let (store, how) = (Some(&s.store as &dyn Store), How::VIEW.or_far(true));
        let whole = s.shelf.look(store, &at(n), how);
        assert_ne!(whole, Said::Here(false), "the tile itself stands nowhere");
        match whole {
            Said::Gone => s.shelf.look(store, &far_of(&at(n)), how),
            other => other,
        }
    };
    for n in 0..5 {
        assert_eq!(both(&mut s, n), Said::Asked);
    }
    assert_eq!(s.reads(), 5, "one question a tile");
    s.take_back(&far_of(&at(1)));
    s.put(&far_of(&at(2)), &record);
    s.shelf.spoil(&far_of(&at(3)), "it does not decode");
    s.ends();
    (0..5).for_each(|_| s.tells(0));
    let news: BTreeSet<FineAt> = s.begins().into_iter().collect();
    assert_eq!(news, (0..5).map(at).collect(), "each one is news");
    let stands = [0, 1, 2, 3, 4].map(|n| both(&mut s, n) == Said::Here(false));
    assert_eq!(stands, [true, false, true, false, false], "[G-ASKED 7]");
    assert_eq!(s.reads(), 0, "nothing more is asked");
}

/// ★ G-RING (F8-17a, rule (u)): WHAT WAS READ FOR SOMEBODY STAYS UNTIL THEY TAKE IT. The records that count as read have a bound. Past it the ones go first that
/// somebody took, however lately. One that nobody took goes only where all of them wait, and the shelf counts it.
///
/// PREDICTED before its run: PASSES; and FAILS where the oldest one goes first.
#[test]
fn g_ring_what_was_read_for_somebody_stays_until_they_take_it() {
    let tiles = [0, 1, 2].map(|n| some_place(FineForm::Raw, n));
    let mut s = Shelved::holding(&tiles.map(|at| (at, raw_record(3))));
    let near = |s: &Shelved| tiles.map(|at| s.shelf.is_warm(&at));
    s.begins();
    s.reads_a_large_one(&tiles[0]);
    s.reads_a_large_one(&tiles[1]);
    assert!(matches!(s.whole(&tiles[1]), Said::Here(_)));
    s.reads_a_large_one(&tiles[2]);
    let after = (near(&s), s.shelf.untaken());
    assert_eq!(
        after,
        ([true, false, true], 0),
        "[G-RING] the taken one goes"
    );
    s.reads_a_large_one(&tiles[1]);
    let after = (near(&s), s.shelf.untaken());
    assert_eq!(after, ([false, true, true], 1), "[G-RING] all of them wait");
}

/// ★ G-RING 2 (rule (u); written when a control stayed green): ONLY A RECORD THAT STANDS COUNTS AS READ LATELY. The disk read three. One is written anew, one is taken
/// back and one does not decode. None of the three counts any more: the disk reads the new one before it goes out, and what is gone takes no room from the others.
///
/// PREDICTED before its run: PASSES. FAILS where a record counts on though another one took its place.
#[test]
fn g_ring_only_a_record_that_stands_counts_as_read_lately() {
    let tiles = [0, 1, 2].map(|n| some_place(FineForm::Raw, n));
    let mut s = Shelved::holding(&tiles.map(|at| (at, raw_record(3))));
    let near = |s: &Shelved| tiles.map(|at| s.shelf.is_warm(&at));
    s.begins();
    assert_eq!(tiles.map(|at| s.whole(&at)), [const { Said::Asked }; 3]);
    s.answers();
    assert_eq!((near(&s), s.shelf.warm_lines()), ([true; 3], (3, 3)));
    s.put(&tiles[0], &raw_record(4));
    s.take_back(&tiles[1]);
    s.shelf.spoil(&tiles[2], "it does not decode");
    s.ends();
    s.begins();
    assert_eq!((near(&s), s.shelf.warm_lines()), ([false; 3], (0, 0)));
    assert_eq!(s.whole(&tiles[0]), Said::Asked, "[G-RING 2]");
}

/// ★ G-ROOM-AHEAD: WHAT MAY BE ASKED FOR AHEAD STAYS UNTIL IT IS TAKEN (F8-17a, rule (v); written behind an outside reader's change that no gate saw). Forty large records are asked for one after the other, always while less waits
/// than the shelf says, and they are taken in the same order. The disk reads each of them once, and none goes that nobody took.
///
/// PREDICTED before its run: PASSES. FAILS where the shelf says more than it holds: then the first one is gone when its turn comes.
#[test]
fn g_room_ahead_what_may_be_asked_for_stays_until_it_is_taken() {
    let tiles: Vec<FineAt> = (0..40).map(|n| some_place(FineForm::Raw, n)).collect();
    let records: Vec<_> = tiles.iter().map(|at| (*at, raw_record(3))).collect();
    let mut s = Shelved::holding(&records);
    s.begins();
    let mut waits: std::collections::VecDeque<FineAt> = Default::default();
    for at in &tiles {
        while waits.len() * LARGE_ONE >= s.shelf.room_ahead() {
            let first = waits.pop_front().expect("one waits");
            assert!(
                matches!(s.whole(&first), Said::Here(_)),
                "[G-ROOM-AHEAD] {first:?}"
            );
        }
        s.reads_a_large_one(at);
        waits.push_back(*at);
    }
    assert_eq!(s.shelf.untaken(), 0, "[G-ROOM-AHEAD]");
}

/// ★ G-MEMORY-BOUND (class 4's bound on each kept set): the shelf remembers some tens of thousands of records. Past that
/// the older half of them goes, and what is asked for again costs the disk one look. And the records that count as read are a
/// quarter of the engine's pages: past that the oldest one is read again before it goes out.
///
/// ★ AND EACH RECORD THAT COUNTS AS READ HAS ONE LINE IN THEIR ORDER, however many were read and taken before it (ADDED behind an outside reader's point: each record left a line for good, 2 000 of them a second
/// where a hundred pilots fly).
///
/// PREDICTED: PASSES; and FAILS where nothing leaves. (★ RESTATED with rule (u): the whole memory went at once.) The part about the lines: RED on the text before.
#[test]
fn g_memory_bound_what_the_shelf_remembers_has_a_bound() {
    let mut s = Shelved::new(true);
    let at = |n: usize| some_place(FineForm::Finished, n as u32);
    for n in 0..KNOWN_KEPT {
        assert_eq!(s.look(&at(n)), Said::Asked);
    }
    assert_eq!(s.answers().len(), KNOWN_KEPT);
    assert_eq!(
        [s.look(&at(0)), s.look(&at(KNOWN_KEPT - 1))],
        [Said::Gone; 2]
    );
    assert_eq!(s.look(&at(KNOWN_KEPT)), Said::Asked);
    s.answers();
    let half = KNOWN_KEPT / 2;
    assert_eq!(
        [0, half - 1, half, KNOWN_KEPT].map(|n| s.look(&at(n))),
        [Said::Asked, Said::Asked, Said::Gone, Said::Gone],
        "the older half goes"
    );

    let tiles = [0, 1, 2].map(|n| some_place(FineForm::Raw, n));
    let mut s = Shelved::holding(&tiles.map(|at| (at, raw_record(3))));
    s.begins();
    let reads = |s: &mut Shelved, n: usize| s.reads_a_large_one(&tiles[n]);
    let near = |s: &Shelved| tiles.map(|at| s.shelf.is_warm(&at));
    reads(&mut s, 0);
    reads(&mut s, 1);
    assert_eq!(near(&s), [true, true, false]);
    reads(&mut s, 2);
    assert_eq!(
        near(&s),
        [false, true, true],
        "the first one read goes first"
    );
    reads(&mut s, 0);
    assert_eq!(near(&s), [true, false, true]);
    // (They are taken and read again, one after the other.)
    for n in 0..60 {
        let at = tiles[n % 3];
        if s.shelf.is_warm(&at) {
            assert!(matches!(s.whole(&at), Said::Here(_)), "{n}");
        } else {
            s.reads_a_large_one(&at);
        }
        let (records, lines) = s.shelf.warm_lines();
        assert_eq!((records, lines), (2, 2), "[G-MEMORY-BOUND] {n}");
    }
}

/// ★ G-NOTHING-COLD: A TICK READS NOTHING THAT THE MACHINE DOES NOT HOLD (rule (b)), but for the list of the far lakes,
/// once at a start. Three lives of a shard over one store: views that read tiles whole, at their copies and with their
/// plants, two bodies that step, tiles under parked children, and the advance over the whole body. The disk answers after
/// a tick, and the workers after some more.
///
/// **Example.** The home planet's computer starts with half of the advance done. Each tick asked the disk for some
/// hundred tiles, and a walker's step came 13 ms late. Now a walker notices nothing.
///
/// PREDICTED: PASSES; and FAILS where a look alone counts as the whole of a record.
#[test]
fn g_nothing_cold_a_tick_reads_what_the_machine_holds() {
    let world = small_world(&[]);
    let mut rig = dry_rig(&world);
    rig.plays_the_disk();
    let list = far_lakes_key(rig.work.inputs[0]);
    let mut reads = 0;
    for life in 0..3 {
        rig.work.advances = true;
        let kept = [fine(Face::NegY, 9, 9), base(Face::NegY, 1, 1)];
        rig.work.bodies().keeps_these(kept.into());
        rig.steps = vec![over(&world, Face::PosX), over(&world, Face::PosZ)];
        let tiles = [fine(Face::PosX, 12, 12 + life), base(Face::PosX, 1, 1)];
        let copies = [0, 1, 2, 3].map(|t| (base(Face::NegX, t, life), 2 + (t as u8 % 2) * 2));
        let mut ship = Ship::whole(&tiles);
        ship.places[0].plants = fine_ones(&tiles);
        ship.places[0].ground.extend(copies);
        let (mut still, mut ticks) = (0, 0);
        while still < 12 {
            let asked = rig.asked_store();
            let news = rig.tick(&mut ship);
            ship.reads_everything(&rig);
            let store = rig.store.as_ref().expect("a store");
            let (cold, drained) = store.cold_reads();
            let expected: &[Vec<u8>] = if ticks == 0 {
                std::slice::from_ref(&list)
            } else {
                &[]
            };
            assert_eq!(
                (&cold[..], drained),
                (expected, false),
                "life {life}, tick {ticks}"
            );
            reads += rig.asked_store() - asked;
            ticks += 1;
            let is_still = news.is_empty() & (rig.disk_answers() == 0) & rig.given.is_empty();
            still = if is_still { still + 1 } else { 0 };
            if ticks % 4 == 0 {
                rig.answer_all();
            }
        }
        let places = ship.places.iter().flat_map(Open::reads);
        for (record, need) in places {
            assert!(
                rig.has(record).finest <= need,
                "life {life}: {record:?} stands"
            );
        }
        assert_eq!(rig.work.lock().ahead_done.len(), world.base_tiles().len());
        rig = rig.starts_again(&world);
        rig.plays_the_disk();
    }
    assert!(reads > 1_000, "the ticks read the store: {reads}");
}

/// A place 700 m over the middle of a face.
fn over(world: &World, face: Face) -> [f64; 3] {
    let dir = vd_seed::bend::cell_centre(face, (131_072, 131_072), 262_144);
    dir.map(|x| x * (world.body.radius_m() + 700.0))
}

/// ★ G-ASKED 8 (F8-17a, rule (v)): WHAT THE MARK AHEAD OF A STAND ASKS FOR IS ONE QUESTION. The mark asks for the whole of a tile, and then it looks whether the tile stands, in the same
/// tick. For a tile of the 128 m level the look needs the far copies too, so the first question looks for them.
///
/// PREDICTED before its run: PASSES; and FAILS where the first question does not look for the far copies (the disk reads the tile, and then looks for it once more).
#[test]
fn g_asked_what_the_mark_ahead_asks_for_is_one_question() {
    let world = small_world(&[]);
    let tiles = [fine(Face::PosX, 12, 12), base(Face::PosX, 1, 1)];
    let rig = starts_cold(&world, &tiles);
    let desk = &rig.disk.as_ref().expect("a played disk").desk;
    for key in tiles {
        assert!(ahead_of(&rig, ground_of(key), (NONE_HELD, 0)).0 > 0);
        assert_eq!(rig.asks(ground_of(key)), None, "nobody knows yet");
        let asked = desk.queued().concat().into_iter();
        let asked: Vec<Question> = asked.filter(|q| q.at.form == FineForm::Finished).collect();
        assert_eq!(asked.len(), 1, "[G-ASKED 8] {key:?}: {asked:?}");
        assert_eq!(
            (asked[0].warms, asked[0].or_far),
            (true, key.0 == FineLevel::L1)
        );
    }
}

/// ★ G-WARM-AHEAD: WHAT WAS ASKED FOR AHEAD GOES OUT AT ONCE, AND IT IS THE SAME (rule (c)). A stand's next records are
/// asked for ahead; the disk answers; and then each one goes out in the tick that opens it, with no question more and
/// nothing read cold, message for message as from a shard whose tick reads the store itself: a 16 m tile whole and in its
/// finer levels alone, a 128 m one whole with its far words, its far copies, the coarser half of them, and a forest. What
/// the realm lacks has no size.
///
/// PREDICTED: PASSES; and FAILS where the far words are not asked for with their tile. (★ With rule (v): a read that finds nothing at hand asks for nothing.)
#[test]
fn g_warm_ahead_what_was_asked_for_goes_out_at_once() {
    let world = small_world(&[]);
    let (key, near, copies) = (
        fine(Face::PosX, 12, 12),
        base(Face::PosX, 1, 1),
        base(Face::PosY, 2, 1),
    );
    let lacks = fine(Face::NegZ, 3, 3);
    let mut rig = dry_rig(&world);
    let mut ship = Ship::whole(&[key, near]);
    ship.places[0].plants = vec![key];
    rig.run(&mut ship);
    // (One tile stands as its far copies alone, as the advance leaves it.)
    let content = rig.truth().finished(copies).expect("no lake");
    rig.give(&rig.place_of(FineForm::Far, copies), &far_record(content));
    rig.give(
        &rig.place_of(FineForm::FarWords, copies),
        &words_record(content),
    );
    let plain = rig.starts_again(&world);
    let shown = &plain.store.as_ref().expect("a store").shown;
    let cases = [
        (ground_of(key), (NONE_HELD, 0), 1),
        (ground_of(key), (2, 0), 1),
        (ground_of(near), (NONE_HELD, 0), 2),
        // (What the disk says of the far copies is news, and the news looks for the whole tile too.)
        (ground_of(near), (NONE_HELD, 2), 4),
        (ground_of(copies), (NONE_HELD, 2), 3),
        (ground_of(copies), (NONE_HELD, 4), 3),
        (plants_of(key), (NONE_HELD, 0), 1),
        (ground_of(lacks), (NONE_HELD, 0), 1),
    ];
    for (record, (held, to), questions) in cases {
        let store = LateStore {
            shown: shown.clone(),
            ..LateStore::default()
        };
        let mut rig = Rig::new(&world, &plain.laws, 4, Some(store));
        rig.plays_the_disk();
        let mut ship = Ship::default();
        rig.tick(&mut ship);
        rig.store.as_ref().expect("a store").cold_reads();
        let ahead = |rig: &Rig| ahead_of(rig, record, (held, to)).0;
        // (A read takes what is at hand: it asks for nothing.)
        let ground = rig.store.as_ref().map(|store| store as &dyn Store);
        let read = rig.work.read(ground, record, held, to);
        assert!(matches!(read, Opened::NotYet), "{record:?}");
        assert_eq!(rig.disk_answers(), 0, "{record:?}: a read asks for nothing");
        // (Where the copies are asked for and lack, the whole tile is asked for after them.)
        let mut asked = 0;
        loop {
            assert!(
                (ahead(&rig) > 0) | (record == ground_of(lacks)),
                "{record:?} has a size"
            );
            let now = rig.disk_answers();
            rig.tick(&mut ship);
            asked += now;
            if now == 0 {
                break;
            }
        }
        assert_eq!(asked, questions, "{record:?} {held} {to}");
        let got = rig.read(record, held, to);
        assert_eq!(rig.disk_answers(), 0, "{record:?}: nothing more is asked");
        let (cold, _) = rig.store.as_ref().expect("a store").cold_reads();
        assert_eq!(
            cold,
            Vec::<Vec<u8>>::new(),
            "{record:?}: nothing is read cold"
        );
        assert_eq!(got, plain.read(record, held, to), "{record:?} {held} {to}");
        assert_eq!(got.is_some(), record != ground_of(lacks), "{record:?}");
        assert_eq!(
            ahead(&rig) > 0,
            record != ground_of(lacks),
            "{record:?} has a size"
        );
    }
}

/// These levels of a record are asked for ahead: about how many bytes go, and how many are read for them.
fn ahead_of(rig: &Rig, record: RecordName, (held, to): (u8, u8)) -> (usize, usize) {
    let store = rig.store.as_ref().map(|store| store as &dyn Store);
    rig.work.ahead(store, record, held, to)
}

/// ★ G-WARM-AHEAD 2: WHAT IS READ AHEAD COUNTS FOR WHAT GOES, AND FOR WHAT IS READ. A tile that goes whole goes with nearly
/// all that is read for it. From its third level on, which has a sixteenth of the points, it goes with a sixteenth. Its far
/// copies begin at that level: all of them go with nearly all that is read, and from their own third level on with a
/// sixteenth. And a record that nobody read yet counts for as much as the last one of its kind had.
///
/// **Example.** A pilot flies over the plain. The next ring takes the coarse levels of forty tiles: 0.7 MB go, and 14 MB
/// are read. The stand has them read as soon as the ones that go whole; and all the stands of the planet together have no
/// more read than the ticks can take.
///
/// PREDICTED: PASSES; and FAILS where a coarse level counts for the whole tile, where the far copies count from the whole
/// tile's first level on, and where a size is only guessed.
#[test]
fn g_warm_ahead_what_goes_and_what_is_read_count_apart() {
    let world = small_world(&[]);
    let whole = base(Face::PosX, 1, 1);
    let [copies, more] = [1, 2].map(|tx| base(Face::PosY, tx, 1));
    let mut rig = dry_rig(&world);
    rig.run(&mut Ship::whole(&[whole]));
    for key in [copies, more] {
        let content = rig.truth().finished(copies).expect("no lake");
        rig.give(&rig.place_of(FineForm::Far, key), &far_record(content));
        rig.give(
            &rig.place_of(FineForm::FarWords, key),
            &words_record(content),
        );
    }
    let mut rig = rig.starts_again(&world);
    rig.plays_the_disk();
    for _ in 0..6 {
        for (key, to) in [(whole, 0), (whole, 2), (copies, 2)] {
            ahead_of(&rig, ground_of(key), (NONE_HELD, to));
        }
        rig.tick(&mut Ship::default());
        rig.disk_answers();
    }
    let share = |key: LKey, levels: (u8, u8)| {
        let (goes, reads) = ahead_of(&rig, ground_of(key), levels);
        assert!(reads > 1_000, "{key:?}: {reads}");
        (goes as f64 / reads as f64, reads)
    };
    // (A tile has six levels, and its far copies are the last four of them.)
    let points = |finer: i32, all: i32| 0.25_f64.powi(finer) - 0.25_f64.powi(all);
    for (key, levels, expected) in [
        (whole, (NONE_HELD, 0), points(0, 6)),
        (whole, (NONE_HELD, 2), points(2, 6)),
        (whole, (1, 0), points(0, 1)),
        (copies, (NONE_HELD, 2), points(0, 4)),
        (copies, (NONE_HELD, 4), points(2, 4)),
    ] {
        let (share, _) = share(key, levels);
        let is_so = (share / expected - 1.0).abs() < 0.01;
        assert!(
            is_so,
            "[G-WARM-AHEAD] {key:?} {levels:?}: {share} of {expected}"
        );
    }
    let [read, not_read] = [copies, more].map(|key| share(key, (NONE_HELD, 2)).1);
    assert_eq!(read, not_read, "[G-WARM-AHEAD] a size is learned");
    assert_eq!(
        rig.disk_answers(),
        2,
        "this one's copies and its words are asked for"
    );
}

/// ★ G-PILOT-FIRST 1: WHAT GOES OUT NEXT IS READ FIRST, AND NOBODY WAITS FOR EVER. Two thousand questions of the views and
/// two thousand of the idle work wait when a pilot asks for ten tiles: they are read within the next dozen. And while the
/// pilots ask without an end, of each sixty-four questions seven are the views' and one is the idle work's.
///
/// **Example.** A hundred players log in at a new landing field while a pilot at 1 km/s comes over cold ground: the pilot
/// waits one tick for the first tile, as on an empty planet.
///
/// PREDICTED: PASSES; and FAILS where the questions are read in the order in which they were asked, and where the first
/// turn is always taken first.
#[test]
fn g_pilot_first_what_goes_out_next_is_read_first_and_nobody_waits_for_ever() {
    let question = |n: u32, turn: Turn| Question {
        at: some_place(FineForm::Finished, n),
        ticket: turn as u64,
        warms: false,
        or_far: false,
    };
    let (reader, desk) = Reader::sides();
    for turn in [Turn::Idle, Turn::Views] {
        for n in 0..2_000 {
            reader.ask(turn, question(n, turn));
        }
    }
    for n in 0..10 {
        reader.ask(Turn::Next, question(n, Turn::Next));
    }
    let first: Vec<Question> = std::iter::from_fn(|| desk.take()).take(12).collect();
    let pilots = first.iter().filter(|q| q.ticket == Turn::Next as u64);
    assert_eq!(pilots.count(), 10, "{first:?}");
    // From now on a pilot's question waits at each moment.
    for stretch in 0..100 {
        let mut taken = [0; 3];
        for n in 0..64 {
            reader.ask(Turn::Next, question(n, Turn::Next));
            let question = desk.take().expect("one waits");
            taken[question.ticket as usize] += 1;
        }
        assert_eq!(taken, [56, 7, 1], "stretch {stretch}");
    }
}

/// ★ G-PILOT-FIRST 2: EACH ONE WHO ASKS HAS ITS TURN. In one tick the ground under a body that steps, the tiles of a new
/// place, and the tiles of the advance are asked for; and a pilot's next tile goes out. What lies under the body and what
/// goes out next has the first turn, what the views ask about the second one, and the idle work the last.
///
/// PREDICTED: PASSES; and FAILS where the ground under a body waits with the views. (★ RESTATED with rule (u): the advance asks for a tile and its far copies in one
/// question, so its questions are named and not counted.)
#[test]
fn g_pilot_first_each_one_who_asks_has_its_turn() {
    let of = |questions: &[Question]| {
        let tiles = questions.iter().map(|question| {
            let at = question.at;
            key_of((at.level, at.face, at.tx, at.ty)).expect("a tile")
        });
        tiles.collect::<BTreeSet<LKey>>()
    };
    let world = small_world(&[]);
    let anchor = fine(Face::PosX, 12, 12);
    let mut rig = starts_cold(&world, &[anchor]);
    rig.work.advances = true;
    // (The advance begins once a view names a tile, and a worker lists its tiles.)
    let mut ship = Ship::whole(&[anchor]);
    while rig.work.lock().ahead_all.is_empty() {
        rig.disk_answers();
        rig.answer_all();
        rig.tick(&mut ship);
    }
    let (at, pilots) = (over(&world, Face::PosZ), fine(Face::NegX, 20, 20));
    rig.steps = vec![at];
    let seen: Vec<LKey> = (0..20).map(|t| fine(Face::NegY, t, 7)).collect();
    ship.places.push(Open {
        ground: seen.iter().map(|key| (*key, 0)).collect(),
        plants: Vec::new(),
    });
    // (In the tick of its list the advance asks for each tile of it, and for its far copies.)
    let [_, _, idle] = rig.disk_says();
    assert!(idle.iter().all(|question| question.or_far));
    let base = world.tiles(FineLevel::L1).into_iter();
    let base: BTreeSet<LKey> = base.map(|tile| (FineLevel::L1, tile)).collect();
    assert_eq!((of(&idle), idle.len()), (base.clone(), base.len()));
    rig.tick(&mut ship);
    assert!(ahead_of(&rig, ground_of(pilots), (NONE_HELD, 0)).0 > 0);
    // (Whether the 128 m tiles under the body stand the advance asked before.)
    let under = fine_ones(&super::bodies::trodden(&rig, DVec3::from(at)));
    let queued = rig.disk.as_ref().expect("a played disk").desk.queued();
    let [next, views, idle] = queued.each_ref().map(|questions| of(questions));
    assert_eq!(next, under.into_iter().chain([pilots]).collect());
    assert_eq!(views, seen.into_iter().collect());
    // (What the making of the advance's first tiles reads.)
    let raws = queued[2].iter().map(|question| question.at.form);
    assert_eq!(raws.collect::<BTreeSet<_>>(), [FineForm::Raw].into());
    assert!(idle.is_subset(&base), "the advance asks: {idle:?}");
}

/// ★ G-PILOT-FIRST 3: THE GROUND UNDER A PARKED CHILD IS MADE BEFORE WHAT THE VIEWS SEE FROM AFAR, so what its making reads
/// has the first turn too. A hull is parked over a 16 m tile that lacks; six of its nine raw tiles stand, and so do the
/// 128 m tiles under it. Nobody looks at the planet.
///
/// PREDICTED: PASSES; and FAILS where the parked children's ground has the views' turn.
#[test]
fn g_pilot_first_the_making_of_a_parked_childs_ground_has_the_first_turn() {
    let world = small_world(&[]);
    let mut rig = starts_cold(&world, &[fine(Face::PosX, 12, 12)]);
    let berth = fine(Face::PosX, 12, 9);
    rig.work.bodies().keeps_these([berth].into());
    let ticks = rig.disk_run(&mut Ship::default());
    assert_eq!(rig.has(ground_of(berth)), HERE_WHOLE);
    let [next, views, idle] = [0, 1, 2].map(|turn| {
        let questions = ticks.iter().flat_map(|asked| &asked[turn]);
        let forms = questions.map(|question| (question.at.form, question.at.level));
        forms.collect::<Vec<_>>()
    });
    let raw = rig.place_of(FineForm::Raw, berth);
    let raws = next.iter().filter(|of| **of == (raw.form, raw.level));
    assert_eq!(raws.count(), 9, "[G-PILOT-FIRST] {next:?}");
    assert_eq!((views, idle), (Vec::new(), Vec::new()), "[G-PILOT-FIRST]");
}

/// ★ G-READER-THREADS: THE GAME'S OWN THREADS ANSWER EVERY QUESTION, over a real store: a look and a warming of records of
/// one to three rows, of one that is not there and of one whose first row does not read, and of far copies beside some of them; each answer is the one that the
/// played disk gives over the same rows. The store closes while the threads wait, a question after that has no answer, and
/// the store opens again with no repair. And where the shelf goes, the threads end.
///
/// PREDICTED: PASSES.
#[test]
fn g_reader_threads_the_games_threads_answer_every_question() {
    use vd_core::store_stamp::{StoreRole, StoreStamp};
    use vd_io_prod::store::{RedbStore, StoreTuning};
    let folder = std::env::temp_dir().join(format!("vd-ground-reads-{}", std::process::id()));
    std::fs::create_dir_all(&folder).expect("a folder of its own");
    let path = folder.join("ground.redb");
    let open = || {
        let stamp = StoreStamp::new(StoreRole::RealmStore, 1, vd_core::EpochId(0), &[1.0]);
        let opened = RedbStore::open(&path, StoreTuning::default(), stamp);
        opened.expect("a store").0
    };
    let (mut store, mut played) = (open(), LateStore::default());
    let at = |n: u32| some_place(FineForm::Finished, n);
    for n in 0..40 {
        for store in [&mut store as &mut dyn Store, &mut played] {
            write_fine_record(store, &at(n), &raw_record(n as i32 + 1));
            if n == 7 {
                store.put(&fine_key(&at(n)), &b"no row".to_vec().into());
            }
        }
    }
    for n in [5, 7, 41, 42] {
        for store in [&mut store as &mut dyn Store, &mut played] {
            write_fine_record(store, &far_of(&at(n)), &raw_record(n as i32 + 1));
        }
    }
    store.commit();
    store.flush();
    played.commit();
    played.flush();
    let reader = Reader::of(&store.reader());
    let turns = [Turn::Next, Turn::Views, Turn::Idle];
    let questions: Vec<Question> = (0..240)
        .map(|n| Question {
            at: at(n % 48),
            ticket: u64::from(n),
            warms: n % 2 == 0,
            or_far: n % 5 != 0,
        })
        .collect();
    for (question, turn) in questions.iter().zip(turns.iter().cycle()) {
        reader.ask(*turn, *question);
    }
    let answers = |reader: &Reader, count: usize| {
        let mut all = BTreeMap::new();
        for _ in 0..10_000 {
            for answer in reader.answers() {
                all.insert(
                    answer.question.ticket,
                    answer.found.expect("the disk reads"),
                );
            }
            if all.len() >= count {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        all
    };
    let found = answers(&reader, questions.len());
    let expected = questions.iter().map(|question| {
        let found = reader::found_in(&played as &dyn Moment, question);
        (question.ticket, found.expect("a played disk reads"))
    });
    assert_eq!(found, expected.collect());
    let far = found.values().filter_map(|(_, far)| far.as_ref());
    let far = far.filter(|far| matches!(far, Found::Stands { .. }));
    assert_eq!(
        far.count(),
        12,
        "the copies of 7, 41 and 42, four times each"
    );
    let found: Vec<&Found> = found.values().map(|(found, _)| found).collect();
    let kinds = [
        found
            .iter()
            .filter(|f| matches!(f, Found::Stands { .. }))
            .count(),
        found.iter().filter(|f| ***f == Found::Gone).count(),
        found.iter().filter(|f| matches!(f, Found::Torn(_))).count(),
    ];
    assert_eq!(kinds, [195, 40, 5]);
    // The store closes while the threads wait for a question.
    drop(store);
    reader.ask(Turn::Next, questions[0]);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(reader.answers().is_empty(), "the store is closed");
    let store = open();
    let desk = {
        let (reader, desk) = Reader::sides();
        reader.ask(Turn::Idle, questions[0]);
        assert_eq!(desk.waits(), Some(questions[0]));
        desk
    };
    assert_eq!(desk.waits(), None, "the shelf is gone");
    drop(store);
    std::fs::remove_dir_all(&folder).expect("its own folder goes");
}
