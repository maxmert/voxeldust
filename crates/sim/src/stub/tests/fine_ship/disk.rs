//! ★ A DISK THAT ANSWERS LATE (F8-17a, ruling PH83; the step 1 plan's §3.127, rules (b) and (c); written before their
//! run): another one than the tick reads the realm's store, so the ship hears what stands there, and gets a record to
//! send, some ticks after it asked.

use super::*;

/// What the disk reads at one time: all of a record, or (`true`) a tile's coarse copies alone ([`World::copies`]).
pub(super) type Copy = (RecordName, bool);

/// The disk of the stated world.
#[derive(Debug, Default)]
pub(super) struct Disk {
    /// After how many ticks an answer comes, for one question after the other; and how many were asked.
    late: Vec<u64>,
    asked: usize,
    now: u64,
    /// The records that the provider knows of; and those that go out without the disk, each until a tick: what was made
    /// for the tick of its making, what was read from then on.
    known: BTreeSet<RecordName>,
    near: BTreeMap<Copy, u64>,
    /// The questions that wait, each with the tick of its answer, and whether all of the copy is read.
    waits: BTreeMap<Copy, (u64, bool)>,
}

impl Disk {
    pub(super) fn answering_after(late: Vec<u64>) -> Disk {
        Disk {
            late,
            ..Disk::default()
        }
    }

    /// From now on an answer comes after so many ticks.
    pub(super) fn answers_after(&mut self, late: Vec<u64>) {
        (self.late, self.asked) = (late, 0);
    }

    /// What was read lately is not at hand any more: others took its place.
    pub(super) fn forgets(&mut self) {
        self.near.clear();
    }

    /// A tick begins: the records whose answers are here.
    pub(super) fn tells(&mut self) -> Vec<RecordName> {
        self.now += 1;
        let now = self.now;
        let due = self.waits.iter().filter(|(_, (at, _))| *at <= now);
        let due: Vec<(Copy, bool)> = due.map(|(copy, (_, warms))| (*copy, *warms)).collect();
        for (copy, warms) in &due {
            self.waits.remove(copy);
            self.known.insert(copy.0);
            if *warms {
                self.near.insert(*copy, u64::MAX);
            }
        }
        due.into_iter().map(|((record, _), _)| record).collect()
    }

    /// The work made a record: the provider has it in its hands in this tick.
    pub(super) fn makes(&mut self, record: RecordName) {
        for is_coarse in [false, true] {
            self.waits.remove(&(record, is_coarse));
            self.near.remove(&(record, is_coarse));
        }
        self.known.insert(record);
        self.near.insert((record, false), self.now);
    }

    pub(super) fn is_known(&self, record: RecordName) -> bool {
        self.known.contains(&record)
    }

    /// Whether the provider knows of a record; else the disk is asked.
    pub(super) fn knows(&mut self, record: RecordName) -> bool {
        self.is_known(record) || self.asks((record, false), false)
    }

    /// Whether a copy goes out without the disk: the coarse one out of the whole record too.
    pub(super) fn is_near(&self, (record, is_coarse): Copy) -> bool {
        let has = |copy: Copy| self.near.get(&copy).is_some_and(|until| *until >= self.now);
        has((record, false)) | (is_coarse & has((record, true)))
    }

    /// The same; and where it does not, all of it is asked for.
    pub(super) fn nears(&mut self, copy: Copy) -> bool {
        self.is_near(copy) || self.asks(copy, true)
    }

    /// How many questions were asked so far.
    fn asked(&self) -> usize {
        self.asked
    }

    /// The records that were read whole since they were made, and the ones that will be.
    pub(super) fn read_whole(&self) -> impl Iterator<Item = &RecordName> {
        let read = self.near.iter().filter(|(_, until)| **until == u64::MAX);
        let waits = self.waits.iter().filter(|(_, (_, warms))| *warms);
        read.map(|((record, _), _)| record)
            .chain(waits.map(|((record, _), _)| record))
    }

    /// A question, once: one that needs all of the copy takes the place of a look. (Never an answer.)
    fn asks(&mut self, copy: Copy, warms: bool) -> bool {
        if self.waits.get(&copy).is_none_or(|(_, all)| warms & !all) {
            let late = self.late[self.asked % self.late.len()];
            self.asked += 1;
            self.waits.insert(copy, (self.now + late, warms));
        }
        false
    }
}

/// The messages that each view gets, its ground and its plants apart: the views stand far apart, each one over a hundred
/// tiles of its own.
fn by_view(sent: &Sent, to: NodeId, all: &mut BTreeMap<(NodeId, u32, u8), Vec<Told>>) {
    for message in told(sent, to) {
        let (mark, x, ..) = message;
        all.entry((to, x / 100, mark)).or_default().push(message);
    }
}

/// ★ G-SHIP-ORDER: A STAND WAITS AT A TILE THAT THE DISK IS ASKED FOR, SO ITS GROUND KEEPS ITS ORDER, on two shard kinds
/// (HR4). Three views at two gateways, over ground of which some tiles lack and some are heavy. Whatever the disk does,
/// each view gets the same messages in the same order as from a shard whose tick reads the store itself.
///
/// **Example.** A walker logs in on the plain, and the first tile of the plain is the one that the disk finds last. The
/// walker gets that tile first all the same: the client builds the near ground first.
///
/// PREDICTED: PASSES; and FAILS where a stand passes over a tile that the disk is asked for.
#[test]
fn g_ship_order_a_stand_waits_for_the_disk_and_its_ground_keeps_its_order() {
    let story = |kind: NodeKind, late: Option<Vec<u64>>| {
        let shared = Shared::holding(0..300);
        {
            let mut world = shared.world();
            world.heavy.extend([20, 121, 219]);
            for x in [19, 24, 120, 126, 222] {
                world.has.remove(&(tile(x), Kind::Ground));
                world.has.remove(&(tile(x + 1), Kind::Plants));
            }
            world.disk = late.map(Disk::answering_after);
        }
        let mut rig = shared.rig(kind);
        let mut all = BTreeMap::new();
        for t in 1..60 {
            rig.set_local_tick(t);
            let words = [
                says(GATEWAY, (t, 1), &[20, 220]),
                says(OTHER_GATEWAY, (t, 1), &[120]),
            ];
            let sent = rig.tick(if t % 5 == 1 {
                words.concat()
            } else {
                Vec::new()
            });
            by_view(&sent, GATEWAY, &mut all);
            by_view(&sent, OTHER_GATEWAY, &mut all);
        }
        let waited = shared.take_log().waited;
        (all, waited)
    };
    let (plain, waited) = story(system_kind(), None);
    assert_eq!((plain.len(), waited), (6, 0));
    for late in [vec![1], vec![2], vec![6, 1, 3], vec![1, 5, 2, 4, 1]] {
        let (all, waited) = story(system_kind(), Some(late.clone()));
        assert_eq!(all, plain, "[G-SHIP-ORDER] {late:?}");
        assert!(waited > 0, "{late:?}: a record waits for the disk");
        assert_eq!(
            story(planet_kind(), Some(late)),
            (all, waited),
            "G-IDENTICAL"
        );
    }
}

/// ★ G-SHIP-AHEAD: THE GROUND IS READ AHEAD, SO A STAND WAITS ONCE AND NOT AT EACH TILE, on two shard kinds. A view stands
/// over three heavy tiles, of two and a half ticks of its pace each, and the disk answers after one tick, or after two.
/// From the first answer on each tick sends the stand's whole pace. And no tick asks ahead for more than two ticks of
/// that pace and one record: what goes out much later is not read yet.
///
/// **Example.** A pilot at 1 km/s comes over cold ground: the first tile of the valley comes one tick later than it would
/// from a warm store, and all the others in their time.
///
/// PREDICTED: PASSES; and FAILS where nothing is asked for ahead (each new tile costs the disk's time once more).
#[test]
fn g_ship_ahead_a_stand_waits_once_for_the_disk() {
    for kind in [system_kind(), planet_kind()] {
        for late in [0, 1, 2] {
            let shared = Shared::holding(0..40);
            {
                let mut world = shared.world();
                world.heavy.extend([4, 5, 6]);
                world.disk = (late > 0).then(|| Disk::answering_after(vec![late]));
            }
            let mut rig = shared.rig(kind);
            let mut sent = Vec::new();
            let realm = BulkAudience::Realm(config().realm);
            let heavy = usize::from(HEAVY_PARTS) * LARGE;
            run(&mut rig, (1, 14), &[5], &mut |t, out| {
                let log = shared.take_log();
                let most = TICKS_AHEAD * FINE_BYTES_PER_TICK + heavy + 100;
                assert!(
                    log.ahead <= most,
                    "[G-SHIP-AHEAD] {late}, {t}: {}",
                    log.ahead
                );
                let ground = bulks_to(&out, GATEWAY, &realm).into_iter();
                let ground = ground.filter(|part| part[0] == 0xF0);
                sent.push(ground.map(|part| part.len()).sum::<usize>());
            });
            let whole = 3 * usize::from(HEAVY_PARTS) * LARGE;
            let ticks = whole.div_ceil(FINE_BYTES_PER_TICK) + late as usize;
            let first = sent
                .iter()
                .position(|bytes| *bytes > 0)
                .expect("some ground");
            assert_eq!(first, late as usize, "[G-SHIP-AHEAD] {late}: {sent:?}");
            for (tick, bytes) in sent[..ticks - 1].iter().enumerate().skip(first) {
                assert!(
                    *bytes >= FINE_BYTES_PER_TICK,
                    "[G-SHIP-AHEAD] {late}, {tick}: {sent:?}"
                );
            }
            assert!(
                sent.iter().sum::<usize>() > whole,
                "all of it comes: {sent:?}"
            );
        }
    }
}

/// `views` views of one gateway, each one over `tiles` tiles of its own of `light` bytes, which another one than the tick reads.
fn cold_ones(views: u32, tiles: u32, light: usize, late: Option<u64>) -> (Shared, Vec<u32>) {
    let shared = Shared::holding(0..views * tiles);
    {
        let mut world = shared.world();
        (world.long, world.light, world.room) = (tiles, light, 128 << 20);
        world.disk = late.map(|late| Disk::answering_after(vec![late]));
    }
    (shared, (0..views).map(|k| LONG_FROM + k * tiles).collect())
}

/// ★ G-LATE-DISK: A DISK THAT IS SOME TICKS LATE COSTS TICKS ONCE, AND NOT THE PACE (written behind two changes of an outside reader that no gate saw). One view, and twelve views of one gateway, each one over sixty tiles of sixty
/// kilobytes of its own, which the disk gives two ticks after it was asked. The last tile comes five ticks later at most than from a shard whose tick reads the store itself: the one view's by its own pace, the twelve ones' by
/// the pace of their gateway's lane.
///
/// **Example.** Twelve pilots of one gateway fly over the home planet's ocean floor while its disk is busy. Their ground comes a quarter of a second later, and then as fast as ever.
///
/// PREDICTED before its run: PASSES. FAILS where a stand asks ahead for what one tick sends (26 ticks for 12), and where a gateway asks ahead for what its lane takes in one tick.
#[test]
fn g_late_disk_a_disk_that_is_late_costs_ticks_once() {
    const TILES: u32 = 60;
    for views in [1, 12] {
        let when = |late: Option<u64>| {
            let (shared, over) = cold_ones(views, TILES, 60_000, late);
            let mut rig = shared.rig(system_kind());
            let (mut got, mut done) = (0, None);
            run(&mut rig, (1, 60), &over, &mut |t, out| {
                got += told(&out, GATEWAY).len();
                let is_all = got == (6 * views * TILES) as usize;
                done = done.or_else(|| is_all.then_some(t));
            });
            done.expect("all of it comes")
        };
        let (plain, late) = (when(None), when(Some(2)));
        println!("{views} views: {plain} ticks, and {late} where the disk is two ticks late");
        assert!(
            late <= plain + 5,
            "[G-LATE-DISK] {views}: {plain} and {late} ticks"
        );
    }
}

/// ★ G-MARK-ASKS: A QUESTION OF A MARK COUNTS AS A LOOK INTO THE STORE (written behind an outside reader's change that no gate saw). Forty views come at one moment, each one over two hundred small tiles of its own that no disk
/// read yet. In no tick the marks ask for more of them than their steps allow, where each new one counts for seventeen: some nineteen hundred. All eight thousand come.
///
/// PREDICTED before its run: PASSES. FAILS where a question counts as a name alone: all of them are asked for in the first tick. (★ IT FAILED, by its own bound: 2 398 questions, of which the census asked 227 and the marks
/// as many as their steps allow. CORRECTED: the census has its part in the bound.)
#[test]
fn g_mark_asks_a_question_counts_as_a_look() {
    const VIEWS: u32 = 40;
    const TILES: u32 = 200;
    let (shared, over) = cold_ones(VIEWS, TILES, 0, Some(1));
    let mut rig = shared.rig(system_kind());
    let asked = || shared.world().disk.as_ref().map_or(0, Disk::asked);
    let (mut before, mut most, mut got) = (0, 0, 0);
    run(&mut rig, (1, 30), &over, &mut |_, out| {
        most = most.max(asked() - before);
        before = asked();
        got += told(&out, GATEWAY).len();
    });
    // (The readers ask for the tile at which each of them stops, too, and the census for some more. A question that such a look began is asked once more for the whole tile.)
    let looks = CENSUS_STEPS_PER_TICK / 17 + 1 + VIEWS as usize;
    let bound = STEPS_PER_TICK / 17 + 1 + 2 * looks;
    assert!(most <= bound, "[G-MARK-ASKS] {most} questions in a tick");
    assert!(most > 1_000, "the marks ask: {most}");
    assert_eq!(got, (6 * VIEWS * TILES) as usize, "all of them come");
}

/// ★ G-SHIP-AHEAD-BOUND: A CROWD OVER COLD GROUND ASKS THE DISK FOR WHAT GOES OUT NEXT, AND NOT FOR ALL. Three hundred
/// players land in one tick, each over a heavy tile of its own; or each in sight of six heavy tiles, whose coarse levels
/// alone go, some bytes of each. No tick asks ahead for more than two ticks read and one record; the bounds of the tick
/// hold (G-SHIP-BOUND); and everything arrives.
///
/// PREDICTED: PASSES; and FAILS where the mark ahead knows no bound of the realm, and where it counts there what goes and
/// not what is read (the second crowd asks for a gigabyte in some ticks). (★ RESTATED with rule (v): each gateway's lane has its own part of what is read ahead, twice what it takes in
/// a tick here. So the first crowd asks for more than the realm sends in a tick, and no more for more than it reads.)
#[test]
fn g_ship_ahead_bound_a_crowd_asks_for_what_goes_out_next() {
    // Each player: ten heavy parts, five coarse ones, two more tiles whole, nine far ones, three plants records; or
    // three tiles whole, nine far ones, three plants records.
    crowd_ahead(&[8], 10 + 5 + 2 * 6 + 9 * 4 + 3 * 2);
    crowd_ahead(&[10, 11, 12, 13, 14, 15], 3 * 6 + 9 * 4 + 3 * 2);
}

/// The crowd, with the heavy tiles of each player's own forty; each player gets so many parts.
fn crowd_ahead(heavy_ones: &[u32], parts: usize) {
    const PLAYERS: u32 = 300;
    let (shared, over) = a_crowd(PLAYERS);
    {
        let mut world = shared.world();
        let every = (0..PLAYERS).flat_map(|k| heavy_ones.iter().map(move |x| 40 * k + x));
        world.heavy = every.collect();
        world.disk = Some(Disk::answering_after(vec![1, 2, 1]));
    }
    let mut rig = shared.rig(system_kind());
    let heavy = usize::from(HEAVY_PARTS) * LARGE + 100;
    let (mut got, mut most) = (BTreeSet::new(), 0);
    run_by(&mut rig, (1, 90), &over, &mut |t, out| {
        let log = shared.take_log();
        let read: usize = log.reads.iter().map(|(.., bytes)| *bytes).sum();
        assert!(read <= GROUND_READ_PER_TICK + heavy, "tick {t}: {read}");
        // (The realm's bound ends the marks ahead; the one that crosses it asked for one record more.)
        assert!(
            log.ahead <= TICKS_AHEAD * GROUND_READ_PER_TICK + heavy,
            "tick {t}: {}",
            log.ahead
        );
        most = log.ahead.max(most);
        got.extend(told_to_each(&out));
    });
    assert_eq!(
        got.len(),
        PLAYERS as usize * parts,
        "[G-SHIP-AHEAD-BOUND] everything arrives"
    );
    assert!(
        most > GROUND_BYTES_PER_TICK,
        "the ground is asked for ahead: {most}"
    );
}

/// ★ G-SHIP-AHEAD-NAMES: THE MARK AHEAD LOOKS AT SOME NAMES A TICK, HOWEVER LONG THE LIST BEHIND IT IS. One view reads two
/// thousand small tiles that no disk read yet, so its pace never ends the mark. Each tick names 256 of them, the next one
/// the next 256, and so all of them come, some 256 a tick.
///
/// **Example.** Eighty pilots fly over the home planet. Behind the stop of each one its view names two thousand tiles that
/// the gateway holds long since, and a look at all of them would take a fifth of each tick.
///
/// PREDICTED: PASSES; and FAILS where the mark looks at every name (some 1 900 of them in the first tick, where the marks'
/// own steps end it).
#[test]
fn g_ship_ahead_names_a_long_list_is_looked_at_over_some_ticks() {
    const TILES: u32 = 2_000;
    let shared = Shared::holding(0..TILES);
    {
        let mut world = shared.world();
        world.long = TILES;
        world.disk = Some(Disk::answering_after(vec![1]));
    }
    let mut rig = shared.rig(system_kind());
    let (mut got, mut named) = (BTreeSet::new(), Vec::new());
    run(&mut rig, (1, 12), &[LONG_FROM], &mut |_, out| {
        named.push(shared.take_log().named_ahead);
        got.extend(told(&out, GATEWAY));
    });
    assert_eq!(
        named[..7],
        [NAMES_AHEAD; 7],
        "[G-SHIP-AHEAD-NAMES] {named:?}"
    );
    assert!(
        named.iter().all(|named| *named <= NAMES_AHEAD),
        "[G-SHIP-AHEAD-NAMES] {named:?}"
    );
    assert_eq!(got.len(), 6 * TILES as usize, "all of them come");
}
