//! ★ G-FINE-STORY: the provider's random story against an oracle ([`super::Truth`]).
//!
//! A small world with up to six lakes; two to seven played workers, each as slow as the dice say; places that open and
//! close at every level, plants among them; bodies that move and bodies that are parked; a store that shows a batch
//! late, or no store; a shard that dies and starts again; records that the disk loses. ★ In half of the stories the
//! body's climate too: a life of the shard finds it in its store, or computes it again, and then it comes late or
//! never. ★ And in half of them another one than the tick reads the disk (F8-17a): each answer comes up to five ticks
//! later, and in no order.
//!
//! WHAT MUST HOLD after each tick:
//! - every record that stands is the one that the world's laws give under the lakes' levels as they stand now, and none
//!   stands that an open lake reaches;
//! - what the ship knows of a record, by its first question and the news alone, is so;
//! - a lake's level stands in the store exactly while the lake is settled;
//! - no job runs twice, and never more jobs than threads;
//! - a record on its way to a gateway goes there as it was when it was opened;
//! - ★ a tile that a body needs and that the realm has whole is in the bodies' book or on its way there (rule W), so a
//!   body that waits for nothing stands on the finest ground that the realm has;
//! - ★ before the climate is known nothing is made that reads it; and where it never comes nobody waits at the end;
//! - ★ no tile is solved that the store has, however late the disk says so; and a tick reads nothing that the store's
//!   engine does not have in its memory, but for four cases ([`Story::checks_the_cold_reads`]).
//!
//! And when the dice rest: everything that is asked for stands, with the bytes that a gateway got before F8-15d; the
//! lakes stand where the laws put them; the bodies stand on the newest ground; and the memory is empty.
//!
//! **Example.** Seed 5: a pilot reads a tile between two lakes, the solve of the next tile shows that one of them
//! passes 6 m lower, the shard dies in that tick with its last batch lost, and at the next start the store still holds
//! what was made under the older level. The tile is solved again, the lake drains again, and the pilot gets the right
//! ground.

use super::gates::*;
use super::*;

/// The story's dice (a splitmix64 stream).
struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % sides
    }

    fn once_in(&mut self, times: u64) -> bool {
        self.roll(times) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> Option<T> {
        let n = self.roll(from.len().max(1) as u64);
        from.get(n as usize).copied()
    }
}

/// A record on its way to a gateway: what it must bring, and how many of its messages went.
struct Way {
    record: RecordName,
    cargo: Box<dyn Cargo>,
    expected: Vec<Bytes>,
    went: usize,
}

struct Story {
    world: World,
    /// A node of each lake.
    shores: Vec<u32>,
    dice: Dice,
    /// The dice of the body's climate; in a story without them each life of the shard finds it in its store.
    sky: Option<Dice>,
    /// The dice of the disk; in a story without them the tick reads the store itself. And when each answer that the disk
    /// has read is told.
    disk: Option<Dice>,
    told_at: Vec<usize>,
    now: usize,
    rig: Rig,
    ship: Ship,
    ways: Vec<Way>,
    /// The records that the disk has a part of and not the whole; and every tile that it ever lost one of.
    torn: BTreeSet<FineAt>,
    ever_torn: BTreeSet<LKey>,
    /// The tiles under the parked children, and the word of each ground by the news.
    kept: BTreeSet<LKey>,
    grounds: BTreeMap<LKey, u64>,
    /// The tiles round each place where a body steps.
    round: BTreeMap<[u64; 3], Vec<LKey>>,
    /// The lakes' levels at the last look at every record.
    seen: BTreeMap<u32, i32>,
    /// The jobs that ran at the last look.
    given: BTreeSet<String>,
}

/// What a story has beside its world: a climate that must be computed, and a disk that answers late.
#[derive(Clone, Copy, Debug, Default)]
struct With {
    sky: bool,
    disk: bool,
}

/// What a story saw, for the readings.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Seen {
    pub ticks: usize,
    pub drained: usize,
    pub deaths: usize,
    pub torn: usize,
    pub sent: usize,
    /// The climates that came late, and those that never came.
    pub late: usize,
    pub lost: usize,
    /// The questions that the disk answered, and how often a gateway's record waited for one.
    pub asked: usize,
    pub waited: usize,
}

impl Story {
    fn new(seed: u64, with: With) -> Story {
        let mut dice = Dice(seed);
        let body = small_body(32);
        let lattice = body.macro_lattice().expect("a lattice");
        // (Most lakes lie within a few nodes of an earlier one: only a lake that reads another one's level drains again
        // after it settled.)
        let (mut taken, mut middles) = (BTreeSet::new(), Vec::new());
        let count = dice.roll(7);
        let lakes: Vec<Lake> = (0..count)
            .map(|n| {
                let node = match dice.pick(&middles) {
                    Some(near) if !dice.once_in(4) => {
                        let near = nodes_round(&lattice, near, 3 + dice.roll(6) as u32);
                        let near: Vec<u32> = near.into_iter().collect();
                        dice.pick(&near).expect("a node")
                    }
                    _ => dice.roll(6 * 32 * 32) as u32,
                };
                middles.push(node);
                let nodes = nodes_round(&lattice, node, dice.roll(4) as u32);
                let free: BTreeSet<u32> = nodes.difference(&taken).copied().collect();
                taken.extend(free.iter().copied());
                (free, 300 + 7 * n as i16)
            })
            .collect();
        let world = World::new(body, &lakes);
        let laws = Arc::new(Laws::of(&world, seed));
        let threads = 2 + dice.roll(6) as usize;
        let store = (!dice.once_in(8)).then(LateStore::default);
        let mut sky = with.sky.then_some(Dice(seed ^ 0x5C1E));
        let disk = Dice(seed ^ 0xD15C);
        let disk = (with.disk & store.is_some()).then_some(disk);
        let mut rig = life(&mut sky, &world, &laws, threads, store);
        if disk.is_some() {
            rig.plays_the_disk();
        }
        rig.work.advances = dice.once_in(2);
        Story {
            world,
            shores: middles,
            dice,
            sky,
            disk,
            told_at: Vec::new(),
            now: 0,
            rig,
            ship: Ship::default(),
            ways: Vec::new(),
            torn: BTreeSet::new(),
            ever_torn: BTreeSet::new(),
            kept: BTreeSet::new(),
            grounds: BTreeMap::new(),
            round: BTreeMap::new(),
            seen: BTreeMap::new(),
            given: BTreeSet::new(),
        }
    }

    /// The tiles that the realm's bodies need: those of the finest level round each place where one steps, the coarser ones under each of them that
    /// is neither here nor on its way (F8-17a, rule (z)), and those under the parked children.
    fn needed(&mut self) -> BTreeSet<LKey> {
        let rules = &self.rig.work.rules;
        let round = self.rig.steps.iter().flat_map(|at| {
            let tiles = self.round.entry(at.map(f64::to_bits)).or_insert_with(|| {
                let radial_m = at.iter().map(|x| x * x).sum::<f64>().sqrt();
                let names = rules.tread(*at, radial_m, 0.0).into_iter();
                let tiles = names.flat_map(|name| place_of(rules, name).tiles.to_vec());
                tiles.filter_map(key_of).collect()
            });
            tiles.clone()
        });
        let round: BTreeSet<LKey> = round.collect();
        let bodies = self.rig.work.bodies();
        let now = bodies.now();
        let is_away = |key: &&LKey| bodies.word(**key).is_none() & !now.coming().contains(*key);
        let under = round.iter().filter(is_away);
        let mut needed: BTreeSet<LKey> = under.flat_map(|key| bodies.under(*key)).collect();
        needed.extend(round);
        needed.extend(self.kept.iter().copied());
        needed
    }

    fn some_tile(&mut self, level: FineLevel) -> LKey {
        // (One tile in two holds a node of a lake; and one of the others in two stands at a face's edge, where the
        // neighbours lie on other faces.)
        if let Some(node) = self.dice.pick(&self.shores)
            && self.dice.once_in(2)
        {
            let lattice = self.world.body.macro_lattice().expect("a lattice");
            let (face, i, j) = lattice.split(node);
            let shift = level.tile_nodes_shift();
            let (tx, ty) = (i >> shift, j >> shift);
            return (level, TileKey { face, tx, ty });
        }
        let edge = 32 >> level.tile_nodes_shift();
        let face = Face::from_index(self.dice.roll(6) as u8).expect("a face");
        let mut index = || match self.dice.roll(4) {
            0 => 0,
            1 => edge - 1,
            _ => self.dice.roll(edge as u64) as i32,
        };
        let (tx, ty) = (index(), index());
        (level, TileKey { face, tx, ty })
    }

    /// Up to `most` tiles round some tile.
    fn some_tiles(&mut self, level: FineLevel, most: u64) -> Vec<LKey> {
        let tile = self.some_tile(level);
        let count = 1 + self.dice.roll(most) as usize;
        let mut near = vec![tile];
        near.extend(self.rig.work.block_of(tile).into_iter().flatten());
        let mut out: Vec<LKey> = Vec::new();
        for key in near {
            if !out.contains(&key) & (out.len() < count) {
                out.push(key);
            }
        }
        out
    }

    /// Somebody looks somewhere.
    fn opens(&mut self) {
        let (level, needs, most) = match self.dice.roll(3) {
            0 => (FineLevel::L1, [0, 1], 5),
            1 => (FineLevel::L1, [2, 4], 9),
            _ => (FineLevel::L2, [0, 2], 4),
        };
        let need = needs[self.dice.roll(2) as usize];
        let ground = self.some_tiles(level, most).into_iter();
        let plants = if self.dice.once_in(5) {
            self.some_tiles(FineLevel::L2, 2)
        } else {
            Vec::new()
        };
        self.ship.places.push(Open {
            ground: ground.map(|key| (key, need)).collect(),
            plants,
        });
    }

    /// The bodies of the realm: one begins to move somewhere, one stops, a child parks or leaves.
    fn bodies_move(&mut self) {
        let radius_m = self.world.body.radius_m();
        match self.dice.roll(40) {
            0 if self.rig.steps.len() < 2 => {
                let mut axis = || self.dice.roll(2_001) as f64 / 1_000.0 - 1.0;
                let dir = [axis(), axis(), axis() + 1.0e-3];
                let len = dir.iter().map(|x| x * x).sum::<f64>().sqrt();
                self.rig
                    .steps
                    .push(dir.map(|x| x / len * (radius_m + 700.0)));
            }
            1 => {
                self.rig.steps.pop();
            }
            2 => {
                self.kept =
                    BTreeSet::from([self.some_tile(FineLevel::L1), self.some_tile(FineLevel::L2)]);
                self.rig.work.bodies().keeps_these(self.kept.clone());
            }
            3 => {
                self.kept.clear();
                self.rig.work.bodies().keeps_these(BTreeSet::new());
            }
            _ => {}
        }
    }

    /// The body's climate, while this life of the shard computes it: it lands, or its job ends with nothing.
    fn sky_moves(&mut self, seen: &mut Seen) {
        let climate = self.rig.work.climate();
        let is_owed = self.rig.work.ctx.laws().is_none() & !climate.is_lost();
        let Some(sky) = self.sky.as_mut().filter(|_| is_owed) else {
            return;
        };
        match sky.roll(40) {
            0 => {
                self.rig.climate_lands();
                seen.late += 1;
            }
            1 => {
                climate.lose();
                seen.lost += 1;
            }
            _ => {}
        }
    }

    /// ★ THE DISK, where another one than the tick reads it: it takes some of the questions that wait, or all of them,
    /// and it tells what is due, the newest first.
    fn disk_moves(&mut self, seen: &mut Seen) {
        let (disk, store) = (&mut self.rig.disk, &self.rig.store);
        let (Some(dice), Some(disk), Some(store)) = (&mut self.disk, disk, store) else {
            return;
        };
        let most = match dice.roll(4) {
            0 => usize::MAX,
            _ => dice.roll(12) as usize,
        };
        let taken = disk.reads(store, most);
        seen.asked += taken;
        let now = self.now;
        let due = (0..taken).map(|_| now + dice.roll(6) as usize);
        self.told_at.extend(due);
        for n in (0..self.told_at.len()).rev() {
            if self.told_at[n] <= now {
                self.told_at.remove(n);
                disk.tells(n);
            }
        }
        // (And the bodies' loader takes some of its tiles, or all of them.)
        let most = match dice.roll(3) {
            0 => usize::MAX,
            _ => dice.roll(3) as usize,
        };
        self.rig.loads(most);
    }

    /// The shard dies; its last batch reached the disk, or it did not. Another one starts over the same store.
    fn dies(&mut self) {
        let landed = self.dice.once_in(2);
        self.starts_again(landed);
    }

    fn starts_again(&mut self, landed: bool) {
        let store = self.rig.store.take().map(|mut store| {
            store.dies(landed);
            store
        });
        let (threads, advances) = (self.rig.work.threads, self.rig.work.advances);
        let laws = Arc::clone(&self.rig.laws);
        let steps = std::mem::take(&mut self.rig.steps);
        self.rig = life(&mut self.sky, &self.world, &laws, threads, store);
        if self.disk.is_some() {
            self.rig.plays_the_disk();
        }
        self.rig.steps = steps;
        self.rig.work.advances = advances;
        self.rig.work.bodies().keeps_these(self.kept.clone());
        self.ship.facts.clear();
        self.ship.waits.clear();
        self.told_at.clear();
        self.given.clear();
        self.ways.clear();
        self.grounds.clear();
        self.seen.clear();
    }

    /// The disk loses a record, or a part of it. Whether it did.
    fn tears(&mut self) -> bool {
        let records: Vec<(FineForm, LKey)> = match &self.rig.store {
            Some(_) => self.rig.records().into_iter().collect(),
            None => Vec::new(),
        };
        let Some((form, key)) = self.dice.pick(&records) else {
            return false;
        };
        let at = self.rig.place_of(form, key);
        let prefix = fine_tile_prefix(&at);
        let store = self.rig.store.as_mut().expect("it holds records");
        // (Only what the disk has can be lost there.)
        let rows: Vec<Vec<u8>> = store
            .scan(&prefix)
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        let in_flight = store.flying.keys().any(|key| key.starts_with(&prefix));
        if rows.is_empty() | in_flight {
            return false;
        }
        let row = rows[self.dice.roll(rows.len() as u64) as usize].clone();
        if self.dice.once_in(2) {
            store.shown.remove(&row);
        } else {
            let part = store.shown[&row].clone();
            let half = part.len() / 2;
            store.shown.insert(row, part[..half].to_vec().into());
        }
        self.torn.insert(at);
        self.ever_torn.insert(key);
        true
    }

    /// One tick of the world.
    fn tick(&mut self, seen: &mut Seen) {
        if (self.ship.places.len() < 4) & self.dice.once_in(8) {
            self.opens();
        }
        if !self.ship.places.is_empty() & self.dice.once_in(25) {
            let n = self.dice.roll(self.ship.places.len() as u64) as usize;
            self.ship.close(&self.rig, n);
        }
        if self.dice.once_in(150) {
            self.dies();
            seen.deaths += 1;
        }
        if self.dice.once_in(60) {
            seen.torn += usize::from(self.tears());
        }
        self.disk_moves(seen);
        if self.dice.once_in(2)
            && let Some(store) = &mut self.rig.store
        {
            store.land();
        }
        self.bodies_move();
        self.sky_moves(seen);
        for n in (0..self.rig.given.len()).rev() {
            if self.dice.once_in(3) {
                self.rig.answer(n);
            }
        }
        self.rig.tick(&mut self.ship);
        self.looks(seen);
        self.sends(seen);
        self.checks_the_cold_reads();
        self.disk_moves(seen);
        self.now += 1;
        seen.ticks += 1;
    }

    /// ★ A TICK READS NOTHING COLD (F8-17a, §3.127, rule (b)) where another one reads the disk, but for four cases, and each
    /// of them is rare: the list of the far lakes, once at a start; what stands round a lake, in the tick in which it
    /// drains; a record that the disk lost a part of; and a record whose place another one takes before the disk has said
    /// whether an older one stands.
    fn checks_the_cold_reads(&self) {
        let Some(store) = &self.rig.store else {
            return;
        };
        let (cold, drained) = store.cold_reads();
        let list = far_lakes_key(self.rig.work.inputs[0]);
        for key in cold {
            // (A record's rows have the number of the part behind the record's own key.)
            let head = &key[..key
                .len()
                .min(fine_tile_prefix(&self.rig.work.lake_at(0)).len())];
            let is_torn = |(_, tile): (FineForm, LKey)| self.ever_torn.contains(&tile);
            let first = [head, &[0; 4]].concat();
            let is_lawful = (key == list)
                | drained
                | self.rig.record_of(head).is_some_and(is_torn)
                | store.flying.contains_key(&first);
            assert!(is_lawful, "a cold read: {:?}", self.rig.record_of(head));
        }
    }

    /// ★ WHAT MUST HOLD after a tick (see the module's head).
    fn looks(&mut self, seen: &mut Seen) {
        // A record is whole again when its new rows are on the disk (a shard that dies can lose them before).
        if let Some(store) = &self.rig.store {
            self.torn.retain(|at| {
                let prefix = fine_tile_prefix(at);
                let mut rows = store.shown.range(prefix.clone()..);
                let has_a_part = rows.next().is_some_and(|(key, _)| key.starts_with(&prefix));
                has_a_part & whole_of(at, |key| store.shown.get(key)).is_none()
            });
        }
        let truth = self.rig.truth();
        let state = self.rig.work.lock();
        for lake in self.rig.laws.words.keys() {
            let Some(store) = &self.rig.store else {
                break;
            };
            let row = store.row(&fine_key(&self.rig.work.lake_at(*lake)));
            let settled = state.lake_level.get(lake);
            assert!(!(settled.is_some() & row.is_none()), "lake {lake} settled");
            let open = state.rounds.contains_key(lake);
            assert!(!(open & row.is_some()), "lake {lake} open");
        }
        drop(state);
        let fell = |(lake, level): (&u32, &i32)| truth.levels.get(lake) != Some(level);
        seen.drained += usize::from(self.seen.iter().any(fell));
        // Every record, where a level moved; else what this tick wrote.
        if let Some(store) = &self.rig.store {
            let moved = self.seen != truth.levels;
            let records = if moved {
                self.rig.records()
            } else {
                let rows = store.flying.keys().filter(|key| key.ends_with(&[0; 4]));
                let rows = rows.filter(|key| store.row(key).is_some());
                rows.filter_map(|key| self.rig.record_of(&key[..key.len() - 4]))
                    .collect()
            };
            for (form, key) in records {
                let at = self.rig.place_of(form, key);
                if self.torn.contains(&at) & !store.flying.contains_key(&fine_key(&at)) {
                    continue;
                }
                let must = truth.record(form, key);
                let stands = whole_of(&at, |key| store.row(key));
                assert_eq!(stands, must, "{form:?} {key:?}");
            }
        }
        // What the ship knows.
        for ((tile, kind), fact) in &self.ship.facts {
            let key = key_of(*tile).expect("a tile of the world");
            if self.ever_torn.contains(&key) {
                continue;
            }
            // (Where the climate never comes, a tile can be refused for a body before the ship asks for it.)
            let now = self.rig.has((*tile, *kind));
            let hears_later = now.never & !fact.never & self.rig.work.climate().is_lost();
            let never = now.never & !hears_later;
            assert_eq!(Stored { never, ..now }, *fact, "{key:?} {kind:?}");
        }
        // No job twice.
        let labels: BTreeSet<String> = self.rig.given.iter().map(job_label).collect();
        assert_eq!(labels.len(), self.rig.given.len());
        // ★ Nothing is solved that the store has.
        let new = self.rig.given.iter();
        let new = new.filter(|job| !self.given.contains(&job_label(job)));
        for job in new {
            if let (Job::Solve(key, ..), Some(store)) = (job, &self.rig.store) {
                let row = store.row(&fine_key(&self.rig.place_of(FineForm::Raw, *key)));
                let is_known = row.is_none() | self.ever_torn.contains(key);
                assert!(is_known, "{key:?} stands, and is solved again");
            }
        }
        self.given = labels;
        self.seen = truth.levels.clone();
        // The bodies' news.
        let bodies = self.rig.work.bodies();
        self.grounds.extend(bodies.take_changed());
        for key in &self.kept {
            if let Some(word) = bodies.word(*key) {
                assert_eq!(self.grounds.get(key), Some(&word), "{key:?}");
            }
        }
        // ★ Rule W: what the realm has whole is in the bodies' book, or on its way there.
        let now = bodies.now();
        let coming = now.coming();
        for key in self.needed() {
            let has = self.rig.has((name_of(key), Kind::Ground)).finest == 0;
            let is_here = bodies.word(key).is_some() | coming.contains(&key);
            assert!(is_here | !has | self.ever_torn.contains(&key), "{key:?}");
        }
    }

    /// The gateways take some of what stands.
    fn sends(&mut self, seen: &mut Seen) {
        let reads: Vec<(RecordName, u8)> = self.ship.places.iter().flat_map(Open::reads).collect();
        if (self.ways.len() < 4) & self.dice.once_in(2)
            && let Some((record, need)) = self.dice.pick(&reads)
        {
            seen.waited += usize::from(self.begins(record, need));
        }
        for n in (0..self.ways.len()).rev() {
            for _ in 0..self.dice.roll(3) {
                let store = self.rig.store.as_ref().map(|store| store as &dyn Store);
                let way = &mut self.ways[n];
                match way.cargo.next(store) {
                    Ok(Some(part)) => {
                        assert_eq!(way.expected.get(way.went), Some(&part), "{:?}", way.record);
                        way.went += 1;
                    }
                    Ok(None) => {
                        assert_eq!(way.went, way.expected.len(), "{:?}", way.record);
                        self.ways.remove(n);
                        seen.sent += 1;
                        break;
                    }
                    Err(Unread) => {
                        let way = self.ways.remove(n);
                        let key = key_of(way.record.0).expect("a tile of the world");
                        assert!(self.ever_torn.contains(&key), "{key:?} was never torn");
                        self.ship.facts.insert(way.record, Stored::NOTHING);
                        break;
                    }
                }
            }
        }
    }

    /// A record that stands is opened for a gateway. Whether it waits for the disk.
    fn begins(&mut self, record: RecordName, need: u8) -> bool {
        let fact = self.ship.fact(&self.rig, record);
        let Some(fact) = fact.filter(|fact| fact.finest != NONE_HELD) else {
            return false;
        };
        let key = key_of(record.0).expect("a tile of the world");
        let to = fact.finest.max(need);
        let store = self.rig.store.as_ref().map(|store| store as &dyn Store);
        let read = self.rig.work.read(store, record, NONE_HELD, to);
        if matches!(read, Opened::NotYet) & self.disk.is_some() {
            self.rig.work.ahead(store, record, NONE_HELD, to);
            return true;
        }
        let Some(cargo) = opened(read) else {
            assert!(self.ever_torn.contains(&key), "{key:?} was never torn");
            self.ship.facts.insert(record, Stored::NOTHING);
            return false;
        };
        let truth = self.rig.truth();
        let expected = match record.1 {
            Kind::Ground => self.ground_messages(&truth, key, to),
            Kind::Plants => {
                let whole = truth.record(FineForm::Plants, key).expect("it stands");
                plants_messages(record.0, &whole)
            }
        };
        self.ways.push(Way {
            record,
            cargo,
            expected,
            went: 0,
        });
        false
    }

    /// The messages of a tile that stands: a 128 m one with the far words that it was made with. Where the disk lost
    /// them the tile goes out with its run-on fold.
    fn ground_messages(&self, truth: &Truth<'_>, key: LKey, to: u8) -> Vec<Bytes> {
        let whole = truth.record(FineForm::Finished, key).expect("it stands");
        let words = truth.record(FineForm::FarWords, key);
        let store = self.rig.store.as_ref().map(|store| store as &dyn Store);
        let mut state = self.rig.work.lock();
        let at = self.rig.work.words_at(key);
        let stands = state.shelf.look(store, &at, How::VIEW) != Said::Gone;
        let words = words.filter(|_| stands | !self.ever_torn.contains(&key));
        messages_before(key, &whole, words.as_deref(), (to, NONE_HELD))
    }

    /// ★ THE CLIMATE NEVER CAME IN THIS LIFE, and nobody waits: each record that somebody asks for stands, or the ship
    /// knows that it never comes; and each body stands on what the realm has. Then the realm starts again, with its
    /// climate.
    fn ends_without_climate(&mut self, seen: &mut Seen) {
        self.rig.work.climate().lose();
        self.rig.answer_all();
        for _ in 0..8 {
            self.rig.run(&mut self.ship);
            self.ship.reads_everything(&self.rig);
        }
        self.rig.run(&mut self.ship);
        self.looks(seen);
        for (record, need) in self.ship.places.iter().flat_map(Open::reads) {
            let fact = self.ship.facts[&record];
            assert!((fact.finest <= need) | fact.never, "{record:?} waits");
        }
        let needed = self.needed();
        let held = self.rig.work.bodies().now();
        assert!(held.coming().is_empty(), "every wait ends");
        for key in needed {
            let has = self.rig.work.bodies().word(key).is_some();
            assert!(has | held.never().contains(&key), "{key:?} waits");
        }
        self.sky = None;
        self.starts_again(true);
    }

    /// The dice rest: everything that is asked for comes.
    fn ends(&mut self, seen: &mut Seen) {
        self.ways.clear();
        if self.rig.work.ctx.laws().is_none() {
            self.ends_without_climate(seen);
        }
        self.rig.answer_all();
        for _ in 0..8 {
            self.rig.run(&mut self.ship);
            self.ship.reads_everything(&self.rig);
        }
        self.rig.run(&mut self.ship);
        self.looks(seen);
        // What the gateways read.
        let reads: Vec<(RecordName, u8)> = self.ship.places.iter().flat_map(Open::reads).collect();
        let reads = reads.into_iter();
        let reads: Vec<_> = reads
            .map(|(record, need)| (record, need, self.reads_at_last(record, need)))
            .collect();
        let truth = self.rig.truth();
        for (record, need, read) in reads {
            let key = key_of(record.0).expect("a tile of the world");
            let expected = match record.1 {
                Kind::Ground => self.ground_messages(&truth, key, need),
                Kind::Plants => {
                    let whole = truth.record(FineForm::Plants, key).expect("all settled");
                    plants_messages(record.0, &whole)
                }
            };
            assert_eq!(read, Some(expected), "{record:?}");
        }
        // The bodies' ground is the newest one, and nothing is on its way any more.
        let needed = self.needed();
        let truth = self.rig.truth();
        let bodies = self.rig.work.bodies();
        assert!(bodies.now().coming().is_empty(), "every wait ends");
        for key in &needed {
            let record = truth.record(FineForm::Finished, *key).expect("all settled");
            let word = crate::body_ground::word_of(&record);
            assert_eq!(bodies.word(*key), Some(word), "{key:?}");
        }
        // Nothing stays in the memory.
        assert!(self.rig.holds_nothing());
        if self.rig.store.is_none() {
            return;
        }
        assert_eq!(self.rig.work.lock().shelf.held_bytes(), 0);
        self.rig.checks_the_far_list();
        if self.rig.work.advances {
            // Every tile was solved to its end, so every lake stands where the laws put it. (A record that the disk
            // lost after that is made again when somebody reads it.)
            let base = self.world.base_tiles().into_iter();
            for key in base.map(|tile| (FineLevel::L1, tile)) {
                let stored = self.rig.has((name_of(key), Kind::Ground));
                let stands = stored.finest <= FAR_FIRST_LEVEL as u8;
                assert!(stands | self.ever_torn.contains(&key), "{key:?}");
            }
            assert_eq!(truth.levels, self.rig.laws.rest());
        }
    }
}

impl Story {
    /// A record as a gateway gets it in the end, however long the disk is asked for it.
    fn reads_at_last(&mut self, record: RecordName, need: u8) -> Option<Vec<Bytes>> {
        loop {
            let store = self.rig.store.as_ref().map(|store| store as &dyn Store);
            let read = self.rig.work.read(store, record, NONE_HELD, need);
            if !matches!(read, Opened::NotYet) {
                return self.rig.read(record, NONE_HELD, need);
            }
            self.rig.work.ahead(store, record, NONE_HELD, need);
            assert!(self.rig.disk_answers() > 0, "{record:?}: the disk is asked");
            self.rig.tick(&mut self.ship);
        }
    }
}

impl Laws {
    /// ★ WHERE THE LAKES COME TO REST: each at the lowest pass of all its tiles, while the others stand where they
    /// rest.
    pub(super) fn rest(&self) -> BTreeMap<u32, i32> {
        let mut levels = self.words.clone();
        loop {
            let lower = self.tiles.iter().map(|(lake, tiles)| {
                let passes = tiles.iter().map(|tile| self.pass(*tile, *lake, &levels));
                (*lake, passes.fold(self.words[lake], i32::min))
            });
            let lower: BTreeMap<u32, i32> = lower.collect();
            if lower == levels {
                return levels;
            }
            levels = lower;
        }
    }
}

/// A record whole, out of the rows that `row` gives.
fn whole_of<'a>(at: &FineAt, row: impl Fn(&[u8]) -> Option<&'a Bytes>) -> Option<Vec<u8>> {
    let mut whole = Vec::new();
    let mut parts = 1;
    let mut part = 0;
    while part < parts {
        let row = row(&vd_sim::stub::built_store::fine_part_key(at, part))?;
        let row = vd_sim::stub::built_store::decode_fine_part(row).ok()?;
        whole.extend_from_slice(&row.bytes);
        parts = row.parts;
        part += 1;
    }
    Some(whole)
}

/// A life of the shard begins. Every second one, where the story has a sky, computes the body's climate again.
fn life(
    sky: &mut Option<Dice>,
    world: &World,
    laws: &Arc<Laws>,
    threads: usize,
    store: Option<LateStore>,
) -> Rig {
    let rig = Rig::before_climate(world, laws, threads, store);
    if !sky.as_mut().is_some_and(|sky| sky.once_in(2)) {
        rig.climate_lands();
    }
    rig
}

/// One story of `ticks` ticks, and its end.
fn story(seed: u64, ticks: usize, with: With) -> Seen {
    println!("seed {seed} {with:?}");
    let mut story = Story::new(seed, with);
    let mut seen = Seen::default();
    for _ in 0..ticks {
        story.tick(&mut seen);
    }
    story.ends(&mut seen);
    seen
}

/// ★ G-FINE-STORY: four short stories (see the module's head). Together they hold lakes that drain, a shard that dies
/// and a disk that loses something, each some times; so a change of the work that moves the stories' draws is seen here
/// only where one kind of trouble leaves them.
#[test]
fn g_fine_story_every_record_is_the_one_that_the_worlds_laws_give() {
    let seen: Vec<Seen> = [54, 55, 160, 381]
        .map(|seed| story(seed, 100, With::default()))
        .into();
    println!("{seen:?}");
    let all = |of: fn(&Seen) -> usize| seen.iter().map(of).sum::<usize>();
    assert!(all(|s| s.drained) >= 4, "lakes drain");
    assert!(all(|s| s.deaths) >= 6, "the shard dies");
    assert!(all(|s| s.torn) >= 6, "the disk loses something");
    assert!(all(|s| s.sent) >= 12, "the gateways get records");
}

/// ★ G-FINE-STORY WITH A SKY (F8-15d, the third reader's point 2; written before its run): four stories where the
/// body's climate is computed again in some lives of the shard. It comes late, or it never comes (see the module's
/// head). In each of the four both happen.
///
/// PREDICTED: PASSES; and FAILS where a climate that never comes leaves somebody waiting.
#[test]
fn g_fine_story_a_climate_that_comes_late_or_never_leaves_nobody_waiting() {
    let with = With {
        sky: true,
        disk: false,
    };
    let seen: Vec<Seen> = [6, 25, 35, 129].map(|seed| story(seed, 100, with)).into();
    println!("{seen:?}");
    let all = |of: fn(&Seen) -> usize| seen.iter().map(of).sum::<usize>();
    assert!(all(|s| s.late) >= 4, "a climate comes late");
    assert!(all(|s| s.lost) >= 4, "a climate never comes");
}

/// ★ G-FINE-STORY WITH A DISK (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (b); written before its run): the same
/// stories, and four with a sky, where another one than the tick reads the disk, and each answer comes up to five ticks
/// later. All that holds in a story without it holds here too, a tick reads nothing cold, and nothing is solved that the
/// store has.
///
/// PREDICTED: PASSES; and FAILS where a tile that the disk is asked for counts as one that lacks.
#[test]
fn g_fine_story_a_disk_that_answers_late_changes_nothing() {
    let with = |sky: bool| With { sky, disk: true };
    let plain = [54, 55, 160, 381].map(|seed| story(seed, 100, with(false)));
    let sky = [6, 25, 35, 129].map(|seed| story(seed, 100, with(true)));
    let seen: Vec<Seen> = plain.into_iter().chain(sky).collect();
    println!("{seen:?}");
    let all = |of: fn(&Seen) -> usize| seen.iter().map(of).sum::<usize>();
    assert!(all(|s| s.drained) >= 4, "lakes drain");
    assert!(all(|s| s.deaths) >= 6, "the shard dies");
    assert!(all(|s| s.torn) >= 6, "the disk loses something");
    assert!(all(|s| s.sent) >= 12, "the gateways get records");
    assert!(all(|s| s.asked) >= 1_000, "the disk is asked");
    assert!(all(|s| s.waited) >= 12, "the gateways wait for it");
}

/// Some stories by their numbers: `VD_STORY=8`, or `VD_STORY=0-59 VD_STORY_TICKS=100`; `VD_STORY_SKY=1` with a sky, and
/// `VD_STORY_DISK=1` with a disk.
#[test]
#[ignore = "some stories of a run by hand"]
fn g_fine_story_some() {
    let said = |name: &str| std::env::var(name).ok();
    let seeds = said("VD_STORY").expect("VD_STORY names a story");
    let ticks = said("VD_STORY_TICKS").map_or(500, |ticks| ticks.parse().expect("a number"));
    let (first, last) = seeds.split_once('-').unwrap_or((&seeds, &seeds));
    let numbers = [first, last].map(|seed| seed.parse::<u64>().expect("a number"));
    for seed in numbers[0]..=numbers[1] {
        let with = With {
            sky: said("VD_STORY_SKY").is_some(),
            disk: said("VD_STORY_DISK").is_some(),
        };
        println!("{seed}: {:?}", story(seed, ticks, with));
    }
}

/// The wide run: every second story has a sky, and two of four a disk.
#[test]
#[ignore = "three hundred stories: run in a release build"]
fn g_fine_story_three_hundred_stories() {
    let mut drained = 0;
    for seed in 0..300 {
        let with = With {
            sky: seed % 2 == 1,
            disk: seed % 4 >= 2,
        };
        let seen = story(seed, 500, with);
        println!("{seed}: {seen:?}");
        drained += usize::from(seen.drained > 0);
    }
    println!("{drained} of 300 stories had a lake that drained");
    assert!(drained > 100);
}
