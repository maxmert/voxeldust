//! ★ G-SHIP-STORY (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run): THE SHARD'S MEMORY AND THE
//! GATEWAYS' CACHES AGREE, whatever happens between them, and every player's ground is whole in the end.
//!
//! Three gateways with four players each read the realm on a line, each gateway with a beat of its own. The players
//! walk, jump far away, leave for another star system and come back to places that they left. A cable is cut for up
//! to 400 ticks, and all the words of that time come at once; now and then some words that wait are lost. The shard
//! stands still for up to 300 ticks, or its ticks are three times as long as a gateway's. A gateway starts again, or it
//! lets its copy of the ground go and asks for another one. Lanes are slow, stored records break, and tiles are made
//! late.
//!
//! Each gateway keeps its cache by the rule of `gateway/artifact.rs`: a place stays open for six holds of the gateway's
//! own clock after the last view that read it, and a tile that no open place names leaves the cache, or is dropped as
//! it comes. The views of a tick stand between two statements of the gateway's copy, or after the ones of its last
//! beat; a new copy asks for the head of the ground once a beat, and says no word before the head is there.
//!
//! At each tick, for each view whose ground the shard takes for delivered: every tile that the realm has stands in the
//! gateway's cache or is on its way there. At the end, when the players stand still and the cables hold, each view's
//! ground is whole. ★ And each story is told once more with a disk that answers up to six ticks late (F8-17a, §3.127); in two of three of them the realm has the coarse levels of
//! each tile apart from the whole tile, as it has its far copies.

use super::*;
use vd_core::rng::SplitMix64;

const GATEWAYS: [NodeId; 3] = [GATEWAY, OTHER_GATEWAY, NodeId(22)];
const PLAYERS: usize = 4;
/// How many steps of a gateway's tick the troubles last, and how many the quiet end does.
const TROUBLES: u64 = 700;
const QUIET: u64 = 400;
/// How far the players walk.
const LINE: u64 = 120;
/// The place of a player in another star system: its view reads no tile.
const AWAY: u32 = 2_000_000;
/// How many holds of its own clock a gateway keeps a place (`gateway/artifact.rs`).
const KEPT_AT_THE_GATEWAY: u64 = 6;

/// One gateway of the story.
struct Gateway {
    node: NodeId,
    /// Its own clock, and its beat.
    now: u64,
    beat: u64,
    /// Which copy of the ground it speaks for, and when it stated that last.
    copy: u64,
    stated: Option<u64>,
    players: [u32; PLAYERS],
    /// Where each player stood before.
    before: [u32; PLAYERS],
    /// The tick that each open place was read in last.
    read: BTreeMap<PlaceId, u64>,
    /// The parts of each record that its cache holds, each with its level.
    cache: BTreeMap<RecordName, BTreeSet<(u8, u8)>>,
    /// Its words on their way to the shard, and the shard's messages on their way to it.
    words: VecDeque<Inbound>,
    parts: VecDeque<Told>,
    /// The cable is cut until this step.
    cut: u64,
    /// Whether its newest words were lost: until the next one comes, the shard cannot know what it said.
    deaf: bool,
    /// Whether the head of the ground is here, and whether it is on its way.
    head: bool,
    head_comes: bool,
}

/// What a story found.
#[derive(Debug, PartialEq, Eq)]
struct Found {
    /// How many times a view that was served to its end lacked a tile that the realm had, and how many tiles were
    /// asked.
    holes: usize,
    asked: usize,
    /// How many tiles of the last views lacked at the end.
    missing: usize,
    /// All that the shard sent, each with its gateway.
    log: Vec<(NodeId, Told)>,
}

/// The record that a message belongs to, and its place in it.
fn part_of((mark, x, part, level): Told) -> (RecordName, (u8, u8)) {
    let kind = [Kind::Ground, Kind::Plants][usize::from(mark == 0xEE)];
    ((tile(x), kind), (level, part))
}

/// The parts of a record from its coarsest level to the level `to`.
fn whole(world: &World, record: RecordName, to: u8) -> Vec<(u8, u8)> {
    let parts = world.parts(record, NONE_HELD, to).into_iter();
    parts.map(|(k, level, _)| (level, k)).collect()
}

impl Gateway {
    fn new(node: NodeId, rng: &mut SplitMix64) -> Gateway {
        let players = [(); PLAYERS].map(|()| rng.range_u64(0, LINE) as u32);
        Gateway {
            node,
            now: rng.range_u64(1, 5_000),
            beat: [5, 10, 20][rng.range_u64(0, 3) as usize],
            copy: rng.next_u64() % CopyStatement::NUMBERS,
            stated: None,
            players,
            before: players,
            read: BTreeMap::new(),
            cache: BTreeMap::new(),
            words: VecDeque::new(),
            parts: VecDeque::new(),
            cut: 0,
            deaf: false,
            head: false,
            head_comes: false,
        }
    }

    /// The copy of the ground goes, and with it all that stood in it; the next one has another number.
    fn lets_go(&mut self) {
        self.copy = (self.copy + 1) % CopyStatement::NUMBERS;
        self.stated = None;
        (self.head, self.head_comes) = (false, false);
        self.read.clear();
        self.cache.clear();
    }

    /// One tick of the gateway: each player states a view at its own turn in the beat, the gateway states its copy
    /// round them, and the places that nobody read for so long close. A gateway that does not tell the truth
    /// (`is_true`) says that it keeps a ground for ever.
    fn tick(&mut self, places: &Shared, is_true: bool, mut rng: Option<&mut SplitMix64>) {
        let beat = self.beat;
        let kept = KEPT_AT_THE_GATEWAY * (2 * beat + 1);
        self.now += 1;
        if !self.head {
            let asks = self.now.is_multiple_of(beat);
            self.words.extend(asks.then(|| want_from(self.node, None)));
            return;
        }
        let turn = (self.now % beat) as usize;
        let mut views = Vec::new();
        for k in (turn..PLAYERS).step_by(beat as usize) {
            if let Some(rng) = rng.as_deref_mut() {
                self.walks(k, rng);
            }
            views.push(want_from(self.node, Some(self.players[k])));
            let view = places.places(&view_over(self.players[k]));
            for (id, _) in view.ground {
                self.read.insert(id, self.now);
            }
        }
        if !views.is_empty() {
            let word = CopyStatement {
                at: TickId(self.now),
                kept: [1 << 40, kept][usize::from(is_true)],
                copy: self.copy,
            };
            let word = states(self.node, word);
            let is_old = self.stated.is_none_or(|at| self.now - at > beat);
            self.words.extend(is_old.then(|| word.clone()));
            self.words.extend(views);
            self.words.push_back(word);
            self.stated = Some(self.now);
        }
        let (now, open) = (self.now, self.read.len());
        self.read.retain(|_, at| now - *at <= kept);
        if self.read.len() < open {
            let named = named(places, self.read.keys());
            self.cache.retain(|(tile, _), _| named.contains(tile));
        }
    }

    /// The player `k` walks on, jumps, leaves the star system, or goes back to where it was.
    fn walks(&mut self, k: usize, rng: &mut SplitMix64) {
        let at = self.players[k];
        let next = match rng.range_u64(0, 100) {
            0..=69 => at,
            70..=84 => (at % LINE as u32) + 1,
            85..=89 => rng.range_u64(0, LINE) as u32,
            90..=92 => AWAY,
            _ => self.before[k],
        };
        if next != at {
            (self.players[k], self.before[k]) = (next, at);
        }
    }

    /// What was on its way comes: a message goes into the cache where an open place names its tile.
    fn takes(&mut self, places: &Shared) {
        self.head |= std::mem::take(&mut self.head_comes);
        let named = named(places, self.read.keys());
        for ((tile, kind), part) in std::mem::take(&mut self.parts).into_iter().map(part_of) {
            if named.contains(&tile) {
                self.cache.entry((tile, kind)).or_default().insert(part);
            }
        }
    }

    /// Whether the cache holds these parts of a record, or they are on their way.
    fn has(&self, record: RecordName, parts: &[(u8, u8)]) -> bool {
        let held = self.cache.get(&record);
        let comes = |part: &(u8, u8)| self.parts.iter().any(|m| part_of(*m) == (record, *part));
        parts
            .iter()
            .all(|part| held.is_some_and(|held| held.contains(part)) || comes(part))
    }
}

/// The tiles that some places name.
fn named<'a>(places: &Shared, ids: impl Iterator<Item = &'a PlaceId>) -> BTreeSet<GroundTile> {
    ids.flat_map(|id| places.place(*id).tiles).collect()
}

/// The records of a view, each with the level that it is read at.
fn records(places: &Shared, x: u32) -> Vec<(RecordName, u8)> {
    let view = places.places(&view_over(x));
    let ground = view
        .ground
        .iter()
        .map(|(id, need)| (*id, Kind::Ground, *need));
    let plants = view.plants.iter().map(|id| (*id, Kind::Plants, 0));
    ground
        .chain(plants)
        .flat_map(|(id, kind, need)| {
            let tiles = places.place(id).tiles.into_iter();
            tiles.map(move |tile| ((tile, kind), need))
        })
        .collect()
}

/// How a story is told: whether the gateways state for how long they keep a ground, or that they keep it for ever; and
/// whether another one than the tick reads the realm's store, and answers late.
#[derive(Clone, Copy)]
struct Way {
    is_true: bool,
    is_late: bool,
}

/// ★ ONE STORY on a shard of the kind `kind`.
fn story(kind: NodeKind, seed: u64, Way { is_true, is_late }: Way) -> Found {
    let mut rng = SplitMix64::new(seed);
    let shared = Shared::holding(0..0);
    {
        let mut world = shared.world();
        for x in 0..LINE as u32 + 12 {
            let ground = [Some(0), Some(0), Some(0), Some(2), None][rng.range_u64(0, 5) as usize];
            world
                .has
                .extend(ground.map(|finest| ((tile(x), Kind::Ground), finest)));
            let plants = rng.chance(0.5).then_some(((tile(x), Kind::Plants), 0));
            world.has.extend(plants);
            // (★ In one of three stories every other tile is heavy: then what waits at hand and what landed in front of it stand in one list; an outside reader's point.)
            let is_heavy = [0.5, 0.1, 0.1][(seed % 3) as usize];
            world.heavy.extend(rng.chance(is_heavy).then_some(x));
        }
        (world.hands, world.window) = (1, 6);
        let mut late = SplitMix64::new(seed ^ 0xD15C);
        let late = (0..997).map(|_| late.range_u64(1, 7)).collect();
        world.disk = is_late.then(|| disk::Disk::answering_after(late));
        world.copies = !seed.is_multiple_of(3);
    }
    let mut rig = shared.rig(kind);
    let mut gateways = GATEWAYS.map(|node| Gateway::new(node, &mut rng));
    // How many ticks of a gateway one tick of this shard takes, and the step that it stands still to.
    let pace = [1, 1, 3][rng.range_u64(0, 3) as usize];
    let (mut still, mut local) = (0, 1);
    let mut found = Found {
        holes: 0,
        asked: 0,
        missing: 0,
        log: Vec::new(),
    };
    for step in 1..=TROUBLES + QUIET {
        let trouble = step <= TROUBLES;
        for g in &mut gateways {
            g.tick(&shared, is_true, trouble.then_some(&mut rng));
            if trouble & rng.chance(0.004) {
                g.cut = g.cut.max(step + rng.range_u64(1, 400)).min(TROUBLES + 1);
            }
            if trouble & !g.words.is_empty() & rng.chance(0.01) {
                // (The gateway's node throws its oldest words away. Here a run in the middle can go too: the shard must
                // be right whatever is lost.)
                let waits = g.words.len() as u64;
                let from = rng.range_u64(0, 2) * rng.range_u64(0, waits);
                let lost = rng.range_u64(1, waits - from + 1);
                g.words.drain(from as usize..(from + lost) as usize);
                g.deaf |= from + lost == waits;
            }
            if trouble & rng.chance(0.001) {
                let (players, before) = (g.players, g.before);
                *g = Gateway::new(g.node, &mut rng);
                (g.players, g.before) = (players, before);
            }
            if trouble & rng.chance(0.002) {
                g.lets_go();
            }
            if (step >= g.cut) & (g.head_comes | !g.parts.is_empty()) {
                g.takes(&shared);
            }
        }
        if trouble {
            troubles(&shared, &mut rng);
        } else {
            shared.world().hands = 4;
        }
        if trouble & rng.chance(0.003) {
            still = (step + rng.range_u64(1, 300)).min(TROUBLES + 1);
        }
        if (step < still) | !step.is_multiple_of(pace) {
            continue;
        }
        local += 1;
        rig.set_local_tick(local);
        let mut inbound = Vec::new();
        for g in gateways.iter_mut().filter(|g| step >= g.cut) {
            let asks = want_from(g.node, None);
            g.head_comes |= !g.head & g.words.contains(&asks);
            g.deaf &= g.words.is_empty();
            inbound.extend(std::mem::take(&mut g.words));
            let slow = if trouble & rng.chance(0.2) { 2_555 } else { 0 };
            let waits = slow * crate::runtime::BULK_FRAME_FLOOR_BYTES;
            let _ = rig
                .world
                .resource_mut::<OutboundBox>()
                .2
                .insert(g.node, waits);
        }
        let sent = rig.tick(inbound);
        for g in &mut gateways {
            let messages = told(&sent, g.node);
            found.log.extend(messages.iter().map(|m| (g.node, *m)));
            g.parts.extend(messages);
        }
        for g in gateways.iter().filter(|g| (step >= g.cut) & !g.deaf) {
            let wants = rig.world.resource::<ArtifactWants>().2.get(&g.node);
            // (A gateway that began anew has stated no view yet.)
            let done = |x: &&u32| {
                let view = shared.places(&view_over(**x));
                let stated = view.ground.iter().all(|(id, _)| g.read.contains_key(id));
                stated & wants.is_some_and(|wants| wants.is_done(&view))
            };
            let views = g.players.iter().filter(done);
            for (name, need) in views.flat_map(|x| records(&shared, *x)) {
                let world = shared.world();
                let finest = world.has.get(&name).map(|finest| need.max(*finest));
                let parts = finest.map_or(Vec::new(), |finest| whole(&world, name, finest));
                found.asked += parts.len();
                found.holes += usize::from(!g.has(name, &parts));
            }
        }
    }
    for g in &gateways {
        let views = g.players.iter().flat_map(|x| records(&shared, *x));
        let all = views.collect::<BTreeMap<_, _>>().into_iter();
        let world = shared.world();
        let lacks = all.filter(|(name, need)| !g.has(*name, &whole(&world, *name, *need)));
        found.missing += lacks.count();
    }
    found
}

/// What goes wrong in the realm in one step: stored records break, the work is fast or slow, the advance makes a tile.
fn troubles(shared: &Shared, rng: &mut SplitMix64) {
    let mut world = shared.world();
    let x = tile(rng.range_u64(0, LINE) as u32);
    let record = (
        x,
        [Kind::Ground, Kind::Plants][rng.range_u64(0, 2) as usize],
    );
    if rng.chance(0.02) & world.has.contains_key(&record) {
        world.unreadable.insert(record);
    }
    if rng.chance(0.02) {
        world.hands = rng.range_u64(0, 4) as usize;
    }
    if rng.chance(0.02) {
        let made = world.makes(record, 0);
        world.lands.push(made);
    }
}

/// The stories of these seeds, each with no hole at any tick and nothing missing at its end; the first of every eight
/// on two shard kinds (HR4). How many of them have holes where the gateways say that they keep a ground for ever.
fn stories(seeds: std::ops::Range<u64>) -> usize {
    let mut control = 0;
    for seed in seeds {
        for is_late in [false, true] {
            let with = Way {
                is_true: true,
                is_late,
            };
            let found = story(system_kind(), seed, with);
            let (holes, missing) = (found.holes, found.missing);
            let name = format!("[G-SHIP-STORY] seed {seed}, a late disk: {is_late}");
            assert_eq!((holes, missing), (0, 0), "{name}");
            let size = (found.log.len(), found.asked);
            assert!(size > (500, 0), "{name}: {size:?}");
            assert!(size.1 > 10_000, "{name}: {size:?}");
            if seed.is_multiple_of(8) {
                assert_eq!(found, story(planet_kind(), seed, with), "G-IDENTICAL");
            }
        }
        let blind = Way {
            is_true: false,
            is_late: false,
        };
        let blind = story(system_kind(), seed, blind);
        control += usize::from(blind.holes + blind.missing > 0);
    }
    control
}

/// ★ G-SHIP-STORY, and its control: where the gateways do not say for how long they keep a ground, some of the same
/// stories have holes, so a story can find one.
#[test]
fn g_ship_story_the_shards_memory_and_the_gateways_caches_agree() {
    let control = stories(0..12);
    assert!(control > 0, "[G-SHIP-STORY] the control finds no hole");
}

/// The same with three hundred stories.
#[test]
#[ignore = "a wide run: run it in a release build after a change of the ground's sender"]
fn g_ship_story_three_hundred_stories() {
    let control = stories(0..300);
    println!("[G-SHIP-STORY] without the gateways' word {control} of 300 stories have holes");
    assert!(control > 30, "[G-SHIP-STORY] the control: {control}");
}
