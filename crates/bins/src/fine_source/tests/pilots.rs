//! ★ A PLANET'S COMPUTER FEEDS MANY PILOTS (F8-17a, ruling PH83; the step 1 plan's §3.127): THE ACCEPTANCE READING. A whole
//! shard, armed as the shard program arms it: the node with every system of a realm, the game's own store, the threads
//! that read it, and the provider over the home planet's lattice. Pilots fly at 1 km/s, 300 m over the ground; the
//! pilots of one gateway have a valley each. The store is a file that the machine holds nothing of.
//!
//! It prints what a tick of that computer costs, and for how much of what the pilots see the ground came late. It is no
//! gate: a number of this machine. (Its middle ticks differ by up to a factor of two from day to day, because a thread that sleeps for most
//! of its time wakes on a slow clock. What comes late does not differ.)
//!
//! **Example.** A hundred and twenty pilots race over the home planet at once. Its computer steps the planet twenty times a
//! second, so a tick has 50 ms for all that lives there. This says how many of them the ground takes.

use super::climate::boots;
use super::readings::clone_of;
use super::*;
use crate::artifact_boot::{ArtifactBoot, SolveReason};
use crate::body_start::{arm_sources, holds_its_store};
use std::time::{Duration, Instant};
use vd_core::NodeId;
use vd_core::fence::Fence;
use vd_core::glam::DVec3;
use vd_core::ground_place::GroundTile;
use vd_core::pose::FrameRef;
use vd_core::store_stamp::{StoreRole, StoreStamp};
use vd_io_prod::store::{RedbStore, StoreTuning};
use vd_node::app::{NodeConfig, ShardNode, build_app};
use vd_sim::capability::NodeKind;
use vd_sim::io::mem::{MemHub, MemTransport};
use vd_sim::io::{Inbound, LifeDraw, MsgClass, Transport as _};
use vd_sim::runtime::ClockSample;
use vd_sim::stub::artifact_ship::ArtifactSource;
use vd_sim::stub::exterior::RealmStore;
use vd_sim::stub::{RealmAuthority, StubConfig, register_stub_shard};
use vd_terrain::fine::place::{PlaceName, PlaceRules};
use vd_terrain::par::Cores;
use vd_wire::session_flow::{ArtifactView, CopyStatement, GatewayToShard, ShardToGateway};

mod crowd;

/// How many pilots a gateway has here, each over a valley of their own.
const PILOTS: usize = 10;
/// How fast a pilot flies, how high over the ground, and for how long; and how long a login takes at most.
const SPEED_MPS: f64 = 1_000.0;
const HEIGHT_M: f64 = 300.0;
const FLIGHT_S: u64 = 20;
const LOGIN_S: u64 = 240;
/// The planet's computer and the orchestrator; the gateways come behind them.
const PLANET_NODE: NodeId = NodeId(3);
const ORCH: NodeId = NodeId(1);
const FIRST_GATEWAY: u64 = 100;
/// The universe's seed of the reading.
const SEED: u64 = 7;

/// ★ THE SKY OVER THE TEN VALLEYS: two rows of five, 160 km from each other and 200 km one behind the other, so no pilot
/// reads another one's 16 m ground. Where pilot `k` of a gateway is `s` seconds into the flight, and how they move.
fn flies(body: &BodyDefinition, k: usize, s: f64) -> (DVec3, DVec3) {
    let middle = DVec3::new(1.0, 0.13, 0.17).normalize();
    let (across, along) = middle.any_orthonormal_pair();
    let (column, row) = ((k % 5) as f64 - 2.0, (k / 5) as f64);
    let radius_m = body.radius_m() + 500.0 + HEIGHT_M;
    let on = row * 200_000.0 + SPEED_MPS * s;
    let up = (middle * radius_m + across * (column * 160_000.0) + along * on).normalize();
    let forward = (along - up * along.dot(up)).normalize();
    (up * radius_m, forward * SPEED_MPS)
}

/// The view of an eye that is there.
fn view_of(at: DVec3) -> ArtifactView {
    ArtifactView {
        dir: at.normalize().to_array(),
        radial_m: at.length(),
    }
}

/// ★ WHAT A SESSION SAYS OF ITS VIEWS: its own, and the views ahead of it by the gateway's own rule (four seconds of its
/// way in steps of the least reach, at most eight: `FineLead::STATED`; none for an eye that moves less than one step).
fn views_of(rules: &PlaceRules, (at, vel): (DVec3, DVec3)) -> Vec<ArtifactView> {
    let own = view_of(at);
    let ahead = vel * 4.0;
    let steps = rules
        .least_reach_m(own.radial_m)
        .map_or(0.0, |step_m| ahead.length() / step_m);
    let count = if steps < 1.0 {
        0
    } else {
        (steps.ceil() as usize).min(8)
    };
    let ahead = (1..=count).map(|i| view_of(at + ahead * (i as f64 / count as f64)));
    [own].into_iter().chain(ahead).collect()
}

/// A number that is as good as drawn, by its place.
fn draw(seed: u64) -> u64 {
    vd_core::rng::SplitMix64::new(seed).next_u64()
}

/// ★ A RECORD OF A REAL TILE'S SIZE: rolling ground whose every level says as much as the one before it, so each level
/// takes some eight bits a point, as the home planet's own tiles do.
pub(super) fn rough_record(level: FineLevel, seed: u64) -> Arc<[u8]> {
    rough_record_with(level, seed, 0)
}

/// [`rough_record`], whose ground is level within `flat` points of the tile's edges.
fn rough_record_with(level: FineLevel, seed: u64, flat: usize) -> Arc<[u8]> {
    let ts = 9u32;
    let side = |k: u32| 1usize << (ts - k);
    let mut finest = vec![2_000i32; side(0) * side(0)];
    for k in 0..=ts {
        let cells = side(k);
        let draws: Vec<i32> = (0..cells * cells)
            .map(|n| (draw(seed << 40 | u64::from(k) << 32 | n as u64) % 161) as i32 - 80)
            .collect();
        for (n, height) in finest.iter_mut().enumerate() {
            let (x, y) = (n % side(0), n / side(0));
            *height += draws[(y >> k) * cells + (x >> k)];
        }
    }
    for (n, height) in finest.iter_mut().enumerate() {
        let (x, y) = (n % side(0), n / side(0));
        if [x, y, side(0) - 1 - x, side(0) - 1 - y]
            .iter()
            .any(|away| *away < flat)
        {
            *height = 2_000;
        }
    }
    let mut heights = vec![finest];
    for k in 1..=level.mean_levels() {
        let (below, cells) = (&heights[k as usize - 1], side(k));
        let mean = |n: usize| {
            let (x, y) = (2 * (n % cells), 2 * (n / cells));
            let at = |dx: usize, dy: usize| below[(y + dy) * 2 * cells + x + dx];
            (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)).div_euclid(4)
        };
        heights.push((0..cells * cells).map(mean).collect());
    }
    let even =
        |value: i32| -> Vec<Vec<i32>> { heights.iter().map(|h| vec![value; h.len()]).collect() };
    let levels = WaterLevels {
        level: even(MISSING),
        wet: even(0),
        heights: heights.clone(),
    };
    let record = match level {
        FineLevel::L1 => {
            let fold = (WORDS_LO..=level.mean_levels()).map(|k| {
                let mut counts = [0u32; CLASSES];
                counts[0] = 1 << (2 * k);
                vec![counts; side(k) * side(k)]
            });
            encode_water_levels_runon(&levels, ts, &[], &fold.collect::<Vec<_>>())
        }
        FineLevel::L2 => encode_water_levels_rivers(&levels, ts, &[]),
    };
    record.expect("rolling ground codes").into()
}

/// The far words of such a tile: every cell of every plane has a word of its own.
fn rough_words(seed: u64) -> Vec<u8> {
    let mut row = vec![FAR_WORDS_FORM, FAR_WORDS_VERSION, WORDS_LO as u8, 4];
    for level in WORDS_LO..WORDS_LO + 4 {
        let side = 512usize >> level;
        let word = |n: usize| -> far_words::Word {
            let of = draw(seed << 32 | u64::from(level) << 24 | n as u64).to_le_bytes();
            std::array::from_fn(|plane| if plane < 2 { of[plane] % 32 } else { 0 })
        };
        let words: Vec<far_words::Word> = (0..side * side).map(word).collect();
        let block = far_words::encode_level(&words, &vec![true; side * side], side);
        let block = block.expect("the words code");
        row.extend_from_slice(&(block.len() as u32).to_le_bytes());
        row.extend_from_slice(&block);
    }
    row
}

/// A plants record of a megabyte: a third of what a closed forest has.
fn thick_plants() -> Vec<u8> {
    let mut record = 5u16.to_le_bytes().to_vec();
    for (kind, bytes) in [
        (PLANTS_PIECE, 600_000),
        (1, 60_000),
        (ROCKS_PIECE, 60_000),
        (2, 20_000),
        (0, 260_000),
    ] {
        let mut piece = vec![PLANTS_FORM];
        piece.extend_from_slice(&PLANTS_VERSION.to_le_bytes());
        piece.push(kind);
        piece.extend_from_slice(&512u16.to_le_bytes());
        piece.push(4);
        piece.extend((0..bytes).map(|n: usize| n as u8));
        record.extend_from_slice(&(piece.len() as u32).to_le_bytes());
        record.extend_from_slice(&piece);
    }
    record
}

/// The folder of the reading's stores. It goes with the reading, also where the reading fails.
struct Folder(std::path::PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The world of the reading: the planet, what its shard boots with, its places, and the folder of its stores.
struct Home {
    world: World,
    boot: ArtifactBoot,
    rules: PlaceRules,
    /// A provider that serves nobody: it says what a view sees, by the planet's own rule.
    asks: FineWork,
    folder: Folder,
}

fn stamp() -> StoreStamp {
    StoreStamp::new(StoreRole::RealmStore, 1, vd_core::EpochId(0), &[1.0])
}

impl Home {
    /// The planet, and a store with every record that the ten flights read.
    fn new() -> Home {
        let world = World::new(home_planet(), &[]);
        let boot = boots(&world, SEED, SolveReason::SeaWind);
        let work = provider(&world, false);
        let rules = work.rules.clone();
        let folder = std::env::temp_dir().join(format!("vd-pilots-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("a folder of its own");
        let folder = Folder(folder);
        // What a view reads, at each fifty metres of each flight: a place's cell is 128 m wide at the least.
        let mut names: BTreeSet<PlaceName> = BTreeSet::new();
        let steps = 0..=20 * (FLIGHT_S + 2);
        for (k, step) in (0..PILOTS).flat_map(|k| steps.clone().map(move |step| (k, step))) {
            for view in views_of(&rules, flies(&world.body, k, step as f64 / 20.0)) {
                let read = rules.fine(view.dir, view.radial_m, None);
                names.extend(rules.plants(view.dir, view.radial_m, &read));
                names.extend(read);
            }
        }
        let mut tiles: BTreeMap<GroundTile, (u8, bool)> = BTreeMap::new();
        for name in names {
            for (face, tx, ty) in rules.tiles(name) {
                let (need, has_plants) = tiles
                    .entry((name.level, face, tx, ty))
                    .or_insert((u8::MAX, false));
                *need = (*need).min(name.read_at());
                *has_plants |= name.takes_plants();
            }
        }
        // Eight tiles of each level, the ground of all of them.
        let grounds = [FineLevel::L1, FineLevel::L2].map(|level| {
            let of = |n: u64| rough_record(level, n);
            (0..8).map(of).collect::<Vec<_>>()
        });
        let words: Vec<Vec<u8>> = (0..8).map(rough_words).collect();
        let plants = thick_plants();
        let top = FineLevel::L1.mean_levels() + 1;
        let copies = grounds[0]
            .iter()
            .map(|whole| water_range_record(whole, FAR_FIRST_LEVEL, top));
        let copies: Vec<Vec<u8>> = copies.map(|far| far.expect("the copies cut")).collect();
        println!(
            "[PILOTS] a 16 m tile {} KB, a 128 m tile {} KB, its far copies {} KB, its far words {} KB, plants {} KB",
            grounds[1][0].len() >> 10,
            grounds[0][0].len() >> 10,
            copies[0].len() >> 10,
            words[0].len() >> 10,
            plants.len() >> 10
        );
        let path = folder.0.join("ground.redb");
        let (mut store, _durable) =
            RedbStore::open(path, StoreTuning::default(), stamp()).expect("a new store");
        let mut written = [(0usize, 0usize); 4];
        let mut put = |slot: usize, store: &mut RedbStore, at: &FineAt, record: &[u8]| {
            write_fine_record(store, at, record);
            written[slot].0 += 1;
            written[slot].1 += record.len();
        };
        for (n, (tile, (need, has_plants))) in tiles.iter().enumerate() {
            let key = key_of(*tile).expect("a fine tile");
            let of = n % 8;
            if key.0 == FineLevel::L2 {
                put(0, &mut store, &work.at(key, true), &grounds[1][of]);
            } else {
                if u32::from(*need) < FAR_FIRST_LEVEL {
                    put(1, &mut store, &work.at(key, true), &grounds[0][of]);
                }
                put(2, &mut store, &work.far_at(key), &copies[of]);
                put(2, &mut store, &work.words_at(key), &words[of]);
            }
            if *has_plants {
                put(3, &mut store, &work.plants_at(key.1), &plants);
            }
            if n % 32 == 31 {
                store.commit();
            }
        }
        store.commit();
        store.flush();
        drop(store);
        println!(
            "[PILOTS] the store: (records, MB) of the 16 m ground, the 128 m ground, the far ground, the plants: {:?}",
            written.map(|(records, bytes)| (records, bytes >> 20))
        );
        Home {
            world,
            boot,
            rules,
            asks: work,
            folder,
        }
    }

    /// The store as a file that the machine holds nothing of.
    fn cold_store(&self, name: &str) -> RedbStore {
        let file = self.folder.0.join(format!("{name}.redb"));
        let mut clone = std::process::Command::new("cp");
        let is_there = clone_of(clone.arg("-c"), &self.folder.0.join("ground.redb"), &file);
        assert!(is_there, "the disk clones a file");
        let opened = RedbStore::open(&file, StoreTuning::default(), stamp());
        // (The file goes when the last one that has it open closes it.)
        std::fs::remove_file(&file).expect("its own file goes");
        opened.expect("it opens").0
    }
}

/// One gateway: what its pilots said last, and what came.
struct Gateway {
    wire: MemTransport,
    stated_at: Option<u64>,
    said: Vec<Vec<(PlaceId, u8)>>,
    has: BTreeMap<GroundTile, u8>,
    plants: BTreeSet<GroundTile>,
}

/// How long this thread itself worked so far: no wait is in it, and no other thread's time.
fn worked() -> Duration {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid out pointer to a timespec on this stack.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

/// What a tick was: how long the shard took by the wall's clock, and how long its thread worked; how many bytes came, how many tiles were looked for that a pilot saw half a second
/// ago, and how many of them lack still.
#[derive(Clone, Copy, Default)]
struct Took {
    tick: Duration,
    work: Duration,
    bytes: usize,
    looks: usize,
    late: usize,
}

struct Game<'a> {
    home: &'a Home,
    hz: u64,
    hub: MemHub,
    node: ShardNode<MemTransport>,
    orch: MemTransport,
    gateways: Vec<Gateway>,
    digest: [u64; 2],
    now: u64,
    lists: BTreeMap<PlaceId, Arc<Place>>,
}

impl<'a> Game<'a> {
    /// The planet's computer has started, and each gateway has its ten pilots; `reads_beside` is whether the ground's own
    /// threads read the disk.
    fn new(home: &'a Home, name: &str, hz: u64, gateways: usize, reads_beside: bool) -> Game<'a> {
        let hub = MemHub::new();
        let config = NodeConfig {
            node_id: PLANET_NODE,
            kind: NodeKind::StubShard,
        };
        let mut node = build_app(config, hub.register(PLANET_NODE, 1 << 20));
        let (world, schedule) = node.parts_mut();
        let config = StubConfig {
            realm: REALM,
            own_coord: StubConfig::root_coord(REALM),
            held_realms: StubConfig::single_realm(REALM),
            frame: FrameRef::PlanetCentered { planet_seed: SEED },
            tick_dt_s: 1.0 / hz as f64,
            realm_recheck_interval: hz / 2,
            sea_mm: Some(0),
            ..vd_tests::stub_config()
        };
        register_stub_shard(world, schedule, config, LifeDraw(1));
        let store = home.cold_store(name);
        if reads_beside {
            holds_its_store(world, store);
        } else {
            world.insert_resource(RealmStore(Some(Box::new(store))));
        }
        let (body, boot) = (&home.world.body, &home.boot);
        // (Two workers, as a computer has some: they walk over the planet's lakes. No tile is solved, because the body's climate
        // never lands here.)
        arm_sources(world, REALM, SEED, body, boot, Cores(2), &mut None);
        world.insert_resource(RealmAuthority(Some(Fence(1))));
        world.resource_mut::<ClockSample>().synced = true;
        let source = world.resource::<ArtifactSource>().0.as_ref();
        let digest = source.expect("the artifact's own ship").digest();
        world.resource_mut::<StubConfig>().artifact = Some(digest);
        let gateway = |n: usize| Gateway {
            wire: hub.register(NodeId(FIRST_GATEWAY + n as u64), 1 << 20),
            stated_at: None,
            said: vec![Vec::new(); PILOTS],
            has: BTreeMap::new(),
            plants: BTreeSet::new(),
        };
        Game {
            gateways: (0..gateways).map(gateway).collect(),
            orch: hub.register(ORCH, 1 << 20),
            home,
            hz,
            hub,
            node,
            digest,
            now: 0,
            lists: BTreeMap::new(),
        }
    }

    /// One tick, `flown_s` seconds into the flight.
    fn tick(&mut self, flown_s: f64) -> Took {
        self.now += 1;
        let (now, beat) = (self.now, self.hz / 2);
        let mut took = Took::default();
        let Game { home, lists, .. } = self;
        for (n, gateway) in self.gateways.iter_mut().enumerate() {
            let mut views = Vec::new();
            for k in 0..PILOTS {
                // Each pilot has a tick of their own in a beat.
                if !(now + (n * PILOTS + k) as u64).is_multiple_of(beat) {
                    continue;
                }
                for (id, need) in &gateway.said[k] {
                    let has =
                        |tile: &&GroundTile| gateway.has.get(tile).is_some_and(|has| has <= need);
                    let place = lists
                        .entry(*id)
                        .or_insert_with(|| Arc::new(home.asks.place(*id)));
                    took.looks += place.tiles.len();
                    took.late += place.tiles.iter().filter(|tile| !has(tile)).count();
                }
                let now = views_of(&home.rules, flies(&home.world.body, k, flown_s));
                gateway.said[k] = home.asks.places(&now[0]).ground;
                views.extend(now);
            }
            if views.is_empty() {
                continue;
            }
            let stated = ArtifactView::nobody(CopyStatement {
                at: vd_core::TickId(now),
                kept: 6 * (2 * beat + 1),
                copy: 1 + n as u64,
            });
            let is_old = gateway.stated_at.is_none_or(|at| now - at > beat);
            gateway.stated_at = Some(now);
            for view in is_old
                .then_some(stated)
                .into_iter()
                .chain(views)
                .chain([stated])
            {
                let want = GatewayToShard::ArtifactWant {
                    realm: REALM,
                    digest: self.digest,
                    view: Some(view),
                };
                let bytes = postcard::to_allocvec(&want).expect("it encodes");
                let sent = gateway
                    .wire
                    .send(PLANET_NODE, MsgClass::Control, bytes.into());
                sent.expect("the hub takes it");
            }
        }
        self.hub.pump();
        self.node
            .world_mut()
            .resource_mut::<ClockSample>()
            .universe_tick
            .0 += 1;
        let (begins, work) = (Instant::now(), worked());
        self.node.step_tick();
        (took.tick, took.work) = (begins.elapsed(), worked() - work);
        self.hub.pump();
        self.orch.drain_inbound();
        for gateway in &mut self.gateways {
            for inbound in gateway.wire.drain_inbound() {
                let Inbound::Wire { bytes, .. } = inbound else {
                    continue;
                };
                let Ok(ShardToGateway::BulkFor { bytes, .. }) = postcard::from_bytes(&bytes) else {
                    continue;
                };
                took.bytes += bytes.len();
                match postcard::from_bytes::<BulkMsg>(&bytes).expect("a part of the ground") {
                    // (A part of a tile's level: the record's second byte is the level that it begins at.)
                    BulkMsg::FineTilePart {
                        level,
                        face,
                        tx,
                        ty,
                        part: 0,
                        bytes,
                        ..
                    } => {
                        let has = gateway.has.entry((level, face, tx, ty)).or_insert(u8::MAX);
                        *has = (*has).min(bytes[1]);
                    }
                    BulkMsg::PlantsPart { face, tx, ty, .. } => {
                        gateway.plants.insert((FineLevel::L2.id(), face, tx, ty));
                    }
                    _ => {}
                }
            }
        }
        took
    }

    /// ★ The pilots hover until all of them have all of their ground: for a second nothing lacked that a pilot saw half a second ago, and nothing came. (It ended where nothing came for
    /// two hundred ticks of two milliseconds, and so it hid that some pilots waited for ground that nobody asked for.)
    fn logs_in(&mut self) -> Vec<Took> {
        let (mut took, mut still) = (Vec::new(), 0);
        let begins = Instant::now();
        while (still < self.hz) & (took.len() < (LOGIN_S * self.hz) as usize) {
            self.waits_for(begins, took.len());
            let tick = self.tick(0.0);
            let is_still = (tick.bytes == 0) & (tick.late == 0);
            still = if is_still { still + 1 } else { 0 };
            took.push(tick);
        }
        assert!(still > 0, "some ground never came");
        took.truncate(took.len() - still as usize);
        took
    }

    /// They fly.
    fn flies(&mut self) -> Vec<Took> {
        let begins = Instant::now();
        let ticks = 0..(FLIGHT_S * self.hz) as usize;
        let took = ticks.map(|n| {
            self.waits_for(begins, n);
            self.tick(n as f64 / self.hz as f64)
        });
        took.collect()
    }

    /// Until the wall's clock says that the tick `n` is due. ★ The thread turns round and does not sleep: this machine moves a thread that sleeps as a rule to its slow cores, and there a
    /// tick took two to three times as long (RUN: 5.5 ms in one run and 1.9 in another, the same text).
    fn waits_for(&self, begins: Instant, n: usize) {
        let due = begins + Duration::from_secs_f64(n as f64 / self.hz as f64);
        while Instant::now() < due {
            std::hint::spin_loop();
        }
    }
}

/// For how long the most ticks in a row brought nothing while some ground lacked, seconds of the game.
fn longest_wait_s(took: &[Took], hz: u64) -> f64 {
    let mut longest = 0;
    let mut now = 0;
    for tick in took {
        now = if tick.bytes == 0 { now + 1 } else { 0 };
        longest = longest.max(now);
    }
    f64::from(longest) / hz as f64
}

/// The ticks of a run in one line: the middle one, one in ten, one in a hundred and the longest, milliseconds; what came in a
/// second of the game, and of a thousand tiles that a pilot saw half a second ago how many lacked.
fn line(took: &[Took], hz: u64) -> String {
    let mut ticks: Vec<f64> = took.iter().map(|t| t.tick.as_secs_f64() * 1e3).collect();
    ticks.sort_by(f64::total_cmp);
    let of = |share: usize| ticks[(ticks.len() - 1) * share / 100];
    let bytes: usize = took.iter().map(|t| t.bytes).sum();
    let seconds = took.len() as f64 / hz as f64;
    let late: usize = took.iter().map(|t| t.late).sum();
    let looks: usize = took.iter().map(|t| t.looks).sum();
    let late = 1e3 * late as f64 / looks.max(1) as f64;
    let mut longest: Vec<(usize, Duration)> = took.iter().map(|t| t.tick).enumerate().collect();
    longest.sort_by_key(|(_, tick)| std::cmp::Reverse(*tick));
    let longest = longest
        .iter()
        .take(4)
        .map(|(n, tick)| format!("{:.1} in tick {}", tick.as_secs_f64() * 1e3, n + 1));
    format!(
        "{:.2} ms, one in ten {:.2}, one in a hundred {:.2}, the longest {}; {:.1} MB a second over {seconds:.0} s; late \
         {late:.2} of a thousand",
        of(50),
        of(90),
        of(99),
        longest.collect::<Vec<_>>().join(", "),
        bytes as f64 / 1e6 / seconds
    )
}

/// ★ THE ACCEPTANCE READING OF F8-17a. `VD_PILOTS="160 20 1"` runs one case alone: the pilots, the ticks a second, and
/// whether the ground's threads read the disk (0: the tick reads it itself, as before).
#[test]
#[ignore = "a timing reading with a store of some gigabytes: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_a_planets_computer_feeds_many_pilots() {
    let home = Home::new();
    let all = [
        [40, 20, 1],
        [80, 20, 1],
        [120, 20, 1],
        [160, 20, 1],
        [40, 50, 1],
        [80, 50, 1],
        [120, 50, 1],
    ];
    let one = std::env::var("VD_PILOTS").ok().map(|wanted| {
        let mut numbers = wanted.split(' ').map(|n| n.parse().expect("three numbers"));
        std::array::from_fn(|_| numbers.next().expect("three numbers"))
    });
    for [pilots, hz, beside] in one.map_or(all.to_vec(), |one| vec![one]) {
        let name = format!("{pilots}-{hz}-{beside}");
        let mut game = Game::new(
            &home,
            &name,
            hz,
            (pilots as usize).div_ceil(PILOTS),
            beside == 1,
        );
        let came = game.logs_in();
        let flew = game.flies();
        println!(
            "[PILOTS] {pilots} pilots, {hz} ticks a second, {}:",
            if beside == 1 {
                "threads read the disk"
            } else {
                "the tick reads the disk"
            }
        );
        println!(
            "   all log in at once: {}; the longest wait {:.2} s",
            line(&came, hz),
            longest_wait_s(&came, hz)
        );
        println!("   20 s of flight:     {}", line(&flew, hz));
        let seconds = flew.chunks(hz as usize).map(|ticks| {
            let bytes: usize = ticks.iter().map(|t| t.bytes).sum();
            let late: usize = ticks.iter().map(|t| t.late).sum();
            format!("{:.0} MB {late}", bytes as f64 / 1e6)
        });
        println!(
            "   each second, what came and what was late: {}",
            seconds.collect::<Vec<_>>().join(", ")
        );
    }
}
