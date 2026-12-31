//! The provider's own tests (F8-15d, ruling PH83; the step 1 plan's §3.122).
//!
//! ★ THE RIG ([`Rig`]): the provider's real tick over a small world, with workers that the test plays. The test takes
//! the jobs as the tick hands them out and answers them when it likes, so no test waits for a solve (a 128 m tile is
//! about five seconds of a core). What a played worker makes carries its CONTENT: a number worked out from everything
//! that the job was given, so a test can say what each record must hold.
//!
//! **Example.** The content of a 16 m tile's raw solve is a digest of its name and of the contents of the nine 128 m
//! tiles in the book that its job was given. A solve that began before a lake drained gives another number than the
//! truth, and the record that holds it is found.
//!
//! ★ THE DISK IS PLAYED TOO, where a test wants one ([`Rig::plays_the_disk`]; F8-17a, §3.127): it takes the shelf's
//! questions by the game's own turns, reads what the store shows at that moment, and tells each answer when the test
//! likes. Without one the tick reads the store itself.

use super::*;
use std::sync::OnceLock;
use vd_core::ground_place::GroundTile;
use vd_io_prod::store::StoreError;
use vd_sim::stub::built_store::{
    FINE_PART_BYTES, fine_tile_prefix, fine_word_range, read_fine_record, write_fine_record,
};
use vd_sim::stub::fine_ship::{Cargo, GroundWork, Kind, Opened, RecordName, Stored, Unread};
use vd_terrain::artifact::{ARTIFACT_VERSION, DRY_M, ROW_BYTES, Row, coast_bytes, pyramid_levels};
use vd_terrain::body::BodyFacts;
use vd_terrain::fine::far::{SolvedTiles, encode_far_ground};
use vd_terrain::fine::river_list::{self, ListLink, ListPoint};
use vd_terrain::fine::runon::CLASSES;
use vd_terrain::fine::stitch::MISSING;
use vd_terrain::fine::tile::{
    decode_river_list, encode_water_levels_rivers, encode_water_levels_runon,
};
use vd_terrain::home::{
    HOME_MOON_BULK_DENSITY_KGM3, HOME_MOON_GRAVITY_MM_S2, home_planet, home_solve_words,
};
use vd_terrain::macro_lattice::NO_NODE;
use vd_terrain::plants::far_words::{self, FAR_WORDS_FORM, FAR_WORDS_VERSION, WORDS_LO};
use vd_terrain::plants::record::{PLANTS_FORM, PLANTS_PIECE, PLANTS_VERSION, ROCKS_PIECE};
use vd_tests::ground_rig::even_climate as climate;

mod banks;
mod bodies;
mod cells;
mod clear;
mod climate;
mod gates;
mod joined;
mod parked;
mod pilots;
mod readings;
mod reads;
mod story;

/// The planet of the tests: the one that the scenario rigs build, for [`joined`].
const REALM: RealmId = vd_tests::rigs::PLANET;

/// A lake of a test's world: its nodes, and the level of its water (whole metres; its floor stands at 100 m).
type Lake = (BTreeSet<u32>, i16);

/// ★ A WORLD WITH NO SOLVE: every node of `body`'s lattice stands 500 m over the ladder's radius, the sea at nought,
/// and `lakes` in it.
fn world_of(body: BodyDefinition, lakes: &[Lake]) -> Arc<Artifact> {
    let lattice = body.macro_lattice().expect("a body with a lattice");
    let nodes = |level: u32| -> usize {
        let edge = (lattice.edge >> level) as usize;
        6 * edge * edge
    };
    let mut land = Row::from_bytes([0u8; ROW_BYTES]);
    land.z_m = 500;
    land.water_m = DRY_M;
    let mut rows = vec![land; nodes(0)];
    for (lake, water_m) in lakes {
        for node in lake {
            let row = &mut rows[*node as usize];
            row.z_m = 100;
            row.water_m = *water_m;
        }
    }
    let levels = pyramid_levels(&lattice);
    Arc::new(Artifact {
        edge: lattice.edge,
        version: ARTIFACT_VERSION,
        sea_m: 0,
        rows,
        pyramid: (1..=levels).map(|k| vec![500; nodes(k)]).collect(),
        pyramid_water: (1..=levels).map(|k| vec![DRY_M; nodes(k)]).collect(),
        coast: vec![0; coast_bytes(nodes(0))],
        lakes: Vec::new(),
        structure: Vec::new(),
    })
}

/// A body whose faces hold `edge` nodes a side (a node is about 8 km, as everywhere): 32 give a body of 167 km with 96
/// tiles of the 128 m level and 6 144 of the 16 m one.
fn small_body(edge: u32) -> BodyDefinition {
    let radius_m = f64::from(edge) * 8_192.0 * std::f64::consts::FRAC_2_PI;
    let facts = BodyFacts::new(HOME_MOON_GRAVITY_MM_S2, HOME_MOON_BULK_DENSITY_KGM3);
    let body = BodyDefinition::from_seed(7, radius_m, facts).expect("a body on the ladder");
    let lattice = body.macro_lattice().expect("a lattice");
    assert_eq!(lattice.edge, edge);
    body
}

/// The nodes within `rings` steps of `node`, across the faces' edges.
fn nodes_round(lattice: &MacroLattice, node: u32, rings: u32) -> BTreeSet<u32> {
    let mut all = BTreeSet::from([node]);
    for _ in 0..rings {
        let near: Vec<u32> = all.iter().flat_map(|n| lattice.neighbours(*n)).collect();
        all.extend(near.into_iter().filter(|n| *n != NO_NODE));
    }
    all
}

/// ★ WHAT A MADE THING HOLDS: a number of thirty bits.
type Content = i32;

/// A content worked out from numbers.
fn content_of(numbers: &[i64]) -> Content {
    let bytes: Vec<u8> = numbers.iter().flat_map(|n| n.to_le_bytes()).collect();
    let digest = vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, &bytes);
    ((digest ^ (digest >> 30)) & 0x3FFF_FFFF) as i32
}

/// A tile's name as numbers.
fn numbers_of(level: FineLevel, tile: TileKey) -> [i64; 4] {
    [
        i64::from(level.id()),
        i64::from(tile.face.index()),
        i64::from(tile.tx),
        i64::from(tile.ty),
    ]
}

/// ★ A 128 m TILE'S RAW SOLVE: its name, and each lake that stands lower than its 8 km word with its level.
fn solved(tile: TileKey, levels: &BTreeMap<u32, i32>) -> Content {
    let mut numbers = numbers_of(FineLevel::L1, tile).to_vec();
    let lakes = levels.iter();
    numbers.extend(lakes.flat_map(|(lake, level)| [i64::from(*lake), i64::from(*level)]));
    content_of(&numbers)
}

/// ★ A THING MADE FROM TILES: what it is, its tile's name, and the name and the content of each tile that it was made
/// from.
fn joined(what: i64, (level, tile): LKey, from: &[(TileKey, Content)]) -> Content {
    let mut numbers = vec![what];
    numbers.extend(numbers_of(level, tile));
    for (tile, content) in from {
        numbers.extend(numbers_of(level, *tile));
        numbers.push(i64::from(*content));
    }
    content_of(&numbers)
}

/// The three things that are made from tiles, as numbers: a 16 m raw solve, a finished tile, a plants record.
const RAW: i64 = 1;
const FINISHED: i64 = 2;
const PLANTS: i64 = 3;

/// The river link that carries a content through a finished record and through a book: its low fifteen bits as the
/// level of the bed and its high ones as the width (the generator codes no number of more than 24 bits).
fn link_of(content: Content) -> ListLink {
    let point = |i: i32| ListPoint {
        face: 0,
        i,
        j: 0,
        k: 0,
    };
    ListLink {
        from: point(0),
        to: point(1),
        width: content >> 15,
        depth: 0,
        thalweg_cm: content & 0x7FFF,
        stage: 0,
        speed: 0,
        d50: 0,
        state: 0,
    }
}

/// The content that a list of links carries.
fn carried(links: &[ListLink]) -> Option<Content> {
    links
        .first()
        .map(|link| (link.width << 15) | link.thalweg_cm)
}

/// How many heights the played tiles choose from. A tile's far copies hold no rivers, so the height alone shows whose
/// copies they are.
const HEIGHTS: i32 = 16;

/// A finished tile of one height, as the generator codes it, without its river list.
struct Template {
    record: Vec<u8>,
    levels: WaterLevels,
}

/// What this process made once, by its key.
type Made<K, V> = OnceLock<Mutex<BTreeMap<K, Arc<V>>>>;

/// The template of a level at a height, coded once in this process.
fn template(level: FineLevel, height: i32) -> Arc<Template> {
    static MADE: Made<(u8, i32), Template> = OnceLock::new();
    let made = MADE.get_or_init(Mutex::default);
    let mut made = made.lock().expect("no test died here");
    let entry = made.entry((level.id(), height));
    Arc::clone(entry.or_insert_with(|| {
        let ts = 9;
        let cells = |k: u32| (1usize << (ts - k)) * (1usize << (ts - k));
        let planes = |value: i32| -> Vec<Vec<i32>> {
            let all = 0..=level.mean_levels();
            all.map(|k| vec![value; cells(k)]).collect()
        };
        let levels = WaterLevels {
            heights: planes(2_000 + 4 * height),
            level: planes(MISSING),
            wet: planes(0),
        };
        let link = [link_of(0)];
        let mut record = match level {
            FineLevel::L1 => {
                // (Every finest cell in the first run-on class.)
                let fold = (2..=level.mean_levels()).map(|k| {
                    let mut counts = [0u32; CLASSES];
                    counts[0] = 1 << (2 * k);
                    vec![counts; cells(k)]
                });
                let fold: Vec<Vec<[u32; CLASSES]>> = fold.collect();
                encode_water_levels_runon(&levels, ts, &link, &fold)
            }
            FineLevel::L2 => encode_water_levels_rivers(&levels, ts, &link),
        }
        .expect("even ground codes");
        let list = river_list::encode(&link).expect("one link codes");
        record.truncate(record.len() - 4 - list.len());
        Arc::new(Template { record, levels })
    }))
}

thread_local! {
    /// How many links more the river list of each finished tile has that this test's workers make: with thirty thousand of them a record is as long as one of the game.
    static MORE_LINKS: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

/// ★ A FINISHED TILE'S RECORD that holds `content`.
fn finished_record(level: FineLevel, content: Content) -> Arc<[u8]> {
    static MADE: Made<(u8, Content, i32), Vec<u8>> = OnceLock::new();
    let more = MORE_LINKS.get();
    let whole = || {
        let links: Vec<ListLink> = std::iter::once(link_of(content))
            .chain(some_links(more))
            .collect();
        let mut record = template(level, content % HEIGHTS).record.clone();
        let list = river_list::encode(&links).expect("the links code");
        record.extend_from_slice(&(list.len() as u32).to_le_bytes());
        record.extend_from_slice(&list);
        record
    };
    if more == 0 {
        return whole().into();
    }
    // (A long one is coded once in this process.)
    let mut made = MADE
        .get_or_init(Mutex::default)
        .lock()
        .expect("no test died");
    let entry = made.entry((level.id(), content, more));
    let record = entry.or_insert_with(|| Arc::new(whole()));
    record.as_slice().into()
}

/// So many links with rough numbers, so that their list codes to about three bytes for each.
fn some_links(count: i32) -> impl Iterator<Item = ListLink> {
    let mut rng = vd_core::rng::SplitMix64::new(9);
    (0..count).map(move |n| {
        let mut some = || rng.range_u64(0, 1 << 14) as i32;
        let from = ListPoint {
            face: 0,
            i: 100 + 4 * (n / 500),
            j: n % 500,
            k: 0,
        };
        let to = ListPoint {
            i: from.i + 1,
            ..from
        };
        ListLink {
            from,
            to,
            width: some(),
            depth: some(),
            thalweg_cm: some(),
            stage: some(),
            speed: some(),
            d50: some(),
            state: 0,
        }
    })
}

/// The far copies of such a tile.
fn far_record(content: Content) -> Vec<u8> {
    let whole = finished_record(FineLevel::L1, content);
    let top = FineLevel::L1.mean_levels() + 1;
    water_range_record(&whole, FAR_FIRST_LEVEL, top).expect("the copies cut")
}

/// The far words of a level with one number everywhere, coded once in this process: every cell's trees have that share.
fn words_block(level: u32, share: u8) -> Arc<Vec<u8>> {
    static MADE: Made<(u32, u8), Vec<u8>> = OnceLock::new();
    let mut made = MADE
        .get_or_init(Mutex::default)
        .lock()
        .expect("no test died");
    let entry = made.entry((level, share));
    Arc::clone(entry.or_insert_with(|| {
        let side = 512usize >> level;
        let mut word: far_words::Word = [0; far_words::PLANES];
        word[far_words::TREES] = share;
        let words = vec![word; side * side];
        let block = far_words::encode_level(&words, &vec![true; side * side], side);
        Arc::new(block.expect("even words code"))
    }))
}

/// ★ THE ROW OF A 128 m TILE'S FAR WORDS that holds `content`: a byte of it on each of the four far levels.
fn words_record(content: Content) -> Vec<u8> {
    let mut row = vec![FAR_WORDS_FORM, FAR_WORDS_VERSION, WORDS_LO as u8, 4];
    for (level, share) in (WORDS_LO..).zip(content.to_le_bytes()) {
        let block = words_block(level, share);
        row.extend_from_slice(&(block.len() as u32).to_le_bytes());
        row.extend_from_slice(&block);
    }
    row
}

/// ★ A RAW SOLVE'S RECORD that holds `content`: one, two or three part rows of it.
fn raw_record(content: Content) -> Vec<u8> {
    let times = 1 + (content as usize % 3) * 9_000;
    content.to_le_bytes().repeat(times)
}

/// The content of a raw record; `None` where it is none.
fn raw_content(record: &[u8]) -> Option<Content> {
    let content = i32::from_le_bytes(record.get(..4)?.try_into().ok()?);
    (raw_record(content) == record).then_some(content)
}

/// A raw tile that holds `content`: its rasters are empty, because the played workers read none.
fn raw_tile(content: Content) -> Arc<RawTile> {
    let nothing = || Field {
        gx0: 0,
        gy0: 0,
        w: 0,
        h: 0,
        v: Vec::new(),
    };
    Arc::new(RawTile {
        planes: [nothing(), nothing(), nothing()],
        links: vec![link_of(content)],
    })
}

/// ★ A PLANTS RECORD that holds `content`, as the generator lays one out: its pieces in no order that anybody may rely
/// on, one of them longer than a part for one content in two.
fn plants_record(content: Content) -> Vec<u8> {
    let long = 20 + (content as usize % 2) * 9_000;
    let pieces = [
        (PLANTS_PIECE, long),
        (1, 5),
        (ROCKS_PIECE, 0),
        (2, 3),
        (0, 40),
    ];
    let mut record = (pieces.len() as u16).to_le_bytes().to_vec();
    for (kind, times) in pieces {
        let mut piece = vec![PLANTS_FORM];
        piece.extend_from_slice(&PLANTS_VERSION.to_le_bytes());
        piece.push(kind);
        piece.extend_from_slice(&512u16.to_le_bytes());
        piece.push(4);
        piece.extend(content.to_le_bytes().repeat(times));
        record.extend_from_slice(&(piece.len() as u32).to_le_bytes());
        record.extend(piece);
    }
    record
}

/// ★ THE PLAYED WORLD'S LAKES: where they are (read once by the generator's own rules), and how low each of them passes
/// in each tile, by a seed: the lower the other lakes round there stand, the lower it passes.
struct Laws {
    seed: u64,
    /// The lakes of each 128 m tile's domain, each lake's tiles and its 8 km level, and each tile's nodes under a lake
    /// or beside one.
    domains: BTreeMap<TileKey, BTreeSet<u32>>,
    tiles: BTreeMap<u32, BTreeSet<TileKey>>,
    words: BTreeMap<u32, i32>,
    shores: BTreeMap<TileKey, Vec<u32>>,
}

/// The deepest that a played lake falls under its 8 km level, quarter metres, and the step that it falls by.
const DEEPEST_Q: i32 = 160;
const STEP_Q: i32 = 8;

impl Laws {
    fn of(world: &World, seed: u64) -> Laws {
        let lattice = world.body.macro_lattice().expect("a lattice");
        let none = BTreeMap::new();
        let waters = Waters::new(&lattice, &world.artifact, &none);
        let mut laws = Laws {
            seed,
            domains: BTreeMap::new(),
            tiles: BTreeMap::new(),
            words: BTreeMap::new(),
            shores: BTreeMap::new(),
        };
        for tile in world.base_tiles() {
            laws.domains.insert(tile, waters.domain_lakes(tile));
        }
        for lake in laws.domains.values().flatten().copied() {
            laws.tiles.insert(lake, waters.lake_tiles(lake));
            laws.words.insert(lake, waters.lake_level_q(lake));
        }
        let nodes = 0..world.artifact.rows.len() as u32;
        for node in nodes.filter(|node| waters.under_lake(*node)) {
            for near in nodes_round(&lattice, node, 1) {
                let (face, i, j) = lattice.split(near);
                let tile = TileKey {
                    face,
                    tx: i >> 3,
                    ty: j >> 3,
                };
                laws.shores.entry(tile).or_default().push(near);
            }
        }
        for shore in laws.shores.values_mut() {
            shore.sort_unstable();
            shore.dedup();
        }
        laws
    }

    /// A draw of the seed for a lake in a tile, and for another lake that moves it.
    fn draw(&self, tile: TileKey, lakes: (u32, u32)) -> i32 {
        let mut numbers = vec![self.seed as i64, i64::from(lakes.0), i64::from(lakes.1)];
        numbers.extend(numbers_of(FineLevel::L1, tile));
        content_of(&numbers)
    }

    /// ★ WHERE A LAKE PASSES IN A TILE while the lakes stand at `levels` (each one that is not named at its 8 km
    /// level): quarter metres; its 8 km level where the tile holds it.
    fn pass(&self, tile: TileKey, lake: u32, levels: &BTreeMap<u32, i32>) -> i32 {
        let word = self.words[&lake];
        let draw = self.draw(tile, (lake, lake));
        let base = if draw % 10 < 6 {
            0
        } else {
            STEP_Q * (1 + (draw >> 8) % 4)
        };
        let moved = self.domains[&tile].iter().map(|other| {
            let level = levels.get(other).copied();
            let fallen = self.words[other] - level.unwrap_or(self.words[other]);
            let moves = self.draw(tile, (lake, *other)) >> 16 & 1 == 0;
            if moves { fallen / 2 } else { 0 }
        });
        let fallen = base + moved.sum::<i32>();
        word - (fallen / STEP_Q * STEP_Q).min(DEEPEST_Q)
    }

    /// Every lake's pass in a tile's raster, as a solve states them: a lake that the tile holds is stated at its level
    /// or not at all.
    fn passes(&self, tile: TileKey, levels: &BTreeMap<u32, i32>) -> Vec<(u32, i32)> {
        let here = self.tiles.iter().filter(|(_, tiles)| tiles.contains(&tile));
        let passes = here.map(|(lake, _)| (*lake, self.pass(tile, *lake, levels)));
        let is_said = |&(lake, pass): &(u32, i32)| {
            (pass < self.words[&lake]) | (self.draw(tile, (lake, lake)) & 1 == 0)
        };
        passes.filter(is_said).collect()
    }
}

/// A test's world: its body, its artifact and the lakes' laws.
struct World {
    body: BodyDefinition,
    artifact: Arc<Artifact>,
}

impl World {
    fn new(body: BodyDefinition, lakes: &[Lake]) -> World {
        World {
            body,
            artifact: world_of(body, lakes),
        }
    }

    /// Every tile of the 128 m level.
    fn base_tiles(&self) -> Vec<TileKey> {
        self.tiles(FineLevel::L1)
    }

    /// Every tile of a level.
    fn tiles(&self, level: FineLevel) -> Vec<TileKey> {
        let edge = self.artifact.edge as i32 >> level.tile_nodes_shift();
        let faces = (0..6).filter_map(Face::from_index);
        let tiles = faces.flat_map(|face| {
            let rows = (0..edge).flat_map(move |ty| (0..edge).map(move |tx| (tx, ty)));
            rows.map(move |(tx, ty)| TileKey { face, tx, ty })
        });
        tiles.collect()
    }
}

/// ★ A STORE THAT IS AS LATE AS THE REAL ONE MAY BE: what a commit wrote shows after the next commit, which waits for
/// it.
#[derive(Default)]
struct LateStore {
    shown: BTreeMap<Vec<u8>, Bytes>,
    flying: BTreeMap<Vec<u8>, Option<Bytes>>,
    staged: BTreeMap<Vec<u8>, Option<Bytes>>,
    /// How often it was read, and how often a batch or a wait was asked of it.
    reads: AtomicU64,
    commits: u64,
    /// ★ The memory of the store's engine, where a test plays the disk.
    engine: Option<Mutex<Engine>>,
}

/// ★ WHAT THE STORE'S ENGINE HOLDS IN ITS MEMORY (F8-17a): each key that somebody read at, and each one that was written.
/// And where a tick read something else.
#[derive(Debug, Default)]
struct Engine {
    near: BTreeSet<Vec<u8>>,
    cold: Vec<Vec<u8>>,
    /// How often a tick asked which records of a column stand ([`Shelf::standing`]): a lake drains.
    columns: usize,
}

impl LateStore {
    /// The batch in flight reaches the disk.
    fn land(&mut self) {
        for (key, value) in std::mem::take(&mut self.flying) {
            match value {
                Some(value) => self.shown.insert(key, value),
                None => self.shown.remove(&key),
            };
        }
    }

    /// The shard dies: its last batch reached the disk, or it did not.
    fn dies(&mut self, landed: bool) {
        self.staged.clear();
        if landed {
            self.land();
        }
        self.flying.clear();
    }

    /// A row as the disk will have it once the batch in flight is there.
    fn row(&self, key: &[u8]) -> Option<&Bytes> {
        match self.flying.get(key) {
            Some(value) => value.as_ref(),
            None => self.shown.get(key),
        }
    }

    /// Every row's key as the disk will have it once the batch in flight is there.
    fn keys(&self) -> BTreeSet<Vec<u8>> {
        let keys = self.shown.keys().chain(self.flying.keys());
        keys.filter(|key| self.row(key).is_some())
            .cloned()
            .collect()
    }

    /// The tick read at `key`.
    fn was_read(&self, key: &[u8]) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if let Some(mut engine) = self.engine()
            && engine.near.insert(key.to_vec())
        {
            engine.cold.push(key.to_vec());
        }
    }

    fn engine(&self) -> Option<std::sync::MutexGuard<'_, Engine>> {
        let engine = self.engine.as_ref()?;
        Some(engine.lock().expect("no test died here"))
    }

    /// The engine has what stands at `key` from now on.
    fn nears(&self, key: &[u8]) {
        if let Some(mut engine) = self.engine() {
            engine.near.insert(key.to_vec());
        }
    }

    /// Where ticks read cold since the last call, and whether a lake drained in one of them.
    fn cold_reads(&self) -> (Vec<Vec<u8>>, bool) {
        let Some(mut engine) = self.engine() else {
            return Default::default();
        };
        let columns = std::mem::take(&mut engine.columns);
        (std::mem::take(&mut engine.cold), columns > 0)
    }

    /// How often it was read or committed to.
    fn asked(&self) -> u64 {
        self.reads.load(Ordering::Relaxed) + self.commits
    }
}

impl Store for LateStore {
    fn put(&mut self, key: &[u8], value: &Bytes) {
        self.staged.insert(key.to_vec(), Some(value.clone()));
    }

    fn delete(&mut self, key: &[u8]) {
        self.staged.insert(key.to_vec(), None);
    }

    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Bytes)> {
        self.was_read(prefix);
        let from = self.shown.range(prefix.to_vec()..);
        let rows = from.take_while(|(key, _)| key.starts_with(prefix));
        rows.map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    fn get(&self, key: &[u8]) -> Option<Bytes> {
        self.was_read(key);
        self.shown.get(key).cloned()
    }

    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, Bytes)> {
        self.was_read(from);
        if let Some(mut engine) = self.engine() {
            engine.columns += 1;
        }
        if from >= to {
            return Vec::new();
        }
        let rows = self.shown.range(from.to_vec()..to.to_vec()).take(limit);
        rows.map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    fn commit(&mut self) {
        self.commits += 1;
        self.land();
        self.flying = std::mem::take(&mut self.staged);
        // (What is written stands in the engine's memory, and with a record's rows the place where they stand.)
        for key in self.flying.keys() {
            self.nears(key);
            self.nears(&key[..key.len().saturating_sub(4)]);
        }
    }

    fn flush(&mut self) {
        self.land();
    }
}

/// ★ THE PLAYED DISK reads what the store shows, and the engine has it from then on.
impl reader::Moment for LateStore {
    fn row(&self, key: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        self.nears(key);
        if let Some(row) = self.shown.get(key) {
            look(row);
        }
        Ok(())
    }

    fn rows(&self, prefix: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        self.nears(prefix);
        let from = self.shown.range(prefix.to_vec()..);
        for (key, row) in from.take_while(|(key, _)| key.starts_with(prefix)) {
            self.nears(key);
            look(row);
        }
        Ok(())
    }
}

/// ★ THE DISK AS A TEST PLAYS IT (see the module's head).
struct PlayedDisk {
    desk: reader::Desk,
    /// What it read and did not tell yet, the oldest first.
    read: Vec<(reader::Question, reader::Finds)>,
}

impl PlayedDisk {
    /// A disk, and the shelf's side of it.
    fn new() -> (reader::Reader, PlayedDisk) {
        let (reader, desk) = reader::Reader::sides();
        let read = Vec::new();
        (reader, PlayedDisk { desk, read })
    }

    /// It takes the next questions, `most` of them at most, and reads the answers in `store`. How many it took.
    fn reads(&mut self, store: &LateStore, most: usize) -> usize {
        let before = self.read.len();
        let questions = std::iter::from_fn(|| self.desk.take()).take(most);
        self.read.extend(questions.map(|question| {
            let found = reader::found_in(store, &question);
            (question, found.expect("a played disk reads"))
        }));
        self.read.len() - before
    }

    /// The answer at `n` of those that it read goes to the shelf.
    fn tells(&mut self, n: usize) {
        let (question, found) = self.read.remove(n);
        assert!(self.desk.answers(question, Ok(found)), "the shelf listens");
    }

    /// It answers every question that waits. How many those were.
    fn answers(&mut self, store: &LateStore) -> usize {
        self.reads(store, usize::MAX);
        let all = self.read.len();
        for (question, found) in self.read.drain(..) {
            assert!(self.desk.answers(question, Ok(found)), "the shelf listens");
        }
        all
    }

    /// The same. Which questions those were, each turn's own.
    fn answers_each(&mut self, store: &LateStore) -> [Vec<reader::Question>; 3] {
        let turns = self.desk.queued();
        for question in turns.iter().flatten() {
            let found = reader::found_in(store, question).expect("a played disk reads");
            assert!(self.desk.answers(*question, Ok(found)), "the shelf listens");
        }
        turns
    }
}

/// The record that was opened, where it stands; a provider that reads at once has no other answer.
fn opened(read: Opened) -> Option<Box<dyn Cargo>> {
    match read {
        Opened::Cargo(cargo, _) => Some(cargo),
        Opened::Lacks => None,
        Opened::NotYet => panic!("no disk is asked here"),
    }
}

/// What a tick of the ship asks for.
#[derive(Clone, Debug, Default)]
struct Asked {
    ground: Vec<(GroundTile, u8)>,
    plants: Vec<GroundTile>,
    /// The finest level that an open place's name states for each tile.
    finest: BTreeMap<GroundTile, u8>,
    viewed: bool,
    anchor: Option<GroundTile>,
}

/// One open place: its ground's tiles, each with the finest level that it is read at, and its plants' tiles.
#[derive(Clone, Debug, Default)]
struct Open {
    ground: Vec<(LKey, u8)>,
    plants: Vec<LKey>,
}

impl Open {
    /// Every record that the place reads, with its level.
    fn reads(&self) -> impl Iterator<Item = (RecordName, u8)> {
        let ground = self.ground.iter();
        let ground = ground.map(|(key, need)| ((name_of(*key), Kind::Ground), *need));
        let plants = self.plants.iter();
        ground.chain(plants.map(|key| ((name_of(*key), Kind::Plants), 0)))
    }
}

/// ★ THE SHIP AS THE PROVIDER SEES IT: the open places, what it knows of their records, and so what it asks for: whole
/// tiles that lack, or the coarser copies where none of those lacks, and two plants records. What it knows of a record
/// it asked once, and from then on it lives by the news alone. What the disk is asked for it does not know yet.
#[derive(Default)]
struct Ship {
    places: Vec<Open>,
    facts: BTreeMap<RecordName, Stored>,
    waits: BTreeSet<RecordName>,
}

impl Ship {
    /// A ship with one open place of whole tiles.
    fn whole(tiles: &[LKey]) -> Ship {
        let ground = tiles.iter().map(|key| (*key, 0)).collect();
        Ship::of(Open {
            ground,
            plants: Vec::new(),
        })
    }

    fn of(place: Open) -> Ship {
        Ship {
            places: vec![place],
            ..Ship::default()
        }
    }

    /// What it knows of a record; `None` while the disk is asked.
    fn fact(&mut self, rig: &Rig, record: RecordName) -> Option<Stored> {
        if !self.facts.contains_key(&record) & !self.waits.contains(&record) {
            match rig.asks(record) {
                Some(fact) => self.facts.insert(record, fact).is_none(),
                None => self.waits.insert(record),
            };
        }
        self.facts.get(&record).copied()
    }

    /// Whether the realm lacks a record that is read at `need`, and can make it.
    fn lacks(&mut self, rig: &Rig, record: RecordName, need: u8) -> bool {
        let fact = self.fact(rig, record);
        fact.is_some_and(|fact| (fact.finest > need) & !fact.never)
    }

    /// What it asks for in the next tick.
    fn asked(&mut self, rig: &Rig) -> Asked {
        let mut asked = Asked::default();
        let reads: Vec<(RecordName, u8)> = self.places.iter().flat_map(Open::reads).collect();
        for ((tile, kind), need) in reads {
            // (As the ship says it: the place of the standing trees names a tile too.)
            let says = match kind {
                Kind::Ground => need,
                Kind::Plants => vd_terrain::fine::place::TREES_NEED,
            };
            let finest = asked.finest.entry(tile).or_insert(says);
            *finest = says.min(*finest);
            asked.viewed = true;
            if kind == Kind::Ground {
                asked.anchor = asked.anchor.or(Some(tile));
            }
            if !self.lacks(rig, (tile, kind), need) {
                continue;
            }
            match kind {
                Kind::Plants if !asked.plants.contains(&tile) => asked.plants.push(tile),
                Kind::Ground if !asked.ground.contains(&(tile, need)) => {
                    asked.ground.push((tile, need));
                }
                _ => {}
            }
        }
        if asked.ground.iter().any(|(_, need)| *need == 0) {
            asked.ground.retain(|(_, need)| *need == 0);
        }
        asked.ground.truncate(rig.work.window());
        asked.plants.truncate(2);
        asked
    }

    /// The tick's news.
    fn hears(&mut self, news: &[(RecordName, Stored)]) {
        for (record, stored) in news {
            if self.waits.remove(record) | self.facts.contains_key(record) {
                self.facts.insert(*record, *stored);
            }
        }
    }

    /// A place closes, and the provider forgets the tiles that no other place names.
    fn close(&mut self, rig: &Rig, place: usize) {
        let gone = self.places.remove(place);
        let named: BTreeSet<GroundTile> = self
            .places
            .iter()
            .flat_map(Open::reads)
            .map(|((tile, _), _)| tile)
            .collect();
        let tiles: BTreeSet<GroundTile> = gone.reads().map(|((tile, _), _)| tile).collect();
        let gone: Vec<GroundTile> = tiles.difference(&named).copied().collect();
        self.facts.retain(|(tile, _), _| !gone.contains(tile));
        self.waits.retain(|(tile, _)| !gone.contains(tile));
        rig.work.forget(&gone);
    }
}

/// ★ THE PROVIDER WITH WORKERS THAT THE TEST PLAYS (see the module's head).
struct Rig {
    work: FineWork,
    laws: Arc<Laws>,
    store: Option<LateStore>,
    jobs: crossbeam_channel::Receiver<Job>,
    answers: crossbeam_channel::Sender<Answer>,
    /// The jobs that were handed out and not answered yet, the oldest first.
    given: Vec<Job>,
    /// Where a body of the realm steps, at each tick.
    steps: Vec<[f64; 3]>,
    /// Whether the realm is paused.
    paused: bool,
    /// Who reads the store beside the tick; `None`: nobody, so the tick reads it. And the loader of the bodies' ground, which reads the same disk.
    disk: Option<PlayedDisk>,
    loader: Option<crate::body_ground::PlayedLoader>,
}

/// A provider with no thread of its own, whose body's climate is still being computed.
fn provider_before_climate(world: &World) -> FineWork {
    let artifact = Arc::clone(&world.artifact);
    let mut work = FineWork::new(REALM, world.body, artifact, 0)
        .expect("a body with a sea has the fine levels");
    work.solves_held = false;
    work.advances = false;
    work
}

/// One whose body's climate is known: it has plants, or it has no climate at all.
fn provider(world: &World, with_plants: bool) -> FineWork {
    let work = provider_before_climate(world);
    let climate = with_plants.then(|| (Arc::new(climate()), home_solve_words()));
    work.climate().land(climate);
    work
}

impl Rig {
    /// A shard's provider over `world` with `threads` workers. `store` is what its realm stored before, or no store at
    /// all.
    fn new(world: &World, laws: &Arc<Laws>, threads: usize, store: Option<LateStore>) -> Rig {
        let rig = Rig::before_climate(world, laws, threads, store);
        rig.climate_lands();
        rig
    }

    /// The body's climate lands.
    fn climate_lands(&self) {
        let climate = Some((Arc::new(climate()), home_solve_words()));
        self.work.climate().land(climate);
    }

    /// Such a shard while the climate of its body is still being computed.
    fn before_climate(
        world: &World,
        laws: &Arc<Laws>,
        threads: usize,
        store: Option<LateStore>,
    ) -> Rig {
        let mut work = provider_before_climate(world);
        work.threads = threads;
        let (jobs_in, jobs) = crossbeam_channel::unbounded();
        let (answers, answers_out) = crossbeam_channel::unbounded();
        work.lock().pool = Pool::Threads {
            jobs: jobs_in,
            answers: answers_out,
        };
        Rig {
            work,
            laws: Arc::clone(laws),
            store,
            jobs,
            answers,
            given: Vec::new(),
            steps: Vec::new(),
            paused: false,
            disk: None,
            loader: None,
        }
    }

    /// ★ From now on a disk that the test plays answers the shelf, and the engine's memory is empty.
    fn plays_the_disk(&mut self) {
        let (reader, disk) = PlayedDisk::new();
        self.work.lock().shelf.reads_by(reader);
        self.disk = Some(disk);
        self.loader = Some(self.work.bodies().plays_the_loader());
        let store = self.store.as_mut().expect("a shard with a store");
        store.engine = Some(Mutex::default());
    }

    /// The played disk answers every question that waits, and the bodies' loader loads every tile that it has. How many those were.
    fn disk_answers(&mut self) -> usize {
        let answers = match (&mut self.disk, &self.store) {
            (Some(disk), Some(store)) => disk.answers(store),
            _ => 0,
        };
        answers + self.loads(usize::MAX)
    }

    /// The same. Which questions those were: what goes out next, the views' and the idle work's.
    fn disk_says(&mut self) -> [Vec<reader::Question>; 3] {
        self.loads(usize::MAX);
        let disk = self.disk.as_mut().expect("a played disk");
        disk.answers_each(self.store.as_ref().expect("a store"))
    }

    /// The bodies' loader loads the tiles that wait longest, `most` of them at most, as the disk has them now. How many those were.
    fn loads(&self, most: usize) -> usize {
        let disk = self.store.as_ref().map(|store| store as &dyn Moment);
        let loader = self.loader.as_ref();
        loader.map_or(0, |loader| loader.loads(most, disk))
    }

    /// Ticks for `ship` over a played disk, each with every job and every question of the last one answered, until the
    /// provider has nothing to do. Returns the questions of each tick.
    fn disk_run(&mut self, ship: &mut Ship) -> Vec<[Vec<reader::Question>; 3]> {
        let mut ticks: Vec<[Vec<reader::Question>; 3]> = Vec::new();
        let mut still = 0;
        while still < 3 {
            let news = self.tick(ship);
            let asked = self.disk_says();
            let is_still = asked.iter().all(Vec::is_empty) & news.is_empty();
            still = if is_still & self.given.is_empty() {
                still + 1
            } else {
                0
            };
            ticks.push(asked);
            self.answer_all();
            assert!(ticks.len() < 500, "the work comes to no end");
        }
        ticks
    }

    /// One tick for `ship`: what it lacks is asked for, and it hears the news.
    fn tick(&mut self, ship: &mut Ship) -> Vec<(RecordName, Stored)> {
        let asked = ship.asked(self);
        let news = self.tick_on(&asked);
        ship.hears(&news);
        news
    }

    /// One tick on what is asked for; the jobs that it handed out wait in [`Rig::given`].
    fn tick_on(&mut self, asked: &Asked) -> Vec<(RecordName, Stored)> {
        for at in &self.steps {
            self.work.bodies().tread(*at, 0.0);
        }
        let store = self.store.as_mut().map(|store| store as &mut dyn Store);
        let news = self.work.tick(
            store,
            &GroundWork {
                ground: &asked.ground,
                plants: &asked.plants,
                finest: &|tile| asked.finest.get(&tile).copied(),
                viewed: asked.viewed,
                anchor: asked.anchor,
                steps: !self.paused,
            },
        );
        self.work.bodies().checks();
        self.given.extend(self.jobs.try_iter());
        assert!(self.given.len() <= self.work.threads);
        self.checks_the_climates_wait();
        news
    }

    /// ★ BEFORE THE BODY'S CLIMATE IS KNOWN nothing is solved, no 128 m tile is finished and no plants are made: the
    /// workers read back, and finish 16 m tiles from raw solves that stand.
    fn checks_the_climates_wait(&self) {
        let waits = self.work.ctx.laws().is_none();
        let is_lawful = |job: &Job| match job {
            Job::LoadRaw(..) | Job::LoadFinished(..) | Job::LakeTiles(_) | Job::AheadTiles(_) => {
                true
            }
            Job::Finish((level, _), _) => *level == FineLevel::L2,
            Job::Solve(..) | Job::Round(..) | Job::Plain(_) | Job::Plants(..) => false,
        };
        let unlawful = self.given.iter().filter(|job| waits & !is_lawful(job));
        let unlawful: Vec<String> = unlawful.map(job_label).collect();
        assert_eq!(unlawful, Vec::<String>::new());
    }

    /// The played workers answer the job at `n` of those that were given.
    fn answer(&mut self, n: usize) {
        let job = self.given.remove(n);
        let answer = self.play(job);
        self.answers.send(answer).expect("the provider listens");
    }

    /// They answer every job.
    fn answer_all(&mut self) {
        while !self.given.is_empty() {
            self.answer(0);
        }
    }

    /// Ticks, each with every job and every question of the last one answered, until the provider has nothing to do.
    /// Returns all news.
    fn run(&mut self, ship: &mut Ship) -> Vec<(RecordName, Stored)> {
        let mut all = Vec::new();
        let mut still = 0;
        let mut last = Vec::new();
        for n in 0..5_000 {
            let asked = self.asked_store();
            let news = self.tick(ship);
            let is_still = self.given.is_empty() & news.is_empty() & (asked == self.asked_store());
            let is_still = is_still & (self.disk_answers() == 0);
            still = if is_still { still + 1 } else { 0 };
            if n > 4_990 {
                let jobs: Vec<String> = self.given.iter().map(job_label).collect();
                last.push((jobs, news.clone(), self.asked_store() - asked));
            }
            all.extend(news);
            if still == 3 {
                return all;
            }
            self.answer_all();
        }
        panic!("the work comes to no end; its last ticks: {last:#?}");
    }

    /// How often the store was asked for something.
    fn asked_store(&self) -> u64 {
        self.store.as_ref().map_or(0, LateStore::asked)
    }

    /// A record as the provider gives it to a gateway, its messages put together again.
    fn read(&self, record: RecordName, held: u8, to: u8) -> Option<Vec<Bytes>> {
        let store = self.store.as_ref().map(|store| store as &dyn Store);
        let mut cargo = opened(self.work.read(store, record, held, to))?;
        Some(unloaded(cargo.as_mut(), store).expect("a sound record"))
    }

    /// What the provider says of a record; `None` where it asks the disk.
    fn asks(&self, record: RecordName) -> Option<Stored> {
        let store = self.store.as_ref().map(|store| store as &dyn Store);
        self.work.stored(store, record)
    }

    /// What the provider has of a record; it knows it at once where the tick reads the store itself.
    fn stored(&self, record: RecordName) -> Stored {
        self.asks(record).expect("no disk is asked here")
    }

    /// ★ WHAT THE REALM HAS OF A RECORD. Where a disk is asked: by the rows of the store, as it will have them once the
    /// batch in flight is there, and by what the work refused; nobody is asked for it.
    fn has(&self, record: RecordName) -> Stored {
        let Some(store) = self.store.as_ref().filter(|_| self.disk.is_some()) else {
            return self.stored(record);
        };
        let key = key_of(record.0).expect("a tile of the world");
        let copies = (FineForm::Far, FAR_FIRST_LEVEL as u8);
        let forms: &[(FineForm, u8)] = match (record.1, key.0) {
            (Kind::Ground, FineLevel::L1) => &[(FineForm::Finished, 0), copies],
            (Kind::Ground, FineLevel::L2) => &[(FineForm::Finished, 0)],
            (Kind::Plants, _) => &[(FineForm::Plants, 0)],
        };
        let reads = |form: FineForm| {
            let row = store.row(&fine_key(&self.place_of(form, key)));
            row.is_some_and(|row| vd_sim::stub::built_store::decode_fine_part(row).is_ok())
        };
        let state = self.work.lock();
        let never = match record.1 {
            Kind::Ground => state.refused.contains(&(key, true)),
            Kind::Plants => self.work.ctx.has_no_plants() | state.plants_refused.contains(&key.1),
        };
        let finest = forms.iter().find(|(form, _)| reads(*form));
        Stored {
            finest: finest.map_or(NONE_HELD, |(_, level)| *level),
            never,
        }
    }

    /// ★ A PLAYED WORKER: what the job makes, with its content.
    fn play(&self, job: Job) -> Answer {
        match job {
            Job::Solve(key @ (FineLevel::L1, tile), _, levels) => {
                let content = solved(tile, &levels);
                let passes = self.laws.passes(tile, &levels);
                let checked = Some((levels, passes));
                let record = Some(raw_record(content));
                Answer::Raw(key, Some(raw_tile(content)), record, checked)
            }
            Job::Solve(key, book, _) => {
                let book = book.expect("a 16 m solve is given a book");
                let content = joined(RAW, key, &contents(&book, &self.work.reads(key)));
                let record = Some(raw_record(content));
                Answer::Raw(key, Some(raw_tile(content)), record, None)
            }
            Job::Plain(tile) => {
                let content = solved(tile, &BTreeMap::new());
                let passes = self.laws.passes(tile, &BTreeMap::new());
                let record = Some(raw_record(content));
                Answer::Plain(tile, Some(raw_tile(content)), record, passes)
            }
            Job::Round(lake, level, tile, others) => {
                let mut levels = (*others).clone();
                levels.insert(lake, level);
                let mut passes = self.laws.passes(tile, &levels).into_iter();
                let pass = passes.find(|(here, _)| *here == lake);
                Answer::Round(lake, level, tile, pass.map(|(_, pass)| pass))
            }
            Job::LoadRaw(key, record) => {
                Answer::Raw(key, raw_content(&record).map(raw_tile), None, None)
            }
            Job::Finish(key, block) => {
                let nine = block.iter().flatten();
                let content = |raw: &RawTile| carried(&raw.links).expect("a raw tile's content");
                let nine: Vec<_> = nine.map(|(tile, raw)| (*tile, content(raw))).collect();
                let content = joined(FINISHED, key, &nine);
                let record = finished_record(key.0, content);
                Answer::Finished(key, Some(self.finished(key, record, content, true)))
            }
            Job::LoadFinished(key, record) => {
                let content = decode_river_list(&record).as_deref().and_then(carried);
                let finished = content.map(|c| self.finished(key, record, c, false));
                Answer::Finished(key, finished)
            }
            Job::Plants(tile, book, _) => {
                let key = (FineLevel::L2, tile);
                let content = joined(PLANTS, key, &contents(&book, &self.work.rings(tile)));
                Answer::Plants(tile, Some(plants_record(content)))
            }
            walk @ (Job::LakeTiles(_) | Job::AheadTiles(_)) => work(&self.work.ctx, walk),
        }
    }

    /// A finished tile as a worker gives it.
    fn finished(
        &self,
        (level, tile): LKey,
        record: Arc<[u8]>,
        content: Content,
        is_new: bool,
    ) -> Box<Finished> {
        let word = crate::body_ground::word_of(&record);
        Box::new(Finished {
            word: if is_new { word } else { 0 },
            levels: template(level, content % HEIGHTS).levels.clone(),
            far: match level {
                FineLevel::L1 => self.laws.far_rows(tile, content),
                FineLevel::L2 => Vec::new(),
            },
            rivers: Some(vec![link_of(content)]),
            record,
            words: (is_new & self.has_words(level)).then(|| words_record(content)),
        })
    }

    /// Whether a tile of the level is made with far words: a 128 m one, on a body with plants.
    fn has_words(&self, level: FineLevel) -> bool {
        (level == FineLevel::L1) & self.work.ctx.plants().is_some()
    }

    /// Whether a tile of the level can have far words: ones of this life, or, where this life does not know the body's
    /// climate, those of an earlier life that knew it.
    fn can_have_words(&self, level: FineLevel) -> bool {
        self.has_words(level) | ((level == FineLevel::L1) & self.work.ctx.laws().is_none())
    }
}

impl Laws {
    /// A finished tile's far rows: its nodes under a lake or beside one, each with a part of the tile's content.
    fn far_rows(&self, tile: TileKey, content: Content) -> Vec<FarNode> {
        let nodes = self.shores.get(&tile).into_iter().flatten();
        nodes
            .map(|node| FarNode {
                node: *node,
                share: content as u8,
                level_m: (content >> 8 & 0x3FFF) as i16,
                floor_m: (content >> 16 & 0x3FFF) as i16,
                dry_m: DRY_M,
            })
            .collect()
    }
}

/// The contents of the tiles that a job reads in the book that it was given: a tile that is not there is a hole.
fn contents(book: &FineBook, tiles: &[LKey]) -> Vec<(TileKey, Content)> {
    let read = tiles.iter().map(|(_, tile)| {
        let links = book.rivers(*tile);
        let content = links.and_then(carried);
        (*tile, content.expect("the book holds what the job reads"))
    });
    read.collect()
}

/// A cargo's messages, all of them.
fn unloaded(cargo: &mut dyn Cargo, store: Option<&dyn Store>) -> Result<Vec<Bytes>, Unread> {
    let mut parts = Vec::new();
    while let Some(part) = cargo.next(store)? {
        parts.push(part);
    }
    Ok(parts)
}

/// ★ THE MESSAGES OF A RECORD'S LEVELS as they were before F8-15d: the specification of what a gateway gets.
fn ground_messages(tile: GroundTile, levels: &[u8]) -> Vec<Bytes> {
    let (level, face, tx, ty) = tile;
    let parts: Vec<&[u8]> = levels.chunks(FINE_PART_BYTES).collect();
    let count = parts.len() as u32;
    let messages = parts.into_iter().zip(0..).map(|(bytes, part)| {
        shelf::encoded(&BulkMsg::FineTilePart {
            realm: REALM,
            level,
            face,
            tx,
            ty,
            part,
            parts: count,
            bytes: bytes.to_vec(),
        })
    });
    messages.collect()
}

/// ★ THE MESSAGES OF A PLANTS RECORD as they were before F8-15d: the plane's levels coarsest first, the plants, the
/// rocks.
fn plants_messages(tile: GroundTile, record: &[u8]) -> Vec<Bytes> {
    use vd_terrain::plants::record::{Piece, piece_of, stored_pieces};
    let (_, face, tx, ty) = tile;
    let pieces = stored_pieces(record).expect("a sound record");
    let kind_of = |piece: &[u8]| piece_of(piece).expect("a sound piece").0;
    let order = [
        Piece::Plane(2),
        Piece::Plane(1),
        Piece::Plane(0),
        Piece::Plants,
        Piece::Rocks,
    ];
    let messages = order.into_iter().flat_map(|kind| {
        let piece = pieces.iter().find(|piece| kind_of(piece) == kind);
        let piece = piece.expect("every piece stands");
        let parts: Vec<&[u8]> = piece.chunks(FINE_PART_BYTES).collect();
        let count = parts.len() as u32;
        let byte = match kind {
            Piece::Plane(k) => k,
            Piece::Plants => PLANTS_PIECE,
            Piece::Rocks => ROCKS_PIECE,
        };
        parts.into_iter().zip(0..).map(move |(bytes, part)| {
            shelf::encoded(&BulkMsg::PlantsPart {
                realm: REALM,
                face,
                tx,
                ty,
                piece: byte,
                part,
                parts: count,
                bytes: bytes.to_vec(),
            })
        })
    });
    messages.collect()
}

/// ★ WHAT EVERY RECORD MUST HOLD while the lakes stand at `levels`: worked out from the world's laws alone, by the
/// rules of which tile reads which. `None` for a tile that a lake with no settled level reaches: no record of it may
/// stand.
struct Truth<'a> {
    rig: &'a Rig,
    /// The lakes' settled levels, all of them that are known.
    levels: BTreeMap<u32, i32>,
    known: std::cell::RefCell<BTreeMap<(i64, LKey), Option<Content>>>,
}

impl Truth<'_> {
    fn made(&self, what: i64, key: LKey, from: Vec<LKey>, of: i64) -> Option<Content> {
        if let Some(known) = self.known.borrow().get(&(what, key)) {
            return *known;
        }
        let from = from.into_iter().map(|from| {
            let content = match of {
                RAW => self.raw(from),
                _ => self.finished(from),
            };
            Some((from.1, content?))
        });
        let from: Option<Vec<(TileKey, Content)>> = from.collect();
        let made = from.map(|from| joined(what, key, &from));
        self.known.borrow_mut().insert((what, key), made);
        made
    }

    /// A raw solve.
    fn raw(&self, key: LKey) -> Option<Content> {
        if key.0 == FineLevel::L2 {
            return self.made(RAW, key, self.rig.work.reads(key), FINISHED);
        }
        let mut lower = BTreeMap::new();
        for lake in &self.rig.laws.domains[&key.1] {
            let level = *self.levels.get(lake)?;
            if level != self.rig.laws.words[lake] {
                lower.insert(*lake, level);
            }
        }
        Some(solved(key.1, &lower))
    }

    fn finished(&self, key: LKey) -> Option<Content> {
        let block = self.rig.work.block_of(key).into_iter().flatten();
        self.made(FINISHED, key, block.collect(), RAW)
    }

    fn plants(&self, tile: TileKey) -> Option<Content> {
        let key = (FineLevel::L2, tile);
        self.made(PLANTS, key, self.rig.work.rings(tile), FINISHED)
    }

    /// The bytes that a stored record must have.
    fn record(&self, form: FineForm, key: LKey) -> Option<Vec<u8>> {
        match form {
            FineForm::Raw => self.raw(key).map(raw_record),
            FineForm::Finished => {
                let content = self.finished(key)?;
                Some(finished_record(key.0, content).to_vec())
            }
            FineForm::Far => self.finished(key).map(far_record),
            FineForm::Plants => self.plants(key.1).map(plants_record),
            FineForm::FarWords => self
                .finished(key)
                .filter(|_| self.rig.can_have_words(key.0))
                .map(words_record),
        }
    }

    /// The messages of a tile's ground from its level `to` up, as a gateway must get them.
    fn messages(&self, key: LKey, to: u8) -> Option<Vec<Bytes>> {
        let whole = self.record(FineForm::Finished, key)?;
        let words = self.record(FineForm::FarWords, key);
        let levels = (to, NONE_HELD);
        Some(gates::messages_before(
            key,
            &whole,
            words.as_deref(),
            levels,
        ))
    }
}

impl Rig {
    /// The lakes' levels as the provider holds them, or as its store has them.
    fn truth(&self) -> Truth<'_> {
        let state = self.work.lock();
        let mut levels = BTreeMap::new();
        for lake in self.laws.words.keys() {
            let in_store = || {
                let row = self
                    .store
                    .as_ref()?
                    .row(&fine_key(&self.work.lake_at(*lake)))?;
                let part = vd_sim::stub::built_store::decode_fine_part(row).ok()?;
                let level = part.bytes.get(1..5)?.try_into().ok()?;
                Some(i32::from_le_bytes(level))
            };
            let settled = state.lake_level.get(lake).copied();
            let unknown = state.rounds.contains_key(lake) | state.lakes_unstored.contains(lake);
            if let Some(level) = settled.or_else(|| in_store().filter(|_| !unknown)) {
                levels.insert(*lake, level);
            }
        }
        Truth {
            rig: self,
            levels,
            known: Default::default(),
        }
    }

    /// Every record of the ground that the disk will have once the batch in flight is there, each with its key; the
    /// lakes' levels under their own level's number.
    fn records(&self) -> BTreeSet<(FineForm, LKey)> {
        let store = self.store.as_ref().expect("a shard with a store");
        let first_rows = store.keys().into_iter().filter_map(|key| {
            let (head, part) = key.split_last_chunk::<4>()?;
            (*part == [0; 4]).then(|| head.to_vec())
        });
        first_rows
            .filter_map(|head| self.record_of(&head))
            .collect()
    }

    /// The record that a key's head names: `None` for a lake's level, or for a row of another kind.
    fn record_of(&self, head: &[u8]) -> Option<(FineForm, LKey)> {
        let forms = [
            self.work.at((FineLevel::L1, HERE), false),
            self.work.at((FineLevel::L2, HERE), false),
            self.work.at((FineLevel::L1, HERE), true),
            self.work.at((FineLevel::L2, HERE), true),
            self.work.far_at((FineLevel::L1, HERE)),
            self.work.words_at((FineLevel::L1, HERE)),
            self.work.plants_at(HERE),
        ];
        let form = forms
            .into_iter()
            .find(|at| head.starts_with(&fine_word_range(at.form, at.input).0))?;
        let (level, rest) = head.get(9..)?.split_first()?;
        let (face, rest) = rest.split_first()?;
        let (tx, ty) = rest.split_first_chunk::<4>()?;
        let ty = u32::from_be_bytes(ty.try_into().ok()?);
        let key = key_of((*level, *face, u32::from_be_bytes(*tx), ty))?;
        Some((form.form, key))
    }
}

/// Some tile.
const HERE: TileKey = TileKey {
    face: Face::PosX,
    tx: 0,
    ty: 0,
};

/// The key of a record's first row.
fn fine_key(at: &FineAt) -> Vec<u8> {
    let mut key = fine_tile_prefix(at);
    key.extend_from_slice(&[0; 4]);
    key
}
