//! ★ THE FINE TILES' PROVIDER (the fine ground's way in, B2; rulings B81 Q2 and B85: the planet's shard solves, stores
//! and ships its finished 128 m tiles): the composition root's side of the sim's fine ship
//! ([`vd_sim::stub::fine_ship`]).
//!
//! - **The reasons** ([`tick`]; since F8-15d, ruling PH83): a short window of what the places that the views read lack,
//!   then the ground under the realm's own bodies ([`crate::body_ground`]), the far lakes and the advance calculation.
//! - **The work** runs on worker threads on the solve's share of the cores (`VD_SOLVE_CORES`, ruling B64), one tile a
//!   thread, never more in flight than threads, so the order always follows the newest reasons. A finished tile wants
//!   its 3 × 3 RAW solves (B85: a tile depends on its eight neighbours only — across a face's edge too, and seven at a
//!   cube corner); a raw solve or a finished tile already in
//!   the realm's store is read back, never solved again (a tile is a pure function of its inputs, §3.7).
//! - **The store** is the realm's own (`RealmStore`): each raw solve and each finished record as its part rows, keyed
//!   by the input word (the artifact's digest and the fine version), so a world change never serves an old tile. A
//!   record goes to the gateways out of the store ([`shelf`]).
//! - **The books** hold the finished tiles that a solve or a plants record reads, decoded, while it needs them; nothing
//!   is held for a view (it stays in the store).
//!
//! - **Two levels, one machinery** (ruling B95): every map is keyed by the level and the tile; a 16 m tile is solved from
//!   the finished 128 m tiles in the book, and only once the 3 × 3 block of 128 m tiles around its
//!   node is finished, so its solve never reads a hole.
//!
//! **Example.** A hull lands on the home planet's belt: the planet's shard reads the stored tiles of the places under
//! it out of its store and solves the rest nearest first, each tile finishes once its eight neighbours are raw, and the
//! finished record goes to the pilot in about thirteen parts; the 16 m tiles under the hull follow from them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vd_core::ground_place::{Place, PlaceId};
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::{Bytes, Store};
use vd_sim::stub::built_store::{COAST_PART_BYTES, FineAt, FineForm, far_lakes_key};
use vd_sim::stub::fine_ship::{FineName, FineTiles, NONE_HELD};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::Artifact;
use vd_terrain::fine::far::{
    FAR_GROUND_FORM, FarNode, decode_far_nodes, encode_far_nodes, tile_far_nodes,
};
use vd_terrain::fine::finish::block_keys;
use vd_terrain::fine::l1::{OutletRule, TileKey, Waters, solve_l1_levels};
use vd_terrain::fine::l2::solve_l2_with;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::place::{PlaceName, PlaceRules};
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::stitch::Field;
use vd_terrain::fine::tile::{
    FinishedRound, WaterLevels, decode_raw_water, decode_water_levels, finish_round, finish_water,
    input_word_of, raw_field, water_planes, water_range_cut, water_range_record,
};
use vd_terrain::macro_lattice::MacroLattice;
use vd_wire::channels::BulkMsg;

use crate::artifact_boot::WorldFacts;
use crate::body_ground::BodyGround;
use shelf::{How, Shelf};

#[cfg(test)]
pub(crate) use reader::Moment;
pub(crate) use reader::record_in;
pub use shelf::Said;

mod reader;
mod shelf;
mod tick;

/// The 128 m level's number on the wire (`BulkMsg::FineTilePart::level`).
pub const LEVEL_L1: u8 = 1;

/// A tile of a level: the key every map of the work holds.
pub type LKey = (FineLevel, TileKey);

/// The tile that a name of the ship's names; `None` for a level or a face that no body has.
#[must_use]
pub fn key_of((level, face, tx, ty): FineName) -> Option<LKey> {
    let tile = TileKey {
        face: Face::from_index(face)?,
        tx: tx as i32,
        ty: ty as i32,
    };
    Some((FineLevel::from_id(level)?, tile))
}

/// A tile's name on the ship's side.
#[must_use]
pub fn name_of((level, key): LKey) -> FineName {
    (level.id(), key.face.index(), key.tx as u32, key.ty as u32)
}

/// ★ A PLACE'S LIST by the rules that named it ([`vd_terrain::fine::place`]): the standing trees' tiles and the ground
/// under a body are read whole.
#[must_use]
pub(crate) fn place_of(rules: &PlaceRules, name: PlaceName) -> Place {
    Place::of(name.id(), (name.level, name.read_at()), rules.tiles(name))
}

/// ★ A RAW TILE WITH ITS WATER (slice W2): the raster's heights, its water's level and its wet share, each a field on
/// the level's global cells (indexed 0, 1, 2) — and ★ its solve's RIVER LIST (B341 step 2; empty for a solve without one), which
/// the finish joins into the finished tile's list.
pub struct RawTile {
    pub planes: [Field; 3],
    pub links: Vec<vd_terrain::fine::river_list::ListLink>,
}

impl std::ops::Index<usize> for RawTile {
    type Output = Field;
    fn index(&self, plane: usize) -> &Field {
        &self.planes[plane]
    }
}

/// ★ THE OUTLET RULE THE GAME'S FINE TILES ARE SOLVED UNDER (slice W2; rulings B105 Q1 (b), B114, B118, B122): THE DELTAS —
/// the 128 m tiles are solved as the drowned basin (every lake's basin land that drains along the lake's own tree to its
/// deepest node) on THE BEDROCK ([`Ctx::bed`]), and each lake's laid rock is laid back as deltas from its rivers' mouths;
/// the water map floods that ground at the lake's level; the sea's points under its level are outlets, the rivers carved.
pub const GAME_RULE: OutletRule = OutletRule::Deltas;

/// A finish's nine raw tiles with their keys (NW … SE; none past a cube corner).
type Block = Box<[Option<(TileKey, Arc<RawTile>)>; 9]>;

/// ★ A LAKE'S FINE LEVEL IN THE STORE (ruling B115): it rides the fine family under level number 0 (no tile has it), the
/// lake's id in the tile index, keyed by the 128 m level's input word — so a world change never serves an old level.
const LAKE_LEVEL_AT: u8 = 0;
/// The stored lake level's form.
const LAKE_LEVEL_FORM: u8 = 1;
/// ★ A LAKE'S ROUNDS' BOUND (ruling B115, form (a′)): the rounds stop when the level holds; the bound only guarantees an
/// end. MEASURED (the bench, 2026-10-18): the basin lake held after one round.
const LAKE_ROUND_BOUND: u32 = 8;

/// ★ IDLE WORK'S SHARE OF THE SOLVE THREADS, as a divisor (2026-10-19): the far lakes' tiles no view names may fill at most
/// half the threads, so a tile a view reads starts at once. MEASURED before (the owner's flight over the basin, ruling
/// B116's first deploy): the lake tiles' solves held all seven threads for 10–30 s each, the tiles the flight needed rose to
/// 110 waiting, and the pieces over them stood on the 8 km ground. A far copy a view names is the ground that view draws
/// on the rough form until it lands, so it takes every thread when no whole tile waits (ruling B117: a solve about 5 s, so
/// a whole tile the flight then needs waits about that long for a thread; MEASURED at the 60 km stand over the basin: its
/// view named about 1 700 far copies, which the half share left on four threads while three stood idle).
const IDLE_THREADS_DIVISOR: usize = 2;

/// ★ THE ADVANCE CALCULATION'S FAR COPIES (B215 step 2; B86 item 6, B125 item 2): the first mean level a tile the advance
/// solves keeps when no view reads it finer — levels 2 and up (rungs 9–12, cells of 512 m and more: what a view reads
/// past ~320 km from the ground, ~40 KB a tile against the whole record's ~420 KB); a view that reads a tile finer has it
/// solved whole, as ever.
pub const FAR_FIRST_LEVEL: u32 = 2;

/// ★ THE ADVANCE'S RUN CONTROL (2026-11-21, the owner's window look on the moved world: the advance's solves took the cores
/// the window needed): `VD_ADVANCE=0` holds the advance calculation for a run — the views' own tiles still solve; a run's
/// control, never the product's.
fn advance_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_ADVANCE").is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE ADVANCE'S REGION (ruling B377, "Region first"): `VD_ADVANCE_AT=x,y,z` and `VD_ADVANCE_RADIUS_KM=r` limit the advance to
/// the tiles within `r` of that point — a run's control, never the product's; `None` unless both parse.
fn advance_region() -> Option<([f64; 3], f64)> {
    static REGION: std::sync::OnceLock<Option<([f64; 3], f64)>> = std::sync::OnceLock::new();
    *REGION.get_or_init(|| {
        let at: Vec<f64> = std::env::var("VD_ADVANCE_AT")
            .ok()?
            .split(',')
            .map(|v| v.trim().parse().ok())
            .collect::<Option<Vec<f64>>>()?;
        let r: f64 = std::env::var("VD_ADVANCE_RADIUS_KM")
            .ok()?
            .trim()
            .parse()
            .ok()?;
        (at.len() == 3 && r > 0.0).then(|| ([at[0], at[1], at[2]], r))
    })
}

/// ★ THE LIVE FINE SOLVES' RUN CONTROL (2026-12-07): `VD_FINE_SOLVES=held` starts no fine tile's solve, plain solve or lake round —
/// the stored tiles are read back and served as ever — a run's control for captures of the stored world, never the product's.
/// MEASURED (B363's fold renders): the far view's 41 unsolved tiles and the far lakes' 6 687 queued at each start never finished
/// a solve in a 15-minute session while the planet's shard grew ~3 GB every 15 s (44 GB at most on this 24 GB Mac) — registered.
fn live_solves_held() -> bool {
    static HELD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HELD.get_or_init(|| std::env::var("VD_FINE_SOLVES").is_ok_and(|v| v.trim() == "held"))
}

/// ★ THE ADVANCE'S DOMAIN: a 128 m tile joins it when a node of it stands over the sea, or under it by less than this
/// depth, metres (the shallow water whose floor the view shows; the deep floor is not drawn, B109).
pub const AHEAD_SHALLOW_M: i32 = 200;

/// How many tiles of the advance a tick looks up at most, by their first rows: a planet that is done has all of its tiles
/// looked up about 50 seconds after a start, and nothing is looked up after that.
const AHEAD_LOOKS_PER_TICK: usize = 64;

/// How many of its next tiles are asked for meanwhile (F8-17a): the disk's answers of three ticks.
const AHEAD_ASKED: usize = 3 * AHEAD_LOOKS_PER_TICK;

/// One lake's rounds (ruling B115, form (a′)): the level its tiles are solved at now, the round's number (round 0 at the
/// 8 km word reads the tiles' shared plain solves), and each tile's answer — its raster's spill for the lake, or none.
struct Round {
    level: i32,
    n: u32,
    got: BTreeMap<TileKey, Option<i32>>,
}

/// ★ A plants record's threads at most (B392, MEASURED on the forest tile: one thread 90 s and +1.65 GB over its reader, ten
/// 41 s and +4.45 GB — two such records beside the window's client swapped this 24 GB machine and stopped the films). ★ B393, the
/// field's reads once a point and each block cut to its standing words in its thread: 45.9 s and +1.7 GB on two, 25.8 s and +2.2 GB
/// on four, 17.1 s and +3.0 GB on ten (the same record's digest) — four.
const PLANTS_RECORD_THREADS: usize = 4;

/// One piece of work.
enum Job {
    /// Solve a raw tile (a 16 m tile with the finished 128 m book it refines), each named lake at its fine level.
    Solve(LKey, Option<Arc<FineBook>>, Arc<BTreeMap<u32, i32>>),
    /// ★ A LAKE'S ROUND (ruling B115): solve one of its 128 m tiles with the lake at the level and every other lake of the
    /// tile's domain at its settled level (the lakes together, 2026-10-19), for its spill.
    Round(u32, i32, TileKey, Arc<BTreeMap<u32, i32>>),
    /// ★ A 128 m TILE'S PLAIN SOLVE (ruling B115): every lake at its 8 km word — the first round of every lake in its raster.
    Plain(TileKey),
    /// Read a stored raw record back.
    LoadRaw(LKey, Arc<[u8]>),
    /// Finish a tile from its nine raw fields (NW … SE; none past a cube corner).
    Finish(LKey, Block),
    /// Read a stored finished record back.
    LoadFinished(LKey, Arc<[u8]>),
    /// ★ A finished 16 m tile's plants record (rulings B386–B391): its plane and its plants by the law, on the 16 m book holding
    /// the tile and the tiles round it.
    Plants(TileKey, Arc<FineBook>, usize),
    /// The tiles of the far lakes that have a node with no row among these ones ([`lake_tiles`]).
    LakeTiles(Arc<[u32]>),
    /// The tiles of the advance, the nearest to this one first to be served ([`ahead_tiles`]).
    AheadTiles(TileKey),
}

/// A 128 m final solve's check (the lakes together): the levels it named and every lake's spill in its raster.
type Checked = (Arc<BTreeMap<u32, i32>>, Vec<(u32, i32)>);

/// ★ A FINISHED TILE AS ITS WORKER GIVES IT: its record, its levels, the word of its ground
/// ([`crate::body_ground::word_of`]; nought for one that was only read back), the far rows of its nodes under or beside
/// a lake (ruling B116 part 2), folded on the worker so the tick only keeps them — and its river list, decoded on the
/// worker too ([`rivers_of`]; its channels at their first read) — and the row of a 128 m tile's far words, made with it
/// ([`far_words_of`]): `None` for one that was only read back, whose row stands in the store beside it.
struct Finished {
    record: Arc<[u8]>,
    levels: WaterLevels,
    word: u64,
    far: Vec<FarNode>,
    rivers: Option<TileRivers>,
    words: Option<Vec<u8>>,
}

/// One answer of a worker.
enum Answer {
    /// A raw field (and its record when freshly solved), and for a 128 m tile's final solve the levels it named and every
    /// lake's spill in its raster (the lakes together: a lake passing under its level reopens).
    Raw(LKey, Option<Arc<RawTile>>, Option<Vec<u8>>, Option<Checked>),
    /// A lake's round: the lake, the level, the tile, and the tile's spill for the lake (none where it holds, or where the
    /// solve answered nothing).
    Round(u32, i32, TileKey, Option<i32>),
    /// A plain solve: the tile, its raw field and record, and every lake's spill in its raster.
    Plain(
        TileKey,
        Option<Arc<RawTile>>,
        Option<Vec<u8>>,
        Vec<(u32, i32)>,
    ),
    /// A finished tile, made now or read back; none where nine raw fields gave none, or where the stored record does
    /// not decode.
    Finished(LKey, Option<Box<Finished>>),
    /// ★ A 16 m tile's plants record's bytes (B386–B391), none where the tile did not read.
    Plants(TileKey, Option<Vec<u8>>),
    /// The tiles that the far lakes' list lacks, and those of the advance; none where the walk panicked.
    LakeTiles(Option<BTreeSet<LKey>>),
    AheadTiles(Option<AheadTiles>),
}

/// The tiles of the advance: in the order that they are popped in, and all of them.
type AheadTiles = (Vec<TileKey>, BTreeSet<TileKey>);

/// What a worker reads: the body, its lattice, its artifact, and each level's numbers.
struct Ctx {
    body: BodyDefinition,
    lattice: MacroLattice,
    artifact: Arc<Artifact>,
    /// ★ THE BEDROCK VIEW the 128 m solves and the lakes' bookkeeping read (ruling B122; `l1::bedrock_view`): the artifact
    /// with each lake record's laid rock taken off its row, made once per world version under [`OutletRule::Deltas`]; the
    /// artifact itself under every other rule. The reach and the 16 m level read the rows the client reads.
    bed: Arc<Artifact>,
    /// The 128 m level's numbers and the 16 m level's.
    geoms: [LevelGeom; 2],
    /// ★ B214's try: every node's mountain share, read once per world version (`asset_forms::shares`), when the try is on.
    form_shares: Option<Vec<f32>>,
    /// ★ THE ALLUVIAL FILL'S BENCH (ruling B253, `VD_BENCH_FILL`): the bedrock (the bedrock view's rows less each node's
    /// active fill) and each node's fill, metres — read once per world version from the column file the switch names.
    fill: Option<(Arc<Artifact>, Arc<Vec<f32>>)>,
    /// Whether the fill's top is the smooth one ([`crate::lowland_fill::smooth_top`]).
    smooth: bool,
    /// ★ WHAT THE SOLVES READ FROM THE BODY'S CLIMATE RECORD (found 2026-12-22): set once, when the record is held — or
    /// when the body is known to have none. Unset while the record is still being computed, and then no tile is solved
    /// (the pass's `before_climate`): a channel's water comes from the record's seasons, so a tile solved before the
    /// record would be stored for good, under the same key, with other channels than its neighbours solved after it. ★
    /// `None` in it: the climate never comes in this life of the shard ([`FineClimate::lose`]).
    climate: std::sync::OnceLock<Option<ClimateLaws>>,
}

/// The laws read from the climate record ([`Ctx::climate`]); each is `None` where the body has no record, or its words
/// leave it out.
struct ClimateLaws {
    /// ★ THE RIVERS' LAWS' INPUTS (the rivers' bench, B341): the climate record, its wet climate, the node law's words and the year.
    rivers: Option<RiversCtx>,
    /// ★ THE PLANTS' LAWS (rulings B386–B391): their laws read once from the climate record and the charter, and the substance
    /// words the client's reads too (the census's one system age, B179 Q1's named interim).
    plants: Option<PlantsCtx>,
}

/// What the plants' records read (B386–B391).
struct PlantsCtx {
    laws: Arc<vd_terrain::plants::field::FieldLaws>,
    words: vd_terrain::substance::SubstanceWords,
}

/// The climate record and what the rivers' seasons read from it (B341).
struct RiversCtx {
    record: Arc<vd_terrain::sea_wind::SeaWind>,
    wet: vd_terrain::substance::WetClimate,
    words: vd_terrain::substance::SubstanceWords,
    year_s: f64,
}

impl Ctx {
    fn geom(&self, level: FineLevel) -> LevelGeom {
        match level {
            FineLevel::L1 => self.geoms[0],
            FineLevel::L2 => self.geoms[1],
        }
    }

    /// ★ WHAT THE SOLVES READ FROM THE BODY'S CLIMATE, once it is known: its record is held, or the body has none.
    /// Until then no tile is solved ([`Ctx::climate`]); the stored tiles are read back and served all the same.
    fn laws(&self) -> Option<&ClimateLaws> {
        self.climate.get()?.as_ref()
    }

    /// The rivers' laws, once the climate is held (none for a body without one).
    fn rivers(&self) -> Option<&RiversCtx> {
        self.laws()?.rivers.as_ref()
    }

    /// The plants' laws, once the climate is held (none for a body without one).
    fn plants(&self) -> Option<&PlantsCtx> {
        self.laws()?.plants.as_ref()
    }

    /// Whether no 16 m tile of the body can ever have plants: its climate is known, and gives the plants no laws.
    /// (While the climate is owed, and where it is lost, nobody knows it: a stored plants record goes out.)
    fn has_no_plants(&self) -> bool {
        self.laws().is_some_and(|laws| laws.plants.is_none())
    }
}

/// ★ THE REALM'S DISK, AS THE GROUND'S OWN THREADS READ IT (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (b)): the
/// reading handle of the realm's store. A shard with no store has none, and its tick reads what there is.
#[derive(Clone, Debug, bevy_ecs::prelude::Resource)]
pub struct GroundDisk(pub vd_io_prod::store::StoreReader);

/// ★ THE DOOR THE BODY'S CLIMATE COMES IN BY (found 2026-12-22): the realm's shard lands its climate record here once —
/// with the other sources where the store held it, else on the tick a record computed again over a stored world lands.
///
/// **Example.** A new build changes the climate record's version. The home planet's shard starts, reads its ground from
/// its store and serves it at once; a tile nobody solved yet waits. Eight minutes later the record is ready, it lands
/// here, and the waiting tiles are solved with their rivers — the same tiles every other start gives.
#[derive(Clone, bevy_ecs::prelude::Resource)]
pub struct FineClimate(Arc<Ctx>);

impl FineClimate {
    /// ★ THE CLIMATE NEVER COMES IN THIS LIFE OF THE SHARD (F8-15d, the third reader's point 2): the job that computes
    /// it ended with nothing, and the realm's next start computes it again. What the store holds is served as before.
    /// What nobody made is not waited for: the coarser ground is the final one there.
    ///
    /// **Example.** The climate's job panics on the home planet's computer. A player logs in over a valley that nobody
    /// ever saw: they stand on the 8 km ground there, and walk. Before, they stood still for as long as that computer
    /// ran.
    pub fn lose(&self) {
        let _ = self.0.climate.set(None);
    }

    /// Whether the climate never comes in this life of the shard.
    #[must_use]
    pub fn is_lost(&self) -> bool {
        matches!(self.0.climate.get(), Some(None))
    }

    /// The body's climate record and the words it was solved from, or `None` for a body that has no climate. The first
    /// landing stands.
    pub fn land(
        &self,
        climate: Option<(
            Arc<vd_terrain::sea_wind::SeaWind>,
            vd_terrain::solve::SolveWords,
        )>,
    ) {
        let started = std::time::Instant::now();
        let (body, sea_m) = (&self.0.body, self.0.artifact.sea_m);
        let plants = climate.as_ref().and_then(|(record, words)| {
            let sub = vd_terrain::substance::SubstanceWords {
                age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
                ..vd_terrain::substance::SubstanceWords::of(words)
            };
            vd_terrain::plants::field::FieldLaws::new(body, record, (words, &sub), sea_m).map(
                |laws| PlantsCtx {
                    laws: Arc::new(laws),
                    words: sub,
                },
            )
        });
        // ★ The rivers' bench (B341): its switches set before the first solve; the record's seasons where the law is asked.
        let rivers_on =
            crate::lowland_fill::rivers_bench() & vd_terrain::fine::carve::RIVERS_HYDRAULICS != 0;
        let rivers = climate.filter(|_| rivers_on).and_then(|(record, words)| {
            let sub = vd_terrain::substance::SubstanceWords::of(&words);
            vd_terrain::substance::WetClimate::new(&record, &sub).map(|wet| RiversCtx {
                record,
                wet,
                words: sub,
                year_s: words.year_s as f64,
            })
        });
        let laws = ClimateLaws { rivers, plants };
        tracing::info!(
            rivers = laws.rivers.is_some(),
            plants = laws.plants.is_some(),
            millis = started.elapsed().as_secs_f64() * 1000.0,
            first = self.0.climate.get().is_none(),
            "the fine tiles' laws are read from the body's climate: their solves begin (B341, B386–B391)"
        );
        let _ = self.0.climate.set(Some(laws));
    }
}

/// A solved raster (its side, heights, water map and narrower rivers' shares) as a raw tile's three fields and its record.
fn raw_of(
    key: TileKey,
    geom: LevelGeom,
    (side, quarters, water, share, links): (
        usize,
        Vec<i32>,
        Vec<i32>,
        Vec<u8>,
        Vec<vd_terrain::fine::river_list::ListLink>,
    ),
) -> (RawTile, Option<Vec<u8>>) {
    let (level, wet) = water_planes(&water, &share);
    let planes = [
        raw_field(key, geom, side, quarters),
        raw_field(key, geom, side, level),
        raw_field(key, geom, side, wet),
    ];
    // A solve without a river list keeps the older record byte for byte (`encode_raw_rivers`).
    let record = vd_terrain::fine::tile::encode_raw_rivers(
        &planes[0],
        &planes[1].v,
        &planes[2].v,
        geom.shift,
        &links,
    );
    (RawTile { planes, links }, record)
}

/// ★ A FINISHED 128 m TILE'S FAR ROWS (ruling B116 part 2): its nodes under or beside a lake, folded from its levels
/// (`vd_terrain::fine::far::tile_far_nodes`); none for a 16 m tile.
fn far_rows_of(ctx: &Ctx, (level, key): LKey, levels: &WaterLevels) -> Vec<FarNode> {
    if level != FineLevel::L1 {
        return Vec::new();
    }
    let none = BTreeMap::new();
    let waters = Waters::new(&ctx.lattice, &ctx.bed, &none);
    let keep = |n: u32| {
        waters.under_lake(n)
            || ctx
                .lattice
                .neighbours(n)
                .into_iter()
                .any(|m| m != vd_terrain::macro_lattice::NO_NODE && waters.under_lake(m))
    };
    tile_far_nodes(
        key,
        levels,
        ctx.geom(FineLevel::L1),
        &ctx.lattice,
        ctx.artifact.sea_m,
        keep,
    )
}

/// ★ THE TILES OF THE FAR LAKES (ruling B116 part 2) that the list lacks: every 128 m tile that holds a node under or
/// beside a lake which is not among the nodes `known` (in their order), the ones that the list has a row of.
///
/// ONE WALK OVER EVERY NODE OF THE BODY, so a worker makes it, as [`ahead_tiles`]. The tick made both before F8-15d:
/// RUN 0.43 s on the home planet, once in its computer's life, when the first player's picture asks for its ground.
fn lake_tiles(ctx: &Ctx, known: &[u32]) -> BTreeSet<LKey> {
    let none = BTreeMap::new();
    let waters = Waters::new(&ctx.lattice, &ctx.bed, &none);
    let mut keep = BTreeSet::new();
    for node in 0..ctx.bed.rows.len() as u32 {
        if waters.under_lake(node) {
            keep.insert(node);
            for m in ctx.lattice.neighbours(node) {
                if m != vd_terrain::macro_lattice::NO_NODE {
                    keep.insert(m);
                }
            }
        }
    }
    let shift = FineLevel::L1.tile_nodes_shift();
    let tile = |node: &u32| {
        let (face, ni, nj) = ctx.lattice.split(*node);
        let (tx, ty) = (ni >> shift, nj >> shift);
        (FineLevel::L1, TileKey { face, tx, ty })
    };
    let lacks = keep
        .iter()
        .filter(|node| known.binary_search(node).is_err());
    lacks.map(tile).collect()
}

/// ★ THE TILES OF THE ADVANCE (B215 step 2): every 128 m tile of the body holding a node over the sea or under it by
/// less than [`AHEAD_SHALLOW_M`], and the coast's ring round them, ordered by the angle from `anchor`. One walk over
/// every node of the body ([`lake_tiles`]).
fn ahead_tiles(ctx: &Ctx, anchor: TileKey) -> AheadTiles {
    let (lattice, artifact) = (&ctx.lattice, &ctx.artifact);
    let shift = FineLevel::L1.tile_nodes_shift();
    let floor = i32::from(artifact.sea_m) - AHEAD_SHALLOW_M;
    let mut all = BTreeSet::new();
    for (node, row) in artifact.rows.iter().enumerate() {
        if i32::from(row.z_m) > floor {
            let (face, i, j) = lattice.split(node as u32);
            all.insert(TileKey {
                face,
                tx: i >> shift,
                ty: j >> shift,
            });
        }
    }
    // ★ THE COAST'S RING (2026-12-19, the descent's straight coasts; the owner: "Solve the ring"): every tile beside a
    // land or shallow one on its face is solved too — MEASURED (`examples/coast_tiles.rs`): 5 849 km of the home
    // planet's coast lay on a solved tile's edge facing an unsolved sea tile (the solved ground's land against the 8 km
    // rows' sea, a straight 64 km line); with the ring every coast lies inside solved ground and the rows begin out in
    // open water — MEASURED after the advance: 61 332 stored tiles, 0 km of coast on such an edge, no unsolved tile
    // beside a stored one holding land.
    let on_face = 0..((lattice.edge + (1 << shift) - 1) >> shift) as i32;
    let around = |t: &TileKey| {
        let t = *t;
        (-1..=1).flat_map(move |dy| {
            (-1..=1).map(move |dx| TileKey {
                tx: t.tx + dx,
                ty: t.ty + dy,
                ..t
            })
        })
    };
    let ring = all.iter().flat_map(around);
    let ring: Vec<TileKey> = ring
        .filter(|t| on_face.contains(&t.tx) & on_face.contains(&t.ty))
        .collect();
    all.extend(ring);
    let centre = |t: &TileKey| -> [f64; 3] {
        let half = 1 << (shift - 1);
        let d = lattice.direction(lattice.index(
            t.face,
            (t.tx << shift) + half,
            (t.ty << shift) + half,
        ));
        let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let mut a = centre(&anchor);
    // ★ THE ADVANCE'S REGION (2026-12-10, ruling B377, the owner: "Region first"): `VD_ADVANCE_AT=x,y,z` (a point in
    // the body's frame, metres) anchors the advance at the tile nearest it and `VD_ADVANCE_RADIUS_KM=r` keeps only the
    // tiles whose centre lies within `r` of it along the ground — a run's control, never the product's.
    if let Some((at, radius_km)) = advance_region() {
        let len = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt();
        let dir = [at[0] / len, at[1] / len, at[2] / len];
        let cos_max = (radius_km * 1_000.0 / len).cos();
        all.retain(|t| {
            let c = centre(t);
            dir[0] * c[0] + dir[1] * c[1] + dir[2] * c[2] >= cos_max
        });
        a = dir;
    }
    let mut order: Vec<(f64, TileKey)> = all
        .iter()
        .map(|t| {
            let c = centre(t);
            (a[0] * c[0] + a[1] * c[1] + a[2] * c[2], *t)
        })
        .collect();
    // The farthest first in the list, so the nearest is popped first.
    order.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    (order.into_iter().map(|(_, t)| t).collect(), all)
}

/// ★ THE GAME'S 128 m SOLVE of `key` under `levels` — or, behind B214's try (`VD_TRY_FORMS`), the same solve with the owner's
/// mountains as the start of its transient erosion ([`crate::asset_forms`]).
fn solve_game(
    ctx: &Ctx,
    key: TileKey,
    levels: &BTreeMap<u32, i32>,
) -> Option<vd_terrain::fine::l1::L1Tile> {
    match (crate::asset_forms::try_forms(), ctx.form_shares.as_deref()) {
        (Some(t), Some(shares)) => {
            let salt = ctx.artifact.digest()[1];
            let at = |d: &vd_terrain::fine::delaunay::Dir| {
                let (share, shape, _) =
                    crate::asset_forms::at(t, &ctx.lattice, shares, salt, None, d);
                (share, shape, t.years)
            };
            let form = vd_terrain::fine::l1::TransientForm {
                at: &at,
                step_years: t.step_years,
                step_growth: vd_terrain::fine::l1::TRANSIENT_STEP_GROWTH,
                rebuild_every: 1,
            };
            vd_terrain::fine::l1::solve_l1_levels_transient(
                &ctx.body,
                &ctx.lattice,
                &ctx.bed,
                key,
                GAME_RULE,
                levels,
                &form,
            )
        }
        _ => match &ctx.fill {
            // ★ THE WORLD MOVE (ruling B350): the 128 m channels by the rivers' laws, the seasons from the climate record, on the
            // alluvial fill laid back over the bedrock where the world holds one.
            fill if ctx.rivers().is_some() => {
                let r = ctx.rivers()?;
                let seasons = vd_terrain::fine::hydraulics::RecordSeasons {
                    wet: &r.wet,
                    record: &r.record,
                    artifact: &ctx.artifact,
                    lattice: &ctx.lattice,
                    words: r.words,
                };
                let laws = vd_terrain::fine::hydraulics::RiverLaws {
                    seasons: &seasons,
                    year_s: r.year_s,
                };
                match fill {
                    Some((bedrock, thickness)) => {
                        let at = |n: u32| {
                            vd_terrain::Gf::from_f64(f64::from(
                                thickness.get(n as usize).copied().unwrap_or(0.0),
                            ))
                        };
                        let alluvial = vd_terrain::fine::l1::AlluvialFill {
                            top: &ctx.bed,
                            thickness_m: &at,
                            smooth: ctx.smooth,
                        };
                        vd_terrain::fine::l1::solve_l1_rivers(
                            &ctx.body,
                            &ctx.lattice,
                            bedrock,
                            key,
                            GAME_RULE,
                            levels,
                            Some(&alluvial),
                            &laws,
                        )
                    }
                    None => vd_terrain::fine::l1::solve_l1_rivers(
                        &ctx.body,
                        &ctx.lattice,
                        &ctx.bed,
                        key,
                        GAME_RULE,
                        levels,
                        None,
                        &laws,
                    ),
                }
            }
            // ★ THE ALLUVIAL FILL'S BENCH (B253): the bedrock solved, the fill laid back over it.
            Some((bedrock, thickness)) => {
                let at = |n: u32| {
                    vd_terrain::Gf::from_f64(f64::from(
                        thickness.get(n as usize).copied().unwrap_or(0.0),
                    ))
                };
                let fill = vd_terrain::fine::l1::AlluvialFill {
                    top: &ctx.bed,
                    thickness_m: &at,
                    smooth: ctx.smooth,
                };
                vd_terrain::fine::l1::solve_l1_fill(
                    &ctx.body,
                    &ctx.lattice,
                    bedrock,
                    key,
                    GAME_RULE,
                    levels,
                    &fill,
                )
            }
            None => solve_l1_levels(&ctx.body, &ctx.lattice, &ctx.bed, key, GAME_RULE, levels),
        },
    }
}

/// ★ ONE JOB'S WORK, the same on any thread and any host.
fn work(ctx: &Ctx, job: Job) -> Answer {
    // ★ B246's bench switch read (and the generator's set) before the first solve on this host.
    let _ = crate::asset_forms::structure_bench();
    match job {
        Job::LakeTiles(known) => Answer::LakeTiles(Some(lake_tiles(ctx, &known))),
        Job::AheadTiles(anchor) => Answer::AheadTiles(Some(ahead_tiles(ctx, anchor))),
        Job::Plants(key, book, threads) => plants_work(ctx, (key, threads), &book),
        Job::Round(lake, level, key, others) => {
            let mut levels = (*others).clone();
            levels.insert(lake, level);
            // The lakes' spill search stays on the steady solve (B214's try changes only the tiles drawn) — but under the
            // alluvial fill's bench on the filled ground the final solve reads (B253: the fill lays rock beside the lakes, so
            // a spill found on the unfilled ground is not the final raster's, and the lake reopens at every final solve).
            let solved = if ctx.fill.is_some() {
                solve_game(ctx, key, &levels)
            } else {
                solve_l1_levels(&ctx.body, &ctx.lattice, &ctx.bed, key, GAME_RULE, &levels)
            };
            let spill =
                solved.and_then(|t| t.spills.iter().find(|&&(l, _)| l == lake).map(|&(_, p)| p));
            Answer::Round(lake, level, key, spill)
        }
        Job::Plain(key) => {
            let geom = ctx.geom(FineLevel::L1);
            let none = BTreeMap::new();
            match solve_game(ctx, key, &none) {
                Some(t) => {
                    let spills = t.spills.clone();
                    let (raw, record) = raw_of(
                        key,
                        geom,
                        (t.side, t.quarters, t.water, t.river_share, t.links),
                    );
                    Answer::Plain(key, Some(Arc::new(raw)), record, spills)
                }
                None => Answer::Plain(key, None, None, Vec::new()),
            }
        }
        Job::Solve(lk @ (level, key), book, levels) => {
            let geom = ctx.geom(level);
            let mut checked = None;
            let raster = match (level, book) {
                (FineLevel::L1, _) => solve_game(ctx, key, &levels).map(|t| {
                    checked = Some((Arc::clone(&levels), t.spills));
                    (t.side, t.quarters, t.water, t.river_share, t.links)
                }),
                (FineLevel::L2, Some(book)) => match ctx.rivers() {
                    // ★ THE RIVERS' BENCH (B341): the 16 m channels by the rivers' laws, the seasons from the climate record.
                    Some(r) => {
                        let seasons = vd_terrain::fine::hydraulics::RecordSeasons {
                            wet: &r.wet,
                            record: &r.record,
                            artifact: &ctx.artifact,
                            lattice: &ctx.lattice,
                            words: r.words,
                        };
                        let laws = vd_terrain::fine::hydraulics::RiverLaws {
                            seasons: &seasons,
                            year_s: r.year_s,
                        };
                        let mut beds =
                            vd_terrain::fine::refine::BedLaw::new(&ctx.body, ctx.artifact.sea_m);
                        beds.rock_by_kind = true;
                        vd_terrain::fine::l2::solve_l2_rivers(
                            &ctx.body,
                            &ctx.lattice,
                            &ctx.artifact,
                            &book,
                            key,
                            GAME_RULE,
                            Some(&beds),
                            None,
                            Some(&laws),
                        )
                    }
                    None => solve_l2_with(
                        &ctx.body,
                        &ctx.lattice,
                        &ctx.artifact,
                        &book,
                        key,
                        GAME_RULE,
                    ),
                }
                .map(|t| (t.side, t.quarters, t.water, t.river_share, t.links)),
                (FineLevel::L2, None) => None,
            };
            match raster.map(|r| raw_of(key, geom, r)) {
                Some((raw, record)) => Answer::Raw(lk, Some(Arc::new(raw)), record, checked),
                None => Answer::Raw(lk, None, None, None),
            }
        }
        Job::LoadRaw(lk @ (level, key), bytes) => Answer::Raw(
            lk,
            decode_raw_water(&bytes, key, ctx.geom(level)).and_then(|planes| {
                Some(Arc::new(RawTile {
                    planes,
                    links: vd_terrain::fine::tile::decode_raw_river_list(&bytes)?,
                }))
            }),
            None,
            None,
        ),
        Job::Finish(lk @ (level, _), block) => {
            let geom = ctx.geom(level);
            let slots: [Option<(TileKey, &Field)>; 9] =
                std::array::from_fn(|k| block[k].as_ref().map(|(t, f)| (*t, &f[0])));
            let plane = |p: usize| -> [Option<&Field>; 9] {
                std::array::from_fn(|k| block[k].as_ref().map(|(_, f)| &f[p]))
            };
            // ★ THE RUN-ON FOLD (ruling B377): a 128 m tile's levels 2–5 carry the count of their finest cells in each
            // run-on class, routed over the finished square and its neighbours' finished ground round it
            // ([`FinishedRound`]) — and its FAR WORDS are made from the same ground (ruling B399); the 16 m level's
            // records keep the older forms.
            let (levels, fold, words) = match level {
                FineLevel::L1 => {
                    let ring = vd_terrain::plants::far_words::words_ring(1usize << geom.shift);
                    match finish_round(slots, plane(1), plane(2), geom, ring as i64) {
                        Some(round) => {
                            let (fold, words) = (round.runon_fold(), far_words_of(ctx, &round));
                            (Some(round.levels), Some(fold), words)
                        }
                        None => (None, None, None),
                    }
                }
                FineLevel::L2 => (finish_water(slots, plane(1), plane(2), geom), None, None),
            };
            // ★ THE FINISHED TILE'S RIVER LIST (B341 step 2): the nine raw lists joined by each cell's raster; none where no raw
            // solve has one (the record then the older form, byte for byte).
            let links = if block.iter().flatten().any(|(_, f)| !f.links.is_empty()) {
                vd_terrain::fine::finish::square_picks(
                    slots,
                    geom,
                    vd_terrain::fine::river_list::FINISH_RING,
                )
                .map(|picks| {
                    let raws: [Option<&[vd_terrain::fine::river_list::ListLink]>; 9] =
                        std::array::from_fn(|k| block[k].as_ref().map(|(_, f)| f.links.as_slice()));
                    vd_terrain::fine::river_list::finish(raws, &picks, lk.1, geom.side(), geom.n)
                })
                .unwrap_or_default()
            } else {
                Vec::new()
            };
            let out = levels.and_then(|levels| {
                match &fold {
                    Some(fold) => vd_terrain::fine::tile::encode_water_levels_runon(
                        &levels, geom.ts, &links, fold,
                    ),
                    None => {
                        vd_terrain::fine::tile::encode_water_levels_rivers(&levels, geom.ts, &links)
                    }
                }
                .map(|record| finished_of(ctx, lk, record.into(), levels, true))
            });
            let out = out.map(|mut tile| {
                tile.words = words;
                tile
            });
            Answer::Finished(lk, out)
        }
        Job::LoadFinished(lk @ (level, _), record) => {
            let ts = ctx.geom(level).ts;
            let levels = decode_water_levels(&record, level).filter(|(t, _)| *t == ts);
            let out = levels.map(|(_, levels)| finished_of(ctx, lk, record, levels, false));
            Answer::Finished(lk, out)
        }
    }
}

/// A finished tile's record with what the tick keeps of it, all of it worked out on the worker; the word of its ground
/// where the tile was made now.
fn finished_of(
    ctx: &Ctx,
    key: LKey,
    record: Arc<[u8]>,
    levels: WaterLevels,
    is_new: bool,
) -> Box<Finished> {
    Box::new(Finished {
        word: if is_new {
            crate::body_ground::word_of(&record)
        } else {
            0
        },
        far: far_rows_of(ctx, key, &levels),
        rivers: rivers_of(&record),
        levels,
        record,
        words: None,
    })
}

/// ★ THE FINE WORK'S METER (send-ahead's first step, 2026-10-13): what the work did since the shard last read it, and
/// where it stands now — so a fast flight shows whether its late tiles wait for a SOLVE (the backlog grows) or for the
/// WIRE (the backlog stays empty while the client builds on the rough ground). Shared, so the shard program reads it
/// after it hands the work to the sim; counters only, nothing reads them back into the work.
///
/// **Example.** A hull at 20 km/s over the belt: each pace line says how many tiles of the work's window wait to be
/// made, and how many tiles the workers solved or read back from the store in the last five seconds.
#[derive(Debug, Default)]
pub struct FineMeter {
    /// Raw tiles solved since the last read, and their wall nanoseconds summed.
    pub raw_solved: AtomicU64,
    pub raw_solve_nanos: AtomicU64,
    /// Raw records read back from the store since the last read.
    pub raw_loaded: AtomicU64,
    /// Tiles finished from their nine raw fields since the last read, and their wall nanoseconds summed.
    pub finished_made: AtomicU64,
    pub finish_nanos: AtomicU64,
    /// Finished records read back from the store since the last read.
    pub finished_loaded: AtomicU64,
    /// ★ The plants' records made since the last read, and their wall nanoseconds summed (B386–B391).
    pub plants_made: AtomicU64,
    pub plants_nanos: AtomicU64,
    /// Now (since F8-15d): the tiles that this tick's reasons ask for, those of them that wait (the backlog), and the
    /// jobs in flight. The reasons are a short window of what lacks, so neither says how much lacks in all.
    pub reasons: AtomicU64,
    pub backlog: AtomicU64,
    pub in_flight: AtomicU64,
    /// ★ How many records the disk read, in this life of the shard, that left the memory before anybody took them (F8-17a, rule (u)): nought, or some memory is too
    /// small for what is asked for.
    pub untaken: AtomicU64,
}

/// A finished tile's river list.
type TileRivers = Vec<vd_terrain::fine::river_list::ListLink>;

/// ★ THE TILE'S RIVER LIST, DECODED ON THE WORKER (B360, 2026-12-05): the list the record carries, for the book to hold — its
/// channels built only at their first read ([`FineBook::insert_rivers`]). MEASURED: built on the tick at every landing, the
/// channels took 94 % of the home planet's tick (400–650 ms against 20 ms); then built EAGERLY on the worker (the first cure),
/// every tile the shard read back kept its channels — ~2 000 tiles' worth, the shard's heap 20 GB in a minute (2026-12-07, 76 149
/// blocks of ~260 KB), though the shard reads a tile's heights only under a parked child. None where the record holds no list.
fn rivers_of(record: &[u8]) -> Option<TileRivers> {
    vd_terrain::fine::tile::decode_river_list(record).filter(|l| !l.is_empty())
}

/// ★ A 16 m TILE'S PLANTS RECORD (B386–B391): its plane and its plants by the law (`vd_terrain::plants::record`), coded.
fn plants_work(ctx: &Ctx, (key, threads): (TileKey, usize), book: &FineBook) -> Answer {
    let bytes = ctx.plants().and_then(|p| {
        let mut field = vd_terrain::plants::field::LawField::new(
            Arc::clone(&p.laws),
            (&ctx.lattice, &*ctx.artifact),
            p.words,
            ctx.artifact.sea_m,
        );
        vd_terrain::plants::record::make(&mut field, &ctx.body, book, (key, threads))
            .and_then(|r| vd_terrain::plants::record::encode(&r))
    });
    Answer::Plants(key, bytes)
}

/// ★ A 128 m TILE'S FAR WORDS AT ITS FINISH (ruling B399: the planet's shard computes them;
/// `vd_terrain::plants::far_words::words_at_finish`): what a far rung draws at each of its cells, from the ground the
/// finish draws. `None` for a body without the plants' laws or the rock record, or where the row cannot be made (said
/// once a tile: such a tile serves its far copies by the older reading).
fn far_words_of(ctx: &Ctx, round: &FinishedRound) -> Option<Vec<u8>> {
    let plants = ctx.plants()?;
    let columns = vd_terrain::structure::LazyRecord::of(&ctx.artifact, &ctx.lattice)?;
    let outcrop = vd_terrain::structure::OutcropLaws::of(&ctx.body);
    let mut field = vd_terrain::plants::field::LawField::new(
        Arc::clone(&plants.laws),
        (&ctx.lattice, &*ctx.artifact),
        plants.words,
        ctx.artifact.sea_m,
    );
    let words =
        vd_terrain::plants::far_words::words_at_finish(&mut field, (&columns, &outcrop), round);
    if words.is_none() {
        tracing::warn!(tile = ?round.key, "a finished tile's far words could not be made");
    }
    words
}

/// What a job answers when it gives nothing: the laws refuse the tile, or its record does not read.
fn nothing_from(job: &Job) -> Answer {
    match job {
        Job::Solve(key, ..) | Job::LoadRaw(key, _) => Answer::Raw(*key, None, None, None),
        Job::Round(lake, level, tile, _) => Answer::Round(*lake, *level, *tile, None),
        Job::Plain(tile) => Answer::Plain(*tile, None, None, Vec::new()),
        Job::Finish(key, _) | Job::LoadFinished(key, _) => Answer::Finished(*key, None),
        Job::Plants(tile, ..) => Answer::Plants(*tile, None),
        Job::LakeTiles(_) => Answer::LakeTiles(None),
        Job::AheadTiles(_) => Answer::AheadTiles(None),
    }
}

/// ★ A JOB THAT PANICS GIVES NOTHING, AND ITS WORKER GOES ON (F8-15d; the step 1 plan's §3.122): its tile is refused,
/// as one that the laws cannot make, and the coarser ground stands there.
///
/// WHY. The thread died with its job before: the tile waited for ever, and after as many such tiles as there are
/// threads no ground of the realm was made any more. RUN: on a body of 167 km the 128 m solve panics in its
/// triangulation, and four threads were gone after four tiles.
fn guarded_work(ctx: &Ctx, job: Job, meter: &FineMeter) -> Answer {
    let (nothing, label) = (nothing_from(&job), job_label(&job));
    let made = std::panic::AssertUnwindSafe(|| timed_work(ctx, job, meter));
    std::panic::catch_unwind(made).unwrap_or_else(|_| {
        tracing::error!(job = %label, "a job of the ground's work panicked: its tile is refused");
        nothing
    })
}

/// [`work`], timed into `meter` by the job's kind.
fn timed_work(ctx: &Ctx, job: Job, meter: &FineMeter) -> Answer {
    let (done, nanos) = match &job {
        Job::Solve(..) | Job::Round(..) | Job::Plain(..) => {
            (&meter.raw_solved, Some(&meter.raw_solve_nanos))
        }
        Job::LoadRaw(..) => (&meter.raw_loaded, None),
        Job::Finish(..) => (&meter.finished_made, Some(&meter.finish_nanos)),
        Job::LoadFinished(..) => (&meter.finished_loaded, None),
        Job::Plants(..) => (&meter.plants_made, Some(&meter.plants_nanos)),
        // (Once each in a shard's life: no pace line needs them.)
        Job::LakeTiles(_) | Job::AheadTiles(_) => return work(ctx, job),
    };
    // (A run's reading, `VD_DEBUG_FINE_JOBS=1`: each job's kind and tile as it starts, its seconds as it ends.)
    let label = debug_fine_jobs().then(|| job_label(&job));
    if let Some(l) = &label {
        tracing::info!(job = %l, "fine job starts");
    }
    let started = std::time::Instant::now();
    let answer = work(ctx, job);
    if let Some(nanos) = nanos {
        nanos.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if let Some(l) = &label {
        tracing::info!(job = %l, s = started.elapsed().as_secs_f64(), "fine job ends");
    }
    done.fetch_add(1, Ordering::Relaxed);
    answer
}

/// The run's `VD_DEBUG_FINE_JOBS=1` (2026-12-07: which tile's job never ends), read once.
fn debug_fine_jobs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_DEBUG_FINE_JOBS").is_ok_and(|v| v.trim() == "1"))
}

/// A job's kind and tile, for the run's reading.
fn job_label(job: &Job) -> String {
    match job {
        Job::Solve(k, ..) => format!("solve {k:?}"),
        Job::Round(lake, level, t, _) => format!("round lake {lake} level {level} {t:?}"),
        Job::Plain(t) => format!("plain {t:?}"),
        Job::LoadRaw(k, ..) => format!("load raw {k:?}"),
        Job::Finish(k, _) => format!("finish {k:?}"),
        Job::LoadFinished(k, _) => format!("load finished {k:?}"),
        Job::Plants(k, ..) => format!("plants {k:?}"),
        Job::LakeTiles(_) => "the tiles of the far lakes".to_owned(),
        Job::AheadTiles(k) => format!("the tiles of the advance from {k:?}"),
    }
}

/// The workers: threads on a channel, or none (the work runs at submission, on the tick's thread — the Tier-A rig's
/// shape, as the artifact's `InlineWorker`).
enum Pool {
    Threads {
        jobs: crossbeam_channel::Sender<Job>,
        answers: crossbeam_channel::Receiver<Answer>,
    },
    Inline {
        done: Vec<Answer>,
    },
}

/// A tile's job in flight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Flight {
    /// It reads a stored record back.
    stored: bool,
    /// A lake reopened since it began, so it was given what is no longer so: its answer is thrown away.
    void: bool,
}

/// The provider's moving parts.
struct State {
    pool: Pool,
    /// The records as the tick reads them: the store, and what it does not show yet.
    shelf: Shelf,
    /// The raw tiles that the last tick's tiles are finished from.
    raw: BTreeMap<LKey, Arc<RawTile>>,
    /// ★ THE FINISHED TILES THAT A SOLVE OR A PLANTS RECORD READS, decoded: the 128 m book and the 16 m book. And the
    /// tiles that the last tick asked for there, here or not yet: an answer joins a book only where its tile is among
    /// them.
    books: [Arc<FineBook>; 2],
    hold: BTreeSet<LKey>,
    /// Work in flight: `(tile, finished?)`; and the plants' records that are being made, each with whether it is void.
    in_flight: BTreeMap<(LKey, bool), Flight>,
    plants_flight: BTreeMap<TileKey, bool>,
    /// How many of the two walks over every node are being made ([`lake_tiles`], [`ahead_tiles`]).
    walks: usize,
    /// Tiles whose solve or finish answered nothing: `(tile, finished?)`; and those whose plants can never be made.
    refused: BTreeSet<(LKey, bool)>,
    plants_refused: BTreeSet<TileKey>,
    /// ★ THE LAKES (ruling B115): each lake's settled fine level, the lakes in their rounds, the round solves in flight,
    /// the lakes the store does not hold, and two caches — each 128 m tile's domain lakes, each lake's tiles.
    lake_level: BTreeMap<u32, i32>,
    rounds: BTreeMap<u32, Round>,
    round_flight: BTreeSet<(u32, TileKey)>,
    /// ★ THE TILES' PLAIN SOLVES (every lake at its 8 km word): the spills of every lake in the raster — round 0 of
    /// each of them at once; the raw tile and its record, which are the tile's final raw where every lake of its domain
    /// holds its 8 km word, while a tile is finished from it; those in flight; and the lakes settled since the store
    /// last took them.
    plain: BTreeMap<TileKey, Vec<(u32, i32)>>,
    plain_raw: BTreeMap<TileKey, (Arc<RawTile>, Option<Vec<u8>>)>,
    plain_flight: BTreeSet<TileKey>,
    settled: Vec<(u32, i32)>,
    /// ★ THE FAR LAKES (ruling B116 part 2): whether the store was asked for the list; whether the walk is owed that
    /// says which lake tiles it lacks (a worker's, [`lake_tiles`]), and whether it is done; the lake tiles still to
    /// fold — the realm's idle work, after every tile a view reads; the rows (each node under or beside a lake, folded
    /// on the workers), and whether they changed since the list was written; and the list's wire parts, the last one
    /// that was whole.
    far_asked: bool,
    far_owed: bool,
    far_walked: bool,
    advance: BTreeSet<LKey>,
    far_rows: BTreeMap<u32, FarNode>,
    far_new: bool,
    far_parts: Option<Arc<[Bytes]>>,
    lakes_unstored: BTreeSet<u32>,
    tile_lakes: BTreeMap<TileKey, Arc<BTreeSet<u32>>>,
    lake_tiles: BTreeMap<u32, Arc<BTreeSet<TileKey>>>,
    /// ★ THE ADVANCE CALCULATION (B215 step 2): whether it began, where the list of its tiles is owed from (a worker
    /// makes it first, [`ahead_tiles`]), its tiles still to serve (the nearest to the first view
    /// LAST, so the next is popped), every tile of its domain, those done, and those it serves now (idle work, after every
    /// tile a view reads and the far lakes).
    ahead_started: bool,
    ahead_owed: Option<TileKey>,
    ahead: Vec<TileKey>,
    ahead_all: BTreeSet<TileKey>,
    ahead_done: BTreeSet<TileKey>,
    ahead_window: Vec<TileKey>,
    /// The raw tiles beside a tile of it that is done: those that it needs no more leave the store.
    raws_go: BTreeSet<LKey>,
}

impl State {
    /// The far lakes' list, of the rows as they stand.
    fn far_record(&self) -> Vec<u8> {
        let rows: Vec<FarNode> = self.far_rows.values().copied().collect();
        encode_far_nodes(&rows)
    }
}

/// ★ THE FAR WORDS' RUN CONTROL ON THE SHARD (ruling B399): `VD_FAR_WORDS=0` sends the run-on fold as before them — a bench's
/// control (the pictures' "before" in a session of its own), never the product's.
fn far_words_served() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_WORDS").is_ok_and(|v| v.trim() == "0"))
}

/// ★ A LEVELS' RECORD WITH THE TILE'S FAR WORDS (ruling B399, SL6: "Yes, replace run-on (Recommended)"): the record's far levels
/// each carry their words' block from the tile's stored row in place of the run-on fold
/// ([`vd_terrain::fine::tile::with_far_words`]); `None` where the row is of another version or misses a far level the record holds.
fn far_words_range(range: &[u8], row: &[u8]) -> Option<Vec<u8>> {
    let (lo, blocks) = vd_terrain::plants::far_words::tile_blocks(row)?;
    vd_terrain::fine::tile::with_far_words(range, &|k| {
        blocks.get(k.checked_sub(lo)? as usize).map(|b| b.to_vec())
    })
}

/// A book's slot in [`State::books`].
fn slot(level: FineLevel) -> usize {
    match level {
        FineLevel::L1 => 0,
        FineLevel::L2 => 1,
    }
}

/// ★ THE PROVIDER over one realm's artifact (see the module's head).
pub struct FineWork {
    realm: RealmId,
    ctx: Arc<Ctx>,
    /// Each level's input word (the 128 m level's, the 16 m level's).
    inputs: [u64; 2],
    /// The places that a view reads, by what the artifact's head states (rulings B55, B87): the gateway makes the same
    /// rules off the head, so both name the same places.
    rules: PlaceRules,
    /// How many jobs run at a time: the workers, or one where the work runs on the tick's own thread.
    threads: usize,
    /// The two run's controls ([`live_solves_held`], [`advance_on`]). (That a tile waits for the body's climate is
    /// [`Ctx::climate`], and no control.)
    solves_held: bool,
    advances: bool,
    /// ★ The ground under the realm's own bodies, which the realm's ground reads.
    bodies: Arc<BodyGround>,
    state: Mutex<State>,
    meter: Arc<FineMeter>,
}

impl FineWork {
    /// A provider over `artifact` with `threads` workers (none: the work runs on the tick's thread). `None` where the
    /// body has no lattice, its rung-7 cells do not nest in its nodes, or the level does not apply to it. It serves the
    /// stored tiles at once and solves none until the body's climate lands ([`FineWork::climate`]).
    #[must_use]
    pub fn new(
        realm: RealmId,
        body: BodyDefinition,
        artifact: Arc<Artifact>,
        threads: usize,
    ) -> Option<FineWork> {
        let facts = WorldFacts::of(&artifact, &body.macro_lattice()?);
        FineWork::of(realm, body, artifact, facts, threads)
    }

    /// ★ The same over an artifact whose `facts` are known (F8-17a, rule (h)).
    #[must_use]
    pub fn of(
        realm: RealmId,
        body: BodyDefinition,
        artifact: Arc<Artifact>,
        facts: WorldFacts,
        threads: usize,
    ) -> Option<FineWork> {
        let lattice = body.macro_lattice()?;
        let geoms = [
            LevelGeom::of(FineLevel::L1, &body, &lattice)?,
            LevelGeom::of(FineLevel::L2, &body, &lattice)?,
        ];
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, artifact.sea_m)?;
        let mut finer = FineBook::new(FineLevel::L2, &body, &lattice, artifact.sea_m)?;
        // ★ R2: the books resolve a held river list's points by the body's own rule (the channels every read cuts).
        book.set_points_seed(body.seed());
        finer.set_points_seed(body.seed());
        if !vd_terrain::fine::read::applies(artifact.sea_m) {
            return None;
        }
        let head_band = (facts.drawn_m.0, facts.drawn_m.1, artifact.sea_m);
        let levels = artifact.pyramid.len() as u32;
        let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
        let rules = PlaceRules::of(&body, head_band, levels, pixel_rad)?;
        let bodies = BodyGround::new(&body, &lattice, artifact.sea_m, rules.clone(), threads > 0)?;
        let bed = if GAME_RULE == OutletRule::Deltas {
            Arc::new(vd_terrain::fine::l1::bedrock_view(&artifact, &lattice))
        } else {
            Arc::clone(&artifact)
        };
        let form_shares = crate::asset_forms::try_forms()
            .map(|_| crate::asset_forms::shares(&lattice, &artifact));
        // ★ THE ALLUVIAL FILL (B253, B256): the bench's column file, else the world's own record (a generator-30 world).
        let (fill, bench_fill) = crate::lowland_fill::of_world(&lattice, &bed, threads);
        let has_fill = fill.is_some() & bench_fill;
        let smooth = crate::lowland_fill::smooth_top(fill.is_some() & !bench_fill);
        // ★ The hillslope bench's switches set in the generator before the first solve on this host (B253).
        let _ = crate::lowland_fill::hillslope_bench();
        let ctx = Arc::new(Ctx {
            body,
            lattice,
            artifact: Arc::clone(&artifact),
            bed,
            geoms,
            form_shares,
            fill,
            smooth,
            climate: std::sync::OnceLock::new(),
        });
        let meter = Arc::new(FineMeter::default());
        let pool = if threads == 0 {
            Pool::Inline { done: Vec::new() }
        } else {
            let (jobs, job_rx) = crossbeam_channel::unbounded::<Job>();
            let (answer_tx, answers) = crossbeam_channel::unbounded::<Answer>();
            for k in 0..threads {
                let (rx, tx, ctx) = (job_rx.clone(), answer_tx.clone(), Arc::clone(&ctx));
                let meter = Arc::clone(&meter);
                std::thread::Builder::new()
                    .name(format!("fine-solve-{k}"))
                    .spawn(move || {
                        // ★ BELOW THE TICK AND THE WINDOW (ruling B91): a fine tile's solve takes only the cores
                        // nobody else needs, and so would any helper a step of it starts.
                        vd_terrain::par::adopt_start_step(
                            crate::thread_class::lower_to_solve_class,
                        );
                        // The provider dropped (the shard shut down): the channel closes and the thread ends.
                        for job in rx.iter() {
                            if tx.send(guarded_work(&ctx, job, &meter)).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("a fine worker spawns");
            }
            Pool::Threads { jobs, answers }
        };
        Some(FineWork {
            realm,
            ctx,
            // ★ B214's try keys its own tiles (`crate::asset_forms::salt`; the plain word without the switch).
            inputs: [
                crate::lowland_fill::salt(
                    crate::asset_forms::salt(input_word_of(FineLevel::L1, facts.digest)),
                    has_fill,
                    false,
                ),
                crate::lowland_fill::salt(
                    crate::asset_forms::salt(input_word_of(FineLevel::L2, facts.digest)),
                    has_fill,
                    true,
                ),
            ],
            rules,
            threads: threads.max(1),
            solves_held: live_solves_held(),
            advances: advance_on(),
            bodies: Arc::new(bodies),
            state: Mutex::new(State {
                pool,
                shelf: Shelf::default(),
                raw: BTreeMap::new(),
                books: [Arc::new(book), Arc::new(finer)],
                hold: BTreeSet::new(),
                in_flight: BTreeMap::new(),
                plants_flight: BTreeMap::new(),
                walks: 0,
                refused: BTreeSet::new(),
                plants_refused: BTreeSet::new(),
                lake_level: BTreeMap::new(),
                rounds: BTreeMap::new(),
                round_flight: BTreeSet::new(),
                plain: BTreeMap::new(),
                plain_raw: BTreeMap::new(),
                plain_flight: BTreeSet::new(),
                settled: Vec::new(),
                far_asked: false,
                far_owed: false,
                far_walked: false,
                advance: BTreeSet::new(),
                far_rows: BTreeMap::new(),
                far_new: false,
                far_parts: None,
                lakes_unstored: BTreeSet::new(),
                tile_lakes: BTreeMap::new(),
                lake_tiles: BTreeMap::new(),
                ahead_started: false,
                ahead_owed: None,
                ahead: Vec::new(),
                ahead_all: BTreeSet::new(),
                ahead_done: BTreeSet::new(),
                ahead_window: Vec::new(),
                raws_go: BTreeSet::new(),
            }),
            meter,
        })
    }

    /// ★ From now on threads of its own read what the store's memory does not hold (F8-17a, §3.127, rule (b)); before, and
    /// in a rig, the tick reads it itself.
    pub fn reads_by(&self, rows: &vd_io_prod::store::StoreReader) {
        self.lock().shelf.reads_by(reader::Reader::of(rows));
        self.bodies.reads_by(rows);
    }

    /// The door the body's climate lands by ([`FineClimate`]): no tile is solved before it.
    #[must_use]
    pub fn climate(&self) -> FineClimate {
        FineClimate(Arc::clone(&self.ctx))
    }

    /// The work's meter, shared (see [`FineMeter`]).
    #[must_use]
    pub fn meter(&self) -> Arc<FineMeter> {
        Arc::clone(&self.meter)
    }

    /// How far the work stands: raw tiles held, finished tiles in the books, jobs in flight — a reading for the log and
    /// the bench.
    #[must_use]
    pub fn progress(&self) -> (usize, usize, usize) {
        let state = self.lock();
        let held = state.books.iter().map(|book| book.held().0).sum();
        (state.raw.len(), held, state.in_flight.len())
    }

    /// The ground under the realm's own bodies, which the realm's ground reads (ruling B81 Q6; F8-15d).
    #[must_use]
    pub fn bodies(&self) -> Arc<BodyGround> {
        Arc::clone(&self.bodies)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn at(&self, (level, key): LKey, finished: bool) -> FineAt {
        FineAt {
            form: if finished {
                FineForm::Finished
            } else {
                FineForm::Raw
            },
            input: self.inputs[slot(level)],
            level: level.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        }
    }

    /// ★ A 16 m tile's plants record's place in the store (B386–B391): [`FineForm::Plants`] under the plants' input word — the 16 m
    /// level's with the plants' law's version folded, so a new law never serves an old record.
    fn plants_at(&self, key: TileKey) -> FineAt {
        FineAt {
            form: FineForm::Plants,
            input: vd_seed::digest::fnv1a_u64(
                self.inputs[slot(FineLevel::L2)],
                u64::from(vd_terrain::plants::record::PLANTS_VERSION),
            ),
            level: FineLevel::L2.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        }
    }

    /// ★ A tile's far copies' place in the store (B215 step 2): the 128 m level's input word, [`FineForm::Far`].
    fn far_at(&self, (level, key): LKey) -> FineAt {
        reader::far_of(&self.at((level, key), true))
    }

    /// ★ A 128 m tile's far words' place in the store (ruling B399): [`FineForm::FarWords`] under the tile's own input word.
    fn words_at(&self, (level, key): LKey) -> FineAt {
        FineAt {
            form: FineForm::FarWords,
            ..self.at((level, key), true)
        }
    }

    /// ★ THE ADVANCE BEGINS (B215 step 2), once a view names a tile or the realm keeps the ground under a parked child
    /// (2026-11-23): the list of its tiles is owed ([`ahead_tiles`]) from `anchor`: the first view's nearest tile, else
    /// (nobody looking) the first tile under a parked child. Never in a run whose solves are held: it could make
    /// nothing.
    fn ahead_begin(&self, state: &mut State, anchor: Option<LKey>) {
        let begins = self.advances & !self.solves_held & !state.ahead_started;
        let Some(anchor) = anchor.filter(|_| begins) else {
            return;
        };
        state.ahead_started = true;
        state.ahead_owed = Some(self.holder(anchor).1);
    }

    /// One of the two walks over every node begins.
    fn begin_walk(&self, state: &mut State, job: Job) {
        state.walks += 1;
        Self::submit(state, &self.ctx, &self.meter, job);
    }

    /// ★ THE ADVANCE'S TILES ARE HERE. Where the walk panicked there is no advance in this life of the shard.
    fn land_ahead_tiles(state: &mut State, tiles: Option<AheadTiles>) {
        state.walks -= 1;
        (state.ahead, state.ahead_all) = tiles.unwrap_or_default();
        tracing::info!(
            tiles = state.ahead.len(),
            "the advance calculation begins: every land and shallow 128 m tile, the nearest first, kept as far copies (B215 step 2)"
        );
    }

    /// A lake's fine level's place in the store (ruling B115; [`LAKE_LEVEL_AT`]).
    fn lake_at(&self, lake: u32) -> FineAt {
        FineAt {
            form: FineForm::Raw,
            input: self.inputs[0],
            level: LAKE_LEVEL_AT,
            face: 0,
            tx: lake,
            ty: 0,
        }
    }

    /// ★ THE LAKE LEVELS A 128 m TILE'S SOLVE NAMES (ruling B115): `Ok` with the lakes of the tile's domain whose fine level
    /// is not their 8 km word, once every lake there has settled; `Err` with the lakes still in their rounds, and with none
    /// while the disk is asked for a level. A level the store holds is read back; a lake it does not hold starts its
    /// rounds.
    fn tile_levels(
        &self,
        state: &mut State,
        store: Option<&dyn Store>,
        key: TileKey,
        how: How,
    ) -> Result<BTreeMap<u32, i32>, Vec<u32>> {
        let none = BTreeMap::new();
        let waters = Waters::new(&self.ctx.lattice, &self.ctx.bed, &none);
        let lakes = Arc::clone(
            state
                .tile_lakes
                .entry(key)
                .or_insert_with(|| Arc::new(waters.domain_lakes(key))),
        );
        let (mut levels, mut waiting) = (BTreeMap::new(), Vec::new());
        let mut is_asked = false;
        for &lake in lakes.iter() {
            if !state.lake_level.contains_key(&lake) && !state.lakes_unstored.contains(&lake) {
                let at = self.lake_at(lake);
                match state.shelf.whole(store, &at, how) {
                    Said::Here(record) => {
                        if let [LAKE_LEVEL_FORM, a, b, c, d] = *record {
                            let level = i32::from_le_bytes([a, b, c, d]);
                            state.lake_level.insert(lake, level);
                        } else {
                            state.shelf.spoil(&at, "it is no lake's level");
                            state.lakes_unstored.insert(lake);
                        }
                    }
                    Said::Gone => {
                        state.lakes_unstored.insert(lake);
                    }
                    Said::Asked => {
                        is_asked = true;
                        continue;
                    }
                }
            }
            let word = waters.lake_level_q(lake);
            match state.lake_level.get(&lake) {
                Some(&level) => {
                    if level != word {
                        levels.insert(lake, level);
                    }
                }
                None => {
                    state.rounds.entry(lake).or_insert_with(|| Round {
                        level: word,
                        n: 0,
                        got: BTreeMap::new(),
                    });
                    state
                        .lake_tiles
                        .entry(lake)
                        .or_insert_with(|| Arc::new(waters.lake_tiles(lake)));
                    waiting.push(lake);
                }
            }
        }
        if is_asked {
            Err(Vec::new())
        } else if waiting.is_empty() {
            Ok(levels)
        } else {
            Err(waiting)
        }
    }

    /// The jobs in flight: raw and finished work, the lakes' rounds, the plain solves and the plants.
    fn busy(state: &State) -> usize {
        state.in_flight.len()
            + state.round_flight.len()
            + state.plain_flight.len()
            + state.plants_flight.len()
            + state.walks
    }

    /// ★ A LAKE'S ROUND IS IN (ruling B115, form (a′)): once every tile of the lake has answered, the lowest spill lowers
    /// the level and the tiles are solved again, until it holds (or the bound ends it at the lowest spill found); a settled
    /// level waits for the store in `settled`.
    fn advance(state: &mut State, lake: u32) {
        let all = state.lake_tiles.get(&lake).map_or(0, |t| t.len());
        let Some(round) = state.rounds.get_mut(&lake) else {
            return;
        };
        if round.got.len() < all {
            return;
        }
        let next = round
            .got
            .values()
            .flatten()
            .copied()
            .fold(round.level, i32::min);
        if next == round.level || round.n + 1 >= LAKE_ROUND_BOUND {
            state.rounds.remove(&lake);
            state.lake_level.insert(lake, next);
            state.settled.push((lake, next));
        } else {
            round.level = next;
            round.n += 1;
            round.got.clear();
        }
    }

    /// The lakes of a final raster that pass under the level its solve named (their 8 km word where it named none), with the
    /// lowest pass of each.
    fn passes_under(&self, levels: &BTreeMap<u32, i32>, spills: &[(u32, i32)]) -> Vec<(u32, i32)> {
        let none = BTreeMap::new();
        let waters = Waters::new(&self.ctx.lattice, &self.ctx.bed, &none);
        let mut out: BTreeMap<u32, i32> = BTreeMap::new();
        for &(lake, pass) in spills {
            let named = levels
                .get(&lake)
                .copied()
                .unwrap_or_else(|| waters.lake_level_q(lake));
            if pass < named {
                let e = out.entry(lake).or_insert(pass);
                *e = (*e).min(pass);
            }
        }
        out.into_iter().collect()
    }

    /// ★ THE OTHER LAKES A ROUND NAMES (the lakes together, 2026-10-19): every other lake of the tile's domain whose settled
    /// level is not its 8 km word. MEASURED before (the owner's window, a 595 m wall of water at a tile corner): a lake's
    /// rounds named that lake alone, so lake 4687251 found no pass at −136 m while its neighbour stood at its 8 km word;
    /// the neighbour's fine level (−731 m) eroded its former floor into valleys, and in the final solve the lake passed at
    /// −549 m — two tiles' solves then gave one valley two waters.
    fn others_of(&self, state: &mut State, tile: TileKey, lake: u32) -> BTreeMap<u32, i32> {
        let none = BTreeMap::new();
        let waters = Waters::new(&self.ctx.lattice, &self.ctx.bed, &none);
        let lakes = Arc::clone(
            state
                .tile_lakes
                .entry(tile)
                .or_insert_with(|| Arc::new(waters.domain_lakes(tile))),
        );
        lakes
            .iter()
            .filter(|&&m| m != lake)
            .filter_map(|&m| {
                let level = *state.lake_level.get(&m)?;
                (level != waters.lake_level_q(m)).then_some((m, level))
            })
            .collect()
    }

    /// Hands out a lake's round while threads are free: round 0 reads each tile's plain solve (and asks once for each plain
    /// solve not made yet, for every lake at once) where no other lake of the tile's domain stands lowered, a later round
    /// (or a round 0 beside a lowered lake) solves the tile with the lake at its level and the others at theirs.
    fn round_work(&self, state: &mut State, lake: u32, threads: usize) {
        let (Some((level, n)), Some(tiles)) = (
            state.rounds.get(&lake).map(|r| (r.level, r.n)),
            state.lake_tiles.get(&lake).map(Arc::clone),
        ) else {
            return;
        };
        for &tile in tiles.iter() {
            if state
                .rounds
                .get(&lake)
                .is_none_or(|r| r.got.contains_key(&tile))
            {
                continue;
            }
            let others = self.others_of(state, tile, lake);
            if n == 0
                && others.is_empty()
                && let Some(spills) = state.plain.get(&tile)
            {
                let spill = spills.iter().find(|&&(l, _)| l == lake).map(|&(_, p)| p);
                if let Some(round) = state.rounds.get_mut(&lake) {
                    round.got.insert(tile, spill);
                }
                continue;
            }
            if Self::busy(state) >= threads {
                continue;
            }
            if n == 0 && others.is_empty() {
                if state.plain_flight.insert(tile) {
                    Self::submit(state, &self.ctx, &self.meter, Job::Plain(tile));
                }
            } else if state.round_flight.insert((lake, tile)) {
                Self::submit(
                    state,
                    &self.ctx,
                    &self.meter,
                    Job::Round(lake, level, tile, Arc::new(others)),
                );
            }
        }
        Self::advance(state, lake);
    }

    /// The far lake list's wire parts: the record cut at the coast's size, each a `BulkMsg::ArtifactLakes`.
    fn far_parts_of(&self, record: &[u8]) -> Arc<[Bytes]> {
        let parts = record.len().div_ceil(COAST_PART_BYTES).max(1);
        (0..parts)
            .map(|part| {
                let start = (part * COAST_PART_BYTES).min(record.len());
                let end = (start + COAST_PART_BYTES).min(record.len());
                let msg = BulkMsg::ArtifactLakes {
                    realm: self.realm,
                    part: part as u32,
                    parts: parts as u32,
                    bytes: record[start..end].to_vec(),
                };
                vd_sim::io::bytes(
                    postcard::to_allocvec(&msg).expect("a closed wire enum serializes"),
                )
            })
            .collect()
    }

    /// ★ THE FAR LAKES' LIST IS READ BACK (ruling B116 part 2), once, on the first tick with the realm's store: the one
    /// that the store keeps under this fine input word. It is offered as it is. Then a worker says which lake tiles it
    /// lacks: every one where the store has none; those round a lake that drained shortly before the shard's last life
    /// ended ([`tick::Pass::far_list_goes`]); as a rule none.
    ///
    /// ★ THE SAME ROW HOLDS THE PLANET'S WHOLE FAR GROUND where the tool made it (ruling B398,
    /// `examples/far_ground.rs`): a row for each solved node, the lakes' among them, one bit for each solved tile, and
    /// the far forests. That record is the tool's: it is offered as it stands, no lake tile is folded for a list, and
    /// so no list ever takes its place. A lake that settles at another level after the tool ran keeps the older one in
    /// it, until the tool runs again.
    ///
    /// **Example.** The home planet's computer starts. A pilot at 3 000 km sees the far ground with its forests at
    /// once.
    fn far_read(&self, state: &mut State, store: Option<&dyn Store>) {
        let Some(store) = store.filter(|_| !state.far_asked) else {
            return;
        };
        state.far_asked = true;
        let stored = store.get(&far_lakes_key(self.inputs[0]));
        let form = stored.as_deref().and_then(|record| record.first());
        let is_ground = form == Some(&FAR_GROUND_FORM);
        let rows = stored.as_deref().and_then(decode_far_nodes);
        state.far_parts = stored
            .filter(|_| is_ground | rows.is_some())
            .map(|record| self.far_parts_of(&record));
        let rows = rows.into_iter().flatten();
        state.far_rows = rows.map(|row| (row.node, row)).collect();
        // (A run's control, `VD_FINE_SOLVES=held`: no far lakes' idle work either — the list read back where stored,
        // else none.
        // ★ And none is written: such a run stored an EMPTY list, which every later run read back, READ in the code.)
        state.far_owed = !self.solves_held & !is_ground;
        tracing::info!(
            stored = state.far_parts.is_some(),
            is_ground,
            nodes = state.far_rows.len(),
            "the store was asked for the list of the far lakes (ruling B116) or the far ground (ruling B398)"
        );
    }

    /// ★ THE LAKE TILES THAT THE FAR LIST LACKS ARE HERE: they join the realm's idle work. ★ Where the walk panicked
    /// there is NO new list, and never an empty one: the store would keep that one, and every later life of the shard
    /// would read it back.
    fn land_lake_tiles(state: &mut State, tiles: Option<BTreeSet<LKey>>) {
        state.walks -= 1;
        let Some(tiles) = tiles else {
            return;
        };
        tracing::info!(
            tiles = tiles.len(),
            "the lake tiles that the far list lacks join the realm's idle work (ruling B116)"
        );
        state.advance.extend(tiles);
        state.far_walked = true;
    }

    /// ★ ONE LAKE TILE FOLDED (ruling B116 part 2): its kept nodes' rows from its finished levels; the list is whole when the
    /// last lake tile is folded.
    fn far_fold(state: &mut State, key: LKey, rows: Vec<FarNode>) {
        if !state.advance.remove(&key) {
            return;
        }
        for row in rows {
            state.far_new |= state.far_rows.insert(row.node, row) != Some(row);
        }
    }

    /// The nodes that a 128 m tile holds.
    fn nodes_of(&self, (_, key): LKey) -> impl Iterator<Item = u32> {
        let side = 1i32 << FineLevel::L1.tile_nodes_shift();
        let (i0, j0) = (key.tx * side, key.ty * side);
        let node = move |i, j| self.ctx.lattice.index(key.face, i, j);
        (0..side).flat_map(move |j| (0..side).map(move |i| node(i0 + i, j0 + j)))
    }

    /// The tiles around `key` (NW … SE) on any face, at its level; none past a cube corner (B2's face-edge cut: every
    /// tile finishes).
    fn block_of(&self, (level, key): LKey) -> [Option<LKey>; 9] {
        block_keys(key, self.ctx.geom(level)).map(|k| k.map(|k| (level, k)))
    }

    /// The 128 m tile over a tile's node: the tile itself on the 128 m level.
    fn holder(&self, (level, key): LKey) -> LKey {
        let down = match level {
            FineLevel::L1 => 0,
            FineLevel::L2 => FineLevel::L1.tile_nodes_shift(),
        };
        let holder = TileKey {
            tx: key.tx >> down,
            ty: key.ty >> down,
            ..key
        };
        (FineLevel::L1, holder)
    }

    /// ★ WHAT A 16 m RAW TILE'S SOLVE READS (ruling B95): the 3 × 3 block of finished 128 m tiles around the 128 m tile
    /// that holds its node — its 128 m flow reaches a few nodes past the node, never past that block.
    fn reads(&self, raw: LKey) -> Vec<LKey> {
        let block = self.block_of(self.holder(raw));
        block.into_iter().flatten().collect()
    }

    /// ★ THE 16 m TILES THAT A TILE'S PLANTS READ (rulings B386–B391; the plants' design §4): two rings round it on its
    /// face, itself among them — its plane and its neighbours' read their own rings.
    fn rings(&self, key: TileKey) -> Vec<LKey> {
        let geom = self.ctx.geom(FineLevel::L2);
        let on_face = 0..geom.n >> geom.ts;
        let ring = (-2..=2).flat_map(|dy| (-2..=2).map(move |dx| (dx, dy)));
        ring.map(|(dx, dy)| TileKey {
            tx: key.tx + dx,
            ty: key.ty + dy,
            ..key
        })
        .filter(|near| on_face.contains(&near.tx) & on_face.contains(&near.ty))
        .map(|near| (FineLevel::L2, near))
        .collect()
    }

    /// Hands `job` to the workers (or runs it, inline).
    fn submit(state: &mut State, ctx: &Ctx, meter: &FineMeter, job: Job) {
        match &mut state.pool {
            Pool::Threads { jobs, .. } => {
                let _ = jobs.send(job);
            }
            Pool::Inline { done } => done.push(timed_work(ctx, job, meter)),
        }
    }

    /// The answers landed since the last call.
    fn answers(state: &mut State) -> Vec<Answer> {
        match &mut state.pool {
            Pool::Threads { answers, .. } => answers.try_iter().collect(),
            Pool::Inline { done } => std::mem::take(done),
        }
    }
}

#[cfg(test)]
mod tests;
