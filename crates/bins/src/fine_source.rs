//! ★ THE FINE TILES' PROVIDER (the fine ground's way in, B2; rulings B81 Q2 and B85: the planet's shard solves, stores
//! and ships its finished 128 m tiles): the composition root's side of the sim's fine ship
//! ([`vd_sim::stub::fine_ship`]).
//!
//! - **The reasons** are the realm's own occupants (SL7): each tick the sim names the finished tiles each one's view
//!   reads, nearest first ([`FineTiles::want`]); the next tick's work follows those lists, interleaved by rank so a fast
//!   flier never starves a walker (the design's §4.1).
//! - **The work** runs on worker threads on the solve's share of the cores (`VD_SOLVE_CORES`, ruling B64), one tile a
//!   thread, never more in flight than threads, so the order always follows the newest reasons. A finished tile wants
//!   its 3 × 3 RAW solves (B85: a tile depends on its eight neighbours only — across a face's edge too, and seven at a
//!   cube corner); a raw solve or a finished tile already in
//!   the realm's store is read back, never solved again (a tile is a pure function of its inputs, §3.7).
//! - **The store** is the realm's own (`RealmStore`): each raw solve and each finished record as its part rows, keyed by
//!   the input word (the artifact's digest and the fine version), so a world change never serves an old tile.
//! - **The shard's own book** holds the finished tiles of its reasons, decoded, for its own ground read; what no reason
//!   names leaves memory (it stays in the store).
//!
//! - **Two levels, one machinery** (ruling B95): every map is keyed by the level and the tile; a 16 m tile is solved from
//!   the finished 128 m tiles this provider holds (its book), and only once the 3 × 3 block of 128 m tiles around its
//!   node is finished, so its solve never reads a hole.
//!
//! **Example.** A hull lands on the home planet's belt: the planet's shard names the 128 m tiles within its reach, the
//! workers read the stored ones and solve the rest nearest first, each tile finishes once its eight neighbours are raw,
//! and the finished record goes to the pilot in about thirteen parts; the 16 m tiles under the hull follow from them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::{Bytes, Store};
use vd_sim::stub::built_store::{
    COAST_PART_BYTES, FINE_PART_BYTES, FineAt, FineForm, delete_fine_record, far_lakes_key,
    read_fine_record, write_fine_record,
};
use vd_sim::stub::fine_ship::{FineName, FineTiles, NONE_HELD};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{Artifact, fine_needs};
use vd_terrain::fine::far::{FarNode, encode_far_nodes, tile_far_nodes};
use vd_terrain::fine::finish::block_keys;
use vd_terrain::fine::l1::{OutletRule, TileKey, Waters, solve_l1_levels};
use vd_terrain::fine::l2::solve_l2_with;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::stitch::Field;
use vd_terrain::fine::tile::{
    FinishedRound, WaterLevels, decode_raw_water, decode_water_levels, finish_round, finish_water,
    input_word_of, owes_runon_fold, raw_field, water_planes, water_range_cut, water_range_record,
};
use vd_terrain::macro_lattice::MacroLattice;
use vd_wire::channels::BulkMsg;

/// The 128 m level's number on the wire (`BulkMsg::FineTilePart::level`).
pub const LEVEL_L1: u8 = 1;

/// A tile of a level: the key every map of the work holds.
pub type LKey = (FineLevel, TileKey);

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

/// One lake's rounds (ruling B115, form (a′)): the level its tiles are solved at now, the round's number (round 0 at the
/// 8 km word reads the tiles' shared plain solves), and each tile's answer — its raster's spill for the lake, or none.
struct Round {
    level: i32,
    n: u32,
    got: BTreeMap<TileKey, Option<i32>>,
}

/// ★ A TILE'S PLAIN SOLVE (every lake at its 8 km word): the spills of every lake in its raster — round 0 of each of them
/// at once — and its raw field and record, which are the tile's final raw where every lake of its domain holds its 8 km
/// word.
struct Plain {
    spills: Vec<(u32, i32)>,
    raw: Option<(Arc<RawTile>, Option<Vec<u8>>)>,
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
    LoadRaw(LKey, Vec<u8>),
    /// Finish a tile from its nine raw fields (NW … SE; none past a cube corner).
    Finish(LKey, Block),
    /// Read a stored finished record back.
    LoadFinished(LKey, Vec<u8>),
    /// ★ A finished 16 m tile's plants record (rulings B386–B391): its plane and its plants by the law, on the 16 m book holding
    /// the tile and the tiles round it.
    Plants(TileKey, Arc<FineBook>, usize),
}

/// A 128 m final solve's check (the lakes together): the levels it named and every lake's spill in its raster.
type Checked = (Arc<BTreeMap<u32, i32>>, Vec<(u32, i32)>);

/// One answer: a raw field (and its record when freshly solved, to store), or a finished record and its levels (and
/// whether to store it).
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
    /// A finished tile: its record and levels (and whether to store it), and the far rows of its nodes under or beside a lake
    /// (ruling B116 part 2), folded on the worker so the tick only keeps them — and its river list, decoded on the worker too
    /// ([`rivers_of`]; its channels at their first read) — and a 128 m tile's far words' row, made with it ([`far_words_of`]).
    Finished(
        LKey,
        Option<(Vec<u8>, WaterLevels)>,
        bool,
        Vec<FarNode>,
        Option<TileRivers>,
        Option<Vec<u8>>,
    ),
    /// ★ A 16 m tile's plants record's bytes (B386–B391), none where the tile did not read.
    Plants(TileKey, Option<Vec<u8>>),
}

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
    /// ★ WHAT THE SOLVES READ FROM THE BODY'S CLIMATE RECORD (found 2026-12-22): set once, when the record is held — or when the body is
    /// known to have none. Unset while the record is still being computed, and then no tile is solved ([`Ctx::solves_held`]): a channel's
    /// water comes from the record's seasons, so a tile solved before the record would be stored for good, under the same key, with
    /// other channels than its neighbours solved after it.
    climate: std::sync::OnceLock<ClimateLaws>,
}

/// The laws read from the climate record ([`Ctx::climate`]); each is `None` where the body has no record, or its words leave it out.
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

    /// The rivers' laws, once the climate is held (none for a body without one).
    fn rivers(&self) -> Option<&RiversCtx> {
        self.climate.get()?.rivers.as_ref()
    }

    /// The plants' laws, once the climate is held (none for a body without one).
    fn plants(&self) -> Option<&PlantsCtx> {
        self.climate.get()?.plants.as_ref()
    }

    /// ★ WHETHER NO TILE MAY BE SOLVED NOW: the run's control ([`live_solves_held`]), or the body's climate record still owed
    /// ([`Ctx::climate`]). The stored tiles are read back and served all the same.
    fn solves_held(&self) -> bool {
        live_solves_held() || self.climate.get().is_none()
    }
}

/// ★ THE DOOR THE BODY'S CLIMATE COMES IN BY (found 2026-12-22): the realm's shard lands its climate record here once — with the other
/// sources where the store held it, else on the tick a record computed again over a stored world lands.
///
/// **Example.** A new build changes the climate record's version. The home planet's shard starts, reads its ground from its store and
/// serves it at once; a tile nobody solved yet waits. Eight minutes later the record is ready, it lands here, and the waiting tiles are
/// solved with their rivers — the same tiles every other start gives.
#[derive(Clone, bevy_ecs::prelude::Resource)]
pub struct FineClimate(Arc<Ctx>);

impl FineClimate {
    /// The body's climate record and the words it was solved from, or `None` for a body that has no climate. The first landing stands.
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
        let _ = self.0.climate.set(laws);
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
/// (`vd_terrain::fine::far::tile_far_nodes`); none for a 16 m tile or a tile that did not finish.
fn far_rows_of(ctx: &Ctx, (level, key): LKey, levels: Option<&WaterLevels>) -> Vec<FarNode> {
    let Some(levels) = levels.filter(|_| level == FineLevel::L1) else {
        return Vec::new();
    };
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
            // ★ THE RUN-ON FOLD (ruling B377): a 128 m tile's levels 2–5 carry the count of their finest cells in each run-on
            // class, routed over the finished square and its neighbours' finished ground round it ([`FinishedRound`]) — and its FAR
            // WORDS are made from the same ground (ruling B399); the 16 m level's records keep the older forms.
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
                .map(|record| (record, levels))
            });
            let far = far_rows_of(ctx, lk, out.as_ref().map(|(_, l)| l));
            let rivers = out.as_ref().and_then(|(record, _)| rivers_of(record));
            Answer::Finished(lk, out, true, far, rivers, words)
        }
        Job::LoadFinished(lk @ (level, _), bytes) => {
            let ts = ctx.geom(level).ts;
            let levels = decode_water_levels(&bytes, level)
                .filter(|(t, _)| *t == ts)
                .map(|(_, levels)| levels);
            let far = far_rows_of(ctx, lk, levels.as_ref());
            let rivers = levels.as_ref().and_then(|_| rivers_of(&bytes));
            // (A stored tile's words stand in the store beside it.)
            let levels = levels.map(|levels| (bytes, levels));
            Answer::Finished(lk, levels, false, far, rivers, None)
        }
    }
}

/// ★ THE FINE WORK'S METER (send-ahead's first step, 2026-10-13): what the work did since the shard last read it, and
/// where it stands now — so a fast flight shows whether its late tiles wait for a SOLVE (the backlog grows) or for the
/// WIRE (the backlog stays empty while the client builds on the rough ground). Shared, so the shard program reads it
/// after it hands the work to the sim; counters only, nothing reads them back into the work.
///
/// **Example.** A hull at 20 km/s over the belt: each pace line says how many named tiles have no finished record yet,
/// and how many tiles the workers solved or read back from the store in the last five seconds.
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
    /// Now: the tiles the reasons name, those a view reads whole with no finished record yet (the backlog: a far copy
    /// never starts a solve, so it is never in it), the jobs in flight.
    pub reasons: AtomicU64,
    pub backlog: AtomicU64,
    pub in_flight: AtomicU64,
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

/// ★ A STORED RECORD OWING THE RUN-ON FOLD REPLACED (ruling B377 §4): where the store holds a record at `at` of an older form,
/// `fresh` takes its place (staged; the caller commits) — a tile the advance made again keeps no older far copy or finished record
/// beside its new one. Whether it was replaced.
fn refresh_stale(store: &mut dyn Store, at: &FineAt, fresh: &[u8]) -> bool {
    match read_fine_record(store, at) {
        Ok(Some(old)) if owes_runon_fold(&old) => {
            write_fine_record(store, at, fresh);
            true
        }
        _ => false,
    }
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
/// `vd_terrain::plants::far_words::words_at_finish`): what a far rung draws at each of its cells, from the ground the finish draws.
/// `None` for a body without the plants' laws or the rock record, or where the row cannot be made (said once a tile: such a tile
/// serves its far copies by the older reading).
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
    }
}

/// The workers: threads on a channel, or none (the work runs at submission, on the tick's thread — the Tier-A rig's
/// shape, as the artifact's `InlineWorker`).
enum Pool {
    Threads {
        jobs: crossbeam_channel::Sender<Job>,
        answers: crossbeam_channel::Receiver<Answer>,
        threads: usize,
    },
    Inline {
        done: Vec<Answer>,
    },
}

/// The provider's moving parts.
struct State {
    pool: Pool,
    /// Held raw fields, finished records, their levels' wire parts as sessions asked for them (by the first level and the
    /// level past the last), and the shard's own book of finished levels.
    raw: BTreeMap<LKey, Arc<RawTile>>,
    finished: BTreeMap<LKey, Arc<Vec<u8>>>,
    wire: BTreeMap<(LKey, u8, u8), Arc<[Bytes]>>,
    /// The 128 m book and the 16 m book.
    books: [Arc<FineBook>; 2],
    /// ★ THE PLANTS' RECORDS HELD (B386–B391): a finished 16 m tile's record's bytes, the tiles whose record is being made, and
    /// those the store does not hold (made again, never read back).
    plants: BTreeMap<TileKey, Arc<Vec<u8>>>,
    plants_flight: BTreeSet<TileKey>,
    plants_unstored: BTreeSet<TileKey>,
    /// The 16 m tiles whose plants are wanted, the nearest first — those a view names whole and those within the standing trees'
    /// reach of a view (B393) — and the tiles two rings round them (held for their planes).
    plants_want: Vec<TileKey>,
    /// This tick's 16 m tiles within the standing trees' reach, by view, each list the nearest first ([`FineWork::want`]); and
    /// the last tick's merged list, kept while no view is stated anew.
    plants_named: Vec<Vec<TileKey>>,
    plants_near: Vec<TileKey>,
    plants_ring: BTreeSet<LKey>,
    /// The last logged reading: wanted, held, making, short of their ring, short of a thread.
    plants_reading: (usize, usize, usize, usize, usize),
    /// Each held record's pieces as the wire's parts, made once (dropped with the record).
    plants_wire: BTreeMap<(TileKey, u8), Arc<[Bytes]>>,
    /// The tiles that joined or left a book since the realm's ground last read it (ruling B81 Q6).
    book_changed: BTreeSet<LKey>,
    /// Work in flight: `(tile, finished?)`.
    in_flight: BTreeSet<(LKey, bool)>,
    /// Records the store does not hold: `(tile, finished?)`.
    unstored: BTreeSet<(LKey, bool)>,
    /// Tiles whose solve or finish answered nothing: `(tile, finished?)`.
    refused: BTreeSet<(LKey, bool)>,
    /// This tick's lists, by occupant, each tile with whether its view reads it WHOLE (level 0), and the merged order of
    /// the last with the tiles some view reads whole — served first; a far copy only when none of them waits (ruling B92).
    named: Vec<Vec<(LKey, u8)>>,
    reasons: Vec<LKey>,
    whole: BTreeSet<LKey>,
    /// Every tile some view names (whole or for its coarse copies): the rest of the reasons are the far lakes' idle work.
    viewed: BTreeSet<LKey>,
    /// ★ THE TILES UNDER THE REALM'S PARKED CHILDREN (2026-11-23, the stand's cure; [`GroundBook::keep`]): read whole and
    /// kept in the book after every tile a view names, with or without a viewer, so the realm stands its children on the
    /// ground every client draws there.
    kept: Vec<LKey>,
    /// ★ THE LAKES (ruling B115): each lake's settled fine level, the lakes in their rounds, the round solves in flight,
    /// the lakes the store does not hold, and two caches — each 128 m tile's domain lakes, each lake's tiles.
    lake_level: BTreeMap<u32, i32>,
    rounds: BTreeMap<u32, Round>,
    round_flight: BTreeSet<(u32, TileKey)>,
    /// The tiles' plain solves (their spills, and their raw while a served block may still take it as final), those in
    /// flight, and the lakes settled since the store last took them.
    plain: BTreeMap<TileKey, Plain>,
    plain_flight: BTreeSet<TileKey>,
    settled: Vec<(u32, i32)>,
    /// ★ THE FAR LAKES (ruling B116 part 2): whether the work began (the store read, or the lake tiles listed), the lake
    /// tiles still to fold — the realm's idle work, after every tile a view reads — the rows folded so far (each node under
    /// or beside a lake, folded on the workers), and the list's wire parts once whole.
    far_started: bool,
    advance: BTreeSet<LKey>,
    /// Every lake tile of the far list, so a tile finished again after a lake reopens is folded again.
    far_tiles: BTreeSet<LKey>,
    far_rows: BTreeMap<u32, FarNode>,
    far_parts: Option<Arc<[Bytes]>>,
    lakes_unstored: BTreeSet<u32>,
    tile_lakes: BTreeMap<TileKey, Arc<BTreeSet<u32>>>,
    lake_tiles: BTreeMap<u32, Arc<BTreeSet<TileKey>>>,
    /// ★ THE ADVANCE CALCULATION (B215 step 2): whether it began, its tiles still to serve (the nearest to the first view
    /// LAST, so the next is popped), every tile of its domain, those done, and those it serves now (idle work, after every
    /// tile a view reads and the far lakes).
    ahead_started: bool,
    ahead: Vec<TileKey>,
    ahead_all: BTreeSet<TileKey>,
    ahead_done: BTreeSet<TileKey>,
    ahead_window: Vec<TileKey>,
    /// Each named tile's finest level this tick (the least over the views), and the far copies held for the views (range
    /// records of the levels from [`FAR_FIRST_LEVEL`]).
    finest: BTreeMap<LKey, u8>,
    far_copies: BTreeMap<LKey, Arc<Vec<u8>>>,
    /// Tiles whose far copies the store does not hold (read once; a far record the advance writes leaves the set).
    far_unstored: BTreeSet<LKey>,
    /// ★ THE FAR WORDS (ruling B399): each named 128 m tile's stored words row (`vd_terrain::plants::far_words`), read once with the
    /// tile; `None` where the store holds none (the tile served as before). Sent in place of the run-on fold ([`far_words_range`]).
    far_words: BTreeMap<LKey, Option<Arc<Vec<u8>>>>,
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
    /// The head's three numbers the reach reads — the drawn ground's lowest and highest metres and the sea (rulings
    /// B55, B87): the gateway reads the same off the head, so both name the same tiles at the same levels.
    head_band: (i32, i32, i16),
    state: Arc<Mutex<State>>,
    meter: Arc<FineMeter>,
}

/// ★ THE BOOK AS THE REALM'S GROUND READS IT (ruling B81 Q6): the provider's own book, shared, and the tiles that joined or
/// left it since the last read — what the realm's parked children stand on.
pub struct GroundBook(Arc<Mutex<State>>);

impl GroundBook {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The 128 m book as it stands (a pointer: no tile is copied).
    #[must_use]
    pub fn book(&self) -> Arc<FineBook> {
        Arc::clone(&self.lock().books[0])
    }

    /// The 16 m book as it stands.
    #[must_use]
    pub fn finer(&self) -> Arc<FineBook> {
        Arc::clone(&self.lock().books[1])
    }

    /// The tiles that joined or left a book since the last call.
    #[must_use]
    pub fn take_changed(&self) -> Vec<LKey> {
        std::mem::take(&mut self.lock().book_changed)
            .into_iter()
            .collect()
    }

    /// ★ THE GROUND THE REALM'S CHILDREN STAND ON (2026-11-23, the stand's cure): `tiles` replace the kept set — each read
    /// whole and held in the book from the next tick, whether a view names it or not.
    pub fn keep(&self, tiles: Vec<LKey>) {
        self.lock().kept = tiles;
    }
}

impl FineWork {
    /// A provider over `artifact` with `threads` workers (none: the work runs on the tick's thread). `None` where the
    /// body has no lattice, its rung-7 cells do not nest in its nodes, or the level does not apply to it. It serves the stored
    /// tiles at once and solves none until the body's climate lands ([`FineWork::climate`]).
    #[must_use]
    pub fn new(
        realm: RealmId,
        body: BodyDefinition,
        artifact: Arc<Artifact>,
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
        let drawn = artifact.drawn_range_m(&lattice);
        let head_band = (drawn.0, drawn.1, artifact.sea_m);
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
                            if tx.send(timed_work(&ctx, job, &meter)).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("a fine worker spawns");
            }
            Pool::Threads {
                jobs,
                answers,
                threads,
            }
        };
        Some(FineWork {
            realm,
            ctx,
            // ★ B214's try keys its own tiles (`crate::asset_forms::salt`; the plain word without the switch).
            inputs: [
                crate::lowland_fill::salt(
                    crate::asset_forms::salt(input_word_of(FineLevel::L1, artifact.digest())),
                    has_fill,
                    false,
                ),
                crate::lowland_fill::salt(
                    crate::asset_forms::salt(input_word_of(FineLevel::L2, artifact.digest())),
                    has_fill,
                    true,
                ),
            ],
            head_band,
            state: Arc::new(Mutex::new(State {
                pool,
                raw: BTreeMap::new(),
                finished: BTreeMap::new(),
                wire: BTreeMap::new(),
                books: [Arc::new(book), Arc::new(finer)],
                plants: BTreeMap::new(),
                plants_flight: BTreeSet::new(),
                plants_unstored: BTreeSet::new(),
                plants_want: Vec::new(),
                plants_named: Vec::new(),
                plants_near: Vec::new(),
                plants_ring: BTreeSet::new(),
                plants_reading: (0, 0, 0, 0, 0),
                plants_wire: BTreeMap::new(),
                book_changed: BTreeSet::new(),
                in_flight: BTreeSet::new(),
                unstored: BTreeSet::new(),
                refused: BTreeSet::new(),
                named: Vec::new(),
                reasons: Vec::new(),
                whole: BTreeSet::new(),
                viewed: BTreeSet::new(),
                kept: Vec::new(),
                lake_level: BTreeMap::new(),
                rounds: BTreeMap::new(),
                round_flight: BTreeSet::new(),
                plain: BTreeMap::new(),
                plain_flight: BTreeSet::new(),
                settled: Vec::new(),
                far_started: false,
                advance: BTreeSet::new(),
                far_tiles: BTreeSet::new(),
                far_rows: BTreeMap::new(),
                far_parts: None,
                lakes_unstored: BTreeSet::new(),
                tile_lakes: BTreeMap::new(),
                lake_tiles: BTreeMap::new(),
                ahead_started: false,
                ahead: Vec::new(),
                ahead_all: BTreeSet::new(),
                ahead_done: BTreeSet::new(),
                ahead_window: Vec::new(),
                finest: BTreeMap::new(),
                far_copies: BTreeMap::new(),
                far_unstored: BTreeSet::new(),
                far_words: BTreeMap::new(),
            })),
            meter,
        })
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

    /// How far the work stands: raw fields held, finished tiles held, jobs in flight — a reading for the log and the
    /// bench.
    #[must_use]
    pub fn progress(&self) -> (usize, usize, usize) {
        let state = self.lock();
        (state.raw.len(), state.finished.len(), state.in_flight.len())
    }

    /// The shard's own book of finished 128 m tiles (its ground read), as it stands.
    #[must_use]
    pub fn book(&self) -> FineBook {
        (*self.lock().books[0]).clone()
    }

    /// The book as the realm's ground reads it (ruling B81 Q6).
    #[must_use]
    pub fn ground_book(&self) -> GroundBook {
        GroundBook(Arc::clone(&self.state))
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
    /// ★ WHETHER ONE OF `views` STANDS WITHIN THE STANDING TREES' REACH OF THE 16 m TILE `key` (the one call the gateway serves
    /// them by, [`vd_terrain::artifact::trees_within_of_head`]).
    fn trees_within(&self, key: TileKey, views: &[vd_wire::session_flow::ArtifactView]) -> bool {
        let views: Vec<([f64; 3], f64)> = views.iter().map(|v| (v.dir, v.radial_m)).collect();
        vd_terrain::artifact::trees_within_of_head(
            &self.ctx.body,
            self.head_band,
            (key.face.index(), key.tx as u32, key.ty as u32),
            &views,
        )
    }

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
        FineAt {
            form: FineForm::Far,
            ..self.at((level, key), true)
        }
    }

    /// ★ A 128 m tile's far words' place in the store (ruling B399): [`FineForm::FarWords`] under the tile's own input word.
    fn words_at(&self, (level, key): LKey) -> FineAt {
        FineAt {
            form: FineForm::FarWords,
            ..self.at((level, key), true)
        }
    }

    /// Whether every view naming `key` this tick reads only its far copies (none names it finer than [`FAR_FIRST_LEVEL`]).
    fn far_enough(state: &State, key: LKey) -> bool {
        key.0 == FineLevel::L1
            && state
                .finest
                .get(&key)
                .is_some_and(|&k| u32::from(k) >= FAR_FIRST_LEVEL)
    }

    /// ★ A TILE THE ADVANCE MAKES AGAIN (ruling B377 §4): a 128 m tile in the advance's window — its stored records absent, or
    /// owing the run-on fold.
    fn remakes(state: &State, key: LKey) -> bool {
        key.0 == FineLevel::L1 && state.ahead_window.contains(&key.1)
    }

    /// Whether a held record of `key` stands as its tile's (any record, but for a tile the advance makes again only one of the
    /// run-on form: an older one serves its views until the new one lands, and never stops the work).
    fn stands(state: &State, key: LKey, record: &[u8]) -> bool {
        !(Self::remakes(state, key) && owes_runon_fold(record))
    }

    /// ★ THE ADVANCE BEGINS (B215 step 2), once a view names a tile or the realm keeps the ground under a parked child
    /// (2026-11-23): every 128 m tile of the body holding a node over the sea or under it by less than [`AHEAD_SHALLOW_M`],
    /// ordered by the angle from the first view's nearest tile, else the first kept one (the nearest served first).
    fn ahead_begin(&self, state: &mut State, named: &[Vec<(LKey, u8)>]) {
        if state.ahead_started || !advance_on() {
            return;
        }
        // The first view's nearest 128 m tile, else (nobody looking) the first kept tile under a parked child.
        let Some((_, anchor)) = named
            .iter()
            .flatten()
            .map(|&(key, _)| key)
            .chain(state.kept.iter().copied())
            .find(|(level, _)| *level == FineLevel::L1)
        else {
            return;
        };
        state.ahead_started = true;
        let (lattice, artifact) = (&self.ctx.lattice, &self.ctx.artifact);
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
        // ★ THE COAST'S RING (2026-12-19, the descent's straight coasts; the owner: "Solve the ring"): every tile beside a land or
        // shallow one on its face is solved too — MEASURED (`examples/coast_tiles.rs`): 5 849 km of the home planet's coast lay on
        // a solved tile's edge facing an unsolved sea tile (the solved ground's land against the 8 km rows' sea, a straight 64 km
        // line); with the ring every coast lies inside solved ground and the rows begin out in open water — MEASURED after the
        // advance: 61 332 stored tiles, 0 km of coast on such an edge, no unsolved tile beside a stored one holding land.
        let tiles_per = ((lattice.edge + (1 << shift) - 1) >> shift) as i32;
        let ring: Vec<TileKey> = all
            .iter()
            .flat_map(|t| {
                (-1..=1).flat_map(move |dy| {
                    (-1..=1).map(move |dx| TileKey {
                        face: t.face,
                        tx: t.tx + dx,
                        ty: t.ty + dy,
                    })
                })
            })
            .filter(|t| t.tx >= 0 && t.ty >= 0 && t.tx < tiles_per && t.ty < tiles_per)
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
        // ★ THE ADVANCE'S REGION (2026-12-10, ruling B377, the owner: "Region first"): `VD_ADVANCE_AT=x,y,z` (a point in the
        // body's frame, metres) anchors the advance at the tile nearest it and `VD_ADVANCE_RADIUS_KM=r` keeps only the tiles
        // whose centre lies within `r` of it along the ground — a run's control, never the product's.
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
        state.ahead = order.into_iter().map(|(_, t)| t).collect();
        state.ahead_all = all;
        tracing::info!(
            tiles = state.ahead.len(),
            ?anchor,
            "the advance calculation begins: every land and shallow 128 m tile, the nearest first, kept as far copies (B215 step 2)"
        );
    }

    /// ★ THE ADVANCE'S WINDOW (B215 step 2): the tiles it serves now — the done and refused ones leave, and it refills to
    /// twice the threads from the list; a tile the store already holds finished or as far copies is done without work.
    fn ahead_serve(&self, state: &mut State, store: Option<&dyn Store>, threads: usize) {
        let done = |state: &State, t: TileKey| {
            state.ahead_done.contains(&t) || state.refused.contains(&((FineLevel::L1, t), true))
        };
        let window: Vec<TileKey> = state
            .ahead_window
            .iter()
            .copied()
            .filter(|&t| !done(state, t))
            .collect();
        state.ahead_window = window;
        let Some(store) = store else {
            return;
        };
        while state.ahead_window.len() < 2 * threads {
            let Some(t) = state.ahead.pop() else {
                break;
            };
            let key = (FineLevel::L1, t);
            // ★ A RECORD THAT OWES THE RUN-ON FOLD IS NOT DONE (ruling B377 §4): the advance solves its tile again — its heights
            // byte for byte, the input word and the fine version unchanged — and writes the run-on form.
            let held = [self.far_at(key), self.at(key, true)].iter().any(
                |at| matches!(read_fine_record(store, at), Ok(Some(r)) if !owes_runon_fold(&r)),
            );
            if held {
                state.ahead_done.insert(t);
                continue;
            }
            state.ahead_window.push(t);
        }
    }

    /// ★ AN ADVANCE TILE DONE (B215 step 2): marked, and every raw solve of its block whose nine finished tiles are all done
    /// (or outside the advance) dropped from the store — the advance's disk is its far copies and a front of raws.
    fn ahead_finish(&self, state: &mut State, store: Option<&mut (dyn Store + '_)>, tile: TileKey) {
        if !state.ahead_done.insert(tile) {
            return;
        }
        let done = state.ahead_done.len();
        if done.is_multiple_of(500) {
            tracing::info!(
                done,
                left = state.ahead.len() + state.ahead_window.len(),
                "the advance calculation (B215 step 2)"
            );
        }
        let Some(store) = store else {
            return;
        };
        for raw in self.block_of((FineLevel::L1, tile)).into_iter().flatten() {
            let finished = self.block_of(raw).into_iter().flatten().all(|t| {
                !state.ahead_all.contains(&t.1)
                    || state.ahead_done.contains(&t.1)
                    || state.finished.get(&t).is_some_and(|r| !owes_runon_fold(r))
            });
            if finished && delete_fine_record(store, &self.at(raw, false)) > 0 {
                state.unstored.insert((raw, false));
            }
        }
    }

    /// The finished record's wire parts, cut at the store's own size.
    fn wire_parts(&self, (level, key): LKey, record: &[u8]) -> Arc<[Bytes]> {
        let parts = record.len().div_ceil(FINE_PART_BYTES).max(1);
        (0..parts)
            .map(|part| {
                let start = (part * FINE_PART_BYTES).min(record.len());
                let end = (start + FINE_PART_BYTES).min(record.len());
                let msg = BulkMsg::FineTilePart {
                    realm: self.realm,
                    level: level.id(),
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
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

    /// A plants record's piece as the wire's parts (`BulkMsg::PlantsPart`, [`FINE_PART_BYTES`] a part at most).
    fn plants_parts(&self, key: TileKey, piece: u8, bytes: &[u8]) -> Arc<[Bytes]> {
        let parts = bytes.len().div_ceil(FINE_PART_BYTES).max(1);
        (0..parts)
            .map(|part| {
                let start = (part * FINE_PART_BYTES).min(bytes.len());
                let end = (start + FINE_PART_BYTES).min(bytes.len());
                let msg = BulkMsg::PlantsPart {
                    realm: self.realm,
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
                    piece,
                    part: part as u32,
                    parts: parts as u32,
                    bytes: bytes[start..end].to_vec(),
                };
                vd_sim::io::bytes(
                    postcard::to_allocvec(&msg).expect("a closed wire enum serializes"),
                )
            })
            .collect()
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
    /// is not their 8 km word, once every lake there has settled; `Err` with the lakes still in their rounds. A level the
    /// store holds is read back; a lake it does not hold starts its rounds.
    fn tile_levels(
        &self,
        state: &mut State,
        store: Option<&dyn Store>,
        key: TileKey,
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
        for &lake in lakes.iter() {
            if !state.lake_level.contains_key(&lake) && !state.lakes_unstored.contains(&lake) {
                match store.map(|s| read_fine_record(s, &self.lake_at(lake))) {
                    Some(Ok(Some(bytes))) => match bytes[..] {
                        [LAKE_LEVEL_FORM, a, b, c, d] => {
                            state
                                .lake_level
                                .insert(lake, i32::from_le_bytes([a, b, c, d]));
                        }
                        _ => {
                            state.lakes_unstored.insert(lake);
                        }
                    },
                    _ => {
                        state.lakes_unstored.insert(lake);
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
        if waiting.is_empty() {
            Ok(levels)
        } else {
            Err(waiting)
        }
    }

    /// The jobs in flight: raw and finished work, the lakes' rounds and the plain solves.
    /// Whether `book` holds every tile within `rings` of `key` on its face (a place past the face's edge is not asked).
    fn ring_held(book: &FineBook, key: TileKey, rings: i32) -> bool {
        let side = book.side() as i64;
        let n = i64::from(book.edge_cells());
        (-rings..=rings).all(|dy| {
            (-rings..=rings).all(|dx| {
                let (cx, cy) = (
                    (i64::from(key.tx) + i64::from(dx)) * side + side / 2,
                    (i64::from(key.ty) + i64::from(dy)) * side + side / 2,
                );
                cx < 0 || cy < 0 || cx >= n || cy >= n || book.sample0(key.face, cx, cy).is_some()
            })
        })
    }

    fn busy(state: &State) -> usize {
        state.in_flight.len()
            + state.round_flight.len()
            + state.plain_flight.len()
            + state.plants_flight.len()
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

    /// ★ A LAKE REOPENS (the lakes together, 2026-10-19): a final raster shows it passing at `pass`, under the level its
    /// solve named, so it drains — its rounds start again at the pass, its level leaves the settled set (and the store is
    /// not read for it), and every 128 m raw that named its old level goes, with the finished tiles that read them and the
    /// 16 m tiles that read those; each is made again (and stored over the old) and a lake tile is folded again into the
    /// far list. Levels only fall, so the lakes settle.
    fn reopen(&self, state: &mut State, lake: u32, pass: i32) {
        let none = BTreeMap::new();
        let waters = Waters::new(&self.ctx.lattice, &self.ctx.bed, &none);
        let was = state.lake_level.remove(&lake);
        tracing::info!(
            lake,
            was_q = ?was,
            pass_q = pass,
            "a lake passes under its level in a final solve: it drains to the pass (the lakes together, B115)"
        );
        state.lakes_unstored.insert(lake);
        state.rounds.insert(
            lake,
            Round {
                level: pass,
                n: 1,
                got: BTreeMap::new(),
            },
        );
        state
            .lake_tiles
            .entry(lake)
            .or_insert_with(|| Arc::new(waters.lake_tiles(lake)));
        let raws: Vec<LKey> = state
            .tile_lakes
            .iter()
            .filter(|(_, lakes)| lakes.contains(&lake))
            .map(|(&t, _)| (FineLevel::L1, t))
            .collect();
        let mut finished: BTreeSet<LKey> = BTreeSet::new();
        for raw in &raws {
            state.raw.remove(raw);
            state.unstored.insert((*raw, false));
            if let Some(plain) = state.plain.get_mut(&raw.1) {
                plain.raw = None;
            }
            finished.extend(self.block_of(*raw).into_iter().flatten());
        }
        let finer: Vec<LKey> = state
            .raw
            .keys()
            .chain(state.finished.keys())
            .copied()
            .filter(|&k| k.0 == FineLevel::L2 && self.reads(k).iter().any(|r| finished.contains(r)))
            .collect();
        for k in finer {
            state.raw.remove(&k);
            state.unstored.insert((k, false));
            finished.insert(k);
        }
        // ★ (B386–B391: a 16 m tile made again remakes the plants records two rings round it — its plane and its neighbours'
        // read it; the store's older records are never read back, the new ones overwrite them.)
        let plants_gone: Vec<TileKey> = state
            .plants
            .keys()
            .chain(state.plants_unstored.iter())
            .copied()
            .filter(|p| {
                finished.iter().any(|&(level, k)| {
                    level == FineLevel::L2
                        && k.face == p.face
                        && (k.tx - p.tx).abs() <= 2
                        && (k.ty - p.ty).abs() <= 2
                })
            })
            .collect();
        for p in plants_gone {
            state.plants.remove(&p);
            state.plants_wire.retain(|(k, _), _| *k != p);
            state.plants_unstored.insert(p);
        }
        for key in finished {
            if state.finished.remove(&key).is_some() || state.unstored.contains(&(key, true)) {
                state.wire.retain(|(k, _, _), _| *k != key);
                Arc::make_mut(&mut state.books[slot(key.0)]).remove(key.1);
                state.book_changed.insert(key);
            }
            state.unstored.insert((key, true));
            if state.far_tiles.contains(&key) {
                state.advance.insert(key);
                state.far_parts = None;
            }
        }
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
                && let Some(plain) = state.plain.get(&tile)
            {
                let spill = plain
                    .spills
                    .iter()
                    .find(|&&(l, _)| l == lake)
                    .map(|&(_, p)| p);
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

    /// ★ THE FAR LAKES BEGIN (ruling B116 part 2), once, on the first tick with the realm's store: the list the store keeps
    /// under this fine input word, or else every 128 m tile that holds a node under or beside a lake, listed as the
    /// realm's idle work.
    fn far_begin(&self, state: &mut State, store: Option<&dyn Store>) {
        let Some(store) = store.filter(|_| !state.far_started) else {
            return;
        };
        state.far_started = true;
        // (A run's control, `VD_FINE_SOLVES=held`: no far lakes' idle work either — the list read back where stored, else none.)
        let held = live_solves_held();
        if let Some(record) = store.get(&far_lakes_key(self.inputs[0])) {
            state.far_parts = Some(self.far_parts_of(&record));
            tracing::info!(
                bytes = record.len(),
                "the far lakes read back from the store (ruling B116)"
            );
            return;
        }
        if held {
            tracing::info!(
                "the far lakes held for the run (VD_FINE_SOLVES=held): no list read back, none begun"
            );
            return;
        }
        let (lattice, artifact) = (&self.ctx.lattice, &self.ctx.bed);
        let none = BTreeMap::new();
        let waters = Waters::new(lattice, artifact, &none);
        let mut keep = BTreeSet::new();
        for node in 0..artifact.rows.len() as u32 {
            if waters.under_lake(node) {
                keep.insert(node);
                for m in lattice.neighbours(node) {
                    if m != vd_terrain::macro_lattice::NO_NODE {
                        keep.insert(m);
                    }
                }
            }
        }
        let shift = FineLevel::L1.tile_nodes_shift();
        state.advance = keep
            .iter()
            .map(|&node| {
                let (face, ni, nj) = lattice.split(node);
                (
                    FineLevel::L1,
                    TileKey {
                        face,
                        tx: ni >> shift,
                        ty: nj >> shift,
                    },
                )
            })
            .collect();
        state.far_tiles = state.advance.clone();
        tracing::info!(
            nodes = keep.len(),
            tiles = state.advance.len(),
            "the far lakes begin: the lake tiles join the realm's idle work (ruling B116)"
        );
    }

    /// ★ ONE LAKE TILE FOLDED (ruling B116 part 2): its kept nodes' rows from its finished levels; the list is whole when the
    /// last lake tile is folded.
    fn far_fold(state: &mut State, key: LKey, rows: Vec<FarNode>) {
        if !state.advance.remove(&key) {
            return;
        }
        for row in rows {
            state.far_rows.insert(row.node, row);
        }
    }

    /// The tiles around `key` (NW … SE) on any face, at its level; none past a cube corner (B2's face-edge cut: every
    /// tile finishes).
    fn block_of(&self, (level, key): LKey) -> [Option<LKey>; 9] {
        block_keys(key, self.ctx.geom(level)).map(|k| k.map(|k| (level, k)))
    }

    /// ★ WHAT A 16 m TILE'S SOLVE READS (ruling B95): the 3 × 3 block of finished 128 m tiles around the 128 m tile that
    /// holds its node — its 128 m flow reaches a few nodes past the node, never past that block. Nothing for a 128 m
    /// tile.
    fn reads(&self, (level, key): LKey) -> Vec<LKey> {
        match level {
            FineLevel::L1 => Vec::new(),
            FineLevel::L2 => {
                let down = FineLevel::L1.tile_nodes_shift();
                let holder = TileKey {
                    face: key.face,
                    tx: key.tx >> down,
                    ty: key.ty >> down,
                };
                self.block_of((FineLevel::L1, holder))
                    .into_iter()
                    .flatten()
                    .collect()
            }
        }
    }

    /// A named tile the work can still make: not finished, its finish not refused, no raw field of its block refused,
    /// and every finished tile its solve reads held.
    fn workable(&self, state: &State, key: LKey) -> bool {
        !state
            .finished
            .get(&key)
            .is_some_and(|r| Self::stands(state, key, r))
            && !(Self::far_enough(state, key)
                && state
                    .far_copies
                    .get(&key)
                    .is_some_and(|c| Self::stands(state, key, c)))
            && !state.refused.contains(&(key, true))
            && !self
                .block_of(key)
                .iter()
                .flatten()
                .any(|b| state.refused.contains(&(*b, false)))
            && self
                .reads(key)
                .iter()
                .all(|r| state.finished.contains_key(r))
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

impl FineTiles for FineWork {
    fn tick(&self, mut store: Option<&mut dyn Store>) {
        let mut state = self.lock();
        let state = &mut *state;
        // ★ THE ANSWERS LAND: stored (a fresh solve or finish), then held.
        let mut wrote = false;
        for answer in Self::answers(state) {
            match answer {
                Answer::Raw(key, field, record, checked) => {
                    state.in_flight.remove(&(key, false));
                    // ★ THE LAKES TOGETHER (2026-10-19): a lake passing under the level this final solve named drains
                    // there — the solve is not kept, the lake reopens, and the tile waits for its level again.
                    if let Some((levels, spills)) = &checked {
                        let lower = self.passes_under(levels, spills);
                        if !lower.is_empty() {
                            for (lake, pass) in lower {
                                self.reopen(state, lake, pass);
                            }
                            continue;
                        }
                    }
                    match field {
                        Some(field) => {
                            if let (Some(store), Some(record)) = (store.as_deref_mut(), record) {
                                write_fine_record(store, &self.at(key, false), &record);
                                state.unstored.remove(&(key, false));
                                wrote = true;
                            }
                            state.raw.insert(key, field);
                        }
                        None => {
                            state.refused.insert((key, false));
                        }
                    }
                }
                Answer::Round(lake, level, tile, spill) => {
                    state.round_flight.remove(&(lake, tile));
                    if let Some(round) = state.rounds.get_mut(&lake).filter(|r| r.level == level) {
                        round.got.insert(tile, spill);
                        Self::advance(state, lake);
                    }
                }
                Answer::Plain(tile, raw, record, spills) => {
                    state.plain_flight.remove(&tile);
                    // Round 0 of every lake in the raster reads this one solve — where no other lake of the tile's
                    // domain stands lowered (else its round names them).
                    let candidates: Vec<u32> = state
                        .rounds
                        .iter()
                        .filter(|(lake, r)| {
                            r.n == 0
                                && state
                                    .lake_tiles
                                    .get(lake)
                                    .is_some_and(|t| t.contains(&tile))
                        })
                        .map(|(&lake, _)| lake)
                        .collect();
                    let waiting: Vec<u32> = candidates
                        .into_iter()
                        .filter(|&lake| self.others_of(state, tile, lake).is_empty())
                        .collect();
                    for lake in waiting {
                        let spill = spills.iter().find(|&&(l, _)| l == lake).map(|&(_, p)| p);
                        if let Some(round) = state.rounds.get_mut(&lake) {
                            round.got.insert(tile, spill);
                        }
                        Self::advance(state, lake);
                    }
                    state.plain.insert(
                        tile,
                        Plain {
                            spills,
                            raw: raw.map(|r| (r, record)),
                        },
                    );
                }
                Answer::Finished(key, out, store_it, far, rivers, words) => {
                    state.in_flight.remove(&(key, true));
                    // ★ ITS FAR WORDS, made with it (ruling B399), stored and served beside it from now on.
                    if let Some(row) = words.filter(|_| out.is_some()) {
                        if let Some(store) = store.as_deref_mut() {
                            write_fine_record(store, &self.words_at(key), &row);
                            wrote = true;
                        }
                        state.far_words.insert(key, Some(Arc::new(row)));
                    }
                    // ★ AN ADVANCE TILE NO VIEW READS FINER THAN ITS FAR COPIES (B215 step 2): only its far copies are
                    // kept, held for the views that read them.
                    let ahead = key.0 == FineLevel::L1 && state.ahead_all.contains(&key.1);
                    let far_only = ahead
                        && store_it
                        && state
                            .finest
                            .get(&key)
                            .is_none_or(|&k| u32::from(k) >= FAR_FIRST_LEVEL);
                    // ★ (Ruling B377: a tile made again leaves no part cut from its older record.)
                    if store_it {
                        state.wire.retain(|(k, _, _), _| *k != key);
                    }
                    let top = key.0.mean_levels() + 1;
                    if let (true, Some((record, _))) = (far_only, &out) {
                        if let Some(copies) = water_range_record(record, FAR_FIRST_LEVEL, top) {
                            if let Some(store) = store.as_deref_mut() {
                                write_fine_record(store, &self.far_at(key), &copies);
                                // ★ An older finished record beside the new far copies takes the new record (ruling B377).
                                refresh_stale(store, &self.at(key, true), record);
                                wrote = true;
                            }
                            state.far_unstored.remove(&key);
                            state.far_copies.insert(key, Arc::new(copies));
                        }
                        if let Some(held) = state.finished.get_mut(&key) {
                            *held = Arc::new(record.clone());
                        }
                        Self::far_fold(state, key, far);
                        self.ahead_finish(state, store.as_deref_mut(), key.1);
                        continue;
                    }
                    // ★ An advance tile is done by a record of the run-on form (ruling B377): an older one a view read back is
                    // served, and the advance makes its tile again.
                    if ahead
                        && out
                            .as_ref()
                            .is_some_and(|(record, _)| !owes_runon_fold(record))
                    {
                        self.ahead_finish(state, store.as_deref_mut(), key.1);
                    }
                    match out {
                        Some((record, levels)) => {
                            if let Some(store) = store.as_deref_mut().filter(|_| store_it) {
                                write_fine_record(store, &self.at(key, true), &record);
                                state.unstored.remove(&(key, true));
                                wrote = true;
                                // ★ An older far copy beside the new record takes the new record's (ruling B377).
                                if let (FineLevel::L1, Some(copies)) =
                                    (key.0, water_range_record(&record, FAR_FIRST_LEVEL, top))
                                    && refresh_stale(store, &self.far_at(key), &copies)
                                {
                                    state.far_copies.insert(key, Arc::new(copies));
                                }
                            }
                            Self::far_fold(state, key, far);
                            // ★ R1: the shard's ground book holds the tile's river list beside its levels (B341 step 2), its
                            // channels built on the worker (B360).
                            state.finished.insert(key, Arc::new(record));
                            let book = Arc::make_mut(&mut state.books[slot(key.0)]);
                            book.insert_water_from(key.1, 0, levels);
                            if let Some(links) = rivers {
                                book.insert_rivers(key.1, links);
                            }
                            state.book_changed.insert(key);
                        }
                        None => {
                            state.refused.insert((key, true));
                            state.advance.remove(&key);
                        }
                    }
                }
                // ★ A PLANTS RECORD LANDS (B386–B391): stored, then held.
                Answer::Plants(key, bytes) => {
                    state.plants_flight.remove(&key);
                    if let Some(bytes) = bytes {
                        if let Some(store) = store.as_deref_mut() {
                            write_fine_record(store, &self.plants_at(key), &bytes);
                            state.plants_unstored.remove(&key);
                            wrote = true;
                        }
                        state.plants.insert(key, Arc::new(bytes));
                    }
                }
            }
        }
        if let Some(store) = store.as_deref_mut().filter(|_| wrote) {
            store.commit();
        }
        // ★ THE REASONS: the last tick's lists, interleaved by rank (round-robin across occupants), each tile once.
        let named = std::mem::take(&mut state.named);
        let longest = named.iter().map(Vec::len).max().unwrap_or(0);
        let mut seen = BTreeSet::new();
        state.reasons = (0..longest)
            .flat_map(|rank| {
                named
                    .iter()
                    .filter_map(move |list| list.get(rank).map(|(key, _)| *key))
            })
            .filter(|key| seen.insert(*key))
            .collect();
        // ★ THE GROUND UNDER THE PARKED CHILDREN NEXT (2026-11-23, the stand's cure): read whole, after every tile a view
        // names, before any idle work.
        let kept: Vec<LKey> = state
            .kept
            .iter()
            .copied()
            .filter(|key| seen.insert(*key))
            .collect();
        state.reasons.extend(kept);
        // ★ THE PLANTS' RINGS (B386–B391; the plants' design §4: "the 3×3 ring is part of the tile's work"): each 16 m tile a view
        // names whole wants its plants record, which reads the 16 m tiles two rings round it — they join the reasons after the
        // views' own tiles and are held whole; their own plants are made only where a view names them.
        // ★ (B393, the descents' films: wanted only where a view read a tile whole, the records a descent's trees read came after its
        // eye — so the tiles within the standing trees' reach of each view, the nearest first and the views in turn, then the
        // tiles a view names whole; one record at a time, so this order is the order they are made in.)
        let fresh = std::mem::take(&mut state.plants_named);
        if !fresh.is_empty() {
            let longest = fresh.iter().map(Vec::len).max().unwrap_or(0);
            state.plants_near = (0..longest)
                .flat_map(|rank| fresh.iter().filter_map(move |list| list.get(rank).copied()))
                .collect();
        }
        state.plants_want = if self.ctx.plants().is_some() {
            let mut once = BTreeSet::new();
            state
                .plants_near
                .iter()
                .copied()
                .chain(
                    named
                        .iter()
                        .flatten()
                        .filter(|&&((level, _), k)| level == FineLevel::L2 && k == 0)
                        .map(|&((_, key), _)| key),
                )
                .filter(|key| once.insert(*key))
                .collect()
        } else {
            Vec::new()
        };
        let edge = i64::from(state.books[slot(FineLevel::L2)].edge_cells())
            / state.books[slot(FineLevel::L2)].side() as i64;
        let rings: Vec<LKey> = state
            .plants_want
            .iter()
            .flat_map(|k| {
                (-2..=2).flat_map(move |dy| {
                    (-2..=2).map(move |dx| TileKey {
                        tx: k.tx + dx,
                        ty: k.ty + dy,
                        ..*k
                    })
                })
            })
            .filter(|k| k.tx >= 0 && k.ty >= 0 && i64::from(k.tx) < edge && i64::from(k.ty) < edge)
            .map(|k| (FineLevel::L2, k))
            .filter(|key| seen.insert(*key))
            .collect();
        state.plants_ring = rings.iter().copied().collect();
        state.reasons.extend(rings);
        // ★ THE FAR LAKES' TILES LAST (ruling B116 part 2): the list begins on the first tick with the store; a lake tile
        // whose finish or block was refused leaves the list; the rest follow every tile a view names, as idle work.
        self.far_begin(state, store.as_deref());
        let refused: Vec<LKey> = state
            .advance
            .iter()
            .copied()
            .filter(|&k| {
                state.refused.contains(&(k, true))
                    || self
                        .block_of(k)
                        .iter()
                        .flatten()
                        .any(|b| state.refused.contains(&(*b, false)))
            })
            .collect();
        for k in refused {
            state.advance.remove(&k);
        }
        let advance: Vec<LKey> = state
            .advance
            .iter()
            .copied()
            .filter(|k| seen.insert(*k))
            .collect();
        state.reasons.extend(advance);
        state.whole = named
            .iter()
            .flatten()
            .filter_map(|&(key, k)| (k == 0).then_some(key))
            .chain(state.kept.iter().copied())
            .chain(state.plants_ring.iter().copied())
            .collect();
        state.viewed = named.iter().flatten().map(|&(key, _)| key).collect();
        state.finest.clear();
        for &(key, k) in named.iter().flatten() {
            let e = state.finest.entry(key).or_insert(k);
            *e = (*e).min(k);
        }
        for &key in &state.kept {
            state.finest.insert(key, 0);
        }
        for &key in &state.plants_ring {
            state.finest.entry(key).or_insert(0);
        }
        let threads = match &state.pool {
            Pool::Threads { threads, .. } => *threads,
            Pool::Inline { .. } => 1,
        };
        // ★ THE ADVANCE CALCULATION LAST (B215 step 2): after every tile a view names and the far lakes, as idle work.
        self.ahead_begin(state, &named);
        self.ahead_serve(state, store.as_deref(), threads);
        let ahead: Vec<LKey> = state
            .ahead_window
            .iter()
            .map(|&t| (FineLevel::L1, t))
            .filter(|k| seen.insert(*k))
            .collect();
        state.reasons.extend(ahead);
        // ★ WHOLE TILES FIRST, FAR COPIES WHEN NONE WAITS (2026-10-13, ruling B92 with B81 Q4's idle work): the work serves
        // every tile a view reads whole that is not finished; only when none waits does it serve the nearest far copies,
        // as many as it has threads — so a fast flight's near ground always goes first, and a realm at rest fills its
        // middle distance (the fine version's change left every stored far copy unread). MEASURED before the rule: at
        // 1 000 km over the home planet the reach named 22 575 tiles for their coarse copies alone and queued a full solve
        // for each, in front of the near ground.
        let whole_waiting = state
            .reasons
            .iter()
            .any(|&key| state.whole.contains(&key) && self.workable(state, key));
        let serving: BTreeSet<LKey> = state
            .reasons
            .iter()
            .copied()
            .filter(|&key| {
                (state.whole.contains(&key) || !whole_waiting) && self.workable(state, key)
            })
            .take(if whole_waiting { usize::MAX } else { threads })
            .collect();
        // ★ WHAT NO REASON NAMES LEAVES MEMORY (it stays in the store): the finished tiles outside the reasons, and the
        // raw fields no served tile's block reads — the rule that serves a tile is the rule that keeps its block, so a
        // raw field is never dropped before its finish starts.
        let wanted: BTreeSet<LKey> = state.reasons.iter().copied().collect();
        let keep_raw: BTreeSet<LKey> = serving
            .iter()
            .flat_map(|&key| self.block_of(key).into_iter().flatten())
            .collect();
        state.finished.retain(|key, _| wanted.contains(key));
        state.far_copies.retain(|key, _| wanted.contains(key));
        state.far_words.retain(|key, _| wanted.contains(key));
        state.wire.retain(|(key, _, _), _| wanted.contains(key));
        // A 128 m tile a wanted 16 m tile's solve reads stays in memory too.
        let wanted: BTreeSet<LKey> = wanted
            .iter()
            .flat_map(|&key| std::iter::once(key).chain(self.reads(key)))
            .collect();
        state.finished.retain(|key, _| wanted.contains(key));
        for level in FineLevel::ALL {
            let gone: Vec<TileKey> = state.books[slot(level)]
                .keys()
                .filter(|key| !wanted.contains(&(level, *key)))
                .collect();
            for key in gone {
                Arc::make_mut(&mut state.books[slot(level)]).remove(key);
                state.book_changed.insert((level, key));
            }
        }
        state.raw.retain(|key, _| keep_raw.contains(key));
        for (tile, plain) in &mut state.plain {
            if !keep_raw.contains(&(FineLevel::L1, *tile)) {
                plain.raw = None;
            }
        }
        // ★ THE NEXT WORK, nearest first, never more in flight than threads (the order follows the newest reasons).
        let reasons = state.reasons.clone();
        for key in reasons {
            if Self::busy(state) >= threads {
                break;
            }
            // ★ THE TILE'S FAR WORDS (ruling B399), read once with it: sent in place of its run-on fold.
            if (key.0 == FineLevel::L1) & !state.far_words.contains_key(&key)
                && let Some(store) = store.as_deref()
            {
                let row = read_fine_record(store, &self.words_at(key)).ok().flatten();
                state.far_words.insert(key, row.map(Arc::new));
                state.wire.retain(|(k, _, _), _| *k != key);
            }
            // ★ (Ruling B377: a held record owing the run-on fold of a tile the advance makes again does not stop the work.)
            if state
                .finished
                .get(&key)
                .is_some_and(|r| Self::stands(state, key, r))
                | state.in_flight.contains(&(key, true))
                | state.refused.contains(&(key, true))
            {
                continue;
            }
            // ★ A TILE READ ONLY FOR ITS FAR COPIES is served from them when the store holds them (B215 step 2) — an older form's
            // too, while the advance makes its tile again (ruling B377).
            if Self::far_enough(state, key) {
                match state.far_copies.get(&key) {
                    Some(copies) => {
                        if Self::stands(state, key, copies) {
                            continue;
                        }
                    }
                    None if !state.far_unstored.contains(&key) => {
                        if let Some(Ok(Some(bytes))) = store
                            .as_deref()
                            .map(|s| read_fine_record(s, &self.far_at(key)))
                        {
                            let stands = Self::stands(state, key, &bytes);
                            state.far_copies.insert(key, Arc::new(bytes));
                            if stands {
                                continue;
                            }
                        } else {
                            state.far_unstored.insert(key);
                        }
                    }
                    None => {}
                }
            }
            // A stored finished record is read back, never made again — ★ but one owing the run-on fold of a tile the advance
            // makes again only for a view that reads it whole (ruling B377: served as before until the new one lands).
            if !state.finished.contains_key(&key) && !state.unstored.contains(&(key, true)) {
                match store
                    .as_deref()
                    .map(|s| read_fine_record(s, &self.at(key, true)))
                {
                    Some(Ok(Some(bytes)))
                        if Self::stands(state, key, &bytes) || state.whole.contains(&key) =>
                    {
                        state.in_flight.insert((key, true));
                        Self::submit(state, &self.ctx, &self.meter, Job::LoadFinished(key, bytes));
                        continue;
                    }
                    Some(Err(reason)) => tracing::warn!(
                        ?key,
                        reason,
                        "a stored fine tile is refused; it is finished again"
                    ),
                    _ => {}
                }
                state.unstored.insert((key, true));
            }
            // A tile outside the served set (a far copy while a whole tile waits) is read back when stored, never made.
            if !serving.contains(&key) {
                continue;
            }
            // Idle work (a far lake tile no view names, the advance's tiles) fills only its share of the threads while a view
            // names tiles — ★ and EVERY thread while none does (2026-11-22, ruling B268: the advance on all cores; at half the
            // threads with nobody looking it ran ~5 days for the home planet).
            let limit = if state.viewed.contains(&key) | state.viewed.is_empty() {
                threads
            } else {
                threads.div_ceil(IDLE_THREADS_DIVISOR)
            };
            if Self::busy(state) >= limit {
                continue;
            }
            // ★ A 128 m TILE'S FINISH WAITS FOR THE BODY'S CLIMATE as its solve does ([`Ctx::climate`]): its far words are made with it
            // ([`far_words_of`]), so a tile finished from stored raws before the record would stand without them for good.
            if key.0 == FineLevel::L1 && self.ctx.climate.get().is_none() {
                continue;
            }
            let block = self.block_of(key);
            if block.iter().flatten().all(|b| state.raw.contains_key(b)) {
                let slots =
                    block.map(|b| b.and_then(|b| state.raw.get(&b).map(|f| (b.1, Arc::clone(f)))));
                state.in_flight.insert((key, true));
                Self::submit(
                    state,
                    &self.ctx,
                    &self.meter,
                    Job::Finish(key, Box::new(slots)),
                );
                continue;
            }
            for raw in block.into_iter().flatten() {
                if Self::busy(state) >= limit {
                    break;
                }
                if state.raw.contains_key(&raw) | state.in_flight.contains(&(raw, false)) {
                    continue;
                }
                let stored = if state.unstored.contains(&(raw, false)) {
                    None
                } else {
                    store
                        .as_deref()
                        .and_then(|s| read_fine_record(s, &self.at(raw, false)).ok().flatten())
                };
                if let Some(bytes) = stored {
                    state.in_flight.insert((raw, false));
                    Self::submit(state, &self.ctx, &self.meter, Job::LoadRaw(raw, bytes));
                    continue;
                }
                state.unstored.insert((raw, false));
                // ★ THE ONE GATE OF EVERY SOLVE ([`Ctx::solves_held`]): a tile the store does not hold waits here, its lakes' rounds not
                // begun, while the body's climate is owed (or the run holds the solves).
                if self.ctx.solves_held() {
                    continue;
                }
                // ★ THE LAKES FIRST (ruling B115): a 128 m tile solves once every lake in its domain has its fine level;
                // meanwhile those lakes' rounds take the free threads.
                let levels = if raw.0 == FineLevel::L1 {
                    match self.tile_levels(state, store.as_deref(), raw.1) {
                        Ok(levels) => levels,
                        Err(waiting) => {
                            for lake in waiting {
                                self.round_work(state, lake, limit);
                            }
                            continue;
                        }
                    }
                } else {
                    BTreeMap::new()
                };
                // ★ THE PLAIN SOLVE IS FINAL where no lake of the tile's domain stands lower than its 8 km word — and no
                // lake of its raster passes under its word there (the lakes together).
                if levels.is_empty() && raw.0 == FineLevel::L1 {
                    let lower = state
                        .plain
                        .get(&raw.1)
                        .map(|p| self.passes_under(&BTreeMap::new(), &p.spills))
                        .unwrap_or_default();
                    if !lower.is_empty() {
                        for (lake, pass) in lower {
                            self.reopen(state, lake, pass);
                        }
                        continue;
                    }
                }
                if levels.is_empty()
                    && raw.0 == FineLevel::L1
                    && let Some((field, record)) =
                        state.plain.get_mut(&raw.1).and_then(|p| p.raw.take())
                {
                    if let (Some(store), Some(record)) = (store.as_deref_mut(), record) {
                        write_fine_record(store, &self.at(raw, false), &record);
                        state.unstored.remove(&(raw, false));
                        store.commit();
                    }
                    state.raw.insert(raw, field);
                    continue;
                }
                state.in_flight.insert((raw, false));
                let book = (raw.0 == FineLevel::L2).then(|| Arc::clone(&state.books[0]));
                Self::submit(
                    state,
                    &self.ctx,
                    &self.meter,
                    Job::Solve(raw, book, Arc::new(levels)),
                );
            }
        }
        // ★ THE PLANTS (rulings B386–B391; the plants' design §9a step 2): each finished 16 m tile the shard holds, once the 16 m
        // tiles two rings round it are held (its plane and its neighbours' read their own rings), gets its plants record — read
        // back where stored, else made on a thread the ground's own work leaves free.
        if self.ctx.plants().is_some() {
            let wanted: Vec<TileKey> = state
                .plants_want
                .iter()
                .copied()
                .filter(|k| state.finished.contains_key(&(FineLevel::L2, *k)))
                .filter(|k| !state.plants.contains_key(k) && !state.plants_flight.contains(k))
                .collect();
            let (mut ring_short, mut busy_short) = (0usize, 0usize);
            for key in wanted {
                if !state.plants_unstored.contains(&key)
                    && let Some(bytes) = store
                        .as_deref()
                        .and_then(|s| read_fine_record(s, &self.plants_at(key)).ok().flatten())
                {
                    state.plants.insert(key, Arc::new(bytes));
                    continue;
                }
                state.plants_unstored.insert(key);
                if !Self::ring_held(&state.books[slot(FineLevel::L2)], key, 2) {
                    ring_short += 1;
                    continue;
                }
                // ★ ONE RECORD AT A TIME (B392, MEASURED: a record's blocks on ten threads peak at 5.8 GB, 3.0 GB on one; two at
                // once beside the client swapped the machine) — its blocks on the pool's threads, so it is no slower.
                if !state.plants_flight.is_empty()
                    || Self::busy(state) >= threads.div_ceil(IDLE_THREADS_DIVISOR)
                {
                    busy_short += 1;
                    continue;
                }
                state.plants_flight.insert(key);
                let book = Arc::clone(&state.books[slot(FineLevel::L2)]);
                // (A record's blocks on at most [`PLANTS_RECORD_THREADS`] of the pool's threads, B392: the same bytes on any
                // number.)
                Self::submit(
                    state,
                    &self.ctx,
                    &self.meter,
                    Job::Plants(key, book, threads.min(PLANTS_RECORD_THREADS)),
                );
            }
            state
                .plants
                .retain(|k, _| state.finished.contains_key(&(FineLevel::L2, *k)));
            let held: BTreeSet<TileKey> = state.plants.keys().copied().collect();
            state.plants_wire.retain(|(k, _), _| held.contains(k));
            let reading = (
                state.plants_want.len(),
                state.plants.len(),
                state.plants_flight.len(),
                ring_short,
                busy_short,
            );
            if reading != state.plants_reading {
                state.plants_reading = reading;
                tracing::info!(
                    want = reading.0,
                    held = reading.1,
                    making = reading.2,
                    ring_short = reading.3,
                    busy_short = reading.4,
                    "the plants' records (B386–B391)"
                );
            }
        }
        // ★ THE FAR LAKES WHOLE (ruling B116 part 2): the last lake tile folded, the list is coded, kept and offered.
        if state.far_started && state.far_parts.is_none() && state.advance.is_empty() {
            let rows: Vec<FarNode> = state.far_rows.values().copied().collect();
            let record = encode_far_nodes(&rows);
            if let Some(store) = store.as_deref_mut() {
                store.put(&far_lakes_key(self.inputs[0]), &record.clone().into());
                store.commit();
            }
            tracing::info!(
                nodes = rows.len(),
                bytes = record.len(),
                "the far lakes are whole: kept and offered to the gateways (ruling B116)"
            );
            state.far_parts = Some(self.far_parts_of(&record));
        }
        // ★ THE SETTLED LAKES TO THE STORE (ruling B115): each level once, so a later tile beside a known lake reads it back.
        if let Some(store) = store
            && !state.settled.is_empty()
        {
            for (lake, level) in std::mem::take(&mut state.settled) {
                let b = level.to_le_bytes();
                write_fine_record(
                    store,
                    &self.lake_at(lake),
                    &[LAKE_LEVEL_FORM, b[0], b[1], b[2], b[3]],
                );
                state.lakes_unstored.remove(&lake);
            }
            store.commit();
        }
        // ★ THE METER'S GAUGES (send-ahead's first step): the tiles named, those not finished yet, the jobs in flight.
        let backlog = state
            .reasons
            .iter()
            .filter(|key| !state.finished.contains_key(key) && state.whole.contains(key))
            .count();
        self.meter
            .reasons
            .store(state.reasons.len() as u64, Ordering::Relaxed);
        self.meter.backlog.store(backlog as u64, Ordering::Relaxed);
        self.meter
            .in_flight
            .store(Self::busy(state) as u64, Ordering::Relaxed);
    }

    fn want(&self, dir: [f64; 3], radial_m: f64) -> Vec<(FineName, u8)> {
        // ★ BY DISTANCE ALONE (rulings B86 item 3, B87), over the TRUE ground under the view (this realm holds it): the
        // tiles the client's own ladder reads, and no more to solve. The gateway, which reads no ground, serves its
        // sessions by the head's band (`fine_needs_of_head`), a reach that holds this one, so a session is never
        // served a tile this realm does not name.
        let ctx = &self.ctx;
        let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
        // ★ THE GROUND THE CLIENT CAN DRAW (2026-10-18; the macro ring's own rule, `artifact_source`): the drawn 128 m and
        // 16 m ground stands up to the level's law off the 8 km field, and the client reads its horizon and its height
        // over it, so the reach reads the horizon over the field less that law and the height over the field plus it.
        let field_m = vd_terrain::height::height_field_m(&ctx.body, &*ctx.artifact, dir, 0)
            .unwrap_or(radial_m);
        let law_m = ctx.body.fine_law_m(ctx.artifact.sea_m);
        let banded = ctx
            .body
            .with_fine_band_m(self.head_band.0, self.head_band.1, self.head_band.2)
            .unwrap_or(ctx.body);
        let relief_m = banded.ground_range_m().1;
        let needs = |level: FineLevel| -> Vec<(FineName, u8)> {
            fine_needs(
                level,
                &banded,
                &ctx.lattice,
                dir,
                radial_m,
                (field_m - law_m, field_m + law_m),
                relief_m,
                pixel_rad,
            )
            .into_iter()
            .map(|((f, tx, ty), k)| ((level.id(), f, tx, ty), k))
            .collect()
        };
        // ★ THE ORDER (ruling B95): the 128 m tiles nearest first, then the 16 m tiles nearest first. The 128 m ground is
        // the ground in view (the login's loading screen waits for it alone, ruling B86 item 5), and every 16 m tile reads
        // the 128 m tiles around it. MEASURED (2026-10-14, hull 17's login): with the 16 m tiles before the outer 128 m
        // ring, the 16 m solves (19 s each on the solve's share) held every work slot, and the ring's STORED tiles — a
        // read of milliseconds — waited behind them with the loading screen.
        let named: Vec<(FineName, u8)> = needs(FineLevel::L1)
            .into_iter()
            .chain(needs(FineLevel::L2))
            .collect();
        self.hold(&named);
        // ★ The 16 m tiles within the standing trees' reach of this view, the nearest first (B393: their plants wanted).
        if self.ctx.plants().is_some() {
            let near: Vec<TileKey> = named
                .iter()
                .filter(|((level, ..), _)| *level == FineLevel::L2.id())
                .filter_map(|&((_, f, tx, ty), _)| {
                    let key = TileKey {
                        face: Face::from_index(f)?,
                        tx: tx as i32,
                        ty: ty as i32,
                    };
                    let view = vd_wire::session_flow::ArtifactView { dir, radial_m };
                    self.trees_within(key, &[view]).then_some(key)
                })
                .collect();
            self.lock().plants_named.push(near);
        }
        named
    }

    fn hold(&self, tiles: &[(FineName, u8)]) {
        let keys: Vec<(LKey, u8)> = tiles
            .iter()
            .filter_map(|&((l, f, tx, ty), k)| {
                Some((
                    (
                        FineLevel::from_id(l)?,
                        TileKey {
                            face: Face::from_index(f)?,
                            tx: tx as i32,
                            ty: ty as i32,
                        },
                    ),
                    k,
                ))
            })
            .collect();
        self.lock().named.push(keys);
    }

    fn levels(&self, level: u8) -> u8 {
        FineLevel::from_id(level).map_or(0, |l| (l.mean_levels() + 1) as u8)
    }

    fn far_lakes(&self) -> Option<Arc<[Bytes]>> {
        self.lock().far_parts.clone()
    }

    /// ★ THE PLANTS' PIECES a view reading a 16 m tile at `need` takes (B386–B391): every plane level from `need` (a level
    /// crosses where the tile's own does; the plane's coarser levels are small and go with the coarsest), and the plants where
    /// the tile is read whole — each piece's parts made once and kept with the record.
    fn plants(
        &self,
        tile: FineName,
        need: u8,
        views: &[vd_wire::session_flow::ArtifactView],
    ) -> Vec<(u8, Arc<[Bytes]>)> {
        if tile.0 != FineLevel::L2.id() {
            return Vec::new();
        }
        let Some(face) = Face::from_index(tile.1) else {
            return Vec::new();
        };
        let key = TileKey {
            face,
            tx: tile.2 as i32,
            ty: tile.3 as i32,
        };
        let mut state = self.lock();
        let Some(record) = state.plants.get(&key).cloned() else {
            return Vec::new();
        };
        let trees = need == 0 || self.trees_within(key, views);
        let mut out = Vec::new();
        for piece in vd_terrain::plants::record::stored_pieces(&record).unwrap_or_default() {
            let Some((kind, _, _)) = vd_terrain::plants::record::piece_of(piece) else {
                continue;
            };
            let (wanted, byte) = match kind {
                vd_terrain::plants::record::Piece::Plane(k) => (k >= need, k),
                vd_terrain::plants::record::Piece::Plants => {
                    (trees, vd_terrain::plants::record::PLANTS_PIECE)
                }
                // ★ (The rocks' field crosses as the plants do, B389.)
                vd_terrain::plants::record::Piece::Rocks => {
                    (trees, vd_terrain::plants::record::ROCKS_PIECE)
                }
            };
            if !wanted {
                continue;
            }
            let parts = state
                .plants_wire
                .entry((key, byte))
                .or_insert_with(|| self.plants_parts(key, byte, piece))
                .clone();
            out.push((byte, parts));
        }
        out
    }

    fn parts(&self, tile: FineName, lo: u8, hi: u8) -> Option<Arc<[Bytes]>> {
        let level = FineLevel::from_id(tile.0)?;
        let key = (
            level,
            TileKey {
                face: Face::from_index(tile.1)?,
                tx: tile.2 as i32,
                ty: tile.3 as i32,
            },
        );
        let mut state = self.lock();
        if let Some(parts) = state.wire.get(&(key, lo, hi)) {
            return Some(Arc::clone(parts));
        }
        // ★ THE LEVELS A SESSION LACKS (ruling B86 item 3): `lo` up to the finest it holds, cut from the finished record —
        // or, for a tile the advance kept as far copies alone, from them (B215 step 2: the same bytes).
        let top = level.mean_levels() + 1;
        let end = if hi == NONE_HELD {
            top
        } else {
            u32::from(hi).min(top)
        };
        let range = match state.finished.get(&key) {
            Some(record) => water_range_record(record, u32::from(lo), end)?,
            None => water_range_cut(state.far_copies.get(&key)?, u32::from(lo), end)?,
        };
        // ★ THE FAR WORDS IN PLACE OF THE RUN-ON FOLD (ruling B399), where the store holds the tile's row.
        let range = match state.far_words.get(&key).and_then(Option::as_deref) {
            Some(row) if end > vd_terrain::plants::far_words::WORDS_LO && far_words_served() => {
                far_words_range(&range, row).unwrap_or(range)
            }
            _ => range,
        };
        let parts = self.wire_parts(key, &range);
        state.wire.insert((key, lo, hi), Arc::clone(&parts));
        Some(parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_sim::io::mem::MemStore;
    use vd_terrain::artifact::{ARTIFACT_VERSION, Row};
    use vd_terrain::home::{home_moon, home_moon_solve_words};
    use vd_terrain::sea_wind::SeaWind;

    /// A stated world over the home moon's lattice (no solve): every node 400 m over a sea at nought, no lake.
    fn stated() -> (BodyDefinition, Arc<Artifact>) {
        let body = home_moon().with_sea_m(Some(0));
        let edge = body.macro_lattice().expect("a lattice").edge;
        let nodes = 6 * edge as usize * edge as usize;
        let row = Row {
            z_m: 400,
            water_m: vd_terrain::artifact::DRY_M,
            ..Row::default()
        };
        let artifact = Artifact {
            edge,
            version: ARTIFACT_VERSION,
            sea_m: 0,
            rows: vec![row; nodes],
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: vec![0; nodes.div_ceil(4)],
            lakes: Vec::new(),
            structure: Vec::new(),
        };
        (body, Arc::new(artifact))
    }

    /// A climate record of one season and one air everywhere, over a grid of `rows` bands.
    fn even_climate(rows: u32) -> SeaWind {
        let n = (2 * rows * rows) as usize;
        SeaWind {
            rows,
            east_cms: vec![300; n],
            north_cms: vec![0; n],
            speed_cms: vec![300; n],
            seasons: 1,
            cover: vec![128; n],
            season_east_cms: vec![300; n],
            season_north_cms: vec![0; n],
            synoptic_m: 1_500_000,
            season_base_m: vec![800; n],
            season_spread_m: vec![100; n],
            season_depth_m: vec![1_000; n],
            season_top_spread_m: vec![100; n],
            season_t_k: vec![100; n],
            season_sun_w_m2: vec![200; n],
            rh: vec![180; n],
            season_rain_share: vec![255; n],
            season_pet_share: vec![255; n],
            season_adiabatic: vec![128; n],
        }
    }

    /// One view 2 m over the stated ground, and the tick that serves it.
    fn look(work: &FineWork, body: &BodyDefinition, store: &mut MemStore) {
        assert!(
            !work
                .want([0.0, 0.0, 1.0], body.radius_m() + 402.0)
                .is_empty()
        );
        work.tick(Some(store));
    }

    /// ★ NO TILE IS SOLVED BEFORE THE BODY'S CLIMATE IS HELD (found 2026-12-22): a shard that serves its stored ground while its
    /// climate record is computed again starts no solve — a tile solved then would be stored with other channels than every later
    /// one — and the first tick after the record lands starts them, the rivers' and the plants' laws in hand.
    ///
    /// **Example.** The home planet's shard starts on a new build: for the ten minutes its climate takes, a player reads the stored
    /// valley as it is; the 16 m tile nobody visited before is solved after them, with its creek.
    #[test]
    fn no_tile_is_solved_before_the_climate_lands() {
        let (body, artifact) = stated();
        let work =
            FineWork::new(RealmId::Planet(41), body, artifact, 1).expect("the level applies");
        let mut store = MemStore::default();
        for _ in 0..3 {
            look(&work, &body, &mut store);
        }
        assert!(work.meter().reasons.load(Ordering::Relaxed) > 0);
        assert_eq!(work.progress(), (0, 0, 0));
        assert!(work.ctx.rivers().is_none());
        assert!(work.ctx.plants().is_none());
        let words = vd_terrain::solve::SolveWords {
            mu_q8: Some(29 << 8),
            p_surf_pa: Some(101_325),
            scale_height_m: Some(8_400),
            year_s: 365 * 86_400,
            ..home_moon_solve_words()
        };
        work.climate()
            .land(Some((Arc::new(even_climate(8)), words)));
        assert!(work.ctx.rivers().is_some());
        assert!(work.ctx.plants().is_some());
        // The first landing stands: a later one with nothing takes no law away.
        work.climate().land(None);
        assert!(work.ctx.rivers().is_some());
        look(&work, &body, &mut store);
        assert_eq!(work.progress().2, 1);
    }

    /// A body that has no climate at all is told so, and its tiles are solved without the laws a climate feeds.
    #[test]
    fn a_body_without_a_climate_solves_at_once() {
        let (body, artifact) = stated();
        let work =
            FineWork::new(RealmId::Planet(41), body, artifact, 1).expect("the level applies");
        let mut store = MemStore::default();
        work.climate().land(None);
        assert!(work.ctx.rivers().is_none());
        look(&work, &body, &mut store);
        assert_eq!(work.progress().2, 1);
    }
}
