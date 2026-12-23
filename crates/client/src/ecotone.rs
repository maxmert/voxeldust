//! ★ THE ECOTONES IN THE CLIENT'S DRAWING — A BENCH SWITCH (ruling B241's look; the study `docs/investigation/2026-11-11/
//! ecotone_sources.md` §10–§11). `VD_BENCH_ECOTONE=sharp|spread|spread-today-alpha` replaces each material texel's plants
//! (their share of the ground by life form, `crate::substance::texel_words_shore`) by the per-cell ecotone law's
//! (`vd_terrain::substance::ecotone`), read through THE CHEAP PATH: a table of expected shares per 8 km node over the air
//! and the soil's bucket, four nodes blended, read at samples of the finest ground the client holds. Client-only: no wire,
//! no store, no world change.
//!
//! ★ **THE DEFAULT IS OPTION (a)** (ruling B256, 2026-11-16: the cures the defaults once all are cured): unset, the mode is
//! [`Mode::Placed`] with [`soil_rock`] — each node's exposure placed on its 16 m cells by the steady soil law's rank, the soil
//! law's own bare cells with it, and no rock by the pixel's own slope (the blotch note's option (a); renders `chain21.sh`,
//! `chain23.sh`; at 10 and 30 km no pixel of the far views moved, `chain49.sh`). `VD_BENCH_ECOTONE=off` is the control (the
//! node's flat exposure and the shader's slope rock: the picture before, byte for byte), `VD_BENCH_SOIL_ROCK=0` the placed
//! exposure with the slope's rock.
//!
//! **THE THREE VARIANTS.** `sharp` — the law at each sample, no spread (the control (a)); `spread` — the years' spread
//! (Huybers & Curry's σ_T, Conrad's rain) with BIOME1's own α from the bucket at the sample's soil; `spread-today-alpha` —
//! the same spread with today's α (`min(1, P/PET)` of the node's row, the year's rain factor on `P`), so the forests keep
//! today's extent and only their edges move to the cells.
//!
//! **THE SAMPLES, BY RUNG** (each texel a square of `MATERIAL_STEP · 2^rung` metres; B227's fold is the samples' mean):
//! rungs 0–6 read the 16 m tiles (heights and the steady soil, `vd_terrain::soil::tile_ground`), 4–8 points a side; rungs
//! up to [`TABLE_TOP_RUNG`] read the 128 m tiles where the 16 m are not held or do not serve; past it, or with no fine tile
//! held, each node is read ONCE at its own row's height and soil (no fold: STATED, the bench's report names the heights).
//! A river's ground and a hollow take the gathered depth; a cell's capacity is its hillslope's and its river's by their
//! shares of it (one bucket a cell: a simplification of the bench's two).

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::Gf;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::runon::{CLASSES, class_area, fold_levels};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::plants::sub_areas::{CoarseGround, ground_at, shares_under};
use vd_terrain::soil::RIVER_WHOLE;
use vd_terrain::solve::SolveWords;
use vd_terrain::substance::ecotone::{self as eco, CellAir, PetLaw, Place};
use vd_terrain::substance::{
    CoverClimate, LIFE_FORMS, LifeForm, PlantClimate, SubstanceWords, WetClimate, kept_types,
    plant_climate,
};

use crate::artifact_book::ArtifactCache;
use crate::canopy_ahead::PlaneKey;

/// ★ THE CANOPY ON THE 128 m LEVEL ALONE (a bench's, `VD_BENCH_CANOPY_COARSE=1`; ruling B371's pairs): the canopy law reads no
/// 16 m tile — what a piece drawn before its 16 m tiles land shows — so the 128 m look stands beside the 16 m one at a pose.
pub fn canopy_coarse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_BENCH_CANOPY_COARSE").is_ok_and(|v| v.trim() == "1"))
}

/// ★ WHETHER THE 128 m LEVEL READS ITS OWN RUN-ON (ruling B371, the default): `VD_BENCH_COARSE_RUNON=0` the control (the place's
/// own rain alone there, as before).
/// ★ THE FAR WORDS' RUN CONTROL (ruling B399): `VD_FAR_WORDS=0` reads the far copies as before them (the law over the run-on fold
/// where held) — a bench's control for the pictures' "before", never the product's.
#[must_use]
pub fn far_words_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_WORDS").is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE FAR WORDS AT THE PIECE'S COLUMNS (ruling B399): `VD_FAR_WORD_CELLS=0` keeps the far pieces' words at their material texels
/// (the far words read there as before at 3.875 columns) — a bench's control for a pair inside one login, never the product's.
#[must_use]
pub fn far_word_cells_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_WORD_CELLS").is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE GRASS'S SEASONS AT THE FAR COPIES' HEIGHT (as B303 for the plants): `VD_SEASON_FAR_HEIGHT=0` reads the nodes' own rows
/// where no finest level is held — a bench's control for a pair inside one login, never the product's.
fn season_far_height() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_SEASON_FAR_HEIGHT").is_ok_and(|v| v.trim() == "0"))
}

fn coarse_runon() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_BENCH_COARSE_RUNON").map_or(true, |v| v.trim() != "0"))
}

/// A bench reading's switch, read once (the canopy plane reads the laws at every cell: no lookup of the environment a call).
static DEBUG_CANOPY: OnceLock<bool> = OnceLock::new();
static DEBUG_HERB: OnceLock<bool> = OnceLock::new();
static DEBUG_PLANE: OnceLock<bool> = OnceLock::new();
static DEBUG_FOLD: OnceLock<bool> = OnceLock::new();
static DEBUG_TEXEL_NONE: OnceLock<bool> = OnceLock::new();
fn debug_on(cell: &OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var(name).is_ok())
}

/// ★ THE ROCK'S STORE, A BENCH'S BRACKET (ruling B361; `docs/investigation/2026-12-06/rock_forest_sources.md` §4 A, §6 step 1;
/// `VD_BENCH_ROCK_STORE_MM=<mm>`): the plant-accessible water the weathered rock under a point holds, mm — with it set, the trees'
/// deep layer is the smaller of the climate's need and what the ground holds below the grasses' roots, `w2 = min(S_R − w1,
/// S_sub)`, `S_sub` the soil below the grasses' roots plus this store (McCormick et al. 2021's `S_r = S_soil + S_bedrock`). Unset:
/// today's `w2 = S_R − w1` (the rock holding whatever the climate asks). Earth's readings to bracket it: nought (fresh rock),
/// ~150 mm (a thin zone: Hahm 2019's Central Belt), 280 ± 140 mm (Rivendell, Rempe & Dietrich 2018), ~1 400 mm (the Southern
/// Sierra, Klos 2018). A bench's reading only, never the game's.
fn rock_store_mm() -> Option<f64> {
    static STORE: OnceLock<Option<f64>> = OnceLock::new();
    *STORE.get_or_init(|| {
        std::env::var("VD_BENCH_ROCK_STORE_MM")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
    })
}

/// The ground's store below the grasses' roots at a point of soil store `cap` mm (`None`: today's, unlimited), under the bench's
/// rock store ([`rock_store_mm`]).
fn below_grass_mm(cap: Option<f64>, grass_cap: f64) -> Option<f64> {
    rock_store_mm().map(|rock| (cap.unwrap_or(grass_cap) - grass_cap).max(0.0) + rock)
}

/// The switch's variable.
const ECOTONE_ENV: &str = "VD_BENCH_ECOTONE";
/// The coarsest rung whose texels read the nodes' tables at samples of the fine ground (a texel of 1 km).
pub const TABLE_TOP_RUNG: u8 = 8;
/// The year's rain's strata (equal shares of probability).
const RAIN_STRATA: usize = 9;
/// The tables' capacity columns: nought, then a third of an octave from 1 mm.
const W_COLS: usize = 33;
/// The planes kept.
const KEPT_PLANES: usize = 64;

/// The variant drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Sharp,
    Spread,
    SpreadTodayAlpha,
    /// Today's plants (the nodes'), the bare rock by the fine cells' soil law alone: the soil switch's own control.
    SoilOnly,
    /// Today's classes — BIOME1 at each node's own row (its byte's height, today's α), no spread — read through this module
    /// so the floor switch can draw their forest floors: the per-node control of the floor's look.
    Node,
    /// ★ THE CANOPY BY THE WATER (B292–B293 bench, `docs/investigation/2026-11-26/canopy_cover_sources.md` §4 B–C): each
    /// place's canopy share is Cai's green share at its own air under its rain and the water it GATHERS (the run-on by the
    /// multiple-flow upslope area), times the share of the years its air lets a tree stand; the trees stand on it wherever the
    /// water allows (grass-dominated land too — a world without fire, STATED), each node's stand from the tree kinds that pass
    /// on their own root zone ([`Field::water_stand`]); the ground's floor under the same share.
    Canopy,
    /// ★ THE BLOTCHES' LAYOUT (DEFERRED's player-view defects (f), ruling B253; THE DEFAULT since B256): today's plants
    /// and each node's own bare-rock amount (its exposure, the node laws'), PLACED on its 16 m cells by the steady soil law's
    /// rank ([`Field::placed`]) in place of one flat share over the node.
    Placed,
}

/// The run's variant ([`ECOTONE_ENV`]).
#[must_use]
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var(ECOTONE_ENV).as_deref().map(str::trim) {
            Ok("sharp") => Mode::Sharp,
            Ok("spread") => Mode::Spread,
            Ok("spread-today-alpha") => Mode::SpreadTodayAlpha,
            Ok("soil") => Mode::SoilOnly,
            Ok("node") => Mode::Node,
            Ok("canopy") => Mode::Canopy,
            Ok("off") => Mode::Off,
            _ => Mode::Placed,
        },
    )
}

/// ★ THE SOIL'S OWN SWITCH (`VD_BENCH_ECOTONE_SOIL=1`, with a variant on): each texel's bare rock share is its fine cells'
/// by the steady soil law (`vd_terrain::soil`, B228's split) in place of its nodes' exposure, and its plants stand on the
/// soil-mantled cells alone — so a mountain node the node laws draw as whole rock shows the cover its soil cells carry.
#[must_use]
pub fn soil_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() == Mode::SoilOnly
            || std::env::var("VD_BENCH_ECOTONE_SOIL").is_ok_and(|v| v.trim() == "1")
    })
}

/// ★ THE BLOTCHES' BENCH ([`Mode::Placed`]): the texel's bare rock is its nodes' amount placed by the soil law's rank.
#[must_use]
pub fn placing() -> bool {
    mode() == Mode::Placed
}

/// ★ THE SLOPE'S ROCK BY THE SOIL LAW (with [`Mode::Placed`]; the blotch note's option (a), THE DEFAULT since B256 —
/// `VD_BENCH_SOIL_ROCK=0` the control): the shader draws no rock by the pixel's own slope ([`slope_rock_off`]), and each
/// node's bare cells are the soil law's own (no steady soil: past the creep's critical slope, or sharply convex) together with
/// its exposure placed by the potential's rank — one threshold a node, the higher of the two.
#[must_use]
pub fn soil_rock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_BENCH_SOIL_ROCK").is_ok_and(|v| v.trim() == "0"))
}

/// ★ ONE SOIL (ruling B362, "16 m soil law decides"): with the soil law's rock ([`soil_rock`]), wherever the 16 m level is held a
/// cell is bare by that level's own steady-soil law alone (the potential at or under nought, or past the creep's critical slope —
/// never the 8 km node's exposure placed over it), and the canopy plane's crowns and shrubs stand on the soil it leaves; the node's
/// step (`vd_terrain::substance::node`: `E/P₀ ≥ 2` at Tennessee Valley's 77 m/Myr, or tan 35°) only where no fine level is held.
/// MEASURED before it at the glacier's south view: every node there read exposure 1.00, so the drawing placed rock on every cell
/// while the 16 m law (the Oregon Coast Range's 268 m/Myr) found soil there and the trees stood on it. `VD_BENCH_NODE_ROCK=1`
/// the control (today's: the node's exposure placed, the crowns on any ground).
#[must_use]
pub fn one_soil() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        placing()
            && soil_rock()
            && !std::env::var("VD_BENCH_NODE_ROCK").is_ok_and(|v| v.trim() == "1")
            // (B375's bench: the landslides' share placed over the cells by the soil's potential, as the node's step was.)
            && !crate::substance::landslide_on()
    })
}

/// ★ WHETHER THE SHADER DRAWS NO ROCK BY THE PIXEL'S OWN SLOPE: exactly while the soil law places the rock ([`placing`] and
/// [`soil_rock`]) — one setting for the client's texels and the shader's pixels, so the two never draw the slope's rock twice
/// or not at all.
#[must_use]
pub fn slope_rock_off() -> bool {
    placing() & soil_rock()
}

/// ★ THE FOREST FLOOR'S SWITCH (`VD_BENCH_ECOTONE_FLOOR=1`, with a variant on): where the outcome is a forest, its ground is
/// the floor's by its laws (`vd_terrain::substance::floor`: the broad-leaf litter, the needle litter, the moss — drawn with
/// the litter kinds and, for the moss, the wet ground's moss kind — and bare soil the rest) in place of the form's leaf-green
/// plants; the open forms keep their living plants. Without it a forest and a grassland differ by a few display levels.
#[must_use]
pub fn floor_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_BENCH_ECOTONE_FLOOR").is_ok_and(|v| v.trim() == "1"))
}

/// A node's life-form shares of its plants (each form's expected green share of the ground).
pub type Forms = [f64; KINDS];
/// The shares a texel carries: each life form's living plants, then the forest floor's broad-leaf litter, needle litter and
/// moss ([`floor_on`]; nought with the floor switch off), then [`FOREST_CHANCE`], then [`TRUNK_SPACE`], [`OPEN_GREEN`],
/// [`GRASS_SEASONS`], [`CROWN_COVER`] and [`CROWN_BROAD`].
pub const KINDS: usize = LIFE_FORMS + 9;

/// ★ THE CROWNS' COVER (B360, 2026-12-05) in the canopy mode's slot: the trees' and shrubs' crowns' share of the texel, the
/// canopy law's own — the ground's canopy word (`crate::substance::TexelWords::canopy`) reads it, never the floor under the
/// crowns. MEASURED at the glacier's south view: the word read the floor's litter, which the herbs' light law (B325) and the
/// wet ground's mosses take under an open canopy, so an open woodland's word stood at nought while its trees stood (the law's
/// share 0.26–0.80 over the far tiles) — the far forest's term drew bare slopes where the trees drew a forest.
pub const CROWN_COVER: usize = LIFE_FORMS + 7;

/// ★ THE CROWNS' BROAD-LEAF SHARE (B360) beside [`CROWN_COVER`]: one where the texel's stand is broad-leaved, nought for
/// needles (the litter's split stood for it while the litter was the crowns' cover).
pub const CROWN_BROAD: usize = LIFE_FORMS + 8;

/// ★ THE OPEN GROUND'S GREEN (the grass design §5, B311): Cai's green share between the crowns (Walter's open layer, `g_open`),
/// in the canopy mode's last slot — the grass clumps' height and density and the ground's grass fold read it. Read by no
/// other texel word.
pub const OPEN_GREEN: usize = LIFE_FORMS + 5;

/// ★ THE GRASS'S GREEN SEASONS (B315, [`vd_terrain::substance::ecotone::grass_green_seasons`] at the texel's own air): the
/// seasons' bits as a whole number in the canopy mode's slot after the open green; read by the grass's word only.
pub const GRASS_SEASONS: usize = LIFE_FORMS + 6;

/// ★ THE FOREST'S CHANCE (B291, the trees' edge): the share of the outcomes — the years' spread over the air and the rain — in
/// which the cell is a forest (BIOME1's conifer or broad-leaved form), whatever its green share; the trees stand on it
/// ([`Field::forest_at`]) so their edge is the ground's own, the floor's and the trees' one field. Read by no texel.
pub const FOREST_CHANCE: usize = LIFE_FORMS + 3;

/// ★ THE STAND'S TRUNK SPACE (B302, the forest from orbit) in the canopy mode's slot beside the species group: [`trunk_space`].
pub const TRUNK_SPACE: usize = LIFE_FORMS + 4;

/// ★ A STAND'S TRUNK SPACE OVER ITS CROWNS' DEPTH (B302): its canopy tree drawn as the pattern draws a crown — a sphere of its
/// law diameter under its top (`vd_client_render::try_trees::crown_raster`) — so the floor stands `top/crown − 1` crown depths
/// under the crowns; the canopy term's floor reads its joint gap through that height (the view's and the star's paths part
/// over it). E.g. a 25 m beech with a 9 m crown: 1.8.
#[must_use]
pub fn trunk_space(stand: &vd_terrain::forest::Stand) -> f64 {
    vd_terrain::plants::field::trunk_space(stand)
}

/// ★ A PLACE'S HEIGHT ON A BOOK'S FINEST HELD COARSER LEVEL (B303): at `(u, v)` in level-0 samples, the four samples of the
/// first level `k` (one to eight) held round it, read between them (a level-`k` sample the mean of `2^k` level-0 samples a side,
/// its centre `(i + ½)·2^k`); metres over the sea, `None` where no level holds them.
fn coarse_height(book: &FineBook, face: Face, u: f64, v: f64) -> Option<(u32, f64)> {
    (1u32..=8).find_map(|k| level_height(book, face, u, v, k).map(|z| (k, z)))
}

/// The four level-`k` samples round `(u, v)` (in level-0 samples; a level-`k` sample the mean of `2^k` level-0 samples a side,
/// its centre `(i + ½)·2^k`) and their bilinear weights.
fn level_corners(u: f64, v: f64, k: u32) -> [(i64, i64, f64); 4] {
    let span = f64::from(1u32 << k);
    let (fx, fy) = (u / span - 0.5, v / span - 0.5);
    let (x, y) = (fx.floor() as i64, fy.floor() as i64);
    let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
    [
        (x, y, (1.0 - ax) * (1.0 - ay)),
        (x + 1, y, ax * (1.0 - ay)),
        (x, y + 1, (1.0 - ax) * ay),
        (x + 1, y + 1, ax * ay),
    ]
}

/// ★ THE RUN-ON'S DISTRIBUTION AT A PLACE ON A FAR COPY (ruling B377 §2): at `(u, v)` in level-0 samples, each run-on class's
/// weight — the four level-`k` cells round the place read between them as [`level_height`] reads their heights, each cell's
/// bilinear weight times its share of its `4^k` level-0 cells in the class — so the far texels follow no cell's square edge
/// (ruling B233), and the weights sum to one; `None` where a cell's fold is not held ([`FineBook::runon_at`]).
///
/// **Example.** A place a quarter of the way from a valley's 512 m cell (half its cells of class 6) to a ridge's (all of class
/// 0): class 6 weighs 0.375, class 0 0.625.
fn fold_weights(book: &FineBook, face: Face, u: f64, v: f64, k: u32) -> Option<[f64; CLASSES]> {
    let whole = f64::from(1u32 << (2 * k));
    let mut out = [0.0; CLASSES];
    for (x, y, w) in level_corners(u, v, k) {
        let counts = book.runon_at(face, k, x, y)?;
        for (o, n) in out.iter_mut().zip(counts) {
            *o += w * f64::from(n) / whole;
        }
    }
    Some(out)
}

/// ★ A PLACE'S DRY SHARE ON A FAR COPY (ruling B377): one less the four level-`k` wet shares round `(u, v)` read between them (each
/// its level-0 cells' mean wet mark); a sample with no water word is dry.
fn level_dry(book: &FineBook, face: Face, u: f64, v: f64, k: u32) -> f64 {
    let full = f64::from(vd_terrain::fine::tile::WET_FULL);
    let wet: f64 = level_corners(u, v, k)
        .iter()
        .map(|&(x, y, w)| {
            w * book
                .wet_at(face, k, x, y)
                .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0))
        })
        .sum();
    1.0 - wet
}

/// A place's height on a book's level `k` ([`coarse_height`]'s one level): at `(u, v)` in level-0 samples, the four level-`k`
/// samples round it read between them; metres over the sea, `None` where the level does not hold them.
fn level_height(book: &FineBook, face: Face, u: f64, v: f64, k: u32) -> Option<f64> {
    let mut z = 0.0;
    for (x, y, w) in level_corners(u, v, k) {
        z += w * f64::from(book.sample_at(face, k, x, y)?) / 4.0;
    }
    Some(z)
}

/// ★ A PLACE'S DRY SHARE on a fine book (B303): one less its four level-0 samples' wet marks (the water that holds a sample whole,
/// a narrower river's share) read between them — the plants stand on the dry share alone; a sample with no water word is dry.
fn dry_share(book: &FineBook, face: Face, u: f64, v: f64) -> f64 {
    let (fx, fy) = (u - 0.5, v - 0.5);
    let (x, y) = (fx.floor() as i64, fy.floor() as i64);
    let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
    let full = f64::from(vd_terrain::fine::tile::WET_FULL);
    let wet: f64 = [
        (0, 0, (1.0 - ax) * (1.0 - ay)),
        (1, 0, ax * (1.0 - ay)),
        (0, 1, (1.0 - ax) * ay),
        (1, 1, ax * ay),
    ]
    .iter()
    .map(|&(dx, dy, w)| {
        w * book
            .wet0(face, x + dx, y + dy)
            .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0))
    })
    .sum();
    1.0 - wet
}

/// ★ A PLACE'S DRY SHARE ON THE FINEST WATER HELD (T4, B305; the plants' own [`dry_share`]): at the unit direction `dir` on a
/// body of `cells` rung-0 cells along a face's edge, the finest book whose water word is held there; `None` where no book
/// holds one (the caller keeps its own rule there). The trees stand on it as the plants do: a dry place under the sea's datum
/// that no water holds (an inland pocket, a delta's back swamp) keeps its trees.
#[must_use]
pub fn dry_at(
    artifact: &crate::artifact_book::ArtifactCache,
    dir: [f64; 3],
    cells: u32,
) -> Option<f64> {
    let face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(cells);
    let (cu, cv) = (at(t), at(s));
    [artifact.finer(), artifact.fine()]
        .into_iter()
        .flatten()
        .find_map(|book| {
            let cell = f64::from(1u32 << book.level().rung());
            let (u, v) = (cu / cell, cv / cell);
            book.wet0(face, u.floor() as i64, v.floor() as i64)
                .map(|_| dry_share(book, face, u, v))
        })
}

/// ★ IN A RIVER'S OWN WATER (ruling B344): whether the finest book's channels hold water at the rung-0 column under the unit
/// direction `dir` (on a body of `cells` rung-0 cells along a face's edge) — the water the sheet draws there. A narrower river is
/// only a share of its 16 m cell in the water map, so [`dry_at`] reads its cell mostly dry (MEASURED 2026-12-02: the savanna's
/// 3 m creek a quarter of its cell, the grass standing in it and hiding it from a walker): a plant or a hillslope rock never stands
/// in it.
#[must_use]
pub fn in_river(artifact: &crate::artifact_book::ArtifactCache, dir: [f64; 3], cells: u32) -> bool {
    let Some(book) = artifact.finer() else {
        return false;
    };
    let face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    let i = vd_seed::ladder::index_of(vd_seed::bend::unbend(t), cells);
    let j = vd_seed::ladder::index_of(vd_seed::bend::unbend(s), cells);
    matches!(
        book.shore_water(face, 0, 0, i, j),
        vd_terrain::fine::read::FineWater::River { .. }
    )
}

/// A species' group in the crowns' table (`vd_client_render::try_trees`' order): fir and spruce 0, pine 1, beech 2, the
/// broad-leaved evergreens 3 (holm oak and, T4, the tropical trees: the raster word holds two bits); ★ the shrubs (B319) with
/// their own leaves' group.
#[must_use]
pub fn species_group(species: vd_terrain::forest::Species) -> u8 {
    vd_terrain::plants::field::species_group(species)
}

/// ★ THE CROWNS' TWO KINDS AT A PLACE ([`Field::stand_pair`]; the descent film's straight edges, 2026-12-08): the heavier species
/// group's stand, the two heaviest groups' codes (one more than [`species_group`]; the second nought where one alone stands), the
/// heavier's share of the two, the broad-leaved share of all the stands and their trunk space's mean — each node's stand weighed
/// by its bilinear weight times its stems, as each tree draws its stand ([`vd_terrain::forest::tree_at`]).
#[derive(Clone, Copy, Debug)]
pub struct StandPair {
    pub stand: vd_terrain::forest::Stand,
    pub first: u8,
    pub second: u8,
    pub share: f64,
    pub broad: f64,
    pub trunk: f64,
}

impl StandPair {
    /// The canopy word's code: the heavier kind's code in the low three bits, the second's in the next three (the shader's
    /// `code_a` / `code_b`, `ladder_fade.wesl`).
    #[must_use]
    pub fn code(&self) -> f64 {
        f64::from(self.first) + 8.0 * f64::from(self.second)
    }
}

/// ★ THE CROWNS' TWO KINDS AS THE WORDS READ THEM ([`StandPair`]'s words): the two heaviest groups' codes, the heavier's share of the
/// two, the stands' broad-leaved share and trunk space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairWords {
    pub first: u8,
    pub second: u8,
    pub share: f64,
    pub broad: f64,
    pub trunk: f64,
}

/// ★ A SHRUB STAND AS THE WORDS READ IT: its code ([`shrub_code`]), its own species' group's code (one more than
/// [`species_group`]), whether it is the willows' and its trunk space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShrubWords {
    pub code: f64,
    pub group: f64,
    pub willow: bool,
    pub trunk: f64,
}

/// ★ WHAT A TEXEL'S CANOPY WORDS ARE MADE FROM (B398 step 4: one assembly for the near texel's law and the far canopy's fold): the
/// trees', the shrubs', the open green's and the herbs' shares, the shrubs' mean height, whether the wet ground holds half the
/// samples, the crowns' two kinds, the first shrub stand, each open form's share of the nodes' weight, the green seasons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyWords {
    pub c_trees: f64,
    pub c_shrubs: f64,
    pub g_open: f64,
    pub herbs: f64,
    pub shrub_h: f64,
    pub wet: bool,
    pub pair: Option<PairWords>,
    pub shrub: Option<ShrubWords>,
    pub open: [f64; LIFE_FORMS],
    pub seasons: Option<u32>,
}

/// ★ A TEXEL'S CANOPY WORDS (the forms the material words carry: the sward's forms, the litters, the crowns' cover, their kinds and
/// broad share, the trunk space, the open green, the green seasons) from [`CanopyWords`] — the one assembly a near texel's law and a
/// far texel's fold both run.
#[must_use]
pub fn canopy_forms(w: &CanopyWords) -> [f64; KINDS] {
    let c = (w.c_trees + w.c_shrubs).min(0.999);
    // Where no tree stand holds, the shrubs' own: the willows' where the wet ground holds most of them, else the pines'.
    let shrub_stand = w
        .shrub
        .filter(|_| w.pair.is_none() && w.c_shrubs > 0.0)
        .map(|s| {
            if w.wet {
                ShrubWords {
                    group: f64::from(species_group(vd_terrain::forest::Species::Willow)) + 1.0,
                    willow: true,
                    ..s
                }
            } else {
                s
            }
        });
    // The broad-leaved share of the crowns (the stands' by their weights; a shrub texel's willows whole).
    let broad = match (shrub_stand, w.pair) {
        (Some(s), _) => {
            if s.willow {
                1.0
            } else {
                0.0
            }
        }
        (None, Some(p)) => p.broad,
        (None, None) => 1.0,
    };
    let mut forms = [0.0; KINDS];
    // ★ THE HERBS UNDER THE CROWNS (B324, the bench's [`herb_light`]): the herbs on the whole floor at their light law's share, the
    // litter under the crowns where they leave it; without it today's — the open green between the crowns, the litter the crowns'
    // whole cover.
    let (sward, litter, sward_green) = if herb_light().is_some() {
        (w.herbs, c * (1.0 - w.herbs), w.herbs)
    } else {
        ((1.0 - c) * w.g_open, c, w.g_open)
    };
    for (f, share) in w.open.iter().enumerate() {
        forms[f] = share * sward;
    }
    forms[LIFE_FORMS] = broad * litter;
    forms[LIFE_FORMS + 1] = (1.0 - broad) * litter;
    forms[LIFE_FORMS + 2] = 0.0;
    forms[CROWN_COVER] = c;
    // (The broad channel: the heavier kind's share of the two where a second kind is named, the shader's blend of their looks; else
    // the broad-leaved share.)
    forms[CROWN_BROAD] = match w.pair {
        Some(p) if p.second > 0 && w.c_shrubs <= w.c_trees => p.share,
        _ => broad,
    };
    // ★ THE STAND'S SPECIES GROUP (B300's descent), one more than [`species_group`] in the forest chance's slot; ★ A SHRUB TEXEL
    // (B321: the shrubs outweigh the trees): the code past the trees' groups and its shrubs' mean height in the trunk slot.
    if w.c_shrubs > w.c_trees {
        forms[FOREST_CHANCE] = w.shrub.map_or(SHRUB_CODE, |s| s.code);
        forms[TRUNK_SPACE] = w.shrub_h;
    } else if let Some(p) = w.pair {
        forms[FOREST_CHANCE] = f64::from(p.first) + 8.0 * f64::from(p.second);
        forms[TRUNK_SPACE] = p.trunk;
    } else {
        forms[FOREST_CHANCE] = shrub_stand.map_or(0.0, |s| s.group);
        forms[TRUNK_SPACE] = shrub_stand.map_or(0.0, |s| s.trunk);
    }
    forms[OPEN_GREEN] = sward_green;
    forms[GRASS_SEASONS] = w.seasons.map_or(0.0, f64::from);
    forms
}

/// ★ A FAR TEXEL'S CANOPY WORDS FROM THE FAR CANOPY'S FOLD (ruling B398 step 4): the fold's means, its stems' two heaviest groups, its
/// shrubs' code (its own kind the pines' unless the wet ground makes it the willows', its trunk space unknown: nought), each open
/// form's share of its nodes and its green seasons — [`canopy_forms`].
#[must_use]
pub fn far_canopy_forms(c: &vd_terrain::plants::far_canopy::Canopy) -> [f64; KINDS] {
    let pair = c.stand.map(|(w, broad, trunk)| {
        let (first, second, share) = two_heaviest(&w);
        PairWords {
            first,
            second,
            share,
            broad,
            trunk,
        }
    });
    canopy_forms(&CanopyWords {
        c_trees: c.trees,
        c_shrubs: c.shrubs,
        g_open: c.open,
        herbs: c.herbs,
        shrub_h: c.shrub_h,
        wet: c.wet >= 0.5,
        pair: pair.filter(|p| p.first > 0),
        shrub: c.shrub_code.map(|code| ShrubWords {
            code,
            group: f64::from(species_group(vd_terrain::forest::Species::DwarfPine)) + 1.0,
            willow: false,
            trunk: 0.0,
        }),
        open: c.forms,
        seasons: c.seasons,
    })
}

/// The two heaviest of the groups' weights `w` (by code, one more than the group): the codes and the first's share of the two.
#[must_use]
pub fn two_heaviest(w: &[f64; 8]) -> (u8, u8, f64) {
    let mut first = 0usize;
    for k in 1..8 {
        if w[k] > w[first] {
            first = k;
        }
    }
    let mut second = 0usize;
    for k in 1..8 {
        if k != first && w[k] > 0.0 && (second == 0 || w[k] > w[second]) {
            second = k;
        }
    }
    let share = if second == 0 {
        1.0
    } else {
        w[first] / (w[first] + w[second])
    };
    (first as u8, second as u8, share)
}

/// ★ WHETHER THE GROUND DRAWS ITS PLANTS BY THE CELLS' OWN LAW (the variants `sharp`, `spread`, `spread-today-alpha`): the
/// trees then stand by the same law ([`Field::forest_at`]); else by their nodes, as the ground.
#[must_use]
pub fn draws_cells() -> bool {
    matches!(
        mode(),
        Mode::Sharp | Mode::Spread | Mode::SpreadTodayAlpha | Mode::Canopy
    ) || canopy_on()
}

/// ★ THE CANOPY BY THE WATER IS THE DEFAULT (B293–B296, the owner: "Adopt and commit"): Walter's two layers set the trees' share
/// of each place and the ground's plants and floor beside every other mode (the rock's placing, B256, kept); `VD_CANOPY=0` a
/// run's control (today's node plants), `VD_BENCH_ECOTONE=canopy` the bench's own mode.
#[must_use]
pub fn canopy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() == Mode::Canopy
            || (mode() != Mode::Off && !std::env::var("VD_CANOPY").is_ok_and(|v| v.trim() == "0"))
    })
}

/// ★ THE FLOOR LIGHT WHERE THE HERBS GIVE OUT (B324, the owner: "Bench both at a forest edge"): Cai's own optimality at the
/// place (`T_c = 1 − L`) or LPJ-GUESS's daily floor-light minimum ([`eco::lpj_floor_light`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HerbLight {
    Cai,
    Lpj,
}

/// ★ THE HERBS UNDER THE CROWNS BY THE LIGHT THEY PASS — LPJ-GUESS's FLOOR LIGHT THE DEFAULT (B325, the owner on the forest
/// edge's renders: "The last one … is way more believable, let's go for it"): read once; `VD_HERB_LIGHT=cai` the bench's other
/// constant, `VD_HERB_LIGHT=off` a run's control (today's before B325: no herb under the crowns).
#[must_use]
pub fn herb_light() -> Option<HerbLight> {
    static ON: OnceLock<Option<HerbLight>> = OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("VD_HERB_LIGHT").as_deref().map(str::trim) {
            Ok("cai") => Some(HerbLight::Cai),
            Ok("off") => None,
            _ => Some(HerbLight::Lpj),
        },
    )
}

/// ★ WHETHER THE TREES AND THE GROUND STAND BY THE CANOPY'S WATER LAW ([`canopy_on`]).
#[must_use]
pub fn draws_canopy() -> bool {
    canopy_on()
}

/// The run-on plane's halo (cells of its level round a tile): the inflow of up to this far uphill is counted — the planet's shard's
/// fold routes the same window (ruling B377, [`vd_terrain::fine::runon::HALO`]).

/// What the laws read on one ground of one realm.
struct Laws {
    air: CellAir,
    law: PetLaw,
    cover: CoverClimate,
    wet: WetClimate,
    year_days: Gf,
    age: Gf,
    sea_m: f64,
}

/// A node's table: the forms' shares over the air (rows from `t0`, `step` apart) and the capacity ([`W_COLS`]).
struct NodeShares {
    t0: f64,
    step: f64,
    nt: usize,
    data: Vec<u8>,
}

impl NodeShares {
    fn read(&self, t: f64, w_mm: f64) -> Forms {
        let u = ((t - self.t0) / self.step).clamp(0.0, (self.nt - 1) as f64);
        let it = (u.floor() as usize).min(self.nt.saturating_sub(2));
        let ft = u - it as f64;
        let (iw, fw) = w_axis(w_mm);
        let mut out = [0.0; KINDS];
        for (a, wa) in [(it, 1.0 - ft), ((it + 1).min(self.nt - 1), ft)] {
            for (b, wb) in [(iw, 1.0 - fw), ((iw + 1).min(W_COLS - 1), fw)] {
                let at = (a * W_COLS + b) * KINDS;
                for (o, v) in out.iter_mut().zip(&self.data[at..at + KINDS]) {
                    *o += wa * wb * f64::from(*v) / 255.0;
                }
            }
        }
        out
    }
}

/// The capacity column of `w_mm` and the weight of the next.
fn w_axis(w_mm: f64) -> (usize, f64) {
    if w_mm <= 0.0 {
        (0, 0.0)
    } else if w_mm < 1.0 {
        (0, w_mm)
    } else {
        let v = (w_mm.log2() * 3.0).min((W_COLS - 2) as f64);
        let i = (v.floor() as usize).min(W_COLS - 3);
        (i + 1, v - i as f64)
    }
}

/// The capacity of column `k`, mm.
fn w_col(k: usize) -> f64 {
    if k == 0 {
        0.0
    } else {
        2f64.powf((k - 1) as f64 / 3.0)
    }
}

/// What the store was read on: the realm and its artifact with the late records landed under it.
type StoreId = (RealmId, crate::artifact_book::ArtifactStamp);

#[derive(Default)]
struct Store {
    id: Option<StoreId>,
    laws: Option<(Arc<Laws>, Arc<vd_terrain::plants::field::FieldLaws>)>,
    tables: BTreeMap<u32, Arc<NodeShares>>,
    points: BTreeMap<u32, Forms>,
    planes: BTreeMap<(u8, TileKey), Option<Arc<Vec<f32>>>>,
    order: VecDeque<(u8, TileKey)>,
    /// The 16 m tiles' ranks ([`Rank`]) and their order, held to [`KEPT_RANKS`]; each node's placing threshold.
    ranks: BTreeMap<TileKey, Arc<Rank>>,
    rank_order: VecDeque<TileKey>,
    thresholds: BTreeMap<TileKey, f32>,
    /// The 16 m tiles' run-on planes (B297's cost: one build a tile, not one a job), each with the held mask of the 3 × 3
    /// tiles its halo read (a neighbour arriving builds it again), held to [`KEPT_RUNON`].
    runon: BTreeMap<(u8, TileKey), (u16, Plane)>,
    runon_order: VecDeque<(u8, TileKey)>,
    /// ★ The 16 m tiles' canopy planes ([`CanopyPlane`]), each with its run-on plane's held mask (a neighbour arriving changes
    /// the run-on of the tile's edge cells and builds it again), held to [`KEPT_CANOPY`].
    /// (★ Ruling B399: by level — the 128 m level's planes beside the 16 m level's.)
    canopy: BTreeMap<PlaneKey, (u16, Arc<CanopyPlane>)>,
    canopy_order: VecDeque<PlaneKey>,
    /// The canopy planes a builder is making now (another builder waits for it: MEASURED, four builders made the same tile's
    /// plane at once, 1–2 s each).
    canopy_building: std::collections::BTreeSet<PlaneKey>,
}

/// The run-on planes kept (a 16 m tile's plane is 512² cells, 1 MB).
const KEPT_RUNON: usize = 64;

/// ★ THE CANOPY PLANE (the owner on the far views, 2026-12-04: "We need to fix those artifacts please - it absolutely
/// unbelievable"): the canopy law's parts at EVERY cell of a 16 m tile — each cell's own four nodes, its own height, run-on,
/// topsoil and dry share — and their means over squares of 2^k cells. MEASURED before it: the law was read at a fragment's
/// point between the cells' centres (the run-on's logarithm blended bilinearly) and a texel took sixteen such points, so (1) the
/// forest along a one-cell gully stood as a chain of beads on the 16 m lattice (the bilinear field's level line round each
/// cell's centre; ruling B233) and (2) a far texel 250 m to 4 km wide read its sixteen points — a thin gully forest hit or
/// missed — as blotches where the finer rungs drew ribbons (ruling B227: a coarser rung the fold of the finer). Now a point
/// reads the cells by the cubic B-spline (C², no lattice mark; its integral the cells' sum, so the fold of the smooth field
/// IS the cells' mean) and a far texel reads the planes' means over its own footprint.
type CanopyPlane = vd_terrain::plants::field::Plane;

/// The parts a cell holds: the trees' canopy, the open green between the crowns, the herbs, the grass, the shrubs, the shrubs'
/// share times their height (m, over the generator's `SHRUB_H_SCALE_M`), the place's wet mark (`water ≥ PET`), the wet shrubs'
/// mark, the bare rock's share by the 16 m soil law ([`one_soil`], B362) and the held share
/// (`vd_terrain::plants::field::PLANE_BYTES`).
const PARTS: usize = vd_terrain::plants::field::PLANE_BYTES;
const P_SHRUBS: usize = 4;
const P_SHRUB_H: usize = 5;
const P_WET: usize = 6;
const P_WET_SHRUB: usize = 7;
const P_BARE: usize = 8;
/// The canopy planes kept at the least (a 16 m tile's is 512² cells of nine bytes with its means, ~3.1 MB) — and never fewer
/// than the 16 m tiles the book holds and a margin (MEASURED: 24 kept against a view's 44 tiles rebuilt each plane ~45 times,
/// 50 minutes of the builders' time, and the view's ground never landed).
const KEPT_CANOPY: usize = 32;
/// The planes kept past the book's own tiles.
const KEPT_CANOPY_MARGIN: usize = 8;

/// The cubic B-spline's four weights at the fraction `t` past the second cell's centre (Σ = 1, C²; the approximating spline:
/// a one-cell spike spreads over three cells and keeps its sum).
fn bspline(t: f64) -> [f64; 4] {
    let (t2, t3) = (t * t, t * t * t);
    let u = 1.0 - t;
    [
        u * u * u / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    ]
}

/// ★ THE CANOPY LAW TABULATED (ruling B379, the owner: "Tabulate + ahead"): `VD_CANOPY_TABLE=0` reads the law at every cell of a
/// canopy plane (the A/B control); unset, the plane reads each node's law from its table ([`LawTable`]).
#[must_use]
pub fn canopy_table() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| table_switch(std::env::var("VD_CANOPY_TABLE").ok().as_deref()))
}

/// The table's switch from its variable's value: on unless it says `0`.
fn table_switch(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// How a canopy plane reads the law at its cells (ruling B379's A/B and the bench's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneLaw {
    /// The law at every cell (today's before B379).
    Exact,
    /// Each node's law from its table ([`LawTable`]).
    Table,
}

impl PlaneLaw {
    /// The game's: the table unless [`canopy_table`] is off or the bench's rock store (a fourth input a cell reads,
    /// [`rock_store_mm`]) is set.
    #[must_use]
    pub fn game() -> PlaneLaw {
        if canopy_table() && rock_store_mm().is_none() {
            PlaneLaw::Table
        } else {
            PlaneLaw::Exact
        }
    }
}

/// The plane's parts by name, in [`PLANE_PARTS`]' order (the bench's columns).
pub const PLANE_PART_NAMES: [&str; PLANE_PARTS] = [
    "trees",
    "open",
    "herbs",
    "grass",
    "shrubs",
    "shrub_h",
    "wet",
    "wet_shrub",
    "bare",
];

/// The parts a canopy plane's cell holds ([`PLANE_PART_NAMES`]).
pub const PLANE_PARTS: usize = PARTS - 1;

/// ★ A CANOPY PLANE'S CELLS BEFORE THEIR BYTES (the bench's, ruling B379): `side²` cells in rows, each its parts
/// ([`PLANE_PART_NAMES`]; the shrubs' height word in metres times their share) or `None` where the cell is not held.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaneCells {
    pub side: usize,
    pub cells: Vec<Option<[f64; PLANE_PARTS]>>,
}

/// A table entry's values — the law's own values at a bucket, which it blends before it reads them: Walter's split (the trees'
/// canopy, the open green, the woody share, the share of the years the air lets a tree stand) and Cai's water and light limits
/// (the herbs' floor reads them, [`eco::herb_floor`]).
const LAW_VALUES: usize = 6;
const L_TREES: usize = 0;
const L_OPEN: usize = 1;
const L_WOODY: usize = 2;
const L_COLD: usize = 3;
const L_WATER: usize = 4;
const L_LIGHT: usize = 5;

/// ★ ONE NODE'S CANOPY LAW TABULATED OVER A PLANE (ruling B379): the law's values ([`Field::walter_bucket`], Cai's limits) at the
/// law's own buckets of the air (0.25 K) and the water (5 % of its logarithm) — the very points the law blends between, read in
/// its order and weights, so a cell reads the law's own blend — and at the very topsoil bucket (2 mm) each cell reads (the law
/// takes its nearest; never read between: MEASURED, the capacity read linearly between every 2nd to 8th bucket missed the law
/// by 0.07–0.13 of the crowns at single cells of thin soil on the steep tiles, `examples/canopy_table_bench.rs`). The air's rows
/// each hold the water's buckets their cells reach, each slot the topsoil buckets read there. Filled lazily: an entry is the
/// law's once a cell reads it. What the law reads after its blend (the herbs' floor, the shrubs' woody share past the trees'
/// years) is read at the cell, as the law reads it; the shrubs' law by the air's nearest bucket (as the law reads it), kept a
/// row, and the herbs' floor light by the seasons the air thaws, kept by them.
struct LawTable {
    /// The first row's air bucket (`tq`, the air `tq/4` K).
    tq0: i64,
    /// Each row's water buckets `lo..=hi` and its first slot.
    rows: Vec<(i64, i64, usize)>,
    /// Each (air, water) slot's entries: the topsoil bucket and the law's values there.
    slots: Vec<Vec<(i64, [f64; LAW_VALUES])>>,
    /// Each row's shrub law: `None` until read, then the shrubs' height (m) where the shrub tundra stands.
    shrub: Vec<Option<Option<f64>>>,
    /// The herbs' floor light by the thawed seasons' mask (LPJ-GUESS's: [`eco::lpj_floor_light`] reads the air only through them).
    light: Vec<(u64, Gf)>,
}

/// One node's reach over a plane, gathered before its table is made: each air row's water buckets.
#[derive(Default)]
struct LawReach {
    rows: BTreeMap<i64, (i64, i64)>,
}

impl LawReach {
    /// A cell's reading at the air `tq` bucket and the water `wq` (and the next of each: the law blends the two).
    fn add(&mut self, tq: i64, wq: i64) {
        for t in [tq, tq + 1] {
            let r = self.rows.entry(t).or_insert((wq, wq + 1));
            r.0 = r.0.min(wq);
            r.1 = r.1.max(wq + 1);
        }
    }
}

impl LawTable {
    /// The table over a node's reach; `None` for a reach of no cell.
    fn new(reach: &LawReach) -> Option<LawTable> {
        let (&tq0, _) = reach.rows.first_key_value()?;
        let (&tq1, _) = reach.rows.last_key_value()?;
        let mut rows = Vec::with_capacity((tq1 - tq0 + 1) as usize);
        let mut at = 0usize;
        for tq in tq0..=tq1 {
            let (lo, hi) = reach.rows.get(&tq).copied().unwrap_or((0, -1));
            rows.push((lo, hi, at));
            at += (hi - lo + 1).max(0) as usize;
        }
        Some(LawTable {
            tq0,
            shrub: vec![None; rows.len()],
            rows,
            slots: vec![Vec::new(); at],
            light: Vec::new(),
        })
    }

    /// The slot of the air bucket `tq` and the water bucket `wq`; `None` off the table.
    fn index(&self, tq: i64, wq: i64) -> Option<usize> {
        let (lo, hi, at) = *self.rows.get(usize::try_from(tq - self.tq0).ok()?)?;
        (lo..=hi).contains(&wq).then(|| at + (wq - lo) as usize)
    }

    /// The entries made, over the slots.
    fn entries(&self) -> usize {
        self.slots.iter().map(Vec::len).sum()
    }
}

/// The law's blend of one place on a node's table: the four slots round its air `x_t = 4t` and its water `x_w = 20·ln w`, in
/// the law's own order and weights ([`buckets`]), each at the topsoil bucket `q` — its entry made by `fill(tq, wq, q)` the first
/// time it is read; `None` off the table.
fn table_read(
    table: &mut LawTable,
    (x_t, x_w): (f64, f64),
    q: i64,
    fill: &mut dyn FnMut(i64, i64, i64) -> [f64; LAW_VALUES],
) -> Option<[f64; LAW_VALUES]> {
    let (t0, w0) = (x_t.floor(), x_w.floor());
    let (a, b) = (x_t - t0, x_w - w0);
    let (t0, w0) = (t0 as i64, w0 as i64);
    let mut out = [0.0; LAW_VALUES];
    for ((tq, wq), w) in [
        ((t0, w0), (1.0 - a) * (1.0 - b)),
        ((t0 + 1, w0), a * (1.0 - b)),
        ((t0, w0 + 1), (1.0 - a) * b),
        ((t0 + 1, w0 + 1), a * b),
    ] {
        // (A slot of no weight is never filled: the law at a bucket the place does not read.)
        if w == 0.0 {
            continue;
        }
        let i = table.index(tq, wq)?;
        let slot = &mut table.slots[i];
        let v = match slot.iter().find(|(c, _)| *c == q) {
            Some((_, v)) => *v,
            None => {
                let v = fill(tq, wq, q);
                // (Most slots hold one topsoil: held at one entry until a second comes.)
                slot.reserve_exact(1);
                slot.push((q, v));
                v
            }
        };
        for (o, x) in out.iter_mut().zip(v) {
            *o += w * x;
        }
    }
    Some(out)
}

/// ★ A 16 m CELL'S BARE ROCK BY ITS OWN STEADY-SOIL LAW ([`one_soil`], B362): its hillslope's share where the soil potential
/// stands at or under nought (no steady soil: sharply convex, or past the creep's critical slope); none where the potential is not
/// known or the cell is all river — the rule [`Field::bare_cell`] reads when one soil decides.
fn fine_bare(rank: &Rank, c: usize) -> f64 {
    let p = rank.potential[c];
    if p.is_nan() || p >= f32::MIN_POSITIVE {
        0.0
    } else {
        f64::from(rank.hill[c]).clamp(0.0, 1.0)
    }
}

/// The fine plants word's code byte's top bit ([`Field::fine_word`], B363): the column's bare byte is the soil potential about its
/// line ([`fine_potential_byte`]), not a share.
pub const FINE_LINE_FLAG: u8 = 0x80;

/// The potential the line's byte holds either side of nought (the steady law's `ln` of production over divergence; past it the
/// byte saturates), and the value a cell with none takes (all river, or no whole window: soil).
const POTENTIAL_SOIL: f64 = 2.0;

/// ★ THE SOIL POTENTIAL AS THE FINE WORD'S BARE BYTE (B363): `0.5 − s/(2·POTENTIAL_SOIL)` — its bare line (`s = 0`) at the byte's
/// half, the bare side above it (the shader draws the rock where the filtered byte passes a half).
#[must_use]
pub fn fine_potential_byte(s: f64) -> u8 {
    ((0.5 - s / (2.0 * POTENTIAL_SOIL)).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The 16 m tiles' ranks kept (about 3 MB each).
const KEPT_RANKS: usize = 32;

/// ★ ONE 16 m TILE'S CELLS AS THE PLACING READS THEM (the steady soil law, `vd_terrain::soil::tile_ground`): each cell's soil
/// potential (`NaN` where its soil's window is not whole or the cell is all river), its hillslope's share (the river's ground
/// is never the hillslope's rock) and its ground off the slope's own rock, `1 − (S/S_c)²` held to `[0, 1]` (the shader's
/// `slope_rock`, which the placed rock joins as the node's exposure does: `slope + (1 − slope)·placed`).
struct Rank {
    potential: Vec<f32>,
    hill: Vec<f32>,
    off_slope: Vec<f32>,
}

/// ★ A NODE'S PLACING THRESHOLD: the potential under which its cells' weights `(potential, weight)` reach `want` — the cells
/// taken lowest potential first (the steep spurs and the sharp crests the law strips first, the hollows last). Bare where
/// the potential stands under the threshold; minus infinity places nothing, plus infinity every cell.
///
/// **Example.** Potentials 3, 1, 2, 4 of weight one each and `want` 2: the cells at 1 and 2 bare, the threshold 3.
fn threshold(mut cells: Vec<(f32, f32)>, want: f64) -> f32 {
    if want <= 0.0 {
        return f32::NEG_INFINITY;
    }
    cells.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc = 0.0;
    for (p, w) in &cells {
        if acc >= want {
            return *p;
        }
        acc += f64::from(*w);
    }
    f32::INFINITY
}

/// ★ THE FOUR BUCKETS ROUND A PLACE'S AIR AND WATER (B359): the air in 0.25 K buckets, the water in 5 % of its logarithm, each
/// bucket's law at its centre; the place blends the four centres round it bilinearly (the law continuous; one bucket's value
/// alone stepped the plants by height and water).
fn buckets(t_k: f64, water: f64) -> [((i64, i64), f64); 4] {
    let (ft, fw) = (t_k * 4.0, water.max(1.0).ln() * 20.0);
    let (t0, w0) = (ft.floor(), fw.floor());
    let (a, b) = (ft - t0, fw - w0);
    let (t0, w0) = (t0 as i64, w0 as i64);
    [
        ((t0, w0), (1.0 - a) * (1.0 - b)),
        ((t0 + 1, w0), a * (1.0 - b)),
        ((t0, w0 + 1), (1.0 - a) * b),
        ((t0 + 1, w0 + 1), a * b),
    ]
}

/// The grasses' whole root depth's capacity, mm ([`eco::GRASS_ROOT_M`]).
fn grass_cap_mm() -> f64 {
    static CAP: OnceLock<f64> = OnceLock::new();
    *CAP.get_or_init(|| eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64())
}

/// ★ A PLACE'S TOPSOIL BUCKET (ruling B379; [`Field::walter_bucket`]'s, 2 mm): its capacity — the grasses' whole root depth where
/// none is held — held to that depth.
fn cap_bucket(cap: Option<f64>) -> i64 {
    let grass = grass_cap_mm();
    (cap.unwrap_or(grass).clamp(0.0, grass) / 2.0).round() as i64
}

/// A 16 m cell's ground ([`Field::cell_ground`]'s) on its tile's run-on and capacity planes read once (`at` its index in them):
/// its height (m), its run-on cells, its topsoil's capacity (mm; `None` where its soil's window is not whole) and its dry share.
fn tile_cell_ground(
    book: &FineBook,
    face: Face,
    (gx, gy): (i64, i64),
    at: usize,
    (runon, capacity): (&[f32], Option<&[f32]>),
) -> Option<(f64, f64, Option<f64>, f64)> {
    let z = f64::from(book.sample0(face, gx, gy)?) / 4.0;
    let upslope = f64::from(*runon.get(at)?).max(1.0);
    let cap = capacity
        .and_then(|p| p.get(at))
        .and_then(|c| c.is_finite().then(|| f64::from(*c)));
    let full = f64::from(vd_terrain::fine::tile::WET_FULL);
    let dry = 1.0
        - book
            .wet0(face, gx, gy)
            .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0));
    Some((z, upslope, cap, dry))
}

/// ★ THE CANOPY PLANES MADE (ruling B379): bumped whenever a plane joins the store — a piece that read a plane missing or older
/// is asked again only when it moved ([`crate::chunks::ChunkLane`]).
static PLANES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The canopy planes made since the start ([`PLANES_MADE`]).
#[must_use]
pub fn planes_made() -> u64 {
    PLANES_MADE.load(std::sync::atomic::Ordering::Relaxed)
}

/// (Tests: a plane made.)
#[cfg(test)]
pub(crate) fn note_plane_made() {
    PLANES_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// ★ WHETHER A PIECE'S CANOPY PLANES ARE MADE (ruling B379): each of `keys` (16 m tiles of `realm`'s ground `artifact`) no longer
/// held at its finest level, or kept in the store for the tile's held neighbours now ([`plane_fresh`]); each one not made is asked
/// of the builder ahead again (a plane the store let go is made again).
#[must_use]
pub fn planes_ready(realm: RealmId, artifact: &ArtifactCache, keys: &[PlaneKey]) -> bool {
    let waiting: Vec<PlaneKey> = {
        let s = store();
        let ours = s.id == Some((realm, artifact.stamp()));
        keys.iter()
            .copied()
            .filter(|key| {
                let Some(book) = level_book(artifact, key.0) else {
                    return false;
                };
                let mask = Field::held_mask(book, key.1.face, key.1.tx, key.1.ty);
                let kept = s.canopy.get(key).filter(|_| ours).map(|(m, _)| *m);
                !plane_fresh(mask, kept)
            })
            .collect()
    };
    for &key in &waiting {
        crate::canopy_ahead::ask(realm, key);
    }
    waiting.is_empty()
}

/// A level's book of a realm's ground (ruling B399: the planes by level).
fn level_book(
    artifact: &ArtifactCache,
    level: vd_terrain::fine::level::FineLevel,
) -> Option<&FineBook> {
    match level {
        vd_terrain::fine::level::FineLevel::L1 => artifact.fine().map(|b| &**b),
        vd_terrain::fine::level::FineLevel::L2 => artifact.finer().map(|b| &**b),
    }
}

/// ★ A CANOPY PLANE'S RULE (ruling B379): a tile whose finest level is not held (`mask`'s middle bit, [`Field::held_mask`]) waits
/// for nothing; a held one for a kept plane made with the held neighbours `mask` now.
fn plane_fresh(mask: u16, kept: Option<u16>) -> bool {
    mask & (1 << 4) == 0 || kept == Some(mask)
}

/// ★ THE HERBS' FLOOR LIGHT AT THE AIR `t_k` (ruling B379; [`eco::lpj_floor_light`]): the law reads the air only through the
/// seasons it thaws, so the light is kept by their mask in `kept` (a table's) — the law's own value, read once a mask.
fn lpj_light(place: &Place, t_k: Gf, kept: Option<&mut Vec<(u64, Gf)>>) -> Gf {
    let zero_c = Gf::from_f64(273.15);
    let Some(kept) = kept.filter(|_| place.anomaly_k.len() <= 64) else {
        return eco::lpj_floor_light(place, t_k);
    };
    let mask = place
        .anomaly_k
        .iter()
        .enumerate()
        .fold(0u64, |m, (s, a)| m | (u64::from(t_k + *a > zero_c) << s));
    if let Some(&(_, l)) = kept.iter().find(|(m, _)| *m == mask) {
        return l;
    }
    let l = eco::lpj_floor_light(place, t_k);
    kept.push((mask, l));
    l
}

/// ★ THE CASCADE'S AIR KEY (ruling B379): the frozen seasons as a mask (season `s` the bit `s`), the air's bucket `tq` aside —
/// or, past 64 seasons, the bucket itself (a mask cannot hold them; the key then as fine as the air's).
fn frozen_key(frozen: &[bool], tq: i64) -> (u64, i64) {
    if frozen.len() > 64 {
        return (u64::MAX, tq);
    }
    let mask = frozen
        .iter()
        .enumerate()
        .fold(0u64, |m, (s, f)| m | (u64::from(*f) << s));
    (mask, i64::MIN)
}

fn store() -> std::sync::MutexGuard<'static, Store> {
    store_lock()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The store's mutex ([`store`]) and, beside it, the wake of the builders waiting for a canopy plane another builder makes.
fn store_lock() -> &'static Mutex<Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE.get_or_init(Mutex::default)
}

/// ★ A CANOPY PLANE'S MAKING CLAIMED BY ONE BUILDER ([`Store::canopy_building`]), released when dropped — the plane made or not
/// (a panic in the law: ruling B379's builders ahead outlive one) — and the waiters woken, so none waits for a plane nobody makes.
struct Making(PlaneKey);

impl Drop for Making {
    fn drop(&mut self) {
        store().canopy_building.remove(&self.0);
        plane_made().notify_all();
    }
}

/// A canopy plane made ([`Field::canopy_plane`]'s waiters wake on it; the lib never sleeps).
fn plane_made() -> &'static std::sync::Condvar {
    static MADE: OnceLock<std::sync::Condvar> = OnceLock::new();
    MADE.get_or_init(std::sync::Condvar::new)
}

fn charters() -> std::sync::MutexGuard<'static, BTreeMap<RealmId, SolveWords>> {
    static CHARTERS: OnceLock<Mutex<BTreeMap<RealmId, SolveWords>>> = OnceLock::new();
    CHARTERS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// State a realm's charter words (the lapse's and the demand's; only kept while the switch is on).
pub fn set_charter(realm: RealmId, words: SolveWords) {
    if mode() != Mode::Off {
        charters().insert(realm, words);
    }
}

/// A tile's capacity plane (mm; NaN where no ground), `None` where the tile is not held.
type Plane = Option<Arc<Vec<f32>>>;

/// The cascade's key: the node, the topsoil's bucket, the water's, the frozen seasons ([`frozen_key`]) and the bench's store.
type PhiKey = (u32, i64, i64, (u64, i64), i64);

/// A place's ground for the plants' laws: its height (m), its run-on cells, its topsoil's capacity (mm, where held) and its dry
/// share.
type CellGround = (f64, f64, Option<f64>, f64);

/// A cell's two readings of the canopy law: the trees', the open green's, the herbs' and the grass's shares; the shrubs' share,
/// the wet mark and the shrubs' height.
type CellParts = ((f64, f64, f64, f64), (f64, bool, f64));

/// One node's inputs.
struct NodeIn {
    place: Place,
    rain: f64,
    pet: f64,
    /// ★ Its runoff, mm a year (the game's Turc–Pike law on its rain and demand), read once a node (ruling B379: every cell's water
    /// read it — [`point_water`]).
    runoff: f64,
}

/// ★ THE FORMS' SHARES at the air rows `t_rows` (K) and the capacities `w_cols` (mm) of a node: the law at each point
/// (`sharp`), or its mean over the years' air and rain.
fn shares(laws: &Laws, mode: Mode, node: &NodeIn, t_rows: &[f64], w_cols: &[f64]) -> Vec<Forms> {
    let g = Gf::from_f64;
    let spread = !matches!(mode, Mode::Sharp | Mode::Node);
    let sigma = if spread {
        eco::annual_sigma_k(node.place.a1_k).to_f64()
    } else {
        0.0
    };
    let s_p = if spread {
        eco::lognormal_sigma_of_mad(eco::conrad_relative_variability(g(node.rain))).to_f64()
    } else {
        0.0
    };
    let lnqs: Vec<f64> = if spread {
        (0..RAIN_STRATA)
            .map(|j| {
                let z = eco::normal_quantile(g((j as f64 + 0.5) / RAIN_STRATA as f64)).to_f64();
                -s_p * s_p / 2.0 + s_p * z
            })
            .collect()
    } else {
        vec![0.0]
    };
    // The law's rows: the output's own with no spread, else a quarter of a kelvin apart over the output's range and four
    // deviations past its ends.
    let (lo, hi) = t_rows
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), t| {
            (a.min(*t), b.max(*t))
        });
    let inner: Vec<f64> = if sigma > 0.0 {
        let dt = 0.25f64.min(sigma / 3.0);
        let n = ((hi - lo + 8.0 * sigma) / dt).ceil() as usize + 1;
        (0..n).map(|k| lo - 4.0 * sigma + dt * k as f64).collect()
    } else {
        t_rows.to_vec()
    };
    let freezing = g(273.15);
    let mut law_rows: Vec<Forms> = Vec::with_capacity(inner.len() * w_cols.len());
    for &t in &inner {
        let tk = g(t);
        let h = laws.air.height_of_k(node.place.sea_air_k, tk);
        let climate = plant_climate(tk, &node.place.anomaly_k, laws.year_days);
        let demand = laws.law.seasons(&node.place, tk, h, g(node.pet));
        let frozen: Vec<bool> = node
            .place
            .anomaly_k
            .iter()
            .map(|a| tk + *a <= freezing)
            .collect();
        let air: Vec<Gf> = node.place.anomaly_k.iter().map(|a| tk + *a).collect();
        let active = vd_terrain::substance::floor::active_sun(&air, &node.place.sun_w_m2);
        let moss_light = |green: f64| {
            vd_terrain::substance::floor::moss_persists(
                vd_terrain::substance::floor::floor_transmittance(g(green)),
                &active,
            )
        };
        let per_q: Vec<(Vec<Gf>, f64, f64)> = lnqs
            .iter()
            .map(|lnq| {
                let rain = node.rain * lnq.exp();
                let wet: Vec<Gf> = node.place.rain_share.iter().map(|r| *r * g(rain)).collect();
                let green = eco::green_at(&laws.cover, &node.place, tk, g(rain), h)
                    .to_f64()
                    .clamp(0.0, 1.0);
                (wet, green, rain)
            })
            .collect();
        for &w in w_cols {
            let mut out = [0.0; KINDS];
            if let Some(c) = &climate {
                for (wet, green, rain) in &per_q {
                    let alpha = if matches!(mode, Mode::SpreadTodayAlpha | Mode::Node) {
                        if node.pet > 0.0 {
                            g((rain / node.pet).min(1.0))
                        } else {
                            Gf::ZERO
                        }
                    } else {
                        eco::bucket_alpha(wet, &demand, &frozen, g(w))
                    };
                    let (form, kept) = kept_types(c, alpha);
                    let share = 1.0 / lnqs.len() as f64;
                    if matches!(form, LifeForm::Broadleaf | LifeForm::Conifer) {
                        out[FOREST_CHANCE] += share;
                    }
                    if floor_on() && matches!(form, LifeForm::Broadleaf | LifeForm::Conifer) {
                        let year: f64 = demand.iter().map(|d| d.to_f64()).sum();
                        let aet =
                            rain - vd_terrain::climate::runoff_mm_yr(g(*rain), g(year)).to_f64();
                        let f = vd_terrain::substance::floor::floor(
                            form,
                            kept,
                            g(*green),
                            g(aet),
                            moss_light(*green),
                        );
                        out[LIFE_FORMS] += share * f.broadleaf_litter.to_f64();
                        out[LIFE_FORMS + 1] += share * f.needle_litter.to_f64();
                        out[LIFE_FORMS + 2] += share * f.moss.to_f64();
                    } else if form != LifeForm::Bare {
                        out[form as usize] += share * green;
                    }
                }
            }
            law_rows.push(out);
        }
    }
    if sigma <= 0.0 {
        return law_rows;
    }
    let nw = w_cols.len();
    let mut result = Vec::with_capacity(t_rows.len() * nw);
    for &t in t_rows {
        let weights: Vec<f64> = inner
            .iter()
            .map(|x| (-(x - t) * (x - t) / (2.0 * sigma * sigma)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        for iw in 0..nw {
            let mut out = [0.0; KINDS];
            for (k, wt) in weights.iter().enumerate() {
                if *wt > 1.0e-6 {
                    for (o, v) in out.iter_mut().zip(law_rows[k * nw + iw]) {
                        *o += wt / total * v;
                    }
                }
            }
            result.push(out);
        }
    }
    result
}

/// ★ A PIECE'S ECOTONE FIELD: the laws of its realm's ground, the fine books it may sample and the nodes it has read.
pub struct Field<'a> {
    mode: Mode,
    /// The realm whose ground this is (the builder ahead's asks name it).
    realm: RealmId,
    /// ★ A READER AHEAD (ruling B379, [`Field::read_planes_ahead`]): the canopy planes are read as kept, never built nor waited for.
    ahead: bool,
    /// ★ The canopy planes this reader ahead found missing (`true`) or built before a neighbour landed (`false`).
    canopy_wait: BTreeMap<PlaneKey, bool>,
    laws: Arc<Laws>,
    /// ★ The generator's laws of this ground (ruling B391: the canopy planes made by `vd_terrain::plants::field`, one code with
    /// the planet's shard).
    field_laws: Arc<vd_terrain::plants::field::FieldLaws>,
    lattice: &'a MacroLattice,
    artifact: &'a ArtifactCache,
    tables: BTreeMap<u32, Option<Arc<NodeShares>>>,
    points: BTreeMap<u32, Option<Forms>>,
    planes: BTreeMap<(u8, i32, i32), Plane>,
    inputs: BTreeMap<u32, Option<(f64, f64)>>,
    /// The 16 m tiles' ranks this piece has read ([`Mode::Placed`]).
    ranks: BTreeMap<(i32, i32), Option<Arc<Rank>>>,
    /// The tiles' run-on planes ([`Mode::Canopy`]: each cell's multiple-flow upslope cells), by level and tile.
    runon: BTreeMap<(u8, i32, i32), Plane>,
    /// Each node's stand by the water ([`Field::water_stand`]).
    stands: BTreeMap<u32, Option<vd_terrain::forest::Stand>>,
    /// Each node's share of the years its air lets a tree stand, at the air rows read ([`Mode::Canopy`]).
    colds: BTreeMap<(u32, i64), f64>,
    /// Each node's deepest root zone of the tree kinds its air allows, mm (B294).
    roots: BTreeMap<u32, f64>,
    /// The deep layer's share of the water by node, topsoil, water, frozen seasons ([`frozen_key`]) and the bench's store below
    /// the grasses (B294: the cascade, cached).
    phis: BTreeMap<PhiKey, f64>,
    /// Inside the canopy's own reading of a texel's other forms (no second canopy inside it).
    canopy_inner: bool,
    /// Cai's green and its limits by node, air and water (B297: read once a key, the texels' cost).
    greens: BTreeMap<(u32, i64, i64), (Gf, Gf, Gf)>,
    /// Each node's open ground's form (B297).
    opens: BTreeMap<u32, usize>,
    /// ★ Each node's shrub stand (B319), and its shrub law by its air's bucket.
    shrub_stands: BTreeMap<u32, Option<vd_terrain::forest::Stand>>,
    shrub_laws: BTreeMap<(u32, i64), Option<(PlantClimate, Gf)>>,
    /// ★ Each node's grass green seasons by its air's bucket (B315: 0.25 K, as [`Field::walter`]'s).
    grass_seasons: BTreeMap<(u32, i64), u32>,
    /// Each node's climate input (B297's cost: a place built once a node, not once a sample).
    nodes_in: BTreeMap<u32, Option<Arc<NodeIn>>>,
    /// ★ The 16 m tiles' canopy planes this piece has read ([`CanopyPlane`]).
    canopy_planes: BTreeMap<PlaneKey, Option<Arc<CanopyPlane>>>,
    /// Each node's placing threshold this piece has read (the store's, without its lock a cell).
    thresholds_local: BTreeMap<u32, Option<f32>>,
    /// The body's substance words (B375's bench: the nodes' laws read again for their landslides' share) and each node's share.
    words: SubstanceWords,
    slide_e: BTreeMap<u32, f64>,
    /// (A bench's reading, `VD_DEBUG_PLANTS_NONE`, B373's stair-steps: the source of the last place's ground — 0 the 16 m plane,
    /// 1 the 128 m run-on, 2 a 128 m point without it, 3 the far copies' heights, 4 the nodes' rows, ★ 5 the far copies' run-on
    /// fold (ruling B377) — and each source's samples and crowns since the last take.)
    pub src_last: usize,
    pub src_n: [u32; SOURCES],
    pub src_c: [f64; SOURCES],
    /// (…and at the samples with the 128 m run-on, the law's crowns with it whole, without the topsoil's capacity, and with
    /// neither — the far copies' reading — over the same places.)
    pub src_alt: [f64; 3],
    /// (…and, ruling B377 §6.2, the run-on FOLD's reading at those samples ([`Field::runon_fold_reading`]) and the run-on law's crowns
    /// over the same samples, both on the landslides' soil, and their count.)
    pub src_fold: [f64; 2],
    pub src_fold_n: u32,
    /// The 128 m tiles' run-on folds the bench's reading made (levels [`FOLD_LO`]..=[`FOLD_TOP`]), by level and tile.
    runon_folds: BTreeMap<(u8, i32, i32), Option<Arc<RunonFold>>>,
}

/// A 128 m tile's run-on fold ([`vd_terrain::fine::runon::fold_levels`]): each level's cells' counts by run-on class.
type RunonFold = Vec<Vec<[u32; CLASSES]>>;

/// The far copies' levels the run-on fold covers (ruling B377 §2: levels 2–5 of a 128 m tile, 512 m to 4 km cells).
const FOLD_LO: u8 = vd_terrain::fine::tile::RUNON_FOLD_LO as u8;
const FOLD_TOP: u8 = vd_terrain::fine::read::MEAN_LEVELS as u8;

/// A fold's square for the far texels ([`Field::fold_square`]).
enum Fold {
    /// Its parts and held share.
    Held(([f64; PARTS - 1], f64)),
    /// Its tile's shipped plane holds only coarser levels.
    Coarser,
    /// Nothing held there.
    None,
}

/// The bench's sources of a place's ground ([`Field::src_last`]).
pub const SOURCES: usize = 6;
/// The far copies' run-on fold's source (ruling B377).
const SRC_FAR_FOLD: usize = 5;
/// The far copies' far words' source (ruling B399): the far fold's slot, which the words take the place of.
const SRC_FAR_WORDS: usize = SRC_FAR_FOLD;

/// ★ A PLACE'S GROUND FOR THE PLANTS' LAWS ([`Field::point_ground`]): ONE ground — its height (m over the sea), its run-on factor,
/// its topsoil's capacity where held and its dry share — or, on a far copy whose 128 m tile's run-on fold is held (ruling B377),
/// its run-on's DISTRIBUTION: one height and dry share, and each run-on class's weight with its upslope area (in 16 m cells), no
/// capacity — the law read at each class and weighted ([`Field::parts_of`]), since it is nonlinear in the area.
#[derive(Clone, Copy, Debug)]
enum Ground {
    One((f64, f64, Option<f64>, f64)),
    /// ★ A COARSE CELL's ground (rulings B414–B415, B419; the far design §19–20): its height, its OUTLET's whole upslope area (16 m
    /// cells), its topsoil's capacity and its dry share, and its ground's slope with the width of the cells it is read on — the law
    /// read over its 16 m cells' measured areas ([`shares_under`]), as the generator's 128 m plane reads it.
    Coarse((f64, f64, Option<f64>, f64), CoarseGround),
    Classes {
        z: f64,
        dry: f64,
        ground: CoarseGround,
        classes: [(f64, f64); CLASSES],
    },
    /// ★ THE FAR WORDS (ruling B399): the planet's shard's own answer of the canopy law at the far copy's cells round the place —
    /// the trees, the open green, the herbs, the grass, the shrubs, the shrubs' height (m) and the willows' wet share — read
    /// between the four cells, no law run here.
    Words([f64; 7]),
}

impl Ground {
    /// (A bench's reading: the height, the upslope area — the classes' weighted mean — and the dry share.)
    fn reading(self) -> (f64, f64, f64) {
        match self {
            Ground::One((z, upslope, _, dry)) | Ground::Coarse((z, upslope, _, dry), _) => (z, upslope, dry),
            Ground::Classes { z, dry, classes, .. } => {
                (z, classes.iter().map(|(w, a)| w * a).sum(), dry)
            }
            Ground::Words(_) => (f64::NAN, f64::NAN, f64::NAN),
        }
    }
}

/// ★ THE FAR WORDS ROUND A PLACE (ruling B399): the four level-`k` cells' words round `(u, v)` (in level-0 samples) read between
/// them — the canopy's seven values (the shrubs' height in metres); `None` where a cell's words are not held there.
fn word_parts(book: &FineBook, face: Face, u: f64, v: f64, k: u32) -> Option<[f64; 7]> {
    use vd_terrain::plants::far_words::{SHRUB_H, TREES, WET};
    let mut out = [0.0; 7];
    for (x, y, w) in level_corners(u, v, k) {
        let word = book.word_at(face, k, x, y)?;
        for (p, o) in (TREES..=WET).zip(out.iter_mut()) {
            let scale = if p == SHRUB_H {
                vd_terrain::plants::field::SHRUB_H_SCALE_M
            } else {
                1.0
            };
            *o += w * f64::from(word[p]) / 255.0 * scale;
        }
    }
    Some(out)
}

/// ★ THE CANOPY BY THE WATER ([`Mode::Canopy`]; B292–B293 bench).
impl Field<'_> {
    /// The run-on plane of the tile `(tx, ty)` of `book` on `face`: each cell's multiple-flow upslope cells
    /// ([`vd_terrain::fine::runon::runon_cells`], one implementation with the planet's shard's fold: ruling B377) over the tile
    /// and its level's halo of cells round it from the tiles beside it where held ([`vd_terrain::fine::runon::halo_of`]).
    fn runon_plane(
        &mut self,
        book: &FineBook,
        face: Face,
        tx: i32,
        ty: i32,
    ) -> Option<Arc<Vec<f32>>> {
        let level = book.level().id();
        if let Some(p) = self.runon.get(&(level, tx, ty)) {
            return p.clone();
        }
        let side = book.side() as i64;
        let n = i64::from(book.edge_cells());
        // The held mask of the 3 × 3 tiles the halo reads (a tile holds its level 0 whole or not at all).
        let mut mask = 0u16;
        for (k, (dx, dy)) in (-1..=1)
            .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
            .enumerate()
        {
            let (cx, cy) = (
                (i64::from(tx) + dx) * side + side / 2,
                (i64::from(ty) + dy) * side + side / 2,
            );
            if cx >= 0 && cy >= 0 && cx < n && cy < n && book.sample0(face, cx, cy).is_some() {
                mask |= 1 << k;
            }
        }
        let key = TileKey { face, tx, ty };
        let kept = store()
            .runon
            .get(&(level, key))
            .filter(|(m, _)| *m == mask)
            .map(|(_, p)| p.clone());
        if let Some(p) = kept {
            self.runon.insert((level, tx, ty), p.clone());
            return p;
        }
        let halo = vd_terrain::fine::runon::halo_of(book.level()) as i64;
        let w = side + 2 * halo;
        let (x0, y0) = (i64::from(tx) * side - halo, i64::from(ty) * side - halo);
        let mut h = Vec::with_capacity((w * w) as usize);
        let mut held = 0usize;
        for y in 0..w {
            for x in 0..w {
                let (cx, cy) = (x0 + x, y0 + y);
                let z = if cx < 0 || cy < 0 || cx >= n || cy >= n {
                    None
                } else {
                    book.sample0(face, cx, cy)
                };
                if z.is_some()
                    && (halo..halo + side).contains(&x)
                    && (halo..halo + side).contains(&y)
                {
                    held += 1;
                }
                h.push(z.map_or(f64::NAN, |q| f64::from(q) / 4.0));
            }
        }
        // (A tile partly held still routes: its missing cells pass and receive nothing — never a tile's edge drawn as no
        // trees, MEASURED: the whole-tile demand drew a straight forest edge at the treeline.)
        // ★ The square's areas by the one function the planet's shard folds (ruling B377: `vd_terrain::fine::runon::inner_areas`).
        let plane = (held > 0)
            .then(|| vd_terrain::fine::runon::inner_areas(&h, side as usize, halo as usize))
            .flatten()
            .map(|area| Arc::new(area.iter().map(|&a| a as f32).collect()));
        {
            let mut s = store();
            if s.runon
                .insert((level, key), (mask, plane.clone()))
                .is_none()
            {
                s.runon_order.push_back((level, key));
            }
            while s.runon_order.len() > KEPT_RUNON {
                if let Some(old) = s.runon_order.pop_front() {
                    s.runon.remove(&old);
                }
            }
        }
        self.runon.insert((level, tx, ty), plane.clone());
        plane
    }

    /// The height (m over the sea) and the run-on cells at `(u, v)` of `book`'s cells on `face`, between the cells' centres
    /// (the run-on's logarithm blended, so a channel's line is a ridge of the field, never a cell's square).
    fn sample_runon(&mut self, book: &FineBook, face: Face, u: f64, v: f64) -> Option<(f64, f64)> {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
        let n = i64::from(book.edge_cells());
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let (mut z, mut ln_a) = (0.0, 0.0);
        for (dx, dy, wt) in [
            (0, 0, (1.0 - ax) * (1.0 - ay)),
            (1, 0, ax * (1.0 - ay)),
            (0, 1, (1.0 - ax) * ay),
            (1, 1, ax * ay),
        ] {
            let (cx, cy) = (x + dx, y + dy);
            if cx < 0 || cy < 0 || cx >= n || cy >= n {
                return None;
            }
            let q = book.sample0(face, cx, cy)?;
            let plane = self.runon_plane(book, face, (cx >> s) as i32, (cy >> s) as i32)?;
            let a = f64::from(plane[(((cy & mask) << s) | (cx & mask)) as usize]).max(1.0);
            z += wt * f64::from(q) / 4.0;
            ln_a += wt * a.ln();
        }
        Some((z, ln_a.exp()))
    }

    /// The share of the years whose air at `t_k` lets a tree stand at node `node`'s place (any of BIOME1's tree types passing
    /// its temperature limits — its water aside — over the years' spread of the air, Huybers & Curry's σ, nine strata).
    fn cold_share(&mut self, node: u32, place: &Place, t_k: f64) -> f64 {
        // (The air in 0.25 K buckets, the law at the bucket's centre: B297's cost, one value a place.)
        let tq = (t_k * 4.0).round() as i64;
        let t_k = tq as f64 / 4.0;
        let key = (node, tq);
        if let Some(v) = self.colds.get(&key) {
            return *v;
        }
        let sigma = eco::annual_sigma_k(place.a1_k).to_f64();
        let year_days = self.laws.year_days;
        let passes = |z: f64| {
            plant_climate(Gf::from_f64(t_k + sigma * z), &place.anomaly_k, year_days).is_some_and(
                |c| {
                    let kept = kept_types(&c, Gf::ONE).1;
                    (0..eco::ROOT_RETURN_BY_TYPE.len())
                        .any(|k| kept & (1 << k) != 0 && eco::ROOT_RETURN_BY_TYPE[k].is_some())
                },
            )
        };
        // ★ THE YEARS' SHARE EXACT (B359): the nine strata bracket where the air's spread crosses the trees' limits, each
        // crossing found by halving, and the normal law's mass on the passing side summed — the share continuous in the air (the
        // strata's count stepped it by ninths: the treeline drawn in terraces, the gullies' lobes).
        let strata = 9;
        let zs: Vec<f64> = (0..strata)
            .map(|j| eco::normal_quantile(Gf::from_f64((j as f64 + 0.5) / strata as f64)).to_f64())
            .collect();
        let states: Vec<bool> = zs.iter().map(|&z| passes(z)).collect();
        let cdf = |z: f64| eco::normal_cdf(Gf::from_f64(z)).to_f64();
        let (mut v, mut from, mut state) = (0.0, 0.0, states[0]);
        for j in 0..strata - 1 {
            if states[j] == states[j + 1] {
                continue;
            }
            let (mut lo, mut hi) = (zs[j], zs[j + 1]);
            for _ in 0..12 {
                let mid = 0.5 * (lo + hi);
                if passes(mid) == states[j] {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let at = cdf(0.5 * (lo + hi));
            if state {
                v += at - from;
            }
            from = at;
            state = states[j + 1];
        }
        if state {
            v += 1.0 - from;
        }
        self.colds.insert(key, v);
        v
    }

    /// ★ THE CROWNS' TWO KINDS BY THE NODES' WEIGHTS ([`StandPair`]): each of `nodes`' stands ([`Field::water_stand`]) weighed by
    /// its weight times its stems; `None` where no node holds a stand. Before it the texel took the FIRST node holding a stand
    /// (the descent film, 2026-12-08: the term's kind, and its whole look, stepped along the node lattice — straight edges a
    /// node apart wherever neighbouring nodes held different kinds); the term now blends the two heaviest kinds by their share,
    /// as the trees mix over the nodes' spacing (B233).
    pub fn stand_pair(&mut self, nodes: &[(f64, u32)]) -> Option<StandPair> {
        let mut groups = [0.0f64; 8];
        let (mut total, mut broad, mut trunk) = (0.0, 0.0, 0.0);
        let mut heaviest: Option<(f64, vd_terrain::forest::Stand)> = None;
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some(st) = self.water_stand(n) else {
                continue;
            };
            let ww = w * st.stems_ha.to_f64().max(1.0e-9);
            groups[usize::from(species_group(st.species)) + 1] += ww;
            total += ww;
            if st.zone.broad_leaved() {
                broad += ww;
            }
            trunk += ww * trunk_space(&st);
            if heaviest.is_none_or(|(h, _)| ww > h) {
                heaviest = Some((ww, st));
            }
        }
        let (_, stand) = heaviest?;
        let (first, second, share) = two_heaviest(&groups);
        Some(StandPair {
            stand,
            first,
            second,
            share,
            broad: broad / total,
            trunk: trunk / total,
        })
    }

    /// ★ A NODE'S STAND BY THE WATER (B293): every tree kind whose TEMPERATURE limits the node's own air passes (BIOME1 decides
    /// the ground's form and the kinds, never whether a tree stands — the canopy study §4 B: in a grass-dominated biome the
    /// trees stand at the cover the water allows), the stand law ([`vd_terrain::forest::stand`]) on the node's green share,
    /// those kinds, the largest α their own root zones give ([`eco::root_zone_mm`] at their return periods: the mix's drought
    /// rank) and its year's `P − PET`; `None` where the air lets no tree stand. MEASURED before: the root zone's α as a gate
    /// left 94 % of the nodes round a treeline with no stand and the forest ended along the node grid.
    pub fn water_stand(&mut self, node: u32) -> Option<vd_terrain::forest::Stand> {
        if let Some(s) = self.stands.get(&node) {
            return *s;
        }
        let made = (|| {
            let input = self.node_in(node)?;
            let row = vd_terrain::substance::Rows::row(&**self.artifact.tiles(), node)?;
            let (sea_air, z) = self.node_air(node)?;
            let t = Gf::from_f64(sea_air - self.laws.air.lapse_k_m.to_f64() * z);
            let climate = plant_climate(t, &input.place.anomaly_k, self.laws.year_days)?;
            let g = Gf::from_f64;
            let rain: Vec<Gf> = input
                .place
                .rain_share
                .iter()
                .map(|r| *r * g(input.rain))
                .collect();
            let demand: Vec<Gf> = input
                .place
                .pet_share
                .iter()
                .map(|r| *r * g(input.pet))
                .collect();
            let frozen: Vec<bool> = input
                .place
                .anomaly_k
                .iter()
                .map(|a| t + *a <= g(273.15))
                .collect();
            // The kinds the air allows (BIOME1 at no want of water), the trees among them.
            let air_kept = kept_types(&climate, Gf::ONE).1;
            let trees: u16 = (0..eco::ROOT_RETURN_BY_TYPE.len())
                .filter(|&k| air_kept & (1 << k) != 0 && eco::ROOT_RETURN_BY_TYPE[k].is_some())
                .fold(0, |b, k| b | (1 << k));
            if trees == 0 {
                return None;
            }
            let mut alpha = Gf::ZERO;
            for l in [
                eco::ROOT_RETURN_SUMMERGREEN_YR,
                eco::ROOT_RETURN_NEEDLELEAF_YR,
                eco::ROOT_RETURN_EVERGREEN_BROADLEAF_YR,
            ] {
                let cap = eco::root_zone_mm(
                    g(input.rain),
                    g(input.pet),
                    (&input.place.rain_share, &input.place.pet_share),
                    g(l),
                );
                let a = eco::bucket_alpha(&rain, &demand, &frozen, cap);
                if (0..eco::ROOT_RETURN_BY_TYPE.len())
                    .any(|k| trees & (1 << k) != 0 && eco::ROOT_RETURN_BY_TYPE[k] == Some(l))
                {
                    alpha = alpha.greater(a);
                }
            }
            // The stand's cover: the node's own tree canopy by Walter's split (its row's air, rain and the grass's full root
            // depth); the points re-tile it at their own share.
            let grass_cap = eco::capacity_mm(g(eco::GRASS_ROOT_M)).to_f64();
            let (c_t, _, _, _) =
                self.walter(node, &input, t.to_f64(), (grass_cap, input.rain), None);
            let dir = self.dir(node);
            vd_terrain::forest::stand(
                g(c_t.max(1.0e-3)),
                (&climate, trees),
                alpha,
                (
                    vd_terrain::forest::p_minus_pet_mm(row)?,
                    vd_terrain::forest::growing_par_mj(&self.laws.cover, dir, row),
                ),
            )
        })();
        self.stands.insert(node, made);
        made
    }

    /// ★ THE CANOPY SHARE AT A POINT (B293): `(cu, cv)` of `face` in rung-0 cells, its nodes `nodes` with their weights — on
    /// the finest ground held there, its air at its height, its rain plus the run-on of its multiple-flow upslope area (each
    /// upslope cell's runoff by the game's Turc–Pike law), Cai's green share under that water times the share of the years its
    /// air lets a tree stand; the nodes' shares blended. `None` where no fine ground is held.
    pub fn canopy_at(&mut self, face: Face, at: (f64, f64), nodes: &[(f64, u32)]) -> Option<f64> {
        self.canopy_parts(face, at, nodes).map(|(c, _, _, _)| c)
    }

    /// ★ THE OPEN GROUND'S PLANTS AT A POINT (the grass design §3.1, `docs/investigation/2026-11-29/grass_by_law_design.md`):
    /// `(cu, cv)` of `face` in rung-0 cells, its nodes `nodes` with their weights — the trees' canopy `c`, the open ground's green
    /// between the crowns `g` (both on the place's dry share) and each life form's share of the open plants (the nodes' own open
    /// forms by their weights), as [`Field::texel`] draws them: the form `f` covers `(1 − c)·g·share[f]` of the ground — and
    /// ★ the shade herbs' (the ferns') fraction of that sward (B324's split under the bench's [`herb_light`]; nought without
    /// it). `None` where no fine ground or node answers.
    pub fn open_at(
        &mut self,
        face: Face,
        at: (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, f64, [f64; LIFE_FORMS], f64)> {
        let (c, g, herbs, grass) = self.canopy_parts(face, at, nodes)?;
        // ★ The shade herbs' fraction of the herb layer (B324's split, the ferns'): nought without the bench's light law.
        let ferns = if herbs > 1.0e-6 {
            ((herbs - grass) / herbs).clamp(0.0, 1.0)
        } else {
            0.0
        };
        // (★ B324: under the bench's light law the herbs stand on the whole floor at their own share — no ground is the
        // crowns' alone.)
        let (c, g) = if herb_light().is_some() {
            (0.0, herbs)
        } else {
            (c, g)
        };
        let mut shares = [0.0; LIFE_FORMS];
        let total: f64 = nodes.iter().map(|n| n.0).sum::<f64>().max(1.0e-12);
        for &(w, n) in nodes {
            if let Some(f) = self.open_form(n) {
                shares[f] += w / total;
            }
        }
        Some((c, g, shares, ferns))
    }

    /// ★ THE GRASS'S GREEN SEASONS AT A POINT (B315): `(cu, cv)` of `face` in rung-0 cells, its nodes with their weights — each
    /// node's [`vd_terrain::substance::ecotone::grass_green_seasons`] at the point's own air (the finest ground held's height,
    /// the lapse from the node's datum air), its row's year of rain and demand and the grasses' topsoil; a season green where
    /// the nodes holding it outweigh the rest. `None` where no node answers.
    pub fn grass_seasons(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<u32> {
        let artifact = self.artifact;
        // (Ruling B379: the 128 m level's height where a reader ahead's 16 m plane is not made yet, as the plants read it.)
        let missing = artifact
            .finer()
            .is_some_and(|b| self.plane_missing(b, face, (cu, cv)));
        let books: [Option<&FineBook>; 2] = [
            artifact.finer().filter(|_| !missing).map(|b| &**b),
            artifact.fine().map(|b| &**b),
        ];
        let mut z = None;
        for book in books.into_iter().flatten() {
            let cell = f64::from(1u32 << book.level().rung());
            if let Some((h, _, _)) = self.sample(book, face, cu / cell, cv / cell) {
                z = Some(h);
                break;
            }
        }
        // ★ THE FAR COPIES' HEIGHT (2026-12-15, the 2 500 km island's pale squares: where no finest level was held each node
        // voted its season at its own row's height, so the dry grass stood in the 8 km nodes' squares): the books' finest held
        // coarser level's height at the place, as the plants read it ([`Self::point_ground`], B303); the nodes' rows only where
        // none is held.
        if z.is_none() && season_far_height() {
            for book in books.into_iter().flatten() {
                let cell = f64::from(1u32 << book.level().rung());
                if let Some((_, h)) = coarse_height(book, face, cu / cell, cv / cell) {
                    z = Some(h);
                    break;
                }
            }
        }
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let w_grass = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M));
        let mut votes = [0.0f64; 32];
        let mut total = 0.0;
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let (Some(input), Some((sea_air, zn))) = (self.node_in(n), self.node_air(n)) else {
                continue;
            };
            let t = sea_air - lapse * z.unwrap_or(zn);
            let key = (n, (t * 4.0).round() as i64);
            let mask = match self.grass_seasons.get(&key) {
                Some(m) => *m,
                None => {
                    let seasons = input.place.anomaly_k.len().max(1);
                    let m = eco::grass_green_seasons(
                        &input.place,
                        Gf::from_f64(key.1 as f64 / 4.0),
                        (Gf::from_f64(input.rain), Gf::from_f64(input.pet)),
                        w_grass,
                        self.laws.year_days / Gf::from_i64(seasons as i64),
                    );
                    self.grass_seasons.insert(key, m);
                    m
                }
            };
            for (s, v) in votes.iter_mut().enumerate() {
                if mask & (1 << s) != 0 {
                    *v += w;
                }
            }
            total += w;
        }
        (total > 0.0).then(|| {
            votes.iter().enumerate().fold(
                0u32,
                |m, (s, v)| if *v >= 0.5 * total { m | (1 << s) } else { m },
            )
        })
    }

    /// [`Field::canopy_at`]'s share and, beside it, the open ground's green share (the grasses' and shrubs': the place's rain
    /// alone, no run-on, no tree's air).
    fn canopy_parts(
        &mut self,
        face: Face,
        at: (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, f64, f64, f64)> {
        // ★ The canopy plane's cells by the B-spline where the 16 m tiles are held ([`CanopyPlane`]), else the law at the point.
        if let Some((p, _)) = self.smooth_parts(face, at) {
            self.src_last = 0;
            return Some((p[0], p[1], p[2], p[3]));
        }
        let ground = self.point_ground(face, at, nodes)?;
        let parts = self.parts_of(ground, nodes)?;
        let bench = self.src_last == 1 && debug_on(&DEBUG_TEXEL_NONE, "VD_DEBUG_PLANTS_NONE");
        if let (true, Ground::One((z, upslope, _, dry))) = (bench, ground) {
            let nocap = self
                .parts_on((z, upslope, None, dry), nodes)
                .map_or(0.0, |p| p.0);
            let neither = self
                .parts_on((z, 1.0, None, 1.0), nodes)
                .map_or(0.0, |p| p.0);
            self.src_alt[0] += parts.0;
            self.src_alt[1] += nocap;
            self.src_alt[2] += neither;
        }
        // ★ (B376: the trees stand on the soil the landslides' rock leaves at every level. Where the place's own run-on is read
        // (ruling B419) that water already counts what the rock sheds onto the soil about it: the crowns on the soil's share, as the
        // generator's coarse cells lay them ([`vd_terrain::plants::placing::on_soil`]). Where only a height is held, no water is
        // gathered: the lesser of the law's `c` and the soil's share — `c·(1 − bare)` there MEASURED the far rungs 12–17 % brighter
        // than the near ones at the glacier stand. The far words stand on their soil already.)
        let bare = crate::substance::landslide_on().then(|| {
            let (mut sum, mut tot) = (0.0, 0.0);
            for &(w, nd) in nodes {
                sum += w * self.landslide_e(nd);
                tot += w;
            }
            (sum / tot.max(1.0e-12)).clamp(0.0, 1.0)
        });
        let on_soil = |c: f64| match (bare, &ground) {
            (None, _) | (_, Ground::Words(_)) => c,
            (Some(b), Ground::Coarse(..) | Ground::Classes { .. }) => {
                c * vd_terrain::plants::placing::on_soil(c, b)
            }
            (Some(b), Ground::One(_)) => c.min(1.0 - b),
        };
        // (A bench's reading, `VD_DEBUG_PLANTS_NONE`, ruling B377 §6.2: the fold's reading at the place against the run-on law's.)
        if bench {
            let last = self.src_last;
            if let Some(fold) = self.runon_fold_reading(face, at, nodes) {
                self.src_fold[0] += on_soil(fold);
                self.src_fold[1] += on_soil(parts.0);
                self.src_fold_n += 1;
            }
            self.src_last = last;
        }
        Some((on_soil(parts.0), parts.1, parts.2, parts.3))
    }

    /// (A bench's reading, `VD_DEBUG_PLANTS_NONE`, ruling B377 §6.2: THE RUN-ON FOLD'S READING at `(cu, cv)` of `face` in rung-0
    /// cells, where the 128 m level's run-on holds the place — what a far copy's texel would read: the 128 m tile's run-on plane
    /// ([`Field::runon_plane`]) folded into its run-on classes ([`vd_terrain::fine::runon::fold_levels`], levels [`FOLD_LO`]..=
    /// [`FOLD_TOP`], kept by tile); at the level-[`FOLD_LO`] cell holding the place, the canopy law ([`Field::parts_on`]) at each
    /// class it counts, its upslope the class's area ([`class_area`]) in 16 m cells (× the 16 m cells a 128 m cell holds, as
    /// [`Field::point_ground`]'s), weighted by the class's share of the cell's cells; at the level-[`FOLD_LO`] far copy's height
    /// read between its samples ([`level_height`]; the cell's own sample where the four are not held), the cell's dry share
    /// (one less the mean wet mark of its level-0 cells: the far copy's wet share before its rounding), no capacity. The crowns
    /// before the landslides' rock; `None` where the tile's plane or fold cannot be made.)
    fn runon_fold_reading(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<f64> {
        let artifact = self.artifact;
        let book = &**artifact.fine()?;
        let cell = f64::from(1u32 << book.level().rung());
        let (u, v) = (cu / cell, cv / cell);
        let s = book.side_shift();
        let (x, y) = (u.floor() as i64, v.floor() as i64);
        let (tx, ty) = ((x >> s) as i32, (y >> s) as i32);
        let key = (book.level().id(), tx, ty);
        let fold = match self.runon_folds.get(&key) {
            Some(f) => f.clone(),
            None => {
                let f = self.runon_plane(book, face, tx, ty).and_then(|p| {
                    let area: Vec<f64> = p.iter().map(|&a| f64::from(a)).collect();
                    fold_levels(&area, book.side(), FOLD_LO, FOLD_TOP).map(Arc::new)
                });
                self.runon_folds.insert(key, f.clone());
                f
            }
        }?;
        let lo = u32::from(FOLD_LO);
        let mask = (1i64 << s) - 1;
        let (bx, by) = ((x & mask) >> lo, (y & mask) >> lo);
        let counts = *fold.first()?.get(((by << (s - lo)) | bx) as usize)?;
        let (x0, y0) = ((x >> lo) << lo, (y >> lo) << lo);
        let full = f64::from(vd_terrain::fine::tile::WET_FULL);
        let mut wet = 0.0;
        for dy in 0..1i64 << lo {
            for dx in 0..1i64 << lo {
                wet += book
                    .wet0(face, x0 + dx, y0 + dy)
                    .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0));
            }
        }
        let whole = f64::from(1u32 << (2 * lo));
        let dry = 1.0 - wet / whole;
        let z = level_height(book, face, u, v, lo).or_else(|| {
            book.sample_at(face, lo, x >> lo, y >> lo)
                .map(|q| f64::from(q) / 4.0)
        })?;
        let r16 = vd_terrain::fine::level::FineLevel::L2.rung();
        let per = f64::from(1u32 << (2 * book.level().rung().saturating_sub(r16)));
        let ground = ground_at(book, face, lo, (x >> lo, y >> lo));
        let mut crowns = 0.0;
        for (b, &n) in counts.iter().enumerate() {
            if n > 0 {
                for (q, a) in shares_under(ground, class_area(b) * per) {
                    let c = self.parts_on((z, a, None, dry), nodes).map_or(0.0, |p| p.0);
                    crowns += f64::from(n) / whole * q * c;
                }
            }
        }
        Some(crowns)
    }

    /// ★ The canopy law's parts on a place's [`Ground`] under its nodes: one ground's ([`Field::parts_on`]), or each run-on class's
    /// weighted by its share (ruling B377: the law over the distribution of the areas under a far copy's cells, as the near
    /// reading reads each cell's own).
    fn parts_of(&mut self, ground: Ground, nodes: &[(f64, u32)]) -> Option<(f64, f64, f64, f64)> {
        match ground {
            Ground::One(g) => self.parts_on(g, nodes),
            Ground::Coarse((z, outlet, cap, dry), ground) => {
                let mut sum = (0.0, 0.0, 0.0, 0.0);
                for (w, a) in shares_under(ground, outlet) {
                    let p = self.parts_on((z, a, cap, dry), nodes)?;
                    sum = (sum.0 + w * p.0, sum.1 + w * p.1, sum.2 + w * p.2, sum.3 + w * p.3);
                }
                Some(sum)
            }
            Ground::Words(p) => Some((p[0], p[1], p[2], p[3])),
            Ground::Classes { z, dry, ground, classes } => {
                let mut sum = (0.0, 0.0, 0.0, 0.0);
                // ★ Each class a 128 m cell's whole area, read over its 16 m cells' measured areas (ruling B419).
                let classes = classes.iter().filter(|(w, _)| *w > 0.0).flat_map(|&(w, a)| {
                    shares_under(ground, a).map(move |(q, aq)| (w * q, aq))
                });
                for (w, a) in classes {
                    if w > 0.0 {
                        let p = self.parts_on((z, a, None, dry), nodes)?;
                        sum = (
                            sum.0 + w * p.0,
                            sum.1 + w * p.1,
                            sum.2 + w * p.2,
                            sum.3 + w * p.3,
                        );
                    }
                }
                Some(sum)
            }
        }
    }

    /// The canopy law's parts on a place's ground `(z, upslope, cap, dry)` ([`Field::point_ground`]) under its nodes.
    fn parts_on(
        &mut self,
        (z, upslope, cap, dry): (f64, f64, Option<f64>, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, f64, f64, f64)> {
        let grass_cap = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64();
        let w1 = cap.unwrap_or(grass_cap).clamp(0.0, grass_cap);
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let (mut trees, mut open, mut herbs, mut grass, mut weight) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(n) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let water = point_water(&input, upslope);
            let (c_t, g_open, woody, _) =
                self.walter(n, &input, t, (w1, water), below_grass_mm(cap, grass_cap));
            trees += w * c_t;
            open += w * g_open;
            // ★ The herbs' floor (B324): under the woody layer — the trees, and past the treeline the shrubs where their law
            // stands them (the woody share whole) — by the light it passes; without the bench's law the open green between the
            // crowns (today's: no herb under them).
            // ★ …and the grass's part of them by its own floor light (B324's split): the shade herbs (the ferns) the rest.
            let (h, gr) = match herb_light() {
                Some(law) => {
                    let shade = if self.shrub_law(n, &input, t).is_some() {
                        woody
                    } else {
                        c_t
                    };
                    let h = self.herb(n, &input, t, water, shade, law);
                    let gr = eco::grass_of_herbs(Gf::from_f64(h), Gf::from_f64(shade)).to_f64();
                    (h, gr)
                }
                None => (g_open, g_open),
            };
            herbs += w * h;
            grass += w * gr;
            weight += w;
        }
        (weight > 0.0).then(|| {
            (
                dry * trees / weight,
                dry * open / weight,
                dry * herbs / weight,
                dry * grass / weight,
            )
        })
    }

    /// A node's input (kept) and its datum air, K.
    fn node_input(&mut self, n: u32) -> Option<(Arc<NodeIn>, f64)> {
        let input = match self.nodes_in.get(&n) {
            Some(v) => v.clone(),
            None => {
                let v = self.node_in(n).map(Arc::new);
                self.nodes_in.insert(n, v.clone());
                v
            }
        }?;
        let (sea_air, _) = self.node_air(n)?;
        Some((input, sea_air))
    }

    /// ★ THE SHRUBS AT A POINT (ruling B319): `(cu, cv)` of `face` in rung-0 cells, its nodes with their weights — on the finest
    /// ground held, at its own air, each node's woody share past the years its air lets a tree stand (the canopy law continues
    /// past the treeline) where BIOME4's rule lets a shrub stand there ([`vd_terrain::substance::shrub::shrub_form`]: the shrub
    /// tundra; the dwarf and prostrate forms wait for their meshes), whether the place is WET (its water — its rain and
    /// run-on — passes its demand: the willows' ground, B319 Q3) and its shrubs' height there (the shrub law at its own air,
    /// m), the nodes blended. `None` where no ground or node answers.
    pub fn shrub_at(
        &mut self,
        face: Face,
        at: (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, bool, f64)> {
        // ★ The canopy plane's cells by the B-spline where held ([`CanopyPlane`]), else the law at the point.
        if let Some((p, _)) = self.smooth_parts(face, at) {
            let h = if p[P_SHRUBS] > 1.0e-9 {
                p[P_SHRUB_H] / p[P_SHRUBS]
            } else {
                0.0
            };
            return Some((p[P_SHRUBS], p[P_WET] >= 0.5, h));
        }
        let ground = self.point_ground(face, at, nodes)?;
        self.shrub_of(ground, nodes)
    }

    /// ★ The shrubs on a place's [`Ground`]: one ground's ([`Field::shrub_on`]), or each run-on class's weighted by its share
    /// (ruling B377) — the wet mark where the wet classes weigh half or more, the height the place's air's (one for every class).
    fn shrub_of(&mut self, ground: Ground, nodes: &[(f64, u32)]) -> Option<(f64, bool, f64)> {
        match ground {
            Ground::One(g) => self.shrub_on(g, nodes),
            Ground::Coarse((z, outlet, cap, dry), ground) => {
                let (mut share, mut wet, mut height) = (0.0, 0.0, 0.0);
                for (w, a) in shares_under(ground, outlet) {
                    let (s, is_wet, h) = self.shrub_on((z, a, cap, dry), nodes)?;
                    share += w * s;
                    wet += w * f64::from(u8::from(is_wet));
                    height = h;
                }
                Some((share, wet >= 0.5, height))
            }
            Ground::Words(p) => Some((p[4], p[6] >= 0.5, p[5])),
            Ground::Classes { z, dry, ground, classes } => {
                let (mut share, mut wet, mut height) = (0.0, 0.0, 0.0);
                let classes = classes.iter().filter(|(w, _)| *w > 0.0).flat_map(|&(w, a)| {
                    shares_under(ground, a).map(move |(q, aq)| (w * q, aq))
                });
                for (w, a) in classes {
                    if w > 0.0 {
                        let (s, is_wet, h) = self.shrub_on((z, a, None, dry), nodes)?;
                        share += w * s;
                        wet += w * f64::from(u8::from(is_wet));
                        height = h;
                    }
                }
                Some((share, wet >= 0.5, height))
            }
        }
    }

    /// The shrubs' share, the wet mark and the shrubs' height on a place's ground `(z, upslope, cap, dry)` under its nodes.
    fn shrub_on(
        &mut self,
        (z, upslope, cap, dry): (f64, f64, Option<f64>, f64),
        nodes: &[(f64, u32)],
    ) -> Option<(f64, bool, f64)> {
        let grass_cap = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64();
        let w1 = cap.unwrap_or(grass_cap).clamp(0.0, grass_cap);
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let (mut shrubs, mut wet, mut weight, mut height, mut held) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(n) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let water = point_water(&input, upslope);
            if let Some((_, h)) = self.shrub_law(n, &input, t) {
                let (_, _, woody, cold) =
                    self.walter(n, &input, t, (w1, water), below_grass_mm(cap, grass_cap));
                shrubs += w * woody * (1.0 - cold);
                height += w * h.to_f64();
                held += w;
            }
            if water >= input.pet {
                wet += w;
            }
            weight += w;
        }
        (weight > 0.0).then(|| {
            (
                dry * shrubs / weight,
                wet >= 0.5 * weight,
                if held > 0.0 { height / held } else { 0.0 },
            )
        })
    }

    /// ★ A NODE'S SHRUB STAND (B319; [`vd_terrain::forest::shrub_stand`]): its ALPINE BELT — the law read up the node's relief
    /// from its row's air, in [`SHRUB_BELT_STEP_M`] steps to [`SHRUB_BELT_REACH_M`] over it, at the first air where BIOME4's rule
    /// names the shrub tundra and the woody share past the years a tree stands is held (a forest node's summits keep their
    /// shrubs) — its cover that share, its shrubs' height the shrub law's, the evergreen kind; each placed shrub's own point then
    /// sets its share, height and kind ([`Field::shrub_at`]). Kept by node.
    pub fn shrub_stand(&mut self, node: u32) -> Option<vd_terrain::forest::Stand> {
        if let Some(s) = self.shrub_stands.get(&node) {
            return *s;
        }
        let made = (|| {
            let (input, sea_air) = self.node_input(node)?;
            let (_, z) = self.node_air(node)?;
            let lapse = self.laws.air.lapse_k_m.to_f64();
            let grass_cap = eco::capacity_mm(Gf::from_f64(eco::GRASS_ROOT_M)).to_f64();
            (0..=(SHRUB_BELT_REACH_M / SHRUB_BELT_STEP_M) as i64).find_map(|k| {
                let t = sea_air - lapse * (z + k as f64 * SHRUB_BELT_STEP_M);
                let (climate, height) = self.shrub_law(node, &input, t)?;
                let (_, _, woody, cold) =
                    self.walter(node, &input, t, (grass_cap, input.rain), None);
                vd_terrain::forest::shrub_stand(
                    Gf::from_f64(woody * (1.0 - cold)),
                    height,
                    &climate,
                    Gf::ZERO,
                )
            })
        })();
        self.shrub_stands.insert(node, made);
        made
    }

    /// The shrub law at a node's climate at the air `t_k` (kept by node and 0.25 K): BIOME4's shrub tundra and the shrubs'
    /// height (CAVM's under the snow; [`vd_terrain::substance::shrub`]), with the plants' climate; `None` where no shrub
    /// tundra stands.
    fn shrub_law(&mut self, node: u32, input: &NodeIn, t_k: f64) -> Option<(PlantClimate, Gf)> {
        use vd_terrain::substance::shrub;
        let key = (node, (t_k * 4.0).round() as i64);
        if let Some(v) = self.shrub_laws.get(&key) {
            return *v;
        }
        let t = Gf::from_f64(key.1 as f64 / 4.0);
        let v = (|| {
            let climate = plant_climate(t, &input.place.anomaly_k, self.laws.year_days)?;
            let cold = self.cold_share(node, &input.place, t.to_f64());
            let got = shrub::shrubs_of(
                &climate,
                (t, &input.place.anomaly_k),
                (Gf::from_f64(input.rain), &input.place.rain_share),
                self.laws.year_days,
                Gf::from_f64(cold),
            );
            // (A bench's reading, `VD_DEBUG_SHRUB`: the first reads' parts.)
            if std::env::var("VD_DEBUG_SHRUB").is_ok() {
                static SEEN: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                    eprintln!(
                        "SHRUB node {node} t_c {:.1} gdd0 {:.0} gdd5 {:.0} tw {:.1} tc {:.1} freezes {} snow_mm {:.0} cold {cold:.2} got {:?}",
                        t.to_f64() - 273.15,
                        climate.gdd0.to_f64(),
                        climate.gdd5.to_f64(),
                        climate.tw_c.to_f64(),
                        climate.tc_c.to_f64(),
                        shrub::freezes(t, &input.place.anomaly_k),
                        shrub::snowpack_mm(
                            t,
                            &input.place.anomaly_k,
                            (Gf::from_f64(input.rain), &input.place.rain_share)
                        )
                        .to_f64(),
                        got.map(|(f, h)| (f, h.to_f64()))
                    );
                }
            }
            // (The meshes stand the low and tall shrubs; the dwarf and prostrate forms wait for their own.)
            let (form, height) = got?;
            (form == shrub::ShrubForm::Shrub).then_some((climate, height))
        })();
        self.shrub_laws.insert(key, v);
        v
    }

    /// ★ A POINT'S GROUND (the canopy's and the shrubs' one reading): `(cu, cv)` of `face` in rung-0 cells — its height, its
    /// run-on factor, its topsoil's capacity (where held) and its dry share, or on a far copy holding the run-on fold its run-on's
    /// distribution ([`Ground`]); `None` where no ground or node answers.
    fn point_ground(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<Ground> {
        let artifact = self.artifact;
        // ★ (Ruling B379: a reader ahead whose 16 m plane there is not made yet reads the 128 m level's law, as before the 16 m
        // tiles landed — never the 16 m law at the point, which builds the tile's run-on in the piece's own build.)
        let missing = artifact
            .finer()
            .is_some_and(|b| self.plane_missing(b, face, (cu, cv)));
        let books: [Option<&FineBook>; 2] = [
            artifact
                .finer()
                .filter(|_| !canopy_coarse() && !missing)
                .map(|b| &**b),
            artifact.fine().map(|b| &**b),
        ];
        // The place's height, its run-on and its topsoil's capacity on the finest ground held; where none is held, the nodes'
        // own rows, no run-on and the grass's full root depth (the canopy never stops at a held tile's edge).
        // ★ THE 128 m LEVEL'S OWN RUN-ON (ruling B371; the descent film's pop): on the 128 m tiles the place's upslope area by the
        // same routing on that level's ground, counted in 16 m cells (each 128 m cell holds 64), so the coarser level reads the
        // valleys' gathered water as the 16 m level does — MEASURED on 40 held 16 m tiles round the glacier stand: the 16 m cells'
        // fold 0.603 against the 128 m law's 0.523 without run-on (RMS 0.117 a 128 m cell) and 0.633 with it (RMS 0.051). Where
        // its plane cannot be made (the tile's level 0 not held), the place's own rain as before (`VD_BENCH_COARSE_RUNON=0` the
        // control).
        let mut fine = None;
        // ★ The ground's slope where the ground came from a coarser level's own run-on (`Ground::Coarse`).
        let mut coarse_cell = None;
        let r16 = vd_terrain::fine::level::FineLevel::L2.rung();
        for (k, book) in books.into_iter().enumerate() {
            let Some(book) = book else {
                continue;
            };
            let cell = f64::from(1u32 << book.level().rung());
            let (u, v) = (cu / cell, cv / cell);
            let got = if k == 0 {
                self.sample_runon(book, face, u, v)
            } else {
                // (The 16 m cells a 128 m cell holds: four to the power of the levels' rung difference.)
                let per = f64::from(1u32 << (2 * book.level().rung().saturating_sub(r16)));
                coarse_runon()
                    .then(|| self.sample_runon(book, face, u, v))
                    .flatten()
                    .map(|(z, a)| (z, (a * per).max(1.0)))
                    .or_else(|| self.sample(book, face, u, v).map(|(z, _, _)| (z, 1.0)))
            };
            if let Some((z, upslope)) = got {
                let cap = self.sample(book, face, u, v).map(|(_, c, _)| c);
                fine = Some(((z, upslope, cap), dry_share(book, face, u, v)));
                coarse_cell = (k != 0 && upslope > 1.0)
                    .then(|| ground_at(book, face, 0, (u.floor() as i64, v.floor() as i64)));
                self.src_last = if k == 0 {
                    0
                } else if upslope > 1.0 {
                    1
                } else {
                    2
                };
                break;
            }
        }
        // ★ THE FAR COPIES (B303, the pink blocks from orbit: where no finest level is held the plants read the nodes' rows, so
        // a high plateau's bare ground stood in the 8 km nodes' squares): the books' finest held coarser level at the place,
        // its height alone (no run-on, the grass's root depth), so the plants follow the solved ground's own outline.
        // ★ THE RUN-ON FOLD (ruling B377, `docs/investigation/2026-12-09/runon_fold_design.md`): where the 128 m tile's far copy holds
        // its run-on fold at the level the height is read at (level 2 where the height reads level 1), the law over the fold's
        // distribution read between the four cells round the place (each class at its representative area in 16 m cells, the
        // far copy's dry share there) — MEASURED within 0.2 % of the near run-on law (§6.2) where today's far reading had half its
        // crowns; where no fold is held, the height alone as before.
        if fine.is_none() {
            self.src_last = 4;
            for book in books.into_iter().flatten() {
                let cell = f64::from(1u32 << book.level().rung());
                let (u, v) = (cu / cell, cv / cell);
                let Some((k, z)) = coarse_height(book, face, u, v) else {
                    continue;
                };
                // ★ THE FAR WORDS (ruling B399): where the tile's far copy holds them, the shard's own answer — in place of the
                // law over the run-on fold, which no longer crosses with them.
                if far_words_on()
                    && let Some(p) = word_parts(book, face, u, v, k.max(u32::from(FOLD_LO)))
                {
                    self.src_last = SRC_FAR_WORDS;
                    return Some(Ground::Words(p));
                }
                let fold_k = k.max(u32::from(FOLD_LO));
                if let Some(weights) = fold_weights(book, face, u, v, fold_k) {
                    let per = f64::from(1u32 << (2 * book.level().rung().saturating_sub(r16)));
                    let mut classes = [(0.0, 0.0); CLASSES];
                    for (b, (c, w)) in classes.iter_mut().zip(weights).enumerate() {
                        *c = (w, class_area(b) * per);
                    }
                    self.src_last = SRC_FAR_FOLD;
                    return Some(Ground::Classes {
                        z,
                        dry: level_dry(book, face, u, v, k),
                        ground: ground_at(book, face, fold_k, ((u.floor() as i64) >> fold_k, (v.floor() as i64) >> fold_k)),
                        classes,
                    });
                }
                fine = Some(((z, 1.0, None), 1.0));
                self.src_last = 3;
                break;
            }
        }
        // ★ The place's dry share (B303): no plant stands in the water the finer levels hold (lakes, rivers' channels).
        let dry = fine.map_or(1.0, |f| f.1);
        let (z, upslope, cap) = match fine.map(|f| f.0) {
            Some(v) => v,
            None => {
                let (mut z, mut w) = (0.0, 0.0);
                for &(wt, n) in nodes {
                    if let Some((_, zn)) = self.node_air(n) {
                        z += wt * zn;
                        w += wt;
                    }
                }
                if w <= 0.0 {
                    return None;
                }
                (z / w, 1.0, None)
            }
        };
        Some(match coarse_cell {
            Some(ground) => Ground::Coarse((z, upslope, cap, dry), ground),
            None => Ground::One((z, upslope, cap, dry)),
        })
    }

    /// A node's OPEN ground's form (B297): BIOME1 at its row's air and today's α (`min(1, P/PET)`), a forest form's open ground
    /// read as grass; `None` for water or bare ground. Kept by node.
    fn open_form(&mut self, node: u32) -> Option<usize> {
        if let Some(f) = self.opens.get(&node) {
            return Some(*f).filter(|f| *f != usize::MAX);
        }
        let f = (|| {
            let input = self.node_in(node)?;
            let (sea_air, z) = self.node_air(node)?;
            let t = Gf::from_f64(sea_air - self.laws.air.lapse_k_m.to_f64() * z);
            let climate = plant_climate(t, &input.place.anomaly_k, self.laws.year_days)?;
            let alpha = if input.pet > 0.0 {
                (input.rain / input.pet).min(1.0)
            } else {
                1.0
            };
            let form = kept_types(&climate, Gf::from_f64(alpha)).0;
            match form {
                LifeForm::Bare => None,
                LifeForm::Broadleaf | LifeForm::Conifer => Some(LifeForm::Grass as usize),
                f => Some(f as usize),
            }
        })();
        self.opens.insert(node, f.unwrap_or(usize::MAX));
        f
    }

    /// The node's deepest root zone of the tree kinds its air at `t_k` allows, mm (B294; [`eco::root_zone_mm`] at each kind's
    /// return period), kept by node.
    fn root_zone(&mut self, node: u32, input: &NodeIn, t_k: f64) -> f64 {
        if let Some(r) = self.roots.get(&node) {
            return *r;
        }
        let g = Gf::from_f64;
        let kept = plant_climate(g(t_k), &input.place.anomaly_k, self.laws.year_days)
            .map_or(0, |c| kept_types(&c, Gf::ONE).1);
        let mut s_r = 0.0f64;
        for k in 0..eco::ROOT_RETURN_BY_TYPE.len() {
            if let Some(l) = eco::ROOT_RETURN_BY_TYPE[k].filter(|_| kept & (1 << k) != 0) {
                s_r = s_r.max(
                    eco::root_zone_mm(
                        g(input.rain),
                        g(input.pet),
                        (&input.place.rain_share, &input.place.pet_share),
                        g(l),
                    )
                    .to_f64(),
                );
            }
        }
        self.roots.insert(node, s_r);
        s_r
    }

    /// ★ WALTER'S SPLIT AT A PLACE (B294; the two-layer study §3): node `node`'s climate at the place's air `t_k`, its topsoil
    /// `w1` mm and its water `water` mm a year (rain and run-on) — Cai's green and its limits under that water, the cascade's
    /// deep share over the node's root zone, the trees' share — returns the trees' canopy (times the years its air allows a
    /// tree), the open ground's green between the crowns, ★ the woody share before the years' (B319: past the treeline the
    /// shrubs' — the canopy law continues) and the share of the years the air lets a tree stand.
    /// Cai's green with its two limits at a node's place, at the air `t_k` under `water` mm a year (`(G, W, L)`,
    /// [`eco::green_parts_at`]) — kept by the bucket (0.25 K, 5 % of the water in its logarithm), the law at its centre.
    fn green_parts(&mut self, node: u32, input: &NodeIn, t_k: f64, water: f64) -> (Gf, Gf, Gf) {
        // ★ BETWEEN THE BUCKETS (B359): the four buckets' centres round the air and the water, blended — the law continuous in
        // height and water (a bucket's value alone stepped the forest every 0.25 K, ~38 m of height: the gullies' lobes).
        let mut out = [0.0; 3];
        for ((tq, wq), w) in buckets(t_k, water) {
            let v = self.green_bucket(node, input, tq, wq);
            for (o, x) in out.iter_mut().zip([v.0, v.1, v.2]) {
                *o += w * x.to_f64();
            }
        }
        (
            Gf::from_f64(out[0]),
            Gf::from_f64(out[1]),
            Gf::from_f64(out[2]),
        )
    }

    /// Cai's green and its limits at the bucket `(tq, wq)`'s centre (the air `tq/4` K, the water `e^(wq/20)` mm), kept.
    fn green_bucket(&mut self, node: u32, input: &NodeIn, tq: i64, wq: i64) -> (Gf, Gf, Gf) {
        let (t_k, water) = (tq as f64 / 4.0, (wq as f64 / 20.0).exp());
        if let Some(v) = self.greens.get(&(node, tq, wq)) {
            return *v;
        }
        let g = Gf::from_f64;
        let height = self.laws.air.height_of_k(input.place.sea_air_k, g(t_k));
        let v = eco::green_parts_at(&self.laws.cover, &input.place, g(t_k), g(water), height);
        self.greens.insert((node, tq, wq), v);
        v
    }

    /// ★ THE HERBS' SHARE OF THE FLOOR at a node's place (B324, [`eco::herb_floor`]): under its woody layer's green `shade`
    /// (the trees' and the shrubs' past them), at the air `t_k` under `water`, by the light the woody layer passes — the herbs
    /// give out at the floor light `T_c` of the bench's [`herb_light`] (Cai's `1 − L`, or LPJ-GUESS's daily minimum).
    fn herb(
        &mut self,
        node: u32,
        input: &NodeIn,
        t_k: f64,
        water: f64,
        shade: f64,
        law: HerbLight,
    ) -> f64 {
        let (_, wl, ll) = self.green_parts(node, input, t_k, water);
        let t_c = match law {
            HerbLight::Cai => Gf::ONE - ll,
            HerbLight::Lpj => eco::lpj_floor_light(&input.place, Gf::from_f64(t_k)),
        };
        let h = eco::herb_floor(wl, Gf::from_f64(shade.clamp(0.0, 0.999)), t_c).to_f64();
        // (A bench's reading, `VD_DEBUG_HERB`: the first points' both constants, the shade and the herbs.)
        if debug_on(&DEBUG_HERB, "VD_DEBUG_HERB") {
            static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 60 {
                eprintln!(
                    "HERB node {node} t_k {t_k:.2} cai_tc {:.3} lpj_tc {:.3} water {:.3} shade {shade:.3} herbs {h:.3} grass {:.3}",
                    1.0 - ll.to_f64(),
                    eco::lpj_floor_light(&input.place, Gf::from_f64(t_k)).to_f64(),
                    wl.to_f64().min(9.99),
                    eco::grass_of_herbs(Gf::from_f64(h), Gf::from_f64(shade)).to_f64()
                );
            }
        }
        h
    }

    fn walter(
        &mut self,
        node: u32,
        input: &NodeIn,
        t_k: f64,
        (w1, water): (f64, f64),
        below: Option<f64>,
    ) -> (f64, f64, f64, f64) {
        // ★ BETWEEN THE BUCKETS (B359): the four buckets' centres round the air and the water, blended (see `green_parts`).
        let mut out = [0.0; 4];
        for ((tq, wq), w) in buckets(t_k, water) {
            let v = self.walter_bucket(node, input, (tq, wq), w1, below);
            for (o, x) in out.iter_mut().zip(v) {
                *o += w * x;
            }
        }
        (out[0], out[1], out[2], out[3])
    }

    /// Walter's split at the bucket `(tq, wq)`'s centre (the air `tq/4` K, the water `e^(wq/20)` mm), the topsoil `w1` mm.
    fn walter_bucket(
        &mut self,
        node: u32,
        input: &NodeIn,
        (tq, wq): (i64, i64),
        w1: f64,
        below: Option<f64>,
    ) -> [f64; 4] {
        let g = Gf::from_f64;
        // Each cache's key a bucket, its value the law AT THE BUCKET'S CENTRE (the air 0.25 K, the water 5 % in its
        // logarithm, the topsoil 2 mm).
        let (green, wl, ll) = self.green_bucket(node, input, tq, wq);
        let (t_k, water) = (tq as f64 / 4.0, (wq as f64 / 20.0).exp());
        let w1q = (w1 / 2.0).round() as i64;
        let w1 = w1q as f64 * 2.0;
        let cold = self.cold_share(node, &input.place, t_k);
        let s_r = self.root_zone(node, input, t_k);
        // (The bench's store below the grasses' roots, 2 mm buckets as the topsoil's; −1 none.)
        let bq = below.map_or(-1, |b| (b / 2.0).round() as i64);
        let deep = (s_r - w1)
            .max(0.0)
            .min(below.map_or(f64::INFINITY, |_| bq as f64 * 2.0));
        // ★ THE CASCADE KEYED BY ITS FROZEN SEASONS (ruling B379's exact half): the deep share reads the air only through which
        // seasons stand frozen, so the seasons' mask keys it in place of the air's bucket — the same value, the law run once a
        // mask (MEASURED: the plane's cost was the cascade run again at every 0.25 K of a mountain tile's air).
        let frozen: Vec<bool> = input
            .place
            .anomaly_k
            .iter()
            .map(|a| g(t_k) + *a <= g(273.15))
            .collect();
        let key = (node, w1q, wq, frozen_key(&frozen, tq), bq);
        let phi = match self.phis.get(&key) {
            Some(v) => *v,
            None => {
                let rain: Vec<Gf> = input
                    .place
                    .rain_share
                    .iter()
                    .map(|r| *r * g(water))
                    .collect();
                let demand: Vec<Gf> = input
                    .place
                    .pet_share
                    .iter()
                    .map(|r| *r * g(input.pet))
                    .collect();
                let v = eco::deep_share(&rain, &demand, &frozen, (g(w1), g(deep))).to_f64();
                self.phis.insert(key, v);
                v
            }
        };
        let gr = green.to_f64().clamp(0.0, 1.0);
        let woody = (eco::tree_share(green, (wl, ll), g(phi)).to_f64() * gr).clamp(0.0, 0.999);
        let c_t = (woody * cold).clamp(0.0, 0.999);
        // (A bench's reading, `VD_DEBUG_CANOPY`: the first points' parts — `=forest` only those whose canopy passes 0.3.)
        if debug_on(&DEBUG_CANOPY, "VD_DEBUG_CANOPY")
            && (c_t > 0.3 || std::env::var("VD_DEBUG_CANOPY").is_ok_and(|v| v.trim() != "forest"))
        {
            static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                eprintln!(
                    "CANOPY node {node} t_k {t_k:.2} water {water:.0} rain {:.0} pet {:.0} w1 {w1:.0} s_r {s_r:.0} green {gr:.3} wl {:.3} ll {:.3} phi {phi:.3} cold {cold:.3} tree_share {:.3} c_t {c_t:.3}",
                    input.rain,
                    input.pet,
                    wl.to_f64(),
                    ll.to_f64(),
                    eco::tree_share(green, (wl, ll), g(phi)).to_f64()
                );
            }
        }
        let g_open = ((gr - c_t) / (1.0 - c_t)).clamp(0.0, 1.0);
        [c_t, g_open, woody, cold]
    }
}

/// ★ THE CANOPY PLANE ([`CanopyPlane`]): built a 16 m tile at a time, read by the B-spline near and by its means far.
impl Field<'_> {
    /// A 16 m cell's ground at its centre — its height (m), its run-on cells, its topsoil's capacity (mm; `None` where its soil's
    /// window is not whole) and its dry share — the cell's own words (no neighbour's: a tile's edge cell reads as its middle's).
    fn cell_ground(
        &mut self,
        book: &FineBook,
        face: Face,
        (gx, gy): (i64, i64),
    ) -> Option<(f64, f64, Option<f64>, f64)> {
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let z = f64::from(book.sample0(face, gx, gy)?) / 4.0;
        let (tx, ty) = ((gx >> s) as i32, (gy >> s) as i32);
        let at = (((gy & mask) << s) | (gx & mask)) as usize;
        let upslope = f64::from(self.runon_plane(book, face, tx, ty)?[at]).max(1.0);
        let cap = self
            .plane(book, face, tx, ty)
            .and_then(|p| p[at].is_finite().then(|| f64::from(p[at])));
        let full = f64::from(vd_terrain::fine::tile::WET_FULL);
        let dry = 1.0
            - book
                .wet0(face, gx, gy)
                .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0));
        Some((z, upslope, cap, dry))
    }

    /// The held mask of the 3 × 3 tiles round `(tx, ty)` of `book` on `face` (the run-on's halo reads them; the middle bit 4).
    fn held_mask(book: &FineBook, face: Face, tx: i32, ty: i32) -> u16 {
        let side = book.side() as i64;
        let n = i64::from(book.edge_cells());
        let mut mask = 0u16;
        for (k, (dx, dy)) in (-1..=1)
            .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
            .enumerate()
        {
            let (cx, cy) = (
                (i64::from(tx) + dx) * side + side / 2,
                (i64::from(ty) + dy) * side + side / 2,
            );
            if cx >= 0 && cy >= 0 && cx < n && cy < n && book.sample0(face, cx, cy).is_some() {
                mask |= 1 << k;
            }
        }
        mask
    }

    /// The canopy plane of the 16 m tile `(tx, ty)` on `face`; `None` while the tile is not held. ★ A READER AHEAD (ruling B379,
    /// [`Field::read_planes_ahead`]) never builds a plane nor waits for one: it reads the plane kept (one built before a
    /// neighbour landed too, its edge's run-on the older), and names every plane it found missing or older in
    /// [`Field::canopy_wait`] and asks the builder ahead for it ([`crate::canopy_ahead::ask`]); a missing plane reads `None`, so the
    /// place reads the 128 m level's law ([`Field::point_ground`]).
    fn canopy_plane(
        &mut self,
        book: &FineBook,
        face: Face,
        tx: i32,
        ty: i32,
    ) -> Option<Arc<CanopyPlane>> {
        let tile = TileKey { face, tx, ty };
        let key = (book.level(), tile);
        if let Some(p) = self.canopy_planes.get(&key) {
            return p.clone();
        }
        let mask = Self::held_mask(book, face, tx, ty);
        if mask & (1 << 4) == 0 {
            // ★ THE SHARD'S PLANE WHERE THE 16 m TILE IS NOT HELD (the plants' design §9a step 6, one source at every rung): the
            // tile's record's whole plane is the field the planet's shard made on its finished ring, whole without the ground
            // tile — so a piece drawn before that tile lands reads it, not the coarser level's law (the descent's 128 m blocks).
            let shipped = self
                .shipped_plane(tile, book.side())
                .filter(|p| p.finest() == 0)
                .filter(|_| book.level() == vd_terrain::fine::level::FineLevel::L2);
            self.canopy_planes.insert(key, shipped.clone());
            return shipped;
        }
        if self.ahead {
            let kept = {
                let mut s = store();
                let got = s.canopy.get(&key).map(|(m, p)| (*m, Arc::clone(p)));
                if got.is_some()
                    && let Some(i) = s.canopy_order.iter().position(|k| *k == key)
                {
                    s.canopy_order.remove(i);
                    s.canopy_order.push_back(key);
                }
                got
            };
            let plane = match kept {
                Some((m, p)) => {
                    if m != mask {
                        self.canopy_wait.insert(key, false);
                        crate::canopy_ahead::ask(self.realm, key);
                    }
                    Some(p)
                }
                None => {
                    self.canopy_wait.insert(key, true);
                    crate::canopy_ahead::ask(self.realm, key);
                    None
                }
            };
            self.canopy_planes.insert(key, plane.clone());
            return plane;
        }
        // The kept plane, else this builder's to make — or another's making it: wait for it (a plane is 1–2 s of one core), woken
        // when a plane is made.
        let mut s = store();
        loop {
            if let Some(p) = s
                .canopy
                .get(&key)
                .filter(|(m, _)| *m == mask)
                .map(|(_, p)| Arc::clone(p))
            {
                // (Read again: the last to go.)
                if let Some(i) = s.canopy_order.iter().position(|k| *k == key) {
                    s.canopy_order.remove(i);
                    s.canopy_order.push_back(key);
                }
                drop(s);
                self.canopy_planes.insert(key, Some(Arc::clone(&p)));
                return Some(p);
            }
            if s.canopy_building.insert(key) {
                break;
            }
            s = plane_made()
                .wait(s)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(s);
        let making = Making(key);
        let side = book.side();
        // ★ THE SHARD'S PLANE WHERE IT CAME (rulings B386–B391): the tile's plants record's level 0, its means folded by the one
        // rule — the plane the planet's shard computed, never made here again.
        if let Some(plane) = self
            .artifact
            .plants()
            .filter(|_| book.level() == vd_terrain::fine::level::FineLevel::L2)
            .and_then(|b| b.get(&tile))
            .and_then(|t| t.whole.clone())
            .filter(|p| p.side() == side)
        {
            {
                let mut s = store();
                if s.canopy.insert(key, (mask, Arc::clone(&plane))).is_none() {
                    s.canopy_order.push_back(key);
                }
            }
            drop(making);
            self.canopy_planes.insert(key, Some(Arc::clone(&plane)));
            return Some(plane);
        }
        // (The bench's fold reading, `VD_BENCH_CANOPY_FOLD`: each 8 × 8 block's trees' canopy before the bare rock, summed.)
        let fold_bench = debug_on(&DEBUG_FOLD, "VD_BENCH_CANOPY_FOLD");
        let mut fold_acc: Vec<(f64, u32)> = vec![
            (0.0, 0);
            if fold_bench {
                (side / 8) * (side / 8)
            } else {
                0
            }
        ];
        // ★ THE GAME'S PLANE BY THE GENERATOR'S LAW (ruling B391, the plants' design §9a step 1): one code with the planet's
        // shard (`vd_terrain::plants::field`, under the float fence — byte for byte the client's own on the stored stands but the
        // shrubs' wet mark, now decided on the drawn byte); the client's own law stays for the benches (the law at every cell,
        // the fold's reading) until the client draws only what it is sent.
        let cells = if PlaneLaw::game() == PlaneLaw::Table && !fold_bench {
            vd_terrain::plants::field::LawField::new(
                Arc::clone(&self.field_laws),
                (self.lattice, &**self.artifact.tiles()),
                self.words,
                self.artifact.head.sea_m,
            )
            .tile_plane(book, face, (tx, ty))
        } else {
            self.plane_cells(book, face, (tx, ty), PlaneLaw::game(), &mut fold_acc)
        };
        let plane = Arc::new(CanopyPlane::new(side, &cells));
        if fold_bench {
            self.fold_reading(book, face, (tx, ty), &fold_acc);
        }
        // (A bench's dump, `VD_DEBUG_CANOPY_DUMP=<dir>`: each plane's trees' canopy and its run-on cells' logarithm as 8-bit
        // grey pictures, one a tile — the field the trees and the ground read, seen whole.)
        if let Ok(dir) = std::env::var("VD_DEBUG_CANOPY_DUMP") {
            let mut c = Vec::with_capacity(side * side);
            let mut r = Vec::with_capacity(side * side);
            let runon = self.runon_plane(book, face, tx, ty);
            for (i, cell) in cells.iter().enumerate() {
                c.push(cell.map_or(0u8, |p| (p[0] * 255.0).round().clamp(0.0, 255.0) as u8));
                let a = runon.as_ref().map_or(1.0, |p| f64::from(p[i]).max(1.0));
                r.push((a.ln() / 12.0 * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            for (name, data) in [("canopy", c), ("runon", r)] {
                let path = format!("{dir}/{name}_{face:?}_{tx}_{ty}.pgm");
                let mut bytes = format!("P5\n{side} {side}\n255\n").into_bytes();
                bytes.extend(data);
                let _ = std::fs::write(path, bytes);
            }
        }
        // (A bench's reading, `VD_DEBUG_CANOPY_PLANE`: each plane's held cells.)
        if debug_on(&DEBUG_PLANE, "VD_DEBUG_CANOPY_PLANE") {
            eprintln!(
                "CANOPY_PLANE {face:?} {tx} {ty} built, {} of {} cells held",
                cells.iter().filter(|c| c.is_some()).count(),
                cells.len()
            );
        }
        {
            let mut s = store();
            if s.canopy.insert(key, (mask, Arc::clone(&plane))).is_none() {
                s.canopy_order.push_back(key);
            }
            // ★ (Ruling B399: each level's planes held to their own count — the 16 m book's tiles, the 128 m book's finished ones.)
            let level = book.level();
            let tiles = if level == vd_terrain::fine::level::FineLevel::L2 {
                book.len()
            } else {
                book.keys()
                    .filter(|k| book.held_from(*k) == Some(0))
                    .count()
            };
            let kept = KEPT_CANOPY.max(tiles + KEPT_CANOPY_MARGIN);
            while s.canopy_order.iter().filter(|k| k.0 == level).count() > kept {
                let Some(i) = s.canopy_order.iter().position(|k| k.0 == level) else {
                    break;
                };
                if let Some(old) = s.canopy_order.remove(i) {
                    s.canopy.remove(&old);
                }
            }
        }
        PLANES_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        drop(making);
        self.canopy_planes.insert(key, Some(Arc::clone(&plane)));
        Some(plane)
    }

    /// ★ THE CANOPY PLANE'S CELLS (ruling B379): each 16 m cell of the tile `(tx, ty)` on `face` — its ground, its four nodes and
    /// the canopy law's parts on them by `law` (the law at the cell, or each node's [`LawTable`]), the shrubs, the wet marks and
    /// the bare rock as [`CanopyPlane`] holds them — and, into `fold` (8 × 8 blocks, when it holds them), each block's trees'
    /// canopy before the rock.
    fn plane_cells(
        &mut self,
        book: &FineBook,
        face: Face,
        (tx, ty): (i32, i32),
        law: PlaneLaw,
        fold: &mut [(f64, u32)],
    ) -> Vec<Option<[f64; PLANE_PARTS]>> {
        let side = book.side();
        let n = i64::from(book.edge_cells());
        let rung = book.level().rung();
        // ★ ONE SOIL (B362): the tile's cells' bare rock by its own steady-soil law ([`Rank`]), the crowns on what it leaves.
        let slide = crate::substance::landslide_on();
        let soil_rank = if one_soil() || slide {
            self.rank(book, face, tx, ty)
        } else {
            None
        };
        // (The tile's own run-on and capacity planes, read once: every cell is the tile's own.)
        let runon = self.runon_plane(book, face, tx, ty);
        let capacity = self.plane(book, face, tx, ty);
        let lattice = self.lattice;
        let at_cell = |x: i64, y: i64| -> Option<(CellGround, [(f64, u32); 4])> {
            let (gx, gy) = (
                i64::from(tx) * side as i64 + x,
                i64::from(ty) * side as i64 + y,
            );
            if gx >= n || gy >= n {
                return None;
            }
            let ground = tile_cell_ground(
                book,
                face,
                (gx, gy),
                (y as usize) * side + x as usize,
                (
                    runon.as_deref().map(Vec::as_slice)?,
                    capacity.as_deref().map(Vec::as_slice),
                ),
            )?;
            let nodes =
                vd_terrain::forest::nodes_around(lattice, face, rung, (gx as i32, gy as i32))
                    .map(|(nd, w)| (w.to_f64(), nd));
            Some((ground, nodes))
        };
        // ★ THE LAW TABULATED (ruling B379): each node's reach over the tile's cells first, then its table.
        let mut tables: BTreeMap<u32, Option<LawTable>> = BTreeMap::new();
        if law == PlaneLaw::Table {
            let lapse = self.laws.air.lapse_k_m.to_f64();
            let mut reach: BTreeMap<u32, LawReach> = BTreeMap::new();
            for y in 0..side as i64 {
                for x in 0..side as i64 {
                    let Some(((z, upslope, _, _), nodes)) = at_cell(x, y) else {
                        continue;
                    };
                    for &(w, nd) in &nodes {
                        if w <= 0.0 {
                            continue;
                        }
                        let Some((input, sea_air)) = self.node_input(nd) else {
                            continue;
                        };
                        let t = sea_air - lapse * z;
                        let water = point_water(&input, upslope);
                        if !reach.contains_key(&nd) {
                            // (The node's root zone is the law's at the first air it reads — its first cell's lower bucket, as the
                            // law at the cells reads it first: the same plane either way.)
                            let _ = self.root_zone(nd, &input, (t * 4.0).floor() / 4.0);
                        }
                        reach.entry(nd).or_default().add(
                            (t * 4.0).floor() as i64,
                            (water.max(1.0).ln() * 20.0).floor() as i64,
                        );
                    }
                }
            }
            tables = reach
                .iter()
                .map(|(nd, r)| (*nd, LawTable::new(r)))
                .collect();
        }
        let mut cells = Vec::with_capacity(side * side);
        for y in 0..side as i64 {
            for x in 0..side as i64 {
                let Some((ground, nodes)) = at_cell(x, y) else {
                    cells.push(None);
                    continue;
                };
                let got = match law {
                    PlaneLaw::Exact => self.parts_on(ground, &nodes).map(|p| {
                        (
                            p,
                            self.shrub_on(ground, &nodes).unwrap_or((0.0, false, 0.0)),
                        )
                    }),
                    PlaneLaw::Table => self.table_parts(&mut tables, ground, &nodes),
                };
                let Some(((c, o, h, g), (sh, wet, sh_h))) = got else {
                    cells.push(None);
                    continue;
                };
                if !fold.is_empty() {
                    let b = (y as usize / 8) * (side / 8) + x as usize / 8;
                    fold[b].0 += c;
                    fold[b].1 += 1;
                }
                let wet = if wet { 1.0 } else { 0.0 };
                let c_ix = (y as usize) * side + x as usize;
                let bare = match soil_rank.as_deref() {
                    // ★ (B375's bench: the nodes' landslides' shares placed over the cells by the soil's potential — each node's
                    // threshold its share's, blended by the nodes' weights as `bare_cell` does; the crowns on what it leaves.)
                    Some(r) if slide => {
                        let (pot, hill) = (r.potential[c_ix], f64::from(r.hill[c_ix]));
                        if pot.is_nan() {
                            0.0
                        } else {
                            let (mut sum, mut tot) = (0.0, 0.0);
                            for &(w, nd) in &nodes {
                                let e = self.landslide_e(nd);
                                sum += w * match self.node_threshold(book, face, nd, e) {
                                    Some(t) if pot < t => hill,
                                    Some(_) => 0.0,
                                    None => e,
                                };
                                tot += w;
                            }
                            (sum / tot.max(1.0e-12)).clamp(0.0, 1.0)
                        }
                    }
                    Some(r) => fine_bare(r, c_ix),
                    None => 0.0,
                };
                let (c, sh) = (c * (1.0 - bare), sh * (1.0 - bare));
                cells.push(Some([
                    c,
                    o,
                    h,
                    g,
                    sh,
                    sh * sh_h,
                    wet,
                    if sh > 0.0 { wet } else { 0.0 },
                    bare,
                ]));
            }
        }
        // (A bench's reading, `VD_DEBUG_CANOPY_PLANE`: the tables' nodes, entries and the entries the cells read — the law's runs.)
        if !tables.is_empty() && debug_on(&DEBUG_PLANE, "VD_DEBUG_CANOPY_PLANE") {
            let all: Vec<&LawTable> = tables.values().flatten().collect();
            eprintln!(
                "CANOPY_TABLE {face:?} {tx} {ty} nodes {} slots {} entries {}",
                all.len(),
                all.iter().map(|t| t.slots.len()).sum::<usize>(),
                all.iter().map(|t| t.entries()).sum::<usize>(),
            );
        }
        cells
    }

    /// ★ A CELL'S PARTS FROM ITS NODES' TABLES (ruling B379): [`Field::parts_on`]'s and [`Field::shrub_on`]'s blends of the nodes,
    /// each node's law read from its [`LawTable`] (the law at the cell where a node has none), the shrubs' law by the air's
    /// nearest bucket as the law reads it, the wet mark the cell's own; `None` where no node answers.
    fn table_parts(
        &mut self,
        tables: &mut BTreeMap<u32, Option<LawTable>>,
        (z, upslope, cap, dry): CellGround,
        nodes: &[(f64, u32)],
    ) -> Option<CellParts> {
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let q = cap_bucket(cap);
        let (mut trees, mut open, mut herbs, mut grass, mut weight) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut shrubs, mut wet, mut height, mut held) = (0.0, 0.0, 0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            let Some((input, sea_air)) = self.node_input(n) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let water = point_water(&input, upslope);
            let reading = (t * 4.0, water.max(1.0).ln() * 20.0);
            let (v, shrub, light) = match tables.get_mut(&n).and_then(Option::as_mut) {
                Some(table) => {
                    let v = table_read(table, reading, q, &mut |tq, wq, cq| {
                        self.law_point(n, &input, (tq, wq), cq)
                    });
                    let row = usize::try_from((t * 4.0).round() as i64 - table.tq0).ok();
                    let shrub = match row.and_then(|r| table.shrub.get(r).copied().flatten()) {
                        Some(s) => s,
                        None => {
                            let s = self.shrub_law(n, &input, t).map(|(_, h)| h.to_f64());
                            if let Some(slot) = row.and_then(|r| table.shrub.get_mut(r)) {
                                *slot = Some(s);
                            }
                            s
                        }
                    };
                    (v, shrub, Some(&mut table.light))
                }
                None => (
                    None,
                    self.shrub_law(n, &input, t).map(|(_, h)| h.to_f64()),
                    None,
                ),
            };
            // (Off the table — never, by its reach — the law at the cell.)
            let v = match v {
                Some(v) => v,
                None => self.node_law(n, &input, (t, water), cap),
            };
            trees += w * v[L_TREES];
            open += w * v[L_OPEN];
            // ★ The herbs' floor under the woody layer's blended shade, as [`Field::parts_on`] reads it (B324).
            let (h, gr) = match herb_light() {
                Some(law) => {
                    let shade = if shrub.is_some() {
                        v[L_WOODY]
                    } else {
                        v[L_TREES]
                    };
                    let t_c = match law {
                        HerbLight::Cai => Gf::ONE - Gf::from_f64(v[L_LIGHT]),
                        HerbLight::Lpj => lpj_light(&input.place, Gf::from_f64(t), light),
                    };
                    let h = eco::herb_floor(
                        Gf::from_f64(v[L_WATER]),
                        Gf::from_f64(shade.clamp(0.0, 0.999)),
                        t_c,
                    )
                    .to_f64();
                    (
                        h,
                        eco::grass_of_herbs(Gf::from_f64(h), Gf::from_f64(shade)).to_f64(),
                    )
                }
                None => (v[L_OPEN], v[L_OPEN]),
            };
            herbs += w * h;
            grass += w * gr;
            weight += w;
            if let Some(hgt) = shrub {
                shrubs += w * v[L_WOODY] * (1.0 - v[L_COLD]);
                height += w * hgt;
                held += w;
            }
            if water >= input.pet {
                wet += w;
            }
        }
        (weight > 0.0).then(|| {
            (
                (
                    dry * trees / weight,
                    dry * open / weight,
                    dry * herbs / weight,
                    dry * grass / weight,
                ),
                (
                    dry * shrubs / weight,
                    wet >= 0.5 * weight,
                    if held > 0.0 { height / held } else { 0.0 },
                ),
            )
        })
    }

    /// ★ ONE TABLE ENTRY (ruling B379): node `node`'s law at the air bucket `tq` (`tq/4` K), the water bucket `wq` (`e^(wq/20)`
    /// mm) and the topsoil's bucket `cq` (`2·cq` mm) — Walter's split there ([`Field::walter_bucket`]) and Cai's water and light
    /// limits ([`Field::green_bucket`]).
    fn law_point(
        &mut self,
        node: u32,
        input: &NodeIn,
        (tq, wq): (i64, i64),
        cq: i64,
    ) -> [f64; LAW_VALUES] {
        let [c_t, g_open, woody, cold] =
            self.walter_bucket(node, input, (tq, wq), cq as f64 * 2.0, None);
        let (_, wl, ll) = self.green_bucket(node, input, tq, wq);
        [c_t, g_open, woody, cold, wl.to_f64(), ll.to_f64()]
    }

    /// The table's values for one node at a place read by the law itself (`t` K, `water` mm a year, the topsoil `cap`): the
    /// fallback off a table, never reached by its reach.
    fn node_law(
        &mut self,
        node: u32,
        input: &NodeIn,
        (t, water): (f64, f64),
        cap: Option<f64>,
    ) -> [f64; LAW_VALUES] {
        let w1 = cap.unwrap_or(grass_cap_mm()).clamp(0.0, grass_cap_mm());
        let (c_t, g_open, woody, cold) = self.walter(node, input, t, (w1, water), None);
        let (_, wl, ll) = self.green_parts(node, input, t, water);
        [c_t, g_open, woody, cold, wl.to_f64(), ll.to_f64()]
    }

    /// ★ (A bench's, ruling B379) THE CANOPY PLANE'S CELLS of the 16 m tile `(tx, ty)` on `face` by `law`, before their bytes and
    /// never kept — the tabulated plane against the law's; `None` while the tile is not held.
    pub fn canopy_plane_cells(
        &mut self,
        face: Face,
        (tx, ty): (i32, i32),
        law: PlaneLaw,
    ) -> Option<PlaneCells> {
        let artifact = self.artifact;
        let book: &FineBook = artifact.finer()?;
        if Self::held_mask(book, face, tx, ty) & (1 << 4) == 0 {
            return None;
        }
        let cells = self.plane_cells(book, face, (tx, ty), law, &mut []);
        Some(PlaneCells {
            side: book.side(),
            cells,
        })
    }

    /// ★ (A bench's, the descent's rung 8/9 front, 2026-12-19) THE CANOPY PLANE'S CELLS of the tile `(tx, ty)` of `level` on
    /// `face` by `law` — the 128 m level's own plane the client draws at rungs 7–8 as well as the 16 m one; `None` while the
    /// tile is not held.
    pub fn canopy_plane_cells_at(
        &mut self,
        level: vd_terrain::fine::level::FineLevel,
        face: Face,
        (tx, ty): (i32, i32),
        law: PlaneLaw,
    ) -> Option<PlaneCells> {
        let artifact = self.artifact;
        let book: &FineBook = level_book(artifact, level)?;
        if Self::held_mask(book, face, tx, ty) & (1 << 4) == 0 {
            return None;
        }
        // (The game's own builder for the table — the generator's law, as `canopy_plane` builds it; the client's law for `Exact`.)
        let cells = if law == PlaneLaw::Table {
            vd_terrain::plants::field::LawField::new(
                Arc::clone(&self.field_laws),
                (self.lattice, &**self.artifact.tiles()),
                self.words,
                self.artifact.head.sea_m,
            )
            .tile_plane(book, face, (tx, ty))
        } else {
            self.plane_cells(book, face, (tx, ty), law, &mut [])
        };
        Some(PlaneCells {
            side: book.side(),
            cells,
        })
    }

    /// ★ (A bench's, ruling B414) [`Field::canopy_plane_cells_at`]'s table plane with the coarse cells read by the sub-cell `law`
    /// over the tile's cells' `inputs` (`vd_terrain::fine::l2::subcell_inputs`); `None` while the tile is not held.
    pub fn canopy_plane_cells_subcell(
        &mut self,
        level: vd_terrain::fine::level::FineLevel,
        face: Face,
        (tx, ty): (i32, i32),
        (law, inputs): (vd_terrain::plants::field::SubCell, Vec<Option<[f64; 3]>>),
    ) -> Option<PlaneCells> {
        let artifact = self.artifact;
        let book: &FineBook = level_book(artifact, level)?;
        if Self::held_mask(book, face, tx, ty) & (1 << 4) == 0 {
            return None;
        }
        let mut field = vd_terrain::plants::field::LawField::new(
            Arc::clone(&self.field_laws),
            (self.lattice, &**self.artifact.tiles()),
            self.words,
            self.artifact.head.sea_m,
        );
        field.set_subcell(law, inputs);
        Some(PlaneCells {
            side: book.side(),
            cells: field.tile_plane(book, face, (tx, ty)),
        })
    }

    /// ★ (A bench's) the run-on plane (each cell's multiple-flow upslope cells, the level's own) and the dry share of each cell
    /// of the tile `(tx, ty)` of `level` on `face`, as the canopy law reads them; `None` while the tile is not held.
    pub fn runon_and_dry_at(
        &mut self,
        level: vd_terrain::fine::level::FineLevel,
        face: Face,
        (tx, ty): (i32, i32),
    ) -> Option<(Vec<f32>, Vec<f64>)> {
        let artifact = self.artifact;
        let book: &FineBook = level_book(artifact, level)?;
        let side = book.side();
        let runon: Vec<f32> = self
            .runon_plane(book, face, tx, ty)?
            .iter()
            .map(|&a| a as f32)
            .collect();
        let mut dry = Vec::with_capacity(side * side);
        for y in 0..side {
            for x in 0..side {
                let (u, v) = (
                    f64::from(tx) * side as f64 + x as f64 + 0.5,
                    f64::from(ty) * side as f64 + y as f64 + 0.5,
                );
                dry.push(dry_share(book, face, u, v));
            }
        }
        Some((runon, dry))
    }

    /// ★ READ THE CANOPY PLANES AHEAD (ruling B379, the owner: "Tabulate + ahead"): while the builder ahead runs
    /// ([`crate::canopy_ahead::running`]), this field never builds a canopy plane nor waits for one — a piece's build reads the
    /// planes kept and the 128 m level's law where one is missing, and names the planes it waits for ([`Field::canopy_wait`]).
    pub fn read_planes_ahead(&mut self) {
        self.ahead = crate::canopy_ahead::running();
    }

    /// ★ The 16 m tiles whose canopy planes this reader ahead found missing or built before a neighbour landed (ruling B379): a
    /// piece built on them is built again once they are made ([`planes_ready`]).
    #[must_use]
    pub fn canopy_wait(&self) -> Vec<PlaneKey> {
        self.canopy_wait.keys().copied().collect()
    }

    /// ★ (Ruling B379) whether this reader ahead found the canopy plane of the 16 m tile under `(cu, cv)` (rung-0 cells) of
    /// `face` missing.
    fn plane_missing(&mut self, book: &FineBook, face: Face, (cu, cv): (f64, f64)) -> bool {
        if !self.ahead {
            return false;
        }
        let cell = f64::from(1u32 << book.level().rung());
        let (x, y) = ((cu / cell).floor() as i64, (cv / cell).floor() as i64);
        let n = i64::from(book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return false;
        }
        let s = book.side_shift();
        let (tx, ty) = ((x >> s) as i32, (y >> s) as i32);
        let _ = self.canopy_plane(book, face, tx, ty);
        self.canopy_wait
            .get(&(book.level(), TileKey { face, tx, ty }))
            == Some(&true)
    }

    /// ★ THE BUILDER AHEAD'S STEP (ruling B379): the canopy plane of the 16 m tile `key` made — built, or waited for while another
    /// builder makes it — unless the store keeps it for the tile's held neighbours now; `false` while the tile is not held.
    pub fn build_plane_ahead(&mut self, (level, key): PlaneKey) -> bool {
        let artifact = self.artifact;
        let Some(book) = level_book(artifact, level) else {
            return false;
        };
        let ahead = std::mem::replace(&mut self.ahead, false);
        let made = self.canopy_plane(book, key.face, key.tx, key.ty).is_some();
        self.ahead = ahead;
        made
    }

    /// ★ THE 16 m → 128 m FOLD'S READING (a bench's, `VD_BENCH_CANOPY_FOLD`; the descent film's stair-steps, 2026-12-08): for a
    /// 16 m tile's canopy plane just made, each 8 × 8 block's trees' canopy (before the bare rock: the water's own effect) against
    /// the 128 m law at the block's 128 m cell — TODAY's (no run-on, `point_ground`'s 128 m path), (d) the 128 m tile's own
    /// run-on (its area in 16 m cells, the whole cell given its outlet's), (c) the EXPECTATION over the drained areas inside the
    /// cell by the power law `P(A ≥ a) ∝ a^(−β)` (Rodríguez-Iturbe et al. 1992), truncated at one 16 m cell and the cell's own
    /// area, β the tile's own 16 m run-on's (fitted here) — and prints the means, the RMS against the fold and the measured β.
    fn fold_reading(
        &mut self,
        book: &FineBook,
        face: Face,
        (tx, ty): (i32, i32),
        acc: &[(f64, u32)],
    ) {
        let Some(coarse) = self.artifact.fine().cloned() else {
            return;
        };
        let side = book.side();
        let r16 = book.level().rung();
        let r128 = coarse.level().rung();
        // β from the tile's own run-on: the cells' share with an area ≥ 2^k, k = 1..10, a least-squares slope in logarithms.
        let beta = self.runon_plane(book, face, tx, ty).and_then(|p| {
            let n = p.len() as f64;
            let pts: Vec<(f64, f64)> = (1..=10)
                .filter_map(|k| {
                    let x = f64::from(1u32 << k);
                    let share = p.iter().filter(|&&a| f64::from(a) >= x).count() as f64 / n;
                    (share > 0.002).then(|| (x.ln(), share.ln()))
                })
                .collect();
            (pts.len() >= 3).then(|| {
                let m = pts.len() as f64;
                let (sx, sy) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
                let (mx, my) = (sx / m, sy / m);
                let (num, den) = pts.iter().fold((0.0, 0.0), |a, p| {
                    (a.0 + (p.0 - mx) * (p.1 - my), a.1 + (p.0 - mx) * (p.0 - mx))
                });
                -num / den
            })
        });
        let beta = std::env::var("VD_BENCH_CANOPY_BETA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .or(beta)
            .unwrap_or(0.43);
        let per = (side / 8) as i64;
        let (mut n, mut s_f, mut s_t, mut s_d, mut s_c) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut e_t, mut e_d, mut e_c) = (0.0, 0.0, 0.0);
        for (b, &(sum, count)) in acc.iter().enumerate() {
            if count < 32 {
                continue;
            }
            let fold = sum / f64::from(count);
            let (bx, by) = (b as i64 % per, b as i64 / per);
            // The block's centre in rung-0 cells, and its 128 m cell.
            let cell16 = f64::from(1u32 << r16);
            let cu = (f64::from(tx) * side as f64 + (bx * 8) as f64 + 4.0) * cell16;
            let cv = (f64::from(ty) * side as f64 + (by * 8) as f64 + 4.0) * cell16;
            let cell128 = f64::from(1u32 << r128);
            let (g128x, g128y) = ((cu / cell128).floor() as i64, (cv / cell128).floor() as i64);
            let Some(ground) = self.cell_ground(&coarse, face, (g128x, g128y)) else {
                continue;
            };
            let nodes = vd_terrain::forest::nodes_around(
                self.lattice,
                face,
                r128,
                (g128x as i32, g128y as i32),
            )
            .map(|(nd, w)| (w.to_f64(), nd));
            let (z, a128, cap, dry) = ground;
            let fine_per = f64::from(1u32 << (2 * (r128 - r16)));
            let a_max = (a128 * fine_per).max(1.0);
            let Some(today) = self.parts_on((z, 1.0, cap, dry), &nodes).map(|p| p.0) else {
                continue;
            };
            let d = self
                .parts_on((z, a_max, cap, dry), &nodes)
                .map_or(today, |p| p.0);
            // (c): sixteen quantiles of the truncated power law between one cell and `a_max`.
            let tail = a_max.powf(-beta);
            let mut c = 0.0;
            for k in 0..16 {
                let u = (f64::from(k) + 0.5) / 16.0;
                let a = (1.0 - u * (1.0 - tail)).powf(-1.0 / beta);
                c += self
                    .parts_on((z, a, cap, dry), &nodes)
                    .map_or(today, |p| p.0)
                    / 16.0;
            }
            n += 1.0;
            s_f += fold;
            s_t += today;
            s_d += d;
            s_c += c;
            e_t += (today - fold).powi(2);
            e_d += (d - fold).powi(2);
            e_c += (c - fold).powi(2);
        }
        if n > 0.0 {
            eprintln!(
                "CANOPY_FOLD {face:?} {tx} {ty} blocks {n} beta {beta:.3} fold {:.3} | today {:.3} rms {:.3} | runon128 {:.3} rms {:.3} | expect {:.3} rms {:.3}",
                s_f / n,
                s_t / n,
                (e_t / n).sqrt(),
                s_d / n,
                (e_d / n).sqrt(),
                s_c / n,
                (e_c / n).sqrt()
            );
        }
    }

    /// The square `(x, y)` of level `k` (squares of `2^k` 16 m cells, the face's own indices) on `face`: its parts and held share;
    /// `None` off the face or where its tile is not held.
    fn square(
        &mut self,
        book: &FineBook,
        face: Face,
        k: u32,
        (x, y): (i64, i64),
    ) -> Option<([f64; PARTS - 1], f64)> {
        let s = book.side_shift();
        let n = i64::from(book.edge_cells()) >> k;
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let per = s - k;
        let plane = self.canopy_plane(book, face, (x >> per) as i32, (y >> per) as i32)?;
        let m = (1i64 << per) - 1;
        Some(plane.at(k as usize, (x & m) as usize, (y & m) as usize))
    }

    /// The tile's plants record's plane as shipped: its whole plane, else the one from its finest level held
    /// ([`crate::artifact_book::TilePlants::coarse`]), of the level's `side`.
    fn shipped_plane(&self, key: TileKey, side: usize) -> Option<Arc<CanopyPlane>> {
        let t = self.artifact.plants()?.get(&key)?;
        t.whole
            .clone()
            .or_else(|| t.coarse.clone())
            .filter(|p| p.side() == side)
    }

    /// ★ A FOLD'S SQUARE FOR THE FAR TEXELS ([`Field::mean_parts`], step 6): [`Field::square`]'s, else the shipped plane's from its
    /// finest level held — [`Fold::Coarser`] where that plane holds only coarser levels than `k`, so the reading goes coarser.
    fn fold_square(&mut self, book: &FineBook, face: Face, k: u32, (x, y): (i64, i64)) -> Fold {
        if let Some(got) = self.square(book, face, k, (x, y)) {
            return Fold::Held(got);
        }
        let s = book.side_shift();
        let n = i64::from(book.edge_cells()) >> k;
        if x < 0 || y < 0 || x >= n || y >= n {
            return Fold::None;
        }
        let per = s - k;
        let key = TileKey {
            face,
            tx: (x >> per) as i32,
            ty: (y >> per) as i32,
        };
        let Some(plane) = self.shipped_plane(key, book.side()) else {
            return Fold::None;
        };
        if (k as usize) < plane.finest() {
            return Fold::Coarser;
        }
        let m = (1i64 << per) - 1;
        Fold::Held(plane.at(k as usize, (x & m) as usize, (y & m) as usize))
    }

    /// ★ Whether the 16 m plane under `(cu, cv)` (rung-0 cells) of `face` reads whole ([`Field::canopy_plane`]): `false` where
    /// only the shipped coarser levels or nothing stand there.
    fn whole_at(&mut self, face: Face, (cu, cv): (f64, f64)) -> bool {
        let Some(book) = self.artifact.finer() else {
            return false;
        };
        let book: &FineBook = book;
        let cell = f64::from(1u32 << book.level().rung());
        let s = book.side_shift();
        let (x, y) = ((cu / cell).floor() as i64, (cv / cell).floor() as i64);
        let n = i64::from(book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return false;
        }
        self.canopy_plane(book, face, (x >> s) as i32, (y >> s) as i32)
            .is_some()
    }

    /// ★ NO SHRUB CAN STAND IN A RECTANGLE (ruling B390: the shrubs' pass spent 69 % of a forest tile's placement reading
    /// shares of nought): `true` where every 16 m square the cubic B-spline of [`Field::shrub_at`] can read for a point of the
    /// rung-0 cells `cu0..cu1` × `cv0..cv1` of `face` is held at half or more with no shrub ([`no_shrub`]). There each point's
    /// reading is the smooth one (its held weight at least a half) and its share an average of noughts, so no shrub is kept —
    /// the rectangle's shrubs are none, exactly. `false` wherever a point could read the law instead (the switch off, no 16 m
    /// book, a square not held).
    pub fn shrubs_nought_in(
        &mut self,
        face: Face,
        (cu0, cu1): (f64, f64),
        (cv0, cv1): (f64, f64),
    ) -> bool {
        if !canopy_on() || canopy_coarse() {
            return false;
        }
        let Some(book) = self.artifact.finer() else {
            return false;
        };
        let book: &FineBook = book;
        let ((x0, x1), (y0, y1)) = (
            spline_squares(book, cu0, cu1),
            spline_squares(book, cv0, cv1),
        );
        (y0..=y1).all(|y| (x0..=x1).all(|x| no_shrub(self.square(book, face, 0, (x, y)))))
    }

    /// ★ THE CANOPY'S PARTS AT A POINT `(cu, cv)` (rung-0 cells) of `face`: the 16 m cells round it by the cubic B-spline,
    /// their held weights renormalised; with the weight held. `None` where under half the weight is held (the law at the
    /// point then) or the switch is off.
    fn smooth_parts(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
    ) -> Option<([f64; PARTS - 1], f64)> {
        if !canopy_on() || canopy_coarse() {
            return None;
        }
        let book = self.artifact.finer()?;
        let book: &FineBook = book;
        let cell = f64::from(1u32 << book.level().rung());
        let (u, v) = (cu / cell - 0.5, cv / cell - 0.5);
        let (i0, j0) = (u.floor(), v.floor());
        let (wu, wv) = (bspline(u - i0), bspline(v - j0));
        let (mut sum, mut held) = ([0.0; PARTS - 1], 0.0);
        for (b, wb) in wv.iter().enumerate() {
            for (a, wa) in wu.iter().enumerate() {
                let at = (i0 as i64 - 1 + a as i64, j0 as i64 - 1 + b as i64);
                if let Some((p, h)) = self.square(book, face, 0, at) {
                    let w = wa * wb * h;
                    for (o, x) in sum.iter_mut().zip(p) {
                        *o += w * x;
                    }
                    held += w;
                }
            }
        }
        (held >= 0.5).then(|| (sum.map(|x| x / held), held))
    }

    /// ★ THE BARE ROCK AT A POINT `(cu, cv)` (rung-0 cells) of `face`: the 16 m cells' bare shares ([`Field::bare_cell`], the
    /// soil law's placing) round it by the cubic B-spline, under the nodes `nodes` (each with its weight and exposure); `None`
    /// where under half the weight is held.
    /// ★ THE SOIL POTENTIAL AT A POINT `(cu, cv)` (rung-0 cells) of `face` ([`fine_potential_byte`], B363): the 16 m cells'
    /// potentials ([`Rank`]) round it by the cubic B-spline — a cell with none (its soil's window not whole, or all river: never
    /// bare) at [`POTENTIAL_SOIL`]; `None` where under half the weight is held.
    fn smooth_potential(&mut self, face: Face, (cu, cv): (f64, f64)) -> Option<f64> {
        let book = self.artifact.finer()?;
        let cell = f64::from(1u32 << book.level().rung());
        let n = i64::from(book.edge_cells());
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let (u, v) = (cu / cell - 0.5, cv / cell - 0.5);
        let (i0, j0) = (u.floor(), v.floor());
        let (wu, wv) = (bspline(u - i0), bspline(v - j0));
        let (mut sum, mut held) = (0.0, 0.0);
        for (b, wb) in wv.iter().enumerate() {
            for (a, wa) in wu.iter().enumerate() {
                let (x, y) = (i0 as i64 - 1 + a as i64, j0 as i64 - 1 + b as i64);
                if x < 0 || y < 0 || x >= n || y >= n {
                    continue;
                }
                let Some(r) = self.rank(book, face, (x >> s) as i32, (y >> s) as i32) else {
                    continue;
                };
                let p = r.potential[(((y & mask) << s) | (x & mask)) as usize];
                let p = if p.is_nan() {
                    POTENTIAL_SOIL
                } else {
                    f64::from(p).clamp(-POTENTIAL_SOIL, POTENTIAL_SOIL)
                };
                sum += wa * wb * p;
                held += wa * wb;
            }
        }
        (held >= 0.5).then(|| sum / held)
    }

    fn smooth_bare(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
        nodes: &[(f64, u32, f64)],
    ) -> Option<f64> {
        let book = self.artifact.finer()?;
        let cell = f64::from(1u32 << book.level().rung());
        let (u, v) = (cu / cell - 0.5, cv / cell - 0.5);
        let (i0, j0) = (u.floor(), v.floor());
        let (wu, wv) = (bspline(u - i0), bspline(v - j0));
        let (mut sum, mut held) = (0.0, 0.0);
        for (b, wb) in wv.iter().enumerate() {
            for (a, wa) in wu.iter().enumerate() {
                let at = (i0 as i64 - 1 + a as i64, j0 as i64 - 1 + b as i64);
                if let Some(x) = self.bare_cell(face, at, nodes) {
                    sum += wa * wb * x;
                    held += wa * wb;
                }
            }
        }
        (held >= 0.5).then(|| sum / held)
    }

    /// ★ THE FINE PLANTS WORD (B359: the gullies' forests drawn as lobes the size of a material texel, 62 m and coarser — the
    /// shader's level line through the texels' bilinear field) at a piece column's centre `at` (rung-0 cells), the column
    /// `span` wide, under its nodes `nodes` (each with its weight and exposure): the crowns' cover of the ground — the crowns'
    /// own share, the trees' (B360) — and the bare rock's
    /// share, from the canopy plane and the soil law's placed rock by the B-spline where the column is a 16 m cell or finer,
    /// their means over it coarser, and the crowns' kind code; `[canopy, bare, code, 255]` as bytes, `None` where the 16 m
    /// level is not held there.
    pub fn fine_word(
        &mut self,
        face: Face,
        rung: u8,
        at: (f64, f64),
        span: f64,
        nodes: &[(f64, u32, f64)],
    ) -> Option<[u8; 4]> {
        if !canopy_on() || canopy_coarse() {
            return None;
        }
        let cell = f64::from(1u32 << self.artifact.finer()?.level().rung());
        let fine = span <= 1.5 * cell;
        let (p, _) = if fine {
            self.smooth_parts(face, at)?
        } else {
            self.mean_parts(face, at, span)?
        };
        let total: f64 = nodes.iter().map(|n| n.0).sum::<f64>().max(1.0e-12);
        let exposure = nodes.iter().map(|n| n.0 * n.2).sum::<f64>() / total;
        let bare = if placing() {
            if fine {
                self.smooth_bare(face, at, nodes)
            } else {
                self.placed(face, rung, at, span, nodes)
            }
            .unwrap_or(exposure)
        } else {
            exposure
        };
        // ★ The crowns' own cover (B360: never the floor's litter under them — the herbs and mosses take that floor under an open
        // canopy since B325 — nor the soil the rock leaves: the trees stand by the canopy law's water, on rock too, and the word
        // is what they draw).
        let c = (p[0] + p[P_SHRUBS]).min(0.999);
        let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        // ★ The crowns' kind at the column (B359: read at the nearest material texel it switched every 3.875 columns, the
        // shrubs' leafless bands stepped): the shrubs' code where they outweigh the trees, else the stand's group, as
        // [`Field::texel`] names it.
        let code = self.column_code(nodes, p[0], p[P_SHRUBS]).unwrap_or(0.0);
        // ★ THE OUTCROP'S OWN LINE (ruling B363): a column at the 16 m law's own grid under one soil carries the law's soil
        // potential about its bare line ([`fine_potential_byte`]) and the code's top bit says so — the shader draws the rock inside
        // the line with a narrow edge, so a crest's or a knob's bare cells stand as the ground's own crisp shapes, never a texel's
        // blurred share (MEASURED before it at the glacier's near ridge: one bare cell drew a pale oval two texels wide).
        let line = if fine && one_soil() {
            self.smooth_potential(face, at)
        } else {
            None
        };
        let (bare_byte, flag) = match line {
            Some(s) => (fine_potential_byte(s), FINE_LINE_FLAG),
            None => (byte(bare), 0),
        };
        Some([
            byte(c),
            bare_byte,
            (code.round().clamp(0.0, f64::from(FINE_LINE_FLAG - 1)) as u8) | flag,
            255,
        ])
    }

    /// ★ THE CROWNS' KIND AT A PIECE COLUMN (B359; and at the far rungs, 2026-12-15 — the 2 500 km island's pale squares, MEASURED by
    /// the canopy paint: the broad-leaved and the conifer stands' look switched along the material texels' 15 km squares, the kind
    /// code read at the nearest texel): the shrubs' code where they outweigh the trees (`trees`, `shrubs` the column's shares), else
    /// the stand's two kinds by the nodes' weights ([`Field::stand_pair`]), as the texel names them; `None` where no node names a
    /// stand (no row held there).
    pub fn column_code(
        &mut self,
        nodes: &[(f64, u32, f64)],
        trees: f64,
        shrubs: f64,
    ) -> Option<f64> {
        if shrubs > trees {
            return Some(
                nodes
                    .iter()
                    .find_map(|&(_, n, _)| self.shrub_stand(n))
                    .map_or(SHRUB_CODE, |s| shrub_code(&s)),
            );
        }
        let nd: Vec<(f64, u32)> = nodes.iter().map(|&(w, n, _)| (w, n)).collect();
        self.stand_pair(&nd).map(|p| p.code())
    }

    /// ★ THE 128 m LEVEL'S PLANE AT A PIECE COLUMN (ruling B399, rungs 7–8): the cell `(x, y)` of `face` at the 128 m book's level
    /// `k` (0 or 1: the column of a rung-7 or rung-8 piece) — its trees' cover, its shrubs' and its bare rock, from
    /// the tile's canopy plane made ahead from the finished tile (B379's machinery, the generator's law at each 128 m cell); `None`
    /// where the plane is not made (the piece then waits for it), the tile is not held at its finest level, or nothing is held there.
    pub fn l1_column(&mut self, face: Face, k: u32, (x, y): (i64, i64)) -> Option<[f64; 3]> {
        if !canopy_on() || canopy_coarse() || !far_words_on() || !far_word_cells_on() || k > 1 {
            return None;
        }
        let book: &FineBook = self.artifact.fine()?;
        let (p, held) = self.square(book, face, k, (x, y))?;
        (held > 0.0).then(|| [p[0], p[P_SHRUBS], p[P_BARE]])
    }

    /// ★ THE CANOPY'S MEAN OVER A SQUARE `span` rung-0 cells wide centred on `(cu, cv)` of `face`: the plane's level whose
    /// squares are the span's, read between their centres; with the held share. `None` where nothing is held.
    fn mean_parts(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
        span: f64,
    ) -> Option<([f64; PARTS - 1], f64)> {
        if canopy_coarse() {
            return None;
        }
        let book = self.artifact.finer()?;
        let book: &FineBook = book;
        let cell = f64::from(1u32 << book.level().rung());
        let top = book.side_shift();
        let mut k = (span / cell)
            .max(1.0)
            .log2()
            .round()
            .clamp(0.0, f64::from(top)) as u32;
        // ★ (Step 6: where a corner's shipped plane holds only coarser levels, the whole reading one level coarser — the same field
        // between the four squares, never a finer square beside a coarser one.)
        loop {
            let size = cell * f64::from(1u32 << k);
            let (u, v) = (cu / size - 0.5, cv / size - 0.5);
            let (i0, j0) = (u.floor(), v.floor());
            let (fu, fv) = (u - i0, v - j0);
            let (mut sum, mut held, mut weight) = ([0.0; PARTS - 1], 0.0, 0.0);
            let mut coarser = false;
            for (dx, dy, w) in [
                (0, 0, (1.0 - fu) * (1.0 - fv)),
                (1, 0, fu * (1.0 - fv)),
                (0, 1, (1.0 - fu) * fv),
                (1, 1, fu * fv),
            ] {
                match self.fold_square(book, face, k, (i0 as i64 + dx, j0 as i64 + dy)) {
                    Fold::Held((p, h)) => {
                        for (o, x) in sum.iter_mut().zip(p) {
                            *o += w * h * x;
                        }
                        held += w * h;
                        weight += w;
                    }
                    Fold::Coarser => coarser = true,
                    Fold::None => {}
                }
            }
            if coarser && k < top {
                k += 1;
                continue;
            }
            return (held > 0.0).then(|| (sum.map(|x| x / held), held / weight.max(1.0e-12)));
        }
    }
}

/// ★ The canopy word's code of a shrub texel (B321): past the trees' four groups' codes (1–4) — the crowns' table's shrub kind.
pub const SHRUB_CODE: f64 = vd_terrain::plants::field::SHRUB_CODE;
/// ★ The canopy word's code of a TALL shrubs' texel (B370): LPJ-GUESS's tall shrubs' 4 m² crowns (the low shrubs' code their 1 m²,
/// `vd_terrain::forest::TALL_SHRUB_CROWN_M2`), so the term reads the law's own crown shape (`ladder_fade.wesl` `law_stretch`); the
/// same crowns' table kind as the low shrubs.
pub const TALL_SHRUB_CODE: f64 = vd_terrain::plants::field::TALL_SHRUB_CODE;

/// ★ The canopy word's largest code: two kinds' codes, each at most the tall shrubs' (`StandPair::code`).
pub const TWO_KINDS_MAX: f64 = TALL_SHRUB_CODE + 8.0 * TALL_SHRUB_CODE;

/// The canopy code of a shrub stand: the tall shrubs' where its crowns are LPJ-GUESS's tall ones, else the low shrubs'.
#[must_use]
pub fn shrub_code(stand: &vd_terrain::forest::Stand) -> f64 {
    vd_terrain::plants::field::shrub_code(stand)
}

/// The canopy code of shrubs whose crowns are `crown_m` across ([`shrub_code`]).
#[cfg(test)]
fn shrub_code_of(crown_m: f64) -> f64 {
    vd_terrain::plants::field::shrub_code_of(crown_m)
}

/// ★ A node's alpine belt is sought up its relief in steps of this many metres (B319: a forest node's summits) …
pub const SHRUB_BELT_STEP_M: f64 = 100.0;
/// … to this height over its row (the relief an 8 km node holds — its mountains' 2–3 km).
pub const SHRUB_BELT_REACH_M: f64 = 3_000.0;

/// A place's water a year, mm: its node's rain and the run-on of its upslope area `upslope` (in its own cells; each upslope
/// cell's runoff by the game's Turc–Pike law).
fn point_water(input: &NodeIn, upslope: f64) -> f64 {
    input.rain + input.runoff * (upslope - 1.0).max(0.0)
}

impl<'a> Field<'a> {
    /// The field of `realm`'s ground `artifact`; `None` with the switch off, or before the charter and the climate record
    /// are here.
    #[must_use]
    pub fn new(
        body: &BodyDefinition,
        artifact: &'a ArtifactCache,
        realm: RealmId,
        lattice: &'a MacroLattice,
        words: SubstanceWords,
    ) -> Option<Field<'a>> {
        let mode = mode();
        if mode == Mode::Off {
            return None;
        }
        let id = (realm, artifact.stamp());
        let held = {
            let s = store();
            (s.id == Some(id)).then(|| s.laws.clone()).flatten()
        };
        let (laws, field_laws) = match held {
            Some(l) => l,
            None => {
                let solve = *charters().get(&realm)?;
                let record = artifact.wind()?;
                let lapse =
                    vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, solve.mu_q8);
                let laws = Arc::new(Laws {
                    air: CellAir::new(record, lapse, Gf::ZERO)?,
                    law: PetLaw {
                        words: vd_terrain::seasons::balance::balance_words(body, &solve),
                        scale_height_m: Gf::from_i64(i64::from(solve.scale_height_m.unwrap_or(0))),
                    },
                    cover: CoverClimate::new(record, &words, artifact.head.sea_m)?,
                    wet: WetClimate::new(record, &words)?,
                    year_days: Gf::from_i64(words.year_s as i64) / Gf::from_i64(86_400),
                    age: Gf::from_i64(words.age_yr as i64),
                    sea_m: f64::from(artifact.head.sea_m),
                });
                let field_laws = Arc::new(vd_terrain::plants::field::FieldLaws::new(
                    body,
                    record,
                    (&solve, &words),
                    artifact.head.sea_m,
                )?);
                let mut s = store();
                if s.id != Some(id) {
                    *s = Store {
                        id: Some(id),
                        ..Store::default()
                    };
                }
                s.laws = Some((Arc::clone(&laws), Arc::clone(&field_laws)));
                (laws, field_laws)
            }
        };
        Some(Field {
            mode,
            realm,
            ahead: false,
            canopy_wait: BTreeMap::new(),
            laws,
            field_laws,
            lattice,
            artifact,
            tables: BTreeMap::new(),
            points: BTreeMap::new(),
            planes: BTreeMap::new(),
            inputs: BTreeMap::new(),
            ranks: BTreeMap::new(),
            runon: BTreeMap::new(),
            stands: BTreeMap::new(),
            colds: BTreeMap::new(),
            roots: BTreeMap::new(),
            phis: BTreeMap::new(),
            canopy_inner: false,
            greens: BTreeMap::new(),
            opens: BTreeMap::new(),
            shrub_stands: BTreeMap::new(),
            shrub_laws: BTreeMap::new(),
            grass_seasons: BTreeMap::new(),
            nodes_in: BTreeMap::new(),
            canopy_planes: BTreeMap::new(),
            thresholds_local: BTreeMap::new(),
            words,
            slide_e: BTreeMap::new(),
            src_last: 0,
            src_n: [0; SOURCES],
            src_c: [0.0; SOURCES],
            src_alt: [0.0; 3],
            src_fold: [0.0; 2],
            src_fold_n: 0,
            runon_folds: BTreeMap::new(),
        })
    }

    fn dir(&self, node: u32) -> [Gf; 3] {
        vd_terrain::seasons::grid::unit(self.lattice.direction(node))
    }

    /// ★ The generator's laws of this ground (B391–B392): what a `vd_terrain::plants::field::LawField` on it reads.
    #[must_use]
    pub fn field_laws(&self) -> Arc<vd_terrain::plants::field::FieldLaws> {
        Arc::clone(&self.field_laws)
    }

    /// A node's land inputs (`None` for a row not held, or a water node with no land beside it). ★ A WATER NODE'S LAND (B303, the
    /// pink 8 km blocks from orbit: a lake or sea node's row refused every plant, yet the finer levels draw most of such a node as
    /// land — its shore — so whole node squares stood as bare soil): its land neighbours' mean rain and demand, the air its own
    /// place's; where the finer levels draw water, the water covers the plants.
    fn node_in(&self, node: u32) -> Option<NodeIn> {
        let tiles = self.artifact.tiles();
        let row = vd_terrain::substance::Rows::row(&**tiles, node)?;
        let land = |r: vd_terrain::artifact::Row| {
            !(vd_terrain::substance::is_sea(r) || vd_terrain::substance::is_lake(r))
        };
        let water = |r: vd_terrain::artifact::Row| {
            let rain = vd_terrain::substance::rain_mm_yr(r).to_f64();
            (
                rain,
                vd_terrain::substance::pet_ratio(r).map_or(0.0, |x| x.to_f64() * rain),
            )
        };
        let (rain, pet) = if land(row) {
            water(row)
        } else {
            let (mut rain, mut pet, mut n) = (0.0, 0.0, 0.0);
            for m in self.lattice.neighbours(node) {
                if let Some(r) = vd_terrain::substance::Rows::row(&**tiles, m).filter(|r| land(*r))
                {
                    let (a, b) = water(r);
                    rain += a;
                    pet += b;
                    n += 1.0;
                }
            }
            if n == 0.0 {
                return None;
            }
            (rain / n, pet / n)
        };
        let place = Place::at(
            &self.laws.cover,
            &self.laws.wet,
            &self.laws.air,
            self.dir(node),
        )?;
        let runoff =
            vd_terrain::climate::runoff_mm_yr(Gf::from_f64(rain), Gf::from_f64(pet)).to_f64();
        Some(NodeIn {
            place,
            rain,
            pet,
            runoff,
        })
    }

    /// A node's datum air (K) and its row's height over the sea (m).
    fn node_air(&mut self, node: u32) -> Option<(f64, f64)> {
        if let Some(v) = self.inputs.get(&node) {
            return *v;
        }
        let v = vd_terrain::substance::Rows::row(&**self.artifact.tiles(), node).map(|row| {
            (
                self.laws.air.sea_air_k(self.dir(node)).to_f64(),
                f64::from(row.z_m) - self.laws.sea_m,
            )
        });
        self.inputs.insert(node, v);
        v
    }

    /// A node's table (kept), `None` for a node with no land row.
    fn table(&mut self, node: u32) -> Option<Arc<NodeShares>> {
        if let Some(t) = self.tables.get(&node) {
            return t.clone();
        }
        let kept = store().tables.get(&node).cloned();
        let table = match kept {
            Some(t) => Some(t),
            None => self.build_table(node).inspect(|t| {
                store().tables.insert(node, Arc::clone(t));
            }),
        };
        self.tables.insert(node, table.clone());
        table
    }

    fn build_table(&mut self, node: u32) -> Option<Arc<NodeShares>> {
        let input = self.node_in(node)?;
        // The air's range: the node's and its neighbours' rows, a kilometre and a half past each end.
        let (sea_air, z) = self.node_air(node)?;
        let (mut lo, mut hi) = (z, z);
        for n in self.lattice.neighbours(node) {
            if let Some((_, zn)) = self.node_air(n) {
                lo = lo.min(zn);
                hi = hi.max(zn);
            }
        }
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let t_lo = sea_air - lapse * (hi + 1_500.0);
        let t_hi = sea_air - lapse * (lo - 1_500.0).max(-200.0);
        let step = if self.mode == Mode::Sharp { 0.05 } else { 0.25 };
        let nt = ((t_hi - t_lo) / step).ceil() as usize + 2;
        let rows: Vec<f64> = (0..nt).map(|k| t_lo + step * k as f64).collect();
        let cols: Vec<f64> = (0..W_COLS).map(w_col).collect();
        let data = shares(&self.laws, self.mode, &input, &rows, &cols)
            .into_iter()
            .flat_map(|f| f.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect();
        Some(Arc::new(NodeShares {
            t0: t_lo,
            step,
            nt,
            data,
        }))
    }

    /// A node read once at its own row's height and soil `soil_m` (kept).
    fn point(&mut self, node: u32, soil_m: f64) -> Option<Forms> {
        if let Some(p) = self.points.get(&node) {
            return *p;
        }
        let kept = store().points.get(&node).copied();
        let p = match kept {
            Some(p) => Some(p),
            None => {
                let v = self
                    .node_in(node)
                    .zip(self.node_air(node))
                    .map(|(input, (sea_air, z))| {
                        let t = sea_air - self.laws.air.lapse_k_m.to_f64() * z;
                        let w = eco::capacity_mm(Gf::from_f64(soil_m)).to_f64();
                        shares(&self.laws, self.mode, &input, &[t], &[w])[0]
                    });
                if let Some(v) = v {
                    store().points.insert(node, v);
                }
                v
            }
        };
        self.points.insert(node, p);
        p
    }

    /// The capacity plane (mm; NaN where no ground) of the tile `(tx, ty)` of `book` on `face`.
    fn plane(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Option<Arc<Vec<f32>>> {
        let level = book.level().id();
        if let Some(p) = self.planes.get(&(level, tx, ty)) {
            return p.clone();
        }
        let key = TileKey { face, tx, ty };
        let kept = store().planes.get(&(level, key)).cloned();
        let plane = match kept {
            Some(p) => p,
            None => {
                let gathered = eco::capacity_mm(eco::gathered_depth_m(self.laws.age)).to_f64();
                let made = vd_terrain::soil::tile_ground(book, key).map(|ground| {
                    Arc::new(
                        ground
                            .iter()
                            .map(|g| match g {
                                None => f32::NAN,
                                Some(g) => {
                                    let hill =
                                        f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                                    let own = g.soil.map_or(gathered, |s| {
                                        eco::capacity_mm(eco::cell_depth_m(&s, self.laws.age))
                                            .to_f64()
                                    });
                                    (hill * own + (1.0 - hill) * gathered) as f32
                                }
                            })
                            .collect::<Vec<f32>>(),
                    )
                });
                let mut s = store();
                if s.planes.insert((level, key), made.clone()).is_none() {
                    s.order.push_back((level, key));
                }
                while s.order.len() > KEPT_PLANES {
                    if let Some(old) = s.order.pop_front() {
                        s.planes.remove(&old);
                    }
                }
                made
            }
        };
        self.planes.insert((level, tx, ty), plane.clone());
        plane
    }

    /// The height over the sea (m) and the capacity (mm) at the point `(u, v)` of `face` in `book`'s cells, bilinear between
    /// the four cells' centres; `None` where any is not held.
    fn sample(&mut self, book: &FineBook, face: Face, u: f64, v: f64) -> Option<(f64, f64, f64)> {
        let (fx, fy) = (u - 0.5, v - 0.5);
        let (x, y) = (fx.floor() as i64, fy.floor() as i64);
        let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
        let n = i64::from(book.edge_cells());
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let (mut z, mut w, mut held, mut bare) = (0.0, 0.0, 0.0, 0.0);
        for (dx, dy, wt) in [
            (0, 0, (1.0 - ax) * (1.0 - ay)),
            (1, 0, ax * (1.0 - ay)),
            (0, 1, (1.0 - ax) * ay),
            (1, 1, ax * ay),
        ] {
            let (cx, cy) = (x + dx, y + dy);
            if cx < 0 || cy < 0 || cx >= n || cy >= n {
                return None;
            }
            let q = book.sample0(face, cx, cy)?;
            let plane = self.plane(book, face, (cx >> s) as i32, (cy >> s) as i32)?;
            let cap = plane[(((cy & mask) << s) | (cx & mask)) as usize];
            z += wt * f64::from(q) / 4.0;
            // A cell with no ground (its soil's window not whole) leaves its weight to the others.
            if cap.is_finite() {
                w += wt * f64::from(cap);
                held += wt;
                if cap <= 0.0 {
                    bare += wt;
                }
            }
        }
        (held > 0.0).then(|| (z, w / held, bare / held))
    }

    /// The 16 m tile `(tx, ty)` of `face` as the placing reads it; `None` while the tile is not held at its finest level (not
    /// kept: it is read again when it lands).
    fn rank(&mut self, book: &FineBook, face: Face, tx: i32, ty: i32) -> Option<Arc<Rank>> {
        if let Some(r) = self.ranks.get(&(tx, ty)) {
            return r.clone();
        }
        let key = TileKey { face, tx, ty };
        let kept = store().ranks.get(&key).cloned();
        let rank = kept.or_else(|| {
            let ground = vd_terrain::soil::tile_ground(book, key)?;
            let sc2 =
                vd_terrain::surface::SOIL_CRITICAL_SLOPE * vd_terrain::surface::SOIL_CRITICAL_SLOPE;
            let n = ground.len();
            let mut r = Rank {
                potential: Vec::with_capacity(n),
                hill: Vec::with_capacity(n),
                off_slope: Vec::with_capacity(n),
            };
            for g in &ground {
                let (p, h, a) = match g {
                    None => (f32::NAN, 0.0, 0.0),
                    Some(g) => {
                        let hill = f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                        match g.soil {
                            Some(c) => {
                                let s = c.slope.to_f64();
                                let off = 1.0 - (s * s / sc2).min(1.0);
                                (c.potential.to_f64() as f32, hill as f32, off as f32)
                            }
                            // All river: no hillslope, its ground off the slope's rock.
                            None => (f32::NAN, 0.0, 1.0),
                        }
                    }
                };
                r.potential.push(p);
                r.hill.push(h);
                r.off_slope.push(a);
            }
            let r = Arc::new(r);
            let mut s = store();
            if s.ranks.insert(key, Arc::clone(&r)).is_none() {
                s.rank_order.push_back(key);
            }
            while s.rank_order.len() > KEPT_RANKS {
                if let Some(old) = s.rank_order.pop_front() {
                    s.ranks.remove(&old);
                }
            }
            Some(r)
        });
        self.ranks.insert((tx, ty), rank.clone());
        rank
    }

    /// ★ NODE `node`'s PLACING THRESHOLD for its exposure `e`, from its own 16 m tile (one tile is one node), its edge ring
    /// left out so the threshold never waits on a neighbour: the potential under which its hillslope's cells, weighted by
    /// their ground off the slope's own rock, hold `e` of all its cells' ground off that rock — so the node's rock beyond
    /// the slope's is its exposure's, as the flat share drew it (the river's ground takes none; where the hillslope cannot
    /// hold the amount, all of it is bare). `None` where the node lies on another face or its tile is not held.
    /// ★ A NODE'S LANDSLIDES' SHARE (B375's bench, [`crate::substance::landslide_bare`]), kept; nought for water or an unheld row.
    fn landslide_e(&mut self, node: u32) -> f64 {
        if let Some(&e) = self.slide_e.get(&node) {
            return e;
        }
        let tiles = self.artifact.tiles();
        let ctx = vd_terrain::substance::Context {
            lattice: self.lattice,
            rows: &**tiles,
            sea_m: self.artifact.head.sea_m,
            words: self.words,
        };
        let e = crate::substance::landslide_bare(&ctx, node);
        if let Some(e) = e {
            self.slide_e.insert(node, e);
        }
        e.unwrap_or(0.0)
    }

    fn node_threshold(&mut self, book: &FineBook, face: Face, node: u32, e: f64) -> Option<f32> {
        // ★ ONE SOIL (B362): the 16 m law's own bare line for every node — its potential at or under nought — no exposure placed.
        if one_soil() {
            return Some(f32::MIN_POSITIVE);
        }
        if let Some(t) = self.thresholds_local.get(&node) {
            return *t;
        }
        let t = self.node_threshold_held(book, face, node, e);
        // (Kept only once known: a tile not held yet is asked again.)
        if t.is_some() {
            self.thresholds_local.insert(node, t);
        }
        t
    }

    fn node_threshold_held(
        &mut self,
        book: &FineBook,
        face: Face,
        node: u32,
        e: f64,
    ) -> Option<f32> {
        let (f, i, j) = self.lattice.split(node);
        if f != face {
            return None;
        }
        let key = TileKey { face, tx: i, ty: j };
        if let Some(&t) = store().thresholds.get(&key) {
            return Some(t);
        }
        // ★ (B376: the threshold alone is kept — the global store's — and the node's rank is never held by this field unless its own
        // tile's: a canopy plane blending four nodes would otherwise hold four tiles' ranks for each of the builders' jobs — MEASURED
        // at the glacier stand under the landslides' rock: the client at 23–26 GB.)
        let own = self.ranks.contains_key(&(i, j));
        let rank = self.rank(book, face, i, j)?;
        if !own {
            self.ranks.remove(&(i, j));
        }
        let side = book.side();
        let (mut cells, mut all) = (Vec::with_capacity(side * side), 0.0);
        // Under the soil's own rock no slope's rock is drawn, so the exposure is placed over the whole ground.
        let soil = soil_rock();
        for y in 1..side - 1 {
            for x in 1..side - 1 {
                let c = y * side + x;
                let a = if soil {
                    1.0
                } else {
                    f64::from(rank.off_slope[c])
                };
                all += a;
                let p = rank.potential[c];
                if !p.is_nan() {
                    cells.push((p, rank.hill[c] * a as f32));
                }
            }
        }
        let t = threshold(cells, e.clamp(0.0, 1.0) * all);
        // The soil law's own bare cells (a potential at or under nought) are bare whatever the exposure.
        let t = if soil { t.max(f32::MIN_POSITIVE) } else { t };
        store().thresholds.insert(key, t);
        Some(t)
    }

    /// ★ ONE 16 m CELL'S BARE ROCK (the rocks' bench, B327): the cell `(x, y)` of `face`'s finest held level, under the nodes
    /// `nodes` about it (each with its blend's weight and its exposure) — [`Field::placed`]'s rule at one cell: bare by its
    /// hillslope's share where its potential stands under a node's threshold (a node whose threshold is not known its own
    /// exposure), the nodes blended by their weights; a river cell or one with no soil word never bare. `None` where no held
    /// tile holds the cell.
    pub fn bare_cell(
        &mut self,
        face: Face,
        (x, y): (i64, i64),
        nodes: &[(f64, u32, f64)],
    ) -> Option<f64> {
        let artifact = self.artifact;
        let book: &FineBook = artifact.finer()?;
        let total: f64 = nodes.iter().map(|n| n.0).sum();
        let n = i64::from(book.edge_cells());
        if total <= 0.0 || x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let r = self.rank(book, face, (x >> s) as i32, (y >> s) as i32)?;
        let c = (((y & mask) << s) | (x & mask)) as usize;
        let (p, h) = (r.potential[c], r.hill[c]);
        if p.is_nan() {
            return Some(0.0);
        }
        let mut share = 0.0;
        for &(w, node, e) in nodes {
            share += w * match self.node_threshold(book, face, node, e) {
                Some(t) if p < t => f64::from(h),
                Some(_) => 0.0,
                None => e,
            };
        }
        Some((share / total).clamp(0.0, 1.0))
    }

    /// ★ ONE 16 m CELL'S RIVER (the rocks' channels, B329): the river's ground share of the cell `(x, y)` of `face`'s finest held
    /// level (one less its hillslope share, the soil law's split, B228) and its run-on — its multiple-flow upslope cells, itself
    /// counted. `None` where no held tile holds it.
    pub fn river_cell(&mut self, face: Face, (x, y): (i64, i64)) -> Option<(f64, f64)> {
        let artifact = self.artifact;
        let book: &FineBook = artifact.finer()?;
        let n = i64::from(book.edge_cells());
        if x < 0 || y < 0 || x >= n || y >= n {
            return None;
        }
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let r = self.rank(book, face, (x >> s) as i32, (y >> s) as i32)?;
        let c = (((y & mask) << s) | (x & mask)) as usize;
        let river = (1.0 - f64::from(r.hill[c])).clamp(0.0, 1.0);
        let (_, upslope) = self.sample_runon(book, face, x as f64 + 0.5, y as f64 + 0.5)?;
        Some((river, upslope))
    }

    /// ★ A NODE'S RUNOFF, mm a year (the game's Turc–Pike law on its row's rain and demand; the rocks' channels, B329).
    pub fn node_runoff_mm(&mut self, n: u32) -> Option<f64> {
        let (input, _) = self.node_input(n)?;
        Some(
            vd_terrain::climate::runoff_mm_yr(Gf::from_f64(input.rain), Gf::from_f64(input.pet))
                .to_f64(),
        )
    }

    /// The finest held level's book (the rocks' bench reads its heights).
    #[must_use]
    pub fn book(&self) -> Option<&FineBook> {
        self.artifact.finer().map(|b| &**b)
    }

    /// The field's macro lattice.
    #[must_use]
    pub fn lattice(&self) -> &MacroLattice {
        self.lattice
    }

    /// ★ A TEXEL'S PLACED BARE ROCK ([`Mode::Placed`]): the texel centred on `(cu, cv)` of `face` in rung-0 cells, `span`
    /// wide, at `rung`, its land nodes `nodes` (each with its blend's weight and its exposure). The texel's 16 m cells are
    /// sampled as the soil switch samples them (4–8 points a side, each the four cells about it, bilinear); under each
    /// node's threshold a sample's cells are bare by their hillslope's share; the texel's share is the nodes' blended by
    /// their weights (so no border follows the 8 km lattice), a node whose threshold is not known taking its own exposure.
    /// `None` past the 16 m level's rungs or where half the samples find no held cell: today's flat share.
    pub fn placed(
        &mut self,
        face: Face,
        rung: u8,
        (cu, cv): (f64, f64),
        span: f64,
        nodes: &[(f64, u32, f64)],
    ) -> Option<f64> {
        let l2 = vd_terrain::fine::level::FineLevel::L2;
        let total: f64 = nodes.iter().map(|n| n.0).sum();
        if total <= 0.0 {
            return None;
        }
        // ★ ONE SOIL PAST THE 16 m RUNGS (B362, B227): the texel's bare rock the mean of its 16 m cells' by their own law (the
        // canopy plane's), where they are held.
        if rung > l2.top_rung() {
            return one_soil()
                .then(|| self.mean_parts(face, (cu, cv), span))
                .flatten()
                .map(|(p, _)| p[P_BARE]);
        }
        let artifact = self.artifact;
        let book: &FineBook = artifact.finer()?;
        let limits: Vec<Option<f32>> = nodes
            .iter()
            .map(|&(_, n, e)| self.node_threshold(book, face, n, e))
            .collect();
        let cell = f64::from(1u32 << book.level().rung());
        let (u, v, sp) = (cu / cell, cv / cell, span / cell);
        let points = (sp.ceil() as usize).clamp(4, 8);
        let n = i64::from(book.edge_cells());
        let s = book.side_shift();
        let mask = (1i64 << s) - 1;
        let mut under = vec![0.0; nodes.len()];
        let mut held = 0usize;
        for b in 0..points {
            'sample: for a in 0..points {
                let pu = u + sp * ((a as f64 + 0.5) / points as f64 - 0.5) - 0.5;
                let pv = v + sp * ((b as f64 + 0.5) / points as f64 - 0.5) - 0.5;
                let (x, y) = (pu.floor() as i64, pv.floor() as i64);
                let (ax, ay) = (pu - pu.floor(), pv - pv.floor());
                let mut four = [(0.0f64, f32::NAN, 0.0f32); 4];
                let mut weight = 0.0;
                for (k, (dx, dy, wt)) in [
                    (0, 0, (1.0 - ax) * (1.0 - ay)),
                    (1, 0, ax * (1.0 - ay)),
                    (0, 1, (1.0 - ax) * ay),
                    (1, 1, ax * ay),
                ]
                .into_iter()
                .enumerate()
                {
                    let (cx, cy) = (x + dx, y + dy);
                    if cx < 0 || cy < 0 || cx >= n || cy >= n {
                        continue 'sample;
                    }
                    let Some(r) = self.rank(book, face, (cx >> s) as i32, (cy >> s) as i32) else {
                        continue 'sample;
                    };
                    let c = (((cy & mask) << s) | (cx & mask)) as usize;
                    // A cell with no soil word (its window not whole) leaves its weight to the others; an all-river cell
                    // counts, never bare.
                    if r.potential[c].is_nan() && r.hill[c] > 0.0 {
                        continue;
                    }
                    four[k] = (wt, r.potential[c], r.hill[c]);
                    weight += wt;
                }
                if weight <= 0.0 {
                    continue;
                }
                held += 1;
                for (u, limit) in under.iter_mut().zip(&limits) {
                    if let Some(t) = limit {
                        *u += four
                            .iter()
                            .filter(|(_, p, _)| *p < *t)
                            .map(|(wt, _, h)| wt * f64::from(*h))
                            .sum::<f64>()
                            / weight;
                    }
                }
            }
        }
        if held * 2 < points * points {
            return None;
        }
        let mut share = 0.0;
        for ((&(w, _, e), limit), u) in nodes.iter().zip(&limits).zip(&under) {
            share += w * limit.map_or(e, |_| u / held as f64);
        }
        Some((share / total).clamp(0.0, 1.0))
    }

    /// ★ THE FOREST'S CHANCE AT A POINT (B291): `(cu, cv)` of `face` in rung-0 cells, its nodes `nodes` (each with its blend's
    /// weight), read on the finest ground held there (the 16 m tiles, else the 128 m) between the cells' interpolated fields —
    /// so a forest's edge is the ground's own contour, never a node's square or a 16 m staircase; `None` where no fine
    /// ground is held or no node answers. The soil switch keeps the forest off the bare cells.
    pub fn forest_at(
        &mut self,
        face: Face,
        (cu, cv): (f64, f64),
        nodes: &[(f64, u32)],
    ) -> Option<f64> {
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let mut tabled: Vec<(f64, Arc<NodeShares>)> = Vec::with_capacity(4);
        let (mut sea_air, mut weight) = (0.0, 0.0);
        for &(w, n) in nodes {
            if w <= 0.0 {
                continue;
            }
            if let (Some(t), Some((air, _))) = (self.table(n), self.node_air(n)) {
                sea_air += w * air;
                weight += w;
                tabled.push((w, t));
            }
        }
        if weight <= 0.0 {
            return None;
        }
        sea_air /= weight;
        let artifact = self.artifact;
        let books: [Option<&FineBook>; 2] = [
            artifact.finer().map(|b| &**b),
            artifact.fine().map(|b| &**b),
        ];
        for book in books.into_iter().flatten() {
            let cell = f64::from(1u32 << book.level().rung());
            let Some((z, cap, bare)) = self.sample(book, face, cu / cell, cv / cell) else {
                continue;
            };
            let t = sea_air - lapse * z;
            let p: f64 = tabled
                .iter()
                .map(|(w, table)| w / weight * table.read(t, cap)[FOREST_CHANCE])
                .sum();
            let on_soil = if soil_on() { 1.0 - bare } else { 1.0 };
            return Some((p * on_soil).clamp(0.0, 1.0));
        }
        None
    }

    /// ★ A TEXEL'S PLANTS BY LIFE FORM: the texel centred on `(cu, cv)` of `face` in rung-0 cells, `span` wide, at `rung`,
    /// its land nodes `nodes` (each with its blend's weight and its soil, m); `None` where no node answers.
    pub fn texel(
        &mut self,
        face: Face,
        rung: u8,
        (cu, cv): (f64, f64),
        span: f64,
        nodes: &[(f64, u32, f64)],
    ) -> Option<(Option<Forms>, Option<f64>)> {
        // ★ THE CANOPY (B293): the texel's own forms by the years' spread, then the trees' share by the water law over its
        // samples — the litter under the crowns, the open ground's plants on the rest at their own green share.
        if canopy_on() && !self.canopy_inner {
            let nd: Vec<(f64, u32)> = nodes.iter().map(|&(w, n, _)| (w, n)).collect();
            let k = 4;
            let (mut c, mut g_open, mut herbs, mut held) = (0.0, 0.0, 0.0, 0.0);
            // ★ THE SHRUBS IN THE GROUND'S CANOPY (B321: past their meshes the crowns' pattern and the far term read the woody
            // share, so the shrubs above the treeline are the ground's canopy as the trees are — no line where their meshes end).
            let (mut shrubs, mut wet, mut shrub_h) = (0.0, 0.0, 0.0);
            // ★ THE FAR TEXEL THE FOLD OF ITS CELLS ([`CanopyPlane`], B227): a texel wider than four 16 m cells reads the plane's
            // means over its sixteen quarters' squares — every cell under it counted — never sixteen points.
            let far = self
                .artifact
                .finer()
                .is_some_and(|b| span / f64::from(1u32 << b.level().rung()) > 4.5)
                // ★ (Step 6: a nearer texel over a tile whose 16 m plane is not whole reads the shard's shipped folds too, never
                // the coarser level's own law where those stand.)
                || !self.whole_at(face, (cu, cv));
            for b in 0..k {
                for a in 0..k {
                    let pu = cu + span * ((a as f64 + 0.5) / k as f64 - 0.5);
                    let pv = cv + span * ((b as f64 + 0.5) / k as f64 - 0.5);
                    if far && let Some((p, h)) = self.mean_parts(face, (pu, pv), span / k as f64) {
                        self.src_n[0] += 1;
                        self.src_c[0] += p[0];
                        c += h * p[0];
                        g_open += h * p[1];
                        herbs += h * p[2];
                        held += h;
                        shrubs += h * p[P_SHRUBS];
                        shrub_h += h * p[P_SHRUB_H];
                        wet += h * p[P_WET_SHRUB];
                        continue;
                    }
                    if let Some((x, o, hb, _)) = self.canopy_parts(face, (pu, pv), &nd) {
                        self.src_n[self.src_last] += 1;
                        self.src_c[self.src_last] += x;
                        c += x;
                        g_open += o;
                        herbs += hb;
                        held += 1.0;
                        if let Some((sh, w, h)) = self.shrub_at(face, (pu, pv), &nd) {
                            shrubs += sh;
                            shrub_h += sh * h;
                            wet += f64::from(u8::from(w && sh > 0.0));
                        }
                    }
                }
            }
            if held <= 0.0 {
                // (A bench's reading, `VD_DEBUG_PLANTS_NONE`: why the texel's sixteen samples named nothing — its centre's ground
                // and its nodes' inputs.)
                if debug_on(&DEBUG_TEXEL_NONE, "VD_DEBUG_PLANTS_NONE") {
                    let ground = self.point_ground(face, (cu, cv), &nd);
                    let inputs: Vec<bool> = nd
                        .iter()
                        .map(|&(_, n)| self.node_input(n).is_some())
                        .collect();
                    let rows: Vec<bool> = nd
                        .iter()
                        .map(|&(_, n)| {
                            vd_terrain::substance::Rows::row(&**self.artifact.tiles(), n).is_some()
                        })
                        .collect();
                    let airs: Vec<bool> = nd
                        .iter()
                        .map(|&(_, n)| self.node_air(n).is_some())
                        .collect();
                    eprintln!(
                        "TEXEL_NONE {face:?} rung {rung} at {:.0} {:.0} span {span:.1} far {far} ground {:?} rows {rows:?} airs {airs:?} inputs {inputs:?} weights {:?}",
                        cu,
                        cv,
                        ground.map(|g| {
                            let (z, upslope, dry) = g.reading();
                            (z.round(), upslope, dry)
                        }),
                        nd.iter()
                            .map(|n| (n.0 * 100.0).round() / 100.0)
                            .collect::<Vec<_>>()
                    );
                }
                return None;
            }
            let (c_trees, g_open, herbs) = (c / held, g_open / held, herbs / held);
            let c_shrubs = shrubs / held;
            // ★ THE CROWNS' KINDS BY THE NODES' WEIGHTS ([`Field::stand_pair`]; the descent film, 2026-12-08: the first node holding
            // a stand named the texel's kind, so the term's look stepped along the node lattice).
            let pair = self.stand_pair(&nd).map(|p| PairWords {
                first: p.first,
                second: p.second,
                share: p.share,
                broad: p.broad,
                trunk: p.trunk,
            });
            // The first node's shrub stand (its code for a shrub texel; its own kind where no tree stand holds).
            let shrub = nodes
                .iter()
                .find_map(|&(_, n, _)| self.shrub_stand(n))
                .map(|s| ShrubWords {
                    code: shrub_code(&s),
                    group: f64::from(species_group(s.species)) + 1.0,
                    willow: s.species == vd_terrain::forest::Species::Willow,
                    trunk: trunk_space(&s),
                });
            // The open ground's plants: each node's own open form (BIOME1 at its row's air and today's α; a forest form's open
            // ground its grass), by its weight.
            let total: f64 = nodes.iter().map(|n| n.0).sum::<f64>().max(1.0e-12);
            let mut open = [0.0; LIFE_FORMS];
            for &(w, n, _) in nodes {
                if let Some(f) = self.open_form(n) {
                    open[f] += w / total;
                }
            }
            let forms = canopy_forms(&CanopyWords {
                c_trees,
                c_shrubs,
                g_open,
                herbs,
                shrub_h: shrub_h / shrubs.max(1.0e-12),
                wet: 2.0 * wet >= held,
                pair,
                shrub,
                open,
                seasons: self.grass_seasons(face, (cu, cv), &nd),
            });
            return Some((Some(forms), None));
        }
        let soil = soil_on();
        let total: f64 = nodes.iter().map(|n| n.0).sum();
        if total <= 0.0 {
            return None;
        }
        let lapse = self.laws.air.lapse_k_m.to_f64();
        let artifact = self.artifact;
        let l2 = vd_terrain::fine::level::FineLevel::L2;
        let books: [Option<&FineBook>; 2] = [
            artifact
                .finer()
                .filter(|_| rung <= l2.top_rung())
                .map(|b| &**b),
            artifact
                .fine()
                .filter(|_| rung <= TABLE_TOP_RUNG)
                .map(|b| &**b),
        ];
        let mut bare_alone: Option<f64> = None;
        if rung <= TABLE_TOP_RUNG && (self.mode != Mode::Node || soil) {
            // The nodes' tables and their datum air, blended.
            let mut tabled: Vec<(f64, Arc<NodeShares>)> = Vec::with_capacity(4);
            let mut sea_air = 0.0;
            let mut weight = 0.0;
            let bare_only = matches!(self.mode, Mode::SoilOnly | Mode::Node);
            if bare_only {
                weight = 1.0;
            }
            for &(w, n, _) in nodes {
                if bare_only {
                    break;
                }
                if let (Some(t), Some((air, _))) = (self.table(n), self.node_air(n)) {
                    sea_air += w * air;
                    weight += w;
                    tabled.push((w, t));
                }
            }
            if weight > 0.0 {
                sea_air /= weight;
                for book in books.into_iter().flatten() {
                    let cell = f64::from(1u32 << book.level().rung());
                    let (u, v, sp) = (cu / cell, cv / cell, span / cell);
                    let points = (sp.ceil() as usize).clamp(4, 8);
                    let mut out = [0.0; KINDS];
                    let mut held = 0usize;
                    let mut bare_sum = 0.0;
                    for b in 0..points {
                        for a in 0..points {
                            let pu = u + sp * ((a as f64 + 0.5) / points as f64 - 0.5);
                            let pv = v + sp * ((b as f64 + 0.5) / points as f64 - 0.5);
                            let Some((z, cap, bare)) = self.sample(book, face, pu, pv) else {
                                continue;
                            };
                            held += 1;
                            bare_sum += bare;
                            let on_soil = if soil { 1.0 - bare } else { 1.0 };
                            let t = sea_air - lapse * z;
                            for (w, table) in &tabled {
                                for (o, f) in out.iter_mut().zip(table.read(t, cap)) {
                                    *o += w / weight * f * on_soil;
                                }
                            }
                        }
                    }
                    if held * 2 >= points * points {
                        if bare_only {
                            bare_alone = Some(bare_sum / held as f64);
                            break;
                        }
                        return Some((
                            Some(out.map(|v| v / held as f64)),
                            soil.then(|| bare_sum / held as f64),
                        ));
                    }
                }
            }
        }
        if self.mode == Mode::SoilOnly {
            return bare_alone.map(|b| (None, Some(b)));
        }
        // No fine ground under the texel, or a far rung: each node once at its own row.
        let mut out = [0.0; KINDS];
        let mut weight = 0.0;
        for &(w, n, soil) in nodes {
            if let Some(p) = self.point(n, soil) {
                weight += w;
                for (o, f) in out.iter_mut().zip(p) {
                    *o += w * f;
                }
            }
        }
        // (The node control under the soil switch: its plants on the soil-mantled share of the texel.)
        let on_soil = bare_alone.map_or(1.0, |b| 1.0 - b);
        (weight > 0.0).then(|| (Some(out.map(|v| v / weight * on_soil)), bare_alone))
    }
}

/// The 16 m squares the cubic B-spline ([`Field::smooth_parts`]) reads for any point of the rung-0 cells `c0..c1`: from the
/// square under the lowest point's spline origin less one to the highest's plus two.
fn spline_squares(book: &FineBook, c0: f64, c1: f64) -> (i64, i64) {
    let cell = f64::from(1u32 << book.level().rung());
    (
        (c0 / cell - 0.5).floor() as i64 - 1,
        (c1 / cell - 0.5).floor() as i64 + 2,
    )
}

/// A square the shrubs' smooth reading takes with no shrub: held at half or more, its shrub share nought.
fn no_shrub(square: Option<([f64; PARTS - 1], f64)>) -> bool {
    square.is_some_and(|(p, h)| h >= 0.5 && p[P_SHRUBS] <= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ A FAR TEXEL'S WORDS FROM THE FOLD (ruling B398 step 4): trees 0.6 under beeches three times the firs' stems, the open ground
    /// grass on every node — the crowns' cover, the two kinds' code (the beeches' 3 first, the firs' 1 second), the beeches' share
    /// of the two, the herbs' sward as grass, the litter split by the broad share; shrubs outweighing the trees name the shrubs'
    /// code and their height; no stand and no shrubs, no kind.
    #[test]
    fn a_far_texels_words_come_from_the_fold() {
        let mut w = [0.0; 8];
        w[3] = 300.0;
        w[1] = 100.0;
        let mut forms = [0.0; LIFE_FORMS];
        forms[LifeForm::Grass as usize] = 1.0;
        let far = vd_terrain::plants::far_canopy::Canopy {
            trees: 0.6,
            open: 0.2,
            herbs: 0.3,
            grass: 0.1,
            shrubs: 0.0,
            shrub_h: 0.0,
            wet: 0.0,
            stand: Some((w, 0.75, 1.8)),
            shrub_code: None,
            forms,
            seasons: Some(0b110),
        };
        let f = far_canopy_forms(&far);
        assert!((f[CROWN_COVER] - 0.6).abs() < 1e-12);
        assert_eq!(f[FOREST_CHANCE], 3.0 + 8.0 * 1.0);
        assert!((f[CROWN_BROAD] - 0.75).abs() < 1e-12);
        assert!((f[TRUNK_SPACE] - 1.8).abs() < 1e-12);
        assert_eq!(f[GRASS_SEASONS], 6.0);
        if herb_light().is_some() {
            assert!((f[LifeForm::Grass as usize] - 0.3).abs() < 1e-12);
            assert!((f[OPEN_GREEN] - 0.3).abs() < 1e-12);
            assert!((f[LIFE_FORMS] - 0.75 * 0.6 * 0.7).abs() < 1e-12);
        }
        let shrubby = vd_terrain::plants::far_canopy::Canopy {
            trees: 0.1,
            shrubs: 0.4,
            shrub_h: 1.2,
            stand: None,
            shrub_code: Some(TALL_SHRUB_CODE),
            ..far
        };
        let f = far_canopy_forms(&shrubby);
        assert_eq!(f[FOREST_CHANCE], TALL_SHRUB_CODE);
        assert!((f[TRUNK_SPACE] - 1.2).abs() < 1e-12);
        assert_eq!(f[CROWN_BROAD], 0.0, "the pines' shrubs on dry ground");
        let wet = far_canopy_forms(&vd_terrain::plants::far_canopy::Canopy {
            wet: 0.6,
            ..shrubby
        });
        assert_eq!(wet[CROWN_BROAD], 1.0, "the willows on the wet ground");
        let bare = vd_terrain::plants::far_canopy::Canopy {
            stand: None,
            shrub_code: None,
            ..far
        };
        assert_eq!(far_canopy_forms(&bare)[FOREST_CHANCE], 0.0);
    }

    /// ★ The crowns' two kinds (the descent film's straight edges): the two heaviest groups by weight, the first's share of the
    /// two, one kind alone whole; the code the first in the low three bits and the second in the next three.
    #[test]
    fn the_two_heaviest_kinds_and_their_code() {
        let mut w = [0.0; 8];
        w[1] = 3.0;
        w[3] = 1.0;
        w[2] = 0.5;
        let (a, b, share) = two_heaviest(&w);
        assert_eq!((a, b), (1, 3));
        assert!((share - 0.75).abs() < 1.0e-12);
        let mut one = [0.0; 8];
        one[4] = 2.0;
        assert_eq!(two_heaviest(&one), (4, 0, 1.0));
        assert_eq!(two_heaviest(&[0.0; 8]), (0, 0, 1.0));
        let code = f64::from(2u8) + 8.0 * f64::from(4u8);
        assert_eq!((code as u32) & 7, 2);
        assert_eq!((code as u32) >> 3, 4);
        assert!(code <= TWO_KINDS_MAX);
    }

    /// ★ A shrub stand's canopy code (B370): LPJ-GUESS's tall shrubs (4 m² crowns) the tall code, the low (1 m²) the low code.
    #[test]
    fn a_shrub_stand_names_its_crowns() {
        let across = |m2: f64| 2.0 * (m2 / std::f64::consts::PI).sqrt();
        assert_eq!(
            shrub_code_of(across(vd_terrain::forest::TALL_SHRUB_CROWN_M2)),
            TALL_SHRUB_CODE
        );
        assert_eq!(
            shrub_code_of(across(vd_terrain::forest::LOW_SHRUB_CROWN_M2)),
            SHRUB_CODE
        );
    }

    #[test]
    fn a_nodes_placing_threshold_bares_its_lowest_potentials_to_its_amount() {
        let cells = vec![(3.0, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0)];
        // Half the ground: the two lowest potentials bare, the threshold the third.
        assert_eq!(threshold(cells.clone(), 2.0), 3.0);
        // No amount places nothing; more than the hillslope holds places it all.
        assert_eq!(threshold(cells.clone(), 0.0), f32::NEG_INFINITY);
        assert_eq!(threshold(cells.clone(), 4.5), f32::INFINITY);
        // A cell of no weight (all slope rock) is passed over without spending the amount.
        let steep = vec![(-32.0, 0.0), (1.0, 1.0), (2.0, 1.0)];
        assert_eq!(threshold(steep, 1.0), 2.0);
        // Over many cells the bare weight under the threshold is the amount, to one cell.
        let many: Vec<(f32, f32)> = (0..1000)
            .map(|k| (((k * 7919) % 1000) as f32, 1.0))
            .collect();
        let t = threshold(many.clone(), 300.0);
        let bare: f32 = many.iter().filter(|(p, _)| *p < t).map(|(_, w)| w).sum();
        assert_eq!(bare, 300.0);
    }

    /// ★ THE FAR COPIES' RUN-ON READ BETWEEN THEIR CELLS (ruling B377; B233): a place a quarter of the way from a level-2 cell
    /// all of class 0 (dry) to one all of class 6 (wet) weighs the classes 0.75 and 0.25 and is a quarter wet; a place whose cells
    /// reach a tile not held reads no fold, its unheld wet samples dry; the far height read names its level.
    #[test]
    fn the_far_copies_run_on_reads_between_their_cells() {
        use vd_terrain::fine::tile::{RunonFold, WET_FULL, WaterLevels};
        let mut book =
            FineBook::with_side(vd_terrain::fine::level::FineLevel::L1, 16, 5, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let means = vd_terrain::fine::read::MEAN_LEVELS;
        for tx in 0..2 {
            let cells = |k: u32| (32usize >> k) * (32usize >> k);
            let levels = WaterLevels {
                heights: (0..=means).map(|k| vec![100; cells(k)]).collect(),
                level: (0..=means)
                    .map(|k| vec![vd_terrain::fine::stitch::MISSING; cells(k)])
                    .collect(),
                wet: (0..=means)
                    .map(|k| vec![if tx == 0 { 0 } else { WET_FULL }; cells(k)])
                    .collect(),
            };
            let fold: RunonFold = (0..=means)
                .map(|k| {
                    (k >= 2).then(|| {
                        let mut c = [0u32; CLASSES];
                        c[if tx == 0 { 0 } else { 6 }] = 1 << (2 * k);
                        vec![c; cells(k)]
                    })
                })
                .collect();
            let key = TileKey { face, tx, ty: 0 };
            assert!(book.insert_water_runon_from(key, 0, levels, fold));
        }
        // Level-2 cells 7 and 8 stand at 30 and 34 level-0 samples: 31 is a quarter of the way.
        let mut want = [0.0; CLASSES];
        (want[0], want[6]) = (0.75, 0.25);
        assert_eq!(fold_weights(&book, face, 31.0, 2.0, 2), Some(want));
        assert_eq!(level_dry(&book, face, 31.0, 2.0, 2), 0.75);
        // Half a sample from the face's edge the row before is another face's, not held.
        assert_eq!(fold_weights(&book, face, 31.0, 0.5, 2), None);
        assert_eq!(level_dry(&book, face, 31.0, 0.5, 2), 1.0 - 0.625 * 0.25);
        assert_eq!(coarse_height(&book, face, 31.0, 2.0), Some((1, 25.0)));
    }

    /// ★ THE TABLE'S SWITCH (ruling B379): on unset and for any value but `0`; the game's law the table while the bench's rock
    /// store is unset.
    #[test]
    fn the_tables_switch_and_the_games_law() {
        assert!(table_switch(None));
        assert!(table_switch(Some("1")));
        assert!(!table_switch(Some(" 0 ")));
        assert!(canopy_table());
        assert_eq!(PlaneLaw::game(), PlaneLaw::Table);
        assert_eq!(PLANE_PART_NAMES.len(), PLANE_PARTS);
    }

    /// ★ THE TABLE READS THE LAW AT ITS BUCKETS AND BLENDS AS THE LAW DOES (ruling B379): over a node's reach, a place on the
    /// law's own air and water buckets reads the law's values there exactly; between them the law's own blend (a law linear in
    /// each reads its own value); each topsoil bucket its own entry, never read between; each entry made once, only those read;
    /// a place off the reach reads nothing.
    #[test]
    fn the_table_reads_the_law_at_its_buckets_and_blends_as_the_law_does() {
        let law = |tq: i64, wq: i64, cq: i64| {
            let v = 0.25 * tq as f64 + 0.5 * wq as f64;
            [v, 2.0 * v, cq as f64, 1.0, -v, 3.0]
        };
        let mut reach = LawReach::default();
        reach.add(1_100, 120);
        reach.add(1_102, 118);
        let mut table = LawTable::new(&reach).expect("a table");
        assert_eq!((table.tq0, table.rows.len()), (1_100, 4));
        assert_eq!(table.slots.len(), 2 + 2 + 2 + 2);
        let mut made = 0usize;
        let mut read = |table: &mut LawTable, x: (f64, f64), q: i64| {
            table_read(table, x, q, &mut |t, w, c| {
                made += 1;
                law(t, w, c)
            })
        };
        // On the buckets: the law's own values, one entry made.
        assert_eq!(
            read(&mut table, (1_100.0, 120.0), 46),
            Some(law(1_100, 120, 46))
        );
        // Between them: the law's blend (the law here linear in each), the topsoil's own bucket.
        let between = read(&mut table, (1_100.25, 120.5), 17).expect("on the table");
        let v = 0.25 * 1_100.25 + 0.5 * 120.5;
        assert!((between[0] - v).abs() < 1.0e-9, "{between:?} against {v}");
        assert_eq!(between[2], 17.0);
        assert!((between[4] + v).abs() < 1.0e-9);
        // Read again: nothing made again; another topsoil bucket at the same buckets, four more.
        assert_eq!(read(&mut table, (1_100.25, 120.5), 17), Some(between));
        let deeper = read(&mut table, (1_100.25, 120.5), 46).expect("on the table");
        assert_eq!(deeper[2], 46.0);
        // Off the reach (a water bucket the air's row never reached): nothing.
        assert_eq!(read(&mut table, (1_100.0, 125.0), 46), None);
        assert_eq!(
            made,
            1 + 4 + 3,
            "the bucket once, four round the place, three new at the deeper topsoil"
        );
        assert_eq!(table.entries(), made);
        assert_eq!(table.index(1_099, 120), None);
        assert!(LawTable::new(&LawReach::default()).is_none());
    }

    /// ★ THE CASCADE'S AIR KEY (ruling B379): the frozen seasons' mask, the air's bucket aside; past 64 seasons the bucket.
    #[test]
    fn the_cascade_is_keyed_by_its_frozen_seasons() {
        assert_eq!(frozen_key(&[true, false, true], 1_100), (0b101, i64::MIN));
        assert_eq!(
            frozen_key(&[true, false, true], 1_160),
            frozen_key(&[true, false, true], 1_100)
        );
        assert_eq!(frozen_key(&[false; 65], 1_100), (u64::MAX, 1_100));
        assert_eq!(cap_bucket(None), (grass_cap_mm() / 2.0).round() as i64);
        assert_eq!(cap_bucket(Some(-3.0)), 0);
        assert_eq!(cap_bucket(Some(31.0)), 16);
    }

    /// ★ A CANOPY PLANE'S RULE AND A PIECE'S WAIT (ruling B379): a tile not held at its finest level waits for nothing; a held
    /// one for its plane made with its neighbours now — a plane made before a neighbour landed waits; a piece's tiles are ready
    /// when each is, on a ground with no 16 m book at once.
    #[test]
    fn a_plane_is_made_for_its_held_neighbours_now() {
        assert!(plane_fresh(0b1_1110_1111, None), "not held");
        assert!(!plane_fresh(1 << 4, None), "held, no plane");
        assert!(plane_fresh(0b11_0001_0000, Some(0b11_0001_0000)));
        assert!(!plane_fresh(0b11_0001_0000, Some(1 << 4)), "older");
        let realm = RealmId::Planet(41);
        let cache = crate::surface::tests::tiny_cache(realm, 0, None);
        let key = TileKey {
            face: Face::PosX,
            tx: 0,
            ty: 0,
        };
        let l2 = |k: TileKey| (vd_terrain::fine::level::FineLevel::L2, k);
        assert!(planes_ready(realm, &cache, &[l2(key)]), "no 16 m book");
        let mut book =
            FineBook::with_side(vd_terrain::fine::level::FineLevel::L2, 2, 3, 0).expect("a book");
        assert!(book.insert(key, vec![vec![400; 64], vec![400; 16], vec![400; 4]]));
        let cache = cache.with_finer(book);
        assert!(
            !planes_ready(realm, &cache, &[l2(key)]),
            "held, no plane made"
        );
        let other = TileKey { tx: 1, ..key };
        assert!(planes_ready(realm, &cache, &[l2(other)]), "not held");
        // (Ruling B399: a 128 m plane with no 128 m book waits for nothing.)
        assert!(planes_ready(
            realm,
            &cache,
            &[(vd_terrain::fine::level::FineLevel::L1, key)]
        ));
        assert_eq!(
            Field::held_mask(cache.finer().expect("a book"), Face::PosX, 0, 0) & (1 << 4),
            1 << 4
        );
    }

    /// ★ B390: a square the shrubs' reading takes is shrub-free only held at half or more with no shrub; the squares a
    /// rectangle's spline reads reach one square before its lowest point's origin and two past its highest's.
    #[test]
    fn a_rectangle_reads_no_shrub_only_where_every_square_says_so() {
        let mut p = [0.0; PARTS - 1];
        assert!(no_shrub(Some((p, 1.0))));
        assert!(no_shrub(Some((p, 0.5))));
        assert!(!no_shrub(Some((p, 0.4))), "under half held");
        assert!(!no_shrub(None), "not held");
        p[P_SHRUBS] = 1.0 / 255.0;
        assert!(!no_shrub(Some((p, 1.0))), "a shrub");
        let book =
            FineBook::with_side(vd_terrain::fine::level::FineLevel::L2, 2, 3, 0).expect("a book");
        // 16 m squares of 16 rung-0 cells: a point at 40 reads origin floor(40/16 − ½) = 2, squares 1..4.
        assert_eq!(spline_squares(&book, 40.0, 40.0), (1, 4));
        assert_eq!(spline_squares(&book, 0.0, 100.0), (-2, 7));
    }

    #[test]
    fn the_capacity_axis_inverts_its_columns() {
        for k in 0..W_COLS {
            let (i, f) = w_axis(w_col(k));
            assert!(
                (i as f64 + f - k as f64).abs() < 1e-9,
                "column {k}: {i} + {f}"
            );
        }
        assert_eq!(w_axis(0.5), (0, 0.5));
        assert_eq!(w_axis(-1.0), (0, 0.0));
        // Past the last column: held at it.
        let (i, f) = w_axis(1.0e6);
        assert!((i as f64 + f - (W_COLS - 1) as f64).abs() < 1e-9);
    }

    #[test]
    fn a_table_reads_its_own_entries() {
        let mut data = vec![0u8; 3 * W_COLS * KINDS];
        data[(W_COLS + 4) * KINDS + 5] = 255;
        let t = NodeShares {
            t0: 280.0,
            step: 0.5,
            nt: 3,
            data,
        };
        assert!((t.read(280.5, w_col(4))[5] - 1.0).abs() < 1e-9);
        assert!((t.read(280.25, w_col(4))[5] - 0.5).abs() < 1e-9);
        assert_eq!(t.read(100.0, 0.0)[5], 0.0);
        assert_eq!(mode(), Mode::Placed);
        assert!(soil_rock());
        assert!(slope_rock_off());
    }
}
