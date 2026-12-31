//! ★ THE FINE READ (B1 (g); the way-in design rev 4 §2 and §4.5; rulings B83 item 2 and B85): a column's height from the
//! finished 128 m tiles a host holds — ONE read for the shard and every client (SL10), integers only.
//!
//! **What a host holds.** A finished tile (B85): its own square after its cuts, `2^ts` cells of rung 7 a side (512 on the
//! home planet), and its mean levels — level `k` the box means of `2^k × 2^k` cells, which rung `7 + k` reads (B83
//! item 2: rungs 7–12). Every height is in quarter metres over the body's sea, rows from the tile's north-west corner.
//!
//! **The read.** The surface a chunk draws at `draw_rung` reads level `k = max(draw_rung − 7, 0)`. A level's samples are
//! the centres of its cells, as the macro nodes' are (`artifact::node_and_fraction`): in half rung-0 cells the centre
//! of cell `i` at rung `c` is `i·2^(c+1) + 2^c`, a level sample's `X·2^(8+k) + 2^(7+k)`, so the sample before a point and
//! the fraction past it come from one shift and one mask. The sixteen samples around it go through the macro field's own
//! Catmull-Rom kernel (`vd_recipe::macro_field::catmull_rom_16`) and the sea is added back. A column at rung `7 + k`
//! stands on its own sample (fraction zero, the kernel's weights 0, 1, 0, 0), so it reads the mean exactly; a column at
//! rungs 0–6 and a float direction's read (the eye, the morph) read the curve between them. A sample off the face is the
//! partner face's cell by the chart's one crossing rule (`points::chart_cell`); a cube corner's diagonal region reads
//! the face's nearest cell, as the macro read does (`artifact::node_at`).
//!
//! **The three answers.** [`FineZ::Held`] — the height. [`FineZ::Missing`] — the level serves the column but a tile of
//! its stencil is not held: the chunk is not built and the coarser rung stands (F9, B81 Q5). [`FineZ::Outside`] — the
//! level does not serve the column (a rung over 12, or a field with no book): today's read stands.
//!
//! **Example.** A hull flies 2 km over the home planet's belt. Its rung-9 chunks read level 2 of the belt's finished
//! tiles (512 m means) at their columns' own samples; the rung-3 chunks under its landing gear read the 128 m raster's
//! curve at their 8 m cells; both stand on the same finished ground the planet's shard drew.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::l1::TileKey;
use super::level::{FineLevel, LevelGeom};
use super::points::chart_cell;
use super::runon::CLASSES;
use crate::artifact::{DRY_M, Side, ZField};
use crate::body::BodyDefinition;
use crate::chunk::CHUNK_EDGE;
use crate::macro_lattice::MacroLattice;
use crate::units::{LENGTH_BITS, STEPS_PER_M};
use vd_recipe::Gi;
use vd_recipe::macro_field::{catmull_rom_4, catmull_rom_16, weights};
use vd_recipe::noise::NOISE_BITS;
use vd_seed::bend::Face;

mod ceiling;

pub(crate) use ceiling::rows_round;

/// The coarsest rung L1 serves: rung 7's raster and its five mean levels (B83 item 2); rung 13 reads the node's row.
pub const L1_TOP_RUNG: u8 = FineLevel::L1.top_rung();
/// The mean levels a finished 128 m tile carries over its raster.
pub const MEAN_LEVELS: u32 = FineLevel::L1.mean_levels();
/// Gap steps a quarter metre: the raster's unit in the height's.
const QUARTER_STEPS: i64 = STEPS_PER_M >> 2;

/// What the fine read answers for one column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FineZ {
    /// The fine ground's height, in the height's unit (gap steps at [`LENGTH_BITS`]) over the body's radius, as the
    /// macro field's `Z`.
    Held(Gi),
    /// The level serves the column, but this tile of its stencil is not held: the chunk waits.
    Missing(TileKey),
    /// The level does not serve the column: today's read stands.
    Outside,
}

/// ★ THE CELLS PAST A TILE'S SQUARE ITS CHANNELS' INDEX COVERS (R2): a channel near its tile's edge cuts the next tile's columns
/// too (half a 64 m river's width within two 16 m cells).
pub const CHANNEL_RING: i64 = 2;

/// ★ THE BOOK of the finished tiles of ONE level a host holds, and the one read over them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FineBook {
    /// The body's sea, in the height's unit: the rasters stand over it.
    sea: Gi,
    /// The level's numbers on the body (its rung, a tile's side, the cells along a face's edge).
    geom: LevelGeom,
    /// Each held tile's levels, shared by pointer: a book handed on (a copy-on-write cache, a field a builder holds)
    /// never copies a tile's heights.
    tiles: BTreeMap<TileKey, Arc<HeldLevels>>,
    /// ★ THE LEVEL'S POINTS' RULE (R2, the channel kernel): the body's seed at the level's rung, once a host states it
    /// ([`FineBook::set_points_seed`]) — a held river list resolves its points by it into the tile's channels.
    points: Option<super::points::Level>,
    /// Whether any tile the book has held came with channels, or with a river list under the body's rule whose channels its
    /// first read builds (a book without reads no channel at all).
    carved: bool,
    /// ★ THE TILES THAT EVER COME (ruling B398, the far ground's record): a tile outside the set never comes (the deep sea the
    /// advance leaves out), so its columns read the field under the fine ground ([`FineZ::Outside`]) and a chunk never waits for
    /// it. `None`: every tile may come.
    solved: Option<Arc<super::far::SolvedTiles>>,
}

/// ★ A HELD TILE'S LEVELS (ruling B86 item 3, far copies first): from its finest held level `lo` to the coarsest, the
/// level-`k` heights at `levels[k − lo]` — a far tile holds only its coarse copies, and a finer level, when the eye
/// comes near, joins them below.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldLevels {
    pub lo: u32,
    pub levels: Vec<Vec<i32>>,
    /// ★ THE TILE'S WATER (slice W2), at the same levels as `levels`: each cell's water level (quarter metres over the
    /// sea, [`super::stitch::MISSING`] where no water holds it whole) and wet share (0 ..= [`super::tile::WET_FULL`]);
    /// `None` for a tile held without its water (a record of the older form).
    pub water: Option<HeldWater>,
    /// ★ THE TILE'S RIVER LIST (B341 step 2, R1; [`super::river_list`]), held with its finest level: `None` where none came (a far
    /// tile's copies, a record of an older form, a tile with no channel).
    pub rivers: Option<Arc<Vec<super::river_list::ListLink>>>,
    /// ★ THE TILE'S CHANNELS (R2, [`super::channel`]): its list's sub-spans and their index, the cut every read takes — built
    /// at the FIRST READ of them ([`FineBook::insert_rivers`]: wherever the host reads, never where the tile lands; B360,
    /// 2026-12-05: built at the landing they held the client's network thread up to 629 ms) unless the host built them already
    /// ([`FineBook::insert_rivers_built`]); `None` inside where the list carves nothing.
    pub channels: std::sync::OnceLock<Option<Arc<super::channel::ChannelTile>>>,
    /// ★ THE TILE'S RUN-ON FOLD (ruling B377), at the same levels as `levels`: each cell's count of its level-0 cells in each run-on
    /// class ([`super::runon::fold_levels`]), `None` at a level held without it (under [`super::tile::RUNON_FOLD_LO`], a record of
    /// an older form). A level's fold, once held, stays when a finer level arrives without one.
    pub runon: Vec<Option<HeldFold>>,
    /// ★ THE TILE'S FAR WORDS (ruling B399), at the same levels as `levels`: each cell's word
    /// ([`crate::plants::far_words::Word`], nought off the level's land), `None` at a level held without them (under
    /// [`crate::plants::far_words::WORDS_LO`], a record of another form). A level's words, once held, stay when a finer level
    /// arrives without them.
    pub words: Vec<Option<HeldWords>>,
}

/// ★ A HELD LEVEL'S FAR WORDS (ruling B399): its cells' words, row by row.
pub type HeldWords = Arc<Vec<crate::plants::far_words::Word>>;

/// The words of level `k` in words held from level `lo`, if any.
fn words_of(lo: u32, words: &[Option<HeldWords>], k: u32) -> Option<&HeldWords> {
    words.get(k.checked_sub(lo)? as usize)?.as_ref()
}

/// ★ A HELD LEVEL'S RUN-ON FOLD (ruling B377): its cells' class counts in sixteen bits — a level-`k` cell counts `4^k` level-0
/// cells, at most `4^5` on the levels a record folds — row by row.
pub type HeldFold = Vec<[u16; CLASSES]>;

/// The fold of level `k` in a fold held from level `lo`, if any.
fn fold_of(lo: u32, runon: &[Option<HeldFold>], k: u32) -> Option<&HeldFold> {
    runon.get(k.checked_sub(lo)? as usize)?.as_ref()
}

/// A held tile's water planes ([`HeldLevels::water`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldWater {
    pub level: Vec<Vec<i32>>,
    pub wet: Vec<Vec<i32>>,
}

/// ★ THE WATER AT A PLACE ([`FineBook::water`]): the level and share of the level's cell that holds the place's centre
/// (the nearest sample — a water's level never blends, the one-volume revision §3.4's column rule), or why there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FineWater {
    /// The cell's water level (quarter metres over the sea, [`super::stitch::MISSING`] where no water holds the cell whole)
    /// and its wet share.
    Held { level: i32, wet: i32 },
    /// The level serves the place, but the tile that holds it is not held (or holds no water).
    Missing(TileKey),
    /// The level does not serve the place.
    Outside,
    /// ★ A NARROWER RIVER'S WATER the column resolves (R2, [`super::channel`]): its level in steps over the sea (the cut ground's
    /// height plus the water's depth there) — finer than the water map's quarter metres, which a creek's centimetres would lose.
    River { level_steps: i64 },
}

/// ★ WHERE THE 128 m LEVEL APPLIES (the way-in design §3.6, a law and never a flag on a body): where the macro solve's
/// water exists — a body whose artifact states a sea. A body with no water (an airless moon) keeps today's ground until
/// its own families exist.
#[must_use]
pub fn applies(sea_m: i16) -> bool {
    sea_m != DRY_M
}

impl FineBook {
    /// ★ WHAT THE BOOK HOLDS (2026-12-13, the client's memory report): its tiles and their bytes — every level's samples, the
    /// water's level and share, the run-on folds; the river lists and channel tiles by their entries (a reading, not a bound).
    #[must_use]
    pub fn held(&self) -> (usize, usize) {
        let bytes = self
            .tiles
            .values()
            .map(|t| {
                let levels: usize = t.levels.iter().map(Vec::len).sum::<usize>() * 4;
                let water = t.water.as_ref().map_or(0, |w| {
                    (w.level.iter().map(Vec::len).sum::<usize>()
                        + w.wet.iter().map(Vec::len).sum::<usize>())
                        * 4
                });
                let runon: usize = t
                    .runon
                    .iter()
                    .flatten()
                    .map(|f| f.len() * 2 * CLASSES)
                    .sum();
                let rivers = t.rivers.as_ref().map_or(0, |r| {
                    r.len() * std::mem::size_of::<super::river_list::ListLink>()
                });
                let words: usize = t
                    .words
                    .iter()
                    .flatten()
                    .map(|w| w.len() * crate::plants::far_words::PLANES)
                    .sum();
                levels + water + runon + rivers + words
            })
            .sum();
        (self.tiles.len(), bytes)
    }

    /// An empty book of `level` for `body`, its sea at `sea_m` metres (the artifact's). `None` where the level's cells
    /// do not nest in the macro nodes by a power of two, or a tile is too small to carry its mean levels.
    #[must_use]
    pub fn new(
        level: FineLevel,
        body: &BodyDefinition,
        lattice: &MacroLattice,
        sea_m: i16,
    ) -> Option<FineBook> {
        FineBook::of_geom(LevelGeom::of(level, body, lattice)?, sea_m)
    }

    /// An empty book of `level` from the numbers a host holds without the body: the macro lattice's edge (the artifact's
    /// head), a tile's side in the level's cells as a shift (a tile record states it), and the sea. `None` where a tile
    /// is too small to carry the level's mean levels or smaller than its nodes.
    #[must_use]
    pub fn with_side(level: FineLevel, edge: u32, ts: u32, sea_m: i16) -> Option<FineBook> {
        FineBook::of_geom(LevelGeom::from_side(level, ts, edge)?, sea_m)
    }

    /// An empty book on the level's numbers `geom`; `None` as [`FineBook::with_side`].
    pub(super) fn of_geom(geom: LevelGeom, sea_m: i16) -> Option<FineBook> {
        (geom.ts >= geom.level.mean_levels()).then(|| FineBook {
            sea: Gi::new(i64::from(sea_m) * STEPS_PER_M) << LENGTH_BITS,
            geom,
            tiles: BTreeMap::new(),
            points: None,
            carved: false,
            solved: None,
        })
    }

    /// ★ THE TILES THAT EVER COME (ruling B398): from the far ground's record; `None` forgets them.
    pub fn set_solved(&mut self, solved: Option<Arc<super::far::SolvedTiles>>) {
        self.solved = solved;
    }

    /// Whether `key` never comes: the far ground's record holds the solved tiles and leaves it out.
    fn never(&self, key: TileKey) -> bool {
        self.solved.as_ref().is_some_and(|s| !s.contains(key))
    }

    /// ★ STATES THE BODY'S SEED (R2): the level's points' rule a held river list resolves by ([`FineBook::insert_rivers`]).
    pub fn set_points_seed(&mut self, seed: u64) {
        self.points = super::points::Level::new(seed, self.geom.level.rung(), self.geom.n as u32);
    }

    /// The book's level.
    #[must_use]
    pub fn level(&self) -> FineLevel {
        self.geom.level
    }

    /// A tile's side in the level's cells, as a shift.
    #[must_use]
    pub fn side_shift(&self) -> u32 {
        self.geom.ts
    }

    /// How many tiles are held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Whether no tile is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// The held tiles' keys, in order.
    pub fn keys(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.tiles.keys().copied()
    }

    /// A finished tile's side in the level's cells.
    #[must_use]
    pub fn side(&self) -> usize {
        1usize << self.geom.ts
    }

    /// Holds the finished tile `key`: `levels[0]` its square, `levels[k]` its `2^k` means, each `side >> k` squared.
    /// `false` (and nothing held) where a level has another size or a level is missing.
    pub fn insert(&mut self, key: TileKey, levels: Vec<Vec<i32>>) -> bool {
        if levels.len() != self.geom.level.mean_levels() as usize + 1 {
            return false;
        }
        self.insert_from(key, 0, levels)
    }

    /// ★ HOLDS THE FINEST HEIGHTS OF THE TILE `key` ALONE (F8-17a, rule (s); the step 1 plan's §3.127), in the place of all that is held of it: the
    /// ground as a body stands on it, three quarters of the memory of its levels. Its rivers join it as ever
    /// ([`FineBook::insert_rivers_built`]). The book then answers at the level's own rung; at a coarser one the tile is missing. `false` (and nothing
    /// changed) where there are not as many heights as the tile has cells.
    pub fn insert_ground(&mut self, key: TileKey, heights: Vec<i32>) -> bool {
        if heights.len() != self.side() * self.side() {
            return false;
        }
        let held = HeldLevels {
            lo: 0,
            levels: vec![heights],
            water: None,
            rivers: None,
            channels: std::sync::OnceLock::new(),
            runon: vec![None],
            words: vec![None],
        };
        self.tiles.insert(key, Arc::new(held));
        true
    }

    /// ★ HOLDS THE LEVELS `lo ..` OF THE TILE `key` (ruling B86 item 3): the levels from `lo` to the coarsest join what
    /// the book holds of the tile; levels the book already holds stand as they are (they are the same tile's). `false`
    /// (and nothing changed) where a level has another size, the levels stop short of the coarsest the book needs, or a
    /// gap would stand between them and the levels held.
    pub fn insert_from(&mut self, key: TileKey, lo: u32, levels: Vec<Vec<i32>>) -> bool {
        self.insert_planes(key, lo, levels, None, (&[], &[]))
    }

    /// ★ HOLDS THE LEVELS `lo ..` OF THE TILE `key` WITH THEIR WATER (slice W2): as [`FineBook::insert_from`], the water's
    /// planes joining the heights level by level. `false` (and nothing changed) as there, or where a water plane has
    /// another size than its level.
    pub fn insert_water_from(
        &mut self,
        key: TileKey,
        lo: u32,
        levels: super::tile::WaterLevels,
    ) -> bool {
        self.insert_water_runon_from(key, lo, levels, Vec::new())
    }

    /// ★ HOLDS THE LEVELS `lo ..` OF THE TILE `key` WITH THEIR WATER AND THEIR RUN-ON FOLD (ruling B377): as
    /// [`FineBook::insert_water_from`], each level's fold (`fold[k − lo]`, none past its end) held beside it — a held level's fold
    /// stands, a held level without one takes it from these levels. `false` (and nothing changed) as there, or where a fold has
    /// another size than its level.
    pub fn insert_water_runon_from(
        &mut self,
        key: TileKey,
        lo: u32,
        levels: super::tile::WaterLevels,
        fold: super::tile::RunonFold,
    ) -> bool {
        let n = levels.heights.len();
        let sized = (levels.level.len() == n)
            && (levels.wet.len() == n)
            && (0..n).all(|k| {
                (levels.level[k].len() == levels.heights[k].len())
                    && (levels.wet[k].len() == levels.heights[k].len())
            })
            && fold
                .iter()
                .zip(&levels.heights)
                .all(|(f, h)| f.as_ref().is_none_or(|f| f.len() == h.len()));
        // (A cell counts at most `4^5` level-0 cells on a folded level, so sixteen bits hold it: [`HeldFold`].)
        let held: Vec<Option<HeldFold>> = fold
            .into_iter()
            .map(|f| f.map(|f| f.iter().map(|c| c.map(|n| n as u16)).collect()))
            .collect();
        sized
            && self.insert_planes(
                key,
                lo,
                levels.heights,
                Some(HeldWater {
                    level: levels.level,
                    wet: levels.wet,
                }),
                (&held, &[]),
            )
    }

    /// ★ HOLDS THE LEVELS `lo ..` OF THE TILE `key` WITH THEIR WATER AND THEIR FAR WORDS (ruling B399): as
    /// [`FineBook::insert_water_from`], each level's words (`words[k − lo]`, none past its end) held beside it — a held level's
    /// words stand, a held level without them takes them from these levels. `false` (and nothing changed) as there, or where a
    /// level's words have another size than the level.
    pub fn insert_water_words_from(
        &mut self,
        key: TileKey,
        lo: u32,
        levels: super::tile::WaterLevels,
        words: Vec<Option<Vec<crate::plants::far_words::Word>>>,
    ) -> bool {
        let n = levels.heights.len();
        let sized = (levels.level.len() == n)
            && (levels.wet.len() == n)
            && (0..n).all(|k| {
                (levels.level[k].len() == levels.heights[k].len())
                    && (levels.wet[k].len() == levels.heights[k].len())
            })
            && words
                .iter()
                .zip(&levels.heights)
                .all(|(w, h)| w.as_ref().is_none_or(|w| w.len() == h.len()));
        let held: Vec<Option<HeldWords>> = words.into_iter().map(|w| w.map(Arc::new)).collect();
        sized
            && self.insert_planes(
                key,
                lo,
                levels.heights,
                Some(HeldWater {
                    level: levels.level,
                    wet: levels.wet,
                }),
                (&[], &held),
            )
    }

    /// The one insert under [`FineBook::insert_from`] and [`FineBook::insert_water_runon_from`]: a tile's levels from `lo`, with
    /// their water or without and their run-on fold where it came; a merge keeps the water only where both parts carry it, and
    /// each level's fold from the held level, else from these (ruling B377: a coarser level's fold is never dropped).
    fn insert_planes(
        &mut self,
        key: TileKey,
        lo: u32,
        levels: Vec<Vec<i32>>,
        water: Option<HeldWater>,
        (fold, words): (&[Option<HeldFold>], &[Option<HeldWords>]),
    ) -> bool {
        let top = self.geom.level.mean_levels() + 1;
        let hi = lo + levels.len() as u32;
        let sized = (lo < top)
            && (hi <= top)
            && levels
                .iter()
                .zip(lo..)
                .all(|(l, k)| l.len() == (self.side() >> k) * (self.side() >> k));
        let held = self.tiles.get(&key);
        // The levels must reach the coarsest, or the finest level the book holds of the tile.
        let joins = held.map_or(hi == top, |h| hi >= h.lo);
        if !sized || !joins {
            return false;
        }
        // The levels held stand as they are; only a run-on fold or far words they lack join them (rulings B377, B399).
        if let Some(h) = held.filter(|h| h.lo <= lo)
            && (lo..hi)
                .all(|k| fold_of(h.lo, &h.runon, k).is_some() | fold_of(lo, fold, k).is_none())
            && (lo..hi)
                .all(|k| words_of(h.lo, &h.words, k).is_some() | words_of(lo, words, k).is_none())
        {
            return true;
        }
        // ★ Each level's run-on fold (ruling B377): the held level's, else the one these levels bring.
        let first = held.map_or(lo, |h| h.lo.min(lo));
        let runon: Vec<Option<HeldFold>> = (first..top)
            .map(|k| {
                held.and_then(|h| fold_of(h.lo, &h.runon, k))
                    .or_else(|| fold_of(lo, fold, k))
                    .cloned()
            })
            .collect();
        // ★ Each level's far words (ruling B399): these levels', else the held level's (a newer record's words take the place).
        let words: Vec<Option<HeldWords>> = (first..top)
            .map(|k| {
                words_of(lo, words, k)
                    .or_else(|| held.and_then(|h| words_of(h.lo, &h.words, k)))
                    .cloned()
            })
            .collect();
        let (merged, water) = match held {
            Some(h) if h.lo <= lo => (h.levels.clone(), h.water.clone()),
            Some(h) => {
                let cut = (h.lo - lo) as usize;
                let mut all = levels;
                all.truncate(cut);
                all.extend(h.levels.iter().cloned());
                let water = match (water, &h.water) {
                    (Some(mut w), Some(hw)) => {
                        w.level.truncate(cut);
                        w.wet.truncate(cut);
                        w.level.extend(hw.level.iter().cloned());
                        w.wet.extend(hw.wet.iter().cloned());
                        Some(w)
                    }
                    _ => None,
                };
                (all, water)
            }
            None => (levels, water),
        };
        let rivers = held.and_then(|h| h.rivers.clone());
        let channels = held.map(|h| h.channels.clone()).unwrap_or_default();
        self.tiles.insert(
            key,
            Arc::new(HeldLevels {
                lo: first,
                levels: merged,
                water,
                rivers,
                channels,
                runon,
                words,
            }),
        );
        true
    }

    /// ★ HOLDS THE TILE'S RIVER LIST (B341 step 2, R1): beside the tile's levels, which must hold its finest (the list rides with
    /// level 0). `false` (and nothing changed) where the tile is not held down to level 0.
    pub fn insert_rivers(&mut self, key: TileKey, links: Vec<super::river_list::ListLink>) -> bool {
        let carves = self.points.is_some();
        let Some(held) = self.tiles.get_mut(&key).filter(|h| h.lo == 0) else {
            return false;
        };
        // ★ R2: the channels, where the host stated the body's seed — built at their first read ([`Self::channels_at`]).
        let held = Arc::make_mut(held);
        held.rivers = Some(Arc::new(links));
        held.channels = std::sync::OnceLock::new();
        self.carved |= carves;
        true
    }

    /// ★ A HELD TILE'S CHANNELS, built at their first read ([`HeldLevels::channels`]; the same [`channels_of`] whoever reads).
    fn channels_at(&self, key: TileKey) -> Option<&super::channel::ChannelTile> {
        let held = self.tiles.get(&key)?;
        held.channels
            .get_or_init(|| {
                held.rivers
                    .as_deref()
                    .and_then(|links| channels_of(self.points.as_ref(), self.geom, key, links))
                    .map(Arc::new)
            })
            .as_deref()
    }

    /// [`Self::insert_rivers`] with the tile's channels already built by [`channels_of`] — where a host builds them off its
    /// tick (B360, 2026-12-05: MEASURED on the home planet's shard, the channels built on the tick took 94 % of it, 400–650 ms
    /// a tick against its 20 ms, every tile read back from the store rebuilding them; the window's rows lapsed at the
    /// gateway and the picture lost its planet and its star).
    pub fn insert_rivers_built(
        &mut self,
        key: TileKey,
        links: Vec<super::river_list::ListLink>,
        channels: Option<super::channel::ChannelTile>,
    ) -> bool {
        let Some(held) = self.tiles.get_mut(&key).filter(|h| h.lo == 0) else {
            return false;
        };
        let held = Arc::make_mut(held);
        held.rivers = Some(Arc::new(links));
        self.carved |= channels.is_some();
        held.channels = std::sync::OnceLock::from(channels.map(Arc::new));
        true
    }

    /// ★ THE CHANNELS' CUT UNDER A COLUMN (R2, [`super::channel::ChannelTile::cut`]): the column `(i, j)` of `cell_rung` on `face`
    /// drawn at `draw_rung` — its centre in the level's sub-cell places, its width its draw rung's cell — read from its own tile's
    /// channels and those of the neighbours whose ring reaches it; in the heights' word (nought where no tile holds channels).
    fn channel_cut(
        &self,
        face: Face,
        draw_rung: u8,
        cell_rung: u8,
        (i, j): (i32, i32),
        own: Gi,
    ) -> Gi {
        let Some(level) = self.points.filter(|_| self.carved) else {
            return Gi::ZERO;
        };
        let own = self.steps_over_sea(own);
        let ground = |q: [i64; 2]| self.ground_steps(face, &level, q);
        let (rung, sub) = (i32::from(self.geom.level.rung()), level.sub_bits() as i32);
        // The column's centre and its width, sub-cell units of the level's cells.
        let centre = |v: i32| {
            let shift = sub + i32::from(cell_rung) - rung - 1;
            if shift >= 0 {
                (2 * i64::from(v) + 1) << shift
            } else {
                (2 * i64::from(v) + 1) >> (-shift)
            }
        };
        let width_shift = i32::from(draw_rung) + sub - rung;
        let width = if width_shift >= 0 {
            1i64 << width_shift
        } else {
            1
        };
        let q = [centre(i), centre(j)];
        let (side, s) = (self.geom.side(), level.sub_bits());
        let (cx, cy) = (q[0] >> s, q[1] >> s);
        let (tx, ty) = (cx.div_euclid(side), cy.div_euclid(side));
        let near = |c: i64, t: i64| -> [i64; 3] {
            let local = c - t * side;
            [
                t - i64::from(local < CHANNEL_RING),
                t,
                t + i64::from(local >= side - CHANNEL_RING),
            ]
        };
        let (xs, ys) = (near(cx, tx), near(cy, ty));
        let mut cut = 0i64;
        for &y in &ys {
            for &x in &xs {
                let key = TileKey {
                    face,
                    tx: x as i32,
                    ty: y as i32,
                };
                if let Some(ch) = self.channels_at(key) {
                    cut = cut.max(ch.cut(q, width, own, &ground));
                }
            }
        }
        Gi::new(cut) << LENGTH_BITS
    }

    /// ★ THE RIVER A COLUMN RESOLVES (R2, [`super::channel::ChannelTile::water_for`]) over its own tile's channels and its
    /// neighbours' whose ring reaches it: the deepest water, else a bank, else none.
    fn channel_water(
        &self,
        face: Face,
        draw_rung: u8,
        cell_rung: u8,
        i: i32,
        j: i32,
    ) -> super::channel::ChannelWater {
        use super::channel::ChannelWater;
        let Some(level) = self.points.filter(|_| self.carved) else {
            return ChannelWater::None;
        };
        let (q, width) = self.column_place(&level, draw_rung, cell_rung, i, j);
        let (side, s) = (self.geom.side(), level.sub_bits());
        let (cx, cy) = (q[0] >> s, q[1] >> s);
        // The tiles whose channels list the column's cell: none (most columns), no channel and no further read.
        let near: Vec<&super::channel::ChannelTile> = (cy.div_euclid(side) - 1
            ..=cy.div_euclid(side) + 1)
            .flat_map(|y| (cx.div_euclid(side) - 1..=cx.div_euclid(side) + 1).map(move |x| (x, y)))
            .filter_map(|(x, y)| {
                let key = TileKey {
                    face,
                    tx: x as i32,
                    ty: y as i32,
                };
                self.channels_at(key)
            })
            .filter(|ch| ch.reaches(q))
            .collect();
        if near.is_empty() {
            return ChannelWater::None;
        }
        let FineZ::Held(own) = self.z_raw(face, draw_rung, cell_rung, i, j) else {
            return ChannelWater::None;
        };
        let own = self.steps_over_sea(own);
        let ground = |q: [i64; 2]| self.ground_steps(face, &level, q);
        let mut out = ChannelWater::None;
        for ch in near {
            out = match (out, ch.water_for(q, width, own, &ground)) {
                (ChannelWater::Wet(a), ChannelWater::Wet(b)) => ChannelWater::Wet(a.max(b)),
                (_, ChannelWater::Wet(b)) => ChannelWater::Wet(b),
                (ChannelWater::None, other) => other,
                (kept, _) => kept,
            };
        }
        out
    }

    /// ★ THE RIVER WHOSE WATER HOLDS A COLUMN (R3, ruling B346): the tile and the link (its index in that tile's list,
    /// [`Self::rivers`]) of the deepest narrower river's water the column `(i, j)` of `cell_rung` drawn at `draw_rung` resolves, and
    /// that water's depth over the cut ground (steps) — `None` where none does.
    #[must_use]
    pub fn river_link(
        &self,
        face: Face,
        draw_rung: u8,
        cell_rung: u8,
        i: i32,
        j: i32,
    ) -> Option<(TileKey, u32, i64)> {
        let level = self.points.filter(|_| self.carved)?;
        let (q, width) = self.column_place(&level, draw_rung, cell_rung, i, j);
        let (side, s) = (self.geom.side(), level.sub_bits());
        let (cx, cy) = (q[0] >> s, q[1] >> s);
        // The tiles whose channels list the column's cell first: none (the sea, most land), no further read.
        let near: Vec<(TileKey, &super::channel::ChannelTile)> = (cy.div_euclid(side) - 1
            ..=cy.div_euclid(side) + 1)
            .flat_map(|y| (cx.div_euclid(side) - 1..=cx.div_euclid(side) + 1).map(move |x| (x, y)))
            .filter_map(|(x, y)| {
                let key = TileKey {
                    face,
                    tx: x as i32,
                    ty: y as i32,
                };
                self.channels_at(key)
                    .filter(|ch| ch.reaches(q))
                    .map(|ch| (key, ch))
            })
            .collect();
        if near.is_empty() {
            return None;
        }
        let FineZ::Held(own) = self.z_raw(face, draw_rung, cell_rung, i, j) else {
            return None;
        };
        let own = self.steps_over_sea(own);
        let ground = |q: [i64; 2]| self.ground_steps(face, &level, q);
        let mut best: Option<(TileKey, u32, i64)> = None;
        for (key, ch) in near {
            if let Some((link, depth)) = ch.wet_link(q, width, own, &ground)
                && best.is_none_or(|b| depth > b.2)
            {
                best = Some((key, link, depth));
            }
        }
        best
    }

    /// The points' rule the book's river lists resolve by (the body's seed at the level's rung; [`Self::set_points_seed`]).
    #[must_use]
    pub fn points_level(&self) -> Option<super::points::Level> {
        self.points
    }

    /// A height (the reads' word, over the radius) as whole steps over the sea.
    fn steps_over_sea(&self, z: Gi) -> i64 {
        (z - self.sea).raw() >> LENGTH_BITS
    }

    /// ★ THE DRAWN GROUND AT A PLACE OF THE LEVEL'S CHART (sub-cell units), the channels uncut, steps over the sea — the finest
    /// column holding the place ([`Self::z_raw`] at rung 0), `None` where its tiles are not held (B344: a section's banks).
    fn ground_steps(&self, face: Face, level: &super::points::Level, q: [i64; 2]) -> Option<i64> {
        let shift = level.sub_bits() as i32 - i32::from(self.geom.level.rung());
        let cell = |v: i64| -> i32 {
            if shift >= 0 {
                (v >> shift) as i32
            } else {
                (v << -shift) as i32
            }
        };
        match self.z_raw(face, 0, 0, cell(q[0]), cell(q[1])) {
            FineZ::Held(z) => Some(self.steps_over_sea(z)),
            _ => None,
        }
    }

    /// A column's centre in the level's sub-cell places and its width (its draw rung's cell), sub-cell units.
    fn column_place(
        &self,
        level: &super::points::Level,
        draw_rung: u8,
        cell_rung: u8,
        i: i32,
        j: i32,
    ) -> ([i64; 2], i64) {
        let (rung, sub) = (i32::from(self.geom.level.rung()), level.sub_bits() as i32);
        let centre = |v: i32| {
            let shift = sub + i32::from(cell_rung) - rung - 1;
            if shift >= 0 {
                (2 * i64::from(v) + 1) << shift
            } else {
                (2 * i64::from(v) + 1) >> (-shift)
            }
        };
        let width_shift = i32::from(draw_rung) + sub - rung;
        (
            [centre(i), centre(j)],
            if width_shift >= 0 {
                1i64 << width_shift
            } else {
                1
            },
        )
    }

    /// The tile's river list, where it is held ([`FineBook::insert_rivers`]).
    #[must_use]
    pub fn rivers(&self, key: TileKey) -> Option<&[super::river_list::ListLink]> {
        self.tiles.get(&key)?.rivers.as_deref().map(Vec::as_slice)
    }

    /// ★ THE WATER AT THE SAMPLE NEAREST the centre of the cell `(i, j)` of `cell_rung` on `face`, for a read at
    /// `draw_rung`: that sample's level and share, never a blend — the IDENTITY a finer level's solve takes (the one-volume
    /// revision §3.4 item 5: a 16 m cell takes the 128 m water at its place).
    #[must_use]
    pub fn water(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineWater {
        self.water_read(face, draw_rung, cell_rung, (i, j), false)
    }

    /// ★ THE WATER A DRAWN PLACE READS — THE COLUMN RULE (the one-volume revision §3.4): the place takes the level of the
    /// water that holds the level's samples around it whole (the highest of the four samples bracketing its centre), and
    /// its share read between those four ([`blend_wet`]: a narrower river's tint follows the field, never a cell's square).
    /// The drawing then wets the place where its OWN smooth ground stands under that
    /// level, so the shore follows the ground's crossing of the level and never a sample's square. MEASURED before
    /// (2026-10-18, the owner's window at the basin lake: *"The shores squared"*): the nearest sample alone held a level
    /// only where its cell lay wholly under water, so every shore stepped along the cells — 128 m squares from afar, 16 m
    /// ones near. A solve reads only its level (the 16 m level's reach, `l2`), never its share, so no stored tile changes.
    #[must_use]
    pub fn shore_water(
        &self,
        face: Face,
        draw_rung: u8,
        cell_rung: u8,
        i: i32,
        j: i32,
    ) -> FineWater {
        let w = self.water_read(face, draw_rung, cell_rung, (i, j), true);
        self.with_rivers(w, face, draw_rung, cell_rung, i, j)
    }

    /// ★ THE NARROWER RIVERS A DRAWN COLUMN RESOLVES (R2): where no whole water holds the column, a channel whose water is at least
    /// as wide as the column answers [`FineWater::River`] where its water reaches and a dry share on its bank (the sheet draws the
    /// river there, so no tint); elsewhere the water map's answer stands (a narrower river the far form's tint).
    fn with_rivers(
        &self,
        w: FineWater,
        face: Face,
        draw_rung: u8,
        cell_rung: u8,
        i: i32,
        j: i32,
    ) -> FineWater {
        if !self.carved
            || !matches!(w, FineWater::Held { level, .. } if level == super::stitch::MISSING)
        {
            return w;
        }
        match self.channel_water(face, draw_rung, cell_rung, i, j) {
            // ★ B344: the level across the section (its lower bank's datum less the peak plus the stage), steps over the sea.
            super::channel::ChannelWater::Wet(level_steps) => FineWater::River { level_steps },
            super::channel::ChannelWater::Bank => FineWater::Held {
                level: super::stitch::MISSING,
                wet: 0,
            },
            super::channel::ChannelWater::None => w,
        }
    }

    /// [`Self::water`] (`around` false) and [`Self::shore_water`] (`around` true).
    fn water_read(
        &self,
        face: Face,
        draw_rung: u8,
        cell_rung: u8,
        (i, j): (i32, i32),
        around: bool,
    ) -> FineWater {
        let level = self.geom.level;
        if draw_rung > level.top_rung() {
            return FineWater::Outside;
        }
        let k = u32::from(draw_rung.saturating_sub(level.rung()));
        let half = Gi::new(1i64 << (NOISE_BITS - 1));
        let (x, tx) = sample_and_fraction(level.rung(), k, cell_rung, i);
        let (y, ty) = sample_and_fraction(level.rung(), k, cell_rung, j);
        // ★ ONE TILE HOLDS THE SQUARE (the speed step, 2026-10-20): the two-by-two square the read takes lies in one tile
        // most of the time, and that tile is looked up once — the same samples, the same key when it is not held.
        let square = self.one_tile(face, k, (x, y), 1).map(|(key, s)| {
            let held = self.tiles.get(&key).and_then(|h| {
                let at = k.checked_sub(h.lo)? as usize;
                let w = h.water.as_ref()?;
                Some((&w.level[at], &w.wet[at]))
            });
            (key, s, held)
        });
        // One sample's water: its level and share, or the key of the tile that holds it when that tile (or its water) is
        // not held.
        let at = |sx: i64, sy: i64| -> Result<(i32, i32), TileKey> {
            if let Some((key, s, held)) = square {
                let mask = (1i64 << s) - 1;
                let index = (((sy & mask) << s) | (sx & mask)) as usize;
                return held
                    .map(|(level, wet)| (level[index], wet[index]))
                    .ok_or(key);
            }
            let (key, index) = self.locate(face, k, sx, sy);
            self.tiles
                .get(&key)
                .and_then(|h| {
                    let at = k.checked_sub(h.lo)? as usize;
                    let w = h.water.as_ref()?;
                    Some((w.level[at][index], w.wet[at][index]))
                })
                .ok_or(key)
        };
        let nearest = match at(x + i64::from(tx >= half), y + i64::from(ty >= half)) {
            Ok(w) => w,
            Err(key) if self.never(key) => return FineWater::Outside,
            Err(key) => return FineWater::Missing(key),
        };
        if !around {
            return FineWater::Held {
                level: nearest.0,
                wet: nearest.1,
            };
        }
        let mut top = super::stitch::MISSING;
        let mut wets = [0i32; 4];
        for (n, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
            let (l, w) = match at(x + dx, y + dy) {
                Ok(lw) => lw,
                Err(key) if self.never(key) => return FineWater::Outside,
                Err(key) => return FineWater::Missing(key),
            };
            if w == super::tile::WET_FULL {
                top = top.max(l);
            }
            wets[n] = w;
        }
        FineWater::Held {
            level: top,
            wet: blend_wet(wets, tx, ty),
        }
    }

    /// The finest level the book holds of the tile `key`, if any.
    #[must_use]
    pub fn held_from(&self, key: TileKey) -> Option<u32> {
        self.tiles.get(&key).map(|h| h.lo)
    }

    /// ★ WHETHER THE TILE `key` HOLDS ITS LEVEL `k`'s FAR WORDS (ruling B399).
    #[must_use]
    pub fn holds_words(&self, key: TileKey, k: u32) -> bool {
        self.tiles
            .get(&key)
            .is_some_and(|h| words_of(h.lo, &h.words, k).is_some())
    }

    /// ★ A LEVEL'S FAR WORD AT A SAMPLE (ruling B399): the level-`k` cell `(x, y)` of `face`'s chart's word, by the read's own crossing
    /// rule (nought off the level's land); `None` where no held tile holds that level's words there.
    #[must_use]
    pub fn word_at(
        &self,
        face: Face,
        k: u32,
        x: i64,
        y: i64,
    ) -> Option<crate::plants::far_words::Word> {
        if k > self.geom.ts {
            return None;
        }
        let (key, index) = self.locate(face, k, x, y);
        let held = self.tiles.get(&key)?;
        words_of(held.lo, &held.words, k)?.get(index).copied()
    }

    /// ★ WHETHER THE TILE `key` HOLDS ITS LEVEL `k`'s RUN-ON FOLD (ruling B377).
    #[must_use]
    pub fn holds_runon(&self, key: TileKey, k: u32) -> bool {
        self.tiles
            .get(&key)
            .is_some_and(|h| fold_of(h.lo, &h.runon, k).is_some())
    }

    /// ★ A LEVEL'S RUN-ON FOLD AT A SAMPLE (ruling B377: a far copy's texel reads the canopy law over the distribution of the
    /// run-on under its cell): the level-`k` cell `(x, y)` of `face`'s chart's counts of its level-0 cells by run-on class, by the
    /// read's own crossing rule; `None` where no held tile holds that level's fold there.
    #[must_use]
    pub fn runon_at(&self, face: Face, k: u32, x: i64, y: i64) -> Option<[u32; CLASSES]> {
        if k > self.geom.ts {
            return None;
        }
        let (key, index) = self.locate(face, k, x, y);
        let held = self.tiles.get(&key)?;
        fold_of(held.lo, &held.runon, k)?
            .get(index)
            .map(|cell| cell.map(u32::from))
    }

    /// ★ THE TILE HOLDING A LEVEL'S SAMPLE (ruling B399: the far words' soil window reads its neighbours' cells): the tile whose
    /// level-`k` cells hold the sample `(x, y)` of `face`'s chart, by the read's own crossing rule (a sample past a face's edge in the
    /// face it falls on).
    #[must_use]
    pub fn key_at(&self, face: Face, k: u32, x: i64, y: i64) -> TileKey {
        self.locate(face, k.min(self.geom.ts), x, y).0
    }

    /// ★ A LEVEL'S WET SHARE (ruling B377: the far copies' dry share): the level-`k` sample `(x, y)` of `face`'s chart's wet share
    /// (0 ..= [`super::tile::WET_FULL`], the mean of its level-0 cells'); `None` where no held tile holds that level's water there.
    #[must_use]
    pub fn wet_at(&self, face: Face, k: u32, x: i64, y: i64) -> Option<i32> {
        if k > self.geom.ts {
            return None;
        }
        let (key, index) = self.locate(face, k, x, y);
        let held = self.tiles.get(&key)?;
        let at = k.checked_sub(held.lo)? as usize;
        held.water.as_ref()?.wet.get(at)?.get(index).copied()
    }

    /// Lets the tile `key` go (a host bounded in bytes); whether it was held.
    pub fn remove(&mut self, key: TileKey) -> bool {
        self.tiles.remove(&key).is_some()
    }

    /// Whether the tile `key` is held.
    #[must_use]
    pub fn holds(&self, key: TileKey) -> bool {
        self.tiles.contains_key(&key)
    }

    /// ★ THE READ: the fine ground a chunk at `draw_rung` draws, at the centre of the cell `(i, j)` of `cell_rung` on
    /// `face` (a column passes its own rung twice; a float direction passes rung 0's cell).
    #[must_use]
    pub fn z(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineZ {
        match self.z_raw(face, draw_rung, cell_rung, i, j) {
            FineZ::Held(z) if self.carved => {
                FineZ::Held(z - self.channel_cut(face, draw_rung, cell_rung, (i, j), z))
            }
            other => other,
        }
    }

    /// [`Self::z`] with no channel cut: the drawn ground the channels are cut into (their banks' datum reads it).
    fn z_raw(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineZ {
        let level = self.geom.level;
        if draw_rung > level.top_rung() {
            return FineZ::Outside;
        }
        let k = u32::from(draw_rung.saturating_sub(level.rung()));
        let (x, ta) = sample_and_fraction(level.rung(), k, cell_rung, i);
        let (y, tb) = sample_and_fraction(level.rung(), k, cell_rung, j);
        let mut words = [Gi::ZERO; 16];
        // ★ ONE TILE HOLDS THE WHOLE STENCIL (the speed step, 2026-10-20): the sixteen samples are read from that tile's
        // level directly — one lookup of the tile instead of sixteen, the same samples in the same order. MEASURED before:
        // the read was 11 % of a piece's build, most of it the sixteen lookups. A stencil across a tile's or the face's
        // edge reads sample by sample, by the chart's crossing rule.
        if let Some((key, s)) = self.one_tile(face, k, (x - 1, y - 1), 3) {
            let Some(at) = self
                .tiles
                .get(&key)
                .and_then(|h| h.levels.get(k.checked_sub(h.lo)? as usize))
            else {
                return if self.never(key) {
                    FineZ::Outside
                } else {
                    FineZ::Missing(key)
                };
            };
            let mask = (1i64 << s) - 1;
            for row in 0..4i64 {
                for col in 0..4i64 {
                    let (sx, sy) = (x + col - 1, y + row - 1);
                    let q = at[(((sy & mask) << s) | (sx & mask)) as usize];
                    words[(row * 4 + col) as usize] =
                        Gi::new(i64::from(q) * QUARTER_STEPS) << LENGTH_BITS;
                }
            }
            return FineZ::Held(catmull_rom_16(&words, ta, tb) + self.sea);
        }
        for row in 0..4i64 {
            for col in 0..4i64 {
                match self.sample(face, k, x + col - 1, y + row - 1) {
                    Ok(q) => {
                        words[(row * 4 + col) as usize] =
                            Gi::new(i64::from(q) * QUARTER_STEPS) << LENGTH_BITS
                    }
                    Err(key) if self.never(key) => return FineZ::Outside,
                    Err(key) => return FineZ::Missing(key),
                }
            }
        }
        FineZ::Held(catmull_rom_16(&words, ta, tb) + self.sea)
    }

    /// ★ A BLOCK OF THE READ (the speed work, 2026-10-23): [`Self::z`] of the columns `(i0 + a, j0 + b)` of `rung` on
    /// `face`, each its own rung read twice, in rows — where the block's stencils lie on the face and every tile they
    /// read is held (else `None`, and the reader reads column by column). Each sample is read once, and each column's sum
    /// along a sample row once for every column that shares it: [`catmull_rom_16`]'s sums in its own order, so a column
    /// answers [`Self::z`] to the bit. MEASURED before: the read was two thirds of the ground's detail map.
    #[must_use]
    pub fn z_block(
        &self,
        face: Face,
        rung: u8,
        (i0, j0): (i32, i32),
        (w, h): (usize, usize),
    ) -> Option<Vec<Gi>> {
        let level = self.geom.level;
        if (rung > level.top_rung()) | (w == 0) | (h == 0) {
            return None;
        }
        let k = u32::from(rung.saturating_sub(level.rung()));
        let along = |first: i32, count: usize| -> Vec<(i64, [Gi; 4])> {
            (0..count as i32)
                .map(|c| {
                    let (s, t) = sample_and_fraction(level.rung(), k, rung, first + c);
                    (s, weights(t))
                })
                .collect()
        };
        let (xs, ys) = (along(i0, w), along(j0, h));
        // The samples the stencils read: one before the first column's sample to two after the last's, on each axis.
        let (x_lo, y_lo) = (xs[0].0 - 1, ys[0].0 - 1);
        let (x_hi, y_hi) = (xs[w - 1].0 + 2, ys[h - 1].0 + 2);
        let n = i64::from(self.geom.n >> k);
        if (x_lo < 0) | (y_lo < 0) | (x_hi >= n) | (y_hi >= n) {
            return None;
        }
        let s = self.geom.ts - k;
        let mask = (1i64 << s) - 1;
        let sw = (x_hi - x_lo + 1) as usize;
        let mut words = Vec::with_capacity(sw * (y_hi - y_lo + 1) as usize);
        for sy in y_lo..=y_hi {
            let mut sx = x_lo;
            // A row's samples tile by tile: each tile looked up once a row.
            while sx <= x_hi {
                let key = TileKey {
                    face,
                    tx: (sx >> s) as i32,
                    ty: (sy >> s) as i32,
                };
                let at = self
                    .tiles
                    .get(&key)
                    .and_then(|t| t.levels.get(k.checked_sub(t.lo)? as usize))?;
                let last = x_hi.min((((sx >> s) + 1) << s) - 1);
                while sx <= last {
                    let q = at[(((sy & mask) << s) | (sx & mask)) as usize];
                    words.push(Gi::new(i64::from(q) * QUARTER_STEPS) << LENGTH_BITS);
                    sx += 1;
                }
            }
        }
        // Each column's sum along every sample row, then each column of the block across its four rows.
        let rows = (y_hi - y_lo + 1) as usize;
        let mut sums = Vec::with_capacity(w * rows);
        for &(x, wa) in &xs {
            let c = (x - 1 - x_lo) as usize;
            for r in 0..rows {
                let row = &words[r * sw + c..r * sw + c + 4];
                sums.push(catmull_rom_4(&[row[0], row[1], row[2], row[3]], &wa));
            }
        }
        let mut out = Vec::with_capacity(w * h);
        // ★ R2: the channels' cut where any tile the book holds has channels (a column as [`Self::z`] reads it).
        let carved = self.carved;
        for (b, &(y, wb)) in ys.iter().enumerate() {
            let r = (y - 1 - y_lo) as usize;
            for a in 0..w {
                let col = &sums[a * rows + r..a * rows + r + 4];
                let z = catmull_rom_4(&[col[0], col[1], col[2], col[3]], &wb) + self.sea;
                out.push(if carved {
                    z - self.channel_cut(face, rung, rung, (i0 + a as i32, j0 + b as i32), z)
                } else {
                    z
                });
            }
        }
        Some(out)
    }

    /// ★ A BLOCK OF THE SHORE'S READ (the speed work, 2026-10-23): [`Self::shore_water`] of the columns `(i0 + a, j0 + b)`
    /// of `rung` on `face`, each its own rung read twice, in rows — where the squares the block reads lie on the face and
    /// every tile they read holds its water (else `None`, and the reader reads column by column). Each sample is read
    /// once: a column takes its square's share between its four samples and the highest whole water of its square, as it
    /// does alone.
    #[must_use]
    pub fn shore_water_block(
        &self,
        face: Face,
        rung: u8,
        (i0, j0): (i32, i32),
        (w, h): (usize, usize),
    ) -> Option<Vec<FineWater>> {
        let level = self.geom.level;
        if (rung > level.top_rung()) | (w == 0) | (h == 0) {
            return None;
        }
        let k = u32::from(rung.saturating_sub(level.rung()));
        let along = |first: i32, count: usize| -> Vec<(i64, Gi)> {
            (0..count as i32)
                .map(|c| sample_and_fraction(level.rung(), k, rung, first + c))
                .collect()
        };
        let (xs, ys) = (along(i0, w), along(j0, h));
        // The samples the squares read: each column's sample and the one after it, on each axis.
        let (x_lo, y_lo) = (xs[0].0, ys[0].0);
        let (x_hi, y_hi) = (xs[w - 1].0 + 1, ys[h - 1].0 + 1);
        let n = i64::from(self.geom.n >> k);
        if (x_lo < 0) | (y_lo < 0) | (x_hi >= n) | (y_hi >= n) {
            return None;
        }
        let s = self.geom.ts - k;
        let mask = (1i64 << s) - 1;
        let sw = (x_hi - x_lo + 1) as usize;
        let mut samples = Vec::with_capacity(sw * (y_hi - y_lo + 1) as usize);
        for sy in y_lo..=y_hi {
            let mut sx = x_lo;
            // A row's samples tile by tile: each tile looked up once a row.
            while sx <= x_hi {
                let key = TileKey {
                    face,
                    tx: (sx >> s) as i32,
                    ty: (sy >> s) as i32,
                };
                let held = self.tiles.get(&key)?;
                let at = k.checked_sub(held.lo)? as usize;
                let water = held.water.as_ref()?;
                let (levels, wets) = (&water.level[at], &water.wet[at]);
                let last = x_hi.min((((sx >> s) + 1) << s) - 1);
                while sx <= last {
                    let index = (((sy & mask) << s) | (sx & mask)) as usize;
                    samples.push((levels[index], wets[index]));
                    sx += 1;
                }
            }
        }
        let at = |x: i64, y: i64| samples[(y - y_lo) as usize * sw + (x - x_lo) as usize];
        let mut out = Vec::with_capacity(w * h);
        for &(y, ty) in &ys {
            for &(x, tx) in &xs {
                let mut top = super::stitch::MISSING;
                let mut wets = [0i32; 4];
                for (n, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                    let (l, wet) = at(x + dx, y + dy);
                    if wet == super::tile::WET_FULL {
                        top = top.max(l);
                    }
                    wets[n] = wet;
                }
                out.push(FineWater::Held {
                    level: top,
                    wet: blend_wet(wets, tx, ty),
                });
            }
        }
        // ★ R2: the narrower rivers each column resolves, as [`Self::shore_water`] reads them.
        if self.carved {
            for (b, row) in out.chunks_mut(w).enumerate() {
                for (a, v) in row.iter_mut().enumerate() {
                    *v = self.with_rivers(*v, face, rung, rung, i0 + a as i32, j0 + b as i32);
                }
            }
        }
        Some(out)
    }

    /// ★ THE FINEST LEVEL'S SAMPLE (ruling B221: the client's wet ground reads the 16 m heights): the level-0 sample `(x, y)`
    /// of `face`'s chart in quarter metres over the sea, by the read's own crossing rule; `None` where the tile that holds it
    /// does not hold level 0.
    #[must_use]
    pub fn sample0(&self, face: Face, x: i64, y: i64) -> Option<i32> {
        self.sample(face, 0, x, y).ok()
    }

    /// ★ A LEVEL'S SAMPLE (B303: the plants' law reads the far copies where no finest level is held): the level-`k` sample
    /// `(x, y)` of `face`'s chart in quarter metres over the sea; `None` where no held tile holds that level there.
    #[must_use]
    pub fn sample_at(&self, face: Face, k: u32, x: i64, y: i64) -> Option<i32> {
        if k > self.geom.ts {
            return None;
        }
        self.sample(face, k, x, y).ok()
    }

    /// ★ THE FINEST LEVEL'S WATER (the beach lines: a beach begins at the sea's own cells): the level-0 sample `(x, y)` of
    /// `face`'s chart's water level in quarter metres over the sea ([`super::stitch::MISSING`] where no water holds it
    /// whole); `None` where the tile that holds it does not hold level 0 or its water.
    #[must_use]
    pub fn water0(&self, face: Face, x: i64, y: i64) -> Option<i32> {
        let (key, index) = self.locate(face, 0, x, y);
        let held = self.tiles.get(&key)?;
        let at = 0u32.checked_sub(held.lo)? as usize;
        Some(held.water.as_ref()?.level[at][index])
    }

    /// ★ THE FINEST LEVEL'S WET MARK (ruling B228: the river's ground is outside the hillslope soil law): the level-0 sample
    /// `(x, y)` of `face`'s chart's wet share — [`super::tile::WET_FULL`] where water holds it whole, a narrower river's share
    /// of the cell (its width over the cell's, in 255ths), nought where dry; `None` where the tile that holds it does not hold
    /// level 0 or its water.
    #[must_use]
    pub fn wet0(&self, face: Face, x: i64, y: i64) -> Option<i32> {
        let (key, index) = self.locate(face, 0, x, y);
        let held = self.tiles.get(&key)?;
        let at = 0u32.checked_sub(held.lo)? as usize;
        Some(held.water.as_ref()?.wet[at][index])
    }

    /// The level's cells along a face's edge (at its own rung).
    #[must_use]
    pub fn edge_cells(&self) -> i32 {
        self.geom.n
    }

    /// The level-`k` sample `(x, y)` of `face`'s chart in quarter metres over the sea, or the key of the tile that holds it
    /// when that tile is not held.
    fn sample(&self, face: Face, k: u32, x: i64, y: i64) -> Result<i32, TileKey> {
        let (key, index) = self.locate(face, k, x, y);
        self.tiles
            .get(&key)
            .and_then(|h| {
                let level = h.levels.get(k.checked_sub(h.lo)? as usize)?;
                level.get(index).copied()
            })
            .ok_or(key)
    }

    /// ★ THE TILE THAT HOLDS A WHOLE SQUARE OF SAMPLES (the speed step): the square from `(x0, y0)` to `(x0 + span,
    /// y0 + span)` of the level-`k` samples, when it lies on `face` and inside one tile — the tile's key and its side as a
    /// shift at level `k`; `None` when the square reaches past the face or across a tile's edge.
    fn one_tile(
        &self,
        face: Face,
        k: u32,
        (x0, y0): (i64, i64),
        span: i64,
    ) -> Option<(TileKey, u32)> {
        let n = i64::from(self.geom.n >> k);
        let s = self.geom.ts - k;
        let on_face = (x0 >= 0) & (y0 >= 0) & (x0 + span < n) & (y0 + span < n);
        let one = (x0 >> s == (x0 + span) >> s) & (y0 >> s == (y0 + span) >> s);
        (on_face & one).then(|| {
            (
                TileKey {
                    face,
                    tx: (x0 >> s) as i32,
                    ty: (y0 >> s) as i32,
                },
                s,
            )
        })
    }

    /// The tile that holds the level-`k` sample `(x, y)` of `face`'s chart, and the sample's index in that level: a
    /// sample off the face by the chart's one crossing rule, a cube corner's diagonal region the face's nearest cell.
    fn locate(&self, face: Face, k: u32, x: i64, y: i64) -> (TileKey, usize) {
        let n = self.geom.n >> k;
        let (x, y) = (
            x.clamp(-i64::from(n), 2 * i64::from(n)) as i32,
            y.clamp(-i64::from(n), 2 * i64::from(n)) as i32,
        );
        let (f, ci, cj) = match chart_cell(face, x, y, n) {
            Some(c) => (Face::from_index(c.face).unwrap_or(face), c.i, c.j),
            None => (face, x.clamp(0, n - 1), y.clamp(0, n - 1)),
        };
        let s = self.geom.ts - k;
        let mask = (1i32 << s) - 1;
        (
            TileKey {
                face: f,
                tx: ci >> s,
                ty: cj >> s,
            },
            (((cj & mask) << s) | (ci & mask)) as usize,
        )
    }

    /// ★ THE TILES A CHUNK READS: every finished tile the stencils of the chunk `(face, rung, x, y)`'s columns can read —
    /// its cells and its halo, the stencil's one sample before and two after, and one more each side (a halo column across
    /// a face's edge reads in its own face's chart). What a waiting chunk is named with; empty at a rung no fine level
    /// serves.
    #[must_use]
    pub fn tiles_of_chunk(&self, face: Face, rung: u8, x: i32, y: i32) -> Vec<TileKey> {
        let e = CHUNK_EDGE as i32;
        self.tiles_of_cells(face, rung, (x * e, y * e), e)
    }

    /// ★ THE TILES THAT A SQUARE OF CELLS READS (F8-17a, rule (z); ruling PH83; the step 1 plan's §3.127): the square of `side` cells of `rung` from the
    /// cell `first` on, as [`Self::tiles_of_chunk`] names those of a chunk, which is such a square.
    ///
    /// **Example.** A walker of the home planet stands where no 16 m tile is made yet. The square under that tile, 512 cells of 16 m wide, names the one
    /// tile of the 128 m level that the walker stands on meanwhile.
    #[must_use]
    pub fn tiles_of_cells(
        &self,
        face: Face,
        rung: u8,
        first: (i32, i32),
        side: i32,
    ) -> Vec<TileKey> {
        self.tiles_read(face, rung, (first, side), 1)
    }

    /// ★ THE TILES THAT THE GROUND IN A SQUARE OF CELLS IS READ FROM, AND NO OTHER ONE (F8-17a, rule (t); ruling PH83; the step 1 plan's §3.127): the
    /// tiles that [`Self::z`] can say are missing for the `side` by `side` cells of `rung` from the cell `first` on.
    ///
    /// **Example.** A ship is parked ten metres from the edge of a 16 m tile. Its belly lies over that tile alone, but the ground there bends over the
    /// samples of the next one too: the ship needs both.
    #[must_use]
    pub fn tiles_under(&self, face: Face, rung: u8, first: (i32, i32), side: i32) -> Vec<TileKey> {
        self.tiles_read(face, rung, (first, side), 0)
    }

    /// ★ THE TILES THAT THE RIVERS OF A SQUARE OF CELLS READ BESIDE THOSE (F8-17a, rule (w); ruling PH83; the step 1 plan's §3.127): the ones whose channels
    /// reach the `side` by `side` cells of one metre from the cell `first` on ([`CHANNEL_RING`]), and the ones in which a bank of such a channel can lie
    /// ([`super::channel`]), for the channels that are held now. With [`Self::tiles_under`] they are all that the ground there hangs on: no other tile that comes or
    /// leaves moves it. (One that comes can bring a channel, and that one has banks: so this is asked again then.) Each of the level's cells is asked by itself, so a
    /// square names what its cells name.
    ///
    /// **Example.** A creek opens into a river of three hundred metres, a hundred metres from the end of a 16 m tile. The creek's bed is cut under the lower one
    /// of the river's banks, and that one lies in the next tile.
    #[must_use]
    pub fn rivers_under(&self, face: Face, first: (i32, i32), side: i32) -> Vec<TileKey> {
        let mut keys = BTreeSet::new();
        let _ = self.any_river_under(face, first, side, &mut |key| {
            keys.insert(key);
            false
        });
        keys.into_iter().collect()
    }

    /// ★ Whether `is` holds for one of the tiles of [`Self::rivers_under`]: they are asked one by one, some of them more than once, up to the first yes. (A floor
    /// asks this in each step while a tile is on its way anywhere.)
    pub fn any_river_under(
        &self,
        face: Face,
        first: (i32, i32),
        side: i32,
        is: &mut dyn FnMut(TileKey) -> bool,
    ) -> bool {
        let (rung, end) = (self.geom.level.rung(), i64::from(self.geom.n) - 1);
        let cells = |first: i32| i64::from(first >> rung)..=i64::from((first + side - 1) >> rung);
        let (along, across) = (cells(first.0), cells(first.1));
        let tiles = |cells: &std::ops::RangeInclusive<i64>| {
            let tile = |cell: i64| (cell.clamp(0, end) >> self.geom.ts) as i32;
            tile(cells.start() - CHANNEL_RING)..=tile(cells.end() + CHANNEL_RING)
        };
        let mut channels: Vec<&super::channel::ChannelTile> = Vec::new();
        for (tx, ty) in tiles(&across).flat_map(|ty| tiles(&along).map(move |tx| (tx, ty))) {
            let key = TileKey { face, tx, ty };
            if is(key) {
                return true;
            }
            channels.extend(self.channels_at(key));
        }
        if channels.is_empty() {
            return false;
        }
        let mut cells = across.flat_map(|y| along.clone().map(move |x| [x, y]));
        cells.any(|cell| {
            let reaches = channels.iter().filter_map(|c| c.around(cell, cell));
            // (From the cell of a column to the one in which its bank lies.)
            let Some(far) = reaches.map(|(reach, _)| reach - 1).max() else {
                return false;
            };
            let [x, y] = cell.map(|v| ((v - far) << rung) as i32);
            let banks = self.tiles_under(face, 0, (x, y), ((2 * far + 1) << rung) as i32);
            banks.into_iter().any(&mut *is)
        })
    }

    /// The tiles of a square of cells, with `halo` cells round it, and as many samples more on each side.
    fn tiles_read(
        &self,
        face: Face,
        rung: u8,
        (first, side): ((i32, i32), i32),
        halo: i32,
    ) -> Vec<TileKey> {
        let level = self.geom.level;
        if rung > level.top_rung() {
            return Vec::new();
        }
        let k = u32::from(rung.saturating_sub(level.rung()));
        let sample = |cell: i32| sample_and_fraction(level.rung(), k, rung, cell).0;
        let more = i64::from(halo);
        let lo = |first: i32| sample(first - halo) - 1 - more;
        let hi = |first: i32| sample(first + side - 1 + halo) + 2 + more;
        let (x0, x1) = (lo(first.0), hi(first.0));
        let (y0, y1) = (lo(first.1), hi(first.1));
        let n = i64::from(self.geom.n >> k);
        let s = self.geom.ts - k;
        let mut keys = BTreeSet::new();
        // On the face: the tiles over the rectangle clipped to it.
        for ty in (y0.max(0) >> s)..=(y1.min(n - 1) >> s) {
            for tx in (x0.max(0) >> s)..=(x1.min(n - 1) >> s) {
                keys.insert(TileKey {
                    face,
                    tx: tx as i32,
                    ty: ty as i32,
                });
            }
        }
        // Past the face's edges: each sample by the chart's crossing rule — walked only for a chunk whose samples reach
        // past an edge (the lane asks again every frame while a tile is missing, for the chunk and each parent).
        // ★ (F8-17a, rule (w): a row of samples past an edge is a row of the next face, so its tiles show at its two ends and where a tile begins or ends: those
        // samples are asked. The square round a wide river's bank has a hundred thousand.)
        if (x0 < 0) | (x1 >= n) | (y0 < 0) | (y1 >= n) {
            let last = (1i64 << s) - 1;
            let shows = |lo: i64, hi: i64| {
                let is_end = move |v: &i64| (*v == lo) | (*v == hi);
                (lo..=hi).filter(move |v| is_end(v) | (v & last == 0) | (v & last == last))
            };
            for sy in shows(y0, y1) {
                for sx in shows(x0, x1) {
                    if (sx < 0) | (sx >= n) | (sy < 0) | (sy >= n) {
                        keys.insert(self.locate(face, k, sx, sy).0);
                    }
                }
            }
        }
        keys.into_iter().collect()
    }

    /// Whether every tile of `keys` is held at the level a chunk at `rung` reads (its level or a finer one).
    #[must_use]
    pub fn holds_all(&self, keys: &[TileKey], rung: u8) -> bool {
        let k = u32::from(rung.saturating_sub(self.geom.level.rung()));
        // ★ (ruling B398: a tile that never comes is no wait.)
        keys.iter()
            .all(|key| self.tiles.get(key).is_some_and(|h| h.lo <= k) || self.never(*key))
    }
}

/// ★ A MACRO FIELD WITH ITS FINE GROUND (B2; ruling B95): the one field a chunk and the shard's ground read on a body
/// where the fine levels apply — every macro word from `inner` (the whole artifact, its tiles, or a pyramid level), the
/// fine ground from the 128 m book, and under the 16 m level's top rung from the 16 m book when the field carries one.
///
/// **Example.** The client's chunk at rung 9 over the belt reads the artifact's tiles for the rock province and the 128 m
/// book's 512 m means for its height; the chunk at rung 2 under a walker's feet reads the 16 m book's raster by the curve.
#[derive(Clone)]
pub struct FineField {
    pub inner: Arc<dyn ZField + Send + Sync>,
    pub book: Arc<FineBook>,
    /// The finer level's book (the 16 m level), read for the rungs it serves; `None` reads the 128 m book alone.
    pub finer: Option<Arc<FineBook>>,
}

impl ZField for FineField {
    fn z_m(&self, node: u32) -> Option<i16> {
        self.inner.z_m(node)
    }
    fn level(&self) -> u32 {
        self.inner.level()
    }
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.inner.water_facies(node)
    }
    fn province(&self, node: u32) -> Option<u8> {
        self.inner.province(node)
    }
    fn water_side(&self, node: u32) -> Option<Side> {
        self.inner.water_side(node)
    }
    /// ★ THE FINEST LEVEL THAT HOLDS THE READ (ruling B95): the 16 m ground where the 16 m level serves the rung and its
    /// tiles are here, else the 128 m ground — so a reader of a rung's field (the eye's ground, a vertex's coarser
    /// surface) never falls to the 8 km ground where a 16 m tile is still on its way. A chunk is only built on the 16 m
    /// ground once every 16 m tile its stencils read is here, so this read never mixes the levels inside a chunk.
    fn fine_z(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineZ {
        if let Some(f) = self
            .finer
            .as_ref()
            .filter(|f| draw_rung <= f.level().top_rung())
            && let held @ FineZ::Held(_) = f.z(face, draw_rung, cell_rung, i, j)
        {
            return held;
        }
        self.book.z(face, draw_rung, cell_rung, i, j)
    }
    /// ★ THE BLOCK BY THE SAME CHOICE: the 16 m book's block where it serves the rung and holds every column, else the
    /// 128 m book's where the 16 m level does not serve the rung. A block the 16 m level holds only in part is read column
    /// by column, where each column makes its own choice.
    fn fine_z_block(
        &self,
        face: Face,
        rung: u8,
        first: (i32, i32),
        size: (usize, usize),
    ) -> Option<Vec<Gi>> {
        match self.finer.as_ref().filter(|f| rung <= f.level().top_rung()) {
            Some(f) => f.z_block(face, rung, first, size),
            None => self.book.z_block(face, rung, first, size),
        }
    }
    /// ★ THE WATER'S BLOCK BY THE SAME CHOICE as the water's read: the 16 m book's where it serves the rung and holds every
    /// column, else the 128 m book's where the 16 m level does not serve it.
    fn fine_water_block(
        &self,
        face: Face,
        rung: u8,
        first: (i32, i32),
        size: (usize, usize),
    ) -> Option<Vec<FineWater>> {
        match self.finer.as_ref().filter(|f| rung <= f.level().top_rung()) {
            Some(f) => f.shore_water_block(face, rung, first, size),
            None => self.book.shore_water_block(face, rung, first, size),
        }
    }
    /// ★ THE FINEST LEVEL'S WATER (slice W2): the 16 m book's where it serves the rung and holds the place, else the 128 m
    /// book's — the same level the ground's read takes, so the water and the ground it lies on come from one tile.
    /// ★ A NARROWER RIVER'S OWN WATER PASSES TOO (R2, 2026-12-02): the 16 m book answers [`FineWater::River`] where its channels
    /// resolve the column, and only that book holds the river lists — MEASURED before, the read kept the 16 m answer only when
    /// it was `Held`, so every creek's water fell to the 128 m book's dry answer and the client's sheet drew none of them.
    fn fine_water(&self, face: Face, draw_rung: u8, cell_rung: u8, i: i32, j: i32) -> FineWater {
        if let Some(f) = self
            .finer
            .as_ref()
            .filter(|f| draw_rung <= f.level().top_rung())
            && let held @ (FineWater::Held { .. } | FineWater::River { .. }) =
                f.shore_water(face, draw_rung, cell_rung, i, j)
        {
            return held;
        }
        self.book.shore_water(face, draw_rung, cell_rung, i, j)
    }
}

/// The bits of each axis's fraction [`blend_wet`] weighs by.
const BLEND_BITS: u32 = 16;

/// ★ A NARROWER RIVER'S SHARE BETWEEN ITS FOUR SAMPLES (rulings B233, B58; the alluvial fill's renders, 2026-11-16): the
/// shares of the samples `(x, y)`, `(x + 1, y)`, `(x, y + 1)`, `(x + 1, y + 1)` read bilinearly at the fractions `tx`, `ty`
/// past the first, rounded to the share's unit — the field's own reading between its samples, as the wet ground reads its
/// index (`vd_client::wet`). MEASURED before: the nearest sample's share tinted each 16 m cell whole, so on the filled
/// plains (platform 2, 200 m up) a river narrower than a cell drew as a staircase of 16 m squares, and from afar as 128 m
/// ones. A solve never reads it ([`FineBook::water`] keeps the nearest sample, the identity a finer level takes).
fn blend_wet(w: [i32; 4], tx: Gi, ty: Gi) -> i32 {
    let one = 1i64 << BLEND_BITS;
    let (fx, fy) = (
        tx.raw() >> (NOISE_BITS - BLEND_BITS),
        ty.raw() >> (NOISE_BITS - BLEND_BITS),
    );
    let sum = i64::from(w[0]) * (one - fx) * (one - fy)
        + i64::from(w[1]) * fx * (one - fy)
        + i64::from(w[2]) * (one - fx) * fy
        + i64::from(w[3]) * fx * fy;
    ((sum + (1i64 << (2 * BLEND_BITS - 1))) >> (2 * BLEND_BITS)) as i32
}

/// ★ THE CHANNELS OF A TILE'S RIVER LIST (R2, [`super::channel::ChannelTile::build`]): the tile `key` of the level `geom` under
/// the points' rule `points` (the body's seed at the level's rung, [`FineBook::points_level`]); none without the rule or where
/// the list carves nothing. A function of its inputs alone, so a host builds it where it stands — on a worker, beside the
/// tile's decode — and hands it to [`FineBook::insert_rivers_built`].
#[must_use]
pub fn channels_of(
    points: Option<&super::points::Level>,
    geom: LevelGeom,
    key: TileKey,
    links: &[super::river_list::ListLink],
) -> Option<super::channel::ChannelTile> {
    points.and_then(|level| {
        super::channel::ChannelTile::build(
            links,
            level,
            key,
            geom.side(),
            CHANNEL_RING,
            f64::from(1u32 << geom.level.rung()),
        )
    })
}

/// The level-`k` sample of a level at `rung` at or before the centre of cell `i` of `cell_rung` along one axis, and the
/// fraction past it at [`NOISE_BITS`]: the centre in half rung-0 cells less the first sample's, by the samples' spacing
/// as a shift.
#[must_use]
pub fn sample_and_fraction(rung: u8, k: u32, cell_rung: u8, i: i32) -> (i64, Gi) {
    let bits = u32::from(rung) + 1 + k;
    let centre = (i64::from(i) << (u32::from(cell_rung) + 1)) + (1i64 << cell_rung);
    let rel = centre - (1i64 << (bits - 1));
    (
        rel >> bits,
        Gi::new((rel & ((1i64 << bits) - 1)) << (NOISE_BITS - bits)),
    )
}

/// A field that answers ONE fine read everywhere over a level macro field: the column's and the float read's tests
/// stand a chunk on it.
#[cfg(test)]
pub(crate) mod test_field {
    use super::FineZ;
    use crate::artifact::{Side, ZField};
    use vd_seed::bend::Face;

    pub(crate) struct OneFineRead(pub FineZ);

    impl ZField for OneFineRead {
        fn z_m(&self, _node: u32) -> Option<i16> {
            Some(0)
        }
        fn water_facies(&self, _node: u32) -> Option<(i16, u8)> {
            None
        }
        fn province(&self, _node: u32) -> Option<u8> {
            None
        }
        fn water_side(&self, _node: u32) -> Option<Side> {
            None
        }
        fn fine_z(&self, _face: Face, _draw_rung: u8, _cell_rung: u8, _i: i32, _j: i32) -> FineZ {
            self.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::home::home_planet;

    /// A quarter-metre word in the height's unit.
    fn gap(q: i64) -> Gi {
        Gi::new(q * QUARTER_STEPS) << LENGTH_BITS
    }

    /// ★ A NARROWER RIVER'S SHARE between its four samples: each sample's own at its corner, their mean at the middle,
    /// the edge's two alone along it, rounded to the share's unit.
    #[test]
    fn a_narrower_rivers_share_reads_bilinearly_between_its_four_samples() {
        let f = |q: i64| Gi::new(q << (NOISE_BITS - 2));
        let w = [200, 40, 0, 100];
        assert_eq!(blend_wet(w, f(0), f(0)), 200);
        assert_eq!(blend_wet(w, Gi::new((1 << NOISE_BITS) - 1), f(0)), 40);
        assert_eq!(blend_wet(w, f(0), Gi::new((1 << NOISE_BITS) - 1)), 0);
        assert_eq!(blend_wet(w, f(2), f(2)), 85);
        assert_eq!(blend_wet(w, f(2), f(0)), 120);
        assert_eq!(blend_wet(w, f(1), f(2)), 93);
    }

    #[test]
    fn a_cell_centre_finds_the_sample_before_it_and_the_fraction_past_it() {
        // A rung-7 cell and a rung-12 cell stand on their own samples.
        assert_eq!(sample_and_fraction(7, 0, 7, 5), (5, Gi::ZERO));
        assert_eq!(sample_and_fraction(7, 5, 12, 3), (3, Gi::ZERO));
        // Rung 0's cell 64 stands half a metre past sample 0's centre (64 m): 1/256 of a 128 m cell.
        assert_eq!(sample_and_fraction(7, 0, 0, 64), (0, Gi::new(1 << 20)));
        // The face's first metre lies before sample 0: sample −1, 129/256 past it; at level 2, 513/1024.
        assert_eq!(sample_and_fraction(7, 0, 0, 0), (-1, Gi::new(129 << 20)));
        assert_eq!(sample_and_fraction(7, 2, 0, 0), (-1, Gi::new(513 << 18)));
    }

    #[test]
    fn the_book_refuses_cells_that_do_not_nest_and_tiles_too_small_for_their_levels() {
        let body = home_planet();
        let n = body.ladder().n;
        // A node of one cell: rung 7's cells do not nest in it.
        let one = MacroLattice::with_edge(&body, n).expect("a lattice");
        assert_eq!(FineBook::new(FineLevel::L1, &body, &one, 0), None);
        // A node of 128 cells: one rung-7 cell a node, an 8-cell tile, too small for five mean levels.
        let small = MacroLattice::with_edge(&body, n >> 7).expect("a lattice");
        assert_eq!(FineBook::new(FineLevel::L1, &body, &small, 0), None);
        // The home planet's own lattice: 512-cell tiles.
        let lattice = MacroLattice::of(&body).expect("a lattice");
        assert_eq!(
            FineBook::new(FineLevel::L1, &body, &lattice, 0)
                .expect("a book")
                .side(),
            512
        );
    }

    /// The levels of tile `(tx, ty)` of face 0 over a global plane: the raster `4·(X + 2Y)` quarters at rung-7 cell
    /// `(X, Y)`, level `k` the stated plane `1000·k + 3·X_k + 5·Y_k` at its own cell `(X_k, Y_k)`.
    fn plane(tx: i32, ty: i32) -> Vec<Vec<i32>> {
        (0..=MEAN_LEVELS)
            .map(|k| {
                let s = 512i32 >> k;
                (0..s * s)
                    .map(|c| {
                        let (x, y) = (tx * s + (c & (s - 1)), ty * s + (c >> (9 - k)));
                        if k == 0 {
                            4 * (x + 2 * y)
                        } else {
                            1_000 * k as i32 + 3 * x + 5 * y
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_held_tile_reads_its_samples_its_means_and_the_curve_between_and_names_a_missing_neighbour()
    {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let sea_m = -100i16;
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, sea_m).expect("a book");
        let face = Face::from_index(0).expect("a face");
        for ty in 3..=5 {
            for tx in 2..=4 {
                assert!(book.insert(TileKey { face, tx, ty }, plane(tx, ty)));
            }
        }
        let sea = Gi::new(i64::from(sea_m) * STEPS_PER_M) << LENGTH_BITS;
        // A rung-7 column on tile (3, 4) reads its own sample.
        let (i, j) = (3 * 512 + 10, 4 * 512 + 20);
        assert_eq!(
            book.z(face, 7, 7, i, j),
            FineZ::Held(gap(i64::from(4 * (i + 2 * j))) + sea)
        );
        // A rung-12 column reads level 5's mean at its own cell.
        let (i, j) = (3 * 16 + 2, 4 * 16 + 5);
        assert_eq!(
            book.z(face, 12, 12, i, j),
            FineZ::Held(gap(i64::from(5_000 + 3 * i + 5 * j)) + sea)
        );
        // A rung-3 column reads the curve between the raster's samples: a plane, within a millimetre.
        let (i, j) = (24_576 + 1_003, 32_768 + 2_007);
        let (x256, y256) = (i64::from(i) * 16 + 8 - 128, i64::from(j) * 16 + 8 - 128);
        let want = Gi::new((x256 + 2 * y256) << 27) + sea;
        let FineZ::Held(got) = book.z(face, 3, 3, i, j) else {
            panic!("held")
        };
        assert!(
            (got - want).raw().abs() < 1 << 25,
            "{got:?} against {want:?}"
        );
        // A column at tile (4, 4)'s east edge needs tile (5, 4), which the book does not hold.
        assert_eq!(
            book.z(face, 7, 7, 5 * 512 - 1, 4 * 512 + 100),
            FineZ::Missing(TileKey { face, tx: 5, ty: 4 })
        );
        // ★ (ruling B398) A tile the far ground's record leaves out never comes: its column reads the field under the fine
        // ground and no chunk waits for it; a solved tile not held yet is still awaited.
        let missing = TileKey { face, tx: 5, ty: 4 };
        let mut solved = super::super::far::SolvedTiles::new(
            lattice.edge >> super::super::level::FineLevel::L1.tile_nodes_shift(),
        );
        for ty in 3..=5 {
            for tx in 2..=4 {
                solved.insert(TileKey { face, tx, ty });
            }
        }
        let mut told = book.clone();
        told.set_solved(Some(Arc::new(solved.clone())));
        assert_eq!(
            told.z(face, 7, 7, 5 * 512 - 1, 4 * 512 + 100),
            FineZ::Outside
        );
        assert!(told.holds_all(&[missing], 7));
        assert!(!book.holds_all(&[missing], 7));
        solved.insert(missing);
        told.set_solved(Some(Arc::new(solved)));
        assert_eq!(
            told.z(face, 7, 7, 5 * 512 - 1, 4 * 512 + 100),
            FineZ::Missing(missing)
        );
        assert!(!told.holds_all(&[missing], 7));
        // Rung 13 reads the node's row: no fine level serves it.
        assert_eq!(book.z(face, 13, 13, 0, 0), FineZ::Outside);
        // ★ The book holds nine tiles, each its levels' samples (no water, fold or rivers here).
        let one: usize = plane(3, 4).iter().map(Vec::len).sum::<usize>() * 4;
        assert_eq!(book.held(), (9, 9 * one));
        // ★ B221: the level-0 sample itself, and none where its tile is not held; the level's cells along the face's edge.
        let (i, j) = (3 * 512 + 10, 4 * 512 + 20);
        assert_eq!(
            book.sample0(face, i64::from(i), i64::from(j)),
            Some(4 * (i + 2 * j))
        );
        assert_eq!(book.sample0(face, 5 * 512, 4 * 512), None);
        assert_eq!(book.edge_cells().rem_euclid(512), 0);
    }

    /// ★ THE GROUND AS A BODY STANDS ON IT (F8-17a, rule (s); ruling PH83; the step 1 plan's §3.127): a tile that holds its finest heights alone answers
    /// each column of its own rung and of every finer one with the number that the whole tile gives; at a coarser rung it is missing. It takes three
    /// quarters of the memory. It takes the place of what was held of the tile. Heights of another count change nothing.
    #[test]
    fn a_tile_of_its_finest_heights_alone_reads_as_the_whole_one() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let new = || FineBook::new(FineLevel::L1, &body, &lattice, -100).expect("a book");
        let (mut whole, mut ground) = (new(), new());
        let face = Face::from_index(0).expect("a face");
        for (tx, ty) in [(2, 4), (3, 4)] {
            let key = TileKey { face, tx, ty };
            assert!(whole.insert(key, plane(tx, ty)));
            assert!(ground.insert(key, plane(tx, ty)));
            assert!(ground.insert_ground(key, plane(tx, ty).swap_remove(0)));
            assert!(!ground.insert_ground(key, vec![0; 512]), "a row alone");
        }
        let missing = FineZ::Missing(TileKey { face, tx: 3, ty: 4 });
        for rung in 0..=8 {
            // (Inside the tile, and beside its western neighbour.)
            for x in [3 * 512 + 40, 3 * 512] {
                let cell = |c: i32| (c << 7) >> rung;
                let read = |book: &FineBook| book.z(face, rung, rung, cell(x), cell(4 * 512 + 90));
                let answer = read(&whole);
                assert!(matches!(answer, FineZ::Held(_)), "{rung}");
                let expected = if rung <= 7 { answer } else { missing };
                let is_beside = (rung == 8) & (x == 3 * 512);
                assert_eq!(read(&ground) == expected, !is_beside, "{rung} {x}");
            }
        }
        let [(_, whole), (_, ground)] = [whole.held(), ground.held()];
        assert_eq!(ground, 2 * 4 * 512 * 512);
        assert!(ground * 5 < whole * 4, "{ground} of {whole} bytes");
    }

    /// ★ A BLOCK READS WHAT ITS COLUMNS READ, TO THE BIT (the speed work, 2026-10-23): over a raster with no plane in
    /// it, a block of columns at the raster's own rung, at a finer rung on the curve between its samples, across a tile's
    /// edge, and at a coarser rung's means answers every column's own read; a block whose stencils reach a tile not held,
    /// past the face, or a rung no fine level serves answers nothing, and an empty block nothing.
    #[test]
    fn a_block_of_columns_reads_what_each_column_reads_alone() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, -40).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let rough = |tx: i32, ty: i32| -> Vec<Vec<i32>> {
            (0..=MEAN_LEVELS)
                .map(|k| {
                    let s = 512i32 >> k;
                    (0..s * s)
                        .map(|c| {
                            let (x, y) = (tx * s + (c & (s - 1)), ty * s + (c >> (9 - k)));
                            let h = (x as i64 * 7_919) ^ (y as i64 * 104_729) ^ (i64::from(k) * 31);
                            (h.rem_euclid(9_000) - 4_500) as i32
                        })
                        .collect()
                })
                .collect()
        };
        for ty in 3..=5 {
            for tx in 2..=4 {
                assert!(book.insert(TileKey { face, tx, ty }, rough(tx, ty)));
            }
        }
        let alone = |rung: u8, (i0, j0): (i32, i32), (w, h): (usize, usize)| -> Vec<Gi> {
            (0..h as i32)
                .flat_map(|b| (0..w as i32).map(move |a| (a, b)))
                .map(|(a, b)| match book.z(face, rung, rung, i0 + a, j0 + b) {
                    FineZ::Held(z) => z,
                    other => panic!("held: {other:?}"),
                })
                .collect()
        };
        for (rung, first, size) in [
            (7u8, (3 * 512 + 10, 4 * 512 + 20), (40, 30)),
            (7, (3 * 512 + 490, 4 * 512 + 500), (30, 25)),
            (3, ((3 * 512 + 100) << 4, (4 * 512 + 60) << 4), (130, 66)),
            (9, (3 * 128 + 5, 4 * 128 + 7), (64, 64)),
        ] {
            assert_eq!(
                book.z_block(face, rung, first, size),
                Some(alone(rung, first, size)),
                "rung {rung} from {first:?}"
            );
        }
        // Tile (5, 4) is not held; a block at the face's first sample reaches past the face; rung 13 is the rows'.
        assert_eq!(
            book.z_block(face, 7, (5 * 512 - 4, 4 * 512 + 100), (10, 10)),
            None
        );
        assert_eq!(book.z_block(face, 7, (0, 0), (4, 4)), None);
        assert_eq!(book.z_block(face, 13, (0, 0), (4, 4)), None);
        assert_eq!(book.z_block(face, 7, (3 * 512, 4 * 512), (0, 4)), None);
    }

    /// ★ THE CHANNELS CUT EVERY READ ALIKE (R2, G-RIVER-SAME on one host): with a river list held and the body's seed stated, a
    /// block of columns reads what each column reads to the bit, at the finest rung, at the level's own and at a coarser one; a
    /// column on the river is cut, one far from it is not; a book without the seed reads today's ground.
    #[test]
    fn the_channels_cut_every_read_alike() {
        use crate::fine::river_list::{LENGTH_UNIT_M, ListLink, ListPoint, class_of};
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let face = Face::from_index(0).expect("a face");
        let flat = || -> Vec<Vec<i32>> {
            (0..=MEAN_LEVELS)
                .map(|k| vec![400; (512usize >> k) * (512usize >> k)])
                .collect()
        };
        let mut plain = FineBook::new(FineLevel::L1, &body, &lattice, -40).expect("a book");
        let mut book = plain.clone();
        book.set_points_seed(body.seed());
        for ty in 3..=5 {
            for tx in 2..=4 {
                assert!(plain.insert(TileKey { face, tx, ty }, flat()));
                assert!(book.insert(TileKey { face, tx, ty }, flat()));
            }
        }
        // A river 40 m wide and 1 m deep at bankfull along row 4·512 + 200 of the middle tile, a link a cell.
        let j = 4 * 512 + 200;
        let links: Vec<ListLink> = (3 * 512 - 1..4 * 512 + 1)
            .map(|i| ListLink {
                from: ListPoint {
                    face: 0,
                    i,
                    j,
                    k: 0,
                },
                to: ListPoint {
                    face: 0,
                    i: i + 1,
                    j,
                    k: 0,
                },
                width: class_of(40.0, LENGTH_UNIT_M),
                depth: class_of(1.0, LENGTH_UNIT_M),
                thalweg_cm: 0,
                stage: class_of(0.4, LENGTH_UNIT_M),
                speed: 300,
                d50: 400,
                state: 0,
            })
            .collect();
        let middle = TileKey { face, tx: 3, ty: 4 };
        // ★ B360: the channels a host builds off its tick ([`channels_of`]) are the ones a book's first read builds.
        let mut built = book.clone();
        let geom = LevelGeom::of(FineLevel::L1, &body, &lattice).expect("a geometry");
        let channels = channels_of(book.points_level().as_ref(), geom, middle, &links);
        assert_eq!(channels_of(None, geom, middle, &links), None);
        let far = TileKey { face, tx: 9, ty: 9 };
        assert!(!built.insert_rivers_built(far, links.clone(), channels.clone()));
        assert!(!book.insert_rivers(far, links.clone()));
        assert!(built.insert_rivers_built(middle, links.clone(), channels.clone()));
        assert!(book.insert_rivers(middle, links.clone()));
        assert!(plain.insert_rivers(middle, links));
        let read = |b: &FineBook, rung: u8, i: i32, j: i32| match b.z(face, rung, rung, i, j) {
            FineZ::Held(z) => z,
            other => panic!("held: {other:?}"),
        };
        for (rung, first, size) in [
            (3u8, ((3 * 512 + 100) << 4, (j - 3) << 4), (40, 96)),
            (7, (3 * 512 + 100, j - 6), (20, 12)),
            (9, (3 * 128 + 20, (j >> 2) - 3), (8, 6)),
        ] {
            let alone: Vec<Gi> = (0..size.1 as i32)
                .flat_map(|b| (0..size.0 as i32).map(move |a| (a, b)))
                .map(|(a, b)| read(&book, rung, first.0 + a, first.1 + b))
                .collect();
            assert_eq!(
                built.z_block(face, rung, first, size),
                Some(alone.clone()),
                "rung {rung}, built off the book"
            );
            assert_eq!(
                book.z_block(face, rung, first, size),
                Some(alone),
                "rung {rung}"
            );
        }
        assert_eq!(book.channels_at(middle), channels.as_ref());
        // The river's own cells at 8 m columns: some column across the river is cut by most of its 1.5 m peak; 200 m away none.
        let deepest = ((j << 4) - 16..(j << 4) + 32)
            .map(|jj| {
                read(&plain, 3, (3 * 512 + 200) << 4, jj) - read(&book, 3, (3 * 512 + 200) << 4, jj)
            })
            .max()
            .expect("columns");
        assert!(
            deepest > Gi::new(STEPS_PER_M) << LENGTH_BITS,
            "the river's cut"
        );
        assert_eq!(
            read(&book, 3, (3 * 512 + 200) << 4, (j + 25) << 4),
            read(&plain, 3, (3 * 512 + 200) << 4, (j + 25) << 4)
        );
    }

    /// ★ THE HELD FAR WORDS (ruling B399): a far tile's levels 2–5 with their words read back at their cells (across nothing: the
    /// tile's own chart); a finer level arriving without words keeps the coarser words; a tile held without words takes them from
    /// levels that carry them; a level or a tile not held reads none; words of another size than their level are refused.
    #[test]
    fn a_held_tile_keeps_its_far_words() {
        use super::super::tile::WaterLevels;
        use crate::plants::far_words::{PLANES, Word};
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let (key, other) = (
            TileKey { face, tx: 3, ty: 4 },
            TileKey { face, tx: 4, ty: 4 },
        );
        let cells = |k: u32| (512usize >> k) * (512usize >> k);
        let water = |lo: u32| WaterLevels {
            heights: (lo..=MEAN_LEVELS).map(|k| vec![7; cells(k)]).collect(),
            level: (lo..=MEAN_LEVELS)
                .map(|k| vec![crate::fine::stitch::MISSING; cells(k)])
                .collect(),
            wet: (lo..=MEAN_LEVELS).map(|k| vec![0; cells(k)]).collect(),
        };
        let word = |k: u32, c: usize| -> Word { [(k as usize * 31 + c % 200) as u8; PLANES] };
        let words = |lo: u32| -> Vec<Option<Vec<Word>>> {
            (lo..=MEAN_LEVELS)
                .map(|k| Some((0..cells(k)).map(|c| word(k, c)).collect()))
                .collect()
        };
        assert!(book.insert_water_words_from(key, 2, water(2), words(2)));
        let (x, y) = (3 * 128 + 5, 4 * 128 + 9);
        assert_eq!(book.word_at(face, 2, x, y), Some(word(2, 9 * 128 + 5)));
        assert_eq!(
            (book.holds_words(key, 2), book.holds_words(key, 5)),
            (true, true)
        );
        // A finer level without words: the coarser words stay.
        assert!(book.insert_water_from(key, 1, water(1)));
        assert_eq!(book.word_at(face, 2, x, y), Some(word(2, 9 * 128 + 5)));
        assert_eq!(
            (
                book.word_at(face, 1, 2 * x, 2 * y),
                book.holds_words(key, 1)
            ),
            (None, false)
        );
        // A tile held without words takes them from a record that carries them.
        assert!(book.insert_water_from(other, 3, water(3)));
        assert!(!book.holds_words(other, 3));
        assert!(book.insert_water_words_from(other, 3, water(3), words(3)));
        assert!(book.holds_words(other, 3));
        assert_eq!(book.word_at(face, 12, x, y), None);
        assert_eq!(book.word_at(face, 2, x + 512, y + 512), None);
        // Words of another size than their level: refused.
        let mut wrong = words(2);
        wrong[0] = Some(vec![[0; PLANES]; 3]);
        assert!(!book.insert_water_words_from(TileKey { face, tx: 9, ty: 9 }, 2, water(2), wrong));
    }

    /// ★ THE HELD RUN-ON FOLD (ruling B377): a far tile's levels 2–5 with their folds read back at their cells (the counts
    /// widened) beside the level's wet share; a finer level arriving without a fold keeps the coarser folds; a tile held without
    /// its folds takes them from levels that carry them, and levels bringing nothing new change nothing; a level, a tile or a fold
    /// not held, a level past the tile's, or a tile without water reads none; a fold of another size than its level is refused.
    #[test]
    fn a_held_tile_keeps_its_run_on_fold() {
        use super::super::tile::{RunonFold, WaterLevels};
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let (key, other) = (
            TileKey { face, tx: 3, ty: 4 },
            TileKey { face, tx: 4, ty: 4 },
        );
        let cells = |k: u32| (512usize >> k) * (512usize >> k);
        let planes = |lo: u32, f: &dyn Fn(u32, usize) -> i32| -> Vec<Vec<i32>> {
            (lo..=MEAN_LEVELS)
                .map(|k| (0..cells(k)).map(|c| f(k, c)).collect())
                .collect()
        };
        let water = |lo: u32| WaterLevels {
            heights: planes(lo, &|_, c| (c % 50) as i32),
            level: planes(lo, &|_, _| super::super::stitch::MISSING),
            wet: planes(lo, &|k, c| ((c + k as usize) % 256) as i32),
        };
        let fold = |lo: u32| -> RunonFold {
            (lo..=MEAN_LEVELS)
                .map(|k| {
                    (k >= 2).then(|| {
                        (0..cells(k))
                            .map(|c| {
                                let mut f = [0u32; CLASSES];
                                f[c % CLASSES] = 1 << (2 * k);
                                f
                            })
                            .collect()
                    })
                })
                .collect()
        };
        // The far copies with their folds: the level-2 cell (5, 7) of the tile counts its sixteen cells in class 901 % 8.
        assert!(book.insert_water_runon_from(key, 2, water(2), fold(2)));
        let (x, y) = (3 * 128 + 5, 4 * 128 + 7);
        let mut want = [0u32; CLASSES];
        want[901 % CLASSES] = 16;
        assert_eq!(book.runon_at(face, 2, x, y), Some(want));
        assert_eq!(book.wet_at(face, 2, x, y), Some(903 % 256));
        assert_eq!(
            (book.holds_runon(key, 2), book.holds_runon(key, 5)),
            (true, true)
        );
        // A finer level without a fold: the coarser folds stay.
        let one = WaterLevels {
            heights: vec![vec![7; cells(1)]],
            level: vec![vec![super::super::stitch::MISSING; cells(1)]],
            wet: vec![vec![0; cells(1)]],
        };
        assert!(book.insert_water_from(key, 1, one));
        assert_eq!(book.held_from(key), Some(1));
        assert_eq!(book.runon_at(face, 2, x, y), Some(want));
        assert_eq!(
            (
                book.runon_at(face, 1, 2 * x, 2 * y),
                book.holds_runon(key, 1)
            ),
            (None, false)
        );
        // A tile held without its folds takes them from levels that carry them; again, nothing changes.
        assert!(book.insert_water_from(other, 2, water(2)));
        assert_eq!(book.holds_runon(other, 3), false);
        assert!(book.insert_water_runon_from(other, 3, water(3), fold(3)));
        assert_eq!(
            (book.holds_runon(other, 2), book.holds_runon(other, 3)),
            (false, true)
        );
        let before = book.clone();
        assert!(book.insert_water_runon_from(other, 3, water(3), fold(3)));
        assert!(book.insert_water_from(other, 4, water(4)));
        assert_eq!(book, before);
        // Nothing held there, a level past the tile's, a level under the finest held, a tile without water, an unheld tile.
        assert_eq!(book.runon_at(face, 12, x, y), None);
        assert_eq!(book.wet_at(face, 12, x, y), None);
        assert_eq!(book.wet_at(face, 7, x >> 5, y >> 5), None);
        assert_eq!(book.wet_at(face, 0, 4 * x, 4 * y), None);
        assert_eq!(book.wet_at(face, 2, x + 512, y + 512), None);
        assert_eq!(book.runon_at(face, 2, x + 512, y + 512), None);
        assert_eq!(book.holds_runon(TileKey { face, tx: 9, ty: 9 }, 2), false);
        let bare = TileKey { face, tx: 5, ty: 4 };
        assert!(book.insert(bare, plane(5, 4)));
        assert_eq!(book.wet_at(face, 2, x + 256, y), None);
        // A fold of another size than its level: refused, nothing held.
        let mut wrong = fold(2);
        if let Some(Some(f)) = wrong.get_mut(0) {
            f.pop();
        }
        let lone = TileKey { face, tx: 6, ty: 4 };
        assert!(!book.insert_water_runon_from(lone, 2, water(2), wrong));
        assert!(!book.holds(lone));
    }

    /// ★ A FIELD PASSES A NARROWER RIVER'S WATER FROM ITS FINER BOOK (R2, 2026-12-02): over dry tiles, the finer book holding a
    /// 40 m river's list answers its water at 8 m columns across it, and the field reads that answer — not the coarser book's
    /// dry one (the creeks the client never drew).
    #[test]
    fn a_field_passes_a_narrower_rivers_water() {
        use crate::fine::river_list::{LENGTH_UNIT_M, ListLink, ListPoint, class_of};
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let face = Face::from_index(0).expect("a face");
        let dry = || super::super::tile::WaterLevels {
            heights: (0..=MEAN_LEVELS)
                .map(|k| vec![400; (512usize >> k) * (512usize >> k)])
                .collect(),
            level: (0..=MEAN_LEVELS)
                .map(|k| vec![super::super::stitch::MISSING; (512usize >> k) * (512usize >> k)])
                .collect(),
            wet: (0..=MEAN_LEVELS)
                .map(|k| vec![0; (512usize >> k) * (512usize >> k)])
                .collect(),
        };
        let mut coarse = FineBook::new(FineLevel::L1, &body, &lattice, -40).expect("a book");
        coarse.set_points_seed(body.seed());
        let mut finer = coarse.clone();
        for ty in 3..=5 {
            for tx in 2..=4 {
                assert!(coarse.insert_water_from(TileKey { face, tx, ty }, 0, dry()));
                assert!(finer.insert_water_from(TileKey { face, tx, ty }, 0, dry()));
            }
        }
        let j = 4 * 512 + 200;
        let links: Vec<ListLink> = (3 * 512 - 1..4 * 512 + 1)
            .map(|i| ListLink {
                from: ListPoint {
                    face: 0,
                    i,
                    j,
                    k: 0,
                },
                to: ListPoint {
                    face: 0,
                    i: i + 1,
                    j,
                    k: 0,
                },
                width: class_of(40.0, LENGTH_UNIT_M),
                depth: class_of(1.0, LENGTH_UNIT_M),
                thalweg_cm: 0,
                stage: class_of(0.4, LENGTH_UNIT_M),
                speed: 300,
                d50: 400,
                state: 0,
            })
            .collect();
        assert!(finer.insert_rivers(TileKey { face, tx: 3, ty: 4 }, links));
        let i = (3 * 512 + 200) << 4;
        let rivers: Vec<(i32, FineWater)> = ((j << 4) - 16..(j << 4) + 32)
            .map(|jj| (jj, finer.shore_water(face, 3, 3, i, jj)))
            .filter(|(_, w)| matches!(w, FineWater::River { .. }))
            .collect();
        assert!(
            !rivers.is_empty(),
            "the finer book answers the river's water"
        );
        let field = FineField {
            inner: Arc::new(test_field::OneFineRead(FineZ::Outside)),
            book: Arc::new(coarse.clone()),
            finer: Some(Arc::new(finer)),
        };
        for (jj, w) in rivers {
            assert_eq!(field.fine_water(face, 3, 3, i, jj), w, "column {jj}");
            assert_ne!(coarse.shore_water(face, 3, 3, i, jj), w);
        }
    }

    /// ★ A BLOCK OF THE SHORE'S READ IS EVERY COLUMN'S OWN (the speed work, 2026-10-23): over tiles whose water mixes
    /// whole water, part water and dry samples, a block of columns at the raster's rung, at a finer rung and across a
    /// tile's edge answers each column's own shore read; a block reaching a tile not held, a tile with no water, past the
    /// face or a rung no fine level serves answers nothing, and a field reads its book's block.
    #[test]
    fn a_block_of_the_shores_read_is_every_columns_own() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let mix =
            |x: i32, y: i32| ((x as i64 * 7_919) ^ (y as i64 * 104_729)).rem_euclid(97) as i32;
        let wet_tile = |tx: i32, ty: i32| -> super::super::tile::WaterLevels {
            let planes = |f: &dyn Fn(i32, i32) -> i32| -> Vec<Vec<i32>> {
                (0..=MEAN_LEVELS)
                    .map(|k| {
                        let s = 512i32 >> k;
                        (0..s * s)
                            .map(|c| f(tx * s + (c & (s - 1)), ty * s + (c >> (9 - k))))
                            .collect()
                    })
                    .collect()
            };
            super::super::tile::WaterLevels {
                heights: planes(&|x, y| mix(x, y) * 10),
                // Every third sample whole water at its own level, every third part water, the rest dry.
                level: planes(&|x, y| match mix(x, y).rem_euclid(3) {
                    0 => 400 + mix(y, x),
                    _ => super::super::stitch::MISSING,
                }),
                wet: planes(&|x, y| match mix(x, y).rem_euclid(3) {
                    0 => super::super::tile::WET_FULL,
                    1 => mix(x + 1, y) * 2,
                    _ => 0,
                }),
            }
        };
        for ty in 3..=4 {
            for tx in 2..=3 {
                assert!(book.insert_water_from(TileKey { face, tx, ty }, 0, wet_tile(tx, ty)));
            }
        }
        assert!(book.insert(TileKey { face, tx: 4, ty: 3 }, plane(4, 3)));
        let alone = |rung: u8, (i0, j0): (i32, i32), (w, h): (usize, usize)| -> Vec<FineWater> {
            (0..h as i32)
                .flat_map(|b| (0..w as i32).map(move |a| (a, b)))
                .map(|(a, b)| book.shore_water(face, rung, rung, i0 + a, j0 + b))
                .collect()
        };
        for (rung, first, size) in [
            (7u8, (2 * 512 + 10, 3 * 512 + 20), (40, 30)),
            (7, (2 * 512 + 490, 3 * 512 + 500), (30, 25)),
            (4, ((2 * 512 + 100) << 3, (3 * 512 + 60) << 3), (66, 40)),
        ] {
            let block = book.shore_water_block(face, rung, first, size);
            assert_eq!(
                block,
                Some(alone(rung, first, size)),
                "rung {rung} from {first:?}"
            );
        }
        assert!(
            alone(7, (2 * 512 + 10, 3 * 512 + 20), (40, 30))
                .iter()
                .any(|w| matches!(w, FineWater::Held { level, .. } if *level != super::super::stitch::MISSING))
        );
        // Tile (4, 3) holds no water, tile (2, 5) is not held, a block at the face's first sample reaches past it, rung
        // 13 is the rows', and an empty block reads nothing.
        assert_eq!(
            book.shore_water_block(face, 7, (4 * 512 - 4, 3 * 512 + 9), (8, 8)),
            None
        );
        assert_eq!(
            book.shore_water_block(face, 7, (2 * 512 + 9, 5 * 512 - 4), (8, 8)),
            None
        );
        assert_eq!(book.shore_water_block(face, 7, (-1, 0), (4, 4)), None);
        // The level-0 sample's own water: its level where whole water holds it, none where dry; nothing from a tile that
        // holds no water or is not held.
        let (x, y) = (2 * 512 + 33, 3 * 512 + 71);
        let want = match mix(x, y).rem_euclid(3) {
            0 => 400 + mix(y, x),
            _ => super::super::stitch::MISSING,
        };
        assert_eq!(book.water0(face, i64::from(x), i64::from(y)), Some(want));
        assert_eq!(book.water0(face, 4 * 512 + 3, 3 * 512 + 9), None);
        assert_eq!(book.water0(face, 2 * 512 + 9, 5 * 512 + 4), None);
        // Its wet mark: whole, a narrower river's share, or dry, by the same rule; nothing where the water is not held.
        let wet_want = match mix(x, y).rem_euclid(3) {
            0 => super::super::tile::WET_FULL,
            1 => mix(x + 1, y) * 2,
            _ => 0,
        };
        assert_eq!(book.wet0(face, i64::from(x), i64::from(y)), Some(wet_want));
        assert_eq!(book.wet0(face, 4 * 512 + 3, 3 * 512 + 9), None);
        assert_eq!(book.wet0(face, 2 * 512 + 9, 5 * 512 + 4), None);
        // A far copy (its levels from the first mean on) holds no level-0 sample: no wet mark and no water there.
        let mut far = wet_tile(5, 3);
        for plane in [&mut far.heights, &mut far.level, &mut far.wet] {
            plane.remove(0);
        }
        assert!(book.insert_water_from(TileKey { face, tx: 5, ty: 3 }, 1, far));
        assert_eq!(book.wet0(face, 5 * 512 + 3, 3 * 512 + 9), None);
        assert_eq!(book.water0(face, 5 * 512 + 3, 3 * 512 + 9), None);
        assert_eq!(book.shore_water_block(face, 13, (0, 0), (4, 4)), None);
        assert_eq!(
            book.shore_water_block(face, 7, (2 * 512, 3 * 512), (4, 0)),
            None
        );
        // A field over the book reads the book's block; one with a 16 m book serving the rung reads that book's.
        let first = (2 * 512 + 10, 3 * 512 + 20);
        let field = FineField {
            inner: Arc::new(test_field::OneFineRead(FineZ::Outside)),
            book: Arc::new(book.clone()),
            finer: None,
        };
        assert_eq!(
            field.fine_water_block(face, 7, first, (6, 5)),
            book.shore_water_block(face, 7, first, (6, 5))
        );
        let finer = FineBook::new(FineLevel::L2, &body, &lattice, 0).expect("a 16 m book");
        let both = FineField {
            finer: Some(Arc::new(finer)),
            ..field
        };
        assert_eq!(
            both.fine_water_block(face, 4, (first.0 << 3, first.1 << 3), (6, 5)),
            None
        );
        assert_eq!(
            both.fine_water_block(face, 7, first, (6, 5)),
            book.shore_water_block(face, 7, first, (6, 5))
        );
    }

    #[test]
    fn a_tile_with_a_level_missing_or_missized_is_not_held() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let key = TileKey {
            face: Face::from_index(1).expect("a face"),
            tx: 0,
            ty: 0,
        };
        let mut short = plane(0, 0);
        short.pop();
        assert!(!book.insert(key, short));
        let mut missized = plane(0, 0);
        missized[2].pop();
        assert!(!book.insert(key, missized));
        assert!(!book.holds(key));
        assert!(book.insert(key, plane(0, 0)));
        assert!(book.holds(key));
    }

    #[test]
    fn a_book_from_the_head_numbers_is_the_body_book_and_refuses_a_side_too_small() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        assert_eq!(
            FineBook::with_side(FineLevel::L1, lattice.edge, 9, -100),
            FineBook::new(FineLevel::L1, &body, &lattice, -100)
        );
        // Smaller than its eight nodes, or too small for five mean levels.
        assert_eq!(FineBook::with_side(FineLevel::L1, lattice.edge, 2, 0), None);
        assert_eq!(FineBook::with_side(FineLevel::L1, lattice.edge, 4, 0), None);
        // The level applies where the solve's water exists.
        assert_eq!(
            [applies(DRY_M), applies(0), applies(-3_000)],
            [false, true, true]
        );
    }

    #[test]
    fn a_chunk_names_the_tiles_its_stencils_read_inside_a_face_and_across_its_edge() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        // A rung-12 chunk reads level 5 (16 samples a tile): samples 121 … 189 by 183 … 251, tiles 7 … 11 by 11 … 15.
        let keys = book.tiles_of_chunk(face, 12, 2, 3);
        assert_eq!(keys.len(), 25);
        assert_eq!(
            (keys[0], keys[24]),
            (
                TileKey {
                    face,
                    tx: 7,
                    ty: 11
                },
                TileKey {
                    face,
                    tx: 11,
                    ty: 15
                }
            )
        );
        // A rung-0 chunk at the face's first column: its own tile and the partner face's tile across the edge.
        let n7 = (lattice.edge << 6) as i32;
        let c = chart_cell(face, -1, 5, n7).expect("the partner face's cell");
        let partner = TileKey {
            face: Face::from_index(c.face).expect("a face"),
            tx: c.i >> 9,
            ty: c.j >> 9,
        };
        let mut want = vec![TileKey { face, tx: 0, ty: 0 }, partner];
        want.sort();
        assert_eq!(book.tiles_of_chunk(face, 0, 0, 10), want);
        // Rung 13 reads the node's row.
        assert_eq!(book.tiles_of_chunk(face, 13, 0, 0), Vec::new());
    }

    /// ★ A SQUARE OF CELLS NAMES THE TILE OF EACH SAMPLE THAT IT CAN READ, AND NO OTHER ONE (F8-17a, rule (z)): against the walk over each of those samples, for squares of
    /// random places, widths and rungs, on the face and past its edges and corners; ★ and some of them as wide as two tiles (rule (w)). PREDICTED before its run: PASSES.
    #[test]
    fn a_square_of_cells_names_the_tile_of_each_sample() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut dice = 0x17a_u64;
        let mut roll = |below: i64| {
            dice = dice.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            i64::from((dice >> 33) as u32).rem_euclid(below)
        };
        let (mut most, mut past) = (0, 0);
        for level in [FineLevel::L1, FineLevel::L2] {
            let book = FineBook::new(level, &body, &lattice, 0).expect("a book");
            for turn in 0..400_i64 {
                let face = Face::from_index(roll(6) as u8).expect("a face");
                let rung = roll(i64::from(level.top_rung()) + 1) as u8;
                let cells = book.geom.n << level.rung() >> rung;
                // (Every second square stands at an edge of the face, along one axis or both.)
                let two_tiles = ((2 * book.side()) << level.rung() >> rung) as i64;
                let wide = two_tiles.min(i64::from(cells) - 1);
                let side = 1 + roll([300 >> (rung >> 1), wide][usize::from(turn & 31 == 1)]);
                let mut first = || match (turn & 1) * (1 + roll(3)) {
                    1 => roll(6) - 3,
                    2 => i64::from(cells) - side + 3 - roll(6),
                    _ => roll(i64::from(cells) - side),
                };
                let (x, y) = (first(), first());
                let k = u32::from(rung.saturating_sub(level.rung()));
                let ends = |first: i64| {
                    let sample =
                        |cell: i64| sample_and_fraction(level.rung(), k, rung, cell as i32).0;
                    (sample(first - 1) - 2)..=(sample(first + side) + 3)
                };
                let samples = ends(y).flat_map(|sy| ends(x).map(move |sx| (sx, sy)));
                let each = samples.map(|(sx, sy)| book.locate(face, k, sx, sy).0);
                let each: BTreeSet<TileKey> = each.collect();
                let named = book.tiles_of_cells(face, rung, (x as i32, y as i32), side as i32);
                assert_eq!(named, each.into_iter().collect::<Vec<_>>(), "{turn}");
                most = most.max(named.len());
                past += usize::from(named.iter().any(|tile| tile.face != face));
            }
        }
        assert!(
            (most >= 4) & (past > 50),
            "{most} tiles, {past} past an edge"
        );
    }

    /// ★ THE TILES UNDER A SQUARE OF CELLS ARE THE ONES THAT ITS GROUND IS READ FROM (F8-17a, rule (t)), against the read itself: with all of them the
    /// ground of each cell is here, and without any one of them some cell of the square misses that one. For squares of one to sixteen cells near the
    /// edges and the corners of tiles, and at the edges and the corners of a face. PREDICTED before its run: PASSES.
    #[test]
    fn the_tiles_under_a_square_are_the_ones_that_its_ground_is_read_from() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let empty = FineBook::new(FineLevel::L2, &body, &lattice, 0).expect("a book");
        let tile = empty.side() as i32 * 16;
        let cells = empty.geom.n * 16;
        let mut seen = [0_usize; 5];
        for (side, near) in [(1, 0), (4, 13), (4, -21), (16, 5), (4, 40), (1, -33)] {
            for (x, y) in [
                (3 * tile, 5 * tile),
                (3 * tile, 5 * tile + 700),
                (3 * tile + 900, 5 * tile + 700),
                (0, 2 * tile + 300),
                (cells, 4 * tile),
                (0, 0),
                (cells, cells),
            ] {
                let first = [x, y].map(|at| (at + near - side).clamp(0, cells - side));
                let first = (first[0], first[1]);
                let face = Face::from_index(2).expect("a face");
                let under = empty.tiles_under(face, 0, first, side);
                let holding = |tiles: &[TileKey]| {
                    let mut book = empty.clone();
                    for tile in tiles {
                        let plane = vec![0; book.side() * book.side()];
                        assert!(book.insert_ground(*tile, plane));
                    }
                    book
                };
                let misses = |book: &FineBook| -> BTreeSet<TileKey> {
                    let square = (0..side).flat_map(|j| (0..side).map(move |i| (i, j)));
                    let reads = square.map(|(i, j)| book.z(face, 0, 0, first.0 + i, first.1 + j));
                    let missed = reads.filter_map(|z| match z {
                        FineZ::Missing(tile) => Some(tile),
                        FineZ::Held(_) | FineZ::Outside => None,
                    });
                    missed.collect()
                };
                assert_eq!(misses(&holding(&under)), BTreeSet::new());
                for (n, tile) in under.iter().enumerate() {
                    let mut others = under.clone();
                    others.remove(n);
                    assert_eq!(misses(&holding(&others)), BTreeSet::from([*tile]));
                }
                seen[under.len()] += 1;
            }
        }
        println!("squares by the number of their tiles: {seen:?}");
        assert!(seen[1..].iter().all(|squares| *squares > 0), "{seen:?}");
    }

    /// The cells of the level along a face of the small world of [`Mouth`].
    const EDGE: i64 = 1 << 10;

    /// What stands in a tile of it: the heights, the rivers and their channels.
    type OneTile = (
        Vec<i32>,
        Vec<crate::fine::river_list::ListLink>,
        Option<crate::fine::channel::ChannelTile>,
    );

    /// The mouth of a creek in a small world of a level (G-BANKS): tiles of thirty-two cells with a rough ground, and in most of them creeks that run near the tile's end and open into rivers one to
    /// twelve cells wide. Some of the tiles are held; some mouths lie at the edge of a face.
    struct Mouth {
        book: FineBook,
        face: Face,
        /// The level's cell in which it lies.
        at: [i64; 2],
        /// The tiles round it.
        round: Vec<TileKey>,
        tiles: BTreeMap<TileKey, OneTile>,
    }

    impl Mouth {
        fn of(turn: i64, roll: &mut dyn FnMut(i64) -> i64) -> Mouth {
            use crate::fine::river_list::{LENGTH_UNIT_M, ListLink, ListPoint, class_of};
            let level = FineLevel::ALL[(turn & 1) as usize];
            let nodes = EDGE >> 5 << level.tile_nodes_shift();
            let mut book = FineBook::with_side(level, nodes as u32, 5, 0).expect("a book");
            book.set_points_seed(7 + turn as u64);
            let (geom, cell_m) = (book.geom, f64::from(1_u32 << level.rung()));
            assert_eq!(i64::from(geom.n), EDGE);
            // The mouth: a cell of the level near an end of its tile, and near an edge of the face in each fourth turn.
            let face = Face::from_index(roll(6) as u8).expect("a face");
            let mut near = |at_edge: bool| {
                let tile = if at_edge { 31 * roll(2) } else { 1 + roll(30) };
                (32 * tile + [roll(4), 31 - roll(4), roll(32)][roll(3) as usize]).clamp(0, EDGE - 1)
            };
            let mouth = [near(turn & 3 == 0), near(turn & 12 == 0)];
            let first = mouth.map(|cell| ((cell - 16) << level.rung()) as i32);
            let round = book.tiles_under(face, 0, (first[0], first[1]), 33 << level.rung());
            // Each tile's rough ground, and its creeks: the first one of the mouth's own tile ends at the mouth.
            let mut tiles = BTreeMap::new();
            for (n, key) in round.iter().enumerate() {
                let heights = (0..32 * 32_i32).map(|k| (k * 40_503 + 7_919 * n as i32) ^ (k * k));
                let heights: Vec<i32> = heights.map(|bits| 2_000 + (bits & 63)).collect();
                let mut links = Vec::new();
                let is_own = |at: [i64; 2]| {
                    let tile = at.map(|v| (v >> 5) as i32);
                    tile == [key.tx, key.ty]
                };
                for creek in 0..roll(4) {
                    let from = [key.tx, key.ty].map(|t| 32 * i64::from(t) + roll(32));
                    let mut at = if (creek == 0) & (key.face == face) & is_own(mouth) {
                        mouth
                    } else {
                        from
                    };
                    // (From the river upwards: the last link is the wide one.)
                    let step = [roll(3) - 1, roll(3) - 1];
                    let (wide, narrow) = (1 + roll(12), 0.2 + 0.1 * roll(8) as f64);
                    let mut to = std::array::from_fn(|a| (at[a] - step[a]).clamp(0, EDGE - 1));
                    for up in 0..3 + roll(6) {
                        let point = |at: [i64; 2]| ListPoint {
                            face: key.face.index(),
                            i: at[0] as i32,
                            j: at[1] as i32,
                            k: 0,
                        };
                        let wide = if up == 0 { wide as f64 } else { narrow };
                        if !is_own(at) {
                            break;
                        }
                        links.push(ListLink {
                            from: point(at),
                            to: point(to),
                            width: class_of(wide * cell_m, LENGTH_UNIT_M),
                            depth: class_of(3.0, LENGTH_UNIT_M),
                            thalweg_cm: 0,
                            stage: class_of(1.0, LENGTH_UNIT_M),
                            speed: 100,
                            d50: 400,
                            state: 0,
                        });
                        to = at;
                        let aside = [roll(2), roll(2)];
                        at = std::array::from_fn(|a| {
                            (at[a] + step[a] + aside[a] * (1 - step[a].abs())).clamp(0, EDGE - 1)
                        });
                        if at == to {
                            break;
                        }
                    }
                }
                links.sort_by_key(|link| link.from);
                links.dedup_by_key(|link| link.from);
                let channels = channels_of(book.points.as_ref(), geom, *key, &links);
                tiles.insert(*key, (heights, links, channels));
            }
            let mut world = Mouth {
                book,
                face,
                at: mouth,
                round,
                tiles,
            };
            for key in world.round.clone() {
                if roll(4) > 0 {
                    world.book = world.without(key);
                }
            }
            world
        }

        /// The book with that tile gone, or with it here where it was not.
        fn without(&self, key: TileKey) -> FineBook {
            let mut other = self.book.clone();
            if !other.remove(key) {
                let (heights, links, channels) = self.tiles[&key].clone();
                assert!(other.insert_ground(key, heights));
                assert!(other.insert_rivers_built(key, links, channels));
            }
            other
        }
    }

    /// The tests' dice: a number from nought on, below the one that it is asked with.
    fn dice(seed: u64) -> impl FnMut(i64) -> i64 {
        let mut dice = seed;
        move |below: i64| {
            dice = dice.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            i64::from((dice >> 33) as u32).rem_euclid(below)
        }
    }

    /// ★ G-BANKS: NO TILE THAT A SQUARE OF CELLS DOES NOT NAME MOVES ITS GROUND (F8-17a, rule (w)), against the read itself. A small world of each level: tiles of thirty-two cells with a rough
    /// ground, and in most of them creeks that run near the tile's end and open into rivers one to twelve cells wide. Some of the tiles are held. A square of one to nine cells of one metre lies somewhere
    /// round such a mouth; some mouths lie at the edge of a face. Each other tile round there comes, or leaves where it is held: the ground of each cell stays as it is, unless the square names the tile. And
    /// the square names them for a reason: many times one that only its rivers name moves it, because a bank lies there, or because its channel reaches over its edge.
    ///
    /// PREDICTED before its run: PASSES. Where the rivers name nothing it FAILS.
    #[test]
    fn g_banks_no_tile_that_a_square_does_not_name_moves_its_ground() {
        let mut roll = dice(0xba);
        let (mut moved, mut asked, mut past) = ([0; 3], 0, 0);
        for turn in 0..1_500_i64 {
            let world = Mouth::of(turn, &mut roll);
            let (book, face, mouth, round) = (&world.book, world.face, world.at, &world.round);
            let level = book.level();
            let side = [1, 4, 9][roll(3) as usize];
            let mut place = |cell: i64| {
                let half = roll(1 << (level.rung() - 1));
                // (In each fourth square a place in the half of a cell where no sample of the next tile is read, and its channels are.)
                let cell = match roll(8) {
                    0 => {
                        (((cell >> 5 << 5) + 1) << level.rung()) + half + (1 << (level.rung() - 1))
                    }
                    1 => (((cell >> 5 << 5) + 30) << level.rung()) + half,
                    _ => ((cell + roll(13) - 6) << level.rung()) + roll(1 << level.rung()),
                };
                cell.clamp(0, (EDGE << level.rung()) - side) as i32
            };
            let (first, side) = ((place(mouth[0]), place(mouth[1])), side as i32);
            let ground = |book: &FineBook| -> Vec<FineZ> {
                let square = (0..side).flat_map(|j| (0..side).map(move |i| (i, j)));
                let cells = square.map(|(i, j)| book.z(face, 0, 0, first.0 + i, first.1 + j));
                cells.collect()
            };
            let (stands, under) = (ground(book), book.tiles_under(face, 0, first, side));
            let rivers = book.rivers_under(face, first, side);
            // (The tiles of the level's cells two cells round the square: their channels reach it.)
            let ring = |key: &TileKey| {
                let is_near = |tile: i32, first: i32| {
                    let ends = [
                        (first >> level.rung()) - 2,
                        ((first + side - 1) >> level.rung()) + 2,
                    ];
                    (ends[0] >> 5 <= tile) & (tile <= ends[1] >> 5)
                };
                (key.face == face) & is_near(key.tx, first.0) & is_near(key.ty, first.1)
            };
            past += usize::from(rivers.iter().any(|key| key.face != face));
            for key in round {
                let moves = ground(&world.without(*key)) != stands;
                let is_named = under.contains(key) | rivers.contains(key);
                assert!(
                    !moves | is_named,
                    "{turn}: {key:?} moves {face:?} {first:?} {side}"
                );
                asked += usize::from(!is_named);
                let why = [under.contains(key), ring(key), true];
                let why = why.iter().position(|is| *is).expect("a reason");
                moved[why] += usize::from(moves);
            }
        }
        println!(
            "{asked} tiles that no square named moved nothing; tiles moved a square by its samples, by a channel over the edge, by a bank: {moved:?}; {past} past a face's edge"
        );
        assert!(moved.iter().all(|times| *times > 10), "{moved:?}");
        assert!((asked > 1_000) & (past > 10), "{asked} {past}");
    }

    /// ★ G-BANKS 2: EACH SQUARE THAT HOLDS A COLUMN THAT A TILE MOVES NAMES THAT TILE, UP TO THE LAST COLUMN (F8-17a, rule (w)). Over the mouths of G-BANKS: two lines of columns through each one, along the two ways
    /// of the chart, from bank to bank and beyond. A tile round there comes or leaves; the first, the last and some more of the columns that it moves are asked, alone and as the first and the last column of wider
    /// squares. A bank that is looked for one cell too near, and a square that asks one cell too few, show at the last columns alone.
    ///
    /// PREDICTED before its run: PASSES, with some hundreds of tiles that move a line by a bank alone.
    #[test]
    fn g_banks_2_each_square_with_a_column_that_a_tile_moves_names_the_tile() {
        let mut roll = dice(0xbb);
        let (mut by_a_bank, mut asked) = (0, 0);
        for turn in 0..400_i64 {
            let world = Mouth::of(turn, &mut roll);
            let (book, face) = (&world.book, world.face);
            let rung = book.level().rung();
            let end = (EDGE << rung) as i32;
            for way in [0, 1] {
                let middle = world.at.map(|cell| ((2 * cell + 1) << rung >> 1) as i32);
                // (The square of `side` columns from `x` on, on the line's middle.)
                let square = |x: i32, side: i32| {
                    let mut first = middle.map(|at| (at - (side >> 1)).clamp(0, end - side));
                    first[way] = x;
                    (first[0], first[1])
                };
                let line = |book: &FineBook| -> Vec<(i32, FineZ)> {
                    let half = 14 << rung;
                    let line = (middle[way] - half).max(0)..(middle[way] + half).min(end);
                    let columns = line.step_by(1 << (rung - 4) >> 1 | 1);
                    let read =
                        columns.map(|x| (x, book.z(face, 0, 0, square(x, 1).0, square(x, 1).1)));
                    read.collect()
                };
                let stands = line(book);
                for key in &world.round {
                    let both = stands.iter().zip(line(&world.without(*key)));
                    let moved: Vec<i32> = both
                        .filter(|(old, new)| **old != *new)
                        .map(|(old, _)| old.0)
                        .collect();
                    let is_asked =
                        |n: usize| (n < 3) | (n + 3 >= moved.len()) | n.is_multiple_of(11);
                    let mut is_by_a_bank = false;
                    for (_, x) in moved.iter().enumerate().filter(|(n, _)| is_asked(*n)) {
                        for side in [1, 4, 33, 150] {
                            for first in [*x, x - side + 1].map(|first| first.clamp(0, end - side))
                            {
                                let first = square(first, side);
                                let under = book.tiles_under(face, 0, first, side).contains(key);
                                let rivers = book.rivers_under(face, first, side).contains(key);
                                assert!(
                                    under | rivers,
                                    "{turn}: {key:?} moves {x} on way {way}, {first:?} {side}"
                                );
                                is_by_a_bank |= !under & (side == 1);
                                asked += 1;
                            }
                        }
                    }
                    by_a_bank += usize::from(is_by_a_bank);
                }
            }
        }
        println!("{asked} squares asked; {by_a_bank} tiles moved a line by a river alone");
        assert!((asked > 10_000) & (by_a_bank > 100), "{asked} {by_a_bank}");
    }

    #[test]
    fn a_far_tile_holds_its_coarse_copies_and_a_finer_level_joins_them_below() {
        // B86 item 3: the tile (3, 4) arrives with its levels 3 … 5 only; a rung-10 chunk reads it, a rung-9 one waits.
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let key = TileKey { face, tx: 3, ty: 4 };
        let all = plane(3, 4);
        // Levels that stop short of the coarsest, or have another size, are refused.
        assert!(!book.insert_from(key, 3, all[3..5].to_vec()));
        assert!(!book.insert_from(key, 3, vec![all[2].clone(), all[4].clone(), all[5].clone()]));
        assert!(!book.insert_from(key, 6, Vec::new()));
        assert!(book.insert_from(key, 3, all[3..].to_vec()));
        assert_eq!(book.held_from(key), Some(3));
        let mut whole = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        assert!(whole.insert(key, all.clone()));
        let (i, j) = ((3 * 64 + 10) << 3, (4 * 64 + 20) << 3);
        assert_eq!(
            book.z(face, 10, 10, 3 * 64 + 10, 4 * 64 + 20),
            whole.z(face, 10, 10, 3 * 64 + 10, 4 * 64 + 20)
        );
        assert_ne!(
            whole.z(face, 10, 10, 3 * 64 + 10, 4 * 64 + 20),
            FineZ::Missing(key)
        );
        assert_eq!(
            book.z(face, 9, 9, 3 * 128 + 20, 4 * 128 + 40),
            FineZ::Missing(key)
        );
        assert!(book.holds_all(&[key], 10));
        assert!(!book.holds_all(&[key], 9));
        // A finer level with a gap under the held ones is refused; one that reaches them joins below them.
        assert!(!book.insert_from(key, 0, all[0..2].to_vec()));
        assert!(book.insert_from(key, 1, all[1..3].to_vec()));
        assert_eq!(book.held_from(key), Some(1));
        // Levels the book already holds stand as they are.
        assert!(book.insert_from(key, 2, all[2..].to_vec()));
        assert_eq!(book.held_from(key), Some(1));
        // The whole tile now reads as the full insert reads it, at every rung it holds.
        assert_eq!(
            book.z(face, 8, 0, i + 77, j + 3),
            whole.z(face, 8, 0, i + 77, j + 3)
        );
        assert_eq!(
            book.z(face, 12, 12, 3 * 16 + 5, 4 * 16 + 6),
            whole.z(face, 12, 12, 3 * 16 + 5, 4 * 16 + 6)
        );
        assert!(book.insert_from(key, 0, all[0..1].to_vec()));
        assert_eq!(book.held_from(key), Some(0));
        assert_eq!(book, whole);
    }

    #[test]
    fn a_held_tile_is_shared_counted_and_let_go_and_a_fine_field_reads_its_book() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        assert_eq!(
            (book.len(), book.is_empty(), book.side_shift()),
            (0, true, 9)
        );
        for (tx, ty) in [(3, 4), (2, 4)] {
            assert!(book.insert(TileKey { face, tx, ty }, plane(tx, ty)));
        }
        assert_eq!(
            book.keys().collect::<Vec<_>>(),
            vec![
                TileKey { face, tx: 2, ty: 4 },
                TileKey { face, tx: 3, ty: 4 }
            ]
        );
        assert!(book.holds_all(&[TileKey { face, tx: 2, ty: 4 }], 7));
        assert!(!book.holds_all(&[TileKey { face, tx: 9, ty: 9 }], 7));
        // A field over the book: the macro words from its inner field, the fine ground from the book.
        let field = FineField {
            inner: Arc::new(test_field::OneFineRead(FineZ::Outside)),
            book: Arc::new(book.clone()),
            finer: None,
        };
        assert_eq!(
            (
                field.z_m(7),
                field.level(),
                field.water_facies(7),
                field.province(7),
                field.water_side(7)
            ),
            (Some(0), 0, None, None, None)
        );
        assert_eq!(
            field.fine_z(face, 7, 7, 3 * 512 + 10, 4 * 512 + 20),
            book.z(face, 7, 7, 3 * 512 + 10, 4 * 512 + 20)
        );
        assert_eq!(field.fine_z(face, 13, 13, 0, 0), FineZ::Outside);
        // A block of it reads the book's block.
        let corner = (3 * 512 + 10, 4 * 512 + 20);
        assert_eq!(
            field.fine_z_block(face, 7, corner, (5, 3)),
            book.z_block(face, 7, corner, (5, 3))
        );
        assert!(field.fine_z_block(face, 7, corner, (5, 3)).is_some());
        // ★ THE 16 m BOOK UNDER IT (ruling B95): the field reads the finer book for the rungs it serves (rungs 0–6) and the
        // 128 m book above them; the 16 m book's own levels are the rung-4 raster and its means at rungs 5 and 6.
        let mut fine = FineBook::new(FineLevel::L2, &body, &lattice, 0).expect("a 16 m book");
        assert_eq!(
            (fine.level(), fine.side_shift(), fine.side()),
            (FineLevel::L2, 9, 512)
        );
        let node = TileKey {
            face,
            tx: 40,
            ty: 33,
        };
        let levels: Vec<Vec<i32>> = (0..=2u32)
            .map(|k| vec![100 * (k as i32 + 1); 1 << (2 * (9 - k))])
            .collect();
        assert!(!fine.insert(node, levels[..2].to_vec()));
        assert!(fine.insert(node, levels));
        let both = FineField {
            inner: Arc::new(test_field::OneFineRead(FineZ::Outside)),
            book: Arc::new(book.clone()),
            finer: Some(Arc::new(fine.clone())),
        };
        let (i, j) = (40 * 512 + 100, 33 * 512 + 100);
        assert_eq!(both.fine_z(face, 4, 4, i, j), FineZ::Held(gap(100)));
        assert_eq!(
            both.fine_z(face, 6, 6, i >> 2, j >> 2),
            FineZ::Held(gap(300))
        );
        assert_eq!(
            both.fine_z(face, 7, 7, 3 * 512 + 10, 4 * 512 + 20),
            book.z(face, 7, 7, 3 * 512 + 10, 4 * 512 + 20)
        );
        assert_eq!(fine.z(face, 7, 7, i >> 3, j >> 3), FineZ::Outside);
        // A block reads the 16 m book where it serves the rung, the 128 m book above it.
        assert_eq!(
            both.fine_z_block(face, 4, (i, j), (3, 2)),
            Some(vec![gap(100); 6])
        );
        assert_eq!(
            both.fine_z_block(face, 7, corner, (5, 3)),
            book.z_block(face, 7, corner, (5, 3))
        );
        // Where the 16 m tile is not here yet the field reads the 128 m ground under it, never nothing.
        let (oi, oj) = ((3 * 512 + 10) << 3, (4 * 512 + 20) << 3);
        assert_eq!(
            fine.z(face, 4, 4, oi, oj),
            FineZ::Missing(TileKey {
                face,
                tx: 24,
                ty: 32
            })
        );
        assert_eq!(both.fine_z(face, 4, 4, oi, oj), book.z(face, 4, 4, oi, oj));
        assert!(matches!(both.fine_z(face, 4, 4, oi, oj), FineZ::Held(_)));
        // The rung-4 chunk (332, 274) and its stencil lie inside the node's tile.
        assert_eq!(fine.tiles_of_chunk(face, 4, 332, 274), vec![node]);
        assert!(fine.holds_all(&[node], 4));
        assert_eq!(fine.tiles_of_chunk(face, 7, 0, 0), Vec::new());
        // Letting a tile go.
        assert!(book.remove(TileKey { face, tx: 2, ty: 4 }));
        assert!(!book.remove(TileKey { face, tx: 2, ty: 4 }));
        assert_eq!(book.len(), 1);
    }

    #[test]
    fn a_read_past_the_face_edge_names_the_partner_face_tile_and_a_cube_corner_the_face_own() {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let book = FineBook::new(FineLevel::L1, &body, &lattice, 0).expect("a book");
        let face = Face::from_index(0).expect("a face");
        let n7 = (lattice.edge << 6) as i32;
        // The stencil's first sample of the face's first column lies on the partner face.
        let c = chart_cell(face, -1, 99, n7).expect("the partner face's cell");
        let partner = TileKey {
            face: Face::from_index(c.face).expect("a face"),
            tx: c.i >> 9,
            ty: c.j >> 9,
        };
        assert_eq!(book.z(face, 7, 7, 0, 100), FineZ::Missing(partner));
        // At the face's corner the first sample lies in the cube corner's diagonal region: the face's own corner cell.
        assert_eq!(
            book.z(face, 7, 7, 0, 0),
            FineZ::Missing(TileKey { face, tx: 0, ty: 0 })
        );
    }
}
