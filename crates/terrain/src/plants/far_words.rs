//! ★ THE FAR WORDS (ruling B399, the owner: "B" → "Yes, replace run-on (Recommended)"; the far design §13): what a far rung draws at
//! each geometry cell, computed ONCE PER WORLD VERSION by the planet's shard at every far copy cell of a 128 m tile (512 m to 4 km
//! on the home planet) — so a far piece draws one word per geometry cell, the very laws the finer rungs draw, only coarser (B227),
//! where the material texel's 3.875 cells and the 8–32 km sources behind it drew the far view 4–14 pixels wide (MEASURED, §12).
//!
//! **WHAT A WORD HOLDS** (a byte a plane, 255ths unless named):
//! - THE CANOPY ([`TREES`] … [`WET`]): the canopy law over the cell's run-on classes, height and dry share
//!   ([`super::field::LawField::class_parts`], the call the far canopy folds to 32 km) — the trees (on the soil the landslides
//!   leave), the open green, the herbs, the grass, the shrubs, the shrubs' height (of [`SHRUB_H_SCALE_M`]) and the willows' wet;
//! - THE BARE ROCK ([`BARE`]): each node's landslides' share (the node law, rulings B375–B376) placed over its cells by the steady
//!   soil law's potential on the copy's own heights, lowest first — the 16 m plane's own placing, at the copy's cells;
//! - THE ROCK ([`ROCK`], [`ROCK_SECOND`], [`ROCK_SPLIT`]): the outcrop rule at the cell's own height
//!   ([`crate::structure::outcrop`]: a formation's coarse and fine members, the basement), its two strongest materials (one more
//!   than their index; nought for none) and the first's share of the two — gravel, salt and regolith among them (§11).
//!
//! **THE LEVELS.** The first ([`WORDS_LO`], the run-on fold's) computed cell by cell; each coarser one the land-weighted mean of the
//! four under it (the rock's shares folded before its kinds are named). A level's words are held over its LAND ([`mask`]: a height,
//! not wholly wet — what the copies themselves say), so a reader holding the copies needs nothing more to decode them.
//!
//! **THE CODE** ([`encode_level`]): the [`PLANES`] planes one after another, each the tiles' adaptive Rice coder over the land
//! ([`crate::fine::coder::encode_masked`]) with four bytes of length before it — a plane nought over all the land as no bytes. The
//! store's row ([`encode_tile`]) holds a tile's levels; a levels' record of [`crate::fine::tile::WORDS_RANGE_FORM`] carries each
//! level's block in place of the run-on classes (the client's only reader of them was the far canopy reading these replace).
//!
//! **Example.** The home planet: 41.9 KB a tile over levels 2–5 against the copies' 91.7 KB, of which the run-on's 63.2 KB leave the
//! crossing; 0.27 s a tile on one core, the planet's 55 358 tiles 31 minutes on ten.

#![allow(
    clippy::integer_division,
    reason = "the cells are indexed by exact integer quotients on the planet's shard's CPU and the reader's: one answer on every host"
)]

use crate::fine::coder;
use crate::fine::l1::TileKey;
use crate::fine::level::{FineLevel, LevelGeom};
use crate::fine::runon::CLASSES;
use crate::fine::stitch::MISSING;
use crate::fine::tile::{WET_FULL, WaterLevels};
use crate::plants::field::{LawField, SHRUB_H_SCALE_M};
use crate::structure::outcrop::{BlockContacts, ColumnField, drawn_basement, drawn_rocks};
use crate::structure::{OutcropLaws, PointRock};
use crate::substance::MATERIALS;

/// ★ THE ROW'S VERSION: bumped when a law the words read or their form changes (the store's words are made again; 2: a coarse
/// cell's sub-cells by the side rows and the flats' run-on by the coarser surface, rulings B414–B415).
pub const FAR_WORDS_VERSION: u8 = 2;
/// The store row's first byte.
pub const FAR_WORDS_FORM: u8 = 0xD1;
/// The first level a tile's words are computed at: the run-on fold's (512 m cells on the home planet).
pub const WORDS_LO: u32 = crate::fine::tile::RUNON_FOLD_LO;

/// The trees' share (on the soil the landslides leave).
pub const TREES: usize = 0;
/// The open green.
pub const OPEN: usize = 1;
/// The herbs.
pub const HERBS: usize = 2;
/// The grass.
pub const GRASS: usize = 3;
/// The shrubs.
pub const SHRUBS: usize = 4;
/// The shrubs' height, of [`SHRUB_H_SCALE_M`].
pub const SHRUB_H: usize = 5;
/// The willows' wet ground (255 where the shrubs grow wet).
pub const WET: usize = 6;
/// The bare rock's share.
pub const BARE: usize = 7;
/// The strongest rock material, one more than its index (nought: none).
pub const ROCK: usize = 8;
/// The second, as [`ROCK`].
pub const ROCK_SECOND: usize = 9;
/// The strongest's share of the two.
pub const ROCK_SPLIT: usize = 10;
/// A word's planes.
pub const PLANES: usize = 11;
/// One cell's word.
pub type Word = [u8; PLANES];

/// The canopy's parts and the bare share a cell folds, then each material's share of its rock.
const SUMS: usize = BARE + 1 + MATERIALS;

/// ★ A LEVEL'S LAND: a cell with a height and not wholly under water — the cells its words are held over.
#[must_use]
pub fn mask(heights: &[i32], wet: &[i32]) -> Vec<bool> {
    heights
        .iter()
        .zip(wet)
        .map(|(&h, &w)| (h != MISSING) & (w < WET_FULL))
        .collect()
}

/// The potential under which the cells `(potential, weight)` reach `want`, lowest first (the 16 m plane's placing threshold).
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

/// ★ A CELL'S BARE SHARE FROM THE NODES ROUND IT (B376's blend, as the client's planes read it): each node's verdict at the cell's
/// potential `p` — its hillslope share `hill` where `p` is under the node's threshold, nought over it, the node's own share `e`
/// where it has no threshold — blended by the nodes' weights `(weight, threshold, e)`.
fn blended_bare(p: f32, hill: f32, nodes: &[(f64, Option<f32>, f64)]) -> f64 {
    let (mut sum, mut tot) = (0.0f64, 0.0f64);
    for &(wt, t, e) in nodes {
        let verdict = match t {
            Some(t) if p < t => f64::from(hill),
            Some(_) => 0.0,
            None => e,
        };
        sum += wt * verdict;
        tot += wt;
    }
    // (The comparison written out: SL10 clause 4 refuses `f64::max`, undefined on +0.0 against −0.0.)
    let tot = if tot > 1.0e-12 { tot } else { 1.0e-12 };
    (sum / tot).clamp(0.0, 1.0)
}

/// A share as a byte.
fn byte(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// ★ THE SOIL WINDOW'S MARGIN in first-level cells round a tile: one node and one cell — the ring of nodes round the tile whole,
/// each with the one cell its soil law reads past it, so every node a cell blends (the four round it) has its own threshold over
/// its own square, as its own tile reads it (the soil law reads a cell's 3 × 3 window alone). `per` a node's cells at the level.
#[must_use]
pub const fn soil_margin(per: usize) -> usize {
    per + 1
}

/// ★ THE INPUTS AT THE FIRST LEVEL: the level they stand at, its heights (quarter metres over the sea) and wet shares, its run-on —
/// a far copy's fold's class counts or a finished level's own routed areas (both `None`: the law at the height alone) — and the
/// heights and wet shares over a margin of [`soil_margin`] cells round it (`(side + 2·margin)²`, the neighbours' cells where held)
/// for the soil law's window.
pub struct FirstLevel<'a> {
    /// ★ THE LEVEL THE LAWS ARE READ AT (2026-12-17, the descent film's wave at the rung 8/9 switch): [`WORDS_LO`] for a far copy;
    /// nought for a FINISHED tile's own 128 m cells — the law the near rungs draw (the client's 128 m planes), folded up to the far
    /// levels by land, so every rung shows one field, only coarser (ruling B227). MEASURED (`examples/far_words_fine.rs`, 40
    /// finished tiles): the copy's 512 m law against the 128 m law folded to 512 m, crowns p95 19/255, grass p95 18/255.
    pub level: u32,
    pub heights: &'a [i32],
    pub wet: &'a [i32],
    pub classes: Option<&'a [[u32; CLASSES]]>,
    /// ★ A FINISHED LEVEL'S OWN RUN-ON: each cell's upslope area in 16 m cells, routed over the tile and its neighbours' cells
    /// where held ([`crate::fine::runon::inner_areas`], [`crate::fine::runon::HALO`] — the client's planes route the same window);
    /// read in place of `classes`.
    pub areas: Option<&'a [f64]>,
    pub margin: (&'a [i32], &'a [i32]),
}

/// ★ ONE TILE'S FAR WORDS: the first level's sums cell by cell (the canopy law, the placed bare rock, the outcrop rule), folded by
/// land into every coarser level the copies hold, each named as words over its land. `copies` the tile's levels from [`WORDS_LO`]
/// (the masks); the first level at or under it ([`FirstLevel::level`]), the levels between folded and not named; `None` where the
/// first level's planes have another size than the tile's, or it stands over [`WORDS_LO`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn tile_words(
    field: &mut LawField<'_>,
    (columns, outcrop): (&dyn ColumnField, &OutcropLaws),
    key: TileKey,
    geom: LevelGeom,
    first: &FirstLevel<'_>,
    copies: &WaterLevels,
) -> Option<Vec<Vec<Word>>> {
    let lattice = field.lattice();
    let k0 = first.level;
    if k0 > WORDS_LO {
        return None;
    }
    let side = (1usize << geom.ts) >> k0;
    let per = (1usize << geom.shift) >> k0;
    let m = soil_margin(per);
    let w = side + 2 * m;
    if (first.heights.len() != side * side)
        | (first.wet.len() != side * side)
        | first.classes.is_some_and(|c| c.len() != side * side)
        | first.areas.is_some_and(|a| a.len() != side * side)
        | (first.margin.0.len() != w * w)
        | (first.margin.1.len() != w * w)
    {
        return None;
    }
    let rung = geom.level.rung() + k0 as u8;
    // A class's area in 16 m cells, as the client's reading counts it.
    let to_16 =
        f64::from(1u32 << (2 * u32::from(geom.level.rung().saturating_sub(FineLevel::L2.rung()))));
    let cell_m = crate::gf::Gf::from_i64(i64::from(vd_seed::ladder::cell_m(rung)));
    let base = (key.tx << (geom.ts - k0), key.ty << (geom.ts - k0));
    let full = f64::from(WET_FULL);
    let sea_m = field.sea_m();
    let mut sums = vec![[0.0f64; SUMS]; side * side];
    let mut weight = vec![0.0f64; side * side];
    let mut blocks: std::collections::BTreeMap<(i64, i64), Option<BlockContacts<'_>>> =
        std::collections::BTreeMap::new();
    for cy in 0..side {
        for cx in 0..side {
            let c = cy * side + cx;
            if first.heights[c] == MISSING {
                continue;
            }
            let dry = 1.0 - (f64::from(first.wet[c]) / full).clamp(0.0, 1.0);
            if dry <= 0.0 {
                continue;
            }
            weight[c] = 1.0;
            let (i, j) = (base.0 + cx as i32, base.1 + cy as i32);
            // ★ The canopy law over the cell's own routed run-on (a finished level), else its run-on classes (as
            // `far_canopy::tile_canopy` reads them).
            let classes: Vec<(f64, f64)> = match first.classes.map(|cl| cl[c]) {
                _ if first.areas.is_some() => {
                    let area = first.areas.map_or(1.0, |a| a[c]);
                    vec![(1.0, if area > 1.0 { area } else { 1.0 })]
                }
                Some(counts) if counts.iter().sum::<u32>() > 0 => {
                    let total = f64::from(counts.iter().sum::<u32>());
                    counts
                        .iter()
                        .enumerate()
                        .map(|(b, n)| {
                            (
                                f64::from(*n) / total,
                                crate::fine::runon::class_area(b) * to_16,
                            )
                        })
                        .collect()
                }
                _ => vec![(1.0, 1.0)],
            };
            let nodes: Vec<(f64, u32)> =
                crate::forest::nodes_around(lattice, key.face, rung, (i, j))
                    .iter()
                    .map(|&(n, wt)| (wt.to_f64(), n))
                    .collect();
            let z = f64::from(first.heights[c]) / 4.0;
            if let Some(p) = field.class_parts((z, dry), &classes, &nodes) {
                sums[c][..BARE].copy_from_slice(&[
                    p.trees,
                    p.open,
                    p.herbs,
                    p.grass,
                    p.shrubs,
                    p.shrub_h / SHRUB_H_SCALE_M,
                    f64::from(u8::from(p.wet)),
                ]);
            }
            // ★ The rock at the cell's own height: the rows' height words from the ladder radius.
            let (ni, ta) = crate::artifact::node_and_fraction(lattice, rung, i);
            let (nj, tb) = crate::artifact::node_and_fraction(lattice, rung, j);
            let block = blocks
                .entry((ni, nj))
                .or_insert_with(|| BlockContacts::of(lattice, columns, key.face, ni, nj));
            let h = vd_recipe::Gi::new(
                ((i64::from(first.heights[c]) * crate::units::STEPS_PER_M) >> 2)
                    + i64::from(sea_m) * crate::units::STEPS_PER_M,
            ) << crate::units::LENGTH_BITS;
            if let Some(contacts) = block.as_ref().and_then(|b| b.at(outcrop, ta, tb)) {
                let rock = &mut sums[c][BARE + 1..];
                match contacts.rock(h) {
                    PointRock::Basement { basalt } => rock[drawn_basement(basalt).index()] = 1.0,
                    PointRock::Formation(layer) => {
                        let (coarse, fine, share) = drawn_rocks(&layer);
                        rock[coarse.index()] += f64::from(share) / 255.0;
                        rock[fine.index()] += f64::from(255 - share) / 255.0;
                    }
                }
            }
        }
    }
    // ★ THE BARE ROCK (B376's form, as the client's planes place it — `vd_client::ecotone`'s `bare_cell`): each node's landslides'
    // share sets its threshold over its own square by the soil law's potential, lowest first; a cell is bare by the four nodes round
    // it, each node's verdict at the cell's potential blended by their bilinear weights — so no node's square edge stands in the
    // rock (B233; MEASURED before, 2026-12-15: each node's share placed inside its own square alone drew the 2 500 km island's crest
    // as 8 km squares of rock beside squares of forest).
    let ground = crate::soil::ground_plane(first.margin.0, first.margin.1, w, cell_m);
    // A window cell's potential and hillslope share; `(wx, wy)` in the window (the tile's cell `(cx, cy)` at `(cx + m, cy + m)`).
    let at_w = |wx: usize, wy: usize| -> Option<(f32, f32)> {
        let g = ground[wy * w + wx].as_ref()?;
        let hill =
            f64::from(crate::soil::RIVER_WHOLE - g.river) / f64::from(crate::soil::RIVER_WHOLE);
        let p = g.soil.map(|s| s.potential.to_f64() as f32)?;
        (!p.is_nan()).then_some((p, hill as f32))
    };
    let nodes = (side / per) as i32;
    let node0 = (
        key.tx << (geom.ts - geom.shift),
        key.ty << (geom.ts - geom.shift),
    );
    // Every node of the tile and of the ring round it: its threshold over its own square.
    let mut thresholds: std::collections::BTreeMap<u32, f32> = std::collections::BTreeMap::new();
    for nb in -1..=nodes {
        for na in -1..=nodes {
            let node = crate::artifact::node_at(
                lattice,
                key.face,
                i64::from(node0.0 + na),
                i64::from(node0.1 + nb),
            );
            if thresholds.contains_key(&node) {
                continue;
            }
            let e = field.landslide_share(node).clamp(0.0, 1.0);
            // The square's cells in the window: node `na` starts at the tile's cell `na·per`, the window's `na·per + m`.
            let (x0, y0) = (
                (i64::from(na) * per as i64 + m as i64) as usize,
                (i64::from(nb) * per as i64 + m as i64) as usize,
            );
            let cells: Vec<(f32, f32)> = (0..per * per)
                .filter_map(|q| at_w(x0 + q % per, y0 + q / per))
                .collect();
            let t = threshold(cells, e * (per * per) as f64);
            // (The soil law's own bare cells — a potential at or under nought — are bare whatever the share.)
            thresholds.insert(
                node,
                if t < f32::MIN_POSITIVE {
                    f32::MIN_POSITIVE
                } else {
                    t
                },
            );
        }
    }
    for cy in 0..side {
        for cx in 0..side {
            let c = cy * side + cx;
            if weight[c] <= 0.0 {
                continue;
            }
            let Some((p, hill)) = at_w(cx + m, cy + m) else {
                continue;
            };
            let (i, j) = (base.0 + cx as i32, base.1 + cy as i32);
            let four =
                crate::forest::nodes_around(lattice, key.face, rung, (i, j)).map(|(n, wt)| {
                    let t = thresholds.get(&n).copied();
                    let e = if t.is_some() {
                        0.0
                    } else {
                        field.landslide_share(n).clamp(0.0, 1.0)
                    };
                    (wt.to_f64(), t, e)
                });
            sums[c][BARE] = blended_bare(p, hill, &four);
        }
    }
    // ★ THE LEVELS: the first as computed, each coarser the land-weighted mean of its four (the levels under [`WORDS_LO`] folded
    // and not named); each from [`WORDS_LO`] named over the copies' land.
    let mut out = Vec::with_capacity(copies.heights.len());
    let (mut s, mut level, mut wt) = (side, sums, weight);
    for _ in k0..WORDS_LO {
        (level, wt) = fold_sums(&level, &wt, s);
        s /= 2;
    }
    for (index, (h, wet)) in copies.heights.iter().zip(&copies.wet).enumerate() {
        if index > 0 {
            (level, wt) = fold_sums(&level, &wt, s);
            s /= 2;
        }
        if h.len() != s * s {
            return None;
        }
        let land = mask(h, wet);
        out.push(
            level
                .iter()
                .zip(&land)
                .map(|(cell, &on)| if on { word(cell) } else { [0; PLANES] })
                .collect(),
        );
    }
    Some(out)
}

/// A level's sums folded to the next coarser: each cell the land-weighted mean of its four (`s` the level's side).
fn fold_sums(level: &[[f64; SUMS]], wt: &[f64], s: usize) -> (Vec<[f64; SUMS]>, Vec<f64>) {
    let n = s / 2;
    let mut next = vec![[0.0f64; SUMS]; n * n];
    let mut nw = vec![0.0f64; n * n];
    for y in 0..n {
        for x in 0..n {
            let o = y * n + x;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let c = (2 * y + dy) * s + 2 * x + dx;
                nw[o] += wt[c];
                for (a, v) in next[o].iter_mut().zip(&level[c]) {
                    *a += wt[c] * v;
                }
            }
            if nw[o] > 0.0 {
                for a in &mut next[o] {
                    *a /= nw[o];
                }
            }
        }
    }
    (next, nw)
}

/// A cell's sums named as its word: the canopy's and the bare share's bytes, the rock's two strongest materials and their split.
fn word(cell: &[f64; SUMS]) -> Word {
    let mut out = [0u8; PLANES];
    for (o, v) in out.iter_mut().zip(&cell[..=BARE]) {
        *o = byte(*v);
    }
    let rock = &cell[BARE + 1..];
    let (mut first, mut second) = (None::<usize>, None::<usize>);
    for (m, &v) in rock.iter().enumerate() {
        if v <= 0.0 {
            continue;
        }
        match first {
            Some(f) if v <= rock[f] => {
                if second.is_none_or(|s| v > rock[s]) {
                    second = Some(m);
                }
            }
            _ => {
                second = first;
                first = Some(m);
            }
        }
    }
    if let Some(f) = first {
        out[ROCK] = f as u8 + 1;
        let b = second.map_or(0.0, |s| rock[s]);
        out[ROCK_SPLIT] = byte(rock[f] / (rock[f] + b));
        if let Some(s) = second {
            out[ROCK_SECOND] = s as u8 + 1;
        }
    }
    out
}

/// ★ ONE LEVEL'S WORDS CODED over its land: the planes one after another, each four bytes of length then its code (none for a plane
/// nought over the land). `None` where the words or the mask have another size than the level.
#[must_use]
pub fn encode_level(words: &[Word], land: &[bool], side: usize) -> Option<Vec<u8>> {
    if (words.len() != side * side) | (land.len() != side * side) {
        return None;
    }
    let mut out = Vec::new();
    for p in 0..PLANES {
        let q: Vec<i32> = words
            .iter()
            .zip(land)
            .map(|(w, &on)| if on { i32::from(w[p]) } else { 0 })
            .collect();
        let code = if q.iter().all(|v| *v == 0) {
            Vec::new()
        } else {
            coder::encode_masked(&q, land, side, side)?
        };
        out.extend_from_slice(&(code.len() as u32).to_le_bytes());
        out.extend_from_slice(&code);
    }
    Some(out)
}

/// ★ ONE LEVEL'S WORDS BACK from [`encode_level`]'s bytes over the same land: nought off it. `None` where the bytes do not hold
/// [`PLANES`] codes of the level, or a value passes a byte.
#[must_use]
pub fn decode_level(bytes: &[u8], land: &[bool], side: usize) -> Option<Vec<Word>> {
    if land.len() != side * side {
        return None;
    }
    let mut out = vec![[0u8; PLANES]; side * side];
    let mut rest = bytes;
    for p in 0..PLANES {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let n = u32::from_le_bytes(*len) as usize;
        let code = tail.get(..n)?;
        rest = &tail[n..];
        if n == 0 {
            continue;
        }
        let q = coder::decode_masked(code, land, side, side)?;
        for ((o, v), &on) in out.iter_mut().zip(q).zip(land) {
            if on {
                o[p] = u8::try_from(v).ok()?;
            }
        }
    }
    rest.is_empty().then_some(out)
}

/// ★ A TILE'S WORDS AS THE STORE KEEPS THEM: [`FAR_WORDS_FORM`], [`FAR_WORDS_VERSION`], the first level, the count, then each
/// level's [`encode_level`] block with four bytes of length before it. `None` as [`encode_level`], or where the levels and the
/// copies' disagree in number.
#[must_use]
pub fn encode_tile(levels: &[Vec<Word>], copies: &WaterLevels) -> Option<Vec<u8>> {
    if (levels.len() != copies.heights.len()) | (levels.len() > usize::from(u8::MAX)) {
        return None;
    }
    let mut out = vec![
        FAR_WORDS_FORM,
        FAR_WORDS_VERSION,
        WORDS_LO as u8,
        levels.len() as u8,
    ];
    for ((words, h), wet) in levels.iter().zip(&copies.heights).zip(&copies.wet) {
        let side = level_side(h.len())?;
        let block = encode_level(words, &mask(h, wet), side)?;
        out.extend_from_slice(&(block.len() as u32).to_le_bytes());
        out.extend_from_slice(&block);
    }
    Some(out)
}

/// ★ A STORED ROW'S BLOCKS: its first level and each level's coded block as it stands (the levels' record carries them so); `None`
/// for bytes that are not a row of this version.
#[must_use]
pub fn tile_blocks(bytes: &[u8]) -> Option<(u32, Vec<&[u8]>)> {
    let [FAR_WORDS_FORM, FAR_WORDS_VERSION, lo, count, rest @ ..] = bytes else {
        return None;
    };
    let mut rest = rest;
    let mut out = Vec::with_capacity(usize::from(*count));
    for _ in 0..*count {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let n = u32::from_le_bytes(*len) as usize;
        out.push(tail.get(..n)?);
        rest = &tail[n..];
    }
    rest.is_empty().then_some((u32::from(*lo), out))
}

/// A square level's side from its cell count; `None` where it is not a square.
fn level_side(cells: usize) -> Option<usize> {
    let side = cells.isqrt();
    (side * side == cells).then_some(side)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn levels(side: usize, n: usize) -> WaterLevels {
        let mut out = WaterLevels {
            heights: Vec::new(),
            level: Vec::new(),
            wet: Vec::new(),
        };
        for k in 0..n {
            let s = side >> k;
            out.heights.push(
                (0..s * s)
                    .map(|c| if c % 5 == 0 { MISSING } else { 4 * c as i32 })
                    .collect(),
            );
            out.level.push(vec![MISSING; s * s]);
            out.wet.push(
                (0..s * s)
                    .map(|c| if c % 7 == 0 { WET_FULL } else { 0 })
                    .collect(),
            );
        }
        out
    }

    /// ★ A LEVEL'S LAND is where the copies hold a height not wholly under water; its words code over that land alone and read back,
    /// nought off it; a plane nought everywhere costs only its length; cut bytes or a wrong land refuse.
    /// ★ THE BARE ROCK HAS NO NODE EDGE (2026-12-15, the 2 500 km island's squares): a cell reads the four nodes round it, so
    /// walking from a node that places it to one that does not, its share falls by the nodes' weights — half at the node edge's
    /// middle, never a step; a node with no threshold gives its own share; every node placing it gives its hillslope share.
    #[test]
    fn a_cells_bare_share_blends_its_nodes_verdicts() {
        let (p, hill) = (0.5f32, 0.8f32);
        let placing = Some(1.0f32);
        let not = Some(0.25f32);
        assert_eq!(
            blended_bare(p, hill, &[(1.0, placing, 0.0)]),
            f64::from(hill)
        );
        assert_eq!(blended_bare(p, hill, &[(1.0, not, 0.0)]), 0.0);
        let mut last = f64::from(hill);
        for k in 0..=8 {
            let f = f64::from(k) / 8.0;
            let got = blended_bare(p, hill, &[(1.0 - f, placing, 0.0), (f, not, 0.0)]);
            assert!((got - (1.0 - f) * f64::from(hill)).abs() < 1e-12);
            assert!(last - got <= f64::from(hill) / 8.0 + 1e-12);
            last = got;
        }
        assert_eq!(
            blended_bare(p, hill, &[(0.5, None, 0.4), (0.5, not, 0.0)]),
            0.2
        );
        assert_eq!(blended_bare(p, hill, &[]), 0.0);
    }

    #[test]
    fn a_levels_words_code_over_its_land_and_read_back() {
        let copies = levels(8, 1);
        let land = mask(&copies.heights[0], &copies.wet[0]);
        assert_eq!(land.iter().filter(|l| **l).count(), 64 - 13 - 10 + 2);
        let words: Vec<Word> = (0..64)
            .map(|c| {
                let mut w = [0u8; PLANES];
                if land[c] {
                    w[TREES] = (c * 3) as u8;
                    w[ROCK] = 1 + (c % 3) as u8;
                    w[ROCK_SPLIT] = 200;
                }
                w
            })
            .collect();
        let code = encode_level(&words, &land, 8).expect("codes");
        assert_eq!(decode_level(&code, &land, 8), Some(words.clone()));
        let empty = encode_level(&vec![[0u8; PLANES]; 64], &land, 8).expect("codes");
        assert_eq!(empty.len(), 4 * PLANES);
        assert_eq!(decode_level(&code[..code.len() - 1], &land, 8), None);
        assert_eq!(decode_level(&code, &land[..63], 8), None);
        assert_eq!(encode_level(&words[..63], &land, 8), None);
    }

    /// ★ A TILE'S ROW holds its levels' blocks from the first level, read back block by block; another version or form, or a row
    /// cut short, is no row.
    #[test]
    fn a_tiles_row_holds_its_levels_blocks() {
        let copies = levels(8, 3);
        let words: Vec<Vec<Word>> = copies
            .heights
            .iter()
            .map(|h| (0..h.len()).map(|c| [c as u8; PLANES]).collect())
            .collect();
        let row = encode_tile(&words, &copies).expect("codes");
        let (lo, blocks) = tile_blocks(&row).expect("a row");
        assert_eq!((lo, blocks.len()), (WORDS_LO, 3));
        for ((block, h), wet) in blocks.iter().zip(&copies.heights).zip(&copies.wet) {
            let side = level_side(h.len()).expect("square");
            let land = mask(h, wet);
            let back = decode_level(block, &land, side).expect("decodes");
            for (c, w) in back.iter().enumerate() {
                assert_eq!(
                    *w,
                    if land[c] {
                        [c as u8; PLANES]
                    } else {
                        [0; PLANES]
                    }
                );
            }
        }
        let mut other = row.clone();
        other[1] = FAR_WORDS_VERSION + 1;
        assert_eq!(tile_blocks(&other), None);
        assert_eq!(tile_blocks(&row[..row.len() - 1]), None);
        assert_eq!(encode_tile(&words[..2], &copies), None);
    }

    /// ★ A CELL'S WORD: its canopy and bare bytes; its rock the two strongest materials (one more than their index) and the first's
    /// share of the two; a lone material its whole; no rock none.
    #[test]
    fn a_cells_word_names_its_two_strongest_rocks() {
        let mut cell = [0.0f64; SUMS];
        cell[TREES] = 0.5;
        cell[BARE] = 1.0;
        cell[BARE + 1 + 3] = 0.25;
        cell[BARE + 1 + 9] = 0.75;
        let w = word(&cell);
        assert_eq!((w[TREES], w[BARE]), (128, 255));
        assert_eq!((w[ROCK], w[ROCK_SECOND], w[ROCK_SPLIT]), (10, 4, 191));
        cell[BARE + 1 + 3] = 0.0;
        assert_eq!(
            (
                word(&cell)[ROCK],
                word(&cell)[ROCK_SECOND],
                word(&cell)[ROCK_SPLIT]
            ),
            (10, 0, 255)
        );
        assert_eq!(word(&[0.0; SUMS])[ROCK], 0);
        assert_eq!(
            threshold(vec![(3.0, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0)], 2.0),
            3.0
        );
        assert_eq!(threshold(vec![(1.0, 1.0)], 0.0), f32::NEG_INFINITY);
        assert_eq!(threshold(vec![(1.0, 1.0)], 5.0), f32::INFINITY);
    }
}
