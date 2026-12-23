//! ★ THE FAR WORDS (ruling B399, the owner: "B" → "Yes, replace run-on (Recommended)"; the far design §13): what a far rung draws at
//! each geometry cell, computed ONCE PER WORLD VERSION by the planet's shard at every far copy cell of a 128 m tile (512 m to 4 km
//! on the home planet) — so a far piece draws one word per geometry cell, the very laws the finer rungs draw, only coarser (B227),
//! where the material texel's 3.875 cells and the 8–32 km sources behind it drew the far view 4–14 pixels wide (MEASURED, §12).
//!
//! **WHAT A WORD HOLDS** (a byte a plane, 255ths unless named):
//! - THE CANOPY ([`TREES`] … [`WET`]): the canopy law over the cell's own routed run-on ([`level_areas`]), its ground's slope, its
//!   height and dry share ([`super::field::LawField::law_parts`]) — the trees and the shrubs (on the soil the cell's own rock leaves,
//!   [`super::placing::on_soil`], as the planes of rungs 7–8 lay them), the open green, the herbs, the grass, the shrubs' height
//!   (of [`SHRUB_H_SCALE_M`]) and the willows' wet;
//! - THE BARE ROCK ([`BARE`]): each node's landslides' share (the node law, rulings B375–B376) placed over its cells by the steady
//!   soil law's potential on the copy's own heights, lowest first — [`super::placing::Placing`], the one rule of every level;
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
use crate::fine::read::FineBook;
use crate::fine::runon::{COARSE_BLOCK, HALO, inner_areas};
use crate::fine::stitch::MISSING;
use crate::fine::tile::{FinishedRound, WET_FULL, WaterLevels};
use crate::plants::field::{CellReach, LawField, SHRUB_H_SCALE_M};
use crate::plants::placing::{Placing, on_soil, support_r};
use crate::plants::sub_areas::CoarseGround;
use crate::structure::outcrop::{BlockContacts, ColumnField, drawn_basement, drawn_rocks};
use crate::structure::{OutcropLaws, PointRock};
use crate::substance::MATERIALS;

/// ★ THE ROW'S VERSION: bumped when a law the words read or their form changes (the store's words are made again; 2: a coarse
/// cell's sub-cells by the side rows and the flats' run-on by the coarser surface, rulings B414–B415; 3: a coarse cell's bare rock
/// spread by the change of support and its areas by the shares measured under it, the rung 8/9 wave's two carriers, B419, a far
/// copy's run-on routed on its own cells).
pub const FAR_WORDS_VERSION: u8 = 3;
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

/// ★ A CELL'S BARE SHARE FROM THE NODES ROUND IT (B376's blend, as the client's planes read it): each node's rock at the cell's
/// potential `p` ([`Placing::share`]) on its hillslope share `hill`, the node's own share `e` where it has no placing — blended by
/// the nodes' weights `(weight, placing, e)`.
fn blended_bare(p: f32, hill: f32, nodes: &[(f64, Option<&Placing>, f64)]) -> f64 {
    let (mut sum, mut tot) = (0.0f64, 0.0f64);
    for &(wt, t, e) in nodes {
        sum += wt * t.map_or(e, |t| t.share(p) * f64::from(hill));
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
/// each with the one cell its soil law reads past it, so every node a cell blends (the four round it) has its own placing over
/// its own square, as its own tile reads it (the soil law reads a cell's 3 × 3 window alone). `per` a node's cells at the level.
#[must_use]
pub const fn soil_margin(per: usize) -> usize {
    per + 1
}

/// ★ THE RING ROUND A TILE ITS FINISH DRAWS FOR ITS WORDS ([`words_at_finish`]), in its finest cells, `per` of them to a node: as far
/// as the laws read past its edge — the run-on's window ([`HALO`]), the soil law's ([`soil_margin`]) and the two coarser cells a flat
/// cell's slope is read on (`sub_areas::ground_at`) —, in whole blocks of [`COARSE_BLOCK`] cells, so each coarser cell there has every
/// cell under it.
///
/// **Example.** The home planet's 128 m tile, 64 cells to a node: the soil law reads 65 cells past its edge, the ring is 72.
#[must_use]
pub const fn words_ring(per: usize) -> usize {
    let soil = soil_margin(per);
    let (far, coarser) = (if soil > HALO { soil } else { HALO }, 2 * COARSE_BLOCK);
    (if far > coarser { far } else { coarser }).next_multiple_of(COARSE_BLOCK)
}

/// ★ THE INPUTS AT THE FIRST LEVEL: the level they stand at, its heights (quarter metres over the sea) and wet shares, its own routed
/// run-on ([`level_areas`]) and the heights and wet shares over a margin of [`soil_margin`] cells round it (`(side + 2·margin)²`,
/// the neighbours' cells where held) for the soil law's window.
pub struct FirstLevel<'a> {
    /// ★ THE LEVEL THE LAWS ARE READ AT (2026-12-17, the descent film's wave at the rung 8/9 switch): [`WORDS_LO`] for a far copy;
    /// nought for a FINISHED tile's own 128 m cells — the law the near rungs draw (the client's 128 m planes), folded up to the far
    /// levels by land, so every rung shows one field, only coarser (ruling B227). MEASURED (`examples/far_words_fine.rs`, 40
    /// finished tiles): the copy's 512 m law against the 128 m law folded to 512 m, crowns p95 19/255, grass p95 18/255.
    pub level: u32,
    pub heights: &'a [i32],
    pub wet: &'a [i32],
    /// Each cell's upslope area in 16 m cells ([`level_areas`]) and its ground's slope ([`level_slopes`]).
    pub areas: &'a [f64],
    pub slopes: &'a [f32],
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
        | (first.areas.len() != side * side)
        | (first.slopes.len() != side * side)
        | (first.margin.0.len() != w * w)
        | (first.margin.1.len() != w * w)
    {
        return None;
    }
    let rung = geom.level.rung() + k0 as u8;
    let cell_m = crate::gf::Gf::from_i64(i64::from(vd_seed::ladder::cell_m(rung)));
    let base = (key.tx << (geom.ts - k0), key.ty << (geom.ts - k0));
    let full = f64::from(WET_FULL);
    let sea_m = field.sea_m();
    let mut sums = vec![[0.0f64; SUMS]; side * side];
    let mut weight = vec![0.0f64; side * side];
    let mut blocks: std::collections::BTreeMap<(i64, i64), Option<BlockContacts<'_>>> =
        std::collections::BTreeMap::new();
    // ★ A land cell as the canopy law reads it: its height (m), its dry share, its own routed run-on on the ground it is routed on, and
    // its nodes; `None` for a cell with no height or wholly under water.
    let canopy_at = |cx: usize, cy: usize| {
        let c = cy * side + cx;
        let dry = 1.0 - (f64::from(first.wet[c]) / full).clamp(0.0, 1.0);
        ((first.heights[c] != MISSING) & (dry > 0.0)).then(|| {
            let ground = CoarseGround::own(
                f64::from(first.slopes[c]),
                i64::from(vd_seed::ladder::cell_m(rung)),
            );
            let at = (base.0 + cx as i32, base.1 + cy as i32);
            let nodes = crate::forest::nodes_around(lattice, key.face, rung, at)
                .map(|(n, wt)| (wt.to_f64(), n));
            (
                f64::from(first.heights[c]) / 4.0,
                dry,
                (ground, [(1.0, first.areas[c])]),
                nodes,
            )
        })
    };
    // ★ THE LAW TABULATED (ruling B379): what every cell reads of its nodes first, then each node's table — the law's own values.
    let mut reach = CellReach::default();
    for cy in 0..side {
        for cx in 0..side {
            if let Some((z, _, (ground, classes), nodes)) = canopy_at(cx, cy) {
                field.reach_parts(&mut reach, z, (ground, &classes), &nodes);
            }
        }
    }
    let mut tables = reach.tables();
    for cy in 0..side {
        for cx in 0..side {
            let c = cy * side + cx;
            let Some((z, dry, (ground, classes), nodes)) = canopy_at(cx, cy) else {
                continue;
            };
            weight[c] = 1.0;
            let (i, j) = (base.0 + cx as i32, base.1 + cy as i32);
            // ★ The canopy law over the 16 m areas measured under the cell's own routed run-on, on the ground it is routed on.
            if let Some(p) = field.law_parts(&mut tables, (z, dry), (ground, &classes), &nodes) {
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
    // Every node of the tile and of the ring round it: its placing over its own square.
    let r = support_r(vd_seed::ladder::cell_m(rung).into());
    let mut placings: std::collections::BTreeMap<u32, Placing> = std::collections::BTreeMap::new();
    for nb in -1..=nodes {
        for na in -1..=nodes {
            let node = crate::artifact::node_at(
                lattice,
                key.face,
                i64::from(node0.0 + na),
                i64::from(node0.1 + nb),
            );
            if placings.contains_key(&node) {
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
            placings.insert(node, Placing::of(cells, e * (per * per) as f64, r));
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
                    let t = placings.get(&n);
                    let e = if t.is_some() {
                        0.0
                    } else {
                        field.landslide_share(n).clamp(0.0, 1.0)
                    };
                    (wt.to_f64(), t, e)
                });
            let bare = blended_bare(p, hill, &four);
            sums[c][BARE] = bare;
            // ★ THE CROWNS ON THE SOIL THIS CELL'S ROCK LEAVES, as the planes of rungs 7–8 lay them ([`on_soil`]): before, the words'
            // trees took the node's mean rock and stood on the crests' rock too, so rung 9 hid the lines rung 8 drew bare.
            let left = on_soil(sums[c][TREES] + sums[c][SHRUBS], bare);
            sums[c][TREES] *= left;
            sums[c][SHRUBS] *= left;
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

/// ★ A LEVEL'S OWN RUN-ON (rulings B377, B414–B415, B419: every level reads the water of its own ground): each cell's upslope area in
/// 16 m cells, routed over the level-`k` heights of the tile `key` and of its neighbours within [`HALO`] cells where `book` holds
/// them (gaps where it does not, as the client's planes route), its flats by the coarser surface. `side` the level's tile's cells.
///
/// **Why a far copy routes its own cells.** Its record's run-on classes were counted once, when the tile was solved, by the routing
/// of that day; a tile solved before the flats gathered water (B414–B415) says so for ever, and a tile finished later stood beside
/// it on another count — a straight edge along the solved tiles on every plain (MEASURED, 2026-12-22, 60 tiles of one plain: the copy's
/// trees 46 of 255 against the finished tile's 68).
#[must_use]
pub fn level_areas(
    book: &FineBook,
    (key, k): (TileKey, u32),
    side: usize,
    geom: LevelGeom,
) -> Option<Vec<f64>> {
    let (x0, y0) = (
        i64::from(key.tx) * side as i64 - HALO as i64,
        i64::from(key.ty) * side as i64 - HALO as i64,
    );
    let wn = (side + 2 * HALO) as i64;
    let mut win = Vec::with_capacity((wn * wn) as usize);
    for y in 0..wn {
        for x in 0..wn {
            let z = book.sample_at(key.face, k, x0 + x, y0 + y);
            win.push(
                z.filter(|z| *z != MISSING)
                    .map_or(f64::NAN, |z| f64::from(z) / 4.0),
            );
        }
    }
    // The areas in 16 m cells, as the client's reading counts them (a 128 m cell holds 64).
    let rung = geom.level.rung() + k as u8;
    let to_16 = f64::from(1u32 << (2 * u32::from(rung.saturating_sub(FineLevel::L2.rung()))));
    let areas = inner_areas(&win, side, HALO)?;
    Some(areas.iter().map(|a| a * to_16).collect())
}

/// ★ A LEVEL'S GROUND'S SLOPES (ruling B419: how the 16 m cells under a cell share its water): each cell's of the tile `key`'s level
/// `k`, as the client's planes read them ([`super::sub_areas::ground_at`]). `side` the level's tile's cells.
#[must_use]
pub fn level_slopes(book: &FineBook, (key, k): (TileKey, u32), side: usize) -> Vec<f32> {
    let s = side as i64;
    let (x0, y0) = (i64::from(key.tx) * s, i64::from(key.ty) * s);
    let slope = |x: i64, y: i64| {
        super::sub_areas::ground_at(book, key.face, k, (x0 + x, y0 + y)).slope as f32
    };
    (0..s)
        .flat_map(|y| (0..s).map(move |x| (x, y)))
        .map(|(x, y)| slope(x, y))
        .collect()
}

/// The soil law's window at the level `k` of the tile `key`: its heights `h` and wet shares over [`soil_margin`] cells round it —
/// the neighbours' cells where `book` holds them, the tile's own edge past them (`side` and `per` the level's tile's and node's
/// cells).
fn soil_window(
    book: &FineBook,
    (key, k): (TileKey, u32),
    (side, per): (usize, usize),
    (h, wet): (&[i32], &[i32]),
) -> (Vec<i32>, Vec<i32>) {
    let m = soil_margin(per);
    let w = side + 2 * m;
    let s = side as i64;
    let (x0, y0) = (i64::from(key.tx) * s, i64::from(key.ty) * s);
    let (mut mh, mut mw) = (Vec::with_capacity(w * w), Vec::with_capacity(w * w));
    for y in 0..w {
        for x in 0..w {
            let (dx, dy) = (x as i64 - m as i64, y as i64 - m as i64);
            let own = (dx.clamp(0, s - 1) + dy.clamp(0, s - 1) * s) as usize;
            let inside = (0..s).contains(&dx) & (0..s).contains(&dy);
            let near = (!inside)
                .then(|| {
                    let z = book.sample_at(key.face, k, x0 + dx, y0 + dy)?;
                    let wt = book.wet_at(key.face, k, x0 + dx, y0 + dy)?;
                    (z != MISSING).then_some((z, wt))
                })
                .flatten();
            let (z, wt) = near.unwrap_or((h[own], wet[own]));
            mh.push(if z == MISSING { 0 } else { z });
            mw.push(wt);
        }
    }
    (mh, mw)
}

/// ★ A FINISHED TILE'S WORDS FROM ITS OWN CELLS (`whole` its levels from nought): the run-on routed over the tile and its
/// neighbours' cells where `book` holds them (gaps where it does not, as the client's planes route), the soil window over the same
/// cells, the law at every cell, folded up to the copies' levels — the near rungs' own field, only coarser (ruling B401).
#[must_use]
pub fn finished_words(
    field: &mut LawField<'_>,
    rules: (&dyn ColumnField, &OutcropLaws),
    (book, key): (&FineBook, TileKey),
    geom: LevelGeom,
    whole: &WaterLevels,
    copies: &WaterLevels,
) -> Option<Vec<Vec<Word>>> {
    let side = 1usize << geom.ts;
    let (h, wet) = (whole.heights.first()?, whole.wet.first()?);
    let areas = level_areas(book, (key, 0), side, geom)?;
    let slopes = level_slopes(book, (key, 0), side);
    let (mh, mw) = soil_window(book, (key, 0), (side, 1usize << geom.shift), (h, wet));
    let first = FirstLevel {
        level: 0,
        heights: h,
        wet,
        areas: &areas,
        slopes: &slopes,
        margin: (&mh, &mw),
    };
    tile_words(field, rules, key, geom, &first, copies)
}

/// ★ A TILE'S WORDS ROW AT ITS FINISH (ruling B399: the planet's shard computes the far words): [`finished_words`] over the ground the
/// finish itself draws — the tile and [`words_ring`] cells of its neighbours' own finished ground —, coded for the store
/// ([`encode_tile`]). `None` as those, or where the ground makes no book.
///
/// **Why at the finish.** The words were first made by an offline pass over a store (`examples/far_words.rs`), so a tile solved after
/// the pass had none: FOUND 2026-12-22, 6 239 of the home planet's 13 382 finished tiles, every one solved live near a player, drew
/// their far view by the older reading beside tiles that drew it by the words. Made here, a tile has its words from the moment it
/// stands, always from the ground of the same nine raw tiles, whatever tiles the shard holds beside it.
#[must_use]
pub fn words_at_finish(
    field: &mut LawField<'_>,
    rules: (&dyn ColumnField, &OutcropLaws),
    round: &FinishedRound,
) -> Option<Vec<u8>> {
    let book = round.book(field.sea_m())?;
    let copies = round.levels.from_level(WORDS_LO);
    let words = finished_words(
        field,
        rules,
        (&book, round.key),
        round.geom,
        &round.levels,
        &copies,
    )?;
    encode_tile(&words, &copies)
}

/// ★ A FAR COPY'S WORDS (a tile kept from [`WORDS_LO`] up): the law at its first level's cells, over the run-on routed on them
/// ([`level_areas`]) and the soil window of the same level, both over the neighbours' cells where `book` holds them.
#[must_use]
pub fn copy_words(
    field: &mut LawField<'_>,
    rules: (&dyn ColumnField, &OutcropLaws),
    (book, key): (&FineBook, TileKey),
    geom: LevelGeom,
    copies: &WaterLevels,
) -> Option<Vec<Vec<Word>>> {
    let (h, wet) = (copies.heights.first()?, copies.wet.first()?);
    let (side, per) = (
        (1usize << geom.ts) >> WORDS_LO,
        (1usize << geom.shift) >> WORDS_LO,
    );
    let areas = level_areas(book, (key, WORDS_LO), side, geom)?;
    let slopes = level_slopes(book, (key, WORDS_LO), side);
    let (mh, mw) = soil_window(book, (key, WORDS_LO), (side, per), (h, wet));
    let first = FirstLevel {
        level: WORDS_LO,
        heights: h,
        wet,
        areas: &areas,
        slopes: &slopes,
        margin: (&mh, &mw),
    };
    tile_words(field, rules, key, geom, &first, copies)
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

    /// ★ THE BARE ROCK HAS NO NODE EDGE (2026-12-15, the 2 500 km island's squares): a cell reads the four nodes round it, so
    /// walking from a node that places it to one that does not, its share falls by the nodes' weights — half at the node edge's
    /// middle, never a step; a node with no placing gives its own share; every node placing it gives its hillslope share.
    #[test]
    fn a_cells_bare_share_blends_its_nodes_verdicts() {
        let (p, hill) = (0.5f32, 0.8f32);
        let (on, off) = (Placing::Whole(1.0), Placing::Whole(0.25));
        let (placing, not) = (Some(&on), Some(&off));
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

    /// ★ THE RING A FINISH DRAWS holds every window the words read past the tile's edge, in whole blocks: the soil law's where a node is
    /// as wide as the run-on's halo (the home planet, 72 cells), the halo alone where nodes are narrower, never under it.
    #[test]
    fn the_finishs_ring_holds_the_words_windows() {
        assert_eq!([64, 32, 16, 1].map(words_ring), [72, 64, 64, 64]);
        for per in [1usize, 16, 63, 64, 128] {
            let ring = words_ring(per);
            assert!(ring >= HALO, "{per}");
            assert!(ring >= soil_margin(per), "{per}");
            assert_eq!(ring.next_multiple_of(COARSE_BLOCK), ring, "{per}");
        }
    }

    /// ★ A LEVEL'S LAND is where the copies hold a height not wholly under water; its words code over that land alone and read back,
    /// nought off it; a plane nought everywhere costs only its length; cut bytes or a wrong land refuse.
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
    }
}
