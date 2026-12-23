//! ★ THE RUN-ON AND ITS FOLD (ruling B377, `docs/investigation/2026-12-09/runon_fold_design.md`): a place's upslope area on a
//! level's ground — the water the valleys gather, which the canopy law reads as `rain + runoff·(A − 1)` — and the count of a
//! tile's finest cells in each class of that area under every coarser cell, so a far cell reads the law over the DISTRIBUTION
//! of the areas under it (the law is nonlinear in `A`; a mean area would not do).
//!
//! ONE implementation for both hosts (SL10's spirit): the client's near run-on plane and the planet's shard's far copies call
//! the same [`runon_cells`]. Its arithmetic is plain IEEE add, subtract, multiply, divide and comparison in a fixed order (the
//! cells sorted high to low by [`f64::total_cmp`], ties in index order), so it gives the same bytes on any host and core count
//! (B64). The fold ([`fold_levels`]) counts integers and sums them exactly.
//!
//! **Example.** A ridge cell holds an area of 1 (itself), class 0; a 128 m valley floor gathering 300 cells holds class 7; a
//! 512 m cell over a hillside and its gully counts, say, 9 cells of class 0, 4 of class 1–2 and 3 of classes 4–6.

use std::f64::consts::SQRT_2;

/// ★ THE RUN-ON CLASSES (ruling B377 §2): class `b` holds the areas `2^b ≤ A < 2^(b + 1)` in the level's own cells, the last
/// every area from `2^(CLASSES − 1)` up (≥ 128 cells: ≥ 2 km² on the home planet's 128 m level).
pub const CLASSES: usize = 8;

/// The eight neighbours: the step, its length in cells and the contour length it drains across (half a side across a side,
/// 0.354 across a corner).
const STEPS: [(i64, i64, f64, f64); 8] = [
    (1, 0, 1.0, 0.5),
    (-1, 0, 1.0, 0.5),
    (0, 1, 1.0, 0.5),
    (0, -1, 1.0, 0.5),
    (1, 1, SQRT_2, 0.354),
    (1, -1, SQRT_2, 0.354),
    (-1, 1, SQRT_2, 0.354),
    (-1, -1, SQRT_2, 0.354),
];

/// ★ QUINN'S MULTIPLE-FLOW UPSLOPE AREA (Quinn et al. 1991; the gully snow's split, B282; moved from the client by B377): each
/// cell's count of the cells draining through it, itself included, over a `w × w` raster of heights (metres; NaN for none),
/// each cell passing what it holds to its lower neighbours by `tan β · L` (L 0.5 across a side, 0.354 across a corner) — so no
/// grid direction is favoured. Cells without a height pass nothing and receive nothing. The cells are walked from the highest
/// down (ties in index order); a cell's column and row are counted along the raster, never divided out of its index (the
/// crate's integer-division lint).
#[must_use]
pub fn runon_cells(h: &[f64], w: usize) -> Vec<f64> {
    let wi = w as i64;
    // Each cell with a height, with its column and row, in index order.
    let mut order: Vec<(usize, i64, i64)> = Vec::with_capacity(h.len());
    let (mut x, mut y) = (0i64, 0i64);
    for (i, z) in h.iter().enumerate() {
        if z.is_finite() {
            order.push((i, x, y));
        }
        x += 1;
        if x == wi {
            x = 0;
            y += 1;
        }
    }
    order.sort_by(|a, b| h[b.0].total_cmp(&h[a.0]));
    let mut area: Vec<f64> = h
        .iter()
        .map(|z| if z.is_finite() { 1.0 } else { 0.0 })
        .collect();
    for (i, x, y) in order {
        let mut weights = [(0usize, 0.0f64); 8];
        let mut total = 0.0;
        for (k, (dx, dy, d, l)) in STEPS.iter().enumerate() {
            let (xx, yy) = (x + dx, y + dy);
            if xx < 0 || yy < 0 || xx >= wi || yy >= wi {
                continue;
            }
            let j = (yy * wi + xx) as usize;
            let drop = h[i] - h[j];
            if h[j].is_finite() && drop > 0.0 {
                let wgt = drop / d * l;
                weights[k] = (j, wgt);
                total += wgt;
            }
        }
        if total > 0.0 {
            let give = area[i];
            for (j, wgt) in weights {
                if wgt > 0.0 {
                    area[j] += give * wgt / total;
                }
            }
        }
    }
    area
}

/// ★ A RUN-ON AREA'S CLASS (ruling B377 §2): `min(CLASSES − 1, ⌊log₂ A⌋)` by comparison with the powers of two (no logarithm);
/// an area under 2 (or none, NaN) is class 0.
#[must_use]
pub fn class_of(area: f64) -> usize {
    let (mut b, mut bound) = (0usize, 2.0f64);
    while b + 1 < CLASSES && area >= bound {
        b += 1;
        bound *= 2.0;
    }
    b
}

/// ★ A CLASS'S REPRESENTATIVE AREA (ruling B377 §2): `2^(b + ½)` in the level's cells — the middle of its octave on the
/// logarithm's scale; past the last class the last.
#[must_use]
pub fn class_area(b: usize) -> f64 {
    f64::from(1u32 << b.min(CLASSES - 1)) * SQRT_2
}

/// ★ THE RUN-ON FOLD (ruling B377 §2–§3): over a finished square `side × side` of level-0 cells (row-major, `side` a power of
/// two) with each cell's run-on area in level-0 cells ([`runon_cells`]), the count of its level-0 cells in each run-on class
/// ([`class_of`]) under every cell of each level `k` in `lo..=top` — a level-`k` cell the `2^k × 2^k` level-0 cells under it,
/// its level's rows `side >> k` cells long; level `k` at index `k − lo`. A level's counts are exactly the sums of the finer
/// level's four cells', and each cell's counts sum to `4^k`. `None` where `side` is not a power of two, `area` is not the
/// square, `lo > top`, or the square does not halve `top` times.
///
/// **Example.** A 4 × 4 square whose cells hold the areas 1 to 16 in order: level 1's first cell (areas 1, 2, 5, 6) counts one
/// cell of class 0, one of class 1 and two of class 2; level 2's one cell counts 1, 2, 4, 8 and 1 of classes 0–4.
#[must_use]
pub fn fold_levels(area: &[f64], side: usize, lo: u8, top: u8) -> Option<Vec<Vec<[u32; CLASSES]>>> {
    if !side.is_power_of_two()
        | (side.checked_mul(side) != Some(area.len()))
        | (lo > top)
        | (u32::from(top) > side.trailing_zeros())
    {
        return None;
    }
    let mut level: Vec<[u32; CLASSES]> = area
        .iter()
        .map(|&a| {
            let mut c = [0u32; CLASSES];
            c[class_of(a)] = 1;
            c
        })
        .collect();
    let mut out = Vec::with_capacity(usize::from(top - lo) + 1);
    let mut n = side;
    for k in 0..=top {
        if k >= lo {
            out.push(level.clone());
        }
        if k < top {
            level = halve(&level, n);
            n >>= 1;
        }
    }
    Some(out)
}

/// ★ THE RUN-ON'S HALO (ruling B377 §3): the cells of a level round a tile whose inflow the tile's run-on counts — 64, one
/// 8 km node of the home planet's 128 m level; the same on the client's near run-on plane and the planet's shard's fold, so
/// both route the same window.
pub const HALO: usize = 64;

/// ★ THE FLATS' WATER WITHOUT SEAMS (2026-12-19, rulings B414–B415; the far design §19): a window's run-on breaks its height
/// ties by the coarser surface ([`runon_cells_tied`] on [`coarse_surface`]) — a quarter-metre tie is a slope under the
/// heights' quantum, and the coarser level's mean surface is that slope. MEASURED (`examples/canopy_levels.rs`, the plain's
/// 128 m tile): the 16 m flats (30–76 % of a plain tile's cells) gathered no water, so the plain's 16 m crowns read 0.504 where
/// the 128 m law read 0.832; Barnes et al. 2014's flat routing, read per window, gave every 16 m tile its own outlets on a flat
/// wider than the window (the tiles' squares and radial fans: REFUSED); the tie by the coarser surface is the same on every
/// window (the 16 m fold 0.730, no fan). The bench's control: off, the routing before it byte for byte.
static TIE_BY_COARSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Set the tie rule ([`TIE_BY_COARSE`]; off a bench's control).
pub fn set_tie_by_coarse(on: bool) {
    TIE_BY_COARSE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// (A bench's) the halo a field's run-on window takes in place of [`halo_of`]'s (nought: the level's own) — the window edge's
/// step on a routed plain measured against the halo.
static HALO_BENCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Set the bench's halo ([`HALO_BENCH`]; nought the game's [`HALO`]).
pub fn set_halo_bench(cells: usize) {
    HALO_BENCH.store(cells, std::sync::atomic::Ordering::Relaxed);
}

/// ★ THE 16 m LEVEL'S RUN-ON HALO (2026-12-19, the far design §19): 256 cells (4 km) — the upslope area at which the canopy
/// law's crowns stand at their plateau (MEASURED on the plain: 0.832 at 2⁷ cells, 0.836 at 2⁸, 0.840 at 2¹⁰), so a path cut at
/// the window's edge no longer changes a crown. With the flats routed ([`TIE_BY_COARSE`]) the plain's paths run kilometres:
/// MEASURED the 16 m tiles' edge step (the mean |Δ crowns| of neighbours across an edge over the pairs beside it) 1.04 before,
/// 1.17 at [`HALO`]'s 64, 1.05 at 256. The 128 m level keeps [`HALO`] (its rows saturate within 32 cells).
pub const HALO_FINE: usize = 256;

/// The halo a level's run-on window takes ([`HALO`] at 128 m, [`HALO_FINE`] at 16 m), or the bench's.
#[must_use]
pub fn halo_of(level: super::level::FineLevel) -> usize {
    match HALO_BENCH.load(std::sync::atomic::Ordering::Relaxed) {
        0 => match level {
            super::level::FineLevel::L1 => HALO,
            super::level::FineLevel::L2 => HALO_FINE,
        },
        n => n,
    }
}

/// ★ THE COARSER LEVEL'S BLOCK: the fine levels' ratio (16 m in 128 m; 128 m in the 1 024 m cells), the cells a coarser cell
/// holds along a side.
pub const COARSE_BLOCK: usize = 8;

/// ★ THE COARSER SURFACE UNDER A WINDOW (bench, [`TIE_BY_COARSE`]): each [`COARSE_BLOCK`]² block's mean height (the blocks on
/// the level's own grid where the window's halo is a multiple of the block), read bilinearly at every cell's centre — the
/// ground's mean slope below a quantum's resolution; NaN where no block near holds a height.
#[must_use]
pub fn coarse_surface(h: &[f64], w: usize) -> Vec<f64> {
    let b = COARSE_BLOCK;
    let nb = w.div_ceil(b);
    let mut mean = vec![f64::NAN; nb * nb];
    for by in 0..nb {
        for bx in 0..nb {
            let (mut sum, mut n) = (0.0f64, 0.0f64);
            for y in by * b..((by + 1) * b).min(w) {
                for x in bx * b..((bx + 1) * b).min(w) {
                    let z = h[y * w + x];
                    if z.is_finite() {
                        sum += z;
                        n += 1.0;
                    }
                }
            }
            if n > 0.0 {
                mean[by * nb + bx] = sum / n;
            }
        }
    }
    let bf = b as f64;
    let at = |c: usize| -> (usize, usize, f64) {
        let u = ((c as f64 + 0.5) / bf - 0.5).max(0.0);
        let i0 = (u.floor() as usize).min(nb - 1);
        let i1 = (i0 + 1).min(nb - 1);
        (i0, i1, u - i0 as f64)
    };
    let mut out = Vec::with_capacity(w * w);
    for y in 0..w {
        let (j0, j1, fy) = at(y);
        for x in 0..w {
            let (i0, i1, fx) = at(x);
            let (mut sum, mut wt) = (0.0f64, 0.0f64);
            for (j, wy) in [(j0, 1.0 - fy), (j1, fy)] {
                for (i, wx) in [(i0, 1.0 - fx), (i1, fx)] {
                    let m = mean[j * nb + i];
                    if m.is_finite() && wx * wy > 0.0 {
                        sum += m * wx * wy;
                        wt += wx * wy;
                    }
                }
            }
            out.push(if wt > 0.0 { sum / wt } else { f64::NAN });
        }
    }
    out
}

/// ★ [`runon_cells`] WITH ITS HEIGHT TIES BROKEN BY `tie` (bench, [`TIE_BY_COARSE`]): a neighbour at the same height passes
/// water where the coarser surface `tie` stands lower there, by that surface's drop — the cells walked by height, then by
/// `tie`, then in index order, so the routing stays acyclic; a tie in both passes nothing (a level flat gathers its own rain).
#[must_use]
pub fn runon_cells_tied(h: &[f64], tie: &[f64], w: usize) -> Vec<f64> {
    let wi = w as i64;
    let mut order: Vec<(usize, i64, i64)> = Vec::with_capacity(h.len());
    let (mut x, mut y) = (0i64, 0i64);
    for (i, z) in h.iter().enumerate() {
        if z.is_finite() {
            order.push((i, x, y));
        }
        x += 1;
        if x == wi {
            x = 0;
            y += 1;
        }
    }
    let t = |i: usize| if tie[i].is_finite() { tie[i] } else { f64::NEG_INFINITY };
    order.sort_by(|a, b| h[b.0].total_cmp(&h[a.0]).then(t(b.0).total_cmp(&t(a.0))));
    let mut area: Vec<f64> = h
        .iter()
        .map(|z| if z.is_finite() { 1.0 } else { 0.0 })
        .collect();
    for (i, x, y) in order {
        let mut weights = [(0usize, 0.0f64); 8];
        let mut total = 0.0;
        for (k, (dx, dy, d, l)) in STEPS.iter().enumerate() {
            let (xx, yy) = (x + dx, y + dy);
            if xx < 0 || yy < 0 || xx >= wi || yy >= wi {
                continue;
            }
            let j = (yy * wi + xx) as usize;
            if !h[j].is_finite() {
                continue;
            }
            let drop = if h[i] > h[j] {
                h[i] - h[j]
            } else if h[i] == h[j] && t(i) > t(j) {
                t(i) - t(j)
            } else {
                0.0
            };
            if drop > 0.0 {
                let wgt = drop / d * l;
                weights[k] = (j, wgt);
                total += wgt;
            }
        }
        if total > 0.0 {
            let give = area[i];
            for (j, wgt) in weights {
                if wgt > 0.0 {
                    area[j] += give * wgt / total;
                }
            }
        }
    }
    area
}

/// ★ A SQUARE'S RUN-ON (ruling B377 §3): over a `w × w` window of heights (metres; NaN for none), `w = side + 2·halo`, the
/// run-on routed over the whole window ([`runon_cells`]) and the inner `side × side` square's areas, row by row — so the
/// square's edge cells see the slopes beyond them. `None` where the window is not that size.
#[must_use]
pub fn inner_areas(h: &[f64], side: usize, halo: usize) -> Option<Vec<f64>> {
    let w = side + 2 * halo;
    if h.len() != w * w {
        return None;
    }
    let area = if TIE_BY_COARSE.load(std::sync::atomic::Ordering::Relaxed) {
        runon_cells_tied(h, &coarse_surface(h, w), w)
    } else {
        runon_cells(h, w)
    };
    let mut out = Vec::with_capacity(side * side);
    for row in area.chunks_exact(w).skip(halo).take(side) {
        out.extend_from_slice(&row[halo..halo + side]);
    }
    Some(out)
}

/// ★ A TILE'S RUN-ON FOLD (ruling B377 §3: ONE function for the planet's shard): [`inner_areas`] of the window folded into the
/// levels `lo..=top` ([`fold_levels`]). `None` as either.
///
/// **Example.** The home planet's 128 m tile: a 640 × 640 window of its finished ground and its neighbours' 64 cells round it,
/// folded into levels 2–5 — 128², 64², 32² and 16² cells, each with its eight classes' counts.
#[must_use]
pub fn square_fold(
    h: &[f64],
    side: usize,
    halo: usize,
    lo: u8,
    top: u8,
) -> Option<Vec<Vec<[u32; CLASSES]>>> {
    fold_levels(&inner_areas(h, side, halo)?, side, lo, top)
}

/// One level's counts summed over each two-by-two block of a square `n` cells wide (`n` even).
fn halve(level: &[[u32; CLASSES]], n: usize) -> Vec<[u32; CLASSES]> {
    let m = n >> 1;
    let mut out = vec![[0u32; CLASSES]; m * m];
    for by in 0..m {
        for bx in 0..m {
            let o = &mut out[by * m + bx];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let c = &level[((by << 1) + dy) * n + (bx << 1) + dx];
                for (t, s) in o.iter_mut().zip(c) {
                    *t += s;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rounded to a billionth: the multiple-flow split's sums compared as the hand's arithmetic gives them.
    fn r9(v: f64) -> i64 {
        (v * 1.0e9).round() as i64
    }

    /// A plus of five cells, its corners without a height: the centre (10 m) passes a quarter of itself to each arm (5 m: a
    /// drop of 5 over a side, `5 · 0.5` each, the corners passing nothing); the arms are pits (the centre above, each other
    /// across a corner at the same height, the raster's edge beyond), so each holds 1¼ and the corners nought — exactly.
    #[test]
    fn a_plus_splits_its_centre_into_quarters_and_the_missing_cells_take_nothing() {
        let nan = f64::NAN;
        let h = [nan, 5.0, nan, 5.0, 10.0, 5.0, nan, 5.0, nan];
        assert_eq!(
            runon_cells(&h, 3),
            vec![0.0, 1.25, 0.0, 1.25, 1.0, 1.25, 0.0, 1.25, 0.0]
        );
    }

    /// A 4 × 4 ramp falling one metre a row: the top row gathers nothing (1 each); a second row's edge cell takes the share of
    /// the cell above it (a side's `0.5` against its own total, `0.5 + c` at the edge) and of the one beside it (a corner's
    /// `c = 0.354/√2` against `0.5 + 2c`); the bottom row, all pits, holds the sixteen cells.
    #[test]
    fn a_ramp_passes_its_rows_down_to_the_bottom_row() {
        let h: Vec<f64> = (0..4).flat_map(|y| [f64::from(3 - y); 4]).collect();
        let a = runon_cells(&h, 4);
        assert_eq!(a[0..4], [1.0; 4]);
        let c = 1.0 / SQRT_2 * 0.354;
        let edge = 1.0 + 0.5 / (0.5 + c) + c / (0.5 + 2.0 * c);
        assert_eq!(r9(a[4]), r9(edge));
        assert_eq!(r9(a[7]), r9(edge));
        assert_eq!(r9(a[12..16].iter().sum::<f64>()), r9(16.0));
    }

    /// A 5 × 5 V valley (the sides 10 m a column over its floor, the floor falling a metre a row): the ridges' top cells
    /// gather nothing, and the floor's last cell, the only pit, holds all twenty-five cells.
    #[test]
    fn a_v_valley_gathers_every_cell_at_its_outlet() {
        let h: Vec<f64> = (0..5i32)
            .flat_map(|y| (0..5i32).map(move |x| f64::from(10 * (x - 2).abs() + 4 - y)))
            .collect();
        let a = runon_cells(&h, 5);
        assert_eq!((a[0], a[4]), (1.0, 1.0));
        assert_eq!(r9(a[22]), r9(25.0));
    }

    /// An empty raster and a raster of no heights pass nothing.
    #[test]
    fn no_heights_no_run_on() {
        assert_eq!(runon_cells(&[], 0), Vec::<f64>::new());
        assert_eq!(runon_cells(&[f64::NAN; 4], 2), vec![0.0; 4]);
    }

    /// The classes' edges: 1 and just under 2 are class 0, 2 class 1, just under 128 class 6, 128 and a billion the last;
    /// NaN class 0. Each class's area is the middle of its octave.
    #[test]
    fn the_classes_split_at_the_powers_of_two() {
        assert_eq!(
            [1.0, 1.999, 2.0, 127.9, 128.0, 1.0e9, f64::NAN].map(class_of),
            [0, 0, 1, 6, 7, 7, 0]
        );
        assert_eq!(class_area(0), SQRT_2);
        assert_eq!(class_area(3), 8.0 * SQRT_2);
        assert_eq!(class_area(9), 128.0 * SQRT_2);
    }

    /// The fold of a 4 × 4 square of the areas 1 to 16: the counts the example states, every cell's counts summing to `4^k`,
    /// and each level the exact sums of the finer level's four cells.
    #[test]
    fn the_fold_counts_each_class_and_sums_exactly() {
        let area: Vec<f64> = (1..=16).map(f64::from).collect();
        let f = fold_levels(&area, 4, 0, 2).expect("a square of a power of two");
        assert_eq!(f.len(), 3);
        assert_eq!(f[0].len(), 16);
        assert_eq!(f[0][5], [0, 0, 1, 0, 0, 0, 0, 0]);
        assert_eq!(f[1][0], [1, 1, 2, 0, 0, 0, 0, 0]);
        assert_eq!(f[2], vec![[1, 2, 4, 8, 1, 0, 0, 0]]);
        for (k, plane) in f.iter().enumerate() {
            for cell in plane {
                assert_eq!(cell.iter().sum::<u32>(), 1u32 << (2 * k));
            }
        }
        let mut sum = [0u32; CLASSES];
        for cell in &f[1] {
            for (s, c) in sum.iter_mut().zip(cell) {
                *s += c;
            }
        }
        assert_eq!(sum, f[2][0]);
        // From level 1 alone: the same level-1 and level-2 planes.
        assert_eq!(fold_levels(&area, 4, 1, 2), Some(f[1..].to_vec()));
    }

    /// ★ A SQUARE'S RUN-ON SEES ITS HALO (ruling B377 §3): a 2 × 2 square in a 4 × 4 ramp (a halo of one) gathers the rows
    /// above it, so its lower row holds more than the square alone would give it; the square's fold is the fold of those areas;
    /// a window of the wrong size is refused.
    #[test]
    fn a_squares_run_on_counts_the_halo_above_it() {
        let h: Vec<f64> = (0..4).flat_map(|y| [f64::from(3 - y); 4]).collect();
        let whole = runon_cells(&h, 4);
        let inner = inner_areas(&h, 2, 1).expect("a window of the square's size");
        assert_eq!(inner, vec![whole[5], whole[6], whole[9], whole[10]]);
        // Alone, the square's top row would gather nothing; with the halo it holds the row above's share.
        assert_eq!(runon_cells(&[2.0, 2.0, 1.0, 1.0], 2)[..2], [1.0, 1.0]);
        assert_ne!(inner[0], 1.0);
        assert_eq!(square_fold(&h, 2, 1, 0, 1), fold_levels(&inner, 2, 0, 1));
        assert_eq!(inner_areas(&h, 3, 1), None);
        assert_eq!(square_fold(&h, 3, 1, 0, 1), None);
    }

    /// A side not a power of two, an area not the square, the levels the wrong way round, or more levels than the side
    /// halves: refused.
    #[test]
    fn a_fold_that_cannot_be_made_is_refused() {
        assert_eq!(fold_levels(&[1.0; 9], 3, 0, 1), None);
        assert_eq!(fold_levels(&[1.0; 15], 4, 0, 1), None);
        assert_eq!(fold_levels(&[1.0; 16], 4, 2, 1), None);
        assert_eq!(fold_levels(&[1.0; 16], 4, 0, 3), None);
        assert_eq!(fold_levels(&[], 0, 0, 0), None);
    }

    /// ★ A quantised flat on a tilted coarser surface (B414–B415): the heights all tie, the coarser surface falls along the rows
    /// — the tied routing passes the water down the tilt as a slope would (the last column gathers every row's cells), where the
    /// routing by the heights alone leaves each cell its own.
    #[test]
    fn a_tied_flat_drains_down_its_coarser_surface() {
        let w = 16;
        let h = vec![10.0; w * w];
        let tilt: Vec<f64> = (0..w * w).map(|i| -((i % w) as f64) * 0.01).collect();
        assert!(runon_cells(&h, w).iter().all(|&a| a == 1.0));
        let area = runon_cells_tied(&h, &tilt, w);
        // Every cell's water ends in the last column; the first column holds only itself.
        let last: f64 = (0..w).map(|y| area[y * w + w - 1]).sum();
        assert!((last - (w * w) as f64).abs() < 1e-6, "{last}");
        assert!((0..w).all(|y| area[y * w] == 1.0));
    }

    /// ★ A level flat on a level coarser surface gathers nothing (each cell its own rain), and a real drop still wins over the
    /// coarser surface's tie: a step down the rows sends the water across them whatever the tilt along them.
    #[test]
    fn a_level_flat_keeps_its_rain_and_a_real_drop_comes_first() {
        let w = 8;
        let level = vec![5.0; w * w];
        assert!(runon_cells_tied(&level, &level, w).iter().all(|&a| a == 1.0));
        // Each row a quarter metre under the one above; the coarser surface tilts along the rows.
        let h: Vec<f64> = (0..w * w).map(|i| 10.0 - 0.25 * (i / w) as f64).collect();
        let tilt: Vec<f64> = (0..w * w).map(|i| -((i % w) as f64) * 0.001).collect();
        let area = runon_cells_tied(&h, &tilt, w);
        // Every cell's water reaches the lowest corner (down the rows by the drops, then along the bottom row by the tilt); a
        // cell of the second row from the bottom holds at least its column's cells above it, never the rows' whole.
        let corner = area[w * w - 1];
        assert!((corner - (w * w) as f64).abs() < 1e-6, "{corner}");
        let above = area[(w - 2) * w + 3];
        assert!(above >= (w - 1) as f64 - 1e-9 && above < (2 * w) as f64, "{above}");
    }

    /// ★ The coarser surface is each block's mean read bilinearly: a plane's own heights come back between the block centres,
    /// and a window's blocks on the level's grid give the same surface on every window holding them.
    #[test]
    fn the_coarser_surface_is_the_blocks_means_read_between_them() {
        let w = 32;
        let plane: Vec<f64> = (0..w * w).map(|i| 0.5 * (i % w) as f64 + 0.25 * (i / w) as f64).collect();
        let c = coarse_surface(&plane, w);
        // Between the first and last block centres (cells 4..=27 along each axis) a plane is read exactly.
        for y in 4..28 {
            for x in 4..28 {
                assert!((c[y * w + x] - plane[y * w + x]).abs() < 1e-9, "{x} {y}");
            }
        }
        // Two windows offset by a block read the same surface where both hold the blocks round a cell.
        let big = 48;
        let field: Vec<f64> = (0..big * big).map(|i| (((i % big) * 7 + (i / big) * 3) % 11) as f64).collect();
        let win = |ox: usize| -> Vec<f64> {
            (0..w * w).map(|i| field[(i / w) * big + ox + i % w]).collect()
        };
        let (a, b) = (coarse_surface(&win(0), w), coarse_surface(&win(COARSE_BLOCK), w));
        for y in 4..28 {
            for x in 12..28 {
                assert!((a[y * w + x] - b[y * w + x - COARSE_BLOCK]).abs() < 1e-9, "{x} {y}");
            }
        }
    }
}
