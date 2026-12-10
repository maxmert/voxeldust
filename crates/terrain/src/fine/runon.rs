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

/// ★ A SQUARE'S RUN-ON (ruling B377 §3): over a `w × w` window of heights (metres; NaN for none), `w = side + 2·halo`, the
/// run-on routed over the whole window ([`runon_cells`]) and the inner `side × side` square's areas, row by row — so the
/// square's edge cells see the slopes beyond them. `None` where the window is not that size.
#[must_use]
pub fn inner_areas(h: &[f64], side: usize, halo: usize) -> Option<Vec<f64>> {
    let w = side + 2 * halo;
    if h.len() != w * w {
        return None;
    }
    let area = runon_cells(h, w);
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
}
