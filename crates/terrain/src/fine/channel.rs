//! ★ THE CHANNEL KERNEL (rulings B338 Q4 (a), B341 R2; `docs/investigation/2026-12-01/rivers_design.md` §4 (a) and §14): the
//! river list's channels cut into the fine ground every host reads — one integer kernel under `FineBook::z` and
//! `FineBook::z_block`, so the chunks, their morph targets, the detail map and the shard's ground read one surface.
//!
//! **The line.** Each list point is resolved once, when its tile's list is held, into a fixed-point place in the tile's face chart:
//! its cell and its candidate's own sub-cell place (`points::Level::candidate`, the exact place both solves used), `2^sub_bits`
//! units a cell. Each link is drawn as a uniform Catmull–Rom span through its widest donor, its two points and its receiver's
//! receiver, cut into [`SUBSPANS`] straight sub-spans (no 16 m chord: rulings B76, B233); its facts run linear along it. A point on
//! another face reads its cell's centre in this chart (a link across a face's edge keeps a near chord: registered).
//!
//! **Which channels.** Those narrower than the level's cell: a channel at least a cell wide is carved into the solve's own raster
//! with its water in the tile's water map (`super::carve`), so the kernel never cuts it twice.
//!
//! **The cut.** Relative to the drawn surface: across its half width `h` the channel lowers the ground by `L(x) = P·(1 − x²/h²)`, `P`
//! the parabola's peak ([`super::hydraulics::PARABOLA_PEAK`] × the bankfull mean depth — the solve's own section); the parabola's
//! sides are the banks. Relative, so the channel follows the drawn ground and never floats over it.
//!
//! **The fold.** A column drawn at a rung whose cell is `c` wide reads `L`'s mean across `c` perpendicular to the line, in closed form
//! — `(P/c)·[u − u³/(3h²)]` between the window's ends: `L` itself at the finest, the section's area over the cell past the channel's
//! width (W16, B227: a coarser rung is the finer ones' mean, so a swap shows no step).
//!
//! **The water.** The line's water stands at the drawn ground less `P` plus the mean flow's stage `S`: over the cut ground by
//! `S − P·x²/h²`, wet across the wetted half width `h·√(S/P)`.
//!
//! **Example.** A savanna creek 6 m wide and 0.4 m deep at bankfull (`P` 0.6 m) whose mean flow stands 0.15 m: at its line a walker's
//! column (1 m) is cut 0.59 m and holds 0.15 m of water; 2 m aside, 0.27 m and dry; a 16 m column over it reads the section's area,
//! 2.4 m², over 16 m — 0.15 m.
#![allow(
    clippy::integer_division,
    reason = "the section's mean is an exact integer quotient of 128-bit integers, one answer on every host"
)]

use super::l1::TileKey;
use super::points::{CellId, Level, chart_of};
use super::river_list::ListLink;
use std::collections::BTreeMap;

/// The straight sub-spans each link's curve is cut into (a power of two: the curve's weights are exact shifts).
pub const SUBSPANS: i64 = 4;
/// The fraction bits of a sub-span's projection parameter.
const T_BITS: u32 = 16;
/// The fraction bits of a sub-span's reciprocal squared length.
const RECIP_BITS: u32 = 62;
/// The steps a metre (the heights' unit, `vd_seed::ladder::STEPS_PER_M`).
const STEPS_PER_M: i64 = vd_seed::ladder::STEPS_PER_M;

/// One straight sub-span of a river's line: its ends (chart places, sub-cell units), its reciprocal squared length, and its facts
/// at both ends — the half width (sub-cell units), the parabola's peak and the mean flow's stage (steps).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    a: [i64; 2],
    b: [i64; 2],
    inv_len2: u64,
    half_w: [i64; 2],
    peak: [i64; 2],
    stage: [i64; 2],
}

/// ★ A HELD TILE'S CHANNELS: its rivers' sub-spans and their index by the level's cell over the tile's square and a ring past it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelTile {
    spans: Vec<Span>,
    /// The index's grid: its first cell (the level's chart) and its side, cells.
    x0: i64,
    y0: i64,
    side: i64,
    start: Vec<u32>,
    ids: Vec<u32>,
    sub_bits: u32,
}

/// A list point's chart place in `face`'s chart, sub-cell units (a point on another face at its cell's centre).
fn place(
    level: &Level,
    face: vd_seed::bend::Face,
    p: super::river_list::ListPoint,
) -> Option<[i64; 2]> {
    let s = level.sub_bits();
    let cell = CellId {
        face: p.face,
        i: p.i,
        j: p.j,
    };
    let n = level.cells_per_edge() as i32;
    let (ci, cj) = chart_of(face, cell, n)?;
    let (ox, oy) = if p.face == face.index() {
        let c = level.candidate(cell, p.k);
        (i64::from(c.sub.0), i64::from(c.sub.1))
    } else {
        (1i64 << (s - 1), 1i64 << (s - 1))
    };
    Some([(i64::from(ci) << s) + ox, (i64::from(cj) << s) + oy])
}

/// Metres (a list's size) as sub-cell units of a cell `cell_m` metres wide.
fn units_of(m: f64, sub_bits: u32, cell_m: f64) -> i64 {
    crate::gf::Gf::from_f64(m * f64::from(1u32 << sub_bits) / cell_m + 0.5).to_i64_floor()
}

/// Metres as steps.
fn steps_of(m: f64) -> i64 {
    crate::gf::Gf::from_f64(m * STEPS_PER_M as f64 + 0.5).to_i64_floor()
}

/// The uniform Catmull–Rom curve through `p0 … p3` at `s / SUBSPANS` of the way from `p1` to `p2`, rounded half up: the weights
/// times `2·SUBSPANS³` are integers, so the sum is one exact shift.
fn catmull(p: [[i64; 2]; 4], s: i64) -> [i64; 2] {
    let n = SUBSPANS;
    let curve = |c: usize| {
        let [a, b, d, e] = [p[0][c], p[1][c], p[2][c], p[3][c]];
        let v = 2 * b * n * n * n
            + (d - a) * s * n * n
            + (2 * a - 5 * b + 4 * d - e) * s * s * n
            + (3 * b - a - 3 * d + e) * s * s * s;
        (v + n * n * n) >> (1 + 3 * n.trailing_zeros())
    };
    [curve(0), curve(1)]
}

/// A column's river ([`ChannelTile::water_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelWater {
    /// Water over the cut ground, steps deep.
    Wet(i64),
    /// Inside a channel the column resolves, dry (its bank).
    Bank,
    /// On no such channel.
    None,
}

impl ChannelTile {
    /// ★ A TILE'S CHANNELS FROM ITS LIST: `links` the tile's river list, `level` the points' rule (the body's seed at the level's
    /// rung), `key` the tile, `side` its cells, `ring` the cells past its square the index covers, `cell_m` the level's cell
    /// (metres). `None` where no link resolves.
    #[must_use]
    pub fn build(
        links: &[ListLink],
        level: &Level,
        key: TileKey,
        side: i64,
        ring: i64,
        cell_m: f64,
    ) -> Option<ChannelTile> {
        let s = level.sub_bits();
        let by_from: BTreeMap<_, &ListLink> = links.iter().map(|l| (l.from, l)).collect();
        // Each point's widest donor: the curve's tangent into a link reads it.
        let mut donor: BTreeMap<_, &ListLink> = BTreeMap::new();
        for l in links {
            let e = donor.entry(l.to).or_insert(l);
            if (l.width, l.from) > (e.width, e.from) {
                *e = l;
            }
        }
        let mut spans = Vec::new();
        for l in links {
            // A channel at least a cell wide is the solve's own raster's (its carve and its water map): never cut twice.
            if l.width_m() >= cell_m {
                continue;
            }
            let (Some(p1), Some(p2)) =
                (place(level, key.face, l.from), place(level, key.face, l.to))
            else {
                continue;
            };
            let p0 = donor
                .get(&l.from)
                .and_then(|d| place(level, key.face, d.from))
                .unwrap_or(p1);
            let p3 = by_from
                .get(&l.to)
                .and_then(|n| place(level, key.face, n.to))
                .unwrap_or(p2);
            // The facts at the link's two ends: its own at its point, its receiver's link's at the receiver (its own again where none).
            let next = by_from.get(&l.to).copied().unwrap_or(l);
            let fact = |x: &ListLink| {
                (
                    units_of(x.width_m() * 0.5, s, cell_m),
                    steps_of(super::hydraulics::PARABOLA_PEAK * x.depth_m()),
                    steps_of(x.stage_m()),
                )
            };
            let (fa, fb) = (fact(l), fact(next));
            let mix = |a: i64, b: i64, k: i64| a + (b - a) * k / SUBSPANS;
            for k in 0..SUBSPANS {
                let a = catmull([p0, p1, p2, p3], k);
                let b = catmull([p0, p1, p2, p3], k + 1);
                let len2 = (b[0] - a[0]).pow(2) + (b[1] - a[1]).pow(2);
                spans.push(Span {
                    a,
                    b,
                    inv_len2: if len2 > 0 {
                        vd_recipe::root::recip_pow2(len2 as u64, RECIP_BITS)
                    } else {
                        0
                    },
                    half_w: [mix(fa.0, fb.0, k), mix(fa.0, fb.0, k + 1)],
                    peak: [mix(fa.1, fb.1, k), mix(fa.1, fb.1, k + 1)],
                    stage: [mix(fa.2, fb.2, k), mix(fa.2, fb.2, k + 1)],
                });
            }
        }
        if spans.is_empty() {
            return None;
        }
        // The index: each sub-span in every cell its box and half width reach.
        let (x0, y0) = (
            i64::from(key.tx) * side - ring,
            i64::from(key.ty) * side - ring,
        );
        let grid = side + 2 * ring;
        let mut cells: Vec<Vec<u32>> = vec![Vec::new(); (grid * grid) as usize];
        for (id, sp) in spans.iter().enumerate() {
            let reach = sp.half_w[0].max(sp.half_w[1]);
            let lo = |c: usize| (sp.a[c].min(sp.b[c]) - reach) >> s;
            let hi = |c: usize| (sp.a[c].max(sp.b[c]) + reach) >> s;
            for cy in lo(1).max(y0)..=hi(1).min(y0 + grid - 1) {
                for cx in lo(0).max(x0)..=hi(0).min(x0 + grid - 1) {
                    cells[((cy - y0) * grid + (cx - x0)) as usize].push(id as u32);
                }
            }
        }
        let mut start = Vec::with_capacity(cells.len() + 1);
        let mut ids = Vec::new();
        start.push(0);
        for c in cells {
            ids.extend(c);
            start.push(ids.len() as u32);
        }
        Some(ChannelTile {
            spans,
            x0,
            y0,
            side: grid,
            start,
            ids,
            sub_bits: s,
        })
    }

    /// The sub-cell units of this tile's places.
    #[must_use]
    pub fn sub_bits(&self) -> u32 {
        self.sub_bits
    }

    /// The sub-spans the index lists for the cell holding `q` (sub-cell units), or none where the cell is past the index.
    fn spans_at(&self, q: [i64; 2]) -> &[u32] {
        let (cx, cy) = (
            (q[0] >> self.sub_bits) - self.x0,
            (q[1] >> self.sub_bits) - self.y0,
        );
        if (cx < 0) | (cy < 0) | (cx >= self.side) | (cy >= self.side) {
            return &[];
        }
        let c = (cy * self.side + cx) as usize;
        &self.ids[self.start[c] as usize..self.start[c + 1] as usize]
    }

    /// Each listed sub-span's distance from `q` (sub-cell units) and its facts there (half width, peak, stage).
    fn near(&self, q: [i64; 2]) -> impl Iterator<Item = (i64, i64, i64, i64)> + '_ {
        self.spans_at(q).iter().map(move |&id| {
            let sp = &self.spans[id as usize];
            let (dx, dy) = (sp.b[0] - sp.a[0], sp.b[1] - sp.a[1]);
            let (qx, qy) = (q[0] - sp.a[0], q[1] - sp.a[1]);
            let dot = i128::from(qx) * i128::from(dx) + i128::from(qy) * i128::from(dy);
            let t = if sp.inv_len2 == 0 {
                0
            } else {
                ((dot.max(0) * i128::from(sp.inv_len2)) >> (RECIP_BITS - T_BITS))
                    .min(1i128 << T_BITS) as i64
            };
            let foot = [
                sp.a[0] + ((dx * t) >> T_BITS),
                sp.a[1] + ((dy * t) >> T_BITS),
            ];
            let d2 = (q[0] - foot[0]).pow(2) + (q[1] - foot[1]).pow(2);
            let mix = |v: [i64; 2]| v[0] + (((v[1] - v[0]) * t) >> T_BITS);
            (
                vd_recipe::root::isqrt(d2 as u64) as i64,
                mix(sp.half_w),
                mix(sp.peak),
                mix(sp.stage),
            )
        })
    }

    /// ★ THE CUT AT `q` (sub-cell units) FOR A COLUMN `c` UNITS WIDE: the deepest of the sections reaching it, each its mean across
    /// the column perpendicular to its line, in steps (nought off every channel).
    #[must_use]
    pub fn cut(&self, q: [i64; 2], c: i64) -> i64 {
        let c = c.max(1);
        self.near(q)
            .map(|(x, h, p, _)| {
                if (h <= 0) | (p <= 0) {
                    return 0;
                }
                let (lo, hi) = ((x - c / 2).max(-h), (x + c - c / 2).min(h));
                if lo >= hi {
                    return 0;
                }
                let (lo, hi, h2) = (
                    i128::from(lo),
                    i128::from(hi),
                    i128::from(h) * i128::from(h),
                );
                // The integral of P·(1 − u²/h²) over [lo, hi], over c: P·((hi − lo)·3h² − (hi³ − lo³)) / (3h²·c).
                let num = i128::from(p) * ((hi - lo) * 3 * h2 - (hi * hi * hi - lo * lo * lo));
                (num / (3 * h2 * i128::from(c))) as i64
            })
            .max()
            .unwrap_or(0)
    }

    /// ★ THE RIVER AT `q` FOR A COLUMN `c` UNITS WIDE (R2's water): the channels whose water is at least as wide as the column
    /// (`2h·√(S/P)` ≥ `c`; a narrower one is the far form's tint) — [`ChannelWater::Wet`] with the deepest water over the cut ground
    /// where one's water reaches `q`, [`ChannelWater::Bank`] where `q` is inside such a channel but dry, [`ChannelWater::None`]
    /// elsewhere.
    #[must_use]
    pub fn water_for(&self, q: [i64; 2], c: i64) -> ChannelWater {
        let mut out = ChannelWater::None;
        for (x, h, p, st) in self.near(q) {
            if (h <= 0) | (p <= 0) | (st <= 0) | (x >= h) {
                continue;
            }
            // The wetted half width `h·√(S/P)`, compared squared: (2h)²·S ≥ c²·P.
            let (h2, c2) = (i128::from(h) * i128::from(h), i128::from(c) * i128::from(c));
            if 4 * h2 * i128::from(st) < c2 * i128::from(p) {
                continue;
            }
            let depth = st - (i128::from(p) * i128::from(x) * i128::from(x) / h2) as i64;
            out = match out {
                ChannelWater::Wet(d) if d >= depth => ChannelWater::Wet(d),
                _ if depth > 0 => ChannelWater::Wet(depth),
                ChannelWater::Wet(d) => ChannelWater::Wet(d),
                _ => ChannelWater::Bank,
            };
        }
        out
    }

    /// ★ THE WATER AT `q` (sub-cell units): the deepest of the lines' water over the cut ground there (`S − P·x²/h²`, steps), or
    /// `None` where no line's water reaches.
    #[must_use]
    pub fn water(&self, q: [i64; 2]) -> Option<i64> {
        self.near(q)
            .filter(|&(x, h, _, _)| x < h)
            .map(|(x, h, p, s)| {
                let h2 = i128::from(h) * i128::from(h);
                s - (i128::from(p) * i128::from(x) * i128::from(x) / h2) as i64
            })
            .filter(|&w| w > 0)
            .max()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fine::river_list::{LENGTH_UNIT_M, ListPoint, class_of};
    use vd_seed::bend::Face;

    const N: u32 = 1 << 16;

    fn level() -> Level {
        Level::new(0x5EED, 4, N).expect("a level")
    }

    /// A straight river along a row of cells: each link one cell east, 6 m wide, 0.4 m deep, its mean flow 0.15 m.
    fn straight(level: &Level, j: i32, from: i32, to: i32) -> Vec<ListLink> {
        // The candidate each cell keeps first: any index names a real place; 0 is the rule's own.
        let p = |i: i32| ListPoint {
            face: 0,
            i,
            j,
            k: 0,
        };
        let _ = level;
        (from..to)
            .map(|i| ListLink {
                from: p(i),
                to: p(i + 1),
                width: class_of(6.0, LENGTH_UNIT_M),
                depth: class_of(0.4, LENGTH_UNIT_M),
                thalweg_cm: 10_000 - i,
                stage: class_of(0.15, LENGTH_UNIT_M),
                speed: 200,
                d50: 300,
                state: 0,
            })
            .collect()
    }

    #[test]
    fn a_columns_cut_is_the_section_at_its_line_and_its_mean_over_a_wide_cell() {
        let lv = level();
        let key = TileKey {
            face: Face::PosX,
            tx: 3,
            ty: 3,
        };
        let links = straight(&lv, 3 * 32 + 10, 3 * 32 - 2, 4 * 32 + 2);
        let tile = ChannelTile::build(&links, &lv, key, 32, 3, 16.0).expect("channels");
        let unit_m = 16.0 / f64::from(1u32 << tile.sub_bits());
        let units = |m: f64| (m / unit_m) as i64;
        // A sub-span in the tile's middle: the river runs east, so a place `dy` metres north of its midpoint is that far aside.
        let mid = tile.spans[tile.spans.len() / 2];
        let at = |dy_m: f64| {
            [
                (mid.a[0] + mid.b[0]) / 2,
                (mid.a[1] + mid.b[1]) / 2 + units(dy_m),
            ]
        };
        // A metre-wide column on the line: about the peak, 0.6 m (76.8 steps); 40 m aside, nought.
        let on = tile.cut(at(0.0), units(1.0));
        assert!((70..=77).contains(&on), "the cut on the line: {on} steps");
        assert_eq!(tile.cut(at(40.0), units(1.0)), 0);
        // A 64 m column over the line reads the section's area over its width: 2/3 · 6 m · 0.6 m = 2.4 m² over 64 m, 0.0375 m
        // (4.8 steps).
        let wide = tile.cut(at(0.0), units(64.0));
        assert!((4..=5).contains(&wide), "the folded cut: {wide} steps");
        // The water on the line stands its mean flow's 0.15 m (19.2 steps); 2.5 m aside it is under the cut ground
        // (0.15 − 0.6·(2.5/3)² < 0).
        let w = tile.water(at(0.0)).expect("water on the line");
        assert!((18..=20).contains(&w), "the water's depth: {w} steps");
        assert_eq!(tile.water(at(2.5)), None);
        // The river for a column: a metre-wide column on the line is wet, 2.5 m aside on its dry bank; a 16 m column is wider than
        // the water (2·3 m·√(0.15/0.6) = 3 m), the far form's.
        assert!(
            matches!(tile.water_for(at(0.0), units(1.0)), ChannelWater::Wet(d) if (18..=20).contains(&d))
        );
        assert_eq!(tile.water_for(at(2.5), units(1.0)), ChannelWater::Bank);
        assert_eq!(tile.water_for(at(0.0), units(16.0)), ChannelWater::None);
        assert_eq!(tile.water_for(at(40.0), units(1.0)), ChannelWater::None);
    }

    #[test]
    fn a_tile_with_no_resolvable_link_holds_no_channels_and_a_far_column_reads_none() {
        let lv = level();
        let key = TileKey {
            face: Face::PosX,
            tx: 3,
            ty: 3,
        };
        assert_eq!(ChannelTile::build(&[], &lv, key, 32, 3, 16.0), None);
        let tile = ChannelTile::build(&straight(&lv, 100, 100, 104), &lv, key, 32, 3, 16.0)
            .expect("channels");
        assert_eq!(tile.cut([0, 0], 128), 0);
        assert_eq!(tile.water([i64::MAX >> 8, 0]), None);
    }
}
