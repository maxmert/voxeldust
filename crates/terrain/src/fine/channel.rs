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
//! **The section's datum (ruling B344).** A river's section is level across its line: at each station (the column's foot on the line)
//! its datum is the LOWER of its two banks' drawn ground (the ground at `±h` across the line, read by the host's [`Ground`]) — its
//! bankfull top, so its water never stands over a bank. Where a bank's ground is not held the datum is the column's own ground (the
//! relative form). MEASURED before (2026-12-02): the datum was each column's own ground, so on a floor sloping across the line the
//! water tilted with it (~1 m across the gully's 4 m creek).
//!
//! **The cut.** Under the datum the bed is the parabola `datum − P·(1 − x²/h²)` across the half width `h`, `P` the parabola's peak
//! ([`super::hydraulics::PARABOLA_PEAK`] × the bankfull mean depth — the solve's own section); a column whose drawn ground `D` stands
//! `δ = D − datum` over the datum is cut by `max(0, δ + P·(1 − x²/h²))` — the uphill bank cut into the slope, nothing filled.
//!
//! **The fold.** A column drawn at a rung whose cell is `c` wide reads that cut's mean across `c` perpendicular to the line, in closed
//! form — `[(δ + P)·u − P·u³/(3h²)] / c` between the window's ends where the integrand is positive: the cut itself at the finest, the
//! section's area over the cell past the channel's width (W16, B227: a coarser rung is the finer ones' mean, so a swap shows no step).
//!
//! **The water.** It stands level across the section at `datum − P + S`, `S` the mean flow's stage: wet where that passes the cut
//! ground, across the wetted half width `h·√(S/P)` on a level floor.
//!
//! **Example.** A savanna creek 6 m wide and 0.4 m deep at bankfull (`P` 0.6 m) whose mean flow stands 0.15 m, on level ground: at
//! its line a walker's column (1 m) is cut 0.59 m and holds 0.15 m of water; 2 m aside, 0.27 m and dry; a 16 m column over it reads
//! the section's area, 2.4 m², over 16 m — 0.15 m. On a floor rising 0.5 m across it the water stands at the lower bank less 0.45 m
//! everywhere across, and the upper bank is cut 0.5 m deeper.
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
    /// The link's index in its tile's list (R3, B346: the water's surface reads its river's facts).
    link: u32,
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

/// ★ THE DRAWN GROUND A HOST READS FOR A SECTION'S BANKS: at a place of the tile's face chart (sub-cell units), steps over the sea,
/// the channels uncut; `None` where its tiles are not held.
pub type Ground<'a> = &'a dyn Fn([i64; 2]) -> Option<i64>;

/// One sub-span near a place: the place's distance from its line and the facts at its foot (sub-cell units and steps), the foot,
/// and the offset to a bank across the line (the half width along the line's normal).
#[derive(Clone, Copy, Debug)]
struct Near {
    x: i64,
    h: i64,
    p: i64,
    st: i64,
    foot: [i64; 2],
    off: [i64; 2],
    link: u32,
}

impl Near {
    /// The section's datum at this station: the lower bank's drawn ground, or `own` (the column's) where a bank is not held.
    fn datum(&self, own: i64, ground: Ground<'_>) -> i64 {
        let bank = |sign: i64| {
            ground([
                self.foot[0] + sign * self.off[0],
                self.foot[1] + sign * self.off[1],
            ])
        };
        match (bank(1), bank(-1)) {
            (Some(a), Some(b)) => a.min(b),
            _ => own,
        }
    }
}

/// A column's river ([`ChannelTile::water_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelWater {
    /// The water's level, steps over the sea (level across its section).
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
        for (index, l) in links.iter().enumerate() {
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
                    link: index as u32,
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

    /// ★ HOW FAR FROM A COLUMN THAT THEY CUT THESE CHANNELS READ A BANK'S GROUND (F8-17a, rule (w); ruling PH83; the step 1 plan's §3.127), metres,
    /// rounded up, where a cell of the level is `cell_m` metres wide: twice the greatest half width ([`Self::around`]). A channel is narrower than a
    /// cell as a rule. But the last pieces of a creek grow to the width of the river that it opens into.
    #[must_use]
    pub fn far_bank_m(&self, cell_m: i64) -> i64 {
        let widest = self.spans.iter().flat_map(|span| span.half_w).max();
        ((2 * widest.unwrap_or(0) * cell_m) >> self.sub_bits) + 1
    }

    /// Whether any sub-span's index lists the cell holding `q` (sub-cell units): a column off every listed cell reads no channel.
    #[must_use]
    pub fn reaches(&self, q: [i64; 2]) -> bool {
        !self.spans_at(q).is_empty()
    }

    /// ★ WHAT THE CHANNELS NEAR SOME CELLS CAN CUT (F8-17a, rule (k); the step 1 plan's §3.127): of the sub-spans that the index lists for the
    /// level's cells from `lo` to `hi`, how far a bank can lie from a column of one metre that one of them cuts, in the level's cells, rounded
    /// up, and the greatest peak of the parabola (steps). `None` where it lists none. (A column is cut within the half width of the line,
    /// and the bank lies the half width beyond the line's foot.)
    #[must_use]
    pub fn around(&self, lo: [i64; 2], hi: [i64; 2]) -> Option<(i64, i64)> {
        let s = self.sub_bits;
        let cells = (lo[1]..=hi[1]).flat_map(|y| (lo[0]..=hi[0]).map(move |x| [x << s, y << s]));
        let spans = cells
            .flat_map(|q| self.spans_at(q))
            .map(|&id| &self.spans[id as usize]);
        let each = spans.map(|span| {
            (
                span.half_w[0].max(span.half_w[1]),
                span.peak[0].max(span.peak[1]),
            )
        });
        let widest = each.reduce(|a, b| (a.0.max(b.0), a.1.max(b.1)));
        widest.map(|(half, peak)| (2 + ((2 * half) >> s), peak))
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

    /// Each listed sub-span's distance from `q` (sub-cell units), its facts there (half width, peak, stage), its foot and its bank's
    /// offset.
    fn near(&self, q: [i64; 2]) -> impl Iterator<Item = Near> + '_ {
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
            let h = mix(sp.half_w);
            // The bank's offset: the half width along the line's normal (the sub-span's own direction turned a right angle).
            let len = vd_recipe::root::isqrt((dx * dx + dy * dy) as u64) as i64;
            let off = if len > 0 {
                [
                    (i128::from(-dy) * i128::from(h) / i128::from(len)) as i64,
                    (i128::from(dx) * i128::from(h) / i128::from(len)) as i64,
                ]
            } else {
                [h, 0]
            };
            Near {
                x: vd_recipe::root::isqrt(d2 as u64) as i64,
                h,
                p: mix(sp.peak),
                st: mix(sp.stage),
                foot,
                off,
                link: sp.link,
            }
        })
    }

    /// ★ THE CUT AT `q` (sub-cell units) FOR A COLUMN `c` UNITS WIDE whose drawn ground stands `own` steps over the sea: the deepest
    /// of the sections reaching it, each its mean across the column perpendicular to its line under the section's datum, in steps
    /// (nought off every channel).
    #[must_use]
    pub fn cut(&self, q: [i64; 2], c: i64, own: i64, ground: Ground<'_>) -> i64 {
        let c = c.max(1);
        self.near(q)
            .map(|n| {
                let (x, h, p) = (n.x, n.h, n.p);
                if (h <= 0) | (p <= 0) {
                    return 0;
                }
                let (lo, hi) = ((x - c / 2).max(-h), (x + c - c / 2).min(h));
                if lo >= hi {
                    return 0;
                }
                // The column over the datum, and where the integrand δ + P·(1 − u²/h²) is positive: |u| < h·√((δ + P)/P).
                let top = i128::from(own - n.datum(own, ground)) + i128::from(p);
                if top <= 0 {
                    return 0;
                }
                let h2 = i128::from(h) * i128::from(h);
                let reach = if top >= i128::from(p) {
                    i128::from(h)
                } else {
                    i128::from(vd_recipe::root::isqrt((h2 * top / i128::from(p)) as u64))
                };
                let (a, b) = (i128::from(lo).max(-reach), i128::from(hi).min(reach));
                if a >= b {
                    return 0;
                }
                // The integral of (δ + P) − P·u²/h² over [a, b], over c: ((δ + P)·(b − a)·3h² − P·(b³ − a³)) / (3h²·c).
                let num = top * (b - a) * 3 * h2 - i128::from(p) * (b * b * b - a * a * a);
                (num / (3 * h2 * i128::from(c))) as i64
            })
            .max()
            .unwrap_or(0)
    }

    /// ★ THE RIVER AT `q` FOR A COLUMN `c` UNITS WIDE whose drawn ground stands `own` steps over the sea (R2's water): the channels
    /// whose water is at least as wide as the column (`2h·√(S/P)` ≥ `c`; a narrower one is the far form's tint) —
    /// [`ChannelWater::Wet`] with the level (steps over the sea, level across the section: `datum − P + S`) of the deepest water over
    /// the cut ground where one's water reaches `q`, [`ChannelWater::Bank`] where `q` is inside such a channel but dry,
    /// [`ChannelWater::None`] elsewhere.
    #[must_use]
    pub fn water_for(&self, q: [i64; 2], c: i64, own: i64, ground: Ground<'_>) -> ChannelWater {
        self.water_and_link(q, c, own, ground).0
    }

    /// ★ THE RIVER WHOSE WATER HOLDS `q` (R3, ruling B346): [`Self::water_for`]'s deepest water's link (its index in the tile's
    /// list) with its depth over the cut ground (steps), `None` where no water reaches.
    #[must_use]
    pub fn wet_link(
        &self,
        q: [i64; 2],
        c: i64,
        own: i64,
        ground: Ground<'_>,
    ) -> Option<(u32, i64)> {
        match self.water_and_link(q, c, own, ground) {
            (ChannelWater::Wet(_), Some(link), depth) => Some((link, depth)),
            _ => None,
        }
    }

    /// The water at `q` with its deepest link and depth.
    fn water_and_link(
        &self,
        q: [i64; 2],
        c: i64,
        own: i64,
        ground: Ground<'_>,
    ) -> (ChannelWater, Option<u32>, i64) {
        let mut out = ChannelWater::None;
        let mut deepest = 0i64;
        let mut link = None;
        for n in self.near(q) {
            let (x, h, p, st) = (n.x, n.h, n.p, n.st);
            if (h <= 0) | (p <= 0) | (st <= 0) | (x >= h) {
                continue;
            }
            // The wetted half width `h·√(S/P)`, compared squared: (2h)²·S ≥ c²·P.
            let (h2, c2) = (i128::from(h) * i128::from(h), i128::from(c) * i128::from(c));
            if 4 * h2 * i128::from(st) < c2 * i128::from(p) {
                continue;
            }
            // The level, and the cut ground under it at `q`: min(own, datum − P + P·x²/h²).
            let datum = n.datum(own, ground);
            let level = datum - p + st;
            let bed = datum - p + (i128::from(p) * i128::from(x) * i128::from(x) / h2) as i64;
            let depth = level - own.min(bed);
            out = match out {
                ChannelWater::Wet(_) if deepest >= depth => out,
                _ if depth > 0 => {
                    deepest = depth;
                    link = Some(n.link);
                    ChannelWater::Wet(level)
                }
                ChannelWater::Wet(_) => out,
                _ => ChannelWater::Bank,
            };
        }
        (out, link, deepest)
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
        // On level ground (nought everywhere): a metre-wide column on the line is cut about the peak, 0.6 m (76.8 steps); 40 m
        // aside, nought.
        let level_ground = |_: [i64; 2]| Some(0i64);
        let on = tile.cut(at(0.0), units(1.0), 0, &level_ground);
        assert!((70..=77).contains(&on), "the cut on the line: {on} steps");
        assert_eq!(tile.cut(at(40.0), units(1.0), 0, &level_ground), 0);
        // A 64 m column over the line reads the section's area over its width: 2/3 · 6 m · 0.6 m = 2.4 m² over 64 m, 0.0375 m
        // (4.8 steps).
        let wide = tile.cut(at(0.0), units(64.0), 0, &level_ground);
        assert!((4..=5).contains(&wide), "the folded cut: {wide} steps");
        // The water stands at the datum less the peak plus the mean flow's 0.15 m: −0.45 m (−57.6 steps), 19.2 steps over the cut
        // ground on the line; 2.5 m aside it is under the cut ground (0.15 − 0.6·(2.5/3)² < 0): a dry bank. A 16 m column is wider
        // than the water (2·3 m·√(0.15/0.6) = 3 m), the far form's.
        let wet = |dy: f64, c: f64| tile.water_for(at(dy), units(c), 0, &level_ground);
        assert!(matches!(wet(0.0, 1.0), ChannelWater::Wet(l) if (-59..=-56).contains(&l)));
        assert_eq!(wet(2.5, 1.0), ChannelWater::Bank);
        assert_eq!(wet(0.0, 16.0), ChannelWater::None);
        assert_eq!(wet(40.0, 1.0), ChannelWater::None);
        // ★ A FLOOR RISING ACROSS THE LINE (0.25 a metre north, the gully's): the datum is the lower (south) bank, 3 m aside —
        // −0.75 m — so the water stands level at −0.75 − 0.6 + 0.15 = −1.2 m (−153.6 steps) on the line and 1 m either side;
        // the north columns are cut deeper (into the slope), the south ones less.
        let line_y = at(0.0)[1];
        let rising = move |q: [i64; 2]| {
            Some(((q[1] - line_y) as f64 * unit_m * 0.25 * STEPS_PER_M as f64) as i64)
        };
        // Places across the line at ONE station: along the sub-span's normal from its midpoint, so every one's foot is that
        // midpoint. (The test's points stand at their cells' own sub-cell places, so its line runs a little askew in the chart: a
        // step along y would also step along the river, whose datum then follows the floor's rise along its course.)
        let (ex, ey) = ((mid.b[0] - mid.a[0]) as f64, (mid.b[1] - mid.a[1]) as f64);
        let norm = (ex * ex + ey * ey).sqrt();
        let across = |d_m: f64| {
            [
                (mid.a[0] + mid.b[0]) / 2 + (-ey / norm * d_m / unit_m).round() as i64,
                (mid.a[1] + mid.b[1]) / 2 + (ex / norm * d_m / unit_m).round() as i64,
            ]
        };
        let own = |q: [i64; 2]| rising(q).expect("held");
        let levels: Vec<i64> = [-1.0, 0.0, 1.0]
            .iter()
            .map(|&d| {
                let q = across(d);
                match tile.water_for(q, units(1.0), own(q), &rising) {
                    ChannelWater::Wet(l) => l,
                    other => panic!("water {d} m aside: {other:?}"),
                }
            })
            .collect();
        assert!(
            levels.iter().all(|l| (-170..=-137).contains(l)),
            "the levels: {levels:?}"
        );
        // Level across its section (the old relative form tilted ~64 steps across these 2 m).
        assert!(
            levels.iter().max().expect("three") - levels.iter().min().expect("three") <= 1,
            "level across its section: {levels:?}"
        );
        let (a, b) = (across(1.0), across(-1.0));
        let (high_q, low_q) = if own(a) > own(b) { (a, b) } else { (b, a) };
        let (high, low) = (
            tile.cut(high_q, units(1.0), own(high_q), &rising),
            tile.cut(low_q, units(1.0), own(low_q), &rising),
        );
        assert!(
            high > low,
            "the slope's side cut deeper: {high} against {low}"
        );
        // The cut ground under the water on both sides: the bed level across (the parabola under one datum).
        assert!(((own(high_q) - high) - (own(low_q) - low)).abs() <= 2);
        // A bank not held: the column's own ground is the datum (the relative form), as on level ground.
        let none = |_: [i64; 2]| None;
        assert_eq!(
            tile.cut(at(0.0), units(1.0), 500, &none),
            tile.cut(at(0.0), units(1.0), 0, &level_ground)
        );
    }

    /// ★ HOW FAR A TILE'S CHANNELS READ A BANK (F8-17a, rule (w)): a creek of 6 m reads 6 m away; one that opens into a river of 300 m reads 300,
    /// although that river itself is not cut here (it is wider than a cell).
    #[test]
    fn a_creek_that_opens_into_a_wide_river_reads_the_rivers_far_bank() {
        let lv = level();
        let face = Face::PosX;
        let key = TileKey { face, tx: 3, ty: 3 };
        let mut links = straight(&lv, 106, 100, 110);
        let far_bank_m = |links: &[ListLink]| {
            let tile = ChannelTile::build(links, &lv, key, 32, 3, 16.0);
            tile.expect("channels").far_bank_m(16)
        };
        assert_eq!(far_bank_m(&links), 7);
        let mut wide = straight(&lv, 106, 110, 112);
        for link in &mut wide {
            link.width = class_of(300.0, LENGTH_UNIT_M);
        }
        links.extend(wide);
        let far_m = far_bank_m(&links);
        assert!((295..=306).contains(&far_m), "{far_m} m");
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
        let level_ground = |_: [i64; 2]| Some(0i64);
        assert_eq!(tile.cut([0, 0], 128, 0, &level_ground), 0);
        assert_eq!(
            tile.water_for([i64::MAX >> 8, 0], 1, 0, &level_ground),
            ChannelWater::None
        );
    }
}
