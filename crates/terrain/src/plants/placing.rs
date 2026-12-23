//! ★ WHERE A NODE'S BARE ROCK STANDS IN ITS CELLS, ONE RULE FOR EVERY LEVEL (rulings B375–B376; the far design §19 item 7 and
//! §20: ruling B419's wave).
//!
//! A node's landslides' share of bare rock is laid over the node's own ground by the soil law's potential, lowest first. At the
//! finest level (16 m) a cell is bare whole or not at all: it is the finest shape the ground holds. A coarser cell holds many
//! finer ones, and only some of them stand under the node's line. Laid on WHOLE coarse cells (as before) the rock drew every
//! crest as an unbroken line of 128 m cells with no tree on it — a bright network that rung 8 resolved and rung 9 averaged away,
//! so it swept outward with rung 8's edge on every descent.
//!
//! THE LAW is the change of support of a field ranked by a normal score — geostatistics' discrete Gaussian model, whose one
//! assumption is that a block's value and a random point in the block are jointly normal (Matheron's; stated so by Chilès at the
//! Oslo congress of 2012): the rank `q` of a coarse cell's own potential in its node and the ranks of the finer cells in it are two
//! normals of one correlation `r`. A share `e` of the node's ground is bare, so of this cell
//!
//! ```text
//! s(q) = Φ( (Φ⁻¹(e) − r·Φ⁻¹(q)) / √(1 − r²) )
//! ```
//!
//! and the mean of `s` over the node is `e` whatever `r` is (`r·Z + √(1 − r²)·Z′` is a normal again). `r = 1` is the finest level's
//! rule, `r = 0` one flat share. `r` is MEASURED on the body's own solved ground, never on Earth's: [`support_r`].

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::gf::Gf;
use crate::substance::ecotone::{normal_cdf, normal_quantile};

/// The knots a node's spread keeps: the potential and the share at the middles of so many equal parts of the node's ground.
pub const KNOTS: usize = 64;

/// ★ THE CORRELATION OF A COARSE CELL'S RANK WITH ITS 16 m CELLS' at the 128 m level. MEASURED (`examples/canopy_levels.rs`,
/// `VD_BENCH_ROCK_SUBCELL=1`) on the solved tile with the most rock, NegY 134 14: the bare share of the 16 m cells under each 128 m
/// cell by that cell's own rank in its node, the law's `r` fitted to it. A 128 m cell's potential says almost nothing of where the
/// 16 m rock under it stands.
pub const SUPPORT_R_128M: f64 = 0.10;
/// ... and at the far copies' 512 m cells (the soil law on their own mean heights): nothing at all, one flat share a node.
pub const SUPPORT_R_512M: f64 = 0.0;

/// (A bench's) a correlation in place of [`support_r`]'s at every coarse level: its bits, all ones for none.
static R_BENCH: AtomicU64 = AtomicU64::new(u64::MAX);

/// Set the bench's correlation (`None` the levels' own; one the rule before this law).
pub fn set_support_r_bench(r: Option<f64>) {
    R_BENCH.store(r.map_or(u64::MAX, f64::to_bits), Ordering::Relaxed);
}

/// The correlation at a level whose cells are `cell_m` wide: one at the finest level and under it (a cell is bare whole).
#[must_use]
pub fn support_r(cell_m: i64) -> f64 {
    let bits = R_BENCH.load(Ordering::Relaxed);
    correlation(cell_m, (bits != u64::MAX).then(|| f64::from_bits(bits)))
}

/// [`support_r`] with the bench's correlation stated.
fn correlation(cell_m: i64, bench: Option<f64>) -> f64 {
    if cell_m <= 16 {
        return 1.0;
    }
    let own = if cell_m <= 128 {
        SUPPORT_R_128M
    } else {
        SUPPORT_R_512M
    };
    bench.unwrap_or(own)
}

/// (A bench's) a coarse cell's crowns by the lesser rule ([`on_soil`]).
static LESSER_BENCH: AtomicBool = AtomicBool::new(false);

/// Set the bench's crowns' rule ([`on_soil`]): the lesser of the law's and the soil's share in place of the product.
pub fn set_lesser_bench(on: bool) {
    LESSER_BENCH.store(on, Ordering::Relaxed);
}

/// ★ THE PART OF A CELL'S CROWNS ITS ROCK LEAVES, `crowns` their cover by the canopy law and `bare` the cell's rock: the soil's
/// share of the cell — the rule the 16 m level draws cell by cell. (The bench's other rule: the whole cover while it fits on the
/// soil the rock leaves, ruling B376's node rule.)
#[must_use]
pub fn on_soil(crowns: f64, bare: f64) -> f64 {
    left_by(LESSER_BENCH.load(Ordering::Relaxed), crowns, bare)
}

/// [`on_soil`] with the bench's rule stated.
fn left_by(lesser: bool, crowns: f64, bare: f64) -> f64 {
    let soil = (1.0 - bare).clamp(0.0, 1.0);
    if lesser {
        return if crowns > soil { soil / crowns } else { 1.0 };
    }
    soil
}

/// ★ A NODE'S PLACING: the share of a cell's hillslope that is bare, by the cell's soil potential.
#[derive(Clone, Debug, PartialEq)]
pub enum Placing {
    /// The finest level: whole where the potential stands under this line.
    Whole(f32),
    /// A coarse level: the potential and the share at [`KNOTS`] equal parts of the node's ground, lowest potential first.
    Spread(Box<[(f32, f32); KNOTS]>),
    /// One share whatever the potential (a node with no hillslope of its own, or its whole hillslope bare or covered).
    Flat(f64),
}

impl Placing {
    /// The placing of `want` cells' worth of rock over a node's cells `(potential, hillslope share)` at the correlation `r`. The
    /// soil law's own bare cells (a potential at or under nought) are bare whatever the share asks.
    #[must_use]
    pub fn of(mut cells: Vec<(f32, f32)>, want: f64, r: f64) -> Placing {
        if r >= 1.0 {
            let t = threshold(cells, want);
            return Placing::Whole(if t < f32::MIN_POSITIVE {
                f32::MIN_POSITIVE
            } else {
                t
            });
        }
        cells.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut total, mut own) = (0.0f64, 0.0f64);
        for (p, w) in &cells {
            total += f64::from(*w);
            if *p < f32::MIN_POSITIVE {
                own += f64::from(*w);
            }
        }
        let asked = if want > own { want } else { own };
        if total <= 0.0 {
            return Placing::Flat(if asked > 0.0 { 1.0 } else { 0.0 });
        }
        let e = (asked / total).clamp(0.0, 1.0);
        if e <= 0.0 || e >= 1.0 {
            return Placing::Flat(e);
        }
        let line = normal_quantile(Gf::from_f64(e));
        let (r, rest) = (Gf::from_f64(r), Gf::from_f64(1.0 - r * r).sqrt());
        let mut knots = Box::new([(0.0f32, 0.0f32); KNOTS]);
        let (mut at, mut acc) = (0usize, f64::from(cells[0].1));
        for (k, knot) in knots.iter_mut().enumerate() {
            let q = (k as f64 + 0.5) / KNOTS as f64;
            while acc < q * total && at + 1 < cells.len() {
                at += 1;
                acc += f64::from(cells[at].1);
            }
            let z = (line - r * normal_quantile(Gf::from_f64(q))) / rest;
            *knot = (cells[at].0, normal_cdf(z).to_f64() as f32);
        }
        Placing::Spread(knots)
    }

    /// The bare share of a cell's hillslope at the potential `p`: between the knots by the potential, the mean of the knots that
    /// stand at `p` itself (cells of one potential share their part of the node), the end knots' past them.
    #[must_use]
    pub fn share(&self, p: f32) -> f64 {
        let knots = match self {
            Placing::Whole(t) => return if p < *t { 1.0 } else { 0.0 },
            Placing::Flat(e) => return *e,
            Placing::Spread(knots) => knots,
        };
        let (lo, hi) = (
            knots.partition_point(|k| k.0 < p),
            knots.partition_point(|k| k.0 <= p),
        );
        if hi > lo {
            let sum: f64 = knots[lo..hi].iter().map(|k| f64::from(k.1)).sum();
            return sum / (hi - lo) as f64;
        }
        if lo == 0 {
            return f64::from(knots[0].1);
        }
        if lo == KNOTS {
            return f64::from(knots[KNOTS - 1].1);
        }
        let (a, b) = (knots[lo - 1], knots[lo]);
        let f = (f64::from(p) - f64::from(a.0)) / (f64::from(b.0) - f64::from(a.0));
        f64::from(a.1) + f * (f64::from(b.1) - f64::from(a.1))
    }
}

/// ★ The potential under which the cells' weights `(potential, weight)` reach `want` — the cells taken lowest potential first (the
/// steep spurs and the sharp crests the law strips first, the hollows last). Bare where the potential stands under it; minus
/// infinity places nothing, plus infinity every cell.
///
/// **Example.** Potentials 3, 1, 2, 4 of weight one each and `want` 2: the cells at 1 and 2 bare, the threshold 3.
#[must_use]
pub fn threshold(mut cells: Vec<(f32, f32)>, want: f64) -> f32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A node of `n` cells of hillslope one, their potentials rising, in a scrambled order.
    fn node(n: usize) -> Vec<(f32, f32)> {
        (0..n).map(|i| (((i * 37) % n) as f32 + 1.0, 1.0)).collect()
    }

    fn mean(p: &Placing, cells: &[(f32, f32)]) -> f64 {
        cells.iter().map(|c| p.share(c.0)).sum::<f64>() / cells.len() as f64
    }

    /// ★ The node's mean is the share it was given, at every correlation and every share: the law moves rock inside the node, never
    /// in or out of it.
    #[test]
    fn the_nodes_mean_holds_whatever_the_correlation() {
        let cells = node(4_096);
        for r in [0.0, 0.3, 0.6, 0.9] {
            for e in [0.02, 0.1, 0.35, 0.8, 0.97] {
                let p = Placing::of(cells.clone(), e * 4_096.0, r);
                let m = mean(&p, &cells);
                assert!((m - e).abs() < 0.005, "r {r} e {e}: {m}");
            }
        }
    }

    /// ★ The lowest potential holds the most rock and the highest the least; the sharper the correlation, the farther apart; with
    /// none the share is flat.
    #[test]
    fn the_rock_leans_to_the_low_potentials_as_the_correlation_says() {
        let cells = node(1_024);
        let at = |r: f64, p: f32| Placing::of(cells.clone(), 0.2 * 1_024.0, r).share(p);
        let mut before = 0.0;
        for r in [0.0, 0.4, 0.8] {
            let (low, high) = (at(r, 10.0), at(r, 1_000.0));
            assert!(low - high >= before, "r {r}: {low} {high}");
            before = low - high;
        }
        assert!((at(0.0, 10.0) - 0.2).abs() < 1e-3);
        assert!((at(0.0, 1_000.0) - 0.2).abs() < 1e-3);
        let p = Placing::of(cells.clone(), 0.2 * 1_024.0, 0.7);
        let shares: Vec<f64> = (1..=1_024).map(|v| p.share(v as f32)).collect();
        assert!(shares.windows(2).all(|w| w[0] >= w[1]));
        // Past the node's own potentials (a neighbour's cell read against this node) the end knots' shares stand.
        assert_eq!(p.share(-5.0), shares[0]);
        assert_eq!(p.share(9_999.0), shares[1_023]);
    }

    /// ★ At a correlation of one the rule is the finest level's: whole cells under the threshold, the soil law's own bare cells bare
    /// whatever the share asks.
    #[test]
    fn a_correlation_of_one_lays_whole_cells() {
        let cells = vec![(3.0, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0)];
        assert_eq!(threshold(cells.clone(), 2.0), 3.0);
        assert_eq!(threshold(cells.clone(), 0.0), f32::NEG_INFINITY);
        assert_eq!(threshold(cells.clone(), 9.0), f32::INFINITY);
        let p = Placing::of(cells, 2.0, 1.0);
        assert_eq!(p, Placing::Whole(3.0));
        assert_eq!(
            [1.0, 2.0, 3.0, 4.0].map(|v| p.share(v)),
            [1.0, 1.0, 0.0, 0.0]
        );
        let none = Placing::of(vec![(-1.0, 1.0), (1.0, 1.0)], 0.0, 1.0);
        assert_eq!((none.share(-1.0), none.share(1.0)), (1.0, 0.0));
    }

    /// The soil law's own bare ground is asked for at least; a node with no hillslope answers one share, as a node wholly bare or
    /// wholly covered does; cells of one potential share their part of the node evenly.
    #[test]
    fn the_ends_answer_one_share() {
        assert_eq!(Placing::of(Vec::new(), 0.0, 0.5), Placing::Flat(0.0));
        assert_eq!(Placing::of(Vec::new(), 3.0, 0.5), Placing::Flat(1.0));
        assert_eq!(Placing::of(node(8), 0.0, 0.5), Placing::Flat(0.0));
        assert_eq!(Placing::of(node(8), 8.0, 0.5).share(3.0), 1.0);
        let own: Vec<(f32, f32)> = (0..100).map(|i| (i as f32 - 24.5, 1.0)).collect();
        let p = Placing::of(own.clone(), 0.0, 0.5);
        assert!((mean(&p, &own) - 0.25).abs() < 0.01);
        let level = vec![(5.0f32, 1.0f32); 500];
        let p = Placing::of(level.clone(), 100.0, 0.8);
        assert!((p.share(5.0) - 0.2).abs() < 0.005);
    }

    /// The levels' own correlations: one at the finest level, a coarse level's its constant, the bench's in place of both.
    /// (The switches stay as every other test reads them.)
    #[test]
    fn each_level_reads_its_own_correlation() {
        set_support_r_bench(None);
        assert_eq!(support_r(16), 1.0);
        assert_eq!(
            (support_r(128), support_r(512)),
            (SUPPORT_R_128M, SUPPORT_R_512M)
        );
        let bench = Some(0.25);
        assert_eq!(
            [16, 128, 512].map(|m| correlation(m, bench)),
            [1.0, 0.25, 0.25]
        );
    }

    /// ★ The crowns stand on the soil the rock leaves: a cell half rock holds half its forest, a bare cell none; the bench's lesser
    /// rule keeps a cover that fits on the soil whole.
    #[test]
    fn the_crowns_stand_on_the_soil_the_rock_leaves() {
        set_lesser_bench(false);
        assert_eq!(
            [0.0, 0.5, 1.0].map(|bare| on_soil(0.8, bare)),
            [1.0, 0.5, 0.0]
        );
        assert_eq!(
            [0.0, 0.5, 1.0].map(|bare| left_by(true, 0.8, bare)),
            [1.0, 0.625, 0.0]
        );
        assert_eq!(left_by(true, 0.3, 0.5), 1.0);
    }
}
