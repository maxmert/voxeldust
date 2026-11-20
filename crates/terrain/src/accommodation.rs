//! ★ THE ACCOMMODATION LAWS (the world move's S1, rulings B222–B225 and B258; the design
//! `docs/investigation/2026-11-11/world_move_outcrop_design.md` §2.1) — the ground SINKS and fills, where the solve before
//! generator 30 only removed rock. Each law here is the bench's form (`vd_bins::solve_copy`, benched law by law on three bodies,
//! `docs/investigation/2026-11-10/cover_and_basement_sources.md`) under the float fence: every operation one IEEE-754 fixes on
//! every target, the transcendental functions written out as stated series ([`sin_series`], [`Gf::exp_fine`]), so the same
//! bytes on every host and any number of cores (B64). The bench copy calls these functions, so "the copy with a law on" is the
//! game's own law by construction.
//!
//! **THE FIRST LAWS (S1 step 1): THE SAG AND THE MARGIN** ([`Sag`]).
//! - LAW 1, THE THERMAL SAG AFTER THE RAISE (McKenzie 1978, restated in full by Angevine, Heller & Paola 1990 ch. 4 and Royden,
//!   Sclater & Von Herzen 1980; the cratonic basins by Allen & Armitage 2012 and Xie & Heller 2009): a plate's last raise (the
//!   reworking law, `solve::raise_times`) stretched its lithosphere by `β`; the crust's thinning sinks it at once (the syn-rift
//!   term `S_i`) and the lithosphere's cooling after it (`S_t`, time constant `τ = a²/(π²κ)`), both AIR-LOADED (the solve's sea
//!   loads nothing; the rebound loads whatever fills the hole):
//!   `S_i = a(1 − 1/β)[(ρm − ρc)(tc/a)(1 − αT₁tc/(2a)) − αT₁ρm/2] / [ρm(1 − αT₁)]`,
//!   `S_t(t) = (4aαT₁/π²)(β/π)sin(π/β)(1 − e^(−t/τ))`. A plate the law never raised (its raise the body's own age — every plate
//!   of a stagnant lid) never stretched. The sag scales with the node's crust share (the ocean floor's own cooling is its depth
//!   law already). It moves the ROCK and loads nothing itself.
//! - LAW 2, THE RIFTED MARGIN'S THERMAL SAG (McKenzie 1978 on the margin's own stretch; Sleep 1971's Atlantic shelf): a
//!   continent's edge where no boundary moves the ground is a rifted margin whose crust the land thins by its crust share; its
//!   post-rift cooling sinks it after the plate's raise, `β = t_c / t(S)` with `t(S) = t_o + (t_c − t_o)·S` the land's own
//!   column, weighted by the share. Additive to law 1.
//!
//! **Example.** A continental plate the reworking law last raised long before the present, one of its interior nodes at a
//! stretch of 1.3: at the raise the node sinks by the syn-rift term at its crust share, then keeps sinking as its lithosphere
//! cools, each pass by the share `e^(−t/τ)` of the thermal term still to come, the cover's base riding it down; a node of a
//! plate never raised stays where the land law put it.
use crate::BodyDefinition;
pub mod column;
pub mod deposit;
pub mod foredeep;
pub mod shelf;

pub use column::{Column, ColumnReadings, Lay, Package};
pub use deposit::{DepositReadings, MouthsBook, book_mouths, sweep_depositing};
pub use foredeep::{Foredeep, ForedeepReadings};
pub use shelf::{FanRecord, MouthRock, Shelf, ShelfLaws, ShelfPass, ShelfReadings, WaveReadings};

use crate::gf::Gf;
use crate::land::{
    CONTINENTAL_CRUST_DENSITY_KGM3, EARTH_CONTINENTAL_CRUST_M, EARTH_OCEANIC_CRUST_M,
    EARTH_RELIEF_CAP_M, Land, MANTLE_DENSITY_KGM3, relief_cap_m,
};
use crate::macro_lattice::MacroLattice;
use crate::solve::Z_STEPS_PER_M;

/// The sag's named Earth calibrations (Angevine, Heller & Paola 1990, their constants for McKenzie 1978): the lithosphere's
/// thickness `a` (scaled, as the crust's, by the body's relief cap over Earth's), the volume expansion `α`, the asthenosphere's
/// temperature `T₁`, the thermal diffusivity `κ`. The densities are the game's own ([`crate::land`]).
pub const SAG_PLATE_M: f64 = 125_000.0;
pub const SAG_EXPANSION_PER_K: f64 = 3.28e-5;
pub const SAG_MANTLE_K: f64 = 1_333.0;
pub const SAG_DIFFUSIVITY_M2_S: f64 = 8.0e-7;

/// ★ THE STRETCH `β`, A NAMED SCATTER (an unrecoverable history, ruling T9): the cratonic basins' fitted stretch runs to 1.5
/// (Xie & Heller 2009: β 1.1–1.5; Allen & Armitage 2012: 1.05–1.2 in the Hudson Bay, under 1.6 in West Siberia), the shields
/// none — `β` uniform on `[1, SAG_BETA_MAX]` over the body, smooth at the basins' own size: the zero-isopach areas run from
/// 10⁵ to 3.5 × 10⁶ km² (Allen & Armitage 2012), whose geometric mean (5.9 × 10⁵ km²) is a disc 868 km across — the field's
/// cell ([`SAG_BASIN_M`]).
pub const SAG_BETA_MAX: f64 = 1.5;
pub const SAG_BASIN_M: f64 = 868_000.0;

/// The stretch field's seed word (the body's seed mixed with it: one field a body).
const SAG_SEED_WORD: u64 = 0x5A61_6753_4167_0001;

/// One year in seconds (the Julian year).
const YEAR_S: f64 = 31_557_600.0;

/// A 64-bit mix (SplitMix64's finaliser): integer arithmetic only.
#[must_use]
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// ★ THE SINE BY ITS SERIES on `[0, π]` (the fence offers no transcendental): `sin x = Σ (−1)ᵏ x^(2k+1)/(2k+1)!`, Horner from the
/// inside with each reciprocal factorial written once — add and multiply alone, so one answer on every target. Twelve terms: at
/// `x = π` the first one left out, `π²⁵/25!`, is under 10⁻¹².
#[must_use]
pub fn sin_series(x: Gf) -> Gf {
    const INV_ODD_FACT: [f64; 12] = [
        1.0,
        1.0 / 6.0,
        1.0 / 120.0,
        1.0 / 5_040.0,
        1.0 / 362_880.0,
        1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        1.0 / 1_307_674_368_000.0,
        1.0 / 355_687_428_096_000.0,
        1.0 / 121_645_100_408_832_000.0,
        1.0 / 51_090_942_171_709_440_000.0,
        1.0 / 25_852_016_738_884_976_640_000.0,
    ];
    let x2 = x * x;
    let mut p = Gf::from_f64(INV_ODD_FACT[11]);
    for c in INV_ODD_FACT[..11].iter().rev() {
        p = Gf::from_f64(*c) - x2 * p;
    }
    x * p
}

/// ★ GRADIENT NOISE (Perlin 2002's improved form: a hashed edge direction at each lattice corner, the quintic fade) at a point
/// measured in cells — floor, add and multiply alone. The bench's value noise first showed the lattice's squares in the stretch
/// field; this is the form the bench settled on, operation for operation.
#[must_use]
pub fn gradient_noise(seed: u64, p: [Gf; 3]) -> Gf {
    const DIRECTIONS: [[i64; 3]; 12] = [
        [1, 1, 0],
        [-1, 1, 0],
        [1, -1, 0],
        [-1, -1, 0],
        [1, 0, 1],
        [-1, 0, 1],
        [1, 0, -1],
        [-1, 0, -1],
        [0, 1, 1],
        [0, -1, 1],
        [0, 1, -1],
        [0, -1, -1],
    ];
    let base = p.map(Gf::floor);
    let f = [p[0] - base[0], p[1] - base[1], p[2] - base[2]];
    let fade =
        |t: Gf| t * t * t * (t * (t * Gf::from_i64(6) - Gf::from_i64(15)) + Gf::from_i64(10));
    let (u, v, w) = (fade(f[0]), fade(f[1]), fade(f[2]));
    let cell = base.map(Gf::to_i64_floor);
    let corner = |dx: i64, dy: i64, dz: i64| {
        let mut h = mix64(seed);
        for c in [cell[0] + dx, cell[1] + dy, cell[2] + dz] {
            h = mix64(h ^ c as u64);
        }
        let g = DIRECTIONS[(h % 12) as usize];
        Gf::from_i64(g[0]) * (f[0] - Gf::from_i64(dx))
            + Gf::from_i64(g[1]) * (f[1] - Gf::from_i64(dy))
            + Gf::from_i64(g[2]) * (f[2] - Gf::from_i64(dz))
    };
    let lerp = |a: Gf, b: Gf, t: Gf| a + (b - a) * t;
    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

/// A node's unit direction under the fence: the lattice's integer word over its unit, normalised.
#[must_use]
pub fn node_dir(lattice: &MacroLattice, node: u32) -> [Gf; 3] {
    let unit = Gf::from_i64(1i64 << vd_recipe::bend::DIR_BITS);
    let d = lattice
        .direction(node)
        .map(|c| Gf::from_i64(c.raw()) / unit);
    let inv = Gf::ONE / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] * inv, d[1] * inv, d[2] * inv]
}

/// `(β/π)·sin(π/β)` for `β ≥ 1`: the thermal sag's shape term, read as `sin(π − π/β)` so the series runs on `[0, π)`.
fn stretch_shape(beta: Gf) -> Gf {
    let pi = Gf::from_f64(std::f64::consts::PI);
    (beta / pi) * sin_series(pi - pi / beta)
}

/// Which of the two sags a solve applies (the bench's switches, the game's from generator 30).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SagLaws {
    /// Law 1, the thermal sag after the raise.
    pub sag: bool,
    /// Law 2, the rifted margin's thermal sag.
    pub margin: bool,
}

/// ★ THE SAG OF EACH NODE OVER THE SOLVE (laws 1 and 2): its sag terms, its stretch time, and what it has sunk so far.
#[derive(Clone, Debug)]
pub struct Sag {
    /// The node's air-loaded syn-rift sag and its final thermal sag, metres, already times its crust share (zero: none).
    rift_m: Vec<Gf>,
    thermal_m: Vec<Gf>,
    /// The node's stretch time, years from the solve's start.
    at_yr: Vec<u64>,
    tau_yr: Gf,
    /// What each node has sunk so far, sixteenths (negative).
    applied: Vec<i32>,
    /// The stretch at each node (one where law 1 is off or its plate never raised).
    beta: Vec<Gf>,
}

impl Sag {
    /// The sag of `land` under `laws`, from each plate's raise (`raise_yr`, years from the solve's start) over a history of
    /// `age_yr` years; `None` with both laws off.
    #[must_use]
    pub fn of(
        body: &BodyDefinition,
        lattice: &MacroLattice,
        land: &Land,
        raise_yr: &[u64],
        age_yr: u64,
        laws: SagLaws,
    ) -> Option<Sag> {
        if !(laws.sag | laws.margin) {
            return None;
        }
        let n = lattice.node_count();
        let cap_ratio = Gf::from_f64(relief_cap_m(body)) / Gf::from_f64(EARTH_RELIEF_CAP_M);
        let a = Gf::from_f64(SAG_PLATE_M) * cap_ratio;
        let at1 = Gf::from_f64(SAG_EXPANSION_PER_K) * Gf::from_f64(SAG_MANTLE_K);
        let (rm, rc) = (
            Gf::from_f64(MANTLE_DENSITY_KGM3),
            Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3),
        );
        let pi = Gf::from_f64(std::f64::consts::PI);
        let tau_yr = a * a / (pi * pi * Gf::from_f64(SAG_DIFFUSIVITY_M2_S)) / Gf::from_f64(YEAR_S);
        let e0 = Gf::from_i64(4) * a * at1 / (pi * pi);
        let beta = if laws.sag {
            stretch_field(body, lattice)
        } else {
            vec![Gf::ONE; n]
        };
        let mut beta = beta;
        let t_o = Gf::from_f64(EARTH_OCEANIC_CRUST_M) * cap_ratio;
        let freeboard = land.freeboard_factor;
        let mut rift_m = vec![Gf::ZERO; n];
        let mut thermal_m = vec![Gf::ZERO; n];
        let mut at_yr = vec![0u64; n];
        let two = Gf::from_i64(2);
        for k in 0..n {
            let p = usize::from(land.plate[k]);
            if raise_yr[p] >= age_yr {
                beta[k] = Gf::ONE;
                continue;
            }
            let share = Gf::from_i64(i64::from(land.crust[k])) / Gf::from_i64(255);
            let b = beta[k];
            let tc = Gf::from_f64(EARTH_CONTINENTAL_CRUST_M)
                * cap_ratio
                * land.plates[p].crust_scatter
                * freeboard;
            let syn = a
                * (Gf::ONE - Gf::ONE / b)
                * ((rm - rc) * (tc / a) * (Gf::ONE - at1 * tc / (two * a)) - at1 * rm / two)
                / (rm * (Gf::ONE - at1));
            rift_m[k] = share * syn;
            thermal_m[k] = share * e0 * stretch_shape(b);
            if laws.margin & (land.uplift[k] == 0) & (land.crust[k] < 255) {
                let bm = tc / (t_o + (tc - t_o) * share);
                thermal_m[k] += share * e0 * stretch_shape(bm);
            }
            at_yr[k] = age_yr - raise_yr[p];
        }
        Some(Sag {
            rift_m,
            thermal_m,
            at_yr,
            tau_yr,
            applied: vec![0; n],
            beta,
        })
    }

    /// One node's sag at `t` (years from the solve's start), metres down.
    fn sag_at(&self, k: usize, t: u64) -> Gf {
        let at = self.at_yr[k];
        if (t <= at) | ((self.rift_m[k] == Gf::ZERO) & (self.thermal_m[k] == Gf::ZERO)) {
            return Gf::ZERO;
        }
        let since = Gf::from_i64((t - at) as i64);
        self.rift_m[k] + self.thermal_m[k] * (Gf::ONE - (-since / self.tau_yr).exp_fine())
    }

    /// Each node's sag at `t`, metres down (the freeboard's fixed point reads it at the present).
    #[must_use]
    pub fn at(&self, t: u64) -> Vec<Gf> {
        (0..self.rift_m.len()).map(|k| self.sag_at(k, t)).collect()
    }

    /// The pass ending at `t1`: each node sinks to its sag at `t1` (whole sixteenths, the remainder carried by the running
    /// total, so the history's sum is the sag's own to the last sixteenth).
    pub fn step(&mut self, z: &mut [i32], t1: u64) {
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        let mut applied = std::mem::take(&mut self.applied);
        for (k, (h, done)) in z.iter_mut().zip(applied.iter_mut()).enumerate() {
            let sag_m = self.sag_at(k, t1);
            if sag_m == Gf::ZERO {
                continue;
            }
            let target = -(sag_m * steps + Gf::HALF).to_i64_floor() as i32;
            *h += target - *done;
            *done = target;
        }
        self.applied = applied;
    }

    /// The stretch at each node (the maps' reading).
    #[must_use]
    pub fn beta(&self) -> &[Gf] {
        &self.beta
    }

    /// What each node has sunk so far, sixteenths (negative; the maps' reading).
    #[must_use]
    pub fn applied(&self) -> &[i32] {
        &self.applied
    }
}

/// ★ THE STRETCH FIELD: the gradient noise at the basins' cell over each node's direction, ranked to a uniform share of
/// `[1, SAG_BETA_MAX]` over the body's nodes (ties by the node's index: one order on every host).
fn stretch_field(body: &BodyDefinition, lattice: &MacroLattice) -> Vec<Gf> {
    let n = lattice.node_count();
    let scale = Gf::from_f64(body.radius_m()) / Gf::from_f64(SAG_BASIN_M);
    let seed = mix64(body.seed() ^ SAG_SEED_WORD);
    let raw: Vec<Gf> = (0..n as u32)
        .map(|k| {
            let d = node_dir(lattice, k);
            gradient_noise(seed, [d[0] * scale, d[1] * scale, d[2] * scale])
        })
        .collect();
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by(|&x, &y| {
        raw[x as usize]
            .partial_cmp(&raw[y as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.cmp(&y))
    });
    let span = Gf::from_f64(SAG_BETA_MAX) - Gf::ONE;
    let count = Gf::from_i64(n as i64);
    let mut beta = vec![Gf::ONE; n];
    for (rank, &k) in order.iter().enumerate() {
        beta[k as usize] = Gf::ONE + span * (Gf::from_i64(rank as i64) + Gf::HALF) / count;
    }
    beta
}

/// The rounds the freeboard's fixed point may take before it stops and reports itself unsettled — a numerical bound read as a
/// finding, never a law.
pub const FREEBOARD_ROUNDS_BOUND: u32 = 32;

/// The land balanced after its sag, with the fixed point's record.
#[derive(Clone, Debug)]
pub struct BalancedLand {
    pub land: Land,
    /// The freeboard factor at each round, the first the land before any sag.
    pub factors: Vec<f64>,
    /// The rounds taken, and whether the first ground settled within a sixteenth at every node.
    pub rounds: u32,
    pub settled: bool,
}

/// ★ THE FREEBOARD'S FIXED POINT (ruling B224 Q8 (a); the design §2.1): the freeboard law balances the land as it will stand
/// at the present, after the sag; the sag depends on the land it is read on (its crust thickness follows the freeboard's
/// factor), so the two are iterated — the land, its belts and raise times, its sag at the present, the land balanced on that
/// sag — until no node's first ground moves by more than a sixteenth between two rounds (the fixed point to the ground's own
/// step). The bench stopped after two rounds (the factor 1.398 → 1.721 → 1.812 on the home planet); the game goes to the
/// fixed point. With both sag laws off, the land as before.
#[must_use]
pub fn balanced_land(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &crate::solve::SolveWords,
    age_yr: u64,
    cores: crate::par::Cores,
    laws: SagLaws,
    plates: crate::land::PlateLaw,
) -> BalancedLand {
    let land_words = words.land();
    let mut land = crate::land::initial_land_by(body, lattice, &land_words, cores, None, plates);
    let mut factors = vec![land.freeboard_factor.to_f64()];
    let (mut rounds, mut settled) = (0u32, !(laws.sag | laws.margin));
    while !settled && (rounds < FREEBOARD_ROUNDS_BOUND) {
        let belts = crate::belts::belts_by(body, lattice, words, &land, age_yr, plates, cores);
        let raise = crate::solve::raise_times(&land.plates, age_yr, belts.report.t_m_yr > 0);
        let Some(sag) = Sag::of(body, lattice, &land, &raise, age_yr, laws) else {
            break;
        };
        let present = sag.at(age_yr);
        let next =
            crate::land::initial_land_by(body, lattice, &land_words, cores, Some(&present), plates);
        let moved = land
            .z
            .iter()
            .zip(&next.z)
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap_or(0);
        rounds += 1;
        factors.push(next.freeboard_factor.to_f64());
        land = next;
        settled = moved <= 1;
    }
    BalancedLand {
        land,
        factors,
        rounds,
        settled,
    }
}

#[cfg(test)]
mod tests {
    //! ★ A TEST MAY READ THE HOST'S FUNCTIONS (ruling F7's rule is about the SHIPPED path): a fixture's field is written with
    //! the host's `sin` and `max`.
    #![allow(
        clippy::disallowed_methods,
        reason = "a test's fixture reads the host's functions; never the law's path"
    )]
    use super::*;

    /// The sine's series against the angles it is exact at, and within 10⁻¹² of the host's sine over `[0, π]` (a test may
    /// read the host's; the recipe never does).
    #[test]
    fn the_sine_series_holds_over_its_range() {
        assert_eq!(sin_series(Gf::ZERO), Gf::ZERO);
        let mut k = 0;
        while k <= 64 {
            let x = std::f64::consts::PI * f64::from(k) / 64.0;
            let s = sin_series(Gf::from_f64(x)).to_f64();
            assert!(
                (s - x.sin()).abs() < 1e-12,
                "x {x}: {s} against {}",
                x.sin()
            );
            k += 1;
        }
    }

    /// The shape term: one at no stretch's limit is nought (β = 1: sin π), and rises with the stretch.
    #[test]
    fn the_stretch_shape_is_nought_unstretched_and_rises() {
        assert!(stretch_shape(Gf::ONE).to_f64().abs() < 1e-12);
        let a = stretch_shape(Gf::from_f64(1.2)).to_f64();
        let b = stretch_shape(Gf::from_f64(1.5)).to_f64();
        assert!((0.0 < a) & (a < b), "{a} {b}");
        let want = 1.5 / std::f64::consts::PI * (std::f64::consts::PI / 1.5).sin();
        assert!((b - want).abs() < 1e-12, "{b} {want}");
    }

    /// The noise: nought at a lattice corner, the same value for the same point, within [−1, 1] elsewhere.
    #[test]
    fn the_gradient_noise_is_nought_at_corners_and_bounded() {
        assert_eq!(
            gradient_noise(7, [Gf::from_i64(3), Gf::from_i64(-2), Gf::from_i64(5)]),
            Gf::ZERO
        );
        let mut seen = 0.0f64;
        for i in 0..200 {
            let t = Gf::from_f64(f64::from(i) * 0.137);
            let v = gradient_noise(7, [t, t * Gf::from_f64(0.61), Gf::from_f64(0.3) - t]).to_f64();
            assert!(v.abs() <= 1.0, "{v}");
            seen = seen.max(v.abs());
            assert_eq!(
                gradient_noise(7, [t, t * Gf::from_f64(0.61), Gf::from_f64(0.3) - t]).to_f64(),
                v
            );
        }
        assert!(seen > 0.1, "{seen}");
    }
}
