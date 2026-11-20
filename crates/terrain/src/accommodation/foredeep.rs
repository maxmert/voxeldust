//! ★ LAW 3, THE FOREDEEP: THE BELT'S WEIGHT BENDS THE PLATE BEFORE IT (Garfunkel & Greiling 2002 after Hetényi and Nadai; the
//! point load on a thin elastic plate over a fluid, Brotchie & Silvester 1969, Turcotte & Schubert 2014 §3) — the world move's
//! S1 (ruling B258), the bench's form (`vd_bins::solve_copy`, ACCOMMODATION_FOREDEEP) under the float fence.
//!
//! Each pass the wedge's rise is a load `P = ρc·g·ΔV` on its plate, which deflects every point at distance `r` by
//! `w(r) = −P·α²/(2πD)·kei(r/α)`, `α = (D/(ρm·g))^(1/4)` (the hole AIR-filled: whatever fills it loads the plate through the
//! solve's own rebound), `D = E·Te³/(12(1 − ν²))` from the body's elastic thickness; the deflection reaches zero near 3.9α and
//! rises in a low bulge beyond. THE LOAD BENDS ONLY THE PLATE IT STANDS ON: a plate's edge is a break (the trench, a ridge, a
//! suture), so the kernel is walked inside the loaded plate alone and scaled so that plate takes the load's whole volume
//! (`ρc/ρm` of it) — at a straight edge the scale is two, the broken plate's gain over the continuous one (Turcotte & Schubert
//! §3.18). The belt's own nodes keep the surface its law gives them; the deflection moves the ground no boundary moves (the
//! foreland, the plains, the open ocean floor). The wedge's material that would fill its own deflection is not counted (a
//! stated simplification: the load is the surface rise).
//!
//! **Example.** A belt rises 40 m over a pass across a band of nodes on its plate's edge; the load bends that plate alone: the
//! plain before the belt sinks most within about one flexural parameter, the ground past four rises a little on the bulge,
//! and the plate across the trench does not move.
use std::collections::{BTreeMap, BTreeSet};

use super::node_dir;
use crate::BodyDefinition;
use crate::belts::{Belts, wedge_step};
use crate::gf::Gf;
use crate::land::{
    CONTINENTAL_CRUST_DENSITY_KGM3, Land, MANTLE_DENSITY_KGM3, POISSON_RATIO, YOUNG_MODULUS_PA,
};
use crate::macro_lattice::{MacroLattice, NO_NODE};
use crate::solve::Z_STEPS_PER_M;

/// The kernel's reach in flexural parameters: `|kei|` at 12 is under 0.01 % of `kei(0)`, and the deflection inside it holds the
/// load's whole volume to 0.1 % (at 8 it missed 0.7 %).
pub const FOREDEEP_REACH_ALPHAS: f64 = 12.0;

/// Euler's constant γ (Kelvin's series' ψ term).
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// The square of a fenced number.
fn sq(x: Gf) -> Gf {
    x * x
}

/// ★ KELVIN'S FUNCTION `kei x` by its ascending series (Abramowitz & Stegun 1964, 9.9.12 with ν = 0) under the fence: add,
/// multiply, divide and [`Gf::ln_fine`]; exact to the doubles' precision over the kernel's reach.
#[must_use]
pub fn kei(x: Gf) -> Gf {
    let quarter_pi = Gf::from_f64(std::f64::consts::FRAC_PI_4);
    if x < Gf::from_f64(1.0e-12) {
        return -quarter_pi;
    }
    let (one, two, three) = (Gf::ONE, Gf::from_i64(2), Gf::from_i64(3));
    let q = x * x / Gf::from_i64(4);
    let q2 = q * q;
    let (mut ber, mut bei, mut tail) = (Gf::ZERO, Gf::ZERO, Gf::ZERO);
    let (mut t_ber, mut t_bei) = (one, q);
    let mut psi = one - Gf::from_f64(EULER_GAMMA);
    let tiny = Gf::from_f64(1.0e-20);
    for k in 0..60 {
        if k % 2 == 0 {
            ber += t_ber;
            bei += t_bei;
            tail += psi * t_bei;
        } else {
            ber -= t_ber;
            bei -= t_bei;
            tail -= psi * t_bei;
        }
        let kk = Gf::from_i64(k);
        t_ber *= q2 / sq((two * kk + one) * (two * kk + two));
        t_bei *= q2 / sq((two * kk + two) * (two * kk + three));
        psi += one / (two * kk + two) + one / (two * kk + three);
        if (t_ber.abs() < tiny) & (t_bei.abs() < tiny) {
            break;
        }
    }
    -(x / two).ln_fine() * bei - quarter_pi * ber + tail
}

/// The chord between two unit directions, times `radius`.
fn chord(a: [Gf; 3], b: [Gf; 3], radius: Gf) -> Gf {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * radius
}

/// ★ THE FOREDEEP'S STATE over the solve: the coarse level its kernel walks, each block's plates, the reaches built on first
/// load, the deflection so far on each loaded plate, and what each open node has moved.
#[derive(Clone, Debug)]
pub struct Foredeep {
    coarse: MacroLattice,
    /// Each node's block on the coarse level, and the coarse nodes' directions.
    parent: Vec<u32>,
    coarse_dir: Vec<[Gf; 3]>,
    radius_m: Gf,
    alpha_m: Gf,
    /// `ρc·g·α²/(2πD)`: the deflection per cubic metre of load per unit of `−kei`.
    per_m3: Gf,
    /// Each node's plate: the load bends the plate it stands on.
    plate: Vec<u8>,
    /// Each coarse block's plates and the area each holds in it, m².
    coarse_plates: Vec<Vec<(u8, Gf)>>,
    /// Each loaded (block, plate)'s reach: the plate's blocks within the kernel's reach with their scaled `−kei(r/α)`.
    reach: BTreeMap<(u32, u8), Vec<(u32, Gf)>>,
    /// The deflection so far at each coarse block, metres down, per loaded plate.
    w_c: BTreeMap<u8, Vec<Gf>>,
    /// The nodes the deflection moves, and what each has moved so far (sixteenths, down negative).
    open: Vec<bool>,
    applied: Vec<i32>,
    /// The readings: each reach's gain, the load's volume (m³) and the loads no plate could take.
    gains: Vec<Gf>,
    load_m3: Gf,
    lost_m3: Gf,
}

/// The foredeep's readings at the solve's end.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForedeepReadings {
    pub alpha_m: f64,
    pub coarse_node_m: f64,
    pub coarse_blocks: usize,
    pub load_m3: f64,
    pub lost_m3: f64,
    /// Each reach's gain, ascending.
    pub gains: Vec<f64>,
}

impl Foredeep {
    /// The foredeep over `land`'s plates and `belts`' open ground, on a body of elastic thickness `te_m`.
    #[must_use]
    pub fn of(
        body: &BodyDefinition,
        lattice: &MacroLattice,
        land: &Land,
        belts: &Belts,
        te_m: u32,
    ) -> Option<Foredeep> {
        let g = Gf::from_i64(i64::from(body.facts().gravity_mm_s2)) / Gf::from_i64(1_000);
        let te = Gf::from_i64(i64::from(te_m));
        let d = Gf::from_f64(YOUNG_MODULUS_PA) * te * te * te
            / (Gf::from_i64(12)
                * (Gf::ONE - Gf::from_f64(POISSON_RATIO) * Gf::from_f64(POISSON_RATIO)));
        let alpha_m = (d / (Gf::from_f64(MANTLE_DENSITY_KGM3) * g)).sqrt().sqrt();
        // The coarse level whose node is nearest half the flexural parameter.
        let half = alpha_m / Gf::from_i64(2);
        let mut k = 0u32;
        let mut best: Option<Gf> = None;
        let mut level = 0u32;
        while let Some(c) = lattice.coarser(level) {
            let off = (Gf::from_f64(c.node_m()) - half).abs();
            if best.is_none_or(|b| off < b) {
                best = Some(off);
                k = level;
            }
            level += 1;
        }
        let coarse = lattice.coarser(k)?;
        let n = lattice.node_count();
        let parent: Vec<u32> = (0..n as u32)
            .map(|node| {
                let (face, i, j) = lattice.split(node);
                coarse.index(face, i >> k, j >> k)
            })
            .collect();
        let coarse_dir: Vec<[Gf; 3]> = (0..coarse.node_count() as u32)
            .map(|c| node_dir(&coarse, c))
            .collect();
        let mut coarse_plates: Vec<Vec<(u8, Gf)>> = vec![Vec::new(); coarse.node_count()];
        for node in 0..n {
            let here = &mut coarse_plates[parent[node] as usize];
            let p = land.plate[node];
            let a = Gf::from_i64(lattice.area_m2(node as u32) as i64);
            match here.iter_mut().find(|(q, _)| *q == p) {
                Some((_, sum)) => *sum += a,
                None => here.push((p, a)),
            }
        }
        let open: Vec<bool> = (0..n)
            .map(|i| (land.uplift[i] == 0) & (belts.total[i] <= 0))
            .collect();
        let pi = Gf::from_f64(std::f64::consts::PI);
        Some(Foredeep {
            parent,
            coarse_dir,
            radius_m: Gf::from_f64(body.radius_m()),
            alpha_m,
            per_m3: Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3) * g * alpha_m * alpha_m
                / (Gf::from_i64(2) * pi * d),
            plate: land.plate.clone(),
            coarse_plates,
            reach: BTreeMap::new(),
            w_c: BTreeMap::new(),
            open,
            applied: vec![0; n],
            gains: Vec::new(),
            load_m3: Gf::ZERO,
            lost_m3: Gf::ZERO,
            coarse,
        })
    }

    /// The area plate `p` holds in coarse block `c`, m² (none where it holds nothing).
    fn area_on(&self, c: u32, p: u8) -> Option<Gf> {
        self.coarse_plates[c as usize]
            .iter()
            .find(|(q, _)| *q == p)
            .map(|&(_, a)| a)
    }

    /// Plate `p`'s coarse blocks within the kernel's reach of `b`, walked through the plate over the coarse lattice's seam
    /// table, with their `−kei(r/α)` scaled so the plate takes the whole volume (`∫ −kei(r/α) dA = 2πα²` over the open plane),
    /// and that scale. Empty where the plate's part of the kernel holds no positive volume.
    fn reach_of(&self, b: u32, p: u8) -> (Vec<(u32, Gf)>, Gf) {
        let reach_m = Gf::from_f64(FOREDEEP_REACH_ALPHAS) * self.alpha_m;
        let mut seen = BTreeSet::from([b]);
        let mut front = vec![b];
        let mut out = Vec::new();
        let mut held = Gf::ZERO;
        while !front.is_empty() {
            let mut next = Vec::new();
            for c in front {
                let r = chord(
                    self.coarse_dir[c as usize],
                    self.coarse_dir[b as usize],
                    self.radius_m,
                );
                let Some(area) = self.area_on(c, p) else {
                    continue;
                };
                if r > reach_m {
                    continue;
                }
                let kernel = -kei(r / self.alpha_m);
                held += kernel * area;
                out.push((c, kernel));
                for nb in self.coarse.neighbours(c) {
                    if (nb != NO_NODE) && seen.insert(nb) {
                        next.push(nb);
                    }
                }
            }
            front = next;
        }
        if held <= Gf::ZERO {
            return (Vec::new(), Gf::ZERO);
        }
        let gain =
            Gf::from_i64(2) * Gf::from_f64(std::f64::consts::PI) * self.alpha_m * self.alpha_m
                / held;
        for o in &mut out {
            o.1 *= gain;
        }
        (out, gain)
    }

    /// The pass `[t0, t1)`: the wedge's rise loads its blocks on its own plate, the plate's coarse deflection grows, and every
    /// open node sinks (or rises on the bulge) to its plate's share of the coarse field read smoothly over its block's ring.
    pub fn step(&mut self, z: &mut [i32], lattice: &MacroLattice, belts: &Belts, t0: u64, t1: u64) {
        let mut load: BTreeMap<(u32, u8), Gf> = BTreeMap::new();
        for w in &belts.wedge {
            let step = wedge_step(w, t0, t1);
            if step != 0 {
                let v = Gf::from_i64(step) / Gf::from_i32(Z_STEPS_PER_M)
                    * Gf::from_i64(lattice.area_m2(w.node) as i64);
                let key = (self.parent[w.node as usize], self.plate[w.node as usize]);
                let e = load.entry(key).or_insert(Gf::ZERO);
                *e += v;
            }
        }
        if load.is_empty() {
            return;
        }
        let cn = self.coarse.node_count();
        let mut touched: BTreeMap<u8, Vec<bool>> = BTreeMap::new();
        for ((b, p), v) in load {
            if !self.reach.contains_key(&(b, p)) {
                let (r, gain) = self.reach_of(b, p);
                self.gains.push(gain);
                self.reach.insert((b, p), r);
            }
            let reach = &self.reach[&(b, p)];
            self.load_m3 += v;
            if reach.is_empty() {
                self.lost_m3 += v;
                continue;
            }
            let w = self.w_c.entry(p).or_insert_with(|| vec![Gf::ZERO; cn]);
            let t = touched.entry(p).or_insert_with(|| vec![false; cn]);
            for &(c, kernel) in reach {
                w[c as usize] += v * self.per_m3 * kernel;
                t[c as usize] = true;
            }
        }
        let spacing = Gf::from_f64(self.coarse.node_m());
        let reach_tent = Gf::from_f64(1.5) * spacing;
        let mut applied = std::mem::take(&mut self.applied);
        for (node, (h, applied)) in z.iter_mut().zip(applied.iter_mut()).enumerate() {
            if !self.open[node] {
                continue;
            }
            let p = self.plate[node];
            let Some(t) = touched.get(&p) else {
                continue;
            };
            let w = &self.w_c[&p];
            let pc = self.parent[node];
            let ring = self.coarse.neighbours(pc);
            if !t[pc as usize] && ring.iter().all(|&c| (c == NO_NODE) || !t[c as usize]) {
                continue;
            }
            let here = node_dir(lattice, node as u32);
            let (mut sum, mut weight) = (Gf::ZERO, Gf::ZERO);
            for c in std::iter::once(pc).chain(ring.into_iter().filter(|&c| c != NO_NODE)) {
                if self.area_on(c, p).is_none() {
                    continue;
                }
                let d = chord(self.coarse_dir[c as usize], here, self.radius_m);
                let tent = (Gf::ONE - d / reach_tent).greater(Gf::ZERO);
                sum += tent * w[c as usize];
                weight += tent;
            }
            if weight <= Gf::ZERO {
                continue;
            }
            let x = sum / weight * Gf::from_i32(Z_STEPS_PER_M);
            let target = -round_half_away(x);
            *h += target - *applied;
            *applied = target;
        }
        self.applied = applied;
    }

    /// What each node has moved so far, sixteenths (down negative; the maps' reading).
    #[must_use]
    pub fn applied(&self) -> &[i32] {
        &self.applied
    }

    /// The readings at the solve's end.
    #[must_use]
    pub fn readings(&self) -> ForedeepReadings {
        let mut gains: Vec<f64> = self.gains.iter().map(|g| g.to_f64()).collect();
        gains.sort_by(f64::total_cmp);
        ForedeepReadings {
            alpha_m: self.alpha_m.to_f64(),
            coarse_node_m: self.coarse.node_m(),
            coarse_blocks: self.coarse.node_count(),
            load_m3: self.load_m3.to_f64(),
            lost_m3: self.lost_m3.to_f64(),
            gains,
        }
    }
}

/// Round half away from zero (the bench's `f64::round`), under the fence.
fn round_half_away(x: Gf) -> i32 {
    // Exact at every magnitude: the fraction after truncation is exact (Sterbenz), so the half is compared exactly — where
    // `(x + 0.5).floor()` rounds 0.49999999999999994 up and misreads odd integers past 2⁵².
    let t = x.trunc();
    let f = x - t;
    let r = if f >= Gf::HALF {
        t + Gf::ONE
    } else if f <= -Gf::HALF {
        t - Gf::ONE
    } else {
        t
    };
    r.to_i64_floor() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kelvin's function at its tabled values (Abramowitz & Stegun 1964, Table 9.12): kei 0 = −π/4, kei 1 = −0.494 994 0,
    /// kei 2 = −0.202 400 7, kei 5 = +0.011 3; and the series holds past the kernel's reach.
    #[test]
    fn kelvins_function_meets_its_table() {
        let at = |x: f64| kei(Gf::from_f64(x)).to_f64();
        assert!((at(0.0) + std::f64::consts::FRAC_PI_4).abs() < 1e-15);
        assert!((at(1.0) + 0.494_994_0).abs() < 1e-6, "{}", at(1.0));
        assert!((at(2.0) + 0.202_400_7).abs() < 1e-6, "{}", at(2.0));
        assert!((at(5.0) - 0.011_3).abs() < 1e-3, "{}", at(5.0));
        assert!(at(12.0).abs() < 1e-4, "{}", at(12.0));
    }

    /// Kelvin's `kei`: its first zero at 3.9147 (Abramowitz & Stegun 1964, Table 9.12), and the point load's whole deflection
    /// the load over the restoring weight (`∫₀^∞ x·kei x dx = −1`).
    #[test]
    fn kelvins_function_crosses_and_integrates_as_published() {
        assert!(kei(Gf::from_f64(3.90)) < Gf::ZERO);
        assert!(kei(Gf::from_f64(3.93)) > Gf::ZERO);
        let dx = 1.0e-3;
        let integral: f64 = (0..14_000)
            .map(|i| {
                let x = (f64::from(i) + 0.5) * dx;
                x * kei(Gf::from_f64(x)).to_f64() * dx
            })
            .sum();
        assert!((integral + 1.0).abs() < 1.0e-3, "{integral}");
    }

    /// Rounding half away from zero, both signs.
    #[test]
    fn rounding_is_half_away_from_zero() {
        assert_eq!(round_half_away(Gf::from_f64(2.5)), 3);
        assert_eq!(round_half_away(Gf::from_f64(-2.5)), -3);
        assert_eq!(round_half_away(Gf::from_f64(-2.4)), -2);
        assert_eq!(round_half_away(Gf::ZERO), 0);
    }
}
