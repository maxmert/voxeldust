//! ★ THE SEA'S OWN WATER: CASE 1 OCEAN OPTICS (ruling B332, amends B109's pure water; `docs/investigation/2026-12-01/
//! water_volume_slices.md` §7). Open-ocean water whose optics follow its phytoplankton, stated by one number, the chlorophyll
//! concentration, through published laws — at the sRGB primaries' dominant wavelengths 612, 549 and 464 nm, as B109's water:
//!
//! - **pure water**: absorption (Pope & Fry 1997) and backscattering, half Morel's (1974) scattering ([`PURE_ABSORB`],
//!   [`PURE_BACKSCATTER`]);
//! - **the particles' absorption** (phytoplankton and detritus): `a_p(λ) = A(λ)·Chl^E(λ)` (Bricaud et al. 1998; the table as
//!   Mobley's Ocean Optics Web Book carries it, `AEmidUVabs.txt`, 548 and 550 nm averaged for 549);
//! - **the yellow substance** (CDOM): `a_y(λ) = 0.2·a_p(440)·e^{−0.014 (λ − 440)}` (Morel & Maritorena 2001, as the Web Book's
//!   new Case 1 model);
//! - **the particles' attenuation**: `c_p(λ) = 0.407·Chl^0.795·(λ/660)^ν`, `ν = 0.5 (log₁₀ Chl − 0.3)` (Loisel & Morel 1998;
//!   Morel et al. 2002), their scattering `b_p = c_p − a_p`;
//! - **the particles' backscatter fraction**: Morel et al.'s (2002) small and large particles mixed, `α_s = 0.855 (0.5 − 0.25
//!   log₁₀ Chl)` of the small (0.014) and the rest of the large (0.0019);
//! - **the particles' phase**: Fournier & Forand's (Fournier & Jonasz 1999) at that backscatter fraction, its index and Junge
//!   slope on Mobley et al.'s (2002) line `n = 1.01 + 0.1542 (μ − 3)`; its mean cosine by quadrature;
//! - **the forward peak by δ-Eddington scaling** (Joseph, Wiscombe & Weinman 1976; as the clouds, B151): `f = g²`, the medium's
//!   scattering `b' = b (1 − f)` and asymmetry `g' = g / (1 + g)` — the peak's light stays in its beam (its blur is not drawn).
//!
//! THE CHLOROPHYLL is a NAMED EARTH CALIBRATION, [`CHL_EARTH_MEDIAN`]: the global ocean's median, about 0.2 mg m⁻³ (Dierssen
//! 2010, PNAS, the SeaWiFS 1997–2009 composite), until a law of the sea's productivity states it per place.
//!
//! **Example.** At 0.2 mg m⁻³ the green channel's beam loses `c = 0.183` a metre (a black target vanishes at 4.8/c ≈ 26 m,
//! Davies-Colley's visibility, the clear ocean's), its deep reflectance `R∞ = 0.33 b_b/a` 0.011 against pure water's 0.0056.

/// The chlorophyll concentration the sea's water is stated by, mg m⁻³: THE NAMED EARTH CALIBRATION (Dierssen 2010).
pub const CHL_EARTH_MEDIAN: f64 = 0.2;
/// The wavelengths, nm (the sRGB primaries' dominant ones, ruling B109).
pub const WAVELENGTHS_NM: [f64; 3] = [612.0, 549.0, 464.0];
/// Pure water's absorption, per metre (Pope & Fry 1997).
pub const PURE_ABSORB: [f64; 3] = [0.2644, 0.0565, 0.0101];
/// Pure water's backscattering, per metre: half Morel's (1974) `b_w = 0.00288 (λ/500)^−4.32`.
pub const PURE_BACKSCATTER: [f64; 3] = [0.000601, 0.000962, 0.001989];
/// Bricaud et al.'s (1998) particle absorption `A(λ)` and `E(λ)` at the three wavelengths, and at 440 nm.
const BRICAUD_A: [f64; 3] = [0.0086, 0.0120, 0.0433];
const BRICAUD_E: [f64; 3] = [0.8303, 0.83715, 0.6121];
const BRICAUD_A_440: f64 = 0.0520;
const BRICAUD_E_440: f64 = 0.6350;
/// The yellow substance's share of the particles' absorption at 440 nm and its spectral slope, nm⁻¹.
const CDOM_SHARE_440: f64 = 0.2;
const CDOM_SLOPE: f64 = 0.014;
/// Loisel & Morel's (1998) particle attenuation at 660 nm: `0.407 Chl^0.795`.
const LOISEL_C0: f64 = 0.407;
const LOISEL_N: f64 = 0.795;
/// Morel et al.'s (2002) small and large particles' backscatter fractions and the small particles' share law.
const SMALL_B: f64 = 0.014;
const LARGE_B: f64 = 0.0019;
const SMALL_SHARE_K: f64 = 0.855;
/// Mobley et al.'s (2002) line of the Fournier–Forand index against the Junge slope.
const FF_N0: f64 = 1.01;
const FF_N_PER_MU: f64 = 0.1542;

/// ONE WATER's inherent optics per channel (612, 549, 464 nm), per metre, and its scattering's asymmetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iops {
    /// The absorption, `a`.
    pub absorb: [f64; 3],
    /// The scattering, `b`.
    pub scatter: [f64; 3],
    /// The backscattering, `b_b`.
    pub backscatter: [f64; 3],
    /// The scattering's mean cosine, `g` (the particles' and pure water's, weighed by their scattering).
    pub asymmetry: [f64; 3],
}

impl Iops {
    /// The δ-Eddington scattering, `b (1 − g²)`: what is left of the scattering once the forward peak counts as unscattered.
    #[must_use]
    pub fn scatter_scaled(&self) -> [f64; 3] {
        [0, 1, 2].map(|i| self.scatter[i] * (1.0 - self.asymmetry[i] * self.asymmetry[i]))
    }

    /// The δ-Eddington beam attenuation, `a + b (1 − g²)`.
    #[must_use]
    pub fn attenuation_scaled(&self) -> [f64; 3] {
        let b = self.scatter_scaled();
        [0, 1, 2].map(|i| self.absorb[i] + b[i])
    }

    /// The δ-Eddington asymmetry, `g / (1 + g)`.
    #[must_use]
    pub fn asymmetry_scaled(&self) -> [f64; 3] {
        self.asymmetry.map(|g| g / (1.0 + g))
    }
}

/// ★ THE CASE 1 WATER at `chl` mg m⁻³ (the laws above).
#[must_use]
pub fn case1(chl: f64) -> Iops {
    let log_chl = chl.log10();
    let nu = 0.5 * (log_chl - 0.3);
    let a_p440 = BRICAUD_A_440 * chl.powf(BRICAUD_E_440);
    let c_p660 = LOISEL_C0 * chl.powf(LOISEL_N);
    let small = SMALL_SHARE_K * (0.5 - 0.25 * log_chl);
    let b_frac = small * SMALL_B + (1.0 - small) * LARGE_B;
    let g_p = ff_asymmetry(b_frac);
    let mut iops = Iops {
        absorb: [0.0; 3],
        scatter: [0.0; 3],
        backscatter: [0.0; 3],
        asymmetry: [0.0; 3],
    };
    for i in 0..3 {
        let lambda = WAVELENGTHS_NM[i];
        let a_p = BRICAUD_A[i] * chl.powf(BRICAUD_E[i]);
        let a_y = CDOM_SHARE_440 * a_p440 * (-CDOM_SLOPE * (lambda - 440.0)).exp();
        let b_p = c_p660 * (lambda / 660.0).powf(nu) - a_p;
        let b_w = 2.0 * PURE_BACKSCATTER[i];
        iops.absorb[i] = PURE_ABSORB[i] + a_p + a_y;
        iops.scatter[i] = b_w + b_p;
        iops.backscatter[i] = PURE_BACKSCATTER[i] + b_frac * b_p;
        // Pure water's phase is symmetric (its mean cosine nought).
        iops.asymmetry[i] = b_p * g_p / iops.scatter[i];
    }
    iops
}

/// The sea's water as the game draws it: Case 1 at [`CHL_EARTH_MEDIAN`] — worked out once (its phase's quadrature is the cost).
#[must_use]
pub fn sea() -> Iops {
    static SEA: std::sync::OnceLock<Iops> = std::sync::OnceLock::new();
    *SEA.get_or_init(|| case1(CHL_EARTH_MEDIAN))
}

/// Fournier & Forand's phase function at the angle `psi` for the index `n` and the Junge slope `mu`, per steradian.
#[must_use]
pub fn ff_phase(psi: f64, n: f64, mu: f64) -> f64 {
    let nu = (3.0 - mu) / 2.0;
    let k = 4.0 / (3.0 * (n - 1.0) * (n - 1.0));
    let s2 = (psi / 2.0).sin().powi(2);
    let d = k * s2;
    let d180 = k;
    let pi = std::f64::consts::PI;
    1.0 / (4.0 * pi * (1.0 - d).powi(2) * d.powf(nu))
        * (nu * (1.0 - d) - (1.0 - d.powf(nu)) + (d * (1.0 - d.powf(nu)) - nu * (1.0 - d)) / s2)
        + (1.0 - d180.powf(nu)) / (16.0 * pi * (d180 - 1.0) * d180.powf(nu))
            * (3.0 * psi.cos().powi(2) - 1.0)
}

/// Fournier & Forand's backscatter fraction for `n` and `mu` (closed form).
#[must_use]
pub fn ff_backscatter(n: f64, mu: f64) -> f64 {
    let nu = (3.0 - mu) / 2.0;
    let d90 = 4.0 / (3.0 * (n - 1.0) * (n - 1.0)) * 0.5;
    1.0 - (1.0 - d90.powf(nu + 1.0) - 0.5 * (1.0 - d90.powf(nu))) / ((1.0 - d90) * d90.powf(nu))
}

/// The Junge slope and index on Mobley et al.'s line whose backscatter fraction is `b_frac` (bisection).
#[must_use]
pub fn ff_params(b_frac: f64) -> (f64, f64) {
    let (mut lo, mut hi) = (3.0001, 4.9);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if ff_backscatter(FF_N0 + FF_N_PER_MU * (mid - 3.0), mid) < b_frac {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu = 0.5 * (lo + hi);
    (FF_N0 + FF_N_PER_MU * (mu - 3.0), mu)
}

/// The Fournier–Forand phase's mean cosine at the backscatter fraction `b_frac`: `∫ cos ψ β̃ dΩ / ∫ β̃ dΩ` by the midpoint rule
/// in `ln ψ` from 10⁻⁸ to π (the forward peak's whole mass).
#[must_use]
pub fn ff_asymmetry(b_frac: f64) -> f64 {
    let (n, mu) = ff_params(b_frac);
    const STEPS: u32 = 40_000;
    let (ua, ub) = (1.0e-8f64.ln(), std::f64::consts::PI.ln());
    let h = (ub - ua) / f64::from(STEPS);
    let (mut total, mut first) = (0.0, 0.0);
    for i in 0..STEPS {
        let psi = (ua + (f64::from(i) + 0.5) * h).exp();
        let w = ff_phase(psi, n, mu) * psi.sin() * psi * h;
        total += w;
        first += w * psi.cos();
    }
    first / total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fournier_forand_phase_is_whole_and_holds_its_backscatter() {
        // The Web Book's table: n 1.08, μ 3.483 → B 0.01; n 1.175, μ 4.065 → B 0.1.
        assert!((ff_backscatter(1.08, 3.483) - 0.01).abs() < 1e-4);
        assert!((ff_backscatter(1.175, 4.065) - 0.1).abs() < 1e-3);
        let (n, mu) = ff_params(0.00888);
        assert!((ff_backscatter(n, mu) - 0.00888).abs() < 1e-9);
        // About 0.962 at the sea's backscatter fraction (very forward, as oceanic particles are).
        let g = ff_asymmetry(0.00888);
        assert!((g - 0.9618).abs() < 2e-3, "{g}");
    }

    #[test]
    fn the_median_ocean_is_clear_ocean() {
        let w = sea();
        let c = [0, 1, 2].map(|i| w.absorb[i] + w.scatter[i]);
        // Davies-Colley's black-target visibility 4.8/c: ~12, ~26 and ~32 m (the clear ocean's).
        let vis = c.map(|c| 4.8 / c);
        assert!(
            (vis[1] - 26.2).abs() < 0.5 && (vis[2] - 31.6).abs() < 0.5,
            "{vis:?}"
        );
        // Bluer than green from above, less blue than pure water (Morel & Prieur's R∞ = 0.33 b_b/a).
        let r = [0, 1, 2].map(|i| 0.33 * w.backscatter[i] / w.absorb[i]);
        assert!(r[2] > 3.0 * r[1] && r[2] < 0.33 * PURE_BACKSCATTER[2] / PURE_ABSORB[2]);
        // Pure water at no chlorophyll's limit: the particles' terms vanish as Chl → 0.
        let clear = case1(1e-6);
        assert!((clear.absorb[1] - PURE_ABSORB[1]).abs() < 1e-4);
    }

    #[test]
    fn the_drawn_waters_constants_are_the_laws() {
        let w = sea();
        let near = |got: [f64; 3], want: [f64; 3]| {
            (0..3).all(|i| (got[i] - want[i]).abs() <= 1e-5 * want[i].abs().max(1e-3))
        };
        use crate::chunks as c;
        assert!(near(c::WATER_ABSORB, w.absorb));
        assert!(near(c::WATER_BACKSCATTER, w.backscatter));
        assert!(near(c::WATER_SCATTER_D, w.scatter_scaled()));
        assert!(near(c::WATER_PHASE_G, w.asymmetry_scaled()));
    }
}
