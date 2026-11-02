//! ★ THE CLOUDS' BASE BY THE LIFTING CONDENSATION LEVEL (ruling B161, 2026-10-31; the owner in the window: "are you sure
//! that the height of the clouds is enough"): the height over the ground at which the surface air, lifted dry, first
//! saturates — Romps 2017's exact expression (J. Atmos. Sci. 74, 3891–3900, eq. 22a, as its published code states it),
//! under the paper's own constants: the triple point, the vapour's energy there, and the heat capacities of dry air, vapour
//! and liquid. Its lower branch of Lambert's W is solved by Halley's iteration from that branch's own series.
//!
//! The climate states the surface air of each cell and season (its temperature at the cell's ground, the energy balance's
//! surface humidity, the pressure there by the barometric law), and the planet's shard ships each cell's base in its
//! climate record ([`crate::sea_wind`], version 6); the client stands the low cloud layers on it over its own ground.
//! MEASURED on the home planet (`climate_bench chain-lcl`): the sea 429 m, the land 1 600 m at the median (5–95 %:
//! 967–2 781 m), the seasons' spread 38 m on the sea and 250 m on land — Earth's marine cumulus (400–700 m) and its
//! continental bases (1–2 km, deserts 2.5–4 km). The column's saturation was refused as the humidity: it put fog at the
//! owner's stand in two seasons of sixteen.
//!
//! **Example.** Air at 300 K and half saturated at 1 000 hPa condenses 1 434 m up (Espy's rule of thumb, 125 m a kelvin of
//! dew-point depression, reads 1.41 km); at 80 % it condenses at 484 m, and saturated air is cloud at the ground.

use crate::gf::Gf;

/// ★ ROMPS 2017's CONSTANTS (the paper's Table 1 and code): the triple point (K, Pa), the vapour's internal energy at the
/// triple point over the liquid's (J/kg), the gas constants of dry air and vapour (J/kg/K), and the specific heats at
/// constant volume of dry air, vapour and liquid water (J/kg/K).
const T_TRIP_K: f64 = 273.16;
const P_TRIP_PA: f64 = 611.65;
const E0V_J_KG: f64 = 2.3740e6;
const R_A: f64 = 287.04;
const R_V: f64 = 461.0;
const CV_A: f64 = 719.0;
const CV_V: f64 = 1418.0;
const CV_L: f64 = 4119.0;

/// The humidity's floor: the law's expression holds for any humidity over nought, and a body with no water states nought
/// (its clouds have no cover to stand on; its base reads some 9 km over the ground).
const RH_FLOOR: f64 = 1.0e-3;

/// Halley's steps on Lambert's lower branch: from the series' start the error falls cubically, under 10⁻¹⁵ in four steps
/// across the law's whole domain (`x` in [−0.19, 0)); eight leave no doubt and cost nothing beside the chain.
const HALLEY_STEPS: usize = 8;

/// ★ LAMBERT'S W ON ITS LOWER BRANCH (`W ≤ −1`, `W·e^W = x`) for `x` in (−1/e, 0): from the branch's series
/// `ln(−x) − ln(−ln(−x))`, Halley's steps. The law's own `x` lies in [−0.19, 0) (a saturated parcel's `c·e^c` with
/// `c ≈ −2.7`), far from the branch point `−1/e`.
///
/// **Example.** `W₋₁(−0.1)` = −3.577 152 063 957 297.
#[must_use]
pub fn lambert_w_lower(x: Gf) -> Gf {
    let l = (-x).ln();
    let mut w = l - (-l).ln();
    for _ in 0..HALLEY_STEPS {
        let ew = w.exp();
        let f = w * ew - x;
        w = w - f / (ew * (w + Gf::ONE) - (w + Gf::TWO) * f / (Gf::TWO * w + Gf::TWO));
    }
    w
}

/// The saturation vapour pressure over liquid at `t_k` (Romps 2017's eq. 2, the same constants), Pa.
pub(crate) fn saturation_pa(t_k: Gf) -> Gf {
    let cp_v = Gf::from_f64(CV_V + R_V);
    let t_trip = Gf::from_f64(T_TRIP_K);
    Gf::from_f64(P_TRIP_PA)
        * (t_k / t_trip).powf((cp_v - Gf::from_f64(CV_L)) / Gf::from_f64(R_V))
        * ((Gf::from_f64(E0V_J_KG) - Gf::from_f64(CV_V - CV_L) * t_trip) / Gf::from_f64(R_V)
            * (Gf::ONE / t_trip - Gf::ONE / t_k))
            .exp()
}

/// The latent heat of sublimation at the triple point over that of evaporation, J/kg (Romps 2017's `E0s`), and the heat
/// capacity of ice, J/kg/K.
const E0S_J_KG: f64 = 0.3337e6;
const CV_S: f64 = 1861.0;

/// ★ The saturation vapour pressure over ice at `t_k` (Romps 2017's eq. 4, the same constants), Pa.
pub(crate) fn saturation_ice_pa(t_k: Gf) -> Gf {
    let cp_v = Gf::from_f64(CV_V + R_V);
    let t_trip = Gf::from_f64(T_TRIP_K);
    Gf::from_f64(P_TRIP_PA)
        * (t_k / t_trip).powf((cp_v - Gf::from_f64(CV_S)) / Gf::from_f64(R_V))
        * ((Gf::from_f64(E0V_J_KG + E0S_J_KG) - Gf::from_f64(CV_V - CV_S) * t_trip)
            / Gf::from_f64(R_V)
            * (Gf::ONE / t_trip - Gf::ONE / t_k))
            .exp()
}

/// ★ THE LIFTING CONDENSATION LEVEL, metres over the air's start: air at `p_pa`, `t_k` and relative humidity `rh` (over
/// liquid, held to [`RH_FLOOR`]–1) lifted dry under gravity `g_m_s2`. Nought for saturated air.
#[must_use]
pub fn condensation_level_m(p_pa: Gf, t_k: Gf, rh: Gf, g_m_s2: Gf) -> Gf {
    let rh = rh.clamp(Gf::from_f64(RH_FLOOR), Gf::ONE);
    let (r_a, r_v) = (Gf::from_f64(R_A), Gf::from_f64(R_V));
    let (cp_a, cp_v) = (Gf::from_f64(CV_A + R_A), Gf::from_f64(CV_V + R_V));
    let pv = rh * saturation_pa(t_k);
    let qv = r_a * pv / (r_v * p_pa + (r_a - r_v) * pv);
    let r_m = (Gf::ONE - qv) * r_a + qv * r_v;
    let cp_m = (Gf::ONE - qv) * cp_a + qv * cp_v;
    let a = -(cp_v - Gf::from_f64(CV_L)) / r_v + cp_m / r_m;
    let b = -(Gf::from_f64(E0V_J_KG) - Gf::from_f64((CV_V - CV_L) * T_TRIP_K)) / (r_v * t_k);
    let c = b / a;
    let w = lambert_w_lower(c * rh.powf(Gf::ONE / a) * c.exp());
    (cp_m * t_k / g_m_s2 * (Gf::ONE - c / w)).greater(Gf::ZERO)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(got: Gf, want: f64, tol: f64) {
        assert!(
            (got.to_f64() - want).abs() <= tol,
            "{} against {want}",
            got.to_f64()
        );
    }

    /// ★ LAMBERT'S LOWER BRANCH: the known value at −0.1, and the law's own range's ends.
    #[test]
    fn lamberts_lower_branch_meets_its_known_values() {
        near(
            lambert_w_lower(Gf::from_f64(-0.1)),
            -3.577_152_063_957_297,
            1.0e-12,
        );
        near(
            lambert_w_lower(Gf::from_f64(-0.2)),
            -2.542_641_357_773_527,
            1.0e-12,
        );
        near(
            lambert_w_lower(Gf::from_f64(-1.0e-6)),
            -16.626_508_901_372_475,
            1.0e-10,
        );
    }

    /// ★ THE BASE BY THE LAW: Romps 2017's expression at four airs (its published code's values), saturated air at the
    /// ground, and drier or warmer air higher.
    #[test]
    fn the_condensation_level_follows_the_law() {
        let g = Gf::from_f64(9.81);
        let at = |p: f64, t: f64, rh: f64| {
            condensation_level_m(Gf::from_f64(p), Gf::from_f64(t), Gf::from_f64(rh), g)
        };
        near(at(1.0e5, 300.0, 0.5), 1_433.844, 0.01);
        near(at(1.0e5, 300.0, 0.8), 483.827, 0.01);
        near(at(1.0e5, 280.0, 0.5), 1_201.426, 0.01);
        near(at(8.5e4, 290.0, 0.4), 1_704.394, 0.01);
        near(at(1.0e5, 300.0, 1.0), 0.0, 1.0e-6);
        // A body with no water reads the floor's base.
        near(at(1.0e5, 300.0, 0.0), 9_451.72, 0.01);
    }
}
