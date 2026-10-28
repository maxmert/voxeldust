//! ★ THE CLOUDS' COVER BY THE CLIMATE (ruling B133, C1; `docs/investigation/2026-10-26/clouds_first_slices.md`): a climate
//! cell's cloud cover from its column's saturation `r` (the column's water over its saturated column, the vapour's own
//! variable, [`super::vapour::Water`]) by Sundqvist, Berge & Kristjánsson 1989's law,
//! `C = 1 − √((1 − r)/(1 − RH_c))` above the critical humidity `RH_c`, nought below it and whole at saturation.
//!
//! **THE CRITICAL HUMIDITY** [`RH_C`] is a named Earth calibration (B38 item 4, B41 item 2; the weather design's WQ9): Quaas
//! 2012 fits it from satellite data as a vertical profile in Sundqvist's form (JGR 117, D09208; its constants not read);
//! the value here is Wang et al. 2022's refit of that form on CloudSat/CALIPSO (JAMES 14, e2022MS003213, Table 1, the inner
//! tropics' zone) at 0.85 of the surface pressure, the low clouds' level. MEASURED on the home planet's generator-28 world
//! (`climate_bench chain-cover`): the year's cover 18 % of the globe (the sea 22 %, the land 6 %), the subtropics and the
//! land clear, the high latitudes' seas and the windward coasts clouded.
//!
//! **Example.** A column at 0.80 of its saturation holds `1 − √(0.20/0.346)` = 24 % cloud; one at 0.60 holds none.
//!
//! ★ THE BASE COVER IS THE CONVECTIVE LAW (ruling B149, 2026-10-27): the column's saturation cannot carry a humidity law to
//! a believable cover (Quaas's own inversion of Sundqvist needs RH_c < 0 for Earth's cover at r ≈ 0.55), so the climate
//! record's cover is now [`convective_cover`] — Slingo 1987's convective cloud on the season's rain, as the GFDL and
//! PlaSim/ExoPlaSim codes state it (an exoplanet model's own law for other bodies): `C = 0.245 + 0.125·ln P`, P the rain in
//! mm/day, nought under the law's own zero (0.14 mm/day) and at most its stated 0.8. MEASURED on the home planet's world
//! (`climate_bench chain-cover`): 28 % of the globe the year round (the sea 29 %, the land 25 %), the summer hemisphere and
//! the wet coasts cloudier, the desert interiors clear. Sundqvist's law stays for the readings.

use crate::gf::Gf;

/// ★ THE CONVECTIVE LAW's constants (Slingo 1987, QJRMS 113; as GFDL `diag_cloud.F90` and PlaSim `rainmod.f90` state them):
/// the cover at 1 mm/day, its rise per e-fold of rain, and its stated ceiling.
pub const CONVECTIVE_AT_ONE_MM: f64 = 0.245;
pub const CONVECTIVE_PER_EFOLD: f64 = 0.125;
pub const CONVECTIVE_CEILING: f64 = 0.8;
/// Seconds a day: the law reads the rain in mm/day.
const DAY_S: f64 = 86_400.0;

/// ★ THE CONVECTIVE COVER of a season's rain `rain` (kg/m²/s — mm/s of water): `0.245 + 0.125·ln P` (P mm/day), nought
/// at or under the law's own zero and at most its stated ceiling.
#[must_use]
pub fn convective_cover(rain: Gf) -> Gf {
    let p = rain * Gf::from_f64(DAY_S);
    // The law's own zero, `e^(−0.245/0.125)` mm/day, through the fenced float (SL10 clause 4).
    let zero = Gf::from_f64(-CONVECTIVE_AT_ONE_MM / CONVECTIVE_PER_EFOLD).exp();
    if p <= zero {
        return Gf::ZERO;
    }
    (Gf::from_f64(CONVECTIVE_AT_ONE_MM) + Gf::from_f64(CONVECTIVE_PER_EFOLD) * p.ln())
        .lesser(Gf::from_f64(CONVECTIVE_CEILING))
}

/// ★ THE CRITICAL HUMIDITY, a named Earth calibration (Wang et al. 2022's refit of Quaas 2012 at 0.85 of the surface
/// pressure, the inner tropics' zone).
pub const RH_C: f64 = 0.654;

/// ★ SUNDQVIST'S COVER of a column at saturation `r` (nought to one; a column past its saturation is whole).
#[must_use]
pub fn cover_of(r: Gf) -> Gf {
    let rh_c = Gf::from_f64(RH_C);
    if r >= Gf::ONE {
        return Gf::ONE;
    }
    if r <= rh_c {
        return Gf::ZERO;
    }
    Gf::ONE - ((Gf::ONE - r) / (Gf::ONE - rh_c)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE CONVECTIVE LAW: nought under its zero, 0.245 at 1 mm/day, 0.125 more an e-fold, at most 0.8.
    #[test]
    fn the_convective_cover_follows_slingo() {
        let per_day = |mm: f64| Gf::from_f64(mm / DAY_S);
        assert_eq!(convective_cover(Gf::ZERO), Gf::ZERO);
        assert_eq!(convective_cover(per_day(0.1)), Gf::ZERO);
        assert!((convective_cover(per_day(1.0)).to_f64() - 0.245).abs() < 1.0e-6);
        let e = std::f64::consts::E;
        assert!((convective_cover(per_day(e)).to_f64() - 0.37).abs() < 1.0e-6);
        assert!((convective_cover(per_day(1.0e4)).to_f64() - 0.8).abs() < 1.0e-9);
        // Just over its zero, just over nought: no step.
        assert!(convective_cover(per_day(0.1412)).to_f64() < 1.0e-3);
    }

    /// ★ THE LAW: nought at and under the critical humidity, whole at and past saturation, and its value between.
    #[test]
    fn the_cover_follows_sundqvist() {
        assert_eq!(cover_of(Gf::from_f64(0.5)), Gf::ZERO);
        assert_eq!(cover_of(Gf::from_f64(RH_C)), Gf::ZERO);
        assert_eq!(cover_of(Gf::ONE), Gf::ONE);
        assert_eq!(cover_of(Gf::from_f64(1.8)), Gf::ONE);
        let c = cover_of(Gf::from_f64(0.8)).to_f64();
        let expected = 1.0 - (0.2f64 / (1.0 - RH_C)).sqrt();
        assert!((c - expected).abs() < 1.0e-9, "{c} against {expected}");
    }
}
