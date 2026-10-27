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

use crate::gf::Gf;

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
