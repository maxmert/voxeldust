//! ★ THE SHRUBS OF COLD PLACES BY LAW (ruling B319; `docs/investigation/2026-11-30/shrubs_by_law_design.md`, the sources in
//! `shrub_sources.md`, read at source): where a shrub can stand above the treeline, its form, its height and the winter snow
//! that bounds it — arctic and alpine alike, at each place's own air (the climate the plants read, [`PlantClimate`]).
//!
//! - **WHERE** — BIOME4's tundra shrub rule (Kaplan, `biome4.f`): the year's degree-days over 0 °C at least [`BIOME4_GDD0_MIN`],
//!   the warmest month under [`BIOME4_TW_MAX_C`], the winter's snowpack at least [`BIOME4_SNOW_MIN_MM`] of water.
//! - **WHICH FORM** — BIOME4's classes by the degree-days over 0 °C ([`ShrubForm`]): prostrate under [`BIOME4_DWARF_GDD0`],
//!   dwarf under [`BIOME4_SHRUB_GDD0`], low and tall shrubs over it.
//! - **HOW TALL** — CAVM's subzones (Walker et al. 2005, Table 1) by the summer warmth index ([`summer_warmth_index`]): the
//!   class's upper height, linear between the classes' bounds ([`cavm_top_m`]); to [`CAVM_TREELINE_TOP_M`] where trees begin
//!   to stand (the CAVM sheet: "at treeline … woody shrubs up to 2 m tall are abundant"). ★ BOUNDED BY THE SNOW (ruling B319
//!   Q2, a NAMED INTERIM): a shoot above the winter's snowpack dies (Hadley & Smith 1986) — no shrub taller than the pack's
//!   depth ([`snow_depth_m`]); the mechanism is at source, a fitted height law is not.
//!
//! **Example.** A place whose seasons stand at −8, −3, +4, +9 °C (a quarter-year each) and whose year brings 600 mm, a third in
//! each of the two cold seasons: GDD0 ≈ 1 180, the warmest season 9 °C — shrub tundra; SWI = (4 + 9)·3 = 39 °C·month — past
//! CAVM's subzone E; the cold seasons pile 400 mm of water, 0.67 m of snow; a shrub there stands at most 0.67 m.

use crate::Gf;
use crate::substance::PlantClimate;

/// BIOME4's least degree-days over 0 °C for a tundra shrub.
pub const BIOME4_GDD0_MIN: f64 = 50.0;
/// BIOME4's warmest-month ceiling for the tundra types, °C (warmer: the forests' and the grasses' climate).
pub const BIOME4_TW_MAX_C: f64 = 15.0;
/// BIOME4's least winter snowpack for a tundra shrub, mm of water.
pub const BIOME4_SNOW_MIN_MM: f64 = 15.0;
/// BIOME4's class bounds by the degree-days over 0 °C: under the first prostrate, under the second dwarf, else shrub tundra.
pub const BIOME4_DWARF_GDD0: f64 = 200.0;
pub const BIOME4_SHRUB_GDD0: f64 = 500.0;

/// CAVM's subzones by the summer warmth index (°C·month, Walker et al. 2005 Table 1) and each one's upper shrub height (m):
/// A (< 6) none, B (6–9) prostrate < 5 cm, C (9–12) hemiprostrate < 15 cm, D (12–20) erect dwarf < 40 cm, E (20–35) a low-shrub
/// layer to 80 cm — the points the height runs through, linear between them.
pub const CAVM_TOPS: [(f64, f64); 5] = [
    (6.0, 0.0),
    (9.0, 0.05),
    (12.0, 0.15),
    (20.0, 0.40),
    (35.0, 0.80),
];
/// CAVM's shrubs at the treeline (the map sheet: "woody shrubs up to 2 m tall are abundant"), m.
pub const CAVM_TREELINE_TOP_M: f64 = 2.0;
/// The days of a month in the summer warmth index's unit (the year's mean month).
pub const MONTH_DAYS: f64 = 365.25 / 12.0;
/// ★ THE WINTER SNOWPACK'S WATER OVER ITS DEPTH (ruling B321): Scott, Hansell & Erickson 1993 (Arctic 46:316) measured 25 % (powder)
/// to 29 % (exposed) at a krummholz treeline — their mean, a named Earth calibration (the snow line's season-end density is another
/// time of year's).
pub const SNOW_WATER_SHARE: f64 = 0.27;

/// ★ THE TROPICAL ALPINE SHRUB BELT (ruling B321: where no season freezes BIOME4 has no class — its snow test alone would remove the
/// shrubs the páramo, the Afroalpine and Kinabalu hold): the páramo's zonation by the mean annual air (Morales et al. 2007 via
/// Hofstede et al. 2014, UICN Quito pp. 28–29 — a NAMED Andean calibration): the shrub-dominated subpáramo from ~6 to 8–9 °C, the
/// grass páramo with scattered shrubs (its tussocks 1–1.5 m) from 3 to 6 °C, the superpáramo's dwarf and prostrate shrubs (Bader
/// 2007's "low (< 30 cm) shrub páramo") under 3 °C — the shrubs' upper height (m) at those bounds, linear between them: no shrub
/// past the 2 m break a tree stands at where no snow lies (Holtmeier 2009 via Jacob et al. 2014).
pub const PARAMO_TOPS: [(f64, f64); 4] = [(0.0, 0.05), (3.0, 0.30), (6.0, 1.0), (9.0, 2.0)];
/// CAVM's least height of the low shrubs (the meshes' form), m.
pub const LOW_SHRUB_M: f64 = 0.40;

/// ★ BIOME4's TUNDRA SHRUB FORMS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShrubForm {
    /// Prostrate dwarf shrubs (CAVM's B–C: under 5–15 cm).
    Prostrate,
    /// Dwarf shrubs (CAVM's D: erect, under 40 cm).
    Dwarf,
    /// Low and tall shrubs (CAVM's E and the treeline: 0.4–2 m).
    Shrub,
}

/// ★ THE SHRUB FORM a place's climate allows by BIOME4's rule, its winter snowpack `snow_mm` mm of water; `None` where no tundra
/// shrub stands (too cold, too warm a summer, too little snow).
#[must_use]
pub fn shrub_form(c: &PlantClimate, snow_mm: Gf) -> Option<ShrubForm> {
    let gdd0 = c.gdd0.to_f64();
    if gdd0 < BIOME4_GDD0_MIN
        || c.tw_c.to_f64() >= BIOME4_TW_MAX_C
        || snow_mm.to_f64() < BIOME4_SNOW_MIN_MM
    {
        return None;
    }
    Some(if gdd0 < BIOME4_DWARF_GDD0 {
        ShrubForm::Prostrate
    } else if gdd0 < BIOME4_SHRUB_GDD0 {
        ShrubForm::Dwarf
    } else {
        ShrubForm::Shrub
    })
}

/// ★ THE SUMMER WARMTH INDEX (CAVM's SWI, after Young 1971: the sum of the monthly mean air temperatures above 0 °C), °C·month,
/// of a place of annual mean `t_mean_k` whose seasons stand `anomalies_k` about it in a year of `year_days` days: each season's
/// mean above 0 °C times its length in months (a season of another length than a month weighed by its own — the stated
/// generalisation for a body whose record holds seasons, not months).
#[must_use]
pub fn summer_warmth_index(t_mean_k: Gf, anomalies_k: &[Gf], year_days: Gf) -> Gf {
    if anomalies_k.is_empty() {
        return Gf::ZERO;
    }
    let months = year_days.to_f64() / anomalies_k.len() as f64 / MONTH_DAYS;
    let warm: f64 = anomalies_k
        .iter()
        .map(|a| at_least_zero(t_mean_k.to_f64() + a.to_f64() - 273.15))
        .sum();
    Gf::from_f64(warm * months)
}

/// ★ CAVM's UPPER SHRUB HEIGHT, m, at summer warmth `swi` (°C·month) where the years let a tree stand `tree_years` of the time
/// (the treeline's own share, nought above it): linear through [`CAVM_TOPS`], held at E's top past it, and rising to
/// [`CAVM_TREELINE_TOP_M`] with the trees' share (the treeline ecotone's shrubs, continuous into the forest's edge).
#[must_use]
pub fn cavm_top_m(swi: Gf, tree_years: Gf) -> Gf {
    let s = swi.to_f64();
    let base = if s <= CAVM_TOPS[0].0 {
        0.0
    } else {
        CAVM_TOPS
            .windows(2)
            .find(|w| s < w[1].0)
            .map_or(CAVM_TOPS[CAVM_TOPS.len() - 1].1, |w| {
                let t = (s - w[0].0) / (w[1].0 - w[0].0);
                w[0].1 + t * (w[1].1 - w[0].1)
            })
    };
    let k = tree_years.to_f64().clamp(0.0, 1.0);
    Gf::from_f64(base + k * at_least_zero(CAVM_TREELINE_TOP_M - base))
}

/// ★ THE WINTER'S SNOWPACK, mm of water, of a place of annual mean `t_mean_k` whose seasons stand `anomalies_k` about it and
/// bring `precip_mm_yr` shared by `rain_share`: the precipitation of a season under 0 °C lies as snow and the pack melts in the
/// first season above it — the largest pack over the year's cycle (the seasons' run of frost, round the year's turn).
#[must_use]
pub fn snowpack_mm(
    t_mean_k: Gf,
    anomalies_k: &[Gf],
    (precip_mm_yr, rain_share): (Gf, &[Gf]),
) -> Gf {
    let n = anomalies_k.len().min(rain_share.len());
    if n == 0 {
        return Gf::ZERO;
    }
    let frozen = |i: usize| t_mean_k.to_f64() + anomalies_k[i % n].to_f64() <= 273.15;
    if (0..n).all(frozen) {
        // (A year without a thaw: the pack never melts here — the year's whole fall a season's pile; a glacier's, not a shrub's.)
        return precip_mm_yr;
    }
    let start = (0..n).find(|&i| !frozen(i)).unwrap_or(0);
    let (mut pack, mut most) = (0.0f64, 0.0f64);
    for k in 1..=n {
        let i = (start + k) % n;
        if frozen(i) {
            pack += precip_mm_yr.to_f64() * rain_share[i].to_f64();
            if pack > most {
                most = pack;
            }
        } else {
            pack = 0.0;
        }
    }
    Gf::from_f64(most)
}

/// `x`, or nought where it is below (the comparison written: the fence's `f64::max` is undefined on ±0).
fn at_least_zero(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

/// The snowpack's depth, m, of `snow_mm` mm of water at [`SNOW_WATER_SHARE`].
#[must_use]
pub fn snow_depth_m(snow_mm: Gf) -> Gf {
    Gf::from_f64(snow_mm.to_f64() / 1000.0 / SNOW_WATER_SHARE)
}

/// Whether a season of a place of annual mean `t_mean_k` (its seasons `anomalies_k` about it) stands at or under 0 °C.
#[must_use]
pub fn freezes(t_mean_k: Gf, anomalies_k: &[Gf]) -> bool {
    anomalies_k
        .iter()
        .any(|a| t_mean_k.to_f64() + a.to_f64() <= 273.15)
}

/// ★ The páramo's shrubs' upper height, m, at the mean annual air `t_ann_c` (°C), linear through [`PARAMO_TOPS`] (nought under the
/// first bound's air — the superpáramo's barren top — and the last's past it).
#[must_use]
pub fn paramo_top_m(t_ann_c: Gf) -> Gf {
    let t = t_ann_c.to_f64();
    if t < PARAMO_TOPS[0].0 {
        return Gf::ZERO;
    }
    Gf::from_f64(PARAMO_TOPS.windows(2).find(|w| t < w[1].0).map_or(
        PARAMO_TOPS[PARAMO_TOPS.len() - 1].1,
        |w| {
            let k = (t - w[0].0) / (w[1].0 - w[0].0);
            w[0].1 + k * (w[1].1 - w[0].1)
        },
    ))
}

/// ★ THE SHRUBS OF A PLACE (ruling B321), its plants' climate `c`, annual mean `t_mean_k` and seasons `anomalies_k`, its year's
/// precipitation `precip_mm_yr` shared by `rain_share`, a year `year_days` long, the trees standing `tree_years` of the time:
/// - WHERE A SEASON FREEZES, BIOME4's tundra rule and CAVM's heights ([`shrub_form`], [`cavm_top_m`]), each shrub UNDER THE
///   SNOWPACK's depth ([`snow_depth_m`]: a shoot above the snow dies of frost drought in a frozen season — Hadley & Smith 1986,
///   Delapierre et al. 2024; the frozen-season test of B321);
/// - WHERE NONE FREEZES (no snow season: the tropical alpine), the páramo's zonation ([`paramo_top_m`]) rising to the treeline's 2 m
///   with the trees' share, under BIOME4's warmest-month bound for the tundra types — the form by the height (CAVM's low shrubs over
///   [`LOW_SHRUB_M`], dwarf over 5 cm, else prostrate).
///
/// Returns the form and the height; `None` where no shrub stands.
#[must_use]
pub fn shrubs_of(
    c: &PlantClimate,
    (t_mean_k, anomalies_k): (Gf, &[Gf]),
    (precip_mm_yr, rain_share): (Gf, &[Gf]),
    year_days: Gf,
    tree_years: Gf,
) -> Option<(ShrubForm, Gf)> {
    if freezes(t_mean_k, anomalies_k) {
        let snow = snowpack_mm(t_mean_k, anomalies_k, (precip_mm_yr, rain_share));
        let form = shrub_form(c, snow)?;
        let swi = summer_warmth_index(t_mean_k, anomalies_k, year_days);
        let h = cavm_top_m(swi, tree_years).lesser(snow_depth_m(snow));
        return (h > Gf::ZERO).then_some((form, h));
    }
    if c.gdd0.to_f64() < BIOME4_GDD0_MIN || c.tw_c.to_f64() >= BIOME4_TW_MAX_C {
        return None;
    }
    let base = paramo_top_m(Gf::from_f64(t_mean_k.to_f64() - 273.15));
    if base <= Gf::ZERO {
        return None;
    }
    let k = tree_years.greater(Gf::ZERO).lesser(Gf::ONE);
    let h = base + k * (Gf::from_f64(CAVM_TREELINE_TOP_M) - base).greater(Gf::ZERO);
    let form = if h.to_f64() >= LOW_SHRUB_M {
        ShrubForm::Shrub
    } else if h.to_f64() >= 0.05 {
        ShrubForm::Dwarf
    } else {
        ShrubForm::Prostrate
    };
    Some((form, h))
}

/// ★ A SHRUB'S HEIGHT where a season freezes, m: CAVM's upper height at the place's summer warmth and tree share ([`cavm_top_m`])
/// under the winter's snowpack's depth (rulings B319 Q2, B321).
#[must_use]
pub fn shrub_height_m(swi: Gf, tree_years: Gf, snow_mm: Gf) -> Gf {
    cavm_top_m(swi, tree_years).lesser(snow_depth_m(snow_mm))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn climate(gdd0: f64, tw: f64) -> PlantClimate {
        PlantClimate {
            tc_c: Gf::from_f64(-10.0),
            tw_c: Gf::from_f64(tw),
            gdd0: Gf::from_f64(gdd0),
            gdd5: Gf::from_f64(gdd0 / 2.0),
            trees: false,
        }
    }

    #[test]
    fn biome4_names_the_forms() {
        let snow = Gf::from_f64(100.0);
        assert_eq!(shrub_form(&climate(30.0, 5.0), snow), None);
        assert_eq!(
            shrub_form(&climate(120.0, 5.0), snow),
            Some(ShrubForm::Prostrate)
        );
        assert_eq!(
            shrub_form(&climate(300.0, 8.0), snow),
            Some(ShrubForm::Dwarf)
        );
        assert_eq!(
            shrub_form(&climate(900.0, 12.0), snow),
            Some(ShrubForm::Shrub)
        );
        // Too warm a summer, too little snow: no tundra shrub.
        assert_eq!(shrub_form(&climate(900.0, 16.0), snow), None);
        assert_eq!(shrub_form(&climate(900.0, 12.0), Gf::from_f64(10.0)), None);
    }

    #[test]
    fn the_swi_sums_the_warm_seasons() {
        let a: Vec<Gf> = [-10.5, -5.5, 1.5, 6.5]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        // Mean 275.65 K: seasons −8, −3, +4, +9 °C, a quarter-year (3 months) each.
        let swi = summer_warmth_index(Gf::from_f64(275.65), &a, Gf::from_f64(365.25)).to_f64();
        assert!((swi - 39.0).abs() < 1e-6, "{swi}");
        assert_eq!(
            summer_warmth_index(Gf::from_f64(270.0), &[], Gf::from_f64(365.25)),
            Gf::ZERO
        );
    }

    #[test]
    fn the_shrubs_follow_their_branch() {
        let even: Vec<Gf> = vec![Gf::from_f64(0.25); 4];
        let year = Gf::from_f64(365.25);
        // Two frozen seasons (−1, −0.5 °C) and thin snow (60 mm): BIOME4's shrub tundra, under 0.22 m of snow.
        let cold: Vec<Gf> = [-6.0, -5.5, 6.0, 5.5]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        let shares: Vec<Gf> = [0.06, 0.04, 0.45, 0.45]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        let (form, h) = shrubs_of(
            &climate(900.0, 9.0),
            (Gf::from_f64(278.15), &cold),
            (Gf::from_f64(600.0), &shares),
            year,
            Gf::ZERO,
        )
        .expect("shrubs");
        assert_eq!(form, ShrubForm::Shrub);
        assert!(
            (h.to_f64() - 0.06 / SNOW_WATER_SHARE).abs() < 1e-9,
            "{}",
            h.to_f64()
        );
        // No season freezes (a tropical alpine plateau, 4.6 °C): the páramo's scattered shrubs, 0.6 m.
        let mild: Vec<Gf> = [-4.0, -1.0, 2.5, 2.5]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        let (form, h) = shrubs_of(
            &climate(1800.0, 7.1),
            (Gf::from_f64(277.75), &mild),
            (Gf::from_f64(700.0), &even),
            year,
            Gf::ZERO,
        )
        .expect("páramo");
        assert_eq!(form, ShrubForm::Shrub);
        assert!(
            (h.to_f64() - (0.30 + (4.6 - 3.0) / 3.0 * 0.70)).abs() < 1e-9,
            "{}",
            h.to_f64()
        );
        // Its treeline's shrubs rise to 2 m with the trees' share; under 0 °C the páramo is bare; a warm summer none.
        let (_, h) = shrubs_of(
            &climate(1800.0, 7.1),
            (Gf::from_f64(277.75), &mild),
            (Gf::from_f64(700.0), &even),
            year,
            Gf::ONE,
        )
        .expect("treeline");
        assert!((h.to_f64() - 2.0).abs() < 1e-9);
        assert_eq!(paramo_top_m(Gf::from_f64(-1.0)), Gf::ZERO);
        assert!((paramo_top_m(Gf::from_f64(1.5)).to_f64() - 0.175).abs() < 1e-9);
        assert!((paramo_top_m(Gf::from_f64(12.0)).to_f64() - 2.0).abs() < 1e-9);
        assert!(
            shrubs_of(
                &climate(1800.0, 16.0),
                (Gf::from_f64(285.15), &mild),
                (Gf::from_f64(700.0), &even),
                year,
                Gf::ZERO
            )
            .is_none()
        );
        // A barely-warm páramo: dwarf shrubs (CAVM's form under 0.4 m).
        let (form, _) = shrubs_of(
            &climate(400.0, 4.0),
            (
                Gf::from_f64(274.65),
                &mild
                    .iter()
                    .map(|a| *a * Gf::from_f64(0.2))
                    .collect::<Vec<_>>(),
            ),
            (Gf::from_f64(700.0), &even),
            year,
            Gf::ZERO,
        )
        .expect("dwarf");
        assert_eq!(form, ShrubForm::Dwarf);
        assert!(freezes(Gf::from_f64(278.15), &cold) && !freezes(Gf::from_f64(277.75), &mild));
    }

    #[test]
    fn cavm_runs_through_its_classes() {
        let top = |s: f64, k: f64| cavm_top_m(Gf::from_f64(s), Gf::from_f64(k)).to_f64();
        assert_eq!(top(3.0, 0.0), 0.0);
        assert!((top(9.0, 0.0) - 0.05).abs() < 1e-9);
        assert!((top(16.0, 0.0) - 0.275).abs() < 1e-9);
        assert!((top(40.0, 0.0) - 0.80).abs() < 1e-9);
        // At the treeline the shrubs rise with the trees' share to 2 m.
        assert!((top(40.0, 1.0) - 2.0).abs() < 1e-9);
        assert!((top(40.0, 0.5) - 1.4).abs() < 1e-9);
    }

    #[test]
    fn the_snow_piles_through_the_frost() {
        let a: Vec<Gf> = [-10.5, -5.5, 1.5, 6.5]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        let shares: Vec<Gf> = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        let swe = snowpack_mm(Gf::from_f64(275.65), &a, (Gf::from_f64(600.0), &shares)).to_f64();
        assert!((swe - 400.0).abs() < 1e-6, "{swe}");
        // The shrub: CAVM's E top 0.8 m against 1.48 m of snow (400 mm at 27 %): the class's top.
        let h = shrub_height_m(Gf::from_f64(39.0), Gf::ZERO, Gf::from_f64(swe)).to_f64();
        assert!(
            (h - 0.4 / SNOW_WATER_SHARE).abs() < 1e-9 || (h - 0.8).abs() < 1e-9,
            "{h}"
        );
        // A frost round the year's turn joins its two ends.
        let wrap: Vec<Gf> = [-6.0, 4.0, 4.0, -6.0]
            .iter()
            .map(|x| Gf::from_f64(*x))
            .collect();
        let even: Vec<Gf> = vec![Gf::from_f64(0.25); 4];
        let swe = snowpack_mm(Gf::from_f64(273.15), &wrap, (Gf::from_f64(400.0), &even)).to_f64();
        assert!((swe - 200.0).abs() < 1e-6, "{swe}");
        // No frost, no snow; no thaw, the year's whole fall.
        let warm: Vec<Gf> = vec![Gf::from_f64(5.0); 4];
        assert_eq!(
            snowpack_mm(Gf::from_f64(280.0), &warm, (Gf::from_f64(400.0), &even)),
            Gf::ZERO
        );
        assert_eq!(
            snowpack_mm(Gf::from_f64(250.0), &warm, (Gf::from_f64(400.0), &even)),
            Gf::from_f64(400.0)
        );
        assert_eq!(
            snowpack_mm(Gf::from_f64(250.0), &[], (Gf::from_f64(400.0), &even)),
            Gf::ZERO
        );
    }
}
