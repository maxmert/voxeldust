//! ★ THE FOREST BY LAW — THE STAND (Step 3b's T0, rulings B285/B286; the design `docs/investigation/2026-11-25/
//! forest_by_law_design.md` revision 2.1; its sources `forest_sources.md` §1–§8). A BENCH LAW: nothing draws it yet, nothing
//! crosses; one function of what both hosts hold (the node's row, its cover, the climate record's seasons), under the float
//! fence ([`Gf`]), so the shard and every client compute the same stand (SL10).
//!
//! **THE STAND OF A CONIFER NODE** — a natural OLD-GROWTH stand (B286 item 1; no disturbance law yet, a named interim):
//! 1. **The canopy's height** by Klein, Randin & Körner 2015's mean on the year's `P − PET` (their eqn 7, mm/yr; the fit's own
//!    domain ±2 000 mm, past it the law is silent and the stand reads the domain's edge — counted, never hidden). Their PET is
//!    Hargreaves', ours the chain's Priestley–Taylor (a named difference, benched).
//! 2. **The canopy tree's stem** by LPJ-GUESS 3.0's `H = 40·D^0.67` (D in m), **its crown** by Jucker et al. 2017's
//!    Appendix S4 row for the stand's zone inverted, `CD = (D/α)^(1/β)/H` (D cm).
//! 3. **The canopy's count** by EVERY crown tiling the cover law's share (the Boolean union of the canopy's and the trees'
//!    beneath, each its own Jucker crown): `N_c = −ln(1 − c) / (A_c + Σ s_i·A_i)` with `s_i` the steady curve's shares under
//!    one canopy tree (the crowns' own gaps a named interim: dense conifer crowns, the crown cover the green share).
//! 4. **The trees beneath** by the steady old-growth curve `n(D) = N_c·k·e^(k·(D_c − D))` under the upper layer's least stem
//!    `D_c` (the tree of ⅔ the top height on the Korf curve, Norway's λ 20, C 2.5, through 1.3 m at D = 0 and the canopy tree);
//!    `k = m/g` from Fraver et al. 2008's boreal *Picea abies* (0.60 %/yr, 0.111 cm/yr: k 0.054/cm, q 1.31 a 5 cm class) — a
//!    NAMED calibration.
//! 5. **The snags** by Fraver's mortality × standing share × standing time: 6.8 % of the live stems.
//! 6. **The mix** (B288): every species whose LPJ-GUESS 3.0 `europe.ins` limits the node's plants' climate (the coldest and
//!    warmest season, GDD5) and its water pass (the growing season's soil water share read as BIOME1's α — a named difference:
//!    LPJ-GUESS's upper-layer share) takes a share by Horn's replacement chain on LPJ-GUESS's establishment under the floor's
//!    light and its mean life ([`mix`]); each tree draws its kind on the shares; spruce, fir, pine and beech.
//! 7. **Reineke's density** as a READING (`SDI = Σ N·(D/25.4)^1.605` over the classes against spruce's 1 461, Vacchiano et al.
//!    2013), never a target.
//!
//! **Example.** A conifer node with 700 mm of `P − PET`, a green share 0.8, a boreal zone: the canopy ~25 m, its stem ~51 cm,
//! its crown ~8.8 m; ~210 canopy trees a hectare, ~650 stems ≥ 5 cm beneath them; Reineke's reading about half the maximum.

use crate::artifact::Row;
use crate::gf::Gf;
use crate::substance::{PlantClimate, pet_ratio, rain_mm_yr};

/// The fit's domain of Klein et al. 2015's `P − PET`, mm/yr (their Fig. 1a).
pub const KLEIN_DOMAIN_MM: f64 = 2_000.0;
/// Klein et al. 2015's eqn 7 (the mean canopy height, m, on `x = P − PET` mm/yr): `a4·x⁴ + a3·x³ − a2·x² + a1·x + a0` (the
/// printed operator before `x²` read as a minus: the plotted mean).
pub const KLEIN_MEAN: [f64; 5] = [20.1, 6.5e-3, -1.3e-6, 7.2e-10, 5.8e-14];
/// LPJ-GUESS 3.0's `k_allom2` (m) and `k_allom3`: `H = k2·D^k3`, D in metres.
pub const LPJ_K_ALLOM2_M: f64 = 40.0;
pub const LPJ_K_ALLOM3: f64 = 0.67;
/// The Korf curve's Norway set (Schmidt et al. 2018, the Norwegian NFI): λ cm, C.
pub const KORF_LAMBDA_CM: f64 = 20.0;
pub const KORF_C: f64 = 2.5;
/// Breast height, m.
pub const BREAST_M: f64 = 1.3;
/// The upper layer's least height, a share of the top height (IUFRO's height thirds; [M], read before the build).
pub const UPPER_LAYER_SHARE: f64 = 2.0 / 3.0;
/// Fraver et al. 2008's boreal old growth: mortality a year and the stem's growth, cm a year (≥ 10 cm stems).
pub const FRAVER_MORTALITY_YR: f64 = 0.006;
pub const FRAVER_GROWTH_CM_YR: f64 = 0.111;
/// Fraver et al. 2008's snags: the share of the dead that stands, and the standing time, years (51 snags / 1.9 a year).
pub const FRAVER_STANDING_SHARE: f64 = 0.42;
pub const FRAVER_STANDING_YR: f64 = 51.0 / 1.9;
/// ★ The tropical savanna woodlands' mortality a year (Salimo et al. 2025) and diameter growth, cm a year (Libanda 2021): see
/// [`Zone::demography`].
pub const TROPICAL_WOODLAND_MORTALITY_YR: f64 = 0.020;
pub const TROPICAL_WOODLAND_GROWTH_CM_YR: f64 = 0.17;
/// The least stem counted, cm.
pub const LEAST_STEM_CM: f64 = 5.0;
/// Reineke's exponent and his reference stem, cm; Norway spruce's maximum (Vacchiano et al. 2013), stems/ha.
pub const REINEKE_EXP: f64 = 1.605;
pub const REINEKE_REF_CM: f64 = 25.4;
pub const SPRUCE_SDI_MAX: f64 = 1_461.0;

/// The zones of Jucker et al. 2017's Appendix S4 the trees read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zone {
    /// Palearctic boreal gymnosperms: α 1.430, β 0.649.
    Boreal,
    /// Palearctic temperate coniferous: α 0.974, β 0.748.
    Temperate,
    /// Palearctic temperate mixed angiosperms (beech): α 0.694, β 0.730.
    Broadleaf,
    /// ★ Tropical forests' angiosperms (T4, B305): Jucker's Table S4 Indo-Malaya row, α 0.486, β 0.802 — a NAMED calibration
    /// (a body has no Earth realm; the middle of the four tropical rows' crowns: at D 50 cm and 30.2 m 10.7 m against the
    /// Neotropic's 9.7 and the Afrotropic's 10.9).
    Tropical,
    /// ★ THE SHRUBS above the treeline (ruling B319): no stem allometry — each shrub's crown is its stand's
    /// ([`shrub_stand`], LPJ-GUESS's largest crown area), never Jucker's.
    Shrub,
}

impl Zone {
    /// Jucker's `(α, β)` for the zone.
    #[must_use]
    pub fn jucker(self) -> (f64, f64) {
        match self {
            Zone::Boreal => (1.430, 0.649),
            Zone::Temperate => (0.974, 0.748),
            Zone::Broadleaf => (0.694, 0.730),
            Zone::Tropical => (0.486, 0.802),
            // (Never read: a shrub's crown is its stand's.)
            Zone::Shrub => (1.430, 0.649),
        }
    }

    /// Whether the zone's trees are broad-leaved.
    #[must_use]
    pub fn broad_leaved(self) -> bool {
        matches!(self, Zone::Broadleaf | Zone::Tropical)
    }

    /// ★ THE ZONE'S STEADY DEMOGRAPHY (B307): its stems' mortality a year and diameter growth, cm a year — the steady curve's
    /// `k = m/g` beneath the canopy. The boreal, temperate and broad-leaved zones Fraver et al. 2008's boreal *Picea abies*
    /// (0.60 %/yr, 0.111 cm/yr: k 0.054/cm, a named calibration as before); ★ the tropical zone the savanna woodlands' (the
    /// home planet's tropics: open, dry — the constant-k form best supported where growth hardly changes with size, Muller-Landau
    /// et al. 2006): mortality 2.0 %/yr (Salimo et al. 2025, Niassa miombo, medium–high fire frequency, stems ≥ 5 cm [S]) and
    /// growth 0.17 cm/yr (Libanda 2021, 38 276 stems in 223 southern African woodland plots [S]) — k 0.118/cm, NAMED
    /// calibrations (`forest_sources.md` §11). A closed wet tropical forest's Weibull form (growth rising with size, ML 2006's
    /// D3) is a named gap: this body has none.
    #[must_use]
    pub fn demography(self) -> (f64, f64) {
        match self {
            Zone::Boreal | Zone::Temperate | Zone::Broadleaf | Zone::Shrub => {
                (FRAVER_MORTALITY_YR, FRAVER_GROWTH_CM_YR)
            }
            Zone::Tropical => (
                TROPICAL_WOODLAND_MORTALITY_YR,
                TROPICAL_WOODLAND_GROWTH_CM_YR,
            ),
        }
    }

    /// The steady curve's `k = m/g`, per cm.
    #[must_use]
    pub fn k_per_cm(self) -> Gf {
        let (m, g) = self.demography();
        Gf::from_f64(m / g)
    }
}

/// The trees the packs draw, by LPJ-GUESS 3.0's `europe.ins` species and (T4) `global.ins`' tropical tree types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Species {
    /// *Picea abies* (shade-tolerant, boreal), drawn by the packs' firs.
    Spruce,
    /// *Abies alba* (shade-tolerant, temperate).
    Fir,
    /// *Pinus sylvestris* (intermediate, boreal).
    Pine,
    /// *Fagus sylvatica* (shade-tolerant, temperate).
    Beech,
    /// *Quercus ilex*, the holm oak (intermediate, warm-temperate evergreen; ruling B289).
    HolmOak,
    /// ★ LPJ-GUESS's TrBE, the tropical broad-leaved evergreen tree (shade-tolerant: the closed forest; T4, B305).
    TropicalEvergreen,
    /// ★ LPJ-GUESS's TrIBE, the tropical shade-INTOLERANT broad-leaved evergreen tree (the gaps' and the pioneers'; T4, B305).
    TropicalPioneer,
    /// ★ THE EVERGREEN SHRUB above the treeline (ruling B319; LPJ-GUESS's arctic evergreen shrub types, Zhang et al. 2013 Table
    /// S2): the drained ground's, drawn by the Mountain pack's dwarf pines (*Pinus mugo*'s krummholz).
    DwarfPine,
    /// ★ THE SUMMERGREEN SHRUB above the treeline (B319; LPJ-GUESS's arctic summergreen shrub types): the wet ground's, drawn by
    /// the Meadow pack's grey willows.
    Willow,
}

/// A species' laws (`europe.ins` 3.0, `forest_sources.md` §8.3, §9): its establishment limits — the coldest season's air °C
/// (least and most), the warmest's least, GDD5's least, the drought word (the least water share it establishes at; LOWER is more
/// tolerant) —, its zone, its shade group's establishment (`est_max` saplings m⁻² yr⁻¹, `α_r`, the floor's least light
/// `parff_min` MJ m⁻² d⁻¹) and its longevity, years.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub tc_min: f64,
    pub tc_max: f64,
    pub tw_min: f64,
    pub gdd5_min: f64,
    pub drought: f64,
    pub zone: Zone,
    pub est_max: f64,
    pub alpha_r: f64,
    pub parff_min_mj: f64,
    pub longevity_yr: f64,
}

/// The shade groups (LPJ-GUESS 3.0 [S]): tolerant, intermediate, and (`global.ins` [S], T4) intolerant.
const TOLERANT: (f64, f64, f64) = (0.05, 3.0, 0.35);
const INTERMEDIATE: (f64, f64, f64) = (0.15, 7.0, 2.0);
const INTOLERANT: (f64, f64, f64) = (0.2, 10.0, 2.5);

/// The species' laws, in the old-growth order (the shade-tolerant first).
///
/// ★ THE TROPICAL TREES (T4, B305; `forest_sources.md` §10): LPJ-GUESS's `global.ins` (the EC-Earth branch's copy, its tropical
/// values equal to Smith et al. 2014's Tables B1–B2 [S]) — the `tropical` group's one climate gate, the coldest month at least
/// 15.5 °C (`tcmin_est`; no warmest-month, GDD5 or upper limit), the shade groups' establishment, the longevities (TrBE 500,
/// TrIBE 200 years); no drought gate (`global.ins` sets `ifdroughtlimitedestab 0` and `drought_tolerance` 0.0001: where the
/// tropical trees stand is the cover law's own water). TrBR, the raingreen tree, is a NAMED GAP: its drought is its phenology
/// (the leaves dropped below 35 % of the water demand), which the mix cannot read — with TrIBE's shade group and 400 years it
/// would take every intolerant share. Their stems read the same LPJ allometry (`europe.ins`' `k_allom2` 40 — at 35 m 82 cm
/// against Feldpausch et al. 2012's pantropical 70 cm; `global.ins`' 60 would give 45 cm), their crowns [`Zone::Tropical`].
pub const SPECIES: [(Species, Limits); 7] = [
    (
        Species::Spruce,
        Limits {
            tc_min: -30.0,
            tc_max: -1.5,
            tw_min: 5.0,
            gdd5_min: 600.0,
            drought: 0.43,
            zone: Zone::Boreal,
            est_max: TOLERANT.0,
            alpha_r: TOLERANT.1,
            parff_min_mj: TOLERANT.2,
            longevity_yr: 500.0,
        },
    ),
    (
        Species::Fir,
        Limits {
            tc_min: -2.0,
            tc_max: 2.0,
            tw_min: f64::NEG_INFINITY,
            gdd5_min: 1_600.0,
            drought: 0.35,
            zone: Zone::Temperate,
            est_max: TOLERANT.0,
            alpha_r: TOLERANT.1,
            parff_min_mj: TOLERANT.2,
            longevity_yr: 350.0,
        },
    ),
    (
        Species::Pine,
        Limits {
            tc_min: -30.0,
            tc_max: -1.0,
            tw_min: 5.0,
            gdd5_min: 500.0,
            drought: 0.25,
            zone: Zone::Boreal,
            est_max: INTERMEDIATE.0,
            alpha_r: INTERMEDIATE.1,
            parff_min_mj: INTERMEDIATE.2,
            longevity_yr: 350.0,
        },
    ),
    (
        Species::Beech,
        Limits {
            tc_min: -3.5,
            tc_max: 6.0,
            tw_min: 5.0,
            gdd5_min: 1_500.0,
            drought: 0.30,
            zone: Zone::Broadleaf,
            est_max: TOLERANT.0,
            alpha_r: TOLERANT.1,
            parff_min_mj: TOLERANT.2,
            longevity_yr: 500.0,
        },
    ),
    (
        Species::HolmOak,
        Limits {
            tc_min: 3.0,
            tc_max: 7.0,
            tw_min: 5.0,
            gdd5_min: 1_800.0,
            drought: 0.10,
            zone: Zone::Broadleaf,
            est_max: INTERMEDIATE.0,
            alpha_r: INTERMEDIATE.1,
            parff_min_mj: INTERMEDIATE.2,
            longevity_yr: 350.0,
        },
    ),
    (
        Species::TropicalEvergreen,
        Limits {
            tc_min: 15.5,
            tc_max: f64::INFINITY,
            tw_min: f64::NEG_INFINITY,
            gdd5_min: 0.0,
            drought: 0.0,
            zone: Zone::Tropical,
            est_max: TOLERANT.0,
            alpha_r: TOLERANT.1,
            parff_min_mj: TOLERANT.2,
            longevity_yr: 500.0,
        },
    ),
    (
        Species::TropicalPioneer,
        Limits {
            tc_min: 15.5,
            tc_max: f64::INFINITY,
            tw_min: f64::NEG_INFINITY,
            gdd5_min: 0.0,
            drought: 0.0,
            zone: Zone::Tropical,
            est_max: INTOLERANT.0,
            alpha_r: INTOLERANT.1,
            parff_min_mj: INTOLERANT.2,
            longevity_yr: 200.0,
        },
    ),
];

/// ★ THE SHRUBS' LAWS (ruling B319; Zhang et al. 2013, ERL 8:034023, Tables S2a/b — LPJ-GUESS's arctic types after Wolf et al.
/// 2008 and Miller & Smith 2012 [S]): the coldest month the shrubs survive (−32.5 °C), the low shrubs' least GDD5 to establish
/// (100), the low shrubs' least floor light (1 000 kJ m⁻² d⁻¹ = 1.0 MJ; the tall ones' 2.0); the rest NOT READ at source and never
/// read — the shrubs never enter the trees' mix ([`mix`] reads [`SPECIES`] alone): their stand is [`shrub_stand`]'s.
pub const SHRUB_LIMITS: Limits = Limits {
    tc_min: -32.5,
    tc_max: f64::NAN,
    tw_min: f64::NAN,
    gdd5_min: 100.0,
    drought: f64::NAN,
    zone: Zone::Shrub,
    est_max: f64::NAN,
    alpha_r: f64::NAN,
    parff_min_mj: 1.0,
    longevity_yr: f64::NAN,
};

/// The laws of a species.
#[must_use]
pub fn limits(species: Species) -> Limits {
    if matches!(species, Species::DwarfPine | Species::Willow) {
        return SHRUB_LIMITS;
    }
    SPECIES
        .iter()
        .find(|(s, _)| *s == species)
        .map_or(SPECIES[0].1, |&(_, l)| l)
}

/// BIOME1's kept-type bits of the trees (the cover law's `kept_types` mask, `PLANT_TYPE_COUNT`'s order): the warm-temperate
/// evergreen tree, the temperate summergreen tree, the cool-temperate conifer, the boreal evergreen conifer, the boreal
/// summergreen tree.
pub const WARM_TEMPERATE_EVERGREEN_BIT: u16 = 1 << 2;
pub const TEMPERATE_SUMMERGREEN_BIT: u16 = 1 << 3;
pub const COOL_TEMPERATE_CONIFER_BIT: u16 = 1 << 4;
pub const BOREAL_EVERGREEN_BIT: u16 = 1 << 5;
pub const BOREAL_SUMMERGREEN_BIT: u16 = 1 << 6;

/// The most kinds a stand mixes.
pub const MIX_MAX: usize = 4;

/// ★ THE STAND'S MIX (rulings B286/B288; `forest_sources.md` §9): every species whose LPJ-GUESS limits the node's plants' climate
/// and water share pass takes a share by Horn's replacement chain on LPJ-GUESS's own laws — its saplings a year under the floor's
/// light share `floor` (`est_max·e^(α_r·(1 − 1/F))`, nought where the floor's light `floor·par_mj` is under its `parff_min`) times
/// its mean life (`0.469·L`, LPJ-GUESS's background survival `1000^(−(a/L)³)`): `π_j = R_j·τ_j / Σ R_k·τ_k`. Where the shade
/// gates every passing species out, the gate is left (a stand's gaps hold the light the mean floor lacks: a named interim).
/// Where no species passes (Europe's limits, the planet's own climate), the cover law's own kept BIOME1 types — the boreal
/// evergreen and summergreen trees drawn as spruce (the larch a NAMED GAP), the cool-temperate conifer as fir, the temperate
/// summergreen tree as beech, the warm-temperate evergreen tree as holm oak (B289). Empty only with no tree type kept (the
/// tropical types: the jungle pack's, owed).
#[must_use]
pub fn mix(
    climate: &PlantClimate,
    water_share: Gf,
    kept: u16,
    (floor, par_mj): (Gf, Gf),
) -> Vec<(Species, Gf)> {
    let (tc, tw, gdd5, w) = (
        climate.tc_c.to_f64(),
        climate.tw_c.to_f64(),
        climate.gdd5.to_f64(),
        water_share.to_f64(),
    );
    let passing: Vec<(Species, Limits)> = SPECIES
        .iter()
        .filter(|(_, l)| {
            (tc >= l.tc_min)
                & (tc <= l.tc_max)
                & (tw >= l.tw_min)
                & (gdd5 >= l.gdd5_min)
                & (w >= l.drought)
        })
        .copied()
        .collect();
    let passing = if passing.is_empty() {
        let mut fallback = Vec::new();
        if kept & (BOREAL_EVERGREEN_BIT | BOREAL_SUMMERGREEN_BIT) != 0 {
            fallback.push(Species::Spruce);
        }
        if kept & COOL_TEMPERATE_CONIFER_BIT != 0 {
            fallback.push(Species::Fir);
        }
        if kept & TEMPERATE_SUMMERGREEN_BIT != 0 {
            fallback.push(Species::Beech);
        }
        if kept & WARM_TEMPERATE_EVERGREEN_BIT != 0 {
            fallback.push(Species::HolmOak);
        }
        fallback.into_iter().map(|s| (s, limits(s))).collect()
    } else {
        passing
    };
    let f = floor.greater(Gf::from_f64(1e-3)).lesser(Gf::ONE);
    let weight = |l: &Limits, gate: bool| {
        if gate && (f * par_mj) < Gf::from_f64(l.parff_min_mj) {
            return Gf::ZERO;
        }
        let r = Gf::from_f64(l.est_max) * (Gf::from_f64(l.alpha_r) * (Gf::ONE - Gf::ONE / f)).exp();
        r * Gf::from_f64(0.469 * l.longevity_yr)
    };
    let gated: Vec<Gf> = passing.iter().map(|(_, l)| weight(l, true)).collect();
    let weights: Vec<Gf> = if gated.iter().all(|w| *w <= Gf::ZERO) {
        passing.iter().map(|(_, l)| weight(l, false)).collect()
    } else {
        gated
    };
    let total = weights.iter().fold(Gf::ZERO, |a, w| a + *w);
    if total <= Gf::ZERO {
        return Vec::new();
    }
    // The stand keeps its MIX_MAX strongest kinds, their shares renormalised (the rest a few saplings no view tells apart).
    let mut ranked: Vec<(Species, Gf)> = passing
        .iter()
        .zip(&weights)
        .filter(|(_, w)| **w > Gf::ZERO)
        .map(|((s, _), w)| (*s, *w / total))
        .collect();
    ranked.sort_by(|a, b| b.1.to_f64().total_cmp(&a.1.to_f64()).then(a.0.cmp(&b.0)));
    ranked.truncate(MIX_MAX);
    let kept_total = ranked.iter().fold(Gf::ZERO, |a, x| a + x.1);
    ranked
        .into_iter()
        .map(|(s, w)| (s, w / kept_total))
        .collect()
}

/// ★ KLEIN'S MEAN CANOPY HEIGHT, m, on the year's `P − PET` (mm/yr), the domain's edge past it; and whether it stood outside.
#[must_use]
pub fn top_height_m(p_minus_pet_mm: Gf) -> (Gf, bool) {
    let d = Gf::from_f64(KLEIN_DOMAIN_MM);
    let outside = p_minus_pet_mm.abs() > d;
    let x = p_minus_pet_mm.clamp(-d, d);
    let [a0, a1, a2, a3, a4] = KLEIN_MEAN.map(Gf::from_f64);
    let h = a0 + x * (a1 + x * (a2 + x * (a3 + x * a4)));
    (h, outside)
}

/// The stem, cm, of a tree `h_m` tall by LPJ-GUESS's allometry.
#[must_use]
pub fn stem_cm(h_m: Gf) -> Gf {
    (h_m / Gf::from_f64(LPJ_K_ALLOM2_M)).powf(Gf::ONE / Gf::from_f64(LPJ_K_ALLOM3))
        * Gf::from_i64(100)
}

/// The crown's diameter, m, of a tree `h_m` tall with a stem of `d_cm` by Jucker's zone row.
#[must_use]
pub fn crown_m(h_m: Gf, d_cm: Gf, zone: Zone) -> Gf {
    let (a, b) = zone.jucker();
    (d_cm / Gf::from_f64(a)).powf(Gf::ONE / Gf::from_f64(b)) / h_m
}

/// The Korf curve through 1.3 m at D = 0 and the canopy tree `(d_top_cm, h_top_m)`: its `(A, B)`.
#[must_use]
pub fn korf(d_top_cm: Gf, h_top_m: Gf) -> (Gf, Gf) {
    let (lam, c) = (Gf::from_f64(KORF_LAMBDA_CM), Gf::from_f64(KORF_C));
    let b = (h_top_m / Gf::from_f64(BREAST_M)).ln() / (lam.powf(-c) - (d_top_cm + lam).powf(-c));
    (Gf::from_f64(BREAST_M).ln() + b * lam.powf(-c), b)
}

/// The height, m, of a stem `d_cm` on the Korf curve `(a, b)`.
#[must_use]
pub fn korf_height_m((a, b): (Gf, Gf), d_cm: Gf) -> Gf {
    let (lam, c) = (Gf::from_f64(KORF_LAMBDA_CM), Gf::from_f64(KORF_C));
    (a - b * (d_cm + lam).powf(-c)).exp()
}

/// The stem, cm, of a tree `h_m` tall on the Korf curve `(a, b)` (the curve's inverse).
#[must_use]
pub fn korf_stem_cm((a, b): (Gf, Gf), h_m: Gf) -> Gf {
    let (lam, c) = (Gf::from_f64(KORF_LAMBDA_CM), Gf::from_f64(KORF_C));
    ((a - h_m.ln()) / b).powf(-Gf::ONE / c) - lam
}

/// ★ AN OLD-GROWTH STAND (per hectare).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stand {
    /// The largest share's species (the stand's structure reads its zone).
    pub species: Species,
    pub zone: Zone,
    /// The stand's mix: its species and their shares (`count` of them).
    pub mix: [(Species, Gf); MIX_MAX],
    pub count: usize,
    /// The cover law's share the canopy closes.
    pub cover: Gf,
    /// The canopy's height, m, and whether `P − PET` stood outside Klein's domain.
    pub top_m: Gf,
    pub outside: bool,
    /// The canopy tree's stem, cm, and crown, m.
    pub top_stem_cm: Gf,
    pub crown_m: Gf,
    /// The canopy trees a hectare.
    pub canopy_ha: Gf,
    /// The upper layer's least stem, cm.
    pub upper_stem_cm: Gf,
    /// The live stems ≥ 5 cm a hectare (the canopy and beneath), their basal area m²/ha, and Reineke's summed index.
    pub stems_ha: Gf,
    pub basal_m2_ha: Gf,
    pub sdi: Gf,
    /// The standing dead a hectare.
    pub snags_ha: Gf,
}

impl Stand {
    /// Reineke's reading: the stand's summed index over spruce's maximum.
    #[must_use]
    pub fn relative_density(&self) -> Gf {
        self.sdi / Gf::from_f64(SPRUCE_SDI_MAX)
    }
}

/// The year's `P − PET`, mm, of a row (`None` with no rain).
#[must_use]
pub fn p_minus_pet_mm(row: Row) -> Option<Gf> {
    let p = rain_mm_yr(row);
    pet_ratio(row).map(|r| p - r * p)
}

/// ★ THE STAND of a forest node whose cover share is `cover`, plants' climate `climate` and BIOME1's kept types `kept`, water
/// share `water_share` (BIOME1's α), year's `P − PET` `p_minus_pet_mm` and growing season's daily sunlight `par_mj` (MJ m⁻² d⁻¹ of
/// PAR over the canopy): its mix ([`mix`] under the floor's light share `1 − cover`), its structure by the largest share's zone;
/// `None` where no tree type is kept or the share is nought.
#[must_use]
pub fn stand(
    cover: Gf,
    (climate, kept): (&PlantClimate, u16),
    water_share: Gf,
    (p_minus_pet_mm, par_mj): (Gf, Gf),
) -> Option<Stand> {
    if cover <= Gf::ZERO {
        return None;
    }
    let shares = mix(climate, water_share, kept, (Gf::ONE - cover, par_mj));
    let &(species, _) = shares
        .iter()
        .max_by(|a, b| a.1.to_f64().total_cmp(&b.1.to_f64()))?;
    let zone = limits(species).zone;
    let mut mixed = [(species, Gf::ZERO); MIX_MAX];
    for (slot, &m) in mixed.iter_mut().zip(&shares) {
        *slot = m;
    }
    let (top_m, outside) = top_height_m(p_minus_pet_mm);
    if top_m <= Gf::from_f64(BREAST_M) {
        return None;
    }
    let top_stem_cm = stem_cm(top_m);
    let crown = crown_m(top_m, top_stem_cm, zone);
    // Each tree's crown is its own species' (Jucker's zone row): the stand's mean crown area at a size is the mix's.
    let mean_crown_area = |h: Gf, d: Gf| {
        shares.iter().fold(Gf::ZERO, |a, &(s, w)| {
            let cd = crown_m(h, d, limits(s).zone);
            a + w * Gf::from_f64(std::f64::consts::PI) * cd * cd / Gf::from_i64(4)
        })
    };
    let pi = Gf::from_f64(std::f64::consts::PI);
    let c = cover.lesser(Gf::from_f64(1.0 - 1e-6));
    let curve = korf(top_stem_cm, top_m);
    let upper = korf_stem_cm(curve, top_m * Gf::from_f64(UPPER_LAYER_SHARE)).lesser(top_stem_cm);
    let k = zone.k_per_cm();
    // ★ EVERY CROWN TILES THE COVER (the canopy's and the trees' beneath, each its own Jucker crown on its Korf height): the
    // Boolean union of all crowns is the cover share, so the canopy count is the share's `−ln(1 − c)` over the stand's crown
    // area per canopy tree. 1 cm classes beneath, from the least stem counted to the upper layer's least.
    let area = |d: Gf| pi * (d / Gf::from_i64(200)) * (d / Gf::from_i64(200));
    let reineke = |d: Gf| (d / Gf::from_f64(REINEKE_REF_CM)).powf(Gf::from_f64(REINEKE_EXP));
    let least = Gf::from_f64(LEAST_STEM_CM);
    let mut classes: Vec<(Gf, Gf)> = Vec::new();
    let mut d = least + Gf::from_f64(0.5);
    while d < upper {
        classes.push((d, k * (k * (upper - d)).exp()));
        d += Gf::ONE;
    }
    let crown_area =
        |d: Gf| mean_crown_area(korf_height_m(curve, d).greater(Gf::from_f64(BREAST_M)), d);
    let per_canopy_tree = mean_crown_area(top_m, top_stem_cm)
        + classes
            .iter()
            .fold(Gf::ZERO, |a, &(d, share)| a + share * crown_area(d));
    let canopy_ha = -(Gf::ONE - c).ln() / per_canopy_tree * Gf::from_i64(10_000);
    let (mut stems, mut basal, mut sdi) = (
        canopy_ha,
        canopy_ha * area(top_stem_cm),
        canopy_ha * reineke(top_stem_cm),
    );
    for &(d, share) in &classes {
        let n = canopy_ha * share;
        stems += n;
        basal += n * area(d);
        sdi += n * reineke(d);
    }
    // (The snags: Fraver's dead share of the live stems for every zone — no tropical snag's standing time is published, and the
    // tropical mortality with the boreal standing time would stand a fifth of the stems dead: a NAMED interim.)
    let snags =
        stems * Gf::from_f64(FRAVER_MORTALITY_YR * FRAVER_STANDING_SHARE * FRAVER_STANDING_YR);
    Some(Stand {
        species,
        zone,
        mix: mixed,
        count: shares.len(),
        cover,
        top_m,
        outside,
        top_stem_cm,
        crown_m: crown,
        canopy_ha,
        upper_stem_cm: upper,
        stems_ha: stems,
        basal_m2_ha: basal,
        sdi,
        snags_ha: snags,
    })
}

/// ★ THE SHRUBS' POINT LEVEL (B319): the hashed points at the 1 m rung under their own salt — one candidate a square metre, the
/// shrubs' crowns 1–4 m² (the trees' 2 m rung would cap their cover).
pub const SHRUB_RUNG: u8 = 0;
/// The shrubs' level byte in the points' hash (apart from the trees' and every fine level's).
pub const SHRUB_LEVEL_ID: u8 = 0x83;

/// ★ LPJ-GUESS's LARGEST CROWN AREAS of the arctic shrubs, m² (Zhang et al. 2013 Table S2 [S]): the tall shrubs' 4, the low ones' 1.
pub const TALL_SHRUB_CROWN_M2: f64 = 4.0;
pub const LOW_SHRUB_CROWN_M2: f64 = 1.0;
/// LPJ-GUESS's tall summergreen shrub's least GDD5 to establish and least GDD0 to reproduce (Zhang et al. 2013 Table S2 [S]).
pub const TALL_SHRUB_GDD5: f64 = 200.0;
pub const TALL_SHRUB_GDD0: f64 = 600.0;

/// ★ A SHRUB STAND above the treeline (ruling B319): `cover` the woody share the canopy law gives there (Walter's woody layer past
/// the treeline), its shrubs `height_m` tall (the shrub law's, [`crate::substance::shrub::shrub_height_m`]), their crowns the
/// largest area LPJ-GUESS lets the place's shrubs reach (tall where its climate passes [`TALL_SHRUB_GDD5`] and
/// [`TALL_SHRUB_GDD0`], else low), `willow` the summergreen willows' share (the wet ground's, ruling B319 Q3). The crowns tile the
/// cover as the trees' do (the Boolean union: `−ln(1 − c)` over a crown's area); every shrub a canopy shrub, none dead. `None`
/// where the cover or the height is nought.
#[must_use]
pub fn shrub_stand(cover: Gf, height_m: Gf, climate: &PlantClimate, willow: Gf) -> Option<Stand> {
    if cover <= Gf::ZERO || height_m <= Gf::ZERO {
        return None;
    }
    let tall = climate.gdd5.to_f64() >= TALL_SHRUB_GDD5 && climate.gdd0.to_f64() >= TALL_SHRUB_GDD0;
    let area = if tall {
        TALL_SHRUB_CROWN_M2
    } else {
        LOW_SHRUB_CROWN_M2
    };
    let crown = Gf::from_f64(4.0 * area / std::f64::consts::PI).sqrt();
    let c = cover.lesser(Gf::from_f64(1.0 - 1e-6));
    let canopy_ha = -(Gf::ONE - c).ln() / Gf::from_f64(area) * Gf::from_i64(10_000);
    let w = willow.greater(Gf::ZERO).lesser(Gf::ONE);
    let mut mix = [(Species::DwarfPine, Gf::ZERO); MIX_MAX];
    mix[0] = (Species::Willow, w);
    mix[1] = (Species::DwarfPine, Gf::ONE - w);
    Some(Stand {
        species: if w.to_f64() >= 0.5 {
            Species::Willow
        } else {
            Species::DwarfPine
        },
        zone: Zone::Shrub,
        mix,
        count: 2,
        cover,
        top_m: height_m,
        outside: false,
        top_stem_cm: Gf::ZERO,
        crown_m: crown,
        canopy_ha,
        upper_stem_cm: Gf::ZERO,
        stems_ha: canopy_ha,
        basal_m2_ha: Gf::ZERO,
        sdi: Gf::ZERO,
        snags_ha: Gf::ZERO,
    })
}

// ---- THE TREES' PLACES (T1a) ----------------------------------------------------------------------------------------------

/// ★ THE TREES' POINT LEVEL: the hashed Matérn II points (`crate::fine::points`, B83) at the 2 m rung, under their own salt byte
/// (never a fine level's): at most about one candidate tree a 2 m cell, the hard core `cell/√π` a geometric least spacing (the
/// crowns overlap as the Boolean law counts, never held apart).
pub const TREE_RUNG: u8 = 1;
/// 2⁸⁰ exactly (a Matérn radius's fraction bits).
pub const TWO_POW_80: f64 = 1_208_925_819_614_629_174_706_176.0;
/// The trees' level byte in the points' hash (apart from every fine level's rung).
pub const TREE_LEVEL_ID: u8 = 0x81;

/// ★ A TREE: its point (cell, candidate, integer direction), its stand's species and zone, its height, stem and crown, whether
/// it stands dead, its turn about its own axis (a share of a whole turn).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tree {
    pub cell: crate::fine::points::CellId,
    pub k: u8,
    pub dir: [vd_recipe::Gi; 3],
    pub species: Species,
    pub zone: Zone,
    pub height_m: Gf,
    pub stem_cm: Gf,
    pub crown_m: Gf,
    pub dead: bool,
    pub turn: Gf,
    /// ★ Whether it stands in the canopy (else beneath it): its size, and in a clumped stand its stand, are drawn by its layer
    /// (B390: a record names the standing candidates and their layer; every other fact is computed again on each host).
    pub canopy: bool,
}

/// The draw a shrub candidate is kept on ([`shrubs_in`]), apart from [`tree_at`]'s own draws.
const SHRUB_KEEP_DRAW: u64 = 7;

/// ★ THE SHRUBS' PLACES (B319; the rows the owner saw, 2026-11-30: "Is it me or the grass growing in rows?"): every candidate of
/// each shrub cell kept on ITS OWN DRAW at the stand's chance — a Poisson field (no placing law for shrubs was found at source,
/// B319), never Matérn's hard core. The trees' points thin Matérn's set to a few in a cell, so their pattern reads random; the
/// shrubs at their law's density took nearly every point of it, and that near-regular set seen at a slant read as rows (and
/// held the cover under the law's). Each cell's stand and share are read once, at its first candidate (`local_at`, the cell);
/// a kept candidate becomes a shrub by [`tree_at`] on its stand.
#[must_use]
pub fn shrubs_in(
    (level, radius_m): (&crate::fine::points::Level, Gf),
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    stands_at: &mut dyn FnMut(crate::fine::points::CellId) -> [(Option<Stand>, Gf); 4],
    (local_at, edge): (
        &mut dyn FnMut(crate::fine::points::CellId, [Gf; 3]) -> Gf,
        Edge,
    ),
) -> Vec<Tree> {
    let n = level.cells_per_edge() as i32;
    let mut out = Vec::new();
    for j in j0..j1 {
        for i in i0..i1 {
            let Some(cell) = crate::fine::points::chart_cell(face, i, j, n) else {
                continue;
            };
            let stands = stands_at(cell);
            let held = stands
                .iter()
                .fold(Gf::ZERO, |a, (s, w)| if s.is_some() { a + *w } else { a });
            if held <= Gf::ZERO {
                continue;
            }
            let stems = stands.iter().fold(Gf::ZERO, |a, (s, w)| {
                a + s.map_or(Gf::ZERO, |s| s.stems_ha) * *w
            });
            let mean_stems = match edge {
                Edge::Nodes => stems,
                Edge::Cells => stems / held,
            };
            let cands = level.candidates(cell);
            // The cell's area (its Matérn radius is `cell/√π`: π·r² the cell) on the body.
            let unit_r2 = Gf::from_f64(cands[0].r2 as f64) / Gf::from_f64(TWO_POW_80);
            let area = Gf::from_f64(std::f64::consts::PI) * unit_r2 * radius_m * radius_m;
            let local = local_at(cell, unit_dir(cands[0].dir)).greater(Gf::ZERO);
            let chance = mean_stems / Gf::from_i64(10_000) * area * local
                / Gf::from_i64(i64::from(crate::fine::points::CANDIDATES));
            for c in cands {
                if draw(c.priority, SHRUB_KEEP_DRAW) >= chance {
                    continue;
                }
                if let Some(t) = tree_at(&c, &stands, (Gf::from_i64(1_000_000), edge), area) {
                    out.push(t);
                }
            }
        }
    }
    out
}

/// The `n`-th unit draw (in `[0, 1)`) of a candidate's priority — SplitMix64's finaliser over the priority and the draw's index.
#[must_use]
pub fn draw(priority: u64, n: u64) -> Gf {
    let mut z = priority ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    Gf::from_i64((z >> 11) as i64) / Gf::from_i64(1i64 << 53)
}

/// A unit direction of an integer one.
pub(crate) fn unit_dir(d: [vd_recipe::Gi; 3]) -> [Gf; 3] {
    let unit = Gf::from_i64(1i64 << vd_recipe::bend::DIR_BITS);
    let v = d.map(|x| Gf::from_i64(x.raw()) / unit);
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / len)
}

/// The parents' level's identity (its points the seed shadows' centres, B295).
pub const PARENT_LEVEL_ID: u8 = 0x82;

/// ★ THE SEED SHADOWS' INTENSITY AT A POINT (B295; a Thomas cluster process, Neyman–Scott with Gaussian offspring): the parents
/// are the first candidate of each cell of the parents' level `parents` (`n_p` cells to a face edge, a cell about `cell_m` on a
/// side on a body of `radius_m`), each kept by its own draw with chance `κ·A` (the parent density `kappa_m2` per square metre
/// times the cell's area — at most one a cell: the level is chosen so `κ·A ≤ 1`); the intensity at the unit direction `dir`
/// (in the parents' cell `(gi, gj)` of `face`) is `K = Σ_p exp(−d²/2σ²) / (2πσ²κ)` over the parents within four `σ` —
/// its spatial mean ONE, so a stand's density is kept and only gathered into clumps of the seed shadow's scale `sigma_m`.
#[must_use]
pub fn cluster_intensity(
    parents: &crate::fine::points::Level,
    (radius_m, cell_m): (Gf, Gf),
    (sigma_m, kappa_m2): (Gf, Gf),
    (face, gi, gj): (vd_seed::bend::Face, i32, i32),
    dir: [Gf; 3],
) -> Gf {
    if sigma_m <= Gf::ZERO || kappa_m2 <= Gf::ZERO {
        return Gf::ONE;
    }
    let keep = (kappa_m2 * cell_m * cell_m).lesser(Gf::ONE);
    let reach = ((Gf::from_i64(4) * sigma_m / cell_m).to_f64().ceil() as i32).max(1);
    let n = parents.cells_per_edge() as i32;
    let two_s2 = Gf::TWO * sigma_m * sigma_m;
    let mut sum = Gf::ZERO;
    for dj in -reach..=reach {
        for di in -reach..=reach {
            let Some(cell) = crate::fine::points::chart_cell(face, gi + di, gj + dj, n) else {
                continue;
            };
            let p = parents.candidate(cell, 0);
            if draw(p.priority, 9) >= keep {
                continue;
            }
            let q = unit_dir(p.dir);
            let d2 = ((dir[0] - q[0]) * (dir[0] - q[0])
                + (dir[1] - q[1]) * (dir[1] - q[1])
                + (dir[2] - q[2]) * (dir[2] - q[2]))
                * radius_m
                * radius_m;
            sum += (-(d2 / two_s2)).exp();
        }
    }
    sum / (Gf::from_f64(std::f64::consts::PI) * two_s2 * kappa_m2)
}

/// Where a forest's edge is decided ([`tree_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// By the nodes: a node with no stand counts as none in the blend, so a forest thins over the nodes' spacing.
    Nodes,
    /// ★ By the point's own cell (B291): the point's share is the cell's forest chance by the per-cell law (the ground's own
    /// field: its height, its soil), the stems the blend of the nodes that hold a stand alone.
    Cells,
}

/// ★ THE TREE AT A KEPT POINT, its stands `stands` the four nodes round it with their weights (the bilinear shares, summing to
/// one), `local` the point's own share (the ground's: nought on bare rock, water or the river's ground; with [`Edge::Cells`]
/// the cell's forest chance), `cell_m2` the area a kept point stands for. The stands' stems a hectare (the weighted mean —
/// with [`Edge::Nodes`] a node with no stand counts as none, with [`Edge::Cells`] the mean over the nodes that hold one) times
/// the cell's area and `local` is the point's chance; the tree takes ONE of the four stands by its own draw on the weights, so
/// the stands mix over the nodes' spacing, never a line (B233); its size by that stand's steady curve.
#[must_use]
pub fn tree_at(
    c: &crate::fine::points::Candidate,
    stands: &[(Option<Stand>, Gf); 4],
    (local, edge): (Gf, Edge),
    cell_m2: Gf,
) -> Option<Tree> {
    let stems = stands.iter().fold(Gf::ZERO, |a, (s, w)| {
        a + s.map_or(Gf::ZERO, |s| s.stems_ha) * *w
    });
    let held = stands
        .iter()
        .fold(Gf::ZERO, |a, (s, w)| if s.is_some() { a + *w } else { a });
    if held <= Gf::ZERO {
        return None;
    }
    let mean_stems = match edge {
        Edge::Nodes => stems,
        Edge::Cells => stems / held,
    };
    // (A share past one — the canopy re-tiled denser than its node's stand, B293 — is the point's own; the draw saturates.)
    let chance = mean_stems / Gf::from_i64(10_000) * cell_m2 * local.greater(Gf::ZERO);
    if draw(c.priority, 0) >= chance {
        return None;
    }
    // Which stand: by the weights of the nodes that hold one, each by its stems.
    let pick = draw(c.priority, 1) * stems;
    let mut acc = Gf::ZERO;
    let stand = stands.iter().find_map(|(s, w)| {
        let s = (*s)?;
        acc += s.stems_ha * *w;
        (pick < acc).then_some(s)
    })?;
    // The canopy or a class beneath: the canopy's share of the stems, else the steady curve's inverse on [5 cm, D_c].
    let canopy = draw(c.priority, 2) < stand.canopy_ha / stand.stems_ha;
    let (height_m, stem_cm) = if canopy {
        (stand.top_m, stand.top_stem_cm)
    } else {
        let k = stand.zone.k_per_cm();
        let least = Gf::from_f64(LEAST_STEM_CM);
        let span = Gf::ONE - (-(k * (stand.upper_stem_cm - least))).exp();
        let d = least - (Gf::ONE - draw(c.priority, 3) * span).ln() / k;
        let curve = korf(stand.top_stem_cm, stand.top_m);
        (korf_height_m(curve, d).greater(Gf::from_f64(BREAST_M)), d)
    };
    // The tree's kind: its own draw on the stand's mix.
    let pick = draw(c.priority, 6);
    let mut acc = Gf::ZERO;
    let species = stand.mix[..stand.count]
        .iter()
        .find(|(_, w)| {
            acc += *w;
            pick < acc
        })
        .map_or(stand.species, |m| m.0);
    let zone = limits(species).zone;
    Some(Tree {
        cell: c.cell,
        k: c.k,
        dir: c.dir,
        species,
        zone,
        height_m,
        stem_cm,
        // (A shrub's crown is its stand's, B319.)
        crown_m: if zone == Zone::Shrub {
            stand.crown_m
        } else {
            crown_m(height_m, stem_cm, zone)
        },
        dead: draw(c.priority, 4) < stand.snags_ha / stand.stems_ha,
        turn: draw(c.priority, 5),
        canopy,
    })
}

/// ★ THE TREES OF A RECTANGLE of the trees' level (`face`, cells `i0..i1` × `j0..j1`): every kept point's tree by [`tree_at`],
/// `stands_at` giving the four stands round a point's cell with their weights ([`nodes_around`]), `local_at` the point's own
/// share and `edge` how the edge is decided ([`tree_at`]); with `clump` (B295) each point's share times the seed shadows'
/// intensity of the canopy trees round it ([`seed_shadow_sigma_m`]: a Thomas cluster process, its mean one by Campbell's
/// theorem) — the parents read over a margin of three shadows round the rectangle, so a tile's trees are its neighbours' too.
/// Every host, every tile, the same trees: the points are the level's (B83), the draws the candidate's own priority.
#[must_use]
pub fn trees_in(
    level: (&crate::fine::points::Level, Gf),
    face: vd_seed::bend::Face,
    rect: (i32, i32, i32, i32),
    stands_at: &mut dyn FnMut(crate::fine::points::CellId) -> [(Option<Stand>, Gf); 4],
    local: (&mut dyn FnMut([Gf; 3]) -> Gf, Edge),
    clump: bool,
) -> Vec<Tree> {
    trees_with(level, face, rect, stands_at, local, (clump, Sums::Today))
}

/// ★ THE TREES OF A RECTANGLE BY THE RULED SUMS (ruling B388; the plants' design `docs/investigation/2026-12-12/
/// stateless_plants_design.md` §3): [`trees_in`]'s law, its answer the same for any rectangle, split, order or face — the
/// clumping's margin the widest shadow ANY stand can cast ([`widest_shadow_bound_m`]), never the rectangle's own; the seed
/// shadows found across the twelve face edges; each kernel term floored to an integer before it is summed, so a canopy tree in
/// one rectangle's margin has the existence its own rectangle gives it. The forest's last bits move once (trees on a decision's
/// boundary), shown in pairs before it replaces [`trees_in`].
#[must_use]
pub fn trees_in_exact(
    level: (&crate::fine::points::Level, Gf),
    face: vd_seed::bend::Face,
    rect: (i32, i32, i32, i32),
    stands_at: &mut dyn FnMut(crate::fine::points::CellId) -> [(Option<Stand>, Gf); 4],
    local: (&mut dyn FnMut([Gf; 3]) -> Gf, Edge),
    clump: bool,
) -> Vec<Tree> {
    trees_with(level, face, rect, stands_at, local, (clump, Sums::Exact))
}

/// How a rectangle's clumping reads its neighbourhood ([`trees_in`], [`trees_in_exact`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sums {
    /// Today's: the margin the rectangle's own widest shadow, the shadows on the asker's face, the sums in their order.
    Today,
    /// Ruling B388's: the widest any stand can cast, across the face edges, each term an integer.
    Exact,
}

/// ★ THE WIDEST SEED SHADOW ANY STAND CAN CAST, m (ruling B388): every tree stands at most its stand's top (a canopy tree at it,
/// a tree beneath under it on the Korf curve) and a top is Klein's height over his domain, so the widest scale is the largest of
/// each class's at the tallest top — the wind class's `0.67·H`, or a measured median's.
#[must_use]
pub fn widest_shadow_bound_m() -> Gf {
    static BOUND: std::sync::OnceLock<Gf> = std::sync::OnceLock::new();
    *BOUND.get_or_init(|| {
        let d = KLEIN_DOMAIN_MM as i64;
        let tallest = (-d..=d)
            .map(|x| top_height_m(Gf::from_i64(x)).0)
            .fold(Gf::ZERO, Gf::greater);
        [
            Species::Spruce,
            Species::Fir,
            Species::Pine,
            Species::Beech,
            Species::HolmOak,
            Species::TropicalEvergreen,
            Species::TropicalPioneer,
            Species::DwarfPine,
            Species::Willow,
        ]
        .into_iter()
        .map(|s| seed_shadow_sigma_m(s, tallest))
        .fold(Gf::ZERO, Gf::greater)
    })
}

/// The kernel sums' integer unit (ruling B388): a term floored to `2⁻⁴⁰` before it is summed — the sums order-free, each under
/// the real one, so a group's ceiling ([`Shadows::ceilings`]) still bounds it.
const SUM_SCALE: f64 = 1_099_511_627_776.0;

fn trees_with(
    (level, radius_m): (&crate::fine::points::Level, Gf),
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    stands_at: &mut dyn FnMut(crate::fine::points::CellId) -> [(Option<Stand>, Gf); 4],
    (local_at, edge): (&mut dyn FnMut([Gf; 3]) -> Gf, Edge),
    (clump, sums): (bool, Sums),
) -> Vec<Tree> {
    let mut other: std::collections::BTreeMap<
        crate::fine::points::CellId,
        [crate::fine::points::Candidate; 4],
    > = std::collections::BTreeMap::new();
    let n = level.cells_per_edge() as i32;
    // The points Matérn keeps a cell, `1 − e^(−4)` at four candidates.
    let kept_share = Gf::ONE - Gf::from_i64(-4).exp();
    // The rectangle's distinct stands (each gathered point names its four by index).
    let table: std::cell::RefCell<Vec<Stand>> = std::cell::RefCell::new(Vec::new());
    // Every kept point of a rectangle with its stands, its share and its area.
    let mut gather = |(a0, a1, b0, b1): (i32, i32, i32, i32),
                      skip: Option<(i32, i32, i32, i32)>,
                      out: &mut Vec<Seen>| {
        let mut window = Window::new(face, (a0 - 1, a1 + 1));
        for j in b0..b1 {
            window.advance(j);
            for i in a0..a1 {
                if skip
                    .is_some_and(|(s0, s1, t0, t1)| (s0..s1).contains(&i) && (t0..t1).contains(&j))
                {
                    continue;
                }
                let Some(cell) = crate::fine::points::chart_cell(face, i, j, n) else {
                    continue;
                };
                let mut lend = Lend {
                    window: &mut window,
                    other: &mut other,
                    level,
                    n,
                };
                let own = *crate::fine::points::CandidateSource::candidates_of(&mut lend, cell);
                // (The cell's Matérn radius is its candidates' own: `candidates` reads it.) The cell's area and stands are
                // read once, at its first kept point.
                let r2 = own[0].r2;
                let mut at_cell = None;
                for c in own {
                    if !level.kept_from(&c, &mut lend) {
                        continue;
                    }
                    let &mut (area, stands) = at_cell.get_or_insert_with(|| {
                        // The area a kept point stands for: the cell's (π·r², r² its Matérn radius on the unit sphere,
                        // times the body's radius squared) over the points Matérn keeps a cell. (r² at 80 fraction bits: a
                        // 2 m cell's is ~10¹¹ units there, so it is read whole, never shifted.)
                        let unit_r2 = Gf::from_f64(r2 as f64) / Gf::from_f64(TWO_POW_80);
                        (
                            Gf::from_f64(std::f64::consts::PI) * unit_r2 * radius_m * radius_m
                                / kept_share,
                            stands_at(c.cell),
                        )
                    });
                    // The point's own share is read only where a stand stands round it (the per-cell law's cost).
                    if stands.iter().all(|(s, _)| s.is_none()) {
                        continue;
                    }
                    let dir = unit_dir(c.dir);
                    let local = local_at(dir);
                    out.push(Seen {
                        c,
                        dir,
                        area,
                        stands: interned(&table, stands),
                        local,
                    });
                }
            }
        }
    };
    let mut inner = Vec::new();
    gather((i0, i1, j0, j1), None, &mut inner);
    if !clump {
        return inner
            .iter()
            .filter_map(|s| {
                tree_at(
                    &s.c,
                    &held(&table.borrow(), &s.stands),
                    (s.local, edge),
                    s.area,
                )
            })
            .collect();
    }
    // THREE PASSES (B295–B296): the hashed parents over the rectangle and TWO margins of the widest shadow (the parents of the
    // canopy trees beside it), the drawn canopy trees over the rectangle and ONE margin (the centres the young trees gather
    // round), then the rectangle's trees.
    let widest = match sums {
        Sums::Today => inner
            .iter()
            .flat_map(|s| {
                held(&table.borrow(), &s.stands)
                    .into_iter()
                    .filter_map(|(st, _)| st)
            })
            .map(|st| {
                st.mix[..st.count]
                    .iter()
                    .map(|m| seed_shadow_sigma_m(m.0, st.top_m))
                    .fold(seed_shadow_sigma_m(st.species, st.top_m), Gf::greater)
            })
            .fold(Gf::ZERO, Gf::greater),
        Sums::Exact => widest_shadow_bound_m(),
    };
    let cell_m = radius_m * Gf::from_f64(std::f64::consts::FRAC_PI_2) / Gf::from_i64(i64::from(n));
    let margin = (Gf::from_f64(KERNEL_CUT_SIGMA) * widest / cell_m)
        .to_f64()
        .ceil() as i32;
    let mut ring1 = Vec::new();
    gather(
        (i0 - margin, i1 + margin, j0 - margin, j1 + margin),
        Some((i0, i1, j0, j1)),
        &mut ring1,
    );
    let mut ring2 = Vec::new();
    gather(
        (
            i0 - 2 * margin,
            i1 + 2 * margin,
            j0 - 2 * margin,
            j1 + 2 * margin,
        ),
        Some((i0 - margin, i1 + margin, j0 - margin, j1 + margin)),
        &mut ring2,
    );
    let made = || Shadows {
        across: (sums == Sums::Exact).then_some(n),
        exact: sums == Sums::Exact,
        ..Shadows::default()
    };
    let mut parents = made();
    for s in inner.iter().chain(&ring1).chain(&ring2) {
        if let Some(p) = canopy_parent(
            &s.c,
            &held(&table.borrow(), &s.stands),
            (s.local, edge),
            s.area,
        ) {
            parents.add(&s.c, p);
        }
    }
    let reach = (Gf::from_f64(KERNEL_CUT_SIGMA) * widest
        / (cell_m * Gf::from_i64(1 << SHADOW_BUCKET_BITS)))
    .to_f64()
    .ceil() as i32
        + 1;
    // The drawn canopy trees (the young trees' centres), each with the canopy trees' unclumped density at its place (the
    // rectangle's own kept for its trees below). ★ A point's intensity is summed only where its draw falls under its layer's
    // chance at its group's CEILING ([`Shadows::ceilings`]): above it no intensity the shadows give could make it a tree.
    let (mut near_p, mut near_c) = (
        std::collections::BTreeMap::new(),
        std::collections::BTreeMap::new(),
    );
    let first: Vec<&Seen> = inner.iter().chain(&ring1).collect();
    let ceil_p = parents.ceilings(&first, (radius_m, cell_m), reach, &mut near_p);
    let mut canopies = made();
    let mut k_inner = Vec::with_capacity(inner.len());
    for (n, s) in first.iter().enumerate() {
        let stands = held(&table.borrow(), &s.stands);
        let coefs = layer_coefs(&stands, (s.local, edge), s.area);
        let u = draw(s.c.priority, 0);
        let k_c = coefs
            .filter(|&(c_c, _)| u < c_c * ceil_p[n])
            .map(|_| parents.intensity(s, (radius_m, cell_m), reach, &mut near_p));
        if n < inner.len() {
            k_inner.push(k_c);
        }
        if let (Some((c_c, _)), Some(k)) = (coefs, k_c)
            && u < c_c * k.greater(Gf::ZERO)
            && let Some(t) = layered_tree(&s.c, &stands, true)
            && let Some(kappa) = canopy_density(&stands, (s.local, edge))
        {
            canopies.add(
                &s.c,
                (s.dir, seed_shadow_sigma_m(t.species, t.height_m), kappa),
            );
        }
    }
    let ceil_c = canopies.ceilings(
        &inner.iter().collect::<Vec<_>>(),
        (radius_m, cell_m),
        reach,
        &mut near_c,
    );
    inner
        .iter()
        .zip(k_inner)
        .zip(ceil_p.iter().zip(&ceil_c))
        .filter_map(|((s, k_c), (&top_p, &top_q))| {
            let stands = held(&table.borrow(), &s.stands);
            let (c_c, c_b) = layer_coefs(&stands, (s.local, edge), s.area)?;
            let (top_c, top_b) = (c_c * top_p, c_b * top_q);
            let u = draw(s.c.priority, 0);
            if u >= top_c + top_b {
                return None;
            }
            let mut k_c = k_c;
            if u < top_c {
                // (A canopy tree is possible: its sum was read above.)
                let canopy = c_c * k_c.unwrap_or(Gf::ZERO).greater(Gf::ZERO);
                if u < canopy {
                    return layered_tree(&s.c, &stands, true);
                }
                if u >= canopy + top_b {
                    return None;
                }
            }
            // No canopy tree (the draw at or over the canopy's chance): a tree beneath by its own sum, the canopy's chance
            // read only where the two together decide it.
            let k_b = canopies.intensity(s, (radius_m, cell_m), reach, &mut near_c);
            let beneath = c_b * k_b.greater(Gf::ZERO);
            if u < beneath {
                return layered_tree(&s.c, &stands, false);
            }
            if u >= top_c + beneath {
                return None;
            }
            let k = *k_c.get_or_insert_with(|| {
                parents.intensity(s, (radius_m, cell_m), reach, &mut near_p)
            });
            if u < c_c * k.greater(Gf::ZERO) + beneath {
                layered_tree(&s.c, &stands, false)
            } else {
                None
            }
        })
        .collect()
}

/// A cell's four candidates, `None` where no cell of the window's face stands there.
type Cell4 = Option<[crate::fine::points::Candidate; 4]>;

/// ★ THE CANDIDATES OF THREE ROWS ([`trees_in`]'s gather; MEASURED 2026-11-27 by sampling the tree workers: a far tile's
/// cache of every cell's candidates in one map made Matérn's rule ~36 map lookups a cell, and each cell's own candidates and
/// radius were drawn again beside it): Matérn's rule reads only a cell's eight neighbours, so the rows beside the gathered
/// one suffice — each cell's candidates drawn once as its row enters, on the gather's own face (a neighbour across a face
/// edge from the map). The same candidates in the same order, so the same trees.
struct Window {
    face: vd_seed::bend::Face,
    cols: (i32, i32),
    /// Each held row's cells: `None` not drawn yet (drawn when first asked — a margin's pass skips the rectangle's middle),
    /// `Some(None)` no cell of this face there.
    rows: std::collections::VecDeque<(i32, Vec<Option<Cell4>>)>,
    /// Each held lattice row's corners (`cols.0 ..= cols.1`: a cell reads three, each shared by four cells), drawn when first
    /// asked.
    corners: std::collections::VecDeque<(i32, Vec<Option<[vd_recipe::Gi; 3]>>)>,
}

impl Window {
    fn new(face: vd_seed::bend::Face, cols: (i32, i32)) -> Self {
        Self {
            face,
            cols,
            rows: std::collections::VecDeque::new(),
            corners: std::collections::VecDeque::new(),
        }
    }

    /// The rows `j − 1 ..= j + 1` held (their cells drawn when first asked), the older ones dropped.
    fn advance(&mut self, j: i32) {
        while self.rows.front().is_some_and(|r| r.0 < j - 1) {
            self.rows.pop_front();
        }
        let mut next = self.rows.back().map_or(j - 1, |r| r.0 + 1);
        while next <= j + 1 {
            self.rows
                .push_back((next, vec![None; (self.cols.1 - self.cols.0) as usize]));
            next += 1;
        }
        // (The corners of rows `j − 1 ..= j + 1`: lattice rows `j − 1 ..= j + 2`.)
        while self.corners.front().is_some_and(|r| r.0 < j - 1) {
            self.corners.pop_front();
        }
        let mut next = self.corners.back().map_or(j - 1, |r| r.0 + 1);
        while next <= j + 2 {
            self.corners
                .push_back((next, vec![None; (self.cols.1 - self.cols.0 + 1) as usize]));
            next += 1;
        }
    }

    /// The lattice point `(i, j)` of the window's face (held: `i` in `cols.0 ..= cols.1`, `j` among the held rows).
    fn corner(&mut self, level: &crate::fine::points::Level, i: i32, j: i32) -> [vd_recipe::Gi; 3] {
        let face = self.face.index();
        let first = self.corners.front().map_or(j, |r| r.0);
        let row = &mut self.corners[(j - first) as usize];
        *row.1[(i - self.cols.0) as usize].get_or_insert_with(|| level.corner(face, i, j))
    }

    /// A cell's candidates if the window holds it, drawn on first asking.
    fn get(
        &mut self,
        level: &crate::fine::points::Level,
        n: i32,
        q: crate::fine::points::CellId,
    ) -> Option<&[crate::fine::points::Candidate; 4]> {
        if q.face != self.face.index() || q.i < self.cols.0 || q.i >= self.cols.1 {
            return None;
        }
        let first = self.rows.front()?.0;
        let face = self.face;
        let col = (q.i - self.cols.0) as usize;
        let at = usize::try_from(q.j - first).ok()?;
        if self.rows.get(at)?.0 != q.j {
            return None;
        }
        if self.rows[at].1[col].is_none() {
            let drawn = crate::fine::points::chart_cell(face, q.i, q.j, n)
                .filter(|c| c.face == face.index() && c.i == q.i && c.j == q.j)
                .map(|c| {
                    let corners = (
                        self.corner(level, q.i, q.j),
                        self.corner(level, q.i + 1, q.j),
                        self.corner(level, q.i, q.j + 1),
                    );
                    level.candidates_at_corners(c, corners)
                });
            self.rows[at].1[col] = Some(drawn);
        }
        self.rows[at].1[col].as_ref().and_then(Option::as_ref)
    }
}

/// The gather's lender of candidates (Matérn's rule reads them in place): the window's rows, else the map of the cells past
/// them (a neighbour across a face edge), each drawn once.
struct Lend<'a> {
    window: &'a mut Window,
    other: &'a mut std::collections::BTreeMap<
        crate::fine::points::CellId,
        [crate::fine::points::Candidate; 4],
    >,
    level: &'a crate::fine::points::Level,
    n: i32,
}

impl crate::fine::points::CandidateSource for Lend<'_> {
    fn candidates_of(
        &mut self,
        q: crate::fine::points::CellId,
    ) -> &[crate::fine::points::Candidate; 4] {
        let level = self.level;
        if self.window.get(level, self.n, q).is_some() {
            return self.window.get(level, self.n, q).expect("held just above");
        }
        self.other.entry(q).or_insert_with(|| level.candidates(q))
    }
}

/// A kept point read for [`trees_in`]: its candidate, direction, area, stands and own share.
struct Seen {
    c: crate::fine::points::Candidate,
    dir: [Gf; 3],
    area: Gf,
    /// Its four nodes' stands as indices into the rectangle's distinct stands ([`NO_STAND`] where a node holds none) with
    /// their weights (B391: a stand is ~170 bytes, and a 1 km rectangle with its margins gathers ~500 000 points — four whole
    /// stands each held ~0.4 GB a rectangle; the few distinct stands are held once).
    stands: [(u16, Gf); 4],
    local: Gf,
}

/// A gathered point's node with no stand.
const NO_STAND: u16 = u16::MAX;

/// A cell's four stands as indices into `table` (each distinct stand once).
fn interned(
    table: &std::cell::RefCell<Vec<Stand>>,
    stands: [(Option<Stand>, Gf); 4],
) -> [(u16, Gf); 4] {
    stands.map(|(s, w)| {
        let Some(s) = s else {
            return (NO_STAND, w);
        };
        let mut t = table.borrow_mut();
        let at = t.iter().position(|x| *x == s).unwrap_or_else(|| {
            t.push(s);
            t.len() - 1
        });
        (u16::try_from(at).unwrap_or(NO_STAND), w)
    })
}

/// A gathered point's four stands again, from the rectangle's distinct stands.
fn held(table: &[Stand], stands: &[(u16, Gf); 4]) -> [(Option<Stand>, Gf); 4] {
    stands.map(|(i, w)| (table.get(usize::from(i)).copied(), w))
}

/// The shadows' buckets: 16 cells of the trees' level a side.
const SHADOW_BUCKET_BITS: i32 = 4;
/// A ceiling's group ([`Shadows::ceilings`]): 4 cells of the trees' level a side (a bucket holds 16 of them).
const CEILING_GROUP_BITS: i32 = 2;

/// The kernel's ceiling's steps a unit of `t²/2σ²` ([`Shadows::ceilings`]: over the kernel by at most `e^(1/32)`, 3 %).
const CEILING_STEPS: i64 = 32;

/// A point's ceiling group: its face and its cell's indices over [`CEILING_GROUP_BITS`].
fn group_of(c: &crate::fine::points::CellId) -> (u8, i32, i32) {
    (c.face, c.i >> CEILING_GROUP_BITS, c.j >> CEILING_GROUP_BITS)
}

/// Seed-shadow centres by bucket: each its direction, its shadow's scale and its layer's density there (per m²).
#[derive(Default)]
struct Shadows {
    map: std::collections::BTreeMap<(u8, i32, i32), Vec<Shadow>>,
    /// ★ B388: the trees' cells to a face edge, so a bucket past it is its partner face's ([`Shadows::bucket_key`]); `None`
    /// for today's lookups, on the asker's face only.
    across: Option<i32>,
    /// ★ B388: each kernel term floored to an integer of [`SUM_SCALE`] before it is summed; else today's sums in their order.
    exact: bool,
}

/// One seed shadow's centre: its direction, its scale (m) and its layer's density there (per m²).
type Shadow = ([Gf; 3], Gf, Gf);

impl Shadows {
    fn add(&mut self, c: &crate::fine::points::Candidate, centre: ([Gf; 3], Gf, Gf)) {
        self.map
            .entry((
                c.cell.face,
                c.cell.i >> SHADOW_BUCKET_BITS,
                c.cell.j >> SHADOW_BUCKET_BITS,
            ))
            .or_default()
            .push(centre);
    }

    /// A bucket's neighbourhood: every centre within `reach` buckets of `(face, bi, bj)`, in the order [`Shadows::intensity`]
    /// sums them, each with its cut's square, its `2σ²` and its kernel's norm `π·2σ²·κ·m` (`m` the cut Gaussian's mass) —
    /// made once a bucket (MEASURED 2026-11-27: a tile's 81 bucket lookups a point were ~4 µs of its ~12 µs; the sums stay the
    /// same bytes, every product formed as before).
    fn near(
        &self,
        (face, bi, bj): (u8, i32, i32),
        reach: i32,
        (at, radius_m, diag_m): ([Gf; 3], Gf, Gf),
    ) -> Near {
        let mass = Gf::ONE - Gf::from_f64(-KERNEL_CUT_SIGMA * KERNEL_CUT_SIGMA / 2.0).exp();
        let mut out = Vec::new();
        // (A bucket met twice — past a face's corner two neighbours can name one partner — is read once.)
        let mut met = std::collections::BTreeSet::new();
        for dj in -reach..=reach {
            for di in -reach..=reach {
                let Some(key) = self.bucket_key((face, bi + di, bj + dj)) else {
                    continue;
                };
                if !met.insert(key) {
                    continue;
                }
                let Some(list) = self.map.get(&key) else {
                    continue;
                };
                for &(q, sigma, kappa) in list {
                    let cut = Gf::from_f64(KERNEL_CUT_SIGMA) * sigma;
                    // (A centre farther from the asking point than its cut and the bucket's diagonal reaches no point of the
                    // bucket — every one of them would skip it — so it is left out: the same sums. MEASURED 2026-11-27: a far
                    // tile's lists spanned 9 × 9 buckets of the widest shadow, ~42 % of its placement.)
                    let d2 = ((at[0] - q[0]) * (at[0] - q[0])
                        + (at[1] - q[1]) * (at[1] - q[1])
                        + (at[2] - q[2]) * (at[2] - q[2]))
                        * radius_m
                        * radius_m;
                    let reach_m = cut + diag_m;
                    if d2 > reach_m * reach_m {
                        continue;
                    }
                    let two_s2 = Gf::TWO * sigma * sigma;
                    out.push((
                        q,
                        cut * cut,
                        two_s2,
                        Gf::from_f64(std::f64::consts::PI) * two_s2 * kappa * mass,
                    ));
                }
            }
        }
        out
    }

    /// The bucket at `(face, bi, bj)`: itself inside its face; past a face edge, where [`Shadows::across`] names the face's
    /// cells, the partner face's bucket holding its middle cell (the buckets' grid meets itself across every edge: a face's
    /// cells are a whole number of buckets); else itself (today's: nothing stored there).
    fn bucket_key(&self, (face, bi, bj): (u8, i32, i32)) -> Option<(u8, i32, i32)> {
        let Some(n) = self.across else {
            return Some((face, bi, bj));
        };
        let side = 1i32 << SHADOW_BUCKET_BITS;
        let c = crate::fine::points::chart_cell(
            vd_seed::bend::Face::from_index(face)?,
            bi * side + (side >> 1),
            bj * side + (side >> 1),
            n,
        )?;
        Some((c.face, c.i >> SHADOW_BUCKET_BITS, c.j >> SHADOW_BUCKET_BITS))
    }

    /// The intensity at a point: `Σ k_σ(d)/(κ·m)` over the centres within three of their scales (`m` the cut Gaussian's mass),
    /// its bucket's neighbourhood kept in `cache` ([`Shadows::near`]).
    fn intensity(
        &self,
        s: &Seen,
        (radius_m, cell_m): (Gf, Gf),
        reach: i32,
        cache: &mut std::collections::BTreeMap<(u8, i32, i32), Near>,
    ) -> Gf {
        let key = (
            s.c.cell.face,
            s.c.cell.i >> SHADOW_BUCKET_BITS,
            s.c.cell.j >> SHADOW_BUCKET_BITS,
        );
        // (The bucket's diagonal: its side of `2^SHADOW_BUCKET_BITS` cells, a cell at most `cell_m` times the bend's largest
        // stretch — MEASURED over a face: 1.005 of the nominal, 0.707 the least — so a hundredth over bounds it.)
        let diag_m = cell_m
            * Gf::from_f64(f64::from(1 << SHADOW_BUCKET_BITS) * std::f64::consts::SQRT_2 * 1.01);
        let near = cache
            .entry(key)
            .or_insert_with(|| self.near(key, reach, (s.dir, radius_m, diag_m)));
        let mut k = Gf::ZERO;
        let mut whole = 0i128;
        for &(q, cut2, two_s2, norm) in near.iter() {
            let d2 = ((s.dir[0] - q[0]) * (s.dir[0] - q[0])
                + (s.dir[1] - q[1]) * (s.dir[1] - q[1])
                + (s.dir[2] - q[2]) * (s.dir[2] - q[2]))
                * radius_m
                * radius_m;
            if d2 > cut2 {
                continue;
            }
            let term = (-(d2 / two_s2)).exp() / norm;
            if self.exact {
                whole += i128::from((term * Gf::from_f64(SUM_SCALE)).floor().to_i64_floor());
            } else {
                k += term;
            }
        }
        if self.exact {
            Gf::from_f64(whole as f64) / Gf::from_f64(SUM_SCALE)
        } else {
            k
        }
    }

    /// ★ THE CEILING OF THE INTENSITY OVER EACH GROUP of `points`, one for each point in their order (2026-11-28; the owner:
    /// "the placement made ~10 times faster" with "the very trees only", B301 item 4 — MEASURED: the shadows' sums ~2/3 of a
    /// far tile's placement, and a point's sum decides only whether its one draw falls under its chance): a group is
    /// `2^CEILING_GROUP_BITS` cells a side inside one bucket, its centre the normalised mean of its points' directions and
    /// `ρ` their farthest distance from it; each centre `q` of the bucket's neighbourhood ([`Shadows::near`], the lists the
    /// sums read) adds its kernel at `t = max(0, |q − centre| − ρ)` — no point of the group is nearer it (the triangle's
    /// law) — read at the floor of `t²/2σ²` in [`CEILING_STEPS`]ths (the kernel falls, so the floor's value is over it). A
    /// millimetre on `ρ` and `10⁻⁹` of the sum over it hold the rounding (the sums' error ~`10⁻¹⁵`): a point whose draw
    /// stands at or over its chance at the ceiling is no tree whatever its sum — the same trees, fewer sums.
    fn ceilings(
        &self,
        points: &[&Seen],
        (radius_m, cell_m): (Gf, Gf),
        reach: i32,
        cache: &mut std::collections::BTreeMap<(u8, i32, i32), Near>,
    ) -> Vec<Gf> {
        let d2_m = |a: [Gf; 3], b: [Gf; 3]| {
            ((a[0] - b[0]) * (a[0] - b[0])
                + (a[1] - b[1]) * (a[1] - b[1])
                + (a[2] - b[2]) * (a[2] - b[2]))
                * radius_m
                * radius_m
        };
        // The kernel's ceiling at each step of `x = t²/2σ²` to the cut's `x` (4.5): `e^(−k/STEPS)`.
        let top_x =
            (KERNEL_CUT_SIGMA * KERNEL_CUT_SIGMA / 2.0) as i64 * CEILING_STEPS + CEILING_STEPS;
        let steps: Vec<Gf> = (0..=top_x)
            .map(|k| (-(Gf::from_i64(k) / Gf::from_i64(CEILING_STEPS))).exp_fine())
            .collect();
        let diag_m = cell_m
            * Gf::from_f64(f64::from(1 << SHADOW_BUCKET_BITS) * std::f64::consts::SQRT_2 * 1.01);
        let (slack_m, over) = (Gf::from_f64(1e-3), Gf::from_f64(1.0 + 1e-9));
        let down = SHADOW_BUCKET_BITS - CEILING_GROUP_BITS;
        let mut order: Vec<((u8, i32, i32), u32)> = points
            .iter()
            .zip(0u32..)
            .map(|(s, n)| (group_of(&s.c.cell), n))
            .collect();
        order.sort_unstable();
        let mut out = vec![Gf::ZERO; points.len()];
        for run in order.chunk_by(|a, b| a.0 == b.0) {
            let key = run[0].0;
            let at = |n: u32| points[n as usize];
            // The group's centre and its points' farthest distance from it.
            let mut sum = [Gf::ZERO; 3];
            for &(_, n) in run {
                for (x, d) in sum.iter_mut().zip(at(n).dir) {
                    *x += d;
                }
            }
            let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
            let centre = sum.map(|x| x / len);
            let rho = run
                .iter()
                .fold(Gf::ZERO, |r, &(_, n)| r.greater(d2_m(centre, at(n).dir)))
                .sqrt()
                + slack_m;
            let bucket = (key.0, key.1 >> down, key.2 >> down);
            let first = at(run[0].1).dir;
            let near = cache
                .entry(bucket)
                .or_insert_with(|| self.near(bucket, reach, (first, radius_m, diag_m)));
            let mut top = Gf::ZERO;
            for &(q, cut2, two_s2, norm) in near.iter() {
                // (A centre past the cut and ρ from the centre reaches no point of the group: its square read first.)
                let d2 = d2_m(centre, q);
                let far = cut2.sqrt() + rho;
                if d2 > far * far {
                    continue;
                }
                let t = (d2.sqrt() - rho).greater(Gf::ZERO);
                let x = t * t / two_s2;
                let k = (x * Gf::from_i64(CEILING_STEPS))
                    .to_i64_floor()
                    .clamp(0, top_x) as usize;
                top += steps[k] / norm;
            }
            let ceiling = top * over + Gf::from_f64(1e-12);
            for &(_, n) in run {
                out[n as usize] = ceiling;
            }
        }
        out
    }
}

/// A bucket's centres within reach with their kernels' constants ([`Shadows::near`]).
type Near = Vec<([Gf; 3], Gf, Gf, Gf)>;

/// The canopy trees' unclumped density at a point (per m²): the stands' canopy trees a hectare (weighted as [`tree_at`] weighs
/// the stems) times the point's own share.
fn canopy_density(stands: &[(Option<Stand>, Gf); 4], (local, edge): (Gf, Edge)) -> Option<Gf> {
    let held = stands
        .iter()
        .fold(Gf::ZERO, |a, (s, w)| if s.is_some() { a + *w } else { a });
    if held <= Gf::ZERO {
        return None;
    }
    let canopy = stands.iter().fold(Gf::ZERO, |a, (s, w)| {
        a + s.map_or(Gf::ZERO, |s| s.canopy_ha) * *w
    });
    let canopy = match edge {
        Edge::Nodes => canopy,
        Edge::Cells => canopy / held,
    };
    let kappa = canopy / Gf::from_i64(10_000) * local.greater(Gf::ZERO);
    (kappa > Gf::ZERO).then_some(kappa)
}

/// ★ THE TREE AT A KEPT POINT BY LAYERS (B296): [`tree_at`]'s law with the canopy and the trees beneath drawn on ONE uniform
/// draw `u = draw(priority, 0)` — under `canopy = c_c·k_canopy` a canopy tree (the seed shadows round the hashed parents),
/// under `canopy + c_b·k_beneath` a tree beneath (the shadows round the drawn canopy trees: the young trees gathered round
/// their parents), `(c_c, c_b)` the layers' coefficients ([`layer_coefs`]) — so a canopy tree never waits on the trees
/// beneath. This is the coefficients' half: each layer's trees a hectare (weighted as [`tree_at`] weighs the stems) times the
/// point's area and own share; `None` where no node round the point holds a stand.
fn layer_coefs(
    stands: &[(Option<Stand>, Gf); 4],
    (local, edge): (Gf, Edge),
    cell_m2: Gf,
) -> Option<(Gf, Gf)> {
    let held = stands
        .iter()
        .fold(Gf::ZERO, |a, (s, w)| if s.is_some() { a + *w } else { a });
    if held <= Gf::ZERO {
        return None;
    }
    let norm = match edge {
        Edge::Nodes => Gf::ONE,
        Edge::Cells => held,
    };
    let mean = |f: fn(&Stand) -> Gf| {
        stands
            .iter()
            .fold(Gf::ZERO, |a, (s, w)| a + s.map_or(Gf::ZERO, |s| f(&s)) * *w)
            / norm
    };
    let canopy_ha = mean(|s| s.canopy_ha);
    let beneath_ha = (mean(|s| s.stems_ha) - canopy_ha).greater(Gf::ZERO);
    let scale = cell_m2 * local.greater(Gf::ZERO) / Gf::from_i64(10_000);
    Some((canopy_ha * scale, beneath_ha * scale))
}

/// The layered tree once its layer is known ([`layer_coefs`]): the stand, the kind, the size, the snag and the turn by
/// [`tree_at`]'s own draws.
#[must_use]
pub fn layered_tree(
    c: &crate::fine::points::Candidate,
    stands: &[(Option<Stand>, Gf); 4],
    canopy: bool,
) -> Option<Tree> {
    // The stand: by the weights of the nodes that hold one, each by its layer's trees.
    let layer = |s: &Stand| {
        if canopy {
            s.canopy_ha
        } else {
            (s.stems_ha - s.canopy_ha).greater(Gf::ZERO)
        }
    };
    let total = stands.iter().fold(Gf::ZERO, |a, (s, w)| {
        a + s.map_or(Gf::ZERO, |s| layer(&s)) * *w
    });
    let pick = draw(c.priority, 1) * total;
    let mut acc = Gf::ZERO;
    let stand = stands.iter().find_map(|(s, w)| {
        let s = (*s)?;
        acc += layer(&s) * *w;
        (pick < acc).then_some(s)
    })?;
    let (height_m, stem_cm) = if canopy {
        (stand.top_m, stand.top_stem_cm)
    } else {
        let k = stand.zone.k_per_cm();
        let least = Gf::from_f64(LEAST_STEM_CM);
        let span = Gf::ONE - (-(k * (stand.upper_stem_cm - least))).exp();
        let d = least - (Gf::ONE - draw(c.priority, 3) * span).ln() / k;
        let curve = korf(stand.top_stem_cm, stand.top_m);
        (korf_height_m(curve, d).greater(Gf::from_f64(BREAST_M)), d)
    };
    let pick = draw(c.priority, 6);
    let mut acc = Gf::ZERO;
    let species = stand.mix[..stand.count]
        .iter()
        .find(|(_, w)| {
            acc += *w;
            pick < acc
        })
        .map_or(stand.species, |m| m.0);
    let zone = limits(species).zone;
    Some(Tree {
        cell: c.cell,
        k: c.k,
        dir: c.dir,
        species,
        zone,
        height_m,
        stem_cm,
        // (A shrub's crown is its stand's, B319.)
        crown_m: if zone == Zone::Shrub {
            stand.crown_m
        } else {
            crown_m(height_m, stem_cm, zone)
        },
        dead: draw(c.priority, 4) < stand.snags_ha / stand.stems_ha,
        turn: draw(c.priority, 5),
        canopy,
    })
}

/// The seed shadow's Gaussian is cut at this many of its scales (its mass `1 − e^(−4.5)` = 0.98889 renormalised).
pub const KERNEL_CUT_SIGMA: f64 = 3.0;
/// ★ THE SEED SHADOWS' MEDIANS, NAMED Earth readings (Bullock et al. 2017, J. Ecol. 105: the kernels' medians by dispersal
/// mode, read at source — `docs/investigation/2026-11-26/clumping_sources.md`): wind-dispersed trees `0.67·H` (their 5–15 m
/// and 30–46 m classes 0.666 and 0.684; Thomson et al. 2011's height exponent 0.95), the beech's gravity-and-rodent class
/// 9.59 m (seeds 195–950 mg), the holm oak's 4.19 m (seeds 2.4–18.8 g); ★ the tropical trees' (T4) the vertebrate-dispersed
/// trees' 40.01 m (Bullock's ExP, n 39; `clumping_sources.md`'s planned row).
pub const WIND_MEDIAN_PER_HEIGHT: f64 = 0.67;
pub const BEECH_SHADOW_MEDIAN_M: f64 = 9.59;
pub const HOLM_OAK_SHADOW_MEDIAN_M: f64 = 4.19;
pub const VERTEBRATE_SHADOW_MEDIAN_M: f64 = 40.01;

/// ★ A KIND'S SEED SHADOW SCALE `σ` (B295): its kernel's median by dispersal mode ([`WIND_MEDIAN_PER_HEIGHT`] times its height for
/// the wind-dispersed conifers, the rodent classes' medians for beech and holm oak) over the Gaussian's median per scale
/// `√(2 ln 2)` = 1.1774.
#[must_use]
pub fn seed_shadow_sigma_m(species: Species, height_m: Gf) -> Gf {
    let median = match species {
        Species::Spruce | Species::Fir | Species::Pine => {
            Gf::from_f64(WIND_MEDIAN_PER_HEIGHT) * height_m
        }
        Species::Beech => Gf::from_f64(BEECH_SHADOW_MEDIAN_M),
        Species::HolmOak => Gf::from_f64(HOLM_OAK_SHADOW_MEDIAN_M),
        Species::TropicalEvergreen | Species::TropicalPioneer => {
            Gf::from_f64(VERTEBRATE_SHADOW_MEDIAN_M)
        }
        // (The shrubs' winged and plumed seeds: the wind class — never read today, the shrubs placed unclumped.)
        Species::DwarfPine | Species::Willow => Gf::from_f64(WIND_MEDIAN_PER_HEIGHT) * height_m,
    };
    median / Gf::from_f64((2.0 * std::f64::consts::LN_2).sqrt())
}

/// ★ A KEPT POINT AS A PARENT (B295): a canopy tree by its own draw (index 7) at the canopy trees' density round it (the stands'
/// canopy trees a hectare — their weighted mean as [`tree_at`] weighs the stems — times the point's own share), its kind by
/// [`tree_at`]'s own draw on the mix (index 6) and its height the canopy's; returns its direction, its shadow's scale and the
/// parents' density there (per m²).
fn canopy_parent(
    c: &crate::fine::points::Candidate,
    stands: &[(Option<Stand>, Gf); 4],
    (local, edge): (Gf, Edge),
    cell_m2: Gf,
) -> Option<([Gf; 3], Gf, Gf)> {
    let held = stands
        .iter()
        .fold(Gf::ZERO, |a, (s, w)| if s.is_some() { a + *w } else { a });
    if held <= Gf::ZERO {
        return None;
    }
    let canopy = stands.iter().fold(Gf::ZERO, |a, (s, w)| {
        a + s.map_or(Gf::ZERO, |s| s.canopy_ha) * *w
    });
    let canopy = match edge {
        Edge::Nodes => canopy,
        Edge::Cells => canopy / held,
    };
    let kappa = canopy / Gf::from_i64(10_000) * local.greater(Gf::ZERO);
    if kappa <= Gf::ZERO || draw(c.priority, 7) >= kappa * cell_m2 {
        return None;
    }
    let pick = draw(c.priority, 1)
        * stands.iter().fold(Gf::ZERO, |a, (s, w)| {
            a + s.map_or(Gf::ZERO, |s| s.stems_ha) * *w
        });
    let mut acc = Gf::ZERO;
    let stand = stands.iter().find_map(|(s, w)| {
        let s = (*s)?;
        acc += s.stems_ha * *w;
        (pick < acc).then_some(s)
    })?;
    let pick = draw(c.priority, 6);
    let mut acc = Gf::ZERO;
    let species = stand.mix[..stand.count]
        .iter()
        .find(|(_, w)| {
            acc += *w;
            pick < acc
        })
        .map_or(stand.species, |m| m.0);
    Some((
        unit_dir(c.dir),
        seed_shadow_sigma_m(species, stand.top_m),
        kappa,
    ))
}

/// ★ THE FOUR NODES ROUND A CELL `(i, j)` of `face` at `rung`, with their bilinear weights (the cell's centre among the four
/// node centres round it; a face's edge crossed by the artifact's own walk, `crate::artifact::node_at`).
#[must_use]
pub fn nodes_around(
    lattice: &crate::macro_lattice::MacroLattice,
    face: vd_seed::bend::Face,
    rung: u8,
    (i, j): (i32, i32),
) -> [(u32, Gf); 4] {
    let scale = Gf::from_i64(1i64 << rung) / Gf::from_i64(i64::from(lattice.cells_per_node));
    let at = |c: i32| {
        let n = (Gf::from_i64(i64::from(c)) + Gf::from_f64(0.5)) * scale - Gf::from_f64(0.5);
        let f = n.floor();
        (f.to_i64_floor(), n - f)
    };
    let ((ni, fi), (nj, fj)) = (at(i), at(j));
    let node = |a: i64, b: i64| crate::artifact::node_at(lattice, face, a, b);
    [
        (node(ni, nj), (Gf::ONE - fi) * (Gf::ONE - fj)),
        (node(ni + 1, nj), fi * (Gf::ONE - fj)),
        (node(ni, nj + 1), (Gf::ONE - fi) * fj),
        (node(ni + 1, nj + 1), fi * fj),
    ]
}

/// ★ A NODE'S STAND: its cover by the cover law (`ctx`'s rows, `plants`' climate record), and where that is the conifer form,
/// [`stand`] on its share, its plants' climate and kept types, its α and its year's `P − PET`; `None` elsewhere.
#[must_use]
pub fn node_stand(
    ctx: &crate::substance::Context<'_>,
    plants: &crate::substance::CoverClimate,
    node: u32,
) -> Option<Stand> {
    let Some(crate::substance::Ground::Land(g)) = crate::substance::node(ctx, node, None) else {
        return None;
    };
    let row = ctx.rows.row(node)?;
    let d = ctx.lattice.direction(node);
    let dir = unit_dir(d);
    let cover = plants.cover(dir, row, &g)?;
    if !matches!(
        cover.form,
        crate::substance::LifeForm::Conifer | crate::substance::LifeForm::Broadleaf
    ) {
        return None;
    }
    let (alpha, climate) = (g.alpha?, plants.climate(dir, row)?);
    let kept = crate::substance::kept_types(&climate, alpha).1;
    stand(
        cover.share,
        (&climate, kept),
        alpha,
        (p_minus_pet_mm(row)?, growing_par_mj(plants, dir, row)),
    )
}

/// The growing season's daily PAR over the canopy, MJ m⁻² d⁻¹: the record's seasons whose air passes 0 °C, their mean surface
/// sunlight (W/m²) times PAR's share of it (0.5, a named reading) over a day.
#[must_use]
pub fn growing_par_mj(plants: &crate::substance::CoverClimate, dir: [Gf; 3], row: Row) -> Gf {
    let (air, sun) = plants.seasons_at(dir, row);
    let zero_c = Gf::from_f64(273.15);
    let (mut n, mut sum) = (0i64, Gf::ZERO);
    for (t, w) in air.iter().zip(&sun) {
        if *t > zero_c {
            n += 1;
            sum += *w;
        }
    }
    if n == 0 {
        return Gf::ZERO;
    }
    sum / Gf::from_i64(n) * Gf::from_f64(0.5 * 86_400.0 / 1.0e6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shrub_stand_tiles_its_cover() {
        let climate = |gdd5: f64, gdd0: f64| PlantClimate {
            tc_c: Gf::from_f64(-12.0),
            tw_c: Gf::from_f64(10.0),
            gdd0: Gf::from_f64(gdd0),
            gdd5: Gf::from_f64(gdd5),
            trees: false,
        };
        // Tall shrubs (GDD5 250, GDD0 900): 4 m² crowns, 2.26 m across; their Boolean union is the cover.
        let tall = shrub_stand(
            Gf::from_f64(0.4),
            Gf::from_f64(1.2),
            &climate(250.0, 900.0),
            Gf::from_f64(0.25),
        )
        .expect("a stand");
        assert!((tall.crown_m.to_f64() - (16.0 / std::f64::consts::PI).sqrt()).abs() < 1e-9);
        let covered = 1.0
            - (Gf::from_f64(-tall.canopy_ha.to_f64() * TALL_SHRUB_CROWN_M2 / 10_000.0))
                .exp()
                .to_f64();
        assert!((covered - 0.4).abs() < 1e-9, "{covered}");
        assert_eq!(
            (tall.zone, tall.species, tall.stems_ha),
            (Zone::Shrub, Species::DwarfPine, tall.canopy_ha)
        );
        assert_eq!(
            tall.mix[..2]
                .iter()
                .map(|m| (m.0, m.1.to_f64()))
                .collect::<Vec<_>>(),
            vec![(Species::Willow, 0.25), (Species::DwarfPine, 0.75)]
        );
        // Low shrubs (GDD5 150): 1 m² crowns; the wet ground's willows the stand's kind.
        let low = shrub_stand(
            Gf::from_f64(0.4),
            Gf::from_f64(0.5),
            &climate(150.0, 900.0),
            Gf::ONE,
        )
        .expect("a stand");
        assert!((low.crown_m.to_f64() - (4.0 / std::f64::consts::PI).sqrt()).abs() < 1e-9);
        assert_eq!(low.species, Species::Willow);
        assert_eq!(limits(Species::Willow).zone, Zone::Shrub);
        assert!(!Zone::Shrub.broad_leaved());
        // No cover or no height, no stand.
        assert!(shrub_stand(Gf::ZERO, Gf::ONE, &climate(250.0, 900.0), Gf::ZERO).is_none());
        assert!(shrub_stand(Gf::ONE, Gf::ZERO, &climate(250.0, 900.0), Gf::ZERO).is_none());
    }

    /// A growing season's daily PAR over the canopy, MJ m⁻² d⁻¹ (a mid-latitude summer's).
    const PAR: Gf = Gf::from_f64(8.0);

    fn boreal() -> PlantClimate {
        PlantClimate {
            tc_c: Gf::from_f64(-12.0),
            tw_c: Gf::from_f64(14.0),
            gdd0: Gf::from_f64(1_500.0),
            gdd5: Gf::from_f64(900.0),
            trees: true,
        }
    }

    #[test]
    fn the_allometry_reads_the_sources_worked_tree() {
        // A 20 m tree: LPJ-GUESS's 35.6 cm stem; Jucker's boreal crown 7.1 m, the temperate 6.1 m (forest_sources.md §8.2).
        let d = stem_cm(Gf::from_f64(20.0)).to_f64();
        assert!((d - 35.6).abs() < 0.1, "{d}");
        let b = crown_m(Gf::from_f64(20.0), Gf::from_f64(d), Zone::Boreal).to_f64();
        let t = crown_m(Gf::from_f64(20.0), Gf::from_f64(d), Zone::Temperate).to_f64();
        assert!((b - 7.1).abs() < 0.1 && (t - 6.1).abs() < 0.1, "{b} {t}");
        // Korf through the anchors.
        let curve = korf(Gf::from_f64(43.4), Gf::from_f64(20.0));
        assert!((korf_height_m(curve, Gf::ZERO).to_f64() - 1.3).abs() < 1e-9);
        assert!((korf_height_m(curve, Gf::from_f64(43.4)).to_f64() - 20.0).abs() < 1e-9);
        assert!((korf_height_m(curve, Gf::from_f64(10.0)).to_f64() - 8.2).abs() < 0.1);
        let back = korf_stem_cm(curve, korf_height_m(curve, Gf::from_f64(17.0))).to_f64();
        assert!((back - 17.0).abs() < 1e-6, "{back}");
    }

    #[test]
    fn klein_reads_its_plotted_mean_and_counts_its_edge() {
        let (h, out) = top_height_m(Gf::from_f64(-1_000.0));
        assert!((h.to_f64() - 11.6).abs() < 0.5 && !out, "{h:?}");
        let (h, _) = top_height_m(Gf::from_f64(1_000.0));
        assert!((h.to_f64() - 26.1).abs() < 0.5, "{h:?}");
        let (edge, out) = top_height_m(Gf::from_f64(5_000.0));
        assert!(out);
        assert_eq!(edge, top_height_m(Gf::from_f64(2_000.0)).0);
    }

    #[test]
    fn an_old_growth_stand_sits_in_the_measured_band() {
        let both = COOL_TEMPERATE_CONIFER_BIT | BOREAL_EVERGREEN_BIT;
        let s = stand(
            Gf::from_f64(0.8),
            (&boreal(), both),
            Gf::from_f64(0.8),
            (Gf::from_f64(700.0), PAR),
        )
        .expect("a stand");
        assert_eq!(s.species, Species::Spruce);
        // Old growth: 300–700 stems ≥ 5 cm a hectare, Reineke's reading 0.3–0.6 of the maximum (forest_sources.md §8.4).
        let (n, r) = (s.stems_ha.to_f64(), s.relative_density().to_f64());
        assert!((300.0..=800.0).contains(&n), "stems {n}");
        assert!((0.25..=0.7).contains(&r), "relative density {r}");
        assert!(s.canopy_ha < s.stems_ha);
        let snag_share = (s.snags_ha / s.stems_ha).to_f64();
        assert!((snag_share - 0.068).abs() < 0.002, "{snag_share}");
        // A dry node keeps pine only.
        let dry = stand(
            Gf::from_f64(0.5),
            (&boreal(), both),
            Gf::from_f64(0.3),
            (Gf::from_f64(-200.0), PAR),
        )
        .expect("pine");
        assert_eq!(dry.species, Species::Pine);
        // Past Europe's limits the cover law's own type: a mild cool-temperate conifer is a fir; no conifer type, nothing.
        let mild = PlantClimate {
            tc_c: Gf::from_f64(3.0),
            gdd5: Gf::from_f64(1_200.0),
            ..boreal()
        };
        let fir = stand(
            Gf::from_f64(0.5),
            (&mild, COOL_TEMPERATE_CONIFER_BIT),
            Gf::from_f64(0.9),
            (Gf::ZERO, PAR),
        )
        .expect("fir");
        assert_eq!((fir.species, fir.zone), (Species::Fir, Zone::Temperate));
        assert!(
            stand(
                Gf::from_f64(0.5),
                (&mild, 0),
                Gf::from_f64(0.9),
                (Gf::ZERO, PAR)
            )
            .is_none()
        );
        assert!(stand(Gf::ZERO, (&boreal(), both), Gf::ONE, (Gf::ZERO, PAR)).is_none());
    }

    fn a_stand() -> Stand {
        stand(
            Gf::from_f64(0.8),
            (&boreal(), COOL_TEMPERATE_CONIFER_BIT | BOREAL_EVERGREEN_BIT),
            Gf::from_f64(0.8),
            (Gf::from_f64(700.0), PAR),
        )
        .expect("a stand")
    }

    /// A planet-sized trees' level: 2²² cells to a face edge (a 2 m cell on a ~2 670 km body).
    fn level() -> (crate::fine::points::Level, Gf) {
        let n = 1u32 << 22;
        let radius = Gf::from_f64(f64::from(n) * 2.0 * 2.0 / std::f64::consts::PI);
        (
            crate::fine::points::Level::new(42, TREE_LEVEL_ID, n).expect("a level"),
            radius,
        )
    }

    #[test]
    fn the_same_trees_on_every_host_and_tile() {
        let (level, radius) = (level().0, level().1);
        let s = a_stand();
        let mut stands = |_c: crate::fine::points::CellId| {
            [
                (Some(s), Gf::ONE),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
            ]
        };
        let mut local = |_d: [Gf; 3]| Gf::ONE;
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let (i0, j0) = (1_000_000, 2_000_000);
        let whole = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 60, j0, j0 + 40),
            &mut stands,
            (&mut local, Edge::Nodes),
            false,
        );
        // Twice the same; split along i into two tiles, the same trees.
        assert_eq!(
            whole,
            trees_in(
                (&level, radius),
                face,
                (i0, i0 + 60, j0, j0 + 40),
                &mut stands,
                (&mut local, Edge::Nodes),
                false
            )
        );
        let mut halves = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 25, j0, j0 + 40),
            &mut stands,
            (&mut local, Edge::Nodes),
            false,
        );
        halves.extend(trees_in(
            (&level, radius),
            face,
            (i0 + 25, i0 + 60, j0, j0 + 40),
            &mut stands,
            (&mut local, Edge::Nodes),
            false,
        ));
        let key = |t: &Tree| (t.cell, t.k);
        let mut a: Vec<_> = whole.iter().map(key).collect();
        let mut b: Vec<_> = halves.iter().map(key).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b);
        // The density: 60 × 40 cells of ~4 m² — ~0.96 ha — hold the stand's stems within the count's own noise.
        let ha = 60.0 * 40.0 * 4.0 / 10_000.0;
        let expect = s.stems_ha.to_f64() * ha;
        let got = whole.len() as f64;
        assert!(
            (got - expect).abs() < 4.0 * expect.sqrt() + 0.05 * expect,
            "{got} trees against {expect:.0}"
        );
        // The canopy's share and the snags' share near the stand's.
        let canopy = whole.iter().filter(|t| t.height_m == s.top_m).count() as f64 / got;
        assert!(
            (canopy - (s.canopy_ha / s.stems_ha).to_f64()).abs() < 0.08,
            "canopy {canopy}"
        );
        assert!(
            whole
                .iter()
                .all(|t| t.height_m > Gf::from_f64(BREAST_M) && t.crown_m > Gf::ZERO)
        );
        // No ground share, no trees.
        assert!(
            trees_in(
                (&level, radius),
                face,
                (i0, i0 + 20, j0, j0 + 20),
                &mut stands,
                (&mut |_d| Gf::ZERO, Edge::Nodes),
                false
            )
            .is_empty()
        );
    }

    #[test]
    fn the_cells_edge_reads_the_point_not_the_nodes_blend() {
        // A point half-way between a stand's node and a node with none: by the nodes the stems halve (the 8 km fade); by the
        // cells the stand's own stems times the cell's forest chance — the whole stand where the cell is forest, none where
        // it is not, half where the law gives half.
        let (level, radius) = (level().0, level().1);
        let s = a_stand();
        let mut stands = |_c: crate::fine::points::CellId| {
            [
                (Some(s), Gf::from_f64(0.5)),
                (None, Gf::from_f64(0.5)),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
            ]
        };
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let (i0, j0) = (1_000_000, 2_000_000);
        let mut count = |local: f64, edge: Edge| {
            trees_in(
                (&level, radius),
                face,
                (i0, i0 + 60, j0, j0 + 40),
                &mut stands,
                (&mut |_d| Gf::from_f64(local), edge),
                false,
            )
            .len() as f64
        };
        let expect = s.stems_ha.to_f64() * 60.0 * 40.0 * 4.0 / 10_000.0;
        let near = |got: f64, want: f64| (got - want).abs() < 4.0 * want.sqrt() + 0.05 * want;
        let nodes = count(1.0, Edge::Nodes);
        assert!(
            near(nodes, expect / 2.0),
            "{nodes} by the nodes against {}",
            expect / 2.0
        );
        let cells = count(1.0, Edge::Cells);
        assert!(near(cells, expect), "{cells} by the cells against {expect}");
        let half = count(0.5, Edge::Cells);
        assert!(near(half, expect / 2.0), "{half} at half a chance");
        assert_eq!(count(0.0, Edge::Cells), 0.0);
    }

    #[test]
    fn a_mild_mountain_stand_mixes_its_shade_tolerant_kinds() {
        // Spruce, fir, beech and pine all pass; under a closed canopy (the floor's light 0.2) the shade-tolerant three share the
        // stand by their lives (500 / 350 / 500 years: 37 / 26 / 37 %), pine shaded out (forest_sources.md §9).
        let c = PlantClimate {
            tc_c: Gf::from_f64(-1.8),
            tw_c: Gf::from_f64(16.0),
            gdd0: Gf::from_f64(2_500.0),
            gdd5: Gf::from_f64(1_700.0),
            trees: true,
        };
        let m = mix(&c, Gf::from_f64(0.8), 0, (Gf::from_f64(0.2), PAR));
        let share = |s: Species| m.iter().find(|x| x.0 == s).map_or(0.0, |x| x.1.to_f64());
        assert!((share(Species::Spruce) - 0.37).abs() < 0.01, "{m:?}");
        assert!((share(Species::Fir) - 0.26).abs() < 0.01, "{m:?}");
        assert!((share(Species::Beech) - 0.37).abs() < 0.01, "{m:?}");
        assert!(share(Species::Pine) < 1e-3, "{m:?}");
        // In the open pine (the light-demanding, three times the saplings) holds the largest share: 44 % beside the other
        // three, by its establishment and its life.
        let open = mix(&c, Gf::from_f64(0.8), 0, (Gf::from_f64(1.0), PAR));
        let top = open
            .iter()
            .max_by(|a, b| a.1.to_f64().total_cmp(&b.1.to_f64()))
            .map(|x| (x.0, x.1.to_f64()));
        assert_eq!(top.map(|x| x.0), Some(Species::Pine), "{open:?}");
        assert!((top.map_or(0.0, |x| x.1) - 0.4375).abs() < 1e-3, "{open:?}");
        // A temperate broad-leaved node no European limit passes: the cover law's own type, beech.
        let warm = PlantClimate {
            tc_c: Gf::from_f64(8.0),
            ..c
        };
        assert_eq!(
            mix(
                &warm,
                Gf::ONE,
                TEMPERATE_SUMMERGREEN_BIT,
                (Gf::from_f64(0.2), PAR)
            )
            .first()
            .map(|x| x.0),
            Some(Species::Beech)
        );
    }

    #[test]
    fn the_warm_temperate_forests_hold_holm_oak() {
        // A mild coast (the coldest season 5 °C, GDD5 2 000): well watered under a closed canopy beech shades holm oak out;
        // on dry ground (the water share 0.2: under beech's drought word 0.30, over holm oak's 0.10) holm oak holds it alone;
        // past holm oak's own limit (8 °C) the cover law's warm-temperate evergreen type keeps it.
        let mild = PlantClimate {
            tc_c: Gf::from_f64(5.0),
            tw_c: Gf::from_f64(22.0),
            gdd0: Gf::from_f64(3_500.0),
            gdd5: Gf::from_f64(2_000.0),
            trees: true,
        };
        let wet = mix(&mild, Gf::from_f64(0.8), 0, (Gf::from_f64(0.2), PAR));
        assert_eq!(
            wet.iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![Species::Beech],
            "{wet:?}"
        );
        let dry = mix(&mild, Gf::from_f64(0.2), 0, (Gf::from_f64(0.2), PAR));
        assert_eq!(
            dry.iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![Species::HolmOak],
            "{dry:?}"
        );
        let warm = PlantClimate {
            tc_c: Gf::from_f64(8.0),
            ..mild
        };
        let w = mix(
            &warm,
            Gf::from_f64(0.8),
            WARM_TEMPERATE_EVERGREEN_BIT,
            (Gf::from_f64(0.2), PAR),
        );
        assert_eq!(
            w.iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![Species::HolmOak]
        );
        assert!(mix(&warm, Gf::from_f64(0.8), 0, (Gf::from_f64(0.2), PAR)).is_empty());
    }

    #[test]
    fn the_tropical_stands_carry_the_woodlands_stems() {
        // ★ B307: a dry tropical stand (the home planet's: P − PET −336 mm) beneath its canopy follows the savanna woodlands'
        // k = 2.0 %/yr ÷ 0.17 cm/yr (0.118/cm, against the boreal 0.054): more small stems per canopy tree; the boreal stands
        // keep Fraver's.
        let tropic = PlantClimate {
            tc_c: Gf::from_f64(17.0),
            tw_c: Gf::from_f64(24.0),
            gdd0: Gf::from_f64(7_000.0),
            gdd5: Gf::from_f64(5_200.0),
            trees: true,
        };
        assert!((Zone::Tropical.k_per_cm().to_f64() - 0.1176).abs() < 1e-3);
        assert!((Zone::Boreal.k_per_cm().to_f64() - 0.0541).abs() < 1e-3);
        for cover in [0.1, 0.4, 0.7] {
            let s = stand(
                Gf::from_f64(cover),
                (&tropic, 0),
                Gf::from_f64(0.3),
                (Gf::from_f64(-336.0), PAR),
            )
            .expect("a tropical stand");
            let k = s.zone.k_per_cm();
            let upper = s.upper_stem_cm;
            let beneath = s.stems_ha - s.canopy_ha;
            // The stems ≥ 10 cm: the canopy and the curve's share over 10 cm.
            let five = Gf::from_f64(5.0);
            let tail = (-(k * (upper - five))).exp();
            let over_10 =
                (s.canopy_ha + beneath * ((-(k * five)).exp() - tail) / (Gf::ONE - tail)).to_f64();
            let upper = upper.to_f64();
            eprintln!(
                "TROPICAL cover {cover} top {:.1} m stem {:.0} cm crown {:.1} m canopy {:.0}/ha stems>=5 {:.0}/ha >=10 {:.0}/ha BA {:.1} m2/ha D_c {:.1}",
                s.top_m.to_f64(),
                s.top_stem_cm.to_f64(),
                s.crown_m.to_f64(),
                s.canopy_ha.to_f64(),
                s.stems_ha.to_f64(),
                over_10,
                s.basal_m2_ha.to_f64(),
                upper
            );
            assert_eq!(s.zone, Zone::Tropical);
        }
    }

    #[test]
    fn the_tropical_forests_hold_their_two_kinds() {
        // ★ T4 (B305): a coldest season of 22 °C passes only `global.ins`' tropical gate; under a closed canopy the floor's light
        // (0.2 × 8 MJ) is under the pioneers' 2.5 MJ and the shade-tolerant evergreen holds the stand alone; in an open stand
        // both establish, the evergreen (500 years) ahead of the pioneer (200); dry ground gates neither (no drought word).
        let tropic = PlantClimate {
            tc_c: Gf::from_f64(22.0),
            tw_c: Gf::from_f64(27.0),
            gdd0: Gf::from_f64(9_000.0),
            gdd5: Gf::from_f64(7_000.0),
            trees: true,
        };
        let closed = mix(&tropic, Gf::from_f64(0.9), 0, (Gf::from_f64(0.2), PAR));
        assert_eq!(
            closed.iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![Species::TropicalEvergreen],
            "{closed:?}"
        );
        let open = mix(&tropic, Gf::from_f64(0.05), 0, (Gf::from_f64(0.9), PAR));
        assert_eq!(
            open.iter().map(|x| x.0).collect::<Vec<_>>(),
            vec![Species::TropicalEvergreen, Species::TropicalPioneer],
            "{open:?}"
        );
        let evergreen = open[0].1.to_f64();
        assert!((0.5..0.65).contains(&evergreen), "{evergreen}");
        assert!(limits(Species::TropicalPioneer).zone.broad_leaved());
        let sigma = seed_shadow_sigma_m(Species::TropicalPioneer, Gf::from_f64(30.0)).to_f64();
        assert!((sigma - 33.98).abs() < 0.01, "{sigma}");
    }

    #[test]
    fn the_seed_shadows_keep_the_mean_and_gather_the_trees() {
        // Parents one in ~400 m² on a 16 m level, shadows of σ 10 m: over a patch the intensity's mean is one and it varies
        // (clumps and gaps); a vanishing σ or density leaves it one.
        let radius = Gf::from_f64(6.0e6);
        let n_p: u32 = 1 << 20;
        // A face's edge is a quarter circle: a cell R·(π/2)/n on a side.
        let cell = Gf::from_f64(6.0e6 * std::f64::consts::FRAC_PI_2 / f64::from(n_p));
        let parents = crate::fine::points::Level::new(7, PARENT_LEVEL_ID, n_p).expect("a level");
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let trees = crate::fine::points::Level::new(7, TREE_LEVEL_ID, n_p * 8).expect("a level");
        let (mut sum, mut sum2, mut k) = (0.0, 0.0, 0usize);
        for j in 0..48 {
            for i in 0..48 {
                let c = crate::fine::points::chart_cell(
                    face,
                    8_000_000 + i * 3,
                    8_000_000 + j * 3,
                    (n_p * 8) as i32,
                )
                .expect("a cell");
                let p = trees.candidate(c, 0);
                let d = unit_dir(p.dir);
                let v = cluster_intensity(
                    &parents,
                    (radius, cell),
                    (Gf::from_f64(10.0), Gf::from_f64(1.0 / 400.0)),
                    (face, (c.i / 8), (c.j / 8)),
                    d,
                )
                .to_f64();
                sum += v;
                sum2 += v * v;
                k += 1;
            }
        }
        let mean = sum / k as f64;
        let sd = (sum2 / k as f64 - mean * mean).sqrt();
        assert!((mean - 1.0).abs() < 0.25, "mean {mean}");
        assert!(sd > 0.3, "sd {sd}: no clumps");
        let one = cluster_intensity(
            &parents,
            (radius, cell),
            (Gf::ZERO, Gf::ONE),
            (face, 1, 1),
            [Gf::ONE, Gf::ZERO, Gf::ZERO],
        );
        assert_eq!(one, Gf::ONE);
    }

    #[test]
    fn the_clumped_trees_keep_their_density_and_their_tiles() {
        // A savanna-like stand at a fifth of its cover: clumped, the count stays near the even one, and a rectangle split in
        // two gives the same trees (the parents read over the margin).
        let (level, radius) = (level().0, level().1);
        let s = a_stand();
        let mut stands = |_c: crate::fine::points::CellId| {
            [
                (Some(s), Gf::ONE),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
            ]
        };
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let (i0, j0) = (1_000_000, 2_000_000);
        let mut fifth = |_d: [Gf; 3]| Gf::from_f64(0.2);
        let even = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 200, j0, j0 + 200),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            false,
        );
        let clumped = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 200, j0, j0 + 200),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            true,
        );
        let (a, b) = (even.len() as f64, clumped.len() as f64);
        assert!((b - a).abs() < 0.25 * a, "{b} clumped against {a} even");
        let mut halves = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 90, j0, j0 + 200),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            true,
        );
        halves.extend(trees_in(
            (&level, radius),
            face,
            (i0 + 90, i0 + 200, j0, j0 + 200),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            true,
        ));
        let key = |t: &Tree| (t.cell, t.k);
        let mut x: Vec<_> = clumped.iter().map(key).collect();
        let mut y: Vec<_> = halves.iter().map(key).collect();
        x.sort();
        y.sort();
        assert_eq!(x, y);
    }

    /// The sorted identities and facts of a rectangle's trees (a whole answer, compared whole).
    fn answer(trees: &[Tree]) -> Vec<String> {
        let mut out: Vec<String> = trees.iter().map(|t| format!("{t:?}")).collect();
        out.sort();
        out
    }

    /// ★ B388: the ruled sums give one answer for any split, though the rectangle's two sides stand under stands of different
    /// heights — today's margin, the rectangle's own widest shadow, is the narrower side's in one half.
    #[test]
    fn the_exact_trees_split_alike_under_stands_of_two_heights() {
        let (level, radius) = (level().0, level().1);
        let low = a_stand();
        let tall = stand(
            Gf::from_f64(0.8),
            (&boreal(), COOL_TEMPERATE_CONIFER_BIT | BOREAL_EVERGREEN_BIT),
            Gf::from_f64(0.8),
            (Gf::from_f64(2_000.0), PAR),
        )
        .expect("a stand");
        assert!(tall.top_m > low.top_m);
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let (i0, j0) = (1_000_000, 2_000_000);
        let mut stands = |c: crate::fine::points::CellId| {
            [
                (Some(if c.i >= i0 + 120 { tall } else { low }), Gf::ONE),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
                (None, Gf::ZERO),
            ]
        };
        let mut fifth = |_d: [Gf; 3]| Gf::from_f64(0.2);
        let whole = trees_in_exact(
            (&level, radius),
            face,
            (i0, i0 + 160, j0, j0 + 60),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            true,
        );
        let mut halves = trees_in_exact(
            (&level, radius),
            face,
            (i0, i0 + 100, j0, j0 + 60),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            true,
        );
        halves.extend(trees_in_exact(
            (&level, radius),
            face,
            (i0 + 100, i0 + 160, j0, j0 + 60),
            &mut stands,
            (&mut fifth, Edge::Nodes),
            true,
        ));
        assert!(!whole.is_empty());
        assert_eq!(answer(&whole), answer(&halves));
    }

    /// ★ B388: a rectangle on a face's edge reads the seed shadows of the parents across it (today's reads its own face's only).
    #[test]
    fn the_exact_shadows_cross_a_face_edge() {
        let (level, radius) = (level().0, level().1);
        let n = level.cells_per_edge() as i32;
        let s = a_stand();
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let j0 = 2_000_000;
        let rect = (n - 40, n, j0, j0 + 40);
        let run = |exact: bool, beyond: bool| {
            let mut stands = |c: crate::fine::points::CellId| {
                let here = beyond || c.face == face.index();
                [
                    (here.then_some(s), Gf::ONE),
                    (None, Gf::ZERO),
                    (None, Gf::ZERO),
                    (None, Gf::ZERO),
                ]
            };
            let mut fifth = |_d: [Gf; 3]| Gf::from_f64(0.2);
            let f = if exact { trees_in_exact } else { trees_in };
            answer(&f(
                (&level, radius),
                face,
                rect,
                &mut stands,
                (&mut fifth, Edge::Nodes),
                true,
            ))
        };
        assert_eq!(
            run(false, true),
            run(false, false),
            "today's: the other face unread"
        );
        assert_ne!(
            run(true, true),
            run(true, false),
            "the ruled: the other face's parents count"
        );
    }

    /// ★ B388: a bucket past a face edge is its partner face's, none past a corner; today's names itself.
    #[test]
    fn a_bucket_past_a_face_edge_is_its_partners() {
        let n = 1 << 22;
        let across = Shadows {
            across: Some(n),
            exact: true,
            ..Shadows::default()
        };
        let inside = across.bucket_key((2, 5, 7));
        assert_eq!(inside, Some((2, 5, 7)));
        let past = across.bucket_key((2, -1, 7)).expect("a partner");
        assert_ne!(past.0, 2);
        assert_eq!(across.bucket_key((2, -1, -1)), None);
        assert_eq!(Shadows::default().bucket_key((2, -1, 7)), Some((2, -1, 7)));
        assert_eq!(Shadows::default().bucket_key((9, 0, 0)), Some((9, 0, 0)));
        assert_eq!(across.bucket_key((9, 0, 0)), None, "no such face");
    }

    /// ★ B388: the widest shadow any stand casts is the vertebrate-dispersed class's median over √(2 ln 2) — wider than the
    /// wind class at Klein's tallest top.
    #[test]
    fn the_widest_shadow_bounds_every_class() {
        let bound = widest_shadow_bound_m();
        assert!(
            (bound.to_f64() - VERTEBRATE_SHADOW_MEDIAN_M / (2.0 * std::f64::consts::LN_2).sqrt())
                .abs()
                < 1e-9
        );
        let (tallest, _) = top_height_m(Gf::from_f64(KLEIN_DOMAIN_MM));
        assert!(seed_shadow_sigma_m(Species::Spruce, tallest) <= bound);
    }
}
