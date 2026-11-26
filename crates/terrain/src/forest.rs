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
}

impl Zone {
    /// Jucker's `(α, β)` for the zone.
    #[must_use]
    pub fn jucker(self) -> (f64, f64) {
        match self {
            Zone::Boreal => (1.430, 0.649),
            Zone::Temperate => (0.974, 0.748),
            Zone::Broadleaf => (0.694, 0.730),
        }
    }
}

/// The trees the packs draw, by LPJ-GUESS 3.0's `europe.ins` species.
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

/// The shade groups (LPJ-GUESS 3.0 [S]): tolerant, intermediate.
const TOLERANT: (f64, f64, f64) = (0.05, 3.0, 0.35);
const INTERMEDIATE: (f64, f64, f64) = (0.15, 7.0, 2.0);

/// The species' laws, in the old-growth order (the shade-tolerant first).
pub const SPECIES: [(Species, Limits); 5] = [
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
];

/// The laws of a species.
#[must_use]
pub fn limits(species: Species) -> Limits {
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
    let k = Gf::from_f64(FRAVER_MORTALITY_YR / FRAVER_GROWTH_CM_YR);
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

// ---- THE TREES' PLACES (T1a) ----------------------------------------------------------------------------------------------

/// ★ THE TREES' POINT LEVEL: the hashed Matérn II points (`crate::fine::points`, B83) at the 2 m rung, under their own salt byte
/// (never a fine level's): at most about one candidate tree a 2 m cell, the hard core `cell/√π` a geometric least spacing (the
/// crowns overlap as the Boolean law counts, never held apart).
pub const TREE_RUNG: u8 = 1;
/// 2⁸⁰ exactly (a Matérn radius's fraction bits).
const TWO_POW_80: f64 = 1_208_925_819_614_629_174_706_176.0;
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
fn unit_dir(d: [vd_recipe::Gi; 3]) -> [Gf; 3] {
    let unit = Gf::from_i64(1i64 << vd_recipe::bend::DIR_BITS);
    let v = d.map(|x| Gf::from_i64(x.raw()) / unit);
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / len)
}

/// ★ THE TREE AT A KEPT POINT, its stands `stands` the four nodes round it with their weights (the bilinear shares, summing to
/// one; a node with no stand counts as none), `local` the point's own share of its stand's cover (the ground's: nought on bare
/// rock, water or the river's ground), `cell_m2` the area a kept point stands for. The stand's stems a hectare (the weighted mean)
/// times the cell's area is the point's chance; the tree takes ONE of the four stands by its own draw on the weights, so a
/// stand's edge is a mixing over the nodes' spacing, never a line (B233); its size by that stand's steady curve.
#[must_use]
pub fn tree_at(
    c: &crate::fine::points::Candidate,
    stands: &[(Option<Stand>, Gf); 4],
    local: Gf,
    cell_m2: Gf,
) -> Option<Tree> {
    let stems = stands.iter().fold(Gf::ZERO, |a, (s, w)| {
        a + s.map_or(Gf::ZERO, |s| s.stems_ha) * *w
    });
    let chance = stems / Gf::from_i64(10_000) * cell_m2 * local.clamp(Gf::ZERO, Gf::ONE);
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
        let k = Gf::from_f64(FRAVER_MORTALITY_YR / FRAVER_GROWTH_CM_YR);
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
        crown_m: crown_m(height_m, stem_cm, zone),
        dead: draw(c.priority, 4) < stand.snags_ha / stand.stems_ha,
        turn: draw(c.priority, 5),
    })
}

/// ★ THE TREES OF A RECTANGLE of the trees' level (`face`, cells `i0..i1` × `j0..j1`): every kept point's tree by [`tree_at`],
/// `stands_at` giving the four stands round a point's cell with their weights ([`nodes_around`]), `local_at` the point's own
/// share. Every host,
/// every tile, the same trees: the points are the level's (B83), the draws the candidate's own priority.
#[must_use]
pub fn trees_in(
    (level, radius_m): (&crate::fine::points::Level, Gf),
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    stands_at: &mut dyn FnMut(crate::fine::points::CellId) -> [(Option<Stand>, Gf); 4],
    local_at: &dyn Fn([Gf; 3]) -> Gf,
) -> Vec<Tree> {
    let mut cache: std::collections::BTreeMap<
        crate::fine::points::CellId,
        [crate::fine::points::Candidate; 4],
    > = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for j in j0..j1 {
        for i in i0..i1 {
            let Some(cell) =
                crate::fine::points::chart_cell(face, i, j, level.cells_per_edge() as i32)
            else {
                continue;
            };
            let r2 = level.radius2(cell);
            // The cell's area at 80 fraction bits is π·r²; in metres² on the body's unit sphere scaled by the caller below.
            let candidates = level.candidates(cell);
            for c in candidates {
                let mut at = |q: crate::fine::points::CellId| {
                    *cache.entry(q).or_insert_with(|| level.candidates(q))
                };
                if !level.kept_with(&c, &mut at) {
                    continue;
                }
                let dir = unit_dir(c.dir);
                // The area a kept point stands for: the cell's (π·r², r² its Matérn radius on the unit sphere, times the
                // body's radius squared) over the points Matérn keeps a cell, `1 − e^(−4)` at four candidates.
                // (r² at 80 fraction bits: a 2 m cell's is ~10¹¹ units there, so it is read whole, never shifted down.)
                let unit_r2 = Gf::from_f64(r2 as f64) / Gf::from_f64(TWO_POW_80);
                let area = Gf::from_f64(std::f64::consts::PI) * unit_r2 * radius_m * radius_m
                    / (Gf::ONE - Gf::from_i64(-4).exp());
                if let Some(t) = tree_at(&c, &stands_at(c.cell), local_at(dir), area) {
                    out.push(t);
                }
            }
        }
    }
    out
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
        let local = |_d: [Gf; 3]| Gf::ONE;
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let (i0, j0) = (1_000_000, 2_000_000);
        let whole = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 60, j0, j0 + 40),
            &mut stands,
            &local,
        );
        // Twice the same; split along i into two tiles, the same trees.
        assert_eq!(
            whole,
            trees_in(
                (&level, radius),
                face,
                (i0, i0 + 60, j0, j0 + 40),
                &mut stands,
                &local
            )
        );
        let mut halves = trees_in(
            (&level, radius),
            face,
            (i0, i0 + 25, j0, j0 + 40),
            &mut stands,
            &local,
        );
        halves.extend(trees_in(
            (&level, radius),
            face,
            (i0 + 25, i0 + 60, j0, j0 + 40),
            &mut stands,
            &local,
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
                &|_d| Gf::ZERO
            )
            .is_empty()
        );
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
}
