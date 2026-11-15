//! ★ THE FOREST FLOOR BY ITS LAWS — A BENCH (rulings B230 item 1, B232's litter kinds, B239 item 2; the ground-kinds study
//! `docs/investigation/2026-11-11/ground_kinds_by_law.md` G1–G7 and §4, the moss study `docs/investigation/2026-11-11/
//! moss_lichen_sources.md` §3, Tier 1). What lies on a node's DRY SOIL seen from above once the crowns are taken away (B227:
//! no canopy is imitated): the fallen broad leaves, the fallen needles, the feather-moss carpet, the form's own living ground
//! cover (the grass, the tundra's mat) and the bare soil — shares summing to one, from fields both hosts hold (the row's rain,
//! runoff and air, the climate record's seasons, BIOME1's kept types, Cai's green share). NOTHING DRAWS IT YET: the bench
//! (`crates/bins/examples/floor_bench.rs`) maps it on the stored home planet.
//!
//! **WHY HERE, UNDER THE FLOAT FENCE.** The floor's composition is a node fact that every coarser rung must fold from (B227),
//! and from the rows up the planet's shard folds the far shares (B178 Q5) — so the server will compute these shares as every
//! client does: one function, both hosts, [`Gf`] (SL10), beside the cover law it reads.
//!
//! **THE LAWS** (each constant below with its source; [S] read at source, [2] second-hand, [M] from memory, to be read before
//! any build):
//! - **G1 THE CANOPY'S LEAF AREA** — Beer's gap at Cai's own extinction: `f = 1 − e^(−k·LAI)`, so `LAI = −ln(1 − f)/k`
//!   ([`leaf_area`], `super::CAI_K` = 0.5 [S] code).
//! - **G2 THE LEAVES' FALL** — a steady canopy sheds its leaf area at its turnover rate `τ` a year ([`Leaves`]).
//! - **G3 THE DECAY** — Meentemeyer 1978's first-year loss on the actual evapotranspiration and the litter's lignin
//!   ([`first_year_loss`]), `k = −ln(1 − Y)` ([`decay`]); the AET is the row's `P − Q` (its rain less its Turc–Pike runoff).
//! - **G4/G5 THE STEADY MASS AND ITS COVER** — Olson 1963's `M = L/k` and Gregory 1982's random overlap `c = 1 − e^(−A_m·M)`
//!   with the litter's area per mass the leaf's: the leaf mass per area cancels and the cover reads ONE index,
//!   `Λ = LAI·τ/k`, `c = 1 − e^(−Λ)` ([`litter_index`], [`cover_of`]).
//! - **G6 THE FLOOR'S LIGHT** — Beer at the floor, `T = 1 − f` ([`floor_transmittance`]).
//! - **TIER 1 MOSS (M1–M3)** — the feather mosses persist where the floor's light over the snow-free season passes their light
//!   compensation (a linear light response's carbon balance: the mean light over the seasons the moss works in against
//!   `I_c`; [`moss_persists`]); where they persist they close over the ground the broad-leaf litter leaves (M2's steady state);
//!   their water is met by BIOME1's own limits on the needle-leaved types (α ≥ 0.65–0.75, M3), so the moss's domain is a node
//!   that keeps a needle-leaved type.
//! - **G7 THE ORDER** ([`stack`]) — broad-leaf litter SMOTHERS the moss (Jean et al. 2019 [S]: moss 12.5 % under birch where
//!   broad-leaf litter covers 95.5 %, 94.3 % under spruce; Startsev et al. 2008 [2]); needles do NOT (the moss grows through
//!   them): broad-leaf litter on top, then the moss, then the needles, then the soil.
//!
//! **Example.** A boreal spruce node: green share 0.70 (LAI 2.41), AET 350 mm, needles of 23 % lignin turning over every
//! three years — Meentemeyer gives a 20 % first-year loss (`k` 0.23), the needles' index is 3.5 and they would cover 97 % of
//! the floor; the floor passes 30 % of a 160 W/m² snow-free season's light, ~98 µmol/m²/s against the moss's 14 — so the moss
//! persists and the floor reads moss whole, the needles lying in it.

use super::{CAI_K, LifeForm, PLANT_TYPE_COUNT, PPFD_MOL_J};
use crate::gf::Gf;

// ---- THE CONSTANTS ------------------------------------------------------------------------------------------------------

/// ★ MEENTEMEYER 1978 (Ecology 59(3), 465–472, p. 468, read at source [S]): the first year's weight loss of foliage litter,
/// `Y₁ = −1.31369 + 0.05350·X₁ + 0.18472·X₂` (%), `X₁` the annual AET (mm), `X₂` the AET over the lignin (%); R² 0.70 over
/// five stations (Coweeta, H. J. Andrews, Moor House, Hardangervidda, Oak Ridge) ...
pub const MEENTEMEYER_A: f64 = -1.313_69;
pub const MEENTEMEYER_B: f64 = 0.053_50;
pub const MEENTEMEYER_C: f64 = 0.184_72;
/// ... whose AET spanned 343–797 mm (his Table 2; the AET by a water budget over 300 mm of root zone): a READING of where the
/// law is fitted, never a bound applied (B23) — the bench counts the forest outside it.
pub const MEENTEMEYER_AET_LO_MM: f64 = 343.0;
pub const MEENTEMEYER_AET_HI_MM: f64 = 797.0;

/// ★ THE LEAVES' TURNOVER, a year (G2): LPJ-GUESS's global plant types' `turnover_leaf` (the global parameter file
/// `global.ins`, EC-Earth3's copy, read at source [S]; a model's parameter set, Sitch et al. 2003 and Smith et al. 2014 its
/// sources): the tropical broad-leaved evergreen (TrBE) 0.5 ...
pub const TURNOVER_TROPICAL_EVERGREEN: f64 = 0.5;
/// ... the temperate broad-leaved evergreen (TeBE), the temperate and boreal needle-leaved evergreens (TeNE, BNE) 0.33 ...
pub const TURNOVER_EVERGREEN: f64 = 0.33;
/// ... and every summergreen and raingreen type (the `summergreen` group, TrBR) 1: the whole canopy falls once a year.
pub const TURNOVER_SEASONAL: f64 = 1.0;

/// ★ THE LITTER'S LIGNIN, % of its dry mass (G3): LIDET's standard foliage litters (Parton et al. 2007, Science 315, 361;
/// Harmon et al. 2009) — broad leaves the mean of *Drypetes glauca* 10.9, *Acer saccharum* 15.9 and *Quercus prinus* 23.5;
/// needles the mean of *Pinus resinosa* 19.2 and *Thuja plicata* 26.7. [M] — the values from memory, to be read at source
/// before any build (the study's R2). A NAMED Earth calibration (B176 Q2).
pub const LIGNIN_BROADLEAF_PCT: f64 = (10.9 + 15.9 + 23.5) / 3.0;
pub const LIGNIN_NEEDLE_PCT: f64 = (19.2 + 26.7) / 2.0;

/// ★ THE FEATHER MOSS'S LIGHT COMPENSATION, µmol photons m⁻² s⁻¹ (M1): *Pleurozium schreberi*, 14 ± 0.97 (n 36), Kangas,
/// Maanavilja, Hájek, Juurola et al. 2014 (Ecology and Evolution 4(4), 381–396, Table 3b: undrained southern-boreal spruce
/// swamp forests, July; `A = 0` on the initial part of the A/PPFD curve, measured near 22 °C), read at source [S].
/// *Hylocomium splendens* read 8.8 (n 2): *Pleurozium*'s is the binding one. A NAMED Earth calibration (B176 Q2).
pub const MOSS_COMPENSATION_UMOL: f64 = 14.0;

// ---- THE KEPT TYPES' LEAVES -----------------------------------------------------------------------------------------------

/// How a type's canopy sheds its leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Habit {
    /// Leaves live over a year; the canopy turns over slowly.
    Evergreen,
    /// The canopy falls in the cold season.
    Summergreen,
    /// The canopy falls in the dry season.
    Raingreen,
}

/// ★ A TREE TYPE'S LEAVES (G2, G3, G7): needles or broad leaves, the habit, the canopy's turnover a year, the litter's lignin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaves {
    pub needle: bool,
    pub habit: Habit,
    pub turnover_per_yr: f64,
    pub lignin_pct: f64,
}

const fn broad(habit: Habit, turnover_per_yr: f64) -> Option<Leaves> {
    Some(Leaves {
        needle: false,
        habit,
        turnover_per_yr,
        lignin_pct: LIGNIN_BROADLEAF_PCT,
    })
}

const fn needles(habit: Habit, turnover_per_yr: f64) -> Option<Leaves> {
    Some(Leaves {
        needle: true,
        habit,
        turnover_per_yr,
        lignin_pct: LIGNIN_NEEDLE_PCT,
    })
}

/// ★ EACH BIOME1 TREE TYPE'S LEAVES, in `super::PLANT_TYPE_COUNT`'s order (`None` for the shrubs, grasses and the polar
/// desert, whose floors no litter law reads: G11, the shrubs' crowns are assets). The BOREAL SUMMERGREEN type joins *Larix*
/// with *Betula* and *Populus*; the game reads it as a conifer (`PLANT_TYPES`' form), so its leaves are the larch's
/// summergreen needles — a STATED choice [M]: the birch's broad litter in it is not modelled (registered).
pub const LEAVES: [Option<Leaves>; PLANT_TYPE_COUNT] = [
    broad(Habit::Evergreen, TURNOVER_TROPICAL_EVERGREEN), // tropical evergreen (TrBE)
    broad(Habit::Raingreen, TURNOVER_SEASONAL),           // tropical raingreen (TrBR)
    broad(Habit::Evergreen, TURNOVER_EVERGREEN),          // warm-temperate evergreen (TeBE)
    broad(Habit::Summergreen, TURNOVER_SEASONAL),         // temperate summergreen (TeBS)
    needles(Habit::Evergreen, TURNOVER_EVERGREEN),        // cool-temperate conifer (TeNE)
    needles(Habit::Evergreen, TURNOVER_EVERGREEN),        // boreal evergreen conifer (BNE)
    needles(Habit::Summergreen, TURNOVER_SEASONAL),       // boreal summergreen (BNS, the larch)
    None,                                                 // sclerophyll / succulent
    None,                                                 // warm grass / shrub
    None,                                                 // cool grass / shrub
    None,                                                 // cold grass / shrub
    None,                                                 // hot desert shrub
    None,                                                 // cold desert shrub
    None,                                                 // polar desert
];

// ---- THE LAWS -------------------------------------------------------------------------------------------------------------

/// ★ G1: the canopy's leaf area index of a green share `f` (Beer's gap at `super::CAI_K`); `None` where no gap is left
/// (`f ≥ 1`: the index unbounded), nought for no green.
#[must_use]
pub fn leaf_area(green: Gf) -> Option<Gf> {
    if green >= Gf::ONE {
        return None;
    }
    if green <= Gf::ZERO {
        return Some(Gf::ZERO);
    }
    Some(-(Gf::ONE - green).ln() / Gf::from_f64(CAI_K))
}

/// ★ G3: Meentemeyer's first year's loss, as a FRACTION of the litter's mass, at `aet_mm` of actual evapotranspiration and
/// `lignin_pct` of lignin — the law as published, negative under ~21 mm and past one over ~1 550 mm (outside its data:
/// [`decay`] names both ends).
#[must_use]
pub fn first_year_loss(aet_mm: Gf, lignin_pct: Gf) -> Gf {
    (Gf::from_f64(MEENTEMEYER_A)
        + Gf::from_f64(MEENTEMEYER_B) * aet_mm
        + Gf::from_f64(MEENTEMEYER_C) * aet_mm / lignin_pct)
        / Gf::from_i64(100)
}

/// The litter's decay by Olson's single exponential, from its first year's loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decay {
    /// No loss (`Y ≤ 0`): the litter is never taken away.
    Never,
    /// `k = −ln(1 − Y)` a year.
    Rate(Gf),
    /// The whole year's litter gone within its year (`Y ≥ 1`).
    WithinTheYear,
}

/// ★ G3/G4: Olson's decay rate of a first year's loss `y` (a fraction).
#[must_use]
pub fn decay(y: Gf) -> Decay {
    if y <= Gf::ZERO {
        Decay::Never
    } else if y >= Gf::ONE {
        Decay::WithinTheYear
    } else {
        Decay::Rate(-(Gf::ONE - y).ln())
    }
}

/// A litter's cover index `Λ`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Index {
    Finite(Gf),
    /// The litter piles without end (no decay, or no gap in the canopy).
    Unbounded,
}

impl Index {
    /// Two litters falling on one floor: their indexes add (random overlap).
    #[must_use]
    pub fn plus(self, other: Index) -> Index {
        match (self, other) {
            (Index::Finite(a), Index::Finite(b)) => Index::Finite(a + b),
            _ => Index::Unbounded,
        }
    }
}

/// ★ G4/G5: the cover index `Λ = LAI·τ/k` of a canopy of leaf area `lai` (`None`: unbounded) turning over `turnover_per_yr`
/// a year under `decay`.
#[must_use]
pub fn litter_index(lai: Option<Gf>, turnover_per_yr: Gf, decay: Decay) -> Index {
    match (lai, decay) {
        (Some(l), _) if l <= Gf::ZERO => Index::Finite(Gf::ZERO),
        (_, Decay::WithinTheYear) => Index::Finite(Gf::ZERO),
        (None, _) | (_, Decay::Never) => Index::Unbounded,
        (Some(l), Decay::Rate(k)) => Index::Finite(l * turnover_per_yr / k),
    }
}

/// ★ G5: Gregory's random-overlap cover of an index.
#[must_use]
pub fn cover_of(index: Index) -> Gf {
    match index {
        Index::Finite(l) => Gf::ONE - (-l).exp(),
        Index::Unbounded => Gf::ONE,
    }
}

/// ★ G6: the share of the light the canopy of green share `green` passes to the floor (Beer at Cai's `k`, whose gap seen from
/// above is `1 − fAPAR`).
#[must_use]
pub fn floor_transmittance(green: Gf) -> Gf {
    (Gf::ONE - green).greater(Gf::ZERO)
}

/// ★ THE MOSS'S WORKING SEASONS' SUNLIGHT (M1): the seasons whose air (`air_k`, K) passes 0 °C — the game's snow rule (B221's
/// bucket holds a frozen season's water as snow and releases it in the first thawed season, so a thawed season's ground is
/// free of it) — their surface sunlight `sun_w_m2` (the day's mean, W/m²).
#[must_use]
pub fn active_sun(air_k: &[Gf], sun_w_m2: &[Gf]) -> Vec<Gf> {
    let zero_c = Gf::from_f64(273.15);
    air_k
        .iter()
        .zip(sun_w_m2)
        .filter(|(t, _)| **t > zero_c)
        .map(|(_, s)| *s)
        .collect()
}

/// ★ M1: the floor's mean photon flux over the moss's working seasons, µmol m⁻² s⁻¹, under a canopy passing `transmit` of
/// the light; `None` with no working season.
#[must_use]
pub fn floor_par_umol(transmit: Gf, active_sun_w_m2: &[Gf]) -> Option<Gf> {
    if active_sun_w_m2.is_empty() {
        return None;
    }
    let sum = active_sun_w_m2.iter().fold(Gf::ZERO, |a, s| a + *s);
    let mean = sum / Gf::from_i64(active_sun_w_m2.len() as i64);
    Some(transmit * mean * Gf::from_f64(PPFD_MOL_J) * Gf::from_i64(1_000_000))
}

/// ★ M1: the feather moss persists where the floor's mean light over its working seasons passes its compensation (a linear
/// light response gains carbon over those seasons only above it; the day's mean flux is what that balance reads).
#[must_use]
pub fn moss_persists(transmit: Gf, active_sun_w_m2: &[Gf]) -> bool {
    floor_par_umol(transmit, active_sun_w_m2)
        .is_some_and(|par| par > Gf::from_f64(MOSS_COMPENSATION_UMOL))
}

/// ★ THE FALLEN LEAVES OF A NODE'S KEPT TREES: the canopy's leaf area, each leaf kind's cover index and whether a
/// needle-leaved type is kept (the moss's domain, M3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Litter {
    /// `None`: no gap in the canopy.
    pub lai: Option<Gf>,
    pub broad: Index,
    pub needle: Index,
    pub moss_domain: bool,
}

/// ★ G1–G5 OVER THE KEPT TYPES: each kept tree type takes an equal share of the canopy's leaf area (BIOME1 names its
/// co-dominant types without shares — a STATED choice), its leaves fall at its turnover and decay by its lignin at the node's
/// AET; the broad leaves' and the needles' indexes sum over their types. `None` where no tree type is kept.
#[must_use]
pub fn litter(kept: u16, green: Gf, aet_mm: Gf) -> Option<Litter> {
    let trees: Vec<Leaves> = LEAVES
        .iter()
        .enumerate()
        .filter(|(i, _)| kept & (1 << i) != 0)
        .filter_map(|(_, l)| *l)
        .collect();
    if trees.is_empty() {
        return None;
    }
    let lai = leaf_area(green);
    let share = lai.map(|l| l / Gf::from_i64(trees.len() as i64));
    let (mut broad, mut needle) = (Index::Finite(Gf::ZERO), Index::Finite(Gf::ZERO));
    for t in &trees {
        let d = decay(first_year_loss(aet_mm, Gf::from_f64(t.lignin_pct)));
        let i = litter_index(share, Gf::from_f64(t.turnover_per_yr), d);
        if t.needle {
            needle = needle.plus(i);
        } else {
            broad = broad.plus(i);
        }
    }
    Some(Litter {
        lai,
        broad,
        needle,
        moss_domain: trees.iter().any(|t| t.needle),
    })
}

/// ★ THE FLOOR'S SHARES OF A NODE'S DRY SOIL (summing to one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    pub broadleaf_litter: Gf,
    pub needle_litter: Gf,
    pub moss: Gf,
    /// The form's own living ground cover: the grass's, the tundra's mat.
    pub living: Gf,
    pub soil: Gf,
}

impl Floor {
    /// The floor of bare soil.
    pub const SOIL: Floor = Floor {
        broadleaf_litter: Gf::ZERO,
        needle_litter: Gf::ZERO,
        moss: Gf::ZERO,
        living: Gf::ZERO,
        soil: Gf::ONE,
    };
}

/// ★ G7, THE ORDER SEEN FROM ABOVE: the broad-leaf litter of index `broad` on top, then the moss over all the ground it leaves
/// where `moss` persists, then the needles of index `needle` where no moss stands, then the soil.
#[must_use]
pub fn stack(broad: Index, needle: Index, moss: bool) -> Floor {
    let b = cover_of(broad);
    let open = Gf::ONE - b;
    let (m, n) = if moss {
        (open, Gf::ZERO)
    } else {
        (Gf::ZERO, open * cover_of(needle))
    };
    Floor {
        broadleaf_litter: b,
        needle_litter: n,
        moss: m,
        living: Gf::ZERO,
        soil: open - m - n,
    }
}

/// ★ THE FLOOR OF A NODE: its life form, BIOME1's kept types ([`super::kept_types`]), its green share (`super::fapar_max`),
/// its AET (mm a year) and whether the feather moss's light passes ([`moss_persists`]). The forests' floors by G1–G7; the
/// grass and the tundra their living cover on their green share, the soil the rest (thatch OUT until fire and grazing laws,
/// G11); the scrub's and the desert's shrubs are crowns (assets), their floor the soil; the bare form's the soil.
#[must_use]
pub fn floor(form: LifeForm, kept: u16, green: Gf, aet_mm: Gf, moss_light: bool) -> Floor {
    match form {
        LifeForm::Broadleaf | LifeForm::Conifer => litter(kept, green, aet_mm)
            .map_or(Floor::SOIL, |l| {
                stack(l.broad, l.needle, l.moss_domain && moss_light)
            }),
        LifeForm::Grass | LifeForm::Tundra => {
            let living = green.greater(Gf::ZERO).lesser(Gf::ONE);
            Floor {
                living,
                soil: Gf::ONE - living,
                ..Floor::SOIL
            }
        }
        LifeForm::Bare | LifeForm::Desert | LifeForm::Scrub => Floor::SOIL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::substance::{PlantClimate, kept_types, life_form, plant_type};

    const BENE: u16 = 1 << 5; // boreal evergreen conifer
    const TEBS: u16 = 1 << 3; // temperate summergreen
    const TRBE: u16 = 1; // tropical evergreen

    fn g(v: f64) -> Gf {
        Gf::from_f64(v)
    }

    fn close(a: Gf, b: f64, tol: f64) {
        assert!((a.to_f64() - b).abs() < tol, "{} against {b}", a.to_f64());
    }

    fn sum(f: &Floor) -> f64 {
        (f.broadleaf_litter + f.needle_litter + f.moss + f.living + f.soil).to_f64()
    }

    #[test]
    fn the_leaf_area_inverts_beers_gap() {
        for lai in [0.5, 1.0, 2.41, 3.67, 6.0] {
            let f = Gf::ONE - (g(-CAI_K * lai)).exp();
            close(leaf_area(f).expect("a gap"), lai, 1e-9);
        }
        assert_eq!(leaf_area(Gf::ZERO), Some(Gf::ZERO));
        assert_eq!(leaf_area(g(-0.1)), Some(Gf::ZERO));
        assert_eq!(leaf_area(Gf::ONE), None);
    }

    #[test]
    fn meentemeyer_answers_his_published_form() {
        // The study's temperate row: AET 550 mm, lignin 20 % → 33.2 %, k 0.40.
        let y = first_year_loss(g(550.0), g(20.0));
        close(
            y,
            (-1.313_69 + 0.0535 * 550.0 + 0.184_72 * 550.0 / 20.0) / 100.0,
            1e-12,
        );
        close(y, 0.332, 0.001);
        let Decay::Rate(k) = decay(y) else {
            panic!("a rate")
        };
        close(k, 0.403, 0.001);
        // His Coweeta station (AET 713 mm, foliage lignin 18.6 %): the law 43.9 % (measured 51.0, a reading).
        close(first_year_loss(g(713.0), g(18.6)), 0.4391, 0.0001);
        // The law's two ends outside its data.
        assert_eq!(decay(first_year_loss(g(10.0), g(20.0))), Decay::Never);
        assert_eq!(
            decay(first_year_loss(g(2_000.0), g(20.0))),
            Decay::WithinTheYear
        );
        assert_eq!(decay(Gf::ZERO), Decay::Never);
        assert_eq!(decay(Gf::ONE), Decay::WithinTheYear);
    }

    #[test]
    fn the_litter_cover_is_the_random_overlap_of_its_index() {
        let k = Decay::Rate(g(0.4));
        let i = litter_index(Some(g(3.67)), g(1.0), k);
        assert_eq!(i, Index::Finite(g(3.67) / g(0.4)));
        close(
            cover_of(i),
            (Gf::ONE - (-(g(3.67) / g(0.4))).exp()).to_f64(),
            1e-12,
        );
        assert_eq!(
            litter_index(Some(Gf::ZERO), g(1.0), Decay::Never),
            Index::Finite(Gf::ZERO)
        );
        assert_eq!(
            litter_index(Some(g(2.0)), g(1.0), Decay::WithinTheYear),
            Index::Finite(Gf::ZERO)
        );
        assert_eq!(litter_index(None, g(1.0), k), Index::Unbounded);
        assert_eq!(
            litter_index(Some(g(2.0)), g(1.0), Decay::Never),
            Index::Unbounded
        );
        assert_eq!(cover_of(Index::Unbounded), Gf::ONE);
        assert_eq!(cover_of(Index::Finite(Gf::ZERO)), Gf::ZERO);
        assert_eq!(
            Index::Finite(g(1.0)).plus(Index::Finite(g(2.0))),
            Index::Finite(g(3.0))
        );
        assert_eq!(
            Index::Finite(g(1.0)).plus(Index::Unbounded),
            Index::Unbounded
        );
    }

    #[test]
    fn the_moss_persists_where_its_floor_light_passes_compensation() {
        // 160 W/m² a day's mean is ~326 µmol/m²/s; a canopy passing 0.3 leaves ~98, over the moss's 14.
        let air = [g(260.0), g(280.0), g(285.0), g(270.0)];
        let sun = [g(20.0), g(150.0), g(170.0), g(40.0)];
        let warm = active_sun(&air, &sun);
        assert_eq!(warm, vec![g(150.0), g(170.0)]);
        close(
            floor_par_umol(g(0.3), &warm).expect("a working season"),
            0.3 * 160.0 * 2.04,
            1e-9,
        );
        assert!(moss_persists(g(0.3), &warm));
        // Deep shade: 4 % of the light, ~13 µmol, under the compensation.
        assert!(!moss_persists(g(0.04), &warm));
        // No working season: no moss.
        assert_eq!(floor_par_umol(g(1.0), &[]), None);
        assert!(!moss_persists(
            g(1.0),
            &active_sun(&[g(250.0)], &[g(300.0)])
        ));
        assert_eq!(floor_transmittance(g(0.7)), Gf::ONE - g(0.7));
        assert_eq!(floor_transmittance(g(1.2)), Gf::ZERO);
    }

    #[test]
    fn the_temperate_summergreen_floor_closes_under_its_broad_leaves() {
        // The study's row: f 0.84, AET 550 → Λ ≈ 8.8 (its 9.1 at lignin 20 %), the floor broad-leaf litter whole.
        let f = floor(LifeForm::Broadleaf, TEBS, g(0.84), g(550.0), true);
        assert!(f.broadleaf_litter.to_f64() > 0.999, "{f:?}");
        assert_eq!(f.moss, Gf::ZERO); // no needle-leaved type: outside the moss's domain
        assert_eq!(f.needle_litter, Gf::ZERO);
        close(Gf::from_f64(sum(&f)), 1.0, 1e-12);
        // The tropical evergreen: fast decay leaves the floor patchy — Λ = 4.61·0.5/1.75 ≈ 1.3, ~27 % soil (the study's 15 %
        // at a 1.5-year life and 20 % lignin).
        let t = floor(LifeForm::Broadleaf, TRBE, g(0.90), g(1_300.0), true);
        assert!(t.soil.to_f64() > 0.2 && t.soil.to_f64() < 0.35, "{t:?}");
    }

    #[test]
    fn the_boreal_conifer_floor_is_moss_where_its_light_passes() {
        let moss = floor(LifeForm::Conifer, BENE, g(0.70), g(350.0), true);
        assert_eq!(moss.moss, Gf::ONE);
        assert_eq!(moss.needle_litter, Gf::ZERO);
        assert_eq!(moss.soil, Gf::ZERO);
        // Where the light fails the needles show: Λ = 2.41·0.33/k, k from Meentemeyer at 23 % lignin.
        let dark = floor(LifeForm::Conifer, BENE, g(0.70), g(350.0), false);
        let Decay::Rate(k) = decay(first_year_loss(g(350.0), g(LIGNIN_NEEDLE_PCT))) else {
            panic!("a rate")
        };
        let lai = leaf_area(g(0.70)).expect("a gap");
        close(
            dark.needle_litter,
            1.0 - (-(lai * g(TURNOVER_EVERGREEN) / k)).exp().to_f64(),
            1e-12,
        );
        close(Gf::from_f64(sum(&dark)), 1.0, 1e-12);
        // A mixed node (broad leaves and needles): the broad litter on top, the moss on what it leaves.
        let mixed = floor(LifeForm::Broadleaf, TEBS | BENE, g(0.70), g(350.0), true);
        assert!(
            mixed.broadleaf_litter > Gf::ZERO && mixed.moss > Gf::ZERO,
            "{mixed:?}"
        );
        close(mixed.moss, 1.0 - mixed.broadleaf_litter.to_f64(), 1e-12);
        // A forest form keeping no tree type reads soil.
        assert_eq!(
            floor(LifeForm::Conifer, 0, g(0.7), g(350.0), true),
            Floor::SOIL
        );
        assert_eq!(litter(1 << 8, g(0.7), g(350.0)), None);
    }

    #[test]
    fn the_open_forms_floors_are_their_living_cover_and_the_soil() {
        let grass = floor(LifeForm::Grass, 1 << 9, g(0.46), g(380.0), true);
        assert_eq!(grass.living, g(0.46));
        assert_eq!(grass.soil, Gf::ONE - g(0.46));
        let tundra = floor(LifeForm::Tundra, 1 << 10, g(1.3), g(200.0), true);
        assert_eq!(tundra.living, Gf::ONE);
        assert_eq!(tundra.soil, Gf::ZERO);
        for form in [LifeForm::Bare, LifeForm::Desert, LifeForm::Scrub] {
            assert_eq!(floor(form, 0, g(0.3), g(100.0), true), Floor::SOIL);
        }
    }

    #[test]
    fn the_shares_always_sum_to_one() {
        for &(form, kept) in &[
            (LifeForm::Broadleaf, TRBE | 2),
            (LifeForm::Broadleaf, TEBS | BENE),
            (LifeForm::Conifer, BENE | (1 << 6)),
            (LifeForm::Grass, 1 << 9),
        ] {
            for green in [0.0, 0.2, 0.6, 0.95, 0.999] {
                for aet in [5.0, 150.0, 400.0, 900.0, 2_500.0] {
                    for light in [false, true] {
                        let f = floor(form, kept, g(green), g(aet), light);
                        close(Gf::from_f64(sum(&f)), 1.0, 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn every_tree_type_has_leaves_and_no_other_type_has() {
        for (i, l) in LEAVES.iter().enumerate() {
            let (form, tree) = plant_type(i).expect("a type");
            assert_eq!(l.is_some(), tree, "type {i}");
            if let Some(l) = l {
                assert_eq!(
                    l.needle,
                    form == LifeForm::Conifer,
                    "type {i}: needles are the conifer form's"
                );
                assert_eq!(l.habit == Habit::Evergreen, l.turnover_per_yr < 1.0);
            }
        }
        assert_eq!(plant_type(PLANT_TYPE_COUNT), None);
    }

    #[test]
    fn the_kept_types_name_the_life_form_unchanged() {
        // Across a grid of climates and waters the form is `life_form`'s, and every kept type is of the lowest class.
        let mut seen = std::collections::BTreeSet::new();
        for tc in [-40.0, -25.0, -10.0, 0.0, 8.0, 18.0] {
            for tw in [5.0, 12.0, 18.0, 25.0] {
                for gdd in [50.0, 400.0, 1_000.0, 3_000.0] {
                    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
                        for trees in [false, true] {
                            let c = PlantClimate {
                                tc_c: g(tc),
                                tw_c: g(tw),
                                gdd0: g(gdd * 1.2),
                                gdd5: g(gdd),
                                trees,
                            };
                            let (form, kept) = kept_types(&c, g(alpha));
                            assert_eq!(form, life_form(&c, g(alpha)));
                            seen.insert(form as u8);
                            if matches!(form, LifeForm::Broadleaf | LifeForm::Conifer) {
                                assert!(litter(kept, g(0.5), g(400.0)).is_some());
                            }
                        }
                    }
                }
            }
        }
        assert!(seen.len() >= 6, "the grid reaches most forms: {seen:?}");
        // A boreal climate keeps the boreal evergreen conifer and the larch.
        let boreal = PlantClimate {
            tc_c: g(-25.0),
            tw_c: g(16.0),
            gdd0: g(1_000.0),
            gdd5: g(700.0),
            trees: true,
        };
        let (form, kept) = kept_types(&boreal, g(0.9));
        assert_eq!(form, LifeForm::Conifer);
        assert_eq!(kept, BENE | (1 << 6));
    }
}
