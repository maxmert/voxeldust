//! ★ THE ECOTONES PER 16 m CELL — A BENCH (ruling B241; the study `docs/investigation/2026-11-11/ecotone_sources.md` §5,
//! §6, §9 and §10). Where one kind of plant cover gives way to another, read at each fine cell's OWN place instead of its
//! 8 km node's: nothing draws it yet — the bench (`crates/bins/examples/ecotone_bench.rs`) maps it at the stands.
//!
//! **WHY HERE, UNDER THE FLOAT FENCE.** The cover is a node fact every coarser rung folds from (B227) and the planet's shard
//! folds the far shares from the rows up (B178 Q5): one function, both hosts, [`Gf`] (SL10), beside the laws it reads.
//!
//! **THE THREE PARTS RULED (B241):**
//! 1. **THE AIR AT THE CELL'S OWN HEIGHT** ([`CellAir`]): the climate chain's own law for a node's air (`seasons::chain`,
//!    generator 27: the climate cells' annual air at the datum read over the four 2° cells round the point, less the lapse
//!    over the point's height above the datum) at the cell's own height — the record's seasons' air (`SeaWind::season_t_k`)
//!    is that datum air season by season, so each season's air at the cell is read with no node byte and no node edge
//!    ([`Place`]). (The study's §0 item 3 named the older closed form `t_mean + t₂·P₂ − Γ·z`; on a body with air the rows
//!    are the chain's since generator 27 — MEASURED: the closed form missed the rows by −2.1 K at the median.)
//! 2. **THE SOIL'S WATER BY BIOME1's OWN α** ([`bucket_alpha`]): `α = ΣAET/ΣPET` over the thawed seasons from B221's plain
//!    Manabe bucket (the same stepping as `super::bucket_flows` on `SaturationCurve::Arno(0)`, each step's root in closed
//!    form) at the cell's own soil depth ([`cell_depth_m`]), capacity `depth × super::BUCKET_WATER_PER_M`; the cell's rain
//!    its nodes' rows', its demand the nodes' PET (the chain's Priestley–Taylor at the datum, the aridity byte's) carried to
//!    the cell's own air and pressure by Priestley–Taylor's own share `Δ/(Δ + γ)` under the same energy ([`PetLaw`]).
//! 3. **TWO EDGE WIDTHS**: (a) the law's sharp edge — the caller evaluates the class where the shader would, between the
//!    cells' interpolated fields, so the edge is the ground's own contour, never a 16 m staircase; (b) the climate's
//!    year-to-year spread as NAMED Earth calibrations — the share of outcome `k` is `E[1{BIOME1(x + δ) = k}]` over a
//!    coherent offset of the year's air `δT ~ N(0, σ_T²)` ([`annual_sigma_k`], Huybers & Curry 2006) and an independent
//!    lognormal factor on the year's rain whose mean absolute deviation is Conrad's ([`conrad_relative_variability`],
//!    Conrad 1941), evaluated by an adaptive equal-probability quadrature ([`expected`]) — the law itself never softened.
//!    "THE SHARE OF YEARS IS THE SHARE OF GROUND" is a STATED CHOICE: no source maps one to the other.
//!
//! **Example.** MEASURED on the home planet's stand 4 731 088 (the bench, 2026-11-11): under the node byte each 8 km node
//! reads one form, so the treeline is a square; at the cells' own air (Γ 6.29 K/km, a cell 300 m higher 1.9 K colder) the
//! forest climbs the valleys and the tundra holds the spurs, and with the years' spread (σ_T up to 1.12 K there) the forest's
//! share falls from 0.9 to 0.1 over 285 m of height at the median (454 m across the ground).

use super::floor::{self as fl, Floor};
use super::{
    BUCKET_CRITICAL_FILL, BUCKET_REPEAT, BUCKET_STEPS, BUCKET_WATER_PER_M, BUCKET_YEARS,
    CoverClimate, LIFE_FORMS, LifeForm, PPFD_MOL_J, WATER_MOL_KG, WetClimate, fapar_max,
    kept_types, plant_climate,
};
use crate::climate::{runoff_mm_yr, saturation_vapour_pa};
use crate::gf::Gf;
use crate::seasons::balance::BalanceWords;
use crate::seasons::grid::ClimateGrid;
use crate::soil::{ROCK_OVER_SOIL, SOIL_H0_M, SOIL_P0_M_YR, SoilCell};

// ---- PART 1: THE AIR AT THE CELL'S OWN HEIGHT --------------------------------------------------------------------------

/// ★ THE AIR AT ANY POINT, by the climate chain's own law for a node (`seasons::chain`): each climate cell's annual air at
/// the datum (the mean of the record's seasons, `SeaWind::season_t_k` over `sea_wind::SEASON_T_BASE_K`), read over the four
/// 2° cells round the point, less the body's lapse rate (`climate::lapse_rate_k_m`, the charter's) over the point's height
/// above the datum (the sea's level on a wet body), in metres.
#[derive(Clone, Debug)]
pub struct CellAir {
    pub lapse_k_m: Gf,
    pub datum_m: Gf,
    sea_air: Vec<Gf>,
    grid: ClimateGrid,
}

impl CellAir {
    /// The air of a climate record whose seasons hold their air, under a lapse `lapse_k_m` over a datum `datum_m`; `None`
    /// for a record with no seasons' air.
    #[must_use]
    pub fn new(record: &crate::sea_wind::SeaWind, lapse_k_m: Gf, datum_m: Gf) -> Option<CellAir> {
        let seasons = record.seasons as usize;
        let cells = record.east_cms.len();
        if seasons == 0 || cells == 0 || record.season_t_k.len() != seasons * cells {
            return None;
        }
        let base = Gf::from_i64(crate::sea_wind::SEASON_T_BASE_K);
        let sea_air = (0..cells)
            .map(|c| {
                (0..seasons)
                    .map(|s| Gf::from_i64(i64::from(record.season_t_k[s * cells + c])))
                    .fold(Gf::ZERO, |a, b| a + b)
                    / Gf::from_i64(seasons as i64)
                    + base
            })
            .collect();
        Some(CellAir {
            lapse_k_m,
            datum_m,
            sea_air,
            grid: ClimateGrid::new(Gf::ONE, record.rows as usize),
        })
    }

    /// The annual air at the datum at the unit direction `dir`, K, over the four cells round it.
    #[must_use]
    pub fn sea_air_k(&self, dir: [Gf; 3]) -> Gf {
        self.grid
            .reading(dir)
            .iter()
            .fold(Gf::ZERO, |a, &(c, w)| a + w * self.sea_air[c])
    }

    /// ★ THE ANNUAL MEAN AIR of a point whose datum air is `sea_air_k`, standing `height_m` (over the ladder radius' frame
    /// the datum is stated in), K.
    #[must_use]
    pub fn annual_k(&self, sea_air_k: Gf, height_m: Gf) -> Gf {
        sea_air_k - self.lapse_k_m * (height_m - self.datum_m)
    }

    /// The height at which the annual air is `t_k` over a datum air `sea_air_k`, m (the datum where the body has no lapse).
    #[must_use]
    pub fn height_of_k(&self, sea_air_k: Gf, t_k: Gf) -> Gf {
        if self.lapse_k_m <= Gf::ZERO {
            return self.datum_m;
        }
        self.datum_m + (sea_air_k - t_k) / self.lapse_k_m
    }
}

/// ★ WHAT A PLACE'S SEASONS ARE, read over the four 2° climate cells round its direction (`ClimateGrid::reading`, no cell
/// edge): its annual air at the datum (K), each season's air anomaly about the year's (K), its sunlight at the surface (W/m²,
/// the day's mean), the humidity, each season's share of the year's rain and of its potential evaporation, and the
/// anomalies' annual harmonic (K, its amplitude: the size of the year's cycle, [`annual_harmonic_k`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    pub sea_air_k: Gf,
    pub anomaly_k: Vec<Gf>,
    pub sun_w_m2: Vec<Gf>,
    pub rh: Gf,
    pub rain_share: Vec<Gf>,
    pub pet_share: Vec<Gf>,
    pub a1_k: Gf,
}

impl Place {
    /// The place at the unit direction `dir`; `None` where the records disagree on their seasons.
    #[must_use]
    pub fn at(
        cover: &CoverClimate,
        wet: &WetClimate,
        air: &CellAir,
        dir: [Gf; 3],
    ) -> Option<Place> {
        if cover.seasons != wet.seasons
            || cover.cells != wet.cells
            || air.sea_air.len() != cover.cells
        {
            return None;
        }
        let (anomaly_k, sun_w_m2, rh) = cover.read(dir);
        let n = wet.seasons;
        let (mut rain_share, mut pet_share) = (vec![Gf::ZERO; n], vec![Gf::ZERO; n]);
        for (cell, weight) in wet.grid.reading(dir) {
            for s in 0..n {
                rain_share[s] += weight * wet.rain[s * wet.cells + cell];
                pet_share[s] += weight * wet.pet[s * wet.cells + cell];
            }
        }
        let a1_k = annual_harmonic_k(&anomaly_k);
        Some(Place {
            sea_air_k: air.sea_air_k(dir),
            anomaly_k,
            sun_w_m2,
            rh,
            rain_share,
            pet_share,
            a1_k,
        })
    }

    /// The thawed seasons' sunlight at annual air `t_k` (the moss's working seasons, `floor::active_sun`).
    fn active_sun(&self, t_k: Gf) -> Vec<Gf> {
        let air: Vec<Gf> = self.anomaly_k.iter().map(|a| t_k + *a).collect();
        fl::active_sun(&air, &self.sun_w_m2)
    }
}

/// ★ THE DEMAND AT A POINT'S OWN AIR (B241 (2)): the climate chain's potential evaporation is Priestley–Taylor's at the
/// datum's air under the season's available energy (`seasons::vapour::priestley_taylor`); a point higher up stands in
/// colder, thinner air under the same energy (the chain's own net radiation holds no height term), so its demand is the
/// datum's times the law's own share `Δ/(Δ + γ)` at its air and pressure over the same share at the datum's — `Δ` the
/// saturation curve's slope (Tetens), `γ = c_p·p/(ε·L)`, the pressure `p_s·e^(−h/H)` (the charter's scale height).
#[derive(Clone, Copy, Debug)]
pub struct PetLaw {
    pub words: BalanceWords,
    pub scale_height_m: Gf,
}

impl PetLaw {
    /// The demand's factor at a point of air `t_k` standing `height_m` over the datum, against the datum's air `datum_k`;
    /// one with no air.
    #[must_use]
    pub fn scale(&self, t_k: Gf, datum_k: Gf, height_m: Gf) -> Gf {
        if self.scale_height_m <= Gf::ZERO || self.words.p_surf_pa <= Gf::ZERO {
            return Gf::ONE;
        }
        let at = BalanceWords {
            p_surf_pa: self.words.p_surf_pa * (-(height_m / self.scale_height_m)).exp(),
            ..self.words
        };
        let here = crate::seasons::vapour::priestley_taylor(&at, t_k, Gf::ONE);
        // (`Δ` and `γ` are positive at any air, so the datum's share is never nought.)
        let there = crate::seasons::vapour::priestley_taylor(&self.words, datum_k, Gf::ONE);
        here / there
    }

    /// Each season's demand at a point of annual air `t_k` standing `height_m` over the datum, a place whose node's year of
    /// demand at the datum is `pet_mm_yr`, mm (the record's seasons' shares).
    #[must_use]
    pub fn seasons(&self, place: &Place, t_k: Gf, height_m: Gf, pet_mm_yr: Gf) -> Vec<Gf> {
        place
            .pet_share
            .iter()
            .zip(&place.anomaly_k)
            .map(|(share, a)| {
                *share * pet_mm_yr * self.scale(t_k + *a, place.sea_air_k + *a, height_m)
            })
            .collect()
    }
}

/// `cos θ` and `sin θ` for `θ` in `[0, 2π)` by the fenced series (`seasons::grid::cos_series`).
fn cos_sin(theta: Gf) -> (Gf, Gf) {
    let pi = Gf::from_f64(std::f64::consts::PI);
    let half = pi * Gf::HALF;
    let (t, sign) = if theta >= pi {
        (theta - pi, -Gf::ONE)
    } else {
        (theta, Gf::ONE)
    };
    let c = crate::seasons::grid::cos_series(t);
    let s = crate::seasons::grid::cos_series((half - t).abs());
    (sign * c, sign * s)
}

/// ★ THE ANNUAL HARMONIC'S AMPLITUDE of a year's seasons `t` (equal seasons in order), K: `(2/n)·|Σ tₛ·e^(−2πi·s/n)|` —
/// the year's own cycle, which Huybers & Curry's energy at the annual period reads. Nought for fewer than two seasons.
#[must_use]
pub fn annual_harmonic_k(t: &[Gf]) -> Gf {
    let n = t.len();
    if n < 2 {
        return Gf::ZERO;
    }
    let tau = Gf::from_f64(std::f64::consts::TAU);
    let (mut re, mut im) = (Gf::ZERO, Gf::ZERO);
    for (s, v) in t.iter().enumerate() {
        let (c, si) = cos_sin(tau * Gf::from_i64(s as i64) / Gf::from_i64(n as i64));
        re += *v * c;
        im += *v * si;
    }
    Gf::TWO * (re * re + im * im).sqrt() / Gf::from_i64(n as i64)
}

// ---- PART 2: BIOME1's α FROM THE CELL'S OWN BUCKET ----------------------------------------------------------------------

/// ★ BIOME1's α BY B221's PLAIN BUCKET (Prentice et al. 1992's `α = ΣAET/ΣPET`; Manabe 1969's bucket): a year of seasons
/// bringing `rain_mm` of precipitation and asking `pet_mm` of evaporation, millimetres each season, over a bucket of
/// `w_max_mm`; a `frozen` season holds its precipitation as snow (released into the first thawed season) and neither takes
/// in nor gives off soil water. The bucket is `super::bucket_flows`'s on the plain curve (no runoff until full), stepped by
/// backward Euler in `super::BUCKET_STEPS` a season from the critical fill until the year repeats; each step's root is the
/// closed form of the step's piecewise-linear balance (`θ' = θ + p − e` at or over the critical fill, `θ' = (θ + p)/(1 +
/// e/θ_K)` under it, never past full — the excess passes on), which `bucket_flows`' bisection approaches. α is the last
/// year's evaporation over its THAWED seasons' potential (a frozen season asks nothing of the soil, B221's rule — a STATED
/// reading of BIOME1's year). Nought with no bucket (rock sheds its rain as it falls) or no thawed season's demand.
///
/// **Example.** Seasons of 100 mm of rain against 75 mm of demand over a 150 mm bucket: the bucket fills and evaporates at
/// its potential all year, α 1. Twenty against a hundred: the bucket stays under its critical fill and evaporates what
/// falls, α 0.2.
#[must_use]
pub fn bucket_alpha(rain_mm: &[Gf], pet_mm: &[Gf], frozen: &[bool], w_max_mm: Gf) -> Gf {
    let seasons = rain_mm.len();
    if w_max_mm <= Gf::ZERO || seasons == 0 {
        return Gf::ZERO;
    }
    let crit = Gf::from_f64(BUCKET_CRITICAL_FILL);
    let steps = Gf::from_i64(BUCKET_STEPS as i64);
    let demand: Gf = (0..seasons)
        .filter(|&s| !frozen[s])
        .fold(Gf::ZERO, |a, s| a + pet_mm[s]);
    if demand <= Gf::ZERO {
        return Gf::ZERO;
    }
    let mut theta = crit;
    let mut snow = Gf::ZERO;
    let mut aet = Gf::ZERO;
    for _ in 0..BUCKET_YEARS {
        let start = theta;
        aet = Gf::ZERO;
        for s in 0..seasons {
            let (input, pet) = if frozen[s] {
                snow += rain_mm[s];
                (Gf::ZERO, Gf::ZERO)
            } else {
                let i = rain_mm[s] + snow;
                snow = Gf::ZERO;
                (i, pet_mm[s])
            };
            let (p, e) = (input / steps / w_max_mm, pet / steps / w_max_mm);
            for _ in 0..BUCKET_STEPS {
                let wet = theta + p - e;
                let next = if wet >= crit {
                    wet.lesser(Gf::ONE)
                } else {
                    (theta + p) / (Gf::ONE + e / crit)
                };
                aet += e * (next / crit).lesser(Gf::ONE);
                theta = next;
            }
        }
        if (theta - start).abs() < Gf::from_f64(BUCKET_REPEAT) {
            break;
        }
    }
    aet * w_max_mm / demand
}

/// ★ THE GRASS'S GREEN SEASONS (B315; the grass design §3.5, `grass_sources.md` §4): LPJ-GUESS 3.0's grass phenology [S]
/// (`growth.cpp`, `canexch.cpp`, `global.ins`) at the record's seasons — a grass is green in a season whose warmth has passed
/// [`GRASS_GDD_RAMP`] degree-days over [`GRASS_GDD_BASE_K`] since the last season colder than it (summergreen: `min(1,
/// GDD5/100)`, the sum reset under 5 °C), and whose soil can meet the demand (raingreen: dormant while `wscal =
/// min(1, emax·θ/PET_day)` is under [`GRASS_WSCAL_MIN`], `emax` [`GRASS_EMAX_MM_DAY`]), `θ` the season's mean fill of the
/// topsoil's Manabe bucket (the stepping of [`bucket_alpha`]). The place's air `t_k` with each season's anomaly, its year's
/// `rain_mm_yr` and `pet_mm_yr` spread by the record's shares, its topsoil `w_max_mm`, a season's `season_days`. Bit `s` set where
/// season `s` is green (the record's first 32 seasons). Nought with no thawed season or no bucket where the rain is the limit.
///
/// **Example.** A year at 15 °C with every season's rain twice its demand over a 90 mm topsoil: every season green. The same
/// year with its rain in half the seasons: the bucket empties through the dry half and those seasons fall dormant.
#[must_use]
pub fn grass_green_seasons(
    place: &Place,
    t_k: Gf,
    (rain_mm_yr, pet_mm_yr): (Gf, Gf),
    w_max_mm: Gf,
    season_days: Gf,
) -> u32 {
    let seasons = place
        .anomaly_k
        .len()
        .min(place.rain_share.len())
        .min(place.pet_share.len())
        .min(32);
    if seasons == 0 || season_days <= Gf::ZERO {
        return 0;
    }
    let base = Gf::from_f64(GRASS_GDD_BASE_K);
    let freeze = Gf::from_f64(273.15);
    let temp: Vec<Gf> = (0..seasons).map(|s| t_k + place.anomaly_k[s]).collect();
    let rain: Vec<Gf> = (0..seasons)
        .map(|s| place.rain_share[s] * rain_mm_yr)
        .collect();
    let pet: Vec<Gf> = (0..seasons)
        .map(|s| place.pet_share[s] * pet_mm_yr)
        .collect();
    let frozen: Vec<bool> = temp.iter().map(|t| *t <= freeze).collect();
    // The topsoil's mean fill each season (Manabe's bucket, `bucket_alpha`'s stepping, settled over the years).
    let mut fill = vec![Gf::ZERO; seasons];
    if w_max_mm > Gf::ZERO {
        let crit = Gf::from_f64(BUCKET_CRITICAL_FILL);
        let steps = Gf::from_i64(BUCKET_STEPS as i64);
        let mut theta = crit;
        let mut snow = Gf::ZERO;
        for _ in 0..BUCKET_YEARS {
            let start = theta;
            for s in 0..seasons {
                let (input, demand) = if frozen[s] {
                    snow += rain[s];
                    (Gf::ZERO, Gf::ZERO)
                } else {
                    let i = rain[s] + snow;
                    snow = Gf::ZERO;
                    (i, pet[s])
                };
                let (p, e) = (input / steps / w_max_mm, demand / steps / w_max_mm);
                let mut mean = Gf::ZERO;
                for _ in 0..BUCKET_STEPS {
                    let wet = theta + p - e;
                    theta = if wet >= crit {
                        wet.lesser(Gf::ONE)
                    } else {
                        (theta + p) / (Gf::ONE + e / crit)
                    };
                    mean += theta;
                }
                fill[s] = mean / steps;
            }
            if (theta - start).abs() < Gf::from_f64(BUCKET_REPEAT) {
                break;
            }
        }
    }
    // The warmth since the last cold season, twice round the year so a warm spell across its turn is whole.
    let mut gdd = Gf::ZERO;
    let mut mask = 0u32;
    let ramp = Gf::from_f64(GRASS_GDD_RAMP);
    let emax = Gf::from_f64(GRASS_EMAX_MM_DAY);
    let wmin = Gf::from_f64(GRASS_WSCAL_MIN);
    for k in 0..2 * seasons {
        let s = k % seasons;
        if temp[s] < base {
            gdd = Gf::ZERO;
            continue;
        }
        gdd += season_days * (temp[s] - base);
        if k < seasons {
            continue;
        }
        let warm = gdd.lesser(ramp) / ramp >= Gf::HALF;
        let demand_day = pet[s] / season_days;
        let wscal = if demand_day > Gf::ZERO {
            (emax * fill[s] / demand_day).lesser(Gf::ONE)
        } else {
            Gf::ONE
        };
        if warm && wscal >= wmin {
            mask |= 1 << s;
        }
    }
    mask
}

/// ★ LPJ-GUESS 3.0's grass phenology [S] (`global.ins`, `growth.cpp`, `canexch.cpp`): the summergreen warmth's base (5 °C),
/// its ramp (`min(1, GDD5/100)`), the raingreen's water scalar under which a grass goes dormant, and the soil's largest
/// supply a day (`emax` 5 mm d⁻¹) — NAMED Earth model calibrations.
pub const GRASS_GDD_BASE_K: f64 = 278.15;
pub const GRASS_GDD_RAMP: f64 = 100.0;
pub const GRASS_WSCAL_MIN: f64 = 0.35;
pub const GRASS_EMAX_MM_DAY: f64 = 5.0;

/// ★ THE TREES' ROOT ZONE BY THE CLIMATE (B292 bench; `docs/investigation/2026-11-26/canopy_cover_sources.md` §2.6, §4 A):
/// "vegetation optimises its root zone storage capacity to bridge critical dry periods" (Wang-Erlandsson et al. 2016, read at
/// source). The year's deficit `D(s+1) = max(0, D(s) + E_s − P_s)` over the seasons, twice round so a dry season that crosses
/// the year's turn is whole; `S_R` its largest value; the L-year capacity by Gumbel, `S_R,L = S̄_R + σ_SR·(y_L − γ)/(π/√6)`,
/// `y_L = −ln(−ln(1 − 1/L))` (the large-sample reduced mean and deviation, γ Euler's). The seasons' rain `P_s` the year's rain
/// by the record's shares, the seasons' evaporation `E_s` the year's actual evaporation by the game's own runoff law spread by
/// the potential's shares; the years' spread over the rain's lognormal strata at Conrad's deviation (the names
/// [`conrad_relative_variability`], [`lognormal_sigma_of_mad`]). The return period `return_yr` is a NAMED Earth reading per
/// kind ([`ROOT_RETURN_SUMMERGREEN_YR`], [`ROOT_RETURN_NEEDLELEAF_YR`], [`ROOT_RETURN_EVERGREEN_BROADLEAF_YR`]).
///
/// **Example.** A year of 500 mm of rain against 500 mm of demand, its rain all in one of two seasons and its demand even:
/// the actual evaporation 354 mm, the dry season's deficit 177 mm — the root zone bridges it, where a 0.3 m regolith holds 45.
#[must_use]
pub fn root_zone_mm(
    rain_mm_yr: Gf,
    pet_mm_yr: Gf,
    (rain_share, pet_share): (&[Gf], &[Gf]),
    return_yr: Gf,
) -> Gf {
    let seasons = rain_share.len().min(pet_share.len());
    if seasons == 0 || rain_mm_yr <= Gf::ZERO {
        return Gf::ZERO;
    }
    let s = lognormal_sigma_of_mad(conrad_relative_variability(rain_mm_yr));
    let strata = ROOT_RAIN_STRATA;
    let mut sum = Gf::ZERO;
    let mut sum2 = Gf::ZERO;
    for j in 0..strata {
        let z = normal_quantile((Gf::from_i64(j as i64) + Gf::HALF) / Gf::from_i64(strata as i64));
        let p = rain_mm_yr * (-(s * s) / Gf::TWO + s * z).exp();
        let aet = p - crate::climate::runoff_mm_yr(p, pet_mm_yr);
        let (mut d, mut most) = (Gf::ZERO, Gf::ZERO);
        for k in 0..2 * seasons {
            let i = k % seasons;
            d = (d + aet * pet_share[i] - p * rain_share[i]).greater(Gf::ZERO);
            most = most.greater(d);
        }
        sum += most;
        sum2 += most * most;
    }
    let n = Gf::from_i64(strata as i64);
    let mean = sum / n;
    let sd = (sum2 / n - mean * mean).greater(Gf::ZERO).sqrt();
    let y = -(-(Gf::ONE - Gf::ONE / return_yr.greater(Gf::from_f64(1.0001))).ln()).ln();
    let gamma = Gf::from_f64(EULER_GAMMA);
    let spread = Gf::from_f64(std::f64::consts::PI) / Gf::from_f64(6.0).sqrt();
    (mean + sd * (y - gamma) / spread).greater(Gf::ZERO)
}

/// The rain's strata for [`root_zone_mm`]'s years (equal shares of probability).
const ROOT_RAIN_STRATA: usize = 9;
/// Euler's constant: the Gumbel's large-sample reduced mean.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// ★ THE ROOT ZONE'S RETURN PERIODS, NAMED Earth readings (Wang-Erlandsson et al. 2016, the best evaporation by land cover,
/// satellite evaporation 2003–2013 on CRU/CHIRPS rain): ~2 years for the deciduous broad-leaved forests (and the grasses and
/// shrubs); ~10–20 for the evergreen needle-leaved forests (20 taken: Gao et al. 2014's catchments by the same mass curve);
/// ~60 for the evergreen broad-leaved, the deciduous needle-leaved and the mixed forests.
pub const ROOT_RETURN_SUMMERGREEN_YR: f64 = 2.0;
pub const ROOT_RETURN_NEEDLELEAF_YR: f64 = 20.0;
pub const ROOT_RETURN_EVERGREEN_BROADLEAF_YR: f64 = 60.0;

/// ★ EACH BIOME1 TREE TYPE'S ROOT-ZONE RETURN PERIOD (in `super::PLANT_TYPE_COUNT`'s order; `None` for the non-trees): the
/// tropical evergreen and the warm-temperate evergreen broad-leaved 60, the tropical raingreen and the temperate summergreen 2,
/// the cool-temperate and the boreal evergreen conifers 20, the boreal summergreen (the larch, deciduous needle-leaved) 60.
pub const ROOT_RETURN_BY_TYPE: [Option<f64>; 14] = [
    Some(ROOT_RETURN_EVERGREEN_BROADLEAF_YR),
    Some(ROOT_RETURN_SUMMERGREEN_YR),
    Some(ROOT_RETURN_EVERGREEN_BROADLEAF_YR),
    Some(ROOT_RETURN_SUMMERGREEN_YR),
    Some(ROOT_RETURN_NEEDLELEAF_YR),
    Some(ROOT_RETURN_NEEDLELEAF_YR),
    Some(ROOT_RETURN_EVERGREEN_BROADLEAF_YR),
    None,
    None,
    None,
    None,
    None,
    None,
    None,
];

/// ★ A PLACE'S α at annual air `t_k` standing `height_m` over the datum, under `rain_mm_yr` and its node's year of demand at
/// the datum `pet_mm_yr`, over a bucket of `w_max_mm`: its seasons' rain by the record's shares, its seasons' demand by
/// [`PetLaw::seasons`], a season frozen where its air is at or under 0 °C.
#[must_use]
pub fn place_alpha(
    place: &Place,
    law: &PetLaw,
    t_k: Gf,
    height_m: Gf,
    rain_mm_yr: Gf,
    pet_mm_yr: Gf,
    w_max_mm: Gf,
) -> Gf {
    let freezing = Gf::from_f64(273.15);
    let rain: Vec<Gf> = place.rain_share.iter().map(|r| *r * rain_mm_yr).collect();
    let demand = law.seasons(place, t_k, height_m, pet_mm_yr);
    let frozen: Vec<bool> = place
        .anomaly_k
        .iter()
        .map(|a| t_k + *a <= freezing)
        .collect();
    bucket_alpha(&rain, &demand, &frozen, w_max_mm)
}

/// ★ THE BUCKET'S CAPACITY of a soil `depth_m` deep, mm: `super::BUCKET_WATER_PER_M` (Manabe after Palmer, a NAMED Earth
/// calibration) a metre.
#[must_use]
pub fn capacity_mm(depth_m: Gf) -> Gf {
    depth_m.greater(Gf::ZERO) * Gf::from_f64(BUCKET_WATER_PER_M * 1_000.0)
}

/// ★ THE SOIL A PLACE GATHERS WITH NOTHING TAKEN AWAY over `age_yr` (the steady law's own transient at nought divergence:
/// `∂h/∂t = (ρr/ρs)·P₀·e^(−h/h₀)` from bare rock, so `h = h₀·ln(1 + (ρr/ρs)·P₀·t/h₀)`, the Oregon Coast Range's constants of
/// `crate::soil`), m — the depth of a hollow (where the steady law has none) and of the river's alluvium, and the most any
/// cell's soil can be after that time.
#[must_use]
pub fn gathered_depth_m(age_yr: Gf) -> Gf {
    let h0 = Gf::from_f64(SOIL_H0_M);
    h0 * (Gf::ONE + Gf::from_f64(ROCK_OVER_SOIL * SOIL_P0_M_YR) * age_yr / h0).ln()
}

/// ★ A 16 m CELL'S SOIL DEPTH for its bucket, m: nought on bare rock; the gathered depth ([`gathered_depth_m`]) in a hollow;
/// else the steady depth, never past the gathered depth (the soil cannot be deeper than its production made in the time —
/// the transient's own bound, not a cap).
#[must_use]
pub fn cell_depth_m(cell: &SoilCell, age_yr: Gf) -> Gf {
    let gathered = gathered_depth_m(age_yr);
    if cell.is_bare() {
        Gf::ZERO
    } else if cell.is_hollow() {
        gathered
    } else {
        cell.depth_m.lesser(gathered)
    }
}

// ---- PART 3b: THE YEARS' SPREADS (NAMED EARTH CALIBRATIONS) -------------------------------------------------------------

/// ★ CONRAD 1941 (Mon. Weather Rev. 69(1), 5–11, p. 6, read at source [S]): the relative variability of the yearly
/// precipitation — the mean absolute departure of the yearly sums from their mean, in percent of the mean — against the
/// mean yearly sum `p̄` (mm) over ~360 stations of the whole earth (Biel 1929's table), `v_r = A/(p̄ + B) + C`: A ...
pub const CONRAD_A_PCT_MM: f64 = 3_600.0;
/// ... B, mm (the best of 20–100 by his Fig. 1, "nearer to 60") ...
pub const CONRAD_B_MM: f64 = 60.0;
/// ... C, percent.
pub const CONRAD_C_PCT: f64 = 13.0;

/// ★ CONRAD's RELATIVE VARIABILITY of a mean yearly rain `p_mm`, as a FRACTION (his percent over a hundred): 0.73 at no
/// rain, 0.35 at 100 mm, 0.164 at 1 000 mm, 0.13 past the wettest.
#[must_use]
pub fn conrad_relative_variability(p_mm: Gf) -> Gf {
    (Gf::from_f64(CONRAD_A_PCT_MM) / (p_mm.greater(Gf::ZERO) + Gf::from_f64(CONRAD_B_MM))
        + Gf::from_f64(CONRAD_C_PCT))
        / Gf::from_i64(100)
}

/// ★ THE LOGNORMAL WHOSE MEAN ABSOLUTE DEVIATION IS `v` OF ITS MEAN: its log's standard deviation `s`, from the lognormal's
/// own identity `E|X − μ|/μ = 2·(2Φ(s/2) − 1)`, so `s = 2·Φ⁻¹(½ + v/4)`. The yearly rain is positive and skewed in dry
/// places; the LOGNORMAL is a STATED choice of its distribution (Conrad gives the deviation, not the law of the years).
#[must_use]
pub fn lognormal_sigma_of_mad(v: Gf) -> Gf {
    Gf::TWO * normal_quantile(Gf::HALF + v.greater(Gf::ZERO) / Gf::from_i64(4))
}

/// ★ HUYBERS & CURRY 2006 (Nature 441, 329–332, read at source [S]): NCEP–NCAR's surface air 1948–2002, the spectra binned
/// by their energy at the annual period `P₁` (°C² per spectral bandwidth `ds`, one over the record's years): the power law
/// of the monthly anomalies' continuum `β = −0.26·log₁₀P₁ + 0.81` (cross-correlation −0.98) ...
pub const HC_BETA_SLOPE: f64 = -0.26;
pub const HC_BETA_AT_ONE: f64 = 0.81;
/// ... and, for `P₁ > 1`, the continuum's mean energy between periods of 1.1 and 30 years `log₁₀P̄ = 0.58·log₁₀P₁ − 2.05`
/// (cross-correlation 0.99). THE SIGN: the letter prints `+2.05`; its own Fig. 1e puts the continua at 10⁻³–10⁻¹ °C² ds⁻¹
/// for `P₁` of 1–100, which only `−2.05` gives (`+2.05` would put them at 10² –10³) — read as `−2.05` [S figure, ARITH].
pub const HC_ENERGY_SLOPE: f64 = 0.58;
pub const HC_ENERGY_AT_ONE: f64 = -2.05;
/// ★ THE RECORD THE ENERGIES ARE MEASURED ON: 1948–2002, 55 years of months (the bandwidth `ds = 1/55` yr⁻¹, the spectrum's
/// 330 frequencies), read by Thomson's multitaper method with three windows — a time–bandwidth of 2, so the annual cycle's
/// line `A₁²/2` spreads over `2·NW = 4` bandwidths: `P₁ = A₁²/8`. The bandwidth's reading of the letter's units is an
/// INFERENCE [EST]: it puts Fig. 1a's equator (`A₁` ≈ 1 K) at `log₁₀P₁` ≈ −0.9 and its high continents (`A₁` ≈ 20 K) at
/// ≈ 1.7, as the figure's colours read.
pub const HC_RECORD_YEARS: i64 = 55;
pub const HC_TAPER_BANDWIDTHS: f64 = 4.0;
/// The shortest and longest periods of the letter's continuum mean `P̄`, years.
pub const HC_PERIOD_SHORT_YR: f64 = 1.1;
pub const HC_PERIOD_LONG_YR: f64 = 30.0;

/// `sin(πx)` for `x ≥ 0` by the fenced series.
fn sin_pi(x: Gf) -> Gf {
    let two = Gf::TWO;
    let r = x - (x / two).floor() * two;
    cos_sin(r * Gf::from_f64(std::f64::consts::PI)).1
}

/// ★ THE YEAR-TO-YEAR STANDARD DEVIATION OF THE YEAR'S MEAN AIR at a place whose year's cycle has the annual harmonic
/// `a1_k` (K), by Huybers & Curry 2006's two relations: `P₁ = A₁²/8`, `β` and `P̄` from it, the continuum `P(f) = c·f^(−β)`
/// over the record's frequencies `k/55` yr⁻¹ (`k` = 1 … 330) with `c` so its mean between 1.1 and 30 years is `P̄`, and the
/// year's mean the twelve months' mean: `σ² = Σₖ P(fₖ)·H(fₖ)²`, `H(f) = sin(πf)/(12·sin(πf/12))`. MEASURED on Earth's
/// readings this gives 0.4 K at an equatorial sea's 1 K harmonic, 1.3 K at a mid-continent's 12 K, 1.7 K at a high
/// continent's 20 K. Under `P₁ = 1` (`A₁` < 2.8 K) the letter states no `P̄`: the same line carries it on — an
/// EXTRAPOLATION, stated. Nought with no cycle.
#[must_use]
pub fn annual_sigma_k(a1_k: Gf) -> Gf {
    if a1_k <= Gf::ZERO {
        return Gf::ZERO;
    }
    let p1 = a1_k * a1_k / Gf::from_f64(2.0 * HC_TAPER_BANDWIDTHS);
    let log10_p1 = p1.ln() / Gf::from_f64(std::f64::consts::LN_10);
    let beta = Gf::from_f64(HC_BETA_SLOPE) * log10_p1 + Gf::from_f64(HC_BETA_AT_ONE);
    let p_bar = ((Gf::from_f64(HC_ENERGY_SLOPE) * log10_p1 + Gf::from_f64(HC_ENERGY_AT_ONE))
        * Gf::from_f64(std::f64::consts::LN_10))
    .exp();
    let years = Gf::from_i64(HC_RECORD_YEARS);
    let top = HC_RECORD_YEARS * 6;
    let (lo, hi) = (
        Gf::ONE / Gf::from_f64(HC_PERIOD_LONG_YR),
        Gf::ONE / Gf::from_f64(HC_PERIOD_SHORT_YR),
    );
    let (mut band, mut nb, mut var) = (Gf::ZERO, 0i64, Gf::ZERO);
    for k in 1..=top {
        let f = Gf::from_i64(k) / years;
        let shape = f.powf(-beta);
        if f >= lo && f <= hi {
            band += shape;
            nb += 1;
        }
        let h = sin_pi(f) / (Gf::from_i64(12) * sin_pi(f / Gf::from_i64(12)));
        var += shape * h * h;
    }
    let c = p_bar * Gf::from_i64(nb) / band;
    (c * var).sqrt()
}

// ---- THE NORMAL LAW (fenced) ----------------------------------------------------------------------------------------------

/// ★ THE STANDARD NORMAL'S DISTRIBUTION `Φ(x)` by Abramowitz & Stegun's 7.1.26 for the error function (its error under
/// 1.5·10⁻⁷): `erf x = 1 − (a₁t + … + a₅t⁵)·e^(−x²)`, `t = 1/(1 + p·x)`.
#[must_use]
pub fn normal_cdf(x: Gf) -> Gf {
    const P: f64 = 0.327_591_1;
    const A: [f64; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    let z = x.abs() / Gf::from_f64(std::f64::consts::SQRT_2);
    let t = Gf::ONE / (Gf::ONE + Gf::from_f64(P) * z);
    let mut poly = Gf::from_f64(A[4]);
    for k in (0..4).rev() {
        poly = poly * t + Gf::from_f64(A[k]);
    }
    let erf = Gf::ONE - poly * t * (-(z * z)).exp();
    let half = Gf::HALF;
    if x >= Gf::ZERO {
        half + half * erf
    } else {
        half - half * erf
    }
}

/// ★ THE STANDARD NORMAL'S QUANTILE `Φ⁻¹(p)` for `p` in `(0, 1)` by Acklam's rational forms (relative error under
/// 1.15·10⁻⁹); the two ends answer the infinities.
#[must_use]
pub fn normal_quantile(p: Gf) -> Gf {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const LOW: f64 = 0.024_25;
    if p <= Gf::ZERO {
        return Gf::from_f64(f64::NEG_INFINITY);
    }
    if p >= Gf::ONE {
        return Gf::from_f64(f64::INFINITY);
    }
    let horner = |c: &[f64], x: Gf| c.iter().fold(Gf::ZERO, |a, k| a * x + Gf::from_f64(*k));
    let tail = |q: Gf| {
        let r = (-(Gf::TWO * q.ln())).sqrt();
        horner(&C, r) / (horner(&D, r) * r + Gf::ONE)
    };
    if p < Gf::from_f64(LOW) {
        tail(p)
    } else if p > Gf::ONE - Gf::from_f64(LOW) {
        -tail(Gf::ONE - p)
    } else {
        let q = p - Gf::HALF;
        let r = q * q;
        horner(&A, r) * q / (horner(&B, r) * r + Gf::ONE)
    }
}

// ---- ONE POINT'S OUTCOME ------------------------------------------------------------------------------------------------

/// ★ ONE POINT'S OUTCOME: BIOME1's dominant form and kept types, α, and the floor's shares (`floor::floor`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub form: LifeForm,
    pub kept: u16,
    pub alpha: Gf,
    pub green: Gf,
    pub floor: Floor,
}

/// ★ A POINT'S GREEN SHARE (Cai et al. 2025, `super::fapar_max`) at annual air `t_k` under `rain_mm_yr`, its ground
/// `height_m` over the ladder radius (the air's pressure there): `CoverClimate::green`'s law with the point's own air in
/// place of its node's byte.
#[must_use]
pub fn green_at(cover: &CoverClimate, place: &Place, t_k: Gf, rain_mm_yr: Gf, height_m: Gf) -> Gf {
    let season_s = cover.year_s / Gf::from_i64(cover.seasons as i64);
    let zero_c = Gf::from_f64(273.15);
    let (mut n, mut t_sum, mut d_sum, mut ppfd) = (0i64, Gf::ZERO, Gf::ZERO, Gf::ZERO);
    for (a, w) in place.anomaly_k.iter().zip(&place.sun_w_m2) {
        let t = t_k + *a;
        if t > zero_c {
            n += 1;
            t_sum += t;
            d_sum += saturation_vapour_pa(t) * (Gf::ONE - place.rh).greater(Gf::ZERO);
            ppfd += season_s * Gf::from_f64(PPFD_MOL_J) * *w;
        }
    }
    if n == 0 {
        return Gf::ZERO;
    }
    let p = cover.p_sea_pa * (-((height_m - cover.sea_m) / cover.scale_height_m)).exp();
    fapar_max(
        t_sum / Gf::from_i64(n),
        d_sum / Gf::from_i64(n),
        ppfd,
        rain_mm_yr * Gf::from_f64(WATER_MOL_KG),
        p,
        cover.year_s / Gf::from_f64(crate::belts::SECONDS_PER_YEAR),
    )
}

/// ★ [`green_at`]'s share with Cai's two limits beside it, `(G, W, L)` (B294; [`super::fapar_parts`]).
#[must_use]
pub fn green_parts_at(
    cover: &CoverClimate,
    place: &Place,
    t_k: Gf,
    rain_mm_yr: Gf,
    height_m: Gf,
) -> (Gf, Gf, Gf) {
    let season_s = cover.year_s / Gf::from_i64(cover.seasons as i64);
    let zero_c = Gf::from_f64(273.15);
    let (mut n, mut t_sum, mut d_sum, mut ppfd) = (0i64, Gf::ZERO, Gf::ZERO, Gf::ZERO);
    for (a, w) in place.anomaly_k.iter().zip(&place.sun_w_m2) {
        let t = t_k + *a;
        if t > zero_c {
            n += 1;
            t_sum += t;
            d_sum += saturation_vapour_pa(t) * (Gf::ONE - place.rh).greater(Gf::ZERO);
            ppfd += season_s * Gf::from_f64(PPFD_MOL_J) * *w;
        }
    }
    if n == 0 {
        return (Gf::ZERO, Gf::ZERO, Gf::ZERO);
    }
    let p = cover.p_sea_pa * (-((height_m - cover.sea_m) / cover.scale_height_m)).exp();
    super::fapar_parts(
        t_sum / Gf::from_i64(n),
        d_sum / Gf::from_i64(n),
        ppfd,
        rain_mm_yr * Gf::from_f64(WATER_MOL_KG),
        p,
        cover.year_s / Gf::from_f64(crate::belts::SECONDS_PER_YEAR),
    )
}

/// ★ THE HERBS UNDER THE CROWNS BY THE LIGHT THE CROWNS PASS (B324; `docs/investigation/2026-11-29/grass_sources.md` §7: the
/// light-compensation form, Monsi & Saeki 1953 — the lowest leaves stand where their light reaches compensation): the floor's
/// herbs take what the trees leave of the light they can use. With the trees' green share `trees` (their absorbed share, `f`)
/// the floor receives `T = 1 − f`; the herbs give out where it falls to `t_c`, so their light limit as a share of the floor is
/// `L_h = max(0, 1 − T_c/T)`; their water limit `W_h = (W − f)/(1 − f)` (Walter's split: the water's green less the trees'
/// share, B294); the drawn herb share of the whole floor — under the crowns and between them — `smoothmin_K(W_h, L_h)` (Cai's
/// `K`). With Cai's own constant (`t_c = 1 − L`) the trees and the herbs absorb at most `L` together, `f + (1 − f)·L_h = L`: a
/// canopy at its light limit leaves no herbs, and no line forms (a kink where `T` reaches `t_c`).
#[must_use]
pub fn herb_floor(water: Gf, trees: Gf, t_c: Gf) -> Gf {
    let open = (Gf::ONE - trees).greater(Gf::from_f64(1.0e-3));
    let w_h = ((water - trees) / open).greater(Gf::ZERO);
    let l_h = (Gf::ONE - t_c / open).greater(Gf::ZERO);
    let (lo, hi) = if w_h < l_h { (w_h, l_h) } else { (l_h, w_h) };
    let k = Gf::from_f64(super::CAI_SMOOTH);
    (lo - (Gf::ONE + (k * (lo - hi)).exp()).ln() / k)
        .greater(Gf::ZERO)
        .lesser(Gf::ONE)
}

/// ★ THE GRASS'S OWN FLOOR LIGHT (B324's split; `docs/investigation/2026-11-30/herb_guilds.md` §0–§2): Ellenberg's light value
/// of the light-demanding forest-floor grasses the clumps stand for — L6, *Avenella flexuosa* and *Calamagrostis arundinacea*
/// (Ellenberg & Leuschner 2010) — read as its own lower bound of relative light, "rarely < 20 %" (ForClim's `0.1·L − 0.4` for
/// L ≥ 5, Bugmann 1994): a NAMED Central-European calibration (summer relative light under full leaf).
pub const GRASS_FLOOR_LIGHT: f64 = 0.20;

/// ★ THE HERB LAYER'S TWO GUILDS (B324; our own form on Monsi & Saeki's compensation, `herb_guilds.md` Law A with its point 3):
/// the light-demanding GRASS takes the floor's light first, down to its own [`GRASS_FLOOR_LIGHT`]; the SHADE HERBS (the ferns,
/// Ellenberg L3–4) the rest of the herb layer `herbs` ([`herb_floor`]) down to its limit. Under the woody layer's green `shade`
/// the floor light is `T = 1 − shade`; the grass's share of the floor `min(herbs, max(0, 1 − T_g/T))` — where water limits the
/// herb layer the grass takes it first — and the shade herbs' `herbs` less it. Returns the grass's share.
#[must_use]
pub fn grass_of_herbs(herbs: Gf, shade: Gf) -> Gf {
    let light = (Gf::ONE - shade).greater(Gf::from_f64(1.0e-3));
    (Gf::ONE - Gf::from_f64(GRASS_FLOOR_LIGHT) / light)
        .greater(Gf::ZERO)
        .lesser(herbs.greater(Gf::ZERO))
}

/// ★ LPJ-GUESS's GRASS FLOOR-LIGHT MINIMUM (4.0 cohort mode, `canexch.cpp`: `fpar_min = min(parff_min/PAR_day, 1)`; `global.ins`
/// v4.0's grass `parff_min` 1.0 × 10⁶ J PAR m⁻² d⁻¹, no calibration body stated) as photons through LPJ-GUESS's own factor
/// (`CQ` 4.6 × 10⁻⁶ mol J⁻¹): 4.6 mol m⁻² of PAR quanta a day of 86 400 s — a flux, so it reads the same on every body.
pub const LPJ_GRASS_PARFF_MIN_J: f64 = 1.0e6;
pub const LPJ_CQ_MOL_J: f64 = 4.6e-6;
pub const LPJ_DAY_S: f64 = 86_400.0;

/// ★ THE FLOOR LIGHT WHERE THE HERBS GIVE OUT by LPJ-GUESS's daily minimum (B324's second constant): LPJ-GUESS takes each day's
/// `fpar_min = min(1, need/PAR)` off THAT DAY's light, so over the growing seasons (the air over 0 °C, as Cai's light sum) the
/// herbs' year gives out where the light they would lose equals the light they get — the light-weighted mean,
/// `Σ min(PPFD_s, need) / Σ PPFD_s` (a dim season weighs by its own light, never as a whole season); the need
/// [`LPJ_GRASS_PARFF_MIN_J`]'s photon flux, each season's the sunlight's ([`PPFD_MOL_J`]); one where no season grows.
#[must_use]
pub fn lpj_floor_light(place: &Place, t_k: Gf) -> Gf {
    let need = Gf::from_f64(LPJ_GRASS_PARFF_MIN_J * LPJ_CQ_MOL_J / LPJ_DAY_S);
    let zero_c = Gf::from_f64(273.15);
    let (mut lost, mut sum) = (Gf::ZERO, Gf::ZERO);
    for (a, w) in place.anomaly_k.iter().zip(&place.sun_w_m2) {
        if t_k + *a > zero_c {
            let flux = Gf::from_f64(PPFD_MOL_J) * *w;
            lost += flux.lesser(need);
            sum += flux;
        }
    }
    if sum <= Gf::ZERO { Gf::ONE } else { lost / sum }
}

/// ★ THE GRASSES' ROOTING DEPTH, a NAMED Earth calibration (Jackson et al. 1996: the temperate grassland's profile
/// `Y = 1 − β^d`, β 0.952, holds 95 % of its roots in the top 0.61 m): the topsoil of Walter's two layers (B294).
pub const GRASS_ROOT_M: f64 = 0.61;

/// ★ WALTER'S TWO LAYERS — THE CASCADE (B294; `docs/investigation/2026-11-26/two_layer_sources.md` §3.2, MAPSS's top-down
/// infiltration in the game's own stepping): each season's rain (and the released snow) enters the TOPSOIL (`w1_mm`), which
/// evaporates `PET·min(1, θ₁/θ_c)` and passes its excess on; the DEEP layer (`w2_mm`, the trees' alone) takes that excess and
/// evaporates `(PET − E₁)·min(1, θ₂/θ_c)`, its own excess draining; stepped until the year repeats. Returns the deep layer's
/// share of the year's evaporation `φ₂ = E₂/(E₁ + E₂)` — nought with no deep layer or no evaporation.
#[must_use]
pub fn deep_share(rain_mm: &[Gf], pet_mm: &[Gf], frozen: &[bool], (w1_mm, w2_mm): (Gf, Gf)) -> Gf {
    let seasons = rain_mm.len();
    if seasons == 0 || w2_mm <= Gf::ZERO {
        return Gf::ZERO;
    }
    let crit = Gf::from_f64(BUCKET_CRITICAL_FILL);
    let steps = Gf::from_i64(BUCKET_STEPS as i64);
    let w1 = w1_mm.greater(Gf::from_f64(1.0e-3));
    let (mut t1, mut t2, mut snow) = (crit, crit, Gf::ZERO);
    let (mut e1, mut e2) = (Gf::ZERO, Gf::ZERO);
    for _ in 0..BUCKET_YEARS {
        let (s1, s2) = (t1, t2);
        (e1, e2) = (Gf::ZERO, Gf::ZERO);
        for s in 0..seasons {
            let (input, pet) = if frozen[s] {
                snow += rain_mm[s];
                (Gf::ZERO, Gf::ZERO)
            } else {
                let i = rain_mm[s] + snow;
                snow = Gf::ZERO;
                (i, pet_mm[s])
            };
            let (p, d) = (input / steps, pet / steps);
            for _ in 0..BUCKET_STEPS {
                // The topsoil: its fill in mm, its evaporation, its excess passing down.
                let mut fill1 = t1 * w1 + p;
                let ev1 = (d * (t1 / crit).lesser(Gf::ONE)).lesser(fill1);
                fill1 -= ev1;
                let pass = (fill1 - w1).greater(Gf::ZERO);
                t1 = (fill1 - pass) / w1;
                // The deep layer: the topsoil's excess in, the demand the topsoil left.
                let mut fill2 = t2 * w2_mm + pass;
                let ev2 = ((d - ev1).greater(Gf::ZERO) * (t2 / crit).lesser(Gf::ONE)).lesser(fill2);
                fill2 -= ev2;
                t2 = (fill2 / w2_mm).lesser(Gf::ONE);
                e1 += ev1;
                e2 += ev2;
            }
        }
        if (t1 - s1).abs() < Gf::from_f64(BUCKET_REPEAT)
            && (t2 - s2).abs() < Gf::from_f64(BUCKET_REPEAT)
        {
            break;
        }
    }
    let total = e1 + e2;
    if total <= Gf::ZERO {
        return Gf::ZERO;
    }
    e2 / total
}

/// ★ WALTER'S SPLIT OF THE GREEN (B294; the two-layer study §3.3): the trees' share of Cai's green `G` — the larger of the
/// deep layer's share of the water (`φ₂`, the water-limited regime: the grass takes the topsoil, the trees what passes below
/// it) and the light's surplus `(W − L)/(W − G·L)` (the energy-limited regime: where the topsoil gives more than the open
/// grass can use under its light, the trees overtop and take the rest) — the two meeting continuously, so no line forms.
#[must_use]
pub fn tree_share(green: Gf, (water, light): (Gf, Gf), deep: Gf) -> Gf {
    let surplus = if water > light && water > green * light {
        ((water - light) / (water - green * light)).clamp(Gf::ZERO, Gf::ONE)
    } else {
        Gf::ZERO
    };
    deep.clamp(Gf::ZERO, Gf::ONE).greater(surplus)
}

/// ★ THE OUTCOME AT A POINT of annual air `t_k`, the year's rain `rain_mm_yr` and demand `pet_mm_yr`, BIOME1's `alpha` and
/// the green share `green` in a year of `year_days`: the plants' climate over the place's anomalies (the treeline's season
/// included), the kept types, and the floor by its laws — the litter's decay on the point's `P − Q` (Turc–Pike, as the floor
/// bench reads the row's), the moss's light over its thawed seasons. `None` with no season.
#[must_use]
pub fn point(
    place: &Place,
    t_k: Gf,
    rain_mm_yr: Gf,
    pet_mm_yr: Gf,
    alpha: Gf,
    green: Gf,
    year_days: Gf,
) -> Option<Point> {
    let climate = plant_climate(t_k, &place.anomaly_k, year_days)?;
    let (form, kept) = kept_types(&climate, alpha);
    let aet = rain_mm_yr - runoff_mm_yr(rain_mm_yr, pet_mm_yr);
    let transmit = fl::floor_transmittance(green);
    let moss = fl::moss_persists(transmit, &place.active_sun(t_k));
    Some(Point {
        form,
        kept,
        alpha,
        green,
        floor: fl::floor(form, kept, green, aet, moss),
    })
}

// ---- THE NODE'S TABLE ---------------------------------------------------------------------------------------------------

/// The table's step in the air, K.
pub const TABLE_T_STEP_K: f64 = 0.25;
/// The table's step in the rain's logarithm.
pub const TABLE_LNQ_STEP: f64 = 0.1;
/// The table's capacities: from this, mm ...
pub const TABLE_W_LO_MM: f64 = 1.0;
/// ... at this many points an octave.
pub const TABLE_W_PER_OCTAVE: i64 = 3;

/// ★ A NODE'S TABLE (the study §7's tabulation; a numerical device, its error measured by the bench): α over the annual air,
/// the logarithm of the rain's factor on the node's own mean rain, and the bucket's capacity (logarithmic), and the green
/// share over the air and the rain — each at the node's place, read by multilinear interpolation. A cell blends the tables
/// of the four nodes round it bilinearly (the 8 km fields read smoothly, no node edge).
#[derive(Clone, Debug)]
pub struct NodeTable {
    pub rain_mm_yr: Gf,
    /// The node's year of demand at the datum (its row's), mm.
    pub pet_mm_yr: Gf,
    pub sigma_t_k: Gf,
    pub sigma_ln_rain: Gf,
    t0: Gf,
    nt: usize,
    q0: Gf,
    nq: usize,
    nw: usize,
    alpha: Vec<Gf>,
    green: Vec<Gf>,
    /// The year's demand at each row's air over the node's ([`PetLaw::seasons`] summed, over `pet_mm_yr`).
    pet_scale: Vec<Gf>,
}

/// The cell and the weight of a coordinate on a regular axis `x0 + i·step`, `n` points, held to its ends (a read outside
/// the table's range answers its edge: the bench sizes the range and counts such reads).
fn axis(x: Gf, x0: Gf, step: Gf, n: usize) -> (usize, Gf) {
    if n < 2 {
        return (0, Gf::ZERO);
    }
    let u = ((x - x0) / step).clamp(Gf::ZERO, Gf::from_i64(n as i64 - 1));
    let i = u.floor().to_i64_floor().clamp(0, n as i64 - 2) as usize;
    (i, u - Gf::from_i64(i as i64))
}

impl NodeTable {
    /// ★ A NODE'S TABLE at its `place` under its mean rain `rain_mm_yr` and its year of demand at the datum `pet_mm_yr`: the
    /// air from `t_lo_k` to `t_hi_k`, the rain's logarithm over `±lnq_half` about nought (nought: the mean alone), the
    /// capacities from [`TABLE_W_LO_MM`] past `w_hi_mm`; each row's height (the green share's pressure, the demand's) where
    /// the node's air is the row's ([`CellAir::height_of_k`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "a node's place, its rain and demand, and the table's three ranges"
    )]
    #[must_use]
    pub fn build(
        cover: &CoverClimate,
        air: &CellAir,
        law: &PetLaw,
        place: &Place,
        rain_mm_yr: Gf,
        pet_mm_yr: Gf,
        t_lo_k: Gf,
        t_hi_k: Gf,
        lnq_half: Gf,
        w_hi_mm: Gf,
    ) -> NodeTable {
        let t_step = Gf::from_f64(TABLE_T_STEP_K);
        let nt = ((t_hi_k - t_lo_k) / t_step).floor().to_i64_floor().max(0) as usize + 2;
        let q_step = Gf::from_f64(TABLE_LNQ_STEP);
        let half = (lnq_half / q_step).floor().to_i64_floor().max(0) + 1;
        let nq = if lnq_half > Gf::ZERO {
            2 * half as usize + 1
        } else {
            1
        };
        let q0 = if nq == 1 {
            Gf::ZERO
        } else {
            -(Gf::from_i64(half) * q_step)
        };
        let octaves =
            (w_hi_mm.greater(Gf::from_f64(TABLE_W_LO_MM * 2.0)) / Gf::from_f64(TABLE_W_LO_MM)).ln()
                / Gf::from_f64(std::f64::consts::LN_2);
        let nw = (octaves * Gf::from_i64(TABLE_W_PER_OCTAVE))
            .floor()
            .to_i64_floor()
            .max(1) as usize
            + 2;
        let mut alpha = Vec::with_capacity(nt * nq * nw);
        let mut green = Vec::with_capacity(nt * nq);
        let mut pet_scale = Vec::with_capacity(nt);
        let freezing = Gf::from_f64(273.15);
        for it in 0..nt {
            let t = t_lo_k + Gf::from_i64(it as i64) * t_step;
            let h = air.height_of_k(place.sea_air_k, t);
            let demand = law.seasons(place, t, h, pet_mm_yr);
            let year = demand.iter().fold(Gf::ZERO, |a, v| a + *v);
            pet_scale.push(if pet_mm_yr > Gf::ZERO {
                year / pet_mm_yr
            } else {
                Gf::ONE
            });
            let frozen: Vec<bool> = place.anomaly_k.iter().map(|a| t + *a <= freezing).collect();
            for iq in 0..nq {
                let rain = rain_mm_yr * (q0 + Gf::from_i64(iq as i64) * q_step).exp();
                green.push(green_at(cover, place, t, rain, h));
                let wet: Vec<Gf> = place.rain_share.iter().map(|r| *r * rain).collect();
                for iw in 0..nw {
                    alpha.push(bucket_alpha(&wet, &demand, &frozen, Self::w_at(iw)));
                }
            }
        }
        NodeTable {
            rain_mm_yr,
            pet_mm_yr,
            sigma_t_k: annual_sigma_k(place.a1_k),
            sigma_ln_rain: lognormal_sigma_of_mad(conrad_relative_variability(rain_mm_yr)),
            t0: t_lo_k,
            nt,
            q0,
            nq,
            nw,
            alpha,
            green,
            pet_scale,
        }
    }

    /// The year's demand at air `t_k`, mm.
    #[must_use]
    pub fn pet(&self, t_k: Gf) -> Gf {
        let (it, ft) = axis(t_k, self.t0, Gf::from_f64(TABLE_T_STEP_K), self.nt);
        let t1 = (it + 1).min(self.nt - 1);
        let (a, b) = (self.pet_scale[it], self.pet_scale[t1]);
        self.pet_mm_yr * (a + (b - a) * ft)
    }

    /// The capacity of the table's `iw`-th column, mm.
    fn w_at(iw: usize) -> Gf {
        Gf::from_f64(TABLE_W_LO_MM)
            * (Gf::from_i64(iw as i64) * Gf::from_f64(std::f64::consts::LN_2)
                / Gf::from_i64(TABLE_W_PER_OCTAVE))
            .exp()
    }

    /// Whether the air `t_k` lies inside the table's range.
    #[must_use]
    pub fn holds_t(&self, t_k: Gf) -> bool {
        t_k >= self.t0
            && t_k <= self.t0 + Gf::from_i64(self.nt as i64 - 1) * Gf::from_f64(TABLE_T_STEP_K)
    }

    /// α at air `t_k`, rain factor `e^lnq` and capacity `w_mm` (nought with no bucket; under [`TABLE_W_LO_MM`] the first
    /// column's — the bucket's own limit as it empties).
    #[must_use]
    pub fn alpha(&self, t_k: Gf, lnq: Gf, w_mm: Gf) -> Gf {
        if w_mm <= Gf::ZERO {
            return Gf::ZERO;
        }
        let (it, ft) = axis(t_k, self.t0, Gf::from_f64(TABLE_T_STEP_K), self.nt);
        let (iq, fq) = axis(lnq, self.q0, Gf::from_f64(TABLE_LNQ_STEP), self.nq);
        let lw = (w_mm / Gf::from_f64(TABLE_W_LO_MM)).ln() / Gf::from_f64(std::f64::consts::LN_2)
            * Gf::from_i64(TABLE_W_PER_OCTAVE);
        let (iw, fw) = axis(lw, Gf::ZERO, Gf::ONE, self.nw);
        let at = |a: usize, b: usize, c: usize| self.alpha[(a * self.nq + b) * self.nw + c];
        let (t1, q1) = ((it + 1).min(self.nt - 1), (iq + 1).min(self.nq - 1));
        let lerp = |x: Gf, y: Gf, f: Gf| x + (y - x) * f;
        let plane = |a: usize| {
            let lo = lerp(at(a, iq, iw), at(a, iq, iw + 1), fw);
            let hi = lerp(at(a, q1, iw), at(a, q1, iw + 1), fw);
            lerp(lo, hi, fq)
        };
        lerp(plane(it), plane(t1), ft)
    }

    /// The green share at air `t_k` and rain factor `e^lnq`.
    #[must_use]
    pub fn green(&self, t_k: Gf, lnq: Gf) -> Gf {
        let (it, ft) = axis(t_k, self.t0, Gf::from_f64(TABLE_T_STEP_K), self.nt);
        let (iq, fq) = axis(lnq, self.q0, Gf::from_f64(TABLE_LNQ_STEP), self.nq);
        let (t1, q1) = ((it + 1).min(self.nt - 1), (iq + 1).min(self.nq - 1));
        let at = |a: usize, b: usize| self.green[a * self.nq + b];
        let lerp = |x: Gf, y: Gf, f: Gf| x + (y - x) * f;
        lerp(
            lerp(at(it, iq), at(it, q1), fq),
            lerp(at(t1, iq), at(t1, q1), fq),
            ft,
        )
    }

    /// The table's size in entries (α's and the green share's).
    #[must_use]
    pub fn entries(&self) -> usize {
        self.alpha.len() + self.green.len()
    }
}

// ---- PART 3: THE SHARES ------------------------------------------------------------------------------------------------

/// ★ A CELL'S SHARES: each life form's share of its ground and the floor's five shares (`floor::Floor`'s order: broad-leaf
/// litter, needle litter, moss, living cover, soil), each the mean over the cell's outcomes (summing to one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shares {
    pub form: [Gf; LIFE_FORMS],
    pub floor: [Gf; 5],
}

impl Shares {
    /// No share.
    pub const NONE: Shares = Shares {
        form: [Gf::ZERO; LIFE_FORMS],
        floor: [Gf::ZERO; 5],
    };

    /// Adds `weight` of a point's outcome.
    pub fn add(&mut self, weight: Gf, p: &Point) {
        self.form[p.form as usize] += weight;
        let f = &p.floor;
        for (s, v) in self.floor.iter_mut().zip([
            f.broadleaf_litter,
            f.needle_litter,
            f.moss,
            f.living,
            f.soil,
        ]) {
            *s += weight * v;
        }
    }

    /// Adds `weight` of another cell's shares (a fold).
    pub fn add_shares(&mut self, weight: Gf, other: &Shares) {
        for (s, v) in self.form.iter_mut().zip(other.form) {
            *s += weight * v;
        }
        for (s, v) in self.floor.iter_mut().zip(other.floor) {
            *s += weight * v;
        }
    }
}

/// ★ THE EQUAL-PROBABILITY QUADRATURE of a standard normal pair: `m` strata a side (each `1/m` of probability), refined
/// `depth` times by halves where the outcome changes (the outcome is a step function of the years' offsets: an equal-weight
/// rule resolves its edge to `1/(m·2^depth)` of probability, where Gauss–Hermite's few unequal weights would draw the
/// share as terraces).
#[derive(Clone, Debug)]
pub struct Quadrature {
    m: usize,
    depth: u32,
}

impl Quadrature {
    /// The quadrature of `m` strata a side refined `depth` times.
    #[must_use]
    pub fn new(m: usize, depth: u32) -> Quadrature {
        Quadrature { m: m.max(1), depth }
    }
}

/// One stratum `[u0, u1] × [v0, v1]` of the quadrature's probability square.
#[derive(Clone, Copy, Debug)]
struct Stratum {
    u0: Gf,
    u1: Gf,
    v0: Gf,
    v1: Gf,
}

impl Stratum {
    /// Its four children, `x` faster: (0, 0), (1, 0), (0, 1), (1, 1).
    fn children(self) -> [Stratum; 4] {
        let (um, vm) = (
            (self.u0 + self.u1) * Gf::HALF,
            (self.v0 + self.v1) * Gf::HALF,
        );
        [
            Stratum {
                u1: um,
                v1: vm,
                ..self
            },
            Stratum {
                u0: um,
                v1: vm,
                ..self
            },
            Stratum {
                u1: um,
                v0: vm,
                ..self
            },
            Stratum {
                u0: um,
                v0: vm,
                ..self
            },
        ]
    }

    /// Its weight (its share of the probability).
    fn weight(self) -> Gf {
        (self.u1 - self.u0) * (self.v1 - self.v0)
    }

    /// The outcome at its probability midpoint.
    fn eval(self, eval: &dyn Fn(Gf, Gf) -> Option<Point>, evals: &mut usize) -> Option<Point> {
        *evals += 1;
        eval(
            normal_quantile((self.u0 + self.u1) * Gf::HALF),
            normal_quantile((self.v0 + self.v1) * Gf::HALF),
        )
    }
}

/// Whether two outcomes differ (their form or their kept types).
fn differ(a: &Option<Point>, b: &Option<Point>) -> bool {
    a.map(|p| (p.form, p.kept)) != b.map(|p| (p.form, p.kept))
}

/// ★ ONE STRATUM REFINED: its four children evaluated; a child whose side borders a different outcome — a sibling's, or
/// the outside's where its parent's side did (`sides`: left, right, bottom, top) — is refined again while `depth` lasts,
/// the rest kept at their midpoints. The edge between two outcomes is so followed down to `2^−depth` of the stratum.
fn refine(
    eval: &dyn Fn(Gf, Gf) -> Option<Point>,
    s: Stratum,
    sides: [bool; 4],
    depth: u32,
    out: &mut Shares,
    evals: &mut usize,
) {
    let kids = s.children();
    let p: Vec<Option<Point>> = kids.iter().map(|k| k.eval(eval, evals)).collect();
    for (c, kid) in kids.iter().enumerate() {
        let (cx, cy) = (c % 2, c.div_euclid(2));
        let across_x = differ(&p[2 * cy], &p[2 * cy + 1]);
        let across_y = differ(&p[cx], &p[cx + 2]);
        let flags = [
            if cx == 0 { sides[0] } else { across_x },
            if cx == 1 { sides[1] } else { across_x },
            if cy == 0 { sides[2] } else { across_y },
            if cy == 1 { sides[3] } else { across_y },
        ];
        if depth > 0 && flags.iter().any(|f| *f) {
            refine(eval, *kid, flags, depth - 1, out, evals);
        } else if let Some(pt) = &p[c] {
            out.add(kid.weight(), pt);
        }
    }
}

/// ★ THE EXPECTED OUTCOME OVER THE YEARS (B241 (3)(b)): `eval(z_T, z_P)` the point's outcome at the standard deviates of the
/// year's air and rain; the shares the outcomes' mean over the pair's law by `quad`, and the evaluations it took. A
/// stratum whose outcome differs from a side neighbour's is refined toward that side ([`refine`]). The law at each point is
/// BIOME1's as built.
#[must_use]
pub fn expected(eval: &dyn Fn(Gf, Gf) -> Option<Point>, quad: &Quadrature) -> (Shares, usize) {
    let m = quad.m;
    let step = Gf::ONE / Gf::from_i64(m as i64);
    let edge = |i: usize| Gf::from_i64(i as i64) * step;
    let mut evals = 0usize;
    let strata: Vec<Stratum> = (0..m * m)
        .map(|k| Stratum {
            u0: edge(k % m),
            u1: edge(k % m + 1),
            v0: edge(k.div_euclid(m)),
            v1: edge(k.div_euclid(m) + 1),
        })
        .collect();
    let centres: Vec<Option<Point>> = strata.iter().map(|s| s.eval(eval, &mut evals)).collect();
    // The tails past the outer strata's midpoints: each outer side probed at its finest stratum's midpoint, so an edge in
    // the last `1/(2m)` of probability is found as one between two strata is.
    let tip = step / Gf::from_i64(1i64 << (quad.depth + 1).min(40));
    let probe = |k: usize, side: usize, evals: &mut usize| -> bool {
        if quad.depth == 0 {
            return false;
        }
        let s = strata[k];
        let (u, v) = ((s.u0 + s.u1) * Gf::HALF, (s.v0 + s.v1) * Gf::HALF);
        let (u, v) = match side {
            0 => (tip, v),
            1 => (Gf::ONE - tip, v),
            2 => (u, tip),
            _ => (u, Gf::ONE - tip),
        };
        *evals += 1;
        differ(&eval(normal_quantile(u), normal_quantile(v)), &centres[k])
    };
    let mut out = Shares::NONE;
    for k in 0..m * m {
        let (i, j) = (k % m, k.div_euclid(m));
        let sides = [
            if i > 0 {
                differ(&centres[k - 1], &centres[k])
            } else {
                probe(k, 0, &mut evals)
            },
            if i + 1 < m {
                differ(&centres[k + 1], &centres[k])
            } else {
                probe(k, 1, &mut evals)
            },
            if j > 0 {
                differ(&centres[k - m], &centres[k])
            } else {
                probe(k, 2, &mut evals)
            },
            if j + 1 < m {
                differ(&centres[k + m], &centres[k])
            } else {
                probe(k, 3, &mut evals)
            },
        ];
        if quad.depth > 0 && sides.iter().any(|f| *f) {
            refine(eval, strata[k], sides, quad.depth - 1, &mut out, &mut evals);
        } else if let Some(p) = &centres[k] {
            out.add(strata[k].weight(), p);
        }
    }
    (out, evals)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_herbs_take_the_light_the_crowns_leave() {
        let g = Gf::from_f64;
        // Cai's own constant: trees and herbs absorb at most L together; a canopy at its light limit leaves no herbs.
        let (l, f) = (0.83, 0.5);
        let h = herb_floor(g(1.0e6), g(f), g(1.0 - l)).to_f64();
        assert!((h - (l - f) / (1.0 - f)).abs() < 1e-6, "{h}");
        assert!((f + (1.0 - f) * h - l).abs() < 1e-6);
        assert_eq!(herb_floor(g(1.0e6), g(0.9), g(1.0 - l)), Gf::ZERO);
        // The water limit binds where it is the lower; the smooth minimum sits under both.
        let dry = herb_floor(g(0.6), g(0.2), g(0.1)).to_f64();
        assert!(dry < 0.5 + 1e-9 && dry > 0.4, "{dry}");
        // No crowns: the herbs' light limit is the open land's.
        assert!((herb_floor(g(1.0e6), Gf::ZERO, g(0.1)).to_f64() - 0.9).abs() < 1e-6);
        // LPJ-GUESS's minimum: 4.6 mol a day — 26.1 W/m² of shortwave at Zhu's photon factor; a season at 200 W/m² needs 0.13
        // of it, a frozen season does not count, a dim one weighs by its own light.
        let place = |sun: Vec<Gf>, anomaly: Vec<Gf>| Place {
            sea_air_k: g(288.0),
            anomaly_k: anomaly,
            sun_w_m2: sun,
            rh: g(0.5),
            rain_share: vec![g(0.5); 2],
            pet_share: vec![g(0.5); 2],
            a1_k: g(10.0),
        };
        let need = LPJ_GRASS_PARFF_MIN_J * LPJ_CQ_MOL_J / LPJ_DAY_S / PPFD_MOL_J;
        let warm = lpj_floor_light(
            &place(vec![g(200.0), g(100.0)], vec![g(5.0), g(-30.0)]),
            g(288.0),
        );
        assert!(
            (warm.to_f64() - need / 200.0).abs() < 1e-9,
            "{}",
            warm.to_f64()
        );
        let dim = lpj_floor_light(&place(vec![g(10.0), g(200.0)], vec![Gf::ZERO; 2]), g(288.0));
        assert!(
            (dim.to_f64() - (10.0 + need) / 210.0).abs() < 1e-9,
            "{}",
            dim.to_f64()
        );
        assert_eq!(
            lpj_floor_light(&place(vec![g(200.0); 2], vec![Gf::ZERO; 2]), g(250.0)),
            Gf::ONE
        );
    }

    #[test]
    fn the_grass_takes_the_light_first_and_the_ferns_the_shade() {
        let g = Gf::from_f64;
        // Full light: the grass to its own limit, the ferns the rest of the herb layer; water-limited, the grass takes it all.
        assert!((grass_of_herbs(g(0.85), Gf::ZERO).to_f64() - 0.80).abs() < 1e-9);
        assert!((grass_of_herbs(g(0.40), Gf::ZERO).to_f64() - 0.40).abs() < 1e-9);
        // Under crowns passing 30 %: the grass a third of the floor; under 15 % none — the herb layer all ferns.
        assert!((grass_of_herbs(g(0.6), g(0.7)).to_f64() - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(grass_of_herbs(g(0.2), g(0.85)), Gf::ZERO);
        assert_eq!(grass_of_herbs(Gf::ZERO, Gf::ZERO), Gf::ZERO);
    }

    #[test]
    fn walters_layers_give_the_trees_what_passes_the_grass() {
        // Rain in the cool season over a thin topsoil: water passes below it and the trees take a share; the same rain over
        // the grass's full root depth: nothing passes. Rain with the demand: nothing passes either.
        let g = Gf::from_f64;
        let rain = [g(180.0), g(180.0), g(40.0), g(23.0)];
        let pet = [g(50.0), g(60.0), g(190.0), g(200.0)];
        let frozen = [false; 4];
        let thin = deep_share(&rain, &pet, &frozen, (g(22.0), g(98.0))).to_f64();
        let deep_soil = deep_share(&rain, &pet, &frozen, (g(91.5), g(30.0))).to_f64();
        assert!(thin > 0.1, "{thin}");
        assert!(deep_soil < thin, "{deep_soil} ≥ {thin}");
        assert_eq!(
            deep_share(&rain, &pet, &frozen, (g(22.0), Gf::ZERO)),
            Gf::ZERO
        );
        // The split: water-limited, the trees hold the deep share; energy-limited, the light's surplus; continuous at W = L.
        assert!((tree_share(g(0.5), (g(0.5), g(0.83)), g(0.2)).to_f64() - 0.2).abs() < 1e-9);
        let wet = tree_share(g(0.8), (g(3.0), g(0.83)), g(0.0)).to_f64();
        assert!(
            (wet - (3.0 - 0.83) / (3.0 - 0.8 * 0.83)).abs() < 1e-9,
            "{wet}"
        );
        assert!(tree_share(g(0.8), (g(0.83), g(0.83)), Gf::ZERO).to_f64() < 1e-9);
    }

    #[test]
    fn the_root_zone_bridges_the_dry_season() {
        // Rain all in one of two seasons, demand even: the dry season's deficit is half the year's evaporation, and the
        // longer return period asks for more (the drier years' deficits).
        let (p, e) = (Gf::from_i64(500), Gf::from_i64(500));
        let rain = [Gf::ONE, Gf::ZERO];
        let pet = [Gf::HALF, Gf::HALF];
        let two = root_zone_mm(
            p,
            e,
            (&rain, &pet),
            Gf::from_f64(ROOT_RETURN_SUMMERGREEN_YR),
        )
        .to_f64();
        let sixty = root_zone_mm(
            p,
            e,
            (&rain, &pet),
            Gf::from_f64(ROOT_RETURN_EVERGREEN_BROADLEAF_YR),
        )
        .to_f64();
        let aet = 500.0 - crate::climate::runoff_mm_yr(p, e).to_f64();
        assert!(
            (two - aet / 2.0).abs() < 25.0,
            "{two} against {}",
            aet / 2.0
        );
        assert!(sixty > two, "{sixty} ≤ {two}");
        // Rain where the demand is: no deficit.
        let even = [Gf::HALF, Gf::HALF];
        assert!(root_zone_mm(p, e, (&even, &pet), Gf::from_f64(60.0)).to_f64() < 1.0);
        assert_eq!(
            root_zone_mm(Gf::ZERO, e, (&rain, &pet), Gf::from_f64(2.0)),
            Gf::ZERO
        );
    }

    use super::*;
    use crate::substance::{SaturationCurve, bucket_flows};

    fn g(v: f64) -> Gf {
        Gf::from_f64(v)
    }

    fn close(a: Gf, b: f64, tol: f64) {
        assert!((a.to_f64() - b).abs() < tol, "{} against {b}", a.to_f64());
    }

    /// The closed-form bucket is B221's plain bucket: its year's evaporation is the year's input less what it passes on.
    #[test]
    fn the_closed_bucket_is_b221s_plain_bucket() {
        let seasons = |f: &dyn Fn(usize) -> f64| (0..16).map(|s| g(f(s))).collect::<Vec<_>>();
        type Case = (Vec<Gf>, Vec<Gf>, Vec<bool>, f64);
        let cases: Vec<Case> = vec![
            (
                seasons(&|_| 100.0),
                seasons(&|_| 75.0),
                vec![false; 16],
                150.0,
            ),
            (
                seasons(&|_| 20.0),
                seasons(&|_| 100.0),
                vec![false; 16],
                150.0,
            ),
            (
                seasons(&|s| if s < 6 { 90.0 } else { 10.0 }),
                seasons(&|s| if s < 6 { 20.0 } else { 120.0 }),
                vec![false; 16],
                60.0,
            ),
            (
                seasons(&|_| 50.0),
                seasons(&|s| if s < 8 { 5.0 } else { 70.0 }),
                (0..16).map(|s| s < 8).collect(),
                400.0,
            ),
            (seasons(&|_| 40.0), seasons(&|_| 60.0), vec![false; 16], 3.0),
        ];
        for (rain, pet, frozen, w) in cases {
            let a = bucket_alpha(&rain, &pet, &frozen, g(w));
            let flows = bucket_flows(&rain, &pet, &frozen, g(w), &SaturationCurve::Arno(Gf::ZERO));
            let input: f64 = rain.iter().map(|v| v.to_f64()).sum();
            let passed: f64 = flows.iter().map(|f| f.1.to_f64()).sum();
            let demand: f64 = pet
                .iter()
                .zip(&frozen)
                .filter(|(_, f)| !**f)
                .map(|(v, _)| v.to_f64())
                .sum();
            let want = (input - passed) / demand;
            assert!(
                (a.to_f64() - want).abs() < 2e-4,
                "α {} against the bisected bucket's {want} (w {w})",
                a.to_f64()
            );
        }
        // No bucket, no demand: nought.
        assert_eq!(
            bucket_alpha(&[g(10.0)], &[g(10.0)], &[false], Gf::ZERO),
            Gf::ZERO
        );
        assert_eq!(
            bucket_alpha(&[g(10.0)], &[g(10.0)], &[true], g(100.0)),
            Gf::ZERO
        );
        assert_eq!(bucket_alpha(&[], &[], &[], g(100.0)), Gf::ZERO);
        // A humid year evaporates at its potential; a dry one what falls.
        close(
            bucket_alpha(
                &seasons(&|_| 100.0),
                &seasons(&|_| 75.0),
                &[false; 16],
                g(150.0),
            ),
            1.0,
            1e-6,
        );
        close(
            bucket_alpha(
                &seasons(&|_| 20.0),
                &seasons(&|_| 100.0),
                &[false; 16],
                g(150.0),
            ),
            0.2,
            1e-3,
        );
    }

    /// Conrad's published table 4 (p. 6): 73 % at no rain, 35 at 100 mm, 16 at 1 000 mm, 14 at 3 000 mm, 13 at 12 000 mm.
    #[test]
    fn conrads_curve_answers_his_table() {
        for (p, v) in [
            (0.0, 0.73),
            (100.0, 0.355),
            (1_000.0, 0.164),
            (3_000.0, 0.1418),
            (12_000.0, 0.133),
        ] {
            close(conrad_relative_variability(g(p)), v, 0.001);
        }
        // The lognormal's mean absolute deviation is the asked one: E|X − 1| for ln X ~ N(−s²/2, s²), by the law's identity
        // and by a sum over the deviates.
        for v in [0.13, 0.2, 0.35, 0.73] {
            let s = lognormal_sigma_of_mad(g(v));
            close(
                Gf::TWO * (Gf::TWO * normal_cdf(s * Gf::HALF) - Gf::ONE),
                v,
                1e-6,
            );
            let n = 20_000;
            let mut mad = 0.0;
            for k in 0..n {
                let z = normal_quantile(g((f64::from(k) + 0.5) / f64::from(n))).to_f64();
                let x = (s * g(z) - s * s * Gf::HALF).exp().to_f64();
                mad += (x - 1.0).abs() / f64::from(n);
            }
            assert!((mad - v).abs() < 0.005, "{mad} against {v}");
        }
        assert_eq!(lognormal_sigma_of_mad(Gf::ZERO), Gf::ZERO);
    }

    #[test]
    fn the_normal_law_inverts() {
        for p in [
            1e-6, 0.01, 0.02425, 0.1, 0.3, 0.5, 0.77, 0.9, 0.98, 0.999_99,
        ] {
            let x = normal_quantile(g(p));
            close(normal_cdf(x), p, 2e-7);
        }
        close(normal_quantile(g(0.975)), 1.959_964, 1e-6);
        close(normal_cdf(Gf::ZERO), 0.5, 1e-9);
        assert_eq!(normal_quantile(Gf::ZERO).to_f64(), f64::NEG_INFINITY);
        assert_eq!(normal_quantile(Gf::ONE).to_f64(), f64::INFINITY);
    }

    /// Huybers & Curry's spread grows with the year's cycle: an equatorial sea's, a mid-continent's, a high continent's.
    #[test]
    fn the_years_spread_follows_the_years_cycle() {
        let s1 = annual_sigma_k(g(1.0)).to_f64();
        let s12 = annual_sigma_k(g(12.0)).to_f64();
        let s20 = annual_sigma_k(g(20.0)).to_f64();
        assert!((0.3..0.5).contains(&s1), "{s1}");
        assert!((1.1..1.5).contains(&s12), "{s12}");
        assert!((1.5..1.9).contains(&s20), "{s20}");
        assert_eq!(annual_sigma_k(Gf::ZERO), Gf::ZERO);
        // A pure annual cycle of amplitude 5 K over 16 seasons reads 5 K.
        let tau = std::f64::consts::TAU;
        let t: Vec<Gf> = (0..16)
            .map(|s| {
                let th = tau * f64::from(s) / 16.0 + 0.3;
                g(5.0) * cos_sin(g(if th >= tau { th - tau } else { th })).0
            })
            .collect();
        close(annual_harmonic_k(&t), 5.0, 1e-9);
        assert_eq!(annual_harmonic_k(&[g(1.0)]), Gf::ZERO);
        close(sin_pi(g(2.5)), 1.0, 1e-12);
        close(sin_pi(g(1.25)), -std::f64::consts::FRAC_1_SQRT_2, 1e-12);
    }

    /// The quadrature of a step at `z_T = c` reads `Φ(−c)` for the far side, to its refinement.
    #[test]
    fn the_quadrature_resolves_a_step() {
        let mk = |form: LifeForm| Point {
            form,
            kept: 0,
            alpha: Gf::ZERO,
            green: Gf::ZERO,
            floor: Floor::SOIL,
        };
        for c in [-1.3, -0.2, 0.0, 0.7, 2.1] {
            let eval = move |zt: Gf, _zp: Gf| {
                Some(mk(if zt.to_f64() > c {
                    LifeForm::Conifer
                } else {
                    LifeForm::Tundra
                }))
            };
            let (s, n) = expected(&eval, &Quadrature::new(8, 3));
            let want = 1.0 - normal_cdf(g(c)).to_f64();
            close(s.form[LifeForm::Conifer as usize], want, 1.0 / 64.0);
            let total: f64 = s.form.iter().map(|v| v.to_f64()).sum();
            close(g(total), 1.0, 1e-12);
            assert!(n >= 64, "{n}");
        }
        // One outcome everywhere: the base strata alone.
        let (s, n) = expected(&|_, _| Some(mk(LifeForm::Grass)), &Quadrature::new(4, 3));
        // (sixteen strata and the outer strata's sixteen tail probes)
        assert_eq!(n, 32);
        close(s.form[LifeForm::Grass as usize], 1.0, 1e-12);
        close(s.floor[4], 1.0, 1e-12);
        // No depth: the strata's centres.
        let (_, n) = expected(
            &|zt: Gf, _| {
                Some(mk(if zt > Gf::ZERO {
                    LifeForm::Bare
                } else {
                    LifeForm::Desert
                }))
            },
            &Quadrature::new(4, 0),
        );
        assert_eq!(n, 16);
    }

    /// The air at a point is the record's datum air less the lapse over its height; the demand falls with the air by
    /// Priestley–Taylor's own share and is the datum's at the datum.
    #[test]
    fn the_air_and_the_demand_are_the_chains_laws() {
        use crate::sea_wind::SeaWind;
        let cells = 16_200;
        let record = SeaWind {
            rows: 90,
            east_cms: vec![0; cells],
            north_cms: vec![0; cells],
            speed_cms: vec![0; cells],
            seasons: 4,
            cover: Vec::new(),
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            synoptic_m: 0,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: [100u8, 110, 120, 110]
                .iter()
                .flat_map(|&v| vec![v; cells])
                .collect(),
            season_sun_w_m2: vec![200; 4 * cells],
            rh: vec![128; cells],
            season_rain_share: vec![64; 4 * cells],
            season_pet_share: vec![64; 4 * cells],
            season_adiabatic: Vec::new(),
        };
        let air = CellAir::new(&record, g(0.0065), Gf::ZERO).expect("a record with its air");
        let dir = [Gf::ONE, Gf::ZERO, Gf::ZERO];
        let sea = air.sea_air_k(dir);
        close(sea, 110.0 + crate::sea_wind::SEASON_T_BASE_K as f64, 1e-9);
        let t = air.annual_k(sea, g(1_000.0));
        close(t, sea.to_f64() - 6.5, 1e-9);
        close(air.height_of_k(sea, t), 1_000.0, 1e-6);
        let flat = CellAir {
            lapse_k_m: Gf::ZERO,
            ..air.clone()
        };
        assert_eq!(flat.height_of_k(sea, t), Gf::ZERO);
        assert_eq!(
            CellAir::new(
                &SeaWind {
                    season_t_k: Vec::new(),
                    ..record.clone()
                },
                g(0.0065),
                Gf::ZERO
            )
            .map(|a| a.lapse_k_m),
            None
        );
        let words = BalanceWords {
            b_w_m2_k: g(1.9),
            kept: g(0.7),
            ice: true,
            t_mean_k: g(288.0),
            column_kg_m2: g(10_330.0),
            p_surf_pa: g(101_325.0),
            cp_j_kg_k: g(1_004.0),
            eps: g(0.622),
            diffusivity_m2_s: g(1.0e6),
            year_s: g(3.15e7),
        };
        let law = PetLaw {
            words,
            scale_height_m: g(8_000.0),
        };
        close(law.scale(g(288.0), g(288.0), Gf::ZERO), 1.0, 1e-12);
        // 10 K colder and 1 500 m up: the share falls (Δ halves), the thinner air lifts it a little.
        let up = law.scale(g(278.0), g(288.0), g(1_500.0)).to_f64();
        assert!((0.75..0.9).contains(&up), "{up}");
        assert_eq!(
            PetLaw {
                scale_height_m: Gf::ZERO,
                ..law
            }
            .scale(g(250.0), g(288.0), g(10.0)),
            Gf::ONE
        );
        let place = Place {
            sea_air_k: sea,
            anomaly_k: vec![g(-10.0), Gf::ZERO, g(10.0), Gf::ZERO],
            sun_w_m2: vec![g(200.0); 4],
            rh: g(0.5),
            rain_share: vec![g(0.25); 4],
            pet_share: vec![g(0.25); 4],
            a1_k: g(10.0),
        };
        let demand = law.seasons(&place, sea, Gf::ZERO, g(800.0));
        close(demand.iter().fold(Gf::ZERO, |a, v| a + *v), 800.0, 1e-9);
        // A place whose year evaporates at its potential: α one; its share of the green under the light.
        let a = place_alpha(&place, &law, sea, Gf::ZERO, g(1_600.0), g(800.0), g(150.0));
        close(a, 1.0, 1e-6);
    }

    /// A record of four seasons on the whole sphere: the place's reading, the node's table against the laws it tabulates
    /// (exact on its rows, interpolated between), the point's outcome, and the shares' fold.
    #[test]
    fn the_nodes_table_reads_the_laws_it_tabulates() {
        use crate::sea_wind::SeaWind;
        use crate::substance::SubstanceWords;
        let cells = 16_200;
        let record = SeaWind {
            rows: 90,
            east_cms: vec![0; cells],
            north_cms: vec![0; cells],
            speed_cms: vec![0; cells],
            seasons: 4,
            cover: Vec::new(),
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            synoptic_m: 0,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: [97u8, 112, 127, 112]
                .iter()
                .flat_map(|&v| vec![v; cells])
                .collect(),
            season_sun_w_m2: vec![180; 4 * cells],
            rh: vec![160; cells],
            season_rain_share: [100u8, 60, 20, 60]
                .iter()
                .flat_map(|&v| vec![v; cells])
                .collect(),
            season_pet_share: [20u8, 60, 100, 60]
                .iter()
                .flat_map(|&v| vec![v; cells])
                .collect(),
            season_adiabatic: Vec::new(),
        };
        let words = SubstanceWords {
            has_air: true,
            age_yr: 4_500_000_000,
            year_s: 365 * 86_400,
            p_sea_pa: Some(101_325),
            scale_height_m: Some(8_000),
        };
        let cover = CoverClimate::new(&record, &words, 0).expect("the plants' record");
        let wet = WetClimate::new(&record, &words).expect("the seasons' shares");
        let air = CellAir::new(&record, g(0.0065), Gf::ZERO).expect("the air");
        let law = PetLaw {
            words: BalanceWords {
                b_w_m2_k: g(1.9),
                kept: g(0.7),
                ice: true,
                t_mean_k: g(288.0),
                column_kg_m2: g(10_330.0),
                p_surf_pa: g(101_325.0),
                cp_j_kg_k: g(1_004.0),
                eps: g(0.622),
                diffusivity_m2_s: g(1.0e6),
                year_s: g(3.15e7),
            },
            scale_height_m: g(8_000.0),
        };
        assert!(law.scale(g(280.0), g(288.0), Gf::ZERO).to_f64() < 1.0);
        let airless = PetLaw {
            words: BalanceWords {
                p_surf_pa: Gf::ZERO,
                ..law.words
            },
            ..law
        };
        assert_eq!(airless.scale(g(250.0), g(288.0), g(10.0)), Gf::ONE);
        let dir = [Gf::ZERO, Gf::ONE, Gf::ZERO];
        let place = Place::at(&cover, &wet, &air, dir).expect("a place");
        close(place.sea_air_k, 285.0, 1e-9);
        close(place.a1_k, 15.0, 1e-9);
        // An air record of another grid is no place.
        let other = SeaWind {
            rows: 45,
            east_cms: vec![0; 4_050],
            season_t_k: vec![100; 4 * 4_050],
            ..record.clone()
        };
        let small = CellAir::new(&other, g(0.0065), Gf::ZERO).expect("its air");
        assert_eq!(Place::at(&cover, &wet, &small, dir), None);
        // The table: exact on its rows, between them within the step's change.
        let table = NodeTable::build(
            &cover,
            &air,
            &law,
            &place,
            g(700.0),
            g(900.0),
            g(270.0),
            g(290.0),
            g(0.3),
            g(300.0),
        );
        assert!(table.entries() > 0);
        assert!(table.holds_t(g(280.0)));
        assert!(!table.holds_t(g(260.0)));
        let t = g(280.0);
        let h = air.height_of_k(place.sea_air_k, t);
        close(
            table.alpha(t, Gf::ZERO, g(64.0)),
            place_alpha(&place, &law, t, h, g(700.0), g(900.0), g(64.0)).to_f64(),
            1e-9,
        );
        close(
            table.green(t, Gf::ZERO),
            green_at(&cover, &place, t, g(700.0), h).to_f64(),
            1e-9,
        );
        let year: f64 = law
            .seasons(&place, t, h, g(900.0))
            .iter()
            .map(|v| v.to_f64())
            .sum();
        close(table.pet(t), year, 1e-9);
        let between = table.alpha(g(280.1), g(0.05), g(80.0)).to_f64();
        let direct = place_alpha(
            &place,
            &law,
            g(280.1),
            air.height_of_k(place.sea_air_k, g(280.1)),
            g(700.0) * g(0.05).exp(),
            g(900.0),
            g(80.0),
        )
        .to_f64();
        assert!(
            (between - direct).abs() < 0.02,
            "{between} against {direct}"
        );
        assert_eq!(table.alpha(t, Gf::ZERO, Gf::ZERO), Gf::ZERO);
        close(
            table.alpha(t, Gf::ZERO, g(0.5)),
            table.alpha(t, Gf::ZERO, g(1.0)).to_f64(),
            1e-12,
        );
        // The mean alone (no rain axis) and the table's edges held.
        let mean = NodeTable::build(
            &cover,
            &air,
            &law,
            &place,
            g(700.0),
            g(900.0),
            g(280.0),
            g(280.5),
            Gf::ZERO,
            g(10.0),
        );
        close(
            mean.alpha(g(250.0), g(1.0), g(10.0)),
            mean.alpha(g(280.0), Gf::ZERO, g(10.0)).to_f64(),
            1e-12,
        );
        // The point's outcome, and none without a season.
        let p = point(
            &place,
            t,
            g(700.0),
            g(900.0),
            table.alpha(t, Gf::ZERO, g(64.0)),
            table.green(t, Gf::ZERO),
            g(365.0),
        )
        .expect("a point");
        let total = p.floor.broadleaf_litter
            + p.floor.needle_litter
            + p.floor.moss
            + p.floor.living
            + p.floor.soil;
        close(total, 1.0, 1e-9);
        let bare = Place {
            anomaly_k: Vec::new(),
            ..place.clone()
        };
        assert_eq!(
            point(&bare, t, g(700.0), g(900.0), Gf::ONE, Gf::ZERO, g(365.0)),
            None
        );
        // A place frozen all year holds no green.
        assert_eq!(
            green_at(&cover, &place, g(250.0), g(700.0), Gf::ZERO),
            Gf::ZERO
        );
        // The shares fold linearly.
        let mut s = Shares::NONE;
        s.add(g(0.25), &p);
        let mut fold = Shares::NONE;
        fold.add_shares(g(2.0), &s);
        close(fold.form[p.form as usize], 0.5, 1e-12);
        // Outcomes that are none somewhere: the quadrature keeps only the points that are.
        let none_low = |zt: Gf, _zp: Gf| (zt > Gf::ZERO).then_some(p);
        let (s, _) = expected(&none_low, &Quadrature::new(4, 2));
        close(s.form[p.form as usize], 0.5, 1.0 / 32.0);
    }

    #[test]
    fn a_cells_soil_is_its_own() {
        let gathered = gathered_depth_m(g(4.5e9)).to_f64();
        assert!((5.0..6.5).contains(&gathered), "{gathered}");
        let cell = |potential: f64, depth: f64| SoilCell {
            slope: g(0.3),
            k_p: Gf::ZERO,
            k_c: Gf::ZERO,
            divergence: g(1e-4),
            potential: g(potential),
            depth_m: g(depth),
        };
        assert_eq!(cell_depth_m(&cell(-1.0, 0.0), g(4.5e9)), Gf::ZERO);
        close(cell_depth_m(&cell(32.0, 11.9), g(4.5e9)), gathered, 1e-9);
        close(cell_depth_m(&cell(2.0, 0.75), g(4.5e9)), 0.75, 1e-12);
        close(cell_depth_m(&cell(20.0, 7.5), g(4.5e9)), gathered, 1e-9);
        close(capacity_mm(g(1.0)), 150.0, 1e-9);
        assert_eq!(capacity_mm(g(-1.0)), Gf::ZERO);
    }

    /// ★ B315: a warm year whose every season's rain is twice its demand keeps its grass green all year; with its rain in half
    /// the seasons the topsoil empties through the dry half and those seasons fall dormant; a year colder than the warmth's base
    /// holds none green.
    #[test]
    fn the_grass_greens_by_its_warmth_and_its_water() {
        let n = 16;
        let place = |rain: Vec<Gf>| Place {
            sea_air_k: g(288.15),
            anomaly_k: vec![Gf::ZERO; n],
            sun_w_m2: vec![g(200.0); n],
            rh: g(0.6),
            rain_share: rain,
            pet_share: vec![g(1.0 / 16.0); n],
            a1_k: Gf::ZERO,
        };
        let even = place(vec![g(1.0 / 16.0); n]);
        let days = g(365.25 / 16.0);
        assert_eq!(
            grass_green_seasons(&even, g(288.15), (g(1000.0), g(500.0)), g(90.0), days),
            0xFFFF
        );
        let half: Vec<Gf> = (0..n)
            .map(|s| if s < 8 { g(1.0 / 8.0) } else { Gf::ZERO })
            .collect();
        let mask =
            grass_green_seasons(&place(half), g(288.15), (g(500.0), g(900.0)), g(90.0), days);
        assert_eq!(mask & 0xFF, 0xFF, "{mask:#06x}");
        assert!(mask & 0xF000 == 0, "{mask:#06x}");
        assert_eq!(
            grass_green_seasons(&even, g(276.15), (g(1000.0), g(500.0)), g(90.0), days),
            0
        );
        assert_eq!(
            grass_green_seasons(&even, g(288.15), (g(1000.0), g(500.0)), g(90.0), Gf::ZERO),
            0
        );
    }
}
