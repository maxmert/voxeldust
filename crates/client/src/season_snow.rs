//! ★ THE SEASON'S SNOW PACK (WP5 slice W5.1; the weather design §7.4's WL36, WM7's WL32–WL34): the snow a climate cell holds
//! at each height through its year — a closed form of the climate record the client already holds (T3 class 1: both hosts may
//! compute it; no byte crosses for it), drawn as LOOK (WQ3 (a): no collision).
//!
//! THE BUCKET at each 100 m over the sea's level, stepped eight times a season through three years to its periodic state:
//! - **What falls**: the season's rain read back from the record's cover by the convective law's inverse (the cover IS the
//!   season's rain, `vd_terrain::seasons::cover`; `clouds_media.wesl`'s `season_rain_mm_h`), as snow by Jennings, Winchell,
//!   Livneh & Molotch 2018 at the air there (the season's surface air at the sea's level less the body's lapse, the cell's
//!   humidity) — WL32.
//! - **What melts**: the surface energy balance at a melting surface, `Q = SW↓(1 − α) + LW↓ − σT₀⁴ + Q_H + Q_E` (WL34, Hock
//!   2005; the degree-day factor refused): `SW↓` the record's season sunlight at the surface; `α` fresh snow's 0.7 (B279's); `LW↓`
//!   by Brutsaert 1975's clear-sky emissivity `1.24·(e_a/T)^(1/7)` raised by the season's cover, Bolz 1949's `(1 + 0.22·C²)` (a
//!   named Earth fit); `Q_H`, `Q_E` the bulk transfers `ρ·c_p·C_H·U·(T − T₀)` and `ρ·L_s·C_H·U·(q − q₀)` in the season's wind, `C_H`
//!   1.5 × 10⁻³ over snow (a named Earth reading, Andreas 1987's range); melt where `Q` passes nought, `Q/(ρ_w·L_f)`; the vapour the
//!   air takes from the snow (`Q_E` under nought) sublimates it. The seasons' means stand for the day (the day's cycle's melt
//!   REGISTERED).
//! THE LINE a season's step draws: the lowest level holding snow, and over it the snow's depth a metre of height (the snow water
//! 500 m higher, at a seasonal pack's density, Sturm et al. 2010's 250 kg/m³ reading — named). Folded to latitude bands over each
//! band's LAND (the drawing's table, [`zonal_rows`]): a band where most of the land holds no seasonal snow draws none.

use vd_core::look::BodyCharter;
use vd_terrain::sea_wind::{SEASON_T_BASE_K, SeaWind};

/// Steps a season (the forcing between the seasons' centres, linearly).
pub const SUBSTEPS: usize = 8;
/// The levels' step and count over the sea's level, metres.
pub const LEVEL_STEP_M: f64 = 100.0;
pub const LEVELS: usize = 91;
/// The years stepped to the pack's periodic state.
const YEARS: usize = 3;
/// The drawing's latitude bands (south first) and the table's rows: a header, then two bands a row.
pub const BANDS: usize = 32;
pub const TABLE_ROWS: usize = 1 + BANDS / 2;
/// No seasonal snow at any level: the line this far over the sea's level.
pub const NO_LINE_M: f32 = 1.0e6;

const SIGMA: f64 = 5.670_374_419e-8;
const FREEZING_K: f64 = 273.15;
const RHO_WATER: f64 = 1_000.0;
const LATENT_FUSION: f64 = crate::surface::LATENT_HEAT_FUSION_J_KG;
const LATENT_SUBLIMATION: f64 = 2.834e6;
const GAS_CONSTANT: f64 = 8.314_462_618;
const SNOW_ALBEDO: f64 = crate::surface::SNOW_EDGE_ALBEDO;
const BULK_TRANSFER: f64 = 1.5e-3;
const CLOUD_LW: f64 = 0.22;
const SEASONAL_DENSITY: f64 = 250.0;
/// The snow water under which a level holds no snow, m (a millimetre).
const HELD_M: f64 = 1.0e-3;
/// The convective law's constants (`vd_terrain::seasons::cover`).
const CONVECTIVE_AT_ONE_MM: f64 = 0.245;
const CONVECTIVE_PER_EFOLD: f64 = 0.125;

/// ★ A BODY'S SEASON PACK: for each climate cell and each step of the year (`seasons · SUBSTEPS`, the step's middle), the line
/// over the sea's level (metres; [`NO_LINE_M`] where no level holds snow) and the depth a metre over it.
#[derive(Clone, Debug, PartialEq)]
pub struct SeasonPack {
    pub rows: u32,
    pub steps: usize,
    pub line_m: Vec<f32>,
    pub gain: Vec<f32>,
}

/// The body's air the pack reads: its lapse (K/m), its surface pressure (Pa), its scale height (m) and its molar mass (kg/mol).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackAir {
    pub lapse_k_m: f64,
    pub p_surf_pa: f64,
    pub scale_height_m: f64,
    pub mu_kg_mol: f64,
}

impl PackAir {
    /// A told charter's air; `None` for a body that states none.
    #[must_use]
    pub fn of(charter: &BodyCharter) -> Option<PackAir> {
        let lapse_k_m =
            vd_terrain::climate::lapse_rate_k_m(charter.gravity_mm_s2, charter.mu_q8).to_f64();
        let air = PackAir {
            lapse_k_m,
            p_surf_pa: f64::from(charter.p_surf_pa?),
            scale_height_m: f64::from(charter.scale_height_m?),
            mu_kg_mol: f64::from(charter.mu_q8?) / 256.0 * 1.0e-3,
        };
        (air.lapse_k_m > 0.0 && air.p_surf_pa > 0.0 && air.scale_height_m > 0.0 && air.mu_kg_mol > 0.0)
            .then_some(air)
    }
}

/// The saturation vapour pressure over water at `t` kelvin, hPa (Magnus, the WMO's form).
fn saturation_hpa(t: f64) -> f64 {
    6.112 * (17.67 * (t - FREEZING_K) / (t - 29.65)).exp()
}

/// The saturation vapour pressure over ice at `t` kelvin, hPa (Magnus, the WMO's form over ice).
fn saturation_ice_hpa(t: f64) -> f64 {
    6.112 * (22.46 * (t - FREEZING_K) / (t - 0.53)).exp()
}

/// The snow's share of what falls at `t_c` °C and `rh` (a share): Jennings et al. 2018's logistic.
fn snow_share(t_c: f64, rh: f64) -> f64 {
    1.0 / (1.0 + (-10.04 + 1.41 * t_c + 0.09 * 100.0 * rh).exp())
}

/// The season's mean rain, m of water a second, of its cover by the convective law's inverse; none with no cover.
fn rain_of_cover(cover: f64) -> f64 {
    if cover <= 0.0 {
        return 0.0;
    }
    ((cover - CONVECTIVE_AT_ONE_MM) / CONVECTIVE_PER_EFOLD).exp() / 1_000.0 / 86_400.0
}

/// One season's forcing at a cell: the sea-level air (K), the rain (m/s of water), the sunlight at the surface (W/m²), the
/// wind's speed (m/s), the cover.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Forcing {
    t_k: f64,
    rain: f64,
    sun: f64,
    wind: f64,
    cover: f64,
}

impl Forcing {
    fn mix(self, b: Forcing, w: f64) -> Forcing {
        let m = |x: f64, y: f64| x + (y - x) * w;
        Forcing {
            t_k: m(self.t_k, b.t_k),
            rain: m(self.rain, b.rain),
            sun: m(self.sun, b.sun),
            wind: m(self.wind, b.wind),
            cover: m(self.cover, b.cover),
        }
    }
}

/// Each season's forcing at cell `c`; `None` for a record without the seasons' air, sunlight or cover.
fn forcings(record: &SeaWind, c: usize) -> Option<Vec<Forcing>> {
    let n = record.east_cms.len();
    let s = record.seasons as usize;
    let held = |len: usize| s > 0 && len == s * n;
    if !(held(record.season_t_k.len()) && held(record.season_sun_w_m2.len()) && held(record.cover.len())) {
        return None;
    }
    let winds = held(record.season_east_cms.len()) && held(record.season_north_cms.len());
    Some(
        (0..s)
            .map(|k| {
                let i = k * n + c;
                let cover = f64::from(record.cover[i]) / 255.0;
                let wind = if winds {
                    f64::from(record.season_east_cms[i]).hypot(f64::from(record.season_north_cms[i])) / 100.0
                } else {
                    f64::from(record.speed_cms[c]) / 100.0
                };
                Forcing {
                    t_k: SEASON_T_BASE_K as f64 + f64::from(record.season_t_k[i]),
                    rain: rain_of_cover(cover),
                    sun: f64::from(record.season_sun_w_m2[i]),
                    wind,
                    cover,
                }
            })
            .collect(),
    )
}

/// ★ ONE STEP OF THE BUCKET at a level: the snow water `swe` (m) after `dt` seconds of the forcing `f` at `z` metres over the
/// sea's level, the cell's humidity `rh`.
fn step(swe: f64, f: Forcing, z: f64, rh: f64, air: PackAir, dt: f64) -> f64 {
    let t = f.t_k - air.lapse_k_m * z;
    let snowfall = f.rain * snow_share(t - FREEZING_K, rh);
    let p = air.p_surf_pa * (-z / air.scale_height_m).exp();
    let p_hpa = p / 100.0;
    let e_a = rh * saturation_hpa(t);
    let emissivity = (1.24 * (e_a / t).powf(1.0 / 7.0) * (1.0 + CLOUD_LW * f.cover * f.cover)).min(1.0);
    let rho_air = p * air.mu_kg_mol / (GAS_CONSTANT * t);
    let c_p = 3.5 * GAS_CONSTANT / air.mu_kg_mol;
    let sensible = rho_air * c_p * BULK_TRANSFER * f.wind * (t - FREEZING_K);
    let q_air = 0.622 * e_a / p_hpa;
    // The melt: the balance at a melting surface (0 °C). The vapour the snow gives the air: at the snow's own surface, which
    // stands at the air's temperature under freezing (saturation over ice there) — a cold pack loses little.
    let q_melting = 0.622 * saturation_hpa(FREEZING_K) / p_hpa;
    let t_surface = t.min(FREEZING_K);
    let q_surface = 0.622 * saturation_ice_hpa(t_surface) / p_hpa;
    let latent_melting = rho_air * LATENT_SUBLIMATION * BULK_TRANSFER * f.wind * (q_air - q_melting);
    let energy = f.sun * (1.0 - SNOW_ALBEDO) + emissivity * SIGMA * t.powi(4)
        - SIGMA * FREEZING_K.powi(4)
        + sensible
        + latent_melting;
    let melt = energy.max(0.0) / (RHO_WATER * LATENT_FUSION);
    let vapour = rho_air * BULK_TRANSFER * f.wind * (q_surface - q_air);
    let sublimation = vapour.max(0.0) / RHO_WATER;
    (swe + (snowfall - melt - sublimation) * dt).max(0.0)
}

/// ★ THE PACK OF ONE CELL: its line and depth a metre at each step of the last of the years stepped.
fn cell_pack(seasons: &[Forcing], rh: f64, air: PackAir, year_s: f64) -> (Vec<f32>, Vec<f32>) {
    let s = seasons.len();
    let steps = s * SUBSTEPS;
    let dt = year_s / steps as f64;
    // The forcing at each step's middle, between the seasons' centres.
    let forcing: Vec<Forcing> = (0..steps)
        .map(|i| {
            let place = (i as f64 + 0.5) / SUBSTEPS as f64 - 0.5;
            let first = place.floor();
            let a = (first as i64).rem_euclid(s as i64) as usize;
            seasons[a].mix(seasons[(a + 1) % s], place - first)
        })
        .collect();
    let mut swe = vec![[0.0f64; LEVELS]; steps];
    let mut level = [0.0f64; LEVELS];
    for _ in 0..YEARS {
        for (i, f) in forcing.iter().enumerate() {
            for (j, w) in level.iter_mut().enumerate() {
                *w = step(*w, *f, j as f64 * LEVEL_STEP_M, rh, air, dt);
            }
            swe[i] = level;
        }
    }
    let mut lines = Vec::with_capacity(steps);
    let mut gains = Vec::with_capacity(steps);
    let reach = (500.0 / LEVEL_STEP_M) as usize;
    for column in &swe {
        match column.iter().position(|w| *w > HELD_M) {
            Some(j) => {
                let up = column[(j + reach).min(LEVELS - 1)];
                let rise = ((j + reach).min(LEVELS - 1) - j).max(1) as f64 * LEVEL_STEP_M;
                lines.push((j as f64 * LEVEL_STEP_M) as f32);
                gains.push(((up - column[j]).max(0.0) * RHO_WATER / SEASONAL_DENSITY / rise) as f32);
            }
            None => {
                lines.push(NO_LINE_M);
                gains.push(0.0);
            }
        }
    }
    (lines, gains)
}

/// ★ THE BODY'S SEASON PACK from its climate record and its told charter, over the cells whose land share (`land`, the record's
/// cell order; empty: every cell) passes a twentieth; the rest hold no line. `None` for a record without the seasons' air,
/// sunlight and cover, or a body that states no air.
#[must_use]
pub fn season_pack(record: &SeaWind, charter: &BodyCharter, land: &[f32]) -> Option<SeasonPack> {
    let air = PackAir::of(charter)?;
    let n = record.east_cms.len();
    let s = record.seasons as usize;
    forcings(record, 0)?;
    let steps = s * SUBSTEPS;
    let year_s = charter.year_s as f64;
    let cells: Vec<usize> = (0..n).collect();
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let chunk = n.div_ceil(threads.max(1)).max(1);
    let mut line_m = vec![NO_LINE_M; n * steps];
    let mut gain = vec![0.0f32; n * steps];
    std::thread::scope(|scope| {
        let handles: Vec<_> = cells
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|&c| {
                            let on_land = land.get(c).is_none_or(|l| *l > 0.05);
                            let packed = on_land
                                .then(|| forcings(record, c))
                                .flatten()
                                .map(|f| {
                                    let rh = f64::from(record.rh.get(c).copied().unwrap_or(204)) / 255.0;
                                    cell_pack(&f, rh, air, year_s)
                                });
                            (c, packed)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for handle in handles {
            for (c, packed) in handle.join().unwrap_or_default() {
                if let Some((lines, gains)) = packed {
                    line_m[c * steps..(c + 1) * steps].copy_from_slice(&lines);
                    gain[c * steps..(c + 1) * steps].copy_from_slice(&gains);
                }
            }
        }
    });
    Some(SeasonPack {
        rows: record.rows,
        steps,
        line_m,
        gain,
    })
}

/// ★ THE DRAWING'S TABLE AT A SEASON (the angle `λ`, radians from the north's spring equinox): each latitude band's line over the
/// ladder radius (the sea's level `datum_m` over it added) and its depth a metre, folded over the band's land (each cell by its
/// land share and its area) — the land share's median line, a band most of whose land holds none drawing none — the steps round
/// the season blended linearly. The header row `[bands, 1, 0, 0]`, then two bands a row `[line, gain, line, gain]`.
#[must_use]
pub fn zonal_rows(pack: &SeasonPack, land: &[f32], season: f64, datum_m: f64) -> Vec<[f32; 4]> {
    let rows = pack.rows as usize;
    let columns = 2 * rows;
    let place = (season / std::f64::consts::TAU).rem_euclid(1.0) * pack.steps as f64 - 0.5;
    let first = place.floor();
    let a = (first as i64).rem_euclid(pack.steps as i64) as usize;
    let b = (a + 1) % pack.steps;
    let w = (place - first) as f32;
    let mut bands: Vec<Vec<(f32, f32, f32)>> = vec![Vec::new(); BANDS];
    for r in 0..rows {
        let lat = ((r as f64 + 0.5) / rows as f64 - 0.5) * std::f64::consts::PI;
        let band = (((lat / std::f64::consts::PI + 0.5) * BANDS as f64) as usize).min(BANDS - 1);
        let area = lat.cos() as f32;
        for col in 0..columns {
            let c = r * columns + col;
            let share = land.get(c).copied().unwrap_or(1.0);
            if share <= 0.05 {
                continue;
            }
            let at = |k: usize| (pack.line_m[c * pack.steps + k], pack.gain[c * pack.steps + k]);
            let ((la, ga), (lb, gb)) = (at(a), at(b));
            let line = if la >= NO_LINE_M || lb >= NO_LINE_M {
                if w < 0.5 { la } else { lb }
            } else {
                la + (lb - la) * w
            };
            bands[band].push((line, ga + (gb - ga) * w, share * area));
        }
    }
    let mut out = vec![[BANDS as f32, 1.0, 0.0, 0.0]];
    let folded: Vec<(f32, f32)> = bands
        .iter_mut()
        .map(|cells| {
            let total: f32 = cells.iter().map(|c| c.2).sum();
            if total <= 0.0 {
                return (NO_LINE_M, 0.0);
            }
            cells.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mut acc = 0.0;
            let median = cells
                .iter()
                .find(|c| {
                    acc += c.2;
                    acc >= 0.5 * total
                })
                .map_or(NO_LINE_M, |c| c.0);
            if median >= NO_LINE_M {
                return (NO_LINE_M, 0.0);
            }
            let held: Vec<&(f32, f32, f32)> = cells.iter().filter(|c| c.0 < NO_LINE_M).collect();
            let weight: f32 = held.iter().map(|c| c.2).sum();
            let gain = held.iter().map(|c| c.1 * c.2).sum::<f32>() / weight.max(f32::MIN_POSITIVE);
            (median + datum_m as f32, gain)
        })
        .collect();
    for pair in folded.chunks(2) {
        out.push([pair[0].0, pair[0].1, pair[1].0, pair[1].1]);
    }
    out
}

/// ★ THE BENCH'S DUMP OF ONE CELL'S YEAR (`VD_SEASON_SNOW_DUMP=<cell>`): each step's forcing at the sea's level and the snow water
/// (mm) at every 500 m, the last year stepped — the pack's own numbers, for reading a line against its record.
#[must_use]
pub fn dump_cell(record: &SeaWind, charter: &BodyCharter, c: usize) -> Vec<String> {
    let (Some(air), Some(seasons)) = (PackAir::of(charter), forcings(record, c)) else {
        return Vec::new();
    };
    let rh = f64::from(record.rh.get(c).copied().unwrap_or(204)) / 255.0;
    let s = seasons.len();
    let steps = s * SUBSTEPS;
    let dt = charter.year_s as f64 / steps as f64;
    let mut level = [0.0f64; LEVELS];
    let mut out = vec![format!("cell {c} seasons {s} rh {rh:.2} lapse {:.4}", air.lapse_k_m)];
    for year in 0..YEARS {
        for i in 0..steps {
            let place = (i as f64 + 0.5) / SUBSTEPS as f64 - 0.5;
            let first = place.floor();
            let a = (first as i64).rem_euclid(s as i64) as usize;
            let f = seasons[a].mix(seasons[(a + 1) % s], place - first);
            for (j, w) in level.iter_mut().enumerate() {
                *w = step(*w, f, j as f64 * LEVEL_STEP_M, rh, air, dt);
            }
            if year + 1 == YEARS {
                let swe: Vec<String> = (0..LEVELS).step_by(5).map(|j| format!("{:.0}", level[j] * 1_000.0)).collect();
                out.push(format!(
                    "step {i:2} T {:.1}C P {:.2}mm/d sun {:.0} wind {:.1} | swe mm by 500 m: {}",
                    f.t_k - FREEZING_K,
                    f.rain * 86_400_000.0,
                    f.sun,
                    f.wind,
                    swe.join(" ")
                ));
            }
        }
    }
    out
}

/// ★ EACH BAND'S SEASON OVER ITS LAND (the census beside the lines): the land-weighted surface air at the sea's level (°C), the
/// rain (mm/day) and the sunlight at the surface (W/m²) at a season (the angle `λ`), the nearer season's; `None` where a band
/// holds no land or the record no seasons' air.
#[must_use]
pub fn band_forcing(record: &SeaWind, land: &[f32], season: f64) -> Vec<Option<(f64, f64, f64)>> {
    let rows = record.rows as usize;
    let columns = 2 * rows;
    let s = record.seasons as usize;
    let k = if s == 0 {
        0
    } else {
        ((season / std::f64::consts::TAU).rem_euclid(1.0) * s as f64).floor() as usize % s
    };
    let mut sums = vec![(0.0, 0.0, 0.0, 0.0); BANDS];
    for r in 0..rows {
        let lat = ((r as f64 + 0.5) / rows as f64 - 0.5) * std::f64::consts::PI;
        let band = (((lat / std::f64::consts::PI + 0.5) * BANDS as f64) as usize).min(BANDS - 1);
        for col in 0..columns {
            let c = r * columns + col;
            let w = f64::from(land.get(c).copied().unwrap_or(0.0)) * lat.cos();
            if w <= 0.0 {
                continue;
            }
            if let Some(f) = forcings(record, c).and_then(|f| f.get(k).copied()) {
                let e = &mut sums[band];
                e.0 += w * (f.t_k - FREEZING_K);
                e.1 += w * f.rain * 1_000.0 * 86_400.0;
                e.2 += w * f.sun;
                e.3 += w;
            }
        }
    }
    sums.iter()
        .map(|e| (e.3 > 0.0).then(|| (e.0 / e.3, e.1 / e.3, e.2 / e.3)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn earth_air() -> PackAir {
        PackAir {
            lapse_k_m: 0.0065,
            p_surf_pa: 101_325.0,
            scale_height_m: 8_400.0,
            mu_kg_mol: 0.029,
        }
    }

    fn season(t_k: f64, rain_mm_day: f64, sun: f64) -> Forcing {
        Forcing {
            t_k,
            rain: rain_mm_day / 1_000.0 / 86_400.0,
            sun,
            wind: 3.0,
            cover: 0.5,
        }
    }

    #[test]
    fn a_cold_winter_lays_snow_low_and_a_warm_summer_melts_it() {
        // Four seasons: winter at −10 °C at the sea, spring 2 °C, summer 15 °C, autumn 3 °C, 3 mm/day.
        let seasons = [
            season(263.15, 3.0, 60.0),
            season(275.15, 3.0, 180.0),
            season(288.15, 3.0, 260.0),
            season(276.15, 3.0, 120.0),
        ];
        let (lines, gains) = cell_pack(&seasons, 0.8, earth_air(), 31_557_600.0);
        assert_eq!(lines.len(), 4 * SUBSTEPS);
        // The winter's middle (season 0's centre) holds snow down to the sea; the line climbs through spring into summer and
        // comes down again in autumn (MEASURED: the summer's middle at 1.3 km, the winter's pack lingering in the cold air there).
        let at = |season: usize| lines[season * SUBSTEPS + SUBSTEPS / 2];
        assert_eq!(at(0), 0.0, "{lines:?}");
        assert!(at(2) > at(1) && at(2) > 1_000.0, "{lines:?}");
        assert!(at(3) < at(2), "{lines:?}");
        assert!(gains[SUBSTEPS / 2] > 0.0);
    }

    #[test]
    fn a_warm_year_holds_no_snow_and_the_laws_read_as_published() {
        let seasons = [season(300.0, 5.0, 250.0); 4];
        let (lines, _) = cell_pack(&seasons, 0.7, earth_air(), 31_557_600.0);
        // The air reaches 0 °C at 4.1 km: the year's snow lies only high (MEASURED at 3.7 km, where the low wind's melt barely
        // passes the snowfall at +3 °C), never low.
        assert!(lines.iter().all(|l| *l > 3_000.0), "{lines:?}");
        // Jennings's even split where `α + βT + γRH` is nought: 3.93 °C at 50 % humidity, 0.93 °C at 97 %; Magnus at 0 °C.
        assert!((snow_share(3.929, 0.5) - 0.5).abs() < 1.0e-3);
        assert!((snow_share(0.929, 0.97) - 0.5).abs() < 1.0e-3);
        assert!((saturation_hpa(FREEZING_K) - 6.112).abs() < 1.0e-9);
        assert!((saturation_ice_hpa(FREEZING_K) - 6.112).abs() < 1.0e-9);
        assert!(saturation_ice_hpa(253.15) < saturation_hpa(253.15));
        assert_eq!(rain_of_cover(0.0), 0.0);
        assert!((rain_of_cover(0.245) * 86_400.0 * 1_000.0 - 1.0).abs() < 1.0e-9);
    }

    #[test]
    fn the_table_folds_each_band_over_its_land() {
        // Two rows of four cells, one step a season of two: the southern row snowy at 300 m, the northern none.
        let pack = SeasonPack {
            rows: 2,
            steps: 2,
            line_m: vec![300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0, 300.0]
                .into_iter()
                .chain(vec![NO_LINE_M; 8])
                .collect(),
            gain: vec![0.002; 8].into_iter().chain(vec![0.0; 8]).collect(),
        };
        let land = vec![1.0; 8];
        let rows = zonal_rows(&pack, &land, 0.0, 10.0);
        assert_eq!(rows.len(), TABLE_ROWS);
        assert_eq!(rows[0], [BANDS as f32, 1.0, 0.0, 0.0]);
        let bands: Vec<(f32, f32)> = rows[1..].iter().flat_map(|r| [(r[0], r[1]), (r[2], r[3])]).collect();
        let south = bands[BANDS / 4];
        let north = bands[3 * BANDS / 4];
        assert_eq!(south, (310.0, 0.002));
        assert_eq!(north, (NO_LINE_M, 0.0));
        // No land: no line.
        let sea = zonal_rows(&pack, &[0.0; 8], 0.0, 10.0);
        assert!(sea[1..].iter().all(|r| r[0] >= NO_LINE_M && r[2] >= NO_LINE_M));
    }
}
