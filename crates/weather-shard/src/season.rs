//! ★ THE SEASON'S AIR AND ITS STORM BELTS (the weather design §3.3 WM1–WM2, §17): the chain's seasons blended at the season's
//! angle the almanac reads, and the belts of latitude where a storm grows faster than the friction spins it down.
//!
//! - **The season.** The chain holds `M` seasons, season `m` at the angle `λ_m = 2π·(m + ½)/M` along the year (the chain's
//!   own `sin δ = sin ε·sin λ`, `λ = 0` the north's spring equinox — `vd_terrain::seasons::sun`); the live season blends the
//!   two seasons around the almanac's `λ` (`vd_core::almanac::Sun::season_angle`), so no season boundary is ever a step.
//! - **The gradient a storm feels.** The temperature contrast across a row's own deformation radius north and south of
//!   it (the Eady problem's meridional scale, [`SeasonAir::storm_gradient`]) — never a row's own land-and-sea scatter.
//! - **The belts.** In each hemisphere, every run of rows inside the storm zone (supercritical and outgrowing the friction,
//!   [`crate::laws::Air::zone_growth`]); a belt's storms are born at its row of fastest net growth.
//! - **The tropopause** (the design's U-W3, the owner's choice on its numbers): Robinson & Catling 2014's 0.1 bar, or the
//!   skin law `T_skin = T_e·2^(−1/4)` reached at the climate's own lapse — both here, both measured.
//!
//! **Example.** The home planet in its northern winter: a belt from about 40° to 65° N, its fastest growth near 55° N.

use vd_terrain::sea_wind::SeasonRows;

/// One season's air by latitude: each row's centre latitude (radians, south to north), its temperature (K) and its wind
/// east and north (m/s).
#[derive(Clone, Debug, PartialEq)]
pub struct SeasonAir {
    /// Each row's centre latitude, radians.
    pub lat: Vec<f64>,
    /// Each row's mean temperature, K.
    pub t_k: Vec<f64>,
    /// Each row's mean wind toward the east, m/s.
    pub east_ms: Vec<f64>,
    /// Each row's mean wind toward the north, m/s.
    pub north_ms: Vec<f64>,
}

/// The centre latitude of row `r` of `rows` equal-angle rows from the south pole, radians.
#[must_use]
pub fn row_latitude(r: usize, rows: usize) -> f64 {
    -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (2 * r + 1) as f64 / (2 * rows) as f64
}

/// ★ THE SEASON'S AIR at the season's angle `lambda` (radians along the year): the chain's two seasons around it, blended by
/// where `lambda` falls between their centres. `None` for a record with no season or no row.
#[must_use]
pub fn season_air(record: &SeasonRows, lambda: f64) -> Option<SeasonAir> {
    let (rows, seasons) = (record.rows as usize, record.seasons as usize);
    if rows == 0 || seasons == 0 {
        return None;
    }
    let x = (lambda / std::f64::consts::TAU * seasons as f64 - 0.5).rem_euclid(seasons as f64);
    let m0 = (x.floor() as usize) % seasons;
    let m1 = (m0 + 1) % seasons;
    let w = x - x.floor();
    let blend = |column: &[i32], per: f64| -> Vec<f64> {
        (0..rows)
            .map(|r| {
                let a = f64::from(column[m0 * rows + r]);
                let b = f64::from(column[m1 * rows + r]);
                (a + (b - a) * w) / per
            })
            .collect()
    };
    Some(SeasonAir {
        lat: (0..rows).map(|r| row_latitude(r, rows)).collect(),
        t_k: blend(&record.t_mk, 1_000.0),
        east_ms: blend(&record.east_mms, 1_000.0),
        north_ms: blend(&record.north_mms, 1_000.0),
    })
}

impl SeasonAir {
    /// The northward temperature gradient of row `r`, K/m, on a body of radius `radius_m`: centred between its neighbours,
    /// one-sided at the poles' rows — the climate grid's own gradient, at its row's scale.
    #[must_use]
    pub fn gradient(&self, r: usize, radius_m: f64) -> f64 {
        let last = self.lat.len() - 1;
        let (lo, hi) = (r.saturating_sub(1), (r + 1).min(last));
        (self.t_k[hi] - self.t_k[lo]) / (radius_m * (self.lat[hi] - self.lat[lo]))
    }

    /// The temperature at latitude `lat`, K: linear between the two rows around it, the end row's beyond the end rows.
    #[must_use]
    pub fn temperature_at(&self, lat: f64) -> f64 {
        let last = self.lat.len() - 1;
        let above = self.lat.partition_point(|&l| l < lat).min(last);
        let below = above.saturating_sub(1);
        let span = self.lat[above] - self.lat[below];
        if span <= 0.0 {
            return self.t_k[above];
        }
        let w = ((lat - self.lat[below]) / span).clamp(0.0, 1.0);
        self.t_k[below] + (self.t_k[above] - self.t_k[below]) * w
    }

    /// ★ THE GRADIENT A STORM FEELS at row `r` (the Eady problem's own meridional scale): the contrast across the
    /// deformation radius `half_width_m` north and south of the row, K/m — the zone the storm's circulation spans, so a
    /// row's land-and-sea scatter, far smaller than any storm, never splits a belt. The span is the latitudes it reaches
    /// on the sphere (a pole's side ends at the pole).
    #[must_use]
    pub fn storm_gradient(&self, r: usize, radius_m: f64, half_width_m: f64) -> f64 {
        let half = std::f64::consts::FRAC_PI_2;
        let reach = half_width_m / radius_m;
        let (south, north) = (
            (self.lat[r] - reach).max(-half),
            (self.lat[r] + reach).min(half),
        );
        (self.temperature_at(north) - self.temperature_at(south)) / (radius_m * (north - south))
    }
}

/// One storm belt of a season: the rows it spans and the row its storms are born at (its fastest net growth).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Belt {
    /// Its southern and northern rows (inclusive).
    pub rows: (usize, usize),
    /// The row of its fastest net growth.
    pub core: usize,
}

/// ★ THE SEASON'S STORM BELTS on `air`: in each hemisphere, every run of rows whose net growth is positive, with the row of
/// its fastest net growth. South to north.
#[must_use]
pub fn belts(air: &crate::laws::Air, season: &SeasonAir) -> Vec<Belt> {
    let net: Vec<Option<f64>> = (0..season.lat.len())
        .map(|r| {
            let (lat, t) = (season.lat[r], season.t_k[r]);
            let reach = air.deformation_radius(lat, t);
            air.zone_growth(lat, t, season.storm_gradient(r, air.radius_m, reach))
        })
        .collect();
    let mut out = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for (r, here) in net.iter().enumerate() {
        // A run never spans the equator: the two hemispheres' storms turn opposite ways.
        let crosses = r > 0 && (season.lat[r] >= 0.0) != (season.lat[r - 1] >= 0.0);
        let grows = here.is_some();
        match run {
            Some((start, _)) if grows && !crosses => run = Some((start, r)),
            Some(span) => {
                out.push(span);
                run = grows.then_some((r, r));
            }
            None => run = grows.then_some((r, r)),
        }
    }
    out.extend(run);
    out.into_iter()
        .map(|(a, b)| Belt {
            rows: (a, b),
            core: (a..=b)
                .max_by(|&x, &y| net[x].unwrap_or(0.0).total_cmp(&net[y].unwrap_or(0.0)))
                .unwrap_or(a),
        })
        .collect()
}

/// ★ THE TROPOPAUSE BY ROBINSON & CATLING (2014): the 0.1 bar level, at the scale height `scale_height_m` over a surface at
/// `surface_pa` — `H·ln(p_s / 10⁴ Pa)`; nought for air thinner than 0.1 bar (no troposphere under it).
#[must_use]
pub fn tropopause_robinson_catling_m(surface_pa: f64, scale_height_m: f64) -> f64 {
    (scale_height_m * (surface_pa / 1.0e4).ln()).max(0.0)
}

/// ★ THE TROPOPAUSE BY THE SKIN LAW (Pierrehumbert 2010): where the air, cooling from `surface_k` at the lapse `lapse_k_m`,
/// reaches the skin temperature `T_e·2^(−1/4)` of the equilibrium temperature `equilibrium_k`.
#[must_use]
pub fn tropopause_skin_m(surface_k: f64, equilibrium_k: f64, lapse_k_m: f64) -> f64 {
    ((surface_k - equilibrium_k * 2f64.powf(-0.25)) / lapse_k_m).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laws::Air;

    fn earth() -> Air {
        Air {
            radius_m: 6.371e6,
            gravity_mps2: 9.81,
            spin_radps: 7.292e-5,
            molar_mass_kg_mol: 0.028_96,
            tropopause_m: 11_000.0,
        }
    }

    /// A season record of `rows` rows and two seasons: a cold-poled one (`T = 300 − 50·sin²φ`) and an even one.
    fn record(rows: usize) -> SeasonRows {
        let even = vec![288_000; rows];
        let poled: Vec<i32> = (0..rows)
            .map(|r| {
                let s = row_latitude(r, rows).sin();
                (1_000.0 * (300.0 - 50.0 * s * s)).round() as i32
            })
            .collect();
        SeasonRows {
            rows: rows as u32,
            seasons: 2,
            t_mk: [poled, even].concat(),
            east_mms: vec![0; 2 * rows],
            north_mms: vec![0; 2 * rows],
        }
    }

    #[test]
    fn the_season_blends_the_chains_two_seasons_around_its_angle() {
        let rec = record(90);
        // At season 0's own centre (λ = π/2 of two seasons): season 0 alone.
        let at0 = season_air(&rec, std::f64::consts::FRAC_PI_2).expect("a season");
        assert!((at0.t_k[45] - f64::from(rec.t_mk[45]) / 1_000.0).abs() < 1.0e-9);
        // Halfway to season 1: the mean of the two.
        let mid = season_air(&rec, std::f64::consts::PI).expect("a season");
        let want = (f64::from(rec.t_mk[0]) + 288_000.0) / 2_000.0;
        assert!((mid.t_k[0] - want).abs() < 1.0e-9, "{} {want}", mid.t_k[0]);
        // The year wraps: a full turn is the same season.
        let wrapped = season_air(&rec, std::f64::consts::FRAC_PI_2 + std::f64::consts::TAU)
            .expect("a season");
        assert_eq!(wrapped, at0);
        assert!(
            season_air(
                &SeasonRows {
                    rows: 0,
                    ..rec.clone()
                },
                0.0
            )
            .is_none()
        );
        assert!((row_latitude(0, 2) + std::f64::consts::FRAC_PI_4).abs() < 1.0e-12);
    }

    #[test]
    fn a_cold_poled_season_has_a_storm_belt_in_each_hemisphere_and_an_even_one_has_none() {
        let rec = record(90);
        let air = earth();
        let poled = season_air(&rec, std::f64::consts::FRAC_PI_2).expect("a season");
        let found = belts(&air, &poled);
        assert_eq!(found.len(), 2, "{found:?}");
        let (south, north) = (found[0], found[1]);
        assert!(poled.lat[south.core] < 0.0 && poled.lat[north.core] > 0.0);
        // Its storms grow fastest in the mid-latitudes.
        let core = poled.lat[north.core].to_degrees();
        assert!((25.0..70.0).contains(&core), "{core}");
        let even = season_air(&rec, 1.5 * std::f64::consts::PI).expect("a season");
        assert!(belts(&air, &even).is_empty());
    }

    #[test]
    fn the_two_tropopause_laws_read_earths_published_heights() {
        // Earth: 0.1 bar at 8.5 km scale height over 1 013 hPa; the skin law at 6.5 K/km from 288 K over 255 K.
        let rc = tropopause_robinson_catling_m(101_325.0, 8_500.0);
        assert!((19_000.0..20_500.0).contains(&rc), "{rc}");
        let skin = tropopause_skin_m(288.0, 255.0, 0.006_5);
        assert!((11_000.0..11_500.0).contains(&skin), "{skin}");
        assert_eq!(tropopause_robinson_catling_m(5_000.0, 8_500.0), 0.0);
        assert_eq!(tropopause_skin_m(200.0, 255.0, 0.006_5), 0.0);
    }
}
