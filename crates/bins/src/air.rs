//! ★ THE BODY'S AIR AS ITS PHYSICS FEELS IT (the weather design §18, slice W4.4; ruling B403): the realm's medium — the air's
//! density at a point by the barometric law from the told charter, and the wind there from the body's own climate — built by the
//! composition root and injected as [`vd_sim::stub::drive::RealmMedium`], as the gravity field is. Nothing about it crosses a
//! realm's boundary (D-MOVE-1 M2a): the charter is the realm's own told statement, the climate record its own solve's.
//!
//! THE DENSITY: the ideal gas at the sea's level, `ρ₀ = p_s·μ/(R·T_s)`, falling by the charter's own scale height,
//! `ρ(h) = ρ₀·e^(−h/H)`, `h` over the sea's level (the datum the charter's words hold at, B25) — and UNDER it too, growing as the law
//! says (ruling B403, WQ13 (a): a hull 4 km down in a dry basin feels about 1.6 times the sea's air; B26's hold is the look's
//! alone). No cap: deep inside the body the number grows past any drag the integrator keeps finite, which it reads as none.
//! THE WIND: the climate record's year-mean surface wind (east and north per climate cell, cm/s), between the cells' centres, the
//! same at every height — REGISTERED: the season's wind (the told season), the surface layer's profile and the wind aloft owed.
//!
//! **Example.** The home planet's charter (101 325 Pa, 288 K, 29 g/mol, 8.4 km): `ρ₀` ≈ 1.23 kg/m³; 4 km under the sea's level
//! `ρ₀·e^(4/8.4)` ≈ 1.98 kg/m³; a 50 t hull of 12 m² at rest in a 10 m/s wind is pushed at about 0.012 m/s².

use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_core::law::{Medium, MediumFn};
use vd_core::look::BodyCharter;
use vd_terrain::sea_wind::SeaWind;

/// The molar gas constant, J/(mol·K).
const GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618;

/// ★ THE AIR'S FACTS the medium reads: its density at the sea's level, its scale height, the sea's radius from the body's centre.
#[derive(Clone, Copy, Debug, PartialEq, bevy_ecs::prelude::Resource)]
pub struct AirFacts {
    pub sea_density_kgpm3: f64,
    pub scale_height_m: f64,
    pub sea_radius_m: f64,
}

impl AirFacts {
    /// The facts of a told charter's air over the sea's sphere of `sea_radius_m`; `None` for a body that states no air (its
    /// surface pressure, temperature, molar mass or scale height missing or nought).
    #[must_use]
    pub fn of(charter: &BodyCharter, sea_radius_m: f64) -> Option<AirFacts> {
        let pressure = f64::from(charter.p_surf_pa?);
        let t = f64::from(charter.t_surface_mk?) / 1000.0;
        let mu = f64::from(charter.mu_q8?) / 256.0 * 1.0e-3;
        let scale_height_m = f64::from(charter.scale_height_m?);
        stated(pressure, t, mu, scale_height_m).then(|| AirFacts {
            sea_density_kgpm3: pressure * mu / (GAS_CONSTANT_J_MOL_K * t),
            scale_height_m,
            sea_radius_m,
        })
    }

    /// ★ THE BAROMETRIC LAW at `at` (the body's frame, metres from its centre), over and under the sea's level alike.
    #[must_use]
    pub fn density_at(&self, at: DVec3) -> f64 {
        self.sea_density_kgpm3 * (-(at.length() - self.sea_radius_m) / self.scale_height_m).exp()
    }
}

/// Whether every word of an air is a positive number.
fn stated(pressure: f64, t: f64, mu: f64, scale_height_m: f64) -> bool {
    pressure > 0.0 && t > 0.0 && mu > 0.0 && scale_height_m > 0.0
}

/// ★ THE CLIMATE'S WIND AT A POINT of the body's frame (pole on +Z): the record's year-mean wind east and north of the climate
/// cells round it, between their centres (rows south first, twice as many columns from longitude nought; the outermost rows held),
/// as a vector — east along the axis's turn, north across it (the client's clouds read it so); nought at a pole or with no cells.
#[must_use]
pub fn wind_at(wind: &SeaWind, at: DVec3) -> DVec3 {
    let rows = wind.rows as usize;
    let columns = 2 * rows;
    let across = DVec3::new(-at.y, at.x, 0.0);
    if rows == 0 || wind.east_cms.len() != rows * columns || across.length_squared() <= 0.0 {
        return DVec3::ZERO;
    }
    let n = at.normalize();
    let lat = n.z.clamp(-1.0, 1.0).asin();
    let lon = n.y.atan2(n.x);
    let y = ((lat / std::f64::consts::PI + 0.5) * rows as f64 - 0.5).clamp(0.0, (rows - 1) as f64);
    let x = (lon / std::f64::consts::TAU).rem_euclid(1.0) * columns as f64 - 0.5;
    let (y0, fy) = (y.floor() as usize, y.fract());
    let y1 = (y0 + 1).min(rows - 1);
    let fx = x - x.floor();
    let x0 = (x.floor() as i64).rem_euclid(columns as i64) as usize;
    let x1 = (x0 + 1) % columns;
    let cell = |r: usize, c: usize| {
        let i = r * columns + c;
        DVec3::new(
            f64::from(wind.east_cms[i]) / 100.0,
            f64::from(wind.north_cms[i]) / 100.0,
            0.0,
        )
    };
    let w = cell(y0, x0)
        .lerp(cell(y0, x1), fx)
        .lerp(cell(y1, x0).lerp(cell(y1, x1), fx), fy);
    let east = across.normalize();
    east * w.x + n.cross(east) * w.y
}

/// ★ THE REALM'S MEDIUM from its air's facts and (when it has landed) its climate's wind.
#[must_use]
pub fn medium_of(air: AirFacts, wind: Option<Arc<SeaWind>>) -> MediumFn {
    MediumFn(Arc::new(move |at, _| Medium {
        density_kgpm3: air.density_at(at),
        wind_mps: wind.as_deref().map_or(DVec3::ZERO, |w| wind_at(w, at)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home() -> BodyCharter {
        BodyCharter {
            gravity_mm_s2: 9_821,
            bulk_density_kgm3: 5_514,
            escape_velocity_mps: 11_190,
            insolation_q12: 3_065,
            t_eq_mk: 236_795,
            t_surface_mk: Some(288_000),
            bond_albedo_q12: 1_228,
            mu_q8: Some(29 * 256),
            scale_height_m: Some(8_400),
            p_surf_pa: Some(101_325),
            tau_vis_q12: None,
            tau_ir_q12: None,
            day_s: None,
            obliquity_cos_q1024: None,
            water_km3: None,
            sea_offset_mm: None,
            elastic_thickness_m: None,
            ecc_q16: 1_130,
            year_s: 34_766_100,
            flags: 0,
            gm_m3_s2: 398_600_441_800_000,
        }
    }

    #[test]
    fn the_air_follows_the_barometric_law_over_and_under_the_sea() {
        let air = AirFacts::of(&home(), 6.0e6).expect("air");
        assert!(
            (air.sea_density_kgpm3 - 1.227).abs() < 0.01,
            "{}",
            air.sea_density_kgpm3
        );
        let at = |h: f64| DVec3::new(0.0, 0.0, 6.0e6 + h);
        assert!((air.density_at(at(0.0)) - air.sea_density_kgpm3).abs() < 1.0e-12);
        let ratio = air.density_at(at(-4_000.0)) / air.sea_density_kgpm3;
        assert!(
            (ratio - (4_000.0f64 / 8_400.0).exp()).abs() < 1.0e-9,
            "{ratio}"
        );
        assert!(air.density_at(at(8_400.0)) < air.sea_density_kgpm3 / 2.7);
    }

    #[test]
    fn a_body_with_no_air_states_none() {
        let airless = BodyCharter {
            p_surf_pa: None,
            ..home()
        };
        assert_eq!(AirFacts::of(&airless, 6.0e6), None);
        let no_height = BodyCharter {
            scale_height_m: Some(0),
            ..home()
        };
        assert_eq!(AirFacts::of(&no_height, 6.0e6), None);
        assert!(!stated(1.0, 0.0, 1.0, 1.0));
        assert!(!stated(1.0, 1.0, 0.0, 1.0));
        assert!(!stated(0.0, 1.0, 1.0, 1.0));
    }

    fn uniform_wind(rows: u32, east: i16, north: i16) -> SeaWind {
        let n = (2 * rows * rows) as usize;
        SeaWind {
            rows,
            east_cms: vec![east; n],
            north_cms: vec![north; n],
            speed_cms: vec![0; n],
            seasons: 0,
            cover: Vec::new(),
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            synoptic_m: 0,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: Vec::new(),
            season_sun_w_m2: Vec::new(),
            rh: Vec::new(),
            season_rain_share: Vec::new(),
            season_pet_share: Vec::new(),
            season_adiabatic: Vec::new(),
        }
    }

    #[test]
    fn the_wind_blows_east_and_north_in_the_bodys_own_axes() {
        let wind = uniform_wind(8, 500, 200);
        // On the equator at longitude nought: east is +Y, north +Z.
        let w = wind_at(&wind, DVec3::new(6.0e6, 0.0, 0.0));
        assert!((w - DVec3::new(0.0, 5.0, 2.0)).length() < 1.0e-9, "{w:?}");
        // Round the circle the cells' columns wrap; at a pole there is no east.
        let back = wind_at(&wind, DVec3::new(-6.0e6, -1.0, 0.0));
        assert!((back.length() - 29.0f64.sqrt()).abs() < 1.0e-6);
        assert_eq!(wind_at(&wind, DVec3::new(0.0, 0.0, 6.0e6)), DVec3::ZERO);
        assert_eq!(
            wind_at(&uniform_wind(0, 0, 0), DVec3::new(6.0e6, 0.0, 0.0)),
            DVec3::ZERO
        );
        // Far south the outermost row is held.
        let south = wind_at(&wind, DVec3::new(1.0, 0.0, -6.0e6));
        assert!((south.length() - 29.0f64.sqrt()).abs() < 1.0e-6);
    }

    #[test]
    fn the_medium_reads_the_air_and_the_wind_when_it_has_landed() {
        let air = AirFacts::of(&home(), 6.0e6).expect("air");
        let at = DVec3::new(6.0e6, 0.0, 0.0);
        let still = medium_of(air, None).at(at, 0.0);
        assert_eq!(still.wind_mps, DVec3::ZERO);
        assert!((still.density_kgpm3 - air.sea_density_kgpm3).abs() < 1.0e-12);
        let windy = medium_of(air, Some(Arc::new(uniform_wind(8, 500, 0)))).at(at, 0.0);
        assert!((windy.wind_mps - DVec3::new(0.0, 5.0, 0.0)).length() < 1.0e-9);
    }
}
