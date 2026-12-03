//! ★ SHELTERED WATER'S WIND (ruling B348; `docs/investigation/2026-12-01/rivers_sources.md` pass 7): the wind a narrower river's
//! surface feels, and whether it ripples at all. Today's sea rule (Cox & Munk 1954's clean surface at the climate's wind, with its
//! 0.003 regression intercept) drew every creek uniformly rough; sheltered water is glassy under two laws:
//! - **THE ONSET** (Donelan & Pierson 1987, as Hayes et al. 2013 apply it — read at source): a wind wave grows where the air's input
//!   `β_g/ω = 0.194 (ρa/ρf)[U(π/k)/c − 1]²` passes the water's viscous decay `β_ν/ω = 4νf k/c`, `c² = γk/ρf + g/k`, the air's log
//!   profile `U(z) = (u*/κ) ln(z/z₀)` over the water's own roughness `z₀ = 0.0144 u*²/g + 0.11 νa/u*` (Garratt 1977; Nikuradse).
//!   Under the least `u*` that grows any wave the surface is a mirror (Paquier et al. 2016: its wrinkles ≲ 4·10⁻⁸ in slope variance).
//!   Fresh water on Earth: ~1.7–2.0 m/s at 10 m (the research's solve; Foroughan et al. 2022 measured ~1.5 m/s at 3 m on Lake Geneva).
//! - **THE CALM LEE** (Markfort et al. 2012, a wind tunnel and a Minnesota lake): behind a canopy edge the air separates and the water
//!   feels no stress for `x_r ≈ 2.6 h` — a river narrower than that between tree-lined banks takes none.
//!
//! **INTERIMS (registered):** the air's and the water's properties are Earth's at 20 °C, NAMED (each body's own air and liquid owed);
//! the open wind over a grass bank by the log law over Wieringa's open-grass roughness (named); the wind under the crowns (Harman &
//! Finnigan 2007) not yet built — the lee from the nearest crown upwind (the crowns as a Boolean field of the stand's cover and size).
//!
//! **Example.** The savanna's 4 m creek under 15 m trees: its lee 39 m, the creek calm whatever the climate's wind — a mirror but for
//! its current's own waves (R3); the same creek in open grass under a 3 m/s wind: 1.8 m/s at a metre, past the onset's 1.5 m/s there.

/// Donelan & Pierson 1987's growth constant (their 0.194; Donelan & Plant 2009: valid over temperatures and under Martian air), named.
pub const ONSET_GROWTH: f64 = 0.194;
/// Garratt 1977's Charnock constant for the water's aerodynamic roughness, named.
pub const CHARNOCK: f64 = 0.0144;
/// Nikuradse's smooth-surface roughness constant (the viscous sublayer's `0.11 ν/u*`), named.
pub const SMOOTH_ROUGHNESS: f64 = 0.11;
/// Von Kármán's constant.
pub const KARMAN: f64 = 0.41;
/// ★ Markfort et al. 2012's reattachment behind a canopy edge, in canopy heights (2.6; 6.2 behind a solid step), named.
pub const CANOPY_LEE: f64 = 2.6;
/// The open grass's aerodynamic roughness, m (Wieringa 1993's open flat grass, named).
pub const GRASS_Z0_M: f64 = 0.03;
/// Water's surface tension (N/m), density (kg/m³) and kinematic viscosity (m²/s) at 20 °C, named.
pub const WATER_GAMMA: f64 = 0.0728;
pub const WATER_RHO: f64 = 1_000.0;
pub const WATER_NU: f64 = 1.0e-6;
/// Earth's surface air at 20 °C: density (kg/m³) and kinematic viscosity (m²/s), named (each body's own air owed).
pub const AIR_RHO: f64 = 1.204;
pub const AIR_NU: f64 = 1.51e-5;
/// The height the water's wind is read at (m): the first metre over it.
pub const WATER_WIND_Z_M: f64 = 1.0;

/// The air's speed at `z` over the water under the friction velocity `u_star` (the log law over the water's own roughness).
fn wind_at(z: f64, u_star: f64, g: f64) -> f64 {
    let z0 = CHARNOCK * u_star * u_star / g + SMOOTH_ROUGHNESS * AIR_NU / u_star;
    (u_star / KARMAN) * (z / z0).ln()
}

/// Whether some wavelength grows under `u_star` (the air's input past the viscous decay).
fn grows(u_star: f64, g: f64) -> bool {
    (0..400).any(|i| {
        let k = 0.5 * 1.03_f64.powi(i);
        let c = (WATER_GAMMA * k / WATER_RHO + g / k).sqrt();
        let u = wind_at(std::f64::consts::PI / k, u_star, g);
        if u <= c {
            return false;
        }
        let input = ONSET_GROWTH * (AIR_RHO / WATER_RHO) * (u / c - 1.0) * (u / c - 1.0);
        input > 4.0 * WATER_NU * k / c
    })
}

/// ★ THE ONSET'S FRICTION VELOCITY (m/s) on a body of gravity `g` (m/s²): the least `u*` that grows any wind wave — bisected.
#[must_use]
pub fn onset_u_star(g: f64) -> f64 {
    let (mut lo, mut hi) = (1.0e-3, 0.5);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if grows(mid, g) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// ★ THE ONSET'S WIND at `z` metres over the water (m/s): the log law at the onset's `u*`.
#[must_use]
pub fn onset_wind(g: f64, z: f64) -> f64 {
    wind_at(z, onset_u_star(g), g)
}

/// The climate's wind (at 10 m over open land, m/s) at a metre over a river in open grass (the log law over [`GRASS_Z0_M`]).
#[must_use]
pub fn open_wind_at_water(u10: f64) -> f64 {
    u10 * (WATER_WIND_Z_M / GRASS_Z0_M).ln() / (10.0 / GRASS_Z0_M).ln()
}

/// ★ THE NEAREST CROWN UPWIND OF A POINT (m): in a stand whose crowns cover `cover` of the ground, each `crown_m` across, placed as a
/// Boolean field (the forest law's own placing is a clustered field of the same cover — an interim), the mean distance from a point in
/// a gap to the first crown along a line, `π r / (−2 ln(1 − c))` (the linear contact distribution); `None` where no crown stands.
#[must_use]
pub fn crown_upwind_m(cover: f64, crown_m: f64) -> Option<f64> {
    if !(cover > 0.0 && cover < 1.0 && crown_m > 0.0) {
        return (cover >= 1.0 && crown_m > 0.0).then_some(0.0);
    }
    Some(std::f64::consts::PI * 0.5 * crown_m / (-2.0 * (1.0 - cover).ln()))
}

/// ★ A RIVER'S SURFACE WIND (m/s at a metre): nought in a canopy's calm lee (the river `width_m` wide and its nearest crown upwind
/// together inside [`CANOPY_LEE`] times the canopy's height — `canopy` its height and that crown's distance, where trees stand), else
/// the climate's wind `u10` over the open bank; nought under the onset (`onset_1m`, the onset's wind at a metre) — the water a mirror.
#[must_use]
pub fn river_surface_wind(
    u10: f64,
    width_m: f64,
    canopy: Option<(f64, f64)>,
    onset_1m: f64,
) -> f64 {
    if canopy.is_some_and(|(h, upwind)| upwind + width_m < CANOPY_LEE * h) {
        return 0.0;
    }
    let u = open_wind_at_water(u10);
    if u < onset_1m { 0.0 } else { u }
}

/// The open-water wind at 10 m that has a metre's `u1` (the log law over the water's own roughness at the onset's `u*`): the wind
/// the sea's rule reads its slopes from.
#[must_use]
pub fn open_water_u10(u1: f64, g: f64) -> f64 {
    if u1 <= 0.0 {
        return 0.0;
    }
    let u_star = onset_u_star(g).max(KARMAN * u1 / (1.0 / 1.0e-4_f64).ln());
    let z0 = CHARNOCK * u_star * u_star / g + SMOOTH_ROUGHNESS * AIR_NU / u_star;
    u1 * (10.0 / z0).ln() / (WATER_WIND_Z_M / z0).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE ONSET ON EARTH'S FRESH WATER: the research's solve gave 1.7–2.0 m/s at 10 m (u* 5.4–6.5 cm/s at 30–0 °C); Foroughan et al.
    /// 2022 measured ~1.5 m/s at 3 m.
    #[test]
    fn the_onset_on_earth_is_about_two_metres_a_second() {
        let u10 = onset_wind(9.81, 10.0);
        assert!((1.4..=2.3).contains(&u10), "the onset at 10 m: {u10}");
        let u3 = onset_wind(9.81, 3.0);
        assert!((1.2..=2.0).contains(&u3), "at 3 m: {u3}");
        // A weaker gravity makes the short waves slower and easier to raise: a lower onset.
        assert!(onset_wind(1.35, 10.0) < u10);
    }

    /// ★ THE CALM LEE AND THE ONSET: a 4 m creek under 15 m trees is calm whatever the wind; in open grass a 3 m/s wind ripples it, a
    /// 1.5 m/s one does not.
    #[test]
    fn a_sheltered_creek_is_calm_and_an_open_one_ripples_past_the_onset() {
        let onset = onset_wind(9.81, WATER_WIND_Z_M);
        assert_eq!(river_surface_wind(6.0, 4.0, Some((15.0, 0.0)), onset), 0.0);
        assert!(river_surface_wind(3.0, 4.0, None, onset) > 0.0);
        assert_eq!(river_surface_wind(1.5, 4.0, None, onset), 0.0);
        // A river wider than its trees' lee feels the open wind.
        assert!(river_surface_wind(3.0, 60.0, Some((15.0, 0.0)), onset) > 0.0);
        // Sparse crowns stand far from the water: a savanna's 15 % cover of 8 m crowns leaves the nearest ~39 m upwind.
        let far = crown_upwind_m(0.15, 8.0).expect("crowns");
        assert!((35.0..=43.0).contains(&far), "{far}");
        assert_eq!(crown_upwind_m(0.0, 8.0), None);
        assert!(crown_upwind_m(0.8, 8.0).expect("crowns") < 4.0);
        assert!(open_water_u10(1.8, 9.81) > 1.8);
    }
}
