//! ★ THE NARROWER RIVERS (slice V4; rulings B105 Q3, B331): a river narrower than the finest level's cell is no channel of
//! its own (a carved channel is the water map's, drawn by the top) but a TINT of the ground — the share of the cell its water
//! covers, its width over the cell (`vd_terrain::fine::carve`, the detail map's fourth byte). The ground's shader draws that
//! share as water by the sea's own laws, with three numbers from here:
//! - **ITS DEPTH** — Leopold & Maddock's (1953, USGS Professional Paper 252) hydraulic geometry, the very law the solve cuts its
//!   channels by (`vd_terrain::river`): `w = 3.9·√Q·(g/g⊕)` and the mean depth `d = 0.4·Q^0.4·(g⊕/g)`, so a width states its
//!   depth, `d = 0.4·(w·g⊕/(3.9·g))^0.8·(g⊕/g)` — the river's bed seen through that much water;
//! - **ITS SURFACE** — the water's coat: its normal reflectance `((n − 1)/(n + 1))²` (water's, n = 1.333, the coat
//!   `vendor/bevy_pbr` draws: `WATER_COAT_F0`), its roughness Cox & Munk's clean surface at the wind under the eye (the shader).
//!
//! **THE INTERIMS** (`docs/design/DEFERRED.md` D-TERRAIN-24): the share is read as a share of the finest level's cell everywhere
//! — where only the 128 m level holds the place, or a coarser rung reads a cell's mean share, the depth is shallower than the
//! river's; and the coat's roughness reads the wind under the eye, one value over the view.
//!
//! **Example.** On the home planet (g = 9.81 m/s²) a share of 1/4 is a stream 4 m wide carrying ~1 m³/s, 0.41 m deep: its red
//! light keeps 80 % through it, so its gravel bed shows, faintly cyan, under the sun's and the sky's reflection.

use vd_terrain::fine::level::FineLevel;

/// Leopold & Maddock (1953): a channel's width at Earth's gravity, metres per `√(m³/s)` (`w = 3.9·Q^0.5`).
pub const WIDTH_PER_ROOT_DISCHARGE: f64 = 3.9;
/// Leopold & Maddock (1953): a channel's mean depth at Earth's gravity, metres per `(m³/s)^0.4` (`d = 0.4·Q^0.4`).
pub const DEPTH_PER_DISCHARGE_POWER: f64 = 0.4;
/// The depth's exponent over the width's (`0.4 / 0.5`): the depth a width states grows as its 0.8th power.
pub const DEPTH_OVER_WIDTH_EXPONENT: f64 = 0.8;
/// Water's refractive index (the shaders' `WATER_INDEX`).
pub const WATER_INDEX: f64 = 1.333;

/// Earth's gravity, m/s² — the body the width law is calibrated on (`vd_terrain::river::EARTH_GRAVITY_MM_S2`).
#[must_use]
pub fn earth_g_m_s2() -> f64 {
    vd_terrain::river::EARTH_GRAVITY_MM_S2 as f64 / 1_000.0
}

/// ★ THE WATER COAT'S NORMAL REFLECTANCE: `((n − 1)/(n + 1))²` at water's index (`vendor/bevy_pbr`'s `WATER_COAT_F0`).
#[must_use]
pub fn water_coat_f0() -> f64 {
    let r = (WATER_INDEX - 1.0) / (WATER_INDEX + 1.0);
    r * r
}

/// The cell a narrower river's share is a share of: the finest level's (metres; the ladder's rung, `2^rung`).
#[must_use]
pub fn share_cell_m() -> f64 {
    f64::from(vd_seed::ladder::cell_m(FineLevel::L2.rung()))
}

/// ★ A CHANNEL'S MEAN DEPTH AT ITS WIDTH on a body of gravity `g_m_s2` (metres; nought for no width or no gravity).
#[must_use]
pub fn depth_at_width_m(width_m: f64, g_m_s2: f64) -> f64 {
    if !(width_m > 0.0 && g_m_s2 > 0.0) {
        return 0.0;
    }
    let earth = earth_g_m_s2();
    let root_discharge = width_m * earth / (WIDTH_PER_ROOT_DISCHARGE * g_m_s2);
    DEPTH_PER_DISCHARGE_POWER * root_discharge.powf(DEPTH_OVER_WIDTH_EXPONENT) * earth / g_m_s2
}

/// ★ A NARROWER RIVER'S DEPTH AT A FULL SHARE (metres): the shader's `H₁`, a share `s` being `H₁·s^0.8` deep.
#[must_use]
pub fn full_share_depth_m(g_m_s2: f64) -> f64 {
    depth_at_width_m(share_cell_m(), g_m_s2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE DEPTH A WIDTH STATES IS THE SOLVE'S OWN: every class of the width law's tables on two bodies, its width read back
    /// to its depth within the tables' millimetre rounding (and a part in a hundred of the classes' own rounding).
    #[test]
    fn the_depth_a_width_states_is_the_width_laws_own() {
        for g_mm in [9_807u32, 3_711] {
            let g = f64::from(g_mm) / 1_000.0;
            for class in (40u8..=200).step_by(8) {
                let w = vd_terrain::river::channel_width_mm(class, g_mm) as f64 / 1_000.0;
                let d = vd_terrain::river::channel_depth_mm(class, g_mm) as f64 / 1_000.0;
                if w < 0.05 || d < 0.05 {
                    continue;
                }
                let read = depth_at_width_m(w, g);
                assert!(
                    (read - d).abs() <= 0.01 * d + 0.002,
                    "class {class} on g {g}: width {w} m reads {read} m, the table {d} m"
                );
            }
        }
    }

    /// The full share on the home planet's gravity: a 16 m cell's river ~1.24 m deep; a low gravity makes it deeper; none
    /// for no gravity or no width.
    #[test]
    fn a_full_share_is_the_cells_river() {
        assert_eq!(share_cell_m(), 16.0);
        let home = full_share_depth_m(9.807);
        assert!((home - 1.240).abs() < 0.005, "{home}");
        assert!(full_share_depth_m(3.711) > 3.0 * home);
        assert_eq!(depth_at_width_m(0.0, 9.807), 0.0);
        assert_eq!(depth_at_width_m(4.0, 0.0), 0.0);
        assert!((depth_at_width_m(4.0, 9.807) - 0.41).abs() < 0.01);
    }

    /// The coat's normal reflectance is water's, as the vendored lighting states it.
    #[test]
    fn the_coat_reflects_as_water() {
        assert!(
            (water_coat_f0() - 0.020_373).abs() < 1e-6,
            "{}",
            water_coat_f0()
        );
        let lighting = include_str!("../../../vendor/bevy_pbr/src/render/pbr_lighting.wesl");
        assert!(lighting.contains("const WATER_COAT_F0: f32 = 0.020373;"));
    }
}
