//! ★ THE EYE'S ADAPTATION AS THE CAMERA'S EXPOSURE (ruling B334; the study `docs/investigation/2026-12-01/
//! eye_adaptation_sources.md` §6). The picture's exposure follows the light the eye sees, by one law everywhere — day,
//! dusk, night, under the water, in a cave — never a setting per place:
//!
//! - **WHAT THE EYE ADAPTS TO**: the log-average luminance of the whole view (Reinhard et al. 2002, eq. 1), the true
//!   luminance of each pixel plus the natural night sky's (Falchi et al. 2016, [`crate::eye_law::NATURAL_NIGHT_SKY_CD_M2`]:
//!   the light the drawn sky leaves out, the eye's floor).
//! - **HOW BRIGHT THAT LIGHT IS DRAWN** (Ward 1994's and Ferwerda et al. 1996's threshold mapping on the game's one eye law,
//!   [`crate::eye_law::weber_contrast`], Crumey 2014 on Blackwell 1946): the adapting luminance `L_a` is drawn at
//!   `d(L_a) = d₀ · C∞(L_da) / C∞(L_a)` of the display's white — a contrast the eye just sees in the scene is one it just
//!   sees on the screen. `d₀ = K·q/78` is the camera meter's (ISO 2720's reflected-light `K` 12.5, the lens' `q` 0.65, ISO
//!   12232's saturation 78: the same chain as the engine's own exposure), `L_da = d₀ · 200 cd/m²` the display's adapting
//!   luminance at the reference seat (B27, `vd_client_harness::eye::REFERENCE_DISPLAY`). In daylight `C∞` is nearly flat
//!   (Weber's regime) and the law is the camera meter; in the dark `C∞` grows and the picture stays dark, as the eye's
//!   adaptation is incomplete.
//! - **HOW FAST** (Durand & Dorsey 2000; Hunt 1995): the eye's light adaptation, an exponential with
//!   `τ = σ·0.4 s + (1 − σ)·0.1 s`, `σ = 0.04/(0.04 + L)` cd/m² — the rods' share slower — on the linear luminance, in its
//!   exact discrete form. The rods' minutes-long pigment recovery (Pattanaik et al. 2000) is a later step (B334).
//!
//! The picture's own unit: a white face square to the star draws one (`vd_client_render::terrain::sun_lux` at the
//! reference exposure), so a picture value `v` stands for `v · E/π` cd/m² with `E` the star's illuminance outside the air
//! ([`crate::eye_law::star_lux`]). The law's GAIN on that reference picture is `d(L_a) / (L_a · π / E)`.
//!
//! **Example.** A sunlit landscape at 5 000 cd/m² under a Sun-like star at 1 AU (one picture unit 42 590 cd/m²): the
//! reference picture puts it at 0.117, the law at 0.134 — +0.2 stop. Under the water, a view at 300 cd/m² (0.007 on the
//! reference picture) is drawn at 0.119: +4.1 stops, no longer near-black.

use crate::eye_law::{NATURAL_NIGHT_SKY_CD_M2, weber_contrast};

/// ISO 2720's reflected-light meter constant `K`, cd s / m² (the calibration every camera meter carries).
pub const METER_K: f64 = 12.5;
/// The lens' transmission and vignetting factor `q` of the meter chain (ISO 2720's 0.65).
pub const LENS_Q: f64 = 0.65;
/// ISO 12232's saturation-based speed constant (78).
pub const SATURATION_SPEED: f64 = 78.0;
/// The reference seat's display white, cd/m² (B27: `vd_client_harness::eye::REFERENCE_DISPLAY`; a test holds them equal).
pub const DISPLAY_WHITE_CD_M2: f64 = 200.0;
/// Durand & Dorsey's (2000) light-adaptation time constants, s: the cones' and the rods'.
pub const CONE_TAU_S: f64 = 0.1;
pub const ROD_TAU_S: f64 = 0.4;
/// The luminance at which the rods' share of the adaptation is half, cd/m² (Durand & Dorsey 2000).
pub const ROD_HALF_CD_M2: f64 = 0.04;

/// The adapting luminance's display value, as a share of the display's white: the camera meter's middle `d₀`.
#[must_use]
pub fn meter_d0() -> f64 {
    METER_K * LENS_Q / SATURATION_SPEED
}

/// ★ THE DISPLAY VALUE OF AN ADAPTING LUMINANCE `l_a` cd/m², a share of the display's white:
/// `d₀ · C∞(L_da) / C∞(l_a)` (Ward 1994; Ferwerda et al. 1996; on Crumey's `C∞`).
#[must_use]
pub fn display_value(l_a: f64) -> f64 {
    let d0 = meter_d0();
    let l_da = d0 * DISPLAY_WHITE_CD_M2;
    d0 * weber_contrast(l_da) / weber_contrast(l_a.max(NATURAL_NIGHT_SKY_CD_M2))
}

/// ★ THE LAW'S GAIN on the reference picture for an adapting luminance `l_a` cd/m², where one picture unit stands for
/// `cd_per_unit` cd/m² (`E/π`): `d(l_a) / (l_a / cd_per_unit)`.
#[must_use]
pub fn gain(l_a: f64, cd_per_unit: f64) -> f64 {
    let l = l_a.max(NATURAL_NIGHT_SKY_CD_M2);
    display_value(l) * cd_per_unit / l
}

/// ★ THE EYE'S LIGHT-ADAPTATION TIME at a luminance `l` cd/m², s: `σ·0.4 + (1 − σ)·0.1`, `σ = 0.04/(0.04 + l)`.
#[must_use]
pub fn tau_s(l: f64) -> f64 {
    let sigma = ROD_HALF_CD_M2 / (ROD_HALF_CD_M2 + l.max(0.0));
    sigma * ROD_TAU_S + (1.0 - sigma) * CONE_TAU_S
}

/// ★ ONE STEP OF THE ADAPTATION: the adapted luminance `adapted` moved toward the view's `target` over `dt` seconds, the
/// exact exponential at the target's time constant (on the linear luminance).
#[must_use]
pub fn adapt(adapted: f64, target: f64, dt: f64) -> f64 {
    let keep = (-dt.max(0.0) / tau_s(target)).exp();
    target + (adapted - target) * keep
}

/// The run's control (`VD_EYE_ADAPT=0`: the fixed reference exposure, today's picture).
#[must_use]
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_EYE_ADAPT").is_ok_and(|v| v.trim() == "0"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One picture unit for a Sun-like star at 1 AU: the luminous solar constant over π.
    fn sun_unit() -> f64 {
        crate::eye_law::LUMINOUS_SOLAR_CONSTANT_LUX / std::f64::consts::PI
    }

    #[test]
    fn daylight_keeps_the_meters_picture_and_the_water_is_lifted() {
        // The camera meter's middle: 12.5 · 0.65 / 78.
        assert!((meter_d0() - 0.104_166).abs() < 1e-5);
        // A sunlit landscape: about +0.2 stop on today's picture.
        let day = gain(5_000.0, sun_unit()).log2();
        assert!((0.0..0.4).contains(&day), "{day}");
        // A view under the water fifteen times darker: about +4 stops.
        let water = gain(300.0, sun_unit()).log2();
        assert!((3.7..4.4).contains(&water), "{water}");
        // Night stays dark: starlight at least 4 stops under the day picture's display value.
        let night = (display_value(1e-3) / display_value(5_000.0)).log2();
        assert!(night < -3.5, "{night}");
        // The floor: no luminance under the natural sky's.
        assert_eq!(display_value(0.0), display_value(NATURAL_NIGHT_SKY_CD_M2));
    }

    #[test]
    fn the_eye_adapts_fast_in_light_and_slower_in_the_dark() {
        assert!((tau_s(1e4) - CONE_TAU_S).abs() < 1e-3);
        assert!((tau_s(0.0) - ROD_TAU_S).abs() < 1e-12);
        // One time constant leaves e⁻¹ of the step; a long step lands.
        let one = adapt(100.0, 1_000.0, tau_s(1_000.0));
        assert!((one - (1_000.0 - 900.0 / std::f64::consts::E)).abs() < 1e-6);
        assert!((adapt(100.0, 1_000.0, 100.0) - 1_000.0).abs() < 1e-9);
    }
}
