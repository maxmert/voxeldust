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
//! - **HOW FAST** (★ ruling B370, the owner: "Adopt 28 s, marked"; `docs/investigation/2026-12-08/eye_recovery_sources.md`):
//!   SNIPPE, POOT & VAN HATEREN 2000's TWO DIVISIVE LOOPS ([`two_loops`]) — half the adaptation in stops at once (the first
//!   loop, [`FAST_LOOP_TAU_S`]), half over the slow loop ([`SLOW_LOOP_TAU_S`]: RINNER & GEGENFURTNER 2000's 28 s, MARKED a
//!   chromatic calibration — no source measures it for a luminance step in daylight); at rest both at the view, so every still
//!   picture is the steady law's. (Before B370: Durand & Dorsey 2000's one exponential, `τ = σ·0.4 s + (1 − σ)·0.1 s` —
//!   [`adapt`], the bench's control `VD_BENCH_EYE_SLOW_S=0` — which lit the whole view up within ~0.3 s after a snow ridge
//!   left it.) The rods' own speed in the dark and the pigment's minutes-long recovery (Pattanaik et al. 2000) are later steps.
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

/// ★ THE TWO LOOPS ON THE BENCH (B368, the owner: "Research the recovery"; `docs/investigation/2026-12-08/eye_recovery_sources.md`
/// §3): Snippe, Poot & van Hateren 2000's divisive loops — the first's time constant, s (its square-root state `F = z²` steps at
/// half of it, an exact exponential of the linear luminance in both directions).
pub const FAST_LOOP_TAU_S: f64 = 0.010;

/// ★ THE SLOW LOOP'S TIME CONSTANT, s (ruling B370): Rinner & Gegenfurtner 2000's slow phase after a step (a half-life of 19.6 s,
/// 28 s as an exponential's) — the one fitted exponential of a slow photopic stage; MARKED: measured for chromatic steps at equal
/// luminance (26 cd/m²), held for luminance until a measurement of it exists (bounds: over 1.6 s, Reeves 1998).
pub const SLOW_LOOP_TAU_S: f64 = 28.0;

/// ★ ONE STEP OF THE TWO LOOPS (the eye's law since B370, the study's §3): the fast state `fast` and the slow state `slow` each moved toward the view's
/// `target` over `dt` seconds — the fast at `FAST_LOOP_TAU_S / 2`, the slow at `slow_tau_s` (no published value: only bounds,
/// over 1.6 s) — and the adapting luminance `√(F·S)`: half the adaptation in stops at once, the rest over the slow loop; at rest
/// both stand at the target, so every still picture is today's.
#[must_use]
pub fn two_loops(fast: f64, slow: f64, target: f64, dt: f64, slow_tau_s: f64) -> (f64, f64, f64) {
    let step = |x: f64, tau: f64| target + (x - target) * (-dt.max(0.0) / tau.max(1.0e-6)).exp();
    let (f, s) = (step(fast, FAST_LOOP_TAU_S / 2.0), step(slow, slow_tau_s));
    (f, s, (f * s).max(0.0).sqrt())
}

/// ★ THE FOVEA'S SHARE of the adapting luminance at a fixation (Moon & Spencer 1945, JOSA 35, 233; as Ward Larson, Rushmeier
/// & Piatko 1997, IEEE TVCG 3(4), eq. 8–9): the eye adapts to the 1° spot it looks at; the rest of the field adds its light
/// scattered in the eye (Holladay's glare), weighted by `cos θ / θ²` and normalised, so a uniform field adapts to itself.
pub const FOVEAL_SHARE: f64 = 0.913;
/// The fovea's diameter, degrees (Ward Larson et al. 1997: the image filtered to 1° samples, their eq. 1).
pub const FOVEA_DEG: f64 = 1.0;
/// ★ WHERE A VIEWER LOOKS ON A SCREEN (Clarke & Tatler 2014, Vision Research 102, 41–51; ten scene-viewing datasets): the
/// fixations' anisotropic Gaussian round the picture's centre, coordinates in half the picture's width — the horizontal
/// variance `σ²` and the vertical variance `ν·σ²`.
pub const FIXATION_SIGMA2: f64 = 0.22;
pub const FIXATION_NU: f64 = 0.45;

/// ★ THE VIEW'S ADAPTING LUMINANCE BY ITS FIXATIONS (2026-12-13, the orbit film: the whole view's log-average put the eye at
/// night under a planet against black space, 17 stops over): every 1° spot a fixation, its adapting luminance Moon & Spencer's
/// (the spot's own `FOVEAL_SHARE`, the field's glare-weighted mean the rest), the view's the log-average over the fixations
/// weighted by where a viewer looks (Clarke & Tatler), each over the natural night sky's floor. ★ A VIEWER FIXATES ONLY WHAT IS
/// VISIBLE: a spot whose light is under the threshold contrast (Crumey's large patch, [`weber_contrast`]) of the glare the field
/// scatters onto it (Moon & Spencer's veil) holds nothing to look at and is no fixation — black space beside a lit planet; a
/// view with no visible spot (the dark) weighs every spot. (Clarke & Tatler's Gaussian alone, MEASURED from 20 000 km: 96 cd/m²
/// against the planet's thousands, +5.3 stops over the reference exposure.)
///
/// `spots`: the spots' mean luminances (cd/m²), `sx` × `sy`, rows from the top; `tan_half`: the tangents of the view's half
/// angles (horizontal, vertical).
///
/// **Example.** A planet of 9 000 cd/m² a sixth of a view of black space round the view's centre: the whole view's
/// log-average 0.003 cd/m² (17 stops over), the fixations' ~1–2 thousand (the planet drawn bright, not blown out).
#[must_use]
pub fn fixation_adapting(spots: &[f64], (sx, sy): (usize, usize), tan_half: (f64, f64)) -> f64 {
    let dir = |i: usize| -> ([f64; 3], f64, f64) {
        let (x, y) = (i % sx, i / sx);
        let nx = 2.0 * (x as f64 + 0.5) / sx as f64 - 1.0;
        let ny = 1.0 - 2.0 * (y as f64 + 0.5) / sy as f64;
        let v = [nx * tan_half.0, ny * tan_half.1, 1.0];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        ([v[0] / len, v[1] / len, v[2] / len], nx, ny)
    };
    let aspect = tan_half.1 / tan_half.0;
    let (mut sum, mut weights) = (0.0, 0.0);
    let (mut all_sum, mut all_weights) = (0.0, 0.0);
    for i in 0..spots.len().min(sx * sy) {
        let (di, nx, ny) = dir(i);
        let (mut glare, mut norm) = (0.0, 0.0);
        for (j, &lj) in spots.iter().enumerate().take(sx * sy) {
            if j == i {
                continue;
            }
            let (dj, _, _) = dir(j);
            let c = (di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2]).clamp(-1.0, 1.0);
            let theta = c.acos();
            if c <= 0.0 || theta <= 0.5 * FOVEA_DEG.to_radians() {
                continue;
            }
            let k = c / (theta * theta);
            glare += k * lj;
            norm += k;
        }
        let field = if norm > 0.0 { glare / norm } else { spots[i] };
        let veil = (1.0 - FOVEAL_SHARE) * field + NATURAL_NIGHT_SKY_CD_M2;
        let adapting = FOVEAL_SHARE * spots[i] + (1.0 - FOVEAL_SHARE) * field;
        let y = ny * aspect;
        let w = (-(nx * nx) / (2.0 * FIXATION_SIGMA2) - y * y / (2.0 * FIXATION_NU * FIXATION_SIGMA2)).exp();
        let ln = (adapting.max(0.0) + NATURAL_NIGHT_SKY_CD_M2).ln();
        all_sum += w * ln;
        all_weights += w;
        if spots[i].max(0.0) >= weber_contrast(veil) * veil {
            sum += w * ln;
            weights += w;
        }
    }
    if weights > 0.0 {
        (sum / weights).exp()
    } else if all_weights > 0.0 {
        (all_sum / all_weights).exp()
    } else {
        NATURAL_NIGHT_SKY_CD_M2
    }
}

/// The meter's switch for the fixations' law (`VD_EYE_FIXATION=0`: the whole view's log-average, B334's meter, the control).
#[must_use]
pub fn fixation_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_EYE_FIXATION").is_ok_and(|v| v.trim() == "0"))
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

    /// ★ The two loops (B368's bench): at rest the target; a step halves at once in stops, the rest follows the slow loop.
    #[test]
    fn the_two_loops_halve_a_step_at_once() {
        let (f, s, a) = two_loops(1_000.0, 1_000.0, 1_000.0, 0.02, 1.6);
        assert!(
            (f - 1_000.0).abs() < 1e-9 && (s - 1_000.0).abs() < 1e-9 && (a - 1_000.0).abs() < 1e-9
        );
        // A view 4× brighter: after 50 ms the fast loop has landed, the slow barely moved — about one stop of two.
        let (f, s, a) = two_loops(1_000.0, 1_000.0, 4_000.0, 0.05, 1.6);
        assert!((f - 4_000.0).abs() < 1.0, "{f}");
        assert!(s < 1_200.0, "{s}");
        let stops = (a / 1_000.0).log2();
        assert!((0.95..1.15).contains(&stops), "{stops}");
        // Long after, both at the target.
        let (_, _, a) = two_loops(1_000.0, 1_000.0, 4_000.0, 60.0, 1.6);
        assert!((a - 4_000.0).abs() < 1e-6);
    }

    /// ★ THE FIXATIONS' LAW: a uniform field adapts to itself; a bright planet round the view's centre against black space
    /// draws the eye to the planet, not to the night; a bright patch at the view's edge counts less than at its centre.
    #[test]
    fn the_eye_adapts_where_a_viewer_looks() {
        let (sx, sy) = (72usize, 45usize);
        let tan_half = (36.4f64.to_radians().tan(), 22.5f64.to_radians().tan());
        // A uniform field: itself (the floor's share aside).
        let uniform = vec![5_000.0; sx * sy];
        let a = fixation_adapting(&uniform, (sx, sy), tan_half);
        assert!((a / 5_000.0 - 1.0).abs() < 1e-6, "{a}");
        // A disc of 9 000 cd/m² round the centre, 14° in radius, on black: the whole view's log-average sits at night.
        let disc: Vec<f64> = (0..sx * sy)
            .map(|i| {
                let (x, y) = ((i % sx) as f64 - sx as f64 / 2.0 + 0.5, (i / sx) as f64 - sy as f64 / 2.0 + 0.5);
                if x.hypot(y) < 14.0 { 9_000.0 } else { 0.0 }
            })
            .collect();
        let whole = (disc.iter().map(|l| (l + NATURAL_NIGHT_SKY_CD_M2).ln()).sum::<f64>() / disc.len() as f64).exp();
        assert!(whole < 0.1, "{whole}");
        let a = fixation_adapting(&disc, (sx, sy), tan_half);
        // ★ Black space is no fixation: the eye adapts to the planet (its own share, its glare).
        assert!((7_000.0..9_000.0).contains(&a), "{a}");
        // The dark: nothing visible, every spot weighs.
        let dark = vec![0.0; sx * sy];
        let a = fixation_adapting(&dark, (sx, sy), tan_half);
        assert!((a / NATURAL_NIGHT_SKY_CD_M2 - 1.0).abs() < 1e-9, "{a}");
        // The same patch at the view's left edge weighs less than at its centre.
        let edge: Vec<f64> = (0..sx * sy)
            .map(|i| if i % sx < 10 { 9_000.0 } else { 100.0 })
            .collect();
        let centre: Vec<f64> = (0..sx * sy)
            .map(|i| if (i % sx).abs_diff(sx / 2) < 5 { 9_000.0 } else { 100.0 })
            .collect();
        assert!(
            fixation_adapting(&edge, (sx, sy), tan_half) < fixation_adapting(&centre, (sx, sy), tan_half)
        );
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
