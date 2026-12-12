//! THE SKY'S LAWS (slice 8s, `docs/investigation/2026-09-08/landforms/slice_8s_design.md` §4).
//!
//! The renderer draws a planet's air as a VOLUME around a sphere (Hillaire 2020, as Bevy ships it,
//! with the planet-centre patch). Every number that volume reads is computed HERE, from the body's
//! charter words and the star row, by a published law with a stated calibration body — never typed,
//! never tuned (ruling T9). This module is renderer-free (Tier-A): it returns plain numbers that
//! `vd-client-render` maps onto the engine's structs and nothing else.
//!
//! Example: the home planet's charter states one Earth-like Rayleigh optical depth over an 8 km
//! scale height, so its zenith is blue at noon and red at sunset. The 1 239 Pa Mars-thin body the
//! 8b report found states an optical depth forty times thinner, so the same law gives a near-black
//! zenith with a faint band on the horizon and the stars out by day. Nothing here names either body.

use vd_core::look::{BodyCharter, CHARTER_FLAG_HAS_AIR, CHARTER_FLAG_HAS_SEA};
use vd_core::stellar::{
    EARTH_MEAN_SURFACE_K, EARTH_P_SURF_PA, earth_scale_height_m, star_radius_from_luminosity_m,
};

/// The wavelength the charter's Rayleigh optical depth is stated at, nm.
pub const RAYLEIGH_REFERENCE_NM: f64 = 550.0;
/// The three wavelengths the engine's RGB sky is sampled at, nm — MEASURED from Bevy's own Earth
/// term (`13.558/5.802 = (680/550)⁴`, `33.1/13.558 = (550/440)⁴`): Bruneton's calibration.
pub const RAYLEIGH_SAMPLE_NM: [f64; 3] = [680.0, 550.0, 440.0];
/// Bevy's (Bruneton's) Earth Rayleigh scattering at 550 nm, m⁻¹ — the calibration the ratio print
/// compares a body's own `τ_vis / H` against. Not a term anybody reads.
pub const EARTH_RAYLEIGH_550_PER_M: f64 = 13.558e-6;
/// WHERE THE AIR IS IGNORED: the shell's top is `R + H · ln 65 536` — the altitude where the density
/// falls below ONE HALF-FLOAT STEP of the surface density (the engine's tables are `Rgba16Float`),
/// so the shell ends by the format's own quantum, never by a typed kilometre count. `16 · ln 2`.
pub const SHELL_TOP_SCALE_HEIGHTS: f64 = 11.090_354_888_959_125;

/// ★ THE AEROSOL PLACEHOLDER (design §4.3, owner 2026-09-18, ledgered): Earth's aerosol term
/// (Bruneton's calibration, as Hillaire 2020 and Bevy 0.16's `Atmosphere::EARTH` state it) — scaled by
/// the surface number density and the scale height. Its only inputs are charter words; the SOURCE law
/// (dust from aridity, salt from the sea, ash) is 8c/8e/8o's.
///
/// ★ THE HAZE SCATTERS (ruling B25 law 4, 2026-09-30): of the haze's extinction, 3.996 parts in 4.440
/// SCATTER (its single-scattering albedo, 0.9) and the rest absorbs. MEASURED: Bevy 0.18.1's own Earth
/// medium (`medium.rs`) swaps the two words, and this placeholder copied the swap — so the haze absorbed
/// nine tenths of the light it met and darkened the far ground where it should pale it.
pub const EARTH_MIE_SCATTERING_PER_M: f64 = 3.996e-6;
pub const EARTH_MIE_ABSORPTION_PER_M: f64 = 0.444e-6;
pub const EARTH_MIE_ASYMMETRY: f64 = 0.8;
/// The aerosol's scale height on Earth, m (the boundary layer's), scaled by `H / H⊕`.
pub const EARTH_MIE_SCALE_HEIGHT_M: f64 = 1_200.0;

/// ★ OZONE (design §4.4, owner 2026-09-18: PRESENT where the body is earth-like — air AND a sea, the
/// charter's own bits; the liquid-water clause of ruling T9). Bruneton's Earth absorption, scaled by
/// the surface number density. The layer sits at a PRESSURE LEVEL (photochemistry), so its altitude
/// is `H · ln(p_surf / P_PEAK)` — Earth: 8.4 km · ln(101 325 / 2 500) ≈ 31 km against the measured
/// 22–28 km maximum; the calibration is the 25 hPa level.
pub const EARTH_OZONE_ABSORPTION_PER_M: [f64; 3] = [0.650e-6, 1.881e-6, 0.085e-6];
pub const OZONE_PEAK_PRESSURE_PA: f64 = 2_500.0;
/// The ozone tent's full width on Earth, m (Bruneton's profile: ±15 km about the peak), scaled by
/// `H / H⊕`.
pub const EARTH_OZONE_LAYER_WIDTH_M: f64 = 30_000.0;

/// The charter's fixed-point denominators.
const Q12: f64 = 4096.0;

/// How a term's density falls with altitude, in the engine's own parameter `p` (`1` at the surface,
/// `0` at the shell's top).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Falloff {
    /// `e^(−z / (share · shell))`: the share is the scale height over the shell's height.
    Exponential { scale_share: f64 },
    /// A triangular layer: `center` and `width` in `p`.
    Tent { center: f64, width: f64 },
}

/// How a term scatters light by angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    Rayleigh,
    Mie { asymmetry: f64 },
    Isotropic,
}

/// One scattering term of a body's air: per-metre coefficients at the three sample wavelengths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub scattering_per_m: [f64; 3],
    pub absorption_per_m: [f64; 3],
    pub falloff: Falloff,
    pub phase: Phase,
}

/// ★ THE AIR UNDER ITS GROUND (ruling B25 law 2, amended by ruling B26, 2026-09-30): how the air
/// continues under the ground sphere, where a drawn ground or the eye stands lower (a dry sea floor, a
/// basin). The engine's tables cover the shell from the sphere up; under it EVERY TERM HOLDS its value
/// at the sphere — the molecules too (B26, the owner, from 7 800 km over the dry sea floors: "the
/// athmosphere in low places might destroy the whole look. Can we not increse dencity below the sea
/// level?"). MEASURED before (B25's growth by the pressure law, `e^(depth / H)`, no cap): over a basin 7
/// km deep the air under the sea's level held 1.6 times the whole atmosphere's column, and every dry
/// basin read white-blue from orbit. The growing term's coefficient ([`Below::scattering_per_m`]) is
/// nought; the vertex of the march that adds it stays, so the law alone decides. The ozone is nought
/// there.
///
/// Example: over a dry sea floor 7.7 km under the home planet's sea, the air at the floor is the sea
/// level's, molecules and haze alike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Below {
    /// The growing term's scattering at the sphere, per metre: NOUGHT since ruling B26 (every term
    /// holds its sea-level value under the sea).
    pub scattering_per_m: [f64; 3],
    /// Its scale height, metres: the charter's own.
    pub scale_height_m: f64,
    /// The whole air's extinction (every term's scattering and absorption) at the sphere, per metre.
    pub extinction_per_m: [f64; 3],
    /// ★ THE FLOOR, m from the centre: the ladder's datum less the body's relief bound — no ground of
    /// the body stands lower, at any rung. A pixel's SKY ray (no drawn surface) runs through the air
    /// under the sea's level and ends only here, where it would enter the rock under a hole in the
    /// drawn ground; the growth never runs deeper than this.
    pub floor_radius_m: f64,
}

/// A body's air, as the volume reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyTerms {
    /// ★ THE AIR'S GROUND, m from the centre (ruling B25 law 1): the SEA LEVEL where the charter states
    /// a sea — the air rests on the sea, and the charter's words (its pressure is the air's weight,
    /// calibrated on Earth's at its sea level) hold there — else the ladder's datum. It is also the
    /// planet's shadow in the air (law 3): the sun sets for the air over the coast behind the sea's
    /// own horizon.
    pub bottom_radius_m: f64,
    /// The shell's top, m from the centre.
    pub top_radius_m: f64,
    /// The bond albedo, for the multiple-scattering ground bounce (design §4.6, an interim).
    pub ground_albedo: f64,
    pub rayleigh: Term,
    pub mie: Term,
    pub ozone: Option<Term>,
    /// The air under the ground sphere.
    pub below: Below,
    /// `τ_vis / H` at 550 nm, m⁻¹ — printed as a ratio against [`EARTH_RAYLEIGH_550_PER_M`].
    pub rayleigh_550_per_m: f64,
}

/// A term's density at the ground sphere (`p = 1`), by the engine's own falloff shapes: one for an
/// exponential, the tent's height there for a layer.
fn at_ground(f: Falloff) -> f64 {
    match f {
        Falloff::Exponential { .. } => 1.0,
        Falloff::Tent { center, width } => (1.0 - (1.0 - center).abs() / (0.5 * width)).max(0.0),
    }
}

/// The words the air's laws read, widened once.
#[derive(Clone, Copy, Debug)]
struct AirWords {
    scale_height_m: f64,
    p_surf_pa: f64,
    tau_vis: f64,
    t_surface_k: f64,
}

/// The four air words, all present or none: a charter that states air and lacks a word is refused,
/// like a malformed charter word anywhere else on the client.
fn air_words(c: &BodyCharter) -> Option<AirWords> {
    let scale_height_m = f64::from(c.scale_height_m?);
    let p_surf_pa = f64::from(c.p_surf_pa?);
    let tau_vis = f64::from(c.tau_vis_q12?) / Q12;
    let t_surface_k = f64::from(c.t_surface_mk?) / 1000.0;
    Some(AirWords {
        scale_height_m,
        p_surf_pa,
        tau_vis,
        t_surface_k,
    })
}

/// Rayleigh's law: the coefficient at each sample wavelength from the one at the reference.
fn rayleigh_rgb(beta_reference: f64) -> [f64; 3] {
    RAYLEIGH_SAMPLE_NM.map(|nm| beta_reference * (RAYLEIGH_REFERENCE_NM / nm).powi(4))
}

/// The ozone layer, where the surface pressure stands above the peak's level (a body whose whole
/// air is thinner than the 25 hPa level has no layer to place).
fn ozone_term(w: &AirWords, density_ratio: f64, height_ratio: f64, shell_m: f64) -> Option<Term> {
    let centre_m = w.scale_height_m * (w.p_surf_pa / OZONE_PEAK_PRESSURE_PA).ln();
    if centre_m <= 0.0 {
        return None;
    }
    let width_m = EARTH_OZONE_LAYER_WIDTH_M * height_ratio;
    Some(Term {
        scattering_per_m: [0.0; 3],
        absorption_per_m: EARTH_OZONE_ABSORPTION_PER_M.map(|a| a * density_ratio),
        falloff: Falloff::Tent {
            center: 1.0 - centre_m / shell_m,
            width: width_m / shell_m,
        },
        phase: Phase::Isotropic,
    })
}

/// THE AIR OF ONE BODY from its charter, its ladder's datum radius and its relief bound (the most its
/// drawn surface falls under the datum: the body's ground range, ruling B55); `None` for a body without air, or with air and a
/// missing word. The air's ground is the charter's sea where it states one (the owning realm writes
/// the solved sea into its charter), else the datum; the air's floor stands the relief under the datum.
///
/// Example: the home planet's charter states its sea 3 591 m over the datum, so its air's words hold
/// at 6 345 261 m from the centre, and the coast's haze is the charter's own — not the 3 % a ground at
/// the datum left it (MEASURED 2026-09-30).
#[must_use]
pub fn sky_terms(charter: &BodyCharter, radius_m: f64, relief_m: f64) -> Option<SkyTerms> {
    if charter.flags & CHARTER_FLAG_HAS_AIR == 0 {
        return None;
    }
    let w = air_words(charter)?;
    let ground_m = radius_m
        + charter
            .sea_offset_mm
            .map_or(0.0, |mm| f64::from(mm) / 1000.0);
    let shell_m = w.scale_height_m * SHELL_TOP_SCALE_HEIGHTS;
    let top_radius_m = ground_m + shell_m;
    // Rayleigh, exact by construction: the zenith optical depth equals the charter's own word.
    let rayleigh_550_per_m = w.tau_vis / w.scale_height_m;
    let rayleigh = Term {
        scattering_per_m: rayleigh_rgb(rayleigh_550_per_m),
        absorption_per_m: [0.0; 3],
        falloff: Falloff::Exponential {
            scale_share: w.scale_height_m / shell_m,
        },
        phase: Phase::Rayleigh,
    };
    // The surface number density against Earth's, `(p/T) / (p⊕/T⊕)`, and the scale height against
    // Earth's under the same law: the two ratios the placeholder terms scale by.
    let density_ratio = (w.p_surf_pa / w.t_surface_k) / (EARTH_P_SURF_PA / EARTH_MEAN_SURFACE_K);
    let height_ratio = w.scale_height_m / earth_scale_height_m();
    let mie = Term {
        scattering_per_m: [EARTH_MIE_SCATTERING_PER_M * density_ratio; 3],
        absorption_per_m: [EARTH_MIE_ABSORPTION_PER_M * density_ratio; 3],
        falloff: Falloff::Exponential {
            scale_share: EARTH_MIE_SCALE_HEIGHT_M * height_ratio / shell_m,
        },
        phase: Phase::Mie {
            asymmetry: EARTH_MIE_ASYMMETRY,
        },
    };
    let earth_like = charter.flags & CHARTER_FLAG_HAS_SEA != 0;
    let ozone = if earth_like {
        ozone_term(&w, density_ratio, height_ratio, shell_m)
    } else {
        None
    };
    let mut extinction_per_m = [0.0; 3];
    for t in [Some(&rayleigh), Some(&mie), ozone.as_ref()]
        .into_iter()
        .flatten()
    {
        let share = at_ground(t.falloff);
        for (ch, e) in extinction_per_m.iter_mut().enumerate() {
            *e += (t.scattering_per_m[ch] + t.absorption_per_m[ch]) * share;
        }
    }
    // ★ RULING B26: no term grows under the sea's level — the molecules hold, as the haze does.
    let below = Below {
        scattering_per_m: [0.0; 3],
        scale_height_m: w.scale_height_m,
        extinction_per_m,
        floor_radius_m: radius_m - relief_m,
    };
    Some(SkyTerms {
        bottom_radius_m: ground_m,
        top_radius_m,
        ground_albedo: f64::from(charter.bond_albedo_q12) / Q12,
        rayleigh,
        mie,
        ozone,
        below,
        rayleigh_550_per_m,
    })
}

/// THE SUN DISC'S ANGULAR DIAMETER, radians, from the star row's luminosity and THE EYE'S OWN
/// distance to the star: `2 · R(L) / d`, the radius the star's from its luminosity
/// (`vd_core::stellar`). `None` where the distance or the luminosity is zero (no star lights the
/// eye). ★ MEASURED at the handover stand (S6, 2026-09-19): the disc used to read the PICKED BODY's
/// insolation for its distance, so an eye between two planets saw the sun 1.49° wide under one pick
/// and 0.87° under the other — the disc is the eye's, and the picked body has no say in it.
#[must_use]
pub fn sun_disk_angle_rad(luma_lsun: f64, distance_m: f64) -> Option<f64> {
    if distance_m <= 0.0 || luma_lsun <= 0.0 {
        return None;
    }
    Some(2.0 * star_radius_from_luminosity_m(luma_lsun) / distance_m)
}

/// THE PICK'S KEY (design §7): how large a body's air stands in the eye's sky, `top / distance`.
/// The eye gets the air of the body with the largest key; a body without air is never a candidate.
#[must_use]
pub fn shell_angle(top_radius_m: f64, distance_m: f64) -> f64 {
    top_radius_m / distance_m
}

/// ★ THE HAZE'S WORDS (the eye's rule with the air, ruling B27; the second scale made cheaper, B182): the air the sky's
/// tables are built from, for the ground's shader to integrate along a view — the floor's and the top's radius, then
/// each term's extinction (its scattering and absorption, per metre at its density's peak, linear RGB) with its falloff:
/// `[r, g, b, 0]` and `[scale height m, 0, 0, 0]` for an exponential, `[r, g, b, 1]` and `[centre, width, 0, 0]` (in the
/// shell's `p`, one at the floor) for a layer. Under the floor every term holds its floor value (ruling B26). The shader
/// reads a texture only while its contrast at the pixel's mip, times the air's transmittance from the eye, still reaches
/// one display level ([`haze_transmittance`] is its twin).
pub const HAZE_VEC4S: usize = 7;

/// The haze's words of a body's air (nought: no air, the transmittance one).
#[must_use]
pub fn haze_words(terms: &SkyTerms) -> [[f32; 4]; HAZE_VEC4S] {
    let shell = terms.top_radius_m - terms.bottom_radius_m;
    let mut words = [[0.0f32; 4]; HAZE_VEC4S];
    words[0] = [
        terms.bottom_radius_m as f32,
        terms.top_radius_m as f32,
        0.0,
        0.0,
    ];
    let none = Term {
        scattering_per_m: [0.0; 3],
        absorption_per_m: [0.0; 3],
        falloff: Falloff::Exponential { scale_share: 1.0 },
        phase: Phase::Isotropic,
    };
    for (k, term) in [terms.rayleigh, terms.mie, terms.ozone.unwrap_or(none)]
        .iter()
        .enumerate()
    {
        let e = [0, 1, 2].map(|c| (term.scattering_per_m[c] + term.absorption_per_m[c]) as f32);
        let (kind, a, b) = match term.falloff {
            Falloff::Exponential { scale_share } => (0.0, (scale_share * shell) as f32, 0.0),
            Falloff::Tent { center, width } => (1.0, center as f32, width as f32),
        };
        words[1 + 2 * k] = [e[0], e[1], e[2], kind];
        words[2 + 2 * k] = [a, b, 0.0, 0.0];
    }
    words
}

/// A term's density at the radius `r` (m from the centre) by the engine's own falloffs, its floor value under the floor
/// and nought over the top.
fn haze_density(words: &[[f32; 4]; HAZE_VEC4S], term: usize, r: f64) -> f64 {
    let (bottom, top) = (f64::from(words[0][0]), f64::from(words[0][1]));
    if r > top {
        return 0.0;
    }
    let h = (r - bottom).max(0.0);
    let (w, f) = (words[1 + 2 * term], words[2 + 2 * term]);
    if w[3] < 0.5 {
        return (-h / f64::from(f[0]).max(1.0)).exp();
    }
    let p = 1.0 - h / (top - bottom);
    (1.0 - (p - f64::from(f[0])).abs() / (0.5 * f64::from(f[1]))).max(0.0)
}

/// The luminance transmittance from the eye (at the origin) to `point` through the air around `centre` (both metres,
/// one frame), by `steps` midpoint samples over the part of the view inside the air's shell (an eye in space enters it at
/// the shell's top: the samples never fall in the empty space before it) — the shader's own integration ([`HAZE_STEPS`]
/// there); one with no air or a view that misses the shell.
#[must_use]
pub fn haze_transmittance(
    words: &[[f32; 4]; HAZE_VEC4S],
    centre: [f64; 3],
    point: [f64; 3],
    steps: u32,
) -> f64 {
    if words[0][1] <= 0.0 {
        return 1.0;
    }
    let d = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
    let enter = haze_entry(words, centre, point);
    if enter >= 1.0 {
        return 1.0;
    }
    let mut tau = [0.0f64; 3];
    for i in 0..steps {
        let t = enter + (1.0 - enter) * (f64::from(i) + 0.5) / f64::from(steps);
        let r = (0..3)
            .map(|c| (point[c] * t - centre[c]).powi(2))
            .sum::<f64>()
            .sqrt();
        for term in 0..3 {
            let rho = haze_density(words, term, r);
            for (c, t) in tau.iter_mut().enumerate() {
                *t += f64::from(words[1 + 2 * term][c]) * rho;
            }
        }
    }
    let luma = [0.2126, 0.7152, 0.0722];
    let ds = d * (1.0 - enter) / f64::from(steps);
    (0..3).map(|c| luma[c] * (-tau[c] * ds).exp()).sum()
}

/// Where the view from the eye (the origin) to `point` enters the air's shell, as a share of the view: nought for an
/// eye inside it, one for a view that misses it (the ray `t·point` against the shell's top sphere).
fn haze_entry(words: &[[f32; 4]; HAZE_VEC4S], centre: [f64; 3], point: [f64; 3]) -> f64 {
    let top = f64::from(words[0][1]);
    let cc = centre.iter().map(|c| c * c).sum::<f64>();
    if cc <= top * top {
        return 0.0;
    }
    let pp = point.iter().map(|c| c * c).sum::<f64>();
    let pc = (0..3).map(|c| point[c] * centre[c]).sum::<f64>();
    let disc = pc * pc - pp * (cc - top * top);
    if disc < 0.0 || pc <= 0.0 {
        return 1.0;
    }
    ((pc - disc.sqrt()) / pp).clamp(0.0, 1.0)
}

/// The steps the ground's shader integrates the haze in.
pub const HAZE_STEPS: u32 = 6;

#[cfg(test)]
mod tests {

    /// ★ THE HAZE IN SIX STEPS: the shader's integration against a fine one on the home planet's air — a walker's view
    /// along the ground, a hillside seen from 600 m, the ground from orbit — within 0.02 of the luminance transmittance;
    /// no air, one.
    #[test]
    fn the_haze_in_six_steps_holds_the_fine_integration() {
        let terms = sky_terms(&earth_like(), R_M, RELIEF_M).expect("an airy charter");
        let words = haze_words(&terms);
        let r = terms.bottom_radius_m;
        for (eye_h, point, label) in [
            (2.0, [0.0, -2.0, 50_000.0], "walker, 50 km along the ground"),
            (600.0, [0.0, -600.0, 5_000.0], "600 m, a slope 5 km off"),
            (400_000.0, [0.0, -400_000.0, 0.0], "orbit, straight down"),
        ] {
            let centre = [0.0, -(r + eye_h), 0.0];
            let six = haze_transmittance(&words, centre, point, HAZE_STEPS);
            let fine = haze_transmittance(&words, centre, point, 2_000);
            assert!((six - fine).abs() < 0.02, "{label}: {six} against {fine}");
            assert!(fine > 0.0 && fine < 1.0, "{label}: {fine}");
        }
        let none = [[0.0f32; 4]; HAZE_VEC4S];
        assert_eq!(
            haze_transmittance(&none, [0.0; 3], [0.0, 0.0, 1.0], HAZE_STEPS),
            1.0
        );
        // Under the floor a term holds its floor value; over the top, none.
        assert_eq!(
            haze_density(&words, 0, r - 500.0),
            haze_density(&words, 0, r)
        );
        assert_eq!(haze_density(&words, 0, terms.top_radius_m + 1.0), 0.0);
        // A view from space that misses the shell crosses no air.
        let far = [0.0, -(r + 400_000.0), 0.0];
        assert_eq!(haze_entry(&words, far, [0.0, 0.0, 1.0e6]), 1.0);
        assert_eq!(
            haze_transmittance(&words, far, [0.0, 0.0, 1.0e6], HAZE_STEPS),
            1.0
        );
        assert_eq!(haze_entry(&words, far, [0.0, 400_000.0, 0.0]), 1.0);
    }
    use super::*;
    use vd_core::stellar::{AU_M, R_SUN_M, scale_height_m};

    /// A charter at Earth's own words: the scale height by the shared law, Earth's pressure, the
    /// Rayleigh depth the charter author calibrates on (0.0973), the thermostat's set point.
    fn earth_like() -> BodyCharter {
        let h = scale_height_m(EARTH_MEAN_SURFACE_K, 28.96, 9.81).round() as u32;
        BodyCharter {
            gravity_mm_s2: 9_810,
            bulk_density_kgm3: 5_514,
            escape_velocity_mps: 11_186,
            insolation_q12: 4096,
            t_eq_mk: 255_000,
            t_surface_mk: Some(288_000),
            bond_albedo_q12: 1_229,
            mu_q8: Some(7_414),
            scale_height_m: Some(h),
            p_surf_pa: Some(101_325),
            tau_vis_q12: Some(399),
            tau_ir_q12: Some(3_523),
            day_s: Some(86_164),
            obliquity_cos_q1024: Some(939),
            water_km3: Some(1_386_000_000),
            sea_offset_mm: Some(0),
            elastic_thickness_m: Some(35_000),
            ecc_q16: 1_094,
            year_s: 31_558_150,
            flags: CHARTER_FLAG_HAS_AIR | CHARTER_FLAG_HAS_SEA | 2,
            gm_m3_s2: 398_600_441_800_000,
        }
    }

    const R_M: f64 = 6.371e6;
    /// A relief bound of the home planet's order (its finest nodes span ±8 276 m of the datum).
    const RELIEF_M: f64 = 9_500.0;

    /// The exponential share of a falloff, or `None` for a layer — a `match` whose both arms the
    /// tests walk (a `let … else { panic!() }` leaves an arm nobody walks, HR5).
    fn exp_share(f: Falloff) -> Option<f64> {
        match f {
            Falloff::Exponential { scale_share } => Some(scale_share),
            Falloff::Tent { .. } => None,
        }
    }

    /// A layer's `(center, width)`, or `None` for an exponential falloff.
    fn tent_of(f: Falloff) -> Option<(f64, f64)> {
        match f {
            Falloff::Tent { center, width } => Some((center, width)),
            Falloff::Exponential { .. } => None,
        }
    }

    #[test]
    fn an_airless_body_has_no_sky() {
        let mut c = earth_like();
        c.flags &= !CHARTER_FLAG_HAS_AIR;
        assert_eq!(sky_terms(&c, R_M, RELIEF_M), None);
    }

    #[test]
    fn a_charter_with_air_and_a_missing_word_is_refused() {
        let mut no_h = earth_like();
        no_h.scale_height_m = None;
        assert_eq!(sky_terms(&no_h, R_M, RELIEF_M), None);
        let mut no_p = earth_like();
        no_p.p_surf_pa = None;
        assert_eq!(sky_terms(&no_p, R_M, RELIEF_M), None);
        let mut no_tau = earth_like();
        no_tau.tau_vis_q12 = None;
        assert_eq!(sky_terms(&no_tau, R_M, RELIEF_M), None);
        let mut no_t = earth_like();
        no_t.t_surface_mk = None;
        assert_eq!(sky_terms(&no_t, R_M, RELIEF_M), None);
    }

    #[test]
    fn rayleigh_is_the_charters_depth_over_its_scale_height_and_follows_the_fourth_power() {
        let c = earth_like();
        let s = sky_terms(&c, R_M, RELIEF_M).expect("air");
        let h = f64::from(c.scale_height_m.expect("h"));
        let tau = f64::from(c.tau_vis_q12.expect("tau")) / 4096.0;
        assert!((s.rayleigh_550_per_m - tau / h).abs() < 1e-18);
        // Green IS the reference; red and blue follow (550/λ)⁴.
        let [r, g, b] = s.rayleigh.scattering_per_m;
        assert!((g - s.rayleigh_550_per_m).abs() < 1e-18);
        assert!((r / g - (550.0f64 / 680.0).powi(4)).abs() < 1e-12);
        assert!((b / g - (550.0f64 / 440.0).powi(4)).abs() < 1e-12);
        assert_eq!(s.rayleigh.absorption_per_m, [0.0; 3]);
        assert_eq!(s.rayleigh.phase, Phase::Rayleigh);
        // At Earth's words the derived coefficient stands within a few percent of Bruneton's.
        let ratio = s.rayleigh_550_per_m / EARTH_RAYLEIGH_550_PER_M;
        assert!((0.8..1.2).contains(&ratio), "{ratio}");
    }

    #[test]
    fn the_shell_ends_at_the_half_float_quantum_and_the_falloff_is_the_scale_height() {
        let c = earth_like();
        let s = sky_terms(&c, R_M, RELIEF_M).expect("air");
        let h = f64::from(c.scale_height_m.expect("h"));
        let shell = s.top_radius_m - s.bottom_radius_m;
        assert!((shell - h * 16.0 * std::f64::consts::LN_2).abs() < 1e-6);
        assert_eq!(s.bottom_radius_m, R_M);
        let scale_share = exp_share(s.rayleigh.falloff).expect("rayleigh falls off exponentially");
        assert!((scale_share * shell - h).abs() < 1e-9);
        assert_eq!(tent_of(s.rayleigh.falloff), None);
    }

    #[test]
    fn at_earths_words_the_placeholder_terms_are_bruneton_s_exactly() {
        let c = earth_like();
        let s = sky_terms(&c, R_M, RELIEF_M).expect("air");
        let h = f64::from(c.scale_height_m.expect("h"));
        let shell = s.top_radius_m - s.bottom_radius_m;
        // The density ratio is 1 at Earth's pressure and temperature; the height ratio is 1 up to
        // the charter word's rounding to whole metres.
        let height_ratio = h / earth_scale_height_m();
        for ch in 0..3 {
            assert!((s.mie.scattering_per_m[ch] - EARTH_MIE_SCATTERING_PER_M).abs() < 1e-18);
            assert!((s.mie.absorption_per_m[ch] - EARTH_MIE_ABSORPTION_PER_M).abs() < 1e-18);
        }
        let scale_share = exp_share(s.mie.falloff).expect("mie falls off exponentially");
        assert!((scale_share * shell - EARTH_MIE_SCALE_HEIGHT_M * height_ratio).abs() < 1e-6);
        assert_eq!(
            s.mie.phase,
            Phase::Mie {
                asymmetry: EARTH_MIE_ASYMMETRY
            }
        );
        let ozone = s.ozone.expect("an earth-like body has an ozone layer");
        assert_eq!(ozone.scattering_per_m, [0.0; 3]);
        for (got, earth) in ozone
            .absorption_per_m
            .iter()
            .zip(EARTH_OZONE_ABSORPTION_PER_M)
        {
            assert!((got - earth).abs() < 1e-18);
        }
        let (center, width) = tent_of(ozone.falloff).expect("ozone is a layer");
        assert_eq!(exp_share(ozone.falloff), None);
        // The layer's centre: H · ln(p / 25 hPa) ≈ 31 km on Earth; the width 30 km.
        let centre_m = (1.0 - center) * shell;
        assert!(
            (centre_m - h * (101_325.0f64 / 2_500.0).ln()).abs() < 1e-6,
            "{centre_m}"
        );
        assert!((centre_m - 31_200.0).abs() < 600.0, "{centre_m}");
        assert!((width * shell - EARTH_OZONE_LAYER_WIDTH_M * height_ratio).abs() < 1e-6);
        assert_eq!(ozone.phase, Phase::Isotropic);
        assert!((s.ground_albedo - 1_229.0 / 4096.0).abs() < 1e-12);
    }

    #[test]
    fn a_body_without_a_sea_has_no_ozone_and_a_thin_air_has_no_layer_to_place() {
        let mut dry = earth_like();
        dry.flags &= !CHARTER_FLAG_HAS_SEA;
        assert_eq!(sky_terms(&dry, R_M, RELIEF_M).expect("air").ozone, None);
        // A sea under an air thinner than the 25 hPa level: the layer's centre would be underground.
        let mut thin = earth_like();
        thin.p_surf_pa = Some(1_239);
        assert_eq!(sky_terms(&thin, R_M, RELIEF_M).expect("air").ozone, None);
    }

    #[test]
    fn a_thinner_air_scales_the_placeholder_terms_by_its_surface_density() {
        let mut thin = earth_like();
        thin.p_surf_pa = Some(50_662);
        let s = sky_terms(&thin, R_M, RELIEF_M).expect("air");
        let ratio = s.mie.scattering_per_m[1] / EARTH_MIE_SCATTERING_PER_M;
        assert!((ratio - 50_662.0 / 101_325.0).abs() < 1e-12, "{ratio}");
    }

    /// ★ RULING B25 LAW 1: the air rests on the sea. The home planet's charter states its sea 3 591 m over
    /// the datum; the air's ground and its whole shell stand there. A charter with no sea keeps the datum.
    #[test]
    fn the_air_rests_on_the_sea_and_a_dry_body_on_its_datum() {
        let mut wet = earth_like();
        wet.sea_offset_mm = Some(3_591_000);
        let s = sky_terms(&wet, R_M, RELIEF_M).expect("air");
        assert!((s.bottom_radius_m - (R_M + 3_591.0)).abs() < 1e-6);
        let h = f64::from(wet.scale_height_m.expect("h"));
        assert!((s.top_radius_m - s.bottom_radius_m - h * SHELL_TOP_SCALE_HEIGHTS).abs() < 1e-6);
        // The terms are the charter's own at that ground: the same as a sea at the datum.
        let at_datum = sky_terms(&earth_like(), R_M, RELIEF_M).expect("air");
        assert_eq!(s.rayleigh, at_datum.rayleigh);
        assert_eq!(s.mie, at_datum.mie);
        assert_eq!(s.below, at_datum.below);
        let mut dry = earth_like();
        dry.sea_offset_mm = None;
        dry.flags &= !CHARTER_FLAG_HAS_SEA;
        assert_eq!(
            sky_terms(&dry, R_M, RELIEF_M).expect("air").bottom_radius_m,
            R_M
        );
    }

    /// ★ RULING B25 LAW 4: the haze scatters nine tenths of its extinction (Bruneton's calibration).
    #[test]
    fn the_haze_scatters_nine_tenths_of_its_extinction() {
        let albedo =
            EARTH_MIE_SCATTERING_PER_M / (EARTH_MIE_SCATTERING_PER_M + EARTH_MIE_ABSORPTION_PER_M);
        assert!((albedo - 0.9).abs() < 1e-3, "{albedo}");
        let s = sky_terms(&earth_like(), R_M, RELIEF_M).expect("air");
        assert!(s.mie.scattering_per_m[1] > s.mie.absorption_per_m[1]);
    }

    /// ★ RULING B25 LAW 2 AS B26 AMENDS IT: under the ground sphere no term grows — the molecules hold
    /// their sea-level value as the haze does — and the extinction held at the sphere is every term's
    /// there; the ozone's layer contributes only where its tent reaches the ground.
    #[test]
    fn the_air_under_its_ground_holds_its_sea_level_density() {
        let c = earth_like();
        let s = sky_terms(&c, R_M, RELIEF_M).expect("air");
        assert_eq!(s.below.scattering_per_m, [0.0; 3]);
        assert_eq!(
            s.below.scale_height_m,
            f64::from(c.scale_height_m.expect("h"))
        );
        // The floor: the relief under the datum, wherever the sea stands.
        assert_eq!(s.below.floor_radius_m, R_M - RELIEF_M);
        let ozone = s.ozone.expect("an earth-like body has an ozone layer");
        assert_eq!(
            at_ground(ozone.falloff),
            0.0,
            "the layer stands far over the ground"
        );
        for ch in 0..3 {
            let held = s.rayleigh.scattering_per_m[ch]
                + s.mie.scattering_per_m[ch]
                + s.mie.absorption_per_m[ch];
            assert!((s.below.extinction_per_m[ch] - held).abs() < 1e-18);
        }
    }

    /// The density at the ground by the engine's shapes: one for an exponential, the tent's height there.
    #[test]
    fn a_term_at_the_ground_reads_the_engines_own_shape() {
        assert_eq!(at_ground(Falloff::Exponential { scale_share: 0.1 }), 1.0);
        let reaching = at_ground(Falloff::Tent {
            center: 0.99,
            width: 0.1,
        });
        assert!((reaching - 0.8).abs() < 1e-12, "{reaching}");
        let far = at_ground(Falloff::Tent {
            center: 0.5,
            width: 0.2,
        });
        assert_eq!(far, 0.0);
    }

    #[test]
    fn the_sun_disc_is_half_a_degree_at_one_au_and_none_without_a_star() {
        let angle = sun_disk_angle_rad(1.0, AU_M).expect("lit");
        // 2 · 1.06 R☉ / AU (the fit's 1.06 at one solar mass).
        assert!((angle - 2.0 * 1.06 * R_SUN_M / AU_M).abs() < 1e-15);
        let deg = angle.to_degrees();
        assert!((deg - 0.565).abs() < 0.005, "{deg}");
        assert_eq!(sun_disk_angle_rad(1.0, 0.0), None);
        assert_eq!(sun_disk_angle_rad(0.0, AU_M), None);
        // Twice as far, the same star: half the disc.
        let far = sun_disk_angle_rad(4.0, 2.0 * AU_M).expect("lit");
        let expect = 2.0 * star_radius_from_luminosity_m(4.0) / (2.0 * AU_M);
        assert!((far - expect).abs() < 1e-15);
    }

    #[test]
    fn the_pick_key_is_the_shell_over_the_distance() {
        assert!((shell_angle(6.45e6, 1.29e7) - 0.5).abs() < 1e-12);
    }
}
