//! ★ THE EYE'S THRESHOLDS (Crumey 2014, MNRAS 442, 2600, fitted to Blackwell 1946, JOSA 36, 624) — the one copy of
//! the law that the look gates (`vd_client_harness::eye`, ruling B27) and the drawing read.
//!
//! Blackwell measured, for a uniform disc on a uniform field, the contrast his observers saw half of the time, for
//! discs 0.6′ to 6° across on fields from starlight to daylight. Crumey fitted the whole table with one smooth law:
//! under RICCÒ's area the eye sums a patch's light, so the threshold falls with the area (`R / A`); past it the
//! threshold stands at the Weber fraction `C∞`; one exponent `q` joins the two:
//! `C_th = ((R / A)^q + C∞^q)^(1/q)` ([`threshold_contrast`]).
//!
//! **A point of light** (a star: a patch far under Riccò's area) is seen when its ILLUMINANCE at the eye passes
//! `R · F` on a field of luminance `F` ([`point_threshold_lux`]: its contrast `E / (A·F)` against `R / A`). So a
//! star that stands out at night is lost by day: on the natural night sky (Falchi et al. 2016's 174 µcd/m²) the eye
//! takes a point of 4 × 10⁻⁹ lux (magnitude 6.8); on a day sky of 5 000 cd/m² it needs 4 × 10⁻⁵ lux (magnitude −3.3,
//! a Venus).
//!
//! **The stars' share** ([`star_seen_share`], the drawing's law, ruling B253): the stars are drawn as the eye sees
//! them under the natural night sky (the look the owner gave at D6, ruling B34); where the light behind a star is
//! brighter, the eye's threshold rises, and the star's drawn light falls by the same ratio — the threshold under the
//! natural sky over the threshold under the natural sky plus the drawn sky's own light. The drawn sky holds no
//! airglow, zodiacal light or unresolved starlight, so the natural sky is added, never replaced: the share is one
//! under a dark sky and at most one anywhere, with no clamp. A faint star leaves the twilight first, a bright one
//! last, and by day only a Venus-bright point is left — the order the eye meets them in.

/// ★ RICCÒ'S CONSTANT's five coefficients (Crumey 2014, equations 25 and 28, the whole range of Blackwell's fields):
/// `R = (√(a1·s² + a2·s + a3) + a4·s + a5)²` with `s = F^(-1/4)`. The drawing's shader reads them as a uniform.
pub const RICCO_COEFFICIENTS: [f64; 5] = [5.949e-8, -2.389e-7, 2.459e-7, 4.120e-4, -4.225e-4];

/// ★ THE NATURAL NIGHT SKY's luminance, cd/m² — Falchi et al. 2016 (Science Advances 2, e1600377): 22.0 mag/arcsec²
/// in V, the clear moonless background away from the Milky Way and the zodiacal light at the solar minimum. The
/// background the eye always has, which the drawn sky leaves out.
pub const NATURAL_NIGHT_SKY_CD_M2: f64 = 1.74e-4;

/// ★ THE LUMINOUS SOLAR CONSTANT, lux — Darula, Kittler & Gueymard 2005 (Solar Energy 79, 559), the year's mean
/// illuminance of the Sun outside the air at one astronomical unit: a star of `L` solar luminosities at `d` gives
/// `E_v0 · L · (AU / d)²` ([`star_lux`]). Every class is taken at the Sun's luminous efficacy (the luminosity the
/// window carries is the star's whole output).
pub const LUMINOUS_SOLAR_CONSTANT_LUX: f64 = 133_800.0;

/// ★ RICCÒ'S CONSTANT in steradians on a field of `field` cd/m² (Crumey 2014, equations 25 and 28, the whole range
/// of Blackwell's fields): under Riccò's area the threshold contrast is `R / A`.
#[must_use]
pub fn ricco_sr(field: f64) -> f64 {
    let [a1, a2, a3, a4, a5] = RICCO_COEFFICIENTS;
    let s = field.powf(-0.25);
    let r = (a1 * s * s + a2 * s + a3).sqrt() + a4 * s + a5;
    r * r
}

/// Crumey 2014's coefficients of the large patch's threshold (equations 39 and 40; the eye meter's shader holds them too).
pub const WEBER_COEFFICIENTS: [f64; 5] = [9.606e-6, -4.112e-5, 5.019e-5, 4.837e-3, -4.884e-3];

/// ★ THE WEBER CONTRAST of a large patch on a field of `field` cd/m² (Crumey 2014, equations 39 and 40): the
/// threshold the contrast falls to as the area grows.
#[must_use]
pub fn weber_contrast(field: f64) -> f64 {
    let [b1, b2, b3, b4, b5] = WEBER_COEFFICIENTS;
    let s = field.powf(-0.25);
    (b1 * s * s + b2 * s + b3).sqrt() + b4 * s + b5
}

/// THE JOINING EXPONENT on a field of `field` cd/m² (Crumey 2014, equations 42 to 44): day, twilight, night.
#[must_use]
pub fn joining_exponent(field: f64) -> f64 {
    if field >= 3.40 {
        1.146 - 0.0885 * field.log10()
    } else if field >= 0.193 {
        0.8861 + 0.4 * field.log10()
    } else {
        0.6
    }
}

/// ★ THE EYE'S THRESHOLD CONTRAST for a patch of `area_sr` steradians on a field of `field` cd/m² (Crumey 2014,
/// equation 41): the contrast that Blackwell's observers saw half of the time.
#[must_use]
pub fn threshold_contrast(area_sr: f64, field: f64) -> f64 {
    let q = joining_exponent(field);
    ((ricco_sr(field) / area_sr).powf(q) + weber_contrast(field).powf(q)).powf(1.0 / q)
}

/// ★ THE THRESHOLD OF A POINT OF LIGHT, lux, on a field of `field` cd/m²: `R · F` (a point's contrast `E / (A·F)`
/// against Riccò's `R / A`; the area cancels).
#[must_use]
pub fn point_threshold_lux(field: f64) -> f64 {
    ricco_sr(field) * field
}

/// ★ THE STARS' SHARE behind a sky of `sky_cd_m2` (the drawn light behind the star, in cd/m²): the eye's point
/// threshold under the natural night sky over its threshold under that sky plus the drawn light. One under a dark
/// sky, falling as the sky brightens. A negative or not-a-number reading counts as no light (`f64::max` keeps the
/// number side).
#[must_use]
pub fn star_seen_share(sky_cd_m2: f64) -> f64 {
    let n = NATURAL_NIGHT_SKY_CD_M2;
    point_threshold_lux(n) / point_threshold_lux(n + sky_cd_m2.max(0.0))
}

/// ★ A STAR'S ILLUMINANCE outside the air, lux: `E_v0 · L · (AU / d)²` for `luma_lsun` solar luminosities at
/// `distance_m` (nought for no light or no distance).
#[must_use]
pub fn star_lux(luma_lsun: f64, distance_m: f64) -> f64 {
    if luma_lsun <= 0.0 || distance_m <= 0.0 {
        return 0.0;
    }
    let au_over_d = vd_core::stellar::AU_M / distance_m;
    LUMINOUS_SOLAR_CONSTANT_LUX * luma_lsun * au_over_d * au_over_d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs()
    }

    /// ★ A POINT'S THRESHOLD by magnitude (`m = −14.18 − 2.5·log10(E / lux)`): about 6.8 under the natural night sky,
    /// about −3.3 on a 5 000 cd/m² day sky — Venus (−4.4) seen by day, Sirius (−1.5) not.
    #[test]
    fn a_point_is_seen_at_the_eyes_magnitudes() {
        let magnitude = |lux: f64| -14.18 - 2.5 * lux.log10();
        let night = magnitude(point_threshold_lux(NATURAL_NIGHT_SKY_CD_M2));
        assert!((6.5..7.1).contains(&night), "night limit {night}");
        let day = magnitude(point_threshold_lux(5_000.0));
        assert!((-3.6..-3.0).contains(&day), "day limit {day}");
        assert!(day > -4.4 && day < -1.5);
    }

    /// ★ THE SHARE: one under a dark sky (and for a broken reading), never over one, falling monotonically through
    /// the twilight to a ten-thousandth by day.
    #[test]
    fn the_stars_share_falls_from_night_to_day() {
        assert!(near(star_seen_share(0.0), 1.0, 1e-12));
        assert!(near(star_seen_share(-3.0), 1.0, 1e-12));
        assert!(near(star_seen_share(f64::NAN), 1.0, 1e-12));
        let fields = [1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6];
        let shares: Vec<f64> = fields.iter().map(|&f| star_seen_share(f)).collect();
        assert!(shares.iter().all(|&s| s > 0.0 && s <= 1.0));
        assert!(shares.windows(2).all(|w| w[1] < w[0]), "{shares:?}");
        let twilight = star_seen_share(1.0);
        assert!((0.03..0.1).contains(&twilight), "twilight {twilight}");
        let day = star_seen_share(5_000.0);
        assert!((5e-5..2e-4).contains(&day), "day {day}");
    }

    /// ★ THE SUN'S ILLUMINANCE: the luminous solar constant at one unit, falling with the square of the distance;
    /// nought for no light or no distance.
    #[test]
    fn a_stars_illuminance_is_the_inverse_square() {
        let au = vd_core::stellar::AU_M;
        assert!(near(star_lux(1.0, au), LUMINOUS_SOLAR_CONSTANT_LUX, 1e-12));
        assert!(near(
            star_lux(4.0, 2.0 * au),
            LUMINOUS_SOLAR_CONSTANT_LUX,
            1e-12
        ));
        assert_eq!(star_lux(0.0, au), 0.0);
        assert_eq!(star_lux(1.0, 0.0), 0.0);
    }
}
