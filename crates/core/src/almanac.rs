//! ★ THE ALMANAC A BODY READS OFF ITS TOLD ROW (rulings B137 Q3 and B147; the weather design §5): where its star stands in
//! its own sky at the row's instant — its SEASON (the sun's declination) and its HOUR (the sub-solar longitude) — for its
//! weather, its melt and its light. A body never computes where it is or how it faces (B136, SL1 clause 3): it reads them
//! off the row its parent authored and told it, an instrument with an instant (clause 2), and the star stands at that
//! parent's origin — a planet's and a moon's alike, both its star system's children (B137 Q2).
//!
//! **Example.** The home planet's row at one tick puts it 1.55 × 10¹¹ m from its system's origin with its facing; the
//! star then stands at declination +12.4°, over longitude 37.0° east of its prime meridian: a northern spring afternoon
//! there.

use glam::DVec3;

use crate::frame::FramePlacement;
use crate::pose::{LatticePos, Tier};

/// Where a body's star stands in its own sky.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    /// The star's direction in the body's OWN axes (its pole `+Z`, its prime meridian `+X`), unit.
    pub dir: DVec3,
    /// The season: the sun's declination, radians north of the body's equator.
    pub declination: f64,
    /// The hour: the sub-solar point's longitude east of the body's prime meridian, radians in `(−π, π]`.
    pub subsolar_longitude: f64,
    /// The star's distance, metres (its light falls with its square).
    pub distance_m: f64,
    /// ★ How fast the season moves: the declination's rate, rad/s — the star's apparent motion from the told row's own
    /// velocity (the body's spin about its pole moves no declination). Positive while the north's summer comes on.
    pub declination_rate: f64,
    /// ★ How fast the star crosses the body's sky apart from the spin, rad/s: its apparent motion off the told row's velocity
    /// — the season's rate along the year (`dλ/dt`), the instrument a body carries its season back or forward by.
    pub orbit_rate: f64,
}

impl Sun {
    /// ★ THE SEASON'S ANGLE `λ` along the year (rulings B147; the chain's own `sin δ = sin ε·sin λ`, `λ = 0` at the north's
    /// spring equinox), radians in `(−π, π]`: `sin λ` off the declination and the tilt's cosine `tilt_cos`, the sign of
    /// `cos λ` off whether the declination rises. `None` for an untilted body (no seasons to place).
    #[must_use]
    pub fn season_angle(&self, tilt_cos: f64) -> Option<f64> {
        let sin_tilt = (1.0 - tilt_cos * tilt_cos).sqrt();
        if sin_tilt <= 0.0 {
            return None;
        }
        // The quantised tilt and the declination's own rounding may carry the ratio a hair past one: asin's domain.
        let sin_l = (self.declination.sin() / sin_tilt).clamp(-1.0, 1.0);
        let cos_l = (1.0 - sin_l * sin_l).sqrt().copysign(self.declination_rate);
        Some(sin_l.atan2(cos_l))
    }
}

/// ★ THE STAR IN THE BODY'S OWN SKY, off the row its parent told it: the parent's origin seen from the row's origin,
/// carried into the body's own axes by the told facing. `None` for a row at the parent's very origin (no direction).
#[must_use]
pub fn sun_of_row(row: &FramePlacement) -> Option<Sun> {
    let at = row.anchor().delta_m(LatticePos::ORIGIN, Tier::Fine);
    let distance_m = at.length();
    if distance_m <= 0.0 {
        return None;
    }
    let dir = (row.orientation.inverse() * (-at / distance_m)).normalize();
    // The star's apparent motion in the parent's axes, `d(−p̂)/dt = −(v − p̂·(p̂·v))/r`, carried into the body's axes: its
    // pole-ward part is the declination's rate (the spin about the pole moves none).
    let across = row.velocity - (at / distance_m) * (at / distance_m).dot(row.velocity);
    let moving = row.orientation.inverse() * (-across / distance_m);
    let cos_dec = (1.0 - dir.z * dir.z).max(0.0).sqrt();
    Some(Sun {
        declination_rate: if cos_dec > 0.0 {
            moving.z / cos_dec
        } else {
            0.0
        },
        dir,
        // The unit vector's rounding may carry its component a part in 10¹⁶ past one: asin's own domain, not a cap.
        declination: dir.z.clamp(-1.0, 1.0).asin(),
        orbit_rate: moving.length(),
        subsolar_longitude: dir.y.atan2(dir.x),
        distance_m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    #[test]
    fn the_star_stands_where_the_told_row_puts_it_in_the_bodys_own_sky() {
        // A body 1 AU out along +X of its parent, unturned: the star along −X, on its equator, over longitude 180°.
        let row = FramePlacement::moving(DVec3::new(1.5e11, 0.0, 0.0), DVec3::ZERO);
        let sun = sun_of_row(&row).expect("a sun");
        assert!((sun.dir - DVec3::NEG_X).length() < 1.0e-12);
        assert!(sun.declination.abs() < 1.0e-12);
        assert!((sun.subsolar_longitude.abs() - std::f64::consts::PI).abs() < 1.0e-12);
        assert!((sun.distance_m - 1.5e11).abs() < 1.0e-3);
        // Turned a quarter about its pole: the star moves a quarter of the way round its sky.
        let turned = FramePlacement {
            orientation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            ..row
        };
        let s = sun_of_row(&turned).expect("a sun");
        assert!((s.dir - DVec3::Y).length() < 1.0e-12, "{}", s.dir);
        assert!((s.subsolar_longitude - std::f64::consts::FRAC_PI_2).abs() < 1.0e-12);
        // Tilted: the pole leans toward the star (on −X, so a turn about −Y), a summer's declination.
        let tilt = 0.4;
        let tilted = FramePlacement {
            orientation: DQuat::from_rotation_y(-tilt),
            ..row
        };
        let t = sun_of_row(&tilted).expect("a sun");
        assert!((t.declination - tilt).abs() < 1.0e-12, "{}", t.declination);
        // At the parent's very origin: no sun.
        assert_eq!(sun_of_row(&FramePlacement::identity()), None);
        // Moving along its orbit with its pole tilted toward +X: the season's angle walks the year.
        let tilt = 0.96_f64;
        let pole = DQuat::from_rotation_y(-tilt);
        let at = |angle: f64| FramePlacement {
            orientation: pole,
            ..FramePlacement::moving(
                DVec3::new(angle.cos(), angle.sin(), 0.0) * 1.5e11,
                DVec3::new(-angle.sin(), angle.cos(), 0.0) * 3.0e4,
            )
        };
        let mut last: Option<f64> = None;
        for k in 0..16 {
            let angle = std::f64::consts::TAU * f64::from(k) / 16.0 + 0.1;
            let sun = sun_of_row(&at(angle)).expect("a sun");
            // The season's rate: the orbit's own, v / r, whatever the tilt.
            assert!(
                (sun.orbit_rate - 3.0e4 / 1.5e11).abs() < 1.0e-18,
                "{}",
                sun.orbit_rate
            );
            let lambda = sun.season_angle(tilt.cos()).expect("a tilted body");
            // The chain's own law holds: sin δ = sin ε · sin λ.
            assert!((sun.declination.sin() - tilt.sin() * lambda.sin()).abs() < 1.0e-9);
            if let Some(prev) = last {
                let step = (lambda - prev + std::f64::consts::TAU) % std::f64::consts::TAU;
                assert!(
                    (step - std::f64::consts::TAU / 16.0).abs() < 1.0e-6,
                    "{step}"
                );
            }
            last = Some(lambda);
        }
        // An untilted body has no seasons to place.
        let flat = sun_of_row(&row).expect("a sun");
        assert_eq!(flat.season_angle(1.0), None);
    }
}
