//! ★ THE SPIN LAW OF A GENERATED BODY (the star system's physics, rulings B136, B137, B140; the design
//! `docs/investigation/2026-10-27/star_system_physics_design.md` §3.2): a body turns about a fixed pole at a constant rate —
//! the closed form of the one motion law at zero torque (Category A, `f(seed, tick)`, never accumulated). Its PARENT
//! evaluates it and writes the attitude and the angular velocity into the body's placement row; the body never counts its
//! own angle (B136).
//!
//! - The pole is built on the orbit's own node frame, `R_z(Ω)·R_x(i)·R_z(α)·R_x(ε)`: the obliquity `ε` measured from the
//!   orbit's normal (as the climate reads it), about an azimuth `α` counted from the ascending node.
//! - A body that is not locked turns once in its SIDEREAL day; a retrograde one (`cos ε < 0`) turns the other way by its
//!   pole alone.
//! - A TIDALLY LOCKED body turns with its orbit — once a period, in the orbit's own sense — and its prime meridian faces
//!   its primary at periapsis (the face held on average; the libration of an eccentric or tilted orbit is the law's own).
//!
//! **Example.** The home planet, its day 259 597 s and its tilt cosine 586/1024 (55.1°): its pole leans 55.1° from its
//! orbit's normal; the far stars cross its sky once in 72.11 h; its sun once a solar day, 72.65 h.

use core::f64::consts::TAU;

use glam::{DQuat, DVec3};

use crate::celestial::OrbitalElements;

/// One body's spin: its pole's frame, its sidereal period and its phase at the epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spin {
    /// The pole's frame in the parent's axes: the body's north pole is `pole · ẑ`, its prime meridian at phase zero
    /// `pole · x̂`.
    pub pole: DQuat,
    /// The sidereal period in seconds (`> 0`).
    pub period_s: f64,
    /// The rotation angle at the epoch, in radians.
    pub phase: f64,
}

impl Spin {
    /// The rotation angle about the pole at `secs` since the epoch — the period's own fraction first, so a long clock
    /// keeps every digit of the angle.
    #[must_use]
    pub fn angle_at(&self, secs: f64) -> f64 {
        TAU * (secs.rem_euclid(self.period_s) / self.period_s) + self.phase
    }

    /// The body's attitude at `secs`: the rotation taking its own axes into its parent's.
    #[must_use]
    pub fn orientation_at(&self, secs: f64) -> DQuat {
        self.pole * DQuat::from_axis_angle(DVec3::Z, self.angle_at(secs))
    }

    /// The body's angular velocity in its parent's axes (rad/s): the rate along its pole.
    #[must_use]
    pub fn angular_velocity(&self) -> DVec3 {
        (TAU / self.period_s) * (self.pole * DVec3::Z)
    }
}

/// The pole's frame on `orbit`'s node frame: `R_z(Ω)·R_x(i)·R_z(α)·R_x(ε)`, `ε` from its cosine.
#[must_use]
pub fn pole_of(orbit: &OrbitalElements, azimuth: f64, tilt_cos: f64) -> DQuat {
    DQuat::from_axis_angle(DVec3::Z, orbit.raan)
        * DQuat::from_axis_angle(DVec3::X, orbit.inclination)
        * DQuat::from_axis_angle(DVec3::Z, azimuth)
        * DQuat::from_axis_angle(DVec3::X, tilt_cos.acos())
}

/// ★ A TIDALLY LOCKED BODY'S SPIN: it turns with its orbit (the period its orbit's, the sense its orbit's — a drawn tilt
/// past 90° is the same seasons' tilt `180° − ε` turned the orbit's way, since a body cannot be locked against its own
/// orbit), and its prime meridian faces its primary at periapsis (periapsis passes at a mean anomaly of nought).
#[must_use]
pub fn locked_spin(orbit: &OrbitalElements, azimuth: f64, tilt_cos: f64) -> Spin {
    let pole = pole_of(orbit, azimuth, tilt_cos.abs());
    let periapsis = DQuat::from_axis_angle(DVec3::Z, orbit.raan)
        * DQuat::from_axis_angle(DVec3::X, orbit.inclination)
        * DQuat::from_axis_angle(DVec3::Z, orbit.arg_periapsis)
        * DVec3::X;
    let toward = pole.inverse() * -periapsis;
    // The angle at periapsis, carried back to the epoch along the mean motion: `angle(t) = n·t + M₀ + facing`.
    Spin {
        pole,
        period_s: orbit.period(),
        phase: toward.y.atan2(toward.x) + orbit.mean_anomaly_epoch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celestial::orbital_state;

    fn orbit() -> OrbitalElements {
        OrbitalElements {
            sma: 3.84e8,
            ecc: 0.055,
            inclination: 0.09,
            raan: 1.1,
            arg_periapsis: 2.3,
            mean_anomaly_epoch: 0.7,
            central_mass: 5.97e24,
        }
    }

    #[test]
    fn a_free_body_turns_once_a_sidereal_day_about_its_tilted_pole() {
        let o = orbit();
        let spin = Spin {
            pole: pole_of(&o, 0.4, 586.0 / 1024.0),
            period_s: 259_597.0,
            phase: 0.3,
        };
        // The pole leans the tilt from the orbit's normal.
        let normal = DQuat::from_axis_angle(DVec3::Z, o.raan)
            * DQuat::from_axis_angle(DVec3::X, o.inclination)
            * DVec3::Z;
        let pole = spin.pole * DVec3::Z;
        assert!((pole.dot(normal) - 586.0 / 1024.0).abs() < 1e-12);
        // Once a day the attitude comes back; half a day turns the meridian half way about the pole.
        let t = 1.79e9;
        let (a, b) = (
            spin.orientation_at(t),
            spin.orientation_at(t + spin.period_s),
        );
        assert!((a * DVec3::X - b * DVec3::X).length() < 1e-9);
        let half = spin.orientation_at(t + spin.period_s / 2.0) * DVec3::X;
        assert!((half + a * DVec3::X).length() < 1e-9);
        // The pole stays put, and the angular velocity is the rate along it.
        assert!((a * DVec3::Z - pole).length() < 1e-12);
        assert!((spin.angular_velocity() - (TAU / 259_597.0) * pole).length() < 1e-18);
        // The angle is the day's own fraction: a clock 10⁹ s on reads the same angle as its remainder.
        assert!((spin.angle_at(t) - spin.angle_at(t.rem_euclid(spin.period_s))).abs() < 1e-12);
        // The attitude's derivative is the angular velocity crossed with the axis it turns.
        let dt = 1.0;
        let x0 = spin.orientation_at(t) * DVec3::X;
        let x1 = spin.orientation_at(t + dt) * DVec3::X;
        assert!(((x1 - x0) / dt - spin.angular_velocity().cross(x0)).length() < 1e-9);
    }

    #[test]
    fn a_locked_body_faces_its_primary_at_periapsis_and_turns_with_its_orbit() {
        let o = orbit();
        // A tilt past 90° is turned the orbit's way: the same seasons' tilt, the orbit's sense.
        for tilt_cos in [0.951, -0.951] {
            let spin = locked_spin(&o, 0.4, tilt_cos);
            assert_eq!(spin.period_s, o.period());
            let normal = DQuat::from_axis_angle(DVec3::Z, o.raan)
                * DQuat::from_axis_angle(DVec3::X, o.inclination)
                * DVec3::Z;
            assert!(spin.angular_velocity().dot(normal) > 0.0);
            // At periapsis (mean anomaly nought) the meridian's equatorial direction points at the primary.
            let t_peri = (TAU - o.mean_anomaly_epoch) / o.mean_motion();
            let toward = -orbital_state(&o, t_peri).position.normalize();
            let meridian = spin.orientation_at(t_peri) * DVec3::X;
            let pole = spin.pole * DVec3::Z;
            let in_plane = (toward - pole * toward.dot(pole)).normalize();
            assert!(
                (meridian - in_plane).length() < 1e-9,
                "{meridian} {in_plane}"
            );
            // A whole orbit on, at the next periapsis, the face is the same.
            let again = spin.orientation_at(t_peri + o.period()) * DVec3::X;
            assert!((again - meridian).length() < 1e-9);
        }
    }
}
