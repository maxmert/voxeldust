//! ★ THE ONE LAW OF MOTION FOR EVERY OCCUPANT (rulings B136–B144; `docs/investigation/2026-10-27/
//! star_system_physics_design.md` §13–§14): a walker, a hull, a suit and a loose rock move by the same law in every realm —
//! their own push, the realm's gravity field, the turning frame's terms from the rate the realm is told, and one contact
//! with the realm's ground. The occupant does not change between realms; the physics does (B144).
//!
//! Owns: the law's pure arithmetic — the field as an opaque closure ([`FieldFn`], injected as `MotionFn` is), a point
//! mass's pull, the turning terms ([`turning_terms`]), Byerlee's rock friction and the step through a contact
//! ([`step_with_contact`]).
//!
//! Does NOT own: where anything is, what the realm is told, or which ground it holds — the integrators that call this
//! read those from their own stores (SL1: the realm holding an occupant is the only writer of its position).
//!
//! **Example.** A hull resting on the home planet's plain: the field pulls it at 9.8 m/s² toward the centre, the turning
//! terms lighten it by the centrifugal's radial part, the ground pushes back what presses into it, and Byerlee's friction
//! holds it still against the slope; its pilot pushes up harder than the field pulls, and it lifts off.

use std::sync::Arc;

use glam::DVec3;

/// ★ A REALM'S GRAVITY FIELD: a point in the realm's own frame (metres from its origin) and an instant (seconds since the
/// universe's epoch) give the acceleration there (m/s²) — opaque, as [`crate::placement::MotionFn`] is: the composition
/// root builds it from what the realm IS (its told charter) and what it authors (its children's places), the integrators
/// run it and never name how it was made.
#[derive(Clone)]
pub struct FieldFn(pub Arc<dyn Fn(DVec3, f64) -> DVec3 + Send + Sync>);

impl FieldFn {
    /// The field's acceleration at `at` and `secs`.
    #[must_use]
    pub fn at(&self, at: DVec3, secs: f64) -> DVec3 {
        (self.0)(at, secs)
    }
}

impl std::fmt::Debug for FieldFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FieldFn(..)")
    }
}

/// ★ THE MEDIUM AT A POINT (the weather design §18, W4.4; ruling B403): how thick the air is there (kg/m³) and how it moves
/// in the realm's own frame (m/s) — what a hull's drag reads, against its velocity relative to the air.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Medium {
    /// The air's density, kg/m³ (nought in a vacuum).
    pub density_kgpm3: f64,
    /// The air's velocity in the realm's own frame, m/s (the wind).
    pub wind_mps: DVec3,
}

/// ★ A REALM'S MEDIUM: a point in the realm's own frame and an instant give the [`Medium`] there — opaque, as [`FieldFn`] is:
/// the composition root builds it from what the realm IS (its told charter's air, its own climate's wind), the integrators run
/// it and never name how it was made. The realm's own (D-MOVE-1 M2a: nothing about the medium crosses).
#[derive(Clone)]
pub struct MediumFn(pub Arc<dyn Fn(DVec3, f64) -> Medium + Send + Sync>);

impl MediumFn {
    /// The medium at `at` and `secs`.
    #[must_use]
    pub fn at(&self, at: DVec3, secs: f64) -> Medium {
        (self.0)(at, secs)
    }
}

impl std::fmt::Debug for MediumFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MediumFn(..)")
    }
}

/// The pull of a point mass of standard gravitational parameter `gm` (m³/s²) at `r` from its centre: `−G·M·r̂/|r|²`.
/// Nought at the centre itself (a point there has no direction to fall).
#[must_use]
pub fn point_mass_pull(gm: f64, r: DVec3) -> DVec3 {
    let d2 = r.length_squared();
    if d2 > 0.0 {
        -r * (gm / (d2 * d2.sqrt()))
    } else {
        DVec3::ZERO
    }
}

/// ★ THE TURNING FRAME'S TERMS (ruling B137 Q1 and Q5): the Coriolis `−2Ω×v` whole, and the centrifugal `−Ω×(Ω×r)`'s
/// RADIAL part only — the sphere stands as the level (Q5 (a)): its sideways part, which would carry every loose thing
/// toward the equator of a spherical ground, is folded away, a stated approximation consistent with the static sea on a
/// sphere. `turn` is the frame's angular velocity in its OWN axes (as its parent tells it), `r` the point from the frame's
/// centre, `v` the velocity in the frame.
///
/// **Example.** A rock at rest on the home planet's equator feels `Ω²R` = 3.7 mm/s² outward; one dropped from rest
/// 100 m up drifts east by the Coriolis term as it falls.
#[must_use]
pub fn turning_terms(turn: DVec3, r: DVec3, v: DVec3) -> DVec3 {
    let coriolis = -2.0 * turn.cross(v);
    let centrifugal = -turn.cross(turn.cross(r));
    let up = r.normalize_or_zero();
    coriolis + up * centrifugal.dot(up)
}

/// ★ BYERLEE'S LAW (Byerlee 1978, "Friction of rocks", the rock-friction law measured across rock kinds): a shear stress of
/// 0.85 times the normal stress under 200 MPa. The stress under a hull or a foot is far below 200 MPa, so the one contact
/// reads the law's low-stress coefficient (ruling B144 item 2) until the ground's substances state their own.
pub const BYERLEE_FRICTION_LOW_STRESS: f64 = 0.85;

/// How near its floor an occupant counts as touching it, metres: the world's finest ruler, the millimetre.
pub const CONTACT_SLOP_M: f64 = 1.0e-3;

/// ★ THE ONE CONTACT: the radius from the frame's centre the occupant's own origin may not go under (its ground's highest
/// point under its footprint plus how far it reaches below its origin along `up`), the outward normal there (the radial:
/// the sphere stands as the level, Q5), and the friction coefficient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// The floor's radius for the occupant's origin, metres from the frame's centre.
    pub floor_m: f64,
    /// The outward unit normal at the contact.
    pub up: DVec3,
    /// The friction coefficient of the contact.
    pub mu: f64,
}

/// ★ ONE STEP OF THE LAW: velocity first, then position from the new velocity (semi-implicit, stable under a strong
/// pull), through the contact when there is one — touching its floor, the occupant keeps no velocity into the ground and
/// its sliding is held by Coulomb's friction (`μ` times what presses it into the ground, an impulse a step: what it does
/// not cover still slides); a step that would carry its origin under the floor is set back on it. What lifts the
/// occupant (its push beating the field) presses nothing, so nothing holds it.
///
/// `pos` is the occupant's offset from `origin` (its berth's place in the frame) and stays one: the step adds to the
/// offset, never to the absolute point, so a body far out in a star system keeps every digit of its motion; the absolute
/// point `origin + pos` is read only against the contact's floor. `accel` is everything but the contact (push, field,
/// turning terms, drag).
#[must_use]
pub fn step_with_contact(
    origin: DVec3,
    pos: DVec3,
    vel: DVec3,
    accel: DVec3,
    contact: Option<Contact>,
    dt_s: f64,
) -> (DVec3, DVec3) {
    let mut v = vel + accel * dt_s;
    if let Some(c) = contact
        && (origin + pos).length() <= c.floor_m + CONTACT_SLOP_M
    {
        let pressing = (-accel.dot(c.up)).max(0.0);
        v -= c.up * v.dot(c.up).min(0.0);
        let sliding = v - c.up * v.dot(c.up);
        let grip = c.mu * pressing * dt_s;
        v -= if sliding.length() <= grip {
            sliding
        } else {
            sliding.normalize() * grip
        };
    }
    let mut p = pos + v * dt_s;
    if let Some(c) = contact
        && (origin + p).length() < c.floor_m
    {
        let up = (origin + p).normalize_or_zero();
        p = up * c.floor_m - origin;
        v -= up * v.dot(up).min(0.0);
    }
    (p, v)
}

/// ★ WHAT ONE OF AN OCCUPANT'S WAYS TO PUSH IS (ruling B145; the hull's rating shape): the hardest it pushes (m/s²) and the
/// speeds its stick reaches — `cruise_mps` at a full ordinary stick, `top_mps` at a full boost — facts of what it IS, carried
/// by the occupant unchanged between realms (B144).
///
/// **Example.** A human's legs: a 3 m/s² start, a 1.4 m/s walk, a 6 m/s run. The login EVA suit: 50 m/s², a 15 m/s
/// cruise, a 500 m/s boost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Actuator {
    /// The hardest it pushes, m/s².
    pub push_mps2: f64,
    /// The speed a full ordinary stick asks for, m/s.
    pub cruise_mps: f64,
    /// The speed a full boost asks for, m/s.
    pub top_mps: f64,
}

impl Actuator {
    /// The velocity the stick asks of this actuator: the stick (a direction no longer than one, in the frame's axes) at
    /// its cruise, or at its top when boosted.
    #[must_use]
    pub fn target(&self, stick: DVec3, boost: bool) -> DVec3 {
        stick * if boost { self.top_mps } else { self.cruise_mps }
    }
}

/// ★ A RATED PUSH TOWARD A VELOCITY (ruling B145: the stick is a fraction of the rating, never a stated speed): the push
/// that brings the velocity to `target` within one step, given what else accelerates the occupant (`other`: the field, the
/// turning terms, drag), no harder than `limit_mps2` — the actuator's own software pressing on its rating. A suit at a
/// still stick so holds itself still against its realm's field, which is what makes it hover (G-HOVER).
#[must_use]
pub fn push_toward(target: DVec3, vel: DVec3, other: DVec3, limit_mps2: f64, dt_s: f64) -> DVec3 {
    let want = (target - vel) / dt_s - other;
    let n = want.length();
    if n > limit_mps2 {
        want * (limit_mps2 / n)
    } else {
        want
    }
}

/// ★ THE LEGS' PUSH (ruling B145): only while the ground holds the occupant, only ALONG it (the tangent plane of the
/// contact's up), toward the stick's pace relative to the ground (the frame's own: the ground stands still in it), no harder
/// than the legs' rating nor than the ground's grip — `μ` times what presses the occupant into it (a foot cannot push more
/// than its friction holds). The legs' push IS the contact's friction while they stand on it.
#[must_use]
pub fn legs_push(
    legs: &Actuator,
    target: DVec3,
    vel: DVec3,
    other: DVec3,
    contact: &Contact,
    dt_s: f64,
) -> DVec3 {
    let along = |v: DVec3| v - contact.up * v.dot(contact.up);
    let grip = contact.mu * (-other.dot(contact.up)).max(0.0);
    push_toward(
        along(target),
        along(vel),
        along(other),
        legs.push_mps2.min(grip),
        dt_s,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GM_HOME: f64 = 9.818 * 6.4e6 * 6.4e6;

    #[test]
    fn a_point_mass_pulls_toward_its_centre_by_the_inverse_square() {
        let at = DVec3::new(0.0, 0.0, 6.4e6);
        let g = point_mass_pull(GM_HOME, at);
        assert!((g - DVec3::new(0.0, 0.0, -9.818)).length() < 1.0e-9);
        assert!((point_mass_pull(GM_HOME, at * 2.0).length() - 9.818 / 4.0).abs() < 1.0e-9);
        assert_eq!(point_mass_pull(GM_HOME, DVec3::ZERO), DVec3::ZERO);
        let field = FieldFn(Arc::new(|at, _| point_mass_pull(GM_HOME, at)));
        assert_eq!(field.at(at, 3.0), g);
        assert_eq!(format!("{field:?}"), "FieldFn(..)");
    }

    #[test]
    fn a_medium_answers_its_air_at_a_point() {
        let medium = MediumFn(Arc::new(|at: DVec3, secs| Medium {
            density_kgpm3: 1.2,
            wind_mps: DVec3::new(at.x * 0.0 + secs, 0.0, 0.0),
        }));
        let m = medium.at(DVec3::new(1.0, 2.0, 3.0), 5.0);
        assert_eq!(m.density_kgpm3, 1.2);
        assert_eq!(m.wind_mps, DVec3::new(5.0, 0.0, 0.0));
        assert_eq!(format!("{medium:?}"), "MediumFn(..)");
        assert_eq!(Medium::default().density_kgpm3, 0.0);
    }

    #[test]
    fn the_turning_terms_keep_the_centrifugals_radial_part_and_the_coriolis_whole() {
        let turn = DVec3::new(0.0, 0.0, 2.42e-5);
        // At rest on the equator: Ω²R outward, nothing sideways.
        let r = DVec3::new(6.4e6, 0.0, 0.0);
        let a = turning_terms(turn, r, DVec3::ZERO);
        assert!((a - DVec3::new(2.42e-5 * 2.42e-5 * 6.4e6, 0.0, 0.0)).length() < 1.0e-15);
        // At 45° the full centrifugal leans toward the equator; the fold keeps its radial part alone.
        let r45 = DVec3::new(1.0, 0.0, 1.0).normalize() * 6.4e6;
        let a45 = turning_terms(turn, r45, DVec3::ZERO);
        assert!(a45.cross(r45).length() < 1.0e-18, "radial only: {a45}");
        assert!((a45.length() - 0.5 * 2.42e-5 * 2.42e-5 * 6.4e6).abs() < 1.0e-15);
        // Moving east at 100 m/s on the equator: the Coriolis lifts.
        let east = turning_terms(turn, r, DVec3::new(0.0, 100.0, 0.0)) - a;
        assert!((east - DVec3::new(2.0 * 2.42e-5 * 100.0, 0.0, 0.0)).length() < 1.0e-15);
        // A frame with no turn has no terms; a point at the centre has no centrifugal.
        assert_eq!(turning_terms(DVec3::ZERO, r, DVec3::X), DVec3::ZERO);
        assert_eq!(turning_terms(turn, DVec3::ZERO, DVec3::ZERO), DVec3::ZERO);
    }

    #[test]
    fn the_contact_holds_a_resting_body_and_lets_a_pushed_one_go() {
        let up = DVec3::Z;
        let floor = 6.4e6;
        let c = Some(Contact {
            floor_m: floor,
            up,
            mu: BYERLEE_FRICTION_LOW_STRESS,
        });
        let at = up * floor;
        let g = DVec3::new(0.0, 0.0, -9.818);
        // Resting: held, exactly.
        assert_eq!(
            step_with_contact(DVec3::ZERO, at, DVec3::ZERO, g, c, 0.02),
            (at, DVec3::ZERO)
        );
        // A sideways pull the friction covers (tan θ < μ): held.
        let slope = g + DVec3::new(5.0, 0.0, 0.0);
        assert_eq!(
            step_with_contact(DVec3::ZERO, at, DVec3::ZERO, slope, c, 0.02),
            (at, DVec3::ZERO)
        );
        // One it cannot cover: it slides, slowed by the friction.
        let steep = g + DVec3::new(9.0, 0.0, 0.0);
        let (p, v) = step_with_contact(DVec3::ZERO, at, DVec3::ZERO, steep, c, 0.02);
        assert!((v.x - (9.0 - 0.85 * 9.818) * 0.02).abs() < 1.0e-12, "{v}");
        assert_eq!(v.z, 0.0);
        assert_eq!(p.z, floor);
        // Falling onto it: the velocity into the ground is gone and the origin stands on the floor.
        let above = up * (floor + 0.01);
        let (p, v) = step_with_contact(DVec3::ZERO, above, DVec3::new(0.0, 0.0, -2.0), g, c, 0.02);
        assert!((p.length() - floor).abs() < 1.0e-6);
        assert_eq!(v.z, 0.0);
        // A push that beats the field presses nothing: it lifts.
        let (p, v) = step_with_contact(
            DVec3::ZERO,
            at,
            DVec3::ZERO,
            DVec3::new(0.0, 0.0, 5.0),
            c,
            0.02,
        );
        assert!(v.z > 0.0);
        assert!(p.length() > floor);
        // No contact: free fall.
        let (p, v) = step_with_contact(DVec3::ZERO, at, DVec3::ZERO, g, None, 0.02);
        assert!((v.z + 9.818 * 0.02).abs() < 1.0e-12);
        assert!(p.length() < floor);
        // An offset from a berth steps the same as the absolute point does.
        let berth = up * (floor - 30.0);
        let (q, w) = step_with_contact(berth, at - berth, DVec3::ZERO, steep, c, 0.02);
        let (p2, v2) = step_with_contact(DVec3::ZERO, at, DVec3::ZERO, steep, c, 0.02);
        assert!((berth + q - p2).length() < 1.0e-6);
        assert_eq!(w, v2);
        // Far above its floor the contact does nothing.
        let high = up * (floor + 100.0);
        assert_eq!(
            step_with_contact(DVec3::ZERO, high, DVec3::ZERO, g, c, 0.02),
            step_with_contact(DVec3::ZERO, high, DVec3::ZERO, g, None, 0.02)
        );
    }

    const LEGS: Actuator = Actuator {
        push_mps2: 3.0,
        cruise_mps: 1.4,
        top_mps: 6.0,
    };
    const SUIT: Actuator = Actuator {
        push_mps2: 50.0,
        cruise_mps: 15.0,
        top_mps: 500.0,
    };

    #[test]
    fn a_rated_push_reaches_its_target_within_its_rating_and_a_still_suit_hovers() {
        assert_eq!(LEGS.target(DVec3::X, false), DVec3::new(1.4, 0.0, 0.0));
        assert_eq!(SUIT.target(DVec3::X, true), DVec3::new(500.0, 0.0, 0.0));
        let g = DVec3::new(0.0, 0.0, -9.818);
        // A still stick holds the suit still against the field: the push is the field's opposite.
        let hold = push_toward(DVec3::ZERO, DVec3::ZERO, g, SUIT.push_mps2, 0.02);
        assert!((hold + g).length() < 1.0e-12);
        let (_, v) = step_with_contact(DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, hold + g, None, 0.02);
        assert!(v.length() < 1.0e-12, "it hovers: {v}");
        // A far target is reached no harder than the rating.
        let push = push_toward(
            SUIT.target(DVec3::X, true),
            DVec3::ZERO,
            g,
            SUIT.push_mps2,
            0.02,
        );
        assert!((push.length() - SUIT.push_mps2).abs() < 1.0e-9);
        // A near one exactly, in one step.
        let near = push_toward(
            DVec3::new(0.01, 0.0, 0.0),
            DVec3::ZERO,
            DVec3::ZERO,
            50.0,
            0.02,
        );
        assert!((near - DVec3::new(0.5, 0.0, 0.0)).length() < 1.0e-12);
    }

    #[test]
    fn the_legs_push_only_along_the_ground_and_no_harder_than_its_grip() {
        let up = DVec3::Z;
        let contact = Contact {
            floor_m: 6.4e6,
            up,
            mu: BYERLEE_FRICTION_LOW_STRESS,
        };
        let g = DVec3::new(0.0, 0.0, -9.818);
        // Walking off from rest: along the ground, at the legs' rating.
        let push = legs_push(
            &LEGS,
            LEGS.target(DVec3::X, false),
            DVec3::ZERO,
            g,
            &contact,
            0.02,
        );
        assert_eq!(push.z, 0.0);
        assert!((push.length() - LEGS.push_mps2).abs() < 1.0e-9);
        // At the pace already: nothing more.
        let at_pace = legs_push(
            &LEGS,
            LEGS.target(DVec3::X, false),
            DVec3::new(1.4, 0.0, 0.0),
            g,
            &contact,
            0.02,
        );
        assert!(at_pace.length() < 1.0e-12);
        // Pressed lightly into the ground (a weak field), the grip binds before the legs do.
        let light = DVec3::new(0.0, 0.0, -1.0);
        let slip = legs_push(
            &LEGS,
            LEGS.target(DVec3::X, true),
            DVec3::ZERO,
            light,
            &contact,
            0.02,
        );
        assert!((slip.length() - BYERLEE_FRICTION_LOW_STRESS).abs() < 1.0e-9);
        // Not pressed at all (lifted off): no grip, no push.
        let lifted = legs_push(
            &LEGS,
            LEGS.target(DVec3::X, true),
            DVec3::ZERO,
            -g,
            &contact,
            0.02,
        );
        assert_eq!(lifted, DVec3::ZERO);
    }
}
