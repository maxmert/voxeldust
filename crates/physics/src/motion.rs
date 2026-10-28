//! THE ONE MOTION DISCRIMINANT (SL4, the placement arc). Both arms of every match here write the
//! SAME kind of value into the SAME row shape — a [`FramePlacement`] — so nobody downstream can tell
//! which arm ran: a ship, a station, a moon and a rock cross by identical code because that code
//! cannot tell them apart. Adding a way of moving is a NEW ARM HERE, ZERO consumer change (HR4 — the
//! [`Motion::Integrated`] arm is that claim's standing proof).
//!
//! Motion reaches the simulation ONLY as an opaque [`MotionFn`] closure (injected at boot, the
//! `sim::io` seam discipline) or as authored placement-book rows — never as a nameable type: the
//! crossing path has no Cargo edge to this crate (`crate_isolation` gate).

use std::sync::Arc;

use glam::{DQuat, DVec3};
use vd_core::frame::FramePlacement;
use vd_core::placement::MotionFn;
use vd_core::pose::Tier;

use crate::celestial::{OrbitalElements, orbital_state};
use crate::spin::Spin;

/// How ONE child moves in its parent's frame. PRIVATE knowledge of this crate's callers (boot
/// composition, the demand spawner): consumers read rows, never arms.
#[derive(Clone, Debug, PartialEq)]
pub enum Motion {
    /// A child that never moves off its authored placement (a station parked in space, every
    /// walk-scale body).
    Fixed(FramePlacement),
    /// A Keplerian orbit — the closed-form Category-A ephemeris ([`orbital_state`]).
    Kepler(OrbitalElements),
    /// ★ A SATELLITE OF A MOVING PRIMARY (the star system's physics, ruling B137 Q2): a Kepler orbit (`orbit`, about the
    /// primary's centre, in the parent's axes) about a PRIMARY — a sibling under the same parent, named by `about` — that
    /// moves by its OWN motion (`primary`): a moon the star system authors about its planet, a moon of a moon, a body about
    /// any moving thing, to any depth. The closed form is the primary's row and the satellite's ephemeris added, position
    /// and velocity (each body's two-body orbit about its primary's centre; the barycentre's wobble left out — registered).
    Satellite {
        /// The primary the satellite orbits — a sibling under the same parent.
        about: vd_core::pose::RealmId,
        /// The primary's own motion in the parent's frame.
        primary: Arc<Motion>,
        /// The satellite's orbit about the primary's centre.
        orbit: OrbitalElements,
    },
    /// ★ A TURNING BODY (the star system's physics, rulings B136 and B140; [`crate::spin`]): any path — an orbit, a
    /// satellite's chain, a fixed place — with the body's own spin about its pole. The row is the path's; its attitude and
    /// angular velocity are the spin's closed form at the instant. The parent writes it; the body never counts its angle.
    Turning {
        /// Where the body is: its path's own motion.
        path: Arc<Motion>,
        /// How it turns.
        spin: Spin,
    },
    /// Integrator-carried state: an epoch placement advanced ballistically under a constant
    /// acceleration (closed form: `p + v·t + a·t²/2`, `v + a·t` — deterministic, no per-tick
    /// accumulation). The P5/P8 rapier checkpoint rides this arm; today it is the HR4/G-IDENTICAL
    /// proof arm — a thrusting child crosses by the same code as an orbiting one because the row
    /// they write is the same row.
    Integrated {
        /// The epoch placement (position + velocity at `secs == 0`).
        placement: FramePlacement,
        /// Constant parent-frame acceleration (m/s²) — a thruster burn, a uniform field.
        acceleration: DVec3,
    },
}

impl Motion {
    /// THE ONE motion evaluation: this child's placement at `secs` since epoch. Every arm writes the
    /// SAME kind of value; monomorphic, all arms covered in this crate's own tests (HR5).
    #[must_use]
    pub fn state_at(&self, secs: f64) -> FramePlacement {
        match self {
            Motion::Fixed(placement) => *placement,
            Motion::Kepler(elements) => {
                let st = orbital_state(elements, secs);
                FramePlacement::moving(st.position, st.velocity)
            }
            Motion::Satellite { primary, orbit, .. } => {
                // The primary's row with the satellite's own orbit added on its INTEGER anchor — the one in-frame move,
                // as the integrated arm takes it, so a deep chain is never flattened through one float sum.
                let (centre, own) = (primary.state_at(secs), orbital_state(orbit, secs));
                let at = centre.anchor().translated(own.position, Tier::Fine);
                // The primary's CENTRE only: its attitude is its own (a satellite turns by its own spin, if any).
                FramePlacement {
                    origin_cell: at.cell(),
                    origin: at.offset(),
                    velocity: centre.velocity + own.velocity,
                    orientation: DQuat::IDENTITY,
                    angular_velocity: DVec3::ZERO,
                }
            }
            Motion::Turning { path, spin } => FramePlacement {
                orientation: spin.orientation_at(secs),
                angular_velocity: spin.angular_velocity(),
                ..path.state_at(secs)
            },
            Motion::Integrated {
                placement,
                acceleration,
            } => {
                // Route the displacement through the ONE in-frame move (real-scale addendum §A4.8
                // row 8 / H-19): the epoch anchor is a lattice position, and adding an unbounded
                // metre displacement onto its sub-cell residual without re-bucketing would leave
                // the row un-normalized — the P5/P8 rapier-checkpoint arm and the HR4 proof arm
                // both ride this. FINE by fence (no COARSE placement exists — R1).
                let displaced = placement.anchor().translated(
                    placement.velocity * secs + *acceleration * (0.5 * secs * secs),
                    Tier::Fine,
                );
                FramePlacement {
                    origin_cell: displaced.cell(),
                    origin: displaced.offset(),
                    velocity: placement.velocity + *acceleration * secs,
                    ..*placement
                }
            }
        }
    }

    /// The WORST instant, in CLOSED FORM, for the boot fence: how far this child's centre can get
    /// from its parent's origin. `|origin|` for a fixed child; APOAPSIS `a·(1+e)` for a Kepler one;
    /// the CURRENT offset for an integrated one (an integrated child's future is its controller's —
    /// the thruster BUDGET bound lands with P8, and until then a fence over an integrated child is
    /// re-judged from its checkpoint, never promised ahead).
    ///
    /// RE-TIERED at the cell activation (real-scale addendum §A4.8 row 9 / H-16 — the
    /// highest-consequence miss of the candidate designs): the Fixed/Integrated arms used to read
    /// `placement.origin.length()` on the explicit premise "every shipped placement is authored at
    /// cell ZERO, so the f64 origin IS the offset" — a premise the activation deletes. A ring star
    /// is a `Fixed` child of the galaxy far out in the integer half; reading only the residual
    /// would return ≈ 0 here, and this value feeds the SHELL SOLVE (`worst_excursion` →
    /// `containing_shell_r_m`-class fences), which would then pass vacuously. The full metric
    /// length flattens the whole anchor; `tier` is the PARENT frame's (the frame the placement is
    /// expressed in — FINE for every live frame).
    #[must_use]
    pub fn max_excursion_m(&self, tier: vd_core::pose::Tier) -> f64 {
        match self {
            Motion::Fixed(placement) => placement
                .anchor()
                .delta_m(vd_core::pose::LatticePos::ORIGIN, tier)
                .length(),
            Motion::Kepler(elements) => elements.sma * (1.0 + elements.ecc),
            // The primary's worst instant and the satellite's apoapsis, in line: the bound is reached when both are.
            Motion::Satellite { primary, orbit, .. } => {
                primary.max_excursion_m(tier) + orbit.sma * (1.0 + orbit.ecc)
            }
            Motion::Turning { path, .. } => path.max_excursion_m(tier),
            Motion::Integrated { placement, .. } => placement
                .anchor()
                .delta_m(vd_core::pose::LatticePos::ORIGIN, tier)
                .length(),
        }
    }

    /// ★ WHERE THE BODY GOES, its spin set aside (rulings B136 and B140): a turning body's path, any other motion itself
    /// — what a question about the path (its primary, its orbit) reads, so a turning moon is still its planet's satellite.
    #[must_use]
    pub fn path(&self) -> &Motion {
        match self {
            Motion::Turning { path, .. } => path.path(),
            other => other,
        }
    }

    /// ★ THE ORBIT ABOUT THE PARENT'S ORIGIN, when this child has one (a planet's) — what a flight planner aims by;
    /// a satellite's orbit is about its primary and answers `None`, as a fixed or integrated child does.
    #[must_use]
    pub fn kepler_elements(&self) -> Option<OrbitalElements> {
        match self {
            Motion::Kepler(elements) => Some(*elements),
            // A turning body aims by its path's orbit.
            Motion::Turning { path, .. } => path.kepler_elements(),
            Motion::Fixed(_) | Motion::Satellite { .. } | Motion::Integrated { .. } => None,
        }
    }

    /// This child's own closing speed (m/s) — the scalar the AoI band is widened by. vd-core receives
    /// a NUMBER, never a motion: the fifth rival has-orbit test (`orbital_of(..).map_or(0.0, v_peri)`)
    /// collapsed into this one accessor.
    #[must_use]
    pub fn closing_speed_mps(&self) -> f64 {
        match self {
            Motion::Fixed(_) => 0.0,
            Motion::Kepler(elements) => elements.v_peri(),
            // Each speed's own bound, added: the fastest the satellite can move in the parent's frame.
            Motion::Satellite { primary, orbit, .. } => {
                primary.closing_speed_mps() + orbit.v_peri()
            }
            Motion::Turning { path, .. } => path.closing_speed_mps(),
            Motion::Integrated { placement, .. } => placement.velocity.length(),
        }
    }
}

/// Wrap a [`Motion`] into the opaque [`MotionFn`] seam the boot injects into the simulation's
/// placement writer. The closure captures the motion BY VALUE; the sim can run it, never name it.
#[must_use]
pub fn motion_fn(motion: Motion) -> MotionFn {
    MotionFn(Arc::new(move |secs| motion.state_at(secs)))
}

/// The Kepler convenience the boot uses for every seed-generated mover.
#[must_use]
pub fn kepler_motion_fn(elements: OrbitalElements) -> MotionFn {
    motion_fn(Motion::Kepler(elements))
}

/// A whole seed-derived mover roster of MOTIONS (planets and the moons the star system authors, ruling B137 Q2), wrapped
/// for injection — the one conversion the boot makes between "what the generator knows" and "what the simulation may hold".
#[must_use]
pub fn motion_fns<K: Ord>(
    movers: impl IntoIterator<Item = (K, Motion)>,
) -> std::collections::BTreeMap<K, MotionFn> {
    movers.into_iter().map(|(k, m)| (k, motion_fn(m))).collect()
}

/// A whole seed-derived mover roster, wrapped for injection — the one conversion the boot makes
/// between "what the generator knows" (elements) and "what the simulation may hold" (opaque fns).
#[must_use]
pub fn kepler_motion_fns<K: Ord>(
    movers: std::collections::BTreeMap<K, OrbitalElements>,
) -> std::collections::BTreeMap<K, MotionFn> {
    movers
        .into_iter()
        .map(|(k, e)| (k, kepler_motion_fn(e)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;

    fn elements() -> OrbitalElements {
        OrbitalElements {
            sma: 1.2e7,
            ecc: 0.3,
            inclination: 0.5,
            raan: 0.4,
            arg_periapsis: 0.9,
            mean_anomaly_epoch: 0.2,
            central_mass: 5.972e24,
        }
    }

    #[test]
    fn every_arm_writes_the_same_kind_of_row() {
        // The SL4 shape as a measurement: three ways of moving, ONE row type out, and the values are
        // each arm's own closed form — a consumer holding the rows cannot reconstruct which arm ran
        // from their type.
        let fixed = Motion::Fixed(FramePlacement::moving(
            DVec3::new(3.0, 0.0, 0.0),
            DVec3::ZERO,
        ));
        assert_eq!(
            fixed.state_at(0.0),
            fixed.state_at(1.0e6),
            "a fixed child never moves off its authored placement"
        );

        let kepler = Motion::Kepler(elements());
        let st = orbital_state(&elements(), 137.0);
        assert_eq!(
            kepler.state_at(137.0),
            FramePlacement::moving(st.position, st.velocity),
            "a Kepler child's row IS the closed-form ephemeris"
        );

        // A satellite's row is its primary's ephemeris and its own, added — a moon about a moving planet.
        let moon = OrbitalElements {
            sma: 3.0e7,
            ecc: 0.02,
            central_mass: 7.3e22,
            ..elements()
        };
        let satellite = Motion::Satellite {
            about: vd_core::pose::RealmId::Planet(1),
            primary: Arc::new(Motion::Kepler(elements())),
            orbit: moon,
        };
        let (p, m) = (
            orbital_state(&elements(), 137.0),
            orbital_state(&moon, 137.0),
        );
        let metres = |row: FramePlacement| {
            row.anchor()
                .delta_m(vd_core::pose::LatticePos::ORIGIN, Tier::Fine)
        };
        let at = satellite.state_at(137.0);
        assert!(
            (metres(at) - (p.position + m.position)).length() < 1.0e-3,
            "a satellite's row is the two closed forms added"
        );
        assert_eq!(at.velocity, p.velocity + m.velocity);
        // ★ ANY DEPTH: a satellite of that satellite adds its own orbit once more — the primary is a motion, never a
        // fixed kind.
        let tiny = OrbitalElements {
            sma: 4.0e5,
            central_mass: 1.0e20,
            ..moon
        };
        let deeper = Motion::Satellite {
            about: vd_core::pose::RealmId::Planet(2),
            primary: Arc::new(satellite.clone()),
            orbit: tiny,
        };
        let t = orbital_state(&tiny, 137.0);
        let below = deeper.state_at(137.0);
        assert!((metres(below) - (metres(at) + t.position)).length() < 1.0e-3);
        assert_eq!(below.velocity, at.velocity + t.velocity);

        // ★ A TURNING BODY (B140): its path's row with the spin's attitude and rate; a satellite of it reads its CENTRE
        // only, never its attitude.
        let spin = Spin {
            pole: DQuat::from_axis_angle(DVec3::X, 0.96),
            period_s: 259_597.0,
            phase: 0.3,
        };
        let turning = Motion::Turning {
            path: Arc::new(Motion::Kepler(elements())),
            spin,
        };
        let row = turning.state_at(137.0);
        assert_eq!(
            row,
            FramePlacement {
                orientation: spin.orientation_at(137.0),
                angular_velocity: spin.angular_velocity(),
                ..kepler.state_at(137.0)
            }
        );
        assert_ne!(row.orientation, DQuat::IDENTITY);
        let about_turning = Motion::Satellite {
            about: vd_core::pose::RealmId::Planet(1),
            primary: Arc::new(turning.clone()),
            orbit: moon,
        }
        .state_at(137.0);
        assert_eq!(about_turning, satellite.state_at(137.0));
        assert_eq!(about_turning.orientation, DQuat::IDENTITY);
        assert_eq!(about_turning.angular_velocity, DVec3::ZERO);
        assert_eq!(turning.kepler_elements(), Some(elements()));
        assert_eq!(turning.path(), &kepler);
        assert_eq!(satellite.path(), &satellite);
        assert_eq!(
            Motion::Turning {
                path: Arc::new(satellite.clone()),
                spin
            }
            .kepler_elements(),
            None
        );

        let integrated = Motion::Integrated {
            placement: FramePlacement::moving(DVec3::new(1.0, 0.0, 0.0), DVec3::new(0.0, 2.0, 0.0)),
            acceleration: DVec3::new(0.0, 0.0, 4.0),
        };
        let at = integrated.state_at(3.0);
        // p + v·t + a·t²/2 and v + a·t, exactly — the row NORMALIZED (the anchor carries the value).
        assert_eq!(
            at.anchor()
                .delta_m(vd_core::pose::LatticePos::ORIGIN, Tier::Fine),
            DVec3::new(1.0, 6.0, 18.0)
        );
        assert_eq!(at.origin, DVec3::ZERO);
        assert_eq!(at.velocity, DVec3::new(0.0, 2.0, 12.0));
        assert_eq!(at.orientation, DQuat::IDENTITY);
    }

    #[test]
    fn the_worst_instant_is_closed_form_per_arm() {
        assert_eq!(
            Motion::Fixed(FramePlacement::moving(
                DVec3::new(3.0, 4.0, 0.0),
                DVec3::ZERO
            ))
            .max_excursion_m(Tier::Fine),
            5.0
        );
        assert_eq!(
            Motion::Kepler(elements()).max_excursion_m(Tier::Fine),
            1.2e7 * 1.3,
            "a Kepler child's worst instant is its apoapsis"
        );
        let moon = OrbitalElements {
            sma: 2.0e6,
            ecc: 0.5,
            ..elements()
        };
        assert_eq!(
            Motion::Satellite {
                about: vd_core::pose::RealmId::Planet(1),
                primary: Arc::new(Motion::Kepler(elements())),
                orbit: moon
            }
            .max_excursion_m(Tier::Fine),
            1.2e7 * 1.3 + 2.0e6 * 1.5,
            "a satellite's worst instant is both apoapses in line"
        );
        assert_eq!(
            Motion::Integrated {
                placement: FramePlacement::moving(DVec3::new(0.0, 3.0, 4.0), DVec3::X),
                acceleration: DVec3::ZERO,
            }
            .max_excursion_m(Tier::Fine),
            5.0
        );
        // A turning body's worst instant is its path's.
        assert_eq!(
            Motion::Turning {
                path: Arc::new(Motion::Kepler(elements())),
                spin: Spin {
                    pole: DQuat::IDENTITY,
                    period_s: 1.0,
                    phase: 0.0
                }
            }
            .max_excursion_m(Tier::Fine),
            1.2e7 * 1.3
        );
        // H-16 DRIVEN: a fixed child whose anchor rides the INTEGER half (a ring star's shape) —
        // the residual is zero, and the excursion is still the full flattened magnitude, not ≈ 0.
        let far = FramePlacement::moving(DVec3::new(976_562_500.0, 0.0, 0.0), DVec3::ZERO);
        assert_eq!(far.origin, DVec3::ZERO, "the magnitude rides the anchor");
        assert_eq!(
            Motion::Fixed(far).max_excursion_m(Tier::Fine),
            976_562_500.0
        );
    }

    #[test]
    fn the_closing_speed_is_a_scalar_per_arm() {
        assert_eq!(
            Motion::Fixed(FramePlacement::identity()).closing_speed_mps(),
            0.0
        );
        assert_eq!(
            Motion::Kepler(elements()).closing_speed_mps(),
            elements().v_peri()
        );
        let moon = OrbitalElements {
            sma: 2.0e6,
            ..elements()
        };
        assert_eq!(
            Motion::Satellite {
                about: vd_core::pose::RealmId::Planet(1),
                primary: Arc::new(Motion::Kepler(elements())),
                orbit: moon
            }
            .closing_speed_mps(),
            elements().v_peri() + moon.v_peri()
        );
        assert_eq!(
            Motion::Integrated {
                placement: FramePlacement::moving(DVec3::ZERO, DVec3::new(3.0, 4.0, 0.0)),
                acceleration: DVec3::ZERO,
            }
            .closing_speed_mps(),
            5.0
        );
        // A turning body closes at its path's speed (its spin moves no centre).
        assert_eq!(
            Motion::Turning {
                path: Arc::new(Motion::Kepler(elements())),
                spin: Spin {
                    pole: DQuat::IDENTITY,
                    period_s: 1.0,
                    phase: 0.0
                }
            }
            .closing_speed_mps(),
            elements().v_peri()
        );
    }

    #[test]
    fn a_roster_wraps_every_mover_into_the_motion_made_opaque() {
        // The MAP form (`kepler_motion_fns`) — covered IN THIS CRATE, at the production `RealmId`
        // instantiation (HR5 discipline (b): llvm counts a generic's regions per monomorphization
        // per test binary, and every other instantiation site rides vd-sim's DEV-ONLY edge, which
        // the planned writer-in-node rework (D-PLACE-4) deletes — without an in-crate test this fn
        // would silently VANISH from the 100% gate rather than fail it; batch review).
        use vd_core::pose::RealmId;
        let movers = std::collections::BTreeMap::from([
            (RealmId::Planet(7), elements()),
            (RealmId::Planet(8), elements()),
        ]);
        let fns = kepler_motion_fns(movers);
        assert_eq!(fns.len(), 2, "one opaque fn per mover, keyed identically");
        for f in fns.values() {
            assert_eq!((f.0)(42.0), Motion::Kepler(elements()).state_at(42.0));
        }
    }

    #[test]
    fn a_motion_fn_is_the_motion_made_opaque() {
        // The seam: the closure's answers are the motion's answers, bit for bit — and its type names
        // nothing (the simulation can run it, never ask what it is).
        let m = Motion::Kepler(elements());
        let f = motion_fn(m.clone());
        for secs in [0.0, 1.0, 999.5] {
            assert_eq!((f.0)(secs), m.state_at(secs));
        }
        let k = kepler_motion_fn(elements());
        assert_eq!((k.0)(42.0), Motion::Kepler(elements()).state_at(42.0));
    }
}
