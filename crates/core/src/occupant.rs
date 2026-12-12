//! ★ WHAT A WALKING OCCUPANT IS (rulings B143–B145, PH5; the physics track's S1.6, the step 1 plan's §3.24).
//!
//! An occupant states what it IS as records of facts: its body (the legs, how far its eye stands over its feet, the
//! width of its footprint) and the suit it wears (a rated push, as a hull states its rating). The records cross with the
//! occupant unchanged (B144); only the realm's physics differs from realm to realm. A realm reads the records; it never
//! sets them.
//!
//! The two records below are the LOGIN records: what every shard gives a new player today (B145: "one EVA suit with
//! today's figures"). A suit kind table and the character's own records are the characters' track (B146); S1.9 carries
//! the records across a crossing.
//!
//! **Example.** A player logs in on the home planet's plain. The planet's shard gives the player the human body and the
//! EVA suit. The player walks at 1.4 m/s on the legs, then fires the suit and flies at 15 m/s. The player flies out into
//! the star system: the star system reads the same two records, and only its physics (no ground, a different pull)
//! differs.

use crate::law::Actuator;

/// ★ THE BODY RECORD: the legs and the shape the ground reads under the occupant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyRecord {
    /// The legs' rating: the hardest start, the walk (a full stick) and the run (a full stick with the boost).
    pub legs: Actuator,
    /// How far the eye (the occupant's origin) stands over its feet, metres.
    pub reach_m: f64,
    /// Half the width of the footprint the ground is read under, metres.
    pub half_width_m: f64,
}

/// The human body (B145): a 3 m/s² start, a 1.4 m/s walk and a 6 m/s run; the eye 1.8 m over the feet (the moving-eye
/// gate's eye height); a footprint 0.6 m wide.
pub const HUMAN_BODY: BodyRecord = BodyRecord {
    legs: Actuator {
        push_mps2: 3.0,
        cruise_mps: 1.4,
        top_mps: 6.0,
    },
    reach_m: 1.8,
    half_width_m: 0.3,
};

/// The login EVA suit (B145: today's figures): a 50 m/s² push, a 15 m/s cruise and a 500 m/s boost.
pub const EVA_SUIT: Actuator = Actuator {
    push_mps2: 50.0,
    cruise_mps: 15.0,
    top_mps: 500.0,
};

#[cfg(test)]
mod tests {
    use super::{EVA_SUIT, HUMAN_BODY};
    use glam::DVec3;

    #[test]
    fn the_login_records_state_the_rulings_figures() {
        assert_eq!(
            HUMAN_BODY.legs.target(DVec3::X, false),
            DVec3::new(1.4, 0.0, 0.0)
        );
        assert_eq!(
            HUMAN_BODY.legs.target(DVec3::X, true),
            DVec3::new(6.0, 0.0, 0.0)
        );
        assert_eq!(HUMAN_BODY.legs.push_mps2, 3.0);
        assert_eq!(EVA_SUIT.target(DVec3::Y, false), DVec3::new(0.0, 15.0, 0.0));
        assert_eq!(EVA_SUIT.target(DVec3::Y, true), DVec3::new(0.0, 500.0, 0.0));
        assert_eq!(EVA_SUIT.push_mps2, 50.0);
        assert_eq!(HUMAN_BODY.reach_m, 1.8);
        assert_eq!(HUMAN_BODY.half_width_m, 0.3);
    }
}
