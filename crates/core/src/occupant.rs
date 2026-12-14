//! ★ WHAT A WALKING OCCUPANT IS (rulings B143–B145, PH5, PH26–PH30; the physics track's S1.6, the step 1 plan's §3.24
//! and §3.27).
//!
//! An occupant states what it IS as records of facts: its body (the legs, its jump, how far its eye stands over its feet,
//! the width of its footprint) and the suit it wears ([`Suit`]: a rated push, as a hull states its rating, with its
//! switch and its software). The records cross with the occupant unchanged (B144); only the realm's physics differs from
//! realm to realm. A realm reads the records; it never sets them.
//!
//! The records below are the LOGIN records: what every shard gives a new player today (B145: "one EVA suit with today's
//! figures"). A suit kind table and the character's own records are the characters' track (B146); S1.9 carries the
//! records across a crossing.
//!
//! **Example.** A player logs in on the home planet's plain. The planet's shard gives the player the human body and the
//! EVA suit, its switch off because the player stands on the ground. The player walks at 1.4 m/s on the legs and jumps.
//! The player presses `X`: the suit's switch turns on, and the suit flies the player at 15 m/s. The player flies out into
//! the star system: the star system reads the same records, and only its physics (no ground, a different pull) differs.

use crate::law::{self, Actuator};
use glam::DVec3;

/// ★ THE BODY RECORD: the legs, the jump and the shape the ground reads under the occupant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyRecord {
    /// The legs' rating: the hardest start, the walk (a full stick) and the run (a full stick with the boost).
    pub legs: Actuator,
    /// ★ The take-off speed of the body's standing jump, m/s (PH26 item 4; the step 1 plan's §3.27 item 5).
    pub jump_mps: f64,
    /// How far the eye (the occupant's origin) stands over its feet, metres.
    pub reach_m: f64,
    /// Half the width of the footprint the ground is read under, metres.
    pub half_width_m: f64,
}

/// The human body (B145): a 3 m/s² start, a 1.4 m/s walk and a 6 m/s run; the eye 1.8 m over the feet (the moving-eye
/// gate's eye height); a footprint 0.6 m wide. ★ The jump (§3.27 item 5) is a NAMED EARTH CALIBRATION: Yingling et al.
/// 2018 (PeerJ 6:e4669) measured the countermovement jump of 135 healthy adults aged 18–39 by flight time, 43.05 cm mean
/// (a reliability study, not a norm); the take-off speed `√(2·g₀·h)` with g₀ 9.80665 m/s² is 2.906 m/s.
pub const HUMAN_BODY: BodyRecord = BodyRecord {
    legs: Actuator {
        push_mps2: 3.0,
        cruise_mps: 1.4,
        top_mps: 6.0,
    },
    jump_mps: 2.906,
    reach_m: 1.8,
    half_width_m: 0.3,
};

/// The login EVA suit's rating (B145: today's figures): a 50 m/s² push, a 15 m/s cruise and a 500 m/s boost.
pub const EVA_SUIT: Actuator = Actuator {
    push_mps2: 50.0,
    cruise_mps: 15.0,
    top_mps: 500.0,
};

/// ★ THE SUIT (rulings PH26–PH28; the track's decisions under PH30, the step 1 plan's §3.27 items 1, 2 and 7): what a
/// worn suit IS (its rating), its state (its switch) and its software (when it pushes, how it pushes, its switch turned
/// over). The behaviour belongs to the suit, never to the walker's step or to a shard: suits differ, and a player may
/// wear none.
///
/// - **THE SWITCH** is the suit's engagement (PH28). OFF, the suit does nothing. ON, it holds the walker's level at once:
///   it pushes where the walker stands on no floor, or where the stick asks up.
/// - **AT ITS FIRST STEP** (a login, or an arrival that takes the login records) the software sets the switch from the
///   walker's contact: ON where it stands on no floor, OFF where it stands on its floor (the track's decision under PH30).
/// - **ITS PUSH** holds the pull first and spends the rest of its rating toward the stick's velocity
///   ([`law::suit_push`]).
///
/// **Example.** A player is born 100 m over the home planet's plain: at its first step the suit finds no floor and turns
/// its switch on, so it holds the player still. The player lands with `Ctrl`, and on the floor the suit stops pushing;
/// the switch stays on until the player presses `X`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Suit {
    /// The suit's rating: its hardest push, its cruise and its boost.
    pub rating: Actuator,
    /// ★ The switch: `None` until the suit's first step sets it from the contact; then on (`Some(true)`) or off.
    pub engaged: Option<bool>,
}

impl Suit {
    /// A suit just put on: its rating, its switch not set yet.
    #[must_use]
    pub const fn worn(rating: Actuator) -> Suit {
        Suit {
            rating,
            engaged: None,
        }
    }

    /// ★ WHETHER THE SUIT PUSHES THIS STEP: its switch is on, and the walker stands on no floor or its stick asks up. At
    /// the suit's first step this sets the switch from the contact (on where the walker stands on no floor).
    pub fn pushes(&mut self, on_floor: bool, asks_up: bool) -> bool {
        *self.engaged.get_or_insert(!on_floor) & (asks_up | !on_floor)
    }

    /// ★ THE SUIT'S PUSH: the pull held first, the rest of the rating toward the stick's velocity (`stick` a direction no
    /// longer than one in the realm's axes; the boost asks the top speed).
    #[must_use]
    pub fn push(&self, stick: DVec3, boost: bool, vel: DVec3, other: DVec3, dt_s: f64) -> DVec3 {
        law::suit_push(
            self.rating.target(stick, boost),
            vel,
            other,
            self.rating.push_mps2,
            dt_s,
        )
    }

    /// ★ THE SUIT'S HOLD DURING A HAND-OVER (the physics track's S1.9 part 1, the hold rule; the step 1 plan's §3.29
    /// item 2): the software pushes toward the walker's own velocity, so it holds the pull only, within its rating, and the
    /// speed stays.
    ///
    /// **Example.** A player cruises at 15 m/s over the home planet's plain and crosses into another realm. While the two
    /// shards hand the player over, the suit holds the 9.8 m/s² of the pull and the player cruises on at 15 m/s.
    #[must_use]
    pub fn hold(&self, vel: DVec3, other: DVec3, dt_s: f64) -> DVec3 {
        law::suit_push(vel, vel, other, self.rating.push_mps2, dt_s)
    }

    /// ★ THE SWITCH TURNED OVER (one press of the switch). A switch not set yet stays not set: a press before the suit's
    /// first step is dropped.
    pub fn turn_over(&mut self) {
        self.engaged = self.engaged.map(|on| !on);
    }
}

#[cfg(test)]
mod tests {
    use super::{EVA_SUIT, HUMAN_BODY, Suit};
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

    /// The jump's figure is the flight-time rise of Yingling et al. 2018 (43.05 cm) by `√(2·g₀·h)`, within 1 mm/s.
    #[test]
    fn the_human_jump_is_the_measured_rise_by_the_take_off_law() {
        let take_off = (2.0 * 9.806_65 * 0.4305_f64).sqrt();
        assert!((HUMAN_BODY.jump_mps - take_off).abs() < 1.0e-3);
    }

    /// The switch: set at the first step from the contact, kept after it, turned over by a press; a press before the
    /// first step is dropped.
    #[test]
    fn the_suits_switch_is_set_by_its_first_contact_and_turned_over_by_a_press() {
        // Born on the floor: off; it never pushes, not even on an up stick (the legs jump).
        let mut ground = Suit::worn(EVA_SUIT);
        ground.turn_over();
        assert_eq!(ground.engaged, None, "a press before the first step");
        assert!(!ground.pushes(true, true));
        assert_eq!(ground.engaged, Some(false));
        assert!(!ground.pushes(false, false), "off: no push in the air");
        // Turned on: on the floor only an up stick pushes; in the air it always pushes.
        ground.turn_over();
        assert_eq!(ground.engaged, Some(true));
        assert!(!ground.pushes(true, false));
        assert!(ground.pushes(true, true));
        assert!(ground.pushes(false, false));
        // Born in the air: on.
        let mut air = Suit::worn(EVA_SUIT);
        assert!(air.pushes(false, false));
        assert_eq!(air.engaged, Some(true));
    }

    /// The push is the law's suit push on the record's rating.
    #[test]
    fn the_suits_push_is_the_laws_hold_first_on_its_rating() {
        let suit = Suit::worn(EVA_SUIT);
        let g = DVec3::new(0.0, 0.0, -9.8);
        assert_eq!(
            suit.push(DVec3::X, true, DVec3::ZERO, g, 0.02),
            crate::law::suit_push(DVec3::X * 500.0, DVec3::ZERO, g, 50.0, 0.02)
        );
    }

    /// ★ The hold (S1.9 part 1, §3.29 item 2): the pull held, the speed kept; within the rating; nought in the vacuum.
    #[test]
    fn the_suits_hold_keeps_the_speed_and_holds_the_pull_within_its_rating() {
        let suit = Suit::worn(EVA_SUIT);
        let vel = DVec3::new(15.0, 0.0, -0.5);
        let g = DVec3::new(0.0, 0.0, -9.8);
        assert_eq!(
            suit.hold(vel, g, 0.02),
            -g,
            "the pull held, no change of speed"
        );
        assert_eq!(suit.hold(vel, DVec3::ZERO, 0.02), DVec3::ZERO, "the vacuum");
        let heavy = DVec3::new(0.0, 0.0, -80.0);
        assert_eq!(
            suit.hold(vel, heavy, 0.02),
            DVec3::new(0.0, 0.0, 50.0),
            "a pull past the rating: the rating"
        );
    }
}
