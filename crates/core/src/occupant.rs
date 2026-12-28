//! ★ WHAT A WALKING OCCUPANT IS (rulings B143–B145, PH5, PH26–PH30, PH32; the physics track's S1.6 and S1.9, the step 1
//! plan's §3.24, §3.27 and §3.31).
//!
//! An occupant states what it IS as records of facts: its body (the legs, its jump, how far its eye stands over its feet,
//! the width of its footprint) and the suit it wears ([`Suit`]: a rated push, as a hull states its rating, with its
//! switch and its software). The records belong to the occupant. They cross with the occupant unchanged ([`Records`],
//! B144); only the realm's physics differs from realm to realm. A realm reads the records; it never sets them, and a shard
//! never gives an occupant a suit (PH32).
//!
//! [`HUMAN_BODY`] and [`EVA_SUIT`] are the figures of B145's interim login ("one EVA suit with today's figures"): until the
//! characters' own records come (the player's items, B146), a new player starts with the human body and the EVA suit. A
//! suit kind table is the characters' track.
//!
//! **Example.** A player logs in on the home planet's plain with the human body and the EVA suit, its switch off because
//! the player stands on the ground. The player walks at 1.4 m/s on the legs and jumps. The player presses `X`: the suit's
//! switch turns on, and the suit flies the player at 15 m/s. The player flies out into the star system: the star system's
//! shard reads the same records from the crossing, and only its physics (no ground, a different pull) differs.

use crate::EntityId;
use crate::entity_kind::EntityKind;
use crate::law::{self, Actuation, Actuator};
use crate::tlv::{TlvError, TlvReader, TlvWriter};
use glam::DVec3;
use serde::{Deserialize, Serialize};

/// ★ THE BODY RECORD: the legs, the jump and the shape the ground reads under the occupant.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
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
/// - **AT ITS FIRST STEP** after it is put on (a new player's login; a suit that crosses keeps its switch) the software
///   sets the switch from the walker's contact: ON where it stands on no floor, OFF where it stands on its floor (the
///   track's decision under PH30).
/// - **ITS PUSH** holds the pull first and spends the rest of its rating toward the stick's velocity
///   ([`law::suit_push`]).
///
/// **Example.** A player is born 100 m over the home planet's plain: at its first step the suit finds no floor and turns
/// its switch on, so it holds the player still. The player lands with `Ctrl`, and on the floor the suit stops pushing;
/// the switch stays on until the player presses `X`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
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
    /// the suit's first step this sets the switch from the contact (on where the walker stands on no floor), and
    /// `pressed` turns it over once more: a press that the wearer made before this first step (S1.9 part 3, PH30's rider
    /// (i); the step 1 plan's §3.52). The push follows the switch so set.
    ///
    /// **Example.** A player logs in 10 m over the home planet's plain and presses `X` before the suit's first step. The
    /// contact sets the switch on, the press turns it off, and the suit does not push: the player falls.
    pub fn pushes(&mut self, on_floor: bool, asks_up: bool, pressed: bool) -> bool {
        *self.engaged.get_or_insert((!on_floor) ^ pressed) & (asks_up | !on_floor)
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

    /// ★ THE SUIT'S HOLD DURING A HAND-OVER (the physics track's S1.9, the hold rule; the step 1 plan's §3.29 item 2 and
    /// §3.31 item 3): the software pushes toward `target`, the walker's own velocity turned with the realm's level (in a
    /// realm with no pull, the velocity itself). So it holds the pull first, within its rating, and the speed stays at its
    /// angle to the level. `other` is what it holds the walker against: the pull, and the turn of the walker's frame, but
    /// for a walker at the edge of a realm that turns, which flies straight on beside it (F8-16a; the step 1 plan's §3.124
    /// item 2).
    ///
    /// **Example.** A player cruises at 15 m/s over the home planet's plain and crosses into another realm. While the two
    /// shards hand the player over, the suit holds the 9.8 m/s² of the pull, turns the velocity with the level as the
    /// stick's target turns, and the player cruises on at 15 m/s.
    #[must_use]
    pub fn hold(&self, target: DVec3, vel: DVec3, other: DVec3, dt_s: f64) -> DVec3 {
        law::suit_push(target, vel, other, self.rating.push_mps2, dt_s)
    }

    /// ★ THE SWITCH TURNED OVER (one press of the switch). A switch not set yet stays not set: a press before the suit's
    /// first step is dropped.
    pub fn turn_over(&mut self) {
        self.engaged = self.engaged.map(|on| !on);
    }
}

/// The records' tags in their kind's blob (the step 1 plan's §3.31 item 4): the body, the suit and the switch key's
/// parity, each required.
const TAG_BODY: u16 = 1;
const TAG_SUIT: u16 = 2;
const TAG_SWITCH_SEEN: u16 = 3;
/// The highest tag this binary knows: a blob that requires a higher one is refused (the reader's version floor).
const RECORDS_MAX_TAG: u16 = TAG_SWITCH_SEEN;

/// ★ THE OCCUPANT'S RECORDS AT A CROSSING (PH32; the physics track's S1.9 part 2, the step 1 plan's §3.31 item 4): its
/// body, the suit it wears with the suit's switch, and the parity of the switch key that its input read last. The source
/// ships them in its flush, in the TLV form of the entity's kind; the destination reads them with the pose. A crossing
/// whose records the destination cannot read is refused (HR2: never a default).
///
/// **Example.** A player stands on a hull's deck in the home planet's air with the suit on and its switch off, and walks
/// off the edge. The hull's shard ships these records with the pose. The planet's shard reads the suit with its switch
/// off, and the player falls on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Records {
    /// The body: the legs, the jump and the shape the ground reads.
    pub body: BodyRecord,
    /// The suit the occupant wears, with its switch; `None` where it wears none.
    pub suit: Option<Suit>,
    /// The parity of the suit's switch key that the occupant's input read last (`None` before its first input). It
    /// crosses, so a press of `X` during a crossing is applied once (P2's input conservation).
    pub switch_seen: Option<bool>,
}

/// ★ WHY A DESTINATION REFUSES AN OCCUPANT'S RECORDS (the step 1 plan's §3.31 item 4). Each refuses the whole crossing:
/// the walker is not adopted, and nothing takes a default in place of a record.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RecordsRefused {
    /// The entity's id names no kind, so no schema and no cap read its records.
    #[error("the entity's kind tag {0} names no kind")]
    NoKind(u8),
    /// The blob is longer than its kind's cap.
    #[error("the records are {len} bytes, over their kind's cap of {cap} bytes")]
    TooLong { len: usize, cap: u16 },
    /// The blob does not parse under its kind's schema, or a record is missing or does not decode.
    #[error("the records do not read: {0}")]
    Blob(#[from] TlvError),
    /// The blob requires a tag that this binary does not know (the reader's version floor).
    #[error("the records require a tag over {known}, the highest this binary knows")]
    Floor { known: u16 },
    /// A figure is not a finite number of at least nought.
    #[error("a figure of the records is not a finite number of at least nought")]
    Figure,
}

impl Records {
    /// ★ THE RECORDS' BLOB: the TLV form of the entity's kind (its schema), the three records required. An entity whose
    /// id names no kind ships an empty blob, which every destination refuses.
    ///
    /// **Example.** A player with the EVA suit, its switch on, ships 104 bytes; a player with no suit ships 78 bytes.
    #[must_use]
    pub fn blob(&self, entity: EntityId) -> Vec<u8> {
        EntityKind::from_tag(entity.kind_tag()).map_or_else(
            |_| Vec::new(),
            |kind| {
                TlvWriter::new(kind.def().blob_schema)
                    .required(TAG_BODY, &self.body)
                    .expect("a fresh writer holds no duplicate tag and a body is 48 bytes")
                    .required(TAG_SUIT, &self.suit)
                    .expect("a distinct tag, and a suit is at most 27 bytes")
                    .required(TAG_SWITCH_SEEN, &self.switch_seen)
                    .expect("a distinct tag, and a parity is at most 2 bytes")
                    .finish()
            },
        )
    }

    /// ★ THE RECORDS READ FROM THEIR BLOB, or the reason the destination refuses them ([`RecordsRefused`]): the kind of
    /// the entity's id gives the schema and the cap; the blob must parse, require no tag this binary does not know, hold
    /// the three records, and state every figure as a finite number of at least nought. A tag this binary does not know
    /// and does not require is skipped (the TLV form's forward skip).
    ///
    /// **Example.** The planet's shard reads a player's 104 bytes from the crossing and gets the human body and the EVA
    /// suit with its switch off. A blob that states a NaN in the legs' push is refused, and the player is not adopted.
    pub fn from_blob(entity: EntityId, blob: &[u8]) -> Result<Records, RecordsRefused> {
        let def = EntityKind::from_tag(entity.kind_tag())
            .map_err(|_| RecordsRefused::NoKind(entity.kind_tag()))?
            .def();
        if blob.len() > usize::from(def.max_state_bytes) {
            return Err(RecordsRefused::TooLong {
                len: blob.len(),
                cap: def.max_state_bytes,
            });
        }
        let reader = TlvReader::parse(def.blob_schema, blob)?;
        if !reader.floor_ok(RECORDS_MAX_TAG) {
            return Err(RecordsRefused::Floor {
                known: RECORDS_MAX_TAG,
            });
        }
        let records = Records {
            body: reader.required(TAG_BODY)?,
            suit: reader.required(TAG_SUIT)?,
            switch_seen: reader.required(TAG_SWITCH_SEEN)?,
        };
        if records.figures_hold() {
            Ok(records)
        } else {
            Err(RecordsRefused::Figure)
        }
    }

    /// Every figure of the records is a finite number of at least nought.
    fn figures_hold(&self) -> bool {
        let suit = self.suit.map_or([0.0; 3], |suit| figures(&suit.rating));
        figures(&self.body.legs)
            .into_iter()
            .chain([
                self.body.jump_mps,
                self.body.reach_m,
                self.body.half_width_m,
            ])
            .chain(suit)
            .all(|figure| (0.0..f64::INFINITY).contains(&figure))
    }

    /// ★ WHAT THE OCCUPANT'S OWN PUSH CAN DO (the physics track's S1.9 part 3; the step 1 plan's §3.48 item 1): the larger
    /// push and the larger top speed of its legs and its suit, and its body's jump. The suit counts with its switch on or
    /// off (one press turns it on inside a window).
    ///
    /// **Example.** A player with the human body and the EVA suit: 50 m/s², 500 m/s and 2.906 m/s. With no suit: 3 m/s²,
    /// 6 m/s and 2.906 m/s.
    #[must_use]
    pub fn actuation(&self) -> Actuation {
        let legs = self.body.legs;
        let (push_mps2, top_mps) = self.suit.map_or((legs.push_mps2, legs.top_mps), |suit| {
            (
                legs.push_mps2.max(suit.rating.push_mps2),
                legs.top_mps.max(suit.rating.top_mps),
            )
        });
        Actuation {
            push_mps2,
            top_mps,
            kick_mps: self.body.jump_mps,
        }
    }
}

/// An actuator's three figures: its push, its cruise and its top speed.
fn figures(rating: &Actuator) -> [f64; 3] {
    [rating.push_mps2, rating.cruise_mps, rating.top_mps]
}

#[cfg(test)]
mod tests {
    use super::{
        EVA_SUIT, HUMAN_BODY, RECORDS_MAX_TAG, Records, RecordsRefused, Suit, TAG_BODY, TAG_SUIT,
        TAG_SWITCH_SEEN,
    };
    use crate::EntityId;
    use crate::entity_kind::{EntityKind, SchemaId};
    use crate::tlv::{TlvError, TlvWriter};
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
        assert!(!ground.pushes(true, true, false));
        assert_eq!(ground.engaged, Some(false));
        assert!(
            !ground.pushes(false, false, false),
            "off: no push in the air"
        );
        // Turned on: on the floor only an up stick pushes; in the air it always pushes.
        ground.turn_over();
        assert_eq!(ground.engaged, Some(true));
        assert!(!ground.pushes(true, false, false));
        assert!(ground.pushes(true, true, false));
        assert!(ground.pushes(false, false, false));
        // Born in the air: on.
        let mut air = Suit::worn(EVA_SUIT);
        assert!(air.pushes(false, false, false));
        assert_eq!(air.engaged, Some(true));
    }

    /// ★ G-SWITCH-EARLY (c) (S1.9 part 3, PH30's rider (i); the step 1 plan's §3.52 gate 3, written before the run): a
    /// press kept from before the suit's first step turns the switch the contact sets. In the air the switch is set off
    /// and the suit gives no push; on the floor it is set on. Exact. A set switch ignores the argument.
    #[test]
    fn g_switch_early_c_a_press_before_the_first_step_turns_the_switch_the_contact_sets() {
        let mut air = Suit::worn(EVA_SUIT);
        assert_eq!(
            (air.pushes(false, false, true), air.engaged),
            (false, Some(false)),
            "born in the air with one press: off, no push"
        );
        let mut floor = Suit::worn(EVA_SUIT);
        assert_eq!(
            (floor.pushes(true, false, true), floor.engaged),
            (false, Some(true)),
            "born on the floor with one press: on; on the floor with no up stick it does not push"
        );
        assert_eq!(
            (air.pushes(false, false, true), air.engaged),
            (false, Some(false)),
            "a set switch ignores the argument"
        );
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

    /// ★ The hold (S1.9, §3.29 item 2 and §3.31 item 3): toward the velocity itself, the pull held and the speed kept;
    /// within the rating; nought in the vacuum. Toward a turned target, the law's suit push toward it. (CORRECTED at
    /// §3.31: the target is an argument.)
    #[test]
    fn the_suits_hold_keeps_the_speed_and_holds_the_pull_within_its_rating() {
        let suit = Suit::worn(EVA_SUIT);
        let vel = DVec3::new(15.0, 0.0, -0.5);
        let g = DVec3::new(0.0, 0.0, -9.8);
        assert_eq!(
            suit.hold(vel, vel, g, 0.02),
            -g,
            "the pull held, no change of speed"
        );
        assert_eq!(
            suit.hold(vel, vel, DVec3::ZERO, 0.02),
            DVec3::ZERO,
            "the vacuum"
        );
        let heavy = DVec3::new(0.0, 0.0, -80.0);
        assert_eq!(
            suit.hold(vel, vel, heavy, 0.02),
            DVec3::new(0.0, 0.0, 50.0),
            "a pull past the rating: the rating"
        );
        let turned = DVec3::new(15.0, 0.0, -0.5 - 7.0e-7);
        assert_eq!(
            suit.hold(turned, vel, g, 0.02),
            crate::law::suit_push(turned, vel, g, 50.0, 0.02)
        );
    }

    /// The login records (B145's interim), with the switch set by the first step and the parity read.
    fn login_records(engaged: Option<bool>, switch_seen: Option<bool>) -> Records {
        Records {
            body: HUMAN_BODY,
            suit: Some(Suit {
                rating: EVA_SUIT,
                engaged,
            }),
            switch_seen,
        }
    }

    /// A player's id (the kind tag 0) and an id whose tag names no kind (99).
    const PLAYER: EntityId = EntityId(0xBEEF);
    const NO_KIND: EntityId = EntityId(99u128 << 120);

    /// ★ G-RECORDS (§3.31 gate 6), the codec: each record reads back equal, at the sizes of the plan's forecast (104 and
    /// 78 bytes; the others by the same count), each under the player kind's cap; the blob uses the kind's schema.
    #[test]
    fn the_records_read_back_equal_at_their_forecast_sizes() {
        let no_suit = Records {
            body: HUMAN_BODY,
            suit: None,
            switch_seen: Some(false),
        };
        for (records, size) in [
            (login_records(Some(true), Some(true)), 104),
            (login_records(Some(false), Some(false)), 104),
            (login_records(None, Some(true)), 103),
            (login_records(None, None), 102),
            (no_suit, 78),
        ] {
            let blob = records.blob(PLAYER);
            assert_eq!(blob.len(), size, "{records:?}");
            assert_eq!(Records::from_blob(PLAYER, &blob), Ok(records));
        }
        // A ship's id writes its own kind's schema, and reads back under it.
        let ship = EntityId::pack(EntityKind::Ship, 1, 2, 3);
        let records = login_records(Some(false), None);
        assert_eq!(Records::from_blob(ship, &records.blob(ship)), Ok(records));
        assert_eq!(
            Records::from_blob(PLAYER, &records.blob(ship)),
            Err(RecordsRefused::Blob(TlvError::SchemaMismatch {
                expected: SchemaId(1),
                got: SchemaId(2),
            }))
        );
    }

    /// A writer under the player's schema with the records' three fields, less the one tagged `missing`.
    fn writer_without(records: &Records, missing: u16) -> TlvWriter {
        let mut writer = TlvWriter::new(SchemaId(1));
        if missing != TAG_BODY {
            writer = writer.required(TAG_BODY, &records.body).expect("a body");
        }
        if missing != TAG_SUIT {
            writer = writer.required(TAG_SUIT, &records.suit).expect("a suit");
        }
        if missing != TAG_SWITCH_SEEN {
            writer = writer
                .required(TAG_SWITCH_SEEN, &records.switch_seen)
                .expect("a parity");
        }
        writer
    }

    /// ★ G-RECORDS (§3.31 gate 6), every refusal: no kind; over the cap; an empty blob; the ship's schema; each record
    /// missing; a required tag over the known ones; a figure not finite or under nought. The controls: an unknown
    /// optional tag under the cap is skipped; the blob of an id of no kind is empty.
    #[test]
    fn the_destination_refuses_every_record_it_cannot_read() {
        let good = login_records(Some(false), Some(true));
        assert_eq!(good.blob(NO_KIND), Vec::<u8>::new());
        assert_eq!(
            Records::from_blob(NO_KIND, &good.blob(PLAYER)),
            Err(RecordsRefused::NoKind(99))
        );
        assert_eq!(
            Records::from_blob(PLAYER, &[]),
            Err(RecordsRefused::Blob(TlvError::Truncated(0)))
        );
        for missing in [TAG_BODY, TAG_SUIT, TAG_SWITCH_SEEN] {
            assert_eq!(
                Records::from_blob(PLAYER, &writer_without(&good, missing).finish()),
                Err(RecordsRefused::Blob(TlvError::MissingRequiredTag(missing))),
                "missing {missing}"
            );
        }
        let floor = writer_without(&good, 0)
            .required(RECORDS_MAX_TAG + 1, &0u8)
            .expect("a new tag")
            .finish();
        assert_eq!(
            Records::from_blob(PLAYER, &floor),
            Err(RecordsRefused::Floor { known: 3 })
        );
        // An unknown OPTIONAL tag is skipped; one byte over the cap is refused before the parse.
        let cap = usize::from(EntityKind::Player.def().max_state_bytes);
        let base = good.blob(PLAYER).len();
        // The filler's field: 6 bytes of prelude and a postcard byte string (a 2-byte length under 16 384).
        let fill = |total: usize| {
            writer_without(&good, 0)
                .optional(9, &vec![0u8; total - base - 6 - 2])
                .expect("an optional tag")
                .finish()
        };
        assert_eq!(fill(cap).len(), cap);
        assert_eq!(Records::from_blob(PLAYER, &fill(cap)), Ok(good));
        assert_eq!(
            Records::from_blob(PLAYER, &fill(cap + 1)),
            Err(RecordsRefused::TooLong {
                len: cap + 1,
                cap: 4096
            })
        );
        // The figures: a NaN push, a negative reach, an infinite suit top, a negative jump without a suit.
        let mut nan = good;
        nan.body.legs.push_mps2 = f64::NAN;
        let mut reach = good;
        reach.body.reach_m = -1.8;
        let mut top = good;
        top.suit = Some(Suit {
            rating: crate::law::Actuator {
                top_mps: f64::INFINITY,
                ..EVA_SUIT
            },
            engaged: Some(true),
        });
        let mut jump = good;
        jump.suit = None;
        jump.body.jump_mps = -0.1;
        for bad in [nan, reach, top, jump] {
            assert_eq!(
                Records::from_blob(PLAYER, &bad.blob(PLAYER)),
                Err(RecordsRefused::Figure),
                "{bad:?}"
            );
        }
    }
    /// ★ THE ACTUATION OF THE RECORDS (§3.48 item 1, the input of G-REACH): the larger push and top of the legs and the
    /// suit, the switch on or off, and the body's jump; with no suit, the legs' own.
    #[test]
    fn the_records_actuation_is_the_larger_push_and_top_of_the_legs_and_the_suit() {
        let login = Records {
            body: HUMAN_BODY,
            suit: Some(Suit::worn(EVA_SUIT)),
            switch_seen: None,
        };
        let expected = crate::law::Actuation {
            push_mps2: 50.0,
            top_mps: 500.0,
            kick_mps: 2.906,
        };
        assert_eq!(login.actuation(), expected);
        let off = Records {
            suit: Some(Suit {
                engaged: Some(false),
                ..Suit::worn(EVA_SUIT)
            }),
            ..login
        };
        assert_eq!(off.actuation(), expected);
        // The rig's suit pushes harder than the legs and tops under their run: each figure is the larger.
        let rig = Records {
            suit: Some(Suit::worn(crate::law::Actuator {
                push_mps2: 40.0,
                cruise_mps: 2.0,
                top_mps: 2.0,
            })),
            ..login
        };
        assert_eq!(
            rig.actuation(),
            crate::law::Actuation {
                push_mps2: 40.0,
                top_mps: 6.0,
                kick_mps: 2.906,
            }
        );
        let none = Records {
            suit: None,
            ..login
        };
        assert_eq!(
            none.actuation(),
            crate::law::Actuation {
                push_mps2: 3.0,
                top_mps: 6.0,
                kick_mps: 2.906,
            }
        );
    }
}
