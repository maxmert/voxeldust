//! ★ THE WALKER'S BODY UNDER THE LAW (the physics track's S1.6; rulings B143–B145 and PH5; the step 1 plan's §3.24).
//!
//! One law moves every occupant (B143). A walker is an occupant of the realm it stands in, and the realm moves it by the
//! same step that moves its driven children (`stub::drive::advance_driven_between`): the realm's field and its level
//! part, its told turn, the contact with its ground, and the walker's own push. The walker states only what it DOES (its
//! stick) and what it IS (its body and its suit, [`Walker`]); no kind of occupant and no kind of realm is named here.
//!
//! - **THE LEGS** push only where the ground holds the walker, only along the ground, toward the stick's pace, no harder
//!   than their rating nor than the ground's grip (`vd_core::law::legs_push`). While the feet hold, the legs ARE the
//!   walker's friction, so its floor step reads no friction of its own. ★ PAST THE LEGS' RUN THE FEET SLIDE (PH29; the
//!   slide rule, `vd_core::law::feet_slide`, the track's own under PH30): the legs push nothing, and the floor step's
//!   Coulomb friction brakes the walker at the ground's grip.
//! - **THE JUMP** (PH26 item 4; the step 1 plan's §3.27 item 5): where the feet hold and the suit does not push, an up
//!   stick makes the legs push the walker up to its body's take-off speed in one step (`vd_core::law::jump_push`).
//! - **THE SUIT** is its own record (`vd_core::occupant::Suit`, PH26), with its switch (PH27, PH28). Its switch on, it
//!   pushes where the walker stands on no floor or the stick asks up: its software holds the realm's pull first and
//!   spends the rest of its rating toward the stick's velocity; at a still stick it holds the walker still. Its switch
//!   off, it does nothing. Its first step sets the switch from the contact (the track's decision under PH30).
//! - **THE FLOOR** is the realm's own ground under the walker's footprint, its eye the body's reach over it
//!   (`stub::stand::floor_under`). Where the realm holds ground but not under the walker, the walker WAITS: it is not
//!   stepped, as a parked hull waits at its berth. The realm keeps the ground under its walkers. ★ A walker born at a
//!   login also waits until the ground under it is final (PH22: the 16 m tile is held), so it never stands on a ground
//!   that a later tile moves; only a ground that answers final ends its wait, never a realm that holds no ground yet; an
//!   arrival never waits.
//! - ★ **A WALKER WAITS FOR ITS OWN GROUND** (F8-15d, rule W; the step 1 plan's §3.122): a step whose floor is on its
//!   way from the realm's own store is not taken. The walker stands as it is, and when its ground is here it takes the
//!   steps that it missed, each at its own instants.
//! - ★ **AN INPUT ACTS IN THE STEP OF ITS OWN TICK** (F8-16b, rule 6; `stub::late_inputs`): a walker that takes many steps
//!   in one tick, behind a hang of its computer or a wait for its ground, does in each of them what the player held then.
//! - **THE UP** is the reverse of the realm's effective pull (its field, the level part and the centrifugal term) where
//!   that pull is not nought; the look's facing is rebuilt on it (D-TERRAIN-4). ★ Where nothing pulls, the realm's turn
//!   says the up to a body that stands on a floor there, and one that floats keeps the up that it has (F8-16a, rule 18).
//!
//! **Example.** A player stands on the home planet's plain and holds `W`. The planet's shard reads the player's floor,
//! the field and the told turn, and the legs push 3 m/s² along the ground until the player walks at 1.4 m/s. The suit's
//! switch is off: the player presses `Space` and jumps, then walks off a 10 m step and falls under the field. The player
//! presses `X`, and the switch is on: off the next ledge the suit holds the player's level, and `Space` lifts the
//! player.

use super::{COPY_TICKS, Dot, Dots, HandsOver, StubConfig, WentOn};
use crate::runtime::{ClockSample, NodeIdentity};
use crate::stub::authored::AuthoredMotion;
use crate::stub::drive::{Ambient, OwnBody, Place};
use crate::stub::stand::{BodyFloor, Ground, tread_path};
use crate::stub::walls::Walls;
use bevy_ecs::prelude::{Res, ResMut};
use std::cell::Cell;
use vd_core::UniverseTick;
use vd_core::geometry::Boundary;
use vd_core::glam::{DQuat, DVec3};
use vd_core::kinematics;
use vd_core::law::{self, Contact, ContactFloor};
use vd_core::occupant::{BodyRecord, HUMAN_BODY, Records, Suit};

/// ★ THE TICKS THAT A WALKER MISSED WHILE IT WAITED FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122). In each of
/// them it does what the player held in that tick. (★ AMENDED by F8-16b, rule 6: an input acts in the step of its own tick,
/// `stub::late_inputs`. Before, all of them took the stick with which the wait began, and the look of now.)
///
/// **Example.** A player falls with no suit beside a parked hull, and the ground under the player is on its way for two
/// ticks. In the second of them the player presses `W`. When the ground is here the player falls through the first missed
/// tick, and the press counts from the second one on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Missed {
    /// ★ How many ticks the walker was behind when the wait began: its arrival's gap
    /// ([`crate::stub::drive::Gap::before_the_wait`]).
    pub(crate) before: u64,
    /// ★ Up to this tick its steps hold its speed, whatever the player held (F8-16b): the gap of an arrival, and the ticks
    /// that it waited for its lease behind a pause. Nought where none holds.
    pub(crate) holds_to: u64,
}

/// ★ WHAT A WALKER IS AND WHAT IT DOES WITH ITS SUIT: the body record, the suit it wears (or none, PH26), a reading of
/// whether the suit pushed, and the state of its stick (the boost held, the switch bit read last).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walker {
    /// The body: the legs, the jump and the shape the ground reads under the walker.
    pub body: BodyRecord,
    /// The suit the walker wears, with its switch; `None` for a walker with no suit, which cannot move off its ground.
    pub suit: Option<Suit>,
    /// A reading: whether the suit pushed in the walker's last step. The step never reads it.
    pub fires: bool,
    /// Whether the stick holds the boost.
    pub boost: bool,
    /// ★ The suit's switch bit as the stick last stated it (`vd_core::controls::SUIT_SWITCH_INDEX`, the parity of the
    /// switch key's presses; the step 1 plan's §3.27 item 3); `None` until the first input after a login, which only notes
    /// it. The stick's state, not the suit's record. ★ It crosses with the records (S1.9 part 2; §3.31 item 4), so a press
    /// during a crossing is applied once.
    pub switch_seen: Option<bool>,
    /// ★ WHETHER IT WAITS FOR ITS FINAL GROUND (ruling PH22): `true` only from a login's birth ([`Walker::born`]) until
    /// its first step over a ground that answers final; a realm that holds no ground yet does not end it (G-FINAL 5's
    /// first run: the walker was born before its planet's body started); an arrival never waits.
    pub waits: bool,
    /// ★ SINCE WHEN THIS SHARD HANDS IT OVER (S1.9 part 1, the hold rule; the step 1 plan's §3.29 item 2): set when this
    /// shard ships its record to the destination (the flush) for the crossing in flight here (★ slice 2's part 2d, the
    /// step 1 plan's §3.68 item 12: a late flush sets nothing). While its crossing stays in flight its own push holds its
    /// speed ([`Intent::Hold`]); an abort ends the flight, and its next step here clears this. ★ F8-16a (§3.124 item 4):
    /// it holds its speed for one window from the record's tick, and then it stands at the seam; the copy that the demote
    /// leaves here goes on in the same way until the take-over's word ends its hold.
    pub hands_over: Option<HandsOver>,
    /// ★ WHEN IT ARRIVED, WHILE IT STATED NO STICK HERE (the hold rule): the tick that its record counts as here. From its
    /// arrival until the first stick this shard applies, its own push holds its speed, ★ and no longer than one window
    /// from that tick (F8-16a, §3.124 item 4): then a stick that never came reads as released.
    pub arrives: Option<UniverseTick>,
    /// ★ WHETHER ITS NEXT STEP HERE STEPS THE GAP (S1.9 part 1, §3.29 item 3): set by an arrival. Its first step takes one
    /// ordinary step for each tick from its record's tick to the realm's tick.
    pub catches_up: bool,
    /// ★ HOW IT WENT ON SINCE ITS RECORD (F8-16a; the step 1 plan's §3.124 item 4; FOUND by a review): a body that hands
    /// over holds its speed and its turn in space. So in each step of its gap its facing turns by [`WentOn::turns`]; and
    /// until its first stick here it flies straight on, in the frame round the realm at the seam ([`WentOn::at_the_seam`]).
    ///
    /// **Example.** A ship rolls by 10° a second. A player flies in through the door and looks at a station outside. The
    /// ship's computer takes the player over four ticks after the record, and the player still looks at the station in
    /// that tick. Before, the player's body looked 2° beside it, and `W` pushed the ship beside the view for good.
    pub went_on: WentOn,
    /// ★ THE LAST TICK OF ITS FLIGHT AT THE CONTROLS (F8-16a; the step 1 plan's §3.124 item 4; FOUND by a review): a walker
    /// that arrives in a realm which flies on its occupant's stick goes on by the hold until this tick. So long the picture
    /// of the realm that it left can still show its copy ([`COPY_TICKS`], and one tick for a clock that is ahead); and its
    /// hand-over takes no more than its window. Then the controls hold it. `None` at any other time.
    ///
    /// **Example.** A ship's computer takes a player over in tick 503. The picture changes in one of the ticks 504 to 507,
    /// and in each of them the player is where the star system's picture has them. In tick 507 the player stands.
    pub flies_until: Option<UniverseTick>,
    /// ★ WHETHER ITS LAST STEP HERE WAITED FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122), with what is to
    /// know of the ticks that it missed: its place speaks at its own stamp's tick
    /// ([`crate::stub::dot::Dot`]`::waits_for_ground`), and its next step takes the ticks that it missed, from there,
    /// within the ledger's window. It does not cross.
    pub waited: Option<Missed>,
    /// ★ WHETHER ITS NEXT STEP HERE TAKES THE REALM'S UP (S1.9 part 2, cure 4; the step 1 plan's §3.31 item 2; V11: "UP
    /// is the server's"): set by an arrival. Its first step here reads the up from this realm's effective pull at its place
    /// and derives the look's angles from the crossed facing in that frame. ★ Where nothing pulls, an arrival takes the up of
    /// the deck, as far as its facing allows (F8-16a, rule 18), and a body whose hand-over ended here keeps its own.
    pub takes_up: bool,
    /// ★ HOW FAR IT CAN GO IN THE NEXT WINDOW (S1.9 part 3; the step 1 plan's §3.48 item 2): the law's bound
    /// (`vd_core::law::window_travel_m`) on its travel in the next 20 steps of this realm's law, from its state at the end
    /// of its last step here. `None` until its first step after its login, its landing or its arrival. A reading for the
    /// copy at the seam (`stub::kinds::stated_reach_m`); it does not cross with the records.
    pub window_travel_m: Option<f64>,
    /// ★ THE LOOK SINCE ITS ARRIVAL (S1.9 part 3, rider (t); the step 1 plan's §3.52): from the first look that is not
    /// nought after an arrival until the step that takes the realm's up, the facing before that look and the look summed
    /// since. The take-up rebuilds the look's angles from them in the realm's up. The stick's state; it does not cross.
    pub looked: Option<Looked>,
    /// ★ A PRESS KEPT FOR THE SUIT'S FIRST STEP (S1.9 part 3, PH30's rider (i); the step 1 plan's §3.52): the parity of
    /// the presses of the switch key made while the suit's switch is not set (two presses cancel). The suit's first step
    /// turns the switch it sets over once more for it. The stick's state; it does not cross (registered: a walker that
    /// crosses before its first step loses it).
    pub pressed_early: bool,
}

/// ★ THE LOOK SINCE AN ARRIVAL (S1.9 part 3, rider (t)): the facing before the first look that is not nought, and the
/// yaw and pitch summed since, in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Looked {
    /// The facing before the first look.
    pub from: DQuat,
    /// The summed yaw, rad.
    pub yaw: f64,
    /// The summed pitch, rad (not clamped: the take-up clamps the pitch after the sum).
    pub pitch: f64,
}

impl Walker {
    /// ★ The walker did not live for `ticks` ticks (F8-16b): its hold as an arrival goes on for as long as it had left.
    fn stood(&mut self, ticks: u64) {
        self.arrives = self.arrives.map(|at| UniverseTick(at.0 + ticks));
    }

    /// ★ THE LOGIN RECORDS, B145's INTERIM ("one EVA suit with today's figures"): a new player starts with the human
    /// body and the EVA suit, its switch not set yet — the suit's first step sets it from the contact (the track's
    /// decision under PH30): a walker born in the air holds its place, and a walker born on its floor walks with the
    /// switch off. The records belong to the player: until the characters' own records come (the player's items, B146),
    /// the login is the one place that makes them (`stub::kinds::born_at_login`). A shard never builds a player for an
    /// arrival or for a re-homed occupant (PH32, PH33): they bring their own records in their bytes, or they do not land.
    #[must_use]
    pub fn login(config: &StubConfig) -> Walker {
        Walker {
            body: HUMAN_BODY,
            suit: Some(Suit::worn(config.login_suit)),
            fires: false,
            boost: false,
            switch_seen: None,
            waits: false,
            hands_over: None,
            arrives: None,
            catches_up: false,
            went_on: WentOn::NOWHERE,
            flies_until: None,
            waited: None,
            takes_up: false,
            window_travel_m: None,
            looked: None,
            pressed_early: false,
        }
    }

    /// ★ A LOGIN'S BIRTH (ruling PH22, 2026-12-13: "We wait for the final ground to be loaded"): the login records, and
    /// the walker waits — not stepped, its place held bit for bit — until the ground under its footprint is final.
    ///
    /// **Example.** A player logs in at a stand on the home planet before the planet's shard holds the 16 m tile there:
    /// the player holds still under the loading screen, and when the tile is held the walker's first step finds its floor
    /// and the suit's switch is set off.
    #[must_use]
    pub fn born(config: &StubConfig) -> Walker {
        Walker {
            waits: true,
            ..Walker::login(config)
        }
    }

    /// ★ A WALKER RESTORED FROM ITS RECORDS (PH33; the step 1 plan's §3.33 item 2): the body, the suit with its switch and
    /// the switch key's parity, all from the records its bytes carried; the state of its stick and its steps starts
    /// clear. A shard builds no walker in any other way, except at the login (B145's interim).
    ///
    /// **Example.** A player walks off a hull's deck into the home planet's realm. Until the crossing lands, the planet's
    /// shard holds the player's slot with no state; then this walker, from the player's own 104 bytes, is the player's.
    #[must_use]
    pub(crate) fn from_records(records: Records) -> Walker {
        Walker {
            body: records.body,
            suit: records.suit,
            fires: false,
            boost: false,
            switch_seen: records.switch_seen,
            waits: false,
            hands_over: None,
            arrives: None,
            catches_up: false,
            went_on: WentOn::NOWHERE,
            flies_until: None,
            waited: None,
            takes_up: false,
            window_travel_m: None,
            looked: None,
            pressed_early: false,
        }
    }

    /// ★ THE WALKER'S RECORDS (S1.9 part 2; the step 1 plan's §3.31 item 4): its body, its suit with the switch, and the
    /// switch key's parity — what crosses with it.
    #[must_use]
    pub fn records(&self) -> Records {
        Records {
            body: self.body,
            suit: self.suit,
            switch_seen: self.switch_seen,
        }
    }

    /// ★ AN ARRIVAL ON THIS SHARD: the suit keeps its switch and the stick's parity crosses with the records (S1.9 part
    /// 2; §3.31 item 4 CORRECTS §3.27's rule that the switch bit read there is forgotten: a press during a crossing is
    /// applied once, and a re-home onto the same shard keeps its own); the boost held in the realm left behind is dropped
    /// with the stick. An arrival keeps its speed, so it never waits (PH22). ★ Its first step here steps the gap from its
    /// record's tick and takes this realm's up, and its own push holds its speed until its first stick here (S1.9; the
    /// step 1 plan's §3.29 items 2 and 3, §3.31 item 2). ★ It states no reach until that first step (S1.9 part 3; §3.48
    /// item 2). ★ `at` is the tick that its record counts as here (F8-16a): its hold ends one window after it. It came over
    /// no edge, where its record says none ([`Walker::went_on`]).
    ///
    /// **Example.** A player cruises at 15 m/s out of a hull's realm into the home planet's realm. The planet's shard takes
    /// the record four ticks after its tick, steps the player four times by its own field, the suit holding the speed,
    /// and the player cruises on at 15 m/s until the first stick that this shard reads.
    pub(crate) fn arrive(&mut self, at: UniverseTick) {
        self.boost = false;
        self.waits = false;
        self.hands_over = None;
        self.arrives = Some(at);
        self.catches_up = true;
        self.went_on = WentOn::NOWHERE;
        self.flies_until = None;
        self.waited = None;
        self.takes_up = true;
        self.window_travel_m = None;
        self.looked = None;
    }

    /// ★ THE SWITCH BIT FROM THE STICK (the step 1 plan's §3.27 item 3): where the bit differs from the bit read last, the
    /// suit turns its switch over once; the first read after a login only notes the bit.
    ///
    /// **Example.** A player on the home planet's plain presses `X`. The window flips the bit; this read finds it changed
    /// and the suit's switch turns on. The next datagrams carry the same bit and change nothing.
    ///
    /// ★ A PRESS BEFORE THE SUIT'S FIRST STEP (S1.9 part 3, PH30's rider (i); the step 1 plan's §3.52) is kept for that
    /// step (`pressed_early`): the suit's own switch is not set yet, so the suit cannot turn it.
    pub(crate) fn read_switch(&mut self, bit: bool) {
        if let (Some(seen), Some(suit)) = (self.switch_seen, self.suit.as_mut())
            && seen != bit
        {
            self.pressed_early ^= suit.engaged.is_none();
            suit.turn_over();
        }
        self.switch_seen = Some(bit);
    }

    /// ★ A LOOK BEFORE THE STEP THAT TAKES THE REALM'S UP (S1.9 part 3, rider (t); the step 1 plan's §3.52): while the
    /// walker's next step takes the realm's up, a look that is not nought is summed, and the first one keeps `facing`, the
    /// facing before it. The look itself turns the facing at once (`stub::dot`), as at any time.
    ///
    /// **Example.** A player steps off a hull's tilted deck into the home planet's realm and moves the mouse 10° right
    /// before the planet's shard steps it. The facing turns at once about the deck's up; the first step turns the same
    /// 10° about the planet's up.
    pub(crate) fn note_look(&mut self, facing: DQuat, look: [f64; 2]) {
        if self.takes_up & (look != [0.0, 0.0]) {
            let sum = self.looked.get_or_insert(Looked {
                from: facing,
                yaw: 0.0,
                pitch: 0.0,
            });
            sum.yaw += look[0];
            sum.pitch += look[1];
        }
    }
}

/// ★ THE WALKER'S SHAPE FOR ITS GROUND: a box as wide as its footprint, reaching from its eye to its feet along the up.
fn shape_of(body: &BodyRecord) -> Boundary {
    Boundary::Aabb {
        half: DVec3::new(body.half_width_m, body.reach_m, body.half_width_m),
    }
}

/// A stick no longer than one, its direction kept (a diagonal is not faster).
fn unit_stick(v: DVec3) -> DVec3 {
    let len = v.length();
    if len > 1.0 { v / len } else { v }
}

/// ★ WHAT ONE WALKER'S STEP READS OF ITS REALM: the realm's facts (the field, the told turn, the level, no medium yet),
/// its ground (where the realm holds one), and the step's two instants and its length.
pub(crate) struct WalkerRealm<'a> {
    /// The realm's facts, as its driven children read them.
    pub ambient: &'a Ambient,
    /// The realm's own ground; `None` in a realm with no ground (open space).
    pub ground: Option<&'a dyn crate::stub::stand::Ground>,
    /// ★ Whether the realm's ground comes ([`crate::stub::stand::GroundComing`]; the track's decision after PH22): where
    /// it comes and is not here, a walker born at login waits.
    pub coming: bool,
    /// The step's two instants, seconds since the universe's epoch.
    pub instants: (f64, f64),
    /// The step's length, seconds: the tick's times the realm's time factor.
    pub dt_s: f64,
    /// ★ Whether the step is one of an arrival's catch-up, its last step too (S1.8's rider (e); the step 1 plan §3.45
    /// gate 9): there a ground that answers nothing under the walker is no floor for the step (an arrival never waits,
    /// PH22).
    pub catching_up: bool,
    /// ★ HOW THE WALKER TURNS IN THIS STEP BESIDE ITS LOOK, in the realm's axes, rad/s: in the steps of an arrival's gap
    /// ([`WentOn::turns`]). Nought in any other step: the suit and the legs hold the facing in their realm's frame.
    pub spin: DVec3,
    /// ★ WHETHER THIS REALM IS THE ONE AT THE SEAM of the walker's hand-over (F8-16a; the step 1 plan's §3.124 item 2). Read
    /// with [`Intent::Hold`] alone.
    pub at_the_seam: bool,
}

/// ★ WHAT THE WALKER'S OWN PUSH DOES IN ONE STEP (S1.9 part 1; the step 1 plan's §3.29 item 2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Intent {
    /// The stick it holds (`[forward, strafe, up]`).
    Stick([f32; 3]),
    /// ★ THE HOLD RULE: during a hand-over its own push holds its speed. The suit, where it pushes, holds the pull only
    /// ([`Suit::hold`]); the legs, on the floor, push toward its own velocity along the floor, so they hold the slope only;
    /// no jump fires.
    ///
    /// ★ ITS SPEED IN THE FRAME ROUND THE SEAM (F8-16a; the step 1 plan's §3.124 item 2). Two realms step the walker for some
    /// ticks, and both have it on one line:
    /// - In the realm at the seam (the child of the two) the suit does not hold the walker against the frame's own turn.
    ///   So the walker flies straight on beside that realm, and is not carried round with it.
    /// - In the realm round it the suit holds the frame's turn too, as at a still stick, and follows the level of a body. A
    ///   realm that is no body has no level to follow, and the speed stays as it is.
    ///
    /// **Example.** A player floats at 6 m/s into a station that turns once a minute. The star system's picture has the
    /// player on a straight line, and the station's computer has them on the same one. Before, the two were 3 to 6 cm apart
    /// after four ticks and up to 2 m after one window.
    Hold,
}

/// ★ ONE STEP OF ONE WALKER (S1.6): its push from its intent, its body and its suit, then the one step of the driven
/// children, then its up. `intent` is the stick it holds or the hold of a hand-over (S1.9 part 1). Returns the push the
/// legs or the suit made (in the realm's axes, before the drive's grid), or `None` where the walker WAITS (its realm
/// holds ground, but not under it, outside an arrival's catch-up — in a catch-up step that ground is no floor, S1.8's
/// rider (e); or, born at a login, its ground is not final yet, PH22, or its ground comes and is not here, the track's
/// decision after PH22; or its own state has not landed, PH33): it is not stepped. ★ `None` too where its ground is on
/// its way from the realm's own store (rule W): the walker is as it was, bit for bit, and says that it waited
/// ([`Walker::waited`]).
pub(crate) fn walker_step(dot: &mut Dot, intent: Intent, realm: &WalkerRealm<'_>) -> Option<DVec3> {
    let before = *dot;
    // ★ NO THING BEFORE ITS BYTES (PH33; the step 1 plan's §3.33 item 2): an occupant whose own state has not landed is
    // not stepped; the law never moves a stand-in.
    let walker = dot.walker.as_mut()?;
    let (movement, holds) = match intent {
        Intent::Stick(movement) => (movement, false),
        Intent::Hold => ([0.0; 3], true),
    };
    let tier = dot.pose.frame.tier();
    let motion = AuthoredMotion::new(
        dot.pose.pos,
        dot.pose.vel,
        DQuat::IDENTITY,
        DVec3::ZERO,
        tier,
    );
    let at = motion.metres();
    let vel = motion.vel_mps();
    let radial = at.normalize_or_zero();
    // ★ AN ARRIVAL TAKES THE REALM'S UP (S1.9 part 2, cure 4; the step 1 plan's §3.31 item 2; V11: "UP is the
    // server's"): its first step here reads the up from this realm's effective pull at its place and at the step's first
    // instant (the function that sets the up at the end of a step), and derives the look's angles from the crossed facing
    // in that frame, the pitch clamped as the look clamps it. The facing is rebuilt at the step's end, as at every step.
    // ★ WHERE NOTHING PULLS IT TAKES THE DECK'S UP (F8-16a, the step 1 plan's §3.124 item 3b, rule 18; FOUND by reading): the
    // realm's own `+Y`, as far as its facing allows ([`kinematics::up_beside`]), so nothing rolls at the edge. Before, it
    // kept the up of its facing, and the look's pitch was in it. Example: a player looks 40° down at the sill and walks into
    // a parked ship, and the ship stood 40° askew for the whole stay.
    // ★ ALSO WHERE THAT REALM TURNS (F8-16a; FOUND at the build and by M32 and M36): THE TURN OF A REALM ALONE SAYS AN UP ONLY
    // TO A BODY THAT STANDS ON A FLOOR THERE. A body is held upright by a balancing torque, and its feet take that torque
    // from the floor (ruling PH-Q13; its example stands on the inner wall of a spinning station). A body that floats has
    // nothing to balance against, and its suit holds the attitude that it has in the realm's frame. Example: a pilot yaws a
    // ship by 1° a second. Before, each passenger lay down in the next tick, with the head toward the ship's axis, because
    // the ship's turn pushed them outward by 5.5 mm/s². One that flies straight on beside the realm at the seam does not go
    // round with it at all ([`Intent::Hold`]), so it stands on nothing there.
    // (A planet, a moon and a star system pull, so whoever floats there has the up of that pull, and it does not jump at a
    // planet's edge.)
    let (t1, turn) = (realm.instants.1, realm.ambient.turn.unwrap_or(DVec3::ZERO));
    let flies = holds & realm.at_the_seam;
    let weighs = |p: DVec3, t: f64, stands: bool| {
        let pull = realm.ambient.pull_at_time(p, t);
        let whole = pull + law::centrifugal(turn, p);
        let says_an_up = (pull != DVec3::ZERO) | stands;
        (whole, if says_an_up { whole } else { DVec3::ZERO })
    };
    // ★ A LOOK SINCE THE ARRIVAL ACTS ABOUT THE REALM'S UP (S1.9 part 3, rider (t); the step 1 plan's §3.52): the angles
    // come from the facing before that look, in this frame, plus the look summed since; the pitch is clamped after the
    // sum. With no look since the arrival they come from the facing, as before.
    // ★ AND IT TURNS ON IN SPACE (F8-16a, [`WentOn::turns`]): in each step of its gap the facing turns by the step's spin,
    // and with it the facing before the looks. The up stays the realm's, and the angles come from the turned facing.
    let spins = realm.spin != DVec3::ZERO;
    if std::mem::take(&mut walker.takes_up) | spins {
        let looked = walker.looked.take();
        let (_, level) = weighs(at, realm.instants.0, false);
        let pulls = level != DVec3::ZERO;
        // (A body whose hand-over ended here stays in its realm, with the up that it had there.)
        if pulls | realm.catching_up {
            let from = looked.map_or(dot.pose.orient, |look| look.from);
            let faces = kinematics::turned(from, realm.spin, realm.dt_s);
            dot.up = if pulls {
                -level.normalize()
            } else {
                kinematics::up_beside(faces, DVec3::Y)
            };
            let (yaw, pitch) = kinematics::level_look(dot.up, faces);
            let (yaw, pitch) =
                looked.map_or((yaw, pitch), |look| (yaw + look.yaw, pitch + look.pitch));
            (dot.yaw, dot.pitch) = (yaw, kinematics::clamp_pitch(pitch));
            // (A body that nothing turned keeps its facing bit for bit; where something pulls, the step's end writes it.)
            if !pulls & (spins | looked.is_some()) {
                dot.pose.orient = kinematics::orient_in_frame(dot.up, dot.yaw, dot.pitch);
            }
        }
    }
    // ★ A NEWBORN WALKER WAITS FOR ITS FINAL GROUND (PH22): not stepped while its realm's ground under its footprint is not
    // final; its first step over a ground that answers final ends the wait for good. The absence of a ground is never a
    // final ground (G-FINAL 5's first run: the walker was released 4 s before its planet's body started and stood 362 m up
    // on the rows when the tiles came). ★ WHERE THE GROUND COMES AND IS NOT HERE (the track's decision after PH22; the step
    // 1 plan's §3.26: a body realm before its charter, or with its first solve running) it waits as over ground that is
    // not final. Where no ground comes (open space) it is stepped as before PH22, and the wait stays.
    if walker.waits & realm.coming & realm.ground.is_none() {
        return None;
    }
    if walker.waits
        && let Some(ground) = realm.ground.filter(|_| radial != DVec3::ZERO)
    {
        if !crate::stub::stand::final_under(
            ground,
            at,
            shape_of(&walker.body),
            kinematics::frame_from_up(radial),
        ) {
            return None;
        }
        walker.waits = false;
        tracing::info!(entity = ?dot.entity, "a newborn walker moves on its final ground (PH22)");
    }
    // THE FLOOR: the realm's ground under the footprint, the eye the body's reach over it — a function of the place (the
    // cure of S1.6's downhill defect, part B), the legs its friction while the feet hold (the slide below sets it).
    let mut floor = realm
        .ground
        .filter(|_| radial != DVec3::ZERO)
        .map(|ground| BodyFloor {
            ground,
            shape: shape_of(&walker.body),
            facing: None,
            clearance_m: 0.0,
            friction: false,
            comes: Cell::default(),
        });
    // ★ One that is clear of its floor does not read it (F8-17a, rule (k)).
    let near = floor.as_ref().filter(|f| !f.is_clear(at));
    let read = near.map(|f| f.floor_at(at));
    // ★ ITS GROUND IS ON ITS WAY (rule W): no step is taken, whatever answers there now. ★ So an arrival waits too in a realm that
    // did not hear its charter (F8-16c, rule C-3), where nothing answers.
    if floor.as_ref().is_some_and(|f| f.comes()) {
        return waits_for_its_ground(dot, before);
    }
    let here = match read {
        Some(Some(here)) => Some(here),
        // ★ AN ARRIVAL NEVER WAITS (PH22; S1.8's rider (e)): during its catch-up a ground that answers nothing under it is
        // no floor for the step, so the step is the step of open space. After the gap such a walker waits (registered).
        Some(None) if realm.catching_up => {
            floor = None;
            None
        }
        Some(None) => return None, // the realm holds no ground under it yet: it waits
        None => None,
    };
    let pull = realm.ambient.pull_at_time(at, t1);
    let other = pull + law::turning_terms(turn, at, vel);
    let on_floor = here.is_some_and(|h| law::touches_floor(at, h.floor_m));
    // THE SUIT (its own record, PH26–PH28): its switch on, it pushes where the walker stands on no floor or the stick asks
    // up; its first step sets the switch from the contact (the track's decision under PH30).
    let asks_up = movement[2] > 0.0;
    let stick = dot.pose.orient * unit_stick(kinematics::local_axes_from_movement(movement));
    let up = dot.up;
    // ★ THE HOLD FOLLOWS THE LEVEL (S1.9 part 2, cure 3; the step 1 plan's §3.31 item 3): the hold's target is the
    // velocity turned by the smallest turn between the up at the walker's place and the up at the place the velocity
    // reaches in the step, both from the realm's effective pull at the step's last instant. So the hold turns with the
    // level as the stick's target turns with the facing. In a realm with no pull the target is the velocity.
    // ★ ONLY A BODY HAS A LEVEL TO FOLLOW (F8-16a; FOUND by reading, RUN: 0.57 m off after four ticks and 17 m after one
    // window). A star system pulls with its planets, and they fly: a player beside one flies with it at 30 km/s, and the
    // up at the place 1.5 km farther on said that the player flies round the planet. There the target is the velocity.
    let level_at = |p: DVec3| -weighs(p, t1, false).1;
    let follows = |_| {
        level_at(at)
            .try_normalize()
            .zip(level_at(at + vel * realm.dt_s).try_normalize())
            .map(|(here, ahead)| kinematics::carry(here, ahead) * vel)
    };
    // ★ AND AT THE SEAM IT HOLDS THE PULL ALONE, and the velocity stays as it is ([`Intent::Hold`]).
    let hold = || {
        if flies {
            (vel, pull)
        } else {
            (
                realm.ambient.level_m.and_then(follows).unwrap_or(vel),
                other,
            )
        }
    };
    let boost = walker.boost;
    // ★ A press kept from before the suit's first step (rider (i)) is given to the step that sets the switch.
    let pressed = std::mem::take(&mut walker.pressed_early);
    let suit_push = walker.suit.as_mut().and_then(|suit| {
        suit.pushes(on_floor, asks_up, pressed).then(|| {
            if holds {
                let (target, held) = hold();
                suit.hold(target, vel, held, realm.dt_s)
            } else {
                suit.push(stick, boost, vel, other, realm.dt_s)
            }
        })
    });
    walker.fires = suit_push.is_some();
    let (push, slides) = match (suit_push, &floor, here) {
        (Some(push), _, _) => (push, false),
        (None, Some(f), Some(here)) if on_floor => {
            // THE LEGS' GRIP: the floor's own normal (part B) and the grip the ground states under the walker (B144 item 2
            // as the cure amends it).
            let grip = Contact {
                mu: f.ground.grip(radial),
                ..law::contact_with(f, at, here)
            };
            if law::feet_slide(&walker.body.legs, vel, grip.up, realm.dt_s) {
                // ★ THE FEET SLIDE (PH29): the legs push nothing; the floor's friction brakes the walker.
                (DVec3::ZERO, true)
            } else {
                // The legs' pace: the stick's, or under the hold the walker's own velocity along the floor (§3.29 item 2).
                let target = if holds {
                    vel - grip.up * vel.dot(grip.up)
                } else {
                    let flat =
                        kinematics::local_axes_from_movement([movement[0], movement[1], 0.0]);
                    let along = kinematics::orient_in_frame(up, dot.yaw, 0.0) * unit_stick(flat);
                    walker.body.legs.target(along, walker.boost)
                };
                let legs = law::legs_push(&walker.body.legs, target, vel, other, &grip, realm.dt_s);
                // ★ THE JUMP (PH26 item 4): an up stick where the suit does not push.
                let jump = if asks_up {
                    law::jump_push(walker.body.jump_mps, vel, other, up, realm.dt_s)
                } else {
                    DVec3::ZERO
                };
                (legs + jump, false)
            }
        }
        _ => (DVec3::ZERO, false),
    };
    if let Some(f) = floor.as_mut() {
        f.friction = slides;
    }
    // THE ONE STEP of the driven children, on the drive's grid; while the feet hold, the legs are the friction.
    let reach_m = walker.body.reach_m;
    let place = Place {
        floor: floor.map(|f| Box::new(f) as Box<dyn law::ContactFloor + '_>),
        reach_m,
    };
    let next = crate::stub::drive::advance_driven_between(
        &motion,
        crate::stub::drive::push_units(push),
        [0; 3],
        None,
        realm.ambient,
        &place,
        realm.instants,
        realm.dt_s,
    );
    // ★ ITS GROUND IS ON ITS WAY (rule W): the end of the step read a coarser ground, so it is not taken.
    if place.comes() {
        return waits_for_its_ground(dot, before);
    }
    dot.pose.pos = next.place();
    dot.pose.vel = next.vel_mps();
    // THE UP: the reverse of the effective pull, where it is not nought (D-TERRAIN-4). ★ THE FACING IS CARRIED BY THE
    // SMALLEST TURN OF THE UP (S1.9 part 2, cure 2; the step 1 plan's §3.31 item 1): the look's yaw takes the twist that
    // the up's frame adds, so a still look walks a great circle at every place, near the frame's pole too.
    // ★ A BODY THAT TURNS ON IN SPACE IS TURNED ALREADY (F8-16a, [`WentOn::turns`]), so the new up carries it no farther: its
    // angles are read off its facing in the new frame. Example: a player leaves the planet's edge and went round with the
    // planet. Its spin is the turn of its level, and the two together turned it twice as far.
    let there = next.metres();
    let (push_there, effective) = weighs(there, t1, on_floor & !flies);
    if effective != DVec3::ZERO {
        let up = -effective.normalize();
        if spins {
            let facing = kinematics::orient_in_frame(dot.up, dot.yaw, dot.pitch);
            (dot.yaw, dot.pitch) = kinematics::level_look(up, facing);
        } else {
            dot.yaw += kinematics::twist_between(dot.up, up);
        }
        dot.up = up;
        dot.pose.orient = kinematics::orient_in_frame(dot.up, dot.yaw, dot.pitch);
    }
    // ★ THE WALKER STATES ITS REACH (S1.9 part 3; the step 1 plan's §3.48 item 2): the law's bound on its travel in the
    // next 20 steps (`MOTION_BAND_DESTROY_TRAVELS` steps of this step's length), from the step's end speed, its records and
    // the whole effective pull at its end place, the turn's push too, whether it says an up there or not.
    walker.window_travel_m = Some(law::window_travel_m(
        &walker.records().actuation(),
        dot.pose.vel.length(),
        push_there.length(),
        vd_core::geometry::MOTION_BAND_DESTROY_TRAVELS * realm.dt_s,
    ));
    Some(push)
}

/// ★ THE WALKER WAITS FOR ITS GROUND (rule W): it takes no step, it stays as it was `before`, and it knows that it waits.
fn waits_for_its_ground(dot: &mut Dot, before: Dot) -> Option<DVec3> {
    *dot = Dot {
        walker: before.walker.map(|walker| Walker {
            waited: Some(Missed::default()),
            ..walker
        }),
        ..before
    };
    None
}

/// ★ THE INTENT OF A WALKER'S STEP THIS TICK, or `None` where it is not stepped (S1.6; S1.9 part 1, the step 1 plan's
/// §3.29 item 2): a walker that hands over or arrived holds its speed (the hold rule); one that holds a stick follows it;
/// one that never stated a stick stands where its shard placed it (registered: its suit would hold that place).
///
/// ★ AN ARRIVAL'S HOLD ENDS one `window` of ticks after the tick that its record counts as (F8-16a; the step 1 plan's
/// §3.124 item 4): at `now` past it a stick that never came reads as released, as a stick does whose life is over (F8-6).
/// Example: a player floats out of a planet's realm at 6 m/s, and in that moment the gateway's line to the star system's
/// computer is cut for ten seconds. The player floats on for 2.85 s, 17 m, and stops there, as at a released key.
fn intent_of(
    walker: &Walker,
    walk_stick: Option<[f32; 3]>,
    now: UniverseTick,
    window: u64,
) -> Option<Intent> {
    let arrives = walker
        .arrives
        .is_some_and(|at| now.0 <= at.0.saturating_add(window));
    match (walk_stick, arrives | walker.hands_over.is_some()) {
        (_, true) => Some(Intent::Hold),
        (Some(movement), false) => Some(Intent::Stick(movement)),
        (None, false) => walker.arrives.map(|_| Intent::Stick([0.0; 3])),
    }
}

/// ★ THE SYSTEM (S1.6), right after this tick's inbound, in the slot of the old walk: one step a tick for each walker the
/// shard simulates that does not depart and holds a stick (a walker that has stated no stick yet stands where its shard
/// placed it: its suit fires at its birth, and at a still stick it would hold that place). In the shard's own frame the
/// walker reads the realm's facts and ground; a walker in another frame this shard hosts moves in open space (registered).
///
/// ★ AT THE CONTROLS NOBODY WALKS (the seat's interim): in a realm that flies on its occupant's stick a walker takes the
/// steps of its arrival and no other. (★ F8-16a, FOUND by a review: it took none, so at each boarding of a ship the
/// player jumped back to the place of the record.) ★ It goes on by the hold for as long as the picture of the realm that it
/// left can still show its copy ([`Walker::flies_until`]). Then the controls hold it: it stands, and by itself it goes
/// nowhere, so it states a reach of nought, and the copy at the seam that it came through ends.
///
/// **Example.** A player flies at 15 m/s into a parked ship, and the ship's computer takes the player over four ticks after
/// the record. In that tick the player is 3 m farther in, where the star system's picture has them, and flies on for the
/// four ticks in which the picture can change. There the player stands and takes the stick. Before, the view jumped back by
/// those 3 m, and by 0.75 m more for each tick until the picture changed.
///
/// ★ AND THE SHIP'S BOUND IS A WALL FOR THEM (rule 4; [`Walls`]; FOUND by a reader), on the ship's computer and in the old
/// picture alike, ★ from the tick on in which the realm round the ship asked for them (FOUND by M35). Before, a player at
/// 15 m/s flew out of the belly of a hull of 6 m.
///
/// ★ THE CROSSING (S1.9 part 1, rulings PH-Q6 and PH16; the step 1 plan's §3.29 items 2 and 3):
/// - **The source's hold.** A walker whose record this shard shipped (the flush) holds its speed while its crossing stays
///   in flight; an abort ends the flight, and the hold with it. ★ F8-16a (§3.124 item 4): it takes one window of steps
///   from the record's tick, then it stands at the seam ([`Dot::stands_at_the_seam`]); and the copy that the demote leaves
///   here goes on by the same rule while its hold is open, a picture and no holder, so the picture never stands because
///   the promote is on its way.
/// - **The destination's gap.** An arrival's first step here takes one ordinary step for each tick from its record's tick
///   to the realm's tick, each at its own instants, by this realm's own law; the steps of the gap hold, ★ the one of the
///   take-over's own tick too (F8-16a, rule 4; FOUND by M32): in that tick the two computers have the walker at one place,
///   whatever word came first in it, and the stick acts from the next one on. A record ahead of the realm takes no step; a
///   gap past the ledger's window takes the one step of the tick (★ F8-16a: a record that waited longer counts as one of
///   the window's oldest tick, so a hand-over's gap never passes the window; where the arrival then waits for its ground,
///   the ticks of that wait come on top, one window of them at most, [`Missed`]). Each is counted. Until its first stick
///   here the arrival holds its speed, for one window at most ([`intent_of`]).
///   ★ An arrival never waits (PH22; S1.8's rider (e)): in the steps of its catch-up a ground that answers nothing under
///   it is no floor, so it steps as in open space. After the gap such a walker waits, as any walker does (registered).
/// - **No thing before its bytes (PH33; the step 1 plan's §3.33 item 2).** An occupant whose own state has not landed is
///   not stepped, and each tick of it is counted (`occupants_without_state`).
///
/// ★ ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122). A walker says where it is and where it will be, and a copy
/// that waits here for its promote says it from its landing on, so its ground is held when the promote comes. A walker
/// whose floor is on its way from the realm's own store takes no step (counted, `ground_waits`) and keeps the stamp
/// that its place speaks at; when its ground is here it takes one step for each tick that it missed, within the
/// ledger's window; an arrival takes its gap too, on top of that window (F8-16a). A pause ends its wait, and no walker
/// catches up a pause.
///
/// ★ EACH STEP DOES WHAT THE PLAYER HELD IN ITS TICK (F8-16b, rule 6; `stub::late_inputs`): the inputs that wait for this
/// copy act one by one, each before the step of its own tick. A stick that no newer input states again is released at the
/// end of its life, on the universe's clock too. A copy that takes no step here hears its inputs at once.
///
/// **Example.** A player falls from a hovering hull's ramp into the home planet's realm with the suit's switch on. The
/// planet's shard takes the record three ticks old: the player's first step here takes three steps of the planet's field,
/// the suit holding the speed, and the player goes on with no hitch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_walkers(
    config: Res<StubConfig>,
    identity: Res<NodeIdentity>,
    clock: Res<ClockSample>,
    own_body: Res<OwnBody>,
    (field, turn, level, source, coming, medium): crate::stub::placement::RealmFacts,
    in_flight: Res<crate::stub::containment::RequestInFlight>,
    holds: Res<crate::stub::HandoffHolds>,
    placements: Res<crate::stub::placement::Placements>,
    mut dots: ResMut<Dots>,
    mut stats: ResMut<crate::stub::StubStats>,
    // ★ F8-16b: the realm's pause, the bodies that hold a thing, and their motions.
    pause: Res<crate::stub::pause::RealmPause>,
    bodies: Res<crate::stub::drive::RealmBodies>,
    regions: Res<crate::stub::RealmRegions>,
    children: Res<crate::stub::authored::MovingChildren>,
    progress: Res<crate::stub::containment::CrossingProgress>,
) {
    let beside = crate::stub::beside::Beside::new(&config, &bodies, &regions);
    let at_the_controls = crate::stub::dot::flies_on_a_stick(&identity, &own_body);
    let tick_hz = 1.0 / config.tick_dt_s;
    let now = clock.universe_tick;
    // ★ THE REALM'S MEDIUM (ruling B403) is in the realm's own ambient, as its field is; open space past the realm's edge
    // has none. This pass reads no drag yet: a walker and a loose thing state no drag facts until step 2, the air.
    let round = Ambient {
        field: field.0.clone(),
        turn: turn.0,
        level_m: level.0,
        density_kgpm3: 0.0,
        medium: medium.0.clone(),
        now_s: kinematics::secs_since_epoch(now.0, tick_hz),
    };
    let open = Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        medium: None,
        now_s: round.now_s,
    };
    let ground = crate::stub::stand::ground_here(&source, &coming, &field);
    let dt_s = config.tick_dt_s * config.time_multiplier;
    let bound = u64::from(crate::stub::placement_window_ticks(&config));
    // ★ THE STICK'S LIFE (F8-6, ruling PH70; the step 1 plan's §3.100 item 4): a stick that this shard has not heard again
    // for longer than its life reads as released, on this shard's own clock and on the universe's.
    let life = crate::stub::stick_life_ticks(&config);
    let local = clock.local_tick;
    let hold = crate::stub::source_hold_ticks(&config);
    let tick_rate = crate::stub::tick_rate_hz(&config);
    // The tick of the pass before this one: the place of each walker that lives speaks at it.
    let last_pass = UniverseTick(now.0.saturating_sub(clock.elapsed));
    let (copies, late) = dots.0.with_their_inputs();
    for (session, dot) in copies {
        // ★ The inputs that wait for their steps (F8-16b, rule 6): none on a computer that is on time.
        let mut said = late.take(session, tick_rate);
        if dot.departing {
            continue;
        }
        let own = dot.pose.frame;
        let home = own == config.frame;
        // ★ THE COPY GOES ON AFTER THE DEMOTE (F8-16a; §3.124 item 4), while the hold of its hand-over is open here.
        let hands_over = crate::stub::kinds::is_handed_over(dot);
        let goes_on = hands_over && crate::stub::handing_over(&holds, dot.entity, local, hold);
        tread_its_path(dot, ground.filter(|_| home), goes_on);
        let simulates = dot.authority.simulates() | pause.stops_it_now(dot, local, last_pass);
        let is_stepped = if at_the_controls {
            let flies = |walker: Walker| walker.catches_up | walker.flies_until.is_some();
            simulates && dot.walker.is_some_and(flies)
        } else {
            simulates | goes_on
        };
        if !is_stepped {
            dot.hears_all(said);
            continue;
        }
        // ★ THE SOURCE'S HOLD ENDS WITH ITS CROSSING'S FLIGHT (an abort clears the latch), and the thing takes up its own
        // motion again.
        if (simulates & hands_over) && !in_flight.0.contains_key(&dot.entity) {
            dot.ends_its_hand_over(&placements.0);
        }
        // ★ What the walker wants in the step that ends at the tick `end`: at the controls the hold of its arrival; else the
        // hold of a hand-over, or its stick. ★ A STALE STICK READS AS RELEASED (F8-6; §3.100 item 4 (c) and (d)): the walker
        // steps as at a still stick. A walker that holds (its crossing's flight, its arrival) does not read its stick.
        let wants = |dot: &Dot, end: u64| {
            let end = UniverseTick(end);
            let stick = dot.walk_stick_at((local, end), life);
            let walker = dot.walker.filter(|_| !at_the_controls);
            walker.map_or(Some(Intent::Hold), |walker| {
                intent_of(&walker, stick, end, bound)
            })
        };
        // (A walker that never stated a stick stands where its shard placed it.)
        let stands = said.is_empty() && wants(dot, now.0).is_none();
        // ★ NO THING BEFORE ITS BYTES (PH33; the step 1 plan's §3.33 item 2): an occupant whose own state has not landed is
        // not stepped, and each tick of it is counted.
        let Some(walker) = dot.walker.as_mut() else {
            stats.occupants_without_state += 1;
            continue;
        };
        if stands {
            continue;
        }
        // ★ ITS REALM PAUSED (F8-3; F8-16b, rule 5), and nothing catches up that time: the walker is beside the body that
        // holds it in the tick in which the realm resumed. The ticks since then it waited for its own lease: it takes them
        // by its own law, one window of them at most.
        let counts_its_own = walker.catches_up | walker.waited.is_some();
        let is_behind = pause.left_behind(dot.pose.universe_tick, last_pass);
        // ★ A copy that handed over before the pause stood still in it too, where its own head named the new owner behind it
        // (FOUND by a reader: it stood 118 km from the planet's edge). One that was a picture all the time went on through the
        // pause: it took the last pass.
        let stood_still = simulates | (dot.pose.universe_tick < last_pass);
        let paused = !counts_its_own & is_behind & stood_still;
        if paused {
            let oldest = pause.resumed_at.0.max((now.0 + 1).saturating_sub(bound));
            walker.stood(oldest - dot.pose.universe_tick.0);
            let read_last = (&mut dot.prev_offset, &mut dot.prev_at);
            let motion = (&mut dot.pose, read_last);
            stats.ticks_beside += beside.takes(motion, UniverseTick(oldest));
        }
        // ★ ITS WINDOW (F8-16a): the last tick that a thing which hands over steps to.
        let last_step = walker
            .hands_over
            .map_or(u64::MAX, |hands| hands.last_step(bound));
        // ★ THE GAP (§3.29 item 3): an arrival's first step here steps from its record's tick; ★ and so does the first
        // step of a walker that waited for its ground (rule W). ★ Any other walker takes the ticks that the universe went on
        // by in this tick (F8-16b, rule 3): none, one, or as many as its computer missed.
        let catching_up = walker.catches_up;
        let waited = walker.waited;
        // ★ The window bounds the ticks of a wait; the arrival's gap before it comes on top (F8-16a).
        let from = dot.pose.universe_tick;
        let before = waited.map_or(0, |wait| wait.before);
        let since = if counts_its_own | paused {
            from
        } else {
            last_pass
        };
        let gap = crate::stub::drive::Gap::of(since, now, bound + before);
        let steps = gap.steps.max(u64::from(gap.refused));
        if gap.refused & !counts_its_own {
            // ★ ITS COMPUTER HUNG FOR LONGER THAN THE WINDOW (F8-16b, rule 5): up to the tick before now the walker is beside
            // the body that holds it. It takes the step of now. One that hands over takes none, because its own window
            // ended in the hang: it stands at the seam from there on, and goes on with it. (FOUND by a control: it went on
            // beside the body up to now, and a ship at the seam took its own step of now, 50 m at 1 km/s.)
            let until = now.0 - 1;
            walker.stood(until.saturating_sub(from.0));
            let read_last = (&mut dot.prev_offset, &mut dot.prev_at);
            let motion = (&mut dot.pose, read_last);
            stats.ticks_beside += beside.takes(motion, UniverseTick(until));
        }
        (walker.catches_up, walker.waited) = (false, None);
        // ★ The gap of an arrival holds up to the tick in which this shard got it, and that one too, whatever the player held
        // in it; the ticks in which a walker waited for its lease hold up to the one before now. Each other step takes the
        // stick of its own tick (F8-16b, rule 6).
        let lease = [0, now.0.saturating_sub(1)][usize::from(paused)];
        let holds = if catching_up { now.0 } else { lease };
        let holds_to = waited.map_or(holds, |wait| wait.holds_to);
        let ambient = if home { &round } else { &open };
        let turned = walker.went_on.turns;
        let arrives = turned.unwrap_or(-ambient.turn.unwrap_or_default());
        let spin = if catching_up { arrives } else { DVec3::ZERO };
        // ★ AT THE SEAM (F8-16a; [`Intent::Hold`]): the realm that it leaves on its way up, or that it came down into.
        let at_the_seam = walker
            .hands_over
            .map_or(walker.went_on.at_the_seam, |hands| {
                hands.leaves_its_own(own)
            });
        // ★ THE WALLS OF THE SHIP THAT TAKES IT: of this realm itself, or of the child that it hands over into or that this
        // realm asked for it.
        let asked = progress.0.get(&dot.entity);
        let asked = asked.and_then(|crossing| crossing.latched_crossing);
        let into = walker.hands_over.map(|hands| hands.realm_at_the_seam());
        let into = into.or(asked.map(|asked| asked.to_realm));
        let into = into.filter(|child| children.flies_on_a_stick(*child));
        let ship = at_the_controls.then_some(config.realm).or(into);
        let walls = ship.and_then(|ship| regions.region_of(ship));
        let walls = walls.map(Walls::of);
        for j in 0..steps {
            let end = now.0 - (steps - 1 - j);
            if end > last_step {
                break;
            }
            let of_this_tick = said.iter().take_while(|(at, _)| at.0 <= end).count();
            dot.hears_all(said.drain(..of_this_tick).collect());
            let wanted = if end <= holds_to {
                Some(Intent::Hold)
            } else {
                wants(dot, end)
            };
            let Some(intent) = wanted else {
                continue; // it stated no stick until this tick
            };
            let is_stale = !dot.stick_is_held((local, UniverseTick(end)), life);
            stats.stale_stick_ticks += u64::from((intent != Intent::Hold) & is_stale);
            let realm = WalkerRealm {
                ambient,
                ground: ground.filter(|_| home),
                coming: coming.0 & home,
                instants: (
                    kinematics::secs_since_epoch(end.saturating_sub(1), tick_hz),
                    kinematics::secs_since_epoch(end, tick_hz),
                ),
                dt_s,
                catching_up,
                spin,
                at_the_seam,
            };
            let was = walls.and_then(|walls| walls.sees(dot, &placements.0));
            if walker_step(dot, intent, &realm).is_none() {
                break;
            }
            dot.pose.universe_tick = vd_core::UniverseTick(end);
            if let Some((walls, was)) = walls.zip(was) {
                walls.hold(dot, &was, &placements.0);
            }
        }
        let waits = dot.waits_for_ground();
        if !waits {
            dot.hears_all(std::mem::take(&mut said));
        }
        // The inputs of the ticks that it still owes wait on with it.
        late.put_back(*session, said);
        let walker = dot.walker.as_mut().expect("its own state landed");
        if waits {
            // ★ IT WAITS FOR ITS GROUND (rule W): an arrival goes on with its gap when its ground is here, ★ and a walker
            // that waited for its lease with the ticks since its realm resumed (F8-16b); any other walker took its last
            // step in this pass or in the one before it, or it had no stick until then, and that time is not caught up.
            // (★ CORRECTED, FOUND by reading: behind a hang the pass before is more than one tick ago.)
            stats.ground_waits += 1;
            walker.catches_up = catching_up;
            if !(catching_up | waited.is_some() | paused) {
                dot.pose.universe_tick = dot.pose.universe_tick.max(last_pass);
            }
            let earlier = waited.filter(|_| dot.pose.universe_tick == from);
            let behind = now.0.saturating_sub(dot.pose.universe_tick.0);
            walker.waited = Some(Missed {
                before: crate::stub::drive::Gap::before_the_wait(
                    earlier.map(|wait| wait.before),
                    behind,
                ),
                holds_to,
            });
        } else {
            if catching_up {
                gap.count(&mut stats);
                // ★ AT THE CONTROLS IT FLIES ON as long as the old picture can show its copy, within its window, which began
                // at the tick `from` that its record counts as. (★ CORRECTED, FOUND by a reader: it read the arrival's hold,
                // which the first input ends, and a client says one at each step.)
                let window_ends = from.0.saturating_add(bound);
                let last = window_ends.min(now.0 + COPY_TICKS + 1);
                walker.flies_until = at_the_controls.then_some(UniverseTick(last));
            }
            if at_the_controls {
                // It states no reach while it flies on: a reach fixes the edge of the copy at the seam where it stands
                // then. Behind its last tick it goes nowhere.
                let stands = walker.flies_until.is_some_and(|last| now >= last);
                walker.window_travel_m = stands.then_some(0.0);
                if stands {
                    walker.flies_until = None;
                    dot.pose.vel = DVec3::ZERO;
                }
            }
        }
        // ★ PAST ITS WINDOW IT STANDS AT THE SEAM (F8-16a; §3.124 item 4), at each tick, until the hand-over's end.
        if now.0 > last_step {
            dot.stands_at_the_seam(&placements.0, now);
        }
    }
}

/// ★ A WALKER SAYS WHERE IT IS AND WHERE IT WILL BE (rule W; [`tread_path`]), on the realm's own `ground`: each copy
/// that this shard steps (★ the source's copy of a hand-over too, `goes_on`), and each arrival that waits here for its
/// promote. Any other copy (a ghost of a walker that left, a copy whose state has not landed) reads no floor here.
fn tread_its_path(dot: &Dot, ground: Option<&dyn Ground>, goes_on: bool) {
    let reads = dot
        .walker
        .filter(|walker| dot.authority.simulates() | walker.catches_up | goes_on);
    if let (Some(ground), Some(walker)) = (ground, reads) {
        let at = dot
            .pose
            .pos
            .delta_m(vd_core::pose::LatticePos::ORIGIN, dot.pose.frame.tier());
        let own_m = shape_of(&walker.body).circumscribed_extent();
        tread_path(ground, at, dot.pose.vel, own_m);
    }
}

#[cfg(test)]
mod tests {
    use super::{shape_of, unit_stick};
    use vd_core::geometry::Boundary;
    use vd_core::glam::DVec3;
    use vd_core::occupant::HUMAN_BODY;

    #[test]
    fn the_walkers_shape_reaches_from_its_eye_to_its_feet_and_a_diagonal_stick_is_not_longer() {
        assert_eq!(
            shape_of(&HUMAN_BODY),
            Boundary::Aabb {
                half: DVec3::new(0.3, 1.8, 0.3)
            }
        );
        assert_eq!(
            unit_stick(DVec3::new(0.5, 0.0, 0.0)),
            DVec3::new(0.5, 0.0, 0.0)
        );
        let long = unit_stick(DVec3::new(1.0, 1.0, 0.0));
        assert!((long.length() - 1.0).abs() < 1.0e-15);
    }
}
