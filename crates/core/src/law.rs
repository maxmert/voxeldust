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
//! terms and the field's level part lighten it and hold the level sphere level, the ground pushes back what presses into it, and Byerlee's friction
//! holds it still against the slope; its pilot pushes up harder than the field pulls, and it lifts off.

use std::sync::Arc;

use glam::DVec3;

use crate::pose::RealmId;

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

/// ★ THE BODIES THAT HOLD THE THINGS OF A REALM, BY THE INSTANT (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2,
/// rule 5): seconds since the universe's epoch name them, each where the realm authors it then — opaque, as [`FieldFn`] is:
/// the composition root builds it from the masses that the field is made of.
#[derive(Clone)]
pub struct BodiesFn(pub Arc<dyn Fn(f64) -> Bodies + Send + Sync>);

impl BodiesFn {
    /// The bodies of the realm at `secs`.
    #[must_use]
    pub fn at(&self, secs: f64) -> Bodies {
        (self.0)(secs)
    }
}

impl std::fmt::Debug for BodiesFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BodiesFn(..)")
    }
}

/// ★ THE BODIES OF A REALM AT ONE INSTANT, as the question which of them holds a thing reads them ([`Bodies::holder`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Bodies(Vec<Body>);

/// One body: whose it is, its `G·M` (m³/s²), its centre in the realm's frame (metres), and the pull of the other bodies on it
/// there (m/s²).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Body {
    realm: RealmId,
    gm: f64,
    centre: DVec3,
    falls: DVec3,
}

impl Bodies {
    /// The bodies of one instant: each one's realm, its `G·M` (m³/s², more than nought) and its centre (metres). Each body
    /// asks each other one, once for the instant and not once for each thing.
    #[must_use]
    pub fn new(bodies: &[(RealmId, f64, DVec3)]) -> Bodies {
        let of = |(n, (realm, gm, centre)): (usize, &(RealmId, f64, DVec3))| {
            let others = bodies.iter().enumerate().filter(|(other, _)| *other != n);
            Body {
                realm: *realm,
                gm: *gm,
                centre: *centre,
                falls: others
                    .map(|(_, (_, gm, from))| point_mass_pull(*gm, *centre - *from))
                    .sum(),
            }
        };
        Bodies(bodies.iter().enumerate().map(of).collect())
    }

    /// ★ WHICH BODY HOLDS A THING AT `at`: the one in whose SPHERE OF INFLUENCE it is, by Laplace's definition. Seen from one
    /// body, a thing falls toward it by that body's pull, and the other bodies disturb that fall by the difference between
    /// their pull on the thing and their pull on the body. The body for which the disturbance is the smallest part of its own
    /// pull holds the thing. (Between two bodies the edge is where the two parts are equal: Cavallari et al. 2022, arXiv
    /// 2205.09340, eqs. 35 and 36.) `None` where there is no body.
    ///
    /// **Example.** A hull is 300 000 km from a planet like Earth, on the way to its moon. The star pulls the hull harder than
    /// the planet does, but it pulls the planet as hard, so the hull falls toward the planet: the planet holds it. 10 000 km
    /// from the moon the moon holds it.
    #[must_use]
    pub fn holder(&self, at: DVec3) -> Option<RealmId> {
        let pull = |body: &Body| point_mass_pull(body.gm, at - body.centre);
        let all: DVec3 = self.0.iter().map(pull).sum();
        let part = |body: &Body| {
            let disturbs = all - pull(body) - body.falls;
            (
                disturbs.length() * (at - body.centre).length_squared() / body.gm,
                body.realm,
            )
        };
        let least = self.0.iter().map(part).min_by(|a, b| a.0.total_cmp(&b.0));
        least.map(|(_, realm)| realm)
    }
}

/// ★ ONE `G·M` FOR ONE BODY (rulings PH-Q5, PH15): a body's standard gravitational parameter from its charter's `G·M`
/// word (whole m³/s², `vd_core::look::BodyCharter::gm_m3_s2`). The body's own realm and its parent both read it through
/// this one function, so the two sides of the realm's bound hold the same number, bit for bit. Exact up to 2⁵³ m³/s²;
/// above it the word is already the parent's `f64` (the floor of a number past 2⁵³ is the number), so it reads back
/// exactly too.
///
/// **Example.** The home planet's word, about 3.985 × 10¹⁴ m³/s². A hull that leaves the home planet's realm feels the
/// same pull of the planet from the planet's realm and from the star system.
#[must_use]
#[allow(clippy::cast_precision_loss)] // ★ exact: see the doc (a word past 2⁵³ came from an `f64`).
pub fn gm_of_word(gm_m3_s2: u64) -> f64 {
    gm_m3_s2 as f64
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

/// ★ THE TURNING FRAME'S TERMS (rulings B137 Q1, PH-Q2): the Coriolis `−2Ω×v` and the centrifugal `−Ω×(Ω×r)`, both
/// WHOLE. The sphere still stands as the level (B137 Q5's aim), but by the field, not by a fold: a body realm's field
/// carries the level part ([`level_pull`]) that holds its level sphere against the centrifugal's sideways part. A realm
/// with no level surface (a turning station) feels the whole centrifugal term, as it must. `turn` is the frame's angular
/// velocity in its OWN axes (as its parent tells it), `r` the point from the frame's centre, `v` the velocity in the
/// frame.
///
/// **Example.** A rock at rest on the home planet's equator feels `Ω²R` = 3.7 mm/s² outward; at 45° the term leans 1.9
/// mm/s² toward the equator, and the level part of the planet's field holds it. One dropped from rest 100 m up drifts east
/// by the Coriolis term as it falls.
#[must_use]
pub fn turning_terms(turn: DVec3, r: DVec3, v: DVec3) -> DVec3 {
    -2.0 * turn.cross(v) + centrifugal(turn, r)
}

/// ★ BYERLEE'S LAW (Byerlee 1978, "Friction of rocks", the rock-friction law measured across rock kinds): a shear stress of
/// 0.85 times the normal stress under 200 MPa. The stress under a hull or a foot is far below 200 MPa, so the ground states
/// the law's low-stress coefficient as its grip on every ground (ruling B144 item 2, as the cure of S1.6's downhill defect
/// amends it: the ground states its grip at a place; the owner's word "Proceed with the cure", 2026-12-13) until the
/// ground's substances state their own (the step 1 plan's §3.25 question 1a: after the first window session).
pub const BYERLEE_FRICTION_LOW_STRESS: f64 = 0.85;

/// How near its floor an occupant counts as touching it, metres: the world's finest ruler, the millimetre.
pub const CONTACT_SLOP_M: f64 = 1.0e-3;

/// ★ THE STEP OF THE FLOOR'S OWN NORMAL (the cure of S1.6's downhill defect, part B, B2; the step 1 plan's §3.25): the
/// floor's differences are read over one fine cell, 2⁻¹⁰ m.
pub const NORMAL_STEP_M: f64 = 1.0 / 1024.0;

/// ★ WHAT A FLOOR ANSWERS AT A PLACE (part B, B1): the radius the body's origin may not go under along the radial through
/// the place, the highest ground under the body there (the floor less how far the body reaches below its origin and its
/// clearance: what the floor's normal reads), and the grip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorAt {
    /// The floor's radius for the body's origin, metres from the frame's centre.
    pub floor_m: f64,
    /// The highest ground under the body, metres from the frame's centre.
    pub ground_m: f64,
    /// The friction coefficient there.
    pub mu: f64,
}

/// ★ ONE FLOOR (part B, B1): the floor under a body as a function of where its origin is. The touch test, the normal and
/// the put-back all read it, at the step's start and at its end.
pub trait ContactFloor {
    /// The floor for a body whose origin stands at `at` (metres from the frame's centre); `None` where it is not held.
    fn floor_at(&self, at: DVec3) -> Option<FloorAt>;

    /// ★ WHETHER A FLOOR THAT WAS READ HERE IS STILL ON ITS WAY (the physics track's F8-15d, rule W; the step 1 plan's
    /// §3.122): a host that reads its ground back from a disk answers from a coarser ground meanwhile. The step that
    /// read such a floor is not taken: the body waits, and takes it when its ground is here. A floor that is whole from
    /// its start is never on its way.
    ///
    /// **Example.** A crate on the home planet's plain wakes after an hour in which nobody was there. The planet's
    /// shard reads the plain's fine tile back in two ticks, and answers with the coarse rows meanwhile, 300 m higher.
    /// The crate's step waits for the two ticks, and the crate stays on its plain.
    fn comes(&self) -> bool {
        false
    }

    /// ★ WHETHER A BODY WHOSE ORIGIN STANDS AT `at` IS CLEAR OF ITS FLOOR (F8-17a, rule (k); rulings PH55 and PH83; the step 1 plan's §3.127): its
    /// floor there surely lies under it by more than [`CONTACT_SLOP_M`]. So nothing touches it there, and nobody reads the floor. A floor that
    /// does not know it says `false`, and is read.
    ///
    /// **Example.** A ship flies round the home planet. It is over the highest summit of the whole planet, so it is clear at every step, and the
    /// planet's shard reads no ground for it. A crate that lies on the plain is never clear.
    fn is_clear(&self, at: DVec3) -> bool {
        let _ = at;
        false
    }
}

/// A floor at one radius everywhere, with one grip: a sphere. Its normal is the radial.
///
/// **Example.** A hull's floor on a level plain of radius 6 345 335 m: `SphereFloor { floor_m: 6 345 335.0, mu: 0.85 }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereFloor {
    /// The floor's radius, metres from the frame's centre.
    pub floor_m: f64,
    /// The friction coefficient.
    pub mu: f64,
}

impl ContactFloor for SphereFloor {
    fn floor_at(&self, _: DVec3) -> Option<FloorAt> {
        Some(FloorAt {
            floor_m: self.floor_m,
            ground_m: self.floor_m,
            mu: self.mu,
        })
    }
}

/// ★ THE ONE TOUCH TEST (part B, B1): whether an origin at `at` touches a floor of radius `floor_m` (within
/// [`CONTACT_SLOP_M`]).
#[must_use]
pub fn touches_floor(at: DVec3, floor_m: f64) -> bool {
    at.length() <= floor_m + CONTACT_SLOP_M
}

/// ★ THE CONTACT AT A PLACE (part B, B2): the floor's read at `at` ([`contact_with`]); `None` where the floor is not held
/// there.
#[must_use]
pub fn contact_at(floor: &dyn ContactFloor, at: DVec3) -> Option<Contact> {
    floor.floor_at(at).map(|here| contact_with(floor, at, here))
}

/// ★ THE FLOOR'S OWN NORMAL (part B, B2): `n ∝ p̂ − ∇G`, with `∇G` the highest ground's forward differences along two
/// directions across the radial over [`NORMAL_STEP_M`] (two more reads; a difference whose read is not held counts as
/// level). On a round ground the differences are nought and the normal is the radial, bit for bit. `here` is the floor's
/// read at `at`. At the frame's very centre (no radial) a round floor's normal is nought: it presses nothing.
///
/// **Example.** A walker on a 30 % slope: the ground rises 0.3 mm over the step uphill, so the normal leans 16.7° from the
/// radial, away from the rise.
#[must_use]
pub fn contact_with(floor: &dyn ContactFloor, at: DVec3, here: FloorAt) -> Contact {
    let up = at.normalize_or_zero();
    let (e1, e2) = up.any_orthonormal_pair();
    let grade = |e: DVec3| {
        floor
            .floor_at(at + e * NORMAL_STEP_M)
            .map_or(0.0, |r| (r.ground_m - here.ground_m) / NORMAL_STEP_M)
    };
    let (g1, g2) = (grade(e1), grade(e2));
    let normal = if (g1 == 0.0) & (g2 == 0.0) {
        up
    } else {
        (up - e1 * g1 - e2 * g2).normalize()
    };
    Contact {
        floor_m: here.floor_m,
        up: normal,
        mu: here.mu,
    }
}

/// ★ A BODY ON ITS FLOOR FOR ONE STEP (part B, B3): its contact at the step's start place and the floor it reads again at
/// the step's end.
#[derive(Clone, Copy)]
pub struct OnFloor<'a> {
    /// The contact at the step's start place.
    pub start: Contact,
    /// The floor, read again at the end place.
    pub floor: &'a dyn ContactFloor,
}

/// The body at `origin + p` put onto the floor of the contact `c` along its normal (the gap along the normal); on a radial
/// normal exactly today's radial put-back, bit for bit.
fn onto(origin: DVec3, p: DVec3, c: &Contact) -> DVec3 {
    let at = origin + p;
    let up = at.normalize_or_zero();
    if c.up == up {
        up * c.floor_m - origin
    } else {
        p - c.up * ((at.length() - c.floor_m) * c.up.dot(up))
    }
}

/// ★ THE REST RULE'S TIME (ruling PH-Q11): a body rests after it passes the rest test for this long, seconds.
pub const REST_TIME_S: f64 = 1.0;

/// ★ THE REST RULE'S SPEED (ruling PH-Q11, derived): one fine cell (2⁻¹⁰ m) in the rule's time, m/s — 0.9765625 mm/s. A
/// body that the rule calls resting moves less than one fine cell in the rule's time.
pub const REST_SPEED_MPS: f64 = 1.0 / 1024.0 / REST_TIME_S;

/// Twice the rest speed on the record's velocity grid, a whole number: 2 × 976 562.5 nm/s.
const REST_SPEED_TWICE_UNITS: i128 = 1_953_125;

/// ★ SLOW ON THE RECORD (ruling PH-Q11): whether a record's velocity, in its whole units (nm/s), is under the rest speed —
/// `4·|v|² < 1 953 125²`, exact on the grid.
///
/// **Example.** 976 562 nm/s along one axis is slow; 976 563 nm/s is not. On the diagonal, (690 533, 690 533, 0) nm/s is
/// slow and (690 534, 690 534, 0) nm/s is not.
#[must_use]
pub fn slow_on_record(velocity: [i64; 3]) -> bool {
    // Saturating: three squares of the grid's largest number pass i128, and a body that fast is never slow.
    let square = velocity
        .iter()
        .map(|&c| i128::from(c) * i128::from(c))
        .fold(0_i128, i128::saturating_add);
    square.saturating_mul(4) < REST_SPEED_TWICE_UNITS * REST_SPEED_TWICE_UNITS
}

/// ★ THE SPIN UNDER THE REST SPEED (derived from ruling PH-Q11, not ruled): `|ω| × reach` under [`REST_SPEED_MPS`], so no
/// point of a body `reach_m` from its centre moves one fine cell in the rule's time.
///
/// **Example.** Hull 15's bound reaches 21.1 m, so it rests only under 4.6 × 10⁻⁵ rad/s.
#[must_use]
pub fn spin_slow(spin: DVec3, reach_m: f64) -> bool {
    spin.length() * reach_m < REST_SPEED_MPS
}

/// ★ COULOMB'S HOLD (the design §6.4, rest item 2): whether the contact holds a body against the acceleration `accel`
/// (everything but the contact: the field, the turning terms, the drag, its own push). The floor must press the body
/// (`−a·up > 0`), and the sideways part of `a` must be at most `μ` times that press.
///
/// **Example.** A hull on the home planet's floor at 45° feels 9.9 m/s² into the floor and no sideways part on the level:
/// held. A push of 9 m/s² along the ground is more than 0.85 × 9.9 = 8.4 m/s²: not held, it slides.
#[must_use]
pub fn held_by(contact: &Contact, accel: DVec3) -> bool {
    let press = -accel.dot(contact.up);
    let sideways = (accel + contact.up * press).length();
    (press > 0.0) & (sideways <= contact.mu * press)
}

/// ★ THE STEPS A BODY PASSES THE REST TEST IN A ROW TO REST (ruling PH-Q11): `⌈REST_TIME_S / dt⌉`, with `dt_s` the step's
/// length. Example: 50 at the game's 0.02 s.
#[must_use]
pub fn rest_steps(dt_s: f64) -> u32 {
    (REST_TIME_S / dt_s).ceil() as u32
}

/// ★ ONE STEP OF THE REST CLOCK (ruling PH-Q11): the count of passing steps in a row after this step, and whether the body
/// rests now. A step that fails sets the count to nought; the body rests at the end of its `need`-th passing step.
#[must_use]
pub fn rest_clock(count: u32, passes: bool, need: u32) -> (u32, bool) {
    let count = if passes { count.saturating_add(1) } else { 0 };
    (count, count >= need)
}

/// ★ THE ONE CONTACT: the radius from the frame's centre the occupant's own origin may not go under (its ground's highest
/// point under its footprint plus how far it reaches below its origin along the radial), the outward normal there (the
/// floor's own normal, [`contact_with`]: the radial on a round ground), and the friction coefficient.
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
/// not cover still slides). What lifts the occupant (its push beating the field) presses nothing, so nothing holds it.
///
/// ★ THE END READ (the cure of S1.6's downhill defect, part B, B3; the step 1 plan's §3.25): the step reads its floor at
/// its end place too.
/// - A body that ends under its floor goes back onto it along the end place's normal, and it loses its velocity into the
///   floor along that normal (on a round ground: today's radial put-back).
/// - ★ THE FOLLOW RULE. A body that touches its floor at the step's start, that the whole acceleration presses into the
///   floor (`−a·n > 0`), and that ends over its floor by no more than a free fall over the step (`½·(−a·p̂)·dt²`) goes onto
///   its floor along the end place's normal. It moves the place only, never the velocity. This is the crest's law step by
///   step: a body stays on a crest of curvature κ while `v²·κ ≤ g·cos θ`.
///
/// `pos` is the occupant's offset from `origin` (its berth's place in the frame) and stays one: the step adds to the
/// offset, never to the absolute point, so a body far out in a star system keeps every digit of its motion; the absolute
/// point `origin + pos` is read only against the floor. `accel` is everything but the contact (push, field, turning terms,
/// drag).
///
/// **Example.** A player walks down a 30 % slope at 1.4 m/s: the step runs along the slope's plane and ends on the floor,
/// so the player stays on the ground. At a ledge's brink the floor falls 10 m, the step ends far over it, and the player
/// falls.
#[must_use]
pub fn step_with_contact(
    origin: DVec3,
    pos: DVec3,
    vel: DVec3,
    accel: DVec3,
    on: Option<OnFloor<'_>>,
    dt_s: f64,
) -> (DVec3, DVec3) {
    let mut v = vel + accel * dt_s;
    let start = on.map(|f| f.start);
    let touching = start.is_some_and(|c| touches_floor(origin + pos, c.floor_m));
    if let Some(c) = start
        && touching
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
    let Some(f) = on else {
        return (p, v);
    };
    let at = origin + p;
    let Some(end) = f.floor.floor_at(at) else {
        return (p, v);
    };
    let gap = at.length() - end.floor_m;
    let fall = -0.5 * accel.dot(at.normalize_or_zero()) * dt_s * dt_s;
    let pressed = start.is_some_and(|c| -accel.dot(c.up) > 0.0);
    let under = gap < 0.0;
    let follows = touching & pressed & (gap > 0.0) & (gap <= fall);
    if under | follows {
        let c = contact_with(f.floor, at, end);
        p = onto(origin, p, &c);
        if under {
            v -= c.up * v.dot(c.up).min(0.0);
        }
    }
    (p, v)
}

/// ★ WHAT ONE OF AN OCCUPANT'S WAYS TO PUSH IS (ruling B145; the hull's rating shape): the hardest it pushes (m/s²) and the
/// speeds its stick reaches — `cruise_mps` at a full ordinary stick, `top_mps` at a full boost — facts of what it IS, carried
/// by the occupant unchanged between realms (B144).
///
/// **Example.** A human's legs: a 3 m/s² start, a 1.4 m/s walk, a 6 m/s run. The login EVA suit: 50 m/s², a 15 m/s
/// cruise, a 500 m/s boost.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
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

/// ★ WHAT A THING'S OWN PUSH CAN DO IN A WINDOW (the physics track's S1.9 part 3; the step 1 plan's §3.48 item 1): the
/// larger push of its actuators (the legs or the suit: one of them acts in a step), the larger of their top speeds, and
/// its body's take-off speed (the jump). A suit counts with its switch on or off: one press turns it on inside a window.
///
/// **Example.** A player with the human body and the login EVA suit: 50 m/s² (the suit's push), 500 m/s (the suit's
/// boost) and 2.906 m/s (the body's jump). The same player with no suit: 3 m/s², 6 m/s and 2.906 m/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Actuation {
    /// The larger push of its actuators, m/s².
    pub push_mps2: f64,
    /// The larger top speed of its actuators, m/s.
    pub top_mps: f64,
    /// Its body's take-off speed, m/s.
    pub kick_mps: f64,
}

/// ★ HOW FAR A THING CAN GO IN A WINDOW FROM ITS STATE NOW (the physics track's S1.9 part 3; the step 1 plan's §3.48 item
/// 1, the track's decision under PH30): a bound on the distance from its place now to any place it reaches in the next
/// `window_s` seconds, `(v + min(a·W, max(top − v, 0)) + kick + g·W) · W`.
/// - `speed_mps` (`v`) is its speed now. `pull_mps2` (`g`) is the size of the realm's effective pull at its place (the
///   field, the level part and the centrifugal term).
/// - Why it holds: an actuator moves the velocity toward a target no faster than its top, by at most its push in a step,
///   so it never lifts the speed past the larger of the speed and the top. The pull adds at most `g` each second. A jump
///   sets the speed along the up to the take-off speed, and a landing first takes the speed into the floor, so the speed
///   along the up stays under `kick + g·W`. The Coriolis term does no work. The floor, the friction and the drag only
///   slow the thing.
///
/// **Example.** A player with the login EVA suit walks at 1.4 m/s on the home planet's plain (9.8 m/s²). In the window of
/// 20 steps of the game (0.4 s) the player can go at most `(1.4 + 20 + 2.906 + 3.92) · 0.4` = 11.2904 m.
#[must_use]
pub fn window_travel_m(
    actuation: &Actuation,
    speed_mps: f64,
    pull_mps2: f64,
    window_s: f64,
) -> f64 {
    let gain = (actuation.push_mps2 * window_s).min((actuation.top_mps - speed_mps).max(0.0));
    (speed_mps + gain + actuation.kick_mps + pull_mps2 * window_s) * window_s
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

/// ★ THE LEGS' PUSH (ruling B145; the cure of S1.6's downhill defect, part C, the owner's answer to question 1: "Agree"):
/// only while the ground holds the occupant, only ALONG it (the tangent plane of the contact's normal).
/// - The legs HOLD THE SLOPE'S PULL FIRST (the other accelerations along the ground, reversed), and their rating
///   (`legs.push_mps2`) is the CHANGE OF SPEED along the ground toward the stick's pace.
/// - The whole push stays within the ground's grip, `μ` times what presses the occupant into it (a foot cannot push more
///   than its friction holds): where the hold and the change pass it, the hold comes first ([`hold_first`]).
/// - The stick's pace is a speed along the ground: the stick's level direction laid onto the ground's plane, its length
///   kept.
///
/// The legs' push IS the contact's friction while they stand on it.
///
/// **Example.** A player on the home planet stands on a 30 % slope and lets go of the stick: the legs hold the slope's
/// 2.8 m/s² and the player stands. Down the slope at a walk, the player stops in 24 steps, as on the flat.
#[must_use]
pub fn legs_push(
    legs: &Actuator,
    target: DVec3,
    vel: DVec3,
    other: DVec3,
    contact: &Contact,
    dt_s: f64,
) -> DVec3 {
    let n = contact.up;
    let along = |v: DVec3| v - n * v.dot(n);
    let grip = contact.mu * (-other.dot(n)).max(0.0);
    let change = (laid_on(target, n) - along(vel)) / dt_s;
    let length = change.length();
    let change = if length > legs.push_mps2 {
        change * (legs.push_mps2 / length)
    } else {
        change
    };
    hold_first(-along(other), change, grip)
}

/// ★ WHETHER THE FEET SLIDE (ruling PH29; the track's slide rule under PH30, NOT a published law; the step 1 plan's
/// §3.27 item 6): the speed along the floor (the tangent plane of the contact's normal `n`, as [`legs_push`] reads it)
/// passes the legs' top speed plus one step of their push. The margin keeps the legs' own run from sliding: a step of
/// their push never carries them past it. While the feet slide the legs push nothing, and the floor step's Coulomb
/// friction brakes the occupant at the ground's grip.
///
/// **Example.** A player touches down on the home planet's plain at 15 m/s along the ground. At the game's step (0.05 s)
/// the margin is 6 m/s plus 0.15 m/s: the feet slide, and the ground's grip brakes the player at 8.4 m/s² until the speed
/// falls under 6.15 m/s. Then the legs stop the player at their 3 m/s².
#[must_use]
pub fn feet_slide(legs: &Actuator, vel: DVec3, n: DVec3, dt_s: f64) -> bool {
    (vel - n * vel.dot(n)).length() > legs.top_mps + legs.push_mps2 * dt_s
}

/// ★ THE JUMP (ruling PH26 item 4; the track's decision under PH30, the step 1 plan's §3.27 item 5): the legs' push along
/// the occupant's `up` that brings its speed along `up` to the body's take-off speed in one step, given what else
/// accelerates it (`other`). The legs push and never pull: where the occupant already rises at the take-off speed or
/// faster, the push is nought. The push-off's own time is not modelled (registered).
///
/// **Example.** A player stands on the home planet's plain with the suit's switch off and presses `Space`. In one step
/// the legs push the player up at 2.906 m/s against the pull, and the player rises about 0.4 m.
#[must_use]
pub fn jump_push(take_off_mps: f64, vel: DVec3, other: DVec3, up: DVec3, dt_s: f64) -> DVec3 {
    up * ((take_off_mps - vel.dot(up)) / dt_s - other.dot(up)).max(0.0)
}

/// A velocity's direction laid onto the plane of the normal `n`, its length kept (nought where it stands along `n`).
fn laid_on(v: DVec3, n: DVec3) -> DVec3 {
    let flat = v - n * v.dot(n);
    let length = flat.length();
    if length > 0.0 {
        flat * (v.length() / length)
    } else {
        DVec3::ZERO
    }
}

/// ★ THE HOLD FIRST, THEN THE STICK (S1.6's suit, decision 2; the legs, part C): the push `hold + s·stick` with the largest
/// `s ≤ 1` that keeps it within `limit`. Where the hold alone passes the limit, the push is the hold scaled to the limit
/// (nought where the limit is nought).
fn hold_first(hold: DVec3, stick: DVec3, limit: f64) -> DVec3 {
    let whole = hold + stick;
    if whole.length() <= limit {
        return whole;
    }
    let held = hold.length();
    if held >= limit {
        return if held > 0.0 {
            hold * (limit / held)
        } else {
            DVec3::ZERO
        };
    }
    // `|hold + s·stick|² = limit²`: `a·s² + 2b·s + c = 0` with `c < 0`, so one root is positive; it is under one because
    // the whole want passes the limit. Each form below avoids the cancellation of its own sign of `b`.
    let a = stick.length_squared();
    let b = hold.dot(stick);
    let c = held * held - limit * limit;
    let root = (b * b - a * c).sqrt();
    let s = if b <= 0.0 {
        (root - b) / a
    } else {
        -c / (b + root)
    };
    hold + stick * s
}

/// ★ THE SUIT'S PUSH: ITS SOFTWARE HOLDS THE PULL FIRST (the physics track's S1.6, the step 1 plan's §3.24, decision 2;
/// RULED BY PH28: the hold-first is the suit's own, and it acts while the suit's switch is on). [`push_toward`] scales
/// the whole want, the hold included: a suit far from its target spends its rating in the stick's direction and sinks
/// under its realm's field while it ramps. This suit first holds what else accelerates it
/// (`hold = −other`) and spends the rest of its rating toward the stick's velocity: the push is `hold + s·stick` with the
/// largest `s ≤ 1` that keeps it within `limit_mps2` ([`hold_first`]). Where the pull alone passes the rating, the push is
/// the hold scaled to the rating. With nothing else acting (a vacuum) it is [`push_toward`], bit for bit.
///
/// **Example.** A player hovers 100 m over the home planet's plain and holds `Shift` and `W`: the stick asks 500 m/s, a
/// want of 25 000 m/s² in one step. The suit pushes 9.82 m/s² up against the pull and the rest of its 50 m/s² along the
/// ground, so the player keeps its height while it speeds up.
#[must_use]
pub fn suit_push(target: DVec3, vel: DVec3, other: DVec3, limit_mps2: f64, dt_s: f64) -> DVec3 {
    if other == DVec3::ZERO {
        return push_toward(target, vel, other, limit_mps2, dt_s);
    }
    hold_first(-other, (target - vel) / dt_s, limit_mps2)
}

// ★★ THE PHYSICS TRACK, STEP 1, SLICE S1.1 — THE RECORD AND THE SPLIT STEP (rulings PH2, PH-Q4;
// `docs/investigation/2026-12-11/physics_design.md` §3.3 and §5.1; the slices and the gates' tolerances:
// `docs/investigation/2026-12-12/physics_step1_plan.md`). The functions below are pure: no shard calls them yet (S1.4
// moves the parent's step onto them).

/// ★ THE RECORD'S PLACE GRID (ruling PH-Q4): a micrometre, as the offset inside the tiered coordinate's cell. The cell is
/// an integer, so the grid holds at any distance from the realm's centre (a bare `f64` holds a micrometre only to
/// 9 × 10⁹ m).
pub const RECORD_PLACE_UNITS_PER_M: f64 = 1.0e6;

/// ★ THE RECORD'S VELOCITY GRID (ruling PH-Q4): a nanometre per second. The told row's micrometre per second would round
/// away one drive unit (10⁻⁶ m/s²) held for one tick of 0.02 s (2 × 10⁻⁸ m/s), and it puts a hull at 400 km 1.2 m off
/// its orbit after one turn.
pub const RECORD_VELOCITY_UNITS_PER_MPS: f64 = 1.0e9;

/// The record's facing grid: a quaternion's component in units of 2⁻³⁰ (the told row's grid).
pub const RECORD_FACING_UNITS: f64 = 1_073_741_824.0;

/// The record's spin grid: a picoradian per second (the told row's grid).
pub const RECORD_SPIN_UNITS_PER_RADPS: f64 = 1.0e12;

/// ★ ONE NUMBER ONTO A RECORD'S GRID: ties go to even (ruling PH-Q4). Ties away from zero add speed at each tie, so an
/// orbit gains energy at each turn (MEASURED in the model on these grids, 256 turns at 400 km from 12 starts: every start
/// gains energy and the median start is 80–89 m off its path, against 3–10 m with ties to even). A number that is not
/// finite becomes nought, as on the told row: a record is never a panic.
///
/// **Example.** A hull's place offset of 2.5 µm reads 2 µm, and 3.5 µm reads 4 µm.
#[must_use]
pub fn on_record_grid(value: f64, units_per: f64) -> i64 {
    let scaled = (value * units_per).round_ties_even();
    if scaled.is_finite() { scaled as i64 } else { 0 }
}

/// ★ THE PLACE'S DRIFT THAT A COUNT OF WRITES ALLOWS (ruling PH40; its general form by ruling PH44, the step 1 plan's
/// §3.54). One write rounds each axis of a place onto the record's grid, so it moves the place by at most half a grid
/// unit on each axis. A coasting thing's statement stands at most this far off its true line on each axis, where
/// `writes` counts the seed's write, each step, each hop and each driven carrier's own writes (and the velocity's grid
/// adds [`record_velocity_bound_mps`] times the time).
///
/// **Example.** A crate of ore that stood on the grid coasts out of a hull's cargo bay for 157 steps: 157 writes, so it
/// stands at most 78.5 µm off its true line on each axis.
#[must_use]
#[allow(clippy::cast_precision_loss)] // ★ exact for any count under 2⁵³ writes (about 5.7 million years at 50 Hz).
pub fn record_drift_bound_m(writes: u64) -> f64 {
    writes as f64 * (0.5 / RECORD_PLACE_UNITS_PER_M)
}

/// ★ THE VELOCITY'S DRIFT THAT A COUNT OF WRITES ALLOWS (ruling PH44; the step 1 plan's §3.54). One write rounds each
/// axis of a velocity onto the record's grid, so it moves the velocity by at most half a grid unit on each axis.
///
/// **Example.** A loose thing seeded at 3.000 001 7 m/s and carried over one hop through a hull's row: three writes,
/// so its velocity is at most 1.5 nm/s off its true velocity on each axis, and after one minute that error has moved
/// it at most 90 nm.
#[must_use]
#[allow(clippy::cast_precision_loss)] // ★ exact for any count under 2⁵³ writes.
pub fn record_velocity_bound_mps(writes: u64) -> f64 {
    writes as f64 * (0.5 / RECORD_VELOCITY_UNITS_PER_MPS)
}

/// ★ A BODY'S MOTION ON THE RECORD'S GRIDS (ruling PH-Q4; the design's §3.3): the state at the end of a tick. The
/// integrator reads these grids, steps in `f64`, and writes the grids again, so a body's path does not depend on how long
/// it stayed in memory in a finer form. A crossing carries it (S1.9). Nothing stores it (`WHY_NO_POSITION` stands).
///
/// **Example.** A hull in orbit at 400 km over the home planet: its place is a cell of 2⁻¹⁰ m and an offset of whole
/// micrometres, its velocity whole nanometres per second, and the tick names the end of the step that wrote it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MotionRecord {
    /// The place's integer cell, in the realm's tier.
    pub cell: [i64; 3],
    /// The place's offset inside the cell, in [`RECORD_PLACE_UNITS_PER_M`].
    pub offset: [i64; 3],
    /// The velocity in the realm's frame, in [`RECORD_VELOCITY_UNITS_PER_MPS`].
    pub velocity: [i64; 3],
    /// The facing quaternion `[x, y, z, w]`, in [`RECORD_FACING_UNITS`].
    pub facing: [i32; 4],
    /// The spin in the realm's axes, in [`RECORD_SPIN_UNITS_PER_RADPS`].
    pub spin: [i64; 3],
    /// The tick at whose end the record stands (ruling PH-Q6: a crossing's gap is counted from it).
    pub tick: u64,
}

impl MotionRecord {
    /// The record of a body's motion: its place in the realm's tier, its velocity, facing and spin, at the end of `tick`.
    ///
    /// The place is rounded once and normalised again: an offset that rounds onto the cell's far edge belongs to the next
    /// cell. The result is canonical, so writing a record's own reading gives the same record.
    #[must_use]
    pub fn write(
        place: crate::pose::LatticePos,
        velocity: DVec3,
        facing: glam::DQuat,
        spin: DVec3,
        tier: crate::pose::Tier,
        tick: u64,
    ) -> MotionRecord {
        let on_place = |v: DVec3| {
            v.to_array()
                .map(|c| on_record_grid(c, RECORD_PLACE_UNITS_PER_M))
        };
        let first = place.normalize(tier);
        let snapped =
            crate::pose::LatticePos::at(first.cell(), off_place(on_place(first.offset())))
                .normalize(tier);
        MotionRecord {
            cell: snapped.cell().to_array(),
            offset: on_place(snapped.offset()),
            velocity: velocity
                .to_array()
                .map(|c| on_record_grid(c, RECORD_VELOCITY_UNITS_PER_MPS)),
            facing: [facing.x, facing.y, facing.z, facing.w]
                .map(|c| on_record_grid(c, RECORD_FACING_UNITS) as i32),
            spin: spin
                .to_array()
                .map(|c| on_record_grid(c, RECORD_SPIN_UNITS_PER_RADPS)),
            tick,
        }
    }

    /// The place, read back.
    #[must_use]
    pub fn place(&self) -> crate::pose::LatticePos {
        crate::pose::LatticePos::at(glam::I64Vec3::from_array(self.cell), off_place(self.offset))
    }

    /// The velocity, read back, m/s.
    #[must_use]
    pub fn velocity(&self) -> DVec3 {
        DVec3::from_array(
            self.velocity
                .map(|u| u as f64 / RECORD_VELOCITY_UNITS_PER_MPS),
        )
    }

    /// The facing, read back exactly as the grid holds it (the grid is a power of two, so writing the reading again
    /// gives the same record). Its length differs from one by at most about 2⁻³⁰: a user that turns a vector by it
    /// normalises it first.
    #[must_use]
    pub fn facing(&self) -> glam::DQuat {
        let f = self.facing.map(|u| f64::from(u) / RECORD_FACING_UNITS);
        glam::DQuat::from_xyzw(f[0], f[1], f[2], f[3])
    }

    /// The spin, read back, rad/s.
    #[must_use]
    pub fn spin(&self) -> DVec3 {
        DVec3::from_array(self.spin.map(|u| u as f64 / RECORD_SPIN_UNITS_PER_RADPS))
    }
}

/// A place offset on the record's grid, read back as metres.
fn off_place(units: [i64; 3]) -> DVec3 {
    DVec3::from_array(units.map(|u| u as f64 / RECORD_PLACE_UNITS_PER_M))
}

/// ★ THE CENTRIFUGAL TERM, WHOLE: `−Ω×(Ω×r)`, with `turn` the frame's angular velocity in its own axes (as its parent
/// tells it) and `r` the point from the frame's centre. The split step adds it in its kicks; the level part of the realm's
/// own field ([`level_pull`], read with the same turn) holds the level surface against its sideways part.
///
/// **Example.** A rock at rest on the home planet's equator: `Ω²R` = 3.7 mm/s² outward.
#[must_use]
pub fn centrifugal(turn: DVec3, r: DVec3) -> DVec3 {
    -turn.cross(turn.cross(r))
}

/// ★ THE CORIOLIS TERM AS A TURN OF THE VELOCITY over a time `h` (Boris 1970): `dv/dt = −2Ω×v` turns the velocity and
/// keeps its speed. Boris' form uses add, subtract, multiply and divide only, and it keeps the speed exactly; its angle
/// differs from the true one by the factor `(Ω·h)²/3` (2 × 10⁻¹⁴ on the home planet at half a tick). A frame with no turn
/// gives the velocity back unchanged.
///
/// **Example.** A walker who runs east at 6 m/s on the home planet's equator turns by `2Ω·h` = 4.8 × 10⁻⁷ rad in half a
/// tick, and keeps 6 m/s.
#[must_use]
pub fn coriolis_turn(turn: DVec3, v: DVec3, h: f64) -> DVec3 {
    // dv/dt = v × b with b = 2Ω. Boris: t = b·h/2 = Ω·h, s = 2t/(1 + |t|²), v' = v + v×t, v⁺ = v + v'×s.
    let t = turn * h;
    let s = t * (2.0 / (1.0 + t.length_squared()));
    let v_prime = v + v.cross(t);
    v + v_prime.cross(s)
}

/// ★ THE DRAG OVER A TIME `h`, EXACTLY: the solution of `du/dt = −k·|u|·u` along the velocity's own line,
/// `u(h) = u/(1 + k·|u|·h)`, with `k = ρ·C_d·A/(2m)` (1/m). It never turns a body round: an explicit step does, at
/// `k·|u|·dt` > 2. No drag (`k` = 0) gives the velocity back unchanged.
///
/// **Example.** A hull meets the sea at 300 m/s with `k` = 0.25 /m: after one tick of 0.02 s it moves at 120 m/s, the
/// same way.
#[must_use]
pub fn drag_over(v: DVec3, k: f64, h: f64) -> DVec3 {
    v / (1.0 + k * v.length() * h)
}

/// ★ THE DRAG OVER A TIME `h` IN A STEADY WIND, EXACTLY (ruling B403 in the split step): the solution of
/// `dv/dt = −k·|v − w|·(v − w)` for the air's velocity `w`, `v(h) = v/(1 + s) + w·(1 − 1/(1 + s))` with `s = k·|v − w|·h`
/// — [`drag_over`] on the velocity relative to the air. Still air (`w` = 0) gives [`drag_over`]'s value, no drag (`k` = 0)
/// gives the velocity back, and a drag past any finite number gives the wind's own velocity.
///
/// **Example.** A hull at rest in a 10 m/s wind with `k` = 1.2 × 10⁻⁴ /m: after 1 s it moves downwind at 0.012 m/s.
#[must_use]
pub fn drag_over_in(v: DVec3, w: DVec3, k: f64, h: f64) -> DVec3 {
    let s = k * (v - w).length() * h;
    v / (1.0 + s) + w * (1.0 - 1.0 / (1.0 + s))
}

/// ★ WHAT A REALM GIVES ITS SPLIT STEP (the design's §3.1 and §5.1): the accelerations that depend on the place, the
/// frame's turn and the drag. The composition root builds them from the realm's told facts; the step never names a planet,
/// a hull or a station (HR3).
#[derive(Clone, Copy)]
pub struct LoneFacts<'a> {
    /// The realm's field and the body's own push at a point (metres from the frame's centre) and an instant (seconds),
    /// m/s². The frame's terms are not in it: the step adds them from `turn`.
    pub accel_at: &'a dyn Fn(DVec3, f64) -> DVec3,
    /// The frame's angular velocity in its own axes, rad/s (nought for a frame that does not turn).
    pub turn: DVec3,
    /// The drag's `k = ρ·C_d·A/(2m)`, 1/m (nought in a vacuum or for a body whose facts have not landed).
    pub drag_k: f64,
    /// ★ The air's velocity in the frame (its wind; W4.4, ruling B403), m/s: the drag acts on the velocity relative to it.
    /// Nought in still air or a vacuum. The drag's `k` and the wind hold over the whole step: the caller reads its air once.
    pub wind: DVec3,
}

/// ★ ONE STEP OF A BODY THAT IS ALONE (ruling PH2: our code moves it; the design's §5.1): a symmetric split, each part by
/// its exact solution — half a kick by the place's accelerations (`accel_at` and the whole centrifugal term), half the
/// Coriolis turn, half the drag, the drift, then the drag, the turn and the kick again at the new place and the tick's end.
/// The step is second order (MEASURED in the model: 7.83 mm after one orbit at the tick, 1.99 mm at half the tick). Its
/// turn and its drag are exact, so no turn rate and no drag makes it unstable. It reads the field twice a tick.
///
/// `pos` is the body's offset from `origin` (its anchor in the frame) and stays one; the field is read at `origin + pos`.
/// `t0` is the instant at the tick's start, `dt` the tick's length. A body that something touches is not stepped here:
/// before step 3 the radial floor holds it ([`step_with_contact`]); from step 3 the engine does.
///
/// **Example.** A hull 100 m over the home planet's sea at the equator, at rest in the planet's frame, falls to the sea
/// in 4.496715 s and lands 7.26 mm east of the point under its start.
#[must_use]
pub fn split_step(
    facts: &LoneFacts<'_>,
    origin: DVec3,
    pos: DVec3,
    vel: DVec3,
    t0: f64,
    dt: f64,
) -> (DVec3, DVec3) {
    split_step_between(facts, origin, pos, vel, (t0, t0 + dt), dt)
}

/// ★ [`split_step`] BETWEEN TWO INSTANTS OF THE CLOCK (S1.4): the kicks read the accelerations at `t0` and at `t1`; the
/// turns, the drag and the drift run over `dt`. A realm whose time runs faster than its clock (the shard's time factor)
/// steps its bodies over the longer `dt` and reads its field at the clock's own instants: the time factor dilates the
/// step, never the clock. With `t1 = t0 + dt` it is [`split_step`], bit for bit.
///
/// **Example.** A shard at a time factor of 2 steps a hull over 0.04 s each tick, and reads the planet's field at the
/// tick's two instants, 0.02 s apart.
#[must_use]
pub fn split_step_between(
    facts: &LoneFacts<'_>,
    origin: DVec3,
    pos: DVec3,
    vel: DVec3,
    (t0, t1): (f64, f64),
    dt: f64,
) -> (DVec3, DVec3) {
    let h = 0.5 * dt;
    let kick = |p: DVec3, t: f64| {
        let at = origin + p;
        ((facts.accel_at)(at, t) + centrifugal(facts.turn, at)) * h
    };
    let v = vel + kick(pos, t0);
    let v = drag_over_in(coriolis_turn(facts.turn, v, h), facts.wind, facts.drag_k, h);
    let p = pos + v * dt;
    let v = coriolis_turn(facts.turn, drag_over_in(v, facts.wind, facts.drag_k, h), h);
    (p, v + kick(p, t1))
}

/// ★ THE LEVEL PART OF A TURNING BODY'S FIELD (ruling PH-Q2; the design's §4.2): the one quadrupole part of the body's
/// own mass that makes a sphere of radius `r0` a level surface under the whole centrifugal term —
/// `a₂ = Ω²·r₀·(r₀/r)⁴·[s·ω̂ − ½·(5s² − 1)·r̂]`, `s = r̂·ω̂`, the gradient of `V₂ = −(Ω²·r₀⁵/3)·P₂(s)/r³`. It is
/// Clairaut's normal field of a level surface with no flattening (`J₂ = −m/3`), exact for a sphere. `r0` is the sphere on
/// which water rests (the realm's stated sea, or its datum on a dry body). A frame with no turn, and the centre itself,
/// give nought.
///
/// **Example.** On the home planet's sea (`r₀` = 6 345 330 m) the pull, the whole centrifugal term and this part are
/// radial together to 10⁻¹⁵ m/s²; at the realm's bound (30 127 km) this part is at most 7.3 × 10⁻⁶ m/s².
#[must_use]
pub fn level_pull(turn: DVec3, r0: f64, r: DVec3) -> DVec3 {
    let d = r.length();
    if d > 0.0 {
        let up = r / d;
        let axis = turn.normalize_or_zero();
        let s = up.dot(axis);
        // The powers as products: the same bytes on every host (no library power).
        let q = r0 / d;
        let q2 = q * q;
        turn.length_squared() * r0 * (q2 * q2) * (axis * s - up * (0.5 * (5.0 * s * s - 1.0)))
    } else {
        DVec3::ZERO
    }
}

/// The potential of [`level_pull`]: `V₂ = −(Ω²·r₀⁵/3)·P₂(s)/r³` (J/kg); nought at the centre and in a frame with no
/// turn. The orbit's gate reads the energy with it.
#[must_use]
pub fn level_potential(turn: DVec3, r0: f64, r: DVec3) -> f64 {
    let d = r.length();
    if d > 0.0 {
        let s = (r / d).dot(turn.normalize_or_zero());
        // `Ω²·r₀⁵/r³` as `Ω²·r₀²·(r₀/r)³`: products only, and no number near 10³⁴.
        let q = r0 / d;
        -(turn.length_squared() * r0 * r0 / 3.0) * (q * q * q) * 0.5 * (3.0 * s * s - 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GM_HOME: f64 = 9.818 * 6.4e6 * 6.4e6;

    /// A floor that is whole from its start is never on its way (F8-15d, rule W: the trait's own answer).
    #[test]
    fn a_floor_that_is_whole_from_its_start_is_never_on_its_way() {
        let sphere = SphereFloor {
            floor_m: 6.4e6,
            mu: 0.85,
        };
        assert!(sphere.floor_at(DVec3::X).is_some());
        assert!(!sphere.comes());
    }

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

    /// ★ F8-16b, rule 5: the sphere of influence, with the numbers of the Sun, Earth and the Moon (metres, m³/s²). Its edge
    /// round Earth stands about 0.8 to 0.93 million km out, by the direction (Laplace's `R·(m/M)^(2/5)` is 0.925).
    #[test]
    fn a_thing_is_held_by_the_body_in_whose_sphere_of_influence_it_is() {
        let (sun, earth, moon) = (1.327_124_4e20, 3.986_004_4e14, 4.904_869_5e12);
        let earth_at = DVec3::new(1.495_978_7e11, 0.0, 0.0);
        let moon_at = earth_at + DVec3::new(0.0, 3.844e8, 0.0);
        let (star, planet, satellite) = (RealmId::Star(7), RealmId::Planet(3), RealmId::Planet(31));
        let bodies = [
            (star, sun, DVec3::ZERO),
            (planet, earth, earth_at),
            (satellite, moon, moon_at),
        ];
        let sky = Bodies::new(&bodies);
        let holds = |at: DVec3| sky.holder(at);
        let beside = |at: DVec3, m: f64, toward: DVec3| holds(at + toward * m);
        // Low over Earth; halfway to the Moon, where the Sun pulls harder than Earth; near the Moon; between the planets.
        assert_eq!(beside(earth_at, 6.6e6, DVec3::Z), Some(planet));
        assert_eq!(beside(earth_at, 3.0e8, DVec3::NEG_Y), Some(planet));
        assert_eq!(beside(moon_at, 1.0e7, DVec3::Z), Some(satellite));
        assert_eq!(beside(DVec3::ZERO, 2.2e11, DVec3::Y), Some(star));
        // The edge toward the Sun and across.
        let edge = |toward: DVec3| {
            let steps = (1..200).map(|n| f64::from(n) * 1.0e7);
            let first = steps
                .clone()
                .find(|m| beside(earth_at, *m, toward) == Some(star));
            first.unwrap_or(0.0)
        };
        let (sunward, across) = (edge(DVec3::NEG_X), edge(DVec3::Z));
        assert!((7.0e8..9.0e8).contains(&sunward), "{sunward}");
        assert!((8.5e8..1.0e9).contains(&across), "{across}");
        // A thing at a body's own centre, a lone body, and no body.
        assert_eq!(holds(DVec3::ZERO), Some(star));
        assert_eq!(Bodies::new(&bodies[1..2]).holder(DVec3::X), Some(planet));
        assert_eq!(Bodies::new(&[]).holder(DVec3::X), None);
        let of_the_sky = sky.clone();
        let sky_at = BodiesFn(Arc::new(move |_| of_the_sky.clone()));
        assert_eq!(sky_at.at(1.0), sky);
        assert_eq!(format!("{sky_at:?}"), "BodiesFn(..)");
    }

    /// ★ PH15: a body's `G·M` is its charter's word read back exactly — a whole number under 2⁵³, and a number past 2⁵³
    /// that an `f64` floored to itself — and its pull at a radius is that number over the radius squared.
    #[test]
    fn a_bodys_gm_is_its_word_read_back_exactly() {
        let gm = gm_of_word(398_600_441_800_000);
        assert_eq!(gm.to_bits(), 398_600_441_800_000.0_f64.to_bits());
        let at = DVec3::new(0.0, 6.4e6, 0.0);
        let expected = DVec3::new(0.0, -gm / (6.4e6 * 6.4e6), 0.0);
        assert!((point_mass_pull(gm, at) - expected).length() < 1.0e-12);
        // A word past 2⁵³: the floor of a giant's `G × mass` is the `f64` itself, and it reads back to the same bits.
        let giant = 1.266_865_349e17_f64.floor();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // a positive whole number under 2⁶⁴
        let word = giant as u64;
        assert_eq!(gm_of_word(word).to_bits(), giant.to_bits());
        assert_eq!(
            gm_of_word(0),
            0.0,
            "a body that states no mass states no pull"
        );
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
    fn the_turning_terms_are_the_whole_centrifugal_and_the_whole_coriolis() {
        let turn = DVec3::new(0.0, 0.0, 2.42e-5);
        // At rest on the equator: Ω²R outward, nothing sideways.
        let r = DVec3::new(6.4e6, 0.0, 0.0);
        let a = turning_terms(turn, r, DVec3::ZERO);
        assert!((a - DVec3::new(2.42e-5 * 2.42e-5 * 6.4e6, 0.0, 0.0)).length() < 1.0e-15);
        // At 45° the whole centrifugal points away from the axis (PH-Q2: no fold); the level part of a body's field
        // holds the level sphere against its sideways part.
        let r45 = DVec3::new(1.0, 0.0, 1.0).normalize() * 6.4e6;
        let a45 = turning_terms(turn, r45, DVec3::ZERO);
        assert_eq!(a45, centrifugal(turn, r45));
        assert_eq!(a45.z, 0.0, "away from the axis: {a45}");
        let off_axis = 6.4e6 * std::f64::consts::FRAC_1_SQRT_2;
        assert!((a45.x - 2.42e-5 * 2.42e-5 * off_axis).abs() < 1.0e-15);
        // Moving east at 100 m/s on the equator: the Coriolis lifts.
        let east = turning_terms(turn, r, DVec3::new(0.0, 100.0, 0.0)) - a;
        assert!((east - DVec3::new(2.0 * 2.42e-5 * 100.0, 0.0, 0.0)).length() < 1.0e-15);
        // A frame with no turn has no terms; a point at the centre has no centrifugal.
        assert_eq!(turning_terms(DVec3::ZERO, r, DVec3::X), DVec3::ZERO);
        assert_eq!(turning_terms(turn, DVec3::ZERO, DVec3::ZERO), DVec3::ZERO);
    }

    /// ★ G-REST item 4 (S1.5; the plan §3.23): the rest test's two numbers, exact on the record's grid, and the clock.
    #[test]
    fn g_rest_the_rest_rules_two_numbers_are_exact_on_the_record() {
        // The constant is the rule's speed on the velocity grid, doubled: 2 × (1/1024 m/s) × 10⁹ nm per m.
        assert_eq!(
            REST_SPEED_TWICE_UNITS as f64,
            2.0 * REST_SPEED_MPS * RECORD_VELOCITY_UNITS_PER_MPS
        );
        assert!(slow_on_record([976_562, 0, 0]));
        assert!(!slow_on_record([976_563, 0, 0]));
        assert!(slow_on_record([0, 0, -976_562]));
        assert!(!slow_on_record([0, -976_563, 0]));
        assert!(slow_on_record([690_533, 690_533, 0]));
        assert!(!slow_on_record([690_534, 690_534, 0]));
        assert!(slow_on_record([0, 0, 0]));
        // No overflow at the grid's ends.
        assert!(!slow_on_record([i64::MIN, i64::MAX, i64::MIN]));
        // N passing steps in a row rest at the N-th; N − 1 do not; a failing step sets the count to nought.
        assert_eq!(rest_steps(0.02), 50);
        assert_eq!(rest_steps(0.05), 20);
        assert_eq!(rest_steps(0.01), 100);
        let need = rest_steps(0.02);
        let mut count = 0;
        for step in 1..need {
            let (c, rests) = rest_clock(count, true, need);
            assert!(!rests, "step {step} rests too early");
            count = c;
        }
        assert_eq!(count, need - 1);
        assert_eq!(rest_clock(count, true, need), (need, true));
        assert_eq!(rest_clock(count, false, need), (0, false));
        assert_eq!(rest_clock(u32::MAX, true, need), (u32::MAX, true));
        // The spin: hull 15's reach of 21.1 m rests under 4.6 × 10⁻⁵ rad/s.
        let reach = DVec3::new(6.0, 3.0, 20.0).length();
        assert!(spin_slow(DVec3::new(0.0, 4.6e-5, 0.0), reach));
        assert!(!spin_slow(DVec3::new(0.0, 4.7e-5, 0.0), reach));
    }

    /// ★ COULOMB'S HOLD (S1.5): the floor holds what presses it within `μ` of its press, and nothing that lifts the body.
    #[test]
    fn coulombs_hold_holds_a_pressed_body_within_its_friction() {
        let floor = Contact {
            floor_m: 1.0,
            up: DVec3::Y,
            mu: BYERLEE_FRICTION_LOW_STRESS,
        };
        assert!(held_by(&floor, DVec3::new(0.0, -9.9, 0.0)));
        assert!(held_by(&floor, DVec3::new(8.4, -9.9, 0.0)));
        assert!(!held_by(&floor, DVec3::new(9.0, -9.9, 0.0)));
        assert!(!held_by(&floor, DVec3::new(0.0, 0.0, 0.0)));
        assert!(!held_by(&floor, DVec3::new(0.0, 1.0, 0.0)));
    }

    #[test]
    fn the_contact_holds_a_resting_body_and_lets_a_pushed_one_go() {
        let up = DVec3::Z;
        let floor = 6.4e6;
        let sphere = SphereFloor {
            floor_m: floor,
            mu: BYERLEE_FRICTION_LOW_STRESS,
        };
        let c = Some(OnFloor {
            start: Contact {
                floor_m: floor,
                up,
                mu: BYERLEE_FRICTION_LOW_STRESS,
            },
            floor: &sphere,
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

    /// A floor over the pole `+Z` whose radius is `base − grade·x + bend·x²` (metres along the frame's `x`), with no
    /// grip; it answers nothing past `held_to` along `x`.
    struct Curved {
        base: f64,
        grade: f64,
        bend: f64,
        held_to: f64,
    }

    impl ContactFloor for Curved {
        fn floor_at(&self, at: DVec3) -> Option<FloorAt> {
            let r = self.base - self.grade * at.x + self.bend * at.x * at.x;
            (at.x <= self.held_to).then_some(FloorAt {
                floor_m: r,
                ground_m: r,
                mu: 0.0,
            })
        }
    }

    /// A floor that answers only at one place.
    struct OnlyAt(DVec3);

    impl ContactFloor for OnlyAt {
        fn floor_at(&self, at: DVec3) -> Option<FloorAt> {
            (at == self.0).then_some(FloorAt {
                floor_m: at.length(),
                ground_m: at.length(),
                mu: 0.0,
            })
        }
    }

    /// ★ THE ONE FLOOR (the cure of S1.6's downhill defect, part B; the step 1 plan's §3.25): the floor's own normal by its
    /// differences, a missing read counted as level, the end read's put-back along the end's normal (the velocity into the
    /// floor removed under it, untouched by the follow rule), and a floor the end place cannot read.
    #[test]
    fn the_floor_reads_its_own_normal_and_the_step_follows_it_or_is_put_back_along_it() {
        let base = 6.4e6;
        let at = DVec3::Z * base;
        let ramp = |bend: f64, held_to: f64| Curved {
            base,
            grade: 0.3,
            bend,
            held_to,
        };
        // The normal leans away from the rise: the floor rises toward −x, so it leans toward +x.
        let plane = ramp(0.0, f64::INFINITY);
        let c = contact_at(&plane, at).expect("held");
        assert!(
            (c.up - DVec3::new(0.3, 0.0, 1.0).normalize()).length() < 1.0e-6,
            "{}",
            c.up
        );
        assert_eq!(c.floor_m, base);
        // A floor with no read beside the place: level, the radial.
        assert_eq!(contact_at(&OnlyAt(at), at).expect("held").up, DVec3::Z);
        assert_eq!(contact_at(&OnlyAt(at), DVec3::X), None);
        // A body slides down a floor that bends over (a crest): the step ends over the floor within a free fall's drop, and
        // the follow rule puts it back along the end's normal; the velocity is the free step's, bit for bit.
        let g = DVec3::new(0.0, 0.0, -9.818);
        let down = DVec3::new(1.0, 0.0, -0.3).normalize() * 2.0;
        let crest = ramp(-0.5, f64::INFINITY);
        let unread = ramp(-0.5, 0.01);
        fn on<'a>(floor: &'a dyn ContactFloor, at: DVec3) -> Option<OnFloor<'a>> {
            Some(OnFloor {
                start: contact_at(floor, at).expect("held"),
                floor,
            })
        }
        let (p, v) = step_with_contact(DVec3::ZERO, at, down, g, on(&crest, at), 0.02);
        let (p_free, v_free) = step_with_contact(DVec3::ZERO, at, down, g, on(&unread, at), 0.02);
        let gap = p_free.length() - crest.floor_at(p_free).expect("held").floor_m;
        assert!((gap > 0.0) & (gap < 0.5 * 9.818 * 0.02 * 0.02), "{gap}");
        assert_eq!(v, v_free, "the follow rule moves the place only");
        assert!((p.length() - crest.floor_at(p).expect("held").floor_m).abs() < 1.0e-6);
        // A floor that bends up (a valley): the step ends under it, goes back onto it along the normal read at the end
        // place, and loses its velocity into it along that normal.
        let valley = ramp(2.0, f64::INFINITY);
        let (p, v) = step_with_contact(DVec3::ZERO, at, down, g, on(&valley, at), 0.02);
        let (p_free, _) =
            step_with_contact(DVec3::ZERO, at, down, g, on(&ramp(2.0, 0.01), at), 0.02);
        let end = contact_at(&valley, p_free).expect("held");
        assert!(
            p_free.length() < end.floor_m,
            "the free step ends under the valley's floor"
        );
        assert!((p.length() - valley.floor_at(p).expect("held").floor_m).abs() < 1.0e-6);
        assert!(v.dot(end.up).abs() < 1.0e-12, "{}", v.dot(end.up));
        // The legs' target straight along the floor's normal lies on no direction of the ground: no push.
        let flat = Contact {
            floor_m: base,
            up: DVec3::Z,
            mu: BYERLEE_FRICTION_LOW_STRESS,
        };
        assert_eq!(
            legs_push(&LEGS, DVec3::Z * 1.4, DVec3::ZERO, g, &flat, 0.02),
            DVec3::ZERO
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

    /// ★ PH29's slide rule: the feet slide only past the legs' top speed plus one step of their push, along the floor.
    #[test]
    fn the_feet_slide_only_past_the_legs_top_and_one_step_of_their_push_along_the_floor() {
        let n = DVec3::Z;
        // The margin at 0.02 s is 6.06 m/s.
        assert!(!feet_slide(&LEGS, DVec3::new(6.059, 0.0, 0.0), n, 0.02));
        assert!(feet_slide(&LEGS, DVec3::new(6.061, 0.0, 0.0), n, 0.02));
        // At 0.05 s the margin is 6.15 m/s.
        assert!(!feet_slide(&LEGS, DVec3::new(6.1, 0.0, 0.0), n, 0.05));
        // The speed along the normal is not a speed over the floor.
        assert!(!feet_slide(&LEGS, DVec3::new(0.0, 0.0, -50.0), n, 0.02));
    }

    /// ★ The jump: one step brings the speed along the up to the take-off speed; the legs never pull down.
    #[test]
    fn the_jump_reaches_its_take_off_speed_in_one_step_and_never_pulls() {
        let (up, g, dt) = (DVec3::Z, DVec3::new(0.0, 0.0, -9.894), 0.02);
        let push = jump_push(2.906, DVec3::new(1.4, 0.0, 0.0), g, up, dt);
        let after = DVec3::new(1.4, 0.0, 0.0) + (push + g) * dt;
        assert!((after.dot(up) - 2.906).abs() < 1.0e-12, "{after}");
        assert_eq!(push.x, 0.0);
        // Already rising faster than the take-off: nought.
        assert_eq!(
            jump_push(2.906, DVec3::new(0.0, 0.0, 10.0), DVec3::ZERO, up, dt),
            DVec3::ZERO
        );
    }

    #[test]
    fn the_suit_holds_the_pull_first_and_spends_the_rest_toward_the_stick() {
        let g = DVec3::new(0.0, 0.0, -9.818);
        // In a vacuum the suit's push is `push_toward`, bit for bit: far, near and at the target.
        for (target, vel) in [
            (SUIT.target(DVec3::X, true), DVec3::ZERO),
            (DVec3::new(0.3, -0.2, 0.1), DVec3::new(0.29, -0.2, 0.1)),
            (DVec3::new(15.0, 0.0, 0.0), DVec3::new(15.0, 0.0, 0.0)),
        ] {
            assert_eq!(
                suit_push(target, vel, DVec3::ZERO, SUIT.push_mps2, 0.02),
                push_toward(target, vel, DVec3::ZERO, SUIT.push_mps2, 0.02)
            );
        }
        // A near target under a pull: the whole want, as `push_toward` gives it.
        let near = DVec3::new(0.01, 0.0, 0.0);
        assert_eq!(
            suit_push(near, DVec3::ZERO, g, SUIT.push_mps2, 0.02),
            push_toward(near, DVec3::ZERO, g, SUIT.push_mps2, 0.02)
        );
        // A boost along the ground under the pull: the pull held exactly, the rest along the stick, the push at the
        // rating (`push_toward` would sink: its vertical part is the want's share).
        let along = suit_push(
            SUIT.target(DVec3::X, true),
            DVec3::ZERO,
            g,
            SUIT.push_mps2,
            0.02,
        );
        assert!((along.z + g.z).abs() < 1.0e-12, "the pull held: {along}");
        assert!((along.length() - SUIT.push_mps2).abs() < 1.0e-9);
        assert!(along.x > 0.0 && along.y == 0.0);
        let sinks = push_toward(
            SUIT.target(DVec3::X, true),
            DVec3::ZERO,
            g,
            SUIT.push_mps2,
            0.02,
        );
        assert!(sinks.z + g.z < -9.0, "the plain rated push sinks: {sinks}");
        // A boost up and a boost down: both at the rating, both with the hold inside.
        for dir in [DVec3::Z, -DVec3::Z, DVec3::new(0.6, 0.0, 0.8)] {
            let push = suit_push(SUIT.target(dir, true), DVec3::ZERO, g, SUIT.push_mps2, 0.02);
            assert!(
                (push.length() - SUIT.push_mps2).abs() < 1.0e-9,
                "{dir}: {push}"
            );
            let toward = push + g;
            assert!(toward.normalize().dot(dir) > 1.0 - 1.0e-12, "{dir}: {push}");
        }
        // A pull past the rating: the hold scaled to the rating, whatever the stick asks.
        let heavy = DVec3::new(0.0, 0.0, -80.0);
        let push = suit_push(DVec3::X * 15.0, DVec3::ZERO, heavy, SUIT.push_mps2, 0.02);
        assert_eq!(push, DVec3::new(0.0, 0.0, SUIT.push_mps2));
    }

    // ★ THE RECORD AND THE SPLIT STEP'S UNITS (S1.1). The gates with known answers (G-FALL, G-CORIOLIS, G-DRAG,
    // G-ROUND, G-STEP, G-ORBIT) are in `crates/core/tests/physics_step1_gates.rs`.

    #[test]
    fn a_tie_goes_to_even_on_both_grids_and_a_number_that_is_not_finite_writes_nought() {
        // Exact ties: each product below is exactly k + ½ (the premise is asserted first).
        for (value, units, tie, even) in [
            (0.5e-6, RECORD_PLACE_UNITS_PER_M, 0.5, 0),
            (1.5e-6, RECORD_PLACE_UNITS_PER_M, 1.5, 2),
            (2.5e-6, RECORD_PLACE_UNITS_PER_M, 2.5, 2),
            (976.5e-6, RECORD_PLACE_UNITS_PER_M, 976.5, 976),
            (0.5e-9, RECORD_VELOCITY_UNITS_PER_MPS, 0.5, 0),
            (3.5e-9, RECORD_VELOCITY_UNITS_PER_MPS, 3.5, 4),
            (
                7_600.000_000_002_5,
                RECORD_VELOCITY_UNITS_PER_MPS,
                7_600_000_000_002.5,
                7_600_000_000_002,
            ),
        ] {
            assert_eq!(value * units, tie);
            assert_eq!(on_record_grid(value, units), even);
            assert_eq!(on_record_grid(-value, units), -even);
        }
        assert_eq!(on_record_grid(f64::NAN, RECORD_PLACE_UNITS_PER_M), 0);
        assert_eq!(
            on_record_grid(f64::INFINITY, RECORD_VELOCITY_UNITS_PER_MPS),
            0
        );
    }

    /// ★ PH44 (the step 1 plan's §3.54): the bound that a count of writes allows is half a grid unit a write, read from
    /// the grids' own constants, and one write of a place stays within it on each axis, the cell's far edge included.
    #[test]
    fn a_count_of_writes_allows_half_a_grid_unit_a_write_and_one_write_stays_within_it() {
        use crate::pose::{LatticePos, Tier};
        assert_eq!(record_drift_bound_m(0), 0.0);
        assert_eq!(record_drift_bound_m(1), 0.5e-6);
        assert!((record_drift_bound_m(157) - 78.5e-6).abs() < 1.0e-18);
        assert_eq!(record_velocity_bound_mps(0), 0.0);
        assert_eq!(record_velocity_bound_mps(1), 0.5e-9);
        assert!((record_velocity_bound_mps(3) - 1.5e-9).abs() < 1.0e-21);
        let fine = Tier::Fine;
        let still = DVec3::ZERO;
        let galaxy = Tier::Galaxy;
        let off_grid = [
            // A crate between grid points on each axis.
            (
                LatticePos::from_metres(DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37), fine),
                fine,
            ),
            // A tie on each axis (a whole micrometre and a half): ties go to even.
            (
                LatticePos::at(
                    glam::I64Vec3::new(3, -2, 0),
                    DVec3::new(2.5e-6, 3.5e-6, 976.5e-6),
                ),
                fine,
            ),
            // 976.55 µm rounds onto the cell's far edge and carries into the next cell.
            (
                LatticePos::at(glam::I64Vec3::new(5, 0, 0), DVec3::new(976.55e-6, 0.0, 0.0)),
                fine,
            ),
            // In the galaxy's tier (2 m cells) the same grid holds.
            (
                LatticePos::from_metres(DVec3::new(-61.999_999_37, 0.123_456_789, 1.0e-7), galaxy),
                galaxy,
            ),
        ];
        for (place, tier) in off_grid {
            let rec = MotionRecord::write(place, still, glam::DQuat::IDENTITY, still, tier, 0);
            let moved = rec
                .place()
                .separation(place, tier)
                .metres()
                .abs()
                .max_element();
            // The doubles' own rounding (a tie of 2.5 µm is not exact in binary: it moves 6.6 × 10⁻²⁰ m past half a
            // micrometre) is under 10⁻¹² m, inside the check's 1 nm margin.
            assert!(
                moved <= record_drift_bound_m(1) + 1.0e-12,
                "one write moved {place:?} by {moved} m"
            );
        }
        let vel = DVec3::new(0.012_345_678_9, -0.006_543_2, -3.000_001_7);
        let rec = MotionRecord::write(
            LatticePos::ORIGIN,
            vel,
            glam::DQuat::IDENTITY,
            still,
            fine,
            0,
        );
        assert!((rec.velocity() - vel).abs().max_element() <= record_velocity_bound_mps(1));
    }

    #[test]
    fn the_record_is_canonical_and_an_offset_on_the_cells_far_edge_carries_into_the_next_cell() {
        use crate::pose::{LatticePos, Tier};
        let fine = Tier::Fine;
        let place = LatticePos::from_metres(
            DVec3::new(6_345_430.123_456_789, -12.345_678_9, 0.000_976_6),
            fine,
        );
        let vel = DVec3::new(7_600.123_456_789_4, -0.000_000_001_4, 3.0);
        let facing = glam::DQuat::from_rotation_z(0.3);
        let spin = DVec3::new(0.0, 0.0, 2.420_361e-5);
        let rec = MotionRecord::write(place, vel, facing, spin, fine, 7);
        // Written again from its own reading, the record does not change.
        assert_eq!(
            MotionRecord::write(
                rec.place(),
                rec.velocity(),
                rec.facing(),
                rec.spin(),
                fine,
                7
            ),
            rec
        );
        // The grids' errors: half a micrometre, half a nanometre per second (and the metres' own rounding at
        // 6 345 km, under 10⁻⁹ m).
        assert!(rec.place().delta_m(place, fine).abs().max_element() <= 0.5e-6 + 1.0e-9);
        assert!((rec.velocity() - vel).abs().max_element() <= 0.5e-9 + 1.0e-12);
        assert_eq!(rec.velocity[1], -1);
        assert!((rec.facing().normalize().dot(facing) - 1.0).abs() < 1.0e-12);
        assert_eq!(rec.spin, [0, 0, 24_203_610]);
        assert_eq!(rec.tick, 7);
        // z = 0.0009766 m: past the cell's edge (0.0009765625 m) it is the next cell, offset 0.0000000375 m → 0 µm.
        assert_eq!(rec.cell[2], 1);
        assert_eq!(rec.offset[2], 0);
        // 976.55 µm is inside the cell (its edge is 976.5625 µm), but it rounds to 977 µm, past the edge: the record
        // carries it into the next cell, offset nought (the rest, 0.4375 µm, rounds to nought).
        let near_edge =
            LatticePos::at(glam::I64Vec3::new(5, 0, 0), DVec3::new(976.55e-6, 0.0, 0.0));
        let still = DVec3::ZERO;
        let carried = MotionRecord::write(near_edge, still, glam::DQuat::IDENTITY, still, fine, 0);
        assert_eq!(carried.cell, [6, 0, 0]);
        assert_eq!(carried.offset, [0, 0, 0]);
        assert_eq!(carried.facing, [0, 0, 0, 1 << 30]);
        // 976.6 µm is past the edge before any rounding: the next cell at once, offset 0.0375 µm → nought.
        let past_edge = LatticePos::at(glam::I64Vec3::new(5, 0, 0), DVec3::new(976.6e-6, 0.0, 0.0));
        let past = MotionRecord::write(past_edge, still, glam::DQuat::IDENTITY, still, fine, 0);
        assert_eq!(past.cell, [6, 0, 0]);
        assert_eq!(past.offset, [0, 0, 0]);
    }

    #[test]
    fn the_coriolis_turn_keeps_the_speed_and_the_drag_never_turns_a_body_round() {
        let turn = DVec3::new(0.0, 0.0, 2.420_361e-5);
        let v = DVec3::new(6.0, 0.0, 0.0);
        let turned = coriolis_turn(turn, v, 0.01);
        assert!((turned.length() - 6.0).abs() < 1.0e-14);
        // A velocity along x turns toward −y by 2Ω·h (the turn about +z).
        assert!((turned.y / 6.0 + 2.0 * 2.420_361e-5 * 0.01).abs() < 1.0e-15);
        assert_eq!(coriolis_turn(DVec3::ZERO, v, 0.01), v);
        // 300 m/s into the sea, k = 0.25 /m, one tick: 120 m/s, the same way; two halves equal one whole.
        let into = DVec3::new(0.0, 0.0, -300.0);
        assert!((drag_over(into, 0.25, 0.02) - DVec3::new(0.0, 0.0, -120.0)).length() < 1.0e-12);
        let halves = drag_over(drag_over(into, 0.25, 0.01), 0.25, 0.01);
        assert!((halves - drag_over(into, 0.25, 0.02)).length() <= 1.0e-12 * 120.0);
        assert_eq!(drag_over(into, 0.0, 0.02), into);
        let outward = DVec3::new(2.420_361e-5 * 2.420_361e-5 * 1.0e6, 0.0, 0.0);
        assert!((centrifugal(turn, DVec3::new(1.0e6, 0.0, 0.0)) - outward).length() < 1.0e-17);
    }

    /// ★ THE DRAG IN A WIND (ruling B403 in the split step): still air gives the drag's own value, no drag gives the
    /// velocity back, a body at rest is carried downwind by the exact law, two halves equal one whole, a body that moves
    /// with the air feels nothing, and a drag past any finite number gives the wind's own velocity.
    #[test]
    fn the_drag_in_a_wind_acts_on_the_velocity_relative_to_the_air() {
        let into = DVec3::new(0.0, 0.0, -300.0);
        assert_eq!(
            drag_over_in(into, DVec3::ZERO, 0.25, 0.02),
            drag_over(into, 0.25, 0.02)
        );
        let wind = DVec3::new(10.0, 0.0, 0.0);
        let v = DVec3::new(3.0, -7.5, 0.25);
        assert_eq!(drag_over_in(v, wind, 0.0, 0.02), v);
        // At rest in a 10 m/s wind, k = 1.2 × 10⁻⁴ /m, one second: 10 − 10/(1 + k·10·1) downwind.
        let k = 1.2e-4;
        let carried = drag_over_in(DVec3::ZERO, wind, k, 1.0);
        let exact = 10.0 - 10.0 / (1.0 + k * 10.0);
        assert!((carried.x - exact).abs() < 1.0e-15, "{carried}");
        assert_eq!(carried.y, 0.0);
        let halves = drag_over_in(drag_over_in(v, wind, k, 0.5), wind, k, 0.5);
        assert!((halves - drag_over_in(v, wind, k, 1.0)).length() < 1.0e-14);
        assert_eq!(drag_over_in(wind, wind, k, 1.0), wind);
        assert_eq!(drag_over_in(v, wind, f64::MAX, 1.0), wind);
    }

    #[test]
    fn the_level_part_holds_the_sea_level_and_is_nought_at_the_centre_and_with_no_turn() {
        let turn = DVec3::new(0.0, 0.0, 2.420_361e-5);
        let sea = 6_345_330.0;
        let gm = 3.984_775e14;
        for lat in [0.0_f64, 0.4, 0.7, 1.2, 1.5] {
            let at = DVec3::new(lat.cos() * 0.8, lat.cos() * 0.6, lat.sin()) * sea;
            let a = point_mass_pull(gm, at) + centrifugal(turn, at) + level_pull(turn, sea, at);
            assert!(
                a.cross(at.normalize()).length() < 1.0e-12,
                "sideways at {lat}: {a}"
            );
            // The field is the gradient of its potential (a central difference of 10 m).
            let h = 10.0;
            for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                let grad = -(level_potential(turn, sea, at + axis * h)
                    - level_potential(turn, sea, at - axis * h))
                    / (2.0 * h);
                assert!((grad - level_pull(turn, sea, at).dot(axis)).abs() < 1.0e-8);
            }
        }
        assert_eq!(level_pull(turn, sea, DVec3::ZERO), DVec3::ZERO);
        assert_eq!(level_potential(turn, sea, DVec3::ZERO), 0.0);
        assert_eq!(level_pull(DVec3::ZERO, sea, DVec3::X * sea), DVec3::ZERO);
        assert_eq!(level_potential(DVec3::ZERO, sea, DVec3::X * sea), 0.0);
    }

    #[test]
    fn the_split_step_with_no_field_no_turn_and_no_drag_drifts_in_a_straight_line() {
        let nothing = |_: DVec3, _: f64| DVec3::ZERO;
        let facts = LoneFacts {
            accel_at: &nothing,
            turn: DVec3::ZERO,
            drag_k: 0.0,
            wind: DVec3::ZERO,
        };
        let (p, v) = split_step(
            &facts,
            DVec3::new(1.0, 2.0, 3.0),
            DVec3::ZERO,
            DVec3::new(10.0, 0.0, 0.0),
            0.0,
            0.02,
        );
        assert_eq!(p, DVec3::new(0.2, 0.0, 0.0));
        assert_eq!(v, DVec3::new(10.0, 0.0, 0.0));
        // A uniform push of 1 m/s² for one tick: the exact place and velocity.
        let push = |_: DVec3, _: f64| DVec3::new(0.0, 1.0, 0.0);
        let pushed = LoneFacts {
            accel_at: &push,
            turn: DVec3::ZERO,
            drag_k: 0.0,
            wind: DVec3::ZERO,
        };
        let (p, v) = split_step(&pushed, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, 0.0, 0.02);
        assert!((p - DVec3::new(0.0, 0.5 * 0.02 * 0.02, 0.0)).length() < 1.0e-18);
        assert!((v - DVec3::new(0.0, 0.02, 0.0)).length() < 1.0e-18);
    }

    /// ★ THE STEP BETWEEN TWO INSTANTS (S1.4): its kicks read the field at the clock's two instants, and its drift runs
    /// over the step's own length; with the second instant one step after the first, it is the split step bit for bit.
    #[test]
    fn the_step_between_two_instants_kicks_at_those_instants_and_drifts_over_its_own_length() {
        // A field that is the instant itself, along x: a(t) = (t, 0, 0) m/s².
        let the_instant = |_: DVec3, t: f64| DVec3::new(t, 0.0, 0.0);
        let facts = LoneFacts {
            accel_at: &the_instant,
            turn: DVec3::ZERO,
            drag_k: 0.0,
            wind: DVec3::ZERO,
        };
        // Half a kick at 1 s (h = 0.25 s): 0.25 m/s; the drift over 0.5 s: 0.125 m; half a kick at 3 s: + 0.75 m/s.
        let (p, v) = split_step_between(
            &facts,
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::ZERO,
            (1.0, 3.0),
            0.5,
        );
        assert_eq!(p, DVec3::new(0.125, 0.0, 0.0));
        assert_eq!(v, DVec3::new(1.0, 0.0, 0.0));
        // A field, a turn and drag together: one step after the first instant, the same bits as the split step.
        let pull = |r: DVec3, t: f64| -r * 1.0e-6 + DVec3::splat(t * 1.0e-3);
        let turning = LoneFacts {
            accel_at: &pull,
            turn: DVec3::new(0.0, 0.0, 7.3e-5),
            drag_k: 1.0e-4,
            wind: DVec3::ZERO,
        };
        let (origin, pos, vel) = (
            DVec3::new(6.4e6, 0.0, 0.0),
            DVec3::new(0.3, -2.0, 1.0 / 3.0),
            DVec3::new(-7.0, 7_700.0, 0.1),
        );
        assert_eq!(
            split_step(&turning, origin, pos, vel, 1.7, 0.02),
            split_step_between(&turning, origin, pos, vel, (1.7, 1.7 + 0.02), 0.02)
        );
    }
    /// ★ G-REACH (the physics track's S1.9 part 3; the step 1 plan's §3.48 gate 1, its tolerance written before its run):
    /// the bound on a thing's travel in a window gives its four known answers within 10⁻¹² of each answer (arithmetic
    /// only). The rig's suit pushes 40 m/s² to 2 m/s (`StubConfig::rig_suit(2.0, 0.05)`); the human body pushes 3 m/s² to
    /// its 6 m/s run and jumps at 2.906 m/s; the login EVA suit pushes 50 m/s² to its 500 m/s boost.
    #[test]
    fn g_reach_the_bound_on_a_things_travel_in_a_window_gives_its_known_answers() {
        let rig_walker = Actuation {
            push_mps2: 40.0,
            top_mps: 6.0,
            kick_mps: 2.906,
        };
        let no_suit = Actuation {
            push_mps2: 3.0,
            top_mps: 6.0,
            kick_mps: 2.906,
        };
        let login = Actuation {
            push_mps2: 50.0,
            top_mps: 500.0,
            kick_mps: 2.906,
        };
        for (actuation, speed, pull, window, answer) in [
            // The rig's walker at its cruise, no pull, the rig's window (20 steps of 0.05 s).
            (rig_walker, 2.0, 0.0, 1.0, 8.906),
            // The same walker with no suit.
            (no_suit, 2.0, 0.0, 1.0, 7.906),
            // The login suit at a walk under the home planet's pull, the game's window (20 steps of 0.02 s).
            (login, 1.4, 9.8, 0.4, 11.2904),
            // A speed past every top: no gain from an actuator.
            (login, 600.0, 0.0, 0.4, 241.1624),
        ] {
            let got = window_travel_m(&actuation, speed, pull, window);
            assert!(
                (got - answer).abs() <= 1.0e-12 * answer,
                "{actuation:?} at {speed} m/s under {pull} m/s² in {window} s: {got} m against {answer} m"
            );
        }
    }
}
