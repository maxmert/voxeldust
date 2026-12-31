//! THE TEMPORARY CONTROL SEAM — a stick becomes a push (D-MOVE-2, owner-approved 2026-08-31).
//!
//! Owns: the one conversion from a player's input into the six numbers the movement contract carries,
//! and the engine rating that scales it.
//!
//! Does NOT own: where anything is. Nothing here reads or writes a placement, and nothing here knows
//! what the push will do — the PARENT decides that (SL1: only a parent authors a placement).
//!
//! ★ WHY THIS EXISTS AT ALL, and what deletes it. There is no character to control, no signal bus and
//! no functional blocks, and we still want the whole movement path testable NOW. So the controls attach
//! to the SHIP REALM directly and make a force here, in the ship's own shard. The signal system and
//! functional blocks (P9) replace it: a thruster block will publish the force and this file goes. What
//! is interim is the SOURCE of the numbers, never their shape.
use vd_core::kinematics;
use vd_wire::intershard::{DRIVE_UNITS_PER_MPS2, TURN_UNITS_PER_RADPS2};

/// WHAT A HULL CAN DO — the interim engine rating (owner ruling M-C, 2026-08-27: *"a rated speed and a
/// rated acceleration are facts about what a ship IS"*).
///
/// **PER-SHIP DATA, NEVER A CONSTANT.** A rating belongs to one hull, exactly as its mass does. A
/// shared number here would make every ship in the world fly identically and would be the magic number
/// the project's own rule forbids.
///
/// ★ IT DOES NOT CROSS A BOUNDARY. The ship scales its own stick by its own rating and sends the
/// RESULT, so the parent never needs the rating and never receives it (SL6: data crosses only when the
/// receiver cannot do without it). What crosses is an acceleration, which is what the parent applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineRating {
    /// The hardest this hull can push itself, in metres per second, per second.
    pub max_push_mps2: f64,
    /// The hardest this hull can turn itself, in radians per second, per second.
    pub max_turn_radps2: f64,
}

/// A stick position and a rating become the six numbers of the movement contract.
///
/// ★ THE STICK IS A FRACTION OF WHAT THIS HULL CAN DO, never a speed. A player never states a speed —
/// a throttle makes a FORCE (owner ruling M-D, 2026-08-27) — so there is nothing here that could be
/// refused, clamped or governed. Full forward means "push me as hard as you can", and what speed
/// results is the engines' business.
///
/// **A DIAGONAL IS NOT FASTER.** Full forward and full right would otherwise push about 1.41 times
/// harder than full forward alone, so a hull's strongest direction would be a corner. The magnitude is
/// clamped to one and the DIRECTION is kept.
#[must_use]
pub fn drive_from_stick(
    push: glam::DVec3,
    turn_stick: [f32; 3],
    rating: &EngineRating,
) -> ([i64; 3], [i64; 3]) {
    let push = clamp_to_unit(push) * rating.max_push_mps2;
    let turn =
        clamp_to_unit(kinematics::local_axes_from_movement(turn_stick)) * rating.max_turn_radps2;
    (
        [
            on_grid(push.x, DRIVE_UNITS_PER_MPS2),
            on_grid(push.y, DRIVE_UNITS_PER_MPS2),
            on_grid(push.z, DRIVE_UNITS_PER_MPS2),
        ],
        [
            on_grid(turn.x, TURN_UNITS_PER_RADPS2),
            on_grid(turn.y, TURN_UNITS_PER_RADPS2),
            on_grid(turn.z, TURN_UNITS_PER_RADPS2),
        ],
    )
}

/// ★ A PUSH ON THE DRIVE'S GRID (the physics track's S1.6): the push a walker's legs or suit make, in the realm's own axes,
/// as the integers a driven child's push travels in — so the one step reads a walker's push exactly as it reads a hull's.
#[must_use]
pub(crate) fn push_units(push: glam::DVec3) -> [i64; 3] {
    [
        on_grid(push.x, DRIVE_UNITS_PER_MPS2),
        on_grid(push.y, DRIVE_UNITS_PER_MPS2),
        on_grid(push.z, DRIVE_UNITS_PER_MPS2),
    ]
}

/// A stick vector, never longer than one, with its direction kept. Monomorphic: the branch is here
/// (HR5), and both arms are named by tests.
fn clamp_to_unit(v: glam::DVec3) -> glam::DVec3 {
    let len = v.length();
    if len > 1.0 { v / len } else { v }
}

/// One number onto the wire's integer grid, rounded half away from zero.
///
/// **A NON-FINITE INPUT BECOMES A STILL STICK, NOT A REFUSAL.** The input lane already refuses a
/// non-finite datagram before this runs, so reaching here means a rating went wrong — and a ship that
/// coasts is recoverable, while a ship that panics takes its crew with it. Saturating rather than
/// wrapping for the same reason: the strongest lawful push beats a push that flips direction.
fn on_grid(value: f64, units_per: f64) -> i64 {
    let scaled = value * units_per;
    if scaled.is_finite() {
        // `as` saturates at the type's bounds in Rust, and rounding first keeps the grid symmetric
        // about zero (so an equal push left and right encodes to equal magnitudes).
        scaled.round() as i64
    } else {
        0
    }
}

// ★ WHERE A DRIVEN CHILD IS AND HOW IT IS MOVING, in its PARENT'S frame: the authored motion the narrow book holds
// (S1.4: the law's fence keeps the integrator's own names out of the crossing code).
use crate::stub::authored::AuthoredMotion;

/// WHAT A REALM IS MADE OF, where its children fly — the ambient the parent adds to every child's own
/// push (D-MOVE-1 M2a: *"the realm holds its own medium; nothing about the medium crosses in either
/// direction"*) — and, since the one law (rulings B137 Q1, B143), its gravity FIELD and its own TURN.
#[derive(Clone, Debug)]
pub struct Ambient {
    /// ★ THE REALM'S GRAVITY FIELD (ruling B143, the design §3.3): the pull at a point and an instant, built by the
    /// composition root from what the realm IS and what it authors. A child's own mass CANCELS out of gravity, so it is
    /// an acceleration. `None` where the realm was given no field (a rig, the galaxy today).
    pub field: Option<vd_core::law::FieldFn>,
    /// ★ THE REALM'S OWN TURN in its own axes (ruling B137 Q1), off the row its parent tells it ([`FrameTurn`]); `None`
    /// where it is told none, or the reading is past its bound.
    pub turn: Option<glam::DVec3>,
    /// ★ THE REALM'S LEVEL (ruling PH-Q2, [`RealmLevel`]): the radius of the sphere on which water rests in this realm,
    /// metres from its centre; `None` for a realm with no level surface (a hull, a station, a star system).
    pub level_m: Option<f64>,
    /// How thick the medium is, in kilograms per cubic metre. Zero in space, which makes the drag term
    /// below exactly zero without a special case. Read where the realm states no [`Ambient::medium`].
    pub density_kgpm3: f64,
    /// ★ THE REALM'S MEDIUM (the weather design §18, W4.4; ruling B403): its air's density and wind at a point and an instant,
    /// injected by the composition root once the realm knows what it is (a body's told charter, its climate's wind); in place
    /// of the uniform density where present. `None` where the realm states none.
    pub medium: Option<vd_core::law::MediumFn>,
    /// The instant the field is read at, seconds since the universe's epoch.
    pub now_s: f64,
}

impl Ambient {
    /// A pull the same everywhere and a medium — a fixture's ambient (no turn, the field read at nought).
    #[must_use]
    pub fn uniform(pull_mps2: glam::DVec3, density_kgpm3: f64) -> Ambient {
        Ambient {
            field: Some(vd_core::law::FieldFn(std::sync::Arc::new(move |_, _| {
                pull_mps2
            }))),
            turn: None,
            level_m: None,
            density_kgpm3,
            medium: None,
            now_s: 0.0,
        }
    }

    /// ★ THE REALM'S PULL AT A POINT (rulings B143, PH-Q2): its field at `at` and [`Ambient::now_s`], plus the level part
    /// that its told turn and its own level give ([`vd_core::law::level_pull`]). The turning frame's terms are NOT in it:
    /// the step adds them. A realm told no turn, or with no level surface, adds no level part.
    ///
    /// **Example.** A hull at rest on the home planet's sea at 45°: the field pulls it 9.897 m/s² to the centre, the
    /// level part pushes it 1.9 mm/s² toward the pole, and the whole centrifugal term that the step adds pushes it back
    /// toward the equator by the same amount — so on the sea nothing slides.
    #[must_use]
    pub fn pull_at(&self, at: glam::DVec3) -> glam::DVec3 {
        self.pull_at_time(at, self.now_s)
    }

    /// ★ THE REALM'S PULL AT A POINT AND AN INSTANT (S1.4): [`Ambient::pull_at`] with the field read at `t` (seconds since
    /// the universe's epoch) — the split step reads it at the two instants of its tick.
    #[must_use]
    pub fn pull_at_time(&self, at: glam::DVec3, t: f64) -> glam::DVec3 {
        let field = self
            .field
            .as_ref()
            .map_or(glam::DVec3::ZERO, |f| f.at(at, t));
        let level = self
            .turn
            .zip(self.level_m)
            .map_or(glam::DVec3::ZERO, |(w, r0)| {
                vd_core::law::level_pull(w, r0, at)
            });
        field + level
    }
}

/// ★ THE REALM'S GRAVITY FIELD as the shard holds it (ruling B143): injected by the composition root once the realm knows
/// what it is (a body when its told charter lands, a star system at its boot); `None` until then.
#[derive(bevy_ecs::prelude::Resource, Clone, Debug, Default)]
pub struct RealmField(pub Option<vd_core::law::FieldFn>);

/// ★ THE BODIES THAT HOLD THE THINGS OF THIS REALM, as the shard holds them (F8-16b; [`crate::stub::beside`]): injected by
/// the composition root with the field. `None` in a realm whose bodies stand still: a planet's own, a galaxy, a hull's inside.
#[derive(bevy_ecs::prelude::Resource, Clone, Debug, Default)]
pub struct RealmBodies(pub Option<vd_core::law::BodiesFn>);

/// ★ WHAT IS UNDER A DRIVEN CHILD IN ITS REALM, for the law (ruling B143): its floor on the realm's ground, if the realm
/// holds ground — a function of its place, read at the step's start and at its end (the cure of S1.6's downhill defect,
/// part B, B3). (Its place is its own motion's: the tiered place in the realm's frame, S1.4.)
pub struct Place<'a> {
    /// The child's floor, where the realm holds ground.
    pub floor: Option<Box<dyn vd_core::law::ContactFloor + 'a>>,
    /// ★ HOW FAR THE CHILD REACHES FROM ITS CENTRE (S1.5): the circumscribed radius of its bound, metres — the rest test
    /// reads its spin against it ([`vd_core::law::spin_slow`]). Nought in open space, where nothing rests.
    pub reach_m: f64,
}

impl Place<'_> {
    /// Open space: no ground.
    pub const OPEN: Place<'static> = Place {
        floor: None,
        reach_m: 0.0,
    };

    /// ★ WHETHER THE GROUND OF THIS PLACE IS ON ITS WAY (F8-15d, rule W; the step 1 plan's §3.122): one of the reads of
    /// its floor answered from a coarser ground while the finer one is read back from the realm's own store. The step
    /// that made that read is not taken: the body waits, and takes it when its ground is here.
    pub(crate) fn comes(&self) -> bool {
        self.floor.as_deref().is_some_and(|floor| floor.comes())
    }
}

impl std::fmt::Debug for Place<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Place")
            .field("floor", &self.floor.is_some())
            .field("reach_m", &self.reach_m)
            .finish()
    }
}

/// ★ THIS REALM'S OWN TURN (rulings B137 Q1 and B143): the angular velocity of this realm's frame in its OWN axes, read
/// off the row its parent tells it (`stub::told::turn_of_told`) — `None` where it is told no turn or the reading is past
/// its bound. The turning terms read it; nothing here computes it.
#[derive(bevy_ecs::prelude::Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameTurn(pub Option<glam::DVec3>);

/// ★ THIS REALM'S LEVEL (ruling PH-Q2; `physics_design.md` §4.2): the radius of the sphere on which water rests, metres
/// from the realm's centre — the sea level that the realm states, and the ladder's datum on a body that states no sea; on
/// a told body with no solid surface (a gas planet, under or past the ladder's edge) or with no body definition, its own
/// outline radius (rulings PH12, PH13). The composition root states it from what the realm IS (its told charter, its
/// body and its solved sea), never from where it is. `None` for a realm with no level surface (a hull, a station, a
/// star system): such a realm feels the whole centrifugal term with no level part.
#[derive(bevy_ecs::prelude::Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct RealmLevel(pub Option<f64>);

/// ★ ONE TICK OF A DRIVEN CHILD — the parent's whole job, and the step the movement contract exists
/// for (D-MOVE-2).
///
/// The order is the ruling's own worked example, in the ruling's own order:
/// 1. rotate the child's push into MY directions — the child said *"this hard, along my own nose"*,
///    and only I know where its nose points, because I authored its facing;
/// 2. add MY pull and MY medium's drag;
/// 3. advance it one tick and write down where it now is.
///
/// **THE PARENT NEVER CHOOSES A SPEED.** It sums what it was handed with its own ambient and
/// integrates. Whatever speed results is the child's engines' business — there is no cap here, no
/// clamp and no refusal (owner ruling M-D, 2026-08-27: the ceiling leaves the flight path completely).
///
/// **WHY THE CHILD'S MASS IS NEEDED, when gravity does not need it.** Mass cancels out of gravity, so
/// a heavy ship and a light drone fall identically and `pull_mps2` is shared. It does NOT cancel out of
/// drag, which is an outside push: identical hulls at identical speed slow at very different rates for
/// a ten-to-one mass difference. That is the whole reason mass crosses at all.
#[must_use]
pub fn advance_driven(
    state: &AuthoredMotion,
    push_units: [i64; 3],
    turn_units: [i64; 3],
    facts: Option<&BodyFacts>,
    ambient: &Ambient,
    dt_s: f64,
) -> AuthoredMotion {
    advance_driven_at(
        state,
        push_units,
        turn_units,
        facts,
        ambient,
        &Place::OPEN,
        dt_s,
    )
}

/// ★ ONE TICK OF A DRIVEN CHILD AT ITS PLACE (ruling B143: the one law) — [`advance_driven_between`] from the
/// ambient's instant to one step later.
#[must_use]
pub fn advance_driven_at(
    state: &AuthoredMotion,
    push_units: [i64; 3],
    turn_units: [i64; 3],
    facts: Option<&BodyFacts>,
    ambient: &Ambient,
    place: &Place,
    dt_s: f64,
) -> AuthoredMotion {
    advance_driven_between(
        state,
        push_units,
        turn_units,
        facts,
        ambient,
        place,
        (ambient.now_s, ambient.now_s + dt_s),
        dt_s,
    )
}

/// ★ ONE STEP OF A DRIVEN CHILD BETWEEN TWO INSTANTS OF THE CLOCK (ruling B143: the one law; ruling PH2 and the design's
/// §5.1: the split step; S1.4). The child's place is its tiered place; the step runs on the offset from it, which the
/// tiered place then takes, so a child far out in a star system keeps every digit of its motion.
///
/// - A child that nothing touches moves by the split step ([`vd_core::law::split_step_between`]): its own push and the
///   realm's pull (the field and its level part) read at `t0` and `t1`, the realm's told turn as an exact turn, the
///   medium's drag exactly, against the air's own velocity (its wind; W4.4, ruling B403). The step's length `dt_s` is the
///   tick's times the shard's time factor: the time factor dilates the step, never the clock.
/// - ★ THE CONTACT RULE. A child that touches its floor at the step's start (within [`vd_core::law::CONTACT_SLOP_M`])
///   takes the floor step ([`vd_core::law::step_with_contact`], every acceleration read at `t1`, the floor's own normal at
///   the start and the floor read again at the end). A split step that ends under the floor at its end place is done
///   again as the floor step. Before step 3 the floor is the one contact; from step 3 the engine takes every contact.
/// - ★ A CHILD THAT IS CLEAR OF ITS FLOOR DOES NOT READ IT (F8-17a, rule (k); the step 1 plan's §3.127): where the floor says so
///   ([`vd_core::law::ContactFloor::is_clear`]) at the step's start and at its end, the step is the split step. It was so before too, to the bit,
///   behind two whole floors. A child that comes down out of the clear reads both.
///
/// **Example.** A hull let go 20 m over the home planet's ground falls by the split step; the tick it would pass under
/// its floor it lands by the floor step, and from then on it rests on the floor step.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn advance_driven_between(
    state: &AuthoredMotion,
    push_units: [i64; 3],
    turn_units: [i64; 3],
    facts: Option<&BodyFacts>,
    ambient: &Ambient,
    place: &Place,
    (t0, t1): (f64, f64),
    dt_s: f64,
) -> AuthoredMotion {
    // 1. THE CHILD'S OWN-FRAME PUSH, ROTATED INTO MINE. The child cannot do this itself: it does not
    //    know where its nose points in my frame, and telling it would be telling it where it is.
    let own_push = glam::DVec3::new(
        off_grid(push_units[0], DRIVE_UNITS_PER_MPS2),
        off_grid(push_units[1], DRIVE_UNITS_PER_MPS2),
        off_grid(push_units[2], DRIVE_UNITS_PER_MPS2),
    );
    // The record holds the facing on its grid, off unit by about 2⁻³⁰: a copy is normalised before it turns a vector.
    let facing = state.orient().normalize();
    let pushed = facing * own_push;
    // 2. ADVANCE ON THE OFFSET FROM THE CHILD'S OWN PLACE (its true point, in metres from my centre).
    // ★ A CHILD WITHOUT ITS FACTS STILL MOVES (2026-09-05, the twenty-third flight's trace: the hull
    // stood still for 22 ticks after every hand-over, until its body facts reached the new parent
    // through a peer lookup). The push is an acceleration and the pull cancels mass (the movement
    // ruling: gravity never needed a child's mass); only DRAG needs what the child IS. So a child
    // whose facts are not here yet coasts and is pushed, and feels drag the tick its facts land.
    let at = state.metres();
    // ★ THE AIR WHERE THE CHILD IS (W4.4; ruling B403): the realm's medium at the step's start place and instant. Its
    // density sets the drag's `k`, and its wind is the velocity that the drag acts against. One read a step, as the old
    // step read it, and only for a child whose facts have landed: with no facts it feels no drag (the track's decision
    // under PH30).
    let (k, wind) = facts.map_or((0.0, glam::DVec3::ZERO), |f| {
        let air = medium_at(ambient, at, t0);
        (drag_k(f, air.density_kgpm3), air.wind_mps)
    });
    let lone = || {
        // ★ THE ONE LAW (B143, PH-Q2): the push and the field with its level part at each point and instant, the
        // frame's own told turn, the medium's drag.
        let accel_at = |p: glam::DVec3, t: f64| pushed + ambient.pull_at_time(p, t);
        let facts_of_step = vd_core::law::LoneFacts {
            accel_at: &accel_at,
            turn: ambient.turn.unwrap_or(glam::DVec3::ZERO),
            drag_k: k,
            wind,
        };
        vd_core::law::split_step_between(
            &facts_of_step,
            at,
            glam::DVec3::ZERO,
            state.vel_mps(),
            (t0, t1),
            dt_s,
        )
    };
    let on_floor = |on| floor_step(state, pushed, facts, ambient, on, t1, dt_s);
    let floor = place.floor.as_deref();
    let flies = floor.is_some_and(|f| f.is_clear(at));
    let here = floor
        .filter(|_| !flies)
        .and_then(|f| Some((f, f.floor_at(at)?)));
    let touched = here.filter(|(_, here)| vd_core::law::touches_floor(at, here.floor_m));
    let (travel, vel) = if let Some((floor, here)) = touched {
        let start = vd_core::law::contact_with(floor, at, here);
        on_floor(vd_core::law::OnFloor { start, floor })
    } else {
        let (travel, vel) = lone();
        let end = at + travel;
        // (A floor that is not held at the start is not met. The one of a child that was clear there is read now.)
        let near = floor.filter(|f| (flies | here.is_some()) && !f.is_clear(end));
        let met = near.and_then(|f| {
            let here = here.map(|(_, here)| here).or_else(|| f.floor_at(at));
            let floor_m = f.floor_at(end).or(here).map(|r| r.floor_m);
            let is_under = floor_m.is_some_and(|floor_m| end.length() < floor_m);
            here.filter(|_| is_under).map(|here| (f, here))
        });
        if let Some((floor, here)) = met {
            // Not touching at the start: the start's contact is read only for the touch, so its normal is the radial.
            let start = vd_core::law::Contact {
                floor_m: here.floor_m,
                up: at.normalize_or_zero(),
                mu: here.mu,
            };
            on_floor(vd_core::law::OnFloor { start, floor })
        } else {
            (travel, vel)
        }
    };
    // The turn, by the same route: the child states it about its own axes, so the parent rotates it.
    let own_turn = glam::DVec3::new(
        off_grid(turn_units[0], TURN_UNITS_PER_RADPS2),
        off_grid(turn_units[1], TURN_UNITS_PER_RADPS2),
        off_grid(turn_units[2], TURN_UNITS_PER_RADPS2),
    );
    let spin = state.spin_radps() + (facing * own_turn) * dt_s;
    AuthoredMotion::new(
        state.place().translated(travel, state.tier()),
        vel,
        kinematics::turned(state.orient(), spin, dt_s),
        spin,
        state.tier(),
    )
}

/// ★ THE FLOOR STEP (ruling B143; the contact rule of S1.4): today's step through the contact, for a child that touches its
/// floor — velocity first, then position from the new velocity, every acceleration (the push, the field and its level
/// part, the turning terms of the realm's told turn, the drag) read at the start's place and velocity and at `t1`.
fn floor_step(
    state: &AuthoredMotion,
    pushed: glam::DVec3,
    facts: Option<&BodyFacts>,
    ambient: &Ambient,
    on: vd_core::law::OnFloor<'_>,
    t1: f64,
    dt_s: f64,
) -> (glam::DVec3, glam::DVec3) {
    let at = state.metres();
    let drag = facts.map_or(glam::DVec3::ZERO, |f| {
        let air = medium_at(ambient, at, t1);
        drag_accel(state.vel_mps() - air.wind_mps, f, air.density_kgpm3)
    });
    let pull = ambient.pull_at_time(at, t1);
    let frame = ambient.turn.map_or(glam::DVec3::ZERO, |w| {
        vd_core::law::turning_terms(w, at, state.vel_mps())
    });
    vd_core::law::step_with_contact(
        at,
        glam::DVec3::ZERO,
        state.vel_mps(),
        pushed + pull + frame + drag,
        Some(on),
        dt_s,
    )
}

/// ★ THE DRAG'S `k = ½·ρ·C_d·A/m` (1/m) for the split step's exact drag (`a = −k·|v|·v`, the same law as
/// [`drag_accel`]). A body with no mass gives a number that is not finite: it coasts, with no drag.
fn drag_k(facts: &BodyFacts, density: f64) -> f64 {
    let k = 0.5 * density * facts.drag_coefficient * facts.cross_section_m2 / facts.mass_kg;
    if k.is_finite() { k } else { 0.0 }
}

/// WHAT A CHILD IS, as the parent holds it — the arriving statement, kept.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyFacts {
    /// Mass in kilograms.
    pub mass_kg: f64,
    /// The area the medium pushes against, in square metres.
    pub cross_section_m2: f64,
    /// The drag coefficient — a plain ratio.
    pub drag_coefficient: f64,
}

/// The medium's push on this hull, as an acceleration opposing its travel.
///
/// `a = ½·ρ·v²·Cd·A / m`, pointed against the velocity. In space the density is zero and this is
/// exactly zero without a special case — which is why the vacuum needs no arm of its own.
///
/// A hull with no mass would divide by zero, so a non-finite result becomes no drag: a body that
/// coasts is recoverable, and a `NaN` position is not.
fn drag_accel(vel: glam::DVec3, facts: &BodyFacts, density: f64) -> glam::DVec3 {
    let speed = vel.length();
    let magnitude = 0.5 * density * speed * speed * facts.drag_coefficient * facts.cross_section_m2
        / facts.mass_kg;
    let a = -vel.normalize_or_zero() * magnitude;
    if a.is_finite() { a } else { glam::DVec3::ZERO }
}

/// ★ THE AIR AT A POINT AND AN INSTANT of the realm's frame (W4.4; ruling B403): its stated medium there, or the uniform
/// density and still air. The split step reads it at the step's start, the floor step and the rest test at its end.
fn medium_at(ambient: &Ambient, at: glam::DVec3, t: f64) -> vd_core::law::Medium {
    ambient.medium.as_ref().map_or(
        vd_core::law::Medium {
            density_kgpm3: ambient.density_kgpm3,
            wind_mps: glam::DVec3::ZERO,
        },
        |m| m.at(at, t),
    )
}

/// ★ THE REALM'S MEDIUM as the shard holds it (W4.4; ruling B403): injected by the composition root once the realm knows its
/// air (a body's told charter) and again when its climate's wind lands; `None` until then.
#[derive(bevy_ecs::prelude::Resource, Clone, Debug, Default)]
pub struct RealmMedium(pub Option<vd_core::law::MediumFn>);

/// A whole grid number read back as metres per second, per second — the inverse of [`on_grid`].
fn off_grid(units: i64, units_per: f64) -> f64 {
    units as f64 / units_per
}

/// ★ HOW LONG A STATED PUSH STAYS THIS PILOT'S INTENT, in ticks (D-MOVE-2).
///
/// **NOT A PACKET-LOSS ALLOWANCE — A CLOCK-SKEW ONE.** Two shards do not tick in lockstep: a child
/// stamps its own tick and its parent applies on its own, so demanding an exact match would discard
/// nearly every lawful push. Five ticks is a tenth of a second at fifty ticks a second: long enough
/// that no honest push is ever thrown away, short enough that a ship whose shard died stops thrusting
/// before anybody could see it drift.
pub const DRIVE_STALE_AFTER_TICKS: u64 = 5;

/// ★ WHAT THIS REALM IS — read from its own file at boot (D-MOVE-2; owner rulings 2026-09-01).
///
/// `None` for every realm the seed made: a planet's mass is the generator's business, and a planet
/// states nothing to its parent because it moves on rails the parent already computes. This is what a
/// BUILT realm holds — a hull somebody made, whose facts no seed can produce.
///
/// **IT IS WHERE THE SHARED ENGINE CONSTANT DIES.** Until now one number in the source stated how hard
/// every ship in the world pushes, which is the magic number this project's own rule forbids: two hulls
/// could never differ. The rating is per-hull data on the row, and this is the realm reading its own.
#[derive(Debug, Default, bevy_ecs::prelude::Resource)]
pub struct OwnBody(pub Option<vd_core::built::BuiltBody>);

/// EVERY DRIVEN CHILD THIS REALM HOLDS — the integrator's own book: each child's authored motion, what it states it
/// does and is, and the step's schedule. ★ IT LIVES INSIDE THE NARROW BOOK (`stub::authored::MovingChildren`, S1.4):
/// the crossing and containment code reads a child's authored motion there and can never reach this book (the law's
/// fence, SL4).
///
/// **UNBOUNDED, like every other child set (SL9).** A realm may hold six ships or six hundred; nothing
/// here is a fixed width and nothing walks the whole set to find one.
/// The driven children this realm authors placements for, and the universe tick they were last
/// advanced to. ★ THE STEP FOLLOWS THE UNIVERSE TICK (2026-09-05, the twenty-third flight's trace:
/// a one-tick stutter every ~70 ticks — the hull's placement lagged a tick, then caught up two).
/// A follower's universe tick moves only when the orchestrator's sync lands, so one local tick
/// can see the universe tick stand (+0) or jump (+2). Integrating once per LOCAL tick made the
/// authored motion uneven per universe stamp. `advance_all` now integrates exactly as many steps
/// as universe ticks elapsed since the last advance: none when the tick stood, two when it jumped.
///
/// ★ REST BY LAW (S1.5; rulings PH-Q3, PH-Q11): the first map holds the AWAKE children, the ones the law steps; the rest
/// book holds the children AT REST, which no pass steps. A child keeps its entry (its facts, its fences) across rest:
/// only its set changes.
///
/// ★ THE ARRIVALS (S1.9 part 1; the step 1 plan's §3.29 item 4): the fourth field holds each child adopted at its record
/// since the last catch-up, with its record's tick; [`DrivenChildren::catch_up_arrivals`] steps each over its gap and
/// empties it.
///
/// ★ THE PAUSED CHILDREN (F8-3, ruling PH62; the step 1 plan's §3.92 item 3): the fifth field holds each child whose
/// lease this realm held when it paused (or that arrived while it was paused), with that lease's fence. No pass steps a
/// paused child, and its arrival waits, until its own key's head gives the lease back or releases it. Empty in the
/// steady state, so a step reads one empty map.
#[derive(Debug, Default)]
pub struct DrivenChildren(
    pub std::collections::BTreeMap<vd_core::pose::RealmId, DrivenChild>,
    pub Option<vd_core::ids::UniverseTick>,
    pub RestBook,
    pub std::collections::BTreeMap<vd_core::pose::RealmId, vd_core::ids::UniverseTick>,
    pub std::collections::BTreeMap<vd_core::pose::RealmId, vd_core::fence::Fence>,
);

/// ★ A STEP'S TWO INSTANTS (S1.4): the step that ends at the universe tick `end` starts one tick before; each read in
/// seconds since the epoch at `tick_hz`, the clock's own instants.
pub(crate) fn step_instants(end: u64, tick_hz: f64) -> (f64, f64) {
    (
        vd_core::kinematics::secs_since_epoch(end.saturating_sub(1), tick_hz),
        vd_core::kinematics::secs_since_epoch(end, tick_hz),
    )
}

/// ★ ONE STEP OF ONE AWAKE CHILD (S1.4, S1.5; S1.9 part 1, the step 1 plan's §3.29 item 4): the body of the book's pass
/// ([`DrivenChildren::advance_all_in`]) for one child, shared with the catch-up of an arrival
/// ([`DrivenChildren::catch_up_arrivals`]) so the two are one law, bit for bit. `push` and `turn` are the step's own
/// drive ([`drive_of`]); `instants` the step's two instants; `need` the rest clock's steps. Whether the child comes to
/// rest at this step's end; ★ `None` where the step is not taken, because the child's ground is on its way (rule W):
/// the child stays as it was, bit for bit.
fn step_driven_child<'g>(
    realm: vd_core::pose::RealmId,
    child: &mut DrivenChild,
    (push, turn): ([i64; 3], [i64; 3]),
    ambient: &Ambient,
    (instants, dt_s, need): ((f64, f64), f64, u32),
    place_of: &dyn Fn(vd_core::pose::RealmId, &AuthoredMotion) -> Place<'g>,
) -> Option<bool> {
    // A child without its facts coasts and is pushed, without drag.
    let place = place_of(realm, &child.state);
    let mut next = *child;
    next.state = advance_driven_between(
        &child.state,
        push,
        turn,
        child.facts.as_ref(),
        ambient,
        &place,
        instants,
        dt_s,
    );
    // ★ A BODY THE LAW MOVES IS IN THE LAW (PH22; §3.26, the review's item 1): where the realm holds no ground yet and its
    // field is told, an entry its facts opened falls — from that step it is a body in flight, and it does not wait when
    // the ground comes. Example: a first solve tells the planet's field hours before its ground; a hull whose facts came
    // first falls, and meets the ground by the contact when it is armed.
    next.in_law |= next.state != child.state;
    let passes =
        (push == [0; 3]) & (turn == [0; 3]) & passes_rest(&next, ambient, &place, instants.1);
    let (count, rests) = vd_core::law::rest_clock(child.slow_steps, passes, need);
    next.slow_steps = count;
    if place.comes() {
        return None;
    }
    *child = next;
    Some(rests)
}

/// What one child's steps read besides the child: the pass's tick with the drive's life, the realm's ambient, the
/// clock's rate with the step's length and the rest clock's steps, the ledger's window, and the child's place.
struct StepsRead<'a, 'g> {
    fresh: (vd_core::ids::UniverseTick, u64),
    ambient: &'a Ambient,
    tick_hz: f64,
    dt_s: f64,
    need: u32,
    bound: u64,
    place_of: &'a dyn Fn(vd_core::pose::RealmId, &AuthoredMotion) -> Place<'g>,
}

/// What the law did to one child over its steps: how many it took, whether it rests at the last one, and whether it
/// waits for its ground.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Walked {
    steps: u64,
    rests: bool,
    waits: bool,
}

/// ★ WHAT A CHILD OWES WHILE IT WAITS FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122), ★ or for its own lease
/// behind a pause of its realm (F8-16b). All nought for a child that waits for nothing.
///
/// **Example.** A hull flies at 300 m/s over the home planet's plain, and the tile under it is read back from the
/// planet's store. After three ticks of 0.02 s the hull owes three steps, each with the push that it had when the wait
/// began, and the realm's book writes it 0.06 s of its flight ahead, 18 m.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Owed {
    /// The steps that it did not take.
    pub ticks: u64,
    /// ★ How many ticks it was behind before it waited for its ground: the gap of its hand-over ([`Gap::before_the_wait`]),
    /// or the wait for its own lease.
    pub before: u64,
    /// The push and the turn of the tick in which the wait began: the missed steps take them, whatever its pilot does
    /// in the wait. The step of now takes the drive of now.
    pub drive: ([i64; 3], [i64; 3]),
    /// How many seconds of its own motion the realm's book writes it ahead of its place: the missed steps' time; nought
    /// where those steps are not caught up any more (the ledger's window).
    pub ahead_s: f64,
}

/// The push and the turn of a child's step at the pass's tick `now`: its fresh drive, or nought where a hand-over holds
/// it (a frozen child coasts: its drive is withheld, never its motion; the ruler switch, slice 2).
fn drive_of(
    child: &DrivenChild,
    (now, stale_after_ticks): (vd_core::ids::UniverseTick, u64),
) -> ([i64; 3], [i64; 3]) {
    if child.frozen {
        ([0; 3], [0; 3])
    } else {
        fresh_drive(child, now, stale_after_ticks)
    }
}

/// ★ A CHILD'S STEPS UP TO THE UNIVERSE TICK `end` (F8-15d, rule W; the step 1 plan's §3.122): `steps` ordinary steps,
/// each at its own instants, of the `owed` ticks that the child is behind. The last one takes the drive of this pass; a
/// step that the child missed takes the drive of the tick in which its wait began ([`Owed`]). Where its ground is on
/// its way the child stops there and owes the rest; where it takes its steps, or rests, it owes nothing.
///
/// **Example.** A hull falls toward the home planet's plain right after a pause of the planet's realm, and the tile
/// under it is read back from the planet's store. For two ticks the hull stands in the air and owes two steps; at the
/// third it takes three steps, and it is where it would be with its ground held.
fn walk_child(
    realm: vd_core::pose::RealmId,
    child: &mut DrivenChild,
    (owed, steps, end): (u64, u64, u64),
    read: &StepsRead<'_, '_>,
) -> Walked {
    let fresh = drive_of(child, read.fresh);
    let was = std::mem::take(&mut child.owed);
    let missed = if was.ticks > 0 { was.drive } else { fresh };
    for j in 0..steps {
        let instants = step_instants(end - (steps - 1 - j), read.tick_hz);
        let clock = (instants, read.dt_s, read.need);
        let drive = if j + 1 < steps { missed } else { fresh };
        match step_driven_child(realm, child, drive, read.ambient, clock, read.place_of) {
            None => {
                let ticks = owed - j;
                let earlier = ((was.ticks > 0) & (j == 0)).then_some(was.before);
                let before = Gap::before_the_wait(earlier, ticks);
                let caught_up_next = ticks < read.bound + before;
                child.owed = Owed {
                    ticks,
                    before,
                    drive,
                    ahead_s: f64::from(u8::from(caught_up_next)) * ticks as f64 * read.dt_s,
                };
                return Walked {
                    steps: j,
                    rests: false,
                    waits: true,
                };
            }
            Some(true) => {
                return Walked {
                    steps: j + 1,
                    rests: true,
                    waits: false,
                };
            }
            Some(false) => {}
        }
    }
    Walked {
        steps,
        rests: false,
        waits: false,
    }
}

/// ★ THE GAP OF AN ARRIVAL (S1.9 part 1; the step 1 plan's §3.29 items 3 and 4): how many ordinary steps take its record
/// from the record's tick to the realm's tick. A record after the realm's tick takes none (`ahead`); a gap longer than the
/// ledger's window is not stepped (`refused`, its steps nought): the arrival joins the ordinary steps from now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gap {
    /// The ordinary steps over the gap.
    pub steps: u64,
    /// Whether the record's tick is after the realm's tick.
    pub ahead: bool,
    /// Whether the gap was longer than the window.
    pub refused: bool,
}

impl Gap {
    /// The gap from the record's tick `at` to the realm's tick `to`, within `bound` ticks.
    ///
    /// **Example.** A hull's record of tick 96 reaches the home planet's shard at its tick 100, and the ledger's window is
    /// 22 ticks: the gap takes 4 steps. A record of tick 0 at tick 100 is refused: no step.
    #[must_use]
    pub fn of(at: vd_core::ids::UniverseTick, to: vd_core::ids::UniverseTick, bound: u64) -> Gap {
        let gap = to.0.saturating_sub(at.0);
        let refused = gap > bound;
        Gap {
            steps: gap * u64::from(!refused),
            ahead: at.0 > to.0,
            refused,
        }
    }

    /// ★ HOW MANY TICKS A THING WAS BEHIND WHEN ITS WAIT FOR ITS GROUND BEGAN (F8-16a; the step 1 plan's §3.124 item 4;
    /// rule W; found by a review): the gap of its hand-over, nought for any other thing. The window bounds the ticks of the
    /// wait, and this gap is not one of them, so the thing takes both when its ground is here. `behind` is how many ticks
    /// it is behind now, and `was` what an earlier tick of the same wait said (`None` where the wait begins now).
    ///
    /// **Example.** A crate's batch comes to the planet five seconds late, so it counts as one window old, and the ground
    /// under it is on its way from the disk for one tick. In the next tick the crate takes its window of steps, and the
    /// tick that it waited. Before, it took one step, and stood one window of its own flight behind for good.
    #[must_use]
    pub(crate) fn before_the_wait(was: Option<u64>, behind: u64) -> u64 {
        was.unwrap_or(behind.saturating_sub(1))
    }

    /// The gap counted in the shard's statistics: the longest gap stepped, an arrival ahead, a gap refused.
    pub(crate) fn count(self, stats: &mut crate::stub::StubStats) {
        stats.arrival_gap_ticks_max = stats.arrival_gap_ticks_max.max(self.steps);
        stats.arrival_ahead += u64::from(self.ahead);
        stats.arrival_gap_refused += u64::from(self.refused);
    }
}

/// ★ ONE ARRIVAL CAUGHT UP (S1.9 part 1): the child, its gap, and whether it came to rest during the catch-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaughtUp {
    /// The arriving child.
    pub child: vd_core::pose::RealmId,
    /// Its gap.
    pub gap: Gap,
    /// Whether it rests at the catch-up's end.
    pub rests: bool,
}

/// ★ THE CHILDREN AT REST (S1.5; the design's §6.4): a body at rest is not stepped and no pass visits it; an event wakes it
/// (its own push, a change of its support). And the count of the bodies the law stepped in its last pass (G-SCALE).
#[derive(Debug, Default)]
pub struct RestBook {
    at_rest: std::collections::BTreeMap<vd_core::pose::RealmId, DrivenChild>,
    stepped: u64,
    /// ★ How many steps of the last pass waited for their ground (rule W).
    waited: u64,
    /// ★ ITS REALM HELD GROUND AT THE LAST PASS (PH22): there an entry not in the law waits for the stand.
    holds_ground: bool,
}

impl RestBook {
    /// The child's entry out of the rest book, if it rests.
    pub(crate) fn take(&mut self, child: vd_core::pose::RealmId) -> Option<DrivenChild> {
        self.at_rest.remove(&child)
    }

    /// Whether a hand-over holds a child at rest.
    pub(crate) fn is_frozen(&self, child: vd_core::pose::RealmId) -> bool {
        self.at_rest.get(&child).is_some_and(|held| held.frozen)
    }
}

/// One driven child, as its parent holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivenChild {
    /// Where it is and how it is moving — written only here.
    pub state: AuthoredMotion,
    /// The freshest push and turn it stated, and the tick it stated them for.
    pub drive: ([i64; 3], [i64; 3]),
    /// The fence and instant of the freshest drive held, for latest-wins ordering.
    pub drive_at: (vd_core::fence::Fence, vd_core::ids::UniverseTick),
    /// What it declared it IS. `None` until it says so — a child that has not stated its facts is not
    /// integrated, because guessing a mass is worse than not moving it.
    pub facts: Option<BodyFacts>,
    /// The fence and instant of the freshest facts held.
    pub facts_at: (vd_core::fence::Fence, vd_core::ids::UniverseTick),
    /// ★ FROZEN FOR A HAND-OVER (the ruler switch, slice 2): the exterior was flushed to a new parent
    /// and the drive is no longer applied — the child coasts at the flushed velocity, exactly as the
    /// destination re-advances it, until the demote removes it or an abort thaws it.
    pub frozen: bool,
    /// ★ THE REST CLOCK (S1.5; ruling PH-Q11): the steps in a row at whose end it passed the rest test.
    pub slow_steps: u32,
    /// ★ CARRIED BY ITS GROUND (S1.5; ruling B81 Q6): its ground changed under it at rest, and the realm moves it with
    /// the ground over the ramp; the law does not step it until the ramp lands.
    pub carried: bool,
    /// ★ IN THE LAW (PH22; the step 1 plan §3.26 item 4): the stand entered it, a push that is not nought woke it, it
    /// arrived by a crossing, or the law moved it. An entry that its facts or a nought drive opened is not in the law: in a
    /// realm that holds ground the law does not step it (it waits for the stand, on its final ground); in a realm that
    /// holds no ground the law steps it as before PH22, and at its first step that moves it, it is in the law (a body in
    /// flight never waits). Example: hull 21's facts reach the planet before the 16 m tile under its berth; the
    /// hull stays at its berth until the tile comes, then falls once onto the valley floor.
    pub in_law: bool,
    /// ★ WHAT IT OWES WHILE IT WAITS FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122): the steps that it did
    /// not take while its ground was on its way from the realm's own store. All nought for a child that waits for
    /// nothing.
    pub owed: Owed,
}

impl DrivenChild {
    /// Whether the stand has it, so that no pass steps it: its ground carries it over the ramp, or it waits for its final
    /// ground (PH22) in a realm that holds ground.
    fn is_the_stands(&self, holds_ground: bool) -> bool {
        self.carried | (holds_ground & !self.in_law)
    }

    /// ★ The child did not live from the tick `from` to the tick `to`: it goes on beside the body that holds it (F8-16b;
    /// [`crate::stub::beside`]). For how many ticks a body held it so.
    fn goes_on_beside(
        &mut self,
        beside: &crate::stub::beside::Beside<'_>,
        (from, to): (vd_core::ids::UniverseTick, vd_core::ids::UniverseTick),
    ) -> u64 {
        let ticks = to.0.saturating_sub(from.0);
        let gone = (ticks > 0)
            .then(|| beside.motion(self.state, from, to))
            .flatten();
        self.state = gone.unwrap_or(self.state);
        u64::from(gone.is_some()) * ticks
    }

    /// ★ THE MOTION THAT THE REALM'S BOOK WRITES FOR IT (F8-15d, rule W; the step 1 plan's §3.122): its own motion; and
    /// where it waits for its ground, that motion carried on by its own speed and spin over the ticks that it missed
    /// ([`Owed::ahead_s`]). So a hull that waits does not stand still in every picture and then jump, and a player who
    /// steps out of it is placed where the hull is at that tick.
    fn written(&self) -> AuthoredMotion {
        if self.owed.ticks == 0 {
            return self.state;
        }
        let (ahead_s, tier) = (self.owed.ahead_s, self.state.tier());
        let (vel, spin) = (self.state.vel_mps(), self.state.spin_radps());
        AuthoredMotion::new(
            self.state.place().translated(vel * ahead_s, tier),
            vel,
            kinematics::turned(self.state.orient(), spin, ahead_s),
            spin,
            tier,
        )
    }
}

/// ★ A CHILD'S DRIVE ARRIVES — admitted, or refused and counted (D-MOVE-2).
///
/// The guards mirror every other up-lane's, in the same order, for the same reasons:
/// 1. **MISROUTE** — the sender must be one of MY OWN direct children. A realm integrates what it
///    holds and nothing else.
/// 2. **UNATTESTED** — the byte must come from the node the directory places at that child. A deposed
///    incarnation's push is not this child's push.
/// 3. **CAPABILITY** — I must do physics for what is inside me. Checked here at runtime rather than by
///    installing different systems, because the same systems are installed everywhere and the profile
///    decides what they DO (HR3).
/// 4. **STALE** — latest-wins by (fence, instant). An out-of-order datagram is old news; on this lane
///    the next tick already carries the whole intent again.
///
/// ★ **THERE IS NO VALUE GUARD, AND THAT IS THE INTEGER GRID PAYING FOR ITSELF.** The interest lane
/// beside this one must refuse a distance that is not a distance, because a float can arrive as `NaN`.
/// A whole number cannot: every bit pattern that decodes is a lawful push. The guard that lane needs
/// does not exist here, because there is nothing it could catch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_child_drive(
    cd: vd_wire::intershard::ChildDrive,
    from: vd_core::ids::NodeId,
    own_realm: vd_core::pose::RealmId,
    integrates_children: bool,
    child_nodes: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_core::ids::NodeId>,
    (parked, stood, tier): (glam::DQuat, vd_core::pose::LatticePos, vd_core::pose::Tier),
    held: &mut DrivenChildren,
    stats: &mut super::StubStats,
) {
    let child = cd.child.lowered();
    if cd.child.parent().map(|p| p.lowered()) != Some(own_realm) {
        stats.child_drive_misrouted += 1;
        return;
    }
    if child_nodes.get(&child) != Some(&from) {
        stats.child_drive_unattested += 1;
        return;
    }
    if !integrates_children {
        stats.child_drive_uncapable += 1;
        return;
    }
    let entry = lane_entry(held, child, first_state(parked, stood, tier), "drive");
    if (cd.child_fence, cd.at) < entry.drive_at {
        stats.child_drive_stale += 1;
        return;
    }
    stats.child_drive_received += 1;
    entry.drive = (cd.push, cd.turn);
    entry.drive_at = (cd.child_fence, cd.at);
    // ★ ITS OWN PUSH WAKES IT (S1.5; the design's §6.4: an event, never a check each tick): a push or a turn that is not
    // nought takes it out of the rest set at the tick its drive is admitted, and ends a ramp that carries it; the law
    // takes its first step at the next pass, as for any drive.
    if (cd.push != [0; 3]) | (cd.turn != [0; 3]) {
        held.wake(child);
    }
}

/// ★ A CHILD'S FACTS ARRIVE — the same four guards, plus the one this lane needs and the drive lane
/// does not (D-MOVE-2).
///
/// **THE LAWFUL-BODY GUARD.** A mass of zero divides by zero in the drag term, and a negative area is
/// not an area. Refused WHOLE rather than clamped to something plausible: a hull quietly given a
/// made-up mass flies wrong forever and nobody ever finds out, while a refusal is counted and visible.
///
/// ★ F8-16c, RULE B-4 (ii) (ruling PH83; the step 1 plan's §3.125): it says what became of them ([`FactsCame`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_child_facts(
    cf: vd_wire::intershard::ChildFacts,
    from: vd_core::ids::NodeId,
    own_realm: vd_core::pose::RealmId,
    integrates_children: bool,
    child_nodes: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_core::ids::NodeId>,
    (parked, stood, tier): (glam::DQuat, vd_core::pose::LatticePos, vd_core::pose::Tier),
    held: &mut DrivenChildren,
    stats: &mut super::StubStats,
) -> FactsCame {
    let child = cf.child.lowered();
    if cf.child.parent().map(|p| p.lowered()) != Some(own_realm) {
        stats.child_facts_misrouted += 1;
        return FactsCame::Passed;
    }
    if child_nodes.get(&child) != Some(&from) {
        stats.child_facts_unattested += 1;
        return FactsCame::TooEarly;
    }
    if !integrates_children {
        stats.child_drive_uncapable += 1;
        return FactsCame::Answered;
    }
    if (cf.mass_g == 0) | (cf.cross_section_mm2 == 0) {
        stats.child_facts_unlawful += 1;
        return FactsCame::Answered;
    }
    // Facts that arrive never wake a child at rest: what it IS changes no force on a body at rest.
    let entry = lane_entry(held, child, first_state(parked, stood, tier), "facts");
    if (cf.child_fence, cf.at) < entry.facts_at {
        stats.child_facts_stale += 1;
        return FactsCame::Passed;
    }
    stats.child_facts_received += 1;
    entry.facts = Some(BodyFacts {
        mass_kg: cf.mass_g as f64 / 1000.0,
        cross_section_m2: cf.cross_section_mm2 as f64 / 1.0e6,
        drag_coefficient: f64::from(cf.drag_micro) / 1.0e6,
    });
    entry.facts_at = (cf.child_fence, cf.at);
    FactsCame::Answered
}

/// ★ WHAT BECAME OF A CHILD'S FACTS (F8-16c, rule B-4 (ii); ruling PH83; the step 1 plan's §3.125).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FactsCame {
    /// Refused, because the directory did not name yet the computer that they came from. The child says them again only
    /// where somebody asks.
    TooEarly,
    /// They have their answer: this realm took them, or it has no use for them.
    Answered,
    /// They change nothing: they name another parent, or this realm holds newer ones.
    Passed,
}

/// The entry an up-lane admits into: the held one, or `first` opened for it — ★ with one log line when the lane opens it
/// (PH22; §3.26: the evidence of when a child's facts or drive came, against the stand's lines). Example: hull 21's facts
/// reach the planet before its 16 m tile; this line comes before the stand's "waits for its final ground".
fn lane_entry<'a>(
    held: &'a mut DrivenChildren,
    child: vd_core::pose::RealmId,
    first: DrivenChild,
    lane: &'static str,
) -> &'a mut DrivenChild {
    if held.held_mut(child).is_none() {
        tracing::info!(
            ?child,
            lane,
            "an up-lane opens a child's entry: it is in the law once the stand enters it, a push wakes it or the law \
             moves it (PH22)"
        );
    }
    held.held_or_open(child, first)
}

/// ★ A CHILD'S FIRST ENTRY, opened by its first drive or its first facts: at rest at the place its parent stood it, in
/// the attitude its berth left it, with no push and no facts yet.
fn first_state(
    parked: glam::DQuat,
    stood: vd_core::pose::LatticePos,
    tier: vd_core::pose::Tier,
) -> DrivenChild {
    DrivenChild {
        // ★ WHERE ITS PARENT STOOD IT (ruling B81 Q6, 2026-10-13): a child lifted onto its parent's ground starts from
        // the lifted place, never from its berth under the ground. ★ THE ATTITUDE IT WAS PARKED IN (2026-09-27): the
        // first state a child's drive is integrated from starts where its berth left it, so its yaw turns about its
        // own up.
        state: AuthoredMotion::new(stood, glam::DVec3::ZERO, parked, glam::DVec3::ZERO, tier),
        drive: ([0; 3], [0; 3]),
        drive_at: (
            vd_core::fence::Fence::GENESIS,
            vd_core::ids::UniverseTick(0),
        ),
        facts: None,
        facts_at: (
            vd_core::fence::Fence::GENESIS,
            vd_core::ids::UniverseTick(0),
        ),
        frozen: false,
        slow_steps: 0,
        carried: false,
        in_law: false,
        owed: Owed::default(),
    }
}

impl DrivenChildren {
    /// ★ ONE TICK FOR EVERY DRIVEN CHILD THIS REALM HOLDS — the parent's physics pass.
    ///
    /// **A CHILD THAT HAS NOT STATED ITS FACTS IS NOT MOVED.** Its mass decides its drag and, later,
    /// its impacts. Guessing one would fly the hull wrong forever and silently; leaving it still is
    /// visible the moment anybody looks. This is the same discipline as the ban on decoding a durable
    /// blob to a default.
    ///
    /// **NO WALK OF ANYTHING BUT THE DRIVEN SET (SL9).** A realm may hold a hundred and fifty thousand
    /// children; this touches only the ones that push themselves, which is the set that actually needs
    /// integrating.
    #[cfg(test)]
    pub(crate) fn advance_all(
        &mut self,
        now: vd_core::ids::UniverseTick,
        stale_after_ticks: u64,
        ambient: &Ambient,
        dt_s: f64,
    ) {
        self.advance_all_in(
            now,
            stale_after_ticks,
            ambient,
            (dt_s, 1.0 / dt_s, u64::MAX),
            false,
            &|_, _| Place::OPEN,
        );
    }

    /// The universe tick of the book's last pass; none before the first one.
    #[must_use]
    pub(crate) fn last_pass(&self) -> Option<vd_core::ids::UniverseTick> {
        self.1
    }

    /// ★ A TICK THAT NO CHILD LIVES (F8-3, the freeze: ruling PH62, the step 1 plan's §3.92 item 3 (e); ★ F8-16b, rules 3
    /// and 5, [`crate::stub::beside`]): the realm is paused, or its computer hung for longer than a window and `now` is one
    /// of those ticks. No child steps, and the book's last pass is `now`, so none catches that time up. Each awake child goes
    /// on beside the body that holds it, from the last tick that it lived. The wait for its ground (rule W) or for its own
    /// lease ends there. An arrival counts its ticks from its own record on. The children that a body held, and for how many
    /// ticks.
    ///
    /// **Example.** The galaxy's computer loses its link to the orchestrator for 6 s; at the resume a ship in the galaxy goes
    /// on from where it stopped, and does not jump 6 s along its path. A cargo hull in a star system that pauses stays beside
    /// the planet that it flew with, on each page of the star system's book.
    pub(crate) fn hold_at(
        &mut self,
        now: vd_core::ids::UniverseTick,
        beside: &crate::stub::beside::Beside<'_>,
    ) -> Vec<(vd_core::pose::RealmId, u64)> {
        let last = self.1.replace(now).unwrap_or(now);
        let arrivals = &self.3;
        let awake = self.0.iter_mut();
        let awake = awake.filter(|(child, _)| !arrivals.contains_key(child));
        let gone = awake.map(|(child, held)| {
            let owed = std::mem::take(&mut held.owed);
            let lived = vd_core::ids::UniverseTick(last.0.saturating_sub(owed.ticks));
            (*child, held.goes_on_beside(beside, (lived, now)))
        });
        gone.filter(|(_, ticks)| *ticks > 0).collect()
    }

    /// ★ A CHILD WAITS FOR ITS OWN LEASE behind its realm's pause (F8-16b, rule 5; [`crate::stub::beside`]), before the pass of
    /// the tick `now`: it owes the ticks since the resume, as one that waits for its ground owes them ([`Owed`]), each a step
    /// of `dt_s` seconds. The pass behind its lease takes them, one window of `bound` ticks at most: the oldest ones past it
    /// are ticks that it did not live, and it goes on beside the body that holds it over them. The realm's book writes it
    /// where its own speed takes it. The children that a body held so, and for how many ticks. ★ A child that the stand has
    /// owes nothing: no pass would have stepped it (FOUND by a reader: a hull parked over ground that was not final yet took
    /// all the ticks of its lease at once, when it settled).
    ///
    /// **Example.** The star system goes on behind a pause, and the lease of a cargo hull comes back four ticks later. For
    /// these four ticks the hull glides on in the picture, and then it takes its four steps.
    pub(crate) fn wait_for_their_leases(
        &mut self,
        now: vd_core::ids::UniverseTick,
        (bound, dt_s): (u64, f64),
        beside: &crate::stub::beside::Beside<'_>,
    ) -> Vec<(vd_core::pose::RealmId, u64)> {
        let (last, holds_ground) = (self.1.unwrap_or(now), self.2.holds_ground);
        let mut gone = Vec::new();
        for child in self.4.keys().filter(|child| !self.3.contains_key(child)) {
            let Some(held) = self.0.get_mut(child) else {
                continue; // it rests, and no pass steps it
            };
            if held.is_the_stands(holds_ground) {
                held.owed = Owed::default();
                continue;
            }
            let at = last.0.saturating_sub(held.owed.ticks);
            let oldest = at.max((now.0 + 1).saturating_sub(bound));
            let (from, to) = (
                vd_core::ids::UniverseTick(at),
                vd_core::ids::UniverseTick(oldest),
            );
            gone.push((*child, held.goes_on_beside(beside, (from, to))));
            // Where its lease comes back while its ground is on its way, that wait has a window of its own.
            let ticks = now.0.saturating_sub(oldest);
            held.owed = Owed {
                ticks,
                before: ticks,
                ahead_s: ticks as f64 * dt_s,
                ..Owed::default()
            };
        }
        gone.retain(|(_, ticks)| *ticks > 0);
        gone
    }

    /// ★ AN ARRIVAL WHOSE LEASE CAME LATE (F8-16b, rule 5), at the realm's tick `now`: its realm was paused when it landed. It
    /// counts as one of the window's oldest tick, as each other arrival does (F8-16a), and it goes on from its record to there
    /// beside the body that holds it. Before, it took no step of its gap, and stood where its record was made. ★ For as long
    /// as its lease is not here it owes its window of ticks, each of `dt_s` seconds and with no push, so the realm's book
    /// writes it where its own speed takes it (FOUND by a reader: it was written one window behind). For how many ticks a body
    /// held an arrival so.
    ///
    /// **Example.** A hull flies out of a planet's realm at 30 km/s round the star, and the star system's computer is paused
    /// in that moment for six seconds. The hull is beside the planet when the star system goes on. Its own lease comes two
    /// ticks later, and a player who leaves the hull in one of these ticks is beside it. Before, the player was 85 km away.
    pub(crate) fn arrivals_go_on_beside(
        &mut self,
        now: vd_core::ids::UniverseTick,
        (bound, dt_s): (u64, f64),
        beside: &crate::stub::beside::Beside<'_>,
    ) -> u64 {
        let mut gone = 0;
        for (child, at) in &mut self.3 {
            let Some(held) = self.0.get_mut(child) else {
                continue; // it left again
            };
            let oldest = vd_core::ids::UniverseTick(at.0.max(now.0.saturating_sub(bound)));
            let from = std::mem::replace(at, oldest);
            gone += held.goes_on_beside(beside, (from, oldest));
            if self.4.contains_key(child) {
                let ticks = now.0.saturating_sub(oldest.0);
                held.owed = Owed {
                    ticks,
                    before: Gap::before_the_wait(None, ticks),
                    ahead_s: ticks as f64 * dt_s,
                    ..Owed::default()
                };
            }
        }
        gone
    }

    /// ★ [`advance_all`](Self::advance_all) WITH EACH CHILD'S PLACE (ruling B143): `place_of` answers where a child's
    /// berth is and what ground is under it now — read afresh every step, so a falling hull meets the ground the step it
    /// reaches it.
    ///
    /// ★ THE INSTANTS (S1.4): the step `j` of `n` ends at the universe tick `now − (n − 1 − j)` and starts one tick
    /// before, each read in seconds at `tick_hz` — the clock's own instants. `dt_s` is the step's length (the tick's
    /// times the shard's time factor): the time factor dilates the step, never the clock.
    ///
    /// ★ ONLY THE CHILDREN IN THE LAW WHERE THE REALM HOLDS GROUND (PH22; the step 1 plan §3.26 item 4): with
    /// `holds_ground`, an entry that its facts or a nought drive opened is not stepped — the stand enters it on its final
    /// ground, or a push that is not nought puts it in the law. Where the realm holds no ground, the law steps it as
    /// before PH22.
    ///
    /// ★ A CHILD WAITS FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122): a child whose floor is on its way
    /// from the realm's own store takes no step, and owes it ([`walk_child`]). When its ground is here it takes the
    /// steps that it owes with the pass's own, within `bound` ticks of its wait (the ledger's window; ★ the gap of its
    /// hand-over comes on top, [`Owed::before`]); past the window it takes the
    /// pass's step alone, and goes on from where it was. While it waits the realm's book writes it where its own speed
    /// takes it ([`DrivenChildren::written_of`]), and no hand-over ships it (`MovingChildren::waits_for_ground`).
    pub(crate) fn advance_all_in<'g>(
        &mut self,
        now: vd_core::ids::UniverseTick,
        stale_after_ticks: u64,
        ambient: &Ambient,
        (dt_s, tick_hz, bound): (f64, f64, u64),
        holds_ground: bool,
        place_of: &dyn Fn(vd_core::pose::RealmId, &AuthoredMotion) -> Place<'g>,
    ) -> Vec<vd_core::pose::RealmId> {
        // The first advance ever is one step; after that, one step per universe tick elapsed.
        let steps = self.1.map_or(1, |last| now.0.saturating_sub(last.0));
        self.1 = Some(now);
        self.2.holds_ground = holds_ground;
        let read = StepsRead {
            fresh: (now, stale_after_ticks),
            ambient,
            tick_hz,
            dt_s,
            need: vd_core::law::rest_steps(dt_s),
            bound,
            place_of,
        };
        let (mut stepped, mut waited, mut rested) = (0_u64, 0_u64, Vec::new());
        for j in 0..steps {
            let end = now.0 - (steps - 1 - j);
            let mut now_at_rest = Vec::new();
            // ★ ONLY THE AWAKE (S1.5): the children at rest are in the rest book, so this loop never reaches them (SL9).
            for (realm, child) in &mut self.0 {
                // ★ F8-3: a paused child takes no step until its lease comes back (the fifth field). ★ F8-16b: it owes them.
                if child.is_the_stands(holds_ground) | self.4.contains_key(realm) {
                    continue;
                }
                let owed = child.owed.ticks + 1;
                let take = if owed > bound + child.owed.before {
                    1
                } else {
                    owed
                };
                let walked = walk_child(*realm, child, (owed, take, end), &read);
                stepped += walked.steps;
                waited += u64::from(walked.waits);
                if walked.rests {
                    now_at_rest.push(*realm);
                }
            }
            for realm in now_at_rest {
                self.rest(realm);
                rested.push(realm);
            }
        }
        self.2.stepped = stepped;
        self.2.waited = waited;
        rested
    }

    /// ★ How many steps of the last pass waited for their ground (rule W; [`DrivenChildren::advance_all_in`]).
    #[must_use]
    pub(crate) fn waited_last(&self) -> u64 {
        self.2.waited
    }

    /// ★ THE ARRIVALS CAUGHT UP (S1.9 part 1, rulings PH-Q6 and PH16; the step 1 plan's §3.29 item 4): each child adopted at
    /// its record since the last call is stepped from its record's tick to the tick of the book's last pass, one ordinary
    /// step for each tick of the gap at that tick's own instants, by the pass's own step ([`step_driven_child`]). So it
    /// stands where the book's passes would have taken it, bit for bit. A record after that tick takes no step; a gap longer
    /// than `bound` ticks takes no step and is refused ([`Gap::of`]). A child that comes to rest during its catch-up rests at
    /// once. The list of arrivals is emptied. Before the book's first pass an arrival takes no step. ★ An arrival whose
    /// ground is on its way owes the rest of its gap, and the passes take it (rule W).
    ///
    /// **Example.** A hull leaves a station's realm and falls into the home planet's realm. The planet's shard takes its
    /// record of tick 96 at tick 100, after its pass of tick 100: the hull takes the four steps of the planet's field and
    /// turn that the pass would have given it, and it falls on with no hitch.
    pub(crate) fn catch_up_arrivals<'g>(
        &mut self,
        stale_after_ticks: u64,
        ambient: &Ambient,
        (dt_s, tick_hz): (f64, f64),
        bound: u64,
        place_of: &dyn Fn(vd_core::pose::RealmId, &AuthoredMotion) -> Place<'g>,
    ) -> Vec<CaughtUp> {
        let arrivals = std::mem::take(&mut self.3);
        let mut caught = Vec::new();
        for (realm, at) in arrivals {
            // ★ F8-3: a paused child's arrival waits for its lease (it stays in the arrivals).
            if self.4.contains_key(&realm) {
                self.3.insert(realm, at);
                continue;
            }
            let to = self.1.unwrap_or(at);
            let gap = Gap::of(at, to, bound);
            let read = StepsRead {
                fresh: (to, stale_after_ticks),
                ambient,
                tick_hz,
                dt_s,
                need: vd_core::law::rest_steps(dt_s),
                bound,
                place_of,
            };
            let mut walked = Walked::default();
            if let Some(child) = self.0.get_mut(&realm) {
                walked = walk_child(realm, child, (gap.steps, gap.steps, to.0), &read);
            }
            if walked.rests {
                self.rest(realm);
            }
            caught.push(CaughtUp {
                child: realm,
                gap,
                rests: walked.rests,
            });
        }
        caught
    }

    /// ★ THE CHILD RESTS (S1.5; the design's §6.4): the seam writes nought speed and nought spin into its record, at its
    /// place and facing, and the child leaves the awake set for the rest book.
    pub(crate) fn rest(&mut self, child: vd_core::pose::RealmId) {
        if let Some(mut held) = self.0.remove(&child) {
            held.state = AuthoredMotion::new(
                held.state.place(),
                glam::DVec3::ZERO,
                held.state.orient(),
                glam::DVec3::ZERO,
                held.state.tier(),
            );
            held.slow_steps = 0;
            self.2.at_rest.insert(child, held);
        }
    }

    /// ★ THE CHILD WAKES (S1.5): out of the rest book into the awake set, its rest clock at nought; a child its ground
    /// carries is carried no more (a push ends the ramp); ★ a child not in the law enters it (PH22: its push). Whether it
    /// was at rest.
    pub(crate) fn wake(&mut self, child: vd_core::pose::RealmId) -> bool {
        if let Some(held) = self.0.get_mut(&child) {
            held.carried = false;
            held.in_law = true;
            return false;
        }
        let Some(mut held) = self.2.at_rest.remove(&child) else {
            return false;
        };
        held.slow_steps = 0;
        held.carried = false;
        held.in_law = true;
        self.0.insert(child, held);
        true
    }

    /// ★ ITS GROUND CARRIES IT (S1.5; ruling B81 Q6): a child at rest whose ground changed under it leaves the rest book
    /// at this tick, and the realm moves it with its ground over the ramp; the law does not step it.
    pub(crate) fn carry(&mut self, child: vd_core::pose::RealmId) {
        if self.wake(child)
            && let Some(held) = self.0.get_mut(&child)
        {
            held.carried = true;
        }
    }

    /// ★ THE RAMP LANDS (S1.5): the law holds the child on its floor from now, and it rests again after the rule's time.
    pub(crate) fn land(&mut self, child: vd_core::pose::RealmId) {
        if let Some(held) = self.0.get_mut(&child) {
            held.carried = false;
            held.slow_steps = 0;
        }
    }

    /// The held entry of `child`, awake or at rest, or `first` opened awake for it.
    fn held_or_open(
        &mut self,
        child: vd_core::pose::RealmId,
        first: DrivenChild,
    ) -> &mut DrivenChild {
        if self.2.at_rest.contains_key(&child) {
            return self.2.at_rest.get_mut(&child).expect("held at rest");
        }
        self.0.entry(child).or_insert(first)
    }

    /// The held entry of `child`, awake or at rest.
    pub(crate) fn held_mut(&mut self, child: vd_core::pose::RealmId) -> Option<&mut DrivenChild> {
        let at_rest = self.2.at_rest.get_mut(&child);
        at_rest.or_else(|| self.0.get_mut(&child))
    }

    /// ★ THE REALM ENTERS A PARKED CHILD INTO THE LAW (S1.5; ruling PH-Q3): awake at its stood place, in its parked attitude,
    /// with no push and no facts — once its realm can answer its support. A child already held keeps its entry (its facts,
    /// its drive, its motion) and is in the law from now (PH22).
    pub(crate) fn enter(
        &mut self,
        child: vd_core::pose::RealmId,
        (parked, stood, tier): (glam::DQuat, vd_core::pose::LatticePos, vd_core::pose::Tier),
    ) {
        self.held_or_open(child, first_state(parked, stood, tier))
            .in_law = true;
    }

    /// ★ DOES THIS CHILD MOVE? The question the window lane's two-lane split asks, answered from the
    /// driven book (D-MOVE-2).
    ///
    /// A driven child moves the moment it is HELD, not only when its push is non-zero: a ship coasting
    /// at speed still changes place every tick, and a ship that stops pushing keeps its velocity. A
    /// zero-push test here would file a coasting hull as static and flood the reliable lane exactly as
    /// the missing test did. ★ A CHILD AT REST DOES NOT MOVE (S1.5): it is held, but not in the awake set. ★ NOR DOES
    /// A CHILD THAT WAITS FOR THE STAND (PH22): not in the law, in a realm that held ground at the last pass.
    #[must_use]
    pub fn moves(&self, child: vd_core::pose::RealmId) -> bool {
        self.0
            .get(&child)
            .is_some_and(|held| held.in_law | !self.2.holds_ground)
    }

    /// ★ THE CHILDREN THAT MOVE (PH22): the awake entries [`moves`](Self::moves) answers for — never a child at rest, nor
    /// one that waits for the stand.
    pub fn moving(&self) -> impl Iterator<Item = (vd_core::pose::RealmId, &DrivenChild)> + '_ {
        self.0
            .iter()
            .filter(|(_, held)| held.in_law | !self.2.holds_ground)
            .map(|(child, held)| (*child, held))
    }

    /// ★ DOES THE LAW STEP IT IN A REALM WITH GROUND (PH22)? Awake, in the law and not carried by its ground: a pilot's
    /// hull, a body that falls or settles. The stand asks this before any pass of the tick.
    #[must_use]
    pub fn law_steps(&self, child: vd_core::pose::RealmId) -> bool {
        self.0
            .get(&child)
            .is_some_and(|held| held.in_law & !held.carried)
    }

    /// ★ IS THIS CHILD IN THE LAW (PH22; the step 1 plan §3.26 item 4)? The stand entered it, a push that is not nought
    /// woke it, a crossing brought it, or the law moved it — never its facts or a nought drive alone. A child at rest is
    /// in the law.
    #[must_use]
    pub fn in_law(&self, child: vd_core::pose::RealmId) -> bool {
        self.0.get(&child).is_some_and(|held| held.in_law) | self.rests(child)
    }

    /// ★ IS THIS CHILD AT REST (S1.5)? Held in the rest book: no pass steps it.
    #[must_use]
    pub fn rests(&self, child: vd_core::pose::RealmId) -> bool {
        self.2.at_rest.contains_key(&child)
    }

    /// ★ DOES ITS GROUND CARRY IT (S1.5)? Awake, and moved by the ramp, not by the law.
    #[must_use]
    pub fn carried(&self, child: vd_core::pose::RealmId) -> bool {
        self.0.get(&child).is_some_and(|held| held.carried)
    }

    /// ★ G-SCALE (S1.5): the bodies the law stepped in its last pass (a body stepped twice in a pass of two universe ticks
    /// counts twice).
    #[must_use]
    pub fn stepped_last(&self) -> u64 {
        self.2.stepped
    }

    /// The children at rest, in order.
    pub fn at_rest(&self) -> impl Iterator<Item = vd_core::pose::RealmId> + '_ {
        self.2.at_rest.keys().copied()
    }

    /// Where this realm has authored a driven child to be, if it holds one — awake or at rest. The placement path reads
    /// this through ONE lookup, exactly as it reads the opaque motion book beside it — it never asks what KIND of thing
    /// the child is, which SL4 forbids by name.
    #[must_use]
    pub fn state_of(&self, child: vd_core::pose::RealmId) -> Option<AuthoredMotion> {
        self.0
            .get(&child)
            .or_else(|| self.2.at_rest.get(&child))
            .map(|c| c.state)
    }

    /// Whether `child`, awake or at rest, stated what it is ([`DrivenChild::facts`]).
    pub(crate) fn is_built(&self, child: vd_core::pose::RealmId) -> bool {
        let held = self.0.get(&child).or_else(|| self.2.at_rest.get(&child));
        held.is_some_and(|held| held.facts.is_some())
    }

    /// ★ THE MOTION THAT THE REALM'S BOOK WRITES FOR `child` (rule W; [`DrivenChild::written`]), awake or at rest:
    /// where it is, or, while it waits for its ground, where its own speed takes it.
    pub(crate) fn written_of(&self, child: vd_core::pose::RealmId) -> Option<AuthoredMotion> {
        self.0
            .get(&child)
            .or_else(|| self.2.at_rest.get(&child))
            .map(DrivenChild::written)
    }

    /// The children that move ([`moving`](Self::moving)), each with the motion that the realm's book writes for it.
    pub(crate) fn written(
        &self,
    ) -> impl Iterator<Item = (vd_core::pose::RealmId, AuthoredMotion)> + '_ {
        self.moving().map(|(child, held)| (child, held.written()))
    }
}

/// ★ THE REST TEST AT A STEP'S END (S1.5; the design's §6.4; the plan §3.23) for a driven child: [`rests_at_end`] on its
/// state, its facts and its frozen bit. Its own push and turn are tested by the caller.
fn passes_rest(child: &DrivenChild, ambient: &Ambient, place: &Place, t1: f64) -> bool {
    rests_at_end(
        &child.state,
        child.facts.as_ref(),
        child.frozen,
        ambient,
        place,
        t1,
    )
}

/// ★ THE ONE REST TEST AT A STEP'S END (S1.5; the design's §6.4; the plan §3.23; S1.8 moved it here so a hull and a loose
/// thing pass by the same code, the step 1 plan's §3.45 item 4): a support (its floor's contact, within the slop),
/// Coulomb's hold of the field with its level part at `t1`, the turning terms and the drag, slow on the record (ruling
/// PH-Q11), its spin under the rest speed at its reach, and not `frozen` (no hand-over holding it). The caller tests the
/// body's own push and turn. ★ What moves faster rests on nothing, so its floor is not read for that (F8-17a: it was three floors in each step
/// of each body).
///
/// **Example.** A piece of debris on the home planet's plain at the end of a step: its floor touches it, the pull presses
/// it into the floor with no sideways part, and its speed on the record is 0.4 mm/s — the step passes. At 1 mm/s it does
/// not.
pub(crate) fn rests_at_end(
    state: &AuthoredMotion,
    facts: Option<&BodyFacts>,
    frozen: bool,
    ambient: &Ambient,
    place: &Place,
    t1: f64,
) -> bool {
    let at = state.metres();
    let is_still = !frozen
        & vd_core::law::slow_on_record(state.motion_record(0).velocity)
        & vd_core::law::spin_slow(state.spin_radps(), place.reach_m);
    let floor = place.floor.as_deref().filter(|_| is_still);
    let Some(contact) = floor.and_then(|f| vd_core::law::contact_at(f, at)) else {
        return false; // it moves, or nothing supports it: it never rests in open space
    };
    let vel = state.vel_mps();
    let drag = facts.map_or(glam::DVec3::ZERO, |f| {
        let air = medium_at(ambient, at, t1);
        drag_accel(vel - air.wind_mps, f, air.density_kgpm3)
    });
    let frame = ambient.turn.map_or(glam::DVec3::ZERO, |w| {
        vd_core::law::turning_terms(w, at, vel)
    });
    let accel = ambient.pull_at_time(at, t1) + frame + drag;
    vd_core::law::touches_floor(at, contact.floor_m) & vd_core::law::held_by(&contact, accel)
}

/// ★ SILENCE MEANS NO FORCE (owner ruling 2026-08-31): *"when I exited the pilot chair I stop sending
/// the requests, so my forces will not come to the parent any more, so the parent stops applying them
/// — so acceleration stops, but speed is kept."*
///
/// A held push that never expired was WRONG, and dangerously so: a ship whose shard died, or whose
/// pilot simply let go, would have accelerated for ever. The per-tick lane states what a child is doing
/// THIS TICK, so a child that says nothing is doing nothing. Speed is untouched — nothing in space
/// removes it — and the hull coasts at whatever it reached.
///
/// **THE WINDOW CANNOT BE ZERO, and the reason is not packet loss.** Two shards do not tick in
/// lockstep: the child stamps its own tick and the parent applies on its own, so demanding an exact
/// match would discard nearly every lawful push. The window is a few ticks wide, derived from the tick
/// rate rather than chosen — at fifty ticks a second a lost message costs twenty milliseconds of
/// thrust, which nobody can see, while a dead shard stops thrusting within the window instead of never.
fn fresh_drive(
    child: &DrivenChild,
    now: vd_core::ids::UniverseTick,
    stale_after_ticks: u64,
) -> ([i64; 3], [i64; 3]) {
    let stated_at = child.drive_at.1.0;
    // Saturating: a drive stamped in the FUTURE (a child running ahead of its parent) is fresh, never
    // a huge negative age that would wrap into "ancient".
    let age = now.0.saturating_sub(stated_at);
    if age <= stale_after_ticks {
        child.drive
    } else {
        ([0; 3], [0; 3])
    }
}

/// ★ THE PUSH LEAVES THIS REALM — the producer the two lanes were built for (D-MOVE-2).
///
/// Runs on every shard, every tick, and does nothing on almost all of them: a realm that cannot push
/// itself has no stick to read and never speaks. That is the capability deciding what an installed
/// system DOES, rather than which systems exist (HR3).
///
/// **WHAT IT SENDS AND WHAT IT CANNOT.** Six whole numbers in this realm's OWN frame, its own name and
/// fence, and the tick they belong to. There is no field for a speed or a position, so this cannot
/// state half a placement however wrong the rest of it went (SL1 clause 3).
///
/// **IT SENDS EVERY TICK WHILE A STICK IS HELD, and stops the moment one is not.** The lane says what
/// this realm is doing THIS TICK, so silence is the honest way to say "nothing" — a pilot who leaves
/// the chair stops the acceleration and keeps the speed (owner, 2026-08-31).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_child_drive(
    self_driven: bool,
    own_coord: &vd_core::realm_coord::RealmCoord,
    realm_fence: Option<vd_core::fence::Fence>,
    at: vd_core::ids::UniverseTick,
    parent_node: Option<vd_core::ids::NodeId>,
    rating: &EngineRating,
    stick: Option<(glam::DVec3, [f32; 3])>,
    outbox: &mut crate::runtime::OutboundBox,
    stats: &mut super::StubStats,
) {
    // A realm with no engines, no parent to speak to, or nobody at the controls says nothing at all.
    // Three separate silences, and none of them is an error worth counting: most realms are all three.
    if !self_driven {
        return;
    }
    // Four silences, and none of them is an error worth counting: most realms are all four.
    //   - no engines, so nothing to state;
    //   - no parent resolved yet, so nobody to state it to;
    //   - nobody at the controls;
    //   - no realm fence yet, which means the directory has not granted this realm — a shard that
    //     cannot prove which incarnation it is must not speak for the realm, or a deposed one would.
    let (Some(parent), Some((push, turn_stick)), Some(fence)) = (parent_node, stick, realm_fence)
    else {
        return;
    };
    let (push, turn) = drive_from_stick(push, turn_stick, rating);
    outbox.push_flow(
        parent,
        // The UNRELIABLE carrier, deliberately: the next tick restates the whole intent, so a lost
        // datagram is corrected before anybody could read the gap. Reliability here would put a
        // retransmit of stale news in front of fresh news.
        crate::io::MsgClass::SignalDelta,
        &vd_wire::intershard::InterShardFlow::ChildDrive(vd_wire::intershard::ChildDrive {
            child: own_coord.clone(),
            child_fence: fence,
            at,
            push,
            turn,
        }),
    );
    stats.child_drive_sent += 1;
}

/// ★ THE PER-TICK SYSTEM that speaks for a self-driven realm (D-MOVE-2).
///
/// Installed on every shard and silent on almost all of them: a realm that cannot push itself has no
/// engines to state, so it returns before touching anything. That is the profile deciding what an
/// installed system DOES rather than which systems exist (HR3).
///
/// ⚠ **THE ENGINE RATING IS AN INTERIM CONSTANT, and it is the one number here that is not yet real.**
/// The owner's ruling lets a ship state its rated acceleration as a fact about itself, and a real hull
/// will derive it from the thrusters actually built into it (P6/P9). Until blocks exist there is
/// nothing to derive it FROM, so this is a stated rating for one fixture ship — recorded in the ledger
/// as interim, never a shipped default for every hull in the world.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn emit_own_drive(
    config: bevy_ecs::prelude::Res<super::StubConfig>,
    identity: bevy_ecs::prelude::Res<crate::runtime::NodeIdentity>,
    clock: bevy_ecs::prelude::Res<crate::runtime::ClockSample>,
    authority: bevy_ecs::prelude::Res<super::RealmAuthority>,
    parent_node: bevy_ecs::prelude::Res<super::ParentRealmNode>,
    dots: bevy_ecs::prelude::Res<super::Dots>,
    own_body: bevy_ecs::prelude::Res<OwnBody>,
    mut stated: bevy_ecs::prelude::ResMut<StatedFacts>,
    mut stats: bevy_ecs::prelude::ResMut<super::StubStats>,
    mut outbox: bevy_ecs::prelude::ResMut<crate::runtime::OutboundBox>,
) {
    let self_driven = match identity.kind {
        crate::capability::NodeKind::Shard(profile) => profile.self_driven(),
        _ => false,
    };
    // THE PILOT AT THE CONTROLS. Today: any pilot this realm holds, which is the interim seam the
    // ruling describes. Later a SEAT names one, and only this line changes.
    // ★ A STALE STICK READS AS RELEASED (F8-6, ruling PH70; the step 1 plan's §3.100 item 4 (c) and (d)): the seat stays
    // the first slot that holds a stick (S1.7's interim), and past its life its push and turn read as nought; each tick
    // of it is counted where the realm flies on that stick (a realm whose walkers walk counts them in their own pass).
    let life = super::stick_life_ticks(&config);
    // ★ Whoever is still on the way in is not at the controls (F8-16a).
    let sits = |d: &&super::Dot| d.last_stick.is_some() && d.stands_at_the_controls();
    let seat = dots.0.values().find(sits);
    let now = (clock.local_tick, clock.universe_tick);
    let stick = seat.and_then(|d| d.pilot_stick_at(now, life));
    stats.stale_stick_ticks += u64::from(
        crate::stub::dot::flies_on_a_stick(&identity, &own_body)
            & seat.is_some_and(|d| !d.stick_is_held(now, life)),
    );
    // ★ THIS HULL'S OWN RATING, from its own row. A realm that has no body states no drive: a hull
    // whose facts nobody wrote is a hull nobody knows the mass of, and guessing one flies it wrong for
    // ever with nothing to say so. Silence is the honest answer, and it is the same silence a realm
    // with no engines gives.
    let Some(body) = own_body.0.as_ref() else {
        return;
    };
    let rating = rating_of(&body.facts);
    emit_child_drive(
        self_driven,
        &config.own_coord,
        authority.0,
        clock.universe_tick,
        parent_node.0,
        &rating,
        stick,
        &mut outbox,
        &mut stats,
    );
    // ★ WHAT I AM, on the reliable lane, only when it CHANGES. A parent needs this for the forces IT
    // applies — drag today, impacts later — and a change stated once and then lost would leave a parent
    // computing drag from a mass that is wrong for ever.
    emit_child_facts(
        self_driven,
        &config.own_coord,
        authority.0,
        clock.universe_tick,
        parent_node.0,
        body,
        &mut stated,
        &mut outbox,
        &mut stats,
    );
}

/// A stored hull's whole-number facts, read back as the rates the stick is scaled by.
///
/// The row stores whole units for the same reason the wire does — two processes must read one number
/// the same way — and this is the one place they become the rates a push is computed from.
fn rating_of(facts: &vd_core::built::BuiltFacts) -> EngineRating {
    EngineRating {
        max_push_mps2: off_grid(facts.max_push_micro_mps2, DRIVE_UNITS_PER_MPS2),
        max_turn_radps2: off_grid(facts.max_turn_micro_radps2, TURN_UNITS_PER_RADPS2),
    }
}

/// ★ WHAT THIS REALM LAST TOLD ITS PARENT IT IS (D-MOVE-2).
///
/// The facts lane is ON CHANGE ONLY, so something must remember what was said. Without this a realm
/// either repeats itself every tick — on the RELIABLE lane, which is the flood this design exists to
/// avoid — or says it once and never again, which loses it to a single dropped connection.
#[derive(Debug, Default, bevy_ecs::prelude::Resource)]
pub struct StatedFacts(pub(crate) Option<vd_core::built::BuiltFacts>);

/// ★ WHAT I AM — stated when it changes, and once per connection (D-MOVE-2).
///
/// **ONCE PER CONNECTION IS NOT BELT AND BRACES.** The carrier is at-least-once across a blip, but the
/// receiver's memory of what it has seen is RAM-only: a parent that restarts has forgotten everything.
/// So a child restates on a new parent route — redundancy applied exactly where it is needed, and
/// nowhere else.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_child_facts(
    self_driven: bool,
    own_coord: &vd_core::realm_coord::RealmCoord,
    realm_fence: Option<vd_core::fence::Fence>,
    at: vd_core::ids::UniverseTick,
    parent_node: Option<vd_core::ids::NodeId>,
    body: &vd_core::built::BuiltBody,
    stated: &mut StatedFacts,
    outbox: &mut crate::runtime::OutboundBox,
    stats: &mut super::StubStats,
) {
    if !self_driven {
        return;
    }
    let (Some(parent), Some(fence)) = (parent_node, realm_fence) else {
        return;
    };
    if stated.0 == Some(body.facts) {
        return; // unchanged — a declared property says nothing twice
    }
    // ★ RETAINED, AND THE GUARD CAUGHT ME FORGETTING IT. This arm is producer-less-reliable: it is
    // stated ONCE on a change and no timer re-drives it, so the carrier must keep it across a source
    // crash or the one-shot is silently lost — and a parent would compute drag from a mass that is
    // wrong for ever. The obligation was written into the wire when the arm was classified, and the
    // push site's own debug guard fired the first time this producer existed.
    outbox.push_flow_durable(
        parent,
        // The RELIABLE carrier: a change stated once and then lost would leave a parent computing drag
        // from a mass that is wrong for ever, with nothing to correct it.
        crate::io::MsgClass::Saga,
        &vd_wire::intershard::InterShardFlow::ChildFacts(vd_wire::intershard::ChildFacts {
            child: own_coord.clone(),
            child_fence: fence,
            at,
            mass_g: body.facts.mass_g,
            cross_section_mm2: body.facts.cross_section_mm2,
            drag_micro: body.facts.drag_micro,
            declared: vd_wire::intershard::DeclaredStates::default(),
        }),
        crate::io::Durability::Retained,
    );
    stated.0 = Some(body.facts);
    stats.child_facts_sent += 1;
}

#[cfg(test)]
mod tests {
    use super::{
        Ambient, AuthoredMotion, BodyFacts, EngineRating, Place, advance_driven, advance_driven_at,
        advance_driven_between, clamp_to_unit, drive_from_stick, on_grid,
    };
    use glam::{DQuat, DVec3};
    use vd_core::pose::{LatticePos, Tier};
    use vd_wire::intershard::DRIVE_UNITS_PER_MPS2;

    fn at_rest() -> AuthoredMotion {
        AuthoredMotion::new(
            LatticePos::ORIGIN,
            DVec3::ZERO,
            DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
        )
    }

    /// At rest at `at` metres from the frame's centre.
    fn at_rest_at(at: DVec3) -> AuthoredMotion {
        at_rest().at_place(LatticePos::from_metres(at, Tier::Fine))
    }

    /// A berth at the frame's origin, facing the frame's own axes, in the fine tier.
    fn berth() -> (DQuat, LatticePos, Tier) {
        (DQuat::IDENTITY, LatticePos::ORIGIN, Tier::Fine)
    }
    fn hull() -> BodyFacts {
        BodyFacts {
            mass_kg: 50_000.0,
            cross_section_m2: 12.0,
            drag_coefficient: 0.82,
        }
    }
    fn vacuum() -> Ambient {
        Ambient::uniform(DVec3::ZERO, 0.0)
    }

    fn rating() -> EngineRating {
        EngineRating {
            max_push_mps2: 4.0,
            max_turn_radps2: 0.5,
        }
    }

    /// A push straight along the nose (facing identity), as the stick states it.
    fn fwd_push(fwd: f32) -> glam::DVec3 {
        vd_core::kinematics::local_axes_from_movement([fwd, 0.0, 0.0])
    }

    #[test]
    fn full_forward_pushes_the_whole_rating_along_the_nose() {
        let (push, turn) = drive_from_stick(fwd_push(1.0), [0.0; 3], &rating());
        // The shared axis map sends "forward" to −Z, so a full forward stick is the rating on −Z and
        // nothing anywhere else. This pins the CONVENTION, not just the arithmetic: were the map to
        // drift, a ship would fly sideways and every test above this would still pass.
        assert_eq!(push, [0, 0, -4_000_000]);
        assert_eq!(turn, [0, 0, 0]);
    }

    #[test]
    fn a_still_stick_pushes_nothing() {
        let (push, turn) = drive_from_stick(glam::DVec3::ZERO, [0.0; 3], &rating());
        assert_eq!(push, [0, 0, 0]);
        assert_eq!(turn, [0, 0, 0]);
    }

    #[test]
    fn reverse_is_the_same_push_pointing_the_other_way() {
        let (fwd, _) = drive_from_stick(fwd_push(1.0), [0.0; 3], &rating());
        let (back, _) = drive_from_stick(fwd_push(-1.0), [0.0; 3], &rating());
        // ★ THE LANE NAMES NO MANOEUVRE. Reverse is not a mode, a flag or a second arm — it is the
        // same three numbers with their sign flipped, which is the whole reason the contract can carry
        // every future way to fly without growing.
        assert_eq!(back, [-fwd[0], -fwd[1], -fwd[2]]);
    }

    #[test]
    fn a_diagonal_stick_is_not_stronger_than_a_straight_one() {
        let (straight, _) = drive_from_stick(fwd_push(1.0), [0.0; 3], &rating());
        let (corner, _) = drive_from_stick(
            vd_core::kinematics::local_axes_from_movement([1.0, 1.0, 1.0]),
            [0.0; 3],
            &rating(),
        );
        let mag = |v: [i64; 3]| ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sqrt();
        // Without the clamp a corner would push about 1.73 times harder than straight ahead, so a
        // hull's strongest direction would be a diagonal — and every pilot would fly at an angle.
        assert!(
            (mag(corner) - mag(straight)).abs() < 2.0,
            "corner {corner:?} vs straight {straight:?}"
        );
    }

    #[test]
    fn the_turn_stick_drives_the_turn_and_leaves_the_push_alone() {
        let (push, turn) = drive_from_stick(glam::DVec3::ZERO, [1.0, 0.0, 0.0], &rating());
        assert_eq!(push, [0, 0, 0]);
        assert_eq!(turn, [0, 0, -500_000]);
    }

    #[test]
    fn a_short_stick_is_kept_as_it_is() {
        // The false arm of the clamp: a half-pushed stick must stay half, or a light touch would fly
        // like a full one.
        let v = clamp_to_unit(glam::DVec3::new(0.5, 0.0, 0.0));
        assert_eq!(v, glam::DVec3::new(0.5, 0.0, 0.0));
    }

    #[test]
    fn a_long_stick_is_shortened_but_keeps_its_direction() {
        let v = clamp_to_unit(glam::DVec3::new(3.0, 4.0, 0.0));
        assert!((v.length() - 1.0).abs() < 1e-12);
        assert!((v.x - 0.6).abs() < 1e-12);
        assert!((v.y - 0.8).abs() < 1e-12);
    }

    #[test]
    fn a_number_lands_on_the_grid_rounded_away_from_zero() {
        assert_eq!(on_grid(1.0, DRIVE_UNITS_PER_MPS2), 1_000_000);
        assert_eq!(on_grid(-1.0, DRIVE_UNITS_PER_MPS2), -1_000_000);
        // Symmetric about zero: an equal push each way encodes to equal magnitudes.
        assert_eq!(on_grid(0.0000005, DRIVE_UNITS_PER_MPS2), 1);
        assert_eq!(on_grid(-0.0000005, DRIVE_UNITS_PER_MPS2), -1);
    }

    #[test]
    fn a_broken_rating_coasts_rather_than_panicking() {
        // The false arm of the finite test. A ship that coasts is recoverable; a ship that panics
        // takes its crew with it.
        assert_eq!(on_grid(f64::NAN, DRIVE_UNITS_PER_MPS2), 0);
        assert_eq!(on_grid(f64::INFINITY, DRIVE_UNITS_PER_MPS2), 0);
        let broken = EngineRating {
            max_push_mps2: f64::NAN,
            max_turn_radps2: 0.5,
        };
        let (push, _) = drive_from_stick(fwd_push(1.0), [0.0; 3], &broken);
        assert_eq!(push, [0, 0, 0]);
    }

    #[test]
    fn an_absurd_rating_saturates_rather_than_flipping_direction() {
        let huge = EngineRating {
            max_push_mps2: 1.0e30,
            max_turn_radps2: 0.5,
        };
        let (push, _) = drive_from_stick(fwd_push(1.0), [0.0; 3], &huge);
        // Saturating, never wrapping: the strongest lawful push beats a push that reverses.
        assert_eq!(push[2], i64::MIN);
    }

    #[test]
    fn a_push_becomes_speed_and_speed_becomes_distance() {
        // Four metres per second, per second, for one tick of a fiftieth of a second.
        let after = advance_driven(
            &at_rest(),
            [4_000_000, 0, 0],
            [0; 3],
            Some(&hull()),
            &vacuum(),
            0.02,
        );
        assert!(
            (after.vel_mps().x - 0.08).abs() < 1e-12,
            "vel {:?}",
            after.vel_mps()
        );
        // ★ THE SPLIT STEP (S1.4, the plan §3.22 part 3 item 1): with a constant push it is exact —
        // ½ × 4 m/s² × (0.02 s)² = 0.8 mm, which the record's grid holds (800 µm in the first fine cell).
        assert!(
            (after.metres().x - 0.000_8).abs() < 1e-12,
            "pos {:?}",
            after.metres()
        );
    }

    #[test]
    fn the_parent_rotates_the_childs_own_frame_push_into_its_own() {
        // The child says "push me along MY x". It is facing a quarter turn about Z, so in the
        // PARENT's frame that is +y. The child never knows this — it cannot, because knowing where its
        // nose points in the parent IS knowing where it is (SL1).
        let facing = AuthoredMotion::new(
            LatticePos::ORIGIN,
            DVec3::ZERO,
            DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            DVec3::ZERO,
            Tier::Fine,
        );
        let after = advance_driven(
            &facing,
            [1_000_000, 0, 0],
            [0; 3],
            Some(&hull()),
            &vacuum(),
            1.0,
        );
        assert!(
            after.vel_mps().x.abs() < 1e-9,
            "x should be ~0: {:?}",
            after.vel_mps()
        );
        assert!(
            (after.vel_mps().y - 1.0).abs() < 1e-9,
            "y should be 1: {:?}",
            after.vel_mps()
        );
    }

    /// The home planet's radius and its surface pull (the test's own numbers, the home charter's words).
    const R_HOME: f64 = 6.4e6;
    const G_HOME: f64 = 9.818;

    /// A body's field: its point mass at the frame's origin.
    fn body_field(turn: Option<DVec3>) -> Ambient {
        let gm = G_HOME * R_HOME * R_HOME;
        Ambient {
            field: Some(vd_core::law::FieldFn(std::sync::Arc::new(move |at, _| {
                vd_core::law::point_mass_pull(gm, at)
            }))),
            turn,
            level_m: None,
            density_kgpm3: 0.0,
            medium: None,
            now_s: 0.0,
        }
    }

    /// ★ PH-Q2 — THE REALM'S PULL: its field, plus the level part only where it is told a turn AND states a level.
    #[test]
    fn the_realms_pull_adds_the_level_part_only_with_a_told_turn_and_a_stated_level() {
        let turn = DVec3::new(0.0, 0.0, 2.42e-5);
        let level = R_HOME;
        let at = DVec3::new(1.0, 0.0, 1.0).normalize() * (R_HOME + 1_000.0);
        let field_only = body_field(None).pull_at(at);
        assert_eq!(
            field_only,
            vd_core::law::point_mass_pull(G_HOME * R_HOME * R_HOME, at)
        );
        let levelled = Ambient {
            level_m: Some(level),
            ..body_field(Some(turn))
        };
        assert_eq!(
            levelled.pull_at(at),
            field_only + vd_core::law::level_pull(turn, level, at)
        );
        // No turn told, or no level stated (a turning station): the field alone.
        let untold = Ambient {
            level_m: Some(level),
            ..body_field(None)
        };
        assert_eq!(untold.pull_at(at), field_only);
        assert_eq!(body_field(Some(turn)).pull_at(at), field_only);
        // No field and no level: nothing pulls.
        let empty = Ambient {
            field: None,
            ..body_field(None)
        };
        assert_eq!(empty.pull_at(at), DVec3::ZERO);
    }

    /// ★ B143 — THE ONE LAW ON A BODY: a hull let go over its ground falls, lands on the floor the stand would stand it
    /// on and rests there exactly; its pilot pushing harder than the field lifts it off.
    #[test]
    fn a_hull_falls_lands_rests_and_lifts_off_by_the_one_law() {
        let ambient = body_field(None);
        let up = DVec3::Z;
        let floor = R_HOME + 5.0;
        let place = Place {
            floor: Some(Box::new(vd_core::law::SphereFloor {
                floor_m: floor,
                mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
            })),
            reach_m: 0.0,
        };
        let mut s = at_rest_at(up * (R_HOME + 25.0));
        for _ in 0..200 {
            s = advance_driven_at(&s, [0; 3], [0; 3], Some(&hull()), &ambient, &place, 0.02);
        }
        assert!((s.metres().length() - floor).abs() < 1.0e-6, "landed");
        assert_eq!(s.vel_mps(), DVec3::ZERO, "at rest on its floor");
        let rested = s;
        for _ in 0..100 {
            s = advance_driven_at(&s, [0; 3], [0; 3], Some(&hull()), &ambient, &place, 0.02);
        }
        assert_eq!(s, rested, "it rests, exactly");
        // A push of twice the pull, up: it lifts off and climbs.
        let (push, _) = drive_from_stick(
            DVec3::Z,
            [0.0; 3],
            &EngineRating {
                max_push_mps2: 2.0 * G_HOME,
                max_turn_radps2: 0.0,
            },
        );
        for _ in 0..50 {
            s = advance_driven_at(&s, push, [0; 3], Some(&hull()), &ambient, &place, 0.02);
        }
        assert!(s.metres().length() > floor + 1.0);
        assert!(s.vel_mps().z > 0.0);
    }

    /// ★ B137 Q1 and B143 — THE TURNING TERMS IN THE INTEGRATOR: a hull dropped from rest 100 m over a turning body's
    /// equator lands EAST of the point under it, by the Coriolis term's own amount — `(2/3)·Ω·√(2h³/g)` (the classical
    /// result for a body falling from rest in a turning frame).
    #[test]
    fn a_hull_dropped_over_a_turning_equator_lands_east_by_the_coriolis_term() {
        let omega = 7.292e-5;
        let turn = DVec3::new(0.0, 0.0, omega);
        let ambient = body_field(Some(turn));
        let r0 = DVec3::new(R_HOME + 100.0, 0.0, 0.0);
        let place = Place {
            floor: Some(Box::new(vd_core::law::SphereFloor {
                floor_m: R_HOME,
                mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
            })),
            reach_m: 0.0,
        };
        let mut s = at_rest_at(r0);
        let dt = 0.001;
        let mut east = 0.0;
        for _ in 0..10_000 {
            let before = s.metres().length();
            s = advance_driven_at(&s, [0; 3], [0; 3], None, &ambient, &place, dt);
            if before > R_HOME + vd_core::law::CONTACT_SLOP_M {
                east = s.metres().y;
            }
        }
        // g at the equator, lightened by the centrifugal's radial part.
        let g = G_HOME - omega * omega * R_HOME;
        let expected = 2.0 / 3.0 * omega * (2.0 * 100.0_f64.powi(3) / g).sqrt();
        eprintln!("G-CORIOLIS (the game's step, 1 ms): east {east} m against {expected} m");
        assert!(east > 0.0, "east of the point under it: {east}");
        assert!(
            (east - expected).abs() < 0.03 * expected,
            "{east} against {expected}"
        );
    }

    /// ★ THE CONTACT RULE (S1.4, the plan §3.22 part 3): a hull falling over held ground moves by the split step alone —
    /// the core's `split_step_between` on its record, each step written — bit for bit until the tick it would pass under
    /// its floor; that tick it lands by the floor step, and then it stands on its floor at rest.
    #[test]
    fn a_hull_falling_over_held_ground_moves_by_the_split_step_alone_until_it_touches() {
        let turn = DVec3::new(0.0, 0.0, 7.292e-5);
        let ambient = body_field(Some(turn));
        let up = DVec3::X;
        let floor = R_HOME + 5.0;
        let place = Place {
            floor: Some(Box::new(vd_core::law::SphereFloor {
                floor_m: floor,
                mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
            })),
            reach_m: 0.0,
        };
        // The pure path: the core's step, nothing of the drive's.
        let gm = G_HOME * R_HOME * R_HOME;
        let pull = |p: DVec3, _: f64| vd_core::law::point_mass_pull(gm, p);
        let lone = vd_core::law::LoneFacts {
            accel_at: &pull,
            turn,
            drag_k: 0.0,
            wind: glam::DVec3::ZERO,
        };
        let pure_step = |m: AuthoredMotion, instants: (f64, f64)| {
            let (travel, vel) = vd_core::law::split_step_between(
                &lone,
                m.metres(),
                DVec3::ZERO,
                m.vel_mps(),
                instants,
                0.02,
            );
            AuthoredMotion::new(
                m.place().translated(travel, Tier::Fine),
                vel,
                m.orient(),
                m.spin_radps(),
                Tier::Fine,
            )
        };
        let start = at_rest_at(up * (R_HOME + 25.0));
        let (mut pure, mut held, mut alone) = (start, start, 0_u32);
        for tick in 0..200_u32 {
            let instants = (f64::from(tick) * 0.02, f64::from(tick + 1) * 0.02);
            let before = pure.metres().length();
            pure = pure_step(pure, instants);
            held = advance_driven_between(
                &held,
                [0; 3],
                [0; 3],
                Some(&hull()),
                &ambient,
                &place,
                instants,
                0.02,
            );
            if before > floor + vd_core::law::CONTACT_SLOP_M && pure.metres().length() >= floor {
                assert_eq!(
                    held.motion_record(u64::from(tick)),
                    pure.motion_record(u64::from(tick)),
                    "tick {tick}: the split step alone"
                );
                alone += 1;
            }
        }
        // About two seconds of fall at a fiftieth of a second a tick.
        assert!(alone > 90, "{alone} ticks alone");
        assert!(
            (held.metres().length() - floor).abs() < 1.0e-6,
            "it stands on its floor: {}",
            held.metres().length() - floor
        );
        assert_eq!(held.vel_mps(), DVec3::ZERO, "at rest on its floor");
    }

    #[test]
    fn a_realms_pull_applies_with_no_push_at_all() {
        // Gravity needs no engine and no mass: an empty ship falls exactly like a full one.
        let pulled = Ambient::uniform(DVec3::new(0.0, -9.81, 0.0), 0.0);
        let after = advance_driven(&at_rest(), [0; 3], [0; 3], Some(&hull()), &pulled, 1.0);
        assert!((after.vel_mps().y + 9.81).abs() < 1e-12);
    }

    #[test]
    fn a_heavy_hull_and_a_light_one_fall_identically_but_drag_differently() {
        // ★ THE WHOLE REASON MASS CROSSES. It cancels out of gravity and does NOT cancel out of drag.
        let pulled = Ambient::uniform(DVec3::new(0.0, -9.81, 0.0), 0.0);
        let light = BodyFacts {
            mass_kg: 5_000.0,
            ..hull()
        };
        let a = advance_driven(&at_rest(), [0; 3], [0; 3], Some(&hull()), &pulled, 1.0);
        let b = advance_driven(&at_rest(), [0; 3], [0; 3], Some(&light), &pulled, 1.0);
        assert_eq!(a.vel_mps(), b.vel_mps(), "gravity must not care about mass");

        let air = Ambient::uniform(DVec3::ZERO, 1.225);
        let moving = at_rest().with_velocity(DVec3::new(100.0, 0.0, 0.0));
        let heavy_slow = advance_driven(&moving, [0; 3], [0; 3], Some(&hull()), &air, 1.0);
        let light_slow = advance_driven(&moving, [0; 3], [0; 3], Some(&light), &air, 1.0);
        assert!(
            light_slow.vel_mps().x < heavy_slow.vel_mps().x,
            "the lighter hull must slow MORE: light {} vs heavy {}",
            light_slow.vel_mps().x,
            heavy_slow.vel_mps().x
        );
    }

    #[test]
    fn space_has_no_drag_and_needs_no_special_case() {
        let moving = at_rest().with_velocity(DVec3::new(100.0, 0.0, 0.0));
        let after = advance_driven(&moving, [0; 3], [0; 3], Some(&hull()), &vacuum(), 1.0);
        assert_eq!(
            after.vel_mps(),
            moving.vel_mps(),
            "a coasting ship in vacuum keeps its speed exactly"
        );
    }

    /// ★ W4.4 (ruling B403): a hull at rest in a stated wind is pushed downwind by the air's own density there, and one
    /// moving with the wind feels none; the medium's density stands in for the uniform one. ★ CORRECTED at the merge of
    /// the new `perf` (the track's decision under PH30): the known answer is the exact drag that the track's split step
    /// solves, `10 − 10/(1 + k·10·1)`, within one write of the record's velocity grid, in place of the old step's
    /// explicit one, `k·10²`.
    #[test]
    fn the_medium_pushes_a_hull_at_rest_downwind_and_spares_one_moving_with_it() {
        let wind = DVec3::new(10.0, 0.0, 0.0);
        let windy = Ambient {
            medium: Some(vd_core::law::MediumFn(std::sync::Arc::new(move |_, _| {
                vd_core::law::Medium {
                    density_kgpm3: 1.225,
                    wind_mps: wind,
                }
            }))),
            ..vacuum()
        };
        let after = advance_driven(&at_rest(), [0; 3], [0; 3], Some(&hull()), &windy, 1.0);
        // k = ½·ρ·Cd·A/m = ½·1.225·0.82·12/50 000 per metre; downwind 10 − 10/(1 + k·10·1) m/s.
        let k = 0.5 * 1.225 * 0.82 * 12.0 / 50_000.0;
        let expected = 10.0 - 10.0 / (1.0 + k * 10.0);
        let vel = after.vel_mps();
        assert!(
            (vel.x - expected).abs() <= vd_core::law::record_velocity_bound_mps(1),
            "{vel:?} against {expected}"
        );
        assert_eq!(vel.y, 0.0);
        let riding = at_rest().with_velocity(wind);
        let carried = advance_driven(&riding, [0; 3], [0; 3], Some(&hull()), &windy, 1.0);
        assert_eq!(
            carried.vel_mps(),
            wind,
            "a hull moving with the air feels no drag"
        );
    }

    #[test]
    fn drag_opposes_travel_and_never_reverses_it() {
        let air = Ambient::uniform(DVec3::ZERO, 1.225);
        let moving = at_rest().with_velocity(DVec3::new(10.0, 0.0, 0.0));
        let after = advance_driven(&moving, [0; 3], [0; 3], Some(&hull()), &air, 0.02);
        // HR5: two facts, two asserts. `a && b` short-circuits, so the false arm of the first
        // test is a region no input can reach.
        assert!(
            after.vel_mps().x < 10.0,
            "air slowed it: {:?}",
            after.vel_mps()
        );
        assert!(
            after.vel_mps().x > 0.0,
            "and never pushed it backwards: {:?}",
            after.vel_mps()
        );
    }

    #[test]
    fn a_massless_hull_coasts_rather_than_producing_a_broken_position() {
        // The false arm of the finite guard: dividing by a zero mass must not put a NaN into a
        // position, because a NaN position is unrecoverable and a coast is not.
        let air = Ambient::uniform(DVec3::ZERO, 1.225);
        let broken = BodyFacts {
            mass_kg: 0.0,
            ..hull()
        };
        let moving = at_rest().with_velocity(DVec3::new(10.0, 0.0, 0.0));
        let after = advance_driven(&moving, [0; 3], [0; 3], Some(&broken), &air, 0.02);
        // HR5: two facts, two asserts — `&&` short-circuits and hides the first test's false arm.
        assert!(
            after.metres().is_finite(),
            "the place stays a number: {:?}",
            after.metres()
        );
        assert!(
            after.vel_mps().is_finite(),
            "and so does the speed: {:?}",
            after.vel_mps()
        );
        assert_eq!(after.vel_mps(), moving.vel_mps());
    }

    #[test]
    fn a_turn_spins_the_hull_and_a_still_stick_leaves_it_facing_the_same_way() {
        let after = advance_driven(
            &at_rest(),
            [0; 3],
            [500_000, 0, 0],
            Some(&hull()),
            &vacuum(),
            1.0,
        );
        assert!((after.spin_radps().x - 0.5).abs() < 1e-12);
        assert!(
            after.orient().angle_between(DQuat::IDENTITY) > 0.4,
            "it must have turned"
        );
        // The false arm: no spin returns the facing untouched rather than rotating about an
        // undefined axis.
        let still = advance_driven(&at_rest(), [0; 3], [0; 3], Some(&hull()), &vacuum(), 1.0);
        assert_eq!(still.orient(), DQuat::IDENTITY);
    }

    #[test]
    fn nothing_here_caps_a_speed_however_fast_the_child_goes() {
        // ★ THE CEILING LEFT THE FLIGHT PATH (owner ruling M-D). A parent sums and integrates; it
        // never chooses a speed. Ten thousand ticks of full push must keep adding speed.
        let mut s = at_rest();
        for _ in 0..10_000 {
            s = advance_driven(
                &s,
                [4_000_000, 0, 0],
                [0; 3],
                Some(&hull()),
                &vacuum(),
                0.02,
            );
        }
        assert!(
            (s.vel_mps().x - 800.0).abs() < 1e-6,
            "no clamp anywhere: {:?}",
            s.vel_mps()
        );
    }

    use super::{DrivenChildren, on_child_drive, on_child_facts};
    use crate::stub::StubStats;
    use vd_core::fence::Fence;
    use vd_core::ids::{NodeId, UniverseTick};
    use vd_core::realm_coord::RealmCoord;
    use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};

    const SHIP_NODE: NodeId = NodeId(77);

    /// A driven child inside a star system — the child whose drives arrive.
    ///
    /// ⚠ **IT IS A STATION, NOT A SHIP, AND THAT IS A FINDING RATHER THAN A CHOICE (2026-08-31).**
    /// `RealmKindTag` holds seven kinds and NONE of them is a ship, so a ship realm cannot be named in
    /// a lineage at all today — even though `RealmId::Ship` and `FrameRef::ShipLocal` both exist. The
    /// tag list is frozen and APPEND-ONLY, so a `Ship` tag is a deliberate wire append, not something
    /// to slip in beside a test.
    ///
    /// A station is a real kind that a system really holds, and this lane is generic by construction,
    /// so it proves exactly what a ship would: a child realm states a push and its parent applies it.
    /// Using a station as a STAND-IN for a ship would be the lossy trick S9 had to undo; using a
    /// station because a station is a lawful driven child is not.
    fn ship_coord() -> RealmCoord {
        RealmCoord::from_path(RealmPath::from_levels(vec![
            RealmLevel::new(RealmKindTag::Universe, 0),
            RealmLevel::new(RealmKindTag::Galaxy, 2),
            RealmLevel::new(RealmKindTag::System, 7),
            RealmLevel::new(RealmKindTag::Station, 5),
        ]))
        .expect("4-level path has a leaf")
    }
    fn parent_realm() -> vd_core::pose::RealmId {
        ship_coord()
            .parent()
            .expect("a ship has a parent")
            .lowered()
    }
    fn nodes() -> std::collections::BTreeMap<vd_core::pose::RealmId, NodeId> {
        std::collections::BTreeMap::from([(ship_coord().lowered(), SHIP_NODE)])
    }
    fn a_drive(at: u64) -> vd_wire::intershard::ChildDrive {
        vd_wire::intershard::ChildDrive {
            child: ship_coord(),
            child_fence: Fence(3),
            at: UniverseTick(at),
            push: [4_000_000, 0, 0],
            turn: [0; 3],
        }
    }
    fn some_facts(at: u64) -> vd_wire::intershard::ChildFacts {
        vd_wire::intershard::ChildFacts {
            child: ship_coord(),
            child_fence: Fence(3),
            at: UniverseTick(at),
            mass_g: 50_000_000,
            cross_section_mm2: 12_000_000,
            drag_micro: 820_000,
            declared: vd_wire::intershard::DeclaredStates::default(),
        }
    }

    /// ★ THE FIXED-POINT GATE, DRIVE'S WRITERS (S1.4, the plan §3.22): the step and the first state (by facts and by a
    /// drive both open it here) leave the motion a fixed point of the record's grids, bit for bit.
    #[test]
    fn the_step_and_the_first_state_leave_the_motion_a_fixed_point_of_the_records_grids() {
        let fixed = |motion: AuthoredMotion| {
            assert_eq!(motion.read_back(), motion);
            assert_eq!(motion.read_back().motion_record(5), motion.motion_record(5));
        };
        let first = super::first_state(
            DQuat::from_rotation_y(1.0 / 3.0),
            LatticePos::from_metres(DVec3::new(1.0 / 7.0, 6_341_670.037, -2.0 / 3.0), Tier::Fine),
            Tier::Fine,
        );
        fixed(first.state);
        // A spinning hull, pushed and turned off every axis, stepped a tick of a fiftieth of a second.
        let spinning = first
            .state
            .with_velocity(DVec3::new(1.0 / 3.0, -7_700.0 / 7.0, 0.1))
            .with_spin(DVec3::new(0.0, 0.01 / 3.0, -0.2));
        fixed(spinning);
        let stepped = advance_driven(
            &spinning,
            [1_234_567, -7, 333_333],
            [11, -5, 3],
            Some(&hull()),
            &vacuum(),
            0.02,
        );
        fixed(stepped);
        assert_ne!(stepped, spinning, "the step moved it");
    }

    /// ★ THE FIRST DRIVEN STATE STARTS AS THE CHILD WAS PARKED (2026-09-27): whichever lane opens
    /// the child's entry — its facts or its first push — seeds the attitude its berth states, so a
    /// hull parked upright yaws about its own vertical from its first tick.
    #[test]
    fn a_childs_first_driven_state_starts_in_its_parked_attitude() {
        // ★ AND ON THE PLACE ITS PARENT STOOD IT (ruling B81 Q6): a hull lifted 312 m onto the fine ground starts there.
        let parked = (
            glam::DQuat::from_rotation_x(0.7),
            LatticePos::from_metres(glam::DVec3::new(0.0, 312.0, 0.0), Tier::Fine),
            Tier::Fine,
        );
        let (mut by_facts, mut by_drive, mut stats) = (
            DrivenChildren::default(),
            DrivenChildren::default(),
            StubStats::default(),
        );
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            parked,
            &mut by_facts,
            &mut stats,
        );
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            parked,
            &mut by_drive,
            &mut stats,
        );
        let child = ship_coord().lowered();
        // ★ THE ATTITUDE ON THE RECORD'S GRID (S1.4, the plan §3.22 item 7): the berth's attitude as the
        // record writes it, and within half a grid step (2⁻³¹) of it in each component.
        let on_grid = AuthoredMotion::new(
            LatticePos::ORIGIN,
            glam::DVec3::ZERO,
            parked.0,
            glam::DVec3::ZERO,
            Tier::Fine,
        )
        .orient();
        assert_eq!(by_facts.0[&child].state.orient(), on_grid);
        assert_eq!(by_drive.0[&child].state.orient(), on_grid);
        let half_step = 2f64.powi(-31);
        for (got, want) in on_grid.to_array().into_iter().zip(parked.0.to_array()) {
            assert!((got - want).abs() <= half_step, "{got} against {want}");
        }
        assert_eq!(by_facts.0[&child].state.place(), parked.1);
        assert_eq!(by_drive.0[&child].state.place(), parked.1);
    }

    #[test]
    fn a_childs_drive_is_admitted_and_held() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_received, 1);
        assert_eq!(held.0[&ship_coord().lowered()].drive.0, [4_000_000, 0, 0]);
    }

    #[test]
    fn a_drive_from_somebody_elses_child_is_refused() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        // A realm integrates what IT holds and nothing else — the misroute guard every up-lane carries.
        let stranger = vd_core::pose::RealmId::Planet(4242);
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            stranger,
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_misrouted, 1);
        assert_eq!(stats.child_drive_received, 0);
        assert!(held.0.is_empty());
    }

    #[test]
    fn a_drive_from_the_wrong_node_is_refused() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        // A deposed incarnation's push is not this child's push.
        on_child_drive(
            a_drive(9),
            NodeId(999),
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_unattested, 1);
        assert!(held.0.is_empty());
    }

    #[test]
    fn a_realm_that_does_no_physics_refuses_a_drive_and_counts_it() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        // The capability is checked HERE at runtime, not by installing different systems: the same
        // systems are installed everywhere and the profile decides what they DO (HR3).
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            false,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_uncapable, 1);
        assert!(held.0.is_empty());
    }

    #[test]
    fn an_out_of_order_drive_is_stale_news_and_never_a_correction() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_drive(
            a_drive(20),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        let mut older = a_drive(9);
        older.push = [1, 1, 1];
        on_child_drive(
            older,
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_stale, 1);
        assert_eq!(
            held.0[&ship_coord().lowered()].drive.0,
            [4_000_000, 0, 0],
            "the fresher push stands"
        );
    }

    #[test]
    fn facts_are_admitted_and_converted_out_of_their_whole_units() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        let f = held.0[&ship_coord().lowered()].facts.expect("held");
        assert!((f.mass_kg - 50_000.0).abs() < 1e-9);
        assert!((f.cross_section_m2 - 12.0).abs() < 1e-9);
        assert!((f.drag_coefficient - 0.82).abs() < 1e-9);
    }

    #[test]
    fn a_body_that_cannot_exist_is_refused_whole_rather_than_repaired() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        // A zero mass divides by zero in the drag term. Refused rather than clamped: a hull quietly
        // given a made-up mass flies wrong forever and nobody finds out.
        let mut massless = some_facts(9);
        massless.mass_g = 0;
        on_child_facts(
            massless,
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_facts_unlawful, 1);
        let mut flat = some_facts(9);
        flat.cross_section_mm2 = 0;
        on_child_facts(
            flat,
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_facts_unlawful, 2);
        assert_eq!(stats.child_facts_received, 0);
    }

    #[test]
    fn facts_carry_the_same_four_guards_as_the_drive() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        let stranger = vd_core::pose::RealmId::Planet(4242);
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            stranger,
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_facts_misrouted, 1);
        on_child_facts(
            some_facts(9),
            NodeId(999),
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_facts_unattested, 1);
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            false,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_uncapable, 1);
        on_child_facts(
            some_facts(20),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_facts_stale, 1);
    }

    /// ★ 2026-09-05: a child whose facts have not reached this parent yet COASTS AND IS PUSHED —
    /// the push is an acceleration and the pull cancels mass; only drag waits for the facts (a
    /// guessed mass would fly it wrong; no drag until the facts land flies it exactly, in vacuum).
    /// Before, the hull stood still for 22 ticks after every hand-over.
    #[test]
    fn a_child_that_never_stated_its_facts_coasts_and_is_pushed_without_drag() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        let child = ship_coord().lowered();
        let entry = held.0.get_mut(&child).expect("held");
        entry.state = entry.state.with_velocity(DVec3::new(1.0, 0.0, 0.0));
        let air = Ambient::uniform(DVec3::ZERO, 1.2);
        held.advance_all(UniverseTick(9), 5, &air, 1.0);
        let s = held.state_of(child).expect("held");
        assert!(
            (s.vel_mps().x - 5.0).abs() < 1e-9,
            "one metre per second of coast plus four of push, no drag: {:?}",
            s.vel_mps()
        );
        // ★ THE SPLIT STEP (S1.4, the plan §3.22 part 3 item 3): 1 m/s for 1 s and ½ × 4 m/s² × 1 s² — 3 m.
        assert!(
            (s.metres().x - 3.0).abs() < 1e-9,
            "…and it moved: {:?}",
            s.metres()
        );
        // The tick its facts land, drag applies (air, a hull's cross-section): slower than 9.
        on_child_facts(
            some_facts(10),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        held.advance_all(UniverseTick(10), 5, &air, 1.0);
        let s = held.state_of(child).expect("held");
        assert!(s.vel_mps().x < 9.0, "drag now bites: {:?}", s.vel_mps());
        assert!(
            s.vel_mps().x > 5.0,
            "…but the push still wins: {:?}",
            s.vel_mps()
        );
    }

    /// ★ 2026-09-05: the step count follows the UNIVERSE tick, not the number of calls — a
    /// follower's tick can stand for a local tick (+0: no step) or jump (+2: two steps).
    #[test]
    fn the_step_count_follows_the_universe_tick_not_the_call_count() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        let child = ship_coord().lowered();
        let entry = held.0.get_mut(&child).expect("held");
        entry.state = entry.state.with_velocity(DVec3::new(1.0, 0.0, 0.0));
        held.advance_all(UniverseTick(9), 5, &vacuum(), 1.0);
        assert!((held.state_of(child).expect("held").metres().x - 1.0).abs() < 1e-9);
        // The universe tick stood: no step.
        held.advance_all(UniverseTick(9), 5, &vacuum(), 1.0);
        assert!(
            (held.state_of(child).expect("held").metres().x - 1.0).abs() < 1e-9,
            "+0: no step"
        );
        // The universe tick jumped by two: two steps.
        held.advance_all(UniverseTick(11), 5, &vacuum(), 1.0);
        assert!(
            (held.state_of(child).expect("held").metres().x - 3.0).abs() < 1e-9,
            "+2: two steps"
        );
        assert_eq!(held.1, Some(UniverseTick(11)));
    }

    /// ★ THE TIME FACTOR DILATES THE STEP, NEVER THE CLOCK (S1.4, the plan §3.22 part 3): each step reads the realm's
    /// field at the clock's own two instants — the tick before its end and its end — while it runs over the dilated
    /// length. A field that is the instant itself shows both.
    #[test]
    fn each_step_reads_the_field_at_the_clocks_own_instants_over_the_dilated_length() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        let child = ship_coord().lowered();
        // a(t) = (t, 0, 0) m/s², in a vacuum.
        let the_instant = Ambient {
            field: Some(vd_core::law::FieldFn(std::sync::Arc::new(|_, t| {
                DVec3::new(t, 0.0, 0.0)
            }))),
            ..vacuum()
        };
        // Fifty ticks a second, a time factor of 2: each step runs 0.04 s (h = 0.02 s).
        let (dt_s, tick_hz) = (0.04, 50.0);
        // The first advance (tick 9): one step, its instants 0.16 s and 0.18 s — (0.16 + 0.18) × 0.02 = 0.0068 m/s.
        held.advance_all_in(
            UniverseTick(9),
            5,
            &the_instant,
            (dt_s, tick_hz, 22),
            false,
            &|_, _| Place::OPEN,
        );
        let v = held.state_of(child).expect("held").vel_mps().x;
        assert!((v - 0.0068).abs() < 1e-15, "{v}");
        // The tick jumps to 11: two steps, at (0.18, 0.20) s and (0.20, 0.22) s — 0.0076 and 0.0084 m/s more.
        held.advance_all_in(
            UniverseTick(11),
            5,
            &the_instant,
            (dt_s, tick_hz, 22),
            false,
            &|_, _| Place::OPEN,
        );
        let v = held.state_of(child).expect("held").vel_mps().x;
        assert!((v - 0.0228).abs() < 1e-15, "{v}");
    }

    #[test]
    fn a_frozen_child_coasts_and_its_push_is_withheld_until_it_thaws() {
        // The ruler switch, slice 2: a child whose exterior was flushed to a new parent keeps the
        // velocity it had and gains none — both sides of the hand-over coast at the same speed.
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        let child = ship_coord().lowered();
        let entry = held.0.get_mut(&child).expect("held");
        entry.state = entry.state.with_velocity(DVec3::new(1.0, 0.0, 0.0));
        held.0.get_mut(&child).expect("held").frozen = true;
        held.advance_all(UniverseTick(9), 5, &vacuum(), 1.0);
        let s = held.state_of(child).expect("held");
        assert!(
            (s.vel_mps().x - 1.0).abs() < 1e-9,
            "coasting: {:?}",
            s.vel_mps()
        );
        assert!(
            (s.metres().x - 1.0).abs() < 1e-9,
            "one metre of coast: {:?}",
            s.metres()
        );
        // Thawed (an aborted hand-over): the same held drive applies again.
        held.0.get_mut(&child).expect("held").frozen = false;
        held.advance_all(UniverseTick(10), 5, &vacuum(), 1.0);
        let s = held.state_of(child).expect("held");
        assert!(
            (s.vel_mps().x - 5.0).abs() < 1e-9,
            "the push is back: {:?}",
            s.vel_mps()
        );
    }

    #[test]
    fn a_child_with_facts_and_a_push_actually_moves() {
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        held.advance_all(UniverseTick(9), 5, &vacuum(), 1.0);
        let s = held.state_of(ship_coord().lowered()).expect("held");
        assert!(
            (s.vel_mps().x - 4.0).abs() < 1e-9,
            "four metres per second after one second: {:?}",
            s.vel_mps()
        );
    }

    #[test]
    fn a_realm_holding_no_driven_child_advances_nothing() {
        let mut held = DrivenChildren::default();
        held.advance_all(UniverseTick(9), 5, &vacuum(), 1.0);
        assert!(held.state_of(ship_coord().lowered()).is_none());
    }

    #[test]
    fn leaving_the_chair_stops_the_acceleration_and_keeps_the_speed() {
        // ★ THE OWNER'S OWN WORDS (2026-08-31): "when I exited the pilot chair I stop sending the
        // requests, so my forces will not come to the parent any more, so the parent stops applying
        // them — so acceleration stops, but speed is kept."
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        // Two ticks with the pilot at the controls: the push is fresh, so it applies.
        held.advance_all(UniverseTick(9), 5, &vacuum(), 1.0);
        held.advance_all(UniverseTick(10), 5, &vacuum(), 1.0);
        let flying = held
            .state_of(ship_coord().lowered())
            .expect("held")
            .vel_mps()
            .x;
        assert!(
            (flying - 8.0).abs() < 1e-9,
            "two seconds of four m/s²: {flying}"
        );

        // The pilot leaves. Nothing new arrives. Past the window the push decays to nothing.
        held.advance_all(UniverseTick(99), 5, &vacuum(), 1.0);
        held.advance_all(UniverseTick(100), 5, &vacuum(), 1.0);
        let coasting = held
            .state_of(ship_coord().lowered())
            .expect("held")
            .vel_mps()
            .x;
        assert!(
            (coasting - flying).abs() < 1e-9,
            "speed must be KEPT, not lost: {coasting} vs {flying}"
        );
    }

    #[test]
    fn a_ship_whose_shard_died_stops_thrusting_rather_than_accelerating_for_ever() {
        // The safety half of the same rule. A held push that never expired would have run a dead
        // ship's engines until the heat death of the world.
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        for tick in 0..1_000 {
            held.advance_all(UniverseTick(9 + tick), 5, &vacuum(), 0.02);
        }
        let v = held
            .state_of(ship_coord().lowered())
            .expect("held")
            .vel_mps()
            .x;
        // Six ticks of thrust at most (the window), never a thousand.
        assert!(v < 1.0, "a silent ship must stop thrusting: {v}");
    }

    #[test]
    fn a_lost_message_costs_nothing_a_pilot_can_feel() {
        // The window's other job: two shards do not tick in lockstep, and an unreliable lane drops a
        // datagram now and then. A push stated a couple of ticks ago is still this pilot's intent.
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_drive(
            a_drive(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        held.advance_all(UniverseTick(12), 5, &vacuum(), 1.0);
        let v = held
            .state_of(ship_coord().lowered())
            .expect("held")
            .vel_mps()
            .x;
        assert!(
            (v - 4.0).abs() < 1e-9,
            "a three-tick-old push still flies the ship: {v}"
        );
    }

    #[test]
    fn a_drive_stamped_ahead_of_the_parent_is_fresh_not_ancient() {
        // A child running slightly ahead of its parent's clock must not have its push read as
        // enormously old — which is what an unsaturated subtraction would do.
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(50),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        on_child_drive(
            a_drive(50),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        held.advance_all(UniverseTick(48), 5, &vacuum(), 1.0);
        let v = held
            .state_of(ship_coord().lowered())
            .expect("held")
            .vel_mps()
            .x;
        assert!(
            (v - 4.0).abs() < 1e-9,
            "a push from just ahead is fresh: {v}"
        );
    }

    #[test]
    fn a_held_driven_child_counts_as_moving_even_with_no_push() {
        // ★ THE LANE-SPLIT GUARD (2026-09-01). The window lane asks this to decide which of two lanes a
        // child rides. A driven child must answer YES the moment it is HELD, not only while it pushes.
        //
        // WHY IT MUST NOT TEST THE PUSH: a ship that stops thrusting KEEPS ITS SPEED — that is the
        // owner's own rule — so a coasting hull still changes place every tick. Filing it as static
        // sends it down the reliable lane, which sends on CHANGE and fingerprints the WHOLE static set.
        // One coasting ship would then re-send every planet, star and structure in the realm, to every
        // window, at tick rate. The lane's own comment measures that at 285 MB/s per subscriber.
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        // Facts only — no push has ever arrived, and no drive is stated.
        assert!(
            held.moves(ship_coord().lowered()),
            "a held driven child MOVES, push or no push"
        );
        assert!(
            !held.moves(vd_core::pose::RealmId::Planet(4242)),
            "a realm this book does not hold does not move by this rule"
        );
    }

    #[test]
    fn a_hull_states_what_it_is_once_and_then_stays_quiet() {
        // ★ THE FACTS LANE HAD NO PRODUCER AT ALL until this. It is ON CHANGE ONLY, so something must
        // remember what was said — otherwise a realm either repeats itself every tick on the RELIABLE
        // lane, which is the flood this whole design avoids, or says it once and loses it to a dropped
        // connection.
        let mut outbox = crate::runtime::OutboundBox::default();
        let mut stats = StubStats::default();
        let mut stated = super::StatedFacts::default();
        let body = a_built_body();
        let coord = ship_coord();
        let parent = Some(vd_core::ids::NodeId(9));

        super::emit_child_facts(
            true,
            &coord,
            Some(Fence(1)),
            UniverseTick(1),
            parent,
            &body,
            &mut stated,
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_facts_sent, 1, "it stated what it is");

        // Nothing changed, so nothing is said. A declared property says nothing twice.
        super::emit_child_facts(
            true,
            &coord,
            Some(Fence(1)),
            UniverseTick(2),
            parent,
            &body,
            &mut stated,
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_facts_sent, 1, "and it did not repeat itself");

        // The hull drops cargo. That IS a change, and it must travel.
        let mut lighter = body;
        lighter.facts.mass_g = 30_000_000;
        super::emit_child_facts(
            true,
            &coord,
            Some(Fence(1)),
            UniverseTick(3),
            parent,
            &lighter,
            &mut stated,
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_facts_sent, 2, "a change is stated");
    }

    #[test]
    fn a_realm_that_pushes_nothing_states_nothing() {
        // A star system holds hulls and does not steer. It has no facts to declare and must never
        // speak on this lane — the same silence a realm with no parent gives.
        let mut outbox = crate::runtime::OutboundBox::default();
        let mut stats = StubStats::default();
        let mut stated = super::StatedFacts::default();
        super::emit_child_facts(
            false,
            &ship_coord(),
            Some(Fence(1)),
            UniverseTick(1),
            Some(vd_core::ids::NodeId(9)),
            &a_built_body(),
            &mut stated,
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_facts_sent, 0);
    }

    /// A hull with no parent, and a hull with no fence, both say nothing about what they ARE.
    ///
    /// The facts lane is RELIABLE and RETAINED, so a statement sent to nobody is not lost — it is
    /// KEPT, and it is delivered to whichever node the carrier books next. A hull that speaks before
    /// the directory grants it would therefore state a deposed incarnation's mass to its parent, and
    /// the parent would compute drag from it for ever. Silence is the only safe answer.
    #[test]
    fn a_hull_states_no_facts_before_it_has_a_parent_or_a_fence() {
        let mut outbox = crate::runtime::OutboundBox::default();
        let mut stats = StubStats::default();
        let mut stated = super::StatedFacts::default();
        // No parent resolved yet: the head read has not come back.
        super::emit_child_facts(
            true,
            &ship_coord(),
            Some(Fence(1)),
            UniverseTick(1),
            None,
            &a_built_body(),
            &mut stated,
            &mut outbox,
            &mut stats,
        );
        // A parent, but the directory has not granted this realm yet.
        super::emit_child_facts(
            true,
            &ship_coord(),
            None,
            UniverseTick(1),
            Some(vd_core::ids::NodeId(9)),
            &a_built_body(),
            &mut stated,
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_facts_sent, 0, "neither hull spoke");
        assert_eq!(outbox.0.len(), 0, "and nothing left the shard");
        assert_eq!(stated.0, None, "and it remembers having said nothing");
    }

    /// ★ THE PUSH LEAVES THE HULL. A pilot holds the stick full forward, so the hull states six whole
    /// numbers in its OWN frame to the node that holds its parent realm — and nothing else.
    ///
    /// The message carries no speed and no place: a hull may say what it is DOING, never where it IS
    /// (SL1 clause 3). It rides the UNRELIABLE lane on purpose, because the next tick restates the
    /// whole intent.
    #[test]
    fn a_hull_at_full_stick_states_its_push_to_its_parents_node() {
        let mut outbox = crate::runtime::OutboundBox::default();
        let mut stats = StubStats::default();
        let parent = vd_core::ids::NodeId(9);
        super::emit_child_drive(
            true,
            &ship_coord(),
            Some(Fence(7)),
            UniverseTick(11),
            Some(parent),
            &rating(),
            Some((fwd_push(1.0), [0.0; 3])),
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_drive_sent, 1, "the hull spoke once");
        assert_eq!(outbox.0.len(), 1, "and sent exactly one frame");
        let (to, class, bytes, _) = outbox.0.remove(0);
        assert_eq!(to, parent, "it went to the node holding the parent realm");
        assert_eq!(
            class,
            crate::io::MsgClass::SignalDelta,
            "the unreliable lane: next tick restates the whole intent"
        );
        assert_eq!(
            postcard::from_bytes::<vd_wire::intershard::InterShardFlow>(&bytes).expect("decode"),
            vd_wire::intershard::InterShardFlow::ChildDrive(vd_wire::intershard::ChildDrive {
                child: ship_coord(),
                child_fence: Fence(7),
                at: UniverseTick(11),
                // The shared axis map sends "forward" to −Z, at the whole rating.
                push: [0, 0, -4_000_000],
                turn: [0; 3],
            }),
            "six whole numbers in the hull's own frame, and no place among them"
        );
    }

    /// A realm with no engines never states a push, whatever the pilot inside it does.
    ///
    /// A star system holds ships and does not steer. The switch decides, never a test of what KIND of
    /// realm this is — written as "is this a ship?", a station with thrusters could not fly (HR3).
    #[test]
    fn a_realm_with_no_engines_states_no_push_even_with_a_stick_held() {
        let mut outbox = crate::runtime::OutboundBox::default();
        let mut stats = StubStats::default();
        super::emit_child_drive(
            false,
            &ship_coord(),
            Some(Fence(7)),
            UniverseTick(11),
            Some(vd_core::ids::NodeId(9)),
            &rating(),
            Some((fwd_push(1.0), [0.0; 3])),
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_drive_sent, 0);
        assert_eq!(outbox.0.len(), 0);
    }

    /// THE THREE SILENCES of the drive lane: no parent, nobody at the controls, no fence.
    ///
    /// None of them is an error worth counting. A hull that just booted is all three at once: it has
    /// not resolved its parent, nobody has sat down, and the directory has not granted it yet.
    #[test]
    fn a_hull_states_no_push_without_a_parent_a_pilot_and_a_fence() {
        let mut outbox = crate::runtime::OutboundBox::default();
        let mut stats = StubStats::default();
        let held = Some((fwd_push(1.0), [0.0; 3]));
        // No parent resolved yet.
        super::emit_child_drive(
            true,
            &ship_coord(),
            Some(Fence(7)),
            UniverseTick(11),
            None,
            &rating(),
            held,
            &mut outbox,
            &mut stats,
        );
        // Nobody at the controls: the pilot left the chair, so the push stops and the speed stays.
        super::emit_child_drive(
            true,
            &ship_coord(),
            Some(Fence(7)),
            UniverseTick(11),
            Some(vd_core::ids::NodeId(9)),
            &rating(),
            None,
            &mut outbox,
            &mut stats,
        );
        // Granted by nobody: a shard that cannot prove its incarnation must not speak for the realm.
        super::emit_child_drive(
            true,
            &ship_coord(),
            None,
            UniverseTick(11),
            Some(vd_core::ids::NodeId(9)),
            &rating(),
            held,
            &mut outbox,
            &mut stats,
        );
        assert_eq!(stats.child_drive_sent, 0, "three silences, no message");
        assert_eq!(outbox.0.len(), 0);
    }

    #[test]
    fn a_hulls_own_row_decides_how_hard_it_pushes_and_not_a_shared_number() {
        // ★ THE SHARED CONSTANT IS GONE. One number in the source stated how hard EVERY ship in the
        // world pushes, which is the magic number this project's own rule forbids: two hulls could
        // never differ, however they were built.
        let heavy = a_built_body();
        let mut nimble = heavy;
        nimble.facts.max_push_micro_mps2 = 200_000_000;
        let a = super::rating_of(&heavy.facts);
        let b = super::rating_of(&nimble.facts);
        assert!(
            b.max_push_mps2 > a.max_push_mps2,
            "two hulls fly differently: {a:?} vs {b:?}"
        );
        // And the stored whole numbers read back as the rates the stick is scaled by.
        assert!(
            (a.max_push_mps2 - 98.1).abs() < 1e-9,
            "ten gravities: {}",
            a.max_push_mps2
        );
    }

    fn a_built_body() -> vd_core::built::BuiltBody {
        vd_core::built::BuiltBody {
            realm: ship_coord().lowered(),
            owner: vd_core::ids::AccountId(1000),
            blueprint: vd_core::built::BlueprintId(0),
            bound: vd_core::geometry::Boundary::Shell { r: 20.0 },
            look: vd_core::geometry::Boundary::Shell { r: 20.0 },
            facts: vd_core::built::BuiltFacts {
                mass_g: 50_000_000,
                cross_section_mm2: 12_000_000,
                drag_micro: 820_000,
                max_push_micro_mps2: 98_100_000,
                max_turn_micro_radps2: 800_000,
            },
            fence: Fence::GENESIS,
        }
    }

    // ===== ★ THE FLIGHT (D-MOVE-2; owner rulings 2026-08-31 and 2026-09-01) ====================
    //
    // A built hull states what it IS and what it is DOING; its parent admits both through the shipped
    // guards, adds its own ambient, and authors where the hull ends up. Nothing on that path asks what
    // KIND of thing it is looking at — which is what the two runs below prove.

    /// The hull's lineage under whichever parent holds it. ★ THE SAME LEAF BOTH TIMES: a hull's name
    /// does not change when its parent does.
    fn hull_under(parent: vd_core::pose::RealmId) -> RealmCoord {
        use vd_core::realm_path::RealmLevel;
        let id = vd_core::ids::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 1, 0);
        RealmCoord::from_path(RealmPath::from_levels(vec![
            vd_core::worldgen::level_of(parent),
            RealmLevel::for_ship(id),
        ]))
        .expect("a two-level path has a leaf")
    }

    /// Fly one hull under one parent for a second, through the REAL admission path, and report how far
    /// it went and how fast it ended up going.
    fn fly_under(parent: vd_core::pose::RealmId) -> (f64, f64) {
        let body = a_built_body();
        let coord = hull_under(parent);
        let child = coord.lowered();
        let node = NodeId(77);
        let nodes = std::collections::BTreeMap::from([(child, node)]);
        let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());

        // WHAT I AM — on the reliable lane, from the hull's own row.
        on_child_facts(
            vd_wire::intershard::ChildFacts {
                child: coord.clone(),
                child_fence: Fence(1),
                at: UniverseTick(1),
                mass_g: body.facts.mass_g,
                cross_section_mm2: body.facts.cross_section_mm2,
                drag_micro: body.facts.drag_micro,
                declared: vd_wire::intershard::DeclaredStates::default(),
            },
            node,
            parent,
            true,
            &nodes,
            berth(),
            &mut held,
            &mut stats,
        );
        // WHAT I AM DOING — the stick full forward, scaled by THIS hull's own rating.
        let (push, turn) = drive_from_stick(
            vd_core::kinematics::local_axes_from_movement([1.0, 0.0, 0.0]),
            [0.0; 3],
            &super::rating_of(&body.facts),
        );
        on_child_drive(
            vd_wire::intershard::ChildDrive {
                child: coord,
                child_fence: Fence(1),
                at: UniverseTick(1),
                push,
                turn,
            },
            node,
            parent,
            true,
            &nodes,
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(
            stats.child_facts_received, 1,
            "the parent admitted what the hull IS"
        );
        assert_eq!(stats.child_drive_received, 1, "and what it is DOING");

        // ★ THE PILOT HOLDS THE STICK, which means the drive arrives EVERY TICK. The first version of
        // this test stated the push once and advanced fifty ticks, and measured 11.772 m/s instead of
        // 98.1 — exactly six ticks of thrust, which is the freshness window.
        //
        // That was the rule working, not a defect: silence means no force, so a hull whose pilot stops
        // asking stops accelerating and keeps its speed. The test had let go of the stick and then
        // complained the ship coasted.
        //
        // Open space: no pull, no medium. A realm's own ambient is owed with the physics phase, and
        // the stub says so rather than inventing a number.
        for tick in 0..50 {
            let at = UniverseTick(1 + tick);
            on_child_drive(
                vd_wire::intershard::ChildDrive {
                    child: hull_under(parent),
                    child_fence: Fence(1),
                    at,
                    push,
                    turn,
                },
                node,
                parent,
                true,
                &nodes,
                berth(),
                &mut held,
                &mut stats,
            );
            held.advance_all(at, super::DRIVE_STALE_AFTER_TICKS, &vacuum(), 0.02);
        }
        let s = held.state_of(child).expect("the parent holds the hull");
        (s.metres().length(), s.vel_mps().length())
    }

    #[test]
    fn a_built_hull_flies_and_does_not_know_which_parent_holds_it() {
        // ★ THE RULING'S OWN ACCEPTANCE LINE: "From the next tick the ship sends the identical six
        // numbers to the planet… It does not know it moved house."
        //
        // Same record, same stick, same six numbers, two different KINDS of parent. The hull must
        // travel identically, because nothing about the parent reaches the child. This is also HR4's
        // gate: the identical fixture on two realm kinds, or the feature does not land.
        let in_system = fly_under(vd_core::pose::RealmId::System(7));
        let on_planet = fly_under(vd_core::pose::RealmId::Planet(7));

        assert!(
            in_system.0 > 0.0,
            "the hull moved in a star system: {in_system:?}"
        );
        assert!(on_planet.0 > 0.0, "and under a planet: {on_planet:?}");
        assert!(
            (in_system.0 - on_planet.0).abs() < 1e-9,
            "IT DOES NOT KNOW IT MOVED HOUSE — same distance: {in_system:?} vs {on_planet:?}",
        );
        assert!(
            (in_system.1 - on_planet.1).abs() < 1e-9,
            "and the same speed: {in_system:?} vs {on_planet:?}",
        );
        // One second of this hull's OWN rated push — ten gravities, from its own row, not a constant.
        assert!(
            (in_system.1 - 98.1).abs() < 1e-6,
            "one second of its own rated push: {} m/s",
            in_system.1,
        );
    }

    #[test]
    fn a_heavier_hull_flies_the_same_in_vacuum_and_differently_in_air() {
        // ★ WHY MASS CROSSES AT ALL, proven on the flight rather than in the arithmetic. Mass cancels
        // out of a realm's pull and does NOT cancel out of its medium — so two hulls coast alike in
        // space and part company the moment there is air.
        let parent = vd_core::pose::RealmId::System(7);
        let coord = hull_under(parent);
        let child = coord.lowered();
        let node = NodeId(77);
        let nodes = std::collections::BTreeMap::from([(child, node)]);

        let fly = |mass_g: u64, density: f64| -> f64 {
            let (mut held, mut stats) = (DrivenChildren::default(), StubStats::default());
            let mut facts = a_built_body().facts;
            facts.mass_g = mass_g;
            on_child_facts(
                vd_wire::intershard::ChildFacts {
                    child: coord.clone(),
                    child_fence: Fence(1),
                    at: UniverseTick(1),
                    mass_g: facts.mass_g,
                    cross_section_mm2: facts.cross_section_mm2,
                    drag_micro: facts.drag_micro,
                    declared: vd_wire::intershard::DeclaredStates::default(),
                },
                node,
                parent,
                true,
                &nodes,
                berth(),
                &mut held,
                &mut stats,
            );
            let (push, turn) = drive_from_stick(
                vd_core::kinematics::local_axes_from_movement([1.0, 0.0, 0.0]),
                [0.0; 3],
                &super::rating_of(&facts),
            );
            on_child_drive(
                vd_wire::intershard::ChildDrive {
                    child: coord.clone(),
                    child_fence: Fence(1),
                    at: UniverseTick(1),
                    push,
                    turn,
                },
                node,
                parent,
                true,
                &nodes,
                berth(),
                &mut held,
                &mut stats,
            );
            let air = Ambient::uniform(DVec3::ZERO, density);
            for tick in 0..50 {
                let at = UniverseTick(1 + tick);
                on_child_drive(
                    vd_wire::intershard::ChildDrive {
                        child: coord.clone(),
                        child_fence: Fence(1),
                        at,
                        push,
                        turn,
                    },
                    node,
                    parent,
                    true,
                    &nodes,
                    berth(),
                    &mut held,
                    &mut stats,
                );
                held.advance_all(at, super::DRIVE_STALE_AFTER_TICKS, &air, 0.02);
            }
            held.state_of(child).expect("held").vel_mps().length()
        };

        let (heavy, light) = (50_000_000, 5_000_000);
        assert!(
            (fly(heavy, 0.0) - fly(light, 0.0)).abs() < 1e-9,
            "in vacuum the hulls fly alike — a push is an acceleration",
        );
        assert!(
            fly(light, 1.225) < fly(heavy, 1.225),
            "in air the LIGHTER hull is slowed more — which is the whole reason mass crosses",
        );
    }

    /// ★ G-REST ITEM 3 (S1.5; the plan §3.23, written before the run): two books hold the same child on its floor, one at
    /// rest and one awake at the same record. The same drive (1 m/s² up its own y, on the drive grid) is admitted to both
    /// at tick k, through the real admission. The resting child is awake at the end of tick k (exact), and from tick k + 1
    /// the two entries stay the same, bit for bit, for 100 ticks. The fixture's pull, 0.5 m/s² down, lets the push lift
    /// the hull, so the two books move it (up, back, and to rest again) and the check is not about a still body.
    #[test]
    fn g_rest_a_push_wakes_a_resting_child_into_exactly_an_awake_childs_motion() {
        let child = ship_coord().lowered();
        let (k, dt) = (40_u64, 0.02);
        let floor = 1_000.0;
        let at = DVec3::new(0.0, floor, 0.0);
        let place = Place {
            floor: Some(Box::new(vd_core::law::SphereFloor {
                floor_m: floor,
                mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
            })),
            reach_m: 21.1,
        };
        let sphere = vd_core::law::SphereFloor {
            floor_m: floor,
            mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
        };
        let pull = Ambient::uniform(DVec3::new(0.0, -0.5, 0.0), 0.0);
        let book = || {
            let mut held = DrivenChildren::default();
            held.0.insert(
                child,
                super::DrivenChild {
                    in_law: true,
                    ..super::first_state(
                        DQuat::IDENTITY,
                        LatticePos::from_metres(at, Tier::Fine),
                        Tier::Fine,
                    )
                },
            );
            held.1 = Some(UniverseTick(k));
            held
        };
        let (mut resting, mut awake) = (book(), book());
        resting.rest(child);
        assert!(resting.rests(child) & !awake.rests(child));
        let push = [0, DRIVE_UNITS_PER_MPS2 as i64, 0];
        for held in [&mut resting, &mut awake] {
            on_child_drive(
                vd_wire::intershard::ChildDrive {
                    child: ship_coord(),
                    child_fence: Fence(3),
                    at: UniverseTick(k),
                    push,
                    turn: [0; 3],
                },
                SHIP_NODE,
                parent_realm(),
                true,
                &nodes(),
                berth(),
                held,
                &mut StubStats::default(),
            );
        }
        assert!(
            resting.moves(child) & !resting.rests(child),
            "awake at the end of tick k"
        );
        assert_eq!(resting.0[&child], awake.0[&child]);
        let (mut highest, mut rested_at) = (0.0_f64, None);
        for now in k + 1..=k + 100 {
            for held in [&mut resting, &mut awake] {
                let _ = held.advance_all_in(
                    UniverseTick(now),
                    super::DRIVE_STALE_AFTER_TICKS,
                    &pull,
                    (dt, 1.0 / dt, 22),
                    true,
                    &|_, _| Place {
                        floor: Some(Box::new(sphere)),
                        reach_m: place.reach_m,
                    },
                );
            }
            let (a, b) = (
                resting.state_of(child).expect("held"),
                awake.state_of(child).expect("held"),
            );
            assert_eq!(a.motion_record(now), b.motion_record(now), "tick {now}");
            assert_eq!(resting.rests(child), awake.rests(child), "tick {now}");
            highest = highest.max(a.metres().y - floor);
            if resting.rests(child) & rested_at.is_none() {
                rested_at = Some(now);
            }
        }
        println!(
            "G-REST item 3: the hull rose {highest:.6} m and rested again at tick {rested_at:?} (k = {k})"
        );
        assert!(highest > 1.0e-3, "the push lifted it: {highest} m");
        assert!(rested_at.is_some(), "both rest again within the 100 ticks");
    }

    /// ★ THE BOOK'S DOORS ON A CHILD AT REST (S1.5; the plan §3.23's wake rules): facts that arrive leave it at rest and
    /// are stored; a drive with no push and no turn leaves it at rest; a hand-over holds and frees it where it rests; a
    /// crossing's arrival over it enters awake, out of the rest book; a release takes it out of both sets.
    #[test]
    fn a_child_at_rest_keeps_its_rest_through_facts_and_a_hold_and_leaves_it_by_an_arrival_or_a_release()
     {
        let child = ship_coord().lowered();
        let mut held = DrivenChildren::default();
        held.0.insert(
            child,
            super::first_state(DQuat::IDENTITY, LatticePos::ORIGIN, Tier::Fine),
        );
        held.rest(child);
        let mut stats = StubStats::default();
        on_child_facts(
            some_facts(9),
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_facts_received, 1);
        assert!(
            held.rests(child) & !held.moves(child),
            "facts do not wake it"
        );
        assert!(
            held.2.at_rest[&child].facts.is_some(),
            "its facts are stored"
        );
        on_child_drive(
            vd_wire::intershard::ChildDrive {
                push: [0; 3],
                ..a_drive(10)
            },
            SHIP_NODE,
            parent_realm(),
            true,
            &nodes(),
            berth(),
            &mut held,
            &mut stats,
        );
        assert_eq!(stats.child_drive_received, 1);
        assert!(held.rests(child), "a still stick does not wake it");
        let mut book = crate::stub::authored::MovingChildren::from(held);
        book.hold(child);
        assert!(
            book.is_held(child) & book.rests(child),
            "held where it rests"
        );
        book.free(child);
        assert!(!book.is_held(child) & book.rests(child));
        let arrived =
            at_rest_at(DVec3::new(3.0, 0.0, 0.0)).with_velocity(DVec3::new(0.0, 2.0, 0.0));
        book.adopt(child, arrived, UniverseTick(11));
        assert!(
            book.moves(child) & !book.rests(child),
            "an arrival enters awake"
        );
        assert_eq!(book.motion_of(child), Some(arrived));
        book.integrator_mut().rest(child);
        assert!(book.rests(child));
        assert!(book.release(child), "a release takes a child at rest");
        assert!(book.motion_of(child).is_none() & !book.rests(child) & !book.moves(child));
        assert!(!book.release(child));
    }

    /// The bits of two motions are equal: the place's cell and offset, the velocity, the attitude, the spin and the tier.
    fn same_motion(a: &AuthoredMotion, b: &AuthoredMotion, label: &str) {
        assert_eq!(a.place().cell(), b.place().cell(), "{label}: the cell");
        assert_eq!(
            a.place().offset().to_array().map(f64::to_bits),
            b.place().offset().to_array().map(f64::to_bits),
            "{label}: the offset"
        );
        assert_eq!(
            a.vel_mps().to_array().map(f64::to_bits),
            b.vel_mps().to_array().map(f64::to_bits),
            "{label}: the velocity"
        );
        assert_eq!(
            a.orient().to_array().map(f64::to_bits),
            b.orient().to_array().map(f64::to_bits),
            "{label}: the attitude"
        );
        assert_eq!(
            a.spin_radps().to_array().map(f64::to_bits),
            b.spin_radps().to_array().map(f64::to_bits),
            "{label}: the spin"
        );
        assert_eq!(a.tier(), b.tier(), "{label}: the tier");
    }

    /// Where a child is for the catch-up's tests: in the open, or on a round floor 5 m over the level.
    fn place(floored: bool) -> Place<'static> {
        Place {
            floor: floored.then(|| {
                Box::new(vd_core::law::SphereFloor {
                    floor_m: R_HOME + 5.0,
                    mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
                }) as Box<dyn vd_core::law::ContactFloor>
            }),
            reach_m: 0.0,
        }
    }

    /// One pass of `book`'s law at the universe tick `at`, at the game's step (0.02 s), every child at [`place`].
    fn pass_at(
        book: &mut crate::stub::authored::MovingChildren,
        at: u64,
        ambient: &Ambient,
        floored: bool,
    ) {
        let _ = book.integrator_mut().advance_all_in(
            UniverseTick(at),
            super::DRIVE_STALE_AFTER_TICKS,
            ambient,
            (0.02, 50.0, 22),
            false,
            &|_, _| place(floored),
        );
    }

    /// The catch-up of `book`'s arrivals at the game's step, every child at [`place`], within `bound` ticks.
    fn catch_up(
        book: &mut crate::stub::authored::MovingChildren,
        ambient: &Ambient,
        floored: bool,
        bound: u64,
    ) -> Vec<super::CaughtUp> {
        book.integrator_mut().catch_up_arrivals(
            super::DRIVE_STALE_AFTER_TICKS,
            ambient,
            (0.02, 50.0),
            bound,
            &|_, _| place(floored),
        )
    }

    /// The home planet's field (the tests' own numbers), its turn and its level.
    fn home_air() -> Ambient {
        Ambient {
            level_m: Some(R_HOME),
            ..body_field(Some(DVec3::new(
                0.0,
                0.0,
                std::f64::consts::TAU / 259_597.0,
            )))
        }
    }

    /// ★ G-SEAM-GAP 1, A HULL (S1.9 part 1; the step 1 plan's §3.29, the gate and its tolerance written before the build
    /// and the run). A hull adopted at its record of tick F and caught up to F + k equals, bit for bit, the same hull
    /// stepped by the book's own passes from F to F + k (k = 1, 4, 10; the home planet's field and turn, in the air). One
    /// more pass of both: equal again. The control: a straight line from F (no pull) misses the caught-up speed by `g·k·dt`
    /// within 1 %.
    #[test]
    fn g_seam_gap_1_a_hull_caught_up_over_its_gap_equals_the_books_own_passes() {
        use crate::stub::authored::MovingChildren;
        const F: u64 = 200;
        let child = ship_coord().lowered();
        let air = home_air();
        // In the air, 1 km over the level, flying and turning.
        let up = DVec3::new(1.0, 0.0, 1.0).normalize();
        let record = AuthoredMotion::new(
            LatticePos::from_metres(up * (R_HOME + 1_000.0), Tier::Fine),
            DVec3::new(0.0, 60.0, -5.0),
            DQuat::from_rotation_y(0.6),
            DVec3::new(0.0, 0.25, 0.0),
            Tier::Fine,
        );
        for k in [1_u64, 4, 10] {
            // The book's own passes: the hull is adopted at tick F, then one pass a tick to F + k.
            let mut passes = MovingChildren::default();
            pass_at(&mut passes, F, &air, false);
            passes.adopt(child, record, UniverseTick(F));
            for t in F + 1..=F + k {
                pass_at(&mut passes, t, &air, false);
            }
            // The catch-up: the pass of tick F + k runs first, then the arrival at its record of tick F is caught up.
            let mut caught = MovingChildren::default();
            pass_at(&mut caught, F + k, &air, false);
            caught.adopt_arrival(child, record, UniverseTick(F), UniverseTick(F + k));
            assert_eq!(
                catch_up(&mut caught, &air, false, 22),
                vec![super::CaughtUp {
                    child,
                    gap: super::Gap {
                        steps: k,
                        ahead: false,
                        refused: false
                    },
                    rests: false
                }],
                "k {k}"
            );
            let a = caught.motion_of(child).expect("caught up");
            same_motion(
                &a,
                &passes.motion_of(child).expect("passed"),
                &format!("k {k}"),
            );
            // One more pass of both: equal again.
            pass_at(&mut passes, F + k + 1, &air, false);
            pass_at(&mut caught, F + k + 1, &air, false);
            same_motion(
                &caught.motion_of(child).expect("caught up"),
                &passes.motion_of(child).expect("passed"),
                &format!("k {k}, one pass on"),
            );
            // The control: a straight line from F (no pull) misses the caught-up speed by g·k·dt.
            let missed = (a.vel_mps() - record.vel_mps()).length();
            let model = G_HOME * k as f64 * 0.02;
            eprintln!(
                "G-SEAM-GAP 1 CONTROL: k {k}: the straight line misses {missed:.9} m/s; g·k·dt {model:.9} m/s"
            );
            assert!(
                (missed / model - 1.0).abs() <= 0.01,
                "k {k}: the straight line misses {missed} m/s against g·k·dt {model} m/s"
            );
        }
    }

    /// A round floor 5 m over the level that is on its way while `comes` says so.
    struct Late(bool);

    impl vd_core::law::ContactFloor for Late {
        fn floor_at(&self, at: DVec3) -> Option<vd_core::law::FloorAt> {
            place(true).floor.expect("a floor").floor_at(at)
        }
        fn comes(&self) -> bool {
            self.0
        }
    }

    /// ★ AN ARRIVAL WHOSE GROUND IS ON ITS WAY OWES ITS GAP (F8-15d, rule W; the step 1 plan's §3.122; written before
    /// its run). A hull lands on its record of tick 200 in a realm whose pass of tick 204 ran, and its floor is on its
    /// way until the pass of tick 206.
    /// 1. The catch-up steps nothing: the record stays, bit for bit, and the child owes the four ticks of its gap. The
    ///    passes of the ticks 205 and 206 step nothing either, and count one wait each.
    /// 2. The pass of tick 207 takes the seven steps, and the hull is where the book's own passes would have taken it.
    /// 3. ★ RESTATED by F8-16a (f46): the window (22 ticks) bounds the wait alone. The gap before the wait, 3 ticks
    ///    behind the record, comes on top. A hull that waited for 22 ticks takes its 25 steps, and one that waited for 23
    ///    ticks takes the pass's step alone. Before, the gap of a hand-over ate the wait's window.
    /// 4. ★ ADDED by F8-16a (written after a control showed that no gate held it): A SECOND WAIT BEGINS ANEW. A hull waits for
    ///    ten ticks, takes four of its steps, and the ground ahead of it is on its way too. It is seven ticks behind, and six
    ///    of them are no ticks of the second wait: 22 ticks of it later the hull takes all its 28 steps. PREDICTED: PASSES;
    ///    where the second wait keeps what the first one said (the control v47), it FAILS: one step.
    #[test]
    fn g_ground_waits_an_arriving_hull_owes_its_gap_until_its_ground_is_here() {
        use crate::stub::authored::MovingChildren;
        const F: u64 = 200;
        let child = ship_coord().lowered();
        let air = home_air();
        let record = AuthoredMotion::new(
            LatticePos::from_metres(DVec3::Z * (R_HOME + 60.0), Tier::Fine),
            DVec3::new(3.0, 0.0, -2.0),
            DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
        );
        // One pass: the ground is on its way from `from_x` metres on.
        let pass_to = |book: &mut MovingChildren, at: u64, from_x: f64| {
            let _ = book.integrator_mut().advance_all_in(
                UniverseTick(at),
                super::DRIVE_STALE_AFTER_TICKS,
                &air,
                (0.02, 50.0, 22),
                true,
                &|_, motion| Place {
                    floor: Some(Box::new(Late(motion.metres().x >= from_x))),
                    reach_m: 0.0,
                },
            );
            book.integrator_book().waited_last()
        };
        let pass = |book: &mut MovingChildren, at: u64, comes: bool| {
            let from_x = if comes { -1.0 } else { f64::INFINITY };
            pass_to(book, at, from_x)
        };
        let passes = |to: u64| {
            let mut book = MovingChildren::default();
            assert_eq!(pass(&mut book, F, false), 0);
            book.adopt(child, record, UniverseTick(F));
            for t in F + 1..=to {
                assert_eq!(pass(&mut book, t, false), 0);
            }
            book.motion_of(child).expect("passed")
        };
        let lands = || {
            let mut book = MovingChildren::default();
            assert_eq!(pass(&mut book, F + 4, false), 0);
            book.adopt_arrival(child, record, UniverseTick(F), UniverseTick(F + 4));
            let up_to = book.integrator_mut().catch_up_arrivals(
                super::DRIVE_STALE_AFTER_TICKS,
                &air,
                (0.02, 50.0),
                22,
                &|_, _| Place {
                    floor: Some(Box::new(Late(true))),
                    reach_m: 0.0,
                },
            );
            assert_eq!((up_to[0].gap.steps, up_to[0].rests), (4, false));
            assert_eq!(book.motion_of(child), Some(record), "it waits");
            book
        };
        let mut book = lands();
        for t in F + 5..=F + 6 {
            assert_eq!(pass(&mut book, t, true), 1);
            assert_eq!(book.motion_of(child), Some(record), "tick {t}: it waits");
        }
        assert_eq!(pass(&mut book, F + 7, false), 0);
        assert_eq!(book.integrator_book().stepped_last(), 7);
        let caught = book.motion_of(child).expect("held");
        same_motion(&caught, &passes(F + 7), "the gap and the two waits");
        // The whole window of the wait, behind the gap: every step.
        let mut book = lands();
        for t in F + 5..=F + 24 {
            assert_eq!(pass(&mut book, t, true), 1);
        }
        assert_eq!(pass(&mut book, F + 25, false), 0);
        assert_eq!(book.integrator_book().stepped_last(), 25);
        let caught = book.motion_of(child).expect("held");
        same_motion(&caught, &passes(F + 25), "the gap and the window");
        // Past it: it goes on from its record with one step, that of the last tick.
        let mut book = lands();
        for t in F + 5..=F + 25 {
            assert_eq!(pass(&mut book, t, true), 1);
        }
        assert_eq!(pass(&mut book, F + 26, false), 0);
        assert_eq!(book.integrator_book().stepped_last(), 1);
        let mut one = MovingChildren::default();
        assert_eq!(pass(&mut one, F + 25, false), 0);
        one.adopt(child, record, UniverseTick(F + 25));
        assert_eq!(pass(&mut one, F + 26, false), 0);
        let gone_on = book.motion_of(child).expect("held");
        same_motion(&gone_on, &one.motion_of(child).expect("held"), "one step");
        // The second wait: the hull goes 60 mm a tick along x, and the ground is on its way from 230 mm on.
        let mut book = MovingChildren::default();
        assert_eq!(pass(&mut book, F, false), 0);
        book.adopt(child, record, UniverseTick(F));
        for t in F + 1..=F + 10 {
            assert_eq!(pass(&mut book, t, true), 1);
        }
        assert_eq!(pass_to(&mut book, F + 11, 0.23), 1);
        assert_eq!(book.integrator_book().stepped_last(), 4);
        for t in F + 12..=F + 31 {
            assert_eq!(pass_to(&mut book, t, 0.23), 1);
        }
        assert_eq!(pass(&mut book, F + 32, false), 0);
        assert_eq!(book.integrator_book().stepped_last(), 28);
        let caught = book.motion_of(child).expect("held");
        same_motion(&caught, &passes(F + 32), "the steps behind two waits");
    }

    /// ★ THE CATCH-UP AT ITS EDGES (S1.9 part 1; the step 1 plan's §3.29 items 3 and 4; exact). A hull that arrives at rest
    /// on its floor comes to rest in its catch-up at the step where the book's passes rest it, and the two books are
    /// equal, bit for bit. A record ahead of the book's pass takes no step and is told ahead; a gap past the bound takes no
    /// step and is told refused; an arrival that rests before its catch-up takes no step.
    #[test]
    fn the_catch_up_rests_an_arrival_as_the_passes_do_and_steps_no_gap_it_refuses() {
        use crate::stub::authored::MovingChildren;
        const F: u64 = 300;
        let child = ship_coord().lowered();
        let air = home_air();
        let record = at_rest_at(DVec3::Z * (R_HOME + 5.0));
        // At rest on its floor, a gap of 60 ticks: the rest clock's 50 steps pass inside it.
        const K: u64 = 60;
        let mut passes = MovingChildren::default();
        pass_at(&mut passes, F, &air, true);
        passes.adopt(child, record, UniverseTick(F));
        for t in F + 1..=F + K {
            pass_at(&mut passes, t, &air, true);
        }
        let mut caught = MovingChildren::default();
        pass_at(&mut caught, F + K, &air, true);
        caught.adopt_arrival(child, record, UniverseTick(F), UniverseTick(F + K));
        let up_to = catch_up(&mut caught, &air, true, 100);
        assert_eq!(up_to.len(), 1);
        assert!(up_to[0].rests, "it comes to rest in its catch-up");
        assert!(passes.rests(child) & caught.rests(child), "both rest");
        same_motion(
            &caught.motion_of(child).expect("caught up"),
            &passes.motion_of(child).expect("passed"),
            "at rest",
        );
        // A record ahead of the book's pass: no step, told ahead.
        let flying = record.with_velocity(DVec3::new(3.0, 0.0, 0.0));
        let mut ahead = MovingChildren::default();
        pass_at(&mut ahead, F, &air, false);
        ahead.adopt_arrival(child, flying, UniverseTick(F + 5), UniverseTick(F));
        assert_eq!(
            catch_up(&mut ahead, &air, false, 22)[0].gap,
            super::Gap {
                steps: 0,
                ahead: true,
                refused: false
            }
        );
        assert_eq!(ahead.motion_of(child), Some(flying), "ahead: no step");
        // A gap past the bound: no step, told refused.
        let mut old = MovingChildren::default();
        pass_at(&mut old, F + 23, &air, false);
        old.adopt_arrival(child, flying, UniverseTick(F), UniverseTick(F + 23));
        assert_eq!(
            catch_up(&mut old, &air, false, 22)[0].gap,
            super::Gap {
                steps: 0,
                ahead: false,
                refused: true
            }
        );
        assert_eq!(old.motion_of(child), Some(flying), "refused: no step");
        // An arrival that rests before its catch-up: no step.
        let mut rested = MovingChildren::default();
        pass_at(&mut rested, F + 4, &air, false);
        rested.adopt_arrival(child, flying, UniverseTick(F), UniverseTick(F + 4));
        rested.integrator_mut().rest(child);
        let up_to = catch_up(&mut rested, &air, false, 22);
        assert!(!up_to[0].rests);
        assert!(rested.rests(child));
        // The list of arrivals is empty after a catch-up: the next one steps nothing.
        assert_eq!(catch_up(&mut caught, &air, true, 100), vec![]);
        // The gap's counters: the longest gap stepped, an arrival ahead, a gap refused.
        let mut stats = StubStats::default();
        up_to[0].gap.count(&mut stats);
        super::Gap::of(UniverseTick(F + 5), UniverseTick(F), 22).count(&mut stats);
        super::Gap::of(UniverseTick(F), UniverseTick(F + 23), 22).count(&mut stats);
        assert_eq!(
            (
                stats.arrival_gap_ticks_max,
                stats.arrival_ahead,
                stats.arrival_gap_refused
            ),
            (4, 1, 1)
        );
    }
}
