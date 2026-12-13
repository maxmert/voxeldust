//! ★ THE WALKER'S BODY UNDER THE LAW (the physics track's S1.6; rulings B143–B145 and PH5; the step 1 plan's §3.24).
//!
//! One law moves every occupant (B143). A walker is an occupant of the realm it stands in, and the realm moves it by the
//! same step that moves its driven children (`stub::drive::advance_driven_between`): the realm's field and its level
//! part, its told turn, the contact with its ground, and the walker's own push. The walker states only what it DOES (its
//! stick) and what it IS (its body and its suit, [`Walker`]); no kind of occupant and no kind of realm is named here.
//!
//! - **THE LEGS** push only where the ground holds the walker, only along the ground, toward the stick's pace, no harder
//!   than their rating nor than the ground's grip (`vd_core::law::legs_push`). The legs ARE the walker's friction, so
//!   its floor step reads no friction of its own (§3.24, decision 3, NOT RULED).
//! - **THE SUIT** fires when the stick asks up, and when the walker is born or arrives; it stops when the walker touches
//!   its floor and the stick does not ask up. While it fires, its software holds the realm's pull first and spends the
//!   rest of its rating toward the stick's velocity (`vd_core::law::suit_push`); at a still stick it hovers (§3.24,
//!   decisions 1 and 2, NOT RULED).
//! - **THE FLOOR** is the realm's own ground under the walker's footprint, its eye the body's reach over it
//!   (`stub::stand::floor_under`). Where the realm holds ground but not under the walker, the walker WAITS: it is not
//!   stepped, as a parked hull waits at its berth. The realm keeps the ground under its walkers. ★ A walker born at a
//!   login also waits until the ground under it is final (PH22: the 16 m tile is held), so it never stands on a ground
//!   that a later tile moves; only a ground that answers final ends its wait, never a realm that holds no ground yet; an
//!   arrival never waits.
//! - **THE UP** is the reverse of the realm's effective pull (its field, the level part and the centrifugal term) where
//!   that pull is not nought; the look's facing is rebuilt on it (D-TERRAIN-4).
//!
//! **Example.** A player stands on the home planet's plain and holds `W`. The planet's shard reads the player's floor,
//! the field and the told turn, and the legs push 3 m/s² along the ground until the player walks at 1.4 m/s. The player
//! walks off a 10 m step and falls under the field. In the air the player presses `Space`: the suit fires, holds the
//! pull and lifts the player.

use super::{Dot, Dots, StubConfig};
use crate::runtime::{ClockSample, NodeIdentity};
use crate::stub::authored::AuthoredMotion;
use crate::stub::drive::{Ambient, OwnBody, Place};
use crate::stub::stand::{BodyFloor, Standing};
use bevy_ecs::prelude::{Res, ResMut};
use std::collections::BTreeMap;
use vd_core::geometry::Boundary;
use vd_core::glam::{DQuat, DVec3};
use vd_core::kinematics;
use vd_core::law::{self, Actuator, Contact, ContactFloor};
use vd_core::occupant::{BodyRecord, HUMAN_BODY};

/// ★ WHAT A WALKER IS AND WHAT IT DOES WITH ITS SUIT: the body record, the suit it wears (or none), whether the suit fires
/// now, and whether the stick holds the boost (the legs' run, the suit's boost).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walker {
    /// The body: the legs and the shape the ground reads under the walker.
    pub body: BodyRecord,
    /// The suit the walker wears; `None` for a walker with no suit, which cannot move off its ground.
    pub suit: Option<Actuator>,
    /// Whether the suit fires now.
    pub fires: bool,
    /// Whether the stick holds the boost.
    pub boost: bool,
    /// ★ WHETHER IT WAITS FOR ITS FINAL GROUND (ruling PH22): `true` only from a login's birth ([`Walker::born`]) until
    /// its first step over a ground that answers final; a realm that holds no ground yet does not end it (G-FINAL 5's
    /// first run: the walker was born before its planet's body started); an arrival never waits.
    pub waits: bool,
}

impl Walker {
    /// ★ THE LOGIN RECORDS (B145): the human body and the suit this shard gives a new occupant, the suit firing — a walker
    /// born in the air holds its place, and a walker born on its floor stops its suit at its first step.
    #[must_use]
    pub fn login(config: &StubConfig) -> Walker {
        Walker {
            body: HUMAN_BODY,
            suit: Some(config.login_suit),
            fires: true,
            boost: false,
            waits: false,
        }
    }

    /// ★ A LOGIN'S BIRTH (ruling PH22, 2026-12-13: "We wait for the final ground to be loaded"): the login records, and
    /// the walker waits — not stepped, its place held bit for bit — until the ground under its footprint is final.
    ///
    /// **Example.** A player logs in at a stand on the home planet before the planet's shard holds the 16 m tile there:
    /// the player holds still under the loading screen, and when the tile is held the suit's first step finds its floor.
    #[must_use]
    pub fn born(config: &StubConfig) -> Walker {
        Walker {
            waits: true,
            ..Walker::login(config)
        }
    }

    /// ★ AN ARRIVAL (decision 1): the suit fires until the walker's first step here finds its floor; the boost held in
    /// the realm left behind is dropped with the stick. An arrival keeps its speed, so it never waits (PH22).
    pub(crate) fn arrive(&mut self) {
        self.fires = true;
        self.boost = false;
        self.waits = false;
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
}

/// ★ ONE STEP OF ONE WALKER (S1.6): its push from its stick, its body and its suit, then the one step of the driven
/// children, then its up. `movement` is the stick it holds (`[forward, strafe, up]`). Returns the push the legs or the
/// suit made (in the realm's axes, before the drive's grid), or `None` where the walker WAITS (its realm holds ground,
/// but not under it; or, born at a login, its ground is not final yet, PH22, or its ground comes and is not here, the
/// track's decision after PH22): it is not stepped.
pub(crate) fn walker_step(
    dot: &mut Dot,
    movement: [f32; 3],
    realm: &WalkerRealm<'_>,
) -> Option<DVec3> {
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
    // ★ A NEWBORN WALKER WAITS FOR ITS FINAL GROUND (PH22): not stepped while its realm's ground under its footprint is not
    // final; its first step over a ground that answers final ends the wait for good. The absence of a ground is never a
    // final ground (G-FINAL 5's first run: the walker was released 4 s before its planet's body started and stood 362 m up
    // on the rows when the tiles came). ★ WHERE THE GROUND COMES AND IS NOT HERE (the track's decision after PH22; the step
    // 1 plan's §3.26: a body realm before its charter, or with its first solve running) it waits as over ground that is
    // not final. Where no ground comes (open space) it is stepped as before PH22, and the wait stays.
    if dot.walker.waits & realm.coming & realm.ground.is_none() {
        return None;
    }
    if dot.walker.waits
        && let Some(ground) = realm.ground.filter(|_| radial != DVec3::ZERO)
    {
        if !crate::stub::stand::final_under(
            ground,
            at,
            shape_of(&dot.walker.body),
            kinematics::frame_from_up(radial),
        ) {
            return None;
        }
        dot.walker.waits = false;
        tracing::info!(entity = ?dot.entity, "a newborn walker moves on its final ground (PH22)");
    }
    // THE FLOOR: the realm's ground under the footprint, the eye the body's reach over it — a function of the place (the
    // cure of S1.6's downhill defect, part B), the legs its friction.
    let floor = realm
        .ground
        .filter(|_| radial != DVec3::ZERO)
        .map(|ground| BodyFloor {
            ground,
            shape: shape_of(&dot.walker.body),
            facing: None,
            clearance_m: 0.0,
            friction: false,
        });
    let here = match &floor {
        Some(f) => {
            let Some(here) = f.floor_at(at) else {
                return None; // the realm holds no ground under it yet: it waits
            };
            Some(here)
        }
        None => None,
    };
    let (t1, turn) = (realm.instants.1, realm.ambient.turn.unwrap_or(DVec3::ZERO));
    let other = realm.ambient.pull_at_time(at, t1) + law::turning_terms(turn, at, vel);
    let on_floor = here.is_some_and(|h| law::touches_floor(at, h.floor_m));
    // THE SUIT FIRES on an up stick, STOPS on its floor (decision 1).
    let asks_up = movement[2] > 0.0;
    let walker = &mut dot.walker;
    walker.fires = walker.suit.is_some() & (asks_up | (walker.fires & !on_floor));
    let axes = kinematics::local_axes_from_movement(movement);
    let push = match (walker.suit, walker.fires, &floor, here) {
        (Some(suit), true, _, _) => {
            let target = suit.target(dot.pose.orient * unit_stick(axes), walker.boost);
            law::suit_push(target, vel, other, suit.push_mps2, realm.dt_s)
        }
        (_, _, Some(f), Some(here)) if on_floor => {
            let flat = kinematics::local_axes_from_movement([movement[0], movement[1], 0.0]);
            let along = kinematics::orient_in_frame(dot.up, dot.yaw, 0.0) * unit_stick(flat);
            // THE LEGS' GRIP: the floor's own normal (part B) and the grip the ground states under the walker (B144 item 2
            // as the cure amends it).
            let grip = Contact {
                mu: f.ground.grip(radial),
                ..law::contact_with(f, at, here)
            };
            law::legs_push(
                &walker.body.legs,
                walker.body.legs.target(along, walker.boost),
                vel,
                other,
                &grip,
                realm.dt_s,
            )
        }
        _ => DVec3::ZERO,
    };
    // THE ONE STEP of the driven children, on the drive's grid; the legs are the friction (decision 3).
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
    dot.pose.pos = next.place();
    dot.pose.vel = next.vel_mps();
    // THE UP: the reverse of the effective pull, where it is not nought (D-TERRAIN-4).
    let there = next.metres();
    let effective = realm.ambient.pull_at_time(there, t1) + law::centrifugal(turn, there);
    if effective != DVec3::ZERO {
        dot.up = -effective.normalize();
        dot.pose.orient = kinematics::orient_in_frame(dot.up, dot.yaw, dot.pitch);
    }
    Some(push)
}

/// ★ THE SYSTEM (S1.6), right after this tick's inbound, in the slot of the old walk: one step a tick for each walker
/// the shard simulates that does not depart and holds a stick (a walker that has stated no stick yet stands where its
/// shard placed it: its suit fires at its birth and arrival, and at a still stick it would hold that place). A realm
/// that flies on its occupant's stick steps no walker (the seat's interim). In the shard's own frame the walker reads
/// the realm's facts and ground; a walker in another frame this shard hosts moves in open space (registered).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_walkers(
    config: Res<StubConfig>,
    identity: Res<NodeIdentity>,
    clock: Res<ClockSample>,
    own_body: Res<OwnBody>,
    (field, turn, level, source, coming): crate::stub::placement::RealmFacts,
    mut standing: ResMut<Standing>,
    mut dots: ResMut<Dots>,
) {
    if crate::stub::dot::flies_on_a_stick(&identity, &own_body) {
        return;
    }
    let tick_hz = 1.0 / config.tick_dt_s;
    let now = clock.universe_tick;
    let instants = (
        kinematics::secs_since_epoch(now.0.saturating_sub(1), tick_hz),
        kinematics::secs_since_epoch(now.0, tick_hz),
    );
    let own = Ambient {
        field: field.0.clone(),
        turn: turn.0,
        level_m: level.0,
        density_kgpm3: 0.0,
        now_s: instants.1,
    };
    let open = Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        now_s: instants.1,
    };
    let ground = source.0.as_deref();
    let dt_s = config.tick_dt_s * config.time_multiplier;
    let mut kept = BTreeMap::new();
    for dot in dots
        .0
        .values_mut()
        .filter(|d| d.authority.simulates() & !d.departing)
    {
        let Some(movement) = dot.walk_stick else {
            continue;
        };
        let home = dot.pose.frame == config.frame;
        let realm = WalkerRealm {
            ambient: if home { &own } else { &open },
            ground: ground.filter(|_| home),
            coming: coming.0 & home,
            instants,
            dt_s,
        };
        if walker_step(dot, movement, &realm).is_some() {
            dot.pose.universe_tick = now;
        }
        if let Some(g) = realm.ground {
            let at = dot
                .pose
                .pos
                .delta_m(vd_core::pose::LatticePos::ORIGIN, dot.pose.frame.tier());
            let radial = at.normalize_or_zero();
            if radial != DVec3::ZERO {
                kept.insert(
                    dot.entity,
                    crate::stub::stand::patches_under(
                        g,
                        at,
                        shape_of(&dot.walker.body),
                        kinematics::frame_from_up(radial),
                    ),
                );
            }
        }
    }
    standing.keep_walkers(kept);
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
