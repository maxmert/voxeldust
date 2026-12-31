//! ★ F8-16a's GATES OF THE WALLS: A PLAYER STAYS IN THE SHIP THAT TAKES THEM (rulings PH42 and PH83; the step 1 plan's
//! §3.124 item 3a, rule 4; every gate and every tolerance written before its run).
//!
//! At the controls nobody brakes a player who comes in, so they fly on by their own speed while the picture changes. The
//! game's own hull is 6 m high, and a player at the suit's full stick goes 10 m in that time.
//!
//! **Example.** A player flies down at 15 m/s on a hull that floats in space. They stand at its floor when the hull's computer
//! has them, and the hull obeys their stick.

use super::long_gap::{
    F, PLANET, PLANET_FRAME, Thing, Told, planet_rig_with, record_of, secs, system_rig_with,
    the_record_leaves, tick_to, window_of, word_that_gives,
};
use super::one_time::asks;
use super::*;
use crate::stub::COPY_TICKS;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::drive::{BodyFacts, OwnBody, RealmField, RealmLevel};
use crate::stub::stand::{Ground, GroundSource, Patch, STAND_CLEARANCE_M};
use std::sync::Arc;
use vd_core::frame::transfer_frame;
use vd_core::kinematics;
use vd_core::law::{CONTACT_SLOP_M, FieldFn, point_mass_pull};
use vd_core::occupant::HUMAN_BODY;

/// Half of the game's own hull, as its builder states it: 12 m wide, 6 m high and 40 m long.
const HULL_HALF_M: DVec3 = DVec3::new(6.0, 3.0, 20.0);

/// How many ticks the hand-over takes from the record to the promote.
const GAP: u64 = 6;

/// How far behind the promote the old picture can show the player.
const GLIDE: u64 = COPY_TICKS + 1;

/// The region of the hull, with the band of a door: half a metre in, one metre out.
fn the_hulls_region() -> RealmRegion {
    the_hulls_region_at(DVec3::ZERO)
}

/// The same, with its centre at `at` in System 7.
fn the_hulls_region_at(at: DVec3) -> RealmRegion {
    let door = ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0);
    RealmRegion {
        band: door.expect("a door's band"),
        ..region_box(PLANET, Some(config().realm), at, HULL_HALF_M)
    }
}

/// How the hull moves in System 7, by the seconds since the universe's start.
type Moves = Arc<dyn Fn(f64) -> FramePlacement + Send + Sync>;

/// The hull flies at 1 km/s and turns by `spin` about its up, rad/s.
fn flies(spin: f64) -> Moves {
    Arc::new(move |at_s| {
        let place = DVec3::new(2_000.0, 0.0, 1_000.0 * at_s);
        let mut hull = FramePlacement::moving(place, DVec3::Z * 1_000.0);
        hull.orientation = DQuat::from_rotation_y(spin * at_s);
        hull.angular_velocity = DVec3::Y * spin;
        hull
    })
}

/// The hull's own computer, with an engine: whoever is aboard is at the controls.
fn the_hulls_computer(hull: &Moves) -> Rig {
    let ship = NodeKind::Shard(crate::capability::profiles::ship().expect("ship profile"));
    let mut rig = planet_rig_with(ship, config());
    let round = region(config().realm, None, DVec3::ZERO, 1.0e9);
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![round, the_hulls_region()]).with_own_realm(PLANET);
    rig.world
        .insert_resource(OwnBody(Some(super::pilot::a_built_hull())));
    let hull = Arc::clone(hull);
    rig.world
        .insert_resource(Told(MotionFn(Arc::new(move |at_s| hull(at_s)))));
    rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    rig
}

/// System 7's computer of `kind`, which carries the hull by its own law and heard what the hull is.
fn system_7_with_the_hull(kind: NodeKind, hull: &Moves) -> Rig {
    let mut rig = system_rig_with(kind, config());
    // (The hull of this rig has a planet's name, so System 7's scan looks for it where its region says that it is.)
    let there = hull(secs(F));
    let there = LatticePos::at(there.origin_cell, there.origin);
    let region = the_hulls_region_at(there.delta_m(LatticePos::ORIGIN, Tier::Fine));
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region(), region]).with_own_realm(config().realm);
    // (The first pass takes one step.)
    let first = F - 5;
    let hull = hull(secs(first - 1));
    let motion = AuthoredMotion::new(
        LatticePos::at(hull.origin_cell, hull.origin),
        hull.velocity,
        hull.orientation,
        hull.angular_velocity,
        config().frame.tier(),
    );
    let mut hulls = rig.world.resource_mut::<MovingChildren>();
    hulls.adopt(PLANET, motion, UniverseTick(first - 1));
    let book = hulls.integrator_mut();
    book.0.get_mut(&PLANET).expect("the hull").facts = Some(BodyFacts {
        mass_kg: 50_000.0,
        cross_section_m2: 12.0,
        drag_coefficient: 0.82,
    });
    let _ = tick_to(&mut rig, first, vec![]);
    rig
}

/// A pose of System 7's in the hull's frame, by the page of its tick.
fn from_the_hull(rig: &Rig, pose: &StampedPose) -> StampedPose {
    let placements = &rig.world.resource::<Placements>().0;
    let page = placements.at(config().realm, pose.universe_tick);
    transfer_frame(pose, PLANET_FRAME, page.expect("a page of that tick")).expect("the hull's row")
}

/// The body of the player of `rig`: its eye and its feet in the hull's frame, metres from the hull's centre. The feet are where
/// they are on the hull's deck: under the eye (rule 18: where nothing pulls the deck says the up).
fn ends(rig: &Rig) -> [DVec3; 2] {
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    let pose = [dot.pose, from_the_hull(rig, &dot.pose)]
        .into_iter()
        .find(|pose| pose.frame == PLANET_FRAME);
    let pose = pose.expect("a pose in the hull's frame");
    let eye = pose.pos.delta_m(LatticePos::ORIGIN, PLANET_FRAME.tier());
    [eye, eye - DVec3::Y * HUMAN_BODY.reach_m]
}

/// The ways of a player into the hull.
const WAYS: [(&str, DVec3); 5] = [
    ("from above", DVec3::NEG_Y),
    ("from below", DVec3::Y),
    ("through a side", DVec3::NEG_X),
    ("through the bow", DVec3::Z),
    ("slantwise", DVec3::new(-0.6, -0.48, 0.64)),
];

/// The record of a player who flies the way `along` at `mps`: as deep in the hull as they come from the line (0.5 m) in the
/// six ticks of the request, and no deeper than 0.1 m before its far side. They look level, or `ahead`: where they fly.
fn the_record(along: DVec3, mps: f64, ahead: bool) -> StampedPose {
    let reaches = |half: f64, way: f64| {
        if way == 0.0 {
            f64::INFINITY
        } else {
            half / way.abs()
        }
    };
    let half = reaches(HULL_HALF_M.x, along.x)
        .min(reaches(HULL_HALF_M.y, along.y))
        .min(reaches(HULL_HALF_M.z, along.z));
    let depth = (0.5 + mps * 6.0 * config().tick_dt_s).min(2.0 * half - 0.1);
    let mut record = StampedPose::at_rest(PLANET_FRAME, along * (depth - half), UniverseTick(F));
    record.vel = along * mps;
    if ahead {
        let (yaw, pitch) = kinematics::forward_to_yaw_pitch(along);
        record.orient = kinematics::orient_in_frame(DVec3::Y, yaw, kinematics::clamp_pitch(pitch));
    }
    record
}

/// ★ G-WALLS (rule 4), at the hull's own computer and at System 7's (two shard kinds). A player flies into the game's own
/// hull at 6 to 20 m/s, by five ways; the hull flies at 1 km/s, and it turns by 0.1 rad/s or not. The promote comes six ticks
/// behind the record, and the client says an input at each tick. Required, from the promote on:
/// 1. the player's eye is in the hull, and their feet too where they were in it at the record;
/// 2. the hull's computer asks nobody to take the player;
/// 3. for as long as the old picture can show the player, the two computers have them at one place, to 1 mm;
/// 4. behind that the player stands, at a reach of nought, and the copy in the old picture is in the hull to the end of its
///    window;
/// 5. ★ nobody is moved faster than they fly: from one tick to the next one the eye goes as far as the player's speed takes
///    it, and as the hull's turn does, at most (WRITTEN after a control that had no red gate: walls that hold a body whose
///    feet are outside still pull it in by up to 1.3 m at once, on both computers alike).
///
/// PREDICTED before the cure: FAILS at 10, 15 and 20 m/s from above and from below: the eye is up to 9 m past the hull, and
/// the hull asks System 7 to take the player. PASSES at 6 m/s by the side and by the bow.
///
/// **Example.** A player dives at 15 m/s on their own hull. Before, they were back in space half a second later, and the hull
/// coasted away by the stick that had been theirs.
///
/// ★ ADDED: each way also with a look along it, as one flies with `W` (FOUND by M35 on the whole matrix). The body of one who
/// dives head first has its own up along the hull, until the hull's deck says it (rule 18). PREDICTED with walls that read
/// the feet by the body's own up: (3) FAILS from above by 1.8 m: the feet are beside the eye on System 7's computer, and
/// under it, below the floor, on the hull's.
#[test]
fn g_walls_a_player_stays_in_the_hull_that_takes_them() {
    let (mut outside, mut asked, mut apart, mut held) = (vec![], vec![], vec![], vec![]);
    let mut jumps = Vec::new();
    let mut most_mm: f64 = 0.0;
    for (spin, ahead) in [(0.0, false), (0.1, false), (0.0, true), (0.1, true)] {
        for ((name, along), mps) in WAYS
            .into_iter()
            .flat_map(|way| [6.0, 10.0, 15.0, 20.0].map(|mps| (way, mps)))
        {
            let case = (name, mps, spin, ahead);
            let record = the_record(along, mps, ahead);
            let moves = flies(spin);
            let mut own = the_hulls_computer(&moves);
            let _ = tick_to(&mut own, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
            let _ = tick_to(&mut own, F - 1, vec![adopted_head(Fence(2))]);
            let mut others: Vec<Rig> = [system_kind(), planet_kind()]
                .map(|kind| system_7_with_the_hull(kind, &moves))
                .into();
            for rig in &mut others {
                let hull = moves(secs(F));
                let arm = hull.orientation * record.pos.delta_m(LatticePos::ORIGIN, Tier::Fine);
                let place = LatticePos::at(hull.origin_cell, hull.origin);
                let mut at_f =
                    StampedPose::at_rest(config().frame, DVec3::ZERO, record.universe_tick);
                at_f.pos = place.translated(arm, Tier::Fine);
                at_f.vel = hull.velocity
                    + hull.angular_velocity.cross(arm)
                    + hull.orientation * record.vel;
                at_f.orient = hull.orientation * record.orient;
                let _ = the_record_leaves(rig, PLANET, at_f);
            }
            let w = window_of(&own);
            let bound = the_hulls_region().shape;
            let is_in = |end: DVec3| bound.signed_distance(end) <= 0.0;
            let eye = record.pos.delta_m(LatticePos::ORIGIN, Tier::Fine);
            let feet_were_in = is_in(eye - DVec3::Y * HUMAN_BODY.reach_m);
            let a_tick_m = (mps + spin * HULL_HALF_M.length()) * config().tick_dt_s + 1.0e-3;
            let mut eyes: Option<Vec<DVec3>> = None;
            for k in 0..=w {
                let mut words = Vec::new();
                words.extend((k == 0).then(|| record_of(Thing::Player, PLANET, record)));
                words.extend((k == GAP).then(|| word_that_gives(&own, Thing::Player)));
                words.push(input_msg(6 + k, Fence(1), [0.0; 3], [0.0, 0.0]));
                let sent = tick_to(&mut own, F + k, words);
                for rig in others.iter_mut().filter(|_| k > 0) {
                    let _ = tick_to(rig, F + k, vec![]);
                }
                // (The hull's own computer takes the steps of the hand-over at the promote, all in one tick.)
                let now: Vec<DVec3> = std::iter::once(&own)
                    .chain(&others)
                    .map(|rig| ends(rig)[0])
                    .collect();
                for (who, before) in eyes.into_iter().flatten().enumerate() {
                    let went_m = (now[who] - before).length();
                    let is_jump = (went_m > a_tick_m) & ((who > 0) | (k != GAP));
                    jumps.extend(is_jump.then_some((case, k, who, went_m)));
                }
                eyes = Some(now);
                if k < GAP {
                    continue;
                }
                let asks = asks(&sent);
                asked.extend((!asks.is_empty()).then_some((case, k, asks)));
                let here = ends(&own);
                let there = others.iter().map(ends);
                let all: Vec<[DVec3; 2]> = std::iter::once(here).chain(there).collect();
                for (who, [eye, feet]) in all.iter().enumerate() {
                    let is_wrong = !is_in(*eye) | (feet_were_in & !is_in(*feet));
                    outside.extend(is_wrong.then_some((case, k, who, bound.signed_distance(*eye))));
                    let off = (*eye - here[0]).length();
                    if k <= GAP + GLIDE {
                        most_mm = most_mm.max(off * 1.0e3);
                        apart.extend((off > 1.0e-3).then_some((case, k, who, off)));
                    }
                }
                let dot = own.world.resource::<Dots>().0[&SESSION];
                let stands = (dot.pose.vel, dot.walker().window_travel_m);
                let is_held = stands == (DVec3::ZERO, Some(0.0));
                held.extend(((k >= GAP + GLIDE) & !is_held).then_some((case, k, stands)));
            }
        }
    }
    println!("G-WALLS: the computers of an edge at most {most_mm:.6} mm apart");
    assert_eq!(
        (
            outside.len(),
            asked.len(),
            apart.len(),
            held.len(),
            jumps.len()
        ),
        (0, 0, 0, 0, 0),
        "(1) out of the hull: {:?}; (2) asked for: {:?}; (3) apart: {:?}; (4) not standing: {:?}; (5) moved at once: {:?}",
        outside.first(),
        asked.first(),
        apart.first(),
        held.first(),
        jumps.first(),
    );
}

/// The radius of the ball that a hull is parked on, metres, and its pull there, m/s².
const BALL_M: f64 = 40_000.0;
const BALL_PULLS: f64 = 9.81;

/// Where the ledge lies, metres along the hull: between two of the places at which a parked hull reads the ground.
const LEDGE_Z_M: f64 = 5.0;

/// A round ground, and a ledge on it that is as high as a parked hull stands over the ground: it leads to the hull's side.
struct Ledge;

impl Ground for Ledge {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let is_ledge = (dir.z * BALL_M - LEDGE_Z_M).abs() < 2.0;
        Some(BALL_M + STAND_CLEARANCE_M * f64::from(is_ledge))
    }
    fn patches(&self, _: DVec3) -> Vec<Patch> {
        vec![Patch { id: 0, word: 1 }]
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// ★ G-WALLS, PARKED (rule 4; written after the rule's first form, which it refuses): a hull is parked on a planet's
/// ground, and a player walks (1.4 m/s) or runs (6 m/s) in through its side over a ledge that is as high as the hull's belly.
/// So the player's feet go along the plane of the belly: 1 mm in or out of it, as a contact holds a body. The planet's
/// computer (two shard kinds) has the player on their legs, on its ground; the hull's own computer has no ground. Required,
/// from the promote on:
/// 1. the player's eye is in the hull, and the hull's computer asks nobody to take the player;
/// 2. for as long as the old picture can show the player, the two computers have them at one place, to 1 mm (the contact's own
///    ruler) and the ball's curve over the way.
///
/// PREDICTED on the rule's first form (the body stands at the first place where it comes to the bound): FAILS: where the feet
/// begin just above the belly's plane one computer stands the player at the door, and the other one lets them run on for up to
/// three metres. PREDICTED with walls: PASSES.
///
/// **Example.** A player runs up to their parked ship and in through the door. The view goes on, and stops at the controls
/// 1.2 m farther in, on the ship's computer and on the planet's.
#[test]
fn g_walls_a_player_runs_into_a_hull_that_is_parked_on_the_ground() {
    let up = DVec3::Y;
    let belly = BALL_M + STAND_CLEARANCE_M;
    let parked: Moves =
        Arc::new(move |_| FramePlacement::moving(up * (belly + HULL_HALF_M.y), DVec3::ZERO));
    let (mut asked, mut outside, mut apart) = (vec![], vec![], vec![]);
    let mut most_mm: f64 = 0.0;
    for mps in [1.4, 6.0] {
        for over_mm in [-0.9, -0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.4, 0.6, 0.9] {
            let case = (mps, over_mm);
            // The player came in at the side by the way of six ticks, on the ground there.
            let depth = 0.5 + mps * 6.0 * config().tick_dt_s;
            let (x, z) = (HULL_HALF_M.x - depth, LEDGE_Z_M);
            let ledge = (belly * belly - x * x - z * z).sqrt() - belly;
            let feet = DVec3::new(x, ledge + over_mm * 1.0e-3 - HULL_HALF_M.y, z);
            let eye = feet + up * HUMAN_BODY.reach_m;
            let mut record = StampedPose::at_rest(PLANET_FRAME, eye, UniverseTick(F));
            record.vel = DVec3::NEG_X * mps;
            let mut own = the_hulls_computer(&parked);
            let _ = tick_to(&mut own, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
            let _ = tick_to(&mut own, F - 1, vec![adopted_head(Fence(2))]);
            let mut others: Vec<Rig> = [system_kind(), planet_kind()]
                .map(|kind| {
                    let mut rig = system_7_with_the_hull(kind, &parked);
                    let gm = BALL_PULLS * BALL_M * BALL_M;
                    let field = move |at: DVec3, _| point_mass_pull(gm, at);
                    rig.world
                        .insert_resource(RealmField(Some(FieldFn(Arc::new(field)))));
                    rig.world.insert_resource(RealmLevel(Some(BALL_M)));
                    rig.world
                        .insert_resource(GroundSource(Some(Box::new(Ledge))));
                    rig
                })
                .into();
            for rig in &mut others {
                let hull = parked(secs(F));
                let place = LatticePos::at(hull.origin_cell, hull.origin);
                let mut at_f = StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(F));
                at_f.pos = place.translated(eye, Tier::Fine);
                at_f.vel = record.vel;
                let _ = the_record_leaves(rig, PLANET, at_f);
            }
            for k in 0..=GAP + GLIDE {
                let mut words = Vec::new();
                words.extend((k == 0).then(|| record_of(Thing::Player, PLANET, record)));
                words.extend((k == GAP).then(|| word_that_gives(&own, Thing::Player)));
                words.push(input_msg(6 + k, Fence(1), [0.0; 3], [0.0, 0.0]));
                let sent = tick_to(&mut own, F + k, words);
                for rig in others.iter_mut().filter(|_| k > 0) {
                    let _ = tick_to(rig, F + k, vec![]);
                }
                if k < GAP {
                    continue;
                }
                let asks = asks(&sent);
                asked.extend((!asks.is_empty()).then_some((case, k, asks)));
                let [here, _] = ends(&own);
                let is_out = the_hulls_region().shape.signed_distance(here) > 0.0;
                outside.extend(is_out.then_some((case, k, here)));
                for (who, rig) in others.iter().enumerate() {
                    let off = (ends(rig)[0] - here).length();
                    let way = mps * secs(k);
                    let curve = way * way / (2.0 * BALL_M);
                    most_mm = most_mm.max(off * 1.0e3);
                    apart.extend((off > CONTACT_SLOP_M + curve).then_some((case, k, who, off)));
                }
            }
        }
    }
    println!("G-WALLS, PARKED: the computers of an edge at most {most_mm:.6} mm apart");
    assert_eq!(
        (outside.len(), asked.len(), apart.len()),
        (0, 0, 0),
        "(1) out of the hull: {:?}, asked for: {:?}; (2) apart: {:?}",
        outside.first(),
        asked.first(),
        apart,
    );
}

/// ★ G-WALLS, ASKED FOR (rule 4; FOUND by M35; written before the cure), on two shard kinds. A hull floats in System 7, and a
/// player flies down at its roof at the suit's full stick, 15 m/s. Nobody answers System 7's request, so no record leaves.
/// Required:
/// 1. from the request on the player's eye is in the hull at each tick;
/// 2. a hull that never said that it has engines holds nobody: the player flies through it, as before.
///
/// PREDICTED before the cure: (1) FAILS seven ticks behind the request; (2) PASSES.
///
/// **Example.** A player dives on their ship, and the orchestrator is late. The player waits at the ship's floor, and the ship
/// takes them. Before, they were 20 m under it by then, and had to turn round.
#[test]
fn g_walls_a_player_whose_ship_was_asked_for_does_not_fly_through_it() {
    let floats: Moves = Arc::new(|_| {
        let mut hull = FramePlacement::moving(DVec3::new(2_000.0, 0.0, 0.0), DVec3::ZERO);
        hull.orientation = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        hull
    });
    let bound = the_hulls_region().shape;
    let flight = |kind: NodeKind, has_engines: bool| {
        let mut rig = system_7_with_the_hull(kind, &floats);
        if !has_engines {
            let mut hulls = rig.world.resource_mut::<MovingChildren>();
            let book = hulls.integrator_mut();
            book.0.get_mut(&PLANET).expect("the hull").facts = None;
        }
        let _ = tick_to(&mut rig, F - 3, vec![]);
        let _ = rig.attach_request_with(SESSION, GATEWAY, None);
        let _ = rig.confirm_entity_grant(SESSION);
        // The hull's roof is 3 m from its centre, toward System 7's +Z.
        let over = DVec3::new(2_000.0, 0.0, 7.0);
        let mut pose = StampedPose::at_rest(config().frame, over, UniverseTick(F));
        pose.vel = DVec3::NEG_Z * 15.0;
        let mut dots = rig.world.resource_mut::<Dots>();
        let dot = dots.0.get_mut(&SESSION).expect("the player");
        dot.pose = pose;
        (dot.prev_offset, dot.prev_at) = (pose.pos, UniverseTick(F));
        let (mut asked_at, mut out) = (None, None);
        for k in 1..=60 {
            let stick = input_msg(k, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0]);
            let sent = tick_to(&mut rig, F + k, vec![stick]);
            asked_at = asked_at.or(asks(&sent).contains(&PLANET).then_some(k));
            let [eye, _] = ends(&rig);
            let is_out = asked_at.is_some() & (bound.signed_distance(eye) > 0.0);
            out = out.or(is_out.then_some(k));
        }
        (asked_at, out.map(|k| k - asked_at.unwrap_or(k)))
    };
    let seen = [system_kind(), planet_kind()].map(|kind| [flight(kind, true), flight(kind, false)]);
    println!("G-WALLS, ASKED FOR: (asked at, out again so many ticks later): {seen:?}");
    for [holds, passes] in seen {
        assert!(
            holds.0.is_some() & passes.0.is_some(),
            "System 7 asks for the hull"
        );
        assert_eq!(
            holds.1, None,
            "(1) out of the hull so many ticks behind the request"
        );
        assert!(
            passes.1.is_some(),
            "(2) a hull with no engines holds nobody"
        );
    }
}

/// ★ G-WALLS, THE SHIP STARTS WITH ITS PILOT IN IT (rule 4; FOUND by M35; written before the cure): a player dives at 15 m/s
/// into the hull, with the stick pushed all the time. Required: the hull's computer states no push before the tick in which
/// the player stands at the controls, and the full push of the stick from that tick on.
///
/// PREDICTED before the cure: FAILS: it states the full push from the first input on, six ticks before the promote.
///
/// **Example.** A pilot dives into their ship with `W` pressed. Before, the ship flew off while its star system's picture still
/// showed the pilot over it.
#[test]
fn g_walls_a_ship_starts_when_its_pilot_stands_in_it() {
    let mut own = the_hulls_computer(&flies(0.0));
    let _ = tick_to(&mut own, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = tick_to(&mut own, F - 1, vec![adopted_head(Fence(2))]);
    let record = the_record(DVec3::NEG_Y, 15.0, false);
    let mut pushes = Vec::new();
    for k in 0..=GAP + GLIDE + 5 {
        let mut words = Vec::new();
        words.extend((k == 0).then(|| record_of(Thing::Player, PLANET, record)));
        words.extend((k == GAP).then(|| word_that_gives(&own, Thing::Player)));
        words.push(input_msg(6 + k, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0]));
        let sent = tick_to(&mut own, F + k, words);
        let drives = pushes_of(&sent);
        pushes.extend(drives.into_iter().map(|push| (k, push != [0; 3])));
    }
    let stands = GAP + GLIDE;
    let wants: Vec<(u64, bool)> = (stands..=stands + 5).map(|k| (k, true)).collect();
    assert_eq!(
        pushes, wants,
        "(the tick behind the record, whether the hull pushes)"
    );
}

/// The pushes that a tick's words state to the parent's computer.
fn pushes_of(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<[i64; 3]> {
    let flows = sent.iter().filter(|(to, ..)| *to == ANCESTOR);
    let flows = flows.filter_map(|(.., bytes)| postcard::from_bytes::<InterShardFlow>(bytes).ok());
    let drives = flows.filter_map(|flow| match flow {
        InterShardFlow::ChildDrive(drive) => Some(drive.push),
        _ => None,
    });
    drives.collect()
}
