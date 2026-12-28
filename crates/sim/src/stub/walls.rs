//! ★ THE WALLS OF A SHIP THAT TAKES SOMEBODY ABOARD (the physics track's F8-16a, rule 4; ruling PH83; the step 1 plan's §3.124
//! item 3a; FOUND by a reader before the commit).
//!
//! In a realm that flies on its occupant's stick nobody walks. Whoever comes in flies on by their own motion for as long as
//! the old picture can show them, and stands then at the controls. At the suit's full stick that way is 10 m long, and the
//! game's own hull is 6 m high: the player was out of its belly before the controls had them. A ship has no rooms for a body
//! yet, so its bound stands in for them: IT IS A WALL FOR WHOEVER IS IN IT, from the tick on in which the realm round the ship
//! asked for them. The body's eye does not go out again before the controls have the player, and the feet do not either once
//! they are in. A wall pushes along its normal alone, so a body goes on along it.
//!
//! Both computers of the edge read the rule: the ship's own one for the body, and the one that the player leaves for the copy
//! in the old picture. So the body is at one place in both pictures.
//!
//! **Example.** A player flies down at 15 m/s on a hull that floats in space. Before, they were four metres under its belly
//! when the hull's computer had them, and it asked at once to give them back. Now they stand at its floor.
//!
//! ★ THE FEET ARE WHERE THEY WILL BE ON THE SHIP'S DECK, for both computers (FOUND by M35 on the whole matrix). In space a
//! body's own up is the one that its facing says, and in the ship it is the deck's from the first step on (rule 18). A player
//! who dives head first has their feet beside their eye out there, and under it in the ship. So with the body's own up one
//! computer stood the diver on their face at the floor, and the other one pushed them up again by 1.8 m.
//!
//! ★ WHY A WALL, AND NO END OF THE WAY (the first draft): there the body stood at the first place where it came to the bound.
//! The feet of a player who runs into a parked ship go along the plane of its belly, some micrometres in or out of it. So one
//! computer could stand the player at the door and the other one a metre farther in. A wall moves such a body by those
//! micrometres.

use super::dot::Dot;
use super::handed::carried;
use vd_core::geometry::{Boundary, RealmRegion};
use vd_core::glam::DVec3;
use vd_core::kinematics;
use vd_core::placement::PlacementLedger;
use vd_core::pose::{FrameRef, LatticePos, StampedPose};

/// How near a body comes to a wall, metres: some steps of the record's grid, so that a body at the wall is inside for its
/// next step too. The two computers of an edge can have a body at a wall that much apart.
const GAP_M: f64 = 1.0e-5;

/// The walls of a realm that flies on its occupant's stick: its bound, round the origin of the realm's own frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walls {
    frame: FrameRef,
    bound: Boundary,
}

/// A body as the ship has it at one tick: its motion in the ship's frame, and its feet and its eye, metres from the ship's
/// centre.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Aboard {
    pose: StampedPose,
    ends_m: [DVec3; 2],
}

impl Walls {
    /// The walls of the realm of `region`.
    pub(crate) fn of(region: &RealmRegion) -> Walls {
        Walls {
            frame: region.frame,
            bound: region.shape,
        }
    }

    /// The body of `dot` as the ship has it at the tick of the dot's pose, by the place that this realm authored for the ship
    /// at that tick. On the ship's own computer the body is in the ship's frame already. Its feet are where they are on the
    /// ship's deck, by the law of an arrival where nothing pulls ([`kinematics::up_beside`]). `None` for a body whose own
    /// state has not landed, and where no page names the ship.
    pub(crate) fn sees(&self, dot: &Dot, placements: &PlacementLedger) -> Option<Aboard> {
        let (own, at) = (dot.pose.frame, dot.pose.universe_tick);
        let motion = (dot.pose, DVec3::ZERO);
        let (pose, _) = carried(motion, self.frame, own.realm(), placements, at)?;
        let eye = pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
        let up = kinematics::up_beside(pose.orient, DVec3::Y);
        let reach_m = dot.walker?.body.reach_m;
        Some(Aboard {
            pose,
            ends_m: [eye - up * reach_m, eye],
        })
    }

    /// ★ A STEP THAT BEGAN AT `was` IS OVER, AND THE WALLS HOLD THE BODY: the feet and the eye, each where it was in the ship
    /// when the step began. (Which one comes first says nothing: a ship that takes somebody aboard is higher than a body.) Only
    /// the place and the speed of `dot` change.
    pub(crate) fn hold(&self, dot: &mut Dot, was: &Aboard, placements: &PlacementLedger) {
        let own = dot.pose.frame;
        let held = self.sees(dot, placements).and_then(|is| {
            let held = self.held(was, &is)?;
            let motion = (held, DVec3::ZERO);
            carried(motion, own, own.realm(), placements, held.universe_tick)
        });
        if let Some((pose, _)) = held {
            (dot.pose.pos, dot.pose.vel) = (pose.pos, pose.vel);
        }
    }

    /// The motion of the body `is` in the ship's frame where a wall holds it; `None` where no wall does.
    fn held(&self, was: &Aboard, is: &Aboard) -> Option<StampedPose> {
        let (mut moved, mut vel) = (DVec3::ZERO, is.pose.vel);
        for (began, ends) in was.ends_m.into_iter().zip(is.ends_m) {
            if self.bound.signed_distance(began) <= 0.0 {
                let (held, slower) = self.bound.held_inside(ends + moved, vel, GAP_M);
                (moved, vel) = (held - ends, slower);
            }
        }
        (moved != DVec3::ZERO).then(|| StampedPose {
            pos: is.pose.pos.translated(moved, is.pose.frame.tier()),
            vel,
            ..is.pose
        })
    }
}
