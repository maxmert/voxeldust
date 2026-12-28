//! ★ THE TIME THAT A THING DID NOT LIVE (F8-16b; ruling PH83; the step 1 plan's §3.124 part A2, rules 3 and 5; the track's
//! decisions under PH30, NOT A RULING).
//!
//! THE RULE. Each thing takes one step for each tick of the universe. Over two times it takes none: its realm paused (F8-3),
//! or its computer hung for longer than the window, the longest gap that a thing goes over by its own law. Nothing catches up
//! such a time. But the bodies round the thing did not stand: the place of a planet is a function of the tick. So the thing
//! goes on BESIDE THE BODY THAT HOLDS IT ([`vd_core::law::Bodies::holder`]): its place goes on by the way of that body, and its
//! speed by the change of that body's speed. It does not turn with the body.
//!
//! ★ THE REALM'S BOOK HAS A PAGE FOR EACH OF THESE TICKS TOO, and its children stand on it beside the bodies that hold them
//! (the writer's pass, `stub::placement::author_placements`).
//!
//! ★ A PAUSE IS THE REALM'S, ONE TIME FOR ALL ITS THINGS: each one lives the tick in which the realm pauses, and none lives
//! the ticks behind it up to the one in which the realm resumes. A thing whose own lease comes back later owes the ticks
//! since the resume, one window of them at most, and takes them by its own law when it is back. So two things that flew side
//! by side before the pause fly side by side behind it, whatever they are, and whenever their leases came.
//!
//! Owns: that one conversion, for every kind of thing that a realm moves ([`Beside`]).
//!
//! Does NOT own: which body holds a thing (the composition root builds the realm's [`RealmBodies`] from the masses of its
//! field), where a body stands (the realm's own motion of its child), or when a thing did not live (each pass knows it of the
//! things that it steps). It names no kind of thing, no kind of realm and no body.
//!
//! **Example.** A player floats 200 km over a planet that flies at 30 km/s round its star. The star system's computer loses
//! its link to the orchestrator, pauses for five seconds and goes on. The player floats 200 km over the planet, as before the
//! pause. Before this rule the planet was 150 km away by then.

use crate::stub::authored::AuthoredMotion;
use crate::stub::drive::RealmBodies;
use crate::stub::{RealmRegions, StubConfig};
use std::cell::RefCell;
use std::collections::BTreeMap;
use vd_core::UniverseTick;
use vd_core::frame::FramePlacement;
use vd_core::glam::DVec3;
use vd_core::kinematics::secs_since_epoch;
use vd_core::law::Bodies;
use vd_core::pose::{FrameRef, LatticePos, StampedPose};

/// ★ WHAT A REALM KNOWS OF THE BODIES THAT HOLD ITS THINGS: which of its children holds a place, and how each one moves.
pub(crate) struct Beside<'a> {
    bodies: &'a RealmBodies,
    regions: &'a RealmRegions,
    /// The realm's own frame, which the places and the motions of its children speak in.
    frame: FrameRef,
    tick_hz: f64,
    /// The bodies at each tick that this pass asked for: all things of a realm ask for the same one or two.
    at: RefCell<BTreeMap<UniverseTick, Bodies>>,
}

/// How far the body that holds a thing went over some time (metres), and by how much its velocity changed (m/s).
struct Way {
    by_m: DVec3,
    by_mps: DVec3,
}

impl<'a> Beside<'a> {
    pub(crate) fn new(
        config: &StubConfig,
        bodies: &'a RealmBodies,
        regions: &'a RealmRegions,
    ) -> Beside<'a> {
        Beside {
            bodies,
            regions,
            frame: config.frame,
            tick_hz: 1.0 / config.tick_dt_s,
            at: RefCell::default(),
        }
    }

    /// The way of the body that held the `place` at the tick `from`, from there to the tick `to`. `None` where no body that
    /// moves in this realm held it.
    fn of(&self, place: LatticePos, from: UniverseTick, to: UniverseTick) -> Option<Way> {
        let tier = self.frame.tier();
        let secs = |tick: UniverseTick| secs_since_epoch(tick.0, self.tick_hz);
        let bodies = self.bodies.0.as_ref()?;
        let mut at = self.at.borrow_mut();
        let then = at.entry(from).or_insert_with(|| bodies.at(secs(from)));
        let body = then.holder(place.delta_m(LatticePos::ORIGIN, tier))?;
        let motion = self.regions.motion_fn_of(body)?;
        let (was, is) = ((motion.0)(secs(from)), (motion.0)(secs(to)));
        let centre = |row: &FramePlacement| LatticePos::at(row.origin_cell, row.origin);
        Some(Way {
            by_m: centre(&is).delta_m(centre(&was), tier),
            by_mps: is.velocity - was.velocity,
        })
    }

    /// ★ The thing in the pose `pose` did not live from the pose's own tick to the tick `to`: it goes on beside the body that
    /// holds it, and the swept line of its next scan starts there (`read_last`). For how many ticks a body held it so. A thing
    /// that none held, or that stands in another frame than the realm's own, stays in its place.
    pub(crate) fn takes(
        &self,
        (pose, read_last): (&mut StampedPose, (&mut LatticePos, &mut UniverseTick)),
        to: UniverseTick,
    ) -> u64 {
        let ticks = to.0.saturating_sub(pose.universe_tick.0);
        let here = (pose.frame == self.frame).then_some(pose.pos);
        let way = here.and_then(|place| self.of(place, pose.universe_tick, to));
        let is_held = way.is_some();
        if let Some(way) = way {
            pose.pos = pose.pos.translated(way.by_m, self.frame.tier());
            pose.vel += way.by_mps;
            (*read_last.0, *read_last.1) = (pose.pos, to);
        }
        pose.universe_tick = to;
        u64::from(is_held) * ticks
    }

    /// ★ [`Beside::takes`] for a child with a `motion` in this realm's own frame, which did not live from the tick `from` to
    /// the tick `to`. Its facing and its spin stay. `None` where no body held it: it stays in its place.
    #[must_use]
    pub(crate) fn motion(
        &self,
        motion: AuthoredMotion,
        from: UniverseTick,
        to: UniverseTick,
    ) -> Option<AuthoredMotion> {
        let way = self.of(motion.place(), from, to)?;
        Some(motion.goes_on_by(way.by_m, way.by_mps))
    }
}
