//! ★ THE CHILDREN THAT MOVE, FOUND WHERE THIS REALM WROTE THEM (F8-16c, rule B-13 (a); rulings PH42, PH55 and PH83; the step 1
//! plan's §3.125; D-PHYS-1 (xxxxxxxxxxxxx)).
//!
//! The scan asks a thing only about the realms that can hold it. A child that stands is in the child index, at the place that this
//! realm authored for it. A child that moves is found here, at the place that this realm wrote for it in the placements of the
//! tick, the ones that the verdict reads. What moves the child makes no difference: an orbit, or the pushes of its engine (SL4).
//!
//! **Example.** A pilot flies a freighter 10 km through System 7 and stops it. A player floats into its hangar. System 7's scan
//! finds the freighter where it is now, so the player goes aboard. Before, System 7 looked for the freighter at the place where it
//! had come in, and nobody could board it again.
//!
//! One index stands for one pair of instants: the instant at which the scan read a thing last, and the instant of the question. In an
//! ordinary tick a scan makes one for the players, one for the loose things and one for the ships. A thing that the scan did not
//! read for some ticks (it waited for its ground) brings a pair of its own. A realm keeps its placements for one window, so each
//! of the three makes at most one index for each tick of the window.

use super::authored::MovingChildren;
use super::regions::ball_m;
use super::{RealmRegions, StubStats};
use std::collections::BTreeMap;
use vd_core::UniverseTick;
use vd_core::child_index::{ChildIndex, IndexedChild};
use vd_core::geometry::Asked;
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, LatticePos, RealmId, Tier};

/// One child that moves: its name, its frame, and how far it reaches from its centre, metres ([`ball_m`]).
type Ball = (RealmId, FrameRef, f64);

/// What one index stands for: the tick at which a thing was read last (`None` where nobody holds its placements), the tick of the
/// question, and the bits of the lead.
type Pair = (Option<UniverseTick>, UniverseTick, u64);

/// This realm's children that move, for one scan.
pub(crate) struct Movers<'a> {
    regions: &'a RealmRegions,
    driven: &'a MovingChildren,
    /// Read at the first question of the scan.
    balls: Option<Vec<Ball>>,
    made: BTreeMap<Pair, ChildIndex>,
}

impl<'a> Movers<'a> {
    /// The children of `regions` that a function of the time moves, and the `driven` ones.
    pub(crate) fn new(regions: &'a RealmRegions, driven: &'a MovingChildren) -> Movers<'a> {
        Movers {
            regions,
            driven,
            balls: None,
            made: BTreeMap::new(),
        }
    }

    /// ★ Adds to `found` each child that moves and that the thing of `asked` can have touched on its way in this realm's frame,
    /// from the first place of `line` to the second one. `found` comes with the children that the lasting index named. The ones
    /// that move go out of it first: that index holds the place where a ship stood last.
    ///
    /// While the thing goes along its line, the child goes from its place in the older placements to its place in the newer ones,
    /// and both go straight. Where the thing is in the child's ball at one part of the way, it is in the ball round the middle
    /// of the child's way that is larger by half of that way. The index holds that ball.
    pub(crate) fn beside(
        &mut self,
        asked: &Asked<'_>,
        line: (LatticePos, LatticePos),
        tier: Tier,
        found: &mut Vec<RealmId>,
        stats: &mut StubStats,
    ) {
        let (regions, driven) = (self.regions, self.driven);
        let balls = self.balls.get_or_insert_with(|| {
            let own = regions.own().into_iter();
            let moving = own.flat_map(|own| regions.moving_now(own, driven));
            moving.map(|r| (r.realm, r.frame, ball_m(r))).collect()
        });
        if balls.is_empty() {
            return; // nothing moves in this realm
        }
        found.retain(|child| !driven.moves(*child));
        let pages = (asked.before.map(|(_, page)| page), asked.now.1);
        let lead_s = asked.lead_s;
        let pair = (
            pages.0.map(|page| page.at()),
            pages.1.at(),
            lead_s.to_bits(),
        );
        let index = self.made.entry(pair).or_insert_with(|| {
            stats.containment_mover_indexes += 1;
            index_of(balls, pages, lead_s, tier)
        });
        index.candidates_segment(line.0, line.1, tier, found);
    }
}

/// The index of `balls` for the two `pages` of placements, each child led by its own speed for `lead_s` seconds.
///
/// The verdict leads a thing in the child's own axes, which can turn. So a child that turns has a larger ball: by the way that its
/// edge goes in that time. A thing that is in the child's ball now is always found. (A limit: a ship outside of the ball of a child
/// that turns fast is found when it is in that ball, and not `lead_s` before.)
///
/// A child that came in between the two pages stands at its place of the newer one. A child that the newer one does not name yet has
/// no place, and no leaf.
fn index_of(
    balls: &[Ball],
    (before, now): (Option<&PlacementBook>, &PlacementBook),
    lead_s: f64,
    tier: Tier,
) -> ChildIndex {
    let stands = |page: &PlacementBook, frame: FrameRef| {
        page.of(frame).map(|row| {
            let place = LatticePos::at(row.origin_cell, row.origin);
            let led = place.translated(row.velocity * lead_s, tier);
            (led, row.angular_velocity.length())
        })
    };
    let leaves = balls.iter().filter_map(|&(realm, frame, reach_m)| {
        let (to, turns) = stands(now, frame)?;
        let was = before.and_then(|page| stands(page, frame));
        let (from, turned) = was.unwrap_or((to, turns));
        let way = to.delta_m(from, tier);
        Some(IndexedChild {
            realm,
            centre: from.translated(way * 0.5, tier),
            radius_m: reach_m * (1.0 + turns.max(turned) * lead_s) + way.length() * 0.5,
        })
    });
    ChildIndex::build(&leaves.collect::<Vec<_>>(), tier)
}
