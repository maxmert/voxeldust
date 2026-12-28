//! ★ THE TIME THAT A HAND-OVER TAKES FROM A THING (F8-16a; ruling PH83; the step 1 plan's §3.124 part A, items 1 to 5; the
//! track's decisions under PH30, NOT A RULING).
//!
//! THE RULE. A thing that crosses leaves its realm with a record, and the record speaks at its tick F. From F on the thing
//! takes at most one WINDOW of steps, whoever steps it: the shard that it leaves, and the shard that it enters. The window
//! is the life of a realm's placement books ([`crate::stub::placement_window_ticks`]: 57 ticks at 20 Hz, 2.85 s). Past it
//! the thing stands in the frame of THE REALM AT THE SEAM, the child of the two realms, and nothing catches up that time.
//! So the two shards have the thing at one place at each tick, however long its hand-over takes. ★ Two things part them. A
//! realm pulls with its own children alone (ruling PH16), so a player whose suit does not hold falls in the realm that
//! pulls and flies straight on in the other one: over a planet the two are 0.8 m apart after eight ticks at 20 Hz. And a
//! realm reads its own ground alone: a player who floats down into a parked ship stands on the planet's ground in the
//! planet's picture, and the ship's computer knows no ground, so there the player goes on to the ship's own bound.
//!
//! Owns: the tick that an arriving record counts as ([`counts_as`]); the record of an arrival that waits for its promote
//! ([`Handed`]); and at the source, since when a thing hands over, and where it stands past its window ([`HandsOver`]).
//!
//! Does NOT own: how a thing moves (its realm's pass steps it), who holds it (its authority), or when a hand-over ends (the
//! crossing in flight, the hold after the demote). It names no kind of thing and no kind of realm: it carries a place
//! between the frame of a realm and the frame of its child by the books that the realm authored, as the crossing does.
//!
//! **Example.** A planet flies at 30 km/s round its star. A player floats out of the planet's realm at 6 m/s, and in that
//! moment the line between the gateway and the orchestrator is cut for five seconds. The player floats on for 2.85 s, 17 m,
//! and stands there beside the planet. Then the star system takes the player at that same place beside the planet, and not
//! 150 km behind it.

use vd_core::UniverseTick;
use vd_core::frame::transfer_motion;
use vd_core::glam::DVec3;
use vd_core::placement::PlacementLedger;
use vd_core::pose::{FrameRef, RealmId, StampedPose};

/// ★ THE TICK THAT AN ARRIVING RECORD COUNTS AS in the realm `anchor` (§3.124 item 4): the record's own tick `stamp`, or
/// the oldest tick that the realm's books can still reach, whichever is later. So the thing takes the steps from there to
/// now, and never more than one window of them. In a realm with no book yet the record counts as its own tick.
///
/// **Example.** System 7's window is 57 ticks. A player's record of tick 1 000 is promoted at tick 1 004: it counts as a
/// record of tick 1 000, and the player takes 4 steps. Promoted at tick 1 100 it counts as a record of tick 1 043: the
/// planet's place is read there, and the player takes 57 steps.
#[must_use]
pub(crate) fn counts_as(
    placements: &PlacementLedger,
    anchor: RealmId,
    stamp: UniverseTick,
) -> UniverseTick {
    placements.head(anchor).map_or(stamp, |head| {
        let window = u64::from(placements.span_back());
        stamp.max(UniverseTick(head.at().0.saturating_sub(window)))
    })
}

/// ★ A RECORD AS ITS SOURCE SHIPPED IT, with the realm that it goes to (§3.124 items 4 and 9). An arrival keeps it until
/// its promote, which places the thing once more where it comes late ([`counts_as`]). The source of a loose thing keeps it
/// until the hand-over ends, so a batch that is asked for again carries that same record.
///
/// **Example.** A player's record out of the planet lands in System 7 at once, but the line of the promote is cut. System 7
/// placed the player with the planet's place of tick 1 000. At the promote at tick 1 100 it reads the record again, with
/// the planet's place of tick 1 043.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handed {
    /// The place and the speed in the frame of the realm at the seam, at the record's tick.
    pub(crate) pose: StampedPose,
    /// The spin in the axes of that frame, rad/s; nought for a kind of thing that states none.
    pub(crate) spin: DVec3,
    /// The realm that the thing enters.
    pub(crate) to: RealmId,
}

impl Handed {
    /// ★ HOW A BODY WITH NO SPIN OF ITS OWN WENT ON SINCE ITS RECORD, in the realm that it enters, whose frame is `own`
    /// (§3.124 item 4; FOUND by a review). `spin` is the record's spin placed in that frame, rad/s. Out of a child the body
    /// turned with the child, and it keeps that turn. One that came down stood still in the frame round the realm: how the
    /// realm turns there is the realm's own reading, and the crossing does not read it (SL1).
    ///
    /// **Example.** A ship turns by 10° a second. A player who floats out of it goes on to turn by 10° a second in the star
    /// system until the star system's computer takes the player over, as the ship's picture shows it.
    #[must_use]
    pub(crate) fn went_on_in(&self, own: FrameRef, spin: DVec3) -> WentOn {
        let at_the_seam = self.pose.frame == own;
        WentOn {
            turns: (!at_the_seam).then_some(spin),
            at_the_seam,
        }
    }
}

/// ★ HOW A BODY THAT ARRIVES WENT ON IN SPACE SINCE ITS RECORD, seen in the frame of the realm that it enters (§3.124 item 4;
/// both parts FOUND at the build). The realm that it left kept it on a straight line in the frame ROUND THE REALM AT THE
/// SEAM, and it kept its turn. So the steps of its gap here do the same.
///
/// **Example.** A ship rolls by 10° a second. A player floats in through its door and looks at a station outside. In the star
/// system the player flew straight on and looked at the station all the time. In the ship's frame that is a curve, and a turn
/// against the ship's roll.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WentOn {
    /// How its facing turned, in this realm's axes, rad/s. `None`: against this realm's own turn, as the realm reads it.
    pub(crate) turns: Option<DVec3>,
    /// Whether this realm is the one at the seam. Then its frame's own turn acts on the body, because the body flew
    /// straight on in the frame round this realm.
    pub(crate) at_the_seam: bool,
}

impl WentOn {
    /// A body that came over no edge: it turned no way of its own, and this realm is at no seam of it.
    pub(crate) const NOWHERE: WentOn = WentOn {
        turns: Some(DVec3::ZERO),
        at_the_seam: false,
    };
}

/// ★ SINCE WHEN A THING HANDS OVER, AT ITS SOURCE (§3.124 items 2 and 3): from the record's tick the thing takes one window
/// of steps by the hold rule. Then it stands in the frame of the realm at the seam. On the way up that is the source's
/// own frame; on the way down it is the frame of a child, and the source carries the thing with the place that it authors
/// for that child at each tick.
///
/// **Example.** A player walks to the door of a hull that flies at 1 km/s, and the hand-over into the hull's realm takes
/// five seconds. After 2.85 s the player stands at the door, and stays at the door while the hull flies on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandsOver {
    /// The tick of the record that left.
    since: UniverseTick,
    /// The frame of the realm at the seam, which the record speaks in.
    seam: FrameRef,
    /// Past the window: the place, the facing, the own speed and the spin in the seam's frame.
    stands: Option<(StampedPose, DVec3)>,
    /// ★ The newest input that the first record of this window holds (rule 18); `None` for a thing that heard none.
    heard: Option<u64>,
}

impl HandsOver {
    /// The record `record` leaves, and `heard` is the newest input in it. A thing that hands over already (`was`) and whose
    /// window still runs keeps the tick and the number of its first record: the orchestrator took that one, and asked again
    /// only because its answer was late. A thing that stands starts a new window, because its own speed left with this
    /// record.
    #[must_use]
    pub(crate) fn leaves(
        was: Option<HandsOver>,
        record: &StampedPose,
        heard: Option<u64>,
    ) -> HandsOver {
        was.filter(|hands| hands.stands.is_none())
            .unwrap_or(HandsOver {
                since: record.universe_tick,
                seam: record.frame,
                stands: None,
                heard,
            })
    }

    /// The newest input that the first record of this window holds. The slot of this hand-over names it or a higher one.
    #[must_use]
    pub(crate) fn heard(&self) -> Option<u64> {
        self.heard
    }

    /// The last tick that the thing's own motion steps to, for a window of `window` ticks.
    #[must_use]
    pub(crate) fn last_step(&self, window: u64) -> u64 {
        self.since.0.saturating_add(window)
    }

    /// The realm at the seam.
    #[must_use]
    pub(crate) fn realm_at_the_seam(&self) -> RealmId {
        self.seam.realm()
    }

    /// Whether the realm at the seam is the source's own realm, whose frame is `own`: the thing goes up and out of it.
    #[must_use]
    pub(crate) fn leaves_its_own(&self, own: FrameRef) -> bool {
        self.seam == own
    }

    /// ★ IT STANDS AT THE SEAM at the tick `now`: its `motion` (its pose with its spin) in its own realm's frame, at rest in
    /// the seam's frame. The first call keeps where it stands, with its own speed. Where the realm at the seam left this
    /// realm meanwhile, the thing stands in its own realm's frame.
    pub(crate) fn stand(
        &mut self,
        (pose, spin): (StampedPose, DVec3),
        placements: &PlacementLedger,
        now: UniverseTick,
    ) -> (StampedPose, DVec3) {
        let (own, at, seam) = (pose.frame, pose.universe_tick, self.seam);
        let (stands, _) = *self.stands.get_or_insert_with(|| {
            carried((pose, spin), seam, own.realm(), placements, at).unwrap_or((pose, spin))
        });
        let still = |pose: StampedPose| StampedPose {
            vel: DVec3::ZERO,
            ..pose
        };
        carried(
            (still(stands), DVec3::ZERO),
            own,
            own.realm(),
            placements,
            now,
        )
        .unwrap_or((
            StampedPose {
                universe_tick: now,
                ..still(pose)
            },
            DVec3::ZERO,
        ))
    }

    /// ★ ITS OWN MOTION WHERE IT STANDS, at the tick of its `pose`: the speed and the spin that it had when its window
    /// ended, or `None` while its window runs (its own pose holds them). For the abort that gives the thing back to this
    /// shard, and for the record that leaves again.
    #[must_use]
    pub(crate) fn own_motion(
        &self,
        pose: &StampedPose,
        placements: &PlacementLedger,
    ) -> Option<(StampedPose, DVec3)> {
        let own = pose.frame;
        self.stands
            .and_then(|stands| carried(stands, own, own.realm(), placements, pose.universe_tick))
    }
}

/// The motion `(pose, spin)` in the frame `to` at the tick `at`, by the book that the realm `anchor` authored for that tick
/// (each tick of the window has one; F8-16b). A motion that is in that frame already keeps its numbers. `None` where the book
/// names no such child.
pub(super) fn carried(
    (pose, spin): (StampedPose, DVec3),
    to: FrameRef,
    anchor: RealmId,
    placements: &PlacementLedger,
    at: UniverseTick,
) -> Option<(StampedPose, DVec3)> {
    let dated = |universe_tick| StampedPose {
        universe_tick,
        ..pose
    };
    if pose.frame == to {
        return Some((dated(at), spin));
    }
    let book = placements.first_from(anchor, at)?;
    transfer_motion(&dated(book.at()), spin, to, book).ok()
}
