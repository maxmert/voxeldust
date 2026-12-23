//! ★ THE CHILDREN THAT DO NOT MOVE (S10; kept apart by the physics track's F8-15c, ruling PH83; the step 1 plan's
//! §3.120 item 3 (e)).
//!
//! An author states its moving children at each tick, and the still ones once, on the reliable lane. This module keeps
//! the still children of one window, each one once, and says which of them stand at a tick.
//!
//! - ★ A ROW STANDS FROM THE TICK OF THE STATEMENT THAT BROUGHT IT, UP TO THE TICK OF THE ONE THAT ENDS IT. A picture
//!   is composed at the newest tick that each window of its chain holds, so it can stand some ticks behind the newest
//!   word of one of them. A child that flies off since is a mover in the newer levels, and in the older ones it still
//!   stands where it was parked.
//! - The first statement of a window speaks for each tick before it too: nothing else is known of them.
//! - A child that the membership verdict does not name stands nowhere, at each tick that the window holds.
//!
//! **Example.** A hull parked on the third planet flies off at tick 120. The planet's statement of tick 120 names it no
//! more, and the planet's frame of tick 120 states it as a mover. The frame of the galaxy is late, so the gateway
//! composes tick 118, and the hull stands in that picture where it was parked.
//!
//! Owns: the still rows with their ticks, which of them the verdict names, the digest of the newest statement. Does NOT
//! own: the levels and the movers in them ([`crate::window::WindowIngest`]) and the roster that joins the two
//! ([`crate::window::Roster`]).

use std::collections::BTreeSet;

use vd_core::ids::UniverseTick;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::RealmSnap;

/// A still child's row with the first tick that it stands for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Still {
    row: RealmSnap,
    from: UniverseTick,
}

/// A row that a later statement ended, with the first tick that it stands for no more.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ended {
    still: Still,
    until: UniverseTick,
    /// Whether the membership verdict names the child.
    named: bool,
}

/// The still children of one window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StillChildren {
    /// The newest statement: each child once, in the order of the realms.
    rows: Vec<Still>,
    /// The places in `rows` of the children that the membership verdict names, or all of them before a verdict came.
    /// ★ A child that the verdict no longer names is NOT folded (2026-09-04, the eighth flight): the roster is
    /// send-on-change and lags the verdict by a beat, so a child that just left the range kept riding every level.
    named: Vec<usize>,
    /// The rows that later statements ended and that a held level can still ask for: a handful.
    ended: Vec<Ended>,
    /// The digest of the newest statement as its author made it: the keep-alive says it twice a second.
    digest: Option<u64>,
    /// Whether a statement came: one that names nobody is one too.
    heard: bool,
}

impl StillChildren {
    /// Hear the author's whole list of still children, stated at the tick `authored_at`, with the verdict `members`.
    ///
    /// The digest is of the rows as the author sent them, before they are put in the order of the realms: the shard
    /// compares it with its own, over the SAME bytes. An author that names a realm twice is heard once, with the row
    /// that it stated first.
    pub fn hear(
        &mut self,
        mut rows: Vec<RealmSnap>,
        authored_at: UniverseTick,
        members: &BTreeSet<RealmId>,
    ) {
        // Nothing held is not the same as a digest over nothing.
        self.digest = (!rows.is_empty())
            .then(|| postcard::to_allocvec(&rows).expect("closed wire rows encode infallibly"))
            .map(|encoded| vd_sim::stub::relay::statement_digest(&encoded));
        rows.sort_by_key(|r| r.realm);
        rows.dedup_by_key(|r| r.realm);
        let from = if std::mem::replace(&mut self.heard, true) {
            authored_at
        } else {
            UniverseTick(0)
        };
        let before = std::mem::take(&mut self.rows);
        self.rows = rows.into_iter().map(|row| Still { row, from }).collect();
        for still in before {
            let now = place_of(&self.rows, still.row.realm).map(|i| &mut self.rows[i]);
            match now.filter(|now| {
                stamped_at(&now.row, authored_at) == stamped_at(&still.row, authored_at)
            }) {
                Some(stands_on) => stands_on.from = still.from,
                None => self.ended.push(Ended {
                    still,
                    until: authored_at,
                    named: false,
                }),
            }
        }
        self.judge(members);
    }

    /// The membership verdict is `members` from now on; before a verdict came, and for one that names nobody, each
    /// still child is named. One step through the two lists, which both stand in the order of the realms.
    pub fn judge(&mut self, members: &BTreeSet<RealmId>) {
        let open = members.is_empty();
        let mut in_order = members.iter().peekable();
        let named = self.rows.iter().enumerate().filter(|(_, still)| {
            while in_order.next_if(|m| **m < still.row.realm).is_some() {}
            open | in_order.peek().is_some_and(|m| **m == still.row.realm)
        });
        self.named = named.map(|(place, _)| place).collect();
        for ended in &mut self.ended {
            ended.named = open | members.contains(&ended.still.row.realm);
        }
    }

    /// No level older than `oldest` is held any more: let go of each ended row that only such a level could ask for.
    pub fn trim(&mut self, oldest: UniverseTick) {
        self.ended.retain(|ended| ended.until > oldest);
    }

    /// Each child of the newest statement that stands at the tick `at`, in the order of the realms, stamped at it.
    pub(crate) fn standing(&self, at: UniverseTick) -> impl Iterator<Item = RealmSnap> + '_ {
        let named = self.named.iter().map(|place| &self.rows[*place]);
        let standing = named.filter(move |still| still.from <= at);
        standing.map(move |still| stamped_at(&still.row, at))
    }

    /// Each child that stood at the tick `at` by a statement that a later one ended, stamped at it.
    pub(crate) fn stood(&self, at: UniverseTick) -> impl Iterator<Item = RealmSnap> + '_ {
        let then = self.ended.iter().filter(move |ended| ended.stood(at));
        then.map(move |ended| stamped_at(&ended.still.row, at))
    }

    /// The row of `realm` at the tick `at`.
    pub(crate) fn row_of(&self, realm: RealmId, at: UniverseTick) -> Option<RealmSnap> {
        let place = place_of(&self.rows, realm).filter(|i| self.named.binary_search(i).is_ok());
        let now = place.map(|i| &self.rows[i]).filter(|s| s.from <= at);
        let now = now.map(|still| stamped_at(&still.row, at));
        now.or_else(|| self.stood(at).find(|row| row.realm == realm))
    }

    /// The author's own frame, as any of its rows states it.
    pub(crate) fn frame(&self) -> Option<FrameRef> {
        let ended = self.ended.iter().map(|ended| &ended.still);
        let mut all = self.rows.iter().chain(ended);
        all.next().map(|still| still.row.pose.frame)
    }

    /// Whether the newest statement names `realm`, whatever the verdict says of it.
    #[must_use]
    pub fn names(&self, realm: RealmId) -> bool {
        place_of(&self.rows, realm).is_some()
    }

    /// Each realm that the newest statement names.
    pub fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.rows.iter().map(|still| still.row.realm)
    }

    /// Whether the newest statement names nobody, or none came yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The digest of the newest statement, or `None` while it names nobody.
    #[must_use]
    pub fn digest(&self) -> Option<u64> {
        self.digest
    }
}

impl Ended {
    fn stood(&self, at: UniverseTick) -> bool {
        self.named & (self.still.from <= at) & (at < self.until)
    }
}

/// The place of `realm` in a list that stands in the order of the realms.
fn place_of(rows: &[Still], realm: RealmId) -> Option<usize> {
    rows.binary_search_by_key(&realm, |still| still.row.realm)
        .ok()
}

/// A still child's row at the tick `at`. ★ A STATIC PLACEMENT IS TIME-INVARIANT (2026-09-04, the ninth flight, pinned
/// by `a_static_row_composes_through_a_hop_at_a_later_tick`): the row is stamped at the LEVEL's tick. It used to keep
/// the tick its roster was sent at, and a hop at any later tick refused it for its instant — so from inside a hull, a
/// parent's static children (the star, a station) were composed only on the roster's own tick and the star was a point
/// with no body over it.
fn stamped_at(row: &RealmSnap, at: UniverseTick) -> RealmSnap {
    RealmSnap {
        pose: StampedPose {
            universe_tick: at,
            ..row.pose
        },
        ..*row
    }
}

/// The still children of a level that no window holds, for the tests of the fold.
#[cfg(test)]
pub(crate) static NOBODY: StillChildren = StillChildren {
    rows: Vec::new(),
    named: Vec::new(),
    ended: Vec::new(),
    digest: None,
    heard: false,
};

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::glam::DVec3;
    use vd_core::pose::LatticePos;

    const SYSTEM: FrameRef = FrameRef::SystemSpace { system_seed: 7 };

    fn parked(planet: u64, x_m: f64) -> RealmSnap {
        RealmSnap {
            realm: RealmId::Planet(planet),
            frame: FrameRef::PlanetCentered {
                planet_seed: planet,
            },
            pose: StampedPose::at_rest(SYSTEM, DVec3::new(x_m, 0.0, 0.0), UniverseTick(0)),
        }
    }

    /// Who stands at `at`, and where, in metres: read through the lists and through each question about one realm.
    fn who(still: &StillChildren, at: u64) -> Vec<(u64, f64)> {
        let at = UniverseTick(at);
        let all: Vec<RealmSnap> = still.standing(at).chain(still.stood(at)).collect();
        let stands = (0..10).filter_map(|planet| {
            let realm = RealmId::Planet(planet);
            let row = still.row_of(realm, at);
            assert_eq!(row.as_ref(), all.iter().find(|row| row.realm == realm));
            row.map(|row| {
                assert_eq!(row.pose.universe_tick, at);
                let at_m = row.pose.pos.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
                (planet, at_m.x)
            })
        });
        let stands: Vec<(u64, f64)> = stands.collect();
        assert_eq!(stands.len(), all.len(), "each child stands once");
        stands
    }

    /// ★ A STATEMENT ACTS FROM ITS OWN TICK ON. PREDICTED: PASSES; it FAILS where a held level reads the newest
    /// statement alone, whatever its tick.
    #[test]
    fn a_still_child_stands_from_its_statement_to_the_one_that_ends_it() {
        let everybody = BTreeSet::new();
        let mut still = StillChildren::default();
        assert!(still.is_empty());
        assert_eq!((still.digest(), still.frame()), (None, None));
        still.hear(
            vec![parked(3, 30.0), parked(1, 10.0)],
            UniverseTick(100),
            &everybody,
        );
        assert_eq!(still.frame(), Some(SYSTEM));
        // The first statement speaks for the ticks before it too.
        assert_eq!(who(&still, 90), [(1, 10.0), (3, 30.0)]);
        // At tick 120 the third planet's row goes, the second one comes and the first one stays.
        still.hear(
            vec![parked(1, 10.0), parked(2, 20.0)],
            UniverseTick(120),
            &everybody,
        );
        assert_eq!(who(&still, 119), [(1, 10.0), (3, 30.0)]);
        assert_eq!(who(&still, 120), [(1, 10.0), (2, 20.0)]);
        // At tick 125 the first one stands elsewhere, and the third one is parked again, elsewhere.
        let third = [parked(1, 11.0), parked(2, 20.0), parked(3, 33.0)];
        still.hear(third.to_vec(), UniverseTick(125), &everybody);
        assert_eq!(who(&still, 119), [(1, 10.0), (3, 30.0)]);
        assert_eq!(who(&still, 124), [(1, 10.0), (2, 20.0)]);
        assert_eq!(who(&still, 125), [(1, 11.0), (2, 20.0), (3, 33.0)]);
        // A statement of nobody ends each row, and the frame is known as long as a row is held.
        still.hear(Vec::new(), UniverseTick(130), &everybody);
        assert_eq!((still.digest(), still.is_empty()), (None, true));
        assert_eq!(still.frame(), Some(SYSTEM));
        assert_eq!(who(&still, 129).len(), 3);
        assert_eq!(who(&still, 130), []);
        // An ended row goes with the last level that can ask for it: the third one's old place went at tick 120.
        still.trim(UniverseTick(124));
        assert_eq!(who(&still, 119), [(1, 10.0)]);
        assert_eq!(who(&still, 124), [(1, 10.0), (2, 20.0)]);
        still.trim(UniverseTick(130));
        assert_eq!((who(&still, 129), still.frame()), (vec![], None));
        // Nobody stood still at tick 139: that was said, so a child that parks at tick 140 stands from then on.
        still.hear(vec![parked(5, 50.0)], UniverseTick(140), &everybody);
        assert_eq!(
            (who(&still, 139), who(&still, 140)),
            (vec![], vec![(5, 50.0)])
        );
    }

    /// The verdict acts at once, on the rows that stand and on the rows that are ended.
    #[test]
    fn a_child_that_the_verdict_leaves_out_stands_at_no_tick() {
        let named = |planets: &[u64]| -> BTreeSet<RealmId> {
            planets.iter().copied().map(RealmId::Planet).collect()
        };
        let mut still = StillChildren::default();
        let all = [parked(1, 10.0), parked(2, 20.0), parked(4, 40.0)];
        still.hear(all.to_vec(), UniverseTick(100), &named(&[0, 2, 3, 4, 9]));
        assert_eq!(who(&still, 100), [(2, 20.0), (4, 40.0)]);
        assert!(still.names(RealmId::Planet(1)) & !still.names(RealmId::Planet(3)));
        assert_eq!(still.realms().count(), 3);
        still.hear(vec![parked(1, 10.0)], UniverseTick(110), &named(&[1, 4]));
        assert_eq!(who(&still, 109), [(1, 10.0), (4, 40.0)]);
        still.judge(&named(&[2]));
        assert_eq!(who(&still, 109), [(2, 20.0)]);
        assert_eq!(who(&still, 110), []);
        still.judge(&named(&[]));
        assert_eq!(who(&still, 109), [(1, 10.0), (2, 20.0), (4, 40.0)]);
    }
}
