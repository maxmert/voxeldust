//! ★ THE CHILDREN THAT DO NOT MOVE (S10; kept apart by the physics track's F8-15c, ruling PH83; the step 1 plan's
//! §3.120 item 3 (e)).
//!
//! An author states its moving children at each tick, and the still ones once, on the reliable lane. This module keeps
//! the still children of one window, each one once, and says which of them stand at a tick.
//!
//! - ★ A ROW STANDS UP TO THE TICK OF THE STATEMENT THAT ENDS IT. A picture is composed at the newest tick that each
//!   window of its chain holds, so it can stand some ticks behind the newest word of one of them. A child that flies off
//!   since is a mover in the newer levels, and in the older ones it still stands where it was parked.
//! - ★ A CHILD THAT A STATEMENT NAMES FOR THE FIRST TIME STOOD THERE BEFORE TOO (F8-15e, a review's finding): it does not
//!   move, and nothing else is known of it. So it stands at each tick that the window holds. Only where the window knew
//!   the child at another place does the row stand from its statement on. (A level that states a child as a mover wins,
//!   [`crate::window::Roster`].)
//! - A child that the list of the realms in range does not name stands nowhere, at each tick that the window holds
//!   ([`crate::in_range::InRange`]).
//!
//! **Example.** A hull parked on the third planet flies off at tick 120. The planet's statement of tick 120 names it no
//! more, and the planet's frame of tick 120 states it as a mover. The frame of the galaxy is late, so the gateway
//! composes tick 118, and the hull stands in that picture where it was parked.
//!
//! **Example.** A player far out in the dark holds the galaxy's window open, and System 7 is too far to be named in it. A
//! pilot of the same gateway flies out of System 7, and the galaxy names System 7 at tick 166. The pilot's new picture
//! stands at the tick of the old one, 160, and System 7 is in it.
//!
//! - ★ A CHILD THAT THE NEWEST STATEMENT NAMES NO MORE has a last word here ([`StillChildren::left_until`], F8-16a): it can
//!   be a mover in a level that is late, or it can be with another realm whose computer is late.
//!
//! Owns: the still rows with their ticks, which of them the list names, the digest of the newest statement. Does NOT
//! own: the levels and the movers in them ([`crate::window::WindowIngest`]) and the roster that joins the two
//! ([`crate::window::Roster`]).

use std::collections::{BTreeMap, btree_map::Entry};

use vd_core::ids::UniverseTick;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::RealmSnap;

use crate::in_range::InRange;
use crate::words::Leaver;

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
    /// Whether the child is in range.
    named: bool,
}

/// The still children of one window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StillChildren {
    /// The newest statement: each child once, in the order of the realms.
    rows: Vec<Still>,
    /// The places in `rows` of the children that the list of the realms in range names, or all of them before a list
    /// came. ★ A child that the list no longer names is NOT folded (2026-09-04, the eighth flight): the roster is
    /// send-on-change and lags the list by a beat, so a child that just left the range kept riding every level.
    named: Vec<usize>,
    /// The rows that later statements ended and that a held level can still ask for, for each child in the order of the
    /// statements: a handful.
    ended: BTreeMap<RealmId, Vec<Ended>>,
    /// The digest of the newest statement as its author made it: the keep-alive says it twice a second.
    digest: Option<u64>,
    /// Whether a statement came: one that names nobody is one too.
    heard: bool,
}

impl StillChildren {
    /// Hear the author's whole list of still children, stated at the tick `authored_at`, with the realms in `range`.
    ///
    /// The digest is of the rows as the author sent them, before they are put in the order of the realms: the shard
    /// compares it with its own, over the SAME bytes. An author that names a realm twice is heard once, with the row
    /// that it stated first.
    pub fn hear(&mut self, mut rows: Vec<RealmSnap>, authored_at: UniverseTick, range: &InRange) {
        // Nothing held is not the same as a digest over nothing.
        self.digest = (!rows.is_empty())
            .then(|| postcard::to_allocvec(&rows).expect("closed wire rows encode infallibly"))
            .map(|encoded| vd_sim::stub::relay::statement_digest(&encoded));
        rows.sort_by_key(|r| r.realm);
        rows.dedup_by_key(|r| r.realm);
        self.heard = true;
        let is_there =
            |a: &RealmSnap, b: &RealmSnap| stamped_at(a, authored_at) == stamped_at(b, authored_at);
        let before = std::mem::take(&mut self.rows);
        let rows = rows.into_iter().map(|row| {
            let stood = place_of(&before, row.realm).map(|i| &before[i]);
            let from = match stood {
                Some(stood) if is_there(&stood.row, &row) => stood.from,
                Some(_) => authored_at,
                None => stood_since(&mut self.ended, &row, authored_at),
            };
            Still { row, from }
        });
        let rows: Vec<Still> = rows.collect();
        let goes = |still: &Still| {
            let now = place_of(&rows, still.row.realm).map(|i| &rows[i].row);
            !now.is_some_and(|now| is_there(now, &still.row))
        };
        for still in before.into_iter().filter(goes) {
            let ended = Ended {
                still,
                until: authored_at,
                named: false,
            };
            let rows = self.ended.entry(still.row.realm).or_default();
            rows.push(ended);
        }
        self.rows = rows;
        self.judge(range);
    }

    /// The realms in range are `range` from now on; before a list came, each still child is named. One step through the
    /// two lists, which both stand in the order of the realms.
    pub fn judge(&mut self, range: &InRange) {
        let open = range.is_open();
        let mut in_order = range.realms().peekable();
        let named = self.rows.iter().enumerate().filter(|(_, still)| {
            while in_order.next_if(|m| *m < still.row.realm).is_some() {}
            open | in_order.peek().is_some_and(|m| *m == still.row.realm)
        });
        self.named = named.map(|(place, _)| place).collect();
        for (realm, rows) in &mut self.ended {
            let named = open | range.names(*realm);
            rows.iter_mut().for_each(|ended| ended.named = named);
        }
    }

    /// No level older than `oldest` is held any more: let go of each ended row that only such a level could ask for.
    pub fn trim(&mut self, oldest: UniverseTick) {
        self.ended.retain(|_, rows| {
            rows.retain(|ended| ended.until > oldest);
            !rows.is_empty()
        });
    }

    /// Each child of the newest statement that stands at the tick `at`, in the order of the realms, stamped at it.
    pub(crate) fn standing(&self, at: UniverseTick) -> impl Iterator<Item = RealmSnap> + '_ {
        let named = self.named.iter().map(|place| &self.rows[*place]);
        let standing = named.filter(move |still| still.from <= at);
        standing.map(move |still| stamped_at(&still.row, at))
    }

    /// Each child that stood at the tick `at` by a statement that a later one ended, stamped at it.
    pub(crate) fn stood(&self, at: UniverseTick) -> impl Iterator<Item = RealmSnap> + '_ {
        let then = self.ended.values().flatten();
        let then = then.filter(move |ended| ended.stood(at));
        then.map(move |ended| stamped_at(&ended.still.row, at))
    }

    /// ★ WHO STOOD STILL HERE AND IS NOT NAMED ANY MORE by the statements up to the tick `until` (F8-16a, rule 17), each one
    /// with its row of the tick before the statement that ended it. In range or not: the list lets go of a child that left in
    /// the same tick as its author does.
    ///
    /// **Example.** A ship that is parked in System 7 flies off at tick 120. The statement that names it no more comes in
    /// time, and System 7's level of that tick is two ticks late. For these two ticks the ship stands where it was parked.
    /// Before, it was out of the picture until the level came.
    pub(crate) fn left_until(&self, until: UniverseTick) -> impl Iterator<Item = Leaver> + '_ {
        let ended = self.ended.values().flatten();
        let ended = ended.filter(move |ended| ended.until <= until);
        ended.map(|ended| {
            let at = UniverseTick(ended.until.0.saturating_sub(1));
            Leaver {
                last: stamped_at(&ended.still.row, at),
                at,
                out: ended.until,
                before: [None; 2],
            }
        })
    }

    /// The row of `realm` at the tick `at`.
    pub(crate) fn row_of(&self, realm: RealmId, at: UniverseTick) -> Option<RealmSnap> {
        let place = place_of(&self.rows, realm).filter(|i| self.named.binary_search(i).is_ok());
        let now = place.map(|i| &self.rows[i]).filter(|s| s.from <= at);
        let then = self.ended.get(&realm).into_iter().flatten();
        let then = then.filter(|ended| ended.stood(at));
        let row = now.or_else(|| then.map(|ended| &ended.still).next_back());
        row.map(|still| stamped_at(&still.row, at))
    }

    /// The author's own frame, as any of its rows states it.
    pub(crate) fn frame(&self) -> Option<FrameRef> {
        let ended = self.ended.values().flatten().map(|ended| &ended.still);
        let mut all = self.rows.iter().chain(ended);
        all.next().map(|still| still.row.pose.frame)
    }

    /// Whether the newest statement names `realm`, in range or not.
    #[must_use]
    pub fn names(&self, realm: RealmId) -> bool {
        place_of(&self.rows, realm).is_some()
    }

    /// Each realm that the newest statement names.
    pub fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.rows.iter().map(|still| still.row.realm)
    }

    /// Whether a statement came, also one that names nobody.
    #[must_use]
    pub fn is_heard(&self) -> bool {
        self.heard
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

/// The first tick that `row` stands for, where a statement of the tick `authored_at` names a child that the one before it
/// did not name. `ended` holds the rows that later statements ended.
///
/// - Nothing is held of the child: it stood there at each tick that the window holds.
/// - It stood there when a statement ended its row: it stood there all the time, and that row is taken up again.
/// - It stood elsewhere last: it stands there from the statement on.
fn stood_since(
    ended: &mut BTreeMap<RealmId, Vec<Ended>>,
    row: &RealmSnap,
    authored_at: UniverseTick,
) -> UniverseTick {
    let Entry::Occupied(mut held) = ended.entry(row.realm) else {
        return UniverseTick(0);
    };
    let row = stamped_at(row, authored_at);
    let is_same = |last: &mut Ended| stamped_at(&last.still.row, authored_at) == row;
    let last = held.get_mut().pop_if(is_same);
    if held.get().is_empty() {
        held.remove();
    }
    last.map_or(authored_at, |last| last.still.from)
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
    ended: BTreeMap::new(),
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

    /// ★ A STATEMENT ENDS A ROW AT ITS OWN TICK. PREDICTED: PASSES; it FAILS where a held level reads the newest
    /// statement alone, whatever its tick. (★ CORRECTED by F8-15e: a child that the statement names for the first time
    /// stood there before too. The older text let it stand from the statement on, and a star system blinked: M25.)
    #[test]
    fn a_still_child_stands_from_its_statement_to_the_one_that_ends_it() {
        let everybody = InRange::default();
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
        assert_eq!(who(&still, 119), [(1, 10.0), (2, 20.0), (3, 30.0)]);
        assert_eq!(who(&still, 120), [(1, 10.0), (2, 20.0)]);
        // At tick 125 the first one stands elsewhere, and the third one is parked again, elsewhere.
        let third = [parked(1, 11.0), parked(2, 20.0), parked(3, 33.0)];
        still.hear(third.to_vec(), UniverseTick(125), &everybody);
        assert_eq!(who(&still, 119), [(1, 10.0), (2, 20.0), (3, 30.0)]);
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
        assert_eq!(who(&still, 119), [(1, 10.0), (2, 20.0)]);
        assert_eq!(who(&still, 124), [(1, 10.0), (2, 20.0)]);
        still.trim(UniverseTick(130));
        assert_eq!((who(&still, 129), still.frame()), (vec![], None));
    }

    /// ★ G-STILL-FIRST-HEARD (F8-15e, a review's finding; written before its run): a child that never moves stood there
    /// before the window heard of it.
    ///
    /// 1. The window heard of nobody at tick 130, and of the fifth planet at tick 140: it stands at each tick.
    /// 2. The second planet goes out of the list at tick 150 and comes back at tick 160, at the same place: it stood there
    ///    all the time, and once at each tick.
    /// 3. Where it comes back elsewhere, it stands there from the statement on, and before that where it stood.
    /// 4. Of a planet that stood at two places and went, the last place counts.
    ///
    /// PREDICTED on the text before: FAILS at 1.
    ///
    /// **Example.** A player far out in the dark holds the galaxy's window open, and System 7 is too far to be named in
    /// it. A pilot of the same gateway flies out of System 7 at tick 160, and the galaxy names System 7 at tick 166. The
    /// pilot's picture of tick 160 shows System 7 where it stands.
    #[test]
    fn g_still_first_heard_a_child_that_never_moves_stood_there_before_the_word_of_it() {
        let everybody = InRange::default();
        let mut still = StillChildren::default();
        let say = |still: &mut StillChildren, at: u64, rows: &[RealmSnap]| {
            still.hear(rows.to_vec(), UniverseTick(at), &everybody);
        };
        // 1.
        say(&mut still, 130, &[]);
        say(&mut still, 140, &[parked(5, 50.0)]);
        assert_eq!([120, 139, 140].map(|at| who(&still, at).len()), [1; 3]);
        // 2.
        let (second, elsewhere) = (parked(2, 20.0), parked(2, 22.0));
        say(&mut still, 145, &[second, parked(5, 50.0)]);
        say(&mut still, 150, &[parked(5, 50.0)]);
        assert_eq!([149, 150].map(|at| who(&still, at).len()), [2, 1]);
        say(&mut still, 160, &[second, parked(5, 50.0)]);
        let both = vec![(2, 20.0), (5, 50.0)];
        let read = [130, 155, 160].map(|at| who(&still, at));
        assert_eq!(read, [both.clone(), both.clone(), both.clone()]);
        // 3.
        say(&mut still, 170, &[parked(5, 50.0)]);
        say(&mut still, 180, &[elsewhere, parked(5, 50.0)]);
        let fifth = vec![(5, 50.0)];
        let there = vec![(2, 22.0), (5, 50.0)];
        let read = [169, 175, 180].map(|at| who(&still, at));
        assert_eq!(read, [both.clone(), fifth, there.clone()]);
        // 4.
        say(&mut still, 190, &[parked(5, 50.0)]);
        say(&mut still, 200, &[elsewhere, parked(5, 50.0)]);
        let read = [169, 185, 195, 200].map(|at| who(&still, at));
        assert_eq!(read, [both, there.clone(), there.clone(), there]);
    }

    /// ★ G-STILL-LEAVES (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; written before its run): who stood
    /// still here and is named no more has a last word, of the tick before the statement that ended it. Not before that
    /// statement's tick, in range or not, and for as long as a level of the time before can be asked for. One who stands
    /// elsewhere now has the word of the old place. One who comes back to the same place did not leave.
    ///
    /// **Example.** A ship that is parked in System 7 flies off at tick 120, and System 7's level of that tick is late. The
    /// ship stands where it was parked until the level comes.
    #[test]
    fn g_still_leaves_one_who_is_named_no_more_has_a_last_word() {
        let nobody_in_range = {
            let mut range = InRange::default();
            range.hear(&[], &[]);
            range
        };
        for range in [InRange::default(), nobody_in_range] {
            let mut still = StillChildren::default();
            let left = |still: &StillChildren, until: u64| -> Vec<(RealmId, u64, f64)> {
                let left = still.left_until(UniverseTick(until));
                let left = left.map(|gone| {
                    let pose = &gone.last.pose;
                    assert_eq!((pose.universe_tick, gone.before), (gone.at, [None; 2]));
                    assert_eq!(gone.out.0, gone.at.0 + 1, "the statement that ended it");
                    let at_m = pose.pos.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
                    (gone.last.realm, gone.at.0, at_m.x)
                });
                left.collect()
            };
            let all = [parked(1, 10.0), parked(2, 20.0), parked(3, 30.0)];
            still.hear(all.to_vec(), UniverseTick(100), &range);
            assert_eq!(left(&still, 500), []);
            // The first planet stands elsewhere from tick 120 on, and the third one is named no more.
            still.hear(
                vec![parked(1, 11.0), parked(2, 20.0)],
                UniverseTick(120),
                &range,
            );
            assert_eq!(left(&still, 119), []);
            let (first, third) = (RealmId::Planet(1), RealmId::Planet(3));
            assert_eq!(left(&still, 120), [(first, 119, 10.0), (third, 119, 30.0)]);
            // The third one is back where it stood.
            still.hear(
                [&[parked(1, 11.0)], &all[1..]].concat(),
                UniverseTick(130),
                &range,
            );
            assert_eq!(left(&still, 130), [(first, 119, 10.0)]);
            still.trim(UniverseTick(119));
            assert_eq!(left(&still, 130).len(), 1);
            still.trim(UniverseTick(120));
            assert_eq!(left(&still, 130), []);
        }
    }

    /// The list acts at once, on the rows that stand and on the rows that are ended.
    #[test]
    fn a_child_that_the_list_leaves_out_stands_at_no_tick() {
        let named = |planets: &[u64]| -> InRange {
            let planets: Vec<RealmId> = planets.iter().copied().map(RealmId::Planet).collect();
            let mut range = InRange::default();
            range.hear(&planets, &[]);
            range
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
        assert_eq!((who(&still, 109), who(&still, 110)), (vec![], vec![]));
        still.judge(&InRange::default());
        assert_eq!(who(&still, 109), [(1, 10.0), (2, 20.0), (4, 40.0)]);
    }
}
