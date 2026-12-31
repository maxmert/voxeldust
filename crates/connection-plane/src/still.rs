//! ★ THE CHILDREN THAT DO NOT MOVE (S10; kept apart by the physics track's F8-15c, ruling PH83; the step 1 plan's
//! §3.120 item 3 (e)).
//!
//! An author states its moving children at each tick, and the still ones once, on the reliable lane. This module keeps
//! the still children of one window, each one once, and says which of them stand at a tick.
//!
//! - ★ THE LIST COMES WHOLE ONCE, AND THEN WHAT CHANGES IN IT (F8-17b, stage S4t; the step 1 plan's §3.128): who stands
//!   still since now or elsewhere, by a row, and who stands still no more, by a name. Each word acts at once. A word of names
//!   that names nobody says that the whole list comes now, and rows that name nobody say that this was all: whoever was not
//!   named between the two stands there no more. The gateway says the number of the list twice a second ([`ListDigest`]), and
//!   an author that told another list says the whole again.
//! - ★ A ROW STANDS UP TO THE TICK OF THE STATEMENT THAT ENDS IT. A picture is composed at the newest tick that each
//!   window of its chain holds, so it can stand some ticks behind the newest word of one of them. A child that flies off
//!   since is a mover in the newer levels, and in the older ones it still stands where it was parked.
//! - ★ AND UNTIL THE LEVEL OF THAT TICK SPEAKS (F8-17b, stage S5; the step 1 plan's §3.128; FOUND by a story whose line is cut; [`AsOf`]). That a child stands
//!   there no more is half of what the author says. Where it is now says the author's level of that tick, which comes on another lane.
//! - ★ AND THE OTHER WAY ROUND (the same stage, ruling PH86; FOUND by an outside reader; [`StillChildren::hears_a_level`]): a level that has the child in flight ends the row that
//!   is older, also where the statement that says so is not here yet.
//! - ★ ONE THAT COMES TO REST DOES NOT LEAVE (the same stage; FOUND by two random stories with a cut line; [`StillChildren::stood_at`]): the levels name it no more because it is a row here.
//! - ★ A CHILD THAT A STATEMENT NAMES FOR THE FIRST TIME STOOD THERE BEFORE TOO (F8-15e, a review's finding): it does not
//!   move, and nothing else is known of it. So it stands at each tick that the window holds. Only where the window knew
//!   the child at another place does the row stand from its statement on. (A level that states a child as a mover wins,
//!   [`crate::window::Roster`].)
//! - ★ ONE THAT THE LEVELS KNEW AS ONE THAT MOVES STANDS THERE FROM ITS STATEMENT ON (F8-17b, stage S6; found by reading). **Example.** A player's own computer hangs since
//!   tick 90, so the player's picture stands on that tick. A freighter flies into System 7 with tick 100 and comes to rest with tick 121. Before, it stood at its berth in the picture of tick
//!   90, before it had come there.
//! - A child that the looker's list of the realms in range does not name stands nowhere, at each tick that the window holds
//!   ([`crate::in_range::InRange`]). ★ The list is asked where the children are read (F8-17b, rule (n)): the realm says its still children once to
//!   all, and each looker has a list of its own.
//!
//! **Example.** A hull parked on the third planet flies off at tick 120. The planet's statement of tick 120 says that it
//! stands there no more, and the planet's frame of tick 120 states it as a mover. The frame of the galaxy is late, so the gateway
//! composes tick 118, and the hull stands in that picture where it was parked.
//!
//! **Example.** The planet's line is cut from tick 119 on, and it is back at tick 126. The statement of tick 120 is here then, and the planet's first frame comes
//! three ticks later. For these three ticks the hull stands where it was parked. Before, it was in no picture of them.
//!
//! **Example.** A player far out in the dark holds the galaxy's window open, and System 7 is too far to be named in it. A
//! pilot of the same gateway flies out of System 7, and the galaxy names System 7 at tick 166. The pilot's new picture
//! stands at the tick of the old one, 160, and System 7 is in it.
//!
//! - ★ A CHILD THAT THE NEWEST STATEMENT NAMES NO MORE has a last word here ([`StillChildren::left_until`], F8-16a): it can
//!   be a mover in a level that is late, or it can be with another realm whose computer is late.
//!
//! Owns: the still rows with their ticks, and the number of their list. Does NOT own: the list of who is in range, the levels and the movers in
//! them ([`crate::window::WindowIngest`]) and the roster that joins the two ([`crate::window::Roster`]).

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use vd_core::glam::DVec3;
use vd_core::ids::UniverseTick;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::RealmSnap;
use vd_wire::held::{ListDigest, ListEntry};

use crate::in_range::InRange;
use crate::joined::{Listed, first_behind, places_in_both};
use crate::words::{Leaver, Whom, WindowLevel, row_in};

/// ★ WHEN A PICTURE ASKS WHO STANDS STILL (F8-17b, stage S5, ruling PH83; the step 1 plan's §3.128): in its own tick `at`, and as of the tick `level` of the level that
/// speaks for it, which is an older one where the author's computer is late ([`crate::window::View::level_for`]). Up to the older of the two a statement ends a row. A new row needs no
/// level: it says the whole.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AsOf {
    pub at: UniverseTick,
    pub level: UniverseTick,
}

impl AsOf {
    /// In the tick `at`, by the level of that tick.
    pub(crate) fn tick(at: UniverseTick) -> AsOf {
        AsOf { at, level: at }
    }
}

/// A still child's row, as an entry of the list, with the first tick that it stands for, and the tick of the newest statement that has it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Still {
    row: RealmSnap,
    entry: ListEntry,
    from: UniverseTick,
    said: UniverseTick,
}

/// A row that a later statement or level ended, with the first tick that it stands for no more.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ended {
    still: Still,
    until: UniverseTick,
}

/// The still children of one window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StillChildren {
    /// Who stands still now by the author's list: each child once, in the order of the realms.
    rows: Vec<Still>,
    digest: ListDigest,
    /// ★ Who of them flies by a level that is newer than the row, with the newest such level ([`StillChildren::hears_a_level`]). In the steady state nobody.
    flew: BTreeMap<RealmId, UniverseTick>,
    /// The rows that later statements or levels ended and that a held level can still ask for, for each child in their
    /// order: a handful.
    ended: BTreeMap<RealmId, Vec<Ended>>,
    /// Who stands still no more from the tick of the next rows on.
    going: BTreeSet<RealmId>,
    /// While the whole list comes: whom of the list no word named yet.
    unsaid: BTreeSet<RealmId>,
    /// Whether a whole list came to its end.
    is_whole: bool,
}

impl StillChildren {
    /// Hear who stands still no more. The word carries no tick, so each of them goes with the rows that come next
    /// ([`StillChildren::hear`]). A word that names nobody says that the whole list comes now.
    pub fn hear_gone(&mut self, gone: &[RealmId]) {
        if gone.is_empty() {
            self.going.clear();
            self.unsaid = self.rows.iter().map(|still| still.row.realm).collect();
        }
        self.going.extend(gone);
    }

    /// Hear who stands still since the tick `authored_at`, or elsewhere; and whoever was named to go before it, goes at that
    /// tick. ★ With no rows and nobody to go it is THE END OF A WHOLE LIST, and whoever that list did not name goes. Whether it was.
    ///
    /// An author that names a realm twice in one word is heard once, with the row that it stated first. `last` says what the levels know last of a realm that moved in them
    /// ([`crate::words::Words::last_word_of`]).
    pub fn hear(
        &mut self,
        mut rows: Vec<RealmSnap>,
        authored_at: UniverseTick,
        last: &dyn Fn(RealmId) -> Option<(UniverseTick, RealmSnap)>,
    ) -> bool {
        let mut gone = std::mem::take(&mut self.going);
        let is_the_end = rows.is_empty() & gone.is_empty();
        if is_the_end {
            self.is_whole = true;
            gone = std::mem::take(&mut self.unsaid);
        }
        let went = gone.iter().filter_map(|realm| place_of(&self.rows, *realm));
        let went: Vec<Still> = went.map(|i| self.rows[i]).collect();
        if !went.is_empty() {
            self.rows.retain(|still| !gone.contains(&still.row.realm));
        }
        went.into_iter()
            .for_each(|still| self.end(still, authored_at));
        rows.sort_by_key(|row| row.realm);
        rows.dedup_by_key(|row| row.realm);
        let (said, mut joins, mut flew) = (authored_at, Vec::new(), Vec::new());
        for row in rows {
            self.unsaid.remove(&row.realm);
            let entry = ListEntry::row(&row);
            let last = last(row.realm);
            // (The word of its landing can come behind the level in which it flies on.)
            let flies = last.filter(|(at, last)| (*at > said) & flies(last));
            flew.extend(flies.map(|(at, _)| (row.realm, at)));
            match place_of(&self.rows, row.realm) {
                Some(i) if self.rows[i].entry == entry => {
                    self.rows[i].said = said;
                    self.stands_again(i, said);
                    continue;
                }
                Some(i) => {
                    let still = Still {
                        row,
                        entry,
                        from: said,
                        said,
                    };
                    let stood = std::mem::replace(&mut self.rows[i], still);
                    self.end(stood, said);
                }
                None => {
                    let never = last.map_or(UniverseTick(0), |_| said);
                    let from = stood_since(&mut self.ended, row.realm, entry, [never, said]);
                    joins.push(Still {
                        row,
                        entry,
                        from,
                        said,
                    });
                }
            }
            self.digest.comes(entry);
        }
        if !joins.is_empty() {
            self.rows.append(&mut joins);
            self.rows.sort_by_key(|still| still.row.realm);
        }
        for (realm, at) in flew {
            let still = place_of(&self.rows, realm).map(|i| self.rows[i]);
            still
                .into_iter()
                .for_each(|still| self.flies_off(still, at));
        }
        is_the_end
    }

    /// `still` stands there no more from the tick `until` on, by a statement. (Where a level said so before, the older one of the two ticks counts.)
    fn end(&mut self, still: Still, until: UniverseTick) {
        self.digest.goes(still.entry);
        let rows = self.ended.entry(still.row.realm).or_default();
        if self.flew.remove(&still.row.realm).is_some() {
            ends_by(rows, until);
        } else {
            rows.push(Ended { still, until });
        }
    }

    /// ★ A LEVEL THAT HAS A CHILD IN FLIGHT ENDS THE ROW THAT IS OLDER (F8-17b, stage S5, ruling PH86; the step 1 plan's §3.128; FOUND by an outside reader): from the level's
    /// tick on the child stands there no more, though the author's list has it still. The statement that takes it out comes on another lane, and in the meantime the child can have
    /// left the author's levels too, because it left the realm. And a level that has it at rest again lets its row stand from that tick on: it landed where it took off, or the
    /// word of the new place is on its way, and meanwhile the levels name it.
    ///
    /// ★ No longer than the levels are remembered ([`StillChildren::trim`]): the author says by the number of the list twice a second whether the list is right.
    ///
    /// **Example.** A ship is parked beside the edge of a star system. It takes off with tick 319, and with tick 320 it is over the edge. System 7's levels of the two ticks are
    /// here, and System 7's word that the ship rests no more comes three ticks later. Before, the ship flew in the picture of tick 319, stood at its berth in the one of tick
    /// 320, and was in none of tick 321.
    pub(crate) fn hears_a_level(&mut self, level: &WindowLevel) {
        let rests = |i: usize| self.rows[i].row.realm;
        let named = |i: usize| level.rows[i].realm;
        let (rests, named) = (
            Listed {
                count: self.rows.len(),
                at: &rests,
            },
            Listed {
                count: level.rows.len(),
                at: &named,
            },
        );
        for i in places_in_both(rests, named) {
            let still = self.rows[i];
            let is_in_flight = row_in(&level.rows, still.row.realm).is_some_and(flies);
            if !is_in_flight {
                self.stands_again(i, level.at);
            } else if still.said < level.at {
                self.flies_off(still, level.at);
            }
        }
    }

    /// The level of the tick `at`, which is newer than the row, has the child of `still` in flight.
    fn flies_off(&mut self, still: Still, at: UniverseTick) {
        let rows = self.ended.entry(still.row.realm).or_default();
        match self.flew.entry(still.row.realm) {
            Entry::Vacant(newest) => {
                newest.insert(at);
                rows.push(Ended { still, until: at });
            }
            Entry::Occupied(mut newest) => {
                newest.insert(at.max(*newest.get()));
                // (A level can come behind a newer one.)
                ends_by(rows, at);
            }
        }
    }

    /// The child of the row at `i` stands there in the tick `at`: again from then on, where the levels had it in flight before.
    fn stands_again(&mut self, i: usize, at: UniverseTick) {
        let realm = self.rows[i].row.realm;
        let flew = self.flew.get(&realm);
        if flew.is_some_and(|flew| *flew < at) {
            self.flew.remove(&realm);
            self.rows[i].from = at;
        }
    }

    /// No level older than `oldest` is held any more: let go of each ended row that only such a level could ask for. ★ And a child that no newer level has in flight stands where
    /// the author's list has it.
    pub fn trim(&mut self, oldest: UniverseTick) {
        self.flew.retain(|_, newest| *newest > oldest);
        self.ended.retain(|_, rows| {
            rows.retain(|ended| ended.until > oldest);
            !rows.is_empty()
        });
    }

    /// Each child of the list that stands at the tick `at` and that `range` lets in, in the order of the realms, stamped at the
    /// tick. ★ A child that the list no longer names is NOT folded (2026-09-04, the eighth flight): the roster is send-on-change and lags the list by a
    /// beat, so a child that just left the range kept riding every level.
    pub(crate) fn standing<'a>(
        &'a self,
        at: UniverseTick,
        range: &'a InRange,
    ) -> impl Iterator<Item = RealmSnap> + 'a {
        let named = in_range(&self.rows, range);
        let standing = named.filter(move |still| self.is_there(still, at));
        standing.map(move |still| stamped_at(&still.row, at))
    }

    /// Each child that stood there as `of` asks by a statement that a later one ended, where `range` lets it in, stamped at the tick. Of the places of one child the last one
    /// counts, and none where it stands now.
    pub(crate) fn stood<'a>(
        &'a self,
        of: AsOf,
        range: &'a InRange,
    ) -> impl Iterator<Item = RealmSnap> + 'a {
        let all = range.is_open().then(|| self.ended.values());
        let named = range.realms().filter_map(|realm| self.ended.get(&realm));
        let ended = all.into_iter().flatten().chain(named);
        let then = ended.filter_map(move |rows| rows.iter().rfind(|ended| ended.stood(of)));
        let then = then.filter(move |ended| self.stands(ended.realm(), of.at).is_none());
        then.map(move |ended| stamped_at(&ended.still.row, of.at))
    }

    /// ★ WHO STOOD STILL HERE AND IS NOT NAMED ANY MORE by the statements up to the tick `until` (F8-16a, rule 17), of those that `whom` names: each one
    /// with its row of the tick before the statement that ended it. In range or not: the list lets go of a child that left in
    /// the same tick as its author does.
    ///
    /// **Example.** A ship that is parked in System 7 flies off at tick 120. The statement that names it no more comes in
    /// time, and System 7's level of that tick is two ticks late. For these two ticks the ship stands where it was parked.
    /// Before, it was out of the picture until the level came.
    pub(crate) fn left_until<'a>(
        &'a self,
        until: UniverseTick,
        whom: Whom<'a>,
    ) -> impl Iterator<Item = Leaver> + 'a {
        let (all, these) = match whom {
            Whom::Each => (Some(self.ended.values()), &[][..]),
            Whom::These(these) => (None, these),
        };
        let named = these.iter().filter_map(|realm| self.ended.get(realm));
        let ended = all.into_iter().flatten().chain(named).flatten();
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

    /// The row of `realm` as `of` asks, in range or not.
    pub(crate) fn row_of(&self, realm: RealmId, of: AsOf) -> Option<RealmSnap> {
        let then = || {
            let rows = self.ended.get(&realm)?;
            rows.iter().rfind(|ended| ended.stood(of))
        };
        let row = self.stands(realm, of.at);
        let row = row.or_else(|| then().map(|ended| &ended.still));
        row.map(|still| stamped_at(&still.row, of.at))
    }

    /// Whether `realm` stood still there at the tick `at`, in range or not.
    pub(crate) fn stood_at(&self, realm: RealmId, at: UniverseTick) -> bool {
        self.row_of(realm, AsOf::tick(at)).is_some()
    }

    /// `realm` as it stands now, where it stood there at the tick `at` too.
    fn stands(&self, realm: RealmId, at: UniverseTick) -> Option<&Still> {
        let now = place_of(&self.rows, realm).map(|i| &self.rows[i]);
        now.filter(|still| self.is_there(still, at))
    }

    /// Whether the child of `still`, a row of the list, stands there in the tick `at` and now.
    fn is_there(&self, still: &Still, at: UniverseTick) -> bool {
        (still.from <= at) & self.rests(still)
    }

    /// Whether no level that is newer than `still`, a row of the list, has the child in flight.
    fn rests(&self, still: &Still) -> bool {
        !self.flew.contains_key(&still.row.realm)
    }

    /// The tick of the statement that named `realm` no more when it left last, or named it elsewhere, up to the tick `until`, as far as these rows know it still.
    pub(crate) fn last_out(&self, realm: RealmId, until: UniverseTick) -> Option<UniverseTick> {
        self.outs(realm, UniverseTick(0), until).next_back()
    }

    /// Each such tick from `since` up to `until`, the oldest one first.
    pub(crate) fn outs(
        &self,
        realm: RealmId,
        since: UniverseTick,
        until: UniverseTick,
    ) -> impl DoubleEndedIterator<Item = UniverseTick> + '_ {
        let ended = self.ended.get(&realm).into_iter().flatten();
        let outs = ended.map(|ended| ended.until);
        outs.filter(move |out| (since <= *out) & (*out <= until))
    }

    /// The same of the last time of all.
    fn ended_last(&self, realm: RealmId) -> Option<UniverseTick> {
        self.last_out(realm, UniverseTick(u64::MAX))
    }

    /// The author's own frame, as any of its rows states it.
    pub(crate) fn frame(&self) -> Option<FrameRef> {
        let ended = self.ended.values().flatten().map(|ended| &ended.still);
        let mut all = self.rows.iter().chain(ended);
        all.next().map(|still| still.row.pose.frame)
    }

    /// Whether the author has `realm` as one that stands still, in range or not, where `newest` is its newest level: it stands there now, or a statement of a later tick than
    /// that level ended its row, so nobody says yet where it is ([`AsOf`]).
    #[must_use]
    pub fn names(&self, realm: RealmId, newest: Option<UniverseTick>) -> bool {
        let stands = place_of(&self.rows, realm).is_some_and(|i| self.rests(&self.rows[i]));
        stands || self.ended_last(realm) > newest
    }

    /// Each realm of which that holds. One that stands elsewhere since then comes twice.
    pub fn named(&self, newest: Option<UniverseTick>) -> impl Iterator<Item = RealmId> + '_ {
        let ended = self.ended.keys().copied();
        let waits = ended.filter(move |realm| self.ended_last(*realm) > newest);
        self.realms().chain(waits)
    }

    /// Each realm that stands still now.
    pub fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        let rests = self.rows.iter().filter(|still| self.rests(still));
        rests.map(|still| still.row.realm)
    }

    /// The number of the list, as the gateway says it to the author. None before a whole list came: nothing held is not the
    /// same as a list of nobody.
    #[must_use]
    pub fn digest(&self) -> Option<ListDigest> {
        self.is_whole.then_some(self.digest)
    }
}

#[cfg(test)]
impl StillChildren {
    /// The whole list in its three words.
    pub(crate) fn hear_whole(&mut self, rows: Vec<RealmSnap>, authored_at: UniverseTick) {
        self.hear_gone(&[]);
        let is_the_end = rows.is_empty() || !self.says(rows, authored_at);
        assert!(is_the_end & self.says(Vec::new(), authored_at));
    }

    /// A word about children that never moved.
    fn says(&mut self, rows: Vec<RealmSnap>, authored_at: UniverseTick) -> bool {
        self.hear(rows, authored_at, &|_| None)
    }
}

impl Ended {
    fn stood(&self, of: AsOf) -> bool {
        (self.still.from <= of.at) & (of.at.min(of.level) < self.until)
    }

    fn realm(&self) -> RealmId {
        self.still.row.realm
    }
}

/// Whether a child flies by the row `said` of a level. (One that rests has no speed at all: rest by law, ruling PH-Q3.)
fn flies(said: &RealmSnap) -> bool {
    said.pose.vel != DVec3::ZERO
}

/// The last one of `rows` ended with the tick `at` at the latest.
fn ends_by(rows: &mut [Ended], at: UniverseTick) {
    let last = rows.last_mut().into_iter();
    last.for_each(|last| last.until = last.until.min(at));
}

/// ★ THE STILL CHILDREN THAT A LOOKER HAS IN RANGE: those of `rows` that the list names, or all of them before a list came. One step through the
/// two lists, which both stand in the order of the realms.
fn in_range<'a>(rows: &'a [Still], range: &'a InRange) -> impl Iterator<Item = &'a Still> + 'a {
    let all = if range.is_open() { rows } else { &[] };
    let mut rest = rows;
    let named = range.realms().filter_map(move |realm| {
        rest = from_realm(rest, realm);
        rest.first().filter(|still| still.row.realm == realm)
    });
    all.iter().chain(named)
}

/// What stands of `rows` from `realm` on: they stand in the order of the realms ([`first_behind`]). So a list of a few names jumps over thousands of children, and a list of all
/// of them goes from one to the next.
fn from_realm(rows: &[Still], realm: RealmId) -> &[Still] {
    let is_before = |i: usize| rows[i].row.realm < realm;
    &rows[first_behind(rows.len(), &is_before)..]
}

/// The first tick that the entry of `realm` stands for, where a statement of the tick `authored_at` names a child that did not stand still
/// before it. `ended` holds the rows that later statements ended.
///
/// - No row is held of the child: it stands there from the tick `never` on, the first one of all or, where it moved before, the one of the statement.
/// - It stood there when a statement ended its row: it stood there all the time, and that row is taken up again.
/// - It stood elsewhere last: it stands there from the statement on.
fn stood_since(
    ended: &mut BTreeMap<RealmId, Vec<Ended>>,
    realm: RealmId,
    entry: ListEntry,
    [never, authored_at]: [UniverseTick; 2],
) -> UniverseTick {
    let Entry::Occupied(mut held) = ended.entry(realm) else {
        return never;
    };
    let last = held.get_mut().pop_if(|last| last.still.entry == entry);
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
    digest: ListDigest::NOBODY,
    flew: BTreeMap::new(),
    ended: BTreeMap::new(),
    going: BTreeSet::new(),
    unsaid: BTreeSet::new(),
    is_whole: false,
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

    /// Who stands at `at`, and where, in metres, where everybody is in range.
    fn who(still: &StillChildren, at: u64) -> Vec<(u64, f64)> {
        who_in(still, at, &InRange::default())
    }

    /// The same of those that `range` lets in: read through the lists and through each question about one realm.
    fn who_in(still: &StillChildren, at: u64, range: &InRange) -> Vec<(u64, f64)> {
        let at = UniverseTick(at);
        let of = AsOf::tick(at);
        let all = still.standing(at, range).chain(still.stood(of, range));
        let all: Vec<RealmSnap> = all.collect();
        let stands = (0..10).filter_map(|planet| {
            let realm = RealmId::Planet(planet);
            let row = still.row_of(realm, of).filter(|_| range.lets_in(realm));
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
        let mut still = StillChildren::default();
        assert_eq!((still.digest(), still.frame()), (None, None));
        still.hear_whole(vec![parked(3, 30.0), parked(1, 10.0)], UniverseTick(100));
        assert_eq!(still.frame(), Some(SYSTEM));
        // The first statement speaks for the ticks before it too.
        assert_eq!(who(&still, 90), [(1, 10.0), (3, 30.0)]);
        // At tick 120 the third planet's row goes, the second one comes and the first one stays.
        still.hear_whole(vec![parked(1, 10.0), parked(2, 20.0)], UniverseTick(120));
        assert_eq!(who(&still, 119), [(1, 10.0), (2, 20.0), (3, 30.0)]);
        assert_eq!(who(&still, 120), [(1, 10.0), (2, 20.0)]);
        // At tick 125 the first one stands elsewhere, and the third one is parked again, elsewhere.
        let third = [parked(1, 11.0), parked(2, 20.0), parked(3, 33.0)];
        still.hear_whole(third.to_vec(), UniverseTick(125));
        assert_eq!(who(&still, 119), [(1, 10.0), (2, 20.0), (3, 30.0)]);
        assert_eq!(who(&still, 124), [(1, 10.0), (2, 20.0)]);
        assert_eq!(who(&still, 125), [(1, 11.0), (2, 20.0), (3, 33.0)]);
        // A statement of nobody ends each row, and the frame is known as long as a row is held.
        still.hear_whole(Vec::new(), UniverseTick(130));
        let of_nobody = (still.digest(), still.realms().count());
        assert_eq!(of_nobody, (Some(ListDigest::NOBODY), 0));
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
    /// 5. ★ One that the levels knew as one that moves came there: it stands from the statement on, and at no tick before (ADDED with stage S6 of F8-17b; the same at the window: G-REST-STAYS 5).
    ///
    /// PREDICTED on the text before: FAILS at 1.
    ///
    /// **Example.** A player far out in the dark holds the galaxy's window open, and System 7 is too far to be named in
    /// it. A pilot of the same gateway flies out of System 7 at tick 160, and the galaxy names System 7 at tick 166. The
    /// pilot's picture of tick 160 shows System 7 where it stands.
    #[test]
    fn g_still_first_heard_a_child_that_never_moves_stood_there_before_the_word_of_it() {
        let mut still = StillChildren::default();
        let say = |still: &mut StillChildren, at: u64, rows: &[RealmSnap]| {
            still.hear_whole(rows.to_vec(), UniverseTick(at));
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
        assert_eq!(read, [both, there.clone(), there.clone(), there.clone()]);
        // 5.
        let flew = |realm: RealmId| {
            let is_seventh = realm == RealmId::Planet(7);
            is_seventh.then(|| (UniverseTick(209), parked(7, 70.0)))
        };
        let lands = vec![parked(7, 70.0), parked(8, 80.0)];
        assert!(!still.hear(lands, UniverseTick(210), &flew));
        let behind = |own: &[(u64, f64)]| [there.as_slice(), own].concat();
        let read = [209, 210].map(|at| who(&still, at));
        assert_eq!(
            read,
            [behind(&[(8, 80.0)]), behind(&[(7, 70.0), (8, 80.0)])]
        );
    }

    /// ★ G-FLIES-OFF 1 (F8-17b, stage S5, ruling PH86; the step 1 plan's §3.128; FOUND by an outside reader; written with the cure, before its run): THE LEVELS CAN COME BEFORE THE
    /// STATEMENT. The ship 3 is parked at 30 m since tick 100, and it takes off with tick 119. Where it stands in the ticks 118 to 121, whatever comes first:
    /// 1. The level of tick 119 has it in flight, the one of tick 120 names it no more, and the statement of tick 119 comes behind both: it is at its berth up to tick 118. The
    ///    number of the list changes with the statement alone.
    /// 2. The level of tick 119 comes behind the one of tick 120, in which it flies too: the same.
    /// 3. It is at rest there again from the level of tick 125 on, and its author says nothing, because its list did not change: it stands there up to tick 118 and from tick 125 on.
    /// 4. The statement never comes: when no level of tick 120 is remembered any more, it stands where the list has it.
    /// 5. The author says the whole list at tick 130 with the ship in it: it stands there from then on. A level from before that statement which comes late changes nothing.
    /// 6. It landed at 30 m with tick 110 and flew on with tick 119. The statement of tick 110 comes behind the levels: it stands there from tick 110 to tick 118.
    /// 7. The same where it stood elsewhere before.
    /// 8. The author says the whole list at tick 130 while the ship flies, and does not name it: it is out of the list, and it does not stand there again when no level of its flight is
    ///    remembered any more. (ADDED when a control showed that no gate held it.)
    ///
    /// PREDICTED: PASSES at the first run. Each part has its controls.
    ///
    /// **Example.** A ship takes off beside the edge of a star system, and the reliable line is a tenth of a second slower than the other one. Nobody sees it jump back to its
    /// berth.
    #[test]
    fn g_flies_off_1_a_level_that_has_a_child_in_flight_ends_its_older_row() {
        let ship = RealmId::Planet(3);
        let level = |at: u64, flies: Option<bool>| {
            let row = |flies: bool| {
                let mut row = parked(3, 30.0);
                row.pose.vel = DVec3::X * f64::from(u8::from(flies));
                row
            };
            WindowLevel {
                at: UniverseTick(at),
                hop: None,
                rows: [Some(parked(1, 10.0)), flies.map(row)]
                    .into_iter()
                    .flatten()
                    .collect(),
            }
        };
        let parks = || {
            let mut still = StillChildren::default();
            still.hear_whole(vec![parked(3, 30.0), parked(4, 40.0)], UniverseTick(100));
            still
        };
        let berth = |still: &StillChildren, ticks: &[u64]| -> Vec<bool> {
            let there = |at: &u64| who(still, *at).contains(&(3, 30.0));
            ticks.iter().map(there).collect()
        };
        let number = |rows: &[RealmSnap]| Some(rows.iter().map(ListEntry::row).collect());
        let (both, one) = (
            number(&[parked(3, 30.0), parked(4, 40.0)]),
            number(&[parked(4, 40.0)]),
        );
        let is_named = |still: &StillChildren| {
            let newest = Some(UniverseTick(120));
            (still.names(ship, newest), still.realms().count())
        };
        // 1.
        let mut still = parks();
        still.hears_a_level(&level(118, None));
        assert_eq!(
            (berth(&still, &[121]), is_named(&still)),
            (vec![true], (true, 2))
        );
        still.hears_a_level(&level(119, Some(true)));
        still.hears_a_level(&level(120, None));
        let gone = |still: &StillChildren| {
            let left = still.left_until(UniverseTick(200), Whom::Each);
            let left: Vec<(RealmId, u64, u64)> = left
                .map(|gone| (gone.last.realm, gone.at.0, gone.out.0))
                .collect();
            (berth(still, &[99, 118, 119, 120]), left, is_named(still))
        };
        let wanted = (
            vec![true, true, false, false],
            vec![(ship, 118, 119)],
            (false, 1),
        );
        assert_eq!((gone(&still), still.digest()), (wanted.clone(), both));
        still.hear_gone(&[ship]);
        assert!(!still.says(vec![], UniverseTick(119)));
        assert_eq!((gone(&still), still.digest()), (wanted.clone(), one));
        assert!(still.flew.is_empty());
        // 2.
        let mut still = parks();
        still.hears_a_level(&level(120, Some(true)));
        assert_eq!(berth(&still, &[119, 120]), [true, false]);
        still.hears_a_level(&level(119, Some(true)));
        assert_eq!(gone(&still), wanted);
        // (The statement can be of an older tick than each level that is here.)
        still.hear_gone(&[ship]);
        assert!(!still.says(vec![], UniverseTick(117)));
        assert_eq!(berth(&still, &[116, 117]), [true, false]);
        // 3.
        let mut still = parks();
        still.hears_a_level(&level(119, Some(true)));
        still.hears_a_level(&level(118, Some(false)));
        assert_eq!(berth(&still, &[118, 119, 120]), [true, false, false]);
        still.hears_a_level(&level(125, Some(false)));
        let there = berth(&still, &[118, 119, 124, 125, 200]);
        assert_eq!(there, [true, false, false, true, true]);
        assert_eq!((still.digest(), is_named(&still)), (both, (true, 2)));
        // 4.
        let mut still = parks();
        still.hears_a_level(&level(119, Some(true)));
        still.hears_a_level(&level(120, Some(true)));
        still.trim(UniverseTick(119));
        assert_eq!(berth(&still, &[200]), [false]);
        still.hears_a_level(&level(120, Some(true)));
        assert_eq!(
            berth(&still, &[200]),
            [false],
            "the old row went with its last level"
        );
        still.trim(UniverseTick(120));
        assert_eq!((berth(&still, &[200]), still.digest()), (vec![true], both));
        // 5.
        let mut still = parks();
        still.hears_a_level(&level(119, Some(true)));
        still.hear_whole(vec![parked(3, 30.0), parked(4, 40.0)], UniverseTick(130));
        assert_eq!(
            berth(&still, &[118, 119, 129, 130]),
            [true, false, false, true]
        );
        still.hears_a_level(&level(120, Some(true)));
        assert_eq!(berth(&still, &[129, 130, 131]), [false, true, true]);
        // 6. and 7.
        let flew = |realm: RealmId| {
            let is_ship = realm == ship;
            is_ship.then(|| (UniverseTick(119), level(119, Some(true)).rows[1]))
        };
        for stood in [vec![], vec![parked(3, 33.0)]] {
            let mut still = StillChildren::default();
            still.hear_whole(stood, UniverseTick(100));
            assert!(!still.hear(vec![parked(3, 30.0)], UniverseTick(110), &flew));
            let there = berth(&still, &[109, 110, 118, 119, 120]);
            assert_eq!(there, [false, true, true, false, false]);
            assert_eq!(still.digest(), number(&[parked(3, 30.0)]));
        }
        // 8.
        let mut still = parks();
        still.hears_a_level(&level(119, Some(true)));
        still.hear_whole(vec![parked(4, 40.0)], UniverseTick(130));
        still.trim(UniverseTick(130));
        let there = berth(&still, &[200]);
        assert_eq!((there, still.digest()), (vec![false], one));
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
        let mut still = StillChildren::default();
        let left = |still: &StillChildren, until: u64| -> Vec<(RealmId, u64, f64)> {
            let left = still.left_until(UniverseTick(until), Whom::Each);
            let left = left.map(|gone| {
                let pose = &gone.last.pose;
                assert_eq!((pose.universe_tick, gone.before), (gone.at, [None; 2]));
                assert_eq!(gone.out.0, gone.at.0 + 1, "the statement that ended it");
                let at_m = pose.pos.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
                (gone.last.realm, gone.at.0, at_m.x)
            });
            let left: Vec<(RealmId, u64, f64)> = left.collect();
            // (G-LAST-BY-NAME: of those who are named the same; F8-17b, stage S6.)
            for bits in 0..8_u64 {
                let named = (0..3).filter(|k| (bits >> k) & 1 == 1);
                let named: Vec<RealmId> = named.map(|k| RealmId::Planet(k + 1)).collect();
                let these = still.left_until(UniverseTick(until), Whom::These(&named));
                let these: Vec<RealmId> = these.map(|gone| gone.last.realm).collect();
                let all = left.iter().map(|(realm, ..)| *realm);
                let all: Vec<RealmId> = all.filter(|realm| named.contains(realm)).collect();
                assert_eq!(these, all, "of {named:?} up to tick {until}");
            }
            left
        };
        let out = |still: &StillChildren| {
            let last = |planet| still.last_out(RealmId::Planet(planet), UniverseTick(500));
            [1, 2, 3].map(|planet| last(planet).map(|out| out.0))
        };
        let all = [parked(1, 10.0), parked(2, 20.0), parked(3, 30.0)];
        still.hear_whole(all.to_vec(), UniverseTick(100));
        assert_eq!((left(&still, 500), out(&still)), (vec![], [None; 3]));
        // The first planet stands elsewhere from tick 120 on, and the third one is named no more.
        still.hear_whole(vec![parked(1, 11.0), parked(2, 20.0)], UniverseTick(120));
        assert_eq!(left(&still, 119), []);
        let (first, third) = (RealmId::Planet(1), RealmId::Planet(3));
        assert_eq!(left(&still, 120), [(first, 119, 10.0), (third, 119, 30.0)]);
        assert_eq!(out(&still), [Some(120), None, Some(120)]);
        let before = still.last_out(first, UniverseTick(119));
        assert_eq!(before, None, "nobody left up to that tick");
        // The third one is back where it stood.
        still.hear_whole([&[parked(1, 11.0)], &all[1..]].concat(), UniverseTick(130));
        assert_eq!(left(&still, 130), [(first, 119, 10.0)]);
        assert_eq!(out(&still), [Some(120), None, None]);
        still.trim(UniverseTick(119));
        assert_eq!(left(&still, 130).len(), 1);
        still.trim(UniverseTick(120));
        assert_eq!(left(&still, 130), []);
    }

    /// ★ G-WHOLE, the gateway's half, for the rows (F8-17b, stage S4t; ruling PH83; written before its run): each word acts at once, at its own tick, and the number
    /// of the list is the one of who stands there.
    /// 1. The first list comes in two parts, and nobody holds a list before its end.
    /// 2. A change: the second planet stands elsewhere, the fourth one is new, and the third one stands still no more. Who goes has the tick of the rows.
    /// 3. Who goes alone: rows with nobody in them say the tick. That is not the end of a list.
    /// 4. The word that the first planet went never came. The whole list comes: nobody is out for a moment who is in it, the first planet goes at its end,
    ///    and a change in the middle of it is a change.
    /// 5. The end of a whole list is lost, and so is a word of who goes; the next whole list begins anew.
    /// 6. A word of who goes comes and its rows are lost with a cut. Then the whole list comes in two parts, and the ship that was to go is in the second one:
    ///    it is out in no moment. (ADDED behind the control v82, which no gate saw.)
    ///
    /// **Example.** A ship lands at a port where 10 000 ships are parked. Its row comes alone. Before, the 10 000 rows came again.
    #[test]
    fn g_whole_rows_say_what_changes_and_the_end_of_a_whole_list_takes_out_the_rest() {
        let gone = |planets: &[u64]| -> Vec<RealmId> {
            planets.iter().copied().map(RealmId::Planet).collect()
        };
        let number = |rows: &[RealmSnap]| Some(rows.iter().map(ListEntry::row).collect());
        let mut still = StillChildren::default();
        // 1.
        still.hear_gone(&[]);
        assert!(!still.says(vec![parked(3, 30.0), parked(1, 10.0)], UniverseTick(100)));
        assert!(!still.says(vec![parked(2, 20.0)], UniverseTick(100)));
        assert_eq!(still.digest(), None);
        assert!(still.says(vec![], UniverseTick(100)));
        let first = [parked(1, 10.0), parked(2, 20.0), parked(3, 30.0)];
        assert_eq!(still.digest(), number(&first));
        assert_eq!(who(&still, 100), [(1, 10.0), (2, 20.0), (3, 30.0)]);
        // 2.
        still.hear_gone(&gone(&[3, 7]));
        assert_eq!(who(&still, 500).len(), 3, "the word has no tick yet");
        assert!(!still.says(vec![parked(4, 40.0), parked(2, 22.0)], UniverseTick(120)));
        assert_eq!(
            who(&still, 119),
            [(1, 10.0), (2, 20.0), (3, 30.0), (4, 40.0)]
        );
        assert_eq!(who(&still, 120), [(1, 10.0), (2, 22.0), (4, 40.0)]);
        let second = [parked(1, 10.0), parked(2, 22.0), parked(4, 40.0)];
        assert_eq!(still.digest(), number(&second));
        // 3.
        still.hear_gone(&gone(&[4]));
        assert!(!still.says(vec![], UniverseTick(130)));
        assert_eq!([129, 130].map(|at| who(&still, at).len()), [3, 2]);
        // 4.
        still.hear_gone(&[]);
        assert!(!still.says(vec![parked(2, 22.0), parked(5, 50.0)], UniverseTick(140)));
        assert_eq!(who(&still, 140), [(1, 10.0), (2, 22.0), (5, 50.0)]);
        still.hear_gone(&gone(&[5]));
        assert!(!still.says(vec![], UniverseTick(141)));
        assert!(still.says(vec![], UniverseTick(142)));
        assert_eq!([141, 142].map(|at| who(&still, at).len()), [2, 1]);
        assert_eq!(still.digest(), number(&[parked(2, 22.0)]));
        // 5.
        still.hear_gone(&[]);
        assert!(!still.says(vec![parked(6, 60.0)], UniverseTick(150)));
        still.hear_gone(&gone(&[2]));
        still.hear_gone(&[]);
        assert!(!still.says(vec![parked(2, 22.0)], UniverseTick(160)));
        assert!(still.says(vec![], UniverseTick(160)));
        assert_eq!(who(&still, 160), [(2, 22.0)]);
        assert!(
            still.says(vec![], UniverseTick(161)),
            "an end with no beginning"
        );
        assert_eq!(who(&still, 161), [(2, 22.0)]);
        // 6.
        assert!(!still.says(vec![parked(8, 80.0)], UniverseTick(170)));
        still.hear_gone(&gone(&[8]));
        still.hear_gone(&[]);
        assert!(!still.says(vec![parked(2, 22.0)], UniverseTick(180)));
        assert_eq!(who(&still, 180), [(2, 22.0), (8, 80.0)]);
        assert!(!still.says(vec![parked(8, 80.0)], UniverseTick(180)));
        assert!(still.says(vec![], UniverseTick(180)));
        assert_eq!(who(&still, 180), [(2, 22.0), (8, 80.0)]);
        assert_eq!(still.digest(), number(&[parked(2, 22.0), parked(8, 80.0)]));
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
        still.hear_whole(all.to_vec(), UniverseTick(100));
        let who =
            |still: &StillChildren, at: u64, planets: &[u64]| who_in(still, at, &named(planets));
        assert_eq!(who(&still, 100, &[0, 2, 3, 4, 9]), [(2, 20.0), (4, 40.0)]);
        let named = [1, 3].map(|planet| still.names(RealmId::Planet(planet), None));
        assert_eq!((named, still.realms().count()), ([true, false], 3));
        still.hear_whole(vec![parked(1, 10.0)], UniverseTick(110));
        // (The second planet and the fourth one stand there no more, and a level of tick 109 does not say yet where they are.)
        let named = [109, 110].map(|newest| still.named(Some(UniverseTick(newest))).count());
        let fourth = RealmId::Planet(4);
        let is_named = [109, 110].map(|newest| still.names(fourth, Some(UniverseTick(newest))));
        assert_eq!((named, is_named), ([3, 1], [true, false]));
        assert_eq!(who(&still, 109, &[1, 4]), [(1, 10.0), (4, 40.0)]);
        assert_eq!(who(&still, 109, &[2]), [(2, 20.0)]);
        assert_eq!(who(&still, 110, &[2]), []);
        assert_eq!([109, 110].map(|at| who(&still, at, &[])), [vec![], vec![]]);
        let everybody = who_in(&still, 109, &InRange::default());
        assert_eq!(everybody, [(1, 10.0), (2, 20.0), (4, 40.0)]);
    }

    /// ★ G-STILL-IN-RANGE (F8-17b, rule (n); written before its run): of the children that stand still a looker has the ones that its list names, whatever
    /// the two lists look like: for each choice of the realms 0 to 5 that stand still and each choice of those that the list names, the children that stand
    /// are the ones in both, in the order of the realms, and all of them where no list came. And for a long list of still children and a few names among
    /// them. PREDICTED: PASSES; it FAILS where the search begins one place too far, or stops at the first name that stands nowhere.
    ///
    /// **Example.** 10 000 ships are parked round the home planet, and a pilot has three of them in range.
    #[test]
    fn g_still_in_range_a_looker_has_the_children_that_its_list_names() {
        let hears = |planets: &[u64]| {
            let mut still = StillChildren::default();
            let rows = planets.iter().map(|planet| parked(*planet, 1.0));
            still.hear_whole(rows.collect(), UniverseTick(100));
            still
        };
        let listed = |planets: &[u64]| {
            let mut range = InRange::default();
            let realms = planets.iter().copied().map(RealmId::Planet);
            range.hear(&realms.collect::<Vec<_>>(), &[]);
            range
        };
        let reads = |still: &StillChildren, range: &InRange| -> Vec<RealmId> {
            let standing = still.standing(UniverseTick(100), range);
            standing.map(|row| row.realm).collect()
        };
        let chosen = |bits: u64| -> Vec<u64> { (0..6).filter(|k| (bits >> k) & 1 == 1).collect() };
        for (stands, names) in (0..64).flat_map(|a| (0..64).map(move |b| (a, b))) {
            let still = hears(&chosen(stands));
            let both = chosen(stands & names).into_iter().map(RealmId::Planet);
            assert_eq!(
                reads(&still, &listed(&chosen(names))),
                both.collect::<Vec<_>>(),
                "who stands: {:?}, who is named: {:?}",
                chosen(stands),
                chosen(names)
            );
        }
        let all: Vec<u64> = (0..1_000).map(|k| 2 * k).collect();
        let still = hears(&all);
        let few = [0, 1, 2, 700, 701, 1_996, 1_998, 1_999, 5_000];
        let both = [0, 2, 700, 1_996, 1_998].map(RealmId::Planet);
        assert_eq!(reads(&still, &listed(&few)), both);
        assert_eq!(reads(&still, &InRange::default()).len(), 1_000);
        assert_eq!(reads(&still, &listed(&all)).len(), 1_000);
    }
}
