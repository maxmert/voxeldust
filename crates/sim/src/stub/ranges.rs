//! ★ WHO HAS WHOM IN RANGE (F8-17b, rule (l); ruling PH83; the step 1 plan's §3.128; D-PHYS-1 (qqqqqqqqqq)).
//!
//! A realm looks out for each LOOKER that it holds: a player, a loose thing that moves, a child with somebody inside, and one for the
//! whole outside of the realm. This module keeps, for each of them, the list of the children in its range, and from the changes of
//! these lists alone it counts what others read: which children anybody wants, and which ones the players of one gateway have in
//! range.
//!
//! Before, one map held an entry for each pair of a looker and a child, and at each tick each pair was looked up in it five times:
//! 1 000 pilots in one place cost their star system 742 ms of a tick of 50.
//!
//! # How a look goes
//!
//! Each child has a small number for as long as it is a child of this realm. A looker's list is a row of such numbers. A look writes
//! the list into the marks (one mark for each number), lets the two indexes hand out everybody who can be in range (the ones
//! that move, at their places of this tick, and the ones that stand), and judges each of them on the spot. Who still has their mark
//! at the end was not in range. So a pair costs some nanoseconds, and a child far away costs nothing.
//!
//! # The turns
//!
//! A tick judges as many pairs as its pace allows ([`PAIRS_PER_S`]). Under the pace each looker looks at each tick. Over it the ones who
//! waited longest look first, and a new one waited for ever, so it is the first of all. A looker whose next turn comes some
//! ticks later asks so much farther as the two come nearer in that time, by both speeds. So nobody comes into range unseen. (The ticks are the
//! universe's: a computer that is too slow has some of them in each of its own, and the ships fly on in all of them.)
//!
//! **Example.** 700 pilots meet at one place in System 7: each ship looks at each tick. 2 000 meet there: each ship looks in each
//! eighth tick, and asks 700 m farther where two ships fly at each other with 1 km/s each.

use super::aoi::{AoiObserver, ObserverId};
use super::authored::MovingChildren;
use super::{RealmRegions, StubConfig, a_tick};
use bevy_ecs::prelude::Resource;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::glam::DVec3;
use vd_core::placement::PlacementBook;
use vd_core::pose::{LatticePos, RealmId, Tier};
use vd_core::range_index::{RangeIndex, RangeRow, Rows};
use vd_core::{NodeId, UniverseTick};

/// ★ How many pairs of a looker and a child a realm judges in a second. A pair costs some eight nanoseconds (MEASURED, §3.128), so
/// this is some 8 % of one core at the most. The track's decision under PH30.
///
/// ★ A pair that comes new into a list costs fifty to a hundred times as much, once (FOUND by a reader, MEASURED). **Example.** The computer of System 7 starts again with a thousand pilots in place, all in
/// range of each other. Its first two ticks take 0.46 and 0.35 seconds.
pub const PAIRS_PER_S: usize = 10_000_000;

/// What a look costs beside its pairs, in pairs: its own entries, and the nodes of the two indexes that it opens.
const LOOK_COSTS: usize = 32;

/// No child's number.
const NOBODY: u32 = u32::MAX;

/// A child in a looker's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    child: u32,
    /// For how many ticks it is out of the range now, as far as the looks can say. It goes from the list past the grace of its band.
    out_for: u32,
}

/// One looker's list.
#[derive(Debug, Default)]
struct Range {
    held: Vec<Held>,
    /// The run of its last look (0: this is its first one).
    looked_at: u64,
    /// The gateway of a player.
    gateway: Option<NodeId>,
}

/// What a look reads and writes for each child, by its number.
#[derive(Clone, Copy, Debug)]
struct Hot {
    /// How near the nearest looker of this round is that has it in range, metres.
    near_m: f64,
    /// Its place in the list of the one who looks, from 1 on (0: it is not in it).
    mark: u32,
    /// Its place among the rows of this tick, from 1 on. Where it has one, its row among the children that stand is not true.
    row: u32,
}

const COLD: Hot = Hot {
    near_m: f64::INFINITY,
    mark: 0,
    row: 0,
};

/// The children of the realm by their small numbers.
#[derive(Debug, Default)]
struct Children {
    number_of: BTreeMap<RealmId, u32>,
    free: Vec<u32>,
    name: Vec<RealmId>,
    hot: Vec<Hot>,
    /// Its row among the children that stand, as it is in the index.
    stands: Vec<Option<RangeRow>>,
    /// How many lookers have it in range.
    lookers: Vec<u32>,
    grace: Vec<u32>,
    /// How near the nearest looker of the last whole round was, metres.
    was_near_m: Vec<f64>,
    /// The ones that have a `near_m` of this round, and the ones that have one of the last round.
    asked: Vec<u32>,
    were_asked: Vec<u32>,
}

impl Children {
    /// The number of `child`: the one that it has, or a new one.
    fn number(&mut self, child: RealmId) -> u32 {
        if let Some(number) = self.number_of.get(&child) {
            return *number;
        }
        let number = self.free.pop().unwrap_or_else(|| {
            self.name.push(child);
            self.hot.push(COLD);
            self.stands.push(None);
            self.lookers.push(0);
            self.grace.push(0);
            self.was_near_m.push(f64::INFINITY);
            self.name.len() as u32 - 1
        });
        self.name[number as usize] = child;
        self.number_of.insert(child, number);
        number
    }

    /// The row of the child `number` in this tick: one of `rows`, or the one where it stands. `None` where nobody can have it in range.
    fn row(&self, rows: &[RangeRow], number: u32) -> Option<RangeRow> {
        let at = self.hot[number as usize].row as usize;
        let of_the_tick = at.checked_sub(1).and_then(|at| rows.get(at));
        of_the_tick.copied().or(self.stands[number as usize])
    }

    /// Each looker had its turn: how near they are is known, and the next round asks anew.
    fn ends_the_round(&mut self) {
        for number in self.were_asked.drain(..) {
            self.was_near_m[number as usize] = f64::INFINITY;
        }
        // (A number stands here twice where its child left in the middle of the round and another one took it over.)
        for number in &self.asked {
            let near_m = std::mem::replace(&mut self.hot[*number as usize].near_m, f64::INFINITY);
            let was_near_m = &mut self.was_near_m[*number as usize];
            *was_near_m = was_near_m.min(near_m);
        }
        std::mem::swap(&mut self.asked, &mut self.were_asked);
    }
}

/// A looker that is `dist_m` away has the child `number` in range.
fn is_near(hot: &mut Hot, asked: &mut Vec<u32>, number: u32, dist_m: f64) {
    if hot.near_m.is_infinite() {
        asked.push(number);
    }
    hot.near_m = hot.near_m.min(dist_m);
}

/// The players of one gateway, together.
#[derive(Debug, Default)]
struct Crowd {
    players: u32,
    /// How many of them have each child in range.
    held: BTreeMap<RealmId, u32>,
    /// Whether another set of children is in range of them since the last tick.
    changed: bool,
}

/// What changed in one looker's list in this tick.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct News {
    /// Its first look: whoever keeps a list of an earlier time compares the whole of it.
    pub(crate) whole: bool,
    pub(crate) came: BTreeSet<RealmId>,
    /// The ones that are out of its range, and the ones that left the realm.
    pub(crate) went: BTreeSet<RealmId>,
}

/// ★ Whose list a window of a gateway is told (F8-17b, rule (n)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lookers {
    /// The ones who are inside of this child: the child looks out for them.
    In(RealmId),
    /// The players of this gateway who stand in the realm itself.
    Of(NodeId),
}

impl Lookers {
    /// The lookers of `gateway` who are in `inside`, as the realm `own` knows them.
    pub(crate) fn of(inside: RealmId, own: RealmId, gateway: NodeId) -> Lookers {
        if inside == own {
            Lookers::Of(gateway)
        } else {
            Lookers::In(inside)
        }
    }
}

/// What a run asks about.
pub(crate) struct Sky<'a> {
    pub(crate) own: RealmId,
    pub(crate) regions: &'a RealmRegions,
    /// Where each child is in this tick.
    pub(crate) book: &'a PlacementBook,
    pub(crate) driven: &'a MovingChildren,
    pub(crate) tier: Tier,
    /// How far ahead a looker's own speed leads it, seconds: the time in which a realm starts.
    pub(crate) lead_s: f64,
    /// One step of the law, seconds.
    pub(crate) step_s: f64,
}

/// ★ The lists of all lookers of a realm, and what is counted from them. All of it is in the memory alone: a computer that starts
/// again makes each list anew at the first look of its looker.
#[derive(Resource, Debug)]
pub struct Ranges {
    /// The lists, each from the first look of its looker on.
    of: BTreeMap<ObserverId, Range>,
    children: Children,
    /// The children that stand, where the realm's book has them.
    standing: RangeIndex,
    /// The table of children that `standing` was made from ([`RealmRegions::forest`]).
    forest: u64,
    /// The children that came behind the places of the last tick, so its book had no place of them: a ship that flew in with the
    /// messages of that tick. They are asked for again.
    unplaced: BTreeSet<RealmId>,
    crowds: BTreeMap<NodeId, Crowd>,
    /// The children that somebody has in range.
    wanted: BTreeSet<RealmId>,
    /// The ones of `wanted` that nobody had before this tick's looks.
    first_wanted: BTreeSet<RealmId>,
    /// The ones that this tick's looks let go of, and nobody has any more.
    unwanted: BTreeSet<RealmId>,
    news: BTreeMap<RealmId, News>,
    /// The runs of the interest, counted from 1.
    run: u64,
    /// The first run of this round, and how many runs the last one took.
    round_from: u64,
    /// The tick of the universe in which that run was, and how many ticks the last round took from its first run to its last one.
    round_at: UniverseTick,
    round_took: u64,
    /// For how many ticks of the universe beside its own one a look of the last run serves.
    serves: u64,
    /// How many pairs a second it judges.
    pace: usize,
    /// How many pairs the last run judged, and how many lookers had no turn in it.
    pub(crate) judged: u64,
    pub(crate) waiting: u64,
}

impl Default for Ranges {
    fn default() -> Self {
        Ranges {
            of: BTreeMap::new(),
            children: Children::default(),
            standing: RangeIndex::default(),
            forest: 0,
            unplaced: BTreeSet::new(),
            crowds: BTreeMap::new(),
            wanted: BTreeSet::new(),
            first_wanted: BTreeSet::new(),
            unwanted: BTreeSet::new(),
            news: BTreeMap::new(),
            run: 0,
            round_from: 1,
            round_at: UniverseTick(0),
            round_took: 0,
            serves: 0,
            pace: PAIRS_PER_S,
            judged: 0,
            waiting: 0,
        }
    }
}

/// One looker's eye in this tick.
#[derive(Clone, Copy)]
struct Eye {
    from: LatticePos,
    tier: Tier,
    /// The way to the place that the looker's own speed leads it to.
    lead: DVec3,
    vel: DVec3,
    reach_m: f64,
    pad_m: f64,
    /// The looker is this far outside of the realm, and nobody knows on which side.
    outside_from_m: Option<f64>,
    /// How long this look must serve beside its own tick, seconds.
    serves_s: f64,
    /// The number of the looker itself, where it is a child.
    own: u32,
}

impl Eye {
    /// How near `row` is, now or where the looker's speed leads it to, and at any time that this look must serve for.
    #[inline]
    fn away_m(&self, row: &RangeRow) -> f64 {
        let way = row.centre.delta_m(self.from, self.tier);
        let led = (way - self.lead).length_squared();
        let away_m = way.length_squared().min(led).sqrt();
        let nearest_m = match self.outside_from_m {
            // Nobody knows on which side the looker is, so it is as near as it can be.
            Some(from_m) => from_m - away_m,
            None => away_m - self.reach_m,
        };
        let comes_nearer_m = (row.vel - self.vel).length() * self.serves_s;
        (nearest_m - comes_nearer_m).max(0.0)
    }
}

/// One look at the rows that the indexes hand out.
struct Look<'a> {
    eye: Eye,
    hot: &'a mut [Hot],
    asked: &'a mut Vec<u32>,
    held: &'a mut [Held],
    came: Vec<u32>,
    judged: usize,
}

impl Look<'_> {
    /// Judges each of `rows`. The rows of the children that `stand` are not true for one that has a row of this tick.
    fn judge(&mut self, rows: Rows<'_>, stand: bool) {
        for row in rows.iter() {
            self.judge_one(row, stand);
        }
    }

    #[inline]
    fn judge_one(&mut self, row: &RangeRow, stands: bool) {
        let hot = &mut self.hot[row.number as usize];
        if stands & (hot.row != 0) {
            return;
        }
        self.judged += 1;
        let dist_m = self.eye.away_m(row);
        let mark = std::mem::take(&mut hot.mark);
        if !row.band.in_range_padded(mark != 0, dist_m, self.eye.pad_m) {
            hot.mark = mark;
            return;
        }
        if mark == 0 {
            self.came.push(row.number);
        } else {
            self.held[mark as usize - 1].out_for = 0;
        }
        // A child's own people are inside of it: they do not look into it from outside.
        if row.number != self.eye.own {
            is_near(hot, self.asked, row.number, dist_m);
        }
    }
}

impl Ranges {
    /// ★ One tick of the interest: the lists follow the realm's children (`retold`: the ones whose place or band was written since the
    /// last run), the lookers that are gone lose their lists, and the others look, as many as the pace allows.
    pub(crate) fn run(
        &mut self,
        sky: &Sky<'_>,
        retold: &BTreeSet<RealmId>,
        lookers: &[AoiObserver],
        config: &StubConfig,
    ) -> u64 {
        self.run += 1;
        self.news.clear();
        self.crowds.values_mut().for_each(|c| c.changed = false);
        self.follow(sky, retold);
        let rows = self.rows_of_the_tick(sky, lookers);
        self.let_go(lookers);
        self.first_wanted.clear();
        self.unwanted.clear();
        self.looks(sky, &rows, lookers, a_tick(self.pace, config));
        for row in &rows {
            self.children.hot[row.number as usize].row = 0;
        }
        rows.len() as u64
    }

    // ---- What others read --------------------------------------------------------------------------------------------------------

    /// The children that somebody has in range.
    pub(crate) fn wanted(&self) -> &BTreeSet<RealmId> {
        &self.wanted
    }

    /// The place of `child` among the turns of a beat (rule (m)): its number, which stays for as long as it is a child. (One with no number yet is
    /// in nobody's list.)
    pub(crate) fn turn_of(&self, child: RealmId) -> u64 {
        self.children
            .number_of
            .get(&child)
            .map_or(0, |number| u64::from(*number))
    }

    /// Whether `child` is wanted since this tick.
    pub(crate) fn is_first_wanted(&self, child: RealmId) -> bool {
        self.first_wanted.contains(&child)
    }

    /// ★ How near the nearest of the lookers is that have `child` in range, metres, its own people left out: the least one of the last
    /// whole round and of this one. Where each looker looks at each tick it is the one of this tick. Infinite where nobody looks in
    /// from outside.
    ///
    /// **Example.** Ann flies in her ship, 40 km from Ben's. Ben's ship hears that somebody looks in from 40 km. 300 000 km
    /// away Ann has Ben's ship out of her range, and it hears that nobody looks in.
    pub(crate) fn nearest_m(&self, child: RealmId) -> f64 {
        self.children
            .number_of
            .get(&child)
            .map_or(f64::INFINITY, |number| {
                let number = *number as usize;
                self.children.was_near_m[number].min(self.children.hot[number].near_m)
            })
    }

    /// ★ What changed in this tick in the list of `lookers`. `None` where none of them looked yet: that is not "nobody is in range" (F8-15e part (d)).
    pub(crate) fn news_for(&self, lookers: Lookers) -> Option<News> {
        match lookers {
            Lookers::In(child) => {
                self.of.get(&ObserverId::Child(child))?;
                Some(self.news.get(&child).cloned().unwrap_or_default())
            }
            Lookers::Of(gateway) => self.crowds.get(&gateway).map(|crowd| News {
                whole: crowd.changed,
                ..News::default()
            }),
        }
    }

    /// The whole list of `lookers`.
    pub(crate) fn list_for(&self, lookers: Lookers) -> BTreeSet<RealmId> {
        match lookers {
            Lookers::In(child) => self.list_of(ObserverId::Child(child)),
            Lookers::Of(gateway) => {
                let crowd = self.crowds.get(&gateway);
                crowd.map_or_else(BTreeSet::new, |crowd| crowd.held.keys().copied().collect())
            }
        }
    }

    /// Whom `looker` has in range.
    #[must_use]
    pub fn list_of(&self, looker: ObserverId) -> BTreeSet<RealmId> {
        let held = self.of.get(&looker).map(|range| range.held.iter());
        let names = held.into_iter().flatten();
        names
            .map(|held| self.children.name[held.child as usize])
            .collect()
    }

    /// The lookers that have a list, in their order.
    pub fn lookers(&self) -> impl Iterator<Item = ObserverId> + '_ {
        self.of.keys().copied()
    }

    /// How many pairs of a looker and a child in its range there are.
    #[must_use]
    pub fn pairs(&self) -> usize {
        self.of.values().map(|range| range.held.len()).sum()
    }

    // ---- The children -----------------------------------------------------------------------------------------------------------

    /// The rows of the children that stand follow the realm's own table.
    fn follow(&mut self, sky: &Sky<'_>, retold: &BTreeSet<RealmId>) {
        let forest = sky.regions.forest();
        let again = std::mem::take(&mut self.unplaced);
        let is_here = |child: &RealmId| sky.regions.direct_child(sky.own, *child).is_some();
        if self.forest == forest {
            let told = again.union(retold).copied();
            let (here, gone): (Vec<RealmId>, Vec<RealmId>) = told.partition(is_here);
            self.forget(&gone, sky.tier);
            for child in here {
                let row = self.standing_row(sky, child);
                let number = self.children.number(child);
                self.stand(number, row, sky.tier);
            }
            return;
        }
        // Another table: the realm started, or a test planted one.
        self.forest = forest;
        let gone = self.children.number_of.keys().copied();
        let gone: Vec<RealmId> = gone.filter(|child| !is_here(child)).collect();
        self.forget(&gone, sky.tier);
        self.children.stands.fill(None);
        let names = sky.regions.direct_children(sky.own).map(|r| r.realm);
        let rows: Vec<RangeRow> = names
            .filter_map(|child| self.standing_row(sky, child))
            .collect();
        for row in &rows {
            self.children.stands[row.number as usize] = Some(*row);
        }
        self.standing = RangeIndex::build(rows, |_| 0.0, sky.tier);
    }

    /// The row of `child` among the ones that stand: where the book of the tick has it. `None` for one that a function of the time
    /// moves, for one that nobody can have in range, and in a table that names no realm of its own; and for one that has no place in the
    /// book yet, which is asked for again in the next tick.
    ///
    /// A ship has a row here also while it flies, where it was when the table told it last. Its row of the tick is the true one then.
    fn standing_row(&mut self, sky: &Sky<'_>, child: RealmId) -> Option<RangeRow> {
        let band = sky.regions.direct_child(sky.own, child)?.aoi;
        let is_asked = (band.spin_up_r_m() > 0.0)
            & !sky.regions.child_moves(child)
            & sky.regions.indexes_children_of(sky.own);
        if !is_asked {
            return None;
        }
        let Some((_, pose)) = sky.regions.child_row_for(sky.own, sky.book, child) else {
            self.unplaced.insert(child);
            return None;
        };
        Some(self.row_at(child, pose.pos, DVec3::ZERO, band))
    }

    /// The row of `child` at one place.
    fn row_at(
        &mut self,
        child: RealmId,
        centre: LatticePos,
        vel: DVec3,
        band: vd_core::geometry::AoiConfig,
    ) -> RangeRow {
        let number = self.children.number(child);
        self.children.grace[number as usize] = band.grace_ticks();
        RangeRow {
            number,
            centre,
            vel,
            band,
        }
    }

    /// The row of the child `number` among the ones that stand is `row` from now on.
    fn stand(&mut self, number: u32, row: Option<RangeRow>, tier: Tier) {
        let older = std::mem::replace(&mut self.children.stands[number as usize], row);
        if let Some(older) = older {
            self.standing.remove(older, tier);
        }
        if let Some(row) = row {
            self.standing.insert(row, tier);
        }
    }

    /// `gone` are no children of this realm any more: they go from each list in this tick, by one pass over the lists however many they
    /// are, and their numbers are free.
    fn forget(&mut self, gone: &[RealmId], tier: Tier) {
        let numbers = gone
            .iter()
            .filter_map(|child| self.children.number_of.remove(child));
        let left: Vec<u32> = numbers.collect();
        let mut is_held = false;
        for number in &left {
            self.stand(*number, None, tier);
            let at = *number as usize;
            is_held |= std::mem::take(&mut self.children.lookers[at]) > 0;
            self.wanted.remove(&self.children.name[at]);
            // (No look goes on now, so the marks are free: here they say who left.)
            self.children.hot[at].mark = 1;
        }
        let Children { hot, name, .. } = &self.children;
        let has_left = |held: &Held| hot[held.child as usize].mark != 0;
        for (looker, range) in self.of.iter_mut().filter(|_| is_held) {
            let left = range.held.iter().filter(|held| has_left(held));
            let left: Vec<RealmId> = left.map(|held| name[held.child as usize]).collect();
            if !left.is_empty() {
                range.held.retain(|held| !has_left(held));
                let mut told = tell(&mut self.news, &mut self.crowds, *looker, range.gateway);
                left.into_iter().for_each(|child| told.goes(child));
            }
        }
        for number in left {
            self.children.hot[number as usize] = COLD;
            self.children.was_near_m[number as usize] = f64::INFINITY;
            self.children.free.push(number);
        }
    }

    /// The rows of this tick: the children that move, the ones on a ramp, and the lookers that stand and that nobody can have in range by
    /// a band of their own (each child has itself in range). Where the realm's table names no realm of its own: all children.
    fn rows_of_the_tick(&mut self, sky: &Sky<'_>, lookers: &[AoiObserver]) -> Vec<RangeRow> {
        let names: Vec<RealmId> = if sky.regions.indexes_children_of(sky.own) {
            let moving = sky.regions.moving_now(sky.own, sky.driven).map(|r| r.realm);
            let themselves = lookers.iter().filter_map(|o| o.id.child());
            let themselves = themselves.filter(|child| {
                let number = self.children.number_of.get(child);
                number.is_none_or(|number| self.children.stands[*number as usize].is_none())
            });
            moving
                .chain(sky.regions.lifted())
                .chain(themselves)
                .collect()
        } else {
            sky.regions
                .direct_children(sky.own)
                .map(|r| r.realm)
                .collect()
        };
        let mut rows = Vec::with_capacity(names.len());
        for (region, pose) in sky.regions.child_rows_for(sky.own, sky.book, names) {
            let row = self.row_at(region.realm, pose.pos, pose.vel, region.aoi);
            let hot = &mut self.children.hot[row.number as usize];
            if hot.row == 0 {
                rows.push(row);
                hot.row = rows.len() as u32;
            }
        }
        rows
    }

    // ---- The lookers -----------------------------------------------------------------------------------------------------------

    /// The lookers that are not here any more lose their lists in this tick.
    fn let_go(&mut self, lookers: &[AoiObserver]) {
        let here: BTreeSet<ObserverId> = lookers.iter().map(|o| o.id).collect();
        let gone = self.of.keys().copied().filter(|id| !here.contains(id));
        for looker in gone.collect::<Vec<_>>() {
            let range = self.of.remove(&looker).unwrap_or_default();
            for held in &range.held {
                self.counts_less(held.child);
            }
            self.leaves_its_crowd(&range);
            if let Some(child) = looker.child() {
                self.news.remove(&child);
            }
        }
    }

    /// A player with this list belongs to its gateway's players no more.
    fn leaves_its_crowd(&mut self, range: &Range) {
        let Some(gateway) = range.gateway else {
            return;
        };
        let crowd = self.crowds.entry(gateway).or_default();
        for held in &range.held {
            crowd.goes(self.children.name[held.child as usize]);
        }
        crowd.players -= 1;
        if crowd.players == 0 {
            self.crowds.remove(&gateway);
        }
    }

    fn counts_less(&mut self, child: u32) {
        let lookers = &mut self.children.lookers[child as usize];
        *lookers -= 1;
        if *lookers == 0 {
            let name = self.children.name[child as usize];
            self.wanted.remove(&name);
            // (Who took it into their list in this tick has it at the tick's end, so it is none of the first wanted ones.)
            self.unwanted.insert(name);
        }
    }

    fn counts_more(&mut self, child: u32) {
        let lookers = &mut self.children.lookers[child as usize];
        *lookers += 1;
        if *lookers == 1 {
            let name = self.children.name[child as usize];
            self.wanted.insert(name);
            if !self.unwanted.remove(&name) {
                self.first_wanted.insert(name);
            }
        }
    }

    /// The turns of this tick: `pairs` of them, and the last look goes to its end.
    fn looks(&mut self, sky: &Sky<'_>, rows: &[RangeRow], lookers: &[AoiObserver], pairs: usize) {
        let looked_at = |o: &AoiObserver| self.of.get(&o.id).map_or(0, |range| range.looked_at);
        let turns = lookers.iter().enumerate().map(|(ix, o)| (looked_at(o), ix));
        let mut turns: Vec<(u64, usize)> = turns.collect();
        turns.sort_unstable();
        // The next turn of a looker comes as late as the round is long: the last one, or this one where it is longer already. (A round
        // that grows after the look brings the next turn some ticks too late. The pace never yields.)
        //
        // ★ IT IS COUNTED IN TICKS OF THE UNIVERSE, AND NOT IN RUNS (FOUND by a reader). Example: two thousand pilots meet in System 7, and its computer needs the time of three
        // ticks for each run. A look that serves for seven more runs serves for twenty-one ticks, and two ships fly at each other in all of them. Before, a ship was near and unseen for
        // up to a second.
        if self.round_from == self.run {
            self.round_at = sky.book.at();
        }
        let this_one = sky.book.at().0.saturating_sub(self.round_at.0);
        self.serves = self.round_took.max(this_one);
        let serves_s = self.serves as f64 * sky.step_s;
        let moving = RangeIndex::build(
            rows.iter().copied(),
            |row| row.vel.length() * serves_s,
            sky.tier,
        );
        let mut cost = 0;
        let mut had_turns = 0;
        self.judged = 0;
        for (_, ix) in &turns {
            if cost >= pairs {
                break;
            }
            let judged = self.look(sky, (rows, &moving), &lookers[*ix], serves_s);
            self.judged += judged as u64;
            cost += LOOK_COSTS + judged;
            had_turns += 1;
        }
        self.waiting = (turns.len() - had_turns) as u64;
        let oldest = turns.get(had_turns).map_or(self.run, |(at, _)| *at);
        if oldest >= self.round_from {
            // Each looker had its turn since the round began.
            self.round_took = this_one;
            self.round_from = self.run + 1;
            self.children.ends_the_round();
        }
    }

    /// `looker` looks, and the look serves for `serves_s` beside this tick. How many pairs it judged.
    fn look(
        &mut self,
        sky: &Sky<'_>,
        (rows, moving): (&[RangeRow], &RangeIndex),
        looker: &AoiObserver,
        serves_s: f64,
    ) -> usize {
        let mut range = self.of.remove(&looker.id).unwrap_or_default();
        self.joins_its_crowd(&mut range, looker);
        for (ix, held) in range.held.iter().enumerate() {
            self.children.hot[held.child as usize].mark = ix as u32 + 1;
        }
        let own = looker.id.child();
        let own = own.and_then(|child| self.children.number_of.get(&child));
        let eye = Eye {
            from: looker.pos,
            tier: sky.tier,
            lead: looker.vel * sky.lead_s,
            vel: looker.vel,
            reach_m: looker.reach,
            pad_m: looker.pad_m,
            outside_from_m: looker.outside_from_m,
            serves_s,
            own: own.copied().unwrap_or(NOBODY),
        };
        let mut look = Look {
            eye,
            hot: &mut self.children.hot,
            asked: &mut self.children.asked,
            held: &mut range.held,
            came: Vec::new(),
            judged: 0,
        };
        if let Some(from_m) = eye.outside_from_m {
            moving.all(&mut |rows| look.judge(rows, false));
            for child in sky.regions.children_reachable_from_outside(from_m) {
                let number = self.children.number_of.get(&child);
                let row = number.and_then(|number| self.children.stands[*number as usize]);
                row.iter().for_each(|row| look.judge_one(row, true));
            }
        } else {
            let ends = [eye.from, eye.from.translated(eye.lead, eye.tier)];
            let more_m = eye.reach_m + eye.pad_m + eye.vel.length() * serves_s;
            moving.near(ends, more_m, eye.tier, &mut |rows| look.judge(rows, false));
            self.standing
                .near(ends, more_m, eye.tier, &mut |rows| look.judge(rows, true));
        }
        let (came, judged) = (look.came, look.judged);
        self.takes((looker.id, &eye), rows, &mut range, &came);
        self.of.insert(looker.id, range);
        judged
    }

    /// The list of `looker` after its look: whoever still has their mark was not in range, and `came` are new.
    fn takes(
        &mut self,
        (looker, eye): (ObserverId, &Eye),
        rows: &[RangeRow],
        range: &mut Range,
        came: &[u32],
    ) {
        let first = range.looked_at == 0;
        let since = (self.run - range.looked_at) as u32;
        range.looked_at = self.run;
        let mut went: Vec<u32> = Vec::new();
        for held in &mut range.held {
            let number = held.child;
            if std::mem::take(&mut self.children.hot[number as usize].mark) == 0 {
                continue;
            }
            // It was in range at the last look, so nobody can say for how long it is out: one tick at the least.
            let more = if held.out_for == 0 { 1 } else { since };
            held.out_for = held.out_for.saturating_add(more);
            if held.out_for > self.children.grace[number as usize] {
                went.push(number);
                held.child = NOBODY;
            } else if let Some(row) = self.children.row(rows, number) {
                // It is held for its grace, so this looker counts for it as before.
                let Children { hot, asked, .. } = &mut self.children;
                is_near(&mut hot[number as usize], asked, number, eye.away_m(&row));
            }
        }
        if !went.is_empty() {
            range.held.retain(|held| held.child != NOBODY);
        }
        let news = came.iter().map(|&child| Held { child, out_for: 0 });
        range.held.extend(news);
        if !(first | !came.is_empty() | !went.is_empty()) {
            return;
        }
        let mut told = tell(&mut self.news, &mut self.crowds, looker, range.gateway);
        told.is_first(first);
        let name = |number: &u32| self.children.name[*number as usize];
        came.iter().map(name).for_each(|child| told.comes(child));
        went.iter().map(name).for_each(|child| told.goes(child));
        came.iter().for_each(|child| self.counts_more(*child));
        went.iter().for_each(|child| self.counts_less(*child));
    }

    /// The player `looker` is counted among the players of the gateway that it has now.
    fn joins_its_crowd(&mut self, range: &mut Range, looker: &AoiObserver) {
        if range.gateway == looker.gateway {
            return;
        }
        self.leaves_its_crowd(range);
        range.gateway = looker.gateway;
        let Some(gateway) = range.gateway else {
            return;
        };
        let crowd = self.crowds.entry(gateway).or_default();
        crowd.changed = true;
        crowd.players += 1;
        for held in &range.held {
            crowd.comes(self.children.name[held.child as usize]);
        }
    }

    // ---- The checks -------------------------------------------------------------------------------------------------------------

    /// ★ The check that the harness makes behind each step of each shard: what is counted is what the lists say, and each list names
    /// children of the realm alone. It reads the lists and what is counted from them, and never all children. The first thing
    /// that is wrong.
    #[must_use]
    pub fn is_wrong(&self, own: RealmId, regions: &RealmRegions) -> Option<&'static str> {
        let mut lookers: BTreeMap<RealmId, u32> = BTreeMap::new();
        let mut crowds: BTreeMap<NodeId, BTreeMap<RealmId, u32>> = BTreeMap::new();
        // (Of the children that stand somewhere: one that no index holds is held for its grace alone, and nobody can say how near.)
        let mut is_nobody_near = false;
        for (looker, range) in &self.of {
            for held in &range.held {
                let child = self.children.name[held.child as usize];
                let is_seen = (looker.child() != Some(child))
                    & self.children.stands[held.child as usize].is_some();
                is_nobody_near |= is_seen & self.nearest_m(child).is_infinite();
                *lookers.entry(child).or_default() += 1;
                if let Some(gateway) = range.gateway {
                    let crowd = crowds.entry(gateway).or_default();
                    *crowd.entry(child).or_default() += 1;
                }
            }
        }
        let counted = |child: &RealmId| {
            let number = self.children.number_of.get(child);
            number.map_or(0, |number| self.children.lookers[*number as usize])
        };
        let is_here = |child: &RealmId| {
            regions.direct_child(own, *child).is_some()
                | regions.is_retold(*child)
                | (self.forest != regions.forest())
        };
        let held = self.crowds.iter().map(|(g, c)| (*g, c.held.clone()));
        let held: BTreeMap<_, _> = held.filter(|(_, held)| !held.is_empty()).collect();
        let wrong = [
            (
                !self.wanted.iter().eq(lookers.keys()),
                "the children that somebody wants",
            ),
            (
                lookers.iter().any(|(child, n)| counted(child) != *n),
                "how many have a child in range",
            ),
            (
                held != crowds,
                "what the players of a gateway have in range",
            ),
            (
                !lookers.keys().all(is_here),
                "a child that left is in a list",
            ),
            (is_nobody_near, "a child in range that nobody is near to"),
        ];
        let first = wrong.iter().find(|(is_wrong, _)| *is_wrong);
        first.map(|(_, what)| *what)
    }

    /// The same for the tests, over all children: no mark stands behind a tick, no row of a tick either, and the index holds one row for
    /// each child that stands.
    #[cfg(test)]
    pub(crate) fn is_clean(&self) -> bool {
        let children = &self.children;
        let marked = children.hot.iter().any(|h| (h.mark != 0) | (h.row != 0));
        let stand = children.stands.iter().flatten().count();
        !marked & (stand == self.standing.len())
    }

    /// For the tests of the turns.
    #[cfg(test)]
    pub(crate) fn with_pace(pairs_per_s: usize) -> Ranges {
        Ranges {
            pace: pairs_per_s,
            ..Ranges::default()
        }
    }

    /// For how many ticks of the universe a look of the last run serves, and for how many runs each looker waits since its last look.
    #[cfg(test)]
    pub(crate) fn turns(&self) -> (u64, BTreeMap<ObserverId, u64>) {
        let looked = self.of.iter();
        let waits = looked.map(|(looker, range)| (*looker, self.run - range.looked_at));
        (self.serves, waits.collect())
    }
}

impl Crowd {
    fn comes(&mut self, child: RealmId) {
        let players = self.held.entry(child).or_default();
        *players += 1;
        self.changed |= *players == 1;
    }

    fn goes(&mut self, child: RealmId) {
        if let Some(players) = self.held.get_mut(&child) {
            *players -= 1;
            if *players == 0 {
                self.held.remove(&child);
                self.changed = true;
            }
        }
    }
}

/// Who hears of the changes of one looker's list: the windows round a child, or the players of a gateway. Nobody hears of a loose
/// thing's list, nor of the one for the outside.
enum Told<'a> {
    Child(&'a mut News),
    Crowd(&'a mut Crowd),
    Nobody,
}

fn tell<'a>(
    news: &'a mut BTreeMap<RealmId, News>,
    crowds: &'a mut BTreeMap<NodeId, Crowd>,
    looker: ObserverId,
    gateway: Option<NodeId>,
) -> Told<'a> {
    match (looker.child(), gateway) {
        (Some(child), _) => Told::Child(news.entry(child).or_default()),
        (None, Some(gateway)) => Told::Crowd(crowds.entry(gateway).or_default()),
        (None, None) => Told::Nobody,
    }
}

impl Told<'_> {
    fn is_first(&mut self, first: bool) {
        if let Told::Child(news) = self {
            news.whole |= first;
        }
    }

    fn comes(&mut self, child: RealmId) {
        match self {
            Told::Child(news) => drop(news.came.insert(child)),
            Told::Crowd(crowd) => crowd.comes(child),
            Told::Nobody => {}
        }
    }

    fn goes(&mut self, child: RealmId) {
        match self {
            Told::Child(news) => drop(news.went.insert(child)),
            Told::Crowd(crowd) => crowd.goes(child),
            Told::Nobody => {}
        }
    }
}
