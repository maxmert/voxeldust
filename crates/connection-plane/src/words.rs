//! ★ THE WORDS OF ONE COMPUTER ABOUT ITS CHILDREN (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124
//! item 3b, rules 16 and 17).
//!
//! The computer of a realm says at each tick where the children of that realm stand. The gateway hears it two ways: at its
//! own window on that computer, and from the computer of the realm round it, which relays the inside of each of its
//! children. [`Words`] is the ring of one way, the same one for both. [`History`] reads all of them as one: ★ ALL WORDS OF ONE
//! AUTHOR MAKE ONE HISTORY, WHICHEVER WAY THEY CAME.
//!
//! A picture asks three things of them:
//! - the word that speaks for its tick, gone on or back to it ([`crate::window::View::level_for`], [`Words::at_or_before`],
//!   [`GoesOn`]);
//! - how a thing turns: a row states no turn, so the turn is read off the thing's words on both sides
//!   ([`History::beside`]);
//! - who left, and what was said last of each one ([`Leaver`], [`History::leavers`]).
//!
//! And [`Spoken`] knows when nobody said anything: over such a time nothing goes on.
//!
//! **Example.** A walker steps out of a hull onto the third planet, and in the same tick a ship leaves System 7. The window
//! on System 7 round the planet opens in that moment, and its first level does not name the ship. But the galaxy relayed
//! System 7's inside of the three ticks before, and the ship is in it. So the walker sees the ship fly on, and turn as it
//! turned, until another computer names it.
//!
//! Owns: the levels of the children that move, and the notes of who left them. Does NOT own: the children that do not move
//! ([`crate::still`]), and what a picture makes of all that ([`crate::window`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use vd_core::frame::FramePlacement;
use vd_core::glam::DVec3;
use vd_core::ids::UniverseTick;
use vd_core::kinematics;
use vd_core::pose::RealmId;
use vd_wire::channels::RealmSnap;
use vd_wire::session_flow::HopRow;

use crate::joined::{Listed, places_in_both};
use crate::window::{Composed, WindowTuning};

/// ONE per-tick unit of one author's words, decoded once (§2.6.2 `WindowLevel`): the stamp, the hop
/// (Child-scope windows only) and the author's typed child rows.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowLevel {
    /// The one universe-tick stamp for everything inside (intra-level same-tickness is by
    /// construction — one message, one `at`).
    pub at: UniverseTick,
    /// How the window's child stands in the author's own frame at `at`: its place, its speed, its facing and its turn, as the
    /// author states them (SL1: the parent is the one writer; owner ruling 2026-09-02 R1: nothing is inverted before it
    /// leaves). `None` on an own-level window, and in the relayed inside of a child.
    pub hop: Option<HopRow>,
    /// The author's direct children that move, at `at`, in the author's own frame. In a ring each one stands
    /// once, in the order of the realms; with the children that do not move they are the whole roster
    /// ([`crate::window::Roster`]). (The relayed inside of a child states each of its children.)
    pub rows: Vec<RealmSnap>,
}

/// ★ HOW THE ROWS OF ONE LEVEL GO ON TO THE TICK `to`, or back to it (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16):
/// each thing by its own speed and turn, in the author's own frame, as a thing moves that nothing pushes. So the sky goes
/// round a hull that turns, and the hull goes on through the star system ([`hop_gone_on`]).
///
/// **Example.** System 7's computer is three ticks late. A pilot's hull flies at 7 m/s there and turns by 50° a second.
/// In these three ticks the pilot sees the planets go round by 7.5°, and they stand where System 7 puts them when it
/// speaks again. Before, the whole sky stood still for that time, and then it jumped.
///
/// ★ A ROW GOES ON WHERE IT IS READ (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q)), so a picture takes that step for the rows alone that it has.
/// **Example.** A thousand pilots fly in System 7 in wings of twenty, all at one gateway, and System 7's computer hangs for a moment. The picture of each pilot moves the twenty ships of the wing on.
/// Before, it moved all thousand.
#[derive(Clone, Copy, Debug)]
pub struct GoesOn<'a> {
    /// The author's words on both sides of the level.
    pub beside: Beside<'a>,
    pub to: UniverseTick,
    /// How far apart two words can stand that tell a turn ([`Beside::spin_of`]), in ticks, and how many ticks a second has.
    pub hold: u64,
    pub tick_hz: u32,
}

impl GoesOn<'_> {
    /// `row` of the level as it stands in the tick.
    #[must_use]
    pub fn row(&self, row: &RealmSnap) -> RealmSnap {
        crate::tally::made("a row that goes on");
        let spin = self.beside.spin_of(row, self.hold, self.tick_hz);
        gone_on(row, spin, self.to, self.tick_hz)
    }
}

/// A whole level gone on, for the gates of [`GoesOn`].
#[cfg(test)]
impl WindowLevel {
    pub(crate) fn gone_on(
        &self,
        beside: Beside<'_>,
        to: UniverseTick,
        hold: u64,
        tick_hz: u32,
    ) -> WindowLevel {
        let on = GoesOn {
            beside,
            to,
            hold,
            tick_hz,
        };
        WindowLevel {
            at: to,
            hop: self.hop.map(|hop| hop_gone_on(hop, self.at, to, tick_hz)),
            rows: self.rows.iter().map(|row| on.row(row)).collect(),
        }
    }
}

/// The place `hop` of the tick `from` gone on to the tick `to`, or back to it, by the speed and the turn that its author states with it
/// ([`GoesOn`]).
pub(crate) fn hop_gone_on(
    hop: HopRow,
    from: UniverseTick,
    to: UniverseTick,
    tick_hz: u32,
) -> HopRow {
    let HopRow { child, placement } = hop;
    let dt_s = secs_between(from, to, tick_hz);
    let (facing, spin) = (placement.orientation, placement.angular_velocity);
    HopRow {
        child,
        placement: FramePlacement {
            origin: placement.origin + placement.velocity * dt_s,
            orientation: kinematics::turned(facing, spin, dt_s),
            ..placement
        },
    }
}

/// The seconds from the tick `from` to the tick `to`, less than nought where `to` is the older one.
pub(crate) fn secs_between(from: UniverseTick, to: UniverseTick, tick_hz: u32) -> f64 {
    (to.0 as f64 - from.0 as f64) / f64::from(tick_hz)
}

/// ★ ONE ROW GONE ON TO THE TICK `to`, or back to it (F8-16a, rule 16): its place by its speed, the closed-form ballistic
/// advance (Category A, the one lawful re-advance across hosts), and its facing by its turn `spin` ([`Beside::spin_of`]). A row
/// whose turn nobody tells keeps its facing.
#[must_use]
pub fn gone_on(row: &RealmSnap, spin: Option<DVec3>, to: UniverseTick, tick_hz: u32) -> RealmSnap {
    let dt_s = secs_between(row.pose.universe_tick, to, tick_hz);
    let mut pose = row.pose.advanced_ballistic(DVec3::ZERO, dt_s, to);
    pose.orient = kinematics::turned(pose.orient, spin.unwrap_or(DVec3::ZERO), dt_s);
    RealmSnap { pose, ..*row }
}

/// How a thing turns by its word `row` and the one `beside` it, in the axes of their frame.
fn spin_of(row: &RealmSnap, beside: &RealmSnap, tick_hz: u32) -> DVec3 {
    let between_s = secs_between(beside.pose.universe_tick, row.pose.universe_tick, tick_hz);
    kinematics::spin_between(beside.pose.orient, row.pose.orient, between_s)
}

/// The row of `realm` in a list that stands in the order of the realms.
#[must_use]
pub fn row_in(rows: &[RealmSnap], realm: RealmId) -> Option<&RealmSnap> {
    let found = rows.binary_search_by_key(&realm, |r| r.realm).ok();
    found.map(|i| &rows[i])
}

/// The two halves of a ring, for the tests ([`crate::window::WindowIngest::halves`]).
#[cfg(test)]
impl Words {
    /// Its ticks with their hops: no row, and nobody who left.
    pub(crate) fn hops_alone(&self) -> Words {
        let levels = self.levels.iter().map(|level| WindowLevel {
            at: level.at,
            hop: level.hop,
            rows: Vec::new(),
        });
        Words {
            levels: levels.collect(),
            left: BTreeMap::new(),
            came: BTreeMap::new(),
            began: self.began,
        }
    }

    /// Every tick that is held, ascending.
    pub(crate) fn ticks(&self) -> impl Iterator<Item = UniverseTick> {
        self.levels.iter().map(|level| level.at)
    }

    /// All but the hops.
    pub(crate) fn rows_alone(&self) -> Words {
        let mut words = self.clone();
        words.levels.iter_mut().for_each(|level| level.hop = None);
        words
    }
}

/// ★ A CHILD THAT AN AUTHOR'S WORDS NAME NO MORE (F8-16a, rule 17), with what was said of it last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaver {
    /// Its last word, and the tick of the level that says it.
    pub last: RealmSnap,
    pub at: UniverseTick,
    /// The tick of the first level that names it no more. Behind a silence that is some ticks later, and nobody knows in which
    /// of them it left.
    pub out: UniverseTick,
    /// Its words in the two levels before that one, the nearer one first, where the ring held them. (Two of them: the last word can be the
    /// first one behind a silence, and then these two tell how the thing turns.)
    pub before: [Option<RealmSnap>; 2],
}

/// ★ ABOUT WHOM A PICTURE ASKS WHO LEFT (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q)): these, which stand in their order. The words of a computer know for all players
/// of the gateway who left them, and no picture makes a step for a thing that other players saw leave.
///
/// **Example.** Five hundred ships fly out of System 7 in one tick. A pilot at the other end of System 7 never had one of them in range. Before, each picture of that pilot looked at the last
/// words of all five hundred for three seconds, and so did the picture of each other pilot.
#[derive(Clone, Copy, Debug)]
pub enum Whom<'a> {
    /// Each realm: a picture of the unit tests that goes on from no picture ([`Last`]).
    Each,
    These(&'a [RealmId]),
}

impl<'a> Whom<'a> {
    /// These, or each realm where none are named.
    #[must_use]
    pub fn of(these: Option<&'a [RealmId]>) -> Whom<'a> {
        these.map_or(Whom::Each, Whom::These)
    }

    /// Whether `realm` is one of them.
    #[must_use]
    pub fn names(self, realm: RealmId) -> bool {
        match self {
            Whom::Each => true,
            Whom::These(these) => these.binary_search(&realm).is_ok(),
        }
    }

    /// The places in `listed` of those of them that stand there.
    fn places_in(self, listed: Listed<'_>) -> Vec<usize> {
        match self {
            Whom::Each => (0..listed.count).collect(),
            Whom::These(these) => {
                let at = |i: usize| these[i];
                let count = these.len();
                places_in_both(listed, Listed { count, at: &at })
            }
        }
    }
}

/// What one ring holds on the two sides of a tick: each list stands in the order of the realms.
#[derive(Clone, Copy, Debug, Default)]
struct Sides<'a> {
    /// The rows of the next level behind the tick, and of the one before it.
    rows: [&'a [RealmSnap]; 2],
    /// Who left next behind the tick.
    gone: &'a [Leaver],
}

impl<'a> Sides<'a> {
    /// The words of `realm` here. ★ The note of one who left keeps its last word and the two before, also where the ring let go
    /// of the levels.
    ///
    /// **Example.** A ship that turns leaves System 7, and in that moment the computer of a player's own hull hangs. The
    /// player's picture stays old, while System 7's ring goes on until the ship's last word is its oldest one. A picture
    /// that reads that word still knows how the ship turns. Before, the ship stood askew by one tick of its turn.
    fn of(self, realm: RealmId) -> impl Iterator<Item = &'a RealmSnap> {
        let said = self.rows.into_iter();
        let said = said.filter_map(move |rows| row_in(rows, realm));
        let left = self
            .gone
            .binary_search_by_key(&realm, |gone| gone.last.realm);
        let left = left.ok().map(|i| &self.gone[i]);
        let noted = left.into_iter().flat_map(|gone| {
            let before = gone.before.iter().flatten();
            std::iter::once(&gone.last).chain(before)
        });
        said.chain(noted)
    }
}

/// The author's words on the two sides of one tick, in each of the rings.
#[derive(Clone, Copy, Debug)]
pub struct Beside<'a> {
    at: UniverseTick,
    /// Those of the author's own ring, and of the one that the window above relays. (The other ones are looked up where somebody asks: nearly each author has none.)
    rings: [Sides<'a>; 2],
    /// All words that they are of.
    words: History<'a>,
}

impl<'a> Beside<'a> {
    /// ★ The word of `realm` beside the tick, which its turn is read off: of the next one and the one before of each ring the
    /// one that is nearest, and of two alike the author's own. Each thing has its own: a level that does not name the thing
    /// says nothing of its turn. (A word on the other side of a silence tells no turn: [`Beside::spin_of`].)
    ///
    /// **Example.** A ship that turns is in System 7's levels up to tick 203, and System 7's computer says its next level at
    /// tick 233. The turn of the ship at tick 203 stands in the levels of tick 202 and 203.
    #[must_use]
    pub fn of(&self, realm: RealmId) -> Option<&'a RealmSnap> {
        let others = self.words.others.iter();
        let others = others.map(|words| words.sides(self.at));
        let rings = self.rings.into_iter().chain(others);
        let words = rings.flat_map(|ring| ring.of(realm));
        // (The note can hold the word of the tick itself.)
        let words = words.filter(|row| row.pose.universe_tick != self.at);
        words.min_by_key(|row| row.pose.universe_tick.0.abs_diff(self.at.0))
    }

    /// ★ HOW A THING TURNS by its word `word`, which is of the tick, and the one beside it ([`Beside::of`]), in the axes of their frame.
    ///
    /// ★ TWO WORDS THAT STAND MORE THAN ONE HOLD APART TELL NO TURN (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; FOUND by a wide
    /// run of the stories): everybody can have paused between them, and then nothing turned for a part of that time (F8-3). So the word on
    /// the other side of the gap and the one beside that one tell it, where they stand nearer to each other. The ring and the note of one
    /// who left keep two words before a silence for that ([`Words::trim`], [`Leaver::before`]). None where no two words tell it.
    ///
    /// **Example.** A ship rolls by 40° a second, and the orchestrator is out for a second. Behind it System 7's first word stands beside the
    /// last one from before, and the ship rolls on as it rolled then. Before, the turn of one tick was read over the whole second: the ship
    /// rolled at a tenth of its speed until the next word, and what lay in its hangar turned by the difference.
    #[must_use]
    pub fn spin_of(&self, word: &RealmSnap, hold: u64, tick_hz: u32) -> Option<DVec3> {
        let tells = |one: &RealmSnap, other: &RealmSnap| {
            let (one_at, other_at) = (one.pose.universe_tick, other.pose.universe_tick);
            (one_at.0.abs_diff(other_at.0) <= hold).then(|| spin_of(one, other, tick_hz))
        };
        let beside = self.of(word.realm)?;
        tells(word, beside).or_else(|| {
            let there = self.words.beside(beside.pose.universe_tick);
            let there = there.of(word.realm);
            there.and_then(|there| tells(beside, there))
        })
    }
}

/// ★ THE RING OF ONE AUTHOR'S WORDS as they come one way: its levels, ascending by tick, and a note at each level that
/// lacks a child which the level before it names. ★ A note lives longer than its level ([`Words::forget`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Words {
    levels: VecDeque<WindowLevel>,
    /// Who left, by the tick of the level that names each one no more, in the order of the realms. Empty but for some ticks behind a leaving.
    left: BTreeMap<UniverseTick, Vec<Leaver>>,
    /// ★ Who came, by the tick of the level that names each one, where the level before it does not ([`Words::came_between`]). Empty but for some ticks behind a coming.
    came: BTreeMap<UniverseTick, Vec<RealmId>>,
    /// The first tick that was ever heard here, whatever the ring let go of since.
    began: Option<UniverseTick>,
}

impl Words {
    /// Hear `level`, whose rows stand in the order of the realms: it takes its place in the order of the ticks, or the place
    /// of the one that was held for its tick. One that is older than all, where older ones went already, comes too late.
    pub fn hear(&mut self, level: WindowLevel) {
        let first = self.levels.front().map(|first| first.at);
        if (Some(level.at) < first) & (self.began < first) {
            return;
        }
        self.began = Some(self.began.unwrap_or(level.at).min(level.at));
        let place = self.levels.partition_point(|held| held.at < level.at);
        if self
            .levels
            .get(place)
            .is_some_and(|held| held.at == level.at)
        {
            self.levels[place] = level;
        } else {
            self.levels.insert(place, level);
        }
        self.note_from(place);
    }

    /// Merge a later statement of a tick into the level that is held for it: a row already held is replaced
    /// by its newer statement (latest-wins per realm — the re-delivery rule, per row), a row not yet
    /// held is added at its place in the order of the realms, and the hop is taken from whichever statement carries it.
    /// Where no level of that tick is held, `level` comes back.
    pub fn merge(&mut self, level: WindowLevel) -> Option<WindowLevel> {
        let Ok(place) = self.levels.binary_search_by_key(&level.at, |held| held.at) else {
            return Some(level);
        };
        let held = &mut self.levels[place];
        held.hop = level.hop.or(held.hop);
        for row in level.rows {
            match held.rows.binary_search_by_key(&row.realm, |r| r.realm) {
                Ok(i) => held.rows[i] = row,
                Err(i) => held.rows.insert(i, row),
            }
        }
        self.note_from(place);
        None
    }

    /// A level changed at `place`: who left with it, with the next one, and the words before the last one of those who left
    /// with the two behind that.
    fn note_from(&mut self, place: usize) {
        (place..place + 4).for_each(|place| self.note(place));
    }

    /// ★ NOTE WHO LEFT WITH THE LEVEL at `place`: each child that the level before it names and this one does not. One step
    /// through each of the two lists. (One who comes back has a level that names it, and the note stays with its own tick.)
    /// Nearly each level names the same children as the one before it, and then nobody is looked for.
    ///
    /// **Example.** A hull flies out of System 7 and turns back at once: System 7's levels of tick 351 and 353 name it, and
    /// the one of tick 352 does not. A picture of tick 352 still finds its last word.
    ///
    /// ★ Before the first level that is held no level says who left, so its note stays, without those whom the level names
    /// now (FOUND by a reader: a word of that tick that came again took the note away for good).
    fn note(&mut self, place: usize) {
        let Some(level) = self.levels.get(place) else {
            return;
        };
        if place == 0 {
            let noted = self.left.get_mut(&level.at).into_iter();
            noted.for_each(|gone| {
                gone.retain(|gone| row_in(&level.rows, gone.last.realm).is_none())
            });
            return;
        }
        let rows = |back: usize| {
            let place = place.checked_sub(back);
            place.map_or(&[][..], |place| &self.levels[place].rows)
        };
        let (last, before) = (rows(1), [2, 3].map(rows));
        let named = last.iter().map(|row| row.realm);
        if named.eq(level.rows.iter().map(|row| row.realm)) {
            let at = level.at;
            self.left.remove(&at);
            self.came.remove(&at);
            return;
        }
        crate::tally::made("a search for who left");
        let came = named_by_one_alone(&level.rows, last);
        let came: Vec<RealmId> = came.map(|row| row.realm).collect();
        let gone = named_by_one_alone(last, &level.rows);
        let gone = gone.map(|row| Leaver {
            last: *row,
            at: self.levels[place - 1].at,
            out: level.at,
            before: before.map(|rows| row_in(rows, row.realm).copied()),
        });
        let (gone, at): (Vec<Leaver>, UniverseTick) = (gone.collect(), level.at);
        self.left.remove(&at);
        if !gone.is_empty() {
            self.left.insert(at, gone);
        }
        self.came.remove(&at);
        if !came.is_empty() {
            self.came.insert(at, came);
        }
    }

    /// ★ LET GO OF WHAT NO PICTURE ASKS FOR: the levels after the tick `from` stay, the newest one at or before it, and one
    /// more before that one. So a silence has a word on each side, and a thing that is gone behind it a turn.
    pub fn trim(&mut self, from: UniverseTick) {
        while self.levels.get(2).is_some_and(|level| level.at <= from) {
            self.drop_the_first();
        }
    }

    /// ★ THE WORDS BEGIN WITH THE TICK `from` (F8-17b, rule (o)): each older level goes, as if it had never been heard. So nobody left with the first one that
    /// stays. Where nothing older was ever heard, nothing changes, also where the ring let go of its first levels since.
    pub(crate) fn begins_with(&mut self, from: UniverseTick) {
        self.levels.retain(|level| level.at >= from);
        self.left.retain(|at, _| *at > from);
        self.came.retain(|at, _| *at > from);
        let first = self.levels.front().map(|first| first.at);
        self.began = self.began.filter(|began| *began >= from).or(first);
    }

    /// Hold the newest `most` levels.
    pub fn keep(&mut self, most: u64) {
        while self.levels.len() as u64 > most {
            self.drop_the_first();
        }
    }

    /// Let go of the oldest level. The note of who left with it stays.
    fn drop_the_first(&mut self) {
        self.levels.pop_front();
    }

    /// ★ LET GO OF THE NOTES of the levels up to the tick `until` (F8-16a, rule 17), for which no picture asks any more
    /// ([`crate::window::WindowIngest::forgotten`]). ★ They are held for longer than a last word counts: how old that one may be THE PICTURE says,
    /// for the notes of all windows alike (`Folding::hears_the_last`). So they end in the order in which the thing left (F8-16c, F38). Two forms
    /// were TRIED, and the stories took both back. A life of so many levels: on a line that loses words the older one of two stays was let go
    /// of last. A life of so many ticks before the newest level: behind a silence of everybody the first computer that speaks is far ahead of
    /// the picture, and it forgot who left it before the silence. (What nobody relays any more of an inside lives for so many LEVELS, and it can
    /// outlive these notes. So a picture asks the orchestrator's note about each thing that it names: `Folding::takes_inside`.)
    ///
    /// **Example.** A ship that speeds up leaves System 7, and the galaxy's computer hangs since the tick before. 13 ticks
    /// later the ring of System 7's words lets go of the ship's last word. The ship flies on by that word for nine ticks more.
    /// Before, the galaxy's older word of System 7's inside took its place, and the ship jumped back.
    pub fn forget(&mut self, until: UniverseTick) {
        while self
            .left
            .first_key_value()
            .is_some_and(|(at, _)| *at <= until)
        {
            self.left.pop_first();
        }
        self.came = self.came.split_off(&UniverseTick(until.0 + 1));
    }

    /// The oldest level that is held.
    #[must_use]
    pub fn first(&self) -> Option<&WindowLevel> {
        self.levels.front()
    }

    /// The newest level.
    #[must_use]
    pub fn newest(&self) -> Option<&WindowLevel> {
        self.levels.back()
    }

    /// Every level that is held, the newest one first.
    pub fn from_the_newest(&self) -> impl Iterator<Item = &WindowLevel> {
        self.levels.iter().rev()
    }

    /// Every level that is held of the tick `at` or of one before it, the newest one first.
    pub fn back_from(&self, at: UniverseTick) -> impl Iterator<Item = &WindowLevel> {
        let known = self.levels.partition_point(|level| level.at <= at);
        self.levels.range(..known).rev()
    }

    /// The first tick that was ever heard here, whatever the ring let go of since.
    #[must_use]
    pub fn began(&self) -> Option<UniverseTick> {
        self.began
    }

    /// The tick of the first word behind the tick `at`, as far as these words know it still.
    fn next_behind(&self, at: UniverseTick) -> Option<UniverseTick> {
        let began = self.began.filter(|began| *began > at);
        began.or_else(|| {
            let next = self.levels.partition_point(|level| level.at <= at);
            self.levels.get(next).map(|level| level.at)
        })
    }

    /// The tick of the first level from the tick `at` on, as far as it is held.
    pub(crate) fn first_from(&self, at: UniverseTick) -> Option<UniverseTick> {
        let first = self.levels.partition_point(|level| level.at < at);
        self.levels.get(first).map(|level| level.at)
    }

    /// The level of exactly the tick `at`.
    #[must_use]
    pub fn level_at(&self, at: UniverseTick) -> Option<&WindowLevel> {
        let found = self.levels.binary_search_by_key(&at, |level| level.at);
        found.ok().map(|place| &self.levels[place])
    }

    /// The newest level that is not after the tick `at`, else the oldest one that is held.
    #[must_use]
    pub fn at_or_before(&self, at: UniverseTick) -> Option<&WindowLevel> {
        let known = self.levels.partition_point(|level| level.at <= at);
        self.levels.get(known.saturating_sub(1))
    }

    /// What stands on the two sides of the tick `at`.
    fn sides(&self, at: UniverseTick) -> Sides<'_> {
        let after = self.levels.partition_point(|level| level.at <= at);
        let before = self.levels.partition_point(|level| level.at < at);
        let sides = [Some(after), before.checked_sub(1)];
        let levels = sides.map(|place| place.and_then(|place| self.levels.get(place)));
        let gone = self.left.range(UniverseTick(at.0 + 1)..).next();
        Sides {
            rows: levels.map(|level| level.map_or(&[][..], |level| &level.rows)),
            gone: gone.map_or(&[][..], |(_, gone)| gone),
        }
    }

    /// Whether the first level that was ever heard here is of a later tick than `said`.
    #[must_use]
    pub fn began_behind(&self, said: Option<UniverseTick>) -> bool {
        said.is_some_and(|said| Some(said) < self.began)
    }

    /// Who left these words, as far as they know it still ([`Words::forget`]). In the steady state nobody.
    pub fn left_lately(&self) -> impl Iterator<Item = RealmId> + '_ {
        let notes = self.left.values().flatten();
        notes.map(|leaver| leaver.last.realm)
    }

    /// ★ Who came into these words behind the tick `after` and up to the tick `until` (F8-17b, rule (q)): the tick of each level that names somebody new, and those realms in their
    /// order. Whether one of them is there still says its row. In the steady state nobody. Of the first level of all nobody knows who came with it.
    pub fn came_between(
        &self,
        after: UniverseTick,
        until: UniverseTick,
    ) -> impl Iterator<Item = (UniverseTick, &[RealmId])> + '_ {
        let came = self.came.range(UniverseTick(after.0 + 1)..);
        let came = came.take_while(move |(at, _)| **at <= until);
        came.map(|(at, came)| (*at, came.as_slice()))
    }

    /// Whether these words know still that `realm` left them ([`Words::forget`]).
    #[must_use]
    pub fn know_who_left(&self, realm: RealmId) -> bool {
        self.last_out(realm, UniverseTick(u64::MAX)).is_some()
    }

    /// ★ The last word about `realm`, where these words know it as one that moves, with the tick of its level: the newest level names it, or they know still that it left them.
    #[must_use]
    pub fn last_word_of(&self, realm: RealmId) -> Option<(UniverseTick, RealmSnap)> {
        let newest = self.newest();
        let named = newest.and_then(|newest| Some((newest.at, *row_in(&newest.rows, realm)?)));
        named.or_else(|| {
            let mut left = self.left.values().rev();
            left.find_map(|gone| {
                let place = gone.binary_search_by_key(&realm, |gone| gone.last.realm);
                place.ok().map(|i| (gone[i].at, gone[i].last))
            })
        })
    }

    /// The tick of the first level that named `realm` no more when it left last, up to the tick `until`, as far as these words know it still.
    #[must_use]
    pub fn last_out(&self, realm: RealmId, until: UniverseTick) -> Option<UniverseTick> {
        self.outs(realm, UniverseTick(0), until).next_back()
    }

    /// Each such tick from `since` up to `until`, the oldest one first. (`until` is not before `since`.)
    pub fn outs(
        &self,
        realm: RealmId,
        since: UniverseTick,
        until: UniverseTick,
    ) -> impl DoubleEndedIterator<Item = UniverseTick> + '_ {
        let named = move |gone: &[Leaver]| {
            let place = gone.binary_search_by_key(&realm, |gone| gone.last.realm);
            place.is_ok()
        };
        let left = self.left.range(since..=until);
        left.filter(move |(_, gone)| named(gone))
            .map(|(out, _)| *out)
    }

    /// Who left with a level that is not after the tick `until`, of those that `whom` names. One who left twice stands there twice.
    pub fn left_until<'a>(
        &'a self,
        until: UniverseTick,
        whom: Whom<'a>,
    ) -> impl Iterator<Item = Leaver> + 'a {
        let left = self.left.range(..=until);
        left.flat_map(move |(_, gone)| {
            let (at, count) = (|i: usize| gone[i].last.realm, gone.len());
            let places = whom.places_in(Listed { count, at: &at }).into_iter();
            places.map(move |i| gone[i])
        })
    }
}

/// The rows of `one` that `other` has not. Both stand in the order of the realms, so it is one step through the two.
fn named_by_one_alone<'a>(
    one: &'a [RealmSnap],
    other: &'a [RealmSnap],
) -> impl Iterator<Item = &'a RealmSnap> {
    let mut other = other.iter().peekable();
    one.iter().filter(move |row| {
        while other.next_if(|o| o.realm < row.realm).is_some() {}
        other.peek().is_none_or(|o| o.realm != row.realm)
    })
}

/// ★ WHEN NOBODY SPOKE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16): the last silence of all computers
/// that the gateway hears, where it was longer than one hold. Then everybody can have paused, and nothing that paused catches
/// up the time (F8-3). A computer that hangs alone is no such silence: the others spoke, and it catches the time up.
///
/// One of these stands for all windows of the gateway. So a window that opened behind the silence knows of it too.
///
/// ★ THE CLOCK CAN STAND IN A SILENCE (FOUND by a review): the ticks are the orchestrator's word, so where its program hangs
/// no tick passes, and everybody pauses. So the gateway's own ticks count too.
///
/// ★ AND A SHORTER SILENCE IS KNOWN TICK BY TICK (F8-17b, ruling PH86; the step 1 plan's §3.128; FOUND by a random story with the dev cluster's numbers): in a tick in which nobody spoke the
/// computer of a new window did not speak either ([`Spoken::silent_ticks`]).
///
/// **Example.** The orchestrator is out for five seconds, and each computer pauses. A player steps out of a hull onto the
/// third planet right behind it, and the window on the planet opens in that tick. System 8's computer still stands still, and
/// its ships stand in the player's picture where they stood before the five seconds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spoken {
    /// The gateway's own tick.
    now: u64,
    /// The newest tick that somebody said, and the gateway's own tick in which it came first.
    newest: Option<(UniverseTick, u64)>,
    /// The last silence that was longer than one hold.
    silence: Option<Silence>,
    /// ★ The newest ticks in which somebody spoke, ascending, each one once: one more than the longest age that is asked for ([`WindowTuning::silent_ttl_ticks`]), as in each window.
    heard: VecDeque<UniverseTick>,
}

/// A time in which nobody spoke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Silence {
    /// The last tick before it, and the first one behind it.
    from: UniverseTick,
    to: UniverseTick,
    /// Whether it was longer than one hold by the gateway's own ticks.
    is_long: bool,
}

impl Silence {
    /// Whether nobody spoke for more than one hold behind the word of the tick `word`.
    fn is_behind(&self, word: UniverseTick, hold: u64) -> bool {
        let ticks = self.to.0.saturating_sub(self.from.max(word).0 + 1);
        (ticks > hold) | (self.is_long & (word <= self.from))
    }

    /// What is left of it where the word of the tick `at` comes late: one inside it cuts it in two, and the longer part
    /// stays. (The clock stood before that tick, because the word is of a later one than the last.)
    fn cut(self, at: UniverseTick) -> Silence {
        if (at <= self.from) | (self.to <= at) {
            return self;
        }
        let before = Silence { to: at, ..self };
        let behind = Silence {
            from: at,
            is_long: false,
            ..self
        };
        let length = |part: &Silence| (part.is_long, part.to.0 - part.from.0);
        let longer = [before, behind].into_iter().max_by_key(length);
        longer.unwrap_or(self)
    }
}

impl Spoken {
    /// The gateway counts its own tick `now`.
    pub fn is_now(&mut self, now: u64) {
        self.now = now;
    }

    /// A window heard the level of the tick `at`.
    pub fn hear(&mut self, at: UniverseTick, tuning: &WindowTuning) {
        self.remembers(at, tuning);
        let hold = tuning.hold_ttl_ticks;
        let (newest, came) = self.newest.unwrap_or((at, self.now));
        if at <= newest {
            self.silence = self.silence.map(|held| held.cut(at));
            self.newest = Some((newest, came));
            return;
        }
        let silence = Silence {
            from: newest,
            to: at,
            is_long: self.now.saturating_sub(came + 1) > hold,
        };
        let is_one = silence.is_behind(newest, hold);
        self.silence = is_one.then_some(silence).or(self.silence);
        self.newest = Some((at, self.now));
    }

    /// Somebody spoke in the tick `at`. (Each tick is said by many: the newest one stands last.)
    fn remembers(&mut self, at: UniverseTick, tuning: &WindowTuning) {
        if self.heard.back() == Some(&at) {
            return;
        }
        let i = self.heard.partition_point(|heard| *heard < at);
        if self.heard.get(i) != Some(&at) {
            self.heard.insert(i, at);
        }
        if self.heard.len() as u64 > tuning.silent_ttl_ticks + 1 {
            self.heard.pop_front();
        }
    }

    /// ★ IN HOW MANY OF THE TICKS behind the tick `word` and up to the tick `at` NOBODY SPOKE, however short each silence was (F8-17b, ruling PH86). The ticks before the oldest one that is
    /// remembered count as said: somebody spoke in more ticks since than an age can have.
    #[must_use]
    pub fn silent_ticks(&self, word: UniverseTick, at: UniverseTick) -> u64 {
        let first = self
            .heard
            .front()
            .map_or(at.0, |first| first.0.saturating_sub(1));
        let from = UniverseTick(word.0.max(first));
        let said = |up_to: UniverseTick| self.heard.partition_point(|heard| *heard <= up_to) as u64;
        let said = said(at).saturating_sub(said(from));
        at.0.saturating_sub(from.0).saturating_sub(said)
    }

    /// ★ Whether somebody said a tick more than `hold` ticks behind the tick `word` (F8-16c): the computer whose newest word that
    /// is hangs, or it is as late as one that hangs.
    #[must_use]
    pub fn is_ahead_of(&self, word: UniverseTick, hold: u64) -> bool {
        let ahead = |(newest, _): (UniverseTick, u64)| newest.0.saturating_sub(word.0) > hold;
        self.newest.is_some_and(ahead)
    }

    /// Whether nobody spoke for more than `hold` ticks in a row behind the tick `word` and before the tick `at`.
    #[must_use]
    pub fn nobody_spoke(&self, word: UniverseTick, at: UniverseTick, hold: u64) -> bool {
        self.stands_since(word, at, hold).is_some()
    }

    /// ★ The tick from which on what the word of the tick `word` says stands still in a picture of the tick `at` (F8-16c): where nobody
    /// spoke for more than `hold` ticks in a row between the two, the last tick before that, or the word's own one where it is later.
    #[must_use]
    pub fn stands_since(
        &self,
        word: UniverseTick,
        at: UniverseTick,
        hold: u64,
    ) -> Option<UniverseTick> {
        let silence = self.silence_behind(word, at, hold);
        silence.map(|silence| silence.from)
    }

    /// ★ FOR HOW MANY TICKS THE WORLD WENT ON behind the tick `word`, up to the tick `at` (F8-16c, F38): each tick but those of a silence of
    /// everybody that is longer than `hold` ticks, because nothing that paused catches that time up. (Where one computer hangs, the world of
    /// the others goes on.)
    #[must_use]
    pub fn world_ticks(&self, word: UniverseTick, at: UniverseTick, hold: u64) -> u64 {
        let silence = self.silence_behind(word, at, hold);
        let still = silence.map_or(0, |silence| silence.to.0 - silence.from.0 - 1);
        at.0.saturating_sub(word.0).saturating_sub(still)
    }

    /// The last silence of more than `hold` ticks between the ticks `word` and `at`: what is left of it behind the tick `word`.
    fn silence_behind(&self, word: UniverseTick, at: UniverseTick, hold: u64) -> Option<Silence> {
        let silence = self.silence.filter(|silence| silence.to <= at);
        let silence = silence.filter(|silence| silence.is_behind(word, hold));
        silence.map(|silence| Silence {
            from: silence.from.max(word),
            ..silence
        })
    }
}

/// ★ WHAT THE GATEWAY KNOWS BESIDE THE WORDS of a picture's own windows (F8-16a, rules 16 and 17).
#[derive(Clone, Copy)]
pub struct Beyond<'a> {
    /// When nobody spoke.
    pub spoken: &'a Spoken,
    /// ★ Where a realm was at a tick by the orchestrator's notes: in its newest stay that began up to that tick, where one is known. The
    /// orchestrator says it to each gateway in the tick in which it hands a hull over.
    pub went: &'a dyn Fn(RealmId, UniverseTick) -> Option<Went>,
    /// The pictures from which this one goes on.
    pub last: Last<'a>,
}

/// ★ THE PICTURES FROM WHICH THE NEXT ONE GOES ON (F8-16c, rule 17; in one place since F8-17b, rule (q)): the last one of each player whose next one this is, each with the realm that it was
/// drawn in. A login has none. Where none are named at all, each realm was there and somebody stood in it: so the units of the fold ask nobody.
#[derive(Clone, Copy)]
pub struct Last<'a>(pub Option<&'a [(RealmId, Arc<Composed>)]>);

impl Last<'_> {
    /// Whether `says` holds for one of them, or none are named.
    fn any(self, says: &dyn Fn(RealmId, &Composed) -> bool) -> bool {
        let holds = |(drawn_in, picture): &(RealmId, Arc<Composed>)| says(*drawn_in, picture);
        self.0.is_none_or(|pictures| pictures.iter().any(holds))
    }

    /// Whether one of them had `realm`, by no newer word than the last one of `stay`, for a next picture of the tick `at` ([`Composed::had`]). The realm in which a player was is there in that
    /// player's old picture: it is round the player.
    #[must_use]
    pub fn had(self, realm: RealmId, stay: Stay, at: UniverseTick) -> bool {
        self.any(&|drawn_in, picture| (drawn_in == realm) || picture.had(realm, stay, at))
    }

    /// Whether one of them had somebody in `realm` ([`Composed::has_somebody_in`]).
    #[must_use]
    pub fn had_somebody_in(self, realm: RealmId) -> bool {
        self.any(&|_, picture| picture.has_somebody_in(realm))
    }

    /// Each realm that one of them had at all, and each one that one of them was drawn in. None where none are named.
    #[must_use]
    pub fn realms(self) -> Option<Vec<RealmId>> {
        let pictures = self.0?.iter();
        let realms = pictures.flat_map(|(drawn_in, picture)| {
            let had = picture.realms();
            std::iter::once(*drawn_in).chain(had)
        });
        Some(realms.collect())
    }

    /// Those of `realms`, which stand in their order, that one of them had at all ([`Composed::those_of`]).
    #[must_use]
    pub fn among(self, realms: &[RealmId]) -> BTreeSet<RealmId> {
        let Some(pictures) = self.0 else {
            return realms.iter().copied().collect();
        };
        let had = pictures
            .iter()
            .flat_map(|(_, picture)| picture.those_of(realms));
        had.collect()
    }
}

/// ★ ONE STAY OF A THING IN A REALM THAT IS OVER, as the words of the realm's computer tell it (F8-16c, ruling PH83; the step 1 plan's §3.126,
/// rule 17).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stay {
    /// The realm in which the thing was.
    pub parent: RealmId,
    /// The tick of the last word about the thing, and the one of the first level behind it that names the thing no more.
    pub said: UniverseTick,
    pub out: UniverseTick,
}

/// ★ WHERE A REALM WENT, by the orchestrator's notes (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17): one stay of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Went {
    /// The realm that it was in.
    pub into: RealmId,
    /// The tick of the first note that says so. The orchestrator says a place again behind its restart and as an answer.
    pub since: UniverseTick,
}

/// ★ ALL WORDS OF ONE AUTHOR THAT A PICTURE CAN READ (F8-16a, rules 16 and 17): the ring of the author's own window, and
/// the ring of its inside that the window above it relays, one hop later. A window that opened some ticks ago knows
/// nothing before its first level, and the other ring does.
///
/// ★ AND THE RING OF EACH FURTHER WINDOW THAT HOLDS SOME (F8-17b, ruling PH86; the step 1 plan's §3.128; FOUND by a wide run of the stories): a realm that crossed two edges within a moment
/// was with three computers, and each of them relayed its words. **Example.** A shuttle takes off from a carrier beside System 7, and the carrier dives into System 7 and down to a planet. The
/// galaxy's window alone knows that the shuttle left the hangar. Before, a player on the planet lost the shuttle when the planet's computer first told of the hangar.
#[derive(Clone, Copy, Debug)]
pub struct History<'a> {
    pub own: &'a Words,
    pub relayed: Option<&'a Words>,
    /// The rings of the further windows. Only a realm that changed its computer a moment ago has one.
    pub others: &'a [&'a Words],
}

impl<'a> History<'a> {
    /// The rings beside the own one.
    fn further(self) -> impl Iterator<Item = &'a Words> {
        self.relayed.into_iter().chain(self.others.iter().copied())
    }

    /// The words on both sides of the tick `at`.
    #[must_use]
    pub fn beside(self, at: UniverseTick) -> Beside<'a> {
        let other = self.relayed.map(|relayed| relayed.sides(at));
        Beside {
            at,
            rings: [self.own.sides(at), other.unwrap_or_default()],
            words: self,
        }
    }

    /// ★ WHO LEFT THE AUTHOR'S WORDS UP TO THE TICK `until`, of those that `whom` names: by the notes of all rings. And where the own window opened
    /// behind another ring's word of that tick, everybody whom that word names: the caller knows whom the own ring names, and
    /// the others left between that word and the author's next one, whichever ring has that. (★ A window that was open at that word knows better who
    /// left since, and a note that it let go of is too old.)
    pub fn leavers<'b>(
        self,
        until: UniverseTick,
        whom: Whom<'b>,
    ) -> impl Iterator<Item = Leaver> + 'b
    where
        'a: 'b,
    {
        let rings = std::iter::once(self.own).chain(self.further());
        let noted = rings.flat_map(move |words| words.left_until(until, whom));
        let there = self.further().filter_map(move |words| {
            let there = words.at_or_before(until)?;
            let began = self.own.began.filter(|began| there.at < *began)?;
            let next = self
                .further()
                .filter_map(|words| words.next_behind(there.at));
            Some((there, next.fold(began, UniverseTick::min)))
        });
        let there = there.flat_map(move |(level, out)| {
            let (at, count) = (|i: usize| level.rows[i].realm, level.rows.len());
            let places = whom.places_in(Listed { count, at: &at }).into_iter();
            places.map(move |i| Leaver {
                last: level.rows[i],
                at: level.at,
                out,
                before: [None; 2],
            })
        });
        noted.chain(there)
    }
}

#[cfg(test)]
mod tests;
