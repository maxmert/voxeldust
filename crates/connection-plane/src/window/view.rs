//! ★ A REALM AS ONE LOOKER READS IT (the physics track's F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)).
//!
//! What a picture shows of a realm has two sides. What the realm says is the same for everybody who looks: where its children are, how they look,
//! what they say of who is in them. And some words belong to one looker alone: where the looker's own realm stands in it, whom the looker has in range,
//! and whether the realm said all that belongs to the looker's opening. [`View`] is the pair of the two: the window of the looker (`own`), and the window
//! on which the realm speaks to all (`said`).
//!
//! - ★ BOTH OR NEITHER. The two halves of one tick come in two messages, and each of them can be lost alone. A tick is there where both halves are. For a
//!   tick that lacks one of them the nearest tick that has both goes on, as where a whole level is lost. So no row is ever shown beside a place of
//!   another tick.
//! - ★ EACH QUESTION NAMES WHOSE ANSWER IT TAKES. How long a computer is silent, who left its words, and what is in one of its children: that says the
//!   realm. Who is in range, whether somebody came into it a moment ago, and whether a picture may be made at all: that says the looker's window. The fields
//!   are private, so nobody asks the wrong one.
//! - ★ THE REALM'S WORDS CAN BE OLDER THAN THE LOOKER'S WINDOW: somebody else looked before. That brings nobody into a picture, because a last word keeps
//!   whom the picture before had and nobody else ([`super::Folding::goes_on`]). It tells how a thing turns, and where one went.
//!
//! **Example.** A thousand pilots fight in System 7, all at one gateway. System 7's computer says each ship's place once in each tick. For each of the
//! thousand pilots it says beside that where the pilot's own ship stands, and which ships that pilot has in range.
//!
//! Owns: the reading of the two windows as one. Does NOT own: what came on a window ([`WindowIngest`]), and what a picture makes of it
//! ([`super::compose_in`]).

use super::*;
use crate::joined::rows_from;
use crate::words::{GoesOn, hop_gone_on};

/// What a view says for one tick: the place of the looker's realm there, and the rows of the children that move. It is made of the level of the tick `said`.
#[derive(Clone, Debug)]
pub struct Level<'a> {
    pub at: UniverseTick,
    said: UniverseTick,
    hop: Option<HopRow>,
    /// The rows as that level says them, and how each of them goes on to the tick. None where the level is of the tick itself.
    rows: &'a [RealmSnap],
    on: Option<GoesOn<'a>>,
}

/// ★ THE WHOLE ROSTER OF ONE LEVEL (S10; ★ KEPT APART by F8-15c, ruling PH83, the step 1 plan's §3.120 item 3 (e)): the
/// children that move, as the author's frame of the tick states them, then the children that did not move at that tick
/// ([`StillChildren`]). The two stand apart in the memory and are read as one.
///
/// Before, each level of each window took a copy of every child that does not move, and each copy searched all the rows
/// before it. MEASURED (release): 10 players beside 10 000 parked ships, 0.7 to 0.8 s for the frames of one tick.
///
/// A REALM THE LEVEL STATES WINS: a live row from the per-tick lane must never be shadowed by a stale static one.
///
/// **Example.** A player flies past 1 000 parked ships over a planet. The planet's frame of the tick names the player's
/// ship alone; the 1 000 rows stand once in the window, and each tick reads them there.
///
/// ★ IT HAS THE CHILDREN THAT THE LOOKER HAS IN RANGE (F8-17b, rules (n) and (q)): the realm says each one once to all. And the ones that the looker's list let go
/// of a moment ago ([`Rim`]), and the looker's own realm.
///
/// **Example.** Fifty wings of twenty pilots each fly in System 7, all at one gateway, and no wing sees another one. System 7's level of a tick names all thousand ships
/// to that gateway. The picture of one pilot has twenty of them. Before, it had all thousand, so each of the thousand clients got a thousand rows in each tick.
#[derive(Clone, Copy, Debug)]
pub struct Roster<'a> {
    pub(super) at: UniverseTick,
    /// The tick of the level that speaks for it ([`Level`]).
    pub(super) said: UniverseTick,
    pub(super) hop: Option<&'a HopRow>,
    /// The children that move, in the order of the realms, as the level says them; and how each of them goes on to the tick ([`Level`]).
    pub(super) rows: &'a [RealmSnap],
    pub(super) on: Option<GoesOn<'a>>,
    pub(super) still: &'a StillChildren,
    pub(super) range: &'a InRange,
    pub(super) rim: Rim<'a>,
}

/// ★ WHOM A LOOKER'S LIST LET GO OF A MOMENT AGO: in the last [`WindowTuning::overlap_ticks`] levels of the realm (G-RIM, F8-17b, rule (n)). The list and the
/// realm's words come on two lanes, so such a child counts as in range still: the word that comes says whether it left, or whether it is out of range.
///
/// ★ A MOMENT BEFORE THE LEVEL THAT SPEAKS FOR THE PICTURE, or behind it (rule (q); FOUND by three random stories). A picture stands on an older level than the newest one where the player's
/// own computer is late or hangs. **Example.** The player's ship says nothing for a quarter of a second, so the player's sky stands still. A freighter flies away meanwhile, and System 7's list
/// lets go of it. The freighter is in that sky. Counted from the newest level, it vanished out of a sky that stood.
///
/// **Example.** A parked freighter leaves the range of one pilot, and another pilot of the same gateway has it in range still. System 7's computer says once
/// to both who stands still there, so its next word names the freighter again. The freighter goes out of the first pilot's picture as if the other one
/// was not there: three ticks behind the list.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rim<'a> {
    /// Each realm that the list let go of, with the newest level of the looker's window then.
    let_go: &'a BTreeMap<RealmId, Option<UniverseTick>>,
    /// What the list let go of before the first level counts from this tick on: the one before that level.
    first: Option<UniverseTick>,
    /// What it let go of in this tick or later, it let go of a moment ago.
    lately: UniverseTick,
}

impl<'a> Rim<'a> {
    /// Whether the list let go of `realm` a moment ago.
    fn names(self, realm: RealmId) -> bool {
        let since = self.let_go.get(&realm);
        since.is_some_and(|since| self.is_in(*since))
    }

    /// Each realm that the list let go of a moment ago, in order. In the steady state none.
    fn realms(self) -> impl Iterator<Item = RealmId> + 'a {
        let lately = self
            .let_go
            .iter()
            .filter(move |(_, since)| self.is_in(**since));
        lately.map(|(realm, _)| *realm)
    }

    fn is_in(self, since: Option<UniverseTick>) -> bool {
        since.or(self.first) >= Some(self.lately)
    }
}

impl<'a> Roster<'a> {
    /// Where the looker's realm stands.
    #[must_use]
    pub fn hop(&self) -> Option<&'a HopRow> {
        self.hop
    }

    /// When it asks who stands still.
    fn as_of(&self) -> AsOf {
        AsOf {
            at: self.at,
            level: self.said,
        }
    }

    /// Each row once: the movers, then each still child that is not among all movers of the level. The few that a later statement
    /// ended, or that the looker's list let go of a moment ago, are looked up. No step is made for a child that is out of range ([`crate::joined`]).
    pub fn rows(&self) -> impl Iterator<Item = RealmSnap> + 'a {
        let Roster {
            at,
            rows,
            on,
            still,
            range,
            rim,
            hop,
            ..
        } = *self;
        let of = self.as_of();
        let mut rest = rows;
        let standing = still.standing(at, range).filter(move |s| {
            rest = rows_from(rest, s.realm);
            rest.first().is_none_or(|mover| mover.realm != s.realm)
        });
        let stood = still.stood(of, range);
        let stood = stood.filter(|s| row_in(rows, s.realm).is_none());
        let gone = move |realm: &RealmId| !range.lets_in(*realm) & row_in(rows, *realm).is_none();
        let gone = rim.realms().filter(gone);
        let gone = gone.filter_map(move |realm| still.row_of(realm, of));
        let own = hop.map(|hop| hop.child);
        let own = own.filter(move |own| !rim.names(*own));
        let more = rim.realms().chain(own);
        let more = more.filter(move |realm| !range.lets_in(*realm));
        let more = more.filter_map(move |realm| row_in(rows, realm));
        let here = movers_in_range(rows, range).chain(more);
        let here = here.map(move |row| in_the_tick(on, row));
        here.chain(standing).chain(stood).chain(gone)
    }

    /// Whether [`Roster::rows`] has the row of `realm`, where the author's roster names it.
    fn shows(&self, realm: RealmId) -> bool {
        let is_own = self.hop.is_some_and(|hop| hop.child == realm);
        self.range.lets_in(realm) | self.rim.names(realm) | is_own
    }

    /// The row of `realm`, if the author's roster names it: of a child that moves in range or not, because what stands in it finds its place by it.
    #[must_use]
    pub fn row_of(&self, realm: RealmId) -> Option<RealmSnap> {
        let still = || {
            let still = self.still.row_of(realm, self.as_of());
            still.filter(|_| self.range.lets_in(realm) | self.rim.names(realm))
        };
        self.mover(realm).or_else(still)
    }

    /// The row of `realm` among the children that move, in range or not.
    fn mover(&self, realm: RealmId) -> Option<RealmSnap> {
        let row = row_in(self.rows, realm);
        row.map(|row| in_the_tick(self.on, row))
    }

    /// The author's own frame, as any of its rows states it: `None` where no row of the author is held.
    #[must_use]
    pub fn frame(&self) -> Option<FrameRef> {
        let mover = self.rows.first().map(|r| r.pose.frame);
        mover.or_else(|| self.still.frame())
    }
}

/// `row` of a level as it stands in the picture's tick: gone on as `on` says, or as it is.
fn in_the_tick(on: Option<GoesOn<'_>>, row: &RealmSnap) -> RealmSnap {
    on.map_or(*row, |on| on.row(row))
}

/// ★ THE CHILDREN THAT MOVE AND THAT A LOOKER HAS IN RANGE (F8-17b, rule (q)): those of `rows` that the list names, or all of them before a list came. A name in the list is a row of the
/// picture, so the steps of the list are the picture's own ones.
fn movers_in_range<'a>(
    rows: &'a [RealmSnap],
    range: &'a InRange,
) -> impl Iterator<Item = &'a RealmSnap> + 'a {
    let all = if range.is_open() { rows } else { &[] };
    let mut rest = rows;
    let named = range.realms().filter_map(move |realm| {
        rest = rows_from(rest, realm);
        rest.first().filter(|row| row.realm == realm)
    });
    all.iter().chain(named)
}

/// What a window relays of the inside of one of its children, for one tick ([`View::relayed_of`]).
#[derive(Clone, Copy, Debug)]
pub struct Inside<'a> {
    pub child: RealmId,
    /// The tick that the inside is read as of.
    pub said: UniverseTick,
    /// The level of the inside that speaks for it, and the ring that the level stands in.
    pub level: &'a WindowLevel,
    pub words: &'a Words,
}

impl<'a> Inside<'a> {
    pub(super) fn of(child: RealmId, words: &'a Words, said: UniverseTick) -> Option<Inside<'a>> {
        let level = words.at_or_before(said);
        level.map(|level| Inside {
            child,
            said,
            level,
            words,
        })
    }
}

/// ★ ONE REALM AS ONE LOOKER READS IT (the module's head says it).
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    /// The looker's window: at each tick the place of the looker's realm, who is in range, whom the list let go of, the end of the opening.
    own: &'a WindowIngest,
    /// The window on which the realm speaks to all: at each tick the children that move, the ones that stand still, the looks, the charters, and what each
    /// child says of its inside.
    said: &'a WindowIngest,
}

impl<'a> View<'a> {
    /// The view that the looker's window `own` and the realm's window `said` make together.
    #[must_use]
    pub fn new(own: &'a WindowIngest, said: &'a WindowIngest) -> View<'a> {
        View { own, said }
    }

    /// Each tick that has both halves, the newest one first: the looker's level of it and the realm's. Both rings stand in the order of the ticks, so this is
    /// one step through the two; and most questions are about the newest ticks. (Where the looker's words ended, the realm's go on, so the walk begins with the looker's newest one.)
    fn both(self) -> impl Iterator<Item = [&'a WindowLevel; 2]> {
        let newest = self.own.newest().into_iter();
        let said = newest.flat_map(move |newest| self.said.words.back_from(newest));
        let mut own = self.own.words.from_the_newest().peekable();
        said.filter_map(move |said| {
            while own.next_if(|own| own.at > said.at).is_some() {}
            let own = own.next_if(|own| own.at == said.at);
            own.map(|own| [own, said])
        })
    }

    /// Every tick that has both halves, the newest one first (the common-tick fold's raw material).
    pub fn ticks(self) -> impl Iterator<Item = UniverseTick> + 'a {
        self.both().map(|[_, said]| said.at)
    }

    /// The newest tick that has both halves (`None` before the first one).
    #[must_use]
    pub fn newest(self) -> Option<UniverseTick> {
        self.ticks().next()
    }

    /// ★ THE TICK THAT SPEAKS FOR THE TICK `at` (F8-16a, rule 16), of those that have both halves: the newest one that is not after it. In a silence the one
    /// after the tick speaks where it is nearer than the one before, and no more than `reach` ticks off; and for a tick before the first one that one does.
    /// None where no tick has both halves. The looker's level of it and the realm's.
    ///
    /// **Example.** The galaxy's computer hangs between the ticks 373 and 400, and the pilot's own hull is late: its newest
    /// tick is 384. The picture of that tick shows the galaxy's word of tick 373, gone on by 11 ticks, and six ticks later
    /// the word of tick 400, gone back by 10. Before, the first word after the silence took the one before it away.
    fn nearest(self, at: UniverseTick, reach: u64) -> Option<[&'a WindowLevel; 2]> {
        let off = |level: &WindowLevel| level.at.0.abs_diff(at.0);
        let mut after: Option<[&WindowLevel; 2]> = None;
        for both in self.both() {
            let before = both[1];
            if before.at <= at {
                let is_nearer = |[_, after]: &[&WindowLevel; 2]| {
                    (off(after) <= reach) & (off(after) < off(before))
                };
                return after.filter(is_nearer).or(Some(both));
            }
            after = Some(both);
        }
        after
    }

    /// The tick that speaks for the tick `at`, within one hold.
    #[must_use]
    pub fn word_for(self, at: UniverseTick, tuning: &WindowTuning) -> Option<UniverseTick> {
        let level = self.nearest(at, tuning.hold_ttl_ticks);
        level.map(|[_, level]| level.at)
    }

    /// ★ WHAT THE VIEW SAYS FOR THE TICK `at` (F8-16a, rule 16): its level of that tick; where it has none, the one before
    /// it, gone on, or the one after it, gone back ([`GoesOn`]). `relayed` is what the
    /// window above relays of the same author ([`History`]). None while no tick has both halves.
    ///
    /// **Example.** The galaxy's first word round a hull is of tick 368, and the newest word of the hull's own computer is of
    /// tick 366, because its line is two ticks slower. The pilot's picture of tick 366 is whole.
    #[must_use]
    pub fn level_for(
        self,
        at: UniverseTick,
        relayed: Option<&'a Words>,
        tuning: &WindowTuning,
    ) -> Option<Level<'a>> {
        let (hold, tick_hz) = (tuning.hold_ttl_ticks, tuning.tick_hz);
        let [own, level] = self.nearest(at, hold)?;
        let said = level.at;
        let on = (said != at).then(|| GoesOn {
            beside: self.history(relayed, &[]).beside(said),
            to: at,
            hold,
            tick_hz,
        });
        let hop = own.hop.map(|hop| match on {
            Some(_) => hop_gone_on(hop, said, at, tick_hz),
            None => hop,
        });
        Some(Level {
            at,
            said,
            hop,
            rows: &level.rows,
            on,
        })
    }

    /// The whole roster of `level`, one of this view's.
    #[must_use]
    pub fn roster_of<'b>(self, level: &'b Level<'_>, tuning: &WindowTuning) -> Roster<'b>
    where
        'a: 'b,
    {
        Roster {
            at: level.at,
            said: level.said,
            hop: level.hop.as_ref(),
            rows: level.rows,
            on: level.on,
            still: &self.said.still,
            range: &self.own.range,
            rim: self.rim(level.said, tuning),
        }
    }

    /// ★ WHO CAME INTO THE REALM'S WORDS A MOMENT AGO AND WAS IN THE PICTURE BEFORE, though the looker's list does not name them (F8-17b, rule (q)): the list that comes says
    /// whether they are in range here. Each one's row as of the level of `roster`: where it flies, or where it came to rest since.
    ///
    /// **Example.** Two freighters fly side by side out of System 7, one tick behind each other. The galaxy's level names the second one, and the galaxy's list for the pilot of
    /// the first one comes two ticks behind that. The second freighter stays beside the first one for these two ticks.
    pub(super) fn who_is_back(
        self,
        roster: &Roster<'_>,
        last: Last<'_>,
        tuning: &WindowTuning,
    ) -> Vec<RealmSnap> {
        let came = self.came_lately(roster.said, tuning);
        let back = came.flat_map(|(at, came)| {
            let had = last.among(came).into_iter();
            had.filter(move |realm| self.flew_in(*realm, at))
        });
        let back: BTreeSet<RealmId> = back.collect();
        let back = back.into_iter().filter(|realm| !roster.shows(*realm));
        let rows = back.filter_map(|realm| {
            let rests = || roster.still.row_of(realm, roster.as_of());
            roster.mover(realm).or_else(rests)
        });
        rows.collect()
    }

    /// Whom the looker's list let go of a moment before the level of the tick `at`, or behind it.
    fn rim(self, at: UniverseTick, tuning: &WindowTuning) -> Rim<'a> {
        let began = self.own.words.began();
        Rim {
            let_go: &self.own.let_go,
            first: began.map(|began| UniverseTick(began.0.saturating_sub(1))),
            lately: self.said.levels_before(at, tuning.overlap_ticks),
        }
    }

    /// ★ WHO CAME INTO THE REALM'S LEVELS A MOMENT BEFORE THE TICK `at`, by the notes of them ([`Words::came_between`]): with the last [`WindowTuning::overlap_ticks`] levels up to that tick,
    /// and behind the looker's first one, because nobody came to a looker who did not see that they were not there. In the steady state nobody.
    ///
    /// ★ BY THE NOTES, AND NOT BY A LEVEL OF THE PAST (FOUND by a random story). **Example.** Another player of the gateway has the sixth planet in range and loses it for a tenth of a second.
    /// So System 8's levels name the planet, lack it and name it again. The level of a moment ago named it too, so it did not count as one that came.
    fn came_lately(
        self,
        at: UniverseTick,
        tuning: &WindowTuning,
    ) -> impl Iterator<Item = (UniverseTick, &'a [RealmId])> + 'a {
        let lately = self.said.levels_before(at, tuning.overlap_ticks);
        let began = self.own.words.began().unwrap_or_default();
        self.said.words.came_between(lately.max(began), at)
    }

    /// Whether `realm`, which the levels name since the tick `came`, was not there in the tick before.
    ///
    /// ★ ONE THAT STANDS STILL IS THERE, IN RANGE OR NOT (F8-17b, rule (n)): where it takes off it did not come. **Example.** A carrier is parked far away from a player, with a shuttle in its
    /// hangar. The hangar leaves the player's picture with the list that lets go of the carrier. Before, it stayed until the next word about all that stand still, half a second at most.
    fn flew_in(self, realm: RealmId, came: UniverseTick) -> bool {
        let before = UniverseTick(came.0.saturating_sub(1));
        !self.said.still.stood_at(realm, before)
    }

    /// The realm's words here, in `relayed`, what the window above relays of them, and in `others`, what further windows hold of them.
    pub(super) fn history<'b>(
        self,
        relayed: Option<&'b Words>,
        others: &'b [&'b Words],
    ) -> History<'b>
    where
        'a: 'b,
    {
        History {
            own: &self.said.words,
            relayed,
            others,
        }
    }

    /// ★ WHO LEFT THE AUTHOR'S WORDS, which are `history`, of those that `whom` names, up to its word for the tick `at`, or up to that tick where the word is older (F8-16a,
    /// rule 17): by the notes of all rings, and the children that stood still until a later statement named them no more. ★ Those only up to that word
    /// (F8-17b, stage S5): behind it they stand there still ([`AsOf`]).
    ///
    /// ★ ONE THAT CAME TO REST DID NOT LEAVE (F8-17b, stage S5, ruling PH83; the step 1 plan's §3.128; FOUND by two random stories with a cut line). The levels name the children
    /// that move, and one that comes to rest is a row of the still children from then on ([`StillChildren::stood_at`]). That matters where an older level speaks for the picture:
    /// a note of who left is newer than that level, so it takes the thing out. **Example.** A carrier flies out of System 7 with a player, and in that moment the galaxy's
    /// line is cut for a third of a second. So the player's pictures stand on System 7's last word about the carrier. A freighter comes to rest at a port there, and it stands in each of these
    /// pictures. Before, it was out from the fourth tick on, until the galaxy's line was back.
    ///
    /// ★ AND ONE THAT TOOK OFF DID NOT LEAVE, nor one that stands elsewhere now (the same stage, ruling PH86; FOUND by a wide run of the stories). The author names it as of that
    /// word still, so that says where it is, and the looker's list says whether it is in range. Its old berth speaks no more. **Example.** A player steps from the third planet
    /// into a freighter, and in that tick a ship takes off that is out of the freighter's range. Before, the ship stood at its berth in the player's picture for a seventh of a
    /// second more, while it flew.
    pub(super) fn who_left<'b>(
        self,
        at: UniverseTick,
        history: History<'b>,
        tuning: &WindowTuning,
        whom: Whom<'b>,
    ) -> impl Iterator<Item = Leaver> + 'b
    where
        'a: 'b,
    {
        let level = self.nearest(at, tuning.hold_ttl_ticks);
        let level = level.map(|[_, level]| level);
        let word = level.map_or(at, |level| level.at);
        let still = &self.said.still;
        let left = history.leavers(word.max(at), whom);
        let left = left.filter(move |leaver| !still.stood_at(leaver.last.realm, leaver.out));
        let stood = still.left_until(word, whom);
        left.chain(stood.filter(move |leaver| !self.is_there(leaver.last.realm, word, level)))
    }

    /// Whether the author has its child `realm` at the tick `word`, for which `level` speaks where one does: in flight, or at rest. (Whether a looker has it in range says the list alone.)
    fn is_there(self, realm: RealmId, word: UniverseTick, level: Option<&WindowLevel>) -> bool {
        let flies = level.is_some_and(|level| row_in(&level.rows, realm).is_some());
        flies || self.said.still.stood_at(realm, word)
    }

    /// Whether the author has its child `realm` by its word for the tick `at`, and that word is newer than the tick `since`, whoever has the child in range.
    pub(super) fn has_since(
        self,
        realm: RealmId,
        since: UniverseTick,
        at: UniverseTick,
        tuning: &WindowTuning,
    ) -> bool {
        let level = self.nearest(at, tuning.hold_ttl_ticks);
        let level = level.map(|[_, level]| level);
        let level = level.filter(|level| level.at > since);
        level.is_some_and(|level| self.is_there(realm, level.at, Some(level)))
    }

    /// ★ BY WHICH WORDS THE VIEW HAS its author's child `realm` at the tick `at`: the tick of its word for that one, and the word itself with
    /// those beside it, which tell the turn ([`Beside::spin_of`]). A child that stands still is in no level.
    pub(super) fn says_of(
        self,
        realm: RealmId,
        at: UniverseTick,
        relayed: Option<&'a Words>,
        tuning: &WindowTuning,
    ) -> (UniverseTick, Option<ItsWord<'a>>) {
        let level = self.nearest(at, tuning.hold_ttl_ticks);
        let level = level.map(|[_, level]| level);
        let said = level.map_or(at, |level| level.at);
        let word = level.and_then(|level| row_in(&level.rows, realm));
        let beside = |word| (word, self.history(relayed, &[]).beside(said));
        (said, word.map(beside))
    }

    /// ★ HOW MANY TICKS THE VIEW'S WORD STANDS OFF the newest one of `own`, the view of the player's own realm, where this
    /// one is a part of a picture beside it (F8-16a, rule 16): since that word `own` heard no more than
    /// [`WindowTuning::silent_ttl_ticks`] levels. (Levels, and never a silence: F8-15e part (i).) None where it is no part.
    ///
    /// ★ A NEW WINDOW MAKES NO WORD YOUNGER: each tick before the first level of `own` counts as a level. **Example.** The
    /// galaxy's computer hangs since ten seconds, and a pilot's picture let go of it. The pilot steps into a hull, whose window
    /// opened three ticks ago. The galaxy does not come back with the hull's picture, ten seconds of its old way ahead.
    ///
    /// ★ NOR OLDER (CORRECTED by F8-17b, ruling PH86; FOUND by a random story with the dev cluster's numbers): of these ticks the ones in which NOBODY spoke are none that `own` can have said
    /// ([`Spoken::silent_ticks`]). **Example.** The orchestrator is out for a moment, and the galaxy's computer is the last one that goes on. A player on the third planet steps into a freighter in
    /// that moment, and nobody looked from there before. The stars stay in the sky. Before, each of them went out for some ticks, until the galaxy's computer spoke.
    ///
    /// ★ NO WORD GOES ON OVER A SILENCE OF EVERYBODY that is longer than one hold ([`Spoken`]). So such a part is out until it
    /// speaks again, and the old picture stays meanwhile ([`ShadowScene::go_on`]).
    ///
    /// **Example.** The orchestrator is out for five seconds, and each realm pauses. A pilot's hull goes on first. The ships
    /// of System 7 stand where they stood before, until System 7's computer says where they are; they do not fly on for five
    /// seconds of their old speed and come back.
    ///
    /// ★ A WINDOW THAT IS AHEAD OF `own` goes back by its first word, for one hold at most. **Example.** A hull's own
    /// computer hangs, and System 7's goes on. The ring of System 7's window moves on with it and lets go of the hull's last
    /// tick, and System 7 stays in the pilot's picture.
    #[must_use]
    pub fn stands_off(self, own: View<'_>, spoken: &Spoken, tuning: &WindowTuning) -> Option<u64> {
        let hold = tuning.hold_ttl_ticks;
        let newest = own.newest()?;
        let word = self.word_for(newest, tuning)?;
        let ahead = word.0.saturating_sub(newest.0);
        let silent = own.silent_ticks(word, newest, spoken);
        let since = newest.0.saturating_sub(word.0 + silent);
        let stands = spoken.nobody_spoke(word, newest, hold);
        let is_part = (since <= tuning.silent_ttl_ticks) & (ahead <= hold) & !stands;
        is_part.then_some(newest.0.abs_diff(word.0))
    }

    /// ★ FOR HOW MANY OF THE TICKS behind `word` and up to `at` THE REALM SAID NOTHING (F8-16a, rule 16). The ticks before
    /// the first level that it remembers count as said: nobody knows of them. ★ But for those in which nobody at all spoke, as `spoken` knows (F8-17b, ruling PH86).
    pub(super) fn silent_ticks(self, word: UniverseTick, at: UniverseTick, spoken: &Spoken) -> u64 {
        let first = self.said.heard.front();
        let first = first.map_or(0, |first| first.0.saturating_sub(1));
        let from = word.0.max(first);
        let (after, before) = (UniverseTick(from), UniverseTick(at.0 + 1));
        let said = self.levels_between(Some(after), Some(before));
        let silent = at.0.saturating_sub(from).saturating_sub(said);
        silent + spoken.silent_ticks(word, after.min(at))
    }

    /// How many of the newest levels the realm said between the ticks `after` and `before` ([`WindowIngest::levels_between`]).
    #[must_use]
    pub fn levels_between(self, after: Option<UniverseTick>, before: Option<UniverseTick>) -> u64 {
        self.said.levels_between(after, before)
    }

    /// ★ WHETHER THE LOOKER'S WINDOW SPEAKS FOR ITSELF NOW (F8-16a, rule 15): it said all of its opening, and more levels than a new
    /// picture waits for an old one ([`WindowTuning::overlap_ticks`]). With `since`, only the levels behind that tick count.
    ///
    /// **Example.** A hull flies out of System 7 and turns back two ticks later. The window on System 7 round the hull is
    /// still open, with 23 levels of the time before. The galaxy's window shows the hull until System 7 names it again.
    #[must_use]
    pub fn is_settled(self, since: Option<UniverseTick>, tuning: &WindowTuning) -> bool {
        let heard = self.own.heard.len() as u64;
        let said = since.map_or(heard, |since| self.own.levels_after(since));
        self.confirmed(tuning) & (said > tuning.overlap_ticks)
    }

    /// ★ Whether a picture may be made of this view: a tick has both halves, and the looker's window said all that it says at its opening
    /// (F8-15e part (h), a review's finding). (A `Child(c)` window with a level IS the author's attested claim `author =
    /// parent(c)` — the chain extends only through confirmed hops, §2.6.2.)
    ///
    /// The author's levels come at each tick on one lane. What the children say of themselves, the list of the realms in
    /// range, the looks and last the still children come on another one, so the two come apart on their way. Before, a
    /// level alone was enough. A window that said one hold of levels and nothing of its still children counts too: nobody
    /// waits for good.
    ///
    /// **Example.** A pilot flies out of System 7 into the galaxy, and the gateway opens the galaxy's window. Its first
    /// level names no realm, because no star system moves. System 7 and System 8 come one tick later, with the still
    /// children. The pilot keeps the picture that they have for that tick.
    ///
    /// ★ And a tick from before the looker's first list is no tick of this view (F8-17b, rule (o); [`WindowIngest::opens`]).
    #[must_use]
    pub fn confirmed(self, tuning: &WindowTuning) -> bool {
        let is_opened = self.own.opened_at.is_some() | self.own.counts_by_its_levels(tuning);
        self.newest().is_some() & is_opened
    }

    /// Whether the looker has `realm` in range, as the realm round it says.
    #[must_use]
    pub fn has_in_range(self, realm: RealmId) -> bool {
        self.own.range.names(realm)
    }

    /// Each realm that the looker has in range, in order.
    pub(super) fn in_range(self) -> impl Iterator<Item = RealmId> + 'a {
        self.own.range.realms()
    }

    /// ★ WHETHER THE VIEW SHOWS WHO IS IN its child `realm` in a picture as of `of` (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6): the realm is in
    /// range, or it was when it left. The list of who is in range is of now, and a picture can be of a tick before (FOUND by a wide run of the
    /// stories).
    ///
    /// **Example.** A carrier flies out of System 7 with tick 317, and System 7's list names it no more. The galaxy's computer is one
    /// tick late, so a player's picture is of tick 316. The carrier is in System 7 there, with two shuttles in its hangar. Before, the
    /// hangar was empty in that picture.
    ///
    /// ★ THE LIST AND THE LEVELS COME ON TWO LANES. So a realm that the list let go of counts for some levels more
    /// ([`Rim`]): the level that comes says whether the realm left, or whether it is out of range. **Example.**
    /// System 7's list of tick 317 is here, and its level of that tick is not. The newest level still names the carrier. (In a window that is
    /// new the list can come before the first level; FOUND by a wide run of the stories.)
    ///
    /// ★ AND SO DOES ONE THAT THE LEVELS NAME SINCE A MOMENT AGO, WHERE THE PICTURE BEFORE HAD SOMEBODY IN IT (FOUND by the stories, when they asked of each
    /// ship whether an old word brought it back): the list that comes says whether it is in range. **Example.** A carrier cuts through System 9 and is
    /// back in the galaxy some ticks later. The galaxy's level names it, and the galaxy's list comes two ticks behind that. Before, the shuttle in the
    /// carrier's hangar was out for these two ticks. (In a window that is new nobody came a moment ago: its list comes with the opening.)
    ///
    /// ★ THE LEVELS NAME WHOM ANY PLAYER OF THE GATEWAY HAS IN RANGE (F8-17b, rule (o); CORRECTED with it, FOUND by the stories: the picture before was
    /// not asked). **Example.** A carrier comes near one pilot, and a second pilot of the same gateway is far away from it. The galaxy's level names the carrier
    /// for both of them. The second pilot's picture had nobody in that hangar, and it has nobody there now.
    ///
    /// ★ A MOMENT AGO IS SAID AS OF THE LEVEL THAT SPEAKS FOR THE PICTURE, and of a realm that left before that as of its last tick there ([`View::asked_as_of`]; rule (q)). So the ship and whoever is
    /// in it go by the same signs, in one picture and in the next ones of the same tick.
    #[must_use]
    pub(crate) fn shows_who_is_in(
        self,
        realm: RealmId,
        of: AsOf,
        last: Last<'_>,
        tuning: &WindowTuning,
    ) -> bool {
        crate::tally::made("a question who is in a realm");
        if self.has_in_range(realm) {
            return true;
        }
        let at = self.asked_as_of(realm, of);
        let is_new = || self.is_a_newcomer(realm, at, tuning) && last.had_somebody_in(realm);
        self.rim(at, tuning).names(realm) || is_new() || self.left_before(realm, of)
    }

    /// Whether the author has `realm` in the moment `of`: its level that speaks for it names it, or it stands still there.
    fn has(self, realm: RealmId, of: AsOf) -> bool {
        let level = self.said.words.level_at(of.level);
        let flies = level.and_then(|level| row_in(&level.rows, realm));
        flies.is_some() || self.said.still.row_of(realm, of).is_some()
    }

    /// ★ WHETHER `realm` WAS NOT WITH THE AUTHOR in some tick from `since` up to `until`, as far as the author's words know it still (F8-17b, ruling PH86; the step 1 plan's §3.128, rule (q)): what was
    /// relayed of its inside in the tick `since` is of an older stay then. One that took off, came to rest or stands at another berth since did not leave.
    ///
    /// ★ AND ONE THAT RESTS NO MORE IS NOT AWAY UNTIL A LEVEL SAYS SO (CORRECTED, FOUND by a random story whose levels come behind the words): the statement that ends its berth comes on another
    /// lane than the levels, and the first level from that tick on says where it is. While that one is on its way nobody knows, and it stands in the picture meanwhile ([`AsOf`]). **Example.** A
    /// parked carrier takes off in the moment in which a pilot flies into its star system, and System 7's levels are three ticks late. The shuttle that takes off from it a moment later is there in
    /// the pilot's first picture. Before, it came three ticks behind the carrier.
    pub(super) fn lacked_since(
        self,
        realm: RealmId,
        since: UniverseTick,
        until: UniverseTick,
    ) -> bool {
        let until = until.max(since);
        let words = &self.said.words;
        let rested = self.said.still.outs(realm, since, until);
        let next = rested.filter_map(|out| words.first_from(out));
        let next = next.filter(|next| *next <= until);
        let mut outs = words.outs(realm, since, until).chain(next);
        outs.any(|out| !self.has(realm, AsOf::tick(out)))
    }

    /// ★ AS OF WHICH TICK THE SIGNS OF `realm` ARE ASKED FOR A PICTURE AS OF `of` (F8-17b, rule (q), ruling PH83; the step 1 plan's §3.128): of the level that speaks for the picture; and where the realm
    /// left the author's words up to that one, of its last tick there. If it was in range when it left, it counts for as long as its inside is held; and if it was not, it stays out (FOUND by
    /// the stories, when they asked of each ship whether an old word brought it back).
    ///
    /// **Example.** A carrier flew out of a player's range, and its hangar leaves the player's picture a second and a half later. A shuttle that
    /// docked into it meanwhile leaves the picture with it.
    ///
    /// **Example.** A carrier is so far away that a player sees no more than its light. It flies into the next star system. Before, its
    /// shuttles were in the picture for a moment then.
    ///
    /// ★ Where nobody else at this gateway has the realm in range, the author's levels name it no more from the tick on in which the list lets go of it (rule (o)). That is no fault: its row goes
    /// three levels behind its last one, and whoever is in it goes with that row.
    ///
    /// ★ ONLY FOR AN INSIDE OF THE STAY THAT ENDED (CORRECTED with stage S5 of F8-17b, FOUND by a random story): its words began before the realm left. What a child
    /// says comes on another lane than the levels. So the first word of its next stay can be here before the level that names it again, and of that stay the list
    /// alone speaks. **Example.** A carrier dips into System 9 beside a pilot, and it comes out a light-minute away. Before, the two shuttles in its hangar stood in
    /// the pilot's sky for a tenth of a second then.
    fn asked_as_of(self, realm: RealmId, of: AsOf) -> UniverseTick {
        let began = self.inside_of(realm).and_then(Words::began);
        let out = self.said.last_out(realm, of.level);
        let is_of_that_stay = began.is_some() & (began <= out);
        let out = out.filter(|_| is_of_that_stay && !self.has(realm, of));
        out.map_or(of.level, |out| UniverseTick(out.0.saturating_sub(1)))
    }

    /// Whether `realm` flew in a moment before the tick `at` ([`View::came_lately`]).
    fn is_a_newcomer(self, realm: RealmId, at: UniverseTick, tuning: &WindowTuning) -> bool {
        let mut came = self.came_lately(at, tuning);
        came.any(|(at, came)| came.binary_search(&realm).is_ok() && self.flew_in(realm, at))
    }

    /// ★ WHETHER `realm` LEFT THE AUTHOR'S WORDS BEFORE THE LOOKER'S FIRST LEVEL, and what is relayed here of its inside is from before that level: no list
    /// ever spoke of it to this looker, so nobody knows whether it was in range, and it counts. Of one that is there in the moment `of`, or that left behind that level, the list of the
    /// looker's opening spoke.
    ///
    /// ★ CORRECTED by F8-17b (rule (n); G-OLDER-PAST 1): the age of the inside alone was asked. A ship that rests says twice a second who is in it, so its last
    /// word was older than each new window for half a second, and its hangar was shown for that long wherever it stood.
    fn left_before(self, realm: RealmId, of: AsOf) -> bool {
        let began = self.own.words.began();
        let inside = self.inside_of(realm).and_then(Words::newest);
        let is_older = inside.is_some_and(|newest| self.own.words.began_behind(Some(newest.at)));
        is_older && !self.has(realm, of) && self.said.last_out(realm, of.level) <= began
    }

    /// What the realm relays of the inside of `child`, if anything.
    #[must_use]
    pub fn inside_of(self, child: RealmId) -> Option<&'a Words> {
        self.said.insides.get(&child)
    }

    /// ★ THE INSIDE OF `child` AS OF THE TICK `said`, if the realm relays something of it. That is the picture's tick; or the one of the view's own word for that tick, where the word is of a later one
    /// (F8-16a, rule 16). So a planet and the ships round it are read of one word of their star system, also behind a silence.
    pub(super) fn relayed_of(self, child: RealmId, said: UniverseTick) -> Option<Inside<'a>> {
        let inside = self.inside_of(child);
        inside.and_then(|words| Inside::of(child, words, said))
    }

    /// Each child of which the realm relays the inside.
    pub(super) fn relayed_children(self) -> impl Iterator<Item = RealmId> + 'a {
        self.said.insides.keys().copied()
    }

    /// Whether a picture draws `realm` by this view: the looker has it in range, or its own picture came through the interior forward ([`scene_bag`]
    /// says why).
    #[must_use]
    pub fn draws(self, realm: RealmId) -> bool {
        self.has_in_range(realm) || self.said.interior_admitted.contains_key(&realm)
    }

    /// The newest look that is held here of what `realm` states of itself, if any (presence IS the draw law's gate), and when it was stated.
    #[must_use]
    pub fn look_of(self, realm: RealmId) -> Option<&'a (UniverseTick, Arc<Look>)> {
        self.said.look_of.get(&realm)
    }

    /// The newest charter that is held here of what the parent of `realm` states about it (ruling B140), if any, and when it was stated.
    #[must_use]
    pub fn charter_of(self, realm: RealmId) -> Option<&'a (UniverseTick, Arc<Look>)> {
        self.said.charter_of.get(&realm)
    }

    /// ★ What a picture reads here beside the poses was last changed at these numbers ([`crate::scene::SentScene`]): the looker's own one, and the realm's.
    #[must_use]
    pub fn looks_rev(self) -> (u64, u64) {
        (self.own.looks_rev, self.said.looks_rev)
    }
}

#[cfg(test)]
impl Rim<'_> {
    /// No list let go of anybody.
    pub(super) fn of_nobody() -> Rim<'static> {
        static NOBODY: BTreeMap<RealmId, Option<UniverseTick>> = BTreeMap::new();
        Rim {
            let_go: &NOBODY,
            first: None,
            lately: UniverseTick(0),
        }
    }
}

/// ★ ONE WINDOW THAT HOLDS BOTH HALVES, as the tests ask it: each question that needs both goes to the view of it, and the others read what the window
/// holds.
#[cfg(test)]
impl WindowIngest {
    #[must_use]
    pub(crate) fn view(&self) -> View<'_> {
        View::new(self, self)
    }

    /// ★ THIS WINDOW IN ITS TWO HALVES, the looker's and the realm's, each in a window of its own that holds nothing of the other one (F8-17b, rule (n)). A
    /// view of the two says what a view of the whole window says: G-TWO-HALVES. A question that asks the wrong half finds nothing there.
    pub(crate) fn halves(&self) -> [WindowIngest; 2] {
        let own = WindowIngest {
            words: self.words.hops_alone(),
            heard: self.heard.clone(),
            range: self.range.clone(),
            let_go: self.let_go.clone(),
            opened_at: self.opened_at,
            looks_rev: self.looks_rev,
            ..WindowIngest::default()
        };
        let said = WindowIngest {
            words: self.words.rows_alone(),
            range: InRange::default(),
            let_go: BTreeMap::new(),
            opened_at: None,
            ..self.clone()
        };
        [own, said]
    }

    pub(crate) fn confirmed(&self, tuning: &WindowTuning) -> bool {
        self.both_ways(|view| view.confirmed(tuning))
    }

    pub(crate) fn is_settled(&self, since: Option<UniverseTick>, tuning: &WindowTuning) -> bool {
        self.both_ways(|view| view.is_settled(since, tuning))
    }

    pub(crate) fn level_for<'a>(
        &'a self,
        at: UniverseTick,
        relayed: Option<&'a Words>,
        tuning: &WindowTuning,
    ) -> Option<Level<'a>> {
        self.view().level_for(at, relayed, tuning)
    }

    pub(crate) fn roster_of<'a>(
        &'a self,
        level: &'a Level<'_>,
        tuning: &WindowTuning,
    ) -> Roster<'a> {
        self.view().roster_of(level, tuning)
    }

    /// The whole roster at the tick `at`, if the ring retains it.
    pub(crate) fn roster_at(&self, at: UniverseTick) -> Option<Roster<'_>> {
        self.level_at(at).map(|level| Roster {
            at,
            said: at,
            hop: level.hop.as_ref(),
            rows: &level.rows,
            on: None,
            still: &self.still,
            range: &self.range,
            rim: Rim::of_nobody(),
        })
    }

    /// The level stamped exactly `at`, if the ring retains it.
    pub(crate) fn level_at(&self, at: UniverseTick) -> Option<&WindowLevel> {
        self.words.level_at(at)
    }

    pub(crate) fn word_for(&self, at: UniverseTick, tuning: &WindowTuning) -> Option<UniverseTick> {
        self.both_ways(|view| view.word_for(at, tuning))
    }

    pub(crate) fn stands_off(
        &self,
        own: &WindowIngest,
        spoken: &Spoken,
        tuning: &WindowTuning,
    ) -> Option<u64> {
        let [hops, rows] = own.halves();
        let parted = View::new(&hops, &rows);
        let whole = self.view().stands_off(own.view(), spoken, tuning);
        let halves = self.both_ways(|view| view.stands_off(parted, spoken, tuning));
        assert_eq!(halves, whole, "[G-TWO-HALVES]");
        whole
    }

    /// What `asks` says of the view of this window; and it says the same of the view of its two halves.
    pub(crate) fn both_ways<T: PartialEq + std::fmt::Debug>(
        &self,
        asks: impl Fn(View<'_>) -> T,
    ) -> T {
        let [own, said] = self.halves();
        let whole = asks(self.view());
        let halves = crate::tally::uncounted(|| asks(View::new(&own, &said)));
        assert_eq!(halves, whole, "[G-TWO-HALVES]");
        whole
    }

    /// The inside of `child` as a picture of the tick `t` reads it.
    pub(crate) fn relayed_of(
        &self,
        child: RealmId,
        t: UniverseTick,
        tuning: &WindowTuning,
    ) -> Option<Inside<'_>> {
        let said = self.word_for(t, tuning).unwrap_or(t);
        self.view().relayed_of(child, said.max(t))
    }

    /// Every tick that is held, the oldest one first.
    pub(crate) fn ticks(&self) -> impl Iterator<Item = UniverseTick> {
        let ticks: BTreeSet<UniverseTick> = self.view().ticks().collect();
        ticks.into_iter()
    }

    pub(crate) fn inside_of(&self, child: RealmId) -> Option<&Words> {
        self.view().inside_of(child)
    }

    /// The tick and the rows of the inside of `child` as it is read for the tick `t`.
    pub(crate) fn relay_level_at(
        &self,
        child: RealmId,
        t: UniverseTick,
    ) -> Option<(UniverseTick, &[RealmSnap])> {
        let level = self.inside_of(child)?.at_or_before(t);
        level.map(|level| (level.at, level.rows.as_slice()))
    }

    /// Each child whose inside is relayed here.
    pub(crate) fn relayed_children(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.insides.keys().copied()
    }

    /// The bag of the newest look that is stated of `subject`, of its newest marker, of its newest charter.
    pub(crate) fn look_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.look_of.get(&subject).map(|(_, look)| look.bag())
    }

    pub(crate) fn marker_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.marker_of.get(&subject).map(|(_, look)| look.bag())
    }

    pub(crate) fn charter_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.charter_of.get(&subject).map(|(_, look)| look.bag())
    }

    /// Whether the picture of `subject` came through the interior forward.
    pub(crate) fn interior_admitted(&self, subject: RealmId) -> bool {
        self.interior_admitted.contains_key(&subject)
    }

    pub(crate) fn range(&self) -> &InRange {
        &self.range
    }

    pub(crate) fn looks_rev(&self) -> u64 {
        self.looks_rev
    }
}

/// ★ THE GATES OF A VIEW WHOSE TWO WINDOWS HEARD DIFFERENT THINGS (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)). The fold's own tests ask each
/// question of whole windows and of their halves (G-TWO-HALVES), and there both halves heard the same ticks.
#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::rng::SplitMix64;

    const SYSTEM: FrameRef = FrameRef::SystemSpace { system_seed: 7 };
    /// The realm of the looker, and a carrier with a hangar.
    const HULL: RealmId = RealmId::Planet(1);
    const CARRIER: RealmId = RealmId::Planet(5);

    /// A beat of two ticks: one hold is five ticks, and what is a moment ago is three levels.
    fn tuning() -> WindowTuning {
        WindowTuning::derive(2, 20)
    }

    /// Where a thing that flies two metres a tick stands at the tick `at`, and how fast that is.
    fn flies(at: u64) -> (DVec3, DVec3) {
        let along = |way: f64| DVec3::new(way, 0.0, 0.0);
        (along(2.0 * at as f64), along(40.0))
    }

    fn hears_level(window: &mut WindowIngest, at: u64, hop: Option<HopRow>, rows: Vec<RealmSnap>) {
        let at = UniverseTick(at);
        let level = WindowLevel { at, hop, rows };
        assert_eq!(window.ingest_frame(level, &tuning()), Ingested::Applied);
    }

    /// What System 7's computer says to all at each tick of `ticks`: the realms that `names` gives for it fly there.
    fn says(
        ticks: impl IntoIterator<Item = u64>,
        names: impl Fn(u64) -> Vec<RealmId>,
    ) -> WindowIngest {
        let mut said = WindowIngest::of(WindowScope::Occupants);
        for at in ticks {
            let (place, vel) = flies(at);
            let row = |realm| RealmSnap {
                realm,
                frame: SYSTEM,
                pose: StampedPose {
                    vel,
                    ..StampedPose::at_rest(SYSTEM, place, UniverseTick(at))
                },
            };
            let rows = names(at).into_iter().map(row);
            hears_level(&mut said, at, None, rows.collect());
        }
        said
    }

    /// What it says to the looker alone at each tick of `ticks`: where the hull stands.
    fn tells(ticks: impl IntoIterator<Item = u64>) -> WindowIngest {
        let mut own = WindowIngest::default();
        ticks.into_iter().for_each(|at| tell(&mut own, at));
        own
    }

    fn tell(own: &mut WindowIngest, at: u64) {
        let (place, vel) = flies(at);
        let hop = HopRow {
            child: HULL,
            placement: FramePlacement::moving(place, vel),
        };
        hears_level(own, at, Some(hop), Vec::new());
    }

    /// Whether `view` shows who is in `realm` in its picture of the tick `at`, behind the pictures of `last`.
    fn shows_inside(view: View<'_>, realm: RealmId, at: u64, last: Last<'_>) -> bool {
        let at = UniverseTick(at);
        let level = view.word_for(at, &tuning()).unwrap_or(at);
        view.shows_who_is_in(realm, AsOf { at, level }, last, &tuning())
    }

    /// What it says to all of the ships that are parked there.
    fn parks(ships: &[RealmId], at: u64) -> Vec<RealmSnap> {
        let ships = ships.iter().map(|realm| RealmSnap {
            realm: *realm,
            frame: SYSTEM,
            pose: StampedPose::at_rest(SYSTEM, DVec3::ZERO, UniverseTick(at)),
        });
        ships.collect()
    }

    /// ★ G-NEAREST-WORD (F8-16a, rule 16; written before its run): System 7 says the ticks 96 to 100 and then 112, of which the window holds 99, 100 and 112.
    /// The word that speaks for a tick is the one before it, until the next one is nearer and no more than the reach away; before the first
    /// word the first one does.
    #[test]
    fn g_nearest_word_the_next_one_speaks_where_it_is_nearer() {
        let ticks = || (96..=100).chain([112]);
        let (own, said) = (tells(ticks()), says(ticks(), |_| vec![CARRIER]));
        let speaks = |at: u64, reach: u64| {
            let tuning = WindowTuning {
                hold_ttl_ticks: reach,
                ..tuning()
            };
            let word = View::new(&own, &said).word_for(UniverseTick(at), &tuning);
            word.map(|word| word.0)
        };
        let ticks = [90, 99, 100, 105, 106, 107, 109, 112, 120];
        let near = [99, 99, 100, 100, 100, 112, 112, 112, 112].map(Some);
        assert_eq!(ticks.map(|at| speaks(at, 5)), near);
        let far = [99, 99, 100, 100, 100, 100, 112, 112, 112].map(Some);
        assert_eq!(ticks.map(|at| speaks(at, 3)), far);
        let alike = [105, 106, 107].map(|at| speaks(at, 6));
        assert_eq!(
            alike,
            [100, 100, 112].map(Some),
            "of two that are alike near the older one"
        );
    }

    /// ★ G-BROKEN-WAY (F8-17b, rule (n), ruling PH83; the step 1 plan's §3.128; FOUND by the gate of the ships that come to rest behind a broken way; written before the cure):
    /// WHAT A REALM SAYS TO ALL IS HELD FOR AS LONG AS A PICTURE CAN STAND ON IT. The looker's ship flew out of System 7 with tick 101, so the looker's half ends with tick 100.
    /// No computer says yet where that ship is now. System 7's computer goes on to say where its ships are, and so does the one of the looker's ship.
    /// 1. For two holds, ten ticks here, System 7 is a part of each picture, by the word of tick 100. Then it is none. PREDICTED on the text before: FAILS at tick 107, from which
    ///    on the realm's ring has tick 100 no more.
    /// 2. Both halves go on from that one word. A carrier speeds up with tick 101, and it stands where it would stand without that. So what moves the looker's ship and the carrier
    ///    alike, as the pull of a planet does, moves nothing between the two.
    /// 3. The looker's half holds the words of one hold and two more, however long it hears. The realm's half holds those of two silences and one more.
    ///
    /// **Example.** A carrier flies out of System 7 with a player, and the galaxy's line is cut for a second and a half. The player sees System 7's planets and ships behind the
    /// carrier all the time. Before, all of them were gone after one second, until the galaxy's line was back.
    #[test]
    fn g_broken_way_a_realms_words_are_held_while_a_picture_stands_on_them() {
        let own = tells(90..=100);
        let mut said = says(90..=100, |_| vec![HULL, CARRIER]);
        let mut spoken = Spoken::default();
        (90..=100).for_each(|at| spoken.hear(UniverseTick(at), &tuning()));
        // 1. and 2.
        for at in 101..=112 {
            let t = UniverseTick(at);
            let (place, vel) = flies(at);
            let faster = DVec3::new(500.0 * (at - 100) as f64, 0.0, 0.0);
            let carrier = RealmSnap {
                realm: CARRIER,
                frame: SYSTEM,
                pose: StampedPose {
                    vel,
                    ..StampedPose::at_rest(SYSTEM, place + faster, t)
                },
            };
            hears_level(&mut said, at, None, vec![carrier]);
            spoken.hear(t, &tuning());
            let ship = says(90..=at, |_| Vec::new());
            let view = View::new(&own, &said);
            let off = view.stands_off(View::new(&ship, &ship), &spoken, &tuning());
            let is_part = at <= 110;
            assert_eq!(off, is_part.then_some(at - 100), "tick {at}");
            let level = view.level_for(t, None, &tuning());
            let level = level.expect("the word of tick 100 is held");
            let roster = view.roster_of(&level, &tuning());
            let hop = roster.hop().expect("where the looker's ship is");
            let row = roster.row_of(CARRIER).expect("where the carrier is");
            let ship = LatticePos::at(hop.placement.origin_cell, hop.placement.origin);
            for stands in [ship, row.pose.pos] {
                let stands = stands.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
                let off_m = stands.distance(place);
                assert!(off_m < 1.0e-9, "tick {at}: {off_m} m off");
            }
        }
        // 3.
        let (own, said) = (tells(1..=200), says(1..=200, |_| vec![CARRIER]));
        let held = [&own, &said].map(|half| half.words.ticks().count());
        assert_eq!(held, [7, 22]);
    }

    /// ★ G-BOTH-OR-NEITHER (written before its run): the two halves of a tick come in two messages, and each of them can be lost alone. PREDICTED: PASSES; it
    /// FAILS where a tick counts by one half, or where a row stands beside a place of another tick.
    /// - The looker's half lacks tick 102, the realm's half tick 101. A picture has the ticks 100 and 103, and each tick beside them goes on from
    ///   the nearer one: the hull's place and the carrier's row alike.
    /// - Where one half never came, nothing is there, and no picture is made.
    ///
    /// **Example.** A pilot flies beside a carrier over a line that loses frames. In tick 101 the word comes where the pilot's own ship stands, and the word
    /// about the carrier is lost. The carrier does not jump beside the pilot's ship: both stand as tick 100 says, one tick on.
    #[test]
    fn g_both_or_neither_a_tick_is_there_where_both_its_halves_are() {
        let own = tells([100, 101, 103, 104]);
        let said = says([100, 102, 103, 105], |_| vec![CARRIER]);
        let view = View::new(&own, &said);
        let ticks = |view: View<'_>| view.ticks().map(|at| at.0).collect::<Vec<_>>();
        let newest = view.newest().map(|at| at.0);
        assert_eq!((ticks(view), newest), (vec![103, 100], Some(103)));
        let word = |at: u64| view.word_for(UniverseTick(at), &tuning()).map(|at| at.0);
        let words = [98, 100, 101, 102, 103, 104, 105].map(word);
        assert_eq!(words, [100, 100, 100, 103, 103, 103, 103].map(Some));
        for at in 99..=106 {
            let level = view.level_for(UniverseTick(at), None, &tuning());
            let level = level.expect("two ticks have both halves");
            let roster = view.roster_of(&level, &tuning());
            let hop = roster.hop().expect("the looker's half");
            let row = roster.row_of(CARRIER).expect("the realm's half");
            assert_eq!((level.at.0, row.pose.universe_tick.0), (at, at));
            let place = LatticePos::at(hop.placement.origin_cell, hop.placement.origin);
            let off = [place, row.pose.pos].map(|stands| {
                let stands = stands.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
                stands.distance(flies(at).0)
            });
            assert!(off.iter().all(|off| *off < 1.0e-9), "tick {at}: {off:?}");
        }
        let nothing = WindowIngest::default();
        for view in [View::new(&own, &nothing), View::new(&nothing, &said)] {
            assert_eq!((ticks(view), view.newest()), (vec![], None));
            let level = view.level_for(UniverseTick(100), None, &tuning());
            assert_eq!(level.map(|level| level.at), None);
        }
        let mut opened = tells(95..=104);
        opened.ingest_whole_roster(Vec::new(), UniverseTick(95));
        let counts = [&nothing, &said].map(|said| View::new(&opened, said).confirmed(&tuning()));
        assert_eq!(counts, [false, true]);
    }

    /// ★ G-FIRST-LIST (F8-17b, rule (o), ruling PH83; the step 1 plan's §3.128; written before the cure): A LOOKER'S WINDOW COUNTS FROM THE TICK OF ITS FIRST LIST
    /// ON. A pilot of this gateway looks out of a ship in System 7 all the time. Now a player comes who drifts in System 7 itself, so each tick that the realm says is a
    /// tick of that player's window. System 7's computer makes the player's first list in tick 103, and the carrier is in it, which nobody else here has in range. So
    /// the levels name the carrier from tick 103 on. The list is here before that level.
    /// - No picture is made before tick 103 is here. PREDICTED on the text before: FAILS: one is made of tick 102, which lacks the carrier.
    /// - Then the window has tick 103 and none before it, also where a level of tick 102 comes later.
    /// - A window that said one hold of levels before counts by them already. It keeps them when the end of its opening comes.
    /// - Of a level of tick 102 that comes in two parts the first one waits when the list is here. It waits no more then: its tick is none of the window's. (ADDED: a
    ///   mutation of that line failed nowhere.)
    ///
    /// **Example.** A player steps out of a ship into the galaxy, beside a freighter that no other pilot of the gateway has in range. The player's picture in the galaxy
    /// takes the place of the one in the ship when it has the freighter.
    #[test]
    fn g_first_list_a_lookers_window_counts_from_the_tick_of_its_first_list_on() {
        let names = |at: u64| match at {
            103.. => vec![HULL, CARRIER],
            _ => vec![HULL],
        };
        let mut said = says(90..=102, names);
        let drifts = |ticks: std::ops::RangeInclusive<u64>| {
            let mut own = WindowIngest::default();
            ticks.for_each(|at| own.passes(UniverseTick(at), &tuning()));
            own.ingest_membership(&[HULL, CARRIER], &[]);
            own.ingest_static_rows(Vec::new(), UniverseTick(103), &tuning());
            own
        };
        let reads = |own: &WindowIngest, said: &WindowIngest| {
            let view = View::new(own, said);
            let ticks: Vec<u64> = view.ticks().map(|at| at.0).collect();
            (view.confirmed(&tuning()), ticks)
        };
        let mut own = drifts(101..=102);
        assert_eq!(reads(&own, &said), (false, vec![]));
        let carrier = says([103], names);
        let level = carrier
            .words
            .level_at(UniverseTick(103))
            .expect("said above");
        assert_eq!(
            said.ingest_frame(level.clone(), &tuning()),
            Ingested::Applied
        );
        for at in [103, 102] {
            own.passes(UniverseTick(at), &tuning());
            assert_eq!(reads(&own, &said), (true, vec![103]), "tick {at} comes");
        }
        let own = drifts(97..=102);
        assert_eq!(reads(&own, &said), (true, (97..=102).rev().collect()));
        let waits = |at: u64| {
            let mut new = WindowIngest::default();
            let part = says([at], names).words.level_at(UniverseTick(at)).cloned();
            let part = part.expect("said above");
            let is_heard = new.ingest_part(part, 0, 2, &tuning());
            assert_eq!(is_heard, Ingested::Partial);
            new.ingest_static_rows(Vec::new(), UniverseTick(103), &tuning());
            new.awaiting_part()
        };
        assert_eq!([102, 103].map(waits), [false, true]);
    }

    /// ★ G-LOOKER-BEGINS (written before its run): somebody of this gateway looks at System 7 since tick 90, and the next one comes later. The realm's words
    /// are older than the second one's window, and no question about THAT ONE'S beginning is answered by them. PREDICTED: PASSES; it FAILS where one
    /// of them asks the realm's half.
    /// - A carrier flew in with tick 98. Who looks since tick 90 heard that it came a moment ago, so its hangar is shown until the list says whether
    ///   the carrier is in range, where the picture before had somebody in it. Who looks since tick 99 or 100 has a list from the opening on, and it does not
    ///   name the carrier. (CORRECTED with G-OLDER-PAST 1: for the one since tick 100 the hangar was shown, because the carrier's last word was of tick 99.)
    /// - A picture waits for the end of the looker's own opening, or for one hold of the looker's own levels. The realm's opening ended long ago.
    /// - Whom the list let go of before the looker's first level counts from that level on, for a moment.
    /// - One that left the realm a moment after the list let go of it was in range when it left. The realm's notes say when that was.
    /// - A carrier that is parked there all the time did not come a moment ago, whether the list names it or not. (On the text before that rule this line FAILED.)
    /// - ★ A carrier left before the looker's first level, so nobody knows whether it was in range, and its hangar is shown. The looker's own ship flies out of System 7 with tick 101,
    ///   so each picture stands on the word of tick 100. The carrier is back with that tick 101 and leaves again with tick 103. That says nothing of tick 100, and the hangar stays.
    ///   (ADDED when a control stayed green that asks for the carrier's newest way out; written before its run. PREDICTED: PASSES.)
    #[test]
    fn g_looker_begins_an_older_word_of_the_realm_makes_no_looker_older() {
        // (What the carrier says of its hangar at the tick `at`, in which it is there: RESTATED with stage S5, one word of tick 99 stood for all of them.)
        let hangar = |said: &mut WindowIngest, at: u64| {
            assert!(said.ingest_relay_level(CARRIER, UniverseTick(at), vec![], &tuning()));
            said.ingest_whole_roster(Vec::new(), UniverseTick(90));
        };
        let since = |first: u64| {
            let mut own = tells(first..=100);
            own.ingest_membership(&[HULL], &[]);
            own
        };
        let shows = |own: &WindowIngest, said: &WindowIngest| {
            shows_inside(View::new(own, said), CARRIER, 100, Last(None))
        };
        let mut comes = says(90..=100, |at| match at {
            98.. => vec![HULL, CARRIER],
            _ => vec![HULL],
        });
        hangar(&mut comes, 99);
        let shown = [90, 99, 100].map(|first| shows(&since(first), &comes));
        assert_eq!(shown, [true, false, false]);

        let counts = |own: &WindowIngest, behind: Option<u64>| {
            let view = View::new(own, &comes);
            let settled = view.is_settled(behind.map(UniverseTick), &tuning());
            [view.confirmed(&tuning()), settled]
        };
        let mut new = since(99);
        assert_eq!(counts(&new, None), [false, false]);
        new.ingest_whole_roster(Vec::new(), UniverseTick(100));
        assert_eq!(counts(&new, None), [true, false]);
        assert_eq!(counts(&new, Some(95)), [true, false]);
        assert_eq!(counts(&since(95), None), [true, true]);
        assert_eq!(counts(&since(95), Some(96)), [true, true]);
        assert_eq!(counts(&since(95), Some(97)), [true, false]);

        // The carrier flies there all the time, and the list lets go of it behind the level `last`, or before each level.
        let mut there = says(90..=100, |_| vec![HULL, CARRIER]);
        hangar(&mut there, 99);
        let let_go = |first: u64, last: Option<u64>| {
            let mut own = WindowIngest::default();
            own.ingest_membership(&[HULL, CARRIER], &[]);
            let heard = last.map_or(first, |last| last + 1);
            (first..heard).for_each(|at| tell(&mut own, at));
            own.ingest_membership(&[], &[CARRIER]);
            (heard..=100).for_each(|at| tell(&mut own, at));
            own
        };
        let shown = [96, 98].map(|first| shows(&let_go(first, None), &there));
        assert_eq!(shown, [false, true]);
        let shown = [96, 97].map(|last| shows(&let_go(90, Some(last)), &there));
        assert_eq!(shown, [false, true]);
        // It leaves System 7 with tick 96.
        let mut leaves = says(90..=100, |at| match at {
            96.. => vec![HULL],
            _ => vec![HULL, CARRIER],
        });
        hangar(&mut leaves, 95);
        let shown = [91, 92, 94].map(|last| shows(&let_go(90, Some(last)), &leaves));
        assert_eq!(shown, [false, true, true]);
        // It left with tick 92, came back, and leaves again with tick 96: the last time counts. (Where the picture before had somebody in it, it counts as one that came
        // back a moment before it left. RESTATED by stage S6, rule (q).)
        let mut twice = says(90..=100, |at| match at {
            92 | 93 | 96.. => vec![HULL],
            _ => vec![HULL, CARRIER],
        });
        hangar(&mut twice, 95);
        let nobody = [(HULL, Arc::new(Composed::default()))];
        let behind = |last: u64, before: Last<'_>| {
            let own = let_go(90, Some(last));
            shows_inside(View::new(&own, &twice), CARRIER, 100, before)
        };
        let shown = [91, 92].map(|last| behind(last, Last(Some(&nobody))));
        assert_eq!(shown, [false, true]);
        assert!(behind(91, Last(None)));
        // It left with tick 94, before the first level of the looker. It is back for the ticks 101 and 102, and the picture stands on tick 100.
        let own = since(96);
        let stands = |newest: u64| {
            let mut dips = says(90..=newest, |at| match at {
                94..=100 | 103.. => vec![HULL],
                _ => vec![HULL, CARRIER],
            });
            hangar(&mut dips, 93);
            shows_inside(View::new(&own, &dips), CARRIER, newest, Last(Some(&nobody)))
        };
        let stands: Vec<bool> = (100..=104).map(stands).collect();
        assert_eq!(stands, [true; 5]);
        // It stands still in System 7 since tick 90, and flies off with tick 96.
        let mut parked = says(90..=100, |_| vec![HULL]);
        hangar(&mut parked, 95);
        parked.ingest_whole_roster(parks(&[CARRIER], 90), UniverseTick(90));
        assert!(!shows(&since(90), &parked));
        let mut near = since(90);
        near.ingest_membership(&[CARRIER], &[]);
        assert!(shows(&near, &parked));
        parked.ingest_whole_roster(Vec::new(), UniverseTick(96));
        let shown = [91, 92].map(|last| shows(&let_go(90, Some(last)), &parked));
        assert_eq!(shown, [false, true]);
        // Whom the list let go of is known for as long as the words know who left them, and no longer.
        let mut own = let_go(90, Some(92));
        let known = (101..=112).map(|at| {
            tell(&mut own, at);
            own.let_go.len()
        });
        let known: Vec<usize> = known.collect();
        assert_eq!(known, [vec![1; 11], vec![0]].concat());
    }

    /// Where a ship of the random star system is ([`Traffic`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Stands {
        Away,
        Flies,
        Parks,
        Docks,
    }

    /// A star system in which ships fly, park, dock into a carrier, take off, leave and come, each one for some ticks at a time, from the tick `FIRST` on. The
    /// carrier flies and parks there too, and it is away now and then.
    struct Traffic {
        ships: Vec<(RealmId, Vec<Stands>)>,
        /// Whom the looker can have in range.
        near: BTreeSet<RealmId>,
    }

    impl Traffic {
        const FIRST: u64 = 60;
        const COMES: u64 = 95;
        const LAST: u64 = 108;

        fn of(draw: u64) -> Traffic {
            let mut dice = SplitMix64::new(draw);
            let mut roll = |sides: u64| dice.next_u64() % sides;
            let mut near = BTreeSet::new();
            let ships = [2, 3, 4, 5, 6, 7].map(RealmId::Planet).map(|ship| {
                near.extend((roll(3) > 0).then_some(ship));
                let all = [Stands::Away, Stands::Flies, Stands::Parks, Stands::Docks];
                let kinds = if ship == CARRIER { 3 } else { 4 };
                let mut days = Vec::new();
                while days.len() as u64 <= Self::LAST - Self::FIRST {
                    let (what, ticks) = (all[roll(kinds) as usize], 1 + roll(14));
                    days.extend((0..ticks).map(|_| what));
                }
                (ship, days)
            });
            Traffic {
                ships: ships.to_vec(),
                near,
            }
        }

        fn who(&self, at: u64, what: Stands) -> impl Iterator<Item = RealmId> + '_ {
            let day = (at - Self::FIRST) as usize;
            let there = self.ships.iter().filter(move |(_, days)| days[day] == what);
            there.map(|(ship, _)| *ship)
        }

        /// The rows of those who are `what` at the tick `at`: a ship that flies goes two metres a tick, each other one rests. Those who dock are told in the
        /// carrier's own frame.
        fn rows(&self, at: u64, what: Stands) -> Vec<RealmSnap> {
            let tail = match what {
                Stands::Docks => FrameRef::PlanetCentered { planet_seed: 5 },
                _ => SYSTEM,
            };
            let row = |realm: RealmId| {
                let (gone, vel) = flies(at);
                let (gone, vel) = match what {
                    Stands::Flies => (gone, vel),
                    _ => (DVec3::ZERO, DVec3::ZERO),
                };
                let out = self.ships.iter().position(|(ship, _)| *ship == realm);
                let out = DVec3::Y * (10.0 + 10.0 * out.expect("a ship of the traffic") as f64);
                RealmSnap {
                    realm,
                    frame: SYSTEM,
                    pose: StampedPose {
                        vel,
                        ..StampedPose::at_rest(tail, gone + out, UniverseTick(at))
                    },
                }
            };
            self.who(at, what).map(row).collect()
        }

        /// Whom the looker has in range at the tick `at`: those of the near ones who are in System 7 itself.
        fn list(&self, at: u64) -> BTreeSet<RealmId> {
            let there = self.who(at, Stands::Flies);
            let there = there.chain(self.who(at, Stands::Parks));
            there.filter(|ship| self.near.contains(ship)).collect()
        }

        fn has_the_carrier(&self, at: u64) -> bool {
            let mut there = self.who(at, Stands::Flies);
            there.any(|ship| ship == CARRIER)
                || self.who(at, Stands::Parks).any(|ship| ship == CARRIER)
        }

        /// What System 7's computer says to all, tick by tick up to `last`, to a gateway that asks since the tick `first`: who flies at each tick; who stands still,
        /// where that changed; and the carrier's word of its hangar, which comes once in two ticks and where it changed. One who asks hears the last word of
        /// each kind at once.
        fn says(&self, first: u64, last: u64) -> WindowIngest {
            let mut said = WindowIngest::of(WindowScope::Occupants);
            let mut hangar: Option<(u64, Vec<RealmSnap>)> = None;
            for at in Self::FIRST..=last {
                let hears = at >= first;
                if hears {
                    // (The level names each child that moves: the looker's own hull too.)
                    let (place, vel) = flies(at);
                    let hull = RealmSnap {
                        realm: HULL,
                        frame: SYSTEM,
                        pose: StampedPose {
                            vel,
                            ..StampedPose::at_rest(SYSTEM, place, UniverseTick(at))
                        },
                    };
                    let mut movers = vec![hull];
                    movers.extend(self.rows(at, Stands::Flies));
                    hears_level(&mut said, at, None, movers);
                }
                let word = self.rows(at, Stands::Docks);
                let names = |rows: &[RealmSnap]| rows.iter().map(|r| r.realm).collect::<Vec<_>>();
                let is_new = hangar.as_ref().is_none_or(|(before, held)| {
                    (at >= before + 2) | (names(held) != names(&word))
                });
                if is_new {
                    hangar = Some((at, word));
                }
                let (when, rows) = hangar.clone().expect("the carrier said a word");
                if hears & self.has_the_carrier(at) & (is_new | (at == first)) {
                    let when = UniverseTick(when);
                    assert!(said.ingest_relay_level(CARRIER, when, rows, &tuning()));
                }
                let parked = self.rows(at, Stands::Parks);
                let before = self.who(at.max(Self::FIRST + 1) - 1, Stands::Parks);
                let changed = !before.eq(parked.iter().map(|row| row.realm));
                if hears & (changed | (at == first)) {
                    said.ingest_whole_roster(parked, UniverseTick(at));
                }
            }
            said
        }

        /// What it says to the looker who comes with the tick `COMES`: where the looker's hull stands, who came into its range and who left it, the end of the opening.
        fn tells(&self, last: u64) -> WindowIngest {
            let mut own = WindowIngest::default();
            let mut held = BTreeSet::new();
            for at in Self::COMES..=last {
                tell(&mut own, at);
                let list = self.list(at);
                let came: Vec<RealmId> = list.difference(&held).copied().collect();
                let left: Vec<RealmId> = held.difference(&list).copied().collect();
                if (at == Self::COMES) | !came.is_empty() | !left.is_empty() {
                    own.ingest_membership(&came, &left);
                }
                if at == Self::COMES {
                    own.ingest_whole_roster(Vec::new(), UniverseTick(at));
                }
                held = list;
            }
            own
        }

        /// Where `ship` was at the tick `at` by the orchestrator's notes.
        fn went(&self, ship: RealmId, at: UniverseTick) -> Option<Went> {
            let (_, days) = self.ships.iter().find(|(of, _)| *of == ship)?;
            let into = |what: Stands| match what {
                Stands::Away => RealmId::Galaxy(1),
                Stands::Docks => CARRIER,
                Stands::Flies | Stands::Parks => RealmId::System(7),
            };
            let day = at.0.checked_sub(Self::FIRST)? as usize;
            let here = into(*days.get(day)?);
            let since = (0..=day).rev().take_while(|k| into(days[*k]) == here);
            let since = since.last().unwrap_or(day);
            Some(Went {
                into: here,
                since: UniverseTick(Self::FIRST + since as u64),
            })
        }
    }

    /// ★ G-OLDER-PAST 2 (F8-17b, rule (n), ruling PH83; the step 1 plan's §3.128; written before its run): WHAT A REALM SAID BEFORE A LOOKER CAME CHANGES NO PICTURE
    /// THAT GOES ON FROM NONE. A looker comes to System 7 with tick 95. At one gateway System 7 speaks since tick 60, because somebody else looked before; at the
    /// other one it begins with the looker. The first picture of the looker is of a tick from 95 to 100, and each later one goes on from the one before. PREDICTED:
    /// the two gateways' pictures are the same at each tick, in 400 random star systems.
    ///
    /// **Example.** A shuttle left System 7 with tick 93, and the words of that are here from before. A player who logs in with tick 95 sees no ghost of the
    /// shuttle.
    #[test]
    fn g_older_past_a_new_looker_sees_what_a_new_gateway_would_see() {
        sees_what_a_new_gateway_would_see(0..400);
    }

    #[test]
    #[ignore = "a wide run of random star systems: run it in a release build"]
    fn g_older_past_wide() {
        sees_what_a_new_gateway_would_see(400..20_000);
    }

    fn sees_what_a_new_gateway_would_see(draws: std::ops::Range<u64>) {
        let (mut held_more, all) = (0, draws.clone().count());
        for draw in draws {
            let traffic = Traffic::of(draw);
            let begins = Traffic::COMES + draw % 6;
            let hull = says(Traffic::COMES..=Traffic::LAST, |_| Vec::new());
            let hull_frame = FrameRef::PlanetCentered { planet_seed: 1 };
            let mut pictures: [Option<Composed>; 2] = [None, None];
            for at in begins..=Traffic::LAST {
                let mut spoken = Spoken::default();
                (Traffic::FIRST..=at).for_each(|at| spoken.hear(UniverseTick(at), &tuning()));
                let own = traffic.tells(at);
                let t = UniverseTick(at);
                let rows = [Traffic::FIRST, Traffic::COMES].map(|first| {
                    let said = traffic.says(first, at);
                    held_more +=
                        usize::from(first == Traffic::FIRST) * said.words.left_lately().count();
                    let k = usize::from(first == Traffic::COMES);
                    let views = [View::new(&hull, &hull), View::new(&own, &said)];
                    let levels = views.map(|view| {
                        let level = view.level_for(t, None, &tuning());
                        level.expect("both of them spoke")
                    });
                    let rosters = [0, 1].map(|k| views[k].roster_of(&levels[k], &tuning()));
                    let last = pictures[k].take().map(|last| (HULL, Arc::new(last)));
                    let went = |realm: RealmId, at: UniverseTick| traffic.went(realm, at);
                    let beyond = Beyond {
                        spoken: &spoken,
                        went: &went,
                        last: Last(Some(last.as_slice())),
                    };
                    let authors = [HULL, RealmId::System(7)];
                    let picture = compose_in(
                        HULL,
                        hull_frame,
                        t,
                        &authors,
                        &rosters,
                        2,
                        &views,
                        None,
                        beyond,
                        &tuning(),
                    );
                    let row =
                        |row: &ComposedRow| (row.realm, row.parent, row.frame, row.pose, row.said);
                    let rows: Vec<_> = picture.rows.iter().map(row).collect();
                    pictures[k] = Some(picture);
                    rows
                });
                assert_eq!(
                    rows[0], rows[1],
                    "[G-OLDER-PAST] draw {draw}, tick {at}, since {begins}"
                );
            }
        }
        assert!(held_more > all, "the older past held who left: {held_more}");
    }

    /// A ship that flies, parks, leaves and comes, each for some ticks at a time, and that is near the looker or far away for some ticks at a time. (As in the game, one
    /// that comes flies in, and one that rests does so for four ticks at least. Of one that stands there at once nobody could say since when: [`StillChildren::hear`].)
    struct Wanders {
        ship: RealmId,
        out: DVec3,
        does: Vec<Stands>,
        is_near: Vec<bool>,
    }

    impl Wanders {
        const FIRST: u64 = 90;
        const LAST: u64 = 120;

        fn of(k: u64, roll: &mut impl FnMut(u64) -> u64) -> Wanders {
            let days = Self::LAST - Self::FIRST + 1;
            let all = [Stands::Away, Stands::Flies, Stands::Parks];
            let (mut does, mut is_near) = (Vec::new(), Vec::new());
            let mut what = all[roll(3) as usize];
            while (does.len() as u64) < days {
                let least = if what == Stands::Parks { 4 } else { 1 };
                does.extend((0..least + roll(8)).map(|_| what));
                what = match (what, roll(2)) {
                    (Stands::Away, _) | (Stands::Parks, 1) => Stands::Flies,
                    (Stands::Flies, 1) => Stands::Parks,
                    _ => Stands::Away,
                };
            }
            while (is_near.len() as u64) < days {
                let near = roll(2) == 1;
                is_near.extend((0..1 + roll(8)).map(|_| near));
            }
            Wanders {
                ship: RealmId::Planet(k),
                out: DVec3::Y * (10.0 * k as f64),
                does,
                is_near,
            }
        }

        fn does(&self, at: u64) -> Stands {
            self.does[(at - Self::FIRST) as usize]
        }

        fn is_in_range(&self, at: u64) -> bool {
            (self.does(at) != Stands::Away) & self.is_near[(at - Self::FIRST) as usize]
        }

        /// Its row in a word of the tick `at`: where it flies then, or where it came to rest.
        fn row(&self, at: u64) -> RealmSnap {
            let what = self.does(at);
            let alike = (Self::FIRST..=at)
                .rev()
                .take_while(|at| self.does(*at) == what);
            let since = alike.last().unwrap_or(at);
            let (gone, vel) = match what {
                Stands::Flies => flies(at),
                _ => (flies(since).0, DVec3::ZERO),
            };
            RealmSnap {
                realm: self.ship,
                frame: SYSTEM,
                pose: StampedPose {
                    vel,
                    ..StampedPose::at_rest(SYSTEM, gone + self.out, UniverseTick(at))
                },
            }
        }
    }

    /// ★ A RANDOM STAR SYSTEM, as its computer says it tick by tick to all and to one looker: ten ships fly, park, leave System 7 and come back, and each one is near the looker or
    /// far away for some ticks at a time. Each ship says in each tick in which it is there who is in it. (The gates of rule (q).)
    struct Sky {
        ships: Vec<Wanders>,
        /// The tick of the looker's first list, some ticks behind the first level.
        opens: u64,
        own: WindowIngest,
        said: WindowIngest,
        /// Whom the list names, and the tick in which it let go of each one last.
        held: BTreeSet<RealmId>,
        let_go: BTreeMap<RealmId, u64>,
    }

    /// Where a realm is in a picture, and how fast it flies.
    type Placed = (RealmId, DVec3, DVec3);

    fn placed(row: &RealmSnap) -> Placed {
        let place = row.pose.pos.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
        (row.realm, place, row.pose.vel)
    }

    /// A picture that has `ships`, and somebody in each ship of `hangars`.
    fn pictured(ships: &[RealmId], hangars: &[RealmId]) -> Composed {
        let row = |ship: &RealmId| crate::window::tests::one_row(*ship, 1, UniverseTick(0));
        Composed {
            rows: ships.iter().map(row).collect(),
            holders: hangars.to_vec(),
            ..Composed::default()
        }
    }

    impl Sky {
        fn of(roll: &mut impl FnMut(u64) -> u64) -> Sky {
            Sky {
                ships: (11..=20).map(|k| Wanders::of(k, roll)).collect(),
                opens: Wanders::FIRST + roll(6),
                own: WindowIngest::default(),
                said: WindowIngest::of(WindowScope::Occupants),
                held: BTreeSet::new(),
                let_go: BTreeMap::new(),
            }
        }

        /// The looker's own hull, which no list names.
        fn hull(at: u64) -> RealmSnap {
            let (place, vel) = flies(at);
            RealmSnap {
                realm: HULL,
                frame: SYSTEM,
                pose: StampedPose {
                    vel,
                    ..StampedPose::at_rest(SYSTEM, place, UniverseTick(at))
                },
            }
        }

        /// The computer says the tick `at`.
        fn says(&mut self, at: u64) {
            let t = UniverseTick(at);
            let who = |what: Stands| self.ships.iter().filter(move |ship| ship.does(at) == what);
            // It says to all who flies there, and where it changed who stands there.
            let movers = who(Stands::Flies).map(|ship| ship.row(at));
            let rows = [Sky::hull(at)].into_iter().chain(movers).collect();
            hears_level(&mut self.said, at, None, rows);
            let before = at.max(Wanders::FIRST + 1) - 1;
            let rests = |ship: &Wanders, at: u64| ship.does(at) == Stands::Parks;
            let mut turns = self
                .ships
                .iter()
                .filter(|ship| rests(ship, at) != rests(ship, before));
            if (at == Wanders::FIRST) | turns.next().is_some() {
                let parked = who(Stands::Parks).map(|ship| ship.row(at));
                self.said.ingest_whole_roster(parked.collect(), t);
            }
            for ship in self
                .ships
                .iter()
                .filter(|ship| ship.does(at) != Stands::Away)
            {
                let is_heard = self
                    .said
                    .ingest_relay_level(ship.ship, t, vec![], &tuning());
                assert!(is_heard);
            }
            self.said.prune_stale(&tuning());
            // It says to the looker where the hull is, and whom the looker has in range.
            tell(&mut self.own, at);
            if at < self.opens {
                return;
            }
            let list = self.ships.iter().filter(|ship| ship.is_in_range(at));
            let list: BTreeSet<RealmId> = list.map(|ship| ship.ship).collect();
            let came: Vec<RealmId> = list.difference(&self.held).copied().collect();
            let left: Vec<RealmId> = self.held.difference(&list).copied().collect();
            if (at == self.opens) | !came.is_empty() | !left.is_empty() {
                self.own.ingest_membership(&came, &left);
            }
            self.let_go.extend(left.into_iter().map(|ship| (ship, at)));
            self.held = list;
        }

        /// The ticks of which a gateway can make a picture when the tick `at` is here: the player's own computer can be up to five ticks late. No picture is of a tick before
        /// the looker's first list once that list is here ([`WindowIngest::opens`]).
        fn pictures(&self, at: u64) -> impl Iterator<Item = u64> + use<> {
            let first = if at < self.opens {
                Wanders::FIRST
            } else {
                self.opens
            };
            first.max(at - 5)..=at
        }

        /// The picture of the tick `t` behind the picture `before`: where each realm is in it, in the order of the realms, and the ships that it shows with whoever is in them.
        fn picture(&self, t: u64, before: &Composed) -> (Vec<Placed>, Vec<RealmId>) {
            let pictures = [(HULL, Arc::new(before.clone()))];
            let last = Last(Some(&pictures));
            let view = View::new(&self.own, &self.said);
            let level = view.level_for(UniverseTick(t), None, &tuning());
            let level = level.expect("a tick that has both halves");
            let roster = view.roster_of(&level, &tuning());
            let back = view.who_is_back(&roster, last, &tuning());
            let mut rows: Vec<Placed> = roster.rows().chain(back).map(|row| placed(&row)).collect();
            rows.sort_by_key(|(realm, ..)| *realm);
            let shown = self.ships.iter().map(|ship| ship.ship);
            let shown = shown.filter(|ship| self.has_its_inside(*ship, t));
            let shown = shown.filter(|ship| shows_inside(view, *ship, t, last));
            (rows, shown.collect())
        }

        /// Whether the gateway holds what `ship` said of its inside in a tick up to `t`.
        fn has_its_inside(&self, ship: RealmId, t: u64) -> bool {
            let began = self.said.inside_of(ship).and_then(Words::began);
            began.is_some_and(|began| began.0 <= t)
        }

        /// The last tick up to `t` in which `ship` is there; `t` where it was not there before.
        fn was_there(ship: &Wanders, t: u64) -> u64 {
            let mut there = (Wanders::FIRST..=t).rev();
            there.find(|at| ship.does(*at) != Stands::Away).unwrap_or(t)
        }

        /// ★ WHAT THE THREE SIGNS SAY OF `ship` IN A PICTURE OF THE TICK `t`, asked as of the tick `there`: the list names it now; the list let go of it in the tick `there`, in one of the
        /// three before it or since then; it flew in with one of the last three ticks up to `there`, and the picture before had it, `had`.
        fn signs(&self, ship: &Wanders, there: u64, had: bool) -> [bool; 3] {
            let let_go = self.let_go.get(&ship.ship);
            let lately = there.saturating_sub(2).max(Wanders::FIRST + 1)..=there;
            let mut lately = lately;
            let comes =
                |at: u64| (ship.does(at) == Stands::Flies) & (ship.does(at - 1) == Stands::Away);
            [
                self.held.contains(&ship.ship),
                let_go.is_some_and(|gone| gone + 3 >= there),
                had && lately.any(comes),
            ]
        }
    }

    /// Which of `signs` decided alone, if one did; or that none holds: the place behind the last one.
    fn decided(signs: &[bool]) -> Option<usize> {
        match signs.iter().filter(|sign| **sign).count() {
            0 => Some(signs.len()),
            1 => signs.iter().position(|sign| *sign),
            _ => None,
        }
    }

    /// ★ G-ROWS-IN-RANGE 1 (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q); written before its run): A PICTURE HAS THE SHIPS THAT ITS OWN LOOKER HAS
    /// IN RANGE, and none of the others that the realm's word of the tick names. In 400 random star systems ([`Sky`]), at each of 31 ticks, for the picture of that tick and of
    /// each of the five before it, a ship that is there in the picture's tick is in it where one of these holds, and where none does it is out:
    /// - no list came yet;
    /// - the list names it;
    /// - the list let go of it in that tick, in one of the three before it, or since then;
    /// - it flew in with that tick or with one of the two before it, and the picture before had it.
    ///
    /// Each one is there once, where it is in that tick. The looker's own hull is there always, though no list names it. PREDICTED on the text before: FAILS in the first star
    /// system, at the first ship that flies out of range: all that the level names were in the picture.
    ///
    /// ★ AND WHO IS IN IT IS SHOWN BY THE SAME SIGNS, where the picture before had somebody in it. Of a ship that left the star system up to the picture's tick they are asked as of
    /// its last tick there. So its hangar goes with it for as long as its last word lives, or it stays out.
    ///
    /// ★ THE SIGNS ARE OF THE PICTURE'S TICK, AND NOT OF THE NEWEST ONE (FOUND by three random stories: the first text of the rule asked the newest level, and a ship that had
    /// flown on since was out of a picture in which it was there). PREDICTED on that text: FAILS.
    ///
    /// **Example.** Fifty wings of twenty pilots each fly in System 7, all at one gateway, and no wing sees another one. A pilot's picture has twenty ships. Before, it had all
    /// thousand, so the gateway made and sent a million rows in each tick.
    #[test]
    fn g_rows_in_range_a_picture_has_the_ships_that_its_own_looker_has_in_range() {
        let (mut of_rows, mut of_hangars) = ([0_u64; 5], [0_u64; 4]);
        for draw in 0..400 {
            let mut dice = SplitMix64::new(draw);
            let mut roll = |sides: u64| dice.next_u64() % sides;
            let mut sky = Sky::of(&mut roll);
            for at in Wanders::FIRST..=Wanders::LAST {
                sky.says(at);
                for t in sky.pictures(at) {
                    // The picture before had some of the ships, and somebody in some of them.
                    let ships = sky.ships.iter().map(|ship| ship.ship);
                    let [had, full] = [0, 1].map(|_| {
                        let some = ships.clone().filter(|_| roll(2) == 1);
                        some.collect::<Vec<RealmId>>()
                    });
                    let (rows, hangars) = sky.picture(t, &pictured(&had, &full));
                    let is_open = at < sky.opens;
                    let there = sky.ships.iter().filter(|ship| ship.does(t) != Stands::Away);
                    let there = there.filter(|ship| {
                        let [named, rim, back] = sky.signs(ship, t, had.contains(&ship.ship));
                        let signs = [is_open, named, rim, back];
                        decided(&signs).into_iter().for_each(|by| of_rows[by] += 1);
                        signs.contains(&true)
                    });
                    let there = there.map(|ship| placed(&ship.row(t)));
                    let there: Vec<Placed> =
                        [placed(&Sky::hull(t))].into_iter().chain(there).collect();
                    assert_eq!(
                        rows, there,
                        "[G-ROWS-IN-RANGE] draw {draw}, tick {t} at {at}"
                    );
                    let shown = sky
                        .ships
                        .iter()
                        .filter(|ship| sky.has_its_inside(ship.ship, t));
                    let shown = shown.filter(|ship| {
                        let there = Sky::was_there(ship, t);
                        let signs = sky.signs(ship, there, full.contains(&ship.ship));
                        decided(&signs)
                            .into_iter()
                            .for_each(|by| of_hangars[by] += 1);
                        signs.contains(&true)
                    });
                    let shown: Vec<RealmId> = shown.map(|ship| ship.ship).collect();
                    assert_eq!(
                        hangars, shown,
                        "[G-ROWS-IN-RANGE] hangars, draw {draw}, tick {t} at {at}"
                    );
                }
            }
        }
        let least = of_rows.into_iter().chain(of_hangars).min();
        assert!(
            least > Some(1_000),
            "each sign decided often: rows {of_rows:?}, hangars {of_hangars:?}"
        );
    }

    /// ★ G-ROWS-IN-RANGE 3 (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q); FOUND by three random stories; written before the cure): A PICTURE THAT STANDS KEEPS WHOM IT HAD.
    /// The player's own computer is late or hangs, so the gateway makes the picture of one tick again and again, while System 7's computer goes on. Each picture of a tick has each ship
    /// that the first one of that tick had, where it was, up to five ticks later. And it shows who is in each ship of which the first one did, for as long as the gateway holds a word of
    /// that. PREDICTED on the text before: FAILS in the first star systems, at a ship that the list let go of more than three ticks before the newest level.
    ///
    /// **Example.** A player walks in a ship whose computer hangs for a quarter of a second. A freighter beside the ship flies out of System 7 meanwhile. The player's sky stands still for that
    /// time, and the freighter is in it. Before, the freighter vanished out of the sky that stood.
    #[test]
    fn g_rows_in_range_a_picture_that_stands_keeps_whom_it_had() {
        let mut again = [0_u64; 2];
        for draw in 0..400 {
            let mut dice = SplitMix64::new(draw);
            let mut roll = |sides: u64| dice.next_u64() % sides;
            let mut sky = Sky::of(&mut roll);
            let mut stands: BTreeMap<u64, (Vec<Placed>, Vec<RealmId>)> = BTreeMap::new();
            for at in Wanders::FIRST..=Wanders::LAST {
                sky.says(at);
                for t in sky.pictures(at) {
                    let first = stands.get(&t).cloned();
                    let first = first.filter(|_| (t < at) & (t >= sky.opens));
                    let Some((rows, hangars)) = first else {
                        let some = sky.ships.iter().map(|ship| ship.ship);
                        let some: Vec<RealmId> = some.filter(|_| roll(2) == 1).collect();
                        stands.insert(t, sky.picture(t, &pictured(&some, &some)));
                        continue;
                    };
                    let ships: Vec<RealmId> = rows.iter().map(|(realm, ..)| *realm).collect();
                    let now = sky.picture(t, &pictured(&ships, &hangars));
                    let lacks = rows.iter().filter(|row| !now.0.contains(row));
                    let lacks: Vec<&Placed> = lacks.collect();
                    assert_eq!(
                        lacks,
                        Vec::<&Placed>::new(),
                        "[G-ROWS-IN-RANGE] draw {draw}, tick {t} at {at}"
                    );
                    let held = hangars.iter().filter(|ship| sky.has_its_inside(**ship, t));
                    let empty = held.clone().filter(|ship| !now.1.contains(ship));
                    let empty: Vec<&RealmId> = empty.collect();
                    assert_eq!(
                        empty,
                        Vec::<&RealmId>::new(),
                        "[G-ROWS-IN-RANGE] hangars, draw {draw}, tick {t} at {at}"
                    );
                    again[0] += rows.len() as u64;
                    again[1] += held.count() as u64;
                }
            }
        }
        assert!(again.iter().min() > Some(&10_000), "{again:?} seen again");
    }

    /// ★ G-RIM AT THE VIEW (F8-17b, rule (n), ruling PH83; the step 1 plan's §3.128): one that stands still and that the list let go of is in the roster for
    /// three levels more, once, and nobody else of those who are out of range. Where the level has it as one that moves, that row is the one, and it is there for as long
    /// (★ RESTATED by stage S6, rule (q): before, each one that the level names was in the picture). What stands in it finds its place by that row all the while.
    ///
    /// ★ The looker's own ship is there once too, where the list let go of it. (ADDED when a control stayed green. A realm's list names the looker's own ship always, so this is a guard.)
    #[test]
    fn g_rim_whom_the_list_let_go_of_stands_in_the_roster_for_three_levels_more() {
        let mut parked = says(90..=100, |_| vec![HULL]);
        parked.ingest_whole_roster(parks(&[CARRIER, RealmId::Planet(9)], 90), UniverseTick(90));
        let mut moves = says(90..=100, |_| vec![HULL, CARRIER]);
        moves.ingest_whole_roster(parks(&[CARRIER], 90), UniverseTick(90));
        // ★ It came to rest, and the levels name it at rest until the gateway says a list that has its row. So two rows of it are here, and a picture has one of them.
        // (ADDED when a control was green: a level that has it in flight ends its older still row, so `moves` holds one row of it alone.)
        let mut settles = WindowIngest::of(WindowScope::Occupants);
        for at in 90..=100 {
            hears_level(&mut settles, at, None, parks(&[HULL, CARRIER], at));
        }
        settles.ingest_whole_roster(parks(&[CARRIER], 90), UniverseTick(90));
        // The list lets go of the carrier behind the level `last`. Who is in the roster of the newest level?
        let reads = |last: u64, said: &WindowIngest| {
            let mut own = WindowIngest::default();
            own.ingest_membership(&[HULL, CARRIER], &[]);
            (90..=last).for_each(|at| tell(&mut own, at));
            own.ingest_membership(&[], &[CARRIER]);
            (last + 1..=100).for_each(|at| tell(&mut own, at));
            let view = View::new(&own, said);
            let level = view.level_for(UniverseTick(100), None, &tuning());
            let level = level.expect("a tick that has both halves");
            let roster = view.roster_of(&level, &tuning());
            let rows: Vec<RealmId> = roster.rows().map(|row| row.realm).collect();
            let moves = level.rows.iter().any(|row| row.realm == CARRIER);
            let has_a_row = roster.row_of(CARRIER).is_some();
            assert_eq!(has_a_row, moves | rows.contains(&CARRIER));
            assert_eq!(roster.row_of(RealmId::Planet(9)), None);
            rows
        };
        let stands = [95, 96, 97, 100].map(|last| reads(last, &parked));
        let (gone, there) = (vec![HULL], vec![HULL, CARRIER]);
        assert_eq!(stands, [&gone, &gone, &there, &there].map(Clone::clone));
        for named in [&moves, &settles] {
            let flies = [95, 96, 97, 100].map(|last| reads(last, named));
            assert_eq!(flies, [&gone, &gone, &there, &there].map(Clone::clone));
        }
        let who_stands = |own: &WindowIngest| -> Vec<RealmId> {
            let view = View::new(own, &parked);
            let level = view.level_for(UniverseTick(100), None, &tuning());
            let level = level.expect("a tick that has both halves");
            let roster = view.roster_of(&level, &tuning());
            roster.rows().map(|row| row.realm).collect()
        };
        // One that is in range again a tick later stands there once.
        let mut own = WindowIngest::default();
        own.ingest_membership(&[HULL, CARRIER], &[]);
        (90..=98).for_each(|at| tell(&mut own, at));
        own.ingest_membership(&[], &[CARRIER]);
        tell(&mut own, 99);
        own.ingest_membership(&[CARRIER], &[]);
        tell(&mut own, 100);
        assert_eq!(who_stands(&own), there);
        // The looker's own ship, which the list let go of behind tick 98.
        let mut own = WindowIngest::default();
        own.ingest_membership(&[HULL], &[]);
        (90..=98).for_each(|at| tell(&mut own, at));
        own.ingest_membership(&[], &[HULL]);
        (99..=100).for_each(|at| tell(&mut own, at));
        assert_eq!(who_stands(&own), gone);
    }

    /// Where the carrier is in a picture of the tick `at`, in metres, and with which ticks it left.
    fn stands_and_left(own: &WindowIngest, said: &WindowIngest, at: u64) -> (Vec<f64>, Vec<u64>) {
        let view = View::new(own, said);
        let level = view.level_for(UniverseTick(at), None, &tuning());
        let level = level.expect("a tick that has both halves");
        let roster = view.roster_of(&level, &tuning());
        let place = |row: RealmSnap| row.pose.pos.delta_m(LatticePos::ORIGIN, SYSTEM.tier()).x;
        let rows = roster.rows().filter(|row| row.realm == CARRIER);
        let rows: Vec<f64> = rows.map(place).collect();
        // (★ THE SAME ROW: whatever stands in the carrier finds its place by the one, and the carrier is drawn by the other. ASKED since a control stayed green.)
        let one = roster.row_of(CARRIER).map(place);
        assert_eq!(Vec::from_iter(one), rows, "tick {at}: both questions");
        let history = view.history(None, &[]);
        let left = view.who_left(UniverseTick(at), history, &tuning(), Whom::Each);
        let left = left.filter(|left| left.last.realm == CARRIER);
        (rows, left.map(|left| left.out.0).collect())
    }

    /// ★ G-REST-STAYS (F8-17b, stage S5, ruling PH83; the step 1 plan's §3.128; FOUND by two random stories with a cut line; written before the cure): ONE THAT COMES TO REST
    /// DID NOT LEAVE. A carrier flies in System 7 and comes to rest with tick 101. The word that it stands still is here, so System 7's levels name it no more from tick 103 on.
    /// The looker's own ship flew out of System 7 with tick 101. So no word says where that ship is, and each picture stands on the word of tick 100.
    /// 1. In each picture of the ticks 101 to 104 the carrier is there once, gone on from tick 100 as all of System 7's things are, and it is none of those who left. PREDICTED
    ///    on the text before: FAILS at tick 103, with which it "left". For a looker whose own ship is there still, it stands at its berth.
    /// 2. It takes off with tick 105, and the level names it again: it did not leave.
    /// 3. It flies out of System 7 with tick 106. So it left with that tick, and with no other one.
    /// 4. One that flies out of System 7 with tick 103 and never came to rest left with that tick.
    /// 5. ★ One that flies in with tick 100 and comes to rest with tick 102 was not at its berth before (ADDED with stage S6; found by reading; written before the cure). It is in no picture of
    ///    the ticks before 100, it flies in those of 100 and 101, and it stands there from tick 102 on. The levels knew it as one that moves. PREDICTED on the text before: FAILS at tick 98: a
    ///    ship that the word names for the first time counted as one that always stood there.
    /// 6. ★ System 7's levels of the ticks 101 and 102 are lost, and the carrier comes to rest with tick 102. The level of tick 103 names it no more, and it did not leave: in that tick it stood
    ///    there. (ADDED when a control stayed green that asks of the carrier's last tick in the levels, tick 100. Written before its run. PREDICTED: PASSES.)
    ///
    /// **Example.** A carrier flies out of System 7 with a player, and in that moment the galaxy's line is cut for a third of a second. A freighter comes to rest at a port of
    /// System 7. The player sees it stand there. Before, it was gone from the fourth tick on, until the galaxy's line was back.
    #[test]
    fn g_rest_stays_one_that_comes_to_rest_did_not_leave() {
        // Whether the carrier flies in System 7's level of each tick, or is not in it.
        let hears = |said: &mut WindowIngest, named: &[(u64, bool)]| {
            for (at, is_named) in named.iter().copied() {
                let names = if is_named { vec![CARRIER] } else { Vec::new() };
                let level = says([at], |_| names.clone());
                let level = level.words.level_at(UniverseTick(at)).cloned();
                let is_heard = said.ingest_frame(level.expect("said above"), &tuning());
                assert_eq!(is_heard, Ingested::Applied);
            }
        };
        let both = |_: u64| vec![HULL, CARRIER];
        let along = |at: u64| vec![flies(at).0.x];
        let (mut own, mut there) = (tells(90..=100), tells(90..=104));
        for window in [&mut own, &mut there] {
            window.ingest_membership(&[HULL, CARRIER], &[]);
        }
        let berth = RealmSnap {
            realm: CARRIER,
            frame: SYSTEM,
            pose: StampedPose::at_rest(SYSTEM, flies(101).0, UniverseTick(101)),
        };
        // 1. (Until the gateway says that it has the word, the levels have the carrier at its berth.)
        let mut rests = says(90..=100, both);
        for at in [101, 102] {
            let pose = StampedPose::at_rest(SYSTEM, flies(101).0, UniverseTick(at));
            hears_level(&mut rests, at, None, vec![RealmSnap { pose, ..berth }]);
        }
        rests.ingest_static_rows(vec![berth], UniverseTick(101), &tuning());
        hears(&mut rests, &[(103, false), (104, false)]);
        for at in 101..=104 {
            let read = stands_and_left(&own, &rests, at);
            assert_eq!(read, (along(at), vec![]), "tick {at}");
        }
        for at in [103, 104] {
            let read = stands_and_left(&there, &rests, at);
            assert_eq!(read, (along(101), vec![]), "tick {at}, the looker is there");
        }
        // 2.
        rests.ingest_gone(&[CARRIER]);
        rests.ingest_static_rows(Vec::new(), UniverseTick(105), &tuning());
        hears(&mut rests, &[(105, true)]);
        assert_eq!(stands_and_left(&own, &rests, 105), (along(105), vec![]));
        // 3.
        hears(&mut rests, &[(106, false)]);
        let left = [105, 106].map(|at| stands_and_left(&own, &rests, at).1);
        assert_eq!(left, [vec![], vec![106]]);
        // 4.
        let mut leaves = says(90..=100, both);
        hears(
            &mut leaves,
            &[(101, true), (102, true), (103, false), (104, false)],
        );
        let left = [102, 103, 104].map(|at| stands_and_left(&own, &leaves, at).1);
        assert_eq!(left, [vec![], vec![103], vec![103]]);
        // 5.
        let lands = |last: u64| {
            let mut lands = says(90..=last, |at| match at {
                100 | 101 => vec![HULL, CARRIER],
                _ => vec![HULL],
            });
            let berth = RealmSnap {
                pose: StampedPose::at_rest(SYSTEM, flies(102).0, UniverseTick(102)),
                ..berth
            };
            lands.ingest_static_rows(vec![berth], UniverseTick(102), &tuning());
            lands
        };
        let mut there = tells(90..=102);
        there.ingest_membership(&[CARRIER], &[]);
        // (The word that it stands there can be here before the level of its tick.)
        for newest in [101, 102] {
            let said = lands(newest);
            let places = [98, 99, 100, 101, 102].map(|at| stands_and_left(&there, &said, at).0);
            let along = [100, 101, 102].map(|at| flies(at).0.x);
            let flown = [
                vec![],
                vec![],
                vec![along[0]],
                vec![along[1]],
                vec![along[2]],
            ];
            assert_eq!(places, flown, "the newest level is of tick {newest}");
        }
        // 6.
        let mut unheard = says(90..=100, both);
        let berth = RealmSnap {
            pose: StampedPose::at_rest(SYSTEM, flies(102).0, UniverseTick(102)),
            ..berth
        };
        unheard.ingest_static_rows(vec![berth], UniverseTick(102), &tuning());
        hears(&mut unheard, &[(103, false), (104, false)]);
        for at in 101..=104 {
            let read = stands_and_left(&own, &unheard, at);
            assert_eq!(read, (along(at), vec![]), "tick {at}, two levels are lost");
        }
    }

    /// ★ G-STANDS-UNTIL (F8-17b, stage S5, ruling PH83; the step 1 plan's §3.128; FOUND by scripted stories with a cut line; written before the cure): ONE THAT STANDS STILL
    /// NO MORE STANDS UNTIL THE LEVEL OF THAT TICK SAYS WHERE IT IS. A carrier is parked in System 7, whose line is cut behind tick 100. It takes off with tick 103. The line is
    /// back: the statement that the carrier stands there no more is here, and the first level is not.
    /// 1. In each picture of the ticks 101 to 105 the carrier stands at its berth, once, and it is none of those who left. PREDICTED on the text before: FAILS at tick 103.
    ///    The realm's words name it still, so what the carrier says of its hangar needs not wait.
    /// 2. The level of tick 106 is here and names it: it flies there, once, and it did not leave (RESTATED with G-FLIES-OFF 3: it counted as one that left with tick 103). And
    ///    where that level does not name it, the carrier left with tick 103.
    /// 3. It landed elsewhere with tick 105, and the word of that is here too, but no level: up to tick 104 it stands at its old berth, and from tick 105 on at the new one,
    ///    once. And where it took off from there with tick 107, it stands at the new one.
    /// 4. The realm's level of tick 103 is here, and the looker's half of that tick is lost. The picture of that tick is made of tick 102 (both or neither), so the
    ///    carrier stands at its berth in it.
    ///
    /// **Example.** A freighter takes off from a port while System 7's line is cut for a moment. A pilot beside the port sees it stand at its berth, and then it flies.
    #[test]
    fn g_stands_until_the_level_of_that_tick_says_where_it_is() {
        let berth = |x_m: f64, at: u64| RealmSnap {
            realm: CARRIER,
            frame: SYSTEM,
            pose: StampedPose::at_rest(SYSTEM, DVec3::new(x_m, 0.0, 0.0), UniverseTick(at)),
        };
        // The carrier is parked, takes off with tick 103 and stands since the tick of each of `lands` there.
        let port = |lands: &[(f64, u64)]| {
            let mut said = says(90..=100, |_| vec![HULL]);
            said.ingest_whole_roster(vec![berth(-10.0, 90)], UniverseTick(90));
            said.ingest_gone(&[CARRIER]);
            said.ingest_static_rows(Vec::new(), UniverseTick(103), &tuning());
            for (x_m, at) in lands {
                said.ingest_static_rows(vec![berth(*x_m, *at)], UniverseTick(*at), &tuning());
            }
            said
        };
        let reads = stands_and_left;
        let mut own = tells(90..=100);
        own.ingest_membership(&[HULL, CARRIER], &[]);
        // 1.
        let mut said = port(&[]);
        for at in 101..=105 {
            assert_eq!(reads(&own, &said, at), (vec![-10.0], vec![]), "tick {at}");
        }
        assert_eq!((said.rosters(CARRIER), said.rostered().count()), (true, 2));
        // 2.
        let behind = |mut said: WindowIngest, names: Vec<RealmId>| {
            let level = says([106], |_| names.clone());
            let level = level.words.level_at(UniverseTick(106)).cloned();
            let is_heard = said.ingest_frame(level.expect("said above"), &tuning());
            assert_eq!(is_heard, Ingested::Applied);
            said
        };
        tell(&mut own, 106);
        let flies_there = behind(said.clone(), vec![HULL, CARRIER]);
        assert_eq!(reads(&own, &flies_there, 106), (vec![212.0], vec![]));
        said = behind(said, vec![HULL]);
        assert_eq!(reads(&own, &said, 106), (vec![], vec![103]));
        assert_eq!((said.rosters(CARRIER), said.rostered().count()), (false, 1));
        // 3.
        let landed = port(&[(30.0, 105)]);
        let stands = [102, 103, 104, 105, 106].map(|at| reads(&own, &landed, at).0);
        assert_eq!(stands.concat(), [-10.0, -10.0, -10.0, 30.0, 30.0]);
        let mut off_again = landed;
        off_again.ingest_gone(&[CARRIER]);
        off_again.ingest_static_rows(Vec::new(), UniverseTick(107), &tuning());
        let stands = [104, 106, 108].map(|at| reads(&own, &off_again, at).0);
        assert_eq!(stands.concat(), [-10.0, 30.0, 30.0]);
        // 4.
        let mut halved = port(&[]);
        for at in [101, 102, 103] {
            let names = if at < 103 {
                vec![HULL]
            } else {
                vec![HULL, CARRIER]
            };
            let level = says([at], |_| names.clone());
            let level = level.words.level_at(UniverseTick(at)).cloned();
            let _ = halved.ingest_frame(level.expect("said above"), &tuning());
        }
        let mut own = tells(90..=102);
        own.ingest_membership(&[HULL, CARRIER], &[]);
        assert_eq!(reads(&own, &halved, 103), (vec![-10.0], vec![]));
    }

    /// ★ G-OLDER-PAST 1 (written before the cure): THE LIST OF A LOOKER'S OPENING SAYS WHO IS IN RANGE, ALSO OF ONE WHOSE LAST WORD IS OLDER. A carrier
    /// rests in System 7, far away, and it says twice a second who is in its hangar, at tick 97 last. A looker comes with tick 99, and the list of
    /// that opening does not name the carrier. PREDICTED on the text before: FAILS (the hangar is shown until the carrier's next word, half a second at
    /// most, and so is the one of a carrier that leaves behind the looker's first level).
    /// - The carrier is there: the list spoke of it, so its hangar is not shown. It flies there, or it is parked.
    /// - It leaves System 7 behind the looker's first level: the list spoke of it too.
    /// - It left before that level, or with it: nobody knows whether it was in range, so its hangar is shown.
    /// - ★ Its computer said the word of tick 100, behind the looker's first level: then it was here with that word, so the hangar is not shown, whenever the levels name it no more. (ADDED: an
    ///   outside reader took this condition out, and each gate passed. That word is here before the level of its tick. PREDICTED: PASSES; without the condition it FAILS as above.)
    ///
    /// **Example.** A pilot flies out of the galaxy into System 7. A carrier is parked at the other end of the star system, with two shuttles in its hangar.
    /// Before, the two shuttles were in the pilot's picture for the first half second, and nobody was round them.
    #[test]
    fn g_older_past_the_list_of_the_opening_speaks_of_everybody_who_is_there() {
        let mut own = tells(99..=101);
        own.ingest_membership(&[HULL], &[]);
        own.ingest_whole_roster(Vec::new(), UniverseTick(99));
        let shows_by = |mut said: WindowIngest, hangar: u64| {
            assert!(said.ingest_relay_level(CARRIER, UniverseTick(hangar), vec![], &tuning()));
            shows_inside(View::new(&own, &said), CARRIER, 101, Last(None))
        };
        let shows = |said: WindowIngest| shows_by(said, 97);
        let flies_until = |last: u64| {
            says(90..=101, |at| match at > last {
                true => vec![HULL],
                false => vec![HULL, CARRIER],
            })
        };
        let shown = [97, 98, 99, 100, 101].map(|last| shows(flies_until(last)));
        assert_eq!(shown, [true, true, false, false, false], "it flies there");
        let shown = [97, 98, 99, 100, 101].map(|last| shows_by(flies_until(last), 100));
        assert_eq!(shown, [false; 5], "its hangar's word is newer");
        let parked_until = |last: u64| {
            let mut said = says(90..=101, |_| vec![HULL]);
            said.ingest_whole_roster(parks(&[CARRIER], 90), UniverseTick(90));
            let ends = (last < 101).then_some(UniverseTick(last + 1));
            let ends = ends.into_iter();
            ends.for_each(|at| said.ingest_whole_roster(Vec::new(), at));
            said
        };
        let shown = [97, 98, 99, 100, 101].map(|last| shows(parked_until(last)));
        assert_eq!(shown, [true, true, false, false, false], "it is parked");
    }

    /// ★ G-LOOKERS-LIST (written before its run): the realm says once to all who stands still there, and each looker has a list of its own. PREDICTED: PASSES;
    /// it FAILS where a roster reads the list of the realm's half, or the still children of the looker's half, or where the question about one realm
    /// forgets the list.
    ///
    /// **Example.** Four ships are parked round the home planet, and the fourth one flies off. One pilot has the first of them in range, and another
    /// pilot has the other three. The planet's computer names the four ships once for both pilots.
    #[test]
    fn g_lookers_list_two_lookers_read_one_word_about_those_who_stand_still() {
        let mut said = says(95..=100, |_| vec![HULL]);
        let ships = [11, 12, 13, 14].map(RealmId::Planet);
        said.ingest_whole_roster(parks(&ships, 95), UniverseTick(95));
        said.ingest_whole_roster(parks(&ships[..3], 99), UniverseTick(99));
        let reads = |named: &[RealmId], at: u64| {
            let mut own = tells(95..=100);
            own.ingest_membership(named, &[]);
            let view = View::new(&own, &said);
            let level = view.level_for(UniverseTick(at), None, &tuning());
            let level = level.expect("a tick that has both halves");
            let roster = view.roster_of(&level, &tuning());
            let rows: Vec<RealmId> = roster.rows().map(|row| row.realm).collect();
            let all = [HULL].into_iter().chain(ships);
            let one_by_one = all.filter(|realm| roster.row_of(*realm).is_some());
            assert_eq!(one_by_one.collect::<Vec<_>>(), rows, "tick {at}");
            rows
        };
        let first = [98, 99].map(|at| reads(&ships[..1], at));
        assert_eq!(first, [[HULL, ships[0]], [HULL, ships[0]]]);
        assert_eq!(reads(&ships[1..], 98), [HULL, ships[1], ships[2], ships[3]]);
        assert_eq!(reads(&ships[1..], 99), [HULL, ships[1], ships[2]]);
    }

    /// ★ G-REALM-REMEMBERS (written before its run): how long a computer was silent, and who left its words, says the realm's half, whoever looks since when.
    /// PREDICTED: PASSES; it FAILS where one of these asks the looker's half.
    ///
    /// **Example.** System 7's computer hung for half a second, and a player steps out of a ship right behind that. The galaxy, which was silent too,
    /// does not count as older than it is.
    #[test]
    fn g_realm_remembers_a_silence_and_who_left_whoever_looks() {
        let named = |at: u64| match at {
            98.. => vec![HULL],
            _ => vec![HULL, CARRIER],
        };
        let said = says((75..=85).chain(96..=100), named);
        let own = tells(96..=100);
        let view = View::new(&own, &said);
        let nobody = Spoken::default();
        let silent = |word: u64| view.silent_ticks(UniverseTick(word), UniverseTick(100), &nobody);
        assert_eq!([83, 85, 90, 97].map(silent), [10, 10, 5, 0]);
        let between = view.levels_between(Some(UniverseTick(82)), Some(UniverseTick(101)));
        assert_eq!(between, 3 + 5);
        assert_eq!(said.words.left_lately().collect::<Vec<_>>(), [CARRIER]);
        let history = view.history(None, &[]);
        let left = view.who_left(UniverseTick(100), history, &tuning(), Whom::Each);
        let left = left.map(|leaver| (leaver.last.realm, leaver.at.0, leaver.out.0));
        assert_eq!(left.collect::<Vec<_>>(), [(CARRIER, 97, 98)]);
    }

    /// ★ G-LOOKS-OF-BOTH (written before its run): a picture is made again where either half says something new of the looks, the looker's list or the realm.
    /// PREDICTED: PASSES; it FAILS where one number stands for both.
    #[test]
    fn g_looks_of_both_each_half_says_when_a_look_is_made_again() {
        let (mut own, mut said) = (WindowIngest::default(), WindowIngest::default());
        let revisions = |own: &WindowIngest, said: &WindowIngest| View::new(own, said).looks_rev();
        assert_eq!(revisions(&own, &said), (0, 0));
        own.ingest_membership(&[CARRIER], &[]);
        assert_eq!(revisions(&own, &said), (1, 0));
        let look = BodyStmt::SelfLook { bag: vec![1] };
        assert!(said.ingest_body(CARRIER, &look, UniverseTick(100)));
        assert_eq!(revisions(&own, &said), (1, 1));
        let view = View::new(&own, &said);
        assert!(view.draws(CARRIER) & view.look_of(CARRIER).is_some());
        // The looker of another list does not draw it, whatever the realm says of it.
        own.ingest_membership(&[], &[CARRIER]);
        assert!(!View::new(&own, &said).draws(CARRIER));
        said.admit_interior(CARRIER, UniverseTick(100));
        assert!(View::new(&own, &said).draws(CARRIER));
    }
}
