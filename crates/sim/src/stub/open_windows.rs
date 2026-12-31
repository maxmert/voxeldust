//! ★ THE WINDOWS THAT STAND OPEN ON THIS REALM, AND WHOM EACH GATEWAY HEARS OF (F8-17b, rule (n); ruling PH83; the step 1 plan's §3.128; the window
//! lane of `docs/design/window_lane.md` §2.3 and §2.9).
//!
//! ★ A REALM SPEAKS ONCE TO EACH GATEWAY. The scope of a window says which part of the realm's words it carries:
//! - [`WindowScope::Occupants`]: ALL THAT THE REALM SAYS TO EVERYBODY ([`ToAll`]): where its children are that move, and the ones that stand still; the
//!   realm's own look; the charters; and what each child says of itself.
//! - [`WindowScope::Child`]: WHAT THE LOOKERS IN ONE REALM NEED BESIDE IT ([`ToLookers`]): where that realm is, whom they have in range, and the end of the
//!   window's opening. That realm is a child of this one, and the lookers are inside of it. Or it is this realm itself: then the lookers are the players of
//!   that gateway who stand here, and nobody tells them where the realm is.
//!
//! ★ WHOM A GATEWAY HEARS OF. What this realm says of a child goes to a gateway where one of its lookers here has the child in range, or is inside of it.
//! So this book counts for each gateway by how many of its windows each child is named. A list that changes by a handful changes a handful of counts, and
//! nobody reads all lists in a tick.
//!
//! **Example.** A thousand pilots of one gateway fly in System 7, and each pilot's window has a list of the ships in range. System 7's computer says once to
//! the gateway what each ship says of itself, because the book knows that some window names the ship. Before, it said the words of a thousand ships to each
//! of the thousand windows.
//!
//! ★ EACH WORD OF A LIST IS SAID ONCE (stage S4t). A window has one list that its gateway holds too: on the one for everybody WHO STANDS STILL, by their rows,
//! and on one of lookers WHOM THEY HAVE IN RANGE. The realm says a list whole once, and then what changes in it. Twice a second the gateway says the number of
//! the list that it holds ([`vd_wire::held`]). Where the realm told no such list in the last seconds, a word was lost, and the whole list is said again ([`Told`]).
//!
//! **Example.** Ten thousand ships are parked at a port of the home planet, and a hundred pilots of one gateway have them in range. The planet's computer says
//! the ten thousand rows once. A ship that lands costs one row more. Before, each landing brought the ten thousand rows again, and each beat a million names.
//!
//! ★ IN A QUIET TICK NOBODY GOES THROUGH A LIST. The realm asks how a child stands where that can have changed ([`Asks`]): a gateway hears of the child since now, or
//! no more; its place was written anew; it began to move or it stopped. ★ AND THE TRUTH IS READ AGAIN, SLOWLY: in each tick the next children in turn, and the
//! next list. What is found wrong there is said, and counted ([`PutRight`]). The harness refuses it, because then some change told nobody.
//! (The charters that a gateway did not hear yet are looked for among all names of its lists still, at each tick: stage S8.)
//!
//! ★ WHO IS IN A LEVEL (stage S5). At each tick the realm says to each gateway where the children are that move and that the gateway hears of
//! ([`ToAll::level`]). One that stands is a row of the list. The levels and the list come on two lanes, so ★ WHOEVER MOVED IS IN THE LEVELS UNTIL THE GATEWAY SAYS A
//! LIST THAT HAS THE LAST WORD ABOUT ITS ROW ([`ToAll::unproven`]): the number that it says twice a second proves that exactly. That holds for a ship that lands,
//! whose row is on its way; and for one that flies off, whose old row the gateway can hold still, also where no window names it any more. ★ And a gateway that came
//! with a list which this computer did not tell hears of EVERYBODY WHO MOVES, until its list is one that this computer told: nobody here knows whom that list names.
//! That lasts for a window's life at most: whoever is not back then does not come back ([`Told::is_a_stranger`]).
//!
//! **Example.** Ann's freighter lands beside Bob. System 7's computer says its row once, and the levels go on to name it. Half a second later Bob's gateway
//! says the number of a list with that row in it, and from then on the freighter costs nothing. Before, each parked ship was a row of each level, 158 KB
//! a tick for a thousand of them.
//!
//! **Example.** A freighter takes off from its berth in the moment in which it leaves Bob's range. Bob's gateway holds its row until the words of that tick come, so
//! the levels go on to say where the freighter flies. With nobody saying so, it would stand at its berth with its engines at work.
//!
//! Only this book's own methods open a window, close it and change its list, and each of them keeps the counts. The harness counts anew behind each step
//! ([`OpenWindows::is_wrong`]).
//!
//! ★ THE LIFE OF A WINDOW. A gateway says each of its windows again twice a second. One that it says no more is let go of some ticks later
//! ([`super::window_life_ticks`]), so a gateway that died leaks nothing.
//!
//! Owns: which windows stand open, their lists as they were told, and what was said last on each of them. Does NOT own: who is in range
//! ([`super::ranges`]), and the words themselves ([`super::window`], [`super::relay`]).

use super::ranges::{Lookers, Ranges};
use super::ttl_alive;
use bevy_ecs::prelude::Resource;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;
use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_core::{NodeId, TickId};
use vd_wire::channels::RealmSnap;
use vd_wire::framing::{NAMES_A_WORD, ROWS_A_WORD};
use vd_wire::held::{ListDigest, ListEntry};
use vd_wire::session_flow::{WindowId, WindowScope};

/// A window: the gateway that opened it, and its number there. (Two gateways can give the same number, so only the pair is one window.)
pub(crate) type Place = (NodeId, WindowId);

/// ★ How many children, and how many names of a list, are read again in one tick though nothing was said of them (stage S4t): 1 280 a second at 20 Hz, for
/// some microseconds a tick.
const READ_AGAIN: usize = 64;

/// ★ WHICH LIST A GATEWAY HOLDS, as far as this realm knows (F8-17b, stage S4t; [`vd_wire::held`]): the number of the list as it was told last, and the numbers that
/// it had in the last window's life. The gateway says its own number twice a second.
///
/// - One of these numbers: it holds what was said, or the last words are on their way.
/// - Another one, or none: a word was lost, or this computer or the gateway started again. Then the whole list is due, once in a window's life at most.
///
/// **Example.** The line between System 7's computer and a gateway is cut for ten minutes, and two words about a pilot's range are lost with it. The gateway says the
/// number of a list that System 7 never told. So System 7 says the whole list, and the two ships that left are gone from the pilot's picture.
#[derive(Debug)]
struct Told {
    digest: ListDigest,
    /// The numbers that the list had before, each with the tick in which it got another one.
    before: VecDeque<(TickId, ListDigest)>,
    /// When the whole list was said last, or when the gateway came with a list of its own: the next whole one waits for a window's life. None before that.
    whole_at: Option<TickId>,
    is_due: bool,
    /// ★ Whether the list was compared with the truth here since the open. The first time that is done as a whole: what changed since a tick ago says nothing of
    /// what the list held before the window was here (F8-15e part (h)).
    is_compared: bool,
    /// ★ Whether the gateway came with a list that this computer did not tell it, and holds that one still, as far as this realm knows (stage S5;
    /// [`Told::is_a_stranger`]).
    is_strange: bool,
}

impl Told {
    /// A window opens here, and its gateway holds the list of the number `held`, or none.
    ///
    /// ★ A GATEWAY THAT COMES WITH A LIST KEEPS IT FOR A WHILE: this computer started again, or let go of the window behind a long silence. It says who comes into
    /// the list, and the whole one a window's life later at the earliest. The lookers come back one after the other in that time, so a whole list at once
    /// would take everybody out of the picture who is not here yet.
    fn opened(held: Option<u64>, now: TickId) -> Told {
        Told {
            digest: ListDigest::NOBODY,
            before: VecDeque::new(),
            whole_at: held.map(|_| now),
            is_due: held.is_none(),
            is_compared: false,
            is_strange: held.is_some_and(|held| held != ListDigest::NOBODY.number()),
        }
    }

    /// ★ BEFORE WHICH TICK EACH WORD OF THE LIST IS THERE, where the gateway holds the list of the number `held` (stage S5). None where the list had no such
    /// number in the last window's life. Of two equal numbers the older one counts, because nobody here knows which of the two lists the gateway means.
    ///
    /// **Example.** A ship hops at its berth. So the list has its row, then it has not, and then it has the same row again. The gateway says the number of the
    /// list with the row. It can be the list from before the hop, and then the word that the ship stands there no more is on its way to the gateway still.
    fn is_there_until(&self, held: Option<u64>) -> Option<TickId> {
        let before = self.before.iter().copied();
        let mut told = before.chain([(TickId(u64::MAX), self.digest)]);
        let is_it = told.find(|(_, digest)| Some(digest.number()) == held);
        is_it.map(|(until, _)| until)
    }

    /// The gateway says the window again, and with it the number of the list that it holds. Whether the whole list is due by that.
    fn hears(&mut self, held: Option<u64>, now: TickId, life: u64) -> bool {
        self.before
            .retain(|(until, _)| ttl_alive(*until, now, life));
        let is_told = self.is_there_until(held).is_some();
        self.is_strange &= !is_told;
        let is_waiting = self.is_due | self.whole_at.is_none();
        let is_over = !self.whole_at.is_some_and(|last| ttl_alive(last, now, life));
        let is_lost = !is_told & !is_waiting & is_over;
        self.is_due |= is_lost;
        is_lost
    }

    /// ★ WHETHER NOBODY HERE KNOWS THE LIST THAT THE GATEWAY HOLDS (stage S5): for `life` ticks behind the open at most. Then the whole list is due too.
    ///
    /// **Why not for good** (FOUND by a reader). **Example.** The galaxy's computer starts again while Ann floats between the stars. Her body is lost with it, and her
    /// gateway goes on to say the list of what she had in range. Before, each level told that gateway of all ten thousand ships in the galaxy, until Ann logged out.
    fn is_a_stranger(&self, now: TickId, life: u64) -> bool {
        self.is_strange & self.whole_at.is_some_and(|open| ttl_alive(open, now, life))
    }

    /// Whether the whole list is said now, in the tick `now`.
    fn begins(&mut self, now: TickId) -> bool {
        let begins = std::mem::take(&mut self.is_due);
        self.is_strange &= !begins;
        self.whole_at = self.whole_at.filter(|_| !begins).or(begins.then_some(now));
        begins
    }

    /// `child`'s entry was `told`, and it is `now`: none where it is not in the list.
    fn moves(&mut self, (told, now): Change) {
        told.into_iter().for_each(|entry| self.digest.goes(entry));
        now.into_iter().for_each(|entry| self.digest.comes(entry));
    }

    /// One word of the tick `now` changes the list so. At the gateway it changes the list at once.
    ///
    /// ★ SO THE NUMBER BETWEEN TWO WORDS OF ONE LONG CHANGE IS A NUMBER THAT WAS TOLD (FOUND by a reader). **Example.** A pilot flies up to a port with three
    /// thousand parked ships, and their rows are three words. The gateway says its number when it has the first word and the second one is still on the line. Before,
    /// the realm knew no such list and took it for a lost word, so it said the three thousand rows once more, on a line that was full already.
    fn changes(&mut self, word: &[Change], now: TickId) {
        let before = self.digest;
        word.iter().for_each(|change| self.moves(*change));
        let is_another = before != self.digest;
        self.before.extend(is_another.then_some((now, before)));
    }
}

/// How an entry of a list was told, and how it is now: none where it is not in the list.
type Change = (Option<ListEntry>, Option<ListEntry>);

/// A window on which this realm speaks to all the lookers of one gateway, with what it said there last.
#[derive(Debug)]
pub(crate) struct ToAll {
    last_refresh: TickId,
    /// Of each realm that a statement was made about (the own look, a child's charter), the digest of the last one
    /// ([`super::relay::statement_digest`]). A statement goes out again where it is another one, and where the gateway says the window again.
    pub(super) bodies: BTreeMap<RealmId, u64>,
    /// ★ Who stands still of the children that the gateway hears of, as it was told last: each one by the number of its row.
    still: BTreeMap<RealmId, ListEntry>,
    told: Told,
    /// Nothing that the children say of themselves was said here yet.
    pub(super) is_new: bool,
    /// ★ WHO MOVED, AND OF WHOSE ROW THE GATEWAY CAN HOLD ANOTHER WORD THAN THE LAST ONE (stage S5): each child that came to rest before the gateway's eyes, or
    /// that flew off from where its row was told. With the tick of the last word about its row: that the row is there, or that it is there no more. None where this
    /// computer says no row of one that stands, because it does not know whom the gateway's list names. In the steady state nobody.
    unproven: BTreeMap<RealmId, Option<TickId>>,
    /// Whose row went while the child stood, and the gateway did not say yet that it knows: each one with the tick of that word. Its old row is true until it moves.
    gone: BTreeMap<RealmId, TickId>,
    /// Whether the last level named everybody who moves ([`Told::is_strange`]).
    heard_of_all: bool,
}

/// What a gateway is told in one tick of who stands still.
#[derive(Debug, PartialEq)]
pub(crate) struct StillWord {
    /// Whether it is the whole list: then it has a beginning and an end, and whoever it does not name is not in it.
    pub(crate) is_whole: bool,
    /// Who stands still no more, or is named by no window of that gateway any more. (Of a whole list nobody.)
    pub(crate) goes: Vec<RealmId>,
    pub(crate) rows: Vec<RealmSnap>,
}

impl ToAll {
    /// ★ THE CHILDREN TO ASK HOW THEY STAND NOW, for this window (stage S4t): whoever came into the gateway's lists or left them, and of the ones that can stand
    /// otherwise than before (`news`) those that the gateway hears of or was told of. Where the window is new here, where the whole list is due, and where everybody
    /// can stand otherwise (`news` is none), all of these.
    pub(super) fn asks_for(
        &self,
        named: &Named,
        news: Option<&BTreeSet<RealmId>>,
    ) -> BTreeSet<RealmId> {
        let Some(news) = news.filter(|_| self.told.is_compared & !self.told.is_due) else {
            return named.all().chain(self.still.keys().copied()).collect();
        };
        let is_ours = |child: &&RealmId| named.names(**child) | self.still.contains_key(*child);
        let news = news.iter().filter(is_ours);
        news.chain(&named.came)
            .chain(&named.went)
            .copied()
            .collect()
    }

    /// ★ THESE CHILDREN STAND SO NOW: each one with its row where it stands still and the gateway hears of it, else with none. What the gateway is to be told of
    /// that; none where it was told so before.
    pub(super) fn stand(
        &mut self,
        children: Vec<(RealmId, Option<RealmSnap>)>,
        now: TickId,
    ) -> Option<StillWord> {
        let is_whole = self.told.begins(now);
        self.told.is_compared = true;
        let (mut goes, mut rows) = (Vec::new(), Vec::new());
        let (mut first_word, mut changes) = (Vec::new(), Vec::new());
        for (child, row) in children {
            let entry = row.as_ref().map(ListEntry::row);
            let told = self.still.remove(&child);
            self.still.extend(entry.map(|entry| (child, entry)));
            let is_news = told != entry;
            let is_gone = is_news & entry.is_none();
            if let Some(said) = self.unproven.get_mut(&child).filter(|_| is_news) {
                *said = Some(now);
            } else if is_gone {
                self.gone.insert(child, now);
            }
            goes.extend((is_gone & !is_whole).then_some(child));
            first_word.extend(is_gone.then_some((told, None)));
            let row = row.filter(|_| is_news | is_whole);
            changes.extend(row.is_some().then_some((told, entry)));
            rows.extend(row);
        }
        // (At the gateway whoever goes does so with the first word of rows: `Says::who_stands_still`.)
        let more = changes.split_off(changes.len().min(ROWS_A_WORD));
        first_word.append(&mut changes);
        let words = std::iter::once(&first_word[..]).chain(more.chunks(ROWS_A_WORD));
        words.for_each(|word| self.told.changes(word, now));
        let is_said = is_whole | !goes.is_empty() | !rows.is_empty();
        is_said.then_some(StillWord {
            is_whole,
            goes,
            rows,
        })
    }

    /// ★ WHOM THE LEVEL OF THE TICK `now` NAMES (stage S5): of the ones that move those that the gateway hears of, and everybody of them where it `hears_of_all`; and
    /// whoever moved while the last word about its row is not proven ([`ToAll::unproven`]). `is_here` says whether one is a child of this realm.
    ///
    /// ★ ONLY WHO MOVED IS THERE. **Example.** A pilot logs in at a port of ten thousand parked ships. Their rows are the list of the opening, and the pilot's
    /// picture waits for that. So they are in no level. And none of them is when the pilot flies on and hears of them no more.
    fn level(
        &mut self,
        (named, hears_of_all): (&Named, bool),
        turns: &Turns,
        now: TickId,
        is_here: &dyn Fn(RealmId) -> bool,
    ) -> BTreeSet<RealmId> {
        // Who flies off from where its row was told: that the row is there no more is said in this tick, or it was a moment ago.
        for child in &turns.began {
            let has_a_row = self.still.contains_key(child);
            let gone = self.gone.remove(child);
            let said = has_a_row.then_some(now).or(gone);
            self.unproven.extend(said.map(|said| (*child, Some(said))));
        }
        // Who came to rest before the gateway's eyes: its row is said in this tick, where a window names it.
        for child in turns.stopped.iter().filter(|_| !self.is_new) {
            if self.heard_of_all | named.was_named(*child) {
                let said = named.names(*child).then_some(now);
                let last = self.unproven.entry(*child).or_default();
                *last = said.or(*last);
            }
        }
        // (One that stands and has no word yet: this computer does not know whom the gateway's list names, or a window names it since now, and its row is said in
        // this tick.)
        self.unproven.retain(|child, said| {
            let stands = !turns.movers.contains(child) & is_here(*child);
            let is_heard_of = hears_of_all | named.names(*child);
            said.is_some() | (is_heard_of & stands)
        });
        self.heard_of_all = hears_of_all;
        let mut level = if hears_of_all {
            (*turns.movers).clone()
        } else {
            named.of(&turns.movers)
        };
        let unproven = self.unproven.keys().copied();
        level.extend(unproven.filter(|child| is_here(*child)));
        level
    }

    /// The gateway says that it holds the list of the number `held`: each word that the list has is proven.
    fn is_held(&mut self, held: Option<u64>) {
        let until = self.told.is_there_until(held).unwrap_or(TickId(0));
        self.unproven
            .retain(|_, said| said.is_none_or(|said| said >= until));
        self.gone.retain(|_, said| *said >= until);
    }
}

/// Who moves in a tick; and of these who began to since the realm spoke last, and who stopped since then, or left the realm.
struct Turns {
    movers: Arc<BTreeSet<RealmId>>,
    began: BTreeSet<RealmId>,
    stopped: BTreeSet<RealmId>,
}

/// A window for the lookers who are in one realm.
#[derive(Debug)]
pub(crate) struct ToLookers {
    last_refresh: TickId,
    inside: RealmId,
    /// Whom they have in range, as the window was told it last.
    in_range: BTreeSet<RealmId>,
    told: Told,
    /// Whether the end of the whole list was said, and with the first one the end of the opening.
    is_ended: bool,
}

impl ToLookers {
    /// Each child that this window names.
    fn names(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.in_range.iter().copied().chain([self.inside])
    }
}

/// Whom one gateway hears of.
#[derive(Debug, Default)]
pub(crate) struct Named {
    /// By how many of the gateway's windows here each child is named. (A realm that is no child of this one any more can stand here, and this realm
    /// itself: whoever asks for a child's words asks the realm's own table too.)
    by: BTreeMap<RealmId, u32>,
    /// The ones that are named since the realm spoke last, and the ones that are named no more since then.
    came: BTreeSet<RealmId>,
    went: BTreeSet<RealmId>,
}

/// Whom a gateway with no looker here hears of.
static NOBODY: Named = Named {
    by: BTreeMap::new(),
    came: BTreeSet::new(),
    went: BTreeSet::new(),
};

impl Named {
    /// Whom a gateway hears of where the realm judges no range: everybody.
    pub(crate) fn everybody(children: impl Iterator<Item = RealmId>) -> Named {
        Named {
            by: children.map(|child| (child, 1)).collect(),
            ..Named::default()
        }
    }

    pub(crate) fn names(&self, child: RealmId) -> bool {
        self.by.contains_key(&child)
    }

    pub(crate) fn all(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.by.keys().copied()
    }

    /// The ones that are named since the realm spoke last.
    pub(crate) fn came(&self) -> &BTreeSet<RealmId> {
        &self.came
    }

    /// Whether the gateway heard of `child` when the realm spoke last.
    fn was_named(&self, child: RealmId) -> bool {
        (self.names(child) & !self.came.contains(&child)) | self.went.contains(&child)
    }

    /// The ones of `children` that the gateway hears of. Of the two sets the smaller one is gone through.
    fn of(&self, children: &BTreeSet<RealmId>) -> BTreeSet<RealmId> {
        if self.by.len() < children.len() {
            self.all()
                .filter(|child| children.contains(child))
                .collect()
        } else {
            let children = children.iter().copied();
            children.filter(|child| self.names(*child)).collect()
        }
    }

    /// (One that left since the realm spoke last and comes again was never away for the gateway.)
    fn comes(&mut self, child: RealmId) {
        let windows = self.by.entry(child).or_default();
        *windows += 1;
        if (*windows == 1) & !self.went.remove(&child) {
            self.came.insert(child);
        }
    }

    fn goes(&mut self, child: RealmId) {
        let windows = self.by.entry(child).or_default();
        *windows -= 1;
        if *windows > 0 {
            return;
        }
        self.by.remove(&child);
        if !self.came.remove(&child) {
            self.went.insert(child);
        }
    }
}

/// What a window of lookers is told of its list in one word. ★ One that names nobody says that the whole list comes now.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ListWord {
    pub(crate) place: Place,
    pub(crate) added: Vec<RealmId>,
    pub(crate) removed: Vec<RealmId>,
}

impl ListWord {
    /// The whole list of the window comes now.
    fn begins(place: Place) -> ListWord {
        let (added, removed) = (Vec::new(), Vec::new());
        ListWord {
            place,
            added,
            removed,
        }
    }

    /// The words of a change, each of them with so few names that it fits a stream's frame. None where nothing changed.
    fn of(place: Place, came: &BTreeSet<RealmId>, went: &BTreeSet<RealmId>) -> Vec<ListWord> {
        let went = went.iter().map(|child| (*child, false));
        let names: Vec<(RealmId, bool)> = went
            .chain(came.iter().map(|child| (*child, true)))
            .collect();
        let words = names.chunks(NAMES_A_WORD).map(|part| {
            let (added, removed): (Vec<_>, Vec<_>) = part.iter().partition(|(_, comes)| *comes);
            let of =
                |names: Vec<(RealmId, bool)>| names.into_iter().map(|(name, _)| name).collect();
            ListWord {
                place,
                added: of(added),
                removed: of(removed),
            }
        });
        words.collect()
    }
}

/// ★ WHAT THE REALM COMPARED HOW ITS CHILDREN STAND WITH, WHEN IT SPOKE LAST (stage S4t), and whose turn it is to be read again.
#[derive(Debug, Default)]
struct Asks {
    /// The realm's table then ([`super::RealmRegions::forest`]). In another one everybody can stand otherwise.
    table: u64,
    /// Who moved then. And who began to move since the time before that, or stopped.
    movers: Arc<BTreeSet<RealmId>>,
    moved: BTreeSet<RealmId>,
    /// ★ The children whose place was written anew before that. They are asked in the next tick too: the book of a tick is older than what is written in the tick.
    ///
    /// **Example.** A parked ship is lifted onto the fine ground while the tick runs. The book of this tick has the old place, and the next one the new one.
    written: BTreeSet<RealmId>,
    /// The window for everybody whose children are read again next, and the last child of it that was.
    still_turn: (Option<Place>, Option<RealmId>),
    /// The window of lookers whose list was read again last, and the first tick in which the next one is: a long list has more ticks behind it.
    list_turn: Option<Place>,
    list_waits: TickId,
    /// The gateways whose last level named everybody who moves ([`OpenWindows::strangers`]).
    strangers: BTreeSet<NodeId>,
}

/// ★ What was put right so far (stage S4t).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PutRight {
    /// How many whole lists were said again, because the gateway held a list that this realm did not tell.
    pub lists_again: u64,
    /// How many windows got a word only because the truth was read again. Each of them shows a change that told nobody: a defect of this realm.
    pub untold: u64,
}

/// ★ The windows of all gateways on this realm (the module's head). All of it is in the memory alone: to a computer that starts again each gateway says
/// its windows within half a second, and each of them is a new one there.
#[derive(Resource, Debug, Default)]
pub struct OpenWindows {
    to_all: BTreeMap<Place, ToAll>,
    to_lookers: BTreeMap<Place, ToLookers>,
    /// One for each gateway that has a window of lookers here. (And for one that closed its last one since the realm spoke last.)
    named: BTreeMap<NodeId, Named>,
    asks: Asks,
    put_right: PutRight,
}

impl OpenWindows {
    /// A gateway opens a window, or says again that it holds one. Whether it is a new one: a number that comes with another scope is one too.
    ///
    /// `held` is the number of the list that the gateway holds of this window (owner-approved 2026-08-27; [`Told`]), and `life` the window's
    /// life in ticks.
    ///
    /// ★ WHAT A WINDOW THAT IS SAID AGAIN HEARS ANEW: the own look and the charters, because the gateway lets go of a look that it did not hear for three
    /// beats, so a silence means that the realm speaks no more. ★ NOT what the children say of themselves (F8-17b, rule (n)): each child says it twice a second
    /// itself, so a child that is silent is silent at the gateway too. ★ AND NOT ITS LIST (stage S4t), but where the gateway holds another one.
    pub(crate) fn open(
        &mut self,
        place: Place,
        scope: WindowScope,
        held: Option<u64>,
        (now, life): (TickId, u64),
    ) -> bool {
        match scope {
            WindowScope::Occupants => {
                if let Some(window) = self.to_all.get_mut(&place) {
                    window.last_refresh = now;
                    window.bodies.clear();
                    self.put_right.lists_again += u64::from(window.told.hears(held, now, life));
                    window.is_held(held);
                    return false;
                }
                self.close(place);
                let window = ToAll {
                    last_refresh: now,
                    bodies: BTreeMap::new(),
                    still: BTreeMap::new(),
                    told: Told::opened(held, now),
                    is_new: true,
                    unproven: BTreeMap::new(),
                    gone: BTreeMap::new(),
                    heard_of_all: false,
                };
                self.to_all.insert(place, window);
            }
            WindowScope::Child(inside) => {
                let window = self.to_lookers.get_mut(&place);
                if let Some(window) = window.filter(|window| window.inside == inside) {
                    window.last_refresh = now;
                    self.put_right.lists_again += u64::from(window.told.hears(held, now, life));
                    return false;
                }
                self.close(place);
                self.named.entry(place.0).or_default().comes(inside);
                let window = ToLookers {
                    last_refresh: now,
                    inside,
                    in_range: BTreeSet::new(),
                    told: Told::opened(held, now),
                    is_ended: held.is_some(),
                };
                self.to_lookers.insert(place, window);
            }
        }
        true
    }

    /// Let go of a window. Whether it stood open.
    pub(crate) fn close(&mut self, place: Place) -> bool {
        let was_to_all = self.to_all.remove(&place).is_some();
        let Some(window) = self.to_lookers.remove(&place) else {
            return was_to_all;
        };
        let named = self.named.entry(place.0).or_default();
        window.names().for_each(|child| named.goes(child));
        true
    }

    /// The windows go that no gateway said again within `ttl` ticks. How many.
    pub(crate) fn prune(&mut self, now: TickId, ttl: u64) -> u64 {
        let to_all = self
            .to_all
            .iter()
            .map(|(place, w)| (*place, w.last_refresh));
        let to_lookers = self.to_lookers.iter();
        let to_lookers = to_lookers.map(|(place, w)| (*place, w.last_refresh));
        let over = to_all.chain(to_lookers);
        let over = over.filter(|(_, last)| !ttl_alive(*last, now, ttl));
        let over: Vec<Place> = over.map(|(place, _)| place).collect();
        for place in &over {
            self.close(*place);
        }
        over.len() as u64
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.to_all.len() + self.to_lookers.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// What was put right so far.
    #[must_use]
    pub fn put_right(&self) -> PutRight {
        self.put_right
    }

    /// The windows on which the realm speaks to everybody.
    #[cfg(test)]
    pub(crate) fn everybodys(&self) -> impl Iterator<Item = Place> + '_ {
        self.to_all.keys().copied()
    }

    /// The same with what was said there last, and with whom that gateway hears of.
    pub(crate) fn speaks_on(&mut self) -> impl Iterator<Item = (Place, &mut ToAll, &Named)> {
        let named = &self.named;
        let windows = self.to_all.iter_mut();
        windows.map(move |(place, window)| {
            let named = named.get(&place.0).unwrap_or(&NOBODY);
            (*place, window, named)
        })
    }

    /// The realm spoke to everybody: nobody is new to a gateway any more, and nobody left one a moment ago.
    pub(crate) fn spoke(&mut self) {
        for named in self.named.values_mut() {
            named.came.clear();
            named.went.clear();
        }
        self.named.retain(|_, named| !named.by.is_empty());
    }

    /// ★ WHOM THE LEVEL OF THE TICK `now` NAMES, for each gateway (stage S5; [`ToAll::level`]). `movers` are the children that move now; `everybody` names whom a
    /// gateway hears of where the realm judges no range; `life` is a window's life in ticks; and `is_here` says whether one is a child of this realm.
    ///
    /// ★ It is worked out anew in each tick, and nothing of it is kept but whose row is not proven: one step through the smaller one of two sets for each gateway.
    ///
    /// **Example.** Ten thousand ships fly between the stars, and a gateway's twenty players in the galaxy have thirty of them in range. The galaxy's
    /// computer says thirty rows to that gateway in a tick. Before, it said ten thousand.
    pub(crate) fn levels(
        &mut self,
        movers: BTreeSet<RealmId>,
        everybody: Option<&Named>,
        (now, life): (TickId, u64),
        is_here: &dyn Fn(RealmId) -> bool,
    ) -> Vec<(Place, BTreeSet<RealmId>)> {
        let movers = Arc::new(movers);
        let before = std::mem::replace(&mut self.asks.movers, movers.clone());
        self.asks.moved = &*before ^ &*movers;
        let moved = self.asks.moved.iter().copied();
        let (began, stopped) = moved.partition(|child| movers.contains(child));
        let turns = Turns {
            movers,
            began,
            stopped,
        };
        self.asks.strangers = self.strangers(now, life);
        let (named, strangers) = (&self.named, &self.asks.strangers);
        let levels = self.to_all.iter_mut().map(|(place, window)| {
            let named = everybody.or(named.get(&place.0)).unwrap_or(&NOBODY);
            let hears_of = (named, strangers.contains(&place.0));
            (*place, window.level(hears_of, &turns, now, is_here))
        });
        levels.collect()
    }

    /// ★ The gateways that hold a list of who is in range which this computer did not tell them (stage S5; [`Told::is_a_stranger`]). This computer started again, or
    /// it let go of a window behind a long silence.
    ///
    /// **Example.** The computer of System 7 starts again while a pilot flies there. The pilot's hull looks from the first tick on, but its turn to look can come some
    /// ticks later, and until then this computer knows nobody whom the pilot has in range. The ships that fly past stay in the pilot's sky meanwhile.
    fn strangers(&self, now: TickId, life: u64) -> BTreeSet<NodeId> {
        let windows = self.to_lookers.iter();
        let strange = windows.filter(|(_, window)| window.told.is_a_stranger(now, life));
        strange.map(|(place, _)| place.0).collect()
    }

    /// Who moves in this tick, behind [`OpenWindows::levels`].
    pub(crate) fn movers(&self) -> Arc<BTreeSet<RealmId>> {
        self.asks.movers.clone()
    }

    /// How many children are in the levels though they move no more, over all gateways.
    pub(crate) fn settling(&self) -> u64 {
        let windows = self.to_all.values();
        let unproven = windows.flat_map(|window| window.unproven.keys());
        let settle = unproven.filter(|child| !self.asks.movers.contains(child));
        settle.count() as u64
    }

    /// ★ WHO CAN STAND OTHERWISE THAN WHEN THE REALM SPOKE LAST (stage S4t; [`Asks`]): the children whose place was written anew since then (`written`), and
    /// the ones that began to move or stopped ([`OpenWindows::levels`] of this tick knows them). None where the realm has another table: then everybody can.
    pub(crate) fn news_of_places(
        &mut self,
        table: u64,
        written: BTreeSet<RealmId>,
    ) -> Option<BTreeSet<RealmId>> {
        let is_the_table = std::mem::replace(&mut self.asks.table, table) == table;
        let mut news: BTreeSet<RealmId> = &self.asks.written | &written;
        news.append(&mut self.asks.moved);
        self.asks.written = written;
        is_the_table.then_some(news)
    }

    /// ★ WHOSE TURN IT IS TO BE READ AGAIN (stage S4t): the next children of the window for everybody in turn, [`READ_AGAIN`] of them at most.
    pub(crate) fn whose_turn(&mut self) -> Option<(Place, BTreeSet<RealmId>)> {
        let (at, last) = self.asks.still_turn;
        let from = at.unwrap_or((NodeId(0), WindowId(0)));
        let mut windows = self.to_all.range(from..).chain(&self.to_all);
        let (place, window) = windows.next()?;
        let last = last.filter(|_| at == Some(*place));
        let behind = (last.map_or(Unbounded, Excluded), Unbounded);
        let named = self.named.get(&place.0).unwrap_or(&NOBODY);
        let named = named.by.range(behind).map(|(child, _)| *child);
        let told = window.still.range(behind).map(|(child, _)| *child);
        let both = named.take(READ_AGAIN).chain(told.take(READ_AGAIN));
        let both: BTreeSet<RealmId> = both.collect();
        let turn: BTreeSet<RealmId> = both.into_iter().take(READ_AGAIN).collect();
        let place = *place;
        self.asks.still_turn = if turn.len() == READ_AGAIN {
            (Some(place), turn.last().copied())
        } else {
            let next = WindowId(place.1.0.saturating_add(1));
            (Some((place.0, next)), None)
        };
        Some((place, turn))
    }

    /// So many windows got a word because their turn came, and no change had told it.
    pub(crate) fn was_untold(&mut self, windows: u64) {
        self.put_right.untold += windows;
    }

    /// Each window of lookers, with the realm that they are in.
    pub(crate) fn lookers(&self) -> impl Iterator<Item = (Place, RealmId)> + '_ {
        let windows = self.to_lookers.iter();
        windows.map(|(place, window)| (*place, window.inside))
    }

    /// ★ THE LISTS OF THIS TICK (F8-17b, rule (l)): each window of lookers takes over what changed in their list, and is told so. Where none of them looked
    /// yet, it is told nothing: that is not "nobody is in range" (F8-15e part (d)). A window can open before its lookers are here, and a player whom this
    /// computer handed over is drawn from it for some ticks more where the word of the next computer is late.
    ///
    /// ★ AT THE OPEN THE WHOLE LIST IS SAID, also where it names nobody, and again only where the gateway holds another list (stage S4t; [`Told`]). Its
    /// end comes behind what this realm says to everybody ([`OpenWindows::lists_end`]).
    ///
    /// **Example.** A pilot's hull flies out of System 7, and the gateway opens a window at the galaxy round the hull before the galaxy took the hull over.
    /// Until then the galaxy says no list, because an empty one would take the star systems out of the pilot's sky.
    pub(crate) fn follow(&mut self, ranges: &Ranges, own: RealmId, now: TickId) -> Vec<ListWord> {
        let in_turn = self.list_in_turn(now);
        let mut words = Vec::new();
        for (place, window) in &mut self.to_lookers {
            let lookers = Lookers::of(window.inside, own, place.0);
            let Some(news) = ranges.news_for(lookers) else {
                continue;
            };
            // (The lookers can have looked before the window opened, so its first list is compared as a whole.)
            let is_first = !std::mem::replace(&mut window.told.is_compared, true);
            let is_whole = news.whole | is_first;
            let mut change = (&news.came - &window.in_range, &news.went & &window.in_range);
            if is_whole | (in_turn == Some(*place)) {
                let list = ranges.list_for(lookers);
                let truth = (&list - &window.in_range, &window.in_range - &list);
                self.put_right.untold += u64::from(!is_whole & (truth != change));
                change = truth;
            }
            let (came, went) = change;
            let named = self.named.entry(place.0).or_default();
            for child in &went {
                window.in_range.remove(child);
                named.goes(*child);
            }
            for child in &came {
                window.in_range.insert(*child);
                named.comes(*child);
            }
            // (In the order of the words: [`ListWord::of`].)
            let goes = went
                .iter()
                .map(|child| (Some(ListEntry::name(*child)), None));
            let comes = came
                .iter()
                .map(|child| (None, Some(ListEntry::name(*child))));
            let changes: Vec<Change> = goes.chain(comes).collect();
            let each_word = changes.chunks(NAMES_A_WORD);
            each_word.for_each(|word| window.told.changes(word, now));
            if window.told.begins(now) {
                window.is_ended = false;
                words.push(ListWord::begins(*place));
                words.extend(ListWord::of(*place, &window.in_range, &BTreeSet::new()));
            } else {
                words.extend(ListWord::of(*place, &came, &went));
            }
        }
        words
    }

    /// The window of lookers whose list is read again in the tick `now`, though nothing was said of it (stage S4t).
    fn list_in_turn(&mut self, now: TickId) -> Option<Place> {
        let last = self.asks.list_turn.map_or(Unbounded, Excluded);
        let mut next = self.to_lookers.range((last, Unbounded));
        let next = next.next().or(self.to_lookers.first_key_value());
        let (place, window) = next.filter(|_| self.asks.list_waits <= now)?;
        self.asks.list_turn = Some(*place);
        let ticks = 1 + window.in_range.len() / READ_AGAIN;
        self.asks.list_waits = TickId(now.0 + ticks as u64);
        Some(*place)
    }

    /// ★ THE WHOLE LISTS THAT END NOW (F8-17b, rule (n) and stage S4t; F8-15e part (h)): the window has its whole list, and on another window of its gateway this
    /// realm said what belongs to that list. (Where the realm judges no range, `is_judged` is false: then every child counts, and no list is waited for.)
    /// Each of them is told so, once. So a gateway that heard it has heard the whole opening, also where nobody stands still.
    ///
    /// **Example.** A pilot's hull flies out of System 7, and the gateway opens a window at the galaxy round the hull. The galaxy takes the hull over some
    /// ticks later. Then it says who is in range, then the star systems, then the end of the opening, and the pilot's picture waits for that.
    pub(crate) fn lists_end(&mut self, is_judged: bool) -> Vec<Place> {
        let to_all = self.to_all.iter().filter(|(_, window)| !window.is_new);
        let heard: BTreeSet<NodeId> = to_all.map(|(place, _)| place.0).collect();
        let windows = self.to_lookers.iter_mut().filter(|(place, window)| {
            let is_listed = window.told.is_compared | !is_judged;
            !window.is_ended & is_listed & heard.contains(&place.0)
        });
        let ended = windows.map(|(place, window)| {
            window.is_ended = true;
            *place
        });
        ended.collect()
    }

    /// ★ The check that the harness makes behind each step of each shard: whom each gateway hears of is what its windows say, each window was told
    /// the list of its lookers, each number is the one of its list, and no change was found that told nobody. The first thing that is wrong.
    #[must_use]
    pub fn is_wrong(&self, ranges: &Ranges, own: RealmId) -> Option<&'static str> {
        let mut says: BTreeMap<NodeId, BTreeMap<RealmId, u32>> = BTreeMap::new();
        let mut is_another_list = false;
        let mut is_another_number = false;
        for (place, window) in &self.to_lookers {
            let named = says.entry(place.0).or_default();
            for child in window.names() {
                *named.entry(child).or_default() += 1;
            }
            let lookers = Lookers::of(window.inside, own, place.0);
            let is_told = window.told.is_compared & ranges.news_for(lookers).is_some();
            is_another_list |= is_told & (window.in_range != ranges.list_for(lookers));
            let names = window.in_range.iter().map(|name| ListEntry::name(*name));
            is_another_number |= window.told.digest != names.collect::<ListDigest>();
        }
        for window in self.to_all.values() {
            let rows = window.still.values().copied();
            is_another_number |= window.told.digest != rows.collect::<ListDigest>();
        }
        let counted = self.named.iter().map(|(g, named)| (*g, named.by.clone()));
        let counted = counted.filter(|(_, by)| !by.is_empty());
        let counted: BTreeMap<NodeId, BTreeMap<RealmId, u32>> = counted.collect();
        let is_new_to = |named: &Named| {
            named.came.iter().all(|child| named.names(*child))
                & !named.went.iter().any(|child| named.names(*child))
        };
        let wrong = [
            (counted != says, "whom the windows of a gateway name"),
            (
                !self.named.values().all(is_new_to),
                "one that is new to a gateway which no window of it names, or one that left and is named",
            ),
            (
                is_another_list,
                "a window was told another list than its lookers have",
            ),
            (is_another_number, "a list has the number of another one"),
            (self.put_right.untold > 0, "a change of a list told nobody"),
        ];
        let first = wrong.iter().find(|(is_wrong, _)| *is_wrong);
        first.map(|(_, what)| *what)
    }

    /// ★ The same check for who stands still ([`super::window::is_still_as_told`]): the first window whose gateway was told another place of a child than the
    /// child has, or none, or one of a child that it hears of no more. ★ And (stage S5) a child with a speed that is said to stand; one that is in the levels for a row
    /// that nobody says; and one that moves and is in no level for it, though the gateway can hold its old row. `row` gives how a child stands now, none where it moves; `everybody` names whom a
    /// gateway hears of where the realm judges no range. Left out are the children that the next words ask in any case: `written` are those whose place was written anew since the realm spoke, and
    /// `movers` the ones that move now. So is a window whose whole list is due, and one that is new here since the realm spoke; and where the realm has another table
    /// (`table`) than it spoke with, all of them are.
    #[must_use]
    pub(crate) fn told_otherwise(
        &self,
        everybody: Option<&Named>,
        (table, written, movers): (u64, &BTreeSet<RealmId>, &BTreeSet<RealmId>),
        row: &dyn Fn(RealmId) -> Option<RealmSnap>,
    ) -> Option<(Place, RealmId)> {
        if table != self.asks.table {
            return None;
        }
        let is_asked_next = |child: &RealmId| {
            written.contains(child)
                | self.asks.written.contains(child)
                | (movers.contains(child) != self.asks.movers.contains(child))
        };
        let strangers = &self.asks.strangers;
        let windows = self.to_all.iter();
        let windows = windows.filter(|(_, w)| w.told.is_compared & !w.told.is_due);
        let mut wrong = windows.flat_map(|(place, window)| {
            let named = everybody.or(self.named.get(&place.0)).unwrap_or(&NOBODY);
            let told = window.still.keys().chain(window.unproven.keys());
            let told = told.chain(window.gone.keys()).copied();
            let children: BTreeSet<RealmId> = named.all().chain(told).collect();
            let children = children.into_iter().filter(|child| {
                let is_asked = is_asked_next(child) | named.came.contains(child);
                let is_named = named.names(*child);
                let row = is_named.then_some(*child).and_then(row);
                let now = row.as_ref().map(ListEntry::row);
                let is_moving = row.is_some_and(|row| row.pose.vel != DVec3::ZERO);
                let last = window.unproven.get(child);
                let waits = !is_named & strangers.contains(&place.0);
                let nobody_says_it = last.is_some_and(|said| said.is_none() & !waits);
                let is_unsaid = window.gone.contains_key(child) & movers.contains(child);
                let is_another = window.still.get(child) != now.as_ref();
                let is_wrong = is_moving | nobody_says_it | is_unsaid | is_another;
                !(is_asked | named.went.contains(child)) & is_wrong
            });
            children.map(|child| (*place, child)).collect::<Vec<_>>()
        });
        wrong.next()
    }
}

/// What the tests ask of one window.
#[cfg(test)]
impl OpenWindows {
    pub(crate) fn scope_of(&self, place: Place) -> Option<WindowScope> {
        let to_all = self.to_all.get(&place).map(|_| WindowScope::Occupants);
        let round = self.to_lookers.get(&place);
        to_all.or(round.map(|window| WindowScope::Child(window.inside)))
    }

    /// The gateways say all their windows again, and ask for nothing by it.
    pub(crate) fn stay(&mut self, now: TickId) {
        let to_all = self.to_all.values_mut().map(|w| &mut w.last_refresh);
        let to_lookers = self.to_lookers.values_mut().map(|w| &mut w.last_refresh);
        to_all.chain(to_lookers).for_each(|last| *last = now);
    }

    /// Of how many gateways this book knows whom they hear of.
    pub(crate) fn gateways(&self) -> usize {
        self.named.len()
    }

    /// The number of the list of the window `place` as it was told last. None where the window does not stand open.
    pub(crate) fn number_told(&self, place: Place) -> Option<u64> {
        let to_all = self.to_all.get(&place).map(|window| &window.told);
        let round = self.to_lookers.get(&place).map(|window| &window.told);
        to_all.or(round).map(|told| told.digest.number())
    }

    /// ★ The instrument of G-TRUTH-READ-AGAIN: this book does not know any more that it told somebody how `child` stands.
    pub(crate) fn forgets_the_row_of(&mut self, child: RealmId) {
        for window in self.to_all.values_mut() {
            let told = window.still.remove(&child);
            window.told.moves((told, None));
        }
    }

    /// The same of its name in the lists of who is in range.
    pub(crate) fn forgets_the_name_of(&mut self, child: RealmId) {
        for (place, window) in &mut self.to_lookers {
            let told = window.in_range.take(&child);
            let named = self.named.entry(place.0).or_default();
            told.into_iter().for_each(|name| {
                window.told.moves((Some(ListEntry::name(name)), None));
                named.goes(name);
            });
        }
    }
}
