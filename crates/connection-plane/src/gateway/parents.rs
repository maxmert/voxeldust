//! WHO STANDS IN WHOM (the physics track's F8-15e, ruling PH83; the step 1 plan's §3.123 item 3 (a)): one book for the
//! whole gateway.
//!
//! Owns: the realm that each realm stands in, as this gateway heard it, and how it knows; which realm each computer
//! serves; and so the chain of realms round a player.
//!
//! Does NOT own: where a thing stands. A parent is a NAME here and never a place: the placements are the parents' own
//! (SL1), and the composer reads them in the windows. Nor does the book decide anything: the window on a wrong parent
//! is refused by that parent's shard, and the picture ends there.
//!
//! FOUR WAYS TO KNOW A PARENT, and the strongest one stands ([`Known`]). No kind of realm is named here: a hull in a
//! hull's bay stands in this book as a hull in a star system does. A realm that has no exterior key is held by the world
//! itself, nothing moves it out of its parent, and what is round it is such a realm too.
//!
//! TWO QUESTIONS PUT A HOLE, A LOST WORD AND A WRONG ONE RIGHT, at the beat: a driven realm is asked for by its exterior
//! key ([`Parents::turn`]), and a realm that nothing drives and that no path named by a player who is in it
//! ([`Parents::open_turn`]). The orchestrator's note answers both with the whole path.
//!
//! ★ A REALM THAT GOES INTO ANOTHER ONE KEEPS ITS OLD WAY UP FOR SOME TICKS (F8-16a, ruling PH83; the step 1 plan's §3.124
//! item 3b, rule 15): the chain through the realm that it left ([`Parents::before`]), until the windows of the new way show
//! the realm ([`Parents::end_the_old_ways`]).
//!
//! **Example.** A thousand passengers stand in one hull that leaves System 7 for the galaxy. The orchestrator's note is
//! one entry here, and the next pass reads the chain universe, galaxy, hull for all of them. A passenger who walked
//! through the door in that tick finds the same entry. Before, each session kept a chain of its own: the note went
//! through every session, and the passenger in the door kept System 7 round the hull until the hull crossed again.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};

use vd_core::geometry::RealmRegion;
use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::{NodeId, TickId, UniverseTick};
use vd_wire::seams::directory::DirectoryKey;

use super::AskTuning;
use crate::words::Went;

/// How the gateway knows a parent, the weaker way first. A word stands where nothing stronger does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Known {
    /// The path of an account's stored home names it. The hull can have moved since the home was stored.
    Stored,
    /// A player came into the realm out of it.
    Came,
    /// The orchestrator said that the realm stood in it at this tick.
    Moved(UniverseTick),
    /// The world itself holds the realm in it.
    World,
}

/// ★ How many stays of a realm the book remembers by the orchestrator's notes ([`Parents::noted`]). A picture can be two seconds older than
/// the newest note, where the computer of the player's own realm hangs, and a crossing holds the next one back for half a second.
const STAYS: usize = 4;

/// What the book holds of one realm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    /// The realm that it stands in. `None`: nothing is round it (the universe).
    parent: Option<RealmId>,
    known: Known,
    /// ★ Its last stays by the notes, the newest one first: the tick of the first note of each one ([`Went::since`]), and the realm.
    stays: [Option<(UniverseTick, RealmId)>; STAYS],
    /// The local tick of the word. `None`: the gateway booted with it, and it never leaves.
    heard: Option<TickId>,
}

/// What a word about a realm's parent did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Heard {
    /// Something stronger stands: an older note, or a crossing beside a note.
    Weaker,
    /// The realm stands where it stood.
    Same,
    /// The realm stands in another realm now.
    Moves,
}

/// The chain of realms round a place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Chain {
    /// From the outermost realm down to the place's own.
    pub(crate) realms: Vec<RealmId>,
    /// Whether something stands round the outermost one and this gateway has not heard what.
    pub(crate) is_open: bool,
}

impl Chain {
    /// Whether `authors` windows show the whole chain.
    pub(crate) fn is_covered_by(&self, authors: usize) -> bool {
        !self.is_open & (authors == self.realms.len())
    }

    /// Whether `authors` windows show all of the chain that this gateway heard of, and more stands round it: the word
    /// that names it is on its way ([`Parents::turn`]), so a picture that waits for a window waits for it too.
    pub(crate) fn waits_for_a_name(&self, authors: usize) -> bool {
        self.is_open & (authors >= self.realms.len())
    }
}

/// ★ THE BOOK (see the module's head).
#[derive(Debug, Default)]
pub(crate) struct Parents {
    entries: BTreeMap<RealmId, Entry>,
    /// The realm that each computer serves, and the local tick of the last word that said so.
    serves: BTreeMap<NodeId, (RealmId, TickId)>,
    /// ★ The realms that each realm stood in before its last changes, with the local tick of the change: the old ways up that
    /// have not ended yet ([`Parents::before`]). Empty but for some ticks behind a crossing.
    left: BTreeMap<RealmId, BTreeMap<RealmId, TickId>>,
    /// The driven realm whose place was asked for last; the next round goes on after it.
    asked: Option<RealmId>,
    /// The driven realm with no note whose place was asked for last; likewise.
    asked_unnoted: Option<RealmId>,
    /// The realm for whose place a player in it asked last; likewise.
    asked_by_player: Option<RealmId>,
}

/// Whether something drives the realm, so that its parent can change.
fn is_driven(realm: RealmId) -> bool {
    DirectoryKey::exterior_of(realm).is_some()
}

impl Parents {
    /// The book of a gateway that boots with `regions`.
    pub(crate) fn of_world(regions: &[RealmRegion]) -> Parents {
        let held = regions.iter().map(|region| {
            let known = way(region.realm, Known::Stored);
            let entry = Entry {
                parent: region.parent,
                known,
                stays: [None; STAYS],
                heard: None,
            };
            (region.realm, entry)
        });
        Parents {
            entries: held.collect(),
            ..Parents::default()
        }
    }

    /// One word about where `realm` stands.
    fn says(&mut self, realm: RealmId, parent: RealmId, known: Known, now: TickId) -> Heard {
        let held = self.entries.get(&realm).copied();
        if held.is_some_and(|held| known < held.known) {
            return Heard::Weaker;
        }
        let stood = held.filter(|held| held.parent == Some(parent));
        // (What the gateway booted with stays its own when a home's path says it again.)
        let heard = stood.is_none_or(|held| held.heard.is_some()).then_some(now);
        let mut stays = held.map_or([None; STAYS], |held| held.stays);
        let is_noted = stays[0].is_some_and(|(_, held)| held == parent);
        if let Known::Moved(at) = known
            && !is_noted
        {
            stays.rotate_right(1);
            stays[0] = Some((at, parent));
        }
        let entry = Entry {
            parent: Some(parent),
            known,
            stays,
            heard,
        };
        let _ = self.entries.insert(realm, entry);
        if stood.is_some() {
            return Heard::Same;
        }
        let mut ways = self.left.remove(&realm).unwrap_or_default();
        let before = held.and_then(|held| held.parent);
        ways.extend(before.map(|before| (before, now)));
        ways.remove(&parent);
        if !ways.is_empty() {
            let _ = self.left.insert(realm, ways);
        }
        Heard::Moves
    }

    /// Each pair of a path from the root down says who stands in whom: what the world holds for good, what is driven the
    /// way `driven` says. Returns what the last pair did.
    fn path(&mut self, path: &RealmCoord, driven: Known, now: TickId) -> Heard {
        let realms = path.lineage_realms();
        let pairs = realms.iter().zip(realms.iter().skip(1));
        let said =
            pairs.map(|(parent, realm)| self.says(*realm, *parent, way(*realm, driven), now));
        said.last().unwrap_or(Heard::Same)
    }

    /// The path of the home that a login's account has stored.
    pub(crate) fn stored(&mut self, home: &RealmCoord, now: TickId) {
        let _ = self.path(home, Known::Stored, now);
    }

    /// ★ THE ORCHESTRATOR'S NOTE: `place` is where a driven realm stood at the tick `at`, and `parent_node` serves the
    /// realm round it. Returns that realm, and what the note did. An older note moves nothing, and each pair of its path
    /// is judged by itself: a note about the small ship in a bay that comes a second time moves nothing of the hull
    /// round that bay.
    pub(crate) fn moved(
        &mut self,
        place: &RealmCoord,
        parent_node: NodeId,
        at: UniverseTick,
        now: TickId,
    ) -> (Option<RealmId>, Heard) {
        let heard = self.path(place, Known::Moved(at), now);
        let parent = place.parent().map(|parent| parent.lowered());
        if let Some(parent) = parent {
            self.is_served(parent, parent_node, now);
        }
        (parent, heard)
    }

    /// A word names the computer and the realm that it serves.
    pub(crate) fn is_served(&mut self, realm: RealmId, node: NodeId, now: TickId) {
        let _ = self.serves.insert(node, (realm, now));
    }

    /// The realm that `node` serves, as this gateway heard last.
    pub(crate) fn served_by(&self, node: NodeId) -> Option<RealmId> {
        self.serves.get(&node).map(|(realm, _)| *realm)
    }

    /// ★ A PLAYER CAME INTO `realm` out of the realm `left`. Travel is out into the shared parent and in again (SL2), so
    /// a way in names the parent. The way teaches nothing:
    /// - where `realm` stands in the chain round the realm that the player left: the way was out;
    /// - where the world itself holds `realm` and something drives the realm that the player left: the way was out too,
    ///   because what the world holds stands in what the world holds;
    /// - where nobody said yet what is round the realm that the player left: the way can be out.
    ///
    /// Then the chain ends open there, and the next beat asks for the realm's place.
    ///
    /// **Example.** A player walks out of the hull into System 7: nothing is learnt. The player walks into the hull
    /// again: the hull stands in System 7, if no note said where it stands.
    pub(crate) fn came(&mut self, realm: RealmId, left: RealmId, now: TickId) {
        let round = self.chain(left);
        let can_hold = is_driven(realm) | !is_driven(left);
        if can_hold & !round.is_open & !round.realms.contains(&realm) {
            let _ = self.says(realm, left, Known::Came, now);
        }
    }

    /// ★ THE CHAIN OF REALMS from the outermost one down to `place`. It ends where nothing is round a realm, or open
    /// where this gateway has not heard what is; two words that contradict each other end it open too.
    pub(crate) fn chain(&self, place: RealmId) -> Chain {
        let mut realms = vec![place];
        let mut top = place;
        let is_open = loop {
            match self.entries.get(&top).map(|entry| entry.parent) {
                Some(None) => break false,
                Some(Some(parent)) if !realms.contains(&parent) => {
                    realms.push(parent);
                    top = parent;
                }
                Some(Some(_)) | None => break true,
            }
        };
        realms.reverse();
        Chain { realms, is_open }
    }

    /// ★ Where the orchestrator's notes had `realm` at the tick `at` (F8-16c): in its newest stay that began up to then. None where the book
    /// knows of none. (A note of a later crossing says nothing of then.)
    ///
    /// **Example.** The computer of a player's own hull hangs, so the player's picture stands at a tick of half a second ago. A freighter
    /// went into System 7 before that tick and came out again since. In that picture it is in System 7.
    pub(crate) fn noted(&self, realm: RealmId, at: UniverseTick) -> Option<Went> {
        let mut stays = self.entries.get(&realm)?.stays.into_iter().flatten();
        let stay = stays.find(|(since, _)| *since <= at);
        stay.map(|(since, into)| Went { into, since })
    }

    /// Whether the book says that `realm` stands in `parent`.
    pub(crate) fn is_in(&self, realm: RealmId, parent: RealmId) -> bool {
        let entry = self.entries.get(&realm);
        entry.is_some_and(|entry| entry.parent == Some(parent))
    }

    /// ★ THE OLD WAYS UP of a chain (F8-16a, rule 15): for each realm of it that changed its parent and whose old way has not
    /// ended, the chain through the realm that it left. The windows of these ways stay open, so the picture goes on by the
    /// old way while the new one is on its way. In the steady state there is none.
    ///
    /// **Example.** A hull flies out of System 7. The orchestrator's note comes in the tick of the commit, and the galaxy's
    /// first word about the hull some ticks later: the gateway asks the galaxy for it with the note. In these ticks the
    /// pilot's sky goes on by System 7's last word. Before, the gateway closed System 7's window with the note, and the sky
    /// stood still in the hull's frame: in a hull that turned it stood askew, and then it jumped.
    pub(crate) fn before(&self, chain: &Chain) -> Vec<Chain> {
        let realms = chain.realms.iter().enumerate();
        let changed = realms.filter_map(|(at, realm)| Some((at, self.left.get(realm)?)));
        let ways = changed.flat_map(|(at, ways)| ways.keys().map(move |left| (at, *left)));
        let ways = ways.map(|(at, left)| {
            let mut way = self.chain(left);
            way.realms.extend(&chain.realms[at..]);
            way
        });
        // (Two words that contradict each other can put a realm above itself: that is no way.)
        let is_way = |way: &Chain| {
            let named: BTreeSet<RealmId> = way.realms.iter().copied().collect();
            named.len() == way.realms.len()
        };
        ways.filter(is_way).collect()
    }

    /// ★ AN OLD WAY ENDS where `is_over` says so of the realm that moved and the realm that it left (F8-16a, rule 15).
    pub(crate) fn end_the_old_ways(
        &mut self,
        is_over: impl Fn(&Parents, RealmId, RealmId) -> bool,
    ) {
        if self.left.is_empty() {
            return;
        }
        let mut left = std::mem::take(&mut self.left);
        for (realm, ways) in &mut left {
            ways.retain(|before, _| !is_over(self, *realm, *before));
        }
        left.retain(|_, ways| !ways.is_empty());
        self.left = left;
    }

    /// ★ WHAT NOBODY NAMES LEAVES, at the beat: an entry whose realm stands in no chain (`named`) once its word is older
    /// than the rows of a hand-over live, and a computer's realm likewise where another computer holds it now (`holds` says
    /// whether a computer serves a realm). So a passenger whose hand-over began before the note still finds the note
    /// ([`AskTuning::place_life_ticks`]). An old way whose new one never came ends at that age too.
    pub(crate) fn let_go(
        &mut self,
        named: &BTreeSet<RealmId>,
        holds: impl Fn(NodeId, RealmId) -> bool,
        now: TickId,
        asks: &AskTuning,
    ) {
        let is_young = |heard: TickId| now.0.saturating_sub(heard.0) <= asks.place_life_ticks;
        self.entries
            .retain(|realm, entry| entry.heard.is_none_or(is_young) | named.contains(realm));
        self.serves
            .retain(|node, (realm, heard)| is_young(*heard) | holds(*node, *realm));
        for ways in self.left.values_mut() {
            ways.retain(|_, heard| is_young(*heard));
        }
        self.left.retain(|_, ways| !ways.is_empty());
    }

    /// ★ WHOSE PLACE THIS BEAT ASKS FOR: of the driven realms that a chain names, those that no note named yet, and a
    /// share of all of them ([`AskTuning::turns`]), each round going on by the names. The orchestrator answers with a
    /// note. So a note that was lost in a cut, a home that was stored before its hull moved, and a crossing whose source
    /// nobody knows are all put right by the same word.
    ///
    /// **Example.** The cable to the orchestrator is cut for a minute while a hull leaves System 7, and the note is
    /// lost. Within ten beats after the cut the gateway asks where the hull stands, and the galaxy is round it.
    pub(crate) fn turn(
        &mut self,
        named: &BTreeSet<RealmId>,
        asks: &AskTuning,
    ) -> Vec<DirectoryKey> {
        let driven = named.iter().copied().filter(|realm| is_driven(*realm));
        let driven: BTreeSet<RealmId> = driven.collect();
        let no_note = |realm: &RealmId| {
            let known = self.entries.get(realm).map(|entry| entry.known);
            known < Some(Known::Moved(UniverseTick(0)))
        };
        let unnoted: BTreeSet<RealmId> = driven.iter().copied().filter(no_note).collect();
        let first = turn_of(&mut self.asked_unnoted, &unnoted, asks.places_a_beat);
        let mut ask: BTreeSet<RealmId> = first.into_iter().collect();
        let count = driven.len().div_ceil(asks.turns).min(asks.places_a_beat);
        ask.extend(turn_of(&mut self.asked, &driven, count));
        let keys = ask.into_iter().filter_map(DirectoryKey::exterior_of);
        keys.collect()
    }

    /// ★ WHOSE PLACE A PLAYER ASKS FOR IN THIS BEAT: the realms that hold players and in whose chain a realm stands that
    /// nothing drives and that no path named: the chain ends open there, or a crossing alone says what is round it. At
    /// most [`AskTuning::places_a_beat`], going round by their names. No exterior key names such a realm, so a player who
    /// is in it asks where it is (`window_lane.rs`), and the note that answers names each realm up to the root. In the
    /// steady state there is none, because a path names these realms for good.
    ///
    /// **Example.** The word of the galaxy's computer was lost while a pilot flew to a far star. The gateway stands the
    /// pilot in System 9 999 and knows nothing round it. It asks where the pilot is, and hears `Galaxy 1 / System 9 999`.
    ///
    /// ★ A CROSSING CAN BE WRONG (a review's finding). **Example.** A pilot flies out of the galaxy into System 9 999 and at
    /// once down to its planet, and the word of the star system's computer is lost. The gateway puts the planet into the
    /// galaxy. No note about a hull names that planet, so before, nobody ever asked, and the star stayed out of the
    /// pilot's sky until the next crossing.
    pub(crate) fn open_turn(&mut self, chains: &[Chain], asks: &AskTuning) -> BTreeSet<RealmId> {
        let by_a_crossing = |realm: &RealmId| {
            let entry = self.entries.get(realm).filter(|_| !is_driven(*realm));
            entry.is_some_and(|entry| entry.known == Known::Came)
        };
        let has_no_path = |chain: &&Chain| {
            let ends_open = chain.is_open & !is_driven(chain.realms[0]);
            ends_open | chain.realms.iter().any(by_a_crossing)
        };
        let open = chains.iter().filter(has_no_path);
        let stood: BTreeSet<RealmId> = open
            .filter_map(|chain| chain.realms.last().copied())
            .collect();
        let turn = turn_of(&mut self.asked_by_player, &stood, asks.places_a_beat);
        turn.into_iter().collect()
    }

    /// A gate states a chain at once, from the outermost realm down, as the gateway's own boot and a stored home would.
    #[cfg(test)]
    pub(crate) fn stand(&mut self, chain: &[RealmId]) {
        let above = std::iter::once(None).chain(chain.iter().copied().map(Some));
        for (realm, parent) in chain.iter().zip(above) {
            let entry = Entry {
                parent,
                known: way(*realm, Known::Stored),
                stays: [None; STAYS],
                heard: None,
            };
            let _ = self.entries.insert(*realm, entry);
        }
    }

    /// How many realms the book holds (the gates' reading), and which.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.entries.keys().copied()
    }
}

/// How a pair of a path is known: what the world holds stands for good, and a driven realm the way `driven` says.
fn way(realm: RealmId, driven: Known) -> Known {
    if is_driven(realm) {
        driven
    } else {
        Known::World
    }
}

/// ★ THE NEXT `count` OF `all` after the last ones, going round by their names: how a beat asks for its share of what
/// stands, so that in some beats each one had its turn. A beat with none of them keeps the place in the round.
pub(crate) fn turn_of(
    last: &mut Option<RealmId>,
    all: &BTreeSet<RealmId>,
    count: usize,
) -> Vec<RealmId> {
    let after = all.range((last.map_or(Unbounded, Excluded), Unbounded));
    let before = last.iter().flat_map(|last| all.range(..=*last));
    let turn: Vec<RealmId> = after.chain(before).take(count).copied().collect();
    *last = turn.last().copied().or(*last);
    turn
}
