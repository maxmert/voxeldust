//! ★ F7-9, NO PASS OVER ALL AT EACH TICK (ruling PH75; the step 1 plan's §3.105; the track's decisions under PH30, NOT A
//! RULING): two indexes of the shard's book of copies ([`Dots`]), kept beside the book in the same resource.
//! - THE COPIES THAT WAIT ([`WaitingCopies`], D-PHYS-1 (vvvvv)): each copy that waits for the directory (a login before
//!   its grant, an input slot before its grant, a departing copy before its revoke) with the local tick of its next ask.
//!   The pass at each tick visits the due entries alone; a copy that still waits asks, and its next ask is one retry
//!   interval later ([`next_ask`]).
//! - THE TOMBSTONES ([`Tombstones`], D-PHYS-1 (mmmmm)): each copy that holds nothing of its thing, whose thing's holder
//!   is elsewhere, and that nothing else ends, with the start of its life and its state at that start. At the end of the
//!   rows' life (W, [`crate::stub::lives`]) the copy leaves the book, where it is still the same tombstone and no crossing
//!   of its thing is in flight here.
//!
//! Owns: the two indexes, the rule of the next ask, the end of a tombstone and the check that the waiting copies are
//! indexed. Does NOT own: what a copy asks ([`crate::stub::realm_head`]'s `pending_grant_op`), where a copy starts to wait
//! or becomes a tombstone (the callers: the attach, the input slot, the log-out, a silent copy's end; the stale rule, the
//! rule at a paused copy's head, the order to a former holder, the head of an input slot that names another holder), nor
//! the other ends of a copy (a log-out's end, a head with no record, the destination's band exit). Nothing here reads
//! what a thing is or what kind of realm holds it (HR2, PH55).
//!
//! **Example.** 500 players log in to the home planet at the start of a 2 s cut of the link between the planet's shard
//! and the orchestrator, and the retry interval is 10 ticks. The shard sends 5 000 asks in place of 50 000, and at each
//! tick it visits its waiting copies that are due, never its whole book.
//!
//! Cost: one entry for each waiting copy and one life for each tombstone; a join, a start and an end cost a lookup; each
//! pass reads its due entries alone. Crash: both indexes are in RAM, as the book is, and a restart drops all three.

use crate::authority::Authority;
use crate::stub::lives::{Lives, is_over};
use crate::stub::{Dot, Dots, RequestInFlight, StubStats};
use std::collections::BTreeMap;
use vd_core::SessionId;

/// ★ The indexes that F7-9 keeps beside the book of copies (the second field of [`Dots`]).
#[derive(Debug, Default)]
pub struct CopyIndexes {
    /// The copies that wait for the directory, each with the tick of its next ask.
    pub(crate) waiting: WaitingCopies,
    /// The tombstones, each with the start of its life and its state at that start.
    pub(crate) tombs: Tombstones,
}

/// ★ WHAT WAITS FOR THE DIRECTORY (part (a)): each one, by its key, with the local tick of its next ask, in the order
/// of those ticks. An entry of one that waits no more, or that left, leaves at its next due pass. ★ F8-13 (ruling PH83;
/// the step 1 plan's §3.114 part (a)): one index for each kind of key, the copies by their session ([`WaitingCopies`])
/// and the children that want a lease by their realm (`crate::stub::lease_asks`).
#[derive(Debug)]
pub struct Waiting<K> {
    due: Lives<K>,
}

/// ★ THE COPIES THAT WAIT, each one by its session.
pub type WaitingCopies = Waiting<SessionId>;

impl<K> Default for Waiting<K> {
    fn default() -> Self {
        Waiting {
            due: Lives::default(),
        }
    }
}

impl<K: Copy + Ord> Waiting<K> {
    /// The one of `key` waits: its next ask is at the local tick `at`, or at the tick that it holds already where that
    /// one is earlier (a new wait never delays an ask; an attach that comes again never brings one forward).
    pub(crate) fn join(&mut self, key: K, at: u64) {
        let due = self.due.since(key).map_or(at, |held| held.min(at));
        self.due.start(key, due);
    }

    /// Whether the one of `key` has an entry.
    pub(crate) fn is_indexed(&self, key: K) -> bool {
        self.due.since(key).is_some()
    }

    /// ★ F8-13: how many wait (a gate's reading).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.due.len()
    }

    /// The entries due at the local tick `now`, each one taken out of the index (the caller puts back each one that
    /// still waits, at its next ask).
    pub(crate) fn take_due(&mut self, now: u64) -> Vec<K> {
        let mut due = Vec::new();
        while let Some((_, key)) = self.due.first().filter(|(at, _)| *at <= now) {
            self.due.end(key);
            due.push(key);
        }
        due
    }
}

/// ★ THE NEXT ASK OF A COPY THAT STILL WAITS (part (a)): one retry interval after `now` (`retry`, the shard's cadence of
/// its re-reads of the directory, `StubConfig::realm_recheck_interval`). An interval of 0 asks at each pass, as before
/// F7-9: the entry is due at `now`, which the next pass has reached, also where the local clock does not move (a unit
/// rig). Example: a login asks at tick 1 and, with no answer, again at ticks 11, 21 and 31 at an interval of 10 ticks.
pub(crate) fn next_ask(now: u64, retry: u64) -> u64 {
    now.saturating_add(retry)
}

/// ★ What a tombstone holds still at the end of its life for it to leave: its authority, its grant and its adopt. A step
/// that makes the copy live again (a return that lands on it, a promote, a grant) changes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TombState {
    authority: Authority,
    granted: bool,
    adopting: bool,
}

impl TombState {
    /// The state of `dot` now.
    pub(crate) fn of(dot: &Dot) -> TombState {
        TombState {
            authority: dot.authority,
            granted: dot.granted,
            adopting: dot.adopting,
        }
    }
}

/// ★ THE TOMBSTONES (part (b)): each copy that holds nothing of its thing, with the start of its life and its state at
/// that start.
#[derive(Debug, Default)]
pub struct Tombstones {
    lives: Lives<SessionId>,
    state: BTreeMap<SessionId, TombState>,
}

impl Tombstones {
    /// The copy of `session` is a tombstone in the state `state` from the local tick `now`. The same state again keeps the
    /// life that runs (a head that comes again for the same copy); another state starts a new life.
    pub(crate) fn start(&mut self, session: SessionId, state: TombState, now: u64) {
        if self.state.get(&session) != Some(&state) {
            self.lives.start(session, now);
            self.state.insert(session, state);
        }
    }

    /// The copy of `session` is no tombstone any more (a new adopt of it): its life ends, and it does not leave.
    pub(crate) fn end(&mut self, session: SessionId) {
        self.lives.end(session);
        self.state.remove(&session);
    }

    /// ★ F8-7 (ruling PH77; the step 1 plan's §3.107 item 3): whether the copy of `session` is a tombstone now.
    pub(crate) fn holds(&self, session: SessionId) -> bool {
        self.state.contains_key(&session)
    }
}

/// ★ THE END OF THE TOMBSTONES (part (b)): at the local tick `now`, each tombstone whose life `life` (W) is over leaves
/// the book where its copy is still the same tombstone and no crossing of its thing is in flight here. It leaves
/// silently: its thing lives elsewhere, so no word goes to its gateway, and it was drawn by no one (it simulates
/// nothing). Each leave is counted by `tombstones_ended`. A life of a copy that changed or left ends with no leave. `life`
/// 0 is disarmed (unit rigs). Example: 100 players come back to System 7 from a galaxy whose links were cut; the galaxy's
/// 100 fenced copies leave 256 ticks later, and no player loses anything.
pub(crate) fn end_tombstones(
    dots: &mut Dots,
    now: u64,
    life: u32,
    in_flight: &RequestInFlight,
    stats: &mut StubStats,
) {
    let Dots(book, indexes) = dots;
    let tombs = &mut indexes.tombs;
    while let Some((_, session)) = tombs
        .lives
        .first()
        .filter(|(since, _)| is_over(*since, now, life))
    {
        tombs.lives.end(session);
        let state = tombs.state.remove(&session);
        let leaves = book.get(&session).is_some_and(|dot| {
            (Some(TombState::of(dot)) == state) & !in_flight.0.contains_key(&dot.entity)
        });
        if leaves {
            book.remove(&session);
            stats.tombstones_ended += 1;
        }
    }
}

/// ★ FACT (c2)'s RULE (part (b); §3.105 items 2 (c) and 8a (v)): at a head of `entity`'s own key that names another
/// holder, an input slot of the thing here (adopting, not granted) with no crossing of the thing in flight here holds
/// nothing of it, and its life as a tombstone starts at the local tick `now`. A login before its grant keeps today's rule.
/// ★ CORRECTED after the build's first runs (item 9, correction A): where the head's key is `locked` by a hand-over (the
/// directory's `in_transfer`: a crossing of the thing is in flight, and its commit has not cleared the lock), the slot can
/// be that crossing's destination copy, so its life ends there and the slot stays; an unlocked head starts it again.
/// Example: a late input slot of a player that a re-home took to the planet; its head names the planet's shard with no
/// lock, and the slot leaves after the rows' life. The slot of a player's crossing into the galaxy asks for its head
/// while the orchestrator is down for 20 s; each answer names System 7 with the key locked, so the slot waits for its
/// commit.
pub(crate) fn slot_at_foreign_head(
    entity: vd_core::EntityId,
    locked: bool,
    in_flight: &RequestInFlight,
    dots: &mut Dots,
    now: u64,
) {
    let Dots(book, indexes) = dots;
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let slot = book
        .copies_of(entity)
        .filter(|_| !in_flight.0.contains_key(&entity))
        .find(|(_, d)| (d.entity == entity) & d.adopting & !d.granted);
    if let Some((session, dot)) = slot {
        if locked {
            indexes.tombs.end(session);
        } else {
            indexes.tombs.start(session, TombState::of(dot), now);
        }
    }
}

impl Dots {
    /// ★ F7-9 (§3.105 part (a)): whether the copy of `session` is in the index of the copies that wait. Gate 2 reads it.
    #[cfg(test)]
    pub(crate) fn is_in_wait_index(&self, session: SessionId) -> bool {
        self.1.waiting.is_indexed(session)
    }

    /// ★ THE CHECK OF THE HARNESS (§3.105 part (a)): whether each copy of the book that waits for the directory is in the
    /// index of the copies that wait. The harness asks it after each step of each shard; the game never walks its book for
    /// it.
    pub fn waiting_copies_are_indexed(&self) -> bool {
        self.0
            .iter()
            .filter(|(_, dot)| dot.waits_for_directory())
            .all(|(session, _)| self.1.waiting.is_indexed(*session))
    }
}
