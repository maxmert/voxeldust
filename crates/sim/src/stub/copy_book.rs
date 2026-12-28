//! ★ THE BOOK OF COPIES (F7-9b; ruling PH76; the step 1 plan's §3.106; D-PHYS-1 (qqqq); the track's decisions under
//! PH30, NOT A RULING): the copies of the players that this shard holds, kept by the session, with an index by the thing.
//!
//! Owns: the map of the copies and the index from each thing to its copies; the changes of the keys (`insert`, `remove`,
//! `clear`, a book built from a list), each of which keeps the index; the search by the thing ([`CopyBook::copies_of`]);
//! ★ the record of each copy that waits for its promote, as its source shipped it (F8-16a; the step 1 plan's §3.124 item
//! 4), which leaves with the copy; ★ the inputs of each copy that wait for their steps (F8-16b; `stub::late_inputs`), which
//! leave with it too; and the check of the index, of the records and of the inputs
//! ([`CopyBook::copies_are_indexed_by_thing`]).
//!
//! Does NOT own: what a copy is ([`Dot`]), nor any rule of a hand-over or of the law. A change of a copy goes through
//! `get_mut`, `iter_mut` and `values_mut`, which cannot change a key. A read goes through [`Deref`] to the map, which is
//! read-only. No code writes a copy's thing after its birth (the step 1 plan's §3.106 fact (c)): a text fence refuses a
//! new writer (`tests/tests/crate_isolation.rs`), and the rig and the harness check the index after each tick and each
//! step. Nothing here reads what a thing is or what kind of realm holds it (HR2, PH55).
//!
//! **Example.** 10 000 players stand on the home planet, and one of them walks out into System 7. The demote of that
//! player reads the index and finds its one copy. It reads no copy of the other 9 999 players.
//!
//! Cost: one pair for each copy, and one more change of a tree at each change of a key. Crash: the index is in RAM, as
//! the book is, and a restart drops both.

use crate::stub::late_inputs::{LateInput, LateInputs};
use crate::stub::{Dot, Handed};
use std::collections::{BTreeMap, BTreeSet, btree_map};
use std::ops::Deref;
use vd_core::{EntityId, SessionId};

/// The book of copies: the map by the session and the index by the thing (see the module's doc).
#[derive(Debug, Default)]
pub struct CopyBook {
    /// Each copy, by its session.
    copies: BTreeMap<SessionId, Dot>,
    /// One pair for each copy: its thing, then its session. Ordered by the thing, then by the session.
    by_thing: BTreeSet<(EntityId, SessionId)>,
    /// ★ The record of the crossing that landed on a copy, by the copy's session, until its promote (F8-16a).
    records: BTreeMap<SessionId, Handed>,
    /// ★ The inputs that wait for their steps, by the copy's session (F8-16b, rule 6).
    late: LateInputs,
}

impl CopyBook {
    /// Puts `dot` under `session` and returns the copy that it replaces, if any. The index loses the pair of the copy that
    /// it replaces and gets the new one: the join puts a body under a session that can hold a copy of another thing.
    pub fn insert(&mut self, session: SessionId, dot: Dot) -> Option<Dot> {
        let replaced = self.copies.insert(session, dot);
        if let Some(old) = &replaced {
            self.by_thing.remove(&(old.entity, session));
        }
        self.by_thing.insert((dot.entity, session));
        self.records.remove(&session);
        self.late.forget(&session);
        replaced
    }

    /// Takes the copy of `session` out of the book, with its pair.
    pub fn remove(&mut self, session: &SessionId) -> Option<Dot> {
        let removed = self.copies.remove(session);
        if let Some(old) = &removed {
            self.by_thing.remove(&(old.entity, *session));
        }
        self.records.remove(session);
        self.late.forget(session);
        removed
    }

    /// Empties the book, its index, its records and its inputs.
    pub fn clear(&mut self) {
        self.copies.clear();
        self.by_thing.clear();
        self.records.clear();
        self.late.clear();
    }

    /// ★ AN INPUT OF THE COPY OF `session` WAITS FOR ITS STEP (F8-16b, rule 6); the copy keeps `most` of them.
    pub(crate) fn keep_input(&mut self, session: SessionId, late: LateInput, most: usize) {
        self.late.keep(session, late, most);
    }

    /// ★ Whether an input of the copy of `session` waits for its step.
    pub(crate) fn an_input_waits(&self, session: &SessionId) -> bool {
        self.late.waits(session)
    }

    /// ★ Each copy with its session, to change, in the order of the sessions; and the inputs that wait.
    pub(crate) fn with_their_inputs(
        &mut self,
    ) -> (btree_map::IterMut<'_, SessionId, Dot>, &mut LateInputs) {
        (self.copies.iter_mut(), &mut self.late)
    }

    /// ★ A CROSSING LANDED ON THE COPY of `session`, which waits for its promote now (F8-16a; the step 1 plan's §3.124
    /// item 4): the book keeps its record `came`, in the place of an older one.
    pub(crate) fn keep_record(&mut self, session: SessionId, came: Handed) {
        self.records.insert(session, came);
    }

    /// ★ The record of the crossing that landed on the copy of `session`, out of the book: its promote or its re-home came.
    pub(crate) fn take_record(&mut self, session: &SessionId) -> Option<Handed> {
        self.records.remove(session)
    }

    /// The copy of `session`, to change. A change of a copy cannot change its key, and no code changes its thing.
    pub fn get_mut(&mut self, session: &SessionId) -> Option<&mut Dot> {
        self.copies.get_mut(session)
    }

    /// Each copy with its session, to change, in the order of the sessions.
    pub fn iter_mut(&mut self) -> btree_map::IterMut<'_, SessionId, Dot> {
        self.copies.iter_mut()
    }

    /// Each copy, to change, in the order of the sessions.
    pub fn values_mut(&mut self) -> btree_map::ValuesMut<'_, SessionId, Dot> {
        self.copies.values_mut()
    }

    /// ★ THE SEARCH BY THE THING: the copies of `entity` with their sessions, in the order of the sessions. A pass over
    /// the book meets them in the same order, so each search finds the same copy as a pass did (§3.106 fact (e)). It
    /// reads the pairs of `entity` alone.
    pub fn copies_of(&self, entity: EntityId) -> impl Iterator<Item = (SessionId, &Dot)> + '_ {
        self.by_thing
            .range((entity, SessionId(u128::MIN))..=(entity, SessionId(u128::MAX)))
            .map(|(_, session)| (*session, &self.copies[session]))
    }

    /// ★ THE CHECK OF THE RIG AND OF THE HARNESS: whether the index holds exactly one pair for each copy, and nothing
    /// else, and whether each record and each input that waits belongs to a copy of the book. A full pass, for a test and
    /// for the harness only.
    pub fn copies_are_indexed_by_thing(&self) -> bool {
        (self.by_thing.len() == self.copies.len())
            & self
                .copies
                .iter()
                .all(|(session, dot)| self.by_thing.contains(&(dot.entity, *session)))
            & self
                .records
                .keys()
                .chain(self.late.sessions())
                .all(|session| self.copies.contains_key(session))
    }

    /// A book built from a map, with its index.
    fn from_map(copies: BTreeMap<SessionId, Dot>) -> Self {
        let by_thing = copies
            .iter()
            .map(|(session, dot)| (dot.entity, *session))
            .collect();
        Self {
            copies,
            by_thing,
            records: BTreeMap::new(),
            late: LateInputs::default(),
        }
    }
}

impl Deref for CopyBook {
    type Target = BTreeMap<SessionId, Dot>;

    /// The map of the copies, read-only: a read cannot change the index.
    fn deref(&self) -> &Self::Target {
        &self.copies
    }
}

impl FromIterator<(SessionId, Dot)> for CopyBook {
    /// A book built from a list of copies (a fixture's form).
    fn from_iter<I: IntoIterator<Item = (SessionId, Dot)>>(iter: I) -> Self {
        Self::from_map(iter.into_iter().collect())
    }
}
