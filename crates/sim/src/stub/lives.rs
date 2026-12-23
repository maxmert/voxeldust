//! ★ THE LIFE OF A ROW AND OF A WAIT (D3; slice 2's part 2d; rulings PH48 and PH49; the step 1 plan's §3.68 item 2; the
//! track's decisions under PH30): three books of a hand-over's destination hold entries that must leave after W ticks
//! (`StubConfig::rows_life_ticks`), and this module holds the one rule and the one index that they share (HR3):
//! - the rows of a hand-over (`AppliedSteps`): W ticks after the last NEW row;
//! - a crossing that waits for its dot (`PendingCrossings`): W ticks after it came;
//! - a step that waits for the directory's head of its thing (`PlacingSteps`): W ticks after it came.
//!
//! Owns: the start of each entry's life and the order of the starts ([`Lives`]), when a life is over ([`is_over`]), and
//! which of two steps for one thing waits ([`step_in_wait`]). Does NOT own: what an entry is, or what its end does. Each
//! book keeps its own entries and counts its own losses. Nothing here reads what a thing is (HR2).
//!
//! **Example.** A crate goes from System 7 into the galaxy. The galaxy's shard writes the rows of the crate's batch and
//! promote, and the life of these rows starts at the last one. 256 ticks later (5.12 s at 50 Hz) both rows leave
//! together. A copy of the batch that comes after that meets the crate's own state, never a row.
//!
//! Cost: one entry for each life; a start, an end and a look at the first entry each cost a lookup; the end of a drain
//! reads the due entries only. Crash: the lives are in RAM, as the entries are, and a restart drops both.

use std::collections::{BTreeMap, BTreeSet};
use vd_core::{Fence, TransferId};

/// The lives of one book's entries: when each one started, by its key, and the same starts in the order of their ticks.
/// The methods are straight lines (HR5): the choice of what is due is [`is_over`], in the book that reads it.
#[derive(Debug)]
pub(crate) struct Lives<K> {
    since: BTreeMap<K, u64>,
    order: BTreeSet<(u64, K)>,
}

impl<K> Default for Lives<K> {
    fn default() -> Self {
        Lives {
            since: BTreeMap::new(),
            order: BTreeSet::new(),
        }
    }
}

impl<K: Copy + Ord> Lives<K> {
    /// The life of `key` starts at the local tick `now`; an older start of it no longer counts.
    pub(crate) fn start(&mut self, key: K, now: u64) {
        let old = self.since.insert(key, now).unwrap_or(now);
        self.order.remove(&(old, key));
        self.order.insert((now, key));
    }

    /// The life of `key` ends (a key with no life is a no-op).
    pub(crate) fn end(&mut self, key: K) {
        let since = self.since.remove(&key).unwrap_or(0);
        self.order.remove(&(since, key));
    }

    /// The life that started first, with its start.
    pub(crate) fn first(&self) -> Option<(u64, K)> {
        self.order.first().copied()
    }

    /// ★ F7-9 (the step 1 plan's §3.105): the start of `key`'s life, where it has one.
    pub(crate) fn since(&self, key: K) -> Option<u64> {
        self.since.get(&key).copied()
    }

    /// ★ F8-13: how many lives run (a gate's reading).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.since.len()
    }
}

/// ★ WHETHER A LIFE IS OVER: an entry that started at `since` leaves at the end of the drain of the local tick
/// `since + life`. `life` 0 is disarmed (unit rigs only): no life ends. Monomorphic (HR5).
///
/// Example: rows written at tick 10 with W = 256 are there at tick 265 and leave at tick 266.
pub(crate) fn is_over(since: u64, now: u64, life: u32) -> bool {
    (life != 0) & (since.saturating_add(u64::from(life)) <= now)
}

/// What a step that comes does where another step for the same thing may wait already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InWait {
    /// The same step again (the same hand-over at the same fence): the one that waits stays, with its start.
    Same,
    /// The step that comes has an older fence than the one that waits: it is refused.
    Older,
    /// No step waits, or one at an equal or older fence: the step that comes takes the place, and its wait starts.
    Takes,
}

/// ★ WHICH STEP WAITS: `held` is the fence and the hand-over of the step that waits for the thing, `comes` those of the
/// step that comes. The one rule of both waiting books (`PendingCrossings`, `PlacingSteps`). Monomorphic (HR5).
///
/// Example: a player went from System 7 into the galaxy (fence 2), came back (fence 3) and leaves again (fence 4). The
/// galaxy holds the crossing at fence 4 until the player's dot is adopted. A late copy of the crossing at fence 2 comes:
/// it is refused, and the crossing at fence 4 keeps its place and its start.
pub(crate) fn step_in_wait(
    held: Option<(Fence, TransferId)>,
    comes: (Fence, TransferId),
) -> InWait {
    match held {
        Some(same) if same == comes => InWait::Same,
        Some((fence, _)) if comes.0.is_stale_against(fence) => InWait::Older,
        Some(_) | None => InWait::Takes,
    }
}
