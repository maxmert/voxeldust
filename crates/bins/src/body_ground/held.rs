//! ★ THE BODIES' GROUND AT ONE INSTANT, as a floor reads it (F8-15d, rule W; the step 1 plan's §3.122), and which of its
//! tiles changed (F8-17a, rule (f); §3.127).
//!
//! The books are changed by [`Held::lands`] and [`Held::leaves`] alone, which note the tile. So no change goes by unsaid, and a reader that keeps
//! something of the ground ([`crate::ground`]'s cells) knows which of it is old.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;

use super::{Ground, slot};
use crate::fine_source::LKey;

/// How many changes are remembered. A tick lands at most as many tiles as its loaders take, and lets go what a crowd left; a reader that heard nothing for
/// longer than so many reads all of it again.
const CHANGES_KEPT: usize = 512;

/// ★ HOW FAR FROM A TILE'S EDGE ITS GROUND IS READ, metres, where no river reads a farther bank: two samples and a half of the 128 m level are 320, and a
/// channel that is narrower than a cell of its level reads the ground of its bank, at most 128 m away.
const REACH_M: i64 = 512;

/// How far round a bank its ground is read, metres: those 320.
const ROUND_A_BANK_M: i64 = 320;

/// How far a river reads a bank as a rule, metres: a cell of the 128 m level.
const NEAR_BANK_M: i64 = 128;

/// ★ The ground as it stands now: nothing is copied, and what stands and what comes are read together.
#[derive(Clone, Debug)]
pub struct Held {
    /// The 128 m book and the 16 m book.
    books: [Arc<FineBook>; 2],
    changes: Arc<Changes>,
    coming: Arc<BTreeSet<LKey>>,
    never: Arc<BTreeSet<LKey>>,
    /// ★ How far the rivers of a tile read a bank, metres, for the few tiles where that is farther than [`NEAR_BANK_M`] (rule (w)).
    far_banks: Arc<BTreeMap<LKey, i64>>,
}

/// Which tiles came, went or were made again: how many changes there were so far, and the last ones, the newest at the end.
#[derive(Clone, Debug, Default)]
struct Changes {
    count: u64,
    last: VecDeque<LKey>,
}

impl Held {
    /// Books that hold what they hold: nothing changed so far.
    pub(super) fn of(books: [FineBook; 2]) -> Held {
        Held {
            books: books.map(Arc::new),
            changes: Arc::default(),
            coming: Arc::default(),
            never: Arc::default(),
            far_banks: Arc::default(),
        }
    }

    /// The 128 m book and the 16 m book.
    #[must_use]
    pub fn books(&self) -> &[Arc<FineBook>; 2] {
        &self.books
    }

    /// The book of a level.
    #[must_use]
    pub fn book(&self, level: FineLevel) -> &Arc<FineBook> {
        &self.books[slot(level)]
    }

    /// ★ The tiles that a body needs and that are on their way from the realm's own store.
    #[must_use]
    pub fn coming(&self) -> &BTreeSet<LKey> {
        &self.coming
    }

    /// The tiles that a body needs and that can never be made.
    #[must_use]
    pub fn never(&self) -> &BTreeSet<LKey> {
        &self.never
    }

    /// ★ Whether a river of some tile reads a bank farther away than a river may as a rule.
    pub(super) fn has_far_banks(&self) -> bool {
        !self.far_banks.is_empty()
    }

    /// How far the rivers of a tile read a bank, metres, where that is farther than as a rule; else nought.
    pub(super) fn far_bank_m(&self, key: LKey) -> i64 {
        self.far_banks.get(&key).copied().unwrap_or(0)
    }

    /// ★ HOW FAR FROM A TILE'S EDGE ANY GROUND THAT IS HELD NOW CAN READ THE TILE, metres (rule (w)): as far as the river that reads the farthest bank.
    #[must_use]
    pub fn reach_m(&self) -> i64 {
        let farthest = self.far_banks.values().max();
        farthest.map_or(REACH_M, |far_m| REACH_M.max(far_m + ROUND_A_BANK_M))
    }

    /// ★ THE GROUND OF A TILE LANDS, in the place of an older one.
    pub(super) fn lands(&mut self, key: LKey, ground: Ground) {
        let Ground {
            heights,
            links,
            channels,
            bank_m,
            ..
        } = ground;
        let book = self.change(key);
        book.remove(key.1);
        book.insert_ground(key.1, heights);
        book.insert_rivers_built(key.1, links, channels);
        self.reads_a_bank(key, bank_m);
    }

    /// The ground of a tile leaves the memory.
    pub(super) fn leaves(&mut self, key: LKey) {
        self.change(key).remove(key.1);
        self.reads_a_bank(key, 0);
    }

    /// The rivers of a tile read a bank so far away from now on.
    fn reads_a_bank(&mut self, key: LKey, bank_m: i64) {
        let is_far = bank_m > NEAR_BANK_M;
        if is_far | self.far_banks.contains_key(&key) {
            let far_banks = Arc::make_mut(&mut self.far_banks);
            far_banks.remove(&key);
            far_banks.extend(is_far.then_some((key, bank_m)));
        }
    }

    /// ★ THE BOOK OF THE TILE `key`, FOR A CHANGE OF THAT TILE: the one place where a book changes. (The book is copied for a
    /// change alone, and only where somebody reads it at that moment.)
    fn change(&mut self, key: LKey) -> &mut FineBook {
        let changes = Arc::make_mut(&mut self.changes);
        changes.count += 1;
        changes.last.push_back(key);
        if changes.last.len() > CHANGES_KEPT {
            changes.last.pop_front();
        }
        Arc::make_mut(&mut self.books[slot(key.0)])
    }

    /// How many changes of a tile there were so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.changes.count
    }

    /// The tiles that changed since a reader heard `heard` changes; None where more of them did than are remembered.
    #[must_use]
    pub fn changed_since(&self, heard: u64) -> Option<Vec<LKey>> {
        let kept = self.changes.last.len();
        let missed = usize::try_from(self.changes.count - heard).ok()?;
        let first = kept.checked_sub(missed)?;
        Some(self.changes.last.range(first..).copied().collect())
    }

    /// A tile is on its way, or not any more.
    pub(super) fn comes(&mut self, key: LKey, is_in: bool) {
        sets_member(&mut self.coming, key, is_in);
    }

    /// A tile can never be made, or it is not asked for any more.
    pub(super) fn never_comes(&mut self, key: LKey, is_in: bool) {
        sets_member(&mut self.never, key, is_in);
    }
}

/// A tile joins a shared set, or leaves it. (The set is copied for a change alone, and only where somebody reads it at
/// that moment.)
fn sets_member(set: &mut Arc<BTreeSet<LKey>>, key: LKey, is_in: bool) {
    if set.contains(&key) == is_in {
        return;
    }
    let set = Arc::make_mut(set);
    if is_in {
        set.insert(key);
    } else {
        set.remove(&key);
    }
}
