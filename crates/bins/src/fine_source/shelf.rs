//! ★ THE SHELF: THE GROUND'S RECORDS AS A TICK READS THEM (F8-15d, ruling PH83; the step 1 plan's §3.122).
//!
//! WHY. The provider held every tile that a view read, decoded: about 2 GB for each place that somebody stands at (READ
//! OFF A RUNNING WORLD: 6.3 GB for two players). A record is read from the realm's own store now, at the moment that it
//! goes out, and nothing of it stays in the memory.
//!
//! - ★ NOTHING COLD IS READ (F8-17a, §3.127, rule (b)). What the shelf knows of a record it says at once: this provider
//!   alone writes them. What it does not know it asks for, and a thread reads the disk ([`super::reader`]): the shelf says
//!   [`Said::Asked`], and a later tick knows. A shard with no store has no reader, and so has a test's rig: their shelf
//!   looks into the store itself.
//! - ★ WHAT WAS ASKED FOR IS TAKEN (rule (u)). Two memories have a bound: what the shelf knows of the records, and which of them were read lately. Neither forgets
//!   what somebody still waits for: an answer stays for [`KNOWN_KEPT`] / 2 later ones at least ([`Memory`]), and of the records that were read those go
//!   first that somebody took ([`Warm`]).
//! - ★ WHAT GOES OUT WAS ASKED FOR BEFORE (rule (v)). A read for a gateway takes what is at hand ([`Shelf::at_hand`]) and asks for nothing. What goes out next is
//!   asked for by itself ([`Shelf::comes`]), in the order in which it goes, and no more of it than the shelf holds until then ([`Shelf::room_ahead`]).
//! - THE STORE SHOWS A RECORD ONLY AFTER ITS BATCH IS WRITTEN: a commit waits for the batch before it and never for its
//!   own. So what this tick or the last one wrote stands here ([`Shelf::put`]) until the next tick has waited for it
//!   ([`Shelf::turn`]). The same holds for a record that was taken back: nobody reads it from that moment on.
//! - ONE COMMIT A TICK, at its end, where something was written ([`Shelf::commit`]).
//! - A SHARD WITH NO STORE keeps here what its open places name, until they let it go ([`Shelf::forget`]).
//! - A RECORD THAT DOES NOT READ is no record: it leaves the store at the next turn, and the work makes it again.
//!
//! **Example.** The planet's shard finishes a tile of the home belt at one tick, and three pilots over it get it in
//! that same tick, out of this shelf. At the next tick the store has it, and an hour later a fourth pilot gets it from
//! the disk.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use vd_core::pose::RealmId;
use vd_sim::io::{Bytes, Store};
use vd_sim::stub::built_store::{
    FINE_PART_BYTES, FineAt, FineForm, delete_fine_parts, delete_fine_record, fine_part_key,
    fine_parts, fine_tile_prefix, read_fine_record, read_fine_span, write_fine_parts,
    write_fine_record,
};
use vd_sim::stub::fine_ship::{Cargo, FineName, Unread};
use vd_terrain::fine::tile::owes_runon_fold;
use vd_terrain::plants::record::{PLANTS_PIECE, Piece, ROCKS_PIECE, piece_of};
use vd_wire::channels::BulkMsg;

use super::reader::{Found, Question, Reader, Turn, far_of};
use crate::body_ground::Source;

/// How many records the shelf remembers at most, whether they stand. What it forgot costs a reader a look when it is asked for again.
pub(super) const KNOWN_KEPT: usize = 65_536;

/// How many bytes of records count as read lately: a quarter of the pages that the store's engine keeps in its memory
/// (0.9 GB, the oldest ones go), so a record that counts is there.
const WARM_BYTES: usize = 256 << 20;

/// For how many bytes a record is taken before the first one of its kind was read.
const SIZE_GUESS: usize = 256 << 10;

/// The bytes that hold a stored plants record's piece length and the piece's head ([`piece_of`]).
const PIECE_HEAD_BYTES: usize = 4 + 9;

/// How many parts a record of `bytes` is cut into, for the store and for the wire alike.
fn parts_of(bytes: usize) -> usize {
    fine_parts(bytes) as usize
}

/// ★ WHAT THE REALM'S SHELF SAYS OF A RECORD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Said<T> {
    /// It stands.
    Here(T),
    /// It does not.
    Gone,
    /// The disk is asked: a later tick knows.
    Asked,
}

impl<T> Said<T> {
    /// What stands, where something does.
    pub fn of(here: Option<T>) -> Said<T> {
        here.map_or(Said::Gone, Said::Here)
    }

    /// What `by` says of the one that stands.
    pub fn then<U>(self, by: impl FnOnce(T) -> Said<U>) -> Said<U> {
        match self {
            Said::Here(here) => by(here),
            Said::Gone => Said::Gone,
            Said::Asked => Said::Asked,
        }
    }

    /// `by` of the one that stands.
    pub fn map<U>(self, by: impl FnOnce(T) -> U) -> Said<U> {
        self.then(|here| Said::Here(by(here)))
    }
}

/// ★ HOW A RECORD IS ASKED FOR where the shelf does not know it: whose turn it is, whether all of it is read, whether a
/// view waits for the answer, and whether the tile's far copies are looked for with it ([`How::or_far`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct How {
    pub turn: Turn,
    pub warms: bool,
    pub is_news: bool,
    pub or_far: bool,
}

impl How {
    /// What goes out next: all of it.
    pub(super) const OUT: How = How {
        turn: Turn::Next,
        warms: true,
        is_news: true,
        or_far: false,
    };

    /// A view's look.
    pub(super) const VIEW: How = How {
        turn: Turn::Views,
        warms: false,
        is_news: true,
        or_far: false,
    };

    /// The work's own look.
    pub(super) const fn work(turn: Turn) -> How {
        How {
            turn,
            warms: false,
            is_news: false,
            or_far: false,
        }
    }

    /// ★ The same, and who asks reads the tile's far copies where it does not stand whole: the disk looks for both in one go.
    pub(super) const fn or_far(self, or_far: bool) -> How {
        How { or_far, ..self }
    }

    /// The question that serves both.
    fn with(self, other: How) -> How {
        How {
            turn: self.turn.min(other.turn),
            warms: self.warms | other.warms,
            is_news: self.is_news | other.is_news,
            or_far: self.or_far | other.or_far,
        }
    }

    /// Whether the question that waits for this one serves who asks that way.
    fn serves(self, both: How) -> bool {
        (self.turn == both.turn) & (self.warms == both.warms) & (self.or_far == both.or_far)
    }
}

/// What the store has of a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Known {
    Gone,
    /// Whether it owes the run-on fold, and its rows.
    Stands {
        owes: bool,
        parts: u32,
    },
}

/// ★ WHAT THE SHELF KNOWS OF THE STORE'S RECORDS, in two halves. A full young half takes the place of the old one, which goes. So what is known stays for as many
/// later ones as a half holds, and longer: whoever waits for two answers, or was asked for in one tick with sixty thousand others, finds the first one.
#[derive(Default)]
struct Memory {
    young: BTreeMap<FineAt, Known>,
    old: BTreeMap<FineAt, Known>,
}

impl Memory {
    fn get(&self, at: &FineAt) -> Option<Known> {
        self.young.get(at).or_else(|| self.old.get(at)).copied()
    }

    fn knows(&mut self, at: &FineAt, known: Known) {
        if self.young.len() >= KNOWN_KEPT / 2 {
            self.old = std::mem::take(&mut self.young);
        }
        self.young.insert(*at, known);
    }

    fn goes(&mut self, at: &FineAt) -> Option<Known> {
        let old = self.old.remove(at);
        self.young.remove(at).or(old)
    }
}

/// A record that was read lately: its place in the order, its bytes, and whether somebody took it since.
#[derive(Clone, Copy)]
struct Near {
    n: u64,
    bytes: usize,
    is_taken: bool,
}

/// ★ THE RECORDS THAT WERE READ LATELY, each with its bytes: the store's engine has them in its memory. Past [`WARM_BYTES`] those go first that somebody took, the
/// oldest first, and then the oldest of the others.
#[derive(Default)]
struct Warm {
    of: BTreeMap<FineAt, Near>,
    /// The ones that somebody took, and the others: each one stands in one of the two, at its place.
    order: [BTreeMap<u64, FineAt>; 2],
    bytes: usize,
    last: u64,
    /// ★ How many went that nobody took: the disk read them for nothing. A pilot who turned away had asked for some of them. One that somebody still waits for is asked for
    /// again, so where this number grows the shelf is asked for more than it holds.
    untaken: u64,
}

impl Warm {
    fn comes(&mut self, at: FineAt, bytes: usize) {
        self.goes(&at);
        self.stands(at, bytes, false);
        while self.bytes > WARM_BYTES
            && let Some(first) = self.first()
        {
            let near = self.goes(&first);
            self.untaken += near.map_or(0, |near| u64::from(!near.is_taken));
        }
    }

    /// The next one that goes.
    fn first(&self) -> Option<FineAt> {
        let first = self.order.iter().find_map(BTreeMap::first_key_value);
        first.map(|(_, at)| *at)
    }

    fn stands(&mut self, at: FineAt, bytes: usize, is_taken: bool) {
        self.last += 1;
        let n = self.last;
        self.order[usize::from(!is_taken)].insert(n, at);
        self.of.insert(at, Near { n, bytes, is_taken });
        self.bytes += bytes;
    }

    /// Somebody takes a record: it is read now.
    fn takes(&mut self, at: &FineAt) {
        if self.of.get(at).is_some_and(|near| !near.is_taken)
            && let Some(near) = self.goes(at)
        {
            self.stands(*at, near.bytes, true);
        }
    }

    fn goes(&mut self, at: &FineAt) -> Option<Near> {
        let near = self.of.remove(at)?;
        self.order[usize::from(!near.is_taken)].remove(&near.n);
        self.bytes -= near.bytes;
        Some(near)
    }

    fn bytes_of(&self, at: &FineAt) -> Option<usize> {
        self.of.get(at).map(|near| near.bytes)
    }
}

/// ★ THE RECORDS AS THE TICK READS THEM (see the module's head).
#[derive(Default)]
pub(super) struct Shelf {
    /// What the store does not show yet: the records that this tick or the last one wrote, and the ones taken back
    /// (`None`). In a shard with no store: every record that an open place names.
    fresh: BTreeMap<FineAt, Option<Arc<[u8]>>>,
    /// ★ What the store has, as far as the shelf knows it: this provider alone writes the ground's records, so it stays so
    /// until [`Shelf::put`] or [`Shelf::take_back`].
    known: Memory,
    /// Found in the store, and unreadable: gone at the next turn.
    spoiled: BTreeSet<FineAt>,
    /// Whether this tick owes its commit, and whether the shard has a store at all.
    staged: bool,
    stored: bool,
    /// The plants' records that are on their way to a gateway.
    on_way: BTreeMap<FineAt, Weak<PlantsRead>>,
    /// ★ Who reads the disk; each question that waits for its answer, with its ticket; and the last ticket.
    reader: Option<Reader>,
    asked: BTreeMap<FineAt, (u64, How)>,
    ticket: u64,
    /// What was read lately; and how many bytes the last records of each kind had, about.
    warm: Warm,
    sizes: BTreeMap<(FineForm, u8), usize>,
}

impl Shelf {
    /// ★ From now on `reader` reads the disk.
    pub(super) fn reads_by(&mut self, reader: Reader) {
        self.reader = Some(reader);
    }

    /// Whether another one than the tick reads the disk.
    pub(super) fn has_reader(&self) -> bool {
        self.reader.is_some()
    }

    /// ★ WHAT THE READER FOUND since the last call. Returns the records that a view waits for.
    pub(super) fn hears(&mut self) -> Vec<FineAt> {
        let answers = self.reader.as_ref().map_or_else(Vec::new, Reader::answers);
        let mut news = Vec::new();
        for answer in answers {
            // (Written or taken back meanwhile, or asked for in another way: nobody waits for this answer any more.)
            let Question {
                at, ticket, warms, ..
            } = answer.question;
            let asked = self.asked.get(&at).copied();
            let Some((_, how)) = asked.filter(|(waits, _)| *waits == ticket) else {
                continue;
            };
            self.asked.remove(&at);
            let (found, far) = answer.found.expect("the realm's store reads");
            if let Found::Stands { bytes, .. } = found
                && warms
            {
                self.warm.comes(at, bytes);
                let size = self.sizes.entry((at.form, at.level)).or_insert(bytes);
                *size = (*size * 7 + bytes) / 8;
            }
            self.learns(&at, found);
            if let Some(far) = far.filter(|_| how.or_far) {
                self.learns(&far_of(&at), far);
            }
            if how.is_news {
                news.push(at);
            }
        }
        news
    }

    /// ★ A RECORD IS ASKED FOR, once: a question that waits serves who asks later too, unless this one's turn is before it,
    /// or it needs all of the record, or the far copies too.
    fn ask(&mut self, at: &FineAt, how: How) {
        let waits = self.asked.get(at).copied();
        let both = waits.map_or(how, |(_, waits)| waits.with(how));
        if let Some((ticket, _)) = waits.filter(|(_, waits)| waits.serves(both)) {
            self.asked.insert(*at, (ticket, both));
            return;
        }
        self.ticket += 1;
        self.asked.insert(*at, (self.ticket, both));
        let question = Question {
            at: *at,
            ticket: self.ticket,
            warms: both.warms,
            or_far: both.or_far,
        };
        if let Some(reader) = &self.reader {
            reader.ask(both.turn, question);
        }
    }

    /// What the store has of a record is known from now on.
    fn learns(&mut self, at: &FineAt, found: Found) {
        match found {
            Found::Gone => self.known.knows(at, Known::Gone),
            Found::Stands { owes, parts, .. } => {
                self.known.knows(at, Known::Stands { owes, parts });
            }
            Found::Torn(reason) => self.spoil(at, &reason),
        }
    }

    /// What was known of a record, and who waits for it, is over: another one takes its place, or none. ★ And what a question about the whole tile finds of
    /// its far copies, where they are this record, is old by now.
    fn is_over(&mut self, at: &FineAt) -> Option<Known> {
        self.asked.remove(at);
        let whole = FineAt {
            form: FineForm::Finished,
            ..*at
        };
        let whole = (at.form == FineForm::Far).then_some(whole);
        if let Some((_, how)) = whole.and_then(|whole| self.asked.get_mut(&whole)) {
            how.or_far = false;
        }
        self.warm.goes(at);
        self.known.goes(at)
    }

    /// ★ A TICK BEGINS: the last tick's batch is waited for, so the store shows it and the shelf lets it go; and what
    /// could not be read leaves the store with this tick's batch.
    pub(super) fn turn(&mut self, store: Option<&mut (dyn Store + '_)>) {
        let torn = self.on_way.iter().filter_map(|(at, read)| {
            let read = read.upgrade()?;
            read.torn.load(Ordering::Relaxed).then_some(*at)
        });
        self.spoiled.extend(torn);
        self.on_way.retain(|_, read| read.strong_count() > 0);
        self.stored = store.is_some();
        let Some(store) = store else {
            return;
        };
        if !self.fresh.is_empty() {
            store.commit();
            self.fresh.clear();
        }
        for at in std::mem::take(&mut self.spoiled) {
            self.on_way.remove(&at);
            self.take_back(Some(&mut *store), &at);
        }
    }

    /// The tick ends: what it wrote is one batch.
    pub(super) fn commit(&mut self, store: Option<&mut (dyn Store + '_)>) {
        if let Some(store) = store.filter(|_| std::mem::take(&mut self.staged)) {
            store.commit();
        }
    }

    /// Something else was staged in this tick's batch.
    pub(super) fn owes_commit(&mut self) {
        self.staged = true;
    }

    /// A record is written, and everybody reads it from now on. With no store it is held until [`Shelf::forget`].
    pub(super) fn put(
        &mut self,
        store: Option<&mut (dyn Store + '_)>,
        at: &FineAt,
        record: Arc<[u8]>,
    ) {
        self.leave_way(store.as_deref(), at);
        let older = self.is_over(at);
        if let Some(store) = store {
            match older {
                Some(Known::Gone) => write_fine_parts(store, at, &record, 0),
                Some(Known::Stands { parts, .. }) => write_fine_parts(store, at, &record, parts),
                // (Nobody asked for the older one: its rows are looked for now.)
                None => write_fine_record(store, at, &record),
            };
            self.staged = true;
        }
        self.spoiled.remove(at);
        let (owes, parts) = (owes_runon_fold(&record), fine_parts(record.len()));
        self.known.knows(at, Known::Stands { owes, parts });
        self.fresh.insert(*at, Some(record));
    }

    /// ★ A RECORD IS TAKEN BACK: nobody reads it from now on, and it leaves the store with this tick's batch. One that
    /// is on its way to a gateway goes there whole all the same, as it was.
    pub(super) fn take_back(&mut self, store: Option<&mut (dyn Store + '_)>, at: &FineAt) {
        self.leave_way(store.as_deref(), at);
        let fresh = self.fresh.remove(at).flatten();
        let older = self.is_over(at);
        let Some(store) = store else {
            return;
        };
        match older {
            Some(Known::Gone) => {}
            Some(Known::Stands { parts, .. }) => delete_fine_parts(store, at, parts),
            None => {
                // (What this tick wrote does not show in the store, so its rows go by their count.)
                let parts = fresh.map_or(0, |record| fine_parts(record.len()));
                delete_fine_parts(store, at, parts);
                delete_fine_record(store, at);
            }
        }
        self.staged = true;
        self.known.knows(at, Known::Gone);
        self.fresh.insert(*at, None);
    }

    /// The memory of a record goes: a shard with no store lets a tile go that no open place names. (With one, the shelf
    /// holds a record until the store shows it, whoever reads it.)
    pub(super) fn forget(&mut self, at: &FineAt) {
        if !self.stored {
            self.fresh.remove(at);
        }
    }

    /// ★ WHETHER A RECORD STANDS, by its first row alone: and then whether it owes the run-on fold
    /// ([`owes_runon_fold`]).
    pub(super) fn look(&mut self, store: Option<&dyn Store>, at: &FineAt, how: How) -> Said<bool> {
        if let Some(fresh) = self.fresh.get(at) {
            return Said::of(fresh.as_deref().map(owes_runon_fold));
        }
        let Some(store) = store.filter(|_| !self.spoiled.contains(at)) else {
            return Said::Gone;
        };
        if self.known.get(at).is_none() {
            if self.has_reader() {
                self.ask(at, how);
                return Said::Asked;
            }
            let row = store.get(&fine_part_key(at, 0));
            self.learns(at, row.map_or(Found::Gone, |row| Found::of(&row)));
        }
        // (One whose first row does not read is gone too.)
        match self.known.get(at) {
            Some(Known::Stands { owes, .. }) => Said::Here(owes),
            Some(Known::Gone) | None => Said::Gone,
        }
    }

    /// ★ WHETHER A RECORD IS READ WITHOUT THE DISK: then about how many bytes it has. Where the disk has to read it ([`Said::Asked`]) nobody is asked here.
    fn near(&self, store: Option<&dyn Store>, at: &FineAt) -> Said<usize> {
        if let Some(fresh) = self.fresh.get(at) {
            return Said::of(fresh.as_ref().map(|record| record.len()));
        }
        let is_gone = self.spoiled.contains(at) | (self.known.get(at) == Some(Known::Gone));
        if is_gone | store.is_none() {
            return Said::Gone;
        }
        let bytes = self.warm.bytes_of(at);
        if bytes.is_none() & self.has_reader() {
            return Said::Asked;
        }
        Said::Here(bytes.unwrap_or_else(|| self.size_of(at)))
    }

    /// The same; and where the disk has to read it, all of it is asked for.
    pub(super) fn nears(
        &mut self,
        store: Option<&dyn Store>,
        at: &FineAt,
        how: How,
    ) -> Said<usize> {
        let near = self.near(store, at);
        if near == Said::Asked {
            self.ask(at, How { warms: true, ..how });
        }
        near
    }

    /// ★ A RECORD THAT GOES OUT SOON: it is asked for where the disk has to read it. About how many bytes it has; nought where
    /// there is none.
    pub(super) fn comes(&mut self, store: Option<&dyn Store>, at: &FineAt, how: How) -> usize {
        match self.nears(store, at, how) {
            Said::Here(bytes) => bytes,
            Said::Asked => self.size_of(at),
            Said::Gone => 0,
        }
    }

    /// ★ HOW MANY BYTES OF RECORDS MAY BE ASKED FOR AHEAD of those who take them: half of what counts as read lately, so what nobody took yet does not go. (One that a gateway took can go while
    /// another one still waits for it: the disk reads it once more.) Nought where the tick reads the store itself.
    pub(super) fn room_ahead(&self) -> usize {
        if self.has_reader() { WARM_BYTES / 2 } else { 0 }
    }

    /// ★ A RECORD FOR A GATEWAY, where it is at hand. Nobody is asked for it here.
    pub(super) fn at_hand(&mut self, store: Option<&dyn Store>, at: &FineAt) -> Said<Arc<[u8]>> {
        let near = self.near(store, at);
        near.then(|_| Said::of(self.whole_now(store, at)))
    }

    /// About how many bytes a record has: as many as it had when it was read lately, else as many as the last ones of its
    /// kind.
    fn size_of(&self, at: &FineAt) -> usize {
        let kind = self.sizes.get(&(at.form, at.level)).copied();
        self.warm.bytes_of(at).or(kind).unwrap_or(SIZE_GUESS)
    }

    /// A record whole, where it stands.
    pub(super) fn whole(
        &mut self,
        store: Option<&dyn Store>,
        at: &FineAt,
        how: How,
    ) -> Said<Arc<[u8]>> {
        let near = self.nears(store, at, how);
        near.then(|_| Said::of(self.whole_now(store, at)))
    }

    /// ★ WHERE A LOADER TAKES A RECORD THAT STANDS (F8-17a, rule (s)): from the disk, by its name; here, where the disk does not show it yet or no thread
    /// reads the disk; `None` where it stands no more.
    pub(super) fn source(&mut self, store: Option<&dyn Store>, at: &FineAt) -> Option<Source> {
        if !self.fresh.contains_key(at) {
            if self.spoiled.contains(at) | (self.known.get(at) == Some(Known::Gone)) {
                return None;
            }
            if self.has_reader() {
                return Some(Source::OnDisk(*at));
            }
        }
        self.whole_now(store, at).map(Source::Here)
    }

    /// A record read now, wherever it is.
    fn whole_now(&mut self, store: Option<&dyn Store>, at: &FineAt) -> Option<Arc<[u8]>> {
        if let Some(fresh) = self.fresh.get(at) {
            return fresh.clone();
        }
        self.warm.takes(at);
        match read_fine_record(store?, at) {
            Ok(Some(record)) => Some(record.into()),
            Ok(None) => {
                self.known.knows(at, Known::Gone);
                None
            }
            Err(reason) => {
                self.spoil(at, &reason);
                None
            }
        }
    }

    /// ★ A STORED RECORD DOES NOT READ, or does not decode: it stands no more, and the next turn takes it out of the
    /// store.
    pub(super) fn spoil(&mut self, at: &FineAt, reason: &str) {
        tracing::warn!(
            ?at,
            reason,
            "a stored record of the ground does not read: it is made again"
        );
        self.fresh.remove(at);
        self.is_over(at);
        self.spoiled.insert(*at);
    }

    /// ★ THE RECORDS THAT STAND in one column of a face's tiles: those of `first`'s form, word, level, face and column
    /// whose row lies in `rows`. One read finds an empty column, so a lake that reopens asks about thousands of tiles
    /// in a few milliseconds.
    pub(super) fn standing(
        &self,
        store: Option<&dyn Store>,
        first: FineAt,
        rows: Range<u32>,
    ) -> Vec<FineAt> {
        let tile = |ty: u32| FineAt { ty, ..first };
        let mut out: Vec<FineAt> = rows
            .clone()
            .map(tile)
            .filter(|at| self.fresh.get(at).is_some_and(Option::is_some))
            .collect();
        let end = fine_tile_prefix(&tile(rows.end));
        let mut next = rows.start;
        while next < rows.end {
            let from = fine_tile_prefix(&tile(next));
            let row = store.and_then(|s| s.range(&from, &end, 1).into_iter().next());
            let Some((key, _)) = row else {
                break;
            };
            // (A row's key ends with the tile's row and the part, four bytes each.)
            let at = key.len().saturating_sub(8);
            let ty = key.get(at..at + 4).and_then(|b| b.try_into().ok());
            let Some(ty) = ty.map(u32::from_be_bytes) else {
                break;
            };
            if !self.fresh.contains_key(&tile(ty)) {
                out.push(tile(ty));
            }
            next = ty + 1;
        }
        out
    }

    /// ★ A PLANTS RECORD OPENED FOR THE WIRE, where it is at hand, and how many bytes that read: its pieces found by their heads, one row
    /// each. Every gateway that takes it shares one, and each part is read when it goes.
    pub(super) fn plants(
        &mut self,
        store: Option<&dyn Store>,
        at: &FineAt,
    ) -> Said<(Arc<PlantsRead>, usize)> {
        if let Some(read) = self.on_way.get(at).and_then(Weak::upgrade) {
            return Said::Here((read, 0));
        }
        let near = self.near(store, at).map(|_| true);
        // (Where the tick reads the store itself, it finds now whether the record stands at all.)
        let stands = near.then(|near| match self.has_reader() {
            true => Said::Here(near),
            false => self.look(store, at, How::OUT),
        });
        stands.then(|_| Said::of(self.opens(store, at)))
    }

    /// A plants record that stands is opened.
    fn opens(
        &mut self,
        store: Option<&dyn Store>,
        at: &FineAt,
    ) -> Option<(Arc<PlantsRead>, usize)> {
        let whole = OnceLock::new();
        if let Some(fresh) = self.fresh.get(at).cloned().flatten() {
            let _ = whole.set(fresh);
        }
        self.warm.takes(at);
        let mut read = PlantsRead {
            at: *at,
            pieces: Vec::new(),
            whole,
            torn: AtomicBool::new(false),
        };
        let Some(pieces) = read.find(store) else {
            self.spoil(at, "a plants record's pieces do not read");
            return None;
        };
        let cost = pieces.len() * FINE_PART_BYTES;
        read.pieces = pieces;
        let read = Arc::new(read);
        self.on_way.insert(*at, Arc::downgrade(&read));
        Some((read, cost))
    }

    /// A record that is on its way to a gateway goes on as it was, whatever takes its place.
    fn leave_way(&mut self, store: Option<&(dyn Store + '_)>, at: &FineAt) {
        let Some(read) = self.on_way.remove(at).and_then(|read| read.upgrade()) else {
            return;
        };
        // (Its rows were read when its way began.)
        if read.whole.get().is_none()
            && let Some(older) = self.whole_now(store.map(|s| s as &dyn Store), at)
        {
            let _ = read.whole.set(older);
        }
    }

    /// ★ How many records the disk read that nobody took before they had to go ([`Warm`]).
    pub(super) fn untaken(&self) -> u64 {
        self.warm.untaken
    }

    /// Whether a record counts as read lately.
    #[cfg(test)]
    pub(super) fn is_warm(&self, at: &FineAt) -> bool {
        self.warm.bytes_of(at).is_some()
    }

    /// How many records count as read lately, and how many lines their order has.
    #[cfg(test)]
    pub(super) fn warm_lines(&self) -> (usize, usize) {
        let lines = self.warm.order.iter().map(|order| order.len()).sum();
        (self.warm.of.len(), lines)
    }

    /// How many bytes of records the shelf holds itself (a reading).
    #[cfg(test)]
    pub(super) fn held_bytes(&self) -> usize {
        self.fresh.values().flatten().map(|r| r.len()).sum()
    }
}

/// ★ A PLANTS RECORD ON ITS WAY, shared by every gateway that takes it: a forest's record is 4 MB, so its parts are
/// read when they go and never held together.
#[derive(Debug)]
pub(super) struct PlantsRead {
    at: FineAt,
    /// Its pieces in the order that they go: the wire's byte of the piece, where it starts in the record, and its
    /// length.
    pieces: Vec<(u8, usize, usize)>,
    /// The record itself, where the store does not show it or shows another by now.
    whole: OnceLock<Arc<[u8]>>,
    /// A part of it did not read.
    torn: AtomicBool,
}

impl PlantsRead {
    /// The record's bytes `from .. to`.
    fn span(&self, store: Option<&dyn Store>, (from, to): (usize, usize)) -> Option<Vec<u8>> {
        if let Some(whole) = self.whole.get() {
            return whole.get(from..to).map(<[u8]>::to_vec);
        }
        read_fine_span(store?, &self.at, (from, to)).ok().flatten()
    }

    /// Its pieces, the plane's levels coarsest first, then the plants, then the rocks; `None` where the record does not
    /// read.
    fn find(&self, store: Option<&dyn Store>) -> Option<Vec<(u8, usize, usize)>> {
        let count = self.span(store, (0, 2))?;
        let count = u16::from_le_bytes([count[0], count[1]]);
        let mut at = 2;
        let mut pieces = Vec::new();
        for _ in 0..count {
            let head = self.span(store, (at, at + PIECE_HEAD_BYTES))?;
            let (len, head) = head.split_first_chunk::<4>()?;
            let len = u32::from_le_bytes(*len) as usize;
            let byte = match piece_of(head)?.0 {
                Piece::Plane(k) => k,
                Piece::Plants => PLANTS_PIECE,
                Piece::Rocks => ROCKS_PIECE,
            };
            pieces.push((byte, at + 4, len));
            at += 4 + len;
        }
        pieces.sort_by_key(|&(byte, ..)| match byte {
            PLANTS_PIECE | ROCKS_PIECE => (1, byte),
            level => (0, u8::MAX - level),
        });
        Some(pieces)
    }
}

/// ★ A TILE'S PLANTS ON THEIR WAY to one gateway: every piece of the record, a part of 32 KB at a time.
#[derive(Debug)]
pub(super) struct PlantsCargo {
    realm: RealmId,
    tile: FineName,
    read: Arc<PlantsRead>,
    /// The next piece, and the next part of it.
    next: (usize, usize),
}

impl PlantsCargo {
    pub(super) fn new(realm: RealmId, tile: FineName, read: Arc<PlantsRead>) -> PlantsCargo {
        PlantsCargo {
            realm,
            tile,
            read,
            next: (0, 0),
        }
    }
}

impl Cargo for PlantsCargo {
    fn next(&mut self, store: Option<&dyn Store>) -> Result<Option<Bytes>, Unread> {
        let (piece, part) = self.next;
        let Some(&(byte, start, len)) = self.read.pieces.get(piece) else {
            return Ok(None);
        };
        let parts = parts_of(len);
        let from = start + part * FINE_PART_BYTES;
        let to = (from + FINE_PART_BYTES).min(start + len);
        let Some(bytes) = self.read.span(store, (from, to)) else {
            self.read.torn.store(true, Ordering::Relaxed);
            return Err(Unread);
        };
        self.next = if part + 1 < parts {
            (piece, part + 1)
        } else {
            (piece + 1, 0)
        };
        let (_, face, tx, ty) = self.tile;
        Ok(Some(encoded(&BulkMsg::PlantsPart {
            realm: self.realm,
            face,
            tx,
            ty,
            piece: byte,
            part: part as u32,
            parts: parts as u32,
            bytes,
        })))
    }
}

/// ★ A TILE'S GROUND ON ITS WAY to one gateway: ONE RECORD FOR EACH LEVEL that it lacks, the coarsest first, a part of
/// 32 KB at a time. The gateway files a record under the one level that its label names, and each session takes a tile
/// from its coarsest level down, so the far look of a tile is there before the near one.
#[derive(Debug)]
pub(super) struct GroundCargo {
    realm: RealmId,
    tile: FineName,
    /// The levels' records that did not go yet, the finest first: the next one stands last.
    levels: Vec<Vec<u8>>,
    /// The next part of that one.
    part: usize,
}

impl GroundCargo {
    /// `levels`: one record a level, the finest first.
    pub(super) fn new(realm: RealmId, tile: FineName, levels: Vec<Vec<u8>>) -> GroundCargo {
        GroundCargo {
            realm,
            tile,
            levels,
            part: 0,
        }
    }
}

impl Cargo for GroundCargo {
    fn next(&mut self, _: Option<&dyn Store>) -> Result<Option<Bytes>, Unread> {
        let Some(record) = self.levels.last() else {
            return Ok(None);
        };
        let (part, parts) = (self.part, parts_of(record.len()));
        let from = part * FINE_PART_BYTES;
        let to = (from + FINE_PART_BYTES).min(record.len());
        let bytes = record[from..to].to_vec();
        self.part += 1;
        if self.part == parts {
            self.levels.pop();
            self.part = 0;
        }
        let (level, face, tx, ty) = self.tile;
        Ok(Some(encoded(&BulkMsg::FineTilePart {
            realm: self.realm,
            level,
            face,
            tx,
            ty,
            part: part as u32,
            parts: parts as u32,
            bytes,
        })))
    }
}

/// A bulk message's bytes.
pub(super) fn encoded(msg: &BulkMsg) -> Bytes {
    vd_sim::io::bytes(postcard::to_allocvec(msg).expect("a closed wire enum serializes"))
}
