//! ★ THE SHELF: THE GROUND'S RECORDS AS A TICK READS THEM (F8-15d, ruling PH83; the step 1 plan's §3.122).
//!
//! WHY. The provider held every tile that a view read, decoded: about 2 GB for each place that somebody stands at (READ
//! OFF A RUNNING WORLD: 6.3 GB for two players). A record is read from the realm's own store now, at the moment that it
//! goes out, and nothing of it stays in the memory.
//!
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
    FINE_PART_BYTES, FineAt, decode_fine_part, delete_fine_record, fine_part_key, fine_tile_prefix,
    read_fine_record, read_fine_span, write_fine_record,
};
use vd_sim::stub::fine_ship::{Cargo, FineName, Unread};
use vd_terrain::fine::tile::owes_runon_fold;
use vd_terrain::plants::record::{PLANTS_PIECE, Piece, ROCKS_PIECE, piece_of};
use vd_wire::channels::BulkMsg;

/// How many records that the store does not hold are remembered. Past it the memory starts over: a look costs 0.6 µs
/// (RUN).
const ABSENT_KEPT: usize = 65_536;

/// The bytes that hold a stored plants record's piece length and the piece's head ([`piece_of`]).
const PIECE_HEAD_BYTES: usize = 4 + 9;

/// How many parts a record of `bytes` is cut into, for the store and for the wire alike.
fn parts_of(bytes: usize) -> usize {
    bytes.div_ceil(FINE_PART_BYTES).max(1)
}

/// ★ THE RECORDS AS THE TICK READS THEM (see the module's head).
#[derive(Default)]
pub(super) struct Shelf {
    /// What the store does not show yet: the records that this tick or the last one wrote, and the ones taken back
    /// (`None`). In a shard with no store: every record that an open place names.
    fresh: BTreeMap<FineAt, Option<Arc<[u8]>>>,
    /// Looked for in the store, and not there.
    absent: BTreeSet<FineAt>,
    /// Found in the store, and unreadable: gone at the next turn.
    spoiled: BTreeSet<FineAt>,
    /// Whether this tick owes its commit, and whether the shard has a store at all.
    staged: bool,
    stored: bool,
    /// The plants' records that are on their way to a gateway.
    on_way: BTreeMap<FineAt, Weak<PlantsRead>>,
}

impl Shelf {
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
        if let Some(store) = store {
            write_fine_record(store, at, &record);
            self.staged = true;
        }
        self.absent.remove(at);
        self.spoiled.remove(at);
        self.fresh.insert(*at, Some(record));
    }

    /// ★ A RECORD IS TAKEN BACK: nobody reads it from now on, and it leaves the store with this tick's batch. One that
    /// is on its way to a gateway goes there whole all the same, as it was.
    pub(super) fn take_back(&mut self, store: Option<&mut (dyn Store + '_)>, at: &FineAt) {
        self.leave_way(store.as_deref(), at);
        let fresh = self.fresh.remove(at).flatten();
        let Some(store) = store else {
            return;
        };
        // (What this tick wrote does not show in the store, so its rows go by their count.)
        for part in 0..fresh.map_or(0, |record| parts_of(record.len())) {
            store.delete(&fine_part_key(at, part as u32));
        }
        delete_fine_record(store, at);
        self.staged = true;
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
    pub(super) fn look(&mut self, store: Option<&dyn Store>, at: &FineAt) -> Option<bool> {
        if let Some(fresh) = self.fresh.get(at) {
            return fresh.as_deref().map(owes_runon_fold);
        }
        if self.is_known_gone(at) {
            return None;
        }
        let Some(row) = store?.get(&fine_part_key(at, 0)) else {
            self.miss(at);
            return None;
        };
        match decode_fine_part(&row) {
            Ok(part) => Some(owes_runon_fold(&part.bytes)),
            Err(reason) => {
                self.spoil(at, &reason);
                None
            }
        }
    }

    /// A record whole, where it stands.
    pub(super) fn whole(&mut self, store: Option<&dyn Store>, at: &FineAt) -> Option<Arc<[u8]>> {
        if let Some(fresh) = self.fresh.get(at) {
            return fresh.clone();
        }
        if self.is_known_gone(at) {
            return None;
        }
        match read_fine_record(store?, at) {
            Ok(Some(record)) => Some(record.into()),
            Ok(None) => {
                self.miss(at);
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

    /// ★ A PLANTS RECORD OPENED FOR THE WIRE, and how many bytes that read: its pieces found by their heads, one row
    /// each. Every gateway that takes it shares one, and each part is read when it goes.
    pub(super) fn plants(
        &mut self,
        store: Option<&dyn Store>,
        at: &FineAt,
    ) -> Option<(Arc<PlantsRead>, usize)> {
        if let Some(read) = self.on_way.get(at).and_then(Weak::upgrade) {
            return Some((read, 0));
        }
        self.look(store, at)?;
        let whole = OnceLock::new();
        if let Some(fresh) = self.fresh.get(at).cloned().flatten() {
            let _ = whole.set(fresh);
        }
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
        if read.whole.get().is_none()
            && let Some(older) = self.whole(store.map(|s| s as &dyn Store), at)
        {
            let _ = read.whole.set(older);
        }
    }

    fn is_known_gone(&self, at: &FineAt) -> bool {
        self.absent.contains(at) | self.spoiled.contains(at)
    }

    /// The store does not hold a record. This provider alone writes the ground's records, so it stays so until
    /// [`Shelf::put`].
    fn miss(&mut self, at: &FineAt) {
        if self.absent.len() >= ABSENT_KEPT {
            self.absent.clear();
        }
        self.absent.insert(*at);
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
