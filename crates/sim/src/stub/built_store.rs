//! ★ WHAT THIS REALM REMEMBERS — the two families a realm's own store holds (D-MOVE-2; owner rulings
//! 2026-09-01).
//!
//! **A REALM HAD NO STORE AT ALL BEFORE THIS.** The orchestrator has one, and the outbox has one; a
//! shard has never opened a file. The shard binary's own note calls it later work: *"the P7 durable
//! per-realm store fills this map, whose contents are realm-local by construction."* This is that
//! store's first two families.
//!
//! **WHY A REALM NEEDS TO REMEMBER ANYTHING.** Everything the seed makes is computed — the same number
//! gives the same stars in every process, so nothing is stored and nothing can drift. What a PLAYER
//! made cannot be computed. A ship exists because somebody built it, and if nobody writes that down it
//! stops existing the moment the process stops.
//!
//! **TWO FAMILIES, EACH HELD BY THE PARTY THE LAWS ALREADY MAKE RESPONSIBLE:**
//! - a parent holds the BERTHS it authored for its built children (SL1 — a parent authors its
//!   children's placements and is their only writer; this is its own past authorship, kept);
//! - a realm holds its own BODY (SL3 — a realm authors how it looks).
//!
//! The keyspace is the established shape: one flat table, one prefix byte per family, `scan(prefix)`
//! reads a family whole. Tags are APPEND-ONLY, and tag 0 belongs to the file's own label.
use super::stand::Patch;
use vd_core::built::{Berth, BlueprintId, BuiltBody, BuiltFacts};
use vd_core::entity_kind::SchemaId;
use vd_core::fence::Fence;
use vd_core::geometry::Boundary;
use vd_core::ids::AccountId;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::tlv::{TlvReader, TlvWriter};
use vd_core::{EntityId, TransferId};

/// ★ A BODY'S SHAPE, so a reader can tell what it is holding. Taken at 30 — clear of every block in
/// use (1-3, 7-8, 10-13, 20), so neither list has to be renumbered.
const BODY_SCHEMA: SchemaId = SchemaId(30);
/// A berth's shape. 31, for the same reason.
const BERTH_SCHEMA: SchemaId = SchemaId(31);
/// ★ THE BLOCK STORE's two row families (the voxel foundation, slice 4 plant; storage report §5.2 row
/// 8; owner S4-7, 2026-09-07): the chunk diff rows and the pyramid rows of a realm, beside its body and
/// its berths in the SAME realm store. PLANTED here so no later family can take these ids; the rows
/// themselves land with slice 9 (the store), which is the first writer.
pub const CHUNK_DELTA_SCHEMA: SchemaId = SchemaId(32);
pub const CHUNK_PYRAMID_SCHEMA: SchemaId = SchemaId(33);
/// ★ THE ARTIFACT's ROW FAMILIES (the landform arc, slice 8c stage C4; the owner's ruling of
/// 2026-09-19: the solve runs once on the server and the artifact is saved in the shard's db): one
/// HEAD row (the version, the lattice edge, the digest), one row per TILE of node rows, one
/// PYRAMID INDEX row (the part size and every level's part count) and one row per PYRAMID PART.
/// The sim never names the generator: a tile is bytes it stores and ships, and the composition
/// root, which links the generator, is the one reader that decodes them.
///
/// MEASURED in the first flight of the far-view ship (2026-09-20): the home planet's pyramid is
/// 5.9 MB and a TLV field caps at one mebibyte, so artifact version 2's ONE pyramid row panicked
/// every big planet's shard on the tick its solve landed (the moon's row fit, so its shard lived),
/// and the demand loop re-spawned each shard into another seventy-second solve and the same
/// panic. Schema 36 (the whole pyramid in one row) is RETIRED with version 2 and never reused.
pub const ARTIFACT_HEAD_SCHEMA: SchemaId = SchemaId(34);
pub const ARTIFACT_TILE_SCHEMA: SchemaId = SchemaId(35);
pub const ARTIFACT_PYRAMID_INDEX_SCHEMA: SchemaId = SchemaId(37);
/// Schema 38 (a part of heights alone) is RETIRED with artifact version 3 and never reused: a
/// part now carries its water words beside the heights (2026-09-21).
pub const ARTIFACT_PYRAMID_PART_SCHEMA: SchemaId = SchemaId(39);
/// ★ THE COAST MASK's part rows (2026-09-22, ruling W10): one bit per FINE macro node of the body,
/// set where the node stands at or under the sea, cut into rows of [`COAST_PART_BYTES`]. The sim
/// never names the generator: a part is bytes it stores and ships.
pub const ARTIFACT_COAST_PART_SCHEMA: SchemaId = SchemaId(40);

/// ★ A PYRAMID PART's size in heights: 16 384 words is 32 KB, a tile's weight. The store's part
/// row and the wire's part are the SAME cut, so a shard ships what it stores, and both stay far
/// under the TLV field cap the one-row pyramid broke.
pub const PYRAMID_PART_WORDS: usize = 16_384;
/// ★ A COAST PART's size in BYTES: 32 KiB of bits — a tile's weight and the pyramid part's, so one
/// pace carries one shape. The home planet's mask is 1.1 MB, which is 34 parts.
pub const COAST_PART_BYTES: usize = 32_768;
// One field a part: under the TLV field cap by construction.
const _: () = assert!(COAST_PART_BYTES < vd_core::tlv::MAX_FIELD_BYTES);
/// ★ THE FINE TILES' part rows (the fine ground's way in, B2; the way-in design §4.2): one row per part of one tile's
/// record — the raw solve the shard keeps for a neighbour solved later, or the finished tile it ships. The sim never
/// names the generator: a part is bytes it stores and ships, and the record's form is the generator's own.
pub const FINE_PART_SCHEMA: SchemaId = SchemaId(41);
/// ★ ONE PART OF A ROW TILE'S ROCK RECORD (S2; [`ARTIFACT_RECORD_PART`]).
pub const ARTIFACT_RECORD_PART_SCHEMA: SchemaId = SchemaId(42);
/// ★ A LOOSE THING AT REST's row (ruling PH52; the step 1 plan's §3.83 item 3; [`REST`]). 43 is the next free schema
/// id after the new `perf`'s.
const REST_SCHEMA: SchemaId = SchemaId(43);
/// A rock record part's bytes at most: half the field cap.
pub const RECORD_PART_BYTES: usize = vd_core::tlv::MAX_FIELD_BYTES / 2;
const _: () = assert!(RECORD_PART_BYTES < vd_core::tlv::MAX_FIELD_BYTES);
/// ★ A ROW TILE'S BYTES the store keeps in its own row at most: under the field cap by a framing margin. A tile past it keeps
/// its rows there and its rock record in [`ArtifactRecordPart`]s.
pub const TILE_ROW_BYTES_CAP: usize = vd_core::tlv::MAX_FIELD_BYTES - 4_096;
/// ★ A FINE PART's size in BYTES: 32 KiB, the artifact parts' weight and the wire's cut, so a shard ships what it stores
/// and the coder's worst case (four bytes a sample) never passes the field cap.
pub const FINE_PART_BYTES: usize = 32_768;
const _: () = assert!(FINE_PART_BYTES < vd_core::tlv::MAX_FIELD_BYTES);
// Two fields a part now (the heights and the water words): each under the cap.
const _: () = assert!(PYRAMID_PART_WORDS * 2 < vd_core::tlv::MAX_FIELD_BYTES);

/// ★ WHY THESE ROWS ARE FRAMED AND THE MOVEMENT LANE IS NOT.
///
/// Our codec writes values in order and no names, so an OLDER reader cannot skip a field a NEWER
/// writer appended — it reads the new bytes as its own fields, with no error at all. This codebase has
/// paid for that once: its own note records that decode-to-default *"silently zeroed players on
/// rolling deploys."*
///
/// Framing costs about nine bytes of header and six per field. That is the right trade HERE and the
/// wrong one on a hot lane, and the difference is how often the bytes move:
///
/// | | written | read | framed? |
/// |---|---|---|---|
/// | a body | when built, stored, or changed | once, at boot | YES — it will gain fields for years |
/// | a berth | when built or moved home | once, at boot | YES |
/// | a per-tick drive | fifty times a second, per ship | every tick | NO — six numbers, nothing else |
///
/// **THE STORE'S SHAPE AND THE WIRE'S SHAPE STAY SEPARATE.** A ship reads its own body from its file,
/// then states what it IS in the wire's own message. The two evolve on different clocks: the wire is a
/// frozen reviewed contract, and the store must gain blocks, damage and ownership history. One shape
/// for both would freeze each by the other.
///
/// Tags are APPEND-ONLY. A new field takes the next number; nothing is ever renumbered or reused.
mod tags {
    /// Which realm this body is.
    pub const REALM: u16 = 1;
    /// Whose it is.
    pub const OWNER: u16 = 2;
    /// What it was built from.
    pub const BLUEPRINT: u16 = 3;
    /// The box that decides who is inside it.
    pub const BOUND: u16 = 4;
    /// How big it draws.
    pub const LOOK: u16 = 5;
    /// What it is made of.
    pub const FACTS: u16 = 6;
    /// Which commit last moved the row.
    pub const FENCE: u16 = 7;
    /// A berth's child.
    pub const CHILD: u16 = 1;
    /// Where the parent put it.
    pub const OFFSET: u16 = 2;
    /// ★ How the parent parked it (2026-09-27): OPTIONAL, so a berth written before it reads as the
    /// parent's own axes, and a reader that predates it skips it.
    pub const FACING: u16 = 8;
}

/// The berth family: one row per built child this realm authored a place for.
const BERTH: u8 = 1;
/// The body family: this realm's own row. Exactly one, so it needs no key beyond its tag.
const BODY: u8 = 2;
/// The key family of the realm store's OWNER-FENCE row (slice 4 plant; storage report A-9): the
/// realm fence of the last shard that wrote this store. A store REFUSES to open when the row is not
/// strictly below the opener's fence, so a second writer on a cloud volume is caught by the fence and
/// never by a file lock, which a network-backed volume cannot promise. The row's writer and its
/// refusal land with slice 9; the key is fixed here so it can never collide with a family added later.
const OWNER_FENCE: u8 = 3;

/// ★ THE ARTIFACT's families (slice 8c stage C4): the head, the tiles, the pyramid's index and
/// its parts.
const ARTIFACT_HEAD: u8 = 4;
const ARTIFACT_TILE: u8 = 5;
const ARTIFACT_PYRAMID: u8 = 6;
const ARTIFACT_PYRAMID_PART: u8 = 7;
/// The coast mask's parts (2026-09-22, ruling W10).
const ARTIFACT_COAST_PART: u8 = 8;
/// ★ THE FINE TILES' families (B2): the raw solves and the finished tiles, each a tile's parts. Append-only numbering.
const FINE_RAW: u8 = 9;
const FINE_FINISHED: u8 = 10;
/// ★ THE SEA'S WIND (ruling B109): one row per artifact digest, the generator's own record.
const SEA_WIND: u8 = 11;
/// ★ THE FAR LAKES (ruling B116 part 2): one row per fine input word, the generator's own record.
const FAR_LAKES: u8 = 12;
/// ★ THE ARTIFACT'S LAKES' RECORD (ruling B121): one row beside the artifact's head, the generator's own bytes (each lake
/// node's age and the rock laid in it). Append-only numbering.
const ARTIFACT_LAKES: u8 = 13;
/// ★ THE WORDS THE ARTIFACT WAS SOLVED FROM (ruling B141): one row beside the head, the digest of the full solve words;
/// a told charter whose words differ solves that body again. Append-only numbering.
const ARTIFACT_WORDS: u8 = 14;
/// ★ EACH SEASON'S AIR BY LATITUDE (ruling B147): one row per artifact digest, the generator's own record, server-private
/// (the storms read it; it never crosses). Append-only numbering.
const SEASON_ROWS: u8 = 15;
/// ★ THE WEATHER'S FAMILY (ruling B147; the weather design §3.6 and WQ8): its own sub-tags, append-only — 1 the epoch (one
/// row, eight bytes, drawn once from the entropy seam and never shipped), 2 the edited storms (one row an id). Append-only
/// numbering: 17 is the next free tag (taken by [`FINE_FAR`]; 18 by [`FAR_SHARES`]; 19 is the next).
const WEATHER: u8 = 16;
/// ★ THE FINE TILES' FAR COPIES (B215 step 2, the advance calculation): a tile's coarse levels alone, each a tile's parts — the
/// planet's shard solves every tile once per world version and keeps only what a far view reads. Append-only numbering.
const FINE_FAR: u8 = 17;
/// ★ THE FAR SHARES (ruling B178 Q5, built by B247 item 3): one row per artifact digest, the generator's own record (the
/// fold of every node's ground by level, its head naming the input word it was folded from). Append-only numbering.
const FAR_SHARES: u8 = 18;
/// ★ THE ROCK RECORD'S PARTS (the world move's S2): a row tile whose rows and rock record together pass the field cap keeps
/// its rows in its tile row and its record cut into parts under the cap, one row a part. Append-only numbering.
const ARTIFACT_RECORD_PART: u8 = 19;
/// ★ THE PLANTS' RECORDS (rulings B386–B391; the plants' design §2): a finished 16 m tile's plants record
/// (`vd_terrain::plants::record`), each a tile's parts, under the plants' own input word. Append-only numbering.
const FINE_PLANTS: u8 = 20;
/// ★ THE FAR WORDS (ruling B399): a 128 m tile's far words at its far copies' levels (`vd_terrain::plants::far_words`), each a
/// tile's parts, under the tile's own input word — sent in place of the run-on fold. Append-only numbering: 22 is
/// [`REST`].
const FINE_FAR_WORDS: u8 = 21;
/// ★ THE THINGS AT REST (ruling PH52; the step 1 plan's §3.83 item 3): one row per loose thing at rest in this realm,
/// from its rest until it leaves the book's second part ([`StoredRest`]; `stub::rest_rows`). Tag 21 is
/// [`FINE_FAR_WORDS`]'s, so this family takes 22. Append-only numbering: 23 is next.
const REST: u8 = 22;
/// The weather family's sub-tags.
const WEATHER_EPOCH: u8 = 1;
const WEATHER_EDITED: u8 = 2;

/// The rows of the things at rest — their own numbering, append-only (ruling PH52).
mod rest_tags {
    /// Which thing rests.
    pub const THING: u16 = 1;
    /// Its record as it rested: its place, its facing, its velocity nought, the instant of its rest.
    pub const POSE: u16 = 2;
    /// The id of the hand-over that began its stay here.
    pub const STAY: u16 = 3;
    /// The patches of ground under it (the wake's lookup): their ids.
    pub const PATCHES: u16 = 4;
    /// ★ The words of those patches' ground, in the same order (F8-15d). A row that was written before them has none.
    pub const WORDS: u16 = 5;
}

/// The artifact rows' tags — their own numbering, one schema each, append-only.
mod art {
    pub const WORLD_TAG: u16 = 1;
    pub const VERSION: u16 = 2;
    pub const EDGE: u16 = 3;
    pub const DIGEST: u16 = 4;
    pub const TILES_PER_EDGE: u16 = 5;
    /// The sea's level, whole metres over the ladder radius (slice 8c stage C5).
    pub const SEA_M: u16 = 6;
    /// How many coast parts the artifact was cut into (2026-09-22, ruling W10).
    pub const COAST_PARTS: u16 = 7;
    pub const FACE: u16 = 1;
    pub const TX: u16 = 2;
    pub const TY: u16 = 3;
    pub const BYTES: u16 = 4;
    /// A rock record part's place among its tile's (S2).
    pub const RECORD_PART: u16 = 5;
    pub const RECORD_PARTS: u16 = 6;
    /// The pyramid index's fields.
    pub const PART_WORDS: u16 = 1;
    pub const PARTS_PER_LEVEL: u16 = 2;
    /// A pyramid part's fields.
    pub const LEVEL: u16 = 1;
    pub const PART: u16 = 2;
    pub const PART_BYTES: u16 = 3;
    /// The part's water words (2026-09-21).
    pub const PART_WATER: u16 = 4;
    /// ★ A COAST PART's own fields (2026-09-22, ruling W10): which part of how many, and its bits.
    /// Its own numbering, because a tag is a schema's own word and this schema is its own.
    pub const COAST_INDEX: u16 = 1;
    pub const COAST_COUNT: u16 = 2;
    pub const COAST_BITS: u16 = 3;
}

/// ★ WHICH FORM OF A FINE TILE a row holds (B2): the raw solve, kept for a neighbour solved later, the finished tile,
/// shipped, or (B215 step 2) the finished tile's far copies alone — its coarse levels, kept by the advance calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FineForm {
    Raw,
    Finished,
    Far,
    /// ★ A finished 16 m tile's plants record (B386–B391).
    Plants,
    /// ★ A 128 m tile's far words (ruling B399).
    FarWords,
}

/// ★ A FINE TILE's place in the store (B2): its form, the INPUT WORD it was solved from (the artifact's digest and the
/// generator's fine version folded, so a world change never serves an old tile — the way-in design §4.2), its level, its
/// face and its index on the face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FineAt {
    pub form: FineForm,
    pub input: u64,
    pub level: u8,
    pub face: u8,
    pub tx: u32,
    pub ty: u32,
}

/// One stored part of a fine tile's record: which part of how many, and its bytes, opaque to the sim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinePart {
    pub part: u32,
    pub parts: u32,
    pub bytes: Vec<u8>,
}

/// A form's family tag.
fn fine_family(form: FineForm) -> u8 {
    match form {
        FineForm::Raw => FINE_RAW,
        FineForm::Finished => FINE_FINISHED,
        FineForm::Far => FINE_FAR,
        FineForm::Plants => FINE_PLANTS,
        FineForm::FarWords => FINE_FAR_WORDS,
    }
}

/// ★ THE KEY RANGE OF ONE INPUT WORD's rows in one form, `[from, to)`: the family and the word are the head of every
/// fine tile's key ([`fine_tile_prefix`]), so every tile, level and part solved from that word lies inside it.
///
/// **Example.** The home planet's store holds 128 m tiles of fine versions 1, 2 and 3. The tiles of version 1 lie in
/// one range, and a tool that drops them skips that range whole, without reading a row of it.
#[must_use]
pub fn fine_word_range(form: FineForm, input: u64) -> (Vec<u8>, Vec<u8>) {
    let family = fine_family(form);
    let mut from = vec![family];
    from.extend_from_slice(&input.to_be_bytes());
    let to = input.checked_add(1).map_or_else(
        || vec![family + 1],
        |next| {
            let mut to = vec![family];
            to.extend_from_slice(&next.to_be_bytes());
            to
        },
    );
    (from, to)
}

/// ★ THE INPUT WORDS a store holds fine rows under in one form, ascending — one bounded read a word, the read jumping
/// past each word's range ([`fine_word_range`]), never a walk of the rows.
///
/// # Errors
/// A row of the family whose key is too short to hold a word: the store is not one this build wrote.
pub fn fine_words(store: &dyn crate::io::Store, form: FineForm) -> Result<Vec<u64>, String> {
    let family = fine_family(form);
    let end = [family + 1];
    let mut from = vec![family];
    let mut words = Vec::new();
    while let Some((key, _)) = store.range(&from, &end, 1).into_iter().next() {
        let word = key
            .get(1..9)
            .and_then(|b| <[u8; 8]>::try_from(b).ok())
            .map(u64::from_be_bytes)
            .ok_or_else(|| format!("a fine row's key holds no input word: {key:02x?}"))?;
        words.push(word);
        from = fine_word_range(form, word).1;
    }
    Ok(words)
}

/// The key prefix of every part of one fine tile.
#[must_use]
pub fn fine_tile_prefix(at: &FineAt) -> Vec<u8> {
    let mut k = fine_word_range(at.form, at.input).0;
    k.push(at.level);
    k.push(at.face);
    k.extend_from_slice(&at.tx.to_be_bytes());
    k.extend_from_slice(&at.ty.to_be_bytes());
    k
}

/// The key of part `part` of one fine tile: the tile's prefix and the part, big end first, so a scan reads the parts in
/// order.
#[must_use]
pub fn fine_part_key(at: &FineAt, part: u32) -> Vec<u8> {
    let mut k = fine_tile_prefix(at);
    k.extend_from_slice(&part.to_be_bytes());
    k
}

/// One fine part, framed. The writer cuts a part at [`FINE_PART_BYTES`], under the field cap by construction.
#[must_use]
pub fn encode_fine_part(part: &FinePart) -> Vec<u8> {
    TlvWriter::new(FINE_PART_SCHEMA)
        .required(fine::PART, &part.part)
        .and_then(|w| w.required(fine::PARTS, &part.parts))
        .and_then(|w| w.required_block(fine::BYTES, &part.bytes))
        .expect("a fine part is cut under the field cap and encodes infallibly")
        .finish()
}

/// A fine part read back, or a named refusal.
///
/// # Errors
/// The bytes are not a fine part this build can read.
pub fn decode_fine_part(bytes: &[u8]) -> Result<FinePart, String> {
    let ([part, parts], bytes) = fine_part_in(bytes)?;
    Ok(FinePart {
        part,
        parts,
        bytes: bytes.to_vec(),
    })
}

/// A fine part as it stands in its row: which part it is and of how many, and its bytes, not copied (F8-17a: a tile of the ground is read
/// back for each gateway and each of its mean levels).
fn fine_part_in(bytes: &[u8]) -> Result<([u32; 2], &[u8]), String> {
    let r = TlvReader::parse(FINE_PART_SCHEMA, bytes)
        .map_err(|e| format!("a stored fine part does not decode: {e}"))?;
    let counts = [
        field(&r, fine::PART, "part")?,
        field(&r, fine::PARTS, "parts")?,
    ];
    let block = r.required_block(fine::BYTES);
    Ok((counts, block.map_err(|e| malformed("bytes", &e))?))
}

/// ★ ONE FINE TILE's record read back whole from its part rows: `Ok(None)` with no row (never stored), the record's
/// bytes when every part is here in order, or a refusal by name (a part missing, out of order or malformed).
///
/// # Errors
/// A part row does not decode, or the parts do not run `0 .. parts` with one count.
pub fn read_fine_record(
    store: &dyn crate::io::Store,
    at: &FineAt,
) -> Result<Option<Vec<u8>>, String> {
    let rows = store.scan(&fine_tile_prefix(at));
    let mut record = FineRecord {
        bytes: Vec::with_capacity(rows.len() * FINE_PART_BYTES),
        ..FineRecord::default()
    };
    for (_, row) in &rows {
        record.takes(row)?;
    }
    record.whole()
}

/// ★ ONE FINE TILE's record put together from its part rows, one after the other in the order of their keys (F8-17a, ruling PH83; the step 1 plan's §3.127):
/// the same for whoever reads them, the store itself or a thread beside the tick.
#[derive(Debug, Default)]
pub struct FineRecord {
    bytes: Vec<u8>,
    taken: u32,
    parts: u32,
}

impl FineRecord {
    /// The next row.
    ///
    /// # Errors
    /// The row does not decode, or another part stands in its place.
    pub fn takes(&mut self, row: &[u8]) -> Result<(), String> {
        let ([part, parts], bytes) = fine_part_in(row)?;
        let of = if self.taken == 0 { parts } else { self.parts };
        if (part != self.taken) | (parts != of) {
            return Err(format!(
                "a stored fine tile's part {part} of {parts} stands at {} of {of}",
                self.taken
            ));
        }
        self.parts = parts;
        self.taken += 1;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    /// The record behind its last row; `None` where it has no row.
    ///
    /// # Errors
    /// It has more rows than parts, or fewer.
    pub fn whole(self) -> Result<Option<Vec<u8>>, String> {
        if self.taken != self.parts {
            return Err(format!(
                "a stored fine tile has {} rows for its {} parts",
                self.taken, self.parts
            ));
        }
        Ok((self.taken > 0).then_some(self.bytes))
    }
}

/// ★ THE BYTES `from` UP TO `to` OF ONE FINE TILE's record, read from the part rows that hold them and no other
/// (F8-15d; the step 1 plan's §3.122): a forest's plants are 4 MB, and they go to the wire part by part. `Ok(None)`
/// where the record has no such row, `Ok` of no bytes where none is asked.
///
/// # Errors
/// A part row does not decode, or it holds fewer bytes than the record's end asks of it.
pub fn read_fine_span(
    store: &dyn crate::io::Store,
    at: &FineAt,
    (from, to): (usize, usize),
) -> Result<Option<Vec<u8>>, String> {
    let mut out = Vec::with_capacity(to.saturating_sub(from));
    while from + out.len() < to {
        let next = from + out.len();
        let part = next / FINE_PART_BYTES;
        let Some(row) = store.get(&fine_part_key(at, part as u32)) else {
            return Ok(None);
        };
        let (_, bytes) = fine_part_in(&row)?;
        let first = part * FINE_PART_BYTES;
        let Some(here) = bytes.get(next - first..(to - first).min(FINE_PART_BYTES)) else {
            return Err(format!(
                "a stored fine tile's part {part} holds {} bytes, short of {to}",
                bytes.len()
            ));
        };
        out.extend_from_slice(here);
    }
    Ok(Some(out))
}

/// How many part rows a record of `bytes` has.
#[must_use]
pub fn fine_parts(bytes: usize) -> u32 {
    bytes.div_ceil(FINE_PART_BYTES).max(1) as u32
}

/// ★ ONE FINE TILE's record written as its part rows (staged; the caller commits), every part row an earlier record left
/// beyond the new count deleted in the same batch. Returns the parts' count.
pub fn write_fine_record(store: &mut dyn crate::io::Store, at: &FineAt, record: &[u8]) -> u32 {
    let last = store.scan(&fine_tile_prefix(at)).into_iter().next_back();
    let last = last.and_then(|(key, _)| key.last_chunk::<4>().copied());
    let older = last.map_or(0, |last| u32::from_be_bytes(last).saturating_add(1));
    write_fine_parts(store, at, record, older)
}

/// ★ [`write_fine_record`] over an earlier record of `older` part rows, nought where there is none (F8-17a): whoever knows
/// that number reads nothing of the store.
pub fn write_fine_parts(
    store: &mut dyn crate::io::Store,
    at: &FineAt,
    record: &[u8],
    older: u32,
) -> u32 {
    let parts = fine_parts(record.len());
    for part in 0..parts {
        let start = (part as usize * FINE_PART_BYTES).min(record.len());
        let end = (start + FINE_PART_BYTES).min(record.len());
        let row = FinePart {
            part,
            parts,
            bytes: record[start..end].to_vec(),
        };
        store.put(&fine_part_key(at, part), &encode_fine_part(&row).into());
    }
    for part in parts..older {
        store.delete(&fine_part_key(at, part));
    }
    parts
}

/// The first `parts` part rows of a record deleted (staged; the caller commits): all of a record that has so many.
pub fn delete_fine_parts(store: &mut dyn crate::io::Store, at: &FineAt, parts: u32) {
    for part in 0..parts {
        store.delete(&fine_part_key(at, part));
    }
}

/// ★ ONE FINE TILE's record deleted (staged; the caller commits): every part row under its prefix. Returns the rows
/// deleted (B215 step 2: the advance calculation drops a raw solve once every tile that reads it is finished).
pub fn delete_fine_record(store: &mut dyn crate::io::Store, at: &FineAt) -> usize {
    let rows = store.scan(&fine_tile_prefix(at));
    for (key, _) in &rows {
        store.delete(key);
    }
    rows.len()
}

/// The fine part rows' tags — their own numbering, one schema, append-only.
mod fine {
    pub const PART: u16 = 1;
    pub const PARTS: u16 = 2;
    pub const BYTES: u16 = 3;
}

/// The key of the owner-fence row (one per realm store).
#[must_use]
pub fn owner_fence_key() -> Vec<u8> {
    vec![OWNER_FENCE]
}

/// ★ THE BLOCK STORE's OPERATIONAL NUMBERS (slice 4 plant; storage report §5.2 row 9; owner S4-6,
/// 2026-09-07: the field NAMES now, the VALUES with slice 9's benches). Every field is a number a
/// bench decides; none has a default here, because a number typed before its bench is a magic number.
/// The first constructor is slice 9, which lands each value beside the measurement that chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockStoreTuning {
    /// Ticks between two checkpoints of the pyramid tail (bench M-6: replay ≤ one interval of edits).
    pub checkpoint_interval_ticks: u64,
    /// The per-realm byte budget of the diff rows, sized to the scattered case (bench M-3: 100 M
    /// marks 57 m apart).
    pub realm_byte_budget: u64,
    /// The most chunk rows one session receives per second (bench M-2: a city's catch-up under the
    /// 20 Hz datagram's p99).
    pub session_rows_per_second: u32,
    /// The farthest a session may edit from its own occupant, in metres (the reach rule of slice 10).
    pub max_reach_m: u32,
    /// The cells per pyramid storage block (bench M-4: write amplification per changed entry).
    pub pyramid_storage_block_cells: u32,
    /// The most ticks an edit may park behind a stalled disk before the refusal is typed (bench M-10:
    /// poses keep shipping, only the edit lane parks).
    pub parked_ticks_max: u32,
}

/// The artifact's head: what a reader checks before it trusts a tile.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactHead {
    /// The generator's declared world tag the artifact was solved under.
    pub world_tag: u64,
    /// The artifact's own version.
    pub version: u32,
    /// The macro lattice's edge.
    pub edge: u32,
    /// The digest, two words.
    pub digest: [u64; 2],
    /// The tiles along a face's edge.
    pub tiles_per_edge: u32,
    /// ★ The sea's level (slice 8c stage C5), whole metres over the ladder radius, or the dry
    /// word (`i16::MIN`) — a word the sim carries and never reads.
    pub sea_m: i16,
    /// ★ HOW MANY COAST PARTS the artifact was cut into (2026-09-22, ruling W10). A reader that
    /// finds fewer refuses the store by name: a planet without its coast mask is half a planet.
    pub coast_parts: u32,
}

/// One stored tile: its place and its rows' bytes, opaque to the sim.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactTile {
    pub face: u8,
    pub tx: u32,
    pub ty: u32,
    /// The rows, the generator's own `ROW_BYTES` each (ten since the rock map landed), row-major
    /// from the tile's origin. OPAQUE here: the sim never names the generator, so a row that grows
    /// changes nothing in this file.
    pub bytes: Vec<u8>,
}

/// ★ ONE PART OF A ROW TILE'S ROCK RECORD (S2): part `part` of `parts` of the tile `(face, tx, ty)`'s record bytes,
/// [`RECORD_PART_BYTES`] at most.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactRecordPart {
    pub face: u8,
    pub tx: u32,
    pub ty: u32,
    pub part: u32,
    pub parts: u32,
    pub bytes: Vec<u8>,
}

/// ★ The pyramid's index: how its levels were cut into part rows.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactPyramidIndex {
    /// The heights per part the writer cut with.
    pub part_words: u32,
    /// The part rows of each level, the finest level first, as the artifact holds them.
    pub parts_per_level: Vec<u32>,
}

/// One part of one pyramid level: its place and its heights' bytes, opaque to the sim.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactPyramidPart {
    /// The level, from 1 (the finest), as the wire numbers it.
    pub level: u32,
    pub part: u32,
    /// The heights, two little-endian bytes each.
    pub bytes: Vec<u8>,
    /// ★ The water words (2026-09-21), two little-endian bytes each, the same count as the heights.
    /// A store of an earlier artifact version is refused by its head before any part is read.
    pub water_bytes: Vec<u8>,
}

/// ★ One part of the COAST MASK (2026-09-22, ruling W10): which part of how many, and its bits.
/// OPAQUE here: the sim never names the generator, so a mask whose meaning changes changes nothing
/// in this file.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactCoastPart {
    pub part: u32,
    /// How many parts the whole mask was cut into.
    pub parts: u32,
    /// The bits, one per fine node, [`COAST_PART_BYTES`] at most.
    pub bits: Vec<u8>,
}

/// ★ THE SEA WIND'S ROW (ruling B109): the year's surface wind the realm's shard computed once on the artifact of
/// `digest`, kept so a later boot ships it with no second run of the chain. The sim never names the generator: the row is
/// bytes it stores and ships.
#[must_use]
pub fn sea_wind_key(digest: [u64; 2]) -> Vec<u8> {
    let mut k = vec![SEA_WIND];
    k.extend_from_slice(&digest[0].to_be_bytes());
    k.extend_from_slice(&digest[1].to_be_bytes());
    k
}

/// ★ THE FAR LAKES' ROW (ruling B116 part 2): the far lake list the realm's shard folded once from its finished 128 m
/// tiles under the fine input word `input` (the artifact's digest and the fine version folded), kept so a later boot ships
/// it with no second solve of the lakes' tiles. The sim never names the generator: the row is bytes it stores and ships.
#[must_use]
pub fn far_lakes_key(input: u64) -> Vec<u8> {
    let mut k = vec![FAR_LAKES];
    k.extend_from_slice(&input.to_be_bytes());
    k
}

/// ★ THE FAR SHARES' ROW (ruling B178 Q5, built by B247 item 3): the fold of every node's ground the realm's shard made
/// once on the artifact of `digest`, kept so a later boot ships it with no second fold (its own head names the inputs it
/// was folded from; a reader whose inputs differ folds again). The sim never names the generator: the row is bytes.
#[must_use]
pub fn far_shares_key(digest: [u64; 2]) -> Vec<u8> {
    let mut k = vec![FAR_SHARES];
    k.extend_from_slice(&digest[0].to_be_bytes());
    k.extend_from_slice(&digest[1].to_be_bytes());
    k
}

/// ★ The key of the artifact's lakes' record (ruling B121): the family tag alone, one row per realm store.
#[must_use]
pub fn artifact_lakes_key() -> Vec<u8> {
    vec![ARTIFACT_LAKES]
}

/// ★ The key of the season rows (ruling B147) of the artifact of `digest`: the family, then the digest's two words.
#[must_use]
pub fn season_rows_key(digest: [u64; 2]) -> Vec<u8> {
    let mut k = vec![SEASON_ROWS];
    k.extend_from_slice(&digest[0].to_be_bytes());
    k.extend_from_slice(&digest[1].to_be_bytes());
    k
}

/// ★ The key of the planet's weather epoch (ruling B147, WQ8): one row per realm store.
#[must_use]
pub fn weather_epoch_key() -> Vec<u8> {
    vec![WEATHER, WEATHER_EPOCH]
}

/// ★ The prefix of the edited storms' rows (the weather design §17 W2.2): one row an edited storm, keyed by its id.
#[must_use]
pub fn edited_storms_prefix() -> Vec<u8> {
    vec![WEATHER, WEATHER_EDITED]
}

/// The key of the edited storm `id`: the prefix, then the id.
#[must_use]
pub fn edited_storm_key(id: u64) -> Vec<u8> {
    let mut k = edited_storms_prefix();
    k.extend_from_slice(&id.to_be_bytes());
    k
}

/// ★ The key of the artifact's words' digest (ruling B141): the family tag alone, one row per realm store.
#[must_use]
pub fn artifact_words_key() -> Vec<u8> {
    vec![ARTIFACT_WORDS]
}

/// The key of the artifact's head: the family tag alone.
#[must_use]
pub fn artifact_head_key() -> Vec<u8> {
    vec![ARTIFACT_HEAD]
}

/// The key of one tile: the family tag, the face, then the tile's column and row, big-endian so a
/// prefix scan walks a face in order.
#[must_use]
pub fn artifact_tile_key(face: u8, tx: u32, ty: u32) -> Vec<u8> {
    let mut k = vec![ARTIFACT_TILE, face];
    k.extend(tx.to_be_bytes());
    k.extend(ty.to_be_bytes());
    k
}

/// The prefix that reads every tile in one scan.
#[must_use]
pub fn artifact_tile_prefix() -> Vec<u8> {
    vec![ARTIFACT_TILE]
}

/// The key of the pyramid's index: the family tag alone.
#[must_use]
pub fn artifact_pyramid_key() -> Vec<u8> {
    vec![ARTIFACT_PYRAMID]
}

/// The key of one pyramid part: the family tag, the level, then the part, big-endian so a prefix
/// scan walks a level in order.
#[must_use]
pub fn artifact_pyramid_part_key(level: u32, part: u32) -> Vec<u8> {
    let mut k = vec![ARTIFACT_PYRAMID_PART];
    k.extend(level.to_be_bytes());
    k.extend(part.to_be_bytes());
    k
}

/// The prefix that reads every pyramid part in one scan.
#[must_use]
pub fn artifact_pyramid_part_prefix() -> Vec<u8> {
    vec![ARTIFACT_PYRAMID_PART]
}

/// The key of one coast part: the family tag then the part, big-endian so a prefix scan walks the
/// mask in order.
#[must_use]
pub fn artifact_coast_part_key(part: u32) -> Vec<u8> {
    let mut k = vec![ARTIFACT_COAST_PART];
    k.extend(part.to_be_bytes());
    k
}

/// The key for one part of a row tile's rock record: the family tag, the tile, the part.
#[must_use]
pub fn artifact_record_part_key(face: u8, tx: u32, ty: u32, part: u32) -> Vec<u8> {
    let mut k = vec![ARTIFACT_RECORD_PART, face];
    k.extend_from_slice(&tx.to_be_bytes());
    k.extend_from_slice(&ty.to_be_bytes());
    k.extend_from_slice(&part.to_be_bytes());
    k
}

/// The prefix that reads every rock record part in one scan.
#[must_use]
pub fn artifact_record_part_prefix() -> Vec<u8> {
    vec![ARTIFACT_RECORD_PART]
}

/// A rock record part, framed (cut under the field cap: infallible).
#[must_use]
pub fn encode_artifact_record_part(part: &ArtifactRecordPart) -> Vec<u8> {
    TlvWriter::new(ARTIFACT_RECORD_PART_SCHEMA)
        .required(art::FACE, &part.face)
        .and_then(|w| w.required(art::TX, &part.tx))
        .and_then(|w| w.required(art::TY, &part.ty))
        .and_then(|w| w.required_block(art::BYTES, &part.bytes))
        .and_then(|w| w.required(art::RECORD_PART, &part.part))
        .and_then(|w| w.required(art::RECORD_PARTS, &part.parts))
        .expect("a record part is cut under the field cap and encodes infallibly")
        .finish()
}

/// A rock record part read back, or a named refusal.
///
/// # Errors
/// The bytes are not a record part this build can read.
pub fn decode_artifact_record_part(bytes: &[u8]) -> Result<ArtifactRecordPart, String> {
    let r = TlvReader::parse(ARTIFACT_RECORD_PART_SCHEMA, bytes)
        .map_err(|e| format!("a stored rock record part does not decode: {e}"))?;
    Ok(ArtifactRecordPart {
        face: field(&r, art::FACE, "face")?,
        tx: field(&r, art::TX, "tx")?,
        ty: field(&r, art::TY, "ty")?,
        bytes: block(&r, art::BYTES, "bytes")?,
        part: field(&r, art::RECORD_PART, "part")?,
        parts: field(&r, art::RECORD_PARTS, "parts")?,
    })
}

/// The prefix that reads every coast part in one scan.
#[must_use]
pub fn artifact_coast_part_prefix() -> Vec<u8> {
    vec![ARTIFACT_COAST_PART]
}

/// The head, framed.
#[must_use]
pub fn encode_artifact_head(head: &ArtifactHead) -> Vec<u8> {
    TlvWriter::new(ARTIFACT_HEAD_SCHEMA)
        .required(art::WORLD_TAG, &head.world_tag)
        .and_then(|w| w.required(art::VERSION, &head.version))
        .and_then(|w| w.required(art::EDGE, &head.edge))
        .and_then(|w| w.required(art::DIGEST, &head.digest))
        .and_then(|w| w.required(art::TILES_PER_EDGE, &head.tiles_per_edge))
        .and_then(|w| w.required(art::SEA_M, &head.sea_m))
        .and_then(|w| w.required(art::COAST_PARTS, &head.coast_parts))
        .expect("a head's fields are small and encode infallibly")
        .finish()
}

/// A tile, framed.
#[must_use]
pub fn encode_artifact_tile(tile: &ArtifactTile) -> Vec<u8> {
    TlvWriter::new(ARTIFACT_TILE_SCHEMA)
        .required(art::FACE, &tile.face)
        .and_then(|w| w.required(art::TX, &tile.tx))
        .and_then(|w| w.required(art::TY, &tile.ty))
        .and_then(|w| w.required_block(art::BYTES, &tile.bytes))
        .expect("a tile's bytes encode infallibly")
        .finish()
}

/// The pyramid's index, framed.
#[must_use]
pub fn encode_artifact_pyramid_index(index: &ArtifactPyramidIndex) -> Vec<u8> {
    TlvWriter::new(ARTIFACT_PYRAMID_INDEX_SCHEMA)
        .required(art::PART_WORDS, &index.part_words)
        .and_then(|w| w.required(art::PARTS_PER_LEVEL, &index.parts_per_level))
        .expect("an index's fields are small and encode infallibly")
        .finish()
}

/// One pyramid part, framed. The writer cuts a part at [`PYRAMID_PART_WORDS`], under the field
/// cap by construction.
#[must_use]
pub fn encode_artifact_pyramid_part(part: &ArtifactPyramidPart) -> Vec<u8> {
    TlvWriter::new(ARTIFACT_PYRAMID_PART_SCHEMA)
        .required(art::LEVEL, &part.level)
        .and_then(|w| w.required(art::PART, &part.part))
        .and_then(|w| w.required_block(art::PART_BYTES, &part.bytes))
        .and_then(|w| w.required_block(art::PART_WATER, &part.water_bytes))
        .expect("a part is cut under the field cap and encodes infallibly")
        .finish()
}

/// One coast part, framed. The writer cuts a part at [`COAST_PART_BYTES`], under the field cap by
/// construction.
#[must_use]
pub fn encode_artifact_coast_part(part: &ArtifactCoastPart) -> Vec<u8> {
    TlvWriter::new(ARTIFACT_COAST_PART_SCHEMA)
        .required(art::COAST_INDEX, &part.part)
        .and_then(|w| w.required(art::COAST_COUNT, &part.parts))
        .and_then(|w| w.required_block(art::COAST_BITS, &part.bits))
        .expect("a coast part is cut under the field cap and encodes infallibly")
        .finish()
}

/// A head read back, or a named refusal (a row that does not decode is refused, never defaulted).
///
/// # Errors
/// The bytes are not a head this build can read.
pub fn decode_artifact_head(bytes: &[u8]) -> Result<ArtifactHead, String> {
    let r = TlvReader::parse(ARTIFACT_HEAD_SCHEMA, bytes)
        .map_err(|e| format!("a stored artifact head does not decode: {e}"))?;
    Ok(ArtifactHead {
        world_tag: field(&r, art::WORLD_TAG, "world tag")?,
        version: field(&r, art::VERSION, "version")?,
        edge: field(&r, art::EDGE, "edge")?,
        digest: field(&r, art::DIGEST, "digest")?,
        tiles_per_edge: field(&r, art::TILES_PER_EDGE, "tiles per edge")?,
        sea_m: field(&r, art::SEA_M, "sea")?,
        coast_parts: field(&r, art::COAST_PARTS, "coast parts")?,
    })
}

/// A tile read back, or a named refusal.
///
/// # Errors
/// The bytes are not a tile this build can read.
pub fn decode_artifact_tile(bytes: &[u8]) -> Result<ArtifactTile, String> {
    let r = TlvReader::parse(ARTIFACT_TILE_SCHEMA, bytes)
        .map_err(|e| format!("a stored artifact tile does not decode: {e}"))?;
    Ok(ArtifactTile {
        face: field(&r, art::FACE, "face")?,
        tx: field(&r, art::TX, "tx")?,
        ty: field(&r, art::TY, "ty")?,
        bytes: block(&r, art::BYTES, "bytes")?,
    })
}

/// A pyramid index read back, or a named refusal.
///
/// # Errors
/// The bytes are not a pyramid index this build can read.
pub fn decode_artifact_pyramid_index(bytes: &[u8]) -> Result<ArtifactPyramidIndex, String> {
    let r = TlvReader::parse(ARTIFACT_PYRAMID_INDEX_SCHEMA, bytes)
        .map_err(|e| format!("a stored artifact pyramid index does not decode: {e}"))?;
    Ok(ArtifactPyramidIndex {
        part_words: field(&r, art::PART_WORDS, "part words")?,
        parts_per_level: field(&r, art::PARTS_PER_LEVEL, "parts per level")?,
    })
}

/// A pyramid part read back, or a named refusal.
///
/// # Errors
/// The bytes are not a pyramid part this build can read.
pub fn decode_artifact_pyramid_part(bytes: &[u8]) -> Result<ArtifactPyramidPart, String> {
    let r = TlvReader::parse(ARTIFACT_PYRAMID_PART_SCHEMA, bytes)
        .map_err(|e| format!("a stored artifact pyramid part does not decode: {e}"))?;
    Ok(ArtifactPyramidPart {
        level: field(&r, art::LEVEL, "level")?,
        part: field(&r, art::PART, "part")?,
        bytes: block(&r, art::PART_BYTES, "part bytes")?,
        water_bytes: block(&r, art::PART_WATER, "part water")?,
    })
}

/// A coast part read back, or a named refusal.
///
/// # Errors
/// The bytes are not a coast part this build can read.
pub fn decode_artifact_coast_part(bytes: &[u8]) -> Result<ArtifactCoastPart, String> {
    let r = TlvReader::parse(ARTIFACT_COAST_PART_SCHEMA, bytes)
        .map_err(|e| format!("a stored artifact coast part does not decode: {e}"))?;
    Ok(ArtifactCoastPart {
        part: field(&r, art::COAST_INDEX, "part")?,
        parts: field(&r, art::COAST_COUNT, "coast parts")?,
        bits: block(&r, art::COAST_BITS, "coast bits")?,
    })
}

/// The key for one built child's berth: the family tag, then the child's name.
///
/// The name is encoded rather than raw so a 128-bit built name and a 64-bit generated one both key
/// correctly — the encoding is what makes the keyspace indifferent to how wide a name is.
#[must_use]
pub fn berth_key(child: RealmId) -> Vec<u8> {
    let mut k = vec![BERTH];
    k.extend(postcard::to_allocvec(&child).expect("a realm name encodes infallibly"));
    k
}

/// The prefix that reads every berth this realm authored, in one scan.
#[must_use]
pub fn berth_prefix() -> Vec<u8> {
    vec![BERTH]
}

/// The key for this realm's own body. One realm, one body, so the tag IS the key.
#[must_use]
pub fn body_key() -> Vec<u8> {
    vec![BODY]
}

/// A berth, framed.
#[must_use]
pub fn encode_berth(berth: &Berth) -> Vec<u8> {
    TlvWriter::new(BERTH_SCHEMA)
        .required(tags::CHILD, &berth.child)
        .and_then(|w| w.required(tags::OFFSET, &berth.offset_m))
        .and_then(|w| w.optional(tags::FACING, &berth.facing))
        .and_then(|w| w.required(tags::BOUND, &berth.bound))
        .and_then(|w| w.required(tags::LOOK, &berth.look))
        .and_then(|w| w.required(tags::FENCE, &berth.fence))
        .expect("a berth's fields are small and encode infallibly")
        .finish()
}

/// A body, framed.
#[must_use]
pub fn encode_body(body: &BuiltBody) -> Vec<u8> {
    TlvWriter::new(BODY_SCHEMA)
        .required(tags::REALM, &body.realm)
        .and_then(|w| w.required(tags::OWNER, &body.owner))
        .and_then(|w| w.required(tags::BLUEPRINT, &body.blueprint))
        .and_then(|w| w.required(tags::BOUND, &body.bound))
        .and_then(|w| w.required(tags::LOOK, &body.look))
        .and_then(|w| w.required(tags::FACTS, &body.facts))
        .and_then(|w| w.required(tags::FENCE, &body.fence))
        .expect("a body's fields are small and encode infallibly")
        .finish()
}

/// A berth read back, or a named refusal.
///
/// ★ **A ROW THAT DOES NOT DECODE IS REFUSED, NEVER DEFAULTED.** The project bans decoding a durable
/// record to a default, and a berth is exactly why: a defaulted berth is a hull at the origin, which
/// is inside the star, and nothing would have reported a problem.
///
/// # Errors
/// The bytes are not a berth this build can read.
pub fn decode_berth(bytes: &[u8]) -> Result<Berth, String> {
    let r = TlvReader::parse(BERTH_SCHEMA, bytes)
        .map_err(|e| format!("a stored berth does not decode: {e}"))?;
    Ok(Berth {
        child: field(&r, tags::CHILD, "child")?,
        offset_m: field(&r, tags::OFFSET, "offset")?,
        // ★ ABSENT IN A ROW WRITTEN BEFORE THE FACING EXISTED, and then the parent's own axes — the
        // attitude every such hull was parked in. That is the old row's meaning, not a default for
        // a broken one: a facing that is present and does not decode is refused like any field.
        facing: optional_field(&r, tags::FACING, "facing")?.unwrap_or(glam::DQuat::IDENTITY),
        bound: field(&r, tags::BOUND, "bound")?,
        look: field(&r, tags::LOOK, "look")?,
        fence: field(&r, tags::FENCE, "fence")?,
    })
}

/// One field, or a refusal naming which one — monomorphic over the error path so the generic reader
/// above stays a straight line (HR5: all branching in one helper, never inside a generic body).
fn field<T: serde::de::DeserializeOwned>(
    r: &TlvReader<'_>,
    tag: u16,
    name: &str,
) -> Result<T, String> {
    r.required(tag).map_err(|e| malformed(name, &e))
}

/// The refusal of a row whose field `name` is not there or does not read.
fn malformed(name: &str, e: &vd_core::tlv::TlvError) -> String {
    format!("a stored row is missing or malformed at {name}: {e}")
}

/// One REQUIRED field that is a block of bytes (F8-17a), or a refusal naming it.
fn block(r: &TlvReader<'_>, tag: u16, name: &str) -> Result<Vec<u8>, String> {
    r.required_block(tag)
        .map(<[u8]>::to_vec)
        .map_err(|e| malformed(name, &e))
}

/// One OPTIONAL field: `None` when the writer (an older binary) did not state it, or a refusal naming
/// it when it is present and does not decode.
fn optional_field<T: serde::de::DeserializeOwned>(
    r: &TlvReader<'_>,
    tag: u16,
    name: &str,
) -> Result<Option<T>, String> {
    r.optional(tag)
        .map_err(|e| format!("a stored row is malformed at {name}: {e}"))
}

/// ★ A LOOSE THING AT REST AS ITS ROW HOLDS IT (ruling PH52; the step 1 plan's §3.83 item 3). A row is a thing at
/// rest, held and settled, so its tier and its anchor fence are not stored: a boot anchors it at its own lease.
///
/// **Example.** A crate rests on the home planet's plain over patch 1 at tick 1 000, in the stay that began when it was
/// made there: its row holds its id, its pose stamped at tick 1 000 with its velocity nought, the genesis stay and
/// patch 1 with the word of its tile. A year later the shard boots with a newer world: the tile's word is another one,
/// and the crate wakes when the tile comes.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredRest {
    pub thing: EntityId,
    pub pose: StampedPose,
    pub stay: TransferId,
    pub patches: Vec<Patch>,
}

/// The key of one thing's row: the family tag, then the thing's id.
#[must_use]
pub fn rest_key(thing: EntityId) -> Vec<u8> {
    let mut k = vec![REST];
    k.extend(postcard::to_allocvec(&thing).expect("an entity id encodes infallibly"));
    k
}

/// The prefix that reads every thing at rest this realm keeps, in one scan.
#[must_use]
pub fn rest_prefix() -> Vec<u8> {
    vec![REST]
}

/// A thing at rest, framed.
#[must_use]
pub fn encode_rest(row: &StoredRest) -> Vec<u8> {
    let ids: Vec<u64> = row.patches.iter().map(|patch| patch.id).collect();
    let words: Vec<u64> = row.patches.iter().map(|patch| patch.word).collect();
    TlvWriter::new(REST_SCHEMA)
        .required(rest_tags::THING, &row.thing)
        .and_then(|w| w.required(rest_tags::POSE, &row.pose))
        .and_then(|w| w.required(rest_tags::STAY, &row.stay))
        .and_then(|w| w.required(rest_tags::PATCHES, &ids))
        .and_then(|w| w.required(rest_tags::WORDS, &words))
        .expect("a thing at rest's fields are small and encode infallibly")
        .finish()
}

/// A thing at rest read back, or a named refusal. Refused rather than defaulted: a defaulted thing at rest is a crate
/// at the realm's centre, inside the planet.
///
/// # Errors
/// The bytes are not a thing at rest this build can read.
pub fn decode_rest(bytes: &[u8]) -> Result<StoredRest, String> {
    let r = TlvReader::parse(REST_SCHEMA, bytes)
        .map_err(|e| format!("a stored thing at rest does not decode: {e}"))?;
    let ids: Vec<u64> = field(&r, rest_tags::PATCHES, "patches")?;
    // ★ ABSENT IN A ROW WRITTEN BEFORE THE WORDS: the thing then rests on a ground that nobody knows, and wakes once
    // when a ground comes there.
    let words: Vec<u64> = optional_field(&r, rest_tags::WORDS, "words")?
        .unwrap_or_else(|| vec![Patch::UNKNOWN; ids.len()]);
    if words.len() != ids.len() {
        return Err(format!(
            "a stored thing at rest has {} words for {} patches",
            words.len(),
            ids.len()
        ));
    }
    let patches = ids.into_iter().zip(words);
    Ok(StoredRest {
        thing: field(&r, rest_tags::THING, "thing")?,
        pose: field(&r, rest_tags::POSE, "pose")?,
        stay: field(&r, rest_tags::STAY, "stay")?,
        patches: patches.map(|(id, word)| Patch { id, word }).collect(),
    })
}

/// A body read back, or a named refusal. Refused rather than defaulted, for the same reason a berth is.
///
/// # Errors
/// The bytes are not a body this build can read.
pub fn decode_body(bytes: &[u8]) -> Result<BuiltBody, String> {
    let r = TlvReader::parse(BODY_SCHEMA, bytes)
        .map_err(|e| format!("a stored body does not decode: {e}"))?;
    Ok(BuiltBody {
        realm: field::<RealmId>(&r, tags::REALM, "realm")?,
        owner: field::<AccountId>(&r, tags::OWNER, "owner")?,
        blueprint: field::<BlueprintId>(&r, tags::BLUEPRINT, "blueprint")?,
        bound: field::<Boundary>(&r, tags::BOUND, "bound")?,
        look: field::<Boundary>(&r, tags::LOOK, "look")?,
        facts: field::<BuiltFacts>(&r, tags::FACTS, "facts")?,
        fence: field::<Fence>(&r, tags::FENCE, "fence")?,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ArtifactCoastPart, ArtifactHead, ArtifactPyramidIndex, ArtifactPyramidPart, ArtifactTile,
        COAST_PART_BYTES, PYRAMID_PART_WORDS, artifact_coast_part_key, artifact_coast_part_prefix,
        artifact_head_key, artifact_lakes_key, artifact_pyramid_key, artifact_pyramid_part_key,
        artifact_pyramid_part_prefix, artifact_tile_key, artifact_tile_prefix,
        decode_artifact_coast_part, decode_artifact_head, decode_artifact_pyramid_index,
        decode_artifact_pyramid_part, decode_artifact_tile, encode_artifact_coast_part,
        encode_artifact_head, encode_artifact_pyramid_index, encode_artifact_pyramid_part,
        encode_artifact_tile, far_lakes_key, far_shares_key, sea_wind_key,
    };
    use super::{
        BERTH_SCHEMA, BODY_SCHEMA, BlockStoreTuning, CHUNK_DELTA_SCHEMA, CHUNK_PYRAMID_SCHEMA,
        berth_key, berth_prefix, body_key, decode_berth, decode_body, encode_berth, encode_body,
        owner_fence_key,
    };
    use super::{
        artifact_words_key, edited_storm_key, edited_storms_prefix, season_rows_key,
        weather_epoch_key,
    };
    use vd_core::built::{Berth, BlueprintId, BuiltBody, BuiltFacts};
    use vd_core::entity_kind::EntityKind;
    use vd_core::entity_kind::SchemaId;
    use vd_core::fence::Fence;
    use vd_core::geometry::Boundary;
    use vd_core::glam::DVec3;
    use vd_core::ids::{AccountId, EntityId};
    use vd_core::pose::RealmId;

    /// ★ THE ARTIFACT's ROWS (slice 8c stage C4; the pyramid's part rows since the far-view ship's
    /// first flight, 2026-09-20): the head, a tile, the pyramid's index and a part round-trip
    /// through their frames; the keys order a face's tiles by column then row and a level's parts
    /// in order; a part cut at the store's size stays under the TLV field cap; a row that does not
    /// decode is refused by name, never defaulted.
    #[test]
    fn artifact_rows_round_trip_and_refuse_garbage() {
        let head = ArtifactHead {
            world_tag: 0xdead_beef,
            version: 1,
            edge: 1_216,
            digest: [7, 11],
            tiles_per_edge: 19,
            sea_m: -1_250,
            coast_parts: 34,
        };
        assert_eq!(
            decode_artifact_head(&encode_artifact_head(&head)),
            Ok(head.clone())
        );
        let tile = ArtifactTile {
            face: 3,
            tx: 2,
            ty: 18,
            bytes: vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
        };
        assert_eq!(
            decode_artifact_tile(&encode_artifact_tile(&tile)),
            Ok(tile.clone())
        );
        let index = ArtifactPyramidIndex {
            part_words: PYRAMID_PART_WORDS as u32,
            parts_per_level: vec![37, 10, 3],
        };
        assert_eq!(
            decode_artifact_pyramid_index(&encode_artifact_pyramid_index(&index)),
            Ok(index.clone())
        );
        let part = ArtifactPyramidPart {
            level: 1,
            part: 36,
            bytes: vec![0xAB; PYRAMID_PART_WORDS * 2],
            water_bytes: vec![0xCD; PYRAMID_PART_WORDS * 2],
        };
        let encoded = encode_artifact_pyramid_part(&part);
        assert!(encoded.len() < vd_core::tlv::MAX_FIELD_BYTES);
        assert_eq!(decode_artifact_pyramid_part(&encoded), Ok(part));
        assert_eq!(artifact_head_key(), vec![4]);
        // ★ The sea wind's row (ruling B109): its own family, then the digest's two words.
        assert_eq!(
            sea_wind_key([1, 2]),
            vec![11, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2]
        );
        // ★ The far lakes' row (ruling B116): its own family, then the fine input word.
        assert_eq!(far_lakes_key(3), vec![12, 0, 0, 0, 0, 0, 0, 0, 3]);
        // ★ The far shares' row (ruling B247 item 3): its own family, then the digest's two words.
        assert_eq!(
            far_shares_key([1, 2]),
            vec![18, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2]
        );
        assert_eq!(artifact_lakes_key(), vec![13]);
        // ★ The words the world was solved from (ruling B141): one row beside the head.
        assert_eq!(artifact_words_key(), vec![14]);
        // ★ Each season's air by latitude (ruling B147): its own family, then the digest's two words.
        assert_eq!(
            season_rows_key([1, 2]),
            vec![15, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2]
        );
        // ★ The weather's family (ruling B147): the epoch's one row, then the edited storms' rows by id, under the prefix.
        assert_eq!(weather_epoch_key(), vec![16, 1]);
        assert_eq!(edited_storms_prefix(), vec![16, 2]);
        assert_eq!(edited_storm_key(5), vec![16, 2, 0, 0, 0, 0, 0, 0, 0, 5]);
        assert!(edited_storm_key(5).starts_with(&edited_storms_prefix()));
        assert_eq!(artifact_pyramid_key(), vec![6]);
        assert_eq!(artifact_tile_prefix(), vec![5]);
        assert_eq!(artifact_pyramid_part_prefix(), vec![7]);
        assert_eq!(
            artifact_pyramid_part_key(1, 36),
            vec![7, 0, 0, 0, 1, 0, 0, 0, 36]
        );
        assert!(artifact_pyramid_part_key(1, 1) < artifact_pyramid_part_key(1, 2));
        assert!(artifact_pyramid_part_key(1, 300) < artifact_pyramid_part_key(2, 0));
        assert_eq!(
            artifact_tile_key(3, 2, 18),
            vec![5, 3, 0, 0, 0, 2, 0, 0, 0, 18]
        );
        assert!(artifact_tile_key(3, 2, 18) < artifact_tile_key(3, 3, 0));
        assert!(artifact_tile_key(3, 2, 18) > artifact_tile_key(3, 2, 17));
        // ★ THE COAST PART (2026-09-22, ruling W10): a part of the store's own cut round-trips,
        // stays under the field cap, keys in order after the pyramid's parts, and refuses another
        // schema's bytes by name.
        let coast = ArtifactCoastPart {
            part: 33,
            parts: 34,
            bits: vec![0xA5; COAST_PART_BYTES],
        };
        let coast_bytes = encode_artifact_coast_part(&coast);
        assert!(coast_bytes.len() < vd_core::tlv::MAX_FIELD_BYTES);
        assert_eq!(decode_artifact_coast_part(&coast_bytes), Ok(coast));
        assert_eq!(artifact_coast_part_prefix(), vec![8]);
        assert_eq!(artifact_coast_part_key(33), vec![8, 0, 0, 0, 33]);
        assert!(artifact_coast_part_key(1) < artifact_coast_part_key(2));
        assert!(artifact_coast_part_key(0) > artifact_pyramid_part_key(9, 9));
        assert!(
            decode_artifact_coast_part(&encode_artifact_head(&head))
                .expect_err("another schema")
                .contains("coast part does not decode")
        );
        assert!(decode_artifact_head(&coast_bytes).is_err());
        assert!(decode_artifact_head(b"nonsense").is_err());
        assert!(decode_artifact_tile(&encode_artifact_head(&head)).is_err());
        assert!(
            decode_artifact_pyramid_index(&encoded)
                .expect_err("another schema")
                .contains("pyramid index does not decode")
        );
        assert!(
            decode_artifact_pyramid_part(&encode_artifact_pyramid_index(&index))
                .expect_err("another schema")
                .contains("pyramid part does not decode")
        );
    }

    fn ship(seq: u64) -> RealmId {
        RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, seq, 0))
    }
    fn a_berth(child: RealmId) -> Berth {
        Berth {
            child,
            offset_m: DVec3::new(1000.0, 0.0, 0.0),
            facing: glam::DQuat::from_rotation_z(0.25),
            bound: Boundary::Shell { r: 20.0 },
            look: Boundary::Shell { r: 20.0 },
            fence: Fence(1),
        }
    }
    fn a_body() -> BuiltBody {
        BuiltBody {
            realm: ship(1),
            owner: AccountId(1000),
            blueprint: BlueprintId(7),
            bound: Boundary::Shell { r: 20.0 },
            look: Boundary::Shell { r: 20.0 },
            facts: BuiltFacts {
                mass_g: 50_000_000,
                cross_section_mm2: 12_000_000,
                drag_micro: 820_000,
                max_push_micro_mps2: 98_100_000,
                max_turn_micro_radps2: 800_000,
            },
            fence: Fence(1),
        }
    }

    #[test]
    fn a_berth_round_trips_through_its_own_key() {
        let berth = a_berth(ship(1));
        let read = decode_berth(&encode_berth(&berth)).expect("a written berth reads back");
        assert_eq!(read.child, berth.child);
        assert_eq!(read.offset_m, berth.offset_m);
        assert_eq!(read.facing, berth.facing, "the attitude it was parked in");
    }

    /// ★ A BERTH WRITTEN BEFORE THE FACING EXISTED (2026-09-27) reads as the parent's own axes — the
    /// attitude every such hull was parked in — and a facing that is present but does not decode is
    /// refused by name, never defaulted.
    #[test]
    fn an_older_berth_reads_as_the_parents_axes_and_a_broken_facing_is_refused() {
        let berth = a_berth(ship(1));
        let older = vd_core::tlv::TlvWriter::new(super::BERTH_SCHEMA)
            .required(super::tags::CHILD, &berth.child)
            .and_then(|w| w.required(super::tags::OFFSET, &berth.offset_m))
            .and_then(|w| w.required(super::tags::BOUND, &berth.bound))
            .and_then(|w| w.required(super::tags::LOOK, &berth.look))
            .and_then(|w| w.required(super::tags::FENCE, &berth.fence))
            .expect("an older berth encodes")
            .finish();
        let read = decode_berth(&older).expect("an older berth reads back");
        assert_eq!(read.facing, glam::DQuat::IDENTITY);
        assert_eq!(read.offset_m, berth.offset_m);
        let broken = vd_core::tlv::TlvWriter::new(super::BERTH_SCHEMA)
            .required(super::tags::CHILD, &berth.child)
            .and_then(|w| w.required(super::tags::OFFSET, &berth.offset_m))
            .and_then(|w| w.optional(super::tags::FACING, &[0xFF_u8; 3]))
            .and_then(|w| w.required(super::tags::BOUND, &berth.bound))
            .and_then(|w| w.required(super::tags::LOOK, &berth.look))
            .and_then(|w| w.required(super::tags::FENCE, &berth.fence))
            .expect("a berth with a broken facing encodes")
            .finish();
        assert!(
            decode_berth(&broken)
                .expect_err("a broken facing is refused")
                .contains("facing")
        );
    }

    /// ★ A THING AT REST's ROW (ruling PH52; the step 1 plan's §3.83 item 3): it reads back whole under its own key;
    /// its key is in the family's one prefix; bytes that are not a row, and a row without any one of its four fields,
    /// are refused by name, never defaulted.
    #[test]
    fn a_thing_at_rest_round_trips_and_a_broken_row_is_refused_by_name() {
        use super::{
            Patch, StoredRest, decode_rest, encode_rest, rest_key, rest_prefix, rest_tags,
        };
        use vd_core::entity_kind::EntityKind;
        let row = StoredRest {
            thing: vd_core::EntityId::pack(EntityKind::Debris, 1, 7, 3),
            pose: vd_core::pose::StampedPose::at_rest(
                vd_core::pose::FrameRef::SystemSpace { system_seed: 7 },
                glam::DVec3::new(6.0e6, 1.0, -2.5),
                vd_core::UniverseTick(1_000),
            ),
            stay: vd_core::TransferId(0xB7),
            patches: vec![Patch { id: 1, word: 0xA1 }, Patch { id: 9, word: 0 }],
        };
        let (ids, words) = (vec![1_u64, 9], vec![0xA1_u64, 0]);
        let bytes = encode_rest(&row);
        assert_eq!(
            decode_rest(&bytes),
            Ok(row.clone()),
            "a written row reads back whole"
        );
        assert!(rest_key(row.thing).starts_with(&rest_prefix()));
        assert_ne!(
            rest_key(row.thing),
            rest_key(vd_core::EntityId::pack(EntityKind::Debris, 1, 7, 4))
        );
        assert!(
            decode_rest(&[0xFF; 7])
                .expect_err("bytes that are not a row are refused")
                .contains("does not decode")
        );
        for (missing, name) in [
            (rest_tags::THING, "thing"),
            (rest_tags::POSE, "pose"),
            (rest_tags::STAY, "stay"),
            (rest_tags::PATCHES, "patches"),
        ] {
            // Each present field is written with the type of its own tag, so only the missing one fails.
            let w = vd_core::tlv::TlvWriter::new(super::REST_SCHEMA);
            let w = if missing == rest_tags::THING {
                w
            } else {
                w.required(rest_tags::THING, &row.thing).expect("a field")
            };
            let w = if missing == rest_tags::POSE {
                w
            } else {
                w.required(rest_tags::POSE, &row.pose).expect("a field")
            };
            let w = if missing == rest_tags::STAY {
                w
            } else {
                w.required(rest_tags::STAY, &row.stay).expect("a field")
            };
            let w = if missing == rest_tags::PATCHES {
                w
            } else {
                w.required(rest_tags::PATCHES, &ids).expect("a field")
            };
            let err = decode_rest(&w.finish()).expect_err("a row without a field is refused");
            assert!(err.contains(name), "{name}: {err}");
        }
        // ★ THE WORDS (F8-15d): a row written before them reads back whole, its ground unknown; a row whose words are
        // not as many as its patches, or no words at all, is refused by name.
        let written = || {
            vd_core::tlv::TlvWriter::new(super::REST_SCHEMA)
                .required(rest_tags::THING, &row.thing)
                .and_then(|w| w.required(rest_tags::POSE, &row.pose))
                .and_then(|w| w.required(rest_tags::STAY, &row.stay))
                .and_then(|w| w.required(rest_tags::PATCHES, &ids))
                .expect("the older fields")
        };
        let unknown = |id: u64| Patch {
            id,
            word: Patch::UNKNOWN,
        };
        let older = StoredRest {
            patches: vec![unknown(1), unknown(9)],
            ..row.clone()
        };
        assert_eq!(decode_rest(&written().finish()), Ok(older));
        let with = |bad: &dyn Fn() -> vd_core::tlv::TlvWriter| decode_rest(&bad().finish());
        let short = with(&|| {
            let w = written().required(rest_tags::WORDS, &words[..1].to_vec());
            w.expect("a field")
        });
        assert_eq!(
            short,
            Err("a stored thing at rest has 1 words for 2 patches".to_owned())
        );
        let broken = with(&|| {
            written()
                .required(rest_tags::WORDS, &0xFFu8)
                .expect("a field")
        });
        assert!(broken.expect_err("no words").contains("words"));
    }

    #[test]
    fn a_body_round_trips_with_its_whole_minted_name() {
        let body = a_body();
        let read = decode_body(&encode_body(&body)).expect("a written body reads back");
        assert_eq!(
            read.realm, body.realm,
            "the whole 128-bit name survives the store"
        );
        assert_eq!(read.owner, body.owner);
    }

    #[test]
    fn every_berth_shares_one_prefix_so_a_parent_reads_them_in_one_scan() {
        // ★ SL9: a parent's built children are unbounded, so reading them must be ONE scan of one
        // prefix — never a lookup per child, and never a walk of every key in the file.
        let prefix = berth_prefix();
        for seq in 1..=64 {
            assert!(
                berth_key(ship(seq)).starts_with(&prefix),
                "every berth is under one prefix"
            );
        }
    }

    #[test]
    fn two_children_never_share_a_key() {
        // A shared key would silently lose one hull: the second write overwrites the first, and
        // nothing reports it.
        assert_ne!(berth_key(ship(1)), berth_key(ship(2)));
        // A generated child and a built one key differently too, even though their names differ in
        // width — the encoding is what makes the keyspace indifferent to that.
        assert_ne!(berth_key(ship(1)), berth_key(RealmId::Planet(1)));
    }

    #[test]
    fn a_berth_and_a_body_can_never_be_read_as_each_other() {
        // ★ THE FAMILIES ARE SEPARATE TAGS, and that is load-bearing: the encoding is positional and
        // carries no field names, so two different row shapes can decode from one set of bytes with no
        // error at all. The tag is what stops a body being read as a berth.
        assert_ne!(berth_key(ship(1))[0], body_key()[0]);
    }

    #[test]
    fn a_row_that_does_not_decode_is_refused_and_not_defaulted() {
        // A defaulted berth is a hull at the origin — which is inside the star — and nothing would
        // have reported a problem. The project bans decoding a durable record to a default, and this
        // is exactly the case the ban exists for.
        let refusal = decode_berth(&[0xFF, 0xFF, 0xFF]).expect_err("garbage is refused");
        assert!(
            refusal.contains("does not decode"),
            "and it says so: {refusal}"
        );
        assert!(decode_body(&[0xFF, 0xFF, 0xFF]).is_err());
    }

    #[test]
    fn a_reader_survives_a_field_it_has_never_heard_of() {
        // ★ THIS IS WHY THE ROWS ARE FRAMED, and it is the only test that proves it.
        //
        // Our codec writes values in order and NO NAMES. Without framing, a row written by a newer
        // build is read by an older one as its own fields — silently, with no error. This codebase has
        // paid for that once: its note records that decode-to-default "silently zeroed players on
        // rolling deploys".
        //
        // Here a FUTURE writer appends a block table at tag 9. Today's reader has never heard of tag 9.
        // It must step over it by its stated length and read everything it does know, correctly.
        let body = a_body();
        let future = vd_core::tlv::TlvWriter::new(super::BODY_SCHEMA)
            .required(super::tags::REALM, &body.realm)
            .and_then(|w| w.required(super::tags::OWNER, &body.owner))
            .and_then(|w| w.required(super::tags::BLUEPRINT, &body.blueprint))
            .and_then(|w| w.required(super::tags::BOUND, &body.bound))
            .and_then(|w| w.required(super::tags::LOOK, &body.look))
            .and_then(|w| w.required(super::tags::FACTS, &body.facts))
            .and_then(|w| w.required(super::tags::FENCE, &body.fence))
            // A field from a build that does not exist yet — blocks, when they land.
            .and_then(|w| w.optional(9, &vec![1_u8; 64]))
            .expect("a future body encodes")
            .finish();

        let read = decode_body(&future).expect("today's reader reads tomorrow's row");
        assert_eq!(read.realm, body.realm, "the name survived an unknown field");
        assert_eq!(read.owner, body.owner);
        assert_eq!(read.facts, body.facts, "and so did everything after it");
    }

    #[test]
    fn a_row_cut_in_half_is_an_error_and_not_a_shorter_row() {
        // Without the declared field count, a row cut at a field boundary parses as a VALID smaller
        // row — a property a test in this codebase found the hard way. A hull whose mass simply
        // vanished would fly wrong for ever and nothing would say so.
        let whole = encode_body(&a_body());
        let bytes = whole.len();
        for cut in [4, bytes / 3, bytes / 2, bytes - 1] {
            let refused = decode_body(&whole[..cut]).is_err();
            assert!(refused, "a row cut at {cut} of {bytes} bytes is refused");
        }
    }

    #[test]
    fn a_berth_read_as_a_body_is_refused_by_its_own_shape() {
        // The shapes are separate ids, so one can never be read as the other — which matters because
        // the bytes carry no names and a wrong reading would look like data.
        let berth_bytes = encode_berth(&a_berth(ship(1)));
        assert!(decode_body(&berth_bytes).is_err(), "a berth is not a body");
        let body_bytes = encode_body(&a_body());
        assert!(decode_berth(&body_bytes).is_err(), "a body is not a berth");
    }

    #[test]
    fn the_framing_costs_what_was_claimed_and_not_more() {
        // MEASURED, so the trade stated in the module note is a number rather than an argument.
        let body = encode_body(&a_body());
        let berth = encode_berth(&a_berth(ship(1)));
        println!(
            "[framing] a body is {} bytes, a berth is {} bytes",
            body.len(),
            berth.len()
        );
        // A body is written a handful of times per ship, ever, and read once at boot. A hundred bytes
        // there is free. The same hundred bytes on the per-tick movement lane would be fifty times a
        // second, per ship — which is why that lane is NOT framed.
        let (body_b, berth_b) = (body.len(), berth.len());
        assert!(body_b < 200, "a body stays small: {body_b} bytes");
        assert!(berth_b < 200, "a berth stays small: {berth_b} bytes");
    }

    /// The slice 4 plant: the two block families and the owner-fence key never collide with what the
    /// store already holds, and the tuning struct names every number without stating one.
    #[test]
    fn the_block_store_plant_takes_free_ids_and_a_free_key_family() {
        let schemas = [
            BODY_SCHEMA,
            BERTH_SCHEMA,
            CHUNK_DELTA_SCHEMA,
            CHUNK_PYRAMID_SCHEMA,
        ];
        let distinct: std::collections::BTreeSet<u16> = schemas.iter().map(|s| s.0).collect();
        assert_eq!(distinct.len(), schemas.len(), "a schema id is taken twice");
        assert_eq!(
            (CHUNK_DELTA_SCHEMA, CHUNK_PYRAMID_SCHEMA),
            (SchemaId(32), SchemaId(33))
        );
        let families = [berth_prefix()[0], body_key()[0], owner_fence_key()[0]];
        let distinct: std::collections::BTreeSet<_> = families.iter().collect();
        assert_eq!(
            distinct.len(),
            families.len(),
            "a key family is taken twice"
        );
        assert_eq!(owner_fence_key(), vec![3]);
        assert_ne!(owner_fence_key()[0], 0, "key 0 is the store's label row");
        let tuning = BlockStoreTuning {
            checkpoint_interval_ticks: 1,
            realm_byte_budget: 1,
            session_rows_per_second: 1,
            max_reach_m: 1,
            pyramid_storage_block_cells: 1,
            parked_ticks_max: 1,
        };
        assert_eq!(tuning, tuning.clone(), "six named numbers, none shipped");
    }

    /// ★ G-BLOCK 4 (F8-17a, ruling PH83; the step 1 plan's §3.127): EACH STORED ROW THAT HOLDS A BLOCK OF BYTES IS THE ROW OF AN OLDER
    /// BUILD, byte for byte, and an older row reads. A row without its block is refused by name.
    ///
    /// **Example.** The home planet's store holds more than a hundred gigabytes of tiles. Nobody writes it again for this change.
    #[test]
    fn g_block_leaves_each_stored_row_as_it_was() {
        use super::{
            ARTIFACT_COAST_PART_SCHEMA, ARTIFACT_PYRAMID_PART_SCHEMA, ARTIFACT_RECORD_PART_SCHEMA,
            ARTIFACT_TILE_SCHEMA, ArtifactRecordPart, FINE_PART_SCHEMA, FinePart, art,
            decode_artifact_record_part, decode_fine_part, encode_artifact_record_part,
            encode_fine_part, fine,
        };
        use vd_core::tlv::{TlvReader, TlvWriter};
        let bytes: Vec<u8> = (0..20_000).map(|k| (k % 251) as u8).collect();
        let water = bytes[1..].to_vec();
        // An older build's row: each number, then each block as a list of numbers. (A number under 128 is one byte at each width.)
        let older = |schema: SchemaId, numbers: &[(u16, u32)], lists: &[(u16, &Vec<u8>)]| {
            let row = TlvWriter::new(schema);
            let row = numbers.iter().fold(row, |row, (tag, number)| {
                row.required(*tag, number).expect("a number")
            });
            let row = lists.iter().fold(row, |row, (tag, list)| {
                row.required(*tag, *list).expect("a list")
            });
            row.finish()
        };
        let lacks = |schema: SchemaId, row: &[u8], tag: u16| {
            let row = TlvReader::parse(schema, row).expect("parse");
            row.without_field(tag)
        };

        let part = FinePart {
            part: 2,
            parts: 9,
            bytes: bytes.clone(),
        };
        let row = older(
            FINE_PART_SCHEMA,
            &[(fine::PART, 2), (fine::PARTS, 9)],
            &[(fine::BYTES, &bytes)],
        );
        assert_eq!(encode_fine_part(&part), row);
        assert_eq!(decode_fine_part(&row), Ok(part));
        let refused = decode_fine_part(&lacks(FINE_PART_SCHEMA, &row, fine::BYTES));
        let why = "a stored row is missing or malformed at bytes: required tag 3 missing";
        let refused = refused.expect_err("a row without its block");
        assert!(refused.starts_with(why), "{refused}");

        let tile = ArtifactTile {
            face: 3,
            tx: 2,
            ty: 18,
            bytes: bytes.clone(),
        };
        let row = older(
            ARTIFACT_TILE_SCHEMA,
            &[(art::FACE, 3), (art::TX, 2), (art::TY, 18)],
            &[(art::BYTES, &bytes)],
        );
        assert_eq!(encode_artifact_tile(&tile), row);
        assert_eq!(decode_artifact_tile(&row), Ok(tile));

        let record = ArtifactRecordPart {
            face: 4,
            tx: 5,
            ty: 6,
            part: 1,
            parts: 2,
            bytes: bytes.clone(),
        };
        let numbers = [
            (art::FACE, 4),
            (art::TX, 5),
            (art::TY, 6),
            (art::RECORD_PART, 1),
            (art::RECORD_PARTS, 2),
        ];
        let row = older(
            ARTIFACT_RECORD_PART_SCHEMA,
            &numbers,
            &[(art::BYTES, &bytes)],
        );
        assert_eq!(encode_artifact_record_part(&record), row);
        assert_eq!(decode_artifact_record_part(&row), Ok(record));

        let level = ArtifactPyramidPart {
            level: 1,
            part: 36,
            bytes: bytes.clone(),
            water_bytes: water.clone(),
        };
        let row = older(
            ARTIFACT_PYRAMID_PART_SCHEMA,
            &[(art::LEVEL, 1), (art::PART, 36)],
            &[(art::PART_BYTES, &bytes), (art::PART_WATER, &water)],
        );
        assert_eq!(encode_artifact_pyramid_part(&level), row);
        assert_eq!(decode_artifact_pyramid_part(&row), Ok(level));

        let coast = ArtifactCoastPart {
            part: 33,
            parts: 34,
            bits: bytes.clone(),
        };
        let row = older(
            ARTIFACT_COAST_PART_SCHEMA,
            &[(art::COAST_INDEX, 33), (art::COAST_COUNT, 34)],
            &[(art::COAST_BITS, &bytes)],
        );
        assert_eq!(encode_artifact_coast_part(&coast), row);
        assert_eq!(decode_artifact_coast_part(&row), Ok(coast));
    }

    /// ★ A FINE TILE'S RECORD IN ITS PART ROWS (B2): written in 32 KiB parts under the tile's own prefix, read back whole;
    /// a shorter record rewritten drops the parts past its count in the same batch; a raw and a finished record of one
    /// tile, and two input words, never share a row; a part out of place or one that does not decode is refused by name.
    #[test]
    fn a_fine_record_is_kept_in_parts_and_read_back_whole() {
        use super::{
            FINE_PART_BYTES, FINE_PART_SCHEMA, FineAt, FineForm, FinePart, decode_fine_part,
            encode_fine_part,
        };
        use super::{
            delete_fine_parts, delete_fine_record, fine_part_key, fine_tile_prefix,
            read_fine_record, read_fine_span, write_fine_parts, write_fine_record,
        };
        use crate::io::Store;
        let mut store = crate::io::mem::MemStore::default();
        let at = FineAt {
            form: FineForm::Finished,
            input: 0xF1E,
            level: 1,
            face: 3,
            tx: 23,
            ty: 69,
        };
        let raw = FineAt {
            form: FineForm::Raw,
            ..at
        };
        let other = FineAt { input: 0xF1F, ..at };
        assert_eq!(read_fine_record(&store, &at), Ok(None));
        let record: Vec<u8> = (0..2 * FINE_PART_BYTES + 100)
            .map(|k| (k % 251) as u8)
            .collect();
        assert_eq!(write_fine_record(&mut store, &at, &record), 3);
        assert_eq!(read_fine_span(&store, &at, (0, 1)), Ok(None));
        store.commit();
        assert_eq!(read_fine_record(&store, &at), Ok(Some(record.clone())));
        // ★ Some of its bytes (F8-15d): each span as the record has it, inside one part, over two and over three; no
        // bytes where none are asked; nothing where its first part does not stand; a refusal where a later part is
        // short of the span.
        let spans = [
            (0, 1),
            (FINE_PART_BYTES - 1, FINE_PART_BYTES + 1),
            (5, record.len()),
            (2 * FINE_PART_BYTES, record.len()),
            (7, 7),
        ];
        for (from, to) in spans {
            let span = read_fine_span(&store, &at, (from, to));
            assert_eq!(span, Ok(Some(record[from..to].to_vec())), "{from}..{to}");
        }
        let past = read_fine_span(&store, &at, (0, record.len() + 1));
        assert!(past.expect_err("past the end").contains("short of"));
        let far = (4 * FINE_PART_BYTES, 4 * FINE_PART_BYTES + 1);
        assert_eq!(read_fine_span(&store, &at, far), Ok(None));
        assert_eq!(read_fine_record(&store, &raw), Ok(None));
        assert_eq!(read_fine_record(&store, &other), Ok(None));
        assert_ne!(fine_tile_prefix(&raw)[0], fine_tile_prefix(&at)[0]);
        // A shorter record: one part, and the two older parts go in the same commit.
        assert_eq!(write_fine_record(&mut store, &at, &[7, 8, 9]), 1);
        store.commit();
        assert_eq!(read_fine_record(&store, &at), Ok(Some(vec![7, 8, 9])));
        assert_eq!(store.scan(&fine_tile_prefix(&at)).len(), 1);
        // ★ By the count of the older one's rows (F8-17a): the same rows stand, and all of them go.
        assert_eq!(write_fine_parts(&mut store, &at, &record, 1), 3);
        store.commit();
        assert_eq!(read_fine_record(&store, &at), Ok(Some(record.clone())));
        assert_eq!(write_fine_parts(&mut store, &at, &[7, 8, 9], 3), 1);
        store.commit();
        assert_eq!(read_fine_record(&store, &at), Ok(Some(vec![7, 8, 9])));
        delete_fine_parts(&mut store, &at, 1);
        store.commit();
        assert!(store.scan(&fine_tile_prefix(&at)).is_empty());
        assert_eq!(write_fine_record(&mut store, &at, &[7, 8, 9]), 1);
        store.commit();
        // An empty record is one empty part.
        assert_eq!(write_fine_record(&mut store, &raw, &[]), 1);
        store.commit();
        assert_eq!(read_fine_record(&store, &raw), Ok(Some(Vec::new())));
        // A deleted record leaves no row; the finished tile beside it stays; a second delete deletes nothing.
        assert_eq!(delete_fine_record(&mut store, &raw), 1);
        store.commit();
        assert_eq!(read_fine_record(&store, &raw), Ok(None));
        assert_eq!(read_fine_record(&store, &at), Ok(Some(vec![7, 8, 9])));
        assert_eq!(delete_fine_record(&mut store, &raw), 0);
        // A part that states another place, or one that does not decode, refuses the record.
        let stray = FinePart {
            part: 1,
            parts: 1,
            bytes: vec![1],
        };
        store.put(&fine_part_key(&other, 0), &encode_fine_part(&stray).into());
        store.commit();
        assert!(read_fine_record(&store, &other).is_err());
        store.put(&fine_part_key(&other, 0), &crate::io::bytes(vec![0xFF]));
        store.commit();
        assert!(read_fine_record(&store, &other).is_err());
        assert_eq!(decode_fine_part(&encode_fine_part(&stray)), Ok(stray));
        assert_eq!(FINE_PART_SCHEMA, SchemaId(41));
    }

    /// ★ THE INPUT WORDS of a store's fine rows (the clean-out of old fine versions): each form's words found in order;
    /// one word's range holds every tile, level and part of that word and nothing of the next; the last word closes at
    /// the next family; a row of another family is never read as a word; a key too short to hold a word is refused.
    #[test]
    fn a_store_names_its_fine_words_and_each_word_is_one_range() {
        use super::{
            FINE_FINISHED, FINE_RAW, FineAt, FineForm, fine_part_key, fine_word_range, fine_words,
        };
        use crate::io::Store;
        let mut store = crate::io::mem::MemStore::default();
        let at = |form, input, level, face| FineAt {
            form,
            input,
            level,
            face,
            tx: 9,
            ty: 4,
        };
        let one = crate::io::bytes(vec![1]);
        for key in [
            fine_part_key(&at(FineForm::Raw, 7, 1, 0), 0),
            fine_part_key(&at(FineForm::Raw, 7, 2, 5), 3),
            fine_part_key(&at(FineForm::Raw, 0x9a57, 1, 2), 0),
            fine_part_key(&at(FineForm::Finished, 7, 1, 0), 0),
            fine_part_key(&at(FineForm::Finished, u64::MAX, 1, 0), 0),
            fine_part_key(&at(FineForm::Far, 7, 1, 0), 0),
            vec![FINE_FINISHED + 1, 0],
        ] {
            store.put(&key, &one);
        }
        store.commit();
        assert_eq!(fine_words(&store, FineForm::Raw), Ok(vec![7, 0x9a57]));
        assert_eq!(
            fine_words(&store, FineForm::Finished),
            Ok(vec![7, u64::MAX])
        );
        assert_eq!(fine_words(&store, FineForm::Far), Ok(vec![7]));
        assert_eq!(fine_word_range(FineForm::Far, 7).0[0], super::FINE_FAR);
        assert_eq!(
            fine_word_range(FineForm::Plants, 7).0[0],
            super::FINE_PLANTS
        );
        assert_eq!(
            fine_word_range(FineForm::FarWords, 7).0[0],
            super::FINE_FAR_WORDS
        );
        let (from, to) = fine_word_range(FineForm::Raw, 7);
        assert_eq!(store.range(&from, &to, 10).len(), 2);
        assert_eq!(
            fine_word_range(FineForm::Finished, u64::MAX).1,
            vec![FINE_FINISHED + 1]
        );
        store.put(&[FINE_RAW, 1, 2], &one);
        store.commit();
        assert!(
            fine_words(&store, FineForm::Raw)
                .expect_err("a short key is refused")
                .contains("holds no input word")
        );
    }
}
