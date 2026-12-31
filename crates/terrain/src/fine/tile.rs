//! ★ THE FINE TILE'S FORMS (B2; rulings B83 item 4 and B85): what the planet's shard keeps and what it ships.
//!
//! **The raw tile** is the solve's raster ([`super::l1::L1Tile`]): the tile and half its buffer, placed on the level's
//! global cells as a [`Field`] by [`raw_field`]. The shard keeps it, because a neighbour solved later finishes against it.
//!
//! **The finished tile** ([`finish`]) is the tile's own square after its cuts (B85: from its nine raw rasters by the corner
//! rule) and its five mean levels (B83 item 2: rungs 8–12) — the levels a host's [`super::read::FineBook`] holds.
//!
//! **The bytes** ([`encode_levels`], [`decode_levels`]): a form byte, the level count, the tile's side in rung-7 cells
//! as a shift, then each level's length (four bytes, little end first) and its adaptive Rice code ([`super::coder`]).
//! One form for the store and the wire, decoded alone — a client needs no body to read it — the same integers on every
//! host.
//!
//! **Example.** The belt tile (3, 23, 69) of the home planet: its raw raster kept as 640 × 640 heights; once its eight
//! neighbours are solved, its finished square of 512 × 512 and the 256² … 16² means, about 420 KB in all, stored and
//! shipped as one record.

use super::coder;
use super::finish::finished_square;
use super::l1::TileKey;
use super::level::{FineLevel, LevelGeom};
use super::points::chart_cell;
use super::read::FineBook;
use super::runon::{self, CLASSES};
use super::stitch::{Field, MISSING, mean_levels};
use std::collections::BTreeMap;
use vd_seed::bend::Face;

/// The finished record's form; a change of the form is a new number.
pub const TILE_FORM: u8 = 1;
/// ★ THE LEVELS' RECORD'S FORM (ruling B86 item 3, far copies first): some of a finished tile's levels, from a finer one
/// to the coarsest — what one ship to one session carries.
pub const RANGE_FORM: u8 = 2;
/// The raw record's form.
pub const RAW_FORM: u8 = 1;
/// ★ THE FINE GENERATOR'S VERSION (B2; the way-in design §4.2 and §4.6): every change to what a fine tile holds for the
/// same artifact — the points, the graph, the law, the rounds, the raster, the cut, the means, a record's form — is a
/// new number, so a store never serves a tile an older generator made. 2 (ruling B92, 2026-10-13): the 128 m level's
/// rounds on a drainage network built once. 3 (B92 amended, the same day): the drainage built again after every second
/// round (`l1::fine_rounds`; built once, it made walls and spires). 4 (slice W2, rulings B105, B114): every standing
/// water's points under its level are outlets, each node's base level its own water, the rivers carved, the water map in
/// the records ([`WATER_TILE_FORM`]). 5 (slice W1 item 4, ruling B94 item 1): an 8 km river leaves a tile at its bed,
/// under the lower row by the channel law's depth (`l1::exits_at_bed`). 6 (ruling B115, form (a′)): a lake stands at its
/// 128 m spill — each tile solved with the fine level of every lake in its domain (`l1::solve_l1_levels`), every river exit
/// an outlet at any height, a dry end's lowest point, the rise's floor. 7 (the same ruling): a lowered lake's dry floor
/// drains into its lake (its base level the lake's fine level), never a dry end's playa. 8 (ruling B116 part 1): the
/// coarse copies' heights by the majority class (`class_mean_levels`). 9 (the lake floor design's bench, not yet ruled
/// into the game): only a dry hollow's pit keeps a dry end's playa; its other nodes drain to it (`l1::Waters::dry_pit`).
/// 10 (ruling B115, the lakes together; the owner's window, a 595 m wall of water): a lake's rounds name the other lakes of
/// each tile's domain at their settled levels, and a final solve whose raster shows a lake passing under its level reopens
/// it (the planet's shard, `vd_bins::fine_source`), so no final raster holds a lake over its pass. 11 (ruling B118): THE
/// DROWNED BASIN — every lake's basin is land draining along the lake's tree to its deepest node (`l1::drowned_exits`), the
/// water floods that eroded ground at the lake's level. 12 (ruling B122): THE DELTAS — the 128 m tiles solved on the
/// bedrock (`l1::bedrock_view`: each lake record's laid rock taken off its row), the rock laid back as deltas from the rivers'
/// mouths (`l1::delta_fans`), the lakes' levels and the far lake list read on the same view. 13 (the owner at the deltas,
/// 2026-10-20: *"Shores are not believable"*): only a river at least a cell wide builds a delta; the narrower streams' rock is
/// the lake's shoreface, a band along its whole shore (no scallop a gully made). 14 (the same day): each lake's grain read
/// from the water-weighted mean slope of its streams' last links (a river entering at the domain's rim had read a slope of
/// nought, so mud). 15 (the owner: squared shores — sheets of water on the plain): a delta's top and the shoreface band
/// stand at their river's bankfull stage over the lake's level, never a flat at the level itself. 16 (rulings B194, B202):
/// EACH POINT ERODES AS ITS OWN BED — the rock of the generator's bed at its height, of its node's province, its
/// erodibility `(T_shale / T)²` in the rounds and the exact pass (`refine::BedLaw::erodibility_at`). 17 (the world move, ruling
/// B266): each point's rock from the world's rock record by the outcrop rule (S3, `fine::rock`), and the alluvial fill from the
/// record laid back over the bedrock (B256, `vd_bins::lowland_fill::of_world`). 18 (ruling B279): THE ROUNDS' HEIGHTS THE
/// LEAST-HEIGHT STEADY STATE (`l1::least_heights`): no point over any neighbour by more than its slope — the km walls between
/// branches gone. 19 (the rivers' world move, ruling B350): THE CHANNELS BY THE RIVERS' LAWS (the runoff, the seasons' formative
/// discharge, Parker's channel and its bed, the stage and the water's surface; `l1::solve_l1_rivers`) and each tile's RIVER LIST.
/// 20 (ruling B354): THE ROUNDS SETTLE — each point's bed by THE CONTACT RULE on the column the level resolves (`rock::PointColumn::
/// resolved_layers`, `l1::contact_height`: the rock read at each point's last height had no fixed point, every tile at the 180-round
/// bound), and the law's bounds and stage by a bracketed root finder (`hydraulics::rising_root`; D10 the wash load's bound, the first
/// crossing from the fine end). 21 (B354, before it shipped): EACH CHANNEL'S OWN REACH in the carve (`carve::reaches`: a cell reads
/// the channels whose half width in cells and two steps hold its triangle's corners, not every channel within the widest's ring — a
/// 2 km river in a lake's backwater stalled the 16 m solve for hours on 20). 22 (B357–B358, the world solve's speed): THE COARSE
/// START BY THE SETTLE LAW (the fine rounds' own method at the coarse rung, not B80's ten rounds of 60 passes — the fine rounds start
/// nearer, a land tile's rounds 21 → 12 on the mean) and THE RIVERS' FRICTION SLOPE BY ITS OWN FORMS (gravel by Newton on Rickenmann
/// & Recking's one-number form; sand by Engelund & Hansen's plane-bed closed forms, the dunes' root on their own bracket, the least
/// slope where the dunes' dip gives three) — a land tile 1.5× faster.
pub const FINE_VERSION: u32 = 22;

/// ★ THE 16 m LEVEL'S OWN VERSION (ruling B95): every change to what a 16 m tile holds for the same 128 m ground is a
/// new number; it folds into the 16 m level's input word only ([`input_word_of`]), so a 128 m tile stays valid across it.
/// 2 (ruling B97, 2026-10-14): the 16 m law is the 128 m level's own law under tan 35° (the creep, the shared water and
/// the pinned channels made walls and needles on steep ground). 3 (slice W2): the 16 m channels carved in the law's raster
/// and the 16 m water map from the 128 m water. 4 (ruling B115): the 16 m water spreads only inside the 128 m water's
/// reach (`water::raster_water_within`). 5 (2026-10-20, the owner at the deltas: walls of water and specks on the delta
/// plains): a dry 128 m place's finer ground is held at the level of the water beside it (rulings W6 and W16). 6 (the same
/// day, the held blocks' right-angle steps): the hold reads the 128 m drawn ground at each cell, not its sample's wet share.
/// 7 (the owner: sheets of water on the plain): a held cell takes that coarser ground, never the level itself. 8 (rulings
/// B194, B202): each 16 m point erodes as its own bed, as the 128 m level's (`refine::steady`'s beds, its faces buried at
/// the threshold). 9 (ruling B206): A HARD BED STANDS AT ITS OWN HOLD — over a softer bed, in a flat-lying stack, at Perne's
/// slope under the rock mass's critical slope at its thickness (`refine::BedLaw::hold`); the drainage carves its escarpments.
/// 10 (rulings B207–B211): THE ROCK LAW — each link held at its rock family's failure-cycle slope `(3β_c + φ)/4` for its
/// hillslope (Culmann on the family's Earth envelope) and every point under the family's envelope between any two points
/// (HyLands' certain-failure boundary, `refine::rock_envelope`, once on the settled ground): crags in strong rock, weak rock
/// gentle. 11 (the world move, ruling B266): each 16 m point's rock from the world's rock record (S3). 12 (ruling B276): THE
/// CREEP BELOW THE CHANNEL HEAD and THE ERODIBILITY COUNTED ONCE (B253's bench adopted, `refine::HILLSLOPE_GAME`): each point
/// the gentler of the river law's slope and Roering's steady creep slope for its node's rate — the knife-edge crests rounded.
/// 13 (the rivers' world move, ruling B350): THE CHANNELS BY THE RIVERS' LAWS with the backwater hold (`l2::solve_l2_rivers`) and
/// each tile's RIVER LIST (the channel kernel's line).
pub const L2_VERSION: u32 = 13;

/// ★ THE INPUT WORD of a stored tile of `level`: the 128 m level's is [`input_word`]; the 16 m level folds its own
/// version and number in after it (a 16 m tile reads the finished 128 m ground, so it changes with it).
#[must_use]
pub fn input_word_of(level: FineLevel, artifact_digest: [u64; 2]) -> u64 {
    use vd_seed::digest::fnv1a_u64;
    match level {
        FineLevel::L1 => input_word(artifact_digest),
        FineLevel::L2 => fnv1a_u64(
            input_word(artifact_digest),
            (u64::from(level.id()) << 32) | u64::from(L2_VERSION),
        ),
    }
}

/// ★ THE INPUT WORD a stored fine tile is keyed by: the artifact's digest and [`FINE_VERSION`] folded — the same body
/// and the same artifact give the same word on every host, and a world change (a new artifact) or a fine change gives
/// another.
#[must_use]
pub fn input_word(artifact_digest: [u64; 2]) -> u64 {
    use vd_seed::digest::{FNV_OFFSET, fnv1a_u64};
    fnv1a_u64(
        fnv1a_u64(
            fnv1a_u64(FNV_OFFSET, artifact_digest[0]),
            artifact_digest[1],
        ),
        u64::from(FINE_VERSION),
    )
}

/// ★ THE RAW RECORD (what the shard keeps of a solve, for a neighbour finished later): the form, the node's cells as a
/// shift, and the raster's adaptive Rice code. A cell no face holds (the cube corner's diagonal region) is coded as the
/// cell before it and restored from the chart on reading — the coder carries no missing word. `None` where the raster
/// cannot be coded.
#[must_use]
pub fn encode_raw(field: &Field, shift: u32) -> Option<Vec<u8>> {
    let mut last = 0i32;
    let filled: Vec<i32> = field
        .v
        .iter()
        .map(|&q| {
            if q != MISSING {
                last = q;
            }
            last
        })
        .collect();
    let mut out = vec![RAW_FORM, shift as u8];
    out.extend(coder::encode(&filled, field.w, field.h)?);
    Some(out)
}

/// The raw field of tile `key` of the level `geom` back from its record. `None` where the form is not this one's or the
/// bytes end early.
#[must_use]
pub fn decode_raw(bytes: &[u8], key: TileKey, geom: LevelGeom) -> Option<Field> {
    let (&form, rest) = bytes.split_first()?;
    let (&shift, code) = rest.split_first()?;
    if (form != RAW_FORM) | (shift > 16) {
        return None;
    }
    if u32::from(shift) != geom.shift {
        return None;
    }
    let side = (geom.side() + 2 * geom.margin) as usize;
    let mut v = coder::decode(code, side, side)?;
    let (i0, j0) = (
        (i64::from(key.tx) * geom.side() - geom.margin) as i32,
        (i64::from(key.ty) * geom.side() - geom.margin) as i32,
    );
    for (b, row) in v.chunks_mut(side).enumerate() {
        for (a, q) in row.iter_mut().enumerate() {
            if chart_cell(key.face, i0 + a as i32, j0 + b as i32, geom.n).is_none() {
                *q = MISSING;
            }
        }
    }
    Some(Field {
        gx0: i64::from(i0),
        gy0: i64::from(j0),
        w: side,
        h: side,
        v,
    })
}

/// A raw solve's raster (`side × side` heights, the tile and its margin beyond each edge) as a field on the level's
/// global cells.
#[must_use]
pub fn raw_field(key: TileKey, geom: LevelGeom, side: usize, quarters: Vec<i32>) -> Field {
    Field {
        gx0: i64::from(key.tx) * geom.side() - geom.margin,
        gy0: i64::from(key.ty) * geom.side() - geom.margin,
        w: side,
        h: side,
        v: quarters,
    }
}

/// ★ THE FINISHED TILE in slot 4 of `block` from its nine raw fields (row by row, NW … SE; each its tile's key and raw
/// field in its own face's chart; `None` past a cube corner), at the level `geom`: the square and its mean levels, level
/// `k` at index `k` ([`super::finish::finished_square`]: any tile of the cube, a face's edge and a cube corner too). The
/// cut's band is the margin less the blend, so no blend reads past a raw field. `None` where a cut cannot be joined or a
/// level not made.
#[must_use]
pub fn finish(block: [Option<(TileKey, &Field)>; 9], geom: LevelGeom) -> Option<Vec<Vec<i32>>> {
    let square = finished_square(block, geom)?;
    let means = mean_levels(
        &square,
        square.gx0,
        square.gy0,
        square.w,
        geom.level.mean_levels(),
    )?;
    let mut levels = Vec::with_capacity(means.len() + 1);
    levels.push(square.v);
    levels.extend(means);
    Some(levels)
}

/// The levels of a tile `2^ts` cells wide as one record: the form, the count, the side's shift, then each level's
/// length and code. `None` where a level cannot be coded (a step past the coder's plain word) or does not have the size
/// its side gives it.
#[must_use]
pub fn encode_levels(levels: &[Vec<i32>], ts: u32) -> Option<Vec<u8>> {
    let side = 1usize << ts;
    let mut out = vec![TILE_FORM, levels.len() as u8, ts as u8];
    for (k, level) in levels.iter().enumerate() {
        let s = side >> k;
        if level.len() != s * s {
            return None;
        }
        let code = coder::encode(level, s, s)?;
        out.extend_from_slice(&(code.len() as u32).to_le_bytes());
        out.extend_from_slice(&code);
    }
    Some(out)
}

/// The tile's side shift and its levels back from a record of `level`. `None` where the form or the count is not this
/// one's, the side cannot carry the levels, or the bytes end early.
#[must_use]
pub fn decode_levels(bytes: &[u8], level: FineLevel) -> Option<(u32, Vec<Vec<i32>>)> {
    let (&form, rest) = bytes.split_first()?;
    let (&count, rest) = rest.split_first()?;
    let (&ts, rest) = rest.split_first()?;
    let means = level.mean_levels();
    if (form != TILE_FORM) | (u32::from(count) != means + 1) | (u32::from(ts) < means) | (ts > 16) {
        return None;
    }
    Some((
        u32::from(ts),
        decode_codes(rest, 1usize << ts, 0, usize::from(count))?,
    ))
}

/// The levels `lo .. lo + count` of a tile `side` cells wide, each a length and a code, from `rest`.
fn decode_codes(mut rest: &[u8], side: usize, lo: usize, count: usize) -> Option<Vec<Vec<i32>>> {
    let mut levels = Vec::with_capacity(count);
    for k in lo..lo + count {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        let code = tail.get(..len)?;
        let s = side >> k;
        levels.push(coder::decode(code, s, s)?);
        rest = &tail[len..];
    }
    Some(levels)
}

/// ★ THE LEVELS `lo ..` THE COARSEST OF A FINISHED RECORD, as one record of [`RANGE_FORM`] (ruling B86 item 3): the form,
/// the first level, the count, the side's shift, then each level's length and code cut from the finished record as they
/// stand — nothing coded again. `None` where `record` is no finished record or `lo` is past its coarsest level.
///
/// **Example.** A tile 600 km from a pilot on the home belt is read only at rungs 10–12: the shard ships its levels 3–5,
/// about 6 KB, where the whole record is about 420 KB.
#[must_use]
pub fn range_record(record: &[u8], lo: u32, hi: u32) -> Option<Vec<u8>> {
    let (&form, rest) = record.split_first()?;
    let (&count, rest) = rest.split_first()?;
    let (&ts, mut rest) = rest.split_first()?;
    if (form != TILE_FORM) | (lo >= hi) | (hi > u32::from(count)) {
        return None;
    }
    let mut out = vec![RANGE_FORM, lo as u8, (hi - lo) as u8, ts];
    for k in 0..hi {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let n = u32::from_le_bytes(*len) as usize;
        let code = tail.get(..n)?;
        if k >= lo {
            out.extend_from_slice(len);
            out.extend_from_slice(code);
        }
        rest = &tail[n..];
    }
    Some(out)
}

/// ★ A LEVELS' RECORD'S LABEL — its first level and its count — read off its first bytes alone (a host that relays a
/// record undecoded, the gateway, keys its cache by it). `None` where the bytes are no levels' record.
#[must_use]
pub fn range_label(bytes: &[u8]) -> Option<(u8, u8)> {
    match bytes {
        [form, lo, count, ..]
            if matches!(
                *form,
                RANGE_FORM
                    | WATER_RANGE_FORM
                    | RIVER_RANGE_FORM
                    | RUNON_RANGE_FORM
                    | WORDS_RANGE_FORM
            ) =>
        {
            Some((*lo, *count))
        }
        _ => None,
    }
}

/// A levels' record of `level` back: the side's shift, the first level, and the levels from it. `None` where the form is
/// not this one's, the levels pass the coarsest, the side cannot carry them, or the bytes end early.
#[must_use]
pub fn decode_range(bytes: &[u8], level: FineLevel) -> Option<(u32, u32, Vec<Vec<i32>>)> {
    let [form, lo, count, ts, rest @ ..] = bytes else {
        return None;
    };
    let (lo, count, ts) = (u32::from(*lo), u32::from(*count), u32::from(*ts));
    if (*form != RANGE_FORM)
        | (count == 0)
        | (lo + count > level.mean_levels() + 1)
        | !(level.mean_levels()..=16).contains(&ts)
    {
        return None;
    }
    Some((
        ts,
        lo,
        decode_codes(rest, 1usize << ts, lo as usize, count as usize)?,
    ))
}

/// ★ THE WATER RECORDS' FORMS (slice W2; the one-volume revision §3.4 and §3.6; ruling B105 Q2): a finished record of
/// [`WATER_TILE_FORM`] carries each level as THREE planes — the heights, the water's level (quarter metres over the sea)
/// and the wet share (0 ..= [`WET_FULL`]) — a levels' record of [`WATER_RANGE_FORM`] some of them, and a raw record of
/// [`WATER_RAW_FORM`] its raster's three. A level holds meaning only where the share is full; the coder carries no
/// missing word, so a dry cell's level is coded as the level before it.
pub const WATER_TILE_FORM: u8 = 3;
pub const WATER_RANGE_FORM: u8 = 4;
pub const WATER_RAW_FORM: u8 = 2;
/// ★ THE RECORDS WITH THE RIVER LIST (rulings B338 Q3, B342; [`super::river_list`]): a finished record of [`RIVER_TILE_FORM`] is a
/// [`WATER_TILE_FORM`] record with the tile's list after its last level (four bytes of length, then the list); a levels' record of
/// [`RIVER_RANGE_FORM`] a [`WATER_RANGE_FORM`] one cut from it, the list after its levels only when they start at level 0 (the list
/// belongs to the finest level: the far copies never carry it); a raw record of [`RIVER_RAW_FORM`] a [`WATER_RAW_FORM`] one with its
/// solve's own list. A solve without a list keeps the older forms, byte for byte.
pub const RIVER_TILE_FORM: u8 = 5;
pub const RIVER_RANGE_FORM: u8 = 6;
pub const RIVER_RAW_FORM: u8 = 3;
/// ★ THE RECORDS WITH THE RUN-ON FOLD (ruling B377, `docs/investigation/2026-12-09/runon_fold_design.md` §4; SL6 owner-approved:
/// *"Server folds the run-on"*): a finished record of [`RUNON_TILE_FORM`] is a [`WATER_TILE_FORM`] record whose levels from
/// [`RUNON_FOLD_LO`] each carry, after their three water planes, the run-on fold's [`CLASSES`] planes — class `b`'s count of the
/// level-0 cells under each cell, row by row ([`super::runon::fold_levels`]; a level-`k` cell's eight counts sum to `4^k`) — and
/// whose LIST SLOT always follows its last level (four bytes of length, nought where the tile has no river list, then the list); a
/// levels' record of [`RUNON_RANGE_FORM`] is cut from it as [`RIVER_RANGE_FORM`] from [`RIVER_TILE_FORM`]: each level with its fold
/// planes, the list slot after its levels only when they start at level 0. The 128 m level's records alone carry them; a 16 m
/// record keeps the older forms.
pub const RUNON_TILE_FORM: u8 = 7;
pub const RUNON_RANGE_FORM: u8 = 8;
/// ★ THE FIRST LEVEL A RUN-ON RECORD FOLDS (ruling B377 §2): levels 2 up — cells of 4² to 32² level-0 cells, 512 m to 4 km on the
/// home planet; levels 0–1 read the run-on of their own ground.
pub const RUNON_FOLD_LO: u32 = 2;
/// ★ THE LEVELS' RECORD WITH THE FAR WORDS (ruling B399, SL6: "Yes, replace run-on (Recommended)"): a [`RUNON_RANGE_FORM`]
/// record whose levels from [`RUNON_FOLD_LO`] each carry, after their three water planes, ONE length-prefixed block — the tile's far
/// words at that level ([`crate::plants::far_words::encode_level`], over the level's land) — in place of the run-on fold's eight
/// class planes, and whose list slot follows its levels when they start at level 0. The planet's shard makes it at the send
/// ([`with_far_words`]) from the stored record and the tile's stored words; nothing stores this form but a client's disk.
pub const WORDS_RANGE_FORM: u8 = 9;

/// Whether a record's form carries the run-on fold.
fn folds(form: u8) -> bool {
    (form == RUNON_TILE_FORM) | (form == RUNON_RANGE_FORM)
}

/// The length-prefixed codes level `k` of a record of `form` carries: its three water planes, and from [`RUNON_FOLD_LO`] in the
/// run-on forms the fold's [`CLASSES`], in [`WORDS_RANGE_FORM`] the far words' one block.
fn codes_at(form: u8, k: u32) -> usize {
    let far = k >= RUNON_FOLD_LO;
    3 + CLASSES * usize::from(folds(form) & far) + usize::from((form == WORDS_RANGE_FORM) & far)
}

/// The codes of a record of `form`'s levels `lo .. hi`.
fn codes_of(form: u8, lo: u32, hi: u32) -> usize {
    (lo..hi).map(|k| codes_at(form, k)).sum()
}

/// ★ A RECORD'S RUN-ON FOLD (ruling B377): level `k`'s cells' counts by run-on class at `[k − lo]` beside the record's levels from
/// `lo`, `None` at a level without (under [`RUNON_FOLD_LO`], or a record of a form without the fold).
pub type RunonFold = Vec<Option<Vec<[u32; CLASSES]>>>;

/// ★ WHETHER A 128 m RECORD OWES THE RUN-ON FOLD (ruling B377 §4: the advance solves such a tile again, its heights byte for byte;
/// the client's disk asks the wire for it again): a finished record of an older form, or a levels' record of an older form
/// holding a level from [`RUNON_FOLD_LO`]. A record of the run-on forms, a levels' record of the finer levels alone, and bytes
/// that are no finished or levels' record owe none. The caller asks it of the 128 m level's records only.
#[must_use]
pub fn owes_runon_fold(bytes: &[u8]) -> bool {
    match bytes {
        [WATER_TILE_FORM | RIVER_TILE_FORM, ..] => true,
        [WATER_RANGE_FORM | RIVER_RANGE_FORM, lo, count, ..] => {
            u32::from(*lo) + u32::from(*count) > RUNON_FOLD_LO
        }
        _ => false,
    }
}

/// ★ WHETHER A LEVELS' RECORD CARRIES THE RUN-ON FOLD (ruling B377 §4: a client holding a level without its fold takes the fold
/// from a record that carries it): a [`RUNON_RANGE_FORM`] record holding a level from [`RUNON_FOLD_LO`].
#[must_use]
pub fn carries_runon_fold(bytes: &[u8]) -> bool {
    match bytes {
        [RUNON_RANGE_FORM, lo, count, ..] => u32::from(*lo) + u32::from(*count) > RUNON_FOLD_LO,
        _ => false,
    }
}
/// ★ WHETHER A LEVELS' RECORD CARRIES THE FAR WORDS (ruling B399: a client's disk keeps it in place of an older one): a
/// [`WORDS_RANGE_FORM`] record holding a level from [`RUNON_FOLD_LO`].
#[must_use]
pub fn carries_far_words(bytes: &[u8]) -> bool {
    match bytes {
        [WORDS_RANGE_FORM, lo, count, ..] => u32::from(*lo) + u32::from(*count) > RUNON_FOLD_LO,
        _ => false,
    }
}

/// ★ WHETHER A CLIENT'S KEPT 128 m RECORD OWES THE FAR WORDS (ruling B399, as B377 §4 for the run-on fold: the disk forgets it and
/// the wire is asked again): a levels' record of an older form holding a level from [`RUNON_FOLD_LO`]. The words' own form, the
/// finer levels alone and bytes that are no levels' record owe none. The caller asks it of the 128 m level's records only.
#[must_use]
pub fn owes_far_words(bytes: &[u8]) -> bool {
    match bytes {
        [
            WATER_RANGE_FORM | RIVER_RANGE_FORM | RUNON_RANGE_FORM,
            lo,
            count,
            ..,
        ] => u32::from(*lo) + u32::from(*count) > RUNON_FOLD_LO,
        _ => false,
    }
}

/// A cell wholly under water (a standing water or a carved river); a smaller share is a narrower river's tint.
pub const WET_FULL: i32 = 255;

/// The water's planes of a raster from its water map and its narrower rivers' shares: the level where a water holds the
/// cell ([`MISSING`] elsewhere) and the share — full there, the narrower rivers' share elsewhere.
#[must_use]
pub fn water_planes(water: &[i32], river_share: &[u8]) -> (Vec<i32>, Vec<i32>) {
    let wet = water
        .iter()
        .zip(river_share)
        .map(|(&w, &s)| if w == MISSING { i32::from(s) } else { WET_FULL })
        .collect();
    (water.to_vec(), wet)
}

/// A plane with each missing value taken from the one before it (the coder's form; the share says what is dry).
fn filled(v: &[i32]) -> Vec<i32> {
    let mut last = 0i32;
    v.iter()
        .map(|&q| {
            if q != MISSING {
                last = q;
            }
            last
        })
        .collect()
}

/// Codes after each other, each with its length (four bytes, little end first).
fn push_code(out: &mut Vec<u8>, plane: &[i32], w: usize, h: usize) -> Option<()> {
    let code = coder::encode(plane, w, h)?;
    out.extend_from_slice(&(code.len() as u32).to_le_bytes());
    out.extend_from_slice(&code);
    Some(())
}

/// One length-prefixed code of a `w × h` plane off the front of `rest`.
fn pop_code(rest: &mut &[u8], w: usize, h: usize) -> Option<Vec<i32>> {
    let (len, tail) = rest.split_first_chunk::<4>()?;
    let len = u32::from_le_bytes(*len) as usize;
    let code = tail.get(..len)?;
    *rest = &tail[len..];
    coder::decode(code, w, h)
}

/// The level plane where the share is full, [`MISSING`] elsewhere.
fn level_where_full(level: &mut [i32], wet: &[i32]) {
    for (l, &s) in level.iter_mut().zip(wet) {
        if s != WET_FULL {
            *l = MISSING;
        }
    }
}

/// ★ A COARSE COPY'S LEVEL WHERE ITS MAJORITY IS WATER ([`class_mean_levels`]' own rule: half its cells or more wet, a tie
/// wet): the level plane where twice the share reaches full, [`MISSING`] elsewhere. MEASURED before (2026-11-16, the lake's
/// striped walls at m1032; `planet_stand l2-levels` on the stored 16 m tiles): a rung-6 cell on a lake's shore with half its
/// cells wet stood at its wet class's floor (−48 m) while its level was dropped for a share short of full, so it drew as a
/// dry pit tens of metres under the water its rung-5 children drew (0 m) beside their rim (+16 m) — 42 such cells in one
/// tile, the walls between them and the lake.
fn level_where_half(level: &mut [i32], wet: &[i32]) {
    for (l, &s) in level.iter_mut().zip(wet) {
        if 2 * s < WET_FULL {
            *l = MISSING;
        }
    }
}

/// ★ THE RAW RECORD WITH ITS WATER: [`encode_raw`]'s heights and the raster's water level and share, each a
/// length-prefixed code. `None` where a plane cannot be coded.
#[must_use]
pub fn encode_raw_water(field: &Field, level: &[i32], wet: &[i32], shift: u32) -> Option<Vec<u8>> {
    let mut out = vec![WATER_RAW_FORM, shift as u8];
    push_code(&mut out, &filled(&field.v), field.w, field.h)?;
    push_code(&mut out, &filled(level), field.w, field.h)?;
    push_code(&mut out, wet, field.w, field.h)?;
    Some(out)
}

/// ★ A RAW RECORD WITH ITS SOLVE'S RIVER LIST ([`RIVER_RAW_FORM`]): [`encode_raw_water`]'s planes, then the list's length and bytes;
/// an empty list keeps [`WATER_RAW_FORM`] (the record [`encode_raw_water`] writes, byte for byte).
#[must_use]
pub fn encode_raw_rivers(
    field: &Field,
    level: &[i32],
    wet: &[i32],
    shift: u32,
    links: &[super::river_list::ListLink],
) -> Option<Vec<u8>> {
    let mut out = encode_raw_water(field, level, wet, shift)?;
    if !links.is_empty() {
        out[0] = RIVER_RAW_FORM;
        push_list(&mut out, links)?;
    }
    Some(out)
}

/// The list's length (four bytes, little end first) and bytes after a record's planes.
fn push_list(out: &mut Vec<u8>, links: &[super::river_list::ListLink]) -> Option<()> {
    let list = super::river_list::encode(links)?;
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    out.extend_from_slice(&list);
    Some(())
}

/// ★ THE RUN-ON FORM'S LIST SLOT (ruling B377): the list as [`push_list`] writes it, or a length of nought for a tile with none.
fn push_list_slot(out: &mut Vec<u8>, links: &[super::river_list::ListLink]) -> Option<()> {
    if links.is_empty() {
        out.extend_from_slice(&0u32.to_le_bytes());
        return Some(());
    }
    push_list(out, links)
}

/// Past `count` length-prefixed codes at the front of `rest` (each code's bytes skipped, not decoded).
fn skip_codes(mut rest: &[u8], count: usize) -> Option<&[u8]> {
    for _ in 0..count {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        rest = tail.get(u32::from_le_bytes(*len) as usize..)?;
    }
    Some(rest)
}

/// The list after a record's planes ([`push_list`]; a length of nought, the run-on form's empty slot, no list).
fn pop_list(rest: &[u8]) -> Option<Vec<super::river_list::ListLink>> {
    let (len, tail) = rest.split_first_chunk::<4>()?;
    match u32::from_le_bytes(*len) as usize {
        0 => Some(Vec::new()),
        n => super::river_list::decode(tail.get(..n)?),
    }
}

/// ★ A FINISHED OR LEVELS' RECORD'S RIVER LIST: a finished record's ([`RIVER_TILE_FORM`], [`RUNON_TILE_FORM`]) or a levels'
/// record's that starts at level 0 ([`RIVER_RANGE_FORM`], [`RUNON_RANGE_FORM`]); an empty list for the older forms, a range past
/// level 0 and a run-on record's empty slot; `None` where the bytes end early or the list does not decode. (A raw record's forms are numbered apart: [`decode_raw_river_list`].)
#[must_use]
pub fn decode_river_list(bytes: &[u8]) -> Option<Vec<super::river_list::ListLink>> {
    match bytes {
        [
            form @ (RIVER_TILE_FORM | RUNON_TILE_FORM),
            count,
            _,
            rest @ ..,
        ]
        | [
            form @ (RIVER_RANGE_FORM | RUNON_RANGE_FORM | WORDS_RANGE_FORM),
            0,
            count,
            _,
            rest @ ..,
        ] => pop_list(skip_codes(rest, codes_of(*form, 0, u32::from(*count)))?),
        _ => Some(Vec::new()),
    }
}

/// ★ A RAW RECORD'S RIVER LIST ([`RIVER_RAW_FORM`]; an empty list for [`WATER_RAW_FORM`]); `None` where the bytes end early or the
/// list does not decode.
#[must_use]
pub fn decode_raw_river_list(bytes: &[u8]) -> Option<Vec<super::river_list::ListLink>> {
    match bytes {
        [RIVER_RAW_FORM, _, rest @ ..] => pop_list(skip_codes(rest, 3)?),
        _ => Some(Vec::new()),
    }
}

/// A raw record with its water back: the heights (a cell no face holds missing), the level (missing where the share is
/// not full) and the share, each a field on the level's global cells. `None` as [`decode_raw`].
#[must_use]
pub fn decode_raw_water(bytes: &[u8], key: TileKey, geom: LevelGeom) -> Option<[Field; 3]> {
    let [form, shift, rest @ ..] = bytes else {
        return None;
    };
    let mut rest = rest;
    if !matches!(*form, WATER_RAW_FORM | RIVER_RAW_FORM) | (u32::from(*shift) != geom.shift) {
        return None;
    }
    let side = (geom.side() + 2 * geom.margin) as usize;
    let mut heights = pop_code(&mut rest, side, side)?;
    let mut level = pop_code(&mut rest, side, side)?;
    let wet = pop_code(&mut rest, side, side)?;
    let (i0, j0) = (
        (i64::from(key.tx) * geom.side() - geom.margin) as i32,
        (i64::from(key.ty) * geom.side() - geom.margin) as i32,
    );
    for (b, row) in heights.chunks_mut(side).enumerate() {
        for (a, q) in row.iter_mut().enumerate() {
            if chart_cell(key.face, i0 + a as i32, j0 + b as i32, geom.n).is_none() {
                *q = MISSING;
            }
        }
    }
    level_where_full(&mut level, &wet);
    let field = |v: Vec<i32>| Field {
        gx0: i64::from(i0),
        gy0: i64::from(j0),
        w: side,
        h: side,
        v,
    };
    Some([field(heights), field(level), field(wet)])
}

/// A finished tile's levels with their water: level `k` at index `k` of each plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaterLevels {
    pub heights: Vec<Vec<i32>>,
    pub level: Vec<Vec<i32>>,
    pub wet: Vec<Vec<i32>>,
}

impl WaterLevels {
    /// The levels from `lo` on: what a far copy holds of a finished tile.
    #[must_use]
    pub fn from_level(&self, lo: u32) -> WaterLevels {
        let cut = |planes: &[Vec<i32>]| planes.iter().skip(lo as usize).cloned().collect();
        WaterLevels {
            heights: cut(&self.heights),
            level: cut(&self.level),
            wet: cut(&self.wet),
        }
    }
}

/// ★ THE WATER'S MEAN LEVELS of a finished square `side` cells wide: level `k` the box of `2^k × 2^k` cells — its share
/// the cells' mean share (rounded half up), its level the highest level among its full cells ([`MISSING`] where none):
/// the far map counts the water the near view shows (§3.6), and a far pixel takes the water that holds its cells.
#[must_use]
pub fn water_mean_levels(
    level: &[i32],
    wet: &[i32],
    side: usize,
    levels: u32,
) -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
    let (mut lv, mut wt) = (Vec::new(), Vec::new());
    for k in 1..=levels {
        let n = side >> k;
        let (mut l, mut w) = (Vec::with_capacity(n * n), Vec::with_capacity(n * n));
        for by in 0..n {
            for bx in 0..n {
                let (mut sum, mut top) = (0i64, MISSING);
                for y in 0..1usize << k {
                    for x in 0..1usize << k {
                        let c = ((by << k) + y) * side + (bx << k) + x;
                        sum += i64::from(wet[c]);
                        if wet[c] == WET_FULL {
                            top = top.max(level[c]);
                        }
                    }
                }
                w.push(((sum + (1i64 << (2 * k - 1))) >> (2 * k)) as i32);
                l.push(top);
            }
        }
        lv.push(l);
        wt.push(w);
    }
    (lv, wt)
}

/// ★ THE COARSE COPIES' HEIGHTS BY THE MAJORITY CLASS (ruling B116 part 1; the one-volume revision §3.6): level `k` the
/// box of `2^k × 2^k` cells of the finished square `side` cells wide — where at least half its cells stand under water
/// (`wet` full, a `level` named), the mean ground of those wet cells (the floor under the water); elsewhere the mean ground
/// of its other cells (the land). So a coarse copy's shore falls where half the finest cells are wet, and the water's depth
/// over the floor stays true for its colour (ruling B109). Rounded half up. `None` where a cell is missing or the side does
/// not halve so often. MEASURED before (2026-10-19, the owner: *"The rung change should be seamless also for the water"*):
/// the plain mean mixed a shore cell's floor and land, so a cell half under water stood over the water and drew dry, and
/// the shore jumped at each rung change.
///
/// **Example.** A 1 km cell on the basin lake's shore holds 40 cells of floor at −2 800 m and 24 of land at −2 300 m: it
/// stands at −2 800 m, under the water at −2 721 m, and draws wet; with 24 of floor and 40 of land it stands at −2 300 m and
/// draws dry.
#[must_use]
pub fn class_mean_levels(
    ground: &[i32],
    level: &[i32],
    wet: &[i32],
    side: usize,
    levels: u32,
) -> Option<Vec<Vec<i32>>> {
    if ((side >> levels) << levels != side) | ground.contains(&MISSING) {
        return None;
    }
    Some(class_means((ground, level, wet), side, levels))
}

/// [`class_mean_levels`]'s levels over a square whose cells may miss: a coarser cell with a missing cell under it is [`MISSING`].
fn class_means(planes: (&[i32], &[i32], &[i32]), side: usize, levels: u32) -> Vec<Vec<i32>> {
    (1..=levels)
        .map(|k| {
            let n = side >> k;
            (0..n)
                .flat_map(|by| (0..n).map(move |bx| class_mean(planes, side, k, (bx, by))))
                .collect()
        })
        .collect()
}

/// One box of `2^k × 2^k` cells of [`class_mean_levels`]: its majority class's mean ground.
#[allow(
    clippy::integer_division,
    reason = "the finish runs on the planet's shard's CPU alone (the client reads the record): an exact integer quotient, \
              one answer on every host"
)]
fn class_mean(
    (ground, level, wet): (&[i32], &[i32], &[i32]),
    side: usize,
    k: u32,
    (bx, by): (usize, usize),
) -> i32 {
    let (mut wet_sum, mut wet_n, mut dry_sum, mut dry_n) = (0i64, 0i64, 0i64, 0i64);
    for y in 0..1usize << k {
        for x in 0..1usize << k {
            let c = ((by << k) + y) * side + (bx << k) + x;
            if ground[c] == MISSING {
                return MISSING;
            }
            if wet[c] == WET_FULL && level[c] != MISSING {
                wet_sum += i64::from(ground[c]);
                wet_n += 1;
            } else {
                dry_sum += i64::from(ground[c]);
                dry_n += 1;
            }
        }
    }
    let (sum, count) = if 2 * wet_n >= wet_n + dry_n {
        (wet_sum, wet_n)
    } else {
        (dry_sum, dry_n)
    };
    (2 * sum + count).div_euclid(2 * count) as i32
}

/// ★ THE FINISHED TILE WITH ITS WATER (slice W2): [`finish`]'s levels, and the water's — each finished cell takes the
/// level and share of the raster its height came from in the cut ([`super::finish::finished_square_planes`]) and stays
/// wet only where the finished ground stands under that level (a blend that lifted the ground over the water dries it);
/// then the water's mean levels ([`water_mean_levels`]). `levels` and `wets` are the nine rasters' water planes beside
/// `block`'s heights. `None` as [`finish`].
#[must_use]
pub fn finish_water(
    block: [Option<(TileKey, &Field)>; 9],
    levels: [Option<&Field>; 9],
    wets: [Option<&Field>; 9],
    geom: LevelGeom,
) -> Option<WaterLevels> {
    let (ground, planes) = super::finish::finished_square_planes(block, &[levels, wets], geom)?;
    let [mut level, mut wet]: [Field; 2] = planes.try_into().ok()?;
    dry_over_level(&ground.v, &mut level.v, &mut wet.v);
    water_levels_of(ground.v, level.v, wet.v, geom)
}

/// ★ A FINISHED TILE WITH THE GROUND ROUND IT (rulings B377 §3 and B399): its levels with their water ([`finish_water`]'s), and the
/// ground, the water's level and its share at the finest cells of its square and of a ring round it — in the ring the NEIGHBOURS'
/// OWN FINISHED GROUND AND WATER ([`super::finish::finished_ring`]: the same cuts drawn past the square).
///
/// **What reads it.** The laws whose window passes a tile's edge, made with the tile: its run-on fold
/// ([`FinishedRound::runon_fold`]) and its far words ([`FinishedRound::book`],
/// [`crate::plants::far_words::words_at_finish`]). The nine raw rasters that finish a tile finish the cells round it too, so both
/// stand on the same ground whatever tiles the planet's shard holds at that moment, and in whatever order it makes them.
pub struct FinishedRound {
    /// The tile and its level's numbers.
    pub key: TileKey,
    pub geom: LevelGeom,
    /// The tile's levels with their water.
    pub levels: WaterLevels,
    /// The ground, the water's level and its share over the square and the ring.
    ground: Field,
    level: Field,
    wet: Field,
}

/// ★ FINISHES A TILE WITH `ring` CELLS ROUND IT ([`FinishedRound`]). `None` as [`finish_water`].
#[must_use]
pub fn finish_round(
    block: [Option<(TileKey, &Field)>; 9],
    levels: [Option<&Field>; 9],
    wets: [Option<&Field>; 9],
    geom: LevelGeom,
    ring: i64,
) -> Option<FinishedRound> {
    let (ground, planes) = super::finish::finished_ring(block, &[levels, wets], geom, ring)?;
    let [mut level, mut wet]: [Field; 2] = planes.try_into().ok()?;
    dry_over_level(&ground.v, &mut level.v, &mut wet.v);
    let (key, side) = (block[4]?.0, geom.side());
    let (x0, y0) = (i64::from(key.tx) * side, i64::from(key.ty) * side);
    let square = |f: &Field| -> Vec<i32> {
        (y0..y0 + side)
            .flat_map(|y| (x0..x0 + side).map(move |x| f.at(x, y)))
            .collect()
    };
    Some(FinishedRound {
        key,
        geom,
        levels: water_levels_of(square(&ground), square(&level), square(&wet), geom)?,
        ground,
        level,
        wet,
    })
}

impl FinishedRound {
    /// ★ THE TILE'S RUN-ON FOLD (ruling B377 §3) over its levels from [`RUNON_FOLD_LO`] to its coarsest: the run-on
    /// ([`runon::runon_cells`]) routed over the tile and [`runon::HALO`] cells round it, nothing past the face's edge — the window
    /// the client's near run-on plane routes over its held tiles' level 0 (`vd_client::ecotone`), so a far copy folds the areas the
    /// near reading reads. Empty where it cannot be made (the record then refuses it).
    #[must_use]
    pub fn runon_fold(&self) -> Vec<Vec<[u32; CLASSES]>> {
        runon::square_fold(
            &self.metres(runon::HALO as i64),
            self.geom.side() as usize,
            runon::HALO,
            RUNON_FOLD_LO as u8,
            self.geom.level.mean_levels() as u8,
        )
        .unwrap_or_default()
    }

    /// The ground for the run-on over the tile and `halo` cells round it: metres over the sea (quarter metres over four), NaN where
    /// no raster or no ring holds the cell, or it lies past the face's edge — as the client's near run-on plane reads its book.
    fn metres(&self, halo: i64) -> Vec<f64> {
        let (side, n) = (self.geom.side(), i64::from(self.geom.n));
        let (x0, y0) = (i64::from(self.key.tx) * side, i64::from(self.key.ty) * side);
        let mut out = Vec::with_capacity(((side + 2 * halo) * (side + 2 * halo)) as usize);
        for y in y0 - halo..y0 + side + halo {
            for x in x0 - halo..x0 + side + halo {
                let q = self.ground.at(x, y);
                let none = (x < 0) | (y < 0) | (x >= n) | (y >= n) | (q == MISSING);
                out.push(if none { f64::NAN } else { f64::from(q) / 4.0 });
            }
        }
        out
    }

    /// ★ THE TILE AND THE GROUND ROUND IT AS A BOOK (ruling B399): the tile whole, and of every tile the ring reaches its cells there,
    /// each in its own face's chart, [`MISSING`] past the ring — a coarser cell where the ring holds every finest cell under it. So a
    /// law reads round the tile as it reads the finished tiles themselves. `None` where the level's numbers make no book.
    #[must_use]
    pub fn book(&self, sea_m: i16) -> Option<FineBook> {
        let mut book = FineBook::of_geom(self.geom, sea_m)?;
        let mut whole = book.insert_water_from(self.key, 0, self.levels.clone());
        let (ts, side) = (self.geom.ts, self.geom.side() as usize);
        let mask = (1i32 << ts) - 1;
        // Each tile of the ring: its ground, water level and share, as far as the ring holds them.
        let mut round: BTreeMap<TileKey, [Vec<i32>; 3]> = BTreeMap::new();
        for wy in 0..self.ground.h {
            for wx in 0..self.ground.w {
                let c = wy * self.ground.w + wx;
                let (x, y) = (self.ground.gx0 + wx as i64, self.ground.gy0 + wy as i64);
                let Some(at) = chart_cell(self.key.face, x as i32, y as i32, self.geom.n) else {
                    continue;
                };
                let key = TileKey {
                    face: Face::ALL[usize::from(at.face)],
                    tx: at.i >> ts,
                    ty: at.j >> ts,
                };
                if key == self.key {
                    continue;
                }
                let planes = round.entry(key).or_insert_with(|| {
                    [MISSING, MISSING, 0].map(|nothing| vec![nothing; side * side])
                });
                let index = (((at.j & mask) << ts) | (at.i & mask)) as usize;
                for (plane, of) in planes
                    .iter_mut()
                    .zip([&self.ground, &self.level, &self.wet])
                {
                    plane[index] = of.v[c];
                }
            }
        }
        for (key, [ground, level, wet]) in round {
            let means = class_means((&ground, &level, &wet), side, self.geom.level.mean_levels());
            whole &=
                book.insert_water_from(key, 0, levels_with(ground, level, wet, means, self.geom));
        }
        whole.then_some(book)
    }
}

/// A finished cell stays wet only where the finished ground stands under its water's level (a blend that lifted the ground over the
/// water dries it); the level plane stands where the share is full.
fn dry_over_level(ground: &[i32], level: &mut [i32], wet: &mut [i32]) {
    for ((&z, &l), w) in ground.iter().zip(level.iter()).zip(wet.iter_mut()) {
        if *w == WET_FULL && !(l != MISSING && z < l) {
            *w = 0;
        }
    }
    level_where_full(level, wet);
}

/// A finished square and its water planes (level, share, as [`dry_over_level`] leaves them) as the tile's levels
/// ([`finish_water`]).
fn water_levels_of(
    ground: Vec<i32>,
    level: Vec<i32>,
    wet: Vec<i32>,
    geom: LevelGeom,
) -> Option<WaterLevels> {
    // ★ The coarse copies stand by the majority class (ruling B116 part 1).
    let means = class_mean_levels(
        &ground,
        &level,
        &wet,
        geom.side() as usize,
        geom.level.mean_levels(),
    )?;
    Some(levels_with(ground, level, wet, means, geom))
}

/// The finest planes and the ground's coarser `means` as a tile's levels, the water's coarser levels beside them
/// ([`water_mean_levels`]).
fn levels_with(
    ground: Vec<i32>,
    level: Vec<i32>,
    wet: Vec<i32>,
    means: Vec<Vec<i32>>,
    geom: LevelGeom,
) -> WaterLevels {
    let (lv, wt) = water_mean_levels(&level, &wet, geom.side() as usize, geom.level.mean_levels());
    let mut out = WaterLevels {
        heights: vec![ground],
        level: vec![level],
        wet: vec![wet],
    };
    out.heights.extend(means);
    out.level.extend(lv);
    out.wet.extend(wt);
    out
}

/// ★ THE FINISHED RECORD WITH ITS WATER, a tile `2^ts` cells wide: the form, the count, the side's shift, then each
/// level's three planes (heights, level, share), each a length and a code. `None` as [`encode_levels`].
#[must_use]
pub fn encode_water_levels(levels: &WaterLevels, ts: u32) -> Option<Vec<u8>> {
    encode_planes(WATER_TILE_FORM, levels, ts, &[])
}

/// A finished record of `form` (the water form or the run-on form): its levels' three planes each, and from [`RUNON_FOLD_LO`]
/// in the run-on form the fold's planes (`fold[k − RUNON_FOLD_LO]`). `None` where a plane has another size than its level, the
/// fold does not hold one plane for each folded level, or a plane cannot be coded.
fn encode_planes(
    form: u8,
    levels: &WaterLevels,
    ts: u32,
    fold: &[Vec<[u32; CLASSES]>],
) -> Option<Vec<u8>> {
    let side = 1usize << ts;
    let count = levels.heights.len();
    let folded = (count as u32).saturating_sub(RUNON_FOLD_LO) as usize * usize::from(folds(form));
    if (levels.level.len() != count) | (levels.wet.len() != count) | (fold.len() != folded) {
        return None;
    }
    let mut out = vec![form, count as u8, ts as u8];
    for k in 0..count {
        let s = side >> k;
        if (levels.heights[k].len() != s * s)
            | (levels.level[k].len() != s * s)
            | (levels.wet[k].len() != s * s)
        {
            return None;
        }
        push_code(&mut out, &levels.heights[k], s, s)?;
        push_code(&mut out, &filled(&levels.level[k]), s, s)?;
        push_code(&mut out, &levels.wet[k], s, s)?;
        if codes_at(form, k as u32) > 3 {
            push_fold(&mut out, &fold[k - RUNON_FOLD_LO as usize], s)?;
        }
    }
    Some(out)
}

/// One level's fold as its [`CLASSES`] planes (class `b`'s counts of the level's `s × s` cells, row by row), each a
/// length-prefixed code. `None` where the plane has another size or a count cannot be coded.
fn push_fold(out: &mut Vec<u8>, plane: &[[u32; CLASSES]], s: usize) -> Option<()> {
    if plane.len() != s * s {
        return None;
    }
    for b in 0..CLASSES {
        let counts: Vec<i32> = plane.iter().map(|c| c[b] as i32).collect();
        push_code(out, &counts, s, s)?;
    }
    Some(())
}

/// One level's fold back from its [`CLASSES`] codes off the front of `rest` (a level `k` of `s × s` cells). `None` where a code
/// does not decode, or a cell's counts are not its `4^k` level-0 cells (a count under nought among them).
fn pop_fold(rest: &mut &[u8], s: usize, k: u32) -> Option<Vec<[u32; CLASSES]>> {
    let mut plane = vec![[0u32; CLASSES]; s * s];
    for b in 0..CLASSES {
        for (cell, &n) in plane.iter_mut().zip(&pop_code(rest, s, s)?) {
            cell[b] = u32::try_from(n).ok()?;
        }
    }
    let whole = 1u64 << (2 * k);
    plane
        .iter()
        .all(|c| c.iter().map(|&n| u64::from(n)).sum::<u64>() == whole)
        .then_some(plane)
}

/// ★ THE FINISHED RECORD WITH ITS RUN-ON FOLD ([`RUNON_TILE_FORM`], ruling B377 §4): [`encode_water_levels`]'s levels, each from
/// [`RUNON_FOLD_LO`] with its fold's planes after its water's (`fold[k − RUNON_FOLD_LO]`, as [`FinishedRound::runon_fold`] makes it), then
/// the list slot (the tile's river list, or none). `None` as [`encode_water_levels`], or where the fold does not hold one plane
/// of its level's size for each level from [`RUNON_FOLD_LO`].
#[must_use]
pub fn encode_water_levels_runon(
    levels: &WaterLevels,
    ts: u32,
    links: &[super::river_list::ListLink],
    fold: &[Vec<[u32; CLASSES]>],
) -> Option<Vec<u8>> {
    let mut out = encode_planes(RUNON_TILE_FORM, levels, ts, fold)?;
    push_list_slot(&mut out, links)?;
    Some(out)
}

/// ★ THE FINISHED RECORD WITH ITS RIVER LIST ([`RIVER_TILE_FORM`]): [`encode_water_levels`]'s record, then the tile's list; an empty
/// list keeps [`WATER_TILE_FORM`] byte for byte.
#[must_use]
pub fn encode_water_levels_rivers(
    levels: &WaterLevels,
    ts: u32,
    links: &[super::river_list::ListLink],
) -> Option<Vec<u8>> {
    let mut out = encode_water_levels(levels, ts)?;
    if !links.is_empty() {
        out[0] = RIVER_TILE_FORM;
        push_list(&mut out, links)?;
    }
    Some(out)
}

/// The levels `lo .. lo + count` of a water record of `form`'s planes from `rest` (a tile `side` cells wide), and their run-on
/// fold where the form carries it — decoded when `fold` asks for it, else passed over unread ([`RunonFold`]'s `None` there).
fn decode_water_codes(
    mut rest: &[u8],
    side: usize,
    (lo, count): (usize, usize),
    form: u8,
    fold: bool,
) -> Option<(WaterLevels, RunonFold)> {
    let mut out = WaterLevels {
        heights: Vec::with_capacity(count),
        level: Vec::with_capacity(count),
        wet: Vec::with_capacity(count),
    };
    let mut runon = Vec::with_capacity(count);
    for k in lo..lo + count {
        let s = side >> k;
        out.heights.push(pop_code(&mut rest, s, s)?);
        let mut level = pop_code(&mut rest, s, s)?;
        let wet = pop_code(&mut rest, s, s)?;
        // The finest level's water holds a cell whole or not at all; a coarse copy's by its majority (B116 part 1).
        if k == 0 {
            level_where_full(&mut level, &wet);
        } else {
            level_where_half(&mut level, &wet);
        }
        out.level.push(level);
        out.wet.push(wet);
        // ★ The level's run-on fold (ruling B377), read or passed over (the far words' block, B399, passed over here).
        let folded = folds(form) & (k as u32 >= RUNON_FOLD_LO);
        runon.push(if folded & fold {
            Some(pop_fold(&mut rest, s, k as u32)?)
        } else {
            rest = skip_codes(rest, codes_at(form, k as u32) - 3)?;
            None
        });
    }
    Some((out, runon))
}

/// A finished record with its water back: the side's shift and the levels. `None` as [`decode_levels`].
#[must_use]
pub fn decode_water_levels(bytes: &[u8], level: FineLevel) -> Option<(u32, WaterLevels)> {
    decode_finished(bytes, level, false).map(|(ts, levels, _)| (ts, levels))
}

/// ★ A FINISHED RECORD WITH ITS WATER AND ITS RUN-ON FOLD BACK (ruling B377): [`decode_water_levels`], and each level's fold
/// ([`RunonFold`]; none for a record of an older form). `None` as [`decode_water_levels`], or where a fold's cell does not count
/// its level's cells.
#[must_use]
pub fn decode_water_levels_runon(
    bytes: &[u8],
    level: FineLevel,
) -> Option<(u32, WaterLevels, RunonFold)> {
    decode_finished(bytes, level, true)
}

/// The head of a finished water record of `level`: its form, its levels' count and its side's shift; and its codes. `None` where the bytes are none.
fn finished_head(bytes: &[u8], level: FineLevel) -> Option<([u8; 3], &[u8])> {
    let [form, count, ts, rest @ ..] = bytes else {
        return None;
    };
    let means = level.mean_levels();
    let is_one = matches!(*form, WATER_TILE_FORM | RIVER_TILE_FORM | RUNON_TILE_FORM)
        & (u32::from(*count) == means + 1)
        & (u32::from(*ts) >= means)
        & (*ts <= 16);
    is_one.then_some(([*form, *count, *ts], rest))
}

/// [`decode_water_levels_runon`], the fold read when `fold` asks for it.
fn decode_finished(
    bytes: &[u8],
    level: FineLevel,
    fold: bool,
) -> Option<(u32, WaterLevels, RunonFold)> {
    let ([form, count, ts], rest) = finished_head(bytes, level)?;
    let (levels, runon) =
        decode_water_codes(rest, 1usize << ts, (0, usize::from(count)), form, fold)?;
    Some((u32::from(ts), levels, runon))
}

/// ★ THE FINEST HEIGHTS OF A FINISHED RECORD ALONE (F8-17a, rule (s); ruling PH83; the step 1 plan's §3.127): the side's shift, and the height of each
/// cell of the level itself. Beside the rivers ([`decode_river_list`]) a body stands on nothing else, so its water, its mean levels and its run-on
/// fold are passed over unread. `None` as [`decode_water_levels`] where the head or these heights do not decode.
#[must_use]
pub fn decode_ground(bytes: &[u8], level: FineLevel) -> Option<(u32, Vec<i32>)> {
    let ([_, _, ts], mut codes) = finished_head(bytes, level)?;
    let side = 1usize << ts;
    let heights = pop_code(&mut codes, side, side)?;
    Some((u32::from(ts), heights))
}

/// ★ THE LEVELS `lo .. hi` OF A FINISHED WATER RECORD as one record of [`WATER_RANGE_FORM`] (ruling B86 item 3, far
/// copies first): the form, the first level, the count, the side's shift, then each level's three length-prefixed codes
/// cut from the record as they stand — a [`RIVER_TILE_FORM`] record's as [`RIVER_RANGE_FORM`], a [`RUNON_TILE_FORM`] record's as
/// [`RUNON_RANGE_FORM`] with each level's fold codes after its water's (ruling B377). `None` as [`range_record`].
#[must_use]
pub fn water_range_record(record: &[u8], lo: u32, hi: u32) -> Option<Vec<u8>> {
    let [form, count, ts, rest @ ..] = record else {
        return None;
    };
    let mut rest = rest;
    // ★ Each finished form's levels' form: the water's, the river list's, the run-on fold's (ruling B377).
    let range_form = match *form {
        WATER_TILE_FORM => WATER_RANGE_FORM,
        RIVER_TILE_FORM => RIVER_RANGE_FORM,
        RUNON_TILE_FORM => RUNON_RANGE_FORM,
        _ => return None,
    };
    let listed = range_form != WATER_RANGE_FORM;
    if (lo >= hi) | (hi > u32::from(*count)) {
        return None;
    }
    let mut out = vec![range_form, lo as u8, (hi - lo) as u8, *ts];
    for k in 0..hi {
        for _ in 0..codes_at(*form, k) {
            let (len, tail) = rest.split_first_chunk::<4>()?;
            let n = u32::from_le_bytes(*len) as usize;
            let code = tail.get(..n)?;
            if k >= lo {
                out.extend_from_slice(len);
                out.extend_from_slice(code);
            }
            rest = &tail[n..];
        }
    }
    // The list rides with level 0 (the far copies never carry it): copied as it stands after the record's last level.
    if listed & (lo == 0) {
        let tail = skip_codes(rest, codes_of(*form, hi, u32::from(*count)))?;
        let (len, list) = tail.split_first_chunk::<4>()?;
        out.extend_from_slice(len);
        out.extend_from_slice(list.get(..u32::from_le_bytes(*len) as usize)?);
    }
    Some(out)
}

/// ★ THE LEVELS `lo .. hi` OF A WATER RANGE RECORD as one record of its own form (B215 step 2: the advance calculation keeps a
/// tile's far copies as one range record and answers each level a view lacks cut from it; ruling B377: a run-on record's levels
/// with their folds): the same bytes [`water_range_record`] cuts from the finished record. `None` where the range record does not hold every
/// level of `lo .. hi`, or is not one.
#[must_use]
pub fn water_range_cut(range: &[u8], lo: u32, hi: u32) -> Option<Vec<u8>> {
    let [form, first, count, ts, rest @ ..] = range else {
        return None;
    };
    let (first, end) = (u32::from(*first), u32::from(*first) + u32::from(*count));
    let rivers = matches!(*form, RIVER_RANGE_FORM | RUNON_RANGE_FORM);
    if !(rivers | (*form == WATER_RANGE_FORM)) | (lo >= hi) | (lo < first) | (hi > end) {
        return None;
    }
    let mut rest = rest;
    let mut out = vec![*form, lo as u8, (hi - lo) as u8, *ts];
    for k in first..hi {
        for _ in 0..codes_at(*form, k) {
            let (len, tail) = rest.split_first_chunk::<4>()?;
            let n = u32::from_le_bytes(*len) as usize;
            let code = tail.get(..n)?;
            if k >= lo {
                out.extend_from_slice(len);
                out.extend_from_slice(code);
            }
            rest = &tail[n..];
        }
    }
    // The list after a range that starts at level 0, kept where the cut starts there too.
    if rivers & (first == 0) & (lo == 0) {
        let tail = skip_codes(rest, codes_of(*form, hi, end))?;
        let (len, list) = tail.split_first_chunk::<4>()?;
        out.extend_from_slice(len);
        out.extend_from_slice(list.get(..u32::from_le_bytes(*len) as usize)?);
    }
    Some(out)
}

/// A levels' water record of `level` back: the side's shift, the first level, and the levels from it. `None` as
/// [`decode_range`].
#[must_use]
pub fn decode_water_range(bytes: &[u8], level: FineLevel) -> Option<(u32, u32, WaterLevels)> {
    decode_levels_range(bytes, level, false).map(|(ts, lo, levels, _)| (ts, lo, levels))
}

/// ★ A LEVELS' WATER RECORD WITH ITS RUN-ON FOLD BACK (ruling B377): [`decode_water_range`], and each level's fold
/// ([`RunonFold`]; none for a record of an older form). `None` as [`decode_water_range`], or where a fold's cell does not count its
/// level's cells.
#[must_use]
pub fn decode_water_range_runon(
    bytes: &[u8],
    level: FineLevel,
) -> Option<(u32, u32, WaterLevels, RunonFold)> {
    decode_levels_range(bytes, level, true)
}

/// [`decode_water_range_runon`], the fold read when `fold` asks for it.
fn decode_levels_range(
    bytes: &[u8],
    level: FineLevel,
    fold: bool,
) -> Option<(u32, u32, WaterLevels, RunonFold)> {
    let [form, lo, count, ts, rest @ ..] = bytes else {
        return None;
    };
    let (lo, count, ts) = (u32::from(*lo), u32::from(*count), u32::from(*ts));
    if !matches!(
        *form,
        WATER_RANGE_FORM | RIVER_RANGE_FORM | RUNON_RANGE_FORM | WORDS_RANGE_FORM
    ) | (count == 0)
        | (lo + count > level.mean_levels() + 1)
        | (ts < level.mean_levels())
        | (ts > 16)
    {
        return None;
    }
    let (levels, runon) = decode_water_codes(
        rest,
        1usize << ts,
        (lo as usize, count as usize),
        *form,
        fold,
    )?;
    Some((ts, lo, levels, runon))
}

/// ★ THE LEVELS' RECORD WITH THE FAR WORDS (ruling B399): a levels' record of the water's, the river list's or the run-on's form
/// as [`WORDS_RANGE_FORM`] — each level its three water codes as they stand, a run-on level's fold passed over, and each level from
/// [`RUNON_FOLD_LO`] its words' block `blocks(k)`; the list slot after the levels when they start at level 0 (as it stands, an empty
/// slot for the water's form). `None` where the record is not one, or a far level has no block.
#[must_use]
pub fn with_far_words(range: &[u8], blocks: &dyn Fn(u32) -> Option<Vec<u8>>) -> Option<Vec<u8>> {
    let [form, lo, count, ts, rest @ ..] = range else {
        return None;
    };
    if !matches!(
        *form,
        WATER_RANGE_FORM | RIVER_RANGE_FORM | RUNON_RANGE_FORM
    ) {
        return None;
    }
    let (lo, end) = (u32::from(*lo), u32::from(*lo) + u32::from(*count));
    let mut rest = rest;
    let mut out = vec![WORDS_RANGE_FORM, lo as u8, *count, *ts];
    for k in lo..end {
        for _ in 0..3 {
            let (len, tail) = rest.split_first_chunk::<4>()?;
            let n = u32::from_le_bytes(*len) as usize;
            out.extend_from_slice(len);
            out.extend_from_slice(tail.get(..n)?);
            rest = &tail[n..];
        }
        rest = skip_codes(rest, codes_at(*form, k) - 3)?;
        if k >= RUNON_FOLD_LO {
            let block = blocks(k)?;
            out.extend_from_slice(&(block.len() as u32).to_le_bytes());
            out.extend_from_slice(&block);
        }
    }
    if lo == 0 {
        if *form == WATER_RANGE_FORM {
            out.extend_from_slice(&0u32.to_le_bytes());
        } else {
            let (len, list) = rest.split_first_chunk::<4>()?;
            out.extend_from_slice(len);
            out.extend_from_slice(list.get(..u32::from_le_bytes(*len) as usize)?);
        }
    }
    Some(out)
}

/// A levels' record's range, its water levels and each level's far words' block ([`decode_water_range_words`]).
pub type WaterRangeWords = (u32, u32, WaterLevels, Vec<Option<Vec<u8>>>);

/// ★ A LEVELS' RECORD'S FAR WORDS' BLOCKS (ruling B399): each level's block at `[k − lo]` (`None` under [`RUNON_FOLD_LO`]) beside
/// the record's water levels, as [`decode_water_range`] reads them. `None` where the record is not of [`WORDS_RANGE_FORM`] or ends
/// early.
#[must_use]
pub fn decode_water_range_words(bytes: &[u8], level: FineLevel) -> Option<WaterRangeWords> {
    let [WORDS_RANGE_FORM, _, count, _, rest @ ..] = bytes else {
        return None;
    };
    let (ts, lo, levels, _) = decode_levels_range(bytes, level, false)?;
    let mut rest = rest;
    let mut blocks = Vec::with_capacity(usize::from(*count));
    for k in lo..lo + u32::from(*count) {
        rest = skip_codes(rest, 3)?;
        blocks.push(if k >= RUNON_FOLD_LO {
            let (len, tail) = rest.split_first_chunk::<4>()?;
            let n = u32::from_le_bytes(*len) as usize;
            let block = tail.get(..n)?.to_vec();
            rest = &tail[n..];
            Some(block)
        } else {
            None
        });
    }
    Some((ts, lo, levels, blocks))
}

#[cfg(test)]
mod tests {
    //! A test may divide (ruling F7's rule is about the shipped path): a fixture places its cells with a quotient and a
    //! remainder.
    #![allow(
        clippy::integer_division,
        clippy::modulo_arithmetic,
        reason = "a fixture's placing; never a kernel's path"
    )]
    use super::*;
    use vd_seed::bend::Face;

    const L1: FineLevel = FineLevel::L1;

    /// ★ THE MAJORITY CLASS (ruling B116 part 1): a 2 × 2 box three-quarters wet stands at its wet cells' mean floor, one
    /// a quarter wet at its dry cells' mean ground, one half wet at its wet cells' (a tie goes to the water); negative
    /// heights round half up.
    #[test]
    fn a_coarse_copy_stands_by_its_majority_class() {
        let ground = [10, 20, 30, 40];
        let lake = 50;
        let full = |n: usize| -> (Vec<i32>, Vec<i32>) {
            (
                (0..4).map(|c| if c < n { lake } else { MISSING }).collect(),
                (0..4).map(|c| if c < n { WET_FULL } else { 0 }).collect(),
            )
        };
        let (l3, w3) = full(3);
        assert_eq!(
            class_mean_levels(&ground, &l3, &w3, 2, 1),
            Some(vec![vec![20]])
        );
        let (l1, w1) = full(1);
        assert_eq!(
            class_mean_levels(&ground, &l1, &w1, 2, 1),
            Some(vec![vec![30]])
        );
        let (l2, w2) = full(2);
        assert_eq!(
            class_mean_levels(&ground, &l2, &w2, 2, 1),
            Some(vec![vec![15]])
        );
        let low = [-11, -12, -13, -14];
        assert_eq!(
            class_mean_levels(&low, &l3, &w3, 2, 1),
            Some(vec![vec![-12]])
        );
        assert_eq!(class_mean_levels(&ground, &l3, &w3, 3, 1), None);
    }

    /// ★ THE WATER RECORD (slice W2): a 32-cell tile with a lake (level 100 over a floor at 40) and a narrower river's
    /// tint comes back exactly — its heights, its level only where the share is full, its share — the coarser levels
    /// take the mean share and the highest full level, a range record carries the levels it names, and the old forms
    /// are refused.
    #[test]
    fn a_water_record_carries_its_planes_back_and_its_means_count_the_water() {
        let side = 32usize;
        let heights: Vec<i32> = (0..side * side)
            .map(|c| {
                if c % side < 8 {
                    40
                } else {
                    200 + (c / side) as i32
                }
            })
            .collect();
        let water: Vec<i32> = (0..side * side)
            .map(|c| if c % side < 8 { 100 } else { MISSING })
            .collect();
        let river: Vec<u8> = (0..side * side)
            .map(|c| if c % side == 20 { 64 } else { 0 })
            .collect();
        let (level, wet) = water_planes(&water, &river);
        assert_eq!((level[0], wet[0], wet[20], wet[21]), (100, WET_FULL, 64, 0));
        let f = Field {
            gx0: 0,
            gy0: 0,
            w: side,
            h: side,
            v: heights.clone(),
        };
        let n = L1.mean_levels();
        let mut levels = WaterLevels {
            heights: vec![heights],
            level: vec![level],
            wet: vec![wet],
        };
        levels
            .heights
            .extend(mean_levels(&f, 0, 0, side, n).expect("the means"));
        let (lv, wt) = water_mean_levels(&levels.level[0], &levels.wet[0], side, n);
        // The first mean level: a box of four, all lake (share full, level 100) or all dry land.
        assert_eq!(
            (lv[0][0], wt[0][0], lv[0][8], wt[0][8]),
            (100, WET_FULL, MISSING, 0)
        );
        // The coarsest: one cell, a quarter lake and a river column (64 over 32 cells).
        assert_eq!(lv[n as usize - 1][0], 100);
        // (8 columns full and one at 64, 32 rows each, over 1 024 cells, rounded half up) = 65.75 → 66.
        assert_eq!(wt[n as usize - 1][0], ((255 * 8 + 64) * 32 + 512) >> 10);
        levels.level.extend(lv);
        levels.wet.extend(wt);
        let bytes = encode_water_levels(&levels, 5).expect("codes");
        // The coded level plane is filled (`filled`), so the reader names a level by the share: the finest level's where
        // the share is full, a coarse copy's where its majority is water (`level_where_half`, the class rule's).
        let mut read = levels.clone();
        for (k, (l, w)) in read.level.iter_mut().zip(&read.wet).enumerate() {
            if k == 0 {
                level_where_full(l, w);
            } else {
                level_where_half(l, w);
            }
        }
        // The coarsest cell is a quarter lake: its level is not named; the fourth level's half-lake box keeps it.
        assert_eq!(
            (read.level[n as usize][0], read.level[n as usize - 1][0]),
            (MISSING, 100)
        );
        assert_eq!(decode_water_levels(&bytes, L1), Some((5, read.clone())));
        assert_eq!(
            decode_ground(&bytes, L1),
            Some((5, read.heights[0].clone()))
        );
        assert_eq!(
            decode_levels(&bytes, L1),
            None,
            "the old form's reader refuses it"
        );
        let range = water_range_record(&bytes, 3, n + 1).expect("a range");
        let (ts, lo, part) = decode_water_range(&range, L1).expect("decodes");
        assert_eq!((ts, lo), (5, 3));
        assert_eq!(part.heights[..], read.heights[3..]);
        assert_eq!(part.level[..], read.level[3..]);
        assert_eq!(part.wet[..], read.wet[3..]);
        assert_eq!(water_range_record(&bytes, 4, 4), None);
        assert_eq!(decode_water_range(&bytes, L1), None);
    }

    /// ★ A RAW RECORD KEEPS ITS SOLVE'S LIST (B341 step 2): the planes decode as the older raw form's, the list after them; an empty
    /// list keeps the older raw form byte for byte, and its list reads empty.
    #[test]
    fn a_raw_record_keeps_its_solves_list() {
        use super::super::river_list::{ListLink, ListPoint};
        let geom = l1_geom(2, 1 << 10);
        let key = TileKey {
            face: Face::PosX,
            tx: 3,
            ty: 5,
        };
        let side = (geom.side() + 2 * geom.margin) as usize;
        let field = raw_field(
            key,
            geom,
            side,
            (0..side * side).map(|c| (c % 11) as i32).collect(),
        );
        let level = vec![MISSING; side * side];
        let wet = vec![0; side * side];
        let p = |i: i32| ListPoint {
            face: 0,
            i,
            j: 7,
            k: 1,
        };
        let links = vec![ListLink {
            from: p(9),
            to: p(10),
            width: 30,
            depth: 10,
            thalweg_cm: -40,
            stage: 5,
            speed: 60,
            d50: 150,
            state: 0,
        }];
        let plain = encode_raw_water(&field, &level, &wet, geom.shift).expect("codes");
        assert_eq!(
            encode_raw_rivers(&field, &level, &wet, geom.shift, &[]),
            Some(plain.clone())
        );
        let record = encode_raw_rivers(&field, &level, &wet, geom.shift, &links).expect("codes");
        assert_eq!(record[0], RIVER_RAW_FORM);
        assert_eq!(
            decode_raw_water(&record, key, geom),
            decode_raw_water(&plain, key, geom)
        );
        assert_eq!(decode_raw_river_list(&record), Some(links));
        assert_eq!(decode_raw_river_list(&plain), Some(Vec::new()));
    }

    /// ★ THE RIVER LIST RIDES WITH LEVEL 0 (B341 step 2): a finished record with a list is the older record with the list after its
    /// levels; a range from level 0 carries it (cut from the record or from a range from level 0), a range past level 0 never; the
    /// planes decode as before; an empty list keeps the older form byte for byte.
    #[test]
    fn the_river_list_rides_with_level_zero() {
        use super::super::river_list::{ListLink, ListPoint};
        let n = L1.mean_levels();
        let side = 32usize;
        let plane = |k: u32, f: &dyn Fn(usize) -> i32| -> Vec<i32> {
            (0..(side >> k) * (side >> k)).map(f).collect()
        };
        let levels = WaterLevels {
            heights: (0..=n)
                .map(|k| plane(k, &|c| 100 + (c % 5) as i32))
                .collect(),
            level: (0..=n).map(|k| plane(k, &|_| MISSING)).collect(),
            wet: (0..=n).map(|k| plane(k, &|_| 0)).collect(),
        };
        let p = |i: i32, j: i32| ListPoint {
            face: 1,
            i,
            j,
            k: 2,
        };
        let links = vec![ListLink {
            from: p(3, 4),
            to: p(4, 4),
            width: 40,
            depth: 20,
            thalweg_cm: 9_000,
            stage: 12,
            speed: 100,
            d50: 200,
            state: 1,
        }];
        let plain = encode_water_levels(&levels, 5).expect("codes");
        assert_eq!(
            encode_water_levels_rivers(&levels, 5, &[]),
            Some(plain.clone())
        );
        let record = encode_water_levels_rivers(&levels, 5, &links).expect("codes");
        assert_eq!(record[0], RIVER_TILE_FORM);
        assert_eq!(
            decode_water_levels(&record, L1),
            decode_water_levels(&plain, L1)
        );
        // ★ The ground that a body stands on (F8-17a): the finest heights, with the list and without it. No other form, no other level's record, and none
        // that ends within them.
        let ground = Some((5, levels.heights[0].clone()));
        assert_eq!(decode_ground(&record, L1), ground);
        assert_eq!(decode_ground(&plain, L1), ground);
        let coded = plain.len() - 3;
        for (what, torn) in [
            ("empty", Vec::new()),
            ("its head", plain[..2].to_vec()),
            ("within the heights", plain[..12].to_vec()),
            (
                "a range",
                water_range_record(&plain, 0, 2).expect("a range"),
            ),
            ("another form", [&[0][..], &plain[1..]].concat()),
            (
                "one level fewer",
                [&[plain[0], n as u8], &plain[2..]].concat(),
            ),
            (
                "a side of a cell",
                [&[plain[0], plain[1], 0], &plain[3..]].concat(),
            ),
            (
                "a side past any",
                [&[plain[0], plain[1], 17], &plain[3..]].concat(),
            ),
        ] {
            assert_eq!(decode_ground(&torn, L1), None, "{what} of {coded} bytes");
        }
        assert_eq!(decode_river_list(&record), Some(links.clone()));
        assert_eq!(decode_river_list(&plain), Some(Vec::new()));
        // A range from level 0 carries the list, one past it does not; a cut from level 0 of a level-0 range keeps it.
        let whole = water_range_record(&record, 0, n + 1).expect("a range");
        assert_eq!(
            (whole[0], range_label(&whole)),
            (RIVER_RANGE_FORM, Some((0, (n + 1) as u8)))
        );
        assert_eq!(decode_river_list(&whole), Some(links.clone()));
        let near = water_range_record(&record, 0, 2).expect("a range");
        assert_eq!(decode_river_list(&near), Some(links.clone()));
        assert_eq!(water_range_cut(&whole, 0, 2), Some(near.clone()));
        let far = water_range_record(&record, 2, n + 1).expect("a range");
        assert_eq!(decode_river_list(&far), Some(Vec::new()));
        assert_eq!(water_range_cut(&whole, 2, n + 1), Some(far.clone()));
        assert_eq!(
            decode_water_range(&near, L1).map(|(t, l, w)| (t, l, w.heights)),
            Some((5, 0, levels.heights[..2].to_vec()))
        );
        // The plain record's ranges keep the older form.
        assert_eq!(
            water_range_record(&plain, 0, 2).map(|r| r[0]),
            Some(WATER_RANGE_FORM)
        );
    }

    /// A 32-cell tile's six levels with water, and its run-on fold of levels 2–5 from a ramp of areas (1 to 1 024).
    fn runon_tile() -> (WaterLevels, Vec<Vec<[u32; CLASSES]>>) {
        let n = L1.mean_levels();
        let side = 32usize;
        let plane = |k: u32, f: &dyn Fn(usize) -> i32| -> Vec<i32> {
            (0..(side >> k) * (side >> k)).map(f).collect()
        };
        let levels = WaterLevels {
            heights: (0..=n)
                .map(|k| plane(k, &|c| 100 + (c % 9) as i32 * 2))
                .collect(),
            level: (0..=n)
                .map(|k| plane(k, &|c| if c % 4 == 0 { 90 } else { MISSING }))
                .collect(),
            wet: (0..=n)
                .map(|k| plane(k, &|c| if c % 4 == 0 { WET_FULL } else { 0 }))
                .collect(),
        };
        let area: Vec<f64> = (0..side * side).map(|c| (c + 1) as f64).collect();
        let fold = runon::fold_levels(&area, side, RUNON_FOLD_LO as u8, n as u8).expect("a fold");
        (levels, fold)
    }

    /// ★ THE RUN-ON RECORD (ruling B377): a finished record of the run-on form carries each level's water as the water form does
    /// and each level from 2 its fold, which comes back exactly; the older reader of the water reads the same levels; its list slot
    /// holds the tile's list, or none; a levels' record cut from it carries the fold of the levels it holds, the list from level 0,
    /// and the gateway's label; its cut again is the record's cut; a fold that does not fit is refused at the encode.
    #[test]
    fn a_runon_record_carries_its_fold_beside_its_water() {
        use super::super::river_list::{ListLink, ListPoint};
        let n = L1.mean_levels();
        let (levels, fold) = runon_tile();
        let water = encode_water_levels(&levels, 5).expect("codes");
        let record = encode_water_levels_runon(&levels, 5, &[], &fold).expect("codes");
        assert_eq!(record[0], RUNON_TILE_FORM);
        let (ts, back, runon) = decode_water_levels_runon(&record, L1).expect("decodes");
        assert_eq!(Some((ts, back.clone())), decode_water_levels(&water, L1));
        assert_eq!(
            decode_ground(&record, L1),
            Some((5, back.heights[0].clone()))
        );
        assert_eq!(decode_water_levels(&record, L1), Some((5, back)));
        let expected: RunonFold = [None, None]
            .into_iter()
            .chain(fold.iter().cloned().map(Some))
            .collect();
        assert_eq!(runon, expected);
        // An older record reads with no fold.
        assert_eq!(
            decode_water_levels_runon(&water, L1).map(|r| r.2),
            Some(vec![None; (n + 1) as usize])
        );
        // The list slot: none, then the tile's list.
        assert_eq!(decode_river_list(&record), Some(Vec::new()));
        let p = |i: i32| ListPoint {
            face: 0,
            i,
            j: 4,
            k: 1,
        };
        let links = vec![ListLink {
            from: p(3),
            to: p(4),
            width: 40,
            depth: 20,
            thalweg_cm: 900,
            stage: 12,
            speed: 100,
            d50: 200,
            state: 0,
        }];
        let listed = encode_water_levels_runon(&levels, 5, &links, &fold).expect("codes");
        assert_eq!(decode_river_list(&listed), Some(links.clone()));
        // The levels' records: the far copies carry their folds and no list; one from level 0 the list; each its label.
        let far = water_range_record(&listed, 2, n + 1).expect("the far copies");
        assert_eq!(
            (far[0], range_label(&far)),
            (RUNON_RANGE_FORM, Some((2, (n - 1) as u8)))
        );
        assert_eq!(decode_river_list(&far), Some(Vec::new()));
        let (_, lo, part, folds) = decode_water_range_runon(&far, L1).expect("decodes");
        assert_eq!(lo, 2);
        assert_eq!(part.heights[..], levels.heights[2..]);
        assert_eq!(folds[..], expected[2..]);
        let near = water_range_record(&listed, 0, 2).expect("a range");
        assert_eq!(decode_river_list(&near), Some(links.clone()));
        assert_eq!(
            decode_water_range_runon(&near, L1).map(|r| r.3),
            Some(vec![None, None])
        );
        let whole = water_range_record(&listed, 0, n + 1).expect("a range");
        assert_eq!(decode_river_list(&whole), Some(links));
        for (lo, hi) in [(0, 2), (2, 4), (3, n + 1), (0, n + 1)] {
            assert_eq!(
                water_range_cut(&whole, lo, hi),
                water_range_record(&listed, lo, hi)
            );
        }
        assert_eq!(
            water_range_cut(&far, 4, n + 1),
            water_range_record(&listed, 4, n + 1)
        );
        // A levels' record is no finished record to cut from.
        assert_eq!(water_range_record(&far, 2, 3), None);
        // The older reader of a range passes the fold over.
        assert_eq!(
            decode_water_range(&far, L1).map(|(t, l, w)| (t, l, w.wet)),
            Some((5, 2, levels.wet[2..].to_vec()))
        );
        // A fold short a level, a level's fold of another size, a fold on the water form: refused.
        assert_eq!(encode_water_levels_runon(&levels, 5, &[], &fold[1..]), None);
        let mut small = fold.clone();
        small[0].pop();
        assert_eq!(encode_water_levels_runon(&levels, 5, &[], &small), None);
        assert_eq!(encode_planes(WATER_TILE_FORM, &levels, 5, &fold), None);
        let mut huge = fold;
        huge[3][0][0] = 1 << 25;
        assert_eq!(encode_water_levels_runon(&levels, 5, &[], &huge), None);
    }

    /// ★ THE FAR WORDS' RECORD (ruling B399): a run-on levels' record made into the words' form carries each level's water as it
    /// stood and each far level's block in place of its fold — read back block by block, its water read as the water's records are,
    /// its list from level 0 kept (an empty slot for the water's form), its label the gateway's; a far level without a block, or a
    /// record of another form, makes none.
    #[test]
    fn a_words_record_carries_each_far_levels_block_in_place_of_its_fold() {
        use super::super::river_list::{ListLink, ListPoint};
        let n = L1.mean_levels();
        let (levels, fold) = runon_tile();
        let p = |i: i32| ListPoint {
            face: 0,
            i,
            j: 4,
            k: 1,
        };
        let links = vec![ListLink {
            from: p(3),
            to: p(4),
            width: 40,
            depth: 20,
            thalweg_cm: 900,
            stage: 12,
            speed: 100,
            d50: 200,
            state: 0,
        }];
        let finished = encode_water_levels_runon(&levels, 5, &links, &fold).expect("codes");
        let block = |k: u32| Some(vec![k as u8; 3 + k as usize]);
        for lo in [0, 2, 3] {
            let range = water_range_record(&finished, lo, n + 1).expect("a range");
            let words = with_far_words(&range, &block).expect("the words' form");
            assert_eq!(words[0], WORDS_RANGE_FORM);
            assert_eq!(range_label(&words), range_label(&range));
            let (ts, first, back, blocks) = decode_water_range_words(&words, L1).expect("decodes");
            assert_eq!((ts, first), (5, lo));
            assert_eq!(back, decode_water_range(&range, L1).expect("decodes").2);
            assert_eq!(decode_water_range(&words, L1).map(|r| r.2), Some(back));
            for (k, b) in (lo..=n).zip(&blocks) {
                assert_eq!(
                    *b,
                    (k >= RUNON_FOLD_LO).then(|| vec![k as u8; 3 + k as usize])
                );
            }
            let list = if lo == 0 { links.clone() } else { Vec::new() };
            assert_eq!(decode_river_list(&words), Some(list));
            // The run-on reader reads no fold from it.
            assert!(
                decode_water_range_runon(&words, L1)
                    .is_some_and(|r| r.3.iter().all(Option::is_none))
            );
        }
        // The water's form: an empty list slot from level 0.
        let water = water_range_record(&encode_water_levels(&levels, 5).expect("codes"), 0, n + 1)
            .expect("a range");
        let words = with_far_words(&water, &block).expect("the words' form");
        assert_eq!(decode_river_list(&words), Some(Vec::new()));
        assert!(decode_water_range_words(&words, L1).is_some());
        // No block for a far level, another form, a record cut short: none.
        let range = water_range_record(&finished, 2, n + 1).expect("a range");
        assert_eq!(with_far_words(&range, &|k| (k != 4).then(|| vec![1])), None);
        assert_eq!(with_far_words(&finished, &block), None);
        assert_eq!(with_far_words(&range[..range.len() - 1], &block), None);
        assert_eq!(decode_water_range_words(&range, L1), None);
        // The disk's rules: a far words' record carries them; an older far record owes them; finer levels alone neither.
        let words = with_far_words(&range, &block).expect("the words' form");
        assert!(carries_far_words(&words) & !owes_far_words(&words));
        assert!(!carries_far_words(&range) & owes_far_words(&range));
        let near = water_range_record(&finished, 0, 2).expect("a range");
        let near_words = with_far_words(&near, &block).expect("the words' form");
        assert!(!owes_far_words(&near) & !carries_far_words(&near_words));
        assert!(!owes_far_words(&finished));
    }
    /// ★ A FOLD THAT DOES NOT COUNT ITS CELLS IS REFUSED (ruling B377): a level's cell whose counts are not its `4^k` level-0
    /// cells, or hold a count under nought, refuses the record to the fold's reader; a record cut short in its fold refuses both
    /// readers.
    #[test]
    fn a_fold_that_does_not_count_its_cells_is_refused() {
        let (levels, mut fold) = runon_tile();
        fold[3][0][0] += 1;
        let more = encode_water_levels_runon(&levels, 5, &[], &fold).expect("codes");
        assert_eq!(decode_water_levels_runon(&more, L1), None);
        assert_eq!(decode_water_levels(&more, L1).map(|r| r.0), Some(5));
        // A count under nought (coded as the plane's own word): its sum kept, the cell refused.
        let (levels, mut fold) = runon_tile();
        assert_eq!(fold[3][0][0], 1);
        fold[3][0][0] = (-2i32) as u32;
        fold[3][0][7] += 3;
        let under = encode_water_levels_runon(&levels, 5, &[], &fold);
        let (levels, fold) = runon_tile();
        let good = encode_water_levels_runon(&levels, 5, &[], &fold).expect("codes");
        assert_eq!(
            under
                .and_then(|u| decode_water_levels_runon(&u, L1))
                .map(|r| r.0),
            None
        );
        for cut in [good.len() - 6, good.len() - 200] {
            assert_eq!(decode_water_levels_runon(&good[..cut], L1), None);
            assert_eq!(decode_water_levels(&good[..cut], L1), None);
        }
    }

    /// ★ WHO OWES THE FOLD (ruling B377 §4): an older finished record and an older levels' record reaching level 2 owe it; an older
    /// near range, a run-on record and other bytes do not; a run-on levels' record reaching level 2 carries it, a near one not.
    #[test]
    fn the_older_far_records_owe_the_fold() {
        assert_eq!(
            [
                vec![WATER_TILE_FORM, 6, 9],
                vec![RIVER_TILE_FORM, 6, 9],
                vec![WATER_RANGE_FORM, 2, 4, 9],
                vec![RIVER_RANGE_FORM, 0, 3, 9],
                vec![RIVER_RANGE_FORM, 0, 2, 9],
                vec![RUNON_TILE_FORM, 6, 9],
                vec![RUNON_RANGE_FORM, 2, 4, 9],
                vec![RAW_FORM],
                Vec::new(),
            ]
            .map(|b| owes_runon_fold(&b)),
            [true, true, true, true, false, false, false, false, false]
        );
        assert_eq!(
            [
                vec![RUNON_RANGE_FORM, 2, 4, 9],
                vec![RUNON_RANGE_FORM, 1, 1, 9],
                vec![RIVER_RANGE_FORM, 2, 4, 9],
            ]
            .map(|b| carries_runon_fold(&b)),
            [true, false, false]
        );
    }

    /// ★ THE FAR COPIES CUT AGAIN (B215 step 2): a range record's own levels cut again are the finished record's cut, byte
    /// for byte; a level outside the range, an empty range, another form or a short record answer none.
    #[test]
    fn a_far_range_cut_again_is_the_finished_records_cut() {
        let n = L1.mean_levels();
        let side = 32usize;
        let plane = |k: u32, f: &dyn Fn(usize) -> i32| -> Vec<i32> {
            (0..(side >> k) * (side >> k)).map(f).collect()
        };
        let levels = WaterLevels {
            heights: (0..=n)
                .map(|k| plane(k, &|c| 100 + (c % 7) as i32 * 3))
                .collect(),
            level: (0..=n)
                .map(|k| plane(k, &|c| if c % 3 == 0 { 90 } else { MISSING }))
                .collect(),
            wet: (0..=n)
                .map(|k| plane(k, &|c| if c % 3 == 0 { WET_FULL } else { 0 }))
                .collect(),
        };
        let bytes = encode_water_levels(&levels, 5).expect("codes");
        let far = water_range_record(&bytes, 2, n + 1).expect("the far copies");
        for (lo, hi) in [(2, 3), (3, n + 1), (4, 5), (2, n + 1)] {
            assert_eq!(
                water_range_cut(&far, lo, hi),
                water_range_record(&bytes, lo, hi)
            );
        }
        assert_eq!(water_range_cut(&far, 1, 3), None);
        assert_eq!(water_range_cut(&far, 3, n + 2), None);
        assert_eq!(water_range_cut(&far, 3, 3), None);
        assert_eq!(water_range_cut(&bytes, 3, 4), None);
        assert_eq!(water_range_cut(&far[..far.len() - 1], 2, n + 1), None);
        assert_eq!(water_range_cut(&far[..6], 2, 3), None);
        assert_eq!(water_range_cut(&far[..3], 2, 3), None);
    }

    /// A small body's 128 m level: a node of `1 << shift` cells, an eight-node tile, the raw raster a node past it.
    fn l1_geom(shift: u32, n: i32) -> LevelGeom {
        LevelGeom {
            level: L1,
            shift,
            ts: shift + 3,
            margin: 1 << shift,
            n,
        }
    }

    #[test]
    fn a_record_carries_every_level_back_exactly_and_refuses_what_is_not_one() {
        // A 32-cell tile's square and its five means over a slope with a ridge.
        let square: Vec<i32> = (0..32 * 32)
            .map(|c| 3 * (c & 31) - 2 * (c >> 5) + if (c & 7) == 3 { 40 } else { 0 })
            .collect();
        let f = Field {
            gx0: 0,
            gy0: 0,
            w: 32,
            h: 32,
            v: square.clone(),
        };
        let mut levels = vec![square];
        levels.extend(mean_levels(&f, 0, 0, 32, L1.mean_levels()).expect("the means"));
        let bytes = encode_levels(&levels, 5).expect("codes");
        assert_eq!(decode_levels(&bytes, L1), Some((5, levels.clone())));
        // Another form, another count, a side too small or too large, bytes that end early, a level of the wrong size.
        let altered = |at: usize, v: u8| {
            let mut b = bytes.clone();
            b[at] = v;
            decode_levels(&b, L1)
        };
        assert_eq!(altered(0, TILE_FORM + 1), None);
        assert_eq!(altered(1, 2), None);
        assert_eq!(altered(2, 4), None);
        assert_eq!(altered(2, 17), None);
        assert_eq!(decode_levels(&bytes[..bytes.len() - 1], L1), None);
        for cut in 0..4 {
            assert_eq!(decode_levels(&bytes[..cut], L1), None);
        }
        assert_eq!(decode_levels(&bytes[..5], L1), None);
        // ★ THE LEVELS' RECORDS (B86 item 3): any range cut from the finished record decodes to those levels exactly; a
        // range past the coarsest, an empty one, or a record that is not a finished one is refused.
        for (lo, hi) in [(3u32, 6u32), (0, 2), (5, 6), (0, 6)] {
            let cut = range_record(&bytes, lo, hi).expect("a range");
            assert_eq!(
                decode_range(&cut, L1),
                Some((5, lo, levels[lo as usize..hi as usize].to_vec()))
            );
        }
        assert_eq!(range_record(&bytes, 4, 7), None);
        assert_eq!(range_record(&bytes, 3, 3), None);
        assert_eq!(range_record(&bytes[..2], 0, 1), None);
        assert_eq!(range_record(&bytes[..bytes.len() - 1], 0, 6), None);
        let mut other = bytes.clone();
        other[0] = RANGE_FORM;
        assert_eq!(range_record(&other, 0, 1), None);
        let cut = range_record(&bytes, 3, 6).expect("a range");
        let refused = |at: usize, v: u8| {
            let mut c = cut.clone();
            c[at] = v;
            decode_range(&c, L1)
        };
        assert_eq!(refused(0, TILE_FORM), None);
        assert_eq!(refused(2, 0), None);
        assert_eq!(refused(2, 4), None);
        assert_eq!(refused(3, 4), None);
        assert_eq!(refused(3, 17), None);
        assert_eq!(decode_range(&cut[..3], L1), None);
        assert_eq!(decode_range(&cut[..cut.len() - 1], L1), None);
        // ★ A RECORD SAYS ITS LEVEL BY WHO READS IT (ruling B95): the 128 m record is refused as a 16 m one, and a 16 m
        // record (two means) comes back as a 16 m one and is refused as a 128 m one.
        assert_eq!(decode_levels(&bytes, FineLevel::L2), None);
        assert_eq!(decode_range(&cut, FineLevel::L2), None);
        let l2 = encode_levels(&levels[..3], 5).expect("codes");
        assert_eq!(
            decode_levels(&l2, FineLevel::L2),
            Some((5, levels[..3].to_vec()))
        );
        assert_eq!(decode_levels(&l2, L1), None);
        levels[3].pop();
        assert_eq!(encode_levels(&levels, 5), None);
        // A step too large for the coder's plain word.
        assert_eq!(encode_levels(&[vec![0, 1 << 24, 0, 0]], 1), None);
    }

    #[test]
    fn a_raw_record_at_a_cube_corner_comes_back_with_its_empty_corner_and_the_input_word_follows_the_artifact()
     {
        // Shift 2 (a node of four cells): the tile (0, 0) of a face 64 cells wide, its raster 40 wide from cell −4; the
        // cells past both edges at once (the cube corner's diagonal region) hold no height.
        let key = TileKey {
            face: Face::PosX,
            tx: 0,
            ty: 0,
        };
        let n7 = 64;
        let geom = l1_geom(2, n7);
        let v: Vec<i32> = (0..40 * 40)
            .map(|c| {
                let (a, b) = (c % 40 - 4, c / 40 - 4);
                if chart_cell(key.face, a, b, n7).is_none() {
                    MISSING
                } else {
                    3 * a - 5 * b
                }
            })
            .collect();
        assert_eq!(v.iter().filter(|&&q| q == MISSING).count(), 16);
        let field = Field {
            gx0: -4,
            gy0: -4,
            w: 40,
            h: 40,
            v,
        };
        let record = encode_raw(&field, 2).expect("codes");
        assert_eq!(decode_raw(&record, key, geom), Some(field));
        // Another form, a shift past the ladder, bytes that end early.
        let mut other = record.clone();
        other[0] = RAW_FORM + 1;
        assert_eq!(decode_raw(&other, key, geom), None);
        other[0] = RAW_FORM;
        other[1] = 17;
        assert_eq!(decode_raw(&other, key, geom), None);
        assert_eq!(decode_raw(&record[..1], key, geom), None);
        assert_eq!(decode_raw(&record[..record.len() / 2], key, geom), None);
        // A step past the coder's plain word.
        let cliff = Field {
            gx0: -4,
            gy0: -4,
            w: 2,
            h: 1,
            v: vec![0, 1 << 24],
        };
        assert_eq!(encode_raw(&cliff, 2), None);
        // A record of another level's cells (another shift) is not this level's.
        assert_eq!(decode_raw(&record, key, l1_geom(3, n7)), None);
        // The input word: the same artifact the same word, another artifact another; the 128 m level's word is the
        // plain one, the 16 m level's its own.
        assert_eq!(input_word([1, 2]), input_word([1, 2]));
        assert_ne!(input_word([1, 2]), input_word([1, 3]));
        assert_eq!(input_word_of(L1, [1, 2]), input_word([1, 2]));
        assert_ne!(input_word_of(FineLevel::L2, [1, 2]), input_word([1, 2]));
    }

    #[test]
    fn a_raw_tile_stands_one_node_beyond_its_tile_and_nine_equal_ones_finish_into_their_own_ground()
    {
        // Shift 2: a node of four cells, a tile of 32, its raster 40 wide.
        let ground = |x: i64, y: i64| (5 * x + 7 * y) as i32;
        let raw = |tx: i32, ty: i32| {
            let key = TileKey {
                face: Face::PosX,
                tx,
                ty,
            };
            let (x0, y0) = ((i64::from(tx) * 8 - 1) * 4, (i64::from(ty) * 8 - 1) * 4);
            let quarters = (0..40 * 40)
                .map(|c| ground(x0 + (c % 40), y0 + (c / 40)))
                .collect();
            raw_field(key, l1_geom(2, 96), 40, quarters)
        };
        let grid: Vec<Field> = (0..3)
            .flat_map(|ty| (0..3).map(move |tx| (tx, ty)))
            .map(|(tx, ty)| raw(tx, ty))
            .collect();
        assert_eq!((grid[4].gx0, grid[4].gy0, grid[4].w), (28, 28, 40));
        let slot = |k: usize| {
            Some((
                TileKey {
                    face: Face::PosX,
                    tx: (k % 3) as i32,
                    ty: (k / 3) as i32,
                },
                &grid[k],
            ))
        };
        // A band of a node less the blend is under nought here: no cut can join, no tile.
        assert_eq!(finish(std::array::from_fn(slot), l1_geom(2, 96)), None);
        // Shift 4 (a 16-cell node, a 128-cell tile, its raster 160 wide): the tile's own ground and its means.
        let raw16 = |tx: i32, ty: i32| {
            let key = TileKey {
                face: Face::PosX,
                tx,
                ty,
            };
            let (x0, y0) = ((i64::from(tx) * 8 - 1) * 16, (i64::from(ty) * 8 - 1) * 16);
            let quarters = (0..160 * 160)
                .map(|c| ground(x0 + (c % 160), y0 + (c / 160)))
                .collect();
            raw_field(key, l1_geom(4, 384), 160, quarters)
        };
        let grid: Vec<Field> = (0..3)
            .flat_map(|ty| (0..3).map(move |tx| (tx, ty)))
            .map(|(tx, ty)| raw16(tx, ty))
            .collect();
        let slot = |k: usize| {
            Some((
                TileKey {
                    face: Face::PosX,
                    tx: (k % 3) as i32,
                    ty: (k / 3) as i32,
                },
                &grid[k],
            ))
        };
        let levels = finish(std::array::from_fn(slot), l1_geom(4, 384)).expect("finishes");
        assert_eq!(levels.len(), L1.mean_levels() as usize + 1);
        assert_eq!(levels[0][0], ground(128, 128));
        assert_eq!(levels[0][127 * 128 + 127], ground(255, 255));
        assert_eq!(levels[5].len(), 16);
    }

    /// ★ THE 16 m LEVEL FINISHES BY THE SAME CODE (ruling B95): a node of 128 cells is the whole tile, its raw raster an
    /// eighth of a node (16 cells) past it; nine equal tiles finish into their own ground with the level's two means.
    #[test]
    fn a_16m_tile_is_one_node_and_nine_equal_ones_finish_into_their_own_ground() {
        let geom = LevelGeom::from_shift(FineLevel::L2, 7, 3).expect("a level");
        assert_eq!(
            (geom.side(), geom.margin, geom.band(), geom.n),
            (128, 16, 8, 384)
        );
        let ground = |x: i64, y: i64| (3 * x - 2 * y) as i32;
        let grid: Vec<Field> = (0..9)
            .map(|k| {
                let key = TileKey {
                    face: Face::PosX,
                    tx: k % 3,
                    ty: k / 3,
                };
                let (x0, y0) = (i64::from(key.tx) * 128 - 16, i64::from(key.ty) * 128 - 16);
                let quarters = (0..160 * 160)
                    .map(|c| ground(x0 + (c % 160), y0 + (c / 160)))
                    .collect();
                raw_field(key, geom, 160, quarters)
            })
            .collect();
        let slot = |k: usize| {
            Some((
                TileKey {
                    face: Face::PosX,
                    tx: (k % 3) as i32,
                    ty: (k / 3) as i32,
                },
                &grid[k],
            ))
        };
        let levels = finish(std::array::from_fn(slot), geom).expect("finishes");
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0][0], ground(128, 128));
        assert_eq!(levels[2].len(), 32 * 32);
        // A node too small for a band over zero reads but does not finish; one under a margin's cell has no level.
        let small = LevelGeom::from_shift(FineLevel::L2, 6, 3).expect("a level");
        assert_eq!(small.band(), 0);
        let fields: Vec<Field> = (0..9)
            .map(|k| {
                let key = TileKey {
                    face: Face::PosX,
                    tx: k % 3,
                    ty: k / 3,
                };
                raw_field(key, small, 80, vec![0; 80 * 80])
            })
            .collect();
        let slot = |k: usize| {
            Some((
                TileKey {
                    face: Face::PosX,
                    tx: (k % 3) as i32,
                    ty: (k / 3) as i32,
                },
                &fields[k],
            ))
        };
        assert_eq!(finish(std::array::from_fn(slot), small), None);
        assert_eq!(LevelGeom::from_shift(FineLevel::L2, 2, 3), None);
        assert_eq!(LevelGeom::from_side(FineLevel::L1, 2, 3), None);
    }
}
