//! ★ THE ARTIFACT (the landform arc, slice 8c stage C4; `slice_8c_design.md` §7; the owner's
//! ruling of 2026-09-19: the solve runs ONCE on the server, the artifact is saved in the shard's own
//! store and SHIPPED to every client in tiles).
//!
//! What the solve keeps, per node of the macro lattice, TEN bytes: the eroded height `Z` in whole
//! metres, the water level (a lake's spill level, the sea's level, or DRY), the D8 receiver's
//! stencil slot with the facies bits, the discharge as a quantised logarithm, three climate
//! bytes (the temperature class, the rain class, the aridity) for 8e and 18, and THE ROCK PROVINCE
//! (slice 8d step 2), which says which rocks the node's beds are drawn from. Beside the rows a
//! PYRAMID of `Z`: each level the integer mean of a 2 × 2 block of the one below, down to the edge's
//! odd factor — the far view's field (the top level of the home planet is a few kilobytes).
//!
//! How a column reads it ([`sample_z`]): the column's cell at its rung names the macro node it lies
//! in and its fraction across that node by ONE integer division (the edge divides the cell count),
//! then the sixteen nodes around it are gathered THROUGH THE SEAM TABLE — never by adding one to
//! `i` — and the recipe's Catmull-Rom kernel ([`vd_recipe::macro_field`]) answers the height. The
//! lattice is cell-centred on every face and the samples straddle a cube edge at a uniform spacing,
//! so the read is C1 across the edge (03 §5.4). Within two nodes of a cube corner the stencil's
//! missing quadrant takes the nearest node of the face — a stated fallback; the quintic-fade blend
//! of 03 §5.4 is owed and gate G-MACRO-CORNER measures it.
//!
//! Who reads what: the SHIP is by tiles of [`TILE_EDGE`] nodes a side, each row-major; a client
//! holds a [`TileCache`] its chunk builder reads through the [`ZField`] trait, the same trait the
//! whole [`Artifact`] and the golden pin's [`SparseZ`] answer, so ONE read serves the shard, the
//! client and the gate.
//!
//! **Example.** A pilot drops toward one coast of the home planet. The client already holds the
//! pyramid, so the globe from orbit shows the continents' drainage. As the coast fills the screen the
//! client asks for the tiles under the eye — 40 KB each — and the chunks it builds read the valley
//! the solve cut, node by node, the same valley the shard's collider reads.

// ★ THE ARTIFACT MAY DIVIDE on the CPU: the node lookup is one integer division by the node's size
// in cells (the divisor rule's reason), run per column on the CPU today; the card's path (owed)
// reads the same quotient through a reciprocal drawn once per body.
#![allow(
    clippy::integer_division,
    clippy::modulo_arithmetic,
    reason = "the artifact's read is the CPU's today; the card's path reads a reciprocal (owed)"
)]

use std::collections::{BTreeMap, BTreeSet};

use crate::chunk::{CHUNK_EDGE, ChunkKey};

use vd_recipe::Gi;
use vd_recipe::macro_field::catmull_rom_16;
use vd_recipe::noise::NOISE_BITS;
use vd_seed::bend::Face;
use vd_seed::digest::{FNV_OFFSET, fnv1a};
use vd_seed::seam::{Edge, across, partner_of};

use crate::climate::Climate;
use crate::fine::read::{FineWater, FineZ};
use crate::macro_lattice::{MacroLattice, NO_NODE};
use crate::solve::{MacroSolve, Z_STEPS_PER_M};
use crate::units::{LENGTH_BITS, STEPS_PER_M};

/// The artifact's own version: part of the world identity with the generator's; a change to a row's
/// meaning, the pyramid's rule or the stored rows' cut bumps it. Version 3: the pyramid is stored
/// in part rows (version 2's one row broke the store's field cap on every big planet, measured in
/// the far-view ship's first flight, 2026-09-20); a version-2 store re-solves at boot. Version 4
/// (2026-09-21) adds the pyramid's water word beside every level; a version-3 store re-solves.
/// ★ Version 5 (2026-09-21, slice 8d step 2; ruling W4 item 4, the owner's SL6 approval) adds THE
/// ROCK PROVINCE to every node row — nine bytes to ten; a version-4 store re-solves. The PYRAMID
/// takes no province word: the far view draws no rock, so a coarse node has nothing to say about
/// which bed a miner cuts.
/// ★ Version 6 (2026-09-22, the coast mask; ruling W10) adds THE COAST MASK — one bit per FINE
/// node, set where the row stands at or under the sea — beside the rows, so a column at ANY rung
/// reads the water's side from the fine row's own word and never from a pyramid level's mean; a
/// version-5 store re-solves.
/// ★ Version 7 (2026-09-23, the lake's side; ruling W16; the owner: *"at some point water is not
/// visible at all"*) widens the coast mask from ONE bit to a TWO-BIT SIDE WORD per fine node —
/// land, sea or LAKE. The mask's bytes double (four nodes a byte), and a version-6 store re-solves.
/// MEASURED before it (`water_edge_step lake`): NOT ONE column of 300 000 stood under a lake's own
/// surface at any rung, because a lake node's bit was clear, the shore law read `SIDE_LAND` and
/// held every lake column at least a quarter of its ground's height ABOVE its own water. The shore
/// law drained every lake on the planet.
/// ★ Version 8 (2026-09-24, plan step 2; ruling B7) keeps every byte's FORMAT and changes four
/// meanings, so a version-7 store re-solves: (1) the DISCHARGE byte is the Turc–Pike RUNOFF
/// accumulated over the final receivers, no longer the last pass's rain over an older tree (status
/// §7 W10); (2) the PYRAMID'S WATER WORD holds the HIGHEST LAKE LEVEL of a block wherever the block
/// holds a lake node, else the sea where it holds a sea node, else DRY — never a two-of-four
/// majority, never a mean ([`block_water`]; status §6 T5, §7 W6); (3) the SEA is the CONNECTED
/// OCEAN only, so an inland pocket's rows carry its own budget's water and never the sea's bit;
/// (4) the coast mask's word 2, unused before, is A POCKET'S DRY FLOOR ([`side_word`],
/// [`Side::Pocket`]; 2026-09-25) — the mask keeps its two bits a node and its size.
/// ★ Version 9 (2026-09-25, plan step 2b; ruling B8 item 2, amending B7 item 2) keeps every byte's
/// FORMAT and changes two meanings, so a version-8 store re-solves: (1) the RECEIVER SLOT is THE
/// WATER'S OWN WAY ([`crate::lakes::water_tree`]) — the ground's descent, across a spilling lake to
/// its spill, over the spill into the side the budget pours into — and "no receiver" is where the
/// water ENDS: the ocean, a closed lake's water, a dry hollow's pit; (2) the DISCHARGE byte is THE
/// BUDGET'S OWN WATER — the runoff over those receivers, less at each spill what its spilling lake
/// hands the air — so a closed body passes nothing on and the row into the sea is the cascade's.
/// Before it the slot was the routing fill's D8 receiver and the row carried 1 607 km³/yr to the sea
/// out of hollows the budget held (MEASURED at generator 20).
/// ★ Version 10 (2026-10-19, ruling B121) adds THE LAKES' RECORD ([`Artifact::lakes`]): each lake node's age and the
/// sediment the solve laid in it since its water rose — stored and folded into the digest, never shipped in a tile.
/// ★ Version 11 (2026-11-21, the world move, rulings B232, B259, B266) adds THE ROCK RECORD ([`Artifact::structure`]): each
/// row tile's coded column after its rows, stored, folded into the digest and shipped in the tile (`structure`).
pub const ARTIFACT_VERSION: u32 = 11;

/// ★ ONE LAKE NODE'S RECORD (ruling B121; the lake shore design, `docs/investigation/2026-10-19/lake_shore_laws_design.md`
/// Part 3): a node the solve leaves in a lake at the present — under its water, or filled by rock up to its level (a
/// delta's top) — how long it has been the lake's (the time since the last pass's end it was out of every lake — the
/// solve's passes resolve it, 250 000 years at the present's end), and the rock the solve laid in it since then (B51's
/// fill of a closed basin from its floor), in quarter metres. The planet's shard reads it to
/// shape the 128 m floor and shore (the deltas by the supply over the age, the waves' work over the age); no tile carries it.
///
/// **Example.** A node of the basin lake: its water rose 12.6 Myr ago and the solve laid 41 m of rock in it since — a
/// delta's and a flat floor's worth to shape at 128 m.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LakeRecord {
    pub node: u32,
    /// The time it has been the lake's, thousands of years, rounded up.
    pub age_kyr: u32,
    /// The rock laid in it since, quarter metres.
    pub laid_q: u32,
}

/// The lakes' record's form.
pub const LAKE_RECORD_FORM: u8 = 1;

/// ★ THE LAKES' RECORD AS BYTES (the store's one row): the form, the count, then each record (node, age, laid; four bytes
/// each, little end first), in node order.
#[must_use]
pub fn encode_lake_records(records: &[LakeRecord]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + 12 * records.len());
    out.push(LAKE_RECORD_FORM);
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for r in records {
        out.extend_from_slice(&r.node.to_le_bytes());
        out.extend_from_slice(&r.age_kyr.to_le_bytes());
        out.extend_from_slice(&r.laid_q.to_le_bytes());
    }
    out
}

/// The lakes' record back; `None` for another form, a short or a long record.
#[must_use]
pub fn decode_lake_records(bytes: &[u8]) -> Option<Vec<LakeRecord>> {
    let [form, c0, c1, c2, c3, rest @ ..] = bytes else {
        return None;
    };
    if *form != LAKE_RECORD_FORM {
        return None;
    }
    let count = u32::from_le_bytes([*c0, *c1, *c2, *c3]) as usize;
    if rest.len() != count.checked_mul(12)? {
        return None;
    }
    let word = |c: &[u8]| u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    Some(
        rest.chunks_exact(12)
            .map(|c| LakeRecord {
                node: word(&c[0..4]),
                age_kyr: word(&c[4..8]),
                laid_q: word(&c[8..12]),
            })
            .collect(),
    )
}
/// A tile's edge in nodes: 64 × 64 rows of ten bytes is 40 KB — under a second on the lane.
pub const TILE_EDGE: u32 = 64;
/// The water level's word for a dry node.
pub const DRY_M: i16 = i16::MIN;
/// The bytes a row packs to.
pub const ROW_BYTES: usize = 10;
/// The receiver byte: bits 0..3 the stencil slot of the receiver, bit 3 set for NO receiver (an
/// outlet), bits 4..8 the facies (the solve's bits shifted by four).
pub const RECEIVER_NONE: u8 = 0x08;
pub const RECEIVER_SLOT_MASK: u8 = 0x07;
pub const FACIES_SHIFT: u32 = 4;
/// The temperature class's floor, decikelvin: class 0 is 173 K, class 255 is 428 K.
pub const TEMPERATURE_FLOOR_DK: i32 = 1_730;
/// ★ THE CORNER BLEND's radius in nodes (03 §5.4): inside it the read's missing quadrant is filled
/// by the nearest node of the face — the stated fallback until the quintic-fade blend lands.
pub const CORNER_BLEND: i32 = 2;

/// One node's row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    /// The eroded height, whole metres from the ladder radius.
    pub z_m: i16,
    /// The water level, whole metres, or [`DRY_M`].
    pub water_m: i16,
    /// The receiver's slot and the facies bits.
    pub receiver_facies: u8,
    /// The discharge as `4·log₂(Q + 1)` with two fraction bits from the next two bits, clamped.
    pub discharge_log: u8,
    /// The temperature class: kelvin over 173, clamped.
    pub temperature: u8,
    /// The rain class: `16·log₂(P + 1)` with four fraction bits from the mantissa, clamped (10 000
    /// mm/yr is 211).
    pub rain: u8,
    /// The aridity byte.
    pub aridity: u8,
    /// ★ THE ROCK PROVINCE's code (slice 8d step 2; `crate::strata::Province`). A client cannot
    /// compute it: the solve's crust and belt fields are its own working state and are thrown away,
    /// so recomputing it means re-running the solve. It therefore rides the tile that already
    /// crosses, on the row the owner approved (ruling W4 item 4) — no new lane, no new payload kind.
    pub province: u8,
}

impl Row {
    /// The ten bytes, little-endian words first.
    #[must_use]
    pub fn to_bytes(self) -> [u8; ROW_BYTES] {
        let z = self.z_m.to_le_bytes();
        let w = self.water_m.to_le_bytes();
        [
            z[0],
            z[1],
            w[0],
            w[1],
            self.receiver_facies,
            self.discharge_log,
            self.temperature,
            self.rain,
            self.aridity,
            self.province,
        ]
    }

    /// The row from its ten bytes.
    #[must_use]
    pub fn from_bytes(b: [u8; ROW_BYTES]) -> Row {
        Row {
            z_m: i16::from_le_bytes([b[0], b[1]]),
            water_m: i16::from_le_bytes([b[2], b[3]]),
            receiver_facies: b[4],
            discharge_log: b[5],
            temperature: b[6],
            rain: b[7],
            aridity: b[8],
            province: b[9],
        }
    }
}

/// A quantised binary logarithm: the bit length of `v + 1` times `2^frac`, plus the next `frac`
/// bits under the leading one — an integer, monotone, exact on every host.
#[must_use]
pub fn log2_class(v: u64, frac: u32) -> u8 {
    let x = v.saturating_add(1);
    let bits = 63 - x.leading_zeros();
    let below = if bits >= frac {
        (x >> (bits - frac)) & ((1 << frac) - 1)
    } else {
        (x << (frac - bits)) & ((1 << frac) - 1)
    };
    ((bits << frac) + below as u32).min(255) as u8
}

/// A height in sixteenths as whole metres, rounded half up, clamped to the word.
#[must_use]
pub fn metres_i16(sixteenths: i32) -> i16 {
    let m =
        (i64::from(sixteenths) + i64::from(Z_STEPS_PER_M / 2)).div_euclid(i64::from(Z_STEPS_PER_M));
    m.clamp(i64::from(i16::MIN + 1), i64::from(i16::MAX)) as i16
}

/// ★ THE ARTIFACT of one body: the rows in node order and the pyramid of `Z`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Artifact {
    /// The macro lattice's edge.
    pub edge: u32,
    pub version: u32,
    /// ★ THE SEA'S LEVEL (slice 8c stage C5), whole metres over the ladder radius, RE-SOLVED over
    /// the eroded field so the water inventory fits under it; [`DRY_M`] on a body with no water.
    /// Folded into the digest; a host that holds the artifact gives its body this sea.
    pub sea_m: i16,
    pub rows: Vec<Row>,
    /// Level `k` (from 1) holds `6 · (edge >> k)²` heights in whole metres, the integer mean of its
    /// 2 × 2 block below; as many levels as the edge halves to.
    pub pyramid: Vec<Vec<i16>>,
    /// ★ THE PYRAMID'S WATER WORD (2026-09-21, the owner's order after the coast flight): level
    /// `k` holds one water level per coarse node, the same shape as `pyramid`. ★ SINCE VERSION 8
    /// (2026-09-24, plan step 2; ruling W16: a rung boundary is invisible) it is [`block_water`]:
    /// the HIGHEST lake level among every lake fine node under the block, else the sea's level where
    /// a sea node stands under it, else [`DRY_M`]. The word before it was the MEAN of the wet
    /// children where at least two of four were wet, so a lake node alone in its block turned to
    /// land at the rung 9 → 10 swap — MEASURED at generator 19: 345 of 506 lakes vanished whole
    /// there — and a block half sea and half lake read a level no water has. ★ Since ruling B22
    /// (2026-09-28) no column reads the word: it is stored and folded into the digest for the
    /// one-volume fill step.
    pub pyramid_water: Vec<Vec<i16>>,
    /// ★ THE COAST MASK (2026-09-22; the owner, from 1 400 km: "during flight the shores changes
    /// again all the time"; ruling W10; widened 2026-09-23 by ruling W16): A TWO-BIT SIDE WORD PER
    /// FINE NODE in node order — bits `2·(node % 4)` and `2·(node % 4) + 1` of byte `node / 4`.
    /// The low bit says the node stands AT OR UNDER ITS OWN WATER (the solve's
    /// [`crate::solve::FACIES_SEA`] or [`crate::solve::FACIES_LAKE`]); the high bit says that water
    /// is a LAKE and not the sea. Until ruling B22 every rung read the SIDE of the water from this
    /// mask, so a coarse rung's ground could be a mean and the shoreline still stood where the fine
    /// row put it. MEASURED before the mask (`vd-bins/examples/shore_step`): the crossing moved a
    /// median of 11.5 km at the swap from the rows to level 1 and about 20 km at each level swap
    /// above. MEASURED before the LAKE bit (`water_edge_step lake`): not one column of 300 000 stood
    /// under a lake's own surface at any rung. The home planet's mask is 8.9 million side words —
    /// 2.2 MB, one part in forty of the rows.
    ///
    /// ★ SINCE RULING B22 (2026-09-28) NO COLUMN READS THE MASK and the shard ships none: the shore
    /// law is removed. The mask is still built, stored and folded into the digest, so the one-volume
    /// fill step finds it in every store.
    pub coast: Vec<u8>,
    /// ★ THE LAKES' RECORD (ruling B121; [`LakeRecord`]): each node under a lake's water at the present, in node order —
    /// stored and folded into the digest, never shipped in a tile (the planet's shard reads it).
    pub lakes: Vec<LakeRecord>,
    /// ★ THE ROCK RECORD (the world move's S2; rulings B232, B259; [`crate::structure`]): ONE CODED BLOCK PER ROW TILE in
    /// [`Artifact::tile_index`] order — every node's cover base and preserved formations, a belt node's words —, or EMPTY for
    /// a world solved without the column (every world before GENERATOR 30). It rides after the tile's rows on the one tile
    /// path and is folded into the digest after the lakes' record (an empty record folds nothing: an older world's digest
    /// is unchanged).
    pub structure: Vec<Vec<u8>>,
}

/// The bytes a coast mask of `nodes` fine nodes takes: a two-bit side word each, rounded up.
#[must_use]
pub fn coast_bytes(nodes: usize) -> usize {
    nodes.div_ceil(4)
}

/// ★ WHICH SIDE OF WHICH WATER A NODE STANDS ON (2026-09-23, ruling W16). Three words for water:
/// a node over its water is LAND; one under the SEA takes the body's own sea level; one under a
/// LAKE takes that lake's own level, which stands anywhere between the sea and a mountain pass.
///
/// ★ THE FOURTH WORD, THE POCKET (2026-09-25, ruling B7 item 1: *"an inland pocket is a closed
/// basin, not the sea"*). A DRY node whose ground stands UNDER the sea's level is the floor of a
/// closed basin that no path joins to the ocean. It is its own word, so a reader names it from the
/// node itself — never from a stencil whose width follows the pyramid level.
///
/// ★ SINCE RULING B22 (2026-09-28) NO COLUMN READS THE WORD: the shore law that read it is
/// removed. The word stays the mask's stored side, for the one-volume fill step.
///
/// **Example.** A pilot flies north from the belt. The shore under her is [`Side::Sea`]; the tarn
/// in the pass she crosses is [`Side::Lake`] at 2 100 m, and its water stands two kilometres over
/// the sea she just left. Behind a one-node ridge on the coast, a salt pan 2 km under the sea's
/// level is [`Side::Pocket`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The node stands OVER its own water.
    Land,
    /// The node stands at or under THE SEA.
    Sea,
    /// The node stands at or under A LAKE, at that lake's own level.
    Lake,
    /// ★ The node stands DRY and UNDER THE SEA'S LEVEL: the floor of an inland pocket, where no
    /// water stands (2026-09-25, ruling B7 item 1).
    Pocket,
}

impl Side {
    /// Whether the node stands at or under water at all — the sea and a lake alike. A pocket's
    /// floor is dry.
    #[must_use]
    pub fn wet(self) -> bool {
        matches!(self, Side::Sea | Side::Lake)
    }
}

/// ★ ONE NODE'S SIDE WORD out of a coast mask: `None` where the mask is too short to say (a mask
/// that never arrived, a node past the lattice). A reader NEVER guesses a side.
#[must_use]
pub fn coast_side(mask: &[u8], node: u32) -> Option<Side> {
    let byte = *mask.get(node as usize / 4)?;
    let shift = 2 * (node % 4);
    Some(side_of_word(byte >> shift & 3))
}

/// The side a two-bit mask word names: 0 land, 1 the sea, 2 a pocket's dry floor, 3 a lake.
fn side_of_word(word: u8) -> Side {
    match word {
        0 => Side::Land,
        1 => Side::Sea,
        2 => Side::Pocket,
        _ => Side::Lake,
    }
}

/// ★ THE ONE RULE A NODE'S SIDE WORD IS WRITTEN WITH (2026-09-25, ruling B7 item 1): the facies'
/// own word ([`coast_word`]: land 0, the sea 1, a lake 3), and 2 — A POCKET'S FLOOR — for a DRY
/// node whose row stands UNDER the sea's level. The mask is written with it and every row reader
/// reads with it ([`side_of_row`]), so a host that holds the mask and a host that holds the tile
/// name one side for one node.
///
/// The compare is on the ROW'S OWN WHOLE METRES against the artifact's own sea
/// ([`Artifact::sea_m`]), strict: a dry node whose metre is under the sea's metre stands under the
/// level, and since the sea's facies is the CONNECTED ocean, no path joins it to the ocean — it is
/// a pocket (`land::ocean_mask`). A dry node within the metre of the sea's level reads LAND, which
/// is the word it had before. A dry body's sea is [`DRY_M`], under every row, so a dry body has no
/// pocket.
///
/// **Example.** The salt pan behind the belt's coast stands at −1 400 m against a sea at 3 591 m,
/// with no water in it: word 2. The ridge beside it at 3 640 m: word 0.
#[must_use]
pub fn side_word(facies: u8, z_m: i16, sea_m: i16) -> u8 {
    let word = coast_word(facies);
    if (word == 0) & (z_m < sea_m) { 2 } else { word }
}

/// The two bits the FACIES alone give a node's side: the wet bit, then the lake bit. The mask's
/// own word is [`side_word`], which adds the pocket.
#[must_use]
pub fn coast_word(facies: u8) -> u8 {
    if facies & crate::solve::FACIES_LAKE != 0 {
        3
    } else if facies & crate::solve::FACIES_SEA != 0 {
        1
    } else {
        0
    }
}

/// ★ THE COAST COUNTS — THE WET FRACTION UNDER A CELL, AT EVERY RUNG (2026-09-22; the owner, from
/// 41 000 km: *"the globe shows squares of water on the land"*; ruling W15). The mask states one
/// bit per FINE node. A cell at a far rung covers MANY fine nodes — 262 km against 8 192 m at rung
/// 18, about a thousand of them — and reading the ONE node nearest the cell's centre lets one node
/// in a thousand paint the whole cell: a checkerboard of sea over the land, and a different centre
/// node at each rung, so the same ground flipped side at every ring swap.
///
/// ★ SINCE RULING B22 (2026-09-28) NO COLUMN READS THE COUNTS: the side read that asked for them
/// is removed with the shore law. They stay the mask's own fold — the client still folds them when
/// a mask arrives — for the one-volume fill step.
///
/// Level `k` (from 1) holds, per coarse node of `2^k × 2^k` fine nodes on each face, HOW MANY of
/// those fine nodes are wet. A parent's count is the SUM of its four children's, so a coarse cell
/// shows the side most of its ground stands on and a finer rung refines that edge without ever
/// contradicting it.
///
/// ★ THE WORD IS `u32`, AND THAT IS THE BOUND: a level-`k` count is at most `4^k`, and a lattice
/// halves at most eleven times ([`crate::macro_lattice::MACRO_EDGE_CEILING`] is 2 048 = 2¹¹), so
/// the largest count a body can hold is 4¹¹ = 4 194 304 — past a `u16`. On the home planet: six
/// levels, 2 957 613 coarse nodes (MEASURED); three words each since the pocket's count joined
/// (2026-09-25), 35.5 MB (ARITH: 2 957 613 × 12 bytes).
///
/// ★ THE POCKET IS COUNTED TOO (2026-09-25, ruling B7 item 1): how many of the block's fine nodes
/// are a pocket's dry floor ([`Side::Pocket`]), so a far cell names a pocket by the SAME footprint
/// rule a near cell names its own node — the side is a fact of the ground under the cell at every
/// rung, never of a stencil whose width follows the level.
///
/// The counts are DERIVED, never shipped: the server folds them from its artifact and the client
/// folds them from the mask when the mask lands, so no byte crosses the wire and the artifact's
/// digest does not move.
///
/// **Example.** A hull at 41 000 km draws the belt at rung 18. One of its cells covers 1 024 fine
/// nodes, 300 of them sea: the count says 300, and `300 · 2 < 1 024`, so the cell is LAND — as the
/// ground under it mostly is. The rung below splits that cell in four; the quarter that holds the
/// bay counts 200 of its 256 nodes wet and stands SEA, so the bay opens as the ring sweeps in and
/// the land around it never flips.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoastCounts {
    /// The FINE lattice's edge, the one the mask is indexed on.
    edge: u32,
    /// `levels[k − 1]` holds `6 · (edge >> k)²` count WORDS in the coarse lattice's node order:
    /// how many of the block's fine nodes are WET, how many of those wet ones are a LAKE, and how
    /// many of the DRY ones are a POCKET's floor.
    levels: Vec<Vec<[u32; 3]>>,
}

impl CoastCounts {
    /// ★ THE FOLD, once per body, from the mask alone: level 1 counts the mask's own words four at
    /// a time, and each level above sums its four children. The walk is `O(nodes)` over the whole
    /// pyramid (11.8 million adds on the home planet), integer, and the same on every host.
    #[must_use]
    pub fn of(mask: &[u8], edge: u32) -> CoastCounts {
        let mut levels: Vec<Vec<[u32; 3]>> = Vec::new();
        let mut below_edge = edge;
        let mut k = 1u32;
        while let Some(coarse) = halved(edge, k) {
            let mut level = vec![[0u32; 3]; 6 * (coarse as usize) * (coarse as usize)];
            for face in 0..6u32 {
                for j in 0..below_edge {
                    for i in 0..below_edge {
                        let up = ((face * coarse + (j >> 1)) * coarse + (i >> 1)) as usize;
                        let node = ((face * below_edge + j) * below_edge + i) as usize;
                        let child = match levels.last() {
                            Some(below) => below[node],
                            None => match coast_side(mask, node as u32) {
                                Some(Side::Sea) => [1, 0, 0],
                                Some(Side::Lake) => [1, 1, 0],
                                Some(Side::Pocket) => [0, 0, 1],
                                _ => [0, 0, 0],
                            },
                        };
                        level[up][0] += child[0];
                        level[up][1] += child[1];
                        level[up][2] += child[2];
                    }
                }
            }
            levels.push(level);
            below_edge = coarse;
            k += 1;
        }
        CoastCounts { edge, levels }
    }

    /// How many levels the counts hold: how many times the lattice's edge halves.
    #[must_use]
    pub fn levels(&self) -> u32 {
        self.levels.len() as u32
    }

    /// The three counts under the level-`k` coarse node `(face, ci, cj)`; `None` past the levels or
    /// past the level's own lattice.
    fn words(&self, k: u32, face: Face, ci: u32, cj: u32) -> Option<[u32; 3]> {
        let level = self.levels.get(k.checked_sub(1)? as usize)?;
        let edge = halved(self.edge, k)?;
        if ci >= edge || cj >= edge {
            return None;
        }
        level
            .get((((u32::from(face.index()) * edge) + cj) * edge + ci) as usize)
            .copied()
    }

    /// The wet fine nodes under the level-`k` coarse node `(face, ci, cj)`, and how many of those
    /// are a LAKE; `None` past the levels or past the level's own lattice.
    #[must_use]
    pub fn count(&self, k: u32, face: Face, ci: u32, cj: u32) -> Option<(u32, u32)> {
        self.words(k, face, ci, cj).map(|w| (w[0], w[1]))
    }

    /// ★ The fine nodes under the level-`k` coarse node `(face, ci, cj)` that are a POCKET's dry
    /// floor (2026-09-25, ruling B7 item 1); `None` where [`CoastCounts::count`] is `None`.
    #[must_use]
    pub fn pockets(&self, k: u32, face: Face, ci: u32, cj: u32) -> Option<u32> {
        self.words(k, face, ci, cj).map(|w| w[2])
    }

    /// ★ THE SIDE OF ONE COARSE NODE: WET WHERE AT LEAST HALF ITS FINE NODES ARE WET, and then a
    /// LAKE where at least half of the WET ones are a lake. The compare is on whole counts —
    /// `wet · 2 ≥ 4^k`, then `lake · 2 ≥ wet` — so no host divides and no host rounds.
    ///
    /// ★ A TIE IS WET, stated: half a cell of sea reads as sea, which keeps a strait open from
    /// orbit instead of closing it into a land bridge that the next rung cuts again. ★ AND A TIE
    /// BETWEEN THE TWO WATERS IS A LAKE, stated (2026-09-23, ruling W16): a cell half lake and half
    /// sea stands at a river's mouth, and a lake's level is the higher of the two, so reading it as
    /// a lake leaves the ground UNDER water at the cell's own edge instead of over it.
    ///
    /// ★ A DRY CELL IS A POCKET where at least half of its DRY nodes are a pocket's floor
    /// (2026-09-25, ruling B7 item 1): `pocket · 2 ≥ 4^k − wet`. A TIE IS A POCKET, stated: a cell
    /// half basin floor and half rim is left where the solve put it, because a pocket has no water
    /// line to hold and a lift there raises the half that is a basin into a mesa.
    #[must_use]
    pub fn side(&self, k: u32, face: Face, ci: u32, cj: u32) -> Option<Side> {
        let [wet, lake, pocket] = self.words(k, face, ci, cj)?;
        let all = 1u64 << (2 * k);
        if u64::from(wet) * 2 < all {
            return Some(if u64::from(pocket) * 2 >= all - u64::from(wet) {
                Side::Pocket
            } else {
                Side::Land
            });
        }
        Some(if lake * 2 >= wet {
            Side::Lake
        } else {
            Side::Sea
        })
    }
}

/// The edge `k` levels up, or `None` where the edge does not halve that many times (the rule
/// [`crate::macro_lattice::MacroLattice::coarser`] states, on the number alone).
fn halved(edge: u32, k: u32) -> Option<u32> {
    let coarse = edge >> k;
    (coarse > 0 && (coarse << k) == edge).then_some(coarse)
}

/// One tile of rows: `TILE_EDGE` wide (the last tile of a face may be narrower), row-major from
/// the tile's origin `(tx · TILE_EDGE, ty · TILE_EDGE)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tile {
    pub face: u8,
    pub tx: u32,
    pub ty: u32,
    pub rows: Vec<Row>,
    /// ★ The tile's rock record block ([`crate::structure`]; S2), empty for a world without it.
    pub structure: Vec<u8>,
}

impl Tile {
    /// The rows as bytes, [`ROW_BYTES`] a row in order, then the rock record's block where the world holds one: the
    /// store's and the wire's one framing (a reader that knows the tile's node count splits them, [`Tile::split_bytes`]).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.rows.len() * ROW_BYTES + self.structure.len());
        for r in &self.rows {
            out.extend_from_slice(&r.to_bytes());
        }
        out.extend_from_slice(&self.structure);
        out
    }

    /// ★ A TILE'S BYTES SPLIT (S2): its `nodes` rows and the rock record's block after them (empty where the world holds
    /// none); `None` for bytes shorter than the rows.
    #[must_use]
    pub fn split_bytes(bytes: &[u8], nodes: usize) -> Option<(Vec<Row>, Vec<u8>)> {
        let (rows, block) = bytes.split_at_checked(nodes * ROW_BYTES)?;
        Some((Tile::rows_from_bytes(rows)?, block.to_vec()))
    }

    /// The rows back from bytes; `None` for a length that is not whole rows.
    #[must_use]
    pub fn rows_from_bytes(bytes: &[u8]) -> Option<Vec<Row>> {
        if !bytes.len().is_multiple_of(ROW_BYTES) {
            return None;
        }
        Some(
            bytes
                .chunks_exact(ROW_BYTES)
                .map(|c| {
                    let mut b = [0u8; ROW_BYTES];
                    b.copy_from_slice(c);
                    Row::from_bytes(b)
                })
                .collect(),
        )
    }
}

/// What a read needs: the eroded height of a node, or nothing where the reader holds no row yet;
/// and the pyramid LEVEL the field stands at (zero for the rows), so the read gathers on the
/// lattice that level is defined on.
pub trait ZField {
    fn z_m(&self, node: u32) -> Option<i16>;
    /// The pyramid level: zero for the rows, `k` for a level `k` coarser.
    fn level(&self) -> u32 {
        0
    }
    /// ★ THE WATER AND THE FACIES of a node (slice 8c stage C5): the row's water word (the sea's
    /// level, a lake's spill level, or [`DRY_M`]) and its facies bits where the field holds rows;
    /// `None` where it holds no such words (a level built with no water words). Every field states
    /// its own (2026-09-21: the pyramid level carries a word too, so no default is left). ★ Since
    /// ruling B22 (2026-09-28) no column reads it: it is the stored water's reader, for the
    /// one-volume fill step.
    fn water_facies(&self, node: u32) -> Option<(i16, u8)>;
    /// ★ THE ROCK PROVINCE of a node (slice 8d step 2): the row's province byte where the field
    /// holds rows; `None` where it holds none — a PYRAMID LEVEL answers `None`, because the far
    /// view draws no rock and the pyramid carries no province word. A column that reads `None`
    /// takes `crate::strata::DEFAULT_PROVINCE`.
    fn province(&self, node: u32) -> Option<u8>;
    /// ★ WHICH SIDE OF WHICH WATER A FINE NODE STANDS ON (2026-09-22, the coast mask; ruling W10;
    /// widened to the lake 2026-09-23, ruling W16): [`Side`], or `None` where this field cannot
    /// say. `node` is always a FINE (level-0) lattice node, whatever level the field itself stands
    /// at: a pyramid level answers from the coast mask it was given, never from its own means.
    /// ★ Since ruling B22 (2026-09-28) no column reads it: it is the stored mask's reader, for the
    /// one-volume fill step.
    ///
    /// **Example.** The headland on the belt's coast is LAND by its own fine word, whether the host
    /// holds the headland's tile or only the far view's level and the mask.
    fn water_side(&self, node: u32) -> Option<Side>;
    /// ★ THE FINE GROUND (B1 (g), [`crate::fine::read`]): the height a chunk at `draw_rung` draws at the centre of the
    /// cell `(i, j)` of `cell_rung` on `face`, from the finished 128 m tiles the field holds. A field with no fine book
    /// answers [`FineZ::Outside`], so today's read stands.
    ///
    /// **Example.** The client's field over the belt holds the belt's finished tiles: a rung-9 column there reads their
    /// 512 m means; the home moon's field holds none and reads its macro rows as before.
    fn fine_z(&self, _face: Face, _draw_rung: u8, _cell_rung: u8, _i: i32, _j: i32) -> FineZ {
        FineZ::Outside
    }
    /// ★ A BLOCK OF THE FINE GROUND (the speed work, 2026-10-23): [`Self::fine_z`] of the columns `(i0 + a, j0 + b)` of a
    /// rung on `face` for `a < w`, `b < h`, in rows, each one the column's own rung read twice — where EVERY one of them
    /// reads [`FineZ::Held`]; `None` otherwise, and the host reads the columns one by one. A field with no fine book
    /// holds none.
    fn fine_z_block(
        &self,
        _face: Face,
        _rung: u8,
        _first: (i32, i32),
        _size: (usize, usize),
    ) -> Option<Vec<Gi>> {
        None
    }
    /// ★ A BLOCK OF THE FINE WATER (the speed work, 2026-10-23): [`Self::fine_water`] of the columns `(i0 + a, j0 + b)` of
    /// a rung on `face`, as [`Self::fine_z_block`] reads their ground — where every one reads a held water; `None`
    /// otherwise, and the host reads the columns one by one.
    fn fine_water_block(
        &self,
        _face: Face,
        _rung: u8,
        _first: (i32, i32),
        _size: (usize, usize),
    ) -> Option<Vec<crate::fine::read::FineWater>> {
        None
    }
    /// ★ THE FINE WATER (slice W2, [`crate::fine::read::FineBook::water`]): the water's level and share a chunk at
    /// `draw_rung` reads at the centre of the cell `(i, j)` of `cell_rung` on `face`, from the finished tiles' water the
    /// field holds. A field with no fine book answers [`FineWater::Outside`], so the 8 km rule stands.
    fn fine_water(
        &self,
        _face: Face,
        _draw_rung: u8,
        _cell_rung: u8,
        _i: i32,
        _j: i32,
    ) -> FineWater {
        FineWater::Outside
    }
}

impl ZField for Artifact {
    fn z_m(&self, node: u32) -> Option<i16> {
        self.rows.get(node as usize).map(|r| r.z_m)
    }
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.rows
            .get(node as usize)
            .map(|r| (r.water_m, r.receiver_facies >> FACIES_SHIFT))
    }
    fn province(&self, node: u32) -> Option<u8> {
        self.rows.get(node as usize).map(|r| r.province)
    }
    /// The coast mask's own side word.
    fn water_side(&self, node: u32) -> Option<Side> {
        coast_side(&self.coast, node)
    }
}

/// A few nodes' rows, stated: the golden pin's `(z_m, water_m, facies, province)` for the fine
/// self-check chunks, and ★ THE BODY'S SEA (`Artifact::sea_m`, [`DRY_M`] for none; 2026-09-25,
/// ruling B7 item 1), which a row's side word reads to name a pocket's floor ([`side_of_row`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseRows(pub BTreeMap<u32, (i16, i16, u8, u8)>, pub i16);

impl Default for SparseRows {
    /// No rows, and no sea: a dry body's rows name no pocket.
    fn default() -> SparseRows {
        SparseRows(BTreeMap::new(), DRY_M)
    }
}

impl ZField for SparseRows {
    fn z_m(&self, node: u32) -> Option<i16> {
        self.0.get(&node).map(|r| r.0)
    }
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.0.get(&node).map(|r| (r.1, r.2))
    }
    fn province(&self, node: u32) -> Option<u8> {
        self.0.get(&node).map(|r| r.3)
    }
    /// The row's own side word, for a row this field holds; nothing for one it does not.
    fn water_side(&self, node: u32) -> Option<Side> {
        self.0.get(&node).map(|r| side_of_row(r.2, r.0, self.1))
    }
}

/// ★ THE CLIENT'S TILE CACHE: the tiles a realm has shipped, read by the chunk builder; a node whose
/// tile has not arrived reads nothing, and the builder keeps the coarser rung standing (ruling F9).
///
/// Each tile's rows sit behind an `Arc`, so a clone of the cache is a pointer bump per tile: the
/// client's core replaces the cache it shares with its builders on every tile that lands (four a
/// tick), and a copy of every row held would be megabytes a tick for a shape that never changes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TileCache {
    pub edge: u32,
    /// ★ THE BODY'S SEA (`Artifact::sea_m`, the head's `sea_m`; [`DRY_M`] for none; 2026-09-25,
    /// ruling B7 item 1): a held row's side word reads it to name a pocket's floor
    /// ([`side_of_row`]), exactly as the mask was written.
    pub sea_m: i16,
    tiles: BTreeMap<(u8, u32, u32), std::sync::Arc<[Row]>>,
    /// ★ Each held tile's rock record block (S2), where its world holds one.
    structure: BTreeMap<(u8, u32, u32), std::sync::Arc<[u8]>>,
}

impl TileCache {
    /// An empty cache for a lattice of `edge` nodes a side, on a body with no sea (see
    /// [`TileCache::with_sea`]).
    #[must_use]
    pub fn new(edge: u32) -> TileCache {
        TileCache {
            edge,
            sea_m: DRY_M,
            tiles: BTreeMap::new(),
            structure: BTreeMap::new(),
        }
    }

    /// The same cache on a body whose sea stands at `sea_m` whole metres ([`DRY_M`] for none): the
    /// head states it, and a row's side word reads it.
    #[must_use]
    pub fn with_sea(mut self, sea_m: i16) -> TileCache {
        self.sea_m = sea_m;
        self
    }

    /// Keep a tile the realm shipped (a later tile with the same key replaces the earlier).
    pub fn apply(&mut self, tile: Tile) {
        let key = (tile.face, tile.tx, tile.ty);
        if tile.structure.is_empty() {
            self.structure.remove(&key);
        } else {
            self.structure.insert(key, tile.structure.into());
        }
        self.tiles.insert(key, tile.rows.into());
    }

    /// ★ A HELD TILE'S ROCK RECORD (S2): its columns decoded over its rows ([`crate::structure::decode_tile`]), in the tile's
    /// row order; `None` where the cache holds no such tile, its world no record, or the block does not decode.
    #[must_use]
    pub fn columns(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<crate::structure::NodeColumn>> {
        let rows = self.tiles.get(&(face, tx, ty))?;
        let block = self.structure.get(&(face, tx, ty))?;
        let z_m: Vec<i16> = rows.iter().map(|r| r.z_m).collect();
        let w = tile_width(self.edge, tx) as usize;
        crate::structure::decode_tile(block, &z_m, w, rows.len() / w.max(1))
    }

    /// ★ A HELD TILE'S RECORD FOR THE OUTCROP RULE (S4): its rows' heights and provinces and its decoded columns, in the
    /// tile's row order ([`crate::structure::TileRecord`]); `None` as [`TileCache::columns`].
    #[must_use]
    pub fn record(&self, face: u8, tx: u32, ty: u32) -> Option<crate::structure::TileRecord> {
        let rows = self.tiles.get(&(face, tx, ty))?;
        Some((
            rows.iter().map(|r| (r.z_m, r.province)).collect(),
            self.columns(face, tx, ty)?,
        ))
    }

    /// Whether the cache holds a tile.
    #[must_use]
    pub fn holds(&self, face: u8, tx: u32, ty: u32) -> bool {
        self.tiles.contains_key(&(face, tx, ty))
    }

    /// Every tile the cache holds, by its `(face, tx, ty)` (2026-09-22: the dev state lists them, so
    /// a chunk's missing tile can be held against what the book really has).
    pub fn tile_ids(&self) -> impl Iterator<Item = (u8, u32, u32)> + '_ {
        self.tiles.keys().copied()
    }

    /// Whether the cache holds every tile in `tiles` — what a chunk's build asks before it starts.
    #[must_use]
    pub fn holds_all(&self, tiles: &BTreeSet<(u8, u32, u32)>) -> bool {
        tiles.iter().all(|&(f, tx, ty)| self.holds(f, tx, ty))
    }

    /// How many tiles the cache holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Whether the cache holds no tile.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// The row of a node, if its tile is here.
    #[must_use]
    pub fn row(&self, node: u32) -> Option<Row> {
        let per_face = self.edge * self.edge;
        let rest = node % per_face;
        let (i, j) = (rest % self.edge, rest / self.edge);
        let (face, tx, ty) = tile_of_node(self.edge, node);
        let rows = self.tiles.get(&(face, tx, ty))?;
        let width = tile_width(self.edge, tx);
        rows.get(((j - ty * TILE_EDGE) * width + (i - tx * TILE_EDGE)) as usize)
            .copied()
    }
}

impl ZField for TileCache {
    fn z_m(&self, node: u32) -> Option<i16> {
        self.row(node).map(|r| r.z_m)
    }
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.row(node)
            .map(|r| (r.water_m, r.receiver_facies >> FACIES_SHIFT))
    }
    fn province(&self, node: u32) -> Option<u8> {
        self.row(node).map(|r| r.province)
    }
    /// The held row's own side word — the very word the mask carries, so a host reading tiles
    /// and a host reading the mask name one side for one node.
    fn water_side(&self, node: u32) -> Option<Side> {
        self.row(node)
            .map(|r| side_of_row(r.receiver_facies >> FACIES_SHIFT, r.z_m, self.sea_m))
    }
}

/// ★ A ROW'S OWN SIDE, from its facies bits, its own height and the body's sea ([`side_word`]):
/// the ONE rule the mask is written with, so a host reading tiles and a host reading the mask can
/// never name two sides for one node.
#[must_use]
pub fn side_of_row(facies: u8, z_m: i16, sea_m: i16) -> Side {
    side_of_word(side_word(facies, z_m, sea_m))
}

/// ★ A PYRAMID LEVEL AS A FIELD (the far view, 03 §9): level `k` of the pyramid over the lattice
/// `k` levels coarser, so a chunk at a rung whose cell is many macro nodes wide reads the mean
/// heights the level holds — the same Catmull-Rom on the coarser lattice — and needs no tile. The
/// client holds the pyramid from the surface's window and draws the globe from orbit with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyramidField {
    /// The level, from 1.
    pub level: u32,
    /// The level's heights, whole metres, in the coarser lattice's node order.
    pub z_m: Vec<i16>,
    /// The level's water words (`Artifact::pyramid_water`), the same order; EMPTY for a level
    /// that carries none, whose columns read the body's sea alone.
    pub water_m: Vec<i16>,
    /// ★ THE COAST MASK (2026-09-22, ruling W10): the artifact's OWN fine-node mask
    /// ([`Artifact::coast`]), shared by pointer with every other level, or `None` for a level
    /// assembled with no mask — every level a client assembles since ruling B22, because the shard
    /// ships no mask. It is indexed by FINE node, never by this level's own node.
    pub coast: Option<std::sync::Arc<[u8]>>,
    /// ★ THE COAST COUNTS (2026-09-22, ruling W15): the body's own wet-node counts, folded from
    /// the mask once and shared by pointer with every other level, or `None` for a level with no
    /// mask. No column reads them since ruling B22 (2026-09-28); they stay for the one-volume fill
    /// step.
    pub counts: Option<std::sync::Arc<CoastCounts>>,
}

impl ZField for PyramidField {
    fn z_m(&self, node: u32) -> Option<i16> {
        self.z_m.get(node as usize).copied()
    }

    fn level(&self) -> u32 {
        self.level
    }

    /// The level's water word, with no facies (a coarse node marks no coast).
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.water_m.get(node as usize).map(|w| (*w, 0))
    }

    /// ★ NO PROVINCE ON A PYRAMID LEVEL (slice 8d step 2). The far view draws no rock: a chunk
    /// whose cell is many macro nodes wide never shows a bed, so folding a province word up the
    /// pyramid would carry bytes nobody reads. A column at such a rung takes the stated default.
    fn province(&self, _node: u32) -> Option<u8> {
        None
    }

    /// The coast mask's side word where this level holds the mask, nothing where it does not.
    fn water_side(&self, node: u32) -> Option<Side> {
        coast_side(self.coast.as_deref()?, node)
    }
}

impl PyramidField {
    /// Level `k` of an artifact's pyramid, or `None` past its levels. `counts` is the body's own
    /// coast counts ([`Artifact::coast_counts`]), folded ONCE per body and shared by pointer with
    /// every other level: a host that built six levels holds one fold, not six.
    #[must_use]
    pub fn of(
        artifact: &Artifact,
        level: u32,
        counts: &std::sync::Arc<CoastCounts>,
    ) -> Option<PyramidField> {
        artifact
            .pyramid
            .get(level.checked_sub(1)? as usize)
            .map(|z| PyramidField {
                level,
                z_m: z.clone(),
                water_m: artifact
                    .pyramid_water
                    .get(level as usize - 1)
                    .cloned()
                    .unwrap_or_default(),
                // The artifact's own fine-node mask, so this level reads the side the rows state.
                coast: Some(artifact.coast.clone().into()),
                counts: Some(std::sync::Arc::clone(counts)),
            })
    }

    /// ★ THE LEVEL A RUNG READS: the coarsest level whose node is no wider than the rung's chunk
    /// (a chunk is [`crate::chunk::CHUNK_EDGE`] cells), so a chunk always spans several of the
    /// level's nodes; zero (the rows themselves) where the rung's chunk is under two macro nodes.
    #[must_use]
    pub fn level_for(lattice: &MacroLattice, levels: u32, rung: u8) -> u32 {
        let chunk_cells = (crate::chunk::CHUNK_EDGE as u64) << rung;
        let node_cells = u64::from(lattice.cells_per_node);
        // The rows, through the tiles, for a chunk narrower than four nodes: the occupant's own
        // rungs, where the tiles under the boots are shipped.
        if levels == 0 || node_cells * 4 > chunk_cells {
            return 0;
        }
        // ★ THE FINEST LEVEL WHOSE NODE IS AT LEAST THE CELL (the far-view ship's first flights,
        // 2026-09-20). The rule before this took the COARSEST level with four nodes across the
        // chunk, so a rung-14 chunk of 16 km cells read 262 km nodes, every rung read another
        // level, and the owner saw the coast redraw itself at each rung swap and a globe of blobs
        // from orbit. A cell can show a node no finer than itself; a coarser node than the cell
        // throws away what the pyramid holds. Rungs 10 to 14 on the home planet read level 1
        // (16 km nodes) alike, so a swap between them moves no coast; each rung above climbs one.
        let cell = 1u64 << rung;
        let mut level = 1u32;
        let mut node = node_cells << 1;
        while level < levels && node < cell {
            level += 1;
            node <<= 1;
        }
        level
    }
}

/// ★ THE RING RULES, ONE HOME (2026-09-20): the distance at which one cell of `rung` stands one
/// pixel high in the reference view (`cell_m(rung) / pixel`), which is where the client's ladder
/// hands a rung to the next; and the smooth-sphere horizon from `altitude_m` over a body of
/// `radius_m`. The client's ladder read these from its own module and the shard had no copy, so
/// the shard shipped tiles by the occupant's INTEREST SIDE — 76 m for a standing dot, ONE tile —
/// while the client asked the fine rungs out to 445 km. MEASURED on a 40 s leg from 20 km: one
/// tile received, 730 chunks wanted under drawn ground and missing, 2.2 million requests refused
/// for a field not whole, 598 chunks revealed on the way down. Both hosts now read one rule.
/// `pixel_rad` is the reference view's pixel (the drawable floor), which lives beside the view in
/// `vd_core` and is passed in: this crate names nothing above the recipe and the leaf.
#[must_use]
pub fn switch_m(rung: u8, pixel_rad: f64) -> f64 {
    f64::from(vd_seed::ladder::cell_m(rung)) / pixel_rad
}

/// The smooth-sphere horizon of an eye `altitude_m` over a sphere of `radius_m`, in metres.
#[must_use]
pub fn horizon_m(radius_m: f64, altitude_m: f64) -> f64 {
    let h = if altitude_m > 0.0 { altitude_m } else { 0.0 };
    (2.0 * radius_m * h + h * h).sqrt()
}

/// ★ THE LADDER'S OUTER EDGE, ONE HOME (2026-09-21, the far ring's tiles): the client's ladder asks a
/// rung out to `HYSTERESIS_OUT` of its switch distance (the crossfade band's outer edge, ruling
/// D8-2) widened by `ASK_SLACK` where the bounded ask slides. The shard and the gateway ship tiles
/// to the same edge, so no chunk the ladder asks for ever waits on a tile nobody sends. MEASURED
/// before this: about 23 rung-9 chunks past the horizon asked for one tile for the whole coast leg,
/// because the reach stopped at the horizon while the ladder's skyline admits the peaks past it.
/// The client reads these constants from here (`vd_client::ladder_view`).
pub const ASK_HYSTERESIS_OUT: f64 = 1.1;
/// The bounded ask's slack over the outer edge (its derivation and assertions stand in the ladder).
pub const ASK_SLACK: f64 = 0.17;

/// ★ HOW FAR THE GROUND CAN BE SEEN from `altitude_m` over a body of `radius_m` whose ground rises
/// up to `relief_m` over the radius: the smooth horizon plus the horizon a peak of the relief stands
/// over — the same reach the ladder's skyline admits columns by. One home for the ladder, the shard
/// and the gateway.
#[must_use]
pub fn reach_m(radius_m: f64, altitude_m: f64, relief_m: f64) -> f64 {
    horizon_m(radius_m, altitude_m) + horizon_m(radius_m, relief_m)
}

/// ★ THE SWITCH DISTANCE FLOOR, ONE HOME (ruling T7 rule 3; ONE home since ruling W17): a handover
/// whose step is `step_m` may not happen nearer than `step_m / (2 · pixel_rad)`, because the
/// ladder's own tolerance at a handover distance `D` is ONE CELL of the rung that takes over,
/// which is `2 · D · pixel_rad` metres. The client's ladder read this from its own module and the
/// shard had no copy, so a client that pushed a rung's ring out for its step waited for tiles the
/// shard did not ship. Both hosts now read one rule, exactly as they do for [`switch_m`].
#[must_use]
pub fn switch_floor_m(step_m: f64, pixel_rad: f64) -> f64 {
    if step_m > 0.0 {
        step_m / (2.0 * pixel_rad)
    } else {
        0.0
    }
}

/// ★ THE FINEST RUNG THAT READS THE ROWS — the rung whose TILES a shard ships, named so that both
/// hosts can ask the same rung what its handover costs (ruling W17).
#[must_use]
pub fn tile_rung(lattice: &MacroLattice, levels: u32, top_rung: u8) -> u8 {
    let mut rung = 0u8;
    while rung < top_rung && PyramidField::level_for(lattice, levels, rung + 1) == 0 {
        rung += 1;
    }
    rung
}

/// ★ THE FIELD'S OWN STEP AT A HANDOVER, in metres (2026-09-23, ruling W17; the owner, after W16:
/// *"for some of the far-view rungs the change is still visible — not for close or very far
/// view"*).
///
/// **THE DEFECT THIS ANSWERS, with its number.** A rung reads the artifact's ROWS or a PYRAMID
/// LEVEL, and a level's node is the MEAN OF FOUR of the level under it. On the home planet rungs 0
/// to 9 read the rows and rungs 10 to 14 read level 1, so at the 9 → 10 swap — and at no other
/// swap a hull pilot can see — the ground is read from a field twice as coarse. MEASURED through
/// the shipped reader (`vd-bins/examples/rung_swap`, 9 600 directions a pair): the surface moves
/// by up to **1 442.5 m, which is 1.41 CELLS of the rung that takes over and 2.82 PIXELS at the
/// distance the swap happens**, against the ladder's own tolerance of ONE cell (two pixels). Every
/// other pair of the home planet stands inside it — the worst of the rest is 0.62 cells at 8 → 9.
/// And the ladder did not know: [`crate::BodyDefinition::step_bound_m`] reads the OCTAVE TABLE
/// alone, which is exact where both rungs read one field (319.4 m stated against 318.5 m measured
/// at 8 → 9) and silent about the level's own fold (897.7 m stated against 1 442.5 m measured at
/// 9 → 10). So ruling T7's rule 2 (the band's widening) and rule 3 (the switch's floor) both
/// answered ONE and slept at the only swap that needed them.
///
/// **THE LAW, and NOTHING NEW CROSSES A REALM BOUNDARY (SL6).** A fold takes FOUR nodes to ONE, so
/// the coarse level states a height for the CENTRE of a square one node wide, while each child's
/// own height stands at `node / (2·√2)` from that centre — the distance from a parent node's
/// centre to a child node's, a quarter of a node in each axis. The two therefore differ by the
/// FIELD'S OWN SLOPE over that distance. The body already states that slope —
/// [`crate::BodyDefinition::slope_ref`], the first fine octave's own RMS slope, which every host
/// holds in the charter — and the lattice states the node. So the step is
/// `slope_ref · node_m / (2·√2)` for each level the swap crosses, and zero where both rungs read
/// one level. No number is drawn (ruling T9) and no host is told anything it did not already hold.
///
/// **AND IT IS A BOUND, MEASURED.** On the home planet the law states 722.0 m at the rows →
/// level-1 swap, against a measured field contribution of 544.8 m (the whole step 1 442.5 m less
/// the octave table's own 897.7 m): the law stands over the measurement by a third, which is what
/// a bound must do.
///
/// **Example.** The pilot's hull stands 150 km over the belt. The ring where metre-and-a-half
/// cells hand the ground to three-metre cells stood 445 km out, and the ground slid 1.4 km as she
/// flew through it. Now the rows keep that ring out to 627 km, where the same slide is one cell of
/// the rung that takes over, and the crossfade band that pays it off is 1.41 times as wide.
#[must_use]
pub fn field_step_m(
    body: &crate::body::BodyDefinition,
    lattice: &MacroLattice,
    levels: u32,
    rung: u8,
) -> f64 {
    let here = PyramidField::level_for(lattice, levels, rung);
    let next = PyramidField::level_for(lattice, levels, rung.saturating_add(1));
    let slope = crate::units::share_of_q28(body.slope_ref());
    let mut step = 0.0;
    let mut level = here + 1;
    while level <= next {
        // A level the lattice cannot halve to adds nothing (the pyramid never holds one).
        step += lattice.coarser(level).map_or(0.0, |coarse| {
            slope * coarse.node_m() / (2.0 * std::f64::consts::SQRT_2)
        });
        level += 1;
    }
    step
}

/// ★ THE EYE'S HEIGHT over the ground it stands on, in metres, ONE HOME (2026-10-01; it lived in
/// the client's ladder until the tile reach needed it on the shard): the pilot camera lifts the eye
/// by this over the avatar's feet (the harness's own offset reads it), and it is THE FLOOR of the
/// eye's altitude wherever a ring is read from it (slice 8 step 6, D-TERRAIN-5 item 12): an eye
/// that the drawn ground stands above — in a dip the mesh cuts under the field, in a cave, for the
/// frame of a hard landing — wants what an eye standing on that ground wants, never a zero
/// horizon's set. MEASURED before the floor (M8-1's first run): 1 930 chunks wanted on a walk from
/// an eye the field stood over, the horizon zero and every column past it a skyline candidate.
pub const EYE_HEIGHT_M: f64 = 1.6;

/// The altitude a ring is read from: the eye's height over the ground under it, never under the
/// eye's own height ([`EYE_HEIGHT_M`]). One rule for the client's ladder and the shard's tiles.
#[must_use]
pub fn floored_altitude_m(altitude_m: f64) -> f64 {
    // The comparison is written out: `f64::max` is disallowed here (SL10 clause 4).
    if altitude_m > EYE_HEIGHT_M {
        altitude_m
    } else {
        EYE_HEIGHT_M
    }
}

/// The finest tile-reading rung's ask ring before the stencil's margin: the tier rule's own switch
/// distance, never nearer than the floor the handover's own step sets, at the band's outer edge
/// with the ask's slack.
fn asked_ring_m(
    lattice: &MacroLattice,
    levels: u32,
    top_rung: u8,
    pixel_rad: f64,
    step_m: f64,
) -> f64 {
    rung_ask_m(tile_rung(lattice, levels, top_rung), pixel_rad, step_m)
}

/// ★ A RUNG'S ASK EDGE, ONE HOME (ruling W17; the fine tiles too since 2026-10-18): the ring the client asks the rung
/// out to — the tier rule's own switch distance, never nearer than the floor the rung's handover step sets (ruling T7
/// rule 3), at the band's outer edge with the ask's slack. `step_m` is that step ([`handover_step_m`]); a caller that
/// states zero gets the ladder every flight before W17 flew.
///
/// **Example.** On the home planet rung 9 hands the ground to the 8 km field's first pyramid level with a step of
/// 1 620 m, so it switches at 704 km, not at the 445 km its 512 m cell alone sets, and the client asks it out to 906 km.
#[must_use]
pub fn rung_ask_m(rung: u8, pixel_rad: f64, step_m: f64) -> f64 {
    let tier = switch_m(rung, pixel_rad);
    let floor = switch_floor_m(step_m, pixel_rad);
    // The comparison is written out: `f64::max` is disallowed here (SL10 clause 4).
    let at = if floor > tier { floor } else { tier };
    at * ASK_HYSTERESIS_OUT * (1.0 + ASK_SLACK)
}

/// ★ THE STEP A RUNG'S HANDOVER MAKES, ONE HOME (ruling T7, W17): the octaves the coarser rung drops
/// ([`crate::BodyDefinition::step_bound_m`]) plus the field's own step where its level changes under them
/// ([`field_step_m`]). The client's ladder, the shard and the gateway read this one number for a rung's ask edge.
///
/// **Example.** The home planet's rung 9 → 10 handover: 1 620 m, nearly all of it the rows handing the ground to
/// pyramid level 1.
#[must_use]
pub fn handover_step_m(
    body: &crate::body::BodyDefinition,
    lattice: &MacroLattice,
    levels: u32,
    rung: u8,
) -> f64 {
    body.step_bound_m(rung) + field_step_m(body, lattice, levels, rung)
}

/// ★ HOW MANY PYRAMID LEVELS AN ARTIFACT OF THIS LATTICE FOLDS: every level the lattice can halve to — the solve's own
/// fold ([`Artifact::of`]'s pyramid), so a host that holds no head reads the same count.
#[must_use]
pub fn pyramid_levels(lattice: &MacroLattice) -> u32 {
    let mut levels = 0u32;
    while lattice.coarser(levels + 1).is_some() {
        levels += 1;
    }
    levels
}

/// ★ THE WHOLE TILE RING, NO HORIZON (2026-10-01): the finest tile-reading rung's ask ring and the
/// stencil's two nodes — the farthest the tiles of ANY eye can reach, whatever ground it stands
/// over. A host that cannot read the ground under the eye serves within this: the gateway relays
/// the tiles undecoded, so it serves a session every cached tile within this ring, which holds every
/// tile [`tile_reach_m`] names over any ground. **Example.** A hull pilot flies low over the dry sea
/// floor of the home planet: the gateway serves the tiles out to the rung-9 ring, a little past the
/// distance the pilot's own horizon over that floor asks.
#[must_use]
pub fn tile_ring_m(
    lattice: &MacroLattice,
    levels: u32,
    top_rung: u8,
    pixel_rad: f64,
    step_m: f64,
) -> f64 {
    asked_ring_m(lattice, levels, top_rung, pixel_rad, step_m)
        + ring_margin_m(lattice, levels, top_rung)
}

/// ★ HOW FAR THE TILES MUST REACH under an eye standing `radial_m` from the body's centre over
/// ground at `ground_m` from the centre (the radius of the drawn ground along the eye's direction):
/// the finest rung that reads the rows (the tiles) is wanted out to the ladder's OUTER EDGE for it
/// (`ASK_HYSTERESIS_OUT` and `ASK_SLACK` over its switch distance), bounded by how far the ground
/// can be seen ([`reach_m`]: the horizon from the eye's floored height over that ground, plus the
/// relief's own), and the sixteen-node stencil of the last chunk reaches two nodes past that. A
/// shard ships the tiles within this of the occupant's direction, so the client's fine rungs never
/// wait on a tile the shard did not send.
///
/// ★ OVER THE GROUND THE CLIENT READS (2026-10-01): since 2026-09-24 the client's ladder reads the
/// eye's height over the SOLVED ground under it (`vd_client::chunks::drawn_surface_m`), and this
/// read it over the body's radius, so the two rings parted wherever the solved ground stands far
/// from the radius. MEASURED at the picture gate's seam stand: the eye 863 m over the radius and
/// 3 283 m over the dry sea floor; the shard named 6 tiles, the client's chunks waited on 8 more for
/// as long as the pilot stood there, and the sky showed through a 3 km step. The shard now states
/// the ground its artifact holds under the occupant, the client's very ground.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "six of the eight name the body, its lattice and the eye over its ground, and the last \
              two are the reference view's pixel and the handover step the ring must cover; a \
              struct here would be a second home for numbers the callers already hold apart"
)]
pub fn tile_reach_m(
    lattice: &MacroLattice,
    levels: u32,
    top_rung: u8,
    ground_m: f64,
    relief_m: f64,
    radial_m: f64,
    pixel_rad: f64,
    step_m: f64,
) -> f64 {
    let asked = asked_ring_m(lattice, levels, top_rung, pixel_rad, step_m);
    let margin = ring_margin_m(lattice, levels, top_rung);
    tile_reach_asked_m((asked, margin), ground_m, relief_m, radial_m)
}

/// [`tile_reach_m`] from the ring's two lengths, which a host reads once for a body (the ask ring of the finest rung that
/// reads the rows, and what the ring's last piece reads past it): one formula for the call and for `crate::fine::place`.
pub(crate) fn tile_reach_asked_m(
    (asked, margin): (f64, f64),
    ground_m: f64,
    relief_m: f64,
    radial_m: f64,
) -> f64 {
    let seen = reach_m(ground_m, floored_altitude_m(radial_m - ground_m), relief_m);
    (if seen < asked { seen } else { asked }) + margin
}

/// ★ THE TILE RING'S TWO LENGTHS ON A BODY, metres: the ask ring of the finest rung that reads the rows, and what the
/// ring's last piece reads past it ([`tile_ring_m`] is their sum, [`tile_reach_asked_m`] reads them apart).
pub(crate) fn tile_ring_of(
    body: &crate::body::BodyDefinition,
    lattice: &MacroLattice,
    levels: u32,
    pixel_rad: f64,
) -> (f64, f64) {
    let top_rung = body.ladder().rungs - 1;
    let rung = tile_rung(lattice, levels, top_rung);
    let step_m = handover_step_m(body, lattice, levels, rung);
    (
        asked_ring_m(lattice, levels, top_rung, pixel_rad, step_m),
        ring_margin_m(lattice, levels, top_rung),
    )
}

/// ★ WHAT A RING'S LAST PIECE READS PAST THE RING (2026-10-18): the client asks a piece of the finest tile-reading rung
/// when its column stands inside the ring, and the piece reads the rows across its whole width — one chunk of that rung
/// along its diagonal — and its sixteen-node stencil two nodes past that. MEASURED before (the stencil alone): 100 m over
/// the sea off the coast stand, rung-9 pieces 32 km wide at the ring's edge waited on the next 8 km tile for good, and the
/// login's loading screen with them.
fn ring_margin_m(lattice: &MacroLattice, levels: u32, top_rung: u8) -> f64 {
    let rung = tile_rung(lattice, levels, top_rung);
    let chunk_m = crate::chunk::CHUNK_EDGE as f64 * f64::from(vd_seed::ladder::cell_m(rung));
    chunk_m * std::f64::consts::SQRT_2 + 2.0 * lattice.node_m()
}

/// ★ HOW FAR THE FINE TILES MUST REACH (the fine ground's way in, B2) under an eye standing `radial_m` from the body's
/// centre over ground at `ground_m`: the coarsest rung that reads them (`top_rung`; rung 12 for the 128 m level, B83 item
/// 2) out to its own ask ring — the tier rule's switch distance at the ask's outer edge and slack, as [`tile_reach_m`]
/// reads the artifact's — bounded by how far the ground can be seen ([`reach_m`]); then ONE CHUNK OF THAT RUNG past it
/// along its diagonal (`chunk_m` the chunk's edge: a chunk at the ring's edge builds only once its coarser parents can,
/// and a parent stands up to one chunk's diagonal past its child) and `past_m` for what a chunk reads past its own cells
/// ([`fine_needs`] states its stencil, [`STENCIL_CELLS`] cells of the rung). The shard names the fine tiles whose cells
/// come within this of the occupant's direction, nearest first. MEASURED with the edge alone (2026-10-18, 30 km over the
/// coast stand): rung-11 pieces at the ring's edge waited on their rung-12 parents' tiles for good.
///
/// MEASURED before the chunk's span was added (the first window stand, 2026-10-12): the reach was the seen ring and one
/// tile (508 km); the rung-11 chunks at the ring's edge waited on rung-12 parents reading tiles 640–770 km out, never
/// named, so the coarse stand-ins over them never sank and the 8 km field stood over the solved valleys as flat sheets.
///
/// ★ THE ASK IS A DISTANCE FROM THE EYE (2026-10-12, ruling B87's first headless check): the ladder asks a rung's chunk
/// only within the rung's ask distance of the EYE, so over the ground the ring reaches only as far across as that distance
/// leaves past the eye's height over the tallest ground, `√(asked² − height²)`, and not at all when the eye stands higher
/// than the ask distance (`None`). MEASURED before (the rule read the ask distance along the ground alone): a pilot
/// aboard a hull on the home planet was also named thousands of a far planet's tiles, millions of kilometres off, which
/// its shard solved and the gateway served in the beat's budget while the pilot's own planet's tiles waited. `ground_m`
/// is the lowest ground's distance from the centre (the horizon), `top_m` the highest's (the eye's least height); a host
/// that reads no tile passes the band's ends, and its ring holds the client's.
///
/// ★ THE RUNG'S OWN ASK EDGE (2026-10-18; the login's loading screen that never went): the ask reads [`rung_ask_m`]
/// with the rung's handover step (`step_m`), as the client's ladder does. MEASURED before (the tier rule alone): the
/// client asked rung 9 out to 704 km × the band and slack (its handover pays the field's 1 620 m step), the shard named
/// the 128 m tiles only to 445 km × the same at rung 9's mean level, and from 30 km over the coast stand the rung-9
/// pieces between the two waited on the rough ground for good — and the loading screen with them.
///
/// **Example.** A pilot stands on the home planet's belt: the ground is seen to about 450 km (the horizon and the
/// tallest summit's own), so the shard names the 128 m tiles within about 770 km, nearest first; from 5 000 km up it
/// names none.
#[must_use]
pub fn fine_reach_m(
    top_rung: u8,
    ground: (f64, f64),
    relief_m: f64,
    radial_m: f64,
    pixel_rad: f64,
    margin: (f64, f64),
    step_m: f64,
) -> Option<f64> {
    let asked = rung_ask_m(top_rung, pixel_rad, step_m);
    fine_reach_asked_m(asked, ground, relief_m, radial_m, margin)
}

/// [`fine_reach_m`] from the rung's ask edge (`asked`, [`rung_ask_m`]), which a host reads once for a body and a rung: the
/// reach is the same formula wherever it is read ([`MeanAsk`]; `crate::fine::place`).
fn fine_reach_asked_m(
    asked: f64,
    (ground_m, top_m): (f64, f64),
    relief_m: f64,
    radial_m: f64,
    (chunk_m, past_m): (f64, f64),
) -> Option<f64> {
    let seen = reach_m(ground_m, floored_altitude_m(radial_m - ground_m), relief_m);
    let height = radial_m - top_m;
    let height = if height > 0.0 { height } else { 0.0 };
    if height >= asked {
        return None;
    }
    let across = (asked * asked - height * height).sqrt();
    // The comparison is written out: `f64::min` is disallowed here (SL10 clause 4).
    Some((if seen < across { seen } else { across }) + chunk_m * std::f64::consts::SQRT_2 + past_m)
}

/// ★ WHAT A CHUNK READS PAST ITS OWN CELLS, in cells of its rung (the speed work, 2026-10-21): its halo's one cell and the
/// fine read's stencil, one sample before a column and two after, each sample one cell of the rung at the level that
/// rung reads — the reads `vd_terrain::fine::read::FineBook::tiles_of_chunk` names a waiting chunk by, with its one more
/// sample each side.
pub const STENCIL_CELLS: f64 = 4.0;

/// ★ HOW FAR A PARENT'S GROUP STANDS PAST ITS CHILD, in the parent rung's chunk edges along each axis (the speed work,
/// 2026-10-21): a chunk reads its parent and the parents on the sides it faces (`vd_client::chunks::parent_keys`) — a 2 × 2
/// group around the corner of its parent it sits at — and its own cells are half a parent's edge from that corner, so
/// the group reaches one edge and a half past any of them. A rung's own chunks stand inside that too.
pub const PARENT_GROUP_EDGES: f64 = 1.5;

/// ★ THE NEXT COARSER RUNG'S PIECE, in this rung's chunk edges along each axis (2026-12-17): a coarser piece's detail map reads
/// the finer rung's ground over its whole footprint (ruling B124), two of the finer rung's chunk edges a side.
pub const COARSER_PIECE_EDGES: f64 = 2.0;

/// ★ HOW FAR A MEAN LEVEL IS READ PAST ITS RUNG'S ASK EDGE (`(chunk, stencil)` for [`fine_reach_m`]), for a rung of `cell_m`
/// cells: the larger of a finer chunk's parents' group ([`PARENT_GROUP_EDGES`]) and the next coarser rung's whole piece
/// ([`COARSER_PIECE_EDGES`], its detail map's fine level), and the chunk's stencil past it.
#[must_use]
pub fn fine_level_margin_m(cell_m: f64) -> (f64, f64) {
    let group = PARENT_GROUP_EDGES * crate::chunk::CHUNK_EDGE as f64 * cell_m;
    let coarser = COARSER_PIECE_EDGES * crate::chunk::CHUNK_EDGE as f64 * cell_m;
    // The comparison is written out: `f64::max` is disallowed here (SL10 clause 4).
    (if coarser > group { coarser } else { group }, STENCIL_CELLS * cell_m)
}

/// ★ THE FINE TILES OF `level` A VIEW READS, EACH WITH THE FINEST MEAN LEVEL IT READS THEM AT (rulings B86 item 3 and
/// B87: by the distance alone, whatever realm the viewer stands in; ruling B95: one rule for every fine level) — ONE HOME
/// for the realm's shard, which names, solves and answers them, and the gateway, which serves each session from its
/// cache. Mean level `k` is read by the rung `level.rung() + k` out to that rung's own reach ([`fine_reach_m`]: its ask
/// edge bounded by the ground the eye sees, one chunk of the rung along its diagonal and the chunk's stencil past it); a
/// tile is named when its own cells come within the coarsest level's reach ([`tile_least_m`]), with the finest level
/// whose reach they come within, the nearest first. `ground_m` is the ground's distance from the centre under the eye
/// (the shard reads its artifact; the gateway, which reads no tile, passes the lowest ground, so its reach holds the
/// shard's), `relief_m` the tallest ground over the radius.
///
/// `body` states each rung's handover step ([`handover_step_m`] on the lattice's own pyramid count), so each reach is the
/// rung's own ask edge, the client's.
///
/// ★ BY THE TILE'S OWN CELLS, NOT ITS NODES' SQUARE (the speed work, 2026-10-21): the reach named every tile with a node
/// in a square of nodes one whole tile wider than the rung's reach — a fine tile's edge, 64 km at the 128 m level. MEASURED
/// at the walker's stand 3.2 km over the home belt (`chunk_bench --fine-census`: the tiles the stand's pieces and their
/// parents read, each at its level, against the names): of the 72 tiles of the 128 m level named whole only 26 were read
/// whole, of the 90 of the 16 m level 25, and those whole tiles were 80 of the login's 99 MB of fine levels. A tile is
/// named by how near its cells can stand to the eye, a lower bound that never names a tile short of what a chunk reads;
/// since F8-15d the walk itself reads that measure ([`tiles_near`]), and no square chooses the candidates.
///
/// **Example.** A pilot 10 m over the home belt reads the tiles whose cells come within ~160 km whole (level 0), within
/// ~320 km from level 1, and the rest of the ring to ~1 300 km as their coarse copies only.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "the level, the body and its lattice, and the eye over its ground: a struct here would be a second home \
              for numbers the shard and the gateway already hold apart"
)]
pub fn fine_needs(
    level: crate::fine::level::FineLevel,
    body: &crate::body::BodyDefinition,
    lattice: &MacroLattice,
    dir: [f64; 3],
    radial_m: f64,
    ground: (f64, f64),
    relief_m: f64,
    pixel_rad: f64,
) -> Vec<((u8, u32, u32), u8)> {
    let reaches = level_reaches(level, body, lattice, radial_m, ground, relief_m, pixel_rad);
    // A coarser level reaches at least as far as a finer one: no reach at the coarsest names nothing.
    let Some(&(_, widest)) = reaches.first() else {
        return Vec::new();
    };
    let tile_nodes = 1u32 << level.tile_nodes_shift();
    nearest_first(
        lattice,
        dir,
        tile_nodes,
        tiles_near(lattice, dir, widest, tile_nodes),
    )
    .into_iter()
    .filter_map(|(n, least)| {
        // The finest level whose reach the tile's cells come within; none past the coarsest.
        reaches
            .iter()
            .rev()
            .find(|&&(_, r)| least <= r)
            .map(|&(k, _)| (n, k))
    })
    .collect()
}

/// ★ ONE MEAN LEVEL'S ASK ON A BODY: what does not depend on the eye. The mean level, its rung's ask edge ([`rung_ask_m`]
/// with the rung's handover step) and how far past that edge it is read ([`fine_level_margin_m`]), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MeanAsk {
    pub(crate) k: u8,
    asked_m: f64,
    margin_m: (f64, f64),
}

/// ★ A FINE LEVEL'S ASKS ON A BODY, the coarsest mean level first. A host reads them once for a body
/// (`crate::fine::place`), [`level_reaches`] at each call.
pub(crate) fn mean_asks(
    level: crate::fine::level::FineLevel,
    body: &crate::body::BodyDefinition,
    lattice: &MacroLattice,
    pixel_rad: f64,
) -> Vec<MeanAsk> {
    let levels = pyramid_levels(lattice);
    let ask = |k: u8| {
        let rung = level.rung() + k;
        let cell_m = f64::from(vd_seed::ladder::cell_m(rung));
        // ★ A PARENT'S GROUP, NOT ONE CHUNK (the speed work, 2026-10-21): a finer chunk at its ring's edge reads its parent
        // and the parents on the sides it faces — a 2 × 2 group of this rung's chunks around the corner it sits at, which
        // stands up to one and a half of their edges past the child along each axis. MEASURED with one chunk's diagonal
        // 22 km over a face's edge: three far copies 1 460 km out that rung-12 parents read were named short.
        // ★ …AND THE WHOLE PIECE OF THE NEXT COARSER RUNG (2026-12-17, the descent film's wave at the rung 8/9 switch): that
        // rung's detail map reads this level as its fine level over its whole footprint (ruling B124), and a piece at its
        // ring's edge stands up to its own diagonal past it — two of this rung's chunk edges along each axis, more than the
        // parent's group ([`fine_level_margin_m`]). MEASURED (`VD_DEBUG_DETAIL_GROUND=1`, the descent 140 → 70 km): a third of
        // rung 9's maps without the 256 m level under them, 244 before and 240 after — the finer ground had not landed yet, not
        // never asked; kept on the owner's word (ruling B402: "Let latest fixes be there, don't revert").
        MeanAsk {
            k,
            asked_m: rung_ask_m(
                rung,
                pixel_rad,
                handover_step_m(body, lattice, levels, rung),
            ),
            margin_m: fine_level_margin_m(cell_m),
        }
    };
    (0..=level.top_rung() - level.rung())
        .rev()
        .map(ask)
        .collect()
}

/// ★ THE REACH OF EACH MEAN LEVEL under an eye, from the level's `asks` ([`mean_asks`]): the coarsest first, down to the
/// finest whose rung the eye stands low enough to ask; empty when even the coarsest is too high. `ground` is the lowest
/// and the highest ground's distance from the centre.
pub(crate) fn reaches_of(
    asks: &[MeanAsk],
    radial_m: f64,
    ground: (f64, f64),
    relief_m: f64,
) -> Vec<(u8, f64)> {
    asks.iter()
        .map_while(|ask| {
            fine_reach_asked_m(ask.asked_m, ground, relief_m, radial_m, ask.margin_m)
                .map(|reach| (ask.k, reach))
        })
        .collect()
}

/// ★ EACH MEAN LEVEL'S REACH OF A FINE LEVEL under an eye (the reach [`fine_needs`] names by): the coarsest level first,
/// down to the finest whose rung the eye stands low enough to ask; empty when even the coarsest is too high.
fn level_reaches(
    level: crate::fine::level::FineLevel,
    body: &crate::body::BodyDefinition,
    lattice: &MacroLattice,
    radial_m: f64,
    ground: (f64, f64),
    relief_m: f64,
    pixel_rad: f64,
) -> Vec<(u8, f64)> {
    let asks = mean_asks(level, body, lattice, pixel_rad);
    reaches_of(&asks, radial_m, ground, relief_m)
}

/// ★ THE LEAST REACH OF A VIEW'S FINE LEVELS (ruling B86 item 4, send-ahead's step), from the three numbers its artifact's
/// head states, as [`fine_needs_of_head`] reads them: the reach of the finest mean level any fine level names at this
/// view — the 16 m level's square low over the ground, a 128 m level's coarse copy from orbit. A gateway states its views
/// ahead one this far apart, so their reaches meet along the eye's line. `None` where no fine level names a tile.
///
/// **Example.** 3 km over the home belt: the 16 m level's whole reach, about 20 km; 600 km up: the 128 m level's level 2,
/// about 700 km.
#[must_use]
pub fn fine_reach_least_of_head(
    body: &crate::BodyDefinition,
    (low_m, high_m, sea_m): (i32, i32, i16),
    radial_m: f64,
    pixel_rad: f64,
) -> Option<f64> {
    let lattice = body
        .macro_lattice()
        .filter(|_| crate::fine::read::applies(sea_m))?;
    let banded = body.with_fine_band_m(low_m, high_m, sea_m).unwrap_or(*body);
    let (low, high) = banded.ground_range_m();
    let r = body.radius_m();
    crate::fine::level::FineLevel::ALL
        .iter()
        .filter_map(|&level| {
            level_reaches(
                level,
                &banded,
                &lattice,
                radial_m,
                (r + low, r + high),
                high,
                pixel_rad,
            )
            .last()
            .map(|&(_, reach)| reach)
        })
        .fold(None, |least: Option<f64>, reach| match least {
            Some(l) if l <= reach => Some(l),
            _ => Some(reach),
        })
}

/// ★ HOW NEAR A TILE'S CELLS CAN STAND to the direction `dir` (the speed work, 2026-10-21; exact since F8-15d): the least
/// chord, on the unit sphere, from `dir` to any point of the tile `(face, tx, ty)` of `tile_nodes` nodes a side — its nodes'
/// cells edge to edge, the last tile of a face cut at the face's edge ([`least_chord`]). Zero for a tile under the
/// direction, for a face index no face holds, and for a direction with no length (named, never dropped).
///
/// ★ BEFORE, A BOUND BY THE TILE'S CIRCLE (the chord to its middle less its farthest corner's): right for a small tile, and
/// far too near for a large one. On the home moon, where a tile of the rows is nearly a whole face, a reach that ended
/// inside the face named eight tiles of the four faces beside it (F8-15d's first run).
///
/// **Example.** The tile the eye stands over is zero away; for a tile two tiles off along an axis it is the ground to that
/// tile's near edge.
#[must_use]
pub fn tile_least_m(
    lattice: &MacroLattice,
    (face, tx, ty): (u8, u32, u32),
    tile_nodes: u32,
    dir: [f64; 3],
) -> f64 {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let Some(face) = Face::from_index(face).filter(|_| len > 0.0) else {
        return 0.0;
    };
    let nodes = |t: u32| (t * tile_nodes, (t + 1) * tile_nodes);
    let eye = [dir[0] / len, dir[1] / len, dir[2] / len];
    least_chord(lattice.edge, face, nodes(tx), nodes(ty), eye)
}

/// ★ HOW NEAR A PIECE OF A FACE STANDS to the unit direction `eye`: the least chord to the nodes `i` × `j` of `face` (each
/// from its first node to the one past its last, cut at the face's `edge`). Zero over the piece. Else the least of its four
/// edges': an edge is a line on the cube's face, so an arc of a great circle, and its nearest point is the eye's foot on
/// that circle where the foot falls on the arc, or one of its two corners.
fn least_chord(edge: u32, face: Face, i: (u32, u32), j: (u32, u32), eye: [f64; 3]) -> f64 {
    use vd_seed::bend::{bend, dot_axis};
    let basis = face.basis();
    // The eye in the face's own axes, and the piece's edges on the face's plane at distance one.
    let (x, y, z) = (
        dot_axis(eye, basis.u),
        dot_axis(eye, basis.v),
        dot_axis(eye, basis.n),
    );
    let line = |k: u32| {
        let k = if k < edge { k } else { edge };
        bend(vd_seed::ladder::corner_param(k as i32, edge))
    };
    let (columns, rows) = ([line(i.0), line(i.1)], [line(j.0), line(j.1)]);
    // Whether a point (its ways along and across the axis, its way out of the face) falls between two lines.
    let between = |along: f64, out: f64, lines: [f64; 2]| {
        (out > 0.0) & (lines[0] * out <= along) & (along <= lines[1] * out)
    };
    if between(x, z, columns) & between(y, z, rows) {
        return 0.0;
    }
    let mut least2 = 4.0;
    let mut nearer = |chord2: f64| {
        if chord2 < least2 {
            least2 = chord2;
        }
    };
    for column in columns {
        for row in rows {
            let len = (column * column + row * row + 1.0).sqrt();
            let (dx, dy, dz) = (x - column / len, y - row / len, z - 1.0 / len);
            nearer(dx * dx + dy * dy + dz * dz);
        }
    }
    // The foot on the circle of each line: `off` is the sine of the angle from the circle; the chord of the angle `θ` with
    // `sin θ = off` is `√(2 − 2·cos θ)`, written so that a small angle keeps its digits.
    for (lines, along, across, others) in [(columns, x, y, rows), (rows, y, x, columns)] {
        for at in lines {
            let len2 = 1.0 + at * at;
            let off = along - at * z;
            if between(across, z + at * off / len2, others) {
                let sin2 = off * off / len2;
                nearer(2.0 * sin2 / (1.0 + (1.0 - sin2).sqrt()));
            }
        }
    }
    least2.sqrt()
}

/// ★ THE STANDING TREES' REACH (the plants' design §5: the standing candidates to 8 km), metres: the far trees' pictures' (the
/// client's `try_trees::OCT_FAR_M`) — a 16 m tile's standing trees cross where a view stands within it of the tile.
pub const PLANTS_TREES_REACH_M: f64 = 8_000.0;

/// ★ WHETHER ONE OF `views` (each a unit direction and a radial distance) STANDS WITHIN [`PLANTS_TREES_REACH_M`] OF THE 16 m TILE
/// `tile` OF `body`, from the three numbers its artifact's head states (the band): the least distance over the sphere from the
/// view's direction to any point of the tile ([`tile_least_m`], a lower bound) with the view's height over the band's highest
/// ground, as one distance. The ONE call the realm's shard sends a tile's standing trees by and the gateway serves them by, so
/// the two never disagree (desc23, 2026-12-12, MEASURED: sent only where a view read the tile at its finest level, the landing's
/// trees reached the client ~10 m up). `false` on a body with no fine level.
///
/// **Example.** An eye 2 km over the middle of a tile: zero over the sphere, 2 km high — within. A tile 9 km off along the
/// ground from an eye on it: past.
#[must_use]
pub fn trees_within_of_head(
    body: &crate::BodyDefinition,
    (low_m, high_m, sea_m): (i32, i32, i16),
    tile: (u8, u32, u32),
    views: &[([f64; 3], f64)],
) -> bool {
    let Some(lattice) = body
        .macro_lattice()
        .filter(|_| crate::fine::read::applies(sea_m))
    else {
        return false;
    };
    let tile_nodes = 1u32 << crate::fine::level::FineLevel::L2.tile_nodes_shift();
    let radius_m = body.radius_m();
    let top_m = radius_m
        + body
            .with_fine_band_m(low_m, high_m, sea_m)
            .unwrap_or(*body)
            .ground_range_m()
            .1;
    views.iter().any(|&(dir, radial_m)| {
        let ground = tile_least_m(&lattice, tile, tile_nodes, dir) * radius_m;
        // (The fence's own forms: no platform `hypot`, no `max`.)
        let high = if radial_m > top_m {
            radial_m - top_m
        } else {
            0.0
        };
        (ground * ground + high * high).sqrt() <= PLANTS_TREES_REACH_M
    })
}

/// ★ THE FINE TILES A VIEW OF `body` READS, from the three numbers its artifact's head states — the drawn ground's lowest
/// and highest metres and the sea (ruling B87): the ONE call the realm's shard and the gateway both make, so both name
/// the same tiles at the same levels for the same view, and no session ever waits on a level the shard never answers.
/// The eye's ground is the band's lowest ground (the gateway reads no tile), so the reach holds the client's own, which
/// reads the ground under the eye. Empty for a body with no lattice or where the level does not apply.
#[must_use]
pub fn fine_needs_of_head(
    level: crate::fine::level::FineLevel,
    body: &crate::BodyDefinition,
    (low_m, high_m, sea_m): (i32, i32, i16),
    dir: [f64; 3],
    radial_m: f64,
    pixel_rad: f64,
) -> Vec<((u8, u32, u32), u8)> {
    let Some(lattice) = body
        .macro_lattice()
        .filter(|_| crate::fine::read::applies(sea_m))
    else {
        return Vec::new();
    };
    let banded = body.with_fine_band_m(low_m, high_m, sea_m).unwrap_or(*body);
    let (low, high) = banded.ground_range_m();
    let r = body.radius_m();
    fine_needs(
        level,
        &banded,
        &lattice,
        dir,
        radial_m,
        (r + low, r + high),
        high,
        pixel_rad,
    )
}

/// ★ THE TILES WHOSE CELLS COME WITHIN `radius_m` OF THE DIRECTION `dir`, the nearest first (2026-09-20, the one tile
/// path; by the tiles' own cells since F8-15d): the shard answers a want with these, the gateway serves a session those
/// of them within its own reach — the same function on both hosts (SL10), so what is asked and what is served can never
/// disagree. A direction with no length names nothing. The nearest first, by the angle between the tile's centre node
/// and the direction. The walk ([`tiles_near`]) passes over the six faces, so a reach that crosses a cube's edge names
/// the partner face's tiles, which a chunk at the edge reads (`tiles_of_chunk` walks the same seam).
///
/// **Example.** A pilot standing forty nodes from the +Z face's edge with a reach of a hundred nodes is served the +Z
/// tiles and the first tiles of the +X face beyond the edge, so the ground under the seam builds at the fine rungs
/// instead of standing at the coarser one.
#[must_use]
pub fn tiles_within(lattice: &MacroLattice, dir: [f64; 3], radius_m: f64) -> Vec<(u8, u32, u32)> {
    tiles_within_of(lattice, dir, radius_m, TILE_EDGE)
}

/// [`tiles_within`] for tiles of `tile_nodes` nodes a side (B2: the 128 m tiles are eight nodes, the artifact's 64) —
/// the one walk and the one order for every tile size, so a fine tile is named by the very rule an artifact tile is.
#[must_use]
pub fn tiles_within_of(
    lattice: &MacroLattice,
    dir: [f64; 3],
    radius_m: f64,
    tile_nodes: u32,
) -> Vec<(u8, u32, u32)> {
    let near = nearest_first(
        lattice,
        dir,
        tile_nodes,
        tiles_near(lattice, dir, radius_m, tile_nodes),
    );
    near.into_iter().map(|(tile, _)| tile).collect()
}

/// A tile's name: its face's index and its column and row there.
type TileName = (u8, u32, u32);

/// What the floats can round off a distance over a body, as a share of its radius (6 cm on the home planet): a quarter turn
/// from an edge's circle, the root in [`least_chord`] keeps half of a float's digits.
pub(crate) const LEAST_ROUND_OFF: f64 = 1.0e-8;

/// THE NEAREST FIRST: `tiles` in the order of the angle between each tile's centre node and the direction — one measure
/// that serves a partner face's tile as well as this face's; two tiles at one angle by their names. ★ EACH TILE'S MEASURE
/// ONCE (the speed work, 2026-10-21): the sort read it in every comparison, a node's direction each time — MEASURED 15 ms
/// a call of [`fine_needs_of_head`] at the walker's stand and 74 ms 600 km up, once a beat for every view on the gateway
/// and on the shard's tick.
fn nearest_first(
    lattice: &MacroLattice,
    dir: [f64; 3],
    tile_nodes: u32,
    tiles: Vec<(TileName, f64)>,
) -> Vec<(TileName, f64)> {
    let edge = lattice.edge;
    let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    let away = |(f, tx, ty): TileName| -> f64 {
        let mid = |t: u32| (t * tile_nodes + (edge - t * tile_nodes).min(tile_nodes) / 2) as i32;
        let face = Face::from_index(f).unwrap_or(Face::PosX);
        let d = lattice.direction(lattice.index(face, mid(tx), mid(ty)));
        let d = d.map(|c| c.raw() as f64 / unit);
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        -(dir[0] * d[0] + dir[1] * d[1] + dir[2] * d[2]) / len
    };
    let mut keyed: Vec<(f64, (TileName, f64))> =
        tiles.into_iter().map(|near| (away(near.0), near)).collect();
    keyed.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.0.cmp(&q.1.0)));
    keyed.into_iter().map(|(_, near)| near).collect()
}

/// ★ THE ONE WALK THAT NAMES TILES (F8-15d, 2026-12-22): every tile of `tile_nodes` nodes a side whose cells come within
/// `radius_m` of the direction `dir` ([`tile_least_m`]'s own measure, metres over the radius, stated with each tile),
/// in the walk's order. Each face is halved into four again and again, and a block is left when it stands past the reach;
/// so the walk visits the tiles that it names, those beside them and the blocks above them, never the face. A direction
/// with no length, or one that is no number, names nothing.
///
/// ★ BEFORE, A SQUARE OF NODES chose the candidates, its sides measured along the face's two axes. Near a corner of the
/// cube, where three faces meet, those axes stand at 120° to each other, and a disc of the ground reaches farther along
/// an axis' count than the axis' own walk. RUN (`every_tile_within_a_levels_reach_is_named_near_a_cubes_corner_too`):
/// 2 m over the home planet beside a corner the square left out 38 of the 2 191 tiles of the 128 m level within the reach
/// and 14 of the 492 of the 16 m level; no such tile ever came, whoever read it.
///
/// **Example.** A walker 300 km from the corner where three faces of the planet's cube meet sees the hills of all three;
/// the walk halves each face, leaves the blocks past the horizon at once, and names the tiles of the three faces alike.
pub(crate) fn tiles_near(
    lattice: &MacroLattice,
    dir: [f64; 3],
    radius_m: f64,
    tile_nodes: u32,
) -> Vec<(TileName, f64)> {
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if !len.is_normal() | radius_m.is_nan() {
        return Vec::new();
    }
    let eye = [dir[0] / len, dir[1] / len, dir[2] / len];
    let planet_m = lattice.radius_m().to_f64();
    let side = lattice.edge.div_ceil(tile_nodes);
    // A block holds its tiles, so it stands no farther than any of them, but for what the floats round.
    let block_m = radius_m + planet_m * LEAST_ROUND_OFF;
    let mut named = Vec::new();
    for face in Face::ALL {
        let mut blocks = vec![(0u32, 0u32, side.next_power_of_two())];
        while let Some((tx, ty, tiles)) = blocks.pop() {
            if (tx >= side) | (ty >= side) {
                continue;
            }
            let nodes = |t: u32| (t * tile_nodes, (t + tiles) * tile_nodes);
            let least_m = least_chord(lattice.edge, face, nodes(tx), nodes(ty), eye) * planet_m;
            if tiles == 1 {
                if least_m <= radius_m {
                    named.push(((face.index(), tx, ty), least_m));
                }
            } else if least_m <= block_m {
                let half = tiles >> 1;
                blocks.extend([
                    (tx, ty, half),
                    (tx + half, ty, half),
                    (tx, ty + half, half),
                    (tx + half, ty + half, half),
                ]);
            }
        }
    }
    named
}

/// A tile's width in nodes: `TILE_EDGE`, or what is left of the edge for the last tile.
#[must_use]
pub fn tile_width(edge: u32, t: u32) -> u32 {
    (edge - t * TILE_EDGE).min(TILE_EDGE)
}

/// ★ THE ROCK PROVINCE UNDER A COLUMN (slice 8d step 2): the NEAREST node's own word — the node
/// whose centre stands nearest the cell's centre. A province is a REGION, not a surface:
/// blending two provinces would make a rock that is half basalt, which no wall is. So the column
/// takes the nearest node's word whole, and the change stands at the line between two nodes.
/// `None` where the field holds no province (a pyramid level, an unarrived tile), and the column
/// then reads [`crate::strata::DEFAULT_PROVINCE`].
///
/// **Example.** A pilot walks east over the line where the shelf meets the basement. The wall of
/// her mine is limestone on one side of the line and granite on the other, and the line stands
/// four kilometres from either node.
#[must_use]
pub fn sample_province(
    lattice: &MacroLattice,
    field: &dyn ZField,
    face: Face,
    rung: u8,
    i: i32,
    j: i32,
) -> Option<u8> {
    let half = Gi::new(1i64 << (NOISE_BITS - 1));
    let (ni, ta) = node_and_fraction(lattice, rung, i);
    let (nj, tb) = node_and_fraction(lattice, rung, j);
    let ni = ni + i64::from(ta >= half);
    let nj = nj + i64::from(tb >= half);
    field.province(node_at(lattice, face, ni, nj))
}

/// The tile a global node index lies in: `(face, tx, ty)`.
#[must_use]
pub fn tile_of_node(edge: u32, node: u32) -> (u8, u32, u32) {
    tile_of_node_of(edge, node, TILE_EDGE)
}

/// [`tile_of_node`] for tiles of `tile_nodes` nodes a side.
#[must_use]
pub fn tile_of_node_of(edge: u32, node: u32, tile_nodes: u32) -> (u8, u32, u32) {
    let per_face = edge * edge;
    let face = (node / per_face) as u8;
    let rest = node % per_face;
    let (i, j) = (rest % edge, rest / edge);
    (face, i / tile_nodes, j / tile_nodes)
}

/// ★ THE NODES A CHUNK READS: every node of the sixteen-node stencil of any column of the chunk or
/// its halo, through the seam table — a DENSE walk of the node range, for a chunk that spans a few
/// nodes (the identity pin's rung-0 keys); a chunk that spans a face asks [`tiles_of_chunk`].
///
/// ★ ONE NODE WIDER EITHER WAY (2026-09-21): a column also reads the field ONE MACRO NODE to each
/// side for its slope share ([`slope_share`]), so the stencil of the neighbour columns reaches one
/// node further than the column's own. A span that stopped where it did before would leave the
/// identity's golden fields a row short and every self-check chunk would refuse to build.
#[must_use]
pub fn nodes_of_chunk(lattice: &MacroLattice, key: ChunkKey) -> BTreeSet<u32> {
    let span = |c: i32| -> (i64, i64) {
        let first = c * CHUNK_EDGE as i32 - crate::lattice::HALO;
        let last = (c + 1) * CHUNK_EDGE as i32 - 1 + crate::lattice::HALO;
        (
            node_and_fraction(lattice, key.rung, first).0 - 2,
            node_and_fraction(lattice, key.rung, last).0 + 3,
        )
    };
    let (i_lo, i_hi) = span(key.x);
    let (j_lo, j_hi) = span(key.y);
    let mut nodes = BTreeSet::new();
    for j in j_lo..=j_hi {
        for i in i_lo..=i_hi {
            nodes.insert(node_at(lattice, key.face, i, j));
        }
    }
    nodes
}

/// ★ THE GOLDEN FIELDS (slice 8c stage C4c; SL10 clause 3): what the world identity's self-check
/// reads instead of the recipe's own relief — the home artifact's ROWS under the six rung-0 keys
/// (a few dozen nodes, `SparseZ`) and THE PYRAMID LEVEL THE TOP-RUNG KEYS READ, which the two top-rung keys read
/// the way the far view does. Both are literals in the build (`home::home_golden_fields`), so every
/// host measures the same eight chunks through the same read at boot, with no artifact in hand; the
/// artifact pin proves the literals are the solve's own rows.
///
/// ★ THE GOLDEN FIELDS CARRY NO COAST MASK (2026-09-22, ruling W10), and that is a decision. The
/// mask is two bits per fine node — 2.2 megabytes on the home planet — and these fields are a TEXT
/// literal in the build; megabytes of bits in the source would state what the rows already state.
/// Since ruling B22 (2026-09-28) no column reads a side at all, so the mask's absence moves no
/// byte of the eight chunks. Both hosts read the SAME text, so the identity stays one number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoldenFields {
    /// How many pyramid levels the artifact holds (the level a rung reads depends on it).
    pub levels: u32,
    /// The artifact's sea (`Artifact::sea_m`): the self-check's body reads it as its biome datum.
    pub sea_m: i16,
    /// The rows under the fine keys: the height, the water level, the facies and the province.
    pub rows: SparseRows,
    /// The coarsest level, whole.
    pub top: PyramidField,
}

impl GoldenFields {
    /// The field a key's rung reads: the rows at level zero, the top at its level, nothing between
    /// (no golden key stands at a middle rung; a key that did would be refused, never guessed).
    #[must_use]
    pub fn field_for(&self, lattice: &MacroLattice, rung: u8) -> Option<&dyn ZField> {
        let level = PyramidField::level_for(lattice, self.levels, rung);
        if level == 0 {
            Some(&self.rows)
        } else if level == self.top.level {
            Some(&self.top)
        } else {
            None
        }
    }

    /// The fields as text, one item a line: `h levels top_level sea_m`, `t z` for each top word in
    /// order, `r node z water facies province` for each row (the province joined in slice 8d
    /// step 2, so the self-check reads the rock the shipped row states).
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = format!("h {} {} {}\n", self.levels, self.top.level, self.sea_m);
        for z in &self.top.z_m {
            out.push_str(&format!("t {z}\n"));
        }
        for (node, (z, w, f, p)) in &self.rows.0 {
            out.push_str(&format!("r {node} {z} {w} {f} {p}\n"));
        }
        out
    }

    /// The body's sea as the fields state it: `None` for a dry body.
    #[must_use]
    pub fn sea(&self) -> Option<i32> {
        (self.sea_m != DRY_M).then_some(i32::from(self.sea_m))
    }

    /// The fields back from [`GoldenFields::to_text`]; `None` for a line that is not one of the three.
    #[must_use]
    pub fn parse(text: &str) -> Option<GoldenFields> {
        let mut header = None;
        let mut top = Vec::new();
        let mut rows = BTreeMap::new();
        for line in text.lines() {
            let mut w = line.split_whitespace();
            match w.next()? {
                "h" => {
                    let levels = w.next()?.parse::<u32>().ok()?;
                    let top_level = w.next()?.parse::<u32>().ok()?;
                    let sea_m = w.next()?.parse::<i16>().ok()?;
                    header = Some((levels, top_level, sea_m));
                }
                "t" => top.push(w.next()?.parse::<i16>().ok()?),
                "r" => {
                    let node = w.next()?.parse::<u32>().ok()?;
                    let z = w.next()?.parse::<i16>().ok()?;
                    let water = w.next()?.parse::<i16>().ok()?;
                    let facies = w.next()?.parse::<u8>().ok()?;
                    let province = w.next()?.parse::<u8>().ok()?;
                    rows.insert(node, (z, water, facies, province));
                }
                _ => return None,
            }
        }
        let (levels, top_level, sea_m) = header?;
        Some(GoldenFields {
            levels,
            sea_m,
            // The rows read the sea the header states, so a golden row names a pocket's floor
            // by the rule the mask was written with.
            rows: SparseRows(rows, sea_m),
            top: PyramidField {
                level: top_level,
                z_m: top,
                // The golden top carries no water word and no coast mask, for the reason the
                // type's own note states: no column reads either since ruling B22.
                water_m: Vec::new(),
                coast: None,
                counts: None,
            },
        })
    }
}

/// ★ THE TILES A CHUNK READS (slice 8c stage C4c): every tile that holds a node of the sixteen-node
/// stencil of any column of the chunk or its halo, through the seam table — so a chunk at a face's
/// edge names the partner face's tiles too. The client asks its cache for these before it builds,
/// and a chunk whose tiles are not all here waits while the coarser rung stands (ruling F9).
///
/// The node range is walked with a stride of one tile plus its last node: two nodes a tile apart
/// never skip a tile, so the walk is `O(tiles)`, never `O(nodes)`, on a chunk that spans a face.
///
/// ★ ONE NODE WIDER EITHER WAY (2026-09-21), for the slope share the column also reads
/// ([`slope_share`]): the same widening [`nodes_of_chunk`] states.
///
/// **Example.** A rung-0 chunk on the home planet whose columns sit over macro node 63 gathers nodes
/// 61 to 66 and names tiles 0 and 1 along that axis; a chunk at the face's low edge names the tile
/// across the seam as well.
#[must_use]
pub fn tiles_of_chunk(lattice: &MacroLattice, key: ChunkKey) -> BTreeSet<(u8, u32, u32)> {
    let span = |c: i32| -> (i64, i64) {
        let first = c * CHUNK_EDGE as i32 - crate::lattice::HALO;
        let last = (c + 1) * CHUNK_EDGE as i32 - 1 + crate::lattice::HALO;
        (
            node_and_fraction(lattice, key.rung, first).0 - 2,
            node_and_fraction(lattice, key.rung, last).0 + 3,
        )
    };
    let (i_lo, i_hi) = span(key.x);
    let (j_lo, j_hi) = span(key.y);
    let stepped = |lo: i64, hi: i64| {
        (lo..=hi)
            .step_by(TILE_EDGE as usize)
            .chain(std::iter::once(hi))
    };
    let mut tiles = BTreeSet::new();
    for j in stepped(j_lo, j_hi) {
        for i in stepped(i_lo, i_hi) {
            let node = node_at(lattice, key.face, i, j);
            tiles.insert(tile_of_node(lattice.edge, node));
        }
    }
    tiles
}

/// ★ THE WATER WORD OF ONE PYRAMID BLOCK (2026-09-24, plan step 2 part 5; ruling W16: a rung
/// boundary is invisible): the HIGHEST lake level among the block's lake nodes where it holds any,
/// else the sea's level where it holds a sea node, else [`DRY_M`]. `lake_max` is that highest
/// level ([`DRY_M`] for none), `has_sea` whether a sea node stands under the block. No majority and
/// no mean: a lake node alone in its block keeps its level at the far rungs, and a block of sea and
/// lake never reads a level no water has.
///
/// ★ WHY THE HIGHEST. Until ruling B22 only a LAKE column read this word, and the shore law held
/// it UNDER its water by a quarter of its ground's depth. Under a LOWER word the higher lake's
/// floor was pushed down under a surface its own water never had; under the higher word no ground
/// was pushed lower than its own lake puts it. ★ Since ruling B22 (2026-09-28) no column reads the
/// word; it is stored for the one-volume fill step.
///
/// **Example.** A tarn fills one node of the belt's pass at 2 100 m, and its three neighbours in
/// the level-1 block are rock. The word is 2 100 m, so the far view's level still names the tarn at
/// its own level; before this word the fold turned it to rock.
#[must_use]
pub fn block_water(lake_max: i16, has_sea: bool, sea_m: i16) -> i16 {
    if lake_max != DRY_M {
        lake_max
    } else if has_sea {
        sea_m
    } else {
        DRY_M
    }
}

impl Artifact {
    /// ★ THE ARTIFACT OF A SOLVE: every row from the solve's state, its facies and its climate,
    /// then the pyramid. `has_water` is the body's word (a dry body's flooded pits are basins).
    #[must_use]
    pub fn of(state: &MacroSolve, facies: &[u8], climate: &Climate, has_water: bool) -> Artifact {
        let n = state.node_count();
        let lattice = state.lattice;
        let mut rows = Vec::with_capacity(n);
        for node in 0..n as u32 {
            let i = node as usize;
            let ring = lattice.neighbours(node);
            let r = state.receiver[i];
            let slot = if r == NO_NODE {
                RECEIVER_NONE
            } else {
                ring.iter()
                    .position(|&m| m == r)
                    .map_or(RECEIVER_NONE, |s| s as u8)
            };
            // The water level is the flood's routing surface; on a body with no water the raised
            // pits are closed basins and the row says DRY.
            let water = state.water_level(node);
            rows.push(Row {
                z_m: metres_i16(state.z[i]),
                water_m: if !has_water || water == crate::solve::DRY {
                    DRY_M
                } else {
                    metres_i16(water)
                },
                receiver_facies: slot | (facies[i] << FACIES_SHIFT),
                discharge_log: log2_class(state.discharge[i], 2),
                temperature: (i32::from(climate.temperature_dk[i]) - TEMPERATURE_FLOOR_DK)
                    .div_euclid(10)
                    .clamp(0, 255) as u8,
                rain: log2_class(u64::from(climate.rain_mm_yr[i]), 4),
                aridity: climate.aridity_q8[i],
                // The rock map the initial land read, carried through the solve untouched.
                province: state.province[i],
            });
        }
        let mut pyramid = Vec::new();
        let mut pyramid_water = Vec::new();
        let sea_m = if has_water && state.sea_z != i32::MIN {
            metres_i16(state.sea_z)
        } else {
            DRY_M
        };
        let mut below: Vec<i16> = rows.iter().map(|r| r.z_m).collect();
        // ★ THE WATER FOLD (plan step 2 part 5): each fine node's LAKE level (its row's water where
        // its side is a lake, else DRY) and whether it is the SEA, carried up every level as the
        // highest lake and "any sea"; each level's word is [`block_water`] of the two.
        let mut below_lake: Vec<i16> = rows
            .iter()
            .zip(facies)
            .map(|(r, &f)| if coast_word(f) == 3 { r.water_m } else { DRY_M })
            .collect();
        let mut below_sea: Vec<bool> = facies.iter().map(|&f| coast_word(f) == 1).collect();
        let mut fine = lattice;
        let mut k = 1;
        while let Some(coarse) = lattice.coarser(k) {
            let mut level = vec![0i32; coarse.node_count()];
            let mut lake_max = vec![DRY_M; coarse.node_count()];
            let mut has_sea = vec![false; coarse.node_count()];
            for node in 0..fine.node_count() as u32 {
                let (face, i, j) = fine.split(node);
                let up = coarse.index(face, i >> 1, j >> 1) as usize;
                level[up] += i32::from(below[node as usize]);
                lake_max[up] = lake_max[up].max(below_lake[node as usize]);
                has_sea[up] |= below_sea[node as usize];
            }
            let means: Vec<i16> = level.iter().map(|&s| s.div_euclid(4) as i16).collect();
            let waters: Vec<i16> = lake_max
                .iter()
                .zip(&has_sea)
                .map(|(&l, &s)| block_water(l, s, sea_m))
                .collect();
            below.clone_from(&means);
            below_lake = lake_max;
            below_sea = has_sea;
            pyramid.push(means);
            pyramid_water.push(waters);
            fine = coarse;
            k += 1;
        }
        // ★ THE COAST MASK (ruling W10, widened by W16 and by B7): a TWO-BIT SIDE WORD per FINE
        // node — land, sea, lake or a pocket's dry floor. It is the rows' own facies bits, heights
        // and the artifact's own sea ([`side_word`]) and nothing else, so a host that holds the
        // mask and a host that holds the tile name the same side for the same node.
        let mut coast = vec![0u8; coast_bytes(n)];
        for (i, &f) in facies.iter().enumerate().take(n) {
            coast[i / 4] |= side_word(f, rows[i].z_m, sea_m) << (2 * (i % 4));
        }
        Artifact {
            edge: lattice.edge,
            version: ARTIFACT_VERSION,
            sea_m,
            rows,
            pyramid,
            pyramid_water,
            coast,
            lakes: state.lake_records.clone(),
            structure: Vec::new(),
        }
    }

    /// ★ THE ROCK RECORD of a solve run with the column (S2): every tile's block from the solve's column over these rows'
    /// heights ([`crate::structure::tile_blocks`]), on `threads` threads, the same bytes on any count.
    #[must_use]
    pub fn with_structure(
        mut self,
        lattice: &MacroLattice,
        column: &crate::accommodation::Column,
        threads: usize,
    ) -> Artifact {
        let z_m: Vec<i16> = self.rows.iter().map(|r| r.z_m).collect();
        self.structure = crate::structure::tile_blocks(lattice, column, &z_m, threads);
        self
    }

    /// The tile's place in the artifact's tile order: the face, then `ty`, then `tx`.
    #[must_use]
    pub fn tile_index(&self, face: Face, tx: u32, ty: u32) -> usize {
        let per = self.tiles_per_edge();
        ((u32::from(face.index()) * per + ty) * per + tx) as usize
    }

    /// ★ A node's lake record (ruling B121), if the solve left it under a lake's water.
    #[must_use]
    pub fn lake_record(&self, node: u32) -> Option<LakeRecord> {
        self.lakes
            .binary_search_by_key(&node, |r| r.node)
            .ok()
            .map(|i| self.lakes[i])
    }

    /// ★ THE COAST COUNTS of this artifact (2026-09-22, ruling W15), folded from its own mask.
    /// Build this ONCE per body and hand the same pointer to every pyramid level: the fold walks
    /// every node of every level, and six folds would hold six copies of 11.8 MB.
    #[must_use]
    pub fn coast_counts(&self) -> std::sync::Arc<CoastCounts> {
        std::sync::Arc::new(CoastCounts::of(&self.coast, self.edge))
    }

    /// The sea as the artifact states it: `None` for a dry body.
    #[must_use]
    pub fn sea(&self) -> Option<i32> {
        (self.sea_m != DRY_M).then_some(i32::from(self.sea_m))
    }

    /// ★ THE MACRO FIELD'S DRAWN RANGE (ruling B55, 2026-10-05): the lowest and the highest `Z` any
    /// column can read, whole metres over the ladder radius — over the rows and every pyramid level,
    /// each through its own sixteen-node stencils ([`sample_z`]'s gather, [`node_at`] across the
    /// seams). A Catmull-Rom read stands at most 9/32 of its sixteen nodes' range outside them (the
    /// weights' negative mass at mid-cell on both axes, `2 · (1/8) · (9/8)`), and the kernel's
    /// truncation adds under a metre. The shard states the range in the artifact's head and every
    /// host's band reads it from there (`BodyDefinition::with_band_m`): no host but the shard holds
    /// every row.
    ///
    /// **Example.** A belt's summit node stands at 12 019 m among neighbours a kilometre lower: a
    /// column halfway to the next node can read up to 9/32 of the stencil's spread over the summit,
    /// and the range's top says so, so the band holds the drawn peak and not only the node.
    #[must_use]
    pub fn drawn_range_m(&self, lattice: &MacroLattice) -> (i32, i32) {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for level in 0..=self.pyramid.len() {
            // Every level the pyramid holds was folded from this lattice's own halving.
            let at = lattice
                .coarser(level as u32)
                .expect("a level the pyramid holds is a halving of its lattice");
            let word = |node: u32| -> i32 {
                match level.checked_sub(1) {
                    None => i32::from(self.rows[node as usize].z_m),
                    Some(k) => i32::from(self.pyramid[k][node as usize]),
                }
            };
            let edge = i64::from(at.edge);
            for face in Face::ALL {
                for nj in -1..edge {
                    for ni in -1..edge {
                        let (mut a, mut b) = (i32::MAX, i32::MIN);
                        for row in -1..=2 {
                            for col in -1..=2 {
                                let z = word(node_at(&at, face, ni + col, nj + row));
                                a = a.min(z);
                                b = b.max(z);
                            }
                        }
                        let over = (9 * (b - a) + 31) >> 5;
                        lo = lo.min(a - over - 1);
                        hi = hi.max(b + over + 1);
                    }
                }
            }
        }
        (lo, hi)
    }

    /// The nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.rows.len()
    }

    /// The bytes the rows, the pyramid, the coast mask and the rock record take.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.rows.len() * ROW_BYTES
            + self.pyramid.iter().map(|l| l.len() * 2).sum::<usize>()
            + self.coast.len()
            + self.structure.iter().map(Vec::len).sum::<usize>()
    }

    /// ★ THE DIGEST: two FNV-1a folds over the version, the edge, every row's bytes in node order,
    /// every pyramid level and THE COAST MASK, folded last after the pyramid words, so one flipped
    /// bit of the mask moves the digest and a store that lost it is refused — gate G-DRIFT's word, the same on every target or the boot is red.
    #[must_use]
    pub fn digest(&self) -> [u64; 2] {
        let mut a = FNV_OFFSET;
        let mut b = !FNV_OFFSET;
        let head = [self.version.to_le_bytes(), self.edge.to_le_bytes()].concat();
        a = fnv1a(a, &head);
        b = fnv1a(b, &head);
        for r in &self.rows {
            let bytes = r.to_bytes();
            a = fnv1a(a, &bytes);
            b = fnv1a(b, &bytes);
        }
        for level in self.pyramid.iter().chain(&self.pyramid_water) {
            for &z in level {
                let bytes = z.to_le_bytes();
                a = fnv1a(a, &bytes);
                b = fnv1a(b, &bytes);
            }
        }
        a = fnv1a(a, &self.coast);
        b = fnv1a(b, &self.coast);
        // ★ The lakes' record, last (ruling B121): a store that lost it is refused like one that lost the mask.
        let lakes = encode_lake_records(&self.lakes);
        a = fnv1a(a, &lakes);
        b = fnv1a(b, &lakes);
        // ★ The rock record after it (S2): each tile's block with its length, so a store that lost or moved a block is
        // refused; a world without the record folds nothing here.
        for block in &self.structure {
            let len = (block.len() as u64).to_le_bytes();
            a = fnv1a(fnv1a(a, &len), block);
            b = fnv1a(fnv1a(b, &len), block);
        }
        [a, b]
    }

    /// The tiles along a face's edge.
    #[must_use]
    pub fn tiles_per_edge(&self) -> u32 {
        self.edge.div_ceil(TILE_EDGE)
    }

    /// One tile's rows, row-major from its origin.
    #[must_use]
    pub fn tile(&self, face: Face, tx: u32, ty: u32) -> Tile {
        let per_face = self.edge * self.edge;
        let width = tile_width(self.edge, tx);
        let height = tile_width(self.edge, ty);
        let mut rows = Vec::with_capacity((width * height) as usize);
        for j in ty * TILE_EDGE..ty * TILE_EDGE + height {
            for i in tx * TILE_EDGE..tx * TILE_EDGE + width {
                let node = u32::from(face.index()) * per_face + j * self.edge + i;
                rows.push(self.rows[node as usize]);
            }
        }
        Tile {
            face: face.index(),
            tx,
            ty,
            rows,
            structure: self
                .structure
                .get(self.tile_index(face, tx, ty))
                .cloned()
                .unwrap_or_default(),
        }
    }
}

/// ★ THE NODE AND THE FRACTION along one axis: the cell `i` at `rung` has its centre at rung-0 cell
/// `i · 2^rung + 2^rung / 2`; the macro nodes' centres stand at `c · size + size / 2`. In half
/// rung-0 cells both are whole numbers, so the node index and the fraction across it (at
/// [`NOISE_BITS`]) come from one division, exact on every host. The node may be −1 or the edge
/// (a cell in the first or last half node): the gather then crosses the seam.
#[must_use]
pub fn node_and_fraction(lattice: &MacroLattice, rung: u8, i: i32) -> (i64, Gi) {
    let size = i64::from(lattice.cells_per_node);
    let centre_half = (i64::from(i) << (rung + 1)) + (1i64 << rung);
    let rel = centre_half - size;
    let node = rel.div_euclid(2 * size);
    let rem = rel.rem_euclid(2 * size);
    (node, Gi::new((rem << NOISE_BITS) / (2 * size)))
}

/// The node at `(i, j)` of a face where one axis may stand outside the face — across the seam, by
/// the same rule a chunk's halo uses (`lattice::site_of`): the partner face's edge cell at the along
/// position, then inward by what is left, and ON ACROSS the partner's far seam when what is left is
/// more than the partner holds. Both axes outside — a cube corner's missing quadrant — takes the
/// nearest node of the face ([`CORNER_BLEND`]).
///
/// ★ THE WALK ON (2026-10-13): a stencil stands at most two nodes outside a face, which stays inside
/// the partner face at every edge of two nodes or more — but a body at the edge ceiling (2 048, a
/// power of two) folds its pyramid down to ONE node per face, and there "two outside" lies past the
/// whole partner face. MEASURED: Planet 17313999383825979787's shard panicked in
/// [`Artifact::drawn_range_m`] the moment its first solve landed (index 6 of 6 nodes); three more
/// planets at the ceiling would have done the same. Walking on names the node a straight step over
/// the cube reaches — two nodes from a one-node face is its opposite face — and changes no read at
/// any edge of two nodes or more (the partner then holds the step, and the walk ends in one call).
#[must_use]
pub fn node_at(lattice: &MacroLattice, face: Face, i: i64, j: i64) -> u32 {
    let n = i64::from(lattice.edge);
    let in_i = (0..n).contains(&i);
    let in_j = (0..n).contains(&j);
    if in_i && in_j {
        return lattice.index(face, i as i32, j as i32);
    }
    if !in_i && !in_j {
        return lattice.index(face, i.clamp(0, n - 1) as i32, j.clamp(0, n - 1) as i32);
    }
    let (side, along, over) = if !in_i {
        if i < 0 {
            (Edge::UMinus, j, -i)
        } else {
            (Edge::UPlus, j, i - n + 1)
        }
    } else if j < 0 {
        (Edge::VMinus, i, -j)
    } else {
        (Edge::VPlus, i, j - n + 1)
    };
    let c = across(face, side, along as i32, n as i32);
    let rec = partner_of(face, side);
    let inward = if rec.dst_edge.is_plus() {
        -(over - 1)
    } else {
        over - 1
    } as i32;
    let (ci, cj) = if rec.dst_edge.is_u() {
        (c.i + inward, c.j)
    } else {
        (c.i, c.j + inward)
    };
    // The along axis stands on the partner's edge, so at most the inward axis is outside it: the
    // walk goes on across the partner's far seam, or ends here at the first branch.
    node_at(lattice, c.face, i64::from(ci), i64::from(cj))
}

/// ★ THE READ of `Z` under the cell `(i, j)` of `face` at `rung`, in the height's unit (gap steps
/// at [`LENGTH_BITS`]): the sixteen nodes around the cell through the seam table, then the
/// Catmull-Rom kernel. `None` where the field holds no row for one of them.
#[must_use]
pub fn sample_z(
    lattice: &MacroLattice,
    field: &dyn ZField,
    face: Face,
    rung: u8,
    i: i32,
    j: i32,
) -> Option<Gi> {
    let (ni, ta) = node_and_fraction(lattice, rung, i);
    let (nj, tb) = node_and_fraction(lattice, rung, j);
    let mut words = [Gi::ZERO; 16];
    for row in 0..4i64 {
        for col in 0..4i64 {
            let node = node_at(lattice, face, ni + col - 1, nj + row - 1);
            let z = field.z_m(node)?;
            words[(row * 4 + col) as usize] = Gi::new(i64::from(z) * STEPS_PER_M) << LENGTH_BITS;
        }
    }
    Some(catmull_rom_16(&words, ta, tb))
}

/// ★ THE SLOPE CHARTER — every word a column's slope share reads that is not the column's own
/// address, drawn ONCE per chunk (2026-09-21). The shape the crate uses for every kernel's words: a
/// per-column read pays for no divide and crosses no float door.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlopeCharter {
    /// The cells of this rung the central difference steps, each way: one macro node.
    pub step: i32,
    /// The reciprocal of TWICE that step in gap steps, at [`SLOPE_INV_BITS`].
    pub inv: Gi,
    /// The body's slope reference at [`NOISE_BITS`] ([`crate::BodyDefinition::slope_ref`]).
    pub reference: Gi,
    /// The reference's own reciprocal at [`crate::body::SLOPE_RECIP_BITS`].
    pub recip: Gi,
}

impl SlopeCharter {
    /// ★ THE CHARTER OF A CHUNK WITH NO FIELD: one cell, and reciprocals of ZERO. No column reads it
    /// — a slope is only measured where a field stands — and a column that did would read a share of
    /// zero, which is the factor the recipe's own relief already uses.
    pub const NONE: SlopeCharter = SlopeCharter {
        step: 1,
        inv: Gi::ZERO,
        reference: Gi::ZERO,
        recip: Gi::ZERO,
    };
}

/// ★ THE STEP THE MACRO SLOPE IS MEASURED OVER, and the two reciprocals with it: how many cells of
/// `rung` stand on one macro node, and the reciprocal of TWICE that step in gap steps.
///
/// The step is `cells_per_node >> rung`, which is exactly one node: the node index of `i + step` is
/// the node index of `i` plus one and the fraction across the node is the same, so a central
/// difference over it reads the field one node either way and never a fraction of one. A rung whose
/// own cell is wider than a node clamps the step to ONE CELL, and the reciprocal below is taken over
/// that real step, so the slope is a slope on every rung.
///
/// The reciprocal is a FENCED FLOAT rounded once into an integer word ([`SLOPE_INV_BITS`]), the way
/// the body's own draw rounds its shares: `node_m` is the lattice's one float, and both hosts fold
/// the same bits of it, so the word is the same on the shard and on the client.
///
/// **Example.** The home planet at rung 0: a node is 8 192 rung-0 cells and 8 192 m, so the step is
/// 8 192 cells and the reciprocal of 2 × 8 192 m in gap steps is 524 288 — one multiply per column.
#[must_use]
pub fn slope_charter(
    body: &crate::BodyDefinition,
    lattice: &MacroLattice,
    rung: u8,
) -> SlopeCharter {
    let step = (lattice.cells_per_node >> rung).max(1);
    // The step in metres: the cells it covers at this rung, times a rung-0 cell, which is a node
    // over the cells a node holds.
    let node_m = crate::gf::Gf::from_f64(lattice.node_m());
    let cells_at_rung = crate::gf::Gf::from_i64(i64::from(step) << rung);
    let two_step_m = crate::gf::Gf::TWO * cells_at_rung * node_m
        / crate::gf::Gf::from_i64(i64::from(lattice.cells_per_node));
    let unit = crate::gf::Gf::from_i64(1i64 << SLOPE_INV_BITS);
    let divisor = two_step_m * crate::gf::Gf::from_i64(STEPS_PER_M);
    let inv = (unit / divisor + crate::gf::Gf::HALF).to_i64_floor();
    SlopeCharter {
        step: step as i32,
        inv: Gi::new(inv),
        reference: body.slope_ref(),
        recip: body.slope_ref_recip(),
    }
}

/// The fraction bits of [`SlopeCharter::inv`]. Twice the smallest macro node in gap steps is
/// about 2 × 8 192 × 128 = 2²¹, so the word is about 2¹⁹ and a two-word product with a height
/// difference cannot wrap.
pub const SLOPE_INV_BITS: u32 = 40;

/// ★ THE MACRO SLOPE'S SHARE at one column (2026-09-21, the owner's stand over the belt): how steep
/// the SOLVED field `Z` is here, as a share of the body's own slope reference
/// ([`crate::BodyDefinition::slope_ref`]), at [`NOISE_BITS`] — ONE where the field is as steep as its
/// first fine octave, ZERO where it is flat. The column's roughness factor is the GREATER of this
/// and the placeholder noise's own (`vd_recipe::height::relief_of_table_from`).
///
/// **The law, in one line:** `share = min(1, |∇Z| / s(first fine))`, and `|∇Z|` is the CENTRAL
/// DIFFERENCE of [`sample_z`] one macro node either way along each face axis, over twice the step.
///
/// **Why each axis is clamped to the reference before the root.** The magnitude is never smaller
/// than either axis, so a column with one axis already at the reference has a share of ONE whatever
/// the other axis says: the clamp changes no share the `min` above would not have clamped anyway,
/// and it keeps both squares under 2⁵⁷ (the reference is at most the angle of repose). The root is
/// the recipe's own [`vd_recipe::root::isqrt`], which is exact on the square of a Q28 word.
///
/// `None` where the field holds no row for one of the four stencils — the same rule the column's own
/// `Z` read follows: the chunk is not built and the coarser rung stands (ruling F9).
///
/// **Example.** The pilot's stand sits over the home planet's highest belt. The solve lifted the
/// column 8 081 m and the node 8 km away a kilometre less, so the share reads ONE, the fine octaves
/// stand whole, and the belt is a range rather than the rolling sheet the owner photographed.
#[must_use]
pub fn slope_share(
    charter: &SlopeCharter,
    lattice: &MacroLattice,
    field: &dyn ZField,
    face: Face,
    rung: u8,
    i: i32,
    j: i32,
) -> Option<Gi> {
    let d = charter.step;
    let axis = |a: i32, b: i32, c: i32, e: i32| -> Option<Gi> {
        let far = sample_z(lattice, field, face, rung, a, b)?;
        let near = sample_z(lattice, field, face, rung, c, e)?;
        let slope = (far - near).mul_shr(charter.inv, SLOPE_INV_BITS);
        Some(vd_recipe::cell::lesser(
            Gi::new(slope.unsigned_abs() as i64),
            charter.reference,
        ))
    };
    let si = axis(i + d, j, i - d, j)?;
    let sj = axis(i, j + d, i, j - d)?;
    let squares = si.unsigned_abs() * si.unsigned_abs() + sj.unsigned_abs() * sj.unsigned_abs();
    let magnitude = Gi::new(vd_recipe::root::isqrt(squares) as i64);
    Some(vd_recipe::cell::lesser(
        Gi::new(1 << NOISE_BITS),
        magnitude.mul_shr(charter.recip, crate::body::SLOPE_RECIP_BITS - NOISE_BITS),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::home::{HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words, home_solve_words};
    use crate::solve::{FACIES_SEA, Schedule, SolveWords};

    fn moon_artifact(words: &SolveWords) -> (MacroSolve, Artifact) {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let (state, facies, _) =
            crate::test_solves::solved(&moon, words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            crate::climate::climate(&moon, &lattice, words, &state.z, Some(state.sea_view()));
        let artifact = Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        (state, artifact)
    }

    /// ★ A STATED WET MOON (plan step 2): the moon's lattice flat at 500 m with the sea at 0 over
    /// every node of face `PosX` (the connected ocean), and the marks each test states: `(face, i,
    /// j, z_m, level_m)`, a node's height and, where `level_m` is `Some`, the lake the budget
    /// would put over it. Returns the state and its artifact.
    fn stated_moon(marks: &[(Face, i32, i32, i32, Option<i32>)]) -> (MacroSolve, Artifact) {
        let moon = home_moon();
        let mut state = MacroSolve::new(&moon).expect("a state");
        let n = state.node_count();
        let m = Z_STEPS_PER_M;
        state.z = vec![500 * m; n];
        for k in 0..n {
            if state.lattice.split(k as u32).0 == Face::PosX {
                state.z[k] = -1_000 * m;
            }
        }
        for &(face, i, j, z, _) in marks {
            state.z[state.lattice.index(face, i, j) as usize] = z * m;
        }
        state.sea_z = 0;
        state.route();
        for &(face, i, j, _, level) in marks {
            if let Some(level) = level {
                state.water_z[state.lattice.index(face, i, j) as usize] = level * m;
            }
        }
        let facies = state.facies(&vec![false; n], 0, true);
        let lattice = state.lattice;
        let climate = crate::climate::climate(
            &moon,
            &lattice,
            &home_solve_words(),
            &state.z,
            Some(state.sea_view()),
        );
        let artifact = Artifact::of(&state, &facies, &climate, true);
        (state, artifact)
    }

    /// ★ TESTS 22 AND 23 (plan step 2 part 5; status §6 T5, §7 W6; ruling W16): THE LEVEL-1 WATER
    /// WORD. A lake node ALONE in its block keeps its level (the two-of-four fold turned it to
    /// land); two lakes in one block give the HIGHER level; a lake among three sea nodes is the
    /// lake's level, never the mean of the two; a block of sea holds the sea; a dry block is DRY;
    /// and the lone lake's level climbs to level 2 as well.
    #[test]
    fn the_level_one_word_keeps_a_lone_lake_and_takes_the_highest() {
        assert_eq!(block_water(120, true, 0), 120);
        assert_eq!(block_water(DRY_M, true, 7), 7);
        assert_eq!(block_water(DRY_M, false, 7), DRY_M);
        let (state, artifact) = stated_moon(&[
            (Face::PosZ, 20, 20, 100, Some(150)),
            (Face::PosZ, 24, 20, 100, Some(150)),
            (Face::PosZ, 25, 21, 300, Some(350)),
            (Face::PosX, 40, 40, 100, Some(150)),
        ]);
        let c1 = state.lattice.coarser(1).expect("level 1");
        let word = |f: Face, i: i32, j: i32| artifact.pyramid_water[0][c1.index(f, i, j) as usize];
        assert_eq!(word(Face::PosZ, 10, 10), 150, "a lone lake keeps its level");
        assert_eq!(word(Face::PosZ, 12, 10), 350, "two lakes: the higher");
        assert_eq!(word(Face::PosZ, 20, 20), DRY_M, "a dry block");
        assert_eq!(word(Face::PosX, 5, 5), artifact.sea_m, "a block of sea");
        assert_eq!(
            word(Face::PosX, 20, 20),
            150,
            "a lake among the sea: never a mean"
        );
        let c2 = state.lattice.coarser(2).expect("level 2");
        assert_eq!(
            artifact.pyramid_water[1][c2.index(Face::PosZ, 5, 5) as usize],
            150,
            "the lone lake climbs to level 2"
        );
    }

    /// ★ THE COAST MASK IS THE ROWS' OWN SIDE WORD (2026-09-22, ruling W10; the LAKE 2026-09-23,
    /// ruling W16). Five statements, each of which could fail, on a WET moon (the dry moon's own
    /// words draw no water, so its mask has no word set and would prove nothing):
    ///
    /// 1. the mask holds one two-bit word per fine node and no more;
    /// 2. every word equals the row's own facies — sea, lake or land — so the mask is a COPY of the
    ///    rows, never a second opinion;
    /// 3. both sides are present, so the body really has a shore;
    /// 4. the `ZField` readers agree: the artifact, a tile cache holding the node's tile and a
    ///    pyramid level built from the artifact all answer ONE side for one fine node, and a
    ///    level with no mask answers nothing;
    /// 5. ONE FLIPPED BIT MOVES THE DIGEST, so a store that lost or mangled the mask is refused.
    ///
    /// **Example.** A pilot walks off a beach into the water. The node under her boots has its bit
    /// set; the chunk she stands in reads that bit through its tile, and the globe she saw from
    /// orbit read the same bit through the mask.
    #[test]
    fn the_coast_mask_is_the_rows_own_sea_bit_and_the_digest_holds_it() {
        let (state, artifact) = moon_artifact(&SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        });
        let n = state.node_count();
        assert_eq!(artifact.coast.len(), coast_bytes(n));
        let mut sea = 0usize;
        let mut land = 0usize;
        for node in 0..n as u32 {
            let row = artifact.rows[node as usize];
            let want = side_of_row(row.receiver_facies >> FACIES_SHIFT, row.z_m, artifact.sea_m);
            assert_eq!(coast_side(&artifact.coast, node), Some(want), "node {node}");
            assert_eq!(artifact.water_side(node), Some(want));
            sea += usize::from(want.wet());
            land += usize::from(!want.wet());
        }
        assert!(sea > 0, "{sea} sea nodes");
        assert!(land > 0, "{land} land nodes");
        // A node past the lattice has no bit.
        assert_eq!(artifact.water_side(n as u32 * 8), None);
        // The readers agree on one node: the artifact, the tile that holds it, and a level.
        let node = (0..n as u32)
            .find(|&node| artifact.water_side(node) == Some(Side::Sea))
            .expect("a sea node");
        let (face, tx, ty) = tile_of_node(artifact.edge, node);
        let mut cache = TileCache::new(artifact.edge).with_sea(artifact.sea_m);
        cache.apply(artifact.tile(Face::from_index(face).expect("a face"), tx, ty));
        assert_eq!(cache.water_side(node), Some(Side::Sea));
        // A node whose tile is not here says nothing, and so does a level with no mask.
        let elsewhere = (0..n as u32)
            .find(|&m| tile_of_node(artifact.edge, m) != (face, tx, ty))
            .expect("a node in another tile");
        assert_eq!(cache.water_side(elsewhere), None);
        let level = PyramidField::of(&artifact, 1, &artifact.coast_counts()).expect("level 1");
        assert_eq!(level.water_side(node), Some(Side::Sea));
        assert_eq!(
            PyramidField {
                coast: None,
                ..level.clone()
            }
            .water_side(node),
            None
        );
        // ★ ONE FLIPPED BIT MOVES THE DIGEST.
        let mut flipped = artifact.clone();
        flipped.coast[node as usize / 4] ^= 1 << (2 * (node % 4));
        assert_ne!(flipped.digest(), artifact.digest());
        // A sparse row answers from its own facies byte, and answers nothing for a row it lacks.
        let rows = SparseRows(
            BTreeMap::from([
                (7, (0i16, DRY_M, FACIES_SEA, 0u8)),
                (8, (0, DRY_M, crate::solve::FACIES_COAST, 0)),
            ]),
            DRY_M,
        );
        assert_eq!(rows.water_side(7), Some(Side::Sea));
        assert_eq!(rows.water_side(8), Some(Side::Land));
        assert_eq!(rows.water_side(9), None);
        // ★ A LAKE ROW NAMES ITS OWN WATER (ruling W16): before it, the row's word was the sea bit
        // alone and a lake node read LAND.
        let lakes = SparseRows(
            BTreeMap::from([(7, (0i16, 100i16, crate::solve::FACIES_LAKE, 0u8))]),
            DRY_M,
        );
        assert_eq!(lakes.water_side(7), Some(Side::Lake));
        assert!(Side::Lake.wet());
        assert!(Side::Sea.wet());
        assert!(!Side::Land.wet());
        assert!(!Side::Pocket.wet());
    }

    /// ★ THE POCKET'S WORD (2026-09-25, ruling B7 item 1; review finding 1 of plan step 2): a DRY
    /// node whose row stands under the sea's level is word 2, [`Side::Pocket`], and every reader
    /// names it alike — the mask, a tile's row, a golden row and a pyramid level's footprint. Six
    /// statements, each of which could fail:
    ///
    /// 1. the rule on its own words: dry under the sea is 2; dry at the sea's own metre is 0; a
    ///    lake and the sea keep their words under the level; a dry body names no pocket;
    /// 2. the mask a stated wet moon writes holds the pocket at the pocket's own floor node, and a
    ///    tile and a sparse row read the same side there;
    /// 3. a sparse row with NO sea (the default) names the same floor LAND;
    /// 4. the counts hold the pocket, and a parent's pocket count is its children's sum;
    /// 5. a far cell whose DRY nodes are at least half pocket reads POCKET — a tie too;
    /// 6. a far cell with fewer reads LAND.
    ///
    /// **Example.** The salt pan behind the belt's coast stands 2 km under the sea's level: word 2
    /// in the mask the pilot's globe reads from orbit, and word 2 in the tile under her boots.
    #[test]
    fn a_dry_floor_under_the_sea_is_a_pocket_in_every_reader() {
        use crate::solve::{FACIES_COAST, FACIES_LAKE};
        assert_eq!(side_word(0, -1_400, 3_591), 2);
        assert_eq!(side_word(FACIES_COAST, 3_590, 3_591), 2);
        assert_eq!(side_word(0, 3_591, 3_591), 0, "the sea's own metre is land");
        assert_eq!(side_word(FACIES_LAKE, -1_400, 3_591), 3);
        assert_eq!(side_word(FACIES_SEA, -1_400, 3_591), 1);
        assert_eq!(
            side_word(0, i16::MIN + 1, DRY_M),
            0,
            "a dry body has no pocket"
        );
        assert_eq!(side_of_row(0, -1_400, 3_591), Side::Pocket);
        // 2. A stated moon: the sea over face PosX at 0, a pocket floor at −200 on face PosZ.
        let (state, artifact) = stated_moon(&[(Face::PosZ, 40, 40, -200, None)]);
        let floor = state.lattice.index(Face::PosZ, 40, 40);
        assert_eq!(coast_side(&artifact.coast, floor), Some(Side::Pocket));
        assert_eq!(artifact.water_side(floor), Some(Side::Pocket));
        let (face, tx, ty) = tile_of_node(artifact.edge, floor);
        let face = Face::from_index(face).expect("a face");
        let mut cache = TileCache::new(artifact.edge).with_sea(artifact.sea_m);
        cache.apply(artifact.tile(face, tx, ty));
        assert_eq!(cache.water_side(floor), Some(Side::Pocket));
        let row = artifact.rows[floor as usize];
        let fields = [(
            floor,
            (
                row.z_m,
                row.water_m,
                row.receiver_facies >> FACIES_SHIFT,
                row.province,
            ),
        )];
        let golden = SparseRows(BTreeMap::from(fields), artifact.sea_m);
        assert_eq!(golden.water_side(floor), Some(Side::Pocket));
        // 3. The same row with no sea stated is land.
        let bare = SparseRows(BTreeMap::from(fields), DRY_M);
        assert_eq!(bare.water_side(floor), Some(Side::Land));
        assert_eq!(TileCache::new(artifact.edge).sea_m, DRY_M);
        // 4. The counts: the floor's level-1 block holds one pocket node, its level-2 block too.
        let counts = artifact.coast_counts();
        assert_eq!(counts.pockets(1, Face::PosZ, 20, 20), Some(1));
        assert_eq!(counts.count(1, Face::PosZ, 20, 20), Some((0, 0)));
        assert_eq!(counts.pockets(2, Face::PosZ, 10, 10), Some(1));
        assert_eq!(counts.pockets(1, Face::PosZ, 21, 21), Some(0));
        assert_eq!(counts.pockets(3, Face::PosZ, 0, 0), None);
        // One pocket node of four dry ones is not half: the block reads LAND.
        assert_eq!(counts.side(1, Face::PosZ, 20, 20), Some(Side::Land));
        // 5 and 6. Paint a level-1 block: two pocket floors and two rim nodes is a TIE — POCKET;
        // three pockets — POCKET; one pocket and one sea of four — LAND (one of three dry).
        let lattice = state.lattice;
        let block = [(10, 10), (11, 10), (10, 11), (11, 11)];
        let paint = |words: [u8; 4]| -> CoastCounts {
            let mut mask = artifact.coast.clone();
            for (k, &(i, j)) in block.iter().enumerate() {
                let node = lattice.index(Face::NegZ, i, j) as usize;
                let shift = 2 * (node % 4);
                mask[node / 4] &= !(3u8 << shift);
                mask[node / 4] |= words[k] << shift;
            }
            CoastCounts::of(&mask, artifact.edge)
        };
        assert_eq!(
            paint([2, 2, 0, 0]).side(1, Face::NegZ, 5, 5),
            Some(Side::Pocket)
        );
        assert_eq!(
            paint([2, 2, 2, 0]).side(1, Face::NegZ, 5, 5),
            Some(Side::Pocket)
        );
        assert_eq!(
            paint([2, 1, 0, 0]).side(1, Face::NegZ, 5, 5),
            Some(Side::Land)
        );
        assert_eq!(
            paint([2, 1, 1, 0]).side(1, Face::NegZ, 5, 5),
            Some(Side::Sea),
            "a wet majority stays water"
        );
    }

    /// ★ A COARSE NODE'S SIDE IS THE ONE MOST OF ITS GROUND STANDS ON (2026-09-22, ruling W15): the
    /// counts' own answer, which the mask's fold states for the one-volume fill step (since ruling
    /// B22 no column reads it). The measured defect it cured: at rung 18 a cell covers about a
    /// thousand fine nodes, and the ONE node at the cell's centre painted the whole cell.
    ///
    /// Four statements, each of which could fail: a block whose centre node is land and whose other
    /// three are sea reads SEA; the reverse reads LAND; a tie is WET; and a wet block of mostly lake
    /// reads LAKE, a tie between the two waters too.
    ///
    /// **Example.** One level-1 node over the moon's coast holds a headland and three nodes of bay:
    /// its counts name it SEA, although the headland is its centre node.
    #[test]
    fn a_coarse_node_takes_the_wet_majority_of_its_block() {
        let (_, mut artifact) = moon_artifact(&SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        });
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let face = Face::PosX;
        // The level-1 node (3, 5) covers the fine nodes (6, 10) to (7, 11); (7, 11) is the one
        // nearest the centre of a cell two nodes wide.
        let block = [(6, 10), (7, 10), (6, 11), (7, 11)];
        let centre = lattice.index(face, 7, 11);
        let paint = |artifact: &mut Artifact, words: [u8; 4]| {
            for (n, &(i, j)) in block.iter().enumerate() {
                let node = lattice.index(face, i, j) as usize;
                let shift = 2 * (node % 4);
                artifact.coast[node / 4] &= !(3u8 << shift);
                artifact.coast[node / 4] |= words[n] << shift;
            }
        };
        // The centre node LAND, the other three SEA: the node is SEA.
        paint(&mut artifact, [1, 1, 1, 0]);
        assert_eq!(artifact.water_side(centre), Some(Side::Land));
        let counts = artifact.coast_counts();
        assert_eq!(counts.count(1, face, 3, 5), Some((3, 0)));
        assert_eq!(counts.side(1, face, 3, 5), Some(Side::Sea));
        // The reverse: the centre node SEA, the other three LAND — the node is LAND.
        paint(&mut artifact, [0, 0, 0, 1]);
        let counts = artifact.coast_counts();
        assert_eq!(counts.count(1, face, 3, 5), Some((1, 0)));
        assert_eq!(artifact.water_side(centre), Some(Side::Sea));
        assert_eq!(counts.side(1, face, 3, 5), Some(Side::Land));
        // A TIE IS WET: two of the four.
        paint(&mut artifact, [1, 0, 1, 0]);
        let counts = artifact.coast_counts();
        assert_eq!(counts.count(1, face, 3, 5), Some((2, 0)));
        assert_eq!(counts.side(1, face, 3, 5), Some(Side::Sea));
        // ★ THE WATER'S OWN KIND FOLDS THE SAME WAY (ruling W16): three of the four wet nodes are
        // a LAKE, so the node is a LAKE; a tie between the two waters is a LAKE, stated; a sea
        // majority among the wet ones is the SEA.
        paint(&mut artifact, [3, 3, 3, 0]);
        let counts = artifact.coast_counts();
        assert_eq!(counts.count(1, face, 3, 5), Some((3, 3)));
        assert_eq!(counts.side(1, face, 3, 5), Some(Side::Lake));
        paint(&mut artifact, [3, 1, 0, 0]);
        let counts = artifact.coast_counts();
        assert_eq!(counts.count(1, face, 3, 5), Some((2, 1)));
        assert_eq!(counts.side(1, face, 3, 5), Some(Side::Lake));
        paint(&mut artifact, [1, 1, 3, 0]);
        let counts = artifact.coast_counts();
        assert_eq!(counts.side(1, face, 3, 5), Some(Side::Sea));
    }

    /// ★ A PARENT'S COUNT IS THE SUM OF ITS FOUR CHILDREN'S, ON EVERY LEVEL (2026-09-22, ruling
    /// W15) — which is WHY a coarse rung never contradicts the rung under it: the coarse cell
    /// states the side of the very ground its four children divide between them.
    ///
    /// **Example.** A rung-15 cell over the moon's bay counts 12 wet nodes of 16; its four rung-14
    /// children count 4, 4, 3 and 1, which is 12.
    #[test]
    fn a_parent_count_is_the_sum_of_its_four_children() {
        let (_, artifact) = moon_artifact(&SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        });
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let counts = CoastCounts::of(&artifact.coast, artifact.edge);
        assert_eq!(counts.levels(), 2, "the moon's edge 68 halves twice");
        // Level 1 against the mask itself.
        let mut level_1_total = 0u64;
        for face in 0..6u8 {
            let face = Face::from_index(face).expect("a face");
            let edge = (lattice.edge >> 1) as i32;
            for cj in 0..edge {
                for ci in 0..edge {
                    let want: (u32, u32) = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .iter()
                        .map(|(di, dj)| {
                            let node = lattice.index(face, 2 * ci + di, 2 * cj + dj);
                            match artifact.water_side(node) {
                                Some(Side::Sea) => (1, 0),
                                Some(Side::Lake) => (1, 1),
                                _ => (0, 0),
                            }
                        })
                        .fold((0u32, 0u32), |a, b| (a.0 + b.0, a.1 + b.1));
                    assert_eq!(
                        counts.count(1, face, ci as u32, cj as u32),
                        Some(want),
                        "level 1 at {face:?} ({ci}, {cj})"
                    );
                    level_1_total += u64::from(want.0);
                }
            }
        }
        assert!(level_1_total > 0, "the moon has a sea to count");
        // Every level above: the parent is the sum of its four children.
        let edge_2 = lattice.edge >> 2;
        for face in 0..6u8 {
            let face = Face::from_index(face).expect("a face");
            for cj in 0..edge_2 {
                for ci in 0..edge_2 {
                    let want: (u32, u32) = [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .iter()
                        .map(|(di, dj)| {
                            counts
                                .count(1, face, 2 * ci + di, 2 * cj + dj)
                                .expect("a child")
                        })
                        .fold((0u32, 0u32), |a, b| (a.0 + b.0, a.1 + b.1));
                    assert_eq!(counts.count(2, face, ci, cj), Some(want));
                }
            }
        }
        // Past the levels and past a level's own lattice: nothing, never a guess.
        assert_eq!(counts.count(3, Face::PosX, 0, 0), None);
        assert_eq!(counts.count(0, Face::PosX, 0, 0), None);
        assert_eq!(counts.count(1, Face::PosX, lattice.edge, 0), None);
        assert_eq!(counts.count(1, Face::PosX, 0, lattice.edge), None);
        assert_eq!(counts.side(3, Face::PosX, 0, 0), None);
        // A mask no host holds counts nothing, and a lattice that does not halve holds no level.
        assert_eq!(CoastCounts::of(&[], 0).levels(), 0);
        assert_eq!(CoastCounts::of(&[0u8; 6], 1).levels(), 0);
    }

    /// A row's bytes round-trip; the logarithm classes are monotone and land where stated; the
    /// metres round half up and clamp.
    #[test]
    fn rows_and_classes() {
        let row = Row {
            z_m: -1_234,
            water_m: DRY_M,
            receiver_facies: 0x35,
            discharge_log: 200,
            temperature: 115,
            rain: 213,
            aridity: 7,
            province: crate::strata::Province::FoldedBelt.code(),
        };
        // ★ THE ROW IS TEN BYTES AND EVERY ONE COMES BACK (slice 8d step 2): the round trip is what
        // says the province byte sits in its own place and steals nobody's.
        assert_eq!(row.to_bytes().len(), ROW_BYTES);
        assert_eq!(ROW_BYTES, 10);
        assert_eq!(Row::from_bytes(row.to_bytes()), row);
        assert_eq!(row.to_bytes()[9], 1);
        assert_eq!(log2_class(0, 2), 0);
        assert_eq!(log2_class(1, 2), 4);
        assert_eq!(log2_class(3, 2), 8);
        // 10 001 is 1.0011… × 2¹³: the class is 13 × 16 plus the next four bits, 0011 — 211 (a
        // mantissa's bits, monotone, not the true logarithm's 212.6).
        assert_eq!(log2_class(10_000, 4), 211);
        assert_eq!(log2_class(u64::MAX, 4), 255);
        assert_eq!(log2_class(1, 4), 16);
        let mut last = 0;
        for v in 0..5_000u64 {
            let c = log2_class(v, 4);
            assert!(c >= last);
            last = c;
        }
        assert_eq!(metres_i16(8), 1);
        assert_eq!(metres_i16(7), 0);
        assert_eq!(metres_i16(-8), 0);
        assert_eq!(metres_i16(-9), -1);
        assert_eq!(metres_i16(i32::MAX), i16::MAX);
        assert_eq!(metres_i16(i32::MIN), i16::MIN + 1);
    }

    /// ★ THE ARTIFACT OF THE MOON: ten bytes a node, the pyramid halving to the odd factor, the
    /// digest the same for the same solve and different for a different one, the tiles covering
    /// every node exactly once and reading back into a cache that answers the artifact's own
    /// heights, and the read of `Z` through the cache agreeing with the read through the artifact.
    #[test]
    fn the_moons_artifact_its_tiles_and_its_digest() {
        let (state, artifact) = moon_artifact(&home_moon_solve_words());
        let n = state.node_count();
        assert_eq!(artifact.node_count(), n);
        assert_eq!(artifact.edge, 68);
        assert_eq!(artifact.pyramid.len(), 2);
        assert_eq!(artifact.pyramid[0].len(), 6 * 34 * 34);
        assert_eq!(artifact.pyramid[1].len(), 6 * 17 * 17);
        assert_eq!(
            artifact.bytes(),
            n * ROW_BYTES + 2 * (6 * 34 * 34 + 6 * 17 * 17) + coast_bytes(n)
        );
        // ★ THE COAST MASK is one bit a node and the moon is dry, so no bit is set (2026-09-22).
        assert_eq!(artifact.coast.len(), coast_bytes(n));
        assert!(artifact.coast.iter().all(|&b| b == 0));
        // A dry, airless moon: no water anywhere, every row's height the rounded state. ★ THE
        // WATER ENDS AT EVERY ROOT AND EVERY PIT (plan step 2b, question 8): the six lowest nodes,
        // every node with no lower neighbour off the flats, and one middle of every CLOSED flat —
        // counted here from the heights alone, never from the tree.
        assert!(artifact.rows.iter().all(|r| r.water_m == DRY_M));
        let outlets = artifact
            .rows
            .iter()
            .filter(|r| r.receiver_facies & RECEIVER_NONE != 0)
            .count();
        let mut lowest: Vec<u32> = (0..n as u32).collect();
        lowest.sort_unstable_by_key(|&v| (state.z[v as usize], v));
        let mut root = vec![false; n];
        for &v in lowest.iter().take(crate::solve::OUTLETS_WITHOUT_SEA) {
            root[v as usize] = true;
        }
        let mut seen = vec![false; n];
        let mut ends = crate::solve::OUTLETS_WITHOUT_SEA;
        for start in 0..n {
            if root[start] || seen[start] {
                continue;
            }
            // The node's flat (itself alone where no neighbour shares its height), and whether any
            // node of it has a lower or a root neighbour.
            let z0 = state.z[start];
            let mut stack = vec![start as u32];
            seen[start] = true;
            let mut drains = false;
            while let Some(v) = stack.pop() {
                for m in state.lattice.neighbours(v) {
                    if m == NO_NODE {
                        continue;
                    }
                    let mi = m as usize;
                    drains |= root[mi] || state.z[mi] < z0;
                    if !root[mi] && state.z[mi] == z0 && !seen[mi] {
                        seen[mi] = true;
                        stack.push(m);
                    }
                }
            }
            ends += usize::from(!drains);
        }
        assert_eq!(outlets, ends, "the roots and the pits end the water");
        assert!(outlets > 6, "the moon's craters hold pits");
        for (i, r) in artifact.rows.iter().enumerate() {
            assert_eq!(r.z_m, metres_i16(state.z[i]));
            // The slot names the receiver among the node's neighbours, or the row says none.
            if r.receiver_facies & RECEIVER_NONE == 0 {
                let slot = usize::from(r.receiver_facies & RECEIVER_SLOT_MASK);
                assert_eq!(state.lattice.neighbours(i as u32)[slot], state.receiver[i]);
            } else {
                assert_eq!(state.receiver[i], NO_NODE);
            }
            assert_eq!(r.receiver_facies >> FACIES_SHIFT, 0);
            assert_eq!(r.rain, 0);
            assert_eq!(r.aridity, 255);
        }
        // The pyramid's first level is the mean of its block.
        let lattice = state.lattice;
        let coarse = lattice.coarser(1).expect("a level");
        let (face, i, j) = (Face::PosX, 10, 20);
        let mut sum = 0i32;
        for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            sum += i32::from(artifact.rows[lattice.index(face, i + di, j + dj) as usize].z_m);
        }
        assert_eq!(
            i32::from(artifact.pyramid[0][coarse.index(face, i / 2, j / 2) as usize]),
            sum.div_euclid(4)
        );
        // The digest is a function of the artifact.
        let (_, again) = moon_artifact(&home_moon_solve_words());
        assert_eq!(again.digest(), artifact.digest());
        let wet_words = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let (_, solved_wet) = moon_artifact(&wet_words);
        assert_ne!(solved_wet.digest(), artifact.digest());
        // ★ THE ROWS FOLLOW THE WATER, NEVER THE ROUTING FILL (ruling W11): a row states water
        // exactly where the state states a level, and a node the flood raised whose budget put no
        // water in it states DRY. Before W11 every raised node carried the fill's own level. Since
        // phase 2 the solved wet field holds no hollow (ruling B51 item 2), so the rows are read
        // over the same field with two hollows dug into it (`crate::solve::dug`).
        let moon = home_moon();
        let (mut wet_state, _, _) =
            crate::test_solves::solved(&moon, &wet_words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let (wet_climate, _) = crate::solve::dug::two_hollows(&moon, &wet_words, &mut wet_state);
        let wet_facies = wet_state.facies(&vec![false; wet_state.node_count()], 0, true);
        let wet = Artifact::of(&wet_state, &wet_facies, &wet_climate, true);
        assert!(wet.rows.iter().any(|r| r.water_m != DRY_M));
        let mut raised_and_dry = 0usize;
        for (i, r) in wet.rows.iter().enumerate() {
            let level = wet_state.water_level(i as u32);
            assert_eq!(r.water_m == DRY_M, level == crate::solve::DRY);
            if level != crate::solve::DRY {
                assert_eq!(r.water_m, metres_i16(level));
            }
            if wet_state.z_flood[i] > wet_state.z[i] && level == crate::solve::DRY {
                raised_and_dry += 1;
            }
        }
        assert!(raised_and_dry > 0, "a hollow the rain never filled");
        assert!(
            wet.rows
                .iter()
                .any(|r| r.receiver_facies >> FACIES_SHIFT & FACIES_SEA != 0)
        );
        assert!(wet.rows.iter().any(|r| r.rain > 0));
        // The tiles: 68 = 64 + 4, so two tiles an edge, the last four wide.
        assert_eq!(artifact.tiles_per_edge(), 2);
        assert_eq!(tile_width(68, 0), 64);
        assert_eq!(tile_width(68, 1), 4);
        let mut cache = TileCache::new(68);
        assert!(cache.is_empty());
        let mut seen = 0usize;
        for face in Face::ALL {
            for ty in 0..2 {
                for tx in 0..2 {
                    let tile = artifact.tile(face, tx, ty);
                    seen += tile.rows.len();
                    cache.apply(tile);
                }
            }
        }
        assert_eq!(seen, n);
        assert_eq!(cache.len(), 24);
        // The tile's bytes round-trip, and a torn length is refused.
        let tile = artifact.tile(Face::NegZ, 1, 1);
        let bytes = tile.to_bytes();
        assert_eq!(bytes.len(), tile.rows.len() * ROW_BYTES);
        assert_eq!(Tile::rows_from_bytes(&bytes), Some(tile.rows.clone()));
        assert_eq!(Tile::rows_from_bytes(&bytes[1..]), None);
        for node in 0..n as u32 {
            assert_eq!(cache.z_m(node), artifact.z_m(node));
            assert_eq!(cache.row(node), Some(artifact.rows[node as usize]));
        }
        assert_eq!(artifact.z_m(n as u32), None);
        // The read through the cache is the read through the artifact, at two rungs.
        for (rung, i, j) in [(0u8, 5_000, 300_000), (13, 40, 60), (3, 61_000, 3)] {
            let a = sample_z(&lattice, &artifact, Face::NegY, rung, i, j);
            let c = sample_z(&lattice, &cache, Face::NegY, rung, i, j);
            assert_eq!(a, c);
            assert!(a.is_some());
        }
        // A cache missing a tile answers nothing for that tile's nodes and their stencils.
        let mut partial = TileCache::new(68);
        partial.apply(artifact.tile(Face::PosX, 0, 0));
        assert_eq!(partial.z_m(lattice.index(Face::PosX, 66, 66)), None);
        assert_eq!(sample_z(&lattice, &partial, Face::PosX, 13, 66, 66), None);
        assert!(sample_z(&lattice, &partial, Face::PosX, 13, 30, 30).is_some());
        // A sparse field answers only what it holds — the height and the water alike; a pyramid
        // level holds its WATER WORD (2026-09-21) with no facies: the moon is dry, so DRY, and a
        // level built with no words answers nothing.
        let mut sparse = SparseRows::default();
        assert_eq!(sample_z(&lattice, &sparse, Face::PosX, 13, 30, 30), None);
        assert_eq!(sparse.water_facies(0), None);
        let level_1 = PyramidField::of(&artifact, 1, &artifact.coast_counts()).expect("level 1");
        assert_eq!(level_1.water_m.len(), level_1.z_m.len());
        assert_eq!(
            PyramidField {
                water_m: Vec::new(),
                ..level_1.clone()
            }
            .water_facies(0),
            None
        );
        assert_eq!(level_1.water_facies(0), Some((DRY_M, 0)));
        let words = (
            artifact.rows[7].water_m,
            artifact.rows[7].receiver_facies >> FACIES_SHIFT,
        );
        assert_eq!(artifact.water_facies(7), Some(words));
        assert_eq!(cache.water_facies(7), Some(words));
        assert_eq!(artifact.water_facies(n as u32), None);
        for row in 0..4 {
            for col in 0..4 {
                let node = lattice.index(Face::PosX, 29 + col, 29 + row);
                let r = artifact.rows[node as usize];
                sparse.0.insert(
                    node,
                    (
                        r.z_m,
                        r.water_m,
                        r.receiver_facies >> FACIES_SHIFT,
                        r.province,
                    ),
                );
            }
        }
        assert_eq!(
            sample_z(&lattice, &sparse, Face::PosX, 13, 30, 30),
            sample_z(&lattice, &artifact, Face::PosX, 13, 30, 30)
        );
        // A row the sparse field holds answers the row's own water and facies.
        let held = lattice.index(Face::PosX, 29, 29);
        assert_eq!(sparse.water_facies(held), artifact.water_facies(held));
        assert!(sparse.water_facies(held).is_some());
    }

    /// ★ THE TILES A CHUNK READS: a chunk over the middle of a tile names that tile; one whose
    /// stencil straddles node 64 names two along that axis; one at the face's low edge names the
    /// tile across the seam; a rung-13 chunk over the whole face names every tile of the face and
    /// the ring of its neighbours; the cache answers `holds_all` only once every one is applied.
    #[test]
    fn the_tiles_a_chunk_reads() {
        let (state, artifact) = moon_artifact(&home_moon_solve_words());
        let lattice = state.lattice;
        let key = |x: i32, y: i32, rung: u8| ChunkKey {
            face: Face::PosZ,
            rung,
            x,
            y,
            z: 0,
        };
        // A rung-0 chunk over cell 248 000 (30.3 nodes in, so node 29 after the half-node
        // offset): tile 0 alone.
        let mid = tiles_of_chunk(&lattice, key(4_000, 4_000, 0));
        assert_eq!(mid, BTreeSet::from([(Face::PosZ.index(), 0, 0)]));
        // Cells 524 272.. sit over node 63; the stencil 61..=66 crosses into tile 1 along `i`.
        let straddle = tiles_of_chunk(&lattice, key(8_456, 4_000, 0));
        assert_eq!(
            straddle,
            BTreeSet::from([(Face::PosZ.index(), 0, 0), (Face::PosZ.index(), 1, 0)])
        );
        // The face's low edge: this face's tile 0 and a tile on the partner face.
        let edge = tiles_of_chunk(&lattice, key(0, 4_000, 0));
        assert_eq!(edge.len(), 2);
        assert!(edge.contains(&(Face::PosZ.index(), 0, 0)));
        assert!(edge.iter().any(|&(f, _, _)| f != Face::PosZ.index()));
        // The whole face at the top rung: the four tiles of +Z and the neighbours' edge tiles.
        let whole = tiles_of_chunk(&lattice, key(0, 0, 13));
        assert_eq!(
            whole
                .iter()
                .filter(|&&(f, _, _)| f == Face::PosZ.index())
                .count(),
            4
        );
        assert!(whole.len() > 4);
        let mut cache = TileCache::new(68);
        assert!(!cache.holds_all(&straddle));
        cache.apply(artifact.tile(Face::PosZ, 0, 0));
        assert!(cache.holds(Face::PosZ.index(), 0, 0));
        assert!(cache.holds_all(&mid));
        assert!(!cache.holds_all(&straddle));
        cache.apply(artifact.tile(Face::PosZ, 1, 0));
        assert!(cache.holds_all(&straddle));
        assert_eq!(
            tile_of_node(68, lattice.index(Face::NegY, 66, 3)),
            (3, 1, 0)
        );
        // The nodes a rung-0 chunk reads: THIRTY-SIX in the middle of a tile — the sixteen of the
        // column's own stencil and the ring the slope share's neighbour stencils reach (2026-09-21;
        // it was sixteen before the share existed) — and every one is a node the straddling
        // chunk's tiles hold.
        let nodes = nodes_of_chunk(&lattice, key(4_000, 4_000, 0));
        assert_eq!(nodes.len(), 36);
        assert!(
            nodes
                .iter()
                .all(|&n| tile_of_node(68, n) == (Face::PosZ.index(), 0, 0))
        );
        let across = nodes_of_chunk(&lattice, key(8_456, 4_000, 0));
        assert!(
            across
                .iter()
                .all(|&n| straddle.contains(&tile_of_node(68, n)))
        );
    }

    /// ★ THE GOLDEN FIELDS round-trip through their text, pick the rows for a fine rung and the top
    /// level for the top rung, refuse a middle rung, and refuse a torn line.
    #[test]
    fn the_golden_fields_round_trip_and_pick_by_rung() {
        let (state, artifact) = moon_artifact(&home_moon_solve_words());
        let lattice = state.lattice;
        let mut rows = SparseRows::default();
        for node in nodes_of_chunk(
            &lattice,
            ChunkKey {
                face: Face::PosX,
                rung: 0,
                x: 300,
                y: 700,
                z: 0,
            },
        ) {
            let r = artifact.rows[node as usize];
            rows.0.insert(
                node,
                (
                    r.z_m,
                    r.water_m,
                    r.receiver_facies >> FACIES_SHIFT,
                    r.province,
                ),
            );
        }
        let fields = GoldenFields {
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            rows,
            // The golden top carries no water word and no coast mask (the text has no line for
            // either).
            top: PyramidField {
                water_m: Vec::new(),
                coast: None,
                counts: None,
                ..PyramidField::of(&artifact, 2, &artifact.coast_counts()).expect("level 2")
            },
        };
        let text = fields.to_text();
        assert_eq!(GoldenFields::parse(&text), Some(fields.clone()));
        assert_eq!(GoldenFields::parse("x 1 2"), None);
        assert_eq!(GoldenFields::parse("t 1"), None);
        for torn in [
            "h",
            "h 2",
            "h 2 2",
            "h x 2 0",
            "h 2 x 0",
            "h 2 2 x",
            "t",
            "t x",
            "r",
            "r 1",
            "r 1 2",
            "r 1 2 3",
            "r x 2 3 4",
            "r 1 x 3 4",
            "r 1 2 x 4",
            "r 1 2 3 x",
            "h 2 2 0\nr 1",
            "h 2 2 0\nr 1 2 3",
            "r 1 2 3 4",
            "t 5",
            "",
            "h 2 2 0\n\nt 1",
        ] {
            assert_eq!(GoldenFields::parse(torn), None, "{torn:?}");
        }
        // The airless moon states no sea; a wet one states its level.
        assert_eq!(fields.sea(), None);
        assert_eq!(artifact.sea(), None);
        let wet = GoldenFields {
            sea_m: -300,
            ..fields.clone()
        };
        assert_eq!(wet.sea(), Some(-300));
        assert_eq!(fields.field_for(&lattice, 0).map(|f| f.level()), Some(0));
        assert_eq!(fields.field_for(&lattice, 15).map(|f| f.level()), Some(2));
        // Rungs 10 to 14 read level 1 on the moon, which the golden fields do not hold.
        assert_eq!(PyramidField::level_for(&lattice, fields.levels, 10), 1);
        assert_eq!(PyramidField::level_for(&lattice, fields.levels, 14), 1);
        assert!(fields.field_for(&lattice, 10).is_none());
    }

    /// ★ THE TILE REACH (2026-09-20): the rung-9 switch at the reference pixel is 445 km; a stand
    /// 20 km over the moon sees a 121 km horizon, so the reach is that horizon plus two nodes; a
    /// stand 200 km up sees 426 km, still under the switch; a stand at the surface reaches two
    /// nodes; a negative altitude reads as the surface; with no pyramid every rung reads the rows
    /// and the top rung's switch bounds the reach. The pixel is the reference view's, as a
    /// literal (`2 · tan(22.5°) / 720`): this crate's tests keep the float fence too.
    #[test]
    fn the_tile_reach_is_the_finest_rows_rung_bounded_by_the_horizon() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let r = moon.radius_m();
        let top = moon.ladder.rungs - 1;
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let switch9 = switch_m(9, pixel);
        assert!((switch9 - 445_000.0).abs() < 1_000.0, "{switch9}");
        assert_eq!(horizon_m(r, -5.0), 0.0);
        let h20 = horizon_m(r, 20_000.0);
        assert!((h20 - 121_000.0).abs() < 1_000.0, "{h20}");
        // The stencil's two nodes and the width of the tile rung's last piece (`ring_margin_m`).
        let margin = ring_margin_m(&lattice, 2, top);
        // ★ The reach is bounded by how far the ground can be SEEN: the horizon plus the relief's
        // own horizon (the ladder's skyline admits the peaks past the smooth horizon), never by
        // the smooth horizon alone.
        let relief = 0.0;
        assert_eq!(
            tile_reach_m(&lattice, 2, top, r, relief, r + 20_000.0, pixel, 0.0),
            reach_m(r, 20_000.0, relief) + margin
        );
        let peaks = 3_000.0;
        let with_peaks = tile_reach_m(&lattice, 2, top, r, peaks, r + 20_000.0, pixel, 0.0);
        assert!(with_peaks > h20 + margin, "{with_peaks}");
        assert!(
            (with_peaks - (h20 + horizon_m(r, peaks) + margin)).abs() < 1.0e-6,
            "{with_peaks}"
        );
        let reach200 = tile_reach_m(&lattice, 2, top, r, relief, r + 200_000.0, pixel, 0.0);
        assert!(
            (reach200 - (horizon_m(r, 200_000.0) + margin)).abs() < 1.0e-6,
            "{reach200}"
        );
        // An eye under its ground reads from the eye's height over it, as the client's ladder does.
        assert_eq!(
            tile_reach_m(&lattice, 2, top, r, relief, r - 1.0, pixel, 0.0),
            horizon_m(r, EYE_HEIGHT_M) + margin
        );
        // Far enough out the ladder's OUTER EDGE bounds the reach: the switch distance times the
        // band's hysteresis and the ask's slack, a stand 5 000 km up.
        let asked9 = switch_m(9, pixel) * ASK_HYSTERESIS_OUT * (1.0 + ASK_SLACK);
        assert_eq!(
            tile_reach_m(&lattice, 2, top, r, relief, r + 5.0e6, pixel, 0.0),
            asked9 + margin
        );
        // No pyramid: every rung reads the rows; the top rung's asked edge (over 7 100 km on the
        // moon) stands past the 5 300 km horizon, which bounds instead.
        assert!(switch_m(top, pixel) > horizon_m(r, 5.0e6));
        assert_eq!(
            tile_reach_m(&lattice, 0, top, r, relief, r + 5.0e6, pixel, 0.0),
            horizon_m(r, 5.0e6) + ring_margin_m(&lattice, 0, top)
        );
    }

    /// ★ THE FIELD'S OWN STEP AT A HANDOVER (2026-09-23, ruling W17): ZERO where both rungs read
    /// ONE field, and the field's own slope over HALF the node it folds into where the level
    /// changes under them. On the home planet the one swap a hull pilot can see is rungs 9 → 10,
    /// where the artifact's ROWS hand the ground to pyramid level 1.
    ///
    /// ★ RED BEFORE W17: `handover_step_m` read the octave table alone, so this step was ZERO
    /// everywhere and ruling T7's rules 2 and 3 slept through the only swap that needed them —
    /// MEASURED at up to 1 442.5 m of moved ground, 1.41 cells of the rung that takes over.
    #[test]
    fn the_field_states_its_own_step_only_where_the_level_changes() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut levels = 0u32;
        while lattice.coarser(levels + 1).is_some() {
            levels += 1;
        }
        assert!(levels >= 2, "the home planet folds a pyramid: {levels}");
        // Every rung under the swap reads the rows, so the field costs nothing.
        for rung in 0..9u8 {
            assert_eq!(
                field_step_m(&body, &lattice, levels, rung),
                0.0,
                "rung {rung}"
            );
        }
        // The swap itself: the slope over half level 1's node, and nothing else.
        let slope = crate::units::share_of_q28(body.slope_ref());
        let level1 = lattice.coarser(1).expect("a level");
        assert_eq!(
            field_step_m(&body, &lattice, levels, 9),
            slope * level1.node_m() / (2.0 * std::f64::consts::SQRT_2)
        );
        assert!(field_step_m(&body, &lattice, levels, 9) > 0.0);
        // Rungs 10 to 13 read level 1 alike, so nothing is paid between them.
        for rung in 10..14u8 {
            assert_eq!(
                field_step_m(&body, &lattice, levels, rung),
                0.0,
                "rung {rung}"
            );
        }
        // And a holder with no pyramid at all pays nothing anywhere: the ladder before W17.
        assert_eq!(field_step_m(&body, &lattice, 0, 9), 0.0);
    }

    /// ★ THE TILE RING IS FLOORED BY THE HANDOVER IT MUST COVER (2026-09-23, ruling W17): the
    /// shard ships the tiles out to the very distance the client's ladder asks at, so a rung whose
    /// step pushes its own switch out never waits on a tile nobody sent.
    #[test]
    fn the_tile_ring_is_floored_by_the_handover_it_must_cover() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let top = body.ladder.rungs - 1;
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let mut levels = 0u32;
        while lattice.coarser(levels + 1).is_some() {
            levels += 1;
        }
        // The finest rung that reads the rows on the home planet is rung 9.
        let rung = tile_rung(&lattice, levels, top);
        assert_eq!(rung, 9);
        let step = body.step_bound_m(rung) + field_step_m(&body, &lattice, levels, rung);
        // The floor stands PAST the tier rule's own switch distance: that is the defect's cure.
        let floor = switch_floor_m(step, pixel);
        assert!(
            floor > switch_m(rung, pixel),
            "the step {step} floors at {floor}"
        );
        // A zero step floors nothing, and the reach is the one every flight before W17 flew.
        assert_eq!(switch_floor_m(0.0, pixel), 0.0);
        assert_eq!(switch_floor_m(-1.0, pixel), 0.0);
        let r = body.radius_m();
        let high = r + 5.0e6;
        let before = tile_reach_m(&lattice, levels, top, r, 0.0, high, pixel, 0.0);
        let after = tile_reach_m(&lattice, levels, top, r, 0.0, high, pixel, step);
        assert!(after > before, "{after} against {before}");
        let owed = (switch_floor_m(step, pixel) - switch_m(rung, pixel))
            * ASK_HYSTERESIS_OUT
            * (1.0 + ASK_SLACK);
        assert!(
            (after - before - owed).abs() < 1.0e-6,
            "{after} - {before} against {owed}"
        );
    }

    /// ★ THE TILE REACH READS THE EYE OVER THE GROUND IT STANDS ON (2026-10-01), the client's own
    /// ground: at the picture gate's seam stand the eye stands 863 m over the home planet's radius
    /// and 3 283 m over the dry sea floor (MEASURED), and the reach over the floor is the client's
    /// ring — longer than the one over the radius, which named 6 tiles while the client's chunks
    /// waited on 8 more.
    /// The whole ring holds the reach over any ground, so a host that cannot read the ground serves
    /// within it and never falls short.
    #[test]
    fn the_tile_reach_reads_the_eye_over_the_ground_it_stands_on() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let top = body.ladder.rungs - 1;
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let mut levels = 0u32;
        while lattice.coarser(levels + 1).is_some() {
            levels += 1;
        }
        let rung = tile_rung(&lattice, levels, top);
        let step = body.step_bound_m(rung) + field_step_m(&body, &lattice, levels, rung);
        let r = body.radius_m();
        let relief = body.relief_bound_m(0);
        let margin = ring_margin_m(&lattice, levels, top);
        let eye = r + 863.0;
        let floor = eye - 3_283.0;
        let over_radius = tile_reach_m(&lattice, levels, top, r, relief, eye, pixel, step);
        let over_floor = tile_reach_m(&lattice, levels, top, floor, relief, eye, pixel, step);
        assert!(
            over_floor > over_radius + 50_000.0,
            "{over_floor} against {over_radius}"
        );
        assert_eq!(over_floor, reach_m(floor, 3_283.0, relief) + margin);
        // The whole ring holds every reach: any ground from the relief's floor to its top, from
        // an eye on the ground to one in high orbit.
        let ring = tile_ring_m(&lattice, levels, top, pixel, step);
        for k in 0..=8 {
            let ground = r - relief + 2.0 * relief * f64::from(k) / 8.0;
            for lift in [0.0, 1_000.0, 20_000.0, 2.0e6] {
                let reach = tile_reach_m(
                    &lattice,
                    levels,
                    top,
                    ground,
                    relief,
                    ground + lift,
                    pixel,
                    step,
                );
                assert!(reach <= ring, "{reach} past {ring} over {ground} at {lift}");
            }
        }
        // High enough, the reach IS the ring: the horizon no longer binds.
        assert_eq!(
            tile_reach_m(&lattice, levels, top, r, relief, r + 2.0e6, pixel, step),
            ring
        );
        // The floor: an eye over its ground keeps its height; one at or under it reads the eye's.
        assert_eq!(floored_altitude_m(300.0), 300.0);
        assert_eq!(floored_altitude_m(0.0), EYE_HEIGHT_M);
        assert_eq!(floored_altitude_m(-10.0), EYE_HEIGHT_M);
    }

    /// ★ EVERY NODE WITHIN THE REACH LIES IN A NAMED TILE, ALONG A CUBE'S EDGE TOO (2026-10-01): at the
    /// picture gate's seam stand — the eye over the home planet's +X face at node (270, 0), on the
    /// edge it shares with −Z, and the reach the client's ring over the solved floor (562 921 m),
    /// both MEASURED — every node of the two faces in the band along that edge whose chord from the
    /// eye's node is within the reach stands in a named tile, among them the two tiles the client's
    /// rung-9 chunk 491 km off read. RED at first: the candidates were a square of nodes counted by the
    /// lattice's mean node, which stopped at node 201 and named neither (0, 2, 0) nor (5, 2, 18).
    #[test]
    fn every_node_within_the_reach_lies_in_a_named_tile() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let eye_m: [f64; 3] = [
            4_260_506.578_995_488,
            -1_980_883.400_220_961,
            -4_260_506.578_995_488,
        ];
        let len = (eye_m[0] * eye_m[0] + eye_m[1] * eye_m[1] + eye_m[2] * eye_m[2]).sqrt();
        let dir = [eye_m[0] / len, eye_m[1] / len, eye_m[2] / len];
        let reach = 562_921.0;
        let named: BTreeSet<(u8, u32, u32)> =
            tiles_within(&lattice, dir, reach).into_iter().collect();
        assert!(named.contains(&(0, 2, 0)), "{named:?}");
        assert!(named.contains(&(5, 2, 18)), "{named:?}");
        let e = lattice.edge as i32;
        let eye = lattice.index(Face::PosX, 270, 0);
        let band = 150;
        let mut checked = 0usize;
        for (face, js) in [(Face::PosX, 0..band), (Face::NegZ, e - band..e)] {
            for j in js {
                for i in 0..e {
                    let node = lattice.index(face, i, j);
                    if f64::from(lattice.chord_m(eye, node)) <= reach {
                        checked += 1;
                        let tile = tile_of_node(lattice.edge, node);
                        assert!(
                            named.contains(&tile),
                            "node ({face:?}, {i}, {j}) in {tile:?} not named in {named:?}"
                        );
                    }
                }
            }
        }
        assert!(checked > 5_000, "{checked}");
    }

    /// ★ EVERY TILE WITHIN A LEVEL'S REACH IS NAMED, NEAR A CUBE'S CORNER TOO (F8-15d, 2026-12-22): three faces meet at a
    /// corner of the cube, and there a face's two axes stand at 120° to each other, so a disc of the ground reaches farther
    /// along an axis' count than the axis' own walk. For eyes 2 m over the home planet, from a corner of the cube to a
    /// face's middle, and one 600 km up, every 128 m and every 16 m tile whose cells come within the level's widest reach
    /// is named, against a pass over every tile of the six faces.
    ///
    /// **Example.** A pilot walks 300 km from the corner where three faces of the planet's cube meet: the far hills on the
    /// third face stand within the reach, so their tiles must come too, or the loading screen waits for them for good.
    #[test]
    fn every_tile_within_a_levels_reach_is_named_near_a_cubes_corner_too() {
        use crate::fine::level::FineLevel;
        let body = crate::home::home_planet();
        let lattice = body.macro_lattice().expect("a lattice");
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let band = (-6_000, 8_000, 0i16);
        let r = body.radius_m();
        let banded = body
            .with_fine_band_m(band.0, band.1, band.2)
            .unwrap_or(body);
        let (low, high) = banded.ground_range_m();
        let mut missing = Vec::new();
        for (level, a, b, up) in [
            (FineLevel::L1, 0.999, 0.999, 2.0),
            (FineLevel::L1, 0.999, 0.9, 2.0),
            (FineLevel::L1, 0.95, 0.95, 2.0),
            (FineLevel::L1, 0.9, 0.7, 2.0),
            (FineLevel::L1, 0.8, 0.8, 2.0),
            (FineLevel::L1, 0.999, 0.0, 2.0),
            (FineLevel::L1, 0.0, 0.0, 2.0),
            (FineLevel::L1, 0.95, 0.9, 600_000.0),
            (FineLevel::L2, 0.999, 0.999, 2.0),
            (FineLevel::L2, 0.999, 0.99, 2.0),
        ] {
            let dir = vd_seed::bend::direction(Face::PosX, a, b);
            let radial = r + up;
            let named: BTreeSet<(u8, u32, u32)> =
                fine_needs_of_head(level, &body, band, dir, radial, pixel)
                    .into_iter()
                    .map(|(tile, _)| tile)
                    .collect();
            let reaches = level_reaches(
                level,
                &banded,
                &lattice,
                radial,
                (r + low, r + high),
                high,
                pixel,
            );
            let (_, widest) = reaches[0];
            let tile_nodes = 1u32 << level.tile_nodes_shift();
            let side = lattice.edge.div_ceil(tile_nodes);
            let mut held = 0usize;
            let mut left_out = 0usize;
            let mut nearest = f64::INFINITY;
            for f in 0..6u8 {
                for tx in 0..side {
                    for ty in 0..side {
                        let least = tile_least_m(&lattice, (f, tx, ty), tile_nodes, dir) * r;
                        if least <= widest {
                            held += 1;
                            if !named.contains(&(f, tx, ty)) {
                                left_out += 1;
                                nearest = nearest.min(least);
                            }
                        }
                    }
                }
            }
            println!(
                "{level:?} at ({a}, {b}) {up} m up: {held} tiles within {widest:.0} m, {} named, {left_out} left out, the nearest {nearest:.0} m",
                named.len()
            );
            if left_out > 0 {
                missing.push((a, b, left_out));
            }
        }
        assert_eq!(missing, Vec::new());
    }

    /// ★ THE TILES WITHIN A REACH (2026-09-21): a direction with no length falls behind every
    /// face and names no tile; a reach under one node names the one tile the direction stands on;
    /// a wide reach names a block of tiles on that face, the nearest first.
    ///
    /// **Example.** A session over the moon's +Z pole asks the shard what it can see: the tile
    /// under its feet arrives first, and the ring of tiles around it follows.
    #[test]
    fn a_tiles_least_distance_never_passes_any_of_its_cells() {
        // ★ THE LEAST DISTANCE (the speed work, 2026-10-21; exact since F8-15d): on the home moon's lattice, for eyes over a
        // face's middle, near its edge, at a cube corner and on another face, every point of a tile's cells — a grid over
        // its face span, edges and corners included — stands at least `tile_least_m` from the eye, and the nearest of them
        // stands no farther past it than half a step of the grid — for the rows' tiles (64 nodes, nearly a face), the 128 m
        // tiles (eight nodes) and the 16 m tiles (one node).
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let edge = lattice.edge;
        let chord = |p: [f64; 3], q: [f64; 3]| -> f64 {
            let (x, y, z) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
            (x * x + y * y + z * z).sqrt()
        };
        let unit = |v: [f64; 3]| -> [f64; 3] {
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / len, v[1] / len, v[2] / len]
        };
        let eyes = [
            unit([0.0, 0.0, 1.0]),
            unit([0.93, 0.05, 1.0]),
            unit([1.0, 1.0, 1.0]),
            unit([-1.0, 0.3, 0.2]),
        ];
        let mut tested = 0usize;
        let mut positive = 0usize;
        for tile_nodes in [TILE_EDGE, 8, 1] {
            let tiles_a_side = edge.div_ceil(tile_nodes);
            for eye in eyes {
                for f in 0..6u8 {
                    let face = Face::from_index(f).expect("a face");
                    for tx in (0..tiles_a_side).step_by(3) {
                        for ty in (0..tiles_a_side).step_by(5) {
                            let least = tile_least_m(&lattice, (f, tx, ty), tile_nodes, eye);
                            let span = |t: u32| {
                                let lo = t * tile_nodes;
                                let hi = (lo + tile_nodes).min(edge);
                                (
                                    vd_seed::ladder::corner_param(lo as i32, edge),
                                    vd_seed::ladder::corner_param(hi as i32, edge),
                                )
                            };
                            let ((a0, a1), (b0, b1)) = (span(tx), span(ty));
                            let mut nearest = f64::INFINITY;
                            for u in 0..=8 {
                                for v in 0..=8 {
                                    let a = a0 + (a1 - a0) * f64::from(u) / 8.0;
                                    let b = b0 + (b1 - b0) * f64::from(v) / 8.0;
                                    let k = chord(eye, vd_seed::bend::direction(face, a, b));
                                    if k < nearest {
                                        nearest = k;
                                    }
                                }
                            }
                            assert!(
                                least <= nearest + 1e-12,
                                "tile {f}/{tx}/{ty} of {tile_nodes}: least {least} past its cells' {nearest}"
                            );
                            // A step of the grid is an eighth of the tile; a face's node spans a quarter turn over the edge.
                            let step = std::f64::consts::FRAC_PI_2 * f64::from(tile_nodes)
                                / f64::from(edge)
                                / 8.0;
                            assert!(
                                least + 0.75 * step >= nearest,
                                "tile {f}/{tx}/{ty} of {tile_nodes}: least {least} far under its cells' {nearest}"
                            );
                            tested += 1;
                            positive += usize::from(least > 0.0);
                        }
                    }
                }
            }
        }
        assert!(tested > 1_000, "{tested}");
        // Not a bound by zero: most tiles stand away from every eye.
        assert!(positive * 2 > tested, "{positive} of {tested}");
        // The tile under the eye is zero away; a face no face holds, or a direction with no length, is named.
        let mid = vd_seed::ladder::index_of(0.0, edge) as u32;
        assert_eq!(
            tile_least_m(&lattice, (Face::PosZ.index(), mid / 8, mid / 8), 8, eyes[0]),
            0.0
        );
        assert_eq!(tile_least_m(&lattice, (6, 0, 0), 8, eyes[0]), 0.0);
        assert_eq!(
            tile_least_m(&lattice, (Face::NegZ.index(), 0, 0), 8, [0.0, 0.0, 0.0]),
            0.0
        );
    }

    #[test]
    fn the_least_fine_reach_is_the_finest_level_any_fine_level_names() {
        // ★ SEND-AHEAD'S STEP (ruling B86 item 4): low over the ground the 16 m level's whole reach; high up a coarser one,
        // never shorter than a finer; nothing where no level names a tile (too high for the coarsest, or a dry body).
        use crate::fine::level::FineLevel;
        let body = crate::home::home_planet();
        let lattice = body.macro_lattice().expect("a lattice");
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let band = (-6_000, 8_000, 0);
        let r = body.radius_m();
        let banded = body
            .with_fine_band_m(band.0, band.1, band.2)
            .unwrap_or(body);
        let (low, high) = banded.ground_range_m();
        let reaches = |level: FineLevel, radial: f64| {
            level_reaches(
                level,
                &banded,
                &lattice,
                radial,
                (r + low, r + high),
                high,
                pixel,
            )
        };
        let low_eye = r + high + 3_000.0;
        let least = fine_reach_least_of_head(&body, band, low_eye, pixel).expect("a reach");
        assert_eq!(
            Some(least),
            reaches(FineLevel::L2, low_eye).last().map(|&(_, x)| x)
        );
        let up = r + 600_000.0;
        let least_up = fine_reach_least_of_head(&body, band, up, pixel).expect("a reach");
        assert!(reaches(FineLevel::L2, up).is_empty());
        assert_eq!(
            Some(least_up),
            reaches(FineLevel::L1, up).last().map(|&(_, x)| x)
        );
        assert!(least_up > least, "{least_up} {least}");
        assert_eq!(
            fine_reach_least_of_head(&body, band, r + 5.0e7, pixel),
            None
        );
        assert_eq!(
            fine_reach_least_of_head(&body, (band.0, band.1, DRY_M), low_eye, pixel),
            None
        );
    }

    #[test]
    fn the_standing_trees_reach_a_tile_within_eight_kilometres_of_a_view() {
        // ★ THE STANDING TREES BY DISTANCE (the plants' design §5; desc23): the tile under a view 2 km over the band's top is within,
        // the same view 20 km up is not, a tile far along the ground is not, and a dry body names none.
        use crate::fine::level::FineLevel;
        let body = crate::home::home_planet();
        let band = (-6_000, 8_000, 0i16);
        let r = body.radius_m();
        let top = r + body
            .with_fine_band_m(band.0, band.1, band.2)
            .unwrap_or(body)
            .ground_range_m()
            .1;
        let dir = [0.6, 0.0, 0.8];
        let needs = fine_needs_of_head(
            FineLevel::L2,
            &body,
            band,
            dir,
            top + 2_000.0,
            0.828_427_124_746_190_1 / 720.0,
        );
        let (under, _) = *needs.first().expect("a tile under the view");
        assert!(trees_within_of_head(
            &body,
            band,
            under,
            &[(dir, top + 2_000.0)]
        ));
        assert!(!trees_within_of_head(
            &body,
            band,
            under,
            &[(dir, top + 20_000.0)]
        ));
        let lattice = body.macro_lattice().expect("a lattice");
        let tile_nodes = 1u32 << FineLevel::L2.tile_nodes_shift();
        let far = needs
            .iter()
            .map(|&(t, _)| t)
            .find(|&t| tile_least_m(&lattice, t, tile_nodes, dir) * r > PLANTS_TREES_REACH_M)
            .expect("a tile past the reach");
        assert!(!trees_within_of_head(&body, band, far, &[(dir, top)]));
        assert!(trees_within_of_head(
            &body,
            band,
            far,
            &[(dir, top), (lattice_dir(&lattice, far, tile_nodes), top)]
        ));
        assert!(!trees_within_of_head(
            &body,
            (band.0, band.1, DRY_M),
            under,
            &[(dir, top)]
        ));
        assert!(!trees_within_of_head(&body, band, under, &[]));
    }

    /// A tile's centre direction (the trees' reach test's second view), as [`tile_least_m`] reads it.
    fn lattice_dir(
        lattice: &MacroLattice,
        (f, tx, ty): (u8, u32, u32),
        tile_nodes: u32,
    ) -> [f64; 3] {
        let face = Face::from_index(f).expect("a face");
        let mid = |t: u32| {
            let lo = t * tile_nodes;
            let hi = (lo + tile_nodes).min(lattice.edge);
            0.5 * (vd_seed::ladder::corner_param(lo as i32, lattice.edge)
                + vd_seed::ladder::corner_param(hi as i32, lattice.edge))
        };
        vd_seed::bend::direction(face, mid(tx), mid(ty))
    }

    #[test]
    fn the_lanes_body_names_the_fine_needs_the_gateways_names() {
        // ★ THE CLIENT'S DISK CACHE NAMES THE GATEWAY'S TILES (ruling B86 item 7): the client's lane holds the body with
        // the head's sea and band on it (`ChunkLane::state_artifact`), the gateway the body its bag builds; the one call
        // bands the body itself, so both name the same tiles at the same levels, low over the ground and high up.
        use crate::fine::level::FineLevel;
        let body = crate::home::home_planet();
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let band = (-6_000, 8_000, 0i16);
        let wet = body.with_sea_m(Some(i32::from(band.2)));
        let lane = wet.with_fine_band_m(band.0, band.1, band.2).unwrap_or(wet);
        let r = body.radius_m();
        for (dir, radial) in [
            ([0.6, 0.0, 0.8], r + 9_000.0),
            ([0.0, -0.6, 0.8], r + 60_000.0),
            ([0.48, 0.6, 0.64], r + 600_000.0),
        ] {
            for level in [FineLevel::L1, FineLevel::L2] {
                assert_eq!(
                    fine_needs_of_head(level, &lane, band, dir, radial, pixel),
                    fine_needs_of_head(level, &body, band, dir, radial, pixel),
                    "{level:?} at {radial}"
                );
            }
        }
        assert!(
            !fine_needs_of_head(
                FineLevel::L1,
                &lane,
                band,
                [0.6, 0.0, 0.8],
                r + 9_000.0,
                pixel
            )
            .is_empty()
        );
    }

    #[test]
    fn the_fine_needs_name_each_tile_by_its_cells_at_its_finest_reach_nearest_first() {
        // ★ THE RULE BY THE TILE'S CELLS (the speed work, 2026-10-21), on the home planet's lattice: a tile is named when
        // its cells come within the coarsest level's reach, at the finest level whose reach they come within — never past
        // the reach, never a finer level than its cells reach — the nearest first, and inside a disc one tile wider than
        // the reach. An eye too high for a level's ask names nothing at it.
        use crate::fine::level::FineLevel;
        let body = crate::home::home_planet();
        let lattice = body.macro_lattice().expect("a lattice");
        let radius = body.radius_m();
        let levels = pyramid_levels(&lattice);
        // The reference view's pixel (`vd_core::geometry::drawable_theta_min_rad`: 2·tan(22.5°) over 720 rows).
        let pixel = 0.828_427_124_746_190_1 / 720.0;
        let dir = {
            let v: [f64; 3] = [0.6, -0.4, -0.62];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / len, v[1] / len, v[2] / len]
        };
        let ground = (radius - 2_000.0, radius + 4_000.0);
        let relief = 8_000.0;
        for (level, height) in [
            (FineLevel::L1, 3_000.0),
            (FineLevel::L2, 3_000.0),
            (FineLevel::L1, 600_000.0),
            (FineLevel::L2, 600_000.0),
            (FineLevel::L1, 20_000_000.0),
        ] {
            let radial = radius + height;
            let named = fine_needs(level, &body, &lattice, dir, radial, ground, relief, pixel);
            let tile_nodes = 1u32 << level.tile_nodes_shift();
            let reach = |k: u8| {
                let rung = level.rung() + k;
                let cell_m = f64::from(vd_seed::ladder::cell_m(rung));
                fine_reach_m(
                    rung,
                    ground,
                    relief,
                    radial,
                    pixel,
                    fine_level_margin_m(cell_m),
                    handover_step_m(&body, &lattice, levels, rung),
                )
            };
            let top = level.top_rung() - level.rung();
            let Some(widest) = reach(top) else {
                assert_eq!(named, Vec::new(), "{level:?} at {height} m");
                continue;
            };
            assert!(!named.is_empty(), "{level:?} at {height} m");
            let wider: BTreeSet<(u8, u32, u32)> = tiles_within_of(
                &lattice,
                dir,
                widest + lattice.node_m() * f64::from(tile_nodes),
                tile_nodes,
            )
            .into_iter()
            .collect();
            for &(tile, k) in &named {
                assert!(wider.contains(&tile), "{tile:?}");
                let least =
                    tile_least_m(&lattice, tile, tile_nodes, dir) * lattice.radius_m().to_f64();
                assert!(
                    least <= reach(k).expect("a named level's reach"),
                    "{tile:?} at {k}"
                );
                if k > 0 {
                    assert!(
                        reach(k - 1).is_none_or(|r| least > r),
                        "{tile:?} named {k}, a finer reach holds it"
                    );
                }
            }
            // Every tile of the wider disc that the rule leaves out stands past the widest reach.
            let kept: BTreeSet<(u8, u32, u32)> = named.iter().map(|&(t, _)| t).collect();
            for tile in wider.difference(&kept) {
                let least =
                    tile_least_m(&lattice, *tile, tile_nodes, dir) * lattice.radius_m().to_f64();
                assert!(
                    least > widest,
                    "{tile:?} left out at {least} within {widest}"
                );
            }
            // The nearest first, by the order that the wider disc's walk gives.
            let order: Vec<(u8, u32, u32)> = tiles_within_of(
                &lattice,
                dir,
                widest + lattice.node_m() * f64::from(tile_nodes),
                tile_nodes,
            )
            .into_iter()
            .filter(|t| kept.contains(t))
            .collect();
            assert_eq!(named.iter().map(|&(t, _)| t).collect::<Vec<_>>(), order);
            // 3 km over the ground the tile under the eye is read whole; 600 km up no 128 m tile is read finer than level 2.
            let finest = named.iter().map(|&(_, k)| k).min().expect("named");
            if height < 10_000.0 {
                assert_eq!(finest, 0, "{level:?}");
            } else {
                assert!(finest >= 1, "{level:?} {finest}");
            }
        }
    }

    #[test]
    fn the_tiles_within_a_reach_come_nearest_first() {
        use vd_seed::ladder::index_of;
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        // A direction with no length: every face axis reads zero, so the face is behind the eye.
        let nothing = tiles_within(&lattice, [0.0, 0.0, 0.0], 100_000.0);
        assert_eq!(nothing, Vec::new());
        // A reach under one node still names the one tile the direction stands on.
        let dir = [0.0, 0.0, 1.0];
        let mid = index_of(0.0, lattice.edge);
        let under = tile_of_node(lattice.edge, lattice.index(Face::PosZ, mid, mid));
        assert_eq!(
            tiles_within(&lattice, dir, lattice.node_m() / 4.0),
            vec![under]
        );
        // A reach of the chord from the centre node to the node two before the face's edge names a
        // block of tiles on the face the eye looks at, and no other: the reach stays inside the
        // face (the moon's face is 68 nodes, two tiles). The reach is a chord: an arc of half a
        // face is 2.5 % longer than its chord, and would cross the edge by a node.
        let edge_i = lattice.edge as i32;
        let quarter = f64::from(lattice.chord_m(
            lattice.index(Face::PosZ, mid, mid),
            lattice.index(Face::PosZ, edge_i - 3, mid),
        ));
        let wide = tiles_within(&lattice, dir, quarter);
        let count = wide.len();
        assert!(count > 1, "{count}");
        assert_eq!(wide[0], under);
        assert_eq!(
            wide.iter()
                .filter(|&&(f, _, _)| f != Face::PosZ.index())
                .count(),
            0
        );
        // The nearest first: the angle from each tile's centre node to the direction never falls
        // along the list.
        let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        let angle = |&(f, tx, ty): &(u8, u32, u32)| -> f64 {
            let face = Face::from_index(f).expect("a face");
            let (cx, cy) = (
                (tx * TILE_EDGE + tile_width(lattice.edge, tx) / 2) as i32,
                (ty * TILE_EDGE + tile_width(lattice.edge, ty) / 2) as i32,
            );
            let d = lattice.direction(lattice.index(face, cx, cy));
            let v: Vec<f64> = d.iter().map(|g| g.raw() as f64 / unit).collect();
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            -(v[0] * dir[0] + v[1] * dir[1] + v[2] * dir[2]) / len
        };
        let keys: Vec<f64> = wide.iter().map(angle).collect();
        let mut sorted = keys.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(keys, sorted);
        // ★ ACROSS A CUBE EDGE: an eye near the +Z face's +u edge with a reach past it is served
        // the partner face's first tiles too — the tiles a chunk across the seam reads.
        let near_edge = lattice.index(Face::PosZ, lattice.edge as i32 - 2, mid);
        let d = lattice.direction(near_edge);
        let v: Vec<f64> = d.iter().map(|g| g.raw() as f64 / unit).collect();
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let edge_dir = [v[0] / len, v[1] / len, v[2] / len];
        let across = tiles_within(&lattice, edge_dir, 8.0 * lattice.node_m());
        let faces: BTreeSet<u8> = across.iter().map(|&(f, _, _)| f).collect();
        assert!(faces.contains(&Face::PosZ.index()), "{across:?}");
        assert_eq!(faces.len(), 2, "the partner face too: {across:?}");
        let key = ChunkKey {
            face: Face::PosZ,
            rung: 0,
            x: (lattice.edge as i32 * lattice.cells_per_node as i32 - 1) / CHUNK_EDGE as i32,
            y: (mid * lattice.cells_per_node as i32) / CHUNK_EDGE as i32,
            z: 0,
        };
        for tile in tiles_of_chunk(&lattice, key) {
            assert!(across.contains(&tile), "{tile:?} not in {across:?}");
        }
        // A reach past the whole body names every tile of the six faces, once.
        let all = tiles_within(
            &lattice,
            dir,
            10.0 * f64::from(lattice.edge) * lattice.node_m(),
        );
        let per_edge = lattice.edge.div_ceil(TILE_EDGE) as usize;
        assert_eq!(all.len(), 6 * per_edge * per_edge);
        assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), all.len());
        // A direction or a reach that is no number names nothing (and ends at once).
        let nan = [f64::NAN, 0.0, 1.0];
        assert_eq!(tiles_within(&lattice, nan, quarter), Vec::new());
        assert_eq!(tiles_within(&lattice, dir, f64::NAN), Vec::new());
    }

    /// ★ THE DRAWN RANGE HOLDS EVERY READ (ruling B55): on the moon's field with a 6 km spike and a
    /// 7 km pit dug into it — the pit on a face's edge, so its stencils cross the seam — every `Z`
    /// a column reads near them, through the rows at the node's rung and at the half and quarter
    /// node, and through pyramid levels 1 and 2 at their own rungs, stands inside the artifact's
    /// drawn range; and the range reaches past the spike and the pit by the spline's overshoot.
    #[test]
    fn the_drawn_range_holds_every_read_at_every_level() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let words = home_moon_solve_words();
        let mut state = MacroSolve::new(&moon).expect("a state");
        let spike = lattice.index(Face::PosX, 40, 40);
        let pit = lattice.index(Face::NegY, 0, 30);
        state.z[spike as usize] += 6_000 * crate::solve::Z_STEPS_PER_M;
        state.z[pit as usize] -= 7_000 * crate::solve::Z_STEPS_PER_M;
        let climate = crate::climate::climate(&moon, &lattice, &words, &state.z, None);
        let facies = vec![0u8; state.node_count()];
        let artifact = Artifact::of(&state, &facies, &climate, false);
        let (lo, hi) = artifact.drawn_range_m(&lattice);
        let row_max = artifact
            .rows
            .iter()
            .map(|r| i32::from(r.z_m))
            .max()
            .expect("rows");
        let row_min = artifact
            .rows
            .iter()
            .map(|r| i32::from(r.z_m))
            .min()
            .expect("rows");
        assert!(hi > row_max, "{hi} against the highest node {row_max}");
        assert!(lo < row_min, "{lo} against the lowest node {row_min}");
        let unit = f64::from(1u32 << LENGTH_BITS) * STEPS_PER_M as f64;
        let inside = |z: Gi| {
            let m = z.raw() as f64 / unit;
            assert!(m >= f64::from(lo), "{m} under {lo}");
            assert!(m <= f64::from(hi), "{m} over {hi}");
        };
        let counts = artifact.coast_counts();
        let reads =
            |at: &MacroLattice, field: &dyn ZField, rung: u8, (face, i, j): (Face, i32, i32)| {
                // The cells of `rung` over the node block around (i, j), every one of them.
                let per = 1i32 << (13 - i32::from(rung.min(13)));
                for dj in -3 * per..3 * per {
                    for di in -3 * per..3 * per {
                        let ci = (i * per + di).clamp(0, (at.edge as i32) * per - 1);
                        let cj = (j * per + dj).clamp(0, (at.edge as i32) * per - 1);
                        inside(sample_z(at, field, face, rung, ci, cj).expect("a read"));
                    }
                }
            };
        for rung in [11u8, 12, 13] {
            reads(&lattice, &artifact, rung, (Face::PosX, 40, 40));
            reads(&lattice, &artifact, rung, (Face::NegY, 0, 30));
        }
        for level in 1..=2u32 {
            let at = lattice.coarser(level).expect("a level");
            let field = PyramidField::of(&artifact, level, &counts).expect("the level");
            reads(&at, &field, 13, (Face::PosX, 40 >> level, 40 >> level));
            reads(&at, &field, 13, (Face::NegY, 0, 30 >> level));
        }
    }

    /// ★ A BODY THAT HOLDS WATER WHOSE SOLVE SETTLED NO LEVEL states a DRY artifact (2026-09-21):
    /// the body's own word is not enough — the state must name a sea as well.
    ///
    /// **Example.** The moon's charter names water, but a fresh state holds no settled sea, so the
    /// artifact the shard ships says DRY and every column reads the body's own level instead.
    #[test]
    fn a_water_body_with_no_settled_sea_states_a_dry_artifact() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let words = home_moon_solve_words();
        let mut state = MacroSolve::new(&moon).expect("a state");
        state.sea_z = i32::MIN;
        let climate = crate::climate::climate(&moon, &lattice, &words, &state.z, None);
        let facies = vec![0u8; state.node_count()];
        let artifact = Artifact::of(&state, &facies, &climate, true);
        assert_eq!(artifact.sea(), None);
    }

    /// ★ THE PYRAMID AS A FIELD: level 1 over the moon's coarser lattice reads the block means, the
    /// level a rung reads climbs with the rung, and a read at a coarse rung through the level agrees
    /// with the read through the rows to within the block mean's own error.
    #[test]
    fn a_pyramid_level_reads_as_a_coarse_field() {
        let (state, artifact) = moon_artifact(&home_moon_solve_words());
        let lattice = state.lattice;
        let level1 = PyramidField::of(&artifact, 1, &artifact.coast_counts()).expect("level 1");
        let coarse = lattice.coarser(1).expect("a level");
        assert_eq!(level1.z_m.len(), coarse.node_count());
        assert_eq!(
            PyramidField::of(&artifact, 3, &artifact.coast_counts()),
            None
        );
        assert_eq!(
            PyramidField::of(&artifact, 0, &artifact.coast_counts()),
            None
        );
        // The rows for a chunk narrower than four nodes (rung 9: 3.9 nodes); from rung 10 the
        // finest level whose node is at least the cell: level 1 (16 km nodes) from rung 10 to
        // rung 14 (16 km cells), level 2 at rung 15 (32 km cells), the last the moon has from
        // there up; no pyramid, no level.
        assert_eq!(PyramidField::level_for(&lattice, 2, 9), 0);
        assert_eq!(PyramidField::level_for(&lattice, 2, 10), 1);
        assert_eq!(PyramidField::level_for(&lattice, 2, 11), 1);
        assert_eq!(PyramidField::level_for(&lattice, 2, 13), 1);
        assert_eq!(PyramidField::level_for(&lattice, 2, 14), 1);
        assert_eq!(PyramidField::level_for(&lattice, 2, 15), 2);
        assert_eq!(PyramidField::level_for(&lattice, 2, 20), 2);
        assert_eq!(PyramidField::level_for(&lattice, 0, 13), 0);
        // The read through level 1 on the coarser lattice at the cell that is one coarse node.
        let fine_node = lattice.index(Face::PosZ, 20, 30);
        let via_rows = sample_z(&lattice, &artifact, Face::PosZ, 13, 20, 30).expect("rows");
        let via_level = sample_z(&coarse, &level1, Face::PosZ, 14, 10, 15).expect("level");
        let unit = f64::from(1u32 << LENGTH_BITS) * STEPS_PER_M as f64;
        let rows_m = via_rows.raw() as f64 / unit;
        let level_m = via_level.raw() as f64 / unit;
        let own = f64::from(artifact.rows[fine_node as usize].z_m);
        assert!((rows_m - own).abs() < 1.0, "{rows_m} vs {own}");
        // The level's node is the mean of four rows: it stands within the block's own spread.
        let block: Vec<f64> = [(20, 30), (21, 30), (20, 31), (21, 31)]
            .iter()
            .map(|&(i, j)| f64::from(artifact.rows[lattice.index(Face::PosZ, i, j) as usize].z_m))
            .collect();
        let mut sorted = block.clone();
        sorted.sort_by(f64::total_cmp);
        let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
        assert!(level_m >= lo - 1.0, "{level_m} under {lo}");
        assert!(level_m <= hi + 1.0, "{level_m} over {hi}");
    }

    /// ★ THE NODE AND THE FRACTION: at rung 13 on the moon (a node is 2¹³ cells) cell `i` is node
    /// `i` at fraction zero; at rung 0 the first cell lies half a node before node 0, so it reads
    /// node −1 at fraction one half plus half a cell; the last cell of the face reads the node past
    /// the edge.
    #[test]
    fn node_and_fraction_at_the_rungs() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        assert_eq!(lattice.cells_per_node, 8_192);
        assert_eq!(node_and_fraction(&lattice, 13, 7), (7, Gi::ZERO));
        let (node, t) = node_and_fraction(&lattice, 0, 0);
        assert_eq!(node, -1);
        let half = 1i64 << (NOISE_BITS - 1);
        let raw = t.raw();
        assert!((raw - half).abs() < (1 << (NOISE_BITS - 12)), "{raw}");
        let (node, t) = node_and_fraction(&lattice, 0, 4_096);
        assert_eq!(node, 0);
        assert!(t.raw() < 1 << (NOISE_BITS - 12), "{}", t.raw());
        let last = lattice.cells_per_node as i32 * lattice.edge as i32 - 1;
        let (node, _) = node_and_fraction(&lattice, 0, last);
        assert_eq!(node, i64::from(lattice.edge) - 1);
    }

    /// ★ A LEVEL OF ONE NODE PER FACE (2026-10-13; every body at the edge ceiling folds one, and Planet
    /// 17313999383825979787's shard panicked on it): a stencil node two outside the face lies past the
    /// whole partner face, so the gather walks on across it — one node out is the partner face, two
    /// out either way is the OPPOSITE face, and every read names one of the six real nodes.
    #[test]
    fn a_one_node_face_walks_on_across_the_partner() {
        let lattice = MacroLattice::with_edge(&home_moon(), 1).expect("one node an edge");
        for face in Face::ALL {
            let opposite = Face::from_index(face.index() ^ 1).expect("a face");
            for (i, j) in [(2, 0), (-2, 0), (0, 2), (0, -2)] {
                assert_eq!(
                    node_at(&lattice, face, i, j),
                    lattice.index(opposite, 0, 0),
                    "{face:?} ({i}, {j})"
                );
            }
            for (i, j, edge) in [
                (1, 0, Edge::UPlus),
                (-1, 0, Edge::UMinus),
                (0, 1, Edge::VPlus),
                (0, -1, Edge::VMinus),
            ] {
                assert_eq!(
                    node_at(&lattice, face, i, j),
                    lattice.index(partner_of(face, edge).dst_face, 0, 0),
                    "{face:?} ({i}, {j})"
                );
            }
        }
    }

    /// ★ THE GATHER ACROSS A SEAM AND AT A CORNER: a node one past the +u edge of +X is the partner
    /// face's edge cell at the same along position; two past is one inward; a node before the −v
    /// edge crosses the other way; the missing quadrant at a corner takes the face's corner node.
    #[test]
    fn the_gather_crosses_the_seam_and_clamps_at_the_corner() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let n = i64::from(lattice.edge);
        let inside = node_at(&lattice, Face::PosX, 5, 7);
        assert_eq!(inside, lattice.index(Face::PosX, 5, 7));
        let one_past = node_at(&lattice, Face::PosX, n, 7);
        let c = across(Face::PosX, Edge::UPlus, 7, n as i32);
        assert_eq!(one_past, lattice.index(c.face, c.i, c.j));
        // Two past: one node inward on the partner (the partner's side is a plus side, so inward
        // is toward smaller j there).
        let two_past = node_at(&lattice, Face::PosX, n + 1, 7);
        assert_eq!(two_past, lattice.index(c.face, c.i, c.j - 1));
        let before = node_at(&lattice, Face::PosX, 5, -1);
        let d = across(Face::PosX, Edge::VMinus, 5, n as i32);
        assert_eq!(before, lattice.index(d.face, d.i, d.j));
        let corner = node_at(&lattice, Face::PosX, -1, -2);
        assert_eq!(corner, lattice.index(Face::PosX, 0, 0));
        let far_corner = node_at(&lattice, Face::PosX, n + 1, n);
        assert_eq!(
            far_corner,
            lattice.index(Face::PosX, (n - 1) as i32, (n - 1) as i32)
        );
        // Every stencil node the read gathers is a neighbour-of-neighbour: symmetric through the
        // table, so the seam neighbour names the face's edge node back.
        assert!(lattice.neighbours(one_past).contains(&lattice.index(
            Face::PosX,
            (n - 1) as i32,
            7
        )));
    }

    /// ★ G-MACRO-EDGE on the moon: the read of `Z` along a cube edge agrees from both faces to
    /// within the read's own rounding, at the rung whose cell is a node and at rung 0 — no scarp.
    #[test]
    fn the_read_agrees_across_a_cube_edge() {
        let (state, artifact) = moon_artifact(&home_moon_solve_words());
        let lattice = state.lattice;
        let n = lattice.cells_per_node as i32 * lattice.edge as i32;
        let unit = f64::from(1u32 << LENGTH_BITS) * STEPS_PER_M as f64;
        let blend = CORNER_BLEND * lattice.cells_per_node as i32;
        let (mut worst, mut worst_corner) = (0i64, 0i64);
        // Along the +u edge of +X (its partner: +Y's +v edge, the axes swapped), every 500 cells.
        let mut j = 0;
        while j < n {
            let here = sample_z(&lattice, &artifact, Face::PosX, 0, n - 1, j).expect("a read");
            let c = across(Face::PosX, Edge::UPlus, j, n);
            let there = sample_z(&lattice, &artifact, c.face, 0, c.i, c.j).expect("a read");
            let step = (here.raw() - there.raw()).abs();
            if j < blend || j >= n - blend {
                worst_corner = worst_corner.max(step);
            } else {
                worst = worst.max(step);
            }
            j += 500;
        }
        // Adjacent cells a metre apart on a field whose slope is under a metre a metre: the step
        // between them is the field's own slope over one cell, under 2 m; the C1 read adds no scarp.
        let step_m = worst as f64 / unit;
        assert!(step_m < 2.0, "a scarp of {step_m} m across the seam");
        // ★ G-MACRO-CORNER, MEASURED: within the corner blend the stated fallback (each face clamps
        // into its own corner node) leaves a step — the quintic-fade blend of 03 §5.4 is owed and
        // this is its number (on the moon about 160 m over 1 m). It is asserted only under the
        // relief, so the owed item is measured, never hidden.
        let corner_m = worst_corner as f64 / unit;
        assert!(
            corner_m > step_m,
            "the corner fallback is a step: {corner_m} m"
        );
        assert!(corner_m < moon_relief_m(), "{corner_m} m");
    }

    fn moon_relief_m() -> f64 {
        home_moon().relief_m()
    }

    /// A SYNTHETIC SOLVED FIELD that rises by `rise_m` metres per macro node along `i` and stands
    /// level along `j`. Catmull-Rom reproduces a straight line exactly, so the central difference
    /// over one node either way is `2 × rise_m` by construction, and the test knows the slope it
    /// asked for. `i0` keeps the heights inside a row's own word near the column the test reads.
    struct Ramp {
        lattice: MacroLattice,
        i0: i32,
        rise_m: i32,
    }

    impl ZField for Ramp {
        fn z_m(&self, node: u32) -> Option<i16> {
            let (_, i, _) = self.lattice.split(node);
            Some(((i - self.i0) * self.rise_m).clamp(-30_000, 30_000) as i16)
        }
        fn water_facies(&self, _node: u32) -> Option<(i16, u8)> {
            None
        }
        fn province(&self, _node: u32) -> Option<u8> {
            None
        }
        /// A ramp names no water and therefore no side.
        fn water_side(&self, _node: u32) -> Option<Side> {
            None
        }
    }

    /// ★ THE MACRO SLOPE'S SHARE, ON A FIELD THE TEST AUTHORS (2026-09-21, the owner's stand over
    /// the belt). Four statements, each of which could fail:
    ///
    /// 1. A FLAT field gives a share of ZERO — the noise placeholder's factor stands alone, so
    ///    nothing the owner has already seen moves where the solve left the ground level.
    /// 2. A STEEP field — steeper than the body's slope reference — gives a share of ONE.
    /// 3. A field BETWEEN them gives the ratio, within a thousandth: the law is a share and not a
    ///    switch.
    /// 4. The column's relief at a share of ONE is the RAW octave sum, and at a share of ZERO it is
    ///    the noise factor's own — so the factor really is the GREATER of the two.
    ///
    /// RED before 2026-09-21: `slope_share` did not exist.
    ///
    /// **Example.** The column under the pilot's boots sits where the solve climbs 2 000 m across one
    /// 8 192 m macro node. That is twice the home planet's slope reference, so the share reads ONE
    /// and the hillside under the boots is a hillside.
    #[test]
    fn the_macro_slopes_share_reads_zero_on_a_plain_and_one_on_a_ramp() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("the home planet has a macro lattice");
        let charter = slope_charter(&body, &lattice, 0);
        // A column in the middle of a face, so every node of the widened stencil stands on it.
        let cell = (lattice.edge as i32 >> 1) * lattice.cells_per_node as i32;
        let (node_i, _) = node_and_fraction(&lattice, 0, cell);
        let face = Face::PosZ;
        let share_of = |rise_m: i32| {
            let ramp = Ramp {
                lattice,
                i0: node_i as i32,
                rise_m,
            };
            slope_share(&charter, &lattice, &ramp, face, 0, cell, cell).expect("a full field")
        };
        // (1) A FLAT field: no slope, no share. The ramp states heights alone: no water, no
        // province and no side, so the share reads nothing else of it.
        assert_eq!(share_of(0), Gi::ZERO, "a plain keeps the noise factor");
        let flat = Ramp {
            lattice,
            i0: node_i as i32,
            rise_m: 0,
        };
        assert_eq!(flat.water_facies(0), None);
        assert_eq!(flat.province(0), None);
        assert_eq!(flat.water_side(0), None);
        // (2) A STEEP field: 2 000 m over one 8 192 m node is 0.244, well over the reference.
        let one = Gi::new(1 << NOISE_BITS);
        assert_eq!(share_of(2_000), one, "a range is fully rough");
        // (3) A field BETWEEN: the share is the ratio of the two slopes.
        let node_m = lattice.node_m();
        let reference = crate::units::share_of_q28(body.slope_ref());
        let middle = share_of(512);
        let want = 512.0 / node_m / reference;
        assert!(want > 0.0, "the middle field slopes");
        assert!(want < 1.0, "the middle field is a middle one");
        let got = crate::units::share_of_q28(middle);
        assert!(
            (got - want).abs() < 1.0e-3,
            "the share {got} against the ratio {want}"
        );
        // (4) THE FACTOR IS THE GREATER. At a share of ONE the column's relief is the RAW sum of the
        // octaves the field did not replace; at ZERO it is the noise factor's own, and the two are
        // not the same column.
        let plan = body.plan_charter(0, face);
        let first = body.first_fine();
        let count = body.octaves_at(0).len();
        let surface = vd_recipe::plan::column_surface_from(
            &plan,
            i32::from(face.index()),
            cell,
            cell,
            &vd_recipe::plan::FieldRead {
                z: Gi::ZERO,
                first,
                slope_share: one,
            },
        );
        let raw = vd_recipe::height::relief(&body.octave_table()[first..count], surface.dir);
        assert_eq!(
            vd_recipe::height::relief_of_table_from(
                body.octave_table(),
                first,
                count,
                surface.dir,
                body.roughness(),
                one,
            ),
            raw,
            "a share of one keeps every fine octave whole"
        );
        assert_ne!(
            vd_recipe::height::relief_of_table_from(
                body.octave_table(),
                first,
                count,
                surface.dir,
                body.roughness(),
                Gi::ZERO,
            ),
            raw,
            "and a share of zero does not"
        );
    }

    /// ★ A COLUMN'S SLOPE SHARE NEEDS THE WIDER STENCIL, and refuses without it (2026-09-21): a
    /// field that holds the column's own sixteen nodes but not the ring around them answers `None`,
    /// so the chunk is not built and the coarser rung stands (ruling F9) — never a column built at
    /// half a rule. Each of the FOUR reads is driven on its own: one node is taken out of the block
    /// that only that read reaches, so a share that forgot a side would go green here.
    #[test]
    fn a_column_without_the_wider_stencil_refuses_its_share() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let charter = slope_charter(&body, &lattice, 0);
        let cell = (lattice.edge as i32 >> 1) * lattice.cells_per_node as i32;
        let (ni, _) = node_and_fraction(&lattice, 0, cell);
        let (nj, _) = node_and_fraction(&lattice, 0, cell);
        // The whole block the column and its four neighbours read: six nodes a side.
        let block = |skip: Option<(i64, i64)>| {
            let mut rows = SparseRows::default();
            for row in -2..=3i64 {
                for col in -2..=3i64 {
                    if skip == Some((col, row)) {
                        continue;
                    }
                    rows.0.insert(
                        node_at(&lattice, Face::PosZ, ni + col, nj + row),
                        (0, 0, 0, 0),
                    );
                }
            }
            rows
        };
        let share =
            |rows: &SparseRows| slope_share(&charter, &lattice, rows, Face::PosZ, 0, cell, cell);
        // The whole block answers, and a level field is a share of zero.
        assert_eq!(share(&block(None)), Some(Gi::ZERO));
        // Only the column's own sixteen nodes: the ring is gone and the share refuses.
        let mut own = SparseRows::default();
        for row in -1..=2i64 {
            for col in -1..=2i64 {
                own.0.insert(
                    node_at(&lattice, Face::PosZ, ni + col, nj + row),
                    (0, 0, 0, 0),
                );
            }
        }
        assert!(
            sample_z(&lattice, &own, Face::PosZ, 0, cell, cell).is_some(),
            "the column's own read stands"
        );
        assert_eq!(share(&own), None, "the share refuses without the ring");
        // Each side on its own: a node only one of the four reads reaches.
        assert_eq!(share(&block(Some((3, 0)))), None, "the +i read");
        assert_eq!(share(&block(Some((-2, 0)))), None, "the −i read");
        assert_eq!(share(&block(Some((0, 3)))), None, "the +j read");
        assert_eq!(share(&block(Some((0, -2)))), None, "the −j read");
    }

    /// ★ THE SLOPE STEP IS ONE MACRO NODE, AND ONE CELL WHERE A CELL IS WIDER (2026-09-21). On the
    /// home planet a node is 8 192 rung-0 cells, so rung 13's own cell is exactly one node and
    /// rung 14's is two: the step clamps to ONE CELL there, and the reciprocal is taken over the
    /// step the read really makes — halved, because the step doubled.
    ///
    /// RED before 2026-09-21: a reciprocal taken over the node rather than the step would read a
    /// slope twice the real one on every rung above 13, and the far view would be rougher than the
    /// ground under the boots.
    #[test]
    fn the_slope_step_is_one_node_and_clamps_to_one_cell() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        assert_eq!(lattice.cells_per_node, 8_192);
        // Rung 0: a whole node of cells, and the reciprocal of twice 8 192 m in gap steps.
        let at0 = slope_charter(&body, &lattice, 0);
        assert_eq!(at0.step, 8_192);
        assert_eq!(at0.inv, Gi::new(1 << 19), "2⁴⁰ / (2 × 8 192 × 128)");
        // The body's own two words ride the charter, so no column asks the body for them.
        assert_eq!(
            (at0.reference, at0.recip),
            (body.slope_ref(), body.slope_ref_recip())
        );
        // Rung 13: one cell, which IS one node — the same reciprocal.
        let at13 = slope_charter(&body, &lattice, 13);
        assert_eq!((at13.step, at13.inv), (1, at0.inv));
        // Rung 14: one cell, which is TWO nodes — half the reciprocal.
        let at14 = slope_charter(&body, &lattice, 14);
        assert_eq!((at14.step, at14.inv), (1, Gi::new(1 << 18)));
        // A chunk with no field carries the empty charter and measures nothing.
        assert_eq!(SlopeCharter::NONE.step, 1);
        assert_eq!(SlopeCharter::NONE.inv, Gi::ZERO);
    }
}
