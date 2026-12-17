//! ★ THE FAR LAKES FROM THE 128 m TILES (ruling B116 part 2): what an 8 km node's lake water is on the finished 128 m
//! ground, folded once by the planet's shard and read by the client from rung 13 up, so a lake keeps its level and its
//! outline at every distance (W16).
//!
//! Each 8 km node under or beside a lake gives one row ([`FarNode`]): its WET SHARE (how much of its 128 m ground stands
//! under water), its WATER LEVEL (the highest level its wet cells hold) and its FLOOR (the mean ground of its wet cells).
//! The client folds each pyramid level from the rows by the majority class, as the fine tiles' coarse copies stand
//! ([`super::tile::class_mean_levels`]): a block at least half wet stands at its wet cells' mean floor and holds the
//! water; a block less than half wet stands at its dry ground's mean, read from the pyramid's own block mean less the wet
//! cells' share ([`fold_level`]). Heights in whole metres from the ladder radius, the artifact's own unit.
//!
//! **Example.** The basin lake's node at the lake's middle: share 255, level −2 721 m over the sea, floor −3 050 m. A
//! 16 km block of it and three land nodes holds 1.2 nodes of water: less than half, so it stands at its land's mean and
//! draws dry; a block of three such lake nodes and one land node stands at −3 050 m and draws the lake.

use super::l1::TileKey;
use super::level::LevelGeom;
use super::stitch::MISSING;
use super::tile::{WET_FULL, WaterLevels};
use crate::artifact::DRY_M;
use crate::macro_lattice::MacroLattice;
use std::collections::BTreeMap;

/// One 8 km node's water on the 128 m ground and, in the far ground's record (ruling B398), its dry ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarNode {
    pub node: u32,
    /// Its 128 m cells under water, in 255ths of the node.
    pub share: u8,
    /// The highest level its wet cells hold, or [`DRY_M`].
    pub level_m: i16,
    /// The mean ground of its wet cells, or [`DRY_M`] where none is wet.
    pub floor_m: i16,
    /// ★ The mean ground of its dry cells (ruling B398), or [`DRY_M`] where none is dry — and in the far lakes' list (form
    /// [`FAR_FORM`]), which carries none.
    pub dry_m: i16,
}

/// Quarter metres over the sea as whole metres from the ladder radius, rounded half up.
fn metres(quarters: i64, sea_m: i16) -> i16 {
    (((quarters + 2) >> 2) + i64::from(sea_m)) as i16
}

/// ★ THE FAR ROWS OF ONE FINISHED 128 m TILE: each of its nodes `keep` names, from its finest level's cells.
#[must_use]
#[allow(
    clippy::integer_division,
    reason = "the fold runs on the planet's shard's CPU alone (the client reads the list): an exact integer quotient, one \
              answer on every host"
)]
pub fn tile_far_nodes(
    key: TileKey,
    levels: &WaterLevels,
    geom: LevelGeom,
    lattice: &MacroLattice,
    sea_m: i16,
    keep: impl Fn(u32) -> bool,
) -> Vec<FarNode> {
    let side = 1usize << geom.ts;
    let per = 1usize << geom.shift;
    let nodes = side >> geom.shift;
    let (heights, level, wet) = (&levels.heights[0], &levels.level[0], &levels.wet[0]);
    let mut out = Vec::new();
    for b in 0..nodes {
        for a in 0..nodes {
            let node = lattice.index(
                key.face,
                (key.tx << (geom.ts - geom.shift)) + a as i32,
                (key.ty << (geom.ts - geom.shift)) + b as i32,
            );
            if !keep(node) {
                continue;
            }
            let (mut full, mut floor, mut top) = (0i64, 0i64, MISSING);
            for y in 0..per {
                for x in 0..per {
                    let c = (b * per + y) * side + a * per + x;
                    if wet[c] == WET_FULL && level[c] != MISSING && heights[c] != MISSING {
                        full += 1;
                        floor += i64::from(heights[c]);
                        top = top.max(level[c]);
                    }
                }
            }
            let cells = (per * per) as i64;
            out.push(FarNode {
                node,
                share: ((full * 255 + cells / 2) / cells) as u8,
                level_m: if full == 0 {
                    DRY_M
                } else {
                    metres(i64::from(top), sea_m)
                },
                floor_m: if full == 0 {
                    DRY_M
                } else {
                    metres((2 * floor + full).div_euclid(2 * full), sea_m)
                },
                dry_m: DRY_M,
            });
        }
    }
    out
}

/// The list's form.
pub const FAR_FORM: u8 = 1;

/// ★ THE LIST ON THE WIRE AND IN THE STORE: the form, the count, then each row sorted by node — the node as the
/// difference from the one before (LEB128), the share, the level and the floor (two bytes each, little end first).
#[must_use]
pub fn encode_far_nodes(rows: &[FarNode]) -> Vec<u8> {
    let mut sorted = rows.to_vec();
    sorted.sort_by_key(|r| r.node);
    sorted.dedup_by_key(|r| r.node);
    let mut out = vec![FAR_FORM];
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    let mut last = 0u32;
    for r in &sorted {
        let mut d = r.node - last;
        last = r.node;
        loop {
            let byte = (d & 0x7f) as u8;
            d >>= 7;
            if d == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
        out.push(r.share);
        out.extend_from_slice(&r.level_m.to_le_bytes());
        out.extend_from_slice(&r.floor_m.to_le_bytes());
    }
    out
}

/// The list back, sorted by node. `None` for another form or a short record.
#[must_use]
pub fn decode_far_nodes(bytes: &[u8]) -> Option<Vec<FarNode>> {
    let [form, c0, c1, c2, c3, rest @ ..] = bytes else {
        return None;
    };
    if *form != FAR_FORM {
        return None;
    }
    let count = u32::from_le_bytes([*c0, *c1, *c2, *c3]) as usize;
    let mut rest = rest;
    let mut out = Vec::with_capacity(count);
    let mut node = 0u32;
    for _ in 0..count {
        let mut d = 0u32;
        let mut shift = 0u32;
        loop {
            let (&byte, tail) = rest.split_first()?;
            rest = tail;
            d |= u32::from(byte & 0x7f).checked_shl(shift)?;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        node = node.checked_add(d)?;
        let [share, l0, l1, f0, f1, tail @ ..] = rest else {
            return None;
        };
        rest = tail;
        out.push(FarNode {
            node,
            share: *share,
            level_m: i16::from_le_bytes([*l0, *l1]),
            floor_m: i16::from_le_bytes([*f0, *f1]),
            dry_m: DRY_M,
        });
    }
    rest.is_empty().then_some(out)
}

/// ★ THE FAR GROUND OF ONE SOLVED 128 m TILE (ruling B398: the far rungs as the fold of the solved ground): every node of the
/// tile from its level-`k` cells (`heights`, `level`, `wet` the level's planes, `side >> k` cells a side) by the coarse copies'
/// own class rule ([`super::tile::class_mean_levels`]: a cell at least half wet stands at its wet floor and holds its level) —
/// the node's share the wet-class cells' share (at least 1 where any is wet, at most 254 where any is dry), its floor and level
/// those cells' mean ground and highest level, its dry ground the other cells' mean. A cell with no height is left out. The
/// same rule for every body: the far lakes' list (form [`FAR_FORM`]) is its lakes' part.
#[must_use]
#[allow(
    clippy::integer_division,
    reason = "the fold runs on the planet's shard's CPU alone (the client reads the record): an exact integer quotient, one \
              answer on every host"
)]
pub fn tile_far_ground(
    key: TileKey,
    (heights, level, wet): (&[i32], &[i32], &[i32]),
    k: u32,
    geom: LevelGeom,
    lattice: &MacroLattice,
    sea_m: i16,
) -> Vec<FarNode> {
    let side = (1usize << geom.ts) >> k;
    let per = (1usize << geom.shift) >> k;
    if per == 0
        || heights.len() < side * side
        || level.len() < side * side
        || wet.len() < side * side
    {
        return Vec::new();
    }
    let nodes = side / per;
    let mut out = Vec::with_capacity(nodes * nodes);
    for b in 0..nodes {
        for a in 0..nodes {
            let node = lattice.index(
                key.face,
                (key.tx << (geom.ts - geom.shift)) + a as i32,
                (key.ty << (geom.ts - geom.shift)) + b as i32,
            );
            let (mut n_wet, mut floor, mut top, mut n_dry, mut dry) =
                (0i64, 0i64, MISSING, 0i64, 0i64);
            for y in 0..per {
                for x in 0..per {
                    let c = (b * per + y) * side + a * per + x;
                    if heights[c] == MISSING {
                        continue;
                    }
                    if 2 * wet[c] >= WET_FULL && level[c] != MISSING {
                        n_wet += 1;
                        floor += i64::from(heights[c]);
                        top = top.max(level[c]);
                    } else {
                        n_dry += 1;
                        dry += i64::from(heights[c]);
                    }
                }
            }
            let cells = n_wet + n_dry;
            if cells == 0 {
                continue;
            }
            let share = ((n_wet * 255 + cells / 2) / cells)
                .clamp(i64::from(n_wet > 0), 254 + i64::from(n_dry == 0));
            let mean = |sum: i64, n: i64| metres((2 * sum + n).div_euclid(2 * n), sea_m);
            out.push(FarNode {
                node,
                share: share as u8,
                level_m: if n_wet == 0 {
                    DRY_M
                } else {
                    metres(i64::from(top), sea_m)
                },
                floor_m: if n_wet == 0 {
                    DRY_M
                } else {
                    mean(floor, n_wet)
                },
                dry_m: if n_dry == 0 { DRY_M } else { mean(dry, n_dry) },
            });
        }
    }
    out
}

/// ★ THE SOLVED 128 m TILES (ruling B398): one bit a tile of the body's faces, set where its far ground is in the record — a
/// tile left out never comes (the advance's own rule leaves the deep sea out), so a rung its ground serves reads the 8 km rows
/// there and never waits for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolvedTiles {
    /// Tiles a face's side.
    pub per_edge: u32,
    bits: Vec<u64>,
}

impl SolvedTiles {
    /// None solved, `per_edge` tiles a face's side.
    #[must_use]
    pub fn new(per_edge: u32) -> SolvedTiles {
        let n = 6 * (per_edge as usize) * (per_edge as usize);
        SolvedTiles {
            per_edge,
            bits: vec![0; n.div_ceil(64)],
        }
    }

    fn slot(&self, key: TileKey) -> Option<usize> {
        let p = self.per_edge as i32;
        ((0..p).contains(&key.tx) & (0..p).contains(&key.ty)).then(|| {
            (usize::from(key.face.index()) * self.per_edge as usize + key.ty as usize)
                * self.per_edge as usize
                + key.tx as usize
        })
    }

    /// The tile marked solved.
    pub fn insert(&mut self, key: TileKey) {
        if let Some(i) = self.slot(key) {
            self.bits[i >> 6] |= 1 << (i & 63);
        }
    }

    /// Whether the tile is solved.
    #[must_use]
    pub fn contains(&self, key: TileKey) -> bool {
        self.slot(key)
            .is_some_and(|i| self.bits[i >> 6] >> (i & 63) & 1 == 1)
    }

    /// How many tiles are solved.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Whether none is.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The far ground's record form (ruling B398).
pub const FAR_GROUND_FORM: u8 = 2;

/// The four planes of a face in the record: the share over every solved node, the dry ground where some is dry, the floor and
/// the level where some is wet.
fn plane_masks(share: &[i32], solved: &[bool]) -> [Vec<bool>; 4] {
    let dry = solved
        .iter()
        .zip(share)
        .map(|(&s, &v)| s & (v < 255))
        .collect();
    let wet: Vec<bool> = solved
        .iter()
        .zip(share)
        .map(|(&s, &v)| s & (v > 0))
        .collect();
    [solved.to_vec(), dry, wet.clone(), wet]
}

/// ★ THE FAR GROUND ON THE WIRE AND IN THE STORE (ruling B398): the form, the lattice's edge, the node shift of a tile, the
/// solved tiles' bits, then for each face its four planes (the share, the dry ground, the floor, the level — each over the face's
/// node grid, row by row, coded by the tiles' adaptive Rice code over its mask, [`super::coder::encode_masked`]), each length
/// first. Every node of a solved tile is in `rows`; a node of another tile is left out. `None` where a plane does not code.
#[must_use]
pub fn encode_far_ground(
    rows: &[FarNode],
    solved: &SolvedTiles,
    edge: u32,
    shift: u32,
) -> Option<Vec<u8>> {
    let mut out = vec![FAR_GROUND_FORM];
    out.extend_from_slice(&edge.to_le_bytes());
    out.push(shift as u8);
    out.extend_from_slice(&solved.per_edge.to_le_bytes());
    out.extend_from_slice(&(solved.bits.len() as u32).to_le_bytes());
    for w in &solved.bits {
        out.extend_from_slice(&w.to_le_bytes());
    }
    let n = (edge as usize) * (edge as usize);
    let by_node: BTreeMap<u32, FarNode> = rows.iter().map(|r| (r.node, *r)).collect();
    for face in 0..6u32 {
        let mut solved_mask = vec![false; n];
        let mut planes = [vec![0i32; n], vec![0i32; n], vec![0i32; n], vec![0i32; n]];
        for (i, slot) in solved_mask.iter_mut().enumerate() {
            let Some(r) = by_node.get(&(face * n as u32 + i as u32)) else {
                continue;
            };
            *slot = true;
            planes[0][i] = i32::from(r.share);
            planes[1][i] = i32::from(r.dry_m);
            planes[2][i] = i32::from(r.floor_m);
            planes[3][i] = i32::from(r.level_m);
        }
        let masks = plane_masks(&planes[0], &solved_mask);
        for (plane, mask) in planes.iter().zip(&masks) {
            let code = super::coder::encode_masked(plane, mask, edge as usize, edge as usize)?;
            out.extend_from_slice(&(code.len() as u32).to_le_bytes());
            out.extend_from_slice(&code);
        }
    }
    Some(out)
}

/// The far ground back: its rows sorted by node and its solved tiles. `None` for another form or a record that does not read.
#[must_use]
pub fn decode_far_ground(bytes: &[u8], lattice_edge: u32) -> Option<(Vec<FarNode>, SolvedTiles)> {
    decode_far_ground_all(bytes, lattice_edge).map(|(rows, solved, _)| (rows, solved))
}

/// ★ THE FAR GROUND WITH ITS CANOPY (ruling B398 step 4): the record's far canopy appended after the nodes' planes
/// ([`crate::plants::far_canopy::FarCanopy::to_bytes`], its length first) — [`encode_far_ground`]'s bytes with it; `None` where it
/// cannot be coded.
#[must_use]
pub fn with_far_canopy(
    mut record: Vec<u8>,
    canopy: &crate::plants::far_canopy::FarCanopy,
) -> Option<Vec<u8>> {
    let bytes = canopy.to_bytes()?;
    record.extend_from_slice(&u32::try_from(bytes.len()).ok()?.to_le_bytes());
    record.extend_from_slice(&bytes);
    Some(record)
}

/// [`decode_far_ground`] and the far canopy appended to it, where one is ([`with_far_canopy`]).
#[must_use]
pub fn decode_far_ground_all(
    bytes: &[u8],
    lattice_edge: u32,
) -> Option<(
    Vec<FarNode>,
    SolvedTiles,
    Option<crate::plants::far_canopy::FarCanopy>,
)> {
    let mut at = 0usize;
    let mut take = |len: usize| -> Option<&[u8]> {
        let s = bytes.get(at..at + len)?;
        at += len;
        Some(s)
    };
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if take(1)? != [FAR_GROUND_FORM] {
        return None;
    }
    let edge = word(take(4)?);
    let shift = u32::from(take(1)?[0]);
    let per_edge = word(take(4)?);
    let words = word(take(4)?) as usize;
    if edge != lattice_edge || per_edge << shift != edge {
        return None;
    }
    let mut solved = SolvedTiles::new(per_edge);
    if words != solved.bits.len() {
        return None;
    }
    for w in &mut solved.bits {
        let b = take(8)?;
        *w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    }
    let n = (edge as usize) * (edge as usize);
    let mut rows = Vec::new();
    for face in 0..6u8 {
        let f = vd_seed::bend::Face::from_index(face)?;
        let mask: Vec<bool> = (0..n)
            .map(|i| {
                let (x, y) = (
                    (i % edge as usize) as i32,
                    i.div_euclid(edge as usize) as i32,
                );
                solved.contains(TileKey {
                    face: f,
                    tx: x >> shift,
                    ty: y >> shift,
                })
            })
            .collect();
        let len = word(take(4)?) as usize;
        let share = super::coder::decode_masked(take(len)?, &mask, edge as usize, edge as usize)?;
        let masks = plane_masks(&share, &mask);
        let mut planes = Vec::with_capacity(3);
        for m in &masks[1..] {
            let len = word(take(4)?) as usize;
            planes.push(super::coder::decode_masked(
                take(len)?,
                m,
                edge as usize,
                edge as usize,
            )?);
        }
        let narrow = |v: i32| i16::try_from(v).ok();
        for i in 0..n {
            if !mask[i] {
                continue;
            }
            rows.push(FarNode {
                node: u32::from(face) * n as u32 + i as u32,
                share: u8::try_from(share[i]).ok()?,
                dry_m: if masks[1][i] {
                    narrow(planes[0][i])?
                } else {
                    DRY_M
                },
                floor_m: if masks[2][i] {
                    narrow(planes[1][i])?
                } else {
                    DRY_M
                },
                level_m: if masks[3][i] {
                    narrow(planes[2][i])?
                } else {
                    DRY_M
                },
            });
        }
    }
    if at == bytes.len() {
        return Some((rows, solved, None));
    }
    // ★ The far canopy (B398 step 4): its length, then its record, to the record's end.
    let len = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
    let tail = bytes.get(at + 4..)?;
    if tail.len() != len {
        return None;
    }
    let canopy = crate::plants::far_canopy::FarCanopy::from_bytes(tail)?;
    (canopy.edge == lattice_edge).then_some((rows, solved, Some(canopy)))
}

/// ★ THE FAR RECORD BACK, either form: the far lakes' list (form [`FAR_FORM`]: its rows, no solved tiles) or the far ground
/// (form [`FAR_GROUND_FORM`], ruling B398: every solved node's rows and the solved tiles).
#[must_use]
pub fn decode_far(bytes: &[u8], lattice_edge: u32) -> Option<(Vec<FarNode>, Option<SolvedTiles>)> {
    decode_far_all(bytes, lattice_edge).map(|(rows, solved, _)| (rows, solved))
}

/// [`decode_far`] with the far ground's canopy where it carries one (ruling B398 step 4).
#[must_use]
pub fn decode_far_all(
    bytes: &[u8],
    lattice_edge: u32,
) -> Option<(
    Vec<FarNode>,
    Option<SolvedTiles>,
    Option<crate::plants::far_canopy::FarCanopy>,
)> {
    match *bytes.first()? {
        FAR_FORM => decode_far_nodes(bytes).map(|rows| (rows, None, None)),
        FAR_GROUND_FORM => decode_far_ground_all(bytes, lattice_edge)
            .map(|(rows, solved, canopy)| (rows, Some(solved), canopy)),
        _ => None,
    }
}

/// A block's sums while it folds.
#[derive(Clone, Copy, Debug, Default)]
struct BlockSums {
    wet: i64,
    floor: i64,
    level: i16,
    dry: i64,
    dry_w: i64,
    solved: i64,
}

/// One folded block of a pyramid level: the height it stands at and the water level it holds ([`DRY_M`] where none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FarBlock {
    pub z_m: i16,
    pub level_m: i16,
}

/// ★ ONE PYRAMID LEVEL FOLDED FROM THE LIST (the client's own fold, as it folds the coast counts from the mask): for each
/// block of `2^k × 2^k` nodes that holds a listed node, its majority class — at least half its ground wet: the wet cells'
/// mean floor and the highest level its nodes hold; else its dry ground's mean, which is the level's own block mean
/// `z_m(block)` (the mean of its nodes' rows) less the wet cells' part, and NO water ([`DRY_M`]) — the rule a fine tile's
/// coarse copy follows ([`super::tile::class_mean_levels`]), so rung 13 never wets a place rung 12 draws dry. MEASURED
/// before (2026-10-19, the 3 200 / 4 500 km pair over the basin): a dry block carried its lake's level, and every vertex
/// of it whose smooth ground dipped under that level drew a dot of water — hundreds of dots over land rung 12 draws dry.
/// `edge` the body's lattice edge (a node `face·edge² + j·edge + i`), `k` from 1 (a block `face·(edge/2^k)² +
/// (j/2^k)·(edge/2^k) + i/2^k`); `z_m` the pyramid level's own heights. Nothing where the edge does not halve `k` times.
#[must_use]
#[allow(
    clippy::integer_division,
    reason = "the client's fold of a short list, CPU only: an exact integer quotient, one answer on every host"
)]
pub fn fold_level(
    rows: &[FarNode],
    edge: u32,
    k: u32,
    z_m: impl Fn(u32) -> Option<i16>,
) -> BTreeMap<u32, FarBlock> {
    fold_level_of(rows, false, edge, k, z_m, |_| None)
}

/// ★ [`fold_level`] of either record (ruling B398): `solved` the far ground's ([`FAR_GROUND_FORM`]: every row a solved node, its
/// dry ground carried), else the far lakes' list's. A block the record carries in part (the shelf's edge past the solved tiles)
/// takes its other nodes as the level's own block states them: under its water word `water_m` (the 8 km ground's water, the
/// deep sea) at the block's mean as wet ground, else at the mean as dry.
#[must_use]
#[allow(
    clippy::integer_division,
    reason = "the client's fold of a list, CPU only: an exact integer quotient, one answer on every host"
)]
pub fn fold_level_of(
    rows: &[FarNode],
    solved: bool,
    edge: u32,
    k: u32,
    z_m: impl Fn(u32) -> Option<i16>,
    water_m: impl Fn(u32) -> Option<i16>,
) -> BTreeMap<u32, FarBlock> {
    let coarse = edge >> k;
    if coarse == 0 || coarse << k != edge {
        return BTreeMap::new();
    }
    let per_face = edge * edge;
    // Per block: the wet share's sum (255ths of a node), the wet floor's weighted sum, the highest level, and ★ (ruling B398)
    // the dry ground's weighted sum and weight where the record carries it, with the count of nodes it carries it for.
    let mut sums: BTreeMap<u32, BlockSums> = BTreeMap::new();
    for r in rows {
        let face = r.node / per_face;
        let rest = r.node - face * per_face;
        let j = rest / edge;
        let i = rest - j * edge;
        let block = face * coarse * coarse + (j >> k) * coarse + (i >> k);
        let e = sums.entry(block).or_insert(BlockSums {
            level: DRY_M,
            ..BlockSums::default()
        });
        if r.share > 0 && r.floor_m != DRY_M {
            e.wet += i64::from(r.share);
            e.floor += i64::from(r.share) * i64::from(r.floor_m);
        }
        if r.level_m != DRY_M {
            e.level = if e.level == DRY_M {
                r.level_m
            } else {
                e.level.max(r.level_m)
            };
        }
        if r.dry_m != DRY_M {
            e.dry_w += 255 - i64::from(r.share);
            e.dry += (255 - i64::from(r.share)) * i64::from(r.dry_m);
        }
        e.solved += i64::from(solved);
    }
    let nodes = 1i64 << (2 * k);
    let mut out = BTreeMap::new();
    for (
        block,
        BlockSums {
            mut wet,
            mut floor,
            mut level,
            dry,
            dry_w,
            solved,
        },
    ) in sums
    {
        let Some(mean) = z_m(block) else {
            continue;
        };
        let whole = nodes * 255;
        // ★ The block's nodes the record does not carry, under the 8 km ground's own water: wet at the block's mean.
        let rest_nodes = if solved > 0 { nodes - solved } else { 0 };
        let rest_wet = match water_m(block) {
            Some(w) if w != DRY_M && rest_nodes > 0 => {
                wet += rest_nodes * 255;
                floor += rest_nodes * 255 * i64::from(mean);
                level = if level == DRY_M { w } else { level.max(w) };
                true
            }
            _ => false,
        };
        let wet_class = wet > 0 && 2 * wet >= whole;
        let z = if wet_class {
            (2 * floor + wet).div_euclid(2 * wet)
        } else if solved > 0 {
            // ★ THE SOLVED DRY GROUND (ruling B398): the record's nodes their own dry ground; a node it does not carry (the
            // deep sea past the solved tiles) the level's own block mean, its 8 km ground.
            let rest = if rest_wet { 0 } else { (nodes - solved) * 255 };
            let (sum, weight) = (dry + rest * i64::from(mean), dry_w + rest);
            if weight == 0 {
                (2 * floor + wet).div_euclid(2 * wet.max(1))
            } else {
                (2 * sum + weight).div_euclid(2 * weight)
            }
        } else {
            let dry = whole - wet;
            (2 * (i64::from(mean) * whole - floor) + dry).div_euclid(2 * dry)
        };
        if let Ok(z_m) = i16::try_from(z) {
            out.insert(
                block,
                FarBlock {
                    z_m,
                    level_m: if wet_class { level } else { DRY_M },
                },
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    //! A test may divide (ruling F7's rule is about the shipped path): a fixture places its cells with a quotient and a remainder.
    #![allow(
        clippy::integer_division,
        clippy::modulo_arithmetic,
        reason = "a fixture's placing; never a kernel's path"
    )]
    use super::*;

    /// The list comes back exactly, sorted, with node gaps of any size; a short record and another form are refused.
    #[test]
    fn the_far_list_round_trips() {
        let rows = vec![
            FarNode {
                node: 900_000,
                share: 255,
                level_m: -2721,
                floor_m: -3050,
                dry_m: DRY_M,
            },
            FarNode {
                node: 3,
                share: 0,
                level_m: DRY_M,
                floor_m: DRY_M,
                dry_m: DRY_M,
            },
            FarNode {
                node: 130,
                share: 128,
                level_m: 270,
                floor_m: 263,
                dry_m: DRY_M,
            },
        ];
        let bytes = encode_far_nodes(&rows);
        let mut sorted = rows.clone();
        sorted.sort_by_key(|r| r.node);
        assert_eq!(decode_far_nodes(&bytes), Some(sorted));
        assert_eq!(decode_far_nodes(&bytes[..bytes.len() - 1]), None);
        let mut other = bytes.clone();
        other[0] = FAR_FORM + 1;
        assert_eq!(decode_far_nodes(&other), None);
    }

    /// A level-1 block of four nodes (an edge of 4): three lake nodes wet whole stand it at their floor with the lake's
    /// level; one lake node of four leaves it at its dry ground's mean — the block's own mean less the wet node's part —
    /// and dry.
    #[test]
    fn a_block_folds_by_its_majority_class() {
        // Nodes 0, 1, 4 and 5 make block 0 of face 0 (edge 4: rows of four nodes; blocks of two by two).
        let wet = |node| FarNode {
            node,
            share: 255,
            level_m: 100,
            floor_m: 40,
            dry_m: DRY_M,
        };
        let three = [wet(0), wet(1), wet(4)];
        let folded = fold_level(&three, 4, 1, |_| Some(70));
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: 40,
                level_m: 100
            })
        );
        // One wet node of four: the dry three stand at (4·70 − 40)/3 = 80, and the block holds no water.
        let one = [wet(0)];
        let folded = fold_level(&one, 4, 1, |_| Some(70));
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: 80,
                level_m: DRY_M
            })
        );
        assert!(fold_level(&one, 3, 1, |_| Some(70)).is_empty());
    }

    /// ★ (ruling B398) A block of four nodes the record carries whole folds from their own dry ground, never the 8 km mean;
    /// a block it carries one node of takes the rest at the level's own block mean (the deep sea past the solved tiles).
    #[test]
    fn a_block_folds_from_the_solved_dry_ground() {
        let dry = |node, dry_m| FarNode {
            node,
            share: 0,
            level_m: DRY_M,
            floor_m: DRY_M,
            dry_m,
        };
        let four = [dry(0, 10), dry(1, 20), dry(4, 30), dry(5, 40)];
        let folded = fold_level_of(&four, true, 4, 1, |_| Some(500), |_| None);
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: 25,
                level_m: DRY_M
            })
        );
        // One solved node at 10 m, three at the block mean 500 m: (10 + 3·500)/4 = 377.5 → 378.
        let one = [dry(0, 10)];
        let folded = fold_level_of(&one, true, 4, 1, |_| Some(500), |_| None);
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: 378,
                level_m: DRY_M
            })
        );
        // A node half wet: its floor weighs its share, its dry ground the rest; three dry nodes keep the block dry.
        let half = FarNode {
            node: 0,
            share: 128,
            level_m: 5,
            floor_m: -20,
            dry_m: 12,
        };
        let folded = fold_level_of(
            &[half, dry(1, 12), dry(4, 12), dry(5, 12)],
            true,
            4,
            1,
            |_| Some(500),
            |_| None,
        );
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: 12,
                level_m: DRY_M
            })
        );
        // Four solved nodes all wet: the block stands at their floor with their level.
        let sea = |node| FarNode {
            node,
            share: 255,
            level_m: 0,
            floor_m: -900,
            dry_m: DRY_M,
        };
        let folded = fold_level_of(
            &[sea(0), sea(1), sea(4), sea(5)],
            true,
            4,
            1,
            |_| Some(500),
            |_| None,
        );
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: -900,
                level_m: 0
            })
        );
        // ★ The shelf's edge: one solved sea node, three the record does not carry under the 8 km ground's sea (its water word
        // 0, its mean −3 000 m) — the block stays wet, at (−900 + 3·−3 000)/4 = −2 475 m.
        let folded = fold_level_of(&[sea(0)], true, 4, 1, |_| Some(-3_000), |_| Some(0));
        assert_eq!(
            folded.get(&0),
            Some(&FarBlock {
                z_m: -2_475,
                level_m: 0
            })
        );
    }

    /// ★ A SOLVED TILE FOLDS BY THE CLASS RULE (ruling B398): at its 256 m level (32 cells a node a side on the home planet),
    /// a node with a quarter of its cells wet holds a share of 64, its wet floor and level, and its dry ground's mean; a node
    /// all dry no water; a cell with no height is left out.
    #[test]
    fn a_solved_tile_folds_every_node_by_the_class_rule() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let geom =
            LevelGeom::of(super::super::level::FineLevel::L1, &body, &lattice).expect("a geometry");
        let k = 1;
        let side = (1usize << geom.ts) >> k;
        let per = (1usize << geom.shift) >> k;
        let (mut h, mut l, mut w) = (
            vec![40i32; side * side],
            vec![MISSING; side * side],
            vec![0i32; side * side],
        );
        // Node (0, 0): its first quarter of rows wet, floor −80 quarters (−20 m), level 20 quarters (5 m).
        for y in 0..per / 4 {
            for x in 0..per {
                let c = y * side + x;
                h[c] = -80;
                l[c] = 20;
                w[c] = WET_FULL;
            }
        }
        h[side * (per - 1) + per - 1] = MISSING;
        let key = TileKey {
            face: vd_seed::bend::Face::from_index(0).expect("a face"),
            tx: 0,
            ty: 0,
        };
        let rows = tile_far_ground(key, (&h, &l, &w), k, geom, &lattice, 0);
        assert_eq!(rows.len(), (side / per) * (side / per));
        let first = rows[0];
        assert_eq!(first.node, lattice.index(key.face, 0, 0));
        assert_eq!(
            (first.share, first.floor_m, first.level_m, first.dry_m),
            (64, -20, 5, 10)
        );
        let second = rows[1];
        assert_eq!(
            (second.share, second.floor_m, second.level_m, second.dry_m),
            (0, DRY_M, DRY_M, 10)
        );
    }

    /// ★ THE FAR GROUND'S RECORD ROUND-TRIPS (ruling B398): two solved tiles' every node with its four words, the solved
    /// tiles' bits; another form, a short record and another lattice are refused; [`decode_far`] reads both forms.
    #[test]
    fn the_far_ground_round_trips() {
        let body = crate::home::home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let shift = super::super::level::FineLevel::L1.tile_nodes_shift();
        let mut solved = SolvedTiles::new(lattice.edge >> shift);
        let mut rows = Vec::new();
        for (face, tx, ty) in [(0u8, 3, 4), (5u8, 151, 0)] {
            let key = TileKey {
                face: vd_seed::bend::Face::from_index(face).expect("a face"),
                tx,
                ty,
            };
            solved.insert(key);
            for j in 0..1i32 << shift {
                for i in 0..1i32 << shift {
                    let node = lattice.index(key.face, (tx << shift) + i, (ty << shift) + j);
                    let share = ((i * 37 + j * 11) % 256) as u8;
                    rows.push(FarNode {
                        node,
                        share,
                        dry_m: if share < 255 {
                            (i * 13 - j * 7) as i16
                        } else {
                            DRY_M
                        },
                        floor_m: if share > 0 { (-40 - i) as i16 } else { DRY_M },
                        level_m: if share > 0 { (3 + j) as i16 } else { DRY_M },
                    });
                }
            }
        }
        assert_eq!(solved.len(), 2);
        let bytes = encode_far_ground(&rows, &solved, lattice.edge, shift).expect("coded");
        rows.sort_by_key(|r| r.node);
        let (back, back_solved) = decode_far_ground(&bytes, lattice.edge).expect("read back");
        assert_eq!(back, rows);
        assert_eq!(back_solved, solved);
        assert_eq!(
            decode_far(&bytes, lattice.edge),
            Some((rows.clone(), Some(solved.clone())))
        );
        assert_eq!(
            decode_far_ground(&bytes[..bytes.len() - 1], lattice.edge),
            None
        );
        assert_eq!(decode_far_ground(&bytes, lattice.edge + 1), None);
        let mut other = bytes.clone();
        other[0] = FAR_FORM;
        assert_eq!(decode_far_ground(&other, lattice.edge), None);
        let lakes = encode_far_nodes(&rows[..3]);
        assert_eq!(
            decode_far(&lakes, lattice.edge).map(|(r, s)| (r.len(), s)),
            Some((3, None))
        );
        assert_eq!(decode_far(&[9], lattice.edge), None);
        // ★ The far canopy rides after the nodes (B398 step 4): the same rows and tiles back, and the canopy; a canopy of another
        // edge or cut short refused.
        let n =
            crate::far_shares::cells_per_edge(lattice.edge, crate::plants::far_canopy::FIRST_LEVEL)
                as usize;
        let mut cells = vec![[0u8; crate::plants::far_canopy::PLANES]; 6 * n * n];
        cells[7][crate::plants::far_canopy::HELD] = 200;
        cells[7][crate::plants::far_canopy::TREES] = 90;
        let canopy = crate::plants::far_canopy::FarCanopy::from_first(lattice.edge, cells)
            .expect("the levels");
        let both = with_far_canopy(bytes.clone(), &canopy).expect("coded");
        let (r, s, c) = decode_far_all(&both, lattice.edge).expect("read back");
        assert_eq!(
            (r, s, c),
            (rows.clone(), Some(solved.clone()), Some(canopy))
        );
        assert_eq!(
            decode_far(&both, lattice.edge),
            Some((rows.clone(), Some(solved.clone())))
        );
        assert_eq!(decode_far_all(&both[..both.len() - 1], lattice.edge), None);
        assert_eq!(
            decode_far_all(&bytes, lattice.edge).map(|(_, _, c)| c),
            Some(None)
        );
        // A tile off the face is never solved; the set is empty when nothing is.
        assert!(!solved.contains(TileKey {
            face: vd_seed::bend::Face::from_index(0).expect("a face"),
            tx: -1,
            ty: 0
        }));
        assert!(SolvedTiles::new(4).is_empty());
    }
}
