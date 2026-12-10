//! ★ THE ROCK RECORD (the world move's S2; rulings B232 item 1 — the SL6 YES on its measured size —, B249, B259; the design
//! `docs/investigation/2026-11-11/world_move_outcrop_design.md` §3).
//!
//! The solve's stratigraphic column ([`crate::accommodation::Column`]) leaves the shard as ONE CODED BLOCK PER ROW TILE: the
//! cover's base and every preserved formation of every node, and the belts' words where a belt holds the node. The block
//! rides after the tile's rows on the one tile path (the store's tile row and `BulkMsg::ArtifactTile`'s bytes: no new arm), is
//! folded into the artifact's digest, and decodes alone on every host into the same integers — so the outcrop rule reads the
//! same rock on the shard and the client (SL10).
//!
//! **The record per node, in whole metres** (the rows' own unit): the cover's base `B`, then the formations oldest first —
//! each its thickness, its last and first pass, its depositional system with the fold bit, its coarse member's share and its
//! evaporite's — and on a belt node its tectonic rise and its distance to its plate's boundary. The thicknesses are the
//! differences of the formations' TOPS rounded to whole metres, so `B` plus the thicknesses is the column's top rounded the
//! rows' way: a column that stands to its ground stands to the row's height exactly.
//!
//! **The block** ([`STRUCTURE_FORM`]): the form byte, then ten streams, each its byte length and the JPEG-LS adaptive Rice
//! code of the fine tiles ([`crate::fine::coder`]): two rasters over the tile's nodes (the base less the row's height; the
//! formation count with the belt bit), six over the tile's formations in node order (thickness, last pass, its span back to
//! the first, the system with the fold bit, the two shares), two over its belt nodes (the rise, the boundary distance in
//! [`BOUNDARY_STEP_M`] steps). MEASURED on the bench (S0, D-TERRAIN-20): 0.70 formations a node, 22–30 MB coded for the home
//! planet.
//!
//! **Example.** A plain's node whose row stands at 212 m: its cover's base at 171 m, a river formation 29 m thick laid from
//! pass 120 to pass 388 with a fifth of its rock channel sand, a shelf formation 12 m thick over it from pass 395 to 405 —
//! its block entry reads base −41, count 2, and the two formations; the client decodes the same three numbers per formation
//! from the tile it already holds.

#![allow(
    clippy::integer_division,
    reason = "the record's words are whole metres and whole boundary steps: a rounding's exact integer quotient, one answer \
              on every host"
)]

use crate::accommodation::Column;
use crate::accommodation::column::{PACKAGE_FOLDED, SETTING_MASK};
use crate::artifact::{TILE_EDGE, tile_width};
use crate::fine::coder;
use crate::macro_lattice::MacroLattice;
use crate::solve::Z_STEPS_PER_M;
use vd_seed::bend::Face;

pub mod outcrop;

pub use outcrop::{
    BANDS_NONE_OVER, BANDS_NONE_UNDER, Bands, BlockContacts, ColumnField, Contacts, Layer,
    OutcropLaws, PointRock, contacts_at, drawn_basement, drawn_rocks, rock_at,
};

/// The block's form byte.
pub const STRUCTURE_FORM: u8 = 1;
/// The boundary distance's step in the record, metres (the bench's: 8 389 km in a `u16` of them).
pub const BOUNDARY_STEP_M: u32 = 128;
/// The record's word for a node with no plate boundary (a body of one plate).
pub const NO_BOUNDARY: i32 = -1;
/// The block's streams.
const STREAMS: usize = 10;

/// ★ ONE FORMATION as the record holds it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Formation {
    /// Its thickness, whole metres (the difference of its top and the top under it, each rounded).
    pub thick_m: i32,
    /// The last pass that laid rock in it, and the first.
    pub age: u16,
    pub first: u16,
    /// The depositional system (`SETTING_MASK`) and the fold bit (`PACKAGE_FOLDED`), as the column's byte.
    pub setting: u8,
    /// The coarse member's share and the evaporite's, `0..=255`.
    pub share: u8,
    pub evap: u8,
}

/// ★ A BELT NODE'S WORDS: its tectonic rise, whole metres, and its distance to its plate's boundary in
/// [`BOUNDARY_STEP_M`] steps ([`NO_BOUNDARY`] for none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeltWords {
    pub uplift_m: i32,
    pub boundary_steps: i32,
}

/// ★ ONE NODE'S COLUMN as the record holds it: the cover's base (whole metres over the ladder radius; over the ground where
/// the cover is gone), the formations oldest first, and the belt's words where a belt holds the node.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodeColumn {
    pub base_m: i32,
    pub formations: Vec<Formation>,
    pub belt: Option<BeltWords>,
}

impl NodeColumn {
    /// The column's top, whole metres: the base and every formation over it.
    #[must_use]
    pub fn top_m(&self) -> i64 {
        i64::from(self.base_m)
            + self
                .formations
                .iter()
                .map(|f| i64::from(f.thick_m))
                .sum::<i64>()
    }
}

/// Sixteenths to whole metres, rounded half up — the rows' own rounding (`artifact::metres_i16`) without its clamp.
fn round_m(sixteenths: i64) -> i64 {
    (sixteenths + i64::from(Z_STEPS_PER_M / 2)).div_euclid(i64::from(Z_STEPS_PER_M))
}

/// ★ NODE `k`'s COLUMN from the solve's column: the base and each formation's top rounded to whole metres, the thicknesses
/// their differences; the belt's words where [`Column::close`] marked a belt.
#[must_use]
pub fn node_column(column: &Column, k: usize) -> NodeColumn {
    let base = i64::from(column.base[k]);
    let base_m = round_m(base);
    let mut below = base_m;
    let mut cum = base;
    let formations = column.stack[k]
        .iter()
        .map(|p| {
            cum += i64::from(p.thick);
            let top = round_m(cum);
            let f = Formation {
                thick_m: (top - below) as i32,
                age: p.age,
                first: p.first,
                setting: p.setting,
                share: p.share,
                evap: p.evap,
            };
            below = top;
            f
        })
        .collect();
    let belt = column
        .belt
        .get(k)
        .copied()
        .unwrap_or(false)
        .then(|| BeltWords {
            uplift_m: round_m(i64::from(column.uplifted[k])) as i32,
            boundary_steps: match column.boundary_m.get(k) {
                Some(&b) if b != u32::MAX => ((b + BOUNDARY_STEP_M / 2) / BOUNDARY_STEP_M) as i32,
                _ => NO_BOUNDARY,
            },
        });
    NodeColumn {
        base_m: base_m as i32,
        formations,
        belt,
    }
}

/// The setting byte as the record's four bits (the system low, the fold bit at bit three), and back.
fn setting_word(setting: u8) -> i32 {
    i32::from(setting & SETTING_MASK) | (i32::from(setting & PACKAGE_FOLDED != 0) << 3)
}

fn setting_of_word(word: i32) -> Option<u8> {
    let w = u8::try_from(word).ok().filter(|&w| w < 16)?;
    Some((w & SETTING_MASK) | if w & 8 != 0 { PACKAGE_FOLDED } else { 0 })
}

/// One stream: its byte length and its code; an empty stream is its zero length alone.
fn put_stream(out: &mut Vec<u8>, q: &[i32], w: usize, h: usize) -> Option<()> {
    let code = if q.is_empty() {
        Vec::new()
    } else {
        coder::encode(q, w, h)?
    };
    out.extend_from_slice(&u32::try_from(code.len()).ok()?.to_le_bytes());
    out.extend_from_slice(&code);
    Some(())
}

/// ★ A TILE'S BLOCK: the columns of its `w × h` nodes in the tile's row order over its rows' heights `z_m`. `None` where a
/// word cannot be coded (a residual past the coder's 24 bits: a defect, never a world).
#[must_use]
pub fn encode_tile(columns: &[NodeColumn], z_m: &[i16], w: usize, h: usize) -> Option<Vec<u8>> {
    if (columns.len() != w * h) | (z_m.len() != w * h) {
        return None;
    }
    let mut base = Vec::with_capacity(w * h);
    let mut count = Vec::with_capacity(w * h);
    let mut s: [Vec<i32>; 6] = Default::default();
    let (mut uplift, mut boundary) = (Vec::new(), Vec::new());
    for (c, &z) in columns.iter().zip(z_m) {
        base.push(c.base_m - i32::from(z));
        count.push((i32::try_from(c.formations.len()).ok()? << 1) | i32::from(c.belt.is_some()));
        for f in &c.formations {
            s[0].push(f.thick_m);
            s[1].push(i32::from(f.age));
            s[2].push(i32::from(f.age) - i32::from(f.first));
            s[3].push(setting_word(f.setting));
            s[4].push(i32::from(f.share));
            s[5].push(i32::from(f.evap));
        }
        if let Some(b) = c.belt {
            uplift.push(b.uplift_m);
            boundary.push(b.boundary_steps);
        }
    }
    let mut out = vec![STRUCTURE_FORM];
    put_stream(&mut out, &base, w, h)?;
    put_stream(&mut out, &count, w, h)?;
    for q in &s {
        put_stream(&mut out, q, q.len(), 1)?;
    }
    put_stream(&mut out, &uplift, uplift.len(), 1)?;
    put_stream(&mut out, &boundary, boundary.len(), 1)?;
    Some(out)
}

/// The block's streams' codes, in order; `None` for another form or a short block.
fn streams_of(bytes: &[u8]) -> Option<[&[u8]; STREAMS]> {
    let (&form, mut rest) = bytes.split_first()?;
    if form != STRUCTURE_FORM {
        return None;
    }
    let mut out: [&[u8]; STREAMS] = [&[]; STREAMS];
    for slot in &mut out {
        let (len, tail) = rest.split_at_checked(4)?;
        let len = u32::from_le_bytes(len.try_into().ok()?) as usize;
        let (code, tail) = tail.split_at_checked(len)?;
        *slot = code;
        rest = tail;
    }
    rest.is_empty().then_some(out)
}

/// One stream back: `n` samples, `w` wide; nothing for none.
fn get_stream(code: &[u8], n: usize, w: usize) -> Option<Vec<i32>> {
    if n == 0 {
        return code.is_empty().then(Vec::new);
    }
    coder::decode(code, w, n / w)
}

/// ★ A TILE'S COLUMNS BACK from its block over its rows' heights `z_m` (`w × h`); `None` for a block that is not one: another
/// form, a short or long block, a word out of its range.
#[must_use]
pub fn decode_tile(bytes: &[u8], z_m: &[i16], w: usize, h: usize) -> Option<Vec<NodeColumn>> {
    if z_m.len() != w * h {
        return None;
    }
    let st = streams_of(bytes)?;
    let base = get_stream(st[0], w * h, w)?;
    let count = get_stream(st[1], w * h, w)?;
    let total: usize = count
        .iter()
        .map(|&c| usize::try_from(c >> 1).ok())
        .sum::<Option<usize>>()?;
    let belts = count.iter().filter(|&&c| c & 1 != 0).count();
    let mut s: [Vec<i32>; 6] = Default::default();
    for (k, q) in s.iter_mut().enumerate() {
        *q = get_stream(st[2 + k], total, total.max(1))?;
    }
    let uplift = get_stream(st[8], belts, belts.max(1))?;
    let boundary = get_stream(st[9], belts, belts.max(1))?;
    let byte = |v: i32| u8::try_from(v).ok();
    let formation = |i: usize| -> Option<Formation> {
        let age = u16::try_from(s[1][i]).ok()?;
        let span = u16::try_from(s[2][i]).ok()?;
        Some(Formation {
            thick_m: s[0][i],
            age,
            first: age.checked_sub(span)?,
            setting: setting_of_word(s[3][i])?,
            share: byte(s[4][i])?,
            evap: byte(s[5][i])?,
        })
    };
    let (mut at, mut belt_at) = (0usize, 0usize);
    let mut out = Vec::with_capacity(w * h);
    for ((&b, &c), &z) in base.iter().zip(&count).zip(z_m) {
        let n = (c >> 1) as usize;
        let formations = (at..at + n).map(formation).collect::<Option<Vec<_>>>()?;
        at += n;
        let belt = if c & 1 != 0 {
            belt_at += 1;
            Some(BeltWords {
                uplift_m: uplift[belt_at - 1],
                boundary_steps: boundary[belt_at - 1],
            })
        } else {
            None
        };
        out.push(NodeColumn {
            base_m: b.checked_add(i32::from(z))?,
            formations,
            belt,
        });
    }
    Some(out)
}

/// ★ EVERY TILE'S BLOCK of a solved world, in the artifact's tile order (face, then `ty`, then `tx`), from the solve's column
/// and the rows' heights `z_m` (node order) — on `threads` threads, the same bytes on any count.
///
/// # Panics
/// Where a tile's words cannot be coded (a residual past the coder's 24 bits): a defect in the solve, never a world.
#[must_use]
pub fn tile_blocks(
    lattice: &MacroLattice,
    column: &Column,
    z_m: &[i16],
    threads: usize,
) -> Vec<Vec<u8>> {
    let edge = lattice.edge;
    let per = edge.div_ceil(TILE_EDGE);
    let tiles = 6 * (per * per) as usize;
    crate::par::map(tiles, threads, |t| {
        let t = t as u32;
        let face = Face::ALL[(t / (per * per)) as usize];
        let (ty, tx) = ((t / per) % per, t % per);
        let (w, h) = (tile_width(edge, tx), tile_width(edge, ty));
        let mut columns = Vec::with_capacity((w * h) as usize);
        let mut zs = Vec::with_capacity((w * h) as usize);
        for j in ty * TILE_EDGE..ty * TILE_EDGE + h {
            for i in tx * TILE_EDGE..tx * TILE_EDGE + w {
                let node = lattice.index(face, i as i32, j as i32) as usize;
                columns.push(node_column(column, node));
                zs.push(z_m[node]);
            }
        }
        encode_tile(&columns, &zs, w as usize, h as usize)
            .expect("a solved column's words fit the coder")
    })
}

/// ★ A WORLD'S RECORD DECODED (the shard's and a bench's reader of a whole artifact): every node's row height and province,
/// and its column.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decoded {
    pub rows: Vec<(i16, u8)>,
    pub columns: Vec<NodeColumn>,
}

impl Decoded {
    /// Every tile's block decoded over its rows, on `threads` threads; `None` for a world without the record or a block that
    /// does not decode.
    #[must_use]
    pub fn of(
        artifact: &crate::artifact::Artifact,
        lattice: &MacroLattice,
        threads: usize,
    ) -> Option<Decoded> {
        if artifact.structure.is_empty() {
            return None;
        }
        let edge = lattice.edge;
        let per = edge.div_ceil(TILE_EDGE);
        let tiles = crate::par::map(artifact.structure.len(), threads, |t| {
            let t = t as u32;
            let face = Face::ALL[(t / (per * per)) as usize];
            let (ty, tx) = ((t / per) % per, t % per);
            let tile = artifact.tile(face, tx, ty);
            let z: Vec<i16> = tile.rows.iter().map(|r| r.z_m).collect();
            let (w, h) = (tile_width(edge, tx) as usize, tile_width(edge, ty) as usize);
            decode_tile(&tile.structure, &z, w, h).map(|c| (face, tx, ty, c))
        });
        let n = artifact.rows.len();
        let mut columns = vec![NodeColumn::default(); n];
        for tile in tiles {
            let (face, tx, ty, cs) = tile?;
            let w = tile_width(edge, tx);
            for (k, c) in cs.into_iter().enumerate() {
                let (i, j) = (tx * TILE_EDGE + k as u32 % w, ty * TILE_EDGE + k as u32 / w);
                columns[lattice.index(face, i as i32, j as i32) as usize] = c;
            }
        }
        Some(Decoded {
            rows: artifact.rows.iter().map(|r| (r.z_m, r.province)).collect(),
            columns,
        })
    }
}

/// ★ THE RECORD ROUND A SET OF NODES, FOR ANY HOST (the fine solves' domains, the client's drawn pieces): every row tile that
/// holds a node within four rings of `nodes` (the outcrop rule reads each cell's 6 × 6 block and each block node's own eight
/// neighbours), each taken from `tile` by pointer — its rows' heights and provinces and its decoded columns, in the tile's
/// row order; `None` where a tile is not held or its block does not decode.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NodesField {
    edge: u32,
    tiles: std::collections::BTreeMap<(u8, u32, u32), std::sync::Arc<TileRecord>>,
}

/// One row tile's rows (height, province) and columns, in the tile's row order, as a host holds them.
pub type TileRecord = (Vec<(i16, u8)>, Vec<NodeColumn>);

impl NodesField {
    /// The field round `nodes` (see the type).
    pub fn gather(
        lattice: &MacroLattice,
        nodes: &std::collections::BTreeSet<u32>,
        tile: &dyn Fn(u8, u32, u32) -> Option<std::sync::Arc<TileRecord>>,
    ) -> Option<NodesField> {
        let mut ring = nodes.clone();
        for _ in 0..4 {
            let next: Vec<u32> = ring
                .iter()
                .flat_map(|&n| lattice.neighbours(n))
                .filter(|&m| m != crate::macro_lattice::NO_NODE)
                .collect();
            ring.extend(next);
        }
        let mut tiles = std::collections::BTreeMap::new();
        for n in ring {
            let (face, i, j) = lattice.split(n);
            let key = (face.index(), i as u32 / TILE_EDGE, j as u32 / TILE_EDGE);
            if let std::collections::btree_map::Entry::Vacant(e) = tiles.entry(key) {
                e.insert(tile(key.0, key.1, key.2)?);
            }
        }
        Some(NodesField {
            edge: lattice.edge,
            tiles,
        })
    }
}

impl ColumnField for NodesField {
    fn node(&self, node: u32) -> Option<(i16, u8, &NodeColumn)> {
        let per_face = self.edge * self.edge;
        let (face, rest) = ((node / per_face) as u8, node % per_face);
        let (i, j) = (rest % self.edge, rest / self.edge);
        let (tx, ty) = (i / TILE_EDGE, j / TILE_EDGE);
        let record = self.tiles.get(&(face, tx, ty))?;
        let k = ((j - ty * TILE_EDGE) * tile_width(self.edge, tx) + (i - tx * TILE_EDGE)) as usize;
        let &(z, p) = record.0.get(k)?;
        Some((z, p, record.1.get(k)?))
    }
}

/// ★ A WORLD'S RECORD DECODED TILE BY TILE ON FIRST READ (the planet's shard's far fold, S5): each row tile's block decoded
/// the first time a node in it is read and kept, so a reader that touches only some tiles (the laws' sample, the bare nodes)
/// pays for those alone; safe to read from many threads.
pub struct LazyRecord<'a> {
    artifact: &'a crate::artifact::Artifact,
    edge: u32,
    per: u32,
    tiles: Vec<std::sync::OnceLock<Option<TileRecord>>>,
}

impl<'a> LazyRecord<'a> {
    /// The record of `artifact`; `None` for a world without one.
    #[must_use]
    pub fn of(
        artifact: &'a crate::artifact::Artifact,
        lattice: &MacroLattice,
    ) -> Option<LazyRecord<'a>> {
        if artifact.structure.is_empty() {
            return None;
        }
        let edge = lattice.edge;
        let per = edge.div_ceil(TILE_EDGE);
        Some(LazyRecord {
            artifact,
            edge,
            per,
            tiles: (0..artifact.structure.len())
                .map(|_| std::sync::OnceLock::new())
                .collect(),
        })
    }

    fn decode(&self, face: u8, tx: u32, ty: u32) -> Option<TileRecord> {
        let tile = self.artifact.tile(Face::ALL[usize::from(face)], tx, ty);
        let rows: Vec<(i16, u8)> = tile.rows.iter().map(|r| (r.z_m, r.province)).collect();
        let z: Vec<i16> = rows.iter().map(|r| r.0).collect();
        let (w, h) = (
            tile_width(self.edge, tx) as usize,
            tile_width(self.edge, ty) as usize,
        );
        let columns = decode_tile(&tile.structure, &z, w, h)?;
        Some((rows, columns))
    }
}

impl ColumnField for LazyRecord<'_> {
    fn node(&self, node: u32) -> Option<(i16, u8, &NodeColumn)> {
        let per_face = self.edge * self.edge;
        let (face, rest) = ((node / per_face) as u8, node % per_face);
        let (i, j) = (rest % self.edge, rest / self.edge);
        let (tx, ty) = (i / TILE_EDGE, j / TILE_EDGE);
        let t = ((u32::from(face) * self.per + ty) * self.per + tx) as usize;
        let record = self
            .tiles
            .get(t)?
            .get_or_init(|| self.decode(face, tx, ty))
            .as_ref()?;
        let k = ((j - ty * TILE_EDGE) * tile_width(self.edge, tx) + (i - tx * TILE_EDGE)) as usize;
        let &(z, p) = record.0.get(k)?;
        Some((z, p, record.1.get(k)?))
    }
}

impl ColumnField for Decoded {
    fn node(&self, node: u32) -> Option<(i16, u8, &NodeColumn)> {
        let k = node as usize;
        let &(z, province) = self.rows.get(k)?;
        Some((z, province, self.columns.get(k)?))
    }
}

#[cfg(test)]
mod tests {
    //! ★ A TEST MAY TAKE A REMAINDER (ruling F7's rule is about the SHIPPED path): a fixture spreads its made columns' words
    //! with a remainder.
    #![allow(
        clippy::modulo_arithmetic,
        clippy::needless_range_loop,
        reason = "a test's fixture picks its words with a remainder and writes the column's vectors at one index; never the \
                  record's path"
    )]
    use super::*;
    use crate::accommodation::column::{SETTING_LAKE, SETTING_RIVER, SETTING_SHELF};

    fn f(thick_m: i32, age: u16, first: u16, setting: u8, share: u8, evap: u8) -> Formation {
        Formation {
            thick_m,
            age,
            first,
            setting,
            share,
            evap,
        }
    }

    /// A tile of three nodes a row and two rows: bare, one formation, a folded belt node, a node of one plate, a deep
    /// cover — every column back exactly, and every malformed block refused.
    #[test]
    fn a_tiles_columns_come_back_exactly() {
        let columns = vec![
            NodeColumn {
                base_m: 230,
                formations: Vec::new(),
                belt: None,
            },
            NodeColumn {
                base_m: 171,
                formations: vec![
                    f(29, 388, 120, SETTING_RIVER, 51, 0),
                    f(12, 405, 395, SETTING_SHELF, 200, 0),
                ],
                belt: None,
            },
            NodeColumn {
                base_m: 1_904,
                formations: vec![f(640, 200, 3, SETTING_SHELF | PACKAGE_FOLDED, 9, 0)],
                belt: Some(BeltWords {
                    uplift_m: 3_120,
                    boundary_steps: 1_502,
                }),
            },
            NodeColumn {
                base_m: -4_011,
                formations: vec![f(9_000, 413, 0, SETTING_LAKE, 0, 255)],
                belt: Some(BeltWords {
                    uplift_m: 0,
                    boundary_steps: NO_BOUNDARY,
                }),
            },
            NodeColumn::default(),
            NodeColumn {
                base_m: 15,
                formations: vec![f(1, 1, 1, SETTING_RIVER, 255, 0)],
                belt: None,
            },
        ];
        let z_m: Vec<i16> = vec![212, 212, 2_544, 4_989, 0, 16];
        let block = encode_tile(&columns, &z_m, 3, 2).expect("codes");
        assert_eq!(decode_tile(&block, &z_m, 3, 2), Some(columns.clone()));
        assert_eq!(columns[1].top_m(), 212);
        // Another form, a short block, a long block, the wrong raster.
        let mut other = block.clone();
        other[0] = 2;
        assert_eq!(decode_tile(&other, &z_m, 3, 2), None);
        assert_eq!(decode_tile(&block[..block.len() - 1], &z_m, 3, 2), None);
        let mut long = block.clone();
        long.push(0);
        assert_eq!(decode_tile(&long, &z_m, 3, 2), None);
        assert_eq!(decode_tile(&block, &z_m[..5], 3, 2), None);
        assert_eq!(encode_tile(&columns[..5], &z_m, 3, 2), None);
    }

    /// ★ ONE RECORD ON BOTH PATHS (SL10; the design §4.1's no-drift test): a made column on the moon's lattice becomes its
    /// tiles' blocks — the same bytes on one thread and on four —; the shard's whole decode gives every node's own column,
    /// and a tile's bytes as the client receives them (rows, then the block, split by its node count) decode to the same.
    #[test]
    fn the_record_is_the_same_on_the_shards_path_and_the_clients() {
        use crate::accommodation::column::Package;
        use crate::artifact::{ARTIFACT_VERSION, Artifact, ROW_BYTES, Row, Tile, TileCache};
        let moon = crate::home::home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let n = lattice.node_count();
        // Each node's made ground and column from its place: a cover thickening east, a second formation on every third
        // row, a belt on the first face's middle band.
        let z16: Vec<i32> = (0..n as u32)
            .map(|k| {
                let (_, i, j) = lattice.split(k);
                (1_000 + 3 * i - 2 * j) * 16 + (k % 7) as i32
            })
            .collect();
        let mut column = Column::start(&z16);
        for k in 0..n {
            let (face, i, j) = lattice.split(k as u32);
            let thick = 16 * (20 + i) + (k % 5) as i32;
            column.base[k] = z16[k] - thick;
            let mut stack = vec![Package {
                thick,
                age: 100 + (i % 9) as u16,
                first: 40,
                setting: SETTING_SHELF
                    | if face == Face::PosX {
                        PACKAGE_FOLDED
                    } else {
                        0
                    },
                share: (j % 256) as u8,
                evap: 0,
            }];
            if j % 3 == 0 {
                column.base[k] -= 80;
                stack.insert(
                    0,
                    Package {
                        thick: 80,
                        age: 20,
                        first: 3,
                        setting: SETTING_LAKE,
                        share: 9,
                        evap: 17,
                    },
                );
            }
            column.stack[k] = stack;
            column.uplifted[k] = 16 * 2_000 + i;
        }
        column.belt = (0..n)
            .map(|k| lattice.split(k as u32).0 == Face::PosX)
            .collect();
        column.boundary_m = (0..n as u32).map(|k| 5_000 + 77 * k).collect();
        let mut row = Row::from_bytes([0u8; ROW_BYTES]);
        let artifact = Artifact {
            edge: lattice.edge,
            version: ARTIFACT_VERSION,
            sea_m: crate::artifact::DRY_M,
            rows: z16
                .iter()
                .map(|&z| {
                    row.z_m = crate::artifact::metres_i16(z);
                    row
                })
                .collect(),
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: Vec::new(),
            lakes: Vec::new(),
            structure: Vec::new(),
        };
        assert!(
            LazyRecord::of(&artifact, &lattice).is_none(),
            "a world without the record"
        );
        let one = artifact.clone().with_structure(&lattice, &column, 1);
        let four = artifact.with_structure(&lattice, &column, 4);
        assert_eq!(one.structure, four.structure);
        assert_eq!(one.digest(), four.digest());
        // ★ (B381) The 128 m level's point columns over a square of cells read the record the same on one thread and on three.
        let rung = crate::fine::l1::L1_RUNG;
        let shift = crate::fine::l1::cells_per_node_shift(&moon, &lattice, rung).expect("nested");
        let cells: Vec<crate::fine::points::CellId> = (0..48)
            .flat_map(|b| {
                (0..48).map(move |a| crate::fine::points::CellId {
                    face: Face::PosX.index(),
                    i: (12 << shift) + a,
                    j: (12 << shift) + b,
                })
            })
            .collect();
        let columns = crate::fine::rock::point_columns(&moon, &lattice, &four, rung, &cells)
            .expect("every cell's column");
        assert_eq!(columns.len(), cells.len());
        assert_eq!(
            crate::fine::rock::point_columns_on(&moon, &lattice, &four, rung, &cells, 3),
            Some(columns)
        );
        let decoded = Decoded::of(&four, &lattice, 4).expect("the record decodes");
        for k in 0..n {
            assert_eq!(decoded.columns[k], node_column(&column, k), "node {k}");
            assert_eq!(
                decoded.columns[k].top_m(),
                i64::from(four.rows[k].z_m),
                "node {k}'s top"
            );
        }
        // ★ The shard's far fold reads the record tile by tile (S5): every node as the whole decode gives it, in any order.
        let lazy = LazyRecord::of(&four, &lattice).expect("the record");
        for k in (0..n as u32).rev() {
            assert_eq!(lazy.node(k), decoded.node(k), "node {k}");
        }
        assert_eq!(lazy.node(n as u32), None);
        // The client's path: a tile's bytes, split by its node count, into the tile cache, and its columns back.
        // The face's last tile along `x`: the narrow one where the edge is no whole number of tiles.
        let (face, tx, ty) = (Face::PosX, four.tiles_per_edge() - 1, 0);
        let bytes = four.tile(face, tx, ty).to_bytes();
        let nodes = (tile_width(four.edge, tx) * tile_width(four.edge, ty)) as usize;
        let (rows, block) = Tile::split_bytes(&bytes, nodes).expect("splits");
        let mut cache = TileCache::new(four.edge);
        cache.apply(Tile {
            face: face.index(),
            tx,
            ty,
            rows,
            structure: block,
        });
        let held = cache
            .columns(face.index(), tx, ty)
            .expect("the client decodes the tile");
        let w = tile_width(four.edge, tx);
        for (k, c) in held.iter().enumerate() {
            let (i, j) = (tx * TILE_EDGE + k as u32 % w, ty * TILE_EDGE + k as u32 / w);
            let node = lattice.index(face, i as i32, j as i32) as usize;
            assert_eq!(c, &decoded.columns[node]);
        }
    }

    /// The setting byte's four bits: every system with and without the fold bit, and no word past four bits.
    #[test]
    fn the_setting_word_round_trips() {
        for s in 0..8u8 {
            for fold in [0, PACKAGE_FOLDED] {
                assert_eq!(setting_of_word(setting_word(s | fold)), Some(s | fold));
            }
        }
        assert_eq!(setting_of_word(16), None);
        assert_eq!(setting_of_word(-1), None);
    }

    /// A column's thicknesses are its rounded tops' differences: base 2.5 m, packages of 0.5 m and 1.25 m — tops at
    /// 3.0 and 4.25 m round to 3 and 4, so the thicknesses read 0 and 1 and the top stands at the column's own, rounded.
    #[test]
    fn the_thicknesses_are_the_rounded_tops_differences() {
        let mut column = Column::start(&[40]);
        column.stack[0] = vec![
            crate::accommodation::column::Package {
                thick: 8,
                age: 3,
                first: 1,
                setting: SETTING_RIVER,
                share: 10,
                evap: 0,
            },
            crate::accommodation::column::Package {
                thick: 20,
                age: 5,
                first: 4,
                setting: SETTING_LAKE,
                share: 0,
                evap: 7,
            },
        ];
        let c = node_column(&column, 0);
        assert_eq!(c.base_m, 3);
        assert_eq!(
            c.formations.iter().map(|f| f.thick_m).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(c.top_m(), round_m(40 + 28));
        assert_eq!(c.belt, None);
    }
}
