//! ★ A 16 m TILE'S PLANTS RECORD (rulings B385–B391; the plants' design §2, §5 and §9a step 2): what the planet's shard computes
//! once for a finished 16 m tile and stores, and what crosses to the client — the tile's canopy plane (its level 0; the coarser
//! levels the fold of it, made again on either host by [`Plane::new`]'s one rule) and its standing plants named by their
//! candidates: the trees on the trees' level with their layer, the shrubs on the shrubs' level (B390: every other fact is
//! computed again on each host by the same fenced code).
//!
//! THE BYTES: the record is its [`pieces`] — each plane level, then the plants, then the rocks' field (B389) — each sent on its own
//! by distance.

use crate::fine::coder;
use crate::fine::l1::TileKey;
use crate::fine::read::FineBook;
use crate::forest::{self, Tree};
use crate::plants::field::{LawField, PLANE_BYTES, Plane};
use crate::plants::rocks::RockField;

/// The record's first byte.
pub const PLANTS_FORM: u8 = 0x50;
/// ★ THE PLANTS' LAW'S VERSION: a record made under another is made again (3: the rocks' field joins the record, B389; 4: the
/// run-on's flats routed by the coarser surface and its 16 m halo by the law's plateau, rulings B414–B415).
pub const PLANTS_VERSION: u32 = 4;

/// One standing plant: its cell on its level, counted from the tile's first cell there, and its candidate; a tree's layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Standing {
    pub y: u32,
    pub x: u32,
    pub k: u8,
    pub canopy: bool,
}

/// ★ A TILE'S PLANTS: its plane's level 0 (a cell's bytes, row by row), its trees and its shrubs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileRecord {
    /// The plane's side in 16 m cells.
    pub side: u32,
    /// The trees' level's cells to one 16 m cell along a side (the shrubs' level twice it).
    pub ratio: u32,
    pub plane0: Vec<[u8; PLANE_BYTES]>,
    pub trees: Vec<Standing>,
    pub shrubs: Vec<Standing>,
    /// ★ The tile's rock field (B389; [`crate::plants::rocks::rock_field`]), where its ring's ground reads.
    pub rocks: Option<RockField>,
}

impl TileRecord {
    /// The plane with its means ([`Plane::new`]'s fold of level 0).
    #[must_use]
    pub fn plane(&self) -> Plane {
        Plane::from_level0(self.side as usize, self.plane0.clone())
    }
}

/// The trees' blocks a job places at a time, trees' cells a side (the exact sums make any split the same plants, B388).
const BLOCK_CELLS: i32 = 512;

/// ★ THE RECORD OF A FINISHED 16 m TILE `key` of `book` (the tile and its neighbours held): its plane and its plants by the law
/// ([`super::trees::rect_plants`], in blocks). `None` where the tile or the body's levels do not read.
#[must_use]
pub fn make(
    field: &mut LawField<'_>,
    body: &crate::BodyDefinition,
    book: &FineBook,
    (key, threads): (TileKey, usize),
) -> Option<TileRecord> {
    let plane = field.plane_of(book, key.face, key.tx, key.ty)?;
    // The planes round the tile made once here, then held by every block's field (no plane made twice).
    for dy in -1..=1 {
        for dx in -1..=1 {
            let _ = field.plane_of(book, key.face, key.tx + dx, key.ty + dy);
        }
    }
    let side = book.side() as i32;
    let n_tree = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let ratio = i64::from(n_tree).div_euclid(i64::from(book.edge_cells())) as i32;
    let cells = side * ratio;
    let (i_base, j_base) = (key.tx * cells, key.ty * cells);
    let shrub_k = 1i32 << (forest::TREE_RUNG - forest::SHRUB_RUNG);
    let (mut trees, mut shrubs) = (Vec::new(), Vec::new());
    // ★ THE BLOCKS ON `threads` THREADS, TAKEN IN TURN (B392): the exact sums make any split the same plants (B388), so the
    // record is the same bytes on any number of them; each block's field a sibling of this one.
    let starts: Vec<(i32, i32)> = (0..cells)
        .step_by(BLOCK_CELLS as usize)
        .flat_map(|b| {
            (0..cells)
                .step_by(BLOCK_CELLS as usize)
                .map(move |a| (a, b))
        })
        .collect();
    let proto = &*field;
    let blocks = crate::par::map_in_turn(starts.len(), threads, |n| {
        let (a, b) = starts[n];
        let rect = (
            i_base + a,
            i_base + (a + BLOCK_CELLS).min(cells),
            j_base + b,
            j_base + (b + BLOCK_CELLS).min(cells),
        );
        // ★ (Each block's plants cut to their standing words in its own thread — MEASURED, the forest tile: holding every block's
        // whole trees, ~100 bytes each, until the end was part of the record's peak.)
        super::trees::rect_plants(&mut proto.sibling(), body, book, key.face, rect).map(|ts| {
            let (mut tr, mut sh) = (Vec::new(), Vec::new());
            for t in &ts {
                if matches!(
                    t.species,
                    forest::Species::DwarfPine | forest::Species::Willow
                ) {
                    sh.push(standing(t, (i_base * shrub_k, j_base * shrub_k)));
                } else {
                    tr.push(standing(t, (i_base, j_base)));
                }
            }
            (tr, sh)
        })
    });
    for block in blocks {
        let (tr, sh) = block?;
        trees.extend(tr);
        shrubs.extend(sh);
    }
    trees.sort();
    shrubs.sort();
    let rocks = super::rocks::rock_field(field, body, book, key);
    Some(TileRecord {
        side: side as u32,
        ratio: ratio as u32,
        plane0: plane.levels[0].clone(),
        trees,
        shrubs,
        rocks,
    })
}

/// A plant's place counted from the tile's first cell on its level.
fn standing(t: &Tree, (i0, j0): (i32, i32)) -> Standing {
    Standing {
        y: (t.cell.j - j0) as u32,
        x: (t.cell.i - i0) as u32,
        k: t.k,
        canopy: t.canopy,
    }
}

/// A piece's kind byte for the plants (every smaller kind a plane level).
pub const PLANTS_PIECE: u8 = 0xF0;
/// ★ A piece's kind byte for the rocks' field (B389): it crosses as the plants do, within their reach.
pub const ROCKS_PIECE: u8 = 0xF1;

/// ★ WHAT A PIECE HOLDS: one level of the tile's plane, or its plants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece {
    /// The plane's level `k` (its squares `side >> k` a side).
    Plane(u8),
    /// The trees and the shrubs.
    Plants,
    /// The rocks' field.
    Rocks,
}

/// ★ A RECORD'S PIECES, each sent on its own by distance (the plants' design §5, §9a step 3): the plane's levels finest first
/// (level `k` crosses where the 16 m tile's own level `k` does), then the plants (within the pictures' reach). Each piece
/// `[PLANTS_FORM, PLANTS_VERSION (u32 LE), kind, side (u16 LE), ratio (u8)]` and its streams, each behind its length (u32 LE):
/// a plane level its [`PLANE_BYTES`] rasters; the plants, for the trees then the shrubs, a row's count for each of the level's
/// rows over the tile, the gaps of `x·4 + k` within each row and the layers — every stream through the tiles' adaptive Rice
/// coder ([`crate::fine::coder`]).
#[must_use]
pub fn pieces(r: &TileRecord) -> Option<Vec<Vec<u8>>> {
    let plane = r.plane();
    let mut out = Vec::with_capacity(plane.levels.len() + 1);
    for (k, level) in plane.levels.iter().enumerate() {
        let side = (r.side as usize) >> k;
        let mut piece = head(r, u8::try_from(k).ok()?)?;
        for b in 0..PLANE_BYTES {
            let q: Vec<i32> = level.iter().map(|w| i32::from(w[b])).collect();
            push(&mut piece, &coder::encode(&q, side, side)?);
        }
        out.push(piece);
    }
    let mut piece = head(r, PLANTS_PIECE)?;
    let rows = r.side as usize * r.ratio as usize;
    for (list, rows) in [(&r.trees, rows), (&r.shrubs, rows * 2)] {
        let (counts, gaps) = rows_of(list, rows);
        push(&mut piece, &coder::encode(&counts, counts.len(), 1)?);
        push(&mut piece, &coder::encode(&gaps, gaps.len(), 1)?);
        let layers: Vec<i32> = list.iter().map(|s| i32::from(s.canopy)).collect();
        push(&mut piece, &coder::encode(&layers, layers.len(), 1)?);
    }
    out.push(piece);
    // ★ The rocks' field: its cover, kind, channel share and least kept clast (mm), each a raster through the coder.
    if let Some(rocks) = &r.rocks {
        let side = rocks.side as usize;
        let mut piece = head(r, ROCKS_PIECE)?;
        let rasters: [Vec<i32>; 4] = [
            rocks.cover.iter().map(|&v| i32::from(v)).collect(),
            rocks.kind.iter().map(|&v| i32::from(v)).collect(),
            rocks.river.iter().map(|&v| i32::from(v)).collect(),
            rocks.dc_mm.iter().map(|&v| i32::from(v)).collect(),
        ];
        for q in &rasters {
            push(&mut piece, &coder::encode(q, side, side)?);
        }
        out.push(piece);
    }
    Some(out)
}

/// A piece's head.
fn head(r: &TileRecord, kind: u8) -> Option<Vec<u8>> {
    let mut out = vec![PLANTS_FORM];
    out.extend_from_slice(&PLANTS_VERSION.to_le_bytes());
    out.push(kind);
    out.extend_from_slice(&u16::try_from(r.side).ok()?.to_le_bytes());
    out.push(u8::try_from(r.ratio).ok()?);
    Some(out)
}

/// ★ A PIECE'S KIND, side and ratio from its head; `None` where it is not a piece of this version.
#[must_use]
pub fn piece_of(bytes: &[u8]) -> Option<(Piece, u32, u32)> {
    let mut at = Reader { bytes, at: 0 };
    if at.byte()? != PLANTS_FORM || at.u32()? != PLANTS_VERSION {
        return None;
    }
    let kind = at.byte()?;
    let side = u32::from(u16::from_le_bytes([at.byte()?, at.byte()?]));
    let ratio = u32::from(at.byte()?);
    let piece = match kind {
        PLANTS_PIECE => Piece::Plants,
        ROCKS_PIECE => Piece::Rocks,
        k => Piece::Plane(k),
    };
    Some((piece, side, ratio))
}

/// The head's length.
const HEAD_BYTES: usize = 9;

/// ★ A PLANE LEVEL'S SQUARES from its piece (its level, then its squares row by row); `None` where it is not one.
#[must_use]
pub fn plane_level(bytes: &[u8]) -> Option<(u8, Vec<[u8; PLANE_BYTES]>)> {
    let (Piece::Plane(k), side, _) = piece_of(bytes)? else {
        return None;
    };
    let side = (side as usize).checked_shr(u32::from(k))?;
    let mut at = Reader {
        bytes,
        at: HEAD_BYTES,
    };
    let mut squares = vec![[0u8; PLANE_BYTES]; side * side];
    for b in 0..PLANE_BYTES {
        let q = coder::decode(at.stream()?, side, side)?;
        for (w, v) in squares.iter_mut().zip(q) {
            w[b] = u8::try_from(v).ok()?;
        }
    }
    Some((k, squares))
}

/// ★ THE TREES AND THE SHRUBS from the plants' piece; `None` where it is not one.
#[must_use]
pub fn plants(bytes: &[u8]) -> Option<(Vec<Standing>, Vec<Standing>)> {
    let (Piece::Plants, side, ratio) = piece_of(bytes)? else {
        return None;
    };
    let mut at = Reader {
        bytes,
        at: HEAD_BYTES,
    };
    let rows = side as usize * ratio as usize;
    let mut lists = Vec::with_capacity(2);
    for rows in [rows, rows * 2] {
        let counts = coder::decode(at.stream()?, rows, 1)?;
        let total = counts
            .iter()
            .map(|&c| usize::try_from(c).ok())
            .sum::<Option<usize>>()?;
        let gaps = coder::decode(at.stream()?, total, 1)?;
        let layers = coder::decode(at.stream()?, total, 1)?;
        let mut list = Vec::with_capacity(total);
        let mut g = 0usize;
        for (y, &c) in counts.iter().enumerate() {
            let mut last = -1i64;
            for _ in 0..c {
                let here = last + 1 + i64::from(gaps[g]);
                list.push(Standing {
                    y: y as u32,
                    x: u32::try_from(here >> 2).ok()?,
                    k: (here & 3) as u8,
                    canopy: layers[g] != 0,
                });
                last = here;
                g += 1;
            }
        }
        lists.push(list);
    }
    let shrubs = lists.pop()?;
    let trees = lists.pop()?;
    Some((trees, shrubs))
}

/// ★ THE ROCKS' FIELD from its piece (B389); `None` where it is not one.
#[must_use]
pub fn rocks(bytes: &[u8]) -> Option<RockField> {
    let (Piece::Rocks, side, _) = piece_of(bytes)? else {
        return None;
    };
    let mut at = Reader {
        bytes,
        at: HEAD_BYTES,
    };
    let n = side as usize;
    let mut next = || coder::decode(at.stream()?, n, n);
    let (cover, kind, river, dc) = (next()?, next()?, next()?, next()?);
    let bytes = |q: Vec<i32>| {
        q.into_iter()
            .map(|v| u8::try_from(v).ok())
            .collect::<Option<Vec<u8>>>()
    };
    Some(RockField {
        side,
        cover: bytes(cover)?,
        kind: bytes(kind)?,
        river: bytes(river)?,
        dc_mm: dc
            .into_iter()
            .map(|v| u16::try_from(v).ok())
            .collect::<Option<Vec<u16>>>()?,
    })
}

/// ★ THE RECORD'S BYTES as the shard stores them: its pieces' count (u16 LE), then each piece behind its length.
#[must_use]
pub fn encode(r: &TileRecord) -> Option<Vec<u8>> {
    let list = pieces(r)?;
    let mut out = u16::try_from(list.len()).ok()?.to_le_bytes().to_vec();
    for p in &list {
        push(&mut out, p);
    }
    Some(out)
}

/// A stored record's pieces (each a slice of it); `None` where the bytes end early.
#[must_use]
pub fn stored_pieces(bytes: &[u8]) -> Option<Vec<&[u8]>> {
    let n = usize::from(u16::from_le_bytes([*bytes.first()?, *bytes.get(1)?]));
    let mut at = Reader { bytes, at: 2 };
    (0..n).map(|_| at.stream()).collect()
}

/// A stream behind its length.
fn push(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// A sorted list's count in each of `rows` rows and the gaps of `x·4 + k` within each row (from −1 at the row's start).
fn rows_of(list: &[Standing], rows: usize) -> (Vec<i32>, Vec<i32>) {
    let mut counts = vec![0i32; rows];
    let mut gaps = Vec::with_capacity(list.len());
    let mut last = (u32::MAX, -1i64);
    for s in list {
        if s.y != last.0 {
            last = (s.y, -1);
        }
        let at = i64::from(s.x) * 4 + i64::from(s.k);
        gaps.push((at - last.1 - 1) as i32);
        last.1 = at;
        if let Some(c) = counts.get_mut(s.y as usize) {
            *c += 1;
        }
    }
    (counts, gaps)
}

/// ★ A STORED RECORD WHOLE; `None` where its bytes are not a record of this version.
#[must_use]
pub fn decode(bytes: &[u8]) -> Option<TileRecord> {
    let list = stored_pieces(bytes)?;
    let (_, side, ratio) = piece_of(list.first()?)?;
    let (k, plane0) = plane_level(list.first()?)?;
    if k != 0 {
        return None;
    }
    let (trees, shrubs) = list.iter().find_map(|p| plants(p))?;
    let rocks = list.iter().find_map(|p| rocks(p));
    Some(TileRecord {
        side,
        ratio,
        plane0,
        trees,
        shrubs,
        rocks,
    })
}

/// A cursor over a record's bytes.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.at)?;
        self.at += 1;
        Some(b)
    }

    fn u32(&mut self) -> Option<u32> {
        let w = self.bytes.get(self.at..self.at + 4)?;
        self.at += 4;
        Some(u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    }

    fn stream(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()? as usize;
        let s = self.bytes.get(self.at..self.at + n)?;
        self.at += n;
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ A record's bytes read back whole: the plane, the trees with their layers, the shrubs — a row empty, a row full of
    /// candidates, a plant at a row's last cell.
    #[test]
    fn a_record_reads_back_as_it_was_written() {
        let side = 4u32;
        let plane0: Vec<[u8; PLANE_BYTES]> = (0..16u8)
            .map(|c| {
                let mut w = [0u8; PLANE_BYTES];
                for (k, b) in w.iter_mut().enumerate() {
                    *b = c.wrapping_mul(13).wrapping_add(k as u8 * 7);
                }
                w
            })
            .collect();
        let mut trees = vec![
            Standing {
                y: 0,
                x: 0,
                k: 0,
                canopy: true,
            },
            Standing {
                y: 0,
                x: 0,
                k: 3,
                canopy: false,
            },
            Standing {
                y: 0,
                x: 31,
                k: 3,
                canopy: true,
            },
            Standing {
                y: 7,
                x: 5,
                k: 1,
                canopy: false,
            },
        ];
        trees.extend((0..32).map(|x| Standing {
            y: 9,
            x,
            k: 2,
            canopy: x % 3 == 0,
        }));
        let shrubs = vec![Standing {
            y: 63,
            x: 63,
            k: 0,
            canopy: false,
        }];
        let field = RockField {
            side,
            cover: (0..16u8).map(|c| c.wrapping_mul(17)).collect(),
            kind: (0..16u8).map(|c| c % 5).collect(),
            river: (0..16u8)
                .map(|c| if c % 3 == 0 { c * 9 } else { 0 })
                .collect(),
            dc_mm: (0..16u16).map(|c| c * 1_000).collect(),
        };
        let r = TileRecord {
            side,
            ratio: 8,
            plane0,
            trees,
            shrubs,
            rocks: Some(field.clone()),
        };
        let bytes = encode(&r).expect("bytes");
        assert_eq!(decode(&bytes), Some(r.clone()));
        // A record without its rocks reads back without them.
        let bare = TileRecord {
            rocks: None,
            ..r.clone()
        };
        assert_eq!(decode(&encode(&bare).expect("bytes")), Some(bare));
        let mut wrong = bytes.clone();
        wrong[1] ^= 1;
        assert_eq!(decode(&wrong), None, "another version");
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None, "cut short");
        assert_eq!(decode(&[0]), None, "not a record");
        let list = pieces(&r).expect("pieces");
        assert_eq!(
            list.len(),
            5,
            "three plane levels, the plants and the rocks"
        );
        assert_eq!(piece_of(&list[1]).map(|p| p.0), Some(Piece::Plane(1)));
        assert_eq!(piece_of(&list[3]).map(|p| p.0), Some(Piece::Plants));
        assert_eq!(piece_of(&list[4]).map(|p| p.0), Some(Piece::Rocks));
        assert_eq!(rocks(&list[4]), Some(field));
        assert_eq!(rocks(&list[3]), None, "the plants are no rocks");
        assert_eq!(plane_level(&list[3]), None, "the plants are no plane level");
        assert_eq!(plants(&list[0]), None, "a plane level holds no plants");
        assert_eq!(
            plane_level(&list[2]).map(|(k, q)| (k, q.len())),
            Some((2, 1))
        );
        assert_eq!(
            piece_of(&[PLANTS_FORM, 9, 9, 9, 9]),
            None,
            "another version"
        );
        let plane = r.plane();
        assert_eq!(plane.levels.len(), 3, "4, 2 and 1 squares a side");
        assert_eq!(plane.levels[0], r.plane0);
        assert_eq!(plane.levels[2].len(), 1);
        assert_eq!((plane.finest(), plane.side()), (0, 4));
        // ★ A plane from a coarser level (step 6): the same folds above it, the finer levels empty, its side and finest held.
        let coarse = Plane::from_level(4, 1, plane.levels[1].clone());
        assert_eq!(coarse.levels[1..], plane.levels[1..]);
        assert!(coarse.levels[0].is_empty());
        assert_eq!((coarse.finest(), coarse.side()), (1, 4));
        assert_eq!(coarse.at(2, 0, 0), plane.at(2, 0, 0));
    }
}
