//! ★ THE REALM'S GROUND, AS ITS SHARD HOLDS IT (ruling B81 Q6, built 2026-10-13): the [`vd_sim::stub::stand::Ground`] a
//! body's shard injects, so the realm stands its parked children on the ground every client draws there — the finished
//! tiles that the shard holds for its bodies ([`crate::body_ground`]), and the coarser ground (the artifact's rows and
//! their octaves) where it holds none. The read is the one the client's chunks make
//! (`vd_terrain::height::height_field_m` at rung 0), so a hull stands on the surface the player sees under it.
//!
//! ★ THE FINAL GROUND (ruling PH22, 2026-12-13; amends B81 Q6's first stand): the ground states where its answer is
//! final ([`vd_sim::stub::stand::Ground::final_at`]) — the 16 m tile answers there, or the body has no fine level.
//! Where only the 128 m tile or the rows answer, a parked child and a walker born at login wait. MEASURED (the step 1
//! plan's §3.26): the rows with their octaves stood ~420 m over the node's row at the first window session's stand, and
//! a body stood on them moved 301 m at the median when the fine ground came. ★ Where a finer tile can never be made,
//! the coarser ground is the final one (F8-15d; such a hull waited for ever before).
//!
//! **Example.** Hull 15's berth over the home planet: at boot the shard holds no fine tile, so the hull waits at its
//! berth; the realm keeps the patches under it ([`vd_sim::stub::stand::Ground::keep`], 2026-11-23), the shard reads their
//! tiles back from the store (or solves them) with or without a viewer, the tiles join the book, their patches change,
//! and when the 16 m tile is held the hull stands on it (or falls onto it) once.
//!
//! ★ THE WORD OF A PATCH (F8-15d): each patch says which ground stands there, a digest of its tile's record, so a crate
//! that rests knows whether the tile that came back is the one it rests on ([`vd_sim::stub::stand::Patch`]).

use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_seed::bend::{face_coords, face_of, unbend};
use vd_seed::ladder::index_of;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{Artifact, ZField};
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::read::{FineField, FineZ};
use vd_terrain::height::height_field_m;

use crate::body_ground::{BodyGround, Held};
use vd_sim::stub::stand::Patch;

/// ★ ONE BODY'S GROUND: its artifact, and the tiles that its shard holds for the realm's bodies where the fine levels
/// apply.
pub struct ShardGround {
    body: BodyDefinition,
    artifact: Arc<Artifact>,
    fine: Option<Arc<BodyGround>>,
}

impl ShardGround {
    /// The ground of `body` over its `artifact`, with its bodies' tiles where the fine levels apply (`None` on a dry
    /// body: its artifact's ground alone).
    #[must_use]
    pub fn new(
        body: BodyDefinition,
        artifact: Arc<Artifact>,
        fine: Option<Arc<BodyGround>>,
    ) -> ShardGround {
        ShardGround {
            body,
            artifact,
            fine,
        }
    }

    /// The rung-0 cell under a direction: its face and its indices along the face's two axes.
    fn cell0(&self, dir: [f64; 3]) -> (vd_seed::bend::Face, i32, i32) {
        let face = face_of(dir);
        let (t, s) = face_coords(face, dir);
        let n0 = self.body.ladder().cells_per_edge(0);
        (face, index_of(unbend(t), n0), index_of(unbend(s), n0))
    }
}

/// A tile of a level as an opaque patch id: its level, its face, then its two indices.
fn patch_id((level, key): (FineLevel, TileKey)) -> u64 {
    (u64::from(level.id()) << 61)
        | (u64::from(key.face.index()) << 58)
        | ((u64::from(key.tx as u32) & 0x1FFF_FFFF) << 29)
        | (u64::from(key.ty as u32) & 0x1FFF_FFFF)
}

/// The tile a patch id names ([`patch_id`] read back); `None` for an id no level or face holds.
fn key_of(id: u64) -> Option<(FineLevel, TileKey)> {
    Some((
        FineLevel::from_id((id >> 61) as u8)?,
        TileKey {
            face: vd_seed::bend::Face::from_index(((id >> 58) & 0x7) as u8)?,
            tx: ((id >> 29) & 0x1FFF_FFFF) as i32,
            ty: (id & 0x1FFF_FFFF) as i32,
        },
    ))
}

impl ShardGround {
    /// ★ THE FINEST GROUND HELD (ruling B95), as two fields: the 16 m tiles over the 128 m ones, and the 128 m ones
    /// alone. A missing tile answers nothing, and the next coarser ground stands. No field for a body with no fine
    /// level.
    fn fine_fields(&self, held: Option<&Held>) -> Vec<FineField> {
        let books = held.into_iter().map(|held| held.books.clone());
        let fields = books.flat_map(|[base, finer]| {
            [Some(finer), None].map(|finer| FineField {
                inner: Arc::clone(&self.artifact) as Arc<dyn ZField + Send + Sync>,
                book: Arc::clone(&base),
                finer,
            })
        });
        fields.collect()
    }

    /// ★ ONE CELL'S GROUND (today's read before the cure's part A): the height of the rung-0 cell `d` falls in — the
    /// finest ground held there, one height a cell.
    fn cell_m(&self, fields: &[FineField], d: [f64; 3]) -> Option<f64> {
        let mut fine = fields
            .iter()
            .filter_map(|field| height_field_m(&self.body, field, d, 0));
        fine.next()
            .or_else(|| height_field_m(&self.body, &*self.artifact, d, 0))
    }

    /// Whether the 16 m tiles answer for the rung-0 cell that `d` falls in.
    fn is_finest(&self, finer: &FineBook, d: [f64; 3]) -> bool {
        let (face, i, j) = self.cell0(d);
        matches!(finer.z(face, 0, 0, i, j), FineZ::Held(_))
    }

    /// ★ WHETHER THE GROUND THAT ANSWERS IN THE CELL OF `d` IS THE FINAL ONE (ruling PH22): no finer tile can come
    /// there.
    fn is_final(&self, held: &Held, d: [f64; 3]) -> bool {
        let (face, i, j) = self.cell0(d);
        let [base, finer] = &held.books;
        for book in [finer, base] {
            match book.z(face, 0, 0, i, j) {
                FineZ::Held(_) => return true,
                FineZ::Missing(tile) if held.never.contains(&(book.level(), tile)) => {}
                FineZ::Missing(_) | FineZ::Outside => return false,
            }
        }
        true
    }

    /// ★ WHETHER A FINER GROUND THAN THE ONE THAT ANSWERS IN THE CELL OF `d` IS ON ITS WAY (rule W): the first tile
    /// that the 16 m level lacks there, or, where that one must be made, the first one that the 128 m level lacks.
    fn cell_comes(&self, held: &Held, d: [f64; 3]) -> bool {
        let (face, i, j) = self.cell0(d);
        let [base, finer] = &held.books;
        for book in [finer, base] {
            match book.z(face, 0, 0, i, j) {
                FineZ::Held(_) => return false,
                FineZ::Missing(tile) if held.coming.contains(&(book.level(), tile)) => return true,
                FineZ::Missing(_) | FineZ::Outside => {}
            }
        }
        false
    }

    /// ★ THE TILES THAT ONE CELL'S READ DEPENDS ON, over the cell's chunk: where the 16 m tiles answer, those alone —
    /// the 128 m ground under them can come and go, and nothing changes there (F8-15d) — else the tiles of both levels.
    fn cell_tiles(&self, books: &[Arc<FineBook>; 2], d: [f64; 3]) -> Vec<(FineLevel, TileKey)> {
        let (face, i, j) = self.cell0(d);
        let edge = CHUNK_EDGE as i32;
        let (x, y) = (i.div_euclid(edge), j.div_euclid(edge));
        let read = if self.is_finest(&books[1], d) {
            &books[1..]
        } else {
            &books[..]
        };
        let tiles = read.iter().flat_map(|book| {
            let level = book.level();
            let tiles = book.tiles_of_chunk(face, 0, x, y).into_iter();
            tiles.map(move |key| (level, key))
        });
        tiles.collect()
    }
}

impl vd_sim::stub::stand::Ground for ShardGround {
    /// ★ THE FLOOR BETWEEN THE CELLS (the physics track's cure of S1.6's downhill defect, part A; the step 1 plan's
    /// §3.25): the Catmull–Rom curve over the 4 × 4 cells round `dir` (`vd_seed::bend::between_cells`), each cell its own
    /// finest ground ([`Self::cell_m`]) — never one height a cell, a staircase.
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        self.read(dir, f64::INFINITY).0
    }

    /// ★ THE FLOOR, AND WHETHER A FINER ONE IS ON ITS WAY (rule W): one of the sixteen cells that the read takes has a
    /// finer tile that the shard reads back from its store now. What stands and what comes are read at one instant.
    fn read(&self, dir: DVec3, low_m: f64) -> (Option<f64>, bool) {
        let n0 = self.body.ladder().cells_per_edge(0);
        let held = self.fine.as_ref().map(|fine| (fine.now(), fine.top_m()));
        let fields = self.fine_fields(held.as_ref().map(|(held, _)| held));
        let radius =
            vd_seed::bend::between_cells(dir.to_array(), n0, &mut |d| self.cell_m(&fields, d));
        let comes = held.is_some_and(|(held, top_m)| {
            (low_m <= top_m) && !held.coming.is_empty() && {
                let cells = vd_seed::bend::cell_stencil(dir.to_array(), n0).dirs;
                cells.iter().any(|d| self.cell_comes(&held, *d))
            }
        });
        (radius, comes)
    }

    /// The patches of the sixteen cells the read takes, each once, with the word of the ground that is held there.
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        let Some(fine) = &self.fine else {
            return Vec::new();
        };
        let n0 = self.body.ladder().cells_per_edge(0);
        let books = fine.now().books;
        let cells = vd_seed::bend::cell_stencil(dir.to_array(), n0).dirs;
        let tiles = cells.iter().flat_map(|d| self.cell_tiles(&books, *d));
        let tiles: std::collections::BTreeSet<_> = tiles.collect();
        let patches = tiles.into_iter().map(|key| Patch {
            id: patch_id(key),
            word: fine.word(key).unwrap_or(0),
        });
        patches.collect()
    }

    /// ★ A FLOOR IS READ HERE: the tiles round the place are held from now on ([`BodyGround::tread`]).
    fn tread(&self, at: DVec3, own_m: f64) {
        if let Some(fine) = &self.fine {
            fine.tread(at.to_array(), own_m);
        }
    }

    /// ★ THE GROUND'S GRIP (ruling B144 item 2, as the cure amends it): the ground states its grip at a place — Byerlee's
    /// rock law on every ground until the grip by the ground's kind (the step 1 plan's §3.25 question 1a).
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }

    /// ★ THE FINAL GROUND (ruling PH22): every one of the sixteen cells the read takes answered by the 16 m tile, or by
    /// the coarser ground where the finer one can never be made ([`Self::is_final`]); a body with no fine level is
    /// final wherever its rows answer.
    fn final_at(&self, dir: DVec3) -> bool {
        let Some(fine) = &self.fine else {
            return true;
        };
        let held = fine.now();
        let n0 = self.body.ladder().cells_per_edge(0);
        let cells = vd_seed::bend::cell_stencil(dir.to_array(), n0).dirs;
        cells.iter().all(|d| self.is_final(&held, *d))
    }

    fn changed(&self) -> Vec<Patch> {
        let changed = self.fine.iter().flat_map(|fine| fine.take_changed());
        let patches = changed.map(|(key, word)| Patch {
            id: patch_id(key),
            word,
        });
        patches.collect()
    }

    fn keep(&self, patches: &[u64]) {
        if let Some(fine) = &self.fine {
            fine.keep(patches.iter().filter_map(|&id| key_of(id)).collect());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_seed::bend::Face;

    /// A patch id reads back as its tile, at both levels, on every face, at the indices' far ends.
    #[test]
    fn a_patch_id_reads_back_as_its_tile() {
        for level in FineLevel::ALL {
            for face in 0..6 {
                for (tx, ty) in [(0, 0), (3, 917), (0x1FFF_FFFF, 12)] {
                    let key = TileKey {
                        face: Face::from_index(face).expect("a face"),
                        tx,
                        ty,
                    };
                    assert_eq!(key_of(patch_id((level, key))), Some((level, key)));
                }
            }
        }
        assert_eq!(key_of(0), None, "no level holds id 0");
    }
}
