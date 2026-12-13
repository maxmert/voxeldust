//! ★ THE REALM'S GROUND, AS ITS SHARD HOLDS IT (ruling B81 Q6, built 2026-10-13): the [`vd_sim::stub::stand::Ground`] a
//! body's shard injects, so the realm stands its parked children on the ground every client draws there — the finished
//! 128 m tiles the shard holds (`fine_source`'s own book), and the coarser ground (the artifact's rows and their octaves)
//! where it holds none. The read is the one the client's chunks make (`vd_terrain::height::height_field_m` at rung 0),
//! so a hull stands on the surface the player sees under it.
//!
//! ★ THE FINAL GROUND (ruling PH22, 2026-12-13; amends B81 Q6's first stand): the ground states where its answer is final
//! ([`vd_sim::stub::stand::Ground::final_at`]) — the 16 m tile answers there, or the body has no fine level. Where only the
//! 128 m tile or the rows answer, a parked child and a walker born at login wait. MEASURED (the step 1 plan's §3.26): the
//! rows with their octaves stood ~420 m over the node's row at the first window session's stand, and a body stood on them
//! moved 301 m at the median when the fine ground came.
//!
//! **Example.** Hull 15's berth over the home planet: at boot the shard holds no fine tile, so the hull waits at its
//! berth; the realm keeps the patches under it ([`vd_sim::stub::stand::Ground::keep`], 2026-11-23), the shard reads their
//! tiles back from the store (or solves them) with or without a viewer, the tiles join the book, their patches change,
//! and when the 16 m tile is held the hull stands on it (or falls onto it) once.

use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_seed::bend::{face_coords, face_of, unbend};
use vd_seed::ladder::index_of;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{Artifact, ZField};
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::{FineField, FineZ};
use vd_terrain::height::height_field_m;

use crate::fine_source::GroundBook;

/// ★ ONE BODY'S GROUND: its artifact, and the fine provider's book where the 128 m level applies.
pub struct ShardGround {
    body: BodyDefinition,
    artifact: Arc<Artifact>,
    fine: Option<GroundBook>,
}

impl ShardGround {
    /// The ground of `body` over its `artifact`, with the fine provider's book where the level applies (`None` on a dry
    /// body: its artifact's ground alone).
    #[must_use]
    pub fn new(
        body: BodyDefinition,
        artifact: Arc<Artifact>,
        fine: Option<GroundBook>,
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
    /// ★ ONE CELL'S GROUND (today's read before the cure's part A): the height of the rung-0 cell `d` falls in — the
    /// finest ground held there, one height a cell.
    fn cell_m(&self, d: [f64; 3]) -> Option<f64> {
        if let Some(fine) = &self.fine {
            // ★ THE FINEST GROUND HELD (ruling B95): the 16 m tiles where held, else the 128 m tiles; a missing tile
            // answers nothing, and the next coarser ground stands.
            for finer in [Some(fine.finer()), None] {
                let field = FineField {
                    inner: Arc::clone(&self.artifact) as Arc<dyn ZField + Send + Sync>,
                    book: fine.book(),
                    finer,
                };
                if let Some(r) = height_field_m(&self.body, &field, d, 0) {
                    return Some(r);
                }
            }
        }
        height_field_m(&self.body, &*self.artifact, d, 0)
    }

    /// The patches one cell's read depends on: the tiles of both fine levels over the cell's chunk.
    fn cell_patches(&self, fine: &GroundBook, d: [f64; 3]) -> Vec<u64> {
        let (face, i, j) = self.cell0(d);
        let edge = CHUNK_EDGE as i32;
        let (x, y) = (i.div_euclid(edge), j.div_euclid(edge));
        [fine.book(), fine.finer()]
            .iter()
            .flat_map(|book| {
                let level = book.level();
                book.tiles_of_chunk(face, 0, x, y)
                    .into_iter()
                    .map(move |key| patch_id((level, key)))
            })
            .collect()
    }
}

impl vd_sim::stub::stand::Ground for ShardGround {
    /// ★ THE FLOOR BETWEEN THE CELLS (the physics track's cure of S1.6's downhill defect, part A; the step 1 plan's
    /// §3.25): the Catmull–Rom curve over the 4 × 4 cells round `dir` (`vd_seed::bend::between_cells`), each cell its own
    /// finest ground ([`Self::cell_m`]) — never one height a cell, a staircase.
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let n0 = self.body.ladder().cells_per_edge(0);
        vd_seed::bend::between_cells(dir.to_array(), n0, &mut |d| self.cell_m(d))
    }

    /// The patches of the sixteen cells the read takes, each once.
    fn patches(&self, dir: DVec3) -> Vec<u64> {
        let Some(fine) = &self.fine else {
            return Vec::new();
        };
        let n0 = self.body.ladder().cells_per_edge(0);
        vd_seed::bend::cell_stencil(dir.to_array(), n0)
            .dirs
            .iter()
            .flat_map(|d| self.cell_patches(fine, *d))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// ★ THE GROUND'S GRIP (ruling B144 item 2, as the cure amends it): the ground states its grip at a place — Byerlee's
    /// rock law on every ground until the grip by the ground's kind (the step 1 plan's §3.25 question 1a).
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }

    /// ★ THE FINAL GROUND (ruling PH22): every one of the sixteen cells the read takes answered by the 16 m tile; a body
    /// with no fine level is final wherever its rows answer.
    fn final_at(&self, dir: DVec3) -> bool {
        let Some(fine) = &self.fine else {
            return true;
        };
        let finer = fine.finer();
        let n0 = self.body.ladder().cells_per_edge(0);
        vd_seed::bend::cell_stencil(dir.to_array(), n0)
            .dirs
            .iter()
            .all(|d| {
                let (face, i, j) = self.cell0(*d);
                matches!(finer.z(face, 0, 0, i, j), FineZ::Held(_))
            })
    }

    fn changed(&self) -> Vec<u64> {
        self.fine
            .as_ref()
            .map(|fine| fine.take_changed().into_iter().map(patch_id).collect())
            .unwrap_or_default()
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
