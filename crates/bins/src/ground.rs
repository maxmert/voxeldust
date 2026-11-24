//! ★ THE REALM'S GROUND, AS ITS SHARD HOLDS IT (ruling B81 Q6, built 2026-10-13): the [`vd_sim::stub::stand::Ground`] a
//! body's shard injects, so the realm stands its parked children on the ground every client draws there — the finished
//! 128 m tiles the shard holds (`fine_source`'s own book), and the coarser ground (the artifact's rows and their octaves)
//! where it holds none. The read is the one the client's chunks make (`vd_terrain::height::height_field_m` at rung 0),
//! so a hull stands on the surface the player sees under it.
//!
//! **Example.** Hull 15's berth over the home planet: at boot the shard holds no fine tile, so the hull is stood on the
//! 8 km ground; the realm keeps the patches under it ([`vd_sim::stub::stand::Ground::keep`], 2026-11-23), the shard reads
//! their tiles back from the store (or solves them) with or without a viewer, the tiles join the book, their patches
//! change, and the hull follows the fine ground over half a second.

use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_seed::bend::{face_coords, face_of, unbend};
use vd_seed::ladder::index_of;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{Artifact, ZField};
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineField;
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

impl vd_sim::stub::stand::Ground for ShardGround {
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let d = dir.to_array();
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

    fn patches(&self, dir: DVec3) -> Vec<u64> {
        let Some(fine) = &self.fine else {
            return Vec::new();
        };
        let (face, i, j) = self.cell0(dir.to_array());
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
