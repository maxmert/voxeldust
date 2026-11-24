//! ★ THE ROCK RECORD DRAWN (the world move's S4a; `docs/investigation/2026-11-18/s4_drawing_build.md`; rulings B232, B259,
//! B262): each drawn piece's STRUCTURE MAP — at every material texel, the four contacts of the world's rock record nearest
//! the ground the piece draws there and the five rocks between and beyond them (`vd_terrain::structure::Contacts::bands`, the
//! generator's own outcrop rule: SL10, the shard's 16 m solve reads the same contacts) — so the shader shows at each pixel the
//! rock its own height stands in, a contact crossing a wall as a line at its own height. A world stored without the record
//! has no map, and the material words draw it as before (B247: each node's bare rock).
//!
//! The record's tiles are decoded once per world and kept by pointer in the [`RecordBook`] (a bounded number of tiles: the
//! oldest read leaves first).
//!
//! **Example.** A piece on a valley side at 600 m: a texel's ground cuts a sandstone-rich river formation between 560 and
//! 640 m over a shale formation; the map holds the contacts at 520, 560, 640 and 700 m and the five rocks between them, and a
//! pixel at 552 m on the same texel draws the shale band.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use vd_core::pose::RealmId;
use vd_recipe::Gi;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{ZField, node_and_fraction, sample_z};
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::fine::read::FineZ;
use vd_terrain::structure::{
    BANDS_NONE_OVER, BANDS_NONE_UNDER, BlockContacts, NodesField, OutcropLaws, TileRecord,
};
use vd_terrain::units::{LENGTH_BITS, STEPS_PER_M};

use crate::artifact_book::ArtifactCache;
use crate::substance::{MATERIAL_STEP, MATERIAL_TEXELS};

/// The tiles the book keeps decoded at most (each up to a few MB in a deep basin; a few hundred around the eye's pieces).
pub const RECORD_TILES_KEPT: usize = 256;

/// ★ THE DECODED RECORD'S TILES, per realm's world (its digest), shared by the builders.
#[derive(Debug, Default)]
pub struct RecordBook {
    store: Mutex<RecordStore>,
}

/// A kept record's tile: the realm, its world's digest, and the tile's face and place.
type RecordKey = (RealmId, [u64; 2], u8, u32, u32);

#[derive(Debug, Default)]
struct RecordStore {
    tick: u64,
    tiles: BTreeMap<RecordKey, (Arc<TileRecord>, u64)>,
}

impl RecordBook {
    /// A tile's record of `realm`'s world `digest`: kept, or decoded from `artifact` and kept; `None` where the tile is not
    /// held or its world has no record.
    pub fn tile(
        &self,
        realm: RealmId,
        artifact: &ArtifactCache,
        (face, tx, ty): (u8, u32, u32),
    ) -> Option<Arc<TileRecord>> {
        let key = (realm, artifact.head.digest, face, tx, ty);
        {
            let mut store = self.lock();
            store.tick += 1;
            let tick = store.tick;
            if let Some((record, used)) = store.tiles.get_mut(&key) {
                *used = tick;
                return Some(record.clone());
            }
        }
        let record = Arc::new(artifact.tiles().record(face, tx, ty)?);
        let mut store = self.lock();
        store.tick += 1;
        let tick = store.tick;
        store.tiles.insert(key, (record.clone(), tick));
        while store.tiles.len() > RECORD_TILES_KEPT {
            let oldest = store
                .tiles
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| *k);
            match oldest {
                Some(k) => {
                    store.tiles.remove(&k);
                }
                None => break,
            }
        }
        Some(record)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RecordStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// ★ A PIECE'S STRUCTURE MAP: per material texel (rows of `MATERIAL_TEXELS`), the four contacts in metres over the ladder
/// radius (ascending; ±[`CONTACT_NONE_M`] past the column's last), and the five bands' rocks packed four words a texel
/// ([`pack_bands`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StructureMap {
    pub h: Vec<[f32; 4]>,
    pub k: Vec<[u32; 4]>,
}

/// A contact the column does not hold, metres: under (negative) or over (positive) every drawn height.
pub const CONTACT_NONE_M: f32 = 1.0e9;
/// The written mark in a texel's fourth word.
pub const BANDS_WRITTEN: u32 = 1 << 31;

/// ★ THE BANDS' ROCKS PACKED for the shader: sixteen bits a band — its coarse member's kind (five bits), its fine member's
/// (five), and the coarse share in sixty-fourths (six) — bands 0–1 in the first word, 2–3 in the second, 4 in the third's low
/// half; the fourth word the written mark (bit 31) and the AGES of the three bracketed bands 1–3, nine bits each from bit 0
/// (S4c: the units' key; a band past both stored contacts has no time coordinate and draws its heavier member).
#[must_use]
pub fn pack_bands(
    rocks: &[(
        vd_terrain::substance::Material,
        vd_terrain::substance::Material,
        u8,
    ); 5],
    ages: &[u16; 5],
) -> [u32; 4] {
    let band = |k: usize| {
        let (a, b, s) = rocks[k];
        let share = (u32::from(s) * 63 + 127) / 255;
        (a as u32 & 31) | ((b as u32 & 31) << 5) | (share << 10)
    };
    [
        band(0) | (band(1) << 16),
        band(2) | (band(3) << 16),
        band(4),
        BANDS_WRITTEN
            | (1..4).fold(0, |w, k| {
                w | (u32::from(ages[k].min(UNIT_AGE_MAX)) << (UNIT_AGE_BITS * (k as u32 - 1)))
            }),
    ]
}

/// The bits of a band's age in the fourth word, and the largest age they hold (a later pass reads as this one).
pub const UNIT_AGE_BITS: u32 = 9;
pub const UNIT_AGE_MAX: u16 = (1 << UNIT_AGE_BITS) - 1;

/// A bracketed band's age back from [`pack_bands`]' words (band 1–3).
#[must_use]
pub fn unpack_age(words: [u32; 4], band: usize) -> u16 {
    ((words[3] >> (UNIT_AGE_BITS * (band as u32 - 1))) & u32::from(UNIT_AGE_MAX)) as u16
}

/// The band's rocks back from [`pack_bands`]' words (the shader's own read): coarse kind, fine kind, coarse share in [0, 1].
#[must_use]
pub fn unpack_band(words: [u32; 4], band: usize) -> (u32, u32, f32) {
    let w = words[band / 2] >> (16 * (band % 2));
    (w & 31, (w >> 5) & 31, ((w >> 10) & 63) as f32 / 63.0)
}

/// The band a height `h_m` (metres over the ladder radius) stands in against a texel's contacts: the count of contacts
/// under it (a height on a contact reads the band under it).
#[must_use]
pub fn band_at(contacts: [f32; 4], h_m: f32) -> usize {
    contacts.iter().filter(|&&c| c < h_m).count()
}

/// Metres over the ladder radius of the rows' height words.
fn metres(w: Gi) -> f32 {
    if w == BANDS_NONE_UNDER {
        return -CONTACT_NONE_M;
    }
    if w == BANDS_NONE_OVER {
        return CONTACT_NONE_M;
    }
    (w.raw() as f64 / (STEPS_PER_M << LENGTH_BITS) as f64) as f32
}

/// ★ THE STRUCTURE MAP OF A PIECE'S FOOTPRINT `(face, rung, x, y)`, its texels' ground read on the piece's own `field` (the
/// fine level's where it serves, the rows' read otherwise); `None` where the realm's world holds no record, the lattice is
/// unknown, or a texel's block is not held.
#[must_use]
pub fn structure_map(
    body: &BodyDefinition,
    artifact: &ArtifactCache,
    (realm, records): (RealmId, &RecordBook),
    field: &dyn ZField,
    (face, rung, x, y): (Face, u8, i32, i32),
) -> Option<StructureMap> {
    let lattice = body.macro_lattice()?;
    let edge = CHUNK_EDGE as f64;
    // Each texel's cell at the piece's rung: the texel's centre column `MATERIAL_STEP·(t − ½) − ½`, rounded.
    let cell = |c: i32, t: usize| -> i32 {
        (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5) - 0.5).round() as i32
    };
    let cells: Vec<(i32, i32)> = (0..MATERIAL_TEXELS)
        .flat_map(|ty| (0..MATERIAL_TEXELS).map(move |tx| (tx, ty)))
        .map(|(tx, ty)| (cell(x, tx), cell(y, ty)))
        .collect();
    let mut nodes = BTreeSet::new();
    for &(i, j) in &cells {
        let (ni, _) = node_and_fraction(&lattice, rung, i);
        let (nj, _) = node_and_fraction(&lattice, rung, j);
        nodes.insert(vd_terrain::artifact::node_at(&lattice, face, ni, nj));
    }
    // A world with no record: the first tile tells (every tile of a world holds one, or none does).
    let first = *nodes.iter().next()?;
    let (f0, i0, j0) = lattice.split(first);
    let t = vd_terrain::artifact::TILE_EDGE;
    records.tile(realm, artifact, (f0.index(), i0 as u32 / t, j0 as u32 / t))?;
    let field_rec = NodesField::gather(&lattice, &nodes, &|f, tx, ty| {
        records.tile(realm, artifact, (f, tx, ty))
    })?;
    let laws = OutcropLaws::of(body);
    let pyramid =
        vd_terrain::artifact::PyramidField::level_for(&lattice, artifact.head.levels, rung) > 0;
    let mut blocks: BTreeMap<(i64, i64), Option<BlockContacts<'_>>> = BTreeMap::new();
    let mut map = StructureMap {
        h: Vec::with_capacity(cells.len()),
        k: Vec::with_capacity(cells.len()),
    };
    for &(i, j) in &cells {
        let (ni, ta) = node_and_fraction(&lattice, rung, i);
        let (nj, tb) = node_and_fraction(&lattice, rung, j);
        let block = blocks
            .entry((ni, nj))
            .or_insert_with(|| BlockContacts::of(&lattice, &field_rec, face, ni, nj))
            .as_ref()?;
        let contacts = block.at(&laws, ta, tb)?;
        let ground = match field.fine_z(face, rung, rung, i, j) {
            FineZ::Held(z) => z,
            // ★ NO BANDS ON THE PYRAMID'S GROUND (the world move's S5b, measured): a coarse piece's ground where no fine tile
            // stands is a level of the pyramid (16 km nodes and coarser), hundreds of metres off the rows' ground on the
            // slopes, and bands bracketing it name rock from deep under the true surface (at newland2, rung 10: 99.5 % of a
            // texel's footprint wrong). Such a texel is left unwritten: the shader draws its nodes' rock, each the outcrop
            // over its own ground (`substance::material_map_at`), the far shares' own fold.
            FineZ::Missing(_) | FineZ::Outside if pyramid => {
                map.h.push([-CONTACT_NONE_M; 4]);
                map.k.push([0; 4]);
                continue;
            }
            FineZ::Missing(_) | FineZ::Outside => sample_z(&lattice, field, face, rung, i, j)?,
        };
        let bands = contacts.bands(ground);
        map.h.push(bands.contacts.map(metres));
        map.k.push(pack_bands(&bands.rocks, &bands.ages));
    }
    Some(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_terrain::substance::Material;

    #[test]
    fn the_bands_pack_and_unpack() {
        let rocks = [
            (Material::Granite, Material::Granite, 255),
            (Material::Sandstone, Material::Shale, 128),
            (Material::Salt, Material::Shale, 255),
            (Material::Sandstone, Material::Shale, 0),
            (Material::Gravel, Material::Gravel, 255),
        ];
        let ages = [0, 17, 300, 511, 9];
        let w = pack_bands(&rocks, &ages);
        assert_eq!(w[3] & BANDS_WRITTEN, BANDS_WRITTEN);
        for (k, &age) in ages.iter().enumerate().take(4).skip(1) {
            assert_eq!(unpack_age(w, k), age);
        }
        for (k, &(a, b, s)) in rocks.iter().enumerate() {
            let (ua, ub, us) = unpack_band(w, k);
            assert_eq!((ua, ub), (a as u32, b as u32));
            assert!(
                (us - f32::from(s) / 255.0).abs() <= 0.5 / 63.0 + 1e-6,
                "{us} against {s}"
            );
        }
    }

    #[test]
    fn a_height_reads_the_band_its_contacts_bracket() {
        let c = [-CONTACT_NONE_M, 520.0, 560.0, 640.0];
        assert_eq!(band_at(c, 100.0), 1);
        assert_eq!(band_at(c, 520.0), 1);
        assert_eq!(band_at(c, 552.0), 2);
        assert_eq!(band_at(c, 600.0), 3);
        assert_eq!(band_at(c, 9_000.0), 4);
    }
}
