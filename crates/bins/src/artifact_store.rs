//! ★ THE ARTIFACT IN THE SHARD'S STORE (the landform arc, slice 8c stage C4; the owner's ruling
//! of 2026-09-19: the solve runs once on the server and the artifact is saved in the shard's db).
//!
//! The composition root is the one place that links both the generator (which knows what an
//! artifact is) and the store's row families (which the sim frames as bytes), so the bridge lives
//! here: an [`Artifact`] becomes one HEAD row, one row per TILE, one PYRAMID INDEX row, one row
//! per PYRAMID PART and one row per COAST PART through the [`Store`] seam, and comes back the same
//! way — REFUSED by name when the head names another world tag, another version or another
//! lattice, or when a tile, a pyramid part or a coast part is missing: a store that holds half a
//! planet is not a planet.
//!
//! The pyramid is cut into parts of [`PYRAMID_PART_WORDS`] heights, the wire's own cut, because a
//! store row is one TLV field and a field caps at one mebibyte: the home planet's pyramid is 5.9 MB
//! (MEASURED in the far-view ship's first flight, 2026-09-20, when the one-row pyramid of artifact
//! version 2 panicked every big planet's shard as its solve landed).
//!
//! **Example.** The home planet's shard boots on a fresh pod. It opens its store, reads the head,
//! checks the world tag it was solved under against its own, reads 2 166 tiles and the pyramid's
//! 181 parts, and states its surface within the boot — no solve.

use std::collections::BTreeSet;
use vd_terrain::sea_wind::{SeaWind, SeasonRows};

use vd_sim::io::Store;
use vd_sim::stub::built_store::{
    ArtifactCoastPart, ArtifactHead, ArtifactPyramidIndex, ArtifactPyramidPart, ArtifactRecordPart,
    ArtifactTile, COAST_PART_BYTES, PYRAMID_PART_WORDS, RECORD_PART_BYTES, TILE_ROW_BYTES_CAP,
    artifact_coast_part_key, artifact_coast_part_prefix, artifact_head_key, artifact_lakes_key,
    artifact_pyramid_key, artifact_pyramid_part_key, artifact_pyramid_part_prefix,
    artifact_record_part_key, artifact_record_part_prefix, artifact_tile_key, artifact_tile_prefix,
    decode_artifact_coast_part, decode_artifact_head, decode_artifact_pyramid_index,
    decode_artifact_pyramid_part, decode_artifact_record_part, decode_artifact_tile,
    encode_artifact_coast_part, encode_artifact_head, encode_artifact_pyramid_index,
    encode_artifact_pyramid_part, encode_artifact_record_part, encode_artifact_tile,
};
use vd_terrain::artifact::{
    Artifact, Row, Tile, TileCache, coast_bytes, decode_lake_records, encode_lake_records,
    tile_width,
};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::solve::SolveWords;

/// ★ THE WORDS A WORLD WAS SOLVED FROM (ruling B141): one fold over EVERY solve word in its declared order (the
/// destructure makes a word added to the solve a compile error here until it is folded too).
///
/// **Example.** The home planet's words fold to one number written beside its artifact; told the same charter, its next
/// boot reads the store; told another tilt, it solves again.
#[must_use]
pub fn words_digest(words: &SolveWords) -> u64 {
    let SolveWords {
        water_km3,
        elastic_thickness_m,
        insolation_q12,
        t_eq_mk,
        t_surface_mk,
        bond_albedo_q12,
        mu_q8,
        scale_height_m,
        p_surf_pa,
        tau_ir_q12,
        day_s,
        obliquity_cos_q1024,
        ecc_q16,
        year_s,
        flags,
        age_yr,
    } = *words;
    let mut bytes = Vec::with_capacity(128);
    bytes.extend_from_slice(&water_km3.to_le_bytes());
    bytes.extend_from_slice(&elastic_thickness_m.to_le_bytes());
    bytes.extend_from_slice(&insolation_q12.to_le_bytes());
    bytes.extend_from_slice(&t_eq_mk.to_le_bytes());
    for word in [
        t_surface_mk,
        mu_q8,
        scale_height_m,
        p_surf_pa,
        tau_ir_q12,
        day_s,
    ] {
        // Present or absent, never confused with a zero.
        bytes.extend_from_slice(&word.map_or([0u8; 5], |w| {
            let [a, b, c, d] = w.to_le_bytes();
            [1, a, b, c, d]
        }));
    }
    bytes.extend_from_slice(&bond_albedo_q12.to_le_bytes());
    bytes.extend_from_slice(&obliquity_cos_q1024.map_or([0u8; 5], |w| {
        let [a, b, c, d] = w.to_le_bytes();
        [1, a, b, c, d]
    }));
    bytes.extend_from_slice(&ecc_q16.to_le_bytes());
    bytes.extend_from_slice(&year_s.to_le_bytes());
    bytes.extend_from_slice(&flags.to_le_bytes());
    bytes.extend_from_slice(&age_yr.to_le_bytes());
    vd_sim::stub::relay::statement_digest(&bytes)
}

/// ★ The words' digest written beside the artifact (ruling B141; staged — written before [`write_artifact`], whose one
/// commit carries it, so a store never holds a world without the words it was solved from).
pub fn write_words(store: &mut dyn Store, digest: u64) {
    store.put(
        &vd_sim::stub::built_store::artifact_words_key(),
        &digest.to_le_bytes().to_vec().into(),
    );
}

/// The words' digest the store holds beside its artifact; `None` for a world stored before the record existed (or a row
/// that is not one word).
#[must_use]
pub fn read_words(store: &dyn Store) -> Option<u64> {
    let bytes = store.get(&vd_sim::stub::built_store::artifact_words_key())?;
    let word: [u8; 8] = bytes.as_ref().try_into().ok()?;
    Some(u64::from_le_bytes(word))
}

/// ★ EACH SEASON'S AIR BY LATITUDE BESIDE THE WORLD (ruling B147): written (staged; the caller commits) under the
/// artifact's digest — server-private, the storms' season.
pub fn write_season_rows(store: &mut dyn Store, digest: [u64; 2], rows: &SeasonRows) {
    store.put(
        &vd_sim::stub::built_store::season_rows_key(digest),
        &rows.to_bytes().into(),
    );
}

/// The season rows the store holds for the artifact of `digest`; `None` with no row or one of another version (the shard
/// computes them again with the wind).
#[must_use]
pub fn read_season_rows(store: &dyn Store, digest: [u64; 2]) -> Option<SeasonRows> {
    let bytes = store.get(&vd_sim::stub::built_store::season_rows_key(digest))?;
    SeasonRows::from_bytes(&bytes)
}

/// ★ THE SEA'S WIND BESIDE THE WORLD (ruling B109): written (staged; the caller commits) under the artifact's digest.
pub fn write_sea_wind(store: &mut dyn Store, digest: [u64; 2], wind: &SeaWind) {
    store.put(
        &vd_sim::stub::built_store::sea_wind_key(digest),
        &wind.to_bytes().into(),
    );
}

/// The sea's wind the store holds for the artifact of `digest`; `None` with no row or a row the generator cannot read
/// (another version: the shard computes it again).
#[must_use]
pub fn read_sea_wind(store: &dyn Store, digest: [u64; 2]) -> Option<SeaWind> {
    let bytes = store.get(&vd_sim::stub::built_store::sea_wind_key(digest))?;
    SeaWind::from_bytes(&bytes)
}

/// ★ THE FAR SHARES BESIDE THE WORLD (ruling B247 item 3): the generator's record (`vd_terrain::far_shares`), written
/// (staged; the caller commits) under the artifact's digest.
pub fn write_far_shares(store: &mut dyn Store, digest: [u64; 2], record: &[u8]) {
    store.put(
        &vd_sim::stub::built_store::far_shares_key(digest),
        &record.to_vec().into(),
    );
}

/// ★ The far shares the store holds for the artifact of `digest` when they were folded from `input` (the input word the
/// shard computes now, `vd_terrain::far_shares::input_of`): `None` with no row, a row of another version or another
/// digest, or one folded from other inputs — the shard folds the world again.
#[must_use]
pub fn read_far_shares(store: &dyn Store, digest: [u64; 2], input: u64) -> Option<Vec<u8>> {
    let bytes = store.get(&vd_sim::stub::built_store::far_shares_key(digest))?;
    let head = vd_terrain::far_shares::FarShares::head_of(&bytes)?;
    (head == (vd_terrain::far_shares::FAR_SHARES_VERSION, digest, input)).then(|| bytes.to_vec())
}

/// The head an artifact writes, under `world_tag`.
#[must_use]
pub fn head_of(artifact: &Artifact, world_tag: u64) -> ArtifactHead {
    ArtifactHead {
        world_tag,
        version: artifact.version,
        edge: artifact.edge,
        digest: artifact.digest(),
        tiles_per_edge: artifact.tiles_per_edge(),
        sea_m: artifact.sea_m,
        coast_parts: coast_parts_of(artifact),
    }
}

/// ★ HOW MANY COAST PARTS an artifact's mask is cut into (2026-09-22, ruling W10): the store's own
/// cut, which the wire's own cut shares, so a shard ships what it stores.
#[must_use]
pub fn coast_parts_of(artifact: &Artifact) -> u32 {
    artifact.coast.len().div_ceil(COAST_PART_BYTES) as u32
}

/// A tile's rows as the store's bytes, nine a row — the wire's framing too (`Tile::to_bytes`).
#[must_use]
pub fn tile_bytes(tile: &Tile) -> Vec<u8> {
    tile.to_bytes()
}

/// A tile's rows back from the store's bytes; `None` for a length that is not whole rows.
#[must_use]
pub fn rows_of(bytes: &[u8]) -> Option<Vec<Row>> {
    Tile::rows_from_bytes(bytes)
}

/// A pyramid level's heights as little-endian bytes.
#[must_use]
pub fn level_bytes(level: &[i16]) -> Vec<u8> {
    level.iter().flat_map(|z| z.to_le_bytes()).collect()
}

/// A pyramid level's heights back; `None` for an odd length.
#[must_use]
pub fn level_of(bytes: &[u8]) -> Option<Vec<i16>> {
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    Some(
        bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect(),
    )
}

/// ★ WRITE the artifact: the head, every tile of every face, the pyramid's parts and its index —
/// staged, then ONE commit. A part row of an earlier solve that this one does not rewrite is
/// dropped in the same commit, so the store never holds a level and a half.
pub fn write_artifact(store: &mut dyn Store, world_tag: u64, artifact: &Artifact) {
    let head = head_of(artifact, world_tag);
    store.put(&artifact_head_key(), &encode_artifact_head(&head).into());
    let per = artifact.tiles_per_edge();
    let mut records_written = BTreeSet::new();
    for face in vd_seed::bend::Face::ALL {
        for ty in 0..per {
            for tx in 0..per {
                let tile = artifact.tile(face, tx, ty);
                let mut bytes = tile_bytes(&tile);
                // ★ A TILE PAST THE FIELD CAP (a deep basin's rock record: 1.84 MB at the home planet's largest, S2) keeps
                // its rows here and its record in parts under the cap, one row a part.
                if bytes.len() > TILE_ROW_BYTES_CAP {
                    let parts = tile.structure.len().div_ceil(RECORD_PART_BYTES) as u32;
                    for (part, chunk) in tile.structure.chunks(RECORD_PART_BYTES).enumerate() {
                        let key = artifact_record_part_key(face.index(), tx, ty, part as u32);
                        let row = ArtifactRecordPart {
                            face: face.index(),
                            tx,
                            ty,
                            part: part as u32,
                            parts,
                            bytes: chunk.to_vec(),
                        };
                        store.put(&key, &encode_artifact_record_part(&row).into());
                        records_written.insert(key);
                    }
                    bytes = tile_bytes(&Tile {
                        structure: Vec::new(),
                        ..tile
                    });
                }
                let row = ArtifactTile {
                    face: face.index(),
                    tx,
                    ty,
                    bytes,
                };
                store.put(
                    &artifact_tile_key(face.index(), tx, ty),
                    &encode_artifact_tile(&row).into(),
                );
            }
        }
    }
    for (key, _) in store.scan(&artifact_record_part_prefix()) {
        if !records_written.contains(&key) {
            store.delete(&key);
        }
    }
    let mut parts_per_level = Vec::with_capacity(artifact.pyramid.len());
    let mut written = BTreeSet::new();
    for (k, level) in artifact.pyramid.iter().enumerate() {
        let level_no = k as u32 + 1;
        let bytes = level_bytes(level);
        // The water words ride in the same cut; a level with fewer of them (none) writes what it
        // holds, never a part short of heights.
        let water = level_bytes(artifact.pyramid_water.get(k).map_or(&[][..], Vec::as_slice));
        let mut parts = 0u32;
        for (part, chunk) in bytes.chunks(PYRAMID_PART_WORDS * 2).enumerate() {
            let start = (part * PYRAMID_PART_WORDS * 2).min(water.len());
            let end = ((part + 1) * PYRAMID_PART_WORDS * 2).min(water.len());
            let key = artifact_pyramid_part_key(level_no, part as u32);
            let row = ArtifactPyramidPart {
                level: level_no,
                part: part as u32,
                bytes: chunk.to_vec(),
                water_bytes: water[start..end].to_vec(),
            };
            store.put(&key, &encode_artifact_pyramid_part(&row).into());
            written.insert(key);
            parts += 1;
        }
        parts_per_level.push(parts);
    }
    for (key, _) in store.scan(&artifact_pyramid_part_prefix()) {
        if !written.contains(&key) {
            store.delete(&key);
        }
    }
    // ★ THE COAST MASK's parts (2026-09-22, ruling W10), cut at the store's own size; a part row
    // of an earlier solve that this one does not rewrite is dropped in the same commit.
    let coast_parts = coast_parts_of(artifact);
    let mut coast_written = BTreeSet::new();
    for (part, bits) in artifact.coast.chunks(COAST_PART_BYTES).enumerate() {
        let row = ArtifactCoastPart {
            part: part as u32,
            parts: coast_parts,
            bits: bits.to_vec(),
        };
        let key = artifact_coast_part_key(part as u32);
        store.put(&key, &encode_artifact_coast_part(&row).into());
        coast_written.insert(key);
    }
    for (key, _) in store.scan(&artifact_coast_part_prefix()) {
        if !coast_written.contains(&key) {
            store.delete(&key);
        }
    }
    // ★ THE LAKES' RECORD (ruling B121): one row, the generator's own bytes, never shipped.
    store.put(
        &artifact_lakes_key(),
        &encode_lake_records(&artifact.lakes).into(),
    );
    let index = ArtifactPyramidIndex {
        part_words: PYRAMID_PART_WORDS as u32,
        parts_per_level,
    };
    store.put(
        &artifact_pyramid_key(),
        &encode_artifact_pyramid_index(&index).into(),
    );
    store.commit();
}

/// A tile's rock record from its parts in key order: every part `0..parts` once, each naming the same count, and the tile row
/// holding no record of its own (`row_empty`); `None` otherwise.
fn join_record_parts(parts: &[ArtifactRecordPart], row_empty: bool) -> Option<Vec<u8>> {
    let count = parts.first()?.parts;
    let whole = row_empty
        & (parts.len() == count as usize)
        & parts
            .iter()
            .enumerate()
            .all(|(k, p)| (p.part == k as u32) & (p.parts == count) & !p.bytes.is_empty());
    whole.then(|| parts.iter().flat_map(|p| p.bytes.iter().copied()).collect())
}

/// ★ The digest that the head of the stored artifact states; `None` with no head, or one that does not read. [`read_artifact`] is what proves it.
#[must_use]
pub fn stored_digest(store: &dyn Store) -> Option<[u64; 2]> {
    let head = decode_artifact_head(&store.get(&artifact_head_key())?);
    head.ok().map(|head| head.digest)
}

/// ★ READ the artifact back under `world_tag` for a lattice of `edge`: `Ok(None)` with no head
/// (never solved here), the artifact when every row is present and agrees, or a REFUSAL by name.
///
/// # Errors
/// The head names another world tag, version or edge; a tile is missing or malformed; the
/// pyramid's index or a part is missing, malformed or under the wrong key; a coast part is missing
/// or malformed, or the mask is not the lattice's size; the digest of what was read is not the
/// head's.
pub fn read_artifact(
    store: &dyn Store,
    world_tag: u64,
    lattice: &MacroLattice,
) -> Result<Option<Artifact>, String> {
    let Some(head_bytes) = store.get(&artifact_head_key()) else {
        return Ok(None);
    };
    let head = decode_artifact_head(&head_bytes)?;
    if head.world_tag != world_tag {
        return Err(format!(
            "the stored artifact was solved under world tag {:#x}, this build is {:#x}",
            head.world_tag, world_tag
        ));
    }
    if head.version != vd_terrain::artifact::ARTIFACT_VERSION {
        return Err(format!(
            "the stored artifact is version {}, this build reads {}",
            head.version,
            vd_terrain::artifact::ARTIFACT_VERSION
        ));
    }
    if head.edge != lattice.edge {
        return Err(format!(
            "the stored artifact has {} nodes an edge, the body's lattice {}",
            head.edge, lattice.edge
        ));
    }
    // The head's own sea, so a held row names a pocket's floor as the mask does.
    let mut cache = TileCache::new(head.edge).with_sea(head.sea_m);
    // ★ THE ROCK RECORD (S2): each tile's block after its rows, kept by the tile's place; all or none.
    let per = head.edge.div_ceil(vd_terrain::artifact::TILE_EDGE);
    let mut structure = vec![Vec::new(); 6 * (per * per) as usize];
    // A tile's record kept in parts (one past the field cap), joined back in the parts' key order.
    let mut record_parts: std::collections::BTreeMap<(u8, u32, u32), Vec<ArtifactRecordPart>> =
        std::collections::BTreeMap::new();
    for (_, bytes) in store.scan(&artifact_record_part_prefix()) {
        let part = decode_artifact_record_part(&bytes)?;
        record_parts
            .entry((part.face, part.tx, part.ty))
            .or_default()
            .push(part);
    }
    for (_, bytes) in store.scan(&artifact_tile_prefix()) {
        let tile = decode_artifact_tile(&bytes)?;
        let want = (tile_width(head.edge, tile.tx) * tile_width(head.edge, tile.ty)) as usize;
        let (rows, mut block) = Tile::split_bytes(&tile.bytes, want).ok_or_else(|| {
            format!(
                "a stored tile at ({}, {}, {}) holds {} bytes, short of {want} rows",
                tile.face,
                tile.tx,
                tile.ty,
                tile.bytes.len()
            )
        })?;
        if (tile.face >= 6) | (tile.tx >= per) | (tile.ty >= per) {
            return Err(format!(
                "a stored tile at ({}, {}, {}) stands outside the lattice",
                tile.face, tile.tx, tile.ty
            ));
        }
        if let Some(parts) = record_parts.remove(&(tile.face, tile.tx, tile.ty)) {
            block = join_record_parts(&parts, block.is_empty()).ok_or_else(|| {
                format!(
                    "the stored rock record of the tile at ({}, {}, {}) is not one whole set of parts",
                    tile.face, tile.tx, tile.ty
                )
            })?;
        }
        structure[((u32::from(tile.face) * per + tile.ty) * per + tile.tx) as usize]
            .clone_from(&block);
        cache.apply(Tile {
            face: tile.face,
            tx: tile.tx,
            ty: tile.ty,
            rows,
            structure: block,
        });
    }
    if let Some(&(face, tx, ty)) = record_parts.keys().next() {
        return Err(format!(
            "the store holds rock record parts of the tile at ({face}, {tx}, {ty}) and no such tile"
        ));
    }
    let held = structure.iter().filter(|b| !b.is_empty()).count();
    if held == 0 {
        structure = Vec::new();
    } else if held != structure.len() {
        return Err(format!(
            "the stored artifact holds the rock record of {held} tiles of {}",
            structure.len()
        ));
    }
    let n = lattice.node_count();
    let mut rows = Vec::with_capacity(n);
    for node in 0..n as u32 {
        rows.push(
            cache
                .row(node)
                .ok_or_else(|| format!("the stored artifact is missing the tile of node {node}"))?,
        );
    }
    let index_bytes = store
        .get(&artifact_pyramid_key())
        .ok_or("the stored artifact has no pyramid")?;
    let index = decode_artifact_pyramid_index(&index_bytes)?;
    let mut pyramid = Vec::with_capacity(index.parts_per_level.len());
    let mut pyramid_water = Vec::with_capacity(index.parts_per_level.len());
    for (k, &parts) in index.parts_per_level.iter().enumerate() {
        let level_no = k as u32 + 1;
        let mut bytes = Vec::with_capacity(parts as usize * index.part_words as usize * 2);
        let mut water = Vec::with_capacity(bytes.capacity());
        for part in 0..parts {
            let row = store
                .get(&artifact_pyramid_part_key(level_no, part))
                .ok_or_else(|| {
                    format!(
                        "the stored artifact is missing part {part} of pyramid level {level_no}"
                    )
                })?;
            let row = decode_artifact_pyramid_part(&row)?;
            if (row.level, row.part) != (level_no, part) {
                return Err(format!(
                    "a stored pyramid part says level {} part {}, its key says level {level_no} part {part}",
                    row.level, row.part
                ));
            }
            bytes.extend_from_slice(&row.bytes);
            water.extend_from_slice(&row.water_bytes);
        }
        pyramid.push(level_of(&bytes).ok_or("a stored pyramid level is not whole words")?);
        pyramid_water
            .push(level_of(&water).ok_or("a stored pyramid level's water is not whole words")?);
    }
    // ★ THE COAST MASK, part by part (2026-09-22, ruling W10): every part the head announced, in
    // order, and the whole one bit per fine node. A head whose parts are missing or malformed is
    // refused BY NAME — a planet without its shoreline is half a planet.
    let mut coast = Vec::with_capacity(coast_bytes(n));
    for part in 0..head.coast_parts {
        let row = store
            .get(&artifact_coast_part_key(part))
            .ok_or_else(|| format!("the stored artifact is missing coast part {part}"))?;
        let row = decode_artifact_coast_part(&row)?;
        if (row.part, row.parts) != (part, head.coast_parts) {
            return Err(format!(
                "a stored coast part says part {} of {}, its head says part {part} of {}",
                row.part, row.parts, head.coast_parts
            ));
        }
        coast.extend_from_slice(&row.bits);
    }
    if coast.len() != coast_bytes(n) {
        return Err(format!(
            "the stored artifact's coast mask holds {} bytes, the lattice wants {}",
            coast.len(),
            coast_bytes(n)
        ));
    }
    // ★ THE LAKES' RECORD (ruling B121): refused by name where missing or malformed — the digest folds it.
    let lakes = store
        .get(&artifact_lakes_key())
        .ok_or_else(|| "the stored artifact is missing its lakes' record".to_owned())?;
    let lakes = decode_lake_records(&lakes)
        .ok_or_else(|| "the stored artifact's lakes' record is malformed".to_owned())?;
    let artifact = Artifact {
        edge: head.edge,
        version: head.version,
        sea_m: head.sea_m,
        rows,
        pyramid,
        pyramid_water,
        coast,
        lakes,
        structure,
    };
    if artifact.digest() != head.digest {
        return Err("the stored artifact's rows do not digest to its head".to_owned());
    }
    Ok(Some(artifact))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_sim::io::mem::MemStore;
    use vd_terrain::home::{HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words};
    use vd_terrain::solve::{Schedule, solve_full};

    fn moon_artifact() -> (MacroLattice, Artifact) {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let words = home_moon_solve_words();
        let (state, facies, _) =
            solve_full(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR)).expect("a solve");
        let climate =
            vd_terrain::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        (
            lattice,
            Artifact::of(&state, &facies, &climate, words.water_km3 > 0),
        )
    }

    /// The moon's artifact round-trips through an in-memory store byte for byte; an empty store
    /// reads as none; a head under another world tag, version or edge is refused by name; a
    /// missing tile, a missing pyramid, a missing or misplaced part and a tampered row are
    /// refused; a level over the field cap is cut into part rows, and a stale part row is dropped
    /// by the next write.
    #[test]
    fn the_artifact_round_trips_through_the_store_and_refusals_are_named() {
        let (lattice, artifact) = moon_artifact();
        let mut store = MemStore::default();
        assert_eq!(read_artifact(&store, 7, &lattice), Ok(None));
        write_artifact(&mut store, 7, &artifact);
        assert_eq!(
            read_artifact(&store, 7, &lattice),
            Ok(Some(artifact.clone()))
        );
        assert!(
            read_artifact(&store, 8, &lattice)
                .expect_err("refused")
                .contains("world tag")
        );
        let coarser = lattice.coarser(1).expect("a level");
        assert!(
            read_artifact(&store, 7, &coarser)
                .expect_err("refused")
                .contains("nodes an edge")
        );
        // A missing tile.
        let mut short = MemStore::default();
        write_artifact(&mut short, 7, &artifact);
        short.delete(&artifact_tile_key(2, 1, 1));
        short.commit();
        assert!(
            read_artifact(&short, 7, &lattice)
                .expect_err("refused")
                .contains("missing the tile")
        );
        // No pyramid.
        let mut flat = MemStore::default();
        write_artifact(&mut flat, 7, &artifact);
        flat.delete(&artifact_pyramid_key());
        flat.commit();
        assert!(
            read_artifact(&flat, 7, &lattice)
                .expect_err("refused")
                .contains("no pyramid")
        );
        // A tampered row: the digest refuses.
        let mut bad = MemStore::default();
        write_artifact(&mut bad, 7, &artifact);
        let key = artifact_tile_key(0, 0, 0);
        let mut tile = decode_artifact_tile(&bad.get(&key).expect("a tile")).expect("decodes");
        let tile_ok = tile.clone();
        tile.bytes[0] ^= 1;
        bad.put(&key, &encode_artifact_tile(&tile).into());
        bad.commit();
        assert!(
            read_artifact(&bad, 7, &lattice)
                .expect_err("refused")
                .contains("digest")
        );
        // A tile of the wrong length (since S2 a byte past the rows reads as a rock record's block, and one tile's record
        // alone is refused), a tile short of its rows, a tile that does not decode, a malformed head, a version from
        // another build.
        let mut odd = MemStore::default();
        write_artifact(&mut odd, 7, &artifact);
        tile.bytes.push(0);
        odd.put(&key, &encode_artifact_tile(&tile).into());
        odd.commit();
        assert!(
            read_artifact(&odd, 7, &lattice)
                .expect_err("refused")
                .contains("rock record of 1 tiles")
        );
        tile.bytes.truncate(vd_terrain::artifact::ROW_BYTES);
        odd.put(&key, &encode_artifact_tile(&tile).into());
        odd.commit();
        assert!(
            read_artifact(&odd, 7, &lattice)
                .expect_err("refused")
                .contains("short of")
        );
        odd.put(&key, &b"garbage".to_vec().into());
        odd.commit();
        assert!(
            read_artifact(&odd, 7, &lattice)
                .expect_err("refused")
                .contains("tile does not decode")
        );
        odd.put(&key, &encode_artifact_tile(&tile_ok).into());
        odd.commit();
        let mut head = head_of(&artifact, 7);
        head.version += 1;
        odd.put(&artifact_head_key(), &encode_artifact_head(&head).into());
        odd.commit();
        assert!(
            read_artifact(&odd, 7, &lattice)
                .expect_err("refused")
                .contains("version")
        );
        odd.put(&artifact_head_key(), &b"garbage".to_vec().into());
        odd.commit();
        assert!(read_artifact(&odd, 7, &lattice).is_err());
        // The helpers' refusals.
        assert_eq!(rows_of(&[1, 2, 3]), None);
        assert_eq!(level_of(&[1]), None);
        assert_eq!(level_of(&[1, 0, 255, 255]), Some(vec![1, -1]));
        // A missing part.
        let mut torn = MemStore::default();
        write_artifact(&mut torn, 7, &artifact);
        let key = artifact_pyramid_part_key(1, 0);
        let mut part =
            decode_artifact_pyramid_part(&torn.get(&key).expect("a part")).expect("decodes");
        torn.delete(&key);
        torn.commit();
        assert!(
            read_artifact(&torn, 7, &lattice)
                .expect_err("refused")
                .contains("missing part 0 of pyramid level 1")
        );
        // A part under the wrong key, then a part of odd length.
        part.level = 2;
        torn.put(&key, &encode_artifact_pyramid_part(&part).into());
        torn.commit();
        assert!(
            read_artifact(&torn, 7, &lattice)
                .expect_err("refused")
                .contains("says level 2 part 0")
        );
        part.level = 1;
        part.bytes.push(0);
        torn.put(&key, &encode_artifact_pyramid_part(&part).into());
        torn.commit();
        assert!(
            read_artifact(&torn, 7, &lattice)
                .expect_err("refused")
                .contains("whole words")
        );
        torn.put(&key, &b"garbage".to_vec().into());
        torn.commit();
        assert!(
            read_artifact(&torn, 7, &lattice)
                .expect_err("refused")
                .contains("pyramid part does not decode")
        );
        torn.put(&artifact_pyramid_key(), &b"garbage".to_vec().into());
        torn.commit();
        assert!(
            read_artifact(&torn, 7, &lattice)
                .expect_err("refused")
                .contains("pyramid index does not decode")
        );
        // ★ THE COAST MASK (2026-09-22, ruling W10): a missing part, a part under the wrong key,
        // a part that does not decode and a mask of the wrong length are each refused BY NAME.
        let mut dry = MemStore::default();
        write_artifact(&mut dry, 7, &artifact);
        let key = artifact_coast_part_key(0);
        let mut coast =
            decode_artifact_coast_part(&dry.get(&key).expect("a part")).expect("decodes");
        dry.delete(&key);
        dry.commit();
        assert!(
            read_artifact(&dry, 7, &lattice)
                .expect_err("refused")
                .contains("missing coast part 0")
        );
        coast.part = 1;
        dry.put(&key, &encode_artifact_coast_part(&coast).into());
        dry.commit();
        assert!(
            read_artifact(&dry, 7, &lattice)
                .expect_err("refused")
                .contains("says part 1 of 1")
        );
        coast.part = 0;
        coast.bits.push(0);
        dry.put(&key, &encode_artifact_coast_part(&coast).into());
        dry.commit();
        assert!(
            read_artifact(&dry, 7, &lattice)
                .expect_err("refused")
                .contains("coast mask holds")
        );
        dry.put(&key, &b"garbage".to_vec().into());
        dry.commit();
        assert!(
            read_artifact(&dry, 7, &lattice)
                .expect_err("refused")
                .contains("coast part does not decode")
        );
    }

    /// ★ THE COAST MASK ROUND-TRIPS AND ITS STALE PARTS GO (2026-09-22, ruling W10). A mask over
    /// the part size is cut into part rows and read back bit for bit; the head states the count;
    /// the next write of a smaller mask drops the rows it does not rewrite, so the store never
    /// holds a mask and a half.
    ///
    /// **Example.** A shard re-solves its planet after the sea moved. The new mask is shorter than
    /// the old one; the rows past its end are dropped in the same commit, and the next boot reads
    /// one whole shoreline.
    /// ★ THE ROCK RECORD THROUGH THE STORE (S2): a world with a block on every tile reads back as itself, its digest moved by
    /// the record; a store whose one tile lost its block is refused by name, and one whose block was changed by the digest.
    #[test]
    fn the_rock_record_round_trips_through_the_store() {
        let (lattice, mut artifact) = moon_artifact();
        let plain = artifact.digest();
        artifact.structure = one_formation_blocks(&artifact);
        assert_ne!(artifact.digest(), plain);
        let mut store = MemStore::default();
        write_artifact(&mut store, 7, &artifact);
        assert_eq!(
            read_artifact(&store, 7, &lattice),
            Ok(Some(artifact.clone()))
        );
        let key = artifact_tile_key(1, 0, 0);
        let row = decode_artifact_tile(&store.get(&key).expect("held")).expect("decodes");
        let rows = (tile_width(artifact.edge, 0) * tile_width(artifact.edge, 0)) as usize;
        let mut cut = row.clone();
        cut.bytes.truncate(rows * vd_terrain::artifact::ROW_BYTES);
        // A store's clone shares its log: the cut tile in a store of its own.
        let mut lost = MemStore::default();
        write_artifact(&mut lost, 7, &artifact);
        lost.put(&key, &encode_artifact_tile(&cut).into());
        lost.commit();
        assert!(
            read_artifact(&lost, 7, &lattice)
                .expect_err("refused")
                .contains("rock record of")
        );
        let mut changed = row;
        *changed.bytes.last_mut().expect("a block") ^= 1;
        store.put(&key, &encode_artifact_tile(&changed).into());
        store.commit();
        assert!(
            read_artifact(&store, 7, &lattice)
                .expect_err("refused")
                .contains("do not digest")
        );
    }

    /// ★ A TILE'S RECORD PAST THE FIELD CAP IS KEPT IN PARTS (the world move's S2; a deep basin's tile, 1.84 MB on the home
    /// planet): its tile row holds its rows alone, its record joins back from its parts, the world reads back as itself; a
    /// lost part, a part of another cut or a part of no tile is refused by name; written again with a small record, the
    /// tile keeps it inline and its old parts are dropped.
    #[test]
    fn a_tile_record_past_the_field_cap_is_kept_in_parts() {
        let (lattice, mut artifact) = moon_artifact();
        artifact.structure = one_formation_blocks(&artifact);
        let small = artifact.structure[1].clone();
        let mut big = vec![vd_terrain::structure::STRUCTURE_FORM];
        big.extend((0..1_300_000u32).map(|k| (k.wrapping_mul(2_654_435_761) >> 24) as u8));
        artifact.structure[1] = big.clone();
        let mut store = MemStore::default();
        write_artifact(&mut store, 7, &artifact);
        let parts: Vec<_> = store.scan(&artifact_record_part_prefix());
        assert_eq!(parts.len(), big.len().div_ceil(RECORD_PART_BYTES));
        let row = decode_artifact_tile(&store.get(&artifact_tile_key(0, 1, 0)).expect("held"))
            .expect("decodes");
        let rows = (tile_width(artifact.edge, 1) * tile_width(artifact.edge, 0)) as usize;
        assert_eq!(
            row.bytes.len(),
            rows * vd_terrain::artifact::ROW_BYTES,
            "the rows alone"
        );
        assert_eq!(
            read_artifact(&store, 7, &lattice),
            Ok(Some(artifact.clone()))
        );
        // A lost part: the record is not whole.
        let mut lost = MemStore::default();
        write_artifact(&mut lost, 7, &artifact);
        lost.delete(&artifact_record_part_key(0, 1, 0, 1));
        lost.commit();
        assert!(
            read_artifact(&lost, 7, &lattice)
                .expect_err("refused")
                .contains("not one whole set of parts")
        );
        // A part of no tile the store holds.
        let mut stray = MemStore::default();
        write_artifact(&mut stray, 7, &artifact);
        let part = ArtifactRecordPart {
            face: 0,
            tx: 1,
            ty: 0,
            part: 0,
            parts: 1,
            bytes: vec![1],
        };
        stray.put(
            &artifact_record_part_key(5, 9, 9, 0),
            &encode_artifact_record_part(&ArtifactRecordPart {
                face: 5,
                tx: 9,
                ty: 9,
                ..part.clone()
            })
            .into(),
        );
        stray.commit();
        assert!(
            read_artifact(&stray, 7, &lattice)
                .expect_err("refused")
                .contains("and no such tile")
        );
        // A part that names another count than its fellows.
        let mut odd = MemStore::default();
        write_artifact(&mut odd, 7, &artifact);
        odd.put(
            &artifact_record_part_key(0, 1, 0, 0),
            &encode_artifact_record_part(&ArtifactRecordPart {
                bytes: big[..RECORD_PART_BYTES].to_vec(),
                parts: 9,
                ..part
            })
            .into(),
        );
        odd.commit();
        assert!(
            read_artifact(&odd, 7, &lattice)
                .expect_err("refused")
                .contains("not one whole set of parts")
        );
        // Written again with a small record: inline, and no part left.
        artifact.structure[1] = small;
        write_artifact(&mut store, 7, &artifact);
        assert!(store.scan(&artifact_record_part_prefix()).is_empty());
        assert_eq!(read_artifact(&store, 7, &lattice), Ok(Some(artifact)));
    }

    /// Every tile's block: each node one formation of three metres under its row.
    fn one_formation_blocks(artifact: &Artifact) -> Vec<Vec<u8>> {
        use vd_terrain::structure::{Formation, NodeColumn, encode_tile};
        let per = artifact.tiles_per_edge();
        let mut blocks = Vec::new();
        for face in vd_seed::bend::Face::ALL {
            for ty in 0..per {
                for tx in 0..per {
                    let tile = artifact.tile(face, tx, ty);
                    let z: Vec<i16> = tile.rows.iter().map(|r| r.z_m).collect();
                    let columns: Vec<NodeColumn> = z
                        .iter()
                        .map(|&z| NodeColumn {
                            base_m: i32::from(z) - 3,
                            formations: vec![Formation {
                                thick_m: 3,
                                age: 7,
                                first: 2,
                                setting: 0,
                                share: 40,
                                evap: 0,
                            }],
                            belt: None,
                        })
                        .collect();
                    let (w, h) = (
                        tile_width(artifact.edge, tx) as usize,
                        tile_width(artifact.edge, ty) as usize,
                    );
                    blocks.push(encode_tile(&columns, &z, w, h).expect("codes"));
                }
            }
        }
        blocks
    }

    #[test]
    fn the_coast_mask_is_cut_into_parts_and_stale_parts_are_dropped() {
        let (lattice, artifact) = moon_artifact();
        let mut wide = artifact.clone();
        // Three parts' worth of bits, whatever the lattice wants: the read checks the length, so
        // the long mask is written and read through its own path and the refusal is asserted.
        wide.coast = (0..COAST_PART_BYTES * 2 + 7)
            .map(|i| (i % 251) as u8)
            .collect();
        let mut store = MemStore::default();
        write_artifact(&mut store, 7, &wide);
        let head = decode_artifact_head(&store.get(&artifact_head_key()).expect("a head"))
            .expect("decodes");
        assert_eq!(head.coast_parts, 3);
        assert_eq!(store.scan(&artifact_coast_part_prefix()).len(), 3);
        assert!(
            read_artifact(&store, 7, &lattice)
                .expect_err("the mask is not the lattice's size")
                .contains("coast mask holds")
        );
        // The moon's own mask written over it: one part, and the other two go.
        write_artifact(&mut store, 7, &artifact);
        let head = decode_artifact_head(&store.get(&artifact_head_key()).expect("a head"))
            .expect("decodes");
        assert_eq!(head.coast_parts, 1);
        assert_eq!(store.scan(&artifact_coast_part_prefix()).len(), 1);
        assert_eq!(read_artifact(&store, 7, &lattice), Ok(Some(artifact)));
    }

    /// ★ A level over the field cap: 600 000 heights is 1.2 MB, over the one-mebibyte TLV field
    /// that the one-row pyramid of artifact version 2 broke on the home planet. It is cut into 37
    /// part rows and round-trips; the next write of a smaller pyramid drops the parts it does not
    /// rewrite, and the store reads whole again.
    #[test]
    fn a_level_over_the_field_cap_is_cut_into_parts_and_stale_parts_are_dropped() {
        let (lattice, artifact) = moon_artifact();
        let mut big = artifact.clone();
        big.pyramid[0] = (0..600_000).map(|i| (i % 1_000) as i16).collect();
        big.pyramid_water[0] = (0..600_000).map(|i| (i % 777) as i16).collect();
        let mut wide = MemStore::default();
        write_artifact(&mut wide, 7, &big);
        let index =
            decode_artifact_pyramid_index(&wide.get(&artifact_pyramid_key()).expect("an index"))
                .expect("decodes");
        assert_eq!(index.part_words as usize, PYRAMID_PART_WORDS);
        assert_eq!(index.parts_per_level[0], 37);
        let parts_total: u32 = index.parts_per_level.iter().sum();
        assert_eq!(
            wide.scan(&artifact_pyramid_part_prefix()).len(),
            parts_total as usize
        );
        assert_eq!(read_artifact(&wide, 7, &lattice), Ok(Some(big)));
        // The moon's own pyramid written over it: level 1 shrinks to one part, the other 36 go.
        write_artifact(&mut wide, 7, &artifact);
        let index =
            decode_artifact_pyramid_index(&wide.get(&artifact_pyramid_key()).expect("an index"))
                .expect("decodes");
        assert_eq!(index.parts_per_level[0], 1);
        let parts_total: u32 = index.parts_per_level.iter().sum();
        assert_eq!(
            wide.scan(&artifact_pyramid_part_prefix()).len(),
            parts_total as usize
        );
        assert_eq!(read_artifact(&wide, 7, &lattice), Ok(Some(artifact)));
    }
}
