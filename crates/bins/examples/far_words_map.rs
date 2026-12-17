//! ★ THE STORED FAR WORDS AS PICTURES (2026-12-15, the 2 500 km island's pale blocks): the far words the planet's shard keeps
//! per 128 m tile (`FineForm::FarWords`, ruling B399) read back over a window of one face's nodes (cluster down) and drawn one
//! pixel a cell of the chosen level — the trees' share green, the shrubs' red, the bare rock's blue; a tile with no words dark
//! grey, water black — so a step in the words themselves (before any drawing) shows as a step in the picture.
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_words_map -- <out.ppm> <face> <i0> <j0> <i1> <j1> [level]`
//! (`i`, `j` the face's node indices, the window `[i0, i1) × [j0, j1)`; `level` 2–5, default 2)

use std::collections::BTreeSet;
use std::io::Write as _;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::tile::{WaterLevels, decode_water_levels_runon, decode_water_range_runon, input_word_of};
use vd_terrain::plants::far_words::{BARE, SHRUBS, TREES, WORDS_LO, decode_level, mask, tile_blocks};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// A stored record's levels from [`WORDS_LO`].
fn far_levels(bytes: &[u8], finished: bool) -> Option<WaterLevels> {
    let (lo, mut levels) = if finished {
        let (_, levels, _) = decode_water_levels_runon(bytes, FineLevel::L1)?;
        (0u32, levels)
    } else {
        let (_, lo, levels, _) = decode_water_range_runon(bytes, FineLevel::L1)?;
        (lo, levels)
    };
    let cut = WORDS_LO.checked_sub(lo)? as usize;
    levels.heights.drain(..cut);
    levels.level.drain(..cut);
    levels.wet.drain(..cut);
    (!levels.heights.is_empty()).then_some(levels)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().expect("an output path").clone();
    let num = |k: usize| -> i32 { args.get(k).and_then(|v| v.parse().ok()).expect("a number") };
    let face = Face::from_index(u8::try_from(num(1)).expect("a face")).expect("a face");
    let (i0, j0, i1, j1) = (num(2), num(3), num(4), num(5));
    let level: u32 = args.get(6).and_then(|v| v.parse().ok()).unwrap_or(WORDS_LO);
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let geom = LevelGeom::of(FineLevel::L1, &body, &lattice).expect("the 128 m level applies");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let input = input_word_of(FineLevel::L1, artifact.digest());
    // A tile's nodes along a side, and a level's cells along a node.
    let tile_nodes = 1i32 << (geom.ts - geom.shift);
    let per_node = 1usize << (geom.shift.checked_sub(level).expect("a level no coarser than a node"));
    let (w, h) = ((i1 - i0) as usize * per_node, (j1 - j0) as usize * per_node);
    let mut img = vec![[40u8, 40, 40]; w * h];
    let (mut tiles, mut worded, mut missing) = (0, 0, BTreeSet::new());
    for ty in j0.div_euclid(tile_nodes)..=(j1 - 1).div_euclid(tile_nodes) {
        for tx in i0.div_euclid(tile_nodes)..=(i1 - 1).div_euclid(tile_nodes) {
            tiles += 1;
            let at = |form| FineAt {
                form,
                input,
                level: FineLevel::L1.id(),
                face: face.index(),
                tx: tx as u32,
                ty: ty as u32,
            };
            let copies = read_fine_record(&store, &at(FineForm::Finished))
                .ok()
                .flatten()
                .and_then(|b| far_levels(&b, true))
                .or_else(|| {
                    read_fine_record(&store, &at(FineForm::Far))
                        .ok()
                        .flatten()
                        .and_then(|b| far_levels(&b, false))
                });
            let row = read_fine_record(&store, &at(FineForm::FarWords)).ok().flatten();
            let k = (level - WORDS_LO) as usize;
            let words = copies.as_ref().zip(row.as_deref()).and_then(|(c, r)| {
                let (lo, blocks) = tile_blocks(r)?;
                assert_eq!(lo, WORDS_LO);
                let hts = c.heights.get(k)?;
                let side = hts.len().isqrt();
                let land = mask(hts, c.wet.get(k)?);
                Some((side, land.clone(), decode_level(blocks.get(k)?, &land, side)?))
            });
            let Some((side, land, words)) = words else {
                missing.insert((tx, ty));
                continue;
            };
            worded += 1;
            for cy in 0..side {
                for cx in 0..side {
                    let gi = (tx * tile_nodes) as i64 * per_node as i64 + cx as i64 - i64::from(i0) * per_node as i64;
                    let gj = (ty * tile_nodes) as i64 * per_node as i64 + cy as i64 - i64::from(j0) * per_node as i64;
                    if gi < 0 || gj < 0 || gi >= w as i64 || gj >= h as i64 {
                        continue;
                    }
                    let c = cy * side + cx;
                    let px = &mut img[gj as usize * w + gi as usize];
                    if !land[c] {
                        *px = [0, 0, 0];
                        continue;
                    }
                    let wd = words[c];
                    *px = [wd[SHRUBS], wd[TREES], wd[BARE]];
                }
            }
        }
    }
    let mut f = std::fs::File::create(&out).expect("the picture");
    write!(f, "P6\n{w} {h}\n255\n").expect("a header");
    for p in &img {
        f.write_all(p).expect("a pixel");
    }
    println!(
        "{face:?} nodes [{i0}, {i1}) × [{j0}, {j1}) at level {level}: {tiles} tiles, {worded} with words, {} without {:?}; {w} × {h} px -> {out}",
        missing.len(),
        missing.iter().take(12).collect::<Vec<_>>()
    );
}
