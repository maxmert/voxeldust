//! ★ THE WET MARKS AT THE TWO FINE LEVELS (2026-12-20, the rung 8/9 wave's carrier, the far design §17 (i)): for the stored
//! 128 m tiles in a window of one face, and the 16 m tiles under one of them, the histogram of each level-0 cell's wet mark (in
//! 255ths: a narrower river's width over the cell, whole where water holds it) and of the river's share the soil law derives
//! from them (`vd_terrain::soil::river_share`, the meander belt's 2.7 widths) — whether the 128 m level marks its channels by
//! their width or whole. Read-only (the cluster down).
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example wet_marks -- face,tx0,ty0,tx1,ty1`

use std::collections::BTreeSet;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::{decode_water_levels, input_word_of};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn histogram(label: &str, marks: &[i32], w: usize) {
    let bins = [(0, 0), (1, 5), (6, 25), (26, 127), (128, 254), (255, 255)];
    let n = marks.len().max(1) as f64;
    let counts: Vec<String> = bins
        .iter()
        .map(|&(lo, hi)| {
            let c = marks.iter().filter(|&&m| (lo..=hi).contains(&m.clamp(0, 255))).count();
            format!("{lo}-{hi}: {:.2} %", 100.0 * c as f64 / n)
        })
        .collect();
    let river = vd_terrain::soil::river_share(marks, w);
    let whole = f64::from(vd_terrain::soil::RIVER_WHOLE);
    let mean_river = river.iter().map(|&r| f64::from(r) / whole).sum::<f64>() / n;
    let half = river.iter().filter(|&&r| f64::from(r) / whole >= 0.5).count() as f64 / n;
    let mean_mark = marks.iter().map(|&m| f64::from(m.clamp(0, 255)) / 255.0).sum::<f64>() / n;
    println!("{label}: wet marks {}; the wet share's mean {mean_mark:.4}; the river's ground {mean_river:.4} of the area, cells at least half river {:.2} %", counts.join(", "), 100.0 * half);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let w: Vec<i32> = args.first().expect("face,tx0,ty0,tx1,ty1").split(',').map(|v| v.parse().expect("a number")).collect();
    let face = Face::from_index(w[0] as u8).expect("a face");
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the rows agree")
        .expect("an artifact");
    let read = |level: FineLevel, key: TileKey| -> Option<(Vec<i32>, usize)> {
        let at = FineAt {
            form: FineForm::Finished,
            input: input_word_of(level, artifact.digest()),
            level: level.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        let bytes = read_fine_record(&store, &at).ok().flatten()?;
        let (_, levels) = decode_water_levels(&bytes, level)?;
        let first = levels.wet.first()?;
        let side = (first.len() as f64).sqrt() as usize;
        Some((first.clone(), side))
    };
    let mut l1_marks = Vec::new();
    let mut held = BTreeSet::new();
    for ty in w[2]..w[4] {
        for tx in w[1]..w[3] {
            let key = TileKey { face, tx, ty };
            if let Some((marks, side)) = read(FineLevel::L1, key) {
                histogram(&format!("128 m {:?} {tx} {ty} ({side}²)", face), &marks, side);
                l1_marks.push((marks, side));
                held.insert(key);
            }
        }
    }
    println!("{} 128 m tiles held in the window", held.len());
    // The 16 m tiles under the first held 128 m tile.
    if let Some(parent) = held.iter().next() {
        let per = 8;
        let mut n = 0;
        for dy in 0..per {
            for dx in 0..per {
                let key = TileKey { face, tx: parent.tx * per + dx, ty: parent.ty * per + dy };
                if let Some((marks, side)) = read(FineLevel::L2, key) {
                    if n < 4 {
                        histogram(&format!("16 m {:?} {} {} ({side}²)", face, key.tx, key.ty), &marks, side);
                    }
                    n += 1;
                }
            }
        }
        println!("{n} 16 m tiles held under 128 m {:?} {} {}", face, parent.tx, parent.ty);
    }
}
