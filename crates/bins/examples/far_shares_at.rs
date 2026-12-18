//! ★ THE STORED FAR SHARES AT NAMED NODES (2026-12-14, the 3 000 km view's plain-paint stair-steps): the far shares the planet's
//! shard stored for its world (`artifact_store::read_far_shares`, the input word the boot reads them by), and at each named node
//! `face,i,j` every level's cell holding it — its land byte, its plants' bytes — beside the node's own row (land or water). A cell
//! whose land byte is nought over land nodes draws today's paint at every far texel that reads it.
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_shares_at < nodes` (one `face,i,j` a line; cluster down)

use std::io::BufRead as _;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::far_shares::{FLOOR, FarShares, LAND, PLANTS, ROCK};
use vd_terrain::plants::far_canopy::{FIRST_LEVEL, HELD, NODES, STEMS, TREES};
use vd_terrain::substance::{Rows as _, SubstanceWords};

fn main() {
    let universe = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(universe).expect("the home planet");
    let charter = vd_bins::home_body_charter(universe).expect("its charter");
    let words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let head = vd_sim::stub::built_store::decode_artifact_head(
        &vd_sim::io::Store::get(&store, &vd_sim::stub::built_store::artifact_head_key())
            .expect("the store holds a world"),
    )
    .expect("the head decodes");
    let artifact = vd_bins::artifact_store::read_artifact(&store, head.world_tag, &lattice)
        .expect("the stored world reads")
        .expect("the stored world is whole");
    let wind = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest());
    let laws = vd_terrain::structure::OutcropLaws::of(&body);
    let input = vd_terrain::far_shares::input_of(
        &artifact,
        &lattice,
        SubstanceWords::of(&words),
        wind.as_ref(),
        Some(&laws),
    );
    let bytes = vd_bins::artifact_store::read_far_shares(&store, artifact.digest(), input);
    println!(
        "digest {:x?}, input {input:#x}, stored far shares {}",
        artifact.digest(),
        bytes.as_ref().map_or(0, Vec::len)
    );
    let Some(shares) = bytes.as_deref().and_then(FarShares::from_bytes) else {
        println!("no far shares stored under this input");
        return;
    };
    // ★ THE CENSUS (`--census`): the land cells of the finest level whose rock planes hold no bedrock, and the land's share
    // whose outcrop is gravel, regolith or salt (the planes' deficit under the land).
    if std::env::args().any(|a| a == "--census") {
        let n = vd_terrain::far_shares::cells_per_edge(lattice.edge, shares.first());
        let (mut land, mut none, mut land_w, mut deficit_w) = (0u64, 0u64, 0f64, 0f64);
        for f in 0..6u8 {
            let face = Face::from_index(f).expect("a face");
            for j in 0..n {
                for i in 0..n {
                    let Some(c) = shares.cell(shares.first(), face, i, j) else {
                        continue;
                    };
                    if c[LAND] == 0 {
                        continue;
                    }
                    land += 1;
                    let rock: u32 = c[ROCK..FLOOR].iter().map(|&v| u32::from(v)).sum();
                    none += u64::from(rock == 0);
                    let l = f64::from(c[LAND]) / 255.0;
                    land_w += l;
                    deficit_w += l * (1.0 - (f64::from(rock) / 255.0).min(1.0));
                }
            }
        }
        // The record's coded bytes of the five rock planes, and of one plane of the deficit (the land's outcrop outside them) coded
        // the record's way — the three planes an SL6 ask would add (gravel, salt, regolith) split that deficit among them.
        let (mut rock_b, mut deficit_b) = (0usize, 0usize);
        for k in shares.first()..=shares.last() {
            let m = vd_terrain::far_shares::cells_per_edge(lattice.edge, k);
            for f in 0..6u8 {
                let face = Face::from_index(f).expect("a face");
                let cells: Vec<_> = (0..m * m)
                    .map(|x| *shares.cell(k, face, x % m, x / m).expect("a cell"))
                    .collect();
                let mask: Vec<bool> = cells.iter().map(|c| c[LAND] > 0).collect();
                let (w, h) = (m as usize, m as usize);
                for p in ROCK..FLOOR {
                    let q: Vec<i32> = cells.iter().map(|c| i32::from(c[p])).collect();
                    if q.iter().any(|v| *v != 0) {
                        rock_b += vd_terrain::fine::coder::encode_masked(&q, &mask, w, h).map_or(0, |b| b.len());
                    }
                }
                let q: Vec<i32> = cells
                    .iter()
                    .map(|c| {
                        if c[LAND] == 0 {
                            0
                        } else {
                            255 - c[ROCK..FLOOR].iter().map(|&v| i32::from(v)).sum::<i32>().min(255)
                        }
                    })
                    .collect();
                if q.iter().any(|v| *v != 0) {
                    deficit_b += vd_terrain::fine::coder::encode_masked(&q, &mask, w, h).map_or(0, |b| b.len());
                }
            }
        }
        println!(
            "coded: the five rock planes {:.3} MB, one deficit plane {:.3} MB (the whole record {:.3} MB)",
            rock_b as f64 / 1e6,
            deficit_b as f64 / 1e6,
            bytes.as_ref().map_or(0, Vec::len) as f64 / 1e6
        );
        println!(
            "census at level {}: {land} land cells, {none} with no bedrock ({:.2} %); the land's share outside the bedrock planes {:.2} %",
            shares.first(),
            100.0 * none as f64 / land.max(1) as f64,
            100.0 * deficit_w / land_w.max(1e-9)
        );
    }
    // ★ The far canopy (B398 step 4) the far ground's record carries under the far lakes' row.
    let fine_input = vd_terrain::fine::tile::input_word_of(vd_terrain::fine::level::FineLevel::L1, artifact.digest());
    let far = vd_sim::io::Store::get(&store, &vd_sim::stub::built_store::far_lakes_key(fine_input))
        .and_then(|b| vd_terrain::fine::far::decode_far_all(&b, lattice.edge));
    let canopy = far.as_ref().and_then(|(_, _, c)| c.clone());
    println!(
        "far ground record {}, far canopy {}",
        far.is_some(),
        canopy.is_some()
    );
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("a line");
        let f: Vec<&str> = line.trim().split(',').collect();
        if f.len() != 3 {
            continue;
        }
        let face = Face::from_index(f[0].parse().expect("a face")).expect("a face");
        let (i, j): (u32, u32) = (f[1].parse().expect("i"), f[2].parse().expect("j"));
        let node = lattice.index(face, i as i32, j as i32);
        let row = artifact.row(node);
        let wet = row.is_some_and(|r| vd_terrain::substance::is_sea(r) || vd_terrain::substance::is_lake(r));
        print!("{face:?} {i} {j}: row {}", if row.is_none() { "none" } else if wet { "water" } else { "land" });
        for k in shares.first()..=shares.last().min(shares.first() + 3) {
            let c = shares.cell(k, face, i >> k, j >> k);
            match c {
                Some(c) => print!(
                    " | L{k} ({},{}) land {} plants {:?} rock {:?}",
                    i >> k,
                    j >> k,
                    c[LAND],
                    &c[PLANTS..PLANTS + 4],
                    &c[ROCK..FLOOR]
                ),
                None => print!(" | L{k} none"),
            }
        }
        println!();
        if let Some(c) = &canopy {
            print!("    canopy:");
            for k in FIRST_LEVEL..=c.last().min(FIRST_LEVEL + 3) {
                match c.cell(k, face, i >> k, j >> k) {
                    Some(c) => print!(
                        " | L{k} held {} trees {} open {} grass {} shrubs {} nodes {} stems {}",
                        c[HELD],
                        c[TREES],
                        c[TREES + 1],
                        c[TREES + 3],
                        c[TREES + 4],
                        c[NODES],
                        u16::from_le_bytes([c[STEMS], c[STEMS + 1]])
                    ),
                    None => print!(" | L{k} none"),
                }
            }
            println!();
            let u = f64::from(i) + 0.5;
            let v = f64::from(j) + 0.5;
            for span in [1.0, 2.0, 4.0] {
                println!("    texel span {span}: {:?}", c.texel(&lattice, face, (u, v), span).map(|t| (t.trees, t.open, t.grass, t.shrubs)));
            }
        }
    }
}
