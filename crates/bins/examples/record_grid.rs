//! A bench's reading of the rock record: a block of nodes around one node of a world written with its record
//! (`substance_bench game-solve`), one cell a node — the row's height, the cover's base and each formation from the top
//! (thickness, last pass, system) — to see whether a pattern in the outcrop maps is the record's own.
//!
//! `cargo run --release -p vd-bins --example record_grid -- WORLD.art PLANET FACE I J [RADIUS] [FORMATIONS]`

#![allow(clippy::integer_division, reason = "a bench reading")]

use vd_terrain::artifact::Artifact;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::structure::{ColumnField, Decoded};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, world, planet, face, i, j, rest @ ..] = args.as_slice() else {
        eprintln!("usage: record_grid WORLD.art PLANET FACE I J [RADIUS] [FORMATIONS]");
        std::process::exit(2);
    };
    let radius: i32 = rest.first().and_then(|s| s.parse().ok()).unwrap_or(3);
    let shown: usize = rest.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let planet: u64 = planet.parse().expect("a planet id");
    let artifact: Artifact = vd_bins::artifact_file::read(world).expect("the world reads");
    let body = vd_terrain::home::home_planet();
    assert_eq!(body.seed(), planet, "the home planet only");
    let lattice = MacroLattice::of(&body).expect("a lattice");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let decoded = Decoded::of(&artifact, &lattice, threads).expect("the record");
    let face = vd_seed::bend::Face::ALL[face.parse::<usize>().expect("a face")];
    let (i, j): (i32, i32) = (i.parse().expect("i"), j.parse().expect("j"));
    for jj in (j - radius)..=(j + radius) {
        for line in 0..(2 + shown) {
            let mut out = String::new();
            for ii in (i - radius)..=(i + radius) {
                let node = lattice.index(face, ii, jj);
                let (z, prov, c) = decoded.node(node).expect("a node");
                let cell = match line {
                    0 => format!("({ii},{jj}) z{z} p{prov}"),
                    1 => format!(
                        "base {} n{}",
                        i64::from(c.base_m) - i64::from(z),
                        c.formations.len()
                    ),
                    k => c
                        .formations
                        .iter()
                        .rev()
                        .nth(k - 2)
                        .map_or_else(String::new, |f| {
                            format!("{}m a{} s{:x} {}", f.thick_m, f.age, f.setting, f.share)
                        }),
                };
                out.push_str(&format!("{cell:<24}"));
            }
            println!("{out}");
        }
        println!();
    }
}
