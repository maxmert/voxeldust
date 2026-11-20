//! ★ S3's PROBE (ruling B260's plan): how many stretches each fine point's resolved column holds, at a 128 m tile's points
//! over a world with the rock record — the length of the contact rule's walk and of each read — and what the columns cost
//! to build.
//!
//! `cargo run --release -p vd-bins --example s3_probe -- WORLD.art PLANET F,TX,TY`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading prints percentiles in floats; never the game's path"
)]

use std::time::Instant;

use vd_terrain::fine::l1::{L1_RUNG, TileKey, domain};
use vd_terrain::fine::rock::point_columns;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let world = args.first().expect("WORLD.art");
    let _planet: u64 = args.get(1).expect("PLANET").parse().expect("a seed");
    let tile: Vec<i32> = args
        .get(2)
        .expect("F,TX,TY")
        .split(',')
        .map(|x| x.parse().expect("an integer"))
        .collect();
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let artifact = vd_bins::artifact_file::read(world).expect("the world reads");
    let key = TileKey {
        face: vd_seed::bend::Face::from_index(tile[0] as u8).expect("a face"),
        tx: tile[1],
        ty: tile[2],
    };
    let t = Instant::now();
    let d = domain(&body, &lattice, &artifact, L1_RUNG, key).expect("a domain");
    let domain_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let cols =
        point_columns(&body, &lattice, &artifact, L1_RUNG, &d.cells).expect("the record's columns");
    let cols_s = t.elapsed().as_secs_f64();
    let mut counts: Vec<usize> = cols.iter().map(|c| c.segments.len()).collect();
    counts.sort_unstable();
    let q = |p: f64| counts[((counts.len() - 1) as f64 * p) as usize];
    // The thin stretches: how many under 2, 8 and 16 m.
    let mut thick: Vec<f64> = Vec::new();
    for c in &cols {
        let mut base = c.cover_base.to_f64();
        for s in &c.segments {
            thick.push(s.top.to_f64() - base);
            base = s.top.to_f64();
        }
    }
    let under = |m: f64| {
        thick.iter().filter(|&&t| t < m).count() as f64 / thick.len().max(1) as f64 * 100.0
    };
    println!(
        "{} points (domain {domain_s:.1} s, columns {cols_s:.1} s); stretches a point at the 50th / 90th / 99th / 100th \
         percentile {} / {} / {} / {}; of {} stretches {:.1} % under 2 m, {:.1} % under 8 m, {:.1} % under 16 m",
        cols.len(),
        q(0.5),
        q(0.9),
        q(0.99),
        q(1.0),
        thick.len(),
        under(2.0),
        under(8.0),
        under(16.0)
    );
}
