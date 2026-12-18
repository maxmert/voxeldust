//! ★ THE ROCKS' READER'S SPEED (B395): `RockFields::at` and `cell_clasts` over every rung-0 cell of a rocks tile's worth of cells
//! on a synthetic field (half its cells under cover, a channel share on some), timed — the client's rock workers run them for
//! every cell round the eye.
//!
//! `cargo run --release -p vd-terrain --example rocks_speed -- [CELLS]`

use std::time::Instant;

use vd_terrain::gf::Gf;
use vd_terrain::plants::rocks::{RockField, RockFields, cell_clasts};

fn main() {
    let cells: i64 = std::env::args()
        .nth(1)
        .map_or(409_600, |v| v.parse().expect("a count"));
    let side = 512u32;
    let n = (side * side) as usize;
    let f = RockField {
        side,
        cover: (0..n)
            .map(|i| if i % 2 == 0 { (i % 251) as u8 } else { 0 })
            .collect(),
        kind: (0..n).map(|i| (i % 5) as u8).collect(),
        river: (0..n).map(|i| if i % 7 == 0 { 90 } else { 0 }).collect(),
        dc_mm: (0..n).map(|i| (i % 2_000) as u16).collect(),
    };
    let get = |tx: i32, ty: i32| (tx == 0 && ty == 0).then_some(&f);
    let fields = RockFields {
        side: i64::from(side),
        cell0: 16,
        face: vd_seed::bend::Face::from_index(3).expect("a face"),
        get: &get,
    };
    let side0 = i64::from(side) * 16 - 32;
    let t = Instant::now();
    let mut read = 0usize;
    for c in 0..cells {
        let (i, j) = (16 + c % side0, 16 + (c / side0) % side0);
        if fields.at((i, j)).is_some() {
            read += 1;
        }
    }
    let at_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut clasts = 0usize;
    for c in 0..cells {
        let (i, j) = (16 + c % side0, 16 + (c / side0) % side0);
        if let Some(v) = fields.at((i, j)) {
            clasts += cell_clasts((3, i, j), Gf::ONE, v, Gf::from_f64(0.05)).len();
        }
    }
    let all_s = t.elapsed().as_secs_f64();
    println!(
        "{cells} cells: the reading {:.3} s ({:.2} µs a cell, {read} read); with the clasts {:.3} s ({:.2} µs a cell, {clasts} clasts)",
        at_s,
        at_s * 1e6 / cells as f64,
        all_s,
        all_s * 1e6 / cells as f64
    );
}
