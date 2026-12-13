//! ★ THE TREES' LAW'S SPEED (P0 of the plants' design, rulings B385–B389): today's `forest::trees_in` on one uniform old-growth
//! stand over a block of the trees' level, clumped and not, timed — a profiler's target (no world, no store, no Bevy).
//!
//! `cargo run --release -p vd-terrain --example trees_in_speed -- [CELLS] [ROUNDS]` (unclumped, clumped, then clumped by the
//! record's exact sums)

use std::time::Instant;

use vd_terrain::forest::{
    self, BOREAL_EVERGREEN_BIT, COOL_TEMPERATE_CONIFER_BIT, Edge, trees_in, trees_in_exact,
};
use vd_terrain::gf::Gf;
use vd_terrain::substance::PlantClimate;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cells: i32 = args.first().map_or(256, |v| v.parse().expect("a count"));
    let rounds: usize = args.get(1).map_or(1, |v| v.parse().expect("a count"));
    let n = 1u32 << 22;
    let radius = Gf::from_f64(f64::from(n) * 2.0 * 2.0 / std::f64::consts::PI);
    let level =
        vd_terrain::fine::points::Level::new(42, forest::TREE_LEVEL_ID, n).expect("a level");
    let climate = PlantClimate {
        tc_c: Gf::from_f64(-12.0),
        tw_c: Gf::from_f64(14.0),
        gdd0: Gf::from_f64(1_500.0),
        gdd5: Gf::from_f64(900.0),
        trees: true,
    };
    let s = forest::stand(
        Gf::from_f64(0.8),
        (&climate, COOL_TEMPERATE_CONIFER_BIT | BOREAL_EVERGREEN_BIT),
        Gf::from_f64(0.8),
        (Gf::from_f64(700.0), Gf::from_f64(8.0)),
    )
    .expect("a stand");
    let face = vd_seed::bend::Face::from_index(2).expect("a face");
    let (i0, j0) = (1_000_000, 2_000_000);
    // (`exact` the shard's record's sums, B388: `forest::trees_in_exact`.)
    for (clump, exact) in [(false, false), (true, false), (true, true)] {
        for _ in 0..rounds {
            let mut stands = |_c: vd_terrain::fine::points::CellId| {
                [
                    (Some(s), Gf::ONE),
                    (None, Gf::ZERO),
                    (None, Gf::ZERO),
                    (None, Gf::ZERO),
                ]
            };
            let mut local = |_d: [Gf; 3]| Gf::ONE;
            let t = Instant::now();
            let place = if exact { trees_in_exact } else { trees_in };
            let trees = place(
                (&level, radius),
                face,
                (i0, i0 + cells, j0, j0 + cells),
                &mut stands,
                (&mut local, Edge::Nodes),
                clump,
            );
            let dt = t.elapsed().as_secs_f64();
            println!(
                "clump {clump} exact {exact}: {cells}² cells, {} trees, {dt:.2} s ({:.1} µs a cell)",
                trees.len(),
                dt * 1e6 / f64::from(cells * cells)
            );
        }
    }
}
