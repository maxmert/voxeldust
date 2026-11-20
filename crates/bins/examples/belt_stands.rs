//! ★ THE BELT STANDS OF A WORLD: its highest ranges by one rule — the highest 8 km nodes over the sea, each at least `SEP_KM` from
//! every one taken before (great circle), `COUNT` of them — printed as `CRAG <k> <height over the sea m> <x> <y> <z>` (the
//! node's unit direction), for cameras over each world's own belts (B238's renders: a stand picked on one world stands on
//! unrelated ground in another).
//!
//! `cargo run --release -p vd-bins --example belt_stands -- WORLD.art [COUNT] [SEP_KM]`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading picks camera places in floats; never the game's path"
)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    let count: usize = args.get(1).map_or(3, |s| s.parse().expect("a count"));
    let sep_km: f64 = args.get(2).map_or(1_500.0, |s| s.parse().expect("km"));
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let r_km = body.ladder().radius_m() / 1e3;
    let dir = |k: usize| {
        let g = lattice.direction(k as u32).map(|w| w.raw() as f64);
        let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        [g[0] / n, g[1] / n, g[2] / n]
    };
    let mut order: Vec<usize> = (0..a.rows.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(a.rows[k].z_m));
    let mut taken: Vec<[f64; 3]> = Vec::new();
    for k in order {
        if taken.len() == count {
            break;
        }
        let d = dir(k);
        let far = taken.iter().all(|t| {
            let c = (t[0] * d[0] + t[1] * d[1] + t[2] * d[2]).clamp(-1.0, 1.0);
            c.acos() * r_km >= sep_km
        });
        if far {
            println!(
                "CRAG {} {} {} {} {}",
                taken.len(),
                i32::from(a.rows[k].z_m) - i32::from(a.sea_m),
                d[0],
                d[1],
                d[2]
            );
            taken.push(d);
        }
    }
}
