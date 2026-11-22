//! The rock record's tiles by size: the largest tiles' formations a node, the formations that round to nought metres, and
//! each stream's share of the block. `cargo run --release -p vd-bins --example record_census -- WORLD.art [N]`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading prints shares in floats; never the game's path"
)]

use vd_terrain::artifact::{TILE_EDGE, tile_width};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    let top: usize = args.get(1).map_or(8, |s| s.parse().expect("a count"));
    let per = a.tiles_per_edge();
    let total: usize = a.structure.iter().map(Vec::len).sum();
    println!(
        "the record: {} tiles, {:.1} MB",
        a.structure.len(),
        total as f64 / 1e6
    );
    let mut order: Vec<usize> = (0..a.structure.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(a.structure[k].len()));
    let (mut zero_all, mut all) = (0usize, 0usize);
    for (rank, &k) in order.iter().enumerate() {
        let face = (k as u32) / (per * per);
        let ty = (k as u32 % (per * per)) / per;
        let tx = k as u32 % per;
        let f = vd_seed::bend::Face::from_index(face as u8).expect("a face");
        let tile = a.tile(f, tx, ty);
        let (w, h) = (
            tile_width(a.edge, tx) as usize,
            tile_width(a.edge, ty) as usize,
        );
        let z: Vec<i16> = tile.rows.iter().map(|r| r.z_m).collect();
        let cols = vd_terrain::structure::decode_tile(&tile.structure, &z, w, h)
            .expect("the block decodes");
        let n: Vec<usize> = cols.iter().map(|c| c.formations.len()).collect();
        let zero = cols
            .iter()
            .flat_map(|c| &c.formations)
            .filter(|f| f.thick_m == 0)
            .count();
        let forms: usize = n.iter().sum();
        zero_all += zero;
        all += forms;
        if rank < top {
            let mut s = n.clone();
            s.sort_unstable();
            let sea = tile
                .rows
                .iter()
                .filter(|r| i32::from(r.z_m) < i32::from(a.sea_m))
                .count();
            println!(
                "tile ({face}, {tx}, {ty}): {:.2} MB; formations a node median {} / most {}; {forms} formations, {zero} of nought metres \
                 ({:.0} %); nodes under the sea {sea} of {}",
                a.structure[k].len() as f64 / 1e6,
                s[s.len() / 2],
                s[s.len() - 1],
                100.0 * zero as f64 / forms.max(1) as f64,
                w * h
            );
        }
    }
    // `VD_POSES=FILE`: each pose's tile and its distance to the tiles past the frame cap (km over the ground).
    if let Ok(path) = std::env::var("VD_POSES") {
        let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
        let lattice = body.macro_lattice().expect("a lattice");
        let r = body.ladder().radius_m();
        let centre = |k: usize| {
            let face =
                vd_seed::bend::Face::from_index(((k as u32) / (per * per)) as u8).expect("a face");
            let ty = (k as u32 % (per * per)) / per;
            let tx = k as u32 % per;
            let i = (tx * TILE_EDGE + tile_width(a.edge, tx) / 2).min(a.edge - 1);
            let j = (ty * TILE_EDGE + tile_width(a.edge, ty) / 2).min(a.edge - 1);
            let g = lattice
                .direction(lattice.index(face, i as i32, j as i32))
                .map(|w| w.raw() as f64);
            let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            [g[0] / n, g[1] / n, g[2] / n]
        };
        for &k in order.iter().take(3) {
            let c = centre(k);
            let r_m = body.ladder().radius_m();
            println!(
                "TILE_CENTRE {k} {},{},{}",
                c[0] * r_m,
                c[1] * r_m,
                c[2] * r_m
            );
        }
        let big: Vec<(usize, [f64; 3])> = order
            .iter()
            .take_while(|&&k| a.structure[k].len() > 1_000_000)
            .map(|&k| (k, centre(k)))
            .collect();
        for entry in std::fs::read_to_string(&path)
            .expect("the poses read")
            .split(';')
        {
            let Some((acct, rest)) = entry.split_once('=') else {
                continue;
            };
            let Some(pos) = rest
                .split_once(':')
                .and_then(|(_, p)| p.split_once('@'))
                .map(|(p, _)| p)
            else {
                continue;
            };
            let v: Vec<f64> = pos
                .split(',')
                .map(|x| x.trim().parse().expect("a number"))
                .collect();
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let d = [v[0] / len, v[1] / len, v[2] / len];
            let near = big
                .iter()
                .map(|&(k, c)| {
                    let dot = (d[0] * c[0] + d[1] * c[1] + d[2] * c[2]).clamp(-1.0, 1.0);
                    (dot.acos() * r / 1e3, k)
                })
                .min_by(|x, y| x.0.total_cmp(&y.0));
            println!(
                "pose {acct}: {:.0} m over the ladder radius; the nearest tile past the cap {:?}",
                len - r,
                near.map(|(km, k)| (format!("{km:.0} km"), k))
            );
        }
    }
    println!(
        "planet-wide: {all} formations, {zero_all} of nought metres ({:.1} %); TILE_EDGE {TILE_EDGE}",
        100.0 * zero_all as f64 / all.max(1) as f64
    );
}
