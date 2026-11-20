//! Two stored worlds' rows compared: how many nodes' heights differ and by how much, the sea of each, and the rows at a
//! stated place (`x,y,z` metres in the planet's frame, a stand's pose).
//!
//! `cargo run --release -p vd-bins --example art_compare -- A.art B.art [x,y,z]`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading prints percentiles in floats; never the game's path"
)]

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = vd_bins::artifact_file::read(&args[0]).expect("A reads");
    let b = vd_bins::artifact_file::read(&args[1]).expect("B reads");
    println!(
        "sea: A {} m, B {} m; rows {} / {}",
        a.sea_m,
        b.sea_m,
        a.rows.len(),
        b.rows.len()
    );
    println!(
        "lakes: A {} records, B {}; equal {}; record tiles A {} B {}",
        a.lakes.len(),
        b.lakes.len(),
        a.lakes == b.lakes,
        a.structure.len(),
        b.structure.len()
    );
    // `VD_FILL_COLUMNS=a.bin,b.bin`: the alluvial fill's bench offline on each world with its column (the shard's own steps).
    if let Ok(cols) = std::env::var("VD_FILL_COLUMNS") {
        let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
        let lattice = body.macro_lattice().expect("a lattice");
        for (label, art, col) in [
            ("A", &a, cols.split(',').next()),
            ("B", &b, cols.split(',').nth(1)),
        ] {
            let Some(col) = col else { continue };
            let t = vd_bins::lowland_fill::thickness_from_column(
                &std::fs::read(col).expect("the column reads"),
            )
            .expect("a column of formations");
            let bed = vd_terrain::fine::l1::bedrock_view(art, &lattice);
            let (_, fill, kept) = vd_bins::lowland_fill::bedrock_of(&lattice, &bed, &t);
            let filled = fill.iter().filter(|&&m| m >= 1.0).count();
            let total: f64 = fill.iter().map(|&m| f64::from(m)).sum::<f64>() * 64e6 / 1e9;
            let mut f: Vec<f32> = fill.iter().copied().filter(|&m| m >= 1.0).collect();
            f.sort_by(f32::total_cmp);
            let q = |p: f64| {
                f.get(((f.len().max(1) - 1) as f64 * p) as usize)
                    .copied()
                    .unwrap_or(0.0)
            };
            println!(
                "fill {label}: filled {filled}, {total:.0} km3, lake nodes {}, kept dry {}; the fill's 50th / 99th / most {:.0} / {:.0} / {:.0} m",
                kept.lake_nodes,
                kept.kept_dry,
                q(0.5),
                q(0.99),
                q(1.0)
            );
        }
    }
    for (label, art) in [("A", &a), ("B", &b)] {
        let mut sizes: Vec<usize> = art.structure.iter().map(Vec::len).collect();
        sizes.sort_unstable();
        let over = |cap: usize| sizes.iter().filter(|&&n| n > cap).count();
        if let Some(&most) = sizes.last() {
            println!(
                "record {label}: {} tiles, over 256 KiB {}, over 512 KiB {}, over 960 KiB {}; the largest {:.2} MB",
                sizes.len(),
                over(256 << 10),
                over(512 << 10),
                over(960 << 10),
                most as f64 / 1e6
            );
        }
    }
    let water = |x: &vd_terrain::artifact::Artifact| {
        x.rows
            .iter()
            .filter(|r| r.water_m != vd_terrain::artifact::DRY_M)
            .count()
    };
    println!("rows with a water word: A {} B {}", water(&a), water(&b));
    let mut d: Vec<i32> = a
        .rows
        .iter()
        .zip(&b.rows)
        .map(|(x, y)| i32::from(y.z_m) - i32::from(x.z_m))
        .collect();
    let differ = d.iter().filter(|&&v| v != 0).count();
    d.sort_unstable();
    let q = |p: f64| d[((d.len() - 1) as f64 * p) as usize];
    println!(
        "heights B − A: {differ} of {} nodes differ; 1st / 50th / 99th percentile {} / {} / {} m; least {} most {}",
        d.len(),
        q(0.01),
        q(0.5),
        q(0.99),
        d[0],
        d[d.len() - 1]
    );
    if let Some(p) = args.get(2) {
        let v: Vec<f64> = p.split(',').map(|x| x.parse().expect("a number")).collect();
        let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
        let lattice = body.macro_lattice().expect("a lattice");
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dir = [v[0] / len, v[1] / len, v[2] / len];
        let face = vd_seed::bend::face_of(dir);
        let (s, t) = vd_seed::bend::face_coords(face, dir);
        let edge = lattice.edge as f64;
        let i = (((s + 1.0) * 0.5 * edge).floor() as i32).clamp(0, lattice.edge as i32 - 1);
        let j = (((t + 1.0) * 0.5 * edge).floor() as i32).clamp(0, lattice.edge as i32 - 1);
        let n = lattice.index(face, i, j) as usize;
        println!(
            "at the place: the eye {:.0} m over the ladder radius; node {n} row A {} m (province {}), B {} m (province {})",
            len - body.ladder().radius_m(),
            a.rows[n].z_m,
            a.rows[n].province,
            b.rows[n].z_m,
            b.rows[n].province
        );
    }
}
