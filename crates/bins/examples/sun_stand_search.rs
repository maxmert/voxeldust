//! ★ A STAND BY THE SUN (2026-11-04, the near-eye relief's low-sun pair): the land nodes of a stored world (`.art`, written by
//! `planet_stand store-get`) where the star stands a given elevation over the horizon, for a stated direction to the star in
//! the body's frame (a capture's `terrain_stamp.star.direction_body`, the same at every login of a cluster). A READ-ONLY
//! reading: it prints the nodes, their height over the sea and their direction, nearest the stated elevation first.
//!
//! `cargo run --release -p vd-bins --example sun_stand_search -- WORLD.art SX,SY,SZ ELEVATION_DEG [COUNT] [FLAT_M]`
//!
//! `FLAT_M` keeps only the nodes whose eight neighbours stand within that many metres of them (a plain on the 8 km rows: a
//! low sun lights it at a graze instead of leaving it in a slope's own shadow). A lake's or the sea's node, or one under
//! [`WARM_K`] (snow's ground, not soil's), is never named.

/// The coldest node named: five kelvin over freezing, so the ground there is soil or rock, never lying snow.
const WARM_K: f64 = 278.15;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "WORLD.art SX,SY,SZ ELEVATION_DEG [COUNT]");
    let s: Vec<f64> = args[1]
        .split(',')
        .map(|v| v.trim().parse().expect("a number"))
        .collect();
    let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    let sun = [s[0] / len, s[1] / len, s[2] / len];
    let want: f64 = args[2].parse().expect("degrees");
    let count: usize = args.get(3).map_or(12, |c| c.parse().expect("a count"));
    let flat_m: i32 = args.get(4).map_or(i32::MAX, |f| f.parse().expect("metres"));
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let a = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    assert_eq!(
        a.rows.len(),
        lattice.node_count(),
        "the world is this body's"
    );
    let mut found: Vec<(f64, u32, i16, [f64; 3])> = Vec::new();
    for node in 0..lattice.node_count() as u32 {
        let row = a.rows[node as usize];
        let over = i32::from(row.z_m) - i32::from(a.sea_m);
        if !(30..=1500).contains(&over)
            || vd_terrain::substance::is_lake(row)
            || vd_terrain::substance::is_sea(row)
            || vd_terrain::substance::temperature_k(row).to_f64() < WARM_K
        {
            continue;
        }
        let flat = lattice.neighbours(node).iter().all(|&n| {
            n != vd_terrain::macro_lattice::NO_NODE
                && (i32::from(a.rows[n as usize].z_m) - i32::from(row.z_m)).abs() <= flat_m
        });
        if !flat {
            continue;
        }
        let d = lattice.direction(node).map(|g| g.raw() as f64);
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let d = [d[0] / l, d[1] / l, d[2] / l];
        let e = (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2])
            .asin()
            .to_degrees();
        if (e - want).abs() < 0.5 {
            found.push(((e - want).abs(), node, over as i16, d));
        }
    }
    found.sort_by(|x, y| x.0.total_cmp(&y.0));
    println!(
        "sun_stand_search: {} land nodes within half a degree of {want}°",
        found.len()
    );
    for (de, node, over, d) in found.iter().take(count) {
        println!(
            "  node {node}: {over} m over the sea, the star {:.2}° up, direction [{:.6}, {:.6}, {:.6}]",
            (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2])
                .asin()
                .to_degrees()
                + de * 0.0,
            d[0],
            d[1],
            d[2]
        );
    }
}
