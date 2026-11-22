//! ★ WHERE A DIRECTION FALLS ON A BODY'S LATTICE: the node under a unit direction (or a latitude and longitude, degrees) —
//! its face, column and row, its 8 km row's height over the sea — and the 128 m tile that holds it, as `planet_stand valley`
//! names a tile (`F,TX,TY`).
//!
//! `cargo run --release -p vd-bins --example where_node -- WORLD.art LAT LON` or `-- WORLD.art x,y,z`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading turns degrees into a direction; never the game's path"
)]

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let artifact = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    let dir = if args.len() > 2 {
        let (lat, lon): (f64, f64) = (
            args[1].parse().expect("a latitude"),
            args[2].parse().expect("a longitude"),
        );
        let (la, lo) = (lat.to_radians(), lon.to_radians());
        vd_core::glam::DVec3::new(la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin())
    } else {
        let v: Vec<f64> = args[1]
            .split(',')
            .map(|x| x.parse().expect("a coordinate"))
            .collect();
        vd_core::glam::DVec3::new(v[0], v[1], v[2]).normalize()
    };
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let node = vd_bins::drainage_gates::node_under(&lattice, dir);
    let (face, i, j) = lattice.split(node);
    let shift = vd_terrain::fine::level::FineLevel::L1.tile_nodes_shift();
    let row = artifact.rows[node as usize];
    // ★ THE ALLUVIAL FILL round the node (the game's, from the world's record): the node and its eight neighbours.
    if std::env::var("VD_WHERE_FILL").is_ok() {
        let fill = vd_bins::lowland_fill::thickness_from_record(&lattice, &artifact, 8)
            .expect("the record");
        for dj in -1..=1 {
            let line: Vec<String> = (-1..=1)
                .map(|di| {
                    let n = lattice.index(face, i + di, j + dj) as usize;
                    format!("{:6.0} m fill, row {:5} m", fill[n], artifact.rows[n].z_m)
                })
                .collect();
            println!("  {}", line.join(" | "));
        }
    }
    println!(
        "direction {:.6},{:.6},{:.6}: node {node} = ({}, {i}, {j}), its row {} m (the sea {} m); the 128 m tile {},{},{}",
        dir.x,
        dir.y,
        dir.z,
        face.index(),
        row.z_m,
        artifact.sea_m,
        face.index(),
        i >> shift,
        j >> shift
    );
}
