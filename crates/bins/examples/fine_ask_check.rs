//! ★ WHICH 128 m TILES A VIEW IS SERVED (2026-12-14, the orbit's far rungs): for an eye in the home planet's frame, the tiles
//! `vd_terrain::artifact::fine_needs_of_head` names at the 128 m level (the one call the gateway serves by), and for each tile of
//! a list (the client's lacked tiles, `face/tx/ty` a line) whether it is named, its least distance against the widest reach, and
//! its face. No store: the band is given (`--band low,high,sea`, metres).
//!
//! `cargo run --release -p vd-bins --example fine_ask_check -- --eye x,y,z --band low,high,sea --lacked <file>`

use std::collections::BTreeSet;

use vd_seed::bend::Face;
use vd_terrain::fine::level::FineLevel;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let nums = |s: String| -> Vec<f64> {
        s.split(',')
            .map(|v| v.trim().parse().expect("a number"))
            .collect()
    };
    let eye = nums(flag("--eye").expect("--eye x,y,z"));
    let band = nums(flag("--band").expect("--band low,high,sea"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let radial = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    let dir = [eye[0] / radial, eye[1] / radial, eye[2] / radial];
    let pixel = vd_core::geometry::drawable_theta_min_rad();
    let head = (band[0] as i32, band[1] as i32, band[2] as i16);
    let t0 = std::time::Instant::now();
    let named =
        vd_terrain::artifact::fine_needs_of_head(FineLevel::L1, &body, head, dir, radial, pixel);
    let took = t0.elapsed().as_secs_f64() * 1e3;
    let names: BTreeSet<(u8, u32, u32)> = named.iter().map(|&(t, _)| t).collect();
    let mut per_face = [0usize; 6];
    for &(f, _, _) in &names {
        per_face[usize::from(f)] += 1;
    }
    println!(
        "eye {:.0} km from the centre, dir {:?}: {} tiles named in {took:.1} ms, by face {per_face:?} (faces {:?})",
        radial / 1e3,
        dir,
        names.len(),
        Face::ALL
    );
    let tile_nodes = 1u32 << FineLevel::L1.tile_nodes_shift();
    let r = body.radius_m();
    if let Some(path) = flag("--lacked") {
        let text = std::fs::read_to_string(path).expect("the list");
        let (mut hit, mut miss) = (0, 0);
        let mut far = Vec::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let parts: Vec<&str> = line.trim().split('/').collect();
            let face = Face::ALL
                .into_iter()
                .find(|f| format!("{f:?}") == parts[0])
                .expect("a face");
            let tile = (
                face.index(),
                parts[1].parse::<u32>().expect("tx"),
                parts[2].parse::<u32>().expect("ty"),
            );
            let least = vd_terrain::artifact::tile_least_m(&lattice, tile, tile_nodes, dir) * r;
            if names.contains(&tile) {
                hit += 1;
            } else {
                miss += 1;
                far.push((least, line.trim().to_owned()));
            }
        }
        far.sort_by(|a, b| a.0.total_cmp(&b.0));
        // ★ With `--store` (VD_REALM_STORE, the cluster down): each listed tile against the far record's solved tiles.
        if args.iter().any(|a| a == "--store") {
            use vd_sim::io::Store as _;
            let env = vd_bins::process_env();
            let store =
                vd_bins::open_realm_store(&env, vd_core::pose::RealmId::Planet(body.seed()))
                    .expect("the store opens")
                    .expect("VD_REALM_STORE names the body's store file");
            let artifact = vd_bins::artifact_store::read_artifact(
                &store,
                vd_terrain::artifact_world_tag(UNIVERSE),
                &lattice,
            )
            .expect("the rows agree")
            .expect("an artifact");
            let input = vd_terrain::fine::tile::input_word_of(FineLevel::L1, artifact.digest());
            let record = store
                .get(&vd_sim::stub::built_store::far_lakes_key(input))
                .expect("the far record is stored");
            let (_, solved) =
                vd_terrain::fine::far::decode_far(&record, lattice.edge).expect("the record reads");
            let solved = solved.expect("the far ground's form");
            let (mut yes, mut no) = (0, 0);
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let parts: Vec<&str> = line.trim().split('/').collect();
                let face = Face::ALL
                    .into_iter()
                    .find(|f| format!("{f:?}") == parts[0])
                    .expect("a face");
                let key = vd_terrain::fine::l1::TileKey {
                    face,
                    tx: parts[1].parse().expect("tx"),
                    ty: parts[2].parse().expect("ty"),
                };
                if solved.contains(key) {
                    yes += 1;
                } else {
                    no += 1;
                }
            }
            println!(
                "the list against the far record: {yes} solved, {no} never solved (the deep sea); the record {} bytes, {} tiles solved",
                record.len(),
                solved.len()
            );
        }
        println!("the list: {hit} named, {miss} not named");
        for (least, name) in far.iter().take(8) {
            println!("  not named: {name} least {:.0} km", least / 1e3);
        }
        if let Some((least, name)) = far.last() {
            println!(
                "  the farthest not named: {name} least {:.0} km",
                least / 1e3
            );
        }
    }
}
