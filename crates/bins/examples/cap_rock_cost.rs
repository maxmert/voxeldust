//! ★ WHAT RETIRING THE CAP-ROCK BENCH MOVES (ruling B247 item 2; B202's "Retire it everywhere", owed): every pin the column
//! rule's terrace reaches, computed twice in one process — the game's bench, and the bench retired
//! (`vd_terrain::body::set_cap_rock_retired_bench`) — against the committed tables: the cell table
//! (`crates/terrain/tests/golden_home.txt`), the mesh table (`golden_home_mesh.txt`, its surface rows) and the world
//! identity's measured half (`vd_terrain::home::HOME_IDENTITY_MEASURED`, the eight self-check chunks on the recipe alone and
//! on the golden fields). Bench only: nothing is written, no table re-recorded.
//!
//! `cargo run --release -p vd-bins --example cap_rock_cost`

use vd_seed::bend::Face;
use vd_terrain::chunk::{CHUNK_EDGE, ChunkKey, column_field, generate_in};
use vd_terrain::digest::{digest_of, golden_self_check, mesh_digest, surface_chunk_z};
use vd_terrain::home::home_planet;

const COLUMNS_PER_FACE: usize = 15;

/// The pin tests' own seventy-two columns a rung (`crates/terrain/tests/terrain_pin.rs`, copied: a test's helper is not
/// reachable from an example).
fn column_keys(chunks: i32, last: i32) -> Vec<(Face, i32, i32)> {
    let mut keys = Vec::new();
    for (f, face) in Face::ALL.iter().enumerate() {
        let f = f as i32;
        let mut candidates = Vec::new();
        for i in 1..=10 {
            candidates.push((
                (i * 7_919 + f * 104_729) % chunks,
                (i * 15_485_863 + f * 32_452_843) % chunks,
            ));
        }
        candidates.push((0, 0));
        candidates.push((chunks - 1, 0));
        candidates.push((last, 0));
        candidates.push((0, last));
        candidates.push((last, last));
        let mut seen = std::collections::BTreeSet::new();
        for (x, y) in candidates {
            if seen.insert((x, y)) {
                keys.push((*face, x, y));
            }
        }
    }
    assert!(keys.len() <= 6 * COLUMNS_PER_FACE);
    keys
}

/// The cell table's lines and the mesh table's surface rows, in the pin tests' order.
fn tables() -> (Vec<String>, Vec<String>) {
    let body = home_planet();
    let (mut cells, mut meshes) = (Vec::new(), Vec::new());
    for rung in 0..body.ladder().rungs {
        let chunks = (body.ladder().cells_per_edge(rung) as i32 / CHUNK_EDGE as i32).max(1);
        let top = (body.ladder().cells_in_band(rung) as i32 - 1) / CHUNK_EDGE as i32;
        let last = (body.ladder().cells_per_edge(rung) as i32 - 1) / CHUNK_EDGE as i32;
        for (face, x, y) in column_keys(chunks, last) {
            let column = column_field(&body, None, face, rung, x, y).expect("a column");
            let zs = surface_chunk_z(&body, face, rung, x, y);
            for z in [(zs - 2).max(0), zs, (zs + 2).min(top)] {
                let d = digest_of(&generate_in(&body, &column, z).expect("a chunk"));
                cells.push(format!(
                    "{} {rung} {x} {y} {z} {:016x} {:016x}",
                    face as u8, d.0[0], d.0[1]
                ));
            }
            let key = ChunkKey {
                face,
                rung,
                x,
                y,
                z: zs,
            };
            let samples = vd_terrain::lattice::sample_box(&body, None, key).expect("a box");
            let d = mesh_digest(&vd_terrain::extract::extract(&samples));
            meshes.push(format!(
                "{} {rung} {x} {y} {zs} {:016x} {:016x}",
                face as u8, d.0[0], d.0[1]
            ));
        }
    }
    (cells, meshes)
}

/// How many of `computed` differ from the committed table's lines of the same order, by rung.
fn differing(
    committed: &str,
    computed: &[String],
) -> (usize, std::collections::BTreeMap<u8, usize>) {
    let lines: Vec<&str> = committed.lines().filter(|l| !l.is_empty()).collect();
    let mut by_rung = std::collections::BTreeMap::new();
    let mut n = 0;
    for (c, l) in lines.iter().zip(computed) {
        if *c != l.as_str() {
            n += 1;
            let rung: u8 = l
                .split(' ')
                .nth(1)
                .and_then(|r| r.parse().ok())
                .unwrap_or(255);
            *by_rung.entry(rung).or_insert(0) += 1;
        }
    }
    (n, by_rung)
}

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../terrain/tests/");
    let cells_committed =
        std::fs::read_to_string(format!("{root}golden_home.txt")).expect("the cell table");
    let mesh_committed =
        std::fs::read_to_string(format!("{root}golden_home_mesh.txt")).expect("the mesh table");
    let body = home_planet();
    for retired in [false, true] {
        vd_terrain::body::set_cap_rock_retired_bench(retired);
        let started = std::time::Instant::now();
        let (cells, meshes) = tables();
        let (nc, rc) = differing(&cells_committed, &cells);
        let (nm, rm) = differing(&mesh_committed, &meshes);
        let measured = golden_self_check(&body, None);
        let fields = vd_terrain::home::home_golden_fields();
        let pinned = golden_self_check(&body, Some(&fields));
        println!(
            "   the world identity's measured half on the golden fields {pinned:x?} (pinned {:x}: {})",
            vd_terrain::home::HOME_IDENTITY_MEASURED,
            if pinned == Some(vd_terrain::home::HOME_IDENTITY_MEASURED) {
                "holds"
            } else {
                "MOVES"
            }
        );
        println!(
            "cap-rock bench {}: cell table {nc} of {} lines differ {rc:?}; mesh table {nm} of {} surface rows differ {rm:?}; \
             the self-check on the recipe alone {measured:x?} ({:.1} s)",
            if retired { "RETIRED" } else { "as today" },
            cells.len(),
            meshes.len(),
            started.elapsed().as_secs_f64()
        );
        println!(
            "   the strength at rungs 0..6: {:?}",
            (0..6u8)
                .map(|r| (body.terrace_strength(r) * 1000.0).round() / 1000.0)
                .collect::<Vec<_>>()
        );
    }
}
