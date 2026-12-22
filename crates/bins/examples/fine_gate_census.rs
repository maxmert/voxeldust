//! ★ THE BODIES THE FINE TILES CANNOT SERVE, COUNTED (ruling B179 Q6: "counted now by a headless census of every round body in
//! THE world, no solve"). A fine level's tiles are cut in the 8 km nodes, so its cells must nest in a node by a power of two
//! (`vd_terrain::fine::l1::cells_per_node_shift`), with its margin a cell or more (`fine::level::LevelGeom`). This reads
//! every planet's and moon's radius, builds its ladder and its node, and asks both levels' own rule; and for every body from
//! 2 048 nodes an edge up it asks its star system's own charters what the body IS (a giant, a rock or ice core under a kept
//! hydrogen envelope, or a rock or ice world), because only the last has ground a player can stand on — of every eighth system,
//! which is some hundred thousand bodies in about a minute; `--all` asks every system. Bench only.
//! `cargo run --release -p vd-bins --example fine_gate_census [-- --all]`

use std::collections::{BTreeMap, BTreeSet};

use vd_core::geometry::Boundary;
use vd_core::look::{BodyCharter, CHARTER_FLAG_SOLID_SURFACE};
use vd_core::pose::RealmId;
use vd_core::worldgen::GALAXY;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::macro_lattice::macro_edge;

/// The radius classes' upper ends, kilometres: under 161.7 the node is not always 2¹³ cells; from 2 048 nodes of 8 192 m an edge
/// (about 10 680) the node must be larger; then two and four Earth radii.
const CLASSES_KM: [f64; 7] = [
    161.7,
    1_000.0,
    6_371.0,
    10_680.0,
    12_742.0,
    25_484.0,
    f64::INFINITY,
];
/// One star system in this many is asked what its large bodies are, unless `--all` stands.
const SYSTEMS_STEP: usize = 8;
/// From this radius a body's charter is asked for (2 048 nodes of 8 192 m an edge), kilometres.
const ASKED_FROM_KM: f64 = 10_680.0;
/// Between the two air weights the taxonomy knows (hydrogen and helium 2.30, nitrogen 28.0), in the charter's 1/256 units.
const ENVELOPE_MU_Q8: u32 = 10 * 256;
/// What a large body is, by its own charter.
const KINDS: [&str; 3] = [
    "giant, no ground",
    "core under a hydrogen envelope",
    "rock or ice world",
];

/// One star system and its large bodies: each one's realm, its radius in kilometres, whether both levels' cells nest.
type Large = (RealmId, Vec<(RealmId, f64, bool)>);

/// The kind of [`KINDS`] a charter tells.
fn kind_of(c: &BodyCharter) -> usize {
    if c.flags & CHARTER_FLAG_SOLID_SURFACE == 0 {
        0
    } else if c.mu_q8.is_some_and(|mu| mu < ENVELOPE_MU_Q8) {
        1
    } else {
        2
    }
}

/// Whether each level's cells nest in the nodes of a body whose face has `n` cells an edge at the one-metre rung.
fn nests(n: u32) -> Option<(u32, [bool; 2])> {
    let edge = macro_edge(n)?;
    let of = |level: FineLevel| {
        let cells = n >> level.rung();
        cells << level.rung() == n
            && (0..20u32)
                .find(|&s| edge << s == cells)
                .and_then(|s| LevelGeom::from_shift(level, s, edge))
                .is_some()
    };
    Some((n / edge, [of(FineLevel::L1), of(FineLevel::L2)]))
}

fn main() {
    let dev = vd_bins::DEV;
    let started = std::time::Instant::now();
    let world = vd_bins::boot_world(dev.universe_seed, dev.move_speed, dev.tick_dt);
    let mut rows = [[0u64; 5]; CLASSES_KM.len()];
    let mut large: BTreeMap<RealmId, Vec<(RealmId, f64, bool)>> = BTreeMap::new();
    let mut sizes: Vec<(f64, u32, u32)> = Vec::new();
    for r in world.regions() {
        let (RealmId::Planet(_), Some(Boundary::Shell { r: radius_m }), Some(parent)) =
            (r.realm, r.look, r.parent)
        else {
            continue;
        };
        let km = radius_m / 1_000.0;
        let class = CLASSES_KM
            .iter()
            .position(|&top| km < top)
            .unwrap_or(CLASSES_KM.len() - 1);
        rows[class][0] += 1;
        let Some(ladder) = vd_seed::ladder::Ladder::for_radius(radius_m, 1, 1) else {
            rows[class][1] += 1;
            continue;
        };
        match nests(ladder.n) {
            None => rows[class][2] += 1,
            Some((node, [l1, l2])) => {
                rows[class][3] += u64::from(!l1);
                rows[class][4] += u64::from(!l2);
                if km >= ASKED_FROM_KM {
                    large
                        .entry(parent)
                        .or_default()
                        .push((r.realm, km, l1 && l2));
                }
                if !(l1 && l2) {
                    sizes.push((km, ladder.n, node));
                }
            }
        }
    }
    println!(
        "THE FINE TILES' GEOMETRIC GATE over THE world ({:.0} s)",
        started.elapsed().as_secs_f64()
    );
    println!(
        "radius under (km) |  bodies | no ladder | no node | 128 m does not nest | 16 m does not nest"
    );
    let mut all = [0u64; 5];
    for (top, row) in CLASSES_KM.iter().zip(&rows) {
        println!(
            "{top:>17.1} | {:>7} | {:>9} | {:>7} | {:>19} | {:>18}",
            row[0], row[1], row[2], row[3], row[4]
        );
        for (a, b) in all.iter_mut().zip(row) {
            *a += b;
        }
    }
    println!(
        "              all | {:>7} | {:>9} | {:>7} | {:>19} | {:>18}",
        all[0], all[1], all[2], all[3], all[4]
    );
    sizes.sort_by(|a, b| a.0.total_cmp(&b.0));
    for i in 0..10usize.min(sizes.len()) {
        let (km, n, node) = sizes[i * (sizes.len() - 1) / 9];
        println!("  e.g. {km:.1} km: a face of {n} cells, nodes of {node} m");
    }
    // The home system's own, by name: the ones a player meets first.
    let home = RealmId::System(vd_bins::HOME_SYSTEM);
    if let Some(bodies) = large.get(&home) {
        println!("THE HOME SYSTEM'S LARGE BODIES");
        for (realm, km, _) in bodies {
            let one = (home, vec![(*realm, *km, false)]);
            let kind = kinds_of_system(&one)
                .first()
                .map_or("no charter", |f| KINDS[f.0]);
            println!("  {realm:?}: {km:.0} km, {kind}");
        }
    }
    // What each of the large ones IS, by its star system's own charters: one ask a system, on every core.
    let asked = std::time::Instant::now();
    let step = if std::env::args().any(|a| a == "--all") {
        1
    } else {
        SYSTEMS_STEP
    };
    let systems: Vec<Large> = large.into_iter().step_by(step).collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let found: Vec<(usize, f64, bool)> = std::thread::scope(|scope| {
        let parts: Vec<_> = systems
            .chunks(systems.len().div_ceil(threads).max(1))
            .map(|part| scope.spawn(move || part.iter().flat_map(kinds_of_system).collect()))
            .collect();
        parts
            .into_iter()
            .flat_map(|p: std::thread::ScopedJoinHandle<'_, Vec<_>>| p.join().expect("a reader"))
            .collect()
    });
    println!(
        "WHAT THE BODIES FROM {ASKED_FROM_KM:.0} km UP ARE (one system in {step}: {} systems, {:.0} s)",
        systems.len(),
        asked.elapsed().as_secs_f64()
    );
    println!(
        "  kind                           |  bodies | do not nest | radius, km: median, 99 %, largest"
    );
    for (kind, name) in KINDS.iter().enumerate() {
        let mut km: Vec<f64> = found.iter().filter(|f| f.0 == kind).map(|f| f.1).collect();
        km.sort_by(f64::total_cmp);
        let at = |share: f64| {
            let last = km.len().saturating_sub(1) as f64;
            km.get((last * share) as usize).copied().unwrap_or(0.0)
        };
        println!(
            "  {name:<30} | {:>7} | {:>11} | {:>8.0} {:>8.0} {:>8.0}",
            km.len(),
            found.iter().filter(|f| f.0 == kind && !f.2).count(),
            at(0.5),
            at(0.99),
            at(1.0)
        );
    }
}

/// Every large body of one star system: its kind of [`KINDS`], its radius in kilometres and whether the fine tiles' cells nest.
fn kinds_of_system((system, bodies): &Large) -> Vec<(usize, f64, bool)> {
    let config =
        vd_physics::worldgen::UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let charters: BTreeMap<RealmId, BodyCharter> = vd_physics::worldgen::charters_of_children(
        vd_bins::DEV.universe_seed,
        &config,
        &BTreeSet::from([*system]),
        &BTreeSet::from([GALAXY]),
        *system,
    )
    .into_iter()
    .collect();
    bodies
        .iter()
        .filter_map(|(realm, km, nests)| Some((kind_of(charters.get(realm)?), *km, *nests)))
        .collect()
}
