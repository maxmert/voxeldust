//! Speed bench (2026-10-21, the speed work): solve the 128 m tiles a view at the walker's stand reads whole, under the
//! game's own rule (`vd_bins::fine_source::GAME_RULE` on the bedrock view, every lake at its 8 km word), one tile a
//! thread, and print each tile's time and a digest of everything the solve returns — so a faster solve is proven to
//! return the same bytes.
//! `VD_REALM_STORE=<file> cargo run --release -p vd-bins --example fine_bench -- [tiles] [threads] [skip]`

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::fine::l1::{OutletRule, TileKey, solve_l1_levels};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
const HOME: u64 = 4_030_111_653_607_004_909;
/// The walker's stand over the home belt (the speed work's stand, metres in the planet's frame).
const EYE: [f64; 3] = [
    4_016_969.720_116_595,
    -2_658_754.686_390_734_3,
    -4_137_323.174_758_534,
];

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
}

fn main() {
    let arg = |n: usize, default: usize| -> usize {
        std::env::args()
            .nth(n)
            .map_or(default, |s| s.parse().expect("a count"))
    };
    let (tiles, threads, skip) = (arg(1, 4), arg(2, 1).max(1), arg(3, 0));
    let realm = RealmId::Planet(HOME);
    let (rows, _) = vd_bins::home_system_world(UNIVERSE);
    let radius_m = rows
        .iter()
        .find(|r| r.realm == realm)
        .and_then(|r| match r.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => Some(r),
            _ => None,
        })
        .expect("the home planet is round");
    let charter = vd_bins::body_charter(
        UNIVERSE,
        &BTreeSet::from([vd_core::worldgen::HOME_SYSTEM]),
        &BTreeSet::from([vd_core::worldgen::GALAXY]),
        realm,
    )
    .expect("a charter");
    let body = BodyDefinition::from_seed(HOME, radius_m, vd_bins::facts_of_charter(&charter))
        .expect("a ladder");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names a file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let rule = vd_bins::fine_source::GAME_RULE;
    let started = std::time::Instant::now();
    let bed = if rule == OutletRule::Deltas {
        vd_terrain::fine::l1::bedrock_view(&artifact, &lattice)
    } else {
        artifact.clone()
    };
    println!(
        "the bedrock view in {:.0} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    let radial = (EYE[0] * EYE[0] + EYE[1] * EYE[1] + EYE[2] * EYE[2]).sqrt();
    let dir = [EYE[0] / radial, EYE[1] / radial, EYE[2] / radial];
    let drawn = artifact.drawn_range_m(&lattice);
    let named = vd_terrain::artifact::fine_needs_of_head(
        vd_terrain::fine::level::FineLevel::L1,
        &body,
        (drawn.0, drawn.1, artifact.sea_m),
        dir,
        radial,
        vd_core::geometry::drawable_theta_min_rad(),
    );
    let keys: Vec<TileKey> = named
        .iter()
        .skip(skip)
        .take(tiles)
        .map(|&((face, tx, ty), _)| TileKey {
            face: Face::from_index(face).expect("a face"),
            tx: tx as i32,
            ty: ty as i32,
        })
        .collect();
    let none = BTreeMap::new();
    let wall = std::time::Instant::now();
    let mut results: Vec<(usize, f64, u64)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|w| {
                let (body, lattice, bed, keys, none) = (&body, &lattice, &bed, &keys, &none);
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for (k, &key) in keys.iter().enumerate().skip(w).step_by(threads) {
                        let started = std::time::Instant::now();
                        let solved = solve_l1_levels(body, lattice, bed, key, rule, none);
                        let ms = started.elapsed().as_secs_f64() * 1e3;
                        let mut h = 0xcbf2_9ce4_8422_2325_u64;
                        if let Some(t) = &solved {
                            fnv(&mut h, &(t.side as u64).to_le_bytes());
                            for v in &t.quarters {
                                fnv(&mut h, &v.to_le_bytes());
                            }
                            for v in &t.water {
                                fnv(&mut h, &v.to_le_bytes());
                            }
                            for v in &t.river {
                                fnv(&mut h, &v.to_le_bytes());
                            }
                            fnv(&mut h, &t.river_share);
                            for (l, p) in &t.spills {
                                fnv(&mut h, &l.to_le_bytes());
                                fnv(&mut h, &p.to_le_bytes());
                            }
                            for v in &t.deltas {
                                fnv(&mut h, &v.to_le_bytes());
                            }
                            println!(
                                "tile {k} {key:?}: {ms:.0} ms, {} points, passes {:?}, digest {h:016x}",
                                t.points, t.passes
                            );
                        } else {
                            println!("tile {k} {key:?}: {ms:.0} ms, no domain");
                        }
                        out.push((k, ms, h));
                    }
                    out
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("a worker"))
            .collect()
    });
    results.sort_by_key(|r| r.0);
    let wall_s = wall.elapsed().as_secs_f64();
    let mut all = 0xcbf2_9ce4_8422_2325_u64;
    for (_, _, h) in &results {
        fnv(&mut all, &h.to_le_bytes());
    }
    println!(
        "{} tiles on {threads} threads, mean {:.0} ms a tile, wall {wall_s:.1} s, all digest {all:016x}",
        results.len(),
        results.iter().map(|r| r.1).sum::<f64>() / results.len().max(1) as f64,
    );
}
