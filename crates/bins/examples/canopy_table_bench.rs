//! ★ THE CANOPY LAW TABULATED AGAINST THE LAW AT EVERY CELL (ruling B379, the owner: "Tabulate + ahead"). A bench only: nothing
//! is solved and nothing is written — the home planet's stored world (its rows, its climate record) and its finished 16 m tiles
//! are read back with the cluster DOWN and handed to the client's own receiver, and the client's own canopy plane
//! (`vd_client::ecotone::Field::canopy_plane_cells`) is built twice on each tile: by the law at every cell
//! (`PlaneLaw::Exact`, today's before B379) and from each node's table (`PlaneLaw::Table`).
//!
//! For each tile and part (the trees, the open green, the herbs, the grass, the shrubs, the shrubs' height × share, the wet
//! marks, the bare rock, and THE CROWNS — trees and shrubs together, what the ground's canopy word draws) it prints the largest
//! and the mean absolute difference over the held cells, and over the means of 2 × 2 and 16 × 16 cells (what the plane's
//! coarser levels and a far texel read); the build's time each way (the tile's run-on, capacity and soil planes built once
//! before, as the store keeps them). The plane's bytes are 1/255 a step (0.0039): a difference under half of it is not drawn.
//!
//! THE TILES: `--tiles f:tx:ty,…`, or a screen of the stored tiles (`--screen N`, 24 by default, spread over the store's list)
//! by the table at the game's step, and from it the most forested, the most shrubby, a savanna (trees 2–25 %, the most grass)
//! and the steepest in its air (the most relief).
//!
//! `VD_REALM_STORE=<the home planet's store file, the cluster down> cargo run --release -p vd-bins --example canopy_table_bench
//! -- [--tiles f:tx:ty,…] [--screen N] [--rounds N]`
//!
//! `--rounds N` builds each way N times and prints the fastest (the machine's other work aside).

use std::collections::BTreeSet;
use std::time::Instant;

use vd_client::artifact_book::ArtifactReceiver;
use vd_client::ecotone::{Field, PLANE_PART_NAMES, PLANE_PARTS, PlaneCells, PlaneLaw};
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::{input_word_of, water_range_record};
use vd_terrain::substance::SubstanceWords;
use vd_wire::channels::BulkMsg;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The columns: the plane's parts, then the crowns (trees + shrubs).
const COLS: usize = PLANE_PARTS + 1;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let rounds: usize = flag("--rounds").map_or(1, |v| v.parse().expect("a count"));
    let screen: usize = flag("--screen").map_or(24, |v| v.parse().expect("a count"));
    let named: Option<Vec<TileKey>> = flag("--tiles").map(|v| {
        v.split(',')
            .map(|t| {
                let p: Vec<i32> = t.split(':').map(|x| x.parse().expect("f:tx:ty")).collect();
                TileKey {
                    face: Face::from_index(p[0] as u8).expect("a face"),
                    tx: p[1],
                    ty: p[2],
                }
            })
            .collect()
    });

    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let realm = RealmId::Planet(body.seed());
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let wind = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .expect("the climate record is stored");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");

    // ---- the client's receiver: the head, the pyramid, the rows, the climate record --------------------------------------
    let mut rx = ArtifactReceiver::default();
    let drawn = artifact.drawn_range_m(&lattice);
    rx.accept(BulkMsg::ArtifactHead {
        realm,
        world_tag: 0,
        version: artifact.version,
        edge: artifact.edge,
        digest: artifact.digest(),
        tiles_per_edge: artifact.tiles_per_edge(),
        levels: artifact.pyramid.len() as u32,
        sea_m: artifact.sea_m,
        coast_parts: 0,
        low_m: drawn.0,
        high_m: drawn.1,
        wind_parts: 1,
        records: false,
    });
    for (k, level) in artifact.pyramid.iter().enumerate().rev() {
        rx.accept(BulkMsg::ArtifactPyramid {
            realm,
            level: k as u32 + 1,
            part: 0,
            parts: 1,
            z_m: level.clone(),
            water_m: Vec::new(),
        });
    }
    for face in Face::ALL {
        for tx in 0..artifact.tiles_per_edge() {
            for ty in 0..artifact.tiles_per_edge() {
                rx.accept(BulkMsg::ArtifactTile {
                    realm,
                    face: face.index(),
                    tx,
                    ty,
                    rows: artifact.tile(face, tx, ty).to_bytes(),
                });
            }
        }
    }
    rx.accept(BulkMsg::ArtifactWind {
        realm,
        part: 0,
        parts: 1,
        bytes: wind.to_bytes(),
    });

    // ---- the stored 16 m tiles ---------------------------------------------------------------------------------------------
    let level = FineLevel::L2;
    let input = input_word_of(level, artifact.digest());
    let stored = stored_tiles(&store, input, level);
    println!(
        "THE CANOPY LAW TABULATED (ruling B379): {} finished 16 m tiles stored under the world's input word {input:#x}",
        stored.len(),
    );
    let candidates: Vec<TileKey> = match &named {
        Some(t) => t.clone(),
        None => {
            let every = (stored.len() / screen.max(1)).max(1);
            stored.iter().copied().step_by(every).take(screen).collect()
        }
    };
    let mut held: BTreeSet<TileKey> = BTreeSet::new();
    for key in &candidates {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let k = TileKey {
                    face: key.face,
                    tx: key.tx + dx,
                    ty: key.ty + dy,
                };
                if stored.binary_search(&k).is_ok() && held.insert(k) {
                    load(&mut rx, &store, realm, (level, input), k);
                }
            }
        }
    }
    let book = rx.book();
    let cache = book.get(realm).expect("the receiver holds the artifact");
    println!(
        "held: {} 16 m tiles ({} candidates and their neighbours)",
        cache.finer().map_or(0, |b| b.len()),
        candidates.len()
    );
    vd_client::ecotone::set_charter(realm, vd_client::surface::charter_words(&charter));
    let words = SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..SubstanceWords::of(&vd_client::surface::charter_words(&charter))
    };
    let field = || Field::new(&body, cache, realm, &lattice, words).expect("the laws read");
    let game = PlaneLaw::Table;

    // ---- the screen ----------------------------------------------------------------------------------------------------------
    let tiles: Vec<(String, TileKey)> = if named.is_some() {
        candidates
            .iter()
            .map(|k| ("named".to_owned(), *k))
            .collect()
    } else {
        let mut read: Vec<(TileKey, [f64; COLS], f64)> = Vec::new();
        for &key in &candidates {
            let started = Instant::now();
            let Some(p) = field().canopy_plane_cells(key.face, (key.tx, key.ty), game) else {
                continue;
            };
            let m = means(&p);
            let relief = relief_of(cache.finer().expect("a 16 m book"), key);
            println!(
                "screen {:?} {} {}: {:.1} s (cold) trees {:.3} shrubs {:.3} grass {:.3} bare {:.3} relief {relief:.0} m",
                key.face,
                key.tx,
                key.ty,
                started.elapsed().as_secs_f64(),
                m[0],
                m[4],
                m[3],
                m[8]
            );
            read.push((key, m, relief));
        }
        let pick = |name: &str, f: &dyn Fn(&(TileKey, [f64; COLS], f64)) -> f64| {
            read.iter()
                .max_by(|a, b| f(a).total_cmp(&f(b)))
                .map(|r| (name.to_owned(), r.0))
        };
        let mut out: Vec<(String, TileKey)> = Vec::new();
        for (name, key) in [
            pick("forest", &|r| r.1[0]),
            pick("shrubs", &|r| r.1[4]),
            pick("savanna", &|r| {
                if (0.02..0.25).contains(&r.1[0]) {
                    r.1[3]
                } else {
                    -1.0
                }
            }),
            pick("relief", &|r| r.2),
        ]
        .into_iter()
        .flatten()
        {
            if !out.iter().any(|(_, k)| *k == key) {
                out.push((name, key));
            }
        }
        out
    };

    // ---- the comparison ------------------------------------------------------------------------------------------------------
    let mut worst = [[0.0f64; 6]; COLS];
    let (mut all_exact, mut all_table) = (0.0, 0.0);
    let fastest = |law: PlaneLaw, key: TileKey| -> (Option<PlaneCells>, f64) {
        let mut best = (None, f64::INFINITY);
        for _ in 0..rounds.max(1) {
            let started = Instant::now();
            let p = field().canopy_plane_cells(key.face, (key.tx, key.ty), law);
            let took = started.elapsed().as_secs_f64();
            if took < best.1 {
                best = (p, took);
            }
        }
        best
    };
    for (name, key) in &tiles {
        // (The tile's run-on, capacity and soil planes made once, as the store keeps them for every later build.)
        let _ = field().canopy_plane_cells(key.face, (key.tx, key.ty), game);
        let (Some(exact), t_exact) = fastest(PlaneLaw::Exact, *key) else {
            continue;
        };
        let (Some(table), t_table) = fastest(game, *key) else {
            continue;
        };
        all_exact += t_exact;
        all_table += t_table;
        let m = means(&exact);
        println!(
            "\n== {name} {:?} {} {}: trees {:.3} shrubs {:.3} herbs {:.3} grass {:.3} bare {:.3}; the law at every cell {t_exact:.3} s, \
             the table {t_table:.3} s ({:.1}× faster); held cells differing {}",
            key.face,
            key.tx,
            key.ty,
            m[0],
            m[4],
            m[2],
            m[3],
            m[8],
            t_exact / t_table.max(1.0e-9),
            held_mismatch(&exact, &table)
        );
        println!(
            "    {:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
            "part", "max", "mean", "max 2×2", "mean 2×2", "max 16²", "mean 16²"
        );
        for (c, row) in errors(&exact, &table).iter().enumerate() {
            let label = if c < PLANE_PARTS {
                PLANE_PART_NAMES[c]
            } else {
                "CROWNS"
            };
            println!(
                "    {label:<10} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e}",
                row[0], row[1], row[2], row[3], row[4], row[5]
            );
            for (o, v) in worst[c].iter_mut().zip(row) {
                *o = o.max(*v);
            }
        }
    }
    println!(
        "\n== THE WORST OVER THE TILES (max, mean | 2×2 max, mean | 16² max, mean); the planes {all_exact:.3} s by the law, \
         {all_table:.3} s by the table"
    );
    for (c, row) in worst.iter().enumerate() {
        let label = if c < PLANE_PARTS {
            PLANE_PART_NAMES[c]
        } else {
            "CROWNS"
        };
        println!(
            "    {label:<10} {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e} | {:>9.2e} {:>9.2e}",
            row[0], row[1], row[2], row[3], row[4], row[5]
        );
    }
}

/// Every finished tile of `level` stored under the input word `input`, in key order: one bounded read a tile, the read
/// jumping past each tile's parts.
fn stored_tiles(
    store: &vd_io_prod::store::RedbStore,
    input: u64,
    level: FineLevel,
) -> Vec<TileKey> {
    let (base, _) = fine_word_range(FineForm::Finished, input);
    let mut from = base.clone();
    from.push(level.id());
    let mut to = base;
    to.push(level.id() + 1);
    // (The level's byte in a tile's key: its face, column and row follow.)
    let at = from.len() - 1;
    let mut out = Vec::new();
    while let Some((key, _)) = store.range(&from, &to, 1).into_iter().next() {
        let face = key[at + 1];
        let tx = u32::from_be_bytes(key[at + 2..at + 6].try_into().expect("tx"));
        let ty = u32::from_be_bytes(key[at + 6..at + 10].try_into().expect("ty"));
        out.push(TileKey {
            face: Face::from_index(face).expect("a face"),
            tx: tx as i32,
            ty: ty as i32,
        });
        // The next tile's prefix: the same face and column, the next row.
        from.truncate(at + 1);
        from.push(face);
        from.extend_from_slice(&tx.to_be_bytes());
        from.extend_from_slice(&(ty + 1).to_be_bytes());
    }
    out
}

/// One stored tile handed to the receiver as the shard ships it: its finished record cut to every level (`water_range_record`).
fn load(
    rx: &mut ArtifactReceiver,
    store: &vd_io_prod::store::RedbStore,
    realm: RealmId,
    (level, input): (FineLevel, u64),
    key: TileKey,
) {
    let at = FineAt {
        form: FineForm::Finished,
        input,
        level: level.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
    };
    let Ok(Some(record)) = read_fine_record(store, &at) else {
        return;
    };
    let Some(range) = water_range_record(&record, 0, level.mean_levels() + 1) else {
        return;
    };
    let _ = rx.accept(BulkMsg::FineTilePart {
        realm,
        level: level.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
        part: 0,
        parts: 1,
        bytes: range,
    });
}

/// A tile's relief: its highest less its lowest held cell, m.
fn relief_of(book: &vd_terrain::fine::read::FineBook, key: TileKey) -> f64 {
    let side = book.side() as i64;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for y in 0..side {
        for x in 0..side {
            if let Some(q) = book.sample0(
                key.face,
                i64::from(key.tx) * side + x,
                i64::from(key.ty) * side + y,
            ) {
                let z = f64::from(q) / 4.0;
                lo = lo.min(z);
                hi = hi.max(z);
            }
        }
    }
    hi - lo
}

/// A cell's columns: its parts and its crowns.
fn cols(c: &[f64; PLANE_PARTS]) -> [f64; COLS] {
    let mut out = [0.0; COLS];
    out[..PLANE_PARTS].copy_from_slice(c);
    out[PLANE_PARTS] = c[0] + c[4];
    out
}

/// Each column's mean over the held cells.
fn means(p: &PlaneCells) -> [f64; COLS] {
    let mut sum = [0.0; COLS];
    let mut n = 0.0;
    for c in p.cells.iter().flatten() {
        for (s, v) in sum.iter_mut().zip(cols(c)) {
            *s += v;
        }
        n += 1.0;
    }
    sum.map(|s| s / f64::max(n, 1.0))
}

/// The cells held in one plane and not the other.
fn held_mismatch(a: &PlaneCells, b: &PlaneCells) -> usize {
    a.cells
        .iter()
        .zip(&b.cells)
        .filter(|(x, y)| x.is_some() != y.is_some())
        .count()
}

/// Each column's largest and mean absolute difference over the cells held in both, and over the means of 2 × 2 and 16 × 16
/// blocks (each block's held cells).
fn errors(a: &PlaneCells, b: &PlaneCells) -> [[f64; 6]; COLS] {
    let mut out = [[0.0; 6]; COLS];
    for (slot, size) in [(0usize, 1usize), (2, 2), (4, 16)] {
        let per = a.side / size;
        let (mut max, mut sum, mut n) = ([0.0f64; COLS], [0.0f64; COLS], 0.0);
        for by in 0..per {
            for bx in 0..per {
                let (mut sa, mut sb, mut k) = ([0.0; COLS], [0.0; COLS], 0.0);
                for y in by * size..(by + 1) * size {
                    for x in bx * size..(bx + 1) * size {
                        let i = y * a.side + x;
                        if let (Some(ca), Some(cb)) = (&a.cells[i], &b.cells[i]) {
                            for ((xa, xb), (va, vb)) in sa
                                .iter_mut()
                                .zip(sb.iter_mut())
                                .zip(cols(ca).iter().zip(cols(cb)))
                            {
                                *xa += va;
                                *xb += vb;
                            }
                            k += 1.0;
                        }
                    }
                }
                if k > 0.0 {
                    for c in 0..COLS {
                        let d = ((sa[c] - sb[c]) / k).abs();
                        max[c] = max[c].max(d);
                        sum[c] += d;
                    }
                    n += 1.0;
                }
            }
        }
        for c in 0..COLS {
            out[c][slot] = max[c];
            out[c][slot + 1] = sum[c] / f64::max(n, 1.0);
        }
    }
    out
}
