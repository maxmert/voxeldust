//! ★ THE RIVER LIST'S MEASURED SIZE (ruling B337: proper rivers designed with reviews, the network to the client an SL6 ask with
//! its measured size). A bench only: nothing is written to the store. The 16 m tiles round a stand are solved on the bench by
//! the game's own 16 m solve (the game's form: the beds and the rock law, `OutletRule::Deltas`) on the finished 128 m tiles the
//! home planet's shard stored, and every link of each tile's carve is read (`SteadyBench::want_links`). For each width a list
//! might start at, the links in the tile's own square at least that wide: their points, the chains (segments) a list would
//! hold, their length, and the bits of a plain chain code — a segment's head (its cell in the tile, 2 × 9 bits; its class,
//! 8; its bank, 32; its length, Elias gamma) and each step after it (the receiver's cell offset, each axis a zigzag gamma; its
//! index among its cell's points when the cell holds more than one; the class's and the bank's change in quarter metres, each
//! a zigzag gamma).
//!
//! `--seasons` (with `--runoff`): THE FORMATIVE DISCHARGE (ruling B339) — each 8 km node's seasons by B221's bucket on the climate
//! record (`substance::WetClimate::recharge` with the node's own soil; a node with no soil sheds each season's rain share), each
//! season's water accumulated down the carve's tree, and along the channels the wettest season's flow over the mean.
//!
//! `--runoff` solves each tile twice — the carve on the rain (today's) and on the runoff (`fine::carve::RIVERS_RUNOFF`, ruling
//! B338's R0) — and prints both.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store> cargo run --release -p vd-bins --example river_list -- NODE [--tiles N]
//! [--runoff]`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading counts the links in floats; never the game's path"
)]

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::l1::{OutletRule, TileKey};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::refine::{BedLaw, BenchLink, SteadyBench};
use vd_terrain::fine::tile::{decode_water_levels, input_word_of};
use vd_terrain::macro_lattice::MacroLattice;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The widths a list might start at, metres.
const WIDTHS_M: [f64; 7] = [0.22, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
/// A 16 m tile's cells a side, as a shift (one 8 km node).
const TILE_SHIFT: u32 = 9;

/// The bits of Elias gamma for `n ≥ 1`.
fn gamma(n: u64) -> u64 {
    2 * u64::from(63 - n.max(1).leading_zeros()) + 1
}

/// The bits of a signed value as a zigzag gamma.
fn zigzag(v: i64) -> u64 {
    let z = if v >= 0 {
        2 * v as u64
    } else {
        2 * (-v) as u64 - 1
    };
    gamma(z + 1)
}

/// The width law's class of a discharge (the carve's own rule: mm·m² a year, two fraction bits).
fn class_of(q_m3_yr: f64) -> i64 {
    i64::from(vd_terrain::artifact::log2_class(
        (q_m3_yr * 1_000.0).max(0.0) as u64,
        2,
    ))
}

/// One tile's reading at one width: points, segments, length (km) and bits.
fn measure(links: &[BenchLink], key: TileKey, min_w: f64) -> (usize, usize, f64, u64) {
    let own = |c: &vd_terrain::fine::points::CellId| {
        c.face == key.face.index() && (c.i >> TILE_SHIFT) == key.tx && (c.j >> TILE_SHIFT) == key.ty
    };
    let by_point: BTreeMap<u32, &BenchLink> = links.iter().map(|l| (l.point, l)).collect();
    let kept: BTreeSet<u32> = links
        .iter()
        .filter(|l| l.width_m >= min_w && own(&l.cell))
        .map(|l| l.point)
        .collect();
    // Each cell's points (for a receiver's index among them).
    let mut per_cell: BTreeMap<(u8, i32, i32), u64> = BTreeMap::new();
    for l in links {
        *per_cell
            .entry((l.cell.face, l.cell.i, l.cell.j))
            .or_default() += 1;
    }
    let has_kept_donor: BTreeSet<u32> = kept
        .iter()
        .filter_map(|p| by_point.get(p))
        .map(|l| l.recv)
        .collect();
    let heads: Vec<u32> = kept
        .iter()
        .copied()
        .filter(|p| !has_kept_donor.contains(p))
        .collect();
    let mut emitted: BTreeSet<u32> = BTreeSet::new();
    let (mut bits, mut segments, mut length_m) = (0u64, 0usize, 0.0f64);
    let mut starts: Vec<u32> = heads;
    while let Some(start) = starts.pop() {
        if emitted.contains(&start) {
            continue;
        }
        segments += 1;
        let mut steps = 0u64;
        let mut p = start;
        let head = by_point[&p];
        let (mut class, mut bank_q) = (class_of(head.q_m3_yr), (head.bank_m * 4.0).round() as i64);
        bits += 2 * u64::from(TILE_SHIFT) + 8 + 32;
        emitted.insert(p);
        while let Some(l) = by_point.get(&p) {
            length_m += l.link_m;
            let r = l.recv;
            let Some(next) = by_point.get(&r) else {
                break;
            };
            if !kept.contains(&r) {
                break;
            }
            steps += 1;
            bits += zigzag(i64::from(next.cell.i - l.cell.i))
                + zigzag(i64::from(next.cell.j - l.cell.j));
            let n = per_cell[&(next.cell.face, next.cell.i, next.cell.j)];
            if n > 1 {
                bits += u64::from(64 - (n - 1).leading_zeros());
            }
            let (c, b) = (class_of(next.q_m3_yr), (next.bank_m * 4.0).round() as i64);
            bits += zigzag(c - class) + zigzag(b - bank_q);
            (class, bank_q) = (c, b);
            if !emitted.insert(r) {
                // A confluence: the segment ends where it joins one already listed.
                break;
            }
            p = r;
        }
        bits += gamma(steps + 1);
    }
    // A confluence's own downstream run, never reached from a head first, is listed by the loop above (its upstream
    // segment emits it); the kept points no head reaches (a loop-free tree has none) are counted as their own segments.
    for &p in &kept {
        if !emitted.contains(&p) {
            segments += 1;
            bits += 2 * u64::from(TILE_SHIFT) + 8 + 32 + 1;
        }
    }
    (kept.len(), segments, length_m / 1_000.0, bits)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // A node, or a direction `x,y,z` on the body (its node by the lattice's own split, as `under_stand` reads one).
    let first = args.first().expect("NODE|x,y,z [--tiles N] [--runoff]");
    let tiles: usize = args
        .iter()
        .position(|a| a == "--tiles")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a count"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    // `VD_WORLD_ART=PATH`: the 8 km world from a file (a bench's solve, `substance_bench game-solve`) in place of the store's.
    let artifact = match std::env::var("VD_WORLD_ART") {
        Ok(path) => vd_bins::artifact_file::read(&path).expect("the world file reads"),
        Err(_) => vd_bins::artifact_store::read_artifact(
            &store,
            vd_terrain::artifact_world_tag(UNIVERSE),
            &lattice,
        )
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored"),
    };
    // `FACE:I:J` names a node by its face's index and its place on the face.
    let stand: u32 = if let [f, i, j] = first.split(':').collect::<Vec<_>>()[..] {
        lattice.index(
            vd_seed::bend::Face::from_index(f.parse().expect("a face")).expect("a face"),
            i.parse().expect("i"),
            j.parse().expect("j"),
        )
    } else if first.contains(',') {
        let v: Vec<f64> = first
            .split(',')
            .map(|c| c.trim().parse().expect("a number"))
            .collect();
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dir = [v[0] / len, v[1] / len, v[2] / len];
        let f = vd_seed::bend::face_of(dir);
        let (t, u) = vd_seed::bend::face_coords(f, dir);
        lattice.index(
            f,
            vd_seed::ladder::index_of(vd_seed::bend::unbend(t), lattice.edge),
            vd_seed::ladder::index_of(vd_seed::bend::unbend(u), lattice.edge),
        )
    } else {
        first.parse().expect("a node")
    };
    let (face, ni, nj) = lattice.split(stand);
    let edge = lattice.edge as i32;
    let on = |i: i32, j: i32, n: i32| (0..n).contains(&i) && (0..n).contains(&j);
    let mut keys: Vec<TileKey> = (-2..=2)
        .flat_map(|dy| (-2..=2).map(move |dx| (ni + dx, nj + dy)))
        .filter(|&(i, j)| on(i, j, edge))
        .map(|(i, j)| TileKey { face, tx: i, ty: j })
        .collect();
    keys.sort_by_key(|t| ((t.tx - ni).abs() + (t.ty - nj).abs(), t.ty, t.tx));
    keys.truncate(tiles);
    let mut l1_keys: BTreeSet<TileKey> = BTreeSet::new();
    for k in &keys {
        for dy in -5..=5 {
            for dx in -5..=5 {
                let (ti, tj) = ((k.tx + dx) >> 3, (k.ty + dy) >> 3);
                if on(ti, tj, edge >> 3) {
                    l1_keys.insert(TileKey {
                        face,
                        tx: ti,
                        ty: tj,
                    });
                }
            }
        }
    }
    let l1_list: Vec<TileKey> = l1_keys.into_iter().collect();
    let l1 = load(&store, &body, &lattice, &artifact, &l1_list);
    println!(
        "THE RIVER LIST at stand {stand} ({face:?} {ni},{nj}): {} 16 m tile(s), {} of {} 128 m tiles stored",
        keys.len(),
        l1.len(),
        l1_list.len()
    );
    // ★ THE SEASONS (B339): the climate record, the node law's context, each node's seasonal factors (mean one).
    let seasons_on = args.iter().any(|a| a == "--seasons");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");
    let words = vd_terrain::substance::SubstanceWords::of(&vd_bins::solve_words_of(&charter));
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest());
    let wet = record
        .as_ref()
        .and_then(|r| vd_terrain::substance::WetClimate::new(r, &words));
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &artifact,
        sea_m: artifact.sea_m,
        words,
    };
    let mut factors: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut factors_of = |node: u32| -> Vec<f64> {
        factors
            .entry(node)
            .or_insert_with(|| {
                let (Some(wet), Some(rec)) = (wet.as_ref(), record.as_ref()) else {
                    return Vec::new();
                };
                let n = wet.seasons();
                let d = lattice.direction(node);
                let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let dir = v.map(|x| vd_terrain::gf::Gf::from_f64(x / len));
                let row = artifact.rows[node as usize];
                let soil = match vd_terrain::substance::node(&ctx, node, None) {
                    Some(vd_terrain::substance::Ground::Land(g)) => g.soil_m,
                    _ => None,
                };
                let mut f: Vec<f64> = soil
                    .map(|z| {
                        wet.recharge(dir, row, z)
                            .iter()
                            .map(|q| q.to_f64())
                            .collect()
                    })
                    .unwrap_or_default();
                if f.iter().sum::<f64>() <= 0.0 {
                    // No soil holds the water: each season sheds its rain share (the record's, at the node's cell).
                    let grid = vd_terrain::seasons::grid::ClimateGrid::new(
                        vd_terrain::gf::Gf::ONE,
                        rec.rows as usize,
                    );
                    let cells = rec.east_cms.len();
                    f = (0..n)
                        .map(|s| {
                            grid.reading(dir)
                                .iter()
                                .map(|(c, w)| {
                                    w.to_f64() * f64::from(rec.season_rain_share[s * cells + c])
                                })
                                .sum()
                        })
                        .collect();
                }
                let mean = f.iter().sum::<f64>() / n.max(1) as f64;
                if mean > 0.0 {
                    f.iter().map(|x| x / mean).collect()
                } else {
                    vec![1.0; n]
                }
            })
            .clone()
    };
    let beds = {
        let mut b = BedLaw::new(&body, artifact.sea_m);
        b.rock_by_kind = true;
        b
    };
    let mut passes: Vec<(&str, u32)> = if args.iter().any(|a| a == "--runoff") {
        vec![
            ("rain", 0),
            ("runoff", vd_terrain::fine::carve::RIVERS_RUNOFF),
        ]
    } else {
        vec![("rain", 0)]
    };
    // ★ `--law` (B341): the tile solved again through the game's own rivers' entry (`fine::l2::solve_l2_rivers`) under the runoff and
    // the rivers' laws, the seasons from the climate record (`fine::hydraulics::RecordSeasons`); its water against today's.
    if args.iter().any(|a| a == "--law") {
        passes.push((
            "law",
            vd_terrain::fine::carve::RIVERS_RUNOFF | vd_terrain::fine::carve::RIVERS_HYDRAULICS,
        ));
    }
    // ★ `--variants` (B342–B343): the law's controls — the dropped threshold channel, and each without the backwater hold.
    let law_bits =
        vd_terrain::fine::carve::RIVERS_RUNOFF | vd_terrain::fine::carve::RIVERS_HYDRAULICS;
    let variants: Vec<(&str, u32)> = vec![
        ("law", law_bits),
        (
            "law-threshold",
            law_bits | vd_terrain::fine::carve::RIVERS_THRESHOLD,
        ),
        (
            "law-nohold",
            law_bits | vd_terrain::fine::carve::RIVERS_NO_BACKWATER,
        ),
        (
            "law-threshold-nohold",
            law_bits
                | vd_terrain::fine::carve::RIVERS_THRESHOLD
                | vd_terrain::fine::carve::RIVERS_NO_BACKWATER,
        ),
    ];
    if args.iter().any(|a| a == "--variants") {
        passes.extend(variants.iter().skip(1).copied());
    }
    let record_seasons = match (wet.as_ref(), record.as_ref()) {
        (Some(w), Some(r)) => Some(vd_terrain::fine::hydraulics::RecordSeasons {
            wet: w,
            record: r,
            artifact: &artifact,
            lattice: &lattice,
            words,
        }),
        _ => None,
    };
    let river_laws = record_seasons
        .as_ref()
        .map(|s| vd_terrain::fine::hydraulics::RiverLaws {
            seasons: s,
            year_s: vd_bins::solve_words_of(&charter).year_s as f64,
        });
    // ★ `--profile` (B342): the 8 km river through the stand — from the largest discharge among the stand's node and its neighbours two
    // rings out, down its receivers: each node's row, discharge, drop and slope (the macro solve's own river profile).
    if args.iter().any(|a| a == "--profile") {
        use vd_terrain::artifact::{RECEIVER_NONE, RECEIVER_SLOT_MASK};
        use vd_terrain::fine::l1::decode_class;
        let receiver = |node: u32| {
            let f = artifact.rows[node as usize].receiver_facies;
            (f & RECEIVER_NONE == 0)
                .then(|| lattice.neighbours(node)[(f & RECEIVER_SLOT_MASK) as usize])
        };
        let mut ring: BTreeSet<u32> = BTreeSet::from([stand]);
        for _ in 0..2 {
            let next: Vec<u32> = ring
                .iter()
                .flat_map(|&n| lattice.neighbours(n))
                .filter(|&m| m != vd_terrain::macro_lattice::NO_NODE)
                .collect();
            ring.extend(next);
        }
        let start = *ring
            .iter()
            .max_by_key(|&&n| (artifact.rows[n as usize].discharge_log, n))
            .expect("a node");
        let r_m = body.radius_m();
        let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        let pos = |n: u32| lattice.direction(n).map(|c| c.raw() as f64 / one * r_m);
        let mut at = start;
        println!(
            "THE 8 km RIVER from node {start}: z (m over the sea) / discharge (m³/s, the rows' class) / drop / slope"
        );
        for _ in 0..24 {
            let row = artifact.rows[at as usize];
            let Some(r) = receiver(at).filter(|&r| r != vd_terrain::macro_lattice::NO_NODE) else {
                println!("  {at}: z {} — no receiver", row.z_m);
                break;
            };
            let (a, b) = (pos(at), pos(r));
            let len =
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            let drop = f64::from(row.z_m) - f64::from(artifact.rows[r as usize].z_m);
            println!(
                "  {at}: z {} q {:.0} drop {drop:.0} m over {:.1} km, slope {:.2e}{}",
                row.z_m,
                decode_class(row.discharge_log, 2) as f64 / 1_000.0,
                len / 1_000.0,
                drop / len,
                if i32::from(row.z_m) <= 0 {
                    " (at or under the sea)"
                } else {
                    ""
                }
            );
            println!(
                "      water {} ({}), facies {:#04x}",
                row.water_m,
                if row.water_m == vd_terrain::artifact::DRY_M {
                    "dry"
                } else if row.water_m > row.z_m {
                    "under standing water"
                } else {
                    "a word at or under the ground"
                },
                row.receiver_facies
            );
            at = r;
        }
    }
    // ★ `--flats` (B343's bench): planet-wide, the large rivers' dead-flat links — a node among the land's largest 1 % of discharge
    // whose receiver stands at its own height — split by the node's water word (dry, a lake filled to its level, under water).
    if args.iter().any(|a| a == "--flats") {
        use vd_terrain::artifact::{DRY_M, RECEIVER_NONE, RECEIVER_SLOT_MASK};
        let sea = artifact.sea_m;
        let land: Vec<u32> = (0..artifact.rows.len() as u32)
            .filter(|&n| artifact.rows[n as usize].z_m > sea)
            .collect();
        let mut q: Vec<u8> = land
            .iter()
            .map(|&n| artifact.rows[n as usize].discharge_log)
            .collect();
        q.sort_unstable();
        let big = q.get(q.len() * 99 / 100).copied().unwrap_or(u8::MAX);
        let (mut links, mut flat_dry, mut flat_filled, mut flat_wet) =
            (0usize, 0usize, 0usize, 0usize);
        for &n in &land {
            let row = artifact.rows[n as usize];
            if row.discharge_log < big || row.receiver_facies & RECEIVER_NONE != 0 {
                continue;
            }
            let r = lattice.neighbours(n)[(row.receiver_facies & RECEIVER_SLOT_MASK) as usize];
            if r == vd_terrain::macro_lattice::NO_NODE {
                continue;
            }
            links += 1;
            if artifact.rows[r as usize].z_m == row.z_m {
                if row.water_m == DRY_M {
                    flat_dry += 1;
                } else if row.water_m <= row.z_m {
                    flat_filled += 1;
                } else {
                    flat_wet += 1;
                }
            }
        }
        let mean = land
            .iter()
            .map(|&n| f64::from(artifact.rows[n as usize].z_m - sea))
            .sum::<f64>()
            / land.len().max(1) as f64;
        println!(
            "THE LARGE RIVERS' FLATS: {links} links among the land's largest 1 % of discharge; dead flat: {flat_dry} dry, {flat_filled} \
             a lake filled to its level, {flat_wet} under water; land nodes {} ({:.1} %), mean land height {mean:.0} m, the sea at {sea} m",
            land.len(),
            100.0 * land.len() as f64 / artifact.rows.len() as f64
        );
        // The rows hold whole metres, so one flat link may be a graded slope under a metre a node: the RUNS tell the two apart. From
        // each large river's node not under standing water, the drop over the next 8 links (~70–90 km): nought is a reach flatter
        // than ~1.2e-5 over its whole length (the deposit's fixed point), 1–2 m a gentle grade.
        let next = |n: u32| {
            let f = artifact.rows[n as usize].receiver_facies;
            (f & RECEIVER_NONE == 0)
                .then(|| lattice.neighbours(n)[(f & RECEIVER_SLOT_MASK) as usize])
                .filter(|&r| r != vd_terrain::macro_lattice::NO_NODE)
        };
        let wet = |n: u32| {
            let r = artifact.rows[n as usize];
            r.z_m <= sea || (r.water_m != DRY_M && r.water_m > r.z_m)
        };
        let large = |n: u32| {
            let r = artifact.rows[n as usize];
            r.z_m > sea && r.discharge_log >= big && !wet(n)
        };
        // A run's inner node: a large river's node whose donor among the large rivers stands at its own height.
        let mut inner: BTreeSet<u32> = BTreeSet::new();
        for &m in &land {
            if let (true, Some(r)) = (large(m), next(m))
                && large(r)
                && artifact.rows[r as usize].z_m == artifact.rows[m as usize].z_m
            {
                inner.insert(r);
            }
        }
        // Each flat run down a large river: its length in links, the share of it under a filled lake's word, and what ends it —
        // its base level (the sea or standing water: a topset), a graded fall (≤ 4 m over the next 4 links), a steepening (5–20 m)
        // or a step (over 20 m: a stair).
        let (mut runs, mut by_len, mut by_end) = (0usize, [0usize; 4], [0usize; 4]);
        let (mut run_links, mut filled_links) = (0usize, 0usize);
        let mut long_shown = 0;
        for &n in &land {
            if !large(n) || inner.contains(&n) {
                continue;
            }
            let Some(r0) = next(n) else { continue };
            if !large(r0) || artifact.rows[r0 as usize].z_m != artifact.rows[n as usize].z_m {
                continue;
            }
            let z = artifact.rows[n as usize].z_m;
            let (mut e, mut len) = (n, 0usize);
            while let Some(r) = next(e) {
                if wet(r) || artifact.rows[r as usize].z_m != z || len >= 4_000 {
                    break;
                }
                let w = artifact.rows[r as usize].water_m;
                if w != DRY_M && w <= artifact.rows[r as usize].z_m {
                    filled_links += 1;
                }
                e = r;
                len += 1;
            }
            runs += 1;
            run_links += len;
            by_len[match len {
                0..=2 => 0,
                3..=5 => 1,
                6..=10 => 2,
                _ => 3,
            }] += 1;
            let mut x = e;
            let mut end = 1;
            let mut fell = 0;
            for _ in 0..4 {
                match next(x) {
                    Some(r) if !wet(r) => {
                        x = r;
                    }
                    Some(_) => {
                        end = 0;
                        break;
                    }
                    None => break,
                }
            }
            if end == 1 {
                fell = i32::from(z) - i32::from(artifact.rows[x as usize].z_m);
                end = match fell {
                    ..=4 => 1,
                    5..=20 => 2,
                    _ => 3,
                };
            }
            by_end[end] += 1;
            if len > 10 && long_shown < 3 {
                long_shown += 1;
                println!(
                    "  a long flat run from node {n}: {len} links at {} m over the sea, then {}",
                    z - sea,
                    if end == 0 {
                        "its base".to_string()
                    } else {
                        format!("{fell} m over the next 4 links")
                    }
                );
            }
        }
        // Each dry flat run's LEVEL REGION (every land node joined to it by a receiver link at its own height): does it hold a
        // filled lake's word (a lake the walk filled to its spill) or standing water (a closed body's) — the two rock paths the
        // deposit's dry chain never receives — or is it dry throughout?
        let mut donors: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &m in &land {
            if let Some(r) = next(m) {
                donors.entry(r).or_default().push(m);
            }
        }
        let (mut seen, mut regions) = (BTreeSet::new(), [0usize; 3]);
        let mut region_nodes = [0usize; 3];
        for &n in &land {
            if !large(n) || inner.contains(&n) || seen.contains(&n) {
                continue;
            }
            let Some(r0) = next(n) else { continue };
            let z = artifact.rows[n as usize].z_m;
            if !large(r0) || artifact.rows[r0 as usize].z_m != z {
                continue;
            }
            let (mut stack, mut filled, mut standing, mut size) = (vec![n], false, false, 0usize);
            seen.insert(n);
            while let Some(x) = stack.pop() {
                size += 1;
                let row = artifact.rows[x as usize];
                if row.water_m != DRY_M {
                    if row.water_m > row.z_m {
                        standing = true;
                    } else {
                        filled = true;
                    }
                }
                let ups = donors.get(&x).map(Vec::as_slice).unwrap_or(&[]);
                for &y in ups.iter().chain(next(x).iter()) {
                    if artifact.rows[y as usize].z_m == z && size < 200_000 && seen.insert(y) {
                        stack.push(y);
                    }
                }
            }
            let k = if standing {
                2
            } else if filled {
                1
            } else {
                0
            };
            regions[k] += 1;
            region_nodes[k] += size;
        }
        println!(
            "  the flat runs' level regions: dry throughout {} ({} nodes), holding a filled lake's word {} ({} nodes), holding standing \
             water {} ({} nodes)",
            regions[0], region_nodes[0], regions[1], region_nodes[1], regions[2], region_nodes[2]
        );
        println!(
            "  THE FLAT RUNS down the large rivers: {runs} runs over {run_links} links ({filled_links} under a filled lake's word); by \
             length 1–2 links {}, 3–5 {}, 6–10 {}, over 10 {}; ended by their base level {}, a graded fall {}, a steepening {}, a \
             step over 20 m {}",
            by_len[0], by_len[1], by_len[2], by_len[3], by_end[0], by_end[1], by_end[2], by_end[3]
        );
    }
    // ★ `--l1` (B341): the stand's 128 m tile solved as the game solves it (the bedrock view, the world's fill, the deltas; no lake's
    // fine level) and again under the rivers' laws (`fine::l1::solve_l1_rivers`): its water and heights side by side.
    if let (true, Some(laws)) = (args.iter().any(|a| a == "--l1"), river_laws.as_ref()) {
        let bed = vd_terrain::fine::l1::bedrock_view(&artifact, &lattice);
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let (fill, bench_fill) = vd_bins::lowland_fill::of_world(&lattice, &bed, threads);
        let smooth = vd_bins::lowland_fill::smooth_top(fill.is_some() & !bench_fill);
        let key = TileKey {
            face,
            tx: ni >> 3,
            ty: nj >> 3,
        };
        let levels = BTreeMap::new();
        let thickness = |n: u32| {
            vd_terrain::Gf::from_f64(f64::from(
                fill.as_ref()
                    .and_then(|(_, t)| t.get(n as usize).copied())
                    .unwrap_or(0.0),
            ))
        };
        let alluvial = fill.as_ref().map(|_| vd_terrain::fine::l1::AlluvialFill {
            top: &bed,
            thickness_m: &thickness,
            smooth,
        });
        let rock = fill.as_ref().map_or(&bed, |(b, _)| b.as_ref());
        let report = |name: &str, t: &vd_terrain::fine::l1::L1Tile, secs: u64| {
            let full = t
                .water
                .iter()
                .filter(|&&w| w != vd_terrain::fine::stitch::MISSING)
                .count();
            let shares: Vec<u8> = t.river_share.iter().copied().filter(|&s| s > 0).collect();
            let rivers = t.river.iter().filter(|&&r| r != i32::MIN).count();
            println!(
                "  128 m tile {key:?} [{name}] in {secs} s (passes {:?}, digest {:016x}): {full} cells under water, {rivers} carved river \
                 cells, {} cells with a narrower river's share (mean {:.1}/255), {} delta readings {:?}",
                t.passes,
                tile_digest(t),
                shares.len(),
                shares.iter().map(|&s| f64::from(s)).sum::<f64>() / shares.len().max(1) as f64,
                t.deltas.len(),
                t.deltas
            );
            // The relief: the heights' percentiles over the tile and each node's highest point (m over the sea).
            let mut q: Vec<i32> = t
                .quarters
                .iter()
                .copied()
                .filter(|&v| v != i32::MIN)
                .collect();
            q.sort_unstable();
            let at = |f: usize| {
                f64::from(
                    q.get(q.len().saturating_sub(1) * f / 100)
                        .copied()
                        .unwrap_or(0),
                ) / 4.0
            };
            println!(
                "  128 m tile {key:?} [{name}] heights: 1/50/90/99/100th percentiles {:.0} {:.0} {:.0} {:.0} {:.0} m",
                at(1),
                at(50),
                at(90),
                at(99),
                at(100)
            );
            let per = t.side / 8;
            for ny in 0..8 {
                let row: Vec<String> = (0..8)
                    .map(|nx| {
                        let mut top = i32::MIN;
                        for y in ny * per..(ny + 1) * per {
                            for x in nx * per..(nx + 1) * per {
                                top = top.max(
                                    t.quarters.get(y * t.side + x).copied().unwrap_or(i32::MIN),
                                );
                            }
                        }
                        format!("{:5.0}", f64::from(top) / 4.0)
                    })
                    .collect();
                println!("    node row {ny} highest: {}", row.join(""));
            }
        };
        // ★ The rounds' trace (B354): each fine round's settle reading, printed after each solve.
        vd_terrain::fine::l1::trace_rounds(true);
        vd_terrain::fine::l1::set_rounds_bench(
            std::env::var("VD_BENCH_ROUNDS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0),
        );
        let print_trace = |name: &str| {
            let tr = vd_terrain::fine::l1::take_rounds_trace();
            let calls: Vec<&[f64]> = tr.split(|x| x.is_nan()).filter(|c| !c.is_empty()).collect();
            let last = calls.last().copied().unwrap_or(&[]);
            let pick: Vec<String> = last
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 10 == 0 || *i + 1 == last.len())
                .map(|(i, m)| format!("{}:{m:.1}", i + 1))
                .collect();
            println!(
                "  ROUNDS [{name}] {} calls, the last {} rounds: {}",
                calls.len(),
                last.len(),
                pick.join(" ")
            );
            let hold = vd_terrain::fine::l1::take_rounds_hold();
            if let Some((worst, rms, far, n)) = hold.last() {
                println!(
                    "  HOLD [{name}] the last round: the worst node mean {worst:+.1} m off its height, rms {rms:.1} m, {far} of {n} \
                     held nodes off by over 50 m"
                );
            }
            let nodes = vd_terrain::fine::l1::take_rounds_nodes();
            let tail = &nodes[nodes.len().saturating_sub(last.len())..];
            let held = tail.iter().map(|n| n.0).max().unwrap_or(0);
            let picks: Vec<String> = tail
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 15 == 0 || *i + 1 == tail.len())
                .map(|(i, n)| {
                    format!(
                        "{}: {} over, node {} {:.0}->{:.0}",
                        i + 1,
                        n.0,
                        n.1,
                        n.2,
                        n.3
                    )
                })
                .collect();
            println!(
                "  NODES [{name}] (most over the settle law {held}): {}",
                picks.join(" | ")
            );
        };
        let at = std::time::Instant::now();
        let today = match alluvial.as_ref() {
            Some(f) => vd_terrain::fine::l1::solve_l1_fill(
                &body,
                &lattice,
                rock,
                key,
                OutletRule::Deltas,
                &levels,
                f,
            ),
            None => vd_terrain::fine::l1::solve_l1_levels(
                &body,
                &lattice,
                &bed,
                key,
                OutletRule::Deltas,
                &levels,
            ),
        };
        let t_today = at.elapsed().as_secs();
        print_trace("today");
        let l1_variants: Vec<(&str, u32)> = if args.iter().any(|a| a == "--variants") {
            variants.clone()
        } else {
            variants[..1].to_vec()
        };
        for &(vname, vbits) in &l1_variants {
            vd_terrain::fine::carve::set_rivers_bench(vbits);
            let at = std::time::Instant::now();
            let law = vd_terrain::fine::l1::solve_l1_rivers(
                &body,
                &lattice,
                rock,
                key,
                OutletRule::Deltas,
                &levels,
                alluvial.as_ref(),
                laws,
            );
            let t_law = at.elapsed().as_secs();
            print_trace(vname);
            if let Some(b) = law.as_ref() {
                let mut w: Vec<f64> = b.links.iter().map(|l| l.width_m()).collect();
                w.sort_by(f64::total_cmp);
                let slots = b
                    .links
                    .iter()
                    .filter(|l| l.width_m() < 3.0 * l.depth_m())
                    .count();
                let wide = b.links.iter().filter(|l| l.width_m() >= 128.0).count();
                println!(
                    "  128 m [{vname}]: {} links, width q50/q99/max {:.2}/{:.1}/{:.1} m, {wide} at least a cell wide, {slots} narrower than 3 depths",
                    b.links.len(),
                    w.get(w.len() / 2).copied().unwrap_or(0.0),
                    w.get(w.len() * 99 / 100).copied().unwrap_or(0.0),
                    w.last().copied().unwrap_or(0.0)
                );
            }
            if let (Some(a), Some(b)) = (today.as_ref(), law.as_ref()) {
                report("today", a, t_today);
                report(vname, b, t_law);
                let diffs: Vec<f64> = a
                    .quarters
                    .iter()
                    .zip(&b.quarters)
                    .filter(|(x, y)| **x != i32::MIN && **y != i32::MIN)
                    .map(|(x, y)| f64::from(y - x) / 4.0)
                    .collect();
                let moved = diffs.iter().filter(|d| d.abs() >= 0.25).count();
                let lowest = diffs.iter().copied().fold(0.0f64, f64::min);
                let highest = diffs.iter().copied().fold(0.0f64, f64::max);
                println!(
                    "  128 m heights, law less today: {moved} of {} cells moved, {lowest:.1} to {highest:.1} m",
                    diffs.len()
                );
            } else {
                println!(
                    "  128 m tile {key:?}: today solved {}, law solved {}",
                    today.is_some(),
                    law.is_some()
                );
            }
        }
    }
    // ★ THE NEIGHBOURS' AGREEMENT (B341 step 2's crossings): each tile's law links kept, the first two compared where both hold them.
    let mut law_lists: Vec<(TileKey, Vec<vd_terrain::fine::river_list::ListLink>)> = Vec::new();
    for key in keys {
        for &(name, bits) in &passes {
            vd_terrain::fine::carve::set_rivers_bench(bits);
            let t0 = std::time::Instant::now();
            let mut bench = SteadyBench {
                want_links: true,
                ..SteadyBench::default()
            };
            let tile = vd_terrain::fine::l2::solve_l2_rivers(
                &body,
                &lattice,
                &artifact,
                &l1,
                key,
                OutletRule::Deltas,
                Some(&beds),
                Some(&mut bench),
                river_laws.as_ref(),
            );
            if let (Some(t), "law") = (tile.as_ref(), name) {
                law_lists.push((key, t.links.clone()));
            }
            // The tile's water: cells a carved river or a water holds whole, and the narrower rivers' shares.
            if let Some(t) = tile.as_ref() {
                let full = t
                    .water
                    .iter()
                    .filter(|&&w| w != vd_terrain::fine::stitch::MISSING)
                    .count();
                let shares: Vec<u8> = t.river_share.iter().copied().filter(|&s| s > 0).collect();
                let mean_share =
                    shares.iter().map(|&s| f64::from(s)).sum::<f64>() / shares.len().max(1) as f64;
                println!(
                    "  THE TILE'S WATER [{name}]: {full} cells held whole (a water or a carved river), {} cells with a narrower \
                     river's share (mean {:.1}/255)",
                    shares.len(),
                    mean_share
                );
                // ★ THE LIST'S HONEST SIZE (B341 step 2): the links whose point lies in the tile's own square, coded.
                if !t.links.is_empty() {
                    let geom =
                        vd_terrain::fine::level::LevelGeom::of(FineLevel::L2, &body, &lattice)
                            .expect("the level applies");
                    let side = geom.side();
                    let (i0, j0) = (i64::from(key.tx) * side, i64::from(key.ty) * side);
                    let own: Vec<vd_terrain::fine::river_list::ListLink> = t
                        .links
                        .iter()
                        .copied()
                        .filter(|l| {
                            l.from.face == key.face.index()
                                && (i0..i0 + side).contains(&i64::from(l.from.i))
                                && (j0..j0 + side).contains(&i64::from(l.from.j))
                        })
                        .collect();
                    let all =
                        vd_terrain::fine::river_list::encode(&t.links).expect("the list codes");
                    let mine = vd_terrain::fine::river_list::encode(&own).expect("the list codes");
                    assert_eq!(
                        vd_terrain::fine::river_list::decode(&mine).map(|v| v.len()),
                        Some(own.len()),
                        "the list decodes"
                    );
                    // ★ `--pick W0 W1` (R2's stands): the first links in the tile's own square whose width lies in [W0, W1) metres, their
                    // points' exact directions (the level's candidate places), the thalweg over the sea and the channel — to place an eye.
                    if let Some(i) = args.iter().position(|a| a == "--pick") {
                        let w0: f64 = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(2.0);
                        let w1: f64 = args.get(i + 2).and_then(|v| v.parse().ok()).unwrap_or(8.0);
                        let n = body.ladder().cells_per_edge(4);
                        let level = vd_terrain::fine::points::Level::new(body.seed(), 4, n)
                            .expect("the level");
                        let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
                        let dir = |p: vd_terrain::fine::river_list::ListPoint| {
                            let c = level.candidate(
                                vd_terrain::fine::points::CellId {
                                    face: p.face,
                                    i: p.i,
                                    j: p.j,
                                },
                                p.k,
                            );
                            let v = c.dir.map(|g| g.raw() as f64 / one);
                            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                            v.map(|x| x / len)
                        };
                        let mut picked = 0;
                        for l in own
                            .iter()
                            .filter(|l| (w0..w1).contains(&l.width_m()))
                            .step_by(97)
                        {
                            let (a, b) = (dir(l.from), dir(l.to));
                            println!(
                                "  PICK width {:.1} m depth {:.2} m stage {:.2} m speed {:.2} m/s thalweg {:.2} m over the sea; from {:?} to {:?}",
                                l.width_m(),
                                l.depth_m(),
                                l.stage_m(),
                                l.speed_m_s(),
                                f64::from(l.thalweg_cm) / 100.0,
                                a,
                                b
                            );
                            picked += 1;
                            if picked >= 5 {
                                break;
                            }
                        }
                    }
                    // Each fact's share: the list coded with that fact zeroed, against the whole.
                    let zeroed = |f: &dyn Fn(&mut vd_terrain::fine::river_list::ListLink)| {
                        let v: Vec<_> = own
                            .iter()
                            .map(|l| {
                                let mut l = *l;
                                f(&mut l);
                                l
                            })
                            .collect();
                        mine.len()
                            - vd_terrain::fine::river_list::encode(&v)
                                .expect("codes")
                                .len()
                    };
                    println!(
                        "  each fact's bytes: width {} depth {} thalweg {} stage {} speed {} d50 {} state {}",
                        zeroed(&|l| l.width = 0),
                        zeroed(&|l| l.depth = 0),
                        zeroed(&|l| l.thalweg_cm = 0),
                        zeroed(&|l| l.stage = 0),
                        zeroed(&|l| l.speed = 0),
                        zeroed(&|l| l.d50 = 0),
                        zeroed(&|l| l.state = 0),
                    );
                    // The stored finished 16 m record of this tile (the game's word), for the list's share of a tile's bytes.
                    let at16 = FineAt {
                        form: FineForm::Finished,
                        input: input_word_of(FineLevel::L2, artifact.digest()),
                        level: FineLevel::L2.id(),
                        face: key.face.index(),
                        tx: key.tx as u32,
                        ty: key.ty as u32,
                    };
                    if let Ok(Some(bytes)) = read_fine_record(&store, &at16) {
                        println!(
                            "  the stored finished 16 m record: {} B; the list would add {:.1} %",
                            bytes.len(),
                            100.0 * mine.len() as f64 / bytes.len() as f64
                        );
                    }
                    // The channels' sizes: quantiles of width and depth, and the share narrower than three depths (no self-formed
                    // channel, Lapôtre et al. 2019).
                    {
                        let mut w: Vec<f64> = own.iter().map(|l| l.width_m()).collect();
                        let mut d: Vec<f64> = own.iter().map(|l| l.depth_m()).collect();
                        w.sort_by(f64::total_cmp);
                        d.sort_by(f64::total_cmp);
                        let at = |v: &[f64], f: f64| {
                            v.get(((v.len() as f64 - 1.0) * f) as usize)
                                .copied()
                                .unwrap_or(0.0)
                        };
                        let slots = own
                            .iter()
                            .filter(|l| l.width_m() < 3.0 * l.depth_m())
                            .count();
                        println!(
                            "  sizes: width q10/50/90/max {:.2}/{:.2}/{:.2}/{:.1} m, depth {:.2}/{:.2}/{:.2}/{:.1} m; narrower than 3 depths {} of {}",
                            at(&w, 0.1),
                            at(&w, 0.5),
                            at(&w, 0.9),
                            at(&w, 1.0),
                            at(&d, 0.1),
                            at(&d, 0.5),
                            at(&d, 0.9),
                            at(&d, 1.0),
                            slots,
                            own.len()
                        );
                    }
                    let states = [0u8, 1, 2].map(|st| own.iter().filter(|l| l.state == st).count());
                    let widest = own.iter().map(|l| l.width_m()).fold(0.0f64, f64::max);
                    println!(
                        "  THE RIVER LIST [{name}]: {} links in the domain ({} B), {} in the tile's own square: {} B ({:.2} B a link); \
                         perennial / intermittent / dry {:?}; widest {:.1} m",
                        t.links.len(),
                        all.len(),
                        own.len(),
                        mine.len(),
                        mine.len() as f64 / own.len().max(1) as f64,
                        states,
                        widest
                    );
                }
                // `VD_RIVER_DUMP=<dir>`: the tile's river share and water as grey rasters (`<dir>/<tile>_<pass>_{share,water}.pgm`).
                if let Ok(dir) = std::env::var("VD_RIVER_DUMP") {
                    let side = t.side;
                    let head = format!("P5 {side} {side} 255\n");
                    let water: Vec<u8> = t
                        .water
                        .iter()
                        .map(|&w| {
                            if w == vd_terrain::fine::stitch::MISSING {
                                0
                            } else {
                                255
                            }
                        })
                        .collect();
                    for (what, bytes) in [("share", &t.river_share), ("water", &water)] {
                        let mut out = head.clone().into_bytes();
                        out.extend_from_slice(bytes);
                        let file = format!(
                            "{dir}/{}_{}_{}_{name}_{what}.pgm",
                            key.face.index(),
                            key.tx,
                            key.ty
                        );
                        std::fs::write(&file, out).expect("the dump is written");
                    }
                }
            }
            let own = bench
                .links
                .iter()
                .filter(|l| {
                    l.cell.face == key.face.index()
                        && (l.cell.i >> TILE_SHIFT) == key.tx
                        && (l.cell.j >> TILE_SHIFT) == key.ty
                })
                .count();
            println!(
                "\ntile {:?} {},{} [{name}]: solved {} in {:.0} s; {} links in the domain, {own} in the tile's own square",
                key.face,
                key.tx,
                key.ty,
                tile.is_some(),
                t0.elapsed().as_secs_f64(),
                bench.links.len()
            );
            if seasons_on && bits == vd_terrain::fine::carve::RIVERS_RUNOFF {
                // Each season's water through each point: its own water by its node's factor, accumulated down the tree.
                let index: BTreeMap<u32, usize> = bench
                    .links
                    .iter()
                    .enumerate()
                    .map(|(i, l)| (l.point, i))
                    .collect();
                let node_of = |c: &vd_terrain::fine::points::CellId| {
                    let (ni, nj) = lattice.node_of_cell(vd_terrain::fine::l2::L2_RUNG, c.i, c.j);
                    vd_seed::bend::Face::from_index(c.face).map(|f| lattice.index(f, ni, nj))
                };
                let n = wet.as_ref().map_or(0, |w| w.seasons());
                let mut q = vec![vec![0.0f64; bench.links.len()]; n];
                for (i, l) in bench.links.iter().enumerate() {
                    let f = node_of(&l.cell).map(&mut factors_of).unwrap_or_default();
                    for (s, season) in q.iter_mut().enumerate() {
                        season[i] = l.own_m3_yr * f.get(s).copied().unwrap_or(1.0);
                    }
                }
                // Each point's drainage area, for the channel head (Whipple & Tucker 1999's 10⁵ m², the 128 m level's own).
                let mut area: Vec<f64> = bench.links.iter().map(|l| l.area_m2).collect();
                for &p in bench.order.iter().rev() {
                    if let Some(&i) = index.get(&p)
                        && let Some(&r) = index.get(&bench.links[i].recv)
                    {
                        let add = area[i];
                        area[r] += add;
                    }
                }
                for &p in bench.order.iter().rev() {
                    let (Some(&i), Some(l)) =
                        (index.get(&p), index.get(&p).map(|&i| &bench.links[i]))
                    else {
                        continue;
                    };
                    if let Some(&r) = index.get(&l.recv) {
                        for season in q.iter_mut() {
                            let add = season[i];
                            season[r] += add;
                        }
                    }
                }
                let mut ratios: Vec<(f64, f64)> = bench
                    .links
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.width_m >= 1.0)
                    .map(|(i, _)| {
                        let mean = (0..n).map(|s| q[s][i]).sum::<f64>() / n.max(1) as f64;
                        let peak = (0..n).map(|s| q[s][i]).fold(0.0f64, f64::max);
                        (if mean > 0.0 { peak / mean } else { 1.0 }, mean)
                    })
                    .collect();
                // ★ THE TWO BANKFULL DEPTHS (B339's bench), grain-free in both: Parker et al. 2007's `H = 0.382·g^−1/5·Q_bf^2/5` and
                // Li et al. 2015's `H = 1220·(Rν)^2/3·g^−1/3·S^−0.47` (R 1.65, ν 10⁻⁶ m²/s), on every link with a formative flow,
                // the flow the wettest season's (m³/s of the body's year), the slope the link's own drop over its length.
                let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
                let year_s = vd_bins::solve_words_of(&charter).year_s as f64;
                let by_point: BTreeMap<u32, &BenchLink> =
                    bench.links.iter().map(|l| (l.point, l)).collect();
                let li_k = 1220.0 * (1.65f64 * 1.0e-6).powf(2.0 / 3.0) * g.powf(-1.0 / 3.0);
                let mut rows: Vec<(f64, f64, f64, f64)> = Vec::new();
                let mut widths: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
                let mut stages: [Vec<(f64, f64, f64)>; 2] = [Vec::new(), Vec::new()];
                let hydraulics_t0 = std::time::Instant::now();
                let (mut grains, mut chan_w, mut chan_h): (Vec<f64>, Vec<f64>, Vec<f64>) =
                    (Vec::new(), Vec::new(), Vec::new());
                for (i, l) in bench.links.iter().enumerate() {
                    let q_bf = (0..n).map(|s| q[s][i]).fold(0.0f64, f64::max) / year_s;
                    let Some(r) = by_point.get(&l.recv) else {
                        continue;
                    };
                    if area[i] < vd_terrain::fine::l1::CHANNEL_HEAD_AREA_M2
                        || q_bf <= 0.0
                        || l.link_m <= 0.0
                    {
                        continue;
                    }
                    let slope = ((l.bank_m - r.bank_m) / l.link_m).max(1.0e-5);
                    let h_parker = 0.382 * g.powf(-0.2) * q_bf.powf(0.4);
                    let h_li = li_k * slope.powf(-0.47);
                    rows.push((q_bf, slope, h_parker, h_li));
                    // Parker et al. 2007's width `B̂ = 4.63·Q̂^0.4667` at two grains (a sand's 2 mm, a gravel's 64 mm).
                    for (k, d) in [0.002f64, 0.064].iter().enumerate() {
                        let q_hat = q_bf / ((g * d).sqrt() * d * d);
                        widths[k].push(4.63 * d * q_hat.powf(0.4667));
                    }
                    // ★ THE MEAN FLOW'S STAGE AND CURRENT (`fine::hydraulics`, B339–B340) on two placeholder beds until the grain
                    // law: a gravel (30/60 mm) and a sand (0.5/1 mm); the mean flow the seasons' mean.
                    let q_mean = (0..n).map(|s| q[s][i]).sum::<f64>() / n.max(1) as f64 / year_s;
                    // The bed by Lamb & Venditti at the bankfull shear (`fine::hydraulics::channel_and_bed`); [0] gravel, [1] sand.
                    if let Some((channel, bed)) =
                        vd_terrain::fine::hydraulics::channel_and_bed(q_bf, slope, g)
                        && let Some(st) =
                            vd_terrain::fine::hydraulics::mean_stage(q_mean, slope, channel, bed, g)
                    {
                        stages[usize::from(bed.sand())].push((
                            st.thalweg_m,
                            st.surface_m_s,
                            st.froude,
                        ));
                        grains.push(bed.d50_m);
                        chan_w.push(channel.width_m);
                        chan_h.push(channel.depth_m);
                    }
                }
                println!(
                    "  THE HYDRAULICS' COST: the channels and the mean flow {:.2} s",
                    hydraulics_t0.elapsed().as_secs_f64()
                );
                let quant = |v: &mut Vec<f64>, k: f64| -> f64 {
                    v.sort_by(f64::total_cmp);
                    v.get(((v.len() as f64 - 1.0) * k) as usize)
                        .copied()
                        .unwrap_or(0.0)
                };
                let (mut qs, mut ss, mut hp, mut hl): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = (
                    rows.iter().map(|r| r.0).collect(),
                    rows.iter().map(|r| r.1).collect(),
                    rows.iter().map(|r| r.2).collect(),
                    rows.iter().map(|r| r.3).collect(),
                );
                let under = rows.iter().filter(|r| r.0 < 0.34).count();
                println!(
                    "  THE BANKFULL DEPTHS on {} channel links (past the channel head's 10⁵ m²) ({} under Li's data bound 0.34 m³/s): Q_bf p10/50/90 \
                 {:.3}/{:.3}/{:.3} m³/s; slope {:.4}/{:.4}/{:.4}; Parker H {:.2}/{:.2}/{:.2} m; Li H {:.2}/{:.2}/{:.2} m",
                    rows.len(),
                    under,
                    quant(&mut qs, 0.1),
                    quant(&mut qs, 0.5),
                    quant(&mut qs, 0.9),
                    quant(&mut ss, 0.1),
                    quant(&mut ss, 0.5),
                    quant(&mut ss, 0.9),
                    quant(&mut hp, 0.1),
                    quant(&mut hp, 0.5),
                    quant(&mut hp, 0.9),
                    quant(&mut hl, 0.1),
                    quant(&mut hl, 0.5),
                    quant(&mut hl, 0.9)
                );
                // ★ THE WATER'S SURFACE BY GRADUALLY VARIED FLOW (`fine::hydraulics::surface_up`, B338 R0) on the placeholder
                // gravel: the tree walked downstream first, each channel point's surface from its receiver's; a mouth (a receiver
                // with no surface: an outlet, a lake, the rim) at its own normal stage (the bench holds no outlet's level).
                {
                    use vd_terrain::fine::hydraulics::{
                        PARABOLA_PEAK, Reach, mean_stage, surface_up,
                    };
                    let mut reach_of: BTreeMap<u32, (Reach, f64)> = BTreeMap::new();
                    for (i, l) in bench.links.iter().enumerate() {
                        let q_bf = (0..n).map(|s| q[s][i]).fold(0.0f64, f64::max) / year_s;
                        let q_mean =
                            (0..n).map(|s| q[s][i]).sum::<f64>() / n.max(1) as f64 / year_s;
                        let Some(r) = by_point.get(&l.recv) else {
                            continue;
                        };
                        if area[i] < vd_terrain::fine::l1::CHANNEL_HEAD_AREA_M2
                            || q_bf <= 0.0
                            || l.link_m <= 0.0
                        {
                            continue;
                        }
                        let slope = ((l.bank_m - r.bank_m) / l.link_m).max(1.0e-5);
                        let Some((channel, bed)) =
                            vd_terrain::fine::hydraulics::channel_and_bed(q_bf, slope, g)
                        else {
                            continue;
                        };
                        reach_of.insert(
                            l.point,
                            (
                                Reach {
                                    thalweg_m: l.bank_m - PARABOLA_PEAK * channel.depth_m,
                                    q_m3_s: q_mean,
                                    channel,
                                    bed,
                                    link_m: l.link_m,
                                },
                                slope,
                            ),
                        );
                    }
                    let mut surface: BTreeMap<u32, f64> = BTreeMap::new();
                    let surface_t0 = std::time::Instant::now();
                    let (mut backwater, mut over, mut mouths) = (0usize, 0usize, 0usize);
                    let mut freeboard: Vec<f64> = Vec::new();
                    for p in &bench.order {
                        let Some(&(up, slope)) = reach_of.get(p) else {
                            continue;
                        };
                        let recv = by_point[p].recv;
                        let normal = mean_stage(up.q_m3_s, slope, up.channel, up.bed, g)
                            .map_or(0.0, |s| s.thalweg_m);
                        let ws = match (surface.get(&recv), reach_of.get(&recv)) {
                            (Some(&down_ws), Some(&(down, _))) => {
                                surface_up(down_ws, down, up, slope, g)
                            }
                            _ => {
                                mouths += 1;
                                up.thalweg_m + normal
                            }
                        };
                        if ws - up.thalweg_m > 1.05 * normal + 0.01 {
                            backwater += 1;
                        }
                        let bank = up.thalweg_m + PARABOLA_PEAK * up.channel.depth_m;
                        if ws > bank {
                            over += 1;
                        }
                        freeboard.push(bank - ws);
                        surface.insert(*p, ws);
                    }
                    println!(
                        "  THE SURFACE'S COST: {:.2} s",
                        surface_t0.elapsed().as_secs_f64()
                    );
                    println!(
                        "  THE WATER'S SURFACE (gradually varied flow, Lamb & Venditti's beds) on {} channel points: {backwater} held up \
                         over their normal stage by backwater, {mouths} mouths at their own normal stage, {over} over their bank; \
                         the bank over the surface p10/50/90 {:.3}/{:.3}/{:.3} m",
                        surface.len(),
                        quant(&mut freeboard, 0.1),
                        quant(&mut freeboard, 0.5),
                        quant(&mut freeboard, 0.9)
                    );
                }
                // ★ WHERE WATER FLOWS ALL YEAR (B338 R0; Prancevic & Kirchner 2019's `Q > T·S`): the subsurface's capacity under a
                // channel point the soil's transmissivity (B221's loam K_s × its node's soil depth) across the point's 16 m contour
                // times its slope; PERENNIAL where the driest season's flow passes it, INTERMITTENT where only some seasons do, DRY
                // where none does. Counted on the links' lengths.
                {
                    let mut soil: BTreeMap<u32, f64> = BTreeMap::new();
                    let (mut perennial, mut intermittent, mut dry) = (0.0f64, 0.0f64, 0.0f64);
                    for (i, l) in bench.links.iter().enumerate() {
                        let q_bf = (0..n).map(|s| q[s][i]).fold(0.0f64, f64::max) / year_s;
                        let Some(r) = by_point.get(&l.recv) else {
                            continue;
                        };
                        if area[i] < vd_terrain::fine::l1::CHANNEL_HEAD_AREA_M2
                            || q_bf <= 0.0
                            || l.link_m <= 0.0
                        {
                            continue;
                        }
                        let slope = ((l.bank_m - r.bank_m) / l.link_m).max(1.0e-5);
                        let z = node_of(&l.cell).map_or(0.0, |node| {
                            *soil.entry(node).or_insert_with(|| {
                                match vd_terrain::substance::node(&ctx, node, None) {
                                    Some(vd_terrain::substance::Ground::Land(gr)) => {
                                        gr.soil_m.map_or(0.0, |z| z.to_f64())
                                    }
                                    _ => 0.0,
                                }
                            })
                        });
                        let capacity =
                            vd_terrain::substance::SOIL_K_SAT_M_DAY / 86_400.0 * z * 16.0 * slope;
                        let q_min = (0..n).map(|s| q[s][i]).fold(f64::INFINITY, f64::min) / year_s;
                        if q_min > capacity {
                            perennial += l.link_m;
                        } else if q_bf > capacity {
                            intermittent += l.link_m;
                        } else {
                            dry += l.link_m;
                        }
                    }
                    let all = (perennial + intermittent + dry).max(1.0);
                    println!(
                        "  WHERE WATER FLOWS (Q > T·S, loam K_s × soil depth): of {:.1} km of channel, perennial {:.0} %, \
                         intermittent {:.0} %, dry {:.0} %",
                        all / 1000.0,
                        100.0 * perennial / all,
                        100.0 * intermittent / all,
                        100.0 * dry / all
                    );
                }
                let (mut w2, mut w64) = (widths[0].clone(), widths[1].clone());
                println!(
                    "  PARKER 2007's BANKFULL WIDTH: at D50 2 mm p10/50/90 {:.2}/{:.2}/{:.2} m; at 64 mm {:.2}/{:.2}/{:.2} m",
                    quant(&mut w2, 0.1),
                    quant(&mut w2, 0.5),
                    quant(&mut w2, 0.9),
                    quant(&mut w64, 0.1),
                    quant(&mut w64, 0.5),
                    quant(&mut w64, 0.9)
                );
                println!(
                    "  THE BED BY LAMB & VENDITTI: D50 p10/50/90 {:.2}/{:.2}/{:.2} mm; the channel width {:.2}/{:.2}/{:.2} m, depth \
                     {:.3}/{:.3}/{:.3} m",
                    1000.0 * quant(&mut grains, 0.1),
                    1000.0 * quant(&mut grains, 0.5),
                    1000.0 * quant(&mut grains, 0.9),
                    quant(&mut chan_w, 0.1),
                    quant(&mut chan_w, 0.5),
                    quant(&mut chan_w, 0.9),
                    quant(&mut chan_h, 0.1),
                    quant(&mut chan_h, 0.5),
                    quant(&mut chan_h, 0.9)
                );
                for (k, name) in ["gravel beds", "sand beds"].iter().enumerate() {
                    let (mut d, mut u, mut fr): (Vec<f64>, Vec<f64>, Vec<f64>) = (
                        stages[k].iter().map(|s| s.0).collect(),
                        stages[k].iter().map(|s| s.1).collect(),
                        stages[k].iter().map(|s| s.2).collect(),
                    );
                    let supercritical = stages[k].iter().filter(|s| s.2 > 1.0).count();
                    println!(
                        "  THE MEAN FLOW on {name} ({} links): thalweg p10/50/90 {:.3}/{:.3}/{:.3} m; surface speed {:.2}/{:.2}/{:.2} \
                         m/s; Froude {:.2}/{:.2}/{:.2} ({supercritical} over one)",
                        stages[k].len(),
                        quant(&mut d, 0.1),
                        quant(&mut d, 0.5),
                        quant(&mut d, 0.9),
                        quant(&mut u, 0.1),
                        quant(&mut u, 0.5),
                        quant(&mut u, 0.9),
                        quant(&mut fr, 0.1),
                        quant(&mut fr, 0.5),
                        quant(&mut fr, 0.9)
                    );
                }
                ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
                let at = |k: f64| {
                    ratios
                        .get(((ratios.len() as f64 - 1.0) * k) as usize)
                        .map_or(0.0, |r| r.0)
                };
                println!(
                    "  THE FORMATIVE DISCHARGE ({n} seasons): the wettest season's flow over the mean on {} channel points ≥ 1 m: \
                 min {:.2}, p10 {:.2}, median {:.2}, p90 {:.2}, max {:.2}",
                    ratios.len(),
                    at(0.0),
                    at(0.1),
                    at(0.5),
                    at(0.9),
                    at(1.0)
                );
            }
            println!("  width ≥ m | points | segments | length km | bits/point | KB coded");
            for w in WIDTHS_M {
                let (points, segments, km, bits) = measure(&bench.links, key, w);
                println!(
                    "  {w:>8.2} | {points:>6} | {segments:>8} | {km:>9.1} | {:>10.1} | {:>8.1}",
                    if points > 0 {
                        bits as f64 / points as f64
                    } else {
                        0.0
                    },
                    bits as f64 / 8.0 / 1_000.0
                );
            }
        }
    }
    // ★ `--finish` (B341 step 2): the first tile's 3 × 3 block solved by law, its finished list joined from the nine raw lists by each
    // cell's raster (`fine::river_list::finish`), and every river that ends inside the square without its own raster ending it counted.
    if let (true, Some(laws), Some(&key)) = (
        args.iter().any(|a| a == "--finish"),
        river_laws.as_ref(),
        law_lists.first().map(|(k, _)| k),
    ) {
        use vd_terrain::fine::river_list::{FINISH_RING, ListPoint, finish};
        vd_terrain::fine::carve::set_rivers_bench(
            vd_terrain::fine::carve::RIVERS_RUNOFF | vd_terrain::fine::carve::RIVERS_HYDRAULICS,
        );
        let geom = vd_terrain::fine::level::LevelGeom::of(FineLevel::L2, &body, &lattice)
            .expect("the level applies");
        let keys9 = vd_terrain::fine::finish::block_keys(key, geom);
        let at = std::time::Instant::now();
        let solved: Vec<
            Option<(
                TileKey,
                vd_terrain::fine::stitch::Field,
                Vec<vd_terrain::fine::river_list::ListLink>,
            )>,
        > = std::thread::scope(|sc| {
            let jobs: Vec<_> = keys9
                .iter()
                .map(|k| {
                    let (body, lattice, artifact, l1, beds) =
                        (&body, &lattice, &artifact, &l1, &beds);
                    sc.spawn(move || {
                        let k = (*k)?;
                        let t = vd_terrain::fine::l2::solve_l2_rivers(
                            body,
                            lattice,
                            artifact,
                            l1,
                            k,
                            OutletRule::Deltas,
                            Some(beds),
                            None,
                            Some(laws),
                        )?;
                        Some((
                            k,
                            vd_terrain::fine::tile::raw_field(k, geom, t.side, t.quarters),
                            t.links,
                        ))
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|j| j.join().expect("a solve"))
                .collect()
        });
        println!(
            "THE FINISHED LIST of {key:?}: the block solved in {} s",
            at.elapsed().as_secs()
        );
        let block: [Option<(TileKey, &vd_terrain::fine::stitch::Field)>; 9] =
            std::array::from_fn(|k| solved[k].as_ref().map(|(k, f, _)| (*k, f)));
        let raws: [Option<&[vd_terrain::fine::river_list::ListLink]>; 9] =
            std::array::from_fn(|k| solved[k].as_ref().map(|(_, _, l)| l.as_slice()));
        if let Some(picks) = vd_terrain::fine::finish::square_picks(block, geom, FINISH_RING) {
            let list = finish(raws, &picks, key, geom.side(), geom.n);
            let side = geom.side();
            let (x0, y0) = (i64::from(key.tx) * side, i64::from(key.ty) * side);
            let own_of = |p: ListPoint| {
                (p.face == key.face.index())
                    & (i64::from(p.i) >= x0)
                    & (i64::from(p.j) >= y0)
                    & (i64::from(p.i) < x0 + side)
                    & (i64::from(p.j) < y0 + side)
            };
            let froms: BTreeSet<ListPoint> = list.iter().map(|l| l.from).collect();
            // A river ending inside the square: its `to` in the square with no link from it, though some raster continues there.
            let continued_somewhere = |p: &ListPoint| {
                raws.iter()
                    .flatten()
                    .any(|r| r.iter().any(|l| l.from == *p))
            };
            let ends: Vec<&vd_terrain::fine::river_list::ListLink> = list
                .iter()
                .filter(|l| own_of(l.to) && !froms.contains(&l.to))
                .collect();
            let breaks = ends.iter().filter(|l| continued_somewhere(&l.to)).count();
            let centre_own = raws[4].map_or(0, |r| r.iter().filter(|l| own_of(l.from)).count());
            let bytes = vd_terrain::fine::river_list::encode(&list).expect("codes");
            println!(
                "  {} links (the centre's own solve {centre_own}); {} end inside the square, {breaks} of them where a raster goes on; {} B",
                list.len(),
                ends.len(),
                bytes.len()
            );
        } else {
            println!("  the block does not finish");
        }
    }
    // ★ `--seam` (G-RIVER-SEAM, B341 step 2): the first tile and its four edge neighbours finished from their 5 × 5 block of raw solves
    // (same face only), and every river that leaves a finished tile's square counted where the neighbour's finished list goes on from
    // its point, and where it does not though some raw solve does (a seam).
    if let (true, Some(laws), Some(&key)) = (
        args.iter().any(|a| a == "--seam"),
        river_laws.as_ref(),
        law_lists.first().map(|(k, _)| k),
    ) {
        use vd_terrain::fine::river_list::{FINISH_RING, ListLink, ListPoint, finish};
        vd_terrain::fine::carve::set_rivers_bench(
            vd_terrain::fine::carve::RIVERS_RUNOFF | vd_terrain::fine::carve::RIVERS_HYDRAULICS,
        );
        let geom = vd_terrain::fine::level::LevelGeom::of(FineLevel::L2, &body, &lattice)
            .expect("the level applies");
        let at = |dx: i32, dy: i32| TileKey {
            face: key.face,
            tx: key.tx + dx,
            ty: key.ty + dy,
        };
        let ring: Vec<(i32, i32)> = (-2..=2)
            .flat_map(|dy| (-2..=2).map(move |dx| (dx, dy)))
            .collect();
        let started = std::time::Instant::now();
        // Ten solves at a time (each holds a domain of some 600 000 points).
        let mut raws: BTreeMap<(i32, i32), (vd_terrain::fine::stitch::Field, Vec<ListLink>)> =
            BTreeMap::new();
        for batch in ring.chunks(10) {
            let done: Vec<_> = std::thread::scope(|sc| {
                let jobs: Vec<_> = batch
                    .iter()
                    .map(|&(dx, dy)| {
                        let (body, lattice, artifact, l1, beds) =
                            (&body, &lattice, &artifact, &l1, &beds);
                        let k = at(dx, dy);
                        sc.spawn(move || {
                            let t = vd_terrain::fine::l2::solve_l2_rivers(
                                body,
                                lattice,
                                artifact,
                                l1,
                                k,
                                OutletRule::Deltas,
                                Some(beds),
                                None,
                                Some(laws),
                            )?;
                            Some((
                                (dx, dy),
                                (
                                    vd_terrain::fine::tile::raw_field(k, geom, t.side, t.quarters),
                                    t.links,
                                ),
                            ))
                        })
                    })
                    .collect();
                jobs.into_iter()
                    .filter_map(|j| j.join().expect("a solve"))
                    .collect()
            });
            raws.extend(done);
        }
        println!(
            "G-RIVER-SEAM around {key:?}: {} raw solves in {} s",
            raws.len(),
            started.elapsed().as_secs()
        );
        let finished = |(cx, cy): (i32, i32)| -> Option<Vec<ListLink>> {
            let mut block: [Option<(TileKey, &vd_terrain::fine::stitch::Field)>; 9] = [None; 9];
            let mut lists: [Option<&[ListLink]>; 9] = [None; 9];
            for (slot, (dx, dy)) in (-1..=1)
                .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                .enumerate()
            {
                let (f, l) = raws.get(&(cx + dx, cy + dy))?;
                block[slot] = Some((at(cx + dx, cy + dy), f));
                lists[slot] = Some(l.as_slice());
            }
            let picks = vd_terrain::fine::finish::square_picks(block, geom, FINISH_RING)?;
            Some(finish(lists, &picks, at(cx, cy), geom.side(), geom.n))
        };
        let side = geom.side();
        let square_of = |p: ListPoint| -> Option<(i32, i32)> {
            (p.face == key.face.index()).then(|| {
                (
                    (i64::from(p.i).div_euclid(side) - i64::from(key.tx)) as i32,
                    (i64::from(p.j).div_euclid(side) - i64::from(key.ty)) as i32,
                )
            })
        };
        let tiles: Vec<(i32, i32)> = vec![(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)];
        let lists: BTreeMap<(i32, i32), Vec<ListLink>> = tiles
            .iter()
            .filter_map(|&t| finished(t).map(|l| (t, l)))
            .collect();
        let froms: BTreeMap<(i32, i32), BTreeSet<ListPoint>> = lists
            .iter()
            .map(|(t, l)| (*t, l.iter().map(|x| x.from).collect()))
            .collect();
        let any_raw: BTreeSet<ListPoint> = raws
            .values()
            .flat_map(|(_, l)| l.iter().map(|x| x.from))
            .collect();
        let (mut crossing, mut going_on, mut seams) = (0usize, 0usize, 0usize);
        for l in lists.get(&(0, 0)).into_iter().flatten() {
            let Some(t) = square_of(l.to).filter(|t| *t != (0, 0)) else {
                continue;
            };
            let Some(theirs) = froms.get(&t) else {
                continue;
            };
            crossing += 1;
            if theirs.contains(&l.to) {
                going_on += 1;
            } else if any_raw.contains(&l.to) {
                seams += 1;
            }
        }
        println!(
            "  {} finished tiles; the centre's rivers leaving into a finished neighbour: {crossing}, going on there {going_on}, \
             stopping where a raw solve goes on (seams) {seams}",
            lists.len()
        );
    }
    if let [(ka, a), (kb, b), ..] = law_lists.as_slice() {
        use vd_terrain::fine::river_list::ListPoint;
        let by_from =
            |v: &[vd_terrain::fine::river_list::ListLink]| -> BTreeMap<ListPoint, ListPoint> {
                v.iter().map(|l| (l.from, l.to)).collect()
            };
        let (ma, mb) = (by_from(a), by_from(b));
        // The points both solves' channels pass through, and where each solve's channel points have no channel in the other's.
        let both = ma.keys().filter(|p| mb.contains_key(p)).count();
        let same = ma.iter().filter(|(p, t)| mb.get(p) == Some(t)).count();
        // The band each solve's own channels stand in that the other's domain covers: the cells either solve lists a point of.
        let cells = |m: &BTreeMap<ListPoint, ListPoint>| -> BTreeSet<(u8, i32, i32)> {
            m.keys().map(|p| (p.face, p.i, p.j)).collect()
        };
        let (ca, cb) = (cells(&ma), cells(&mb));
        let overlap: BTreeSet<_> = ca.intersection(&cb).copied().collect();
        let a_in = ma
            .keys()
            .filter(|p| overlap.contains(&(p.face, p.i, p.j)))
            .count();
        let b_in = mb
            .keys()
            .filter(|p| overlap.contains(&(p.face, p.i, p.j)))
            .count();
        println!(
            "THE NEIGHBOURS' AGREEMENT {ka:?} / {kb:?}: {both} channel points in both lists, {same} with the same receiver ({:.1} %); \
             in the cells both list: {a_in} points of the first, {b_in} of the second",
            100.0 * same as f64 / both.max(1) as f64
        );
    }
}

/// The finished 128 m tiles of `keys` the store holds, as the shard's book.
fn load(
    store: &vd_io_prod::store::RedbStore,
    body: &vd_terrain::BodyDefinition,
    lattice: &MacroLattice,
    artifact: &vd_terrain::artifact::Artifact,
    keys: &[TileKey],
) -> FineBook {
    let level = FineLevel::L1;
    let mut book = FineBook::new(level, body, lattice, artifact.sea_m).expect("the level applies");
    // `VD_BENCH_L1_WORD` (hex): the 128 m tiles stored under an older fine version's word (a bench of a later change on them).
    let input = std::env::var("VD_BENCH_L1_WORD")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or_else(|| input_word_of(level, artifact.digest()));
    for &key in keys {
        let at = FineAt {
            form: FineForm::Finished,
            input,
            level: level.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        let Ok(Some(bytes)) = read_fine_record(store, &at) else {
            continue;
        };
        if let Some((_, w)) = decode_water_levels(&bytes, level) {
            assert!(book.insert_water_from(key, 0, w), "a stored tile is held");
        }
    }
    book
}

/// A digest of a solved 128 m tile's every output (heights, water, rivers, shares, links), for a same-bytes check of a speed change.
fn tile_digest(t: &vd_terrain::fine::l1::L1Tile) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    t.quarters.iter().for_each(|&v| eat(v as u64));
    t.water.iter().for_each(|&v| eat(v as u64));
    t.river.iter().for_each(|&v| eat(v as u64));
    t.river_share.iter().for_each(|&v| eat(u64::from(v)));
    t.spills
        .iter()
        .for_each(|&(a, b)| eat(u64::from(a) ^ ((b as u64) << 32)));
    t.deltas.iter().for_each(|&v| eat(v));
    for l in &t.links {
        eat(format!("{l:?}").len() as u64);
        for b in format!("{l:?}").bytes() {
            eat(u64::from(b));
        }
    }
    h
}
