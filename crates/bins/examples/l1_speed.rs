//! ★ THE 128 m SOLVE'S SPEED BENCH (ruling B356: the world solve's speed, the cuts that keep the bytes first). Each named 128 m
//! tile is solved as the home planet's shard solves it (`fine_source::solve_game`'s rivers path: the bedrock view, the world's
//! alluvial fill, the rivers' laws on the climate record's seasons, [`OutletRule::Deltas`], the game's river and hillslope
//! switches; no lake's fine level), and its wall time, rounds and a digest of every output printed — a speed change keeps
//! every digest. A bench only: nothing is written to the store.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store> cargo run --release -p vd-bins --example l1_speed -- FACE:TX:TY …
//! [--threads N] [--tile-threads N]` (the tiles shared over N threads at once; one by default, for a clean per-tile time; each tile
//! on N threads of its own, B381).

use std::collections::BTreeMap;
use std::sync::Mutex;

use vd_core::pose::RealmId;
use vd_terrain::fine::l1::{AlluvialFill, OutletRule, TileKey};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a count"));
    let keys: Vec<TileKey> = args
        .iter()
        .filter(|a| a.matches(':').count() == 2)
        .map(|a| {
            let v: Vec<&str> = a.split(':').collect();
            TileKey {
                face: vd_seed::bend::Face::from_index(v[0].parse().expect("a face"))
                    .expect("a face"),
                tx: v[1].parse().expect("tx"),
                ty: v[2].parse().expect("ty"),
            }
        })
        .collect();
    assert!(
        !keys.is_empty() || args.iter().any(|a| a == "--random" || a == "--block"),
        "FACE:TX:TY … [--threads N] [--trace] [--random N]"
    );
    let trace = args.iter().any(|a| a == "--trace");
    // `--tile-threads N` (B381): each tile solved on N threads of its own (a view's own tiles); one by default, as the precompute.
    let tile_threads: usize = args
        .iter()
        .position(|a| a == "--tile-threads")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a count"));
    // `--random N`: N tiles drawn over the whole body (a fixed seed), in place of or beside the named ones.
    let random: usize = args
        .iter()
        .position(|a| a == "--random")
        .and_then(|i| args.get(i + 1))
        .map_or(0, |v| v.parse().expect("a count"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let mut keys = keys;
    {
        let tiles_per_edge = (lattice.edge as i32) / vd_terrain::fine::l1::TILE_NODES;
        let mut x = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..random {
            let f = (next() % 6) as u8;
            let tx = (next() % tiles_per_edge as u64) as i32;
            let ty = (next() % tiles_per_edge as u64) as i32;
            keys.push(TileKey {
                face: vd_seed::bend::Face::from_index(f).expect("a face"),
                tx,
                ty,
            });
        }
    }
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    // The game's switches, set before the first solve as the shard sets them.
    let _ = vd_bins::lowland_fill::hillslope_bench();
    let _ = vd_bins::lowland_fill::rivers_bench();
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");
    let solve_words = vd_bins::solve_words_of(&charter);
    let words = vd_terrain::substance::SubstanceWords::of(&solve_words);
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .expect("the climate record is stored");
    let wet = vd_terrain::substance::WetClimate::new(&record, &words).expect("a wet climate");
    let bed = vd_terrain::fine::l1::bedrock_view(&artifact, &lattice);
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let (fill, bench_fill) = vd_bins::lowland_fill::of_world(&lattice, &bed, cores);
    let smooth = vd_bins::lowland_fill::smooth_top(fill.is_some() & !bench_fill);
    let seasons = vd_terrain::fine::hydraulics::RecordSeasons {
        wet: &wet,
        record: &record,
        artifact: &artifact,
        lattice: &lattice,
        words,
    };
    let laws = vd_terrain::fine::hydraulics::RiverLaws {
        seasons: &seasons,
        year_s: solve_words.year_s as f64,
    };
    let thickness = |n: u32| {
        vd_terrain::Gf::from_f64(f64::from(
            fill.as_ref()
                .and_then(|(_, t)| t.get(n as usize).copied())
                .unwrap_or(0.0),
        ))
    };
    let alluvial = fill.as_ref().map(|_| AlluvialFill {
        top: &bed,
        thickness_m: &thickness,
        smooth,
    });
    let rock = fill.as_ref().map_or(&bed, |(b, _)| b.as_ref());
    let levels = BTreeMap::new();
    // ★ `--block F:TX:TY …` (B357 (C)): each 3 × 3 block from its lower tile, its domains and rounds as one square of 28 nodes against
    // its nine tiles' own 12-node squares (one thread, in turn).
    let blocks: Vec<(u8, i32, i32)> = args
        .iter()
        .position(|a| a == "--block")
        .map(|i| {
            args[i + 1..]
                .iter()
                .take_while(|a| a.matches(':').count() == 2)
                .map(|a| {
                    let v: Vec<&str> = a.split(':').collect();
                    (
                        v[0].parse().expect("f"),
                        v[1].parse().expect("tx"),
                        v[2].parse().expect("ty"),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    if !blocks.is_empty() {
        let (tn, bn) = (
            vd_terrain::fine::l1::TILE_NODES,
            vd_terrain::fine::l1::BUFFER_NODES,
        );
        // (The bench's clock: the generator reads none.)
        let started = std::time::Instant::now();
        let clock = || started.elapsed().as_secs_f64();
        for &(f, tx, ty) in &blocks {
            let face = vd_seed::bend::Face::from_index(f).expect("a face");
            let mut tiles = (0.0, 0.0, 0usize, 0usize, 0usize, 0usize);
            for dy in 0..3 {
                for dx in 0..3 {
                    let at = ((tx + dx) * tn - bn, (ty + dy) * tn - bn);
                    if let Some((a, b, c, r, p)) = vd_terrain::fine::l1::bench_square_rounds(
                        &body,
                        &lattice,
                        rock,
                        alluvial.as_ref(),
                        face,
                        at,
                        tn + 2 * bn,
                        &clock,
                    ) {
                        tiles = (
                            tiles.0 + a,
                            tiles.1 + b,
                            tiles.2.max(c),
                            tiles.3.max(r),
                            tiles.4 + p,
                            tiles.5 + r,
                        );
                    }
                }
            }
            let at = (tx * tn - bn, ty * tn - bn);
            let block = vd_terrain::fine::l1::bench_square_rounds(
                &body,
                &lattice,
                rock,
                alluvial.as_ref(),
                face,
                at,
                3 * tn + 2 * bn,
                &clock,
            );
            println!(
                "BLOCK {f}:{tx}:{ty} nine tiles: domains {:.2} s + rounds {:.2} s = {:.2} s, {} points, fine rounds max {} (sum {}), coarse max {}",
                tiles.0,
                tiles.1,
                tiles.0 + tiles.1,
                tiles.4,
                tiles.3,
                tiles.5,
                tiles.2
            );
            if let Some((a, b, c, r, p)) = block {
                println!(
                    "BLOCK {f}:{tx}:{ty} one square: domains {a:.2} s + rounds {b:.2} s = {:.2} s, {p} points, fine rounds {r}, coarse {c}",
                    a + b
                );
            }
        }
        return;
    }
    println!(
        "THE 128 m SOLVE'S SPEED: {} tile(s) on {threads} thread(s), the fill {}",
        keys.len(),
        if fill.is_some() { "on" } else { "off" }
    );
    let next = Mutex::new(0usize);
    let results: Mutex<Vec<(usize, TileKey, f64, Option<(u64, Vec<usize>)>)>> =
        Mutex::new(Vec::new());
    let all = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                loop {
                    let i = {
                        let mut n = next.lock().expect("the counter");
                        let i = *n;
                        *n += 1;
                        i
                    };
                    let Some(&key) = keys.get(i) else {
                        break;
                    };
                    // `--trace` (one thread): each fine round's settle reading (the largest held node mean's move, m).
                    if trace {
                        vd_terrain::fine::l1::trace_rounds(true);
                    }
                    let at = std::time::Instant::now();
                    let tile = vd_terrain::fine::l1::solve_l1_rivers_on(
                        &body,
                        &lattice,
                        rock,
                        key,
                        OutletRule::Deltas,
                        &levels,
                        alluvial.as_ref(),
                        &laws,
                        tile_threads,
                    );
                    let secs = at.elapsed().as_secs_f64();
                    let out = tile.as_ref().map(|t| (tile_digest(t), t.passes.clone()));
                    println!(
                        "  {key:?} in {secs:.2} s: {}",
                        out.as_ref().map_or("no tile".to_string(), |(d, p)| format!(
                            "digest {d:016x}, final rounds {}, passes {p:?}",
                            p.last().copied().unwrap_or(0)
                        ))
                    );
                    if trace {
                        let tr = vd_terrain::fine::l1::take_rounds_trace();
                        let last: Vec<f64> = tr
                            .split(|x| x.is_nan())
                            .filter(|c| !c.is_empty())
                            .last()
                            .map(<[f64]>::to_vec)
                            .unwrap_or_default();
                        let hold = vd_terrain::fine::l1::take_rounds_hold();
                        let _ = vd_terrain::fine::l1::take_rounds_nodes();
                        let tail = &hold[hold.len().saturating_sub(last.len())..];
                        if let Some((worst, rms, far, n)) = tail.last() {
                            println!(
                                "  HOLD {}:{}:{} the last round: worst {worst:+.1} m, rms {rms:.1} m, {far} of {n} held nodes off by over 50 m",
                                key.face.index(),
                                key.tx,
                                key.ty
                            );
                        }
                        println!(
                            "  TRACE {}:{}:{} moved/over: {}",
                            key.face.index(),
                            key.tx,
                            key.ty,
                            last.iter()
                                .zip(tail)
                                .enumerate()
                                .map(|(r, (m, h))| format!("{}:{m:.1}/{}", r + 1, h.2))
                                .collect::<Vec<_>>()
                                .join(" ")
                        );
                    }
                    results.lock().expect("the results").push((i, key, secs, out));
                }
            });
        }
    });
    let mut r = results.into_inner().expect("the results");
    r.sort_by_key(|x| x.0);
    let total: f64 = r.iter().map(|x| x.2).sum();
    // The process's peak resident memory (macOS reports bytes; the solves' own peak, the store's map beside it).
    let peak_mb = {
        // SAFETY: `getrusage` fills the zeroed struct it is given; nothing else reads or writes it.
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        let ok = unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut u) } == 0;
        if ok {
            u.ru_maxrss as f64 / 1.0e6
        } else {
            f64::NAN
        }
    };
    println!(
        "TOTAL {total:.2} s of solving over {} tile(s), {:.2} s wall, peak {peak_mb:.0} MB resident",
        r.len(),
        all.elapsed().as_secs_f64()
    );
    for (_, key, secs, out) in &r {
        println!(
            "DIGEST {}:{}:{} {} {secs:.2}",
            key.face.index(),
            key.tx,
            key.ty,
            out.as_ref()
                .map_or("none".to_string(), |(d, _)| format!("{d:016x}"))
        );
    }
}

/// A digest of a solved 128 m tile's every output (heights, water, rivers, shares, spills, deltas, links) — `river_list`'s.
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
        let s = format!("{l:?}");
        eat(s.len() as u64);
        for b in s.bytes() {
            eat(u64::from(b));
        }
    }
    h
}
