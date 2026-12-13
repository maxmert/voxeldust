//! ★ THE PLANTS' P0 BENCH (rulings B385–B389; the design `docs/investigation/2026-12-12/stateless_plants_design.md` §9). A
//! READING: nothing is drawn, written or sent, the world does not move. The home planet's stored world (its rows, its climate
//! record, its finished 16 m tiles) is read back with the cluster down, as `canopy_table_bench` does, and TODAY's placement — the
//! game's own path, `try_trees::rect_trees` with its shrubs — runs over WHOLE 16 m tiles in blocks of the far tiles' size
//! (512 trees' cells, ~1 km), the blocks spread over every core. It answers the design's first numbers:
//!
//! 1. THE COST: each block's time on its thread (core-seconds) and the tile's wall time on the cores, per tile and per km²;
//! 2. THE COUNTS: trees and shrubs a tile, and their check — every plant is named by its candidate (its level's cell and index),
//!    the foot's miss from the candidate's direction printed (nought);
//! 3. THE RECORDS' SIZE (§5 item 3): the trees and the shrubs each coded against their RAW candidates — the stood candidates'
//!    gaps in the tile's raster order by a Rice code (its best parameter), then each fact a stream through the tiles' adaptive
//!    Rice coder (`vd_terrain::fine::coder`, LOCO-I's prediction): the species, the height (0.25 m), the stem (1 cm), the crown
//!    (0.25 m), the dead flag, the canopy share (1/255), the variant;
//! 4. THE FIELDS' SIZE (§5 item 1): the client's canopy plane of the tile (`Field::canopy_plane_cells`, the game's table law),
//!    each part at 1/255 through the same coder; beside them the finished 16 m tile's own stored bytes.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store file, the cluster down> cargo run --release -p vd-bins --features render
//! --example plants_p0 -- --tiles f:tx:ty,… [--threads N] [--blocks N] [--screen N]`
//!
//! `--blocks N` places only the first N blocks of each tile (in a spread order) and scales the tile's numbers by the share;
//! `--screen N` (no `--tiles`) builds N stored tiles' planes and takes the most forested, a savanna and a middle one.

use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use vd_client::artifact_book::ArtifactReceiver;
use vd_client::ecotone::{Field, PLANE_PART_NAMES, PLANE_PARTS, PlaneLaw};
use vd_client_render::plants_bench::{BenchPlant, plants_of_rect};
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::{input_word_of, water_range_record};
use vd_terrain::forest;
use vd_terrain::substance::SubstanceWords;
use vd_wire::channels::BulkMsg;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// A block's side in trees' cells by default (the far tiles' 512: ~1 km on the home planet); `--block N` another.
const BLOCK_DEFAULT: i32 = 512;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let threads: usize = flag("--threads").map_or_else(
        || std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
        |v| v.parse().expect("a count"),
    );
    let blocks_max: Option<usize> = flag("--blocks").map(|v| v.parse().expect("a count"));
    let with_shrubs = !args.iter().any(|a| a == "--no-shrubs");
    // ★ (B391 step 2: each block placed by the generator's law too — `vd_terrain::plants::trees::rect_plants` — and the two sets
    // of standing plants compared by their candidates.)
    let generator = args.iter().any(|a| a == "--generator");
    let block: i32 = flag("--block").map_or(BLOCK_DEFAULT, |v| v.parse().expect("a side"));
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

    let level = FineLevel::L2;
    let input = input_word_of(level, artifact.digest());
    let stored = stored_tiles(&store, input, level);
    println!(
        "THE PLANTS' P0 BENCH (B385–B389): {} finished 16 m tiles stored; {threads} threads",
        stored.len()
    );
    let candidates: Vec<TileKey> = match &named {
        Some(t) => t.clone(),
        None => {
            let every = (stored.len() / screen.max(1)).max(1);
            stored.iter().copied().step_by(every).take(screen).collect()
        }
    };
    let mut held: BTreeSet<TileKey> = BTreeSet::new();
    let mut tile_bytes: std::collections::BTreeMap<TileKey, usize> = Default::default();
    for key in &candidates {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let k = TileKey {
                    face: key.face,
                    tx: key.tx + dx,
                    ty: key.ty + dy,
                };
                if stored.binary_search(&k).is_ok() && held.insert(k) {
                    let n = load(&mut rx, &store, realm, (level, input), k);
                    tile_bytes.insert(k, n);
                }
            }
        }
    }
    let book = rx.book();
    let cache = book.get(realm).expect("the receiver holds the artifact");
    vd_client::ecotone::set_charter(realm, vd_client::surface::charter_words(&charter));
    let words = SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..SubstanceWords::of(&vd_client::surface::charter_words(&charter))
    };
    let field = || Field::new(&body, cache, realm, &lattice, words).expect("the laws read");

    // ---- the tiles: named, or a screen's three ------------------------------------------------------------------------------
    let tiles: Vec<(String, TileKey)> = if named.is_some() {
        candidates
            .iter()
            .map(|k| ("named".to_owned(), *k))
            .collect()
    } else {
        let mut read: Vec<(TileKey, f64, f64)> = Vec::new();
        for &key in &candidates {
            let Some(p) = field().canopy_plane_cells(key.face, (key.tx, key.ty), PlaneLaw::Table)
            else {
                continue;
            };
            let (mut t, mut g, mut n) = (0.0f64, 0.0f64, 0.0f64);
            for c in p.cells.iter().flatten() {
                t += c[0];
                g += c[3];
                n += 1.0;
            }
            let (t, g) = (t / n.max(1.0), g / n.max(1.0));
            println!(
                "screen {:?} {} {}: trees {t:.3} grass {g:.3}",
                key.face, key.tx, key.ty
            );
            read.push((key, t, g));
        }
        let mut out = Vec::new();
        if let Some(k) = read.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            out.push(("forest".to_owned(), k.0));
        }
        if let Some(k) = read
            .iter()
            .filter(|r| (0.02..0.25).contains(&r.1))
            .max_by(|a, b| a.2.total_cmp(&b.2))
        {
            out.push(("savanna".to_owned(), k.0));
        }
        let mut by_t = read.clone();
        by_t.sort_by(|a, b| a.1.total_cmp(&b.1));
        if let Some(k) = by_t.get(by_t.len() / 2) {
            out.push(("middle".to_owned(), k.0));
        }
        out
    };

    let side = cache.finer().expect("a 16 m book").side() as i32;
    let n_tree = body.ladder().cells_per_edge(forest::TREE_RUNG) as i64;
    let n_l2 = body.ladder().cells_per_edge(level.rung()) as i64;
    let ratio = (n_tree / n_l2) as i32;
    let cell_m = body.radius_m() * std::f64::consts::FRAC_PI_2 / n_tree as f64;
    println!(
        "a 16 m tile: {side} cells, {} trees' cells a side ({:.0} m); blocks of {block} ({:.0} m)",
        side * ratio,
        f64::from(side * ratio) * cell_m,
        f64::from(block) * cell_m
    );

    for (label, key) in tiles {
        // The tile's fields: its canopy plane, each part at 1/255 through the coder.
        let started = Instant::now();
        let plane = field().canopy_plane_cells(key.face, (key.tx, key.ty), PlaneLaw::Table);
        let plane_s = started.elapsed().as_secs_f64();
        let mut part_bytes = [0usize; PLANE_PARTS];
        let mut held_cells = 0usize;
        if let Some(p) = &plane {
            let mask: Vec<bool> = p.cells.iter().map(Option::is_some).collect();
            held_cells = mask.iter().filter(|m| **m).count();
            for (part, out) in part_bytes.iter_mut().enumerate() {
                let q: Vec<i32> = p
                    .cells
                    .iter()
                    .map(|c| c.map_or(0, |c| (c[part] * 255.0).round() as i32))
                    .collect();
                *out = vd_terrain::fine::coder::encode_masked(&q, &mask, p.side, p.side)
                    .map_or(0, |b| b.len());
            }
        }

        // The tile's blocks, spread over the cores.
        let per = side * ratio / block;
        let (i_base, j_base) = (key.tx * side * ratio, key.ty * side * ratio);
        let mut order: Vec<(i32, i32)> = (0..per)
            .flat_map(|b| (0..per).map(move |a| (a, b)))
            .collect();
        // A spread order: a stride prime to the count, so `--blocks N` samples the whole tile.
        let stride = (1..order.len())
            .rev()
            .find(|s| gcd(*s, order.len()) == 1 && *s < order.len() * 2 / 3)
            .unwrap_or(1);
        order = (0..order.len())
            .map(|n| order[(n * stride) % order.len()])
            .collect();
        let take = blocks_max.map_or(order.len(), |m| m.min(order.len()));
        let next = AtomicUsize::new(0);
        let found: Mutex<Vec<BenchPlant>> = Mutex::new(Vec::new());
        let gen_found: Mutex<Vec<(bool, u8, i32, i32, u8)>> = Mutex::new(Vec::new());
        let gen_s = Mutex::new(0.0f64);
        let field_laws = generator.then(|| {
            std::sync::Arc::new(
                vd_terrain::plants::field::FieldLaws::new(
                    &body,
                    cache.wind().expect("the climate record"),
                    (&vd_client::surface::charter_words(&charter), &words),
                    cache.head.sea_m,
                )
                .expect("the generator's laws"),
            )
        });
        let times: Mutex<Vec<(f64, (u64, u64, u64), (u64, u64, u64))>> = Mutex::new(Vec::new());
        let wall = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut law = field_laws.as_ref().map(|l| {
                        vd_terrain::plants::field::LawField::new(
                            std::sync::Arc::clone(l),
                            (&lattice, &**cache.tiles()),
                            words,
                            cache.head.sea_m,
                        )
                    });
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        if n >= take {
                            break;
                        }
                        let (a, b) = order[n];
                        let i0 = i_base + a * block;
                        let j0 = j_base + b * block;
                        let t = Instant::now();
                        let plants = plants_of_rect(
                            realm,
                            (&body, cache, words),
                            key.face,
                            (i0, i0 + block, j0, j0 + block),
                            with_shrubs,
                        );
                        let dt = t.elapsed().as_secs_f64();
                        times.lock().expect("times").push((
                            dt,
                            vd_client_render::plants_bench::last_stages(),
                            vd_client_render::plants_bench::last_split(),
                        ));
                        if let Some(p) = plants {
                            found.lock().expect("found").extend(p);
                        }
                        if let Some(law) = law.as_mut() {
                            let t = Instant::now();
                            let got = vd_terrain::plants::trees::rect_plants(
                                law,
                                &body,
                                cache.finer().expect("a 16 m book"),
                                key.face,
                                (i0, i0 + block, j0, j0 + block),
                            )
                            .unwrap_or_default();
                            *gen_s.lock().expect("gen") += t.elapsed().as_secs_f64();
                            gen_found.lock().expect("gen").extend(got.iter().map(|t| {
                                (
                                    matches!(
                                        t.species,
                                        vd_terrain::forest::Species::DwarfPine
                                            | vd_terrain::forest::Species::Willow
                                    ),
                                    t.cell.face,
                                    t.cell.i,
                                    t.cell.j,
                                    t.k,
                                )
                            }));
                        }
                    }
                });
            }
        });
        let wall_s = wall.elapsed().as_secs_f64();
        let plants = found.into_inner().expect("found");
        if generator {
            let ours: std::collections::BTreeSet<_> =
                gen_found.into_inner().expect("gen").into_iter().collect();
            let theirs: std::collections::BTreeSet<_> = plants
                .iter()
                .map(|p| (p.shrub, p.face, p.i, p.j, p.k))
                .collect();
            let both = ours.intersection(&theirs).count();
            println!(
                "  the generator against the client: {} plants both, {} the client's only, {} the generator's only; the generator {:.1} core-s",
                both,
                theirs.len() - both,
                ours.len() - both,
                gen_s.into_inner().expect("gen")
            );
        }
        let mut times = times.into_inner().expect("times");
        times.sort_by(|a, b| a.0.total_cmp(&b.0));
        let core_s: f64 = times.iter().map(|t| t.0).sum();
        let share = take as f64 / order.len() as f64;
        let stages = times.iter().fold((0u64, 0u64, 0u64), |a, t| {
            (a.0 + t.1.0, a.1 + t.1.1, a.2 + t.1.2)
        });
        let split = times.iter().fold((0u64, 0u64, 0u64), |a, t| {
            (a.0 + t.2.0, a.1 + t.2.1, a.2 + t.2.2)
        });
        let km2 = (f64::from(side * ratio) * cell_m / 1000.0).powi(2) * share;

        let (trees, shrubs): (Vec<BenchPlant>, Vec<BenchPlant>) =
            plants.iter().partition(|p| !p.shrub);
        let miss = plants.iter().map(|p| p.miss).fold(0.0f64, f64::max);
        // Every plant's identity and facts, sorted, in one FNV-1a digest (the before/after proof of an exact cure).
        let mut keyed: Vec<String> = plants
            .iter()
            .map(|p| {
                format!(
                    "{} {} {} {} {} {} {:x} {:x} {:x} {} {:x} {:?}",
                    p.shrub,
                    p.face,
                    p.j,
                    p.i,
                    p.k,
                    p.species,
                    p.height_m.to_bits(),
                    p.stem_cm.to_bits(),
                    p.crown_m.to_bits(),
                    p.dead,
                    p.canopy.to_bits(),
                    p.variant
                )
            })
            .collect();
        keyed.sort();
        let digest = keyed.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
            x.bytes()
                .chain(std::iter::once(b'\n'))
                .fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
        });
        let tree_code = code_records(&trees, (i_base, j_base), side * ratio);
        let shrub_code = code_records(&shrubs, (i_base * 2, j_base * 2), side * ratio * 2);
        let scale = 1.0 / share;

        println!();
        println!(
            "== {label} {:?} {} {} — {} of {} blocks ({:.0} %), {:.1} km²",
            key.face,
            key.tx,
            key.ty,
            take,
            order.len(),
            share * 100.0,
            km2
        );
        println!(
            "  cost: {core_s:.1} core-s placed ({:.2} core-s a km²; block median {:.2} s, max {:.2} s), wall {wall_s:.1} s on {threads}",
            core_s / km2.max(1e-9),
            times.get(times.len() / 2).map_or(0.0, |t| t.0),
            times.last().map_or(0.0, |t| t.0)
        );
        println!(
            "        stages: setup {:.1} s, the law's placement {:.1} s, the ground and turn {:.1} s (core-s)",
            stages.0 as f64 * 1e-9,
            stages.1 as f64 * 1e-9,
            stages.2 as f64 * 1e-9
        );
        println!(
            "        inside the placement: the points' canopy shares {:.1} s over {} calls ({:.1} µs a call), the stands {:.1} s; the rest (Matérn, the seed shadows, the draws) {:.1} s",
            split.0 as f64 * 1e-9,
            split.2,
            split.0 as f64 * 1e-3 / (split.2.max(1)) as f64,
            split.1 as f64 * 1e-9,
            (stages.1 as f64 - split.0 as f64 - split.1 as f64) * 1e-9
        );
        println!(
            "        the whole tile: ~{:.0} core-s (×{scale:.2}); its canopy plane {plane_s:.1} s ({held_cells} cells held)",
            core_s * scale
        );
        println!("  digest of every plant: {digest:016x}");
        println!(
            "  counts: {} trees ({:.0} a ha), {} shrubs ({:.0} a ha); the feet's largest miss from their candidates {miss:.2e} m",
            trees.len(),
            trees.len() as f64 / (km2 * 100.0).max(1e-9),
            shrubs.len(),
            shrubs.len() as f64 / (km2 * 100.0).max(1e-9)
        );
        for (what, c, n) in [
            ("trees", &tree_code, trees.len()),
            ("shrubs", &shrub_code, shrubs.len()),
        ] {
            let total: usize = c.iter().map(|x| x.1).sum();
            println!(
                "  {what} record: {:.1} KB ({:.2} B a plant) — {}; the whole tile ~{:.0} KB",
                total as f64 / 1024.0,
                total as f64 / (n.max(1)) as f64,
                c.iter()
                    .map(|(name, b)| format!("{name} {b}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                total as f64 * scale / 1024.0
            );
        }
        let fields: usize = part_bytes.iter().sum();
        println!(
            "  fields (the canopy plane at 1/255): {:.1} KB — {}",
            fields as f64 / 1024.0,
            PLANE_PART_NAMES
                .iter()
                .zip(part_bytes)
                .map(|(n, b)| format!("{n} {:.1}", b as f64 / 1024.0))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "  beside: the finished 16 m tile's stored bytes {:.1} KB",
            tile_bytes.get(&key).copied().unwrap_or(0) as f64 / 1024.0
        );
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A record coded against its raw candidates: the stood candidates' gaps in the tile's raster order (`(j·w + i)·4 + k`) by a
/// Rice code at its best parameter, then each fact a stream through the tiles' adaptive coder. Bytes by part.
fn code_records(plants: &[BenchPlant], (i0, j0): (i32, i32), w: i32) -> Vec<(&'static str, usize)> {
    let mut sorted: Vec<(i64, BenchPlant)> = plants
        .iter()
        .map(|p| {
            let idx =
                (i64::from(p.j - j0) * i64::from(w) + i64::from(p.i - i0)) * 4 + i64::from(p.k);
            (idx, *p)
        })
        .collect();
    sorted.sort_by_key(|x| x.0);
    sorted.dedup_by_key(|x| x.0);
    let mut gaps = Vec::with_capacity(sorted.len());
    let mut last = -1i64;
    for (idx, _) in &sorted {
        gaps.push((idx - last - 1) as u64);
        last = *idx;
    }
    let rice = (0..40u32)
        .map(|k| {
            gaps.iter()
                .map(|g| (g >> k) + 1 + u64::from(k))
                .sum::<u64>()
        })
        .min()
        .unwrap_or(0);
    let stream = |f: &dyn Fn(&BenchPlant) -> i32| {
        let q: Vec<i32> = sorted.iter().map(|x| f(&x.1)).collect();
        if q.is_empty() {
            return 0;
        }
        vd_terrain::fine::coder::encode(&q, q.len(), 1).map_or(0, |b| b.len())
    };
    vec![
        ("places", rice.div_ceil(8) as usize),
        ("species", stream(&|p| i32::from(p.species))),
        ("height", stream(&|p| (p.height_m * 4.0).round() as i32)),
        ("stem", stream(&|p| p.stem_cm.round() as i32)),
        ("crown", stream(&|p| (p.crown_m * 4.0).round() as i32)),
        ("dead", stream(&|p| i32::from(p.dead))),
        (
            "canopy",
            stream(&|p| {
                if p.canopy.is_finite() {
                    (p.canopy * 255.0).round() as i32
                } else {
                    -1
                }
            }),
        ),
        ("variant", stream(&|p| p.variant.map_or(-1, i32::from))),
    ]
}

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
        from.truncate(at + 1);
        from.push(face);
        from.extend_from_slice(&tx.to_be_bytes());
        from.extend_from_slice(&(ty + 1).to_be_bytes());
    }
    out
}

/// One stored tile handed to the receiver as the shard ships it; its stored record's bytes.
fn load(
    rx: &mut ArtifactReceiver,
    store: &vd_io_prod::store::RedbStore,
    realm: RealmId,
    (level, input): (FineLevel, u64),
    key: TileKey,
) -> usize {
    let at = FineAt {
        form: FineForm::Finished,
        input,
        level: level.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
    };
    let Ok(Some(record)) = read_fine_record(store, &at) else {
        return 0;
    };
    let n = record.len();
    let Some(range) = water_range_record(&record, 0, level.mean_levels() + 1) else {
        return n;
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
    n
}
