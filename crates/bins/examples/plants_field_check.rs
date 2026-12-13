//! ★ THE PLANTS' FIELDS IN THE GENERATOR AGAINST THE CLIENT'S (rulings B385–B391; the plants' design §9a step 1). A bench only:
//! the home planet's stored world and its finished 16 m tiles read back with the cluster DOWN (as `canopy_table_bench`), and each
//! named tile's canopy plane made twice — by the client's own `Field::canopy_plane_cells` (the game's table law) and by the
//! generator's `vd_terrain::plants::field::LawField::tile_plane` (the same law under the float fence) — each part's cells compared
//! at the plane's own byte (1/255 of its whole; the shrubs' height × share of 32 m): the cells whose byte differs, the largest
//! difference, and the cells held by one side only.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store file> cargo run --release -p vd-bins --example plants_field_check --
//! --tiles f:tx:ty,… [--screen N]`

use std::collections::BTreeSet;
use std::time::Instant;

use vd_client::artifact_book::ArtifactReceiver;
use vd_client::ecotone::{Field, PLANE_PART_NAMES, PLANE_PARTS, PlaneLaw};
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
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
    let mut store = vd_bins::open_realm_store(&env, realm)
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
    // ★ (B395: `--near x,y,z,r` names every stored 16 m tile within `r` m of the direction `x,y,z` whose two rings are stored too —
    // a place's records made ahead, as the shard would make them.)
    let near: Option<Vec<TileKey>> = flag("--near").map(|v| {
        let d: Vec<f64> = v.split(',').map(|x| x.parse().expect("x,y,z,r")).collect();
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let dir = [d[0] / len, d[1] / len, d[2] / len];
        vd_terrain::artifact::tiles_within_of(&lattice, dir, d[3], 1)
            .into_iter()
            .filter_map(|(f, tx, ty)| {
                let face = Face::from_index(f)?;
                let key = TileKey {
                    face,
                    tx: tx as i32,
                    ty: ty as i32,
                };
                let rings = (-2..=2).all(|dy| {
                    (-2..=2).all(|dx| {
                        stored
                            .binary_search(&TileKey {
                                face,
                                tx: key.tx + dx,
                                ty: key.ty + dy,
                            })
                            .is_ok()
                    })
                });
                rings.then_some(key)
            })
            .collect()
    });
    let candidates: Vec<TileKey> = match near.as_ref().or(named.as_ref()) {
        Some(t) => t.clone(),
        None => {
            let every = (stored.len() / screen.max(1)).max(1);
            stored.iter().copied().step_by(every).take(screen).collect()
        }
    };
    let mut held: BTreeSet<TileKey> = BTreeSet::new();
    for key in &candidates {
        for dy in -2..=2 {
            for dx in -2..=2 {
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
    let solve = vd_client::surface::charter_words(&charter);
    let tiles: Vec<TileKey> = candidates.clone();
    let laws = std::sync::Arc::new(
        vd_terrain::plants::field::FieldLaws::new(
            &body,
            cache.wind().expect("the climate record"),
            (&solve, &words),
            cache.head.sea_m,
        )
        .expect("the generator's laws read"),
    );
    let mut law = vd_terrain::plants::field::LawField::new(
        laws,
        (&lattice, &**cache.tiles()),
        words,
        cache.head.sea_m,
    );
    let book = cache.finer().expect("a 16 m book");
    let wholes = [1.0, 1.0, 1.0, 1.0, 1.0, 32.0, 1.0, 1.0, 1.0];
    let byte = |v: f64, k: usize| ((v / wholes[k]).clamp(0.0, 1.0) * 255.0).round() as i32;
    // ★ (B395, step 5's first-visit descent: `--survey dx,dy,dz` lists the 16 m tiles 40–100 km round a direction that stand on land,
    // can hold trees and are NOT stored — a place no session has solved — the nearest first, with each one's centre direction.)
    if let Some(v) = flag("--survey") {
        let d: Vec<f64> = v.split(',').map(|x| x.parse().expect("dx,dy,dz")).collect();
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let dir = [d[0] / len, d[1] / len, d[2] / len];
        let r = body.radius_m();
        let mut shown = 0;
        for (f, tx, ty) in vd_terrain::artifact::tiles_within_of(&lattice, dir, 100_000.0, 1) {
            let away = vd_terrain::artifact::tile_least_m(&lattice, (f, tx, ty), 1, dir) * r;
            let face = Face::from_index(f).expect("a face");
            let key = TileKey {
                face,
                tx: tx as i32,
                ty: ty as i32,
            };
            if !(40_000.0..=100_000.0).contains(&away) || stored.binary_search(&key).is_ok() {
                continue;
            }
            let node = lattice.index(face, tx as i32, ty as i32);
            let Some(row) = vd_terrain::substance::Rows::row(&**cache.tiles(), node) else {
                continue;
            };
            let over_sea = f64::from(row.z_m) - f64::from(cache.head.sea_m);
            let stand = law.water_stand(node);
            if over_sea < 50.0 || stand.is_none() {
                continue;
            }
            let c = vd_terrain::seasons::grid::unit(lattice.direction(node));
            println!(
                "unvisited land with trees: {face:?} {tx} {ty}, {:.0} km off, {over_sea:.0} m over the sea, stand {:?}, dir [{:.6}, {:.6}, {:.6}]",
                away / 1000.0,
                stand.map(|s| s.species),
                c[0].to_f64(),
                c[1].to_f64(),
                c[2].to_f64()
            );
            shown += 1;
            if shown >= 12 {
                break;
            }
        }
        return;
    }
    // ★ (B391 step 2: `--record` makes each named tile's plants record by the generator — its plane and its plants by the law,
    // in blocks — and prints its time and its coded bytes by part.)
    if args.iter().any(|a| a == "--record") {
        for &key in &tiles {
            // ★ (B390: one block's trees and shrubs by the law, then each named again from its candidate and layer alone.)
            {
                use vd_terrain::forest;
                let side = book.side() as i32;
                let n_tree = body.ladder().cells_per_edge(forest::TREE_RUNG);
                let ratio = (i64::from(n_tree) / i64::from(book.edge_cells())) as i32;
                let (i0, j0) = (key.tx * side * ratio, key.ty * side * ratio);
                let rect = (i0 + 1024, i0 + 1536, j0 + 1024, j0 + 1536);
                let law_trees =
                    vd_terrain::plants::trees::rect_plants(&mut law, &body, book, key.face, rect)
                        .expect("plants");
                let tl = vd_terrain::fine::points::Level::new(
                    body.seed(),
                    forest::TREE_LEVEL_ID,
                    n_tree,
                )
                .expect("a level");
                let sl = vd_terrain::fine::points::Level::new(
                    body.seed(),
                    forest::SHRUB_LEVEL_ID,
                    body.ladder().cells_per_edge(forest::SHRUB_RUNG),
                )
                .expect("a level");
                let (mut same, mut differ) = (0usize, 0usize);
                for t in &law_trees {
                    let shrub = matches!(
                        t.species,
                        forest::Species::DwarfPine | forest::Species::Willow
                    );
                    let (base, level) = if shrub {
                        ((i0 * 2, j0 * 2), &sl)
                    } else {
                        ((i0, j0), &tl)
                    };
                    let s = vd_terrain::plants::record::Standing {
                        y: (t.cell.j - base.1) as u32,
                        x: (t.cell.i - base.0) as u32,
                        k: t.k,
                        canopy: t.canopy,
                    };
                    let again = if shrub {
                        vd_terrain::plants::facts::shrub(
                            &mut law,
                            (book, vd_terrain::Gf::from_f64(body.radius_m())),
                            level,
                            key.face,
                            base,
                            &s,
                        )
                    } else {
                        vd_terrain::plants::facts::tree(&mut law, level, key.face, base, &s)
                    };
                    if again.as_ref() == Some(t) {
                        same += 1;
                    } else {
                        differ += 1;
                        if differ <= 3 {
                            println!("  differs: law {t:?}\n          again {again:?}");
                        }
                    }
                }
                println!(
                    "{:?} {} {}: one block's plants named again from their candidates: {same} the same, {differ} differ",
                    key.face, key.tx, key.ty
                );
            }
            if args.iter().any(|a| a == "--facts-only") {
                continue;
            }
            // ★ (B391: the record's memory — 16 blocks one after another, the process's resident set after each.)
            if args.iter().any(|a| a == "--mem-blocks") {
                use vd_terrain::forest;
                let side = book.side() as i32;
                let n_tree = body.ladder().cells_per_edge(forest::TREE_RUNG);
                let ratio = (i64::from(n_tree) / i64::from(book.edge_cells())) as i32;
                let (i0, j0) = (key.tx * side * ratio, key.ty * side * ratio);
                let rss = || {
                    std::process::Command::new("ps")
                        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                        .output()
                        .ok()
                        .and_then(|o| String::from_utf8(o.stdout).ok())
                        .and_then(|t| t.trim().parse::<u64>().ok())
                        .unwrap_or(0)
                        / 1024
                };
                for b in 0..16 {
                    let (a, c) = (b % 8, b / 8);
                    let rect = (
                        i0 + a * 512,
                        i0 + a * 512 + 512,
                        j0 + c * 512,
                        j0 + c * 512 + 512,
                    );
                    let t = vd_terrain::plants::trees::rect_plants(
                        &mut law, &body, book, key.face, rect,
                    )
                    .map_or(0, |v| v.len());
                    println!("  block {b}: {t} plants, resident {} MB", rss());
                }
                continue;
            }
            let resident_mb = || {
                std::process::Command::new("ps")
                    .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                    .output()
                    .ok()
                    .and_then(|o| String::from_utf8(o.stdout).ok())
                    .and_then(|t| t.trim().parse::<u64>().ok())
                    .unwrap_or(0)
                    / 1024
            };
            println!("  resident before the record: {} MB", resident_mb());
            // ★ (B395: the client's old rocks' law over the same tile — its regions' covers over 5 % — beside the port's.)
            if args.iter().any(|a| a == "--rocks-old") {
                let ctx = vd_terrain::substance::Context {
                    lattice: &lattice,
                    rows: &**cache.tiles(),
                    sea_m: cache.head.sea_m,
                    words,
                };
                let mut old_field =
                    Field::new(&body, cache, realm, &lattice, words).expect("the laws read");
                let per = (book.side() as i64) / vd_client::rocks::REGION_CELLS;
                let (mut covered, mut cells, mut short) = (0usize, 0usize, 0usize);
                for ry in 0..per {
                    for rx in 0..per {
                        let r = (i64::from(key.tx) * per + rx, i64::from(key.ty) * per + ry);
                        match vd_client::rocks::region(&mut old_field, &ctx, &body, 7, key.face, r)
                        {
                            Some(g) => {
                                cells += g.lam.len();
                                covered += g
                                    .lam
                                    .iter()
                                    .filter(|&&l| 1.0 - (-f64::from(l)).exp() > 12.0 / 255.0)
                                    .count();
                            }
                            None => short += 1,
                        }
                    }
                }
                println!(
                    "  the client's old law: {covered} of {cells} cells over 5 % cover ({short} regions short)"
                );
            }
            // ★ (B389: the rocks' field alone, its time, its cells under cover, its channels and its kinds.)
            let t_rocks = Instant::now();
            if let Some(f) = vd_terrain::plants::rocks::rock_field(&mut law, &body, book, key) {
                let covered = f.cover.iter().filter(|&&c| c > 12).count();
                let channels = f.river.iter().filter(|&&c| c > 0).count();
                let kinds: Vec<usize> = (0..5u8)
                    .map(|k| {
                        f.kind
                            .iter()
                            .zip(&f.cover)
                            .filter(|(kk, c)| **kk == k && **c > 12)
                            .count()
                    })
                    .collect();
                println!(
                    "  the rocks' field in {:.1} s: {covered} of {} cells over 5 % cover, {channels} channel cells, by kind {kinds:?}",
                    t_rocks.elapsed().as_secs_f64(),
                    f.cover.len()
                );
            } else {
                println!("  the rocks' field: not held (the ring short)");
            }
            let t = Instant::now();
            // (`VD_RECORD_THREADS=<n>`: the record's threads, the shard's cap measured; all cores by default.)
            let cores = std::env::var("VD_RECORD_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
                });
            let Some(rec) = vd_terrain::plants::record::make(&mut law, &body, book, (key, cores))
            else {
                println!("{:?} {} {}: no record", key.face, key.tx, key.ty);
                continue;
            };
            let made_s = t.elapsed().as_secs_f64();
            let bytes = vd_terrain::plants::record::encode(&rec).expect("bytes");
            // ★ (B395: `--write` stores the record as the planet's shard stores it — its form, the 16 m level's input word with the
            // plants' law's version, its tile — so a session reads it back instead of making it. The cluster DOWN, the real store.)
            if args.iter().any(|a| a == "--write") {
                let at = FineAt {
                    form: FineForm::Plants,
                    input: vd_seed::digest::fnv1a_u64(
                        input,
                        u64::from(vd_terrain::plants::record::PLANTS_VERSION),
                    ),
                    level: FineLevel::L2.id(),
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
                };
                vd_sim::stub::built_store::write_fine_record(&mut store, &at, &bytes);
                store.commit();
                println!("  stored under the shard's key");
            }
            let back = vd_terrain::plants::record::decode(&bytes).expect("reads back");
            assert_eq!(back, rec, "the record reads back");
            let plane_only =
                vd_terrain::plants::record::encode(&vd_terrain::plants::record::TileRecord {
                    trees: Vec::new(),
                    shrubs: Vec::new(),
                    rocks: None,
                    ..rec.clone()
                })
                .expect("bytes")
                .len();
            let no_rocks =
                vd_terrain::plants::record::encode(&vd_terrain::plants::record::TileRecord {
                    rocks: None,
                    ..rec.clone()
                })
                .expect("bytes")
                .len();
            println!(
                "  the rocks' piece {:.1} KB",
                (bytes.len() - no_rocks) as f64 / 1024.0
            );
            let no_shrubs =
                vd_terrain::plants::record::encode(&vd_terrain::plants::record::TileRecord {
                    shrubs: Vec::new(),
                    rocks: None,
                    ..rec.clone()
                })
                .expect("bytes")
                .len();
            // (The record's digest: FNV-1a over its bytes, so a speed change proves the same record.)
            let digest = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            println!(
                "{:?} {} {}: the record made in {made_s:.1} s on {cores} cores, digest {digest:016x} — {} trees ({} canopy), {} shrubs; {:.0} KB: the plane {:.0} KB, the trees {:.0} KB, the shrubs {:.0} KB",
                key.face,
                key.tx,
                key.ty,
                rec.trees.len(),
                rec.trees.iter().filter(|s| s.canopy).count(),
                rec.shrubs.len(),
                bytes.len() as f64 / 1024.0,
                plane_only as f64 / 1024.0,
                (no_shrubs - plane_only) as f64 / 1024.0,
                (bytes.len() - no_shrubs) as f64 / 1024.0
            );
        }
        return;
    }
    for key in tiles {
        let t0 = Instant::now();
        let Some(client) = Field::new(&body, cache, realm, &lattice, words)
            .expect("the laws read")
            .canopy_plane_cells(key.face, (key.tx, key.ty), PlaneLaw::Table)
        else {
            println!(
                "{:?} {} {}: the client made no plane",
                key.face, key.tx, key.ty
            );
            continue;
        };
        let client_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let ours = law.tile_plane(book, key.face, (key.tx, key.ty));
        let ours_s = t1.elapsed().as_secs_f64();
        let mut differ = [0usize; PLANE_PARTS];
        let mut largest = [0i32; PLANE_PARTS];
        let (mut both, mut only_c, mut only_g) = (0usize, 0usize, 0usize);
        for (c, g) in client.cells.iter().zip(&ours) {
            match (c, g) {
                (Some(c), Some(g)) => {
                    both += 1;
                    for k in 0..PLANE_PARTS {
                        let d = (byte(c[k], k) - byte(g[k], k)).abs();
                        if d > 0 {
                            differ[k] += 1;
                            largest[k] = largest[k].max(d);
                        }
                    }
                }
                (Some(_), None) => only_c += 1,
                (None, Some(_)) => only_g += 1,
                (None, None) => {}
            }
        }
        println!(
            "{:?} {} {}: {both} cells both, {only_c} the client's only, {only_g} the generator's only; client {client_s:.1} s, generator {ours_s:.1} s",
            key.face, key.tx, key.ty
        );
        for k in 0..PLANE_PARTS {
            println!(
                "    {:<10} bytes differing {:>7} ({:.4} %), largest {}",
                PLANE_PART_NAMES[k],
                differ[k],
                100.0 * differ[k] as f64 / both.max(1) as f64,
                largest[k]
            );
        }
    }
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
