//! ★ THE FAR WORDS FROM THE STORED TILES (ruling B399, SL6: "Yes, replace run-on (Recommended)"): reads a body's realm store (the
//! cluster down) and, for every stored 128 m tile — finished or far copies, under this build's input word — computes its far words at
//! its far copies' levels (`vd_terrain::plants::far_words::tile_words`: the canopy law over each cell's run-on classes, the bare rock
//! placed by the soil law, the rock by the outcrop rule) and keeps them as the tile's `FineForm::FarWords` row, which the planet's
//! shard sends in place of the run-on fold. The soil law's window reads each tile's neighbours' cells (across a face's edge in the
//! face they fall on) from a bounded book of the tiles round the batch. On every core: the main thread reads and writes the store,
//! the workers compute.
//!
//! The body is the home planet unless `--planet <seed>` names another planet of the home system (the same code for every body).
//!
//! ★ A FINISHED TILE FROM ITS OWN 128 m CELLS (2026-12-17, the owner on the descent film's wave at the rung 8/9 switch: "Shard folds
//! 128 m (Recommended)"): a finished tile's words are the law at its 128 m cells — its heights, its run-on routed over its own and
//! its finished neighbours' cells as the client's planes route it (`runon::inner_areas`, `runon::HALO`), the soil window at the
//! same cells — folded up to the far levels, so rung 9 draws the fold of what rungs 7–8 draw (B227); a tile with only far copies
//! keeps its copy's 512 m law. (`--copies`: every tile from its copy, as before; `--finished-only`: the finished tiles alone.)
//!
//! (`--window face,tx0,ty0,tx1,ty1` one face's tiles alone.)
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_words [-- --planet <seed>] [-- --limit N] [-- --dry]`

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record, write_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::stitch::MISSING;
use vd_terrain::fine::tile::{WaterLevels, decode_water_levels_runon, decode_water_range_runon, input_word_of};
use vd_terrain::plants::far_words::{FirstLevel, WORDS_LO, encode_tile, soil_margin, tile_words};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// Every tile stored under `input` in `form` at the 128 m level (`far_ground`'s listing).
fn stored(store: &vd_io_prod::store::RedbStore, form: FineForm, input: u64) -> BTreeSet<TileKey> {
    let level = FineLevel::L1.id();
    let (base, _) = fine_word_range(form, input);
    let mut from = base.clone();
    from.push(level);
    let mut to = base;
    to.push(level + 1);
    let at = from.len() - 1;
    let mut out = BTreeSet::new();
    while let Some((key, _)) = store.range(&from, &to, 1).into_iter().next() {
        let face = key[at + 1];
        let tx = u32::from_be_bytes(key[at + 2..at + 6].try_into().expect("tx"));
        let ty = u32::from_be_bytes(key[at + 6..at + 10].try_into().expect("ty"));
        out.insert(TileKey {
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

/// A tile's far levels (from [`WORDS_LO`]), its first level's run-on classes, and a finished tile's whole levels (from nought).
struct Far {
    copies: WaterLevels,
    classes: Option<Vec<[u32; vd_terrain::fine::runon::CLASSES]>>,
    whole: Option<WaterLevels>,
}

/// A stored record's far levels: a finished record's from [`WORDS_LO`] (and all of them), a range record's from it.
fn far_levels(bytes: &[u8], finished: bool) -> Option<Far> {
    let (lo, mut levels, mut fold) = if finished {
        let (_, levels, fold) = decode_water_levels_runon(bytes, FineLevel::L1)?;
        (0u32, levels, fold)
    } else {
        let (_, lo, levels, fold) = decode_water_range_runon(bytes, FineLevel::L1)?;
        (lo, levels, fold)
    };
    let whole = finished.then(|| levels.clone());
    let cut = WORDS_LO.checked_sub(lo)? as usize;
    levels.heights.drain(..cut);
    levels.level.drain(..cut);
    levels.wet.drain(..cut);
    fold.drain(..cut.min(fold.len()));
    let classes = fold.into_iter().next().flatten();
    (!levels.heights.is_empty()).then_some(Far {
        copies: levels,
        classes,
        whole,
    })
}

/// `--compare`: a finished tile's level-2 words from its 128 m cells (`fine`) against its copy's, over the land.
fn print_compare(
    field: &mut vd_terrain::plants::field::LawField<'_>,
    rules: (&dyn vd_terrain::structure::outcrop::ColumnField, &vd_terrain::structure::OutcropLaws),
    book: &FineBook,
    key: TileKey,
    geom: LevelGeom,
    f: &Far,
    fine: &[vd_terrain::plants::far_words::Word],
) {
    use vd_terrain::plants::far_words::{BARE, GRASS, TREES};
    let side = (1usize << geom.ts) >> WORDS_LO;
    let per = (1usize << geom.shift) >> WORDS_LO;
    let m = soil_margin(per);
    let w = side + 2 * m;
    let (h, wet) = (&f.copies.heights[0], &f.copies.wet[0]);
    let (x0, y0) = (i64::from(key.tx) * side as i64, i64::from(key.ty) * side as i64);
    let (mut mh, mut mw) = (vec![0i32; w * w], vec![0i32; w * w]);
    for y in 0..w {
        for x in 0..w {
            let (dx, dy) = (x as i64 - m as i64, y as i64 - m as i64);
            let own = (dx.clamp(0, side as i64 - 1) + dy.clamp(0, side as i64 - 1) * side as i64) as usize;
            let z = book.sample_at(key.face, WORDS_LO, x0 + dx, y0 + dy).filter(|z| *z != MISSING);
            let wt = book.wet_at(key.face, WORDS_LO, x0 + dx, y0 + dy);
            let (z, wt) = z.zip(wt).unwrap_or((h[own], wet[own]));
            mh[y * w + x] = if z == MISSING { 0 } else { z };
            mw[y * w + x] = wt;
        }
    }
    let first = FirstLevel {
        level: WORDS_LO,
        heights: h,
        wet,
        classes: f.classes.as_deref(),
        areas: None,
        margin: (&mh, &mw),
    };
    let Some(copy) = tile_words(field, rules, key, geom, &first, &f.copies) else {
        return;
    };
    let land = vd_terrain::plants::far_words::mask(h, wet);
    let (mut n, mut d, mut sums) = (0usize, [0.0f64; 3], [[0.0f64; 3]; 2]);
    for ((a, b), on) in fine.iter().zip(&copy[0]).zip(&land) {
        if !*on {
            continue;
        }
        n += 1;
        for (i, p) in [TREES, GRASS, BARE].into_iter().enumerate() {
            d[i] += (f64::from(a[p]) - f64::from(b[p])).abs();
            sums[0][i] += f64::from(a[p]);
            sums[1][i] += f64::from(b[p]);
        }
    }
    if n > 0 {
        let k = n as f64;
        println!(
            "COMPARE {:?} {},{} land {n}: trees fine {:.1} copy {:.1} |d| {:.1}; grass {:.1} {:.1} |d| {:.1}; bare {:.1} {:.1} |d| {:.1}",
            key.face, key.tx, key.ty,
            sums[0][0] / k, sums[1][0] / k, d[0] / k, sums[0][1] / k, sums[1][1] / k, d[1] / k, sums[0][2] / k, sums[1][2] / k, d[2] / k
        );
    }
}

/// ★ A FINISHED TILE'S WORDS FROM ITS OWN 128 m CELLS: the run-on routed over the tile and its neighbours' 128 m cells where the
/// book holds them (gaps where it does not, as the client's planes route), the soil window over the same cells (the tile's own edge
/// where nothing is held), the law at every cell, folded up to the copies' levels.
fn finished_words(
    field: &mut vd_terrain::plants::field::LawField<'_>,
    rules: (&dyn vd_terrain::structure::outcrop::ColumnField, &vd_terrain::structure::OutcropLaws),
    book: &FineBook,
    key: TileKey,
    geom: LevelGeom,
    whole: &WaterLevels,
    copies: &WaterLevels,
) -> Option<Vec<Vec<vd_terrain::plants::far_words::Word>>> {
    use vd_terrain::fine::runon::{HALO, inner_areas};
    let side = 1usize << geom.ts;
    let (h, wet) = (whole.heights.first()?, whole.wet.first()?);
    let (x0, y0) = (i64::from(key.tx) * side as i64, i64::from(key.ty) * side as i64);
    let wn = side + 2 * HALO;
    let mut win = Vec::with_capacity(wn * wn);
    for y in 0..wn {
        for x in 0..wn {
            let z = book.sample_at(key.face, 0, x0 + x as i64 - HALO as i64, y0 + y as i64 - HALO as i64);
            win.push(z.filter(|z| *z != MISSING).map_or(f64::NAN, |z| f64::from(z) / 4.0));
        }
    }
    // The areas in 16 m cells, as the client's reading counts them (a 128 m cell holds 64).
    let to_16 = f64::from(1u32 << (2 * u32::from(geom.level.rung().saturating_sub(FineLevel::L2.rung()))));
    let areas: Vec<f64> = inner_areas(&win, side, HALO)?.iter().map(|a| a * to_16).collect();
    let m = soil_margin(1usize << geom.shift);
    let w = side + 2 * m;
    let (mut mh, mut mw) = (vec![0i32; w * w], vec![0i32; w * w]);
    for y in 0..w {
        for x in 0..w {
            let (dx, dy) = (x as i64 - m as i64, y as i64 - m as i64);
            let own = (dx.clamp(0, side as i64 - 1) + dy.clamp(0, side as i64 - 1) * side as i64) as usize;
            let inside = (0..side as i64).contains(&dx) & (0..side as i64).contains(&dy);
            let near = (!inside)
                .then(|| {
                    let z = book.sample_at(key.face, 0, x0 + dx, y0 + dy)?;
                    let wt = book.wet_at(key.face, 0, x0 + dx, y0 + dy)?;
                    (z != MISSING).then_some((z, wt))
                })
                .flatten();
            let (z, wt) = near.unwrap_or((h[own], wet[own]));
            mh[y * w + x] = if z == MISSING { 0 } else { z };
            mw[y * w + x] = wt;
        }
    }
    let first = FirstLevel {
        level: 0,
        heights: h,
        wet,
        classes: None,
        areas: Some(&areas),
        margin: (&mh, &mw),
    };
    tile_words(field, rules, key, geom, &first, copies)
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dry = args.iter().any(|a| a == "--dry");
    let copies_only = args.iter().any(|a| a == "--copies");
    let finished_only = args.iter().any(|a| a == "--finished-only");
    // (`--compare`: for each finished tile, its level-2 words by both paths against each other — the trees, grass and bare bytes'
    // mean difference over the land, printed; nothing kept.)
    let compare = args.iter().any(|a| a == "--compare");
    let limit = args
        .iter()
        .position(|a| a == "--limit")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok());
    let planet = args
        .iter()
        .position(|a| a == "--planet")
        .and_then(|i| args.get(i + 1))
        .map(|seed| seed.parse::<u64>().expect("a planet's seed"));
    let body = match planet {
        Some(seed) => vd_bins::home_system_body(UNIVERSE, seed).expect("a planet of the home system"),
        None => vd_bins::home_body(UNIVERSE).expect("the home planet"),
    };
    let charter = {
        let held = BTreeSet::from([RealmId::System(vd_bins::HOME_SYSTEM)]);
        let lineage = BTreeSet::from([vd_core::worldgen::GALAXY]);
        let realm = planet.map_or(vd_core::worldgen::HOME_PLANET, RealmId::Planet);
        vd_bins::body_charter(UNIVERSE, &held, &lineage, realm).expect("the body's charter")
    };
    let solve_words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let geom = LevelGeom::of(FineLevel::L1, &body, &lattice).expect("the 128 m level applies");
    let env = vd_bins::process_env();
    let mut store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let input = input_word_of(FineLevel::L1, artifact.digest());
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()).expect("the climate record");
    let sub = vd_terrain::substance::SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..vd_terrain::substance::SubstanceWords::of(&solve_words)
    };
    let laws = std::sync::Arc::new(
        vd_terrain::plants::field::FieldLaws::new(&body, &record, (&solve_words, &sub), artifact.sea_m)
            .expect("the canopy's laws"),
    );
    let outcrop = vd_terrain::structure::OutcropLaws::of(&body);
    let columns = vd_terrain::structure::LazyRecord::of(&artifact, &lattice).expect("the rock record");
    let t0 = Instant::now();
    let finished = stored(&store, FineForm::Finished, input);
    let far = stored(&store, FineForm::Far, input);
    // (`--every N`: every Nth tile alone, a check's run.)
    let every = args
        .iter()
        .position(|a| a == "--every")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    // (`--window face,tx0,ty0,tx1,ty1`: the tiles of one face's window `[tx0, tx1) × [ty0, ty1)` alone, a check's run.)
    let window: Option<Vec<i32>> = args
        .iter()
        .position(|a| a == "--window")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.split(',').map(|n| n.parse().expect("a window's number")).collect());
    let in_window = |k: &TileKey| {
        window.as_ref().is_none_or(|w| {
            i32::from(k.face.index()) == w[0] && (w[1]..w[3]).contains(&k.tx) && (w[2]..w[4]).contains(&k.ty)
        })
    };
    let mut tiles: Vec<TileKey> = finished
        .union(&far)
        .copied()
        .filter(in_window)
        .filter(|k| !finished_only || finished.contains(k))
        .step_by(every)
        .collect();
    // (`--resume`: a tile whose stored words row already holds this build's version is left as it is — a stopped pass goes on.)
    if args.iter().any(|a| a == "--resume") {
        let before = tiles.len();
        tiles.retain(|key| {
            let at = FineAt {
                form: FineForm::FarWords,
                input,
                level: FineLevel::L1.id(),
                face: key.face.index(),
                tx: key.tx as u32,
                ty: key.ty as u32,
            };
            !matches!(read_fine_record(&store, &at), Ok(Some(row))
                if row.get(1) == Some(&vd_terrain::plants::far_words::FAR_WORDS_VERSION))
        });
        println!("--resume: {} tiles already hold version {}", before - tiles.len(), vd_terrain::plants::far_words::FAR_WORDS_VERSION);
    }
    if let Some(n) = limit {
        tiles.truncate(n);
    }
    println!(
        "{} tiles ({} finished, {} far copies) under the word {input:#x}, listed in {:.1} s",
        tiles.len(),
        finished.len(),
        far.len(),
        t0.elapsed().as_secs_f64()
    );
    let read = |store: &vd_io_prod::store::RedbStore, key: TileKey| -> Option<Far> {
        let at = |form| FineAt {
            form,
            input,
            level: FineLevel::L1.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        if finished.contains(&key) {
            let bytes = read_fine_record(store, &at(FineForm::Finished)).ok().flatten()?;
            far_levels(&bytes, true)
        } else if far.contains(&key) {
            let bytes = read_fine_record(store, &at(FineForm::Far)).ok().flatten()?;
            far_levels(&bytes, false)
        } else {
            None
        }
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let side = (1usize << geom.ts) >> WORDS_LO;
    // A node's cells at the words' first level.
    let per = (1usize << geom.shift) >> WORDS_LO;
    // The book of the tiles round the batch (their far levels from WORDS_LO), and each one's first level's classes.
    let mut book = FineBook::new(FineLevel::L1, &body, &lattice, artifact.sea_m).expect("the 128 m book");
    let mut held: BTreeMap<TileKey, Option<std::sync::Arc<Far>>> = BTreeMap::new();
    let (mut written, mut bytes_out, mut unread, mut refused) = (0usize, 0usize, 0usize, 0usize);
    for batch in tiles.chunks(threads * 16) {
        // The tiles the batch's windows read: each tile and the tiles holding its margin's cells.
        let mut needed: BTreeSet<TileKey> = BTreeSet::new();
        for key in batch {
            needed.insert(*key);
            let (x0, y0) = (i64::from(key.tx) * side as i64, i64::from(key.ty) * side as i64);
            let (a, m, b) = (-1i64, side as i64 / 2, side as i64);
            for (dx, dy) in [(a, a), (m, a), (b, a), (a, m), (b, m), (a, b), (m, b), (b, b)] {
                needed.insert(book.key_at(key.face, WORDS_LO, x0 + dx, y0 + dy));
            }
        }
        held.retain(|k, _| needed.contains(k));
        for k in book.keys().collect::<Vec<_>>() {
            if !needed.contains(&k) {
                book.remove(k);
            }
        }
        for key in &needed {
            if held.contains_key(key) {
                continue;
            }
            let got = read(&store, *key).map(std::sync::Arc::new);
            if let Some(f) = &got {
                // (A finished tile held from its 128 m cells: its neighbours' finest words read them.)
                match &f.whole {
                    Some(whole) if !copies_only => book.insert_water_from(*key, 0, whole.clone()),
                    _ => book.insert_water_from(*key, WORDS_LO, f.copies.clone()),
                };
            }
            held.insert(*key, got);
        }
        // (Each worker takes the batch's next tile — a finished tile's 128 m cells cost tens of a copy's, so fixed parts left the
        // other workers idle behind one; each tile's words are the same whichever worker makes them.)
        let next = std::sync::atomic::AtomicUsize::new(0);
        let rows: Vec<(TileKey, Option<Vec<u8>>)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    let (lattice, artifact, laws, outcrop, columns, book, held, next) =
                        (&lattice, &artifact, &laws, &outcrop, &columns, &book, &held, &next);
                    s.spawn(move || {
                        let mut field = vd_terrain::plants::field::LawField::new(
                            std::sync::Arc::clone(laws),
                            (lattice, artifact),
                            sub,
                            artifact.sea_m,
                        );
                        std::iter::from_fn(|| batch.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
                            .map(|key| {
                                let row = held.get(key).cloned().flatten().and_then(|f| {
                                    let (copies, classes) = (&f.copies, f.classes.as_deref());
                                    if let Some(whole) = f.whole.as_ref().filter(|_| !copies_only) {
                                        let levels = finished_words(&mut field, (columns, outcrop), book, *key, geom, whole, copies)?;
                                        if compare {
                                            print_compare(&mut field, (columns, outcrop), book, *key, geom, &f, &levels[0]);
                                            return None;
                                        }
                                        return encode_tile(&levels, copies);
                                    }
                                    let (h, wet) = (&copies.heights[0], &copies.wet[0]);
                                    // The soil window: the tile and its margin round it (a node and a cell: `soil_margin`), its
                                    // neighbours' where held, else its own edge.
                                    let m = soil_margin(per);
                                    let w = side + 2 * m;
                                    let (x0, y0) = (i64::from(key.tx) * side as i64, i64::from(key.ty) * side as i64);
                                    let (mut mh, mut mw) = (vec![0i32; w * w], vec![0i32; w * w]);
                                    for y in 0..w {
                                        for x in 0..w {
                                            let (dx, dy) = (x as i64 - m as i64, y as i64 - m as i64);
                                            let own = (dx.clamp(0, side as i64 - 1) + dy.clamp(0, side as i64 - 1) * side as i64)
                                                as usize;
                                            let inside = (0..side as i64).contains(&dx) & (0..side as i64).contains(&dy);
                                            let near = (!inside)
                                                .then(|| {
                                                    let z = book.sample_at(key.face, WORDS_LO, x0 + dx, y0 + dy)?;
                                                    let wt = book.wet_at(key.face, WORDS_LO, x0 + dx, y0 + dy)?;
                                                    (z != MISSING).then_some((z, wt))
                                                })
                                                .flatten();
                                            let (z, wt) = near.unwrap_or((h[own], wet[own]));
                                            mh[y * w + x] = if z == MISSING { 0 } else { z };
                                            mw[y * w + x] = wt;
                                        }
                                    }
                                    let first = FirstLevel {
                                        level: WORDS_LO,
                                        heights: h,
                                        wet,
                                        classes,
                                        areas: None,
                                        margin: (&mh, &mw),
                                    };
                                    let levels = tile_words(&mut field, (columns, outcrop), *key, geom, &first, copies)?;
                                    encode_tile(&levels, copies)
                                });
                                (*key, row)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a worker")).collect()
        });
        for (key, row) in rows {
            match row {
                Some(row) => {
                    bytes_out += row.len();
                    written += 1;
                    if !dry {
                        let at = FineAt {
                            form: FineForm::FarWords,
                            input,
                            level: FineLevel::L1.id(),
                            face: key.face.index(),
                            tx: key.tx as u32,
                            ty: key.ty as u32,
                        };
                        write_fine_record(&mut store, &at, &row);
                    }
                }
                None if held.get(&key).is_none_or(Option::is_none) => unread += 1,
                None => refused += 1,
            }
        }
        if !dry {
            store.commit();
        }
        eprintln!(
            "  {written} tiles' words, {:.0} MB, {unread} unread, {refused} refused, {:.0} s",
            bytes_out as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );
    }
    println!(
        "THE FAR WORDS (ruling B399): {written} tiles, {:.1} MB ({:.1} KB a tile); {unread} unread, {refused} refused; {} in {:.0} s",
        bytes_out as f64 / 1e6,
        bytes_out as f64 / 1e3 / written.max(1) as f64,
        if dry { "--dry: nothing kept" } else { "kept" },
        t0.elapsed().as_secs_f64()
    );
}
