//! ★ THE FAR WORDS FROM THE STORED TILES (ruling B399, SL6: "Yes, replace run-on (Recommended)"): reads a body's realm store (the
//! cluster down) and, for every stored 128 m tile — finished or far copies, under this build's input word — computes its far words at
//! its far copies' levels (`vd_terrain::plants::far_words::tile_words`: the canopy law over each cell's own routed run-on, the bare
//! rock placed by the soil law, the rock by the outcrop rule) and keeps them as the tile's `FineForm::FarWords` row, which the
//! planet's shard sends in place of the run-on fold. The routing and the soil law's window read each tile's neighbours' cells (across
//! a face's edge in the face they fall on) from a bounded book of the tiles round the batch. On every core: the main thread reads and
//! writes the store, the workers compute.
//!
//! The body is the home planet unless `--planet <seed>` names another planet of the home system (the same code for every body).
//!
//! ★ A FINISHED TILE FROM ITS OWN 128 m CELLS (2026-12-17, the owner on the descent film's wave at the rung 8/9 switch: "Shard folds
//! 128 m (Recommended)"): a finished tile's words are the law at its 128 m cells — its heights, its run-on routed over its own and
//! its finished neighbours' cells as the client's planes route it (`runon::inner_areas`, `runon::HALO`), the soil window at the
//! same cells — folded up to the far levels, so rung 9 draws the fold of what rungs 7–8 draw (B227); a tile with only far copies
//! keeps its copy's 512 m law. (`--copies`: every tile from its copy, as before; `--finished-only`: the finished tiles alone.)
//!
//! (`--window face,tx0,ty0,tx1,ty1` one face's tiles alone. A pass of hours: `--stop-file PATH` ends it after the batch under way
//! when that file stands, `--from N` goes on from the list's Nth tile, `--resume` leaves the tiles that hold this version.)
//! (`--take PATH`: a copy of this store on which the pass has run while the game went on with this one: every tile whose record and
//! whose neighbours' records stand in the same forms in both takes its row from there, the others are computed — minutes, not hours.)
//! (`--compare`: each finished tile's words by both laws; `--areas PATH`: the counts the far copies' area table is made of.)
//! (`--at-finish`: ★ THE PLANET'S SHARD MAKES A TILE'S WORDS AS IT FINISHES IT (2026-12-22), so this pass is for the tiles of older
//! stores and for a new version of the words; the mode checks the two against each other — each finished tile whose nine raw tiles are
//! stored, finished again as the shard finishes it, its row against this tool's from the finished tiles round it; nothing kept.)
//! (`--same`: with `--dry`, each row against the store's own: a store made by another build of the same version holds this build's bytes.)
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_words [-- --planet <seed>] [-- --limit N] [-- --dry]`

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{
    FineAt, FineForm, fine_word_range, read_fine_record, write_fine_record,
};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::tile::{
    WaterLevels, decode_raw_water, decode_water_levels, decode_water_range, finish_round,
    input_word_of,
};
use vd_terrain::plants::far_words::{
    WORDS_LO, copy_words, encode_tile, finished_words, words_at_finish, words_ring,
};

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

/// A tile's far levels (from [`WORDS_LO`]) and a finished tile's whole levels (from nought).
struct Far {
    copies: WaterLevels,
    whole: Option<WaterLevels>,
}

/// A stored record's far levels: a finished record's from [`WORDS_LO`] (and all of them), a range record's from it.
fn far_levels(bytes: &[u8], finished: bool) -> Option<Far> {
    let (lo, mut levels) = if finished {
        let (_, levels) = decode_water_levels(bytes, FineLevel::L1)?;
        (0u32, levels)
    } else {
        let (_, lo, levels) = decode_water_range(bytes, FineLevel::L1)?;
        (lo, levels)
    };
    let whole = finished.then(|| levels.clone());
    let cut = WORDS_LO.checked_sub(lo)? as usize;
    levels.heights.drain(..cut);
    levels.level.drain(..cut);
    levels.wet.drain(..cut);
    (!levels.heights.is_empty()).then_some(Far {
        copies: levels,
        whole,
    })
}

/// How many of a tile's eight neighbours the book holds from their 128 m cells.
fn whole_neighbours(book: &FineBook, key: TileKey, geom: LevelGeom) -> usize {
    let whole = 1i64 << geom.ts;
    let (x0, y0) = (i64::from(key.tx) * whole, i64::from(key.ty) * whole);
    let edges = [-1, whole / 2, whole];
    edges
        .iter()
        .flat_map(|dy| edges.iter().map(move |dx| (*dx, *dy)))
        .filter(|&(dx, dy)| {
            (dx, dy) != (whole / 2, whole / 2)
                && book.sample_at(key.face, 0, x0 + dx, y0 + dy).is_some()
        })
        .count()
}

/// What `--at-finish` reads: the store's tiles and the laws of its world.
struct AtFinish<'a> {
    store: &'a vd_io_prod::store::RedbStore,
    at_of: &'a dyn Fn(FineForm, &TileKey) -> FineAt,
    finished: &'a BTreeSet<TileKey>,
    geom: LevelGeom,
    /// The body's empty 128 m book.
    book: &'a FineBook,
    field: &'a (dyn Fn() -> vd_terrain::plants::field::LawField<'a> + Sync),
    rules: (
        &'a (dyn vd_terrain::structure::outcrop::ColumnField + Sync),
        &'a vd_terrain::structure::OutcropLaws,
    ),
}

/// `--at-finish`: each of `tiles` whose nine raw tiles are stored, finished again as the planet's shard finishes it, its words' row
/// against this tool's own, made from the finished tiles round it. Said apart for the tiles whose neighbours are all finished: there
/// both read the same ground, so the rows are the same bytes; elsewhere the tool's window has gaps the finish does not.
fn check_at_finish(of: &AtFinish<'_>, tiles: &[TileKey], threads: usize) {
    let (geom, field, (columns, outcrop)) = (of.geom, of.field, of.rules);
    let bytes = |form, key: &TileKey| {
        read_fine_record(of.store, &(of.at_of)(form, key))
            .ok()
            .flatten()
    };
    let (mut whole, mut parted, mut other_ground) = ((0usize, 0usize), (0usize, 0usize), 0usize);
    let (mut finish_s, mut fold_s, mut words_s) = (0.0f64, 0.0f64, 0.0f64);
    for batch in tiles.chunks(threads) {
        // The tiles' raw blocks and the finished tiles round them, read here; the rows made on the workers.
        let read: Vec<_> = batch
            .iter()
            .filter_map(|key| {
                let around = vd_terrain::fine::finish::block_keys(*key, geom);
                let raws: Vec<Option<_>> = around
                    .iter()
                    .map(|k| {
                        k.and_then(|k| {
                            Some((k, decode_raw_water(&bytes(FineForm::Raw, &k)?, k, geom)?))
                        })
                    })
                    .collect();
                if around
                    .iter()
                    .zip(&raws)
                    .any(|(k, r)| k.is_some() & r.is_none())
                {
                    return None;
                }
                let mut book = of.book.clone();
                for k in around.iter().flatten().filter(|k| of.finished.contains(k)) {
                    let (_, levels) =
                        decode_water_levels(&bytes(FineForm::Finished, k)?, FineLevel::L1)?;
                    book.insert_water_from(*k, 0, levels);
                }
                let all = around.iter().flatten().all(|k| book.holds(*k));
                Some((*key, raws, book, all))
            })
            .collect();
        let rows: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = read
                .iter()
                .map(|(key, raws, book, all)| {
                    s.spawn(move || {
                        let slots =
                            std::array::from_fn(|k| raws[k].as_ref().map(|(t, f)| (*t, &f[0])));
                        let plane = |p: usize| {
                            std::array::from_fn(|k| raws[k].as_ref().map(|(_, f)| &f[p]))
                        };
                        let ring = words_ring(1usize << geom.shift) as i64;
                        let t = Instant::now();
                        let round = finish_round(slots, plane(1), plane(2), geom, ring)?;
                        let finish_s = t.elapsed().as_secs_f64();
                        let t = Instant::now();
                        std::hint::black_box(round.runon_fold());
                        let fold_s = t.elapsed().as_secs_f64();
                        let t = Instant::now();
                        let mut law = field();
                        let row = words_at_finish(&mut law, (columns, outcrop), &round)?;
                        let words_s = t.elapsed().as_secs_f64();
                        // The stored tile, finished on its day: the same ground, or the raw tiles were solved again since.
                        let same = (0..geom.side() * geom.side()).all(|c| {
                            let (x, y) = (
                                i64::from(key.tx) * geom.side() + (c & (geom.side() - 1)),
                                i64::from(key.ty) * geom.side() + (c >> geom.ts),
                            );
                            book.sample0(key.face, x, y)
                                == Some(round.levels.heights[0][c as usize])
                        });
                        let copies = round.levels.from_level(WORDS_LO);
                        let tools = finished_words(
                            &mut law,
                            (columns, outcrop),
                            (book, *key),
                            geom,
                            &round.levels,
                            &copies,
                        )?;
                        Some((
                            *key,
                            *all,
                            same,
                            encode_tile(&tools, &copies)? == row,
                            finish_s,
                            fold_s,
                            words_s,
                        ))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a worker"))
                .collect()
        });
        for (key, all, same, equal, f, r, w) in rows.into_iter().flatten() {
            finish_s += f;
            fold_s += r;
            words_s += w;
            if !same {
                other_ground += 1;
                continue;
            }
            let count = if all { &mut whole } else { &mut parted };
            count.0 += 1;
            count.1 += usize::from(equal);
            if all & !equal {
                println!("  {key:?}: ANOTHER ROW from the same ground");
            }
        }
    }
    let n = (whole.0 + parted.0 + other_ground).max(1) as f64;
    println!(
        "AT THE FINISH: {} of {} rows the same bytes as this tool's where all the tiles round are finished; {} of {} elsewhere; {} tiles' \
         raw tiles solved again since. A finish {:.3} s with its ring, its run-on fold {:.3} s, its words {:.3} s",
        whole.1,
        whole.0,
        parted.1,
        parted.0,
        other_ground,
        finish_s / n,
        fold_s / n,
        words_s / n
    );
}

/// `--compare`: a finished tile's level-2 words from its 128 m cells (`fine`) against its copy's, over the land — with the tile's mean
/// 512 m slope and how many of its eight neighbours are held whole (a finished tile's routing is cut where they are not).
fn print_compare(
    field: &mut vd_terrain::plants::field::LawField<'_>,
    rules: (
        &dyn vd_terrain::structure::outcrop::ColumnField,
        &vd_terrain::structure::OutcropLaws,
    ),
    book: &FineBook,
    key: TileKey,
    geom: LevelGeom,
    f: &Far,
    fine: &[vd_terrain::plants::far_words::Word],
) {
    use vd_terrain::plants::far_words::{BARE, GRASS, TREES};
    let Some(copy) = copy_words(field, rules, (book, key), geom, &f.copies) else {
        return;
    };
    let (h, wet) = (&f.copies.heights[0], &f.copies.wet[0]);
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
        let side = h.len().isqrt();
        let (mut slope, mut m) = (0.0f64, 0.0f64);
        for y in 1..side - 1 {
            for x in 1..side - 1 {
                let z = |x: usize, y: usize| (h[y * side + x] != vd_terrain::fine::stitch::MISSING).then(|| f64::from(h[y * side + x]) / 4.0);
                if let (true, Some(z0)) = (land[y * side + x], z(x, y)) {
                    slope += vd_terrain::plants::sub_areas::slope(z0, [z(x - 1, y), z(x + 1, y), z(x, y - 1), z(x, y + 1)], 512.0);
                    m += 1.0;
                }
            }
        }
        let near = whole_neighbours(book, key, geom);
        println!(
            "COMPARE {:?} {},{} land {n} slope {:.4} near {near}: trees fine {:.1} copy {:.1} |d| {:.1}; grass {:.1} {:.1} |d| {:.1}; bare {:.1} {:.1} |d| {:.1}",
            key.face, key.tx, key.ty, slope / m.max(1.0),
            sums[0][0] / k, sums[1][0] / k, d[0] / k, sums[0][1] / k, sums[1][1] / k, d[1] / k, sums[0][2] / k, sums[1][2] / k, d[2] / k
        );
    }
}

/// The area table's classes: the law's own.
use vd_terrain::plants::sub_areas::{AREAS as AREA_CLASSES, SLOPES};
/// The areas' bins: eighths of an octave.
const BINS: usize = 160;

/// ★ `--areas`: one finished tile's 16 m areas under its 512 m cells, counted by the 512 m cell's own routed area and slope — each of
/// its sixteen 128 m cells read as the finished law reads it (`sub_areas::shares_under` on its own area and slope). The table a far
/// copy reads is these counts' quantiles over many tiles, so a copy says on average what the finished tile would.
fn areas_under_copies(book: &FineBook, key: TileKey, geom: LevelGeom, f: &Far) -> Option<Vec<f64>> {
    use vd_terrain::plants::far_words::level_areas;
    use vd_terrain::plants::sub_areas::{area_class, ground_at, shares_under, slope_class};
    let whole = f.whole.as_ref()?;
    // (A tile at the solved ground's edge routes a cut window: it says nothing of the areas.)
    if whole_neighbours(book, key, geom) < 8 {
        return None;
    }
    let side = 1usize << geom.ts;
    let n = side >> WORDS_LO;
    let own = level_areas(book, (key, 0), side, geom)?;
    let far = level_areas(book, (key, WORDS_LO), n, geom)?;
    let land = vd_terrain::plants::far_words::mask(&whole.heights[0], &whole.wet[0]);
    let to_16 = 64.0 * f64::from(1u32 << (2 * WORDS_LO));
    let mut out = vec![0.0f64; SLOPES * AREA_CLASSES * BINS];
    let (x0, y0) = (i64::from(key.tx) * side as i64, i64::from(key.ty) * side as i64);
    for (c, on) in land.iter().enumerate() {
        if !on {
            continue;
        }
        let (x, y) = (c % side, c / side);
        let (fx, fy) = (x >> WORDS_LO, y >> WORDS_LO);
        let coarse = ground_at(
            book,
            key.face,
            WORDS_LO,
            ((x0 >> WORDS_LO) + fx as i64, (y0 >> WORDS_LO) + fy as i64),
        );
        let sc = slope_class(coarse.slope);
        let ac = area_class(far[fy * n + fx] / to_16);
        let ground = ground_at(book, key.face, 0, (x0 + x as i64, y0 + y as i64));
        for (w, area) in shares_under(ground, own[c]) {
            let bin = ((area.max(1.0).log2() * 8.0).floor() as usize).min(BINS - 1);
            out[(sc * AREA_CLASSES + ac) * BINS + bin] += w;
        }
    }
    Some(out)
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
    // (`--areas PATH`: the 16 m areas under the finished tiles' 512 m cells, counted for the far copies' table; nothing kept.)
    let areas_out = args
        .iter()
        .position(|a| a == "--areas")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let areas_sum = std::sync::Mutex::new((vec![0.0f64; SLOPES * AREA_CLASSES * BINS], 0usize));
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
    let at_of = |form: FineForm, key: &TileKey| FineAt {
        form,
        input,
        level: FineLevel::L1.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
    };
    // A tile's words row under this build's version, where `store` holds one.
    let words_row = |store: &vd_io_prod::store::RedbStore, key: &TileKey| -> Option<Vec<u8>> {
        let row = read_fine_record(store, &at_of(FineForm::FarWords, key))
            .ok()
            .flatten()?;
        (row.get(1) == Some(&vd_terrain::plants::far_words::FAR_WORDS_VERSION)).then_some(row)
    };
    // (`--resume`: a tile whose stored words row already holds this build's version is left as it is — a stopped pass goes on.)
    if args.iter().any(|a| a == "--resume") {
        let before = tiles.len();
        tiles.retain(|key| words_row(&store, key).is_none());
        println!("--resume: {} tiles already hold version {}", before - tiles.len(), vd_terrain::plants::far_words::FAR_WORDS_VERSION);
    }
    // The book of the tiles round the batch (their far levels from WORDS_LO).
    let side = (1usize << geom.ts) >> WORDS_LO;
    let mut book =
        FineBook::new(FineLevel::L1, &body, &lattice, artifact.sea_m).expect("the 128 m book");
    // The tiles whose cells a tile's words read: its eight neighbours, across a face's edge in the face they stand on.
    let round = |book: &FineBook, key: &TileKey| -> [TileKey; 8] {
        let (x0, y0) = (
            i64::from(key.tx) * side as i64,
            i64::from(key.ty) * side as i64,
        );
        let (a, m, b) = (-1i64, side as i64 / 2, side as i64);
        [
            (a, a),
            (m, a),
            (b, a),
            (a, m),
            (b, m),
            (a, b),
            (m, b),
            (b, b),
        ]
        .map(|(dx, dy)| book.key_at(key.face, WORDS_LO, x0 + dx, y0 + dy))
    };
    // (`--take PATH`: the rows a copy of this store already holds, where the tile and its neighbours stand there in the same forms.)
    if let Some(path) = args
        .iter()
        .position(|a| a == "--take")
        .and_then(|i| args.get(i + 1))
    {
        let env = vd_io_prod::runtime::EnvConfig::new(BTreeMap::from([(
            "VD_REALM_STORE".to_owned(),
            path.clone(),
        )]));
        let other = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
            .expect("the copy opens")
            .expect("the copy's path");
        let theirs = (
            stored(&other, FineForm::Finished, input),
            stored(&other, FineForm::Far, input),
        );
        let alike = |k: &TileKey| {
            (finished.contains(k) == theirs.0.contains(k))
                & (far.contains(k) == theirs.1.contains(k))
        };
        let (before, mut taken) = (tiles.len(), 0usize);
        tiles.retain(|key| {
            let same = alike(key) && round(&book, key).iter().all(alike);
            let Some(row) = same.then(|| words_row(&other, key)).flatten() else {
                return true;
            };
            taken += 1;
            if !dry {
                write_fine_record(&mut store, &at_of(FineForm::FarWords, key), &row);
                if taken % 1024 == 0 {
                    store.commit();
                }
            }
            false
        });
        if !dry {
            store.commit();
        }
        println!(
            "--take: {taken} of {before} tiles' rows from the copy, {:.0} s",
            t0.elapsed().as_secs_f64()
        );
    }
    // (`--from N`: the list's tiles from the Nth, a stopped pass's rest; `--stop-file PATH`: the pass ends after the batch under way
    // when that file stands, its rows kept and the store closed.)
    let from = args
        .iter()
        .position(|a| a == "--from")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .min(tiles.len());
    let whole_list = tiles.len();
    tiles.drain(..from);
    let stop_file = args
        .iter()
        .position(|a| a == "--stop-file")
        .and_then(|i| args.get(i + 1))
        .map(std::path::PathBuf::from);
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
        if finished.contains(&key) {
            let bytes = read_fine_record(store, &at_of(FineForm::Finished, &key)).ok().flatten()?;
            far_levels(&bytes, true)
        } else if far.contains(&key) {
            let bytes = read_fine_record(store, &at_of(FineForm::Far, &key)).ok().flatten()?;
            far_levels(&bytes, false)
        } else {
            None
        }
    };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    if args.iter().any(|a| a == "--at-finish") {
        let field = || {
            vd_terrain::plants::field::LawField::new(
                std::sync::Arc::clone(&laws),
                (&lattice, &artifact),
                sub,
                artifact.sea_m,
            )
        };
        let of = AtFinish {
            store: &store,
            at_of: &at_of,
            finished: &finished,
            geom,
            book: &book,
            field: &field,
            rules: (&columns, &outcrop),
        };
        check_at_finish(&of, &tiles, threads);
        return;
    }
    let mut held: BTreeMap<TileKey, Option<std::sync::Arc<Far>>> = BTreeMap::new();
    let (mut written, mut bytes_out, mut unread, mut refused) = (0usize, 0usize, 0usize, 0usize);
    let mut seen = 0usize;
    let same = args.iter().any(|a| a == "--same");
    let mut others = 0usize;
    // (A sample's tiles stand apart, each with its own eight neighbours to hold: a smaller batch for the same memory.)
    for batch in tiles.chunks(threads * if every > 1 { 2 } else { 16 }) {
        // The tiles the batch's windows read: each tile and the tiles holding its margin's cells.
        let mut needed: BTreeSet<TileKey> = BTreeSet::new();
        for key in batch {
            needed.insert(*key);
            needed.extend(round(&book, key));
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
                    let (areas_out, areas_sum) = (&areas_out, &areas_sum);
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
                                    if areas_out.is_some() {
                                        if let Some(one) = areas_under_copies(book, *key, geom, &f) {
                                            let mut sum = areas_sum.lock().expect("the counts");
                                            sum.0.iter_mut().zip(&one).for_each(|(s, v)| *s += v);
                                            sum.1 += 1;
                                        }
                                        return None;
                                    }
                                    let copies = &f.copies;
                                    if let Some(whole) = f.whole.as_ref().filter(|_| !copies_only) {
                                        let levels = finished_words(&mut field, (columns, outcrop), (book, *key), geom, whole, copies)?;
                                        if compare {
                                            print_compare(&mut field, (columns, outcrop), book, *key, geom, &f, &levels[0]);
                                            return None;
                                        }
                                        return encode_tile(&levels, copies);
                                    }
                                    let levels = copy_words(&mut field, (columns, outcrop), (book, *key), geom, copies)?;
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
                    if same && words_row(&store, &key).as_ref() != Some(&row) {
                        others += 1;
                        println!("NOT THE STORED ROW: {key:?}");
                    }
                    if !dry {
                        write_fine_record(&mut store, &at_of(FineForm::FarWords, &key), &row);
                    }
                }
                None if held.get(&key).is_none_or(Option::is_none) => unread += 1,
                None => refused += 1,
            }
        }
        if !dry {
            store.commit();
        }
        seen += batch.len();
        eprintln!(
            "  {written} tiles' words, {:.0} MB, {unread} unread, {refused} refused, {:.0} s; the list at {} of {whole_list}",
            bytes_out as f64 / 1e6,
            t0.elapsed().as_secs_f64(),
            from + seen
        );
        if stop_file.as_ref().is_some_and(|f| f.exists()) {
            println!("STOPPED by its file: go on with --from {}", from + seen);
            break;
        }
    }
    if let Some(path) = &areas_out {
        let (sum, n) = &*areas_sum.lock().expect("the counts");
        let mut text = String::from("slope,area,bin,cells,crowns\n");
        for (at, v) in sum.iter().enumerate().filter(|(_, v)| **v > 0.0) {
            text += &format!(
                "{},{},{},{v:.3},0\n",
                at / BINS / AREA_CLASSES,
                at / BINS % AREA_CLASSES,
                at % BINS
            );
        }
        std::fs::write(path, text).expect("the counts' file");
        println!("the areas under the 512 m cells of {n} finished tiles -> {path}");
    }
    if same {
        println!(
            "{} of {written} rows are the store's own bytes",
            written - others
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
