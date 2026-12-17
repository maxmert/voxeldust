//! ★ THE FAR GROUND FROM THE STORED TILES (ruling B398: the far rungs as the fold of the solved ground). Reads a body's realm
//! store (the cluster down), folds every stored 128 m tile — finished or far copies, under this build's input word — at the
//! far copies' first level (`fine_source::FAR_FIRST_LEVEL`, 512 m cells: 16 × 16 a node) into its nodes' far ground (`vd_terrain::fine::far::tile_far_ground`: the share, the dry ground, the floor, the
//! level), codes the record (`encode_far_ground`, with the solved tiles' bits) and keeps it under the far lakes' row
//! (`far_lakes_key`; the record names its own form, so the shard reads it back and offers it as it offers the far lakes, and
//! every client reads either form). On every core: the main thread reads the records, the workers decode and fold them.
//!
//! The body is the home planet unless `--planet <seed>` names another planet of the home system (the same code for every body).
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_ground [-- --planet <seed>] [-- --dry]`

use std::collections::BTreeSet;
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{
    FineAt, FineForm, far_lakes_key, fine_word_range, read_fine_record,
};
use vd_terrain::fine::far::{FarNode, SolvedTiles, encode_far_ground, tile_far_ground};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::tile::{decode_water_levels_runon, decode_water_range_runon, input_word_of};
use vd_terrain::plants::far_canopy::{FarCanopy, Mix, cell_whole, tile_canopy};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// Every tile stored under `input` in `form` at the 128 m level.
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dry = args.iter().any(|a| a == "--dry");
    // (`--limit N`: the first N tiles alone, a timing's run; `--no-canopy`: the far ground without its canopy.)
    let limit = args
        .iter()
        .position(|a| a == "--limit")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok());
    let with_canopy = !args.iter().any(|a| a == "--no-canopy");
    let planet = args
        .iter()
        .position(|a| a == "--planet")
        .and_then(|i| args.get(i + 1))
        .map(|seed| seed.parse::<u64>().expect("a planet's seed"));
    let body = match planet {
        Some(seed) => {
            vd_bins::home_system_body(UNIVERSE, seed).expect("a planet of the home system")
        }
        None => vd_bins::home_body(UNIVERSE).expect("the home planet"),
    };
    // The body's charter (its solve words: the plants' laws read them, B386–B391).
    let charter = {
        let held = std::collections::BTreeSet::from([vd_core::pose::RealmId::System(
            vd_bins::HOME_SYSTEM,
        )]);
        let lineage = std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]);
        let realm = planet.map_or(vd_core::worldgen::HOME_PLANET, |seed| {
            vd_core::pose::RealmId::Planet(seed)
        });
        vd_bins::body_charter(UNIVERSE, &held, &lineage, realm).expect("the body's charter")
    };
    let solve_words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let geom = LevelGeom::of(FineLevel::L1, &body, &lattice).expect("the 128 m level applies");
    let env = vd_bins::process_env();
    let mut store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let input = input_word_of(FineLevel::L1, artifact.digest());
    // ★ THE PLANTS' LAWS (B398 step 4): the climate record beside the world and the charter's words, as the shard reads them.
    let laws = with_canopy
        .then(|| vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()))
        .flatten()
        .and_then(|record| {
            let sub = vd_terrain::substance::SubstanceWords {
                age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
                ..vd_terrain::substance::SubstanceWords::of(&solve_words)
            };
            vd_terrain::plants::field::FieldLaws::new(
                &body,
                &record,
                (&solve_words, &sub),
                artifact.sea_m,
            )
            .map(|laws| (std::sync::Arc::new(laws), sub))
        });
    println!(
        "the canopy's laws: {}",
        if laws.is_some() {
            "read"
        } else {
            "none (no canopy)"
        }
    );
    let t0 = Instant::now();
    let finished = stored(&store, FineForm::Finished, input);
    let far = stored(&store, FineForm::Far, input);
    let mut tiles: Vec<(TileKey, FineForm)> = finished
        .iter()
        .map(|&k| (k, FineForm::Finished))
        .chain(
            far.iter()
                .filter(|k| !finished.contains(k))
                .map(|&k| (k, FineForm::Far)),
        )
        .collect();
    if let Some(n) = limit {
        tiles.truncate(n);
    }
    println!(
        "{} tiles to fold ({} finished, {} far copies) under the word {input:#x}, listed in {:.1} s",
        tiles.len(),
        finished.len(),
        tiles.len() - finished.len(),
        t0.elapsed().as_secs_f64()
    );
    let shift = FineLevel::L1.tile_nodes_shift();
    let mut solved = SolvedTiles::new(lattice.edge >> shift);
    let mut rows: Vec<FarNode> = Vec::new();
    let mut mixes: Vec<(usize, Mix)> = Vec::new();
    // (Tiles whose record holds no run-on fold at the level read: their canopy the law at the height alone — counted.)
    let mut no_canopy = 0usize;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let (mut unread, mut undecoded) = (0usize, 0usize);
    for batch in tiles.chunks(threads * 64) {
        // The records read here, one after another (the store's one handle); decoded and folded on every core.
        let records: Vec<(TileKey, FineForm, Option<Vec<u8>>)> = batch
            .iter()
            .map(|&(key, form)| {
                let at = FineAt {
                    form,
                    input,
                    level: FineLevel::L1.id(),
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
                };
                (key, form, read_fine_record(&store, &at).ok().flatten())
            })
            .collect();
        type Folded = (TileKey, Option<(Vec<FarNode>, (Vec<(usize, Mix)>, bool))>);
        let folded: Vec<Folded> = std::thread::scope(|s| {
            let chunk = records.len().div_ceil(threads).max(1);
            let handles: Vec<_> = records
                .chunks(chunk)
                .map(|part| {
                    let (lattice, sea_m, artifact, laws) =
                        (&lattice, artifact.sea_m, &artifact, &laws);
                    s.spawn(move || {
                        // ★ One law field a worker (its own nodes' caches), on the artifact's rows.
                        let mut field = laws.as_ref().map(|(laws, sub)| {
                            vd_terrain::plants::field::LawField::new(
                                std::sync::Arc::clone(laws),
                                (lattice, artifact),
                                *sub,
                                sea_m,
                            )
                        });
                        part.iter()
                            .map(|(key, form, bytes)| {
                                let got = bytes.as_deref().and_then(|b| {
                                    let k = vd_bins::fine_source::FAR_FIRST_LEVEL;
                                    let (levels, index, fold) = match form {
                                        FineForm::Finished => {
                                            let (_, levels, fold) =
                                                decode_water_levels_runon(b, FineLevel::L1)?;
                                            (
                                                levels,
                                                k as usize,
                                                fold.get(k as usize).cloned().flatten(),
                                            )
                                        }
                                        _ => {
                                            let (_, lo, levels, fold) =
                                                decode_water_range_runon(b, FineLevel::L1)?;
                                            let index = (k as usize).checked_sub(lo as usize)?;
                                            (levels, index, fold.get(index).cloned().flatten())
                                        }
                                    };
                                    let planes = (
                                        levels.heights.get(index)?.as_slice(),
                                        levels.level.get(index)?.as_slice(),
                                        levels.wet.get(index)?.as_slice(),
                                    );
                                    let rows =
                                        tile_far_ground(*key, planes, k, geom, lattice, sea_m);
                                    // ★ THE FAR CANOPY (B398 step 4): the law over the tile's run-on classes and its nodes' facts.
                                    let canopy = match field.as_mut() {
                                        Some(f) => tile_canopy(
                                            f,
                                            *key,
                                            (planes.0, planes.2, fold.as_deref()),
                                            k,
                                            geom,
                                        ),
                                        None => Vec::new(),
                                    };
                                    let canopy = (canopy, fold.is_none());
                                    Some((rows, canopy))
                                });
                                (*key, got.filter(|(r, _)| !r.is_empty()))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("a fold"))
                .collect()
        });
        for ((key, rows_of), (_, _, bytes)) in folded.into_iter().zip(&records) {
            match rows_of {
                Some((r, (m, unfolded))) => {
                    solved.insert(key);
                    rows.extend(r);
                    no_canopy += usize::from(unfolded);
                    mixes.extend(m);
                }
                None if bytes.is_none() => unread += 1,
                None => {
                    if undecoded == 0 {
                        let b = bytes.as_deref().unwrap_or_default();
                        eprintln!(
                            "the first undecoded record ({:?}): {} bytes, head {:?}",
                            key,
                            b.len(),
                            &b[..b.len().min(8)]
                        );
                    }
                    undecoded += 1;
                }
            }
        }
    }
    println!(
        "folded: {} tiles solved, {} nodes ({} wet), {unread} unread, {undecoded} undecoded, in {:.1} s",
        solved.len(),
        rows.len(),
        rows.iter().filter(|r| r.share > 0).count(),
        t0.elapsed().as_secs_f64()
    );
    let mut record =
        encode_far_ground(&rows, &solved, lattice.edge, shift).expect("the record codes");
    let ground_len = record.len();
    // ★ THE FAR CANOPY's cells: each finest cell its tile's mix over its whole (B398 step 4), then the record's tail.
    let mut canopy_cells = 0usize;
    if laws.is_some() {
        let n = vd_terrain::far_shares::cells_per_edge(
            lattice.edge,
            vd_terrain::plants::far_canopy::FIRST_LEVEL,
        ) as usize;
        let per = (1u32 << geom.shift) >> vd_bins::fine_source::FAR_FIRST_LEVEL;
        let mut cells = vec![[0u8; vd_terrain::plants::far_canopy::PLANES]; 6 * n * n];
        for (index, mix) in &mixes {
            let (samples, nodes) = cell_whole(lattice.edge, *index, per);
            cells[*index] = mix.cell(samples, nodes);
            canopy_cells += 1;
        }
        let canopy = FarCanopy::from_first(lattice.edge, cells).expect("the canopy's levels");
        record = vd_terrain::fine::far::with_far_canopy(record, &canopy).expect("the canopy codes");
    }
    println!(
        "THE FAR CANOPY (B398 step 4): {canopy_cells} cells, {:.2} MB coded; {no_canopy} solved tiles without a run-on fold (read at the height alone)",
        (record.len() - ground_len) as f64 / 1e6
    );
    let before = store.get(&far_lakes_key(input)).map_or(0, |b| b.len());
    println!(
        "THE FAR GROUND (ruling B398): {:.2} MB coded ({:.2} bytes a node); the far lakes' row held {before} bytes before",
        record.len() as f64 / 1e6,
        record.len() as f64 / rows.len().max(1) as f64
    );
    // Read back before it is kept: the same rows, the same tiles.
    let (back, back_solved, _) =
        vd_terrain::fine::far::decode_far_ground_all(&record, lattice.edge)
            .expect("the record reads back");
    let mut sorted = rows.clone();
    sorted.sort_by_key(|r| r.node);
    assert_eq!(back, sorted, "the rows read back");
    assert_eq!(back_solved, solved, "the solved tiles read back");
    if dry {
        println!("--dry: nothing kept");
        return;
    }
    store.put(&far_lakes_key(input), &record.into());
    store.commit();
    println!(
        "kept under the far lakes' row; {:.1} s in all",
        t0.elapsed().as_secs_f64()
    );
}
