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
use vd_terrain::fine::tile::{decode_water_levels, decode_water_range, input_word_of};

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
    let body = match args.iter().position(|a| a == "--planet").and_then(|i| args.get(i + 1)) {
        Some(seed) => {
            let seed: u64 = seed.parse().expect("a planet's seed");
            vd_bins::home_system_body(UNIVERSE, seed).expect("a planet of the home system")
        }
        None => vd_bins::home_body(UNIVERSE).expect("the home planet"),
    };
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
    let t0 = Instant::now();
    let finished = stored(&store, FineForm::Finished, input);
    let far = stored(&store, FineForm::Far, input);
    let tiles: Vec<(TileKey, FineForm)> = finished
        .iter()
        .map(|&k| (k, FineForm::Finished))
        .chain(far.iter().filter(|k| !finished.contains(k)).map(|&k| (k, FineForm::Far)))
        .collect();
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
        let folded: Vec<(TileKey, Option<Vec<FarNode>>)> = std::thread::scope(|s| {
            let chunk = records.len().div_ceil(threads).max(1);
            let handles: Vec<_> = records
                .chunks(chunk)
                .map(|part| {
                    let (lattice, sea_m) = (&lattice, artifact.sea_m);
                    s.spawn(move || {
                        part.iter()
                            .map(|(key, form, bytes)| {
                                let rows = bytes.as_deref().and_then(|b| {
                                    let k = vd_bins::fine_source::FAR_FIRST_LEVEL;
                                    let (levels, index) = match form {
                                        FineForm::Finished => (decode_water_levels(b, FineLevel::L1)?.1, k as usize),
                                        _ => {
                                            let (_, lo, levels) = decode_water_range(b, FineLevel::L1)?;
                                            (levels, (k as usize).checked_sub(lo as usize)?)
                                        }
                                    };
                                    let planes = (
                                        levels.heights.get(index)?.as_slice(),
                                        levels.level.get(index)?.as_slice(),
                                        levels.wet.get(index)?.as_slice(),
                                    );
                                    Some(tile_far_ground(*key, planes, k, geom, lattice, sea_m))
                                });
                                (*key, rows.filter(|r| !r.is_empty()))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a fold")).collect()
        });
        for ((key, rows_of), (_, _, bytes)) in folded.into_iter().zip(&records) {
            match rows_of {
                Some(r) => {
                    solved.insert(key);
                    rows.extend(r);
                }
                None if bytes.is_none() => unread += 1,
                None => {
                    if undecoded == 0 {
                        let b = bytes.as_deref().unwrap_or_default();
                        eprintln!("the first undecoded record ({:?}): {} bytes, head {:?}", key, b.len(), &b[..b.len().min(8)]);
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
    let record = encode_far_ground(&rows, &solved, lattice.edge, shift).expect("the record codes");
    let before = store.get(&far_lakes_key(input)).map_or(0, |b| b.len());
    println!(
        "THE FAR GROUND (ruling B398): {:.2} MB coded ({:.2} bytes a node); the far lakes' row held {before} bytes before",
        record.len() as f64 / 1e6,
        record.len() as f64 / rows.len().max(1) as f64
    );
    // Read back before it is kept: the same rows, the same tiles.
    let (back, back_solved) =
        vd_terrain::fine::far::decode_far_ground(&record, &lattice).expect("the record reads back");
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
    println!("kept under the far lakes' row; {:.1} s in all", t0.elapsed().as_secs_f64());
}
