//! ★ THE PLANTS' RECORDS AHEAD OF A FLIGHT (2026-12-19, after `PLANTS_VERSION` 4: the descent film's trees never came — every stored
//! record was of the older law, and the planet's shard made them again one at a time beside a swapping client): reads the home
//! planet's realm store (the cluster down) and, for every finished 16 m tile within the standing trees' reach of one of the views
//! named (`vd_terrain::artifact::trees_within_of_head`, the gateway's own call), makes its plants record by the shard's own code
//! (`vd_terrain::plants::record::make` on a `LawField` of the stored climate, the 16 m book of the finished tiles round it with
//! their river lists, the body's points' rule) and keeps it under the shard's own key (`FineForm::Plants`, the 16 m level's word
//! with the plants' version folded). The same bytes the shard makes (the record is the same on any number of threads, B388/B392);
//! a tile whose ring of two is not all held is left for the shard, as the shard leaves it. One record at a time on every core.
//!
//! `--views <file>`: one view a line, `x,y,z` in metres in the body's frame (the eye's positions of a flight).
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example plants_ahead -- --views <file> [--dry]`

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record, write_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::tile::{decode_river_list, decode_water_levels, input_word_of};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// Every tile stored under `input` in `form` at `level`.
fn stored(store: &vd_io_prod::store::RedbStore, form: FineForm, input: u64, level: u8) -> BTreeSet<TileKey> {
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
    // (`--verify`: a tile already holding this version's record is made again and compared with it, byte for byte — the check
    // that this pass makes the shard's own bytes; nothing written.)
    let verify = args.iter().any(|a| a == "--verify");
    let views_file = args
        .iter()
        .position(|a| a == "--views")
        .and_then(|i| args.get(i + 1))
        .expect("--views <file>");
    let views: Vec<([f64; 3], f64)> = std::fs::read_to_string(views_file)
        .expect("the views' file")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = l.split(',').map(|n| n.trim().parse().expect("a view's number")).collect();
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            ([v[0] / r, v[1] / r, v[2] / r], r)
        })
        .collect();
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = {
        let held = BTreeSet::from([RealmId::System(vd_bins::HOME_SYSTEM)]);
        let lineage = BTreeSet::from([vd_core::worldgen::GALAXY]);
        vd_bins::body_charter(UNIVERSE, &held, &lineage, vd_core::worldgen::HOME_PLANET).expect("the body's charter")
    };
    let solve_words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let mut store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()).expect("the climate record");
    let sub = vd_terrain::substance::SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..vd_terrain::substance::SubstanceWords::of(&solve_words)
    };
    let laws = std::sync::Arc::new(
        vd_terrain::plants::field::FieldLaws::new(&body, &record, (&solve_words, &sub), artifact.sea_m)
            .expect("the plants' laws"),
    );
    // The shard's 16 m word (`FineWork::inputs[1]`: the game's, no bench fill, no try forms) and its plants' key.
    let word = vd_bins::lowland_fill::salt(
        vd_bins::asset_forms::salt(input_word_of(FineLevel::L2, artifact.digest())),
        false,
        true,
    );
    let plants_input = vd_seed::digest::fnv1a_u64(word, u64::from(vd_terrain::plants::record::PLANTS_VERSION));
    let at = |form, input, key: TileKey| FineAt {
        form,
        input,
        level: FineLevel::L2.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
    };
    let t0 = Instant::now();
    let finished = stored(&store, FineForm::Finished, word, FineLevel::L2.id());
    let band = {
        let drawn = artifact.drawn_range_m(&lattice);
        (drawn.0, drawn.1, artifact.sea_m)
    };
    let wanted: Vec<TileKey> = finished
        .iter()
        .copied()
        .filter(|k| vd_terrain::artifact::trees_within_of_head(&body, band, (k.face.index(), k.tx as u32, k.ty as u32), &views))
        .collect();
    let have: usize = wanted
        .iter()
        .filter(|k| matches!(read_fine_record(&store, &at(FineForm::Plants, plants_input, **k)), Ok(Some(_))))
        .count();
    println!(
        "{} finished 16 m tiles under {word:#x}; {} within the trees' reach of {} views ({} already hold version {}), listed in {:.1} s",
        finished.len(),
        wanted.len(),
        views.len(),
        have,
        vd_terrain::plants::record::PLANTS_VERSION,
        t0.elapsed().as_secs_f64()
    );
    if dry {
        return;
    }
    let mut book = FineBook::new(FineLevel::L2, &body, &lattice, artifact.sea_m).expect("the 16 m book");
    book.set_points_seed(body.seed());
    let side = book.side() as i64;
    let n = i64::from(book.edge_cells());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut loaded: BTreeMap<TileKey, bool> = BTreeMap::new();
    let (mut made, mut short, mut refused, mut kept) = (0usize, 0usize, 0usize, 0usize);
    let (mut same, mut differ) = (0usize, 0usize);
    for key in &wanted {
        let old = read_fine_record(&store, &at(FineForm::Plants, plants_input, *key)).ok().flatten();
        if old.is_some() != verify {
            kept += usize::from(old.is_some());
            continue;
        }
        // The ring of two round the tile (the shard's `ring_held`): each ring tile read from the store into the book.
        let mut ring_ok = true;
        for dy in -2i64..=2 {
            for dx in -2i64..=2 {
                let (cx, cy) = ((i64::from(key.tx) + dx) * side + side / 2, (i64::from(key.ty) + dy) * side + side / 2);
                if cx < 0 || cy < 0 || cx >= n || cy >= n {
                    continue;
                }
                let k = book.key_at(key.face, 0, cx, cy);
                let held = *loaded.entry(k).or_insert_with(|| {
                    let Some(bytes) = read_fine_record(&store, &at(FineForm::Finished, word, k)).ok().flatten() else {
                        return false;
                    };
                    let Some((_, levels)) = decode_water_levels(&bytes, FineLevel::L2) else {
                        return false;
                    };
                    book.insert_water_from(k, 0, levels);
                    if let Some(links) = decode_river_list(&bytes).filter(|l| !l.is_empty()) {
                        book.insert_rivers(k, links);
                    }
                    true
                });
                ring_ok &= held && book.sample0(key.face, cx, cy).is_some();
            }
        }
        if !ring_ok {
            short += 1;
            continue;
        }
        let t = Instant::now();
        let mut field = vd_terrain::plants::field::LawField::new(std::sync::Arc::clone(&laws), (&lattice, &artifact), sub, artifact.sea_m);
        let bytes = vd_terrain::plants::record::make(&mut field, &body, &book, (*key, threads))
            .and_then(|r| vd_terrain::plants::record::encode(&r));
        match (bytes, &old) {
            (Some(b), Some(old)) => {
                if &b == old {
                    same += 1;
                } else {
                    differ += 1;
                }
                println!(
                    "  {:?} {} {}: {} KB made again, {} the stored {} KB",
                    key.face,
                    key.tx,
                    key.ty,
                    b.len() / 1024,
                    if &b == old { "the same as" } else { "DIFFERENT from" },
                    old.len() / 1024
                );
            }
            (Some(b), None) => {
                write_fine_record(&mut store, &at(FineForm::Plants, plants_input, *key), &b);
                store.commit();
                made += 1;
                println!(
                    "  {:?} {} {}: {} KB in {:.1} s ({made} made)",
                    key.face,
                    key.tx,
                    key.ty,
                    b.len() / 1024,
                    t.elapsed().as_secs_f64()
                );
            }
            (None, _) => refused += 1,
        }
    }
    if verify {
        println!("THE PLANTS AHEAD, VERIFIED: {same} the same bytes, {differ} different, {short} without their ring, {refused} refused");
    }
    println!(
        "THE PLANTS AHEAD: {made} made, {kept} kept, {short} without their ring, {refused} refused; {:.0} s",
        t0.elapsed().as_secs_f64()
    );
}
