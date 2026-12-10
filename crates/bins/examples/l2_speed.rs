//! ★ THE 16 m SOLVE'S SPEED BENCH (B381: the world solve's speed, the cuts that keep the bytes). Each named 16 m tile (an 8 km node,
//! `FACE:I:J`) is solved as the home planet's shard solves it (`fine_source`'s `Job::Solve` for the 16 m level: the rivers' laws on
//! the climate record's seasons, the beds by rock kind, [`OutletRule::Deltas`], the game's river and hillslope switches) on the
//! finished 128 m tiles the store holds round it, and its wall time and a digest of every output printed — a speed change keeps
//! every digest. A bench only: nothing is written to the store.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store> cargo run --release -p vd-bins --example l2_speed -- FACE:I:J …
//! [--threads N]` (the tiles shared over N threads at once; one by default, for a clean per-tile time).

use std::collections::BTreeSet;
use std::sync::Mutex;

use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::l1::{OutletRule, TileKey};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::refine::BedLaw;
use vd_terrain::fine::tile::{decode_water_levels, input_word_of};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// One tile's answer: its place in the list, its key, its seconds and its digest (`None`: no tile).
type Solved = (usize, TileKey, f64, Option<u64>);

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
                tx: v[1].parse().expect("i"),
                ty: v[2].parse().expect("j"),
            }
        })
        .collect();
    assert!(!keys.is_empty(), "FACE:I:J … [--threads N]");
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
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
    let beds = {
        let mut b = BedLaw::new(&body, artifact.sea_m);
        b.rock_by_kind = true;
        b
    };
    // The finished 128 m tiles round every named node (five nodes each side), as the shard's book.
    let edge = lattice.edge as i32;
    let on = |i: i32, j: i32, n: i32| (0..n).contains(&i) && (0..n).contains(&j);
    let mut l1_keys: BTreeSet<TileKey> = BTreeSet::new();
    for k in &keys {
        for dy in -5..=5 {
            for dx in -5..=5 {
                let (ti, tj) = ((k.tx + dx) >> 3, (k.ty + dy) >> 3);
                if on(ti, tj, edge >> 3) {
                    l1_keys.insert(TileKey {
                        face: k.face,
                        tx: ti,
                        ty: tj,
                    });
                }
            }
        }
    }
    let level = FineLevel::L1;
    let mut book =
        FineBook::new(level, &body, &lattice, artifact.sea_m).expect("the level applies");
    let input = input_word_of(level, artifact.digest());
    let mut held = 0usize;
    for &key in &l1_keys {
        let at = FineAt {
            form: FineForm::Finished,
            input,
            level: level.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        let Ok(Some(bytes)) = read_fine_record(&store, &at) else {
            continue;
        };
        if let Some((_, w)) = decode_water_levels(&bytes, level) {
            assert!(book.insert_water_from(key, 0, w), "a stored tile is held");
            held += 1;
        }
    }
    println!(
        "THE 16 m SOLVE'S SPEED: {} tile(s) on {threads} thread(s), {held} of {} 128 m tiles held",
        keys.len(),
        l1_keys.len()
    );
    let next = Mutex::new(0usize);
    let results: Mutex<Vec<Solved>> = Mutex::new(Vec::new());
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
                    let at = std::time::Instant::now();
                    let tile = vd_terrain::fine::l2::solve_l2_rivers(
                        &body,
                        &lattice,
                        &artifact,
                        &book,
                        key,
                        OutletRule::Deltas,
                        Some(&beds),
                        None,
                        Some(&laws),
                    );
                    let secs = at.elapsed().as_secs_f64();
                    let d = tile.as_ref().map(tile_digest);
                    println!(
                        "  {key:?} in {secs:.2} s: {}",
                        tile.as_ref().map_or("no tile".to_string(), |t| format!(
                            "digest {:016x}, passes {}, links {}",
                            d.unwrap_or(0),
                            t.passes,
                            t.links.len()
                        ))
                    );
                    results.lock().expect("the results").push((i, key, secs, d));
                }
            });
        }
    });
    let mut r = results.into_inner().expect("the results");
    r.sort_by_key(|x| x.0);
    let total: f64 = r.iter().map(|x| x.2).sum();
    println!(
        "TOTAL {total:.2} s of solving over {} tile(s), {:.2} s wall",
        r.len(),
        all.elapsed().as_secs_f64()
    );
    for (_, key, secs, d) in &r {
        println!(
            "DIGEST {}:{}:{} {} {secs:.2}",
            key.face.index(),
            key.tx,
            key.ty,
            d.map_or("none".to_string(), |d| format!("{d:016x}"))
        );
    }
}

/// A digest of a solved 16 m tile's every output (heights, water, river shares, links, passes, the detail's sizes).
fn tile_digest(t: &vd_terrain::fine::l2::L2Tile) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(t.side as u64);
    eat(t.points as u64);
    eat(t.passes as u64);
    t.detail_cm.iter().for_each(|&v| eat(v as u64));
    t.quarters.iter().for_each(|&v| eat(v as u64));
    t.water.iter().for_each(|&v| eat(v as u64));
    t.river_share.iter().for_each(|&v| eat(u64::from(v)));
    for l in &t.links {
        let s = format!("{l:?}");
        eat(s.len() as u64);
        for b in s.bytes() {
            eat(u64::from(b));
        }
    }
    h
}
