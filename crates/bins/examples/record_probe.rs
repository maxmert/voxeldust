//! A bench probe (2026-12-21, the gateway's late record): the climate record the home planet's store holds — its version word and whether this build
//! reads it — then, with `compute`, the record computed again from the stored world as the planet's shard computes it, timed,
//! and its bytes read back.
//!
//! `VD_REALM_STORE=<the home planet's store file, the cluster down> cargo run --release -p vd-bins --example record_probe [compute] [THREADS]`

use vd_core::pose::RealmId;
use vd_sim::io::Store;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let compute = std::env::args().nth(1).is_some_and(|a| a == "compute");
    let threads: usize = std::env::args().nth(2).map_or(10, |t| t.parse().expect("threads"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("the home planet's charter");
    let words = vd_bins::solve_words_of(&charter);
    let realm = RealmId::Planet(body.seed());
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let digest = artifact.digest();
    let raw = store.get(&vd_sim::stub::built_store::sea_wind_key(digest));
    match &raw {
        Some(b) => println!(
            "stored record: {} bytes, version word {}, this build reads it: {}",
            b.len(),
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            vd_terrain::sea_wind::SeaWind::from_bytes(b).is_some()
        ),
        None => println!("no stored record under the artifact's digest"),
    }
    if compute {
        let clock = std::time::Instant::now();
        let climate = vd_terrain::sea_wind::climate_of(&body, &lattice, &words, &artifact, threads);
        println!("climate_of: {:.0} s, some: {}", clock.elapsed().as_secs_f64(), climate.is_some());
        if let Some((wind, _)) = climate {
            let bytes = wind.to_bytes();
            println!(
                "computed record: {} bytes, reads back: {}",
                bytes.len(),
                vd_terrain::sea_wind::SeaWind::from_bytes(&bytes).is_some()
            );
        }
    }
}
