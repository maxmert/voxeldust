//! ★ THE FAR SHARES' COST (ruling B247 item 3, the order "cost first"): the planet's shard's own fold
//! (`vd_terrain::far_shares::fold_artifact`) of a stored world and its climate record, timed on the threads named, the
//! record's bytes by level (raw and coded), and the record written to OUT for a look.
//!
//! `VD_REALM_STORE=<a copy-on-write clone of the home planet's store> cargo run --release -p vd-bins --example far_fold -- OUT
//! [THREADS…]`

use vd_core::pose::RealmId;
use vd_terrain::far_shares::{FarShares, PLANES, cells_per_edge, fold_artifact};
use vd_terrain::substance::SubstanceWords;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().expect("OUT");
    let threads: Vec<usize> = if args.len() > 1 {
        args[1..]
            .iter()
            .map(|v| v.parse().expect("THREADS"))
            .collect()
    } else {
        vec![6]
    };
    let universe = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(universe).expect("the home planet");
    let charter = vd_bins::home_body_charter(universe).expect("its charter");
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let head = vd_sim::stub::built_store::decode_artifact_head(
        &vd_sim::io::Store::get(&store, &vd_sim::stub::built_store::artifact_head_key())
            .expect("the store holds a world"),
    )
    .expect("the head decodes");
    let artifact = vd_bins::artifact_store::read_artifact(&store, head.world_tag, &lattice)
        .expect("the stored world reads")
        .expect("the stored world is whole");
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest());
    let words = SubstanceWords::of(&vd_bins::solve_words_of(&charter));
    // ★ S5: the bare rock by the record's outcrop (the shard's own call), or by the provinces under `VD_FAR_ROCK=0`.
    let laws = (std::env::var("VD_FAR_ROCK").as_deref() != Ok("0"))
        .then(|| vd_terrain::structure::OutcropLaws::of(&body));
    println!(
        "the far shares: digest {:x?}, edge {}, {} nodes, climate record {}",
        artifact.digest(),
        lattice.edge,
        lattice.node_count(),
        record.is_some()
    );
    let mut fold = None;
    for t in threads {
        let started = std::time::Instant::now();
        let f = fold_artifact(
            &artifact,
            &lattice,
            words,
            record.as_ref(),
            laws.as_ref(),
            t,
        );
        println!(
            "fold on {t} threads: {:.2} s",
            started.elapsed().as_secs_f64()
        );
        fold = Some(f);
    }
    let fold = fold.expect("a fold");
    // ★ S5: the land's rock mix over the first level (each cell's rock planes weighted by its land).
    let k = fold.first();
    let n = cells_per_edge(fold.edge, k);
    let mut mix = [0.0f64; vd_terrain::substance::ROCK_MATERIALS];
    for f in vd_seed::bend::Face::ALL {
        for j in 0..n {
            for i in 0..n {
                if let Some(c) = fold.cell(k, f, i, j) {
                    let land = f64::from(c[vd_terrain::far_shares::LAND]);
                    for (m, x) in mix.iter_mut().enumerate() {
                        *x += land * f64::from(c[vd_terrain::far_shares::ROCK + m]);
                    }
                }
            }
        }
    }
    let total: f64 = mix.iter().sum();
    let names: Vec<String> = vd_terrain::substance::Material::ALL[..mix.len()]
        .iter()
        .zip(mix)
        .filter(|(_, x)| *x > 0.0)
        .map(|(m, x)| format!("{m:?} {:.1} %", 100.0 * x / total))
        .collect();
    println!("the land's rock: {}", names.join(", "));
    let started = std::time::Instant::now();
    let bytes = fold.to_bytes().expect("the record codes");
    let coded_s = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let back = FarShares::from_bytes(&bytes).expect("the record decodes");
    let decoded_s = started.elapsed().as_secs_f64();
    assert_eq!(back, fold, "the record round-trips");
    // Each level's raw cells and its coded bytes, read off the record's own lengths (the head, then each level's faces'
    // planes, each a length and its code).
    let mut at = 39usize;
    let mut total_raw = 0usize;
    let mut rock_coded = 0usize;
    for k in fold.first()..=fold.last() {
        let n = cells_per_edge(fold.edge, k) as usize;
        let raw = 6 * n * n * PLANES;
        total_raw += raw;
        let mut coded = 0usize;
        for q in 0..6 * PLANES {
            let len = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("a length")) as usize;
            coded += 4 + len;
            if (vd_terrain::far_shares::ROCK..vd_terrain::far_shares::PROVINCE)
                .contains(&(q % PLANES))
            {
                rock_coded += 4 + len;
            }
            at += 4 + len;
        }
        let mut land = 0usize;
        for f in vd_seed::bend::Face::ALL {
            for j in 0..n as u32 {
                for i in 0..n as u32 {
                    if fold.cell(k, f, i, j).is_some_and(|c| c[0] > 0) {
                        land += 1;
                    }
                }
            }
        }
        println!(
            "level {k}: {n}² cells a face, {} cells, {land} with land, raw {:.3} MB, coded {:.3} MB ({:.2} bytes a land \
             cell)",
            6 * n * n,
            raw as f64 / 1.0e6,
            coded as f64 / 1.0e6,
            coded as f64 / land.max(1) as f64
        );
    }
    println!(
        "the record: {:.3} MB coded against {:.2} MB raw, coded in {coded_s:.2} s, decoded in {decoded_s:.2} s",
        bytes.len() as f64 / 1.0e6,
        total_raw as f64 / 1.0e6,
    );
    println!("the rock planes: {:.3} MB coded", rock_coded as f64 / 1.0e6);
    std::fs::write(out, &bytes).expect("the record writes");
    println!("wrote {out}");
}
