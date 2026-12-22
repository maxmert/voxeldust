//! A bench probe (2026-12-21, the gateway's late record): the climate record the home planet's store holds — its version word, a
//! hash of its bytes and whether this build reads it — then, with `compute`, the record computed again from the stored world as
//! the planet's shard computes it, timed, and its bytes read back; with `drop`, the stored record deleted, so the planet's next
//! start computes it again and it lands after the gateways took the artifact (the late record's check in the game); with `dusk`,
//! the climate's cells where the star stands 0.5 to 8 degrees up near their noon (a stand there keeps its low sun for hours): their
//! ground, cover and clouds in the season (`VD_STAR=x,y,z` the star's direction in the body's own frame, `VD_SEASON` its degrees,
//! `VD_STAR_HEIGHT=low,high` another range of the star's height).
//!
//! `VD_REALM_STORE=<the home planet's store file, the cluster down> cargo run --release -p vd-bins --example record_probe [compute|drop|dusk] [THREADS]`

use vd_core::pose::RealmId;
use vd_sim::io::Store;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let word = std::env::args().nth(1).unwrap_or_default();
    let threads: usize = std::env::args().nth(2).map_or(10, |t| t.parse().expect("threads"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("the home planet's charter");
    let words = vd_bins::solve_words_of(&charter);
    let realm = RealmId::Planet(body.seed());
    let env = vd_bins::process_env();
    let mut store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let digest = artifact.digest();
    let raw = store.get(&vd_sim::stub::built_store::sea_wind_key(digest));
    match &raw {
        Some(b) => println!(
            "stored record: {} bytes, hash {:016x}, version word {}, this build reads it: {}",
            b.len(),
            vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, b),
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            vd_terrain::sea_wind::SeaWind::from_bytes(b).is_some()
        ),
        None => println!("no stored record under the artifact's digest"),
    }
    if word == "drop" {
        store.delete(&vd_sim::stub::built_store::sea_wind_key(digest));
        store.commit();
        println!("the stored record is dropped");
    }
    if word == "dusk" {
        let record = raw
            .as_deref()
            .and_then(vd_terrain::sea_wind::SeaWind::from_bytes)
            .expect("a record this build reads");
        dusk(&record, &lattice, &artifact);
    }
    if word == "compute" {
        let clock = std::time::Instant::now();
        let climate = vd_terrain::sea_wind::climate_of(&body, &lattice, &words, &artifact, threads);
        println!("climate_of: {:.0} s, some: {}", clock.elapsed().as_secs_f64(), climate.is_some());
        if let Some((wind, _)) = climate {
            let bytes = wind.to_bytes();
            println!(
                "computed record: {} bytes, hash {:016x}, reads back: {}",
                bytes.len(),
                vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, &bytes),
                vd_terrain::sea_wind::SeaWind::from_bytes(&bytes).is_some()
            );
        }
    }
}

/// The `dusk` word's list, one cell a line.
fn dusk(
    record: &vd_terrain::sea_wind::SeaWind,
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    artifact: &vd_terrain::artifact::Artifact,
) {
    let star: Vec<f64> = std::env::var("VD_STAR")
        .expect("VD_STAR=x,y,z")
        .split(',')
        .map(|v| v.parse().expect("a number"))
        .collect();
    let season = std::env::var("VD_SEASON").map_or(-83.27, |v| v.parse().expect("degrees"));
    let window = std::env::var("VD_STAR_HEIGHT").unwrap_or_else(|_| "0.5,8".into());
    let (low, high) = window.split_once(',').expect("VD_STAR_HEIGHT=low,high");
    let (low, high): (f64, f64) = (
        low.parse().expect("degrees"),
        high.parse().expect("degrees"),
    );
    let step = vd_client::season::season_step(f64::to_radians(season), record.seasons);
    let cover = vd_client::season::season_cover(record, step).expect("the cover");
    let base = vd_client::season::season_base(record, step).expect("the bases");
    let adiabatic = vd_client::season::season_adiabatic(record, step).expect("the water's share");
    let rows = record.rows as usize;
    let cols = 2 * rows;
    let cell_deg = 180.0 / rows as f64;
    // Each cell's ground: the land's share of its nodes, their mean and highest height over the sea.
    let mut ground = vec![(0u32, 0u32, 0i64, i64::MIN); rows * cols];
    for (n, row) in artifact.rows.iter().enumerate() {
        let d = vd_terrain::seasons::grid::unit(lattice.direction(n as u32)).map(|v| v.to_f64());
        let r = (((d[2] / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
            .asin()
            .to_degrees()
            + 90.0)
            / cell_deg) as usize;
        let c = (d[1].atan2(d[0]).to_degrees().rem_euclid(360.0) / cell_deg) as usize;
        let g = &mut ground[r.min(rows - 1) * cols + c.min(cols - 1)];
        let z = i64::from(row.z_m) - i64::from(artifact.sea_m);
        *g = (g.0 + 1, g.1 + u32::from(z > 0), g.2 + z, g.3.max(z));
    }
    println!(
        "sea level {} m over the ladder's radius, {rows} x {cols} cells of {cell_deg} degrees",
        artifact.sea_m
    );
    println!("   lat     lon  star  hour  land  mean m   top m  cover  base m  water");
    for r in 0..rows {
        let lat = (r as f64 + 0.5) * cell_deg - 90.0;
        for c in 0..cols {
            let lon = (c as f64 + 0.5) * cell_deg;
            let (la, lo) = (lat.to_radians(), lon.to_radians());
            let up = [la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()];
            let height = (up[0] * star[0] + up[1] * star[1] + up[2] * star[2])
                .asin()
                .to_degrees();
            let hour =
                (lon - star[1].atan2(star[0]).to_degrees() + 180.0).rem_euclid(360.0) - 180.0;
            if !(low..=high).contains(&height) || hour.abs() > 30.0 {
                continue;
            }
            let (n, land, sum, top) = ground[r * cols + c];
            println!(
                "{lat:6.1} {:7.1} {height:5.1} {hour:5.1} {:5.2} {:7.0} {:7} {:6.2} {:7.0} {:6.2}",
                (lon + 180.0).rem_euclid(360.0) - 180.0,
                f64::from(land) / f64::from(n.max(1)),
                sum as f64 / f64::from(n.max(1)),
                top,
                cover[r * cols + c],
                base[r * cols + c],
                adiabatic[r * cols + c]
            );
        }
    }
}
