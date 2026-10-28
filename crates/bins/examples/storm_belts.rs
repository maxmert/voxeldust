//! ★ THE HOME PLANET'S STORM BELTS, season by season (the weather design §17 W2.1; ruling B147): its stored world through
//! the seasons chain once (the planet shard's own wind job), then each season's air by latitude and the belts where a storm
//! grows faster than the friction spins it down — where they lie, how fast storms grow and die there, how large they are,
//! and the mean count round each belt (`m = 2π·a·cos φ / λ`), under both tropopause laws (the design's U-W3).
//!
//! ```text
//! cargo run --release -p vd-bins --example storm_belts -- WORLD.art [ROWS.bin]
//! ```
//! `WORLD.art` a solved world (`planet_stand store-get`); `ROWS.bin` keeps the season rows so a second reading skips the chain.
//! `WORLD` = `aqua`: THE AQUAPLANET READING — Earth's own charter words (the climate bench's) on an all-sea world of the home
//! planet's lattice, through the same chain: the laws read beside the published aquaplanet storm counts (Sinclair et al.
//! 2020: about 5.4 storms present a hemisphere, a mean life of 5.5 days) — a reading, never a target.

use std::collections::BTreeSet;
use vd_core::worldgen::{GALAXY, HOME_PLANET, HOME_SYSTEM};
use vd_terrain::sea_wind::SeasonRows;
use vd_weather_shard::laws::Air;
use vd_weather_shard::season::{
    belts, season_air, tropopause_robinson_catling_m, tropopause_skin_m,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let seed = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(seed).expect("the home planet");
    let charter = vd_bins::body_charter(
        seed,
        &BTreeSet::from([HOME_SYSTEM]),
        &BTreeSet::from([GALAXY]),
        HOME_PLANET,
    )
    .expect("its charter");
    if args.first().map(String::as_str) == Some("cells") {
        cells(&args[1], &body, &charter, false);
        return;
    }
    if args.first().map(String::as_str) == Some("swing") {
        cells(&args[1], &body, &charter, true);
        return;
    }
    let aqua = args.first().map(String::as_str) == Some("aqua");
    let words = if aqua {
        earth_words()
    } else {
        vd_bins::solve_words_of(&charter)
    };
    let rows_path = args.get(1).cloned();
    let rows = rows_path
        .as_deref()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| SeasonRows::from_bytes(&b))
        .unwrap_or_else(|| {
            let lattice = body.macro_lattice().expect("a lattice");
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
            let started = std::time::Instant::now();
            let rows = if aqua {
                // An all-sea world 4 km deep: the chain's ocean everywhere, the sea's level at nought.
                let steps = vd_terrain::solve::Z_STEPS_PER_M;
                let z = vec![-4_000 * steps; lattice.node_count()];
                let ocean = vec![true; lattice.node_count()];
                let sea = vd_terrain::climate::SeaView {
                    level: 0,
                    ocean: &ocean,
                };
                let mut state = vd_terrain::seasons::chain::SeasonState::new(&lattice, threads);
                let _ = vd_terrain::seasons::chain::seasonal_climate(
                    &body,
                    &lattice,
                    &words,
                    &z,
                    Some(sea),
                    threads,
                    &mut state,
                );
                vd_terrain::sea_wind::season_rows(&state, vd_terrain::seasons::chain::CLIMATE_ROWS)
            } else {
                let artifact = vd_bins::artifact_file::read(args.first().expect("WORLD.art"))
                    .expect("the world reads");
                vd_terrain::sea_wind::climate_of(&body, &lattice, &words, &artifact, threads)
                    .expect("the home planet has a climate")
                    .1
            };
            println!("the chain ran in {:.1} s", started.elapsed().as_secs_f64());
            if let Some(p) = rows_path.as_deref() {
                std::fs::write(p, rows.to_bytes()).expect("the rows write");
            }
            rows
        });
    let g = f64::from(charter.gravity_mm_s2) / 1_000.0;
    let mu = f64::from(words.mu_q8.expect("air")) / 256.0 / 1_000.0;
    let spin = std::f64::consts::TAU / f64::from(words.day_s.expect("a day"));
    let tilt_cos = f64::from(words.obliquity_cos_q1024.expect("a tilt")) / 1_024.0;
    let t_s = f64::from(words.t_surface_mk.expect("a surface")) / 1_000.0;
    let t_e = f64::from(words.t_eq_mk) / 1_000.0;
    let base = Air {
        radius_m: body.radius_m(),
        gravity_mps2: g,
        spin_radps: spin,
        molar_mass_kg_mol: mu,
        tropopause_m: 0.0,
    };
    let lapse = vd_terrain::climate::LAPSE_MOIST_SHARE * g / base.heat_capacity();
    let laws = [
        ("skin law", tropopause_skin_m(t_s, t_e, lapse)),
        (
            "Robinson & Catling",
            tropopause_robinson_catling_m(
                f64::from(words.p_surf_pa.expect("a pressure")),
                f64::from(words.scale_height_m.expect("a scale height")),
            ),
        ),
    ];
    println!(
        "{}: radius {:.0} km, g {g:.3}, day {:.1} h, tilt {:.1}°, μ {:.2} g/mol, T_s {t_s:.1} K, T_e {t_e:.1} K, \
         lapse {:.2} K/km; {} seasons on {} rows",
        if aqua {
            "the aquaplanet on Earth's words"
        } else {
            "the home planet"
        },
        body.radius_m() / 1_000.0,
        f64::from(words.day_s.unwrap_or(0)) / 3_600.0,
        tilt_cos.acos().to_degrees(),
        mu * 1_000.0,
        lapse * 1_000.0,
        rows.seasons,
        rows.rows
    );
    for (name, tropopause) in laws {
        let air = Air {
            tropopause_m: tropopause,
            ..base
        };
        // ★ THE LIST (W2.1): every other season held still, the storms alive at samples six hours apart (epoch 1), one list
        // stepped through them as the shard steps it.
        println!(
            "\n— the list, tropopause by the {name} ({:.1} km):",
            tropopause / 1_000.0
        );
        let storm_body = vd_weather_shard::list::StormBody {
            air,
            rows: rows.clone(),
            scale_height_m: f64::from(words.scale_height_m.expect("a scale height")),
            surface_pa: f64::from(words.p_surf_pa.expect("a pressure")),
        };
        // ★ THE CENSUS PICTURE (W2.4): `VD_CENSUS_PNG` names the file, written once, under the skin law.
        if name == "skin law"
            && let Ok(path) = std::env::var("VD_CENSUS_PNG")
        {
            census_png(&storm_body, &path);
        }
        for m in (0..rows.seasons).step_by(2) {
            let lambda = std::f64::consts::TAU * (f64::from(m) + 0.5) / f64::from(rows.seasons);
            let samples = 24;
            let mut list = vd_weather_shard::list::StormList::new(1, 10.0, storm_body.clone());
            let mut all = Vec::new();
            for k in 0..samples {
                all.extend(list.step(vd_weather_shard::list::Now {
                    now_s: 1.0e9 + f64::from(k) * 21_600.0,
                    season_angle: lambda,
                    season_rate: 0.0,
                }));
            }
            let lows = |south: bool| {
                all.iter()
                    .filter(|x| {
                        x.kind == vd_weather_shard::list::StormKind::Low && (x.lat < 0.0) == south
                    })
                    .count() as f64
                    / f64::from(samples)
            };
            let n = all.len().max(1) as f64;
            println!(
                "  season {m:>2}: lows S {:.1} N {:.1}, highs {:.1} a sample; life {:.1} d, radius {:.0} km, drift {:.1} m/s, deepest {:.1} hPa, mean |dp| {:.1} hPa",
                lows(true),
                lows(false),
                all.iter()
                    .filter(|x| x.kind == vd_weather_shard::list::StormKind::High)
                    .count() as f64
                    / f64::from(samples),
                all.iter().map(|x| x.life_s).sum::<f64>() / n / 86_400.0,
                all.iter().map(|x| x.radius_m).sum::<f64>() / n / 1_000.0,
                all.iter()
                    .map(|x| x.drift_east_ms.hypot(x.drift_north_ms))
                    .sum::<f64>()
                    / n,
                all.iter().map(|x| x.dp_pa).fold(0.0, f64::min) / 100.0,
                all.iter().map(|x| x.dp_pa.abs()).sum::<f64>() / n / 100.0,
            );
        }
        println!(
            "\n— tropopause by the {name}: {:.1} km",
            tropopause / 1_000.0
        );
        for m in 0..rows.seasons {
            let lambda = std::f64::consts::TAU * (f64::from(m) + 0.5) / f64::from(rows.seasons);
            let season = season_air(&rows, lambda).expect("a season");
            let found = belts(&air, &season);
            let dec = (tilt_cos.acos().sin() * lambda.sin()).asin().to_degrees();
            let mut line = format!(
                "season {m:>2} (λ {:>5.1}°, δ {dec:>+5.1}°):",
                lambda.to_degrees()
            );
            // The season's largest supercriticality, where it falls, and its storms' growth against the friction there.
            let (r_max, xi_max) = (0..season.lat.len())
                .map(|r| {
                    let (lat, t) = (season.lat[r], season.t_k[r]);
                    let dt_dy =
                        season.storm_gradient(r, air.radius_m, air.deformation_radius(lat, t));
                    (r, air.criticality(lat, t, dt_dy))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .expect("rows");
            line.push_str(&format!(
                " ξ max {xi_max:.2} at {:+.0}° (ΔT over ±L_R {:.1} K);",
                season.lat[r_max].to_degrees(),
                {
                    let (lat, t) = (season.lat[r_max], season.t_k[r_max]);
                    let reach = air.deformation_radius(lat, t);
                    season.storm_gradient(r_max, air.radius_m, reach) * 2.0 * reach
                }
            ));
            if found.is_empty() {
                line.push_str(" no belt");
            }
            for b in found {
                let r = b.core;
                let (lat, t) = (season.lat[r], season.t_k[r]);
                let dt_dy = season.storm_gradient(r, air.radius_m, air.deformation_radius(lat, t));
                let sigma = air.eady_growth(t, dt_dy);
                let tau = air.spin_down_s(lat, t);
                let wave = air.eady_wavelength(lat, t);
                let count = std::f64::consts::TAU * air.radius_m * lat.cos() / wave;
                line.push_str(&format!(
                    "  [{:+.0}°…{:+.0}°, core {:+.0}°: ξ {:.2}, grows e in {:.1} d, friction {:.1} d, L_R {:.0} km, \
                     λ {:.0} km, m {count:.2}, shear {:.1} m/s/km, wind {:+.1} m/s]",
                    season.lat[b.rows.0].to_degrees(),
                    season.lat[b.rows.1].to_degrees(),
                    lat.to_degrees(),
                    air.criticality(lat, t, dt_dy),
                    1.0 / sigma / 86_400.0,
                    tau / 86_400.0,
                    air.deformation_radius(lat, t) / 1_000.0,
                    wave / 1_000.0,
                    air.thermal_wind(lat, t, dt_dy) * 1_000.0,
                    season.east_ms[r],
                ));
            }
            println!("{line}");
        }
    }
}

/// ★ EARTH'S CHARTER, word for word — the climate bench's own (`examples/climate_bench.rs` `earth_words`): Earth's flux,
/// air, day, tilt (cos 23.4° = 940/1 024), eccentricity, year and water, on the home planet's radius and gravity.
fn earth_words() -> vd_terrain::solve::SolveWords {
    vd_terrain::solve::SolveWords {
        insolation_q12: 4_096,
        t_eq_mk: 255_000,
        t_surface_mk: Some(288_000),
        bond_albedo_q12: 1_253,
        mu_q8: Some(7_416),
        scale_height_m: Some(8_500),
        p_surf_pa: Some(101_325),
        tau_ir_q12: Some(2_458),
        day_s: Some(86_400),
        obliquity_cos_q1024: Some(940),
        ecc_q16: 1_097,
        year_s: 31_557_600,
        water_km3: 1_386_000_000,
        ..vd_terrain::home::home_solve_words()
    }
}

/// ★ THE ZONE CELL BY CELL (the weather design's WM1, "the season's temperature, land and sea apart"): the same laws on the
/// chain's per-cell season temperatures — each climate cell's gradient along its own meridian across its deformation radius
/// north and south — and, season by season, the share of each hemisphere inside the zone, its fastest growth, and where.
fn cells(
    world: &str,
    body: &vd_terrain::BodyDefinition,
    charter: &vd_core::look::BodyCharter,
    swing: bool,
) {
    let artifact = vd_bins::artifact_file::read(world).expect("the world reads");
    let lattice = body.macro_lattice().expect("a lattice");
    let words = vd_bins::solve_words_of(charter);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let z: Vec<i32> = artifact
        .rows
        .iter()
        .map(|r| i32::from(r.z_m) * steps)
        .collect();
    let ocean: Vec<bool> = artifact
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    let sea = vd_terrain::climate::SeaView {
        level: i32::from(artifact.sea_m) * steps,
        ocean: &ocean,
    };
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&lattice, threads);
    let _ = vd_terrain::seasons::chain::seasonal_climate(
        body,
        &lattice,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    let rows = vd_terrain::seasons::chain::CLIMATE_ROWS;
    let cols = state.last_season_air[0].t_k.len() / rows;
    if swing {
        // ★ THE SEASONS' SWING, LAND AND SEA APART: each climate cell's land share (by node area), then by 10° band the
        // mean of max − min over the seasons of its land cells (land share over a half) and its sea cells, and their means.
        let grid = vd_terrain::seasons::grid::ClimateGrid::new(
            vd_terrain::gf::Gf::from_f64(body.radius_m()),
            rows,
        );
        let (mut land_a, mut all_a) = (vec![0.0f64; rows * cols], vec![0.0f64; rows * cols]);
        for (node, &wet) in ocean.iter().enumerate() {
            let c = grid.cell_at(vd_terrain::seasons::grid::unit(
                lattice.direction(node as u32),
            ));
            let a = lattice.area_m2(node as u32) as f64;
            all_a[c] += a;
            if !wet {
                land_a[c] += a;
            }
        }
        println!(
            "the seasons' swing (max − min of the {} seasons), K, by band: land cells | sea cells (mean T)",
            state.last_season_air.len()
        );
        for band in 0..18 {
            let (lo, hi) = (-90.0 + 10.0 * band as f64, -80.0 + 10.0 * band as f64);
            let (mut sl, mut nl, mut ss, mut ns, mut tl, mut ts) =
                (0.0, 0usize, 0.0, 0usize, 0.0, 0.0);
            for r in 0..rows {
                let l = vd_weather_shard::season::row_latitude(r, rows).to_degrees();
                if !(lo..hi).contains(&l) {
                    continue;
                }
                for c in 0..cols {
                    let cell = r * cols + c;
                    let ts_: Vec<f64> = state
                        .last_season_air
                        .iter()
                        .map(|a| a.t_k[cell].to_f64())
                        .collect();
                    let range = ts_.iter().cloned().fold(f64::MIN, f64::max)
                        - ts_.iter().cloned().fold(f64::MAX, f64::min);
                    let mean = ts_.iter().sum::<f64>() / ts_.len() as f64;
                    if all_a[cell] > 0.0 && land_a[cell] / all_a[cell] > 0.5 {
                        sl += range;
                        tl += mean;
                        nl += 1;
                    } else {
                        ss += range;
                        ts += mean;
                        ns += 1;
                    }
                }
            }
            let avg = |s: f64, n: usize| if n > 0 { s / n as f64 } else { f64::NAN };
            println!(
                "  {lo:+4.0}°…{hi:+4.0}°: land {:5.1} K ({:5.1} K, {nl:>4} cells) | sea {:5.1} K ({:5.1} K, {ns:>4} cells)",
                avg(sl, nl),
                avg(tl, nl),
                avg(ss, ns),
                avg(ts, ns)
            );
        }
        return;
    }
    let g = f64::from(charter.gravity_mm_s2) / 1_000.0;
    let base = Air {
        radius_m: body.radius_m(),
        gravity_mps2: g,
        spin_radps: std::f64::consts::TAU / f64::from(charter.day_s.expect("a day")),
        molar_mass_kg_mol: f64::from(charter.mu_q8.expect("air")) / 256.0 / 1_000.0,
        tropopause_m: 0.0,
    };
    let lapse = vd_terrain::climate::LAPSE_MOIST_SHARE * g / base.heat_capacity();
    let air = Air {
        tropopause_m: tropopause_skin_m(
            f64::from(charter.t_surface_mk.expect("a surface")) / 1_000.0,
            f64::from(charter.t_eq_mk) / 1_000.0,
            lapse,
        ),
        ..base
    };
    let lat = |r: usize| vd_weather_shard::season::row_latitude(r, rows);
    println!(
        "the home planet cell by cell, {rows} × {cols} cells, tropopause {:.1} km (the skin law)",
        air.tropopause_m / 1e3
    );
    for (m, season) in state.last_season_air.iter().enumerate() {
        let t = |r: usize, c: usize| season.t_k[r * cols + c].to_f64();
        let (mut inside, mut all) = ([0usize; 2], [0usize; 2]);
        let mut best: Option<(f64, usize, usize, f64)> = None;
        let mut lat_sum = [0.0f64; 2];
        for r in 0..rows {
            let phi = lat(r);
            let hemi = usize::from(phi >= 0.0);
            for c in 0..cols {
                all[hemi] += 1;
                let here = t(r, c);
                let reach = air.deformation_radius(phi, here) / air.radius_m;
                let (south, north) = (
                    (phi - reach).max(-std::f64::consts::FRAC_PI_2),
                    (phi + reach).min(std::f64::consts::FRAC_PI_2),
                );
                let at = |l: f64| {
                    let x = ((l + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI
                        * rows as f64
                        - 0.5)
                        .clamp(0.0, (rows - 1) as f64);
                    let r0 = x.floor() as usize;
                    let r1 = (r0 + 1).min(rows - 1);
                    let w = x - r0 as f64;
                    t(r0, c) * (1.0 - w) + t(r1, c) * w
                };
                let dt_dy = (at(north) - at(south)) / (air.radius_m * (north - south));
                if let Some(net) = air.zone_growth(phi, here, dt_dy) {
                    inside[hemi] += 1;
                    lat_sum[hemi] += phi.to_degrees();
                    let sigma = air.eady_growth(here, dt_dy);
                    if best.is_none_or(|b| net > b.0) {
                        best = Some((net, r, c, sigma));
                    }
                }
            }
        }
        let share = |h: usize| 100.0 * inside[h] as f64 / all[h] as f64;
        let mean_lat = |h: usize| {
            if inside[h] > 0 {
                lat_sum[h] / inside[h] as f64
            } else {
                f64::NAN
            }
        };
        let lambda = std::f64::consts::TAU * (m as f64 + 0.5) / state.last_season_air.len() as f64;
        print!(
            "season {m:>2} (λ {:>5.1}°): south {:>5.1} % in the zone (mean {:+.0}°), north {:>5.1} % (mean {:+.0}°)",
            lambda.to_degrees(),
            share(0),
            mean_lat(0),
            share(1),
            mean_lat(1)
        );
        match best {
            Some((_, r, c, sigma)) => println!(
                "; fastest at {:+.0}° {:.0}°E, e in {:.1} d",
                lat(r).to_degrees(),
                (c as f64 + 0.5) * 360.0 / cols as f64,
                1.0 / sigma / 86_400.0
            ),
            None => println!(),
        }
    }
}

/// ★ THE CENSUS PICTURE (the weather design §17 W2.4): four seasons (the season's angle 0°, 90°, 180°, 270° — the north's
/// spring, its summer, its autumn, its winter), each row the globe seen from straight over the NORTH pole (left) and the
/// SOUTH pole (right), the equator the discs' rim: the season's air by latitude as the ground's tint (blue 250 K to red
/// 305 K, the 30° and 60° circles drawn), the storms alive at the instant as discs of their own radius (lows blue, highs
/// red, their opacity their strength), and the last three days of each one's track as dots. One list stepped hour by hour,
/// epoch 1, the season held at its angle, each row 97 days after the last.
fn census_png(body: &vd_weather_shard::list::StormBody, path: &str) {
    const D: u32 = 480;
    const GAP: u32 = 8;
    let mut img =
        image::RgbImage::from_pixel(2 * D + GAP, 4 * D + 3 * GAP, image::Rgb([16, 16, 20]));
    let a = body.air.radius_m;
    let unit = |lat: f64, lon: f64| [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
    // A disc pixel to a point on the hemisphere seen from over the pole (`north`), and back.
    let to_point = |x: u32, y: u32, north: bool| -> Option<[f64; 3]> {
        let u = (f64::from(x) + 0.5) / f64::from(D) * 2.0 - 1.0;
        let v = 1.0 - (f64::from(y) + 0.5) / f64::from(D) * 2.0;
        let r2 = u * u + v * v;
        if r2 > 1.0 {
            return None;
        }
        let z = (1.0 - r2).sqrt();
        Some(if north { [u, v, z] } else { [u, -v, -z] })
    };
    let to_pixel = |p: [f64; 3]| -> Option<(u32, u32, bool)> {
        let north = p[2] >= 0.0;
        let (u, v) = if north { (p[0], p[1]) } else { (p[0], -p[1]) };
        let x = ((u + 1.0) / 2.0 * f64::from(D)) as i64;
        let y = ((1.0 - v) / 2.0 * f64::from(D)) as i64;
        ((0..i64::from(D)).contains(&x) && (0..i64::from(D)).contains(&y))
            .then_some((x as u32, y as u32, north))
    };
    for (panel, lambda_deg) in [0.0f64, 90.0, 180.0, 270.0].into_iter().enumerate() {
        let lambda = lambda_deg.to_radians();
        let season = season_air(&body.rows, lambda).expect("a season");
        let y0 = panel as u32 * (D + GAP);
        for belt in vd_weather_shard::list::belt_reading(body, lambda) {
            let (lo, hi) = (
                belt.rows.first().map_or(0.0, |r| r.0.to_degrees()),
                belt.rows.last().map_or(0.0, |r| r.0.to_degrees()),
            );
            println!(
                "  λ {lambda_deg:.0}° belt {}: {lo:+.0}°…{hi:+.0}°, {:.2} waves alive, a mean life of {:.1} d",
                if belt.hemisphere == 0 { "S" } else { "N" },
                belt.alive(),
                belt.mean_life_s() / 86_400.0
            );
        }
        // The list, stepped hour by hour for twenty days, the tracks of the last three kept.
        let mut list = vd_weather_shard::list::StormList::new(1, 10.0, body.clone());
        let start = 1.0e9 + panel as f64 * 97.0 * 86_400.0;
        let hours = 20 * 24;
        let mut tracks: std::collections::BTreeMap<u64, Vec<(f64, f64)>> =
            std::collections::BTreeMap::new();
        let mut last = Vec::new();
        for h in 0..=hours {
            last = list.step(vd_weather_shard::list::Now {
                now_s: start + f64::from(h) * 3_600.0,
                season_angle: lambda,
                season_rate: 0.0,
            });
            if h >= hours - 72 {
                for s in &last {
                    tracks.entry(s.id).or_default().push((s.lat, s.lon));
                }
            }
        }
        for (side, north) in [(0u32, true), (1, false)] {
            let x0 = side * (D + GAP);
            for y in 0..D {
                for x in 0..D {
                    let Some(p) = to_point(x, y, north) else {
                        continue;
                    };
                    let lat = p[2].clamp(-1.0, 1.0).asin();
                    let t = ((season.temperature_at(lat) - 250.0) / 55.0).clamp(0.0, 1.0);
                    let mut px = [
                        90.0 + 120.0 * t,
                        110.0 + 40.0 * (1.0 - (2.0 * t - 1.0).abs()),
                        200.0 - 120.0 * t,
                    ];
                    let deg = lat.to_degrees().abs();
                    let ring = [30.0f64, 60.0].iter().any(|r| (deg - r).abs() < 0.35);
                    if ring {
                        px = px.map(|c| c * 0.7);
                    }
                    for s in &last {
                        let c = unit(s.lat, s.lon);
                        let cos = (p[0] * c[0] + p[1] * c[1] + p[2] * c[2]).clamp(-1.0, 1.0);
                        if cos.acos() <= s.radius_m / a {
                            let colour: [f64; 3] = match s.kind {
                                vd_weather_shard::list::StormKind::Low => [40.0, 80.0, 230.0],
                                vd_weather_shard::list::StormKind::High => [230.0, 60.0, 40.0],
                            };
                            let alpha = 0.2 + 0.6 * s.strength;
                            for k in 0..3 {
                                px[k] = px[k] * (1.0 - alpha) + colour[k] * alpha;
                            }
                        }
                    }
                    img.put_pixel(x0 + x, y0 + y, image::Rgb(px.map(|c| c as u8)));
                }
            }
        }
        for points in tracks.values() {
            for &(lat, lon) in points {
                if let Some((x, y, north)) = to_pixel(unit(lat, lon)) {
                    let x0 = if north { 0 } else { D + GAP };
                    for (dx, dy) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)] {
                        if x + dx < D && y + dy < D {
                            img.put_pixel(x0 + x + dx, y0 + y + dy, image::Rgb([15, 15, 15]));
                        }
                    }
                }
            }
        }
        // The count's own spread: lows alive at a hundred instants a week apart, each a fresh list (the closed form) — and
        // what a fresh list costs (a shard's first weather step: the year's quanta for its window, then the catch-up).
        let started = std::time::Instant::now();
        let counts: Vec<f64> = (0..100)
            .map(|k| {
                vd_weather_shard::list::storms_at(
                    1,
                    10.0,
                    body,
                    vd_weather_shard::list::Now {
                        now_s: 2.0e9 + f64::from(k) * 7.0 * 86_400.0,
                        season_angle: lambda,
                        season_rate: 0.0,
                    },
                    &[],
                )
                .iter()
                .filter(|s| s.kind == vd_weather_shard::list::StormKind::Low)
                .count() as f64
            })
            .collect();
        println!(
            "  a fresh list (a shard's first step): {:.1} ms",
            started.elapsed().as_secs_f64() * 1_000.0 / counts.len() as f64
        );
        let mean = counts.iter().sum::<f64>() / counts.len() as f64;
        let var = counts.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / counts.len() as f64;
        println!(
            "  λ {lambda_deg:.0}°: lows alive over 100 instants a week apart: mean {mean:.2}, variance {var:.2}, max {:.0}",
            counts.iter().cloned().fold(0.0, f64::max)
        );
        println!(
            "census panel {panel} (λ {lambda_deg:.0}°): {} storms alive ({} lows), {} tracked",
            last.len(),
            last.iter()
                .filter(|s| s.kind == vd_weather_shard::list::StormKind::Low)
                .count(),
            tracks.len()
        );
    }
    img.save(path).expect("the census picture writes");
    println!("the census picture: {path}");
}
