//! ★ THE LAYER CLOUDS' CENSUS (ruling B421, 2026-12-21): which climate cell-seasons of the home planet's stored world rain
//! (the convective law's cover over a twentieth) while the clouds' own entraining parcels keep under a hundredth of their
//! adiabatic water — the cells with no thermals to stand a cumulus — and what they are: their surface's buoyancy flux (a
//! stable surface, the warm air over a colder ground or sea: Wood 2012's warm-advection stratus), the climate's surface
//! divergence (rising air for the condensation balance, Fulks 1935 / O'Gorman & Schneider 2009; sinking air for a layer driven
//! by its own top's cooling, Lilly 1968), their surface and latitude. For the rising ones, the CONDENSATION BALANCE'S CAPACITY:
//! the season's rain over the most the mean ascent through the mixed layer can condense, `P/(M·q)` with `M = −ρ·D·z_LCL` (all
//! its vapour rained out, ε one) — under one, a finite top; over one, the mean ascent cannot make the rain.
//!
//! Read only: the stored ground's rows from the home planet's store, the seasons' chain run once on them as the planet's shard
//! runs it (`vd_terrain::sea_wind::stored_chain`), each cell's inputs as `cloud_heights::columns` builds them (the census's
//! copy, marked), the law itself (`cloud_heights::cloud_column`) for the clouds' fraction. Every share by area.
//!
//! `VD_REALM_STORE=<the home planet's store file, the cluster down> cargo run --release -p vd-bins --example layer_census [THREADS]`

use vd_core::pose::RealmId;
use vd_terrain::gf::Gf;
use vd_terrain::seasons::cloud_heights::{BodyAir, CellAir, cloud_column, divergence, noon_factor};
use vd_terrain::seasons::grid::ClimateGrid;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// A cell-season holds cloud where the convective law's cover passes this (the clouds' census's floor).
const CLOUDY: f64 = 0.05;
/// The parcels keep "no water" under this share of the adiabatic.
const DRY_PARCEL: f64 = 0.01;
/// The census's copy of `climate::MU_Q8_KG_MOL` (crate-private): the molar mass word's unit, kg/mol.
const MU_Q8_KG_MOL: f64 = 1.0e-3 / 256.0;

fn main() {
    let threads: usize = std::env::args().nth(1).map_or(10, |t| t.parse().expect("threads"));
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
    let clock = std::time::Instant::now();
    let state = vd_terrain::sea_wind::stored_chain(&body, &lattice, &words, &artifact, threads).expect("the world blows");
    println!("the chain on the stored ground: {:.0} s", clock.elapsed().as_secs_f64());

    // ★ The census's copy of `cloud_heights::columns`' inputs (the body's air, each season's divergence and noon).
    let g = Gf::from_i64(i64::from(body.facts().gravity_mm_s2)) / Gf::from_i64(1_000);
    let mu = Gf::from_i64(i64::from(words.mu_q8.unwrap_or(0))) * Gf::from_f64(MU_Q8_KG_MOL);
    let r_d = Gf::from_f64(vd_terrain::climate::GAS_CONSTANT_J_MOL_K) / mu.greater(Gf::from_f64(1.0e-9));
    let c_p = Gf::from_f64(3.5) * r_d;
    let p_sea = vd_terrain::seasons::balance::balance_words(&body, &words).p_surf_pa;
    let grid = ClimateGrid::new(Gf::from_f64(body.ladder().radius_m()), vd_terrain::seasons::chain::CLIMATE_ROWS);
    let n = grid.len();
    let (mut sum, mut total) = (Gf::ZERO, Gf::ZERO);
    for air in &state.last_season_air {
        for (c, a) in air.available_w_m2.iter().enumerate() {
            sum += *a * grid.area[grid.row(c)];
            total += grid.area[grid.row(c)];
        }
    }
    let mean = sum / total.greater(Gf::ONE);
    let air = BodyAir {
        g,
        r_d,
        c_p,
        lapse_k_m: vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8),
        p_sea_pa: p_sea,
        cooling_k_s: mean * g / (c_p * p_sea.greater(Gf::ONE)),
        tau_ir: Gf::from_i64(i64::from(words.tau_ir_q12.unwrap_or(0))) / Gf::from_i64(4_096),
        bands: vd_terrain::seasons::cloud_heights::star_band_shares(vd_terrain::seasons::cloud_heights::star_class_teff(
            words.flags,
        )),
    };
    let divergences: Vec<Vec<Gf>> = state
        .last_season_winds
        .iter()
        .map(|w| {
            let east: Vec<Gf> = w.cell_east.iter().zip(&w.dep_east).map(|(a, b)| *a + *b).collect();
            let north: Vec<Gf> = w.cell_north.iter().zip(&w.dep_north).map(|(a, b)| *a + *b).collect();
            divergence(&grid, &east, &north)
        })
        .collect();
    let seasons = state.last_season_air.len();
    let cos_tilt = Gf::from_i64(i64::from(words.obliquity_cos_q1024.unwrap_or(1_024))) / Gf::from_i64(1_024);
    let sin_tilt = (Gf::ONE - cos_tilt * cos_tilt).greater(Gf::ZERO).sqrt();
    let circle = vd_terrain::seasons::sun::year_circle(vd_terrain::seasons::chain::SEASONS_SHIFT + 1);
    // The census's copy of `columns`' sun: each season and row's noon, daily-mean sunlight at the top and weighted cosine.
    let ecc = Gf::from_i64(i64::from(words.ecc_q16)) / Gf::from_i64(65_536);
    let s_mean = Gf::from_f64(vd_terrain::climate::SOLAR_CONSTANT_W_M2) * Gf::from_i64(i64::from(words.insolation_q12))
        / Gf::from_i64(4_096)
        / (Gf::ONE - ecc * ecc).sqrt();
    let suns: Vec<Vec<(Gf, Gf, Gf)>> = (0..seasons)
        .map(|s| {
            let sin_dec = sin_tilt * circle[(2 * s + 1) % circle.len()].1;
            let cos_dec = (Gf::ONE - sin_dec * sin_dec).greater(Gf::ZERO).sqrt();
            (0..grid.rows)
                .map(|r| {
                    let (sl, cl) = (grid.sin_lat[r], grid.cos_lat[r]);
                    (
                        noon_factor(sl, cl, sin_dec, cos_dec),
                        vd_terrain::seasons::sun::daily_mean_w_m2(s_mean, sl, cl, sin_dec, cos_dec),
                        vd_terrain::seasons::layer::sunlit_cosine(sl, cl, sin_dec, cos_dec),
                    )
                })
                .collect()
        })
        .collect();
    // ★ The free troposphere (rulings B423, B424): the cells' edge, joined over one deformation radius.
    let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI) / Gf::from_i64(i64::from(words.day_s.unwrap_or(0).max(1)));
    let radius = Gf::from_f64(body.ladder().radius_m());
    let edge = vd_terrain::seasons::wind::cells_edge_rad(omega, radius);
    let synoptic = vd_terrain::seasons::wind::synoptic_radius_of(
        &vd_terrain::seasons::balance::balance_words(&body, &words),
        omega,
        radius,
    )
    .unwrap_or(Gf::ZERO);
    let free = vd_terrain::seasons::cloud_heights::free_airs(&air, &grid, &state, edge, synoptic / radius);
    println!(
        "the cells' edge {:.1}°, the join {:.0} km; the convecting air by season (T K, z_LCL m): {}",
        edge.to_f64().to_degrees(),
        synoptic.to_f64() / 1_000.0,
        free.iter().map(|f| format!("{:.1}/{:.0}", f.t_c.to_f64(), f.z_lcl.to_f64())).collect::<Vec<_>>().join(" ")
    );
    // For scale: the convecting air from the inner 20° alone, and each season's warmest and coldest rows (the circle's mean).
    let inner = vd_terrain::seasons::cloud_heights::free_airs(&air, &grid, &state, Gf::from_f64(20f64.to_radians()), Gf::ZERO);
    for (s, (f, i)) in free.iter().zip(&inner).enumerate() {
        let rows: Vec<f64> = f.zonal_t.iter().map(|t| t.to_f64()).collect();
        let (lo, hi) = rows.iter().fold((f64::MAX, f64::MIN), |(a, b), &t| (a.min(t), b.max(t)));
        let rain: f64 = state.last_season_air[s].rain.iter().map(|r| r.to_f64()).sum::<f64>() / rows.len().max(1) as f64;
        println!(
            "  season {s}: convecting air over the band {:.1} K, over the inner 20° {:.1} K; the rows' air {lo:.1}–{hi:.1} K (rain {:.2e})",
            f.t_c.to_f64(),
            i.t_c.to_f64(),
            rain
        );
    }
    let l = vd_terrain::seasons::balance::LATENT_J_KG;
    let r_v = vd_terrain::seasons::vapour::R_VAPOUR;
    let eps = r_d.to_f64() / r_v;

    // Each cell-season: (area, cloudy?, dry parcel?, capped?, flux, divergence, sea, |lat|°, capacity ratio).
    let rows: Vec<(f64, bool, bool, bool, f64, f64, f64, f64, f64, f64, f64, f64)> = (0..seasons * n)
        .map(|i| {
            let (s, c) = (i / n, i % n);
            let season = &state.last_season_air[s];
            let cell = CellAir {
                t_sea_k: season.t_k[c],
                ground_m: state.last_height_m[c],
                rh: state.last_rh[c],
                available_w_m2: season.available_w_m2[c],
                evaporation: season.evaporation[c],
                saturation: state.last_season_saturation[s][c],
                divergence: divergences[s][c],
                sea: state.last_sea_share[c],
                cover: vd_terrain::seasons::cover::convective_cover(season.rain[c]),
                sunlit_w_m2: season.sunlit_w_m2[c],
                noon: suns[s][grid.row(c)].0,
                toa_w_m2: suns[s][grid.row(c)].1,
                mu_w: suns[s][grid.row(c)].2,
                free: free[s].column(grid.row(c)),
            };
            let column = cloud_column(&air, &cell);
            // ★ The census's copy of `cloud_column`'s surface air and buoyancy flux.
            let t = cell.t_sea_k - air.lapse_k_m * cell.ground_m;
            let p = air.p_sea_pa * (-(g * cell.ground_m) / (r_d * Gf::HALF * (cell.t_sea_k + t))).exp();
            let rh = cell.rh.clamp(Gf::from_f64(1.0e-3), Gf::ONE);
            // (The vapour's saturation by the climate's public form — `cloud_column` reads Romps 2017's, crate-private; the
            // two differ by a few per cent, which moves only the air's density and the capacity's ratio here.)
            let e = rh * vd_terrain::climate::saturation_vapour_pa(t);
            let q = Gf::from_f64(eps) * e / (p - Gf::from_f64(1.0 - eps) * e);
            let rho = p / (r_d * t * (Gf::ONE + Gf::from_f64(0.61) * q));
            let surplus = cell.sunlit_w_m2 * (cell.noon - Gf::ONE).greater(Gf::ZERO) * (Gf::ONE - cell.sea);
            let lg = Gf::from_f64(l);
            let fraction = if cell.available_w_m2 > Gf::ZERO {
                (lg * cell.evaporation / cell.available_w_m2).clamp(Gf::ZERO, Gf::ONE)
            } else {
                Gf::ZERO
            };
            let evaporation = cell.evaporation + fraction * surplus / lg;
            let sensible = cell.available_w_m2 - lg * cell.evaporation + (Gf::ONE - fraction) * surplus;
            let flux = sensible / (rho * c_p) + Gf::from_f64(0.61) * t * evaporation / rho;
            let z_lcl = vd_terrain::seasons::condensation::condensation_level_m(p, t, rh, g);
            // The law's own regime: a capped deck holds no tops' spread and its whole adiabatic water.
            let capped = (column.top_spread_m == Gf::ZERO) & (column.adiabatic == Gf::ONE) & (column.depth_m > Gf::ZERO);
            let _ = z_lcl;
            // The condensation balance's capacity where the air rises: M = −ρ·D·z_LCL (the mixed layer's convergence
            // lifting at its top), all its vapour condensed.
            let m = -(rho * cell.divergence * z_lcl.greater(Gf::ONE)).to_f64();
            let capacity = if m > 0.0 { season.rain[c].to_f64() / (m * q.to_f64()) } else { f64::INFINITY };
            let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees().abs();
            // The inversion at 1 km over the cell's ground: the free troposphere's θ against the surface air's.
            let kappa = r_d / c_p;
            let theta_ml = t * (air.p_sea_pa / p).powf(kappa);
            let inversion = (free[s].theta(&air, grid.row(c), cell.ground_m + Gf::from_f64(1_000.0)) - theta_ml).to_f64();
            (
                grid.area[grid.row(c)].to_f64(),
                cell.cover.to_f64() > CLOUDY,
                column.adiabatic.to_f64() < DRY_PARCEL,
                capped,
                flux.to_f64(),
                cell.divergence.to_f64(),
                cell.sea.to_f64(),
                lat,
                capacity,
                cell.cover.to_f64(),
                column.depth_m.to_f64(),
                inversion,
            )
        })
        .collect();
    let cloudy: f64 = rows.iter().filter(|r| r.1).map(|r| r.0).sum();
    let dry: Vec<_> = rows.iter().filter(|r| r.1 && r.2 && !r.3).collect();
    let dry_area: f64 = dry.iter().map(|r| r.0).sum();
    let share = |f: &dyn Fn(&&(f64, bool, bool, bool, f64, f64, f64, f64, f64, f64, f64, f64)) -> bool| -> f64 {
        dry.iter().filter(|r| f(r)).map(|r| r.0).sum::<f64>() / dry_area.max(1.0e-30)
    };
    let capped_area: f64 = rows.iter().filter(|r| r.1 && r.3).map(|r| r.0).sum();
    println!(
        "cloudy cell-seasons (cover > {CLOUDY}): capped {:.1} %, parcels keeping under {DRY_PARCEL} of their water (lifted) {:.1} %",
        100.0 * capped_area / cloudy,
        100.0 * dry_area / cloudy
    );
    println!("  of those dry-parcel ones (by area):");
    println!("    surface buoyancy flux ≤ 0 (a stable surface) {:.1} %", 100.0 * share(&|r| r.4 <= 0.0));
    println!("    flux > 0 but tiny (under 1 mK·m/s) {:.1} %", 100.0 * share(&|r| r.4 > 0.0 && r.4 < 1.0e-3));
    println!("    rising air (divergence < 0) {:.1} %, sinking {:.1} %", 100.0 * share(&|r| r.5 < 0.0), 100.0 * share(&|r| r.5 >= 0.0));
    println!("    sea (share over a half) {:.1} %", 100.0 * share(&|r| r.6 > 0.5));
    for (a, b) in [(0.0, 23.5), (23.5, 50.0), (50.0, 70.0), (70.0, 90.1)] {
        println!("    latitude {a:.0}–{b:.0}° {:.1} %", 100.0 * share(&|r| r.7 >= a && r.7 < b));
    }
    println!(
        "    stable surface AND sinking {:.1} %; stable AND rising {:.1} %",
        100.0 * share(&|r| r.4 <= 0.0 && r.5 >= 0.0),
        100.0 * share(&|r| r.4 <= 0.0 && r.5 < 0.0)
    );
    for (a, b) in [(0.0, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.01)] {
        println!(
            "    cover {a:.1}–{b:.1}: {:.1} % (of them a positive flux over 1 mK·m/s {:.1} %)",
            100.0 * share(&|r| r.9 >= a && r.9 < b),
            100.0 * share(&|r| r.9 >= a && r.9 < b && r.4 >= 1.0e-3)
        );
    }
    // The lifted cells with thermals that keep water, for scale: their cover's quartiles.
    let wet: Vec<_> = rows.iter().filter(|r| r.1 && !r.2 && !r.3).collect();
    let wet_area: f64 = wet.iter().map(|r| r.0).sum();
    println!(
        "  lifted cells keeping water: {:.1} % of the cloudy; of them cover over 0.7 {:.1} %",
        100.0 * wet_area / cloudy,
        100.0 * wet.iter().filter(|r| r.9 >= 0.7).map(|r| r.0).sum::<f64>() / wet_area.max(1.0e-30)
    );
    // The clouds' depth (the record's: the capped layer's z_i − z_LCL, the lifted parcel's top over its base), by area.
    let depths = |pick: &dyn Fn(&(f64, bool, bool, bool, f64, f64, f64, f64, f64, f64, f64, f64)) -> bool| -> [f64; 3] {
        let mut v: Vec<(f64, f64)> = rows.iter().filter(|r| r.1 && pick(r)).map(|r| (r.10, r.0)).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let all: f64 = v.iter().map(|x| x.1).sum();
        [0.25, 0.5, 0.75].map(|p| {
            let mut acc = 0.0;
            for x in &v {
                acc += x.1;
                if acc >= p * all {
                    return x.0;
                }
            }
            f64::NAN
        })
    };
    let [c25, c50, c75] = depths(&|r| r.3);
    let [l25, l50, l75] = depths(&|r| !r.3 && !r.2);
    println!("  the clouds' depth, m: capped {c25:.0} / {c50:.0} / {c75:.0}; lifted keeping water {l25:.0} / {l50:.0} / {l75:.0} (quartiles)");
    let jumps = |pick: &dyn Fn(&(f64, bool, bool, bool, f64, f64, f64, f64, f64, f64, f64, f64)) -> bool| -> [f64; 3] {
        let mut v: Vec<(f64, f64)> = rows.iter().filter(|r| r.1 && pick(r)).map(|r| (r.11, r.0)).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let all: f64 = v.iter().map(|x| x.1).sum();
        [0.25, 0.5, 0.75].map(|p| {
            let mut acc = 0.0;
            for x in &v {
                acc += x.1;
                if acc >= p * all {
                    return x.0;
                }
            }
            f64::NAN
        })
    };
    let own = (air.g / air.c_p - air.lapse_k_m).to_f64() * 1_000.0;
    let [a1, a2, a3] = jumps(&|r| r.3);
    let [b1, b2, b3] = jumps(&|r| r.2 && !r.3 && r.4 <= 0.0 && r.5 >= 0.0);
    let [c1, c2, c3] = jumps(&|r| r.5 >= 0.0);
    println!("  the inversion at 1 km, K (quartiles; the cell's own air at the lapse {own:.1}): capped {a1:.1} / {a2:.1} / {a3:.1}; the stable sinking dry ones {b1:.1} / {b2:.1} / {b3:.1}; all sinking cloudy {c1:.1} / {c2:.1} / {c3:.1}");
    let mut caps: Vec<(f64, f64)> = dry.iter().filter(|r| r.5 < 0.0).map(|r| (r.8, r.0)).collect();
    caps.sort_by(|a, b| a.0.total_cmp(&b.0));
    let rising: f64 = caps.iter().map(|c| c.1).sum();
    let quantile = |p: f64| {
        let mut acc = 0.0;
        for c in &caps {
            acc += c.1;
            if acc >= p * rising {
                return c.0;
            }
        }
        f64::NAN
    };
    println!(
        "  the rising ones' condensation balance P/(M·q), M = −ρ·D·z_LCL: median {:.2}, quartiles {:.2} / {:.2}; a finite top (under one) {:.1} %",
        quantile(0.5),
        quantile(0.25),
        quantile(0.75),
        100.0 * caps.iter().filter(|c| c.0 < 1.0).map(|c| c.1).sum::<f64>() / rising.max(1.0e-30)
    );
}
