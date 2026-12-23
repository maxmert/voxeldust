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
//! ★ AND STAGE 2's OPTIONS (ruling B422; `docs/investigation/2026-12-19/synoptic_layer_sources.md` §5): what each published
//! chain for the rain-made layers' ascent gives on this body — the raining air's speed, its layer's top, the raining share that
//! the cell's own rain leaves, where a chain has NO ANSWER, the rain-out length and the water it keeps ([`ascent_options`]).
//! `VD_ASCENT_MAP=<file.ppm>` writes the raining share as a map (a latitude–longitude picture, the year's mean of the first
//! option's cells; the cells without an answer red). A bench reading for the owner's ruling: nothing drawn reads it.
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
    ascent_options(
        &air,
        &grid,
        &state,
        &free,
        &rows.iter().map(|r| (r.1, r.2 && !r.3)).collect::<Vec<_>>(),
        [
            omega.to_f64(),
            radius.to_f64(),
            synoptic.to_f64(),
            edge.to_f64(),
        ],
        threads,
    );
}

/// The Eady model's greatest growth (Lindzen & Farrell 1980, second-hand through Biddiscombe et al. 2026, eq. 1), a theory's number.
const EADY: f64 = 0.31;
/// ★ NAMED EARTH FITS of the rain-out length (the note §2.2, MARKED): the raindrops' collecting diameter `0.895·R^0.21` mm at a rain
/// of `R` mm/h (Marshall & Palmer 1948, second-hand), and the collection efficiency of cloud droplets by raindrops.
const DROPS_MM: f64 = 0.895;
const DROPS_POWER: f64 = 0.21;
const COLLECTION: f64 = 0.8;
/// The levels a column is read at, m.
const LEVEL_M: f64 = 100.0;

/// One raining cell-season under the options: `None` in [`Raining::layer`] where the lifted air finds no level of neutral
/// buoyancy over its base.
#[derive(Clone, Copy, Default)]
struct Raining {
    area: f64,
    /// The season's rain, kg/m²/s, and the lifted air's distance from the cell, m.
    rain: f64,
    /// Whether the lifted air has a layer at all, its base and top over the sea's level, m.
    layer: bool,
    base_m: f64,
    top_m: f64,
    /// The Eady rate, 1/s; the ascent by option 1 and by option 2, m/s; the raining share each leaves, and the moist bound `a_u`.
    eady: f64,
    w: [f64; 2],
    share: [f64; 2],
    bound: f64,
    /// The rain-out length (m), the water's plateau (kg/m³), the raining layer's water path (kg/m²) and its optical depth.
    length_m: f64,
    plateau: f64,
    path: f64,
    tau: f64,
}

/// ★ STAGE 2's OPTIONS ON THIS BODY ([`Raining`]): each raining cell-season (the convective law's cover over [`CLOUDY`]) outside the
/// cells' edge or without thermals of its own, its layer lifted from the warmest surface air (by its moist static energy) within one
/// deformation radius (the note §3, a STATED choice), the free troposphere's profile over the cell for its neutral level and its
/// stability, the sea-level air's gradient over the same radius. Every number in plain floats: a reading, never a law's own bytes.
fn ascent_options(
    air: &BodyAir,
    grid: &ClimateGrid,
    state: &vd_terrain::seasons::chain::SeasonState,
    free: &[vd_terrain::seasons::cloud_heights::FreeAir],
    marks: &[(bool, bool)],
    [omega, radius, synoptic, edge]: [f64; 4],
    threads: usize,
) {
    let (g, r_d, c_p) = (air.g.to_f64(), air.r_d.to_f64(), air.c_p.to_f64());
    let p_sea = air.p_sea_pa.to_f64();
    let lapse = air.lapse_k_m.to_f64();
    let l = vd_terrain::seasons::balance::LATENT_J_KG;
    let r_v = vd_terrain::seasons::vapour::R_VAPOUR;
    let eps = r_d / r_v;
    let rho_w = 1_000.0;
    let kappa = r_d / c_p;
    let n = grid.len();
    let seasons = state.last_season_air.len();
    let saturated = |t: f64, p: f64| {
        let e = vd_terrain::climate::saturation_vapour_pa(Gf::from_f64(t))
            .to_f64()
            .min(0.5 * p);
        eps * e / (p - (1.0 - eps) * e)
    };
    let moist_lapse = |t: f64, p: f64| {
        let q = saturated(t, p);
        g / c_p * (1.0 + l * q / (r_d * t)) / (1.0 + l * l * q / (c_p * r_v * t * t))
    };
    let sin_lat: Vec<f64> = grid.sin_lat.iter().map(|s| s.to_f64()).collect();
    let cos_lat: Vec<f64> = grid.cos_lat.iter().map(|s| s.to_f64()).collect();
    let step = std::f64::consts::PI / grid.rows as f64;
    // The columns' and rows' reach of one deformation radius.
    let reach_rows = (synoptic / (radius * step)).ceil() as i64;
    // Each season's surface air per cell: its sea-level temperature, its own temperature, pressure, vapour, moist static energy and
    // condensation level over the sea's level.
    let surface: Vec<Vec<[f64; 6]>> = state
        .last_season_air
        .iter()
        .map(|season| {
            (0..n)
                .map(|c| {
                    let t0 = season.t_k[c].to_f64();
                    let z = state.last_height_m[c].to_f64();
                    let t = (t0 - lapse * z).max(1.0);
                    let p = p_sea * (-(g * z) / (r_d * 0.5 * (t0 + t))).exp();
                    let rh = state.last_rh[c].to_f64().clamp(1.0e-3, 1.0);
                    let q = rh * saturated(t, p);
                    let lcl = vd_terrain::seasons::condensation::condensation_level_m(
                        Gf::from_f64(p),
                        Gf::from_f64(t),
                        Gf::from_f64(rh),
                        air.g,
                    )
                    .to_f64();
                    [t0, t, p, q, c_p * t + g * z + l * q, z + lcl]
                })
                .collect()
        })
        .collect();
    // Each season's and row's free column by level: temperature, pressure, potential temperature.
    let levels = (30_000.0 / LEVEL_M) as usize;
    let columns: Vec<Vec<Vec<[f64; 3]>>> = free
        .iter()
        .map(|f| {
            (0..grid.rows)
                .map(|r| {
                    let mut p = p_sea;
                    let mut out: Vec<[f64; 3]> = Vec::with_capacity(levels);
                    for k in 0..levels {
                        let theta = f.theta(air, r, Gf::from_f64(k as f64 * LEVEL_M)).to_f64();
                        if k > 0 {
                            let t = theta * (p / p_sea).powf(kappa);
                            p *= (-(g * LEVEL_M) / (r_d * t)).exp();
                        }
                        out.push([theta * (p / p_sea).powf(kappa), p, theta]);
                    }
                    out
                })
                .collect()
        })
        .collect();
    let one = |s: usize, c: usize| -> Raining {
        let r = grid.row(c);
        let col = c % grid.cols;
        let season = &state.last_season_air[s];
        let here = surface[s][c];
        let mut out = Raining {
            area: grid.area[r].to_f64(),
            rain: season.rain[c].to_f64(),
            ..Raining::default()
        };
        // The cells within one deformation radius: the warmest surface air (the moist static energy), and the sea-level air's
        // gradient (the area's mean of the central differences, east and north).
        let mut best = here;
        let (mut ge, mut gn, mut sum) = (0.0, 0.0, 0.0);
        for dr in -reach_rows..=reach_rows {
            let q = r as i64 + dr;
            if q < 0 || q >= grid.rows as i64 {
                continue;
            }
            let q = q as usize;
            let reach_cols =
                ((synoptic / (radius * step * cos_lat[q])).ceil() as i64).min(grid.cols as i64 / 2);
            for dc in -reach_cols..=reach_cols {
                let k = (col as i64 + dc).rem_euclid(grid.cols as i64) as usize;
                let cos_d =
                    sin_lat[r] * sin_lat[q] + cos_lat[r] * cos_lat[q] * (dc as f64 * step).cos();
                if cos_d.clamp(-1.0, 1.0).acos() * radius > synoptic {
                    continue;
                }
                let m = q * grid.cols + k;
                if surface[s][m][4] > best[4] {
                    best = surface[s][m];
                }
                let east = q * grid.cols + (k + 1) % grid.cols;
                let west = q * grid.cols + (k + grid.cols - 1) % grid.cols;
                let a = grid.area[q].to_f64();
                ge += a * (surface[s][east][0] - surface[s][west][0])
                    / (2.0 * radius * step * cos_lat[q]);
                if q > 0 && q + 1 < grid.rows {
                    gn += a * (surface[s][m + grid.cols][0] - surface[s][m - grid.cols][0])
                        / (2.0 * radius * step);
                }
                sum += a;
            }
        }
        let gradient = (ge * ge + gn * gn).sqrt() / sum.max(1.0);
        let column = &columns[s][r];
        // The lifted air: its condensation level (never under this cell's ground), then its moist adiabat level by level to the
        // highest level it is no colder than the free troposphere at, under the tropopause's pressure.
        let ground = state.last_height_m[c].to_f64();
        let base = best[5].max(ground);
        let first = (base / LEVEL_M).ceil() as usize;
        let mut top = None;
        let mut t = best[1];
        for (k, level) in column.iter().enumerate().skip(first) {
            let [t_free, p, _] = *level;
            if p < vd_terrain::seasons::wind::TROPOPAUSE_PA {
                break;
            }
            let z = k as f64 * LEVEL_M;
            for _ in 0..4 {
                let qs = saturated(t, p);
                let f = c_p * t + g * z + l * qs - best[4];
                t = (t - f / (c_p + l * l * qs / (r_v * t * t))).max(50.0);
            }
            if t >= t_free {
                top = Some((k, t));
            }
        }
        let Some((k_top, t_top)) = top.filter(|(k, _)| *k > first + 2) else {
            return out;
        };
        let (b, u) = (column[first], column[k_top]);
        let depth = (k_top - first) as f64 * LEVEL_M;
        out.layer = true;
        out.base_m = first as f64 * LEVEL_M;
        out.top_m = k_top as f64 * LEVEL_M;
        let mean_theta = 0.5 * (b[2] + u[2]);
        let n2 = (g / mean_theta * (u[2] - b[2]) / depth).max(1.0e-8);
        let stability = n2.sqrt();
        let mean_t = 0.5 * (b[0] + u[0]);
        out.eady = EADY * g * gradient / (mean_t * stability);
        let rho = (b[1] - u[1]) / (g * depth);
        // The moist over the dry stability of the free column, by mass (O'Gorman 2011's r, in height).
        let (mut r_sum, mut m_sum) = (0.0, 0.0);
        for k in first..k_top {
            let [tk, pk, _] = column[k];
            let gamma = (column[k][0] - column[k + 1][0]) / LEVEL_M;
            let dry = g / c_p;
            let m = pk / tk;
            r_sum +=
                m * (1.0 - (dry - moist_lapse(tk, pk)) / (dry - gamma).max(1.0e-6)).clamp(0.0, 1.0);
            m_sum += m;
        }
        let ratio = (r_sum / m_sum.max(1.0e-9)).max(1.0e-4);
        out.bound = ratio.sqrt() / (1.0 + ratio.sqrt());
        let f = 2.0 * omega * sin_lat[r].abs();
        let shear_speed = depth * g * gradient / (f.max(1.0e-9) * mean_t);
        out.w = [
            out.eady * depth,
            // U_T²/(N·L_d)·r^(−½) with L_d = N·D/f.
            shear_speed * shear_speed * f / (n2 * depth) / ratio.sqrt(),
        ];
        let dq = (best[3] - saturated(t_top, u[1])).max(1.0e-9);
        out.share = out.w.map(|w| out.rain / (rho * w.max(1.0e-9) * dq));
        // The rain-out length and the water kept, at option 1's local rain.
        let local_mm_h = out.rain / out.share[0].max(1.0e-9) * 3_600.0;
        let rho_b = b[1] / (r_d * b[0]);
        out.length_m = 2.0 * rho_w * DROPS_MM * 1.0e-3 * local_mm_h.powf(DROPS_POWER)
            / (3.0 * COLLECTION * rho_b * dq);
        let beta = rho_b * c_p / l * (g / c_p - moist_lapse(b[0], b[1]));
        out.plateau = beta * out.length_m;
        out.path = out.plateau * (depth - out.length_m * (1.0 - (-depth / out.length_m).exp()));
        let sea = state.last_sea_share[c].to_f64();
        let drops = sea
            * vd_terrain::seasons::cloud_heights::DROPLETS_SEA_M3
            * vd_terrain::seasons::cloud_heights::DROPLETS_K_SEA
            + (1.0 - sea)
                * vd_terrain::seasons::cloud_heights::DROPLETS_LAND_M3
                * vd_terrain::seasons::cloud_heights::DROPLETS_K_LAND;
        let r_e = (3.0 * out.plateau / (4.0 * std::f64::consts::PI * rho_w * drops)).cbrt();
        out.tau = 1.5 * out.path / (rho_w * r_e.max(1.0e-7));
        out
    };
    let picked: Vec<(usize, usize)> = (0..seasons * n)
        .filter(|i| marks[*i].0)
        .map(|i| (i / n, i % n))
        .collect();
    let mut found: Vec<Raining> = vec![Raining::default(); picked.len()];
    let share = picked.len().div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (out, names) in found.chunks_mut(share).zip(picked.chunks(share)) {
            let one = &one;
            scope.spawn(move || {
                for (o, (s, c)) in out.iter_mut().zip(names) {
                    *o = one(*s, *c);
                }
            });
        }
    });
    let outside = |c: usize| sin_lat[c / grid.cols].abs() > edge.sin();
    let planet: f64 = (0..n).map(|c| grid.area[grid.row(c)].to_f64()).sum::<f64>() * seasons as f64;
    println!(
        "STAGE 2's OPTIONS (B422; the deformation radius {:.0} km):",
        synoptic / 1_000.0
    );
    for (name, pick) in [
        (
            "the cells without thermals of their own",
            Box::new(|i: usize| marks[i].1) as Box<dyn Fn(usize) -> bool>,
        ),
        (
            "every raining cell poleward of the cells' edge",
            Box::new(|i: usize| outside(i % n)),
        ),
        ("every raining cell", Box::new(|_| true)),
    ] {
        let set: Vec<&Raining> = picked
            .iter()
            .zip(&found)
            .filter(|((s, c), _)| pick(s * n + c))
            .map(|(_, r)| r)
            .collect();
        let all: f64 = set.iter().map(|r| r.area).sum();
        let of = |f: &dyn Fn(&Raining) -> bool| {
            100.0 * set.iter().filter(|r| f(r)).map(|r| r.area).sum::<f64>() / all.max(1.0)
        };
        let quartiles = |f: &dyn Fn(&Raining) -> f64| -> String {
            let mut v: Vec<(f64, f64)> = set
                .iter()
                .filter(|r| r.layer)
                .map(|r| (f(r), r.area))
                .collect();
            v.sort_by(|a, b| a.0.total_cmp(&b.0));
            let total: f64 = v.iter().map(|x| x.1).sum();
            [0.25, 0.5, 0.75]
                .map(|p| {
                    let mut acc = 0.0;
                    v.iter()
                        .find(|x| {
                            acc += x.1;
                            acc >= p * total
                        })
                        .map_or(f64::NAN, |x| x.0)
                })
                .map(|x| format!("{x:.3}"))
                .join(" / ")
        };
        println!(
            "  {name}: {:.1} % of the planet's cell-seasons",
            100.0 * all / planet
        );
        println!(
            "    a layer {:.1} %; the first option's share under its bound {:.1} %, under one {:.1} %; the second's {:.1} %, {:.1} %",
            of(&|r| r.layer),
            of(&|r| r.layer && r.share[0] <= r.bound),
            of(&|r| r.layer && r.share[0] <= 1.0),
            of(&|r| r.layer && r.share[1] <= r.bound),
            of(&|r| r.layer && r.share[1] <= 1.0)
        );
        println!("    rain mm/day {}", quartiles(&|r| r.rain * 86_400.0));
        println!(
            "    base m {}; top m {}",
            quartiles(&|r| r.base_m),
            quartiles(&|r| r.top_m)
        );
        println!(
            "    one Eady time, days {}",
            quartiles(&|r| 1.0 / (r.eady.max(1.0e-12) * 86_400.0))
        );
        println!(
            "    ascent cm/s: option 1 {}; option 2 {}",
            quartiles(&|r| 100.0 * r.w[0]),
            quartiles(&|r| 100.0 * r.w[1])
        );
        println!(
            "    raining share: option 1 {}; option 2 {}; the bound {}",
            quartiles(&|r| r.share[0]),
            quartiles(&|r| r.share[1]),
            quartiles(&|r| r.bound)
        );
        println!(
            "    rain-out length m {}; water's plateau g/m³ {}",
            quartiles(&|r| r.length_m),
            quartiles(&|r| 1_000.0 * r.plateau)
        );
        println!(
            "    water path g/m² {}; optical depth {}",
            quartiles(&|r| 1_000.0 * r.path),
            quartiles(&|r| r.tau)
        );
    }
    // ★ The map: the year's mean of the first option's raining share over the cells it answers (blue to white, nought to a third), red
    // where the year's rain falls without an answer (the share past its bound, or no layer) in most of its seasons.
    if let Some(path) = std::env::var_os("VD_ASCENT_MAP") {
        let mut sum = vec![(0.0f64, 0u32, 0u32); n];
        for ((_, c), r) in picked.iter().zip(&found) {
            let cell = &mut sum[*c];
            if r.layer && r.share[0] <= r.bound {
                cell.0 += r.share[0];
                cell.1 += 1;
            } else {
                cell.2 += 1;
            }
        }
        let mut bytes = format!("P6 {} {} 255\n", grid.cols, grid.rows).into_bytes();
        for r in (0..grid.rows).rev() {
            for k in 0..grid.cols {
                let c = r * grid.cols + k;
                let (total, yes, no) = sum[c];
                let sea = state.last_sea_share[c].to_f64();
                let ground = [70.0 - 40.0 * sea, 70.0 - 10.0 * sea, 60.0 + 40.0 * sea];
                let colour = if no > yes {
                    [200.0, 60.0, 50.0]
                } else if yes > 0 {
                    let x = (total / f64::from(yes) * 3.0).clamp(0.0, 1.0);
                    ground.map(|g| g + (255.0 - g) * (0.25 + 0.75 * x))
                } else {
                    ground
                };
                bytes.extend(colour.map(|v| v.clamp(0.0, 255.0) as u8));
            }
        }
        std::fs::write(&path, bytes).expect("the map is written");
        println!("the map: {}", path.to_string_lossy());
    }
}
