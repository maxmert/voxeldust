//! ★ THE SEASONS' CLIMATE BENCH (ruling B99 step 1, generator 27; the design
//! `docs/investigation/2026-10-15/rain_seasons_design.md` §5). Read only: no world change, nothing the game reads.
//!
//! **THE MODES.**
//! - `earth-data DIR`: Earth's relief binned onto the home planet's 8 km nodes (`vd_bins::earth`), cached as
//!   `DIR/earth_z.bin` (one little-endian `i32` of whole metres a node), the sea by the solve's own rule; GPCP's measured
//!   rain as the reference maps `DIR/gpcp_{year,jan,jul}.png` (an even longitude–latitude picture, the one rain scale)
//!   and its global and land means.
//! - `earth-s2 DIR [ROWS] [SEASONS]` / `home-s2 DIR FILE.art [ROWS] [SEASONS]`: THE RAIN (S2) — the energy balance, the
//!   winds and the vapour of each season on the climate grid, twice (the second round's land as wet as the first round's
//!   rain makes it); the rain's global and land means, its zonal profile, the land's dry share and named places beside
//!   GPCP (Earth); the maps `DIR/<tag>_rain_{year,jan,jul}.png` on GPCP's own scale.
//! - `export-latlon FILE.art OUT_DIR NLAT NLON`: the home planet's stored world on a latitude–longitude grid for an
//!   OUTSIDE measuring stick (ExoPlaSim, the owner's word 2026-10-15): at NLAT Gaussian latitudes (south to north) and
//!   NLON even longitudes from 0° east, each cell's land share and mean ground height over the sea (m, the sea's cells at
//!   nought), as `OUT_DIR/land_share.npy` and `OUT_DIR/height_m.npy` (NLAT × NLON little-endian f32), the latitudes in
//!   `OUT_DIR/lats.txt`; every node lands in the cell whose centre is nearest in latitude and longitude.
//! - `stack OUT.png A.png B.png …`: pictures stacked top to bottom for a side-by-side look.
//! - `chain-fixed FILE.art [THREADS]`: the seasons' chain from a cold state on a stored world's ground, its spin-up call by
//!   call.
//! - `climate-digest FILE.art [THREADS]`: the planet's shard's own climate call on a stored world, timed, with a digest of
//!   the shipped record's and the season rows' bytes (ruling B159: a speed change prints the same digests).
//! - `art-maps FILE.art OUT_DIR TAG [LAT0 LAT1 LON0 LON1]`: a stored world (optionally only the window between the two
//!   latitudes and the two east longitudes, degrees, at the same picture width: a region at node detail) (the home planet's) as three maps on one even longitude–latitude
//!   picture — `OUT_DIR/TAG_relief.png` (the ground by height, shaded by a light from the north-west, the sea dark),
//!   `OUT_DIR/TAG_rain.png` (the rain rows on the one rain scale), `OUT_DIR/TAG_rivers.png` (the discharge rows, the
//!   larger rivers brighter) — and the land's rain readings.
//! - `chain-winds WORLD OUT_DIR [THREADS]`: THE SEA'S WIND (2026-10-18; the owner: "let's fix the wind first"): the
//!   game's seasons chain from a cold state on `WORLD` — a stored home-planet `FILE.art`, or `earth` for Earth's charter
//!   on Earth's relief (`/tmp/vd-g27/bench/earth_z.bin` from `earth-data`) — each season's surface wind in its two parts
//!   (the cells' law and Gill's departures) as `OUT_DIR/<tag>_winds.f32` (seasons × 4 parts × rows × cols, little-endian
//!   f32: cell east, cell north, departure east, departure north, m/s), each cell's sea share as `OUT_DIR/<tag>_sea.f32`
//!   and the shape in `OUT_DIR/<tag>_meta.txt`; the cells' closure by row as `OUT_DIR/<tag>_rows.f32` (seasons × 7 × rows:
//!   the energy transport W, the gross moist stability J/kg, the moist energy J/kg, the mass flux kg/s, the cells' share,
//!   the eddies' share `D_e/D`, the zonal temperature K; then the seasons' rising branch's sines), for an outside reading against ExoPlaSim's home
//!   run and NCEP's Earth. `WORLD` may also be `aquaplanet` (Earth's words over a sea everywhere, 4 km deep); `earth` reads
//!   `VD_EARTH_DIR/earth_z.bin`. `VD_BENCH_EDDY_LAW=1` (ruling B240, W-A): the eddies' share of the
//!   transport by law and the belts by the eddies' own transport (`share` / `belts`: one part alone); `robust`
//!   (`robust-share` / `robust-belts`): the same by Lapeyre & Held 2003's eq. 11 on the heat engine's work.
//!   `VD_BENCH_BELTS=momentum` (B243): the belts by the eddies' momentum-flux convergence on that law's `D_e`;
//!   `VD_BENCH_LOWER=mixed`: the lower branch as deep as the mixed layer (the row's condensation level).
//! - `chain-cover FILE.art OUT_DIR [THREADS]`: THE CLOUDS' HUMIDITY (C1, ruling B133: measured first): the game's seasons
//!   chain from a cold state on a stored home-planet world, each climate cell's COLUMN SATURATION (the column's water over
//!   its saturated column, `r`), its year's mean and its seasons' spread, over the sea and the land and by latitude; and the
//!   cover Sundqvist, Berge & Kristjánsson 1989 give it, `C = 1 − √((1 − r)/(1 − RH_c))`, read at the RH_c values the
//!   sources give (a reading, never a choice): the maps `OUT_DIR/home_saturation.png`, `OUT_DIR/home_cover_<RHc>.png`.
//!   ★ AND THE BULK LAW (ruling B134): each cell's near-surface humidity from its season's evaporation `E`, wind `U` and
//!   temperature `T` by the bulk aerodynamic law `E = ρ·C_E·U·(q_s − q)` (C_E Large & Pond 1982's neutral 10 m value,
//!   named), the cover on it, the calm cells (where the law asks more than the air can give), the maps
//!   `OUT_DIR/home_bulk_rh.png` and `OUT_DIR/home_bulk_cover.png`.
//! - `earth-s1 DIR [ROWS]`: THE ENERGY BALANCE AND THE RAIN BELT on Earth's charter over Earth's land and sea (S1): the
//!   periodic year of `vd_terrain::seasons::balance` on the climate grid (ROWS latitude bands, 90 by default), its cost,
//!   the zonal temperatures by season, a continental swing, and the energy-flux equator by month beside GPCP's zonal
//!   rain maximum; the maps `DIR/earth_t_{jan,jul}.png`.
//!
//! The data (outside the repo): `VD_EARTH_DIR` (default `~/voxeldust_earth/climate`) holds
//! `etopo2022_60s_i16le.raw`, `gpcp.npy`, `u10.npy`, `v10.npy` (`README.txt` there).
//!
//! `cargo run --release -p vd-bins --example climate_bench -- earth-data /tmp/vd-g27/bench`
//!
//! **Example.** The reference map shows the Amazon at ~2 400 mm a year and the Sahara under 50 mm; the seasons' law on
//! Earth's charter is read beside it, node by node.

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "a bench reads its cells by index beside several arrays; its readings take many fields"
)]

use std::path::{Path, PathBuf};

use vd_bins::earth::{MonthlyGrid, bin_heights, dir_of, lat_lon_of, read_etopo};
use vd_terrain::Gf;
use vd_terrain::home::home_planet;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::seasons::balance::{
    BalanceWords, Surface, balance_words, capacity_j_m2_k, moist_energy, periodic_year,
};
use vd_terrain::seasons::grid::{ClimateGrid, unit};
use vd_terrain::seasons::orography::{NodeGeometry, mountain_rain};
use vd_terrain::seasons::sun::{SunTable, YEAR_SAMPLES_SHIFT};
use vd_terrain::seasons::vapour::{Forcing, RESIDENCE_S, RainLaw, season_water};
use vd_terrain::seasons::wind::{StepFields, Winds, winds};
use vd_terrain::solve::SolveWords;

/// The pictures' width; the height is half of it (an even longitude–latitude map).
const MAP_W: u32 = 1_440;
/// GPCP's days a year (mm/day to mm/yr).
const DAYS: f64 = 365.25;

fn earth_dir() -> PathBuf {
    std::env::var_os("VD_EARTH_DIR").map_or_else(
        || {
            let home = std::env::var_os("HOME").expect("HOME");
            Path::new(&home).join("voxeldust_earth/climate")
        },
        PathBuf::from,
    )
}

/// The rain scale every map shares: a logarithmic ramp from 10 mm/yr (pale sand) through 250 and 1 000 to 4 000 mm/yr
/// (deep blue).
fn rain_colour(mm_yr: f64) -> [u8; 3] {
    if mm_yr.is_nan() {
        return [70, 80, 96];
    }
    const STOPS: [(f64, [f64; 3]); 6] = [
        (10.0, [244.0, 236.0, 214.0]),
        (100.0, [222.0, 196.0, 140.0]),
        (250.0, [190.0, 200.0, 120.0]),
        (600.0, [110.0, 170.0, 90.0]),
        (1_500.0, [40.0, 120.0, 150.0]),
        (4_000.0, [20.0, 40.0, 120.0]),
    ];
    let x = mm_yr.max(STOPS[0].0).log10();
    let mut c = STOPS[STOPS.len() - 1].1;
    for w in STOPS.windows(2) {
        let (a, b) = (w[0].0.log10(), w[1].0.log10());
        if x <= b {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            c = [0, 1, 2].map(|k| w[0].1[k] + (w[1].1[k] - w[0].1[k]) * t);
            break;
        }
    }
    c.map(|v| v.round() as u8)
}

/// An even longitude–latitude picture of `f(lat, lon)` coloured by `colour`, longitude 0 at the left edge.
fn map_png(path: &Path, f: &dyn Fn(f64, f64) -> f64, colour: &dyn Fn(f64) -> [u8; 3]) {
    let h = MAP_W / 2;
    let mut img = image::RgbImage::new(MAP_W, h);
    for y in 0..h {
        let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
        for x in 0..MAP_W {
            let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(MAP_W);
            img.put_pixel(x, y, image::Rgb(colour(f(lat, lon))));
        }
    }
    img.save(path).expect("the picture saves");
}

fn earth_data(out: &Path) {
    std::fs::create_dir_all(out).expect("the output folder");
    let dir = earth_dir();
    let body = home_planet();
    let lattice = MacroLattice::of(&body).expect("the home planet's lattice");
    let n = lattice.node_count();
    let started = std::time::Instant::now();
    let grid = read_etopo(
        dir.join("etopo2022_60s_i16le.raw")
            .to_str()
            .expect("a path"),
    );
    let z = bin_heights(&lattice, &grid);
    drop(grid);
    let mut bytes = Vec::with_capacity(n * 4);
    for v in &z {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(out.join("earth_z.bin"), bytes).expect("the heights save");
    let area: Vec<u64> = (0..n as u32).map(|k| lattice.area_m2(k)).collect();
    let z16: Vec<i32> = z
        .iter()
        .map(|&m| m * vd_terrain::solve::Z_STEPS_PER_M)
        .collect();
    let ocean = vd_terrain::land::ocean_mask(&lattice, &z16, &area, 0).ocean;
    let total: f64 = area.iter().map(|&a| a as f64).sum();
    let sea: f64 = (0..n).filter(|&i| ocean[i]).map(|i| area[i] as f64).sum();
    println!(
        "EARTH ON THE HOME LATTICE: {n} nodes binned in {:.1} s; the connected ocean {:.2} % of the surface (Earth 70.8 %)",
        started.elapsed().as_secs_f64(),
        100.0 * sea / total
    );
    // GPCP's year and its two solstice months, the global and the land means by each node's own area.
    let gpcp = MonthlyGrid::gpcp(dir.join("gpcp.npy").to_str().expect("a path"));
    let year =
        |lat: f64, lon: f64| (0..12).map(|m| gpcp.at(m, lat, lon)).sum::<f64>() / 12.0 * DAYS;
    let (mut all, mut land, mut land_area) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (lat, lon) = lat_lon_of(dir_of(&lattice, i as u32));
        let p = year(lat, lon);
        all += p * area[i] as f64;
        if !ocean[i] {
            land += p * area[i] as f64;
            land_area += area[i] as f64;
        }
    }
    println!(
        "GPCP 1991–2020: the global mean {:.0} mm/yr, the land's mean {:.0} mm/yr (the land as this lattice's sea rule names it)",
        all / total,
        land / land_area
    );
    map_png(&out.join("gpcp_year.png"), &year, &rain_colour);
    map_png(
        &out.join("gpcp_jan.png"),
        &|lat, lon| gpcp.at(0, lat, lon) * DAYS,
        &rain_colour,
    );
    map_png(
        &out.join("gpcp_jul.png"),
        &|lat, lon| gpcp.at(6, lat, lon) * DAYS,
        &rain_colour,
    );
    println!("the maps: {}", out.display());
}

/// ★ EARTH'S CHARTER, word for word (the G-ICE test's words, `vd_terrain::climate`): Earth's flux, air, day, tilt
/// (cos 23.4° = 940/1 024), eccentricity, year and water, on the home planet's radius and gravity.
fn earth_words() -> SolveWords {
    SolveWords {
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

/// The sun's table of a charter: its flux, eccentricity and tilt.
fn sun_of(words: &SolveWords) -> SunTable {
    let s = Gf::from_f64(vd_terrain::climate::SOLAR_CONSTANT_W_M2)
        * Gf::from_i64(i64::from(words.insolation_q12))
        / Gf::from_i64(4_096);
    let e = Gf::from_i64(i64::from(words.ecc_q16)) / Gf::from_i64(65_536);
    let c =
        Gf::from_i64(i64::from(words.obliquity_cos_q1024.unwrap_or(1_024))) / Gf::from_i64(1_024);
    SunTable::new(s, e, c, 1_025, YEAR_SAMPLES_SHIFT)
}

/// Each climate cell's sea share by area, from the fine lattice's ocean mask.
fn sea_share(fine: &MacroLattice, grid: &ClimateGrid, ocean: &[bool]) -> Vec<Gf> {
    let mut all = vec![0.0f64; grid.len()];
    let mut sea = vec![0.0f64; grid.len()];
    for (node, &wet) in ocean.iter().enumerate() {
        let c = grid.cell_at(unit(fine.direction(node as u32)));
        let a = fine.area_m2(node as u32) as f64;
        all[c] += a;
        if wet {
            sea[c] += a;
        }
    }
    all.iter()
        .zip(&sea)
        .map(|(a, s)| Gf::from_f64(if *a > 0.0 { s / a } else { 1.0 }))
        .collect()
}

/// The step's winds of a periodic year (the heat store from the step before).
fn step_winds(
    grid: &ClimateGrid,
    bw: &BalanceWords,
    omega: Gf,
    year: &vd_terrain::seasons::balance::Year,
    surface: &Surface,
    a_olr: Gf,
    st: usize,
    departures: bool,
) -> Winds {
    let steps = year.t.len();
    let prev = (st + steps - 1) % steps;
    let dt = bw.year_s / Gf::from_i64(steps as i64);
    let g: Vec<Gf> = (0..grid.len())
        .map(|i| surface.capacity[i] * (year.t[st][i] - year.t[prev][i]) / dt)
        .collect();
    winds(
        grid,
        bw,
        omega,
        StepFields {
            t: &year.t[st],
            kept: &year.kept[st],
            g_store: &g,
            rh: &surface.rh,
            a_olr,
            departures,
            exact_crossing: false,
            both_branches: false,
            eddy_law: false,
            eddy_belts: false,
            eddy_robust: false,
            eddy_momentum: false,
            lower_mixed: false,
        },
    )
}

/// A wind map: the background field coloured, and one short line a few cells apart along the wind (its length the
/// speed, 1 px per m/s), white with a dark head at the downwind end.
fn wind_png(
    path: &Path,
    grid: &ClimateGrid,
    w: &Winds,
    background: &dyn Fn(f64, f64) -> f64,
    colour: &dyn Fn(f64) -> [u8; 3],
) {
    let h = MAP_W / 2;
    let mut img = image::RgbImage::new(MAP_W, h);
    for y in 0..h {
        let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
        for x in 0..MAP_W {
            let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(MAP_W);
            img.put_pixel(x, y, image::Rgb(colour(background(lat, lon))));
        }
    }
    let every = (grid.rows / 30).max(1);
    for r in (every / 2..grid.rows).step_by(every) {
        for c in (every / 2..grid.cols).step_by(every) {
            let i = r * grid.cols + c;
            let lat = -90.0 + (r as f64 + 0.5) * 180.0 / grid.rows as f64;
            let lon = (c as f64 + 0.5) * 360.0 / grid.cols as f64;
            let (px, py) = (
                lon / 360.0 * f64::from(MAP_W),
                (90.0 - lat) / 180.0 * f64::from(h),
            );
            let (u, v) = (w.east[i].to_f64(), w.north[i].to_f64());
            let len = (u * u + v * v).sqrt();
            let k = len.max(1e-9);
            let steps = (len * 2.0).ceil() as i32;
            for s in 0..=steps {
                let t = f64::from(s) / f64::from(steps.max(1));
                let qx = px + u / k * len * 2.0 * t;
                let qy = py - v / k * len * 2.0 * t;
                if qx >= 0.0 && qy >= 0.0 && qx < f64::from(MAP_W) && qy < f64::from(h) {
                    let shade = if t > 0.7 {
                        [20, 20, 20]
                    } else {
                        [255, 255, 255]
                    };
                    img.put_pixel(qx as u32, qy as u32, image::Rgb(shade));
                }
            }
        }
    }
    img.save(path).expect("the picture saves");
}

/// The temperature scale: −40 °C deep blue, 0 °C white, +40 °C deep red.
fn temp_colour(k: f64) -> [u8; 3] {
    let t = ((k - 273.15) / 40.0).clamp(-1.0, 1.0);
    let c = if t < 0.0 {
        [255.0 * (1.0 + t), 255.0 * (1.0 + t), 255.0]
    } else {
        [255.0, 255.0 * (1.0 - t), 255.0 * (1.0 - t)]
    };
    c.map(|v: f64| v.round() as u8)
}

/// ★ THE ENERGY-FLUX EQUATOR of one step: the zonal rows' net heating `Σ (kept − OLR − G)·A`, its northward transport at
/// each row edge (the southern cap's net heating carried north), and the latitudes, degrees, where the transport turns
/// from southward to northward going north.
fn flux_equators(grid: &ClimateGrid, net_rows: &[f64]) -> Vec<f64> {
    let mut f = 0.0;
    let mut out = Vec::new();
    for r in 0..grid.rows - 1 {
        let before = f;
        f += net_rows[r];
        // The edge between row r and r + 1 stands at latitude −90 + (r + 1)·step.
        if before < 0.0 && f >= 0.0 {
            out.push(-90.0 + (r + 1) as f64 * 180.0 / grid.rows as f64);
        }
    }
    out
}

fn earth_s1(out: &Path, rows: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let dir = earth_dir();
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let n = fine.node_count();
    let bytes =
        std::fs::read(out.join("earth_z.bin")).expect("run earth-data first: DIR/earth_z.bin");
    let z: Vec<i32> = bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(z.len(), n);
    let area: Vec<u64> = (0..n as u32).map(|k| fine.area_m2(k)).collect();
    let z16: Vec<i32> = z
        .iter()
        .map(|&m| m * vd_terrain::solve::Z_STEPS_PER_M)
        .collect();
    let ocean = vd_terrain::land::ocean_mask(&fine, &z16, &area, 0).ocean;
    let gpcp = MonthlyGrid::gpcp(dir.join("gpcp.npy").to_str().expect("a path"));
    season_s1(
        out,
        "earth",
        &body,
        &fine,
        &ocean,
        &earth_words(),
        rows,
        Some(&gpcp),
    );
}

/// ★ THE HOME PLANET'S S1: its own charter on its stored world (`FILE.art`, the sea by the rows' facies).
fn home_s1(out: &Path, art: &str, rows: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let artifact = vd_bins::artifact_file::read(art).expect("the world reads");
    let ocean: Vec<bool> = artifact
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    assert_eq!(ocean.len(), fine.node_count());
    season_s1(
        out,
        "home",
        &body,
        &fine,
        &ocean,
        &vd_terrain::home::home_solve_words(),
        rows,
        None,
    );
}

/// The energy balance's periodic year on a body's sea and land, its readings and its maps (`DIR/<tag>_t_{jan,jul}.png`;
/// "January" and "July" are the two solstice months of the body's own year, counted from its spring equinox as
/// Earth's); with Earth's GPCP, the rain belt against the measured one.
fn season_s1(
    out: &Path,
    tag: &str,
    body: &vd_terrain::BodyDefinition,
    fine: &MacroLattice,
    ocean: &[bool],
    words: &SolveWords,
    rows: usize,
    gpcp: Option<&MonthlyGrid>,
) {
    let body = *body;
    let words = *words;
    let bw: BalanceWords = balance_words(&body, &words);
    let grid = ClimateGrid::new(Gf::from_f64(body.ladder().radius_m()), rows);
    let sea = sea_share(fine, &grid, ocean);
    let surface = Surface {
        capacity: sea
            .iter()
            .map(|&s| capacity_j_m2_k(&bw, s, words.year_s))
            .collect(),
        // S1's first reading: the land as wet as the sea (the land's wetness by its rain joins with S2, lagged).
        rh: vec![Gf::from_f64(0.8); grid.len()],
    };
    let sun = sun_of(&words);
    let start = vec![bw.t_mean_k; grid.len()];
    let steps_shift = 6;
    let t0 = std::time::Instant::now();
    let p = periodic_year(
        &grid,
        &bw,
        &sun,
        steps_shift,
        &surface,
        &start,
        (Gf::from_f64(0.01), 400),
    );
    let secs = t0.elapsed().as_secs_f64();
    let steps = 1usize << steps_shift;
    println!(
        "THE PERIODIC YEAR: {} years from a uniform {:.0} K start in {:.1} s ({:.2} s a year); the last year's largest change {:.4} K; the solve's worst iterations {} (all met: {})",
        p.years,
        bw.t_mean_k.to_f64(),
        secs,
        secs / p.years as f64,
        p.change_k.to_f64(),
        p.year.worst_iterations,
        p.year.all_met
    );
    println!(
        "  the ice-free albedo {:.3} (the charter's mean {:.3})",
        p.alpha_free.to_f64(),
        1.0 - bw.kept.to_f64()
    );
    // Zonal means: the annual mean, January (step 52 of 64 from the spring equinox) and July (step 20).
    let (jan, jul) = (steps * 52 / 64, steps * 20 / 64);
    let zonal = |t: &[Gf], r: usize| {
        (0..grid.cols)
            .map(|c| t[r * grid.cols + c].to_f64())
            .sum::<f64>()
            / grid.cols as f64
    };
    let mut annual = vec![0.0f64; grid.len()];
    for st in &p.year.t {
        for (a, v) in annual.iter_mut().zip(st) {
            *a += v.to_f64() / steps as f64;
        }
    }
    let annual_g: Vec<Gf> = annual.iter().map(|&v| Gf::from_f64(v)).collect();
    println!("THE ZONAL TEMPERATURE at the sea's level, °C: latitude, the year, January, July");
    for lat in [-80i32, -60, -40, -20, 0, 20, 40, 60, 80] {
        let r = ((f64::from(lat) + 90.0) / 180.0 * rows as f64) as usize;
        println!(
            "  {lat:>4}°  {:>6.1}  {:>6.1}  {:>6.1}",
            zonal(&annual_g, r) - 273.15,
            zonal(&p.year.t[jan], r) - 273.15,
            zonal(&p.year.t[jul], r) - 273.15
        );
    }
    let mut gmean = 0.0;
    let mut garea = 0.0;
    for (i, a) in annual.iter().enumerate() {
        gmean += a * grid.area[grid.row(i)].to_f64();
        garea += grid.area[grid.row(i)].to_f64();
    }
    println!(
        "  the global annual mean {:.2} °C (the charter's 14.85 °C)",
        gmean / garea - 273.15
    );
    // A continent's swing: central Siberia (62° N, 105° E) and the Southern Ocean beside it in latitude (62° S, 105° E).
    let at = |lat: f64, lon: f64| {
        let r = ((lat + 90.0) / 180.0 * rows as f64) as usize;
        let c = (lon / 360.0 * grid.cols as f64) as usize;
        r * grid.cols + c
    };
    let places: &[(&str, f64, f64)] = if tag == "earth" {
        &[
            ("central Siberia 62° N 105° E", 62.0, 105.0),
            ("the Southern Ocean 62° S 105° E", -62.0, 105.0),
            ("the Sahara 23° N 10° E", 23.0, 10.0),
        ]
    } else {
        &[
            ("the north pole", 89.0, 0.0),
            ("the south pole", -89.0, 0.0),
            ("60° N 0°", 60.0, 0.0),
            ("the equator 0° 0°", 0.0, 0.0),
        ]
    };
    for &(name, lat, lon) in places {
        let i = at(lat, lon);
        println!(
            "  {name}: January {:.1} °C, July {:.1} °C, sea share {:.2}",
            p.year.t[jan][i].to_f64() - 273.15,
            p.year.t[jul][i].to_f64() - 273.15,
            sea[i].to_f64()
        );
    }
    // The energy-flux equator by month against GPCP's zonal rain maximum (the tropics' band, 30° S–30° N).
    let a_olr =
        vd_terrain::seasons::balance::mean_sun(&grid, &sun) * bw.kept - bw.b_w_m2_k * bw.t_mean_k;
    let dt = bw.year_s.to_f64() / steps as f64;
    println!(
        "THE RAIN BELT: month, the energy-flux equator(s) (deg), the zonal moist energy's maximum (deg), GPCP's zonal rain maximum in 30° S–30° N (deg)"
    );
    let months = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    for (m, name) in months.iter().enumerate() {
        // The step of the month's middle: the spring equinox (step 0) is 20 March; a month is 64/12 steps.
        let day = 15.0 + 30.44 * m as f64;
        let from_equinox = (day - 79.0).rem_euclid(365.25);
        let st = ((from_equinox / 365.25) * steps as f64) as usize % steps;
        let prev = (st + steps - 1) % steps;
        let mut net_rows = vec![0.0f64; rows];
        let mut h_rows = vec![0.0f64; rows];
        for i in 0..grid.len() {
            let r = grid.row(i);
            let t = p.year.t[st][i];
            let g = surface.capacity[i].to_f64() * (t.to_f64() - p.year.t[prev][i].to_f64()) / dt;
            let olr = a_olr.to_f64() + bw.b_w_m2_k.to_f64() * t.to_f64();
            net_rows[r] += (p.year.kept[st][i].to_f64() - olr - g) * grid.area[r].to_f64();
            h_rows[r] += moist_energy(&bw, t, surface.rh[i]).0.to_f64() / grid.cols as f64;
        }
        let efe = flux_equators(&grid, &net_rows);
        let hmax = (0..rows)
            .max_by(|&a, &b| h_rows[a].total_cmp(&h_rows[b]))
            .expect("rows");
        let hlat = -90.0 + (hmax as f64 + 0.5) * 180.0 / rows as f64;
        let mut best = (f64::MIN, f64::NAN);
        if let Some(gpcp) = gpcp {
            for k in 0..=24 {
                let lat = -30.0 + 2.5 * k as f64;
                let mean: f64 = (0..144)
                    .map(|c| gpcp.at(m, lat, 1.25 + 2.5 * c as f64))
                    .sum::<f64>()
                    / 144.0;
                if mean > best.0 {
                    best = (mean, lat);
                }
            }
        }
        println!(
            "  {name}: {:?}  {hlat:>6.1}  {:>6.1}",
            efe.iter().map(|x| format!("{x:.1}")).collect::<Vec<_>>(),
            best.1
        );
    }
    let read = |t: &[Gf], lat: f64, lon: f64| {
        let d = vd_core::glam::DVec3::new(
            lat.to_radians().cos() * lon.to_radians().cos(),
            lat.to_radians().cos() * lon.to_radians().sin(),
            lat.to_radians().sin(),
        );
        let w = grid.reading([Gf::from_f64(d.x), Gf::from_f64(d.y), Gf::from_f64(d.z)]);
        w.iter()
            .map(|&(c, x)| t[c].to_f64() * x.to_f64())
            .sum::<f64>()
    };
    map_png(
        &out.join(format!("{tag}_t_jan.png")),
        &|lat, lon| read(&p.year.t[jan], lat, lon),
        &temp_colour,
    );
    map_png(
        &out.join(format!("{tag}_t_jul.png")),
        &|lat, lon| read(&p.year.t[jul], lat, lon),
        &temp_colour,
    );
    // THE WINDS of January and July: the zonal profile, the agreement with Earth's measured winds, and the maps.
    let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI)
        / Gf::from_i64(i64::from(words.day_s.unwrap_or(86_400)));
    let t1 = std::time::Instant::now();
    let departures = std::env::var_os("VD_NO_DEPARTURES").is_none();
    let w_jan = step_winds(&grid, &bw, omega, &p.year, &surface, a_olr, jan, departures);
    let w_jul = step_winds(&grid, &bw, omega, &p.year, &surface, a_olr, jul, departures);
    println!(
        "THE WINDS: two steps in {:.2} s; the rising branch at {:.1}° (January) and {:.1}° (July)",
        t1.elapsed().as_secs_f64(),
        w_jan.rising_sin_lat.to_f64().asin().to_degrees(),
        w_jul.rising_sin_lat.to_f64().asin().to_degrees()
    );
    let ncep = if tag == "earth" {
        let dir = earth_dir();
        Some((
            MonthlyGrid::ncep(dir.join("u10.npy").to_str().expect("a path")),
            MonthlyGrid::ncep(dir.join("v10.npy").to_str().expect("a path")),
        ))
    } else {
        None
    };
    println!("  the zonal-mean east wind, m/s: latitude, January (law / NCEP), July (law / NCEP)");
    for lat in [-70i32, -50, -30, -15, 0, 15, 30, 50, 70] {
        let r = ((f64::from(lat) + 90.0) / 180.0 * rows as f64) as usize;
        let zu = |w: &Winds| {
            (0..grid.cols)
                .map(|c| w.east[r * grid.cols + c].to_f64())
                .sum::<f64>()
                / grid.cols as f64
        };
        let nu = |m: usize| {
            ncep.as_ref().map_or(f64::NAN, |(u, _)| {
                (0..192)
                    .map(|c| u.at(m, f64::from(lat), 1.875 * c as f64))
                    .sum::<f64>()
                    / 192.0
            })
        };
        println!(
            "  {lat:>4}°  {:>6.1} / {:>6.1}   {:>6.1} / {:>6.1}",
            zu(&w_jan),
            nu(0),
            zu(&w_jul),
            nu(6)
        );
    }
    if let Some((nu, nv)) = &ncep {
        for (name, w, m) in [("January", &w_jan, 0usize), ("July", &w_jul, 6)] {
            let (mut agree_land, mut all_land, mut agree_sea, mut all_sea) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..grid.len() {
                let r = grid.row(i);
                let lat = -90.0 + (r as f64 + 0.5) * 180.0 / rows as f64;
                if lat.abs() > 80.0 {
                    continue;
                }
                let lon =
                    (i % grid.cols) as f64 * 360.0 / grid.cols as f64 + 180.0 / grid.cols as f64;
                let (u0, v0) = (nu.at(m, lat, lon), nv.at(m, lat, lon));
                let (u1, v1) = (w.east[i].to_f64(), w.north[i].to_f64());
                let (s0, s1) = ((u0 * u0 + v0 * v0).sqrt(), (u1 * u1 + v1 * v1).sqrt());
                if s0 < 1.0 || s1 < 1e-6 {
                    continue;
                }
                let cosang = (u0 * u1 + v0 * v1) / (s0 * s1);
                let a = grid.area[r].to_f64();
                let ok = if cosang > std::f64::consts::FRAC_1_SQRT_2 {
                    a
                } else {
                    0.0
                };
                if sea[i].to_f64() > 0.5 {
                    agree_sea += ok;
                    all_sea += a;
                } else {
                    agree_land += ok;
                    all_land += a;
                }
            }
            println!(
                "  {name}: the wind's direction within 45° of NCEP's (where NCEP blows over 1 m/s, 80° S–80° N): the sea {:.0} %, the land {:.0} %",
                100.0 * agree_sea / all_sea,
                100.0 * agree_land / all_land
            );
        }
    }
    wind_png(
        &out.join(format!("{tag}_wind_jan.png")),
        &grid,
        &w_jan,
        &|lat, lon| read(&p.year.t[jan], lat, lon),
        &temp_colour,
    );
    wind_png(
        &out.join(format!("{tag}_wind_jul.png")),
        &grid,
        &w_jul,
        &|lat, lon| read(&p.year.t[jul], lat, lon),
        &temp_colour,
    );
    println!("the maps: {}", out.display());
}

/// The bench's switches for S2: the rain-out law, the eddy diffusion everywhere, and Earth's measured winds (NCEP's
/// monthly 10 m winds, the seasons' means) in place of the law's.
#[derive(Clone, Copy, Debug)]
struct Switches {
    rain_law: RainLaw,
    eddy_everywhere: bool,
    measured_winds: bool,
    no_departures: bool,
    mountains: bool,
    gill: bool,
    gpcp_heat: bool,
    gill_departures: bool,
}

impl Switches {
    fn parse(arg: Option<&String>) -> Switches {
        let a = arg.map_or("", String::as_str);
        Switches {
            rain_law: if a.contains("sat") {
                RainLaw::Saturation
            } else {
                RainLaw::Residence
            },
            eddy_everywhere: a.contains("eddy"),
            measured_winds: a.contains("ncep"),
            no_departures: a.contains("nodep"),
            mountains: a.contains("mtn"),
            gill: a.contains("gill"),
            gpcp_heat: a.contains("gpcpq"),
            gill_departures: a.contains("gilldep"),
        }
    }
}

/// ★ THE RAIN OF A BODY (S2): the seasons' chain on the climate grid, two rounds; prints its readings and draws its maps.
fn season_s2(
    out: &Path,
    tag: &str,
    body: &vd_terrain::BodyDefinition,
    fine: &MacroLattice,
    ocean: &[bool],
    height_over_sea_m: &[f64],
    words: &SolveWords,
    rows: usize,
    seasons: usize,
    gpcp: Option<&MonthlyGrid>,
    switches: Switches,
) {
    let t_all = std::time::Instant::now();
    println!("THE SWITCHES: {switches:?}");
    let bw = balance_words(body, words);
    let grid = ClimateGrid::new(Gf::from_f64(body.ladder().radius_m()), rows);
    let n = grid.len();
    let sea = sea_share(fine, &grid, ocean);
    // Each climate cell's mean height of its ground over the sea (sea nodes at nought), by area.
    let mut hsum = vec![0.0f64; n];
    let mut asum = vec![0.0f64; n];
    for (node, &h) in height_over_sea_m.iter().enumerate() {
        let c = grid.cell_at(unit(fine.direction(node as u32)));
        let a = fine.area_m2(node as u32) as f64;
        hsum[c] += a * if ocean[node] { 0.0 } else { h.max(0.0) };
        asum[c] += a;
    }
    let height: Vec<Gf> = hsum
        .iter()
        .zip(&asum)
        .map(|(h, a)| Gf::from_f64(if *a > 0.0 { h / a } else { 0.0 }))
        .collect();
    let capacity: Vec<Gf> = sea
        .iter()
        .map(|&s| capacity_j_m2_k(&bw, s, words.year_s))
        .collect();
    let sun = sun_of(words);
    let steps_shift = 6u32;
    let steps = 1usize << steps_shift;
    let per = steps / seasons;
    let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI)
        / Gf::from_i64(i64::from(words.day_s.unwrap_or(86_400)));
    let lapse = vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8);
    let a_olr =
        vd_terrain::seasons::balance::mean_sun(&grid, &sun) * bw.kept - bw.b_w_m2_k * bw.t_mean_k;
    let dt = bw.year_s / Gf::from_i64(steps as i64);
    let season_s = bw.year_s / Gf::from_i64(seasons as i64);
    // THE NODE GRID for the mountains' rain: its geometry, each node's ground over the sea, and each season's climate-cell
    // rain-out rate (the first round's at the sea's level).
    let geo = switches
        .mountains
        .then(|| NodeGeometry::of(fine, &grid, 14));
    let node_h: Vec<Gf> = height_over_sea_m
        .iter()
        .zip(ocean)
        .map(|(h, &wet)| Gf::from_f64(if wet { 0.0 } else { h.max(0.0) }))
        .collect();
    let mut cell_rates: Vec<Vec<Gf>> = vec![vec![Gf::ONE / Gf::from_f64(RESIDENCE_S); n]; seasons];
    let mut node_rain = vec![0.0f64; fine.node_count()];
    let mut wetness = vec![Gf::ONE; n];
    let mut land_evap_seasons: Vec<Vec<Gf>> = vec![vec![Gf::ZERO; n]; seasons];
    // THE HEATED WINDS' start: each season's wind speed from the round before (the drag's warm start).
    let mut speed_seasons: Vec<Vec<Gf>> = vec![Vec::new(); seasons];
    let mut gill_report = (0usize, true, 0usize);
    let mut gill_winds: Vec<(Vec<Gf>, Vec<Gf>)> = vec![(Vec::new(), Vec::new()); seasons];
    let mut start = vec![bw.t_mean_k; n];
    let mut year_rain = vec![0.0f64; n];
    let mut season_rain: Vec<Vec<f64>> = vec![vec![0.0; n]; seasons];
    let rounds_n = if switches.gill { 3 } else { 2 };
    for round in 0..rounds_n {
        let rh: Vec<Gf> = (0..n)
            .map(|i| Gf::from_f64(0.8) * (sea[i] + (Gf::ONE - sea[i]) * wetness[i]))
            .collect();
        let surface = Surface {
            capacity: capacity.clone(),
            rh: rh.clone(),
        };
        let t0 = std::time::Instant::now();
        let p = periodic_year(
            &grid,
            &bw,
            &sun,
            steps_shift,
            &surface,
            &start,
            (Gf::from_f64(0.01), 400),
        );
        let t_ebm = t0.elapsed().as_secs_f64();
        start.clone_from(&p.year.t[steps - 1]);
        let t1 = std::time::Instant::now();
        let step_w: Vec<Winds> = (0..steps)
            .map(|st| {
                step_winds(
                    &grid,
                    &bw,
                    omega,
                    &p.year,
                    &surface,
                    a_olr,
                    st,
                    !switches.no_departures,
                )
            })
            .collect();
        let t_wind = t1.elapsed().as_secs_f64();
        let t2 = std::time::Instant::now();
        let mut pet_year = vec![0.0f64; n];
        let mut worst_sweeps = 0;
        let mut all_met = true;
        year_rain.iter_mut().for_each(|x| *x = 0.0);
        let mut sea_evap_total = 0.0;
        for (m, season_rain_m) in season_rain.iter_mut().enumerate() {
            let range = m * per..(m + 1) * per;
            let k = Gf::from_i64(per as i64);
            let mean = |f: &dyn Fn(usize, usize) -> Gf| -> Vec<Gf> {
                (0..n)
                    .map(|i| {
                        range
                            .clone()
                            .map(|st| f(st, i))
                            .fold(Gf::ZERO, |a, b| a + b)
                            / k
                    })
                    .collect()
            };
            let (east, north) = if switches.measured_winds {
                let dir = earth_dir();
                let nu = MonthlyGrid::ncep(dir.join("u10.npy").to_str().expect("a path"));
                let nv = MonthlyGrid::ncep(dir.join("v10.npy").to_str().expect("a path"));
                // The season's months: its steps' share of the year from the spring equinox (20 March), as months.
                let months: Vec<usize> = range
                    .clone()
                    .map(|st| {
                        ((79.0 + (st as f64 + 0.5) / steps as f64 * 365.25) / 30.44) as usize % 12
                    })
                    .collect();
                let at = |g: &MonthlyGrid, i: usize| {
                    let lat = -90.0 + (grid.row(i) as f64 + 0.5) * 180.0 / rows as f64;
                    let lon = ((i % grid.cols) as f64 + 0.5) * 360.0 / grid.cols as f64;
                    months.iter().map(|&m| g.at(m, lat, lon)).sum::<f64>() / months.len() as f64
                };
                (
                    (0..n).map(|i| Gf::from_f64(at(&nu, i))).collect::<Vec<_>>(),
                    (0..n).map(|i| Gf::from_f64(at(&nv, i))).collect::<Vec<_>>(),
                )
            } else if switches.gill {
                let t = mean(&|st, i| p.year.t[st][i]);
                let net = mean(&|st, i| {
                    let prev = (st + steps - 1) % steps;
                    let g = capacity[i] * (p.year.t[st][i] - p.year.t[prev][i]) / dt;
                    p.year.kept[st][i] - (a_olr + bw.b_w_m2_k * p.year.t[st][i]) - g
                });
                // The research's control (`gpcpq`): GPCP's measured rain's latent heat as the only heating, the cooling
                // uniform (under the moist stability since 2026-10-16: a control of the heating's pattern only).
                let net = if switches.gpcp_heat {
                    let g = gpcp.expect("gpcpq is Earth's");
                    let months: Vec<usize> = range
                        .clone()
                        .map(|st| {
                            ((79.0 + (st as f64 + 0.5) / steps as f64 * 365.25) / 30.44) as usize
                                % 12
                        })
                        .collect();
                    let lat_lon = |i: usize| {
                        (
                            -90.0 + (grid.row(i) as f64 + 0.5) * 180.0 / rows as f64,
                            ((i % grid.cols) as f64 + 0.5) * 360.0 / grid.cols as f64,
                        )
                    };
                    let q: Vec<Gf> = (0..n)
                        .map(|i| {
                            let (lat, lon) = lat_lon(i);
                            let mmday = months.iter().map(|&mo| g.at(mo, lat, lon)).sum::<f64>()
                                / months.len() as f64;
                            vd_terrain::seasons::gill::latent_w_m2(Gf::from_f64(mmday / 86_400.0))
                        })
                        .collect();
                    q
                } else {
                    net
                };
                let hw = vd_terrain::seasons::gill::heated_winds(
                    &grid,
                    &bw,
                    omega,
                    vd_terrain::seasons::gill::Heating {
                        t: &t,
                        net: &net,
                        sea: &sea,
                        rh: &rh,
                        departures_only: switches.gill_departures,
                    },
                    &speed_seasons[m],
                );
                if m == 0 || m == seasons / 2 {
                    println!(
                        "  heated winds, season {m}: {} iterations, the residual {:.2e}, the storms' westerlies {}",
                        hw.worst_iterations,
                        hw.residual.to_f64(),
                        hw.storms_ran
                    );
                }
                gill_report.0 = gill_report.0.max(hw.worst_iterations);
                gill_report.1 &= hw.met;
                gill_report.2 += usize::from(hw.storms_ran);
                speed_seasons[m] = (0..n)
                    .map(|i| (hw.east[i] * hw.east[i] + hw.north[i] * hw.north[i]).sqrt())
                    .collect();
                if switches.gill_departures {
                    // The cell law's own zonal winds plus the heating's land–sea pull.
                    let ze = mean(&|st, i| step_w[st].east[i]);
                    let zn = mean(&|st, i| step_w[st].north[i]);
                    (
                        (0..n).map(|i| ze[i] + hw.east[i]).collect(),
                        (0..n).map(|i| zn[i] + hw.north[i]).collect(),
                    )
                } else {
                    (hw.east, hw.north)
                }
            } else {
                (
                    mean(&|st, i| step_w[st].east[i]),
                    mean(&|st, i| step_w[st].north[i]),
                )
            };
            gill_winds[m] = (east.clone(), north.clone());
            let t = mean(&|st, i| p.year.t[st][i]);
            let share = mean(&|st, i| step_w[st].cell_share[grid.row(i)]);
            let kept = mean(&|st, i| p.year.kept[st][i]);
            let g = mean(&|st, i| {
                let prev = (st + steps - 1) % steps;
                capacity[i] * (p.year.t[st][i] - p.year.t[prev][i]) / dt
            });
            let water = season_water(
                &grid,
                &bw,
                Forcing {
                    east: &east,
                    north: &north,
                    t: &t,
                    kept: &kept,
                    g_store: &g,
                    sea: &sea,
                    height_m: &height,
                    land_evap: &land_evap_seasons[m],
                    cell_share: &share,
                    kept_mean: vd_terrain::seasons::balance::mean_sun(&grid, &sun) * bw.kept,
                    rain_law: switches.rain_law,
                    eddy_everywhere: switches.eddy_everywhere,
                    rain_rate: &cell_rates[m],
                    lapse_k_m: lapse,
                    sea_law: None,
                    step: None,
                    held: None,
                    from: None,
                },
            );
            worst_sweeps = worst_sweeps.max(water.sweeps);
            if let Some(geo) = &geo {
                let tm = std::time::Instant::now();
                let mr = mountain_rain(
                    fine,
                    geo,
                    &grid,
                    &east,
                    &north,
                    &t,
                    &water.column,
                    &node_h,
                    lapse,
                    14,
                    None,
                );
                println!(
                    "  the mountains' rain: season {m} in {:.1} s, {} rounds (met {}), the most still {} nodes, the largest loop solved {}",
                    tm.elapsed().as_secs_f64(),
                    mr.rounds,
                    mr.met,
                    mr.still,
                    mr.largest_loop
                );
                cell_rates[m].clone_from(&mr.cell_rate);
                if round == rounds_n - 1 {
                    for (acc, r) in node_rain.iter_mut().zip(&mr.rain) {
                        *acc += (*r * season_s).to_f64();
                    }
                }
            }
            if std::env::var_os("VD_CLIMATE_PROBE").is_some() && (m == 0 || m == seasons / 2) {
                for (name, lat, lon) in [
                    ("Amazon", -3.0f64, 300.0f64),
                    ("Atlantic 5N 30W", 5.0, 330.0),
                    ("Sahara", 23.0, 10.0),
                    ("Congo", 0.0, 22.0),
                ] {
                    let r = ((lat + 90.0) / 180.0 * rows as f64) as usize;
                    let c = (lon / 360.0 * grid.cols as f64) as usize;
                    let i = r * grid.cols + c;
                    let rv = 461.5;
                    let tk = t[i].to_f64() - lapse.to_f64() * height[i].to_f64();
                    let h0 = rv * tk * tk / (2.501e6 * lapse.to_f64());
                    let es = vd_terrain::climate::saturation_vapour_pa(Gf::from_f64(tk)).to_f64();
                    let ws = es * h0 / (rv * tk);
                    println!(
                        "  PROBE round {round} season {m} {name}: T {:.1} °C, sea {:.2}, W {:.1} of W_sat {ws:.1} (r {:.2}), rain {:.2} mm/d, sea E {:.2} mm/d, land E {:.2} mm/d, wind ({:.1}, {:.1}), wet {:.2}",
                        tk - 273.15,
                        sea[i].to_f64(),
                        water.column[i].to_f64(),
                        water.column[i].to_f64() / ws,
                        water.rain[i].to_f64() * 86_400.0,
                        water.sea_evap[i].to_f64() * 86_400.0,
                        land_evap_seasons[m][i].to_f64() * 86_400.0,
                        east[i].to_f64(),
                        north[i].to_f64(),
                        wetness[i].to_f64()
                    );
                }
            }
            all_met &= water.met;
            for i in 0..n {
                let mm = (water.rain[i] * season_s).to_f64();
                season_rain_m[i] = mm;
                year_rain[i] += mm;
                pet_year[i] += (water.pet[i] * season_s).to_f64();
                sea_evap_total +=
                    (water.sea_evap[i] * season_s).to_f64() * grid.area[grid.row(i)].to_f64();
            }
            // The next round's land evaporation this season: Turc–Pike on the season's rain and PET.
            for i in 0..n {
                let (pr, pe) = ((water.rain[i]).to_f64(), water.pet[i].to_f64());
                let et = if pe > 0.0 {
                    pr / (1.0 + (pr / pe).powi(2)).sqrt()
                } else {
                    0.0
                };
                land_evap_seasons[m][i] = Gf::from_f64(et);
            }
        }
        let t_water = t2.elapsed().as_secs_f64();
        // The land's wetness for the next round: the year's Turc–Pike evaporation over the PET.
        for i in 0..n {
            let (pr, pe) = (year_rain[i], pet_year[i]);
            wetness[i] = Gf::from_f64(if pe > 0.0 {
                (1.0 / (1.0 + (pr / pe).powi(2)).sqrt()) * pr / pe
            } else {
                1.0
            });
        }
        let total_area: f64 = (0..n).map(|i| grid.area[grid.row(i)].to_f64()).sum();
        let global: f64 = (0..n)
            .map(|i| year_rain[i] * grid.area[grid.row(i)].to_f64())
            .sum::<f64>()
            / total_area;
        println!(
            "ROUND {round}: the balance {:.1} s ({} years), the winds {:.2} s, the water {:.2} s (worst sweeps {worst_sweeps}, all met {all_met}); the global rain {global:.0} mm/yr, the sea's evaporation {:.0} mm/yr over the globe",
            t_ebm,
            p.years,
            t_wind,
            t_water,
            sea_evap_total / total_area
        );
    }
    println!(
        "{tag}: the whole S2 in {:.1} s",
        t_all.elapsed().as_secs_f64()
    );
    if switches.gill {
        println!(
            "THE HEATED WINDS: the solve's worst iterations {}, all met {}, the storms' westerlies ran in {} of {} season-rounds",
            gill_report.0,
            gill_report.1,
            gill_report.2,
            seasons * rounds_n
        );
    }
    if tag == "earth" {
        // The seasons' winds against NCEP's (the season holding mid-January and mid-July).
        let dir = earth_dir();
        let nu = MonthlyGrid::ncep(dir.join("u10.npy").to_str().expect("a path"));
        let nv = MonthlyGrid::ncep(dir.join("v10.npy").to_str().expect("a path"));
        for (name, month, st) in [("January", 0usize, 52usize), ("July", 6, 20)] {
            let (ew, nw) = &gill_winds[(st / per).min(seasons - 1)];
            let (mut agree_land, mut all_land, mut agree_sea, mut all_sea) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let r = grid.row(i);
                let lat = -90.0 + (r as f64 + 0.5) * 180.0 / rows as f64;
                if lat.abs() > 80.0 {
                    continue;
                }
                let lon = ((i % grid.cols) as f64 + 0.5) * 360.0 / grid.cols as f64;
                let (u0, v0) = (nu.at(month, lat, lon), nv.at(month, lat, lon));
                let (u1, v1) = (ew[i].to_f64(), nw[i].to_f64());
                let (s0, s1) = ((u0 * u0 + v0 * v0).sqrt(), (u1 * u1 + v1 * v1).sqrt());
                if s0 < 1.0 || s1 < 1e-6 {
                    continue;
                }
                let ok = if (u0 * u1 + v0 * v1) / (s0 * s1) > std::f64::consts::FRAC_1_SQRT_2 {
                    grid.area[r].to_f64()
                } else {
                    0.0
                };
                if sea[i].to_f64() > 0.5 {
                    agree_sea += ok;
                    all_sea += grid.area[r].to_f64();
                } else {
                    agree_land += ok;
                    all_land += grid.area[r].to_f64();
                }
            }
            println!(
                "  {name}'s season: the wind's direction within 45° of NCEP's: the sea {:.0} %, the land {:.0} %",
                100.0 * agree_sea / all_sea,
                100.0 * agree_land / all_land
            );
        }
    }
    // THE READINGS.
    let lat_of_row = |r: usize| -90.0 + (r as f64 + 0.5) * 180.0 / rows as f64;
    let lon_of_col = |c: usize| (c as f64 + 0.5) * 360.0 / grid.cols as f64;
    let area = |i: usize| grid.area[grid.row(i)].to_f64();
    let land = |i: usize| sea[i].to_f64() < 0.5;
    let gp = |i: usize| {
        gpcp.map(|g| {
            (0..12)
                .map(|m| g.at(m, lat_of_row(grid.row(i)), lon_of_col(i % grid.cols)))
                .sum::<f64>()
                / 12.0
                * DAYS
        })
    };
    let mean_over = |f: &dyn Fn(usize) -> f64, pick: &dyn Fn(usize) -> bool| {
        let (mut s, mut a) = (0.0, 0.0);
        for i in 0..n {
            if pick(i) {
                s += f(i) * area(i);
                a += area(i);
            }
        }
        s / a
    };
    println!(
        "THE RAIN, mm/yr: the global mean {:.0}, the land's mean {:.0}",
        mean_over(&|i| year_rain[i], &|_| true),
        mean_over(&|i| year_rain[i], &land)
    );
    let dry = |f: &dyn Fn(usize) -> f64| {
        100.0 * mean_over(&|i| if f(i) < 250.0 { 1.0 } else { 0.0 }, &land)
    };
    println!("  the land under 250 mm: {:.1} %", dry(&|i| year_rain[i]));
    if gpcp.is_some() {
        println!(
            "  GPCP: the global mean {:.0}, the land's mean {:.0}, the land under 250 mm {:.1} %",
            mean_over(&|i| gp(i).unwrap_or(0.0), &|_| true),
            mean_over(&|i| gp(i).unwrap_or(0.0), &land),
            dry(&|i| gp(i).unwrap_or(0.0))
        );
        // The pattern correlation, over all cells and over land, by area.
        let corr = |pick: &dyn Fn(usize) -> bool| {
            let mx = mean_over(&|i| year_rain[i], pick);
            let my = mean_over(&|i| gp(i).unwrap_or(0.0), pick);
            let cov = mean_over(&|i| (year_rain[i] - mx) * (gp(i).unwrap_or(0.0) - my), pick);
            let vx = mean_over(&|i| (year_rain[i] - mx).powi(2), pick);
            let vy = mean_over(&|i| (gp(i).unwrap_or(0.0) - my).powi(2), pick);
            cov / (vx * vy).sqrt()
        };
        println!(
            "  the pattern's correlation with GPCP: all {:.2}, the land {:.2}",
            corr(&|_| true),
            corr(&land)
        );
    }
    println!("  the zonal profile, mm/yr: latitude, the law, GPCP");
    for lat in (-80..=80).step_by(10) {
        let r = ((f64::from(lat) + 90.0) / 180.0 * rows as f64) as usize;
        let z: f64 = (0..grid.cols)
            .map(|c| year_rain[r * grid.cols + c])
            .sum::<f64>()
            / grid.cols as f64;
        let zg: f64 = gpcp.map_or(f64::NAN, |_| {
            (0..grid.cols)
                .map(|c| gp(r * grid.cols + c).unwrap_or(0.0))
                .sum::<f64>()
                / grid.cols as f64
        });
        println!("  {lat:>4}°  {z:>6.0}  {zg:>6.0}");
    }
    let cell = |lat: f64, lon: f64| {
        let r = ((lat + 90.0) / 180.0 * rows as f64) as usize;
        let c = (lon.rem_euclid(360.0) / 360.0 * grid.cols as f64) as usize;
        r * grid.cols + c
    };
    if gpcp.is_some() {
        println!("  named places, mm/yr: the law / GPCP (January season, July season of the law)");
        let (jan_s, jul_s) = ((52 / per).min(seasons - 1), (20 / per).min(seasons - 1));
        for (name, lat, lon) in [
            ("the Amazon 3° S 60° W", -3.0, -60.0),
            ("the Congo 0° 22° E", 0.0, 22.0),
            ("the Sahara 23° N 10° E", 23.0, 10.0),
            ("India's west coast 15° N 74° E", 15.0, 74.0),
            ("the Atacama 23° S 70° W", -23.0, -70.0),
            ("western Europe 48° N 2° E", 48.0, 2.0),
            ("central Siberia 62° N 105° E", 62.0, 105.0),
            ("the Tibetan Plateau 33° N 88° E", 33.0, 88.0),
            ("Australia's interior 25° S 133° E", -25.0, 133.0),
            ("the US Great Plains 40° N 100° W", 40.0, -100.0),
        ] {
            let i = cell(lat, lon);
            println!(
                "  {name}: {:.0} / {:.0}  ({:.0}, {:.0})",
                year_rain[i],
                gp(i).unwrap_or(f64::NAN),
                season_rain[jan_s][i] * seasons as f64,
                season_rain[jul_s][i] * seasons as f64
            );
        }
    }
    // THE MAPS on GPCP's scale, read bilinearly from the climate grid.
    let read = |f: &[f64], lat: f64, lon: f64| {
        let d = vd_core::glam::DVec3::new(
            lat.to_radians().cos() * lon.to_radians().cos(),
            lat.to_radians().cos() * lon.to_radians().sin(),
            lat.to_radians().sin(),
        );
        let w = grid.reading([Gf::from_f64(d.x), Gf::from_f64(d.y), Gf::from_f64(d.z)]);
        w.iter().map(|&(c, x)| f[c] * x.to_f64()).sum::<f64>()
    };
    let (jan_s, jul_s) = ((52 / per).min(seasons - 1), (20 / per).min(seasons - 1));
    let jan: Vec<f64> = season_rain[jan_s]
        .iter()
        .map(|x| x * seasons as f64)
        .collect();
    let jul: Vec<f64> = season_rain[jul_s]
        .iter()
        .map(|x| x * seasons as f64)
        .collect();
    map_png(
        &out.join(format!("{tag}_rain_year.png")),
        &|lat, lon| read(&year_rain, lat, lon),
        &rain_colour,
    );
    map_png(
        &out.join(format!("{tag}_rain_jan.png")),
        &|lat, lon| read(&jan, lat, lon),
        &rain_colour,
    );
    map_png(
        &out.join(format!("{tag}_rain_jul.png")),
        &|lat, lon| read(&jul, lat, lon),
        &rain_colour,
    );
    if switches.mountains {
        let node_at = |lat: f64, lon: f64| {
            let d = vd_core::glam::DVec3::new(
                lat.to_radians().cos() * lon.to_radians().cos(),
                lat.to_radians().cos() * lon.to_radians().sin(),
                lat.to_radians().sin(),
            );
            vd_bins::drainage_gates::node_under(fine, d) as usize
        };
        map_png(
            &out.join(format!("{tag}_rain_nodes_year.png")),
            &|lat, lon| node_rain[node_at(lat, lon)],
            &rain_colour,
        );
        // The land's readings on the nodes.
        let (mut land_n, mut dry) = (0usize, 0usize);
        let mut lr: Vec<f64> = Vec::new();
        for (i, &wet) in ocean.iter().enumerate() {
            if !wet {
                land_n += 1;
                if node_rain[i] < 250.0 {
                    dry += 1;
                }
                lr.push(node_rain[i]);
            }
        }
        lr.sort_by(f64::total_cmp);
        println!(
            "THE NODES' RAIN: the land's median {:.0} mm/yr, its 10th and 90th percentiles {:.0} and {:.0}, the land under 250 mm {:.1} % (by nodes)",
            lr[lr.len() / 2],
            lr[lr.len() / 10],
            lr[lr.len() * 9 / 10],
            100.0 * dry as f64 / land_n as f64
        );
        if gpcp.is_some() {
            println!("  named places on the nodes, mm/yr: the law / GPCP");
            for (name, lat, lon) in [
                ("the Amazon 3° S 60° W", -3.0, -60.0),
                ("the Sahara 23° N 10° E", 23.0, 10.0),
                ("India's Western Ghats 15° N 74° E", 15.0, 74.0),
                ("the Deccan behind them 17° N 77° E", 17.0, 77.0),
                ("the Himalaya's south face 28° N 85° E", 28.0, 85.0),
                ("the Tibetan Plateau 33° N 88° E", 33.0, 88.0),
                ("the Andes' east face 13° S 72° W", -13.0, -72.0),
                ("the Atacama 23° S 70° W", -23.0, -70.0),
                ("Norway's west coast 61° N 6° E", 61.0, 6.0),
                ("Sweden behind it 61° N 15° E", 61.0, 15.0),
                ("the Cascades' west 47° N 122° W", 47.0, -122.0),
                ("the Columbia basin behind 47° N 119° W", 47.0, -119.0),
            ] {
                let i = node_at(lat, lon);
                println!(
                    "  {name}: {:.0} / {:.0}",
                    node_rain[i],
                    gp(grid.cell_at([
                        Gf::from_f64(lat.to_radians().cos() * lon.to_radians().cos()),
                        Gf::from_f64(lat.to_radians().cos() * lon.to_radians().sin()),
                        Gf::from_f64(lat.to_radians().sin())
                    ]))
                    .unwrap_or(f64::NAN)
                );
            }
        }
    }
    println!("the maps: {}", out.display());
}

fn earth_s2(out: &Path, rows: usize, seasons: usize, switches: Switches) {
    let dir = earth_dir();
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let n = fine.node_count();
    let bytes =
        std::fs::read(out.join("earth_z.bin")).expect("run earth-data first: DIR/earth_z.bin");
    let z: Vec<i32> = bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(z.len(), n);
    let area: Vec<u64> = (0..n as u32).map(|k| fine.area_m2(k)).collect();
    let z16: Vec<i32> = z
        .iter()
        .map(|&m| m * vd_terrain::solve::Z_STEPS_PER_M)
        .collect();
    let ocean = vd_terrain::land::ocean_mask(&fine, &z16, &area, 0).ocean;
    let heights: Vec<f64> = z.iter().map(|&m| f64::from(m)).collect();
    let gpcp = MonthlyGrid::gpcp(dir.join("gpcp.npy").to_str().expect("a path"));
    season_s2(
        out,
        "earth",
        &body,
        &fine,
        &ocean,
        &heights,
        &earth_words(),
        rows,
        seasons,
        Some(&gpcp),
        switches,
    );
}

fn home_s2(out: &Path, art: &str, rows: usize, seasons: usize, switches: Switches) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let artifact = vd_bins::artifact_file::read(art).expect("the world reads");
    let ocean: Vec<bool> = artifact
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    let sea_m = f64::from(artifact.sea_m);
    let heights: Vec<f64> = artifact
        .rows
        .iter()
        .map(|r| f64::from(r.z_m) - sea_m)
        .collect();
    // TODAY'S RAIN (generator 26's stored rows, each class at its middle) as the same map, read at the node under each
    // pixel, and its land's readings beside the new law's.
    let today: Vec<f64> = artifact
        .rows
        .iter()
        .map(|r| {
            let lo = vd_terrain::fine::l1::decode_class(r.rain, 4) as f64;
            let hi = vd_terrain::fine::l1::decode_class(r.rain.saturating_add(1), 4) as f64;
            0.5 * (lo + hi)
        })
        .collect();
    let node_at = |lat: f64, lon: f64| {
        let d = vd_core::glam::DVec3::new(
            lat.to_radians().cos() * lon.to_radians().cos(),
            lat.to_radians().cos() * lon.to_radians().sin(),
            lat.to_radians().sin(),
        );
        vd_bins::drainage_gates::node_under(&fine, d) as usize
    };
    map_png(
        &out.join("home_rain_today.png"),
        &|lat, lon| {
            let i = node_at(lat, lon);
            if ocean[i] { f64::NAN } else { today[i] }
        },
        &rain_colour,
    );
    let (mut land_n, mut dry) = (0usize, 0usize);
    let mut land_rain: Vec<f64> = Vec::new();
    for (i, &wet) in ocean.iter().enumerate() {
        if !wet {
            land_n += 1;
            if today[i] < 250.0 {
                dry += 1;
            }
            land_rain.push(today[i]);
        }
    }
    land_rain.sort_by(f64::total_cmp);
    println!(
        "TODAY'S RAIN (generator 26): the land's median {:.0} mm/yr, the land under 250 mm {:.1} % (by nodes)",
        land_rain[land_rain.len() / 2],
        100.0 * dry as f64 / land_n as f64
    );
    season_s2(
        out,
        "home",
        &body,
        &fine,
        &ocean,
        &heights,
        &vd_terrain::home::home_solve_words(),
        rows,
        seasons,
        None,
        switches,
    );
}

/// Writes a NumPy `.npy` array of little-endian f32 with the given 2-D shape.
fn write_npy_f32(path: &Path, rows: usize, cols: usize, data: &[f32]) {
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut b = Vec::with_capacity(10 + header.len() + data.len() * 4);
    b.extend_from_slice(b"\x93NUMPY\x01\x00");
    b.extend_from_slice(&(header.len() as u16).to_le_bytes());
    b.extend_from_slice(header.as_bytes());
    for v in data {
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, b).expect("the array saves");
}

fn export_latlon(art: &str, out: &Path, nlat: usize, nlon: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let artifact = vd_bins::artifact_file::read(art).expect("the world reads");
    let sea_m = f64::from(artifact.sea_m);
    let lats = vd_bins::earth::gaussian_latitudes(nlat);
    // The edges between the Gaussian rows: midpoints, the poles at the ends.
    let mut edges = vec![-90.0];
    for k in 0..nlat - 1 {
        edges.push(0.5 * (lats[k] + lats[k + 1]));
    }
    edges.push(90.0);
    let mut area = vec![0.0f64; nlat * nlon];
    let mut land = vec![0.0f64; nlat * nlon];
    let mut height = vec![0.0f64; nlat * nlon];
    for (i, r) in artifact.rows.iter().enumerate() {
        let (lat, lon) = lat_lon_of(dir_of(&fine, i as u32));
        let row = edges.partition_point(|&e| e <= lat).clamp(1, nlat) - 1;
        let col = ((lon / 360.0 * nlon as f64) as usize).min(nlon - 1);
        let c = row * nlon + col;
        let a = fine.area_m2(i as u32) as f64;
        let wet = (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
            & vd_terrain::solve::FACIES_SEA
            != 0;
        area[c] += a;
        if !wet {
            land[c] += a;
            height[c] += a * (f64::from(r.z_m) - sea_m).max(0.0);
        }
    }
    let share: Vec<f32> = (0..nlat * nlon)
        .map(|c| (land[c] / area[c]) as f32)
        .collect();
    let h: Vec<f32> = (0..nlat * nlon)
        .map(|c| (height[c] / area[c]) as f32)
        .collect();
    write_npy_f32(&out.join("land_share.npy"), nlat, nlon, &share);
    write_npy_f32(&out.join("height_m.npy"), nlat, nlon, &h);
    std::fs::write(
        out.join("lats.txt"),
        lats.iter()
            .map(|l| format!("{l:.6}"))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .expect("the latitudes save");
    let land_total: f64 = land.iter().sum::<f64>() / area.iter().sum::<f64>();
    println!(
        "exported {nlat} × {nlon}: the land {:.2} % of the surface; the sea level {sea_m} m",
        100.0 * land_total
    );
}

/// ★ THE CHAIN ON A FIXED RELIEF (2026-10-16): the seasons' chain from a cold state on a stored world's ground, its
/// spin-up's readings call by call — whether the climate settles on ground that does not move.
fn chain_fixed(art: &str, threads: usize) {
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let a = vd_bins::artifact_file::read(art).expect("the world reads");
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let z: Vec<i32> = a.rows.iter().map(|r| i32::from(r.z_m) * steps).collect();
    let ocean: Vec<bool> = a
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    let sea = vd_terrain::climate::SeaView {
        level: i32::from(a.sea_m) * steps,
        ocean: &ocean,
    };
    let words = vd_terrain::home::home_solve_words();
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&fine, threads);
    let clock = std::time::Instant::now();
    let c = vd_terrain::seasons::chain::seasonal_climate(
        &body,
        &fine,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    println!(
        "the spin-up: {:?} in {:.0} s",
        state.last_spin,
        clock.elapsed().as_secs_f64()
    );
    for (k, (worst, over, land)) in state.spin_trace.iter().enumerate() {
        println!(
            "  call {:2}: the largest change {:.2} × its allowance, {} cells over it; the land's mean rain {:.0} mm",
            k + 1,
            worst.to_f64(),
            over,
            land.to_f64()
        );
    }
    let mut land: Vec<u32> = (0..c.rain_mm_yr.len())
        .filter(|&i| !ocean[i])
        .map(|i| c.rain_mm_yr[i])
        .collect();
    land.sort_unstable();
    println!(
        "the land's rain median {} mm, under 250 mm {:.1} %; the drag's rounds {} met {}; the mountains' rounds {}",
        land[land.len() / 2],
        100.0 * land.iter().filter(|&&r| r < 250).count() as f64 / land.len() as f64,
        state.last_drag,
        state.last_drag_met,
        state.last_rounds
    );
}

/// ★ THE CLIMATE'S BYTES AND TIME (ruling B159 item 4: the climate's speed, the same bytes): the planet's shard's own call
/// (`vd_terrain::sea_wind::climate_of`, the chain from a cold state with its spin-up) on a stored home-planet world, timed,
/// and a digest of the shipped record's bytes and of the storms' season rows — a speed change must print the same two.
fn climate_digest(art: &str, threads: usize) {
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let a = vd_bins::artifact_file::read(art).expect("the world reads");
    let words = vd_terrain::home::home_solve_words();
    let clock = std::time::Instant::now();
    let (wind, rows) =
        vd_terrain::sea_wind::climate_of(&body, &fine, &words, &a, threads).expect("a wind");
    let secs = clock.elapsed().as_secs_f64();
    // FNV-1a over the bytes: a reading's fingerprint, never a key.
    let fnv = |b: &[u8]| {
        b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
            (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
        })
    };
    println!(
        "the climate on {threads} threads in {secs:.1} s: the record {:016x} ({} bytes, the synoptic scale {} m), the season \
         rows {:016x}",
        fnv(&wind.to_bytes()),
        wind.to_bytes().len(),
        wind.synoptic_m,
        fnv(&rows.to_bytes())
    );
}

/// ★ THE LIFTING CONDENSATION LEVEL, Romps 2017 (J. Atmos. Sci. 74, 3891–3900, eq. 22a and its published code): the height
/// over its start at which air of temperature `t_k` and relative humidity `rh` (over liquid) at pressure `p_pa`, lifted dry,
/// first saturates — exact under the paper's constants (the triple point, the vapour's energy at it, the heat capacities),
/// through the lower branch of Lambert's W.
fn lcl_m(p_pa: f64, t_k: f64, rh: f64, g: f64) -> f64 {
    const T_TRIP: f64 = 273.16;
    const P_TRIP: f64 = 611.65;
    const E0V: f64 = 2.3740e6;
    const R_A: f64 = 287.04;
    const R_V: f64 = 461.0;
    const CV_A: f64 = 719.0;
    const CV_V: f64 = 1418.0;
    const CV_L: f64 = 4119.0;
    let (cp_a, cp_v) = (CV_A + R_A, CV_V + R_V);
    let pv_star = |t: f64| {
        P_TRIP
            * (t / T_TRIP).powf((cp_v - CV_L) / R_V)
            * ((E0V - (CV_V - CV_L) * T_TRIP) / R_V * (1.0 / T_TRIP - 1.0 / t)).exp()
    };
    let rh = rh.clamp(1.0e-3, 1.0);
    let pv = rh * pv_star(t_k);
    let qv = R_A * pv / (R_V * p_pa + (R_A - R_V) * pv);
    let r_m = (1.0 - qv) * R_A + qv * R_V;
    let cp_m = (1.0 - qv) * cp_a + qv * cp_v;
    let a = -(cp_v - CV_L) / R_V + cp_m / r_m;
    let b = -(E0V - (CV_V - CV_L) * T_TRIP) / (R_V * t_k);
    let c = b / a;
    let w = lambert_w_lower(c * rh.powf(1.0 / a) * c.exp());
    cp_m * t_k / g * (1.0 - c / w)
}

/// Lambert's W on its lower branch (`W ≤ −1`) for `x` in [−1/e, 0), by Halley's iteration from the branch's own series.
fn lambert_w_lower(x: f64) -> f64 {
    let x = x.clamp(-1.0 / std::f64::consts::E, -1.0e-300);
    let mut w = if x < -0.25 {
        -1.0 - (2.0 * (1.0 + std::f64::consts::E * x)).max(0.0).sqrt()
    } else {
        let l1 = (-x).ln();
        l1 - (-l1).ln()
    };
    for _ in 0..64 {
        let ew = w.exp();
        let f = w * ew - x;
        let step = f / (ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0));
        if !step.is_finite() {
            break;
        }
        w -= step;
        if step.abs() < 1.0e-12 * w.abs() {
            break;
        }
    }
    w
}

/// ★ THE CLOUDS' HEIGHTS BY THE BOUNDARY LAYER (2026-11-01, the owner: "they all should not start from exactly same height by
/// law"; `docs/investigation/2026-11-01/cloud_heights_by_law.md`): a bulk mixed layer per cell and season on the home planet's
/// climate, every term a published law on the climate's own state —
/// - the surface's fluxes: the sensible heat the available energy less the latent (`H = R_n − G − L·E`), the buoyancy flux
///   `F_θv = H/(ρ c_p) + 0.61·T·E/ρ`;
/// - the free troposphere: the climate's lapse `Γ` (its potential temperature rising `γ = Γ_d − Γ`);
/// - WHERE the air sinks: the divergence `D` of the climate's own surface wind (the cells' and Gill's departures) — where it
///   converges the air rises (deep convection, no capped layer);
/// - HOW FAST it sinks: the radiative–subsidence balance — the free troposphere cooled at the rate the surface's turbulent
///   fluxes heat it on the body's mean (energy conserved), `Q_r = R̄·g/(c_p·p_s)`, sinking at `w_s = Q_r/γ` (the climate's
///   winds diverge about a tenth of Earth's subtropical highs, MEASURED: Lilly's divergence closure put the tops at 2–9 km);
/// - the layer's top by Lilly 1968's mass budget in steady state, the entrainment the subsidence, `w_e = 0.2·F_θv/Δθ` (the
///   entrainment ratio 0.2) with the jump `Δθ = γ·z_i`: `z_i = 0.2·F_θv/Q_r` (beside it the divergence closure
///   `√(0.2·F_θv/(γ·D))`);
/// - the humidity jump at the top: the mixed layer's (the surface air's) less the free troposphere's just above, the column's
///   water (the climate's `r` of its saturated column) less the mixed layer's, decaying over the vapour's scale height;
///   beside it the steady humidity budget's own `Δq = (E/ρ)/w_s`;
/// - the bases' spread: the humidity's variance at the top (Sorbjan 2005, `σ_q² = 0.175·(g_i w*/N_i)²` with the interfacial
///   layer's gradients the jumps over its thickness, Deardorff, Willis & Stockton 1980's 0.2–0.4 of the layer, both ends),
///   turned into height by the dry adiabat's `−d ln q_s/dz = (g/T)(L/(c_p R_v T) − 1/R_d)`.
///
/// Readings by sea and land: each term's quantiles, the regimes' shares (rising, clear — the top under the condensation level —
/// and cloud-topped), the clouds' layer depth, the bases' spread; the stands by season.
fn chain_bl(world: &str, out: &Path, threads: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let a = vd_bins::artifact_file::read(world).expect("the world reads");
    let z: Vec<i32> = a.rows.iter().map(|r| i32::from(r.z_m) * steps).collect();
    let ocean: Vec<bool> = a
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    let sea = vd_terrain::climate::SeaView {
        level: i32::from(a.sea_m) * steps,
        ocean: &ocean,
    };
    let words = vd_terrain::home::home_solve_words();
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&fine, threads);
    let clock = std::time::Instant::now();
    let _ = vd_terrain::seasons::chain::seasonal_climate(
        &body,
        &fine,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    println!("the chain in {:.0} s", clock.elapsed().as_secs_f64());
    let bw = vd_terrain::seasons::balance::balance_words(&body, &words);
    let g = f64::from(body.facts().gravity_mm_s2) / 1000.0;
    let lapse =
        vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8).to_f64();
    // The body's air: `c_p = (7/2)·R/μ` (the climate's own), its gas constant, the dry adiabat.
    // (The charter word's scale, `climate::MU_Q8_KG_MOL`: a 256th of a gram a mole.)
    let mu = f64::from(words.mu_q8.expect("the home planet has air")) * 1.0e-3 / 256.0;
    let r_d = vd_terrain::climate::GAS_CONSTANT_J_MOL_K / mu;
    let c_p = 3.5 * r_d;
    let gamma_d = g / c_p;
    let gamma_theta = gamma_d - lapse;
    const R_V: f64 = 461.5;
    const L: f64 = 2.501e6;
    let eps = r_d / R_V;
    let p_sea = bw.p_surf_pa.to_f64();
    let grid = ClimateGrid::new(
        Gf::from_f64(body.ladder().radius_m()),
        vd_terrain::seasons::chain::CLIMATE_ROWS,
    );
    let share: Vec<f64> = sea_share(&fine, &grid, &ocean)
        .iter()
        .map(|g| g.to_f64())
        .collect();
    let n = grid.len();
    let height: Vec<f64> = state.last_height_m.iter().map(|h| h.to_f64()).collect();
    let rh_balance: Vec<f64> = state.last_rh.iter().map(|h| h.to_f64()).collect();
    let seasons = state.last_season_air.len();
    let area = |c: usize| grid.area[grid.row(c)].to_f64();
    // The atmosphere's radiative cooling on the body's mean: the surface's turbulent fluxes, the year's available energy.
    let (mut sum, mut total) = (0.0, 0.0);
    for air in &state.last_season_air {
        for c in 0..n {
            sum += air.available_w_m2[c].to_f64() * area(c);
            total += area(c);
        }
    }
    let r_bar = sum / total;
    let q_r = r_bar * g / (c_p * p_sea);
    let w_s = q_r / gamma_theta;
    println!(
        "seasons {seasons}, cells {n}; g {g:.3}, c_p {c_p:.0}, R_d {r_d:.1}; the lapse {:.2} K/km, the dry adiabat {:.2} K/km, \
         γ {:.2} K/km; the body's mean available energy {r_bar:.1} W/m²: the free troposphere's cooling {:.2} K/day, its \
         subsidence {:.2} mm/s",
        lapse * 1000.0,
        gamma_d * 1000.0,
        gamma_theta * 1000.0,
        q_r * 86_400.0,
        w_s * 1000.0
    );
    // The saturation vapour pressure over liquid (Romps 2017's, as `lcl_m`).
    let e_sat = |t: f64| -> f64 {
        let (cp_v, cv_l) = (1418.0 + 461.0, 4119.0);
        611.65
            * (t / 273.16).powf((cp_v - cv_l) / 461.0)
            * ((2.3740e6 - (1418.0 - cv_l) * 273.16) / 461.0 * (1.0 / 273.16 - 1.0 / t)).exp()
    };
    #[derive(Clone, Copy, Default)]
    struct Bl {
        h: f64,
        le: f64,
        f_tv: f64,
        z_i: f64,
        z_lcl: f64,
        w_star: f64,
        d_theta: f64,
        q: f64,
        d_q: f64,
        d_q_budget: f64,
        ri: f64,
        sigma_zb: [f64; 2],
        regime: u8,
        div: f64,
        z_rad: f64,
    }
    const RISING: u8 = 0;
    const STABLE: u8 = 1;
    const CLEAR: u8 = 2;
    const CLOUDY: u8 = 3;
    // Each season's divergence of the surface wind per cell, 1/s (centred differences on the latitude–longitude grid).
    let (rows, cols) = (grid.rows, grid.cols);
    let radius = body.ladder().radius_m();
    let d_lat = std::f64::consts::PI / rows as f64;
    let d_lon = std::f64::consts::TAU / cols as f64;
    let divergence: Vec<Vec<f64>> = state
        .last_season_winds
        .iter()
        .map(|w| {
            let u = |c: usize| (w.cell_east[c] + w.dep_east[c]).to_f64();
            let v = |c: usize| (w.cell_north[c] + w.dep_north[c]).to_f64();
            (0..n)
                .map(|c| {
                    let (r, k) = (c / cols, c % cols);
                    let cos = |r: usize| grid.cos_lat[r].to_f64();
                    let du = (u(r * cols + (k + 1) % cols) - u(r * cols + (k + cols - 1) % cols))
                        / (2.0 * radius * cos(r) * d_lon);
                    let (r0, r1) = (r.saturating_sub(1), (r + 1).min(rows - 1));
                    let dv = (v(r1 * cols + k) * cos(r1) - v(r0 * cols + k) * cos(r0))
                        / ((r1 - r0) as f64 * radius * d_lat * cos(r));
                    du + dv
                })
                .collect()
        })
        .collect();
    let at = |s: usize, c: usize| -> Bl {
        let air = &state.last_season_air[s];
        let t0 = air.t_k[c].to_f64();
        let h_g = height[c];
        let t = t0 - lapse * h_g;
        let p = p_sea * (-g * h_g / (r_d * 0.5 * (t0 + t))).exp();
        let rh = rh_balance[c].clamp(1.0e-3, 1.0);
        let e = rh * e_sat(t);
        let q = eps * e / (p - (1.0 - eps) * e);
        let rho = p / (r_d * t * (1.0 + 0.61 * q));
        let avail = air.available_w_m2[c].to_f64();
        let evap = air.evaporation[c].to_f64();
        let le = L * evap;
        let h = avail - le;
        let f_tv = h / (rho * c_p) + 0.61 * t * evap / rho;
        let z_lcl = lcl_m(p, t, rh, g);
        let mut b = Bl {
            h,
            le,
            f_tv,
            z_lcl,
            q,
            ..Bl::default()
        };
        let div = divergence[s][c];
        b.div = div;
        if div <= 0.0 {
            b.regime = RISING;
            return b;
        }
        if f_tv <= 0.0 {
            b.regime = STABLE;
            return b;
        }
        let z_i = 0.2 * f_tv / q_r;
        b.z_rad = (0.2 * f_tv / (gamma_theta * div)).sqrt();
        let theta = t;
        let d_theta = gamma_theta * z_i;
        let w_star = (g / theta * f_tv * z_i).cbrt();
        let ri = g * d_theta * z_i / (theta * w_star * w_star);
        // The free troposphere's humidity just over the top: the column less the mixed layer's, over the vapour's scale
        // height and the air's own.
        let h0 = R_V * t * t / (L * lapse);
        let w_sat = e_sat(t) * h0 / (R_V * t);
        let column = state.last_season_saturation[s][c].to_f64() * w_sat;
        let t_top = t - gamma_d * z_i;
        let p_top = p * (-g * z_i / (r_d * 0.5 * (t + t_top))).exp();
        let rho_top = p_top / (r_d * t_top);
        let h_eff = 1.0 / (1.0 / h0 + g / (r_d * t_top));
        let above = (column - rho * q * z_i).max(0.0);
        let q_top = above / (rho_top * h_eff);
        let d_q = q - q_top;
        let d_q_budget = evap / rho / w_s;
        // The bases' spread at the two ends of the entrainment zone's measured thickness.
        let t_lcl = t - gamma_d * z_lcl;
        let k = (g / t_lcl) * (L / (c_p * R_V * t_lcl) - 1.0 / r_d);
        let sigma_zb = [0.2, 0.4].map(|share| {
            let sigma_q = 0.175_f64.sqrt() * d_q.abs() / (ri * share).sqrt();
            sigma_q / (q * k)
        });
        Bl {
            z_i,
            w_star,
            d_theta,
            d_q,
            d_q_budget,
            ri,
            sigma_zb,
            regime: if z_i > z_lcl { CLOUDY } else { CLEAR },
            ..b
        }
    };
    let all: Vec<Vec<Bl>> = (0..seasons)
        .map(|s| (0..n).map(|c| at(s, c)).collect())
        .collect();
    let sea_cell = |c: usize| share[c] > 0.5;
    let quantiles = |keep: &dyn Fn(usize, &Bl) -> bool, v: &dyn Fn(&Bl) -> f64| -> Vec<f64> {
        let mut xs: Vec<(f64, f64)> = Vec::new();
        for season in &all {
            for (c, b) in season.iter().enumerate() {
                if keep(c, b) {
                    xs.push((v(b), area(c)));
                }
            }
        }
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = xs.iter().map(|x| x.1).sum();
        [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * total {
                        return (x * 100.0).round() / 100.0;
                    }
                }
                xs.last().map_or(0.0, |x| x.0)
            })
            .collect()
    };
    for (name, surface) in [("sea", true), ("land", false)] {
        let on = |c: usize| sea_cell(c) == surface;
        let mut shares = [0.0; 4];
        let mut whole = 0.0;
        for season in &all {
            for (c, b) in season.iter().enumerate() {
                if on(c) {
                    shares[b.regime as usize] += area(c);
                    whole += area(c);
                }
            }
        }
        println!(
            "{name}: rising {:.0} %, stable {:.0} %, clear (the top under the condensation level) {:.0} %, cloud-topped {:.0} %",
            100.0 * shares[0] / whole,
            100.0 * shares[1] / whole,
            100.0 * shares[2] / whole,
            100.0 * shares[3] / whole
        );
        let all_on = |c: usize, _: &Bl| on(c);
        let capped = |c: usize, b: &Bl| on(c) && b.regime >= CLEAR;
        let cloudy = |c: usize, b: &Bl| on(c) && b.regime == CLOUDY;
        println!("  quantiles 5/25/50/75/95 %:");
        println!(
            "    sensible heat, W/m²      {:?}",
            quantiles(&all_on, &|b| b.h)
        );
        println!(
            "    latent heat, W/m²        {:?}",
            quantiles(&all_on, &|b| b.le)
        );
        println!(
            "    buoyancy flux, mK m/s    {:?}",
            quantiles(&all_on, &|b| b.f_tv * 1000.0)
        );
        println!(
            "    the condensation level, m {:?}",
            quantiles(&all_on, &|b| b.z_lcl)
        );
        println!(
            "    divergence, 1e-6/s       {:?}",
            quantiles(&all_on, &|b| b.div * 1.0e6)
        );
        println!(
            "    [capped] the top z_i, m  {:?}",
            quantiles(&capped, &|b| b.z_i)
        );
        println!(
            "    [capped] the divergence closure's top, m {:?}",
            quantiles(&capped, &|b| b.z_rad)
        );
        println!(
            "    [capped] w*, m/s         {:?}",
            quantiles(&capped, &|b| b.w_star)
        );
        println!(
            "    [capped] Δθ, K           {:?}",
            quantiles(&capped, &|b| b.d_theta)
        );
        println!(
            "    [capped] Ri*             {:?}",
            quantiles(&capped, &|b| b.ri)
        );
        println!(
            "    [capped] q, g/kg         {:?}",
            quantiles(&capped, &|b| b.q * 1000.0)
        );
        println!(
            "    [capped] Δq column, g/kg {:?}",
            quantiles(&capped, &|b| b.d_q * 1000.0)
        );
        println!(
            "    [capped] Δq budget, g/kg {:?}",
            quantiles(&capped, &|b| b.d_q_budget * 1000.0)
        );
        println!(
            "    [cloudy] the layer's depth z_i − z_lcl, m {:?}",
            quantiles(&cloudy, &|b| b.z_i - b.z_lcl)
        );
        println!(
            "    [cloudy] the bases' spread σ, m (δ 0.2 z_i) {:?}",
            quantiles(&cloudy, &|b| b.sigma_zb[0])
        );
        println!(
            "    [cloudy] the bases' spread σ, m (δ 0.4 z_i) {:?}",
            quantiles(&cloudy, &|b| b.sigma_zb[1])
        );
    }
    let cell_at = |lat: f64, lon: f64| -> usize {
        let r = (((lat + 90.0) / 180.0 * grid.rows as f64) as usize).min(grid.rows - 1);
        let col = ((lon.rem_euclid(360.0) / 360.0 * grid.cols as f64) as usize).min(grid.cols - 1);
        r * grid.cols + col
    };
    for (name, p) in [
        (
            "the owner's s2 view",
            [4009284.5_f64, -2667051.0, -4137118.4],
        ),
        ("the login spawn", [4016969.72, -2658754.69, -4137323.17]),
        ("the 600 m stand", [-1134846.62, -3158715.17, -5385940.05]),
    ] {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let lat = (p[2] / r).asin().to_degrees();
        let lon = p[1].atan2(p[0]).to_degrees();
        let c = cell_at(lat, lon);
        println!(
            "{name} ({lat:.2}°, {lon:.2}°): ground {:.0} m, sea share {:.2}",
            height[c], share[c]
        );
        for (s, season) in all.iter().enumerate() {
            let b = &season[c];
            println!(
                "  season {s:2}: regime {} D {:.2}e-6/s H {:.0} LE {:.0} W/m²; lcl {:.0} m, z_i {:.0} m (by D {:.0}), Δθ \
                 {:.1} K, Δq {:.1} (budget {:.1}) g/kg, Ri* {:.0}, σ {:.0}–{:.0} m",
                ["rising", "stable", "clear", "cloudy"][b.regime as usize],
                b.div * 1.0e6,
                b.h,
                b.le,
                b.z_lcl,
                b.z_i,
                b.z_rad,
                b.d_theta,
                b.d_q * 1000.0,
                b.d_q_budget * 1000.0,
                b.ri,
                b.sigma_zb[1],
                b.sigma_zb[0]
            );
        }
    }
    // ★ THE RISING AIR'S CLOUD TOPS: an entraining parcel from the condensation level (Neggers, Siebesma & Jonker 2002, JAS 59,
    // 1655: `dw/dz = B/w − εw`, `ε = η/(τ_c·w)` — τ_c 300 s an Earth LES number, η 0.9 BOMEX … 1.2 SCMS, both ends), its moist
    // static energy and its water mixed toward the environment's at that rate (each step by the exact exponential), saturated
    // over the level (the temperature from the energy by Newton's steps), its buoyancy with its vapour and its liquid's weight
    // (no ice: the fusion's heat registered). The environment: the mixed layer up to the mean parcel's condensation level
    // (dry adiabatic, the surface air's water — the convective regimes' own subcloud layer), the climate's lapse over it with
    // the column's water less the mixed layer's over the vapour's scale height (held under saturation; a lapse from the ground
    // itself left every parcel ~5 K colder than its air at its level, MEASURED). The parcel starts with the surface air's water at the
    // subcloud layer's convective velocity (the layer as deep as the level, the convective regimes' own closure); the top where
    // its rise ends; beside it the top of a parcel a gram a kilogram moister (the moist parcels rise higher).
    let q_sat = |t: f64, p: f64| -> f64 {
        let e = e_sat(t).min(0.5 * p);
        eps * e / (p - (1.0 - eps) * e)
    };
    const TAU_C: f64 = 300.0;
    const DZ: f64 = 25.0;
    const CEILING: f64 = 20_000.0;
    let parcel_top = |s: usize, c: usize, eta: f64, extra_q: f64| -> Option<(f64, f64)> {
        let air = &state.last_season_air[s];
        let t0 = air.t_k[c].to_f64();
        let h_g = height[c];
        let t_s = t0 - lapse * h_g;
        let p_s = p_sea * (-g * h_g / (r_d * 0.5 * (t0 + t_s))).exp();
        let rh = rh_balance[c].clamp(1.0e-3, 1.0);
        let e = rh * e_sat(t_s);
        let q_mean = eps * e / (p_s - (1.0 - eps) * e);
        let q_s = q_mean + extra_q;
        let rh_parcel = (q_s / q_sat(t_s, p_s)).min(1.0);
        let z_lcl = lcl_m(p_s, t_s, rh_parcel, g);
        // The mixed layer's top: the mean parcel's level.
        let z_ml = lcl_m(p_s, t_s, rh, g);
        let rho_s = p_s / (r_d * t_s);
        let evap = air.evaporation[c].to_f64();
        let avail = air.available_w_m2[c].to_f64();
        let f_tv = (avail - L * evap) / (rho_s * c_p) + 0.61 * t_s * evap / rho_s;
        let w0 = (g / t_s * f_tv.max(0.0) * z_lcl).cbrt();
        // The environment over the ground at height z.
        let h0 = R_V * t_s * t_s / (L * lapse);
        let w_sat = e_sat(t_s) * h0 / (R_V * t_s);
        let column = state.last_season_saturation[s][c].to_f64() * w_sat;
        let t_ml = t_s - gamma_d * z_ml;
        let p_ml = p_s * (t_ml / t_s).powf(g / (r_d * gamma_d));
        let rho_ml = p_ml / (r_d * t_ml);
        let h_eff = 1.0 / (1.0 / h0 + g / (r_d * t_ml));
        let q_top = (column - rho_s * q_mean * z_ml).max(0.0) / (rho_ml * h_eff);
        let env = |z: f64| -> (f64, f64, f64) {
            if z <= z_ml {
                let t = t_s - gamma_d * z;
                return (t, p_s * (t / t_s).powf(g / (r_d * gamma_d)), q_mean);
            }
            let t = t_ml - lapse * (z - z_ml);
            let p = p_ml * (t / t_ml).powf(g / (r_d * lapse));
            let q = (q_top * (-(z - z_ml) / h0).exp()).min(q_sat(t, p));
            (t, p, q)
        };
        let t_lcl = t_s - gamma_d * z_lcl;
        let mut h_p = c_p * t_lcl + g * z_lcl + L * q_s;
        let mut q_t = q_s;
        let mut w2 = w0 * w0;
        let mut z = z_lcl;
        let mut t_p = t_lcl;
        while z < CEILING {
            z += DZ;
            let (t_e, p_e, q_e) = env(z);
            if t_e < 150.0 {
                return Some((z, z_lcl));
            }
            let w = w2.max(0.0).sqrt().max(1.0e-3);
            let mix = (-eta * DZ / (TAU_C * w)).exp();
            let h_e = c_p * t_e + g * z + L * q_e;
            h_p = h_e + (h_p - h_e) * mix;
            q_t = q_e + (q_t - q_e) * mix;
            // The parcel's temperature: saturated if its water passes saturation at the energy's temperature.
            let dry = (h_p - g * z - L * q_t) / c_p;
            let (t_new, q_v) = if q_t > q_sat(dry, p_e) {
                let mut t = t_p;
                for _ in 0..6 {
                    let qs = q_sat(t, p_e);
                    let f = c_p * t + L * qs - (h_p - g * z);
                    let df = c_p + L * qs * L / (R_V * t * t);
                    t -= f / df;
                }
                (t, q_sat(t, p_e))
            } else {
                (dry, q_t)
            };
            t_p = t_new;
            let q_l = (q_t - q_v).max(0.0);
            let tv_p = t_p * (1.0 + 0.61 * q_v - q_l);
            let tv_e = t_e * (1.0 + 0.61 * q_e);
            let b = g * (tv_p - tv_e) / tv_e;
            w2 += 2.0 * (b - eta / TAU_C * w) * DZ;
            if w2 <= 0.0 {
                return Some((z, z_lcl));
            }
        }
        Some((CEILING, z_lcl))
    };
    let mut rising: Vec<(usize, usize)> = Vec::new();
    for (s, season) in all.iter().enumerate() {
        for (c, b) in season.iter().enumerate() {
            if b.regime == RISING {
                rising.push((s, c));
            }
        }
    }
    // (s, c, the tops at η 0.9 and 1.2, the moister parcel's at η 0.9, the level, the freezing level)
    type Top = (usize, usize, f64, f64, f64, f64, f64);
    let tops: Vec<Top> = rising
        .iter()
        .map(|&(s, c)| {
            let (lo, lcl) = parcel_top(s, c, 0.9, 0.0).unwrap_or((0.0, 0.0));
            let (hi, _) = parcel_top(s, c, 1.2, 0.0).unwrap_or((0.0, 0.0));
            let (moist, _) = parcel_top(s, c, 0.9, 1.0e-3).unwrap_or((0.0, 0.0));
            let t_s = state.last_season_air[s].t_k[c].to_f64() - lapse * height[c];
            let freezing = ((t_s - 273.15) / lapse).max(0.0);
            (s, c, lo, hi, moist, lcl, freezing)
        })
        .collect();
    let q5 = |keep: &dyn Fn(usize) -> bool, v: &dyn Fn(&Top) -> f64| -> Vec<f64> {
        let mut xs: Vec<(f64, f64)> = tops
            .iter()
            .filter(|t| keep(t.1))
            .map(|t| (v(t), area(t.1)))
            .collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = xs.iter().map(|x| x.1).sum();
        [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * total {
                        return x.round();
                    }
                }
                xs.last().map_or(0.0, |x| x.0)
            })
            .collect()
    };
    for (name, surface) in [("sea", true), ("land", false)] {
        let on = |c: usize| sea_cell(c) == surface;
        let n_on = tops.iter().filter(|t| on(t.1)).count().max(1);
        let ceiling = tops.iter().filter(|t| on(t.1) && t.2 >= CEILING).count();
        let tall = tops.iter().filter(|t| on(t.1) && t.2 >= 15_000.0).count();
        println!(
            "{name}, the rising air's parcels ({n_on}): quantiles 5/25/50/75/95 % — the top over the ground, m: η 0.9 {:?}, η 1.2 \
             {:?}; the cloud's depth (η 0.9) {:?}; a gram a kilogram moister rises {:?} m higher; the freezing level {:?}; past \
             15 km {:.0} %, at the 20 km ceiling {:.0} %",
            q5(&on, &|t| t.2),
            q5(&on, &|t| t.3),
            q5(&on, &|t| t.2 - t.5),
            q5(&on, &|t| t.4 - t.2),
            q5(&on, &|t| t.6),
            100.0 * tall as f64 / n_on as f64,
            100.0 * ceiling as f64 / n_on as f64
        );
    }
    for (name, p) in [
        (
            "the owner's s2 view",
            [4009284.5_f64, -2667051.0, -4137118.4],
        ),
        ("the 600 m stand", [-1134846.62, -3158715.17, -5385940.05]),
    ] {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let lat = (p[2] / r).asin().to_degrees();
        let lon = p[1].atan2(p[0]).to_degrees();
        let c = cell_at(lat, lon);
        let lines: Vec<String> = tops
            .iter()
            .filter(|t| t.1 == c)
            .map(|t| {
                format!(
                    "s{} lcl {:.0} top {:.0}/{:.0} (+{:.0} moist)",
                    t.0,
                    t.5,
                    t.2,
                    t.3,
                    t.4 - t.2
                )
            })
            .collect();
        println!("{name}, rising seasons: {}", lines.join("; "));
    }
    // ★ THE SHIPPED LAW (ruling B162, `vd_terrain::seasons::cloud_heights::columns`, the record's version 9) at the stands.
    let ([spread, depth, top_spread], _) =
        vd_terrain::seasons::cloud_heights::columns(&body, &words, &fine, &state, threads);
    // The shipped columns' quantiles over every season, where the climate holds cloud (its cover over a tenth), by surface.
    for (name, surface) in [("sea", true), ("land", false)] {
        let pick = |v: &[u16]| -> Vec<f64> {
            let mut xs: Vec<(f64, f64)> = (0..seasons * n)
                .filter(|&i| {
                    let (s, c) = (i / n, i % n);
                    sea_cell(c) == surface
                        && vd_terrain::seasons::cover::convective_cover(
                            state.last_season_air[s].rain[c],
                        )
                        .to_f64()
                            > 0.1
                })
                .map(|i| (f64::from(v[i]), area(i % n)))
                .collect();
            xs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let total: f64 = xs.iter().map(|x| x.1).sum();
            [0.05, 0.25, 0.5, 0.75, 0.95]
                .iter()
                .map(|q| {
                    let mut acc = 0.0;
                    for &(x, w) in &xs {
                        acc += w;
                        if acc >= q * total {
                            return x;
                        }
                    }
                    xs.last().map_or(0.0, |x| x.0)
                })
                .collect()
        };
        println!(
            "THE SHIPPED COLUMNS, {name}, cloudy seasons, quantiles 5/25/50/75/95 %: the bases' spread {:?} m, the depth {:?} m, \
             the tops' spread {:?} m",
            pick(&spread),
            pick(&depth),
            pick(&top_spread)
        );
    }
    for (name, p) in [
        (
            "the owner's s2 view",
            [4009284.5_f64, -2667051.0, -4137118.4],
        ),
        ("the 600 m stand", [-1134846.62, -3158715.17, -5385940.05]),
    ] {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let c = cell_at(
            (p[2] / r).asin().to_degrees(),
            p[1].atan2(p[0]).to_degrees(),
        );
        let row: Vec<String> = (0..seasons)
            .map(|s| {
                let b = &all[s][c];
                format!(
                    "s{s} {} σ{} d{} t{} (Δq col {:.1})",
                    ["R", "S", "C", "K"][b.regime as usize],
                    spread[s * n + c],
                    depth[s * n + c],
                    top_spread[s * n + c],
                    b.d_q * 1000.0
                )
            })
            .collect();
        println!("{name}, the shipped columns: {}", row.join("; "));
    }
    let _ = out;
}

/// ★ THE CLOUDS' BASE BY THE LIFTING CONDENSATION LEVEL (2026-10-31, the owner: "are you sure that the height of the clouds
/// is enough"): each season's surface air of the home planet's climate, at each cell's ground (the sea-level temperature
/// less the lapse over the ground's height), lifted dry to its condensation level by Romps 2017 — under the column's
/// saturation (the vapour's own `r`, C1) and under the energy balance's surface humidity (the sea's named 0.8 times the
/// land's wetness): the two humidities ruling B135 found apart. Readings: the base over the ground by sea and land, the
/// seasons' spread, the zonal means, the base over the sea's level, the stands; maps of both.
fn chain_lcl(world: &str, out: &Path, threads: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let a = vd_bins::artifact_file::read(world).expect("the world reads");
    let z: Vec<i32> = a.rows.iter().map(|r| i32::from(r.z_m) * steps).collect();
    let ocean: Vec<bool> = a
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    let sea = vd_terrain::climate::SeaView {
        level: i32::from(a.sea_m) * steps,
        ocean: &ocean,
    };
    let words = vd_terrain::home::home_solve_words();
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&fine, threads);
    let clock = std::time::Instant::now();
    let _ = vd_terrain::seasons::chain::seasonal_climate(
        &body,
        &fine,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    println!("the chain in {:.0} s", clock.elapsed().as_secs_f64());
    let bw = vd_terrain::seasons::balance::balance_words(&body, &words);
    let g = f64::from(body.facts().gravity_mm_s2) / 1000.0;
    let lapse =
        vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8).to_f64();
    let p_sea = bw.p_surf_pa.to_f64();
    let grid = ClimateGrid::new(
        Gf::from_f64(body.ladder().radius_m()),
        vd_terrain::seasons::chain::CLIMATE_ROWS,
    );
    let share: Vec<f64> = sea_share(&fine, &grid, &ocean)
        .iter()
        .map(|g| g.to_f64())
        .collect();
    let n = grid.len();
    let height: Vec<f64> = state.last_height_m.iter().map(|h| h.to_f64()).collect();
    let rh_balance: Vec<f64> = state.last_rh.iter().map(|h| h.to_f64()).collect();
    let seasons = state.last_season_air.len();
    println!(
        "seasons {seasons}, cells {n}; g {g:.3} m/s², the lapse {:.2} K/km, the sea's pressure {:.0} Pa",
        lapse * 1000.0,
        p_sea
    );
    // Each season's base over the ground under each humidity.
    let base = |s: usize, c: usize, rh: f64| -> f64 {
        let t0 = state.last_season_air[s].t_k[c].to_f64();
        let h = height[c];
        let t = t0 - lapse * h;
        let p = p_sea * (-g * h / (287.04 * 0.5 * (t0 + t))).exp();
        lcl_m(p, t, rh, g)
    };
    let by_r: Vec<Vec<f64>> = (0..seasons)
        .map(|s| {
            (0..n)
                .map(|c| base(s, c, state.last_season_saturation[s][c].to_f64()))
                .collect()
        })
        .collect();
    let by_rh: Vec<Vec<f64>> = (0..seasons)
        .map(|s| (0..n).map(|c| base(s, c, rh_balance[c])).collect())
        .collect();
    let year = |v: &[Vec<f64>]| -> Vec<f64> {
        (0..n)
            .map(|c| v.iter().map(|s| s[c]).sum::<f64>() / seasons as f64)
            .collect()
    };
    let (year_r, year_rh) = (year(&by_r), year(&by_rh));
    let area = |c: usize| grid.area[grid.row(c)].to_f64();
    let quantiles = |v: &[f64], keep: &dyn Fn(usize) -> bool| -> Vec<f64> {
        let mut xs: Vec<(f64, f64)> = (0..n)
            .filter(|&c| keep(c))
            .map(|c| (v[c], area(c)))
            .collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = xs.iter().map(|x| x.1).sum();
        [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * total {
                        return x.round();
                    }
                }
                xs.last().map_or(0.0, |x| x.0)
            })
            .collect()
    };
    let sea_cell = |c: usize| share[c] > 0.5;
    let land_cell = |c: usize| share[c] <= 0.5;
    let r_year: Vec<f64> = (0..n)
        .map(|c| {
            state
                .last_season_saturation
                .iter()
                .map(|s| s[c].to_f64())
                .sum::<f64>()
                / seasons as f64
        })
        .collect();
    println!(
        "the humidities, quantiles 5/25/50/75/95 %: the column's r — sea {:?}, land {:?}; the balance's rh — sea {:?}, land {:?}",
        quantiles(
            &r_year.iter().map(|x| x * 1000.0).collect::<Vec<_>>(),
            &sea_cell
        ),
        quantiles(
            &r_year.iter().map(|x| x * 1000.0).collect::<Vec<_>>(),
            &land_cell
        ),
        quantiles(
            &rh_balance.iter().map(|x| x * 1000.0).collect::<Vec<_>>(),
            &sea_cell
        ),
        quantiles(
            &rh_balance.iter().map(|x| x * 1000.0).collect::<Vec<_>>(),
            &land_cell
        ),
    );
    for (name, y, all) in [
        ("the column's r", &year_r, &by_r),
        ("the balance's rh", &year_rh, &by_rh),
    ] {
        let spread: Vec<f64> = (0..n)
            .map(|c| {
                let (lo, hi) = all.iter().fold((f64::MAX, f64::MIN), |(lo, hi), s| {
                    (lo.min(s[c]), hi.max(s[c]))
                });
                hi - lo
            })
            .collect();
        let asl: Vec<f64> = (0..n).map(|c| y[c] + height[c]).collect();
        println!(
            "THE BASE OVER THE GROUND under {name}, m, quantiles 5/25/50/75/95 %: sea {:?}, land {:?}; the seasons' spread: \
             sea {:?}, land {:?}; over the sea's level on land {:?}",
            quantiles(y, &sea_cell),
            quantiles(y, &land_cell),
            quantiles(&spread, &sea_cell),
            quantiles(&spread, &land_cell),
            quantiles(&asl, &land_cell),
        );
        for band in 0..18 {
            let (lo, hi) = (
                -90.0 + 10.0 * f64::from(band),
                -80.0 + 10.0 * f64::from(band),
            );
            let (mut ss, mut ws, mut sl, mut wl) = (0.0, 0.0, 0.0, 0.0);
            for c in 0..n {
                let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
                if lat >= lo && lat < hi {
                    if sea_cell(c) {
                        ss += y[c] * area(c);
                        ws += area(c);
                    } else {
                        sl += y[c] * area(c);
                        wl += area(c);
                    }
                }
            }
            println!(
                "  {lo:>4}..{hi:>4}°: sea {:>6.0} m, land {:>6.0} m",
                if ws > 0.0 { ss / ws } else { f64::NAN },
                if wl > 0.0 { sl / wl } else { f64::NAN }
            );
        }
    }
    let cell_at = |lat: f64, lon: f64| -> usize {
        let r = (((lat + 90.0) / 180.0 * grid.rows as f64) as usize).min(grid.rows - 1);
        let col = ((lon.rem_euclid(360.0) / 360.0 * grid.cols as f64) as usize).min(grid.cols - 1);
        r * grid.cols + col
    };
    // The stands (planet-frame eyes): the owner's last view, the login spawn, the 600 m stand.
    for (name, p) in [
        (
            "the owner's view",
            [3928688.24_f64, -2745191.34, -4159988.40],
        ),
        ("the login spawn", [4016969.72, -2658754.69, -4137323.17]),
        ("the 600 m stand", [-1134846.62, -3158715.17, -5385940.05]),
    ] {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let lat = (p[2] / r).asin().to_degrees();
        let lon = p[1].atan2(p[0]).to_degrees();
        let c = cell_at(lat, lon);
        println!(
            "{name} ({lat:.2}°, {lon:.2}°): the cell's ground {:.0} m, sea share {:.2}; r {:.3}, rh {:.3}; the base over the \
             ground {:.0} m (r) / {:.0} m (rh), by season (r) {:?}",
            height[c],
            share[c],
            r_year[c],
            rh_balance[c],
            year_r[c],
            year_rh[c],
            by_r.iter().map(|s| s[c].round()).collect::<Vec<_>>()
        );
    }
    let colour = |x: f64| -> [u8; 3] {
        let land = x >= 1.0e6;
        let v = ((x - if land { 1.0e6 } else { 0.0 }) / 3000.0).clamp(0.0, 1.0);
        // The base from white (at the ground) to dark (3 km and over); the land warm, the sea cool.
        let (lo, hi) = if land {
            ([250.0, 240.0, 220.0], [90.0, 50.0, 20.0])
        } else {
            ([230.0, 240.0, 250.0], [20.0, 40.0, 110.0])
        };
        std::array::from_fn(|i| (lo[i] + (hi[i] - lo[i]) * v).round() as u8)
    };
    for (file, y) in [("home_lcl_r.png", &year_r), ("home_lcl_rh.png", &year_rh)] {
        map_png(
            &out.join(file),
            &|lat, lon| {
                let c = cell_at(lat, lon);
                y[c] + if land_cell(c) { 1.0e6 } else { 0.0 }
            },
            &colour,
        );
    }
}

/// ★ THE SEA'S WIND by season and part (the mode `chain-winds`).
/// The RH_c values the cover is read at (C1's reading): Wang et al. 2022's refit of Quaas 2012's form at 850 hPa in the
/// inner tropics and the subtropics (the two zones whose coefficients read cleanly), and the classic ECHAM profile's value
/// there (Lohmann & Roeckner 1996).
const COVER_RH_C: [f64; 3] = [0.556, 0.654, 0.816];

/// ★ THE MOISTURE TRANSFER COEFFICIENT (the Dalton number) at 10 m over the sea in neutral air, Large & Pond 1982 (J. Phys.
/// Oceanogr. 12, 464–482): a named Earth calibration for the bulk law's reading (B134).
const DALTON: f64 = 1.15e-3;

/// ★ C1'S MEASUREMENT: the column saturation of the home planet's climate and the cover the Sundqvist law gives it.
fn chain_cover(world: &str, out: &Path, threads: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let a = vd_bins::artifact_file::read(world).expect("the world reads");
    let z: Vec<i32> = a.rows.iter().map(|r| i32::from(r.z_m) * steps).collect();
    let ocean: Vec<bool> = a
        .rows
        .iter()
        .map(|r| {
            (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                & vd_terrain::solve::FACIES_SEA
                != 0
        })
        .collect();
    let sea = vd_terrain::climate::SeaView {
        level: i32::from(a.sea_m) * steps,
        ocean: &ocean,
    };
    let words = vd_terrain::home::home_solve_words();
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&fine, threads);
    let clock = std::time::Instant::now();
    let _ = vd_terrain::seasons::chain::seasonal_climate(
        &body,
        &fine,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    println!(
        "the chain in {:.0} s, the spin-up {:?}",
        clock.elapsed().as_secs_f64(),
        state.last_spin
    );
    let grid = ClimateGrid::new(
        Gf::from_f64(body.ladder().radius_m()),
        vd_terrain::seasons::chain::CLIMATE_ROWS,
    );
    let share: Vec<f64> = sea_share(&fine, &grid, &ocean)
        .iter()
        .map(|g| g.to_f64())
        .collect();
    let seasons = &state.last_season_saturation;
    let n = grid.len();
    let year: Vec<f64> = (0..n)
        .map(|c| seasons.iter().map(|s| s[c].to_f64()).sum::<f64>() / seasons.len() as f64)
        .collect();
    let spread: Vec<f64> = (0..n)
        .map(|c| {
            let (lo, hi) = seasons.iter().fold((f64::MAX, f64::MIN), |(lo, hi), s| {
                (lo.min(s[c].to_f64()), hi.max(s[c].to_f64()))
            });
            hi - lo
        })
        .collect();
    let area = |c: usize| grid.area[grid.row(c)].to_f64();
    // Area-weighted quantiles of a reading over the cells `keep` holds.
    let quantiles = |v: &[f64], keep: &dyn Fn(usize) -> bool| -> Vec<f64> {
        let mut xs: Vec<(f64, f64)> = (0..n)
            .filter(|&c| keep(c))
            .map(|c| (v[c], area(c)))
            .collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = xs.iter().map(|x| x.1).sum();
        [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * total {
                        return x;
                    }
                }
                xs.last().map_or(0.0, |x| x.0)
            })
            .collect()
    };
    let sea_cell = |c: usize| share[c] > 0.5;
    let land_cell = |c: usize| share[c] <= 0.5;
    println!(
        "seasons {}; the year's column saturation, quantiles 5/25/50/75/95 %: sea {:.3?}, land {:.3?}; the seasons' spread: \
         sea {:.3?}, land {:.3?}",
        seasons.len(),
        quantiles(&year, &sea_cell),
        quantiles(&year, &land_cell),
        quantiles(&spread, &sea_cell),
        quantiles(&spread, &land_cell)
    );
    // The zonal mean by 10° bands.
    for band in 0..18 {
        let (lo, hi) = (
            -90.0 + 10.0 * f64::from(band),
            -80.0 + 10.0 * f64::from(band),
        );
        let (mut sum, mut w) = (0.0, 0.0);
        for c in 0..n {
            let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
            if lat >= lo && lat < hi {
                sum += year[c] * area(c);
                w += area(c);
            }
        }
        println!("  {lo:>4}..{hi:>4}°: r {:.3}", sum / w.max(1e-9));
    }
    let cell_at = |lat: f64, lon: f64| -> usize {
        let r = (((lat + 90.0) / 180.0 * grid.rows as f64) as usize).min(grid.rows - 1);
        let col = ((lon / 360.0 * grid.cols as f64) as usize).min(grid.cols - 1);
        r * grid.cols + col
    };
    let grey = |x: f64| {
        let v = (x.clamp(0.0, 1.0) * 255.0).round() as u8;
        [v, v, v]
    };
    map_png(
        &out.join("home_saturation.png"),
        &|lat, lon| year[cell_at(lat, lon)],
        &grey,
    );
    // The coast as a faint line on the cover maps: the land share's half.
    for rh_c in COVER_RH_C {
        let cover: Vec<f64> = (0..n)
            .map(|c| {
                seasons
                    .iter()
                    .map(|s| {
                        let r = s[c].to_f64();
                        if r > rh_c {
                            1.0 - ((1.0 - r) / (1.0 - rh_c)).max(0.0).sqrt()
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
                    / seasons.len() as f64
            })
            .collect();
        let mean = |keep: &dyn Fn(usize) -> bool| {
            let (mut s, mut w) = (0.0, 0.0);
            for c in (0..n).filter(|&c| keep(c)) {
                s += cover[c] * area(c);
                w += area(c);
            }
            s / w.max(1e-9)
        };
        println!(
            "RH_c {rh_c:.3}: the year's cover, mean {:.3} (sea {:.3}, land {:.3}); quantiles over all {:.3?}",
            mean(&|_| true),
            mean(&sea_cell),
            mean(&land_cell),
            quantiles(&cover, &|_| true)
        );
        map_png(
            &out.join(format!("home_cover_{rh_c:.3}.png")),
            &|lat, lon| {
                let c = cell_at(lat, lon);
                cover[c] + if share[c] <= 0.5 { 1000.0 } else { 0.0 }
            },
            &|x| {
                let land = x >= 1000.0;
                let v = (x - if land { 1000.0 } else { 0.0 }).clamp(0.0, 1.0);
                // The cover white over the ground: the sea dark blue, the land brown.
                let base = if land {
                    [110.0, 85.0, 60.0]
                } else {
                    [20.0, 40.0, 80.0]
                };
                base.map(|b| (b + (255.0 - b) * v).round() as u8)
            },
        );
    }
    // ★ THE CONVECTIVE COVER (WP3, measured first): Slingo 1987's law as the GFDL and PlaSim/ExoPlaSim codes state it,
    // `C = 0.245 + 0.125·ln P` (P the rain, mm/day), nought below its own zero (0.14 mm/day) and at most 0.8 (the law's
    // stated ceiling) — on each season's mean rain per cell (the law was fitted to instantaneous rain: a reading).
    let convective = |rain_kg_m2_s: f64| -> f64 {
        let p = rain_kg_m2_s * 86_400.0;
        if p <= (-0.245f64 / 0.125).exp() {
            0.0
        } else {
            (0.245 + 0.125 * p.ln()).min(0.8)
        }
    };
    let conv_seasons: Vec<Vec<f64>> = state
        .last_season_air
        .iter()
        .map(|air| (0..n).map(|c| convective(air.rain[c].to_f64())).collect())
        .collect();
    let conv_year: Vec<f64> = (0..n)
        .map(|c| conv_seasons.iter().map(|s| s[c]).sum::<f64>() / conv_seasons.len() as f64)
        .collect();
    let mean_of = |v: &[f64], keep: &dyn Fn(usize) -> bool| {
        let (mut s, mut w) = (0.0, 0.0);
        for c in (0..n).filter(|&c| keep(c)) {
            s += v[c] * area(c);
            w += area(c);
        }
        s / w.max(1e-9)
    };
    println!(
        "THE CONVECTIVE COVER (Slingo/PlaSim on each season's rain): the year's mean {:.3} (sea {:.3}, land {:.3}); quantiles {:.3?}",
        mean_of(&conv_year, &|_| true),
        mean_of(&conv_year, &sea_cell),
        mean_of(&conv_year, &land_cell),
        quantiles(&conv_year, &|_| true)
    );
    for band in 0..18 {
        let (lo, hi) = (
            -90.0 + 10.0 * f64::from(band),
            -80.0 + 10.0 * f64::from(band),
        );
        let (mut s, mut w, mut sr) = (0.0, 0.0, 0.0);
        for c in 0..n {
            let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
            if lat >= lo && lat < hi {
                s += conv_year[c] * area(c);
                sr += state
                    .last_season_air
                    .iter()
                    .map(|a| a.rain[c].to_f64() * 86_400.0)
                    .sum::<f64>()
                    / state.last_season_air.len() as f64
                    * area(c);
                w += area(c);
            }
        }
        println!(
            "  {lo:>4}..{hi:>4}°: convective cover {:.3}, rain {:.2} mm/day",
            s / w.max(1e-9),
            sr / w.max(1e-9)
        );
    }
    let cover_map = |path: &std::path::Path, v: &[f64]| {
        map_png(
            path,
            &|lat, lon| {
                let c = cell_at(lat, lon);
                v[c] + if share[c] <= 0.5 { 1000.0 } else { 0.0 }
            },
            &|x| {
                let land = x >= 1000.0;
                let v = (x - if land { 1000.0 } else { 0.0 }).clamp(0.0, 1.0);
                let base = if land {
                    [110.0, 85.0, 60.0]
                } else {
                    [20.0, 40.0, 80.0]
                };
                base.map(|b| (b + (255.0 - b) * v).round() as u8)
            },
        );
    };
    cover_map(&out.join("home_cover_convective_year.png"), &conv_year);
    for m in [0usize, 4, 8, 12] {
        if let Some(season) = conv_seasons.get(m) {
            cover_map(
                &out.join(format!("home_cover_convective_s{m:02}.png")),
                season,
            );
        }
    }
    // ★ THE STRATOCUMULUS (WP3, measured first): Wood & Bretherton 2006's `CF = 0.14 + 0.060·EIS` over the sea, EIS =
    // LTS − Γm(850)·(z700 − LCL) (their eqs 4–6), "700 hPa" as 0.7 of the body's surface pressure (Earth's practice as a share).
    // THE FREE TROPOSPHERE by the climate's own quasi-equilibrium: inside the overturning cells its moist energy is the
    // cells' `h_T` (the row's gross moist stability plus its moist energy), the 700 level's temperature the one whose
    // saturated moist energy is `h_T` (the weak-temperature-gradient balance); in the eddy belts the local lapse (the
    // climate's own); the two weighed by the row's cells' share. The LCL of the sea's air at the climate's own SEA_RH.
    let bw = vd_terrain::seasons::balance::balance_words(&body, &words);
    let p = bw.p_surf_pa.to_f64();
    let eps = bw.eps.to_f64();
    let r_air = eps * vd_terrain::seasons::vapour::R_VAPOUR;
    let airs = &state.last_season_air;
    let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
    let cp = bw.cp_j_kg_k.to_f64();
    let rd = r_air;
    let kappa = rd / cp;
    let lv = vd_terrain::seasons::balance::LATENT_J_KG;
    let rv = vd_terrain::seasons::vapour::R_VAPOUR;
    let lapse =
        vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8).to_f64();
    let es = |t: f64| vd_terrain::climate::saturation_vapour_pa(Gf::from_f64(t)).to_f64();
    let qsat = |t: f64, pp: f64| {
        let e = es(t);
        eps * e / (pp - (1.0 - eps) * e)
    };
    let p700 = 0.7 * p;
    let ln_ratio = (p / p700).ln();
    // The 700 level's temperature whose saturated moist energy (cp·T + g·z + L·q*) is `h`, z by the hypsometric law over the
    // layer's mean temperature with the surface's `ts`; bisection.
    let t700_of_h = |h: f64, ts: f64| {
        let (mut lo, mut hi) = (100.0, ts + 60.0);
        for _ in 0..60 {
            let t = 0.5 * (lo + hi);
            let z = rd * 0.5 * (ts + t) / g * ln_ratio;
            if cp * t + g * z + lv * qsat(t, p700) > h {
                hi = t;
            } else {
                lo = t;
            }
        }
        0.5 * (lo + hi)
    };
    let sea_rh = vd_terrain::seasons::chain::SEA_RH;
    let lcl = |ts: f64| {
        let qv = sea_rh * qsat(ts, p);
        let (mut lo, mut hi) = (0.0, 6_000.0);
        for _ in 0..50 {
            let z = 0.5 * (lo + hi);
            let t = ts - g / cp * z;
            let pp = p * (t / ts).powf(1.0 / kappa);
            if qsat(t, pp) > qv {
                lo = z;
            } else {
                hi = z;
            }
        }
        0.5 * (lo + hi)
    };
    let winds = &state.last_season_winds;
    let mut sc_seasons: Vec<Vec<f64>> = Vec::new();
    let mut eis_seasons: Vec<Vec<f64>> = Vec::new();
    for (m, air) in airs.iter().enumerate() {
        let w = &winds[m];
        let mut cf = vec![0.0f64; n];
        let mut eis_v = vec![0.0f64; n];
        for c in 0..n {
            let r = grid.row(c);
            let ts = air.t_k[c].to_f64();
            let h_t = w.row_gms[r].to_f64() + w.row_h[r].to_f64();
            let share_r = w.row_share[r].to_f64();
            let t_qe = t700_of_h(h_t, ts);
            let z_local = rd * ts / g * ln_ratio;
            let t_local = ts - lapse * z_local;
            let t700 = share_r * t_qe + (1.0 - share_r) * t_local;
            let lts = t700 * (p / p700).powf(kappa) - ts;
            let tm = 0.5 * (ts + t700);
            let qs = qsat(tm, 0.85 * p);
            let gamma_m = g / cp
                * (1.0 - (1.0 + lv * qs / (rd * tm)) / (1.0 + lv * lv * qs / (cp * rv * tm * tm)));
            let z700 = rd * tm / g * ln_ratio;
            let eis = lts - gamma_m * (z700 - lcl(ts));
            eis_v[c] = eis;
            cf[c] = if sea_cell(c) {
                (0.14 + 0.060 * eis).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        sc_seasons.push(cf);
        eis_seasons.push(eis_v);
    }
    let sc_year: Vec<f64> = (0..n)
        .map(|c| sc_seasons.iter().map(|s| s[c]).sum::<f64>() / sc_seasons.len() as f64)
        .collect();
    let eis_year: Vec<f64> = (0..n)
        .map(|c| eis_seasons.iter().map(|s| s[c]).sum::<f64>() / eis_seasons.len() as f64)
        .collect();
    let total_year: Vec<f64> = (0..n)
        .map(|c| {
            sc_seasons
                .iter()
                .zip(&conv_seasons)
                .map(|(sc, cv)| 1.0 - (1.0 - sc[c]) * (1.0 - cv[c]))
                .sum::<f64>()
                / sc_seasons.len() as f64
        })
        .collect();
    println!(
        "THE STRATOCUMULUS (Wood & Bretherton on EIS, the free troposphere by the cells' h_T): over the sea the year's mean \
         {:.3}, EIS quantiles over the sea {:.2?} K; THE TOTAL (random overlap with the convective): mean {:.3} (sea {:.3}, land {:.3})",
        mean_of(&sc_year, &sea_cell),
        quantiles(&eis_year, &sea_cell),
        mean_of(&total_year, &|_| true),
        mean_of(&total_year, &sea_cell),
        mean_of(&total_year, &land_cell)
    );
    for band in 0..18 {
        let (lo, hi) = (
            -90.0 + 10.0 * f64::from(band),
            -80.0 + 10.0 * f64::from(band),
        );
        let (mut s1, mut s2, mut s3, mut w) = (0.0, 0.0, 0.0, 0.0);
        for c in 0..n {
            let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
            if lat >= lo && lat < hi && sea_cell(c) {
                s1 += sc_year[c] * area(c);
                s2 += eis_year[c] * area(c);
                s3 += total_year[c] * area(c);
                w += area(c);
            }
        }
        println!(
            "  {lo:>4}..{hi:>4}° over the sea: stratocumulus {:.3}, EIS {:.2} K, total {:.3}",
            s1 / w.max(1e-9),
            s2 / w.max(1e-9),
            s3 / w.max(1e-9)
        );
    }
    cover_map(&out.join("home_cover_stratocumulus_year.png"), &sc_year);
    cover_map(&out.join("home_cover_total_year.png"), &total_year);
    for m in [0usize, 4, 8, 12] {
        if let (Some(sc), Some(cv)) = (sc_seasons.get(m), conv_seasons.get(m)) {
            let t: Vec<f64> = (0..n)
                .map(|c| 1.0 - (1.0 - sc[c]) * (1.0 - cv[c]))
                .collect();
            cover_map(&out.join(format!("home_cover_total_s{m:02}.png")), &t);
        }
    }
    // ★ THE BULK LAW (B134): the near-surface humidity each season from the evaporation, the wind and the temperature.
    let bw = vd_terrain::seasons::balance::balance_words(&body, &words);
    let p = bw.p_surf_pa.to_f64();
    let eps = bw.eps.to_f64();
    let r_air = eps * vd_terrain::seasons::vapour::R_VAPOUR;
    let airs = &state.last_season_air;
    let (mut calm, mut cells) = (0usize, 0usize);
    let mut bulk_rh = vec![0.0f64; n];
    let mut bulk_cover = vec![0.0f64; n];
    for air in airs {
        for c in 0..n {
            let t = air.t_k[c].to_f64();
            let u = air.speed_m_s[c].to_f64();
            let e = air.evaporation[c].to_f64();
            let es = vd_terrain::climate::saturation_vapour_pa(air.t_k[c]).to_f64();
            let qs = eps * es / (p - (1.0 - eps) * es);
            let rho = p / (r_air * t);
            let deficit = if u > 0.0 {
                e / (rho * DALTON * u)
            } else {
                f64::INFINITY
            };
            let q = qs - deficit;
            cells += 1;
            if q < 0.0 {
                calm += 1;
            }
            let rh = (q / qs).clamp(0.0, 1.0);
            bulk_rh[c] += rh / airs.len() as f64;
            let cover = vd_terrain::seasons::cover::cover_of(Gf::from_f64(rh)).to_f64();
            bulk_cover[c] += cover / airs.len() as f64;
        }
    }
    let mean = |v: &[f64], keep: &dyn Fn(usize) -> bool| {
        let (mut s, mut w) = (0.0, 0.0);
        for c in (0..n).filter(|&c| keep(c)) {
            s += v[c] * area(c);
            w += area(c);
        }
        s / w.max(1e-9)
    };
    println!(
        "THE BULK LAW (C_E {DALTON}): the near-surface humidity, quantiles 5/25/50/75/95 %: sea {:.3?}, land {:.3?}; \
         the calm cells-seasons (the law asks more than the air holds) {calm} of {cells}",
        quantiles(&bulk_rh, &sea_cell),
        quantiles(&bulk_rh, &land_cell)
    );
    println!(
        "  its cover at RH_c {:.3}: mean {:.3} (sea {:.3}, land {:.3})",
        vd_terrain::seasons::cover::RH_C,
        mean(&bulk_cover, &|_| true),
        mean(&bulk_cover, &sea_cell),
        mean(&bulk_cover, &land_cell)
    );
    for band in 0..18 {
        let (lo, hi) = (
            -90.0 + 10.0 * f64::from(band),
            -80.0 + 10.0 * f64::from(band),
        );
        let keep = |c: usize| {
            let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
            lat >= lo && lat < hi
        };
        println!(
            "  {lo:>4}..{hi:>4}°: rh {:.3} cover {:.3}",
            mean(&bulk_rh, &keep),
            mean(&bulk_cover, &keep)
        );
    }
    map_png(
        &out.join("home_bulk_rh.png"),
        &|lat, lon| bulk_rh[cell_at(lat, lon)],
        &grey,
    );
    map_png(
        &out.join("home_bulk_cover.png"),
        &|lat, lon| {
            let c = cell_at(lat, lon);
            bulk_cover[c] + if share[c] <= 0.5 { 1000.0 } else { 0.0 }
        },
        &|x| {
            let land = x >= 1000.0;
            let v = (x - if land { 1000.0 } else { 0.0 }).clamp(0.0, 1.0);
            let base = if land {
                [110.0, 85.0, 60.0]
            } else {
                [20.0, 40.0, 80.0]
            };
            base.map(|b| (b + (255.0 - b) * v).round() as u8)
        },
    );
    // ★ THE LOW CLOUD'S AIR (ruling B159, measured first; the research of 2026-10-29). (1) THE 700 LEVEL WITHOUT THE UPPER
    // AIR'S BIAS: the stratocumulus' free troposphere above read the cells' UPPER air (Siler et al.'s 1.06 over the convecting
    // layer's moist energy, the upper troposphere's); by quasi-equilibrium the free troposphere's saturated moist energy is the
    // convecting boundary layer's own (Emanuel, Neelin & Bretherton 1994), so the 700 level reads that, the cells and the local
    // lapse still blended by the row's share as before. (2) THE EQUILIBRIUM MIXED LAYER (Betts & Ridgway 1988, 1989; Betts
    // 1994): the layer's water balances the surface's conductance `G_a = C_E·U` against the drying by the free troposphere
    // sinking into it at the radiative subsidence `ω_T = (θ/T)·Q/|∂θ/∂p|` (the weak-gradient balance of clear air), its top's
    // humidity the column's own above the layer (the vapour model's column partitioned: the layer to its cloud base, the free
    // troposphere above at the vapour's scale height): `q_M = (G_a·q*_s + W_e·κ·W)/(G_a + W_e·(1 + κ·Δp_B/g))`, the base the
    // lifting condensation level of `q_M`, three rounds. The atmosphere's radiative cooling by Trenberth's shares already
    // named in the vapour model: OLR less the 79 + 63 of 240 W/m² of the kept sunlight, OLR the balance's `kept̄ + B·(T − T̄)`.
    // (3) The stratocumulus on EIS with the cloud base of (2). A reading: nothing here enters the world.
    let ratio = vd_terrain::seasons::wind::TOP_ENERGY_RATIO;
    let lapse =
        vd_terrain::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8).to_f64();
    let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
    let cp = bw.cp_j_kg_k.to_f64();
    let kappa = r_air / cp;
    let lv = vd_terrain::seasons::balance::LATENT_J_KG;
    let rv = vd_terrain::seasons::vapour::R_VAPOUR;
    let es = |t: f64| vd_terrain::climate::saturation_vapour_pa(Gf::from_f64(t)).to_f64();
    let qsat = |t: f64, pp: f64| {
        let e = es(t);
        eps * e / (pp - (1.0 - eps) * e)
    };
    let p700 = 0.7 * p;
    let ln_ratio = (p / p700).ln();
    let t700_of_h = |h: f64, ts: f64| {
        let (mut lo, mut hi) = (100.0, ts + 60.0);
        for _ in 0..60 {
            let t = 0.5 * (lo + hi);
            let z = r_air * 0.5 * (ts + t) / g * ln_ratio;
            if cp * t + g * z + lv * qsat(t, p700) > h {
                hi = t;
            } else {
                lo = t;
            }
        }
        0.5 * (lo + hi)
    };
    // The lifting condensation level of surface air at `ts` holding `qv`, metres (dry-adiabatic ascent; bisection).
    let lcl_of = |ts: f64, qv: f64| {
        let (mut lo, mut hi) = (0.0, 6_000.0);
        for _ in 0..50 {
            let z = 0.5 * (lo + hi);
            let t = ts - g / cp * z;
            let pp = p * (t / ts).powf(1.0 / kappa);
            if qsat(t, pp) > qv {
                lo = z;
            } else {
                hi = z;
            }
        }
        0.5 * (lo + hi)
    };
    let t_eq = f64::from(words.t_eq_mk) / 1_000.0;
    let kept_mean = 5.670_374e-8 * t_eq.powi(4);
    let b_olr = bw.b_w_m2_k.to_f64();
    let t_mean = bw.t_mean_k.to_f64();
    let winds = &state.last_season_winds;
    let saturation = &state.last_season_saturation;
    let seasons_n = airs.len();
    let mut rh_b = vec![vec![0.0f64; n]; seasons_n];
    let mut e_br = vec![vec![0.0f64; n]; seasons_n];
    let mut base_m = vec![vec![0.0f64; n]; seasons_n];
    let mut w_e = vec![vec![0.0f64; n]; seasons_n];
    let mut eis_ii = vec![vec![0.0f64; n]; seasons_n];
    let mut eis_iii = vec![vec![0.0f64; n]; seasons_n];
    let mut over_saturated = 0usize;
    for (m, air) in airs.iter().enumerate() {
        let w = &winds[m];
        for c in 0..n {
            let r = grid.row(c);
            let ts = air.t_k[c].to_f64();
            let u = air.speed_m_s[c].to_f64();
            let qs = qsat(ts, p);
            let rho = p / (r_air * ts);
            // The free troposphere at 700: the convecting layer's moist energy, blended with the local lapse as before.
            let h700 = (w.row_gms[r].to_f64() + w.row_h[r].to_f64()) / ratio;
            let share_r = w.row_share[r].to_f64();
            let t_local = ts - lapse * (r_air * ts / g * ln_ratio);
            let t700 = share_r * t700_of_h(h700, ts) + (1.0 - share_r) * t_local;
            let theta700 = t700 * (p / p700).powf(kappa);
            let dtheta_dp = (theta700 - ts) / (p700 - p);
            // The radiative subsidence into the layer, Pa/s (none where the air above is not stable).
            let cool = (kept_mean * (98.0 / 240.0) + b_olr * (ts - t_mean)) * g / (cp * p);
            let omega = if dtheta_dp < 0.0 {
                cool / -dtheta_dp
            } else {
                0.0
            };
            let we = omega.max(0.0) / (rho * g);
            let ga = DALTON * u;
            // The column above, by the vapour model's own scale height and its season's saturation.
            let h0 = rv * ts * ts / (lv * lapse);
            let wsat = es(ts) * h0 / (rv * ts);
            let column = saturation[m][c].to_f64() * wsat;
            let mut z_b = lcl_of(ts, 0.8 * qs);
            let mut q_m = 0.8 * qs;
            for _ in 0..3 {
                let t_f = ts - lapse * z_b;
                let p_b = p * (-g * z_b / (r_air * 0.5 * (ts + t_f))).exp();
                let wsat_f = wsat * (-z_b / h0).exp();
                let k = qsat(t_f, p_b) / wsat_f;
                let dp = p - p_b;
                q_m = if ga + we > 0.0 {
                    (ga * qs + we * k * column) / (ga + we * (1.0 + k * dp / g))
                } else {
                    qs
                };
                z_b = lcl_of(ts, q_m);
            }
            over_saturated += usize::from(q_m > qs);
            rh_b[m][c] = q_m / qs;
            e_br[m][c] = rho * ga * (qs - q_m);
            base_m[m][c] = z_b;
            w_e[m][c] = we;
            // EIS on the convecting layer's 700 level, the base by a fixed 0.8 (ii) and by the mixed layer (iii).
            let tm = 0.5 * (ts + t700);
            let qm = qsat(tm, 0.85 * p);
            let gamma_m = g / cp
                * (1.0
                    - (1.0 + lv * qm / (r_air * tm)) / (1.0 + lv * lv * qm / (cp * rv * tm * tm)));
            let z700 = r_air * tm / g * ln_ratio;
            let lts = theta700 - ts;
            eis_ii[m][c] = lts - gamma_m * (z700 - lcl_of(ts, 0.8 * qs));
            eis_iii[m][c] = lts - gamma_m * (z700 - z_b);
        }
    }
    let year_of = |v: &[Vec<f64>]| -> Vec<f64> {
        (0..n)
            .map(|c| v.iter().map(|s| s[c]).sum::<f64>() / v.len() as f64)
            .collect()
    };
    let rh_year = year_of(&rh_b);
    let e_year: Vec<f64> = year_of(&e_br).iter().map(|e| e * lv).collect();
    let e_chain: Vec<f64> = (0..n)
        .map(|c| {
            airs.iter()
                .map(|a| a.evaporation[c].to_f64() * lv)
                .sum::<f64>()
                / seasons_n as f64
        })
        .collect();
    let base_year = year_of(&base_m);
    let we_year: Vec<f64> = year_of(&w_e).iter().map(|v| v * 1_000.0).collect();
    let u_year: Vec<f64> = (0..n)
        .map(|c| airs.iter().map(|a| a.speed_m_s[c].to_f64()).sum::<f64>() / seasons_n as f64)
        .collect();
    println!(
        "THE MIXED LAYER (Betts & Ridgway): its humidity over the sea, quantiles 5/25/50/75/95 % {:.3?} (land {:.3?}); \
         over-saturated cell-seasons {over_saturated} of {}; its evaporation over the sea {:.0?} W/m² against the chain's \
         Priestley–Taylor {:.0?} W/m²; the cloud base {:.0?} m; the ventilation W_e {:.2?} mm/s; the wind {:.1?} m/s",
        quantiles(&rh_year, &sea_cell),
        quantiles(&rh_year, &land_cell),
        n * seasons_n,
        quantiles(&e_year, &sea_cell),
        quantiles(&e_chain, &sea_cell),
        quantiles(&base_year, &sea_cell),
        quantiles(&we_year, &sea_cell),
        quantiles(&u_year, &sea_cell)
    );
    let wb = |v: &[Vec<f64>]| -> (Vec<Vec<f64>>, Vec<f64>) {
        let seasons: Vec<Vec<f64>> = v
            .iter()
            .map(|s| {
                (0..n)
                    .map(|c| {
                        if sea_cell(c) {
                            (0.14 + 0.060 * s[c]).clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let year = year_of(&seasons);
        (seasons, year)
    };
    let (sc_ii_seasons, sc_ii) = wb(&eis_ii);
    let (sc_iii_seasons, sc_iii) = wb(&eis_iii);
    let total_of = |sc: &[Vec<f64>]| -> Vec<f64> {
        (0..n)
            .map(|c| {
                sc.iter()
                    .zip(&conv_seasons)
                    .map(|(a, b)| 1.0 - (1.0 - a[c]) * (1.0 - b[c]))
                    .sum::<f64>()
                    / sc.len() as f64
            })
            .collect()
    };
    let (total_ii, total_iii) = (total_of(&sc_ii_seasons), total_of(&sc_iii_seasons));
    for (tag, sc, eis, total) in [
        (
            "(ii) 700 by the convecting layer, base at 0.8",
            &sc_ii,
            &eis_ii,
            &total_ii,
        ),
        (
            "(iii) 700 by the convecting layer, base by the mixed layer",
            &sc_iii,
            &eis_iii,
            &total_iii,
        ),
    ] {
        let eis_year = year_of(eis);
        println!(
            "THE STRATOCUMULUS {tag}: over the sea {:.3}, EIS quantiles over the sea {:.2?} K; THE TOTAL with the convective: \
             {:.3} (sea {:.3}, land {:.3})",
            mean_of(sc, &sea_cell),
            quantiles(&eis_year, &sea_cell),
            mean_of(total, &|_| true),
            mean_of(total, &sea_cell),
            mean_of(total, &land_cell)
        );
    }
    for band in 0..18 {
        let (lo, hi) = (
            -90.0 + 10.0 * f64::from(band),
            -80.0 + 10.0 * f64::from(band),
        );
        let keep = |c: usize| {
            let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
            lat >= lo && lat < hi && sea_cell(c)
        };
        println!(
            "  {lo:>4}..{hi:>4}° over the sea: mixed layer rh {:.3}, base {:.0} m, W_e {:.2} mm/s, E {:.0} (chain {:.0}) W/m², \
             stratocumulus (ii) {:.3} (iii) {:.3}",
            mean_of(&rh_year, &keep),
            mean_of(&base_year, &keep),
            mean_of(&we_year, &keep),
            mean_of(&e_year, &keep),
            mean_of(&e_chain, &keep),
            mean_of(&sc_ii, &keep),
            mean_of(&sc_iii, &keep)
        );
    }
    map_png(
        &out.join("home_mixed_rh.png"),
        &|lat, lon| rh_year[cell_at(lat, lon)],
        &grey,
    );
    cover_map(&out.join("home_cover_stratocumulus_ii.png"), &sc_ii);
    cover_map(&out.join("home_cover_stratocumulus_iii.png"), &sc_iii);
    cover_map(&out.join("home_cover_total_ii.png"), &total_ii);
    cover_map(&out.join("home_cover_total_iii.png"), &total_iii);
}

static TRACE_START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// The calls traced so far over every spin of a run (B245's trace files).
static TRACE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The spin-up's progress, one line a call on the error stream (B168: the stepped water's cost and its settling, seen as it
/// runs): the call, the seconds since the first, the rain's worst change over its stop and the cells past it, the years the
/// balance stepped and the water's sweeps (the most in a step, the year's sum, all met).
fn call_trace(state: &vd_terrain::seasons::chain::SeasonState, calls: usize) {
    let start = TRACE_START.get_or_init(std::time::Instant::now);
    let (worst, over, land) = state.spin_trace.last().copied().unwrap_or_default();
    let (most, sum, met) = state.last_water;
    eprintln!(
        "call {calls}: {:.0} s; rain worst {:.2} of its stop, {over} cells over, land mean {:.0} mm; years {} (the last's change {:.4} K); water sweeps \
         most {most} a step, {sum} a year, all met {met}; the winds' change {:.3} m/s",
        start.elapsed().as_secs_f64(),
        worst.to_f64(),
        land.to_f64(),
        state.last_years,
        state.last_year_change.to_f64(),
        state.last_wind_change.to_f64()
    );
    eprintln!(
        "  the air's solve: most {} iterations a step, all met {}",
        state.last_air_solve.0, state.last_air_solve.1
    );
    // ★ B245: the in-step fixed point of the call's final year — its full solves a step and each step's winds' change after
    // each solve (into `VD_BENCH_TRACE_DIR/fixed_<n>.txt`, one step a line, when set).
    if !state.last_fixed_solves.is_empty() {
        let solves = &state.last_fixed_solves;
        let mean = solves.iter().sum::<usize>() as f64 / solves.len() as f64;
        eprintln!(
            "  the in-step fixed point: {mean:.2} solves a step (most {}), every step met its stop {}; the probe's base solved \
             twice differs by {:?} m/s",
            solves.iter().max().copied().unwrap_or(0),
            state.last_fixed_met,
            state.last_fixed_repeat.map(Gf::to_f64)
        );
        for (f, len, res, err) in &state.last_fixed_line {
            eprintln!(
                "  the line probe: {:.2} of the Newton step (its largest row move {:.3} m/s): the residual {:.3} m/s, the map \
                 off its linear prediction by {:.3} m/s",
                f.to_f64(),
                len.to_f64(),
                res.to_f64(),
                err.to_f64()
            );
        }
        if let Ok(dir) = std::env::var("VD_BENCH_TRACE_DIR") {
            let k = TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Each solve as `max/rms@latitude`.
            let text: String = state
                .last_fixed_trace
                .iter()
                .zip(&state.last_fixed_rms)
                .zip(&state.last_fixed_at)
                .map(|((t, r), a)| {
                    let v: Vec<String> = t
                        .iter()
                        .zip(r)
                        .zip(a)
                        .map(|((x, y), z)| {
                            format!(
                                "{:.5}/{:.5}@{:.1}",
                                x.to_f64(),
                                y.to_f64(),
                                z.to_f64().asin().to_degrees()
                            )
                        })
                        .collect();
                    v.join(" ") + "\n"
                })
                .collect();
            let _ = std::fs::write(Path::new(&dir).join(format!("fixed_{k:02}.txt")), text);
            if let Some((step, j)) = &state.last_fixed_jacobian {
                let dim = (j.len() as f64).sqrt() as usize;
                let rows: String = j
                    .chunks(dim.max(1))
                    .map(|r| {
                        let v: Vec<String> =
                            r.iter().map(|x| format!("{:.6e}", x.to_f64())).collect();
                        v.join(" ") + "\n"
                    })
                    .collect();
                let _ = std::fs::write(
                    Path::new(&dir).join(format!("jacobian_{k:02}_step{step}.txt")),
                    rows,
                );
            }
        }
    }
    if state.wtg && !state.last_band.1.is_empty() {
        let (s, ts) = &state.last_band;
        let (lo, hi) = ts.iter().fold((f64::MAX, f64::MIN), |(a, b), v| {
            (a.min(v.to_f64()), b.max(v.to_f64()))
        });
        let each: Vec<String> = ts
            .iter()
            .step_by(4)
            .map(|v| format!("{:.2}", v.to_f64()))
            .collect();
        eprintln!(
            "  the flat tropical air: band ±{:.1}°, its air {lo:.2}–{hi:.2} K over the year; each season's first step: {}",
            s.to_f64().asin().to_degrees(),
            each.join(" ")
        );
    }
    if state.qe_air {
        let (worst, met, dry, share) = state.last_qe;
        eprintln!(
            "  stage B: passes most {worst} a step, all met {met}, dry cell-steps {dry}, convecting {:.1} % of the cells",
            share.to_f64() * 100.0
        );
        let gaps: Vec<String> = state
            .last_qe_gap
            .iter()
            .take(12)
            .map(|(s, a, k)| format!("{:+.2}/{:+.2}({k})", s.to_f64(), a.to_f64()))
            .collect();
        eprintln!(
            "  stage B: the adiabat's air less the slab / less the air within 20°, K, the year's first steps (passes): {}",
            gaps.join(" ")
        );
    }
    // ★ THE STEP PROBE (B168, `VD_BENCH_STEP_PROBE=1`): the rising branch by season and where the winds changed most; each
    // year's change, then the final year's steps at four rows.
    if state.step_probe && !state.last_season_winds.is_empty() {
        let rising: Vec<String> = state
            .last_season_winds
            .iter()
            .map(|w| {
                format!(
                    "{:.2}({:.0}%)",
                    w.rising_sin_lat.to_f64().asin().to_degrees(),
                    w.double_share.to_f64() * 100.0
                )
            })
            .collect();
        let (m, s) = state.last_wind_change_at;
        let lat = s.to_f64().asin().to_degrees();
        eprintln!(
            "  the rising branch by season, ° (the steps with two or more): {}; the winds' largest change at season {m}, {lat:.1}°",
            rising.join(" ")
        );
    }
    if state.step_probe && !state.last_year_changes.is_empty() {
        let ch: Vec<String> = state
            .last_year_changes
            .iter()
            .map(|c| format!("{:.3}", c.to_f64()))
            .collect();
        eprintln!("  the years' changes, K: {}", ch.join(" "));
        for (sin, steps) in &state.last_row_steps {
            eprintln!(
                "  row {:.1}°: step speed m/s / slab K / air K / evaporation mm/day:",
                sin.to_f64().asin().to_degrees()
            );
            for (st, v) in steps.iter().enumerate() {
                eprintln!(
                    "    {st:2} {:6.2} {:7.2} {:7.2} {:6.2}",
                    v[0].to_f64(),
                    v[1].to_f64(),
                    v[2].to_f64(),
                    v[3].to_f64() * 86_400.0
                );
            }
        }
    }
}

/// ★ THE COOLING PER CELL (ruling B165; the boundary layer's design §3.2, bench round 1): the chain on `world` (a stored
/// `FILE.art` or `aquaplanet`, Earth's words over a sea everywhere), then each cell's season the troposphere's radiative cooling
/// by its own column budget (`vd_terrain::seasons::layer::column_cooling`) against today's one number for the body. Readings:
/// the body's mean, the sea's and the land's quantiles, the sinking and the rising seas, the zonal means of each term, the
/// subsidence over the sinking seas; a map of the year's mean.
fn chain_cool(world: &str, out: &Path, threads: usize) {
    use vd_terrain::seasons::layer::{
        BodyAir, ColumnCell, SeaCell, column_cooling, divergence, sea_layer, sunlit_cosine,
    };
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let (tag, words, z, ocean, level) = if world == "aquaplanet" {
        let n = fine.node_count();
        (
            "aquaplanet",
            earth_words(),
            vec![-4_000 * steps; n],
            vec![true; n],
            0,
        )
    } else if world == "earth" {
        // ★ B245: Earth's charter on Earth's relief (`VD_EARTH_DIR/earth_z.bin`), as `chain-winds earth` reads it.
        let bytes = std::fs::read(earth_dir().join("earth_z.bin"))
            .expect("run earth-data VD_EARTH_DIR first: VD_EARTH_DIR/earth_z.bin");
        let z: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) * steps)
            .collect();
        let area: Vec<u64> = (0..fine.node_count() as u32)
            .map(|k| fine.area_m2(k))
            .collect();
        let ocean = vd_terrain::land::ocean_mask(&fine, &z, &area, 0).ocean;
        ("earth", earth_words(), z, ocean, 0)
    } else {
        let a = vd_bins::artifact_file::read(world).expect("the world reads");
        let z: Vec<i32> = a.rows.iter().map(|r| i32::from(r.z_m) * steps).collect();
        let ocean: Vec<bool> = a
            .rows
            .iter()
            .map(|r| {
                (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                    & vd_terrain::solve::FACIES_SEA
                    != 0
            })
            .collect();
        (
            "home",
            vd_terrain::home::home_solve_words(),
            z,
            ocean,
            i32::from(a.sea_m) * steps,
        )
    };
    let sea = vd_terrain::climate::SeaView {
        level,
        ocean: &ocean,
    };
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&fine, threads);
    // ★ THE BENCH'S SWITCH (B38; round 1c): the sea's evaporation by the boundary layer coupled into the chain.
    state.layer_law = std::env::var("VD_BENCH_COUPLE").is_ok_and(|v| v == "1");
    state.on_call = Some(call_trace);
    // ★ THE BENCH'S SWITCH (B168): the radiation in the step (`VD_BENCH_RAD_STEP=1`).
    state.rad_in_step = std::env::var("VD_BENCH_RAD_STEP").is_ok_and(|v| v == "1");
    // ★ A BENCH DIAGNOSTIC (B168): the winds held from this spin-up call on (`VD_BENCH_HOLD_WINDS=<call>`).
    state.hold_winds_after = std::env::var("VD_BENCH_HOLD_WINDS")
        .ok()
        .and_then(|v| v.parse().ok());
    // ★ THE BENCH'S SWITCH (B168): the winds converged across the calls by Anderson's acceleration (`VD_BENCH_WIND_ACCEL=1`).
    state.wind_accel = std::env::var("VD_BENCH_WIND_ACCEL").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B168): the cells' winds solved in the year's steps (`VD_BENCH_WIND_STEP=1`).
    state.wind_in_step = std::env::var("VD_BENCH_WIND_STEP").is_ok_and(|v| v == "1");
    // ★ A BENCH PROBE (B168): each year's change and the final year's steps at four rows (`VD_BENCH_STEP_PROBE=1`).
    state.step_probe = std::env::var("VD_BENCH_STEP_PROBE").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B169): the air takes the latent heat when the vapour leaves the column (`VD_BENCH_RAIN_HEAT=1`).
    state.heat_at_rain = std::env::var("VD_BENCH_RAIN_HEAT").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B169): the rising branch at the transport's zero itself (`VD_BENCH_EXACT_CROSSING=1`).
    state.exact_crossing = std::env::var("VD_BENCH_EXACT_CROSSING").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B170): every upward crossing of the transport a rising branch (`VD_BENCH_BOTH_BRANCHES=1`).
    state.both_branches = std::env::var("VD_BENCH_BOTH_BRANCHES").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B171): stage B, the air on the layer's moist adiabat where it convects (`VD_BENCH_QE_AIR=1`).
    state.qe_air = std::env::var("VD_BENCH_QE_AIR").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B172): the flat tropical air (`VD_BENCH_WTG=1`).
    state.wtg = std::env::var("VD_BENCH_WTG").is_ok_and(|v| v == "1");
    // ★ THE BENCH'S SWITCH (B245, W-B step 1): the two-layer year's winds from each step's own state, the step solved again
    // until they agree (`VD_BENCH_STEP_FIXED=anderson|picard`; its stop `VD_BENCH_FIXED_TOL` m/s, 0.01 by default, its
    // bound `VD_BENCH_FIXED_BOUND` solves, 12 by default) — the winds in the step with it.
    if let Ok(mode) = std::env::var("VD_BENCH_STEP_FIXED") {
        let tol = std::env::var("VD_BENCH_FIXED_TOL")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(0.01);
        let bound = std::env::var("VD_BENCH_FIXED_BOUND")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(12);
        // ★ A BENCH PROBE (`VD_BENCH_FIXED_PROBE=<step>`): the map's Jacobian at that step of each year, then Newton's steps.
        let probe = std::env::var("VD_BENCH_FIXED_PROBE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        // `VD_BENCH_FIXED_LINE=1`: the probe reads the map along the Newton step (the linearization's error).
        let line = std::env::var("VD_BENCH_FIXED_LINE").is_ok_and(|v| v == "1");
        state.step_fixed = Some(vd_terrain::seasons::balance::StepFixed {
            accel: mode == "anderson",
            tol_m_s: Gf::from_f64(tol),
            bound,
            probe,
            line,
        });
        state.wind_in_step = true;
    }
    // ★ A BENCH PROBE (B245): the spin-up's bound on its calls (`VD_BENCH_SPIN_BOUND=<calls>`).
    if let Some(b) = std::env::var("VD_BENCH_SPIN_BOUND")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        state.spin_bound = b;
    }
    // ★ A BENCH PROBE: the two-layer year's bound over a call (`VD_BENCH_YEAR_BOUND=<years>`).
    if let Some(b) = std::env::var("VD_BENCH_YEAR_BOUND")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        state.year_bound = b;
    }
    let _ = TRACE_START.get_or_init(std::time::Instant::now);
    let clock = std::time::Instant::now();
    let _ = vd_terrain::seasons::chain::seasonal_climate(
        &body,
        &fine,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    println!(
        "{tag}: the chain in {:.0} s, the sea's evaporation {} (spin-up {:?})",
        clock.elapsed().as_secs_f64(),
        if state.layer_law {
            "BY THE LAYER, COUPLED"
        } else {
            "Priestley–Taylor's (today)"
        },
        state.last_spin
    );
    let bw = vd_terrain::seasons::balance::balance_words(&body, &words);
    let grid = vd_terrain::seasons::grid::ClimateGrid::new(
        Gf::from_f64(body.ladder().radius_m()),
        vd_terrain::seasons::chain::CLIMATE_ROWS,
    );
    // ★ B245: the first start's winds as `chain-winds` writes them (`OUT/<tag>_cold_*`), and the second's after the gate.
    let sea_cells = sea_share(&fine, &grid, &ocean);
    write_wind_files(out, &format!("{tag}_cold"), &state, &grid, &sea_cells);
    // ★ THE SETTLE GATE (B101/B167; `VD_BENCH_SETTLE=1`): the converged state perturbed (the slab's start 5 K warmer, the sea
    // layers' humidity 30 % drier) and the chain run again — both starts must reach one climate.
    if state.layer_law && std::env::var("VD_BENCH_SETTLE").is_ok_and(|v| v == "1") {
        let before: Vec<(Vec<Gf>, Vec<Gf>, Vec<Gf>)> = state
            .last_season_air
            .iter()
            .map(|a| (a.t_k.clone(), a.rain.clone(), a.t_s.clone()))
            .collect();
        if let Some(two) = state.two.as_mut() {
            for t in &mut two.ts_start {
                *t += Gf::from_i64(5);
            }
            for layer in &mut two.carry {
                layer.q_m *= Gf::from_f64(0.7);
            }
        }
        let clock = std::time::Instant::now();
        let _ = vd_terrain::seasons::chain::seasonal_climate_spun(
            &body,
            &fine,
            &words,
            &z,
            Some(sea),
            threads,
            &mut state,
        );
        // Where the two starts differ: each 10° band's share of the area whose slab differs past half a kelvin.
        let mut bands = [(0.0f64, 0.0f64); 18];
        for (a, b) in state.last_season_air.iter().zip(&before) {
            for c in 0..a.t_s.len().min(b.2.len()) {
                let lat = grid.sin_lat[grid.row(c)].to_f64().asin().to_degrees();
                let k = (((lat + 90.0) / 10.0) as usize).min(17);
                let w = grid.area[grid.row(c)].to_f64();
                bands[k].1 += w;
                if (a.t_s[c] - b.2[c]).abs().to_f64() > 0.5 {
                    bands[k].0 += w;
                }
            }
        }
        let shares: Vec<String> = bands
            .iter()
            .enumerate()
            .map(|(k, b)| {
                format!(
                    "{}°:{:.0}%",
                    -85 + 10 * k as i32,
                    100.0 * b.0 / b.1.max(1.0)
                )
            })
            .collect();
        println!(
            "{tag}: THE SETTLE GATE's map — the share of each band's seasons whose slab differs past 0.5 K: {}",
            shares.join(" ")
        );
        let (mut dt, mut dts, mut dr, mut rmax) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (a, b) in state.last_season_air.iter().zip(&before) {
            for c in 0..a.t_k.len() {
                dt = dt.max((a.t_k[c] - b.0[c]).abs().to_f64());
                dr = dr.max((a.rain[c] - b.1[c]).abs().to_f64() * 86_400.0);
                rmax = rmax.max(b.1[c].to_f64() * 86_400.0);
                if c < a.t_s.len() && c < b.2.len() {
                    dts = dts.max((a.t_s[c] - b.2[c]).abs().to_f64());
                }
            }
        }
        println!(
            "{tag}: THE SETTLE GATE — the perturbed start re-settled in {:.0} s (spin-up {:?}); the largest change of a cell's \
             season: the air {dt:.3} K, the slab {dts:.3} K, the rain {dr:.3} mm/day (the largest rain {rmax:.1} mm/day)",
            clock.elapsed().as_secs_f64(),
            state.last_spin
        );
        write_wind_files(out, &format!("{tag}_warm"), &state, &grid, &sea_cells);
    }
    let trace: Vec<String> = state
        .spin_trace
        .iter()
        .map(|(c, k, _)| format!("{:.2}/{k}", c.to_f64()))
        .collect();
    println!(
        "{tag}: the spin-up's trace (the largest rain change over its allowance / the cells past it): {}",
        trace.join(" ")
    );
    // ★ THE TWO-LAYER READINGS (B167; when the switch is on): the climate's own season records.
    if state.layer_law && state.last_season_air.iter().all(|a| !a.t_s.is_empty()) {
        let g_area = |c: usize| grid.area[grid.row(c)].to_f64();
        let share = |c: usize| state.last_sea_share[c].to_f64();
        let sun0 = vd_terrain::seasons::sun::SunTable::new(
            Gf::from_f64(vd_terrain::climate::SOLAR_CONSTANT_W_M2)
                * Gf::from_i64(i64::from(words.insolation_q12))
                / Gf::from_i64(4_096),
            Gf::from_i64(i64::from(words.ecc_q16)) / Gf::from_i64(65_536),
            Gf::from_i64(i64::from(words.obliquity_cos_q1024.unwrap_or(1_024)))
                / Gf::from_i64(1_024),
            vd_terrain::seasons::chain::SUN_ROWS,
            vd_terrain::seasons::sun::YEAR_SAMPLES_SHIFT,
        );
        let a0 = (vd_terrain::seasons::balance::mean_sun(&grid, &sun0) * bw.kept
            - bw.b_w_m2_k * bw.t_mean_k)
            .to_f64();
        let b0 = bw.b_w_m2_k.to_f64();
        let (mut le, mut h, mut loss, mut tot) = (0.0, 0.0, 0.0, 0.0);
        let (mut le_sea, mut h_sea, mut sea_tot) = (0.0, 0.0, 0.0);
        let (mut ta, mut tsm) = (0.0, 0.0);
        let mut diffs: Vec<(f64, f64, bool)> = Vec::new();
        for air in &state.last_season_air {
            for c in 0..air.t_s.len() {
                let w = g_area(c);
                let olr = a0 + b0 * air.t_k[c].to_f64();
                le += air.latent[c].to_f64() * w;
                h += air.sensible[c].to_f64() * w;
                loss += (olr - air.sw_air[c].to_f64() - air.lw_net[c].to_f64()) * w;
                tot += w;
                ta += air.t_k[c].to_f64() * w;
                tsm += air.t_s[c].to_f64() * w;
                let sh = share(c);
                if sh > 0.5 {
                    le_sea += air.latent[c].to_f64() * w;
                    h_sea += air.sensible[c].to_f64() * w;
                    sea_tot += w;
                }
                diffs.push(((air.t_s[c] - air.t_k[c]).to_f64(), w, sh > 0.5));
            }
        }
        println!(
            "{tag}: TWO-LAYER GATE — the year's latent + sensible {:.1} W/m² against the air's radiative loss {:.1} W/m² \
             (latent {:.1}, sensible {:.1}); over the sea latent {:.1}, sensible {:.1} W/m²; the air's mean {:.2} K, the \
             slab's {:.2} K",
            (le + h) / tot,
            loss / tot,
            le / tot,
            h / tot,
            le_sea / sea_tot,
            h_sea / sea_tot,
            ta / tot,
            tsm / tot
        );
        for (name, sea) in [("sea", true), ("land", false)] {
            let mut xs: Vec<(f64, f64)> = diffs
                .iter()
                .filter(|d| d.2 == sea)
                .map(|d| (d.0, d.1))
                .collect();
            xs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let t: f64 = xs.iter().map(|x| x.1).sum();
            let q: Vec<f64> = [0.05, 0.25, 0.5, 0.75, 0.95]
                .iter()
                .map(|q| {
                    let mut acc = 0.0;
                    for &(x, w) in &xs {
                        acc += w;
                        if acc >= q * t {
                            return (x * 100.0).round() / 100.0;
                        }
                    }
                    0.0
                })
                .collect();
            println!("{tag}: the slab over the air, {name}, quantiles 5/25/50/75/95 %: {q:?} K");
        }
        let mut lay: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        for air in &state.last_season_air {
            for (c, l) in air.sea_layers.iter().enumerate() {
                if share(c) > 0.5 && l.q_m > Gf::ZERO {
                    lay.push((
                        l.rh.to_f64(),
                        l.z_lcl.to_f64(),
                        l.h_t.to_f64(),
                        l.rh_free.to_f64(),
                        g_area(c),
                    ));
                }
            }
        }
        #[allow(clippy::type_complexity)]
        let lq = |f: &dyn Fn(&(f64, f64, f64, f64, f64)) -> f64| -> Vec<f64> {
            let mut xs: Vec<(f64, f64)> = lay.iter().map(|x| (f(x), x.4)).collect();
            xs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let t: f64 = xs.iter().map(|x| x.1).sum();
            [0.05, 0.25, 0.5, 0.75, 0.95]
                .iter()
                .map(|q| {
                    let mut acc = 0.0;
                    for &(x, w) in &xs {
                        acc += w;
                        if acc >= q * t {
                            return (x * 1000.0).round() / 1000.0;
                        }
                    }
                    0.0
                })
                .collect()
        };
        println!(
            "{tag}: the sea's layers, quantiles 5/25/50/75/95 %: RH {:?}; base {:?} m; inversion {:?} m; free troposphere's RH {:?}",
            lq(&|x| x.0),
            lq(&|x| x.1.round()),
            lq(&|x| x.2.round()),
            lq(&|x| x.3)
        );
    }
    let n = grid.len();
    let s_flux = Gf::from_f64(vd_terrain::climate::SOLAR_CONSTANT_W_M2)
        * Gf::from_i64(i64::from(words.insolation_q12))
        / Gf::from_i64(4_096);
    let ecc = Gf::from_i64(i64::from(words.ecc_q16)) / Gf::from_i64(65_536);
    let cos_tilt =
        Gf::from_i64(i64::from(words.obliquity_cos_q1024.unwrap_or(1_024))) / Gf::from_i64(1_024);
    let sun = vd_terrain::seasons::sun::SunTable::new(
        s_flux,
        ecc,
        cos_tilt,
        vd_terrain::seasons::chain::SUN_ROWS,
        vd_terrain::seasons::sun::YEAR_SAMPLES_SHIFT,
    );
    let kept_mean = vd_terrain::seasons::balance::mean_sun(&grid, &sun) * bw.kept;
    let air = BodyAir::of(&body, &words, kept_mean);
    let a_olr = kept_mean - bw.b_w_m2_k * bw.t_mean_k;
    let sin_tilt = (Gf::ONE - cos_tilt * cos_tilt).greater(Gf::ZERO).sqrt();
    let circle =
        vd_terrain::seasons::sun::year_circle(vd_terrain::seasons::chain::SEASONS_SHIFT + 1);
    let s_mean = s_flux / (Gf::ONE - ecc * ecc).sqrt();
    let seasons = state.last_season_air.len();
    let lapse = air.lapse_k_m;
    let gamma = air.g / air.c_p - lapse;
    let l = Gf::from_f64(vd_terrain::seasons::balance::LATENT_J_KG);
    let area = |c: usize| grid.area[grid.row(c)].to_f64();
    let sea_cell = |c: usize| state.last_sea_share[c].to_f64() > 0.5;
    // Each season's cells: the cooling, its terms, the divergence.
    let mut rows: Vec<(usize, usize, vd_terrain::seasons::layer::Cooling, f64)> =
        Vec::with_capacity(seasons * n);
    // The sea's layer (bench round 1b) and today's evaporation there, per sea cell's season.
    let mut seas: Vec<(usize, vd_terrain::seasons::layer::SeaLayer, f64, f64)> = Vec::new();
    // The atmosphere's energy over the sea: the column's radiative loss against the sea's latent and sensible heat, W/m².
    let mut energy = (0.0, 0.0, 0.0, 0.0);
    let lw_body = Gf::from_f64(vd_terrain::seasons::vapour::SURFACE_LW_SHARE) * kept_mean;
    let sea_clock = std::time::Instant::now();
    // ★ A SENSITIVITY READING ONLY (the design's Q10; never a law): the climate's surface wind times `VD_BENCH_WIND_SCALE`
    // (the wind registered weak, B111–B113: about a third of ExoPlaSim's).
    let wind_scale = std::env::var("VD_BENCH_WIND_SCALE")
        .ok()
        .map_or(1.0, |v| v.parse::<f64>().expect("a number"));
    println!(
        "{tag}: the sea's layer reads the wind times {wind_scale} (a sensitivity reading when not one)"
    );
    // ★ THE BENCH'S SWITCH (B38): the climate's temperature as the sea's surface (the air by the subcloud layer's heat budget,
    // the default) or as the air (the skin by its energy budget, `VD_BENCH_SKIN=energy`).
    let skin_by_sea = std::env::var("VD_BENCH_SKIN").map_or(true, |v| v != "energy");
    println!(
        "{tag}: the climate's temperature read as {}",
        if skin_by_sea {
            "the sea's surface"
        } else {
            "the air"
        }
    );
    for s in 0..seasons {
        let season = &state.last_season_air[s];
        let winds = &state.last_season_winds[s];
        let east: Vec<Gf> = winds
            .cell_east
            .iter()
            .zip(&winds.dep_east)
            .map(|(a, b)| *a + *b)
            .collect();
        let north: Vec<Gf> = winds
            .cell_north
            .iter()
            .zip(&winds.dep_north)
            .map(|(a, b)| *a + *b)
            .collect();
        let div = divergence(&grid, &east, &north);
        let sin_dec = sin_tilt * circle[(2 * s + 1) % circle.len()].1;
        let cos_dec = (Gf::ONE - sin_dec * sin_dec).greater(Gf::ZERO).sqrt();
        for c in 0..n {
            let r = grid.row(c);
            let (sl, cl) = (grid.sin_lat[r], grid.cos_lat[r]);
            let t0 = season.t_k[c];
            let h = state.last_height_m[c];
            let t = t0 - lapse * h;
            let p = air.p_sea_pa * (-(air.g * h) / (air.r_d * Gf::HALF * (t0 + t))).exp();
            let w_sat = vd_terrain::climate::saturation_vapour_pa(t) * t / (l * lapse);
            let cool = column_cooling(
                &air,
                &ColumnCell {
                    t_k: t,
                    p_pa: p,
                    w_kg_m2: state.last_season_saturation[s][c] * w_sat,
                    cover: vd_terrain::seasons::cover::convective_cover(season.rain[c]),
                    toa_w_m2: vd_terrain::seasons::sun::daily_mean_w_m2(
                        s_mean, sl, cl, sin_dec, cos_dec,
                    ),
                    mu: sunlit_cosine(sl, cl, sin_dec, cos_dec),
                    olr_w_m2: a_olr + bw.b_w_m2_k * t0,
                    tau_ir: Gf::from_i64(i64::from(words.tau_ir_q12.unwrap_or(0)))
                        / Gf::from_i64(4_096),
                },
            );
            if sea_cell(c) {
                let layer = sea_layer(
                    &air,
                    &SeaCell {
                        t_a: t,
                        p_pa: p,
                        wind_m_s: season.speed_m_s[c] * Gf::from_f64(wind_scale),
                        available_w_m2: season.available_w_m2[c] + lw_body - cool.lw_net,
                        w_kg_m2: state.last_season_saturation[s][c] * w_sat,
                        cooling_k_s: cool.k_s,
                        t_is_sea: skin_by_sea,
                        t_air: Gf::ZERO,
                        rain: season.rain[c],
                        qe_air: false,
                    },
                );
                let w_cell = area(c);
                energy.0 += (cool.olr - cool.lw_net - cool.sw_air).to_f64() * w_cell;
                energy.1 += (layer.e.to_f64() * vd_terrain::seasons::balance::LATENT_J_KG
                    + layer.h_flux.to_f64())
                    * w_cell;
                energy.2 += season.evaporation[c].to_f64()
                    * vd_terrain::seasons::balance::LATENT_J_KG
                    * w_cell;
                energy.3 += w_cell;
                seas.push((c, layer, season.evaporation[c].to_f64(), t.to_f64()));
            }
            rows.push((s, c, cool, div[c].to_f64()));
        }
    }
    let per_day = 86_400.0;
    let k_day = |k: &vd_terrain::seasons::layer::Cooling| k.k_s.to_f64() * per_day;
    let (mut sum, mut total) = (0.0, 0.0);
    for (_, c, k, _) in &rows {
        sum += k_day(k) * area(*c);
        total += area(*c);
    }
    println!(
        "{tag}: THE COOLING, the body's mean {:.2} K/day by the cells' columns against today's one number {:.2} K/day",
        sum / total,
        air.cooling_k_s.to_f64() * per_day
    );
    let quant = |pick: &dyn Fn(usize, f64) -> bool,
                 f: &dyn Fn(&vd_terrain::seasons::layer::Cooling) -> f64|
     -> Vec<f64> {
        let mut xs: Vec<(f64, f64)> = rows
            .iter()
            .filter(|(_, c, _, d)| pick(*c, *d))
            .map(|(_, c, k, _)| (f(k), area(*c)))
            .collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let t: f64 = xs.iter().map(|x| x.1).sum();
        [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * t {
                        return (x * 100.0).round() / 100.0;
                    }
                }
                0.0
            })
            .collect()
    };
    for (name, pick) in [
        (
            "the sea",
            &(|c: usize, _d: f64| sea_cell(c)) as &dyn Fn(usize, f64) -> bool,
        ),
        ("the land", &|c: usize, _d: f64| !sea_cell(c)),
        ("the sinking seas", &|c: usize, d: f64| {
            sea_cell(c) && d > 0.0
        }),
        ("the rising seas", &|c: usize, d: f64| {
            sea_cell(c) && d <= 0.0
        }),
    ] {
        println!(
            "{tag}: {name}, quantiles 5/25/50/75/95 %: the cooling {:?} K/day; the outgoing {:?}, the surface's net longwave {:?}, \
             the air's sunlight {:?} W/m²",
            quant(pick, &k_day),
            quant(pick, &|k| k.olr.to_f64()),
            quant(pick, &|k| k.lw_net.to_f64()),
            quant(pick, &|k| k.sw_air.to_f64()),
        );
    }
    println!(
        "{tag}: the sinking seas' subsidence Q_r/γ, quantiles 5/25/50/75/95 %: {:?} mm/s",
        quant(&|c: usize, d: f64| sea_cell(c) && d > 0.0, &|k| k
            .k_s
            .to_f64()
            / gamma.to_f64()
            * 1_000.0)
    );
    println!(
        "{tag}: the sea's layer in {:.0} s",
        sea_clock.elapsed().as_secs_f64()
    );
    let squant = |f: &dyn Fn(&vd_terrain::seasons::layer::SeaLayer, f64, f64) -> f64| -> Vec<f64> {
        let mut xs: Vec<(f64, f64)> = seas
            .iter()
            .map(|(c, l, e, t)| (f(l, *e, *t), area(*c)))
            .collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let t: f64 = xs.iter().map(|x| x.1).sum();
        [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * t {
                        return (x * 1000.0).round() / 1000.0;
                    }
                }
                0.0
            })
            .collect()
    };
    let mm_day = 86_400.0;
    println!(
        "{tag}: THE SEA'S LAYER (round 1b), quantiles 5/25/50/75/95 % over the sea's seasons:"
    );
    println!(
        "  the surface air's RH {:?}",
        squant(&|l, _, _| l.rh.to_f64())
    );
    {
        let mut xs: Vec<(f64, f64)> = Vec::new();
        for s in 0..seasons {
            for c in 0..n {
                if sea_cell(c) {
                    xs.push((
                        state.last_season_air[s].speed_m_s[c].to_f64() * wind_scale,
                        area(c),
                    ));
                }
            }
        }
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let t: f64 = xs.iter().map(|x| x.1).sum();
        let q: Vec<f64> = [0.05, 0.25, 0.5, 0.75, 0.95]
            .iter()
            .map(|q| {
                let mut acc = 0.0;
                for &(x, w) in &xs {
                    acc += w;
                    if acc >= q * t {
                        return (x * 100.0).round() / 100.0;
                    }
                }
                0.0
            })
            .collect();
        println!("  the surface wind the layer reads {q:?} m/s");
    }
    println!(
        "  the condensation level {:?} m; the subcloud top {:?} m; the inversion {:?} m",
        squant(&|l, _, _| l.z_lcl.to_f64().round()),
        squant(&|l, _, _| l.h.to_f64().round()),
        squant(&|l, _, _| l.h_t.to_f64().round())
    );
    println!(
        "  the free troposphere's RH {:?}",
        squant(&|l, _, _| l.rh_free.to_f64())
    );
    println!(
        "  the evaporation {:?} mm/day against today's {:?} (per the cell)",
        squant(&|l, _, _| l.e.to_f64() * mm_day),
        squant(&|_, e, _| e * mm_day)
    );
    println!(
        "  the skin over the air {:?} K; the sensible heat {:?} W/m²",
        squant(&|l, _, _| (l.t_s - l.t_air).to_f64()),
        squant(&|l, _, _| l.h_flux.to_f64())
    );
    println!(
        "  the cloud share {:?}; the mass flux {:?} mm/s; the entering air {:?} mm/s; the thermals {:?} m/s",
        squant(&|l, _, _| l.a_c.to_f64()),
        squant(&|l, _, _| l.m.to_f64() * 1000.0),
        squant(&|l, _, _| l.v.to_f64() * 1000.0),
        squant(&|l, _, _| l.w_star.to_f64())
    );
    println!(
        "  the last pass's change of the layer's humidity {:?} g/kg",
        squant(&|l, _, _| l.settle.to_f64() * 1000.0)
    );
    println!(
        "{tag}: THE ATMOSPHERE'S ENERGY over the sea: the column's radiative loss {:.0} W/m² against the layer's latent and \
         sensible heat {:.0} W/m² (the climate's own latent heat {:.0} W/m²)",
        energy.0 / energy.3,
        energy.1 / energy.3,
        energy.2 / energy.3
    );
    let (mut ea, mut eb, mut at) = (0.0, 0.0, 0.0);
    for (c, l, e, _) in &seas {
        ea += l.e.to_f64() * area(*c);
        eb += e * area(*c);
        at += area(*c);
    }
    println!(
        "{tag}: the sea's mean evaporation {:.2} mm/day by the layer against today's {:.2}",
        ea / at * mm_day,
        eb / at * mm_day
    );
    // The zonal means over the sea, every ten degrees.
    let mut bands = vec![(0.0, 0.0, 0.0, 0.0, 0.0); 18];
    for (_, c, k, _) in &rows {
        if !sea_cell(*c) {
            continue;
        }
        let lat = grid.sin_lat[grid.row(*c)].to_f64().asin().to_degrees();
        let b = (((lat + 90.0) / 10.0) as usize).min(17);
        let w = area(*c);
        bands[b].0 += k_day(k) * w;
        bands[b].1 += k.olr.to_f64() * w;
        bands[b].2 += k.lw_net.to_f64() * w;
        bands[b].3 += k.sw_air.to_f64() * w;
        bands[b].4 += w;
    }
    let zonal: Vec<String> = bands
        .iter()
        .enumerate()
        .filter(|(_, b)| b.4 > 0.0)
        .map(|(i, b)| {
            format!(
                "{}°: {:.2} K/d (OLR {:.0}, LW {:.0}, SW {:.0})",
                -85 + 10 * i as i32,
                b.0 / b.4,
                b.1 / b.4,
                b.2 / b.4,
                b.3 / b.4
            )
        })
        .collect();
    println!("{tag}: the sea's zonal means: {}", zonal.join("; "));
    // The year's mean map, 0 to 3 K/day from black to white.
    let mut year = vec![0.0; n];
    for (_, c, k, _) in &rows {
        year[*c] += k_day(k) / seasons as f64;
    }
    let cell_at = |lat: f64, lon: f64| -> usize {
        let r = (((lat + 90.0) / 180.0 * grid.rows as f64) as usize).min(grid.rows - 1);
        let col = ((lon.rem_euclid(360.0) / 360.0 * grid.cols as f64) as usize).min(grid.cols - 1);
        r * grid.cols + col
    };
    map_png(
        &out.join(format!("{tag}_cooling.png")),
        &|lat, lon| year[cell_at(lat, lon)],
        &|v| {
            let g = ((v / 3.0).clamp(0.0, 1.0) * 255.0) as u8;
            [g, g, g]
        },
    );
}

/// The chain's last call's season winds, the cells' closure by row and the sea's share as `chain-winds` writes them
/// (`OUT/<tag>_winds.f32`, `_rows.f32`, `_sea.f32`, `_meta.txt`).
fn write_wind_files(
    out: &Path,
    tag: &str,
    state: &vd_terrain::seasons::chain::SeasonState,
    grid: &ClimateGrid,
    share: &[Gf],
) {
    let f32s = |v: &mut Vec<u8>, xs: &[Gf]| {
        for x in xs {
            v.extend_from_slice(&(x.to_f64() as f32).to_le_bytes());
        }
    };
    let mut winds = Vec::new();
    for w in &state.last_season_winds {
        for part in [&w.cell_east, &w.cell_north, &w.dep_east, &w.dep_north] {
            f32s(&mut winds, part);
        }
    }
    std::fs::write(out.join(format!("{tag}_winds.f32")), winds).expect("the winds save");
    // The cells' closure by row and season: transport (W), gross moist stability (J/kg), moist energy (J/kg), mass flux
    // (kg/s), the cells' share, the eddies' share, the zonal temperature (K), then each season's rising branch's sine.
    let mut rows_bytes = Vec::new();
    for w in &state.last_season_winds {
        for part in [
            &w.row_transport,
            &w.row_gms,
            &w.row_h,
            &w.row_psi,
            &w.row_share,
            &w.row_eddy,
            &w.row_t,
        ] {
            f32s(&mut rows_bytes, part);
        }
    }
    for w in &state.last_season_winds {
        f32s(&mut rows_bytes, &[w.rising_sin_lat]);
    }
    std::fs::write(out.join(format!("{tag}_rows.f32")), rows_bytes).expect("the rows save");
    let mut sea_bytes = Vec::new();
    f32s(&mut sea_bytes, share);
    std::fs::write(out.join(format!("{tag}_sea.f32")), sea_bytes).expect("the sea saves");
    std::fs::write(
        out.join(format!("{tag}_meta.txt")),
        format!(
            "seasons {} parts 4 rows {} cols {}\n",
            state.last_season_winds.len(),
            grid.rows,
            grid.cols
        ),
    )
    .expect("the shape saves");
}

fn chain_winds(world: &str, out: &Path, threads: usize) {
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let steps = vd_terrain::solve::Z_STEPS_PER_M;
    let (tag, words, z, ocean, level) = if world == "aquaplanet" {
        let n = fine.node_count();
        (
            "aquaplanet",
            earth_words(),
            vec![-4_000 * steps; n],
            vec![true; n],
            0,
        )
    } else if world == "earth" {
        let bytes = std::fs::read(earth_dir().join("earth_z.bin"))
            .expect("run earth-data VD_EARTH_DIR first: VD_EARTH_DIR/earth_z.bin");
        let z: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) * steps)
            .collect();
        let area: Vec<u64> = (0..fine.node_count() as u32)
            .map(|k| fine.area_m2(k))
            .collect();
        let ocean = vd_terrain::land::ocean_mask(&fine, &z, &area, 0).ocean;
        ("earth", earth_words(), z, ocean, 0)
    } else {
        let a = vd_bins::artifact_file::read(world).expect("the world reads");
        let z: Vec<i32> = a.rows.iter().map(|r| i32::from(r.z_m) * steps).collect();
        let ocean: Vec<bool> = a
            .rows
            .iter()
            .map(|r| {
                (r.receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
                    & vd_terrain::solve::FACIES_SEA
                    != 0
            })
            .collect();
        (
            "home",
            vd_terrain::home::home_solve_words(),
            z,
            ocean,
            i32::from(a.sea_m) * steps,
        )
    };
    let sea = vd_terrain::climate::SeaView {
        level,
        ocean: &ocean,
    };
    let mut state = vd_terrain::seasons::chain::SeasonState::new(&fine, threads);
    // ★ THE BENCH'S SWITCH (B240, W-A): the eddies' share of the transport by law.
    // `1`: both parts; `share`: the cells' share alone; `belts`: the belts' shape alone.
    // `robust` / `robust-share` / `robust-belts`: the same parts by Lapeyre & Held's eq. 11 on the heat engine's work.
    let eddy = std::env::var("VD_BENCH_EDDY_LAW").unwrap_or_default();
    let (robust, part) = match eddy.strip_prefix("robust") {
        Some("") => (true, "1"),
        Some(rest) => (true, rest.trim_start_matches('-')),
        None => (false, eddy.as_str()),
    };
    state.eddy_law = part == "1" || part == "share";
    state.eddy_belts = part == "1" || part == "belts";
    state.eddy_robust = robust;
    // ★ B243: `VD_BENCH_BELTS=momentum` — the belts by the eddies' momentum-flux convergence (the robust law's `D_e`);
    // `VD_BENCH_LOWER=mixed` — the lower branch as deep as the mixed layer.
    state.eddy_momentum = std::env::var("VD_BENCH_BELTS").is_ok_and(|v| v == "momentum");
    state.lower_mixed = std::env::var("VD_BENCH_LOWER").is_ok_and(|v| v == "mixed");
    let clock = std::time::Instant::now();
    let _ = vd_terrain::seasons::chain::seasonal_climate(
        &body,
        &fine,
        &words,
        &z,
        Some(sea),
        threads,
        &mut state,
    );
    println!(
        "{tag}: the chain in {:.0} s, the spin-up {:?}",
        clock.elapsed().as_secs_f64(),
        state.last_spin
    );
    if state.eddy_momentum {
        let scales: Vec<String> = state
            .last_season_winds
            .iter()
            .map(|w| format!("{:.2}", w.belt_scale.to_f64()))
            .collect();
        println!(
            "{tag}: the momentum law's own torque over the cells' easterly torque, by season: {}",
            scales.join(" ")
        );
    }
    let grid = ClimateGrid::new(
        Gf::from_f64(body.ladder().radius_m()),
        vd_terrain::seasons::chain::CLIMATE_ROWS,
    );
    let share = sea_share(&fine, &grid, &ocean);
    write_wind_files(out, tag, &state, &grid, &share);
    // The year's mean of the seasons' speeds over the sea's cells (the shipped reading's own rule), by area.
    let mut sea_speeds: Vec<(f64, f64)> = (0..grid.len())
        .filter(|&i| share[i].to_f64() > 0.5)
        .map(|i| {
            let s = state
                .last_season_winds
                .iter()
                .map(|w| {
                    let e = (w.cell_east[i] + w.dep_east[i]).to_f64();
                    let n = (w.cell_north[i] + w.dep_north[i]).to_f64();
                    e.hypot(n)
                })
                .sum::<f64>()
                / state.last_season_winds.len() as f64;
            (s, grid.area[grid.row(i)].to_f64())
        })
        .collect();
    sea_speeds.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = sea_speeds.iter().map(|x| x.1).sum();
    let at = |q: f64| {
        let mut acc = 0.0;
        for (s, a) in &sea_speeds {
            acc += a;
            if acc >= q * total {
                return *s;
            }
        }
        f64::NAN
    };
    println!(
        "{tag}: the sea's year mean of the seasons' speeds: median {:.1}, 95 % {:.1}, max {:.1} m/s; the maps in {}",
        at(0.5),
        at(0.95),
        sea_speeds.last().map_or(f64::NAN, |x| x.0),
        out.display()
    );
}

/// Pictures of one width stacked top to bottom, a dark band between them (for the owner's side-by-side look).
fn stack(out: &str, inputs: &[String]) {
    let imgs: Vec<image::RgbImage> = inputs
        .iter()
        .map(|p| image::open(p).expect("a picture").to_rgb8())
        .collect();
    let w = imgs
        .iter()
        .map(image::RgbImage::width)
        .max()
        .expect("pictures");
    let band = 12;
    let h: u32 =
        imgs.iter().map(image::RgbImage::height).sum::<u32>() + band * (imgs.len() as u32 - 1);
    let mut canvas = image::RgbImage::from_pixel(w, h, image::Rgb([20, 20, 24]));
    let mut y = 0;
    for img in &imgs {
        image::imageops::overlay(&mut canvas, img, 0, i64::from(y));
        y += img.height() + band;
    }
    canvas.save(out).expect("saves");
}

fn art_maps(art: &str, out: &Path, tag: &str, window: Option<[f64; 4]>) {
    let [lat0, lat1, lon0, lon1] = window.unwrap_or([-90.0, 90.0, 0.0, 360.0]);
    std::fs::create_dir_all(out).expect("the output folder");
    let body = home_planet();
    let fine = MacroLattice::of(&body).expect("the home planet's lattice");
    let a = vd_bins::artifact_file::read(art).expect("the world reads");
    let sea_m = f64::from(a.sea_m);
    let wet = |i: usize| {
        (a.rows[i].receiver_facies >> vd_terrain::artifact::FACIES_SHIFT)
            & vd_terrain::solve::FACIES_SEA
            != 0
    };
    let node_at = |lat: f64, lon: f64| {
        let d = vd_core::glam::DVec3::new(
            lat.to_radians().cos() * lon.to_radians().cos(),
            lat.to_radians().cos() * lon.to_radians().sin(),
            lat.to_radians().sin(),
        );
        vd_bins::drainage_gates::node_under(&fine, d) as usize
    };
    let h = ((f64::from(MAP_W) * (lat1 - lat0) / (lon1 - lon0)).round() as u32).max(1);
    let (mut relief, mut rain, mut rivers, mut waters) = (
        image::RgbImage::new(MAP_W, h),
        image::RgbImage::new(MAP_W, h),
        image::RgbImage::new(MAP_W, h),
        image::RgbImage::new(MAP_W, h),
    );
    // A node's discharge in m³/s: the row's class (mm·m² a year of the body's own year) over that year.
    let year_s = vd_terrain::home::home_solve_words().year_s as f64;
    let q_m3s = |i: usize| {
        vd_terrain::fine::l1::decode_class(a.rows[i].discharge_log, 2) as f64 / 1_000.0 / year_s
    };
    let lake = |i: usize| {
        let r = &a.rows[i];
        !wet(i) && r.water_m != vd_terrain::artifact::DRY_M && r.water_m > r.z_m
    };
    let height = |lat: f64, lon: f64| f64::from(a.rows[node_at(lat, lon)].z_m) - sea_m;
    let step = (lon1 - lon0) / f64::from(MAP_W);
    let km_per_px = 2.0 * std::f64::consts::PI * body.ladder().radius_m() / 1_000.0 * step / 360.0;
    for y in 0..h {
        let lat = lat1 - (f64::from(y) + 0.5) * (lat1 - lat0) / f64::from(h);
        let dlon = (lat.to_radians().cos()).max(0.05);
        for x in 0..MAP_W {
            let lon = lon0 + (f64::from(x) + 0.5) * step;
            let i = node_at(lat, lon);
            let hm = f64::from(a.rows[i].z_m) - sea_m;
            let dzx = (height(lat, lon + step) - height(lat, lon - step))
                / (2.0 * km_per_px * 1_000.0 * dlon);
            let dzy =
                (height(lat + step, lon) - height(lat - step, lon)) / (2.0 * km_per_px * 1_000.0);
            // A light from the north-west, 45° up; the slope exaggerated ten times on the globe (the 8 km ground reads), three
            // times in a window.
            let ex = if window.is_some() { 3.0 } else { 10.0 };
            let (nx, ny, nz) = (-dzx * ex, -dzy * ex, 1.0);
            let l = (nx * nx + ny * ny + nz * nz).sqrt();
            let shade = ((-nx * 0.5 + ny * 0.5 + nz * 0.707) / l).clamp(0.15, 1.0);
            let base: [f64; 3] = if wet(i) {
                [40.0, 60.0, 90.0]
            } else if hm < 300.0 {
                [110.0, 140.0, 90.0]
            } else if hm < 1_000.0 {
                [150.0, 150.0, 100.0]
            } else if hm < 2_500.0 {
                [150.0, 120.0, 90.0]
            } else {
                [200.0, 195.0, 190.0]
            };
            let c = base.map(|v| (v * if wet(i) { 1.0 } else { shade }).round() as u8);
            relief.put_pixel(x, y, image::Rgb(c));
            let r = &a.rows[i];
            let lo = vd_terrain::fine::l1::decode_class(r.rain, 4) as f64;
            let hi = vd_terrain::fine::l1::decode_class(r.rain.saturating_add(1), 4) as f64;
            rain.put_pixel(
                x,
                y,
                image::Rgb(rain_colour(if wet(i) { f64::NAN } else { 0.5 * (lo + hi) })),
            );
            let q = f64::from(r.discharge_log);
            let v = if wet(i) {
                20.0
            } else {
                ((q - 60.0) * 2.0).clamp(0.0, 255.0)
            };
            rivers.put_pixel(
                x,
                y,
                image::Rgb([(v * 0.3) as u8, (v * 0.6) as u8, v as u8]),
            );
            // THE WATERS: the sea dark blue, every lake cyan, the rivers by their discharge over the shaded land.
            let q = q_m3s(i);
            let w = if wet(i) {
                [25, 45, 85]
            } else if lake(i) {
                [60, 200, 230]
            } else if q >= 10_000.0 {
                [40, 90, 255]
            } else if q >= 1_000.0 {
                [70, 130, 245]
            } else if q >= 100.0 {
                [120, 170, 230]
            } else {
                c.map(|v| (f64::from(v) * 0.8) as u8)
            };
            waters.put_pixel(x, y, image::Rgb(w));
        }
    }
    waters
        .save(out.join(format!("{tag}_water.png")))
        .expect("saves");
    // The counts: the lakes' nodes, and the rivers that reach the sea by their discharge at the mouth.
    let lattice_rows = a.rows.len();
    let lake_nodes = (0..lattice_rows).filter(|&i| lake(i)).count();
    let mut mouths = [0usize; 3];
    let mut length = [0usize; 3];
    for i in 0..lattice_rows {
        if wet(i) || lake(i) {
            continue;
        }
        let q = q_m3s(i);
        let class = [100.0, 1_000.0, 10_000.0];
        for (k, &c) in class.iter().enumerate() {
            if q >= c {
                length[k] += 1;
            }
        }
        let f = a.rows[i].receiver_facies;
        if f & vd_terrain::artifact::RECEIVER_NONE == 0 {
            let r =
                fine.neighbours(i as u32)[(f & vd_terrain::artifact::RECEIVER_SLOT_MASK) as usize];
            if r != vd_terrain::macro_lattice::NO_NODE && wet(r as usize) {
                for (k, &c) in class.iter().enumerate() {
                    if q >= c {
                        mouths[k] += 1;
                    }
                }
            }
        }
    }
    let node_km = fine.node_m() / 1_000.0;
    println!(
        "{tag}: the lakes' nodes {lake_nodes} ({:.0} km²); the rivers that reach the sea with ≥ 100 / 1 000 / 10 000 m³/s: {} / {} / {}; their courses ≈ {:.0} / {:.0} / {:.0} km (8 km nodes)",
        lake_nodes as f64 * node_km * node_km,
        mouths[0],
        mouths[1],
        mouths[2],
        length[0] as f64 * node_km,
        length[1] as f64 * node_km,
        length[2] as f64 * node_km
    );
    relief
        .save(out.join(format!("{tag}_relief.png")))
        .expect("saves");
    rain.save(out.join(format!("{tag}_rain.png")))
        .expect("saves");
    rivers
        .save(out.join(format!("{tag}_rivers.png")))
        .expect("saves");
    let mut land_rain: Vec<f64> = (0..a.rows.len())
        .filter(|&i| !wet(i))
        .map(|i| {
            let r = &a.rows[i];
            0.5 * (vd_terrain::fine::l1::decode_class(r.rain, 4) as f64
                + vd_terrain::fine::l1::decode_class(r.rain.saturating_add(1), 4) as f64)
        })
        .collect();
    land_rain.sort_by(f64::total_cmp);
    let dry = land_rain.iter().filter(|&&p| p < 250.0).count();
    println!(
        "{tag}: the land {:.2} % of the nodes; its rain median {:.0} mm/yr (10th {:.0}, 90th {:.0}); under 250 mm {:.1} %; the sea level {sea_m} m",
        100.0 * land_rain.len() as f64 / a.rows.len() as f64,
        land_rain[land_rain.len() / 2],
        land_rain[land_rain.len() / 10],
        land_rain[land_rain.len() * 9 / 10],
        100.0 * dry as f64 / land_rain.len() as f64
    );
    // The land's heights over the sea: the median, the 90th and the top, and the shares over 1, 2 and 3 km.
    let mut land_h: Vec<f64> = (0..a.rows.len())
        .filter(|&i| !wet(i))
        .map(|i| f64::from(a.rows[i].z_m) - sea_m)
        .collect();
    land_h.sort_by(f64::total_cmp);
    let over =
        |m: f64| 100.0 * land_h.iter().filter(|&&v| v > m).count() as f64 / land_h.len() as f64;
    println!(
        "{tag}: the land's height median {:.0} m, 90th {:.0} m, top {:.0} m; over 1 / 2 / 3 km {:.1} / {:.1} / {:.1} %",
        land_h[land_h.len() / 2],
        land_h[land_h.len() * 9 / 10],
        land_h[land_h.len() - 1],
        over(1_000.0),
        over(2_000.0),
        over(3_000.0)
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("earth-data") => earth_data(Path::new(args.get(1).expect("an output folder"))),
        Some("home-s1") => home_s1(
            Path::new(args.get(1).expect("an output folder")),
            args.get(2).expect("the home planet's FILE.art"),
            args.get(3).map_or(90, |r| r.parse().expect("ROWS")),
        ),
        Some("earth-s2") => earth_s2(
            Path::new(args.get(1).expect("an output folder")),
            args.get(2).map_or(90, |r| r.parse().expect("ROWS")),
            args.get(3).map_or(8, |r| r.parse().expect("SEASONS")),
            Switches::parse(args.get(4)),
        ),
        Some("home-s2") => home_s2(
            Path::new(args.get(1).expect("an output folder")),
            args.get(2).expect("the home planet's FILE.art"),
            args.get(3).map_or(90, |r| r.parse().expect("ROWS")),
            args.get(4).map_or(8, |r| r.parse().expect("SEASONS")),
            Switches::parse(args.get(5)),
        ),
        Some("stack") => stack(args.get(1).expect("OUT.png"), &args[2..]),
        Some("climate-digest") => climate_digest(
            args.get(1).expect("FILE.art"),
            args.get(2).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("chain-fixed") => chain_fixed(
            args.get(1).expect("FILE.art"),
            args.get(2).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("art-maps") => art_maps(
            args.get(1).expect("FILE.art"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or("world", String::as_str),
            (args.len() >= 8).then(|| [4, 5, 6, 7].map(|k| args[k].parse().expect("a degree"))),
        ),
        Some("export-latlon") => export_latlon(
            args.get(1).expect("FILE.art"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or(32, |r| r.parse().expect("NLAT")),
            args.get(4).map_or(64, |r| r.parse().expect("NLON")),
        ),
        Some("chain-winds") => chain_winds(
            args.get(1).expect("FILE.art or earth"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("chain-cover") => chain_cover(
            args.get(1).expect("FILE.art"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("chain-bl") => chain_bl(
            args.get(1).expect("FILE.art"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("chain-cool") => chain_cool(
            args.get(1).expect("FILE.art or aquaplanet"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("chain-lcl") => chain_lcl(
            args.get(1).expect("FILE.art"),
            Path::new(args.get(2).expect("an output folder")),
            args.get(3).map_or(14, |t| t.parse().expect("threads")),
        ),
        Some("earth-s1") => earth_s1(
            Path::new(args.get(1).expect("an output folder")),
            args.get(2).map_or(90, |r| r.parse().expect("ROWS")),
        ),
        _ => eprintln!("modes: earth-data DIR | earth-s1 DIR [ROWS] | home-s1 DIR FILE.art [ROWS]"),
    }
}
