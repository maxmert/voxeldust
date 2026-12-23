//! ★ THE DUST CENSUS (the weather design's WQ16, 2026-12-19, after B412 "Accept, then dust"): where on the home planet's
//! stored world the season's wind can lift a soil grain at all — read only, nothing solved or written.
//!
//! For each land node of the stored rows and each season of the stored climate record: the season's surface wind `U` of the
//! node's climate cell (taken at 10 m), the bare bed's friction velocity `u* = κU/ln(z/z₀)` with the bed's own grain
//! roughness `z₀ = d/30` (Nikuradse), the wind's turbulence `σ_u = 2.5 u*` (Garratt 1992, the design's row 7), and the
//! threshold friction velocity of a grain `d` by Shao & Lu 2000, `u*t = √(A_N (σ_p g d + γ/(ρ_a d)))` (A_N 0.0123, γ 3·10⁻⁴
//! kg/s², σ_p the grain's density over the air's). The share of the season's time the wind is past the threshold is
//! `1 − Φ((U_t − U)/σ_u)` with `U_t` the wind at 10 m that gives `u*t`. Printed for the most erodible grain (75 µm), dune sand
//! (250 µm) and the beach's 340 µm, over all land and over dry land (the row's rain under 250 mm a year), as the land's
//! share where a season passes 1 % and 10 % of its time, and the largest.
//!
//! `VD_REALM_STORE=<the home planet's store file, the cluster down> cargo run --release -p vd-bins --example dust_census`

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::artifact::{FACIES_SHIFT, TILE_EDGE, coast_word};
use vd_terrain::seasons::grid::{ClimateGrid, unit};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
const KAPPA: f64 = 0.4;
const A_N: f64 = 0.0123;
const GAMMA: f64 = 3.0e-4;
const GRAIN_DENSITY: f64 = 2650.0;
const AIR_DENSITY: f64 = 1.2;
const GRAVITY: f64 = 9.82;
const SIGMA_PER_USTAR: f64 = 2.5;
const Z_M: f64 = 10.0;
const GRAINS_M: [f64; 3] = [75.0e-6, 250.0e-6, 340.0e-6];
const DRY_MM: f64 = 250.0;

fn phi(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 through erf.
    let z = x / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + y.copysign(z))
}

/// The share of time the wind at 10 m of mean `u` is past the threshold for a grain `d`.
fn share_past(u: f64, d: f64) -> f64 {
    let z0 = d / 30.0;
    let log = (Z_M / z0).ln();
    let ustar_t = (A_N * (GRAIN_DENSITY / AIR_DENSITY * GRAVITY * d + GAMMA / (AIR_DENSITY * d))).sqrt();
    let u_t = ustar_t / KAPPA * log;
    let sigma = SIGMA_PER_USTAR * KAPPA * u / log;
    if sigma <= 0.0 {
        return 0.0;
    }
    1.0 - phi((u_t - u) / sigma)
}

fn main() {
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let realm = RealmId::Planet(body.seed());
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let wind = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()).expect("the climate record is stored");
    let grid = ClimateGrid::new(vd_terrain::gf::Gf::from_f64(body.ladder().radius_m()), wind.rows as usize);
    let seasons = wind.seasons as usize;
    let cells = grid.len();
    for (d, &grain) in GRAINS_M.iter().enumerate() {
        let ustar_t = (A_N * (GRAIN_DENSITY / AIR_DENSITY * GRAVITY * grain + GAMMA / (AIR_DENSITY * grain))).sqrt();
        let u_t = ustar_t / KAPPA * (Z_M / (grain / 30.0)).ln();
        if d == 0 {
            println!("THE DUST CENSUS — {} cells, {seasons} seasons; the threshold at 10 m by grain:", cells);
        }
        println!("  {:>4.0} µm: u*t {:.3} m/s, U10 threshold {:.2} m/s", grain * 1.0e6, ustar_t, u_t);
    }
    let per_face = (artifact.node_count() / 6) as u32;
    let edge = (f64::from(per_face)).sqrt().round() as u32;
    let tiles = artifact.tiles_per_edge();
    // [grain][all, dry]: land nodes; nodes past 1 %, past 10 %; the largest share; the mean share.
    let mut land = [0u64; 2];
    let mut past1 = [[0u64; 2]; 3];
    let mut past10 = [[0u64; 2]; 3];
    let mut most = [[0.0f64; 2]; 3];
    let mut mean = [[0.0f64; 2]; 3];
    let mut speeds: Vec<f64> = Vec::new();
    for face in Face::ALL {
        for ty in 0..tiles {
            for tx in 0..tiles {
                let tile = artifact.tile(face, tx, ty);
                let width = (edge - tx * TILE_EDGE).min(TILE_EDGE);
                for (k, row) in tile.rows.iter().enumerate() {
                    if coast_word(row.receiver_facies >> FACIES_SHIFT) != 0 {
                        continue;
                    }
                    let (i, j) = (tx * TILE_EDGE + k as u32 % width, ty * TILE_EDGE + k as u32 / width);
                    let node = u32::from(face.index()) * per_face + j * edge + i;
                    let cell = grid.cell_at(unit(lattice.direction(node)));
                    let rain_mm = 2f64.powf(f64::from(row.rain) / 16.0) - 1.0;
                    let dry = rain_mm < DRY_MM;
                    let mut best = [0.0f64; 3];
                    let mut sum = [0.0f64; 3];
                    for s in 0..seasons {
                        let at = s * cells + cell;
                        let e = f64::from(wind.season_east_cms[at]) / 100.0;
                        let n = f64::from(wind.season_north_cms[at]) / 100.0;
                        let u = e.hypot(n);
                        if speeds.len() < 4_000_000 {
                            speeds.push(u);
                        }
                        for (g, &grain) in GRAINS_M.iter().enumerate() {
                            let p = share_past(u, grain);
                            best[g] = best[g].max(p);
                            sum[g] += p / seasons as f64;
                        }
                    }
                    for class in [0usize, 1] {
                        if class == 1 && !dry {
                            continue;
                        }
                        land[class] += 1;
                        for g in 0..3 {
                            past1[g][class] += u64::from(best[g] > 0.01);
                            past10[g][class] += u64::from(best[g] > 0.10);
                            most[g][class] = most[g][class].max(best[g]);
                            mean[g][class] += sum[g];
                        }
                    }
                }
            }
        }
    }
    speeds.sort_by(f64::total_cmp);
    let q = |p: f64| speeds.get(((speeds.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
    println!(
        "  the land's season winds (node-seasons): p50 {:.2}, p90 {:.2}, p99 {:.2}, max {:.2} m/s",
        q(0.5),
        q(0.9),
        q(0.99),
        q(1.0)
    );
    println!("  land nodes {}, dry (rain < {DRY_MM} mm/yr) {} ({:.1} %)", land[0], land[1], 100.0 * land[1] as f64 / land[0] as f64);
    for (g, &grain) in GRAINS_M.iter().enumerate() {
        for (class, name) in [(0usize, "all land"), (1, "dry land")] {
            let n = land[class].max(1) as f64;
            println!(
                "  {:>4.0} µm, {name:>8}: a season past 1 % of its time on {:.2} %, past 10 % on {:.3} %; the year's mean share {:.2e}; the largest {:.3}",
                grain * 1.0e6,
                100.0 * past1[g][class] as f64 / n,
                100.0 * past10[g][class] as f64 / n,
                mean[g][class] / n,
                most[g][class]
            );
        }
    }
}
