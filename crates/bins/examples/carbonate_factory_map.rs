//! ★ THE CARBONATE FACTORY MAP (ruling B235; the study `docs/investigation/2026-11-11/carbonate_production_sources.md` §10
//! Q1): where the home planet's sea lies inside each carbonate factory's published temperature window. A bench only, read
//! from the STORED climate record: nothing is solved and nothing is written to the world.
//!
//! **How a sea node is read.** Exactly as the game reads the plants' climate
//! ([`vd_terrain::substance::CoverClimate::climate`]): the node's own annual mean (its row's temperature class — over the
//! ocean the air at the sea's surface) plus its climate cell's seasonal anomaly, read over the four cells round it (the
//! grid's bilinear reading, so no cell edge is drawn); its coldest and warmest of the record's seasons are the yearly
//! minimum and the summer. The record's temperature is the seasonal energy balance's ONE temperature a 2° cell, the
//! surface air at the sea's level: over the open sea the mixed layer's, the SST's stand-in. A cell holding land and sea
//! blends their heat capacities (`seasons::balance::capacity_j_m2_k`), so a sea node in a land-heavy cell swings with its
//! land (warmer summers, colder winters); the bench reports the windows apart for open-sea cells (sea share ≥ 0.9, by the
//! bilinear reading of each cell's sea share over its nodes) and land-heavy cells (under 0.5).
//!
//! **The windows** (Laugié et al. 2019, *Sci. Rep.* 9, 16432; Earth's biota the stated model, as B176 Q2 for plants):
//! - TROPICAL (photozoan-T, the reefs): the yearly minimum at least 18 °C (persistence) and the summer from 24 °C
//!   (production) to 30.5 °C (the most it withstands);
//! - COOL (heterozoan-C): every season inside 0–28 °C (its observed range; "no specific SST values could be determined");
//! - outside both: COLD (a season under 0 °C) or HOT (a summer over 28 °C without the tropical window).
//!
//! **The shelf** is the sea floor shallower than the keep-up depth's range (the study §2.2: 48, 83 and 250 m), each sea
//! node's depth its row's ground under the sea's level (the 8 km node's mean).
//!
//! Prints the sea's and the shelf's shares inside each window, the coastal split, the temperatures' spread and the warmest
//! winters. Writes `OUT_DIR/factory_map.png` (an even longitude–latitude picture, longitude 0 at the left edge: tropical
//! orange-red, cool teal, cold pale blue, hot purple; bright on the shelf to 250 m, dark beyond; land grey) and
//! `OUT_DIR/factory_tmin.png`, `OUT_DIR/factory_tmax.png` (the yearly minimum and the summer in 2 K bands, the windows'
//! thresholds black).
//!
//! `VD_REALM_STORE=<a copy-on-write clone of the home planet's store file, the cluster down> cargo run --release -p vd-bins
//! --example carbonate_factory_map -- OUT_DIR [--threads N]`

use std::path::Path;

use vd_core::pose::RealmId;
use vd_terrain::artifact::{FACIES_SHIFT, Row};
use vd_terrain::gf::Gf;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::seasons::grid::{ClimateGrid, unit};
use vd_terrain::solve::FACIES_SEA;
use vd_terrain::substance::{CoverClimate, SubstanceWords};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// Laugié et al. 2019: the tropical factory's yearly minimum (persistence), its summer (production) and its upper limit, °C.
const T_PERSIST_C: f64 = 18.0;
const T_SUMMER_C: f64 = 24.0;
const T_MAX_C: f64 = 30.5;
/// Laugié et al. 2019: the cool-water factory's observed range, °C.
const C_LOW_C: f64 = 0.0;
const C_HIGH_C: f64 = 28.0;
/// The keep-up depth's range, m (the study §2.2: turbid, mid-range, clear water).
const KEEP_UP_M: [i32; 3] = [48, 83, 250];
/// The pictures' width (a quarter degree a pixel).
const MAP_W: u32 = 1_440;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Window {
    Tropical,
    Cool,
    Cold,
    Hot,
}

const WINDOWS: [Window; 4] = [Window::Tropical, Window::Cool, Window::Cold, Window::Hot];

impl Window {
    fn of(tc: f64, tw: f64) -> Window {
        if tc >= T_PERSIST_C && (T_SUMMER_C..=T_MAX_C).contains(&tw) {
            Window::Tropical
        } else if tc >= C_LOW_C && tw <= C_HIGH_C {
            Window::Cool
        } else if tc < C_LOW_C {
            Window::Cold
        } else {
            Window::Hot
        }
    }

    fn name(self) -> &'static str {
        match self {
            Window::Tropical => "tropical (T: min ≥ 18, summer 24–30.5 °C)",
            Window::Cool => "cool only (C: 0–28 °C all year, not T)",
            Window::Cold => "cold (a season under 0 °C)",
            Window::Hot => "hot (a summer over 28 °C, not T)",
        }
    }

    fn colour(self, shelf: bool) -> [u8; 3] {
        match (self, shelf) {
            (Window::Tropical, true) => [255, 110, 60],
            (Window::Tropical, false) => [150, 60, 30],
            (Window::Cool, true) => [60, 200, 170],
            (Window::Cool, false) => [25, 95, 90],
            (Window::Cold, true) => [215, 230, 250],
            (Window::Cold, false) => [120, 135, 160],
            (Window::Hot, true) => [190, 90, 220],
            (Window::Hot, false) => [100, 45, 120],
        }
    }
}

/// A selection of nodes.
type Keep<'a> = &'a dyn Fn(&Node) -> bool;

/// One node's reading.
#[derive(Clone, Copy)]
struct Node {
    sea: bool,
    depth_m: i32,
    tc: f64,
    tw: f64,
    area: f64,
    sea_share: f64,
}

fn is_sea(row: Row) -> bool {
    (row.receiver_facies >> FACIES_SHIFT) & FACIES_SEA != 0
}

fn gf_dir(d: [f64; 3]) -> [Gf; 3] {
    d.map(Gf::from_f64)
}

/// The node holding a unit direction: its face, the face's tangents, the inverse bend, the cell.
fn node_at(lattice: &MacroLattice, d: [f64; 3]) -> u32 {
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let edge = lattice.edge as i32;
    let cell = |x: f64| {
        (((vd_seed::bend::unbend(x) + 1.0) * 0.5 * f64::from(edge)).floor() as i32)
            .clamp(0, edge - 1)
    };
    lattice.index(face, cell(t), cell(s))
}

fn dir_of_lat_lon(lat_deg: f64, lon_deg: f64) -> [f64; 3] {
    let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
    [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
}

fn lat_lon_of(d: [f64; 3]) -> (f64, f64) {
    (
        d[2].clamp(-1.0, 1.0).asin().to_degrees(),
        d[1].atan2(d[0]).to_degrees().rem_euclid(360.0),
    )
}

fn node_dir(lattice: &MacroLattice, node: u32) -> [f64; 3] {
    unit(lattice.direction(node)).map(Gf::to_f64)
}

/// A temperature's colour in 2 K bands from −10 to 34 °C (cold blue through white to red), black at a threshold.
fn band_colour(t: f64, thresholds: &[f64]) -> [u8; 3] {
    if thresholds.iter().any(|&th| (t - th).abs() < 0.12) {
        return [0, 0, 0];
    }
    const STOPS: [(f64, [f64; 3]); 5] = [
        (-10.0, [40.0, 60.0, 160.0]),
        (5.0, [120.0, 180.0, 230.0]),
        (15.0, [245.0, 245.0, 235.0]),
        (24.0, [245.0, 170.0, 80.0]),
        (34.0, [170.0, 20.0, 30.0]),
    ];
    let banded = (t / 2.0).floor() * 2.0 + 1.0;
    let x = banded.clamp(STOPS[0].0, STOPS[STOPS.len() - 1].0);
    let mut c = STOPS[STOPS.len() - 1].1;
    for w in STOPS.windows(2) {
        if x <= w[1].0 {
            let f = (x - w[0].0) / (w[1].0 - w[0].0);
            c = [0, 1, 2].map(|k| w[0].1[k] + (w[1].1[k] - w[0].1[k]) * f);
            break;
        }
    }
    c.map(|v| v.round() as u8)
}

const LAND: [u8; 3] = [200, 200, 195];

fn pct(part: f64, whole: f64) -> f64 {
    if whole > 0.0 {
        100.0 * part / whole
    } else {
        0.0
    }
}

/// The share of `nodes` (by area) passing `keep`, and each window's share of those.
fn window_shares(nodes: &[Node], keep: &dyn Fn(&Node) -> bool) -> (f64, [f64; 4]) {
    let mut total = 0.0;
    let mut by = [0.0; 4];
    for n in nodes.iter().filter(|n| n.sea && keep(n)) {
        total += n.area;
        let w = Window::of(n.tc, n.tw);
        let k = WINDOWS.iter().position(|&x| x == w).expect("a window");
        by[k] += n.area;
    }
    (total, by.map(|a| pct(a, total)))
}

fn quantile(sorted: &[(f64, f64)], q: f64) -> f64 {
    let total: f64 = sorted.iter().map(|s| s.1).sum();
    let mut run = 0.0;
    for &(v, a) in sorted {
        run += a;
        if run >= q * total {
            return v;
        }
    }
    sorted.last().map_or(f64::NAN, |s| s.0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = Path::new(args.first().expect("OUT_DIR [--threads N]")).to_path_buf();
    std::fs::create_dir_all(&out).expect("the output folder");
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .map_or(6, |v| v.parse().expect("a thread count"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");
    let words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let realm = RealmId::Planet(body.seed());
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .expect("the stored climate record (the sea's wind, version 12)");
    let sub_words = SubstanceWords::of(&words);
    let climate = CoverClimate::new(&record, &sub_words, artifact.sea_m)
        .expect("the record holds each season's air");
    let grid = ClimateGrid::new(Gf::ONE, record.rows as usize);
    let n = lattice.node_count();
    let sea_m = i32::from(artifact.sea_m);
    println!(
        "THE CARBONATE FACTORY MAP (B235): {realm:?}, {n} nodes, the record's {} seasons on {} rows × {} columns of \
         climate cells; the sea at {sea_m} m",
        record.seasons,
        record.rows,
        2 * record.rows
    );

    // The node lookup checked against the lattice's own directions (every 997th node).
    let misses = (0..n as u32)
        .step_by(997)
        .filter(|&k| node_at(&lattice, node_dir(&lattice, k)) != k)
        .count();
    assert_eq!(misses, 0, "the direction → node lookup returns each node");

    // Each climate cell's sea share over its nodes (by area), then each node's by the bilinear reading.
    let cell_of: Vec<usize> = vd_terrain::par::map(n, threads, |i| {
        grid.cell_at(unit(lattice.direction(i as u32)))
    });
    let cells = grid.rows * 2 * grid.rows;
    let mut cell_area = vec![0.0f64; cells];
    let mut cell_sea = vec![0.0f64; cells];
    for (i, &c) in cell_of.iter().enumerate() {
        let a = lattice.area_m2(i as u32) as f64;
        cell_area[c] += a;
        if is_sea(artifact.rows[i]) {
            cell_sea[c] += a;
        }
    }
    let cell_share: Vec<f64> = (0..cells)
        .map(|c| pct(cell_sea[c], cell_area[c]) / 100.0)
        .collect();
    let nodes: Vec<Node> = vd_terrain::par::map(n, threads, |i| {
        let row = artifact.rows[i];
        let d = unit(lattice.direction(i as u32));
        let sea = is_sea(row);
        let (tc, tw) = if sea {
            climate
                .climate(d, row)
                .map_or((f64::NAN, f64::NAN), |p| (p.tc_c.to_f64(), p.tw_c.to_f64()))
        } else {
            (f64::NAN, f64::NAN)
        };
        let sea_share: f64 = grid
            .reading(d)
            .iter()
            .map(|&(c, w)| w.to_f64() * cell_share[c])
            .sum();
        Node {
            sea,
            depth_m: sea_m - i32::from(row.z_m),
            tc,
            tw,
            area: lattice.area_m2(i as u32) as f64,
            sea_share,
        }
    });

    // The numbers.
    let globe: f64 = nodes.iter().map(|n| n.area).sum();
    let (sea_area, sea_by) = window_shares(&nodes, &|_| true);
    println!(
        "the sea {:.2} % of the globe; by window (share of the sea):",
        pct(sea_area, globe)
    );
    for (k, w) in WINDOWS.iter().enumerate() {
        println!("  {:<44} {:6.2} %", w.name(), sea_by[k]);
    }
    let c_range: f64 = nodes
        .iter()
        .filter(|n| n.sea && n.tc >= C_LOW_C && n.tw <= C_HIGH_C)
        .map(|n| n.area)
        .sum();
    println!(
        "  the C range 0–28 °C all year, tropical included: {:.2} % of the sea",
        pct(c_range, sea_area)
    );
    for &z in &KEEP_UP_M {
        let (shelf, by) = window_shares(&nodes, &|n| n.depth_m <= z);
        println!(
            "the shelf to {z} m: {:.2} % of the sea; tropical {:.2} %, cool {:.2} %, cold {:.2} %, hot {:.2} % of it",
            pct(shelf, sea_area),
            by[0],
            by[1],
            by[2],
            by[3]
        );
    }
    let open = |n: &Node| n.sea_share >= 0.9;
    let mixed = |n: &Node| (0.5..0.9).contains(&n.sea_share);
    let landish = |n: &Node| n.sea_share < 0.5;
    let groups: [(&str, Keep<'_>); 3] = [
        ("open-sea cells (sea share ≥ 0.9)", &open),
        ("mixed cells (0.5–0.9)", &mixed),
        ("land-heavy cells (under 0.5)", &landish),
    ];
    for (label, keep) in groups {
        let (part, by) = window_shares(&nodes, keep);
        let (shelf, sby) = window_shares(&nodes, &|n| keep(n) && n.depth_m <= KEEP_UP_M[2]);
        println!(
            "{label}: {:.2} % of the sea (T {:.2} / C {:.2} / cold {:.2} / hot {:.2} %); its shelf to 250 m {:.2} % of the \
             sea (T {:.2} / C {:.2} / cold {:.2} / hot {:.2} %)",
            pct(part, sea_area),
            by[0],
            by[1],
            by[2],
            by[3],
            pct(shelf, sea_area),
            sby[0],
            sby[1],
            sby[2],
            sby[3]
        );
    }
    let mut tcs: Vec<(f64, f64)> = nodes
        .iter()
        .filter(|n| n.sea)
        .map(|n| (n.tc, n.area))
        .collect();
    let mut tws: Vec<(f64, f64)> = nodes
        .iter()
        .filter(|n| n.sea)
        .map(|n| (n.tw, n.area))
        .collect();
    tcs.sort_by(|a, b| a.0.total_cmp(&b.0));
    tws.sort_by(|a, b| a.0.total_cmp(&b.0));
    println!(
        "the sea's yearly minimum °C: 1 % {:.2}, 10 % {:.2}, 50 % {:.2}, 90 % {:.2}, 99 % {:.2}, max {:.2}",
        quantile(&tcs, 0.01),
        quantile(&tcs, 0.1),
        quantile(&tcs, 0.5),
        quantile(&tcs, 0.9),
        quantile(&tcs, 0.99),
        tcs.last().map_or(f64::NAN, |t| t.0)
    );
    println!(
        "the sea's summer °C:         1 % {:.2}, 10 % {:.2}, 50 % {:.2}, 90 % {:.2}, 99 % {:.2}, max {:.2}",
        quantile(&tws, 0.01),
        quantile(&tws, 0.1),
        quantile(&tws, 0.5),
        quantile(&tws, 0.9),
        quantile(&tws, 0.99),
        tws.last().map_or(f64::NAN, |t| t.0)
    );
    let share_where = |f: &dyn Fn(&Node) -> bool| {
        pct(
            nodes
                .iter()
                .filter(|n| n.sea && f(n))
                .map(|n| n.area)
                .sum::<f64>()
                + 0.0,
            sea_area,
        )
    };
    println!(
        "the sea with a yearly minimum ≥ 18 °C: {:.3} %; a summer ≥ 24 °C: {:.3} %; both: {:.3} %; a summer over 28 °C: \
         {:.3} %",
        share_where(&|n| n.tc >= T_PERSIST_C),
        share_where(&|n| n.tw >= T_SUMMER_C),
        share_where(&|n| n.tc >= T_PERSIST_C && n.tw >= T_SUMMER_C),
        share_where(&|n| n.tw > C_HIGH_C)
    );
    let mut warmest: Vec<usize> = (0..n).filter(|&i| nodes[i].sea).collect();
    warmest.sort_by(|&a, &b| nodes[b].tc.total_cmp(&nodes[a].tc).then(a.cmp(&b)));
    println!("the warmest winters (node, lat, lon, min / summer °C, depth m, cell sea share):");
    for &i in warmest.iter().take(5) {
        let (lat, lon) = lat_lon_of(node_dir(&lattice, i as u32));
        let m = &nodes[i];
        println!(
            "  {i}: {lat:6.2}°, {lon:6.2}°, {:.2} / {:.2}, {} m, {:.2}",
            m.tc, m.tw, m.depth_m, m.sea_share
        );
    }

    // The pictures: each pixel's own direction for the cells' seasons, its node's row for the annual mean and the depth.
    let h = MAP_W / 2;
    // Each sea pixel: its yearly minimum and summer, on the shelf or not, and the two terms of the reading apart (B233: which
    // one draws the climate grid) — the row's annual mean and the coldest season's anomaly over it.
    let pixels: Vec<Option<(f64, f64, bool, f64)>> =
        vd_terrain::par::map((MAP_W * h) as usize, threads, |p| {
            let (x, y) = (p as u32 % MAP_W, p as u32 / MAP_W);
            let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
            let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(MAP_W);
            let d = dir_of_lat_lon(lat, lon);
            let node = node_at(&lattice, d) as usize;
            let row = artifact.rows[node];
            if !is_sea(row) {
                return None;
            }
            let pc = climate.climate(gf_dir(d), row)?;
            Some((
                pc.tc_c.to_f64(),
                pc.tw_c.to_f64(),
                nodes[node].depth_m <= KEEP_UP_M[2],
                vd_terrain::substance::temperature_k(row).to_f64() - 273.15,
            ))
        });
    let blank = || image::RgbImage::new(MAP_W, h);
    let (mut map, mut tmin, mut tmax, mut tann, mut anom) =
        (blank(), blank(), blank(), blank(), blank());
    for (p, px) in pixels.iter().enumerate() {
        let (x, y) = (p as u32 % MAP_W, p as u32 / MAP_W);
        let colours = match *px {
            Some((tc, tw, shelf, ta)) => [
                Window::of(tc, tw).colour(shelf),
                band_colour(tc, &[T_PERSIST_C, C_LOW_C]),
                band_colour(tw, &[T_SUMMER_C, C_HIGH_C]),
                band_colour(ta, &[]),
                // The anomaly in quarter-kelvin bands about the ramp's middle (15 °C), so its own pattern shows.
                band_colour(15.0 + 8.0 * (tc - ta), &[]),
            ],
            None => [LAND; 5],
        };
        for (img, c) in [&mut map, &mut tmin, &mut tmax, &mut tann, &mut anom]
            .into_iter()
            .zip(colours)
        {
            img.put_pixel(x, y, image::Rgb(c));
        }
    }
    for (img, name) in [
        (&map, "factory_map.png"),
        (&tmin, "factory_tmin.png"),
        (&tmax, "factory_tmax.png"),
        (&tann, "factory_tann.png"),
        (&anom, "factory_anom.png"),
    ] {
        img.save(out.join(name)).expect("the picture saves");
    }
    println!(
        "wrote {}/factory_map.png, factory_tmin.png, factory_tmax.png, factory_tann.png (the row's annual mean), \
         factory_anom.png (the coldest season's anomaly, quarter-kelvin bands) ({MAP_W} × {h}, a quarter degree a pixel)",
        out.display()
    );
}
