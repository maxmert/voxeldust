//! ★ THE BLOOM SEASON AS MAPS ON THE STORED HOME PLANET (ruling B234; the sources study
//! `docs/investigation/2026-11-11/meadow_flowers_sources.md` §3 and Q2). A READING, NOT A DRAWING: no flower is drawn, nothing
//! is written to the store, nothing crosses, the world does not move. The stored artifact and the stored climate record (the
//! one the planet's shard keeps beside its artifact, read with the cluster DOWN, through a copy-on-write clone of the store
//! file) are read as the game reads them, and three published rules run per 8 km land node, per season of the record:
//!
//! - **THE THERMAL TIME** over a base `T_b` = [`T_BASE_C`] (Rauschkolb et al. 2025, Funct. Ecol., 87 wild herbaceous species:
//!   a base near 4 °C served most of them; [2], an abstract): `d·max(T − T_b, 0)` degree-days a season, `T` the node's annual
//!   mean (its row) plus its climate cell's seasonal anomaly, as [`vd_terrain::substance::plant_climate`] reads it (the
//!   season's mean: no daily spread, stated), `d` the season's days.
//! - **THE GREEN SEASON** (the grass grows): the thermal time positive AND the water adequate — FAO's agro-ecological
//!   zoning (FAO Soils Bulletin 73, ch. 2: the season's rain `P ≥ ½·PET` [S]) extended by the soil's stored water (FAO:
//!   "soil moisture storage must be considered") read as B221's bucket (Manabe 1969; the node's soil × 0.15; the critical fill
//!   0.75): the ground evaporating at least half its potential, `min(θ/0.75, 1) ≥ ½`. Else DORMANT: cold (no thermal time)
//!   or dry (thermal time, no water).
//! - **THE BLOOM WINDOW** by the published first-flowering thresholds (Last & Roberts 2012, Sibbaldia 10, Table 4, 120
//!   species at the Royal Botanic Garden Edinburgh, the spring-warming model, degree-days from 1 January [S]): the cohort
//!   whose base is −0.5 … +0.4 °C (the largest) first flowers between [`WINDOW_FIRST_DD`] (*Crocus vernus*) and
//!   [`WINDOW_LAST_DD`] (*Buddleja davidii*) degree-days over [`WINDOW_BASE_C`]. A node's window is the seasons whose
//!   thermal time over that base, counted afresh from the end of every dormant season (cold or dry: the growing period's
//!   start, FAO's; Last & Roberts's start date is the date the air reaches the base), overlaps that band. A node green all
//!   year has no start for a spring-warming model: no window is stated there (flowering by water, OUT). Two starts were
//!   tried and refused on the maps (B233): the coldest season (the record's whole-kelvin seasons tie, and the tie followed
//!   the 2° climate cells' edges) and the hemisphere's winter solstice (a step along the equator).
//!
//! **THE MAPS** (even longitude–latitude, `MAP_W` wide, 1 440 by default; every map's water the sea blue-grey and the lakes
//! blue, land with no plants dark grey): `TAG_form.png` (the life form: Bare dark grey, Desert sand, Tundra pale violet,
//! Grass yellow-green, Scrub olive, Broadleaf green, Conifer dark green); `TAG_thermal.png` (a 4 × 4 sheet of the seasons in
//! the record's order, row by row, season 0 top left: each season's thermal time on an inferno ramp from 0 to
//! `(35 − T_b)·d`); `TAG_thermal_year.png` (the year's sum, 0 … `(35 − T_b)·year`); `TAG_green.png` (the sheet: green the
//! green season, pale blue cold-dormant, tan dry-dormant); `TAG_green_count.png` (the green seasons, 0 … all, inferno);
//! `TAG_bloom.png` (the sheet: magenta the window on grass and tundra, mauve the window under the other forms, dull green
//! green outside it, near black dormant, teal green all year); `TAG_bloom_count.png` (the window's seasons, inferno; teal green
//! all year); `TAG_bloom_start.png` (the window's first season, a hue wheel over the year; teal green all year).
//!
//! `VD_REALM_STORE=<a clone of the home planet's store file, the cluster down> cargo run --release -p vd-bins --example
//! bloom_bench -- OUT_DIR TAG [MAP_W] [CORES]`

use std::path::Path;

use vd_core::pose::RealmId;
use vd_terrain::gf::Gf;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::substance::{
    BUCKET_CRITICAL_FILL, BUCKET_WATER_PER_M, Context, CoverClimate, Ground, LifeForm,
    SaturationCurve, SubstanceWords, bucket_flows, is_lake, is_sea, pet_ratio, rain_mm_yr,
    temperature_k,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// ★ THE THERMAL TIME'S BASE, °C (Rauschkolb et al. 2025: a base near 4 °C served most of 87 wild herbaceous species'
/// leaf-out and flowering onset; [2], to be read at source).
const T_BASE_C: f64 = 4.0;
/// ★ FAO's WATER TEST: a season's rain at least this share of its potential evaporation (FAO Soils Bulletin 73, ch. 2).
const FAO_HALF: f64 = 0.5;
/// ★ THE WINDOW'S COHORT (Last & Roberts 2012, Table 4): its base, °C (the cohort −0.5 … +0.4 °C) ...
const WINDOW_BASE_C: f64 = 0.0;
/// ... its earliest first flowering, degree-days (*Crocus vernus*, 85) ...
const WINDOW_FIRST_DD: f64 = 85.0;
/// ... and its latest (*Buddleja davidii*, 1 900).
const WINDOW_LAST_DD: f64 = 1_900.0;
/// The hottest season the thermal maps' ramp reaches, °C (a drawing scale, not a law).
const RAMP_TOP_C: f64 = 35.0;

const SEA_RGB: [u8; 3] = [72, 92, 122];
const LAKE_RGB: [u8; 3] = [110, 150, 210];
const BARE_RGB: [u8; 3] = [60, 60, 60];
const TEAL_RGB: [u8; 3] = [60, 135, 135];

/// Why a node has no bloom window, or that it has one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Window {
    /// The band's seasons, as a mask (may be empty: too little heat, or never green inside the band).
    Seasons(u32),
    /// Green all year: no dormancy for a spring-warming model to start from.
    NoDormancy,
}

/// One land node's readings.
#[derive(Clone)]
struct Node {
    form: LifeForm,
    /// The node's area, m².
    area: f64,
    /// Each season's thermal time over [`T_BASE_C`], degree-days.
    tt: Vec<f64>,
    /// The green seasons, the cold-dormant and the dry-dormant, as masks.
    green: u32,
    cold: u32,
    dry: u32,
    /// The green seasons with FAO's own 5 °C in place of [`T_BASE_C`] (a reading beside).
    green5: u32,
    window: Window,
}

/// A choice of nodes for the census.
type Pick<'a> = &'a dyn Fn(&Node) -> bool;

/// What a map pixel shows: water, land without plants, or a land node.
#[derive(Clone, Copy)]
enum Cell {
    Sea,
    Lake,
    Bare,
    Land(usize),
}

fn ramp(t: f64) -> [u8; 3] {
    // An inferno-like ramp, near black → purple → red → orange → pale yellow (`substance_bench`'s).
    let t = t.clamp(0.0, 1.0);
    let stops = [
        [25.0, 10.0, 40.0],
        [115.0, 30.0, 105.0],
        [205.0, 65.0, 60.0],
        [245.0, 155.0, 40.0],
        [252.0, 250.0, 165.0],
    ];
    let x = t * 4.0;
    let k = (x.floor() as usize).min(3);
    let f = x - k as f64;
    let c = |j: usize| (stops[k][j] * (1.0 - f) + stops[k + 1][j] * f).round() as u8;
    [c(0), c(1), c(2)]
}

/// A hue wheel at `t` in `[0, 1)` (full saturation, full value).
fn hue(t: f64) -> [u8; 3] {
    let h = (t.rem_euclid(1.0)) * 6.0;
    let k = h.floor();
    let f = h - k;
    let (r, g, b) = match k as u32 {
        0 => (1.0, f, 0.0),
        1 => (1.0 - f, 1.0, 0.0),
        2 => (0.0, 1.0, f),
        3 => (0.0, 1.0 - f, 1.0),
        4 => (f, 0.0, 1.0),
        _ => (1.0, 0.0, 1.0 - f),
    };
    [
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    ]
}

fn form_rgb(f: LifeForm) -> [u8; 3] {
    match f {
        LifeForm::Bare => BARE_RGB,
        LifeForm::Desert => [225, 200, 150],
        LifeForm::Tundra => [190, 170, 215],
        LifeForm::Grass => [190, 205, 80],
        LifeForm::Scrub => [140, 135, 60],
        LifeForm::Broadleaf => [60, 145, 55],
        LifeForm::Conifer => [30, 85, 50],
    }
}

/// The unit direction of a node, in the fenced float.
fn dir_of(lattice: &MacroLattice, node: u32) -> [Gf; 3] {
    let d = lattice.direction(node);
    let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| Gf::from_f64(x / len))
}

/// The record's per-cell seasons: the air's anomaly about the cell's mean, K, and the rain's and PET's shares of the year.
struct Seasons {
    n: usize,
    cells: usize,
    anomaly: Vec<f64>,
    rain: Vec<f64>,
    pet: Vec<f64>,
    grid: vd_terrain::seasons::grid::ClimateGrid,
    days: f64,
}

impl Seasons {
    fn of(record: &vd_terrain::sea_wind::SeaWind, year_days: f64) -> Seasons {
        let n = record.seasons as usize;
        let cells = record.east_cms.len();
        let m = n * cells;
        assert!(
            n > 0 && n <= 32 && record.season_t_k.len() == m,
            "the record holds each season's air"
        );
        assert!(
            record.season_rain_share.len() == m && record.season_pet_share.len() == m,
            "the record holds each season's rain and PET shares (version 12 or later)"
        );
        let shares = |bytes: &[u8]| -> Vec<f64> {
            let mut out = vec![0.0; m];
            for c in 0..cells {
                let sum: f64 = (0..n).map(|s| f64::from(bytes[s * cells + c])).sum();
                if sum > 0.0 {
                    for s in 0..n {
                        out[s * cells + c] = f64::from(bytes[s * cells + c]) / sum;
                    }
                }
            }
            out
        };
        let mut anomaly = vec![0.0; m];
        for c in 0..cells {
            let mean = (0..n)
                .map(|s| f64::from(record.season_t_k[s * cells + c]))
                .sum::<f64>()
                / n as f64;
            for s in 0..n {
                anomaly[s * cells + c] = f64::from(record.season_t_k[s * cells + c]) - mean;
            }
        }
        Seasons {
            n,
            cells,
            anomaly,
            rain: shares(&record.season_rain_share),
            pet: shares(&record.season_pet_share),
            grid: vd_terrain::seasons::grid::ClimateGrid::new(Gf::ONE, record.rows as usize),
            days: year_days / n as f64,
        }
    }

    /// The seasons' anomaly, rain share and PET share at `dir` (the four cells round it, as the game reads them).
    fn at(&self, dir: [Gf; 3]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut a, mut r, mut p) = (vec![0.0; self.n], vec![0.0; self.n], vec![0.0; self.n]);
        for (cell, w) in self.grid.reading(dir) {
            let w = w.to_f64();
            for s in 0..self.n {
                a[s] += w * self.anomaly[s * self.cells + cell];
                r[s] += w * self.rain[s * self.cells + cell];
                p[s] += w * self.pet[s * self.cells + cell];
            }
        }
        (a, r, p)
    }
}

/// One land node's readings, `None` for water.
fn read_node(
    ctx: &Context<'_>,
    lattice: &MacroLattice,
    plants: &CoverClimate,
    seasons: &Seasons,
    node: u32,
) -> Option<Node> {
    let Some(Ground::Land(g)) = vd_terrain::substance::node(ctx, node, None) else {
        return None;
    };
    let row = ctx.rows.row(node)?;
    let dir = dir_of(lattice, node);
    let form = plants
        .cover(dir, row, &g)
        .map_or(LifeForm::Bare, |c| c.form);
    let n = seasons.n;
    let (anomaly, rain_share, pet_share) = seasons.at(dir);
    let t_c: Vec<f64> = anomaly
        .iter()
        .map(|a| temperature_k(row).to_f64() + a - 273.15)
        .collect();
    let d = seasons.days;
    let tt: Vec<f64> = t_c.iter().map(|t| d * (t - T_BASE_C).max(0.0)).collect();
    // The water: each season's rain and PET (the row's year spread by the cell's shares), FAO's half, and the bucket.
    let p_year = rain_mm_yr(row).to_f64();
    let pet_year = pet_ratio(row).map_or(0.0, |r| r.to_f64() * p_year);
    let rain: Vec<f64> = rain_share.iter().map(|s| s * p_year).collect();
    let pet: Vec<f64> = pet_share.iter().map(|s| s * pet_year).collect();
    let fao = |s: usize| p_year > 0.0 && rain[s] >= FAO_HALF * pet[s];
    let bucket_mm = g
        .soil_m
        .map_or(0.0, |z| z.to_f64() * BUCKET_WATER_PER_M * 1_000.0);
    // The bucket only where it can change the answer: a plant-bearing node with a warm season FAO's half alone fails.
    let needed = form != LifeForm::Bare && (0..n).any(|s| tt[s] > 0.0 && !fao(s));
    let fills: Vec<f64> = if bucket_mm > 0.0 && needed {
        bucket_flows(
            &rain.iter().map(|v| Gf::from_f64(*v)).collect::<Vec<_>>(),
            &pet.iter().map(|v| Gf::from_f64(*v)).collect::<Vec<_>>(),
            &t_c.iter().map(|t| *t <= 0.0).collect::<Vec<_>>(),
            Gf::from_f64(bucket_mm),
            &SaturationCurve::Arno(Gf::ZERO),
        )
        .iter()
        .map(|(theta, _)| theta.to_f64())
        .collect()
    } else {
        vec![0.0; n]
    };
    let (mut green, mut cold, mut dry, mut green5) = (0u32, 0u32, 0u32, 0u32);
    for s in 0..n {
        let water = fao(s) || (fills[s] / BUCKET_CRITICAL_FILL).min(1.0) >= FAO_HALF;
        if tt[s] > 0.0 {
            if water {
                green |= 1 << s;
            } else {
                dry |= 1 << s;
            }
        } else {
            cold |= 1 << s;
        }
        if water && t_c[s] > 5.0 {
            green5 |= 1 << s;
        }
    }
    // The window: the thermal time over the cohort's base, counted afresh from the end of every dormant season (cold or
    // dry): the growing period's start (FAO's), where Last & Roberts's start date `K` is the date the air reaches the base.
    // A node green all year has no start for a spring-warming model (no window stated). Two starts tried first and refused
    // on the maps (B233): the coldest season (the record's whole-kelvin seasons tie, and the tie followed the climate cells'
    // edges) and the hemisphere's winter solstice (a step along the equator).
    let all = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
    let window = if green == all {
        Window::NoDormancy
    } else {
        let first_dormant = (0..n).find(|&s| green & (1 << s) == 0).unwrap_or(0);
        let mut mask = 0u32;
        let mut sum = 0.0;
        for k in 1..=n {
            let s = (first_dormant + k) % n;
            if green & (1 << s) == 0 {
                sum = 0.0;
                continue;
            }
            let start = sum;
            sum += d * (t_c[s] - WINDOW_BASE_C).max(0.0);
            if sum >= WINDOW_FIRST_DD && start < WINDOW_LAST_DD {
                mask |= 1 << s;
            }
        }
        Window::Seasons(mask)
    };
    Some(Node {
        form,
        area: lattice.area_m2(node) as f64,
        tt,
        green,
        cold,
        dry,
        green5,
        window,
    })
}

/// A sheet of `n` small maps, four across, each `tile` wide, from `colour(season, cell)`.
fn sheet(
    cells: &[Vec<Cell>],
    n: usize,
    colour: &dyn Fn(usize, Cell) -> [u8; 3],
) -> image::RgbImage {
    let th = cells.len() as u32;
    let tw = cells.first().map_or(0, Vec::len) as u32;
    let across = 4u32;
    let down = (n as u32).div_ceil(across);
    let gap = 2u32;
    let mut img = image::RgbImage::from_pixel(
        across * tw + (across - 1) * gap,
        down * th + (down - 1) * gap,
        image::Rgb([255, 255, 255]),
    );
    for s in 0..n {
        let (ox, oy) = (
            (s as u32 % across) * (tw + gap),
            (s as u32 / across) * (th + gap),
        );
        for (y, row) in cells.iter().enumerate() {
            for (x, &c) in row.iter().enumerate() {
                img.put_pixel(ox + x as u32, oy + y as u32, image::Rgb(colour(s, c)));
            }
        }
    }
    img
}

/// The pixels' cells of an even longitude–latitude map `w` wide.
fn grid_cells(
    lattice: &MacroLattice,
    index: &[Option<usize>],
    water: &[Cell],
    w: u32,
) -> Vec<Vec<Cell>> {
    let h = w / 2;
    (0..h)
        .map(|y| {
            let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
            (0..w)
                .map(|x| {
                    let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(w);
                    let d = vd_core::glam::DVec3::new(
                        lat.to_radians().cos() * lon.to_radians().cos(),
                        lat.to_radians().cos() * lon.to_radians().sin(),
                        lat.to_radians().sin(),
                    );
                    let i = vd_bins::drainage_gates::node_under(lattice, d) as usize;
                    index[i].map_or(water[i], Cell::Land)
                })
                .collect()
        })
        .collect()
}

fn save(img: &image::RgbImage, out: &Path, tag: &str, name: &str) {
    let p = out.join(format!("{tag}_{name}.png"));
    img.save(&p).expect("the map writes");
    println!("  map {}", p.display());
}

#[allow(
    clippy::too_many_lines,
    reason = "one reading in its order: the store, the nodes, the census, the maps"
)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(out), Some(tag)) = (args.first(), args.get(1)) else {
        eprintln!(
            "VD_REALM_STORE=<a clone of the home planet's store file> bloom_bench OUT_DIR TAG [MAP_W] [CORES]"
        );
        return;
    };
    let out = Path::new(out);
    std::fs::create_dir_all(out).expect("the output folder");
    let map_w: u32 = args
        .get(2)
        .filter(|a| *a != "probe")
        .map_or(1_440, |s| s.parse().expect("MAP_W"));
    let cores: usize = args.get(3).filter(|_| args[2] != "probe").map_or_else(
        || std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1)),
        |s| s.parse().expect("CORES"),
    );
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");
    let words = vd_bins::solve_words_of(&charter);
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
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .expect("the store holds the artifact's climate record");
    let sub_words = SubstanceWords::of(&words);
    let plants = CoverClimate::new(&record, &sub_words, artifact.sea_m)
        .expect("a record with the plants' seasons");
    let year_days = words.year_s as f64 / 86_400.0;
    let seasons = Seasons::of(&record, year_days);
    let n = seasons.n;
    println!(
        "THE BLOOM SEASON (B234; a reading): the home planet {} — {} nodes, a year of {year_days:.1} days in {n} seasons of \
         {:.2} days; the record version's seasons read; thermal time over {T_BASE_C} °C (Rauschkolb 2025); green where FAO's \
         P ≥ ½·PET or B221's bucket evaporates at ≥ ½ its potential; the window the cohort {WINDOW_BASE_C} °C's \
         {WINDOW_FIRST_DD}–{WINDOW_LAST_DD} dd (Last & Roberts 2012) from the end of each dormancy; no window where green all year; {cores} threads",
        body.seed(),
        lattice.node_count(),
        seasons.days,
    );
    // ---- A TRANSECT (`probe LAT LON0 LON1` in place of MAP_W): the fields under a straight edge, node by node ----
    if args.get(2).is_some_and(|a| a == "probe") {
        let num = |k: usize| -> f64 { args[k].parse().expect("LAT LON0 LON1 in degrees") };
        let (lat, lon0, lon1) = (num(3), num(4), num(5));
        let ctx = Context {
            lattice: &lattice,
            rows: &artifact,
            sea_m: artifact.sea_m,
            words: sub_words,
        };
        println!(
            "  the transect at {lat}° from {lon0}° to {lon1}°: lon, node, the row's rain mm/yr, PET/P (the aridity byte), the \
             row's air °C, the green and window counts, each season's word (G green, c cold, d dry)"
        );
        let mut last = u32::MAX;
        let steps = ((lon1 - lon0) / 0.05).abs().ceil() as usize;
        for k in 0..=steps {
            let lon = lon0 + (lon1 - lon0) * k as f64 / steps.max(1) as f64;
            let d = vd_core::glam::DVec3::new(
                lat.to_radians().cos() * lon.to_radians().cos(),
                lat.to_radians().cos() * lon.to_radians().sin(),
                lat.to_radians().sin(),
            );
            let node = vd_bins::drainage_gates::node_under(&lattice, d);
            if node == last {
                continue;
            }
            last = node;
            let Some(row) = artifact.rows.get(node as usize).copied() else {
                continue;
            };
            let Some(nd) = read_node(&ctx, &lattice, &plants, &seasons, node) else {
                println!("    {lon:8.3} {node:>8} water");
                continue;
            };
            let words: String = (0..n)
                .map(|s| {
                    if nd.green & (1 << s) != 0 {
                        'G'
                    } else if nd.cold & (1 << s) != 0 {
                        'c'
                    } else {
                        'd'
                    }
                })
                .collect();
            let window = match nd.window {
                Window::Seasons(m) => m.count_ones().to_string(),
                Window::NoDormancy => "-".to_owned(),
            };
            println!(
                "    {lon:8.3} {node:>8} {:7.1} {:6.3} ({:>3}) {:6.2} {:>2} {:>2} {words}",
                rain_mm_yr(row).to_f64(),
                pet_ratio(row).map_or(f64::NAN, Gf::to_f64),
                row.aridity,
                temperature_k(row).to_f64() - 273.15,
                nd.green.count_ones(),
                window,
            );
        }
        return;
    }
    // ---- THE NODES (land only), on `cores` threads ----
    let count = lattice.node_count();
    let mut water = vec![Cell::Bare; count];
    for (i, w) in water.iter_mut().enumerate() {
        if let Some(row) = artifact.rows.get(i).copied() {
            if is_sea(row) {
                *w = Cell::Sea;
            } else if is_lake(row) {
                *w = Cell::Lake;
            }
        }
    }
    // Every `cores`-th node to one thread: the land (and its slow buckets) lies unevenly over the faces.
    let parts: Vec<Vec<(usize, Node)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..cores)
            .map(|t| {
                let (lattice, artifact, plants, seasons) = (&lattice, &artifact, &plants, &seasons);
                scope.spawn(move || {
                    let ctx = Context {
                        lattice,
                        rows: artifact,
                        sea_m: artifact.sea_m,
                        words: sub_words,
                    };
                    (t..count)
                        .step_by(cores)
                        .filter_map(|i| {
                            read_node(&ctx, lattice, plants, seasons, i as u32).map(|nd| (i, nd))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a reader thread"))
            .collect()
    });
    let mut index: Vec<Option<usize>> = vec![None; count];
    let mut nodes: Vec<Node> = Vec::new();
    for (i, nd) in parts.into_iter().flatten() {
        index[i] = Some(nodes.len());
        nodes.push(nd);
    }
    // ---- THE CENSUS (area-weighted) ----
    let land: f64 = nodes.iter().map(|n| n.area).sum();
    let of_form = |f: LifeForm| -> f64 {
        nodes
            .iter()
            .filter(|n| n.form == f)
            .map(|n| n.area)
            .sum::<f64>()
    };
    println!("  the land's forms (share of the land's area):");
    for f in LifeForm::ALL {
        println!(
            "    {:<16} {:6.2} %",
            f.kind_word(),
            100.0 * of_form(f) / land
        );
    }
    let share = |pick: &dyn Fn(&Node) -> bool, test: &dyn Fn(&Node) -> bool| -> f64 {
        let (mut a, mut b) = (0.0, 0.0);
        for nd in nodes.iter().filter(|n| pick(n)) {
            b += nd.area;
            if test(nd) {
                a += nd.area;
            }
        }
        if b > 0.0 { 100.0 * a / b } else { f64::NAN }
    };
    let grass = |n: &Node| n.form == LifeForm::Grass;
    let tundra = |n: &Node| n.form == LifeForm::Tundra;
    let living = |n: &Node| n.form != LifeForm::Bare;
    let in_window =
        |n: &Node, s: usize| matches!(n.window, Window::Seasons(m) if m & (1 << s) != 0);
    println!(
        "  per season (season: GRASS green / cold-dormant / dry-dormant / in the window | green with FAO's 5 °C | TUNDRA green / \
         window | ALL PLANTS green / window | the grass's mean thermal time, dd):"
    );
    for s in 0..n {
        let bit = 1u32 << s;
        let tt_mean = {
            let (mut a, mut b) = (0.0, 0.0);
            for nd in nodes.iter().filter(|n| grass(n)) {
                a += nd.tt[s] * nd.area;
                b += nd.area;
            }
            if b > 0.0 { a / b } else { f64::NAN }
        };
        println!(
            "    s{s:<2} grass {:5.1} / {:5.1} / {:5.1} / {:5.1} % | {:5.1} % | tundra {:5.1} / {:5.1} % | all {:5.1} / {:5.1} % | \
             {tt_mean:6.1} dd",
            share(&grass, &|n| n.green & bit != 0),
            share(&grass, &|n| n.cold & bit != 0),
            share(&grass, &|n| n.dry & bit != 0),
            share(&grass, &|n| in_window(n, s)),
            share(&grass, &|n| n.green5 & bit != 0),
            share(&tundra, &|n| n.green & bit != 0),
            share(&tundra, &|n| in_window(n, s)),
            share(&living, &|n| n.green & bit != 0),
            share(&living, &|n| in_window(n, s)),
        );
    }
    let picks: [(&str, Pick<'_>); 3] = [
        ("grass", &grass),
        ("tundra", &tundra),
        ("all plants", &living),
    ];
    for (name, pick) in picks {
        let hist = |f: &dyn Fn(&Node) -> Option<u32>| -> String {
            let mut h = vec![0.0; n + 1];
            let mut tot = 0.0;
            for nd in nodes.iter().filter(|x| pick(x)) {
                if let Some(c) = f(nd) {
                    h[c as usize] += nd.area;
                    tot += nd.area;
                }
            }
            h.iter()
                .enumerate()
                .filter(|(_, v)| **v > 0.0)
                .map(|(k, v)| format!("{k}:{:.1}", 100.0 * v / tot))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!(
            "  {name}: green seasons (count: % of its area) {}",
            hist(&|nd| Some(nd.green.count_ones()))
        );
        println!(
            "  {name}: window seasons (count: % of its area with a dormancy) {}; green all year {:.1} %",
            hist(&|nd| match nd.window {
                Window::Seasons(m) => Some(m.count_ones()),
                Window::NoDormancy => None,
            }),
            share(pick, &|nd| nd.window == Window::NoDormancy)
        );
    }
    // ---- THE MAPS ----
    let cells = grid_cells(&lattice, &index, &water, map_w);
    let small = grid_cells(&lattice, &index, &water, (map_w / 4).max(8));
    let base = |c: Cell| -> Option<[u8; 3]> {
        match c {
            Cell::Sea => Some(SEA_RGB),
            Cell::Lake => Some(LAKE_RGB),
            Cell::Bare => Some(BARE_RGB),
            Cell::Land(k) if nodes[k].form == LifeForm::Bare => Some(BARE_RGB),
            Cell::Land(_) => None,
        }
    };
    let whole = |colour: &dyn Fn(Cell) -> [u8; 3]| -> image::RgbImage {
        let h = cells.len() as u32;
        let mut img = image::RgbImage::new(map_w, h);
        for (y, row) in cells.iter().enumerate() {
            for (x, &c) in row.iter().enumerate() {
                img.put_pixel(x as u32, y as u32, image::Rgb(colour(c)));
            }
        }
        img
    };
    let land_of = |c: Cell| match c {
        Cell::Land(k) => Some(&nodes[k]),
        _ => None,
    };
    save(
        &whole(&|c| match c {
            Cell::Sea => SEA_RGB,
            Cell::Lake => LAKE_RGB,
            Cell::Bare => BARE_RGB,
            Cell::Land(k) => form_rgb(nodes[k].form),
        }),
        out,
        tag,
        "form",
    );
    let tt_top = (RAMP_TOP_C - T_BASE_C) * seasons.days;
    save(
        &sheet(&small, n, &|s, c| {
            base(c).unwrap_or_else(|| land_of(c).map_or(BARE_RGB, |nd| ramp(nd.tt[s] / tt_top)))
        }),
        out,
        tag,
        "thermal",
    );
    save(
        &whole(&|c| {
            base(c).unwrap_or_else(|| {
                land_of(c).map_or(BARE_RGB, |nd| {
                    ramp(nd.tt.iter().sum::<f64>() / (tt_top * n as f64))
                })
            })
        }),
        out,
        tag,
        "thermal_year",
    );
    save(
        &sheet(&small, n, &|s, c| {
            base(c).unwrap_or_else(|| {
                land_of(c).map_or(BARE_RGB, |nd| {
                    if nd.green & (1 << s) != 0 {
                        [70, 160, 60]
                    } else if nd.cold & (1 << s) != 0 {
                        [200, 215, 235]
                    } else {
                        [205, 170, 110]
                    }
                })
            })
        }),
        out,
        tag,
        "green",
    );
    save(
        &whole(&|c| {
            base(c).unwrap_or_else(|| {
                land_of(c).map_or(BARE_RGB, |nd| {
                    ramp(f64::from(nd.green.count_ones()) / n as f64)
                })
            })
        }),
        out,
        tag,
        "green_count",
    );
    save(
        &sheet(&small, n, &|s, c| {
            base(c).unwrap_or_else(|| {
                land_of(c).map_or(BARE_RGB, |nd| match nd.window {
                    Window::NoDormancy => TEAL_RGB,
                    Window::Seasons(m) if m & (1 << s) != 0 => {
                        if matches!(nd.form, LifeForm::Grass | LifeForm::Tundra) {
                            [235, 60, 175]
                        } else {
                            [165, 115, 150]
                        }
                    }
                    Window::Seasons(_) if nd.green & (1 << s) != 0 => [70, 110, 60],
                    Window::Seasons(_) => [35, 35, 40],
                })
            })
        }),
        out,
        tag,
        "bloom",
    );
    save(
        &whole(&|c| {
            base(c).unwrap_or_else(|| {
                land_of(c).map_or(BARE_RGB, |nd| match nd.window {
                    Window::NoDormancy => TEAL_RGB,
                    Window::Seasons(m) => ramp(f64::from(m.count_ones()) / n as f64),
                })
            })
        }),
        out,
        tag,
        "bloom_count",
    );
    save(
        &whole(&|c| {
            base(c).unwrap_or_else(|| {
                land_of(c).map_or(BARE_RGB, |nd| match nd.window {
                    Window::NoDormancy => TEAL_RGB,
                    Window::Seasons(0) => [35, 35, 40],
                    Window::Seasons(m) => {
                        // The window's first season, read round the year (a band across the year's end starts after the gap).
                        let first = (0..n)
                            .find(|&s| m & (1 << s) != 0 && m & (1 << ((s + n - 1) % n)) == 0)
                            .unwrap_or(0);
                        hue(first as f64 / n as f64)
                    }
                })
            })
        }),
        out,
        tag,
        "bloom_start",
    );
}
