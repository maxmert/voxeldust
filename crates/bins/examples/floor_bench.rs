//! ★ THE FOREST FLOOR BY ITS LAWS ON THE STORED HOME PLANET (rulings B230 item 1, B232, B239 item 2; the ground-kinds study
//! `docs/investigation/2026-11-11/ground_kinds_by_law.md` §9 step 1, the moss study `moss_lichen_sources.md` §3). A READING,
//! NOT A DRAWING: nothing is drawn, nothing is written to the store, nothing crosses, the world does not move. The stored
//! artifact and its climate record (read with the cluster DOWN, through a copy-on-write clone of the store file) are read as
//! the game reads them, and [`vd_terrain::substance::floor`]'s laws run per 8 km land node: the canopy's leaf area from Cai's
//! green share (Beer, `k` 0.5), the leaves' fall over their turnover, Meentemeyer's decay on the row's AET (`P − Q`), Olson's
//! steady mass and Gregory's cover (`Λ = LAI·τ/k`, `c = 1 − e^(−Λ)`), the floor's light and Tier 1's feather moss; the order
//! broad-leaf litter → moss → needles → soil (Jean et al. 2019).
//!
//! **THE MAPS** (even longitude–latitude, `MAP_W` wide; sea blue-grey, lakes blue, the bare form dark grey): `TAG_form.png`
//! (the life form, `bloom_bench`'s colours); `TAG_broadleaf_litter.png`, `TAG_needle_litter.png`, `TAG_moss.png`,
//! `TAG_living.png` (the grass's or the tundra's own living cover), `TAG_soil.png` (each share of the dry soil, 0–1 on an
//! inferno ramp); `TAG_dominant.png` (the largest share's kind: broad-leaf litter orange-brown, needle litter rust, moss green,
//! grass yellow-green, the tundra's mat pale violet, soil tan); `TAG_lai.png` (0–6), `TAG_aet.png` (0–1 200 mm), `TAG_index.png`
//! (the litters' `Λ`, log 0.1–100), `TAG_floor_par.png` (the floor's light over the moss's working seasons, 0–300 µmol/m²/s, the
//! moss's compensation the ramp's 14/300). With `ZOOM LAT0 LAT1 LON0 LON1 ZW` after `CORES` the same maps over that window
//! (`TAG_z_*.png`, `ZW` wide) for the straight-edge look (B233).
//!
//! `VD_REALM_STORE=<a clone of the home planet's store file, the cluster down> cargo run --release -p vd-bins --example
//! floor_bench -- OUT_DIR TAG [MAP_W] [CORES] [ZOOM LAT0 LAT1 LON0 LON1 ZW]`

use std::path::Path;

use vd_core::pose::RealmId;
use vd_terrain::gf::Gf;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::substance::floor::{
    self as fl, Index, LEAVES, LIGNIN_BROADLEAF_PCT, LIGNIN_NEEDLE_PCT, MEENTEMEYER_AET_HI_MM,
    MEENTEMEYER_AET_LO_MM, MOSS_COMPENSATION_UMOL,
};
use vd_terrain::substance::{
    Context, CoverClimate, Ground, LifeForm, SubstanceWords, is_lake, is_sea, kept_types,
    rain_mm_yr, runoff_of_row,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

const SEA_RGB: [u8; 3] = [72, 92, 122];
const LAKE_RGB: [u8; 3] = [110, 150, 210];
const BARE_RGB: [u8; 3] = [60, 60, 60];

/// The floor's kinds, in the shares' order.
const KINDS: [&str; 5] = [
    "broadleaf_litter",
    "needle_litter",
    "moss",
    "living",
    "soil",
];

/// ★ JEAN, MELVIN, MACK & JOHNSTONE 2019 (Ecosystems, doi:10.1007/s10021-019-00384-8; read at source by the moss study [S]):
/// interior Alaska's black spruce stands — canopy 62.3 %, moss 94.3 %, broad-leaf litter 50 % ("often with mosses below") —
/// and Alaska birch stands — canopy 80.9 %, broad-leaf litter 95.5 %, moss 12.5 %.
const JEAN_SPRUCE_CANOPY: f64 = 0.623;
const JEAN_SPRUCE_MOSS: f64 = 0.943;
const JEAN_SPRUCE_BROAD_LITTER: f64 = 0.50;
const JEAN_BIRCH_CANOPY: f64 = 0.809;
const JEAN_BIRCH_LITTER: f64 = 0.955;
const JEAN_BIRCH_MOSS: f64 = 0.125;
/// Interior Alaska's AET, mm a year: the stands' climate is not in the moss study, so the law is swept over this range —
/// Fairbanks' ~270 mm of precipitation less its runoff [M].
const JEAN_AET_MM: [f64; 4] = [150.0, 200.0, 250.0, 300.0];
/// Fairbanks' snow-free season's mean surface sunlight, W/m² (a day's mean, May–September) [M].
const FAIRBANKS_SUN_W_M2: f64 = 160.0;

/// One land node's readings.
#[derive(Clone)]
struct Node {
    form: LifeForm,
    area: f64,
    lai: Option<f64>,
    aet: f64,
    /// Meentemeyer's first year's loss for broad leaves and needles (fractions).
    y: [f64; 2],
    /// The litters' total index (`None`: unbounded; nought where no tree type is kept).
    index: Option<f64>,
    /// The floor's light over the moss's working seasons, µmol/m²/s (`None`: no working season).
    par: Option<f64>,
    moss_domain: bool,
    moss_light: bool,
    shares: [f64; 5],
}

/// What a map pixel shows.
#[derive(Clone, Copy)]
enum Cell {
    Sea,
    Lake,
    Bare,
    Land(usize),
}

fn ramp(t: f64) -> [u8; 3] {
    // An inferno-like ramp (`substance_bench`'s, `bloom_bench`'s).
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

/// The dominant kind's colour (the living cover by its form).
fn kind_rgb(k: usize, form: LifeForm) -> [u8; 3] {
    match k {
        0 => [200, 120, 45],
        1 => [140, 55, 30],
        2 => [60, 175, 70],
        3 if form == LifeForm::Tundra => [190, 170, 215],
        3 => [205, 215, 90],
        _ => [150, 120, 85],
    }
}

fn dir_of(lattice: &MacroLattice, node: u32) -> [Gf; 3] {
    let d = lattice.direction(node);
    let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| Gf::from_f64(x / len))
}

fn index_value(i: Index) -> Option<f64> {
    match i {
        Index::Finite(v) => Some(v.to_f64()),
        Index::Unbounded => None,
    }
}

/// One land node's floor, `None` for water.
fn read_node(
    ctx: &Context<'_>,
    lattice: &MacroLattice,
    plants: &CoverClimate,
    node: u32,
) -> Option<Node> {
    let Some(Ground::Land(g)) = vd_terrain::substance::node(ctx, node, None) else {
        return None;
    };
    let row = ctx.rows.row(node)?;
    let dir = dir_of(lattice, node);
    let area = lattice.area_m2(node) as f64;
    let aet_gf = rain_mm_yr(row) - runoff_of_row(row);
    let aet = aet_gf.to_f64();
    let lignin = [LIGNIN_BROADLEAF_PCT, LIGNIN_NEEDLE_PCT];
    let y = lignin.map(|l| fl::first_year_loss(aet_gf, Gf::from_f64(l)).to_f64());
    let (Some(alpha), Some(climate)) = (g.alpha, plants.climate(dir, row)) else {
        return Some(Node {
            form: LifeForm::Bare,
            area,
            lai: None,
            aet,
            y,
            index: Some(0.0),
            par: None,
            moss_domain: false,
            moss_light: false,
            shares: [0.0, 0.0, 0.0, 0.0, 1.0],
        });
    };
    let (form, kept) = kept_types(&climate, alpha);
    let green = plants.green(dir, row);
    let (air, sun) = plants.seasons_at(dir, row);
    let active = fl::active_sun(&air, &sun);
    let transmit = fl::floor_transmittance(green);
    let par = fl::floor_par_umol(transmit, &active).map(Gf::to_f64);
    let moss_light = fl::moss_persists(transmit, &active);
    let litter = matches!(form, LifeForm::Broadleaf | LifeForm::Conifer)
        .then(|| fl::litter(kept, green, aet_gf))
        .flatten();
    let f = fl::floor(form, kept, green, aet_gf, moss_light);
    Some(Node {
        form,
        area,
        lai: fl::leaf_area(green).map(Gf::to_f64),
        aet,
        y,
        index: litter.map_or(Some(0.0), |l| index_value(l.broad.plus(l.needle))),
        par,
        moss_domain: litter.is_some_and(|l| l.moss_domain),
        moss_light,
        shares: [
            f.broadleaf_litter,
            f.needle_litter,
            f.moss,
            f.living,
            f.soil,
        ]
        .map(Gf::to_f64),
    })
}

/// The pixels' cells of an even longitude–latitude window `w` wide.
#[allow(clippy::too_many_arguments, reason = "a window's four edges")]
fn window_cells(
    lattice: &MacroLattice,
    index: &[Option<usize>],
    water: &[Cell],
    w: u32,
    lat0: f64,
    lat1: f64,
    lon0: f64,
    lon1: f64,
) -> Vec<Vec<Cell>> {
    let h = ((f64::from(w) * (lat1 - lat0) / (lon1 - lon0)).round() as u32).max(1);
    (0..h)
        .map(|y| {
            let lat = lat1 - (f64::from(y) + 0.5) * (lat1 - lat0) / f64::from(h);
            (0..w)
                .map(|x| {
                    let lon = lon0 + (f64::from(x) + 0.5) * (lon1 - lon0) / f64::from(w);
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

fn quantiles(mut v: Vec<f64>) -> String {
    if v.is_empty() {
        return "—".to_owned();
    }
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
    format!("p10 {:.3}  median {:.3}  p90 {:.3}", q(0.1), q(0.5), q(0.9))
}

/// Jean's two stands under the law: the canopy as the green share, the stand's leaves, the AET swept, the floor's light from
/// Fairbanks' season.
fn jean_stands() {
    println!(
        "  JEAN ET AL. 2019's STANDS (interior Alaska; the law on the stands' own canopy, AET swept over {JEAN_AET_MM:?} mm [M], \
         the snow-free season's sun {FAIRBANKS_SUN_W_M2} W/m² [M]):"
    );
    let sun = [Gf::from_f64(FAIRBANKS_SUN_W_M2)];
    // The black spruce: BIOME1's boreal evergreen conifer (type 5).
    let spruce = Gf::from_f64(JEAN_SPRUCE_CANOPY);
    let t = fl::floor_transmittance(spruce);
    let par = fl::floor_par_umol(t, &sun).map_or(f64::NAN, Gf::to_f64);
    for aet in JEAN_AET_MM {
        let light = fl::moss_persists(t, &sun);
        let f = fl::floor(LifeForm::Conifer, 1 << 5, spruce, Gf::from_f64(aet), light);
        let dark = fl::floor(LifeForm::Conifer, 1 << 5, spruce, Gf::from_f64(aet), false);
        println!(
            "    spruce  AET {aet:>4.0}: floor light {par:5.1} µmol (compensation {MOSS_COMPENSATION_UMOL}) → moss {:5.1} %, \
             needles {:5.1} %, broad litter {:5.1} %, soil {:5.1} % | without the moss: needles {:5.1} % | MEASURED moss \
             {:.1} %, broad litter {:.0} % (from birch beside the spruce, not in the law's stand)",
            100.0 * f.moss.to_f64(),
            100.0 * f.needle_litter.to_f64(),
            100.0 * f.broadleaf_litter.to_f64(),
            100.0 * f.soil.to_f64(),
            100.0 * dark.needle_litter.to_f64(),
            100.0 * JEAN_SPRUCE_MOSS,
            100.0 * JEAN_SPRUCE_BROAD_LITTER,
        );
    }
    // The birch: broad summergreen leaves (the temperate summergreen type's leaves: BIOME1 puts birch in its boreal
    // summergreen type, which the game reads as the larch), the moss allowed where its light passes, to show the smothering.
    let birch = Gf::from_f64(JEAN_BIRCH_CANOPY);
    let t = fl::floor_transmittance(birch);
    let par = fl::floor_par_umol(t, &sun).map_or(f64::NAN, Gf::to_f64);
    let leaves = LEAVES[3].expect("broad summergreen leaves");
    for aet in JEAN_AET_MM {
        let y = fl::first_year_loss(Gf::from_f64(aet), Gf::from_f64(leaves.lignin_pct));
        let i = fl::litter_index(
            fl::leaf_area(birch),
            Gf::from_f64(leaves.turnover_per_yr),
            fl::decay(y),
        );
        let f = fl::stack(i, Index::Finite(Gf::ZERO), fl::moss_persists(t, &sun));
        println!(
            "    birch   AET {aet:>4.0}: floor light {par:5.1} µmol, Y {:4.1} %, Λ {:5.1} → broad litter {:5.1} %, moss {:5.1} %, \
             soil {:5.1} % | MEASURED litter {:.1} %, moss {:.1} % (on hummocks, logs and stem bases: unmodelled micro-sites)",
            100.0 * y.to_f64(),
            index_value(i).unwrap_or(f64::INFINITY),
            100.0 * f.broadleaf_litter.to_f64(),
            100.0 * f.moss.to_f64(),
            100.0 * f.soil.to_f64(),
            100.0 * JEAN_BIRCH_LITTER,
            100.0 * JEAN_BIRCH_MOSS,
        );
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one reading in its order: the store, the nodes, the census, the maps"
)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(out), Some(tag)) = (args.first(), args.get(1)) else {
        eprintln!(
            "VD_REALM_STORE=<a clone of the home planet's store file> floor_bench OUT_DIR TAG [MAP_W] [CORES] \
             [ZOOM LAT0 LAT1 LON0 LON1 ZW]"
        );
        return;
    };
    let out = Path::new(out);
    std::fs::create_dir_all(out).expect("the output folder");
    let map_w: u32 = args.get(2).map_or(1_440, |s| s.parse().expect("MAP_W"));
    let cores: usize = args.get(3).map_or_else(
        || std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1)),
        |s| s.parse().expect("CORES"),
    );
    let zoom: Option<[f64; 5]> = (args.get(4).map(String::as_str) == Some("ZOOM")).then(|| {
        let v: Vec<f64> = (5..10)
            .map(|k| args[k].parse().expect("LAT0 LAT1 LON0 LON1 ZW"))
            .collect();
        [v[0], v[1], v[2], v[3], v[4]]
    });
    jean_stands();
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
    println!(
        "THE FOREST FLOOR BY ITS LAWS (B230/B239; a reading): the home planet {} — {} nodes, {} seasons; Meentemeyer's data \
         AET {MEENTEMEYER_AET_LO_MM}–{MEENTEMEYER_AET_HI_MM} mm; lignin broad {LIGNIN_BROADLEAF_PCT:.2} %, needles \
         {LIGNIN_NEEDLE_PCT:.2} % [M]; the moss's compensation {MOSS_COMPENSATION_UMOL} µmol/m²/s; {cores} threads",
        body.seed(),
        lattice.node_count(),
        record.seasons,
    );
    // ---- THE NODES ----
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
    let parts: Vec<Vec<(usize, Node)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..cores)
            .map(|t| {
                let (lattice, artifact, plants) = (&lattice, &artifact, &plants);
                scope.spawn(move || {
                    let ctx = Context {
                        lattice,
                        rows: artifact,
                        sea_m: artifact.sea_m,
                        words: sub_words,
                    };
                    (t..count)
                        .step_by(cores)
                        .filter_map(|i| read_node(&ctx, lattice, plants, i as u32).map(|n| (i, n)))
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
    let forest = |n: &Node| matches!(n.form, LifeForm::Broadleaf | LifeForm::Conifer);
    println!(
        "  per life form: its share of the land; the dry soil's mean shares (broad litter / needles / moss / living / soil); the dominant kind's share of its area"
    );
    for f in LifeForm::ALL {
        let of: Vec<&Node> = nodes.iter().filter(|n| n.form == f).collect();
        let a: f64 = of.iter().map(|n| n.area).sum();
        if a <= 0.0 {
            println!("    {:<16} {:6.2} %", f.kind_word(), 0.0);
            continue;
        }
        let mean = |k: usize| of.iter().map(|n| n.area * n.shares[k]).sum::<f64>() / a;
        let mut dom = [0.0f64; 5];
        for n in &of {
            let k = (0..5)
                .max_by(|&x, &y| n.shares[x].total_cmp(&n.shares[y]))
                .unwrap_or(4);
            dom[k] += n.area;
        }
        println!(
            "    {:<16} {:6.2} % | {:5.1} / {:5.1} / {:5.1} / {:5.1} / {:5.1} % | dominant {}",
            f.kind_word(),
            100.0 * a / land,
            100.0 * mean(0),
            100.0 * mean(1),
            100.0 * mean(2),
            100.0 * mean(3),
            100.0 * mean(4),
            (0..5)
                .filter(|&k| dom[k] > 0.0)
                .map(|k| format!("{} {:.1} %", KINDS[k], 100.0 * dom[k] / a))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let forests: Vec<&Node> = nodes.iter().filter(|n| forest(n)).collect();
    let fa: f64 = forests.iter().map(|n| n.area).sum();
    let share = |pick: &dyn Fn(&Node) -> bool| -> f64 {
        100.0
            * forests
                .iter()
                .filter(|n| pick(n))
                .fold(0.0, |a, n| a + n.area)
            / fa
    };
    println!("  THE FORESTS ({:.2} % of the land):", 100.0 * fa / land);
    for (name, pick) in [
        ("broadleaf", LifeForm::Broadleaf),
        ("conifer", LifeForm::Conifer),
    ] {
        let of = || forests.iter().filter(move |n| n.form == pick);
        println!(
            "    {name}: LAI {}; AET mm {}; Y broad {}; Y needles {}; Λ (finite) {}; floor light µmol {}",
            quantiles(of().filter_map(|n| n.lai).collect()),
            quantiles(of().map(|n| n.aet).collect()),
            quantiles(of().map(|n| n.y[0]).collect()),
            quantiles(of().map(|n| n.y[1]).collect()),
            quantiles(of().filter_map(|n| n.index).collect()),
            quantiles(of().filter_map(|n| n.par).collect()),
        );
    }
    println!(
        "    AET under Meentemeyer's data {:.1} %, over it {:.1} %; Y ≥ 1 (all gone in its year) {:.2} %; Y ≤ 0 {:.2} %; \
         Λ unbounded {:.2} %",
        share(&|n| n.aet < MEENTEMEYER_AET_LO_MM),
        share(&|n| n.aet > MEENTEMEYER_AET_HI_MM),
        share(&|n| n.y.iter().any(|y| *y >= 1.0)),
        share(&|n| n.y.iter().any(|y| *y <= 0.0)),
        share(&|n| n.index.is_none()),
    );
    println!(
        "    the moss's domain (a needle-leaved type kept) {:.1} %; its light passes {:.1} % of the forest, {:.1} % of the domain; \
         no working season {:.2} %",
        share(&|n| n.moss_domain),
        share(&|n| n.moss_light),
        100.0
            * forests
                .iter()
                .filter(|n| n.moss_domain && n.moss_light)
                .map(|n| n.area)
                .sum::<f64>()
            / forests
                .iter()
                .filter(|n| n.moss_domain)
                .map(|n| n.area)
                .sum::<f64>()
                .max(1.0),
        share(&|n| n.par.is_none()),
    );
    // R6: the dry soil where no kind passes 0.8 (a mixed floor that may read as camouflage).
    let mixed = |pick: &dyn Fn(&Node) -> bool| -> f64 {
        let (mut a, mut b) = (0.0, 0.0);
        for n in nodes.iter().filter(|n| n.form != LifeForm::Bare && pick(n)) {
            b += n.area;
            if n.shares.iter().all(|s| *s < 0.8) {
                a += n.area;
            }
        }
        if b > 0.0 { 100.0 * a / b } else { f64::NAN }
    };
    println!(
        "  R6, no kind past 0.8: the forests {:.1} %, the living land {:.1} %",
        mixed(&forest),
        mixed(&|_| true)
    );
    let form_mean = |f: LifeForm, k: usize| -> f64 {
        let (mut a, mut b) = (0.0, 0.0);
        for n in nodes.iter().filter(|n| n.form == f) {
            a += n.area * n.shares[k];
            b += n.area;
        }
        if b > 0.0 { 100.0 * a / b } else { f64::NAN }
    };
    println!(
        "  AGAINST JEAN ET AL. 2019: the conifer form's floor moss {:.1} %, needles {:.1} % (black spruce: moss {:.1} %); the \
         broad-leaved form's broad litter {:.1} %, moss {:.1} % (birch: litter {:.1} %, moss {:.1} %)",
        form_mean(LifeForm::Conifer, 2),
        form_mean(LifeForm::Conifer, 1),
        100.0 * JEAN_SPRUCE_MOSS,
        form_mean(LifeForm::Broadleaf, 0),
        form_mean(LifeForm::Broadleaf, 2),
        100.0 * JEAN_BIRCH_LITTER,
        100.0 * JEAN_BIRCH_MOSS,
    );
    println!(
        "  READINGS: LiBry (Porada et al. 2013 [S]) cryptogam cover in forests 40–65 % (the canopy's included); Jean's stands \
         above"
    );
    // ---- THE MAPS ----
    let maps = |cells: &[Vec<Cell>], prefix: &str| {
        let w = cells.first().map_or(0, Vec::len) as u32;
        let h = cells.len() as u32;
        let paint = |name: &str, colour: &dyn Fn(&Node) -> [u8; 3]| {
            let mut img = image::RgbImage::new(w, h);
            for (y, row) in cells.iter().enumerate() {
                for (x, &c) in row.iter().enumerate() {
                    let rgb = match c {
                        Cell::Sea => SEA_RGB,
                        Cell::Lake => LAKE_RGB,
                        Cell::Bare => BARE_RGB,
                        Cell::Land(k) if nodes[k].form == LifeForm::Bare => BARE_RGB,
                        Cell::Land(k) => colour(&nodes[k]),
                    };
                    img.put_pixel(x as u32, y as u32, image::Rgb(rgb));
                }
            }
            let p = out.join(format!("{tag}_{prefix}{name}.png"));
            img.save(&p).expect("the map writes");
            println!("  map {}", p.display());
        };
        paint("form", &|n| form_rgb(n.form));
        for (k, name) in KINDS.iter().enumerate() {
            paint(name, &|n| ramp(n.shares[k]));
        }
        paint("dominant", &|n| {
            let k = (0..5)
                .max_by(|&x, &y| n.shares[x].total_cmp(&n.shares[y]))
                .unwrap_or(4);
            kind_rgb(k, n.form)
        });
        paint("lai", &|n| ramp(n.lai.unwrap_or(6.0) / 6.0));
        paint("aet", &|n| ramp(n.aet / 1_200.0));
        paint("index", &|n| match n.index {
            Some(v) if v > 0.0 => ramp((v.log10() + 1.0) / 3.0),
            Some(_) => ramp(0.0),
            None => ramp(1.0),
        });
        paint("floor_par", &|n| {
            if forest(n) {
                ramp(n.par.unwrap_or(0.0) / 300.0)
            } else {
                [90, 90, 90]
            }
        });
    };
    maps(
        &window_cells(&lattice, &index, &water, map_w, -90.0, 90.0, 0.0, 360.0),
        "",
    );
    if let Some([lat0, lat1, lon0, lon1, zw]) = zoom {
        maps(
            &window_cells(&lattice, &index, &water, zw as u32, lat0, lat1, lon0, lon1),
            "z_",
        );
    }
}
