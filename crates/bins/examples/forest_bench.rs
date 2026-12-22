//! ★ THE FOREST BY LAW ON THE STORED HOME PLANET — STEP 3b's T0 (rulings B285/B286; the design `docs/investigation/2026-11-25/
//! forest_by_law_design.md` revision 2.1). A READING, NOT A DRAWING: nothing is drawn, nothing is written to the store, nothing
//! crosses, the world does not move. The stored artifact and its climate record (read through a copy-on-write clone of the store
//! file taken with the cluster down) are read as the game reads them, and `vd_terrain::forest::stand` runs on every conifer node
//! of the cover law: the canopy's height (Klein 2015), its stem and crown (LPJ-GUESS, Jucker 2017 S4), the canopy count by the
//! crowns tiling the cover share, the old-growth trees beneath (Fraver 2008's q), the snags, the species by LPJ-GUESS 3.0's
//! limits, Reineke's density as a reading.
//!
//! **THE MAPS** (even longitude–latitude, `MAP_W` wide; sea blue-grey, lakes blue, land with no conifer stand its life form's
//! colour dimmed): `TAG_species.png` (spruce dark green, fir blue-green, pine ochre, a conifer node no species of the packs
//! keeps red), `TAG_top.png` (the canopy's height 0–45 m), `TAG_stems.png` (stems ≥ 5 cm a hectare, 0–1 200),
//! `TAG_canopy.png` (canopy trees a hectare, 0–600), `TAG_reineke.png` (Reineke's reading 0–1), `TAG_crown.png` (the crown
//! 0–12 m). With `ZOOM LAT0 LAT1 LON0 LON1 ZW` after `CORES` the same maps over that window (`TAG_z_*.png`).
//!
//! `VD_REALM_STORE=<a clone of the home planet's store file> cargo run --release -p vd-bins --example forest_bench -- OUT_DIR
//! TAG [MAP_W] [CORES] [ZOOM LAT0 LAT1 LON0 LON1 ZW]`

use std::path::Path;

use vd_core::pose::RealmId;
use vd_terrain::forest::{self, Species, Stand};
use vd_terrain::gf::Gf;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::substance::{
    Context, CoverClimate, Ground, LifeForm, SubstanceWords, is_lake, is_sea,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

const SEA_RGB: [u8; 3] = [72, 92, 122];
const LAKE_RGB: [u8; 3] = [110, 150, 210];

/// One land node's reading.
#[derive(Clone)]
struct Node {
    form: LifeForm,
    area: f64,
    /// The conifer form's stand (`None` off the conifer form or where no species of the packs establishes).
    stand: Option<Stand>,
    /// A conifer node no species of the packs keeps.
    unkept: bool,
    /// Why a conifer node has no stand: 1 no conifer type kept, 2 Klein's height under breast height, 3 no `P − PET`, 4 the
    /// cover's share nought (no soil-mantled ground: bare rock holds no trees).
    why: u8,
    /// The node's `P − PET`, mm.
    p_minus_pet: f64,
    /// The node's index and its row's height over the sea's datum, m.
    node: u32,
    z_m: f64,
    /// ★ T4: the node's coldest season, °C (the row's own temperature; the tropical trees' gate is 15.5 °C).
    tc_c: f64,
}

/// What a map pixel shows.
#[derive(Clone, Copy)]
enum Cell {
    Sea,
    Lake,
    Land(usize),
}

fn ramp(t: f64) -> [u8; 3] {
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

/// A life form's colour, dimmed (the land with no conifer stand).
fn form_rgb(f: LifeForm) -> [u8; 3] {
    let c = match f {
        LifeForm::Bare => [60, 60, 60],
        LifeForm::Desert => [225, 200, 150],
        LifeForm::Tundra => [190, 170, 215],
        LifeForm::Grass => [190, 205, 80],
        LifeForm::Scrub => [140, 135, 60],
        LifeForm::Broadleaf => [60, 145, 55],
        LifeForm::Conifer => [30, 85, 50],
    };
    c.map(|v| (f64::from(v) * 0.45) as u8)
}

fn species_rgb(s: Species) -> [u8; 3] {
    match s {
        Species::Spruce => [25, 110, 55],
        Species::Fir => [40, 150, 150],
        Species::Pine => [200, 150, 60],
        Species::Beech => [120, 190, 60],
        Species::HolmOak => [150, 120, 40],
        Species::TropicalEvergreen => [20, 90, 30],
        Species::TropicalPioneer => [140, 200, 90],
        Species::DwarfPine => [60, 110, 80],
        Species::Willow => [170, 180, 110],
    }
}

fn dir_of(lattice: &MacroLattice, node: u32) -> [Gf; 3] {
    let d = lattice.direction(node);
    let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| Gf::from_f64(x / len))
}

/// One land node's reading, `None` for water.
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
    let cover = plants.cover(dir, row, &g);
    let form = cover.map_or(LifeForm::Bare, |c| c.form);
    let stand = match (
        cover,
        g.alpha,
        plants.climate(dir, row),
        forest::p_minus_pet_mm(row),
    ) {
        (Some(c), Some(alpha), Some(climate), Some(x))
            if matches!(c.form, LifeForm::Conifer | LifeForm::Broadleaf) =>
        {
            let kept = vd_terrain::substance::kept_types(&climate, alpha).1;
            forest::stand(
                c.share,
                (&climate, kept),
                alpha,
                (x, forest::growing_par_mj(plants, dir, row)),
            )
        }
        _ => None,
    };
    let x = forest::p_minus_pet_mm(row);
    let why = if !matches!(form, LifeForm::Conifer | LifeForm::Broadleaf) || stand.is_some() {
        0
    } else {
        match (g.alpha, plants.climate(dir, row), x) {
            (Some(alpha), Some(climate), _)
                if vd_terrain::substance::kept_types(&climate, alpha).1
                    & (forest::COOL_TEMPERATE_CONIFER_BIT
                        | forest::BOREAL_EVERGREEN_BIT
                        | forest::BOREAL_SUMMERGREEN_BIT)
                    == 0 =>
            {
                1
            }
            (_, _, Some(x)) if forest::top_height_m(x).0 <= Gf::from_f64(forest::BREAST_M) => 2,
            (_, _, None) => 3,
            _ => 4,
        }
    };
    Some(Node {
        form,
        area,
        unkept: matches!(form, LifeForm::Conifer | LifeForm::Broadleaf) && stand.is_none(),
        stand,
        why,
        p_minus_pet: x.map_or(f64::NAN, Gf::to_f64),
        node,
        z_m: f64::from(row.z_m),
        tc_c: plants
            .climate(dir, row)
            .map_or(f64::NAN, |c| c.tc_c.to_f64()),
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

/// Area-weighted quantiles.
fn quantiles(mut v: Vec<(f64, f64)>) -> String {
    if v.is_empty() {
        return "—".to_owned();
    }
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = v.iter().map(|x| x.1).sum();
    let q = |p: f64| {
        let mut acc = 0.0;
        for &(x, w) in &v {
            acc += w;
            if acc >= p * total {
                return x;
            }
        }
        v[v.len() - 1].0
    };
    format!("p10 {:.1}  median {:.1}  p90 {:.1}", q(0.1), q(0.5), q(0.9))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(out), Some(tag)) = (args.first(), args.get(1)) else {
        eprintln!(
            "VD_REALM_STORE=<a clone of the home planet's store file> forest_bench OUT_DIR TAG [MAP_W] [CORES] \
             [ZOOM LAT0 LAT1 LON0 LON1 ZW]"
        );
        return;
    };
    let out = Path::new(out);
    std::fs::create_dir_all(out).expect("the output folder");
    let map_w: u32 = args.get(2).map_or(1_440, |s| s.parse().expect("MAP_W"));
    let cores: usize = args.get(3).map_or_else(
        || std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
        |s| s.parse().expect("CORES"),
    );
    let zoom: Option<[f64; 5]> = (args.get(4).map(String::as_str) == Some("ZOOM")).then(|| {
        let v: Vec<f64> = (5..10)
            .map(|k| args[k].parse().expect("LAT0 LAT1 LON0 LON1 ZW"))
            .collect();
        [v[0], v[1], v[2], v[3], v[4]]
    });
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
        "THE FOREST BY LAW (B285/B286, T0; a reading): the home planet {} — {} nodes, {} seasons; {cores} threads",
        body.seed(),
        lattice.node_count(),
        record.seasons,
    );
    let count = lattice.node_count();
    let mut water = vec![Cell::Sea; count];
    for (i, w) in water.iter_mut().enumerate() {
        if let Some(row) = artifact.rows.get(i).copied()
            && is_lake(row)
            && !is_sea(row)
        {
            *w = Cell::Lake;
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
    let conifer: f64 = nodes
        .iter()
        .filter(|n| matches!(n.form, LifeForm::Conifer | LifeForm::Broadleaf))
        .map(|n| n.area)
        .sum();
    let stands: Vec<(&Stand, f64)> = nodes
        .iter()
        .filter_map(|n| n.stand.as_ref().map(|s| (s, n.area)))
        .collect();
    let sa: f64 = stands.iter().map(|x| x.1).sum();
    println!(
        "  the forest forms (conifer and broad-leaved) {:.2} % of the land; a stand on {:.1} % of it; none {:.1} %",
        100.0 * conifer / land,
        100.0 * sa / conifer.max(1.0),
        100.0
            * nodes
                .iter()
                .filter(|n| n.unkept)
                .map(|n| n.area)
                .sum::<f64>()
            / conifer.max(1.0),
    );
    let unkept_area = |w: u8| {
        nodes
            .iter()
            .filter(|n| n.why == w)
            .map(|n| n.area)
            .sum::<f64>()
            / conifer.max(1.0)
            * 100.0
    };
    println!(
        "    no stand: no conifer type kept {:.1} %, Klein's height under breast height {:.1} %, no P − PET {:.1} %, other {:.1} %;          the unkept's P − PET {}",
        unkept_area(1),
        unkept_area(2),
        unkept_area(3),
        unkept_area(4),
        quantiles(
            nodes
                .iter()
                .filter(|n| n.unkept && n.p_minus_pet.is_finite())
                .map(|n| (n.p_minus_pet, n.area))
                .collect()
        ),
    );
    for s in [
        Species::Spruce,
        Species::Fir,
        Species::Pine,
        Species::Beech,
        Species::HolmOak,
        Species::TropicalEvergreen,
        Species::TropicalPioneer,
    ] {
        let a: f64 = stands
            .iter()
            .filter(|x| x.0.species == s)
            .map(|x| x.1)
            .sum();
        // The kind's share of all the trees: the stands' mixes weighted by their stems and area.
        let (mut t, mut all) = (0.0, 0.0);
        for (st, area) in &stands {
            let n = st.stems_ha.to_f64() * area;
            all += n;
            t += n * st.mix[..st.count]
                .iter()
                .filter(|m| m.0 == s)
                .map(|m| m.1.to_f64())
                .sum::<f64>();
        }
        println!(
            "    {s:?}: the largest share on {:.1} % of the stands; {:.1} % of all the trees",
            100.0 * a / sa.max(1.0),
            100.0 * t / all.max(1.0)
        );
    }
    let mixed: f64 = stands.iter().filter(|x| x.0.count > 1).map(|x| x.1).sum();
    println!(
        "    stands of more than one kind: {:.1} %",
        100.0 * mixed / sa.max(1.0)
    );
    let q = |f: &dyn Fn(&Stand) -> f64| quantiles(stands.iter().map(|&(s, a)| (f(s), a)).collect());
    println!("  the cover share     {}", q(&|s| s.cover.to_f64()));
    println!("  the canopy's height {} m", q(&|s| s.top_m.to_f64()));
    println!(
        "  its stem            {} cm",
        q(&|s| s.top_stem_cm.to_f64())
    );
    println!("  its crown           {} m", q(&|s| s.crown_m.to_f64()));
    println!("  canopy trees        {} /ha", q(&|s| s.canopy_ha.to_f64()));
    println!("  stems ≥ 5 cm        {} /ha", q(&|s| s.stems_ha.to_f64()));
    println!(
        "  basal area          {} m²/ha",
        q(&|s| s.basal_m2_ha.to_f64())
    );
    println!(
        "  Reineke's reading   {} (of spruce's 1 461)",
        q(&|s| s.relative_density().to_f64())
    );
    println!("  snags               {} /ha", q(&|s| s.snags_ha.to_f64()));
    println!(
        "  P − PET outside Klein's ±2 000 mm: {:.1} % of the stands; READINGS: natural old growth 300–700 stems/ha, 30–55 m²/ha, \
         Reineke 35–60 % (forest_sources.md §8.4)",
        100.0
            * stands
                .iter()
                .filter(|x| x.0.outside)
                .map(|x| x.1)
                .sum::<f64>()
            / sa.max(1.0),
    );
    // ---- THE STANDS TO LOOK AT: the most stemmed beech-led stands and the most mixed ones (a node whose four neighbours lead
    // with the same kind, so the view holds it), with their unit direction and row height (`STAND kind node lat lon z dir`).
    let lead = |n: &Node| n.stand.map(|s| s.species);
    // `VD_STAND_WINDOW="lat0 lat1 lon0 lon1"` lists only the stands inside that window (a view on the planet's day side).
    let window: Option<[f64; 4]> = std::env::var("VD_STAND_WINDOW").ok().map(|w| {
        let v: Vec<f64> = w
            .split_whitespace()
            .map(|x| x.parse().expect("VD_STAND_WINDOW: four numbers"))
            .collect();
        [v[0], v[1], v[2], v[3]]
    });
    // `VD_STAND_MAX_Z` (m): only the stands whose row stands at most this high over the body's sea (T4: a lowland tropical
    // stand, clear of the gate's edge).
    let sea = f64::from(artifact.sea_m);
    // `VD_STAND_MIN_TC` (°C): only the stands whose coldest season is at least this warm (T4: clear of the tropical gate).
    let min_tc: f64 = std::env::var("VD_STAND_MIN_TC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(f64::NEG_INFINITY);
    let max_z: f64 = std::env::var("VD_STAND_MAX_Z")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(f64::INFINITY);
    let inside = |n: &Node| {
        n.z_m - sea <= max_z
            && n.tc_c >= min_tc
            && window.is_none_or(|[a0, a1, o0, o1]| {
                let d = dir_of(&lattice, n.node).map(Gf::to_f64);
                let (lat, lon) = (d[2].asin().to_degrees(), d[1].atan2(d[0]).to_degrees());
                (a0..=a1).contains(&lat) && (o0..=o1).contains(&lon)
            })
    };
    let mut listed = 0;
    for (want, mixed_only) in [
        (Species::Beech, false),
        (Species::HolmOak, false),
        (Species::Pine, false),
        (Species::TropicalEvergreen, false),
        (Species::TropicalPioneer, false),
    ] {
        let mut pick: Vec<&Node> = nodes
            .iter()
            .filter(|n| lead(n) == Some(want) && inside(n))
            .filter(|n| !mixed_only || n.stand.is_some_and(|s| s.count >= 3))
            .filter(|n| {
                lattice
                    .neighbours(n.node)
                    .iter()
                    .all(|&m| index[m as usize].is_some_and(|k| lead(&nodes[k]) == Some(want)))
            })
            .collect();
        // `VD_STAND_SORT=wet` (T4): the wettest first (the year's `P − PET`), else the most stemmed.
        let wet = std::env::var("VD_STAND_SORT").is_ok_and(|v| v.trim() == "wet");
        pick.sort_by(|a, b| {
            let v = |n: &Node| {
                if wet {
                    n.p_minus_pet
                } else {
                    n.stand
                        .map_or(0.0, |s| s.stems_ha.to_f64() * s.cover.to_f64())
                }
            };
            v(b).total_cmp(&v(a))
        });
        for n in pick.iter().take(3) {
            let d = dir_of(&lattice, n.node).map(Gf::to_f64);
            let s = n.stand.expect("a stand");
            println!(
                "STAND {:?}{} {} lat {:.3} lon {:.3} z {:.0} tc {:.2} pmp {:.0} stems {:.0} canopy {:.0} dir {:.9} {:.9} {:.9} mix {:?}",
                want,
                if mixed_only { "-mixed" } else { "" },
                n.node,
                d[2].asin().to_degrees(),
                d[1].atan2(d[0]).to_degrees(),
                n.z_m,
                n.tc_c,
                n.p_minus_pet,
                s.stems_ha.to_f64(),
                s.canopy_ha.to_f64(),
                d[0],
                d[1],
                d[2],
                s.mix[..s.count]
                    .iter()
                    .map(|m| (m.0, (m.1.to_f64() * 100.0).round()))
                    .collect::<Vec<_>>()
            );
            listed += 1;
        }
    }
    // ★ THE EDGES (B291): the most stemmed stands with at least two land neighbours that hold none — where a forest gives way
    // to grass, scrub or tundra — inside the window.
    let mut edges: Vec<&Node> = nodes
        .iter()
        .filter(|n| n.stand.is_some() && inside(n))
        .filter(|n| {
            lattice
                .neighbours(n.node)
                .iter()
                .filter(|&&m| index[m as usize].is_some_and(|k| nodes[k].stand.is_none()))
                .count()
                >= 2
        })
        .collect();
    edges.sort_by(|a, b| {
        let v = |n: &Node| {
            n.stand
                .map_or(0.0, |s| s.stems_ha.to_f64() * s.cover.to_f64())
        };
        v(b).total_cmp(&v(a))
    });
    for n in edges.iter().take(3) {
        let d = dir_of(&lattice, n.node).map(Gf::to_f64);
        let s = n.stand.expect("a stand");
        println!(
            "STAND Edge {} lat {:.3} lon {:.3} z {:.0} dir {:.9} {:.9} {:.9} mix {:?}",
            n.node,
            d[2].asin().to_degrees(),
            d[1].atan2(d[0]).to_degrees(),
            n.z_m,
            d[0],
            d[1],
            d[2],
            s.mix[..s.count]
                .iter()
                .map(|m| (m.0, (m.1.to_f64() * 100.0).round()))
                .collect::<Vec<_>>()
        );
        listed += 1;
    }
    println!("  {listed} stands listed to look at");
    // ---- THE MAPS ----
    let maps = |cells: &[Vec<Cell>], prefix: &str| {
        let w = cells.first().map_or(0, Vec::len) as u32;
        let h = cells.len() as u32;
        let paint = |name: &str, colour: &dyn Fn(&Stand) -> [u8; 3]| {
            let mut img = image::RgbImage::new(w, h);
            for (y, row) in cells.iter().enumerate() {
                for (x, &c) in row.iter().enumerate() {
                    let rgb = match c {
                        Cell::Sea => SEA_RGB,
                        Cell::Lake => LAKE_RGB,
                        Cell::Land(k) => match (&nodes[k].stand, nodes[k].unkept) {
                            (Some(s), _) => colour(s),
                            (None, true) => [200, 40, 40],
                            (None, false) => form_rgb(nodes[k].form),
                        },
                    };
                    img.put_pixel(x as u32, y as u32, image::Rgb(rgb));
                }
            }
            let p = out.join(format!("{tag}_{prefix}{name}.png"));
            img.save(&p).expect("the map writes");
            println!("  map {}", p.display());
        };
        paint("species", &|s| species_rgb(s.species));
        paint("top", &|s| ramp(s.top_m.to_f64() / 45.0));
        paint("stems", &|s| ramp(s.stems_ha.to_f64() / 1_200.0));
        paint("canopy", &|s| ramp(s.canopy_ha.to_f64() / 600.0));
        paint("reineke", &|s| ramp(s.relative_density().to_f64()));
        paint("crown", &|s| ramp(s.crown_m.to_f64() / 12.0));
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
