//! ★ THE POINT LAWS ON THE BENCH (ruling B190; the surface design `docs/investigation/2026-11-02/surface_design.md` §3.2,
//! step L2's bench). A bench only: the world read from a stored file, the generator's own solves, nothing the game reads.
//!
//! The 128 m tiles around the tile `F,TX,TY` are solved and finished as the planet's shard does (`planet_stand l2`'s
//! way, under today's outlet rule), then the 2 × 2 block of 16 m tiles at its middle under the standing-water rule (its
//! water map and its carved channels). On each 16 m cell of the four node squares:
//!
//! - **the threshold link** (S2's local part): the cell's steepest descent at the solve's own repose bound (`tan 35°`,
//!   `fine::l2`'s `TAN_REPOSE`) — the ground is mass-wasting there, its soil thin and patchy;
//! - **the drainage** by steepest descent over the whole raster (its buffer included), and the topographic index
//!   `λ = ln(a / tan β)` (Beven & Kirkby 1979; `a` the area over a cell's width) as its RANK within its node (S5's static
//!   wetness — the scaled deficit is OUT, the design §3.5);
//! - **the water**: standing water (the water map over the ground) and the carved channels (the narrower rivers' share),
//!   the stand of S4's alluvium — the floodplain under the bankfull stage waits for the discharge at 16 m;
//! - **the node's laws** (`vd_terrain::substance::node`, L1a's): its rise, its soil depth (S1 at `E = U`), its shares.
//!
//! The census per node prints each share; the maps (`surface_*.ppm` under OUT_DIR) draw the classes over a hillshade
//! and the wetness rank.
//!
//! **`--cliff`** (rulings B191, B192): the same four 16 m tiles solved under today's single bound and under THE CLIFF LAW
//! (`vd_terrain::fine::refine::CliffLaw`) at Schmidt & Montgomery 1995's two sedimentary envelopes, each with its own unit
//! weight (Santa Cruz 60 kPa, 20°, 20 kN/m³; Chuckanut 150 kPa, 21°, 25 kN/m³; every rock of the place read at them —
//! the rocks without a calibration MARKED so), on the body's own gravity: each one's steepness census and two side views.
//!
//! **`--beds`** (rulings B193, B194): the four 16 m tiles under today's solve, then under THE BEDS' OWN ERODIBILITY AND
//! FACES (`vd_terrain::fine::refine::BedLaw`: each point as the rock of the bed at its height, a hard bed past the threshold
//! a face up to its top where the bed under undercuts it by Perne's test), twice — the debris CLEARED (the bare walls) and
//! KEPT (each face buried under its talus at the threshold: Fisher–Lehmann's buried cliff) — each one's steepness census
//! and side views.
//!
//! **`--carve`** (B197, the owner: "side comparisons before a final decision"): with `--beds`, a 1 km window over the first
//! undercut band near the middle, at 1 m: today's ground, the 16 m contour bands, and A 1 m CARVE PROTOTYPE — the face where
//! Perne's test puts it resolved at 1 m, the hard bed split into thinner mechanical layers, joint sets spaced by each layer's
//! thickness (Bai & Pollard's ratio, one), each joint block's face set back by a seeded share of the toppling limit (half the
//! spacing), a talus apron at the repose angle — the same views of all three. PROTOTYPE KNOBS (no law yet, each stated):
//! the layers' thicknesses (2–20 m, log-uniform), the talus' height (a quarter of the face's).
//!
//! **`--faces`** (rulings B200–B204, `cliff_carve_design.md` §R): with `--beds`, THE PROPER BUILD'S GEOMETRY — on the beds'
//! solved 16 m ground (faces buried), each cell's face decision (Perne's test on the under bed's own slope at the contact)
//! and its word (the signed distance to its face bed's middle contour), then the 1 m surface every host will draw from the
//! word (the step at the line, the distance interpolated between the 16 m cells) with the talus by Glade's calibration
//! (`H_t = √(2·R·h·w/(ẇ·cot α))`, `R = U/S_soft`), beside today's ground: the census and the same side views.
//!
//! **`WORLD.art --find-layered`** (B193): the land nodes of the layered provinces (the flat shelf, the deep sediment)
//! whose eight neighbours stand 150–800 m apart from them at the most — canyon country — steepest first.
//!
//! `cargo run --release -p vd-bins --example surface_bench -- WORLD.art PLACE OUT_DIR [--cliff]`, PLACE the 128 m tile `F,TX,TY`
//! (the 16 m block at its middle), a node `node:N` or a direction `dir:X,Y,Z` (the 16 m block on the node under it).

use std::collections::BTreeMap;
use std::io::Write as _;
use vd_terrain::fine::finish::block_keys;
use vd_terrain::fine::l1::{OutletRule, TILE_NODES, TileKey, cells_per_node_shift, solve_l1};
use vd_terrain::fine::l2::{L2_RUNG, L2Tile, solve_l2_beds, solve_l2_with};
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::refine::BedLaw;
use vd_terrain::fine::stitch::Field;
use vd_terrain::fine::tile::{finish, raw_field};
use vd_terrain::fine::water::DRY;
use vd_terrain::substance::{Context, Ground, SubstanceWords};

/// The solve's repose bound (`vd_terrain::body::TAN_REPOSE`, the fine solve's): a link at it is in the threshold regime.
const TAN_THRESHOLD: f64 = vd_terrain::body::TAN_REPOSE;
/// ★ B216's MEAN RECURRENCE of a belt's kilometre-scale uplift pulses at its margin's opening influx, years: Garzione et al.
/// 2017 (Annu. Rev. Earth Planet. Sci. 45, the Eastern Cordillera of Bolivia: two pulses at one place, onsets ~14 Myr apart),
/// checked by Wang et al. 2012 (Nature Geosci. 5, eastern Tibet: two exhumation pulses ~15 Myr apart). A NAMED Earth
/// calibration; its scaling by the influx is the bench's stated form (no published law ties the rate to the shortening).
const PULSE_RECURRENCE_YR: f64 = 15.0e6;
/// ★ B216's PULSE REGION: one draw per square of `2^5` = 32 macro nodes a side (262 km on the home planet): a pulse lifts a
/// region 200–400 km across (Molnar & Garzione 2007; Garzione et al. 2014's ~300 km segments; Beck et al. 2015's ~200 km
/// removals under the Puna).
const PULSE_REGION_SHIFT: i32 = 5;
/// A link this close under the bound reads at it (the solve's heights are quarter metres: a 16 m link steps by 1/64).
const AT_BOUND: f64 = 1.0 / 64.0;

/// One cell's class on the map.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Water,
    Channel,
    Threshold,
    Node,
    Hole,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "WORLD.art PLACE OUT_DIR");
    let out = &args[2];
    std::fs::create_dir_all(out).expect("the output directory");
    let seed = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(seed).expect("the home planet");
    let charter = vd_bins::home_body_charter(seed).expect("its charter");
    let words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let artifact = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    if args[1] == "--find-ice" {
        // ★ B207: the macro world's ice today (the facies' ICE bit), its land nodes by height, spread over the faces.
        let ice_bit = vd_terrain::solve::FACIES_ICE << vd_terrain::artifact::FACIES_SHIFT;
        let mut found: Vec<(i16, u32)> = Vec::new();
        let mut land = 0usize;
        for node in 0..lattice.node_count() as u32 {
            let row = artifact.rows[node as usize];
            if row.z_m <= artifact.sea_m {
                continue;
            }
            land += 1;
            if row.receiver_facies & ice_bit != 0 {
                found.push((row.z_m - artifact.sea_m, node));
            }
        }
        println!(
            "{} land nodes under ice of {land} ({:.2} %)",
            found.len(),
            100.0 * found.len() as f64 / land.max(1) as f64
        );
        found.sort_by_key(|f| std::cmp::Reverse(f.0));
        let mut seen = std::collections::BTreeSet::new();
        for (over, node) in &found {
            let (face, i, j) = lattice.split(*node);
            if seen.insert((format!("{face:?}"), i / 100, j / 100)) && seen.len() <= 16 {
                let province =
                    vd_terrain::strata::Province::from_code(artifact.rows[*node as usize].province);
                let d = vd_terrain::units::unit_of_direction(lattice.direction(*node));
                println!(
                    "  node {node} ({face:?} {i} {j}, {province:?}): {over} m over the sea, dir {:.9},{:.9},{:.9}",
                    d[0], d[1], d[2]
                );
            }
        }
        return;
    }
    if args[1] == "--find-layered" {
        use vd_terrain::strata::Province;
        // The node laws' lowering, to find where layered rock erodes slowly (bare walls by Glade's calibration, B204).
        let laws = Context {
            lattice: &lattice,
            rows: &artifact,
            sea_m: artifact.sea_m,
            words: SubstanceWords::of(&words),
        };
        let slow = args.iter().any(|a| a == "--slow");
        let mut found: Vec<(i32, u32, i16)> = Vec::new();
        // The layered land's lowering: where Glade's talus leaves a 138 m face bare (U under ~0.3–0.7 mm/yr) or buries it.
        let edges = [0.1e-3, 0.3e-3, 0.7e-3, 1.5e-3, f64::MAX];
        let mut by_u = [0usize; 5];
        for node in 0..lattice.node_count() as u32 {
            let row = artifact.rows[node as usize];
            let layered = matches!(
                Province::from_code(row.province),
                Some(Province::FlatShelf | Province::DeepSediment)
            );
            if !layered
                || vd_terrain::substance::is_sea(row)
                || vd_terrain::substance::is_lake(row)
                || row.z_m <= artifact.sea_m
            {
                continue;
            }
            let relief = lattice
                .neighbours(node)
                .iter()
                .filter(|&&n| n != vd_terrain::macro_lattice::NO_NODE)
                .map(|&n| (i32::from(artifact.rows[n as usize].z_m) - i32::from(row.z_m)).abs())
                .max()
                .unwrap_or(0);
            let u = match vd_terrain::substance::node(&laws, node, None) {
                Some(Ground::Land(l)) => l.u_m_yr.to_f64(),
                _ => f64::MAX,
            };
            by_u[edges.iter().position(|&e| u < e).unwrap_or(4)] += 1;
            let high = args.iter().any(|a| a == "--high");
            let wanted = if high {
                relief >= 300 && row.z_m - artifact.sea_m >= 1_000
            } else {
                (150..=800).contains(&relief)
            };
            if wanted && (!slow || u < 0.2e-3) {
                found.push((relief, node, row.z_m - artifact.sea_m));
            }
        }
        found.sort_by_key(|f| std::cmp::Reverse(f.0));
        let all: usize = by_u.iter().sum();
        println!(
            "the layered land's lowering over {all} nodes: <0.1 {:.1} %, 0.1–0.3 {:.1} %, 0.3–0.7 {:.1} %, 0.7–1.5 {:.1} %, >1.5 mm/yr {:.1} %",
            100.0 * by_u[0] as f64 / all as f64,
            100.0 * by_u[1] as f64 / all as f64,
            100.0 * by_u[2] as f64 / all as f64,
            100.0 * by_u[3] as f64 / all as f64,
            100.0 * by_u[4] as f64 / all as f64
        );
        println!(
            "{} layered land nodes with 150–800 m to a neighbour{}",
            found.len(),
            if slow {
                " and a lowering under 0.2 mm/yr"
            } else {
                ""
            }
        );
        for (relief, node, over) in found.iter().take(if args.iter().any(|a| a == "--high") {
            200
        } else {
            12
        }) {
            let (face, i, j) = lattice.split(*node);
            let province = Province::from_code(artifact.rows[*node as usize].province);
            println!(
                "  node {node} ({face:?} {i} {j}, {province:?}): {over} m over the sea, {relief} m to its neighbour"
            );
        }
        return;
    }
    // The place: a tile (the 16 m block at its middle), or the node a number or a direction names (the block on it).
    let numbers = |s: &str| -> Vec<f64> {
        s.split(',')
            .map(|x| x.trim().parse().expect("a number"))
            .collect()
    };
    let named = if let Some(n) = args[1].strip_prefix("node:") {
        Some(n.trim().parse::<u32>().expect("a node"))
    } else {
        args[1].strip_prefix("dir:").map(|d| {
            let v = numbers(d);
            vd_bins::drainage_gates::node_under(
                &lattice,
                vd_core::glam::DVec3::new(v[0], v[1], v[2]).normalize(),
            )
        })
    };
    let (key, centre) = match named {
        Some(node) => {
            let (face, i, j) = lattice.split(node);
            let key = TileKey {
                face,
                tx: i.div_euclid(TILE_NODES),
                ty: j.div_euclid(TILE_NODES),
            };
            (key, (i + 1, j + 1))
        }
        None => {
            let t = numbers(&args[1]);
            let key = TileKey {
                face: vd_seed::bend::Face::from_index(t[0] as u8).expect("a face"),
                tx: t[1] as i32,
                ty: t[2] as i32,
            };
            (
                key,
                (
                    key.tx * TILE_NODES + TILE_NODES / 2,
                    key.ty * TILE_NODES + TILE_NODES / 2,
                ),
            )
        }
    };
    // ★ B220 (`--cover-map`): THE COVER LAW OVER THE WHOLE BODY — the climate's seasons run once on the stored world (the
    // record the shard ships, `sea_wind::climate_of`), every land node's plants' climate (its row's annual mean plus its
    // cell's seasonal anomaly) and its life form by BIOME1 and the treeline; an equirectangular map of the forms (the sea
    // blue) and each form's share of the land.
    if args.iter().any(|a| a == "--cover-map") {
        use vd_terrain::substance::{LifeForm, cover};
        let record = vd_terrain::sea_wind::sea_wind(&body, &lattice, &words, &artifact, 10)
            .expect("the body's climate");
        let climate = vd_terrain::substance::CoverClimate::new(
            &record,
            &SubstanceWords::of(&words),
            artifact.sea_m,
        )
        .expect("a version-11 record and air");
        let rows = &artifact.rows;
        let colour = |f: LifeForm| -> [u8; 3] {
            match f {
                LifeForm::Bare => [200, 200, 205],
                LifeForm::Desert => [225, 195, 140],
                LifeForm::Tundra => [150, 160, 120],
                LifeForm::Grass => [175, 200, 90],
                LifeForm::Scrub => [150, 140, 70],
                LifeForm::Broadleaf => [40, 120, 40],
                LifeForm::Conifer => [20, 75, 55],
            }
        };
        let (w, h) = (1440usize, 720usize);
        let mut img = vec![0u8; w * h * 3];
        // The green share alone (Cai et al. 2025): bare brown to full green, the sea blue.
        let mut green_img = vec![0u8; w * h * 3];
        let mut shares: Vec<f64> = Vec::new();
        let mut census = [0u64; 7];
        let mut share_sum = [0.0f64; 7];
        let edge = f64::from(lattice.edge);
        for py in 0..h {
            let lat = (0.5 - (py as f64 + 0.5) / h as f64) * std::f64::consts::PI;
            for px in 0..w {
                let lon = ((px as f64 + 0.5) / w as f64 - 0.5) * std::f64::consts::TAU;
                let v = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
                let face = vd_seed::bend::face_of(v);
                let (ft, fs) = vd_seed::bend::face_coords(face, v);
                let u = ((vd_seed::bend::unbend(ft) + 1.0) / 2.0 * edge - 0.5)
                    .round()
                    .clamp(0.0, edge - 1.0);
                let ww = ((vd_seed::bend::unbend(fs) + 1.0) / 2.0 * edge - 0.5)
                    .round()
                    .clamp(0.0, edge - 1.0);
                let node = lattice.index(face, u as i32, ww as i32);
                let row = rows[node as usize];
                let at = (py * w + px) * 3;
                if vd_terrain::substance::is_sea(row) || vd_terrain::substance::is_lake(row) {
                    img[at..at + 3].copy_from_slice(&[40, 70, 140]);
                    green_img[at..at + 3].copy_from_slice(&[40, 70, 140]);
                    continue;
                }
                let d = [
                    vd_terrain::gf::Gf::from_f64(v[0]),
                    vd_terrain::gf::Gf::from_f64(v[1]),
                    vd_terrain::gf::Gf::from_f64(v[2]),
                ];
                let Some(clim) = climate.climate(d, row) else {
                    continue;
                };
                let alpha = vd_terrain::substance::pet_ratio(row)
                    .map_or(vd_terrain::gf::Gf::ZERO, |x| {
                        (vd_terrain::gf::Gf::ONE / x).lesser(vd_terrain::gf::Gf::ONE)
                    });
                let c = cover(&clim, alpha, climate.green(d, row), vd_terrain::gf::Gf::ONE);
                if std::env::var("VD_COVER_PROBE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    == Some(py)
                {
                    println!(
                        "probe x {px} node {node}: rain {:.0} mm, T {:.1} K, aridity {}, alpha {:.2}, tc {:.1} tw {:.1} gdd5 {:.0}, green {:.2}, form {:?}",
                        vd_terrain::substance::rain_mm_yr(row).to_f64(),
                        vd_terrain::substance::temperature_k(row).to_f64(),
                        row.aridity,
                        alpha.to_f64(),
                        clim.tc_c.to_f64(),
                        clim.tw_c.to_f64(),
                        clim.gdd5.to_f64(),
                        climate.green(d, row).to_f64(),
                        c.form
                    );
                }
                let k = c.form as usize;
                census[k] += 1;
                share_sum[k] += c.share.to_f64();
                let base = colour(c.form);
                let t = 0.35 + 0.65 * c.share.to_f64();
                let tint = |x: u8| ((f64::from(x) * t + 235.0 * (1.0 - t)).round()) as u8;
                img[at..at + 3].copy_from_slice(&[tint(base[0]), tint(base[1]), tint(base[2])]);
                let g = c.share.to_f64();
                shares.push(g);
                let mix = |a: f64, b: f64| (a + (b - a) * g).round() as u8;
                green_img[at..at + 3].copy_from_slice(&[
                    mix(196.0, 30.0),
                    mix(170.0, 120.0),
                    mix(120.0, 35.0),
                ]);
            }
        }
        // The stands' own nodes (`VD_COVER_NODES=n1,n2,…`): each one's climate and cover, its 3 × 3's forms.
        for n in std::env::var("VD_COVER_NODES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|t| t.trim().parse::<u32>().ok())
        {
            let row = rows[n as usize];
            let dv = lattice.direction(n);
            let v = [dv[0].raw() as f64, dv[1].raw() as f64, dv[2].raw() as f64];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let d = v.map(|x| vd_terrain::gf::Gf::from_f64(x / len));
            let Some(clim) = climate.climate(d, row) else {
                println!("stand node {n}: no climate");
                continue;
            };
            let alpha = vd_terrain::substance::pet_ratio(row)
                .map_or(vd_terrain::gf::Gf::ZERO, |x| {
                    (vd_terrain::gf::Gf::ONE / x).lesser(vd_terrain::gf::Gf::ONE)
                });
            let c = cover(&clim, alpha, climate.green(d, row), vd_terrain::gf::Gf::ONE);
            println!(
                "stand node {n}: z {} m over the sea {}, rain {:.0} mm, T {:.1} K, tc {:.1} tw {:.1}, alpha {:.2}, green {:.2}, form {:?}, sea {}",
                row.z_m,
                artifact.sea_m,
                vd_terrain::substance::rain_mm_yr(row).to_f64(),
                vd_terrain::substance::temperature_k(row).to_f64(),
                clim.tc_c.to_f64(),
                clim.tw_c.to_f64(),
                alpha.to_f64(),
                c.share.to_f64(),
                c.form,
                vd_terrain::substance::is_sea(row)
            );
        }
        let out = args
            .iter()
            .position(|a| a == "--cover-map")
            .and_then(|i| args.get(i + 1))
            .expect("an output path");
        let mut f = std::fs::File::create(out).expect("the map");
        write!(f, "P6\n{w} {h}\n255\n").expect("a header");
        f.write_all(&img).expect("the pixels");
        let green_out = format!("{}_green.ppm", out.trim_end_matches(".ppm"));
        let mut f = std::fs::File::create(&green_out).expect("the green map");
        write!(f, "P6\n{w} {h}\n255\n").expect("a header");
        f.write_all(&green_img).expect("the pixels");
        shares.sort_by(f64::total_cmp);
        let q = |p: f64| shares[((shares.len() - 1) as f64 * p) as usize];
        println!(
            "B220 GREEN SHARE over the land pixels: mean {:.2}, deciles 10/50/90 % {:.2} / {:.2} / {:.2}",
            shares.iter().sum::<f64>() / shares.len().max(1) as f64,
            q(0.1),
            q(0.5),
            q(0.9)
        );
        let land: u64 = census.iter().sum();
        let names = [
            "bare",
            "desert",
            "tundra",
            "grass",
            "scrub",
            "broadleaf",
            "conifer",
        ];
        for k in 0..7 {
            println!(
                "B220 COVER MAP {:9}: {:5.1} % of the land pixels, mean share {:.2}",
                names[k],
                100.0 * census[k] as f64 / land.max(1) as f64,
                share_sum[k] / census[k].max(1) as f64
            );
        }
        return;
    }
    // ★ THE OWNER'S STANDS (2026-11-09: "show me the grass / forests areas visuals, also the beach lines"; `--find-stands
    // SX,SY,SZ RECORD.bin`): the flat lowland nodes (their eight neighbours within 60 m, 10–400 m over the sea) where the
    // capture's star (its direction in the body's frame) stands 25–60° up — the grassland and the broad-leaved forest by the
    // cover law (the greenest first), and the coast (a sea neighbour, under 40 m over the sea); each one's direction, height,
    // province and the body's radius for its poses. The climate record is computed once and kept at RECORD.bin.
    if let Some(i) = args.iter().position(|a| a == "--find-stands") {
        use vd_terrain::gf::Gf;
        use vd_terrain::substance::{LifeForm, cover};
        let s: Vec<f64> = args[i + 1]
            .split(',')
            .map(|v| v.trim().parse().expect("a number"))
            .collect();
        let sl = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
        let sun = [s[0] / sl, s[1] / sl, s[2] / sl];
        let path = &args[i + 2];
        let record = match std::fs::read(path)
            .ok()
            .and_then(|b| vd_terrain::sea_wind::SeaWind::from_bytes(&b))
        {
            Some(r) => r,
            None => {
                let r = vd_terrain::sea_wind::sea_wind(&body, &lattice, &words, &artifact, 12)
                    .expect("the body's climate");
                std::fs::write(path, r.to_bytes()).expect("the record kept");
                r
            }
        };
        let climate = vd_terrain::substance::CoverClimate::new(
            &record,
            &SubstanceWords::of(&words),
            artifact.sea_m,
        )
        .expect("a record with the plants' seasons");
        let rows = &artifact.rows;
        let (mut grass, mut forest, mut coast) = (Vec::new(), Vec::new(), Vec::new());
        // ★ THE SHORES' KINDS (2026-11-09, the sand by law): each coast's rocks and its coldest season's air at the sea's
        // level; the lake shores and the river banks for the banks' wet band.
        let (mut lake_shore, mut river, mut steep, mut basalt) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let grid = vd_terrain::seasons::grid::ClimateGrid::new(Gf::ONE, record.rows as usize);
        let cells = record.east_cms.len();
        let seasons = record.seasons as usize;
        let coldest_c = |d: [Gf; 3]| -> f64 {
            (0..seasons)
                .map(|s| {
                    grid.reading(d)
                        .iter()
                        .map(|(c, w)| w.to_f64() * f64::from(record.season_t_k[s * cells + c]))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min)
                + vd_terrain::sea_wind::SEASON_T_BASE_K as f64
                - 273.15
        };
        for node in 0..lattice.node_count() as u32 {
            let row = rows[node as usize];
            let over = i32::from(row.z_m) - i32::from(artifact.sea_m);
            if !(10..=400).contains(&over)
                || vd_terrain::substance::is_sea(row)
                || vd_terrain::substance::is_lake(row)
            {
                continue;
            }
            let around = lattice.neighbours(node);
            // ★ A STEEP COAST (the wet rock): the sea beside it and a neighbour over 150 m higher.
            let by_sea = around.iter().any(|&n| {
                n != vd_terrain::macro_lattice::NO_NODE
                    && vd_terrain::substance::is_sea(rows[n as usize])
            });
            let rise = around
                .iter()
                .filter(|&&n| n != vd_terrain::macro_lattice::NO_NODE)
                .map(|&n| i32::from(rows[n as usize].z_m) - i32::from(row.z_m))
                .max()
                .unwrap_or(0);
            if by_sea && rise > 150 {
                let dv = lattice.direction(node);
                let v = [dv[0].raw() as f64, dv[1].raw() as f64, dv[2].raw() as f64];
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                let d = [v[0] / len, v[1] / len, v[2] / len];
                let elev = (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2])
                    .asin()
                    .to_degrees();
                if (25.0..=60.0).contains(&elev) {
                    steep.push((f64::from(rise), node, over, elev, d, true, LifeForm::Bare));
                }
            }
            if around.iter().any(|&n| {
                n == vd_terrain::macro_lattice::NO_NODE
                    || (!vd_terrain::substance::is_sea(rows[n as usize])
                        && (i32::from(rows[n as usize].z_m) - i32::from(row.z_m)).abs() > 60)
            }) {
                continue;
            }
            let dv = lattice.direction(node);
            let v = [dv[0].raw() as f64, dv[1].raw() as f64, dv[2].raw() as f64];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let d = [v[0] / len, v[1] / len, v[2] / len];
            let elev = (d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2])
                .asin()
                .to_degrees();
            if !(25.0..=60.0).contains(&elev) {
                continue;
            }
            let at_sea = around
                .iter()
                .any(|&n| vd_terrain::substance::is_sea(rows[n as usize]));
            let gd = d.map(Gf::from_f64);
            let Some(clim) = climate.climate(gd, row) else {
                continue;
            };
            let alpha = vd_terrain::substance::pet_ratio(row)
                .map_or(Gf::ZERO, |x| (Gf::ONE / x).lesser(Gf::ONE));
            let c = cover(&clim, alpha, climate.green(gd, row), Gf::ONE);
            let entry = (c.share.to_f64(), node, over, elev, d, at_sea, c.form);
            let by_lake = around
                .iter()
                .any(|&n| vd_terrain::substance::is_lake(rows[n as usize]));
            if !at_sea && by_lake && over < 200 {
                lake_shore.push(entry);
            }
            let water = vd_terrain::substance::law_water_of_row(row).to_f64();
            if !at_sea && !by_lake {
                river.push((water, node, over, elev, d, at_sea, c.form));
            }
            if at_sea && over < 40 {
                let rocks = vd_terrain::substance::province_rocks(
                    vd_terrain::strata::Province::from_code(row.province)
                        .unwrap_or(vd_terrain::strata::Province::CrystallineBasement),
                );
                let one = f64::from(vd_terrain::substance::SHARE_ONE);
                let basalt_share =
                    f64::from(rocks[vd_terrain::substance::Material::Basalt as usize]) / one;
                if basalt_share >= 0.5 {
                    basalt.push((basalt_share, node, over, elev, d, true, c.form));
                }

                println!(
                    "COASTINFO node {node}: basalt {:.2} limestone {:.2} coldest {:.1} C, {over} m, star {elev:.1}, dir {:.9},{:.9},{:.9}",
                    f64::from(rocks[vd_terrain::substance::Material::Basalt as usize]) / one,
                    f64::from(rocks[vd_terrain::substance::Material::Limestone as usize]) / one,
                    coldest_c(gd),
                    d[0],
                    d[1],
                    d[2]
                );
                coast.push(entry);
            } else if !at_sea && c.form == LifeForm::Grass {
                grass.push(entry);
            } else if !at_sea && c.form == LifeForm::Broadleaf {
                forest.push(entry);
            }
        }
        let laws = Context {
            lattice: &lattice,
            rows: &artifact,
            sea_m: artifact.sea_m,
            words: SubstanceWords::of(&words),
        };
        println!(
            "the body's radius {} m, the sea {} m",
            body.radius_m(),
            artifact.sea_m
        );
        for (name, list) in [
            ("GRASS", &mut grass),
            ("FOREST", &mut forest),
            ("COAST", &mut coast),
            ("LAKESHORE", &mut lake_shore),
            ("RIVER", &mut river),
            ("STEEPCOAST", &mut steep),
            ("BASALTCOAST", &mut basalt),
        ] {
            list.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!("{name}: {} nodes", list.len());
            for (share, node, over, elev, d, _, form) in list.iter().take(8) {
                let province = match vd_terrain::substance::node(&laws, *node, None) {
                    Some(Ground::Land(l)) => format!(
                        "{:?}, soil {}",
                        l.province,
                        l.soil_m
                            .map_or("—".to_owned(), |s| format!("{:.2} m", s.to_f64()))
                    ),
                    _ => "—".to_owned(),
                };
                // The first sea neighbour's direction (a coast's view toward its water).
                let sea_dir = lattice
                    .neighbours(*node)
                    .iter()
                    .find(|&&n| {
                        vd_terrain::substance::is_sea(rows[n as usize])
                            || vd_terrain::substance::is_lake(rows[n as usize])
                    })
                    .map_or(String::new(), |&n| {
                        let v = lattice.direction(n).map(|g| g.raw() as f64);
                        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                        format!(", sea {:.9},{:.9},{:.9}", v[0] / l, v[1] / l, v[2] / l)
                    });
                println!(
                    "STAND {name} node {node}: share {share:.2} {form:?}, {over} m over the sea, the star {elev:.1}° up, {province}, dir {:.9},{:.9},{:.9}{sea_dir}",
                    d[0], d[1], d[2]
                );
            }
        }
        return;
    }
    // ★ B220 step two (`--wet-map OUT.ppm`): one run of the chain on the stored world; each climate cell's seasons' shares of
    // its year's rain and potential evaporation and its seasons' air anomalies (kept beside the map as `OUT_seasons.txt` for
    // the stands' runs); on a 720 × 360 map each land node's bucket (`substance::bucket_year`: its row's year of rain and
    // PET spread by its cell's seasons, its soil depth's capacity, its frozen seasons) on the Arno control curve, and the
    // saturated share it gives in four quarters of the year — the census by land area.
    if args.iter().any(|a| a == "--wet-map") {
        use vd_terrain::gf::Gf;
        use vd_terrain::substance::{BUCKET_WATER_PER_M, SaturationCurve, bucket_flows};
        let out = args
            .iter()
            .position(|a| a == "--wet-map")
            .and_then(|i| args.get(i + 1))
            .expect("an output path")
            .clone();
        let started = std::time::Instant::now();
        let (seasons, rain_share, pet_share, anomaly) = if let Some(ws) = wet_seasons(&args) {
            (ws.seasons, ws.rain, ws.pet, ws.anomaly)
        } else {
            let state = vd_terrain::sea_wind::stored_chain(&body, &lattice, &words, &artifact, 12)
                .expect("the body's climate");
            let air = &state.last_season_air;
            let seasons = air.len();
            let cells = air[0].rain.len();
            println!(
                "the chain in {:.0} s: {seasons} seasons, {cells} cells",
                started.elapsed().as_secs_f64()
            );
            // Each cell's seasons: the shares of its year's rain and PET, and its air's anomaly from its year's mean.
            let shares = |v: Vec<f64>| -> Vec<f64> {
                let year: f64 = v.iter().sum();
                v.iter()
                    .map(|x| {
                        if year > 0.0 {
                            x / year
                        } else {
                            1.0 / seasons as f64
                        }
                    })
                    .collect()
            };
            let rain_share: Vec<Vec<f64>> = (0..cells)
                .map(|c| shares((0..seasons).map(|s| air[s].rain[c].to_f64()).collect()))
                .collect();
            let pet_share: Vec<Vec<f64>> = (0..cells)
                .map(|c| shares((0..seasons).map(|s| air[s].pet[c].to_f64()).collect()))
                .collect();
            let anomaly: Vec<Vec<f64>> = (0..cells)
                .map(|c| {
                    let mean =
                        (0..seasons).map(|s| air[s].t_k[c].to_f64()).sum::<f64>() / seasons as f64;
                    (0..seasons)
                        .map(|s| air[s].t_k[c].to_f64() - mean)
                        .collect()
                })
                .collect();
            let mut f =
                std::fs::File::create(format!("{}_seasons.txt", out.trim_end_matches(".ppm")))
                    .expect("the seasons file");
            writeln!(f, "{seasons} {cells}").expect("a header");
            for c in 0..cells {
                let line: Vec<String> = rain_share[c]
                    .iter()
                    .chain(&pet_share[c])
                    .chain(&anomaly[c])
                    .map(|v| format!("{v:.6}"))
                    .collect();
                writeln!(f, "{}", line.join(" ")).expect("a cell");
            }
            (seasons, rain_share, pet_share, anomaly)
        };
        let grid = vd_terrain::seasons::grid::ClimateGrid::new(
            Gf::ONE,
            vd_terrain::seasons::chain::CLIMATE_ROWS,
        );
        let curve = SaturationCurve::Arno(Gf::ZERO);
        let season_days = SubstanceWords::of(&words).year_s as f64 / 86_400.0 / seasons as f64;
        let (w, h) = (720usize, 360usize);
        let edge = f64::from(lattice.edge);
        let rows = &artifact.rows;
        // Each pixel: None for water, else (weight, each season's share, the soil's capacity in mm).
        let pixel = |ctx: &Context, py: usize, px: usize| -> Option<(f64, Vec<f64>, f64)> {
            let lat = (0.5 - (py as f64 + 0.5) / h as f64) * std::f64::consts::PI;
            let lon = ((px as f64 + 0.5) / w as f64 - 0.5) * std::f64::consts::TAU;
            let v = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
            let face = vd_seed::bend::face_of(v);
            let (ft, fs) = vd_seed::bend::face_coords(face, v);
            let u = ((vd_seed::bend::unbend(ft) + 1.0) / 2.0 * edge - 0.5)
                .round()
                .clamp(0.0, edge - 1.0);
            let ww = ((vd_seed::bend::unbend(fs) + 1.0) / 2.0 * edge - 0.5)
                .round()
                .clamp(0.0, edge - 1.0);
            let node = lattice.index(face, u as i32, ww as i32);
            let row = rows[node as usize];
            let vd_terrain::substance::Ground::Land(laws) =
                vd_terrain::substance::node(ctx, node, None)?
            else {
                return None;
            };
            let d = v.map(Gf::from_f64);
            let (mut rs, mut ps, mut an) =
                (vec![0.0; seasons], vec![0.0; seasons], vec![0.0; seasons]);
            for (c, wt) in grid.reading(d) {
                for s in 0..seasons {
                    rs[s] += wt.to_f64() * rain_share[c][s];
                    ps[s] += wt.to_f64() * pet_share[c][s];
                    an[s] += wt.to_f64() * anomaly[c][s];
                }
            }
            let p = vd_terrain::substance::rain_mm_yr(row).to_f64();
            let pet = vd_terrain::substance::pet_ratio(row).map_or(0.0, |r| r.to_f64() * p);
            let t = vd_terrain::substance::temperature_k(row).to_f64();
            let cap = laws
                .soil_m
                .map_or(0.0, |m| m.to_f64() * BUCKET_WATER_PER_M * 1000.0);
            let flows = bucket_flows(
                &rs.iter().map(|r| Gf::from_f64(r * p)).collect::<Vec<_>>(),
                &ps.iter().map(|r| Gf::from_f64(r * pet)).collect::<Vec<_>>(),
                &an.iter().map(|a| t + a <= 273.15).collect::<Vec<_>>(),
                Gf::from_f64(cap),
                &curve,
            );
            // Each season's recharge, mm a day.
            Some((
                lat.cos(),
                flows
                    .iter()
                    .map(|f| (f.1.to_f64() / season_days).max(0.0))
                    .collect(),
                cap,
            ))
        };
        let threads = 12;
        // Each pixel's node reading: its soil, its recharge by season and its cap (none off the land).
        type Band = Option<(f64, Vec<f64>, f64)>;
        let bands: Vec<Vec<Band>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..threads)
                .map(|k| {
                    let pixel = &pixel;
                    let (lattice, artifact, words) = (&lattice, &artifact, &words);
                    scope.spawn(move || {
                        let ctx = Context {
                            lattice,
                            rows: artifact,
                            sea_m: artifact.sea_m,
                            words: SubstanceWords::of(words),
                        };
                        (0..h)
                            .filter(|py| py % threads == k)
                            .flat_map(|py| (0..w).map(move |px| (py, px)))
                            .map(|(py, px)| ((py, px), pixel(&ctx, py, px)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut all = vec![vec![None; w]; h];
            for j in jobs {
                for ((py, px), v) in j.join().expect("a band") {
                    all[py][px] = v;
                }
            }
            all
        });
        // Four quarters' maps side by side (a quarter's first season), the share white-to-blue over the land, the sea dark.
        let quarters: Vec<usize> = (0..4).map(|q| q * seasons / 4).collect();
        let mut img = vec![0u8; 4 * w * h * 3];
        let (mut land, mut sum_q, mut annual) = (0.0, [0.0f64; 4], Vec::new());
        let mut no_soil = 0.0;
        for (py, row) in bands.iter().enumerate() {
            for (px, band) in row.iter().enumerate() {
                for (q, s) in quarters.iter().enumerate() {
                    let at = (py * 4 * w + q * w + px) * 3;
                    let rgb = match band {
                        None => [25, 35, 60],
                        Some((_, f, _)) => {
                            let x = (f[*s] / 4.0).clamp(0.0, 1.0);
                            [
                                (230.0 - 200.0 * x) as u8,
                                (215.0 - 150.0 * x) as u8,
                                (190.0 - 20.0 * x) as u8,
                            ]
                        }
                    };
                    img[at..at + 3].copy_from_slice(&rgb);
                }
                if let Some((wt, f, cap)) = band {
                    land += wt;
                    if *cap <= 0.0 {
                        no_soil += wt;
                    }
                    for (q, s) in quarters.iter().enumerate() {
                        sum_q[q] += wt * f[*s];
                    }
                    annual.push((f.iter().sum::<f64>() / seasons as f64, *wt));
                }
            }
        }
        let mut f = std::fs::File::create(&out).expect("the map");
        write!(f, "P6\n{} {h}\n255\n", 4 * w).expect("a header");
        f.write_all(&img).expect("the pixels");
        annual.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total: f64 = annual.iter().map(|a| a.1).sum();
        let q = |p: f64| {
            let mut acc = 0.0;
            for (v, wt) in &annual {
                acc += wt;
                if acc >= p * total {
                    return *v;
                }
            }
            annual.last().map_or(0.0, |a| a.0)
        };
        println!(
            "B220 WET MAP (the plain bucket): the recharge by land area, mm a day — quarters {:.3} / {:.3} / {:.3} / {:.3}; the year's mean deciles 10/50/90 % {:.3} / {:.3} / {:.3}; land with no soil bucket {:.1} %; {:.0} s",
            sum_q[0] / land,
            sum_q[1] / land,
            sum_q[2] / land,
            sum_q[3] / land,
            q(0.1),
            q(0.5),
            q(0.9),
            100.0 * no_soil / land,
            started.elapsed().as_secs_f64()
        );
        return;
    }
    // ★ B215 step 1 (`--landscape-time`): each node's landscape's time (years since its ground was last raised: its plate's
    // raise, or its belt's window where that opened later — the 8 km solve's own law, `solve::erosion_starts`) at the stand
    // and its 3 × 3, from the land and belts the solve starts from.
    if args.iter().any(|a| a == "--landscape-time") {
        let cores = vd_terrain::par::Cores(10);
        let land = vd_terrain::land::initial_land_on(&body, &lattice, &words.land(), cores);
        let belts = vd_terrain::belts::belts(&body, &lattice, &words, &land, words.age_yr);
        let raise =
            vd_terrain::solve::raise_times(&land.plates, words.age_yr, belts.report.t_m_yr > 0);
        let starts = vd_terrain::solve::erosion_starts(&belts, &raise, &land.plate, words.age_yr);
        let node = lattice.index(key.face, centre.0, centre.1);
        let myr = |n: u32| (words.age_yr - starts[n as usize]) as f64 / 1e6;
        print!(
            "LANDSCAPE TIME at node {node}: {:.1} Myr (age {:.0} Myr; belt {}, plate {}) | 3x3:",
            myr(node),
            words.age_yr as f64 / 1e6,
            belts.total[node as usize] > 0,
            land.plate[node as usize]
        );
        for n in lattice.neighbours(node) {
            print!(" {:.1}", myr(n));
        }
        println!();
        // The belt under the stand: its kind, and its margin's influx today against its window's opening (a slowing
        // collision falls as `e^(−t/τ)`).
        for w in belts.wedge.iter().filter(|w| w.node == node) {
            let dt = (words.age_yr - w.start_yr) as f64;
            let decay = w.tau_yr.map_or(1.0, |t| (-dt / t.to_f64()).exp());
            println!(
                "  wedge: side {} (0 pro, 1 retro, 2 Andean), window {:.1} Myr, influx at the opening {:.1} m²/yr, today {:.3e} m²/yr",
                w.side,
                dt / 1e6,
                w.f0_m2_yr.to_f64(),
                w.f0_m2_yr.to_f64() * decay
            );
        }
        let mut all: Vec<f64> = (0..lattice.node_count() as u32)
            .filter(|&n| belts.total[n as usize] > 0)
            .map(myr)
            .collect();
        all.sort_by(f64::total_cmp);
        if !all.is_empty() {
            println!(
                "  belts' landscape times: {} nodes, min {:.1}, median {:.1}, max {:.1} Myr",
                all.len(),
                all[0],
                all[all.len() / 2],
                all[all.len() - 1]
            );
        }
        return;
    }
    let geom = LevelGeom::of(FineLevel::L1, &body, &lattice).expect("a level");
    // The 3 × 3 finished 128 m tiles around `key`, each from its own nine raw tiles.
    let ring: Vec<TileKey> = block_keys(key, geom).into_iter().flatten().collect();
    let mut all: Vec<TileKey> = ring
        .iter()
        .flat_map(|&k| block_keys(k, geom).into_iter().flatten())
        .collect();
    all.sort();
    all.dedup();
    let started = std::time::Instant::now();
    // ★ B208 (`--glacial`): the 128 m tiles under the glacial epoch — each node's line, air and Ohmura's summer by the
    // macro's climate laws, the epoch's five states (Lisiecki & Raymo 2005 binned, Porter 2001's 4.7 K; a NAMED Earth
    // history, the owner's word owed).
    let glacial = args.iter().any(|a| a == "--glacial");
    let sea_bit = vd_terrain::solve::FACIES_SEA << vd_terrain::artifact::FACIES_SHIFT;
    let wet = artifact
        .rows
        .iter()
        .filter(|r| r.receiver_facies & sea_bit != 0)
        .count() as f64
        / artifact.rows.len() as f64;
    let laws = vd_terrain::climate::climate_laws(&body, &words, vd_terrain::gf::Gf::from_f64(wet));
    let datum = i32::from(artifact.sea_m) * vd_terrain::solve::Z_STEPS_PER_M;
    let node_climate =
        |node: u32| -> Option<(vd_terrain::gf::Gf, vd_terrain::gf::Gf, vd_terrain::gf::Gf)> {
            use vd_terrain::gf::Gf;
            let row = artifact.rows.get(node as usize)?;
            let d = lattice.direction(node);
            let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let sin_lat = Gf::from_f64(v[vd_recipe::height::POLE_AXIS] / len);
            let rain = (2f64.powf(f64::from(row.rain) / 16.0) - 1.0)
                .round()
                .max(0.0) as u32;
            let ela = vd_terrain::climate::ela_z(&laws, sin_lat, rain, datum);
            let ela_m = f64::from(ela) / f64::from(vd_terrain::solve::Z_STEPS_PER_M)
                - f64::from(artifact.sea_m);
            let t_sea =
                vd_terrain::climate::temperature_k(&laws, sin_lat, Gf::ZERO).to_f64() - 273.15;
            Some((
                Gf::from_f64(ela_m),
                Gf::from_f64(t_sea),
                vd_terrain::climate::ohmura_ela_summer_c(rain),
            ))
        };
    let glacial_nodes = vd_terrain::fine::l1::GlacialNodes {
        at: &node_climate,
        lapse_k_m: laws.lapse_k_m,
        gravity: vd_terrain::gf::Gf::from_f64(f64::from(charter.gravity_mm_s2) / 1_000.0),
        states: [
            (0.158, 0.0),
            (0.393, 1.18),
            (0.287, 2.35),
            (0.132, 3.53),
            (0.031, 4.70),
        ]
        .map(|(w, dt)| {
            (
                vd_terrain::gf::Gf::from_f64(w),
                vd_terrain::gf::Gf::from_f64(dt),
            )
        })
        .to_vec(),
    };
    // ★ B214's TRY (`--form DIR [--gamma G]`): the owner's mountain assets (`DIR/*.f32`, square height forms in 0..1, the try's
    // import from the NatureManufacture meshes) as an UPLIFT FORM of the 128 m solve. By the 8 km world: a form per macro
    // node over a window two nodes wide (cos² each axis, so the four windows over a point sum to one and every edge fades to
    // nought), picked, turned and mirrored by a hash of the node, weighted by the node's mountain share (its 3 × 3 rows'
    // range over 300–900 m, the try's numbers); each point's rise times `exp(γ·Σ w·share·(form − its mean))` (γ the try's
    // contrast, 3 by default). The node means stay held, so the 8 km world does not move; the law erodes the massif.
    let form_dir = args
        .iter()
        .position(|a| a == "--form")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let gamma: f64 = args
        .iter()
        .position(|a| a == "--gamma")
        .and_then(|i| args.get(i + 1))
        .map_or(3.0, |v| v.parse().expect("a contrast"));
    let forms: Vec<(Vec<f32>, usize, f64)> = form_dir
        .as_deref()
        .map(|dir| {
            let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
                .expect("the forms' folder")
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "f32"))
                .collect();
            names.sort();
            names
                .iter()
                .map(|p| {
                    let bytes = std::fs::read(p).expect("a form");
                    let h: Vec<f32> = bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    let side = (h.len() as f64).sqrt() as usize;
                    let mean = h.iter().map(|&x| f64::from(x)).sum::<f64>() / h.len() as f64;
                    (h, side, mean)
                })
                .collect()
        })
        .unwrap_or_default();
    let form_salt = artifact.digest()[1];
    // ★ B216 (`--pulse`): THE LAST UPLIFT PULSE — each node's time since its massif last rose in a pulse, the time its asset
    // has eroded for. A belt's pulses are a Poisson process over the belt's window with the mean recurrence
    // [`PULSE_RECURRENCE_YR`] while its margin takes in rock at its opening rate, the rate falling with the margin's influx
    // (a slowing collision's `e^(−t/τ)`; an Andean margin keeps its rate); one draw per region of [`PULSE_REGION_SHIFT`]'s
    // nodes a side (a pulse lifts a region 200–400 km across); a belt with no pulse since its window opened dates from the
    // opening. A node off every belt has no pulse: its time is its landscape's (`solve::erosion_starts`).
    let pulse_years: Option<Vec<f64>> = args.iter().any(|a| a == "--pulse").then(|| {
        let cores = vd_terrain::par::Cores(10);
        let land = vd_terrain::land::initial_land_on(&body, &lattice, &words.land(), cores);
        let belts = vd_terrain::belts::belts(&body, &lattice, &words, &land, words.age_yr);
        let raise =
            vd_terrain::solve::raise_times(&land.plates, words.age_yr, belts.report.t_m_yr > 0);
        let starts = vd_terrain::solve::erosion_starts(&belts, &raise, &land.plate, words.age_yr);
        let mut years: Vec<f64> = starts.iter().map(|&s| (words.age_yr - s) as f64).collect();
        for w in &belts.wedge {
            let (face, i, j) = lattice.split(w.node);
            // SplitMix64 of the region and the world's salt: the region's one exponential draw.
            let mut q = (u64::from(face as u8) << 48
                | u64::from((i >> PULSE_REGION_SHIFT) as u32) << 24
                | u64::from((j >> PULSE_REGION_SHIFT) as u32))
                ^ form_salt
                ^ 0x0050_554C_5345_u64;
            q = q.wrapping_add(0x9E37_79B9_7F4A_7C15);
            q = (q ^ (q >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            q = (q ^ (q >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            q ^= q >> 31;
            let e = -(1.0 - (q >> 11) as f64 / (1u64 << 53) as f64).ln();
            let window = (words.age_yr - w.start_yr) as f64;
            // The time back from the present at which the pulses' expected count reaches the draw.
            let back = match w.tau_yr {
                None => e * PULSE_RECURRENCE_YR,
                Some(tau) => {
                    let tau = tau.to_f64();
                    tau * (1.0 + e * PULSE_RECURRENCE_YR / tau * (window / tau).exp()).ln()
                }
            };
            years[w.node as usize] = back.min(window);
        }
        years
    });
    // ★ B215 step 2 (`--tile-census`): the 128 m tiles of the planet — all, those holding a node over the sea, and those holding
    // a node over the sea or within 200 m under it (the shallow water whose floor shows).
    if args.iter().any(|a| a == "--tile-census") {
        let shift = FineLevel::L1.tile_nodes_shift();
        let mut tiles: BTreeMap<(u8, i32, i32), (bool, bool)> = BTreeMap::new();
        for n in 0..lattice.node_count() as u32 {
            let (face, i, j) = lattice.split(n);
            let z = i32::from(artifact.rows[n as usize].z_m) - i32::from(artifact.sea_m);
            let e = tiles
                .entry((face as u8, i >> shift, j >> shift))
                .or_default();
            e.0 |= z > 0;
            e.1 |= z > -200;
        }
        println!(
            "B215 TILE CENSUS: {} tiles; {} hold land; {} hold land or water under 200 m",
            tiles.len(),
            tiles.values().filter(|t| t.0).count(),
            tiles.values().filter(|t| t.1).count()
        );
        return;
    }
    // ★ B215 step 3 (`--repetition`): over every mountain node (share > 0), the share of its mountain neighbours that drew
    // the same form, and the most copies of one form in a 12 × 12 node square (a ~100 km view) about each 64th node.
    if args.iter().any(|a| a == "--repetition") {
        let count = vd_bins::asset_forms::load_forms(form_dir.as_deref().expect("--form")).len();
        let mountain: Vec<bool> = (0..lattice.node_count() as u32)
            .map(|n| vd_bins::asset_forms::mountain_share(&lattice, &artifact, n) > 0.0)
            .collect();
        let form = |n: u32| vd_bins::asset_forms::draw(n, form_salt, count).form;
        let (mut pairs, mut same) = (0_u64, 0_u64);
        for n in (0..lattice.node_count() as u32).filter(|&n| mountain[n as usize]) {
            for m in lattice.neighbours(n) {
                if m != vd_terrain::macro_lattice::NO_NODE && mountain[m as usize] {
                    pairs += 1;
                    same += u64::from(form(n) == form(m));
                }
            }
        }
        let (mut views, mut most_sum, mut most_max) = (0_u64, 0_u64, 0_u64);
        for n in (0..lattice.node_count() as u32)
            .step_by(64)
            .filter(|&n| mountain[n as usize])
        {
            let (face, i, j) = lattice.split(n);
            let mut copies = vec![0_u64; count];
            for di in -6..6 {
                for dj in -6..6 {
                    let (a, b) = (i + di, j + dj);
                    if a < 0 || b < 0 || a >= lattice.edge as i32 || b >= lattice.edge as i32 {
                        continue;
                    }
                    let m = lattice.index(face, a, b);
                    if mountain[m as usize] {
                        copies[form(m)] += 1;
                    }
                }
            }
            let most = copies.iter().copied().max().unwrap_or(0);
            views += 1;
            most_sum += most;
            most_max = most_max.max(most);
        }
        println!(
            "B215 REPETITION with {count} forms: {} mountain nodes; {:.1} % of mountain neighbour pairs share a form; in a 12 × 12 view the most copies of one form average {:.1}, at most {most_max} ({views} views)",
            mountain.iter().filter(|&&m| m).count(),
            100.0 * same as f64 / pairs.max(1) as f64,
            most_sum as f64 / views.max(1) as f64
        );
        return;
    }
    if let Some(y) = &pulse_years {
        let node = lattice.index(key.face, centre.0, centre.1);
        print!(
            "B216 THE LAST PULSE at node {node}: {:.2} Myr | 3x3:",
            y[node as usize] / 1e6
        );
        for n in lattice.neighbours(node) {
            print!(" {:.2}", y[n as usize] / 1e6);
        }
        println!();
        if args.iter().any(|a| a == "--pulse-only") {
            return;
        }
    }
    let range_of = |node: u32| -> f64 {
        let z = |n: u32| f64::from(artifact.rows[n as usize].z_m);
        let (mut lo, mut hi) = (z(node), z(node));
        for n in lattice.neighbours(node) {
            lo = lo.min(z(n));
            hi = hi.max(z(n));
        }
        hi - lo
    };
    // Each point's `(share, relief m, centred form)`: the mountain share and the asset's relief (its node's 3 × 3 range times
    // the form less its mean) summed over the four windows, and the share-weighted centred form for the uplift mode.
    let form_sums = |d: &vd_terrain::fine::delaunay::Dir| -> (f64, f64, f64, f64) {
        let one = (1u64 << 40) as f64;
        let v = [
            d[0].raw() as f64 / one,
            d[1].raw() as f64 / one,
            d[2].raw() as f64 / one,
        ];
        let face = vd_seed::bend::face_of(v);
        let (t, s) = vd_seed::bend::face_coords(face, v);
        let edge = f64::from(lattice.edge);
        let u = (vd_seed::bend::unbend(t) + 1.0) / 2.0 * edge - 0.5;
        let w = (vd_seed::bend::unbend(s) + 1.0) / 2.0 * edge - 0.5;
        let (iu, iw) = (u.floor(), w.floor());
        let (mut beta, mut relief, mut sum, mut shape) = (0.0, 0.0, 0.0, 0.0);
        for (du, dw) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let (nu, nw) = (iu + du, iw + dw);
            if nu < 0.0 || nw < 0.0 || nu >= edge || nw >= edge {
                continue;
            }
            let (x, y) = (u - nu, w - nw);
            let weight = (std::f64::consts::FRAC_PI_2 * x).cos().powi(2)
                * (std::f64::consts::FRAC_PI_2 * y).cos().powi(2);
            let node = lattice.index(face, nu as i32, nw as i32);
            let range = range_of(node);
            let share = ((range - 300.0) / 600.0).clamp(0.0, 1.0);
            if share <= 0.0 {
                continue;
            }
            // SplitMix64 of the node and the world's salt: the form, its turn, its mirror.
            let mut z = u64::from(node) ^ form_salt;
            let mut next = || {
                z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut q = z;
                q = (q ^ (q >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                q = (q ^ (q >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                q ^ (q >> 31)
            };
            let (h, side, mean) = &forms[(next() % forms.len() as u64) as usize];
            let turn = (next() >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU;
            let (c, sn) = (turn.cos(), turn.sin());
            let (mut p, q) = (c * x - sn * y, sn * x + c * y);
            if next() & 1 == 1 {
                p = -p;
            }
            let (fx, fy) = (
                ((p + 1.0) / 2.0 * (*side - 1) as f64).clamp(0.0, (*side - 1) as f64 - 1e-9),
                ((q + 1.0) / 2.0 * (*side - 1) as f64).clamp(0.0, (*side - 1) as f64 - 1e-9),
            );
            let (x0, y0) = (fx as usize, fy as usize);
            let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
            let at = |a: usize, b: usize| f64::from(h[b * side + a]);
            let height = (at(x0, y0) * (1.0 - ax) + at(x0 + 1, y0) * ax) * (1.0 - ay)
                + (at(x0, y0 + 1) * (1.0 - ax) + at(x0 + 1, y0 + 1) * ax) * ay;
            sum += weight * share * (height - mean);
            beta += weight * share;
            relief += weight * range * (height - mean);
            shape += weight * (height - mean);
        }
        (beta, relief, sum, shape)
    };
    let form_ln = |d: &vd_terrain::fine::delaunay::Dir| -> f64 { gamma * form_sums(d).2 };
    // ★ OPTION 1 (`--years Y [--step-years S]`): the asset as the start of a transient erosion of `Y` years.
    let years: Option<f64> = args
        .iter()
        .position(|a| a == "--years")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().expect("years"));
    let step_years: f64 = args
        .iter()
        .position(|a| a == "--step-years")
        .and_then(|i| args.get(i + 1))
        .map_or(10_000.0, |v| v.parse().expect("years"));
    // The transient reads the game's own placement (`vd_bins::asset_forms::at`; `--irregular` the massifs on irregular
    // centres, B215 step 3).
    let try_forms = vd_bins::asset_forms::TryForms {
        forms: form_dir
            .as_deref()
            .map(vd_bins::asset_forms::load_forms)
            .unwrap_or_default(),
        years: years.unwrap_or(0.0),
        step_years,
        irregular: args.iter().any(|a| a == "--irregular"),
    };
    let shares = if try_forms.forms.is_empty() {
        Vec::new()
    } else {
        vd_bins::asset_forms::shares(&lattice, &artifact)
    };
    let transient_at = |d: &vd_terrain::fine::delaunay::Dir| -> (f64, f64, f64) {
        let (share, shape, own) = vd_bins::asset_forms::at(
            &try_forms,
            &lattice,
            &shares,
            form_salt,
            pulse_years.as_deref(),
            d,
        );
        (share, shape, own.unwrap_or(try_forms.years))
    };
    let step_growth: f64 = args
        .iter()
        .position(|a| a == "--step-growth")
        .and_then(|i| args.get(i + 1))
        .map_or(vd_terrain::fine::l1::TRANSIENT_STEP_GROWTH, |v| {
            v.parse().expect("a growth")
        });
    let rebuild_every: usize = args
        .iter()
        .position(|a| a == "--rebuild-every")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a count"));
    let transient_form = vd_terrain::fine::l1::TransientForm {
        at: &transient_at,
        step_years,
        step_growth,
        rebuild_every,
    };
    let uplift_form = vd_terrain::fine::l1::UpliftForm {
        ln_factor: &form_ln,
    };
    match (forms.is_empty(), years) {
        (false, Some(y)) => println!(
            "B214's TRY, OPTION 1: {} forms as the start of a transient erosion of {y} years in steps of {step_years}",
            forms.len()
        ),
        (false, None) => println!(
            "B214's TRY: {} forms as the 128 m solve's uplift form, γ {gamma}",
            forms.len()
        ),
        _ => {}
    }
    let raws: BTreeMap<TileKey, Field> = std::thread::scope(|sc| {
        let handles: Vec<_> = all
            .iter()
            .map(|&k| {
                let (body, lattice, artifact, glacial_nodes, uplift_form, forms, transient_form) = (
                    &body,
                    &lattice,
                    &artifact,
                    &glacial_nodes,
                    &uplift_form,
                    &forms,
                    &transient_form,
                );
                sc.spawn(move || {
                    let tile = if glacial {
                        vd_terrain::fine::l1::solve_l1_glacial(
                            body,
                            lattice,
                            artifact,
                            k,
                            OutletRule::Today,
                            glacial_nodes,
                        )
                    } else if !forms.is_empty() && years.is_some() {
                        vd_terrain::fine::l1::solve_l1_transient(
                            body,
                            lattice,
                            artifact,
                            k,
                            OutletRule::Today,
                            transient_form,
                        )
                    } else if !forms.is_empty() {
                        vd_terrain::fine::l1::solve_l1_form(
                            body,
                            lattice,
                            artifact,
                            k,
                            OutletRule::Today,
                            uplift_form,
                        )
                    } else {
                        solve_l1(body, lattice, artifact, k)
                    };
                    tile.map(|t| (k, raw_field(k, geom, t.side, t.quarters)))
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().expect("a solve"))
            .collect()
    });
    let mut book = FineBook::new(FineLevel::L1, &body, &lattice, artifact.sea_m).expect("a book");
    for &k in &ring {
        let keys = block_keys(k, geom);
        let block: [Option<(TileKey, &Field)>; 9] =
            std::array::from_fn(|i| keys[i].and_then(|kk| raws.get(&kk).map(|f| (kk, f))));
        let levels = finish(block, geom).expect("a tile finishes");
        assert!(book.insert(k, levels), "the finished tile is held");
    }
    println!(
        "{} raw and {} finished 128 m tiles in {:.1} s",
        raws.len(),
        book.len(),
        started.elapsed().as_secs_f64()
    );
    // The 2 × 2 16 m tiles about the centre, under the standing-water rule (the water map and the channels).
    let nodes: Vec<(i32, i32)> = [(-1, -1), (0, -1), (-1, 0), (0, 0)]
        .iter()
        .map(|(dx, dy)| (centre.0 + dx, centre.1 + dy))
        .collect();
    let shift4 = cells_per_node_shift(&body, &lattice, L2_RUNG).expect("nests");
    let node4 = 1usize << shift4;
    let cell_m = f64::from(vd_seed::ladder::cell_m(L2_RUNG));
    if args.iter().any(|a| a == "--beds") {
        let node = lattice.index(key.face, centre.0, centre.1);
        let province =
            vd_terrain::strata::Province::from_code(artifact.rows[node as usize].province)
                .unwrap_or(vd_terrain::strata::Province::FlatShelf);
        let law = BedLaw::new(&body, artifact.sea_m);
        println!(
            "THE BEDS (B194) in the {province:?} province ({:?}), every 16 m point as its own bed's rock:",
            province.rocks()
        );
        let w = 2 * node4;
        let solve = |beds: Option<&BedLaw>| -> Vec<f32> {
            let tiles: Vec<Option<L2Tile>> = std::thread::scope(|sc| {
                let handles: Vec<_> = nodes
                    .iter()
                    .map(|&nd| {
                        let (body, lattice, artifact, book) = (&body, &lattice, &artifact, &book);
                        sc.spawn(move || {
                            solve_l2_beds(
                                body,
                                lattice,
                                artifact,
                                book,
                                TileKey {
                                    face: key.face,
                                    tx: nd.0,
                                    ty: nd.1,
                                },
                                OutletRule::StandingWater,
                                beds,
                            )
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a solve"))
                    .collect()
            });
            let mut z = vec![f32::NAN; w * w];
            for (t, (dx, dy)) in tiles.iter().zip([(0, 0), (1, 0), (0, 1), (1, 1)]) {
                let Some(t) = t else { continue };
                let off = (t.side - node4) / 2;
                for y in 0..node4 {
                    for x in 0..node4 {
                        let q = t.quarters[(y + off) * t.side + x + off];
                        if q != i32::MIN {
                            z[(dy * node4 + y) * w + dx * node4 + x] = q as f32 / 4.0;
                        }
                    }
                }
            }
            z
        };
        if args.iter().any(|a| a == "--mountains") {
            // A 3 × 3 node square (25 km) about the stand, today's and the game's.
            let side = 3usize;
            let square: Vec<(i32, i32)> = (0..side * side)
                .map(|k| {
                    (
                        centre.0 - 1 + (k % side) as i32,
                        centre.1 - 1 + (k / side) as i32,
                    )
                })
                .collect();
            let solve_square = |beds: Option<&BedLaw>| -> Vec<f32> {
                let tiles: Vec<Option<L2Tile>> = std::thread::scope(|sc| {
                    let handles: Vec<_> = square
                        .iter()
                        .map(|&nd| {
                            let (body, lattice, artifact, book) =
                                (&body, &lattice, &artifact, &book);
                            sc.spawn(move || {
                                solve_l2_beds(
                                    body,
                                    lattice,
                                    artifact,
                                    book,
                                    TileKey {
                                        face: key.face,
                                        tx: nd.0,
                                        ty: nd.1,
                                    },
                                    OutletRule::StandingWater,
                                    beds,
                                )
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("a solve"))
                        .collect()
                });
                let ws = side * node4;
                let mut z = vec![f32::NAN; ws * ws];
                // The steady form's passes by tile (the bound is 180: a tile there never settled).
                let passes: Vec<usize> = tiles
                    .iter()
                    .map(|t| t.as_ref().map_or(0, |t| t.passes))
                    .collect();
                println!("  the square's tiles settled in {passes:?} passes");
                for (k, t) in tiles.iter().enumerate() {
                    let Some(t) = t else { continue };
                    let (dx, dy) = (k % side, k / side);
                    let off = (t.side - node4) / 2;
                    for y in 0..node4 {
                        for x in 0..node4 {
                            let q = t.quarters[(y + off) * t.side + x + off];
                            if q != i32::MIN {
                                z[(dy * node4 + y) * ws + dx * node4 + x] = q as f32 / 4.0;
                            }
                        }
                    }
                }
                z
            };
            // The square's rasters kept beside the pictures (raw f32), so a new framing reads them instead of solving again.
            let cached = |name: &str, beds: Option<&BedLaw>| -> Vec<f32> {
                let path = format!("{out}/square_{name}.f32");
                let n = side * node4 * side * node4;
                if let Ok(bytes) = std::fs::read(&path)
                    && bytes.len() == 4 * n
                {
                    return bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                }
                let z = solve_square(beds);
                let bytes: Vec<u8> = z.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(&path, bytes).expect("the raster saves");
                z
            };
            if let Some(dir) = args
                .iter()
                .position(|a| a == "--compare")
                .and_then(|i| args.get(i + 1))
            {
                // ★ B208: the game's 16 m ground on the plain 128 m tiles (another run's raster) over the same on the
                // glacial epoch's 128 m tiles (this run's).
                let bytes = std::fs::read(format!("{dir}/square_game.f32"))
                    .expect("the other run's raster");
                let plain: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let epoch = cached("game", Some(&law));
                mountain_views(
                    out,
                    side * node4,
                    cell_m,
                    &[
                        ("no glaciers", &plain),
                        ("the glacial epoch at 128 m", &epoch),
                    ],
                );
                return;
            }
            // ★ B207 item 1: every point at most at its rock family's critical slope for its hillslope's relief.
            let mut rocks_law = BedLaw::new(&body, artifact.sea_m);
            rocks_law.rock_by_kind = true;
            let rocks = cached("rocks", Some(&rocks_law));
            if let Some(first) = args
                .iter()
                .position(|a| a == "--pose")
                .and_then(|i| args.get(i + 1))
                .map(|v| v.parse::<usize>().expect("an account"))
            {
                // ★ THE WINDOW'S STANDS at the crags (the textured look): the spawn poses of an eye 2 m and 120 m over the
                // ground downhill of the crags' kilometre, looking at it, in the planet's frame.
                let w = side * node4;
                let (_, (tx, ty), (ex, ey)) = crag_eyes(&rocks, w, cell_m);
                let n4 = f64::from(body.ladder().cells_per_edge(L2_RUNG));
                let (i0, j0) = ((centre.0 - 1) << shift4, (centre.1 - 1) << shift4);
                let dir_at = |x: f64, y: f64| -> vd_core::glam::DVec3 {
                    let a = (f64::from(i0) + x.floor() + 0.5) / n4 * 2.0 - 1.0;
                    let b = (f64::from(j0) + y.floor() + 0.5) / n4 * 2.0 - 1.0;
                    let d = vd_seed::bend::direction(key.face, a, b);
                    vd_core::glam::DVec3::new(d[0], d[1], d[2])
                };
                let z_at = |x: f64, y: f64| -> f64 {
                    f64::from(rocks[(y as usize).min(w - 1) * w + (x as usize).min(w - 1)])
                };
                let ground = body.radius_m() + f64::from(artifact.sea_m);
                let target = dir_at(tx, ty) * (ground + z_at(tx, ty));
                let sun = args
                    .iter()
                    .position(|a| a == "--sun")
                    .and_then(|i| args.get(i + 1))
                    .map(|v| {
                        let n: Vec<f64> =
                            v.split(',').map(|x| x.parse().expect("a number")).collect();
                        vd_core::glam::DVec3::new(n[0], n[1], n[2]).normalize()
                    });
                // An eye downhill of a sea cliff falls under the sea's level: it stands over the water's surface instead.
                let foot = z_at(ex, ey).max(0.0);
                for (k, eye_m) in [2.0f64, 120.0].iter().enumerate() {
                    let g = dir_at(ex, ey);
                    let position = g * (ground + foot + eye_m);
                    let forward = (target - position).normalize();
                    let right = forward.cross(g).normalize();
                    let up = right.cross(forward);
                    let orient = vd_core::glam::DQuat::from_mat3(&vd_core::glam::DMat3::from_cols(
                        right, up, -forward,
                    ))
                    .normalize();
                    let star = sun.map_or(String::new(), |s| {
                        let elev = s.dot(g).asin().to_degrees();
                        let flat = |v: vd_core::glam::DVec3| (v - g * v.dot(g)).normalize();
                        let side = flat(s).dot(flat(forward)).acos().to_degrees();
                        format!(", the star {elev:.1}° up, {side:.0}° off the view")
                    });
                    println!(
                        "POSE {}=Planet({}):{},{},{}@{},{},{},{} # the eye {eye_m} m over {:.0} m, the crags {:.0} m away at {:.0} m{star}",
                        first + k,
                        vd_terrain::home::HOME_PLANET_SEED,
                        position.x,
                        position.y,
                        position.z,
                        orient.x,
                        orient.y,
                        orient.z,
                        orient.w,
                        z_at(ex, ey),
                        (target - position).length(),
                        z_at(tx, ty),
                    );
                }
                return;
            }
            // ★ B214's TRY (`--compare-rocks DIR`): today's rock-law ground (another run's raster) beside this run's.
            if let Some(dir) = args
                .iter()
                .position(|a| a == "--compare-rocks")
                .and_then(|i| args.get(i + 1))
            {
                let bytes = std::fs::read(format!("{dir}/square_rocks.f32"))
                    .expect("the other run's raster");
                let other: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                let rows = [
                    ("today", &other[..]),
                    ("the owner's mountain as the uplift form", &rocks[..]),
                ];
                mountain_views(out, side * node4, cell_m, &rows);
                crag_views(out, side * node4, cell_m, &rows);
                return;
            }
            let today = cached("today", None);
            mountain_views(
                out,
                side * node4,
                cell_m,
                &[("today", &today), ("the rock law (B211)", &rocks)],
            );
            crag_views(
                out,
                side * node4,
                cell_m,
                &[("today", &today), ("the rock law (B211)", &rocks)],
            );
            return;
        }
        // Today: generator 28's 16 m form (each point its node's province); the game's: each point its bed, the hard beds at
        // their own hold (B206).
        let today = solve(None);
        let kept = solve(Some(&law));
        for (k, (name, z)) in [
            ("today", &today),
            ("B206, the hard beds' escarpments", &kept),
        ]
        .iter()
        .enumerate()
        {
            let (lo, hi) = z
                .iter()
                .filter(|v| v.is_finite())
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            println!("  {name} (relief {:.0} m):", hi - lo);
            steep_census(z, w, cell_m);
            render_view(
                z,
                w,
                cell_m,
                (w as f64 * 0.15, w as f64 * 0.15),
                300.0,
                45.0,
                12.0,
                &format!("{out}/beds{k}_high.png"),
            );
            render_view(
                z,
                w,
                cell_m,
                (w as f64 * 0.3, w as f64 * 0.3),
                40.0,
                45.0,
                4.0,
                &format!("{out}/beds{k}_low.png"),
            );
        }
        return;
    }
    let started = std::time::Instant::now();
    let solved: Vec<Option<L2Tile>> = std::thread::scope(|sc| {
        let handles: Vec<_> = nodes
            .iter()
            .map(|&nd| {
                let (body, lattice, artifact, book) = (&body, &lattice, &artifact, &book);
                sc.spawn(move || {
                    solve_l2_with(
                        body,
                        lattice,
                        artifact,
                        book,
                        TileKey {
                            face: key.face,
                            tx: nd.0,
                            ty: nd.1,
                        },
                        OutletRule::StandingWater,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a solve"))
            .collect()
    });
    println!(
        "the four 16 m tiles in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    // ★ B220 STEP THREE (`--bed-kinds`): each 16 m cell's rock as the bed at its own height, beside today's province
    // expectation — the census and the maps, then return.
    if args.iter().any(|a| a == "--bed-kinds") {
        let ctx = Context {
            lattice: &lattice,
            rows: &artifact,
            sea_m: artifact.sea_m,
            words: SubstanceWords::of(&words),
        };
        let tiles: Vec<(Option<&L2Tile>, u32)> = solved
            .iter()
            .zip(&nodes)
            .map(|(t, nd)| (t.as_ref(), lattice.index(key.face, nd.0, nd.1)))
            .collect();
        // ★ B222 (`--base=FILE`, a `substance_bench cover-solve` base): each cell's rock by the outcrop rule as well.
        let base = args.iter().find_map(|a| a.strip_prefix("--base="));
        bed_kinds(out, &body, &artifact, &ctx, &tiles, node4, cell_m, base);
        return;
    }
    // The node laws (L1a's), each node's context.
    let ctx = Context {
        lattice: &lattice,
        rows: &artifact,
        sea_m: artifact.sea_m,
        words: SubstanceWords::of(&words),
    };
    let w = 2 * node4;
    let mut classes = vec![Class::Hole; w * w];
    let mut heights = vec![f64::NAN; w * w];
    let mut rank = vec![f64::NAN; w * w];
    // ★ B220 step two (`--wet SEASONS.txt`, the wet map's `_seasons.txt`): each node's bucket on its own TOPMODEL curve, and
    // its cells saturated in its wettest and driest seasons (0 dry, 1 only in the wettest, 2 in both).
    let wet_seasons = wet_seasons(&args);
    let mut wet_cells = vec![0u8; w * w];
    for (t, ((dx, dy), nd)) in solved
        .iter()
        .zip([(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().zip(&nodes))
    {
        let Some(t) = t else {
            println!("node {nd:?}: the 16 m tile did not solve");
            continue;
        };
        let cells = point_laws(t, cell_m);
        let off = (t.side - node4) / 2;
        // λ's rank within the node square (its flats wettest).
        let mut order: Vec<(f64, usize)> = Vec::new();
        for y in 0..node4 {
            for x in 0..node4 {
                let i = (y + off) * t.side + x + off;
                if let Some(l) = cells.lambda[i] {
                    order.push((l, y * node4 + x));
                }
            }
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = order.len().max(1) as f64;
        let mut node_rank = vec![f64::NAN; node4 * node4];
        for (k, (_, i)) in order.iter().enumerate() {
            node_rank[*i] = k as f64 / n;
        }
        let mut count = [0usize; 5];
        for y in 0..node4 {
            for x in 0..node4 {
                let i = (y + off) * t.side + x + off;
                let o = (dy * node4 + y) * w + dx * node4 + x;
                classes[o] = cells.class[i];
                heights[o] = cells.h[i];
                rank[o] = node_rank[y * node4 + x];
                count[cells.class[i] as usize] += 1;
            }
        }
        let total = (node4 * node4) as f64;
        // The narrower rivers' share of a cell's width, by its 255ths: how many cells a river fills.
        let mut shares = [0usize; 5];
        for y in 0..node4 {
            for x in 0..node4 {
                let s = t.river_share[(y + off) * t.side + x + off];
                let b = match s {
                    0 => 0,
                    1..=31 => 1,
                    32..=127 => 2,
                    128..=254 => 3,
                    _ => 4,
                };
                shares[b] += 1;
            }
        }
        println!(
            "  river share of the cell: none {:.1} %, under 1/8 {:.1} %, 1/8–1/2 {:.1} %, 1/2–1 {:.1} %, whole {:.2} %",
            100.0 * shares[0] as f64 / total,
            100.0 * shares[1] as f64 / total,
            100.0 * shares[2] as f64 / total,
            100.0 * shares[3] as f64 / total,
            100.0 * shares[4] as f64 / total
        );
        let node = lattice.index(key.face, nd.0, nd.1);
        let laws = match vd_terrain::substance::node(&ctx, node, None) {
            Some(Ground::Land(l)) => format!(
                "rise {:?}, U {:.3} mm/yr, soil {} m, province {:?}",
                l.rise,
                l.u_m_yr.to_f64() * 1e3,
                l.soil_m
                    .map_or("—".to_owned(), |s| format!("{:.2}", s.to_f64())),
                l.province
            ),
            Some(Ground::Water) => "standing water".to_owned(),
            None => "no row".to_owned(),
        };
        println!(
            "node {nd:?}: water {:.1} %, channel {:.1} %, threshold {:.1} %, the node's laws {:.1} %, holes {:.1} % — {laws}",
            100.0 * count[Class::Water as usize] as f64 / total,
            100.0 * count[Class::Channel as usize] as f64 / total,
            100.0 * count[Class::Threshold as usize] as f64 / total,
            100.0 * count[Class::Node as usize] as f64 / total,
            100.0 * count[Class::Hole as usize] as f64 / total,
        );
        if let (Some(ws), Some(Ground::Land(l))) =
            (&wet_seasons, vd_terrain::substance::node(&ctx, node, None))
        {
            let land: Vec<(usize, f64, f64, f64)> = (0..node4 * node4)
                .filter_map(|k| {
                    let i = (k / node4 + off) * t.side + k % node4 + off;
                    (cells.class[i] != Class::Water && cells.class[i] != Class::Hole).then(|| {
                        (
                            k,
                            cells.lambda[i].unwrap_or(f64::INFINITY),
                            cells.area_m[i],
                            cells.slope[i],
                        )
                    })
                })
                .collect();
            let year_days = SubstanceWords::of(&words).year_s as f64 / 86_400.0;
            let wet = node_wetness(ws, &lattice, &artifact, node, l.soil_m, &land, year_days);
            for (k, v) in wet {
                wet_cells[(dy * node4 + k / node4) * w + dx * node4 + k % node4] = v;
            }
        }
    }
    if wet_seasons.is_some() {
        write_wet_map(out, w, &classes, &heights, &wet_cells, cell_m);
    }
    // ★ THE WATERLINE (the shore's pictures, `--waterline`): the dry cell nearest the block's middle with standing water on
    // a side (the solve's water, or ground under the sea's level: today's rule draws no water map), its direction, its height
    // over the sea and its water's direction — a walker's stand on the shore.
    if args.iter().any(|a| a == "--waterline") {
        let n4 = f64::from(body.ladder().cells_per_edge(L2_RUNG));
        let (i0, j0) = ((centre.0 - 1) << shift4, (centre.1 - 1) << shift4);
        let dir_at = |x: usize, y: usize| -> [f64; 3] {
            let a = (f64::from(i0) + x as f64 + 0.5) / n4 * 2.0 - 1.0;
            let b = (f64::from(j0) + y as f64 + 0.5) / n4 * 2.0 - 1.0;
            vd_seed::bend::direction(key.face, a, b)
        };
        let mid = w as f64 / 2.0;
        let best = (0..w * w)
            .filter(|&i| !matches!(classes[i], Class::Water | Class::Hole) && heights[i] >= 0.0)
            .filter_map(|i| {
                let (x, y) = (i % w, i / w);
                let water = [
                    (x > 0).then(|| i - 1),
                    (x + 1 < w).then_some(i + 1),
                    (y > 0).then(|| i - w),
                    (y + 1 < w).then_some(i + w),
                ]
                .into_iter()
                .flatten()
                .find(|&j| matches!(classes[j], Class::Water) || heights[j] < 0.0)?;
                let d = (x as f64 + 0.5 - mid).hypot(y as f64 + 0.5 - mid);
                Some((d, i, water))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            Some((_, i, j)) => {
                let (d, e) = (dir_at(i % w, i / w), dir_at(j % w, j / w));
                println!(
                    "WATERLINE cell {},{} {:.2} m over the sea, dir {:.12},{:.12},{:.12}, water {:.12},{:.12},{:.12}",
                    i % w,
                    i / w,
                    heights[i],
                    d[0],
                    d[1],
                    d[2],
                    e[0],
                    e[1],
                    e[2]
                );
            }
            None => println!("WATERLINE none in the block"),
        }
    }
    write_maps(out, w, &classes, &heights, &rank, cell_m);
    println!("maps written under {out}");
}

/// ★ B220 step two: the wet map's seasons file — each climate cell's seasons' shares of its year's rain and PET, and its
/// seasons' air anomalies.
struct WetSeasons {
    seasons: usize,
    rain: Vec<Vec<f64>>,
    pet: Vec<Vec<f64>>,
    anomaly: Vec<Vec<f64>>,
}

/// The `--wet SEASONS.txt` argument's file, read.
fn wet_seasons(args: &[String]) -> Option<WetSeasons> {
    let path = args
        .iter()
        .position(|a| a == "--wet")
        .and_then(|i| args.get(i + 1))?;
    let text = std::fs::read_to_string(path).expect("the seasons file");
    let mut lines = text.lines();
    let head: Vec<usize> = lines
        .next()
        .expect("a header")
        .split_whitespace()
        .map(|v| v.parse().expect("a count"))
        .collect();
    let seasons = head[0];
    let (mut rain, mut pet, mut anomaly) = (Vec::new(), Vec::new(), Vec::new());
    for line in lines {
        let v: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().expect("a number"))
            .collect();
        rain.push(v[..seasons].to_vec());
        pet.push(v[seasons..2 * seasons].to_vec());
        anomaly.push(v[2 * seasons..3 * seasons].to_vec());
    }
    assert_eq!(rain.len(), head[1], "the cells");
    Some(WetSeasons {
        seasons,
        rain,
        pet,
        anomaly,
    })
}

/// ★ ONE NODE'S WET CELLS (B220 step two): its plain bucket (`substance::bucket_flows` with no runoff until full: its row's
/// year spread by its cell's seasons, its soil's capacity, its frozen seasons) gives each season's recharge; each land cell
/// `(index, λ, a, tan β)` is saturated in a season where its steady-state wetness (`substance::soil_wetness`) reaches one
/// — a flat's slope read as half the heights' quarter-metre step over a cell (`1/128`: the slope the 16 m heights cannot
/// resolve). Each cell's class: 2 saturated in half the seasons or more, 1 in fewer, 0 never. The census beside the
/// TOPMODEL curve's shares (the rank rule's).
fn node_wetness(
    ws: &WetSeasons,
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    artifact: &vd_terrain::artifact::Artifact,
    node: u32,
    soil_m: Option<vd_terrain::gf::Gf>,
    land: &[(usize, f64, f64, f64)],
    year_days: f64,
) -> Vec<(usize, u8)> {
    use vd_terrain::gf::Gf;
    use vd_terrain::substance::{
        BUCKET_WATER_PER_M, SaturationCurve, bucket_flows, bucket_year, soil_wetness,
    };
    let row = artifact.rows[node as usize];
    let dv = lattice.direction(node);
    let v = [dv[0].raw() as f64, dv[1].raw() as f64, dv[2].raw() as f64];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let d = v.map(|x| Gf::from_f64(x / len));
    let grid = vd_terrain::seasons::grid::ClimateGrid::new(
        Gf::ONE,
        vd_terrain::seasons::chain::CLIMATE_ROWS,
    );
    let n = ws.seasons;
    let (mut rs, mut ps, mut an) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for (c, wt) in grid.reading(d) {
        for s in 0..n {
            rs[s] += wt.to_f64() * ws.rain[c][s];
            ps[s] += wt.to_f64() * ws.pet[c][s];
            an[s] += wt.to_f64() * ws.anomaly[c][s];
        }
    }
    let p = vd_terrain::substance::rain_mm_yr(row).to_f64();
    let pet = vd_terrain::substance::pet_ratio(row).map_or(0.0, |r| r.to_f64() * p);
    let t = vd_terrain::substance::temperature_k(row).to_f64();
    let cap = soil_m.map_or(0.0, |m| m.to_f64() * BUCKET_WATER_PER_M * 1000.0);
    let rain: Vec<Gf> = rs.iter().map(|r| Gf::from_f64(r * p)).collect();
    let evap: Vec<Gf> = ps.iter().map(|r| Gf::from_f64(r * pet)).collect();
    let frozen: Vec<bool> = an.iter().map(|a| t + a <= 273.15).collect();
    let finite: Vec<f64> = land.iter().map(|c| c.1).filter(|l| l.is_finite()).collect();
    let flats = land.len() - finite.len();
    let Some(top) = finite.iter().copied().reduce(f64::max) else {
        return Vec::new();
    };
    let lambdas: Vec<Option<Gf>> = land
        .iter()
        .map(|c| c.1.is_finite().then(|| Gf::from_f64(c.1)))
        .collect();
    let curve = SaturationCurve::topmodel(&lambdas, Gf::from_f64(top)).expect("cells");
    let rank_share: Vec<f64> = bucket_year(&rain, &evap, &frozen, Gf::from_f64(cap), &curve)
        .iter()
        .map(|th| curve.share(*th).to_f64())
        .collect();
    // The plain bucket's recharge, metres a day, each season.
    let season_days = year_days / n as f64;
    let flows = bucket_flows(
        &rain,
        &evap,
        &frozen,
        Gf::from_f64(cap),
        &SaturationCurve::Arno(Gf::ZERO),
    );
    let recharge: Vec<f64> = flows
        .iter()
        .map(|f| (f.1.to_f64() / 1000.0 / season_days).max(0.0))
        .collect();
    let z = soil_m.map_or(0.0, |m| m.to_f64());
    let mut saturated = vec![0usize; n];
    let out: Vec<(usize, u8)> = land
        .iter()
        .map(|&(k, _, a, tan)| {
            let tan = if tan > 0.0 { tan } else { 1.0 / 128.0 };
            let wet = recharge
                .iter()
                .enumerate()
                .filter(|(s, r)| {
                    let on = soil_wetness(
                        Gf::from_f64(a),
                        Gf::from_f64(tan),
                        Gf::from_f64(**r),
                        Gf::from_f64(z),
                    )
                    .is_some_and(|w| w >= Gf::ONE);
                    if on {
                        saturated[*s] += 1;
                    }
                    on
                })
                .count();
            (
                k,
                if 2 * wet >= n {
                    2
                } else if wet > 0 {
                    1
                } else {
                    0
                },
            )
        })
        .collect();
    let m = land.len() as f64;
    println!(
        "  WET node {node}: rain {p:.0} mm, PET {pet:.0} mm, soil {z:.2} m (bucket {cap:.0} mm), frozen seasons {}, flats {flats}",
        frozen.iter().filter(|f| **f).count()
    );
    println!(
        "  WET recharge mm/day   : {}",
        recharge
            .iter()
            .map(|r| format!("{:.2}", r * 1000.0))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  WET saturated (steady): {}",
        saturated
            .iter()
            .map(|c| format!("{:.3}", *c as f64 / m))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "  WET TOPMODEL rank rule: {}",
        rank_share
            .iter()
            .map(|x| format!("{x:.3}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    out
}

/// The wet cells over a hillshade: saturated in every season dark mud, only in the wettest season olive, the water blue,
/// the narrower rivers cyan, the rest the dry ground.
fn write_wet_map(out: &str, w: usize, classes: &[Class], h: &[f64], wet: &[u8], cell_m: f64) {
    let mut img = Vec::with_capacity(w * w * 3);
    for i in 0..w * w {
        let (x, y) = (i % w, i / w);
        let shade = if x == 0 || y == 0 || h[i].is_nan() || h[i - 1].is_nan() || h[i - w].is_nan() {
            1.0
        } else {
            let (gx, gy) = ((h[i] - h[i - 1]) / cell_m, (h[i] - h[i - w]) / cell_m);
            let len = (gx * gx + gy * gy + 1.0).sqrt();
            ((0.5 * gx + 0.5 * gy + std::f64::consts::FRAC_1_SQRT_2) / len).clamp(0.0, 1.0)
        };
        let base: [f64; 3] = match (classes[i], wet[i]) {
            (Class::Water, _) => [40.0, 80.0, 160.0],
            (Class::Hole, _) => [255.0, 0.0, 255.0],
            (_, 2) => [70.0, 50.0, 30.0],
            (_, 1) => [120.0, 130.0, 60.0],
            (Class::Channel, _) => [90.0, 170.0, 190.0],
            _ => [200.0, 180.0, 150.0],
        };
        let s = 0.35 + 0.65 * shade;
        img.extend(base.map(|c| (c * s).clamp(0.0, 255.0) as u8));
    }
    let mut f = std::fs::File::create(format!("{out}/surface_wet.ppm")).expect("a map file");
    write!(f, "P6\n{w} {w}\n255\n").expect("the header");
    f.write_all(&img).expect("the map");
}

/// One tile's cells: its heights, each cell's class and topographic index.
struct Cells {
    h: Vec<f64>,
    class: Vec<Class>,
    lambda: Vec<Option<f64>>,
    /// Each cell's upslope area per metre of its width, m, and its steepest descent's slope (B220 step two).
    area_m: Vec<f64>,
    slope: Vec<f64>,
}

/// THE POINT LAWS on one solved 16 m tile's raster: the steepest descent (the threshold link and the drainage), the
/// standing water, the carved channels, the topographic index.
fn point_laws(t: &L2Tile, cell_m: f64) -> Cells {
    let side = t.side;
    let h: Vec<f64> = t
        .quarters
        .iter()
        .map(|&q| {
            if q == i32::MIN {
                f64::NAN
            } else {
                f64::from(q) / 4.0
            }
        })
        .collect();
    let at = |x: isize, y: isize| -> Option<usize> {
        (x >= 0 && y >= 0 && (x as usize) < side && (y as usize) < side)
            .then(|| y as usize * side + x as usize)
    };
    // Each cell's steepest descent: its receiver and the link's slope.
    let mut recv = vec![usize::MAX; side * side];
    let mut steep = vec![0.0f64; side * side];
    for y in 0..side {
        for x in 0..side {
            let i = y * side + x;
            if h[i].is_nan() {
                continue;
            }
            for (dx, dy) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let Some(j) = at(x as isize + dx, y as isize + dy) else {
                    continue;
                };
                if h[j].is_nan() {
                    continue;
                }
                let d = cell_m * ((dx * dx + dy * dy) as f64).sqrt();
                let s = (h[i] - h[j]) / d;
                if s > steep[i] {
                    steep[i] = s;
                    recv[i] = j;
                }
            }
        }
    }
    // The drainage: each cell's area passed down its steepest descent, highest first.
    let mut order: Vec<usize> = (0..side * side).filter(|&i| !h[i].is_nan()).collect();
    order.sort_by(|&a, &b| h[b].total_cmp(&h[a]));
    let mut area = vec![cell_m * cell_m; side * side];
    for &i in &order {
        if recv[i] != usize::MAX {
            area[recv[i]] += area[i];
        }
    }
    let mut class = vec![Class::Hole; side * side];
    let mut lambda = vec![None; side * side];
    for i in 0..side * side {
        if h[i].is_nan() {
            continue;
        }
        let wet = t
            .water
            .get(i)
            .is_some_and(|&wl| wl != DRY && f64::from(wl) / 4.0 > h[i]);
        class[i] = if wet {
            Class::Water
        } else if t.river_share.get(i).is_some_and(|&s| s > 0) {
            Class::Channel
        } else if steep[i] >= TAN_THRESHOLD - AT_BOUND {
            Class::Threshold
        } else {
            Class::Node
        };
        // λ = ln(a / tan β), `a` the area over the cell's width; a flat is the wettest (its λ unbounded).
        lambda[i] = Some(if steep[i] > 0.0 {
            (area[i] / cell_m / steep[i]).ln()
        } else {
            f64::INFINITY
        });
    }
    let area_m = area.iter().map(|a| a / cell_m).collect();
    Cells {
        h,
        class,
        lambda,
        area_m,
        slope: steep,
    }
}

/// The maps: the classes over a hillshade (water blue, channels cyan, the threshold grey, the node's laws brown) and
/// the wetness rank (dry black to wet white).
fn write_maps(out: &str, w: usize, classes: &[Class], h: &[f64], rank: &[f64], cell_m: f64) {
    let shade = |i: usize| -> f64 {
        let (x, y) = (i % w, i / w);
        if x == 0 || y == 0 || h[i].is_nan() || h[i - 1].is_nan() || h[i - w].is_nan() {
            return 1.0;
        }
        // The light from the north-west, 35° up.
        let (gx, gy) = ((h[i] - h[i - 1]) / cell_m, (h[i] - h[i - w]) / cell_m);
        let n = [-gx, -gy, 1.0];
        let l = [-0.5, -0.5, std::f64::consts::FRAC_1_SQRT_2];
        let len = (n[0] * n[0] + n[1] * n[1] + 1.0).sqrt();
        ((n[0] * l[0] + n[1] * l[1] + n[2] * l[2]) / len).clamp(0.0, 1.0)
    };
    let mut a = Vec::with_capacity(w * w * 3);
    let mut b = Vec::with_capacity(w * w * 3);
    for i in 0..w * w {
        let base: [f64; 3] = match classes[i] {
            Class::Water => [40.0, 80.0, 160.0],
            Class::Channel => [60.0, 190.0, 210.0],
            Class::Threshold => [150.0, 150.0, 150.0],
            Class::Node => [150.0, 110.0, 70.0],
            Class::Hole => [255.0, 0.0, 255.0],
        };
        let s = 0.35 + 0.65 * shade(i);
        a.extend(base.map(|c| (c * s).clamp(0.0, 255.0) as u8));
        let r = if rank[i].is_nan() {
            0
        } else {
            (rank[i] * 255.0) as u8
        };
        b.extend([r, r, r]);
    }
    for (name, bytes) in [("surface_classes.ppm", a), ("surface_wetness.ppm", b)] {
        let mut f = std::fs::File::create(format!("{out}/{name}")).expect("a map file");
        write!(f, "P6\n{w} {w}\n255\n").expect("the header");
        f.write_all(&bytes).expect("the map");
    }
}

/// The steepness census of a 16 m raster: the share of its links (each cell with its east and south neighbour) over 35°,
/// 45° and 63°, and the steepest (`planet_stand`'s).
fn steep_census(z: &[f32], w: usize, cell_m: f64) {
    let h = z.len() / w;
    let (mut n, mut over) = (0usize, [0usize; 3]);
    let mut steepest = 0.0f64;
    let bounds = [35f64, 45.0, 63.0].map(|d| d.to_radians().tan());
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let a = z[y * w + x];
            for b in [z[y * w + x + 1], z[(y + 1) * w + x]] {
                if a.is_finite() && b.is_finite() {
                    let s = f64::from((a - b).abs()) / cell_m;
                    n += 1;
                    steepest = steepest.max(s);
                    for (k, &bd) in bounds.iter().enumerate() {
                        if s > bd {
                            over[k] += 1;
                        }
                    }
                }
            }
        }
    }
    let pc = |k: usize| 100.0 * over[k] as f64 / n.max(1) as f64;
    println!(
        "    links over 35° {:.2} %, 45° {:.3} %, 63° {:.4} %, the steepest {:.1}°",
        pc(0),
        pc(1),
        pc(2),
        steepest.atan().to_degrees()
    );
}

/// A view from the raster cell `(ex, ey)`, `eye_m` over the ground, along `heading_deg` and `pitch_deg` down, 60° wide, the
/// sun from the south-west 25° up (`planet_stand`'s `render_view`, without the water).
#[allow(clippy::too_many_arguments)]
fn render_view(
    z: &[f32],
    w: usize,
    cell_m: f64,
    eye: (f64, f64),
    eye_m: f64,
    heading_deg: f64,
    pitch_deg: f64,
    path: &str,
) {
    render_view_lit(
        z,
        w,
        cell_m,
        eye,
        eye_m,
        heading_deg,
        pitch_deg,
        (225.0, 25.0),
        path,
    );
}

/// [`render_view`] with the star's azimuth (degrees, the view's heading convention) and elevation stated.
#[allow(clippy::too_many_arguments)]
fn render_view_lit(
    z: &[f32],
    w: usize,
    cell_m: f64,
    (ex, ey): (f64, f64),
    eye_m: f64,
    heading_deg: f64,
    pitch_deg: f64,
    (sun_az_deg, sun_el_deg): (f64, f64),
    path: &str,
) {
    let h = z.len() / w;
    let (wpx, hpx) = (960u32, 540u32);
    let fov = 60f64.to_radians();
    let ground = |x: f64, y: f64| -> Option<f64> {
        let (cx, cy) = (x / cell_m - 0.5, y / cell_m - 0.5);
        if cx < 0.0 || cy < 0.0 || cx >= (w - 1) as f64 || cy >= (h - 1) as f64 {
            return None;
        }
        let (ix, iy) = (cx as usize, cy as usize);
        let (fx, fy) = (cx - ix as f64, cy - iy as f64);
        let v = |a: usize, b: usize| f64::from(z[b * w + a]);
        let g = v(ix, iy) * (1.0 - fx) * (1.0 - fy)
            + v(ix + 1, iy) * fx * (1.0 - fy)
            + v(ix, iy + 1) * (1.0 - fx) * fy
            + v(ix + 1, iy + 1) * fx * fy;
        g.is_finite().then_some(g)
    };
    let (exm, eym) = (ex * cell_m, ey * cell_m);
    let eye_z = ground(exm, eym).unwrap_or(0.0) + eye_m;
    let (hd, pitch) = (heading_deg.to_radians(), -pitch_deg.to_radians());
    let sun = {
        let (az, el) = (sun_az_deg.to_radians(), sun_el_deg.to_radians());
        [el.cos() * az.sin(), -el.cos() * az.cos(), el.sin()]
    };
    let far = ((w.max(h)) as f64 * cell_m * 1.5).min(60_000.0);
    let mut img = image::RgbImage::new(wpx, hpx);
    for py in 0..hpx {
        for px in 0..wpx {
            let ax = ((f64::from(px) + 0.5) / f64::from(wpx) - 0.5) * fov + hd;
            let ay = (0.5 - (f64::from(py) + 0.5) / f64::from(hpx)) * fov * f64::from(hpx)
                / f64::from(wpx)
                + pitch;
            let d = [ax.sin() * ay.cos(), -ax.cos() * ay.cos(), ay.sin()];
            let (mut t, mut last, mut hit) = (0.0f64, 0.0f64, None);
            while t < far {
                let (x, y, zz) = (exm + d[0] * t, eym + d[1] * t, eye_z + d[2] * t);
                match ground(x, y) {
                    None => break,
                    Some(gz) => {
                        if zz <= gz {
                            // The crossing refined between the last two steps, so a wall thinner than a step is hit on its face.
                            let (mut lo, mut hi) = (last, t);
                            for _ in 0..12 {
                                let m = 0.5 * (lo + hi);
                                let below = ground(exm + d[0] * m, eym + d[1] * m)
                                    .is_some_and(|g| eye_z + d[2] * m <= g);
                                if below {
                                    hi = m;
                                } else {
                                    lo = m;
                                }
                            }
                            let (x, y) = (exm + d[0] * hi, eym + d[1] * hi);
                            hit = Some((x, y, ground(x, y).unwrap_or(gz), hi));
                            break;
                        }
                    }
                }
                last = t;
                t += (cell_m * 0.2).max(0.5) * (1.0 + t / (20.0 * eye_m.max(5.0)));
            }
            let sky = [150.0, 180.0, 215.0];
            let c = match hit {
                None => sky,
                Some((x, y, gz, t)) => {
                    let e = (cell_m * 0.5).max(2.0);
                    let dzx = ground(x + e, y).unwrap_or(gz) - ground(x - e, y).unwrap_or(gz);
                    let dzy = ground(x, y + e).unwrap_or(gz) - ground(x, y - e).unwrap_or(gz);
                    let n = [-dzx, -dzy, 2.0 * e];
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    let mut lit = ((n[0] * sun[0] + n[1] * sun[1] + n[2] * sun[2]) / l).max(0.0);
                    // The cast shadow: a march toward the star over the ground, within 4 km.
                    if lit > 0.0 {
                        let mut s = (cell_m * 0.5).max(1.0);
                        while s < 4_000.0 {
                            let (sx, sy, sz) =
                                (x + sun[0] * s, y + sun[1] * s, gz + 0.5 + sun[2] * s);
                            match ground(sx, sy) {
                                None => break,
                                Some(g) if g > sz => {
                                    lit = 0.0;
                                    break;
                                }
                                Some(_) => {}
                            }
                            s += (cell_m * 0.5).max(1.0) * (1.0 + s / 200.0);
                        }
                    }
                    // Steeper than the soil's 35°: grey rock; else soil.
                    let slope = (dzx * dzx + dzy * dzy).sqrt() / (2.0 * e);
                    let base = if slope > 0.700_207_5 {
                        [150.0, 150.0, 150.0]
                    } else {
                        [170.0, 150.0, 120.0]
                    };
                    let shade = 0.25 + 0.75 * lit;
                    let haze = 1.0 - (-t / 45_000.0).exp();
                    [0, 1, 2].map(|k| base[k] * shade * (1.0 - haze) + sky[k] * haze)
                }
            };
            img.put_pixel(
                px,
                py,
                image::Rgb(c.map(|v: f64| v.clamp(0.0, 255.0) as u8)),
            );
        }
    }
    img.save(path).expect("the picture saves");
}

/// ★ THE MOUNTAINS (`--beds --mountains`, B206's look): over the 25 km square, today's 16 m ground (top row) over the game's
/// (bottom row: each point its bed, the hard beds at their own hold), four eyes — two valleys 6 km from the highest point
/// (60 m over the ground, toward it), a high oblique 9 km out (300 m over the peak, toward its foot), and 2.5 km from the
/// kilometre the new law changed most (80 m over the ground) — the star behind the eye's shoulder 40° up, cast shadows; one
/// sheet `mountains.png`.
fn mountain_views(out: &str, w: usize, cell_m: f64, rows: &[(&str, &[f32])]) {
    let (today, game) = (rows[0].1, rows[rows.len() - 1].1);
    // The steepness by variant: the share of cells past 45°, 55°, 65° and 80° (16 m centred differences).
    for (name, z) in rows {
        let mut over = [0usize; 4];
        let mut all = 0usize;
        for y in 1..w - 1 {
            for x in 1..w - 1 {
                let v = |a: usize, b: usize| f64::from(z[b * w + a]);
                let s = ((v(x + 1, y) - v(x - 1, y)) / (2.0 * cell_m))
                    .hypot((v(x, y + 1) - v(x, y - 1)) / (2.0 * cell_m));
                if !s.is_finite() {
                    continue;
                }
                all += 1;
                for (k, t) in [1.0f64, 1.428_148, 2.144_507, 5.671_282].iter().enumerate() {
                    if s > *t {
                        over[k] += 1;
                    }
                }
            }
        }
        let p = over.map(|o| 100.0 * o as f64 / all.max(1) as f64);
        // The needles: cells over every one of their eight neighbours by more than 20 m and 50 m.
        let mut needles = [0usize; 2];
        for y in 1..w - 1 {
            for x in 1..w - 1 {
                let c = z[y * w + x];
                let mut top = f32::MIN;
                for (dx, dy) in [
                    (-1i64, -1i64),
                    (0, -1),
                    (1, -1),
                    (-1, 0),
                    (1, 0),
                    (-1, 1),
                    (0, 1),
                    (1, 1),
                ] {
                    top = top.max(z[(y as i64 + dy) as usize * w + (x as i64 + dx) as usize]);
                }
                if c.is_finite() && top.is_finite() {
                    if c - top > 20.0 {
                        needles[0] += 1;
                    }
                    if c - top > 50.0 {
                        needles[1] += 1;
                    }
                }
            }
        }
        println!(
            "  {name}: cells past 45° {:.2} %, 55° {:.2} %, 65° {:.3} %, 80° {:.3} %; needles over 20 m {}, over 50 m {}",
            p[0], p[1], p[2], p[3], needles[0], needles[1]
        );
    }
    let at = |z: &[f32], x: f64, y: f64| -> f64 {
        let (i, j) = ((x as usize).min(w - 1), (y as usize).min(w - 1));
        f64::from(z[j * w + i])
    };
    let edge = w / 8;
    let mut peak = (f32::MIN, 0usize, 0usize);
    for y in edge..w - edge {
        for x in edge..w - edge {
            let v = game[y * w + x];
            if v.is_finite() && v > peak.0 {
                peak = (v, x, y);
            }
        }
    }
    let (top, px, py) = (f64::from(peak.0), peak.1 as f64, peak.2 as f64);
    // The ring's lowest ground: a valley to look from.
    let ring = |radius_m: f64, avoid: Option<f64>| -> (f64, f64, f64) {
        let r = radius_m / cell_m;
        let mut best = (f64::MAX, px, py, 0.0);
        for k in 0..48 {
            let a = f64::from(k) / 48.0 * std::f64::consts::TAU;
            if avoid.is_some_and(|b| {
                ((a - b + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI)
                    .abs()
                    < 2.0
            }) {
                continue;
            }
            let (x, y) = (px + a.sin() * r, py - a.cos() * r);
            if x < 2.0 || y < 2.0 || x > w as f64 - 3.0 || y > w as f64 - 3.0 {
                continue;
            }
            let g = at(game, x, y);
            if g.is_finite() && g < best.0 {
                best = (g, x, y, a);
            }
        }
        (best.1, best.2, best.3)
    };
    let (ax, ay, a_angle) = ring(6_000.0, None);
    let (bx, by, _) = ring(6_000.0, Some(a_angle));
    let (ox, oy, _) = ring(9_000.0, None);
    // The kilometre the law changed most: the most cells moved over 5 m.
    let block = (1_000.0 / cell_m) as usize;
    let mut most = (0usize, px, py);
    for by0 in (0..w - block).step_by(block / 2) {
        for bx0 in (0..w - block).step_by(block / 2) {
            let mut moved = 0usize;
            for y in by0..by0 + block {
                for x in bx0..bx0 + block {
                    let d = (game[y * w + x] - today[y * w + x]).abs();
                    if d.is_finite() && d > 5.0 {
                        moved += 1;
                    }
                }
            }
            if moved > most.0 {
                most = (moved, (bx0 + block / 2) as f64, (by0 + block / 2) as f64);
            }
        }
    }
    let (cx, cy) = (most.1, most.2);
    let toward = |ex: f64, ey: f64| -> (f64, f64) {
        let len = (cx - ex).hypot(cy - ey).max(1e-9);
        (
            cx - (cx - ex) / len * (2_500.0 / cell_m),
            cy - (cy - ey) / len * (2_500.0 / cell_m),
        )
    };
    let _ = toward;
    let (dx, dy, _) = ring(4_000.0, Some(a_angle + std::f64::consts::PI));
    // Each eye: its place, its target, a fixed height over the sea (the oblique) and its height over the ground.
    type Eye = ((f64, f64), (f64, f64), Option<f64>, f64);
    let views: [Eye; 4] = [
        ((ax, ay), (px, py), None, 60.0),
        ((bx, by), (px, py), None, 60.0),
        ((ox, oy), (px, py), Some(top + 300.0), 0.0),
        ((dx, dy), (px, py), None, 60.0),
    ];
    let (tw, th) = (640u32, 360u32);
    let nrows = rows.len() as u32;
    let mut sheet =
        image::RgbImage::from_pixel(4 * (tw + 6), nrows * (th + 6), image::Rgb([20, 20, 20]));
    for (col, &((ex, ey), (tx, ty), fixed, over)) in views.iter().enumerate() {
        let heading = (tx - ex).atan2(-(ty - ey)).to_degrees();
        let dist = ((tx - ex).hypot(ty - ey) * cell_m).max(1.0);
        for (row, (_, z)) in rows.iter().enumerate() {
            let ground = at(z, ex, ey);
            let eye_m = fixed.map_or(over, |h| (h - ground).max(over));
            let aim = if fixed.is_some() {
                at(z, tx, ty) - 600.0
            } else {
                at(z, tx, ty) * 0.97
            };
            let pitch = -((aim - (ground + eye_m)) / dist)
                .atan()
                .to_degrees()
                .clamp(-30.0, 25.0);
            let path = format!("{out}/mountain{row}_{col}.png");
            render_view_lit(
                z,
                w,
                cell_m,
                (ex, ey),
                eye_m,
                heading,
                pitch,
                (heading + 220.0, 40.0),
                &path,
            );
            let small = image::imageops::resize(
                &image::open(&path).expect("the view").to_rgb8(),
                tw,
                th,
                image::imageops::FilterType::Triangle,
            );
            image::imageops::replace(
                &mut sheet,
                &small,
                i64::from(col as u32 * (tw + 6)),
                i64::from(row as u32 * (th + 6)),
            );
        }
    }
    sheet
        .save(format!("{out}/mountains.png"))
        .expect("the sheet saves");
    println!(
        "  the peak {top:.0} m over the sea; the most changed kilometre {} cells moved over 5 m; {out}/mountains.png",
        most.0
    );
}

/// ★ THE CRAGS (B211's look): the kilometre where the last row holds the most cells past 55°, seen from 1.5 km on its downhill
/// side from 2 m and from 80 m over the ground, and from 600 m on the same side at 2 m; each row a variant; `crags.png`.
/// The crags' kilometre (the most cells past 55°, a sixth of the square in from its edges) and the eye downhill of it: the
/// lowest of eight directions 1.5 km out. Returns the crags' and the eye's raster points.
fn crag_eyes(law: &[f32], w: usize, cell_m: f64) -> (usize, (f64, f64), (f64, f64)) {
    let at = |z: &[f32], x: f64, y: f64| -> f64 {
        f64::from(z[(y as usize).min(w - 1) * w + (x as usize).min(w - 1)])
    };
    let steep = |x: usize, y: usize| -> bool {
        let v = |a: usize, b: usize| f64::from(law[b * w + a]);
        let s = ((v(x + 1, y) - v(x - 1, y)) / (2.0 * cell_m))
            .hypot((v(x, y + 1) - v(x, y - 1)) / (2.0 * cell_m));
        s.is_finite() && s > 1.428_148
    };
    let block = (1_000.0 / cell_m) as usize;
    let edge = w / 6;
    let mut most = (0usize, w as f64 / 2.0, w as f64 / 2.0);
    for by in (edge..w - edge - block).step_by(block / 2) {
        for bx in (edge..w - edge - block).step_by(block / 2) {
            let count = (by..by + block)
                .flat_map(|y| (bx..bx + block).map(move |x| (x, y)))
                .filter(|&(x, y)| steep(x, y))
                .count();
            if count > most.0 {
                most = (count, (bx + block / 2) as f64, (by + block / 2) as f64);
            }
        }
    }
    let (count, tx, ty) = most;
    // Downhill from the crags: the lowest of eight directions 1.5 km out.
    let far = 1_500.0 / cell_m;
    let mut best = (f64::MAX, tx, ty);
    for k in 0..8 {
        let a = f64::from(k) * std::f64::consts::FRAC_PI_4;
        let (x, y) = (
            (tx + a.sin() * far).clamp(2.0, w as f64 - 3.0),
            (ty - a.cos() * far).clamp(2.0, w as f64 - 3.0),
        );
        let g = at(law, x, y);
        if g < best.0 {
            best = (g, x, y);
        }
    }
    let (_, ex, ey) = best;
    (count, (tx, ty), (ex, ey))
}

/// ★ THE CRAGS UP CLOSE (the owner's look): each row's ground from the eyes [`crag_eyes`] names — 2 m and 80 m over the
/// ground downhill, and 2 m at four tenths of the way in.
fn crag_views(out: &str, w: usize, cell_m: f64, rows: &[(&str, &[f32])]) {
    type Eye = ((f64, f64), f64);
    let law = rows[rows.len() - 1].1;
    let at = |z: &[f32], x: f64, y: f64| -> f64 {
        f64::from(z[(y as usize).min(w - 1) * w + (x as usize).min(w - 1)])
    };
    let (most, (tx, ty), (ex, ey)) = crag_eyes(law, w, cell_m);
    let near = (
        (tx + (ex - tx) * 0.4).clamp(2.0, w as f64 - 3.0),
        (ty + (ey - ty) * 0.4).clamp(2.0, w as f64 - 3.0),
    );
    let eyes: [Eye; 3] = [((ex, ey), 2.0), ((ex, ey), 80.0), (near, 2.0)];
    let (tw, th) = (640u32, 360u32);
    let mut sheet = image::RgbImage::from_pixel(
        3 * (tw + 6),
        rows.len() as u32 * (th + 6),
        image::Rgb([20, 20, 20]),
    );
    for (col, &((x, y), eye_m)) in eyes.iter().enumerate() {
        let heading = (tx - x).atan2(-(ty - y)).to_degrees();
        let dist = ((tx - x).hypot(ty - y) * cell_m).max(1.0);
        for (row, (_, z)) in rows.iter().enumerate() {
            let pitch = -((at(z, tx, ty) - (at(z, x, y) + eye_m)) / dist)
                .atan()
                .to_degrees()
                .clamp(-20.0, 30.0);
            let path = format!("{out}/crag{row}_{col}.png");
            render_view_lit(
                z,
                w,
                cell_m,
                (x, y),
                eye_m,
                heading,
                pitch,
                (heading + 220.0, 40.0),
                &path,
            );
            let small = image::imageops::resize(
                &image::open(&path).expect("the view").to_rgb8(),
                tw,
                th,
                image::imageops::FilterType::Triangle,
            );
            image::imageops::replace(
                &mut sheet,
                &small,
                i64::from(col as u32 * (tw + 6)),
                i64::from(row as u32 * (th + 6)),
            );
        }
    }
    sheet
        .save(format!("{out}/crags.png"))
        .expect("the sheet saves");
    println!(
        "  the crags: {} cells past 55° in their kilometre; {out}/crags.png",
        most
    );
}

/// The rock materials' map colours (basalt, granite, sandstone, limestone, shale), the soil and the water.
const BED_PALETTE: [[f64; 3]; vd_terrain::substance::ROCK_MATERIALS] = [
    [55.0, 55.0, 65.0],
    [220.0, 150.0, 140.0],
    [215.0, 135.0, 60.0],
    [238.0, 232.0, 205.0],
    [85.0, 110.0, 150.0],
];
const BED_SOIL: [f64; 3] = [150.0, 140.0, 105.0];
const BED_WATER: [f64; 3] = [40.0, 80.0, 160.0];

/// ★ B220 STEP THREE, THE ROCK BEDS BY HEIGHT (`--bed-kinds`): on the four 16 m node squares (the game's solve), each cell's
/// rock as the BED AT ITS OWN HEIGHT (`BedLaw::rock_at`, the rock the 16 m solve erodes it as and the cell pass digs) beside
/// TODAY's drawing (the province's strongest rock over the whole rock part, B181). The census: the rock seen by material under
/// both; the hard and the soft beds' slopes; each bed's outcrop width along the rows. The maps (`beds_*.ppm`): the rock seen
/// over the soil by the drawing's own share (the slope's `(S/1.25)²` joined with the node's exposure), shaded.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one bench reading: the cells, the census and the maps in their order, on the bench's own inputs"
)]
fn bed_kinds(
    out: &str,
    body: &vd_terrain::BodyDefinition,
    artifact: &vd_terrain::artifact::Artifact,
    ctx: &Context<'_>,
    tiles: &[(Option<&L2Tile>, u32)],
    node4: usize,
    cell_m: f64,
    base: Option<&str>,
) {
    use vd_terrain::gf::Gf;
    use vd_terrain::strata::Province;
    use vd_terrain::substance::{ROCK_MATERIALS, province_rocks, rock_material};
    let law = BedLaw::new(body, artifact.sea_m);
    let spacing = body.bed_spacing_m();
    let w = 2 * node4;
    let mut h = vec![f64::NAN; w * w];
    let mut water = vec![false; w * w];
    let mut seen = vec![0.0f64; w * w];
    let mut bed = vec![i64::MIN; w * w];
    let mut kind_bed = vec![usize::MAX; w * w];
    let mut kind_today = vec![usize::MAX; w * w];
    let mut hard = vec![false; w * w];
    println!(
        "THE ROCK BEDS BY HEIGHT (B220 step three): beds {spacing:.1} m apart, each cell its own bed's rock"
    );
    for (k, (t, node)) in tiles.iter().enumerate() {
        let (dx, dy) = (k % 2, k / 2);
        let Some(t) = t else {
            println!("  node {node}: the 16 m tile did not solve");
            continue;
        };
        let row = artifact.rows[*node as usize];
        let province =
            Province::from_code(row.province).unwrap_or(vd_terrain::strata::DEFAULT_PROVINCE);
        let exposure = match vd_terrain::substance::node(ctx, *node, None) {
            Some(Ground::Land(n)) => {
                n.shares[..ROCK_MATERIALS]
                    .iter()
                    .map(|&s| f64::from(s))
                    .sum::<f64>()
                    / f64::from(vd_terrain::substance::SHARE_ONE)
            }
            _ => 0.0,
        };
        // Today's textured rock: the province's strongest (ties to the lower index), B181.
        let comp = province_rocks(province);
        let today = (0..ROCK_MATERIALS)
            .max_by(|&a, &b| comp[a].cmp(&comp[b]).then(b.cmp(&a)))
            .expect("five rocks");
        let off = (t.side - node4) / 2;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for y in 0..node4 {
            for x in 0..node4 {
                let i = (y + off) * t.side + x + off;
                let q = t.quarters[i];
                if q == i32::MIN {
                    continue;
                }
                let z = f64::from(q) / 4.0;
                let o = (dy * node4 + y) * w + dx * node4 + x;
                h[o] = z;
                water[o] = t
                    .water
                    .get(i)
                    .is_some_and(|&wl| wl != DRY && f64::from(wl) / 4.0 > z);
                let zg = Gf::from_f64(z);
                bed[o] = law.bed_at(zg).raw();
                let rock = law.rock_at(zg, province);
                kind_bed[o] = rock_material(rock).index();
                kind_today[o] = today;
                hard[o] = vd_recipe::terrace::bed_hardness(
                    body.terrace_at(0).hardness_seed.raw() as u64,
                    law.bed_at(zg),
                ) > vd_recipe::gi::Gi::ZERO;
                seen[o] = exposure; // joined with the slope's share below
                lo = lo.min(z);
                hi = hi.max(z);
            }
        }
        let rocks = province.rocks();
        println!(
            "  node {node} ({province:?}: soft {:?}/{:?}, hard {:?}/{:?}), exposure {exposure:.2}, ground {lo:.0}–{hi:.0} m over \
             the sea: {:.1} beds",
            rocks[0],
            rocks[1],
            rocks[2],
            rocks[3],
            (hi - lo) / spacing
        );
    }
    // Each cell's slope (central differences) and the rock the drawing shows: `1 − (1 − (S/S_c)²)(1 − e)`.
    let sc = vd_terrain::surface::SOIL_CRITICAL_SLOPE;
    let mut slope = vec![f64::NAN; w * w];
    let mut shade = vec![1.0f64; w * w];
    for y in 1..w - 1 {
        for x in 1..w - 1 {
            let o = y * w + x;
            let (l, r, u, d) = (h[o - 1], h[o + 1], h[o - w], h[o + w]);
            if [h[o], l, r, u, d].iter().any(|v| v.is_nan()) {
                continue;
            }
            let (gx, gy) = ((r - l) / (2.0 * cell_m), (d - u) / (2.0 * cell_m));
            let s = (gx * gx + gy * gy).sqrt();
            slope[o] = s;
            let len = (gx * gx + gy * gy + 1.0).sqrt();
            shade[o] =
                ((-0.5 * gx - 0.5 * gy + std::f64::consts::FRAC_1_SQRT_2) / len).clamp(0.0, 1.0);
            let slope_rock = (s / sc).powi(2).min(1.0);
            seen[o] = 1.0 - (1.0 - slope_rock) * (1.0 - seen[o]);
        }
    }
    // ---- THE CENSUS ----
    let names = ["basalt", "granite", "sandstone", "limestone", "shale"];
    let (mut by_bed, mut by_today) = ([0.0f64; ROCK_MATERIALS], [0.0f64; ROCK_MATERIALS]);
    let mut seen_sum = 0.0;
    // Hard and soft beds: cells, slope sum, over 35°, over 45°, rock seen.
    let mut hs = [[0.0f64; 5]; 2];
    let t35 = 35f64.to_radians().tan();
    let t45 = 45f64.to_radians().tan();
    for o in 0..w * w {
        if slope[o].is_nan() || water[o] {
            continue;
        }
        by_bed[kind_bed[o]] += seen[o];
        by_today[kind_today[o]] += seen[o];
        seen_sum += seen[o];
        let k = usize::from(hard[o]);
        hs[k][0] += 1.0;
        hs[k][1] += slope[o].atan().to_degrees();
        hs[k][2] += f64::from(u8::from(slope[o] > t35));
        hs[k][3] += f64::from(u8::from(slope[o] > t45));
        hs[k][4] += seen[o];
    }
    println!(
        "  the rock seen: {:.1} % of the land cells' ground (the drawing's share)",
        100.0 * seen_sum / (hs[0][0] + hs[1][0]).max(1.0)
    );
    for m in 0..ROCK_MATERIALS {
        if by_bed[m] + by_today[m] > 0.0 {
            println!(
                "    {:9}: by the bed {:5.1} %, today {:5.1} % of the rock seen",
                names[m],
                100.0 * by_bed[m] / seen_sum.max(1e-9),
                100.0 * by_today[m] / seen_sum.max(1e-9)
            );
        }
    }
    for (k, name) in [(1, "hard"), (0, "soft")] {
        let n = hs[k][0].max(1.0);
        println!(
            "  {name} beds: {:.1} % of the land cells, mean slope {:.1}°, over 35° {:.1} %, over 45° {:.1} %, rock seen {:.1} %",
            100.0 * hs[k][0] / (hs[0][0] + hs[1][0]).max(1.0),
            hs[k][1] / n,
            100.0 * hs[k][2] / n,
            100.0 * hs[k][3] / n,
            100.0 * hs[k][4] / n
        );
    }
    // Each bed's outcrop width along the rows and the columns (runs of one bed index on land), by the run's mean slope.
    let mut runs: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (step, count, stride) in [(1usize, w, w), (w, w, 1usize)] {
        for line in 0..count {
            let mut start = 0usize;
            while start < w {
                let o0 = line * stride + start * step;
                if bed[o0] == i64::MIN || water[o0] || slope[o0].is_nan() {
                    start += 1;
                    continue;
                }
                let mut end = start + 1;
                let mut sum = slope[o0];
                while end < w {
                    let o = line * stride + end * step;
                    if bed[o] != bed[o0] || water[o] || slope[o].is_nan() {
                        break;
                    }
                    sum += slope[o];
                    end += 1;
                }
                // A run touching the block's edge is cut short: kept out.
                if start > 0 && end < w {
                    let mean = (sum / (end - start) as f64).atan().to_degrees();
                    let class = if mean < 10.0 {
                        0
                    } else if mean < 25.0 {
                        1
                    } else {
                        2
                    };
                    runs[class].push((end - start) as f64 * cell_m);
                }
                start = end;
            }
        }
    }
    for (class, name) in ["under 10°", "10–25°", "over 25°"].iter().enumerate() {
        let r = &mut runs[class];
        r.sort_by(f64::total_cmp);
        if r.is_empty() {
            continue;
        }
        let q = |p: f64| r[((r.len() - 1) as f64 * p) as usize];
        println!(
            "  a bed's outcrop along a line, {name}: {} runs, median {:.0} m, 90th {:.0} m",
            r.len(),
            q(0.5),
            q(0.9)
        );
    }
    // The ground's place in its bed: the flat cells (under 5°) by their height over the bed boundary under them, and by
    // their distance to the nearer boundary — where the hold's treads stand.
    let (datum_r, _) = law.bed_frame_m();
    let r0 = body.radius_m() + f64::from(artifact.sea_m);
    let mut near = [0usize; 4];
    let mut flat = 0usize;
    let mut phase = [0usize; 10];
    for o in 0..w * w {
        if slope[o].is_nan() || water[o] || slope[o] > 5f64.to_radians().tan() {
            continue;
        }
        flat += 1;
        let x = (r0 + h[o] - datum_r) / spacing;
        let f = x - x.floor();
        phase[((f * 10.0) as usize).min(9)] += 1;
        let d = f.min(1.0 - f) * spacing;
        for (k, lim) in [0.5, 1.0, 2.0, 5.0].iter().enumerate() {
            near[k] += usize::from(d < *lim);
        }
    }
    println!(
        "  the flat cells (under 5°): {:.1} % of the land; within 0.5 / 1 / 2 / 5 m of a bed boundary {:.1} / {:.1} / {:.1} / \
         {:.1} % (an even spread: {:.1} / {:.1} / {:.1} / {:.1} %); their place in the bed by tenths from its base {:?}",
        100.0 * flat as f64 / (hs[0][0] + hs[1][0]).max(1.0),
        100.0 * near[0] as f64 / flat.max(1) as f64,
        100.0 * near[1] as f64 / flat.max(1) as f64,
        100.0 * near[2] as f64 / flat.max(1) as f64,
        100.0 * near[3] as f64 / flat.max(1) as f64,
        100.0 * 1.0 / spacing,
        100.0 * 2.0 / spacing,
        100.0 * 4.0 / spacing,
        100.0 * 10.0 / spacing,
        phase
    );
    // ---- THE MAPS ----
    let write = |name: &str, colour: &dyn Fn(usize) -> [f64; 3]| {
        let mut img = Vec::with_capacity(w * w * 3);
        for o in 0..w * w {
            let c = if h[o].is_nan() {
                [255.0, 0.0, 255.0]
            } else if water[o] {
                BED_WATER
            } else {
                colour(o)
            };
            let s = 0.35 + 0.65 * shade[o];
            img.extend(c.map(|v| (v * s).clamp(0.0, 255.0) as u8));
        }
        let mut f = std::fs::File::create(format!("{out}/beds_{name}.ppm")).expect("a map file");
        write!(f, "P6\n{w} {w}\n255\n").expect("the header");
        f.write_all(&img).expect("the map");
    };
    let mix = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
        [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0))
    };
    write("kinds", &|o| {
        mix(BED_SOIL, BED_PALETTE[kind_bed[o]], seen[o])
    });
    write("today", &|o| {
        mix(BED_SOIL, BED_PALETTE[kind_today[o]], seen[o])
    });
    write("geology", &|o| {
        let c = BED_PALETTE[kind_bed[o]];
        if hard[o] { c } else { c.map(|v| v * 0.8) }
    });
    println!(
        "  maps: {out}/beds_kinds.ppm (the rock seen by the bed), beds_today.ppm, beds_geology.ppm (every cell's bed)"
    );
    if let Some(base) = base {
        let fields = OutcropFields::read(base, ctx.lattice);
        outcrop(
            out, body, artifact, tiles, node4, cell_m, &fields, &h, &water, &seen, &shade, &slope,
            &law,
        );
    }
}

/// The fields a `substance_bench cover-solve` wrote: one base (`base_<C>.bin`, its inherited cover `C` metres) and, beside
/// it, the rock's tectonic uplift and the plate boundary's distance (each one a node).
struct OutcropFields<'a> {
    cover_m: f64,
    base: Vec<i32>,
    uplifted: Option<Vec<i32>>,
    boundary_m: Option<Vec<u32>>,
    lattice: &'a vd_terrain::macro_lattice::MacroLattice,
}

impl<'a> OutcropFields<'a> {
    fn read(path: &str, lattice: &'a vd_terrain::macro_lattice::MacroLattice) -> OutcropFields<'a> {
        let words = |p: &std::path::Path| -> Option<Vec<[u8; 4]>> {
            std::fs::read(p).ok().map(|b| {
                b.chunks_exact(4)
                    .map(|c| [c[0], c[1], c[2], c[3]])
                    .collect()
            })
        };
        let p = std::path::Path::new(path);
        let dir = p.parent().expect("the base's folder");
        let cover_m: f64 = p
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("base_"))
            .and_then(|s| s.parse().ok())
            .expect("a base_<C>.bin");
        OutcropFields {
            cover_m,
            base: words(p)
                .expect("the base reads")
                .into_iter()
                .map(i32::from_le_bytes)
                .collect(),
            uplifted: words(&dir.join("rock_uplifted.bin"))
                .map(|v| v.into_iter().map(i32::from_le_bytes).collect()),
            boundary_m: words(&dir.join("boundary_m.bin"))
                .map(|v| v.into_iter().map(u32::from_le_bytes).collect()),
            lattice,
        }
    }
}

/// ★ B222, THE OUTCROP RULE ON THE 16 m CELLS (the sources `docs/investigation/2026-11-10/cover_and_basement_sources.md` §3,
/// §8.2): the cover's base `B` (a `cover-solve` base, sixteenths from the ladder radius) between the four nodes' centres
/// (bilinear; held flat past them); a cell under it is BASEMENT — granite on a continental province, basalt on an oceanic
/// one — and a cell over it is COVER, its bed counted from the base, `⌊(h − B)/spacing⌋`, its rock the cover list's
/// (the shelf's sediments on a continent, the deep sea's on an ocean floor) by the seed's own bed draws.
#[allow(
    clippy::too_many_arguments,
    reason = "one bench reading over the bed bench's own fields"
)]
fn outcrop(
    out: &str,
    body: &vd_terrain::BodyDefinition,
    artifact: &vd_terrain::artifact::Artifact,
    tiles: &[(Option<&L2Tile>, u32)],
    node4: usize,
    cell_m: f64,
    fields: &OutcropFields<'_>,
    h: &[f64],
    water: &[bool],
    seen: &[f64],
    shade: &[f64],
    slope: &[f64],
    law: &BedLaw,
) {
    use vd_terrain::strata::{Province, Stratum};
    use vd_terrain::substance::rock_material;
    let w = 2 * node4;
    let spacing = body.bed_spacing_m();
    let sea = f64::from(artifact.sea_m);
    let per_m = f64::from(vd_terrain::solve::Z_STEPS_PER_M);
    let base = &fields.base;
    // Each node's base over the sea, and its province (the four in the bench's 2 × 2 order).
    let b: Vec<f64> = tiles
        .iter()
        .map(|(_, n)| f64::from(base[*n as usize]) / per_m - sea)
        .collect();
    let prov: Vec<Province> = tiles
        .iter()
        .map(|(_, n)| {
            Province::from_code(artifact.rows[*n as usize].province)
                .unwrap_or(vd_terrain::strata::DEFAULT_PROVINCE)
        })
        .collect();
    for (k, (_, n)) in tiles.iter().enumerate() {
        println!(
            "  OUTCROP node {n} ({:?}): the node's mean {:.0} m, its cover's base {:.0} m over the sea (the cover {:.0} m)",
            prov[k],
            f64::from(artifact.rows[*n as usize].z_m) - sea,
            b[k],
            f64::from(artifact.rows[*n as usize].z_m) - sea - b[k]
        );
    }
    let half = node4 as f64 / 2.0;
    let folds = fold_law(body, tiles, fields, node4, cell_m);
    let mut kind = vec![usize::MAX; w * w];
    let mut is_base = vec![false; w * w];
    let mut cover_bed = vec![i64::MIN; w * w];
    let (mut cells, mut bare, mut bare_seen, mut seen_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut by = [0.0f64; vd_terrain::substance::ROCK_MATERIALS];
    for y in 0..w {
        for x in 0..w {
            let o = y * w + x;
            if h[o].is_nan() {
                continue;
            }
            let fx = ((x as f64 + 0.5 - half) / node4 as f64).clamp(0.0, 1.0);
            let fy = ((y as f64 + 0.5 - half) / node4 as f64).clamp(0.0, 1.0);
            let bb =
                (b[0] * (1.0 - fx) + b[1] * fx) * (1.0 - fy) + (b[2] * (1.0 - fx) + b[3] * fx) * fy;
            let p = prov[(usize::from(fy >= 0.5)) * 2 + usize::from(fx >= 0.5)];
            let ocean = matches!(p, Province::RiftBasalt | Province::DeepSediment);
            let rock = if h[o] < bb {
                is_base[o] = true;
                if ocean {
                    Stratum::Basalt
                } else {
                    Stratum::Granite
                }
            } else {
                let lift = folds.as_ref().map_or(0.0, |f| {
                    f.surface(x as f64 * cell_m, y as f64 * cell_m, fx, fy)
                });
                let bed = ((h[o] - bb - lift) / spacing).floor() as i64;
                cover_bed[o] = bed;
                let list = if ocean {
                    Province::DeepSediment
                } else {
                    Province::FlatShelf
                };
                list.rocks()[law.slot(vd_recipe::gi::Gi::new(bed))]
            };
            kind[o] = rock_material(rock).index();
            if !water[o] && !slope[o].is_nan() {
                cells += 1.0;
                seen_sum += seen[o];
                by[kind[o]] += seen[o];
                if is_base[o] {
                    bare += 1.0;
                    bare_seen += seen[o];
                }
            }
        }
    }
    let names = ["basalt", "granite", "sandstone", "limestone", "shale"];
    println!(
        "  OUTCROP: the basement under {:.1} % of the land cells ({:.1} % of the rock seen); the rock seen {}",
        100.0 * bare / cells.max(1.0),
        100.0 * bare_seen / seen_sum.max(1e-9),
        (0..names.len())
            .filter(|&m| by[m] > 0.0)
            .map(|m| format!("{} {:.1} %", names[m], 100.0 * by[m] / seen_sum.max(1e-9)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let write = |name: &str, colour: &dyn Fn(usize) -> [f64; 3]| {
        let mut img = Vec::with_capacity(w * w * 3);
        for o in 0..w * w {
            let c = if h[o].is_nan() {
                [255.0, 0.0, 255.0]
            } else if water[o] {
                BED_WATER
            } else {
                colour(o)
            };
            let s = 0.35 + 0.65 * shade[o];
            img.extend(c.map(|v| (v * s).clamp(0.0, 255.0) as u8));
        }
        let mut f = std::fs::File::create(format!("{out}/beds_{name}.ppm")).expect("a map file");
        write!(f, "P6\n{w} {w}\n255\n").expect("the header");
        f.write_all(&img).expect("the map");
    };
    let mix = |a: [f64; 3], b: [f64; 3], t: f64| -> [f64; 3] {
        [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0))
    };
    let tag = if folds.is_some() { "folded" } else { "outcrop" };
    write(&format!("{tag}_kinds"), &|o| {
        mix(BED_SOIL, BED_PALETTE[kind[o]], seen[o])
    });
    write(&format!("{tag}_geology"), &|o| {
        let c = BED_PALETTE[kind[o]];
        if is_base[o] || cover_bed[o].rem_euclid(2) == 0 {
            c
        } else {
            c.map(|v| v * 0.8)
        }
    });
    println!(
        "  maps: {out}/beds_{tag}_kinds.ppm (the rock seen), beds_{tag}_geology.ppm (every cell's rock)"
    );
}

/// ★ B222, THE FOLDS OF A BELT'S COVER ON THE BENCH (`docs/investigation/2026-11-10/folded_belt_structure_sources.md` §1–§3,
/// §7.2): each node's crust thickened by its tectonic uplift under Airy, `ΔT = U·ρm/(ρm − ρc)`, its shortening
/// `e = ΔT/(T₀ + ΔT)` (plane strain, the study's [A]); the layer-parallel part first (Sak et al. 2012's 20 %, NAMED), the rest
/// the folds' own, `1 − e_fold = (1 − e)/(1 − e_LPS)`, as chevrons, `e_fold = 1 − cos θ`, locking at 60° (Ramsay 1974);
/// the wavelength Biot's gravity law over the cover `H` (the inherited cover), `λ = 2π√(σH/(2ρg))`, the stress σ the
/// critical wedge's Coulomb state (Taiwan's frictions, the game's own wedge, `λ/H = 2π√(k/4)`) or the Zagros calcite twins'
/// 40 MPa (NAMED; `VD_FOLD_STRESS=zagros`); the axes along the plate boundary (its distance's gradient across them). The
/// surface `F = A·tri(φ)`, `A = (λ/4)·tan θ`, a plane wave across the block (a bench's reading, not the phasor field).
struct Folds {
    /// The unit shortening direction in the block's cell axes (x along the node's i, y along j).
    across: (f64, f64),
    wavelength_m: f64,
    /// The four nodes' chevron amplitudes, metres (the block's 2 × 2 order).
    amplitude_m: [f64; 4],
    phase0: f64,
}

impl Folds {
    /// The fold surface's lift at a cell `(x, y)` metres in the block, its amplitude between the nodes by `(fx, fy)`.
    fn surface(&self, x: f64, y: f64, fx: f64, fy: f64) -> f64 {
        let a = &self.amplitude_m;
        let amp =
            (a[0] * (1.0 - fx) + a[1] * fx) * (1.0 - fy) + (a[2] * (1.0 - fx) + a[3] * fx) * fy;
        let s = (x * self.across.0 + y * self.across.1) / self.wavelength_m + self.phase0;
        let f = s - s.floor();
        // The triangle wave: −1 at the trough, +1 at the crest.
        amp * (1.0 - 4.0 * (f - 0.5).abs())
    }
}

fn fold_law(
    body: &vd_terrain::BodyDefinition,
    tiles: &[(Option<&L2Tile>, u32)],
    fields: &OutcropFields<'_>,
    node4: usize,
    cell_m: f64,
) -> Option<Folds> {
    use vd_terrain::land::{
        CONTINENTAL_CRUST_DENSITY_KGM3, EARTH_CONTINENTAL_CRUST_M, MANTLE_DENSITY_KGM3,
    };
    let (Some(uplifted), Some(boundary)) = (&fields.uplifted, &fields.boundary_m) else {
        return None;
    };
    if fields.cover_m <= 0.0 {
        println!("  FOLDS: no inherited cover, nothing to fold");
        return None;
    }
    let per_m = f64::from(vd_terrain::solve::Z_STEPS_PER_M);
    let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
    // NAMED calibrations (the study §2.2, §1.3): the layer-parallel shortening, the cover's density, Earth's crust.
    const E_LPS: f64 = 0.20;
    const RHO_COVER: f64 = 2_500.0;
    let lock = 60f64.to_radians();
    let amplitude: Vec<f64> = tiles
        .iter()
        .map(|(_, n)| {
            let u = f64::from(uplifted[*n as usize]).max(0.0) / per_m;
            let dt = u * MANTLE_DENSITY_KGM3 / (MANTLE_DENSITY_KGM3 - CONTINENTAL_CRUST_DENSITY_KGM3);
            let e = dt / (EARTH_CONTINENTAL_CRUST_M + dt);
            let e_fold = (1.0 - (1.0 - e) / (1.0 - E_LPS)).max(0.0);
            let theta = (1.0 - e_fold).acos().min(lock);
            println!(
                "  FOLDS node {n}: tectonic uplift {u:.0} m → thickening {dt:.0} m, shortening {:.1} %, the folds' {:.1} %, limb dip \
                 {:.1}°",
                100.0 * e,
                100.0 * e_fold,
                theta.to_degrees()
            );
            theta
        })
        .collect();
    let stress = std::env::var("VD_FOLD_STRESS").unwrap_or_default();
    let h = fields.cover_m;
    let wavelength_m = if stress == "zagros" {
        2.0 * std::f64::consts::PI * (40.0e6 * h / (2.0 * RHO_COVER * g)).sqrt()
    } else {
        // Taiwan's frictions (the game's wedge): μ 1.03, the pore pressure's share 0.7.
        let phi = 1.03f64.atan();
        let k = (1.0 - 0.7) * 2.0 * phi.sin() / (1.0 - phi.sin());
        2.0 * std::f64::consts::PI * (k / 4.0).sqrt() * h
    };
    // The axes: across them, the boundary distance's gradient about the block's centre node (three nodes each way).
    let (face, i, j) = fields.lattice.split(tiles[3].1);
    let e = fields.lattice.edge as i32;
    let at = |di: i32, dj: i32| {
        let (ii, jj) = ((i + di).clamp(0, e - 1), (j + dj).clamp(0, e - 1));
        f64::from(boundary[fields.lattice.index(face, ii, jj) as usize])
    };
    let (gx, gy) = (at(3, 0) - at(-3, 0), at(0, 3) - at(0, -3));
    let len = (gx * gx + gy * gy).sqrt();
    if len == 0.0 {
        println!("  FOLDS: no boundary gradient here");
        return None;
    }
    let across = (gx / len, gy / len);
    let phase0 = f64::from(tiles[3].1 % 1_000) / 1_000.0;
    let amplitude_m = [0, 1, 2, 3].map(|k| wavelength_m / 4.0 * amplitude[k].tan());
    println!(
        "  FOLDS: the cover {h:.0} m, the stress {}, wavelength {wavelength_m:.0} m ({:.1} × the cover; {:.0} cells), across the \
         axes ({:.2}, {:.2}), the amplitudes {:?} m; the block {:.0} m",
        if stress == "zagros" {
            "the Zagros twins' 40 MPa"
        } else {
            "the wedge's Coulomb state"
        },
        wavelength_m / h,
        wavelength_m / cell_m,
        across.0,
        across.1,
        amplitude_m.map(|a| a.round()),
        2.0 * node4 as f64 * cell_m
    );
    Some(Folds {
        across,
        wavelength_m,
        amplitude_m,
        phase0,
    })
}
