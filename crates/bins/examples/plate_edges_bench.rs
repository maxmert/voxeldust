//! ★ B238's BENCH ON THE FIRST LAND (ruling B260; the study `docs/investigation/2026-11-11/plate_boundary_shape_sources.md`
//! §6): a planet's initial land and belts under the generators' bisector (`PlateLaw::Bisector`) and under the plates'
//! boundaries by law (`PlateLaw::Edges`: G1 rotations, G2 the nearest real edge, G3 the kind read continuously), side by
//! side — the readings printed, and orthographic maps of both written (`<out>/<label>_<view>.png`: the first land's
//! height by its sea, each law's plate boundaries in black, the belts' wedges tinted red).
//!
//! `cargo run --release -p vd-bins --example plate_edges_bench -- OUT_DIR [PLANET]` (the home planet by default)
//!
//! The readings: the nodes whose boundary names another plate under the law (G2's notch), the boundary nodes by kind and
//! each edge's kinds along its length (G1), the land, the sea, the freeboard factor and the belts under each.
//!
//! **Example.** `plate_edges_bench /tmp/b238` prints "G2: 412 803 nodes read another plate across their boundary" and
//! writes `/tmp/b238/bisector_v0.png` beside `/tmp/b238/edges_v0.png`, the same hemisphere under both laws.

use std::collections::BTreeSet;
use std::path::Path;

use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_SYSTEM};
const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
use vd_terrain::BodyDefinition;
use vd_terrain::Gf;
use vd_terrain::belts::{Belts, belts_by};
use vd_terrain::land::edges::PlateEdges;
use vd_terrain::land::{Kind, Land, PlateLaw, boundary_of, initial_land_by};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::solve::Z_STEPS_PER_M;

/// The planet's body and charter, found among the systems nearest home (`substance_bench`'s own search).
fn find(planet: u64) -> (BodyDefinition, vd_core::look::BodyCharter) {
    let config =
        vd_physics::worldgen::UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let view = vd_physics::worldgen::system_layer_view(UNIVERSE, &config);
    let regions = view.regions();
    let galaxy = regions
        .iter()
        .find(|r| r.realm == GALAXY)
        .expect("the galaxy");
    let home_at = regions
        .iter()
        .find(|r| r.realm == HOME_SYSTEM)
        .expect("the home system")
        .center
        .metres_in(galaxy);
    let mut near: Vec<(f64, RealmId)> = regions
        .iter()
        .filter(|r| matches!(r.realm, RealmId::System(_)) && r.parent == Some(GALAXY))
        .map(|r| ((r.center.metres_in(galaxy) - home_at).length(), r.realm))
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let lineage = BTreeSet::from([GALAXY]);
    let target = RealmId::Planet(planet);
    for (_, system) in near {
        let held = BTreeSet::from([system]);
        let (rows, _) =
            vd_physics::worldgen::shard_boot_world(UNIVERSE, &config, &held, system, &lineage);
        let Some(row) = rows.iter().find(|r| r.realm == target) else {
            continue;
        };
        let radius_m = match row.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => r,
            _ => panic!("the planet is round"),
        };
        let charter = vd_bins::body_charter(UNIVERSE, &held, &lineage, target).expect("a charter");
        let body = BodyDefinition::from_seed(planet, radius_m, vd_bins::facts_of_charter(&charter))
            .expect("a ladder");
        return (body, charter);
    }
    panic!("the planet is in none of the galaxy's systems");
}

fn vd_terrain_dot(a: [Gf; 3], b: [Gf; 3]) -> Gf {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dir_f(lattice: &MacroLattice, k: usize) -> [Gf; 3] {
    let one = Gf::from_i64(1 << vd_recipe::bend::DIR_BITS);
    lattice
        .direction(k as u32)
        .map(|c| Gf::from_i64(c.raw()) / one)
}

fn shade(m: f64, wet: bool) -> [f64; 3] {
    if wet {
        let t = (-m / 6_000.0).clamp(0.0, 1.0);
        return [40.0 - 25.0 * t, 95.0 - 60.0 * t, 150.0 - 70.0 * t];
    }
    let stops = [
        (0.0, [92.0, 138.0, 78.0]),
        (600.0, [150.0, 160.0, 96.0]),
        (1_800.0, [160.0, 126.0, 88.0]),
        (3_500.0, [130.0, 110.0, 100.0]),
        (6_000.0, [235.0, 235.0, 235.0]),
    ];
    let m = m.max(0.0);
    for w in stops.windows(2) {
        let ((h0, c0), (h1, c1)) = (w[0], w[1]);
        if m <= h1 {
            let t = (m - h0) / (h1 - h0);
            return [0, 1, 2].map(|i| c0[i] + (c1[i] - c0[i]) * t);
        }
    }
    stops[stops.len() - 1].1
}

/// One orthographic view of a land: centred on `centre`, `px` square, each node painted where its own direction projects
/// (no inverse lookup); each law's boundary nodes (within half a node of an edge) in black, the belts' wedge nodes tinted
/// red.
fn view(
    lattice: &MacroLattice,
    land: &Land,
    belts: &Belts,
    centre: [f64; 3],
    px: u32,
    path: &Path,
) {
    let c = vd_seed::bend::normalize(centre);
    let helper = if c[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let east = vd_seed::bend::normalize(cross(helper, c));
    let north = cross(c, east);
    let sea = land.sea_z.unwrap_or(0);
    let half_node = lattice.node_m() * 0.5;
    let mut img = image::RgbImage::from_pixel(px, px, image::Rgb([8, 8, 12]));
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    for k in 0..lattice.node_count() {
        let d = lattice.direction(k as u32).map(|x| x.raw() as f64 / one);
        let w = dot(d, c);
        if w <= 0.0 {
            continue;
        }
        let (u, v) = (dot(d, east), dot(d, north));
        let x = ((u + 1.0) * 0.5 * f64::from(px)) as i64;
        let y = ((1.0 - v) * 0.5 * f64::from(px)) as i64;
        let m = f64::from(land.z[k] - sea) / f64::from(Z_STEPS_PER_M);
        let wet = land.sea_z.is_some_and(|s| land.z[k] < s);
        let mut rgb = shade(m, wet);
        if belts.total[k] > 0 {
            rgb = [rgb[0] * 0.55 + 110.0, rgb[1] * 0.55, rgb[2] * 0.55];
        }
        if f64::from(land.boundary_m[k]) < half_node {
            rgb = [10.0, 10.0, 10.0];
        }
        // A light from the north-west on the sphere itself, so the disc reads as a globe.
        let light = (0.55 + 0.45 * (w * 0.8 + (v - u) * 0.3)).clamp(0.35, 1.0);
        let pix = image::Rgb(rgb.map(|c| (c * light).clamp(0.0, 255.0) as u8));
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let (xx, yy) = (x + dx, y + dy);
            if (0..i64::from(px)).contains(&xx) && (0..i64::from(px)).contains(&yy) {
                img.put_pixel(xx as u32, yy as u32, pix);
            }
        }
    }
    img.save(path).expect("the map writes");
}

fn land_share(land: &Land) -> f64 {
    match land.sea_z {
        Some(s) => land.z.iter().filter(|&&z| z >= s).count() as f64 / land.z.len() as f64,
        None => 1.0,
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = Path::new(args.first().expect("OUT_DIR"));
    std::fs::create_dir_all(out).expect("the folder");
    let (body, words) = match args.get(1) {
        Some(p) => {
            let planet: u64 = p.parse().expect("a planet seed");
            let (body, charter) = find(planet);
            let words = vd_bins::solve_words_of(&charter);
            (body, words)
        }
        None => (
            vd_terrain::home::home_planet(),
            vd_terrain::home::home_solve_words(),
        ),
    };
    let lattice = MacroLattice::of(&body).expect("a lattice");
    let cores = vd_terrain::par::Cores(
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
    );
    let n = lattice.node_count();
    let radius = body.ladder().radius_m();
    println!(
        "{} nodes of {:.0} m on a radius of {:.0} km",
        n,
        lattice.node_m(),
        radius / 1e3
    );
    // `VD_B238_CURVES_ONLY=1`: the bent edges' readings alone (no land solved).
    if std::env::var("VD_B238_CURVES_ONLY").is_ok_and(|v| v == "1") {
        let plates = vd_terrain::land::draw_plates(
            body.seed(),
            vd_terrain::land::plate_count(radius, words.land().elastic_thickness_m),
        );
        let shaped = PlateEdges::shaped(&plates, body.seed(), radius);
        let (mut stairs, mut arcs, mut exits) = (0usize, 0usize, 0usize);
        for c in shaped.curves.iter().flatten() {
            let kind = match c.rule {
                vd_terrain::land::curves::SideRule::Bins { .. } => {
                    stairs += 1;
                    "staircase"
                }
                vd_terrain::land::curves::SideRule::Circle { .. } => {
                    arcs += 1;
                    "arc"
                }
            };
            exits += c.exits();
            let per: Vec<usize> = (0..c.pieces.len())
                .filter(|&k| c.piece_exits(k) > 0)
                .collect();
            println!(
                "  a {kind} of {} pieces; outside its kite at pieces {per:?}",
                c.pieces.len()
            );
        }
        println!("G4/G5: {stairs} staircases, {arcs} arcs; {exits} points outside their kites");
        // The lens's rule (a point changes plate only within its curve's stray of the arc): the nodes the earlier side test
        // flipped outside it — islands no curve made.
        let n = lattice.node_count();
        let (mut islands, mut lens) = (0usize, 0usize);
        for k in 0..n {
            let d = dir_f(&lattice, k);
            let site = (0..plates.len())
                .max_by(|&a, &b| {
                    let (da, db) = (
                        vd_terrain_dot(d, plates[a].site),
                        vd_terrain_dot(d, plates[b].site),
                    );
                    da.partial_cmp(&db)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(b.cmp(&a))
                })
                .unwrap_or(0);
            let mut old = site;
            for &e in &shaped.cells[site] {
                let e = usize::from(e);
                if let Some(c) = &shaped.curves[e]
                    && c.kite(d).is_some()
                {
                    let edge = &shaped.edges[e];
                    old = usize::from(if c.side_b(d) { edge.b } else { edge.a });
                    break;
                }
            }
            let new = shaped.plate_at(&plates, d);
            islands += usize::from(old != new);
            lens += usize::from(new != site);
        }
        println!(
            "the lens's rule: {islands} nodes the earlier side test put on another plate outside any lens; {lens} nodes change plate inside the lenses"
        );
        return;
    }
    // `VD_B238_ONLY=<label>`: that one law's land and belts, their digest printed (the plates' table's speed work: the same
    // bytes before and after).
    let only = std::env::var("VD_B238_ONLY").ok();
    let mut lands = Vec::new();
    for (label, law) in [
        ("bisector", PlateLaw::Bisector),
        ("edges", PlateLaw::Edges),
        ("spread", PlateLaw::EdgesSpread),
        ("shaped", PlateLaw::Shaped),
    ] {
        if only.as_deref().is_some_and(|o| o != label) {
            continue;
        }
        let t = std::time::Instant::now();
        let land = initial_land_by(&body, &lattice, &words.land(), cores, None, law);
        let land_s = t.elapsed().as_secs_f64();
        let belts = belts_by(&body, &lattice, &words, &land, words.age_yr, law, cores);
        println!(
            "{label}: the land in {land_s:.1} s; land {:.2} % of the nodes, the sea at {:?} m, the freeboard factor {:.5}; \
             belts on {} nodes ({} collision, {} Andean, {} on a plateau), {:.3e} / {:.3e} m³ (collision / Andean), \
             the turnover {:.0} Myr",
            100.0 * land_share(&land),
            land.sea_z.map(|s| f64::from(s) / f64::from(Z_STEPS_PER_M)),
            land.freeboard_factor.to_f64(),
            belts.report.nodes,
            belts.report.collision_nodes,
            belts.report.andean_nodes,
            belts.report.plateau_nodes,
            belts.report.volume_m3[0] as f64,
            belts.report.volume_m3[1] as f64,
            belts.report.t_m_yr as f64 / 1e6
        );
        if only.is_some() {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&land.z, &mut h);
            std::hash::Hash::hash(&land.uplift, &mut h);
            std::hash::Hash::hash(&land.crust, &mut h);
            std::hash::Hash::hash(&land.plate, &mut h);
            std::hash::Hash::hash(&land.boundary_m, &mut h);
            std::hash::Hash::hash(&land.kind, &mut h);
            std::hash::Hash::hash(&belts.total, &mut h);
            std::hash::Hash::hash(&belts.kind, &mut h);
            println!(
                "DIGEST {label}: {:016x} (land {land_s:.1} s)",
                std::hash::Hasher::finish(&h)
            );
            return;
        }
        lands.push((label, land, belts));
    }
    let (old, new) = (&lands[0].1, &lands[1].1);
    let plates = &old.plates;
    let table = PlateEdges::of(plates);
    // G4 and G5: the bent edges, and how many of their pieces' ends and middles leave their kite.
    {
        let shaped = PlateEdges::shaped(plates, body.seed(), radius);
        let (mut stairs, mut arcs, mut pieces, mut exits) = (0usize, 0usize, 0usize, 0usize);
        for c in shaped.curves.iter().flatten() {
            match c.rule {
                vd_terrain::land::curves::SideRule::Bins { .. } => stairs += 1,
                vd_terrain::land::curves::SideRule::Circle { .. } => arcs += 1,
            }
            pieces += c.pieces.len();
            exits += c.exits();
            if c.exits() > 0 {
                let kind = match c.rule {
                    vd_terrain::land::curves::SideRule::Bins { .. } => "staircase",
                    vd_terrain::land::curves::SideRule::Circle { .. } => "arc",
                };
                let per: Vec<usize> = (0..c.pieces.len())
                    .filter(|&k| c.piece_exits(k) > 0)
                    .collect();
                println!(
                    "  exits: a {kind} of {} pieces leaves its kite at pieces {per:?}",
                    c.pieces.len()
                );
            }
        }
        println!(
            "G4/G5: {stairs} edges hold a ridge–transform staircase and {arcs} a trench arc of {} ({pieces} pieces); {exits} \
             of the pieces' ends and middles stand outside their kite",
            shaped.edges.len()
        );
    }
    println!(
        "{} plates, {} edges ({} with arcs)",
        plates.len(),
        table.edges.len(),
        table.edges.iter().filter(|e| e.arc.is_some()).count()
    );
    // G2: the plate across each node's boundary under the two readings.
    let (mut other_differs, mut near_differs, mut nearer) = (0usize, 0usize, 0usize);
    let reach_m = 300_000.0;
    for k in 0..n {
        let d = dir_f(&lattice, k);
        let a = boundary_of(plates, d);
        let b = table.nearest(plates, d);
        if a.other != b.other {
            other_differs += 1;
            if f64::from(b.sine.to_f64() * radius) < reach_m {
                near_differs += 1;
            }
        }
        if b.sine < a.sine {
            nearer += 1;
        }
    }
    println!(
        "G2: {other_differs} nodes ({:.2} %) read another plate across their boundary, {near_differs} of them within {:.0} km \
         of it; {nearer} nodes stand nearer their boundary than the bisector of the second-nearest site said",
        100.0 * other_differs as f64 / n as f64,
        reach_m / 1e3
    );
    // The boundary nodes by kind (within one node of an edge).
    for (label, land, _) in &lands {
        let mut by_kind = [0usize; 4];
        for k in 0..n {
            if f64::from(land.boundary_m[k]) < lattice.node_m() {
                by_kind[usize::from(land.kind[k])] += 1;
            }
        }
        println!(
            "{label}: the boundary nodes by kind — convergent {}, divergent {}, transform {}",
            by_kind[1], by_kind[2], by_kind[3]
        );
    }
    // G1: each edge's kinds along its length (the normal share of the motion at 64 points along its arc).
    let mut changing = 0usize;
    let mut slide = 0usize;
    let mut total = 0usize;
    for e in &table.edges {
        let Some(arc) = &e.arc else {
            continue;
        };
        let (mut closes, mut opens) = (0usize, 0usize);
        let [v0, v1] = arc.ends;
        let m = arc.inside;
        for s in 0..64 {
            // Along the arc v0 → m → v1, by two straight halves projected back onto the sphere.
            let t = (f64::from(s) + 0.5) / 64.0;
            let (p, q, f) = if t < 0.5 {
                (v0, m, t * 2.0)
            } else {
                (m, v1, t * 2.0 - 1.0)
            };
            let x = [0, 1, 2].map(|i| p[i].to_f64() * (1.0 - f) + q[i].to_f64() * f);
            let len = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
            let pt = x.map(|c| Gf::from_f64(c / len));
            let i = usize::from(e.a);
            let j = usize::from(e.b);
            let dv = {
                let a = table.velocity(j, pt);
                let b = table.velocity(i, pt);
                [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
            };
            let rate = (dv[0] * e.normal[0] + dv[1] * e.normal[1] + dv[2] * e.normal[2]).to_f64();
            let speed = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
                .sqrt()
                .to_f64();
            total += 1;
            if speed > 0.0 && rate.abs() < 0.1 * speed {
                slide += 1;
            }
            if rate < 0.0 {
                closes += 1;
            } else {
                opens += 1;
            }
        }
        if (closes > 0) & (opens > 0) {
            changing += 1;
        }
    }
    println!(
        "G1: {changing} of {} edges both close and open along their length; {:.1} % of the edges' length slides within the \
         old transform band (|normal| < 0.1 |Δv|)",
        table.edges.iter().filter(|e| e.arc.is_some()).count(),
        100.0 * slide as f64 / total.max(1) as f64
    );
    // The wedges' reach: the new belts' nodes whose wedge stands farther than a node past their nearest edge (a wedge from
    // another edge of their cell), and how far the wedges reach from their edge.
    {
        let new_belts = &lands[2].2;
        let (mut other_edge, mut far) = (0usize, Vec::new());
        for w in &new_belts.wedge {
            let k = w.node as usize;
            let nearest = table.nearest(plates, dir_f(&lattice, k));
            let to_edge = nearest.sine.to_f64() * radius;
            if w.dist_m.to_f64() > to_edge + lattice.node_m() {
                other_edge += 1;
            }
            far.push(w.dist_m.to_f64());
        }
        far.sort_by(f64::total_cmp);
        let q = |p: f64| {
            far.get(((far.len().max(1) - 1) as f64 * p) as usize)
                .copied()
                .unwrap_or(0.0)
                / 1e3
        };
        println!(
            "the spread wedges: {} nodes, {other_edge} of them from an edge other than their nearest; the wedge's distance from \
             its edge (or coast) at the 50th / 90th / 99th / 100th percentile {:.0} / {:.0} / {:.0} / {:.0} km",
            new_belts.wedge.len(),
            q(0.5),
            q(0.9),
            q(0.99),
            q(1.0)
        );
        let old_belts = &lands[0].2;
        let mut far: Vec<f64> = old_belts.wedge.iter().map(|w| w.dist_m.to_f64()).collect();
        far.sort_by(f64::total_cmp);
        let q = |p: f64| {
            far.get(((far.len().max(1) - 1) as f64 * p) as usize)
                .copied()
                .unwrap_or(0.0)
                / 1e3
        };
        println!(
            "today's wedges: {} nodes; the distance at the 50th / 90th / 99th / 100th percentile {:.0} / {:.0} / {:.0} / {:.0} km",
            old_belts.wedge.len(),
            q(0.5),
            q(0.9),
            q(0.99),
            q(1.0)
        );
    }
    // ★ THE BELTS' STEPS INSIDE A PLATE: neighbouring nodes of one plate whose belts' rise differs by more than a kilometre
    // (a wedge cut along a line that is no plate boundary — today's second-nearest switch, or a medial axis), each law's.
    for (label, land, belts) in &lands {
        let (mut steps, mut nodes) = (0usize, std::collections::BTreeSet::new());
        let km = 1_000 * i64::from(Z_STEPS_PER_M);
        for k in 0..n {
            for (m, (di, dj)) in lattice
                .neighbours(k as u32)
                .into_iter()
                .zip(vd_terrain::macro_lattice::STENCIL)
            {
                if (m == vd_terrain::macro_lattice::NO_NODE)
                    | ((di != 0) & (dj != 0))
                    | (m as usize <= k)
                {
                    continue;
                }
                let m = m as usize;
                if land.plate[k] == land.plate[m] && (belts.total[k] - belts.total[m]).abs() > km {
                    steps += 1;
                    nodes.insert(k);
                }
            }
        }
        println!(
            "{label}: {steps} steps of over a kilometre in the belts' rise between neighbouring nodes of one plate ({} nodes)",
            nodes.len()
        );
    }
    let moved = old.z.iter().zip(&new.z).filter(|(a, b)| a != b).count();
    let crust_moved = old
        .crust
        .iter()
        .zip(&new.crust)
        .filter(|(a, b)| a != b)
        .count();
    let uplift_moved = old
        .uplift
        .iter()
        .zip(&new.uplift)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "the law moves {moved} first heights, {crust_moved} crust words and {uplift_moved} uplifts of {n} nodes"
    );
    // The maps: the six face centres and two oblique views.
    let views: [[f64; 3]; 8] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, -1.0],
    ];
    for (label, land, belts) in &lands {
        for (v, c) in views.iter().enumerate() {
            let path = out.join(format!("{label}_v{v}.png"));
            view(&lattice, land, belts, *c, 1024, &path);
        }
    }
    println!("the maps in {}", out.display());
    let _ = Kind::None;
}
