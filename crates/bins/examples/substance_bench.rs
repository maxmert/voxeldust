//! ★ THE SUBSTANCE LAWS AS SHARE MAPS AT NODE SCALE (the surface design `docs/investigation/2026-11-02/surface_design.md`
//! §3.1–§3.2, step L1's first slice; rulings B176–B180). A READ-ONLY DIAGNOSTIC: it reads a stored world (`.art`, written by
//! `planet_stand store-get`) and the body's charter as its shard reads them, and prints and draws what the published laws
//! give on the 8 km rows. No world change, nothing the game reads, no data crossing.
//!
//! ★ THE LAWS ARE THE GENERATOR'S ONE FUNCTION (`vd_terrain::substance::node`, the owner's choice after B180: *"Node laws
//! on both hosts first"*): every law, constant and source is stated there; this bench reads the module and prints its
//! census and maps. Two waters (`docs/investigation/2026-11-03/substance_node_draw.md`): the LAW'S WATER summed over every
//! row (`exact`, the shard's and this bench's — L1a's census) and the law's water RECOVERED from each row's own budget
//! water (`row`, the default: what every host reads in the game, since a client holds only the tiles under its eye); the
//! census reads the one asked, and the two are compared node by node. Since L1a (`substance_bench_L1a.md`): the rise reads
//! the rock's erodibility (B180 item 1), and the playa is the closed basin's FLOOR — the land pit and the flats that drain
//! to it across flats (a flat whose water goes on downhill to a closed basin is no longer its floor).
//!
//! **THE MODE.**
//! - `body PLANET WORLD.art OUT_DIR TAG [MAP_W] [row|exact]`: the census (stdout) and the even longitude–latitude maps
//!   `OUT_DIR/TAG_{material,soil,rock,weathering,alpha,rise}.png` (MAP_W pixels wide, 1 440 by default). The legends: `material`
//!   the seventeen [`PALETTE`] colours (printed with no arguments); `soil` 1 cm … 10 m on a log ramp, near-black no soil;
//!   `rock` green soil-mantled, orange patchy, light grey rock-dominated, magenta playa, cyan ice, dark grey regolith;
//!   `weathering` and `alpha` 0 … 1; `rise` U 10⁻⁵ … 10 mm/yr on a log ramp, white the threshold, dark red a flat, red a
//!   sink; the water blue-grey, grey no reading. A material's ties go to the lower index.
//!
//! `cargo run --release -p vd-bins --example substance_bench -- body 4030111653607004909 home.art /tmp/sub home`
//!
//! **Example.** On the home planet (generator 28) the land's 99th-percentile node rises at about 0.4 mm a year by the joint
//! law read backwards — five times Heimsath's `P₀` — so it reads rock-dominated; the median node at 0.001 mm a year carries
//! the law's steady soil of 1.9 m. The desert world has no water, so every law that makes soil is silent and it reads bare
//! rock of its provinces; the home moon has no air, so it reads regolith whose depth the generator's crater sizes cannot
//! give.

use std::collections::BTreeSet;
use std::path::Path;

use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_SYSTEM};
use vd_terrain::BodyDefinition;
use vd_terrain::Gf;
use vd_terrain::artifact::DRY_M;
use vd_terrain::macro_lattice::NO_NODE;
use vd_terrain::strata::Province;
use vd_terrain::substance::{
    Context, Ground, MATERIALS, Material, P0_M_YR, ROCK_MATERIALS, Rise, SHARE_ONE, SubstanceWords,
    is_lake, is_sea, law_water, rain_mm_yr, receiver, soil_depth_m, temperature_k,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// Today's per-pixel rock rule (`surface::SOIL_CRITICAL_SLOPE`, Roering 1999's 1.25), read on the node's slope as a reading.
const TODAY_SC: f64 = vd_terrain::surface::SOIL_CRITICAL_SLOPE;

// ---- THE MATERIALS (the surface design §6.1; `vd_terrain::substance::Material`, the manifest's kinds) --------------------

const PALETTE: [[u8; 3]; MATERIALS] = [
    [45, 45, 50],
    [205, 175, 165],
    [205, 140, 75],
    [228, 226, 205],
    [95, 105, 125],
    [150, 110, 165],
    [175, 175, 120],
    [125, 155, 70],
    [105, 70, 40],
    [185, 60, 40],
    [128, 128, 128],
    [80, 125, 115],
    [240, 220, 150],
    [255, 235, 250],
    [250, 250, 250],
    [112, 108, 98],
    [165, 230, 255],
];
const SEA_RGB: [u8; 3] = [72, 92, 122];
const LAKE_RGB: [u8; 3] = [110, 150, 210];
const NONE_RGB: [u8; 3] = [60, 60, 60];
const M_PATCHY: usize = Material::WeatheredRockFace as usize;
const M_SALT: usize = Material::Salt as usize;
const M_REGOLITH: usize = Material::Regolith as usize;
const M_ICE: usize = Material::GlacierIce as usize;

/// One land node's laws, as the census reads them (the module's [`vd_terrain::substance::Node`] in plain floats).
#[derive(Clone, Copy)]
struct Node {
    rise: Rise,
    /// U, m/yr (zero where unread).
    u: f64,
    /// α, or NaN where no air.
    alpha: f64,
    /// The weathering degree, or NaN where the law does not run.
    degree: f64,
    /// The soil depth, m, or NaN where the soil law does not run.
    soil_m: f64,
    /// The shares, by material.
    share: [f64; MATERIALS],
}

impl Node {
    fn of(n: &vd_terrain::substance::Node) -> Node {
        let f = |v: Option<Gf>| v.map_or(f64::NAN, Gf::to_f64);
        Node {
            rise: n.rise,
            u: n.u_m_yr.to_f64(),
            alpha: f(n.alpha),
            degree: f(n.degree),
            soil_m: f(n.soil_m),
            share: n.shares.map(|s| f64::from(s) / f64::from(SHARE_ONE)),
        }
    }

    /// The dominant material (ties to the lower index).
    fn dominant(&self) -> usize {
        let mut best = 0;
        for m in 1..MATERIALS {
            if self.share[m] > self.share[best] + 1e-12 {
                best = m;
            }
        }
        best
    }
}

/// The planet's body, charter and system, found among the systems nearest home (`planet_stand`'s own search).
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

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn ramp(t: f64) -> [u8; 3] {
    // An inferno-like ramp, near black → purple → red → orange → pale yellow (apart from the water's blue-greys).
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

#[allow(
    clippy::too_many_lines,
    reason = "one body's laws in their order, then its census and its maps"
)]
fn body(planet: u64, art: &str, out: &Path, tag: &str, map_w: u32, exact: bool) {
    std::fs::create_dir_all(out).expect("the output folder");
    let (body, charter) = find(planet);
    let words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let a = vd_bins::artifact_file::read(art).expect("the world reads");
    let n = lattice.node_count();
    assert_eq!(a.rows.len(), n, "the world is this body's");
    let age_yr = words.age_yr as f64;
    let has_air = words.has_air();
    let rain: Vec<f64> = a.rows.iter().map(|r| rain_mm_yr(*r).to_f64()).collect();
    println!(
        "Planet({planet}) [{tag}]: radius {:.0} km, gravity {:.2} m/s², {n} nodes ({} an edge), age {:.2} Gyr, air {} \
         (p {:?} Pa), water {} km³, the sea {} m",
        body.radius_m() / 1_000.0,
        f64::from(charter.gravity_mm_s2) / 1_000.0,
        lattice.edge,
        age_yr / 1.0e9,
        has_air,
        words.p_surf_pa,
        words.water_km3,
        if a.sea_m == DRY_M {
            "none".to_string()
        } else {
            a.sea_m.to_string()
        }
    );
    let sea = |i: usize| is_sea(a.rows[i]);
    let lake = |i: usize| is_lake(a.rows[i]);
    let land = |i: usize| !sea(i) && !lake(i);
    let recv: Vec<u32> = (0..n as u32)
        .map(|i| receiver(&lattice, i, a.rows[i as usize]))
        .collect();
    let area: Vec<f64> = (0..n as u32).map(|i| lattice.area_m2(i) as f64).collect();
    // ★ Q, the joint law's water over every row (the module's `law_water`, Kahn's order): the exact sum the shard holds.
    let (q_exact, cycled) = law_water(&lattice, &a.rows);
    // The roots of the rows' own drainage, for the census's closed-basin share (a reading; the playa is the module's).
    let mut indeg = vec![0u32; n];
    for &r in &recv {
        if r != NO_NODE {
            indeg[r as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n as u32).filter(|&i| indeg[i as usize] == 0).collect();
    let mut k = 0;
    while k < order.len() {
        let r = recv[order[k] as usize];
        if r != NO_NODE {
            indeg[r as usize] -= 1;
            if indeg[r as usize] == 0 {
                order.push(r);
            }
        }
        k += 1;
    }
    let mut root = vec![NO_NODE; n];
    for &i in order.iter().rev() {
        let r = recv[i as usize];
        root[i as usize] = if r == NO_NODE { i } else { root[r as usize] };
    }
    // ★ THE LAWS: the module's one function, with the law's water summed over every row (`exact`) or recovered from each
    // row's own budget water (`row`, what every host reads in the game); the census and the maps read `mode`, and the two
    // are compared node by node.
    let ctx = Context {
        lattice: &lattice,
        rows: &a,
        sea_m: a.sea_m,
        words: SubstanceWords::of(&words),
    };
    let land_node =
        |i: usize, water: Option<Gf>| match vd_terrain::substance::node(&ctx, i as u32, water) {
            Some(Ground::Land(nd)) => Some(nd),
            _ => None,
        };
    let mut nodes: Vec<Option<Node>> = vec![None; n];
    let mut other: Vec<Option<Node>> = vec![None; n];
    let mut q_ratio: Vec<f64> = Vec::new();
    let mut today_rock = 0.0;
    for i in 0..n {
        if !land(i) {
            continue;
        }
        let ex = land_node(i, Some(q_exact[i])).expect("every row is held");
        let rw = land_node(i, None).expect("every row is held");
        let (mine, theirs) = if exact { (ex, rw) } else { (rw, ex) };
        nodes[i] = Some(Node::of(&mine));
        other[i] = Some(Node::of(&theirs));
        let q_row = vd_terrain::substance::law_water_of_row(a.rows[i]).to_f64();
        if q_exact[i].to_f64() > 0.0 && q_row > 0.0 {
            q_ratio.push(q_row / q_exact[i].to_f64());
        }
        let r = recv[i];
        if r != NO_NODE {
            let base = {
                let rr = a.rows[r as usize];
                let z = f64::from(rr.z_m);
                if is_sea(rr) && a.sea_m != DRY_M {
                    z.max(f64::from(a.sea_m))
                } else if is_lake(rr) && rr.water_m != DRY_M {
                    z.max(f64::from(rr.water_m))
                } else {
                    z
                }
            };
            let s =
                (f64::from(a.rows[i].z_m) - base) / f64::from(lattice.chord_m(i as u32, r).max(1));
            if s > 0.0 {
                today_rock += (s / TODAY_SC).powi(2).min(1.0) * area[i];
            }
        }
    }
    // ---- THE CENSUS ----
    let land_area: f64 = (0..n).filter(|&i| land(i)).map(|i| area[i]).sum();
    let total: f64 = area.iter().sum();
    let water_area: f64 = (0..n).filter(|&i| lake(i)).map(|i| area[i]).sum();
    println!(
        "  land {:.1} % of the globe ({:.2} M km²), lakes {:.2} %, the sea {:.1} %; {} nodes in a receiver cycle",
        100.0 * land_area / total,
        land_area / 1.0e12,
        (100.0 * water_area / total).max(0.0),
        (100.0 * (total - land_area - water_area) / total).max(0.0),
        cycled
    );
    if land_area <= 0.0 {
        return;
    }
    let lshare = |f: &dyn Fn(&Node) -> bool| -> f64 {
        100.0
            * (0..n)
                .filter_map(|i| nodes[i].as_ref().map(|x| (i, x)))
                .filter(|(_, x)| f(x))
                .map(|(i, _)| area[i])
                .sum::<f64>()
            / land_area
    };
    println!("  U, the joint law read backwards (share of the land's area):");
    for (name, r) in [
        ("read (0 < S < tan 35°, Q > 0)", Rise::Read),
        ("UNDEFINED: sink (no receiver)", Rise::Sink),
        ("UNDEFINED: flat (S ≤ 0 to the receiver's base)", Rise::Flat),
        ("threshold: S ≥ tan 35° (rock)", Rise::Steep),
        ("UNDEFINED: no water (Q = 0)", Rise::Dry),
    ] {
        let v = lshare(&|x| x.rise == r);
        if v > 0.0 {
            println!("    {name:<48} {v:>6.2} %");
        }
    }
    let mut us: Vec<f64> = nodes
        .iter()
        .flatten()
        .filter(|x| x.rise == Rise::Read)
        .map(|x| x.u * 1_000.0)
        .collect();
    if !us.is_empty() {
        let (p10, p50, p90, p99) = (
            pct(&mut us, 0.1),
            pct(&mut us, 0.5),
            pct(&mut us, 0.9),
            pct(&mut us, 0.99),
        );
        println!(
            "    U where read, mm/yr: p10 {p10:.2e}  p50 {p50:.2e}  p90 {p90:.2e}  p99 {p99:.2e} (P₀ {:.3})",
            P0_M_YR * 1_000.0
        );
        // The fine level's form (`fine/l2.rs` `flow`) omits the rock's erodibility over the basement's (B180 item 1 registers
        // the omission): U without it, a reading.
        let mut um: Vec<f64> = (0..n)
            .filter_map(|i| nodes[i].as_ref().map(|x| (i, x)))
            .filter(|(_, x)| x.rise == Rise::Read)
            .map(|(i, x)| {
                let pr = Province::from_code(a.rows[i].province)
                    .unwrap_or(Province::CrystallineBasement);
                let b = Province::CrystallineBasement.erodibility_q8();
                x.u * 1_000.0 * f64::from(b) / f64::from(pr.erodibility_q8())
            })
            .collect();
        println!(
            "    U without the erodibility share (the fine level's form, a reading): p10 {:.2e}  p50 {:.2e}  p90 {:.2e}",
            pct(&mut um, 0.1),
            pct(&mut um, 0.5),
            pct(&mut um, 0.9)
        );
        let classes = [
            ("E/P₀ < 0.01", 0.0, 0.01),
            ("0.01–0.1", 0.01, 0.1),
            ("0.1–1 (soil-mantled)", 0.1, 1.0),
            ("1–2 (patchy)", 1.0, 2.0),
            ("≥ 2 (rock-dominated)", 2.0, f64::INFINITY),
        ];
        let line: Vec<String> = classes
            .iter()
            .map(|(nm, lo, hi)| {
                let v = lshare(&|x| {
                    x.rise == Rise::Read && {
                        let e = x.u / P0_M_YR;
                        e >= *lo && e < *hi
                    }
                });
                format!("{nm} {v:.2} %")
            })
            .collect();
        println!("    E/P₀ where read (land share): {}", line.join(", "));
    }
    // The law's water against the budget's (the row's discharge: the runoff over the water's own receivers, mm·m²/yr): a
    // check of the units and the tree, never an input.
    let mut ratio_q: Vec<f64> = (0..n)
        .filter(|&i| land(i) && q_exact[i].to_f64() > 0.0)
        .map(|i| {
            vd_terrain::fine::l1::decode_class(a.rows[i].discharge_log, 2) as f64
                / 1_000.0
                / q_exact[i].to_f64()
        })
        .collect();
    if !ratio_q.is_empty() {
        println!(
            "    the budget's water (the row's discharge) over the law's (rain × area): p10 {:.2}  p50 {:.2}  p90 {:.2}",
            pct(&mut ratio_q.clone(), 0.1),
            pct(&mut ratio_q.clone(), 0.5),
            pct(&mut ratio_q, 0.9)
        );
    }
    let frozen: f64 = (0..n)
        .filter(|&i| land(i) && temperature_k(a.rows[i]).to_f64() < 273.15)
        .map(|i| area[i])
        .sum();
    println!(
        "  the land under an annual mean of 0 °C: {:.1} % (West's fit holds no frozen catchment: there an extrapolation)",
        (100.0 * frozen / land_area).max(0.0)
    );
    // N2.
    if has_air {
        let mut al: Vec<f64> = nodes
            .iter()
            .flatten()
            .map(|x| x.alpha)
            .filter(|v| v.is_finite())
            .collect();
        let bound_wet = (0..n)
            .filter(|&i| land(i) && a.rows[i].aridity == 0 && rain[i] > 0.0)
            .map(|i| area[i])
            .sum::<f64>();
        let bound_dry = (0..n)
            .filter(|&i| land(i) && (a.rows[i].aridity == 255 || rain[i] <= 0.0))
            .map(|i| area[i])
            .sum::<f64>();
        println!(
            "  N2 α = AET/PET (annual bucket): p10 {:.2}  p50 {:.2}  p90 {:.2}; α < 0.65 (Earth's drylands' line) {:.1} % of the \
             land; at the axis' wet end (PET ≤ P/2, α = 1 exact) {:.1} %, at its dry end (α ≤ 0.05, a bound) {:.1} %",
            pct(&mut al.clone(), 0.1),
            pct(&mut al.clone(), 0.5),
            pct(&mut al, 0.9),
            lshare(&|x| x.alpha < 0.65),
            (100.0 * bound_wet / land_area).max(0.0),
            (100.0 * bound_dry / land_area).max(0.0)
        );
    }
    // N3.
    let mut dg: Vec<f64> = nodes
        .iter()
        .flatten()
        .map(|x| x.degree)
        .filter(|v| v.is_finite())
        .collect();
    if !dg.is_empty() {
        println!(
            "  N3 the weathering degree W/(χ·ε): p10 {:.2}  p50 {:.2}  p90 {:.2}; at its transport limit (1) {:.1} % of the land \
             (of which U unread, ε → 0: {:.1} %); kinetic (< 0.25) {:.1} %",
            pct(&mut dg.clone(), 0.1),
            pct(&mut dg.clone(), 0.5),
            pct(&mut dg, 0.9),
            lshare(&|x| x.degree >= 1.0),
            lshare(&|x| x.degree >= 1.0 && matches!(x.rise, Rise::Flat | Rise::Sink)),
            lshare(&|x| x.degree < 0.25)
        );
    }
    // S1.
    let mut hs: Vec<f64> = nodes
        .iter()
        .flatten()
        .map(|x| x.soil_m)
        .filter(|v| v.is_finite())
        .collect();
    if !hs.is_empty() {
        let mut read: Vec<f64> = nodes
            .iter()
            .flatten()
            .filter(|x| x.rise == Rise::Read && x.soil_m.is_finite())
            .map(|x| x.soil_m)
            .collect();
        println!(
            "  S1 soil depth (t = the body's age, B179 Q1's interim), m: p10 {:.2}  p25 {:.2}  p50 {:.2}  p75 {:.2}  p90 {:.2}  p99 \
             {:.2}; where U is read: p50 {:.2}; the E → 0 limit (flats, sinks) {:.2} m",
            pct(&mut hs.clone(), 0.1),
            pct(&mut hs.clone(), 0.25),
            pct(&mut hs.clone(), 0.5),
            pct(&mut hs.clone(), 0.75),
            pct(&mut hs.clone(), 0.9),
            pct(&mut hs, 0.99),
            pct(&mut read, 0.5),
            soil_depth_m(Gf::ZERO, Gf::from_f64(age_yr)).to_f64()
        );
        for t in [1.0e6, 1.0e7, 1.0e8, 1.0e9] {
            print!(
                "    the E → 0 limit at t = {:.0} Myr: {:.2} m;",
                t / 1.0e6,
                soil_depth_m(Gf::ZERO, Gf::from_f64(t)).to_f64()
            );
        }
        println!();
        println!(
            "    soil classes: none (0) {:.1} %, < 0.1 m {:.1} %, 0.1–0.5 {:.1} %, 0.5–1 {:.1} %, 1–2 {:.1} %, 2–5 {:.1} %, ≥ 5 m {:.1} %",
            lshare(&|x| x.soil_m == 0.0),
            lshare(&|x| x.soil_m > 0.0 && x.soil_m < 0.1),
            lshare(&|x| (0.1..0.5).contains(&x.soil_m)),
            lshare(&|x| (0.5..1.0).contains(&x.soil_m)),
            lshare(&|x| (1.0..2.0).contains(&x.soil_m)),
            lshare(&|x| (2.0..5.0).contains(&x.soil_m)),
            lshare(&|x| x.soil_m >= 5.0)
        );
    }
    println!(
        "  S2 against today's rule: (S/1.25)² on the 8 km slope gives {:.4} % of the land rock (a reading: the rule is a pixel's, \
         the 8 km slope is not)",
        100.0 * today_rock / land_area
    );
    // S6: the mean shares and the dominant material.
    let mut mean = [0.0f64; MATERIALS];
    let mut dom = [0.0f64; MATERIALS];
    for i in 0..n {
        if let Some(x) = &nodes[i] {
            for (acc, sh) in mean.iter_mut().zip(x.share) {
                *acc += sh * area[i];
            }
            dom[x.dominant()] += area[i];
        }
    }
    let sum: f64 = mean.iter().sum();
    println!(
        "  S6 the shares over the land (area-weighted mean | dominant), sum {:.6}:",
        sum / land_area
    );
    for m in 0..MATERIALS {
        if mean[m] > 0.0 || dom[m] > 0.0 {
            println!(
                "    {m:>2} {:<36} {:>6.2} % | {:>6.2} %",
                Material::ALL[m].kind_word(),
                100.0 * mean[m] / land_area,
                100.0 * dom[m] / land_area
            );
        }
    }
    let rock_lo: f64 = (0..ROCK_MATERIALS).map(|m| mean[m]).sum::<f64>() / land_area;
    println!(
        "    bare rock {:.2} % (patchy counted as soil) … {:.2} % (patchy counted as rock)",
        100.0 * rock_lo,
        100.0 * (rock_lo + mean[M_PATCHY] / land_area)
    );
    // The provinces under the land (the rock kind's 8 km squares: the outcrop rule C14 is owed).
    let mut prov = [0.0f64; 6];
    for i in 0..n {
        if nodes[i].is_some() {
            prov[usize::from(a.rows[i].province).min(5)] += area[i];
        }
    }
    let names = [
        "basement",
        "folded belt",
        "shelf",
        "rift basalt",
        "deep sediment",
        "(no province)",
    ];
    let line: Vec<String> = (0..6)
        .filter(|&k| prov[k] > 0.0)
        .map(|k| format!("{} {:.1} %", names[k], 100.0 * prov[k] / land_area))
        .collect();
    println!("  the provinces under the land: {}", line.join(", "));
    // N5 readings.
    let sinks = (0..n).filter(|&i| land(i) && recv[i] == NO_NODE).count();
    let closed_area: f64 = (0..n)
        .filter(|&i| land(i) && root[i] != NO_NODE && !sea(root[i] as usize))
        .map(|i| area[i])
        .sum();
    println!(
        "  N5: {sinks} land sinks; the land draining to a closed basin {:.1} % (the playa floor {:.2} %)",
        100.0 * closed_area / land_area,
        100.0 * mean[M_SALT] / land_area
    );
    // ★ THE TWO WATERS COMPARED (the game reads the row's recovery; the shard and this bench hold the exact sum).
    {
        let mut agree = 0.0;
        let mut rock_flip = 0.0;
        let mut l1 = 0.0;
        let mut moved = [[0.0f64; MATERIALS]; MATERIALS];
        for i in 0..n {
            if let (Some(x), Some(y)) = (&nodes[i], &other[i]) {
                let (dx, dy) = (x.dominant(), y.dominant());
                if dx == dy {
                    agree += area[i];
                } else {
                    moved[dy][dx] += area[i];
                }
                let rock = |v: &Node| (0..ROCK_MATERIALS).map(|m| v.share[m]).sum::<f64>();
                if (rock(x) > 0.5) != (rock(y) > 0.5) {
                    rock_flip += area[i];
                }
                l1 += 0.5
                    * x.share
                        .iter()
                        .zip(y.share)
                        .map(|(p, q)| (p - q).abs())
                        .sum::<f64>()
                    * area[i];
            }
        }
        let mut qr = q_ratio.clone();
        println!(
            "  THE TWO WATERS ({} here; the other beside): the row's recovery over the exact sum p10 {:.2}  p50 {:.2}  p90 {:.2}  \
             p99 {:.2}; the same dominant material on {:.2} % of the land, bare rock (over half) on one side only {:.2} %, the shares \
             moved {:.2} % of the land",
            if exact {
                "the exact sum"
            } else {
                "the row's recovery"
            },
            pct(&mut qr.clone(), 0.1),
            pct(&mut qr.clone(), 0.5),
            pct(&mut qr.clone(), 0.9),
            pct(&mut qr, 0.99),
            100.0 * agree / land_area,
            100.0 * rock_flip / land_area,
            100.0 * l1 / land_area
        );
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (from, row) in moved.iter().enumerate() {
            for (to, &v) in row.iter().enumerate() {
                if v > 0.0 {
                    pairs.push((v, from, to));
                }
            }
        }
        pairs.sort_by(|p, q| q.0.total_cmp(&p.0));
        for (v, from, to) in pairs.iter().take(8) {
            println!(
                "    {} → {}: {:.2} % of the land",
                Material::ALL[*from].kind_word(),
                Material::ALL[*to].kind_word(),
                100.0 * v / land_area
            );
        }
    }
    // N6.
    if !has_air {
        let t_gyr = age_yr / 1.0e9;
        let n1 = vd_terrain::craters::NEUKUM_A_PER_KM2
            * ((vd_terrain::craters::NEUKUM_B_PER_GYR * t_gyr).exp() - 1.0)
            + vd_terrain::craters::NEUKUM_C_PER_KM2_GYR * t_gyr;
        let cap = vd_terrain::craters::EMPIRICAL_SATURATION_SHARE
            * vd_terrain::craters::GEOMETRIC_SATURATION_PER_KM2;
        let per_decade = |c: f64| std::f64::consts::FRAC_PI_2 * c * std::f64::consts::LN_10;
        // With N(>D) = c·D⁻² the craters of one decade of size cover (π/2)·c·ln 10 of the surface, whatever the decade, so the
        // overturn diameter (the cover of every crater wider reaching one) is D_max·e^(−2/(π·c)): set by the largest crater.
        let d_ov_m = |c: f64, dmax_m: f64| dmax_m * (-2.0 / (std::f64::consts::PI * c)).exp();
        let floor_m = f64::from(vd_terrain::craters::CRATER_MIN_NODES) * lattice.node_m();
        println!(
            "  N6 the regolith (Shoemaker & Morris 1970's overturn on the generator's production, N(>D) ∝ D^−{}): N(>1 km) \
             {:.3e} /km² produced at {:.2} Gyr against the generator's saturation {:.4} (the density it keeps); the craters of ONE \
             DECADE of size cover {:.1} (produced) / {:.3} (kept) of the surface — the same for every decade, so the overturn \
             diameter is set by the largest crater counted: under the kept density D_ov = {:.0} m with D_max the radius, \
             {:.1} m with D_max the lattice's floor ({:.0} m), {:.2} m with D_max 1 km",
            vd_terrain::craters::SFD_SLOPE,
            n1,
            t_gyr,
            cap,
            per_decade(n1),
            per_decade(cap),
            d_ov_m(cap, body.radius_m()),
            d_ov_m(cap, floor_m),
            floor_m,
            d_ov_m(cap, 1_000.0)
        );
        println!(
            "    ⇒ UNDEFINED under N ∝ D⁻²: the law needs the small craters' steeper branch (B179 Q2's size law); the share is \
             regolith wherever no air screens (the presence by the law), its depth is not given"
        );
    }
    earth_readings();
    // ---- THE MAPS ----
    let h = map_w / 2;
    let node_at = |lat: f64, lon: f64| {
        let d = vd_core::glam::DVec3::new(
            lat.to_radians().cos() * lon.to_radians().cos(),
            lat.to_radians().cos() * lon.to_radians().sin(),
            lat.to_radians().sin(),
        );
        vd_bins::drainage_gates::node_under(&lattice, d) as usize
    };
    let mut maps: Vec<(&str, image::RgbImage)> =
        ["material", "soil", "rock", "weathering", "alpha", "rise"]
            .iter()
            .map(|s| (*s, image::RgbImage::new(map_w, h)))
            .collect();
    for y in 0..h {
        let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
        for x in 0..map_w {
            let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(map_w);
            let i = node_at(lat, lon);
            let water = if sea(i) {
                Some(SEA_RGB)
            } else if lake(i) {
                Some(LAKE_RGB)
            } else {
                None
            };
            let px: [[u8; 3]; 6] = match (water, &nodes[i]) {
                (Some(w), _) => [w; 6],
                (None, None) => [NONE_RGB; 6],
                (None, Some(nd)) => {
                    let m = PALETTE[nd.dominant()];
                    let soil = if nd.soil_m.is_finite() {
                        if nd.soil_m <= 0.0 {
                            [20, 20, 20]
                        } else {
                            // log scale 1 cm … 10 m
                            ramp((nd.soil_m.log10() + 2.0) / 3.0)
                        }
                    } else {
                        NONE_RGB
                    };
                    let rock: f64 = (0..ROCK_MATERIALS).map(|m| nd.share[m]).sum();
                    let rock_px = if nd.share[M_ICE] > 0.0 {
                        PALETTE[M_ICE]
                    } else if nd.share[M_PATCHY] > 0.0 {
                        [235, 140, 40]
                    } else if nd.share[M_SALT] > 0.0 {
                        [220, 90, 200]
                    } else if nd.share[M_REGOLITH] > 0.0 {
                        PALETTE[M_REGOLITH]
                    } else if rock >= 1.0 {
                        [215, 215, 215]
                    } else {
                        [70, 110, 50]
                    };
                    let weath = if nd.degree.is_finite() {
                        ramp(nd.degree)
                    } else {
                        NONE_RGB
                    };
                    let alpha = if nd.alpha.is_finite() {
                        ramp(nd.alpha)
                    } else {
                        NONE_RGB
                    };
                    let rise = match nd.rise {
                        // log scale 1e-5 … 10 mm/yr
                        Rise::Read => ramp(((nd.u * 1_000.0).log10() + 5.0) / 6.0),
                        Rise::Steep => [255, 255, 255],
                        Rise::Flat => [90, 60, 60],
                        Rise::Sink => [150, 40, 40],
                        Rise::Dry => NONE_RGB,
                    };
                    [m, soil, rock_px, weath, alpha, rise]
                }
            };
            for (k, (_, img)) in maps.iter_mut().enumerate() {
                img.put_pixel(x, y, image::Rgb(px[k]));
            }
        }
    }
    for (name, img) in &maps {
        let p = out.join(format!("{tag}_{name}.png"));
        img.save(&p).expect("the map writes");
        println!("  map {}", p.display());
    }
}

/// ★ B220 STEP THREE, THE ROCK BEDS BY HEIGHT ON A WHOLE BODY (`beds PLANET WORLD.art OUT_DIR TAG [MAP_W]`): the body's
/// beds (`vd_terrain::fine::refine::BedLaw`, the generator's: their spacing, how many the land's heights cross, the hard
/// share among them) and, at each land node's mean height, the bed's rock by province against the province's expectation
/// (its four rocks a quarter each, today's drawing) — area-weighted shares; and a geological map `OUT_DIR/TAG_beds.png`
/// (each land node the colour of its mean height's bed rock, the soft beds darker; the water blue-grey).
fn beds(planet: u64, art: &str, out: &Path, tag: &str, map_w: u32) {
    use vd_terrain::fine::refine::BedLaw;
    use vd_terrain::substance::{province_rocks, rock_material};
    std::fs::create_dir_all(out).expect("the output folder");
    let (body, _) = find(planet);
    let lattice = body.macro_lattice().expect("a lattice");
    let a = vd_bins::artifact_file::read(art).expect("the world reads");
    let n = lattice.node_count();
    assert_eq!(a.rows.len(), n, "the world is this body's");
    // The rows' heights stand over the ladder radius, so the law is read with its "sea" there.
    let law = BedLaw::new(&body, 0);
    let seed = body.terrace_at(0).hardness_seed.raw() as u64;
    let spacing = body.bed_spacing_m();
    let land = |i: usize| !is_sea(a.rows[i]) && !is_lake(a.rows[i]);
    let mut z: Vec<f64> = (0..n)
        .filter(|&i| land(i))
        .map(|i| f64::from(a.rows[i].z_m))
        .collect();
    if z.is_empty() {
        println!("Planet({planet}) [{tag}]: no land");
        return;
    }
    let (z1, z99) = (pct(&mut z, 0.01), pct(&mut z, 0.99));
    let (b1, b99) = (
        law.bed_at(Gf::from_f64(z1)).raw(),
        law.bed_at(Gf::from_f64(z99)).raw(),
    );
    let hard = (b1..=b99)
        .filter(|&b| {
            vd_recipe::terrace::bed_hardness(seed, vd_recipe::gi::Gi::new(b))
                > vd_recipe::gi::Gi::ZERO
        })
        .count();
    println!(
        "Planet({planet}) [{tag}]: beds {spacing:.1} m apart; the land's nodes 1st–99th {z1:.0}–{z99:.0} m over the ladder \
         radius cross beds {b1}–{b99} ({} beds), {hard} of them hard ({:.0} %)",
        b99 - b1 + 1,
        100.0 * hard as f64 / (b99 - b1 + 1) as f64
    );
    // By province: its land share, and the rock at its nodes' mean heights against its expectation.
    let names = ["basalt", "granite", "sandstone", "limestone", "shale"];
    let mut area_by = [0.0f64; 5];
    let mut by_bed = [[0.0f64; ROCK_MATERIALS]; 5];
    let mut land_area = 0.0;
    for i in 0..n {
        if !land(i) {
            continue;
        }
        let area = lattice.area_m2(i as u32) as f64;
        land_area += area;
        let p =
            Province::from_code(a.rows[i].province).unwrap_or(vd_terrain::strata::DEFAULT_PROVINCE);
        area_by[p as usize] += area;
        let rock = law.rock_at(Gf::from_f64(f64::from(a.rows[i].z_m)), p);
        by_bed[p as usize][rock_material(rock).index()] += area;
    }
    for (k, p) in [
        Province::CrystallineBasement,
        Province::FoldedBelt,
        Province::FlatShelf,
        Province::RiftBasalt,
        Province::DeepSediment,
    ]
    .into_iter()
    .enumerate()
    {
        if area_by[k] <= 0.0 {
            continue;
        }
        let expect = province_rocks(p);
        let line: Vec<String> = (0..ROCK_MATERIALS)
            .filter(|&m| expect[m] > 0 || by_bed[k][m] > 0.0)
            .map(|m| {
                format!(
                    "{} {:.0} % (today {:.0} %)",
                    names[m],
                    100.0 * by_bed[k][m] / area_by[k],
                    100.0 * f64::from(expect[m]) / f64::from(SHARE_ONE)
                )
            })
            .collect();
        println!(
            "  {p:?}: {:.1} % of the land; at its nodes' mean heights {}",
            100.0 * area_by[k] / land_area,
            line.join(", ")
        );
    }
    // The geological map.
    const BED_PALETTE: [[u8; 3]; ROCK_MATERIALS] = [
        [55, 55, 65],
        [220, 150, 140],
        [215, 135, 60],
        [238, 232, 205],
        [85, 110, 150],
    ];
    let h = map_w / 2;
    let mut img = image::RgbImage::new(map_w, h);
    for y in 0..h {
        let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
        for x in 0..map_w {
            let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(map_w);
            let d = vd_core::glam::DVec3::new(
                lat.to_radians().cos() * lon.to_radians().cos(),
                lat.to_radians().cos() * lon.to_radians().sin(),
                lat.to_radians().sin(),
            );
            let i = vd_bins::drainage_gates::node_under(&lattice, d) as usize;
            let px = if is_sea(a.rows[i]) {
                SEA_RGB
            } else if is_lake(a.rows[i]) {
                LAKE_RGB
            } else {
                let p = Province::from_code(a.rows[i].province)
                    .unwrap_or(vd_terrain::strata::DEFAULT_PROVINCE);
                let zg = Gf::from_f64(f64::from(a.rows[i].z_m));
                let c = BED_PALETTE[rock_material(law.rock_at(zg, p)).index()];
                if vd_recipe::terrace::bed_hardness(seed, law.bed_at(zg)) > vd_recipe::gi::Gi::ZERO
                {
                    c
                } else {
                    c.map(|v| (f64::from(v) * 0.75) as u8)
                }
            };
            img.put_pixel(x, y, image::Rgb(px));
        }
    }
    let p = out.join(format!("{tag}_beds.png"));
    img.save(&p).expect("the map writes");
    println!("  map {}", p.display());
}

// ---- ★ THE COVER'S BASE (ruling B222; `docs/investigation/2026-11-10/cover_and_basement_sources.md`) -------------------

/// `cover-solve PLANET OUT_DIR CORES COVERS_M`: the planet's 8 km world solved by the bench copy of the macro solve (every
/// law as the game runs it, `vd_bins::solve_copy`) with the cover's base tracked for each inherited cover (metres, comma
/// separated; `vd_bins::solve_copy::COVER_BASES_M`). The world goes to `OUT_DIR/world.art` — its digest printed, so the
/// control (the copy is the game's solve) is read against the stored world's — and each base to `OUT_DIR/base_<C>.bin`
/// (i32 little-endian, sixteenths of a metre from the ladder radius, one a node).
/// ★ THE WORLD MOVE'S ONE SOLVE (S1, ruling B258): `game-solve PLANET OUT_DIR CORES` — the GAME's own solve
/// (`vd_terrain::solve::solve_full_with_on`) under every generator-30 law (`Accommodation::GENERATOR_30`), no bench switch; the
/// world to `OUT_DIR/world.art` (the artifact as the shard makes it), the stratigraphic column to `OUT_DIR/column.bin` (the
/// column's own file, which the alluvial fill and S2's record read). ★ B260: `edges` adds B238's plate boundaries by law
/// (`Accommodation::edges`), the bench's candidate.
fn game_solve(
    planet: u64,
    out: &Path,
    cores: usize,
    edges: bool,
    shaped: bool,
    lake_pass: bool,
    lake_overfill: bool,
) {
    use vd_terrain::artifact::Artifact;
    use vd_terrain::solve::{Accommodation, Schedule, solve_full_with_on};
    std::fs::create_dir_all(out).expect("the output folder");
    let (body, charter) = find(planet);
    let words = vd_bins::solve_words_of(&charter);
    let schedule = Schedule::standard(words.age_yr);
    let laws = Accommodation {
        edges,
        shaped,
        lake_pass,
        lake_overfill,
        ..Accommodation::GENERATOR_30
    };
    eprintln!(
        "  the schedule: {} passes, the longest {} yr, {} routings and {} sweeps a pass; the laws {:?}",
        schedule.times().len() - 1,
        schedule.t_max_yr,
        schedule.routings,
        schedule.sub_sweeps,
        laws
    );
    let clock = std::time::Instant::now();
    let solved = solve_full_with_on(&body, &words, schedule, vd_terrain::par::Cores(cores), laws)
        .expect("the body solves");
    let artifact = Artifact::of(
        &solved.state,
        &solved.facies,
        &solved.climate,
        words.water_km3 > 0,
    );
    // ★ THE ROCK RECORD (S2): every tile's block from the column, folded into the digest and written with the world.
    let artifact = match &solved.column {
        Some(col) => {
            let lattice = vd_terrain::macro_lattice::MacroLattice::of(&body).expect("a lattice");
            let a = artifact.with_structure(&lattice, col, cores);
            let coded: usize = a.structure.iter().map(Vec::len).sum();
            println!(
                "  the rock record: {:.1} MB coded over {} tiles ({:.1} KB a tile at the mean, {:.1} KB at the most)",
                coded as f64 / 1.0e6,
                a.structure.len(),
                coded as f64 / a.structure.len().max(1) as f64 / 1.0e3,
                a.structure.iter().map(Vec::len).max().unwrap_or(0) as f64 / 1.0e3
            );
            a
        }
        None => artifact,
    };
    let land = solved
        .state
        .z
        .iter()
        .filter(|&&h| h > solved.state.sea_z)
        .count();
    println!(
        "Planet({planet}): the game's generator-30 solve in {:.0} s on {cores} cores; the world's digest {:x?}; land {:.2} % of \
         the nodes, the sea at {:.1} m",
        clock.elapsed().as_secs_f64(),
        artifact.digest(),
        100.0 * land as f64 / solved.state.z.len() as f64,
        f64::from(solved.state.sea_z) / f64::from(vd_terrain::solve::Z_STEPS_PER_M)
    );
    let world = out.join("world.art");
    vd_bins::artifact_file::write(world.to_str().expect("a path"), &artifact)
        .expect("the world writes");
    if let Some(col) = &solved.column {
        std::fs::write(out.join("column.bin"), col.to_bytes()).expect("the column writes");
        let (summed, orphan) = col.mismatches();
        let r = col.readings();
        println!(
            "  the column: {} packages, {} unconformities, {} folded nodes; mismatches {summed} / {orphan} (both must be nought)",
            col.stack.iter().map(Vec::len).sum::<usize>(),
            r.unconformities,
            r.folded_nodes
        );
    }
    println!("  → {}", world.display());
}

/// ★ THE CONVERGENCE GATE ON THE GAME'S OWN SOLVE (rulings B39, B47, B56, B65; B266/B268, the world move's gate): `gate
/// PLANET CASE OUT_DIR CORES` solves the planet with the SHIPPED laws (`solve::SHIPPED_ACCOMMODATION`, generator 30 with G1–G5)
/// on one of four axes — `n` the solve's own (`Schedule::standard`), `2n` every pass length halved (about twice the passes),
/// and each one's CHAOS TWIN (`-twin`: the last pass 4 % longer, a change of the discretisation at one resolution, B56) —
/// and writes its readings to `OUT_DIR/CASE.txt`: the land's share, the four relief classes, the land over 1 km and the land's
/// mean height (all land, and away from closed basins), the closed basins' share, and each plate's land away from closed
/// basins (its share of that land and its mean height; the old plains' reading of B65, without the copy's cause split).
fn gate_case(planet: u64, case: &str, out: &Path, cores: usize) {
    use vd_bins::stands::{read_land, relief_readings};
    use vd_terrain::solve::{
        FACIES_SEA, SHIPPED_ACCOMMODATION, Schedule, Z_STEPS_PER_M, solve_full_with_on,
    };
    std::fs::create_dir_all(out).expect("the output folder");
    let (body, charter) = find(planet);
    let words = vd_bins::solve_words_of(&charter);
    let standard = Schedule::standard(words.age_yr);
    let (fineness, twin) = match case {
        "n" => (1, false),
        "n-twin" => (1, true),
        "2n" => (2, false),
        "2n-twin" => (2, true),
        other => panic!("a gate case is n, n-twin, 2n or 2n-twin, not {other}"),
    };
    let t_min = standard.t_min_yr / fineness;
    let schedule = Schedule {
        t_min_yr: if twin { t_min + t_min / 25 } else { t_min },
        t_max_yr: standard.t_max_yr / fineness,
        ..standard
    };
    let passes = schedule.times().len() - 1;
    eprintln!(
        "gate case {case}: {passes} passes, the last {} yr, the longest {} yr",
        schedule.t_min_yr, schedule.t_max_yr
    );
    let clock = std::time::Instant::now();
    let solved = solve_full_with_on(
        &body,
        &words,
        schedule,
        vd_terrain::par::Cores(cores),
        SHIPPED_ACCOMMODATION,
    )
    .expect("the planet solves");
    let secs = clock.elapsed().as_secs_f64();
    let lattice = vd_terrain::macro_lattice::MacroLattice::of(&body).expect("a lattice");
    let state = &solved.state;
    let metres = |z: i32| (f64::from(z) / f64::from(Z_STEPS_PER_M)).round() as i32;
    let sea_m = metres(state.sea_z);
    let over: Vec<i32> = state.z.iter().map(|&z| metres(z) - sea_m).collect();
    let land: Vec<bool> = solved.facies.iter().map(|&f| f & FACIES_SEA == 0).collect();
    let area: Vec<u64> = (0..lattice.node_count() as u32)
        .map(|v| lattice.area_m2(v))
        .collect();
    let readings = relief_readings(&lattice, &over, &land);
    let away = |v: u32| readings[v as usize].as_ref().is_some_and(|r| r.lo_m > 0);
    let all_r = read_land(&lattice, &area, &over, &land, &readings, &|_| true, false);
    let away_r = read_land(&lattice, &area, &over, &land, &readings, &away, false);
    let mut lines = vec![format!("passes {passes}"), format!("seconds {secs:.0}")];
    for (tag, r) in [("all", &all_r), ("away", &away_r)] {
        lines.push(format!("{tag}.land_pct {:.4}", r.land_pct));
        for (k, name) in ["plains", "tablelands", "hills", "mountains"]
            .iter()
            .enumerate()
        {
            lines.push(format!("{tag}.{name}_pct {:.4}", r.class_pct[k]));
        }
        lines.push(format!("{tag}.high_pct {:.4}", r.high_pct));
        lines.push(format!("{tag}.mean_m {:.2}", r.land_mean_m));
    }
    lines.push(format!("all.basin_pct {:.4}", all_r.basin_pct));
    // Each plate's land away from closed basins: the partition the solve itself read (the shipped plate law).
    let plate_law = vd_terrain::land::PlateLaw::Shaped;
    let land0 = vd_terrain::land::initial_land_by(
        &body,
        &lattice,
        &words.land(),
        vd_terrain::par::Cores(cores),
        None,
        plate_law,
    );
    let plates = land0.plates.len();
    let (mut sum_a, mut sum_h) = (vec![0.0f64; plates], vec![0.0f64; plates]);
    let mut total = 0.0;
    for v in 0..lattice.node_count() {
        if land[v] && away(v as u32) {
            let p = usize::from(land0.plate[v]).min(plates - 1);
            let a = area[v] as f64;
            sum_a[p] += a;
            sum_h[p] += a * f64::from(over[v]);
            total += a;
        }
    }
    for p in 0..plates {
        if sum_a[p] > 0.01 * total {
            lines.push(format!(
                "plate{p:02}.share_pct {:.4}",
                100.0 * sum_a[p] / total
            ));
            lines.push(format!("plate{p:02}.mean_m {:.2}", sum_h[p] / sum_a[p]));
        }
    }
    let path = out.join(format!("{case}.txt"));
    std::fs::write(&path, lines.join("\n") + "\n").expect("the readings write");
    println!(
        "gate case {case}: {passes} passes in {secs:.0} s; readings in {}",
        path.display()
    );
}

/// ★ THE GATE'S VERDICT (B47's tolerance under B56's noise rule): for each reading the two axes compared by their pairs'
/// means; the tolerance the larger of B47's (a share within 2 points, a height within 10 %) and the reading's own noise (the
/// larger twin spread of the two axes). A reading one axis lacks (a plate under 1 % of the land) is listed, not judged.
fn gate_compare(out: &Path) {
    let read = |case: &str| -> std::collections::BTreeMap<String, f64> {
        std::fs::read_to_string(out.join(format!("{case}.txt")))
            .unwrap_or_else(|e| panic!("{case}.txt: {e}"))
            .lines()
            .filter_map(|l| l.split_once(' '))
            .filter_map(|(k, v)| v.parse().ok().map(|x| (k.to_owned(), x)))
            .collect()
    };
    let (n, nt, f, ft) = (read("n"), read("n-twin"), read("2n"), read("2n-twin"));
    let (mut judged, mut failed) = (0, 0);
    println!(
        "{:<26} {:>10} {:>10} {:>10} {:>9} {:>9}  verdict",
        "reading", "n (pair)", "2n (pair)", "diff", "noise", "tol"
    );
    for (key, a) in &n {
        if key == "passes" || key == "seconds" {
            println!(
                "{key:<26} {a:>10.0} {:>10.0}",
                f.get(key).copied().unwrap_or(f64::NAN)
            );
            continue;
        }
        let (Some(a2), Some(b), Some(b2)) = (nt.get(key), f.get(key), ft.get(key)) else {
            println!("{key:<26} {a:>10.2} {:>10} (not on every axis)", "-");
            continue;
        };
        let (ma, mb) = ((a + a2) / 2.0, (b + b2) / 2.0);
        let noise = (a - a2).abs().max((b - b2).abs());
        let is_height = key.ends_with("_m");
        let b47 = if is_height {
            0.10 * ma.abs().max(mb.abs())
        } else {
            2.0
        };
        let tol = b47.max(noise);
        let diff = mb - ma;
        let pass = diff.abs() <= tol;
        judged += 1;
        failed += usize::from(!pass);
        println!(
            "{key:<26} {ma:>10.2} {mb:>10.2} {diff:>+10.2} {noise:>9.2} {tol:>9.2}  {}",
            if pass { "pass" } else { "FAIL" }
        );
    }
    println!("THE GATE: {} of {judged} readings pass", judged - failed);
}

fn cover_solve(planet: u64, out: &Path, cores: usize, covers: Vec<i32>, laws: u32) {
    use vd_bins::solve_copy::{ACCOMMODATION, COVER_BASES_M, Laws, artifact_of, solve_copy_on};
    std::fs::create_dir_all(out).expect("the output folder");
    let (body, charter) = find(planet);
    let words = vd_bins::solve_words_of(&charter);
    *COVER_BASES_M.lock().expect("the bases' list") = covers;
    ACCOMMODATION.store(laws, std::sync::atomic::Ordering::Relaxed);
    let clock = std::time::Instant::now();
    let solved = solve_copy_on(
        &body,
        &words,
        {
            // B47's gate (bench only): `VD_BENCH_T_MAX_YR` halves the longest pass (twice the passes), `VD_BENCH_ROUTINGS`
            // sets the routings a pass; the standard schedule otherwise.
            let mut schedule = vd_terrain::solve::Schedule::standard(words.age_yr);
            if let Some(t) = std::env::var("VD_BENCH_T_MAX_YR")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                schedule.t_max_yr = t;
            }
            if let Some(r) = std::env::var("VD_BENCH_ROUTINGS")
                .ok()
                .and_then(|v| v.parse().ok())
            {
                schedule.routings = r;
            }
            eprintln!(
                "  the schedule: {} passes, the longest {} yr, {} routings and {} sweeps a pass",
                schedule.times().len() - 1,
                schedule.t_max_yr,
                schedule.routings,
                schedule.sub_sweeps
            );
            schedule
        },
        &Laws::default(),
        false,
        vd_terrain::par::Cores(cores),
    )
    .expect("the body solves");
    let artifact = artifact_of(&words, &solved);
    println!(
        "Planet({planet}): solved by the copy in {:.0} s on {cores} cores; the world's digest {:x?}",
        clock.elapsed().as_secs_f64(),
        artifact.digest()
    );
    // ★ THE ROCK THE SOLVE SENDS TO THE SEA (law 4's first measurement, `shelf_deposit_sources.md` §3.5): the sweeps' sums,
    // sixteenths·m² → km³, and the floor it would make if all of it were laid over today's ocean (no isostasy).
    let km3 = |x: u128| x as f64 / f64::from(vd_terrain::solve::Z_STEPS_PER_M) / 1.0e9;
    let sum = |f: fn(&vd_terrain::solve::SweepReport) -> u128| -> u128 {
        solved.report.sweeps.iter().map(f).sum()
    };
    let to_sea = km3(sum(|r| r.rock_to_sea));
    let globe_km2 = 4.0 * std::f64::consts::PI * (body.radius_m() / 1_000.0).powi(2);
    let ocean_km2 = globe_km2 * solved.report.ocean_share;
    println!(
        "  the rock to the sea {to_sea:.3e} km³ (dropped {:.3e}, over spills {:.3e}, remainders {:.3e}); laid over today's ocean \
         ({:.1} % of the globe) it is {:.0} m of floor",
        km3(sum(|r| r.rock_dropped)),
        km3(sum(|r| r.rock_over_spill)),
        km3(sum(|r| r.rock_remainder)),
        100.0 * solved.report.ocean_share,
        to_sea / ocean_km2.max(1.0) * 1_000.0
    );
    let world = out.join("world.art");
    vd_bins::artifact_file::write(world.to_str().expect("a path"), &artifact)
        .expect("the world writes");
    for (c, base, rebased) in &solved.bases {
        let bytes: Vec<u8> = base.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = out.join(format!("base_{c}.bin"));
        std::fs::write(&path, bytes).expect("the base writes");
        println!(
            "  inherited cover {c} m: {rebased} re-basings over the solve → {}",
            path.display()
        );
    }
    let words_out = |name: &str, bytes: Vec<u8>| {
        std::fs::write(out.join(name), bytes).expect("a field writes");
    };
    words_out(
        "first_ground.bin",
        solved
            .first_ground
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    words_out(
        "rock_risen.bin",
        solved
            .rock_risen
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    words_out(
        "rock_uplifted.bin",
        solved
            .rock_uplifted
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    words_out(
        "boundary_m.bin",
        solved
            .boundary_m
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    words_out("boundary_kind.bin", solved.boundary_kind.clone());
    if !solved.sag.is_empty() {
        words_out(
            "sag.bin",
            solved.sag.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        words_out(
            "sag_beta.bin",
            solved
                .sag_beta
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        let sunk: Vec<f64> = solved.sag.iter().map(|&s| f64::from(-s) / 16.0).collect();
        let deepest = sunk.iter().copied().fold(0.0, f64::max);
        let moved = sunk.iter().filter(|&&s| s > 0.0).count();
        println!(
            "  the thermal sag: {moved} nodes sank, the deepest {deepest:.0} m → sag.bin (i32 sixteenths, negative), sag_beta.bin (f32)"
        );
    }
    println!(
        "  beside: first_ground.bin, rock_risen.bin, rock_uplifted.bin (i32 sixteenths), boundary_m.bin (u32 m), boundary_kind.bin (u8)"
    );
    // ★ THE STRATIGRAPHIC COLUMN (B232, S0), where asked: the file, the land's crust share and the belts' kinds beside it.
    if let Some(col) = &solved.column {
        let (summed, orphan) = col.mismatches();
        let packages: usize = col.stack.iter().map(Vec::len).sum();
        println!(
            "  THE COLUMN: {packages} packages over {} nodes ({} hold any); its own check: {summed} nodes whose packages miss \
             their ground, {orphan} bare nodes over their base (both must be nought); {} re-basings; {} merges inside a pass \
             with another share byte; {} belt nodes folded; {} packages under half a metre joined the one over them",
            col.stack.len(),
            col.stack.iter().filter(|s| !s.is_empty()).count(),
            col.rebased,
            col.merged_other_share,
            col.folded_nodes,
            col.joined
        );
        for (k, name) in vd_bins::solve_copy::SETTING_NAMES.iter().enumerate() {
            println!("    laid as {name}: {:.3e} km³", col.laid_m3[k] / 1.0e9);
        }
        println!(
            "    cut from the column by the surface steps {:.3e} km³; the sink's take {:.3e} km³",
            col.cut_m3 / 1.0e9,
            col.sunk_m3 / 1.0e9
        );
        words_out("column.bin", col.to_bytes());
        // ★ R1 (B239 item 4): the sea's history beside the column.
        let mut csv =
            String::from("t1_yr,sea_m,land_share,within_50m,within_100m,within_200m,within_400m\n");
        for r in &col.sea_passes {
            csv.push_str(&format!(
                "{:.0},{:.2},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                r[0], r[1], r[2], r[3], r[4], r[5], r[6]
            ));
        }
        words_out("sea_passes.csv", csv.into_bytes());
        words_out(
            "sea_sample.bin",
            col.sea_sample
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        );
        words_out("crust.bin", solved.crust.clone());
        words_out("belt_kind.bin", solved.belt_kind.clone());
        println!("  → column.bin, crust.bin (u8, 0 oceanic), belt_kind.bin (u8)");
    }
}

/// The bases a `cover-solve` wrote into `dir`, by inherited cover (metres), lowest first.
fn read_bases(dir: &Path, n: usize) -> Vec<(i32, Vec<i32>)> {
    let mut out: Vec<(i32, Vec<i32>)> = std::fs::read_dir(dir)
        .expect("the folder reads")
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let c: i32 = name
                .strip_prefix("base_")?
                .strip_suffix(".bin")?
                .parse()
                .ok()?;
            let bytes = std::fs::read(e.path()).ok()?;
            let base: Vec<i32> = bytes
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            (base.len() == n).then_some((c, base))
        })
        .collect();
    out.sort_by_key(|(c, _)| *c);
    out
}

/// Whether a province's crust is oceanic (its basement basalt, not granite and gneiss).
fn oceanic(p: Province) -> bool {
    matches!(p, Province::RiftBasalt | Province::DeepSediment)
}

/// `cover-map PLANET DIR TAG [MAP_W]`: the land's rock at each node's mean height under each tracked base — the cover over
/// it, the basement under it (the outcrop rule, K3 law 7) — by province: the share of the land where the basement stands
/// at the surface and the cover's thickness elsewhere; and the map (`DIR/<TAG>_cover_<C>.png`: the sea and the lakes, the
/// basement bare — continental pink, oceanic dark —, the cover by its thickness, pale where thin, brown where kilometres).
fn cover_map(planet: u64, dir: &Path, tag: &str, map_w: u32) {
    let (body, _) = find(planet);
    let lattice = body.macro_lattice().expect("a lattice");
    let world = dir.join("world.art");
    let a = vd_bins::artifact_file::read(world.to_str().expect("a path")).expect("the world reads");
    let n = lattice.node_count();
    assert_eq!(a.rows.len(), n, "the world is this body's");
    let bases = read_bases(dir, n);
    let land = |i: usize| !is_sea(a.rows[i]) && !is_lake(a.rows[i]);
    let provinces = [
        Province::CrystallineBasement,
        Province::FoldedBelt,
        Province::FlatShelf,
        Province::RiftBasalt,
        Province::DeepSediment,
    ];
    let province_of = |i: usize| {
        Province::from_code(a.rows[i].province).unwrap_or(vd_terrain::strata::DEFAULT_PROVINCE)
    };
    // The cover's thickness at a node's mean height, metres (negative: the basement stands that far over its base). The row holds
    // whole metres, so a cover under one metre cannot be read: it counts as bare.
    let thickness = |base: &[i32], i: usize| {
        f64::from(a.rows[i].z_m) - f64::from(base[i]) / f64::from(vd_terrain::solve::Z_STEPS_PER_M)
    };
    let total_area: f64 = (0..n).map(|i| lattice.area_m2(i as u32) as f64).sum();
    let land_total: f64 = (0..n)
        .filter(|&i| land(i))
        .map(|i| lattice.area_m2(i as u32) as f64)
        .sum();
    println!(
        "Planet({planet}) [{tag}]: the land {:.2} % of the globe",
        100.0 * land_total / total_area
    );
    // ★ THE THERMAL SAG (B223), where the solve ran it: what each node sank, on the land and over the whole globe, and its map.
    if let Ok(bytes) = std::fs::read(dir.join("sag.bin")) {
        let sag: Vec<f64> = bytes
            .chunks_exact(4)
            .map(|b| -f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 16.0)
            .collect();
        assert_eq!(sag.len(), n, "the sag is this body's");
        let mut on_land: Vec<f64> = (0..n).filter(|&i| land(i)).map(|i| sag[i]).collect();
        let mut sunk: Vec<f64> = sag.iter().copied().filter(|&s| s > 0.0).collect();
        let sunk_area: f64 = (0..n)
            .filter(|&i| sag[i] > 0.0)
            .map(|i| lattice.area_m2(i as u32) as f64)
            .sum();
        println!(
            "  the thermal sag: {:.1} % of the globe sank, 10th/50th/90th {:.0} / {:.0} / {:.0} m; on today's land 10th/50th/90th \
             {:.0} / {:.0} / {:.0} m",
            100.0 * sunk_area / total_area,
            pct(&mut sunk, 0.1),
            pct(&mut sunk, 0.5),
            pct(&mut sunk, 0.9),
            pct(&mut on_land, 0.1),
            pct(&mut on_land, 0.5),
            pct(&mut on_land, 0.9)
        );
        // Where on today's land it sank, and how the sunk volume splits between today's land and today's sea.
        let (mut land_area, mut land_sunk_area, mut vol_land, mut vol_all) = (0.0, 0.0, 0.0, 0.0);
        let mut sunk_on_land: Vec<f64> = Vec::new();
        for (i, &s) in sag.iter().enumerate() {
            let a = lattice.area_m2(i as u32) as f64;
            let s = s.max(0.0);
            vol_all += s * a;
            if land(i) {
                land_area += a;
                vol_land += s * a;
                if s > 0.0 {
                    land_sunk_area += a;
                    sunk_on_land.push(s);
                }
            }
        }
        println!(
            "  on today's land: {:.1} % of the land sank, there 10th/50th/90th {:.0} / {:.0} / {:.0} m; {:.1} % of the sunk \
             volume ({:.3e} km³) lies under today's land",
            100.0 * land_sunk_area / land_area,
            pct(&mut sunk_on_land, 0.1),
            pct(&mut sunk_on_land, 0.5),
            pct(&mut sunk_on_land, 0.9),
            100.0 * vol_land / vol_all.max(1.0),
            vol_all / 1.0e9
        );
        let h = map_w / 2;
        let mut img = image::RgbImage::new(map_w, h);
        for y in 0..h {
            let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
            for x in 0..map_w {
                let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(map_w);
                let d = vd_core::glam::DVec3::new(
                    lat.to_radians().cos() * lon.to_radians().cos(),
                    lat.to_radians().cos() * lon.to_radians().sin(),
                    lat.to_radians().sin(),
                );
                let i = vd_bins::drainage_gates::node_under(&lattice, d) as usize;
                // White where nothing sank, deep blue at 2 km; today's coast drawn dark over it.
                let f = (sag[i] / 2_000.0).clamp(0.0, 1.0);
                let lerp = |a: f64, b: f64| (a + (b - a) * f) as u8;
                let mut px = [lerp(250.0, 20.0), lerp(250.0, 60.0), lerp(250.0, 150.0)];
                if sag[i] <= 0.0 {
                    px = [150, 150, 150];
                }
                if !land(i) {
                    px = [px[0] / 2 + 20, px[1] / 2 + 20, px[2] / 2 + 30];
                }
                img.put_pixel(x, y, image::Rgb(px));
            }
        }
        let p = dir.join(format!("{tag}_sag.png"));
        img.save(&p).expect("the map writes");
        println!("  map {}", p.display());
    }
    // What each node sank under the laws the solve ran (metres, down positive), to read the cover where the land sank.
    let sank_m: Option<Vec<f64>> = std::fs::read(dir.join("sag.bin")).ok().map(|bytes| {
        bytes
            .chunks_exact(4)
            .map(|b| -f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 16.0)
            .collect()
    });
    for (c, base) in &bases {
        if let Some(sank) = &sank_m {
            // Where today's land sank more than 100 m: is the hole filled, and how thick is its cover?
            let (mut area, mut bare) = (0.0, 0.0);
            let mut covers: Vec<f64> = Vec::new();
            for i in (0..n).filter(|&i| land(i) && sank[i] > 100.0) {
                let a = lattice.area_m2(i as u32) as f64;
                area += a;
                let t = thickness(base, i);
                if t < 1.0 {
                    bare += a;
                } else {
                    covers.push(t);
                }
            }
            println!(
                "  inherited cover {c} m, where today's land sank over 100 m ({:.2} % of the land): the basement bare on {:.1} %; \
                 the cover where it stands 10th/50th/90th {:.0} / {:.0} / {:.0} m",
                100.0 * area
                    / (0..n)
                        .filter(|&i| land(i))
                        .map(|i| lattice.area_m2(i as u32) as f64)
                        .sum::<f64>(),
                100.0 * bare / area.max(1.0),
                pct(&mut covers, 0.1),
                pct(&mut covers, 0.5),
                pct(&mut covers, 0.9)
            );
        }
        let mut land_area = 0.0;
        let mut bare_area = 0.0;
        let mut area_by = [0.0f64; 5];
        let mut bare_by = [0.0f64; 5];
        let mut cover_by: [Vec<f64>; 5] = Default::default();
        for i in (0..n).filter(|&i| land(i)) {
            let area = lattice.area_m2(i as u32) as f64;
            let p = province_of(i) as usize;
            land_area += area;
            area_by[p] += area;
            let t = thickness(base, i);
            if t < 1.0 {
                bare_area += area;
                bare_by[p] += area;
            } else {
                cover_by[p].push(t);
            }
        }
        println!(
            "Planet({planet}) [{tag}] inherited cover {c} m: the basement bare on {:.1} % of the land (at the nodes' mean heights)",
            100.0 * bare_area / land_area.max(1.0)
        );
        for (k, p) in provinces.iter().enumerate() {
            if area_by[k] <= 0.0 {
                continue;
            }
            let v = &mut cover_by[k];
            println!(
                "  {p:?}: {:.1} % of the land; the basement bare on {:.1} % of it; the cover where it stands 10th/50th/90th \
                 {:.0} / {:.0} / {:.0} m",
                100.0 * area_by[k] / land_area,
                100.0 * bare_by[k] / area_by[k],
                pct(v, 0.1),
                pct(v, 0.5),
                pct(v, 0.9)
            );
        }
        let h = map_w / 2;
        let mut img = image::RgbImage::new(map_w, h);
        for y in 0..h {
            let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
            for x in 0..map_w {
                let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(map_w);
                let d = vd_core::glam::DVec3::new(
                    lat.to_radians().cos() * lon.to_radians().cos(),
                    lat.to_radians().cos() * lon.to_radians().sin(),
                    lat.to_radians().sin(),
                );
                let i = vd_bins::drainage_gates::node_under(&lattice, d) as usize;
                let px = if is_sea(a.rows[i]) {
                    SEA_RGB
                } else if is_lake(a.rows[i]) {
                    LAKE_RGB
                } else {
                    let t = thickness(base, i);
                    if t < 1.0 {
                        if oceanic(province_of(i)) {
                            [55, 55, 65]
                        } else {
                            [215, 120, 125]
                        }
                    } else {
                        // Pale sand at a metre, brown at 5 km, by the logarithm.
                        let f = (t.max(1.0).log10() / 5_000f64.log10()).clamp(0.0, 1.0);
                        let lerp = |a: f64, b: f64| (a + (b - a) * f) as u8;
                        [lerp(245.0, 120.0), lerp(235.0, 80.0), lerp(190.0, 40.0)]
                    }
                };
                img.put_pixel(x, y, image::Rgb(px));
            }
        }
        let p = dir.join(format!("{tag}_cover_{c}.png"));
        img.save(&p).expect("the map writes");
        println!("  map {}", p.display());
    }
}

/// ★ EARTH'S PUBLISHED GLOBAL NUMBERS, printed beside as READINGS (B23, B38, B41: never a target; nothing is fitted to them).
fn earth_readings() {
    println!(
        "  EARTH'S READINGS beside (never targets; marks: [B] the record second-hand, [M] memory, UNVERIFIED):"
    );
    for line in [
        "drylands (P/PET < 0.65) ≈ 41 % of the land (Millennium Ecosystem Assessment 2005) [B]",
        "land under glaciers and ice sheets ≈ 10 % (≈ 15 of 149 M km²) [M]",
        "land draining to closed (endorheic) basins ≈ 18–20 % [M]",
        "upland hillslope soils mostly 0–2 m; lowland sediment tens of metres (Pelletier et al. 2016, JAMES 8) [M] UNVERIFIED",
        "soil orders of the ice-free land: Entisols ≈ 16 %, Inceptisols ≈ 10 % (young); Ultisols ≈ 8 %, Oxisols ≈ 8 % (strongly \
         weathered) (USDA-NRCS global soil regions) [M] UNVERIFIED",
        "bare and sparsely covered land (rock, sand, salt) ≈ 15 % of the ice-free land (GLC2000 'bare areas') [M] UNVERIFIED",
        "the Moon's regolith: maria ≈ 4–5 m, highlands ≈ 10–15 m (Lunar Sourcebook 1991) [M]; Surveyor sites 2–15 cm (Surveyor 7) \
         to > 10 m (Surveyor 6) (Shoemaker & Morris 1970's abstract, USGS) [B]",
        "silicate weathering on the old cratons sits at its transport limit, W = 0.08·ε (West et al. 2005 Eq. 2, Fig. 2) [V]",
    ] {
        println!("    {line}");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("body") => {
            let planet: u64 = args.get(1).expect("PLANET").parse().expect("a planet seed");
            let art = args.get(2).expect("WORLD.art");
            let out = Path::new(args.get(3).expect("OUT_DIR"));
            let tag = args.get(4).expect("TAG");
            let map_w: u32 = args.get(5).map_or(1_440, |s| s.parse().expect("MAP_W"));
            let exact = args.get(6).is_some_and(|m| m == "exact");
            body(planet, art, out, tag, map_w, exact);
        }
        Some("beds") => {
            let planet: u64 = args.get(1).expect("PLANET").parse().expect("a planet seed");
            let art = args.get(2).expect("WORLD.art");
            let out = Path::new(args.get(3).expect("OUT_DIR"));
            let tag = args.get(4).expect("TAG");
            let map_w: u32 = args.get(5).map_or(1_440, |s| s.parse().expect("MAP_W"));
            beds(planet, art, out, tag, map_w);
        }
        // ★ S3's BEFORE (ruling B260's plan): `strip-record IN.art OUT.art` — the world without its rock record, so the fine
        // solves read each point's node province as every world before generator 30 did (the same ground, the same rows).
        Some("strip-record") => {
            let mut a = vd_bins::artifact_file::read(args.get(1).expect("IN.art"))
                .expect("the world reads");
            a.structure.clear();
            vd_bins::artifact_file::write(args.get(2).expect("OUT.art"), &a)
                .expect("the world writes");
            println!("the world without its record: {}", args[2]);
        }
        Some("game-solve") => {
            let planet: u64 = args.get(1).expect("PLANET").parse().expect("a planet seed");
            let out = Path::new(args.get(2).expect("OUT_DIR"));
            let cores: usize = args.get(3).map_or(1, |s| s.parse().expect("CORES"));
            // ★ B260: `edges` adds B238's plate boundaries by law to the generator-30 laws.
            // ★ B260: `shaped` adds G4 and G5 (each edge bent between its triple junctions) to G1–G3.
            let (edges, shaped) = match args.get(4).map(String::as_str) {
                None => (false, false),
                Some("edges") => (true, false),
                Some("shaped") => (true, true),
                Some(other) => {
                    panic!("game-solve's fourth word is `edges`, `shaped` or nothing, not {other}")
                }
            };
            // ★ B343: `lakepass` as the fifth word adds the bench's lake pass (a lake's rest the dry chain's supply below it);
            // `overfill` adds its second candidate too (an overfilled lake filled to its level and graded by the law).
            let fifth = args.get(5).map(String::as_str);
            let lake_overfill = fifth == Some("overfill");
            let lake_pass = lake_overfill || fifth == Some("lakepass");
            game_solve(planet, out, cores, edges, shaped, lake_pass, lake_overfill);
        }
        Some("gate") => {
            let planet: u64 = args.get(1).expect("PLANET").parse().expect("a planet seed");
            let case = args
                .get(2)
                .expect("CASE: n, n-twin, 2n or 2n-twin")
                .as_str();
            let out = Path::new(args.get(3).expect("OUT_DIR"));
            let cores: usize = args.get(4).map_or(1, |s| s.parse().expect("CORES"));
            gate_case(planet, case, out, cores);
        }
        Some("gate-compare") => gate_compare(Path::new(args.get(1).expect("OUT_DIR"))),
        Some("cover-solve") => {
            let planet: u64 = args.get(1).expect("PLANET").parse().expect("a planet seed");
            let out = Path::new(args.get(2).expect("OUT_DIR"));
            let cores: usize = args.get(3).map_or(1, |s| s.parse().expect("CORES"));
            let covers: Vec<i32> = args
                .get(4)
                .map_or("0", String::as_str)
                .split(',')
                .map(|c| c.parse().expect("a cover in metres"))
                .collect();
            let laws = args.get(5).map_or(0, |list| {
                list.split(',').fold(0u32, |bits, law| {
                    bits | match law {
                        "sag" => vd_bins::solve_copy::ACCOMMODATION_SAG,
                        "margin" => vd_bins::solve_copy::ACCOMMODATION_MARGIN,
                        "foredeep" => vd_bins::solve_copy::ACCOMMODATION_FOREDEEP,
                        "deposit" => vd_bins::solve_copy::ACCOMMODATION_DEPOSIT,
                        "shelf" => vd_bins::solve_copy::ACCOMMODATION_SHELF,
                        "freeboard" => vd_bins::solve_copy::ACCOMMODATION_FREEBOARD_AFTER_SAG,
                        "sink" => vd_bins::solve_copy::ACCOMMODATION_SINK,
                        // ★ B249 item 5: law 4's graded front in place of S0's ring fill (needs `shelf`).
                        "front" => vd_bins::solve_copy::ACCOMMODATION_GRADED_FRONT,
                        // ★ B250 item 1: a closed body's rock goes only where its water goes (needs `deposit`).
                        "keep" => vd_bins::solve_copy::ACCOMMODATION_ROCK_WITH_WATER,
                        // ★ B250 item 2: law 4 with the storm waves' diffusivity (needs `shelf`).
                        "waves" => vd_bins::solve_copy::ACCOMMODATION_SHELF_WAVES,
                        // ★ B251: basin integration — a closed body full of rock to its spill passes its water on (needs
                        // `deposit`).
                        "integrate" => vd_bins::solve_copy::ACCOMMODATION_BASIN_INTEGRATION,
                        // ★ THE STRATIGRAPHIC COLUMN (B232, S0): a reading, no law — the column written beside the world.
                        "column" => {
                            vd_bins::solve_copy::COLUMN
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                            0
                        }
                        "none" => 0,
                        other => panic!(
                            "an accommodation law: sag, margin, foredeep, deposit, shelf, freeboard, sink, front, keep, waves, integrate, column or none, not {other}"
                        ),
                    }
                })
            });
            cover_solve(planet, out, cores, covers, laws);
        }
        Some("cover-map") => {
            let planet: u64 = args.get(1).expect("PLANET").parse().expect("a planet seed");
            let dir = Path::new(args.get(2).expect("DIR"));
            let tag = args.get(3).expect("TAG");
            let map_w: u32 = args.get(4).map_or(1_440, |s| s.parse().expect("MAP_W"));
            cover_map(planet, dir, tag, map_w);
        }
        _ => {
            eprintln!("body PLANET WORLD.art OUT_DIR TAG [MAP_W] [row|exact]");
            eprintln!(
                "cover-solve PLANET OUT_DIR CORES COVERS_M (comma separated) [LAWS: sag,margin,foredeep,deposit,shelf,freeboard,sink,column]"
            );
            eprintln!("cover-map PLANET DIR TAG [MAP_W]");
            eprintln!("beds PLANET WORLD.art OUT_DIR TAG [MAP_W]");
            for (m, mat) in Material::ALL.iter().enumerate() {
                eprintln!("  {m:>2} {} {:?}", mat.kind_word(), PALETTE[m]);
            }
        }
    }
}
