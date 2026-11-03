//! ★ THE SUBSTANCE LAWS AS SHARE MAPS AT NODE SCALE (the surface design `docs/investigation/2026-11-02/surface_design.md`
//! §3.1–§3.2, step L1's first slice; rulings B176–B179). A READ-ONLY DIAGNOSTIC: it reads a stored world (`.art`, written by
//! `planet_stand store-get`) and the body's charter as its shard reads them, and prints and draws what the published laws
//! give on the 8 km rows. No world change, nothing the game reads, no data crossing.
//!
//! **THE LAWS** (each constant below with its source and its mark: [V] read at its source in this bench's session, [B] the
//! record checked second-hand, [M] memory, UNVERIFIED):
//! - **U per node** — the joint law read backwards (Adams et al. 2020, the generator's `JOINT_K_LP`, `JOINT_N`), as the
//!   fine level reads it (`fine/l2.rs` `flow`): `U = K·Q·S^n` over the node's link to its receiver, `Q` the rain over the
//!   area that drains through the node (the rows' own rain × the lattice's areas over the rows' receivers), `S` the drop to
//!   the receiver's BASE (a sea's or a lake's level where the receiver is under water, B94) over the chord, read only for
//!   `0 < S < tan 35°` (the generator's `TAN_REPOSE`, the threshold). UNDEFINED at sinks, flats (`S ≤ 0`), water, and where
//!   no rain falls; at `S ≥ tan 35°` the ground is the threshold regime (rock).
//! - **N2 the water balance** — Manabe 1969's bucket on the annual means: in its steady year `AET = min(P, PET)`, so
//!   `α = min(1, P/PET)` and the field capacity drops out. PET is the climate's own (the chain's Priestley–Taylor), read
//!   back from the row's aridity byte (`PET/P` on the UNEP axis, 0.5 … 20) — a bound at the axis' two ends.
//! - **N3 the weathering degree** — West, Galy & Bickle 2005 (EPSL 235, 211–228): `W = min(χ·ε, W_k)`,
//!   `W_k = K·(ε/ε₀)^a·(q/q₀)^b·exp(−E_a/R·(1/T − 1/T₀))` (their Eq. 2 and Eq. 7); the degree `W/(χ·ε)` in `[0, 1]`.
//! - **N4/S1 the soil depth** — Heimsath et al. 1997's production law `P = P₀·e^(−h/h₀)`, its own transient solution
//!   `h(t) = h₀·ln[P₀/E + (1 − P₀/E)·e^(−E·t/h₀)]` (`h₀·ln(1 + P₀t/h₀)` as `E → 0`), `E = U`, `t` = the BODY'S AGE (ruling B179
//!   Q1's NAMED INTERIM for the landscape's time).
//! - **S2 the bare rock at node scale** — the measured exposure rising with `E/P₀` (DiBiase, Heimsath & Whipple 2012;
//!   Heimsath, DiBiase & Whipple 2012): soil-mantled under `P₀`, patchy to about `2·P₀`, rock-dominated past it; the
//!   patchy band's split is NOT computed (its published form was not opened) — it is its own term.
//! - **N5 the playa** — the exposed floor of a CLOSED basin (the rows' own drainage ends at a land or lake sink, not the sea)
//!   that water reaches: its flat nodes (`S ≤ 0`) and its sink, when they are dry. Salt versus clay is OUT (the groundwater).
//! - **N6 the airless regolith** — Shoemaker & Morris 1970 with the generator's crater production: the overturn diameter
//!   is printed, and with the generator's `N(>D) ∝ D⁻²` it does not exist (the area integral grows by a constant each
//!   decade of size).
//! - **The ice** — the row's ICE facies bit.
//! - **S6 the shares** — one term each: the province's four rocks (the bed draw's expectation: half hard, half soft, an even
//!   pick in each pair; W5's "half" assumed), the patchy term, the soil by the weathering degree's quarter (the design's four
//!   soil materials), the salt, the ice, the regolith.
//!
//! **THE MODE.**
//! - `body PLANET WORLD.art OUT_DIR TAG [MAP_W]`: the census (stdout) and the even longitude–latitude maps
//!   `OUT_DIR/TAG_{material,soil,rock,weathering,alpha,rise}.png` (MAP_W pixels wide, 1 440 by default). The legends: `material`
//!   the sixteen [`PALETTE`] colours (printed with no arguments); `soil` 1 cm … 10 m on a log ramp, near-black no soil;
//!   `rock` green soil-mantled, orange patchy, light grey rock-dominated, magenta playa, cyan ice, dark grey regolith;
//!   `weathering` and `alpha` 0 … 1; `rise` U 10⁻⁵ … 10 mm/yr on a log ramp, white the threshold, dark red a flat, red a
//!   sink; the water blue-grey, grey no reading. A material's ties go to the lower index.
//!
//! `cargo run --release -p vd-bins --example substance_bench -- body 4030111653607004909 home.art /tmp/sub home`
//!
//! **Example.** On the home planet (generator 28) the land's 99th-percentile node rises at 0.39 mm a year by the joint law
//! read backwards — five times Heimsath's `P₀` — so it reads rock-dominated; the median node at 0.001 mm a year carries the
//! law's steady soil of 1.9 m. The desert world has no water, so every law that makes soil is silent and it reads bare rock
//! of its provinces; the home moon has no air, so it reads regolith whose depth the generator's crater sizes cannot give.

use std::collections::BTreeSet;
use std::path::Path;

use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_SYSTEM};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{DRY_M, FACIES_SHIFT, RECEIVER_NONE, RECEIVER_SLOT_MASK};
use vd_terrain::macro_lattice::NO_NODE;
use vd_terrain::solve::{FACIES_ICE, FACIES_LAKE, FACIES_SEA, JOINT_K_LP, JOINT_N};
use vd_terrain::strata::{Province, Stratum};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

// ---- THE LAWS' CONSTANTS ----------------------------------------------------------------------------------------------

/// Heimsath, Dietrich, Nishiizumi & Finkel 1997 (Nature 388, 358–361), Tennessee Valley, California: the soil production
/// rate on bare bedrock, 77 m/Myr, in m/yr. [B] (the record: Wikipedia's "Soil production function" gives 0.08 mm/yr for
/// northern California under this citation); the primary table UNVERIFIED in this session.
const P0_M_YR: f64 = 77.0e-6;
/// The same law's depth scale, `1/α` with `α` = 0.023 cm⁻¹, in metres. [B] (the record: `k` 2–4 m⁻¹); primary UNVERIFIED.
const H0_M: f64 = 1.0 / 2.3;
/// DiBiase, Heimsath & Whipple 2012 / Heimsath, DiBiase & Whipple 2012: soil stays patchy to about twice the production
/// maximum, `E/P₀ ≈ 2` (the surface design §3.2 S2, marked [V] by its laws reader; the primary not opened here).
const PATCHY_END: f64 = 2.0;
/// West, Galy & Bickle 2005 Eq. 2 [V]: the weight fraction of soluble cations the transport limit leaves, 0.08 ± 0.02.
const CHI: f64 = 0.08;
/// West et al. 2005 Eq. 7 and Table 4 [V] (C = 0 fit): K 2.82 ± 0.39 t km⁻² yr⁻¹, a 0.37 ± 0.09, b 0.73 ± 0.20,
/// E_a 63 ± 14 kJ/mol; the data set's log means ε₀ 412 t km⁻² yr⁻¹, q₀ 1 506 mm/yr, T₀ 11.1 °C; R 8.3144 J mol⁻¹ K⁻¹.
const WEST_K: f64 = 2.82;
const WEST_A: f64 = 0.37;
const WEST_B: f64 = 0.73;
const WEST_EA: f64 = 63_000.0;
const WEST_E0: f64 = 412.0;
const WEST_Q0: f64 = 1_506.0;
const WEST_T0_K: f64 = 284.25;
const GAS_R: f64 = 8.3144;
/// The rock's density to turn a lowering into a mass flux: the generator's own continental crust
/// (`vd_terrain::land::CONTINENTAL_CRUST_DENSITY_KGM3`, 2 800 kg/m³).
const ROCK_KG_M3: f64 = vd_terrain::land::CONTINENTAL_CRUST_DENSITY_KGM3;
/// The aridity byte's axis (the climate law's own, `climate::ARIDITY_WET_RATIO` / `ARIDITY_HYPER_RATIO`).
const WET_RATIO: f64 = vd_terrain::climate::ARIDITY_WET_RATIO;
const HYPER_RATIO: f64 = vd_terrain::climate::ARIDITY_HYPER_RATIO;
/// Today's per-pixel rock rule (`surface::SOIL_CRITICAL_SLOPE`, Roering 1999's 1.25), read on the node's slope as a reading.
const TODAY_SC: f64 = vd_terrain::surface::SOIL_CRITICAL_SLOPE;

// ---- THE MATERIALS (the surface design §6.1; `ground_material_picks.md`) ----------------------------------------------

const MATERIALS: [&str; 16] = [
    "basalt / gabbro",
    "granite / andesite / quartzite",
    "sandstone",
    "limestone / marble",
    "shale / slate",
    "weathered rock face (patchy soil)",
    "soil — young, stony",
    "soil — moderate",
    "soil — developed",
    "soil — strongly weathered",
    "gravel / scree",
    "alluvium / mud",
    "sand",
    "salt crust (playa)",
    "regolith",
    "glacier ice",
];
const PALETTE: [[u8; 3]; 16] = [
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
    [112, 108, 98],
    [165, 230, 255],
];
const SEA_RGB: [u8; 3] = [72, 92, 122];
const LAKE_RGB: [u8; 3] = [110, 150, 210];
const NONE_RGB: [u8; 3] = [60, 60, 60];
const M_PATCHY: usize = 5;
const M_SOIL: usize = 6;
const M_SALT: usize = 13;
const M_REGOLITH: usize = 14;
const M_ICE: usize = 15;

/// The material group of a stratum of the bed map.
fn rock_material(s: Stratum) -> usize {
    match s {
        Stratum::Basalt | Stratum::Gabbro => 0,
        Stratum::Granite | Stratum::Andesite | Stratum::Quartzite => 1,
        Stratum::Sandstone => 2,
        Stratum::Limestone | Stratum::Marble => 3,
        _ => 4,
    }
}

/// Why a node's rise has no reading.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rise {
    Read,
    Sink,
    Flat,
    Steep,
    Dry,
}

/// One land node's laws.
#[derive(Clone, Copy)]
struct Node {
    rise: Rise,
    /// U, m/yr (zero where unread).
    u: f64,
    /// α, or NaN where no air.
    alpha: f64,
    /// The weathering degree, or NaN where no water.
    degree: f64,
    /// The soil depth, m, or NaN where the soil law does not apply.
    soil_m: f64,
    /// The shares, by material.
    share: [f64; 16],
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

/// The middle of a log class's step (`log2_class(v, frac)`), by the generator's own inverse.
fn class_mid(class: u8, frac: u32) -> f64 {
    let lo = vd_terrain::fine::l1::decode_class(class, frac) as f64;
    let hi = vd_terrain::fine::l1::decode_class(class.saturating_add(1), frac) as f64;
    0.5 * (lo + hi)
}

/// Soil depth by Heimsath's transient solution, metres (never below nought: soil cannot be negative).
fn soil_depth_m(e_m_yr: f64, t_yr: f64) -> f64 {
    if e_m_yr <= 0.0 {
        return H0_M * (P0_M_YR * t_yr / H0_M).ln_1p();
    }
    let r = P0_M_YR / e_m_yr;
    let arg = r + (1.0 - r) * (-e_m_yr * t_yr / H0_M).exp();
    (H0_M * arg.ln()).max(0.0)
}

/// West et al. 2005's degree `W/(χ·ε)` for a lowering (m/yr), a runoff (mm/yr) and a temperature (K).
fn weathering_degree(e_m_yr: f64, q_mm_yr: f64, t_k: f64) -> f64 {
    if q_mm_yr <= 0.0 {
        return 0.0;
    }
    if e_m_yr <= 0.0 {
        return 1.0;
    }
    let eps = e_m_yr * ROCK_KG_M3 * 1_000.0; // t km⁻² yr⁻¹
    let wk = WEST_K
        * (eps / WEST_E0).powf(WEST_A)
        * (q_mm_yr / WEST_Q0).powf(WEST_B)
        * (-(WEST_EA / GAS_R) * (1.0 / t_k - 1.0 / WEST_T0_K)).exp();
    (wk / (CHI * eps)).min(1.0)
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
fn body(planet: u64, art: &str, out: &Path, tag: &str, map_w: u32) {
    std::fs::create_dir_all(out).expect("the output folder");
    let (body, charter) = find(planet);
    let words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let a = vd_bins::artifact_file::read(art).expect("the world reads");
    let n = lattice.node_count();
    assert_eq!(a.rows.len(), n, "the world is this body's");
    let age_yr = words.age_yr as f64;
    let has_air = words.has_air();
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
    let facies = |i: usize| a.rows[i].receiver_facies >> FACIES_SHIFT;
    let sea = |i: usize| facies(i) & FACIES_SEA != 0;
    let lake = |i: usize| facies(i) & FACIES_LAKE != 0 && !sea(i);
    let land = |i: usize| !sea(i) && !lake(i);
    let recv: Vec<u32> = (0..n)
        .map(|i| {
            let b = a.rows[i].receiver_facies;
            if b & RECEIVER_NONE != 0 {
                NO_NODE
            } else {
                lattice.neighbours(i as u32)[usize::from(b & RECEIVER_SLOT_MASK)]
            }
        })
        .collect();
    let area: Vec<f64> = (0..n as u32).map(|i| lattice.area_m2(i) as f64).collect();
    let rain: Vec<f64> = a.rows.iter().map(|r| class_mid(r.rain, 4)).collect();
    // ★ Q, the joint law's water: the rows' rain over the area that drains through each node (Kahn's order).
    let mut indeg = vec![0u32; n];
    for &r in &recv {
        if r != NO_NODE {
            indeg[r as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n as u32).filter(|&i| indeg[i as usize] == 0).collect();
    let mut q = vec![0.0f64; n];
    let mut k = 0;
    while k < order.len() {
        let i = order[k] as usize;
        q[i] += rain[i] / 1_000.0 * area[i];
        let r = recv[i];
        if r != NO_NODE {
            q[r as usize] += q[i];
            indeg[r as usize] -= 1;
            if indeg[r as usize] == 0 {
                order.push(r);
            }
        }
        k += 1;
    }
    let cycled = n - order.len();
    let mut root = vec![NO_NODE; n];
    for &i in order.iter().rev() {
        let r = recv[i as usize];
        root[i as usize] = if r == NO_NODE { i } else { root[r as usize] };
    }
    let tan = vd_terrain::body::TAN_REPOSE;
    let base = |r: usize| -> f64 {
        let z = f64::from(a.rows[r].z_m);
        if sea(r) && a.sea_m != DRY_M {
            z.max(f64::from(a.sea_m))
        } else if lake(r) && a.rows[r].water_m != DRY_M {
            z.max(f64::from(a.rows[r].water_m))
        } else {
            z
        }
    };
    let ice_bit = |i: usize| facies(i) & FACIES_ICE != 0;
    let mut nodes: Vec<Option<Node>> = vec![None; n];
    let mut today_rock = 0.0;
    let mut slope_of = vec![f64::NAN; n];
    for i in 0..n {
        if !land(i) {
            continue;
        }
        let row = a.rows[i];
        let r = recv[i];
        let p = rain[i];
        let t_k = f64::from(row.temperature) + 173.5;
        // PET from the aridity byte (`PET/P` on the UNEP axis), a bound at the axis' ends.
        let ratio = if p > 0.0 {
            let s = f64::from(row.aridity) / 255.0;
            Some((WET_RATIO.ln() + s * (HYPER_RATIO.ln() - WET_RATIO.ln())).exp())
        } else {
            None
        };
        let alpha = if !has_air {
            f64::NAN
        } else {
            ratio.map_or(0.0, |x| (1.0 / x).min(1.0))
        };
        let runoff = ratio.map_or(0.0, |x| {
            // Turc–Pike (the generator's `climate::runoff_mm_yr`) on P and PET = x·P.
            let pr = 1.0 / x;
            p - p / (1.0 + pr * pr).sqrt()
        });
        let s = if r == NO_NODE {
            f64::NAN
        } else {
            (f64::from(row.z_m) - base(r as usize)) / f64::from(lattice.chord_m(i as u32, r).max(1))
        };
        slope_of[i] = s;
        if s.is_finite() && s > 0.0 {
            let x = (s / TODAY_SC).powi(2).min(1.0);
            today_rock += x * area[i];
        }
        let (rise, u) = if r == NO_NODE {
            (Rise::Sink, 0.0)
        } else if s <= 0.0 {
            (Rise::Flat, 0.0)
        } else if s >= tan {
            (Rise::Steep, 0.0)
        } else if q[i] <= 0.0 {
            (Rise::Dry, 0.0)
        } else {
            (Rise::Read, JOINT_K_LP * q[i] * s.powf(JOINT_N))
        };
        let mut share = [0.0f64; 16];
        let mut soil_m = f64::NAN;
        let mut degree = f64::NAN;
        let rocks = |share: &mut [f64; 16], w: f64| {
            let prov = Province::from_code(row.province).unwrap_or(Province::CrystallineBasement);
            for s in prov.rocks() {
                share[rock_material(s)] += 0.25 * w;
            }
        };
        let wet = has_air && p > 0.0;
        // The closed basin's floor: the rows' own drainage ends at a land or lake sink, water reaches it, and the node is
        // its sink or one of its flats.
        let closed = root[i] != NO_NODE && !sea(root[i] as usize);
        let playa =
            wet && closed && q[root[i] as usize] > 0.0 && matches!(rise, Rise::Sink | Rise::Flat);
        if ice_bit(i) {
            share[M_ICE] = 1.0;
        } else if !has_air {
            share[M_REGOLITH] = 1.0;
        } else if !wet {
            rocks(&mut share, 1.0);
        } else if playa {
            share[M_SALT] = 1.0;
        } else if rise == Rise::Steep {
            rocks(&mut share, 1.0);
        } else {
            let e = u;
            degree = weathering_degree(e, runoff, t_k);
            let ratio_e = e / P0_M_YR;
            if ratio_e >= PATCHY_END {
                rocks(&mut share, 1.0);
                soil_m = 0.0;
            } else if ratio_e >= 1.0 {
                share[M_PATCHY] = 1.0;
                soil_m = 0.0;
            } else {
                soil_m = soil_depth_m(e, age_yr);
                let kind = ((degree * 4.0).floor() as usize).min(3);
                share[M_SOIL + kind] = 1.0;
            }
        }
        nodes[i] = Some(Node {
            rise,
            u,
            alpha,
            degree,
            soil_m,
            share,
        });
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
        // The macro sweep's own form carries the rock's erodibility over the basement's (solve.rs `JointStep`): a reading.
        let mut um: Vec<f64> = (0..n)
            .filter_map(|i| nodes[i].as_ref().map(|x| (i, x)))
            .filter(|(_, x)| x.rise == Rise::Read)
            .map(|(i, x)| {
                let pr = Province::from_code(a.rows[i].province)
                    .unwrap_or(Province::CrystallineBasement);
                let b = Province::CrystallineBasement.erodibility_q8();
                x.u * 1_000.0 * f64::from(pr.erodibility_q8()) / f64::from(b)
            })
            .collect();
        println!(
            "    U with the macro sweep's erodibility share (a reading): p10 {:.2e}  p50 {:.2e}  p90 {:.2e}",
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
        .filter(|&i| land(i) && q[i] > 0.0)
        .map(|i| {
            vd_terrain::fine::l1::decode_class(a.rows[i].discharge_log, 2) as f64 / 1_000.0 / q[i]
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
        .filter(|&i| land(i) && f64::from(a.rows[i].temperature) + 173.5 < 273.15)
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
            soil_depth_m(0.0, age_yr)
        );
        for t in [1.0e6, 1.0e7, 1.0e8, 1.0e9] {
            print!(
                "    the E → 0 limit at t = {:.0} Myr: {:.2} m;",
                t / 1.0e6,
                soil_depth_m(0.0, t)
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
    let mut mean = [0.0f64; 16];
    let mut dom = [0.0f64; 16];
    let dominant = |x: &Node| -> usize {
        let mut best = 0;
        for m in 1..16 {
            if x.share[m] > x.share[best] + 1e-12 {
                best = m;
            }
        }
        best
    };
    for i in 0..n {
        if let Some(x) = &nodes[i] {
            for (acc, sh) in mean.iter_mut().zip(x.share) {
                *acc += sh * area[i];
            }
            dom[dominant(x)] += area[i];
        }
    }
    let sum: f64 = mean.iter().sum();
    println!(
        "  S6 the shares over the land (area-weighted mean | dominant), sum {:.6}:",
        sum / land_area
    );
    for m in 0..16 {
        if mean[m] > 0.0 || dom[m] > 0.0 {
            println!(
                "    {m:>2} {:<36} {:>6.2} % | {:>6.2} %",
                MATERIALS[m],
                100.0 * mean[m] / land_area,
                100.0 * dom[m] / land_area
            );
        }
    }
    let rock_lo: f64 = (0..5).map(|m| mean[m]).sum::<f64>() / land_area;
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
                    let m = PALETTE[dominant(nd)];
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
                    let rock: f64 = (0..5).map(|m| nd.share[m]).sum();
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
            body(planet, art, out, tag, map_w);
        }
        _ => {
            eprintln!("body PLANET WORLD.art OUT_DIR TAG [MAP_W]");
            for (m, name) in MATERIALS.iter().enumerate() {
                eprintln!("  {m:>2} {name} {:?}", PALETTE[m]);
            }
        }
    }
}
