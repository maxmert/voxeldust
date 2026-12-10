//! ★ THE SOIL'S SPLIT ON THE GAME'S OWN STORED GROUND, AND THE COARSE LEVEL'S CLOSURE MEASURED (rulings B226 (3), B227 and
//! B228; the ground-split design `docs/investigation/2026-11-11/ground_split_design.md` §3.6 and §8 item 2). A bench only:
//! nothing is solved and nothing is written to the store — the finished 128 m and 16 m tiles the home planet's shard
//! solved and stored (the game's own ground: the deltas' rule, the lakes' levels, the rock law) are read back with the
//! cluster DOWN, and the generator's one ground function ([`vd_terrain::soil::tile_ground`]: the river's ground by the
//! meander belt, the hillslope's soil by the steady law) runs on both levels.
//!
//! At each stand (a macro node; the eight of the earlier benches by default) the 16 m tiles of the `(2R + 1)²` nodes about
//! it (their halos from the ring of tiles round them, where stored) and the 128 m tiles over them (and theirs):
//!
//! - **each 16 m cell's ground**: the river's share of it (its channel's and its side neighbours' meander belts,
//!   `soil::river_share`) and on the rest the hillslope's soil (bare where `s ≤ 0`: past `S_c`, or by the divergence);
//! - **each 128 m cell's ROCK SHARE** `r` — the bare hillslope's area over its 64 16 m cells (the river's ground never the
//!   hillslope law's rock) — for every 128 m cell with some hillslope at 128 m and whose 64 cells all have a ground;
//! - **the 128 m level's own fields** as predictors: its slope, its curvatures, its divergence over the production, its
//!   relief over its 3 × 3 and 5 × 5 windows, its drainage area by steepest descent over the 128 m raster held (the
//!   discharge's stand-in at one rain), its stream power `ln(A·S^n)`, its bed's rock family (the rock law's envelope class,
//!   `fine::refine::BedLaw::family_at`), its node's rise `U` (`substance::node`'s macro reading, nought where unread), its
//!   own river share at 128 m, its node's rate at 128 m (the median `ln(A·S^n)` over the node's cells under the
//!   threshold: the 16 m solve's own rate, `fine::l2`'s step 1, at one rain), and its node's PROVINCE (a categorical table:
//!   the solves read each point's beds from its own node's province, `fine::l2::solve_l2_beds`);
//! - **the closure**: each predictor alone as a MONOTONE binned table (20 quantile bins, pooled adjacent violators, the
//!   direction that fits better), and every pair of the best as a PRODUCT of two monotone tables (fitted by alternating
//!   least squares); each one's variance explained in sample and LEAVING ONE STAND OUT (the tables fitted on the other
//!   stands, the stand's own cells predicted);
//! - **the criterion** (B228 (3)): the best closure's error in each node's and each stand's mean rock share, turned into the
//!   far pixel's colour error with the node's own law colours (the client's texel words: the province's rock against the
//!   node's cover, its plants from the stored climate record), the pixel `r·rock + (1 − r)·cover` in linear light, its
//!   error the largest sRGB channel's step in 255ths (no light, no haze: the albedos as drawn);
//! - **per stand, the maps** (one pixel a 16 m cell; the 128 m maps at the same scale): `soil16_N.png` (red bare past `S_c`,
//!   orange bare by the divergence, blue all river, cyan half river or more, grey-green soil, over a hillshade),
//!   `rock128_N.png` (the
//!   measured rock share, black none to white all) and `closure128_N.png` (the closure's, left out of its own fit).
//!
//! `--node-offsets-out` (a bound): each node's mean rock share replaced by its stand's before the closure — the tiles'
//! own offsets removed — so the closure's numbers show what the rest of the field allows.
//!
//! `VD_REALM_STORE=<the home planet's store file, the cluster down> cargo run --release -p vd-bins --example soil_bench --
//! OUT_DIR [NODE …] [--radius R] [--node-offsets-out]`

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;

use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::refine::BedLaw;
use vd_terrain::fine::tile::{decode_water_levels, input_word_of};
use vd_terrain::gf::Gf;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::soil::{
    CREEP_CRITICAL_SLOPE, Ground, RIVER_WHOLE, ROCK_OVER_SOIL, SOIL_P0_M_YR, tile_ground,
};
use vd_terrain::substance::{Context, SubstanceWords};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The eight stands of the earlier benches (`surface_bench`, B211–B225): five folded-belt and basement peaks, three more.
const STANDS: [u32; 8] = [
    4_731_088, 168_007, 1_272, 5_121_968, 4_862_131, 22_095, 8_791_739, 3_297_085,
];
/// The 16 m cells a 128 m cell holds along an edge (rung 7 over rung 4).
const SUB: usize = 8;
/// The joint law's slope exponent (`solve::JOINT_N`), for the stream power.
const N_SLOPE: f64 = vd_terrain::solve::JOINT_N;
/// The quantile bins of a monotone table.
const BINS: usize = 20;
/// The predictors.
const NAMES: [&str; 14] = [
    "S",
    "k_p",
    "k_c",
    "-lap",
    "x=D/P",
    "relief3",
    "relief5",
    "lnA",
    "ln(A·S^n)",
    "family",
    "ln U",
    "river128",
    "node ln(A·S^n)",
    "province",
];
/// The province (its code): a categorical table, never pooled monotone.
const PROVINCE: usize = 13;
const P: usize = NAMES.len();

/// One paired 128 m cell: its stand, its node (the block's index), its pixel in the stand's 128 m map, its predictors, the
/// measured rock share.
#[derive(Clone)]
struct Pair {
    stand: usize,
    node: u32,
    at: usize,
    p: [f64; P],
    r: f64,
}

/// A node's law colours: its rock's and its cover's, linear.
type Colours = ([f64; 3], [f64; 3]);

/// A stand's map sides and its node colours.
struct Stand {
    node: u32,
    w128: usize,
    colours: BTreeMap<u32, Colours>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().expect("OUT_DIR [NODE …] [--radius R]").clone();
    std::fs::create_dir_all(&out).expect("the output folder");
    let radius: i32 = args
        .iter()
        .position(|a| a == "--radius")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a radius"));
    let mut skip: BTreeSet<usize> = args
        .iter()
        .position(|a| a == "--radius")
        .map(|i| BTreeSet::from([i, i + 1]))
        .unwrap_or_default();
    skip.extend(args.iter().position(|a| a == "--node-offsets-out"));
    skip.extend(args.iter().position(|a| a == "--where"));
    let named: Vec<String> = args
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(i, _)| !skip.contains(i))
        .map(|(_, a)| a.clone())
        .collect();
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    // (A stand by its node, or `at:x,y,z` — a body-frame point's node: the 2026-12-09 descent's glacier stand, B372.)
    let node_lattice = body.macro_lattice().expect("a lattice");
    let stand_nodes: Vec<u32> = if named.is_empty() {
        STANDS.to_vec()
    } else {
        named
            .iter()
            .map(|a| match a.strip_prefix("at:") {
                Some(xyz) => {
                    let v: Vec<f64> = xyz
                        .split(',')
                        .map(|c| c.parse().expect("a coordinate"))
                        .collect();
                    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    let dir = [v[0] / n, v[1] / n, v[2] / n];
                    let face = vd_seed::bend::face_of(dir);
                    let (a, b) = vd_seed::bend::face_coords(face, dir);
                    let edge = f64::from(node_lattice.edge);
                    let cell = |t: f64| {
                        (((vd_seed::bend::unbend(t) + 1.0) / 2.0 * edge).floor() as i32)
                            .clamp(0, node_lattice.edge as i32 - 1)
                    };
                    let node = node_lattice.index(face, cell(a), cell(b));
                    println!("at {xyz}: node {node}");
                    node
                }
                None => a.parse().expect("a node"),
            })
            .collect()
    };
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
    // (`--where`, 2026-12-09: each stand's eye 1 500 m over its node's ground, a body-frame point for a pose — the place the 16 m
    // tiles round a stand are solved by a view's want; then nothing else.)
    if args.iter().any(|a| a == "--where") {
        for &node in &stand_nodes {
            let g = lattice.direction(node).map(|w| w.raw() as f64);
            let n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let r =
                body.ladder().radius_m() + f64::from(artifact.rows[node as usize].z_m) + 1_500.0;
            println!(
                "WHERE {node} {:.3},{:.3},{:.3}",
                g[0] / n * r,
                g[1] / n * r,
                g[2] / n * r
            );
        }
        return;
    }
    let sub_words = SubstanceWords::of(&words);
    let climate = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .and_then(|w| vd_terrain::substance::CoverClimate::new(&w, &sub_words, artifact.sea_m));
    let ctx = Context {
        lattice: &lattice,
        rows: &artifact,
        sea_m: artifact.sea_m,
        words: sub_words,
    };
    let beds = BedLaw::new(&body, artifact.sea_m);
    let production = ROCK_OVER_SOIL * SOIL_P0_M_YR;
    println!(
        "THE SOIL'S SPLIT (B228: the river's ground out; Oregon's constants): production {production:.3e} m/yr, S_c \
         {CREEP_CRITICAL_SLOPE}; {} stands, radius {radius}; the plants' climate record {}",
        stand_nodes.len(),
        if climate.is_some() {
            "read"
        } else {
            "NOT STORED (the cover is the soil alone)"
        }
    );
    let mut pairs: Vec<Pair> = Vec::new();
    let mut stands: Vec<Stand> = Vec::new();
    let mut summaries: Vec<String> = Vec::new();
    for (si, &stand_node) in stand_nodes.iter().enumerate() {
        let (face, ni, nj) = lattice.split(stand_node);
        let edge = lattice.edge as i32;
        let on = |i: i32, j: i32, n: i32| (0..n).contains(&i) && (0..n).contains(&j);
        let nodes = (2 * radius + 1) as usize;
        let block: Vec<(i32, i32)> = (-radius..=radius)
            .flat_map(|dy| (-radius..=radius).map(move |dx| (ni + dx, nj + dy)))
            .collect();
        let l2_keys: Vec<TileKey> = (-radius - 1..=radius + 1)
            .flat_map(|dy| (-radius - 1..=radius + 1).map(move |dx| (ni + dx, nj + dy)))
            .filter(|&(i, j)| on(i, j, edge))
            .map(|(i, j)| TileKey { face, tx: i, ty: j })
            .collect();
        let l1_edge = edge >> 3;
        let mut l1_keys: BTreeSet<TileKey> = BTreeSet::new();
        for &(i, j) in block.iter().filter(|&&(i, j)| on(i, j, edge)) {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (ti, tj) = ((i >> 3) + dx, (j >> 3) + dy);
                    if on(ti, tj, l1_edge) {
                        l1_keys.insert(TileKey {
                            face,
                            tx: ti,
                            ty: tj,
                        });
                    }
                }
            }
        }
        let l2 = load(&store, FineLevel::L2, &body, &lattice, &artifact, &l2_keys);
        let l1_list: Vec<TileKey> = l1_keys.iter().copied().collect();
        let l1 = load(&store, FineLevel::L1, &body, &lattice, &artifact, &l1_list);
        let side2 = l2.side();
        let side1 = l1.side();
        let w16 = nodes * side2;
        let w128 = w16 / SUB;
        // ---- THE 128 m RASTER over the held 128 m tiles: heights, D8 area, relief ------------------------------------------
        let (tx0, ty0) = (
            l1_list.iter().map(|k| k.tx).min().unwrap_or(0),
            l1_list.iter().map(|k| k.ty).min().unwrap_or(0),
        );
        let (tx1, ty1) = (
            l1_list.iter().map(|k| k.tx).max().unwrap_or(0),
            l1_list.iter().map(|k| k.ty).max().unwrap_or(0),
        );
        let rw = (tx1 - tx0 + 1) as usize * side1;
        let rh = (ty1 - ty0 + 1) as usize * side1;
        let (rx0, ry0) = (tx0 as i64 * side1 as i64, ty0 as i64 * side1 as i64);
        let z1: Vec<f64> = (0..rw * rh)
            .map(|k| {
                l1.sample0(face, rx0 + (k % rw) as i64, ry0 + (k / rw) as i64)
                    .map_or(f64::NAN, |q| f64::from(q) / 4.0)
            })
            .collect();
        let area = d8_area(&z1, rw, 128.0);
        let relief = |gx: i64, gy: i64, r: i64| -> f64 {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for dy in -r..=r {
                for dx in -r..=r {
                    let (x, y) = (gx + dx - rx0, gy + dy - ry0);
                    if x < 0 || y < 0 || x >= rw as i64 || y >= rh as i64 {
                        return f64::NAN;
                    }
                    let v = z1[y as usize * rw + x as usize];
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            hi - lo
        };
        // ---- THE 128 m GROUND over the block -----------------------------------------------------------------------------
        let mut l1_ground: BTreeMap<TileKey, Vec<Option<Ground>>> = BTreeMap::new();
        for &(i, j) in &block {
            let key = TileKey {
                face,
                tx: i >> 3,
                ty: j >> 3,
            };
            if on(i, j, edge)
                && !l1_ground.contains_key(&key)
                && let Some(p) = tile_ground(&l1, key)
            {
                l1_ground.insert(key, p);
            }
        }
        let mut z16 = vec![f64::NAN; w16 * w16];
        let mut cls16 = vec![0u8; w16 * w16];
        // ★ B373's RATE LAW (the owner: "Erosion-rate law"): the node's rock lowering `U` (`substance::node`'s `rise_of`, the one rate
        // every level and both hosts read), bilinear in `ln U` between the node centres at each 16 m cell; bare where it passes
        // Oregon's P₀ (rock units: the soil law's own line, `D ≥ (ρr/ρs)·P₀`) — (L1) alone, (L2) save the hollows (the cell's
        // `−∇²z < 0`: the soil gathers); the node's step today (Tennessee's P₀, `E/P₀ ≥ 2` or the threshold slope) beside them.
        let mut cls_rate = vec![0u8; w16 * w16];
        let (mut hill_rate, mut bare_l1, mut bare_l2, mut bare_node) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut node_rates: Vec<(u32, f64, bool)> = Vec::new();
        let u_at = |n: u32| -> (f64, bool) {
            match vd_terrain::substance::node(&ctx, n, None) {
                Some(vd_terrain::substance::Ground::Land(nd)) => (
                    nd.u_m_yr.to_f64(),
                    nd.shares[..vd_terrain::substance::ROCK_MATERIALS]
                        .iter()
                        .map(|&x| f64::from(x))
                        .sum::<f64>()
                        > 0.5 * f64::from(vd_terrain::substance::SHARE_ONE),
                ),
                _ => (f64::NAN, false),
            }
        };
        let mut rock_map = vec![f64::NAN; w128 * w128];
        // Areas in cells: the ground held, the river's share, the hillslope's, its bare part, that part past S_c; the marks.
        let (mut n16, mut river16, mut bare16, mut steep16) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut marks: Vec<i32> = Vec::new();
        let mut held16 = 0usize;
        let mut colours = BTreeMap::new();
        for (b, &(i, j)) in block.iter().enumerate() {
            let (bx, by) = (b % nodes, b / nodes);
            if !on(i, j, edge) {
                continue;
            }
            let key = TileKey { face, tx: i, ty: j };
            let Some(plane) = tile_ground(&l2, key) else {
                continue;
            };
            held16 += 1;
            let node = lattice.index(face, i, j);
            colours.insert(node, node_colours(&ctx, &lattice, climate.as_ref(), node));
            let province =
                vd_terrain::strata::Province::from_code(artifact.rows[node as usize].province)
                    .unwrap_or(vd_terrain::strata::DEFAULT_PROVINCE);
            let u = match vd_terrain::substance::node(&ctx, node, None) {
                Some(vd_terrain::substance::Ground::Land(n)) => n.u_m_yr.to_f64(),
                _ => 0.0,
            };
            // (The rate law's four nodes round each cell: this node and its neighbours toward the cell; ln U bilinear.)
            let (u0, node_bare) = u_at(node);
            node_rates.push((node, u0, node_bare));
            let lnu = |n: u32| -> f64 { u_at(n).0.max(1.0e-12).ln() };
            let nb = |di: i32, dj: i32| -> f64 {
                if on(i + di, j + dj, edge) {
                    lnu(lattice.index(face, i + di, j + dj))
                } else {
                    u0.max(1.0e-12).ln()
                }
            };
            let ln_grid = [
                [nb(-1, -1), nb(0, -1), nb(1, -1)],
                [nb(-1, 0), u0.max(1.0e-12).ln(), nb(1, 0)],
                [nb(-1, 1), nb(0, 1), nb(1, 1)],
            ];
            for y in 0..side2 {
                for x in 0..side2 {
                    let k = y * side2 + x;
                    let m = (by * side2 + y) * w16 + bx * side2 + x;
                    let gx = i64::from(i) * side2 as i64 + x as i64;
                    let gy = i64::from(j) * side2 as i64 + y as i64;
                    z16[m] = l2
                        .sample0(face, gx, gy)
                        .map_or(f64::NAN, |q| f64::from(q) / 4.0);
                    if let Some(mk) = l2.wet0(face, gx, gy).filter(|&v| v > 0) {
                        marks.push(mk);
                    }
                    if let Some(g) = plane[k] {
                        let fx = (x as f64 + 0.5) / side2 as f64 - 0.5;
                        let fy = (y as f64 + 0.5) / side2 as f64 - 0.5;
                        let (sx, sy) = (if fx < 0.0 { 0 } else { 2 }, if fy < 0.0 { 0 } else { 2 });
                        let (wx, wy) = (fx.abs(), fy.abs());
                        let l = (1.0 - wx) * (1.0 - wy) * ln_grid[1][1]
                            + wx * (1.0 - wy) * ln_grid[1][sx]
                            + (1.0 - wx) * wy * ln_grid[sy][1]
                            + wx * wy * ln_grid[sy][sx];
                        let e = l.exp();
                        let hill = 1.0 - f64::from(g.river) / f64::from(RIVER_WHOLE);
                        hill_rate += hill;
                        let past = e >= SOIL_P0_M_YR;
                        let hollow = g.soil.is_some_and(|c| (c.k_p + c.k_c).to_f64() < 0.0);
                        if past {
                            bare_l1 += hill;
                        }
                        if past && !hollow {
                            bare_l2 += hill;
                        }
                        if node_bare {
                            bare_node += hill;
                        }
                        cls_rate[m] = if g.river >= RIVER_WHOLE / 2 {
                            4
                        } else if past && !hollow {
                            1
                        } else if past {
                            2
                        } else {
                            3
                        };
                    }
                    cls16[m] = match plane[k] {
                        None => 0,
                        Some(g) => {
                            let river = f64::from(g.river) / f64::from(RIVER_WHOLE);
                            n16 += 1.0;
                            river16 += river;
                            let rock = g.rock_share().to_f64();
                            bare16 += rock;
                            let steep = g
                                .soil
                                .is_some_and(|c| c.slope.to_f64() >= CREEP_CRITICAL_SLOPE);
                            if steep {
                                steep16 += rock;
                            }
                            match (river >= 0.5, g.soil) {
                                (true, _) if g.river >= RIVER_WHOLE => 4,
                                (true, _) => 5,
                                (false, Some(c)) if c.is_bare() && steep => 1,
                                (false, Some(c)) if c.is_bare() => 2,
                                _ => 3,
                            }
                        }
                    };
                }
            }
            // The 128 m cells under this node: the hillslope's at 128 m (some hillslope, its soil read) with all 64 16 m cells
            // held; the node's own rate at 128 m first (the 16 m solve's: the joint law read backwards over the links under
            // the threshold, here `ln(A·S^n)` at one rain, the median).
            let per = side2 / SUB;
            let at128 = |a2: usize, b2: usize| -> (usize, usize, Option<Ground>) {
                let gx = i as usize * per + a2;
                let gy = j as usize * per + b2;
                let l1key = TileKey {
                    face,
                    tx: (gx / side1) as i32,
                    ty: (gy / side1) as i32,
                };
                let idx = (gy % side1) * side1 + gx % side1;
                (gx, gy, l1_ground.get(&l1key).and_then(|p| p[idx]))
            };
            let tan35 = vd_terrain::body::TAN_REPOSE;
            let mut rates: Vec<f64> = Vec::new();
            for b2 in 0..per {
                for a2 in 0..per {
                    let (gx, gy, g) = at128(a2, b2);
                    let Some(c) = g.and_then(|g| g.soil) else {
                        continue;
                    };
                    let sl = c.slope.to_f64();
                    if sl > 0.0 && sl < tan35 {
                        let a = area[(gy as i64 - ry0) as usize * rw + (gx as i64 - rx0) as usize];
                        rates.push((a * sl.powf(N_SLOPE)).ln());
                    }
                }
            }
            rates.sort_by(f64::total_cmp);
            let node_rate = rates.get(rates.len() / 2).copied().unwrap_or(f64::NAN);
            for b2 in 0..per {
                for a2 in 0..per {
                    let (gx, gy, g) = at128(a2, b2);
                    let m = (by * per + b2) * w128 + bx * per + a2;
                    let Some((own, river128)) = g.and_then(|g| g.soil.map(|c| (c, g.river))) else {
                        continue;
                    };
                    let (mut bare, mut whole) = (0.0f64, true);
                    for v in 0..SUB {
                        for uu in 0..SUB {
                            let k = (b2 * SUB + v) * side2 + a2 * SUB + uu;
                            match plane[k] {
                                Some(g) => bare += g.rock_share().to_f64(),
                                None => whole = false,
                            }
                        }
                    }
                    if !whole {
                        continue;
                    }
                    let r = bare / (SUB * SUB) as f64;
                    rock_map[m] = r;
                    let (gxi, gyi) = (gx as i64, gy as i64);
                    let s = own.slope.to_f64();
                    let a = area[(gyi - ry0) as usize * rw + (gxi - rx0) as usize];
                    let h = z1[(gyi - ry0) as usize * rw + (gxi - rx0) as usize];
                    let x = if s >= CREEP_CRITICAL_SLOPE {
                        f64::INFINITY
                    } else {
                        own.divergence.to_f64() / production
                    };
                    let family = beds.family_at(Gf::from_f64(h), province) as f64;
                    pairs.push(Pair {
                        stand: si,
                        node,
                        at: m,
                        p: [
                            s,
                            own.k_p.to_f64(),
                            own.k_c.to_f64(),
                            (own.k_p + own.k_c).to_f64(),
                            x,
                            relief(gxi, gyi, 1),
                            relief(gxi, gyi, 2),
                            a.ln(),
                            (a * s.max(1.0e-4).powf(N_SLOPE)).ln(),
                            family,
                            u.max(1.0e-9).ln(),
                            f64::from(river128) / f64::from(RIVER_WHOLE),
                            node_rate,
                            f64::from(province.code()),
                        ],
                        r,
                    });
                }
            }
        }
        let mine: Vec<&Pair> = pairs.iter().filter(|p| p.stand == si).collect();
        marks.sort_unstable();
        let mq = |f: f64| {
            marks
                .get(((marks.len().max(1) - 1) as f64 * f) as usize)
                .copied()
                .unwrap_or(0)
        };
        let line = format!(
            "stand {stand_node} ({face:?} {ni},{nj}): 16 m tiles {held16} of {}; {:.0} cells of ground: marked wet {:.1} % \
             (the marks' p10/p50/p90 {}/{}/{} of 255, whole {:.1} %); the RIVER's share {:.1} %; HILLSLOPE BARE {:.2} % of \
             the hillslope ({:.2} % past S_c, {:.2} % by the divergence) = {:.2} % of the ground; {} paired 128 m cells, \
             their rock share {:.2} %",
            nodes * nodes,
            n16,
            100.0 * marks.len() as f64 / n16.max(1.0),
            mq(0.1),
            mq(0.5),
            mq(0.9),
            100.0 * marks.iter().filter(|&&v| v >= 255).count() as f64 / n16.max(1.0),
            100.0 * river16 / n16.max(1.0),
            100.0 * bare16 / (n16 - river16).max(1.0),
            100.0 * steep16 / (n16 - river16).max(1.0),
            100.0 * (bare16 - steep16) / (n16 - river16).max(1.0),
            100.0 * bare16 / n16.max(1.0),
            mine.len(),
            100.0 * mean(mine.iter().map(|p| p.r))
        );
        println!("{line}");
        summaries.push(line);
        let us: Vec<String> = node_rates
            .iter()
            .map(|(n, u, b)| format!("{n}:{:.0}{}", u * 1.0e6, if *b { "R" } else { "" }))
            .collect();
        // ★ B374 (the owner: "Production by climate"): each node's own P₀ by Norton, Molnar & Schlunegger 2014's eq. 7 re-referenced
        // at the Oregon Coast Range (268 m/Myr at 1 700 mm/yr and 282.15 K; Ea 77 kJ/mol): P₀ = 268·(W/1700)·exp(−Ea/R·(1/T − 1/T₀)),
        // W the node's rain; the node's E over it.
        let clim: Vec<String> = node_rates
            .iter()
            .filter_map(|(n, u, _)| {
                let row = artifact.rows.get(*n as usize)?;
                let w = vd_terrain::substance::rain_mm_yr(*row).to_f64();
                let t = vd_terrain::substance::temperature_k(*row).to_f64();
                let p0 =
                    268.0 * (w / 1700.0) * (-(77_000.0 / 8.314) * (1.0 / t - 1.0 / 282.15)).exp();
                Some(format!(
                    "{n}: T {:.1}°C W {:.0} mm P₀ {:.0} E/P₀ {:.2}",
                    t - 273.15,
                    w,
                    p0,
                    u * 1.0e6 / p0.max(1.0e-9)
                ))
            })
            .collect();
        println!("  B374 CLIMATE P₀ stand {stand_node}: {}", clim.join(" | "));
        println!(
            "  B373 RATE LAW stand {stand_node}: hillslope bare — L1 (U past Oregon's P₀ {:.0} m/Myr) {:.1} %, L2 (save the hollows) \
             {:.1} %, the node's step today {:.1} %; nodes' U (m/Myr, R = the node's step bare): {}",
            SOIL_P0_M_YR * 1.0e6,
            100.0 * bare_l1 / hill_rate.max(1.0),
            100.0 * bare_l2 / hill_rate.max(1.0),
            100.0 * bare_node / hill_rate.max(1.0),
            us.join(" ")
        );
        write_soil16(
            &format!("{out}/rate16_{stand_node}.png"),
            w16,
            &z16,
            &cls_rate,
        );
        write_soil16(&format!("{out}/soil16_{stand_node}.png"), w16, &z16, &cls16);
        write_grey(&format!("{out}/rock128_{stand_node}.png"), w128, &rock_map);
        stands.push(Stand {
            node: stand_node,
            w128,
            colours,
        });
    }
    if pairs.is_empty() {
        println!("no paired cells: the store holds no 16 m tiles at these stands");
        return;
    }
    if args.iter().any(|a| a == "--node-offsets-out") {
        // ★ THE BOUND: each node's mean rock share replaced by its stand's (the tiles' offsets removed), the closure again.
        let mut by: BTreeMap<(usize, u32), (f64, usize)> = BTreeMap::new();
        let mut st: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
        for p in &pairs {
            let x = by.entry((p.stand, p.node)).or_insert((0.0, 0));
            x.0 += p.r;
            x.1 += 1;
            let y = st.entry(p.stand).or_insert((0.0, 0));
            y.0 += p.r;
            y.1 += 1;
        }
        for p in &mut pairs {
            let (s, n) = by[&(p.stand, p.node)];
            let (t, m) = st[&p.stand];
            p.r = p.r - s / n as f64 + t / m as f64;
        }
        println!("\n--node-offsets-out: each node's mean rock share replaced by its stand's");
    }
    closure(&out, &pairs, &stands, &summaries);
}

/// ★ THE CLOSURE: every predictor's monotone table, the products of the best pairs, the left-out validation, and the far
/// pixel's colour error by the best.
fn closure(out: &str, pairs: &[Pair], stands: &[Stand], summaries: &[String]) {
    let n_st = stands.len();
    let mut f = std::fs::File::create(format!("{out}/soil_closure.tsv")).expect("the table");
    writeln!(
        f,
        "# THE COARSE LEVEL'S CLOSURE (B228): each 128 m hillslope cell's rock share from its 16 m cells; {} cells, {n_st} \
         stands",
        pairs.len()
    )
    .expect("a line");
    for s in summaries {
        writeln!(f, "# {s}").expect("a line");
    }
    let ys: Vec<f64> = pairs.iter().map(|p| p.r).collect();
    let ybar = mean(ys.iter().copied());
    let sst: f64 = ys.iter().map(|y| (y - ybar).powi(2)).sum();
    println!(
        "\nTHE ROCK SHARE over {} paired 128 m cells: mean {:.2} %, sd {:.3}",
        pairs.len(),
        100.0 * ybar,
        (sst / ys.len() as f64).sqrt()
    );
    // Each predictor alone: in sample and left out.
    let fit_one = |train: &[usize], k: usize| Table::fit(pairs, train, k);
    let all: Vec<usize> = (0..pairs.len()).collect();
    let by_stand: Vec<Vec<usize>> = (0..n_st)
        .map(|s| {
            all.iter()
                .copied()
                .filter(|&i| pairs[i].stand == s)
                .collect()
        })
        .collect();
    let others = |s: usize| -> Vec<usize> {
        all.iter()
            .copied()
            .filter(|&i| pairs[i].stand != s)
            .collect()
    };
    let r2 = |pred: &[f64]| {
        1.0 - ys
            .iter()
            .zip(pred)
            .map(|(y, q)| (y - q).powi(2))
            .sum::<f64>()
            / sst
    };
    println!(
        "\nEACH PREDICTOR ALONE (a monotone table of {BINS} quantile bins): R² in sample | left one stand out"
    );
    writeln!(f, "\n# one predictor: name\tdirection\tR2_in\tR2_loo").expect("a line");
    let mut singles: Vec<(usize, f64, f64)> = Vec::new();
    for (k, name) in NAMES.iter().enumerate() {
        let t = fit_one(&all, k);
        let pin: Vec<f64> = pairs.iter().map(|p| t.at(p.p[k])).collect();
        let mut loo = vec![0.0; pairs.len()];
        for (s, idx) in by_stand.iter().enumerate() {
            let ts = fit_one(&others(s), k);
            for &i in idx {
                loo[i] = ts.at(pairs[i].p[k]);
            }
        }
        let (a, b) = (r2(&pin), r2(&loo));
        println!(
            "  {:>10}: {} {:.3} | {:.3}",
            name,
            if t.rising { "rising " } else { "falling" },
            a,
            b
        );
        writeln!(f, "{name}\t{}\t{a:.4}\t{b:.4}", t.rising).expect("a line");
        singles.push((k, a, b));
    }
    // The products of two monotone tables over the six best alone.
    let mut best_singles = singles.clone();
    best_singles.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut top: Vec<usize> = best_singles.iter().take(6).map(|s| s.0).collect();
    if !top.contains(&PROVINCE) {
        top.push(PROVINCE);
    }
    println!(
        "\nPRODUCTS OF TWO MONOTONE TABLES (the six best alone, every pair): R² in sample | left one stand out"
    );
    writeln!(f, "\n# two predictors (a product): a\tb\tR2_in\tR2_loo").expect("a line");
    let mut best: (Vec<usize>, f64, f64) = (
        vec![best_singles[0].0],
        best_singles[0].1,
        best_singles[0].2,
    );
    for (ia, &ka) in top.iter().enumerate() {
        for &kb in top.iter().skip(ia + 1) {
            let t = Product::fit(pairs, &all, ka, kb);
            let pin: Vec<f64> = pairs.iter().map(|p| t.at(p)).collect();
            let mut loo = vec![0.0; pairs.len()];
            for (s, idx) in by_stand.iter().enumerate() {
                let ts = Product::fit(pairs, &others(s), ka, kb);
                for &i in idx {
                    loo[i] = ts.at(&pairs[i]);
                }
            }
            let (a, b) = (r2(&pin), r2(&loo));
            println!("  {:>10} × {:<10}: {a:.3} | {b:.3}", NAMES[ka], NAMES[kb]);
            writeln!(f, "{}\t{}\t{a:.4}\t{b:.4}", NAMES[ka], NAMES[kb]).expect("a line");
            if b > best.2 {
                best = (vec![ka, kb], a, b);
            }
        }
    }
    let names: Vec<&str> = best.0.iter().map(|&k| NAMES[k]).collect();
    println!(
        "\nTHE BEST CLOSURE: {} — R² in sample {:.3}, left one stand out {:.3}",
        names.join(" × "),
        best.1,
        best.2
    );
    // Its left-out predictions, and the tables written.
    let predict = |train: &[usize]| -> Box<dyn Fn(&Pair) -> f64> {
        if best.0.len() == 1 {
            let t = Table::fit(pairs, train, best.0[0]);
            let k = best.0[0];
            Box::new(move |p: &Pair| t.at(p.p[k]))
        } else {
            let t = Product::fit(pairs, train, best.0[0], best.0[1]);
            Box::new(move |p: &Pair| t.at(p))
        }
    };
    let mut loo = vec![0.0; pairs.len()];
    for (s, idx) in by_stand.iter().enumerate() {
        let g = predict(&others(s));
        for &i in idx {
            loo[i] = g(&pairs[i]);
        }
    }
    let inside: Vec<f64> = {
        let g = predict(&all);
        pairs.iter().map(&g).collect()
    };
    // How much of the closure's unexplained variance is the nodes' (the tiles') own offsets: the between-node part of the
    // left-out residuals' squares.
    let between = |v: &[f64]| -> f64 {
        let mut by: BTreeMap<(usize, u32), (f64, usize)> = BTreeMap::new();
        for (p, e) in pairs.iter().zip(v) {
            let x = by.entry((p.stand, p.node)).or_insert((0.0, 0));
            x.0 += e;
            x.1 += 1;
        }
        let total: f64 = v.iter().map(|e| e * e).sum();
        by.values().map(|&(s, n)| s * s / n as f64).sum::<f64>() / total
    };
    let resid: Vec<f64> = pairs.iter().zip(&loo).map(|(p, q)| p.r - q).collect();
    let centred: Vec<f64> = ys.iter().map(|y| y - ybar).collect();
    println!(
        "THE NODES' OWN OFFSETS: {:.1} % of the rock share's variance lies between nodes; {:.1} % of the best closure's \
         left-out residual variance does (the tiles' offsets the 128 m fields do not explain)",
        100.0 * between(&centred),
        100.0 * between(&resid)
    );
    writeln!(
        f,
        "\n# the best closure's tables (all stands): bin_lo\tbin_hi\tvalue"
    )
    .expect("a line");
    if best.0.len() == 1 {
        Table::fit(pairs, &all, best.0[0]).write(&mut f, NAMES[best.0[0]]);
    } else {
        let t = Product::fit(pairs, &all, best.0[0], best.0[1]);
        t.a.write(&mut f, NAMES[best.0[0]]);
        t.b.write(&mut f, NAMES[best.0[1]]);
    }
    // ---- THE CRITERION: the far pixel's colour error by node and by stand -----------------------------------------------
    let mut node_levels: Vec<(usize, u32, f64, f64, f64)> = Vec::new();
    let mut nodes: BTreeMap<(usize, u32), (f64, f64, usize)> = BTreeMap::new();
    let mut inside_levels: Vec<f64> = Vec::new();
    let mut inside_nodes: BTreeMap<(usize, u32), (f64, f64, usize)> = BTreeMap::new();
    for (i, p) in pairs.iter().enumerate() {
        let e = nodes.entry((p.stand, p.node)).or_insert((0.0, 0.0, 0));
        e.0 += p.r;
        e.1 += loo[i];
        e.2 += 1;
        let e = inside_nodes
            .entry((p.stand, p.node))
            .or_insert((0.0, 0.0, 0));
        e.0 += p.r;
        e.1 += inside[i];
        e.2 += 1;
    }
    for (&(s, node), &(sr, sp, n)) in &inside_nodes {
        if let Some(&(rock, cover)) = stands[s].colours.get(&node) {
            inside_levels.push(levels(rock, cover, sr / n as f64, sp / n as f64));
        }
    }
    inside_levels.sort_by(f64::total_cmp);
    writeln!(
        f,
        "\n# the far pixel by node: stand\tnode\tcells\tr\tr_closure\tlevels"
    )
    .expect("a line");
    for (&(s, node), &(sr, sp, n)) in &nodes {
        let (r, q) = (sr / n as f64, sp / n as f64);
        let Some(&(rock, cover)) = stands[s].colours.get(&node) else {
            continue;
        };
        let lv = levels(rock, cover, r, q);
        node_levels.push((s, node, r, q, lv));
        writeln!(
            f,
            "{}\t{node}\t{n}\t{r:.5}\t{q:.5}\t{lv:.3}",
            stands[s].node
        )
        .expect("a line");
    }
    let mut lv: Vec<f64> = node_levels.iter().map(|n| n.4).collect();
    lv.sort_by(f64::total_cmp);
    let q = |f: f64| lv[((lv.len() - 1) as f64 * f).round() as usize];
    println!(
        "\nTHE FAR PIXEL (a node's mean, the closure left out of its own stand): over {} nodes the colour error median {:.2}, \
         90th {:.2}, worst {:.2} display levels; {:.1} % of the nodes past one level",
        lv.len(),
        q(0.5),
        q(0.9),
        lv.last().copied().unwrap_or(0.0),
        100.0 * lv.iter().filter(|&&v| v > 1.0).count() as f64 / lv.len().max(1) as f64
    );
    let qi = |f: f64| inside_levels[((inside_levels.len() - 1) as f64 * f).round() as usize];
    println!(
        "  (the closure fitted on every stand, in sample: median {:.2}, 90th {:.2}, worst {:.2}; {:.1} % past one level)",
        qi(0.5),
        qi(0.9),
        inside_levels.last().copied().unwrap_or(0.0),
        100.0 * inside_levels.iter().filter(|&&v| v > 1.0).count() as f64
            / inside_levels.len().max(1) as f64
    );
    println!("THE REGIONAL BIAS by stand (its cells' mean, its nodes' mean colours):");
    writeln!(f, "\n# by stand: stand\tcells\tr\tr_closure\tlevels").expect("a line");
    for (s, st) in stands.iter().enumerate() {
        let idx = &by_stand[s];
        if idx.is_empty() {
            continue;
        }
        let r = mean(idx.iter().map(|&i| pairs[i].r));
        let qv = mean(idx.iter().map(|&i| loo[i]));
        // The stand's colours: its nodes' means.
        let cs: Vec<&Colours> = st.colours.values().collect();
        let avg = |pick: fn(&Colours) -> [f64; 3]| -> [f64; 3] {
            let mut a = [0.0; 3];
            for c in &cs {
                for (k, v) in pick(c).iter().enumerate() {
                    a[k] += v / cs.len() as f64;
                }
            }
            a
        };
        let lvl = levels(avg(|c| c.0), avg(|c| c.1), r, qv);
        println!(
            "  stand {}: {} cells, rock share {:.2} %, the closure's {:.2} %, the colour's error {:.2} levels",
            st.node,
            idx.len(),
            100.0 * r,
            100.0 * qv,
            lvl
        );
        writeln!(f, "{}\t{}\t{r:.5}\t{qv:.5}\t{lvl:.3}", st.node, idx.len()).expect("a line");
    }
    for (s, st) in stands.iter().enumerate() {
        let mut map = vec![f64::NAN; st.w128 * st.w128];
        for &i in &by_stand[s] {
            map[pairs[i].at] = loo[i];
        }
        write_grey(&format!("{out}/closure128_{}.png", st.node), st.w128, &map);
    }
    println!(
        "\nwritten: {out}/soil_closure.tsv and the maps soil16_N, rock128_N, closure128_N .png"
    );
}

/// The far pixel's error in display levels: the largest sRGB channel's step, in 255ths, between `r·rock + (1 − r)·cover` and
/// the same at `q` (linear light).
fn levels(rock: [f64; 3], cover: [f64; 3], r: f64, q: f64) -> f64 {
    let srgb = |c: f64| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    };
    (0..3)
        .map(|k| {
            let a = r * rock[k] + (1.0 - r) * cover[k];
            let b = q * rock[k] + (1.0 - q) * cover[k];
            (srgb(a) - srgb(b)).abs() * 255.0
        })
        .fold(0.0, f64::max)
}

/// A node's law colours as the client draws a texel on it alone: the province's rock and the node's cover (its soils and
/// its plants), linear.
fn node_colours(
    ctx: &Context<'_>,
    lattice: &MacroLattice,
    climate: Option<&vd_terrain::substance::CoverClimate>,
    node: u32,
) -> Colours {
    let Some(g) = vd_terrain::substance::node(ctx, node, None) else {
        return ([0.0; 3], [0.0; 3]);
    };
    let d = lattice.direction(node);
    let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dir = v.map(|x| Gf::from_f64(x / len));
    let plants = match (&g, climate, ctx.rows.row(node)) {
        (vd_terrain::substance::Ground::Land(n), Some(c), Some(row)) => c.cover(dir, row, n),
        _ => None,
    };
    let w = vd_client::substance::texel_words(&[(
        1.0,
        Some(vd_client::substance::node_draw_with(g, plants)),
    )]);
    (w.rock, w.cover)
}

/// ★ A MONOTONE TABLE on one predictor: quantile bins and their pooled values, rising or falling.
struct Table {
    k: usize,
    edges: Vec<f64>,
    value: Vec<f64>,
    rising: bool,
}

impl Table {
    /// The table of predictor `k` over the cells `train`: [`BINS`] quantile bins, each the mean rock share, made monotone by
    /// pooling adjacent violators in the direction with the smaller squared error.
    fn fit(pairs: &[Pair], train: &[usize], k: usize) -> Table {
        let edges = edges_of(pairs, train, k);
        let mut sums = vec![(0.0f64, 0.0f64); edges.len() + 1];
        for &i in train {
            let b = bin(&edges, pairs[i].p[k]);
            sums[b].0 += pairs[i].r;
            sums[b].1 += 1.0;
        }
        if k == PROVINCE {
            let all = sums.iter().map(|s| s.0).sum::<f64>()
                / sums.iter().map(|s| s.1).sum::<f64>().max(1.0);
            return Table {
                k,
                value: sums
                    .iter()
                    .map(|&(y, n)| if n > 0.0 { y / n } else { all })
                    .collect(),
                edges,
                rising: true,
            };
        }
        let up = pav(&sums, true);
        let down = pav(&sums, false);
        let sse = |v: &[f64]| -> f64 {
            train
                .iter()
                .map(|&i| (pairs[i].r - v[bin(&edges, pairs[i].p[k])]).powi(2))
                .sum()
        };
        let rising = sse(&up) <= sse(&down);
        Table {
            k,
            value: if rising { up } else { down },
            edges,
            rising,
        }
    }

    fn at(&self, v: f64) -> f64 {
        self.value[bin(&self.edges, v)]
    }

    fn write(&self, f: &mut std::fs::File, name: &str) {
        for (b, v) in self.value.iter().enumerate() {
            let lo = if b == 0 {
                f64::NEG_INFINITY
            } else {
                self.edges[b - 1]
            };
            let hi = self.edges.get(b).copied().unwrap_or(f64::INFINITY);
            writeln!(f, "{name}\t{lo:.5}\t{hi:.5}\t{v:.5}").expect("a line");
        }
    }
}

/// ★ A PRODUCT OF TWO MONOTONE TABLES, `a(p_ka)·b(p_kb)`, fitted by alternating least squares, each table pooled monotone.
struct Product {
    a: Table,
    b: Table,
}

impl Product {
    fn fit(pairs: &[Pair], train: &[usize], ka: usize, kb: usize) -> Product {
        let mut a = Table::fit(pairs, train, ka);
        let mut b = Table {
            k: kb,
            edges: edges_of(pairs, train, kb),
            value: Vec::new(),
            rising: true,
        };
        b.value = vec![1.0; b.edges.len() + 1];
        for _ in 0..12 {
            // b given a: b_j = Σ y·a / Σ a² over its bin, then pooled (weights Σ a²).
            let mut s = vec![(0.0f64, 0.0f64); b.value.len()];
            for &i in train {
                let x = a.at(pairs[i].p[ka]);
                let j = bin(&b.edges, pairs[i].p[kb]);
                s[j].0 += pairs[i].r * x;
                s[j].1 += x * x;
            }
            (b.value, b.rising) = fit_ratio(&s, kb);
            let mut s = vec![(0.0f64, 0.0f64); a.value.len()];
            for &i in train {
                let x = b.at(pairs[i].p[kb]);
                let j = bin(&a.edges, pairs[i].p[ka]);
                s[j].0 += pairs[i].r * x;
                s[j].1 += x * x;
            }
            (a.value, a.rising) = fit_ratio(&s, ka);
        }
        Product { a, b }
    }

    fn at(&self, p: &Pair) -> f64 {
        self.a.at(p.p[self.a.k]) * self.b.at(p.p[self.b.k])
    }
}

/// Pooled adjacent violators on bins of `(Σ y, n)`: the weighted means made non-decreasing (`rising`) or non-increasing.
fn pav(sums: &[(f64, f64)], rising: bool) -> Vec<f64> {
    pav_weighted(sums, rising)
}

/// A table's bin edges: the province's codes, else the predictor's quantiles over `train`.
fn edges_of(pairs: &[Pair], train: &[usize], k: usize) -> Vec<f64> {
    if k == PROVINCE {
        vec![0.5, 1.5, 2.5, 3.5]
    } else {
        quantile_edges(train.iter().map(|&i| pairs[i].p[k]).collect())
    }
}

/// A product's table from its bins' `(Σ y·x, Σ x²)`: the province's plain ratios (one where empty), else pooled monotone.
fn fit_ratio(s: &[(f64, f64)], k: usize) -> (Vec<f64>, bool) {
    if k == PROVINCE {
        (
            s.iter()
                .map(|&(yx, w)| if w > 0.0 { yx / w } else { 1.0 })
                .collect(),
            true,
        )
    } else {
        pav_ratio(s)
    }
}

/// Pooled adjacent violators on `(Σ y·x, Σ x²)` — a least-squares ratio a bin — in the direction with the smaller error.
fn pav_ratio(s: &[(f64, f64)]) -> (Vec<f64>, bool) {
    let up = pav_weighted(s, true);
    let down = pav_weighted(s, false);
    // The squared error up to a constant: Σ (w·v² − 2·v·Σyx).
    let err = |v: &[f64]| -> f64 {
        s.iter()
            .zip(v)
            .map(|(&(yx, w), &x)| w * x * x - 2.0 * x * yx)
            .sum()
    };
    if err(&up) <= err(&down) {
        (up, true)
    } else {
        (down, false)
    }
}

/// The pooling itself: blocks of `(Σ numerator, Σ weight)`, merged while a block's ratio breaks the order.
fn pav_weighted(s: &[(f64, f64)], rising: bool) -> Vec<f64> {
    let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
    for &(num, w) in s {
        blocks.push((num, w, 1));
        while blocks.len() > 1 {
            let (n2, w2, c2) = blocks[blocks.len() - 1];
            let (n1, w1, c1) = blocks[blocks.len() - 2];
            let (r1, r2) = (n1 / w1.max(1e-12), n2 / w2.max(1e-12));
            // An empty block always joins its neighbour (it takes the neighbour's value).
            let broken = w1 <= 0.0 || w2 <= 0.0 || if rising { r2 < r1 } else { r2 > r1 };
            if !broken {
                break;
            }
            blocks.pop();
            let last = blocks.len() - 1;
            blocks[last] = (n1 + n2, w1 + w2, c1 + c2);
        }
    }
    let mut v = Vec::with_capacity(s.len());
    for (n, w, c) in blocks {
        v.extend(std::iter::repeat_n(n / w.max(1e-12), c));
    }
    v
}

/// The `BINS − 1` inner quantile edges of `v` (repeated edges kept: a tie fills one bin).
fn quantile_edges(mut v: Vec<f64>) -> Vec<f64> {
    v.retain(|x| !x.is_nan());
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return Vec::new();
    }
    let mut e: Vec<f64> = (1..BINS).map(|b| v[(v.len() - 1) * b / BINS]).collect();
    e.dedup();
    e
}

/// The bin of `v` among sorted inner `edges` (`(−∞, e₀), [e₀, e₁), …`; a NaN the first).
fn bin(edges: &[f64], v: f64) -> usize {
    edges.partition_point(|&e| e <= v)
}

/// The area each cell drains by steepest descent over a raster of heights `z` (NaN where none), `w` wide, `cell_m` apart,
/// in square metres.
fn d8_area(z: &[f64], w: usize, cell_m: f64) -> Vec<f64> {
    let n = z.len();
    let h = n / w;
    let mut recv = vec![usize::MAX; n];
    for i in 0..n {
        if z[i].is_nan() {
            continue;
        }
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        let mut best = 0.0;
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
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                continue;
            }
            let j = ny as usize * w + nx as usize;
            if z[j].is_nan() {
                continue;
            }
            let s = (z[i] - z[j]) / (((dx * dx + dy * dy) as f64).sqrt() * cell_m);
            if s > best {
                best = s;
                recv[i] = j;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|&i| !z[i].is_nan()).collect();
    order.sort_by(|&a, &b| z[b].total_cmp(&z[a]));
    let mut area = vec![cell_m * cell_m; n];
    for &i in &order {
        if recv[i] != usize::MAX {
            area[recv[i]] += area[i];
        }
    }
    area
}

/// One level's stored finished tiles `keys` (those the store holds), with their water, in a book.
fn load(
    store: &vd_io_prod::store::RedbStore,
    level: FineLevel,
    body: &vd_terrain::BodyDefinition,
    lattice: &MacroLattice,
    artifact: &vd_terrain::artifact::Artifact,
    keys: &[TileKey],
) -> FineBook {
    let mut book = FineBook::new(level, body, lattice, artifact.sea_m).expect("the level applies");
    let input = input_word_of(level, artifact.digest());
    for &key in keys {
        let at = FineAt {
            form: FineForm::Finished,
            input,
            level: level.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        let Ok(Some(bytes)) = read_fine_record(store, &at) else {
            continue;
        };
        if let Some((_, w)) = decode_water_levels(&bytes, level) {
            assert!(book.insert_water_from(key, 0, w), "a stored tile is held");
        }
    }
    book
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    s / n.max(1) as f64
}

/// A hillshade in `[0, 1]` (the star from the north-west, 45° up) of heights `z` on `w` a side, `cell_m` apart.
fn shade(z: &[f64], w: usize, cell_m: f64, k: usize) -> f64 {
    let (x, y) = (k % w, k / w);
    let h = z.len() / w;
    let at = |xx: usize, yy: usize| z[yy * w + xx];
    let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
    let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
    let dzdx = (at(x1, y) - at(x0, y)) / ((x1 - x0).max(1) as f64 * cell_m);
    let dzdy = (at(x, y1) - at(x, y0)) / ((y1 - y0).max(1) as f64 * cell_m);
    if !(dzdx.is_finite() && dzdy.is_finite()) {
        return 0.6;
    }
    // The normal (−∂z/∂x, −∂z/∂y, 1) against the star's direction (−½, −½, √½) (x east, y south).
    let n = (dzdx * dzdx + dzdy * dzdy + 1.0).sqrt();
    ((0.5 * dzdx + 0.5 * dzdy + std::f64::consts::FRAC_1_SQRT_2) / n).clamp(0.0, 1.0)
}

fn save(path: &str, w: usize, h: usize, rgb: Vec<u8>) {
    image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .expect("a picture")
        .save(path)
        .expect("the picture writes");
}

/// The 16 m ground over the hillshade: red bare past `S_c`, orange bare by the divergence, grey-green soil, blue a channel,
/// cyan a bank, black none.
fn write_soil16(path: &str, w: usize, z: &[f64], cls: &[u8]) {
    let mut rgb = Vec::with_capacity(w * w * 3);
    for (k, &class) in cls.iter().enumerate().take(w * w) {
        let s = shade(z, w, 16.0, k);
        let c: [f64; 3] = match class {
            1 => [0.85, 0.15, 0.10],
            2 => [1.0, 0.62, 0.05],
            3 => [0.55, 0.70, 0.45],
            4 => [0.15, 0.35, 0.80],
            5 => [0.35, 0.85, 0.90],
            _ => [0.0, 0.0, 0.0],
        };
        let lit = if class == 0 { 0.0 } else { 0.35 + 0.65 * s };
        rgb.extend(c.iter().map(|v| (v * lit * 255.0).round() as u8));
    }
    save(path, w, w, rgb);
}

/// A share map at 128 m drawn at the 16 m maps' scale (each cell 8 × 8 pixels): black none to white all; dark red where no
/// cell is paired.
fn write_grey(path: &str, w: usize, v: &[f64]) {
    let big = w * SUB;
    let mut rgb = vec![0u8; big * big * 3];
    for y in 0..big {
        for x in 0..big {
            let k = (y / SUB) * w + x / SUB;
            let c = if v[k].is_nan() {
                [60, 0, 0]
            } else {
                let g = (v[k] * 255.0).round() as u8;
                [g, g, g]
            };
            rgb[(y * big + x) * 3..(y * big + x) * 3 + 3].copy_from_slice(&c);
        }
    }
    save(path, big, big, rgb);
}
