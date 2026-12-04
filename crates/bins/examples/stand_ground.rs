//! ★ THE DRAWN GROUND UNDER A STAND (R2's renders, 2026-12-02): the height every host draws at each given direction — the
//! home planet's stored finished tiles at both fine levels as the shard holds them (their water and, at the 16 m level, their
//! river lists with the channels cut, `FineBook::insert_rivers`), under the same tile words the shard keys them by (the
//! benches' salts read from the same switches, e.g. `VD_BENCH_RIVERS=law`). A pose set from a river list's thalweg stands
//! wherever that solve's own ground stood; a stand set from this stands on the ground the player sees.
//!
//! **Example.** The savanna creek's walker: its eye 9.6 m under the drawn ground when placed 2 m over the list's thalweg — the
//! drawn 16 m ground there stands ~11 m over the law's own solve (B96's form: today's 128 m ground plus the law's finer detail).
//!
//! `VD_REALM_STORE=<a copy of the home planet's store> VD_BENCH_RIVERS=law cargo run --release -p vd-bins --example
//! stand_ground -- X,Y,Z [X,Y,Z …]` (directions or points in the planet's frame) — prints one line a point: its ground over
//! the sea, m.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::ZField;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::{FineBook, FineField};
use vd_terrain::fine::tile::{
    decode_levels, decode_river_list, decode_water_levels, input_word_of,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
const HOME: u64 = 4_030_111_653_607_004_909;

fn main() {
    let points: Vec<DVec3> = std::env::args()
        .skip(1)
        .map(|a| {
            let v: Vec<f64> = a
                .split(',')
                .map(|x| x.trim().parse().expect("a number"))
                .collect();
            DVec3::new(v[0], v[1], v[2]).normalize()
        })
        .collect();
    assert!(!points.is_empty(), "X,Y,Z [X,Y,Z …]");
    let realm = RealmId::Planet(HOME);
    let (rows, _) = vd_bins::home_system_world(UNIVERSE);
    let radius_m = rows
        .iter()
        .find(|r| r.realm == realm)
        .and_then(|r| match r.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => Some(r),
            _ => None,
        })
        .expect("the home planet is round");
    let charter = vd_bins::body_charter(
        UNIVERSE,
        &BTreeSet::from([vd_core::worldgen::HOME_SYSTEM]),
        &BTreeSet::from([vd_core::worldgen::GALAXY]),
        realm,
    )
    .expect("a charter");
    let body = BodyDefinition::from_seed(HOME, radius_m, vd_bins::facts_of_charter(&charter))
        .expect("a ladder");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names a file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let sea_r = body.radius_m() + f64::from(artifact.sea_m);
    let body = body.with_sea_m(artifact.sea());
    // The shard's own tile words (`fine_source`: the stamps' salt, then the benches'; the world's fill is the record's, so the
    // fill bench's salt is off).
    // `VD_STAND_WORD_L1` / `VD_STAND_WORD_L2` (hex): read the tiles stored under an older fine version's word (the tiles'
    // records keep one form across versions), e.g. a world before and after a version bump from one store.
    let word = |level: FineLevel| {
        let named = if level == FineLevel::L2 {
            "VD_STAND_WORD_L2"
        } else {
            "VD_STAND_WORD_L1"
        };
        std::env::var(named)
            .ok()
            .and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .unwrap_or_else(|| {
                vd_bins::lowland_fill::salt(
                    vd_bins::asset_forms::salt(input_word_of(level, artifact.digest())),
                    false,
                    level == FineLevel::L2,
                )
            })
    };
    let probe_links: std::cell::RefCell<Vec<vd_terrain::fine::river_list::ListLink>> =
        std::cell::RefCell::new(Vec::new());
    let map_tiles: std::cell::RefCell<Vec<MapTile>> = std::cell::RefCell::new(Vec::new());
    let book = |level: FineLevel| {
        let mut book =
            FineBook::new(level, &body, &lattice, artifact.sea_m).expect("the level applies");
        book.set_points_seed(body.seed());
        let input = word(level);
        let shift = level.tile_nodes_shift();
        let mut keys: BTreeMap<(u8, i32, i32), vd_seed::bend::Face> = BTreeMap::new();
        for &p in &points {
            let (f, i, j) = lattice.split(vd_bins::drainage_gates::node_under(&lattice, p));
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let (tx, ty) = ((i >> shift) + dx, (j >> shift) + dy);
                    if tx >= 0 && ty >= 0 {
                        keys.insert((f.index(), tx, ty), f);
                    }
                }
            }
        }
        let (mut held, mut lists) = (0, 0);
        for (&(fi, tx, ty), &face) in &keys {
            let at = FineAt {
                form: FineForm::Finished,
                input,
                level: level.id(),
                face: fi,
                tx: tx as u32,
                ty: ty as u32,
            };
            if let Ok(Some(bytes)) = read_fine_record(&store, &at) {
                let key = TileKey { face, tx, ty };
                // `VD_STAND_COUNT=1`: each held tile's water cells at its finest level and its widest listed river.
                if std::env::var("VD_STAND_COUNT").is_ok_and(|v| v.trim() == "1") {
                    let (cells, wet) =
                        decode_water_levels(&bytes, level).map_or((0, 0), |(_, w)| {
                            let l0 = w.level.first().cloned().unwrap_or_default();
                            let s0 = w.wet.first().cloned().unwrap_or_default();
                            (
                                l0.iter()
                                    .filter(|&&l| l != vd_terrain::fine::stitch::MISSING)
                                    .count(),
                                s0.iter().filter(|&&x| x > 0).count(),
                            )
                        });
                    let list = decode_river_list(&bytes).unwrap_or_default();
                    let widest = list.iter().map(|l| l.width).max().unwrap_or(0);
                    eprintln!(
                        "  {level:?} {key:?}: {cells} water cells, {wet} with a wet share, {} listed links, the widest {widest}",
                        list.len()
                    );
                }
                if let Some((_, w)) = decode_water_levels(&bytes, level) {
                    book.insert_water_from(key, 0, w);
                } else if let Some((_, levels)) = decode_levels(&bytes, level) {
                    book.insert(key, levels);
                }
                held += 1;
                if level == FineLevel::L2 && fx_key(&points, &lattice, (fi, tx, ty)) {
                    probe_links
                        .borrow_mut()
                        .extend(decode_river_list(&bytes).unwrap_or_default());
                }
                // `VD_STAND_MAP_L1=1`: the map of the 128 m level's tiles in place of the 16 m level's.
                let map_level = if std::env::var("VD_STAND_MAP_L1").is_ok_and(|v| v.trim() == "1") {
                    FineLevel::L1
                } else {
                    FineLevel::L2
                };
                if level == map_level
                    && std::env::var("VD_STAND_MAP").is_ok()
                    && let Some((ts, w)) = decode_water_levels(&bytes, level)
                {
                    map_tiles.borrow_mut().push((
                        (tx, ty),
                        1usize << ts,
                        w.heights.first().cloned().unwrap_or_default(),
                        w.level.first().cloned().unwrap_or_default(),
                        decode_river_list(&bytes).unwrap_or_default(),
                    ));
                }
                if let Some(links) = decode_river_list(&bytes).filter(|l| !l.is_empty()) {
                    lists += usize::from(book.insert_rivers(key, links));
                }
            }
        }
        eprintln!(
            "{level:?}: {held} of {} stored tiles held under the word {input:#x}, {lists} with a river list",
            keys.len()
        );
        Arc::new(book)
    };
    let (l1, l2) = (book(FineLevel::L1), book(FineLevel::L2));
    // `VD_STAND_MAP=<out.ppm>`: the held 16 m tiles as one picture in their cells — the ground shaded from the west, standing
    // water blue, every listed channel a line from its point to its receiver, its colour by its bankfull width.
    if let Ok(path) = std::env::var("VD_STAND_MAP") {
        write_map(&path, &map_tiles.borrow());
    }
    let inner: Arc<dyn ZField + Send + Sync> = Arc::new(artifact);
    // `VD_STAND_L1_ONLY=1`: the 128 m level alone (no 16 m book) — where the two levels disagree on the water.
    let l1_only = std::env::var("VD_STAND_L1_ONLY").is_ok_and(|v| v.trim() == "1");
    let field = FineField {
        inner,
        book: l1,
        finer: (!l1_only).then_some(l2),
    };
    // `VD_STAND_LIST_PROBE=N`: the N widest links of the first point's own 16 m tile, each link's `from` cell read at every draw
    // rung (the cell at that rung): the water each rung resolves along the river — where a listed river stops being water.
    if let Some(n) = std::env::var("VD_STAND_LIST_PROBE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        use vd_terrain::artifact::ZField as _;
        let mut links = probe_links.borrow().clone();
        links.sort_by_key(|l| std::cmp::Reverse(l.width));
        let base = FineLevel::L2.rung();
        for l in links
            .iter()
            .step_by((links.len() / n.max(1)).max(1))
            .take(n)
        {
            let face = vd_seed::bend::Face::from_index(l.from.face).expect("a face");
            let answers: Vec<String> = (base..base + 10)
                .map(|r| {
                    let sh = u32::from(r - base);
                    let w = field.fine_water(face, r, r, l.from.i >> sh, l.from.j >> sh);
                    match w {
                        vd_terrain::fine::read::FineWater::Held { level, wet }
                            if level != vd_terrain::fine::stitch::MISSING =>
                        {
                            format!("r{r} held {wet}")
                        }
                        vd_terrain::fine::read::FineWater::Held { wet, .. } => {
                            format!("r{r} dry {wet}")
                        }
                        vd_terrain::fine::read::FineWater::River { .. } => format!("r{r} RIVER"),
                        vd_terrain::fine::read::FineWater::Missing(_) => format!("r{r} missing"),
                        vd_terrain::fine::read::FineWater::Outside => format!("r{r} outside"),
                    }
                })
                .collect();
            println!(
                "LINK width {:.1} m depth {:.2} m: {}",
                vd_terrain::fine::river_list::size_of(
                    l.width,
                    vd_terrain::fine::river_list::LENGTH_UNIT_M
                ),
                vd_terrain::fine::river_list::size_of(
                    l.depth,
                    vd_terrain::fine::river_list::LENGTH_UNIT_M
                ),
                answers.join(" | ")
            );
        }
    }
    // `VD_STAND_PICK=W0,W1`: the listed link of the first point's own 16 m tile nearest that point whose bankfull width lies in
    // [W0, W1) metres — its points' exact directions and its thalweg, to set a stand beside the drawn river (`r2_stands.py`).
    if let Some((w0, w1)) = std::env::var("VD_STAND_PICK").ok().and_then(|v| {
        let (a, b) = v.split_once(',')?;
        Some((a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?))
    }) {
        let n = body.ladder().cells_per_edge(4);
        let level = vd_terrain::fine::points::Level::new(body.seed(), 4, n).expect("the level");
        let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        let dir = |p: vd_terrain::fine::river_list::ListPoint| {
            let c = level.candidate(
                vd_terrain::fine::points::CellId {
                    face: p.face,
                    i: p.i,
                    j: p.j,
                },
                p.k,
            );
            DVec3::from_array(c.dir.map(|g| g.raw() as f64 / one)).normalize()
        };
        let first = points[0];
        // `VD_STAND_PICK_DEPTH`: the link's least bankfull depth (m).
        let least_depth: f64 = std::env::var("VD_STAND_PICK_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0.0);
        let best = probe_links
            .borrow()
            .iter()
            .filter(|l| (w0..w1).contains(&l.width_m()) && l.depth_m() >= least_depth)
            .map(|l| (dir(l.from).angle_between(first), *l))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match best {
            Some((ang, l)) => {
                let (a, b) = (dir(l.from), dir(l.to));
                println!(
                    "PICK {:.0} m from the first point: width {:.1} m depth {:.2} m thalweg {:.2} m over the sea; from {:?} to {:?}",
                    ang * body.radius_m(),
                    l.width_m(),
                    l.depth_m(),
                    f64::from(l.thalweg_cm) / 100.0,
                    a.to_array(),
                    b.to_array()
                );
            }
            None => println!("PICK: no link of that width in the first point's tile"),
        }
    }
    // `VD_STAND_LINKSTATS=1`: the first point's own 16 m tile's listed links by bankfull width — each class's count and its
    // median depth, width over depth, median grain and speed, and the flow states.
    if std::env::var("VD_STAND_LINKSTATS").is_ok_and(|v| v.trim() == "1") {
        let links = probe_links.borrow();
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
        };
        for (lo, hi) in [
            (0.0, 0.5),
            (0.5, 1.0),
            (1.0, 2.0),
            (2.0, 4.0),
            (4.0, 8.0),
            (8.0, 1.0e9),
        ] {
            let sel: Vec<_> = links
                .iter()
                .filter(|l| (lo..hi).contains(&l.width_m()))
                .collect();
            let mut states = [0usize; 8];
            for l in &sel {
                states[usize::from(l.state).min(7)] += 1;
            }
            println!(
                "LINKS width {lo}..{hi} m: {} links, median depth {:.3} m, width/depth {:.0}, grain {:.2} mm, speed {:.2} m/s, \
                 states {:?}",
                sel.len(),
                med(sel.iter().map(|l| l.depth_m()).collect()),
                med(sel
                    .iter()
                    .map(|l| l.width_m() / l.depth_m().max(1.0e-6))
                    .collect()),
                med(sel
                    .iter()
                    .map(|l| f64::from(l.d50) * vd_terrain::fine::river_list::GRAIN_UNIT_M * 1.0e3)
                    .collect()),
                med(sel.iter().map(|l| l.speed_m_s()).collect()),
                &states[..4]
            );
        }
    }
    for p in points {
        let g = vd_terrain::height::height_field_m(&body, &field, p.to_array(), 0)
            .expect("the ground is held");
        let w: Vec<String> = (0..3u8)
            .map(|r| {
                format!(
                    "{:?}",
                    vd_terrain::height::fine_water_at(&body, &field, p.to_array(), r)
                )
            })
            .collect();
        println!("GROUND {:.3} WATER rungs 0–2: {}", g - sea_r, w.join(" | "));
    }
}

/// Whether the tile `(face, tx, ty)` of the 16 m level holds the first point (its own tile, for the list probe).
fn fx_key(
    points: &[DVec3],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    (fi, tx, ty): (u8, i32, i32),
) -> bool {
    let Some(&p) = points.first() else {
        return false;
    };
    let (f, i, j) = lattice.split(vd_bins::drainage_gates::node_under(lattice, p));
    let shift = FineLevel::L2.tile_nodes_shift();
    f.index() == fi && (i >> shift) == tx && (j >> shift) == ty
}

/// One held 16 m tile for the map: its key, its side in cells, its finest heights and water levels, its river list.
type MapTile = (
    (i32, i32),
    usize,
    Vec<i32>,
    Vec<i32>,
    Vec<vd_terrain::fine::river_list::ListLink>,
);

/// `VD_STAND_MAP`'s picture (a binary PPM): the tiles side by side in their cells, the ground shaded by its west–east and
/// north–south steps (scaled by the steps' 99th percentile), standing water blue, each listed link a line coloured by its
/// bankfull width (under 1 m cyan, 1–4 m yellow, 4–16 m orange, wider red).
fn write_map(path: &str, tiles: &[MapTile]) {
    let Some(side) = tiles.first().map(|t| t.1) else {
        eprintln!("MAP: no 16 m tile held");
        return;
    };
    let (tx0, ty0) = tiles.iter().fold((i32::MAX, i32::MAX), |a, t| {
        (a.0.min(t.0.0), a.1.min(t.0.1))
    });
    let (tx1, ty1) = tiles.iter().fold((i32::MIN, i32::MIN), |a, t| {
        (a.0.max(t.0.0), a.1.max(t.0.1))
    });
    let (w, h) = (
        (tx1 - tx0 + 1) as usize * side,
        (ty1 - ty0 + 1) as usize * side,
    );
    let mut z = vec![i32::MIN; w * h];
    let mut water = vec![false; w * h];
    for ((tx, ty), s, hs, lv, _) in tiles {
        let mut sorted: Vec<i32> = hs.iter().copied().filter(|&v| v != i32::MIN).collect();
        sorted.sort_unstable();
        let q = |f: usize| {
            sorted
                .get(sorted.len().saturating_sub(1) * f / 100)
                .copied()
                .unwrap_or(0)
        };
        eprintln!(
            "MAP tile ({tx}, {ty}): the levels' 1/50/90/99/100th percentiles {} {} {} {} {}",
            q(1),
            q(50),
            q(90),
            q(99),
            q(100)
        );
        let (ox, oy) = ((tx - tx0) as usize * s, (ty - ty0) as usize * s);
        for y in 0..*s {
            for x in 0..*s {
                let k = y * s + x;
                let at = (oy + y) * w + ox + x;
                z[at] = hs.get(k).copied().unwrap_or(i32::MIN);
                water[at] = lv
                    .get(k)
                    .is_some_and(|&l| l != vd_terrain::fine::stitch::MISSING);
            }
        }
    }
    let step = |a: usize, b: usize| -> Option<i64> {
        (z[a] != i32::MIN && z[b] != i32::MIN).then(|| i64::from(z[b]) - i64::from(z[a]))
    };
    let mut shade = vec![0i64; w * h];
    let mut mags: Vec<i64> = Vec::new();
    for y in 0..h.saturating_sub(1) {
        for x in 0..w.saturating_sub(1) {
            let a = y * w + x;
            if let (Some(dx), Some(dy)) = (step(a, a + 1), step(a, a + w)) {
                shade[a] = -dx - dy;
                mags.push((dx + dy).abs());
            }
        }
    }
    // The ground's ties: dry cells standing exactly at their east or south neighbour's height (a flat the drainage crosses by
    // its tie rule), and the heights' unit check (the levels' spread).
    let (mut ties, mut dry) = (0usize, 0usize);
    for y in 0..h.saturating_sub(1) {
        for x in 0..w.saturating_sub(1) {
            let a = y * w + x;
            if z[a] != i32::MIN && !water[a] {
                dry += 1;
                ties += usize::from(z[a] == z[a + 1] || z[a] == z[a + w]);
            }
        }
    }
    let (zlo, zhi) = z
        .iter()
        .filter(|&&v| v != i32::MIN)
        .fold((i32::MAX, i32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    eprintln!(
        "MAP: {ties} of {dry} dry cells tied with a neighbour ({:.2} %), the levels {zlo}..={zhi}",
        100.0 * ties as f64 / dry.max(1) as f64
    );
    mags.sort_unstable();
    let scale = mags.get(mags.len() * 99 / 100).copied().unwrap_or(1).max(1);
    let mut px = vec![0u8; w * h * 3];
    for a in 0..w * h {
        let g = (128 + shade[a] * 110 / scale).clamp(10, 245) as u8;
        let c = if z[a] == i32::MIN {
            [255, 0, 255]
        } else if water[a] {
            [40, 90, g / 2 + 90]
        } else {
            [g, g, g]
        };
        px[a * 3..a * 3 + 3].copy_from_slice(&c);
    }
    let (i0, j0) = (tx0 as i64 * side as i64, ty0 as i64 * side as i64);
    let mut drawn = 0usize;
    for (_, _, _, _, links) in tiles {
        for l in links {
            let wm = l.width_m();
            let c: [u8; 3] = if wm < 1.0 {
                [0, 220, 220]
            } else if wm < 4.0 {
                [250, 230, 0]
            } else if wm < 16.0 {
                [255, 140, 0]
            } else {
                [230, 0, 0]
            };
            let (x0, y0) = (i64::from(l.from.i) - i0, i64::from(l.from.j) - j0);
            let (x1, y1) = (i64::from(l.to.i) - i0, i64::from(l.to.j) - j0);
            let n = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
            for t in 0..=n {
                let (x, y) = (x0 + (x1 - x0) * t / n, y0 + (y1 - y0) * t / n);
                if (0..w as i64).contains(&x) && (0..h as i64).contains(&y) {
                    let a = y as usize * w + x as usize;
                    px[a * 3..a * 3 + 3].copy_from_slice(&c);
                }
            }
            drawn += 1;
        }
    }
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend_from_slice(&px);
    std::fs::write(path, out).expect("the map is written");
    eprintln!(
        "MAP: {w}×{h} cells (tiles {tx0}..={tx1} × {ty0}..={ty1}), {drawn} links, step scale {scale}"
    );
}
