//! ★ THE CANOPY AT TWO LEVELS (the descent's rung 8/9 front, 2026-12-19; the far design §17's future fix): the client's own
//! 128 m canopy plane (what rungs 7–8 draw) against the fold of the 16 m law's planes over each of its cells (what the same
//! ground holds finer — B227: every rung the same view, only coarser), on a 128 m tile whose 64 16 m tiles are all stored. Read
//! only (the cluster down).
//!
//! Prints the trees' and the open plants' means at both, the RMS of their difference a 128 m cell, and that difference split
//! by the 128 m cell's run-on class (the channel lines, where the 128 m law reads the cell's outlet's whole upslope area, against
//! the hillslopes); writes PGM pictures of the trees at both levels, their difference (mid-grey nought) and the 128 m run-on.
//!
//! `VD_REALM_STORE=<the home planet's store> cargo run --release -p vd-bins --example canopy_levels -- <out dir> [--tile f:tx:ty]
//! [--count N]` (the 128 m tile, or several with commas; without it the N stored 128 m tiles of least relief whose 16 m tiles are
//! all stored).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;

use vd_client::artifact_book::ArtifactReceiver;
use vd_client::ecotone::{Field, PlaneLaw};
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::{input_word_of, water_range_record};
use vd_terrain::substance::SubstanceWords;
use vd_wire::channels::BulkMsg;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// 16 m tiles along a 128 m tile's side (a 128 m tile holds 8 × 8 nodes, a 16 m tile one).
const PER: i32 = 8;
/// The classes of the area table: the law's own (a cell's ground's slope and its area).
use vd_terrain::plants::sub_areas::{
    AREAS as AREA_CLASSES, SLOPES, area_class, ground_at, slope_class,
};

fn main() {
    // (The flats' tie by the coarser surface, the game's since B414–B415: `VD_BENCH_RUNON_TIE=0` the control before it.)
    vd_terrain::fine::runon::set_tie_by_coarse(!std::env::var("VD_BENCH_RUNON_TIE").is_ok_and(|v| v == "0"));
    // (The run-on window's halo, `VD_BENCH_RUNON_HALO=<cells>`; the game's 64 otherwise.)
    vd_terrain::fine::runon::set_halo_bench(std::env::var("VD_BENCH_RUNON_HALO").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_dir = std::path::PathBuf::from(args.first().expect("an output directory"));
    std::fs::create_dir_all(&out_dir).expect("the output directory");
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let count: usize = flag("--count").map_or(2, |v| v.parse().expect("a count"));
    let named: Option<Vec<TileKey>> = flag("--tile").map(|t| {
        t.split(',')
            .map(|t| {
                let p: Vec<i32> = t.split(':').map(|x| x.parse().expect("f:tx:ty")).collect();
                TileKey {
                    face: Face::from_index(p[0] as u8).expect("a face"),
                    tx: p[1],
                    ty: p[2],
                }
            })
            .collect()
    });

    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let realm = RealmId::Planet(body.seed());
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, realm)
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let wind = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()).expect("the climate record is stored");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");

    // The 128 m and 16 m tiles stored.
    let (l1, l2) = (FineLevel::L1, FineLevel::L2);
    let (in1, in2) = (input_word_of(l1, artifact.digest()), input_word_of(l2, artifact.digest()));
    let s1: BTreeSet<TileKey> = stored_tiles(&store, in1, l1).into_iter().collect();
    let s2: BTreeSet<TileKey> = stored_tiles(&store, in2, l2).into_iter().collect();
    let mut children: BTreeMap<TileKey, usize> = BTreeMap::new();
    for k in &s2 {
        let parent = TileKey { face: k.face, tx: k.tx.div_euclid(PER), ty: k.ty.div_euclid(PER) };
        *children.entry(parent).or_default() += 1;
    }
    let whole: Vec<TileKey> = children
        .iter()
        .filter(|(k, n)| **n == (PER * PER) as usize && s1.contains(k))
        .map(|(k, _)| *k)
        .collect();
    println!("stored: {} 128 m tiles, {} 16 m tiles; 128 m tiles with all 64 16 m tiles: {}", s1.len(), s2.len(), whole.len());

    // The relief of each candidate from the rows (its nodes' highest less lowest), the plains first.
    let per_face = (artifact.node_count() / 6) as u32;
    let edge = f64::from(per_face).sqrt().round() as u32;
    let tiles = std::cell::RefCell::new(BTreeMap::new());
    let relief = |k: &TileKey| -> f64 {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for j in 0..PER {
            for i in 0..PER {
                let (x, y) = ((k.tx * PER + i) as u32, (k.ty * PER + j) as u32);
                if x >= edge || y >= edge {
                    continue;
                }
                let (tx, ty) = (x / 64, y / 64);
                let mut cache = tiles.borrow_mut();
                let t = cache
                    .entry((k.face.index(), tx, ty))
                    .or_insert_with(|| artifact.tile(k.face, tx, ty));
                let w = (edge - tx * 64).min(64);
                let row = t.rows[((y - ty * 64) * w + (x - tx * 64)) as usize];
                lo = lo.min(i32::from(row.z_m));
                hi = hi.max(i32::from(row.z_m));
            }
        }
        f64::from(hi - lo)
    };
    // (The 16 m tiles whose eight neighbours are all stored: their water is routed over whole ground. `--list` names every 128 m tile
    // with how many it holds; `--inner` measures over those alone.)
    let inner: BTreeSet<TileKey> = s2
        .iter()
        .filter(|k| {
            (-1..=1).all(|dy| {
                (-1..=1).all(|dx| {
                    s2.contains(&TileKey {
                        face: k.face,
                        tx: k.tx + dx,
                        ty: k.ty + dy,
                    })
                })
            })
        })
        .copied()
        .collect();
    if args.iter().any(|a| a == "--list") {
        let mut by: BTreeMap<TileKey, (usize, usize)> = BTreeMap::new();
        for k in &s2 {
            let c = by
                .entry(TileKey {
                    face: k.face,
                    tx: k.tx / PER,
                    ty: k.ty / PER,
                })
                .or_default();
            c.0 += 1;
            c.1 += usize::from(inner.contains(k));
        }
        for (k, (all, whole)) in by {
            println!(
                "LIST {}:{}:{} held {all} inner {whole} relief {:.0}",
                k.face.index(),
                k.tx,
                k.ty,
                relief(&k)
            );
        }
        return;
    }
    let inner_only = args.iter().any(|a| a == "--inner");
    let cells_out = args.iter().any(|a| a == "--cells");
    let picks: Vec<TileKey> = match named {
        Some(k) => k,
        None => {
            let mut r: Vec<(f64, TileKey)> = whole.iter().map(|k| (relief(k), *k)).collect();
            r.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (rel, k) in r.iter().take(8) {
                println!("  candidate {:?} {} {} node relief {rel:.0} m", k.face, k.tx, k.ty);
            }
            r.into_iter().take(count).map(|(_, k)| k).collect()
        }
    };

    for pick in picks {
        // The client's receiver: the head, the pyramid, the rows, the climate record, then the tiles.
        let mut rx = ArtifactReceiver::default();
        let drawn = artifact.drawn_range_m(&lattice);
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 0,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts: 0,
            low_m: drawn.0,
            high_m: drawn.1,
            wind_parts: 1,
            records: false,
        });
        for (k, level) in artifact.pyramid.iter().enumerate().rev() {
            rx.accept(BulkMsg::ArtifactPyramid {
                realm,
                level: k as u32 + 1,
                part: 0,
                parts: 1,
                z_m: level.clone(),
                water_m: Vec::new(),
            });
        }
        for face in Face::ALL {
            for tx in 0..artifact.tiles_per_edge() {
                for ty in 0..artifact.tiles_per_edge() {
                    rx.accept(BulkMsg::ArtifactTile {
                        realm,
                        face: face.index(),
                        tx,
                        ty,
                        rows: artifact.tile(face, tx, ty).to_bytes(),
                    });
                }
            }
        }
        rx.accept(BulkMsg::ArtifactWind { realm, part: 0, parts: 1, bytes: wind.to_bytes() });
        for dy in -1..=1 {
            for dx in -1..=1 {
                let k = TileKey { face: pick.face, tx: pick.tx + dx, ty: pick.ty + dy };
                if s1.contains(&k) {
                    load(&mut rx, &store, realm, (l1, in1), k);
                }
            }
        }
        for dy in -1..=PER {
            for dx in -1..=PER {
                let k = TileKey { face: pick.face, tx: pick.tx * PER + dx, ty: pick.ty * PER + dy };
                if s2.contains(&k) {
                    load(&mut rx, &store, realm, (l2, in2), k);
                }
            }
        }
        let book = rx.book();
        let cache = book.get(realm).expect("the receiver holds the artifact");
        vd_client::ecotone::set_charter(realm, vd_client::surface::charter_words(&charter));
        let words = SubstanceWords {
            age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
            ..SubstanceWords::of(&vd_client::surface::charter_words(&charter))
        };
        let words_of_place = words;
        let mut field = Field::new(&body, cache, realm, &lattice, words).expect("the laws read");
        let begun = std::time::Instant::now();
        let Some(coarse) = field.canopy_plane_cells_at(l1, pick.face, (pick.tx, pick.ty), PlaneLaw::Table) else {
            println!("{pick:?}: the 128 m plane is not held");
            continue;
        };
        println!("the 128 m plane made in {:.2} s", begun.elapsed().as_secs_f64());
        let (runon, dry) = field.runon_and_dry_at(l1, pick.face, (pick.tx, pick.ty)).expect("the 128 m run-on");
        let side = coarse.side;
        // The 16 m planes folded over each 128 m cell (each 128 m cell 8 × 8 16 m cells of one 16 m tile).
        let mut fold = vec![[0.0f64; 2]; side * side];
        let mut fold_bare = vec![0.0f64; side * side];
        // (The 16 m trees at full resolution, for the tile edges' step.)
        let mut full: Vec<f32> = Vec::new();
        let mut full_side = 0usize;
        let mut resp = [[(0.0f64, 0.0f64, 0.0f64); 20]; 2];
        let mut sub_hist = [[(0.0f64, 0.0f64); 20]; 3];
        // (The far design §20: the 16 m areas under a 128 m cell by its own area's octave and its ground's slope — which law spreads a
        // coarse cell's water over the finer cells in it. Eighths of an octave; the slope as the law reads it.)
        let steep_at = |k: u32| -> Vec<f32> {
            let b = cache.fine().expect("the 128 m ground");
            let s = side as i64 >> k;
            let (x0, y0) = (i64::from(pick.tx) * s, i64::from(pick.ty) * s);
            (0..s * s).map(|i| ground_at(b, pick.face, k, (x0 + i % s, y0 + i / s)).slope as f32).collect()
        };
        let steep = steep_at(0);
        let mut areas = vec![[[0.0f64; 2]; 160]; SLOPES * AREA_CLASSES];
        // (The same by the slope of the 512 m cell round it — the ground a far copy holds.)
        let steep4 = steep_at(2);
        let mut areas4 = vec![[[0.0f64; 2]; 160]; SLOPES * AREA_CLASSES];
        // (The far design §20, the far copies' water: the same by the 512 m cell's OWN area — routed on the 512 m ground over the tile
        // and its neighbours' far levels, as a far copy can read it — and its ground's slope.)
        let mut areas5 = vec![[[0.0f64; 2]; 160]; SLOPES * AREA_CLASSES];
        let own4 = copy_areas(&store, (&body, &lattice, artifact.sea_m), in1, pick);
        println!("the 512 m ground's own run-on: {}", if own4.is_some() { "routed" } else { "not held" });
        let mut held = vec![0u32; side * side];
        // (With `--cells`: each 128 m cell's 16 m areas, for a study by any key of its ground.)
        let mut under: Vec<Vec<f32>> = if cells_out { vec![Vec::new(); side * side] } else { Vec::new() };
        // (With `VD_BENCH_CANOPY_FOLD=1` the game's own builder makes each 16 m plane once and prints B371's three readings of
        // the 128 m law against the fold: no run-on, the outlet's whole area, the power law's expectation.)
        if std::env::var("VD_BENCH_CANOPY_FOLD").is_ok_and(|v| v == "1") {
            for cy in 0..PER {
                for cx in 0..PER {
                    let _ = field.build_plane_ahead((l2, TileKey { face: pick.face, tx: pick.tx * PER + cx, ty: pick.ty * PER + cy }));
                }
            }
        }
        for cy in 0..PER {
            for cx in 0..PER {
                let k16 = TileKey { face: pick.face, tx: pick.tx * PER + cx, ty: pick.ty * PER + cy };
                if inner_only && !inner.contains(&k16) {
                    continue;
                }
                let Some(fine) =
                    field.canopy_plane_cells_at(l2, pick.face, (pick.tx * PER + cx, pick.ty * PER + cy), PlaneLaw::Table)
                else {
                    continue;
                };
                let fs = fine.side;
                if full.is_empty() {
                    full_side = fs * PER as usize;
                    full = vec![f32::NAN; full_side * full_side];
                }
                for (i, c) in fine.cells.iter().enumerate() {
                    if let Some(c) = c {
                        let (fx, fy) = (i % fs, i / fs);
                        full[(cy as usize * fs + fy) * full_side + cx as usize * fs + fx] = c[0] as f32;
                    }
                }
                // (B0 of the sub-cell study: the tile's pits — no lower neighbour of eight — and among them the flats, which the
                // run-on passes nothing across, and its trees' mean.)
                if let Some(book16) = cache.finer() {
                    let (bx, by) = (i64::from(pick.tx * PER + cx) * fs as i64, i64::from(pick.ty * PER + cy) * fs as i64);
                    let (mut pits, mut flats, mut n16, mut trees) = (0u64, 0u64, 0u64, 0.0f64);
                    for y in 0..fs as i64 {
                        for x in 0..fs as i64 {
                            let Some(z) = book16.sample0(pick.face, bx + x, by + y) else { continue };
                            let (mut lower, mut equal) = (false, false);
                            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)] {
                                if let Some(q) = book16.sample0(pick.face, bx + x + dx, by + y + dy) {
                                    lower |= q < z;
                                    equal |= q == z;
                                }
                            }
                            n16 += 1;
                            pits += u64::from(!lower);
                            flats += u64::from(!lower && equal);
                            if let Some(c) = fine.cells[(y as usize) * fs + x as usize] {
                                trees += c[0];
                            }
                        }
                    }
                    if n16 > 0 {
                        println!(
                            "  B0 16 m tile ({cx},{cy}): pits {:.1} % (flats {:.1} %), trees {:.3}",
                            100.0 * pits as f64 / n16 as f64,
                            100.0 * flats as f64 / n16 as f64,
                            trees / n16 as f64
                        );
                    }
                }
                // (The 16 m law's response: its trees by the cell's upslope area's octave and its dry share.)
                if let Some((ra, dr)) = field.runon_and_dry_at(l2, pick.face, (pick.tx * PER + cx, pick.ty * PER + cy)) {
                    for (i, c) in fine.cells.iter().enumerate() {
                        let Some(c) = c else { continue };
                        let oct = (f64::from(ra[i].max(1.0)).log2().floor() as usize).min(19);
                        let d = usize::from(dr[i] < 0.999);
                        resp[d][oct].0 += c[0];
                        resp[d][oct].1 += c[8];
                        resp[d][oct].2 += 1.0;
                        // (B0 item 5: the 16 m areas under each 128 m run-on class — the fold's own quantile set.)
                        let (fx, fy) = (i % fs, i / fs);
                        let (x, y) = (cx as usize * (side / PER as usize) + fx * side / (PER as usize * fs), cy as usize * (side / PER as usize) + fy * side / (PER as usize * fs));
                        let a128 = runon[y * side + x];
                        if let Some(u) = under.get_mut(y * side + x) {
                            u.push(ra[i]);
                        }
                        let class = if a128 <= 1.5 { 0 } else if a128 <= 16.0 { 1 } else { 2 };
                        sub_hist[class][oct].0 += c[0];
                        sub_hist[class][oct].1 += 1.0;
                        let s = steep[y * side + x];
                        if s.is_finite() {
                            let sc = slope_class(f64::from(s));
                            let oc = area_class(f64::from(a128));
                            let bin = ((f64::from(ra[i].max(1.0)).log2() * 8.0).floor() as usize).min(159);
                            // (The crowns on the cell's soil: a cell its rock covers says nothing of them.)
                            if c[8] < 0.5 {
                                areas[sc * AREA_CLASSES + oc][bin][0] += c[0] / (1.0 - c[8]);
                                areas[sc * AREA_CLASSES + oc][bin][1] += 1.0;
                                let s4 = steep4[(y / 4) * (side / 4) + x / 4];
                                if s4.is_finite() {
                                    let sc4 = slope_class(f64::from(s4));
                                    areas4[sc4 * AREA_CLASSES + oc][bin][0] += c[0] / (1.0 - c[8]);
                                    areas4[sc4 * AREA_CLASSES + oc][bin][1] += 1.0;
                                    if let Some(own) = &own4 {
                                        let o5 = area_class(own[(y / 4) * (side / 4) + x / 4]);
                                        areas5[sc4 * AREA_CLASSES + o5][bin][0] += c[0] / (1.0 - c[8]);
                                        areas5[sc4 * AREA_CLASSES + o5][bin][1] += 1.0;
                                    }
                                }
                            }
                        }
                    }
                }
                for (i, c) in fine.cells.iter().enumerate() {
                    let Some(c) = c else { continue };
                    let (fx, fy) = (i % fs, i / fs);
                    let (x, y) = (cx as usize * (side / PER as usize) + fx * side / (PER as usize * fs), cy as usize * (side / PER as usize) + fy * side / (PER as usize * fs));
                    let at = y * side + x;
                    fold[at][0] += c[0];
                    fold[at][1] += c[1];
                    fold_bare[at] += c[8];
                    held[at] += 1;
                }
            }
        }
        // The statistics: the means, the RMS, and by run-on class (the 128 m cell's upslope cells: 1, 2–16, over 16).
        let mut sum = [[0.0f64; 2]; 2];
        let mut sq = [0.0f64; 2];
        let mut by_class = [[0.0f64; 3]; 3];
        let mut n: f64 = 0.0;
        let mut diff = vec![f64::NAN; side * side];
        for at in 0..side * side {
            let (Some(c), true) = (coarse.cells[at], held[at] > 0) else { continue };
            let f = [fold[at][0] / f64::from(held[at]), fold[at][1] / f64::from(held[at])];
            for p in 0..2 {
                sum[0][p] += c[p];
                sum[1][p] += f[p];
                sq[p] += (c[p] - f[p]).powi(2);
            }
            let class = if runon[at] <= 1.5 { 0 } else if runon[at] <= 16.0 { 1 } else { 2 };
            by_class[class][0] += c[0] - f[0];
            by_class[class][1] += (c[0] - f[0]).abs();
            by_class[class][2] += 1.0;
            diff[at] = c[0] - f[0];
            n += 1.0;
        }
        let n = n.max(1.0);
        println!(
            "\n== {:?} {} {} (relief {:.0} m): {} cells compared\n  trees: 128 m {:.3}, the 16 m fold {:.3}, RMS {:.3}\n  open:  128 m {:.3}, the 16 m fold {:.3}, RMS {:.3}",
            pick.face,
            pick.tx,
            pick.ty,
            relief(&pick),
            n as u64,
            sum[0][0] / n,
            sum[1][0] / n,
            (sq[0] / n).sqrt(),
            sum[0][1] / n,
            sum[1][1] / n,
            (sq[1] / n).sqrt()
        );
        for (class, name) in ["its own cell (run-on 1)", "a hollow (2–16 cells)", "a channel line (> 16)"].iter().enumerate() {
            let m = by_class[class][2].max(1.0);
            println!(
                "  {name:>24}: {:>6} cells ({:.1} %), trees 128 m − fold mean {:+.3}, |d| {:.3}",
                by_class[class][2] as u64,
                100.0 * by_class[class][2] / n,
                by_class[class][0] / m,
                by_class[class][1] / m
            );
        }
        for (d, name) in [(0usize, "dry"), (1, "wet-marked")] {
            let n16: f64 = resp[d].iter().map(|r| r.2).sum();
            println!("  the 16 m law by upslope octave ({name} cells, {:.1} %):", 100.0 * n16 / (side * side * 64) as f64);
            for (oct, r) in resp[d].iter().enumerate() {
                if r.2 >= 50.0 {
                    println!("    area 2^{oct:>2}: {:>8} cells ({:5.2} %) trees {:.3} bare {:.3}", r.2 as u64, 100.0 * r.2 / n16.max(1.0), r.0 / r.2, r.1 / r.2);
                }
            }
        }
        // ★ B1 AND B2 OF THE SUB-CELL STUDY (ruling B414, `docs/investigation/2026-12-19/subcell_canopy_sources.md` §4; with
        // `VD_BENCH_SUBCELL=1`): each 128 m cell's channel head from its read-back rate, bed and rain, then every variant's 128 m
        // trees against the same 16 m fold — means, RMS, spatial spread, correlation, and the bias by run-on class and by rate.
        if std::env::var("VD_BENCH_SUBCELL").is_ok_and(|v| v == "1") {
            use vd_terrain::plants::field::{SubCell, channel_head};
            let book1 = cache.fine().expect("the 128 m level");
            let key = TileKey { face: pick.face, tx: pick.tx, ty: pick.ty };
            match vd_terrain::fine::l2::subcell_inputs(&body, &lattice, &artifact, book1, key) {
                None => println!("  B1: the flows cannot be built (a 128 m tile beside it not held)"),
                Some(inputs) => {
                    // B1: the channel head and the cases.
                    let mut heads: Vec<f64> = Vec::new();
                    let (mut case_s, mut rates) = (0u64, Vec::new());
                    for (at, i) in inputs.iter().enumerate() {
                        let Some([rate, k, rain]) = *i else { continue };
                        let a_ch = channel_head(rate, k, rain);
                        heads.push(a_ch);
                        rates.push(rate);
                        case_s += u64::from(f64::from(runon[at]) * 64.0 <= a_ch);
                    }
                    heads.sort_by(f64::total_cmp);
                    rates.sort_by(f64::total_cmp);
                    let q = |v: &[f64], f: f64| if v.is_empty() { f64::NAN } else { v[((v.len() - 1) as f64 * f) as usize] };
                    println!(
                        "  B1: {} cells read; the channel head A_ch (16 m cells) p10 {:.1} median {:.1} p90 {:.1}; sheet flow (A_out ≤ A_ch) {:.1} %; the rate (m/Myr) p10 {:.1} median {:.1} p90 {:.1}",
                        heads.len(),
                        q(&heads, 0.1),
                        q(&heads, 0.5),
                        q(&heads, 0.9),
                        100.0 * case_s as f64 / heads.len().max(1) as f64,
                        q(&rates, 0.1) * 1e6,
                        q(&rates, 0.5) * 1e6,
                        q(&rates, 0.9) * 1e6
                    );
                    let rate_t = (q(&rates, 1.0 / 3.0), q(&rates, 2.0 / 3.0));
                    let variants = [
                        ("(a) outlet ×64", SubCell::Outlet),
                        ("(b) network 0.43", SubCell::Network(0.43)),
                        ("(c) side rows", SubCell::Rows),
                        ("(d) rows + steady soil", SubCell::RowsSoil),
                        ("(e) two-regime 0.43", SubCell::TwoRegime(0.43)),
                        ("(e') two-regime 0.5", SubCell::TwoRegime(0.5)),
                    ];
                    println!("  B2 (trees; fold mean over the same cells):");
                    for (vname, law) in variants {
                        let Some(v) = field.canopy_plane_cells_subcell(l1, pick.face, (pick.tx, pick.ty), (law, inputs.clone())) else {
                            continue;
                        };
                        let (mut n, mut sc, mut sf, mut scc, mut sff, mut scf, mut sq) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                        let mut cls = [[0.0f64; 2]; 3];
                        let mut by_rate = [[0.0f64; 2]; 3];
                        for at in 0..side * side {
                            let (Some(c), true) = (v.cells[at], held[at] > 0) else { continue };
                            let f = fold[at][0] / f64::from(held[at]);
                            let c = c[0];
                            n += 1.0;
                            sc += c;
                            sf += f;
                            scc += c * c;
                            sff += f * f;
                            scf += c * f;
                            sq += (c - f) * (c - f);
                            let class = if runon[at] <= 1.5 { 0 } else if runon[at] <= 16.0 { 1 } else { 2 };
                            cls[class][0] += c - f;
                            cls[class][1] += 1.0;
                            if let Some([rate, _, _]) = inputs[at] {
                                let t = if rate <= rate_t.0 { 0 } else if rate <= rate_t.1 { 1 } else { 2 };
                                by_rate[t][0] += c - f;
                                by_rate[t][1] += 1.0;
                            }
                        }
                        let n = n.max(1.0);
                        let (mc, mf) = (sc / n, sf / n);
                        let (vc, vf) = ((scc / n - mc * mc).max(0.0), (sff / n - mf * mf).max(0.0));
                        let corr = (scf / n - mc * mf) / (vc.sqrt() * vf.sqrt()).max(1e-12);
                        let b = |a: [f64; 2]| a[0] / a[1].max(1.0);
                        println!(
                            "    {vname:<24} 128 m {mc:.3} fold {mf:.3} RMS {:.3} | sd {:.3} vs {:.3} corr {corr:+.2} | bias own {:+.3} hollow {:+.3} channel {:+.3} | rate low {:+.3} mid {:+.3} high {:+.3}",
                            (sq / n).sqrt(),
                            vc.sqrt(),
                            vf.sqrt(),
                            b(cls[0]),
                            b(cls[1]),
                            b(cls[2]),
                            b(by_rate[0]),
                            b(by_rate[1]),
                            b(by_rate[2])
                        );
                        let name = format!("{}_{}_{}", pick.face.index(), pick.tx, pick.ty);
                        let tag: String = vname.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                        let px: Vec<u8> = v.cells.iter().map(|c| c.map_or(0, |c| (c[0].clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
                        let path = out_dir.join(format!("{name}_sub_{tag}.pgm"));
                        let mut f = std::fs::File::create(&path).expect("a picture");
                        write!(f, "P5\n{side} {side}\n255\n").expect("its head");
                        f.write_all(&px).expect("its cells");
                    }
                }
            }
        }
        if std::env::var("VD_BENCH_ROCK_SUBCELL").is_ok_and(|v| v == "1") {
            let key = TileKey { face: pick.face, tx: pick.tx, ty: pick.ty };
            let ground = cache.fine().and_then(|b| vd_terrain::soil::tile_ground(b, key)).expect("the 128 m ground's soil");
            let whole = f64::from(vd_terrain::soil::RIVER_WHOLE);
            let cells: Vec<Option<RockCell>> = (0..side * side)
                .map(|at| {
                    let (g, c) = (ground[at].as_ref()?, coarse.cells[at]?);
                    let potential = g.soil.map(|s| s.potential.to_f64()).filter(|p| !p.is_nan())?;
                    (held[at] > 0).then(|| RockCell {
                        potential,
                        hill: f64::from(vd_terrain::soil::RIVER_WHOLE - g.river) / whole,
                        today: [c[8], c[0]],
                        fold: [fold_bare[at] / f64::from(held[at]), fold[at][0] / f64::from(held[at])],
                    })
                })
                .collect();
            let name = format!("{}_{}_{}", pick.face.index(), pick.tx, pick.ty);
            let r_128 = rock_subcell(&out_dir, &name, side, 128, &cells);
            // ★ THE FAR COPIES' FIRST LEVEL (512 m, `plants::far_words::WORDS_LO`): the same tile's ground folded to it, its own soil law
            // over its own heights, as the far words of a tile the advance keeps as a copy read it — against the same 16 m fold.
            let f = 1usize << vd_terrain::plants::far_words::WORDS_LO;
            let (w, n) = (side / f + 2, side / f);
            let book = cache.fine().expect("the 128 m ground");
            let (mut heights, mut wet) = (Vec::with_capacity(w * w), Vec::with_capacity(w * w));
            for y in 0..w as i64 {
                for x in 0..w as i64 {
                    let (mut sum, mut land, mut marks, mut got) = (0i64, 0i64, 0i64, 0i64);
                    for q in 0..(f * f) as i64 {
                        let f = f as i64;
                        let gx = i64::from(pick.tx) * side as i64 + (x - 1) * f + q % f;
                        let gy = i64::from(pick.ty) * side as i64 + (y - 1) * f + q / f;
                        if let Some(h) = book.sample0(pick.face, gx, gy).filter(|&h| h != vd_terrain::fine::stitch::MISSING) {
                            sum += i64::from(h);
                            land += 1;
                        }
                        if let Some(m) = book.wet0(pick.face, gx, gy) {
                            marks += i64::from(m.max(0));
                            got += 1;
                        }
                    }
                    heights.push(if land > 0 { (sum as f64 / land as f64).round() as i32 } else { vd_terrain::fine::stitch::MISSING });
                    wet.push(if got > 0 { (marks as f64 / got as f64).round() as i32 } else { -1 });
                }
            }
            let cell_m = vd_terrain::gf::Gf::from_i64(128 * f as i64);
            let ground = vd_terrain::soil::ground_plane(&heights, &wet, w, cell_m);
            let folds: Vec<Option<RockCell>> = (0..n * n)
                .map(|at| {
                    let g = ground[(at / n + 1) * w + at % n + 1].as_ref()?;
                    let potential = g.soil.map(|s| s.potential.to_f64()).filter(|p| !p.is_nan())?;
                    let (mut fold, mut got) = ([0.0f64; 2], 0.0f64);
                    for q in 0..f * f {
                        if let Some(c) = &cells[((at / n) * f + q / f) * side + (at % n) * f + q % f] {
                            fold[0] += c.fold[0];
                            fold[1] += c.fold[1];
                            got += 1.0;
                        }
                    }
                    (got > 0.0).then(|| RockCell {
                        potential,
                        hill: f64::from(vd_terrain::soil::RIVER_WHOLE - g.river) / whole,
                        today: [f64::NAN; 2],
                        fold: fold.map(|v| v / got),
                    })
                })
                .collect();
            let r_512 = rock_subcell(&out_dir, &format!("{name}_copy"), n, 128 * f, &folds);
            // ★ THE FAR WORDS AS STORED (what rung 9 and coarser draw) against the same ground's two planes folded to their cells.
            let at = FineAt {
                form: FineForm::FarWords,
                input: in1,
                level: l1.id(),
                face: key.face.index(),
                tx: key.tx as u32,
                ty: key.ty as u32,
            };
            let words = read_fine_record(&store, &at).ok().flatten().and_then(|row| {
                use vd_terrain::plants::far_words::{WORDS_LO, decode_level, mask, tile_blocks};
                let (_, blocks) = tile_blocks(&row)?;
                let (mut h, mut m) = (Vec::with_capacity(n * n), Vec::with_capacity(n * n));
                for q in 0..(n * n) as i64 {
                    let gx = i64::from(key.tx) * n as i64 + q % n as i64;
                    let gy = i64::from(key.ty) * n as i64 + q / n as i64;
                    h.push(book.sample_at(key.face, WORDS_LO, gx, gy).unwrap_or(vd_terrain::fine::stitch::MISSING));
                    m.push(book.wet_at(key.face, WORDS_LO, gx, gy).unwrap_or(0));
                }
                decode_level(blocks.first()?, &mask(&h, &m), n)
            });
            // ★ EVERY RULE MADE AGAIN over the same tile, against the 16 m fold: the 128 m plane rungs 7–8 draw, and the far words from
            // rung 9 up — as stored, from the tile's own 128 m cells (a finished tile's), and from its far copy (what most of the
            // planet holds). The rules: whole cells of rock (today's), the change of support at this tile's own correlation; the
            // crowns by the soil's share (the product) or by the lesser of the two.
            use vd_terrain::plants::far_words::{BARE, TREES, WORDS_LO, Word, copy_words, finished_words};
            use vd_terrain::plants::placing::{set_lesser_bench, set_support_r_bench};
            let of_words = |w: &[Word]| -> Vec<Option<[f64; 2]>> {
                w.iter()
                    .map(|w| w.iter().any(|b| *b != 0).then(|| [f64::from(w[TREES]) / 255.0, f64::from(w[BARE]) / 255.0]))
                    .collect()
            };
            let of_plane = |c: &[Option<[f64; 9]>]| -> Vec<Option<[f64; 2]>> { c.iter().map(|c| c.map(|c| [c[0], c[8]])).collect() };
            let truth: Vec<Option<[f64; 2]>> = cells.iter().map(|c| c.as_ref().map(|c| [c.fold[1], c.fold[0]])).collect();
            let geom = vd_terrain::fine::level::LevelGeom::of(l1, &body, &lattice).expect("the 128 m level applies");
            let solve_words = vd_bins::solve_words_of(&charter);
            let laws = std::sync::Arc::new(
                vd_terrain::plants::field::FieldLaws::new(&body, &wind, (&solve_words, &words_of_place), artifact.sea_m)
                    .expect("the canopy's laws"),
            );
            let outcrop = vd_terrain::structure::OutcropLaws::of(&body);
            let columns = vd_terrain::structure::LazyRecord::of(&artifact, &lattice).expect("the rock record");
            let levels = read_fine_record(&store, &FineAt { form: FineForm::Finished, ..at })
                .ok()
                .flatten()
                .and_then(|b| vd_terrain::fine::tile::decode_water_levels_runon(&b, l1));
            println!("\n  THE RULES AGAINST THE 16 m FOLD ({name}); the correlations measured here: {r_128:.2} at 128 m, {r_512:.2} at 512 m");
            rule_line("today's plane (rungs 7-8)", side, &of_plane(&coarse.cells), &truth, side);
            if let Some(words) = &words {
                rule_line("the words as stored (rung 9 up)", n, &of_words(words), &truth, side);
                passing("as the game draws it now", (&of_plane(&coarse.cells), side), (&of_words(words), n), &truth);
            }
            if let Some((_, whole, _)) = levels {
                let cut = WORDS_LO as usize;
                let copies = vd_terrain::fine::tile::WaterLevels {
                    heights: whole.heights[cut..].to_vec(),
                    level: whole.level[cut..].to_vec(),
                    wet: whole.wet[cut..].to_vec(),
                };
                for (what, r, lesser) in [
                    ("whole cells, the lesser", [1.0, 1.0], true),
                    ("whole cells, the product", [1.0, 1.0], false),
                    ("the support's law, the lesser", [r_128, r_512], true),
                    ("the support's law, the product", [r_128, r_512], false),
                ] {
                    set_lesser_bench(lesser);
                    set_support_r_bench(Some(r[0]));
                    let plane = field
                        .canopy_plane_cells_at(l1, pick.face, (pick.tx, pick.ty), PlaneLaw::Table)
                        .map(|p| of_plane(&p.cells))
                        .expect("the 128 m plane");
                    let law = || {
                        vd_terrain::plants::field::LawField::new(
                            std::sync::Arc::clone(&laws),
                            (&lattice, &artifact),
                            words_of_place,
                            artifact.sea_m,
                        )
                    };
                    let own = finished_words(&mut law(), (&columns, &outcrop), (book, key), geom, &whole, &copies);
                    set_support_r_bench(Some(r[1]));
                    let copy = copy_words(&mut law(), (&columns, &outcrop), (book, key), geom, &copies);
                    set_support_r_bench(None);
                    set_lesser_bench(false);
                    println!("   {what} (r {:.2} / {:.2}):", r[0], r[1]);
                    rule_line("  the plane", side, &plane, &truth, side);
                    for (who, levels) in [("  the finished tile's words", &own), ("  the far copy's words", &copy)] {
                        let Some(first) = levels.as_ref().and_then(|l| l.first()) else {
                            println!("    {who}: none");
                            continue;
                        };
                        rule_line(who, n, &of_words(first), &truth, side);
                        passing(who, (&plane, side), (&of_words(first), n), &truth);
                    }
                    let tag: String = what.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
                    for (who, v, w) in [("plane", Some(plane), side), ("own", own.map(|l| of_words(&l[0])), n), ("copy", copy.map(|l| of_words(&l[0])), n)] {
                        let Some(v) = v else { continue };
                        for (k, part) in [(0usize, "trees"), (1, "rock")] {
                            let px: Vec<u8> = v.iter().map(|c| c.map_or(0, |c| (c[k].clamp(0.0, 1.0) * 255.0).round() as u8)).collect();
                            let mut file = std::fs::File::create(out_dir.join(format!("{name}_{tag}_{who}_{part}.pgm"))).expect("a picture");
                            write!(file, "P5\n{w} {w}\n255\n").expect("its head");
                            file.write_all(&px).expect("its cells");
                        }
                    }
                }
            }
        }
        // (The tile edges' step: the mean |Δ trees| of neighbouring 16 m cells across a 16 m tile's edge, against the pairs one
        // to four cells inside the tiles.)
        if full_side > 0 {
            let fs = full_side / PER as usize;
            let (mut edge, mut ne, mut inner, mut ni) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for y in 0..full_side {
                for x in 0..full_side - 1 {
                    for (a, b, along) in [((x, y), (x + 1, y), x), ((y, x), (y, x + 1), x)] {
                        let (va, vb) = (full[a.1 * full_side + a.0], full[b.1 * full_side + b.0]);
                        if !va.is_finite() || !vb.is_finite() {
                            continue;
                        }
                        let d = f64::from((va - vb).abs());
                        let m = (along + 1) % fs;
                        if m == 0 {
                            edge += d;
                            ne += 1.0;
                        } else if (1..=4).contains(&m) || (fs - 4..fs).contains(&m) {
                            inner += d;
                            ni += 1.0;
                        }
                    }
                }
            }
            println!(
                "  the 16 m tile edges' step: |Δ trees| across an edge {:.4} against {:.4} beside it (ratio {:.2})",
                edge / ne.max(1.0),
                inner / ni.max(1.0),
                (edge / ne.max(1.0)) / (inner / ni.max(1.0)).max(1e-12)
            );
        }
        // (B0 item 5 printed: each 128 m class's 16 m cells by their own area's octave, and the bare share both ways.)
        for (class, cname) in ["own cell", "hollow 2-16", "channel >16"].iter().enumerate() {
            let tot: f64 = sub_hist[class].iter().map(|h| h.1).sum();
            if tot < 1.0 {
                continue;
            }
            let mut line = format!("  B0 16 m areas under the 128 m {cname:<12} (n {:>7}):", tot as u64);
            let mut cum = 0.0;
            for (oct, h) in sub_hist[class].iter().enumerate() {
                if h.1 >= 1.0 {
                    cum += h.1;
                    line += &format!(" 2^{oct} {:.1}%/{:.2}", 100.0 * h.1 / tot, h.0 / h.1);
                    let _ = cum;
                }
            }
            println!("{line}");
        }
        if cells_out {
            // Each cell's row: its height (m), its area (its own cells), its slope, the 16 m trees' mean, the law's, and its 16 m
            // areas at the middles of eight equal shares.
            let b = cache.fine().expect("the 128 m ground");
            let mut bytes: Vec<u8> = Vec::with_capacity(side * side * 52);
            for at in 0..side * side {
                let z = b.sample0(
                    pick.face,
                    i64::from(pick.tx) * side as i64 + (at % side) as i64,
                    i64::from(pick.ty) * side as i64 + (at / side) as i64,
                );
                let z = z.filter(|&h| h != vd_terrain::fine::stitch::MISSING).map_or(f32::NAN, |h| h as f32 / 4.0);
                let trees = if held[at] > 0 { (fold[at][0] / f64::from(held[at])) as f32 } else { f32::NAN };
                let law = coarse.cells[at].map_or(f32::NAN, |c| c[0] as f32);
                let mut a = std::mem::take(&mut under[at]);
                a.sort_by(f32::total_cmp);
                let share = |k: usize| if a.is_empty() { f32::NAN } else { a[(2 * k + 1) * a.len() / 16] };
                for v in [z, runon[at] as f32, steep[at], trees, law].into_iter().chain((0..8).map(share)) {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            std::fs::write(out_dir.join(format!("{}_{}_{}_cells.f32", pick.face.index(), pick.tx, pick.ty)), bytes).expect("the cells");
        }
        for (areas, name) in [(&areas, "areas"), (&areas4, "areas4"), (&areas5, "areas5")] {
            let path = out_dir.join(format!("{}_{}_{}_{name}.csv", pick.face.index(), pick.tx, pick.ty));
            let mut f = std::fs::File::create(&path).expect("the area table's file");
            writeln!(f, "slope,area,bin,cells,crowns").expect("its head");
            for (at, h) in areas.iter().enumerate() {
                for (bin, v) in h.iter().enumerate().filter(|(_, v)| v[1] > 0.0) {
                    writeln!(f, "{},{},{bin},{},{:.3}", at / AREA_CLASSES, at % AREA_CLASSES, v[1], v[0]).expect("a line");
                }
            }
        }
        {
            let (mut nb, mut b128, mut b16, mut sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for at in 0..side * side {
                let (Some(c), true) = (coarse.cells[at], held[at] > 0) else { continue };
                let f = fold_bare[at] / f64::from(held[at]);
                nb += 1.0;
                b128 += c[8];
                b16 += f;
                sq += (c[8] - f) * (c[8] - f);
            }
            let nb = nb.max(1.0);
            println!("  bare: 128 m {:.3}, the 16 m fold {:.3}, RMS {:.3}", b128 / nb, b16 / nb, (sq / nb).sqrt());
        }
        let dry_mean = dry.iter().sum::<f64>() / dry.len() as f64;
        println!("  the 128 m dry share's mean {dry_mean:.3}, its least {:.3}", dry.iter().copied().fold(1.0, f64::min));
        let name = format!("{}_{}_{}", pick.face.index(), pick.tx, pick.ty);
        let px = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let coarse_px: Vec<u8> = coarse.cells.iter().map(|c| c.map_or(0, |c| px(c[0]))).collect();
        let fold_px: Vec<u8> = (0..side * side)
            .map(|at| if held[at] > 0 { px(fold[at][0] / f64::from(held[at])) } else { 0 })
            .collect();
        let diff_px: Vec<u8> = diff.iter().map(|d| if d.is_nan() { 0 } else { px(0.5 + d * 0.5) }).collect();
        let runon_px: Vec<u8> = runon.iter().map(|a| px(f64::from(a.max(1.0)).log10() / 5.0)).collect();
        for (what, data) in [("trees128", &coarse_px), ("trees16fold", &fold_px), ("diff", &diff_px), ("runon128", &runon_px)] {
            let path = out_dir.join(format!("{name}_{what}.pgm"));
            let mut f = std::fs::File::create(&path).expect("a picture");
            write!(f, "P5\n{side} {side}\n255\n").expect("its head");
            f.write_all(data).expect("its cells");
        }
        println!("  pictures: {}/{name}_*.pgm", out_dir.display());
    }
}

/// ★ A 128 m TILE'S 512 m GROUND'S OWN RUN-ON (the far design §20): each 512 m cell's upslope area in 512 m cells, routed over the tile
/// and its neighbours' far levels (finished tiles' and far copies' alike), as a far copy's words can read it. `None` where the tile
/// is not stored.
fn copy_areas(
    store: &vd_io_prod::store::RedbStore,
    (body, lattice, sea_m): (
        &vd_terrain::body::BodyDefinition,
        &vd_terrain::macro_lattice::MacroLattice,
        i16,
    ),
    input: u64,
    key: TileKey,
) -> Option<Vec<f64>> {
    use vd_terrain::fine::runon::{HALO, inner_areas};
    use vd_terrain::plants::far_words::WORDS_LO;
    let l1 = FineLevel::L1;
    let geom = vd_terrain::fine::level::LevelGeom::of(l1, body, lattice)?;
    let side = (1usize << geom.ts) >> WORDS_LO;
    let mut book = vd_terrain::fine::read::FineBook::new(l1, body, lattice, sea_m)?;
    let (x0, y0, s) = (
        i64::from(key.tx) * side as i64,
        i64::from(key.ty) * side as i64,
        side as i64,
    );
    let mut near: BTreeSet<TileKey> = BTreeSet::from([key]);
    for dy in [-1, s / 2, s] {
        for dx in [-1, s / 2, s] {
            near.insert(book.key_at(key.face, WORDS_LO, x0 + dx, y0 + dy));
        }
    }
    for k in near {
        let at = |form| FineAt {
            form,
            input,
            level: l1.id(),
            face: k.face.index(),
            tx: k.tx as u32,
            ty: k.ty as u32,
        };
        let whole = read_fine_record(store, &at(FineForm::Finished))
            .ok()
            .flatten();
        let far = || read_fine_record(store, &at(FineForm::Far)).ok().flatten();
        let got = match whole {
            Some(b) => {
                vd_terrain::fine::tile::decode_water_levels_runon(&b, l1).map(|(_, l, _)| (0, l))
            }
            None => far().and_then(|b| {
                vd_terrain::fine::tile::decode_water_range_runon(&b, l1)
                    .map(|(_, lo, l, _)| (lo, l))
            }),
        };
        if let Some((lo, levels)) = got {
            book.insert_water_from(k, lo, levels);
        }
    }
    let wn = (side + 2 * HALO) as i64;
    let win: Vec<f64> = (0..wn * wn)
        .map(|q| {
            book.sample_at(
                key.face,
                WORDS_LO,
                x0 - HALO as i64 + q % wn,
                y0 - HALO as i64 + q / wn,
            )
            .filter(|z| *z != vd_terrain::fine::stitch::MISSING)
            .map_or(f64::NAN, |z| f64::from(z) / 4.0)
        })
        .collect();
    inner_areas(&win, side, HALO)
}

fn stored_tiles(store: &vd_io_prod::store::RedbStore, input: u64, level: FineLevel) -> Vec<TileKey> {
    let (base, _) = fine_word_range(FineForm::Finished, input);
    let mut from = base.clone();
    from.push(level.id());
    let mut to = base;
    to.push(level.id() + 1);
    let at = from.len() - 1;
    let mut out = Vec::new();
    while let Some((key, _)) = store.range(&from, &to, 1).into_iter().next() {
        let face = key[at + 1];
        let tx = u32::from_be_bytes(key[at + 2..at + 6].try_into().expect("tx"));
        let ty = u32::from_be_bytes(key[at + 6..at + 10].try_into().expect("ty"));
        out.push(TileKey { face: Face::from_index(face).expect("a face"), tx: tx as i32, ty: ty as i32 });
        from.truncate(at + 1);
        from.push(face);
        from.extend_from_slice(&tx.to_be_bytes());
        from.extend_from_slice(&(ty + 1).to_be_bytes());
    }
    out
}

fn load(
    rx: &mut ArtifactReceiver,
    store: &vd_io_prod::store::RedbStore,
    realm: RealmId,
    (level, input): (FineLevel, u64),
    key: TileKey,
) {
    let at = FineAt {
        form: FineForm::Finished,
        input,
        level: level.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
    };
    let Ok(Some(record)) = read_fine_record(store, &at) else {
        return;
    };
    let Some(range) = water_range_record(&record, 0, level.mean_levels() + 1) else {
        return;
    };
    let _ = rx.accept(BulkMsg::FineTilePart {
        realm,
        level: level.id(),
        face: key.face.index(),
        tx: key.tx as u32,
        ty: key.ty as u32,
        part: 0,
        parts: 1,
        bytes: range,
    });
}

/// One 128 m cell of the rock's sub-cell bench: its own soil potential and hillslope share, then its bare rock and its trees as the
/// 128 m plane draws them today and as the 16 m planes fold to it.
struct RockCell {
    potential: f64,
    hill: f64,
    today: [f64; 2],
    fold: [f64; 2],
}

/// The normal distribution's share under `x` (Abramowitz & Stegun 7.1.26's error function, 1.5e-7).
fn normal_share(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let tail = 0.5 * poly * (-z * z).exp();
    if x > 0.0 { 1.0 - tail } else { tail }
}

/// The value whose share under it is `q` (halving on [`normal_share`]).
fn normal_at(q: f64) -> f64 {
    let (mut lo, mut hi) = (-8.0f64, 8.0f64);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if normal_share(mid) < q {
            lo = mid
        } else {
            hi = mid
        }
    }
    0.5 * (lo + hi)
}

/// ★ THE ROCK'S SUB-CELL LAW MEASURED (the far design §19 item 7, ruling B419's wave; `VD_BENCH_ROCK_SUBCELL=1`). The 128 m level
/// lays each node's landslide share on WHOLE cells, the lowest soil potentials first: whole crest cells of rock, a bright network
/// that rung 8 draws and rung 9's 512 m cells average away. Printed: (1) how much of a 128 m cell the 16 m level draws bare, by the
/// rank of the cell's own potential in its node and the node's share; (2) one law's fit — the cell's rank `q` and its 16 m cells'
/// ranks two normals of one correlation `r`, so a cell's share is `Φ((Φ⁻¹(e) − r·Φ⁻¹(q)) / √(1 − r²))`, whose mean over a node is
/// the node's share `e` at every `r` (`r = 1` today's whole cells, `r = 0` one flat share) — against the fold at 128, 256 and 512 m;
/// (3) the pattern's strength inside the nodes (the scatter about each node's mean) at the three sizes, today, by the law and in
/// the fold: what the 8/9 edge loses is the 256 m scatter less the 512 m one.
fn rock_subcell(
    out_dir: &std::path::Path,
    name: &str,
    side: usize,
    cell_m: usize,
    cells: &[Option<RockCell>],
) -> f64 {
    let per = side / PER as usize;
    let nodes = PER as usize;
    // (The far copies' level has no plane of its own to read: today's rule is the law at `r = 1`.)
    let known = cells.iter().flatten().any(|c| c.today[0].is_finite());
    // Each cell's rank in its node (its weight's middle, lowest potential first) and its node's share by the fold.
    let mut rank = vec![f64::NAN; side * side];
    let mut share = vec![f64::NAN; side * side];
    for n in 0..nodes * nodes {
        let (x0, y0) = ((n % nodes) * per, (n / nodes) * per);
        let mut at: Vec<usize> = (0..per * per)
            .map(|q| (y0 + q / per) * side + x0 + q % per)
            .filter(|&a| cells[a].as_ref().is_some_and(|c| c.hill > 0.0))
            .collect();
        at.sort_by(|&a, &b| {
            let p = |i: usize| cells[i].as_ref().map_or(0.0, |c| c.potential);
            p(a).total_cmp(&p(b))
        });
        let of = |a: usize| cells[a].as_ref().expect("a cell kept above");
        let total: f64 = at.iter().map(|&a| of(a).hill).sum();
        if total <= 0.0 {
            continue;
        }
        let e = at.iter().map(|&a| of(a).fold[0]).sum::<f64>() / total;
        let mut acc = 0.0;
        for &a in &at {
            rank[a] = (acc + 0.5 * of(a).hill) / total;
            share[a] = e.clamp(0.0, 1.0);
            acc += of(a).hill;
        }
    }
    println!(
        "\n  THE ROCK UNDER A {cell_m} m CELL ({name}): the 16 m fold's bare share over the node's, by the cell's rank (tenths, the lowest potential first)"
    );
    for (lo, hi) in [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01)] {
        let mut sum = [[0.0f64; 3]; 10];
        for at in 0..side * side {
            let (Some(c), true) = (
                &cells[at],
                rank[at].is_finite() && share[at] >= lo && share[at] < hi && share[at] > 0.0,
            ) else {
                continue;
            };
            let d = ((rank[at] * 10.0) as usize).min(9);
            sum[d][0] += c.fold[0] / share[at];
            sum[d][1] += c.today[0] / share[at];
            sum[d][2] += 1.0;
        }
        let n: f64 = sum.iter().map(|s| s[2]).sum();
        if n < 100.0 {
            continue;
        }
        let row = |k: usize| {
            sum.iter()
                .map(|s| format!("{:5.2}", s[k] / s[2].max(1.0)))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!(
            "    node share {lo:.1}–{:.1} ({:>6} cells)\n      the fold {}",
            hi.min(1.0),
            n as u64,
            row(0)
        );
        if known {
            println!("      today    {}", row(1));
        }
    }
    // The law at a correlation: each cell's share from its rank and its node's share.
    let law = |r: f64| -> Vec<f64> {
        (0..side * side)
            .map(|at| {
                let (Some(c), true) = (&cells[at], rank[at].is_finite()) else {
                    return f64::NAN;
                };
                let e = share[at];
                if e <= 0.0 {
                    return 0.0;
                }
                if e >= 1.0 {
                    return c.hill;
                }
                if r >= 1.0 {
                    return if rank[at] < e { c.hill } else { 0.0 };
                }
                c.hill
                    * normal_share((normal_at(e) - r * normal_at(rank[at])) / (1.0 - r * r).sqrt())
            })
            .collect()
    };
    let field = |k: usize, fold: bool| -> Vec<f64> {
        cells
            .iter()
            .map(|c| {
                c.as_ref()
                    .map_or(f64::NAN, |c| if fold { c.fold[k] } else { c.today[k] })
            })
            .collect()
    };
    // A field's means over squares of `f` cells; not a number where a square holds none.
    let folded = |v: &[f64], f: usize| -> Vec<f64> {
        let w = side / f;
        (0..w * w)
            .map(|q| {
                let (x0, y0) = ((q % w) * f, (q / w) * f);
                let (mut s, mut n) = (0.0f64, 0.0f64);
                for y in y0..y0 + f {
                    for x in x0..x0 + f {
                        let a = v[y * side + x];
                        if a.is_finite() {
                            s += a;
                            n += 1.0;
                        }
                    }
                }
                if n > 0.0 { s / n } else { f64::NAN }
            })
            .collect()
    };
    let rms = |a: &[f64], b: &[f64]| {
        let (mut s, mut n) = (0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            if x.is_finite() && y.is_finite() {
                s += (x - y) * (x - y);
                n += 1.0;
            }
        }
        (s / n.max(1.0)).sqrt()
    };
    // The scatter about each node's mean at squares of `f` cells.
    let scatter = |v: &[f64], f: usize| {
        let (w, p) = (side / f, per / f);
        let g = folded(v, f);
        let (mut s, mut n) = (0.0f64, 0.0f64);
        for q in 0..nodes * nodes {
            let (x0, y0) = ((q % nodes) * p, (q / nodes) * p);
            let xs: Vec<f64> = (0..p * p)
                .map(|i| g[(y0 + i / p) * w + x0 + i % p])
                .filter(|a| a.is_finite())
                .collect();
            let m = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
            s += xs.iter().map(|a| (a - m) * (a - m)).sum::<f64>();
            n += xs.len() as f64;
        }
        (s / n.max(1.0)).sqrt()
    };
    let truth = field(0, true);
    let line = |what: &str, v: &[f64]| {
        let (a, b): (Vec<String>, Vec<String>) = [1usize, 2, 4]
            .iter()
            .map(|&f| {
                (
                    format!("{:.3}", rms(&folded(v, f), &folded(&truth, f))),
                    format!("{:.3}", scatter(v, f)),
                )
            })
            .unzip();
        println!(
            "    {what:<24} RMS to the fold {} | scatter in a node {}",
            a.join(" / "),
            b.join(" / ")
        );
    };
    println!(
        "  BARE ROCK at {cell_m} / {} / {} m:",
        2 * cell_m,
        4 * cell_m
    );
    line("the 16 m fold", &truth);
    if known {
        line("today", &field(0, false));
    }
    let mut best = (f64::INFINITY, 0.0);
    for k in 0..=20 {
        let r = f64::from(k) / 20.0;
        let v = law(r);
        let e = rms(&v, &truth);
        if e < best.0 {
            best = (e, r);
        }
        if k % 4 == 0 {
            line(&format!("the law, r = {r:.2}"), &v);
        }
    }
    line(&format!("the law's best, r = {:.2}", best.1), &law(best.1));
    println!(
        "  TREES, the scatter in a node at {cell_m} / {} / {} m:",
        2 * cell_m,
        4 * cell_m
    );
    for (what, fold) in [("the 16 m fold", true), ("today", false)] {
        if !(fold || known) {
            continue;
        }
        let v = field(1, fold);
        println!(
            "    {what:<24} {:.3} / {:.3} / {:.3}",
            scatter(&v, 1),
            scatter(&v, 2),
            scatter(&v, 4)
        );
    }
    for (what, v) in [
        ("rock_today", field(0, false)),
        ("rock_fold", truth.clone()),
        ("rock_law", law(best.1)),
        ("trees_today", field(1, false)),
        ("trees_fold", field(1, true)),
    ] {
        let g = folded(&v, 2);
        let w = side / 2;
        let px: Vec<u8> = g
            .iter()
            .map(|a| {
                if a.is_finite() {
                    (a.clamp(0.0, 1.0) * 255.0).round() as u8
                } else {
                    0
                }
            })
            .collect();
        let mut f =
            std::fs::File::create(out_dir.join(format!("{name}_{what}_{}m.pgm", 2 * cell_m)))
                .expect("a picture");
        write!(f, "P5\n{w} {w}\n255\n").expect("its head");
        f.write_all(&px).expect("its cells");
    }
    best.1
}

/// A field of `[trees, bare rock]` over `side` cells a side folded over squares of `f` cells; `None` where a square holds none.
fn folded_pairs(v: &[Option<[f64; 2]>], side: usize, f: usize) -> Vec<Option<[f64; 2]>> {
    let w = side / f;
    (0..w * w)
        .map(|q| {
            let (mut s, mut n) = ([0.0f64; 2], 0.0f64);
            for k in 0..f * f {
                if let Some(c) = v[((q / w) * f + k / f) * side + (q % w) * f + k % f] {
                    s = [s[0] + c[0], s[1] + c[1]];
                    n += 1.0;
                }
            }
            (n > 0.0).then(|| s.map(|a| a / n))
        })
        .collect()
}

/// ★ ONE RULE'S CELLS (`w` a side) against the 16 m fold (`truth`, `side` 128 m cells a side), both folded to 512 m: the trees' and
/// the bare rock's mean, the RMS to the fold, the scatter inside a node; then the trees standing on cells more than half rock.
fn rule_line(who: &str, w: usize, v: &[Option<[f64; 2]>], truth: &[Option<[f64; 2]>], side: usize) {
    let n = side / 4;
    let (v, truth) = (folded_pairs(v, w, w / n), folded_pairs(truth, side, 4));
    let per = n / PER as usize;
    let mut line = format!("    {who:<32}");
    for (what, k) in [("trees", 0usize), ("rock", 1)] {
        let (mut m, mut t, mut sq, mut c) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut s, mut sn) = (0.0f64, 0.0f64);
        for node in 0..(PER * PER) as usize {
            let (x0, y0) = ((node % PER as usize) * per, (node / PER as usize) * per);
            let xs: Vec<(f64, f64)> = (0..per * per)
                .filter_map(|q| {
                    let at = (y0 + q / per) * n + x0 + q % per;
                    v[at].zip(truth[at]).map(|(a, b)| (a[k], b[k]))
                })
                .collect();
            let mid = xs.iter().map(|x| x.0).sum::<f64>() / xs.len().max(1) as f64;
            for (a, b) in &xs {
                m += a;
                t += b;
                sq += (a - b) * (a - b);
                s += (a - mid) * (a - mid);
            }
            c += xs.len() as f64;
            sn += xs.len() as f64;
        }
        let c = c.max(1.0);
        line += &format!(
            " {what} {:.3} (fold {:.3}) RMS {:.3} scatter {:.3} |",
            m / c,
            t / c,
            (sq / c).sqrt(),
            (s / sn.max(1.0)).sqrt()
        );
    }
    let rocky: Vec<([f64; 2], [f64; 2])> = v
        .iter()
        .zip(&truth)
        .filter_map(|(a, b)| a.zip(*b))
        .filter(|(a, _)| a[1] > 0.5)
        .collect();
    let mean = |k: usize| {
        rocky
            .iter()
            .map(|(a, b)| if k == 0 { a[0] } else { b[0] })
            .sum::<f64>()
            / rocky.len().max(1) as f64
    };
    println!(
        "{line} on {} rocky cells trees {:.3} (fold {:.3})",
        rocky.len(),
        mean(0),
        mean(1)
    );
}

/// ★ WHAT A PLACE SEES WHEN THE RING PASSES (ruling B419's wave): each 256 m column of the plane (rung 8) less the 512 m word that
/// takes its place (rung 9) — the trees' and the rock's mean change and its RMS — beside the change the finest ground itself makes
/// between the two sizes (what a coarser cell must lose).
fn passing(
    who: &str,
    (plane, side): (&[Option<[f64; 2]>], usize),
    (words, n): (&[Option<[f64; 2]>], usize),
    truth: &[Option<[f64; 2]>],
) {
    let near = folded_pairs(plane, side, 2);
    let (t256, t512) = (folded_pairs(truth, side, 2), folded_pairs(truth, side, 4));
    let w = side / 2;
    let change = |a: &[Option<[f64; 2]>], b: &[Option<[f64; 2]>], k: usize| {
        let (mut d, mut sq, mut c) = (0.0f64, 0.0f64, 0.0f64);
        for (at, a) in a.iter().enumerate() {
            if let (Some(a), Some(b)) = (a, &b[(at / w / 2) * n + at % w / 2]) {
                d += b[k] - a[k];
                sq += (b[k] - a[k]) * (b[k] - a[k]);
                c += 1.0;
            }
        }
        format!("{:+.3} rms {:.3}", d / c.max(1.0), (sq / c.max(1.0)).sqrt())
    };
    println!(
        "    THE RING'S CHANGE, {who}: trees {} | rock {} | the finest ground's own: trees {} | rock {}",
        change(&near, words, 0),
        change(&near, words, 1),
        change(&t256, &t512, 0),
        change(&t256, &t512, 1)
    );
}
