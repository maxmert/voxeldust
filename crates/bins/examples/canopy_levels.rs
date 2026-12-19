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
//! [--count N]` (the 128 m tile; without it the N stored 128 m tiles of least relief whose 16 m tiles are all stored).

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
    let named: Option<TileKey> = flag("--tile").map(|t| {
        let p: Vec<i32> = t.split(':').map(|x| x.parse().expect("f:tx:ty")).collect();
        TileKey { face: Face::from_index(p[0] as u8).expect("a face"), tx: p[1], ty: p[2] }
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
    let picks: Vec<TileKey> = match named {
        Some(k) => vec![k],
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
        let mut field = Field::new(&body, cache, realm, &lattice, words).expect("the laws read");
        let Some(coarse) = field.canopy_plane_cells_at(l1, pick.face, (pick.tx, pick.ty), PlaneLaw::Table) else {
            println!("{pick:?}: the 128 m plane is not held");
            continue;
        };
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
        let mut held = vec![0u32; side * side];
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
                        let class = if a128 <= 1.5 { 0 } else if a128 <= 16.0 { 1 } else { 2 };
                        sub_hist[class][oct].0 += c[0];
                        sub_hist[class][oct].1 += 1.0;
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
