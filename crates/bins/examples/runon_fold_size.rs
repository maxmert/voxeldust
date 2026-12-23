//! ★ THE RUN-ON FOLD'S SIZE (ruling B377 §6.3, SL6's honest size): the coded bytes the run-on fold adds to a 128 m tile's far
//! copies (levels 2–5) and to its whole record, level by level, on REAL solved ground — the 128 m tiles' finished level 0 a
//! client's disk cache keeps (`vd_bins::disk_cache`, one record a level; never a realm store): every tile whose eight neighbours'
//! level 0 the cache holds on the same face, its window routed as the planet's shard routes it (`FinishedRound::runon_fold`: the tile's
//! finished square and [`HALO`] cells of its neighbours' finished ground round it, `square_fold`), its levels' water as the shard
//! folds it (`class_mean_levels`, `water_mean_levels`). With no cache, a deterministic synthetic tile (fractal relief with its pits
//! filled, so it drains) — said so on the output.
//!
//! **Example.** `cargo run --release -p vd-bins --example runon_fold_size -- --max 64` prints one line a tile and the totals:
//! the far copies' bytes without and with the fold, the fold's bytes at each level, the classes a level-2 cell holds, and the
//! store's growth over the home planet's 53 674 advance tiles.
//!
//! Flags: `--dir <a cache directory>` (default: the cache's directory holding the most 128 m level-0 records), `--max <tiles>`
//! (default 64), `--synthetic`.

use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::path::{Path, PathBuf};

use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::runon::{CLASSES, HALO, square_fold};
use vd_terrain::fine::stitch::MISSING;
use vd_terrain::fine::tile::{
    RUNON_FOLD_LO, WaterLevels, class_mean_levels, decode_water_range, decode_water_range_runon,
    encode_water_levels, encode_water_levels_runon, water_mean_levels, water_range_record,
};

/// The home planet's land and shallow 128 m tiles the advance keeps far copies of (B269).
const ADVANCE_TILES: f64 = 53_674.0;
/// The far copies' first level (`vd_bins::fine_source::FAR_FIRST_LEVEL`).
const FAR: u32 = 2;

/// One tile's measured sizes.
#[derive(Default, Clone, Copy)]
struct Sizes {
    far_old: usize,
    far_new: usize,
    whole_old: usize,
    whole_new: usize,
    fold_by_level: [usize; 6],
    classes_l2: f64,
    held_fold: usize,
    /// Each class plane's coded bytes at level 2.
    class_l2: [usize; CLASSES],
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let max: usize = flag("--max").and_then(|v| v.parse().ok()).unwrap_or(64);
    let synthetic = args.iter().any(|a| a == "--synthetic");
    let dir = flag("--dir").map(PathBuf::from).or_else(best_dir);
    let means = FineLevel::L1.mean_levels();
    let mut all = Vec::new();
    match dir.filter(|_| !synthetic) {
        Some(dir) => {
            let tiles = level0_tiles(&dir);
            let centres: Vec<(u8, u32, u32)> = tiles
                .iter()
                .copied()
                .filter(|&(f, x, y)| {
                    (-1..=1i64).all(|dy| {
                        (-1..=1i64).all(|dx| {
                            let (nx, ny) = (i64::from(x) + dx, i64::from(y) + dy);
                            nx >= 0 && ny >= 0 && tiles.contains(&(f, nx as u32, ny as u32))
                        })
                    })
                })
                .collect();
            println!(
                "REAL solved ground: {} (128 m level-0 records of {} tiles, {} with their eight neighbours; measuring {})",
                dir.display(),
                tiles.len(),
                centres.len(),
                centres.len().min(max)
            );
            for &(f, x, y) in centres.iter().take(max) {
                let mut block = BTreeMap::new();
                for dy in -1..=1i64 {
                    for dx in -1..=1i64 {
                        let (nx, ny) = ((i64::from(x) + dx) as u32, (i64::from(y) + dy) as u32);
                        let bytes = std::fs::read(dir.join(format!("fine-1-{f}-{nx}-{ny}-0.rec")))
                            .expect("a record the listing named");
                        let (ts, lo, levels) =
                            decode_water_range(&bytes, FineLevel::L1).expect("a level-0 record");
                        assert_eq!(lo, 0);
                        block.insert((dx, dy), (ts, levels));
                    }
                }
                let ts = block[&(0, 0)].0;
                let side = 1usize << ts;
                let w = side + 2 * HALO;
                let mut h = vec![f64::NAN; w * w];
                for wy in 0..w {
                    for wx in 0..w {
                        // The window's cell in the tile's chart (the centre tile from `HALO`), and the tile that holds it.
                        let (gx, gy) = (wx as i64 - HALO as i64, wy as i64 - HALO as i64);
                        let (tx, ty) = (gx.div_euclid(side as i64), gy.div_euclid(side as i64));
                        let (lx, ly) = (gx.rem_euclid(side as i64), gy.rem_euclid(side as i64));
                        let q = block[&(tx, ty)].1.heights[0][ly as usize * side + lx as usize];
                        h[wy * w + wx] = f64::from(q) / 4.0;
                    }
                }
                let centre = &block[&(0, 0)].1;
                let s = measure(
                    &h,
                    side,
                    ts,
                    &centre.heights[0],
                    &centre.level[0],
                    &centre.wet[0],
                    means,
                );
                print_tile(&format!("face {f} tile ({x}, {y})"), &s);
                all.push(s);
            }
        }
        None => {
            println!(
                "SYNTHETIC ground (no disk cache read): fractal relief, its pits filled so every cell drains"
            );
            let ts = 9u32;
            let side = 1usize << ts;
            let w = side + 2 * HALO;
            for seed in 0..max.min(8) as u64 {
                let h = synthetic_window(w, seed);
                let ground: Vec<i32> = (0..side * side)
                    .map(|c| {
                        let (x, y) = (c % side + HALO, c / side + HALO);
                        (h[y * w + x] * 4.0).round() as i32
                    })
                    .collect();
                let level = vec![MISSING; side * side];
                let wet = vec![0; side * side];
                let s = measure(&h, side, ts, &ground, &level, &wet, means);
                print_tile(&format!("synthetic {seed}"), &s);
                all.push(s);
            }
        }
    }
    if all.is_empty() {
        println!("no tile measured");
        return;
    }
    let n = all.len() as f64;
    let mean = |f: &dyn Fn(&Sizes) -> usize| all.iter().map(f).sum::<usize>() as f64 / n;
    let (far_old, far_new) = (mean(&|s| s.far_old), mean(&|s| s.far_new));
    let (whole_old, whole_new) = (mean(&|s| s.whole_old), mean(&|s| s.whole_new));
    println!("--- {} tiles, the mean a tile:", all.len());
    println!(
        "far copies (levels {FAR}-{means}): {:.1} KB -> {:.1} KB (+{:.1} KB, +{:.0} %)",
        far_old / 1e3,
        far_new / 1e3,
        (far_new - far_old) / 1e3,
        100.0 * (far_new - far_old) / far_old
    );
    println!(
        "whole record: {:.1} KB -> {:.1} KB (+{:.1} %)",
        whole_old / 1e3,
        whole_new / 1e3,
        100.0 * (whole_new - whole_old) / whole_old
    );
    for k in FAR as usize..=means as usize {
        println!(
            "  level {k}: the fold's eight planes {:.2} KB ({} cells)",
            mean(&|s| s.fold_by_level[k]) / 1e3,
            (1usize << (9 - k)).pow(2)
        );
    }
    println!(
        "  level 2 by class 0..7: {:?} B",
        (0..CLASSES)
            .map(|b| mean(&|s| s.class_l2[b]).round() as usize)
            .collect::<Vec<_>>()
    );
    println!(
        "a level-2 cell holds {:.2} classes on the mean; the client holds the fold in {:.0} KB a tile from level 2 (16 bits a count)",
        all.iter().map(|s| s.classes_l2).sum::<f64>() / n,
        mean(&|s| s.held_fold) / 1e3
    );
    println!(
        "the home planet's advance ({ADVANCE_TILES} tiles' far copies): {:.2} GB -> {:.2} GB (+{:.2} GB)",
        far_old * ADVANCE_TILES / 1e9,
        far_new * ADVANCE_TILES / 1e9,
        (far_new - far_old) * ADVANCE_TILES / 1e9
    );
}

/// One tile: its fold over the window `h`, its levels' water as the shard folds them, and the records with and without the fold.
fn measure(
    h: &[f64],
    side: usize,
    ts: u32,
    ground: &[i32],
    level: &[i32],
    wet: &[i32],
    means: u32,
) -> Sizes {
    let fold = square_fold(h, side, HALO, RUNON_FOLD_LO as u8, means as u8).expect("a fold");
    let heights = class_mean_levels(ground, level, wet, side, means).expect("the means");
    let (lv, wt) = water_mean_levels(level, wet, side, means);
    let mut levels = WaterLevels {
        heights: vec![ground.to_vec()],
        level: vec![level.to_vec()],
        wet: vec![wet.to_vec()],
    };
    levels.heights.extend(heights);
    levels.level.extend(lv);
    levels.wet.extend(wt);
    let old = encode_water_levels(&levels, ts).expect("codes");
    let new = encode_water_levels_runon(&levels, ts, &[], &fold).expect("codes");
    let top = means + 1;
    let far_old = water_range_record(&old, FAR, top).expect("a range");
    let far_new = water_range_record(&new, FAR, top).expect("a range");
    // The fold comes back exactly from the far copies.
    let (_, _, _, back) = decode_water_range_runon(&far_new, FineLevel::L1).expect("decodes");
    assert_eq!(back, fold.iter().cloned().map(Some).collect::<Vec<_>>());
    let mut fold_by_level = [0usize; 6];
    for k in FAR..top {
        let a = water_range_record(&new, k, k + 1).expect("a level").len();
        let b = water_range_record(&old, k, k + 1).expect("a level").len();
        fold_by_level[k as usize] = a - b;
    }
    let classes_l2 = fold[0]
        .iter()
        .map(|c| c.iter().filter(|&&n| n > 0).count() as f64)
        .sum::<f64>()
        / fold[0].len() as f64;
    let held_fold = fold.iter().map(|p| p.len() * CLASSES * 2).sum();
    let s2 = side >> FAR;
    let mut class_l2 = [0usize; CLASSES];
    for (b, bytes) in class_l2.iter_mut().enumerate() {
        let plane: Vec<i32> = fold[0].iter().map(|c| c[b] as i32).collect();
        *bytes = vd_terrain::fine::coder::encode(&plane, s2, s2)
            .expect("codes")
            .len()
            + 4;
    }
    Sizes {
        far_old: far_old.len(),
        far_new: far_new.len(),
        whole_old: old.len(),
        whole_new: new.len(),
        fold_by_level,
        classes_l2,
        held_fold,
        class_l2,
    }
}

fn print_tile(name: &str, s: &Sizes) {
    println!(
        "{name}: far {} -> {} B (+{:.0} %), whole {} -> {} B; fold by level 2..5 {:?} B; classes a level-2 cell {:.2}",
        s.far_old,
        s.far_new,
        100.0 * (s.far_new as f64 - s.far_old as f64) / s.far_old as f64,
        s.whole_old,
        s.whole_new,
        &s.fold_by_level[2..],
        s.classes_l2
    );
}

/// The 128 m level-0 records a cache directory holds, by face and tile.
fn level0_tiles(dir: &Path) -> BTreeSet<(u8, u32, u32)> {
    std::fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let rest = name.strip_prefix("fine-1-")?.strip_suffix("-0.rec")?;
                    let mut p = rest.split('-').map(|v| v.parse::<u32>().ok());
                    Some((p.next()?? as u8, p.next()??, p.next()??))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The cache's directory holding the most 128 m level-0 records.
fn best_dir() -> Option<PathBuf> {
    let root = vd_bins::disk_cache::default_root()?;
    std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .map(|p| (level0_tiles(&p).len(), p))
        .filter(|(n, _)| *n > 0)
        .max_by_key(|(n, _)| *n)
        .map(|(_, p)| p)
}

/// A synthetic window `w` cells wide (metres): six octaves of hashed value noise, 8 km to 256 m wavelengths at 128 m cells,
/// amplitude falling as the wavelength (relief ~1.5 km), its pits then filled with a rise of a millimetre a cell (a priority
/// flood from the window's edge), so the run-on gathers into valleys as on solved ground.
fn synthetic_window(w: usize, seed: u64) -> Vec<f64> {
    let hash = |x: i64, y: i64, o: u64| -> f64 {
        let mut z = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (seed.wrapping_add(o)).wrapping_mul(0x1656_67B1_9E37_79F9);
        z ^= z >> 31;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 29;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut h = vec![0.0; w * w];
    for (o, cells) in [64.0, 32.0, 16.0, 8.0, 4.0, 2.0].iter().enumerate() {
        let amp = 12.0 * cells;
        for y in 0..w {
            for x in 0..w {
                let (fx, fy) = (x as f64 / cells, y as f64 / cells);
                let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
                let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
                let s = |t: f64| t * t * (3.0 - 2.0 * t);
                let (sx, sy) = (s(ax), s(ay));
                let v = hash(ix, iy, o as u64) * (1.0 - sx) * (1.0 - sy)
                    + hash(ix + 1, iy, o as u64) * sx * (1.0 - sy)
                    + hash(ix, iy + 1, o as u64) * (1.0 - sx) * sy
                    + hash(ix + 1, iy + 1, o as u64) * sx * sy;
                h[y * w + x] += amp * v;
            }
        }
    }
    // The priority flood: the edge drains; every cell rises to its spill and a millimetre a cell over it.
    #[derive(PartialEq)]
    struct Low(f64, usize);
    impl Eq for Low {}
    impl PartialOrd for Low {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Low {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
        }
    }
    let mut done = vec![false; w * w];
    let mut heap = BinaryHeap::new();
    for i in 0..w * w {
        let (x, y) = (i % w, i / w);
        if x == 0 || y == 0 || x == w - 1 || y == w - 1 {
            done[i] = true;
            heap.push(Low(h[i], i));
        }
    }
    while let Some(Low(z, i)) = heap.pop() {
        let (x, y) = ((i % w) as i64, (i / w) as i64);
        for (dx, dy) in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let (nx, ny) = (x + dx, y + dy);
            if nx < 0 || ny < 0 || nx >= w as i64 || ny >= w as i64 {
                continue;
            }
            let j = ny as usize * w + nx as usize;
            if !done[j] {
                done[j] = true;
                if h[j] <= z {
                    h[j] = z + 0.001;
                }
                heap.push(Low(h[j], j));
            }
        }
    }
    h
}
