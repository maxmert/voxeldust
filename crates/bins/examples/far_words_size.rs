//! ★ THE FAR WORDS' SIZE (the far design §12, option (b), the owner: "B" — the shard computes the far rungs' words per geometry
//! cell once per world version, the client only draws): what one more set of planes in a 128 m tile's far copies would cost, so the
//! SL6 ask states a measured size. Reads the realm store (the cluster down) and, for every `--every`-th stored 128 m tile, evaluates
//! at each of its far copies' 512 m cells (level 2, `fine_source::FAR_FIRST_LEVEL`) the laws the shard would run:
//!
//! - THE CANOPY: the canopy law over the cell's run-on classes, height and dry share (`LawField::law_parts`, the crowns before the
//!   rock): the trees, the open green, the herbs, the grass, the shrubs, the shrubs' height, the willows' wet;
//! - THE BARE ROCK: each node's landslides' share (`substance::node`) placed over its 512 m cells by the steady soil law's potential
//!   on the copies' own heights (`soil::ground_plane`, lowest potential first, as the 16 m plane places it);
//! - THE ROCK: the outcrop rule at the cell's own height (`structure::outcrop` blocks, `drawn_rocks` / `drawn_basement`), as shares
//!   of the materials — and, beside it, the same as three kind planes (the strongest, the second, the split).
//!
//! Levels 3–5 (1–4 km) are the land-weighted means of level 2's. Each plane is coded per tile and level by the records' own coder
//! (`coder::encode_masked` over the land cells, a four-byte length each), beside the copies' own codes at that level (heights and
//! water; the run-on classes apart, which the canopy planes would replace at the far rungs).
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_words_size [-- --every 8] [-- --limit 400]`

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::stitch::MISSING;
use vd_terrain::fine::tile::{WET_FULL, decode_water_levels_runon, decode_water_range_runon, input_word_of};
use vd_terrain::substance::{MATERIALS, ROCK_MATERIALS, SHARE_ONE};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The first level the words are computed at (the far copies' first: 512 m cells on the home planet).
const K0: u32 = 2;
/// The coarsest far copy level.
const K_LAST: u32 = 5;
/// The canopy's planes.
const CANOPY: usize = 7;
/// The planes a level-2 cell carries: the canopy's, the bare share, then each material's share of the rock.
const PLANES: usize = CANOPY + 1 + MATERIALS;
const BARE: usize = CANOPY;
const ROCK: usize = CANOPY + 1;

/// Every tile stored under `input` in `form` at the 128 m level (`far_ground`'s listing).
fn stored(store: &vd_io_prod::store::RedbStore, form: FineForm, input: u64) -> BTreeSet<TileKey> {
    let level = FineLevel::L1.id();
    let (base, _) = fine_word_range(form, input);
    let mut from = base.clone();
    from.push(level);
    let mut to = base;
    to.push(level + 1);
    let at = from.len() - 1;
    let mut out = BTreeSet::new();
    while let Some((key, _)) = store.range(&from, &to, 1).into_iter().next() {
        let face = key[at + 1];
        let tx = u32::from_be_bytes(key[at + 2..at + 6].try_into().expect("tx"));
        let ty = u32::from_be_bytes(key[at + 6..at + 10].try_into().expect("ty"));
        out.insert(TileKey {
            face: Face::from_index(face).expect("a face"),
            tx: tx as i32,
            ty: ty as i32,
        });
        from.truncate(at + 1);
        from.push(face);
        from.extend_from_slice(&tx.to_be_bytes());
        from.extend_from_slice(&(ty + 1).to_be_bytes());
    }
    out
}

/// Each level's codes in a 128 m record: `(heights and water, run-on classes)` bytes, length prefixes included.
fn level_codes(record: &[u8]) -> BTreeMap<u32, (usize, usize)> {
    use vd_terrain::fine::tile::{
        RIVER_RANGE_FORM, RIVER_TILE_FORM, RUNON_FOLD_LO, RUNON_RANGE_FORM, RUNON_TILE_FORM, WATER_RANGE_FORM,
        WATER_TILE_FORM,
    };
    let mut out = BTreeMap::new();
    let Some(&form) = record.first() else {
        return out;
    };
    let (lo, count, mut at) = match form {
        WATER_TILE_FORM | RIVER_TILE_FORM | RUNON_TILE_FORM => (0u32, u32::from(record[1]), 3usize),
        WATER_RANGE_FORM | RIVER_RANGE_FORM | RUNON_RANGE_FORM => {
            (u32::from(record[1]), u32::from(record[2]), 4usize)
        }
        _ => return out,
    };
    let folds = (form == RUNON_TILE_FORM) | (form == RUNON_RANGE_FORM);
    for k in lo..lo + count {
        let runon = vd_terrain::fine::runon::CLASSES * usize::from(folds & (k >= RUNON_FOLD_LO));
        let mut sizes = (0usize, 0usize);
        for p in 0..3 + runon {
            let Some(len) = record.get(at..at + 4) else {
                return out;
            };
            let n = 4 + u32::from_le_bytes(len.try_into().expect("four bytes")) as usize;
            at += n;
            if p < 3 {
                sizes.0 += n;
            } else {
                sizes.1 += n;
            }
        }
        out.insert(k, sizes);
    }
    out
}

/// The potential under which the cells `(potential, weight)` reach `want`, lowest first (`plants::field::threshold`).
fn threshold(mut cells: Vec<(f32, f32)>, want: f64) -> f32 {
    if want <= 0.0 {
        return f32::NEG_INFINITY;
    }
    cells.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut acc = 0.0;
    for (p, w) in &cells {
        if acc >= want {
            return *p;
        }
        acc += f64::from(*w);
    }
    f32::INFINITY
}

/// One tile's measured bytes: per level `(canopy, bare, rock shares, rock kinds, copies' heights+water, copies' run-on)`.
#[derive(Clone, Debug, Default)]
struct TileBytes {
    levels: BTreeMap<u32, [usize; 6 + CANOPY]>,
    land_cells: usize,
    seconds: f64,
    /// Over the land cells at level 2: the trees, the grass, the bare share placed, the nodes' bare share, the rock answered.
    sums: [f64; 5],
}

/// A plane's coded size with its four-byte length; nothing for a plane with no value over the mask.
fn coded(q: &[i32], mask: &[bool], side: usize) -> usize {
    if q.iter().zip(mask).all(|(v, m)| !*m || *v == 0) {
        return 0;
    }
    4 + vd_terrain::fine::coder::encode_masked(q, mask, side, side).map_or(0, |b| b.len())
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<usize>().ok())
    };
    let every = opt("--every").unwrap_or(8).max(1);
    let limit = opt("--limit");
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = {
        let held = BTreeSet::from([RealmId::System(vd_bins::HOME_SYSTEM)]);
        let lineage = BTreeSet::from([vd_core::worldgen::GALAXY]);
        vd_bins::body_charter(UNIVERSE, &held, &lineage, vd_core::worldgen::HOME_PLANET)
            .expect("the body's charter")
    };
    let solve_words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let geom = LevelGeom::of(FineLevel::L1, &body, &lattice).expect("the 128 m level applies");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the body's store file");
    let artifact = vd_bins::artifact_store::read_artifact(&store, vd_terrain::artifact_world_tag(UNIVERSE), &lattice)
        .expect("the stored rows agree with their head")
        .expect("an artifact is stored");
    let input = input_word_of(FineLevel::L1, artifact.digest());
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest()).expect("the climate record");
    let sub = vd_terrain::substance::SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..vd_terrain::substance::SubstanceWords::of(&solve_words)
    };
    let laws = std::sync::Arc::new(
        vd_terrain::plants::field::FieldLaws::new(&body, &record, (&solve_words, &sub), artifact.sea_m)
            .expect("the canopy's laws"),
    );
    let outcrop = vd_terrain::structure::OutcropLaws::of(&body);
    let columns = vd_terrain::structure::LazyRecord::of(&artifact, &lattice).expect("the rock record");
    let finished = stored(&store, FineForm::Finished, input);
    let far = stored(&store, FineForm::Far, input);
    let all: Vec<(TileKey, FineForm)> = finished
        .iter()
        .map(|&k| (k, FineForm::Finished))
        .chain(far.iter().filter(|k| !finished.contains(k)).map(|&k| (k, FineForm::Far)))
        .collect();
    let mut tiles: Vec<(TileKey, FineForm)> = all.iter().copied().step_by(every).collect();
    if let Some(n) = limit {
        tiles.truncate(n);
    }
    println!(
        "{} stored 128 m tiles ({} finished, {} far copies); measuring every {every}th: {}",
        all.len(),
        finished.len(),
        all.len() - finished.len(),
        tiles.len()
    );
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let sea_m = artifact.sea_m;
    let side = (1usize << geom.ts) >> K0;
    let per = (1usize << geom.shift) >> K0;
    let rung = geom.level.rung() + K0 as u8;
    let to_16 = f64::from(1u32 << (2 * u32::from(geom.level.rung().saturating_sub(FineLevel::L2.rung()))));
    let cell_m = vd_terrain::gf::Gf::from_i64(i64::from(vd_seed::ladder::cell_m(rung)));
    let t0 = Instant::now();
    let mut results: Vec<TileBytes> = Vec::new();
    for batch in tiles.chunks(threads * 32) {
        let records: Vec<(TileKey, FineForm, Option<Vec<u8>>)> = batch
            .iter()
            .map(|&(key, form)| {
                let at = FineAt {
                    form,
                    input,
                    level: FineLevel::L1.id(),
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
                };
                (key, form, read_fine_record(&store, &at).ok().flatten())
            })
            .collect();
        let got: Vec<TileBytes> = std::thread::scope(|s| {
            let chunk = records.len().div_ceil(threads).max(1);
            let handles: Vec<_> = records
                .chunks(chunk)
                .map(|part| {
                    let (lattice, artifact, laws, outcrop, columns) = (&lattice, &artifact, &laws, &outcrop, &columns);
                    s.spawn(move || {
                        let mut field = vd_terrain::plants::field::LawField::new(
                            std::sync::Arc::clone(laws),
                            (lattice, artifact),
                            sub,
                            sea_m,
                        );
                        let ctx = vd_terrain::substance::Context {
                            lattice,
                            rows: artifact,
                            sea_m,
                            words: sub,
                        };
                        let mut slide: BTreeMap<u32, f64> = BTreeMap::new();
                        part.iter()
                            .filter_map(|(key, form, bytes)| {
                                let started = Instant::now();
                                let b = bytes.as_deref()?;
                                let (levels, index, fold) = match form {
                                    FineForm::Finished => {
                                        let (_, levels, fold) = decode_water_levels_runon(b, FineLevel::L1)?;
                                        (levels, K0 as usize, fold.get(K0 as usize).cloned().flatten())
                                    }
                                    _ => {
                                        let (_, lo, levels, fold) = decode_water_range_runon(b, FineLevel::L1)?;
                                        let index = (K0 as usize).checked_sub(lo as usize)?;
                                        (levels, index, fold.get(index).cloned().flatten())
                                    }
                                };
                                let heights = levels.heights.get(index)?;
                                let wet = levels.wet.get(index)?;
                                if heights.len() < side * side || wet.len() < side * side {
                                    return None;
                                }
                                let base = (key.tx << (geom.ts - K0), key.ty << (geom.ts - K0));
                                let full = f64::from(WET_FULL);
                                // Level 2's planes and weights.
                                let mut planes = vec![[0.0f64; PLANES]; side * side];
                                // (No tables: the law at every cell.)
                                let mut tables = vd_terrain::plants::field::LawTables::default();
                                let mut weight = vec![0.0f64; side * side];
                                let mut blocks: BTreeMap<(i64, i64), Option<vd_terrain::structure::outcrop::BlockContacts<'_>>> =
                                    BTreeMap::new();
                                for cy in 0..side {
                                    for cx in 0..side {
                                        let c = cy * side + cx;
                                        if heights[c] == MISSING {
                                            continue;
                                        }
                                        let dry = 1.0 - (f64::from(wet[c]) / full).clamp(0.0, 1.0);
                                        if dry <= 0.0 {
                                            continue;
                                        }
                                        weight[c] = 1.0;
                                        let (i, j) = (base.0 + cx as i32, base.1 + cy as i32);
                                        let z = f64::from(heights[c]) / 4.0;
                                        let shares: Vec<(f64, f64)> = match &fold {
                                            Some(classes) => {
                                                let counts = classes[c];
                                                let total: u32 = counts.iter().sum();
                                                if total == 0 {
                                                    vec![(1.0, 1.0)]
                                                } else {
                                                    counts
                                                        .iter()
                                                        .enumerate()
                                                        .map(|(b, n)| {
                                                            (
                                                                f64::from(*n) / f64::from(total),
                                                                vd_terrain::fine::runon::class_area(b) * to_16,
                                                            )
                                                        })
                                                        .collect()
                                                }
                                            }
                                            None => vec![(1.0, 1.0)],
                                        };
                                        let nodes: Vec<(f64, u32)> =
                                            vd_terrain::forest::nodes_around(lattice, key.face, rung, (i, j))
                                                .iter()
                                                .map(|&(n, w)| (w.to_f64(), n))
                                                .collect();
                                        let near = |inside: bool, at: usize| (inside && heights[at] != MISSING).then(|| f64::from(heights[at]) / 4.0);
                                        let four = [
                                            near(cx > 0, c.wrapping_sub(1)),
                                            near(cx + 1 < side, (c + 1).min(side * side - 1)),
                                            near(cy > 0, c.wrapping_sub(side)),
                                            near(cy + 1 < side, (c + side).min(side * side - 1)),
                                        ];
                                        let ground_m = i64::from(vd_seed::ladder::cell_m(rung));
                                        // (The classes count 128 m cells' areas under the level's ground.)
                                        let ground = vd_terrain::plants::sub_areas::CoarseGround {
                                            slope: vd_terrain::plants::sub_areas::slope(z, four, ground_m as f64),
                                            cell_m: ground_m,
                                            area_m: i64::from(vd_seed::ladder::cell_m(geom.level.rung())),
                                        };
                                        if let Some(p) = field.law_parts(&mut tables, (z, dry), (ground, &shares), &nodes) {
                                            let p_h = p.shrub_h / vd_terrain::plants::field::SHRUB_H_SCALE_M;
                                            planes[c][..CANOPY].copy_from_slice(&[
                                                p.trees,
                                                p.open,
                                                p.herbs,
                                                p.grass,
                                                p.shrubs,
                                                p_h,
                                                f64::from(u8::from(p.wet)),
                                            ]);
                                        }
                                        // The rock at the cell's own height (the rows' words from the ladder radius).
                                        let (ni, ta) = vd_terrain::artifact::node_and_fraction(lattice, rung, i);
                                        let (nj, tb) = vd_terrain::artifact::node_and_fraction(lattice, rung, j);
                                        let block = blocks.entry((ni, nj)).or_insert_with(|| {
                                            vd_terrain::structure::outcrop::BlockContacts::of(
                                                lattice, columns, key.face, ni, nj,
                                            )
                                        });
                                        let h = vd_recipe::Gi::new(
                                            ((i64::from(heights[c]) * vd_seed::ladder::STEPS_PER_M) >> 2)
                                                + i64::from(sea_m) * vd_seed::ladder::STEPS_PER_M,
                                        ) << vd_terrain::units::LENGTH_BITS;
                                        if let Some(contacts) = block.as_ref().and_then(|b| b.at(outcrop, ta, tb)) {
                                            use vd_terrain::structure::PointRock;
                                            match contacts.rock(h) {
                                                PointRock::Basement { basalt } => {
                                                    let m = vd_terrain::structure::outcrop::drawn_basement(basalt);
                                                    planes[c][ROCK + m.index()] = 1.0;
                                                }
                                                PointRock::Formation(layer) => {
                                                    let (coarse, fine, share) =
                                                        vd_terrain::structure::outcrop::drawn_rocks(&layer);
                                                    planes[c][ROCK + coarse.index()] += f64::from(share) / 255.0;
                                                    planes[c][ROCK + fine.index()] += f64::from(255 - share) / 255.0;
                                                }
                                            }
                                        }
                                    }
                                }
                                // The bare rock: each node's landslides' share placed over its cells by the soil potential.
                                let w = side + 2;
                                let (mut q, mut wq) = (vec![0i32; w * w], vec![0i32; w * w]);
                                for y in 0..w {
                                    for x in 0..w {
                                        let (sx, sy) = (x.saturating_sub(1).min(side - 1), y.saturating_sub(1).min(side - 1));
                                        let h = heights[sy * side + sx];
                                        q[y * w + x] = if h == MISSING { 0 } else { h };
                                        wq[y * w + x] = wet[sy * side + sx];
                                    }
                                }
                                let ground = vd_terrain::soil::ground_plane(&q, &wq, w, cell_m);
                                let nodes_side = side / per;
                                let mut node_bare_sum = 0.0f64;
                                for nb in 0..nodes_side {
                                    for na in 0..nodes_side {
                                        let node = lattice.index(
                                            key.face,
                                            (key.tx << (geom.ts - geom.shift)) + na as i32,
                                            (key.ty << (geom.ts - geom.shift)) + nb as i32,
                                        );
                                        let e_node = *slide.entry(node).or_insert_with(|| {
                                            match vd_terrain::substance::node(&ctx, node, None) {
                                                Some(vd_terrain::substance::Ground::Land(n)) => {
                                                    n.shares[..ROCK_MATERIALS].iter().map(|&x| f64::from(x)).sum::<f64>()
                                                        / f64::from(SHARE_ONE)
                                                }
                                                _ => 0.0,
                                            }
                                        });
                                        let cell_ix = |a: usize, b: usize| (nb * per + b) * side + na * per + a;
                                        let ground_at = |c: usize| {
                                            let (cx, cy) = (c % side, c / side);
                                            ground[(cy + 1) * w + cx + 1].as_ref().map(|g| {
                                                let hill = f64::from(vd_terrain::soil::RIVER_WHOLE - g.river)
                                                    / f64::from(vd_terrain::soil::RIVER_WHOLE);
                                                let p = g.soil.map_or(f32::NAN, |s| s.potential.to_f64() as f32);
                                                (p, hill)
                                            })
                                        };
                                        let mut cells = Vec::with_capacity(per * per);
                                        for b in 0..per {
                                            for a in 0..per {
                                                if let Some((p, hill)) = ground_at(cell_ix(a, b))
                                                    && !p.is_nan()
                                                {
                                                    cells.push((p, hill as f32));
                                                }
                                            }
                                        }
                                        let e = e_node;
                                        for b in 0..per {
                                            for a in 0..per {
                                                if weight[cell_ix(a, b)] > 0.0 {
                                                    node_bare_sum += e;
                                                }
                                            }
                                        }
                                        let t = threshold(cells, e.clamp(0.0, 1.0) * (per * per) as f64).max(f32::MIN_POSITIVE);
                                        for b in 0..per {
                                            for a in 0..per {
                                                let c = cell_ix(a, b);
                                                if weight[c] <= 0.0 {
                                                    continue;
                                                }
                                                if let Some((p, hill)) = ground_at(c)
                                                    && !p.is_nan()
                                                    && p < t
                                                {
                                                    planes[c][BARE] = hill.clamp(0.0, 1.0);
                                                }
                                            }
                                        }
                                    }
                                }
                                // The levels: 2 as computed, 3–5 the land-weighted means.
                                let codes = level_codes(b);
                                let mut out = TileBytes {
                                    land_cells: weight.iter().filter(|w| **w > 0.0).count(),
                                    ..TileBytes::default()
                                };
                                for (c, p) in planes.iter().enumerate() {
                                    if weight[c] > 0.0 {
                                        out.sums[0] += p[0];
                                        out.sums[1] += p[3];
                                        out.sums[2] += p[BARE];
                                        out.sums[4] += f64::from(u8::from(p[ROCK..PLANES].iter().sum::<f64>() > 0.5));
                                    }
                                }
                                out.sums[3] = node_bare_sum;
                                let (mut lp, mut lw, mut s) = (planes, weight, side);
                                for k in K0..=K_LAST {
                                    if k > K0 {
                                        let n = s / 2;
                                        let mut np = vec![[0.0f64; PLANES]; n * n];
                                        let mut nw = vec![0.0f64; n * n];
                                        for y in 0..n {
                                            for x in 0..n {
                                                let o = y * n + x;
                                                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                                                    let c = (2 * y + dy) * s + 2 * x + dx;
                                                    nw[o] += lw[c];
                                                    for (a, v) in np[o].iter_mut().zip(&lp[c]) {
                                                        *a += lw[c] * v;
                                                    }
                                                }
                                                if nw[o] > 0.0 {
                                                    for a in &mut np[o] {
                                                        *a /= nw[o];
                                                    }
                                                }
                                            }
                                        }
                                        (lp, lw, s) = (np, nw, n);
                                    }
                                    let mask: Vec<bool> = lw.iter().map(|w| *w > 0.0).collect();
                                    let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
                                    let plane = |p: usize| -> Vec<i32> {
                                        lp.iter().zip(&mask).map(|(c, m)| if *m { byte(c[p]) } else { 0 }).collect()
                                    };
                                    let each: Vec<usize> = (0..CANOPY).map(|p| coded(&plane(p), &mask, s)).collect();
                                    let canopy: usize = each.iter().sum();
                                    let bare = coded(&plane(BARE), &mask, s);
                                    let rock: usize = (ROCK..PLANES).map(|p| coded(&plane(p), &mask, s)).sum();
                                    // The rock as kinds: the strongest (one more than its index), the second, the strongest's share.
                                    let (mut k1, mut k2, mut split) = (vec![0i32; s * s], vec![0i32; s * s], vec![0i32; s * s]);
                                    for (c, cell) in lp.iter().enumerate() {
                                        if !mask[c] {
                                            continue;
                                        }
                                        let r = &cell[ROCK..PLANES];
                                        let mut order: Vec<usize> = (0..MATERIALS).collect();
                                        order.sort_by(|a, b| r[*b].total_cmp(&r[*a]));
                                        if r[order[0]] > 0.0 {
                                            k1[c] = order[0] as i32 + 1;
                                            let tot = r[order[0]] + r[order[1]];
                                            split[c] = byte(r[order[0]] / tot.max(1e-12));
                                            if r[order[1]] > 0.0 {
                                                k2[c] = order[1] as i32 + 1;
                                            }
                                        }
                                    }
                                    let kinds = coded(&k1, &mask, s) + coded(&k2, &mask, s) + coded(&split, &mask, s);
                                    let (copies, runon) = codes.get(&k).copied().unwrap_or((0, 0));
                                    let mut row = [0usize; 6 + CANOPY];
                                    row[..6].copy_from_slice(&[canopy, bare, rock, kinds, copies, runon]);
                                    row[6..].copy_from_slice(&each);
                                    out.levels.insert(k, row);
                                }
                                out.seconds = started.elapsed().as_secs_f64();
                                Some(out)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a worker")).collect()
        });
        results.extend(got);
        eprintln!("  {} tiles measured, {:.0} s", results.len(), t0.elapsed().as_secs_f64());
    }
    let n = results.len().max(1) as f64;
    let land: usize = results.iter().map(|r| r.land_cells).sum();
    let secs: f64 = results.iter().map(|r| r.seconds).sum();
    println!(
        "\n{} tiles measured ({:.1} % of their level-2 cells land), {:.2} s a tile on one thread ({:.1} s wall on {threads})",
        results.len(),
        100.0 * land as f64 / (n * (side * side) as f64),
        secs / n,
        t0.elapsed().as_secs_f64()
    );
    let mut sums = [0f64; 5];
    for r in &results {
        for (a, b) in sums.iter_mut().zip(&r.sums) {
            *a += b;
        }
    }
    let lc = land.max(1) as f64;
    println!(
        "level 2's land: trees {:.3}, grass {:.3}, bare placed {:.3} (the nodes' own {:.3}), rock answered {:.1} %",
        sums[0] / lc,
        sums[1] / lc,
        sums[2] / lc,
        sums[3] / lc,
        100.0 * sums[4] / lc
    );
    println!("\nPER TILE, MEAN KB (each level alone):");
    println!("  level   canopy   bare   rock-shares  rock-kinds |  copies(heights+water)  run-on  | words (canopy+bare+min rock) vs copies+run-on");
    let mut totals = [0f64; 6 + CANOPY];
    for k in K0..=K_LAST {
        let mut s = [0f64; 6 + CANOPY];
        for r in &results {
            if let Some(v) = r.levels.get(&k) {
                for (a, b) in s.iter_mut().zip(v) {
                    *a += *b as f64;
                }
            }
        }
        for (t, v) in totals.iter_mut().zip(&s) {
            *t += v;
        }
        let kb = |v: f64| v / n / 1e3;
        let words = s[0] + s[1] + s[2].min(s[3]);
        println!(
            "  {k} ({:>5} m) {:>7.2} {:>6.2} {:>12.2} {:>11.2} | {:>22.2} {:>7.2} | {:>7.2} KB = {:>5.1} % of {:.2} KB",
            128u32 << k,
            kb(s[0]),
            kb(s[1]),
            kb(s[2]),
            kb(s[3]),
            kb(s[4]),
            kb(s[5]),
            kb(words),
            100.0 * words / (s[4] + s[5]).max(1.0),
            kb(s[4] + s[5]),
        );
    }
    println!(
        "\nTHE CANOPY'S PLANES, ALL LEVELS 2–5, KB A TILE: trees {:.2}, open {:.2}, herbs {:.2}, grass {:.2}, shrubs {:.2}, shrubs' height {:.2}, wet {:.2}",
        totals[6] / n / 1e3,
        totals[7] / n / 1e3,
        totals[8] / n / 1e3,
        totals[9] / n / 1e3,
        totals[10] / n / 1e3,
        totals[11] / n / 1e3,
        totals[12] / n / 1e3
    );
    let words = totals[0] + totals[1] + totals[2].min(totals[3]);
    println!(
        "\nALL LEVELS 2–5, PER TILE: words {:.2} KB (canopy {:.2}, bare {:.2}, rock {:.2}) against the copies' {:.2} KB (run-on {:.2} of it)",
        words / n / 1e3,
        totals[0] / n / 1e3,
        totals[1] / n / 1e3,
        totals[2].min(totals[3]) / n / 1e3,
        (totals[4] + totals[5]) / n / 1e3,
        totals[5] / n / 1e3
    );
    println!(
        "THE WHOLE PLANET ({} tiles): words {:.0} MB, the copies today {:.0} MB",
        all.len(),
        words / n * all.len() as f64 / 1e6,
        (totals[4] + totals[5]) / n * all.len() as f64 / 1e6
    );
}
