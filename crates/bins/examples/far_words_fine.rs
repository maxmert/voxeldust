//! ★ THE FAR WORDS AT THE FINEST LEVELS AND THEIR SEAM (the far design §13, beside `far_words_size`): for finished 128 m tiles,
//! the same words the shard would compute (the canopy law's parts, the bare rock placed by the soil law, the rock by the outcrop
//! rule) at the 128 m level's own cells — the run-on routed over the tile's 3 × 3 window as the client's near reading routes it
//! (`runon::inner_areas`, halo 64) — folded to 256 m, 512 m … 4 km and coded per level; and at 512 m the same words computed from
//! the tile's far copy (level 2's run-on classes, as `far_words_size` computes them), so the two are compared cell by cell: the
//! difference is what a rung switch between a piece reading the 256 m words and one reading the 512 m words would show.
//!
//! `VD_REALM_STORE=<store> cargo run --release -p vd-bins --example far_words_fine [-- --tiles 120]`

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::stitch::MISSING;
use vd_terrain::fine::tile::{WET_FULL, decode_water_levels_runon, input_word_of};
use vd_terrain::substance::{MATERIALS, ROCK_MATERIALS, SHARE_ONE};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
const K_LAST: u32 = 5;
const CANOPY: usize = 7;
const PLANES: usize = CANOPY + 1 + MATERIALS;
const BARE: usize = CANOPY;
const ROCK: usize = CANOPY + 1;

/// Every tile stored under `input` in `form` at the 128 m level.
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

/// Each level's codes in a finished record, length prefixes included: `(heights and water, run-on classes)`.
fn level_codes(record: &[u8]) -> BTreeMap<u32, (usize, usize)> {
    use vd_terrain::fine::tile::{RUNON_FOLD_LO, RUNON_TILE_FORM};
    let mut out = BTreeMap::new();
    let Some(&form) = record.first() else {
        return out;
    };
    let (count, mut at) = (u32::from(record[1]), 3usize);
    let folds = form == RUNON_TILE_FORM;
    for k in 0..count {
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

fn coded(q: &[i32], mask: &[bool], side: usize) -> usize {
    if q.iter().zip(mask).all(|(v, m)| !*m || *v == 0) {
        return 0;
    }
    4 + vd_terrain::fine::coder::encode_masked(q, mask, side, side).map_or(0, |b| b.len())
}

/// What every worker reads.
struct Shared<'a> {
    lattice: &'a vd_terrain::macro_lattice::MacroLattice,
    artifact: &'a vd_terrain::artifact::Artifact,
    outcrop: &'a vd_terrain::structure::OutcropLaws,
    columns: &'a vd_terrain::structure::LazyRecord<'a>,
    geom: LevelGeom,
    sea_m: i16,
    sub: vd_terrain::substance::SubstanceWords,
}

/// ★ ONE TILE'S WORDS AT LEVEL `k`: each cell's planes and its land weight, from its heights (quarter metres over the sea), its wet
/// share, its run-on classes `(share, area in 16 m cells)` and the soil plane over a one-cell margin `(heights, wet)`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn words_at(
    sh: &Shared<'_>,
    field: &mut vd_terrain::plants::field::LawField<'_>,
    slide: &mut BTreeMap<u32, f64>,
    key: TileKey,
    k: u32,
    (heights, wet): (&[i32], &[i32]),
    classes: &dyn Fn(usize) -> Vec<(f64, f64)>,
    (margin_h, margin_w): (&[i32], &[i32]),
) -> (Vec<[f64; PLANES]>, Vec<f64>) {
    let geom = sh.geom;
    let side = (1usize << geom.ts) >> k;
    let per = (1usize << geom.shift) >> k;
    let rung = geom.level.rung() + k as u8;
    let cell_m = vd_terrain::gf::Gf::from_i64(i64::from(vd_seed::ladder::cell_m(rung)));
    let base = (key.tx << (geom.ts - k), key.ty << (geom.ts - k));
    let full = f64::from(WET_FULL);
    let mut planes = vec![[0.0f64; PLANES]; side * side];
    // (No tables: the law at every cell.)
    let mut tables = vd_terrain::plants::field::LawTables::default();
    let mut weight = vec![0.0f64; side * side];
    let mut blocks: BTreeMap<(i64, i64), Option<vd_terrain::structure::outcrop::BlockContacts<'_>>> = BTreeMap::new();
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
            let nodes: Vec<(f64, u32)> = vd_terrain::forest::nodes_around(sh.lattice, key.face, rung, (i, j))
                .iter()
                .map(|&(n, w)| (w.to_f64(), n))
                .collect();
            let near = |x: usize, y: usize| Some(f64::from(margin_h[y * (side + 2) + x]) / 4.0);
            let four = [near(cx, cy + 1), near(cx + 2, cy + 1), near(cx + 1, cy), near(cx + 1, cy + 2)];
            // (The classes count 128 m cells' areas under the level's ground.)
            let ground = vd_terrain::plants::sub_areas::CoarseGround {
                slope: vd_terrain::plants::sub_areas::slope(z, four, cell_m.to_f64()),
                cell_m: i64::from(vd_seed::ladder::cell_m(rung)),
                area_m: i64::from(vd_seed::ladder::cell_m(geom.level.rung())),
            };
            if let Some(p) = field.law_parts(&mut tables, (z, dry), (ground, &classes(c)), &nodes) {
                planes[c][..CANOPY].copy_from_slice(&[
                    p.trees,
                    p.open,
                    p.herbs,
                    p.grass,
                    p.shrubs,
                    p.shrub_h / vd_terrain::plants::field::SHRUB_H_SCALE_M,
                    f64::from(u8::from(p.wet)),
                ]);
            }
            let (ni, ta) = vd_terrain::artifact::node_and_fraction(sh.lattice, rung, i);
            let (nj, tb) = vd_terrain::artifact::node_and_fraction(sh.lattice, rung, j);
            let block = blocks.entry((ni, nj)).or_insert_with(|| {
                vd_terrain::structure::outcrop::BlockContacts::of(sh.lattice, sh.columns, key.face, ni, nj)
            });
            let h = vd_recipe::Gi::new(
                ((i64::from(heights[c]) * vd_seed::ladder::STEPS_PER_M) >> 2)
                    + i64::from(sh.sea_m) * vd_seed::ladder::STEPS_PER_M,
            ) << vd_terrain::units::LENGTH_BITS;
            if let Some(contacts) = block.as_ref().and_then(|b| b.at(sh.outcrop, ta, tb)) {
                use vd_terrain::structure::PointRock;
                match contacts.rock(h) {
                    PointRock::Basement { basalt } => {
                        let m = vd_terrain::structure::outcrop::drawn_basement(basalt);
                        planes[c][ROCK + m.index()] = 1.0;
                    }
                    PointRock::Formation(layer) => {
                        let (coarse, fine, share) = vd_terrain::structure::outcrop::drawn_rocks(&layer);
                        planes[c][ROCK + coarse.index()] += f64::from(share) / 255.0;
                        planes[c][ROCK + fine.index()] += f64::from(255 - share) / 255.0;
                    }
                }
            }
        }
    }
    // The bare rock: each node's landslides' share placed over its cells by the soil potential (lowest first).
    let w = side + 2;
    let ground = vd_terrain::soil::ground_plane(margin_h, margin_w, w, cell_m);
    let ctx = vd_terrain::substance::Context {
        lattice: sh.lattice,
        rows: sh.artifact,
        sea_m: sh.sea_m,
        words: sh.sub,
    };
    let nodes_side = side / per;
    for nb in 0..nodes_side {
        for na in 0..nodes_side {
            let node = sh.lattice.index(
                key.face,
                (key.tx << (geom.ts - geom.shift)) + na as i32,
                (key.ty << (geom.ts - geom.shift)) + nb as i32,
            );
            let e = *slide.entry(node).or_insert_with(|| match vd_terrain::substance::node(&ctx, node, None) {
                Some(vd_terrain::substance::Ground::Land(n)) => {
                    n.shares[..ROCK_MATERIALS].iter().map(|&x| f64::from(x)).sum::<f64>() / f64::from(SHARE_ONE)
                }
                _ => 0.0,
            });
            let cell_ix = |a: usize, b: usize| (nb * per + b) * side + na * per + a;
            let ground_at = |c: usize| {
                let (cx, cy) = (c % side, c / side);
                ground[(cy + 1) * w + cx + 1].as_ref().map(|g| {
                    let hill = f64::from(vd_terrain::soil::RIVER_WHOLE - g.river) / f64::from(vd_terrain::soil::RIVER_WHOLE);
                    (g.soil.map_or(f32::NAN, |s| s.potential.to_f64() as f32), hill)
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
            let t = threshold(cells, e.clamp(0.0, 1.0) * (per * per) as f64).max(f32::MIN_POSITIVE);
            for b in 0..per {
                for a in 0..per {
                    let c = cell_ix(a, b);
                    if weight[c] > 0.0
                        && let Some((p, hill)) = ground_at(c)
                        && !p.is_nan()
                        && p < t
                    {
                        planes[c][BARE] = hill.clamp(0.0, 1.0);
                    }
                }
            }
        }
    }
    (planes, weight)
}

/// The land-weighted means of 2 × 2 cells.
fn halve(planes: &[[f64; PLANES]], weight: &[f64], s: usize) -> (Vec<[f64; PLANES]>, Vec<f64>) {
    let n = s / 2;
    let mut np = vec![[0.0f64; PLANES]; n * n];
    let mut nw = vec![0.0f64; n * n];
    for y in 0..n {
        for x in 0..n {
            let o = y * n + x;
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let c = (2 * y + dy) * s + 2 * x + dx;
                nw[o] += weight[c];
                for (a, v) in np[o].iter_mut().zip(&planes[c]) {
                    *a += weight[c] * v;
                }
            }
            if nw[o] > 0.0 {
                for a in &mut np[o] {
                    *a /= nw[o];
                }
            }
        }
    }
    (np, nw)
}

/// One level's coded words: `(canopy, bare, rock as kinds)`.
fn code_level(planes: &[[f64; PLANES]], weight: &[f64], s: usize) -> [usize; 3] {
    let mask: Vec<bool> = weight.iter().map(|w| *w > 0.0).collect();
    let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
    let plane = |p: usize| -> Vec<i32> {
        planes.iter().zip(&mask).map(|(c, m)| if *m { byte(c[p]) } else { 0 }).collect()
    };
    let canopy: usize = (0..CANOPY).map(|p| coded(&plane(p), &mask, s)).sum();
    let bare = coded(&plane(BARE), &mask, s);
    let (mut k1, mut k2, mut split) = (vec![0i32; s * s], vec![0i32; s * s], vec![0i32; s * s]);
    for (c, cell) in planes.iter().enumerate() {
        if !mask[c] {
            continue;
        }
        let (a, b, f) = kinds(cell);
        (k1[c], k2[c], split[c]) = (a, b, byte(f));
    }
    [canopy, bare, coded(&k1, &mask, s) + coded(&k2, &mask, s) + coded(&split, &mask, s)]
}

/// A cell's rock as `(strongest + 1, second + 1, the strongest's share of the two)`; noughts for none.
fn kinds(cell: &[f64; PLANES]) -> (i32, i32, f64) {
    let r = &cell[ROCK..PLANES];
    let mut order: Vec<usize> = (0..MATERIALS).collect();
    order.sort_by(|a, b| r[*b].total_cmp(&r[*a]));
    if r[order[0]] <= 0.0 {
        return (0, 0, 0.0);
    }
    let tot = r[order[0]] + r[order[1]];
    (
        order[0] as i32 + 1,
        if r[order[1]] > 0.0 { order[1] as i32 + 1 } else { 0 },
        r[order[0]] / tot.max(1e-12),
    )
}

/// The margin planes for the soil law: the tile's level with one cell round it from `at` (a sampler over the face's cells at that
/// level, `None` where not held), the tile's own edge cell repeated where nothing is held.
fn margin(side: usize, own: (&[i32], &[i32]), at: &dyn Fn(i64, i64) -> Option<(i32, i32)>) -> (Vec<i32>, Vec<i32>) {
    let w = side + 2;
    let (mut q, mut wq) = (vec![0i32; w * w], vec![0i32; w * w]);
    for y in 0..w {
        for x in 0..w {
            let (dx, dy) = (x as i64 - 1, y as i64 - 1);
            let got = at(dx, dy).filter(|(h, _)| *h != MISSING).or_else(|| {
                let (sx, sy) = (dx.clamp(0, side as i64 - 1) as usize, dy.clamp(0, side as i64 - 1) as usize);
                Some((own.0[sy * side + sx], own.1[sy * side + sx]))
            });
            let (h, wt) = got.unwrap_or((0, 0));
            q[y * w + x] = if h == MISSING { 0 } else { h };
            wq[y * w + x] = wt;
        }
    }
    (q, wq)
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let want = args
        .iter()
        .position(|a| a == "--tiles")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(120);
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = {
        let held = BTreeSet::from([RealmId::System(vd_bins::HOME_SYSTEM)]);
        let lineage = BTreeSet::from([vd_core::worldgen::GALAXY]);
        vd_bins::body_charter(UNIVERSE, &held, &lineage, vd_core::worldgen::HOME_PLANET).expect("the body's charter")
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
    // Finished tiles whose eight neighbours are finished too (the run-on's halo whole), evenly through the list.
    let inner: Vec<TileKey> = finished
        .iter()
        .copied()
        .filter(|k| {
            (-1..=1).all(|dy| {
                (-1..=1).all(|dx| finished.contains(&TileKey { face: k.face, tx: k.tx + dx, ty: k.ty + dy }))
            })
        })
        .collect();
    let tiles: Vec<TileKey> = inner.iter().copied().step_by((inner.len() / want.max(1)).max(1)).take(want).collect();
    println!(
        "{} finished tiles, {} with all eight neighbours finished; measuring {}",
        finished.len(),
        inner.len(),
        tiles.len()
    );
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let sh = Shared {
        lattice: &lattice,
        artifact: &artifact,
        outcrop: &outcrop,
        columns: &columns,
        geom,
        sea_m: artifact.sea_m,
        sub,
    };
    let side0 = 1usize << geom.ts;
    let halo = vd_terrain::fine::runon::HALO;
    let to_16 = f64::from(1u32 << (2 * u32::from(geom.level.rung().saturating_sub(FineLevel::L2.rung()))));
    let t0 = Instant::now();
    // Per tile: per level `[canopy, bare, rock kinds, copies, run-on]`, and the 512 m comparison `(cells, |Δ| sums, kinds agree)`.
    type Out = (BTreeMap<u32, [usize; 5]>, [f64; 6], Vec<[f64; 3]>);
    let mut results: Vec<Out> = Vec::new();
    for batch in tiles.chunks(threads * 2) {
        let recs: Vec<(TileKey, Vec<Option<Vec<u8>>>)> = batch
            .iter()
            .map(|&key| {
                let nine = (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                    .map(|(dx, dy)| {
                        let at = FineAt {
                            form: FineForm::Finished,
                            input,
                            level: FineLevel::L1.id(),
                            face: key.face.index(),
                            tx: (key.tx + dx) as u32,
                            ty: (key.ty + dy) as u32,
                        };
                        read_fine_record(&store, &at).ok().flatten()
                    })
                    .collect();
                (key, nine)
            })
            .collect();
        let got: Vec<Out> = std::thread::scope(|s| {
            let chunk = recs.len().div_ceil(threads).max(1);
            let handles: Vec<_> = recs
                .chunks(chunk)
                .map(|part| {
                    let (sh, laws) = (&sh, &laws);
                    s.spawn(move || {
                        let mut field = vd_terrain::plants::field::LawField::new(
                            std::sync::Arc::clone(laws),
                            (sh.lattice, sh.artifact),
                            sh.sub,
                            sh.sea_m,
                        );
                        let mut slide = BTreeMap::new();
                        part.iter()
                            .filter_map(|(key, nine)| {
                                let decoded: Vec<Option<_>> = nine
                                    .iter()
                                    .map(|b| b.as_deref().and_then(|b| decode_water_levels_runon(b, FineLevel::L1)))
                                    .collect();
                                let (_, centre, fold) = decoded[4].as_ref()?;
                                let h0 = centre.heights.first()?;
                                let w0 = centre.wet.first()?;
                                // The level-0 sampler over the 3 × 3 tiles (cells relative to the centre tile's corner).
                                let at0 = |x: i64, y: i64| -> Option<(i32, i32)> {
                                    let (tx, ty) = (x.div_euclid(side0 as i64), y.div_euclid(side0 as i64));
                                    let t = decoded.get(((ty + 1) * 3 + tx + 1) as usize)?.as_ref()?;
                                    let (cx, cy) = (x.rem_euclid(side0 as i64) as usize, y.rem_euclid(side0 as i64) as usize);
                                    Some((*t.1.heights.first()?.get(cy * side0 + cx)?, *t.1.wet.first()?.get(cy * side0 + cx)?))
                                };
                                // The run-on over the window, as the client's near reading routes it.
                                let wn = side0 + 2 * halo;
                                let mut win = Vec::with_capacity(wn * wn);
                                for y in 0..wn {
                                    for x in 0..wn {
                                        let z = at0(x as i64 - halo as i64, y as i64 - halo as i64)
                                            .filter(|(h, _)| *h != MISSING)
                                            .map_or(f64::NAN, |(h, _)| f64::from(h) / 4.0);
                                        win.push(z);
                                    }
                                }
                                let area = vd_terrain::fine::runon::inner_areas(&win, side0, halo)?;
                                let (mh, mw) = margin(side0, (h0, w0), &|dx, dy| at0(dx, dy));
                                let fine_classes = |c: usize| vec![(1.0, (area[c] * to_16).max(1.0))];
                                let (mut lp, mut lw) =
                                    words_at(sh, &mut field, &mut slide, *key, 0, (h0, w0), &fine_classes, (&mh, &mw));
                                let codes = level_codes(nine[4].as_deref()?);
                                let mut levels = BTreeMap::new();
                                let mut s = side0;
                                let mut folded2 = None;
                                for k in 0..=K_LAST {
                                    if k > 0 {
                                        (lp, lw) = halve(&lp, &lw, s);
                                        s /= 2;
                                    }
                                    let [c, b, r] = code_level(&lp, &lw, s);
                                    let (copies, runon) = codes.get(&k).copied().unwrap_or((0, 0));
                                    levels.insert(k, [c, b, r, copies, runon]);
                                    if k == 2 {
                                        folded2 = Some((lp.clone(), lw.clone()));
                                    }
                                }
                                // The same tile's 512 m words from its level-2 copy and run-on classes.
                                let (h2, w2) = (centre.heights.get(2)?, centre.wet.get(2)?);
                                let side2 = side0 >> 2;
                                let classes2 = fold.get(2).cloned().flatten();
                                let copy_classes = |c: usize| -> Vec<(f64, f64)> {
                                    match &classes2 {
                                        Some(cl) => {
                                            let counts = cl[c];
                                            let total: u32 = counts.iter().sum();
                                            if total == 0 {
                                                return vec![(1.0, 1.0)];
                                            }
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
                                        None => vec![(1.0, 1.0)],
                                    }
                                };
                                let at2 = |x: i64, y: i64| -> Option<(i32, i32)> {
                                    let (tx, ty) = (x.div_euclid(side2 as i64), y.div_euclid(side2 as i64));
                                    let t = decoded.get(((ty + 1) * 3 + tx + 1) as usize)?.as_ref()?;
                                    let (cx, cy) = (x.rem_euclid(side2 as i64) as usize, y.rem_euclid(side2 as i64) as usize);
                                    Some((*t.1.heights.get(2)?.get(cy * side2 + cx)?, *t.1.wet.get(2)?.get(cy * side2 + cx)?))
                                };
                                let (mh2, mw2) = margin(side2, (h2, w2), &|dx, dy| at2(dx, dy));
                                let (cp, cw) =
                                    words_at(sh, &mut field, &mut slide, *key, 2, (h2, w2), &copy_classes, (&mh2, &mw2));
                                let (fp, fw) = folded2?;
                                let mut cmp = [0f64; 6];
                                let mut diffs = Vec::new();
                                for c in 0..side2 * side2 {
                                    if fw[c] <= 0.0 || cw[c] <= 0.0 {
                                        continue;
                                    }
                                    let crowns = |p: &[f64; PLANES]| (p[0] + p[4]).min(1.0);
                                    let d = [
                                        255.0 * (crowns(&fp[c]) - crowns(&cp[c])).abs(),
                                        255.0 * (fp[c][3] - cp[c][3]).abs(),
                                        255.0 * (fp[c][BARE] - cp[c][BARE]).abs(),
                                    ];
                                    cmp[0] += 1.0;
                                    cmp[1] += d[0];
                                    cmp[2] += d[1];
                                    cmp[3] += d[2];
                                    cmp[4] += f64::from(u8::from(kinds(&fp[c]).0 == kinds(&cp[c]).0));
                                    cmp[5] += 255.0 * (fp[c][0] - cp[c][0]);
                                    diffs.push(d);
                                }
                                Some((levels, cmp, diffs))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("a worker")).collect()
        });
        results.extend(got);
        eprintln!("  {} tiles, {:.0} s", results.len(), t0.elapsed().as_secs_f64());
    }
    let n = results.len().max(1) as f64;
    println!("\n{} tiles in {:.0} s", results.len(), t0.elapsed().as_secs_f64());
    println!("PER TILE, MEAN KB (each level alone; the words from the 128 m level's own cells, folded):");
    println!("  level   canopy   bare  rock-kinds | words | copies(heights+water) run-on");
    for k in 0..=K_LAST {
        let mut s = [0f64; 5];
        for r in &results {
            if let Some(v) = r.0.get(&k) {
                for (a, b) in s.iter_mut().zip(v) {
                    *a += *b as f64;
                }
            }
        }
        let kb = |v: f64| v / n / 1e3;
        println!(
            "  {k} ({:>5} m) {:>7.2} {:>6.2} {:>10.2} | {:>6.2} | {:>8.2} {:>8.2}",
            128u32 << k,
            kb(s[0]),
            kb(s[1]),
            kb(s[2]),
            kb(s[0] + s[1] + s[2]),
            kb(s[3]),
            kb(s[4])
        );
    }
    let mut cmp = [0f64; 6];
    let mut all: Vec<[f64; 3]> = Vec::new();
    for r in &results {
        for (a, b) in cmp.iter_mut().zip(&r.1) {
            *a += b;
        }
        all.extend_from_slice(&r.2);
    }
    let pct = |i: usize, q: f64| {
        let mut v: Vec<f64> = all.iter().map(|d| d[i]).collect();
        v.sort_by(f64::total_cmp);
        v.get(((v.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(0.0)
    };
    let c = cmp[0].max(1.0);
    let over = |i: usize, t: f64| 100.0 * all.iter().filter(|d| d[i] > t).count() as f64 / all.len().max(1) as f64;
    println!(
        "  cells differing by more than 8 / 32 of 255: crowns {:.2} / {:.2} %, grass {:.2} / {:.2} %, bare {:.2} / {:.2} %",
        over(0, 8.0),
        over(0, 32.0),
        over(1, 8.0),
        over(1, 32.0),
        over(2, 8.0),
        over(2, 32.0)
    );
    let mut bare_mean = [0f64; 2];
    for r in &results {
        bare_mean[0] += r.1[3];
    }
    bare_mean[1] = all.len() as f64;
    let _ = bare_mean;
    println!(
        "\nAT 512 m, THE 128 m WORDS FOLDED AGAINST THE WORDS FROM THE FAR COPY ({} land cells; in 255ths): crowns mean {:.1} p95 {:.1} (the fold's trees {:+.1} on average); grass mean {:.1} p95 {:.1}; bare mean {:.1} p95 {:.1}; the strongest rock the same in {:.1} %",
        cmp[0],
        cmp[1] / c,
        pct(0, 0.95),
        cmp[5] / c,
        cmp[2] / c,
        pct(1, 0.95),
        cmp[3] / c,
        pct(2, 0.95),
        100.0 * cmp[4] / c
    );
}
