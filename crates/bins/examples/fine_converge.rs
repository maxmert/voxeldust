//! ★ WHY THE 16 m SOLVE DOES NOT SETTLE (ruling B229, the owner: "Cure both 16 m defects, then re-measure"). A bench only:
//! nothing is written to the store. The finished 128 m tiles the home planet's shard stored are read back with the cluster
//! DOWN, and the 16 m tiles of a stand's 3 × 3 are solved on the bench by the generator's own 16 m solve under a FORM:
//!
//! - `b97`: no beds (B97's form: the joint law's steady state under `tan 35°`, every point its node's province);
//! - `b206`: the beds' own erodibility and the hard beds' hold (B202, B206), no rock law;
//! - `game`: the game's (B211–B212: the rock law's failure cycle and its envelope too) — checked byte for byte against the
//!   stored raw record.
//!
//! Each tile's passes (the bound is `fine::l1::FINE_ROUND_BOUND`) and seconds; with `--trace`, the game's form solved
//! through `fine::l2::solve_l2_traced` with each pass's movement (the settle reading, the largest and RMS height change, the
//! receivers that changed, the points whose bed changed, the points at their hold) and the bench switches it takes.
//!
//! A FORM `trace-b97`, `trace-b206` or `trace-game` traces that form; `--rebuild N` builds the drainage every N passes
//! (the game's: every pass), `--bound N` lets the passes run to N, `--tiles N` solves only the stand's tile and the N − 1
//! nearest.
//!
//! `VD_REALM_STORE=<the home planet's store, the cluster down> cargo run --release -p vd-bins --example fine_converge --
//! NODE FORM… [--rebuild N] [--bound N] [--tiles N] [--block R] [--contact] [--full-where-kept] [--refine-coarse]
//! [--buffer-shift S]`
//!
//! `--block R` solves the stand's `(2R + 1)²` tiles (nine at a time), finishes every tile whose eight neighbours were solved
//! (the corner rule) and reads the step across each border between finished tiles in 32-cell strips each side (B233).

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::l1::{FINE_ROUND_BOUND, OutletRule, TileKey};
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::refine::{BedLaw, PassTrace, SteadyBench};
use vd_terrain::fine::tile::{decode_raw_water, decode_water_levels, input_word_of};
use vd_terrain::macro_lattice::MacroLattice;

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stand: u32 = args.first().expect("NODE FORM…").parse().expect("a node");
    let forms: Vec<String> = args.iter().skip(1).cloned().collect();
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let (face, ni, nj) = lattice.split(stand);
    let edge = lattice.edge as i32;
    let on = |i: i32, j: i32, n: i32| (0..n).contains(&i) && (0..n).contains(&j);
    let block: i32 = args
        .iter()
        .position(|a| a == "--block")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a radius"));
    let keys: Vec<TileKey> = (-block..=block)
        .flat_map(|dy| (-block..=block).map(move |dx| (ni + dx, nj + dy)))
        .filter(|&(i, j)| on(i, j, edge))
        .map(|(i, j)| TileKey { face, tx: i, ty: j })
        .collect();
    let mut l1_keys: BTreeSet<TileKey> = BTreeSet::new();
    for dy in -5 - block..=5 + block {
        for dx in -5 - block..=5 + block {
            let (ti, tj) = ((ni + dx) >> 3, (nj + dy) >> 3);
            if on(ti, tj, edge >> 3) {
                l1_keys.insert(TileKey {
                    face,
                    tx: ti,
                    ty: tj,
                });
            }
        }
    }
    let l1_list: Vec<TileKey> = l1_keys.into_iter().collect();
    let l1 = load(&store, FineLevel::L1, &body, &lattice, &artifact, &l1_list);
    let geom = LevelGeom::of(FineLevel::L2, &body, &lattice).expect("the 16 m level");
    let raw_input = input_word_of(FineLevel::L2, artifact.digest());
    println!(
        "THE 16 m SOLVE'S SETTLE at stand {stand} ({face:?} {ni},{nj}): {} of {} 128 m tiles stored; the bound \
         {FINE_ROUND_BOUND} passes",
        l1.len(),
        l1_list.len()
    );
    let rebuild: usize = args
        .iter()
        .position(|a| a == "--rebuild")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a count"));
    let bound: usize = args
        .iter()
        .position(|a| a == "--bound")
        .and_then(|i| args.get(i + 1))
        .map_or(0, |v| v.parse().expect("a count"));
    let only: Option<usize> = args
        .iter()
        .position(|a| a == "--tiles")
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().expect("a count"));
    let keys: Vec<TileKey> = match only {
        // The stand's tile and the next ones in the square's order.
        Some(n) => {
            let mut k = keys.clone();
            k.sort_by_key(|t| ((t.tx - ni).abs() + (t.ty - nj).abs(), t.ty, t.tx));
            k.into_iter().take(n).collect()
        }
        None => keys,
    };
    for form in forms
        .iter()
        .filter(|f| !f.starts_with("--") && f.parse::<usize>().is_err())
    {
        let law = |by_kind: bool| {
            let mut b = BedLaw::new(&body, artifact.sea_m);
            b.rock_by_kind = by_kind;
            b
        };
        let (name, traced) = match form.strip_prefix("trace-") {
            Some(n) => (n, true),
            None => (form.as_str(), false),
        };
        let beds = match name {
            "b97" => None,
            "b206" => Some(law(false)),
            "game" => Some(law(true)),
            other => panic!("no form {other}"),
        };
        if traced {
            trace(
                &body,
                &lattice,
                &artifact,
                &l1,
                &keys,
                beds.as_ref(),
                &SteadyBench {
                    rebuild_every: rebuild,
                    bound,
                    contact: args.iter().any(|a| a == "--contact"),
                    full_where_kept: args.iter().any(|a| a == "--full-where-kept"),
                    refine_coarse: args.iter().any(|a| a == "--refine-coarse"),
                    coarse_recv: None,
                    buffer_shift: args
                        .iter()
                        .position(|a| a == "--buffer-shift")
                        .and_then(|i| args.get(i + 1))
                        .map_or(0, |v| v.parse().expect("a shift")),
                    trace: Vec::new(),
                    ..SteadyBench::default()
                },
                Some(geom),
                (ni, nj),
                form,
            );
            continue;
        }
        println!("\nFORM {form}:");
        let solved: Vec<(TileKey, Option<vd_terrain::fine::l2::L2Tile>, f64)> =
            std::thread::scope(|sc| {
                let handles: Vec<_> = keys
                    .iter()
                    .map(|&k| {
                        let (body, lattice, artifact, book, beds) =
                            (&body, &lattice, &artifact, &l1, beds.as_ref());
                        sc.spawn(move || {
                            let t0 = std::time::Instant::now();
                            let t = vd_terrain::fine::l2::solve_l2_beds(
                                body,
                                lattice,
                                artifact,
                                book,
                                k,
                                OutletRule::Deltas,
                                beds,
                            );
                            (k, t, t0.elapsed().as_secs_f64())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a solve"))
                    .collect()
            });
        for (k, t, secs) in solved {
            let Some(t) = t else {
                println!("  ({:+},{:+}): no solve", k.tx - ni, k.ty - nj);
                continue;
            };
            let at = FineAt {
                form: FineForm::Raw,
                input: raw_input,
                level: FineLevel::L2.id(),
                face: face.index(),
                tx: k.tx as u32,
                ty: k.ty as u32,
            };
            let same = read_fine_record(&store, &at)
                .ok()
                .flatten()
                .and_then(|b| decode_raw_water(&b, k, geom))
                .map(|r| {
                    r[0].v
                        .iter()
                        .zip(&t.quarters)
                        .filter(|(a, b)| a != b)
                        .count()
                });
            println!(
                "  ({:+},{:+}) {}: passes {:>3}{}  {:>3.0} s  against the stored raw: {}",
                k.tx - ni,
                k.ty - nj,
                lattice.index(face, k.tx, k.ty),
                t.passes,
                if t.passes >= FINE_ROUND_BOUND {
                    " (the bound)"
                } else {
                    ""
                },
                secs,
                match same {
                    Some(0) => "byte for byte".to_owned(),
                    Some(d) => format!("{d} of {} heights differ", t.quarters.len()),
                    None => "not stored".to_owned(),
                }
            );
        }
    }
}

/// ★ THE TRACE: each tile solved through `solve_l2_traced` with the drainage built every `rebuild` passes; per tile its
/// passes, the settle reading every tenth pass, and the last fifty passes' means of each reading.
#[allow(clippy::too_many_arguments)]
fn trace(
    body: &vd_terrain::BodyDefinition,
    lattice: &MacroLattice,
    artifact: &vd_terrain::artifact::Artifact,
    l1: &FineBook,
    keys: &[TileKey],
    beds: Option<&BedLaw>,
    template: &SteadyBench,
    geom: Option<LevelGeom>,
    (ni, nj): (i32, i32),
    form: &str,
) {
    println!(
        "\nTRACE {form}: the drainage built every {} pass(es), the bound {}, the contact rule {}, the full step where \
         the drainage holds {}, the finer drainage refining the coarser {}, the buffer shift {}:",
        template.rebuild_every,
        if template.bound == 0 {
            FINE_ROUND_BOUND
        } else {
            template.bound
        },
        template.contact,
        template.full_where_kept,
        template.refine_coarse,
        template.buffer_shift
    );
    let solved: Vec<(
        TileKey,
        Option<vd_terrain::fine::l2::L2Tile>,
        SteadyBench,
        f64,
    )> = keys
        .chunks(9)
        .flat_map(|chunk| {
            std::thread::scope(|sc| {
                let handles: Vec<_> = chunk
                    .iter()
                    .map(|&k| {
                        sc.spawn(move || {
                            let mut b = template.clone();
                            let t0 = std::time::Instant::now();
                            let t = vd_terrain::fine::l2::solve_l2_traced(
                                body,
                                lattice,
                                artifact,
                                l1,
                                k,
                                OutletRule::Deltas,
                                beds,
                                Some(&mut b),
                            );
                            (k, t, b, t0.elapsed().as_secs_f64())
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a solve"))
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    // ★ THE STEP ACROSS EACH BORDER (ruling B233): every tile whose eight neighbours were solved, finished by the corner
    // rule; across each border between two finished tiles the 32-cell strip each side: the mean slope, the share past S_c
    // and the soil law's bare share — against the same step across a tile's own middle line (no border there).
    if let Some(geom) = geom {
        let fields: BTreeMap<(i32, i32), vd_terrain::fine::stitch::Field> = solved
            .iter()
            .filter_map(|(k, t, _, _)| {
                t.as_ref().map(|t| {
                    (
                        (k.tx, k.ty),
                        vd_terrain::fine::tile::raw_field(*k, geom, t.side, t.quarters.clone()),
                    )
                })
            })
            .collect();
        let mut finished: BTreeMap<(i32, i32), Vec<i32>> = BTreeMap::new();
        for k in keys {
            let bk = vd_terrain::fine::finish::block_keys(*k, geom);
            let block: [Option<(TileKey, &vd_terrain::fine::stitch::Field)>; 9] =
                std::array::from_fn(|i| {
                    bk[i].and_then(|kk| fields.get(&(kk.tx, kk.ty)).map(|f| (kk, f)))
                });
            if block.iter().all(Option::is_some)
                && let Some(levels) = vd_terrain::fine::tile::finish(block, geom)
            {
                finished.insert((k.tx, k.ty), levels[0].clone());
            }
        }
        let side = 512usize;
        let cell_m = vd_terrain::gf::Gf::from_i64(16);
        let planes: BTreeMap<(i32, i32), Vec<Option<vd_terrain::soil::SoilCell>>> = finished
            .iter()
            .map(|(&k, z)| (k, vd_terrain::soil::soil_plane(z, side, cell_m)))
            .collect();
        // A strip's (mean slope, past S_c %, bare %) over the cells `inside`.
        let strip = |p: &[Option<vd_terrain::soil::SoilCell>],
                     inside: &dyn Fn(usize, usize) -> bool| {
            let (mut s, mut sc, mut bare, mut n) = (0.0f64, 0usize, 0usize, 0usize);
            for y in 0..side {
                for x in 0..side {
                    if let Some(c) = p[y * side + x].filter(|_| inside(x, y)) {
                        let sl = c.slope.to_f64();
                        s += sl;
                        sc += usize::from(sl >= 1.25);
                        bare += usize::from(c.is_bare());
                        n += 1;
                    }
                }
            }
            let nn = n.max(1) as f64;
            [s / nn, 100.0 * sc as f64 / nn, 100.0 * bare as f64 / nn]
        };
        let (mut border, mut middle): (Vec<[f64; 3]>, Vec<[f64; 3]>) = (Vec::new(), Vec::new());
        println!(
            "  THE STEP ACROSS EACH BORDER of the finished tiles (32-cell strips: mean slope, past S_c %, bare %):"
        );
        for (&(tx, ty), p) in &planes {
            for (ox, oy) in [(1, 0), (0, 1)] {
                let Some(q) = planes.get(&(tx + ox, ty + oy)) else {
                    continue;
                };
                let (a, b) = if ox == 1 {
                    (
                        strip(p, &|x, _| x >= side - 33),
                        strip(q, &|x, _| (1..33).contains(&x)),
                    )
                } else {
                    (
                        strip(p, &|_, y| y >= side - 33),
                        strip(q, &|_, y| (1..33).contains(&y)),
                    )
                };
                let step = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                border.push(step);
                println!(
                    "    ({:+},{:+})|({:+},{:+}): slope {:.3} → {:.3}, past S_c {:.1} → {:.1} %, bare {:.1} → {:.1} %",
                    tx - ni,
                    ty - nj,
                    tx + ox - ni,
                    ty + oy - nj,
                    a[0],
                    b[0],
                    a[1],
                    b[1],
                    a[2],
                    b[2]
                );
            }
            // The control: the same two strips about the tile's own middle lines.
            let h = side / 2;
            let (a, b) = (
                strip(p, &|x, _| (h - 32..h).contains(&x)),
                strip(p, &|x, _| (h..h + 32).contains(&x)),
            );
            middle.push([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
            let (a, b) = (
                strip(p, &|_, y| (h - 32..h).contains(&y)),
                strip(p, &|_, y| (h..h + 32).contains(&y)),
            );
            middle.push([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
        }
        let mean_abs = |v: &[[f64; 3]], i: usize| {
            v.iter().map(|s| s[i].abs()).sum::<f64>() / v.len().max(1) as f64
        };
        let max_abs = |v: &[[f64; 3]], i: usize| v.iter().map(|s| s[i].abs()).fold(0.0, f64::max);
        println!(
            "  THE BORDERS' STEPS (|mean| / largest) over {} borders: slope {:.3}/{:.3}, past S_c {:.2}/{:.2} points, bare \
             {:.2}/{:.2} points — THE TILES' MIDDLE LINES (no border) over {}: slope {:.3}/{:.3}, past S_c {:.2}/{:.2}, bare \
             {:.2}/{:.2}",
            border.len(),
            mean_abs(&border, 0),
            max_abs(&border, 0),
            mean_abs(&border, 1),
            max_abs(&border, 1),
            mean_abs(&border, 2),
            max_abs(&border, 2),
            middle.len(),
            mean_abs(&middle, 0),
            max_abs(&middle, 0),
            mean_abs(&middle, 1),
            max_abs(&middle, 1),
            mean_abs(&middle, 2),
            max_abs(&middle, 2)
        );
    }
    // ★ THE OVERLAP: each pair of side neighbours' rasters over the cells both cover (each reaches 64 cells past its node).
    let rasters: Vec<(TileKey, &[i32], usize)> = solved
        .iter()
        .filter_map(|(k, t, _, _)| t.as_ref().map(|t| (*k, t.quarters.as_slice(), t.side)))
        .collect();
    let mut overlaps: Vec<String> = Vec::new();
    let mut all_sq = (0.0f64, 0usize);
    let mut cut_sq = (0.0f64, 0usize);
    let mut cut_big = 0usize;
    for (ia, &(ka, qa, sa)) in rasters.iter().enumerate() {
        for &(kb, qb, sb) in rasters.iter().skip(ia + 1) {
            if (ka.tx - kb.tx).abs() + (ka.ty - kb.ty).abs() != 1 {
                continue;
            }
            let half = (sa as i32 - 512) / 2;
            let (ax, ay) = (ka.tx * 512 - half, ka.ty * 512 - half);
            let (bx, by) = (kb.tx * 512 - half, kb.ty * 512 - half);
            let (x0, x1) = (ax.max(bx), (ax + sa as i32).min(bx + sb as i32));
            let (y0, y1) = (ay.max(by), (ay + sa as i32).min(by + sb as i32));
            let (mut sq, mut n) = (0.0f64, 0usize);
            for y in y0..y1 {
                for x in x0..x1 {
                    let a = qa[((y - ay) as usize) * sa + (x - ax) as usize];
                    let b = qb[((y - by) as usize) * sb + (x - bx) as usize];
                    if a != i32::MIN && b != i32::MIN {
                        let d = f64::from(a - b) / 4.0;
                        sq += d * d;
                        n += 1;
                    }
                }
            }
            all_sq.0 += sq;
            all_sq.1 += n;
            // ★ WHAT THE STITCH HIDES: the least-difference cut along the border (the stitch's own, ±56 cells) and the two
            // heights' difference ON it, over the edge's own rows — what the 8-cell blend spreads across the seam.
            let field =
                |q: &[i32], x0: i32, y0: i32, side: usize| vd_terrain::fine::stitch::Field {
                    gx0: i64::from(x0),
                    gy0: i64::from(y0),
                    w: side,
                    h: side,
                    v: q.to_vec(),
                };
            let (fa, fb) = (field(qa, ax, ay, sa), field(qb, bx, by, sb));
            let across = ka.ty == kb.ty;
            let (west, east, ge, along0) = if across {
                let (w, e) = if ka.tx < kb.tx {
                    (&fa, &fb)
                } else {
                    (&fb, &fa)
                };
                (
                    w.clone(),
                    e.clone(),
                    i64::from(ka.tx.max(kb.tx)) * 512,
                    i64::from(ka.ty) * 512,
                )
            } else {
                let (nn, ss) = if ka.ty < kb.ty {
                    (&fa, &fb)
                } else {
                    (&fb, &fa)
                };
                (
                    nn.swapped(),
                    ss.swapped(),
                    i64::from(ka.ty.max(kb.ty)) * 512,
                    i64::from(ka.tx) * 512,
                )
            };
            let (gy0, path) = vd_terrain::fine::stitch::cut(&west, &east, ge, 56);
            let (mut csq, mut cn, mut big) = (0.0f64, 0usize, 0usize);
            for (r, &x) in path.iter().enumerate() {
                let y = gy0 + r as i64;
                if y < along0 || y >= along0 + 512 {
                    continue;
                }
                let (a, b) = (west.at(x, y), east.at(x, y));
                if a != i32::MIN && b != i32::MIN {
                    let d = f64::from(a - b) / 4.0;
                    csq += d * d;
                    cn += 1;
                    big += usize::from(d.abs() > 4.0);
                }
            }
            cut_sq.0 += csq;
            cut_sq.1 += cn;
            cut_big += big;
            overlaps.push(format!(
                "({:+},{:+})|({:+},{:+}) {:.1} (on the cut {:.1})",
                ka.tx - ni,
                ka.ty - nj,
                kb.tx - ni,
                kb.ty - nj,
                (sq / n.max(1) as f64).sqrt(),
                (csq / cn.max(1) as f64).sqrt()
            ));
        }
    }
    // ★ THE SEAM IN THE FINISHED TILE: the stand's tile finished from the nine raw solves by the corner rule, its
    // curvature spikes (the 99th percentile of the second difference along the rows and the columns) and its share past
    // S_c within 64 cells of its edges (where the cuts run) against its middle.
    if rasters.len() == 9
        && let Some(geom) = geom
    {
        let fields: Vec<(TileKey, vd_terrain::fine::stitch::Field)> = rasters
            .iter()
            .map(|&(k, q, side)| {
                (
                    k,
                    vd_terrain::fine::tile::raw_field(k, geom, side, q.to_vec()),
                )
            })
            .collect();
        let centre = TileKey {
            face: fields[0].0.face,
            tx: ni,
            ty: nj,
        };
        let keys = vd_terrain::fine::finish::block_keys(centre, geom);
        let block: [Option<(TileKey, &vd_terrain::fine::stitch::Field)>; 9] =
            std::array::from_fn(|i| {
                keys[i].and_then(|kk| fields.iter().find(|(k, _)| *k == kk).map(|(k, f)| (*k, f)))
            });
        if let Some(levels) = vd_terrain::fine::tile::finish(block, geom) {
            let z = &levels[0];
            let side = 512usize;
            let at = |x: usize, y: usize| f64::from(z[y * side + x]) / 4.0;
            let (mut band, mut middle): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
            let (mut sc_band, mut n_band, mut sc_mid, mut n_mid) = (0usize, 0usize, 0usize, 0usize);
            for y in 1..side - 1 {
                for x in 1..side - 1 {
                    let edge = x.min(y).min(side - 1 - x).min(side - 1 - y);
                    let c = ((at(x + 1, y) - 2.0 * at(x, y) + at(x - 1, y)).abs()
                        + (at(x, y + 1) - 2.0 * at(x, y) + at(x, y - 1)).abs())
                        / 256.0;
                    let (gx, gy) = (at(x + 1, y) - at(x - 1, y), at(x, y + 1) - at(x, y - 1));
                    let steep = (gx * gx + gy * gy).sqrt() / 32.0 >= 1.25;
                    if edge < 64 {
                        band.push(c);
                        n_band += 1;
                        sc_band += usize::from(steep);
                    } else if edge >= 96 {
                        middle.push(c);
                        n_mid += 1;
                        sc_mid += usize::from(steep);
                    }
                }
            }
            let p99 = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[(v.len() - 1) * 99 / 100]
            };
            println!(
                "  THE FINISHED STAND TILE: curvature's 99th percentile {:.4} 1/m within 64 cells of its edges against {:.4} in \
                 its middle; past S_c {:.2} % against {:.2} %",
                p99(&mut band),
                p99(&mut middle),
                100.0 * sc_band as f64 / n_band.max(1) as f64,
                100.0 * sc_mid as f64 / n_mid.max(1) as f64
            );
        }
    }
    if !overlaps.is_empty() {
        println!(
            "  THE OVERLAP, two neighbours' heights over the cells both cover, rms m: {} — all {:.1} m; ON THE STITCH'S CUT \
             {:.2} m rms, {:.1} % of its cells more than 4 m apart",
            overlaps.join(", "),
            (all_sq.0 / all_sq.1.max(1) as f64).sqrt(),
            (cut_sq.0 / cut_sq.1.max(1) as f64).sqrt(),
            100.0 * cut_big as f64 / cut_sq.1.max(1) as f64
        );
    }
    for (k, t, b, secs) in solved {
        let passes = t.as_ref().map_or(0, |t| t.passes);
        let tr = &b.trace;
        let series: Vec<String> = tr
            .iter()
            .enumerate()
            .filter(|(i, _)| (i + 1) % 10 == 0 || *i == 0)
            .map(|(_, p)| format!("{:.1}", p.moved))
            .collect();
        println!(
            "  ({:+},{:+}): passes {passes:>3} in {secs:.0} s; the settle reading (m) at passes 1, 10, 20, …: {}",
            k.tx - ni,
            k.ty - nj,
            series.join(" ")
        );
        let tail: Vec<&PassTrace> = tr.iter().rev().take(50).collect();
        let n = tail.len().max(1) as f64;
        let m = |f: &dyn Fn(&PassTrace) -> f64| tail.iter().map(|p| f(p)).sum::<f64>() / n;
        let cells: BTreeSet<usize> = tail.iter().map(|p| p.top_cell).collect();
        let (x0, y0) = (k.tx * 512, k.ty * 512);
        let tops: BTreeSet<(i32, i32)> = tail
            .iter()
            .map(|p| ((p.top_point.0 - x0) >> 5, (p.top_point.1 - y0) >> 5))
            .collect();
        println!(
            "      the last {} passes: settle {:.2} m, max dh {:.2} m, rms dh {:.4} m, corr with the last pass {:+.2}; \
             receivers changed {:.0} a build (their share of dh² {:.2}), crests' share {:.2}, beds changed {:.0} (share \
             {:.2}), at the hold {:.0}; the worst cell among {} cells; the most moving point's place in the tile \
             (32-cell blocks; the node is 0..16): {:?}",
            tail.len(),
            m(&|p| p.moved),
            m(&|p| p.max_dh),
            m(&|p| p.rms_dh),
            m(&|p| p.corr_prev),
            tail.iter()
                .filter(|p| p.rebuilt)
                .map(|p| p.recv_changed as f64)
                .sum::<f64>()
                / tail.iter().filter(|p| p.rebuilt).count().max(1) as f64,
            m(&|p| p.on_recv_changed),
            m(&|p| p.on_crests),
            m(&|p| p.bed_changed as f64),
            m(&|p| p.on_bed_changed),
            m(&|p| p.at_cap as f64),
            cells.len(),
            tops
        );
    }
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
