//! ★ THE 16 m GROUND'S TILE SEAM, MEASURED ON THE STORED GROUND (rulings W16, B81, B226; the soil bench's finding under
//! B228: the 16 m rock share jumps 0.08–0.27 from node to node with straight edges at the tiles' borders). A bench only:
//! nothing is written to the store. The finished 16 m and 128 m tiles the home planet's shard stored are read back with
//! the cluster DOWN; per 16 m tile (one macro node) around a stand:
//!
//! - **the height field's own statistics**: the slope's median and 90th percentile, the shares past `tan 35°` (the
//!   solve's threshold), past 1 and past `S_c` (1.25), the Laplacian's RMS (the roughness the soil law reads), the DETAIL
//!   (the 16 m ground less the 128 m ground drawn at the same cell — the law's own part, B96/B179 Q4) RMS, the wet marks'
//!   density (the drainage's narrower rivers through a cell), and the soil law's bare hillslope share;
//! - **the same in strips** 32 cells wide along each of the tile's four edges, so a jump AT the border (a seam) shows
//!   against a change across the tile (a gradient);
//! - **the overlap**: the cells two neighbouring tiles' RAW solves both cover (each raw raster reaches 64 cells past its
//!   node), each solve's own heights read by the soil law on each half of the band, and the two solves' height difference
//!   there — whether the roughness follows the place or the solve;
//! - **`--solve`**: the 16 m tiles of the stand's 3 × 3 solved again on the bench by the game's own solve
//!   (`fine::l2::solve_l2_with` under the game's rule, `OutletRule::Deltas`, on the stored finished 128 m tiles), each one
//!   checked byte for byte against its stored raw record, with the steady form's PASSES (its settle state: the bound is
//!   `fine::l1::FINE_ROUND_BOUND`) and the detail's median and largest size.
//!
//! `VD_REALM_STORE=<the home planet's store, the cluster down> cargo run --release -p vd-bins --example soil_seam --
//! NODE [--radius R] [--solve]`

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::l1::{FINE_ROUND_BOUND, OutletRule, TileKey};
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::read::{FineBook, FineZ};
use vd_terrain::fine::tile::{decode_raw_water, decode_water_levels, input_word_of};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::soil::{CREEP_CRITICAL_SLOPE, tile_ground};
use vd_terrain::units::{LENGTH_BITS, STEPS_PER_M};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The edge strips' width, cells.
const STRIP: usize = 32;

/// One set of cells' statistics.
#[derive(Clone, Copy, Default)]
struct Stats {
    n: usize,
    s50: f64,
    s90: f64,
    past35: f64,
    past1: f64,
    past_sc: f64,
    lap_rms: f64,
    detail_rms: f64,
    marked: f64,
    bare: f64,
}

/// The cells' readings: slope, −Laplacian, detail (m), wet mark, rock share.
type Cell = (f64, f64, f64, i32, f64);

fn stats(cells: &[Cell]) -> Stats {
    let n = cells.len();
    if n == 0 {
        return Stats::default();
    }
    let mut s: Vec<f64> = cells.iter().map(|c| c.0).collect();
    s.sort_by(f64::total_cmp);
    let share = |f: &dyn Fn(&Cell) -> bool| cells.iter().filter(|c| f(c)).count() as f64 / n as f64;
    let rms = |f: &dyn Fn(&Cell) -> f64| {
        (cells.iter().map(|c| f(c).powi(2)).sum::<f64>() / n as f64).sqrt()
    };
    Stats {
        n,
        s50: s[n / 2],
        s90: s[n * 9 / 10],
        past35: share(&|c| c.0 >= vd_terrain::body::TAN_REPOSE),
        past1: share(&|c| c.0 >= 1.0),
        past_sc: share(&|c| c.0 >= CREEP_CRITICAL_SLOPE),
        lap_rms: rms(&|c| c.1),
        detail_rms: rms(&|c| c.2),
        marked: share(&|c| c.3 > 0),
        bare: cells.iter().map(|c| c.4).sum::<f64>() / n as f64,
    }
}

fn line(label: &str, s: &Stats) -> String {
    format!(
        "{label:>22}: n {:>6}  S p50/p90 {:.3}/{:.3}  past tan35 {:>5.1} %  past 1 {:>5.1} %  past S_c {:>5.1} %  \
         lap rms {:.4}  detail rms {:>5.1} m  marked {:>5.1} %  bare {:>5.1} %",
        s.n,
        s.s50,
        s.s90,
        100.0 * s.past35,
        100.0 * s.past1,
        100.0 * s.past_sc,
        s.lap_rms,
        s.detail_rms,
        100.0 * s.marked,
        100.0 * s.bare
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stand: u32 = args
        .first()
        .expect("NODE [--radius R] [--solve]")
        .parse()
        .expect("a node");
    let radius: i32 = args
        .iter()
        .position(|a| a == "--radius")
        .and_then(|i| args.get(i + 1))
        .map_or(1, |v| v.parse().expect("a radius"));
    let solve = args.iter().any(|a| a == "--solve");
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
    let square = |r: i32| -> Vec<TileKey> {
        (-r..=r)
            .flat_map(|dy| (-r..=r).map(move |dx| (ni + dx, nj + dy)))
            .filter(|&(i, j)| on(i, j, edge))
            .map(|(i, j)| TileKey { face, tx: i, ty: j })
            .collect()
    };
    let l2_keys = square(radius + 1);
    let mut l1_keys: BTreeSet<TileKey> = BTreeSet::new();
    for k in square(radius + 4) {
        let (ti, tj) = (k.tx >> 3, k.ty >> 3);
        if on(ti, tj, edge >> 3) {
            l1_keys.insert(TileKey {
                face,
                tx: ti,
                ty: tj,
            });
        }
    }
    let l2 = load(&store, FineLevel::L2, &body, &lattice, &artifact, &l2_keys);
    let l1_list: Vec<TileKey> = l1_keys.into_iter().collect();
    let l1 = load(&store, FineLevel::L1, &body, &lattice, &artifact, &l1_list);
    let side = l2.side();
    let unit = (STEPS_PER_M as f64) * f64::from(1u32 << LENGTH_BITS);
    let metres = |z: FineZ| match z {
        FineZ::Held(g) => Some(g.raw() as f64 / unit),
        _ => None,
    };
    println!(
        "THE 16 m TILES ABOUT STAND {stand} ({face:?} {ni},{nj}): {} of {} 16 m and {} of {} 128 m tiles stored",
        l2.len(),
        l2_keys.len(),
        l1.len(),
        l1_list.len()
    );
    let mut table: BTreeMap<(i32, i32), (Stats, [Stats; 4])> = BTreeMap::new();
    for key in square(radius) {
        let Some(plane) = tile_ground(&l2, key) else {
            continue;
        };
        let mut all: Vec<Cell> = Vec::new();
        let mut strips: [Vec<Cell>; 4] = Default::default();
        for y in 0..side {
            for x in 0..side {
                let Some(g) = plane[y * side + x] else {
                    continue;
                };
                let Some(c) = g.soil else {
                    continue;
                };
                let (gi, gj) = (
                    key.tx * side as i32 + x as i32,
                    key.ty * side as i32 + y as i32,
                );
                let (Some(z16), Some(z128)) = (
                    metres(l2.z(face, 4, 4, gi, gj)),
                    metres(l1.z(face, 4, 4, gi, gj)),
                ) else {
                    continue;
                };
                let mark = l2.wet0(face, i64::from(gi), i64::from(gj)).unwrap_or(0);
                let cell: Cell = (
                    c.slope.to_f64(),
                    (c.k_p + c.k_c).to_f64(),
                    z16 - z128,
                    mark,
                    g.rock_share().to_f64(),
                );
                all.push(cell);
                // North, south, west, east strips.
                for (k, inside) in [y < STRIP, y >= side - STRIP, x < STRIP, x >= side - STRIP]
                    .into_iter()
                    .enumerate()
                {
                    if inside {
                        strips[k].push(cell);
                    }
                }
            }
        }
        table.insert(
            (key.tx - ni, key.ty - nj),
            (stats(&all), strips.each_ref().map(|v| stats(v))),
        );
    }
    println!(
        "\nPER TILE (dx, dy from the stand; node index; its row's province, the rate U the node law reads, its height):"
    );
    let sub_words = vd_terrain::substance::SubstanceWords::of(&vd_bins::solve_words_of(
        &vd_bins::home_body_charter(UNIVERSE).expect("its charter"),
    ));
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &artifact,
        sea_m: artifact.sea_m,
        words: sub_words,
    };
    for (&(dx, dy), (s, _)) in &table {
        let node = lattice.index(face, ni + dx, nj + dy);
        let row = artifact.rows[node as usize];
        let province = vd_terrain::strata::Province::from_code(row.province);
        let u = match vd_terrain::substance::node(&ctx, node, None) {
            Some(vd_terrain::substance::Ground::Land(n)) => {
                format!("{:?} {:.3} mm/yr", n.rise, n.u_m_yr.to_f64() * 1e3)
            }
            _ => "water".to_owned(),
        };
        println!(
            "{}  | {province:?} {:?}, U {u}, row z {} m",
            line(&format!("({dx:+},{dy:+}) {node}"), s),
            province.map(|p| p.rocks()),
            row.z_m - artifact.sea_m
        );
    }
    println!(
        "\nAT EACH SHARED BORDER (the strip on each side, 32 cells): the jump against the change across a tile"
    );
    for (&(dx, dy), (_, strips)) in &table {
        // East neighbour: my east strip against its west strip; south neighbour: my south strip against its north strip.
        for (ox, oy, mine, theirs, name) in [(1, 0, 3usize, 2usize, "E"), (0, 1, 1, 0, "S")] {
            if let Some((_, other)) = table.get(&(dx + ox, dy + oy)) {
                let (a, b) = (&strips[mine], &other[theirs]);
                println!(
                    "  ({dx:+},{dy:+}) {name}: bare {:>5.1} → {:>5.1} %, past S_c {:>5.1} → {:>5.1} %, past tan35 {:>5.1} → \
                     {:>5.1} %, lap rms {:.4} → {:.4}, detail rms {:>5.1} → {:>5.1} m, marked {:>5.1} → {:>5.1} %",
                    100.0 * a.bare,
                    100.0 * b.bare,
                    100.0 * a.past_sc,
                    100.0 * b.past_sc,
                    100.0 * a.past35,
                    100.0 * b.past35,
                    a.lap_rms,
                    b.lap_rms,
                    a.detail_rms,
                    b.detail_rms,
                    100.0 * a.marked,
                    100.0 * b.marked
                );
            }
        }
    }
    // ---- THE OVERLAP: two neighbours' raw solves of the same cells ----------------------------------------------------
    let geom = LevelGeom::of(FineLevel::L2, &body, &lattice).expect("the 16 m level");
    let raw_input = input_word_of(FineLevel::L2, artifact.digest());
    let raw = |k: TileKey| -> Option<vd_terrain::fine::stitch::Field> {
        let at = FineAt {
            form: FineForm::Raw,
            input: raw_input,
            level: FineLevel::L2.id(),
            face: face.index(),
            tx: k.tx as u32,
            ty: k.ty as u32,
        };
        read_fine_record(&store, &at)
            .ok()
            .flatten()
            .and_then(|b| decode_raw_water(&b, k, geom))
            .map(|[h, _, _]| h)
    };
    let raws: BTreeMap<(i32, i32), vd_terrain::fine::stitch::Field> = square(radius)
        .into_iter()
        .filter_map(|k| raw(k).map(|f| ((k.tx - ni, k.ty - nj), f)))
        .collect();
    println!(
        "\nTHE OVERLAP: the cells two neighbours' raw solves both cover (the band 64 cells each side of their border), each \
         solve's own heights read by the soil law; 'near A'/'near B' the half of the band inside each node"
    );
    let m = geom.margin;
    let cell_m = vd_terrain::gf::Gf::from_i64(16);
    for (&(dx, dy), a) in &raws {
        for (ox, oy, name) in [(1, 0, "E"), (0, 1, "S")] {
            let Some(b) = raws.get(&(dx + ox, dy + oy)) else {
                continue;
            };
            // The band in global cells: along x for an east neighbour, along y for a south one (with a one-cell halo).
            let border_x = a.gx0 + m + side as i64;
            let border_y = a.gy0 + m + side as i64;
            let (x0, x1, y0, y1) = if ox == 1 {
                (
                    border_x - m,
                    border_x + m,
                    a.gy0 + m,
                    a.gy0 + m + side as i64,
                )
            } else {
                (
                    a.gx0 + m,
                    a.gx0 + m + side as i64,
                    border_y - m,
                    border_y + m,
                )
            };
            let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
            let grab = |f: &vd_terrain::fine::stitch::Field| -> Vec<i32> {
                (0..w * h)
                    .map(|k| f.at(x0 + (k % w) as i64, y0 + (k / w) as i64))
                    .collect()
            };
            let (za, zb) = (grab(a), grab(b));
            let (pa, pb) = (
                vd_terrain::soil::soil_plane(&za, w, cell_m),
                vd_terrain::soil::soil_plane(&zb, w, cell_m),
            );
            // Per half of the band (near A: before the border; near B: after it), each solve's readings.
            let read = |p: &[Option<vd_terrain::soil::SoilCell>],
                        near_a: bool|
             -> (f64, f64, f64, usize) {
                let (mut bare, mut sc, mut lap2, mut n) = (0usize, 0usize, 0.0f64, 0usize);
                for (k, c) in p.iter().enumerate() {
                    let (x, y) = (x0 + (k % w) as i64, y0 + (k / w) as i64);
                    let before = if ox == 1 { x < border_x } else { y < border_y };
                    if before != near_a {
                        continue;
                    }
                    if let Some(c) = c {
                        n += 1;
                        bare += usize::from(c.is_bare());
                        sc += usize::from(c.slope.to_f64() >= CREEP_CRITICAL_SLOPE);
                        lap2 += (c.k_p + c.k_c).to_f64().powi(2);
                    }
                }
                let nn = n.max(1) as f64;
                (
                    100.0 * bare as f64 / nn,
                    100.0 * sc as f64 / nn,
                    (lap2 / nn).sqrt(),
                    n,
                )
            };
            let diff: Vec<f64> = za
                .iter()
                .zip(&zb)
                .filter(|(p, q)| {
                    **p != vd_terrain::fine::stitch::MISSING
                        && **q != vd_terrain::fine::stitch::MISSING
                })
                .map(|(p, q)| f64::from(p - q) / 4.0)
                .collect();
            let nd = diff.len().max(1) as f64;
            let mean_d = diff.iter().sum::<f64>() / nd;
            let rms_d = (diff.iter().map(|d| d * d).sum::<f64>() / nd).sqrt();
            for near_a in [true, false] {
                let (ba, sa, la, _) = read(&pa, near_a);
                let (bb, sb, lb, _) = read(&pb, near_a);
                println!(
                    "  ({dx:+},{dy:+}){name} near {}: A's solve bare {ba:>5.1} %, past S_c {sa:>5.1} %, lap rms {la:.4} | B's solve \
                     bare {bb:>5.1} %, past S_c {sb:>5.1} %, lap rms {lb:.4}",
                    if near_a { "A" } else { "B" }
                );
            }
            println!(
                "  ({dx:+},{dy:+}){name}: A − B heights over the band: mean {mean_d:+.1} m, rms {rms_d:.1} m"
            );
        }
    }
    if !solve {
        return;
    }
    // ---- THE GAME'S OWN 16 m SOLVE, AGAIN ON THE BENCH ---------------------------------------------------------------
    let keys = square(1);
    println!(
        "\nTHE GAME'S 16 m SOLVE AGAIN (the deltas' rule on the stored 128 m tiles; the bound {FINE_ROUND_BOUND} passes):"
    );
    let solved: Vec<(TileKey, Option<vd_terrain::fine::l2::L2Tile>, f64)> =
        std::thread::scope(|sc| {
            let handles: Vec<_> = keys
                .iter()
                .map(|&k| {
                    let (body, lattice, artifact, book) = (&body, &lattice, &artifact, &l1);
                    sc.spawn(move || {
                        let t0 = std::time::Instant::now();
                        let t = vd_terrain::fine::l2::solve_l2_with(
                            body,
                            lattice,
                            artifact,
                            book,
                            k,
                            OutletRule::Deltas,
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
        let node = lattice.index(face, k.tx, k.ty);
        let Some(t) = t else {
            println!("  ({:+},{:+}) {node}: no solve", k.tx - ni, k.ty - nj);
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
        let stored = read_fine_record(&store, &at)
            .ok()
            .flatten()
            .and_then(|b| decode_raw_water(&b, k, geom));
        let same = stored.as_ref().map(|r| {
            r[0].v
                .iter()
                .zip(&t.quarters)
                .filter(|(a, b)| a != b)
                .count()
        });
        println!(
            "  ({:+},{:+}) {node}: passes {:>3}{}  detail median/largest {:.2}/{:.1} m  points {}  {:.0} s  stored raw: {}",
            k.tx - ni,
            k.ty - nj,
            t.passes,
            if t.passes >= FINE_ROUND_BOUND {
                " (THE BOUND: never settled)"
            } else {
                ""
            },
            t.detail_cm[0] as f64 / 100.0,
            t.detail_cm[1] as f64 / 100.0,
            t.points,
            secs,
            match same {
                Some(0) => "byte for byte".to_owned(),
                Some(d) => format!("{d} heights differ"),
                None => "not stored".to_owned(),
            }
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
