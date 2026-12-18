//! ★ THE CHUNK BENCH (the speed step, ruling B89 item 1: the measurement): every piece a login at a stand wants, built
//! by the client's own builder from exactly what that login received — the time each piece takes, the parents it
//! builds, and a hash of every piece's bytes, so a speed change is proven to change NO byte of the picture.
//!
//! The input is a recording of the artifact parts a real login received (`VD_RECORD_ARTIFACT=<file>` on the client:
//! the head, the pyramid, the tiles, the coast, the wind, the far lakes and every fine tile part, in arrival order).
//! The bench hands them to the client's own receiver (`vd_client::artifact_book::ArtifactReceiver`), takes the body
//! as the client's lane takes it (the solved sea and the fine ground's band, `ChunkLane::state_artifact`), runs the
//! client's own descent (`LadderView::wanted_seen`) at the eye, and builds every wanted piece in the client's own
//! priority order (`WantedSet::priority_of`) on `threads` workers sharing one parent cache sized as the renderer
//! sizes it — the worker loop of `vd_client_render::terrain::ThreadedWorkers` without the frame around it.
//!
//! ```text
//! cargo run --release -p vd-bins --example chunk_bench -- <parts file> <X,Y,Z eye in the planet's frame> \
//!     [--threads N] [--rounds N] [--hashes out.txt] [--compare earlier.txt] [--limit N] [--every K]
//! ```
//!
//! **Example.** At the window stand the descent wants ~11 000 pieces; the bench prints the wall time on 5 workers, the
//! mean and the worst build per rung, the empty pieces, the parents built, waited for and found; with `--hashes` it
//! writes one line per piece (its key and the hash of its whole geometry), and `--compare` names every piece whose
//! bytes differ from an earlier run's.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use vd_client::artifact_book::{ArtifactCache, ArtifactReceiver};
use vd_client::chunks::{ChunkGeometry, ParentCache, geometry_with};
use vd_client::ladder_view::LadderView;
use vd_core::pose::RealmId;
use vd_terrain::{BodyDefinition, ChunkKey};
use vd_wire::channels::BulkMsg;

/// The renderer's parent cache budget and its floor per worker (`vd_client_render::terrain::PARENT_CACHE_BYTES`,
/// `PARENTS_PER_CHUNK`), restated: the bench must size the cache as the client does.
const PARENT_CACHE_BYTES: usize = 256 << 20;
const PARENTS_PER_CHUNK: usize = 8;

/// How many descents the bench runs before it takes the set: the view keeps its spans between descents, and the set
/// it settles on is the one a standing eye builds.
const DESCENTS: usize = 4;

/// FNV-1a over a geometry's whole `Debug` form — every field, every float's exact shortest decimal — so two builds
/// hash alike only when they are the same bytes.
struct Fnv(u64);

impl std::fmt::Write for Fnv {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        for b in s.bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
        Ok(())
    }
}

fn hash_of(geometry: Option<&ChunkGeometry>) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    if SOUP.load(Ordering::Relaxed) {
        let _ = write!(h, "{:?}", geometry.map(soup_of));
    } else {
        let _ = write!(h, "{geometry:?}");
    }
    h.0
}

/// `--soup`: hash the drawn picture, not the bytes — every triangle as its three corners' attributes (position, morph,
/// normals, surface, height), each rotated to start at its least corner (the winding kept), the list sorted; the sea
/// sheet, the counts and the flags as they are. Two builds that index the same triangles differently hash the same.
static SOUP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn soup_of(g: &ChunkGeometry) -> String {
    let corner = |i: u32| {
        let i = i as usize;
        (
            g.vertices[i].map(f32::to_bits),
            g.morph_m[i].to_bits(),
            g.packed_normals[i],
            g.morph_normals[i],
            g.surface[i],
            g.heights[i].to_bits(),
        )
    };
    let mut tris: Vec<_> = g
        .triangles
        .iter()
        .map(|t| {
            let c = [corner(t[0]), corner(t[1]), corner(t[2])];
            let k = (0..3).min_by(|&a, &b| c[a].cmp(&c[b])).unwrap_or(0);
            [c[k], c[(k + 1) % 3], c[(k + 2) % 3]]
        })
        .collect();
    tris.sort();
    format!(
        "{:?} {:?} {:?} {} {} {} {} {} {:?} {} {}",
        g.key,
        g.origin_m,
        tris,
        g.sink_m,
        g.stand_in_sink_m,
        g.morph_fallbacks,
        g.morph_seam,
        g.field_level,
        g.built_on,
        g.rough,
        g.coarse
    ) + &format!("{:?}", g.sea)
}

/// This thread's own CPU nanoseconds (no wait and no other thread's time in it), for a reading steadier than the wall
/// clock beside the far planets' solves.
fn thread_cpu_ns() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid out pointer to a timespec on this stack.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

fn key_name(key: ChunkKey) -> String {
    format!("{:?}/{}/{}/{}/{}", key.face, key.rung, key.x, key.y, key.z)
}

struct Built {
    key: ChunkKey,
    nanos: u64,
    vertices: usize,
    triangles: usize,
    some: bool,
    hash: u64,
}

fn read_parts(path: &str) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(path).expect("the recording reads");
    let mut parts = Vec::new();
    let mut at = 0;
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes")) as usize;
        at += 4;
        if at + len > bytes.len() {
            eprintln!("chunk_bench: the recording ends inside a part (a client still writing?)");
            break;
        }
        parts.push(bytes[at..at + len].to_vec());
        at += len;
    }
    parts
}

fn arg_after(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 2,
        "usage: chunk_bench <parts file> <X,Y,Z> [--threads N] [--rounds N] [--hashes F] [--compare F] [--limit N]"
    );
    let eye: Vec<f64> = args[1]
        .split(',')
        .map(|x| x.trim().parse().expect("a number"))
        .collect();
    let eye = [eye[0], eye[1], eye[2]];
    let threads: usize = arg_after(&args, "--threads").map_or(
        std::thread::available_parallelism()
            .map_or(4, |n| n.get() / 2)
            .max(2),
        |s| s.parse().expect("a count"),
    );
    let rounds: usize = arg_after(&args, "--rounds").map_or(1, |s| s.parse().expect("a count"));
    SOUP.store(args.iter().any(|a| a == "--soup"), Ordering::Relaxed);
    // `--thin`: every piece built thinned (ruling B127), as the client's idle rebuilds build it.
    let thin = args.iter().any(|a| a == "--thin");
    let limit: usize =
        arg_after(&args, "--limit").map_or(usize::MAX, |s| s.parse().expect("a count"));

    // The body as the client's lane holds it before the artifact: the realm's own charter integers.
    let universe_seed = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(universe_seed).expect("the home planet");
    let realm = RealmId::Planet(body.seed());

    // `--material-replay K`: the walker's rung-0 piece's material map after every K parts of the recording, against the
    // map the whole recording gives — how the map a piece is built with depends on what the login holds by then.
    if let Some(k) = arg_after(&args, "--material-replay") {
        material_replay(&args[0], eye, k.parse().expect("a count"), &body, realm);
        return;
    }
    // The recording, through the client's own receiver.
    let started = Instant::now();
    let mut rx = ArtifactReceiver::default();
    let mut kinds: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    let mut accept_ms: BTreeMap<&'static str, f64> = BTreeMap::new();
    // `--fine-census`: each fine tile's received bytes and parts, by its level and key.
    let mut fine_bytes: BTreeMap<(u8, u8, u32, u32), (u64, u32)> = BTreeMap::new();
    // `--plane-census`: each record reassembled from its parts, and its codes' bytes by (fine level, mean level, plane).
    let mut assembling: BTreeMap<(u8, u8, u32, u32), Vec<u8>> = BTreeMap::new();
    let mut planes: BTreeMap<(u8, u8, u8), (u64, u64, u64)> = BTreeMap::new();
    let plane_census = args.iter().any(|a| a == "--plane-census");
    let mut wet_stats: BTreeMap<(u8, u32), (u64, u64, u64)> = BTreeMap::new();
    for part in read_parts(&args[0]) {
        let msg: BulkMsg = postcard::from_bytes(&part).expect("a bulk message");
        if let BulkMsg::FineTilePart {
            level,
            face,
            tx,
            ty,
            bytes,
            ..
        } = &msg
        {
            let e = fine_bytes
                .entry((*level, *face, *tx, *ty))
                .or_insert((0, 0));
            e.0 += bytes.len() as u64;
            e.1 += 1;
            if plane_census {
                let (part, parts) = match &msg {
                    BulkMsg::FineTilePart { part, parts, .. } => (*part, *parts),
                    _ => (0, 0),
                };
                let buf = assembling.entry((*level, *face, *tx, *ty)).or_default();
                buf.extend_from_slice(bytes);
                if part + 1 == parts {
                    let record = std::mem::take(buf);
                    // The share planes' values: how many samples are nought, and the longest runs of noughts.
                    if let Some(l) = vd_terrain::fine::level::FineLevel::from_id(*level)
                        && let Some((_, lo, w)) =
                            vd_terrain::fine::tile::decode_water_range(&record, l)
                    {
                        for (i, plane) in w.wet.iter().enumerate() {
                            let zeros = plane.iter().filter(|&&v| v == 0).count();
                            let full = plane
                                .iter()
                                .filter(|&&v| v == vd_terrain::fine::tile::WET_FULL)
                                .count();
                            let e = wet_stats
                                .entry((*level, lo + i as u32))
                                .or_insert((0, 0, 0));
                            e.0 += plane.len() as u64;
                            e.1 += zeros as u64;
                            e.2 += full as u64;
                        }
                    }
                    // [form, lo, count, ts, then each level's three length-prefixed codes]
                    if let [4, lo, count, ts, rest @ ..] = record.as_slice() {
                        let mut rest = rest;
                        for k in *lo..*lo + *count {
                            let side = (1u64 << ts) >> k;
                            for plane in 0..3u8 {
                                let Some((len, tail)) = rest.split_first_chunk::<4>() else {
                                    break;
                                };
                                let n = u32::from_le_bytes(*len) as usize;
                                // An all-one-value plane codes as about one bit a sample.
                                let flat = (n as u64) <= side * side / 8 + 8;
                                let e = planes.entry((*level, k, plane)).or_insert((0, 0, 0));
                                e.0 += n as u64;
                                e.1 += 1;
                                e.2 += u64::from(flat);
                                rest = &tail[n.min(tail.len())..];
                            }
                        }
                    }
                }
            }
        }
        let kind = match &msg {
            BulkMsg::ArtifactHead { .. } => "head",
            BulkMsg::ArtifactPyramid { .. } => "pyramid",
            BulkMsg::ArtifactTile { .. } => "tile",
            BulkMsg::ArtifactCoast { .. } => "coast",
            BulkMsg::FineTilePart { .. } => "fine",
            BulkMsg::ArtifactWind { .. } => "wind",
            BulkMsg::ArtifactLakes { .. } => "lakes",
            _ => "other",
        };
        let e = kinds.entry(kind).or_insert((0, 0));
        e.0 += 1;
        e.1 += part.len() as u64;
        let at = std::time::Instant::now();
        let _ = rx.accept(msg);
        *accept_ms.entry(kind).or_insert(0.0) += at.elapsed().as_secs_f64() * 1e3;
    }
    if plane_census {
        for ((level, k), (all, zeros, full)) in &wet_stats {
            println!(
                "wet census L{level} level {k}: {all} samples, {:.1} % nought, {:.1} % full",
                100.0 * *zeros as f64 / *all as f64,
                100.0 * *full as f64 / *all as f64
            );
        }
        for ((level, k, plane), (bytes, n, flat)) in &planes {
            println!(
                "plane census L{level} level {k} {}: {n} codes, {:.2} MB, {flat} near one value",
                ["heights", "water level", "wet share"][*plane as usize],
                *bytes as f64 / 1e6
            );
        }
    }
    let cache: ArtifactCache = rx
        .book()
        .get(realm)
        .cloned()
        .expect("the recording holds the home planet's artifact");
    println!(
        "chunk_bench: the recording read in {:.1} s: {kinds:?}; the receiver's own ms by kind {accept_ms:?}",
        started.elapsed().as_secs_f64()
    );
    // ★ THE BODY TAKES THE SOLVED SEA AND THE FINE GROUND'S BAND, as `ChunkLane::state_artifact` does.
    let wet = body.with_sea_m(cache.head.sea());
    let body: Arc<BodyDefinition> = Arc::new(
        wet.with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
            .unwrap_or(wet),
    );
    // ★ THE SNOW LINE as the lane reads it (`ChunkLane::snow_line`): the sea floor's paint the sheet's thinning reads.
    let charter = vd_bins::body_charter(
        universe_seed,
        &std::collections::BTreeSet::from([vd_core::worldgen::HOME_SYSTEM]),
        &std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]),
        realm,
    )
    .expect("a charter");
    let snow = vd_client::surface::snow_line_of(&body, &charter, &cache).map(|l| {
        [
            l.base_m.to_f64() as f32,
            l.per_sin2_m.to_f64() as f32,
            l.per_sin_m.to_f64() as f32,
            1.0,
        ]
    });
    let cache = Arc::new(cache);
    let lattice = body.macro_lattice().expect("a lattice");
    // `--far-lakes SX,SY,SZ` (the banks' close-ups, 2026-11-10): the far lake list's nodes with a lake's shore inside them
    // (a wet share of 30–70 %, a level over the sea), each with its level and floor over the sea, its direction and the
    // star's elevation there (the star's direction in the planet's frame given) — where a drawn lake has its banks.
    if let Some(star) = arg_after(&args, "--far-lakes") {
        let s: Vec<f64> = star
            .split(',')
            .map(|v| v.parse().expect("a number"))
            .collect();
        let sea = i32::from(cache.head.sea_m);
        println!(
            "FARLAKES the list holds {:?} rows, the sea {sea} m",
            cache.far_rows_count()
        );
        let mut shares = [0usize; 4];
        let mut found = Vec::new();
        for node in 0..lattice.node_count() as u32 {
            let Some(row) = cache.far_node(node) else {
                continue;
            };
            let over = i32::from(row.level_m) - sea;
            shares[usize::from(row.share / 64)] += 1;
            if !(77..=178).contains(&row.share) || over <= 0 {
                continue;
            }
            let d = vd_terrain::units::unit_of_direction(lattice.direction(node));
            let elev = (d[0] * s[0] + d[1] * s[1] + d[2] * s[2])
                .asin()
                .to_degrees();
            found.push((elev, node, row, over, d));
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!(
            "FARLAKES {} shore nodes; rows by share quarter {shares:?}",
            found.len()
        );
        for (elev, node, row, over, d) in found.iter().take(12) {
            println!(
                "FARLAKE node {node}: share {} level {over} m over the sea, floor {} m, the star {elev:.1}° up, dir {:.9},{:.9},{:.9}",
                row.share,
                i32::from(row.floor_m) - sea,
                d[0],
                d[1],
                d[2]
            );
        }
        return;
    }
    if args.iter().any(|a| a == "--fine-census") {
        fine_census(&cache, eye, universe_seed, &fine_bytes);
    }

    // The client's own descent at the eye.
    let started = Instant::now();
    let mut view = LadderView::default();
    let mut wanted = view.wanted_seen(&body, eye, Some(eye), Some(&cache));
    for _ in 1..DESCENTS {
        wanted = view.wanted_seen(&body, eye, Some(eye), Some(&cache));
    }
    let descent_ms = started.elapsed().as_secs_f64() * 1e3 / DESCENTS as f64;
    // `--fly N S`: N more descents, the eye stepping S metres along the face's first axis between them (a flight's
    // descents, one a frame), each timed — then the bench goes on at the stand.
    if let Some(n) = arg_after(&args, "--fly") {
        let n: usize = n.parse().expect("a count");
        let step: f64 = args
            .iter()
            .position(|a| a == "--fly")
            .and_then(|i| args.get(i + 2))
            .map_or(10.0, |s| s.parse().expect("metres"));
        let r = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
        let up = [eye[0] / r, eye[1] / r, eye[2] / r];
        // A tangent: the up direction crossed with the axis it leans on least.
        let axis = if up[0].abs() < 0.5 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let t = [
            up[1] * axis[2] - up[2] * axis[1],
            up[2] * axis[0] - up[0] * axis[2],
            up[0] * axis[1] - up[1] * axis[0],
        ];
        let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        let mut times = Vec::with_capacity(n);
        let mut sets = Fnv(0xcbf2_9ce4_8422_2325);
        let mut fly_view = LadderView::default();
        // `--shadow TAN`: the casting set as the window asks for it (the shadow ladder's reach at rung 2, one rung coarser
        // casters, the sun's tangent TAN).
        if let Some(tan) = arg_after(&args, "--shadow") {
            fly_view.shadow = Some(vd_client::ladder_view::ShadowReach {
                reach_m: vd_client::ladder_view::switch_m(2),
                tan_i: tan.parse().expect("a tangent"),
                coarse_step: 1,
            });
        }
        for k in 0..n {
            let d = step * k as f64;
            let at = [
                eye[0] + t[0] / tl * d,
                eye[1] + t[1] / tl * d,
                eye[2] + t[2] / tl * d,
            ];
            // `--lead M`: the descent's eye M metres ahead of the drawn eye along the flight, as the window's lead puts it.
            let lead_m: f64 =
                arg_after(&args, "--lead").map_or(0.0, |m| m.parse().expect("metres"));
            let ahead = [
                at[0] + t[0] / tl * lead_m,
                at[1] + t[1] / tl * lead_m,
                at[2] + t[2] / tl * lead_m,
            ];
            let started = Instant::now();
            let w = fly_view.wanted_seen(&body, ahead, Some(at), Some(&cache));
            times.push((started.elapsed().as_secs_f64() * 1e3, w.keys.len()));
            let _ = write!(sets, "{w:?}");
        }
        println!("chunk_bench: the flight's wanted sets hash {:016x}", sets.0);
        let mean = times.iter().map(|t| t.0).sum::<f64>() / n.max(1) as f64;
        let worst = times.iter().map(|t| t.0).fold(0.0, f64::max);
        println!(
            "chunk_bench: flight of {n} descents {step} m apart: {mean:.1} ms mean, {worst:.1} ms worst, {} pieces at the end",
            times.last().map_or(0, |t| t.1)
        );
    }
    // `--curve-census`: each held 16 m tile's steepest step and largest second difference between its points, and the
    // handover distance B89's curve-step rule gives rungs 0–3 on those numbers against the planet-wide bound.
    if args.iter().any(|a| a == "--curve-census") {
        curve_census(&body, &cache, eye, &wanted);
        return;
    }
    if let Some(path) = arg_after(&args, "--relief-census") {
        relief_census(&body, &cache, realm, eye, &wanted, &path);
        return;
    }
    let mut jobs: Vec<(u32, ChunkKey)> = wanted
        .keys
        .iter()
        .enumerate()
        .map(|(i, k)| (wanted.priority_of(i, *k), *k))
        .collect();
    jobs.sort_unstable();
    jobs.truncate(limit);
    // `--every K` keeps every K-th piece in the priority order: an even sample of every rung, for a profile.
    let every: usize = arg_after(&args, "--every").map_or(1, |s| s.parse().expect("a count"));
    let jobs: Vec<(u32, ChunkKey)> = jobs.into_iter().step_by(every.max(1)).collect();
    // `--parents-census`: every parent the pieces read, built once on one thread, counted empty or not with its time.
    if args.iter().any(|a| a == "--parents-census") {
        let parents: std::collections::BTreeSet<ChunkKey> = jobs
            .iter()
            .flat_map(|(_, k)| vd_client::chunks::parent_keys(&body, *k))
            .collect();
        let columns = vd_client::chunks::ColumnCache::default();
        let own_parents: std::collections::BTreeSet<ChunkKey> = jobs
            .iter()
            .filter_map(|(_, k)| vd_client::chunks::parent_keys(&body, *k).first().copied())
            .collect();
        let (mut empty, mut full, mut empty_ms, mut full_ms) = (0usize, 0usize, 0.0f64, 0.0f64);
        let mut by_dz: BTreeMap<(bool, bool), usize> = BTreeMap::new();
        // (empty, how the core was made) → (count, ms)
        let mut by_how: BTreeMap<(bool, String), (usize, f64)> = BTreeMap::new();
        for p in &parents {
            let how = vd_client::chunks::field_of(&body, Some(cache.as_ref()), *p)
                .and_then(|f| {
                    let f = f.as_deref().map(|f| f as &dyn vd_terrain::artifact::ZField);
                    let c = vd_terrain::chunk::column_field(&body, f, p.face, p.rung, p.x, p.y)?;
                    vd_terrain::chunk::generate_in(&body, &c, p.z).map(|l| format!("{:?}", l.how))
                })
                .unwrap_or_else(|| "none".into());
            let started = Instant::now();
            let mesh = vd_client::chunks::ParentMesh::build_in(
                &body,
                Some(cache.as_ref()),
                realm,
                *p,
                &columns,
            );
            let ms = started.elapsed().as_secs_f64() * 1e3;
            let is_empty = mesh.as_ref().is_none_or(|m| m.triangle_count() == 0);
            let own = own_parents.contains(p);
            *by_dz.entry((own, is_empty)).or_insert(0) += 1;
            let e = by_how.entry((is_empty, how)).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms;
            if is_empty {
                empty += 1;
                empty_ms += ms;
            } else {
                full += 1;
                full_ms += ms;
            }
        }
        let drawn: std::collections::BTreeSet<ChunkKey> = jobs.iter().map(|(_, k)| *k).collect();
        let parents_drawn = parents.iter().filter(|p| drawn.contains(p)).count();
        println!(
            "chunk_bench: parents {}: {empty} empty ({empty_ms:.0} ms), {full} with a surface ({full_ms:.0} ms); \
             (a piece's own parent, empty) → count {by_dz:?}; {parents_drawn} of them are wanted pieces too",
            parents.len()
        );
        for ((is_empty, how), (n, ms)) in &by_how {
            println!("  parents empty {is_empty} made {how}: {n}, {ms:.0} ms");
        }
        // The phases of a parent's build, by how its core was made: the column (fresh), the box, the sealed hollows,
        // the extraction.
        let mut phases: BTreeMap<String, (usize, [f64; 4])> = BTreeMap::new();
        for p in &parents {
            let Some(Some(f)) =
                vd_client::chunks::field_of(&body, Some(cache.as_ref()), *p).map(Some)
            else {
                continue;
            };
            let f = f.as_deref().map(|f| f as &dyn vd_terrain::artifact::ZField);
            let t = Instant::now();
            let Some(c) = vd_terrain::chunk::column_field(&body, f, p.face, p.rung, p.x, p.y)
            else {
                continue;
            };
            let t_col = t.elapsed().as_secs_f64() * 1e3;
            let how = vd_terrain::chunk::generate_in(&body, &c, p.z)
                .map_or("none".to_string(), |l| format!("{:?}", l.how));
            let t = Instant::now();
            let Some(samples) = vd_terrain::lattice::sample_box_in(&body, f, *p, &c) else {
                continue;
            };
            let t_box = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let sealed = vd_client::chunks::sealed_hollows(&body, &samples);
            let t_seal = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let mesh = vd_terrain::extract::extract_all_edges(sealed.as_ref().unwrap_or(&samples));
            let t_ext = t.elapsed().as_secs_f64() * 1e3;
            let key = format!("{how} empty {}", mesh.triangles.is_empty());
            let e = phases.entry(key).or_insert((0, [0.0; 4]));
            e.0 += 1;
            for (i, v) in [t_col, t_box, t_seal, t_ext].into_iter().enumerate() {
                e.1[i] += v;
            }
        }
        for (k, (n, ms)) in &phases {
            println!(
                "  phases {k}: {n} parents, mean ms column {:.3} box {:.3} sealed {:.3} extract {:.3}",
                ms[0] / *n as f64,
                ms[1] / *n as f64,
                ms[2] / *n as f64,
                ms[3] / *n as f64
            );
        }
    }
    // `--fine-census`: the level of each fine tile the wanted pieces and their parents READ (a piece at rung r reads the
    // L1 tiles under it at level r − 7 for rungs 7–12, the L2 tiles at level r − 4 for rungs 4–6), against the level the
    // need rule names.
    if args.iter().any(|a| a == "--fine-census") {
        use vd_terrain::fine::level::FineLevel;
        let radial = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
        let dir = [eye[0] / radial, eye[1] / radial, eye[2] / radial];
        let plain = vd_bins::home_body(universe_seed).expect("the home planet");
        for (level, book) in [
            (FineLevel::L1, cache.fine()),
            (FineLevel::L2, cache.finer()),
        ] {
            let Some(book) = book else { continue };
            let mut read: BTreeMap<(u8, u32, u32), u8> = BTreeMap::new();
            let lo = level.rung();
            let hi = level.rung() + level.mean_levels() as u8;
            for (_, key) in &jobs {
                for k in std::iter::once(*key).chain(vd_client::chunks::parent_keys(&body, *key)) {
                    if k.rung > hi {
                        continue;
                    }
                    let l = k.rung.saturating_sub(lo);
                    for t in book.tiles_of_chunk(k.face, k.rung, k.x, k.y) {
                        let e = read
                            .entry((t.face.index(), t.tx as u32, t.ty as u32))
                            .or_insert(u8::MAX);
                        *e = (*e).min(l);
                    }
                }
            }
            let needs: BTreeMap<(u8, u32, u32), u8> = vd_terrain::artifact::fine_needs_of_head(
                level,
                &plain,
                (cache.head.low_m, cache.head.high_m, cache.head.sea_m),
                dir,
                radial,
                vd_core::geometry::drawable_theta_min_rad(),
            )
            .into_iter()
            .collect();
            let mut rows: BTreeMap<(Option<u8>, Option<u8>), usize> = BTreeMap::new();
            let mut keys: std::collections::BTreeSet<(u8, u32, u32)> =
                needs.keys().copied().collect();
            keys.extend(read.keys().copied());
            for k in keys {
                *rows
                    .entry((needs.get(&k).copied(), read.get(&k).copied()))
                    .or_insert(0) += 1;
            }
            println!("fine census {level:?}: (named level, read level) → tiles: {rows:?}");
            let t = Instant::now();
            for _ in 0..10 {
                let _ = vd_terrain::artifact::fine_needs_of_head(
                    level,
                    &plain,
                    (cache.head.low_m, cache.head.high_m, cache.head.sea_m),
                    dir,
                    radial,
                    vd_core::geometry::drawable_theta_min_rad(),
                );
            }
            println!("  one need call {:.2} ms", t.elapsed().as_secs_f64() * 1e2);
            // The same rule rebuilt here with the reach's margin stated: `tile` the tile edge (today's), `node` the node
            // square's diagonal (the walk names a tile by a node within the reach), each plus one chunk's diagonal.
            let banded = plain
                .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
                .unwrap_or(plain);
            let (low, high) = banded.ground_range_m();
            let r = plain.radius_m();
            let levels = vd_terrain::artifact::pyramid_levels(&lattice);
            let tile_nodes = 1u32 << level.tile_nodes_shift();
            let tile_m = lattice.node_m() * f64::from(tile_nodes);
            let short_now = rows
                .iter()
                .filter(|((n, r), _)| r.is_some() && n.is_none_or(|n| Some(n) > *r))
                .map(|(_, c)| c)
                .sum::<usize>();
            println!(
                "  the rule as built: {} named; SHORT {short_now}",
                needs.len()
            );
            // The shard's own names (`vd_bins::fine_source`'s want): the ground under the eye less and plus the level's law.
            // The rows where the recording holds them, else the finest whole pyramid level (the shard reads its rows).
            let field_m = cache
                .field_at_rung(&lattice, 0)
                .and_then(|f| vd_terrain::height::height_field_m(&plain, &*f, dir, 0))
                .or_else(|| {
                    (1..=cache.head.levels).find_map(|k| {
                        cache
                            .level(k)
                            .and_then(|f| vd_terrain::height::height_field_m(&plain, &**f, dir, 0))
                    })
                })
                .unwrap_or(radial);
            let law_m = plain.fine_law_m(cache.head.sea_m);
            let banded = plain
                .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
                .unwrap_or(plain);
            let shard: BTreeMap<(u8, u32, u32), u8> = vd_terrain::artifact::fine_needs(
                level,
                &banded,
                &lattice,
                dir,
                radial,
                (field_m - law_m, field_m + law_m),
                banded.ground_range_m().1,
                vd_core::geometry::drawable_theta_min_rad(),
            )
            .into_iter()
            .collect();
            let shard_short: Vec<_> = read
                .iter()
                .filter(|(k, r)| shard.get(k).is_none_or(|n| n > *r))
                .collect();
            println!(
                "  the shard's names (the eye {:.0} m over its field, the field held {}): {} named; SHORT {} {:?}",
                radial - field_m,
                cache.field_at_rung(&lattice, 0).is_some(),
                shard.len(),
                shard_short.len(),
                &shard_short[..shard_short.len().min(6)]
            );
            for (k, r) in &read {
                let n = needs.get(k).copied();
                if n.is_none_or(|n| n > *r) {
                    let least = vd_terrain::artifact::tile_least_m(
                        &lattice,
                        *k,
                        1u32 << level.tile_nodes_shift(),
                        dir,
                    ) * plain.radius_m();
                    println!(
                        "    short {k:?}: named {n:?}, read {r}, least {:.1} km",
                        least / 1e3
                    );
                }
            }
            for (name, margin) in [("old: the node square one tile past", tile_m)] {
                let reach = |k: u8| {
                    let rung = level.rung() + k;
                    let chunk_m = vd_terrain::chunk::CHUNK_EDGE as f64
                        * f64::from(vd_seed::ladder::cell_m(rung));
                    let asked = vd_terrain::artifact::rung_ask_m(
                        rung,
                        vd_core::geometry::drawable_theta_min_rad(),
                        vd_terrain::artifact::handover_step_m(&banded, &lattice, levels, rung),
                    );
                    let seen = vd_terrain::artifact::reach_m(
                        r + low,
                        vd_terrain::artifact::floored_altitude_m(radial - (r + low)),
                        high,
                    );
                    let height = (radial - (r + high)).max(0.0);
                    (height < asked).then(|| {
                        let across = (asked * asked - height * height).sqrt();
                        across.min(seen) + chunk_m * std::f64::consts::SQRT_2 + margin
                    })
                };
                let top = level.mean_levels() as u8;
                let mut named: BTreeMap<(u8, u32, u32), u8> = BTreeMap::new();
                let mut reaches = Vec::new();
                for k in (0..=top).rev() {
                    let Some(rk) = reach(k) else { continue };
                    reaches.push((k, (rk / 1e3).round()));
                    for n in vd_terrain::artifact::tiles_within_of(&lattice, dir, rk, tile_nodes) {
                        named.insert(n, k);
                    }
                }
                let mut rows: BTreeMap<(Option<u8>, Option<u8>), usize> = BTreeMap::new();
                let mut keys: std::collections::BTreeSet<(u8, u32, u32)> =
                    named.keys().copied().collect();
                keys.extend(read.keys().copied());
                for k in keys {
                    *rows
                        .entry((named.get(&k).copied(), read.get(&k).copied()))
                        .or_insert(0) += 1;
                }
                let short = rows
                    .iter()
                    .filter(|((n, r), _)| r.is_some() && n.is_none_or(|n| Some(n) > *r))
                    .map(|(_, c)| c)
                    .sum::<usize>();
                println!(
                    "  margin {name}: reaches (level, km) {reaches:?}; {} named; SHORT {short}; {rows:?}",
                    named.len()
                );
            }
        }
    }
    let mut per_rung_wanted: BTreeMap<u8, usize> = BTreeMap::new();
    for (_, k) in &jobs {
        *per_rung_wanted.entry(k.rung).or_insert(0) += 1;
    }
    // The columns the pieces stand in: a column's slices share its column pass.
    let columns: std::collections::BTreeSet<(u8, u8, i32, i32)> = jobs
        .iter()
        .map(|(_, k)| (k.rung, k.face.index(), k.x, k.y))
        .collect();
    let mut per_rung_columns: BTreeMap<u8, usize> = BTreeMap::new();
    for (rung, ..) in &columns {
        *per_rung_columns.entry(*rung).or_insert(0) += 1;
    }
    println!(
        "chunk_bench: {} pieces in {} columns; columns per rung {per_rung_columns:?}",
        jobs.len(),
        columns.len()
    );
    let rough = jobs
        .iter()
        .filter(|(_, k)| cache.is_rough(&lattice, *k))
        .count();
    let coarse = jobs
        .iter()
        .filter(|(_, k)| cache.is_coarse(&lattice, *k))
        .count();
    println!(
        "chunk_bench: the descent {descent_ms:.1} ms: {} pieces ({} urgent, {} hidden), altitude {:.1} m, rungs {}..{}, \
         {rough} on the rough ground, {coarse} on the 128 m ground; per rung {per_rung_wanted:?}",
        jobs.len(),
        wanted.urgent_count(),
        wanted.hidden_count(),
        wanted.altitude_m,
        wanted.rung_min,
        wanted.rung_max,
    );

    // ★ THE ROUGH PIECES, NAMED: the fine tiles (and the level) each piece on the rough ground lacks, against the level
    // the one need rule (`fine_needs_of_head`, the gateway's and the shard's call) names for that tile at this eye.
    if rough > 0
        && let Some(book) = cache.fine()
    {
        use vd_terrain::fine::level::FineLevel;
        let radial = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
        let dir = [eye[0] / radial, eye[1] / radial, eye[2] / radial];
        let plain = vd_bins::home_body(universe_seed).expect("the home planet");
        let needs: BTreeMap<(u8, u32, u32), u8> = vd_terrain::artifact::fine_needs_of_head(
            FineLevel::L1,
            &plain,
            (cache.head.low_m, cache.head.high_m, cache.head.sea_m),
            dir,
            radial,
            vd_core::geometry::drawable_theta_min_rad(),
        )
        .into_iter()
        .collect();
        // The shard's own names (`FineWork::want`): the true ground under the view, less and plus the level's law.
        let field0 = cache
            .field_at_rung(&lattice, 0)
            .expect("the field at rung 0");
        let field_m =
            vd_terrain::height::height_field_m(&plain, &*field0, dir, 0).unwrap_or(radial);
        let law_m = plain.fine_law_m(cache.head.sea_m);
        let banded = plain
            .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
            .unwrap_or(plain);
        let shard_needs: BTreeMap<(u8, u32, u32), u8> = vd_terrain::artifact::fine_needs(
            FineLevel::L1,
            &banded,
            &lattice,
            dir,
            radial,
            (field_m - law_m, field_m + law_m),
            banded.ground_range_m().1,
            vd_core::geometry::drawable_theta_min_rad(),
        )
        .into_iter()
        .collect();
        println!(
            "chunk_bench: the shard names {} tiles (the ground {:.1} m under the eye, the law {law_m:.1} m)",
            shard_needs.len(),
            radial - field_m
        );
        let mut rough_rungs: BTreeMap<u8, usize> = BTreeMap::new();
        for (_, key) in jobs.iter().filter(|(_, k)| cache.is_rough(&lattice, *k)) {
            *rough_rungs.entry(key.rung).or_insert(0) += 1;
        }
        println!("chunk_bench: the rough pieces by rung {rough_rungs:?}");
        let mut lacking: BTreeMap<(u8, u32, u32, u32), usize> = BTreeMap::new();
        for (_, key) in jobs.iter().filter(|(_, k)| cache.is_rough(&lattice, *k)) {
            for k in std::iter::once(*key).chain(vd_client::chunks::parent_keys(&body, *key)) {
                let level = u32::from(k.rung.saturating_sub(FineLevel::L1.rung()));
                for t in book.tiles_of_chunk(k.face, k.rung, k.x, k.y) {
                    if book.held_from(t).is_none_or(|lo| lo > level) {
                        *lacking
                            .entry((t.face.index(), t.tx as u32, t.ty as u32, level))
                            .or_insert(0) += 1;
                    }
                }
            }
        }
        println!(
            "chunk_bench: the rough pieces lack {} (tile, level) pairs; the need rule names {} tiles at this eye",
            lacking.len(),
            needs.len()
        );
        let not_named = lacking
            .keys()
            .filter(|(f, tx, ty, _)| !shard_needs.contains_key(&(*f, *tx, *ty)))
            .count();
        println!("chunk_bench: {not_named} of the lacking pairs are tiles the shard never names");
        for ((f, tx, ty, level), n) in lacking.iter().take(24) {
            let held = book.held_from(vd_terrain::fine::l1::TileKey {
                face: vd_seed::bend::Face::from_index(*f).expect("a face"),
                tx: *tx as i32,
                ty: *ty as i32,
            });
            println!(
                "  lacks {f}/{tx}/{ty} at level {level} ({n} reads): held from {held:?}, the gateway's rule names {:?}, \
                 the shard's {:?}",
                needs.get(&(*f, *tx, *ty)),
                shard_needs.get(&(*f, *tx, *ty))
            );
        }
    }

    // `--sim-flight V S`: S seconds of a flight at V m/s along the face's first axis from the stand, the client's lane in
    // small: one descent at a time on its own thread (the eye where the clock puts it), `threads` builders taking the
    // highest-priority wanted piece not resident, a new set releasing what it no longer wants. Every tenth of a second
    // the urgent pieces not resident are counted — the band's gap, as the moving-eye gate reads it.
    // `--deliver-flight V S LEAD`: S seconds of a flight at V m/s, the fine tiles delivered at the gateway's beat and
    // budget by its own rule — the session's view, and with LEAD seconds the views ahead along the velocity (the gateway's
    // send-ahead) — every tile stored at the shard; the urgent pieces whose own tiles have not landed at their level are
    // counted every second (they would stand on the rough ground, or the 128 m ground under the 16 m level).
    if let Some(v) = arg_after(&args, "--deliver-flight") {
        let at = args
            .iter()
            .position(|a| a == "--deliver-flight")
            .expect("the flag");
        let speed: f64 = v.parse().expect("metres a second");
        let secs: f64 = args
            .get(at + 2)
            .map_or(30.0, |s| s.parse().expect("seconds"));
        let lead: f64 = args
            .get(at + 3)
            .map_or(0.0, |s| s.parse().expect("seconds"));
        // `--latency-beats N`: a tile served at a beat lands N beats later (the shard's answer, the gateway's next beat).
        let latency: usize =
            arg_after(&args, "--latency-beats").map_or(0, |s| s.parse().expect("beats"));
        deliver_flight(
            &body,
            &cache,
            eye,
            speed,
            secs,
            lead,
            universe_seed,
            latency,
        );
        return;
    }
    if let Some(v) = arg_after(&args, "--sim-flight") {
        let speed: f64 = v.parse().expect("metres a second");
        let secs: f64 = args
            .iter()
            .position(|a| a == "--sim-flight")
            .and_then(|i| args.get(i + 2))
            .map_or(20.0, |s| s.parse().expect("seconds"));
        sim_flight(&body, &cache, realm, eye, speed, secs, threads);
        return;
    }

    let dump = arg_after(&args, "--dump");
    let mut last: Vec<Built> = Vec::new();
    for round in 0..rounds {
        // ★ ONE PARENT CACHE FOR THE ROUND, sized as the renderer sizes it.
        let parents = Arc::new(ParentCache::default());
        // The parenting columns as the renderer states them after the descent (`--no-deposit`: none, the cache's reads
        // alone build every parent).
        if !args.iter().any(|a| a == "--no-deposit") {
            parents.set_parenting(realm, Arc::new(vd_client::chunks::parent_slices(&wanted)));
        }
        // `--parent-mb N`: another budget for the parent cache, for a measurement.
        let budget = arg_after(&args, "--parent-mb").map_or(PARENT_CACHE_BYTES, |m| {
            m.parse::<usize>().expect("megabytes") << 20
        });
        parents.set_budget_bytes(budget, threads * PARENTS_PER_CHUNK);
        let next = Arc::new(AtomicUsize::new(0));
        let jobs = Arc::new(jobs.clone());
        let started = Instant::now();
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let (next, jobs, parents) =
                    (Arc::clone(&next), Arc::clone(&jobs), Arc::clone(&parents));
                let (body, cache) = (Arc::clone(&body), Arc::clone(&cache));
                std::thread::spawn(move || {
                    let mut out = Vec::new();
                    let cpu0 = thread_cpu_ns();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(_, key)) = jobs.get(i) else {
                            return (out, thread_cpu_ns() - cpu0);
                        };
                        // ★ THE VIEW A CHUNK IS BUILT ON (`vd_client::chunks::build_view`).
                        let view: Arc<ArtifactCache> = if cache.is_rough(&lattice, key) {
                            Arc::new(cache.rough_view())
                        } else if cache.is_coarse(&lattice, key) {
                            Arc::new(cache.coarse_view())
                        } else {
                            Arc::clone(&cache)
                        };
                        let t = Instant::now();
                        let g = vd_client::chunks::geometry_with_thin(
                            &body,
                            Some(&view),
                            realm,
                            key,
                            &parents,
                            thin,
                            vd_client::chunks::SheetWords {
                                snow,
                                season: bench_season(&cache),
                            },
                        );
                        let nanos = t.elapsed().as_nanos() as u64;
                        out.push((i, key, nanos, g));
                    }
                })
            })
            .collect();
        let mut thread_cpu = 0u64;
        let mut built: Vec<(usize, ChunkKey, u64, Option<ChunkGeometry>)> = Vec::new();
        for h in handles {
            let (out, cpu) = h.join().expect("a worker");
            thread_cpu += cpu;
            built.extend(out);
        }
        let wall = started.elapsed().as_secs_f64();
        built.sort_by_key(|b| b.0);
        let stats = parents.stats();
        println!(
            "chunk_bench: round {round}: column passes (kept, run) {:?}",
            parents.columns().counts()
        );
        let mut per_rung: BTreeMap<u8, (u64, u64, u64, u64)> = BTreeMap::new();
        let mut cpu = 0u64;
        let mut vertices = 0usize;
        // ★ THE SEA BY RUNG (2026-12-16, the descent film's lighter sea pieces — rung 12 drew the bay lighter than rung 11 replacing
        // it): every built sheet vertex binned by its 8 km node (its radial's face and face coordinates), each rung's mean depth,
        // slope variance and wind speed a bin, and for each pair of rungs the bins both hold — the depth, the variance and the wind
        // one rung reads against the other over the same water (`--sea-rungs`).
        if args.iter().any(|a| a == "--sea-rungs") && round + 1 == rounds {
            sea_rungs(&built, lattice.edge);
        }
        let step_census = args.iter().any(|a| a == "--step-census") && round + 1 == rounds;
        let mut steps: Vec<(u8, f64, f64, usize)> = Vec::new();
        // ★ THE DETAIL MAPS (ruling B124): pieces with one, the distinct maps, their bytes, and the ground each fine level
        // stood on.
        let mut detail_pieces = 0usize;
        let mut detail_maps: BTreeMap<usize, usize> = BTreeMap::new();
        let mut detail_grounds: BTreeMap<String, usize> = BTreeMap::new();
        for (_, _, _, g) in &built {
            if let Some(m) = g.as_ref().and_then(|g| g.detail.as_ref()) {
                detail_pieces += 1;
                detail_maps.insert(Arc::as_ptr(m) as usize, m.bytes());
                *detail_grounds
                    .entry(format!("{:?}", m.fine_ground))
                    .or_insert(0) += 1;
            }
        }
        println!(
            "chunk_bench: round {round}: detail maps on {detail_pieces} pieces, {} distinct, {:.1} MB, fine grounds {detail_grounds:?}",
            detail_maps.len(),
            detail_maps.values().sum::<usize>() as f64 / 1e6
        );
        // `--eye-crossings R` (the slab at a walker's feet, 2026-11-10): every rung-0 piece within R metres of the eye, and
        // for the cells within three of the eye's foot every crossing its drawn triangles make along the cell's radial —
        // metres under the eye's radius, and the facing (+ the sky) — with the view the piece was built on; a second
        // surface over the ground, or one piece standing off its neighbours, shows here.
        if let Some(reach) = arg_after(&args, "--eye-crossings").filter(|_| round + 1 == rounds) {
            let reach: f64 = reach.parse().expect("metres");
            let eye_v = vd_core::glam::DVec3::from_array(eye);
            let n_l = body.ladder().cells_per_edge(0);
            let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
            for (_, key, _, g) in &built {
                let Some(g) = g else { continue };
                if key.rung != 0
                    || (vd_core::glam::DVec3::from_array(g.origin_m) - eye_v).length() > reach
                {
                    continue;
                }
                let Some(base) = vd_client::relief::BaseMesh::of(g) else {
                    continue;
                };
                let (t, s) = vd_seed::bend::face_coords(key.face, eye_v.normalize().to_array());
                let cells =
                    |p: f64| ((vd_seed::bend::unbend(p) + 1.0) * f64::from(n_l) - 1.0) / 2.0;
                let (ea, eb) = (
                    cells(t) - f64::from(key.x * edge),
                    cells(s) - f64::from(key.y * edge),
                );
                let view = if cache.is_rough(&lattice, *key) {
                    "rough"
                } else if cache.is_coarse(&lattice, *key) {
                    "coarse"
                } else {
                    "fine"
                };
                println!(
                    "EYE {key:?} view {view} eye at cell ({ea:.2}, {eb:.2}) triangles {} skirt from {}",
                    g.triangles.len(),
                    g.skirt_start
                );
                let (a0, b0) = (ea.round() as i32, eb.round() as i32);
                let w: i32 =
                    arg_after(&args, "--eye-window").map_or(3, |s| s.parse().expect("cells"));
                for b in (b0 - w)..=(b0 + w) {
                    for a in (a0 - w)..=(a0 + w) {
                        if !(-1..edge + 1).contains(&a) || !(-1..edge + 1).contains(&b) {
                            continue;
                        }
                        let dir = vd_client::relief::lattice_dir(
                            key.face,
                            n_l,
                            (key.x, key.y),
                            edge,
                            (f64::from(a), f64::from(b)),
                        );
                        let hits = base.crossings_facing(a, b, dir);
                        if hits.is_empty() {
                            continue;
                        }
                        let list: Vec<String> = hits
                            .iter()
                            .map(|(r, f)| format!("{:+.3} m ({f:+.2})", r - eye_v.length()))
                            .collect();
                        println!(
                            "  cell ({a:3}, {b:3}) global ({}, {}) z {}: {}",
                            key.x * edge + a,
                            key.y * edge + b,
                            key.z,
                            list.join(", ")
                        );
                    }
                }
            }
        }
        // `--draw-census`: what the renderer draws of each piece, by rung — the ground's vertices its drawn triangles use
        // (the deep floor under the sea left out, as `vd_client_render::terrain` leaves it), of them the skirts', its
        // drawn triangles, and the sea sheet's vertices and triangles.
        if args.iter().any(|a| a == "--draw-census") && round + 1 == rounds {
            #[derive(Default)]
            struct Row {
                pieces: usize,
                ground_vertices: usize,
                skirt_vertices: usize,
                ground_triangles: usize,
                sheet_pieces: usize,
                sheet_vertices: usize,
                sheet_triangles: usize,
                sheet_km2: f64,
            }
            let mut rows: BTreeMap<u8, Row> = BTreeMap::new();
            for (_, key, _, g) in &built {
                let Some(g) = g else { continue };
                let row = rows.entry(key.rung).or_default();
                row.pieces += 1;
                let sea = !g.sea.triangles.is_empty();
                let drawn = g.triangles.len() - if sea { g.sea.floor_cut as usize } else { 0 };
                let mut used = vec![false; g.vertices.len()];
                for t in &g.triangles[..drawn] {
                    for &i in t {
                        used[i as usize] = true;
                    }
                }
                row.ground_vertices += used.iter().filter(|&&u| u).count();
                row.skirt_vertices += used[g.skirt_start as usize..]
                    .iter()
                    .filter(|&&u| u)
                    .count();
                row.ground_triangles += drawn;
                if sea {
                    row.sheet_pieces += 1;
                    row.sheet_vertices += g.sea.vertices.len();
                    row.sheet_triangles += g.sea.triangles.len();
                    // ★ THE SHEET'S AREA (ruling B158: the far coast's water, the old sheet against the top).
                    let p = |i: u32| {
                        vd_core::glam::Vec3::from_array(g.sea.vertices[i as usize]).as_dvec3()
                    };
                    row.sheet_km2 += g
                        .sea
                        .triangles
                        .iter()
                        .map(|t| (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0])).length() / 2.0)
                        .sum::<f64>()
                        / 1e6;
                }
            }
            let mut all = Row::default();
            for (rung, r) in &rows {
                println!(
                    "  drawn rung {rung:2}: {:5} pieces, ground {:9} vertices ({:8} skirts) {:9} triangles; sea on {:5} pieces, {:9} vertices {:9} triangles, {:.0} km²",
                    r.pieces,
                    r.ground_vertices,
                    r.skirt_vertices,
                    r.ground_triangles,
                    r.sheet_pieces,
                    r.sheet_vertices,
                    r.sheet_triangles,
                    r.sheet_km2
                );
                all.pieces += r.pieces;
                all.ground_vertices += r.ground_vertices;
                all.skirt_vertices += r.skirt_vertices;
                all.ground_triangles += r.ground_triangles;
                all.sheet_pieces += r.sheet_pieces;
                all.sheet_vertices += r.sheet_vertices;
                all.sheet_triangles += r.sheet_triangles;
            }
            println!(
                "  drawn ALL: {} pieces, ground {} vertices ({} skirts) {} triangles; sea on {} pieces, {} vertices {} triangles",
                all.pieces,
                all.ground_vertices,
                all.skirt_vertices,
                all.ground_triangles,
                all.sheet_pieces,
                all.sheet_vertices,
                all.sheet_triangles
            );
        }
        // `--sheet-check` (with `--thin`): every piece with a sea sheet built again unthinned, and the thinned sheet held to
        // it — each edge of the unthinned sheet's outline (an edge one triangle names) must stand in the thinned sheet, and
        // the area it covers (across the piece's mean radial) must be the same; a lost outline edge is a hole a flight sees.
        if args.iter().any(|a| a == "--sheet-check") && round + 1 == rounds {
            let bits = |p: [f32; 3]| p.map(f32::to_bits);
            let edges_of = |tris: &[[u32; 3]], verts: &[[f32; 3]]| {
                let mut count: BTreeMap<([u32; 3], [u32; 3]), usize> = BTreeMap::new();
                for t in tris {
                    for k in 0..3 {
                        let (a, b) = (
                            bits(verts[t[k] as usize]),
                            bits(verts[t[(k + 1) % 3] as usize]),
                        );
                        *count
                            .entry(if a < b { (a, b) } else { (b, a) })
                            .or_insert(0) += 1;
                    }
                }
                count
            };
            let area_of = |tris: &[[u32; 3]], verts: &[[f32; 3]], up: [f64; 3]| {
                tris.iter()
                    .map(|t| {
                        let p = |i: u32| verts[i as usize].map(f64::from);
                        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
                        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                        let n = [
                            u[1] * w[2] - u[2] * w[1],
                            u[2] * w[0] - u[0] * w[2],
                            u[0] * w[1] - u[1] * w[0],
                        ];
                        0.5 * (n[0] * up[0] + n[1] * up[1] + n[2] * up[2]).abs()
                    })
                    .sum::<f64>()
            };
            let (mut pieces, mut lost_pieces, mut lost_edges, mut outline) =
                (0usize, 0usize, 0usize, 0usize);
            let mut worst_area: f64 = 0.0;
            let mut by_rung: BTreeMap<u8, (usize, usize)> = BTreeMap::new();
            let mut changes: Vec<(f64, ChunkKey, f64, f64, usize, usize)> = Vec::new();
            let mut flips: BTreeMap<u8, (usize, usize, f64, f64, usize)> = BTreeMap::new();
            for (_, key, _, g) in &built {
                let Some(g) = g else { continue };
                if g.sea.triangles.is_empty() {
                    continue;
                }
                let view: Arc<ArtifactCache> = if cache.is_rough(&lattice, *key) {
                    Arc::new(cache.rough_view())
                } else if cache.is_coarse(&lattice, *key) {
                    Arc::new(cache.coarse_view())
                } else {
                    Arc::clone(&cache)
                };
                let Some(plain) = vd_client::chunks::geometry_with_thin(
                    &body,
                    Some(&view),
                    realm,
                    *key,
                    &parents,
                    false,
                    vd_client::chunks::SheetWords {
                        snow,
                        season: bench_season(&cache),
                    },
                ) else {
                    continue;
                };
                pieces += 1;
                let mut up = [0.0f64; 3];
                for r in &plain.sea.radials {
                    for k in 0..3 {
                        up[k] += f64::from(r[k]);
                    }
                }
                let len = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2])
                    .sqrt()
                    .max(1e-9);
                let up = up.map(|c| c / len);
                let before = edges_of(&plain.sea.triangles, &plain.sea.vertices);
                let after = edges_of(&g.sea.triangles, &g.sea.vertices);
                let rim: Vec<_> = before
                    .iter()
                    .filter(|(_, n)| **n == 1)
                    .map(|(e, _)| *e)
                    .collect();
                let lost = rim.iter().filter(|e| !after.contains_key(*e)).count();
                outline += rim.len();
                lost_edges += lost;
                lost_pieces += usize::from(lost > 0);
                let row = by_rung.entry(key.rung).or_default();
                row.0 += 1;
                row.1 += usize::from(lost > 0);
                let (a0, a1) = (
                    area_of(&plain.sea.triangles, &plain.sea.vertices, up),
                    area_of(&g.sea.triangles, &g.sea.vertices, up),
                );
                worst_area = worst_area.max((a1 - a0).abs() / a0.max(1.0));
                changes.push((
                    (a1 - a0) / a0.max(1.0),
                    *key,
                    a0,
                    a1,
                    plain.sea.triangles.len(),
                    g.sea.triangles.len(),
                ));
                // Triangles facing against the sheet's own majority (a flip the fold made): their count and area.
                let facing = |tris: &[[u32; 3]], verts: &[[f32; 3]]| {
                    let signed: Vec<f64> = tris
                        .iter()
                        .map(|t| {
                            let p = |i: u32| verts[i as usize].map(f64::from);
                            let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
                            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                            let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                            let n = [
                                u[1] * w[2] - u[2] * w[1],
                                u[2] * w[0] - u[0] * w[2],
                                u[0] * w[1] - u[1] * w[0],
                            ];
                            0.5 * (n[0] * up[0] + n[1] * up[1] + n[2] * up[2])
                        })
                        .collect();
                    let total: f64 = signed.iter().sum();
                    let against: Vec<f64> = signed
                        .iter()
                        .copied()
                        .filter(|s| s.signum() != total.signum())
                        .collect();
                    (against.len(), against.iter().map(|s| s.abs()).sum::<f64>())
                };
                let (fb, ab) = facing(&plain.sea.triangles, &plain.sea.vertices);
                let (fa, aa) = facing(&g.sea.triangles, &g.sea.vertices);
                let f = flips.entry(key.rung).or_insert((0, 0, 0.0, 0.0, 0));
                f.0 += fb;
                f.1 += fa;
                f.2 += ab;
                f.3 += aa;
                f.4 += usize::from(fa > fb);
                if lost > 0 && lost_pieces <= 8 {
                    println!(
                        "  sheet-check: {key:?} lost {lost} of {} outline edges; area {a0:.0} -> {a1:.0} m²",
                        rim.len()
                    );
                }
            }
            changes.sort_by(|x, y| x.0.abs().total_cmp(&y.0.abs()).reverse());
            for c in changes.iter().take(12) {
                println!(
                    "  sheet-check area: {:+.3} % {:?} {:.0} -> {:.0} m², triangles {} -> {}",
                    100.0 * c.0,
                    c.1,
                    c.2,
                    c.3,
                    c.4,
                    c.5
                );
            }
            for (rung, f) in &flips {
                println!(
                    "  sheet-check flips rung {rung:2}: triangles against the sheet {} -> {} ({:.0} -> {:.0} m²), pieces with more {}",
                    f.0, f.1, f.2, f.3, f.4
                );
            }
            let over = |l: f64| changes.iter().filter(|c| c.0.abs() > l).count();
            println!(
                "  sheet-check area: pieces past 0.1 % {}, past 1 % {}, past 10 % {}",
                over(0.001),
                over(0.01),
                over(0.1)
            );
            println!(
                "chunk_bench: sheet-check: {pieces} pieces with a sheet, {lost_pieces} lost outline edges ({lost_edges} of \
                 {outline}), the worst area change {:.4} %; by rung (pieces, with a loss) {by_rung:?}",
                100.0 * worst_area
            );
        }
        // `--flat-census`: how flat the drawn ground stands — each inner vertex's height over the plane of its ring (the
        // mean of its neighbours, the normal of its triangles), in cells of its rung: the share a decimation could remove
        // under a tolerance.
        if args.iter().any(|a| a == "--flat-census") && round + 1 == rounds {
            const LIMITS: [f64; 5] = [1.0 / 64.0, 1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0];
            let mut rows: BTreeMap<u8, (usize, usize, [usize; 5])> = BTreeMap::new();
            for (_, key, _, g) in &built {
                let Some(g) = g else { continue };
                let n = g.vertices.len();
                if n == 0 {
                    continue;
                }
                let cell = f64::from(vd_seed::ladder::cell_m(key.rung));
                let p = |i: usize| {
                    let v = g.vertices[i];
                    [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
                };
                let mut normal = vec![[0.0f64; 3]; n];
                let mut ring: Vec<Vec<u32>> = vec![Vec::new(); n];
                let mut edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
                for t in &g.triangles {
                    let (a, b, c) = (p(t[0] as usize), p(t[1] as usize), p(t[2] as usize));
                    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                    let f = [
                        u[1] * w[2] - u[2] * w[1],
                        u[2] * w[0] - u[0] * w[2],
                        u[0] * w[1] - u[1] * w[0],
                    ];
                    for k in 0..3 {
                        let (i, j) = (t[k], t[(k + 1) % 3]);
                        for (x, y) in [(i, j), (j, i)] {
                            if !ring[x as usize].contains(&y) {
                                ring[x as usize].push(y);
                            }
                        }
                        *edges.entry((i.min(j), i.max(j))).or_insert(0) += 1;
                        let nv = &mut normal[t[k] as usize];
                        nv[0] += f[0];
                        nv[1] += f[1];
                        nv[2] += f[2];
                    }
                }
                let mut border = vec![false; n];
                for (&(i, j), &count) in &edges {
                    if count != 2 {
                        border[i as usize] = true;
                        border[j as usize] = true;
                    }
                }
                let row = rows.entry(key.rung).or_insert((0, 0, [0; 5]));
                for i in 0..n {
                    row.0 += 1;
                    if border[i] || ring[i].is_empty() {
                        continue;
                    }
                    row.1 += 1;
                    let nv = normal[i];
                    let len = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
                    if len == 0.0 {
                        continue;
                    }
                    let mut c = [0.0f64; 3];
                    for &j in &ring[i] {
                        let q = p(j as usize);
                        c = [c[0] + q[0], c[1] + q[1], c[2] + q[2]];
                    }
                    let k = ring[i].len() as f64;
                    let v = p(i);
                    let d = ((v[0] - c[0] / k) * nv[0]
                        + (v[1] - c[1] / k) * nv[1]
                        + (v[2] - c[2] / k) * nv[2])
                        .abs()
                        / len
                        / cell;
                    for (slot, limit) in LIMITS.iter().enumerate() {
                        if d < *limit {
                            row.2[slot] += 1;
                        }
                    }
                }
            }
            let mut all = (0usize, 0usize, [0usize; 5]);
            for (rung, (n, inner, under)) in &rows {
                all.0 += n;
                all.1 += inner;
                for (total, count) in all.2.iter_mut().zip(under) {
                    *total += count;
                }
                println!(
                    "  flat rung {rung:2}: {n:9} vertices, {inner:9} inner; under 1/64 1/32 1/16 1/8 1/4 cell: {:5.1} {:5.1} {:5.1} {:5.1} {:5.1} %",
                    100.0 * under[0] as f64 / *n as f64,
                    100.0 * under[1] as f64 / *n as f64,
                    100.0 * under[2] as f64 / *n as f64,
                    100.0 * under[3] as f64 / *n as f64,
                    100.0 * under[4] as f64 / *n as f64,
                );
            }
            println!(
                "  flat ALL: {} vertices, {} inner; under 1/64 1/32 1/16 1/8 1/4 cell: {:5.1} {:5.1} {:5.1} {:5.1} {:5.1} %",
                all.0,
                all.1,
                100.0 * all.2[0] as f64 / all.0 as f64,
                100.0 * all.2[1] as f64 / all.0 as f64,
                100.0 * all.2[2] as f64 / all.0 as f64,
                100.0 * all.2[3] as f64 / all.0 as f64,
                100.0 * all.2[4] as f64 / all.0 as f64,
            );
        }
        // `--detail-dump F`: every footprint's map in the last round, its texels raw (the key's footprint as four
        // little-endian words, then the fine level's and the own level's texels), for a texel-by-texel comparison of two
        // builds.
        if let Some(path) = arg_after(&args, "--detail-dump").filter(|_| round + 1 == rounds) {
            let mut seen = std::collections::BTreeSet::new();
            let mut bytes = Vec::new();
            for (_, key, _, g) in &built {
                let Some(m) = g.as_ref().and_then(|g| g.detail.as_ref()) else {
                    continue;
                };
                if !seen.insert((key.face.index(), key.rung, key.x, key.y)) {
                    continue;
                }
                for w in [
                    i32::from(key.face.index()),
                    i32::from(key.rung),
                    key.x,
                    key.y,
                ] {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                for t in m.fine.iter().chain(&m.own) {
                    bytes.extend_from_slice(t);
                }
            }
            std::fs::write(&path, &bytes).expect("the maps write");
            println!("chunk_bench: {} maps written to {path}", seen.len());
        }
        last = built
            .into_iter()
            .map(|(_, key, nanos, g)| {
                // The ground's triangles and the water's: under the water's own surface a piece of open water holds only the latter.
                let tris = g
                    .as_ref()
                    .map_or(0, |g| g.triangles.len() + g.sea.triangles.len());
                let verts = g
                    .as_ref()
                    .map_or(0, |g| g.vertices.len() + g.sea.vertices.len());
                let e = per_rung.entry(key.rung).or_insert((0, 0, 0, 0));
                e.0 += 1;
                e.1 += nanos;
                e.2 = e.2.max(nanos);
                e.3 += u64::from(tris == 0);
                cpu += nanos;
                vertices += verts;
                // `--step-census`: the piece's handover step (its ground vertices' largest radial distance to the coarser
                // surface) and its nearest vertex's distance from the eye.
                if let Some(g) = g.as_ref().filter(|_| step_census) {
                    let ground = (g.skirt_start as usize).min(g.vertices.len());
                    let step = g.morph_m[..ground]
                        .iter()
                        .fold(0.0f32, |m, x| m.max(x.abs()));
                    let near = g.vertices[..ground].iter().fold(f64::MAX, |m, v| {
                        let w = [
                            g.origin_m[0] + f64::from(v[0]) - eye[0],
                            g.origin_m[1] + f64::from(v[1]) - eye[1],
                            g.origin_m[2] + f64::from(v[2]) - eye[2],
                        ];
                        m.min((w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt())
                    });
                    if ground > 0 {
                        steps.push((key.rung, f64::from(step), near, g.vertices.len()));
                    }
                }
                if dump.as_deref() == Some(key_name(key).as_str()) {
                    let path = format!(
                        "{}.dump",
                        dump.as_deref().unwrap_or_default().replace('/', "_")
                    );
                    std::fs::write(&path, format!("{g:#?}")).expect("the dump writes");
                    println!("chunk_bench: {} written", path);
                }
                Built {
                    key,
                    nanos,
                    vertices: verts,
                    triangles: tris,
                    some: g.is_some(),
                    hash: if round + 1 == rounds {
                        hash_of(g.as_ref())
                    } else {
                        0
                    },
                }
            })
            .collect();
        if step_census {
            print_step_census(&steps);
        }
        println!(
            "chunk_bench: round {round}: {} pieces on {threads} workers in {wall:.2} s ({:.0} a second), \
             {:.2} ms a piece of wall, {:.2} ms a piece of THREAD CPU, {vertices} vertices; parents {stats:?}",
            last.len(),
            last.len() as f64 / wall,
            cpu as f64 / last.len().max(1) as f64 / 1e6,
            thread_cpu as f64 / last.len().max(1) as f64 / 1e6,
        );
        let empty_ns: u64 = last
            .iter()
            .filter(|b| b.triangles == 0)
            .map(|b| b.nanos)
            .sum();
        println!(
            "  the empty pieces: {} of {}, {:.1} s of CPU ({:.1} % of it)",
            last.iter().filter(|b| b.triangles == 0).count(),
            last.len(),
            empty_ns as f64 / 1e9,
            100.0 * empty_ns as f64 / cpu.max(1) as f64
        );
        for (rung, (n, sum, max, empty)) in &per_rung {
            println!(
                "  rung {rung:2}: {n:5} pieces, {empty:5} empty, mean {:6.2} ms, worst {:7.2} ms, {:6.2} s of CPU",
                *sum as f64 / *n as f64 / 1e6,
                *max as f64 / 1e6,
                *sum as f64 / 1e9,
            );
        }
    }
    let none = last.iter().filter(|b| !b.some).count();
    println!("chunk_bench: {none} pieces built nothing (a field still waiting)");
    let mut slowest: Vec<&Built> = last.iter().collect();
    slowest.sort_by_key(|b| std::cmp::Reverse(b.nanos));
    for b in slowest.iter().take(8) {
        println!(
            "  slow: {} {:.1} ms, {} vertices, {} triangles",
            key_name(b.key),
            b.nanos as f64 / 1e6,
            b.vertices,
            b.triangles
        );
    }
    if let Some(path) = arg_after(&args, "--hashes") {
        let mut text = String::new();
        for b in &last {
            let _ = writeln!(text, "{} {:016x}", key_name(b.key), b.hash);
        }
        std::fs::write(&path, text).expect("the hashes write");
        println!("chunk_bench: {} hashes written to {path}", last.len());
    }
    if let Some(path) = arg_after(&args, "--compare") {
        let earlier: BTreeMap<String, String> = std::fs::read_to_string(&path)
            .expect("the earlier hashes read")
            .lines()
            .filter_map(|l| l.split_once(' ').map(|(k, h)| (k.to_owned(), h.to_owned())))
            .collect();
        let mut same = 0usize;
        let mut differ = Vec::new();
        let mut absent = 0usize;
        for b in &last {
            match earlier.get(&key_name(b.key)) {
                Some(h) if *h == format!("{:016x}", b.hash) => same += 1,
                Some(_) => differ.push(format!("{} ({} triangles)", key_name(b.key), b.triangles)),
                None => absent += 1,
            }
        }
        println!(
            "chunk_bench: COMPARE against {path}: {same} the same, {} DIFFER, {absent} not in the earlier run",
            differ.len()
        );
        let empty = differ
            .iter()
            .filter(|d| d.ends_with("(0 triangles)"))
            .count();
        println!("chunk_bench: of the differing pieces {empty} are empty");
        for k in differ
            .iter()
            .filter(|d| !d.ends_with("(0 triangles)"))
            .take(40)
        {
            println!("  differs: {k}");
        }
    }
}

/// The shared state of a simulated flight's lane.
#[derive(Default)]
struct SimLane {
    /// The set in force and its number.
    wanted: Option<Arc<vd_client::ladder_view::WantedSet>>,
    /// The set's keys by priority, and how far the builders have taken them.
    order: Vec<ChunkKey>,
    cursor: usize,
    seq: u64,
    resident: std::collections::BTreeSet<ChunkKey>,
    building: std::collections::BTreeSet<ChunkKey>,
    built: u64,
    descents: u64,
    descent_ms: f64,
    stop: bool,
    /// When the flight started (the stand's ground loaded whole first); `None` while it loads.
    flying_since: Option<Instant>,
    /// Per rung since the flight started: pieces built, their build milliseconds, and those no longer wanted when done.
    by_rung: BTreeMap<u8, (u64, f64, u64)>,
}

/// `--sim-flight`: see its comment in `main`.
fn sim_flight(
    body: &Arc<BodyDefinition>,
    cache: &Arc<ArtifactCache>,
    realm: RealmId,
    eye: [f64; 3],
    speed: f64,
    secs: f64,
    threads: usize,
) {
    use std::sync::Mutex;
    let r = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    let up = [eye[0] / r, eye[1] / r, eye[2] / r];
    let axis = if up[0].abs() < 0.5 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t = [
        up[1] * axis[2] - up[2] * axis[1],
        up[2] * axis[0] - up[0] * axis[2],
        up[0] * axis[1] - up[1] * axis[0],
    ];
    let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let dir = [t[0] / tl, t[1] / tl, t[2] / tl];
    let lattice = body.macro_lattice().expect("a lattice");
    let lane = Arc::new((Mutex::new(SimLane::default()), std::sync::Condvar::new()));
    let parents = Arc::new(ParentCache::default());
    parents.set_budget_bytes(PARENT_CACHE_BYTES, threads * PARENTS_PER_CHUNK);
    let eye_at = move |s: f64| {
        let d = speed * s;
        [
            eye[0] + dir[0] * d,
            eye[1] + dir[1] * d,
            eye[2] + dir[2] * d,
        ]
    };
    // The first set, at the stand, before the clock starts: the login's ground.
    {
        let mut view = LadderView::default();
        let w = view.wanted_seen(body, eye, Some(eye), Some(cache.as_ref()));
        parents.set_parenting(realm, Arc::new(vd_client::chunks::parent_slices(&w)));
        let mut l = lane.0.lock().expect("lane");
        l.order = by_priority(&w);
        l.wanted = Some(Arc::new(w));
    }
    std::thread::scope(|scope| {
        // THE DESCENT: one at a time, the eye where the clock puts it.
        {
            let (lane, body, cache, parents) = (
                Arc::clone(&lane),
                Arc::clone(body),
                Arc::clone(cache),
                Arc::clone(&parents),
            );
            scope.spawn(move || {
                let mut view = LadderView::default();
                loop {
                    let flying = lane.0.lock().expect("lane").flying_since;
                    let at = eye_at(flying.map_or(0.0, |t| t.elapsed().as_secs_f64()));
                    let began = Instant::now();
                    let w = Arc::new(view.wanted_seen(&body, at, Some(at), Some(cache.as_ref())));
                    parents.set_parenting(realm, Arc::new(vd_client::chunks::parent_slices(&w)));
                    let ms = began.elapsed().as_secs_f64() * 1e3;
                    let order = by_priority(&w);
                    let (m, cv) = &*lane;
                    let mut l = m.lock().expect("lane");
                    if l.stop {
                        return;
                    }
                    let keep: std::collections::BTreeSet<ChunkKey> =
                        w.keys.iter().copied().collect();
                    l.resident.retain(|k| keep.contains(k));
                    l.wanted = Some(w);
                    l.order = order;
                    l.cursor = 0;
                    l.seq += 1;
                    l.descents += 1;
                    l.descent_ms += ms;
                    cv.notify_all();
                }
            });
        }
        // THE BUILDERS: the highest-priority wanted piece neither resident nor building.
        for _ in 0..threads {
            let (lane, body, cache, parents) = (
                Arc::clone(&lane),
                Arc::clone(body),
                Arc::clone(cache),
                Arc::clone(&parents),
            );
            scope.spawn(move || {
                loop {
                    let key = {
                        let (m, cv) = &*lane;
                        let mut l = m.lock().expect("lane");
                        loop {
                            if l.stop {
                                return;
                            }
                            let mut taken = None;
                            while l.cursor < l.order.len() {
                                let k = l.order[l.cursor];
                                l.cursor += 1;
                                if !l.resident.contains(&k) && !l.building.contains(&k) {
                                    taken = Some(k);
                                    break;
                                }
                            }
                            if let Some(k) = taken {
                                l.building.insert(k);
                                break k;
                            }
                            l = cv.wait(l).expect("lane");
                        }
                    };
                    let view: Arc<ArtifactCache> = if cache.is_rough(&lattice, key) {
                        Arc::new(cache.rough_view())
                    } else if cache.is_coarse(&lattice, key) {
                        Arc::new(cache.coarse_view())
                    } else {
                        Arc::clone(&cache)
                    };
                    let began = Instant::now();
                    let _ = geometry_with(&body, Some(&view), realm, key, &parents);
                    let ms = began.elapsed().as_secs_f64() * 1e3;
                    let (m, _) = &*lane;
                    let mut l = m.lock().expect("lane");
                    l.building.remove(&key);
                    let wanted_now = l.wanted.as_ref().is_some_and(|w| w.keys.contains(&key));
                    if wanted_now {
                        l.resident.insert(key);
                    }
                    l.built += 1;
                    if l.flying_since.is_some() {
                        let row = l.by_rung.entry(key.rung).or_default();
                        row.0 += 1;
                        row.1 += ms;
                        row.2 += u64::from(!wanted_now);
                    }
                }
            });
        }
        // THE LOAD: the stand's ground whole before the flight starts.
        let loading = Instant::now();
        loop {
            std::thread::park_timeout(std::time::Duration::from_millis(100));
            let mut l = lane.0.lock().expect("lane");
            let w = l.wanted.clone().expect("a set");
            if w.keys.iter().all(|k| l.resident.contains(k)) {
                println!(
                    "chunk_bench: the stand loaded in {:.1} s ({} built); the flight starts; parents {:?}",
                    loading.elapsed().as_secs_f64(),
                    l.built,
                    parents.stats()
                );
                l.flying_since = Some(Instant::now());
                l.built = 0;
                l.descents = 0;
                l.descent_ms = 0.0;
                break;
            }
        }
        let start = Instant::now();
        // THE READING: every tenth of a second, the urgent pieces not resident.
        let mut gaps: Vec<(f64, usize, usize, usize)> = Vec::new();
        // Per rung: the urgent pieces missing and the urgent pieces wanted, summed over the readings.
        let mut urgent_by_rung: BTreeMap<u8, (usize, usize)> = BTreeMap::new();
        while start.elapsed().as_secs_f64() < secs {
            std::thread::park_timeout(std::time::Duration::from_millis(100));
            let l = lane.0.lock().expect("lane");
            let w = l.wanted.clone().expect("a set");
            let mut urgent_missing = 0usize;
            for (i, k) in w.keys.iter().enumerate() {
                if w.priority_of(i, *k) >> 30 == 0 {
                    let row = urgent_by_rung.entry(k.rung).or_default();
                    row.1 += 1;
                    if !l.resident.contains(k) {
                        row.0 += 1;
                        urgent_missing += 1;
                    }
                }
            }
            let missing = w.keys.iter().filter(|k| !l.resident.contains(*k)).count();
            gaps.push((
                start.elapsed().as_secs_f64(),
                urgent_missing,
                missing,
                w.keys.len(),
            ));
        }
        let mut l = lane.0.lock().expect("lane");
        l.stop = true;
        lane.1.notify_all();
        let n = gaps.len().max(1) as f64;
        let settled: Vec<&(f64, usize, usize, usize)> =
            gaps.iter().filter(|g| g.0 >= secs * 0.5).collect();
        println!(
            "chunk_bench: SIM FLIGHT {speed} m/s for {secs} s on {threads} builders: {} built ({:.0} a second), {} descents \
             ({:.1} ms mean); the urgent gap mean {:.0}, worst {}, over the second half mean {:.0}; missing mean {:.0} of \
             ~{} wanted",
            l.built,
            l.built as f64 / secs,
            l.descents,
            l.descent_ms / l.descents.max(1) as f64,
            gaps.iter().map(|g| g.1).sum::<usize>() as f64 / n,
            gaps.iter().map(|g| g.1).max().unwrap_or(0),
            settled.iter().map(|g| g.1).sum::<usize>() as f64 / settled.len().max(1) as f64,
            gaps.iter().map(|g| g.2).sum::<usize>() as f64 / n,
            gaps.last().map_or(0, |g| g.3),
        );
        println!(
            "chunk_bench: SIM FLIGHT parents (since the stand loaded) {:?}",
            parents.stats()
        );
        for (rung, (missing, wanted)) in &urgent_by_rung {
            let (built, ms, wasted) = l.by_rung.get(rung).copied().unwrap_or_default();
            println!(
                "  rung {rung:2}: urgent missing {:7.1} of {:7.1} wanted (mean); built {built:6} ({:.1} ms mean), wasted {wasted}",
                *missing as f64 / n,
                *wanted as f64 / n,
                ms / built.max(1) as f64
            );
        }
        for (rung, (built, ms, wasted)) in &l.by_rung {
            if !urgent_by_rung.contains_key(rung) {
                println!(
                    "  rung {rung:2}: no urgent piece; built {built:6} ({:.1} ms mean), wasted {wasted}",
                    ms / (*built).max(1) as f64
                );
            }
        }
        for g in gaps.iter().step_by(20) {
            println!(
                "  t {:5.1} s: urgent missing {:5}, missing {:5} of {:5}",
                g.0, g.1, g.2, g.3
            );
        }
    });
}

/// A set's keys by their build priority (the lower first).
/// `--deliver-flight`: see its comment in `main`.
#[allow(
    clippy::too_many_arguments,
    reason = "a bench mode's knobs, each from its own flag"
)]
fn deliver_flight(
    body: &Arc<BodyDefinition>,
    cache: &Arc<ArtifactCache>,
    eye: [f64; 3],
    speed: f64,
    secs: f64,
    lead_s: f64,
    universe_seed: u64,
    latency_beats: usize,
) {
    use vd_terrain::fine::level::FineLevel;
    // The record's bytes a tile's mean level takes, by fine level (the login's plane census at the walker's stand).
    let bytes_of = |level: u8, k: u8| -> f64 {
        let l1 = [410_000.0, 111_000.0, 26_000.0, 6_700.0, 1_700.0, 480.0];
        let l2 = [324_000.0, 91_000.0, 24_900.0];
        if level == 1 {
            l1[k as usize]
        } else {
            l2[k as usize]
        }
    };
    let budget_per_beat = (80 * 32 * 1024) as f64;
    let beat_s = 0.5;
    let pixel = vd_core::geometry::drawable_theta_min_rad();
    let plain = vd_bins::home_body(universe_seed).expect("the home planet");
    let band = (cache.head.low_m, cache.head.high_m, cache.head.sea_m);
    let r = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    let up = [eye[0] / r, eye[1] / r, eye[2] / r];
    let axis = if up[0].abs() < 0.5 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t = [
        up[1] * axis[2] - up[2] * axis[1],
        up[2] * axis[0] - up[0] * axis[2],
        up[0] * axis[1] - up[1] * axis[0],
    ];
    let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    let dir = [t[0] / tl, t[1] / tl, t[2] / tl];
    let eye_at = |s: f64| {
        let d = speed * s;
        [
            eye[0] + dir[0] * d,
            eye[1] + dir[1] * d,
            eye[2] + dir[2] * d,
        ]
    };
    type Tile = (u8, u8, u32, u32);
    // The needs of the views at `at`: the session's own, then (with a lead) the views ahead one least reach apart, merged
    // as the gateway and the shard merge them.
    let needs_at = |at: [f64; 3], lead: f64| -> Vec<(Tile, u8)> {
        let radial = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt();
        let mut views = vec![at];
        if let Some(step) =
            vd_terrain::artifact::fine_reach_least_of_head(&plain, band, radial, pixel)
        {
            let length = speed * lead;
            if length >= step {
                let count = ((length / step).ceil() as usize).min(8);
                for i in 1..=count {
                    let d = length * i as f64 / count as f64;
                    views.push([at[0] + dir[0] * d, at[1] + dir[1] * d, at[2] + dir[2] * d]);
                }
            }
        }
        // `VD_BENCH_APPEND=1`: each view's needs after the views before it, a tile again only for a finer level than it was
        // named at before (the views ahead never move a need of the session's own view); else the merge (the first place,
        // the finest level).
        let append = std::env::var("VD_BENCH_APPEND").is_ok();
        let mut order: Vec<(Tile, u8)> = Vec::new();
        let mut finest: BTreeMap<Tile, u8> = BTreeMap::new();
        for v in views {
            let rv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let d = [v[0] / rv, v[1] / rv, v[2] / rv];
            for level in FineLevel::ALL {
                for ((f, tx, ty), k) in
                    vd_terrain::artifact::fine_needs_of_head(level, &plain, band, d, rv, pixel)
                {
                    let tile = (level.id(), f, tx, ty);
                    match finest.get(&tile).copied() {
                        None => {
                            finest.insert(tile, k);
                            order.push((tile, k));
                        }
                        Some(was) if k < was => {
                            finest.insert(tile, k);
                            if append {
                                order.push((tile, k));
                            }
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        if append {
            order
        } else {
            order.into_iter().map(|(t, _)| (t, finest[&t])).collect()
        }
    };
    let levels_of = |level: u8| if level == 1 { 6u8 } else { 3u8 };
    // The login's ground: every tile the stand's own view names, held at its level.
    let mut held: BTreeMap<Tile, u8> = needs_at(eye, 0.0).into_iter().collect();
    // What was served and has not landed yet: the gateway's own record runs ahead of the client's.
    let mut served: BTreeMap<Tile, u8> = held.clone();
    let mut in_flight: std::collections::VecDeque<Vec<(Tile, u8)>> =
        std::collections::VecDeque::new();
    let book1 = cache.fine().map(Arc::clone);
    let book2 = cache.finer().map(Arc::clone);
    let mut view = LadderView::default();
    let mut sent_bytes = 0.0;
    let (mut sum_lacking, mut samples, mut sum_rough) = (0usize, 0usize, 0usize);
    let mut t_s = 0.0;
    while t_s <= secs {
        let at = eye_at(t_s);
        let mut budget = budget_per_beat;
        let mut this_beat: Vec<(Tile, u8)> = Vec::new();
        for (tile, need) in needs_at(at, lead_s) {
            let mut h = served.get(&tile).copied().unwrap_or(levels_of(tile.0));
            while (h > need) & (budget > 0.0) {
                let cost = bytes_of(tile.0, h - 1);
                budget -= cost;
                sent_bytes += cost;
                h -= 1;
            }
            served.insert(tile, h);
            this_beat.push((tile, h));
            if budget <= 0.0 {
                break;
            }
        }
        in_flight.push_back(this_beat);
        while in_flight.len() > latency_beats {
            for (tile, h) in in_flight.pop_front().unwrap_or_default() {
                let e = held.entry(tile).or_insert(h);
                *e = (*e).min(h);
            }
        }
        // Once a second: the urgent pieces at this eye whose own tiles have not landed at their level.
        if (t_s * 2.0).round() as i64 % 2 == 0 {
            let w = view.wanted_seen(body, at, Some(at), Some(cache.as_ref()));
            let mut lacking = 0usize;
            let (mut rough, mut coarse) = (0usize, 0usize);
            let mut urgent = 0usize;
            for key in &w.keys {
                if w.class_of(*key) != vd_client::ladder_view::BandClass::Urgent {
                    continue;
                }
                urgent += 1;
                let mut lacks = false;
                let mut lacks_l1 = false;
                for (level, book) in [(1u8, &book1), (2u8, &book2)] {
                    let Some(book) = book else { continue };
                    let (lo, top) = if level == 1 { (7u8, 12u8) } else { (4u8, 6u8) };
                    if key.rung > top {
                        continue;
                    }
                    let k = key.rung.saturating_sub(lo);
                    for tile in book.tiles_of_chunk(key.face, key.rung, key.x, key.y) {
                        let name = (level, tile.face.index(), tile.tx as u32, tile.ty as u32);
                        if held.get(&name).is_none_or(|&h| h > k) {
                            lacks = true;
                            lacks_l1 |= level == 1;
                        }
                    }
                }
                lacking += usize::from(lacks);
                rough += usize::from(lacks_l1);
                coarse += usize::from(lacks & !lacks_l1);
            }
            sum_lacking += lacking;
            samples += 1;
            println!(
                "deliver-flight {speed:.0} m/s lead {lead_s:.0} s: t {t_s:5.1} s, {urgent} urgent, {lacking} of them \
                 lacking their tiles ({rough} a 128 m tile: rough; {coarse} a 16 m tile only), {:.1} MB sent",
                sent_bytes / 1e6
            );
            sum_rough += rough;
        }
        t_s += beat_s;
    }
    println!(
        "deliver-flight {speed:.0} m/s lead {lead_s:.0} s: mean {:.0} urgent pieces lacking their tiles, {:.0} of them a \
         128 m tile (rough), {:.1} MB sent",
        sum_lacking as f64 / samples.max(1) as f64,
        sum_rough as f64 / samples.max(1) as f64,
        sent_bytes / 1e6
    );
}

fn by_priority(w: &vd_client::ladder_view::WantedSet) -> Vec<ChunkKey> {
    let mut keyed: Vec<(u32, ChunkKey)> = w
        .keys
        .iter()
        .enumerate()
        .map(|(i, k)| (w.priority_of(i, *k), *k))
        .collect();
    keyed.sort_unstable();
    keyed.into_iter().map(|(_, k)| k).collect()
}

/// `--curve-census`: see its comment in `main`.
fn curve_census(
    body: &BodyDefinition,
    cache: &Arc<ArtifactCache>,
    eye: [f64; 3],
    wanted: &vd_client::ladder_view::WantedSet,
) {
    use vd_terrain::fine::read::FineZ;
    let Some(book) = cache.finer() else {
        println!("curve census: no 16 m tile held");
        return;
    };
    let level = book.level();
    let rung = level.rung();
    let cell = f64::from(vd_seed::ladder::cell_m(rung));
    let n = body.ladder().cells_per_edge(rung) as i32;
    let side = book.side() as i32;
    let unit = (vd_terrain::units::STEPS_PER_M << vd_terrain::units::LENGTH_BITS) as f64;
    let pixel = vd_client::ladder_view::pixel_rad();
    let r_eye = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    // One tile's numbers: (distance from the eye, steepest step, largest second difference), metres.
    let mut rows: Vec<(f64, f64, f64)> = Vec::new();
    let (mut all_steps, mut windows): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
    for key in book.keys() {
        let (i0, j0) = (key.tx * side, key.ty * side);
        let mut z = vec![f64::NAN; (side * side) as usize];
        let mut whole = true;
        for j in 0..side {
            for i in 0..side {
                match book.z(key.face, rung, rung, i0 + i, j0 + j) {
                    FineZ::Held(g) => z[(j * side + i) as usize] = g.raw() as f64 / unit,
                    _ => whole = false,
                }
            }
        }
        if !whole {
            continue;
        }
        let at = |i: i32, j: i32| z[(j * side + i) as usize];
        for j in 0..side {
            for i in 0..side - 1 {
                all_steps.push(((at(i + 1, j) - at(i, j)).abs() / cell) as f32);
            }
        }
        // Windows of a rung-2 piece's span (62 cells of 4 m = 15.5 points): each window's steepest step.
        let w = 16;
        for wj in (0..side - w).step_by(w as usize) {
            for wi in (0..side - w).step_by(w as usize) {
                let mut m = 0.0f64;
                for j in wj..wj + w {
                    for i in wi..wi + w {
                        m = m
                            .max((at(i + 1, j) - at(i, j)).abs())
                            .max((at(i, j + 1) - at(i, j)).abs());
                    }
                }
                windows.push((m / cell) as f32);
            }
        }
        let (mut step, mut second) = (0.0f64, 0.0f64);
        for j in 0..side {
            for i in 0..side {
                if i + 1 < side {
                    step = step.max((at(i + 1, j) - at(i, j)).abs());
                }
                if j + 1 < side {
                    step = step.max((at(i, j + 1) - at(i, j)).abs());
                }
                if i > 0 && i + 1 < side {
                    second = second.max((at(i + 1, j) - 2.0 * at(i, j) + at(i - 1, j)).abs());
                }
                if j > 0 && j + 1 < side {
                    second = second.max((at(i, j + 1) - 2.0 * at(i, j) + at(i, j - 1)).abs());
                }
            }
        }
        let mid = |c: i32| vd_seed::ladder::face_param(c, n as u32);
        let d = vd_seed::bend::direction(key.face, mid(i0 + side / 2), mid(j0 + side / 2));
        let r = body.radius_m();
        let dist = ((d[0] * r - eye[0]).powi(2)
            + (d[1] * r - eye[1]).powi(2)
            + (d[2] * r - eye[2]).powi(2))
        .sqrt();
        rows.push((dist, step / cell, second));
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    // B89's rule on a tile's own numbers: the curve's slope 1.5 × its steepest step, its bend three second differences
    // over the cell squared, a triangle's miss the smaller of the bend's and the slope's.
    let step_of = |slope: f64, bend: f64, rung: u8| {
        let miss = |d: f64| (bend * d * d / 2.0).min(slope * d * std::f64::consts::FRAC_1_SQRT_2);
        let d = f64::from(vd_seed::ladder::cell_m(rung));
        miss(d) + miss(2.0 * d)
    };
    let tier = |r: u8| f64::from(vd_seed::ladder::cell_m(r)) / pixel;
    let switch = |step: f64, r: u8| (step / (2.0 * pixel)).min(tier(r));
    println!(
        "curve census: {} whole 16 m tiles of {} held (eye {:.0} m from the centre, a tile {:.0} m)",
        rows.len(),
        book.len(),
        r_eye,
        cell * f64::from(side)
    );
    for r in 0..4u8 {
        let global = switch(vd_client::ladder_view::curve_step_m(level, r), r);
        let mut own: Vec<f64> = rows
            .iter()
            .filter(|t| t.0 < 2.0 * tier(r))
            .map(|t| switch(step_of(1.5 * t.1, 3.0 * t.2 / (cell * cell), r), r))
            .collect();
        own.sort_by(f64::total_cmp);
        let q = |f: f64| {
            own.get(((own.len() as f64 - 1.0) * f) as usize)
                .copied()
                .unwrap_or(0.0)
        };
        println!(
            "  rung {r}: the tier {:>7.0} m, the planet-wide bound {:>7.0} m; tiles' own (within {:.0} m, {}): \
             median {:>6.0}, 90 % {:>6.0}, max {:>6.0} m",
            tier(r),
            global,
            2.0 * tier(r),
            own.len(),
            q(0.5),
            q(0.9),
            q(1.0)
        );
    }
    let steps: Vec<f64> = rows.iter().map(|t| t.1).collect();
    let seconds: Vec<f64> = rows.iter().map(|t| t.2).collect();
    let pct = |v: &[f64], f: f64| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v.get(((v.len() as f64 - 1.0) * f) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    println!(
        "  steepest step a tile (slope): median {:.3}, 90 % {:.3}, max {:.3} (the bound's 1.05/1.5 = {:.3}); largest second \
         difference: median {:.2} m, 90 % {:.2} m, max {:.2} m (the bound's {:.2} m)",
        pct(&steps, 0.5),
        pct(&steps, 0.9),
        pct(&steps, 1.0),
        vd_terrain::body::TAN_REPOSE,
        pct(&seconds, 0.5),
        pct(&seconds, 0.9),
        pct(&seconds, 1.0),
        2.0 * vd_terrain::body::TAN_REPOSE * cell
    );
    for (name, v) in [
        ("every 16 m step", &mut all_steps),
        ("each 256 m window's steepest", &mut windows),
    ] {
        v.sort_by(f32::total_cmp);
        let q = |f: f64| v[((v.len() as f64 - 1.0) * f) as usize];
        let over = v
            .iter()
            .filter(|x| **x > vd_terrain::body::TAN_REPOSE as f32)
            .count();
        println!(
            "  {name} ({}): median {:.3}, 90 % {:.3}, 99 % {:.3}, 99.9 % {:.3}; over tan 35°: {:.2} %",
            v.len(),
            q(0.5),
            q(0.9),
            q(0.99),
            q(0.999),
            100.0 * over as f64 / v.len() as f64
        );
    }
    let per_rung: BTreeMap<u8, usize> = wanted.keys.iter().fold(BTreeMap::new(), |mut m, k| {
        *m.entry(k.rung).or_insert(0) += 1;
        m
    });
    println!("  the stand's wanted pieces per rung: {per_rung:?}");
}

/// `--step-census`: per rung, the pieces' handover steps and how many stand nearer than the distance where their own step
/// falls under the ladder's tolerance (one coarser cell = two pixels: `step / (2 · pixel)`, ruling T7's floor).
/// `--fine-census`: for each fine level, the tiles the one need rule (`fine_needs_of_head`, the gateway's call) names at
/// the eye by their named level, against the level the recording's book holds them from and the bytes they took.
/// A column's drawn pieces, their base meshes, and the milliseconds each took.
type BuiltColumn = (
    Vec<ChunkGeometry>,
    Vec<vd_client::relief::BaseMesh>,
    f64,
    f64,
);

/// ★ THE MATERIAL MAP'S REPLAY (2026-11-04, the walker's login-to-login difference): the recording's parts handed to the
/// client's receiver in their order, and after every `every` parts the material map of the rung-0 footprint under the eye
/// (`vd_client::substance::material_map`, a fresh node book each time, the realm's words stated as the lane states them) —
/// how many of its texels' rock and cover kinds differ from the map of the whole recording.
fn material_replay(path: &str, eye: [f64; 3], every: usize, body: &BodyDefinition, realm: RealmId) {
    use vd_client::substance::{NodeBook, material_map};
    let parts = read_parts(path);
    let universe_seed = vd_bins::DEV.universe_seed;
    let charter = vd_bins::body_charter(
        universe_seed,
        &std::collections::BTreeSet::from([vd_core::worldgen::HOME_SYSTEM]),
        &std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]),
        realm,
    )
    .expect("a charter");
    let words = vd_terrain::substance::SubstanceWords {
        age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
        ..vd_terrain::substance::SubstanceWords::of(&vd_client::surface::charter_words(&charter))
    };
    let dir = vd_core::glam::DVec3::from_array(eye).normalize().to_array();
    let face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    let n = body.ladder().cells_per_edge(0);
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let cell = |p: f64| {
        ((((vd_seed::bend::unbend(p) + 1.0) * f64::from(n) - 1.0) / 2.0).floor() as i32)
            .div_euclid(edge)
    };
    let footprint = (face, 0u8, cell(t), cell(s));
    let map_at = |count: usize| {
        let mut rx = ArtifactReceiver::default();
        for part in &parts[..count] {
            let msg: BulkMsg = postcard::from_bytes(part).expect("a bulk message");
            let _ = rx.accept(msg);
        }
        let cache = rx.book().get(realm).cloned()?;
        let wet = body.with_sea_m(cache.head.sea());
        let banded = wet
            .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
            .unwrap_or(wet);
        let book = NodeBook::default();
        book.set_words(realm, words);
        Some(material_map(&banded, Some(&cache), realm, &book, footprint))
    };
    let whole = map_at(parts.len()).expect("the whole recording holds the realm");
    println!(
        "material replay: footprint {footprint:?}, {} parts; the whole recording's kinds {:?}",
        parts.len(),
        whole
            .c
            .iter()
            .map(|c| (c[1], c[2]))
            .collect::<std::collections::BTreeSet<_>>()
    );
    let mut count = every;
    while count < parts.len() {
        match map_at(count) {
            None => println!("  after {count:6} parts: no artifact yet"),
            Some(m) => {
                let differ =
                    m.c.iter()
                        .zip(&whole.c)
                        .filter(|(a, b)| (a[1], a[2]) != (b[1], b[2]))
                        .count();
                let shares = m.c.iter().zip(&whole.c).filter(|(a, b)| a != b).count();
                println!(
                    "  after {count:6} parts: {differ} of {} texels' kinds differ from the whole's, {shares} texels' words",
                    m.c.len()
                );
            }
        }
        count += every;
    }
}

/// The window's render pixel, radians (the design §1: 2 560 × 1 440 at 0.67, Bevy's 45°).
const RELIEF_THETA: f64 = 0.859e-3;

/// The base map's samples a cell (the design §2.3: a vertex-centred lattice of an eighth of a cell).
const BASE_PER_CELL: i32 = 8;

/// ★ R1, THE RELIEF'S CENSUS (the near-eye relief design §8, `docs/investigation/2026-11-03/near_eye_displacement_design.md`):
/// for every rung-0 piece the descent wants within the farthest material's reach of the eye — the piece's drawn mesh
/// (`ParentMesh` at its own key, the radial hit the morph reads) and its BASE MAP (the radial hit at every point of an
/// eighth-cell lattice), each timed; the base map's worst deviation from the mesh BETWEEN its samples (the centre of every
/// eighth-cell square, read bilinearly against the mesh's own hit), over the piece and on the reach's ring; and for each
/// ground material of R0's `relief.json`, as if the whole ground were that material, the relief's nodes and vertices
/// (`vd_client::relief::select`, the eye's height over the drawn ground).
fn relief_census(
    body: &BodyDefinition,
    cache: &Arc<ArtifactCache>,
    realm: RealmId,
    eye: [f64; 3],
    wanted: &vd_client::ladder_view::WantedSet,
    path: &str,
) {
    use vd_client::relief::{LayerRelief, NODE_QUADS, level_for, select};
    use vd_core::glam::DVec3;
    let text = std::fs::read_to_string(path).expect("relief.json");
    let rows: Vec<serde_json::Value> = serde_json::from_str(&text).expect("R0's list");
    let layers: Vec<(String, f64, LayerRelief)> = rows
        .iter()
        .filter(|r| !r["kind"].as_str().unwrap_or("").starts_with("macro_"))
        .map(|r| {
            (
                r["kind"].as_str().unwrap_or("?").to_string(),
                r["real_size_m"].as_f64().unwrap_or(0.0),
                serde_json::from_value(r["relief"].clone()).expect("a relief"),
            )
        })
        .collect();
    let reach_max = layers
        .iter()
        .map(|(_, _, l)| l.reach_m(RELIEF_THETA))
        .fold(0.0, f64::max);
    let ladder = body.ladder();
    let n = ladder.cells_per_edge(0);
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let eye_v = DVec3::from_array(eye);
    let eye_dir = eye_v.normalize();
    let face = vd_seed::bend::face_of(eye_dir.to_array());
    let (t, s) = vd_seed::bend::face_coords(face, eye_dir.to_array());
    // The eye's continuous cell-centre coordinates on its face (a cell's centre at its integer index).
    let to_cells = |p: f64| ((vd_seed::bend::unbend(p) + 1.0) * f64::from(n) - 1.0) / 2.0;
    let (eye_a, eye_b) = (to_cells(t), to_cells(s));
    let dir_at = |key: ChunkKey, a: f64, b: f64| {
        let ga = f64::from(key.x * edge) + a;
        let gb = f64::from(key.y * edge) + b;
        let pa = (2.0 * ga + 1.0) / f64::from(n) - 1.0;
        let pb = (2.0 * gb + 1.0) / f64::from(n) - 1.0;
        DVec3::from_array(vd_seed::bend::direction(key.face, pa, pb))
    };
    // Every rung-0 column the descent wants within the reach, with all of its radial keys.
    let reach_cells = reach_max / f64::from(vd_seed::ladder::cell_m(0));
    let mut columns: BTreeMap<(i32, i32), Vec<ChunkKey>> = BTreeMap::new();
    // Every rung-0 column on the eye's face, for the neighbours a piece's edge reads.
    let mut by_column: BTreeMap<(i32, i32), Vec<ChunkKey>> = BTreeMap::new();
    let mut other_face = 0;
    for k in wanted.keys.iter().filter(|k| k.rung == 0) {
        if k.face != face {
            other_face += 1;
            continue;
        }
        by_column.entry((k.x, k.y)).or_default().push(*k);
        let (la, lb) = (eye_a - f64::from(k.x * edge), eye_b - f64::from(k.y * edge));
        let out = |l: f64| (l + reach_cells < 0.0) || (l - reach_cells > f64::from(edge));
        if out(la) || out(lb) {
            continue;
        }
        columns.entry((k.x, k.y)).or_default().push(*k);
    }
    println!(
        "relief census: eye on face {face:?} at cells ({eye_a:.2}, {eye_b:.2}); the farthest reach {reach_max:.1} m; \
         {} rung-0 columns in it ({other_face} rung-0 keys on other faces not counted)",
        columns.len()
    );
    let parents = vd_client::chunks::ParentCache::default();
    let side = edge * BASE_PER_CELL + 1;
    // The drawn pieces and their base meshes of every column the census reads (its own and its eight neighbours'),
    // built once, with each column's build time.
    let mut built: BTreeMap<(i32, i32), BuiltColumn> = BTreeMap::new();
    for (cx, cy) in columns.keys() {
        for dx in -1..=1 {
            for dy in -1..=1 {
                let c = (cx + dx, cy + dy);
                let Some(keys) = by_column.get(&c) else {
                    continue;
                };
                if built.contains_key(&c) {
                    continue;
                }
                let t0 = Instant::now();
                let drawn: Vec<ChunkGeometry> = keys
                    .iter()
                    .filter_map(|k| geometry_with(body, Some(cache.as_ref()), realm, *k, &parents))
                    .collect();
                let build_ms = t0.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let meshes = drawn
                    .iter()
                    .filter_map(vd_client::relief::BaseMesh::of)
                    .collect();
                built.insert(
                    c,
                    (drawn, meshes, build_ms, t0.elapsed().as_secs_f64() * 1e3),
                );
            }
        }
    }
    // Per material: (nodes, vertices, starved) over the pieces.
    let mut totals = vec![(0usize, 0usize, 0u32); layers.len()];
    let mut eye_height: Option<f64> = None;
    for ((cx, cy), keys) in &columns {
        // The DRAWN pieces of the column (the client's own builder), their ground bucketed as the relief's base reads it.
        let (drawn, _, build_ms, mesh_ms) = &built[&(*cx, *cy)];
        let key = keys[0];
        // Every base mesh a sample of this piece may meet: its own column's and its neighbours', each with the offset
        // of its lattice (a piece's last cells are covered by the neighbour's triangles past its last vertex).
        let around: Vec<(i32, i32, &vd_client::relief::BaseMesh)> = (-1..=1)
            .flat_map(|dx| (-1..=1).map(move |dy| (dx, dy)))
            .filter_map(|(dx, dy)| built.get(&(cx + dx, cy + dy)).map(|b| (dx, dy, &b.1)))
            .flat_map(|(dx, dy, ms)| ms.iter().map(move |m| (dx * edge, dy * edge, m)))
            .collect();
        let crossings_at = |a: f64, b: f64| -> Vec<f64> {
            let d = dir_at(key, a, b);
            around
                .iter()
                .flat_map(|(ox, oy, m)| {
                    m.crossings_m(
                        (a - f64::from(*ox)).floor() as i32,
                        (b - f64::from(*oy)).floor() as i32,
                        d,
                    )
                })
                .collect()
        };
        // The lattice-to-direction mapping checked against the drawn vertices' own directions (metres sideways).
        let mut map_err = 0.0f64;
        for g in drawn {
            for (v, uv) in g
                .vertices
                .iter()
                .zip(&g.detail_uv)
                .take(g.skirt_start as usize)
            {
                let p = DVec3::from_array(g.origin_m)
                    + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
                let (a, b) = (
                    (f64::from(uv[0]) - 256.0) / 256.0,
                    (f64::from(uv[1]) - 256.0) / 256.0,
                );
                let d = dir_at(key, a, b);
                map_err = map_err.max((p - d * p.dot(d)).length());
            }
        }
        println!(
            "    the lattice's directions against the drawn vertices: {map_err:.3} m sideways at most"
        );
        // ★ THE BASE IS THE OUTERMOST CROSSING (R1): today's ground is a height field with sealed caves under it, and a
        // cave whose roof lies in the next radial key keeps its floor drawn under the ground (`sealed_hollows`, "errs only
        // toward drawing … hidden") — so the ground the eye sees is the sky-facing crossing farthest out.
        let hit = |a: f64, b: f64, _near: f64| -> Option<f64> {
            crossings_at(a, b).into_iter().max_by(f64::total_cmp)
        };
        // The eye's height over this column's ground, once, where the eye stands inside it.
        let (la, lb) = (eye_a - f64::from(cx * edge), eye_b - f64::from(cy * edge));
        if (0.0..f64::from(edge)).contains(&la) && (0.0..f64::from(edge)).contains(&lb) {
            eye_height = hit(la, lb, eye_v.length()).map(|g| eye_v.length() - g);
        }
        let t1 = Instant::now();
        // ★ THE LIBRARY'S OWN BUILDER (`vd_client::relief::base_map`), the radii back from its heights.
        let origin = DVec3::from_array(drawn[0].origin_m);
        let around_meshes: Vec<(i32, i32, &vd_client::relief::BaseMesh)> =
            around.iter().map(|(x, y, m)| (*x, *y, *m)).collect();
        let map = vd_client::relief::base_map(
            &around_meshes,
            &|a, b| vd_client::relief::lattice_dir(face, n, (*cx, *cy), edge, (a, b)),
            origin,
            edge,
        );
        let base: Vec<f64> = map
            .heights
            .iter()
            .map(|h| map.reference_m + f64::from(*h))
            .collect();
        let base_ms = t1.elapsed().as_secs_f64() * 1e3;
        let missing = map.missing as usize;
        let reread = map.reread;
        // The samples over a hidden cave floor (the radial meets the drawn ground more than once), counted.
        let t2 = Instant::now();
        // A column's keys overlap by their halo, so the same ground answers from two of them: the crossings are merged.
        let crossings = |a: f64, b: f64| -> Vec<f64> {
            let mut all = crossings_at(a, b);
            all.sort_by(f64::total_cmp);
            all.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
            all
        };
        let mut multis = 0usize;
        for j in 0..side {
            for i in 0..side {
                let (a, b) = (
                    (f64::from(i) / f64::from(BASE_PER_CELL)).min(f64::from(edge) - 1e-9),
                    (f64::from(j) / f64::from(BASE_PER_CELL)).min(f64::from(edge) - 1e-9),
                );
                multis += usize::from(crossings(a, b).len() > 1);
            }
        }
        let multi_ms = t2.elapsed().as_secs_f64() * 1e3;
        // Where the misses stand: on the piece's border lines, or inside.
        let border = |i: i32| i == 0 || i == side - 1;
        let missing_border = (0..side * side)
            .filter(|k| base[*k as usize].is_nan() && (border(k % side) || border(k / side)))
            .count();
        // The deviation between samples: each eighth-cell square's centre, bilinear against the mesh.
        let mut worst = 0.0f64;
        let mut ring_worst = 0.0f64;
        let mut devs: Vec<f64> = Vec::new();
        for j in 0..side - 1 {
            for i in 0..side - 1 {
                let c = [
                    base[(j * side + i) as usize],
                    base[(j * side + i + 1) as usize],
                    base[((j + 1) * side + i) as usize],
                    base[((j + 1) * side + i + 1) as usize],
                ];
                if c.iter().any(|h| h.is_nan()) {
                    continue;
                }
                let (a, b) = (
                    (f64::from(i) + 0.5) / f64::from(BASE_PER_CELL),
                    (f64::from(j) + 0.5) / f64::from(BASE_PER_CELL),
                );
                let Some(h) = hit(a, b, 0.0) else { continue };
                let dev = (0.25 * (c[0] + c[1] + c[2] + c[3]) - h).abs();
                worst = worst.max(dev);
                devs.push(dev);
                let dist = (dir_at(key, a, b) * h - eye_v).length();
                if (dist - 22.9).abs() < 1.0 {
                    ring_worst = ring_worst.max(dev);
                }
            }
        }
        devs.sort_by(f64::total_cmp);
        let outliers = devs.iter().filter(|d| **d > 0.01).count();
        let pct = |q: f64| {
            devs.get(((devs.len() as f64 - 1.0) * q) as usize)
                .copied()
                .unwrap_or(0.0)
        };
        println!(
            "  piece ({cx}, {cy}) {} keys: drawn {build_ms:.0} ms, base mesh {mesh_ms:.1} ms, base map {side}² in {base_ms:.0} ms ({missing} missed, \
             {missing_border} of them on its border lines, {reread} read again a hair aside), crossings in {multi_ms:.0} ms ({multis} samples over a hidden cave floor); \
             {outliers} squares off by over a centimetre; deviation between samples (the outermost ground) median {:.2} mm, 99.9 % {:.2} mm, worst {:.2} mm, on the rock face's 23 m \
             ring {:.2} mm",
            keys.len(),
            pct(0.5) * 1e3,
            pct(0.999) * 1e3,
            worst * 1e3,
            ring_worst * 1e3
        );
        let height = eye_height.unwrap_or(1.7);
        for (li, (_, size, l)) in layers.iter().enumerate() {
            let reach = l.reach_m(RELIEF_THETA);
            let level_at =
                |d: f64| (d < reach).then(|| level_for(l.spacing_m(*size, RELIEF_THETA, d), 1.0));
            let sel = select([la, lb], height, 1.0, f64::from(edge), &level_at);
            totals[li].0 += sel.nodes.len();
            totals[li].1 += sel.nodes.len() * ((NODE_QUADS + 1) * (NODE_QUADS + 1)) as usize;
            totals[li].2 += sel.starved;
        }
    }
    println!(
        "relief census: the eye {:.2} m over its ground; per material (as if the whole ground were it), θ {RELIEF_THETA} rad:",
        eye_height.unwrap_or(f64::NAN)
    );
    for ((kind, size, l), (nodes, vertices, starved)) in layers.iter().zip(&totals) {
        let finest = (0..=vd_client::relief::MAX_LEVEL)
            .find(|k| {
                let d = eye_height.unwrap_or(1.7);
                level_for(l.spacing_m(*size, RELIEF_THETA, d), 1.0) <= *k
            })
            .unwrap_or(vd_client::relief::MAX_LEVEL);
        println!(
            "  {kind:22} reach {:5.1} m, spacing at the feet {:.1} mm (level {finest}), at 5 m {:.1} mm, at 10 m {:.1} mm: \
             {nodes} nodes, {vertices} vertices in the circle, {starved} starved",
            l.reach_m(RELIEF_THETA),
            l.spacing_m(*size, RELIEF_THETA, eye_height.unwrap_or(1.7)) * 1e3,
            l.spacing_m(*size, RELIEF_THETA, 5.0) * 1e3,
            l.spacing_m(*size, RELIEF_THETA, 10.0) * 1e3,
        );
    }
}

fn fine_census(
    cache: &ArtifactCache,
    eye: [f64; 3],
    universe_seed: u64,
    fine_bytes: &BTreeMap<(u8, u8, u32, u32), (u64, u32)>,
) {
    use vd_terrain::fine::level::FineLevel;
    let radial = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    let dir = [eye[0] / radial, eye[1] / radial, eye[2] / radial];
    let plain = vd_bins::home_body(universe_seed).expect("the home planet");
    for level in FineLevel::ALL {
        let book = match level {
            FineLevel::L1 => cache.fine(),
            FineLevel::L2 => cache.finer(),
        };
        let needs: BTreeMap<(u8, u32, u32), u8> = vd_terrain::artifact::fine_needs_of_head(
            level,
            &plain,
            (cache.head.low_m, cache.head.high_m, cache.head.sea_m),
            dir,
            radial,
            vd_core::geometry::drawable_theta_min_rad(),
        )
        .into_iter()
        .collect();
        // (named level, held from) → (tiles, bytes, parts)
        type Row = (usize, u64, u32);
        let mut rows: BTreeMap<(Option<u8>, Option<u32>), Row> = BTreeMap::new();
        let mut keys: std::collections::BTreeSet<(u8, u32, u32)> = needs.keys().copied().collect();
        keys.extend(
            fine_bytes
                .keys()
                .filter(|k| k.0 == level.id())
                .map(|k| (k.1, k.2, k.3)),
        );
        for k in keys {
            let held = book.and_then(|b| {
                b.held_from(vd_terrain::fine::l1::TileKey {
                    face: vd_seed::bend::Face::from_index(k.0).expect("a face"),
                    tx: k.1 as i32,
                    ty: k.2 as i32,
                })
            });
            let (bytes, parts) = fine_bytes
                .get(&(level.id(), k.0, k.1, k.2))
                .copied()
                .unwrap_or((0, 0));
            let row = rows
                .entry((needs.get(&k).copied(), held))
                .or_insert((0, 0, 0));
            row.0 += 1;
            row.1 += bytes;
            row.2 += parts;
        }
        println!(
            "fine census {level:?}: {} tiles named; (named level, held from) → (tiles, MB, parts):",
            needs.len()
        );
        for ((named, held), (n, bytes, parts)) in rows {
            println!(
                "  named {named:?} held {held:?}: {n} tiles, {:.2} MB, {parts} parts",
                bytes as f64 / 1e6
            );
        }
    }
}

fn print_step_census(steps: &[(u8, f64, f64, usize)]) {
    let pixel = vd_client::ladder_view::pixel_rad();
    let mut rungs: BTreeMap<u8, Vec<(f64, f64, usize)>> = BTreeMap::new();
    for &(r, s, d, v) in steps {
        rungs.entry(r).or_default().push((s, d, v));
    }
    let (mut all, mut kept, mut all_v, mut kept_v) = (0usize, 0usize, 0usize, 0usize);
    println!(
        "step census: rung, pieces, step median / 90 % / max (m), the tier switch, pieces (vertices) nearer than their own step's switch"
    );
    for (r, mut v) in rungs {
        let tier = f64::from(vd_seed::ladder::cell_m(r)) / pixel;
        let need: Vec<(f64, f64, usize)> = v
            .iter()
            .filter(|(s, d, _)| *d < (s / (2.0 * pixel)).min(tier))
            .copied()
            .collect();
        let nv: usize = need.iter().map(|x| x.2).sum();
        let tv: usize = v.iter().map(|x| x.2).sum();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let q = |f: f64| v[((v.len() as f64 - 1.0) * f) as usize].0;
        println!(
            "  rung {r:>2}: {:>5} pieces, step {:>7.2} / {:>7.2} / {:>8.2} m, tier {:>8.0} m: {:>5} ({:>9} of {:>9} vertices)",
            v.len(),
            q(0.5),
            q(0.9),
            q(1.0),
            tier,
            need.len(),
            nv,
            tv
        );
        all += v.len();
        kept += need.len();
        all_v += tv;
        kept_v += nv;
    }
    println!(
        "  in all: {kept} of {all} pieces, {kept_v} of {all_v} vertices stand nearer than their own step's switch"
    );
}

/// ★ THE BENCH'S SEASON (ruling B157): the waves' wind at the north's spring equinox on the realm's climate record (the window
/// reads its season off the drawn sky; the bench draws none).
fn bench_season(cache: &vd_client::artifact_book::ArtifactCache) -> Option<i64> {
    cache
        .wind()
        .map(|w| vd_client::season::season_step(0.0, w.seasons))
}

/// ★ THE SEA BY RUNG (`--sea-rungs`): the built sheets' vertices binned by node, each rung's means a bin, and the shared bins
/// of each pair of rungs compared (the median and the quartiles of the finer rung's depth over the coarser's, and the slope
/// variances' and winds' ratios).
fn sea_rungs(built: &[(usize, ChunkKey, u64, Option<ChunkGeometry>)], edge: u32) {
    use vd_seed::bend::{face_coords, face_of, unbend};
    // (rung, face, i, j) -> (sum depth, sum variance, sum wind speed, count, deep count)
    let mut bins: BTreeMap<(u8, u8, i32, i32), (f64, f64, f64, usize, usize)> = BTreeMap::new();
    for (_, key, _, g) in built {
        let Some(g) = g else { continue };
        let sea = &g.sea;
        for (k, r) in sea.radials.iter().enumerate() {
            let d = [f64::from(r[0]), f64::from(r[1]), f64::from(r[2])];
            let face = face_of(d);
            let (t, s) = face_coords(face, d);
            let at = |x: f64| (((unbend(x) + 1.0) / 2.0) * f64::from(edge)).floor() as i32;
            let depth = f64::from(sea.depth_m.get(k).map_or(0.0, |v| v[0]));
            let var = f64::from(sea.slope_var.get(k).copied().unwrap_or(0.0));
            let w = sea.wind.get(k).map_or(0.0, |w| f64::from(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt());
            let e = bins.entry((key.rung, face.index(), at(t), at(s))).or_default();
            e.0 += depth;
            e.1 += var;
            e.2 += w;
            e.3 += 1;
            e.4 += usize::from(depth > 200.0);
        }
    }
    let rungs: std::collections::BTreeSet<u8> = bins.keys().map(|k| k.0).collect();
    for &r in &rungs {
        let n: usize = bins.iter().filter(|(k, _)| k.0 == r).map(|(_, v)| v.3).sum();
        let d: f64 = bins.iter().filter(|(k, _)| k.0 == r).map(|(_, v)| v.0).sum();
        println!("SEA rung {r}: {n} sheet vertices, mean depth {:.1} m", d / n.max(1) as f64);
    }
    let q = |mut v: Vec<f64>, p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    for &r in &rungs {
        let f = r.saturating_sub(1);
        if !rungs.contains(&f) || f == r {
            continue;
        }
        let (mut dr, mut vr, mut wr, mut shallow) = (Vec::new(), Vec::new(), Vec::new(), (0usize, 0usize));
        for (k, c) in bins.iter().filter(|(k, _)| k.0 == r) {
            let Some(fine) = bins.get(&(f, k.1, k.2, k.3)) else { continue };
            let (cd, fd) = (c.0 / c.3 as f64, fine.0 / fine.3 as f64);
            if fd > 1.0 {
                dr.push(cd / fd);
            }
            if fine.1 > 0.0 {
                vr.push((c.1 / c.3 as f64) / (fine.1 / fine.3 as f64));
            }
            if fine.2 > 0.0 {
                wr.push((c.2 / c.3 as f64) / (fine.2 / fine.3 as f64));
            }
            shallow.0 += usize::from(cd < 50.0 && fd > 200.0);
            shallow.1 += 1;
        }
        println!(
            "SEA rung {r} over rung {f}: {} shared bins; depth ratio p25 {:.3} median {:.3} p75 {:.3}; slope variance ratio median {:.3}; wind ratio median {:.3}; bins under 50 m at rung {r} but over 200 m at rung {f}: {}",
            shallow.1,
            q(dr.clone(), 0.25),
            q(dr.clone(), 0.5),
            q(dr, 0.75),
            q(vr, 0.5),
            q(wr, 0.5),
            shallow.0
        );
    }
}
