//! ★ THE WATER A CLIENT READS round a stand, offline: the client's book built from a world file and the fine records a
//! player's disk cache kept (the very records the gateway served it), then each 16 m cell of a square round the stand read
//! as the drawing reads it (`ZField::fine_water`): standing water (a level), a narrower river's share (a tint), or dry — with
//! the counts, the runs of standing cells along the rows, and a map (`<out>.png`: standing water blue, river shares cyan by
//! their share, dry ground grey by height).
//!
//! `cargo run --release -p vd-bins --example water_probe -- WORLD.art CACHE_DIR x,y,z HALF_KM OUT`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading maps a square in floats; never the game's path"
)]

use vd_terrain::fine::read::FineWater;
use vd_wire::channels::BulkMsg;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let artifact = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    let cache_root = std::path::Path::new(&args[1]);
    let p: Vec<f64> = args[2]
        .split(',')
        .map(|v| v.parse().expect("a coordinate"))
        .collect();
    let half_km: f64 = args[3].parse().expect("km");
    let out = &args[4];
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let realm = vd_core::pose::RealmId::Planet(body.seed());
    let drawn = artifact.drawn_range_m(&lattice);
    let mut rx = vd_client::artifact_book::ArtifactReceiver::default();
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
        wind_parts: 0,
        records: false,
    });
    for (k, level) in artifact.pyramid.iter().enumerate().rev() {
        rx.accept(BulkMsg::ArtifactPyramid {
            realm,
            level: k as u32 + 1,
            part: 0,
            parts: 1,
            z_m: level.clone(),
            water_m: artifact.pyramid_water.get(k).cloned().unwrap_or_default(),
        });
    }
    for face in vd_seed::bend::Face::ALL {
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
    // The stand's node, and the fine records of the tiles round it (`fine-{level}-{face}-{tx}-{ty}-{first}.rec`).
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let dir = vd_core::glam::DVec3::new(p[0] / len, p[1] / len, p[2] / len);
    let node = vd_bins::drainage_gates::node_under(&lattice, dir);
    let (face, ni, nj) = lattice.split(node);
    // A rung's cell at the stand's node's centre (the lattice is bent: the face's raw coordinates are not its cells).
    let centre = |r: u8| {
        let per = body.ladder().cells_per_edge(r) as i32 / lattice.edge as i32;
        (ni * per + per / 2, nj * per + per / 2)
    };
    // The fine records the square reads: the field names each tile it lacks (`Missing(key)`); every level's record of
    // those tiles is fed from the cache, and the square read again until nothing more is named.
    let records: Vec<(String, std::path::PathBuf)> = std::fs::read_dir(cache_root)
        .expect("the cache reads")
        .flatten()
        .filter(|d| d.path().is_dir())
        .flat_map(|d| {
            std::fs::read_dir(d.path())
                .expect("a cache directory")
                .flatten()
        })
        .map(|f| (f.file_name().into_string().unwrap_or_default(), f.path()))
        .filter(|(n, _)| n.starts_with("fine-") && n.ends_with(".rec"))
        .collect();
    let mut fed = 0usize;
    let mut asked = std::collections::BTreeSet::new();
    // Round 0: the tiles an eye at the stand reads, by the client's own call (`disk_cache::needs_of`).
    let eye = vd_client::artifact_book::FineEye {
        realm,
        digest: artifact.digest(),
        body: std::sync::Arc::new(body.clone()),
        band: (drawn.0, drawn.1, artifact.sea_m),
        eyes: vec![[p[0], p[1], p[2]]],
    };
    let seeds: std::collections::BTreeSet<(u8, i32, i32)> = vd_bins::disk_cache::needs_of(&eye)
        .iter()
        .map(|&((_, f, tx, ty), _)| (f, tx as i32, ty as i32))
        .collect();
    let mut first_round: Vec<(u8, i32, i32)> = seeds.into_iter().collect();
    for _round in 0..5 {
        if !first_round.is_empty() {
            let new = std::mem::take(&mut first_round);
            asked.extend(new.iter().copied());
            fed += feed(&mut rx, realm, &records, &new);
            continue;
        }
        let book = rx.book();
        let cache = book.get(realm).expect("the receiver holds the artifact");
        let mut missing = std::collections::BTreeSet::new();
        for r in [vd_terrain::fine::l2::L2_RUNG, vd_terrain::fine::l1::L1_RUNG] {
            let Some(f) = cache.field_at_rung(&lattice, r) else {
                continue;
            };
            let nr = body.ladder().cells_per_edge(r) as i32;
            let (ci, cj) = centre(r);
            let cell = lattice.node_m() / f64::from(nr / lattice.edge as i32);
            let half = (half_km * 1_000.0 / cell) as i32;
            let stride = (half / 24).max(1);
            for dj in (-half..=half).step_by(stride as usize) {
                for di in (-half..=half).step_by(stride as usize) {
                    if let vd_terrain::fine::read::FineZ::Missing(k) =
                        f.fine_z(face, r, r, ci + di, cj + dj)
                    {
                        missing.insert((k.face.index(), k.tx, k.ty));
                    }
                }
            }
        }
        let new: Vec<_> = missing.difference(&asked).copied().collect();
        if new.is_empty() {
            break;
        }
        asked.extend(new.iter().copied());
        fed += feed(&mut rx, realm, &records, &new);
    }
    eprintln!("the receiver: {:?}", rx.counters);
    let book = rx.book();
    let cache = book.get(realm).expect("the receiver holds the artifact");
    let rung: u8 = args.get(5).map_or(vd_terrain::fine::l2::L2_RUNG, |r| {
        r.parse().expect("a rung")
    });
    let field = cache
        .field_at_rung(&lattice, rung)
        .expect("a field at the 16 m rung");
    let n = body.ladder().cells_per_edge(rung) as i32;
    let (ci, cj) = centre(rung);
    for r in [rung, vd_terrain::fine::l1::L1_RUNG] {
        let nr = body.ladder().cells_per_edge(r) as i32;
        let (i, j) = centre(r);
        let f = cache.field_at_rung(&lattice, r).expect("a field");
        eprintln!(
            "rung {r}: cell ({i}, {j}) of {nr}: water {:?}, ground {:?}",
            f.fine_water(face, r, r, i, j),
            f.fine_z(face, r, r, i, j)
        );
    }
    let cell_m = lattice.node_m() / f64::from(n / lattice.edge as i32);
    let half = (half_km * 1_000.0 / cell_m) as i32;
    let step = if rung <= vd_terrain::fine::l2::L2_RUNG {
        2
    } else {
        1
    };
    let w = (2 * half / step) as usize;
    let mut img = vec![0u8; w * w * 3];
    let (mut standing, mut shared, mut dry, mut runs, mut missing) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let sea = f64::from(artifact.sea_m);
    // The strongest narrower rivers' cells: (share, i, j).
    let mut strongest: Vec<(i32, i32, i32)> = Vec::new();
    for y in 0..w {
        let mut prev = false;
        for x in 0..w {
            let (i, j) = (ci - half + (x as i32) * step, cj - half + (y as i32) * step);
            let k = (y * w + x) * 3;
            let water = field.fine_water(face, rung, rung, i, j);
            let z = vd_terrain::artifact::sample_z(&lattice, &*field, face, rung, i, j).map(|z| {
                z.raw() as f64
                    / (vd_terrain::units::STEPS_PER_M << vd_terrain::units::LENGTH_BITS) as f64
            });
            let grey = z.map_or(0u8, |z| {
                (((z - sea) / 60.0).clamp(0.0, 1.0) * 160.0 + 60.0) as u8
            });
            let now = match water {
                FineWater::Held { level, wet } if level != vd_terrain::fine::stitch::MISSING => {
                    img[k..k + 3].copy_from_slice(&[20, 40, 200]);
                    standing += 1;
                    let _ = wet;
                    true
                }
                FineWater::Held { wet, .. } if wet > 0 => {
                    strongest.push((wet, i, j));
                    let a = (wet.clamp(0, 255)) as u16;
                    img[k..k + 3].copy_from_slice(&[
                        ((u16::from(grey) * (255 - a) + 0 * a) / 255) as u8,
                        ((u16::from(grey) * (255 - a) + 220 * a) / 255) as u8,
                        ((u16::from(grey) * (255 - a) + 230 * a) / 255) as u8,
                    ]);
                    shared += 1;
                    false
                }
                FineWater::Held { .. } => {
                    img[k..k + 3].copy_from_slice(&[grey, grey, grey]);
                    dry += 1;
                    false
                }
                _ => {
                    img[k..k + 3].copy_from_slice(&[255, 0, 255]);
                    missing += 1;
                    false
                }
            };
            runs += usize::from(now & !prev);
            prev = now;
        }
    }
    println!(
        "{fed} fine records fed; round the stand ({:.0} km square, every {step}th 16 m cell): {standing} standing, {runs} standing runs \
         along rows, {shared} river-share cells, {dry} dry, {missing} not held",
        2.0 * half_km
    );
    // ★ THE STRONGEST NARROWER RIVERS' CELLS (`VD_PROBE_RIVERS=n`, slice V4's stands): each one's direction on the body, its
    // share, its height over the sea and its place on the map. A pose's radius is read from a capture's stamp (`surface_m`):
    // MEASURED (2026-12-01) this height over the bare body's ladder radius stood 1 095 m over the drawn ground at the gully.
    let shown: usize = std::env::var("VD_PROBE_RIVERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    strongest.sort_by(|a, b| b.0.cmp(&a.0));
    for &(wet, i, j) in strongest.iter().take(shown) {
        let key = vd_terrain::chunk::ChunkKey {
            face,
            rung,
            x: 0,
            y: 0,
            z: 0,
        };
        let site = vd_terrain::lattice::Site {
            face: face.index(),
            i,
            j,
        };
        let one = (1u64 << 40) as f64;
        let d = vd_terrain::lattice::site_dir(&body, key, site).map(|c| c.raw() as f64 / one);
        let z = vd_terrain::artifact::sample_z(&lattice, &*field, face, rung, i, j).map(|z| {
            z.raw() as f64
                / (vd_terrain::units::STEPS_PER_M << vd_terrain::units::LENGTH_BITS) as f64
        });
        println!(
            "RIVER share {wet} dir {:?},{:?},{:?} over_sea_m {:?} map_px ({}, {})",
            d[0],
            d[1],
            d[2],
            z.map(|z| z - sea),
            (i - (ci - half)) / step,
            (j - (cj - half)) / step
        );
    }
    image::RgbImage::from_raw(w as u32, w as u32, img)
        .expect("a whole map")
        .save(format!("{out}.png"))
        .expect("the map writes");
}

/// Every level's record of the tiles `want` (`(face, tx, ty)`) from the cache's files into the receiver; how many went in.
fn feed(
    rx: &mut vd_client::artifact_book::ArtifactReceiver,
    realm: vd_core::pose::RealmId,
    records: &[(String, std::path::PathBuf)],
    want: &[(u8, i32, i32)],
) -> usize {
    let mut fed = 0;
    // ★ A TILE'S LEVELS COARSEST FIRST (as the player's cache replays them, `disk_cache::read_planned`): each record's levels
    // must join the levels already held, so a finer record fed first is refused.
    let mut wanted: Vec<(Vec<i64>, &std::path::PathBuf)> = records
        .iter()
        .filter_map(|(name, path)| {
            let w: Vec<i64> = name["fine-".len()..name.len() - ".rec".len()]
                .split('-')
                .filter_map(|v| v.parse().ok())
                .collect();
            (w.len() == 5 && want.contains(&(w[1] as u8, w[2] as i32, w[3] as i32)))
                .then_some((w, path))
        })
        .collect();
    wanted.sort_by(|a, b| (a.0[..4]).cmp(&b.0[..4]).then(b.0[4].cmp(&a.0[4])));
    for (w, path) in wanted {
        rx.accept(BulkMsg::FineTilePart {
            realm,
            level: w[0] as u8,
            face: w[1] as u8,
            tx: w[2] as u32,
            ty: w[3] as u32,
            part: 0,
            parts: 1,
            bytes: std::fs::read(path).expect("a record reads"),
        });
        fed += 1;
    }
    fed
}
