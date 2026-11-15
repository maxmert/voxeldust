//! ★ THE FAINT LINES ON THE GROUND HALF'S FACES (ruling B247 item 2, bench only): are they in the SOLVED GROUND? The stored
//! finished 16 m tiles of a stand's `(2R + 1)²` block are read back (the cluster DOWN, a copy-on-write clone of the store)
//! under today's input word or a bench's salted one, mosaicked on the face chart, and drawn as a hillshade under a low sun
//! and as the fall line's curvature (the second derivative of the height along the downhill direction, metres per metre
//! over 16 m): a slope kink at a fixed height over the faces shows as a contour-parallel line in both pictures; a drawing
//! seam (a rung handover, a shadow caster, a chunk's edge) shows in neither. Nothing is written to the store.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store> cargo run --release -p vd-bins --example face_lines -- NODE R
//! today|ground OUT_PREFIX [SUN_AZIMUTH_DEG]`
//!
//! The salt is the shard's own (`vd_bins::asset_forms::salt`): `ground` the structure interim's ground half
//! (`VD_BENCH_STRUCTURE_GROUND=1`).
//!
//! MEASURED (2026-11-12, the treeline stand 4731088, a flat shelf): today's tiles carry a ledge along every bed contour; the
//! ground half's carry none — the faint lines on its rendered faces are drawn after the tiles (the column rule's cap-rock
//! bench, `vd_recipe::terrace`).

use vd_core::pose::RealmId;
use vd_sim::stub::built_store::{FineAt, FineForm, read_fine_record};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::{decode_levels, decode_water_levels, input_word_of};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// The 16 m cell, metres (rung 4).
const CELL_M: f64 = 16.0;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stand: u32 = args
        .first()
        .expect("NODE R VARIANT OUT")
        .parse()
        .expect("a node");
    let r: i32 = args.get(1).expect("R").parse().expect("a radius");
    let variant = args.get(2).expect("today|ground").as_str();
    let out = args.get(3).expect("OUT_PREFIX");
    let sun_az: f64 = args.get(4).map_or(315.0, |v| v.parse().expect("degrees"));
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let plain = input_word_of(FineLevel::L2, artifact.digest());
    // The shard's salts (`vd_bins::asset_forms::salt`, folded in the same order).
    let ground = vd_seed::digest::fnv1a_u64(plain, 0x000B_2465_7C7E_0001_u64);
    let input = match variant {
        "today" => plain,
        "ground" => ground,
        _ => panic!("today|ground"),
    };
    let (face, ni, nj) = lattice.split(stand);
    if let Some(row) = artifact.rows.get(stand as usize) {
        println!(
            "stand {stand}: face {face:?} node ({ni}, {nj}), province {:?}, row height {} m",
            vd_terrain::strata::Province::from_code(row.province),
            row.z_m
        );
    }
    let side = 512usize;
    let n = (2 * r + 1) as usize;
    let w = n * side;
    let mut h = vec![f64::NAN; w * w];
    let mut held = 0;
    for dj in -r..=r {
        for di in -r..=r {
            let (tx, ty) = (ni + di, nj + dj);
            let at = FineAt {
                form: FineForm::Finished,
                input,
                level: FineLevel::L2.id(),
                face: face.index(),
                tx: tx as u32,
                ty: ty as u32,
            };
            let Ok(Some(bytes)) = read_fine_record(&store, &at) else {
                println!("tile {tx},{ty}: not held");
                continue;
            };
            // A finished record holds its water beside its heights (`decode_water_levels`); an older one the heights alone.
            let Some((ts, levels)) = decode_water_levels(&bytes, FineLevel::L2)
                .map(|(ts, w)| (ts, w.heights))
                .or_else(|| decode_levels(&bytes, FineLevel::L2))
            else {
                println!("tile {tx},{ty}: does not decode");
                continue;
            };
            assert_eq!(1usize << ts, side, "a 16 m tile is 512 cells wide");
            held += 1;
            let (ox, oy) = (((di + r) as usize) * side, ((dj + r) as usize) * side);
            for b in 0..side {
                for a in 0..side {
                    let q = levels[0][b * side + a];
                    h[(oy + b) * w + ox + a] = f64::from(q) / 4.0;
                }
            }
        }
    }
    println!(
        "{held} of {} tiles held ({variant}, input {input:016x})",
        n * n
    );
    // The hillshade under a sun `sun_az` from the chart's +y, 12° up; the fall line's curvature.
    let (az, el) = (sun_az.to_radians(), 12f64.to_radians());
    let sun = [el.cos() * az.sin(), el.cos() * az.cos(), el.sin()];
    let at = |x: usize, y: usize| h[y * w + x];
    let mut shade = image::GrayImage::new(w as u32, w as u32);
    let mut curv = image::RgbImage::new(w as u32, w as u32);
    let (mut steep, mut kinks) = (0usize, 0usize);
    for y in 1..w - 1 {
        for x in 1..w - 1 {
            let (hx0, hx1, hy0, hy1, hc) = (
                at(x - 1, y),
                at(x + 1, y),
                at(x, y - 1),
                at(x, y + 1),
                at(x, y),
            );
            if [hx0, hx1, hy0, hy1, hc].iter().any(|v| v.is_nan()) {
                continue;
            }
            let gx = (hx1 - hx0) / (2.0 * CELL_M);
            let gy = (hy1 - hy0) / (2.0 * CELL_M);
            let norm = (gx * gx + gy * gy + 1.0).sqrt();
            let nrm = [-gx / norm, -gy / norm, 1.0 / norm];
            let lit = (nrm[0] * sun[0] + nrm[1] * sun[1] + nrm[2] * sun[2]).max(0.0);
            shade.put_pixel(
                x as u32,
                y as u32,
                image::Luma([(lit * 255.0).round() as u8]),
            );
            // The second derivative along the gradient's direction (the profile curvature's numerator).
            let (hxx, hyy) = (
                (hx1 - 2.0 * hc + hx0) / (CELL_M * CELL_M),
                (hy1 - 2.0 * hc + hy0) / (CELL_M * CELL_M),
            );
            let hxy = (at(x + 1, y + 1) - at(x + 1, y - 1) - at(x - 1, y + 1) + at(x - 1, y - 1))
                / (4.0 * CELL_M * CELL_M);
            let g2 = gx * gx + gy * gy;
            let prof = if g2 > 1e-6 {
                (hxx * gx * gx + 2.0 * hxy * gx * gy + hyy * gy * gy) / g2
            } else {
                0.0
            };
            // Metres per metre over a cell: a kink of 0.05 in the slope over one cell reads 0.05.
            let k = prof * CELL_M;
            if g2.sqrt() > 0.5 {
                steep += 1;
                if k.abs() > 0.03 {
                    kinks += 1;
                }
            }
            let v = (k / 0.1).clamp(-1.0, 1.0);
            let c = if v >= 0.0 {
                [255, (255.0 * (1.0 - v)) as u8, (255.0 * (1.0 - v)) as u8]
            } else {
                [(255.0 * (1.0 + v)) as u8, (255.0 * (1.0 + v)) as u8, 255]
            };
            curv.put_pixel(x as u32, y as u32, image::Rgb(c));
        }
    }
    shade
        .save(format!("{out}_shade.png"))
        .expect("the hillshade writes");
    curv.save(format!("{out}_curv.png"))
        .expect("the curvature writes");
    println!(
        "faces steeper than 0.5: {steep} cells; with a fall-line kink past 0.03 over a cell: {kinks} ({:.2} %)",
        100.0 * kinks as f64 / steep.max(1) as f64
    );
    // The heights along the chart's column through the stand's centre, every cell (a transect for the kinks).
    let x = w / 2;
    let mut line = String::new();
    for y in (0..w).step_by(1) {
        let v = at(x, y);
        if !v.is_nan() {
            line.push_str(&format!("{y} {v:.2}\n"));
        }
    }
    std::fs::write(format!("{out}_transect.txt"), line).expect("the transect writes");
}
