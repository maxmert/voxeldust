//! ★ THE FAR VIEW'S STRAIGHT DIVISIONS, NAMED (ruling B246, bench only): the home planet seen from a capture's own pose,
//! each pixel the 8 km node under it coloured by what the drawing reads there — so every straight line in the game's
//! orbit picture can be laid against its cause. Four pictures, one per question:
//!
//! - `province`: each land node's rock province (`strata::Province`), the sea dark — the plates' great-circle edges;
//! - `tiles`: the 128 m tiles the store holds under this build's input word (finished bright, far copies mid, none dark),
//!   the 128 m tiles' own borders thin — the fine ground's coverage;
//! - `l2`: the 16 m tiles the store holds (one an 8 km node);
//! - `bands`: the 138 m beds of today's drawing at each node's own height (`fine::refine::BedLaw`, the province's four
//!   rocks by slot) — the contours the beds paint from afar;
//! - `cover`: each land node's plants as the drawing reads them (`substance::CoverClimate::cover` on the stored climate
//!   record: the life form's hue, its share the brightness, bare grey); `cover_grid` the same with the climate record's
//!   2° cells' edges (`seasons::grid::ClimateGrid`) in white and each node's whole-kelvin annual air's 1 K steps in black.
//!
//! `VD_REALM_STORE=<a copy-on-write clone> cargo run --release -p vd-bins --example far_divisions -- OUT_DIR X,Y,Z QX,QY,QZ,QW
//! [W H FOV_Y]` (the pose as the poses file states it, the planet's frame; the view Bevy's: −Z forward, +Y up).

use std::collections::BTreeMap;
use std::io::Write as _;

use vd_core::glam::{DQuat, DVec3};
use vd_core::pose::RealmId;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{FineForm, fine_word_range};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::tile::input_word_of;
use vd_terrain::strata::Province;

fn parse3(s: &str) -> Vec<f64> {
    s.split(',')
        .map(|v| v.trim().parse().expect("a number"))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().expect("OUT_DIR").clone();
    let p = parse3(args.get(1).expect("X,Y,Z"));
    let q = parse3(args.get(2).expect("QX,QY,QZ,QW"));
    let w: usize = args.get(3).map_or(1916, |v| v.parse().expect("W"));
    let h: usize = args.get(4).map_or(1075, |v| v.parse().expect("H"));
    let fov: f64 = args
        .get(5)
        .map_or(std::f64::consts::FRAC_PI_4, |v| v.parse().expect("FOV"));
    std::fs::create_dir_all(&out).expect("the out dir");

    let body = vd_terrain::home::home_planet();
    let lattice = body.macro_lattice().expect("a lattice");
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(0))
        .expect("the store opens")
        .expect("VD_REALM_STORE names a file");
    let head = vd_sim::stub::built_store::decode_artifact_head(
        &store
            .get(&vd_sim::stub::built_store::artifact_head_key())
            .expect("the store holds a world"),
    )
    .expect("the head decodes");
    let artifact = vd_bins::artifact_store::read_artifact(&store, head.world_tag, &lattice)
        .expect("the stored world reads")
        .expect("the stored world is whole");
    let sea = i32::from(artifact.sea_m);
    println!(
        "the stored world: digest {:x?}, sea {} m, {} nodes, edge {}",
        artifact.digest(),
        sea,
        artifact.rows.len(),
        lattice.edge
    );

    // The fine tiles held, by form and level, under this build's words.
    let mut held: BTreeMap<(u8, u8, u8, u32, u32), u8> = BTreeMap::new();
    for (fi, form) in [FineForm::Finished, FineForm::Far, FineForm::Raw]
        .into_iter()
        .enumerate()
    {
        for level in [FineLevel::L1, FineLevel::L2] {
            let word = input_word_of(level, artifact.digest());
            let (from, to) = fine_word_range(form, word);
            let mut count = 0usize;
            let mut start = from.clone();
            loop {
                let rows = store.range(&start, &to, 200_000);
                if rows.is_empty() {
                    break;
                }
                for (k, _) in &rows {
                    if k.len() >= 19 {
                        let tx = u32::from_be_bytes([k[11], k[12], k[13], k[14]]);
                        let ty = u32::from_be_bytes([k[15], k[16], k[17], k[18]]);
                        if held.insert((fi as u8, k[9], k[10], tx, ty), 1).is_none() {
                            count += 1;
                        }
                    }
                }
                let mut next = rows.last().expect("a row").0.clone();
                next.push(0);
                start = next;
                if rows.len() < 200_000 {
                    break;
                }
            }
            println!("form {form:?} level {level:?} word {word:#x}: {count} tiles");
        }
    }

    let rot = DQuat::from_xyzw(q[0], q[1], q[2], q[3]);
    let eye = DVec3::new(p[0], p[1], p[2]);
    let fwd = rot * DVec3::NEG_Z;
    let up = rot * DVec3::Y;
    let right = rot * DVec3::X;
    let radius = body.radius_m() + f64::from(sea);
    let t = (fov * 0.5).tan();
    let aspect = w as f64 / h as f64;
    let beds = vd_terrain::fine::refine::BedLaw::new(&body, artifact.sea_m);
    let shift1 = FineLevel::L1.tile_nodes_shift();

    let mut pics: BTreeMap<&str, Vec<u8>> = BTreeMap::new();
    let charter = vd_bins::home_body_charter(vd_bins::DEV.universe_seed).expect("its charter");
    let sub_words = vd_terrain::substance::SubstanceWords::of(&vd_bins::solve_words_of(&charter));
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .expect("the store holds the artifact's climate record");
    let plants = vd_terrain::substance::CoverClimate::new(&record, &sub_words, artifact.sea_m)
        .expect("a record with the plants' seasons");
    let rows = ((record.east_cms.len() / 2) as f64).sqrt().round() as usize;
    let grid = vd_terrain::seasons::grid::ClimateGrid::new(
        vd_terrain::Gf::from_f64(body.radius_m()),
        rows,
    );
    println!(
        "the climate record: {} cells, {rows} rows, {} seasons",
        record.east_cms.len(),
        record.seasons
    );
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &artifact,
        sea_m: artifact.sea_m,
        words: sub_words,
    };
    let mut cover_of: std::collections::HashMap<u32, Option<(u8, f64)>> =
        std::collections::HashMap::new();
    let mut cell_of = vec![u32::MAX; w * h];
    let mut kelvin_of = vec![u8::MAX; w * h];
    for name in ["province", "tiles", "l2", "bands", "cover", "cover_grid"] {
        pics.insert(name, vec![0u8; w * h * 3]);
    }
    let mut node_of = vec![u32::MAX; w * h];
    for y in 0..h {
        for x in 0..w {
            let sx = (2.0 * (x as f64 + 0.5) / w as f64 - 1.0) * t * aspect;
            let sy = (1.0 - 2.0 * (y as f64 + 0.5) / h as f64) * t;
            let d = (fwd + right * sx + up * sy).normalize();
            let b = eye.dot(d);
            let c = eye.length_squared() - radius * radius;
            let disc = b * b - c;
            if disc < 0.0 {
                continue;
            }
            let hit = eye + d * (-b - disc.sqrt());
            let dir = hit.normalize();
            let node = vd_bins::drainage_gates::node_under(&lattice, dir);
            node_of[y * w + x] = node;
            let row = artifact.rows[node as usize];
            let land = i32::from(row.z_m) > sea;
            let shade = (0.35 + 0.65 * dir.dot(-fwd).max(0.0)).min(1.0);
            let paint = |rgb: [f64; 3]| -> [u8; 3] { rgb.map(|v| (v * shade * 255.0) as u8) };
            let sea_rgb = paint([0.05, 0.08, 0.22]);
            let i = (y * w + x) * 3;
            let prov = Province::from_code(row.province).unwrap_or(Province::CrystallineBasement);
            let pc = match prov {
                Province::CrystallineBasement => [0.85, 0.55, 0.55],
                Province::FoldedBelt => [0.85, 0.75, 0.25],
                Province::FlatShelf => [0.45, 0.75, 0.45],
                Province::RiftBasalt => [0.25, 0.25, 0.25],
                Province::DeepSediment => [0.45, 0.6, 0.85],
            };
            let px = if land { paint(pc) } else { sea_rgb };
            pics.get_mut("province").expect("a pic")[i..i + 3].copy_from_slice(&px);
            let (face, ni, nj) = lattice.split(node);
            let f = face as u8;
            let (tx, ty) = ((ni >> shift1) as u32, (nj >> shift1) as u32);
            let finished = held.contains_key(&(0, 1, f, tx, ty));
            let far = held.contains_key(&(1, 1, f, tx, ty));
            let tc = if finished {
                [0.95, 0.95, 0.6]
            } else if far {
                [0.6, 0.6, 0.85]
            } else {
                [0.25, 0.2, 0.2]
            };
            let px = if land {
                paint(tc)
            } else {
                paint([tc[0] * 0.3, tc[1] * 0.3, tc[2] * 0.5])
            };
            pics.get_mut("tiles").expect("a pic")[i..i + 3].copy_from_slice(&px);
            let l2 = held.contains_key(&(0, 2, f, ni as u32, nj as u32));
            let px = if l2 {
                paint([0.95, 0.6, 0.3])
            } else if land {
                paint([0.3, 0.3, 0.3])
            } else {
                sea_rgb
            };
            pics.get_mut("l2").expect("a pic")[i..i + 3].copy_from_slice(&px);
            let rock = beds.rock_at(
                vd_terrain::Gf::from_i64(i64::from(row.z_m) - i64::from(sea)),
                prov,
            );
            let bc = match vd_terrain::substance::rock_material(rock) {
                vd_terrain::substance::Material::Granite => [0.85, 0.6, 0.55],
                vd_terrain::substance::Material::Limestone => [0.9, 0.9, 0.85],
                vd_terrain::substance::Material::Shale => [0.4, 0.4, 0.42],
                vd_terrain::substance::Material::Sandstone => [0.85, 0.7, 0.45],
                vd_terrain::substance::Material::Basalt => [0.2, 0.2, 0.2],
                _ => [1.0, 0.0, 1.0],
            };
            let px = if land { paint(bc) } else { sea_rgb };
            pics.get_mut("bands").expect("a pic")[i..i + 3].copy_from_slice(&px);
            let gdir = [dir.x, dir.y, dir.z].map(vd_terrain::Gf::from_f64);
            cell_of[y * w + x] = grid.cell_at(gdir) as u32;
            kelvin_of[y * w + x] = row.temperature;
            let cov = *cover_of.entry(node).or_insert_with(|| {
                match vd_terrain::substance::node(&ctx, node, None) {
                    Some(vd_terrain::substance::Ground::Land(nd)) => plants
                        .cover(gdir, row, &nd)
                        .map(|c| (c.form as u8, c.share.to_f64())),
                    _ => None,
                }
            });
            let px = match cov {
                _ if !land => sea_rgb,
                Some((form, share)) => {
                    let hue = match form {
                        0 => [0.5, 0.5, 0.5],
                        1 => [0.85, 0.7, 0.45],
                        2 => [0.55, 0.75, 0.75],
                        3 => [0.75, 0.85, 0.25],
                        4 => [0.6, 0.55, 0.2],
                        5 => [0.15, 0.7, 0.15],
                        _ => [0.05, 0.4, 0.2],
                    };
                    let k = share.clamp(0.0, 1.0);
                    paint([
                        0.5 + (hue[0] - 0.5) * k,
                        0.5 + (hue[1] - 0.5) * k,
                        0.5 + (hue[2] - 0.5) * k,
                    ])
                }
                None => paint([0.5, 0.5, 0.5]),
            };
            pics.get_mut("cover").expect("a pic")[i..i + 3].copy_from_slice(&px);
            pics.get_mut("cover_grid").expect("a pic")[i..i + 3].copy_from_slice(&px);
        }
    }
    // The 128 m tiles' borders on the tiles picture.
    let tiles = pics.get_mut("tiles").expect("a pic");
    for y in 1..h {
        for x in 1..w {
            let n = node_of[y * w + x];
            let (a, b) = (node_of[y * w + x - 1], node_of[(y - 1) * w + x]);
            if n == u32::MAX || a == u32::MAX || b == u32::MAX {
                continue;
            }
            let key = |m: u32| {
                let (f, i, j) = lattice.split(m);
                (f as u8, i >> shift1, j >> shift1)
            };
            if key(n) != key(a) || key(n) != key(b) {
                let i = (y * w + x) * 3;
                tiles[i..i + 3].copy_from_slice(&[255, 40, 40]);
            }
        }
    }
    let cg = pics.get_mut("cover_grid").expect("a pic");
    for y in 1..h {
        for x in 1..w {
            let k = y * w + x;
            if node_of[k] == u32::MAX || node_of[k - 1] == u32::MAX || node_of[k - w] == u32::MAX {
                continue;
            }
            let i = k * 3;
            if cell_of[k] != cell_of[k - 1] || cell_of[k] != cell_of[k - w] {
                cg[i..i + 3].copy_from_slice(&[255, 255, 255]);
            } else if kelvin_of[k] != kelvin_of[k - 1] || kelvin_of[k] != kelvin_of[k - w] {
                cg[i..i + 3].copy_from_slice(&[0, 0, 0]);
            }
        }
    }
    println!("the plants' forms read at {} nodes", cover_of.len());
    for (name, px) in &pics {
        let path = format!("{out}/{name}.ppm");
        let mut f = std::fs::File::create(&path).expect("a file");
        write!(f, "P6\n{w} {h}\n255\n").expect("a header");
        f.write_all(px).expect("the pixels");
        println!("wrote {path}");
    }
}
