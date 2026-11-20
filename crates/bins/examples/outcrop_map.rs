//! ★ THE OUTCROP DRAWN FROM THE ROWS (the world move's S2, ruling B259; the design
//! `docs/investigation/2026-11-11/world_move_outcrop_design.md` §7: "the 8 km closure's outcrop drawn from the rows at
//! 300/150/50 km (CPU top views)") — a bench's reading, never the game's drawing: a world written with its rock record
//! (`substance_bench game-solve`) decoded whole (`vd_terrain::structure::Decoded`), and at every pixel of a top view the
//! game's own outcrop rule (`vd_terrain::structure::contacts_at`) read at the rows' Catmull–Rom ground, keyed by the
//! formation's depositional system (its sand share lighter, a folded formation bluer) or the basement (granite pink, basalt
//! dark), under the ground's hillshade, the standing water tinted.
//!
//! `cargo run --release -p vd-bins --example outcrop_map -- WORLD.art PLANET OUT_DIR POSES LABELS [PX]` — POSES and LABELS
//! the renders' own files (`front_renders/poses_*.txt`, `labels_*.txt`): one map a place, at 300, 150 and 50 km.

#![allow(
    clippy::float_arithmetic,
    clippy::integer_division,
    reason = "a bench reading draws pictures in floats; never the game's path"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_SYSTEM};
use vd_terrain::BodyDefinition;
use vd_terrain::accommodation::column::{
    PACKAGE_FOLDED, SETTING_CLOSED, SETTING_DEEP_SEA, SETTING_EJECTA, SETTING_LAKE, SETTING_MASK,
    SETTING_RIVER, SETTING_SHELF, SETTING_TALUS, SETTING_TILL,
};
use vd_terrain::artifact::{Artifact, sample_z};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::structure::{ColumnField, Decoded, OutcropLaws, PointRock, contacts_at};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// The row tile's edge, nodes.
const TILE_EDGE_I: i32 = vd_terrain::artifact::TILE_EDGE as i32;

/// The map's spans, metres.
const SPANS_M: [f64; 3] = [300_000.0, 150_000.0, 50_000.0];

fn setting_rgb(setting: u8, share: u8) -> [u8; 3] {
    let f = f64::from(share) / 255.0;
    let mix = |a: [f64; 3], b: [f64; 3]| {
        [
            (a[0] + (b[0] - a[0]) * f) as u8,
            (a[1] + (b[1] - a[1]) * f) as u8,
            (a[2] + (b[2] - a[2]) * f) as u8,
        ]
    };
    let base = match setting & SETTING_MASK {
        SETTING_RIVER => mix([150.0, 140.0, 90.0], [235.0, 200.0, 90.0]),
        SETTING_LAKE => [90, 150, 120],
        SETTING_CLOSED => mix([150.0, 120.0, 100.0], [245.0, 240.0, 230.0]),
        SETTING_SHELF => mix([120.0, 130.0, 100.0], [235.0, 215.0, 150.0]),
        SETTING_DEEP_SEA => [70, 95, 90],
        SETTING_EJECTA => [140, 115, 100],
        SETTING_TALUS => [175, 175, 175],
        SETTING_TILL => [170, 140, 200],
        _ => [255, 0, 255],
    };
    if setting & PACKAGE_FOLDED != 0 {
        [base[0] / 4 * 3, base[1] / 4 * 3 + 10, base[2] / 4 * 3 + 40]
    } else {
        base
    }
}

const GRANITE_RGB: [u8; 3] = [215, 120, 125];
const BASALT_RGB: [u8; 3] = [55, 55, 65];

/// The rung-0 cell under a direction: its face and the cell's indices.
fn cell_of(lattice: &MacroLattice, d: [f64; 3]) -> (vd_seed::bend::Face, i32, i32) {
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let n = lattice.edge * lattice.cells_per_node;
    (
        face,
        vd_seed::ladder::index_of(vd_seed::bend::unbend(t), n),
        vd_seed::ladder::index_of(vd_seed::bend::unbend(s), n),
    )
}

/// A height word (the rows' form) as metres.
fn metres(w: vd_recipe::Gi) -> f64 {
    w.raw() as f64
        / (vd_terrain::units::STEPS_PER_M as f64
            * f64::from(1u32 << vd_terrain::units::LENGTH_BITS))
}

/// The map's pixel directions around `c`, `span_m` across, `px` a side, north up.
fn dirs_around(c: [f64; 3], r: f64, span_m: f64, px: u32) -> Vec<[f64; 3]> {
    let up = if c[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let norm = |a: [f64; 3]| {
        let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / l, a[1] / l, a[2] / l]
    };
    let e1 = norm(cross(up, c));
    let e2 = cross(c, e1);
    let mut out = Vec::with_capacity((px * px) as usize);
    for y in 0..px {
        for x in 0..px {
            let u = (f64::from(x) + 0.5) / f64::from(px) - 0.5;
            let v = 0.5 - (f64::from(y) + 0.5) / f64::from(px);
            let (a, b) = (u * span_m / r, v * span_m / r);
            out.push(norm([
                c[0] + e1[0] * a + e2[0] * b,
                c[1] + e1[1] * a + e2[1] * b,
                c[2] + e1[2] * a + e2[2] * b,
            ]));
        }
    }
    out
}

/// What a pixel reads: its ground (metres), its rock's key and colour, whether water stands over it.
#[derive(Clone, Copy)]
struct Px {
    ground: f64,
    key: u32,
    rgb: [u8; 3],
    wet: bool,
    /// The 8 km node under the pixel and its face's node coordinates (the overlay's lines).
    node: u32,
    face: u8,
    ni: i32,
    nj: i32,
    /// Whether a belt holds the node (the record's belt words).
    belt: bool,
}

/// The planet's body from the one world (the benches' own lookup: the home system's neighbours, nearest first).
fn find(planet: u64) -> (BodyDefinition, vd_core::look::BodyCharter) {
    let config =
        vd_physics::worldgen::UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let view = vd_physics::worldgen::system_layer_view(UNIVERSE, &config);
    let regions = view.regions();
    let galaxy = regions
        .iter()
        .find(|r| r.realm == GALAXY)
        .expect("the galaxy");
    let home_at = regions
        .iter()
        .find(|r| r.realm == HOME_SYSTEM)
        .expect("the home system")
        .center
        .metres_in(galaxy);
    let mut near: Vec<(f64, RealmId)> = regions
        .iter()
        .filter(|r| matches!(r.realm, RealmId::System(_)) && r.parent == Some(GALAXY))
        .map(|r| ((r.center.metres_in(galaxy) - home_at).length(), r.realm))
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let lineage = BTreeSet::from([GALAXY]);
    let target = RealmId::Planet(planet);
    for (_, system) in near {
        let held = BTreeSet::from([system]);
        let (rows, _) =
            vd_physics::worldgen::shard_boot_world(UNIVERSE, &config, &held, system, &lineage);
        let Some(row) = rows.iter().find(|r| r.realm == target) else {
            continue;
        };
        let radius_m = match row.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => r,
            _ => panic!("the planet is round"),
        };
        let charter = vd_bins::body_charter(UNIVERSE, &held, &lineage, target).expect("a charter");
        let body = BodyDefinition::from_seed(planet, radius_m, vd_bins::facts_of_charter(&charter))
            .expect("a ladder");
        return (body, charter);
    }
    panic!("the planet is in none of the galaxy's systems");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, world, planet, out, poses, labels, rest @ ..] = args.as_slice() else {
        eprintln!("usage: outcrop_map WORLD.art PLANET OUT_DIR POSES LABELS [PX]");
        std::process::exit(2);
    };
    let px: u32 = rest.first().and_then(|s| s.parse().ok()).unwrap_or(600);
    let planet: u64 = planet.parse().expect("a planet id");
    let out = Path::new(out);
    std::fs::create_dir_all(out).expect("the output folder");
    let artifact: Artifact = vd_bins::artifact_file::read(world).expect("the world reads");
    let (body, _) = find(planet);
    let lattice = MacroLattice::of(&body).expect("a lattice");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let clock = std::time::Instant::now();
    let decoded =
        Decoded::of(&artifact, &lattice, threads).expect("the world holds its rock record");
    let laws = OutcropLaws::of(&body);
    // The record's census: the formations a node holds, and the largest tiles.
    let mut counts: Vec<usize> = decoded.columns.iter().map(|c| c.formations.len()).collect();
    counts.sort_unstable();
    let q = |f: f64| counts[((counts.len() - 1) as f64 * f) as usize];
    println!(
        "the record: formations a node 50th {} 90th {} 99th {} 99.9th {} max {}; {} formations",
        q(0.5),
        q(0.9),
        q(0.99),
        q(0.999),
        q(1.0),
        counts.iter().sum::<usize>()
    );
    let mut sizes: Vec<(usize, usize)> = artifact
        .structure
        .iter()
        .enumerate()
        .map(|(t, b)| (b.len(), t))
        .collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let per = artifact.tiles_per_edge() as usize;
    for &(len, t) in sizes.iter().take(5) {
        let (face, ty, tx) = (t / (per * per), (t / per) % per, t % per);
        let edge = lattice.edge as usize;
        let tile_edge = TILE_EDGE_I as usize;
        let (mut n, mut most, mut deepest) = (0usize, 0usize, 0i64);
        for j in ty * tile_edge..((ty + 1) * tile_edge).min(edge) {
            for i in tx * tile_edge..((tx + 1) * tile_edge).min(edge) {
                let c = &decoded.columns[(face * edge + j) * edge + i];
                n += c.formations.len();
                most = most.max(c.formations.len());
                deepest = deepest.max(c.top_m() - i64::from(c.base_m));
            }
        }
        println!(
            "  tile {t} (face {face}, {tx}, {ty}): {:.1} KB, {n} formations, {most} at most a node, the cover {deepest} m at most",
            len as f64 / 1024.0
        );
    }
    println!(
        "the record decoded in {:.1} s",
        clock.elapsed().as_secs_f64()
    );
    // The places: each label's prefix (before its height), its first pose's eye direction.
    let pose_of: BTreeMap<String, [f64; 3]> = std::fs::read_to_string(poses)
        .expect("the poses")
        .split(';')
        .filter_map(|p| {
            let (acct, rest) = p.split_once('=')?;
            let xyz = rest.split_once(':')?.1.split_once('@')?.0;
            let v: Vec<f64> = xyz
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            Some((acct.trim().to_owned(), [v[0] / l, v[1] / l, v[2] / l]))
        })
        .collect();
    let mut places: BTreeMap<String, [f64; 3]> = BTreeMap::new();
    for line in std::fs::read_to_string(labels).expect("the labels").lines() {
        let mut it = line.split_whitespace();
        let (Some(label), Some(acct)) = (it.next(), it.next()) else {
            continue;
        };
        let place = label.rsplit_once('_').map_or(label, |(p, _)| p).to_owned();
        if let Some(&d) = pose_of.get(acct) {
            places.entry(place).or_insert(d);
        }
    }
    let r = body.radius_m();
    for (place, c) in &places {
        for &span in &SPANS_M {
            let dirs = dirs_around(*c, r, span, px);
            let pixels: Vec<Px> = vd_terrain::par::map(dirs.len(), threads, |k| {
                let d = dirs[k];
                let (face, i, j) = cell_of(&lattice, d);
                let ground =
                    sample_z(&lattice, &artifact, face, 0, i, j).expect("the rows hold the planet");
                let node = vd_bins::drainage_gates::node_under(
                    &lattice,
                    vd_core::glam::DVec3::new(d[0], d[1], d[2]),
                );
                // The water is not drawn: the map shows the rock under it (a level read from nodes cut lakes along cell
                // lines on ground within a metre of the sea).
                let wet = false;
                let rock = contacts_at(&lattice, &decoded, &laws, face, 0, i, j)
                    .expect("the record holds the planet")
                    .rock(ground);
                let (key, rgb) = match rock {
                    PointRock::Basement { basalt } => (
                        u32::from(basalt),
                        if basalt { BASALT_RGB } else { GRANITE_RGB },
                    ),
                    PointRock::Formation(l) => (
                        2 + (u32::from(l.age) << 8) + u32::from(l.setting),
                        setting_rgb(l.setting, l.share),
                    ),
                };
                let (t, s) = vd_seed::bend::face_coords(face, d);
                let belt = decoded.node(node).is_some_and(|(_, _, c)| c.belt.is_some());
                Px {
                    ground: metres(ground),
                    key,
                    rgb,
                    wet,
                    node,
                    face: face.index(),
                    ni: vd_seed::ladder::index_of(vd_seed::bend::unbend(t), lattice.edge),
                    nj: vd_seed::ladder::index_of(vd_seed::bend::unbend(s), lattice.edge),
                    belt,
                }
            });
            let cell = span / f64::from(px);
            let mut img = image::RgbImage::new(px, px);
            let (mut contacts, mut by_class) = (0usize, BTreeMap::<&str, usize>::new());
            for y in 0..px {
                for x in 0..px {
                    let k = (y * px + x) as usize;
                    let p = pixels[k];
                    let left = if x > 0 {
                        pixels[k - 1].ground
                    } else {
                        p.ground
                    };
                    let up = if y > 0 {
                        pixels[k - px as usize].ground
                    } else {
                        p.ground
                    };
                    let shade = (1.0 + ((p.ground - left) - (p.ground - up)) / cell * 2.0)
                        .clamp(0.55, 1.25);
                    let mut rgb = p
                        .rgb
                        .map(|v| (f64::from(v) * shade).clamp(0.0, 255.0) as u8);
                    if p.wet {
                        rgb = [rgb[0] / 2 + 20, rgb[1] / 2 + 30, rgb[2] / 2 + 55];
                    }
                    img.put_pixel(x, y, image::Rgb(rgb));
                    contacts += usize::from((x > 0) && pixels[k - 1].key != p.key);
                    let class = match p.key {
                        0 => "granite",
                        1 => "basalt",
                        k => match ((k - 2) & 0xff) as u8 & SETTING_MASK {
                            SETTING_RIVER => "river",
                            SETTING_LAKE => "lake",
                            SETTING_CLOSED => "closed basin",
                            SETTING_SHELF => "shelf",
                            SETTING_DEEP_SEA => "deep sea",
                            SETTING_EJECTA => "ejecta",
                            SETTING_TALUS => "talus",
                            _ => "till",
                        },
                    };
                    *by_class.entry(class).or_default() += 1;
                }
            }
            // The overlay: the ground's hillshade in grey, the belt's nodes orange, node edges dark, tile edges yellow,
            // face edges red — where a straight line in the map comes from.
            let mut grid = image::RgbImage::new(px, px);
            for y in 0..px {
                for x in 0..px {
                    let k = (y * px + x) as usize;
                    let p = pixels[k];
                    let g = img.get_pixel(x, y).0;
                    let lum = (u32::from(g[0]) + u32::from(g[1]) + u32::from(g[2])) / 3;
                    let mut rgb = [lum as u8; 3];
                    if p.belt {
                        rgb = [
                            (lum * 5 / 4).min(255) as u8,
                            (lum * 3 / 4) as u8,
                            (lum / 3) as u8,
                        ];
                    }
                    let mut edge = |q: Px| {
                        if q.face != p.face {
                            rgb = [255, 0, 0];
                        } else if (q.ni / TILE_EDGE_I != p.ni / TILE_EDGE_I)
                            | (q.nj / TILE_EDGE_I != p.nj / TILE_EDGE_I)
                        {
                            rgb = [255, 230, 0];
                        } else if (q.node != p.node) & (rgb != [255, 230, 0]) {
                            rgb = rgb.map(|v| v / 2);
                        }
                    };
                    if x > 0 {
                        edge(pixels[k - 1]);
                    }
                    if y > 0 {
                        edge(pixels[k - px as usize]);
                    }
                    grid.put_pixel(x, y, image::Rgb(rgb));
                }
            }
            grid.save(out.join(format!("grid_{place}_{:.0}km.png", span / 1_000.0)))
                .expect("the overlay writes");
            // The cross-section along the map's middle row, one line a node: the ground, the column's top and base, the
            // formations, the top formation, the belt.
            // `VD_OUTCROP_SECTION=<place>:<span km>:<row>` prints that map's row (the middle row with no place).
            let section = std::env::var("VD_OUTCROP_SECTION").ok().map(|v| {
                let mut it = v.split(':');
                (
                    it.next().unwrap_or("").to_owned(),
                    it.next().and_then(|s| s.parse::<f64>().ok()),
                    it.next().and_then(|s| s.parse::<u32>().ok()),
                )
            });
            let row_y = section
                .as_ref()
                .filter(|(p, km, _)| {
                    p.is_empty() || ((p == place) & km.is_some_and(|k| k * 1_000.0 == span))
                })
                .map(|(_, _, y)| y.unwrap_or(px / 2));
            if let Some(row_y) = row_y {
                // Every pixel where the rock changes along the row: the layers about the ground there.
                let mut prev = u32::MAX;
                for x in 0..px {
                    let p = pixels[(row_y * px + x) as usize];
                    if p.key == prev {
                        continue;
                    }
                    prev = p.key;
                    let d = dirs_around(*c, r, span, px)[(row_y * px + x) as usize];
                    let (face, i, j) = cell_of(&lattice, d);
                    let contacts = contacts_at(&lattice, &decoded, &laws, face, 0, i, j)
                        .expect("the record holds the planet");
                    let near: Vec<String> = contacts
                        .layers
                        .iter()
                        .filter(|l| (metres(l.upper) - p.ground).abs() < 60.0)
                        .map(|l| {
                            format!(
                                "a{} s{:#04x} ({:.1}, {:.1}]",
                                l.age,
                                l.setting,
                                metres(l.lower) - p.ground,
                                metres(l.upper) - p.ground
                            )
                        })
                        .collect();
                    println!(
                        "  x {x:4} node {} ({},{}) key {:#x} ground {:.1}: {}",
                        p.node,
                        p.ni,
                        p.nj,
                        p.key,
                        p.ground,
                        near.join(" ")
                    );
                }
                let mut last = u32::MAX;
                for x in 0..px {
                    let p = pixels[(row_y * px + x) as usize];
                    if p.node == last {
                        continue;
                    }
                    last = p.node;
                    let Some((z, prov, c)) = decoded.node(p.node) else {
                        continue;
                    };
                    let top = c.formations.last().map_or_else(String::new, |f| {
                        format!(
                            "top {} m age {} set {:#04x} share {}",
                            f.thick_m, f.age, f.setting, f.share
                        )
                    });
                    println!(
                        "  x {x:4} node {} f{} ({},{}) z {z} m prov {prov} base {} top {} n {} belt {:?} {top}",
                        p.node,
                        p.face,
                        p.ni,
                        p.nj,
                        c.base_m,
                        c.top_m(),
                        c.formations.len(),
                        c.belt
                    );
                }
            }
            let path = out.join(format!("outcrop_{place}_{:.0}km.png", span / 1_000.0));
            img.save(&path).expect("the map writes");
            let total = (px * px) as f64;
            let shares: Vec<String> = by_class
                .iter()
                .map(|(c, n)| format!("{c} {:.1} %", 100.0 * *n as f64 / total))
                .collect();
            println!(
                "{place} {:.0} km ({cell:.0} m a pixel): {}; contacts along the rows {contacts} — {}",
                span / 1_000.0,
                shares.join(", "),
                path.display()
            );
        }
    }
    println!("done in {:.0} s", clock.elapsed().as_secs_f64());
}
