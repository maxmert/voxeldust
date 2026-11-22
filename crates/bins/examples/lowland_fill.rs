//! ★ THE ALLUVIAL FILL'S BENCH READINGS (ruling B253; `docs/investigation/2026-11-15/lowland_fill_research.md` §4): the
//! 128 m tiles of the stands solved as the game solves them and with the fill, read over each stand's 3 × 3 nodes — the
//! heights over the sea (5th / 50th / 95th), the share of cells steeper than 5°, 15° and 30°, the share under water, and
//! the stand's own fill.
//!
//! usage: lowland_fill WORLD.art COLUMN.bin NAME:X,Y,Z|NAME:#NODE ...   (X,Y,Z a stand's direction or place in the body's
//! frame; NODE its 8 km node's index)

use std::collections::{BTreeMap, BTreeSet};

use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::Gf;
use vd_terrain::fine::l1::{AlluvialFill, L1Tile, TileKey, solve_l1_fill, solve_l1_levels};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
const HOME: u64 = 4_030_111_653_607_004_909;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let realm = RealmId::Planet(HOME);
    let (rows, _) = vd_bins::home_system_world(UNIVERSE);
    let radius_m = rows
        .iter()
        .find(|r| r.realm == realm)
        .and_then(|r| match r.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => Some(r),
            _ => None,
        })
        .expect("the home planet is round");
    let charter = vd_bins::body_charter(
        UNIVERSE,
        &BTreeSet::from([vd_core::worldgen::HOME_SYSTEM]),
        &BTreeSet::from([vd_core::worldgen::GALAXY]),
        realm,
    )
    .expect("a charter");
    let body = BodyDefinition::from_seed(HOME, radius_m, vd_bins::facts_of_charter(&charter))
        .expect("a ladder");
    let lattice = body.macro_lattice().expect("a lattice");
    let artifact = vd_bins::artifact_file::read(&args[1]).expect("the world reads");
    let bed = vd_terrain::fine::l1::bedrock_view(&artifact, &lattice);
    let thickness = vd_bins::lowland_fill::thickness_from_column(
        &std::fs::read(&args[2]).expect("the column reads"),
    )
    .expect("a column of formations");
    assert_eq!(thickness.len(), bed.rows.len(), "the column is this body's");
    // A bench check's scale of every node's fill (`VD_FILL_SCALE`; one by default): nought must give the game's ground.
    let scale: f32 = std::env::var("VD_FILL_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let thickness: Vec<f32> = thickness.iter().map(|&m| m * scale).collect();
    let (bedrock, thickness, kept) = vd_bins::lowland_fill::bedrock_of(&lattice, &bed, &thickness);
    println!(
        "the drawn world's waters kept: {} lake nodes at their lake's own law, {} dry nodes kept dry",
        kept.lake_nodes, kept.kept_dry
    );
    let at = |n: u32| Gf::from_f64(f64::from(thickness[n as usize]));
    let fill = AlluvialFill {
        top: &bed,
        thickness_m: &at,
        smooth: vd_bins::lowland_fill::smooth_top(false),
    };
    let none = BTreeMap::new();
    let rule = vd_bins::fine_source::GAME_RULE;
    let shift_tile = vd_terrain::fine::level::FineLevel::L1.tile_nodes_shift();
    for spec in &args[3..] {
        let (name, place) = spec.split_once(':').expect("NAME:X,Y,Z or NAME:#NODE");
        let node = match place.strip_prefix('#') {
            Some(n) => n.parse().expect("a node index"),
            None => {
                let p: Vec<f64> = place
                    .split(',')
                    .map(|v| v.parse().expect("a number"))
                    .collect();
                vd_bins::drainage_gates::node_under(
                    &lattice,
                    DVec3::new(p[0], p[1], p[2]).normalize(),
                )
            }
        };
        let (face, i, j) = lattice.split(node);
        // `VD_FILL_GRID=R`: the drawn rows over the sea in the (2R + 1)² nodes about the stand, a grid (rows down the page by
        // j, columns by i) — a look for one-node lines along the lattice in a flat's rows.
        if let Some(r) = std::env::var("VD_FILL_GRID")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
        {
            let sea = i32::from(bed.sea_m);
            let f = Face::from_index(face as u8).expect("a face");
            for dj in -r..=r {
                let line: Vec<String> = (-r..=r)
                    .map(|di| {
                        let k = lattice.index(f, i + di, j + dj);
                        format!("{:4}", i32::from(bed.rows[k as usize].z_m) - sea)
                    })
                    .collect();
                println!("    grid {dj:+3}: {}", line.join(""));
            }
        }
        if std::env::var_os("VD_FILL_ROWS").is_some() {
            // The stand's 3 × 3 rows: drawn (the bedrock view) and the bench's bedrock, metres over the sea.
            let none = BTreeMap::new();
            let (w0, w1) = (
                vd_terrain::fine::l1::Waters::new(&lattice, &bed, &none),
                vd_terrain::fine::l1::Waters::new(&lattice, &bedrock, &none),
            );
            let sea = i32::from(bed.sea_m);
            let f = Face::from_index(face as u8).expect("a face");
            for dj in -1..=1 {
                for di in -1..=1 {
                    let k = lattice.index(f, i + di, j + dj);
                    let (r0, r1) = (bed.rows[k as usize], bedrock.rows[k as usize]);
                    let w = |v: i16| {
                        if v == vd_terrain::artifact::DRY_M {
                            None
                        } else {
                            Some(i32::from(v) - sea)
                        }
                    };
                    println!(
                        "    row {k}: drawn z {} water {:?} lake {} | bedrock z {} water {:?} lake {} | fill {:.1} m, facies {:#x}",
                        i32::from(r0.z_m) - sea,
                        w(r0.water_m),
                        w0.under_lake(k),
                        i32::from(r1.z_m) - sea,
                        w(r1.water_m),
                        w1.under_lake(k),
                        thickness[k as usize],
                        r0.receiver_facies
                    );
                }
            }
        }
        let key = TileKey {
            face: Face::from_index(face as u8).expect("a face"),
            tx: i >> shift_tile,
            ty: j >> shift_tile,
        };
        let started = std::time::Instant::now();
        let game = solve_l1_levels(&body, &lattice, &bed, key, rule, &none).expect("solves");
        let t_game = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let filled =
            solve_l1_fill(&body, &lattice, &bedrock, key, rule, &none, &fill).expect("solves");
        let t_fill = started.elapsed().as_secs_f64();
        let sea = i32::from(artifact.sea_m);
        let row = i32::from(artifact.rows[node as usize].z_m) - sea;
        println!(
            "{name}: node {node} = {face:?} ({i}, {j}), tile ({}, {}); its row {row} m over the sea, its fill {:.1} m; solved in {t_game:.1} s / {t_fill:.1} s",
            key.tx, key.ty, thickness[node as usize]
        );
        let waters = vd_terrain::fine::l1::Waters::new(&lattice, &bed, &none);
        let bare = solve_l1_levels(&body, &lattice, &bedrock, key, rule, &none).expect("solves");
        // `VD_FILL_MAP=DIR`: each raster as a shaded relief with its rivers blue (PPM, `DIR/NAME_LABEL.ppm`), a top view to
        // read the rivers' paths on the bench before the renders.
        if let Ok(dir) = std::env::var("VD_FILL_MAP") {
            for (label, tile) in [("game", &game), ("fill", &filled)] {
                write_map(&format!("{dir}/{name}_{label}.ppm"), tile);
            }
        }
        for (label, tile) in [("game", &game), ("bedrock", &bare), ("fill", &filled)] {
            // The lakes this raster drains under their 8 km word (each would reopen its rounds in the shard).
            let under: Vec<(u32, i32)> = tile
                .spills
                .iter()
                .copied()
                .filter(|&(l, p)| p < waters.lake_level_q(l))
                .collect();
            println!(
                "  {label}: {}; lakes passing under their word {under:?}",
                read_stand(tile, i, j, key)
            );
        }
    }
}

/// A raster as a shaded relief (the light from the north-west, 45° up; the cells 128 m apart) with every cell a river crosses
/// or water stands on blue, as a binary PPM.
fn write_map(path: &str, tile: &L1Tile) {
    let side = tile.side;
    let mut out = format!("P6 {side} {side} 255\n").into_bytes();
    for b in 0..side {
        for a in 0..side {
            let c = b * side + a;
            let q = tile.quarters[c];
            let at = |x: usize, y: usize| {
                let v = tile.quarters[y * side + x];
                if v == i32::MIN { q } else { v }
            };
            let (ax, bx) = (a.saturating_sub(1), (a + 1).min(side - 1));
            let (ay, by) = (b.saturating_sub(1), (b + 1).min(side - 1));
            let dx = f64::from(at(bx, b) - at(ax, b)) / 4.0 / (128.0 * (bx - ax).max(1) as f64);
            let dy = f64::from(at(a, by) - at(a, ay)) / 4.0 / (128.0 * (by - ay).max(1) as f64);
            // The normal (−dx·k, −dy·k, 1) against the light (−1, −1, √2)/2, the slopes exaggerated tenfold.
            let (nx, ny, nz) = (-dx * 10.0, -dy * 10.0, 1.0);
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            let shade = ((-nx - ny + nz * 2f64.sqrt()) / 2.0 / len).clamp(0.0, 1.0);
            let g = (40.0 + 200.0 * shade) as u8;
            let wet = (tile.river.get(c).is_some_and(|&r| r != i32::MIN))
                | (tile.river_share.get(c).is_some_and(|&s| s > 0))
                | (tile.water.get(c).is_some_and(|&w| w != i32::MIN && w > q));
            out.extend_from_slice(&if wet { [30, 90, 230] } else { [g, g, g] });
        }
    }
    std::fs::write(path, out).expect("the map writes");
}

/// The stand's 3 × 3 nodes in the tile's raster: heights over the sea (5th / 50th / 95th), the share steeper than 5°,
/// 15° and 30° (each cell against its right and upper neighbours, 128 m apart), the share under water.
fn read_stand(tile: &L1Tile, i: i32, j: i32, key: TileKey) -> String {
    let side = tile.side;
    let cells_per_node =
        side / (vd_terrain::fine::l1::TILE_NODES + vd_terrain::fine::l1::BUFFER_NODES) as usize;
    let half = vd_terrain::fine::l1::BUFFER_NODES >> 1;
    let a0 =
        ((i - 1 - (key.tx * vd_terrain::fine::l1::TILE_NODES - half)) as usize) * cells_per_node;
    let b0 =
        ((j - 1 - (key.ty * vd_terrain::fine::l1::TILE_NODES - half)) as usize) * cells_per_node;
    let span = 3 * cells_per_node;
    let (mut z, mut steep, mut wet, mut n) = (Vec::new(), [0usize; 3], 0usize, 0usize);
    let tan = [5f64, 15.0, 30.0].map(|d: f64| d.to_radians().tan());
    for b in b0..(b0 + span).min(side - 1) {
        for a in a0..(a0 + span).min(side - 1) {
            let c = b * side + a;
            let q = tile.quarters[c];
            if q == i32::MIN {
                continue;
            }
            let h = f64::from(q) / 4.0;
            z.push(h);
            n += 1;
            if tile.water.get(c).is_some_and(|&w| w != i32::MIN && w > q) {
                wet += 1;
            }
            let dx = f64::from(tile.quarters[c + 1] - q).abs() / 4.0 / 128.0;
            let dy = f64::from(tile.quarters[c + side] - q).abs() / 4.0 / 128.0;
            let s = dx.max(dy);
            for (k, &t) in tan.iter().enumerate() {
                steep[k] += usize::from(s > t);
            }
        }
    }
    z.sort_by(f64::total_cmp);
    let pct = |f: f64| {
        z.get(((z.len() as f64 - 1.0) * f) as usize)
            .copied()
            .unwrap_or(f64::NAN)
    };
    let share = |k: usize| 100.0 * k as f64 / n.max(1) as f64;
    format!(
        "heights {:.0} / {:.0} / {:.0} m (relief P5–P95 {:.0} m); steeper than 5° {:.1} %, 15° {:.1} %, 30° {:.1} %; under water {:.1} %",
        pct(0.05),
        pct(0.5),
        pct(0.95),
        pct(0.95) - pct(0.05),
        share(steep[0]),
        share(steep[1]),
        share(steep[2]),
        share(wet)
    )
}
