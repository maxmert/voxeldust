//! ★ THE STRATIGRAPHIC COLUMN'S READINGS — SLICE S0 OF THE WORLD MOVE (ruling B232 Q1 and Q4; the design
//! `docs/investigation/2026-11-11/world_move_outcrop_design.md` §2.2, §3.1, §4.1, §7). A READ-ONLY BENCH: it reads what
//! `substance_bench cover-solve … column` wrote (the column, the world, the crust share, the belts' kinds, the boundary
//! distance) and prints and draws. No world change, nothing the game reads, no data crossing.
//!
//! **THE MODES.**
//! - `size PLANET DIR TAG`: the column in the record's encoding (§3.1: `B` i16 whole metres, a count byte with the belt
//!   flag, five bytes a package — thickness u16 m, pass 9 bits + setting 3 bits + fold bit, share u8 —, four bytes a belt
//!   node), the packages per node, the raw bytes planet-wide and per 64 × 64 artifact tile against the rows' 40 KB, and the
//!   coded bytes by the artifact's own coder (`vd_terrain::fine::coder`, JPEG-LS's adaptive Rice code: `B − z` and the count
//!   as rasters, the packages' fields as streams in node order). Each tile's raw block, fields apart, goes to
//!   `DIR/TAG_tiles.bin` with its lengths in `DIR/TAG_tiles.idx` (u32) for a general coder beside (deflate, zstd, xz).
//! - `map PLANET DIR TAG [MAP_W]`: the maps `DIR/TAG_col_{cover,packages,surface}.png` (the cover's thickness, the
//!   packages a node holds, the setting at the surface), node by node, and the close-ups `DIR/TAG_close_<stand>.png`: the
//!   rock at the ground by the design's outcrop rule on the rows' Catmull–Rom kernel (§4.1: the isochrons interpolated with
//!   the drawn ground's weights, the youngest package whose base lies under the point, the basement under the base —
//!   granite or basalt by the crust share's interpolated half), beside the same node by node (left).
//! - `strike PLANET DIR TAG`: the fold's strike derived from what a client holds (the fold doc §3.4: (a) the belts'
//!   outline by the orientation tensor of its smoothed indicator, (a′) the gradient of the distance to the outline, (b) the
//!   ground's regional gradient) against the truth (the gradient of the boundary distance `boundary_m.bin`), at every
//!   folded node; and `DIR/TAG_axes_<stand>.png`: the fold axes drawn by the true distance's phase (right) and by the
//!   outline distance's (left), on the rows' Catmull–Rom kernel at a belt.
//!
//! `cargo run --release -p vd-bins --example column_bench -- size 4030111653607004909 /tmp/col home`

#![allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a bench's readings and pictures"
)]

use std::collections::BTreeSet;
use std::path::Path;

use vd_bins::solve_copy::{
    PACKAGE_FOLDED, SETTING_CLOSED, SETTING_DEEP_SEA, SETTING_EJECTA, SETTING_LAKE, SETTING_MASK,
    SETTING_NAMES, SETTING_RIVER, SETTING_SHELF, SETTING_TALUS, SETTING_TILL,
};
use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_SYSTEM};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::Artifact;
use vd_terrain::belts::BELT_NONE;
use vd_terrain::macro_lattice::{MacroLattice, NO_NODE};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The rows' sixteenths a metre.
const STEPS: i32 = vd_terrain::solve::Z_STEPS_PER_M;
/// The rows' tile: 64 × 64 rows of ten bytes.
const TILE: u32 = vd_terrain::artifact::TILE_EDGE;
const ROWS_TILE_BYTES: usize = (TILE * TILE) as usize * vd_terrain::artifact::ROW_BYTES;
/// The eight stands of the earlier benches (`soil_bench`, `surface_bench`; B211–B229): the belt, the plain, the raised deep
/// sediment and five more mountain and basement stands.
const STANDS: [u32; 8] = [
    4_731_088, 168_007, 1_272, 5_121_968, 4_862_131, 22_095, 8_791_739, 3_297_085,
];

/// ★ THE COVER STANDS (ruling B249 item 4; `docs/investigation/2026-11-13/graded_front.md` §5): four stands chosen BY RULE
/// (`cover-stands`) on the cured S0 run (`s0f/home_cured2`) where the column shows — the eight [`STANDS`] are belt nodes worn
/// down kilometres, bare by law. In order: the thickest land cover, the most formations a node, an evaporite basin, a shelf
/// coast; each the rule's best at least [`COVER_STAND_SPACING_M`] from those before it. The rule re-reads them on any run.
const COVER_STANDS: [(u32, &str); 4] = [
    (5_711_483, "the thickest land cover"),
    (3_878_494, "the most formations a node"),
    (3_148_064, "an evaporite basin"),
    (5_099_848, "a shelf coast"),
];
/// The cover stands' least spacing (chord, m): four different places, never one region read four times.
const COVER_STAND_SPACING_M: u32 = 200_000;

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

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

// ---- THE FILES ---------------------------------------------------------------------------------------------------------

/// One package as the solve wrote it.
#[derive(Clone, Copy, Debug)]
struct Pkg {
    thick: i32,
    /// The last pass that laid rock in it and the first (S0's packages: one pass, both the same).
    age: u16,
    first: u16,
    setting: u8,
    share: u8,
    /// The evaporite's share (S0's packages: a closed basin's share; nought otherwise).
    evap: u8,
}

/// The column file (`vd_bins::solve_copy::Column::to_bytes`): S0's form (a package a pass and setting) or the formations'
/// (`formations`, S0's faults cured: a package a depositional system's conformable succession, its fields carried).
struct ColumnFile {
    base: Vec<i32>,
    start: Vec<usize>,
    pk: Vec<Pkg>,
    formations: bool,
}

impl ColumnFile {
    fn read(path: &Path) -> ColumnFile {
        let b = std::fs::read(path).expect("the column reads");
        let word = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let formations = word(0) == vd_bins::solve_copy::COLUMN_FORMATIONS_MAGIC;
        let o = if formations { 4 } else { 0 };
        let n = word(o) as usize;
        let base: Vec<i32> = (0..n).map(|i| word(o + 4 + 4 * i) as i32).collect();
        let mut start = Vec::with_capacity(n + 1);
        start.push(0usize);
        for i in 0..n {
            let c = word(o + 4 + 4 * n + 4 * i) as usize;
            start.push(start[i] + c);
        }
        let at0 = o + 4 + 8 * n;
        let total = start[n];
        let at1 = at0 + 8 * total;
        let pk: Vec<Pkg> = (0..total)
            .map(|k| {
                let at = at0 + 8 * k;
                let (setting, share) = (b[at + 6], b[at + 7]);
                let age = u16::from_le_bytes([b[at + 4], b[at + 5]]);
                let (first, evap) = if formations {
                    let f = at1 + 3 * k;
                    (u16::from_le_bytes([b[f], b[f + 1]]), b[f + 2])
                } else {
                    (
                        age,
                        if setting & SETTING_MASK == SETTING_CLOSED {
                            share
                        } else {
                            0
                        },
                    )
                };
                Pkg {
                    thick: word(at) as i32,
                    age,
                    first,
                    setting,
                    share,
                    evap,
                }
            })
            .collect();
        ColumnFile {
            base,
            start,
            pk,
            formations,
        }
    }

    fn of(&self, i: usize) -> &[Pkg] {
        &self.pk[self.start[i]..self.start[i + 1]]
    }

    /// The node's ground, sixteenths: `B` plus its packages (the solve's own check made this the final ground where any
    /// stands; a bare node's ground is under its base and not in the file — the world's row then).
    fn top(&self, i: usize) -> i32 {
        self.base[i] + self.of(i).iter().map(|p| p.thick).sum::<i32>()
    }
}

fn read_bytes(path: &Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

fn read_words<T>(path: &Path, f: fn([u8; 4]) -> T) -> Option<Vec<T>> {
    read_bytes(path).map(|b| {
        b.chunks_exact(4)
            .map(|c| f([c[0], c[1], c[2], c[3]]))
            .collect()
    })
}

/// The world, its lattice, the column, the crust share and the belts' kinds of a `cover-solve … column` folder.
struct Run {
    body: BodyDefinition,
    lattice: MacroLattice,
    world: Artifact,
    col: ColumnFile,
    crust: Vec<u8>,
    belt_kind: Vec<u8>,
}

impl Run {
    fn load(planet: u64, dir: &Path) -> Run {
        // Planet 0 is the home moon (the column test's wet moon, `VD_COLUMN_OUT`).
        let body = if planet == 0 {
            vd_terrain::home::home_moon()
        } else {
            find(planet).0
        };
        let lattice = body.macro_lattice().expect("a lattice");
        let world = vd_bins::artifact_file::read(dir.join("world.art").to_str().expect("a path"))
            .expect("the world reads");
        let n = lattice.node_count();
        // A folder with no column (an older `cover-solve`): every node bare at its row's ground, every crust continental.
        let col = if dir.join("column.bin").exists() {
            ColumnFile::read(&dir.join("column.bin"))
        } else {
            ColumnFile {
                base: world
                    .rows
                    .iter()
                    .map(|r| i32::from(r.z_m) * STEPS)
                    .collect(),
                start: vec![0; n + 1],
                pk: Vec::new(),
                formations: false,
            }
        };
        assert_eq!(col.base.len(), n, "the column is this body's");
        let crust = read_bytes(&dir.join("crust.bin")).unwrap_or_else(|| vec![255; n]);
        let belt_kind =
            read_bytes(&dir.join("belt_kind.bin")).unwrap_or_else(|| vec![BELT_NONE; n]);
        Run {
            body,
            lattice,
            world,
            col,
            crust,
            belt_kind,
        }
    }

    fn sea(&self, i: usize) -> bool {
        self.world.rows[i].water_m != vd_terrain::artifact::DRY_M
            && i32::from(self.world.rows[i].water_m) == i32::from(self.world.sea_m)
    }
}

// ---- THE RECORD (§3.1) -------------------------------------------------------------------------------------------------

/// The packages' setting names: S0's settings, or the formations' depositional systems (S0's faults cured).
fn names(run: &Run) -> [&'static str; 8] {
    if run.col.formations {
        [
            "land", "(unused)", "(unused)", "marine", "(unused)", "ejecta", "talus", "till",
        ]
    } else {
        SETTING_NAMES
    }
}

/// One package in the record's encoding: whole metres (its rounded top less the rounded top under it), the pass, the
/// setting byte, the share.
#[derive(Clone, Copy, Debug)]
struct RecPkg {
    thick_m: u32,
    age: u16,
    base_age: u16,
    setting: u8,
    share: u8,
    evap: u8,
}

/// A node in the record: `B` in whole metres and its packages; the packages under half a metre that the rounding takes
/// away (each joins the one over it) counted.
fn record_of(col: &ColumnFile, i: usize) -> (i32, Vec<RecPkg>, usize) {
    let round = |s: i64| (s + i64::from(STEPS) / 2).div_euclid(i64::from(STEPS));
    let b = i64::from(col.base[i]);
    let mut cum = b;
    let mut prev = round(b);
    let mut out = Vec::new();
    let mut dropped = 0usize;
    for p in col.of(i) {
        cum += i64::from(p.thick);
        let top = round(cum);
        if top > prev {
            out.push(RecPkg {
                thick_m: (top - prev) as u32,
                age: p.age,
                base_age: p.first,
                setting: p.setting,
                share: p.share,
                evap: p.evap,
            });
            prev = top;
        } else {
            dropped += 1;
        }
    }
    (round(b) as i32, out, dropped)
}

fn size(planet: u64, dir: &Path, tag: &str) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let edge = run.lattice.edge;
    let per_face_tiles = edge.div_ceil(TILE);
    let tiles = 6 * (per_face_tiles * per_face_tiles) as usize;
    // The belt words (§3.1): the tectonic rise and the boundary distance at belt nodes.
    let uplifted = read_words(&dir.join("rock_uplifted.bin"), i32::from_le_bytes);
    let boundary = read_words(&dir.join("boundary_m.bin"), u32::from_le_bytes);
    let belt = |i: usize| run.belt_kind[i] != BELT_NONE;
    let mut solve_counts: Vec<f64> = Vec::with_capacity(n);
    let mut rec_counts: Vec<f64> = Vec::with_capacity(n);
    let mut rec_land: Vec<f64> = Vec::new();
    let (mut dropped, mut packages) = (0usize, 0usize);
    let (mut over_count, mut over_age, mut over_thick, mut over_base) =
        (0usize, 0usize, 0usize, 0usize);
    let mut records: Vec<(i32, Vec<RecPkg>)> = Vec::with_capacity(n);
    let mut thick_hist = [0usize; 6];
    for i in 0..n {
        let (b, pk, d) = record_of(&run.col, i);
        dropped += d;
        packages += pk.len();
        solve_counts.push(run.col.of(i).len() as f64);
        rec_counts.push(pk.len() as f64);
        if !run.sea(i) {
            rec_land.push(pk.len() as f64);
        }
        over_count += usize::from(pk.len() > 127);
        over_base += usize::from(i16::try_from(b - i32::from(run.world.rows[i].z_m)).is_err());
        for p in &pk {
            over_age += usize::from(p.age > 511);
            over_thick += usize::from(p.thick_m > 65_535);
            let bucket = match p.thick_m {
                0..=9 => 0,
                10..=99 => 1,
                100..=999 => 2,
                1_000..=9_999 => 3,
                _ => 4,
            };
            thick_hist[bucket] += 1;
        }
        records.push((b, pk));
    }
    let any = rec_counts.iter().filter(|&&c| c > 0.0).count();
    let mut held: Vec<f64> = rec_counts.iter().copied().filter(|&c| c > 0.0).collect();
    println!(
        "Planet({planet}) [{tag}]: {n} nodes, {tiles} tiles of {TILE} × {TILE}; the solve's packages {} ({:.3} a node), the \
         record's {packages} ({:.3} a node; {dropped} under half a metre joined the one over them)",
        run.col.pk.len(),
        run.col.pk.len() as f64 / n as f64,
        packages as f64 / n as f64
    );
    println!(
        "  PACKAGES PER NODE (the record): {any} nodes hold any ({:.1} %); over all nodes 50th/90th/99th/max {:.0} / {:.0} / \
         {:.0} / {:.0}; over the nodes that hold any {:.0} / {:.0} / {:.0} / {:.0}; on today's land 50th/90th/max {:.0} / {:.0} \
         / {:.0}; the solve's own count 50th/90th/max {:.0} / {:.0} / {:.0}",
        100.0 * any as f64 / n as f64,
        pct(&mut rec_counts.clone(), 0.5),
        pct(&mut rec_counts.clone(), 0.9),
        pct(&mut rec_counts.clone(), 0.99),
        pct(&mut rec_counts.clone(), 1.0),
        pct(&mut held.clone(), 0.5),
        pct(&mut held.clone(), 0.9),
        pct(&mut held.clone(), 0.99),
        pct(&mut held, 1.0),
        pct(&mut rec_land.clone(), 0.5),
        pct(&mut rec_land.clone(), 0.9),
        pct(&mut rec_land, 1.0),
        pct(&mut solve_counts.clone(), 0.5),
        pct(&mut solve_counts.clone(), 0.9),
        pct(&mut solve_counts, 1.0),
    );
    println!(
        "  the packages' thickness (whole metres): 1–9 {} / 10–99 {} / 100–999 {} / 1–10 km {} / over {}",
        thick_hist[0], thick_hist[1], thick_hist[2], thick_hist[3], thick_hist[4]
    );
    println!(
        "  the encoding's limits: {over_count} nodes over 127 packages, {over_age} packages past pass 511, {over_thick} over \
         65 535 m, {over_base} bases more than 32 km off their ground"
    );
    // By setting: the packages and their metres.
    let mut by_setting = [(0usize, 0u64, 0usize); 8];
    for (_, pk) in &records {
        for p in pk {
            let s = &mut by_setting[usize::from(p.setting & SETTING_MASK)];
            s.0 += 1;
            s.1 += u64::from(p.thick_m);
            s.2 += usize::from(p.setting & PACKAGE_FOLDED != 0);
        }
    }
    for (k, (count, metres, folded)) in by_setting.iter().enumerate() {
        println!(
            "    {:>12}: {count} packages, mean {:.0} m, {folded} folded",
            names(&run)[k],
            *metres as f64 / (*count).max(1) as f64
        );
    }
    // ★ THE RAW BYTES (§3.1) and the coded, per tile: the design's record (a package a pass), then the same with each run of
    // packages of one setting byte and one share byte joined into one FORMATION (its oldest pass beside its youngest).
    encode_tiles(
        &run,
        &records,
        &belt,
        uplifted.as_deref(),
        boundary.as_deref(),
        dir,
        tag,
        run.col.formations,
    );
    let formations: Vec<(i32, Vec<RecPkg>)> = records
        .iter()
        .map(|(b, pk)| {
            let mut out: Vec<RecPkg> = Vec::new();
            for p in pk {
                match out.last_mut() {
                    Some(top) if (top.setting == p.setting) & (top.share == p.share) => {
                        top.thick_m += p.thick_m;
                        top.age = p.age;
                    }
                    _ => out.push(*p),
                }
            }
            (*b, out)
        })
        .collect();
    let joined: usize = formations.iter().map(|(_, f)| f.len()).sum();
    let mut per: Vec<f64> = formations.iter().map(|(_, f)| f.len() as f64).collect();
    let mut per_held: Vec<f64> = per.iter().copied().filter(|&c| c > 0.0).collect();
    println!(
        "  FORMATIONS (runs of one setting byte and share joined): {joined} ({:.3} a node); per node over the nodes that hold any \
         50th/90th/99th/max {:.0} / {:.0} / {:.0} / {:.0}; over all 90th {:.0}",
        joined as f64 / n as f64,
        pct(&mut per_held.clone(), 0.5),
        pct(&mut per_held.clone(), 0.9),
        pct(&mut per_held.clone(), 0.99),
        pct(&mut per_held, 1.0),
        pct(&mut per, 0.9),
    );
    encode_tiles(
        &run,
        &formations,
        &belt,
        uplifted.as_deref(),
        boundary.as_deref(),
        dir,
        &format!("{tag}_formations"),
        true,
    );
}

/// The record's raw bytes and its coded bytes, planet-wide and per 64 × 64 tile (`formation`: each package carries its
/// oldest pass too — six bytes a package, the span coded as its own stream).
#[allow(clippy::too_many_arguments, reason = "a bench's one reading")]
fn encode_tiles(
    run: &Run,
    records: &[(i32, Vec<RecPkg>)],
    belt: &dyn Fn(usize) -> bool,
    uplifted: Option<&[i32]>,
    boundary: Option<&[u32]>,
    dir: &Path,
    tag: &str,
    formation: bool,
) {
    let n = run.lattice.node_count();
    let edge = run.lattice.edge;
    let per_face_tiles = edge.div_ceil(TILE);
    let tiles = 6 * (per_face_tiles * per_face_tiles) as usize;
    let packages: usize = records.iter().map(|(_, p)| p.len()).sum();
    let belts = (0..n).filter(|&i| belt(i)).count();
    // S0's package five bytes (thickness u16 m; pass 9 bits, setting 3, fold 1; share); a formation seven (its first pass's
    // span beside its last — 9 bits more —, and the evaporite's share).
    let per_package = if formation { 7 } else { 5 };
    let raw_total = 3 * n + per_package * packages + 4 * belts;
    println!(
        "  [{tag}] RAW: {:.1} MB planet-wide = B {:.1} MB + counts {:.1} MB + packages {:.1} MB ({per_package} B each) + belt \
         words {:.2} MB ({belts} belt nodes)",
        raw_total as f64 / 1.0e6,
        2.0 * n as f64 / 1.0e6,
        n as f64 / 1.0e6,
        (per_package * packages) as f64 / 1.0e6,
        4.0 * belts as f64 / 1.0e6
    );
    let mut tile_nodes: Vec<Vec<u32>> = vec![Vec::new(); tiles];
    for node in 0..n as u32 {
        let (face, tx, ty) = vd_terrain::artifact::tile_of_node(edge, node);
        let t = (u32::from(face) * per_face_tiles + ty) * per_face_tiles + tx;
        tile_nodes[t as usize].push(node);
    }
    let mut blobs = Vec::new();
    let mut idx = Vec::new();
    let (mut raw_sizes, mut rice_sizes) = (Vec::with_capacity(tiles), Vec::with_capacity(tiles));
    let (mut raw_held, mut rice_held) = (Vec::new(), Vec::new());
    let mut rice_total = 0usize;
    let mut rice_parts = [0usize; 4];
    for nodes in &tile_nodes {
        // The tile's raster: nodes in the tile's row order (the lattice index is row-major inside a face).
        let (_, i0, _) = run.lattice.split(nodes[0]);
        let (_, i1, _) = run.lattice.split(*nodes.last().expect("a node"));
        let w = (i1 - i0 + 1) as usize;
        let h = nodes.len() / w;
        let mut b_rel = Vec::with_capacity(nodes.len());
        let mut count = Vec::with_capacity(nodes.len());
        let (mut thick, mut age, mut set, mut share, mut span, mut evap) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let (mut u_tec, mut d_b) = (Vec::new(), Vec::new());
        for &k in nodes {
            let k = k as usize;
            let (b, pk) = &records[k];
            b_rel.push(b - i32::from(run.world.rows[k].z_m));
            count.push(pk.len() as i32 | (i32::from(belt(k)) << 7));
            for p in pk {
                thick.push(p.thick_m as i32);
                age.push(i32::from(p.age));
                set.push(i32::from(p.setting & SETTING_MASK) | (i32::from(p.setting >> 7) << 3));
                share.push(i32::from(p.share));
                span.push(i32::from(p.age - p.base_age));
                evap.push(i32::from(p.evap));
            }
            if belt(k) {
                u_tec.push(uplifted.map_or(0, |u| u[k] / STEPS));
                d_b.push(boundary.map_or(0, |d| (d[k] / 128).min(65_535) as i32));
            }
        }
        let rice = |q: &[i32], w: usize, h: usize| -> usize {
            if q.is_empty() {
                0
            } else {
                vd_terrain::fine::coder::encode(q, w, h)
                    .expect("the coder holds the field")
                    .len()
            }
        };
        let parts = [
            rice(&b_rel, w, h),
            rice(&count, w, h),
            rice(&thick, thick.len(), 1)
                + rice(&age, age.len(), 1)
                + rice(&set, set.len(), 1)
                + rice(&share, share.len(), 1)
                + if formation {
                    rice(&span, span.len(), 1) + rice(&evap, evap.len(), 1)
                } else {
                    0
                },
            rice(&u_tec, u_tec.len(), 1) + rice(&d_b, d_b.len(), 1),
        ];
        let coded: usize = parts.iter().sum();
        for (a, b) in rice_parts.iter_mut().zip(parts) {
            *a += b;
        }
        rice_total += coded;
        // The tile's raw block, fields apart (the general coders' input).
        let start = blobs.len();
        for v in &b_rel {
            blobs.extend_from_slice(&(*v as i16).to_le_bytes());
        }
        blobs.extend(count.iter().map(|&c| c as u8));
        for v in &thick {
            blobs.extend_from_slice(&(*v as u16).to_le_bytes());
        }
        for (a, s) in age.iter().zip(&set) {
            blobs.extend_from_slice(&((*a as u16) << 4 | (*s as u16)).to_le_bytes());
        }
        blobs.extend(share.iter().map(|&s| s as u8));
        if formation {
            blobs.extend(span.iter().map(|&s| s.min(255) as u8));
            blobs.extend(evap.iter().map(|&s| s as u8));
        }
        for (u, d) in u_tec.iter().zip(&d_b) {
            blobs.extend_from_slice(&(*u as i16).to_le_bytes());
            blobs.extend_from_slice(&(*d as u16).to_le_bytes());
        }
        let raw = blobs.len() - start;
        idx.extend_from_slice(&(raw as u32).to_le_bytes());
        raw_sizes.push(raw as f64);
        rice_sizes.push(coded as f64);
        if !thick.is_empty() {
            raw_held.push(raw as f64);
            rice_held.push(coded as f64);
        }
    }
    std::fs::write(dir.join(format!("{tag}_tiles.bin")), &blobs).expect("the blocks write");
    std::fs::write(dir.join(format!("{tag}_tiles.idx")), &idx).expect("the index writes");
    let kb = |b: f64| b / 1_000.0;
    println!(
        "  [{tag}] RAW PER TILE (the rows {:.1} KB): 50th/90th/max {:.1} / {:.1} / {:.1} KB over all {tiles} tiles; over the {} tiles \
         that hold a package {:.1} / {:.1} / {:.1} KB",
        kb(ROWS_TILE_BYTES as f64),
        kb(pct(&mut raw_sizes.clone(), 0.5)),
        kb(pct(&mut raw_sizes.clone(), 0.9)),
        kb(pct(&mut raw_sizes, 1.0)),
        raw_held.len(),
        kb(pct(&mut raw_held.clone(), 0.5)),
        kb(pct(&mut raw_held.clone(), 0.9)),
        kb(pct(&mut raw_held, 1.0)),
    );
    println!(
        "  [{tag}] CODED, THE ARTIFACT'S OWN CODER (JPEG-LS Rice): {:.1} MB planet-wide ({:.0} % of raw; B−z {:.1} MB, counts {:.1} MB, \
         packages {:.1} MB, belt words {:.2} MB); per tile 50th/90th/max {:.1} / {:.1} / {:.1} KB, over the tiles that hold a \
         package {:.1} / {:.1} / {:.1} KB",
        rice_total as f64 / 1.0e6,
        100.0 * rice_total as f64 / raw_total as f64,
        rice_parts[0] as f64 / 1.0e6,
        rice_parts[1] as f64 / 1.0e6,
        rice_parts[2] as f64 / 1.0e6,
        rice_parts[3] as f64 / 1.0e6,
        kb(pct(&mut rice_sizes.clone(), 0.5)),
        kb(pct(&mut rice_sizes.clone(), 0.9)),
        kb(pct(&mut rice_sizes, 1.0)),
        kb(pct(&mut rice_held.clone(), 0.5)),
        kb(pct(&mut rice_held.clone(), 0.9)),
        kb(pct(&mut rice_held, 1.0)),
    );
    println!(
        "  → {} and {} (raw blocks, fields apart, for a general coder)",
        dir.join(format!("{tag}_tiles.bin")).display(),
        dir.join(format!("{tag}_tiles.idx")).display()
    );
}

// ---- THE MAPS ------------------------------------------------------------------------------------------------------------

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

/// The direction of an even longitude–latitude map's pixel.
fn map_dir(x: u32, y: u32, w: u32, h: u32) -> vd_core::glam::DVec3 {
    let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
    let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(w);
    vd_core::glam::DVec3::new(
        lat.to_radians().cos() * lon.to_radians().cos(),
        lat.to_radians().cos() * lon.to_radians().sin(),
        lat.to_radians().sin(),
    )
}

/// A node-by-node map: `f` the pixel's colour from its node and whether the node is sea; the coast drawn dark.
fn node_map(run: &Run, w: u32, path: &Path, f: &dyn Fn(usize) -> [u8; 3]) {
    let h = w / 2;
    let mut img = image::RgbImage::new(w, h);
    let mut sea_px = vec![false; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = vd_bins::drainage_gates::node_under(&run.lattice, map_dir(x, y, w, h)) as usize;
            let mut px = f(i);
            if run.sea(i) {
                px = [px[0] / 2 + 20, px[1] / 2 + 30, px[2] / 2 + 55];
            }
            sea_px[(y * w + x) as usize] = run.sea(i);
            img.put_pixel(x, y, image::Rgb(px));
        }
    }
    for y in 1..h {
        for x in 1..w {
            let k = (y * w + x) as usize;
            if (sea_px[k] != sea_px[k - 1]) | (sea_px[k] != sea_px[k - w as usize]) {
                img.put_pixel(x, y, image::Rgb([20, 20, 30]));
            }
        }
    }
    img.save(path).expect("the map writes");
    println!("  map {}", path.display());
}

/// ★ THE ROWS' CATMULL–ROM STENCIL at a direction (the drawn ground's own kernel, `vd_recipe::macro_field::catmull_rom_16`
/// in its float form here: the bench's read): the sixteen nodes and their weights.
fn stencil(lattice: &MacroLattice, d: vd_core::glam::DVec3) -> [(u32, f64); 16] {
    let dd = [d.x, d.y, d.z];
    let face = vd_seed::bend::face_of(dd);
    let (t, s) = vd_seed::bend::face_coords(face, dd);
    let edge = f64::from(lattice.edge);
    let fi = (vd_seed::bend::unbend(t) + 1.0) * 0.5 * edge - 0.5;
    let fj = (vd_seed::bend::unbend(s) + 1.0) * 0.5 * edge - 0.5;
    let (ni, nj) = (fi.floor(), fj.floor());
    let cr = |t: f64| {
        let (t2, t3) = (t * t, t * t * t);
        [
            0.5 * (-t3 + 2.0 * t2 - t),
            0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
            0.5 * (-3.0 * t3 + 4.0 * t2 + t),
            0.5 * (t3 - t2),
        ]
    };
    let (wa, wb) = (cr(fi - ni), cr(fj - nj));
    let mut out = [(0u32, 0.0f64); 16];
    for row in 0..4 {
        for c in 0..4 {
            let node = vd_terrain::artifact::node_at(
                lattice,
                face,
                ni as i64 + c as i64 - 1,
                nj as i64 + row as i64 - 1,
            );
            out[row * 4 + c] = (node, wa[c] * wb[row]);
        }
    }
    out
}

/// What the outcrop rule reads at the ground (§4.1, the bench's float form): the basement (oceanic or not) or a package's
/// setting byte.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AtGround {
    Basement { oceanic: bool },
    Package { setting: u8, share: u8 },
}

/// The key that orders a pass's packages by the pass's steps (craters, talus, ice, the sweep, the sea floor): by setting
/// (the design's §4.1 read literally, a package a setting), or `grouped` by the LAW that laid it (the sweep's river, lake and
/// closed basin one package; the sea floor's shelf and deep sea one package), its setting then chosen at the point.
fn key_of(p: &Pkg, grouped: bool) -> u32 {
    let rank = match (p.setting & SETTING_MASK, grouped) {
        (SETTING_EJECTA, _) => 0,
        (SETTING_TALUS, _) => 1,
        (SETTING_TILL, _) => 2,
        (SETTING_RIVER | SETTING_LAKE | SETTING_CLOSED, true) => 3,
        (SETTING_SHELF | SETTING_DEEP_SEA, true) => 4,
        (SETTING_RIVER, false) => 3,
        (SETTING_LAKE, false) => 4,
        (SETTING_CLOSED, false) => 5,
        (SETTING_SHELF, false) => 6,
        _ => 7,
    };
    u32::from(p.age) * 8 + rank
}

/// The basement's kind at a stencil: the crust share (0 oceanic, 255 continental) on the rows' kernel, oceanic under its
/// half — the share's own contour, never a node's square.
fn oceanic_at(run: &Run, st: &[(u32, f64); 16]) -> bool {
    let share: f64 = st
        .iter()
        .map(|&(k, w)| w * f64::from(run.crust[k as usize]))
        .sum();
    share < 127.5
}

/// ★ THE OUTCROP RULE AT THE GROUND on the rows' kernel (§4.1 steps 1, 2 and 4; no fold lift, no units): the isochrons of
/// every key in the sixteen columns interpolated with the drawn ground's weights — a package absent at a node is nought
/// thick there, so it pinches out between nodes —, the point half a metre under the interpolated ground, the youngest
/// package whose interpolated base lies under it; under the interpolated base, the basement by the crust share's
/// interpolated half.
///
/// `grouped`: the key by the law ([`key_of`]) and the setting inside it at the point by the fields that decide it — the
/// sea floor's by its depth law's share interpolated (deep where it rounds to nought), the sweep's a lake where the rows'
/// standing water stands over the interpolated ground, else the river's or the closed basin's by their nodes' weights.
fn outcrop(
    run: &Run,
    ground: &[i32],
    water: &[f64],
    d: vd_core::glam::DVec3,
    grouped: bool,
) -> AtGround {
    let key = |p: &Pkg| key_of(p, grouped);
    let st = stencil(&run.lattice, d);
    let h: f64 = st
        .iter()
        .map(|&(k, w)| w * f64::from(ground[k as usize]))
        .sum::<f64>()
        - 8.0;
    let hb: f64 = st
        .iter()
        .map(|&(k, w)| w * f64::from(run.col.base[k as usize]))
        .sum();
    if h < hb {
        return AtGround::Basement {
            oceanic: oceanic_at(run, &st),
        };
    }
    let mut keys: Vec<u32> = st
        .iter()
        .flat_map(|&(k, _)| run.col.of(k as usize).iter().map(key))
        .collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.is_empty() {
        return AtGround::Basement {
            oceanic: oceanic_at(run, &st),
        };
    }
    // Each node's isochron at a key: the top of its topmost package keyed at or under it, or its base.
    let iso = |k: usize, kk: u32| -> f64 {
        let pk = run.col.of(k);
        let mut top =
            i64::from(run.col.base[k]) + pk.iter().map(|p| i64::from(p.thick)).sum::<i64>();
        for p in pk.iter().rev() {
            if key(p) <= kk {
                return top as f64;
            }
            top -= i64::from(p.thick);
        }
        f64::from(run.col.base[k])
    };
    let surface = |kk: u32| -> f64 { st.iter().map(|&(k, w)| w * iso(k as usize, kk)).sum() };
    let mut under = hb;
    let mut found = keys[0];
    for &kk in &keys {
        if under <= h {
            found = kk;
        }
        under = surface(kk);
    }
    // The setting of the found key, by the nodes that hold it (their weights' sign kept).
    let (mut best, mut best_w, mut share) = (found & 7, f64::MIN, 0u8);
    let mut holders: Vec<(f64, Pkg)> = Vec::new();
    for &(k, w) in &st {
        if let Some(p) = run.col.of(k as usize).iter().find(|p| key(p) == found) {
            holders.push((w, *p));
            if w > best_w {
                best = u32::from(p.setting);
                best_w = w;
                share = p.share;
            }
        }
    }
    if grouped {
        let mean_share = |of: &dyn Fn(&Pkg) -> bool| -> Option<f64> {
            let (sw, sv) = holders
                .iter()
                .filter(|(_, p)| of(p))
                .fold((0.0, 0.0), |(a, b), (w, p)| {
                    (a + w, b + w * f64::from(p.share))
                });
            (sw > 0.25).then(|| sv / sw)
        };
        let fold = best as u8 & PACKAGE_FOLDED;
        match found & 7 {
            4 => {
                let s = mean_share(&|_| true).unwrap_or(f64::from(share));
                let setting = if s < 0.5 {
                    SETTING_DEEP_SEA
                } else {
                    SETTING_SHELF
                };
                return AtGround::Package {
                    setting: setting | fold,
                    share: s.round().clamp(0.0, 255.0) as u8,
                };
            }
            3 => {
                let wet: f64 = st.iter().map(|&(k, w)| w * water[k as usize]).sum();
                let dry: f64 = st
                    .iter()
                    .map(|&(k, w)| w * f64::from(ground[k as usize]) / f64::from(STEPS))
                    .sum();
                if wet > dry + 0.5 {
                    return AtGround::Package {
                        setting: SETTING_LAKE | fold,
                        share: 0,
                    };
                }
                let weight = |s: u8| -> f64 {
                    holders
                        .iter()
                        .filter(|(_, p)| p.setting & SETTING_MASK == s)
                        .map(|(w, _)| w)
                        .sum()
                };
                let setting = if weight(SETTING_CLOSED) > weight(SETTING_RIVER) {
                    SETTING_CLOSED
                } else {
                    SETTING_RIVER
                };
                let s = mean_share(&|p| p.setting & SETTING_MASK == setting)
                    .unwrap_or(f64::from(share));
                return AtGround::Package {
                    setting: setting | fold,
                    share: s.round().clamp(0.0, 255.0) as u8,
                };
            }
            _ => {}
        }
    }
    AtGround::Package {
        setting: best as u8,
        share,
    }
}

// ---- S0'S FAULT 3: THE ROCK AT A POINT BY ITS CLASS (2026-11-12) ---------------------------------------------------------

/// The rock classes the drawing shows (B233: a boundary between kinds of terrain): the basement's granite and basalt, the
/// cover's sandstone, shale and evaporite, the craters' breccia, the talus' scree, the ice's till.
const CLASS_NAMES: [&str; 8] = [
    "granite",
    "basalt",
    "sandstone",
    "shale",
    "evaporite",
    "breccia",
    "scree",
    "till",
];
const CLASS_RGB: [[u8; 3]; 8] = [
    GRANITE_RGB,
    BASALT_RGB,
    [235, 205, 120],
    [110, 125, 105],
    [245, 240, 230],
    [140, 115, 100],
    [175, 175, 175],
    [170, 140, 200],
];

/// A package's rock class by its fields (a formation's: the sand and evaporite shares; S0's: its setting and share).
fn class_of(setting: u8, share: f64, evap: f64) -> u8 {
    match setting & SETTING_MASK {
        SETTING_EJECTA => 5,
        SETTING_TALUS => 6,
        SETTING_TILL => 7,
        _ if evap >= 127.5 => 4,
        _ if share >= 127.5 => 2,
        _ => 3,
    }
}

/// The point's rock: its class and, for the cover, its interpolated sand and evaporite shares (`0..=255`).
#[derive(Clone, Copy)]
struct PointRock {
    class: u8,
    share: f64,
    evap: f64,
    /// The package's setting byte (`0xFF` on the basement).
    setting: u8,
}

impl PointRock {
    /// The KIND the drawing draws with a hard contact: the basement's granite or basalt, the land's or the sea's cover (its
    /// sand and mud interfinger by the units, never a line), the ejecta, the talus, the till.
    fn kind(self) -> u8 {
        if self.setting == 0xFF {
            return self.class;
        }
        match self.setting & SETTING_MASK {
            SETTING_RIVER | SETTING_LAKE | SETTING_CLOSED => 2,
            SETTING_SHELF | SETTING_DEEP_SEA => 3,
            s => s,
        }
    }

    fn rgb(self) -> [u8; 3] {
        if self.class < 2 || self.class > 4 {
            return CLASS_RGB[usize::from(self.class)];
        }
        let (s, e) = (self.share / 255.0, self.evap / 255.0);
        let mix = |a: [u8; 3], b: [u8; 3], f: f64| -> [u8; 3] {
            [0, 1, 2].map(|k| (f64::from(a[k]) + (f64::from(b[k]) - f64::from(a[k])) * f) as u8)
        };
        mix(mix(CLASS_RGB[3], CLASS_RGB[2], s), CLASS_RGB[4], e)
    }
}

/// The node-by-node rock (the top package, or the basement by the node's crust).
fn node_rock(run: &Run, i: usize) -> PointRock {
    match run.col.of(i).last() {
        Some(p) => PointRock {
            class: class_of(p.setting, f64::from(p.share), f64::from(p.evap)),
            share: f64::from(p.share),
            evap: f64::from(p.evap),
            setting: p.setting,
        },
        None => PointRock {
            class: u8::from(run.crust[i] < 128),
            share: 0.0,
            evap: 0.0,
            setting: 0xFF,
        },
    }
}

/// ★ THE ROCK AT A POINT on the rows' kernel. S0's column: [`outcrop`] grouped by the law. The formations' column: the same
/// isochrons (each node's top of its youngest package keyed at or under a key, the keys by system and last pass), the point
/// in the youngest formation whose interpolated base lies under it, and its FIELDS interpolated — the sand and evaporite
/// shares of each stencil node's formation of the same system at that isochron, by the drawn ground's weights — so the
/// class changes where the fields cross, not where a node's own class changes.
fn rock_at_point(run: &Run, ground: &[i32], water: &[f64], d: vd_core::glam::DVec3) -> PointRock {
    if !run.col.formations {
        return match outcrop(run, ground, water, d, true) {
            AtGround::Basement { oceanic } => PointRock {
                class: u8::from(oceanic),
                share: 0.0,
                evap: 0.0,
                setting: 0xFF,
            },
            AtGround::Package { setting, share } => {
                let evap = if setting & SETTING_MASK == SETTING_CLOSED {
                    f64::from(share)
                } else {
                    0.0
                };
                let sand = if matches!(setting & SETTING_MASK, SETTING_RIVER | SETTING_SHELF) {
                    f64::from(share)
                } else {
                    0.0
                };
                PointRock {
                    class: class_of(setting, sand, evap),
                    share: sand,
                    evap,
                    setting,
                }
            }
        };
    }
    // ★ THE FORMATIONS' AGE MODEL: each node's isochron at a time `t` (passes, pass `p` the interval `(p, p + 1]`) is its
    // base under its first formation, rises through each formation at its own even rate over the formation's span, and
    // stands at a formation's top through a gap; the point's time is where the interpolated isochron reaches it; its rock
    // the system most of the stencil's weight holds at that time, its fields that system's nodes' interpolated shares.
    let st = stencil(&run.lattice, d);
    let h: f64 = st
        .iter()
        .map(|&(k, w)| w * f64::from(ground[k as usize]))
        .sum::<f64>()
        - 8.0;
    let hb: f64 = st
        .iter()
        .map(|&(k, w)| w * f64::from(run.col.base[k as usize]))
        .sum();
    let basement = PointRock {
        class: u8::from(oceanic_at(run, &st)),
        share: 0.0,
        evap: 0.0,
        setting: 0xFF,
    };
    if h < hb {
        return basement;
    }
    // Each stencil node's formations as (start, end, bottom, top, package), starts kept monotone.
    let models: Vec<Vec<(f64, f64, f64, f64, Pkg)>> = st
        .iter()
        .map(|&(k, _)| {
            let mut out = Vec::new();
            let mut bottom = f64::from(run.col.base[k as usize]);
            let mut end = 0.0f64;
            for p in run.col.of(k as usize) {
                let start = f64::from(p.first).max(end);
                let stop = (f64::from(p.age) + 1.0).max(start + 1.0e-3);
                let top = bottom + f64::from(p.thick);
                out.push((start, stop, bottom, top, *p));
                bottom = top;
                end = stop;
            }
            out
        })
        .collect();
    let iso = |m: &[(f64, f64, f64, f64, Pkg)], base: f64, t: f64| -> f64 {
        let mut h = base;
        for &(start, stop, bottom, top, _) in m {
            if t <= start {
                return h;
            }
            if t < stop {
                return bottom + (top - bottom) * (t - start) / (stop - start);
            }
            h = top;
        }
        h
    };
    let surface = |t: f64| -> f64 {
        st.iter()
            .zip(&models)
            .map(|(&(k, w), m)| w * iso(m, f64::from(run.col.base[k as usize]), t))
            .sum()
    };
    let t_end = models
        .iter()
        .filter_map(|m| m.last().map(|f| f.1))
        .fold(0.0f64, f64::max);
    if t_end <= 0.0 {
        return basement;
    }
    let (mut lo, mut hi) = (0.0f64, t_end);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if surface(mid) <= h {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = 0.5 * (lo + hi);
    // At that time, each node's formation (the one whose span holds `t`, else the latest begun before it).
    let mut weight = [0.0f64; 8];
    let mut fields = [(0.0f64, 0.0f64, 0.0f64); 8];
    let mut fold = [0.0f64; 8];
    for (&(_, w), m) in st.iter().zip(&models) {
        let Some(&(_, _, _, _, p)) = m.iter().rev().find(|f| f.0 < t) else {
            continue;
        };
        let sys = usize::from(p.setting & SETTING_MASK);
        weight[sys] += w;
        fields[sys].0 += w;
        fields[sys].1 += w * f64::from(p.share);
        fields[sys].2 += w * f64::from(p.evap);
        if p.setting & PACKAGE_FOLDED != 0 {
            fold[sys] += w;
        }
    }
    let Some(sys) = (0..8).max_by(|&a, &b| weight[a].total_cmp(&weight[b])) else {
        return basement;
    };
    if weight[sys] <= 0.0 {
        return basement;
    }
    let (sw, ss, se) = fields[sys];
    let (share, evap) = ((ss / sw).clamp(0.0, 255.0), (se / sw).clamp(0.0, 255.0));
    PointRock {
        class: class_of(sys as u8, share, evap),
        share,
        evap,
        setting: sys as u8,
    }
}

/// ★ THE CLOSE-UPS AT FIXED NODES (S0's fault 3, before and after on the same ground): a square `span_m` wide, three panels
/// under the ground's hillshade — the node-by-node class (left), the class at each point on the kernel (middle), the point's
/// fields as colour (right) — and the B233 reading: of the pixel pairs whose class differs (a contact), the share that lies
/// on a node cell's edge (the pair's two pixels under two nodes), against the share of all pixel pairs that do (chance). A
/// contact drawn by the lattice reads near 100 %; one that follows the ground's fields reads near chance.
fn close(planet: u64, dir: &Path, tag: &str, nodes: &[u32], out: &Path) {
    let run = Run::load(planet, dir);
    let ground: Vec<i32> = (0..run.lattice.node_count())
        .map(|i| {
            if run.col.of(i).is_empty() {
                i32::from(run.world.rows[i].z_m) * STEPS
            } else {
                run.col.top(i)
            }
        })
        .collect();
    let water: Vec<f64> = run
        .world
        .rows
        .iter()
        .map(|r| {
            if r.water_m == vd_terrain::artifact::DRY_M {
                f64::from(r.z_m)
            } else {
                f64::from(r.water_m.max(r.z_m))
            }
        })
        .collect();
    std::fs::create_dir_all(out).expect("the folder");
    let (span_m, px) = (160_000.0, 480u32);
    let cell_m = span_m / f64::from(px);
    let mut totals = [0usize; 15];
    // The hard contacts by the pair of kinds: [pairs, on a node's edge, on a kernel line].
    let mut by_pair: std::collections::BTreeMap<(u8, u8), [usize; 3]> =
        std::collections::BTreeMap::new();
    for &at in nodes {
        let dirs = close_dirs(&run, at, span_m, px);
        let ground_h: Vec<f64> = dirs
            .iter()
            .map(|&d| {
                stencil(&run.lattice, d)
                    .iter()
                    .map(|&(k, w)| w * f64::from(ground[k as usize]) / f64::from(STEPS))
                    .sum()
            })
            .collect();
        let node: Vec<u32> = dirs
            .iter()
            .map(|&d| vd_bins::drainage_gates::node_under(&run.lattice, d))
            .collect();
        // The kernel's own cell (its sixteen nodes change where `floor(fi)` or `floor(fj)` does: the lines through the
        // nodes) and the law-4 block (4 × 4 nodes, 32.8 km) of the node under the pixel.
        let kernel: Vec<(u8, i64, i64)> = dirs
            .iter()
            .map(|&d| {
                let dd = [d.x, d.y, d.z];
                let face = vd_seed::bend::face_of(dd);
                let (t, s) = vd_seed::bend::face_coords(face, dd);
                let e = f64::from(run.lattice.edge);
                let fi = (vd_seed::bend::unbend(t) + 1.0) * 0.5 * e - 0.5;
                let fj = (vd_seed::bend::unbend(s) + 1.0) * 0.5 * e - 0.5;
                (face.index() as u8, fi.floor() as i64, fj.floor() as i64)
            })
            .collect();
        let block: Vec<(u8, i32, i32)> = node
            .iter()
            .map(|&k| {
                let (f, i, j) = run.lattice.split(k);
                (f.index() as u8, i >> 2, j >> 2)
            })
            .collect();
        let point: Vec<PointRock> = dirs
            .iter()
            .map(|&d| rock_at_point(&run, &ground, &water, d))
            .collect();
        let by_node: Vec<PointRock> = node.iter().map(|&k| node_rock(&run, k as usize)).collect();
        let mut img = image::RgbImage::new(3 * px + 16, px);
        // [pairs, pairs on a node's edge, kernel contacts, kernel contacts on a node's edge, node-by-node contacts, pairs on a
        // kernel line, kernel contacts on one, pairs on a block's edge, kernel contacts on one]
        let mut c = [0usize; 15];
        // The control: the drawn ground's own coast (the kernel's ground against the sea's level), read the same way.
        let sea_m = f64::from(run.world.sea_m);
        let wet: Vec<bool> = ground_h.iter().map(|&g| g < sea_m).collect();
        let mut classes = [0usize; 8];
        for y in 0..px {
            for x in 0..px {
                let k = (y * px + x) as usize;
                let left = if x > 0 { ground_h[k - 1] } else { ground_h[k] };
                let upv = if y > 0 {
                    ground_h[k - px as usize]
                } else {
                    ground_h[k]
                };
                let shade = (1.0 + ((ground_h[k] - left) - (ground_h[k] - upv)) / cell_m * 2.0)
                    .clamp(0.55, 1.25);
                let sea = run.sea(node[k] as usize);
                let lit = |c: [u8; 3]| {
                    let c = c.map(|v| (f64::from(v) * shade).clamp(0.0, 255.0) as u8);
                    if sea {
                        [c[0] / 2 + 20, c[1] / 2 + 30, c[2] / 2 + 55]
                    } else {
                        c
                    }
                };
                img.put_pixel(
                    x,
                    y,
                    image::Rgb(lit(CLASS_RGB[usize::from(by_node[k].class)])),
                );
                img.put_pixel(
                    px + 8 + x,
                    y,
                    image::Rgb(lit(CLASS_RGB[usize::from(point[k].class)])),
                );
                img.put_pixel(2 * px + 16 + x, y, image::Rgb(lit(point[k].rgb())));
                classes[usize::from(point[k].class)] += 1;
                for m in [(x > 0).then(|| k - 1), (y > 0).then(|| k - px as usize)]
                    .into_iter()
                    .flatten()
                {
                    let edge = node[m] != node[k];
                    let line = kernel[m] != kernel[k];
                    let bedge = block[m] != block[k];
                    c[0] += 1;
                    c[1] += usize::from(edge);
                    c[5] += usize::from(line);
                    c[7] += usize::from(bedge);
                    if point[m].class != point[k].class {
                        c[2] += 1;
                        c[3] += usize::from(edge);
                        c[6] += usize::from(line);
                        c[8] += usize::from(bedge);
                    }
                    c[4] += usize::from(by_node[m].class != by_node[k].class);
                    if point[m].kind() != point[k].kind() {
                        c[9] += 1;
                        c[10] += usize::from(edge);
                        c[11] += usize::from(line);
                        let (a, b) = (point[m].kind(), point[k].kind());
                        let e = by_pair.entry((a.min(b), a.max(b))).or_insert([0; 3]);
                        e[0] += 1;
                        e[1] += usize::from(edge);
                        e[2] += usize::from(line);
                    }
                    if wet[m] != wet[k] {
                        c[12] += 1;
                        c[13] += usize::from(edge);
                        c[14] += usize::from(line);
                    }
                }
            }
        }
        for (t, v) in totals.iter_mut().zip(c) {
            *t += v;
        }
        let path = out.join(format!("{tag}_close_{at}.png"));
        img.save(&path).expect("the close-up writes");
        let mix: Vec<String> = classes
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > 0)
            .map(|(k, &v)| {
                format!(
                    "{} {:.0} %",
                    CLASS_NAMES[k],
                    100.0 * v as f64 / f64::from(px * px)
                )
            })
            .collect();
        let pc = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
        println!(
            "  node {at} ({:.0} km, {:.0} m a pixel): kernel contacts {} pixel pairs — on a node's edge {:.1} % (chance {:.1} %), on a \
             kernel line {:.1} % (chance {:.1} %), on a law-4 block's edge {:.1} % (chance {:.1} %); node by node {} pairs; classes \
             {} → {}",
            span_m / 1_000.0,
            cell_m,
            c[2],
            pc(c[3], c[2]),
            pc(c[1], c[0]),
            pc(c[6], c[2]),
            pc(c[5], c[0]),
            pc(c[8], c[2]),
            pc(c[7], c[0]),
            c[4],
            mix.join(", "),
            path.display()
        );
        println!(
            "      the hard contacts (kinds: basement, land cover, sea cover, ejecta, talus): {} pairs — on a node's edge {:.1} %, on a \
             kernel line {:.1} %",
            c[9],
            pc(c[10], c[9]),
            pc(c[11], c[9])
        );
    }
    let pc = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "  [{tag}] ALL: kernel contacts {} pixel pairs — on a node's edge {:.1} % (chance {:.1} %), on a kernel line {:.1} % (chance \
         {:.1} %), on a law-4 block's edge {:.1} % (chance {:.1} %); node by node {}",
        totals[2],
        pc(totals[3], totals[2]),
        pc(totals[1], totals[0]),
        pc(totals[6], totals[2]),
        pc(totals[5], totals[0]),
        pc(totals[8], totals[2]),
        pc(totals[7], totals[0]),
        totals[4]
    );
    println!(
        "  [{tag}] ALL, THE HARD CONTACTS: {} pairs — on a node's edge {:.1} % (chance {:.1} %), on a kernel line {:.1} % (chance \
         {:.1} %)",
        totals[9],
        pc(totals[10], totals[9]),
        pc(totals[1], totals[0]),
        pc(totals[11], totals[9]),
        pc(totals[5], totals[0])
    );
    let kind_names = [
        "granite",
        "basalt",
        "land cover",
        "sea cover",
        "-",
        "breccia",
        "scree",
        "till",
    ];
    for ((a, b), v) in &by_pair {
        println!(
            "    {} | {}: {} pairs, on a node's edge {:.1} %, on a kernel line {:.1} %",
            kind_names[usize::from(*a)],
            kind_names[usize::from(*b)],
            v[0],
            pc(v[1], v[0]),
            pc(v[2], v[0])
        );
    }
    println!(
        "  [{tag}] THE CONTROL, the drawn ground's coast on the same kernel: {} pairs — on a node's edge {:.1} %, on a kernel line \
         {:.1} %",
        totals[12],
        pc(totals[13], totals[12]),
        pc(totals[14], totals[12])
    );
}

fn at_ground_rgb(a: AtGround) -> [u8; 3] {
    match a {
        AtGround::Basement { oceanic: true } => BASALT_RGB,
        AtGround::Basement { oceanic: false } => GRANITE_RGB,
        AtGround::Package { setting, share } => setting_rgb(setting, share),
    }
}

/// The node-by-node rock at the ground: the top package, or the basement by the node's crust.
fn node_at_ground(run: &Run, i: usize) -> AtGround {
    match run.col.of(i).last() {
        Some(p) => AtGround::Package {
            setting: p.setting,
            share: p.share,
        },
        None => AtGround::Basement {
            oceanic: run.crust[i] < 128,
        },
    }
}

/// A close-up's pixel directions: a square `span_m` wide about node `at`, `px` pixels a side, on its tangent plane.
fn close_dirs(run: &Run, at: u32, span_m: f64, px: u32) -> Vec<vd_core::glam::DVec3> {
    let c = vd_core::glam::DVec3::from(vd_terrain::units::unit_of_direction(
        run.lattice.direction(at),
    ));
    let up = if c.z.abs() < 0.9 {
        vd_core::glam::DVec3::Z
    } else {
        vd_core::glam::DVec3::X
    };
    let e1 = up.cross(c).normalize();
    let e2 = c.cross(e1);
    let r = run.body.radius_m();
    let mut out = Vec::with_capacity((px * px) as usize);
    for y in 0..px {
        for x in 0..px {
            let u = (f64::from(x) + 0.5) / f64::from(px) - 0.5;
            let v = 0.5 - (f64::from(y) + 0.5) / f64::from(px);
            out.push((c + e1 * (u * span_m / r) + e2 * (v * span_m / r)).normalize());
        }
    }
    out
}

/// The close-up at a stand, three panels under the ground's hillshade: node by node (left), the outcrop rule on the rows'
/// kernel keyed by setting (middle, §4.1 as written), and keyed by the law with the setting chosen at the point (right).
fn close_up(
    run: &Run,
    ground: &[i32],
    at: u32,
    name: &str,
    dir: &Path,
    tag: &str,
) -> (usize, usize) {
    let (span_m, px) = (160_000.0, 480u32);
    let dirs = close_dirs(run, at, span_m, px);
    let ground_h: Vec<f64> = dirs
        .iter()
        .map(|&d| {
            stencil(&run.lattice, d)
                .iter()
                .map(|&(k, w)| w * f64::from(ground[k as usize]) / f64::from(STEPS))
                .sum()
        })
        .collect();
    // The standing water over each node (metres), its ground where none stands.
    let water: Vec<f64> = run
        .world
        .rows
        .iter()
        .map(|r| {
            if r.water_m == vd_terrain::artifact::DRY_M {
                f64::from(r.z_m)
            } else {
                f64::from(r.water_m.max(r.z_m))
            }
        })
        .collect();
    let mut img = image::RgbImage::new(3 * px + 16, px);
    let (mut changes_node, mut changes_cr, mut changes_g) = (0usize, 0usize, 0usize);
    let mut prev_row_n: Vec<AtGround> = Vec::new();
    let mut prev_row_c: Vec<AtGround> = Vec::new();
    let mut prev_row_g: Vec<AtGround> = Vec::new();
    let cell_m = span_m / f64::from(px);
    for y in 0..px {
        let mut row_n = Vec::with_capacity(px as usize);
        let mut row_c = Vec::with_capacity(px as usize);
        let mut row_g = Vec::with_capacity(px as usize);
        for x in 0..px {
            let k = (y * px + x) as usize;
            let d = dirs[k];
            let node = vd_bins::drainage_gates::node_under(&run.lattice, d) as usize;
            let an = node_at_ground(run, node);
            let ac = outcrop(run, ground, &water, d, false);
            let ag = outcrop(run, ground, &water, d, true);
            // The hillshade from the north-west, by the interpolated ground.
            let left = if x > 0 { ground_h[k - 1] } else { ground_h[k] };
            let upv = if y > 0 {
                ground_h[k - px as usize]
            } else {
                ground_h[k]
            };
            let shade = (1.0 + ((ground_h[k] - left) - (ground_h[k] - upv)) / cell_m * 2.0)
                .clamp(0.55, 1.25);
            let lit = |c: [u8; 3]| c.map(|v| (f64::from(v) * shade).clamp(0.0, 255.0) as u8);
            let mut pn = lit(at_ground_rgb(an));
            if run.sea(node) {
                pn = [pn[0] / 2 + 20, pn[1] / 2 + 30, pn[2] / 2 + 55];
            }
            let mut pc = lit(at_ground_rgb(ac));
            if run.sea(node) {
                pc = [pc[0] / 2 + 20, pc[1] / 2 + 30, pc[2] / 2 + 55];
            }
            let mut pg = lit(at_ground_rgb(ag));
            if run.sea(node) {
                pg = [pg[0] / 2 + 20, pg[1] / 2 + 30, pg[2] / 2 + 55];
            }
            img.put_pixel(x, y, image::Rgb(pn));
            img.put_pixel(px + 8 + x, y, image::Rgb(pc));
            img.put_pixel(2 * px + 16 + x, y, image::Rgb(pg));
            if x > 0 {
                changes_node += usize::from(row_n[x as usize - 1] != an);
                changes_cr += usize::from(row_c[x as usize - 1] != ac);
                changes_g += usize::from(row_g[x as usize - 1] != ag);
            }
            if y > 0 {
                changes_node += usize::from(prev_row_n[x as usize] != an);
                changes_cr += usize::from(prev_row_c[x as usize] != ac);
                changes_g += usize::from(prev_row_g[x as usize] != ag);
            }
            row_n.push(an);
            row_c.push(ac);
            row_g.push(ag);
        }
        prev_row_n = row_n;
        prev_row_c = row_c;
        prev_row_g = row_g;
    }
    let path = dir.join(format!("{tag}_close_{name}.png"));
    img.save(&path).expect("the close-up writes");
    println!(
        "  close-up {name} (node {at}, {:.0} km, {:.0} m a pixel): {} — contact pixels node by node {changes_node}, on the \
         kernel by setting {changes_cr}, on the kernel by law {changes_g}",
        span_m / 1_000.0,
        cell_m,
        path.display()
    );
    (changes_node, changes_cr)
}

/// ★ A STRAIGHT-EDGE READING on a node-scale field: of the edges between unlike neighbours, the share that runs along one
/// lattice direction over `run_len` nodes in a row (a contact drawn by the lattice is long and straight; a contact that
/// follows the ground turns). Returns (contact edges, edges in straight runs of `run_len` or more).
fn straight_runs(
    lattice: &MacroLattice,
    class: &dyn Fn(usize) -> u8,
    run_len: usize,
) -> (usize, usize) {
    let edge = lattice.edge as i32;
    let (mut contacts, mut straight) = (0usize, 0usize);
    for face in 0..6u8 {
        let f = vd_seed::bend::Face::from_index(face).expect("a face");
        // Horizontal contacts (between (i, j) and (i, j + 1)) along i, and vertical along j.
        for axis in 0..2 {
            for a in 0..edge - 1 {
                let mut run = 0usize;
                for b in 0..edge {
                    let (p, q) = if axis == 0 {
                        (lattice.index(f, b, a), lattice.index(f, b, a + 1))
                    } else {
                        (lattice.index(f, a, b), lattice.index(f, a + 1, b))
                    };
                    if class(p as usize) != class(q as usize) {
                        contacts += 1;
                        run += 1;
                    } else {
                        if run >= run_len {
                            straight += run;
                        }
                        run = 0;
                    }
                }
                if run >= run_len {
                    straight += run;
                }
            }
        }
    }
    (contacts, straight)
}

fn map(planet: u64, dir: &Path, tag: &str, map_w: u32) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    // The ground each node stands at: the column's top where it holds rock, the world's row otherwise (the basement bare).
    let ground: Vec<i32> = (0..n)
        .map(|i| {
            if run.col.of(i).is_empty() {
                i32::from(run.world.rows[i].z_m) * STEPS
            } else {
                run.col.top(i)
            }
        })
        .collect();
    let mismatch = (0..n)
        .filter(|&i| {
            !run.col.of(i).is_empty()
                && (ground[i] / STEPS - i32::from(run.world.rows[i].z_m)).abs() > 1
        })
        .count();
    println!(
        "Planet({planet}) [{tag}]: the column's tops against the world's rows: {mismatch} covered nodes more than a metre apart"
    );
    let thick_m = |i: usize| f64::from(run.col.top(i) - run.col.base[i]) / f64::from(STEPS);
    node_map(
        &run,
        map_w,
        &dir.join(format!("{tag}_col_cover.png")),
        &|i| {
            if run.col.of(i).is_empty() {
                if run.crust[i] < 128 {
                    BASALT_RGB
                } else {
                    GRANITE_RGB
                }
            } else {
                let f = (thick_m(i).max(1.0).log10() / 5_000f64.log10()).clamp(0.0, 1.0);
                let lerp = |a: f64, b: f64| (a + (b - a) * f) as u8;
                [lerp(245.0, 110.0), lerp(235.0, 70.0), lerp(190.0, 30.0)]
            }
        },
    );
    node_map(
        &run,
        map_w,
        &dir.join(format!("{tag}_col_packages.png")),
        &|i| {
            let (_, pk, _) = record_of(&run.col, i);
            if pk.is_empty() {
                [120, 120, 120]
            } else {
                // 1 package pale yellow … 64 and more dark violet, by the logarithm.
                let f = ((pk.len() as f64).log2() / 6.0).clamp(0.0, 1.0);
                let lerp = |a: f64, b: f64| (a + (b - a) * f) as u8;
                [lerp(250.0, 60.0), lerp(240.0, 20.0), lerp(150.0, 110.0)]
            }
        },
    );
    node_map(
        &run,
        map_w,
        &dir.join(format!("{tag}_col_surface.png")),
        &|i| at_ground_rgb(node_at_ground(&run, i)),
    );
    // The base against the ground: under it where cover stands (blue, by the cover's depth), over it where the basement is
    // bare (red, the rock worn off since the cover's last base), on a log ramp 10 m … 10 km.
    node_map(
        &run,
        map_w,
        &dir.join(format!("{tag}_col_base.png")),
        &|i| {
            let d = f64::from(ground[i] - run.col.base[i]) / f64::from(STEPS);
            let f = (d.abs().max(10.0).log10() - 1.0).clamp(0.0, 3.0) / 3.0;
            let lerp = |a: f64, b: f64| (a + (b - a) * f) as u8;
            if d > 0.5 {
                [lerp(225.0, 20.0), lerp(235.0, 60.0), lerp(250.0, 160.0)]
            } else if d < -0.5 {
                [lerp(250.0, 150.0), lerp(225.0, 20.0), lerp(215.0, 20.0)]
            } else {
                [240, 240, 240]
            }
        },
    );
    // ★ B233: straight contacts along the lattice, node by node, for each contact the column implies.
    let class_cover = |i: usize| u8::from(!run.col.of(i).is_empty());
    let class_crust = |i: usize| u8::from(run.crust[i] < 128);
    let class_setting = |i: usize| match node_at_ground(&run, i) {
        AtGround::Basement { oceanic } => 8 + u8::from(oceanic),
        AtGround::Package { setting, .. } => setting & SETTING_MASK,
    };
    // The control: the coast, a contour of the ground's own field (a contact that follows the ground scores this).
    let class_coast = |i: usize| u8::from(run.sea(i));
    let class_province = |i: usize| run.world.rows[i].province;
    for (name, class) in [
        (
            "the coast (the control)",
            &class_coast as &dyn Fn(usize) -> u8,
        ),
        ("the cover's edge", &class_cover),
        ("granite against basalt (crust share's half)", &class_crust),
        ("the setting at the surface", &class_setting),
        ("the province (today's rows)", &class_province),
    ] {
        let (contacts, straight) = straight_runs(&run.lattice, class, 8);
        println!(
            "  STRAIGHT EDGES (B233), {name}: {contacts} contact edges between nodes; {:.1} % of them in straight runs of 8 nodes \
             (64 km) or more along one lattice direction",
            100.0 * straight as f64 / contacts.max(1) as f64
        );
    }
    // ★ THE CLOSE-UPS at stands the column itself picks: a basin's rim (the thickest cover with a bare node two rings out),
    // the most folded column, a shelf meeting the deep sea, a granite–basalt contact on bare land.
    let ring2 = |i: usize| -> Vec<usize> {
        let mut out = Vec::new();
        for m in run.lattice.neighbours(i as u32) {
            if m == NO_NODE {
                continue;
            }
            out.push(m as usize);
            for q in run.lattice.neighbours(m) {
                if q != NO_NODE {
                    out.push(q as usize);
                }
            }
        }
        out
    };
    let land = |i: usize| !run.sea(i);
    let rim = (0..n)
        .filter(|&i| land(i) && !run.col.of(i).is_empty())
        .filter(|&i| {
            ring2(i)
                .iter()
                .any(|&m| land(m) && run.col.of(m).is_empty())
        })
        .max_by(|&a, &b| thick_m(a).total_cmp(&thick_m(b)));
    let folds = |i: usize| {
        run.col
            .of(i)
            .iter()
            .filter(|p| p.setting & PACKAGE_FOLDED != 0)
            .count()
    };
    let folded = (0..n).filter(|&i| folds(i) > 0).max_by_key(|&i| folds(i));
    let shelf_edge = (0..n).find(|&i| {
        run.col
            .of(i)
            .last()
            .is_some_and(|p| p.setting & SETTING_MASK == SETTING_SHELF)
            && run.lattice.neighbours(i as u32).iter().any(|&m| {
                m != NO_NODE
                    && run
                        .col
                        .of(m as usize)
                        .last()
                        .is_some_and(|p| p.setting & SETTING_MASK == SETTING_DEEP_SEA)
            })
    });
    let crust_edge = (0..n).find(|&i| {
        land(i)
            && run.col.of(i).is_empty()
            && run.crust[i] >= 128
            && run.lattice.neighbours(i as u32).iter().any(|&m| {
                m != NO_NODE
                    && land(m as usize)
                    && run.col.of(m as usize).is_empty()
                    && run.crust[m as usize] < 128
            })
    });
    // The eight stands' cover; the close-ups at the belt (4731088), the plain (168007) and the stand with the most cover.
    let on_body = |s: &u32| (*s as usize) < n;
    for &s in STANDS.iter().filter(|s| on_body(s)) {
        let (_, pk, _) = record_of(&run.col, s as usize);
        println!(
            "  stand {s}: {} packages, cover {:.0} m, the base {:.0} m over the ground, top {}",
            pk.len(),
            thick_m(s as usize),
            f64::from(run.col.base[s as usize] - ground[s as usize]) / f64::from(STEPS),
            pk.last().map_or("basement", |p| SETTING_NAMES
                [usize::from(p.setting & SETTING_MASK)])
        );
    }
    let covered_stand = STANDS
        .iter()
        .copied()
        .filter(|s| on_body(s) && (*s != 4_731_088) && (*s != 168_007))
        .max_by(|&a, &b| thick_m(a as usize).total_cmp(&thick_m(b as usize)));
    let stand = |s: u32| on_body(&s).then_some(s as usize);
    for (name, at) in [
        ("rim", rim),
        ("folded", folded),
        ("shelf_edge", shelf_edge),
        ("crust_edge", crust_edge),
        ("stand_4731088_belt", stand(4_731_088)),
        ("stand_168007_plain", stand(168_007)),
        ("stand_most_cover", covered_stand.map(|s| s as usize)),
    ] {
        match at {
            Some(at) => {
                close_up(&run, &ground, at as u32, name, dir, tag);
            }
            None => println!("  close-up {name}: no such stand on this body"),
        }
    }
    // ★ THE SIDE VIEWS: a vertical section through the column on the rows' kernel — across the belt's strike at the most
    // folded column and at the belt stand (the boundary distance's gradient), east–west through the basin's rim and the
    // stand with the most cover.
    let boundary: Option<Vec<f64>> = read_words(&dir.join("boundary_m.bin"), u32::from_le_bytes)
        .map(|b| b.iter().map(|&d| f64::from(d)).collect());
    let fr = frames(&run.lattice);
    let across = |at: usize| -> vd_core::glam::DVec3 {
        let east = fr[at][1];
        let Some(b) = &boundary else { return east };
        let g = to_3d(
            &fr[..],
            &[gradient_at(&run.lattice, &fr, b, run.body.radius_m(), at)],
        )[0];
        if g.length() > 0.5 {
            g.normalize()
        } else {
            east
        }
    };
    for (name, at, cut) in [
        ("folded", folded, true),
        ("stand_4731088_belt", stand(4_731_088), true),
        ("rim", rim, false),
        ("stand_most_cover", covered_stand.map(|s| s as usize), false),
    ] {
        if let Some(at) = at {
            let along = if cut { across(at) } else { fr[at][1] };
            section(&run, &ground, at as u32, along, name, dir, tag);
        }
    }
}

/// The gradient of `f` at one node ([`gradient`]'s rule).
fn gradient_at(
    lattice: &MacroLattice,
    fr: &[[vd_core::glam::DVec3; 3]],
    f: &[f64],
    radius: f64,
    k: usize,
) -> [f64; 2] {
    let [c, e1, e2] = fr[k];
    let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for m in lattice.neighbours(k as u32) {
        if m == NO_NODE {
            continue;
        }
        let v = (fr[m as usize][0] - c) * radius;
        let (x, y) = (v.dot(e1), v.dot(e2));
        let df = f[m as usize] - f[k];
        a11 += x * x;
        a12 += x * y;
        a22 += y * y;
        b1 += x * df;
        b2 += y * df;
    }
    let det = a11 * a22 - a12 * a12;
    if det.abs() < 1e-9 {
        [0.0, 0.0]
    } else {
        [(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det]
    }
}

/// ★ A SIDE VIEW: the column in a vertical section 200 km long through node `at` along `along` (a tangent), on the rows'
/// kernel — the isochrons interpolated as §4.1 reads them (keyed by setting), each package coloured by its setting, the
/// packages told apart by alternate shades, a folded package tinted blue (the fold law's lift is S2's, not drawn), the
/// basement under the interpolated base (granite, or basalt by the crust share's half), the sea blue, the air pale. The
/// heights are exaggerated to fit; the factor is printed.
fn section(
    run: &Run,
    ground: &[i32],
    at: u32,
    along: vd_core::glam::DVec3,
    name: &str,
    dir: &Path,
    tag: &str,
) {
    let (len_m, cols, rows) = (200_000.0, 1_000u32, 400u32);
    let r = run.body.radius_m();
    let c = vd_core::glam::DVec3::from(vd_terrain::units::unit_of_direction(
        run.lattice.direction(at),
    ));
    let a = (along - c * along.dot(c)).normalize();
    let steps = f64::from(STEPS);
    let sea_m = f64::from(run.world.sea_m);
    // Each column: the ground, the base, the keys' isochrons and settings, the crust share, the water.
    struct Col {
        ground: f64,
        base: f64,
        keys: Vec<(f64, u8, u8)>,
        oceanic: bool,
        wet: bool,
    }
    let columns: Vec<Col> = (0..cols)
        .map(|x| {
            let u = (f64::from(x) + 0.5) / f64::from(cols) - 0.5;
            let d = (c + a * (u * len_m / r)).normalize();
            let st = stencil(&run.lattice, d);
            let g: f64 = st
                .iter()
                .map(|&(k, w)| w * f64::from(ground[k as usize]))
                .sum::<f64>()
                / steps;
            let b: f64 = st
                .iter()
                .map(|&(k, w)| w * f64::from(run.col.base[k as usize]))
                .sum::<f64>()
                / steps;
            let mut keys: Vec<u32> = st
                .iter()
                .flat_map(|&(k, _)| run.col.of(k as usize).iter().map(|p| key_of(p, false)))
                .collect();
            keys.sort_unstable();
            keys.dedup();
            let iso = |k: usize, kk: u32| -> f64 {
                let pk = run.col.of(k);
                let mut top =
                    i64::from(run.col.base[k]) + pk.iter().map(|p| i64::from(p.thick)).sum::<i64>();
                for p in pk.iter().rev() {
                    if key_of(p, false) <= kk {
                        return top as f64;
                    }
                    top -= i64::from(p.thick);
                }
                f64::from(run.col.base[k])
            };
            let keyed: Vec<(f64, u8, u8)> = keys
                .iter()
                .map(|&kk| {
                    let h: f64 = st
                        .iter()
                        .map(|&(k, w)| w * iso(k as usize, kk))
                        .sum::<f64>()
                        / steps;
                    let (mut best, mut bw, mut share) = (0u8, f64::MIN, 0u8);
                    for &(k, w) in &st {
                        if let Some(p) = run
                            .col
                            .of(k as usize)
                            .iter()
                            .find(|p| key_of(p, false) == kk)
                            && w > bw
                        {
                            best = p.setting;
                            bw = w;
                            share = p.share;
                        }
                    }
                    (h, best, share)
                })
                .collect();
            let node = vd_bins::drainage_gates::node_under(&run.lattice, d) as usize;
            Col {
                ground: g,
                base: b,
                keys: keyed,
                oceanic: oceanic_at(run, &st),
                wet: run.sea(node),
            }
        })
        .collect();
    let lo = columns
        .iter()
        .map(|c| c.ground.min(c.base))
        .fold(f64::INFINITY, f64::min);
    let hi = columns
        .iter()
        .map(|c| if c.wet { c.ground.max(sea_m) } else { c.ground })
        .fold(f64::NEG_INFINITY, f64::max);
    let pad = (hi - lo).max(200.0) * 0.08;
    let (lo, hi) = (lo - pad, hi + pad);
    let exaggeration = (len_m / f64::from(cols)) / ((hi - lo) / f64::from(rows));
    let mut img = image::RgbImage::new(cols, rows);
    for (x, col) in columns.iter().enumerate() {
        for y in 0..rows {
            let h = hi - (f64::from(y) + 0.5) / f64::from(rows) * (hi - lo);
            let px = if h > col.ground {
                if col.wet && h <= sea_m {
                    [70, 110, 170]
                } else {
                    [225, 232, 240]
                }
            } else if h < col.base {
                if col.oceanic { BASALT_RGB } else { GRANITE_RGB }
            } else {
                let (mut under, mut found) = (col.base, None);
                for (k, &(top, setting, share)) in col.keys.iter().enumerate() {
                    if under <= h {
                        found = Some((k, setting, share));
                    }
                    under = top;
                }
                match found {
                    Some((k, setting, share)) => {
                        let base = setting_rgb(setting, share);
                        let f = if k % 2 == 0 { 1.0 } else { 0.82 };
                        base.map(|v| (f64::from(v) * f) as u8)
                    }
                    None => GRANITE_RGB,
                }
            };
            img.put_pixel(x as u32, y, image::Rgb(px));
        }
    }
    let path = dir.join(format!("{tag}_section_{name}.png"));
    img.save(&path).expect("the section writes");
    println!(
        "  side view {name} (node {at}, {:.0} km long, heights {:.0} … {:.0} m, ×{exaggeration:.0} exaggerated): {}",
        len_m / 1_000.0,
        lo,
        hi,
        path.display()
    );
}

// ---- THE FOLD'S STRIKE (Q4) ----------------------------------------------------------------------------------------------

/// The tangent frame at each node: its unit direction and two tangent axes.
fn frames(lattice: &MacroLattice) -> Vec<[vd_core::glam::DVec3; 3]> {
    (0..lattice.node_count() as u32)
        .map(|k| {
            let c = vd_core::glam::DVec3::from(vd_terrain::units::unit_of_direction(
                lattice.direction(k),
            ));
            let up = if c.z.abs() < 0.9 {
                vd_core::glam::DVec3::Z
            } else {
                vd_core::glam::DVec3::X
            };
            let e1 = up.cross(c).normalize();
            [c, e1, c.cross(e1)]
        })
        .collect()
}

/// A field's gradient at each node in the node's tangent axes (least squares over its eight neighbours), per metre.
fn gradient(
    lattice: &MacroLattice,
    fr: &[[vd_core::glam::DVec3; 3]],
    f: &[f64],
    radius: f64,
) -> Vec<[f64; 2]> {
    (0..f.len())
        .map(|k| {
            let [c, e1, e2] = fr[k];
            let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for m in lattice.neighbours(k as u32) {
                if m == NO_NODE {
                    continue;
                }
                let v = (fr[m as usize][0] - c) * radius;
                let (x, y) = (v.dot(e1), v.dot(e2));
                let df = f[m as usize] - f[k];
                a11 += x * x;
                a12 += x * y;
                a22 += y * y;
                b1 += x * df;
                b2 += y * df;
            }
            let det = a11 * a22 - a12 * a12;
            if det.abs() < 1e-9 {
                [0.0, 0.0]
            } else {
                [(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det]
            }
        })
        .collect()
}

/// A gradient carried into 3-D (so neighbours' tangent axes need not agree).
fn to_3d(fr: &[[vd_core::glam::DVec3; 3]], g: &[[f64; 2]]) -> Vec<vd_core::glam::DVec3> {
    g.iter()
        .zip(fr)
        .map(|(g, f)| f[1] * g[0] + f[2] * g[1])
        .collect()
}

/// `rounds` of the eight-neighbour mean (a box blur on the lattice, about √(rounds·2/3) nodes of spread).
fn smooth<T: Copy + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
    lattice: &MacroLattice,
    v: &[T],
    rounds: usize,
) -> Vec<T> {
    let mut a = v.to_vec();
    for _ in 0..rounds {
        a = (0..a.len())
            .map(|k| {
                let mut s = a[k];
                let mut c = 1.0;
                for m in lattice.neighbours(k as u32) {
                    if m != NO_NODE {
                        s = s + a[m as usize];
                        c += 1.0;
                    }
                }
                s * (1.0 / c)
            })
            .collect();
    }
    a
}

/// The axial angle between two directions in the tangent plane, degrees in [0, 90].
fn axial_deg(a: vd_core::glam::DVec3, b: vd_core::glam::DVec3) -> f64 {
    let c = (a.normalize().dot(b.normalize())).abs().clamp(0.0, 1.0);
    c.acos().to_degrees()
}

/// The structure tensor's principal axis (3-D, in the tangent plane) from the smoothed outer products of `g`.
fn principal(t: [f64; 6]) -> vd_core::glam::DVec3 {
    let m = vd_core::glam::DMat3::from_cols(
        vd_core::glam::DVec3::new(t[0], t[1], t[2]),
        vd_core::glam::DVec3::new(t[1], t[3], t[4]),
        vd_core::glam::DVec3::new(t[2], t[4], t[5]),
    );
    // Power iteration from a start that is not the normal.
    let mut v = vd_core::glam::DVec3::new(0.577, 0.577, 0.577);
    for _ in 0..30 {
        let w = m * v;
        if w.length() < 1e-30 {
            break;
        }
        v = w.normalize();
    }
    v
}

#[derive(Clone, Copy, Default)]
struct Tensor([f64; 6]);
impl std::ops::Add for Tensor {
    type Output = Tensor;
    fn add(self, o: Tensor) -> Tensor {
        let mut t = self.0;
        for (a, b) in t.iter_mut().zip(o.0) {
            *a += b;
        }
        Tensor(t)
    }
}
impl std::ops::Mul<f64> for Tensor {
    type Output = Tensor;
    fn mul(self, s: f64) -> Tensor {
        Tensor(self.0.map(|a| a * s))
    }
}
fn outer(g: vd_core::glam::DVec3) -> Tensor {
    Tensor([
        g.x * g.x,
        g.x * g.y,
        g.x * g.z,
        g.y * g.y,
        g.y * g.z,
        g.z * g.z,
    ])
}

fn strike(planet: u64, dir: &Path, tag: &str) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let radius = run.body.radius_m();
    let boundary: Vec<f64> = read_words(&dir.join("boundary_m.bin"), u32::from_le_bytes)
        .expect("boundary_m.bin")
        .iter()
        .map(|&d| f64::from(d))
        .collect();
    let fr = frames(&run.lattice);
    // THE TRUTH: the boundary distance's gradient is across the strike; where it is not near one (the medial lines between
    // two boundaries, the boundary itself) the truth has no single strike and the node is left out.
    let g_true = to_3d(&fr, &gradient(&run.lattice, &fr, &boundary, radius));
    // The folded nodes: a node holding a folded package (the column's own), else a belt node.
    let folded: Vec<usize> = (0..n)
        .filter(|&i| {
            run.col
                .of(i)
                .iter()
                .any(|p| p.setting & PACKAGE_FOLDED != 0)
        })
        .collect();
    // THE OUTLINE A CLIENT HOLDS: the rows' province, the folded belt's nodes (the solve's belt kinds are not in the rows).
    let belt: Vec<bool> = (0..n)
        .map(|i| {
            vd_terrain::strata::Province::from_code(run.world.rows[i].province)
                == Some(vd_terrain::strata::Province::FoldedBelt)
        })
        .collect();
    let solve_belt: Vec<usize> = (0..n).filter(|&i| run.belt_kind[i] != BELT_NONE).collect();
    // The nodes the strike is read at: the folded columns, else the solve's belt nodes, else the outline's own.
    let at: Vec<usize> = if !folded.is_empty() {
        folded.clone()
    } else if !solve_belt.is_empty() {
        solve_belt.clone()
    } else {
        (0..n).filter(|&i| belt[i]).collect()
    };
    let eval: Vec<usize> = at
        .iter()
        .copied()
        .filter(|&i| (g_true[i].length() - 1.0).abs() < 0.1)
        .collect();
    println!(
        "Planet({planet}) [{tag}]: {} folded nodes, {} belt nodes of the solve, {} FoldedBelt nodes in the rows ({} of the \
         folded nodes inside them); read at {} nodes with a clean true strike (|∇d_b| within 10 % of one)",
        folded.len(),
        solve_belt.len(),
        belt.iter().filter(|&&b| b).count(),
        folded.iter().filter(|&&i| belt[i]).count(),
        eval.len()
    );
    // (a) THE OUTLINE'S ORIENTATION TENSOR: the belt indicator smoothed, its gradient's outer products smoothed again.
    let ind: Vec<f64> = belt.iter().map(|&b| f64::from(u8::from(b))).collect();
    // (a′) THE DISTANCE TO THE OUTLINE: each belt node's great-circle distance to the nearest non-belt node (the nearest seed
    // carried by rounds over the neighbours, exact to the seeds' centres).
    let mut seed: Vec<u32> = (0..n as u32)
        .map(|i| if belt[i as usize] { NO_NODE } else { i })
        .collect();
    let dist = |a: usize, s: u32| -> f64 {
        if s == NO_NODE {
            f64::INFINITY
        } else {
            fr[a][0].angle_between(fr[s as usize][0]) * radius
        }
    };
    loop {
        let mut changed = false;
        for k in 0..n {
            if !belt[k] {
                continue;
            }
            let mut best = seed[k];
            let mut bd = dist(k, best);
            for m in run.lattice.neighbours(k as u32) {
                if m == NO_NODE {
                    continue;
                }
                let s = seed[m as usize];
                let d = dist(k, s);
                if d < bd {
                    best = s;
                    bd = d;
                }
            }
            if best != seed[k] {
                seed[k] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let d_edge: Vec<f64> = (0..n)
        .map(|k| if belt[k] { dist(k, seed[k]) } else { 0.0 })
        .collect();
    let g_edge = to_3d(&fr, &gradient(&run.lattice, &fr, &d_edge, radius));
    // (b) THE GROUND'S REGIONAL GRADIENT: the rows' heights.
    let z: Vec<f64> = run.world.rows.iter().map(|r| f64::from(r.z_m)).collect();
    let report = |name: &str, axis: &dyn Fn(usize) -> vd_core::glam::DVec3| {
        let mut err: Vec<f64> = eval
            .iter()
            .map(|&i| axial_deg(axis(i), g_true[i]))
            .filter(|e| e.is_finite())
            .collect();
        let within = |deg: f64, e: &[f64]| {
            100.0 * e.iter().filter(|&&x| x <= deg).count() as f64 / e.len().max(1) as f64
        };
        let (w10, w22) = (within(10.0, &err), within(22.5, &err));
        println!(
            "  {name}: the strike's error against the truth 50th/90th {:.1}° / {:.1}°; within 10° {w10:.1} %, within 22.5° {w22:.1} %",
            pct(&mut err.clone(), 0.5),
            pct(&mut err, 0.9),
        );
    };
    let mut best_axis: Vec<vd_core::glam::DVec3> = Vec::new();
    for rounds in [2usize, 8, 32] {
        let s = smooth(&run.lattice, &ind, rounds);
        let g = to_3d(&fr, &gradient(&run.lattice, &fr, &s, radius));
        let t = smooth(
            &run.lattice,
            &g.iter().map(|&v| outer(v)).collect::<Vec<_>>(),
            rounds,
        );
        report(
            &format!("(a) the outline's tensor, {rounds} rounds of smoothing"),
            &|i| principal(t[i].0),
        );
        if rounds == 32 {
            best_axis = eval.iter().map(|&i| principal(t[i].0)).collect();
        }
    }
    // ★ THE STRIKE'S ERROR MAP: at each folded node read, the derived strike's angle off the truth ((a), 32 rounds) — green
    // under 10°, yellow at 22.5°, red at 45° and over —, the rows' FoldedBelt outline purple where not read, over a
    // hillshade of the rows' ground lit from the north-west; the coasts dark.
    {
        let mut err = vec![f64::NAN; n];
        for (k, &i) in eval.iter().enumerate() {
            err[i] = axial_deg(best_axis[k], g_true[i]);
        }
        let z: Vec<f64> = run.world.rows.iter().map(|r| f64::from(r.z_m)).collect();
        let zg = to_3d(&fr, &gradient(&run.lattice, &fr, &z, radius));
        let shade = |i: usize| -> f64 {
            let c = fr[i][0];
            let east = vd_core::glam::DVec3::Z.cross(c).normalize_or_zero();
            let north = c.cross(east);
            let toward = (north - east).normalize_or_zero();
            (0.72 + 12.0 * zg[i].dot(toward)).clamp(0.25, 1.0)
        };
        let ramp = |e: f64| -> [u8; 3] {
            let stops = [
                (0.0, [30.0, 160.0, 60.0]),
                (10.0, [120.0, 200.0, 60.0]),
                (22.5, [235.0, 205.0, 40.0]),
                (45.0, [215.0, 50.0, 30.0]),
                (90.0, [110.0, 0.0, 20.0]),
            ];
            let mut out = stops[4].1;
            for w in stops.windows(2) {
                let ((e0, c0), (e1, c1)) = (w[0], w[1]);
                if e <= e1 {
                    let f = ((e - e0) / (e1 - e0)).clamp(0.0, 1.0);
                    out = [
                        c0[0] + (c1[0] - c0[0]) * f,
                        c0[1] + (c1[1] - c0[1]) * f,
                        c0[2] + (c1[2] - c0[2]) * f,
                    ];
                    break;
                }
            }
            out.map(|v| v as u8)
        };
        let w = 2_880;
        node_map(
            &run,
            w,
            &dir.join(format!("{tag}_strike_error.png")),
            &|i| {
                let s = shade(i);
                if err[i].is_finite() {
                    ramp(err[i]).map(|v| (f64::from(v) * (0.6 + 0.4 * s)) as u8)
                } else if belt[i] {
                    [(150.0 * s) as u8, (90.0 * s) as u8, (170.0 * s) as u8]
                } else {
                    let g = (200.0 * s) as u8;
                    [g, g, g]
                }
            },
        );
    }
    report("(a′) the gradient of the distance to the outline", &|i| {
        g_edge[i]
    });
    for rounds in [8usize, 32] {
        let t = smooth(
            &run.lattice,
            &g_edge.iter().map(|&v| outer(v)).collect::<Vec<_>>(),
            rounds,
        );
        report(
            &format!("(a′) the distance's tensor, {rounds} rounds"),
            &|i| principal(t[i].0),
        );
    }
    for rounds in [32usize, 128] {
        let zs = smooth(&run.lattice, &z, rounds);
        let g = to_3d(&fr, &gradient(&run.lattice, &fr, &zs, radius));
        report(
            &format!("(b) the ground's gradient, {rounds} rounds of smoothing"),
            &|i| g[i],
        );
    }
    // ★ THE AXES: the fold's phase by the true distance and by the outline's distance, on the rows' kernel at the most
    // folded stands (λ the design's 5.67 km at a kilometre of folded cover, B223 Q3's Zagros stress).
    let lambda = 5_670.0;
    let mut stands: Vec<usize> = eval.clone();
    stands.sort_by_key(|&i| {
        std::cmp::Reverse(
            run.col
                .of(i)
                .iter()
                .filter(|p| p.setting & PACKAGE_FOLDED != 0)
                .count(),
        )
    });
    let mut picked: Vec<usize> = Vec::new();
    for &s in &stands {
        if picked
            .iter()
            .all(|&p| fr[p][0].angle_between(fr[s][0]) * radius > 2_000_000.0)
        {
            picked.push(s);
        }
        if picked.len() == 2 {
            break;
        }
    }
    for (k, &at) in picked.iter().enumerate() {
        let (span_m, px) = (120_000.0, 480u32);
        let dirs = close_dirs(&run, at as u32, span_m, px);
        let mut img = image::RgbImage::new(2 * px + 8, px);
        for y in 0..px {
            for x in 0..px {
                let d = dirs[(y * px + x) as usize];
                let st = stencil(&run.lattice, d);
                let phase = |f: &[f64]| -> f64 {
                    st.iter().map(|&(m, w)| w * f[m as usize]).sum::<f64>() / lambda
                };
                let tri = |p: f64| {
                    let f = p - p.floor();
                    (1.0 - (2.0 * f - 1.0).abs()) * 200.0 + 30.0
                };
                let inside: f64 = st.iter().map(|&(m, w)| w * ind[m as usize]).sum();
                let dim = if inside >= 0.5 { 1.0 } else { 0.35 };
                let a = (tri(phase(&d_edge)) * dim) as u8;
                let b = (tri(phase(&boundary)) * dim) as u8;
                img.put_pixel(x, y, image::Rgb([a, a, a]));
                img.put_pixel(px + 8 + x, y, image::Rgb([b, b, b]));
            }
        }
        let path = dir.join(format!("{tag}_axes_{k}.png"));
        img.save(&path).expect("the axes write");
        println!(
            "  the axes at node {at} ({:.0} km, left the outline's distance, right the boundary's; dim outside the belt): {}",
            span_m / 1_000.0,
            path.display()
        );
    }
}

// ---- S0'S FAULT 1: THE THICK COLUMNS (2026-11-12) ---------------------------------------------------------------------

/// ★ WHERE A COLUMN STANDS TOO THICK, AND OF WHAT (`docs/investigation/2026-11-12/s0_column_faults.md`): each node's cover
/// (its packages' sum), its base under the first ground, the rock steps' share (the sag and foredeep, the tectonic rise, the
/// rebound by difference), the packages by setting and by age, at the thickest nodes and over bands of thickness.
fn thick(planet: u64, dir: &Path, tag: &str) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let steps = f64::from(STEPS);
    let first = read_words(&dir.join("first_ground.bin"), i32::from_le_bytes);
    let risen = read_words(&dir.join("rock_risen.bin"), i32::from_le_bytes);
    let uplifted = read_words(&dir.join("rock_uplifted.bin"), i32::from_le_bytes);
    let sag = read_words(&dir.join("sag.bin"), i32::from_le_bytes);
    let sea_m = f64::from(run.world.sea_m);
    let cover_m: Vec<f64> = (0..n)
        .map(|i| f64::from(run.col.top(i) - run.col.base[i]) / steps)
        .collect();
    let mut held: Vec<f64> = cover_m.iter().copied().filter(|&c| c > 0.0).collect();
    println!(
        "Planet({planet}) [{tag}]: the cover over the {} covered nodes 50th/90th/99th/99.9th/max {:.0} / {:.0} / {:.0} / {:.0} / {:.0} m",
        held.len(),
        pct(&mut held.clone(), 0.5),
        pct(&mut held.clone(), 0.9),
        pct(&mut held.clone(), 0.99),
        pct(&mut held.clone(), 0.999),
        pct(&mut held, 1.0)
    );
    // Bands of thickness: the nodes, sea or land, and the metres by setting.
    let bands = [
        0.0,
        1_000.0,
        5_000.0,
        10_000.0,
        20_000.0,
        50_000.0,
        f64::MAX,
    ];
    for b in 0..bands.len() - 1 {
        let (lo, hi) = (bands[b], bands[b + 1]);
        let mut count = 0usize;
        let mut sea = 0usize;
        let mut by = [0.0f64; 8];
        let mut pk = 0usize;
        for (i, &c) in cover_m.iter().enumerate() {
            if (c <= lo) | (c > hi) {
                continue;
            }
            count += 1;
            sea += usize::from(run.sea(i));
            for p in run.col.of(i) {
                by[usize::from(p.setting & SETTING_MASK)] += f64::from(p.thick) / steps;
                pk += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let total: f64 = by.iter().sum();
        let parts: Vec<String> = by
            .iter()
            .enumerate()
            .filter(|&(_, &m)| m > 0.0)
            .map(|(k, &m)| format!("{} {:.0} %", names(&run)[k], 100.0 * m / total))
            .collect();
        println!(
            "  cover {:>6.0}–{:<6.0} m: {count} nodes ({sea} under the sea), {:.1} packages a node; by setting: {}",
            lo,
            if hi == f64::MAX { f64::INFINITY } else { hi },
            pk as f64 / count as f64,
            parts.join(", ")
        );
    }
    // The thickest nodes, read whole.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cover_m[b].total_cmp(&cover_m[a]));
    let m =
        |v: &Option<Vec<i32>>, i: usize| v.as_ref().map_or(f64::NAN, |v| f64::from(v[i]) / steps);
    for &i in order.iter().take(12) {
        let ground = f64::from(run.col.top(i)) / steps;
        println!(
            "  node {i}: cover {:.0} m, ground {:.0} m (row {} m, sea {:.0}), B {:.0} m; first ground {:.0} m; rock risen {:.0} m \
             (tectonic {:.0}, sag+foredeep {:.0}, rebound by difference {:.0}); crust {}, belt {}, sea {}",
            cover_m[i],
            ground,
            run.world.rows[i].z_m,
            sea_m,
            f64::from(run.col.base[i]) / steps,
            m(&first, i),
            m(&risen, i),
            m(&uplifted, i),
            m(&sag, i),
            m(&risen, i) - m(&uplifted, i) - m(&sag, i),
            run.crust[i],
            run.belt_kind[i],
            run.sea(i)
        );
        let pk = run.col.of(i);
        let mut by = [(0usize, 0.0f64, u16::MAX, 0u16); 8];
        for p in pk {
            let s = &mut by[usize::from(p.setting & SETTING_MASK)];
            s.0 += 1;
            s.1 += f64::from(p.thick) / steps;
            s.2 = s.2.min(p.age);
            s.3 = s.3.max(p.age);
        }
        for (k, s) in by.iter().enumerate().filter(|(_, s)| s.0 > 0) {
            println!(
                "      {:>12}: {} packages, {:.0} m, passes {}–{}",
                names(&run)[k],
                s.0,
                s.1,
                s.2,
                s.3
            );
        }
        let biggest = pk.iter().max_by_key(|p| p.thick).copied();
        if let Some(p) = biggest {
            println!(
                "      the thickest package {:.0} m, pass {}, {}",
                f64::from(p.thick) / steps,
                p.age,
                names(&run)[usize::from(p.setting & SETTING_MASK)]
            );
        }
    }
    // The cover against the first ground's depth under the final ground: where the base sank by the rock steps.
    let mut sunk: Vec<f64> = Vec::new();
    let mut over = [0usize; 4];
    for i in 0..n {
        if cover_m[i] <= 10_000.0 {
            continue;
        }
        over[0] += 1;
        let r = m(&risen, i);
        sunk.push(r);
        over[1] += usize::from(m(&sag, i) < -5_000.0);
        over[2] += usize::from(r - m(&uplifted, i) - m(&sag, i) < -5_000.0);
        over[3] += usize::from(m(&uplifted, i) < -5_000.0);
    }
    println!(
        "  the {} nodes over 10 km of cover: the rock's rise over the solve 10th/50th/90th {:.0} / {:.0} / {:.0} m; sunk over 5 km \
         by the sag and foredeep {}, by the rebound {}, by the tectonic steps {}",
        over[0],
        pct(&mut sunk.clone(), 0.1),
        pct(&mut sunk.clone(), 0.5),
        pct(&mut sunk, 0.9),
        over[1],
        over[2],
        over[3]
    );
    // The thick nodes' clusters (over 10 km of cover, joined through the lattice's eight neighbours): how many places, how
    // large, and the pass of each cluster's thickest packages.
    let deep: Vec<bool> = cover_m.iter().map(|&c| c > 10_000.0).collect();
    let mut seen = vec![false; n];
    let mut clusters: Vec<(usize, usize, f64, [usize; 8], Vec<u16>)> = Vec::new();
    for s in 0..n {
        if !deep[s] || seen[s] {
            continue;
        }
        let mut stack = vec![s];
        seen[s] = true;
        let (mut count, mut deepest, mut deep_at) = (0usize, 0.0f64, s);
        let mut settings = [0usize; 8];
        let mut ages: Vec<u16> = Vec::new();
        while let Some(i) = stack.pop() {
            count += 1;
            if cover_m[i] > deepest {
                deepest = cover_m[i];
                deep_at = i;
            }
            if let Some(p) = run.col.of(i).iter().max_by_key(|p| p.thick) {
                settings[usize::from(p.setting & SETTING_MASK)] += 1;
                ages.push(p.age);
            }
            for nb in run.lattice.neighbours(i as u32) {
                if nb != NO_NODE && deep[nb as usize] && !seen[nb as usize] {
                    seen[nb as usize] = true;
                    stack.push(nb as usize);
                }
            }
        }
        clusters.push((count, deep_at, deepest, settings, ages));
    }
    clusters.sort_by(|a, b| b.0.cmp(&a.0));
    println!(
        "  the thick places: {} clusters of nodes over 10 km of cover; the largest:",
        clusters.len()
    );
    for (count, at, deepest, settings, ages) in clusters.iter_mut().take(15) {
        let d = run.lattice.direction(*at as u32);
        let (x, y, z) = (d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64);
        let lat = z.atan2(x.hypot(y)).to_degrees();
        let lon = y.atan2(x).to_degrees();
        let parts: Vec<String> = settings
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(k, &c)| format!("{} {c}", names(&run)[k]))
            .collect();
        let mut a: Vec<f64> = ages.iter().map(|&v| f64::from(v)).collect();
        println!(
            "    {count} nodes at node {at} ({lat:.1}°, {lon:.1}°), deepest {deepest:.0} m, sea {}; the thickest package by setting: {}; \
             its pass 10th/50th/90th {:.0} / {:.0} / {:.0}",
            run.sea(*at),
            parts.join(", "),
            pct(&mut a.clone(), 0.1),
            pct(&mut a.clone(), 0.5),
            pct(&mut a, 0.9)
        );
    }
}

/// ★ THE EIGHT STANDS' ROCK (S0's fault 5): at each stand and over the land, what the history did to the ground — the first
/// ground, the rock's rise (the belts' uplift, the sag and foredeep, the rebound), the rock worn off since the first ground
/// (`first + risen − ground`), the base over the ground (the rock worn off since the cover's last base) — and the land's bare
/// share by the land's own kinds: the belts, the land that rose more than it sank, the land that sank.
fn stands(planet: u64, dir: &Path) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let steps = f64::from(STEPS);
    let first = read_words(&dir.join("first_ground.bin"), i32::from_le_bytes).expect("first");
    let risen = read_words(&dir.join("rock_risen.bin"), i32::from_le_bytes).expect("risen");
    let uplifted = read_words(&dir.join("rock_uplifted.bin"), i32::from_le_bytes).expect("up");
    let sag = read_words(&dir.join("sag.bin"), i32::from_le_bytes).unwrap_or_else(|| vec![0; n]);
    let sea = f64::from(run.world.sea_m);
    let ground = |i: usize| f64::from(run.world.rows[i].z_m);
    let m = |v: &[i32], i: usize| f64::from(v[i]) / steps;
    println!(
        "Planet({planet}): the stands (m): ground over the sea | first ground | rock risen (uplift, sag+foredeep, rebound) | worn \
         off since the first ground | base over the ground | packages, cover"
    );
    for &s in &STANDS {
        let i = s as usize;
        let pk = run.col.of(i);
        let cover = pk.iter().map(|p| p.thick).sum::<i32>() / STEPS;
        println!(
            "  {s:>8}: {:>6.0} | {:>6.0} | {:>6.0} ({:>6.0}, {:>6.0}, {:>6.0}) | {:>6.0} | {:>6.0} | {}, {cover} m; crust {}, belt {}",
            ground(i) - sea,
            m(&first, i) - sea,
            m(&risen, i),
            m(&uplifted, i),
            m(&sag, i),
            m(&risen, i) - m(&uplifted, i) - m(&sag, i),
            m(&first, i) + m(&risen, i) - ground(i),
            f64::from(run.col.base[i]) / steps - ground(i),
            pk.len(),
            run.crust[i],
            run.belt_kind[i]
        );
    }
    // The land (over the sea, not under the connected sea): bare by its history.
    let mut rows = [[0.0f64; 4]; 4]; // [all, bare, worn-off sum, base-over-ground sum] by kind
    let names = [
        "belt nodes",
        "rose (no belt)",
        "sank (no belt)",
        "all the land",
    ];
    for i in 0..n {
        if run.sea(i) || ground(i) <= sea {
            continue;
        }
        let a = run.lattice.area_m2(i as u32) as f64;
        let bare = run.col.of(i).is_empty();
        let kind = if run.belt_kind[i] != vd_terrain::belts::BELT_NONE {
            0
        } else if m(&risen, i) >= 0.0 {
            1
        } else {
            2
        };
        let worn = m(&first, i) + m(&risen, i) - ground(i);
        for k in [kind, 3] {
            rows[k][0] += a;
            if bare {
                rows[k][1] += a;
                rows[k][2] += worn * a;
                rows[k][3] += (f64::from(run.col.base[i]) / steps - ground(i)) * a;
            }
        }
    }
    for (k, r) in rows.iter().enumerate() {
        println!(
            "  {:>16}: {:.1} % of the land, {:.1} % of it bare; the bare part worn off since the first ground {:.0} m on average, \
             its base over the ground {:.0} m",
            names[k],
            100.0 * r[0] / rows[3][0].max(1.0),
            100.0 * r[1] / r[0].max(1.0),
            r[2] / r[1].max(1.0),
            r[3] / r[1].max(1.0)
        );
    }
}

/// ★ THE COVER STANDS BY RULE (ruling B249 item 4): on the run's land (over the sea, its eight neighbours land too, so the eye
/// stands over the thing and not on a one-node coast), in order —
/// 1. THE THICKEST LAND COVER: the most cover over the base (`top − B`);
/// 2. THE MOST FORMATIONS A NODE: the most formations in the column, ties to the thicker cover;
/// 3. AN EVAPORITE BASIN: the thickest evaporite in the top formation (its thickness × its evaporite share), a land formation;
/// 4. A SHELF COAST: a land node on the coast (an eight-neighbour under the connected sea) whose sea neighbours hold the most
///    marine rock in their top formations (the shelf's prism right offshore).
///
/// Each is the best at least [`COVER_STAND_SPACING_M`] from the stands before it, ties to the smaller index. Prints each pick
/// with its place, its column and the rule, beside the recorded [`COVER_STANDS`].
fn cover_stands(planet: u64, dir: &Path) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let sea = i32::from(run.world.sea_m);
    let land = |i: usize| !run.sea(i) && i32::from(run.world.rows[i].z_m) > sea;
    let ring = |i: usize| run.lattice.neighbours(i as u32);
    let interior =
        |i: usize| land(i) && ring(i).iter().all(|&j| (j != NO_NODE) && land(j as usize));
    let cover = |i: usize| -> i64 { run.col.of(i).iter().map(|p| i64::from(p.thick)).sum() };
    let top = |i: usize| run.col.of(i).last().copied();
    let marine = |i: usize| -> i64 {
        top(i).map_or(0, |p| {
            if p.setting & SETTING_MASK == vd_bins::solve_copy::LAW_MARINE {
                i64::from(p.thick)
            } else {
                0
            }
        })
    };
    let score: [&dyn Fn(usize) -> Option<(i64, i64)>; 4] = [
        &|i| interior(i).then(|| (cover(i), 0)),
        &|i| interior(i).then(|| (run.col.of(i).len() as i64, cover(i))),
        &|i| {
            let p = top(i)?;
            (interior(i)
                && (p.setting & SETTING_MASK == vd_bins::solve_copy::LAW_LAND)
                && (p.evap > 0))
                .then(|| (i64::from(p.thick) * i64::from(p.evap), 0))
        },
        &|i| {
            if !land(i) {
                return None;
            }
            let wet: Vec<usize> = ring(i)
                .iter()
                .filter(|&&j| (j != NO_NODE) && run.sea(j as usize))
                .map(|&j| j as usize)
                .collect();
            (!wet.is_empty()).then(|| (wet.iter().map(|&j| marine(j)).sum::<i64>(), 0))
        },
    ];
    let rules = [
        "the thickest land cover",
        "the most formations a node",
        "an evaporite basin",
        "a shelf coast",
    ];
    let mut picked: Vec<u32> = Vec::new();
    println!(
        "Planet({planet}): THE COVER STANDS BY RULE (B249 item 4), each the best at least {} km from those before it",
        COVER_STAND_SPACING_M / 1_000
    );
    for (k, rule) in score.iter().enumerate() {
        let mut best: Option<((i64, i64), usize)> = None;
        for i in 0..n {
            let Some(v) = rule(i) else { continue };
            if picked
                .iter()
                .any(|&p| run.lattice.chord_m(p, i as u32) < COVER_STAND_SPACING_M)
            {
                continue;
            }
            if best.is_none_or(|(b, _)| v > b) {
                best = Some((v, i));
            }
        }
        let Some((_, i)) = best else {
            println!("  {}: no node holds it", rules[k]);
            continue;
        };
        picked.push(i as u32);
        let d = vd_terrain::units::unit_of_direction(run.lattice.direction(i as u32));
        let lat = d[2].atan2(d[0].hypot(d[1])).to_degrees();
        let lon = d[1].atan2(d[0]).to_degrees();
        let pk = run.col.of(i);
        let parts: Vec<String> = pk
            .iter()
            .rev()
            .map(|p| {
                format!(
                    "{} {:.0} m (passes {}–{}, sand {:.0} %, evaporite {:.0} %)",
                    names(&run)[usize::from(p.setting & SETTING_MASK)],
                    f64::from(p.thick) / f64::from(STEPS),
                    p.first,
                    p.age,
                    100.0 * f64::from(p.share) / 255.0,
                    100.0 * f64::from(p.evap) / 255.0
                )
            })
            .collect();
        let (recorded, _) = COVER_STANDS[k];
        println!(
            "  {} — node {i} at {lat:.2}°, {lon:.2}° (unit direction {:.6}, {:.6}, {:.6}); ground {} m over the sea, cover {:.0} m \
             in {} formations, top down: {}; recorded {}",
            rules[k],
            d[0],
            d[1],
            d[2],
            i32::from(run.world.rows[i].z_m) - sea,
            cover(i) as f64 / f64::from(STEPS),
            pk.len(),
            parts.join("; "),
            if recorded == i as u32 {
                "the same".to_string()
            } else {
                format!("{recorded}")
            }
        );
    }
}

/// ★ THE DRAWN COAST ON THE LATTICE, PLANET-WIDE (B249 item 5; B233): the coast the drawn ground's kernel makes (the rows'
/// Catmull–Rom ground, the column's top where it stands, against the sea's level) in WINDOWS chosen by one rule — every
/// coast node (land with an eight-neighbour under the connected sea) in index order, `WINDOWS` of them at even steps through
/// that list — each a 160 km square at 333 m a pixel; of the pixel pairs the coast crosses, the share on a line through the
/// nodes (the kernel's switch), on a node cell's edge and on a law-4 block's edge (4 × 4 nodes), each against the share of
/// all pixel pairs on one (chance).
fn coast(planet: u64, dir: &Path) {
    const WINDOWS: usize = 48;
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let ground: Vec<i32> = (0..n)
        .map(|i| {
            if run.col.of(i).is_empty() {
                i32::from(run.world.rows[i].z_m) * STEPS
            } else {
                run.col.top(i)
            }
        })
        .collect();
    let sea = i32::from(run.world.sea_m);
    let shore: Vec<u32> = (0..n as u32)
        .filter(|&i| {
            !run.sea(i as usize)
                && (i32::from(run.world.rows[i as usize].z_m) > sea)
                && run
                    .lattice
                    .neighbours(i)
                    .iter()
                    .any(|&j| (j != NO_NODE) && run.sea(j as usize))
        })
        .collect();
    let (span_m, px) = (160_000.0, 480u32);
    let sea_m = f64::from(run.world.sea_m);
    // [pairs, on a node's edge, on a kernel line, on a block's edge; coast pairs, on each]
    let mut t = [0usize; 8];
    for w in 0..WINDOWS.min(shore.len()) {
        let at = shore[w * shore.len() / WINDOWS];
        let dirs = close_dirs(&run, at, span_m, px);
        let h: Vec<f64> = dirs
            .iter()
            .map(|&d| {
                stencil(&run.lattice, d)
                    .iter()
                    .map(|&(k, w)| w * f64::from(ground[k as usize]) / f64::from(STEPS))
                    .sum()
            })
            .collect();
        let node: Vec<u32> = dirs
            .iter()
            .map(|&d| vd_bins::drainage_gates::node_under(&run.lattice, d))
            .collect();
        let kernel: Vec<(u8, i64, i64)> = dirs
            .iter()
            .map(|&d| {
                let dd = [d.x, d.y, d.z];
                let face = vd_seed::bend::face_of(dd);
                let (a, b) = vd_seed::bend::face_coords(face, dd);
                let e = f64::from(run.lattice.edge);
                let fi = (vd_seed::bend::unbend(a) + 1.0) * 0.5 * e - 0.5;
                let fj = (vd_seed::bend::unbend(b) + 1.0) * 0.5 * e - 0.5;
                (face.index() as u8, fi.floor() as i64, fj.floor() as i64)
            })
            .collect();
        let block: Vec<(u8, i32, i32)> = node
            .iter()
            .map(|&k| {
                let (f, i, j) = run.lattice.split(k);
                (f.index(), i >> 2, j >> 2)
            })
            .collect();
        for y in 0..px {
            for x in 0..px {
                let k = (y * px + x) as usize;
                for m in [(x > 0).then(|| k - 1), (y > 0).then(|| k - px as usize)]
                    .into_iter()
                    .flatten()
                {
                    let on = [
                        node[m] != node[k],
                        kernel[m] != kernel[k],
                        block[m] != block[k],
                    ];
                    t[0] += 1;
                    for (s, &o) in t[1..4].iter_mut().zip(&on) {
                        *s += usize::from(o);
                    }
                    if (h[m] < sea_m) != (h[k] < sea_m) {
                        t[4] += 1;
                        for (s, &o) in t[5..8].iter_mut().zip(&on) {
                            *s += usize::from(o);
                        }
                    }
                }
            }
        }
    }
    let pc = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "Planet({planet}): THE DRAWN COAST over {} windows of 160 km (every {}th of {} coast nodes): {} coast pixel pairs — on a \
         node's edge {:.1} % (chance {:.1} %), on a kernel line {:.1} % (chance {:.1} %), on a law-4 block's edge {:.1} % (chance \
         {:.1} %)",
        WINDOWS.min(shore.len()),
        shore.len() / WINDOWS.max(1),
        shore.len(),
        t[4],
        pc(t[5], t[4]),
        pc(t[1], t[0]),
        pc(t[6], t[4]),
        pc(t[2], t[0]),
        pc(t[7], t[4]),
        pc(t[3], t[0])
    );
}

/// ★ THE BANDS AT THE SEA, A MAP (B249 item 5; support only): `DIR/TAG_bands.png`, node by node — within 1 m of the sea's
/// level red, within 10 m orange on land and cyan under the sea, the rest of the land grey by its height and the sea floor
/// blue by its depth; the coast outlined.
fn bands(planet: u64, dir: &Path, tag: &str, map_w: u32) {
    let run = Run::load(planet, dir);
    let sea = i32::from(run.world.sea_m);
    let f = |i: usize| -> [u8; 3] {
        let h = i32::from(run.world.rows[i].z_m) - sea;
        let wet = run.sea(i);
        if h.abs() <= 1 {
            [230, 40, 40]
        } else if wet && (-h <= 10) {
            [60, 230, 230]
        } else if !wet && (h <= 10) {
            [250, 160, 30]
        } else if wet {
            let t = (f64::from(-h) / 6_000.0).clamp(0.0, 1.0);
            [
                0,
                (120.0 * (1.0 - t)) as u8 + 40,
                (200.0 * (1.0 - t)) as u8 + 55,
            ]
        } else {
            let t = (f64::from(h) / 3_000.0).clamp(0.0, 1.0);
            let g = (110.0 + 140.0 * t) as u8;
            [g, g, g]
        }
    };
    let path = dir.join(format!("{tag}_bands.png"));
    // The sea's own darkening in `node_map` would hide the bands under the sea: drawn here without it.
    let w = map_w;
    let h = w / 2;
    let mut img = image::RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = vd_bins::drainage_gates::node_under(&run.lattice, map_dir(x, y, w, h)) as usize;
            img.put_pixel(x, y, image::Rgb(f(i)));
        }
    }
    img.save(&path).expect("the map writes");
    println!("  map {}", path.display());
}

/// ★ THE LAND'S HEIGHTS at the end (the world's rows): the land's share of the globe, its mean and median height over the sea,
/// its share over 1 / 2 / 4 km, its highest node; the sea floor's median depth; and the land within 1 m of the sea's level.
/// ★ RAISED SHELVES (the graded front's highest apexes, 1.5–2.6 km over the sea every pass, 2026-11-14): does a delta top stand
/// high over the sea at a coast? Run `a`'s coast against run `b`'s: the land standing where `b` holds sea (its height), and the
/// COASTAL land (a node beside the connected sea) by its height, with the highest coastal nodes listed (height, sea
/// neighbours, `b`'s ground there). A fan laid from a high mouth would show as coastal land over a kilometre beside deep sea
/// that `b` holds as sea.
/// ★ THE RENDER STANDS OF THE GRADED FRONT (B252's verdict, the owner's renders): places chosen BY RULE where run `b` (the
/// graded front) and run `a` (the ring fill) differ most at the coast — (1) the largest regions of NEW LAND (land in `b`
/// where `a` holds the sea: the deltas and coastal plains), (2) the largest FLAT PLATFORMS of `a` (land within one metre
/// of its sea, eight-connected). Each region's stand is its node with the most of the region within two rings, at least
/// `SPACING_M` from the stands before it; the bearing is toward the nearest node under `b`'s sea. One machine line a stand:
/// `STAND kind node lat lon ux uy uz tx ty tz z_a z_b z_c` (heights over each run's own sea, m; `z_c` a third world's, 0 without).
fn delta_stands(planet: u64, a_dir: &Path, b_dir: &Path, c_dir: Option<&Path>) {
    const SPACING_M: u32 = 800_000;
    const PER_KIND: usize = 4;
    let a = Run::load(planet, a_dir);
    let b = Run::load(planet, b_dir);
    // A third world (today's game), read only for its ground at each stand (`z_c`, the line's last word).
    let third = c_dir.map(|d| Run::load(planet, d));
    // ★ IN DAYLIGHT: with `VD_STAND_SUN` (the star's direction in the body's frame, as the shard's told rows state it at the
    // captures' time) a stand is a node where the star stands at least `VD_STAND_SUN_MIN_DEG` (default 25°) over the horizon.
    let sun: Option<[f64; 3]> = std::env::var("VD_STAND_SUN").ok().map(|v| {
        let w: Vec<f64> = v
            .split(',')
            .map(|x| x.trim().parse().expect("VD_STAND_SUN x,y,z"))
            .collect();
        let l = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        [w[0] / l, w[1] / l, w[2] / l]
    });
    let sun_min = std::env::var("VD_STAND_SUN_MIN_DEG")
        .map_or(25.0, |v| v.parse::<f64>().expect("VD_STAND_SUN_MIN_DEG"))
        .to_radians()
        .sin();
    let lit = |i: u32| -> bool {
        sun.is_none_or(|s| {
            let u = vd_terrain::units::unit_of_direction(a.lattice.direction(i));
            u[0] * s[0] + u[1] * s[1] + u[2] * s[2] >= sun_min
        })
    };
    if let Some(s) = sun {
        println!(
            "THE STAR at ({:.4}, {:.4}, {:.4}); a stand needs it {:.0}° up",
            s[0],
            s[1],
            s[2],
            sun_min.asin().to_degrees()
        );
    }
    let n = a.lattice.node_count();
    let (sa, sb) = (i32::from(a.world.sea_m), i32::from(b.world.sea_m));
    println!("SEAS {sa} {sb}");
    let za = |i: usize| i32::from(a.world.rows[i].z_m) - sa;
    let zb = |i: usize| i32::from(b.world.rows[i].z_m) - sb;
    let land_a = |i: usize| !a.sea(i) && za(i) > 0;
    let land_b = |i: usize| !b.sea(i) && zb(i) > 0;
    let kinds: [(&str, &dyn Fn(usize) -> bool); 2] = [
        ("newland", &|i| land_b(i) && a.sea(i)),
        ("platform", &|i| land_a(i) && za(i) <= 1),
    ];
    let mut picked: Vec<u32> = Vec::new();
    for (kind, member) in kinds {
        // The regions: eight-connected members, by area.
        let mut label = vec![u32::MAX; n];
        let mut regions: Vec<(f64, Vec<u32>)> = Vec::new();
        for s in 0..n {
            if label[s] != u32::MAX || !member(s) {
                continue;
            }
            let id = regions.len() as u32;
            let mut nodes = vec![s as u32];
            label[s] = id;
            let mut k = 0;
            while k < nodes.len() {
                let i = nodes[k];
                k += 1;
                for j in a.lattice.neighbours(i) {
                    if (j != NO_NODE) && label[j as usize] == u32::MAX && member(j as usize) {
                        label[j as usize] = id;
                        nodes.push(j);
                    }
                }
            }
            let area: f64 = nodes.iter().map(|&i| a.lattice.area_m2(i) as f64).sum();
            regions.push((area, nodes));
        }
        let mut order: Vec<usize> = (0..regions.len()).collect();
        order.sort_by(|&x, &y| regions[y].0.total_cmp(&regions[x].0).then(x.cmp(&y)));
        let total: f64 = regions.iter().map(|r| r.0).sum();
        println!(
            "Planet({planet}) {kind}: {} regions, {:.0} km² in all; the ten largest {:?} km²",
            regions.len(),
            total / 1e6,
            order
                .iter()
                .take(10)
                .map(|&r| (regions[r].0 / 1e6).round())
                .collect::<Vec<_>>()
        );
        let mut taken = 0;
        for &r in &order {
            if taken == PER_KIND {
                break;
            }
            let nodes = &regions[r].1;
            // The region's most central node: the most region nodes within two rings.
            let score = |i: u32| -> usize {
                let mut seen: BTreeSet<u32> = BTreeSet::new();
                for j in a.lattice.neighbours(i) {
                    if j == NO_NODE {
                        continue;
                    }
                    seen.insert(j);
                    for m in a.lattice.neighbours(j) {
                        if m != NO_NODE {
                            seen.insert(m);
                        }
                    }
                }
                seen.iter()
                    .filter(|&&m| label[m as usize] == r as u32)
                    .count()
            };
            let Some(&c) = nodes
                .iter()
                .filter(|&&i| lit(i))
                .max_by(|&&x, &&y| score(x).cmp(&score(y)).then(y.cmp(&x)))
            else {
                continue;
            };
            if picked.iter().any(|&p| a.lattice.chord_m(p, c) < SPACING_M) {
                continue;
            }
            // The nearest node under b's sea, breadth first.
            let mut dist = std::collections::BTreeMap::new();
            let mut queue = std::collections::VecDeque::from([c]);
            dist.insert(c, 0u32);
            let mut sea_node = None;
            while let Some(i) = queue.pop_front() {
                if b.sea(i as usize) {
                    sea_node = Some(i);
                    break;
                }
                for j in a.lattice.neighbours(i) {
                    if (j != NO_NODE) && !dist.contains_key(&j) {
                        dist.insert(j, dist[&i] + 1);
                        queue.push_back(j);
                    }
                }
            }
            let Some(s) = sea_node else { continue };
            picked.push(c);
            taken += 1;
            let u = vd_terrain::units::unit_of_direction(a.lattice.direction(c));
            let v = vd_terrain::units::unit_of_direction(a.lattice.direction(s));
            let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            let mut t = [v[0] - dot * u[0], v[1] - dot * u[1], v[2] - dot * u[2]];
            let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-12);
            for x in &mut t {
                *x /= tl;
            }
            let lat = u[2].atan2(u[0].hypot(u[1])).to_degrees();
            let lon = u[1].atan2(u[0]).to_degrees();
            let mut hb: Vec<f64> = nodes.iter().map(|&i| f64::from(zb(i as usize))).collect();
            // Under a lake in b (standing water at its own level, not the sea's): the new land's lagoons and lakes.
            let lake_b = |i: usize| {
                let w = b.world.rows[i].water_m;
                (w != vd_terrain::artifact::DRY_M) && !b.sea(i)
            };
            let lakes = nodes.iter().filter(|&&i| lake_b(i as usize)).count();
            println!(
                "  {kind} region {:.0} km² ({} nodes; b's ground there median {:.0} m, max {:.0} m; {:.1} % of it under b's lakes, \
                 the stand {}): stand node {c} at {lat:.2}°, {lon:.2}°, the sea {} nodes away",
                regions[r].0 / 1e6,
                nodes.len(),
                pct(&mut hb.clone(), 0.5),
                pct(&mut hb, 1.0),
                100.0 * lakes as f64 / nodes.len() as f64,
                if lake_b(c as usize) {
                    format!(
                        "under a lake at {} m over the sea",
                        i32::from(b.world.rows[c as usize].water_m) - sb
                    )
                } else {
                    "dry".to_string()
                },
                dist[&s]
            );
            println!(
                "STAND {kind}{taken} {c} {lat:.4} {lon:.4} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {} {} {}",
                u[0],
                u[1],
                u[2],
                t[0],
                t[1],
                t[2],
                za(c as usize),
                zb(c as usize),
                third
                    .as_ref()
                    .map_or(0, |w| i32::from(w.world.rows[c as usize].z_m)
                        - i32::from(w.world.sea_m))
            );
        }
    }
}

fn raised(planet: u64, a_dir: &Path, b_dir: &Path) {
    let a = Run::load(planet, a_dir);
    let b = Run::load(planet, b_dir);
    let n = a.lattice.node_count();
    let (sa, sb) = (f64::from(a.world.sea_m), f64::from(b.world.sea_m));
    let mut all = 0.0f64;
    let mut new_land: Vec<(f64, f64)> = Vec::new();
    for run in [(&a, sa, "a"), (&b, sb, "b")] {
        let (r, s, tag) = run;
        let mut coastal: Vec<(f64, f64)> = Vec::new();
        let mut top: Vec<(f64, u32, usize, f64)> = Vec::new();
        for i in 0..n {
            if r.sea(i) {
                continue;
            }
            let h = f64::from(r.world.rows[i].z_m) - s;
            let wet = r
                .lattice
                .neighbours(i as u32)
                .iter()
                .filter(|&&m| (m != NO_NODE) && r.sea(m as usize))
                .count();
            if wet > 0 {
                let ar = r.lattice.area_m2(i as u32) as f64;
                coastal.push((h, ar));
                let other = if tag == "a" {
                    f64::from(b.world.rows[i].z_m) - sb
                } else {
                    f64::from(a.world.rows[i].z_m) - sa
                };
                top.push((h, i as u32, wet, other));
            }
        }
        let total: f64 = coastal.iter().map(|(_, ar)| ar).sum::<f64>().max(1.0);
        let over = |t: f64| {
            coastal
                .iter()
                .filter(|(h, _)| *h > t)
                .map(|(_, ar)| ar)
                .sum::<f64>()
                / total
        };
        let mut hs: Vec<f64> = coastal.iter().map(|(h, _)| *h).collect();
        println!(
            "  run {tag}: {} coastal nodes; their height median {:.0} m, 90th {:.0} m, 99th {:.0} m, max {:.0} m; over 100 / 500 / 1000 / \
             2000 m {:.2} / {:.2} / {:.3} / {:.3} %",
            coastal.len(),
            pct(&mut hs.clone(), 0.5),
            pct(&mut hs.clone(), 0.9),
            pct(&mut hs.clone(), 0.99),
            pct(&mut hs, 1.0),
            100.0 * over(100.0),
            100.0 * over(500.0),
            100.0 * over(1_000.0),
            100.0 * over(2_000.0)
        );
        top.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        for (h, i, wet, other) in top.iter().take(8) {
            println!(
                "    node {i}: {h:.0} m, {wet} sea neighbours; the other run there {other:.0} m"
            );
        }
    }
    for i in 0..n {
        let ar = a.lattice.area_m2(i as u32) as f64;
        all += ar;
        if !a.sea(i) && b.sea(i) {
            new_land.push((f64::from(a.world.rows[i].z_m) - sa, ar));
        }
    }
    let area: f64 = new_land.iter().map(|(_, ar)| ar).sum();
    let over = |t: f64| {
        new_land
            .iter()
            .filter(|(h, _)| *h > t)
            .map(|(_, ar)| ar)
            .sum::<f64>()
            / area.max(1.0)
    };
    let mut hs: Vec<f64> = new_land.iter().map(|(h, _)| *h).collect();
    if hs.is_empty() {
        println!("  land in a where b holds sea: none");
        return;
    }
    println!(
        "  land in a where b holds sea: {:.3} % of the globe ({} nodes); its height median {:.0} m, 90th {:.0} m, 99th {:.0} m, max \
         {:.0} m; over 100 / 500 / 1000 m {:.2} / {:.2} / {:.3} % of it",
        100.0 * area / all,
        new_land.len(),
        pct(&mut hs.clone(), 0.5),
        pct(&mut hs.clone(), 0.9),
        pct(&mut hs.clone(), 0.99),
        pct(&mut hs, 1.0),
        100.0 * over(100.0),
        100.0 * over(500.0),
        100.0 * over(1_000.0)
    );
}

fn hyps(planet: u64, dir: &Path) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let sea = f64::from(run.world.sea_m);
    let (mut all, mut land) = (0.0f64, 0.0f64);
    let mut heights: Vec<(f64, f64)> = Vec::new();
    let mut depths: Vec<f64> = Vec::new();
    let mut flat = 0.0f64;
    // ★ THE BANDS AT THE SEA (B249 item 5): the ground within 1 m and within 10 m of the sea's level, [sea floor, land].
    let mut band = [[0.0f64; 2]; 2];
    for i in 0..n {
        let a = run.lattice.area_m2(i as u32) as f64;
        all += a;
        let h = f64::from(run.world.rows[i].z_m) - sea;
        if run.sea(i) {
            depths.push(-h);
            flat += if h.abs() <= 1.0 { a } else { 0.0 };
            band[0][0] += if h.abs() <= 1.0 { a } else { 0.0 };
            band[1][0] += if h.abs() <= 10.0 { a } else { 0.0 };
        } else if h > 0.0 {
            land += a;
            heights.push((h, a));
            flat += if h <= 1.0 { a } else { 0.0 };
            band[0][1] += if h <= 1.0 { a } else { 0.0 };
            band[1][1] += if h <= 10.0 { a } else { 0.0 };
        }
    }
    println!(
        "  THE BANDS AT THE SEA: within 1 m {:.3} % of the globe (sea floor {:.3} %, land {:.3} %); within 10 m {:.3} % (sea floor \
         {:.3} %, land {:.3} %)",
        100.0 * (band[0][0] + band[0][1]) / all,
        100.0 * band[0][0] / all,
        100.0 * band[0][1] / all,
        100.0 * (band[1][0] + band[1][1]) / all,
        100.0 * band[1][0] / all,
        100.0 * band[1][1] / all
    );
    let mean = heights.iter().map(|(h, a)| h * a).sum::<f64>() / land.max(1.0);
    let over = |b: f64| {
        heights
            .iter()
            .filter(|(h, _)| *h > b)
            .map(|(_, a)| a)
            .sum::<f64>()
            / land.max(1.0)
    };
    let mut hs: Vec<f64> = heights.iter().map(|(h, _)| *h).collect();
    println!(
        "Planet({planet}): land {:.1} % of the globe; its height over the sea mean {mean:.0} m, median {:.0} m, over 1 / 2 / 4 km \
         {:.1} / {:.1} / {:.2} %, the highest {:.0} m; the sea floor's median depth {:.0} m; ground within 1 m of the sea's level \
         {:.2} % of the globe",
        100.0 * land / all,
        pct(&mut hs.clone(), 0.5),
        100.0 * over(1_000.0),
        100.0 * over(2_000.0),
        100.0 * over(4_000.0),
        pct(&mut hs, 1.0),
        pct(&mut depths, 0.5),
        100.0 * flat / all
    );
}

/// ★ THE PRESERVED ROCK BY THE PASS THAT LAST LAID IT, per system (km³), the largest passes first; and the nodes holding a
/// package over 1 km laid in a single pass.
fn by_pass(planet: u64, dir: &Path) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let steps = f64::from(STEPS);
    let mut vol = vec![[0.0f64; 8]; 520];
    let mut single = [0usize; 8];
    for i in 0..n {
        let a = run.lattice.area_m2(i as u32) as f64;
        for p in run.col.of(i) {
            let s = usize::from(p.setting & SETTING_MASK);
            vol[usize::from(p.age)][s] += f64::from(p.thick) / steps * a / 1.0e9;
            single[s] += usize::from((p.first == p.age) & (p.thick > 1_000 * STEPS));
        }
    }
    for s in 0..8 {
        let total: f64 = vol.iter().map(|v| v[s]).sum();
        if total <= 0.0 {
            continue;
        }
        let mut passes: Vec<(usize, f64)> =
            vol.iter().enumerate().map(|(p, v)| (p, v[s])).collect();
        passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top: Vec<String> = passes
            .iter()
            .take(8)
            .map(|(p, v)| format!("{p}: {v:.2e}"))
            .collect();
        println!(
            "  {:>8}: {total:.3e} km³ standing; the largest passes {}; {} packages over 1 km laid in one pass",
            names(&run)[s],
            top.join(", "),
            single[s]
        );
    }
}

/// ★ ONE NODE'S COLUMN, read whole: its ground, base, first ground and rock's rise, and every package oldest first.
fn node(planet: u64, dir: &Path, at: usize) {
    let run = Run::load(planet, dir);
    let steps = f64::from(STEPS);
    let first = read_words(&dir.join("first_ground.bin"), i32::from_le_bytes);
    let risen = read_words(&dir.join("rock_risen.bin"), i32::from_le_bytes);
    let m = |v: &Option<Vec<i32>>| v.as_ref().map_or(f64::NAN, |v| f64::from(v[at]) / steps);
    println!(
        "node {at}: ground {} m (sea {} m; under the sea {}), B {:.0} m, first ground {:.0} m, rock risen {:.0} m, crust {}, belt {}",
        run.world.rows[at].z_m,
        run.world.sea_m,
        run.sea(at),
        f64::from(run.col.base[at]) / steps,
        m(&first),
        m(&risen),
        run.crust[at],
        run.belt_kind[at]
    );
    for p in run.col.of(at) {
        println!(
            "  {:>9.1} m, passes {}–{}, {}{}, sand {}, evaporite {}",
            f64::from(p.thick) / steps,
            p.first,
            p.age,
            names(&run)[usize::from(p.setting & SETTING_MASK)],
            if p.setting & PACKAGE_FOLDED != 0 {
                " (folded)"
            } else {
                ""
            },
            p.share,
            p.evap
        );
    }
}

/// ★ A WINDOW OF THE GROUND about a node, in its face's own rows and columns: each node's ground over the sea (km, one
/// decimal), `*` where it holds talus laid in the last `recent` passes.
fn window(planet: u64, dir: &Path, at: u32, half: i32, recent: u16) {
    let run = Run::load(planet, dir);
    let (face, i0, j0) = run.lattice.split(at);
    let sea = f64::from(run.world.sea_m);
    let last = run.col.pk.iter().map(|p| p.age).max().unwrap_or(0);
    println!(
        "Planet({planet}): the ground over the sea (km) about node {at}, rows j, columns i; * talus of the last {recent} passes"
    );
    for j in (j0 - half)..=(j0 + half) {
        let row: Vec<String> = ((i0 - half)..=(i0 + half))
            .map(|i| {
                let e = run.lattice.edge as i32;
                if (i < 0) | (j < 0) | (i >= e) | (j >= e) {
                    return "      ".to_string();
                }
                let k = run.lattice.index(face, i, j) as usize;
                let h = (f64::from(run.world.rows[k].z_m) - sea) / 1_000.0;
                let talus =
                    run.col.of(k).iter().any(|p| {
                        p.setting & SETTING_MASK == SETTING_TALUS && p.age + recent > last
                    });
                format!("{h:>5.1}{}", if talus { '*' } else { ' ' })
            })
            .collect();
        println!("  {j:>5}: {}", row.join(""));
    }
}

/// ★ THE PITS AT THE END: the nodes whose ground stands more than 12 km under the sea's level, how many, whether the sea
/// covers them, and the deepest read whole with their eight neighbours.
fn pits(planet: u64, dir: &Path) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let sea = i32::from(run.world.sea_m);
    let depth = |i: usize| i32::from(run.world.rows[i].z_m) - sea;
    let pit: Vec<usize> = (0..n).filter(|&i| depth(i) < -12_000).collect();
    let in_sea = pit.iter().filter(|&&i| run.sea(i)).count();
    let crust: Vec<f64> = pit.iter().map(|&i| f64::from(run.crust[i])).collect();
    println!(
        "Planet({planet}): {} nodes more than 12 km under the sea ({in_sea} under the connected sea); crust share 10th/50th/90th \
         {:.0} / {:.0} / {:.0}",
        pit.len(),
        pct(&mut crust.clone(), 0.1),
        pct(&mut crust.clone(), 0.5),
        pct(&mut crust.clone(), 0.9)
    );
    let mut order = pit.clone();
    order.sort_by_key(|&i| depth(i));
    for &i in order.iter().take(6) {
        let pk = run.col.of(i);
        println!(
            "  node {i}: {} m under the sea, B {:.0} m over the ladder, {} packages ({} m), crust {}, sea {}",
            -depth(i),
            f64::from(run.col.base[i]) / f64::from(STEPS),
            pk.len(),
            pk.iter().map(|p| p.thick).sum::<i32>() / STEPS,
            run.crust[i],
            run.sea(i)
        );
        let ring: Vec<String> = run
            .lattice
            .neighbours(i as u32)
            .iter()
            .filter(|&&m| m != NO_NODE)
            .map(|&m| format!("{}", depth(m as usize)))
            .collect();
        println!("    the neighbours' depth: {}", ring.join(" "));
    }
}

/// ★ R1 (ruling B239 item 4) from a run's files: the sea's level and the land's share at the first and last pass
/// (`sea_passes.csv`), and the sampled nodes (every 16th) that are land at the end — bare or covered by the column — their
/// median height over the running sea at the end, its mean over the history, and the history's share in which that median
/// stood within 100 / 200 / 400 m of the sea.
fn r1(planet: u64, dir: &Path) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let csv = std::fs::read_to_string(dir.join("sea_passes.csv")).expect("the sea's passes");
    let rows: Vec<Vec<f64>> = csv
        .lines()
        .skip(1)
        .map(|l| l.split(',').map(|v| v.parse().expect("a number")).collect())
        .collect();
    let (first, last) = (&rows[0], &rows[rows.len() - 1]);
    let sea_min = rows.iter().map(|r| r[1]).fold(f64::MAX, f64::min);
    let sea_max = rows.iter().map(|r| r[1]).fold(f64::MIN, f64::max);
    println!(
        "R1 Planet({planet}): {} passes; the sea {:.0} → {:.0} m over the ladder radius (min {sea_min:.0}, max {sea_max:.0}); the \
         land's share of the globe {:.1} → {:.1} %",
        rows.len(),
        first[1],
        last[1],
        100.0 * first[2],
        100.0 * last[2]
    );
    let sample = read_bytes(&dir.join("sea_sample.bin")).expect("the sample reads");
    let stride = vd_bins::solve_copy::SEA_SAMPLE_STRIDE;
    let per = n.div_ceil(stride);
    let passes = sample.len() / 2 / per;
    let at = |pass: usize, k: usize| {
        let o = 2 * (pass * per + k);
        f64::from(i16::from_le_bytes([sample[o], sample[o + 1]]))
    };
    for (name, bare) in [("the bare platforms", true), ("the covered land", false)] {
        let picked: Vec<usize> = (0..per)
            .filter(|&k| {
                let i = k * stride;
                !run.sea(i) && at(passes - 1, k) > 0.0 && (run.col.of(i).is_empty() == bare)
            })
            .collect();
        let mut medians = Vec::with_capacity(passes);
        for pass in 0..passes {
            let mut v: Vec<f64> = picked.iter().map(|&k| at(pass, k)).collect();
            medians.push(pct(&mut v, 0.5));
        }
        let mean = medians.iter().sum::<f64>() / passes as f64;
        let within = |b: f64| {
            100.0 * medians.iter().filter(|&&m| m.abs() <= b).count() as f64 / passes as f64
        };
        let mut end: Vec<f64> = picked.iter().map(|&k| at(passes - 1, k)).collect();
        println!(
            "  {name} ({} sampled nodes): their median height over the sea at the end {:.0} m (10th–90th {:.0}–{:.0}); time-mean \
             {mean:.0} m; the median within 100 / 200 / 400 m of the sea for {:.1} / {:.1} / {:.1} % of the history",
            picked.len(),
            pct(&mut end.clone(), 0.5),
            pct(&mut end.clone(), 0.1),
            pct(&mut end, 0.9),
            within(100.0),
            within(200.0),
            within(400.0)
        );
    }
}

/// ★ THE SPIKES THROUGH THE HISTORY (R1's every-16th sample): at each pass's end, the sampled nodes standing over 10 km
/// above the running sea or under 12 km below it (Earth's deepest trench is 11 km under its sea), their extremes, and the
/// largest change of any sampled node over the pass.
fn spikes(planet: u64, dir: &Path) {
    let n = if planet == 0 {
        vd_terrain::home::home_moon()
    } else {
        find(planet).0
    }
    .macro_lattice()
    .expect("a lattice")
    .node_count();
    let sample = read_bytes(&dir.join("sea_sample.bin")).expect("the sample reads");
    let per = n.div_ceil(vd_bins::solve_copy::SEA_SAMPLE_STRIDE);
    let passes = sample.len() / 2 / per;
    let at = |pass: usize, k: usize| {
        let o = 2 * (pass * per + k);
        i32::from(i16::from_le_bytes([sample[o], sample[o + 1]]))
    };
    println!(
        "Planet({planet}): {passes} passes, {per} sampled nodes; by pass: over +10 km / under −12 km, the highest, the lowest, the \
         largest change over the pass (m)"
    );
    for pass in 0..passes {
        let (mut high, mut low, mut top, mut bottom, mut jump) =
            (0usize, 0usize, i32::MIN, i32::MAX, 0i32);
        for k in 0..per {
            let h = at(pass, k);
            high += usize::from(h > 10_000);
            low += usize::from(h < -12_000);
            top = top.max(h);
            bottom = bottom.min(h);
            if pass > 0 {
                jump = jump.max((h - at(pass - 1, k)).abs());
            }
        }
        if (high + low > 0) | (jump > 2_000) {
            println!(
                "  pass {pass:>3}: {high:>6} / {low:>6}; {top:>6} {bottom:>7}; jump {jump:>6}"
            );
        }
    }
}

/// ★ A NODE'S HEIGHT THROUGH THE HISTORY (R1's every-16th sample, `sea_sample.bin`): the sampled nodes within two rings of
/// `at`, their height over the running sea at each pass from `from` (whole metres, clamped to ±32 767 m by the sample).
fn history(planet: u64, dir: &Path, at: u32, from: usize) {
    let run = Run::load(planet, dir);
    let n = run.lattice.node_count();
    let sample = read_bytes(&dir.join("sea_sample.bin")).expect("the sample reads");
    let per = n.div_ceil(vd_bins::solve_copy::SEA_SAMPLE_STRIDE);
    let passes = sample.len() / 2 / per;
    let mut near: BTreeSet<u32> = BTreeSet::from([at]);
    for _ in 0..5 {
        let ring: Vec<u32> = near
            .iter()
            .flat_map(|&k| run.lattice.neighbours(k))
            .filter(|&k| k != NO_NODE)
            .collect();
        near.extend(ring);
    }
    let picked: Vec<u32> = near
        .into_iter()
        .filter(|&k| k as usize % vd_bins::solve_copy::SEA_SAMPLE_STRIDE == 0)
        .collect();
    println!(
        "Planet({planet}): {passes} passes; the sampled nodes near {at}: {picked:?}; their height over the sea (m) by pass"
    );
    for pass in from..passes {
        let row: Vec<String> = picked
            .iter()
            .map(|&k| {
                let at = 2 * (pass * per + k as usize / vd_bins::solve_copy::SEA_SAMPLE_STRIDE);
                format!("{:>7}", i16::from_le_bytes([sample[at], sample[at + 1]]))
            })
            .collect();
        println!("  pass {pass:>3}: {}", row.join(" "));
    }
}

/// Two pictures one over the other (a pair for the owner's folder), with a gap.
fn stack(a: &Path, b: &Path, out: &Path) {
    let a = image::open(a).expect("the first picture").to_rgb8();
    let b = image::open(b).expect("the second picture").to_rgb8();
    let w = a.width().max(b.width());
    let mut img =
        image::RgbImage::from_pixel(w, a.height() + b.height() + 12, image::Rgb([255, 255, 255]));
    image::imageops::replace(&mut img, &a, 0, 0);
    image::imageops::replace(&mut img, &b, 0, i64::from(a.height() + 12));
    img.save(out).expect("the pair writes");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let planet = |k: usize| -> u64 { args.get(k).expect("PLANET").parse().expect("a planet seed") };
    match args.first().map(String::as_str) {
        Some("thick") => thick(planet(1), Path::new(&args[2]), &args[3]),
        Some("spikes") => spikes(planet(1), Path::new(&args[2])),
        Some("stack") => stack(
            Path::new(&args[1]),
            Path::new(&args[2]),
            Path::new(&args[3]),
        ),
        Some("pits") => pits(planet(1), Path::new(&args[2])),
        Some("bypass") => by_pass(planet(1), Path::new(&args[2])),
        Some("hyps") => hyps(planet(1), Path::new(&args[2])),
        Some("node") => node(
            planet(1),
            Path::new(&args[2]),
            args[3].parse().expect("NODE"),
        ),
        Some("window") => window(
            planet(1),
            Path::new(&args[2]),
            args[3].parse().expect("NODE"),
            args.get(4).map_or(10, |s| s.parse().expect("HALF")),
            args.get(5).map_or(4, |s| s.parse().expect("RECENT")),
        ),
        Some("stands") => stands(planet(1), Path::new(&args[2])),
        Some("cover-stands") => cover_stands(planet(1), Path::new(&args[2])),
        Some("coast") => coast(planet(1), Path::new(&args[2])),
        Some("bands") => bands(
            planet(1),
            Path::new(&args[2]),
            &args[3],
            args.get(4).map_or(1_440, |s| s.parse().expect("MAP_W")),
        ),
        Some("r1") => r1(planet(1), Path::new(&args[2])),
        Some("close") => close(
            planet(1),
            Path::new(&args[2]),
            &args[3],
            &args[4]
                .split(',')
                .map(|v| v.parse().expect("a node"))
                .collect::<Vec<u32>>(),
            Path::new(&args[5]),
        ),
        Some("history") => history(
            planet(1),
            Path::new(&args[2]),
            args[3].parse().expect("NODE"),
            args.get(4).map_or(0, |s| s.parse().expect("FROM")),
        ),
        Some("size") => size(planet(1), Path::new(&args[2]), &args[3]),
        Some("map") => map(
            planet(1),
            Path::new(&args[2]),
            &args[3],
            args.get(4).map_or(1_440, |s| s.parse().expect("MAP_W")),
        ),
        Some("strike") => strike(planet(1), Path::new(&args[2]), &args[3]),
        Some("raised") => raised(planet(1), Path::new(&args[2]), Path::new(&args[3])),
        Some("delta-stands") => delta_stands(
            planet(1),
            Path::new(&args[2]),
            Path::new(&args[3]),
            args.get(4).map(Path::new),
        ),
        _ => {
            eprintln!("size PLANET DIR TAG | map PLANET DIR TAG [MAP_W] | strike PLANET DIR TAG");
        }
    }
}
