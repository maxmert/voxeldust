//! ★ THE ECOTONES PER 16 m CELL ON THE STORED HOME PLANET (ruling B241; the study `docs/investigation/2026-11-11/
//! ecotone_sources.md` §5–§6 and §9–§10). A READING, NOT A DRAWING: nothing is drawn by the game, nothing is written to the
//! store, nothing crosses, the world does not move. The stored artifact, its climate record and the finished 128 m and 16 m
//! tiles are read with the cluster DOWN through a copy-on-write clone of the store file (`VD_REALM_STORE`), and
//! [`vd_terrain::substance::ecotone`]'s laws run at each 16 m cell: the air at the cell's own height (the climate's closed
//! form), BIOME1's α from B221's bucket at the cell's own soil depth (`soil::tile_ground`'s steady soil), and the two edge
//! widths — (a) the law's sharp edge, each cell's share the area of its 4 × 4 sub-samples of the cells' interpolated fields
//! in each outcome (the edge where the shader would draw it), and (b) the years' spread (Huybers & Curry's σ_T, Conrad's
//! rain), the shares the outcomes' expectation.
//!
//! **MODES.**
//! - `count` — the 16 m and 128 m finished tiles the store holds under each input word (any body's store).
//! - `list [MAX]` — the held 16 m nodes whose node-level BIOME1 form differs from a neighbour's, by the kind of edge
//!   (treeline: a forest beside tundra or the polar desert; forest–grass: a forest beside grass, scrub or desert), with the
//!   3 × 3 block held round them; and the closed form against the rows' byte at those nodes.
//! - `stands OUT TAG [NODE …] [--radius R] [--quad M D] [--cores N]` — per stand: the panels (today per node | per cell
//!   sharp | per cell with the spread) of the life forms and the floor over a hillshade with a scale bar, α, the forest's
//!   share, a cross-section and an oblique view; the numbers (land changing class, the ecotones' widths, the straight-line
//!   check of B233, the 16 m → 128 m fold, the table's error, the cost).
//! - `planet OUT TAG [MAP_W] [CORES]` — every land node's form under today's α (the aridity byte's `min(1, P/PET)`) and
//!   under BIOME1's own α from B221's bucket at the node's soil depth; the maps and the share of the land that changes.
//!
//! `VD_REALM_STORE=<a clone of the home planet's store file, the cluster down> cargo run --release -p vd-bins --example
//! ecotone_bench -- MODE …`

#![allow(
    clippy::needless_range_loop,
    reason = "a bench's colour channels and forms indexed side by side across arrays"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::stub::built_store::{FineAt, FineForm, fine_word_range, fine_words, read_fine_record};
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::tile::{WET_FULL, decode_water_levels, input_word_of};
use vd_terrain::gf::Gf;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::seasons::grid::unit;
use vd_terrain::soil::{RIVER_WHOLE, tile_ground};
use vd_terrain::substance::ecotone::{
    self as eco, CellAir, NodeTable, PetLaw, Place, Point, Quadrature, Shares,
};
use vd_terrain::substance::floor as fl;
use vd_terrain::substance::{
    Context, CoverClimate, Ground, LIFE_FORMS, LifeForm, SubstanceWords, WetClimate, is_lake,
    is_sea, kept_types, rain_mm_yr, runoff_of_row, temperature_k,
};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;
/// The eight stands of the earlier benches (`surface_bench`, `soil_bench`, B211–B228).
const STANDS: [u32; 8] = [
    4_731_088, 168_007, 1_272, 5_121_968, 4_862_131, 22_095, 8_791_739, 3_297_085,
];
/// The sub-samples a side of the sharp edge's share (a).
const SUB_A: usize = 4;
/// The 16 m cells a 128 m cell holds along an edge.
const SUB_128: usize = 8;

// ---- THE WORLD ------------------------------------------------------------------------------------------------------------

struct World {
    body: vd_terrain::BodyDefinition,
    lattice: MacroLattice,
    artifact: vd_terrain::artifact::Artifact,
    store: vd_io_prod::store::RedbStore,
    cover: CoverClimate,
    wet: WetClimate,
    air: CellAir,
    law: PetLaw,
    words: SubstanceWords,
    age: Gf,
    year_days: Gf,
}

fn open_store() -> vd_io_prod::store::RedbStore {
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file")
}

fn world() -> World {
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let charter = vd_bins::home_body_charter(UNIVERSE).expect("its charter");
    let solve_words = vd_bins::solve_words_of(&charter);
    let lattice = body.macro_lattice().expect("a lattice");
    let store = open_store();
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(UNIVERSE),
        &lattice,
    )
    .expect("the stored rows agree with their head")
    .expect("an artifact is stored");
    let record = vd_bins::artifact_store::read_sea_wind(&store, artifact.digest())
        .expect("the store holds the artifact's climate record");
    let words = SubstanceWords::of(&solve_words);
    let cover = CoverClimate::new(&record, &words, artifact.sea_m)
        .expect("a record with the plants' seasons");
    let wet = WetClimate::new(&record, &words).expect("a record with the seasons' shares");
    let laws = vd_terrain::climate::climate_laws(&body, &solve_words, Gf::ZERO);
    // The fine tiles' heights are metres over the sea: the datum (the sea's level on a wet body) is nought there.
    let air =
        CellAir::new(&record, laws.lapse_k_m, Gf::ZERO).expect("a record with its seasons' air");
    let law = PetLaw {
        words: vd_terrain::seasons::balance::balance_words(&body, &solve_words),
        scale_height_m: Gf::from_i64(i64::from(solve_words.scale_height_m.unwrap_or(0))),
    };
    World {
        age: Gf::from_i64(words.age_yr as i64),
        year_days: Gf::from_i64(words.year_s as i64) / Gf::from_i64(86_400),
        body,
        lattice,
        artifact,
        store,
        cover,
        wet,
        air,
        law,
        words,
    }
}

impl World {
    fn ctx(&self) -> Context<'_> {
        Context {
            lattice: &self.lattice,
            rows: &self.artifact,
            sea_m: self.artifact.sea_m,
            words: self.words,
        }
    }

    fn node_dir(&self, node: u32) -> [Gf; 3] {
        unit(self.lattice.direction(node))
    }

    /// The node's height over the sea, m.
    fn node_height(&self, node: u32) -> f64 {
        f64::from(self.artifact.rows[node as usize].z_m) - f64::from(self.artifact.sea_m)
    }
}

/// ★ TODAY'S NODE (the game's path, as the client draws it and the floor bench reads it): the row's byte air, α from the
/// aridity byte, its form, kept types, green share and floor; `None` for water.
#[derive(Clone, Copy, Debug)]
struct Today {
    form: LifeForm,
    alpha: f64,
    floor: [f64; 5],
}

fn floor_of(f: &fl::Floor) -> [f64; 5] {
    [
        f.broadleaf_litter,
        f.needle_litter,
        f.moss,
        f.living,
        f.soil,
    ]
    .map(Gf::to_f64)
}

fn today(w: &World, node: u32) -> Option<Today> {
    let ctx = w.ctx();
    let Some(Ground::Land(g)) = vd_terrain::substance::node(&ctx, node, None) else {
        return None;
    };
    let row = w.artifact.rows.get(node as usize).copied()?;
    let dir = w.node_dir(node);
    let (Some(alpha), Some(climate)) = (g.alpha, w.cover.climate(dir, row)) else {
        return Some(Today {
            form: LifeForm::Bare,
            alpha: 0.0,
            floor: [0.0, 0.0, 0.0, 0.0, 1.0],
        });
    };
    let (form, kept) = kept_types(&climate, alpha);
    let green = w.cover.green(dir, row);
    let (air, sun) = w.cover.seasons_at(dir, row);
    let moss = fl::moss_persists(fl::floor_transmittance(green), &fl::active_sun(&air, &sun));
    let aet = rain_mm_yr(row) - runoff_of_row(row);
    Some(Today {
        form,
        alpha: alpha.to_f64(),
        floor: floor_of(&fl::floor(form, kept, green, aet, moss)),
    })
}

fn is_forest(f: LifeForm) -> bool {
    matches!(f, LifeForm::Broadleaf | LifeForm::Conifer)
}

// ---- THE COLOURS ------------------------------------------------------------------------------------------------------------

const WATER_RGB: [f64; 3] = [70.0, 110.0, 190.0];
/// The planet's map word of a land node with no soil (its form moot).
const ROCK_NODE: u8 = 254;
const ROCK_RGB: [f64; 3] = [150.0, 140.0, 130.0];
const NONE_RGB: [f64; 3] = [0.0, 0.0, 0.0];
const FORM_NAMES: [&str; LIFE_FORMS] = [
    "POLAR DESERT",
    "DESERT",
    "TUNDRA",
    "GRASS",
    "SCRUB",
    "BROADLEAF",
    "CONIFER",
];
const FLOOR_NAMES: [&str; 5] = ["BROAD LITTER", "NEEDLES", "MOSS", "LIVING COVER", "SOIL"];

fn form_rgb(k: usize) -> [f64; 3] {
    [
        [105.0, 105.0, 120.0],
        [225.0, 200.0, 150.0],
        [190.0, 170.0, 215.0],
        [195.0, 210.0, 85.0],
        [150.0, 130.0, 60.0],
        [60.0, 150.0, 55.0],
        [25.0, 85.0, 55.0],
    ][k]
}

fn floor_rgb(k: usize) -> [f64; 3] {
    [
        [200.0, 120.0, 45.0],
        [140.0, 55.0, 30.0],
        [60.0, 175.0, 70.0],
        [205.0, 215.0, 90.0],
        [150.0, 120.0, 85.0],
    ][k]
}

fn ramp(t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops = [
        [25.0, 10.0, 40.0],
        [115.0, 30.0, 105.0],
        [205.0, 65.0, 60.0],
        [245.0, 155.0, 40.0],
        [252.0, 250.0, 165.0],
    ];
    let x = t * 4.0;
    let k = (x.floor() as usize).min(3);
    let f = x - k as f64;
    [0, 1, 2].map(|j| stops[k][j] * (1.0 - f) + stops[k + 1][j] * f)
}

fn mix(shares: &[f32], colour: &dyn Fn(usize) -> [f64; 3]) -> [f64; 3] {
    let total: f64 = shares.iter().map(|&s| f64::from(s)).sum();
    if total <= 0.0 {
        return NONE_RGB;
    }
    let mut c = [0.0; 3];
    for (k, &s) in shares.iter().enumerate() {
        let rgb = colour(k);
        for j in 0..3 {
            c[j] += f64::from(s) / total * rgb[j];
        }
    }
    c
}

// ---- A TINY CANVAS (the panels, their words and the scale bar) -----------------------------------------------------------

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

/// A 5 × 7 bitmap font for the panels' words (upper case, digits, a few signs).
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 15],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 17, 25, 21, 19, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 21, 10],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        ',' => [0, 0, 0, 0, 12, 4, 8],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '/' => [1, 2, 2, 4, 8, 8, 16],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        ':' => [0, 12, 12, 0, 12, 12, 0],
        '%' => [25, 26, 2, 4, 11, 11, 19],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        '|' => [4, 4, 4, 4, 4, 4, 4],
        '\'' => [4, 4, 8, 0, 0, 0, 0],
        _ => [0; 7],
    }
}

impl Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Canvas {
        let mut rgb = Vec::with_capacity(w * h * 3);
        for _ in 0..w * h {
            rgb.extend_from_slice(&bg);
        }
        Canvas { w, h, rgb }
    }

    fn put(&mut self, x: usize, y: usize, c: [f64; 3]) {
        if x < self.w && y < self.h {
            let k = (y * self.w + x) * 3;
            for j in 0..3 {
                self.rgb[k + j] = c[j].round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    fn rect(&mut self, x0: usize, y0: usize, w: usize, h: usize, c: [f64; 3]) {
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                self.put(x, y, c);
            }
        }
    }

    /// Words at `(x, y)`, each pixel of the font `s` pixels.
    fn text(&mut self, x: usize, y: usize, s: usize, words: &str, c: [f64; 3]) {
        for (i, ch) in words.chars().enumerate() {
            let g = glyph(ch.to_ascii_uppercase());
            for (row, bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if bits & (16 >> col) != 0 {
                        self.rect(x + (i * 6 + col) * s, y + row * s, s, s, c);
                    }
                }
            }
        }
    }

    /// A scale bar of `metres` at `px_per_m` with its words, white on a dark plate.
    fn scale_bar(&mut self, x: usize, y: usize, px_per_m: f64, metres: f64) {
        let len = (metres * px_per_m).round() as usize;
        self.rect(x - 6, y - 6, len + 12, 40, [20.0, 20.0, 20.0]);
        self.rect(x, y, len, 6, [255.0, 255.0, 255.0]);
        for t in [0, len / 2, len.saturating_sub(3)] {
            self.rect(x + t, y - 4, 3, 14, [255.0, 255.0, 255.0]);
        }
        let label = if metres >= 1_000.0 {
            format!("{} KM", metres / 1_000.0)
        } else {
            format!("{metres} M")
        };
        self.text(x, y + 12, 2, &label, [255.0, 255.0, 255.0]);
    }

    fn save(&self, path: &Path) {
        image::RgbImage::from_raw(self.w as u32, self.h as u32, self.rgb.clone())
            .expect("a picture")
            .save(path)
            .expect("the picture writes");
        println!("  picture {}", path.display());
    }

    /// The canvas halved (each pixel the mean of four).
    fn half(&self) -> Canvas {
        let (w, h) = (self.w / 2, self.h / 2);
        let mut out = Canvas::new(w, h, [0, 0, 0]);
        for y in 0..h {
            for x in 0..w {
                let mut c = [0.0; 3];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let k = ((2 * y + dy) * self.w + 2 * x + dx) * 3;
                    for j in 0..3 {
                        c[j] += f64::from(self.rgb[k + j]) / 4.0;
                    }
                }
                out.put(x, y, c);
            }
        }
        out
    }
}

/// A hillshade in `[0, 1]` (the star from the north-west, 45° up) of heights `z` on `w` a side, `cell_m` apart.
fn shade(z: &[f64], w: usize, cell_m: f64, k: usize) -> f64 {
    let (x, y) = (k % w, k / w);
    let h = z.len() / w;
    let at = |xx: usize, yy: usize| z[yy * w + xx];
    let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
    let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
    let dzdx = (at(x1, y) - at(x0, y)) / ((x1 - x0).max(1) as f64 * cell_m);
    let dzdy = (at(x, y1) - at(x, y0)) / ((y1 - y0).max(1) as f64 * cell_m);
    if !(dzdx.is_finite() && dzdy.is_finite()) {
        return 0.6;
    }
    let n = (dzdx * dzdx + dzdy * dzdy + 1.0).sqrt();
    ((0.5 * dzdx + 0.5 * dzdy + std::f64::consts::FRAC_1_SQRT_2) / n).clamp(0.0, 1.0)
}

/// Panels side by side over a hillshade: each `colour(k)` at cell `k` of a `w`-wide square, titled; a scale bar under the
/// first; a legend row.
#[allow(
    clippy::too_many_arguments,
    reason = "a picture's panels, titles, colours and legend"
)]
fn panels(
    path: &Path,
    title: &str,
    w: usize,
    z: &[f64],
    cell_m: f64,
    titles: &[&str],
    colour: &[&dyn Fn(usize) -> Option<[f64; 3]>],
    legend: &[(&str, [f64; 3])],
) {
    let gap = 24;
    let top = 70;
    let bottom = 120;
    let n = titles.len();
    let mut c = Canvas::new(n * w + (n + 1) * gap, top + w + bottom, [235, 235, 235]);
    c.text(gap, 10, 3, title, [10.0, 10.0, 10.0]);
    for (p, t) in titles.iter().enumerate() {
        let x0 = gap + p * (w + gap);
        c.text(x0, 42, 3, t, [10.0, 10.0, 10.0]);
        for k in 0..w * w {
            let (x, y) = (k % w, k / w);
            let lit = 0.35 + 0.65 * shade(z, w, cell_m, k);
            let rgb = colour[p](k).map_or(NONE_RGB, |rgb| rgb.map(|v| v * lit));
            c.put(x0 + x, top + y, rgb);
        }
    }
    let px_per_m = 1.0 / cell_m;
    let bar = if w as f64 * cell_m > 12_000.0 {
        4_000.0
    } else {
        1_000.0
    };
    c.scale_bar(gap + 20, top + w - 50, px_per_m, bar);
    let mut x = gap;
    for (name, rgb) in legend {
        c.rect(x, top + w + 20, 28, 28, *rgb);
        c.text(x + 36, top + w + 27, 2, name, [10.0, 10.0, 10.0]);
        x += 36 + name.len() * 12 + 40;
    }
    c.save(path);
    c.half().save(&path.with_file_name(format!(
        "{}_half.png",
        path.file_stem().and_then(|s| s.to_str()).unwrap_or("panel")
    )));
}

// ---- THE STORE'S TILES ---------------------------------------------------------------------------------------------------

/// One level's stored finished tiles `keys` (those the store holds), with their water, in a book.
fn load(w: &World, level: FineLevel, keys: &[TileKey]) -> FineBook {
    let mut book =
        FineBook::new(level, &w.body, &w.lattice, w.artifact.sea_m).expect("the level applies");
    let input = input_word_of(level, w.artifact.digest());
    for &key in keys {
        let at = FineAt {
            form: FineForm::Finished,
            input,
            level: level.id(),
            face: key.face.index(),
            tx: key.tx as u32,
            ty: key.ty as u32,
        };
        let Ok(Some(bytes)) = read_fine_record(&w.store, &at) else {
            continue;
        };
        if let Some((_, lv)) = decode_water_levels(&bytes, level) {
            assert!(book.insert_water_from(key, 0, lv), "a stored tile is held");
        }
    }
    book
}

/// The finished tiles of `level` the store holds under `input` (their keys only).
fn held_tiles(
    store: &vd_io_prod::store::RedbStore,
    input: u64,
    level: u8,
) -> BTreeSet<(u8, u32, u32)> {
    use vd_sim::io::Store as _;
    let (mut from, _) = fine_word_range(FineForm::Finished, input);
    from.push(level);
    let mut to = fine_word_range(FineForm::Finished, input).0;
    to.push(level + 1);
    let mut out = BTreeSet::new();
    // Bounded reads (the values come with the keys): a few hundred rows at a time.
    loop {
        let rows = store.range(&from, &to, 256);
        let Some((last, _)) = rows.last() else { break };
        let last = last.clone();
        for (k, _) in &rows {
            if k.len() >= 19 {
                out.insert((
                    k[10],
                    u32::from_be_bytes([k[11], k[12], k[13], k[14]]),
                    u32::from_be_bytes([k[15], k[16], k[17], k[18]]),
                ));
            }
        }
        // Past the last tile seen: its prefix with the next tile index.
        if last.len() < 19 {
            break;
        }
        let mut next = last[..19].to_vec();
        let mut i = 18;
        loop {
            if next[i] == 0xff {
                next[i] = 0;
                i -= 1;
            } else {
                next[i] += 1;
                break;
            }
        }
        from = next;
    }
    out
}

// ---- MODE: count -----------------------------------------------------------------------------------------------------------

fn count() {
    let store = vd_bins::open_realm_store(&vd_bins::process_env(), RealmId::Planet(0))
        .expect("the store opens")
        .expect("VD_REALM_STORE names a store file");
    for word in fine_words(&store, FineForm::Finished).expect("the words") {
        let l1 = held_tiles(&store, word, FineLevel::L1.id()).len();
        let l2 = held_tiles(&store, word, FineLevel::L2.id()).len();
        println!("  input word {word:016x}: 128 m tiles {l1}, 16 m tiles {l2}");
    }
}

// ---- MODE: list ------------------------------------------------------------------------------------------------------------

fn list(max: usize) {
    let w = world();
    let input = input_word_of(FineLevel::L2, w.artifact.digest());
    let held = held_tiles(&w.store, input, FineLevel::L2.id());
    println!(
        "THE HELD 16 m NODES: {} under the artifact's word {input:016x}",
        held.len()
    );
    let edge = w.lattice.edge as i32;
    let mut rows: Vec<(String, u32, usize, f64, String)> = Vec::new();
    let mut byte_err: Vec<f64> = Vec::new();
    for &(face, tx, ty) in &held {
        let f = Face::from_index(face).expect("a face");
        let node = w.lattice.index(f, tx as i32, ty as i32);
        let Some(me) = today(&w, node) else { continue };
        // The closed form against the row's byte at the node's own height.
        let row = w.artifact.rows[node as usize];
        let d = w.node_dir(node);
        let closed = w
            .air
            .annual_k(w.air.sea_air_k(d), Gf::from_f64(w.node_height(node)));
        byte_err.push(closed.to_f64() - temperature_k(row).to_f64());
        let mut held3 = 0;
        let mut kinds: BTreeSet<&str> = BTreeSet::new();
        let mut forms: BTreeSet<usize> = BTreeSet::new();
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (i, j) = (tx as i32 + dx, ty as i32 + dy);
                if !(0..edge).contains(&i) || !(0..edge).contains(&j) {
                    continue;
                }
                if held.contains(&(face, i as u32, j as u32)) {
                    held3 += 1;
                }
                let Some(other) = today(&w, w.lattice.index(f, i, j)) else {
                    continue;
                };
                forms.insert(other.form as usize);
                if other.form != me.form {
                    let pair = |a: LifeForm, b: LifeForm| is_forest(a) && !is_forest(b);
                    for (a, b) in [(me.form, other.form), (other.form, me.form)] {
                        if pair(a, b) {
                            kinds.insert(match b {
                                LifeForm::Tundra | LifeForm::Bare => "treeline",
                                _ => "forest-grass",
                            });
                        }
                    }
                    if !is_forest(me.form) && !is_forest(other.form) {
                        kinds.insert("open-open");
                    }
                }
            }
        }
        if forms.len() < 2 {
            continue;
        }
        let relief = {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for n in w.lattice.neighbours(node) {
                if (n as usize) < w.artifact.rows.len() {
                    let h = w.node_height(n);
                    lo = lo.min(h);
                    hi = hi.max(h);
                }
            }
            hi - lo
        };
        rows.push((
            kinds.iter().copied().collect::<Vec<_>>().join("+"),
            node,
            held3,
            relief,
            format!(
                "{face} {tx},{ty} z {:.0} m, form {:?}, forms round it {:?}",
                w.node_height(node),
                me.form,
                forms.iter().map(|&k| FORM_NAMES[k]).collect::<Vec<_>>()
            ),
        ));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0).then(b.2.cmp(&a.2)).then(b.3.total_cmp(&a.3)));
    let mut shown: BTreeMap<String, usize> = BTreeMap::new();
    for (kind, node, held3, relief, line) in &rows {
        let n = shown.entry(kind.clone()).or_insert(0);
        if *n < max {
            println!(
                "  {kind:<24} node {node:>9}: 3x3 held {held3}, relief over the ring {relief:6.0} m — {line}"
            );
        }
        *n += 1;
    }
    for (k, n) in &shown {
        println!("  {k}: {n} nodes");
    }
    byte_err.sort_by(f64::total_cmp);
    if !byte_err.is_empty() {
        let q = |p: f64| byte_err[((byte_err.len() - 1) as f64 * p) as usize];
        println!(
            "  THE CLOSED FORM AT THE NODE'S HEIGHT LESS THE ROW'S BYTE (K) over {} held nodes: p1 {:.2}, p50 {:.2}, p99 {:.2}",
            byte_err.len(),
            q(0.01),
            q(0.5),
            q(0.99)
        );
    }
}

// ---- MODE: stands ------------------------------------------------------------------------------------------------------------

/// One 16 m cell's inputs.
#[derive(Clone, Copy, Default)]
struct CellIn {
    /// Land with ground (a hillslope window whole or all river).
    land: bool,
    water: bool,
    z: f64,
    t: f64,
    /// The hillslope's share of the cell (one less the river's), its bare share, its capacity (mm), the river's capacity.
    hill: f64,
    rock: f64,
    w_hill: f64,
    w_river: f64,
}

/// One 16 m cell's outcomes.
#[derive(Clone, Copy, Default)]
struct CellOut {
    today: [f32; LIFE_FORMS],
    today_floor: [f32; 5],
    today_alpha: f32,
    a: [f32; LIFE_FORMS],
    a_floor: [f32; 5],
    b: [f32; LIFE_FORMS],
    b_floor: [f32; 5],
    alpha: f32,
    /// (b)'s evaluations.
    evals: u32,
}

fn to32<const N: usize>(v: [Gf; N]) -> [f32; N] {
    v.map(|g| g.to_f64() as f32)
}

fn dominant(s: &[f32]) -> usize {
    (0..s.len())
        .max_by(|&a, &b| s[a].total_cmp(&s[b]))
        .unwrap_or(0)
}

fn forest_share(s: &[f32; LIFE_FORMS]) -> f64 {
    f64::from(s[LifeForm::Broadleaf as usize] + s[LifeForm::Conifer as usize])
}

/// The dominant form of a soil-mantled land cell (`None` elsewhere).
fn dom_of<'a>(
    cells: &'a [CellIn],
    s: &'a dyn Fn(usize) -> [f32; LIFE_FORMS],
) -> impl Fn(usize) -> Option<usize> + 'a {
    move |k: usize| (cells[k].land && cells[k].rock < 0.5).then(|| dominant(&s(k)))
}

type Paint<'a> = Box<dyn Fn(usize) -> Option<[f64; 3]> + 'a>;

/// A cell's colour by its shares (`colour` of each), the bare rock over it by its share; water blue; no ground none.
fn paint_with<'a, const N: usize>(
    cells: &'a [CellIn],
    shares: &'a dyn Fn(usize) -> [f32; N],
    colour: fn(usize) -> [f64; 3],
) -> Paint<'a> {
    Box::new(move |k: usize| {
        let c = cells[k];
        if c.water {
            return Some(WATER_RGB);
        }
        if !c.land {
            return None;
        }
        let f = mix(&shares(k), &colour);
        Some([0, 1, 2].map(|j| c.rock * ROCK_RGB[j] + (1.0 - c.rock) * f[j]))
    })
}

fn paint_forms<'a>(
    cells: &'a [CellIn],
    shares: &'a dyn Fn(usize) -> [f32; LIFE_FORMS],
) -> Paint<'a> {
    paint_with(cells, shares, form_rgb)
}

fn paint_floor<'a>(cells: &'a [CellIn], shares: &'a dyn Fn(usize) -> [f32; 5]) -> Paint<'a> {
    paint_with(cells, shares, floor_rgb)
}

/// A value on the ramp over the land; water blue.
fn land_ramp<'a>(cells: &'a [CellIn], v: &'a dyn Fn(usize) -> f64) -> Paint<'a> {
    Box::new(move |k: usize| {
        let c = cells[k];
        if c.water {
            return Some(WATER_RGB);
        }
        c.land.then(|| ramp(v(k)))
    })
}

/// One point's outcome through the blended node tables: α, the green share and the demand from the four nodes round the
/// cell (`wts`), the rain the blended rows' times `e^lnq`.
#[allow(
    clippy::too_many_arguments,
    reason = "the point's air, rain factor and bucket, and what it reads"
)]
fn eval_at(
    tables: &[NodeTable],
    wts: &[(usize, Gf); 4],
    place: &Place,
    rain: Gf,
    year_days: Gf,
    t_k: Gf,
    lnq: Gf,
    w_mm: Gf,
) -> Option<Point> {
    let (mut alpha, mut green, mut pet) = (Gf::ZERO, Gf::ZERO, Gf::ZERO);
    for &(n, wt) in wts {
        alpha += wt * tables[n].alpha(t_k, lnq, w_mm);
        green += wt * tables[n].green(t_k, lnq);
        pet += wt * tables[n].pet(t_k);
    }
    eco::point(place, t_k, rain * lnq.exp(), pet, alpha, green, year_days)
}

struct StandArgs {
    radius: i32,
    quad: (usize, u32),
    cores: usize,
}

#[allow(
    clippy::too_many_lines,
    reason = "one stand in its order: the tiles, the tables, the cells, the maps"
)]
fn stand(
    w: &World,
    out: &Path,
    tag: &str,
    stand_node: u32,
    args: &StandArgs,
    summary: &mut Vec<String>,
) {
    let t_start = Instant::now();
    let (face, ni, nj) = w.lattice.split(stand_node);
    let r = args.radius;
    let edge = w.lattice.edge as i32;
    let on = |i: i32, j: i32, n: i32| (0..n).contains(&i) && (0..n).contains(&j);
    let nodes = (2 * r + 1) as usize;
    let l2_keys: Vec<TileKey> = (-r - 1..=r + 1)
        .flat_map(|dy| (-r - 1..=r + 1).map(move |dx| (ni + dx, nj + dy)))
        .filter(|&(i, j)| on(i, j, edge))
        .map(|(i, j)| TileKey { face, tx: i, ty: j })
        .collect();
    let l2 = load(w, FineLevel::L2, &l2_keys);
    let side2 = l2.side();
    let l1_edge = edge >> 3;
    let mut l1_set = BTreeSet::new();
    for &k in &l2_keys {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (ti, tj) = ((k.tx >> 3) + dx, (k.ty >> 3) + dy);
                if on(ti, tj, l1_edge) {
                    l1_set.insert(TileKey {
                        face,
                        tx: ti,
                        ty: tj,
                    });
                }
            }
        }
    }
    let l1 = load(
        w,
        FineLevel::L1,
        &l1_set.iter().copied().collect::<Vec<_>>(),
    );
    let side1 = l1.side();
    let w16 = nodes * side2;
    let (gx0, gy0) = (
        i64::from(ni - r) * side2 as i64,
        i64::from(nj - r) * side2 as i64,
    );
    let n16 = (edge as u32) * side2 as u32;
    let inv16 = vd_recipe::bend::inv_n_of(n16);
    let cell_dir = |gx: i64, gy: i64, inv: vd_recipe::Gi| {
        unit(vd_recipe::bend::direction(
            i32::from(face.index()),
            gx as i32,
            gy as i32,
            inv,
        ))
    };
    let gathered = eco::gathered_depth_m(w.age);
    let w_river = eco::capacity_mm(gathered);
    // ---- THE CELLS' INPUTS ----
    let mut cells = vec![CellIn::default(); w16 * w16];
    let mut planes: BTreeMap<(i32, i32), Vec<Option<vd_terrain::soil::Ground>>> = BTreeMap::new();
    for by in 0..nodes {
        for bx in 0..nodes {
            let (i, j) = (ni - r + bx as i32, nj - r + by as i32);
            if !on(i, j, edge) {
                continue;
            }
            if let Some(p) = tile_ground(&l2, TileKey { face, tx: i, ty: j }) {
                planes.insert((i, j), p);
            }
        }
    }
    let rows_out: Vec<Vec<CellIn>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..args.cores)
            .map(|t| {
                let (planes, l2, w) = (&planes, &l2, w);
                scope.spawn(move || {
                    (t..w16)
                        .step_by(args.cores)
                        .map(|y| {
                            (0..w16)
                                .map(|x| {
                                    let (gx, gy) = (gx0 + x as i64, gy0 + y as i64);
                                    let mut c = CellIn::default();
                                    let Some(q) = l2.sample0(face, gx, gy) else {
                                        return c;
                                    };
                                    c.z = f64::from(q) / 4.0;
                                    let wet = l2.wet0(face, gx, gy).unwrap_or(0);
                                    let (i, j) =
                                        ((gx / side2 as i64) as i32, (gy / side2 as i64) as i32);
                                    let k = (gy as usize % side2) * side2 + gx as usize % side2;
                                    let g = planes.get(&(i, j)).and_then(|p| p[k]);
                                    if wet >= WET_FULL {
                                        c.water = true;
                                        return c;
                                    }
                                    let Some(g) = g else { return c };
                                    let d = cell_dir(gx, gy, inv16);
                                    c.t = w
                                        .air
                                        .annual_k(w.air.sea_air_k(d), Gf::from_f64(c.z))
                                        .to_f64();
                                    c.land = true;
                                    c.hill =
                                        f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                                    c.rock = g.rock_share().to_f64();
                                    c.w_river = w_river.to_f64();
                                    c.w_hill = g.soil.map_or(c.w_river, |s| {
                                        eco::capacity_mm(eco::cell_depth_m(&s, w.age)).to_f64()
                                    });
                                    c
                                })
                                .collect()
                        })
                        .collect::<Vec<Vec<CellIn>>>()
                })
            })
            .collect();
        let parts: Vec<Vec<Vec<CellIn>>> = handles
            .into_iter()
            .map(|h| h.join().expect("a thread"))
            .collect();
        let mut rows = vec![Vec::new(); w16];
        for (t, part) in parts.into_iter().enumerate() {
            for (k, row) in part.into_iter().enumerate() {
                rows[t + k * args.cores] = row;
            }
        }
        rows
    });
    for (y, row) in rows_out.into_iter().enumerate() {
        cells[y * w16..(y + 1) * w16].copy_from_slice(&row);
    }
    let land: Vec<usize> = (0..w16 * w16).filter(|&k| cells[k].land).collect();
    if land.is_empty() {
        println!("stand {stand_node}: no 16 m land held");
        return;
    }
    // ---- THE NODES' TABLES (the block and its ring, for the blend) ----
    let t_lo = land
        .iter()
        .map(|&k| cells[k].t)
        .fold(f64::INFINITY, f64::min);
    let t_hi = land
        .iter()
        .map(|&k| cells[k].t)
        .fold(f64::NEG_INFINITY, f64::max);
    let ring: Vec<(i32, i32)> = (-r - 1..=r + 1)
        .flat_map(|dy| (-r - 1..=r + 1).map(move |dx| (ni + dx, nj + dy)))
        .map(|(i, j)| (i.clamp(0, edge - 1), j.clamp(0, edge - 1)))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let places: Vec<(u32, Place, f64)> = ring
        .iter()
        .map(|&(i, j)| {
            let node = w.lattice.index(face, i, j);
            let d = w.node_dir(node);
            (
                node,
                Place::at(&w.cover, &w.wet, &w.air, d).expect("a place"),
                d[2].to_f64(),
            )
        })
        .collect();
    let sigma_max = places
        .iter()
        .map(|p| eco::annual_sigma_k(p.1.a1_k).to_f64())
        .fold(0.0, f64::max);
    let s_max = places
        .iter()
        .map(|p| {
            let rain = rain_mm_yr(w.artifact.rows[p.0 as usize]);
            eco::lognormal_sigma_of_mad(eco::conrad_relative_variability(rain)).to_f64()
        })
        .fold(0.0, f64::max);
    let reach = 4.0 * sigma_max + 0.5;
    let lnq_half = 4.0 * s_max + s_max * s_max / 2.0;
    let t_tables = Instant::now();
    let tables: Vec<NodeTable> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..args.cores)
            .map(|t| {
                let places = &places;
                scope.spawn(move || {
                    (t..places.len())
                        .step_by(args.cores)
                        .map(|k| {
                            let (node, place, _) = &places[k];
                            let row = w.artifact.rows[*node as usize];
                            let rain = rain_mm_yr(row);
                            (
                                k,
                                NodeTable::build(
                                    &w.cover,
                                    &w.air,
                                    &w.law,
                                    place,
                                    rain,
                                    vd_terrain::substance::pet_ratio(row)
                                        .map_or(Gf::ZERO, |x| x * rain),
                                    Gf::from_f64(t_lo - reach),
                                    Gf::from_f64(t_hi + reach),
                                    Gf::from_f64(lnq_half),
                                    w_river * Gf::from_f64(1.01),
                                ),
                            )
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut all: Vec<(usize, NodeTable)> = handles
            .into_iter()
            .flat_map(|h| h.join().expect("a thread"))
            .collect();
        all.sort_by_key(|a| a.0);
        all.into_iter().map(|a| a.1).collect()
    });
    let table_s = t_tables.elapsed().as_secs_f64();
    let table_of: BTreeMap<(i32, i32), usize> =
        ring.iter().enumerate().map(|(k, &ij)| (ij, k)).collect();
    // The blend of a cell: the four nodes round its centre, bilinear.
    let blend = |gx: i64, gy: i64| -> [(usize, Gf); 4] {
        let s = side2 as f64;
        let u = (gx as f64 + 0.5) / s - 0.5;
        let v = (gy as f64 + 0.5) / s - 0.5;
        let (i0, j0) = (u.floor() as i32, v.floor() as i32);
        let (fx, fy) = (u - f64::from(i0), v - f64::from(j0));
        let pick = |i: i32, j: i32| table_of[&(i.clamp(0, edge - 1), j.clamp(0, edge - 1))];
        [
            (pick(i0, j0), Gf::from_f64((1.0 - fx) * (1.0 - fy))),
            (pick(i0 + 1, j0), Gf::from_f64(fx * (1.0 - fy))),
            (pick(i0, j0 + 1), Gf::from_f64((1.0 - fx) * fy)),
            (pick(i0 + 1, j0 + 1), Gf::from_f64(fx * fy)),
        ]
    };
    // ---- THE CELLS' OUTCOMES ----
    let quad = Quadrature::new(args.quad.0, args.quad.1);
    let year_days = w.year_days;
    let t_cells = Instant::now();
    let outs: Vec<(usize, CellOut)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..args.cores)
            .map(|t| {
                let (cells, tables, quad, blend, land) = (&cells, &tables, &quad, &blend, &land);
                scope.spawn(move || {
                    let mut res = Vec::new();
                    for &k in land.iter().skip(t).step_by(args.cores) {
                        let (x, y) = (k % w16, k / w16);
                        let (gx, gy) = (gx0 + x as i64, gy0 + y as i64);
                        let c = cells[k];
                        let wts = blend(gx, gy);
                        let place = Place::at(&w.cover, &w.wet, &w.air, cell_dir(gx, gy, inv16))
                            .expect("a place");
                        let rain: Gf = wts
                            .iter()
                            .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].rain_mm_yr);
                        let sigma_t = wts
                            .iter()
                            .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].sigma_t_k);
                        let s_p = wts
                            .iter()
                            .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].sigma_ln_rain);
                        let eval = |t_k: Gf, lnq: Gf, w_mm: Gf| {
                            eval_at(tables, &wts, &place, rain, year_days, t_k, lnq, w_mm)
                        };
                        let mut o = CellOut::default();
                        let t0 = Gf::from_f64(c.t);
                        let centre = eval(t0, Gf::ZERO, Gf::from_f64(c.w_hill));
                        o.alpha = centre.map_or(0.0, |p| p.alpha.to_f64() as f32);
                        // (a): the hillslope's share by 4 × 4 sub-samples of the cells' interpolated air and capacity; the
                        // river's at the centre.
                        let neighbour = |dx: i64, dy: i64| -> CellIn {
                            let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                            if xx < 0 || yy < 0 || xx >= w16 as i64 || yy >= w16 as i64 {
                                return c;
                            }
                            let n = cells[yy as usize * w16 + xx as usize];
                            if n.land { n } else { c }
                        };
                        let mut sa = Shares::NONE;
                        let unit_w = Gf::from_f64(c.hill / (SUB_A * SUB_A) as f64);
                        for sy in 0..SUB_A {
                            for sx in 0..SUB_A {
                                let ox = (sx as f64 + 0.5) / SUB_A as f64 - 0.5;
                                let oy = (sy as f64 + 0.5) / SUB_A as f64 - 0.5;
                                let (dx, dy) =
                                    (if ox < 0.0 { -1 } else { 1 }, if oy < 0.0 { -1 } else { 1 });
                                let (ax, ay) = (ox.abs(), oy.abs());
                                let (n1, n2, n3) =
                                    (neighbour(dx, 0), neighbour(0, dy), neighbour(dx, dy));
                                let bil = |f: &dyn Fn(&CellIn) -> f64| {
                                    f(&c) * (1.0 - ax) * (1.0 - ay)
                                        + f(&n1) * ax * (1.0 - ay)
                                        + f(&n2) * (1.0 - ax) * ay
                                        + f(&n3) * ax * ay
                                };
                                let tt = bil(&|q: &CellIn| q.t);
                                let ww = bil(&|q: &CellIn| q.w_hill);
                                if let Some(p) = eval(Gf::from_f64(tt), Gf::ZERO, Gf::from_f64(ww))
                                {
                                    sa.add(unit_w, &p);
                                }
                            }
                        }
                        if c.hill < 1.0
                            && let Some(p) = eval(t0, Gf::ZERO, Gf::from_f64(c.w_river))
                        {
                            sa.add(Gf::from_f64(1.0 - c.hill), &p);
                        }
                        o.a = to32(sa.form);
                        o.a_floor = to32(sa.floor);
                        // (b): the years' expectation at the centre.
                        let mut sb = Shares::NONE;
                        for (part, w_mm) in [(c.hill, c.w_hill), (1.0 - c.hill, c.w_river)] {
                            if part <= 0.0 {
                                continue;
                            }
                            let f = |zt: Gf, zp: Gf| {
                                eval(
                                    t0 + sigma_t * zt,
                                    -(s_p * s_p) * Gf::HALF + s_p * zp,
                                    Gf::from_f64(w_mm),
                                )
                            };
                            let (s, n) = eco::expected(&f, quad);
                            sb.add_shares(Gf::from_f64(part), &s);
                            o.evals += n as u32;
                        }
                        o.b = to32(sb.form);
                        o.b_floor = to32(sb.floor);
                        res.push((k, o));
                    }
                    res
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a thread"))
            .collect()
    });
    let cell_s = t_cells.elapsed().as_secs_f64();
    let mut co = vec![CellOut::default(); w16 * w16];
    for (k, o) in outs {
        co[k] = o;
    }
    // Today's node outcome under every cell.
    let mut today_of: BTreeMap<u32, Option<Today>> = BTreeMap::new();
    for &k in &land {
        let (x, y) = (k % w16, k / w16);
        let (i, j) = (
            ((gx0 + x as i64) / side2 as i64) as i32,
            ((gy0 + y as i64) / side2 as i64) as i32,
        );
        let node = w.lattice.index(face, i, j);
        let t = *today_of.entry(node).or_insert_with(|| today(w, node));
        if let Some(t) = t {
            co[k].today[t.form as usize] = 1.0;
            co[k].today_floor = t.floor.map(|v| v as f32);
            co[k].today_alpha = t.alpha as f32;
        }
    }
    // ---- THE NUMBERS ----
    let soil_w = |k: usize| (1.0 - cells[k].rock).max(0.0);
    let soil_area: f64 = land.iter().map(|&k| soil_w(k)).sum();
    let changed_a: f64 = land
        .iter()
        .filter(|&&k| dominant(&co[k].a) != dominant(&co[k].today))
        .map(|&k| soil_w(k))
        .sum();
    let changed_b: f64 = land
        .iter()
        .filter(|&&k| dominant(&co[k].b) != dominant(&co[k].today))
        .map(|&k| soil_w(k))
        .sum();
    let diff_ab: f64 = land
        .iter()
        .map(|&k| {
            soil_w(k)
                * (0..LIFE_FORMS)
                    .map(|f| f64::from((co[k].a[f] - co[k].b[f]).abs()))
                    .sum::<f64>()
                / 2.0
        })
        .sum();
    let mixed = |s: &dyn Fn(usize) -> [f32; LIFE_FORMS]| -> f64 {
        land.iter()
            .filter(|&&k| s(k).iter().all(|&v| v < 0.9))
            .map(|&k| soil_w(k))
            .sum::<f64>()
            / soil_area.max(1.0)
    };
    let evals: f64 = land.iter().map(|&k| f64::from(co[k].evals)).sum::<f64>() / land.len() as f64;
    let zs: Vec<f64> = land.iter().map(|&k| cells[k].z).collect();
    let (zlo, zhi) = (
        zs.iter().copied().fold(f64::INFINITY, f64::min),
        zs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let mut forms_here: BTreeMap<&str, (f64, f64, f64)> = BTreeMap::new();
    for &k in &land {
        for f in 0..LIFE_FORMS {
            let e = forms_here.entry(FORM_NAMES[f]).or_insert((0.0, 0.0, 0.0));
            e.0 += soil_w(k) * f64::from(co[k].today[f]);
            e.1 += soil_w(k) * f64::from(co[k].a[f]);
            e.2 += soil_w(k) * f64::from(co[k].b[f]);
        }
    }
    // The ecotones' widths: where the forest's share (b) lies in (0.1, 0.9), the band's horizontal width `0.8/|∇s|` and its
    // height `0.8·|∇z·∇s|/|∇s|²` along the share's gradient, by the kind on the open side.
    let mut widths: BTreeMap<&str, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let fs = |k: usize| forest_share(&co[k].b);
    for &k in &land {
        let s = fs(k);
        if !(0.1..=0.9).contains(&s) {
            continue;
        }
        let (x, y) = (k % w16, k / w16);
        if x == 0 || y == 0 || x + 1 >= w16 || y + 1 >= w16 {
            continue;
        }
        let ks = [k - 1, k + 1, k - w16, k + w16];
        if ks.iter().any(|&q| !cells[q].land) {
            continue;
        }
        let gsx = (fs(k + 1) - fs(k - 1)) / 32.0;
        let gsy = (fs(k + w16) - fs(k - w16)) / 32.0;
        let gzx = (cells[k + 1].z - cells[k - 1].z) / 32.0;
        let gzy = (cells[k + w16].z - cells[k - w16].z) / 32.0;
        let g2 = gsx * gsx + gsy * gsy;
        if g2 <= 0.0 {
            continue;
        }
        let horizontal = 0.8 / g2.sqrt();
        let height = 0.8 * (gzx * gsx + gzy * gsy).abs() / g2;
        let open = (0..LIFE_FORMS)
            .filter(|&f| !is_forest(LifeForm::ALL[f]))
            .max_by(|&a, &b| co[k].b[a].total_cmp(&co[k].b[b]))
            .unwrap_or(0);
        let kind = match LifeForm::ALL[open] {
            LifeForm::Tundra | LifeForm::Bare => "treeline",
            _ => "forest-open",
        };
        let e = widths.entry(kind).or_default();
        e.0.push(horizontal);
        e.1.push(height);
    }
    let med = |v: &mut Vec<f64>| -> (f64, f64, f64) {
        if v.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        v.sort_by(f64::total_cmp);
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        (q(0.25), q(0.5), q(0.75))
    };
    // B233: the boundaries of the dominant form, today's against (a)'s and (b)'s: their edges on a node edge, and the longest
    // straight run along a row or a column (a straight line).
    let straight = |dom: &dyn Fn(usize) -> Option<usize>| -> (usize, f64, usize) {
        let (mut edges, mut on_node, mut longest) = (0usize, 0usize, 0usize);
        for horizontal in [true, false] {
            for line in 1..w16 {
                let mut run = 0usize;
                for along in 0..w16 {
                    let (a, b) = if horizontal {
                        (along + (line - 1) * w16, along + line * w16)
                    } else {
                        ((line - 1) + along * w16, line + along * w16)
                    };
                    let differs = matches!((dom(a), dom(b)), (Some(p), Some(q)) if p != q);
                    if differs {
                        edges += 1;
                        if line % side2 == 0 {
                            on_node += 1;
                        }
                        run += 1;
                        longest = longest.max(run);
                    } else {
                        run = 0;
                    }
                }
            }
        }
        (
            edges,
            if edges > 0 {
                on_node as f64 / edges as f64
            } else {
                f64::NAN
            },
            longest,
        )
    };
    let st_today = straight(&dom_of(&cells, &|k| co[k].today));
    let st_a = straight(&dom_of(&cells, &|k| co[k].a));
    let st_b = straight(&dom_of(&cells, &|k| co[k].b));
    let mut lines = vec![format!(
        "stand {stand_node} ({face:?} {ni},{nj}): {} land cells of {} (heights {:.0}–{:.0} m over the sea), the soil-mantled area \
         {:.1} %; the air at the cells {:.1}–{:.1} K; the nodes' σ_T up to {sigma_max:.2} K, the rain's log-σ up to {s_max:.3}",
        land.len(),
        w16 * w16,
        zlo,
        zhi,
        100.0 * soil_area / land.len() as f64,
        t_lo,
        t_hi
    )];
    lines.push(format!(
        "  LAND CHANGING ITS DOMINANT FORM against today's node: (a) sharp {:.1} %, (b) spread {:.1} %; (a) against (b) half the \
         forms' |Δshare| {:.1} %; cells with no form past 0.9: today 0 %, (a) {:.1} %, (b) {:.1} %",
        100.0 * changed_a / soil_area.max(1.0),
        100.0 * changed_b / soil_area.max(1.0),
        100.0 * diff_ab / soil_area.max(1.0),
        100.0 * mixed(&|k| co[k].a),
        100.0 * mixed(&|k| co[k].b)
    ));
    lines.push(format!(
        "  the forms' shares of the soil-mantled ground (today | a | b): {}",
        forms_here
            .iter()
            .filter(|(_, v)| v.0 + v.1 + v.2 > 0.0)
            .map(|(k, v)| format!(
                "{k} {:.1}|{:.1}|{:.1}",
                100.0 * v.0 / soil_area,
                100.0 * v.1 / soil_area,
                100.0 * v.2 / soil_area
            ))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    for (kind, (h, z)) in &mut widths {
        let (h25, h50, h75) = med(h);
        let (z25, z50, z75) = med(z);
        lines.push(format!(
            "  (b) THE ECOTONE'S WIDTH (forest share 0.1→0.9), {kind}: {} cells; horizontal p25/p50/p75 {h25:.0}/{h50:.0}/{h75:.0} m, \
             in height {z25:.0}/{z50:.0}/{z75:.0} m",
            h.len()
        ));
    }
    // The REGIONAL width: each block node's mean forest share over its soil-mantled cells, its gradient across the nodes at
    // the centre, `0.8/|∇s̄|` — the mosaic's own edge read at the node's scale.
    {
        let node_mean = |pick: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let mut m = vec![(0.0f64, 0.0f64); nodes * nodes];
            for &k in &land {
                let (x, y) = (k % w16, k / w16);
                let b = (y / side2) * nodes + x / side2;
                m[b].0 += soil_w(k) * pick(k);
                m[b].1 += soil_w(k);
            }
            m.iter()
                .map(|(a, b)| if *b > 0.0 { a / b } else { f64::NAN })
                .collect()
        };
        let node_m = w.lattice.node_m();
        let grad = |s: &[f64]| -> f64 {
            let c = nodes / 2;
            let at = |i: usize, j: usize| s[j * nodes + i];
            let gx = (at(c + 1, c) - at(c - 1, c)) / (2.0 * node_m);
            let gy = (at(c, c + 1) - at(c, c - 1)) / (2.0 * node_m);
            0.8 / (gx * gx + gy * gy).sqrt()
        };
        let (sa_n, sb_n, st_n) = (
            node_mean(&|k| forest_share(&co[k].a)),
            node_mean(&|k| forest_share(&co[k].b)),
            node_mean(&|k| forest_share(&co[k].today)),
        );
        let show = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        lines.push(format!(
            "  THE REGIONAL FOREST SHARE per block node (rows north to south): today [{}], (a) [{}], (b) [{}]; its 0.1→0.9 width \
             at the node's scale (0.8/|∇s̄| across the centre): today {:.0} m, (a) {:.0} m, (b) {:.0} m",
            show(&st_n),
            show(&sa_n),
            show(&sb_n),
            grad(&st_n),
            grad(&sa_n),
            grad(&sb_n)
        ));
    }
    lines.push(format!(
        "  B233: the dominant form's boundary edges / their share on a node edge / the longest straight run (cells): today {} / \
         {:.1} % / {}; (a) {} / {:.2} % / {}; (b) {} / {:.2} % / {}",
        st_today.0,
        100.0 * st_today.1,
        st_today.2,
        st_a.0,
        100.0 * st_a.1,
        st_a.2,
        st_b.0,
        100.0 * st_b.1,
        st_b.2
    ));
    lines.push(format!(
        "  COST on {} threads: the {} tables {table_s:.1} s ({} entries each on average); the cells {cell_s:.1} s ({:.1} µs a cell \
         on one thread; (b) {evals:.1} evaluations a cell); in all {:.1} s",
        args.cores,
        tables.len(),
        tables.iter().map(NodeTable::entries).sum::<usize>() / tables.len().max(1),
        cell_s * args.cores as f64 / land.len() as f64 * 1e6,
        t_start.elapsed().as_secs_f64()
    ));
    // ---- THE CLIENT'S PATH (a reading): (b)'s expected shares tabulated ONCE PER NODE over the air (0.5 K) and the bucket's
    // capacity (nought, then a third of an octave from 1 mm), each cell's shares the four nodes' tables blended and read
    // bilinearly — against the per-cell expectation above ----
    {
        let caps: Vec<f64> = std::iter::once(0.0)
            .chain((0..=30).map(|i| 2f64.powf(f64::from(i) / 3.0)))
            .collect();
        let t0 = t_lo - reach;
        let nt = ((t_hi - t_lo + 2.0 * reach) / 0.5).ceil() as usize + 1;
        let t_grid = Instant::now();
        let grids: Vec<Vec<Shares>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..args.cores)
                .map(|th| {
                    let (places, tables, caps, quad) = (&places, &tables, &caps, &quad);
                    scope.spawn(move || {
                        (th..tables.len())
                            .step_by(args.cores)
                            .map(|n| {
                                let wts =
                                    [(n, Gf::ONE), (n, Gf::ZERO), (n, Gf::ZERO), (n, Gf::ZERO)];
                                let place = &places[n].1;
                                let tb = &tables[n];
                                let mut g = Vec::with_capacity(nt * caps.len());
                                for it in 0..nt {
                                    let t = Gf::from_f64(t0 + 0.5 * it as f64);
                                    for &cap in caps {
                                        let f = |zt: Gf, zp: Gf| {
                                            eval_at(
                                                tables,
                                                &wts,
                                                place,
                                                tb.rain_mm_yr,
                                                year_days,
                                                t + tb.sigma_t_k * zt,
                                                -(tb.sigma_ln_rain * tb.sigma_ln_rain) * Gf::HALF
                                                    + tb.sigma_ln_rain * zp,
                                                Gf::from_f64(cap),
                                            )
                                        };
                                        g.push(eco::expected(&f, quad).0);
                                    }
                                }
                                (n, g)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut all: Vec<(usize, Vec<Shares>)> = handles
                .into_iter()
                .flat_map(|h| h.join().expect("a thread"))
                .collect();
            all.sort_by_key(|a| a.0);
            all.into_iter().map(|a| a.1).collect()
        });
        let grid_s = t_grid.elapsed().as_secs_f64();
        let nc = caps.len();
        let read = |n: usize, t: f64, w_mm: f64| -> [f64; LIFE_FORMS] {
            let u = ((t - t0) / 0.5).clamp(0.0, (nt - 1) as f64);
            let it = (u.floor() as usize).min(nt - 2);
            let ft = u - it as f64;
            let (iw, fw) = if w_mm <= 0.0 {
                (0, 0.0)
            } else if w_mm < 1.0 {
                (0, w_mm)
            } else {
                let v = (w_mm.log2() * 3.0).clamp(0.0, 30.0);
                let i = (v.floor() as usize).min(29);
                (i + 1, v - i as f64)
            };
            let iw1 = (iw + 1).min(nc - 1);
            let mut out = [0.0; LIFE_FORMS];
            for (a, wa) in [(it, 1.0 - ft), (it + 1, ft)] {
                for (b, wb) in [(iw, 1.0 - fw), (iw1, fw)] {
                    let s = &grids[n][a * nc + b];
                    for f in 0..LIFE_FORMS {
                        out[f] += wa * wb * s.form[f].to_f64();
                    }
                }
            }
            out
        };
        let t_read = Instant::now();
        let (mut df, mut dh, mut n) = (Vec::new(), Vec::new(), 0usize);
        for &k in land.iter().filter(|&&k| cells[k].hill >= 0.999) {
            let (x, y) = (k % w16, k / w16);
            let wts = blend(gx0 + x as i64, gy0 + y as i64);
            let mut sh = [0.0; LIFE_FORMS];
            for &(nn, wt) in &wts {
                let r = read(nn, cells[k].t, cells[k].w_hill);
                for f in 0..LIFE_FORMS {
                    sh[f] += wt.to_f64() * r[f];
                }
            }
            let direct = co[k].b.map(f64::from);
            let forest = |v: &[f64; LIFE_FORMS]| {
                v[LifeForm::Broadleaf as usize] + v[LifeForm::Conifer as usize]
            };
            df.push((forest(&sh) - forest(&direct)).abs());
            dh.push(
                (0..LIFE_FORMS)
                    .map(|f| (sh[f] - direct[f]).abs())
                    .sum::<f64>()
                    / 2.0,
            );
            n += 1;
        }
        let read_us = t_read.elapsed().as_secs_f64() / n.max(1) as f64 * 1e6;
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let (mf, mh) = (mean(&df), mean(&dh));
        df.sort_by(f64::total_cmp);
        dh.sort_by(f64::total_cmp);
        let q = |v: &[f64], p: f64| {
            v.get(((v.len().max(1) - 1) as f64 * p) as usize)
                .copied()
                .unwrap_or(f64::NAN)
        };
        lines.push(format!(
            "  THE CLIENT'S PATH ((b) tabulated per node over air × capacity, {nt} × {nc} entries a node, {:.1} s for {} nodes on {} \
             threads; {read_us:.2} µs a cell to read) against the per-cell expectation over {n} hillslope cells: the forest's share \
             |Δ| mean {mf:.4} p99 {:.4}; the forms' half-|Δ| mean {mh:.4} p99 {:.4}",
            grid_s,
            tables.len(),
            args.cores,
            q(&df, 0.99),
            q(&dh, 0.99)
        ));
    }
    // ---- THE TABLE'S ERROR: α by the blended tables against the bucket at each cell's own place, rain and capacity ----
    {
        let mut errs: Vec<f64> = Vec::new();
        let mut flips = 0usize;
        let step = (land.len() / 400).max(1);
        for &k in land.iter().step_by(step) {
            let (x, y) = (k % w16, k / w16);
            let (gx, gy) = (gx0 + x as i64, gy0 + y as i64);
            let c = cells[k];
            let wts = blend(gx, gy);
            let place =
                Place::at(&w.cover, &w.wet, &w.air, cell_dir(gx, gy, inv16)).expect("a place");
            let rain: Gf = wts
                .iter()
                .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].rain_mm_yr);
            let pet_node: Gf = wts
                .iter()
                .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].pet_mm_yr);
            let direct = eco::place_alpha(
                &place,
                &w.law,
                Gf::from_f64(c.t),
                Gf::from_f64(c.z),
                rain,
                pet_node,
                Gf::from_f64(c.w_hill),
            )
            .to_f64();
            let pet_direct = w
                .law
                .seasons(&place, Gf::from_f64(c.t), Gf::from_f64(c.z), pet_node)
                .iter()
                .fold(Gf::ZERO, |a, v| a + *v);
            let tabled = f64::from(co[k].alpha);
            errs.push((tabled - direct).abs());
            let green = eco::green_at(&w.cover, &place, Gf::from_f64(c.t), rain, Gf::from_f64(c.z));
            let p_direct = eco::point(
                &place,
                Gf::from_f64(c.t),
                rain,
                pet_direct,
                Gf::from_f64(direct),
                green,
                year_days,
            );
            let p_table = eco::point(
                &place,
                Gf::from_f64(c.t),
                rain,
                pet_direct,
                Gf::from_f64(tabled),
                green,
                year_days,
            );
            if p_direct.map(|p| p.form) != p_table.map(|p| p.form) {
                flips += 1;
            }
        }
        errs.sort_by(f64::total_cmp);
        let q = |p: f64| errs[((errs.len() - 1) as f64 * p) as usize];
        lines.push(format!(
            "  THE TABLE'S ERROR (blended tables against the bucket at the cell's own place, {} sampled cells): |Δα| p50 {:.4}, p99 \
             {:.4}, max {:.4}; the form flips {flips}",
            errs.len(),
            q(0.5),
            q(0.99),
            q(1.0)
        ));
    }
    // ---- THE 16 m → 128 m FOLD ----
    {
        let w128 = w16 / SUB_128;
        let n128 = (edge as u32) * (side2 / SUB_128) as u32;
        let inv_l1 = vd_recipe::bend::inv_n_of(n128);
        let mut planes1: BTreeMap<(i32, i32), Vec<Option<vd_terrain::soil::Ground>>> =
            BTreeMap::new();
        let (hx0, hy0) = (gx0 / SUB_128 as i64, gy0 / SUB_128 as i64);
        let mut ea = Vec::new();
        let mut eb = Vec::new();
        let mut fa = Vec::new();
        let mut fb = Vec::new();
        let mut fa2 = Vec::new();
        let mut fb2 = Vec::new();
        for cy in 0..w128 {
            for cx in 0..w128 {
                let ks: Vec<usize> = (0..SUB_128 * SUB_128)
                    .map(|s| (cy * SUB_128 + s / SUB_128) * w16 + cx * SUB_128 + s % SUB_128)
                    .collect();
                if ks.iter().any(|&k| !cells[k].land) {
                    continue;
                }
                let (hx, hy) = (hx0 + cx as i64, hy0 + cy as i64);
                let key = TileKey {
                    face,
                    tx: (hx / side1 as i64) as i32,
                    ty: (hy / side1 as i64) as i32,
                };
                let plane = planes1
                    .entry((key.tx, key.ty))
                    .or_insert_with(|| tile_ground(&l1, key).unwrap_or_default());
                let idx = (hy as usize % side1) * side1 + hx as usize % side1;
                let (Some(g), Some(q)) =
                    (plane.get(idx).copied().flatten(), l1.sample0(face, hx, hy))
                else {
                    continue;
                };
                let z = f64::from(q) / 4.0;
                let d = cell_dir(hx, hy, inv_l1);
                let t = w.air.annual_k(w.air.sea_air_k(d), Gf::from_f64(z));
                let w_hill = g
                    .soil
                    .map_or(w_river, |s| eco::capacity_mm(eco::cell_depth_m(&s, w.age)));
                let hill = f64::from(RIVER_WHOLE - g.river) / f64::from(RIVER_WHOLE);
                // The blend at the 128 m cell's centre (its 16 m centre cell's).
                let (gx, gy) = (
                    hx * SUB_128 as i64 + SUB_128 as i64 / 2,
                    hy * SUB_128 as i64 + SUB_128 as i64 / 2,
                );
                let wts = blend(gx, gy);
                let place = Place::at(&w.cover, &w.wet, &w.air, d).expect("a place");
                let rain: Gf = wts
                    .iter()
                    .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].rain_mm_yr);
                let sigma_t = wts
                    .iter()
                    .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].sigma_t_k);
                let s_p = wts
                    .iter()
                    .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].sigma_ln_rain);
                let eval = |t_k: Gf, lnq: Gf, w_mm: Gf| {
                    eval_at(&tables, &wts, &place, rain, year_days, t_k, lnq, w_mm)
                };
                // The 128 m cell alone: (a) at its centre, (b) its expectation; the river's part at the alluvium. And the
                // same at the 16 m cells' mean capacity and river share (the soil's own closure taken out).
                let n64 = ks.len() as f64;
                let hill_bar = ks.iter().map(|&k| cells[k].hill).sum::<f64>() / n64;
                let w_bar = ks
                    .iter()
                    .map(|&k| cells[k].w_hill * cells[k].hill)
                    .sum::<f64>()
                    / ks.iter().map(|&k| cells[k].hill).sum::<f64>().max(1e-9);
                let both = |hill: f64, w_hill: Gf| -> (Shares, Shares) {
                    let mut sa = Shares::NONE;
                    let mut sb = Shares::NONE;
                    for (part, w_mm) in [(hill, w_hill), (1.0 - hill, w_river)] {
                        if part <= 0.0 {
                            continue;
                        }
                        if let Some(p) = eval(t, Gf::ZERO, w_mm) {
                            sa.add(Gf::from_f64(part), &p);
                        }
                        let f = |zt: Gf, zp: Gf| {
                            eval(t + sigma_t * zt, -(s_p * s_p) * Gf::HALF + s_p * zp, w_mm)
                        };
                        sb.add_shares(Gf::from_f64(part), &eco::expected(&f, &quad).0);
                    }
                    (sa, sb)
                };
                let (sa, sb) = both(hill, w_hill);
                let (sa2, sb2) = both(hill_bar, Gf::from_f64(w_bar));
                // The 16 m cells' mean.
                let mean = |pick: &dyn Fn(&CellOut) -> [f32; LIFE_FORMS]| -> [f64; LIFE_FORMS] {
                    let mut m = [0.0; LIFE_FORMS];
                    for &k in &ks {
                        for f in 0..LIFE_FORMS {
                            m[f] += f64::from(pick(&co[k])[f]) / ks.len() as f64;
                        }
                    }
                    m
                };
                let (ma, mb) = (mean(&|o| o.a), mean(&|o| o.b));
                let half_l1 = |m: &[f64; LIFE_FORMS], s: &Shares| {
                    (0..LIFE_FORMS)
                        .map(|f| (m[f] - s.form[f].to_f64()).abs())
                        .sum::<f64>()
                        / 2.0
                };
                ea.push(half_l1(&ma, &sa));
                eb.push(half_l1(&mb, &sb));
                let forest = |m: &[f64; LIFE_FORMS]| {
                    m[LifeForm::Broadleaf as usize] + m[LifeForm::Conifer as usize]
                };
                let forest_s = |s: &Shares| {
                    (s.form[LifeForm::Broadleaf as usize] + s.form[LifeForm::Conifer as usize])
                        .to_f64()
                };
                fa.push((forest(&ma) - forest_s(&sa)).abs());
                fb.push((forest(&mb) - forest_s(&sb)).abs());
                fa2.push((forest(&ma) - forest_s(&sa2)).abs());
                fb2.push((forest(&mb) - forest_s(&sb2)).abs());
            }
        }
        let q = |v: &mut Vec<f64>, p: f64| {
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * p) as usize]
        };
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let (ma, mb, mfa, mfb) = (mean(&ea), mean(&eb), mean(&fa), mean(&fb));
        let (mfa2, mfb2) = (mean(&fa2), mean(&fb2));
        lines.push(format!(
            "  THE FOLD (each 128 m cell's shares against the mean of its 64 16 m cells; {} 128 m cells): the forms' half-|Δ| (a) \
             mean {:.3} p95 {:.3}, (b) mean {:.3} p95 {:.3}; the forest's share |Δ| (a) mean {:.3} p95 {:.3}, (b) mean {:.3} p95 \
             {:.3}",
            ea.len(),
            ma,
            q(&mut ea, 0.95),
            mb,
            q(&mut eb, 0.95),
            mfa,
            q(&mut fa, 0.95),
            mfb,
            q(&mut fb, 0.95)
        ));
        lines.push(format!(
            "  THE FOLD WITH THE 16 m CELLS' MEAN CAPACITY AND RIVER SHARE (the 128 m height and place kept): the forest's share \
             |Δ| (a) mean {mfa2:.3} p95 {:.3}, (b) mean {mfb2:.3} p95 {:.3}",
            q(&mut fa2, 0.95),
            q(&mut fb2, 0.95)
        ));
    }
    for l in &lines {
        println!("{l}");
    }
    summary.extend(lines);
    // ---- THE PICTURES ----
    let z16: Vec<f64> = cells
        .iter()
        .map(|c| if c.land || c.water { c.z } else { f64::NAN })
        .collect();
    let mut form_legend: Vec<(&str, [f64; 3])> = (0..LIFE_FORMS)
        .map(|k| (FORM_NAMES[k], form_rgb(k)))
        .collect();
    form_legend.push(("BARE ROCK", ROCK_RGB));
    form_legend.push(("WATER", WATER_RGB));
    let src_pt = |k: usize| co[k].today;
    let pt = paint_forms(&cells, &src_pt);
    let src_pa = |k: usize| co[k].a;
    let pa = paint_forms(&cells, &src_pa);
    let src_pb = |k: usize| co[k].b;
    let pb = paint_forms(&cells, &src_pb);
    panels(
        &out.join(format!("{tag}_{stand_node}_forms.png")),
        &format!("STAND {stand_node}: THE PLANTS' LIFE FORM (BIOME1) OVER A HILLSHADE, 16 M CELLS"),
        w16,
        &z16,
        16.0,
        &[
            "TODAY: PER 8 KM NODE",
            "PER CELL: THE LAW'S SHARP EDGE (A)",
            "PER CELL: THE YEARS' SPREAD (B)",
        ],
        &[&pt, &pa, &pb],
        &form_legend,
    );
    let mut floor_legend: Vec<(&str, [f64; 3])> =
        (0..5).map(|k| (FLOOR_NAMES[k], floor_rgb(k))).collect();
    floor_legend.push(("BARE ROCK", ROCK_RGB));
    floor_legend.push(("WATER", WATER_RGB));
    let src_ft = |k: usize| co[k].today_floor;
    let ft = paint_floor(&cells, &src_ft);
    let src_fa = |k: usize| co[k].a_floor;
    let fa = paint_floor(&cells, &src_fa);
    let src_fb = |k: usize| co[k].b_floor;
    let fb = paint_floor(&cells, &src_fb);
    panels(
        &out.join(format!("{tag}_{stand_node}_floor.png")),
        &format!(
            "STAND {stand_node}: THE FOREST FLOOR'S SHARES (DRY SOIL SEEN FROM ABOVE, NO CANOPY)"
        ),
        w16,
        &z16,
        16.0,
        &[
            "TODAY: PER 8 KM NODE",
            "PER CELL: SHARP (A)",
            "PER CELL: SPREAD (B)",
        ],
        &[&ft, &fa, &fb],
        &floor_legend,
    );
    let src_at = |k: usize| f64::from(co[k].today_alpha);
    let at = land_ramp(&cells, &src_at);
    let src_ac = |k: usize| f64::from(co[k].alpha);
    let ac = land_ramp(&cells, &src_ac);
    let src_fsh = |k: usize| forest_share(&co[k].b);
    let fsh = land_ramp(&cells, &src_fsh);
    panels(
        &out.join(format!("{tag}_{stand_node}_alpha.png")),
        &format!("STAND {stand_node}: BIOME1'S ALPHA (0 DARK TO 1 PALE) AND THE FOREST'S SHARE"),
        w16,
        &z16,
        16.0,
        &[
            "ALPHA TODAY: MIN(1, P/PET) PER NODE",
            "ALPHA PER CELL: THE BUCKET AT ITS SOIL",
            "FOREST SHARE (B), 0 TO 1",
        ],
        &[&at, &ac, &fsh],
        &[
            ("0", ramp(0.0)),
            ("0.25", ramp(0.25)),
            ("0.5", ramp(0.5)),
            ("0.75", ramp(0.75)),
            ("1", ramp(1.0)),
        ],
    );
    section(out, tag, stand_node, w16, &cells, &co, true);
    section(out, tag, stand_node, w16, &cells, &co, false);
    oblique(out, tag, stand_node, w16, &cells, &co);
    // ---- THE DETAIL AT 4 m: a 2 km window where the ecotone is widest, each pixel the law at the cells' interpolated air
    // and capacity (the sharp edge as a shader draws it), today's node, and the spread's shares interpolated ----
    let win = 128usize;
    let mut best = (0usize, 0usize, 0usize);
    for wy in (0..w16.saturating_sub(win)).step_by(32) {
        for wx in (0..w16.saturating_sub(win)).step_by(32) {
            let mut n = 0usize;
            for y in (wy..wy + win).step_by(2) {
                for x in (wx..wx + win).step_by(2) {
                    let k = y * w16 + x;
                    let f = forest_share(&co[k].b);
                    if cells[k].land && f > 0.05 && f < 0.95 {
                        n += 1;
                    }
                }
            }
            if n > best.2 {
                best = (wx, wy, n);
            }
        }
    }
    let (wx, wy, _) = best;
    let px = 4usize;
    let side = win * px;
    let pix: Vec<Option<[f64; 3]>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..args.cores)
            .map(|t| {
                let (cells, tables, blend, z16) = (&cells, &tables, &blend, &z16);
                scope.spawn(move || {
                    let mut res = Vec::new();
                    for py in (t..side).step_by(args.cores) {
                        for pxi in 0..side {
                            // The pixel's place in cell units, centred on the cells' centres.
                            let u = wx as f64 + (pxi as f64 + 0.5) / px as f64 - 0.5;
                            let v = wy as f64 + (py as f64 + 0.5) / px as f64 - 0.5;
                            let (x0, y0) =
                                (u.floor().max(0.0) as usize, v.floor().max(0.0) as usize);
                            let (x1, y1) = ((x0 + 1).min(w16 - 1), (y0 + 1).min(w16 - 1));
                            let (fx, fy) = (
                                (u - x0 as f64).clamp(0.0, 1.0),
                                (v - y0 as f64).clamp(0.0, 1.0),
                            );
                            let ks = [y0 * w16 + x0, y0 * w16 + x1, y1 * w16 + x0, y1 * w16 + x1];
                            let ws = [
                                (1.0 - fx) * (1.0 - fy),
                                fx * (1.0 - fy),
                                (1.0 - fx) * fy,
                                fx * fy,
                            ];
                            let own = ((v + 0.5).floor() as usize).min(w16 - 1) * w16
                                + ((u + 0.5).floor() as usize).min(w16 - 1);
                            let c = cells[own];
                            if c.water {
                                res.push((py * side + pxi, Some(WATER_RGB)));
                                continue;
                            }
                            if !c.land {
                                res.push((py * side + pxi, None));
                                continue;
                            }
                            let pick = |q: &dyn Fn(&CellIn) -> f64| -> f64 {
                                let mut acc = 0.0;
                                let mut wsum = 0.0;
                                for (k, wgt) in ks.iter().zip(ws) {
                                    if cells[*k].land {
                                        acc += q(&cells[*k]) * wgt;
                                        wsum += wgt;
                                    }
                                }
                                acc / wsum.max(1e-12)
                            };
                            let (t, wmm, rock) =
                                (pick(&|q| q.t), pick(&|q| q.w_hill), pick(&|q| q.rock));
                            let (gx, gy) = (gx0 + (own % w16) as i64, gy0 + (own / w16) as i64);
                            let wts = blend(gx, gy);
                            let place =
                                Place::at(&w.cover, &w.wet, &w.air, cell_dir(gx, gy, inv16))
                                    .expect("a place");
                            let rain: Gf = wts
                                .iter()
                                .fold(Gf::ZERO, |a, &(n, wt)| a + wt * tables[n].rain_mm_yr);
                            let p = eval_at(
                                tables,
                                &wts,
                                &place,
                                rain,
                                year_days,
                                Gf::from_f64(t),
                                Gf::ZERO,
                                Gf::from_f64(wmm),
                            );
                            let f = p.map_or(NONE_RGB, |p| form_rgb(p.form as usize));
                            let lit = 0.35 + 0.65 * shade(z16, w16, 16.0, own);
                            res.push((
                                py * side + pxi,
                                Some(
                                    [0, 1, 2]
                                        .map(|j| (rock * ROCK_RGB[j] + (1.0 - rock) * f[j]) * lit),
                                ),
                            ));
                        }
                    }
                    res
                })
            })
            .collect();
        let mut v = vec![None; side * side];
        for (k, c) in handles
            .into_iter()
            .flat_map(|h| h.join().expect("a thread"))
        {
            v[k] = c;
        }
        v
    });
    let gap = 24;
    let mut c = Canvas::new(3 * side + 4 * gap, side + 160, [235, 235, 235]);
    c.text(
        gap,
        10,
        3,
        &format!(
            "STAND {stand_node}: A 2 KM WINDOW AT 4 M A PIXEL (CELLS {wx},{wy}), THE LIFE FORM"
        ),
        [10.0, 10.0, 10.0],
    );
    let titles = [
        "TODAY: PER 8 KM NODE",
        "SHARP (A): THE LAW PER PIXEL",
        "SPREAD (B): THE SHARES BLENDED",
    ];
    for (p, t) in titles.iter().enumerate() {
        c.text(gap + p * (side + gap), 42, 2, t, [10.0, 10.0, 10.0]);
    }
    for py in 0..side {
        for pxi in 0..side {
            let u = wx as f64 + (pxi as f64 + 0.5) / px as f64 - 0.5;
            let v = wy as f64 + (py as f64 + 0.5) / px as f64 - 0.5;
            let own = ((v + 0.5).floor() as usize).min(w16 - 1) * w16
                + ((u + 0.5).floor() as usize).min(w16 - 1);
            let cl = cells[own];
            let lit = 0.35 + 0.65 * shade(&z16, w16, 16.0, own);
            let today = if cl.water {
                WATER_RGB
            } else if cl.land {
                let f = mix(&co[own].today, &form_rgb);
                [0, 1, 2].map(|j| (cl.rock * ROCK_RGB[j] + (1.0 - cl.rock) * f[j]) * lit)
            } else {
                NONE_RGB
            };
            c.put(gap + pxi, 70 + py, today);
            c.put(
                2 * gap + side + pxi,
                70 + py,
                pix[py * side + pxi].unwrap_or(NONE_RGB),
            );
            // The spread: the four cells' shares blended bilinearly.
            let (x0, y0) = (u.floor().max(0.0) as usize, v.floor().max(0.0) as usize);
            let (x1, y1) = ((x0 + 1).min(w16 - 1), (y0 + 1).min(w16 - 1));
            let (fx, fy) = (
                (u - x0 as f64).clamp(0.0, 1.0),
                (v - y0 as f64).clamp(0.0, 1.0),
            );
            let mut sh = [0.0f32; LIFE_FORMS];
            let mut rock = 0.0;
            let mut wsum = 0.0;
            for (k, wgt) in [y0 * w16 + x0, y0 * w16 + x1, y1 * w16 + x0, y1 * w16 + x1]
                .into_iter()
                .zip([
                    (1.0 - fx) * (1.0 - fy),
                    fx * (1.0 - fy),
                    (1.0 - fx) * fy,
                    fx * fy,
                ])
            {
                if cells[k].land {
                    for f in 0..LIFE_FORMS {
                        sh[f] += co[k].b[f] * wgt as f32;
                    }
                    rock += cells[k].rock * wgt;
                    wsum += wgt;
                }
            }
            let spread = if cl.water {
                WATER_RGB
            } else if wsum > 0.0 {
                let f = mix(&sh, &form_rgb);
                let rock = rock / wsum;
                [0, 1, 2].map(|j| (rock * ROCK_RGB[j] + (1.0 - rock) * f[j]) * lit)
            } else {
                NONE_RGB
            };
            c.put(3 * gap + 2 * side + pxi, 70 + py, spread);
        }
    }
    c.scale_bar(gap + 20, 70 + side - 50, 1.0 / 4.0, 500.0);
    let mut x = gap;
    for (k, name) in FORM_NAMES.iter().enumerate() {
        c.rect(x, 70 + side + 30, 24, 24, form_rgb(k));
        c.text(x + 30, 70 + side + 36, 2, name, [10.0, 10.0, 10.0]);
        x += 30 + name.len() * 12 + 30;
    }
    c.save(&out.join(format!("{tag}_{stand_node}_detail.png")));
}

/// ★ THE CROSS-SECTION: along the block's row where the (b) forest share crosses one half most often (water excluded), the
/// height (vertical, its own scale) filled with the (a) form's colours, and three strips under it — today, (a), (b).
fn section(
    out: &Path,
    tag: &str,
    stand_node: u32,
    w16: usize,
    cells: &[CellIn],
    co: &[CellOut],
    treeline: bool,
) {
    // The row holding the most ecotone cells of the kind (the forest's share (b) between 0.1 and 0.9, the open side
    // tundra or the polar desert for the treeline, any other open form for the forest's edge).
    let of_kind = |k: usize| -> bool {
        let f = forest_share(&co[k].b);
        if !(cells[k].land && f > 0.1 && f < 0.9) {
            return false;
        }
        let open = (0..LIFE_FORMS)
            .filter(|&q| !is_forest(LifeForm::ALL[q]))
            .max_by(|&a, &b| co[k].b[a].total_cmp(&co[k].b[b]))
            .unwrap_or(0);
        matches!(LifeForm::ALL[open], LifeForm::Tundra | LifeForm::Bare) == treeline
    };
    let count = |y: usize| (0..w16).filter(|&x| of_kind(y * w16 + x)).count();
    let best = (0..w16).max_by_key(|&y| count(y)).unwrap_or(0);
    if count(best) == 0 {
        return;
    }
    let kind = if treeline { "TREELINE" } else { "FOREST EDGE" };
    let ks: Vec<usize> = (0..w16).map(|x| best * w16 + x).collect();
    let zs: Vec<f64> = ks
        .iter()
        .map(|&k| cells[k].z)
        .filter(|z| z.is_finite())
        .collect();
    let (zlo, zhi) = (
        zs.iter().copied().fold(f64::INFINITY, f64::min),
        zs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    let prof_h = 420usize;
    let strip = 46usize;
    let (left, top) = (90usize, 70usize);
    let mut c = Canvas::new(
        left + w16 + 30,
        top + prof_h + 3 * (strip + 34) + 90,
        [240, 240, 240],
    );
    c.text(
        left,
        12,
        3,
        &format!(
            "STAND {stand_node}: {kind} CROSS-SECTION ALONG ROW {best} (WEST TO EAST), HEIGHT {:.0} TO {:.0} M",
            zlo, zhi
        ),
        [10.0, 10.0, 10.0],
    );
    let span = (zhi - zlo).max(1.0);
    for (x, &k) in ks.iter().enumerate() {
        let cl = cells[k];
        if !(cl.land || cl.water) {
            continue;
        }
        let h = ((cl.z - zlo) / span * (prof_h as f64 - 20.0)) as usize + 10;
        let rgb = if cl.water {
            WATER_RGB
        } else {
            let f = mix(&co[k].a, &form_rgb);
            [0, 1, 2].map(|j| cl.rock * ROCK_RGB[j] + (1.0 - cl.rock) * f[j])
        };
        for y in 0..h {
            c.put(left + x, top + prof_h - y, rgb);
        }
        c.put(left + x, top + prof_h - h, [0.0, 0.0, 0.0]);
    }
    c.text(4, top, 2, &format!("{:.0} M", zhi), [10.0, 10.0, 10.0]);
    c.text(
        4,
        top + prof_h - 14,
        2,
        &format!("{:.0} M", zlo),
        [10.0, 10.0, 10.0],
    );
    for (s, (name, pick)) in [
        (
            "TODAY PER NODE",
            &(|k: usize| co[k].today) as &dyn Fn(usize) -> [f32; LIFE_FORMS],
        ),
        ("SHARP (A)", &|k: usize| co[k].a),
        ("SPREAD (B)", &|k: usize| co[k].b),
    ]
    .into_iter()
    .enumerate()
    {
        let y0 = top + prof_h + 30 + s * (strip + 34);
        c.text(left, y0 - 20, 2, name, [10.0, 10.0, 10.0]);
        for (x, &k) in ks.iter().enumerate() {
            let cl = cells[k];
            let rgb = if cl.water {
                WATER_RGB
            } else if cl.land {
                mix(&pick(k), &form_rgb)
            } else {
                NONE_RGB
            };
            c.rect(left + x, y0, 1, strip, rgb);
        }
    }
    let ybar = top + prof_h + 3 * (strip + 34) + 50;
    c.scale_bar(left + 10, ybar, 1.0 / 16.0, 4_000.0);
    let name = if treeline { "treeline" } else { "forest_edge" };
    c.save(&out.join(format!("{tag}_{stand_node}_section_{name}.png")));
}

/// ★ AN OBLIQUE VIEW (a bench's own voxel-space render, not the client's drawing): the block seen from its south edge, 35°
/// down, heights ×1.5, the (b) and today's forms over the hillshade side by side.
fn oblique(out: &Path, tag: &str, stand_node: u32, w16: usize, cells: &[CellIn], co: &[CellOut]) {
    let (vw, vh) = (1400usize, 820usize);
    let z: Vec<f64> = cells
        .iter()
        .map(|c| if c.land || c.water { c.z } else { f64::NAN })
        .collect();
    let zmax = z
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let zmin = z
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let mut c = Canvas::new(2 * vw + 60, vh + 80, [200, 215, 235]);
    c.text(
        20,
        12,
        3,
        &format!("STAND {stand_node}: OBLIQUE FROM THE SOUTH (HEIGHTS X1.5)"),
        [10.0, 10.0, 10.0],
    );
    for (p, (name, pick)) in [
        (
            "TODAY PER NODE",
            &(|k: usize| co[k].today) as &dyn Fn(usize) -> [f32; LIFE_FORMS],
        ),
        ("PER CELL, SPREAD (B)", &|k: usize| co[k].b),
    ]
    .into_iter()
    .enumerate()
    {
        let x0 = 20 + p * (vw + 20);
        c.text(x0, 50, 2, name, [10.0, 10.0, 10.0]);
        let exag = 1.5;
        let span = w16 as f64 * 16.0;
        // The camera south of the block, its near edge filling the view's width, the far edge near the top.
        let (d0, d1) = (0.3 * span, 1.3 * span);
        let focal = vw as f64 * d0 / span;
        let hy = 0.08 * vh as f64;
        let cam = (vh as f64 * 0.92 - hy) / (focal * (1.0 / d0 - 1.0 / d1));
        let cam = cam + (zmax - zmin) * exag * 0.5;
        let mut ybuf = vec![vh as f64; vw];
        let mut d = d0;
        while d < d1 + span * 0.05 {
            let yy = ((d - d0) / 16.0) as i64;
            if yy >= 0 && (yy as usize) < w16 {
                // South is the bottom row: the camera looks north (rows decreasing).
                let row = w16 - 1 - yy as usize;
                for (sx, yb) in ybuf.iter_mut().enumerate() {
                    let xm = (sx as f64 - vw as f64 / 2.0) / focal * d + span / 2.0;
                    let xx = (xm / 16.0).floor() as i64;
                    if xx < 0 || xx as usize >= w16 {
                        continue;
                    }
                    let k = row * w16 + xx as usize;
                    let cl = cells[k];
                    if !(cl.land || cl.water) {
                        continue;
                    }
                    let sy = (hy + (cam - (cl.z.max(zmin) - zmin) * exag) * focal / d)
                        .clamp(0.0, vh as f64);
                    if sy < *yb {
                        let lit = 0.35 + 0.65 * shade(&z, w16, 16.0, k);
                        let rgb = if cl.water {
                            WATER_RGB
                        } else {
                            let f = mix(&pick(k), &form_rgb);
                            [0, 1, 2]
                                .map(|j| (cl.rock * ROCK_RGB[j] + (1.0 - cl.rock) * f[j]) * lit)
                        };
                        let haze = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0) * 0.3;
                        let rgb = [0, 1, 2]
                            .map(|j| rgb[j] * (1.0 - haze) + [200.0, 215.0, 235.0][j] * haze);
                        for yy2 in sy as usize..*yb as usize {
                            c.put(x0 + sx, 70 + yy2, rgb);
                        }
                        *yb = sy;
                    }
                }
            }
            d += 8.0;
        }
    }
    c.save(&out.join(format!("{tag}_{stand_node}_oblique.png")));
}

// ---- MODE: planet ----------------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_lines, reason = "one reading in its order")]
fn planet(out: &Path, tag: &str, map_w: u32, cores: usize, stride: usize) {
    let w = world();
    let count = w.lattice.node_count();
    println!(
        "THE NODES' FORMS BEFORE AND AFTER BIOME1's OWN α (B241 (2)): {count} nodes, {cores} threads; the bucket at each node's \
         soil depth (`substance::node`), the row's rain and PET (the aridity byte), B221's seasons"
    );
    // The map's pixels' nodes (the map mode, STRIDE 0, reads these alone: a picture's worth of the planet).
    let h = map_w / 2;
    let mut idx = vec![0u32; (map_w * h) as usize];
    for y in 0..h {
        let lat = 90.0 - (f64::from(y) + 0.5) * 180.0 / f64::from(h);
        for x in 0..map_w {
            let lon = (f64::from(x) + 0.5) * 360.0 / f64::from(map_w);
            let d = vd_core::glam::DVec3::new(
                lat.to_radians().cos() * lon.to_radians().cos(),
                lat.to_radians().cos() * lon.to_radians().sin(),
                lat.to_radians().sin(),
            );
            idx[(y * map_w + x) as usize] = vd_bins::drainage_gates::node_under(&w.lattice, d);
        }
    }
    let todo: Vec<usize> = if stride == 0 {
        let set: BTreeSet<u32> = idx.iter().copied().collect();
        set.into_iter().map(|n| n as usize).collect()
    } else {
        (0..count).step_by(stride).collect()
    };
    println!("  {} nodes read", todo.len());
    let t0 = Instant::now();
    // Per land node: (before form, after form, area, alpha before, alpha after); u8::MAX for water.
    let fixed_changed = std::sync::atomic::AtomicU64::new(0);
    let soil_area = std::sync::atomic::AtomicU64::new(0);
    type NodeMove = (usize, u8, u8, f32, f32, u8, f32, f32, f32);
    let parts: Vec<Vec<NodeMove>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..cores)
            .map(|t| {
                let (w, fixed_changed, soil_area, todo) = (&w, &fixed_changed, &soil_area, &todo);
                scope.spawn(move || {
                    let ctx = w.ctx();
                    let mut res = Vec::new();
                    for &i in todo.iter().skip(t).step_by(cores) {
                        let node = i as u32;
                        let Some(Ground::Land(g)) = vd_terrain::substance::node(&ctx, node, None)
                        else {
                            continue;
                        };
                        let row = w.artifact.rows[i];
                        let dir = w.node_dir(node);
                        let (Some(alpha), Some(climate)) = (g.alpha, w.cover.climate(dir, row))
                        else {
                            res.push((i, 0, 0, 0.0, 0.0, 0, f32::NAN, f32::NAN, f32::NAN));
                            continue;
                        };
                        let before = kept_types(&climate, alpha).0;
                        // After: the bucket at the node's soil (B221's inputs: the row's rain, its PET by the byte).
                        let Some(place) = Place::at(&w.cover, &w.wet, &w.air, dir) else {
                            continue;
                        };
                        let p = rain_mm_yr(row);
                        let pet = vd_terrain::substance::pet_ratio(row).map_or(Gf::ZERO, |r| r * p);
                        let t = temperature_k(row);
                        let rain: Vec<Gf> = place.rain_share.iter().map(|r| *r * p).collect();
                        let demand: Vec<Gf> = place.pet_share.iter().map(|r| *r * pet).collect();
                        let frozen: Vec<bool> = place
                            .anomaly_k
                            .iter()
                            .map(|a| t + *a <= Gf::from_f64(273.15))
                            .collect();
                        // A node with no soil (bare rock, the weathered face, salt, ice) carries no cover: its form is
                        // moot under either α — marked apart (ROCK_NODE) and kept out of the land's census.
                        let Some(soil) = g.soil_m.filter(|d| *d > Gf::ZERO) else {
                            res.push((
                                i,
                                ROCK_NODE,
                                ROCK_NODE,
                                alpha.to_f64() as f32,
                                f32::NAN,
                                ROCK_NODE,
                                f32::NAN,
                                f32::NAN,
                                f32::NAN,
                            ));
                            continue;
                        };
                        let a2 = eco::bucket_alpha(&rain, &demand, &frozen, eco::capacity_mm(soil));
                        let after = kept_types(&climate, a2).0;
                        // ★ THE TREES' ROOT ZONE (B292 bench, the canopy study §4 A): a tree type stands where it passes
                        // BIOME1's limits at the α of the root zone its own return period sizes; the grasses keep the
                        // regolith's bucket (`after`).
                        // ★ THE CANOPY BY THE WATER (B293): the node's green share (Cai, its own air and rain, no run-on)
                        // times the share of the years its air lets a tree stand (nine strata of Huybers & Curry's σ).
                        let canopy = {
                            let height = w.air.height_of_k(place.sea_air_k, t);
                            let green = eco::green_at(&w.cover, &place, t, p, height).to_f64();
                            let sigma = eco::annual_sigma_k(place.a1_k).to_f64();
                            let year_days = w.year_days;
                            let pass = (0..9)
                                .filter(|j| {
                                    let z =
                                        eco::normal_quantile(Gf::from_f64((*j as f64 + 0.5) / 9.0))
                                            .to_f64();
                                    vd_terrain::substance::plant_climate(
                                        Gf::from_f64(t.to_f64() + sigma * z),
                                        &place.anomaly_k,
                                        year_days,
                                    )
                                    .is_some_and(|c| {
                                        let k = kept_types(&c, Gf::ONE).1;
                                        (0..eco::ROOT_RETURN_BY_TYPE.len()).any(|b| {
                                            k & (1 << b) != 0
                                                && eco::ROOT_RETURN_BY_TYPE[b].is_some()
                                        })
                                    })
                                })
                                .count();
                            (green * pass as f64 / 9.0).clamp(0.0, 1.0)
                        };
                        let canopy_cold = if canopy > 0.0 {
                            let height = w.air.height_of_k(place.sea_air_k, t);
                            canopy
                                / eco::green_at(&w.cover, &place, t, p, height)
                                    .to_f64()
                                    .max(1.0e-9)
                        } else {
                            0.0
                        };
                        // ★ WALTER'S TWO LAYERS (B294): the topsoil the grass's root depth in the node's regolith, the deep
                        // layer the deepest root zone of the kinds the air allows less it; the deep layer's share of the water,
                        // the trees' share of Cai's green by the split — (the trees' canopy, W/L).
                        let walter = {
                            let height = w.air.height_of_k(place.sea_air_k, t);
                            let (gr, wl, ll) = eco::green_parts_at(&w.cover, &place, t, p, height);
                            let year_days = w.year_days;
                            let air_kept = vd_terrain::substance::plant_climate(
                                t,
                                &place.anomaly_k,
                                year_days,
                            )
                            .map_or(0, |c| kept_types(&c, Gf::ONE).1);
                            let mut s_r = Gf::ZERO;
                            for k in 0..eco::ROOT_RETURN_BY_TYPE.len() {
                                if let Some(l) =
                                    eco::ROOT_RETURN_BY_TYPE[k].filter(|_| air_kept & (1 << k) != 0)
                                {
                                    s_r = s_r.greater(eco::root_zone_mm(
                                        p,
                                        pet,
                                        (&place.rain_share, &place.pet_share),
                                        Gf::from_f64(l),
                                    ));
                                }
                            }
                            let w1 = eco::capacity_mm(soil.lesser(Gf::from_f64(eco::GRASS_ROOT_M)));
                            let w2 = (s_r - w1).greater(Gf::ZERO);
                            let phi = eco::deep_share(&rain, &demand, &frozen, (w1, w2));
                            let st = eco::tree_share(gr, (wl, ll), phi).to_f64();
                            let ratio = if ll > Gf::ZERO {
                                (wl / ll).to_f64()
                            } else {
                                f64::NAN
                            };
                            ((st * gr.to_f64() * canopy_cold).clamp(0.0, 1.0), ratio)
                        };
                        let mut root = after;
                        for l in [
                            eco::ROOT_RETURN_SUMMERGREEN_YR,
                            eco::ROOT_RETURN_NEEDLELEAF_YR,
                            eco::ROOT_RETURN_EVERGREEN_BROADLEAF_YR,
                        ] {
                            let cap = eco::root_zone_mm(
                                p,
                                pet,
                                (&place.rain_share, &place.pet_share),
                                Gf::from_f64(l),
                            );
                            let a = eco::bucket_alpha(&rain, &demand, &frozen, cap);
                            let (form, kept) = kept_types(&climate, a);
                            let tree = (0..eco::ROOT_RETURN_BY_TYPE.len()).any(|t| {
                                kept & (1 << t) != 0
                                    && eco::ROOT_RETURN_BY_TYPE[t] == Some(l)
                                    && vd_terrain::substance::plant_type(t).is_some_and(|x| x.1)
                            });
                            if tree {
                                root = form;
                                break;
                            }
                        }
                        // A reading beside it: the same bucket at a fixed 150 mm (BIOME1's own water balance's capacity [M]),
                        // to split the change between α's definition and the node's soil.
                        let a3 = eco::bucket_alpha(&rain, &demand, &frozen, Gf::from_i64(150));
                        let fixed = kept_types(&climate, a3).0;
                        if fixed != before {
                            fixed_changed.fetch_add(
                                w.lattice.area_m2(node),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        soil_area.fetch_add(
                            w.lattice.area_m2(node),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        res.push((
                            i,
                            before as u8,
                            after as u8,
                            alpha.to_f64() as f32,
                            a2.to_f64() as f32,
                            root as u8,
                            canopy as f32,
                            walter.0 as f32,
                            walter.1 as f32,
                        ));
                    }
                    res
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a thread"))
            .collect()
    });
    let mut before = vec![u8::MAX; count];
    let mut after = vec![u8::MAX; count];
    let mut alpha_b = vec![f32::NAN; count];
    let mut alpha_a = vec![f32::NAN; count];
    let mut rooted = vec![u8::MAX; count];
    let mut canopy = vec![f32::NAN; count];
    let mut walter = vec![f32::NAN; count];
    let mut ratio = vec![f32::NAN; count];
    for (i, b, a, x, y, r, c, wt, wr) in parts.into_iter().flatten() {
        canopy[i] = c;
        walter[i] = wt;
        ratio[i] = wr;
        before[i] = b;
        after[i] = a;
        alpha_b[i] = x;
        alpha_a[i] = y;
        rooted[i] = r;
    }
    println!("  the nodes read in {:.1} s", t0.elapsed().as_secs_f64());
    let mut land = 0.0f64;
    let mut changed = 0.0f64;
    let mut rock = 0.0f64;
    let mut matrix = [[0.0f64; LIFE_FORMS]; LIFE_FORMS];
    let mut da: Vec<f64> = Vec::new();
    for i in 0..count {
        if before[i] == u8::MAX {
            continue;
        }
        if before[i] == ROCK_NODE {
            rock += w.lattice.area_m2(i as u32) as f64;
            continue;
        }
        let a = w.lattice.area_m2(i as u32) as f64;
        land += a;
        matrix[before[i] as usize][after[i] as usize] += a;
        if before[i] != after[i] {
            changed += a;
        }
        if alpha_a[i].is_finite() {
            da.push(f64::from(alpha_a[i] - alpha_b[i]));
        }
    }
    da.sort_by(f64::total_cmp);
    let q = |p: f64| da[((da.len() - 1) as f64 * p) as usize];
    println!(
        "  THE SOIL-MANTLED LAND CHANGING ITS FORM: {:.2} % of it (the nodes with no soil, {:.2} % of the land nodes' area, kept \
         apart); α after − before p10 {:.3}, p50 {:.3}, p90 {:.3}",
        100.0 * changed / land,
        100.0 * rock / (land + rock),
        q(0.1),
        q(0.5),
        q(0.9)
    );
    println!(
        "  THE SAME BUCKET AT A FIXED 150 mm (BIOME1's own capacity [M]): the soil-mantled land changing its form {:.2} %",
        100.0 * fixed_changed.load(std::sync::atomic::Ordering::Relaxed) as f64
            / soil_area.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64
    );
    println!("  per form, its share of the land before → after:");
    for f in 0..LIFE_FORMS {
        let b: f64 = matrix[f].iter().sum();
        let a: f64 = (0..LIFE_FORMS).map(|g| matrix[g][f]).sum();
        println!(
            "    {:<14} {:6.2} % → {:6.2} %",
            FORM_NAMES[f],
            100.0 * b / land,
            100.0 * a / land
        );
    }
    // ★ THE ROOT ZONE'S FORMS (B292): each form's share of the land with the trees on their root zone.
    {
        let mut by = [0.0f64; LIFE_FORMS];
        for i in 0..count {
            if before[i] == u8::MAX || before[i] == ROCK_NODE || rooted[i] == ROCK_NODE {
                continue;
            }
            by[rooted[i] as usize] += w.lattice.area_m2(i as u32) as f64;
        }
        println!(
            "  per form, its share of the land with the TREES ON THEIR ROOT ZONE (B292; before → regolith → root zone):"
        );
        for f in 0..LIFE_FORMS {
            let b: f64 = matrix[f].iter().sum();
            let a: f64 = (0..LIFE_FORMS).map(|g| matrix[g][f]).sum();
            println!(
                "    {:<14} {:6.2} % → {:6.2} % → {:6.2} %",
                FORM_NAMES[f],
                100.0 * b / land,
                100.0 * a / land,
                100.0 * by[f] / land
            );
        }
    }
    // ★ THE CANOPY'S SHARES OF THE LAND (B293): closed (≥ 0.68, the crowns' percolation φ_c), open woodland (0.1–0.68), open.
    {
        let (mut closed, mut wood, mut open, mut sum, mut area) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..count {
            let c = canopy[i];
            if !c.is_finite() || before[i] == ROCK_NODE {
                continue;
            }
            let a = w.lattice.area_m2(i as u32) as f64;
            area += a;
            sum += a * f64::from(c);
            if c >= 0.68 {
                closed += a;
            } else if c >= 0.1 {
                wood += a;
            } else {
                open += a;
            }
        }
        println!(
            "  THE CANOPY BY THE WATER (B293): closed (≥ 0.68) {:.2} % of the land, open woodland (0.1–0.68) {:.2} %, open {:.2} %; the mean canopy {:.3}",
            100.0 * closed / area,
            100.0 * wood / area,
            100.0 * open / area,
            sum / area
        );
    }
    // ★ WALTER'S SPLIT (B294): the land by W/L, and the trees' canopy closed / open woodland / open.
    {
        let (mut wl1, mut wl2, mut wl3, mut closed, mut wood, mut open, mut sum, mut area) = (
            0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
        );
        for i in 0..count {
            let (c, r) = (walter[i], ratio[i]);
            if !c.is_finite() || before[i] == ROCK_NODE {
                continue;
            }
            let a = w.lattice.area_m2(i as u32) as f64;
            area += a;
            sum += a * f64::from(c);
            if r < 1.0 {
                wl1 += a;
            } else if r < 1.8 {
                wl2 += a;
            } else {
                wl3 += a;
            }
            if c >= 0.68 {
                closed += a;
            } else if c >= 0.1 {
                wood += a;
            } else {
                open += a;
            }
        }
        println!(
            "  WALTER'S SPLIT (B294): the land with W/L under 1 {:.2} %, 1–1.8 {:.2} %, over 1.8 {:.2} %; the trees' canopy closed (≥ 0.68) {:.2} %, open woodland (0.1–0.68) {:.2} %, open {:.2} %; the mean {:.3}",
            100.0 * wl1 / area,
            100.0 * wl2 / area,
            100.0 * wl3 / area,
            100.0 * closed / area,
            100.0 * wood / area,
            100.0 * open / area,
            sum / area
        );
    }
    // ★ THE MARGIN AND THE SAVANNA BY WALTER'S SPLIT (B294): inside `VD_STAND_WINDOW` — a MARGIN node (its trees' canopy 0.3–0.5,
    // a neighbour closed past 0.68 and one under 0.2: the woodland thickening into the forest across it) and a SAVANNA node (0.1–
    // 0.25 with every neighbour 0.05–0.35), the steepest margins and the evenest savannas first; the forest_bench's `STAND` line.
    if stride == 1 {
        let window: Option<[f64; 4]> = std::env::var("VD_STAND_WINDOW").ok().map(|v| {
            let x: Vec<f64> = v
                .split_whitespace()
                .map(|t| t.parse().expect("VD_STAND_WINDOW: four numbers"))
                .collect();
            [x[0], x[1], x[2], x[3]]
        });
        let at = |i: usize| walter.get(i).copied().filter(|c| c.is_finite());
        let place = |i: usize| {
            let d = w.node_dir(i as u32).map(Gf::to_f64);
            (d, d[2].asin().to_degrees(), d[1].atan2(d[0]).to_degrees())
        };
        let inside = |i: usize| {
            let (_, lat, lon) = place(i);
            window
                .is_none_or(|[a0, a1, o0, o1]| (a0..=a1).contains(&lat) && (o0..=o1).contains(&lon))
        };
        let mut margins: Vec<(usize, f32)> = Vec::new();
        let mut savannas: Vec<(usize, f32)> = Vec::new();
        let mut woodlands: Vec<(usize, f32)> = Vec::new();
        for i in 0..count {
            let Some(c) = at(i) else { continue };
            if before[i] == ROCK_NODE || !inside(i) {
                continue;
            }
            let ns: Vec<f32> = w
                .lattice
                .neighbours(i as u32)
                .iter()
                .filter_map(|&m| at(m as usize))
                .collect();
            if ns.len() < 6 {
                continue;
            }
            let (lo, hi) = ns
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            if (0.3..=0.5).contains(&c) && hi >= 0.68 && lo <= 0.2 {
                margins.push((i, hi - lo));
            }
            if (0.1..=0.25).contains(&c) && lo >= 0.05 && hi <= 0.35 {
                savannas.push((i, hi - lo));
            }
            if (0.35..=0.5).contains(&c) && lo >= 0.25 && hi <= 0.6 {
                woodlands.push((i, hi - lo));
            }
        }
        margins.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        savannas.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        woodlands.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        println!(
            "  WALTER'S MARGINS {} and SAVANNAS {} (in the window)",
            margins.len(),
            savannas.len()
        );
        for (kind, list) in [
            ("Margin", &margins),
            ("Savanna", &savannas),
            ("Woodland", &woodlands),
        ] {
            for &(i, _) in list.iter().take(2) {
                let (d, lat, lon) = place(i);
                println!(
                    "STAND {kind} {} lat {:.3} lon {:.3} z {:.0} dir {:.9} {:.9} {:.9} canopy {:.3}",
                    i,
                    lat,
                    lon,
                    f64::from(w.artifact.rows[i].z_m),
                    d[0],
                    d[1],
                    d[2],
                    walter[i]
                );
            }
        }
    }
    println!("  the largest moves (before → after, % of the land):");
    let mut moves: Vec<(f64, usize, usize)> = Vec::new();
    for b in 0..LIFE_FORMS {
        for a in 0..LIFE_FORMS {
            if a != b && matrix[b][a] > 0.0 {
                moves.push((matrix[b][a], b, a));
            }
        }
    }
    moves.sort_by(|x, y| y.0.total_cmp(&x.0));
    for (v, b, a) in moves.iter().take(10) {
        println!(
            "    {} → {}: {:.2} %",
            FORM_NAMES[*b],
            FORM_NAMES[*a],
            100.0 * v / land
        );
    }
    // ★ THE FOREST'S CORES NEAR A MARGIN (B291: "patchy goes into a very concentrated forest"): a node that is a forest under
    // BIOME1's own α with every neighbour one too, and at least three nodes of its second ring that are not — a closed core a
    // node or two from where the forest breaks up; inside `VD_STAND_WINDOW="lat0 lat1 lon0 lon1"` when set; the forest_bench's
    // `STAND` line (the poses read it).
    if stride == 1 {
        // (A cube corner's node lacks a neighbour: `u32::MAX` names none — never a forest, never grass.)
        let forest = |i: usize| {
            after
                .get(i)
                .is_some_and(|&f| f == LifeForm::Conifer as u8 || f == LifeForm::Broadleaf as u8)
        };
        let window: Option<[f64; 4]> = std::env::var("VD_STAND_WINDOW").ok().map(|v| {
            let x: Vec<f64> = v
                .split_whitespace()
                .map(|t| t.parse().expect("VD_STAND_WINDOW: four numbers"))
                .collect();
            [x[0], x[1], x[2], x[3]]
        });
        let mut cores: Vec<(usize, u32)> = Vec::new();
        for i in 0..count {
            if !forest(i) {
                continue;
            }
            let ring1 = w.lattice.neighbours(i as u32);
            if !ring1.iter().all(|&m| forest(m as usize)) {
                continue;
            }
            let mut ring2: BTreeSet<u32> = BTreeSet::new();
            for &m in &ring1 {
                for n in w.lattice.neighbours(m) {
                    if n != i as u32 && !ring1.contains(&n) {
                        ring2.insert(n);
                    }
                }
            }
            let open = ring2
                .iter()
                .filter(|&&n| {
                    after.get(n as usize).is_some_and(|&f| f != u8::MAX) && !forest(n as usize)
                })
                .count() as u32;
            if open < 3 {
                continue;
            }
            let d = w.node_dir(i as u32).map(Gf::to_f64);
            let (lat, lon) = (d[2].asin().to_degrees(), d[1].atan2(d[0]).to_degrees());
            if window.is_some_and(|[a0, a1, o0, o1]| {
                !(a0..=a1).contains(&lat) || !(o0..=o1).contains(&lon)
            }) {
                continue;
            }
            cores.push((i, open));
        }
        cores.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        // ★ THE GRASSLANDS (B293: trees where the water allows): a node whose form today and all its neighbours' is grass,
        // inside the window — the open land the canopy law may set trees on.
        let grass = |i: usize| before.get(i).is_some_and(|&f| f == LifeForm::Grass as u8);
        let mut grasses: Vec<usize> = (0..count)
            .filter(|&i| {
                grass(i)
                    && w.lattice
                        .neighbours(i as u32)
                        .iter()
                        .all(|&m| grass(m as usize))
            })
            .filter(|&i| {
                let d = w.node_dir(i as u32).map(Gf::to_f64);
                let (lat, lon) = (d[2].asin().to_degrees(), d[1].atan2(d[0]).to_degrees());
                window.is_none_or(|[a0, a1, o0, o1]| {
                    (a0..=a1).contains(&lat) && (o0..=o1).contains(&lon)
                })
            })
            .collect();
        // The wettest first (the highest α today): the grassland nearest the forest's water.
        grasses.sort_by(|&a, &b| alpha_b[b].total_cmp(&alpha_b[a]).then(a.cmp(&b)));
        println!(
            "  THE GRASSLANDS (today's form, every neighbour too): {}",
            grasses.len()
        );
        for &i in grasses.iter().take(3) {
            let d = w.node_dir(i as u32).map(Gf::to_f64);
            println!(
                "STAND Grass {} lat {:.3} lon {:.3} z {:.0} dir {:.9} {:.9} {:.9} alpha {:.3}",
                i,
                d[2].asin().to_degrees(),
                d[1].atan2(d[0]).to_degrees(),
                f64::from(w.artifact.rows[i].z_m),
                d[0],
                d[1],
                d[2],
                alpha_b[i]
            );
        }
        println!(
            "  THE FOREST'S CORES NEAR A MARGIN (by BIOME1's own α): {}",
            cores.len()
        );
        for &(i, open) in cores.iter().take(3) {
            let d = w.node_dir(i as u32).map(Gf::to_f64);
            println!(
                "STAND Core {} lat {:.3} lon {:.3} z {:.0} dir {:.9} {:.9} {:.9} open {open}",
                i,
                d[2].asin().to_degrees(),
                d[1].atan2(d[0]).to_degrees(),
                // The row's height over the body's radius: the poses' datum (the forest bench's `z`), not the sea's.
                f64::from(w.artifact.rows[i].z_m),
                d[0],
                d[1],
                d[2]
            );
        }
    }
    if stride > 1 {
        println!("  (every {stride}th node: a sample, no maps)");
        return;
    }
    if stride == 0 {
        println!(
            "  (the map's {map_w} × {} pixels' nodes alone: the census above is over them, area-weighted)",
            map_w / 2
        );
    }
    // The maps.
    let paint = |name: &str, colour: &dyn Fn(usize) -> [f64; 3]| {
        let mut c = Canvas::new(map_w as usize, h as usize, [0, 0, 0]);
        for (k, &n) in idx.iter().enumerate() {
            let i = n as usize;
            let rgb = if before[i] == ROCK_NODE {
                ROCK_RGB
            } else if before[i] == u8::MAX {
                let row = w.artifact.rows[i];
                if is_sea(row) {
                    [72.0, 92.0, 122.0]
                } else if is_lake(row) {
                    [110.0, 150.0, 210.0]
                } else {
                    ROCK_RGB
                }
            } else {
                colour(i)
            };
            c.put(k % map_w as usize, k / map_w as usize, rgb);
        }
        c.save(&out.join(format!("{tag}_{name}.png")));
    };
    paint("planet_forms_before", &|i| form_rgb(before[i] as usize));
    paint("planet_forms_after", &|i| form_rgb(after[i] as usize));
    paint("planet_forms_root", &|i| form_rgb(rooted[i] as usize));
    paint("planet_walter", &|i| {
        let c = f64::from(walter[i]).clamp(0.0, 1.0);
        let (open, closed) = ([205.0, 190.0, 140.0], [30.0, 80.0, 40.0]);
        [0, 1, 2].map(|k| open[k] + (closed[k] - open[k]) * c)
    });
    paint("planet_canopy", &|i| {
        let c = f64::from(canopy[i]).clamp(0.0, 1.0);
        let (open, closed) = ([205.0, 190.0, 140.0], [30.0, 80.0, 40.0]);
        [0, 1, 2].map(|k| open[k] + (closed[k] - open[k]) * c)
    });
    paint("planet_forms_changed", &|i| {
        if before[i] == after[i] {
            let c = form_rgb(before[i] as usize);
            c.map(|v| 0.35 * v + 0.65 * 200.0)
        } else {
            form_rgb(after[i] as usize)
        }
    });
    paint("planet_alpha_before", &|i| ramp(f64::from(alpha_b[i])));
    paint("planet_alpha_after", &|i| ramp(f64::from(alpha_a[i])));
}

// ---- MODE: sheet -------------------------------------------------------------------------------------------------------------

/// ★ ONE SHEET OF PICTURES: each input scaled to `width` and stacked, a gap between (the owner's first look in one file).
fn sheet(out: &Path, width: u32, inputs: &[String]) {
    let pics: Vec<image::RgbImage> = inputs
        .iter()
        .map(|p| {
            let img = image::open(p).expect("a picture").to_rgb8();
            let h = (f64::from(img.height()) * f64::from(width) / f64::from(img.width())).round()
                as u32;
            image::imageops::resize(&img, width, h.max(1), image::imageops::FilterType::Triangle)
        })
        .collect();
    let gap = 16u32;
    let total: u32 = pics.iter().map(|p| p.height() + gap).sum::<u32>() + gap;
    let mut sheet =
        image::RgbImage::from_pixel(width + 2 * gap, total, image::Rgb([255, 255, 255]));
    let mut y = gap;
    for p in &pics {
        image::imageops::overlay(&mut sheet, p, i64::from(gap), i64::from(y));
        y += p.height() + gap;
    }
    sheet.save(out).expect("the sheet writes");
    println!("  sheet {}", out.display());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name);
    match args.first().map(String::as_str) {
        Some("count") => count(),
        Some("cell") => {
            // `cell NODE CX CY …`: the 16 m cells `(CX, CY)` of the 3 × 3 block round NODE — direction and height over the sea.
            let w = world();
            let node: u32 = args[1].parse().expect("a node");
            let (face, ni, nj) = w.lattice.split(node);
            let keys: Vec<TileKey> = (-1..=1)
                .flat_map(|dy| {
                    (-1..=1).map(move |dx| TileKey {
                        face,
                        tx: ni + dx,
                        ty: nj + dy,
                    })
                })
                .collect();
            let book = load(&w, FineLevel::L2, &keys);
            let side = book.side() as i64;
            let inv = vd_recipe::bend::inv_n_of(w.lattice.edge * side as u32);
            for pair in args[2..].chunks(2) {
                let (cx, cy): (i64, i64) =
                    (pair[0].parse().expect("CX"), pair[1].parse().expect("CY"));
                let (gx, gy) = (i64::from(ni - 1) * side + cx, i64::from(nj - 1) * side + cy);
                let d = unit(vd_recipe::bend::direction(
                    i32::from(face.index()),
                    gx as i32,
                    gy as i32,
                    inv,
                ))
                .map(Gf::to_f64);
                println!(
                    "{node} {cx} {cy} {:?} {:?}",
                    d,
                    book.sample0(face, gx, gy).map(|q| f64::from(q) / 4.0)
                );
            }
        }
        Some("dir") => {
            // Each named node's unit direction and its row's height over the sea (the renders' poses).
            let w = world();
            for n in args[1..].iter().map(|a| a.parse::<u32>().expect("a node")) {
                let d = w.node_dir(n).map(Gf::to_f64);
                let (face, i, j) = w.lattice.split(n);
                let book = load(&w, FineLevel::L2, &[TileKey { face, tx: i, ty: j }]);
                let side = book.side() as i64;
                let centre = book
                    .sample0(
                        face,
                        i64::from(i) * side + side / 2,
                        i64::from(j) * side + side / 2,
                    )
                    .map(|q| f64::from(q) / 4.0);
                println!("{n} {:?} {} centre16 {:?}", d, w.node_height(n), centre);
            }
        }
        Some("sheet") => sheet(
            Path::new(args.get(1).expect("OUT")),
            args.get(2).map_or(2_000, |s| s.parse().expect("WIDTH")),
            &args[3..],
        ),
        Some("list") => list(args.get(1).map_or(12, |s| s.parse().expect("MAX"))),
        Some("planet") => {
            let out = Path::new(args.get(1).expect("OUT"));
            std::fs::create_dir_all(out).expect("the output folder");
            planet(
                out,
                args.get(2).expect("TAG"),
                args.get(3).map_or(1_440, |s| s.parse().expect("MAP_W")),
                args.get(4).map_or(2, |s| s.parse().expect("CORES")),
                args.get(5).map_or(1, |s| s.parse().expect("STRIDE")),
            );
        }
        Some("stands") => {
            let out = Path::new(args.get(1).expect("OUT"));
            std::fs::create_dir_all(out).expect("the output folder");
            let tag = args.get(2).expect("TAG").clone();
            let radius = flag("--radius").map_or(1, |i| args[i + 1].parse().expect("R"));
            let quad = flag("--quad").map_or((8, 3), |i| {
                (
                    args[i + 1].parse().expect("M"),
                    args[i + 2].parse().expect("D"),
                )
            });
            let cores = flag("--cores").map_or(2, |i| args[i + 1].parse().expect("N"));
            let mut skip = BTreeSet::new();
            for (f, n) in [("--radius", 1), ("--quad", 2), ("--cores", 1)] {
                if let Some(i) = flag(f) {
                    for k in i..=i + n {
                        skip.insert(k);
                    }
                }
            }
            let named: Vec<u32> = args
                .iter()
                .enumerate()
                .skip(3)
                .filter(|(i, _)| !skip.contains(i))
                .map(|(_, a)| a.parse().expect("a node"))
                .collect();
            let stands = if named.is_empty() {
                STANDS.to_vec()
            } else {
                named
            };
            let w = world();
            println!(
                "THE ECOTONES PER 16 m CELL (B241): {} stands, radius {radius}, quadrature {}×{} refined {}; σ_T by Huybers & \
                 Curry 2006, the rain's spread by Conrad 1941; the air the chain's (the record's datum air less Γ {:.2} K/km over the \
                 height), the demand Priestley–Taylor's at the cell's own air",
                stands.len(),
                quad.0,
                quad.0,
                quad.1,
                w.air.lapse_k_m.to_f64() * 1_000.0
            );
            let mut summary = Vec::new();
            let a = StandArgs {
                radius,
                quad,
                cores,
            };
            for s in stands {
                stand(&w, out, &tag, s, &a, &mut summary);
            }
            std::fs::write(
                out.join(format!("{tag}_summary.txt")),
                summary.join("\n") + "\n",
            )
            .expect("the summary");
        }
        _ => eprintln!(
            "ecotone_bench count | list [MAX] | stands OUT TAG [NODE …] [--radius R] [--quad M D] [--cores N] | planet OUT TAG [MAP_W] [CORES]"
        ),
    }
}
