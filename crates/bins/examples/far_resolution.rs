//! ★ THE FAR DRAWING'S RESOLUTION AGAINST THE PIXEL (2026-12-14, the owner on the 3 000 km still: "quite a lot of parts are blurred
//! … The only thing that should blur the view is the atmosphere"; "Yes, let's try that"): at one eye, every piece the client's own
//! descent draws now (`LadderView::wanted_seen`, its urgent pieces), the pixel it is drawn at (the reference view, 45° over 720
//! rows, at the eye's distance), and the spacing of the data each of its words is painted from — by the client's own reading rules:
//! the material texel (`MATERIAL_STEP` cells), the nodes' rows (8 km on the home planet) or the far shares' fold level for the
//! colours, the 16 m / 128 m levels, the rows or the far canopy's fold level for the crowns, the detail map's half cell or the far
//! ground's node for the relief's shade. A word painted from data wider than the pixel is drawn as a smooth blend over several
//! pixels: the blur. Every number generic — read from the body's ladder, lattice and fine levels, never a home-planet constant.
//!
//! Then the price of a pixel-sharp far drawing from the solved ground's own coarse copies: for every piece whose colours are wider
//! than its pixel, the 128 m level's tiles under it and the coarsest of their levels (128 m · 2^k) no wider than the pixel; with
//! `VD_REALM_STORE` (the cluster down) each such tile's record read from the store and the level's coded bytes summed.
//!
//! ```text
//! [VD_REALM_STORE=<store>] cargo run --release -p vd-bins --example far_resolution -- <parts file>[,<parts file>…] <X,Y,Z eye>
//! ```

use std::collections::BTreeMap;

use vd_client::artifact_book::ArtifactReceiver;
use vd_client::ladder_view::LadderView;
use vd_client::substance::MATERIAL_STEP;
use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_wire::channels::BulkMsg;

fn read_parts(path: &str) -> Vec<Vec<u8>> {
    let bytes = std::fs::read(path).expect("the recording reads");
    let mut parts = Vec::new();
    let mut at = 0;
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes")) as usize;
        at += 4;
        if at + len > bytes.len() {
            break;
        }
        parts.push(bytes[at..at + len].to_vec());
        at += len;
    }
    parts
}

/// A screen-weighted histogram of a spacing over the pixel: ≤ 1, ≤ 2, ≤ 4, ≤ 8, ≤ 16, more.
#[derive(Default, Clone, Copy)]
struct Hist([f64; 6]);

impl Hist {
    fn add(&mut self, ratio: f64, w: f64) {
        let b = if ratio <= 1.0 {
            0
        } else {
            (ratio.log2().ceil() as usize).min(5)
        };
        self.0[b] += w;
    }
    fn line(&self) -> String {
        let t: f64 = self.0.iter().sum::<f64>().max(1e-12);
        let p = |k: usize| 100.0 * self.0[k] / t;
        format!(
            "≤1 px {:5.1} % | 1–2 {:5.1} % | 2–4 {:5.1} % | 4–8 {:5.1} % | 8–16 {:5.1} % | >16 {:5.1} %",
            p(0),
            p(1),
            p(2),
            p(3),
            p(4),
            p(5)
        )
    }
}

/// One rung's tally.
#[derive(Default)]
struct Rung {
    pieces: usize,
    screen: f64,
    d: (f64, f64),
    px: (f64, f64),
    texel: f64,
    colour: BTreeMap<String, f64>,
    canopy: BTreeMap<String, f64>,
    ratio_colour: f64,
    ratio_canopy: f64,
    ratio_shade: f64,
}

fn km(m: f64) -> String {
    if m >= 1_000.0 {
        format!("{:.1} km", m / 1_000.0)
    } else {
        format!("{m:.0} m")
    }
}

/// The coded bytes of each level of a 128 m tile's record (finished or a range of levels): its head, then each level's
/// length-prefixed codes — three water planes, and in the run-on forms from `RUNON_FOLD_LO` the fold's classes.
fn level_bytes(record: &[u8]) -> BTreeMap<u32, usize> {
    use vd_terrain::fine::tile::{
        RIVER_RANGE_FORM, RIVER_TILE_FORM, RUNON_FOLD_LO, RUNON_RANGE_FORM, RUNON_TILE_FORM, WATER_RANGE_FORM,
        WATER_TILE_FORM,
    };
    let mut out = BTreeMap::new();
    let Some(&form) = record.first() else {
        return out;
    };
    let (lo, count, mut at) = match form {
        WATER_TILE_FORM | RIVER_TILE_FORM | RUNON_TILE_FORM => (0u32, u32::from(record[1]), 3usize),
        WATER_RANGE_FORM | RIVER_RANGE_FORM | RUNON_RANGE_FORM => {
            (u32::from(record[1]), u32::from(record[2]), 4usize)
        }
        _ => return out,
    };
    let folds = (form == RUNON_TILE_FORM) | (form == RUNON_RANGE_FORM);
    for k in lo..lo + count {
        let codes = 3 + vd_terrain::fine::runon::CLASSES * usize::from(folds & (k >= RUNON_FOLD_LO));
        let start = at;
        for _ in 0..codes {
            let Some(len) = record.get(at..at + 4) else {
                return out;
            };
            at += 4 + u32::from_le_bytes(len.try_into().expect("four bytes")) as usize;
        }
        out.insert(k, at - start);
    }
    out
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 2, "usage: far_resolution <parts>[,<parts>…] <X,Y,Z>");
    let eye: Vec<f64> = args[1]
        .split(',')
        .map(|x| x.trim().parse().expect("a number"))
        .collect();
    let eye = [eye[0], eye[1], eye[2]];
    let universe_seed = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(universe_seed).expect("the home planet");
    let realm = RealmId::Planet(body.seed());
    let mut rx = ArtifactReceiver::default();
    for path in args[0].split(',') {
        for part in read_parts(path) {
            let msg: BulkMsg = postcard::from_bytes(&part).expect("a bulk message");
            let _ = rx.accept(msg);
        }
    }
    let cache = rx.book().get(realm).cloned().expect("the recording holds the home planet");
    let wet = body.with_sea_m(cache.head.sea());
    let body = wet
        .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
        .unwrap_or(wet);
    let lattice = body.macro_lattice().expect("a lattice");
    let radius = body.radius_m() + f64::from(cache.head.sea_m);
    let theta = 2.0 * (vd_core::geometry::REFERENCE_VIEW_FOV_Y_RAD / 2.0).tan()
        / vd_core::geometry::REFERENCE_VIEW_ROWS_PX;
    let fine = cache.fine().cloned();
    let finer = cache.finer().cloned();
    println!(
        "far_resolution: eye {:.0} km over the body's sea radius; the 128 m book {} tiles, the 16 m book {} tiles; the pixel {:.3} mrad",
        (DVec3::from_array(eye).length() - radius) / 1_000.0,
        fine.as_ref().map_or(0, |b| b.len()),
        finer.as_ref().map_or(0, |b| b.len()),
        theta * 1e3
    );
    let mut view = LadderView::default();
    let mut wanted = view.wanted_seen(&body, eye, Some(eye), Some(&cache));
    for _ in 1..4 {
        wanted = view.wanted_seen(&body, eye, Some(eye), Some(&cache));
    }
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let edge = vd_terrain::chunk::CHUNK_EDGE as f64;
    let cells_per_node = f64::from(lattice.cells_per_node);
    let l1 = FineLevel::L1;
    let (fold_first, fold_last) = cache.far_shares().map_or((2, 2), |f| (f.first(), f.last()));
    let canopy_last = cache.far_canopy().map_or(2, |c| c.last());
    let eye_v = DVec3::from_array(eye);
    let mut rungs: BTreeMap<u8, Rung> = BTreeMap::new();
    let (mut h_colour, mut h_canopy, mut h_shade) = (Hist::default(), Hist::default(), Hist::default());
    // Each 128 m tile a pixel-sharp drawing needs, and the coarsest level of it no wider than the pixel.
    let mut needed: BTreeMap<TileKey, u32> = BTreeMap::new();
    for &key in &wanted.keys {
        if !wanted.is_urgent(key) {
            continue;
        }
        let r = key.rung;
        let scale = f64::from(1u32 << r) / n0 * 2.0;
        let at = |c: f64| c * scale - 1.0;
        let dir = |u: f64, v: f64| {
            let d = vd_seed::bend::direction(key.face, at(u), at(v));
            DVec3::new(d[0], d[1], d[2]).normalize()
        };
        let (cx, cy) = (edge * f64::from(key.x) + edge / 2.0, edge * f64::from(key.y) + edge / 2.0);
        let centre = dir(cx, cy);
        // A cell's metres at the piece: the arc of one cell along the face's first axis.
        let cell_m = radius * centre.angle_between(dir(cx + 1.0, cy));
        let p = centre * radius;
        let to_eye = eye_v - p;
        let d = to_eye.length();
        let cos_i = (to_eye / d).dot(centre).max(0.0);
        if cos_i <= 0.0 {
            continue;
        }
        let pixel = d * theta;
        let screen = (edge * cell_m).powi(2) * cos_i / (pixel * pixel);
        let texel = MATERIAL_STEP * cell_m;
        let node_m = cell_m * cells_per_node / f64::from(1u32 << r);
        // The colours: the far shares' fold where the texel spans three nodes or more (`far_fold::FOLD_MIN_SPAN`) or the rows are
        // not held, else the nodes' rows between their nodes.
        let span_nodes = MATERIAL_STEP * f64::from(1u32 << r) / cells_per_node;
        let rows_held = cache.missing_tiles(&lattice, key).is_empty();
        let far_texel = span_nodes >= vd_client::far_fold::FOLD_MIN_SPAN || !rows_held;
        let (colour_src, colour_m) = if far_texel {
            let k = (span_nodes.log2().round() as i64).clamp(i64::from(fold_first), i64::from(fold_last)) as u32;
            (format!("far shares L{k}"), node_m * f64::from(1u32 << k))
        } else {
            ("rows".to_owned(), node_m)
        };
        // The crowns: the far canopy's fold for a far texel; else the 16 m level where its tiles are held, the 128 m level's held
        // copies (its finest held level, at least the texel's quarter), else the rows.
        let tiles_l1: Vec<TileKey> = match &fine {
            Some(b) if r <= l1.top_rung() => b.tiles_of_chunk(key.face, r, key.x, key.y),
            Some(b) => {
                let s = 1i32 << (r - l1.top_rung());
                let mut all = Vec::new();
                for b2 in 0..s {
                    for a2 in 0..s {
                        all.extend(b.tiles_of_chunk(key.face, l1.top_rung(), key.x * s + a2, key.y * s + b2));
                    }
                }
                all.sort();
                all.dedup();
                all
            }
            None => Vec::new(),
        };
        let l1_cell = cell_m * f64::from(1u32 << l1.rung()) / f64::from(1u32 << r);
        let (canopy_src, canopy_m) = if far_texel {
            let mut k = 2u32;
            while k < canopy_last && span_nodes >= f64::from(1u32 << k) * std::f64::consts::SQRT_2 {
                k += 1;
            }
            (format!("far canopy L{k}"), node_m * f64::from(1u32 << k))
        } else if finer.as_ref().is_some_and(|b| {
            r <= FineLevel::L2.top_rung() && b.holds_all(&b.tiles_of_chunk(key.face, r, key.x, key.y), r)
        }) {
            ("16 m".to_owned(), texel.min(16.0 * l1_cell / 128.0).max(l1_cell / 8.0))
        } else if let Some(b) = fine.as_ref().filter(|b| {
            !tiles_l1.is_empty() && tiles_l1.iter().all(|t| b.holds(*t))
        }) {
            let lo = tiles_l1.iter().filter_map(|t| b.held_from(*t)).max().unwrap_or(0);
            let want = ((texel / 4.0 / l1_cell).log2().floor().max(0.0) as u32).max(lo);
            (format!("128 m L{want}"), l1_cell * f64::from(1u32 << want))
        } else {
            ("rows".to_owned(), node_m)
        };
        // The relief's shade: the detail map's normals two to a cell up to the 128 m level's top rung, the far ground's node past it.
        let shade_m = if r > l1.top_rung() { node_m.max(cell_m / 2.0) } else { cell_m / 2.0 };
        let colour_eff = colour_m.max(texel);
        let canopy_eff = canopy_m.max(texel);
        h_colour.add(colour_eff / pixel, screen);
        h_canopy.add(canopy_eff / pixel, screen);
        h_shade.add(shade_m / pixel, screen);
        let t = rungs.entry(r).or_default();
        if t.pieces == 0 {
            t.d = (d, d);
            t.px = (pixel, pixel);
        }
        t.pieces += 1;
        t.screen += screen;
        t.d = (t.d.0.min(d), t.d.1.max(d));
        t.px = (t.px.0.min(pixel), t.px.1.max(pixel));
        t.texel = texel;
        *t.colour.entry(colour_src).or_default() += screen;
        *t.canopy.entry(canopy_src).or_default() += screen;
        t.ratio_colour += screen * colour_eff / pixel;
        t.ratio_canopy += screen * canopy_eff / pixel;
        t.ratio_shade += screen * shade_m / pixel;
        // A pixel-sharp colour from the 128 m level: the coarsest of its levels no wider than the pixel (none finer than level 0;
        // a pixel wider than its coarsest level reads that one).
        if colour_eff > pixel {
            let k = ((pixel / l1_cell).log2().floor().max(0.0) as u32).min(l1.mean_levels());
            for t in tiles_l1 {
                let e = needed.entry(t).or_insert(k);
                *e = (*e).min(k);
            }
        }
    }
    let total: f64 = rungs.values().map(|t| t.screen).sum::<f64>().max(1e-12);
    println!("\nTHE DRAWN PIECES BY RUNG (urgent pieces; ratios are the data's spacing over the pixel, screen-weighted):");
    for (r, t) in &rungs {
        let mode = |m: &BTreeMap<String, f64>| {
            m.iter()
                .map(|(k, v)| format!("{k} {:.0} %", 100.0 * v / t.screen.max(1e-12)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "  rung {r:2}: {:4} pieces, {:5.1} % of the drawn ground's pixels, at {}–{}, pixel {}–{}, texel {}; colour ×{:.1} [{}]; crowns ×{:.1} [{}]; shade ×{:.1}",
            t.pieces,
            100.0 * t.screen / total,
            km(t.d.0),
            km(t.d.1),
            km(t.px.0),
            km(t.px.1),
            km(t.texel),
            t.ratio_colour / t.screen.max(1e-12),
            mode(&t.colour),
            t.ratio_canopy / t.screen.max(1e-12),
            mode(&t.canopy),
            t.ratio_shade / t.screen.max(1e-12),
        );
    }
    println!("\nTHE DRAWN GROUND'S PIXELS BY THE DATA'S SPACING OVER THE PIXEL:");
    println!("  colours: {}", h_colour.line());
    println!("  crowns:  {}", h_canopy.line());
    println!("  shade:   {}", h_shade.line());
    let mut by_level: BTreeMap<u32, usize> = BTreeMap::new();
    for k in needed.values() {
        *by_level.entry(*k).or_default() += 1;
    }
    println!(
        "\nA PIXEL-SHARP COLOUR FROM THE 128 m LEVEL: {} tiles under the blurred pieces; by the level each needs (128 m · 2^k): {by_level:?}",
        needed.len()
    );
    // The store's records: each needed tile's level sized.
    let env = vd_bins::process_env();
    let Ok(Some(store)) = vd_bins::open_realm_store(&env, realm) else {
        println!("(no VD_REALM_STORE: the bytes are not read)");
        return;
    };
    let artifact_digest = cache.head.digest;
    let input = vd_terrain::fine::tile::input_word_of(l1, artifact_digest);
    let (mut found, mut absent, mut bytes_level, mut bytes_range) = (0usize, 0usize, 0usize, 0usize);
    // (The tiles the login already holds at the needed level or finer: what today's asks already send.)
    let (mut held_n, mut held_b) = (0usize, 0usize);
    let mut per_level: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for (key, k) in &needed {
        let record = [vd_sim::stub::built_store::FineForm::Finished, vd_sim::stub::built_store::FineForm::Far]
            .into_iter()
            .find_map(|form| {
                let at = vd_sim::stub::built_store::FineAt {
                    form,
                    input,
                    level: l1.id(),
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
                };
                vd_sim::stub::built_store::read_fine_record(&store, &at).ok().flatten()
            });
        let Some(record) = record else {
            absent += 1;
            continue;
        };
        found += 1;
        let sizes = level_bytes(&record);
        // The level itself, or the record's finest where the record starts coarser.
        let k_held = sizes.keys().copied().find(|l| l >= k).unwrap_or(*k);
        let one = sizes.get(&k_held).copied().unwrap_or(0);
        bytes_level += one;
        bytes_range += sizes.range(k_held..).map(|(_, b)| b).sum::<usize>();
        let e = per_level.entry(*k).or_default();
        e.0 += 1;
        e.1 += one;
        if fine.as_ref().and_then(|b| b.held_from(*key)).is_some_and(|lo| lo <= *k) {
            held_n += 1;
            held_b += one;
        }
    }
    println!(
        "  already held by the recorded logins at that level or finer: {held_n} tiles, {:.2} MB — the rest {:.2} MB is new",
        held_b as f64 / 1e6,
        (bytes_level - held_b) as f64 / 1e6
    );
    println!(
        "  in the store: {found} tiles ({absent} absent: never solved or deep sea); the needed level alone {:.2} MB, from it to the coarsest {:.2} MB",
        bytes_level as f64 / 1e6,
        bytes_range as f64 / 1e6
    );
    for (k, (n, b)) in &per_level {
        println!(
            "    level {k} ({}): {n} tiles, {:.2} MB, {:.1} KB a tile",
            km(l1_cell_home(&body, k)),
            *b as f64 / 1e6,
            *b as f64 / 1e3 / (*n).max(1) as f64
        );
    }
}

/// A 128 m level's level-`k` cell, metres, at the face's centre (for the printout).
fn l1_cell_home(body: &vd_terrain::BodyDefinition, k: &u32) -> f64 {
    let r = FineLevel::L1.rung();
    let n = f64::from(body.ladder().cells_per_edge(r));
    body.radius_m() * std::f64::consts::FRAC_PI_2 / n * f64::from(1u32 << k)
}
