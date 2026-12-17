//! ★ EVERY RUNG THE SAME VIEW, ONLY COARSER — MEASURED ON THE WORDS (2026-12-14, the owner: "we need to be sure that switch
//! between rungs are seamless and represent on-foot reality"; rulings B227, B233): the client's own material maps
//! (`vd_client::substance::material_map_at`) built from a recorded login (`VD_RECORD_ARTIFACT`, as `chunk_bench` reads it) for
//! the pieces over one place, rung by rung — and each coarser texel's words against the MEAN of the finer texels under it. A rung
//! switch can show a step only where the two disagree: the cover's colour (sRGB levels), the bare share, the crowns' cover, the
//! grass's share (255ths), the strongest kinds, and the texels drawn as today's paint.
//!
//! Two readings: (1) each rung `R + 1` against its four rung-`R` children (every pair of the ladder, `--pairs LO..HI`); (2) with
//! `--direct K`, every rung `1..=K` against the MEAN OF RUNG 0 under it (the on-foot ground's own words), over the rung-`K` piece
//! that holds the place (`4^K` rung-0 maps).
//!
//! ```text
//! cargo run --release -p vd-bins --example rung_words -- <parts file> <X,Y,Z place in the planet's frame> \
//!     [--pairs 0..14] [--direct 4] [--season S]
//! ```

use std::collections::BTreeMap;

use vd_client::artifact_book::ArtifactReceiver;
use vd_client::substance::{MATERIAL_TEXELS, MaterialMap, NodeBook, TODAY, material_map_at, pack};
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_wire::channels::BulkMsg;

/// The interior texels along a piece's edge (the two outer ones are its neighbours' borders).
const INNER: usize = MATERIAL_TEXELS - 2;
/// A texel's side in its rung's cells (`vd_client::substance::MATERIAL_STEP`).
const STEP: f64 = vd_client::substance::MATERIAL_STEP;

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

fn arg_after(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn linear(byte: u8) -> f64 {
    let s = f64::from(byte) / 255.0;
    if s <= 0.040_45 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// One texel's words as the drawing reads them: the ground's colour (linear; the cover's and the bare rock's by the bare share), the bare share, the crowns' cover, the grass's
/// share, the strongest cover kind, and whether it is today's paint.
#[derive(Clone, Copy, Default)]
struct Words {
    cover: [f64; 3],
    bare: f64,
    canopy: f64,
    grass: f64,
    kind: u8,
    today: bool,
}

fn words_of(map: &MaterialMap, tx: usize, ty: usize, today_c: [u8; 4]) -> Words {
    let k = ty * MATERIAL_TEXELS + tx;
    let (a, b, c, e, f) = (map.a[k], map.b[k], map.c[k], map.e[k], map.f[k]);
    // The ground's drawn colour: the cover's over the soil-mantled share, the rock's over the bare share (no snow, no crowns).
    let bare = f64::from(a[3]) / 255.0;
    Words {
        cover: [0, 1, 2].map(|i| linear(a[i]) * (1.0 - bare) + linear(b[i]) * bare),
        bare,
        canopy: f64::from(e[0]) / 255.0,
        grass: f64::from(f[0]) / 255.0,
        kind: c[2],
        today: a == pack(&TODAY)[0] && c[..3] == today_c[..3],
    }
}

/// A mean of texels' words (the colours in linear light; the kind the most frequent).
fn mean(ws: &[Words]) -> Words {
    let n = ws.len() as f64;
    let mut m = Words::default();
    let mut kinds: BTreeMap<u8, usize> = BTreeMap::new();
    for w in ws {
        for (c, v) in m.cover.iter_mut().zip(w.cover) {
            *c += v / n;
        }
        m.bare += w.bare / n;
        m.canopy += w.canopy / n;
        m.grass += w.grass / n;
        *kinds.entry(w.kind).or_default() += 1;
        m.today |= w.today;
    }
    m.kind = kinds.iter().max_by_key(|(_, c)| **c).map_or(0, |(k, _)| *k);
    m
}

fn srgb_level(linear: f64) -> f64 {
    let c = linear.clamp(0.0, 1.0);
    255.0
        * if c <= 0.003_130_8 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
}

/// The differences of a coarse texel's words from its finer texels' mean.
#[derive(Default)]
struct Tally {
    n: usize,
    colour: Vec<f64>,
    bare: Vec<f64>,
    canopy: Vec<f64>,
    grass: Vec<f64>,
    kind_differs: usize,
    today_coarse: usize,
    today_fine: usize,
    /// Texels left out: today's paint on either side (water at these rungs).
    skipped: usize,
}

impl Tally {
    fn add(&mut self, coarse: Words, fine: Words) {
        self.n += 1;
        let d = (0..3)
            .map(|k| (srgb_level(coarse.cover[k]) - srgb_level(fine.cover[k])).abs())
            .fold(0.0, f64::max);
        self.colour.push(d);
        self.bare.push(255.0 * (coarse.bare - fine.bare).abs());
        self.canopy.push(255.0 * (coarse.canopy - fine.canopy).abs());
        self.grass.push(255.0 * (coarse.grass - fine.grass).abs());
        self.kind_differs += usize::from(coarse.kind != fine.kind);
        self.today_coarse += usize::from(coarse.today);
        self.today_fine += usize::from(fine.today);
    }

    fn line(&self) -> String {
        let stat = |v: &[f64]| {
            if v.is_empty() {
                return "-".to_owned();
            }
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            let mean = s.iter().sum::<f64>() / s.len() as f64;
            let p95 = s[(s.len() * 95 / 100).min(s.len() - 1)];
            format!("{mean:5.1}/{p95:5.1}/{:5.1}", s[s.len() - 1])
        };
        format!(
            "{:5} texels ({:3} water left out) | colour lv {} | bare {} | crowns {} | grass {} | kind differs {:4} | today {}/{}",
            self.n,
            self.skipped,
            stat(&self.colour),
            stat(&self.bare),
            stat(&self.canopy),
            stat(&self.grass),
            self.kind_differs,
            self.today_coarse,
            self.today_fine
        )
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 2, "usage: rung_words <parts file> <X,Y,Z> [--pairs LO..HI] [--direct K] [--season S]");
    let place: Vec<f64> = args[1]
        .split(',')
        .map(|x| x.trim().parse().expect("a number"))
        .collect();
    let (lo, hi) = arg_after(&args, "--pairs").map_or((0u8, 14u8), |s| {
        let (a, b) = s.split_once("..").expect("LO..HI");
        (a.parse().expect("LO"), b.parse().expect("HI"))
    });
    let direct: Option<u8> = arg_after(&args, "--direct").map(|s| s.parse().expect("K"));
    let season: Option<i64> = arg_after(&args, "--season").map(|s| s.parse().expect("a season step"));
    let worst: usize = arg_after(&args, "--worst").map_or(0, |s| s.parse().expect("a count"));
    let by_crowns = args.iter().any(|a| a == "--by-crowns");

    let universe_seed = vd_bins::DEV.universe_seed;
    let body = vd_bins::home_body(universe_seed).expect("the home planet");
    let realm = RealmId::Planet(body.seed());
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
    let started = std::time::Instant::now();
    let mut rx = ArtifactReceiver::default();
    // (Several recordings, comma-separated, replayed in order: a login's head repeated is the same head, its holdings kept.)
    let parts: Vec<Vec<u8>> = args[0].split(',').flat_map(read_parts).collect();
    for part in &parts {
        let msg: BulkMsg = postcard::from_bytes(part).expect("a bulk message");
        let _ = rx.accept(msg);
    }
    let cache = rx.book().get(realm).cloned().expect("the recording holds the home planet");
    let wet = body.with_sea_m(cache.head.sea());
    let banded = wet
        .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
        .unwrap_or(wet);
    let book = NodeBook::default();
    book.set_words(realm, words);
    // (The canopy law's charter, as the client's lane records it at the realm's statement — `chunks.rs`.)
    vd_client::ecotone::set_charter(realm, vd_client::surface::charter_words(&charter));
    println!(
        "rung_words: {} parts in {:.1} s; far shares {}, far canopy {}, climate record {} (held {}), words air {}",
        parts.len(),
        started.elapsed().as_secs_f64(),
        vd_client::far_fold::of(&cache).is_some(),
        cache.far_canopy().is_some(),
        cache.wind().is_some(),
        cache.wind_held(),
        words.has_air
    );
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for part in &parts {
        if let Ok(msg) = postcard::from_bytes::<BulkMsg>(part) {
            let name = format!("{msg:?}");
            let name = name.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("").to_owned();
            *kinds.entry(name).or_default() += 1;
        }
    }
    println!("the recording's messages: {kinds:?}");

    let dir = vd_core::glam::DVec3::new(place[0], place[1], place[2]).normalize().to_array();
    let face: Face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    // The piece of rung `r` holding the place.
    let piece = |r: u8| -> (i32, i32) {
        let n = f64::from(body.ladder().cells_per_edge(r));
        let cell = |p: f64| (((vd_seed::bend::unbend(p) + 1.0) * n - 1.0) / 2.0).floor() as i32;
        (cell(t).div_euclid(edge), cell(s).div_euclid(edge))
    };
    let today_c = pack(&TODAY)[2];
    let map = |r: u8, x: i32, y: i32| material_map_at(&banded, Some(&cache), realm, &book, (face, r, x, y), season);

    // (1) Each pair of the ladder: a rung-(R + 1) texel against the mean of its four rung-R texels.
    println!("\n(1) each coarser rung's texel against the mean of the four finer texels under it (mean/p95/max):");
    for r in lo..hi {
        let (px, py) = piece(r + 1);
        let parent = map(r + 1, px, py);
        let children: Vec<Vec<MaterialMap>> = (0..2)
            .map(|b| (0..2).map(|a| map(r, 2 * px + a, 2 * py + b)).collect())
            .collect();
        let mut tally = Tally::default();
        let mut worsts: Vec<(f64, usize, usize, Words, Vec<Words>)> = Vec::new();
        for ty in 1..=INNER {
            for tx in 1..=INNER {
                let coarse = words_of(&parent, tx, ty, today_c);
                let mut fine = Vec::with_capacity(4);
                for vy in [2 * ty - 1, 2 * ty] {
                    for vx in [2 * tx - 1, 2 * tx] {
                        let (cx, ux) = if vx <= INNER { (0, vx) } else { (1, vx - INNER) };
                        let (cy, uy) = if vy <= INNER { (0, vy) } else { (1, vy - INNER) };
                        fine.push(words_of(&children[cy][cx], ux, uy, today_c));
                    }
                }
                if coarse.today || fine.iter().any(|w| w.today) {
                    tally.skipped += 1;
                    continue;
                }
                let m = mean(&fine);
                if worst > 0 {
                    let d = (0..3)
                        .map(|k| (srgb_level(coarse.cover[k]) - srgb_level(m.cover[k])).abs())
                        .fold(0.0, f64::max);
                    worsts.push((d, tx, ty, coarse, fine.clone()));
                }
                tally.add(coarse, m);
            }
        }
        println!("  rung {:2} over {:2}: {}", r + 1, r, tally.line());
        if by_crowns {
            for w in &mut worsts {
                w.0 = 255.0 * (w.3.canopy - mean(&w.4).canopy).abs();
            }
        }
        worsts.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (d, tx, ty, c, fine) in worsts.iter().take(worst) {
            let show = |w: &Words| {
                format!(
                    "[{:3.0} {:3.0} {:3.0}] k{:2} b{:3.0} c{:3.0} g{:3.0}{}",
                    srgb_level(w.cover[0]),
                    srgb_level(w.cover[1]),
                    srgb_level(w.cover[2]),
                    w.kind,
                    255.0 * w.bare,
                    255.0 * w.canopy,
                    255.0 * w.grass,
                    if w.today { " T" } else { "" }
                )
            };
            println!("      {d:5.1} lv at ({tx:2},{ty:2}): coarse {}", show(c));
            // The far canopy's own reading at the coarse texel's centre (its span), where the record holds one.
            if let (Some(fc), Some(lattice)) = (cache.far_canopy(), body.macro_lattice()) {
                let scale = f64::from(1u32 << (r + 1)) / f64::from(lattice.cells_per_node);
                let (px, py) = piece(r + 1);
                let at = |c: i32, t: usize| (f64::from(edge) * f64::from(c) + STEP * (t as f64 - 0.5)) * scale;
                let got = fc.texel(&lattice, face, (at(px, *tx), at(py, *ty)), STEP * scale);
                println!(
                    "                       far canopy {:?}",
                    got.map(|g| (
                        (g.trees * 100.0).round() / 100.0,
                        (g.open * 100.0).round() / 100.0,
                        (g.herbs * 100.0).round() / 100.0,
                        (g.grass * 100.0).round() / 100.0,
                        (g.shrubs * 100.0).round() / 100.0,
                        g.stand.map(|s| ((s.1 * 100.0).round() / 100.0, (s.2 * 100.0).round() / 100.0))
                    ))
                );
            }
            for f in fine {
                println!("                       fine   {}", show(f));
            }
        }
    }

    // (2) Every rung up to K against the mean of rung 0 under it (the on-foot words).
    if let Some(k) = direct {
        let (kx, ky) = piece(k);
        let side = 1i32 << k;
        let t0 = std::time::Instant::now();
        // Rung 0's texels over the rung-K piece, as one grid of (side · INNER)² texels.
        let w0 = side as usize * INNER;
        let mut grid = vec![Words::default(); w0 * w0];
        for py in 0..side {
            for px in 0..side {
                let m = map(0, kx * side + px, ky * side + py);
                for ty in 1..=INNER {
                    for tx in 1..=INNER {
                        let (gx, gy) = (px as usize * INNER + tx - 1, py as usize * INNER + ty - 1);
                        grid[gy * w0 + gx] = words_of(&m, tx, ty, today_c);
                    }
                }
            }
        }
        println!(
            "\n(2) every rung against the mean of RUNG 0 under it, over rung {k}'s piece {:?} ({} rung-0 maps in {:.1} s):",
            (face, kx, ky),
            side * side,
            t0.elapsed().as_secs_f64()
        );
        for r in 1..=k {
            let per = 1usize << r;
            let pieces = 1i32 << (k - r);
            let mut tally = Tally::default();
            for py in 0..pieces {
                for px in 0..pieces {
                    let m = map(r, (kx << (k - r)) + px, (ky << (k - r)) + py);
                    for ty in 1..=INNER {
                        for tx in 1..=INNER {
                            let coarse = words_of(&m, tx, ty, today_c);
                            let (ox, oy) = (
                                (px as usize * INNER + tx - 1) * per,
                                (py as usize * INNER + ty - 1) * per,
                            );
                            let mut fine = Vec::with_capacity(per * per);
                            for gy in oy..oy + per {
                                for gx in ox..ox + per {
                                    fine.push(grid[gy * w0 + gx]);
                                }
                            }
                            tally.add(coarse, mean(&fine));
                        }
                    }
                }
            }
            println!("  rung {r:2} over rung 0: {}", tally.line());
        }
    }
}
