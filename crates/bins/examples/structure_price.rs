//! ★ THE STRUCTURE MAP'S PRICE (the world move's S4b, priced before it is built): the client's `outcrop::structure_map` timed
//! over the pieces of one rung round a stand on a world with the rock record — microseconds a texel, a piece's cost at the
//! material grid's 18 × 18 and the cost a 64 × 64 grid would have at the same rate — and how far the texels' four stored
//! contacts reach: the share of pieces' texels whose window (lowest to highest stored contact) spans under a given height
//! round their ground, which a pixel on a steep wall leaves.
//!
//! `cargo run --release -p vd-bins --example structure_price -- WORLD.art x,y,z RUNG PIECES`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading times and prints shares in floats; never the game's path"
)]

use vd_wire::channels::BulkMsg;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let artifact = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    let p: Vec<f64> = args[1]
        .split(',')
        .map(|v| v.parse().expect("a coordinate"))
        .collect();
    let rung: u8 = args[2].parse().expect("a rung");
    let side: i32 = args[3].parse().expect("pieces a side");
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
            water_m: Vec::new(),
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
    let book = rx.book();
    let cache = book.get(realm).expect("the receiver holds the artifact");
    let field = cache
        .rough_at_rung(&lattice, rung)
        .expect("a field at the rung");
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let dir = vd_core::glam::DVec3::new(p[0] / len, p[1] / len, p[2] / len);
    let node = vd_bins::drainage_gates::node_under(&lattice, dir);
    let (face, ni, nj) = lattice.split(node);
    let per = body.ladder().cells_per_edge(rung) as i32 / lattice.edge as i32;
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let (cx, cy) = ((ni * per + per / 2) / edge, (nj * per + per / 2) / edge);
    let records = vd_client::outcrop::RecordBook::default();
    // A first pass fills the record book (the decode is once per world), then the timed pass.
    let pieces: Vec<(i32, i32)> = (0..side)
        .flat_map(|dy| (0..side).map(move |dx| (cx + dx - side / 2, cy + dy - side / 2)))
        .collect();
    for &(x, y) in &pieces {
        let _ = vd_client::outcrop::structure_map(
            &body,
            cache,
            (realm, &records),
            &*field,
            (face, rung, x, y),
        );
    }
    let started = std::time::Instant::now();
    let mut maps = Vec::new();
    for &(x, y) in &pieces {
        maps.extend(vd_client::outcrop::structure_map(
            &body,
            cache,
            (realm, &records),
            &*field,
            (face, rung, x, y),
        ));
    }
    let secs = started.elapsed().as_secs_f64();
    // ★ WHERE A PIXEL READS PAST ITS TEXEL'S WINDOW: each texel's ground (the cell the map read, `outcrop::structure_map`'s
    // rule) against its right and lower neighbours' — the pair's ground step past the texel's own window on that side (its
    // farthest stored contact over or under its ground) leaves the pixels between reading a rock the texel never named.
    let step = vd_client::substance::MATERIAL_STEP;
    let n = vd_client::substance::MATERIAL_TEXELS;
    let cell = |c: i32, t: usize| -> i32 {
        (f64::from(edge) * f64::from(c) + step * (t as f64 - 0.5) - 0.5).round() as i32
    };
    let metres = |w: vd_recipe::Gi| {
        w.raw() as f64 / (vd_terrain::units::STEPS_PER_M << vd_terrain::units::LENGTH_BITS) as f64
    };
    let (mut pairs, mut past, mut contacts_seen) = (0usize, 0usize, 0usize);
    for (m, &(x, y)) in maps.iter().zip(&pieces) {
        let ground = |tx: usize, ty: usize| {
            vd_terrain::artifact::sample_z(&lattice, &*field, face, rung, cell(x, tx), cell(y, ty))
                .map(metres)
        };
        for ty in 0..n {
            for tx in 0..n {
                let Some(g) = ground(tx, ty) else { continue };
                let h = m.h[ty * n + tx];
                let real: Vec<f64> = h
                    .iter()
                    .map(|&c| f64::from(c))
                    .filter(|c| c.abs() < 1.0e8)
                    .collect();
                contacts_seen += real.len();
                let over = real
                    .iter()
                    .copied()
                    .filter(|&c| c > g)
                    .fold(f64::NEG_INFINITY, f64::max);
                let under = real
                    .iter()
                    .copied()
                    .filter(|&c| c <= g)
                    .fold(f64::INFINITY, f64::min);
                for (ax, ay) in [(tx + 1, ty), (tx, ty + 1)] {
                    if ax >= n || ay >= n {
                        continue;
                    }
                    let Some(g2) = ground(ax, ay) else { continue };
                    pairs += 1;
                    // Past the window: the neighbour's ground over the texel's highest stored contact where one stands over
                    // the ground, or under its lowest where one stands under it.
                    let over_past = over.is_finite() && g2 > over;
                    let under_past = under.is_finite() && g2 < under;
                    past += usize::from(over_past || under_past);
                }
            }
        }
    }
    // ★ THE UNITS' GROUND (S4c): the texels whose ground stands in a bracketed, dated formation with two different members —
    // where units can show — and the members met there.
    let (mut capable, mut basement, mut one_member) = (0usize, 0usize, 0usize);
    let mut members: std::collections::BTreeMap<(u32, u32), usize> =
        std::collections::BTreeMap::new();
    let mut thick: Vec<f32> = Vec::new();
    for (m, &(x, y)) in maps.iter().zip(&pieces) {
        for ty in 0..n {
            for tx in 0..n {
                let Some(g) = vd_terrain::artifact::sample_z(
                    &lattice,
                    &*field,
                    face,
                    rung,
                    cell(x, tx),
                    cell(y, ty),
                )
                .map(metres) else {
                    continue;
                };
                let i = ty * n + tx;
                let band = vd_client::outcrop::band_at(m.h[i], g as f32);
                let (a, b, _) = vd_client::outcrop::unpack_band(m.k[i], band);
                let age = if (1..4).contains(&band) {
                    vd_client::outcrop::unpack_age(m.k[i], band)
                } else {
                    0
                };
                *members.entry((a, b)).or_default() += 1;
                if (1..4).contains(&band) {
                    thick.push(m.h[i][band] - m.h[i][band - 1]);
                }
                if age == 0 {
                    basement += 1;
                } else if a == b {
                    one_member += 1;
                } else {
                    capable += 1;
                }
            }
        }
    }
    thick.sort_by(f32::total_cmp);
    if !thick.is_empty() {
        let q = |f: f64| thick[((thick.len() - 1) as f64 * f) as usize];
        println!(
            "the ground's formation, thick 10th / 50th / 90th: {:.0} / {:.0} / {:.0} m",
            q(0.1),
            q(0.5),
            q(0.9)
        );
    }
    println!(
        "the ground's band: {capable} texels a dated formation of two members (units show), {one_member} one member, {basement} \
         undated (basement or past the window); members (coarse, fine) met: {members:?}"
    );
    println!(
        "texel pairs whose ground steps past the texel's stored contacts: {past} of {pairs} ({:.2} %); real contacts a texel {:.2}",
        100.0 * past as f64 / pairs.max(1) as f64,
        contacts_seen as f64 / (maps.len() * n * n).max(1) as f64
    );
    let texels: usize = maps.iter().map(|m| m.h.len()).sum();
    let us = secs * 1e6 / texels.max(1) as f64;
    // Each texel's window: from its lowest stored contact to its highest (a missing contact reads ±1e9: the window is open).
    let mut spans: Vec<f32> = maps
        .iter()
        .flat_map(|m| m.h.iter())
        .map(|h| {
            let known: Vec<f32> = h.iter().copied().filter(|c| c.abs() < 1.0e8).collect();
            match (known.first(), known.last()) {
                (Some(lo), Some(hi)) if known.len() == 4 => hi - lo,
                _ => f32::INFINITY,
            }
        })
        .collect();
    spans.sort_by(f32::total_cmp);
    let q = |f: f64| spans[((spans.len() - 1) as f64 * f) as usize];
    let closed = spans.iter().filter(|s| s.is_finite()).count();
    println!(
        "rung {rung}: {} pieces with a map of {}, {texels} texels in {:.1} ms — {us:.1} µs a texel: {:.2} ms a piece at 18 × 18, \
         {:.1} ms at 64 × 64",
        maps.len(),
        pieces.len(),
        secs * 1e3,
        us * 324.0 / 1e3,
        us * 4096.0 / 1e3
    );
    println!(
        "the four stored contacts' window: {closed} of {} texels hold four contacts; their span 10th / 50th / 90th {:.1} / {:.1} / \
         {:.1} m (a pixel more than about half the span off its texel's ground reads past the window)",
        spans.len(),
        q(0.1),
        q(0.5),
        q(0.9)
    );
}
