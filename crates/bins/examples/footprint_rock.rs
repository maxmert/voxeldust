//! ★ A COARSE TEXEL'S ROCK AGAINST ITS FOOTPRINT'S (the world move's S5b, measured before it is built): the client's structure
//! map holds at each material texel the contacts at the texel's CENTRE, and every pixel of the texel picks its band by its
//! own height against them. This bench samples each texel's footprint 4 × 4 (the rows' own Catmull–Rom ground, a node's
//! fractions) and compares, rung by rung round a stand:
//! - the TRUE rock at each sample (the outcrop rule's contacts at the sample, at the sample's own ground);
//! - the DRAWN rock there (the texel's stored bands at the sample's ground — a pixel standing at that place).
//!
//! It prints the samples' mismatch (half the L1 distance of the two rocks' member shares, averaged) and the texels' AREA
//! mismatch (the same distance between the footprint's mean true rock and its mean drawn rock: what a pixel wider than the
//! bands sees).
//!
//! `cargo run --release -p vd-bins --example footprint_rock -- WORLD.art x,y,z RUNG[,RUNG…] PIECES`

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading prints shares in floats; never the game's path"
)]

use vd_terrain::structure::{
    BlockContacts, LazyRecord, OutcropLaws, PointRock, drawn_basement, drawn_rocks,
};
use vd_terrain::substance::{MATERIALS, Material};
use vd_wire::channels::BulkMsg;

/// One rock as member shares over the materials.
fn shares(coarse: Material, fine: Material, split: f64) -> [f64; MATERIALS] {
    let mut s = [0.0; MATERIALS];
    s[coarse.index()] += split;
    s[fine.index()] += 1.0 - split;
    s
}

fn half_l1(a: &[f64; MATERIALS], b: &[f64; MATERIALS]) -> f64 {
    0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let artifact = vd_bins::artifact_file::read(&args[0]).expect("the world reads");
    let p: Vec<f64> = args[1]
        .split(',')
        .map(|v| v.parse().expect("a coordinate"))
        .collect();
    let rungs: Vec<u8> = args[2]
        .split(',')
        .map(|v| v.parse().expect("a rung"))
        .collect();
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
    let record = LazyRecord::of(&artifact, &lattice).expect("the world holds the record");
    let laws = OutcropLaws::of(&body);
    let records = vd_client::outcrop::RecordBook::default();
    // ★ THE NODE ROCK'S PRICE (S5b): the client's own path — a gather of the node's record round it from the record book, then
    // the fold — timed over the 2 000 land nodes round the stand.
    {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let dir = vd_core::glam::DVec3::new(p[0] / len, p[1] / len, p[2] / len);
        let (face, ni, nj) = lattice.split(vd_bins::drainage_gates::node_under(&lattice, dir));
        let nodes: Vec<u32> = (-22..23)
            .flat_map(|dj| (-22..23).map(move |di| lattice.index(face, ni + di, nj + dj)))
            .collect();
        {
            let started = std::time::Instant::now();
            let field = vd_terrain::structure::NodesField::gather(
                &lattice,
                &nodes.iter().copied().collect(),
                &|f, tx, ty| records.tile(realm, cache, (f, tx, ty)),
            )
            .expect("the record round the nodes");
            let mut blocks = vd_terrain::structure::outcrop::NodeBlocks::default();
            let mut same = 0usize;
            for &n in &nodes {
                let a = vd_terrain::structure::outcrop::node_rock_shares_in(
                    &lattice,
                    &field,
                    &laws,
                    n,
                    8,
                    &mut blocks,
                );
                let b =
                    vd_terrain::structure::outcrop::node_rock_shares(&lattice, &field, &laws, n, 8);
                same += usize::from(a == b);
            }
            println!(
                "the node rock as a piece reads it (one gather, the blocks kept), 8 × 8: {same} of {} the same as alone; {:.0} µs a \
                 node with the check",
                nodes.len(),
                started.elapsed().as_secs_f64() * 1e6 / nodes.len() as f64
            );
            let started = std::time::Instant::now();
            let mut blocks = vd_terrain::structure::outcrop::NodeBlocks::default();
            for &n in &nodes {
                let _ = vd_terrain::structure::outcrop::node_rock_shares_in(
                    &lattice,
                    &field,
                    &laws,
                    n,
                    8,
                    &mut blocks,
                );
            }
            println!(
                "    {:.0} µs a node without it",
                started.elapsed().as_secs_f64() * 1e6 / nodes.len() as f64
            );
        }
        for side in [8u32, 4] {
            let started = std::time::Instant::now();
            let mut got = 0usize;
            for &n in &nodes {
                let field = vd_terrain::structure::NodesField::gather(
                    &lattice,
                    &std::collections::BTreeSet::from([n]),
                    &|f, tx, ty| records.tile(realm, cache, (f, tx, ty)),
                );
                if let Some(field) = field
                    && vd_terrain::structure::outcrop::node_rock_shares(
                        &lattice, &field, &laws, n, side,
                    )
                    .is_some()
                {
                    got += 1;
                }
            }
            println!(
                "the node rock, {side} × {side} samples: {got} of {} nodes, {:.0} µs a node (the record book warm after the first)",
                nodes.len(),
                started.elapsed().as_secs_f64() * 1e6 / nodes.len() as f64
            );
        }
    }
    let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let dir = vd_core::glam::DVec3::new(p[0] / len, p[1] / len, p[2] / len);
    let node = vd_bins::drainage_gates::node_under(&lattice, dir);
    let (face, ni, nj) = lattice.split(node);
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let step = vd_client::substance::MATERIAL_STEP;
    let n = vd_client::substance::MATERIAL_TEXELS;
    let metres = |w: vd_recipe::Gi| {
        w.raw() as f64 / (vd_terrain::units::STEPS_PER_M << vd_terrain::units::LENGTH_BITS) as f64
    };
    let mut blocks: std::collections::BTreeMap<(i64, i64), Option<BlockContacts<'_>>> =
        std::collections::BTreeMap::new();
    let mut node_rocks: std::collections::BTreeMap<u32, Option<vd_terrain::substance::Shares>> =
        std::collections::BTreeMap::new();
    for &rung in &rungs {
        let field = cache
            .rough_at_rung(&lattice, rung)
            .expect("a field at the rung");
        let per = body.ladder().cells_per_edge(rung) as i32 / lattice.edge as i32;
        let (cx, cy) = ((ni * per + per / 2) / edge, (nj * per + per / 2) / edge);
        let pieces: Vec<(i32, i32)> = (0..side)
            .flat_map(|dy| (0..side).map(move |dx| (cx + dx - side / 2, cy + dy - side / 2)))
            .collect();
        // A rung's cells per node, as a fraction of a node: a cell coordinate `c` (a column's index) to the node and its
        // fraction, as `node_and_fraction` does, at a sub-cell position.
        let cells_per_node = f64::from(per);
        let (mut samples, mut sample_err, mut texels, mut area_err, mut wrong_texels) =
            (0usize, 0.0f64, 0usize, 0.0f64, 0usize);
        // ★ AT THE DRAWN HEIGHT: a pixel stands on the rung's own ground (the cell nearest the sample), not the rows'.
        let (mut area_err_drawn, mut wrong_drawn, mut no_map) = (0.0f64, 0usize, 0usize);
        let mut unwritten_texels = 0usize;
        for &(x, y) in &pieces {
            let Some(map) = vd_client::outcrop::structure_map(
                &body,
                cache,
                (realm, &records),
                &*field,
                (face, rung, x, y),
            ) else {
                no_map += 1;
                continue;
            };
            for ty in 0..n {
                for tx in 0..n {
                    let centre = |c: i32, t: usize| {
                        f64::from(edge) * f64::from(c) + step * (t as f64 - 0.5) - 0.5
                    };
                    let (ci, cj) = (centre(x, tx), centre(y, ty));
                    let h = map.h[ty * n + tx];
                    let k = map.k[ty * n + tx];
                    let (mut mean_t, mut mean_d) = ([0.0; MATERIALS], [0.0; MATERIALS]);
                    let mut mean_d2 = [0.0; MATERIALS];
                    // ★ S5b: an unwritten texel draws its four nodes' rock (each the outcrop over its own ground).
                    let unwritten = k[3] & vd_client::outcrop::BANDS_WRITTEN == 0;
                    let mut node_mix = [0.0; MATERIALS];
                    if unwritten {
                        for (w, nd) in vd_client::substance::texel_nodes(
                            &lattice,
                            (face, rung, x, y),
                            (tx, ty),
                        ) {
                            let r = node_rocks.entry(nd).or_insert_with(|| {
                                vd_terrain::structure::outcrop::node_rock_shares(
                                    &lattice,
                                    &record,
                                    &laws,
                                    nd,
                                    vd_terrain::structure::outcrop::NODE_ROCK_SIDE,
                                )
                            });
                            if let Some(r) = r {
                                for m in 0..MATERIALS {
                                    node_mix[m] += w * f64::from(r[m])
                                        / f64::from(vd_terrain::substance::SHARE_ONE);
                                }
                            }
                        }
                        unwritten_texels += 1;
                    }
                    let mut got = 0usize;
                    for b in 0..4 {
                        for a in 0..4 {
                            // The sample's column in the rung's cells, then in nodes from the face's corner.
                            let si = ci + step * ((f64::from(a) + 0.5) / 4.0 - 0.5);
                            let sj = cj + step * ((f64::from(b) + 0.5) / 4.0 - 0.5);
                            let (u, v) = (
                                (si + 0.5) / cells_per_node - 0.5,
                                (sj + 0.5) / cells_per_node - 0.5,
                            );
                            let (bi, bj) = (u.floor() as i64, v.floor() as i64);
                            let frac = |t: f64| {
                                vd_recipe::Gi::new(
                                    ((t - t.floor())
                                        * f64::from(1u32 << vd_recipe::noise::NOISE_BITS))
                                        as i64,
                                )
                            };
                            let block = blocks
                                .entry((bi, bj))
                                .or_insert_with(|| {
                                    BlockContacts::of(&lattice, &record, face, bi, bj)
                                })
                                .as_ref();
                            let Some(block) = block else { continue };
                            let (ta, tb) = (frac(u), frac(v));
                            let Some(contacts) = block.at(&laws, ta, tb) else {
                                continue;
                            };
                            let ground = block.ground(ta, tb);
                            let truth = match contacts.rock(ground) {
                                PointRock::Basement { basalt } => {
                                    let m = drawn_basement(basalt);
                                    shares(m, m, 1.0)
                                }
                                PointRock::Formation(layer) => {
                                    let (c, f, s) = drawn_rocks(&layer);
                                    shares(c, f, f64::from(s) / 255.0)
                                }
                            };
                            let band = vd_client::outcrop::band_at(h, metres(ground) as f32);
                            let (c, f, s) = vd_client::outcrop::unpack_band(k, band);
                            let drawn = shares(
                                Material::ALL[c as usize],
                                Material::ALL[f as usize],
                                f64::from(s),
                            );
                            let at_drawn = vd_terrain::artifact::sample_z(
                                &lattice,
                                &*field,
                                face,
                                rung,
                                si.round() as i32,
                                sj.round() as i32,
                            )
                            .map_or(ground, |z| z);
                            let band2 = vd_client::outcrop::band_at(h, metres(at_drawn) as f32);
                            let (c2, f2, s2) = vd_client::outcrop::unpack_band(k, band2);
                            let drawn2 = if unwritten {
                                node_mix
                            } else {
                                shares(
                                    Material::ALL[c2 as usize],
                                    Material::ALL[f2 as usize],
                                    f64::from(s2),
                                )
                            };
                            for m in 0..MATERIALS {
                                mean_d2[m] += drawn2[m];
                            }
                            sample_err += half_l1(&truth, &drawn);
                            samples += 1;
                            got += 1;
                            for m in 0..MATERIALS {
                                mean_t[m] += truth[m];
                                mean_d[m] += drawn[m];
                            }
                        }
                    }
                    if got > 0 {
                        for m in 0..MATERIALS {
                            mean_t[m] /= got as f64;
                            mean_d[m] /= got as f64;
                            mean_d2[m] /= got as f64;
                        }
                        let e2 = half_l1(&mean_t, &mean_d2);
                        area_err_drawn += e2;
                        wrong_drawn += usize::from(e2 > 0.1);
                        let e = half_l1(&mean_t, &mean_d);
                        area_err += e;
                        wrong_texels += usize::from(e > 0.1);
                        texels += 1;
                    }
                }
            }
        }
        let cell_m = lattice.node_m() / cells_per_node;
        println!(
            "rung {rung} (cell {cell_m:.0} m, texel {:.0} m): {texels} texels, {samples} samples — a sample's rock off by {:.2} % \
             on average; a texel's area mean off by {:.2} %, {wrong_texels} texels ({:.2} %) past 10 %",
            cell_m * step,
            100.0 * sample_err / samples.max(1) as f64,
            100.0 * area_err / texels.max(1) as f64,
            100.0 * wrong_texels as f64 / texels.max(1) as f64
        );
        println!(
            "    at the drawn height: a texel's area mean off by {:.2} %, {wrong_drawn} texels ({:.2} %) past 10 %; {no_map} of {} \
             pieces without a map; {unwritten_texels} texels unwritten (their nodes' rock)",
            100.0 * area_err_drawn / texels.max(1) as f64,
            100.0 * wrong_drawn as f64 / texels.max(1) as f64,
            pieces.len()
        );
    }
}
