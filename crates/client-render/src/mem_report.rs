//! ★ WHAT THE CLIENT'S MEMORY HOLDS (2026-12-13, the orbit film: the client's footprint 17 GB at the login at 20 000 km and 26 GB
//! at the touchdown, with no record — 10 GB of it the GPU's, 8 GB large allocations). Under `VD_MEM_LOG=1`, every ten seconds: the
//! images the main world holds (their count, the bytes kept on the CPU, the GPU's size by their format and mips) and the meshes
//! (their count, the vertex and index bytes kept on the CPU), each by its source — the asset path's first folder for a loaded
//! asset, "made" for one the client built — and the ten largest images. A reading, never a change: off, nothing runs.

use bevy::asset::AssetPath;
use bevy::mesh::Mesh;
use bevy::prelude::*;

/// The switch: `VD_MEM_LOG=1`.
fn on() -> bool {
    std::env::var("VD_MEM_LOG").is_ok_and(|v| v.trim() == "1")
}

pub(crate) struct MemReportPlugin;

impl Plugin for MemReportPlugin {
    fn build(&self, app: &mut App) {
        if on() {
            app.add_systems(Update, report);
        }
    }
}

/// An image's GPU bytes: its layers' texels by the format's block size over every mip.
fn gpu_bytes(image: &Image) -> u64 {
    let d = &image.texture_descriptor;
    let (bw, bh) = d.format.block_dimensions();
    let block = u64::from(d.format.block_copy_size(None).unwrap_or(4));
    let layers = u64::from(d.size.depth_or_array_layers.max(1));
    let mut sum = 0u64;
    for mip in 0..d.mip_level_count.max(1) {
        let w = (d.size.width >> mip).max(1);
        let h = (d.size.height >> mip).max(1);
        sum += u64::from(w.div_ceil(bw)) * u64::from(h.div_ceil(bh)) * block;
    }
    sum * layers
}

/// A loaded asset's source: its path's first two folders ("made" for one the client built).
fn source(path: Option<AssetPath<'_>>) -> String {
    path.map_or_else(
        || "made".to_owned(),
        |p| {
            let s = p.path().to_string_lossy().into_owned();
            s.split('/').take(3).collect::<Vec<_>>().join("/")
        },
    )
}

fn report(
    time: Res<Time>,
    mut last: Local<f64>,
    images: Res<Assets<Image>>,
    meshes: Res<Assets<Mesh>>,
    server: Res<AssetServer>,
    net: Option<Res<crate::Net>>,
) {
    let now = time.elapsed_secs_f64();
    if now - *last < 10.0 {
        return;
    }
    *last = now;
    let mut by: std::collections::BTreeMap<String, (u64, u64, u64)> =
        std::collections::BTreeMap::new();
    let mut largest: Vec<(u64, u64, String, String)> = Vec::new();
    let (mut n, mut cpu, mut gpu) = (0u64, 0u64, 0u64);
    for (id, image) in images.iter() {
        let c = image.data.as_ref().map_or(0, |d| d.len() as u64);
        let g = gpu_bytes(image);
        let src = source(server.get_path(id));
        let e = by.entry(src.clone()).or_default();
        e.0 += 1;
        e.1 += c;
        e.2 += g;
        n += 1;
        cpu += c;
        gpu += g;
        let d = &image.texture_descriptor;
        largest.push((
            g,
            c,
            format!(
                "{}x{}x{} {:?} mips {}",
                d.size.width,
                d.size.height,
                d.size.depth_or_array_layers,
                d.format,
                d.mip_level_count
            ),
            server
                .get_path(id)
                .map_or_else(|| "made".to_owned(), |p| p.to_string()),
        ));
    }
    largest.sort_by_key(|b| std::cmp::Reverse(b.0));
    let mb = |b: u64| b as f64 / 1_048_576.0;
    tracing::info!(
        images = n,
        cpu_mb = mb(cpu),
        gpu_mb = mb(gpu),
        "MEM images (the main world's copies and the GPU's size)"
    );
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by_key(|b| std::cmp::Reverse(b.1.1 + b.1.2));
    for (src, (k, c, g)) in rows.iter().take(12) {
        tracing::info!(source = %src, count = k, cpu_mb = mb(*c), gpu_mb = mb(*g), "MEM images by source");
    }
    for (g, c, shape, path) in largest.iter().take(10) {
        tracing::info!(gpu_mb = mb(*g), cpu_mb = mb(*c), %shape, %path, "MEM a large image");
    }
    // ★ The ground's tiles and the plants the artifact book holds, by realm.
    if let Some(net) = net {
        let snap = net.snapshot.load();
        for (realm, cache) in snap.artifacts().realms() {
            let fine = cache.fine().map_or((0, 0), |b| b.held());
            let finer = cache.finer().map_or((0, 0), |b| b.held());
            // (Each part's bytes too: the standing lists, the planes, the rocks' field.)
            let mut parts = [0usize; 4];
            let (plants, plants_b) = cache.plants().map_or((0usize, 0usize), |book| {
                let bytes = book
                    .values()
                    .map(|t| {
                        let standing = t
                            .standing
                            .as_ref()
                            .map_or(0, |l| l.0.held().1 + l.1.held().1);
                        let plane =
                            |p: &Option<std::sync::Arc<vd_terrain::plants::field::Plane>>| {
                                p.as_ref().map_or(0, |p| {
                                    p.levels.iter().map(Vec::len).sum::<usize>()
                                        * vd_terrain::plants::field::PLANE_BYTES
                                })
                            };
                        let rocks = t.rocks.as_ref().map_or(0, |r| {
                            r.cover.len() + r.kind.len() + r.river.len() + 2 * r.dc_mm.len()
                        });
                        parts[0] += standing;
                        parts[1] += plane(&t.whole);
                        parts[2] += plane(&t.coarse);
                        parts[3] += rocks;
                        standing + plane(&t.whole) + plane(&t.coarse) + rocks
                    })
                    .sum();
                (book.len(), bytes)
            });
            tracing::info!(
                ?realm,
                fine_tiles = fine.0,
                fine_mb = mb(fine.1 as u64),
                finer_tiles = finer.0,
                finer_mb = mb(finer.1 as u64),
                plants_tiles = plants,
                plants_mb = mb(plants_b as u64),
                standing_mb = mb(parts[0] as u64),
                whole_planes_mb = mb(parts[1] as u64),
                coarse_planes_mb = mb(parts[2] as u64),
                rocks_mb = mb(parts[3] as u64),
                "MEM the artifact book (128 m tiles, 16 m tiles, plants)"
            );
        }
    }
    let mut mby: std::collections::BTreeMap<String, (u64, u64)> = std::collections::BTreeMap::new();
    let (mut mn, mut mcpu) = (0u64, 0u64);
    for (id, mesh) in meshes.iter() {
        // (A mesh whose data went to the render world alone holds no copy here: nought.)
        let mut b = 0u64;
        if let Ok(attributes) = mesh.try_attributes() {
            for (_, values) in attributes {
                b += values.get_bytes().len() as u64;
            }
        }
        if let Ok(ix) = mesh.try_indices() {
            b += match ix {
                bevy::mesh::Indices::U16(v) => 2 * v.len() as u64,
                bevy::mesh::Indices::U32(v) => 4 * v.len() as u64,
            };
        }
        let e = mby.entry(source(server.get_path(id))).or_default();
        e.0 += 1;
        e.1 += b;
        mn += 1;
        mcpu += b;
    }
    tracing::info!(
        meshes = mn,
        cpu_mb = mb(mcpu),
        "MEM meshes (the main world's copies)"
    );
    let mut mrows: Vec<_> = mby.into_iter().collect();
    mrows.sort_by_key(|b| std::cmp::Reverse(b.1.1));
    for (src, (k, b)) in mrows.iter().take(8) {
        tracing::info!(source = %src, count = k, cpu_mb = mb(*b), "MEM meshes by source");
    }
}
