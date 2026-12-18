//! ★ THE LOOSE ROCKS WHERE ROCK IS — THE BENCH'S DRAWING (ruling B327; the law `vd_client::rocks`, the design
//! `docs/investigation/2026-11-30/rocks_by_law_design.md`). ★ DRAWN BY DEFAULT (B328, the owner: "Keep this"): the Mountain pack's
//! rocks (`nm/rocks/glb1` with its `rocks.txt`) beside the ground library; `VD_ROCKS=<library folder>` another, `VD_ROCKS=off` a
//! run's control.
//!
//! Round the eye, tiles of [`TILE_CELLS`] rung-0 cells; each cell's clasts by the law (the region's Boolean intensity there,
//! its rock kind's Weibull), the ones past [`d_floor`] drawn — the finer the ground's own rock texture —, each at hashed
//! places (a Boolean field, no lattice), turned at random about the ground's normal, a quarter of its height in the ground
//! ([`EMBED_SHARE`], a NAMED INTERIM), its mesh the variant whose b-axis stands within an octave of its own, scaled to it.
//! Every clast to its 3 px distance (B298's objects), tested on the GPU each frame ([`rock_keep`], `tree_pass.wesl`'s
//! `rock_drawn`); the batches through the trees' pass with no wind.

use bevy::prelude::{
    AssetServer, Assets, Commands, Entity, Local, Mesh, Query, Res, ResMut, StandardMaterial, Vec3,
};
use vd_core::glam::{DMat3, DQuat, DVec3};
use vd_core::pose::RealmId;
use vd_terrain::substance::Context;

use crate::try_trees::{Variant, load, make_parts, tile_sig};

/// The switch: the rocks' library (glTFs, their KTX2 textures and `rocks.txt`).
fn rocks_dir() -> Option<&'static str> {
    static DIR: std::sync::LazyLock<Option<String>> = std::sync::LazyLock::new(|| {
        match std::env::var("VD_ROCKS").ok().as_deref().map(str::trim) {
            Some("off" | "") => None,
            Some(dir) => Some(dir.to_owned()),
            None => std::env::var("VD_GROUND_LIBRARY").ok().and_then(|lib| {
                let dir = std::path::Path::new(&lib).parent()?.join("nm/rocks/glb2");
                dir.join("rocks.txt")
                    .is_file()
                    .then(|| dir.to_string_lossy().into_owned())
            }),
        }
    });
    DIR.as_deref()
}

/// The bench's reach (`VD_ROCKS_REACH_M`; 300 m otherwise — a metre's block to its 3 px), a NAMED bench limit: past it the
/// largest blocks wait for their own far band.
fn reach_m() -> f64 {
    static R: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("VD_ROCKS_REACH_M")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(300.0)
    })
}

/// The bench's held intensity (`VD_ROCKS_LAMBDA`), read once.
fn lambda_held() -> Option<f64> {
    static L: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *L.get_or_init(|| {
        std::env::var("VD_ROCKS_LAMBDA")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// The bench's held rock kind (`VD_ROCKS_KIND`), read once.
fn kind_held() -> Option<u8> {
    static K: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("VD_ROCKS_KIND")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// A tile's side, rung-0 cells.
const TILE_CELLS: i32 = 32;
/// ★ THE ROCKS' BAND (B298's objects to 3 px; the trees' handover share) — the same numbers as `tree_pass.wesl`'s.
const PX_PER_D_OVER_D: f64 = 869.1;
const LAST_PX: f64 = 3.0;
const BAND_FROM: f64 = 0.4;
const LEVEL_PX: f64 = 24.0;
/// ★ The coarsest level under these pixels (B396; the shader's `ROCK_LEVEL2_PX`, a test holds them equal).
const LEVEL2_PX: f64 = 8.0;
/// How far a tile's rank cut looks ahead, and how far the eye moves before its batches are cut again, metres.
const RANK_MARGIN_M: f64 = 32.0;
/// ★ The rocks tiles regrouped a frame at most, the nearest first (B395: the touchdown's freezes).
const REGROUP_TILES_A_FRAME: usize = 24;
const BATCH_MARGIN_M: f64 = 6.0;
/// ★ The share of a clast's height under the ground (a NAMED INTERIM: no law for a resting clast's embedding was read).
const EMBED_SHARE: f64 = 0.25;

/// ★ A clast `size` metres across kept at `d` metres: `1 − smoothstep(d₀, d₁)`, d₁ its 3 px distance.
pub(crate) fn rock_keep(d: f64, size: f64) -> f64 {
    let d1 = PX_PER_D_OVER_D * size / LAST_PX;
    let d0 = BAND_FROM * d1;
    let t = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// One variant: its b-axis, its own height and its bottom (`rocks.txt`), metres, ★ and its texture's mean albedo in linear light
/// (B328: the instance's tint is its kind's law colour over it; one where none is measured).
#[derive(Clone, Copy, Debug)]
struct Info {
    b_m: f64,
    height_m: f64,
    bottom_m: f64,
    mean: [f64; 3],
}

fn table(dir: &str) -> std::collections::BTreeMap<String, Info> {
    std::fs::read_to_string(format!("{dir}/rocks.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let num = |i: usize| w.get(i).and_then(|v| v.parse::<f64>().ok());
            let info = Info {
                b_m: num(1)?,
                height_m: num(2)?,
                bottom_m: num(3)?,
                mean: [num(4), num(5), num(6)].map(|m| m.filter(|v| *v > 0.0).unwrap_or(f64::NAN)),
            };
            let name = (*w.first()?).to_owned();
            (info.b_m > 0.0).then_some((name, info))
        })
        .collect()
}

/// ★ The least clast drawn: the smallest variant's b-axis an octave's half under it (the finer clasts the ground's texture).
fn d_floor(infos: &[Info]) -> f64 {
    infos.iter().map(|i| i.b_m).fold(f64::INFINITY, f64::min) / std::f64::consts::SQRT_2
}

/// The variants for a clast `d` across: b-axes within an octave round it, else the nearest.
fn eligible(infos: &[Info], d: f64) -> Vec<usize> {
    let near: Vec<usize> = (0..infos.len())
        .filter(|&k| (infos[k].b_m / d).ln().abs() <= std::f64::consts::LN_2 / 2.0)
        .collect();
    if !near.is_empty() {
        return near;
    }
    (0..infos.len())
        .min_by(|&a, &b| {
            (infos[a].b_m / d)
                .ln()
                .abs()
                .total_cmp(&(infos[b].b_m / d).ln().abs())
        })
        .into_iter()
        .collect()
}

fn mix(words: [u64; 4]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ 0x524F_434Bu64;
    for w in words {
        h ^= w
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
    }
    h
}

fn unit(h: u64) -> f64 {
    ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn poisson(mean: f64, u: f64) -> u32 {
    let (mut k, mut p) = (0u32, (-mean).exp());
    let mut c = p;
    while u > c && k < 10_000 {
        k += 1;
        p *= mean / f64::from(k);
        c += p;
    }
    k
}

/// A placed clast.
#[derive(Clone, Copy, Debug)]
struct Clast {
    pos: DVec3,
    turn: DQuat,
    variant: u16,
    scale: f32,
    keep: f32,
    size_m: f32,
    dither: f32,
    /// ★ Its tint (B328): its kind's law colour over its mesh's mean.
    tint: [f32; 3],
}

type TileId = (u8, i32, i32);

/// One clast's draws, as either reader gives them: its b-axis, its place in its rung-0 cell, its rank, its pick among the meshes,
/// its turn as a share of a whole one, its dither, whether in the cell's channel, its kind and the ground's slope under it
/// (metres a metre along the face's two axes).
struct Draws {
    size: f64,
    at: (f64, f64),
    rank: f64,
    pick: f64,
    turn: f64,
    dither: f64,
    channel: bool,
    kind: u8,
    slope: (f64, f64),
}

/// ★ ONE CLAST PLACED on the drawn ground (`None` where its rank leaves it past its band — `complete` cleared —, in a river's water
/// or off dry ground).
#[allow(clippy::too_many_arguments)]
fn place(
    (body, cache): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
    ),
    infos: &[Info],
    (cu, cv): (f64, f64),
    (eu, ev): (DVec3, DVec3),
    dir_at: &dyn Fn(f64, f64) -> DVec3,
    (eye, sea): (DVec3, f64),
    d: Draws,
    complete: &mut bool,
) -> Option<Clast> {
    let cells_rung0 = body.ladder().cells_per_edge(0);
    let up = dir_at(cu + d.at.0, cv + d.at.1);
    if d.rank
        >= rock_keep(
            ((up * eye.length() - eye).length() - RANK_MARGIN_M).max(0.0),
            d.size,
        )
    {
        *complete = false;
        return None;
    }
    let ground = vd_client::chunks::drawn_between_m(body, Some(cache), up.to_array())?;
    // ★ B344: a hillslope's rock never stands in a river's own water; a channel's boulders are the river's own (Lamb's
    // competence, B330) and stay in its bed.
    if !d.channel && vd_client::ecotone::in_river(cache, up.to_array(), cells_rung0) {
        return None;
    }
    match vd_client::ecotone::dry_at(cache, up.to_array(), cells_rung0) {
        Some(dry) if dry < 0.5 => return None,
        Some(_) => {}
        None if ground <= sea => return None,
        None => {}
    }
    let pick = eligible(infos, d.size);
    let v = pick[((d.pick * pick.len() as f64) as usize).min(pick.len() - 1)];
    let scale = d.size / infos[v].b_m;
    let (tu, tv) = (eu.normalize(), ev.normalize());
    let normal = (up - tu * d.slope.0 - tv * d.slope.1).normalize();
    let east = (tu - normal * tu.dot(normal)).normalize();
    let north = normal.cross(east);
    let angle = d.turn * std::f64::consts::TAU;
    let x = east * angle.cos() + north * angle.sin();
    let sink = infos[v].bottom_m * scale + EMBED_SHARE * infos[v].height_m * scale;
    Some(Clast {
        pos: up * ground - normal * sink,
        turn: DQuat::from_mat3(&DMat3::from_cols(x, normal, x.cross(normal))),
        variant: v as u16,
        scale: scale as f32,
        keep: d.rank as f32,
        size_m: d.size as f32,
        dither: d.dither as f32,
        tint: {
            let law = vd_client::substance::LAW_COLOUR[usize::from(d.kind)];
            let m = infos[v].mean;
            [0, 1, 2].map(|c| {
                if m[c].is_finite() {
                    (law[c] / m[c]) as f32
                } else {
                    1.0
                }
            })
        },
    })
}

/// ★ The finest level's ground's slope at its cell `(x, y)` (metres a metre along the face's two axes, central over its four
/// neighbours, `cell_m` a cell), nought where a neighbour is not held.
fn slope_at(
    book: &vd_terrain::fine::read::FineBook,
    face: vd_seed::bend::Face,
    (x, y): (i64, i64),
    cell_m: f64,
) -> (f64, f64) {
    let z = |x: i64, y: i64| book.sample_at(face, 0, x, y).map(|s| f64::from(s) / 4.0);
    match (z(x + 1, y), z(x - 1, y), z(x, y + 1), z(x, y - 1)) {
        (Some(e), Some(w), Some(n), Some(s)) => {
            ((e - w) / (2.0 * cell_m), (n - s) / (2.0 * cell_m))
        }
        _ => (0.0, 0.0),
    }
}

/// ★ A TILE'S CLASTS: where the shard's rock field is held round a cell (B389, `vd_terrain::plants::rocks`), the cell's clasts by
/// the generator's one code ([`vd_terrain::plants::rocks::cell_clasts`]) — the very rocks the shard holds —; elsewhere today's law
/// ([`vd_client::rocks`], the client's own field) until the field comes.
fn tile_clasts(
    realm: RealmId,
    (body, cache, words): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
        vd_terrain::substance::SubstanceWords,
    ),
    (face, ti, tj): TileId,
    infos: &[Info],
    eye: DVec3,
) -> Option<(Vec<Clast>, bool, f64)> {
    use vd_terrain::gf::Gf;
    let face_id = vd_seed::bend::Face::from_index(face)?;
    let lattice = body.macro_lattice()?;
    let mut field = vd_client::ecotone::Field::new(body, cache, realm, &lattice, words)?;
    let tiles = cache.tiles();
    let ctx = Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: cache.head.sea_m,
        words,
    };
    let book = cache.finer()?;
    let cell = f64::from(1u32 << book.level().rung());
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let radius = body.radius_m();
    let sea = radius + f64::from(cache.head.sea_m);
    let dir_at = |cu: f64, cv: f64| {
        DVec3::from_array(vd_seed::bend::direction(
            face_id,
            cu / n0 * 2.0 - 1.0,
            cv / n0 * 2.0 - 1.0,
        ))
    };
    let floor = d_floor(infos);
    // ★ The shard's fields, as one ground.
    let plants = cache.plants();
    let get = |tx: i32, ty: i32| {
        plants
            .and_then(|b| {
                b.get(&vd_terrain::fine::l1::TileKey {
                    face: face_id,
                    tx,
                    ty,
                })
            })
            .and_then(|t| t.rocks.as_deref())
    };
    let shipped = vd_terrain::plants::rocks::RockFields {
        side: book.side() as i64,
        cell0: cell as i64,
        face: face_id,
        get: &get,
    };
    // (The regions kept by the artifact's digest: one world's.)
    let realm_word = cache.head.digest[0];
    let mut regions: std::collections::BTreeMap<
        (i64, i64),
        std::sync::Arc<vd_client::rocks::Region>,
    > = std::collections::BTreeMap::new();
    let (i0, j0) = (ti * TILE_CELLS, tj * TILE_CELLS);
    let r = vd_client::rocks::REGION_CELLS as f64;
    let mut out = Vec::new();
    let mut complete = true;
    let mut talus = 0.0;
    for j in 0..TILE_CELLS {
        for i in 0..TILE_CELLS {
            let (cu, cv) = (f64::from(i0 + i), f64::from(j0 + j));
            let corners = [dir_at(cu, cv), dir_at(cu + 1.0, cv), dir_at(cu, cv + 1.0)];
            let (eu, ev) = (
                (corners[1] - corners[0]) * radius,
                (corners[2] - corners[0]) * radius,
            );
            let area = eu.cross(ev).length();
            let (fx, fy) = ((cu + 0.5) / cell, (cv + 0.5) / cell);
            let place_one = |d: Draws, complete: &mut bool| {
                place(
                    (body, cache),
                    infos,
                    (cu, cv),
                    (eu, ev),
                    &dir_at,
                    (eye, sea),
                    d,
                    complete,
                )
            };
            // ★ THE SHARD'S FIELD: the generator's clasts of this cell (B389).
            if let Some((cover, kind, river, dc)) =
                shipped.at((i64::from(i0 + i), i64::from(j0 + j)))
            {
                let slope = slope_at(
                    book,
                    face_id,
                    (fx.floor() as i64, fy.floor() as i64),
                    eu.length() * cell,
                );
                for c in vd_terrain::plants::rocks::cell_clasts(
                    (face, i64::from(i0 + i), i64::from(j0 + j)),
                    Gf::from_f64(area),
                    (cover, kind, river, dc),
                    Gf::from_f64(floor),
                ) {
                    let d = Draws {
                        size: c.size_m.to_f64(),
                        at: (c.at.0.to_f64(), c.at.1.to_f64()),
                        rank: c.rank.to_f64(),
                        pick: c.pick.to_f64(),
                        turn: c.turn.to_f64(),
                        dither: c.dither.to_f64(),
                        channel: c.channel,
                        kind: c.kind,
                        slope,
                    };
                    out.extend(place_one(d, &mut complete));
                }
                continue;
            }
            // Today's law where the field has not come: the cell's place on the finest level and its region.
            let (rx, ry) = ((fx / r).floor() as i64, (fy / r).floor() as i64);
            let region = match regions.get(&(rx, ry)) {
                Some(g) => std::sync::Arc::clone(g),
                None => {
                    let g = vd_client::rocks::region(
                        &mut field,
                        &ctx,
                        body,
                        realm_word,
                        face_id,
                        (rx, ry),
                    )?;
                    regions.insert((rx, ry), std::sync::Arc::clone(&g));
                    talus = g.talus;
                    g
                }
            };
            let (lam, kind, slope, (river, dc)) = region.at(fx - rx as f64 * r, fy - ry as f64 * r);
            // (A bench's check of the drawing alone, `VD_ROCKS_LAMBDA=<Λ>`: that intensity on every cell, never a default.)
            let lam = lambda_held().unwrap_or(lam);
            if lam <= 1.0e-4 {
                continue;
            }
            // (A bench's check, `VD_ROCKS_KIND=<0–4>`: one rock kind's clasts everywhere, never a default.)
            let kind = kind_held().unwrap_or(kind);
            let clasts = vd_client::rocks::Clasts::of(usize::from(kind));
            let words = [
                u64::from(face),
                (i0 + i) as u32 as u64,
                (j0 + j) as u32 as u64,
            ];
            // ★ THE SURFACE SHOWS ITS TOP LAYER (`c/E[A]` a square metre) and A CHANNEL KEEPS ONLY WHAT ITS FLOW CANNOT MOVE.
            let cover = area * (1.0 - (-lam).exp()) / clasts.mean_area_m2();
            let in_channel = floor.max(dc);
            let n_hill = poisson(
                cover * (1.0 - river) * clasts.above(floor),
                unit(mix([words[0], words[1], words[2], 0])),
            );
            let n_channel = poisson(
                cover * river * clasts.above(in_channel),
                unit(mix([words[0], words[1], words[2], 1 << 40])),
            );
            for k in 1..=n_hill + n_channel {
                let rr = |s: u64| unit(mix([words[0], words[1], words[2], u64::from(k) * 8 + s]));
                let channel = k > n_hill;
                let d = Draws {
                    size: clasts.sample_above(if channel { in_channel } else { floor }, rr(3)),
                    at: (rr(1), rr(2)),
                    rank: rr(5),
                    pick: rr(4),
                    turn: rr(6),
                    dither: rr(7),
                    channel,
                    kind,
                    slope,
                };
                out.extend(place_one(d, &mut complete));
            }
        }
    }
    Some((out, complete, talus))
}

/// ★ Whether the shard's rock field is held for the 16 m tiles round the direction `d` (the 3 × 3 a rocks tile can read), as a
/// word for the tile's fingerprint: a field's arrival makes the tile's clasts again from it.
fn rocks_word(cache: &vd_client::artifact_book::ArtifactCache, d: DVec3) -> u64 {
    let (Some(book), Some(plants)) = (cache.finer(), cache.plants()) else {
        return 0;
    };
    let d = d.normalize().to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let n = i64::from(book.edge_cells());
    let side = book.side() as i64;
    let at = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * n as f64).floor() as i64;
    let (tx, ty) = (at(t).div_euclid(side), at(s).div_euclid(side));
    let mut w = 0u64;
    for (b, (dy, dx)) in (-1i64..=1)
        .flat_map(|dy| (-1i64..=1).map(move |dx| (dy, dx)))
        .enumerate()
    {
        let key = vd_terrain::fine::l1::TileKey {
            face,
            tx: (tx + dx) as i32,
            ty: (ty + dy) as i32,
        };
        if plants.get(&key).is_some_and(|p| p.rocks.is_some()) {
            w |= 1 << (40 + b);
        }
    }
    w
}

/// A tile's clasts asked of the worker.
struct Job {
    generation: u64,
    realm: RealmId,
    body: std::sync::Arc<vd_terrain::BodyDefinition>,
    cache: std::sync::Arc<vd_client::artifact_book::ArtifactCache>,
    words: vd_terrain::substance::SubstanceWords,
    tile: TileId,
    sig: u64,
    infos: std::sync::Arc<Vec<Info>>,
    eye: DVec3,
}

type Made = (u64, TileId, u64, DVec3, Option<(Vec<Clast>, bool, f64)>);

struct Worker {
    jobs: std::sync::Mutex<std::collections::VecDeque<Job>>,
    wake: std::sync::Condvar,
    made: std::sync::Mutex<Vec<Made>>,
}

/// The rocks' worker threads.
const ROCK_WORKERS: usize = 2;

fn worker() -> &'static Worker {
    static W: std::sync::OnceLock<&'static Worker> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let w: &'static Worker = Box::leak(Box::new(Worker {
            jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
            wake: std::sync::Condvar::new(),
            made: std::sync::Mutex::new(Vec::new()),
        }));
        for k in 0..ROCK_WORKERS {
            let spawned = std::thread::Builder::new()
                .name(format!("vd-rocks-{k}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let mut q = w
                                .jobs
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            loop {
                                if let Some(j) = q.pop_front() {
                                    break j;
                                }
                                q = w
                                    .wake
                                    .wait(q)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        };
                        let clasts = tile_clasts(
                            job.realm,
                            (&job.body, &job.cache, job.words),
                            job.tile,
                            &job.infos,
                            job.eye,
                        );
                        w.made
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push((job.generation, job.tile, job.sig, job.eye, clasts));
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "B327: the rocks' worker did not start");
            }
        }
        w
    })
}

struct TileState {
    clasts: Vec<Clast>,
    sig: u64,
    eye: DVec3,
    complete: bool,
    anchor: DVec3,
    frame: u64,
    grouped: Option<DVec3>,
    batches: Vec<Entity>,
    batched: usize,
    /// ★ The ramp's clock when it was first made (2026-12-12, `try_trees::tile_fade`): its clasts fade in from it; a tile made
    /// again keeps its first.
    shown_at: Option<u32>,
}

#[derive(Default)]
pub(crate) struct RockState {
    variants: Vec<Variant>,
    infos: Option<std::sync::Arc<Vec<Info>>>,
    realm: Option<RealmId>,
    generation: u64,
    tiles: std::collections::BTreeMap<TileId, TileState>,
    asked: std::collections::BTreeMap<TileId, u64>,
    reach: std::collections::BTreeMap<bevy::asset::AssetId<Mesh>, f32>,
    frames: u64,
    talus: f64,
    /// ★ Each variant's mesh box (its finest level, its own frame) and the rocks last handed to the snow's floor (B407).
    boxes: Vec<Option<([f32; 3], [f32; 3])>>,
    floor_sig: u64,
}

/// The rocks handed to the snow's floor: within its window's half diagonal and a margin, m.
const FLOOR_ROCKS_M: f64 = 100.0;

fn tile_of(body: &vd_terrain::BodyDefinition, d: DVec3) -> (TileId, i32) {
    let n0 = body.ladder().cells_per_edge(0);
    let d = d.normalize().to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let at = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(n0)).floor() as i32;
    let n_tiles = (n0 as i32).div_euclid(TILE_CELLS);
    (
        (
            face.index(),
            at(t).div_euclid(TILE_CELLS).clamp(0, n_tiles - 1),
            at(s).div_euclid(TILE_CELLS).clamp(0, n_tiles - 1),
        ),
        n_tiles,
    )
}

fn tile_centre(body: &vd_terrain::BodyDefinition, (face, ti, tj): TileId) -> Option<DVec3> {
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let f = vd_seed::bend::Face::from_index(face)?;
    let c = |t: i32| (f64::from(t * TILE_CELLS) + f64::from(TILE_CELLS) / 2.0) / n0 * 2.0 - 1.0;
    Some(DVec3::from_array(vd_seed::bend::direction(f, c(ti), c(tj))))
}

/// ★ THE ROCKS: load the variants, ask the worker for the tiles round the eye, batch each tile's clasts in its own frame.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn place_rocks(
    terrain: Res<crate::terrain::Terrain>,
    asset_server: Res<AssetServer>,
    gltfs: Res<Assets<bevy::gltf::Gltf>>,
    gltf_meshes: Res<Assets<bevy::gltf::GltfMesh>>,
    gltf_materials: Res<Assets<bevy::gltf::GltfMaterial>>,
    meshes: Res<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut state: Local<RockState>,
    mut commands: Commands,
    mut batches: Query<&mut crate::tree_pass::TreeBatch>,
) {
    let Some(dir) = rocks_dir() else {
        return;
    };
    if state.variants.is_empty() {
        load(dir, &asset_server, &mut state.variants);
    }
    make_parts(
        (&gltfs, &gltf_meshes, &gltf_materials, &meshes),
        &mut materials,
        &mut state.variants,
    );
    if state.variants.is_empty()
        || state
            .variants
            .iter()
            .any(|v| v.parts.iter().any(Option::is_none))
    {
        return;
    }
    if state.infos.is_none() {
        let t = table(dir);
        let infos: Vec<Info> = state
            .variants
            .iter()
            .filter_map(|v| t.get(&v.name).copied())
            .collect();
        if infos.len() != state.variants.len() {
            tracing::warn!(
                variants = state.variants.len(),
                rows = t.len(),
                "B327: a rock without its row"
            );
            return;
        }
        tracing::info!(variants = infos.len(), "B327: the rocks' library");
        state.infos = Some(std::sync::Arc::new(infos));
    }
    let Some(infos) = state.infos.clone() else {
        return;
    };
    let Some((realm, centre, facing)) =
        terrain.drawn_placements().find(|(realm, centre, facing)| {
            terrain.lane.body(*realm).is_some_and(|b| {
                (facing.inverse() * -*centre).length() - b.radius_m()
                    < crate::try_trees::EYE_OVER_RADIUS_M
            })
        })
    else {
        return;
    };
    let eye = facing.inverse() * -centre;
    let (Some(body), Some(cache)) = (terrain.lane.body(realm), terrain.lane.artifact(realm)) else {
        return;
    };
    let Some(words) = terrain.lane.parents().details().nodes().words(realm) else {
        return;
    };
    let state = &mut *state;
    if state.realm != Some(realm) {
        for t in state.tiles.values() {
            for &e in &t.batches {
                commands.entity(e).despawn();
            }
        }
        state.tiles.clear();
        state.asked.clear();
        state.realm = Some(realm);
        state.generation += 1;
    }
    state.frames += 1;
    let reach = reach_m();
    let ground = vd_client::chunks::drawn_field_m(body, Some(cache), eye.normalize().to_array(), 0)
        .unwrap_or(body.radius_m());
    let over = (eye.length() - ground).max(0.0);
    let mut wanted = std::collections::BTreeSet::new();
    let mut order: Vec<(f64, TileId)> = Vec::new();
    if over < reach {
        let (home, n_tiles) = tile_of(body, eye);
        let span = (reach / f64::from(TILE_CELLS)).ceil() as i32 + 1;
        for dj in -span..=span {
            for di in -span..=span {
                let t = (home.0, home.1 + di, home.2 + dj);
                if t.1 < 0 || t.2 < 0 || t.1 >= n_tiles || t.2 >= n_tiles {
                    continue;
                }
                if let Some(c) = tile_centre(body, t) {
                    let d = (c * ground - eye).length();
                    if d < reach + f64::from(TILE_CELLS) * 0.75 {
                        wanted.insert(t);
                        order.push((d, t));
                    }
                }
            }
        }
    }
    {
        let w = worker();
        let mut q = w
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.retain(|j| j.generation == state.generation && wanted.contains(&j.tile));
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, t) in &order {
            let Some(c) = tile_centre(body, t) else {
                continue;
            };
            let sig = tile_sig(cache, c) ^ rocks_word(cache, c);
            let held = state.tiles.get(&t).is_some_and(|s| {
                s.sig == sig && (s.complete || s.eye.distance(eye) < RANK_MARGIN_M / 2.0)
            });
            if held || state.asked.get(&t) == Some(&sig) {
                continue;
            }
            state.asked.insert(t, sig);
            q.push_back(Job {
                generation: state.generation,
                realm,
                body: std::sync::Arc::clone(body),
                cache: std::sync::Arc::clone(cache),
                words,
                tile: t,
                sig,
                infos: std::sync::Arc::clone(&infos),
                eye,
            });
        }
        w.wake.notify_all();
    }
    let made: Vec<Made> = std::mem::take(
        &mut *worker()
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for (generation, tile, sig, cut_eye, clasts) in made {
        if generation != state.generation {
            continue;
        }
        state.asked.remove(&tile);
        let Some((clasts, complete, talus)) = clasts else {
            continue;
        };
        state.talus = talus;
        let anchor = tile_centre(body, tile).unwrap_or(DVec3::Z) * ground;
        let shown_at = state
            .tiles
            .get(&tile)
            .map_or(Some(terrain.frame_ticks), |old| old.shown_at);
        let frame = (1u64 << 62)
            ^ (state.generation << 48)
            ^ (u64::from(tile.0) << 40)
            ^ ((tile.1 as u32 as u64) << 20)
            ^ (tile.2 as u32 as u64 & 0xF_FFFF);
        if let Some(old) = state.tiles.insert(
            tile,
            TileState {
                clasts,
                sig,
                eye: cut_eye,
                complete,
                anchor,
                frame,
                grouped: None,
                batches: Vec::new(),
                batched: 0,
                shown_at,
            },
        ) {
            for e in old.batches {
                commands.entity(e).despawn();
            }
        }
    }
    let gone: Vec<TileId> = state
        .tiles
        .keys()
        .filter(|t| !wanted.contains(t))
        .copied()
        .collect();
    for t in gone {
        if let Some(s) = state.tiles.remove(&t) {
            for e in s.batches {
                commands.entity(e).despawn();
            }
        }
    }
    let variants = &state.variants;
    // ★ THE REGROUPING'S BUDGET (B395, MEASURED: desc30, desc31 and desc33 froze 3.4–7.1 s at the touchdown with every rocks tile
    // regrouped each frame — the eye moving ~3 m a frame — and their batches despawned and spawned again): at most
    // [`REGROUP_TILES_A_FRAME`] tiles a frame, the nearest first; the rest keep their batches (cut with a margin) a few frames more.
    let mut due: Vec<(f64, TileId)> = state
        .tiles
        .iter()
        .filter(|(_, t)| {
            t.grouped
                .is_none_or(|g| g.distance(eye) >= BATCH_MARGIN_M / 2.0)
        })
        .map(|(id, t)| ((t.anchor - eye).length(), *id))
        .collect();
    due.sort_by(|a, b| a.0.total_cmp(&b.0));
    let due: std::collections::BTreeSet<TileId> = due
        .into_iter()
        .take(REGROUP_TILES_A_FRAME)
        .map(|(_, id)| id)
        .collect();
    for (id, tile) in state.tiles.iter_mut() {
        if !due.contains(id) {
            continue;
        }
        tile.grouped = Some(eye);
        for e in tile.batches.drain(..) {
            commands.entity(e).despawn();
        }
        let mut groups: std::collections::BTreeMap<
            (usize, usize, usize),
            Vec<crate::tree_pass::TreeInstance>,
        > = std::collections::BTreeMap::new();
        for c in &tile.clasts {
            let size = f64::from(c.size_m);
            let d = (c.pos - eye).length();
            if f64::from(c.keep) >= rock_keep((d - BATCH_MARGIN_M).max(0.0), size) {
                continue;
            }
            let v = usize::from(c.variant);
            // ★ ALL THE PACK'S LEVELS BY THE CLAST'S PIXELS (B396: the third level, a tenth of the first's triangles, was never
            // drawn — the landing's GPU cost): the first to `LEVEL_PX`, the second to `LEVEL2_PX`, the third under it.
            let levels = variants[v].parts.len().min(3);
            let foot = (c.pos - tile.anchor).as_vec3();
            let turn = c.turn.as_quat();
            let s01 = PX_PER_D_OVER_D * size / LEVEL_PX;
            let s12 = PX_PER_D_OVER_D * size / LEVEL2_PX;
            let (lo, hi) = (d - BATCH_MARGIN_M, d + BATCH_MARGIN_M);
            for lod in 0..levels {
                // (Each level's band with the jitter's and the margin's room; its code for the shader's test.)
                let (wanted, code) = match (levels, lod) {
                    (1, _) => (true, 3.0),
                    (2, 0) => (lo < 1.1 * s01, 0.0),
                    (2, _) => (hi > 0.9 * s01, 4.0),
                    (_, 0) => (lo < 1.1 * s01, 0.0),
                    (_, 1) => (hi > 0.9 * s01 && lo < 1.1 * s12, 1.0),
                    _ => (hi > 0.9 * s12, 2.0),
                };
                if !wanted {
                    continue;
                }
                let word = c.keep.min(0.9999) + 2.0 * code;
                for i in 0..variants[v].parts[lod].as_ref().map_or(0, Vec::len) {
                    groups
                        .entry((v, lod, i))
                        .or_default()
                        .push(crate::tree_pass::TreeInstance {
                            foot_scale: [foot.x, foot.y, foot.z, c.scale],
                            turn: [turn.x, turn.y, turn.z, turn.w],
                            stretch: [1.0, c.dither.min(0.996), 0.0, word],
                            sway: [c.tint[0], c.tint[1], c.size_m, c.tint[2]],
                        });
                }
            }
        }
        tile.batched = groups.values().map(Vec::len).sum();
        for ((v, lod, i), instances) in groups {
            let Some((mesh, material)) = variants[v].parts[lod]
                .as_ref()
                .and_then(|p| p.get(i))
                .cloned()
            else {
                continue;
            };
            let Some(m) = materials.get(&material) else {
                continue;
            };
            let Some(base) = m.base_color_texture.clone() else {
                continue;
            };
            let look = crate::tree_pass::TreeLook {
                base,
                normal: m.normal_map_texture.clone(),
                orm: m.metallic_roughness_texture.clone(),
                cutout: false,
                double_sided: false,
                grass: false,
                rock: true,
                passes_light: false,
                impostor: false,
                far: false,
                gpu: None,
            };
            let r = *state.reach.entry(mesh.id()).or_insert_with(|| {
                match meshes
                    .get(&mesh)
                    .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
                {
                    Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p
                        .iter()
                        .map(|v| Vec3::from(*v).length())
                        .fold(0.0, f32::max),
                    _ => 2.0,
                }
            });
            let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for t in &instances {
                let f = Vec3::new(t.foot_scale[0], t.foot_scale[1], t.foot_scale[2]);
                let reach = r * t.foot_scale[3];
                lo = lo.min(f - Vec3::splat(reach));
                hi = hi.max(f + Vec3::splat(reach));
            }
            let o = centre + facing * tile.anchor;
            let size_max_m = instances.iter().map(|t| t.sway[2]).fold(0.0f32, f32::max);
            let e = commands
                .spawn(crate::tree_pass::TreeBatch {
                    mesh,
                    look,
                    instances: instances.into(),
                    origin: Vec3::new(o.x as f32, o.y as f32, o.z as f32),
                    facing: facing.as_quat(),
                    frame: tile.frame,
                    bounds: (lo, hi),
                    up: (facing * tile.anchor.normalize()).as_vec3(),
                    wind: bevy::math::Vec4::ZERO,
                    season: bevy::math::Vec2::ZERO,
                    gust: [bevy::math::Vec4::ZERO; 4],
                    reach_m: 0.0,
                    size_max_m,
                    own: None,
                    fade: crate::try_trees::tile_fade(tile.shown_at, terrain.frame_ticks),
                })
                .id();
            tile.batches.push(e);
        }
    }
    // ★ THE ROCKS ON THE SNOW'S FLOOR (ruling B407, `snow_floor`): each clast near the eye with its mesh's box, handed over
    // when the set changes.
    if state.boxes.len() != state.variants.len() {
        state.boxes = state
            .variants
            .iter()
            .map(|v| {
                let parts = v.parts.first()?.as_ref()?;
                let mut lo = Vec3::splat(f32::INFINITY);
                let mut hi = Vec3::splat(f32::NEG_INFINITY);
                for (mesh, _) in parts {
                    if let Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) =
                        meshes.get(mesh)?.attribute(Mesh::ATTRIBUTE_POSITION)
                    {
                        for q in p {
                            lo = lo.min(Vec3::from_array(*q));
                            hi = hi.max(Vec3::from_array(*q));
                        }
                    }
                }
                lo.is_finite().then_some((lo.to_array(), hi.to_array()))
            })
            .collect();
    }
    {
        let near: Vec<crate::snow_floor::RockStamp> = state
            .tiles
            .values()
            .flat_map(|t| t.clasts.iter())
            .filter(|c| c.pos.distance(eye) < FLOOR_ROCKS_M)
            .filter_map(|c| {
                let (lo, hi) = (*state.boxes.get(usize::from(c.variant))?)?;
                Some(crate::snow_floor::RockStamp { pos: c.pos, turn: c.turn, scale: f64::from(c.scale), lo, hi })
            })
            .collect();
        let sig = near.iter().fold(near.len() as u64, |h, r| {
            h.rotate_left(7) ^ (r.pos.x * 64.0) as i64 as u64 ^ ((r.pos.y * 64.0) as i64 as u64).rotate_left(21)
        });
        if sig != state.floor_sig {
            state.floor_sig = sig;
            let mut held = crate::snow_floor::ROCKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            *held = (held.0 + 1, near);
        }
    }
    for tile in state.tiles.values() {
        let o = centre + facing * tile.anchor;
        let origin = Vec3::new(o.x as f32, o.y as f32, o.z as f32);
        let up = (facing * tile.anchor.normalize()).as_vec3();
        let fade = crate::try_trees::tile_fade(tile.shown_at, terrain.frame_ticks);
        for &e in &tile.batches {
            if let Ok(mut b) = batches.get_mut(e) {
                b.origin = origin;
                b.facing = facing.as_quat();
                b.up = up;
                b.fade = fade;
            }
        }
    }
    if state.frames.is_multiple_of(240) {
        // (A bench's reading: the three tiles holding the most clasts, their centre in the body's frame and its distance.)
        let mut dense: Vec<(usize, DVec3)> = state
            .tiles
            .values()
            .map(|t| (t.clasts.len(), t.anchor))
            .collect();
        dense.sort_by_key(|d| std::cmp::Reverse(d.0));
        for (k, (n, at)) in dense.iter().take(3).enumerate() {
            tracing::info!(
                k,
                clasts = n,
                x = at.x,
                y = at.y,
                z = at.z,
                d_m = (*at - eye).length(),
                "B327: a dense tile"
            );
        }
        tracing::info!(
            tiles = state.tiles.len(),
            wanted = wanted.len(),
            asked = state.asked.len(),
            clasts = state.tiles.values().map(|t| t.clasts.len()).sum::<usize>(),
            instances = state.tiles.values().map(|t| t.batched).sum::<usize>(),
            talus_share = state.talus,
            over_m = over,
            "B327: the rocks' tiles"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rocks_band_is_the_shaders() {
        let s = include_str!("tree_pass.wesl");
        let read = |name: &str| -> f64 {
            s.lines()
                .find(|l| l.starts_with(&format!("const {name}: ")))
                .and_then(|l| l.split('=').nth(1))
                .map(|v| v.trim().trim_end_matches(';').parse().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN)
        };
        assert_eq!(read("ROCK_PX_PER_D_OVER_D"), PX_PER_D_OVER_D);
        assert_eq!(read("ROCK_LAST_PX"), LAST_PX);
        assert_eq!(read("ROCK_BAND_FROM"), BAND_FROM);
        assert_eq!(read("ROCK_LEVEL_PX"), LEVEL_PX);
        assert_eq!(read("ROCK_LEVEL2_PX"), LEVEL2_PX);
        // Whole to the band's start, nought at its 3 px, half midway.
        let d1 = PX_PER_D_OVER_D * 0.5 / LAST_PX;
        assert_eq!(rock_keep(0.3 * d1, 0.5), 1.0);
        assert_eq!(rock_keep(d1, 0.5), 0.0);
        assert!((rock_keep(0.7 * d1, 0.5) - 0.5).abs() < 1e-9);
        // The octave's pick.
        let infos = [
            Info {
                b_m: 0.2,
                height_m: 0.1,
                bottom_m: 0.0,
                mean: [f64::NAN; 3],
            },
            Info {
                b_m: 1.0,
                height_m: 0.6,
                bottom_m: -0.3,
                mean: [f64::NAN; 3],
            },
        ];
        assert_eq!(eligible(&infos, 0.22), vec![0]);
        assert_eq!(eligible(&infos, 3.0), vec![1]);
        assert!((d_floor(&infos) - 0.2 / std::f64::consts::SQRT_2).abs() < 1e-12);
    }
}
