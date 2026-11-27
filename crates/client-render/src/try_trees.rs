//! ★ STEP 3b's TREES — THE OWNER'S TREES PLACED BY THE FOREST LAW (rulings B284–B297; client-only, behind `VD_TREES`, off by
//! default; nothing crosses, no host reads it), drawn by the trees' own batched pass (`crate::tree_pass`; T1, the design
//! `docs/investigation/2026-11-25/forest_by_law_design.md` §9).
//!
//! `VD_TREES=<folder>`: the owner's NatureManufacture trees (outside git) converted to glTF by Blender (`<variant>_lod<k>.gltf`,
//! each the bark and leaf or needle primitives; `lods.txt` each prefab's level switches). THE TILES (T1b): the trees' level's
//! cells in squares of [`TREE_TILE_CELLS`], each tile's trees made ONCE on the trees' workers by `vd_terrain::forest::trees_in`
//! — the hashed Matérn points at the 2 m rung, each kept with its stand's chance and its place's canopy share, clumped round
//! its canopy parents, its size by the stand's old-growth curve, dead by the snags' share — each on the drawn ground
//! (`vd_client::chunks::drawn_field_m` at rung 0: within the reach the ground is drawn at rungs 0–1 of the same 16 m field,
//! so no foot morph is owed there), upright along the radial, turned by its own draw; drawn as the pack's variant nearest its
//! height scaled to it exactly (B286 item 4; the dead as the dead fir or pine), its level of detail by the pack's own switch
//! points ([`lod_of`]).
//!
//! Owed (T2–T4): the far handover to the canopy term past [`REACH_M`], the wind, the leaves' transmission.

use bevy::prelude::{
    AlphaMode, AssetServer, Assets, Commands, Entity, Handle, Local, Mesh, Query, Res, ResMut,
    StandardMaterial, Vec3,
};
use vd_core::glam::{DMat3, DQuat, DVec3};
use vd_core::pose::RealmId;
use vd_terrain::forest::{self, Stand};
use vd_terrain::gf::Gf;

/// The switch: the trees' folder.
const TREES_ENV: &str = "VD_TREES";

/// The trees' folder, when the switch names one.
pub(crate) fn trees_dir() -> Option<&'static str> {
    static DIR: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| std::env::var(TREES_ENV).ok());
    DIR.as_deref()
}

/// How far from the eye trees stand, metres.
const REACH_M: f64 = 400.0;
/// Each level of detail's outer distance, metres, for a variant whose pack gives no switch points (the last reaches
/// [`REACH_M`]).
const LOD_TO_M: [f64; 3] = [60.0, 150.0, 300.0];
/// The eye's height over the body's radius under which trees are placed, metres.
const EYE_OVER_RADIUS_M: f64 = 30_000.0;
/// ★ T1a: the batched pass's tile by the trees' level (metres in the batch's frame): a batch per tile so each view and each
/// shadow cascade culls it — the near, finest trees in the smallest tiles (MEASURED at the mixed beech stand: 128 m tiles at
/// every level cast 45 ms of shadows against the entities' ~20, each cascade drawing every tree of every tile it touched).
const TILE_M: [f32; 4] = [16.0, 32.0, 64.0, 128.0];

/// The try's cost bench: `VD_TREES_LOD=<k>` draws every tree at level `k`; `VD_TREES_REACH=<m>` the reach.
fn forced_lod() -> Option<usize> {
    std::env::var("VD_TREES_LOD")
        .ok()
        .and_then(|v| v.parse().ok())
}

/// The capture's clearing (`VD_TREES_CLEAR_M=<m>`): no tree within that distance of the eye's foot — for the camera, never the
/// law (a still capture's eye that stands inside a young tree shows only its needles).
fn clear_m() -> f64 {
    std::env::var("VD_TREES_CLEAR_M")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

/// ★ THE CROWNS' TABLE's size in `vec4`s (T2b–T2f, the forest design §10): a header, then each kind — broad-leaf, needle-leaf
/// (the term's mean), then the species groups fir, pine, beech, oak (the law's own crowns, [`crown_group`]) — and view zenith
/// ([`CROWN_ZENITHS`]) four.
pub(crate) const CROWN_VEC4S: usize = 1 + CROWN_KINDS.len() * 5 * 4;
/// The crowns' table's kinds, in its order.
const CROWN_KINDS: [&str; 6] = ["broad", "needle", "fir", "pine", "beech", "oak"];
/// The bake's view and sun zeniths, degrees (`crown_bake.py`).
const CROWN_ZENITHS: [u32; 5] = [0, 30, 50, 65, 80];
/// ★ THE DENSITY HANDOVER'S BAND (T2d, the forest design §4.3): the trees thin from this share of their reach to the reach,
/// each kept while its own hash stands under [`keep_weight`], and the ground's canopy term draws the cover the dropped ones
/// leave (`1 − (1 − c)^{1 − w}`), so the expected cover and colour run on through the band. A share named for the first
/// look (a 25 m tree ~150 px tall at its start, ~60 px at its end at the reference view); the band MEASURED under B27 owed.
const HANDOVER_FROM: f64 = 0.4;

/// The share of the trees kept at `d` metres from the eye: one inside the band, nought past the reach, smoothly between (the
/// shader's `1 − smoothstep(x, y, d)` of the crowns' header, the same curve).
fn keep_weight(d: f64) -> f64 {
    let (d0, d1) = (HANDOVER_FROM * reach_m(), reach_m());
    let t = ((d - d0) / (d1 - d0)).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// A tree's own draw in `[0, 1)` from its foot (stable: the same tree, the same draw, every tile and frame).
fn tree_hash(pos: DVec3) -> f64 {
    let q = |x: f64| (x * 8.0).round() as i64 as u64;
    let mut h = q(pos.x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
        ^ q(pos.y).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ q(pos.z).wrapping_mul(0x1656_67B1_9E37_79F9).rotate_left(41);
    h ^= h >> 31;
    h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 32;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// ★ THE CROWNS' TABLE for the ground's canopy term (`crowns.txt` beside the meshes, `crown_fold.py` of `crown_bake.py`'s
/// readings): (0) the term's band in metres from the eye — it begins at x, is whole at y — and one in z where a table is
/// held; then each kind and view zenith: (r, g, b, k_o) the crowns' mean albedo (linear) and their visible opaque area over the
/// crown's hull from straight above, (sky, E(0°), E(30°), E(50°)), (E(65°), E(80°), E′(0°), E′(30°)), (E′(50°), E′(65°),
/// E′(80°), 0) — E the visible crowns' mean direct light under a sun of that zenith behind the eye, E′ facing it, against a
/// flat plane's under an overhead sun. All nought where no trees' folder or no table is named: no term.
pub(crate) fn crown_words() -> [bevy::prelude::Vec4; CROWN_VEC4S] {
    static WORDS: std::sync::OnceLock<[bevy::prelude::Vec4; CROWN_VEC4S]> =
        std::sync::OnceLock::new();
    *WORDS.get_or_init(|| {
        let mut w = [bevy::prelude::Vec4::ZERO; CROWN_VEC4S];
        let Some(dir) = trees_dir() else {
            return w;
        };
        let Ok(text) = std::fs::read_to_string(format!("{dir}/crowns.txt")) else {
            return w;
        };
        let mut held = 0;
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 17 {
                continue;
            }
            let Some(kind) = CROWN_KINDS.iter().position(|k| *k == f[0]) else {
                continue;
            };
            let Some(view) = f[1]
                .parse::<u32>()
                .ok()
                .and_then(|t| CROWN_ZENITHS.iter().position(|&z| z == t))
            else {
                continue;
            };
            let v: Vec<f32> = f[2..].iter().filter_map(|x| x.parse().ok()).collect();
            if v.len() != 15 {
                continue;
            }
            let base = 1 + (kind * CROWN_ZENITHS.len() + view) * 4;
            w[base] = bevy::prelude::Vec4::new(v[0], v[1], v[2], v[3]);
            w[base + 1] = bevy::prelude::Vec4::new(v[4], v[5], v[6], v[7]);
            w[base + 2] = bevy::prelude::Vec4::new(v[8], v[9], v[10], v[11]);
            w[base + 3] = bevy::prelude::Vec4::new(v[12], v[13], v[14], 0.0);
            held += 1;
        }
        // (`VD_CANOPY_TERM=0`: no term, a run's control.)
        let off = std::env::var("VD_CANOPY_TERM").is_ok_and(|v| v.trim() == "0");
        if held == CROWN_KINDS.len() * CROWN_ZENITHS.len() && !off {
            let reach = reach_m();
            // (w: one where the law's own crowns are not read, `VD_CROWN_PATTERN=0`, the term's mean alone.)
            let mean_only = std::env::var("VD_CROWN_PATTERN").is_ok_and(|v| v.trim() == "0");
            w[0] = bevy::prelude::Vec4::new(
                (HANDOVER_FROM * reach) as f32,
                reach as f32,
                1.0,
                f32::from(u8::from(mean_only)),
            );
        }
        tracing::info!(held, header = ?w[0], "T2c: the crowns' table");
        w
    })
}

/// The reach drawn, metres.
fn reach_m() -> f64 {
    std::env::var("VD_TREES_REACH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(REACH_M)
}

/// One drawn part of a variant's level: its mesh and its material.
type Part = (Handle<Mesh>, Handle<StandardMaterial>);

/// One of the pack's variants: its name, whether it is the dead fir, its levels' glTFs and parts, its own height (metres).
struct Variant {
    name: String,
    dead: bool,
    /// The law's kinds this variant draws (by its pack's name).
    kinds: Vec<forest::Species>,
    levels: Vec<Handle<bevy::gltf::Gltf>>,
    parts: Vec<Option<Vec<Part>>>,
    height_m: Option<f64>,
    /// ★ THE PACK'S OWN SWITCH POINTS (T1b; the design §4.3): its prefab's LODGroup bound (metres at the mesh's own scale) and
    /// each level's screen-relative height (`lods.txt` beside the meshes); `None`: the try's distances ([`LOD_TO_M`]).
    switch: Option<(f64, Vec<f64>)>,
}

/// ★ UNITY'S LOD BIAS on the pack's screen heights (`VD_TREE_LOD_BIAS`, a look's comparison; one as the pack authored them).
fn lod_bias() -> f64 {
    static B: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("VD_TREE_LOD_BIAS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|b: &f64| *b > 0.0)
            .unwrap_or(1.0)
    })
}

/// The folder's switch points (`lods.txt`: a line a variant — its name, its LODGroup bound in metres, its levels' screen
/// heights, largest first).
fn switches(dir: &str) -> std::collections::BTreeMap<String, (f64, Vec<f64>)> {
    std::fs::read_to_string(format!("{dir}/lods.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let mut w = l.split_whitespace();
            let name = w.next()?.to_owned();
            let size: f64 = w.next()?.parse().ok()?;
            let heights: Vec<f64> = w.filter_map(|h| h.parse().ok()).collect();
            (!heights.is_empty()).then_some((name, (size, heights)))
        })
        .collect()
}

/// The trees.
#[derive(Default)]
pub(crate) struct TreeState {
    variants: Vec<Variant>,
    /// ★ T1b: the trees' tiles, made on the workers and batched in their own frames.
    tiled: Tiled,
}

/// ★ THE TREES: load the variants, make their materials, ask the workers for the law's trees of the tiles round the eye, and
/// batch and place each tile's trees in its own frame against the eye each frame.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn place_trees(
    terrain: Res<crate::terrain::Terrain>,
    asset_server: Res<AssetServer>,
    gltfs: Res<Assets<bevy::gltf::Gltf>>,
    gltf_meshes: Res<Assets<bevy::gltf::GltfMesh>>,
    gltf_materials: Res<Assets<bevy::gltf::GltfMaterial>>,
    meshes: Res<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut state: Local<TreeState>,
    mut commands: Commands,
    mut batches: Query<&mut crate::tree_pass::TreeBatch>,
    mut uploads: bevy::prelude::ResMut<CrownUploads>,
) {
    let Some(dir) = trees_dir() else {
        return;
    };
    if state.variants.is_empty() {
        load(dir, &asset_server, &mut state);
    }
    make_parts(
        (&gltfs, &gltf_meshes, &gltf_materials, &meshes),
        &mut materials,
        &mut state,
    );
    if state.variants.is_empty()
        || state
            .variants
            .iter()
            .any(|v| v.height_m.is_none() || v.parts.iter().any(Option::is_none))
    {
        return;
    }
    let Some((realm, centre, facing)) =
        terrain.drawn_placements().find(|(realm, centre, facing)| {
            terrain.lane.body(*realm).is_some_and(|b| {
                (facing.inverse() * -*centre).length() - b.radius_m() < EYE_OVER_RADIUS_M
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
    tiled_trees(
        (realm, body, cache, words),
        (centre, facing, eye),
        (&meshes, &materials),
        &mut state,
        &mut commands,
        &mut batches,
        &mut uploads,
    );
}

/// ★ THE KINDS A PACK'S VARIANT DRAWS (B288; `forest_sources.md` §9 item 10): the Mountain Trees pack's firs draw spruce and fir
/// (the shade-tolerant conifers), the Mountain Environment pack's forest pines draw pine (its `forest_pine_10` the dead pine),
/// the Forest pack's beeches draw beech, the Coast pack's dry oaks the holm oak of the warm-temperate forests (B289); the dwarf
/// pines wait for their height law (the krummholz's snowpack).
fn kinds_of(variant: &str) -> Vec<forest::Species> {
    if variant.starts_with("fir_") {
        vec![forest::Species::Spruce, forest::Species::Fir]
    } else if variant.starts_with("forest_pine_") {
        vec![forest::Species::Pine]
    } else if variant.starts_with("beech_") {
        vec![forest::Species::Beech]
    } else if variant.starts_with("dry_oak_") {
        vec![forest::Species::HolmOak]
    } else {
        Vec::new()
    }
}

/// The folder's variants: `<variant>_lod<k>.gltf` grouped by variant, its levels in order.
fn load(dir: &str, asset_server: &AssetServer, state: &mut TreeState) {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .map(|e| {
            e.filter_map(Result::ok)
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| n.ends_with(".gltf"))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    let table = switches(dir);
    for name in names {
        let Some((variant, _)) = name.trim_end_matches(".gltf").rsplit_once("_lod") else {
            continue;
        };
        let path = format!("{dir}/{name}");
        let handle = asset_server.load_builder().override_unapproved().load(path);
        match state.variants.iter_mut().find(|v| v.name == variant) {
            Some(v) => {
                v.levels.push(handle);
                v.parts.push(None);
            }
            None => state.variants.push(Variant {
                name: variant.to_owned(),
                dead: variant.contains("dead") || variant == "forest_pine_10",
                kinds: kinds_of(variant),
                levels: vec![handle],
                parts: vec![None],
                height_m: None,
                switch: table.get(variant).cloned(),
            }),
        }
    }
    tracing::info!(
        %dir,
        variants = state.variants.len(),
        switched = state.variants.iter().filter(|v| v.switch.is_some()).count(),
        "STEP 3b's TRY: the owner's firs placed by the forest law"
    );
}

/// Each level's parts once its glTF, mesh and materials are here; each variant's height from its first level's meshes.
fn make_parts(
    (gltfs, gltf_meshes, gltf_materials, meshes): (
        &Assets<bevy::gltf::Gltf>,
        &Assets<bevy::gltf::GltfMesh>,
        &Assets<bevy::gltf::GltfMaterial>,
        &Assets<Mesh>,
    ),
    materials: &mut Assets<StandardMaterial>,
    state: &mut TreeState,
) {
    for v in &mut state.variants {
        for k in 0..v.levels.len() {
            if v.parts[k].is_some() {
                continue;
            }
            let Some(mesh) = gltfs
                .get(&v.levels[k])
                .and_then(|g| g.meshes.first())
                .and_then(|m| gltf_meshes.get(m))
            else {
                continue;
            };
            let mut parts = Vec::new();
            for primitive in &mesh.primitives {
                let Some(g) = primitive
                    .material
                    .as_ref()
                    .and_then(|m| gltf_materials.get(m))
                else {
                    parts.clear();
                    break;
                };
                let leaves = g.alpha_mode != AlphaMode::Opaque;
                let m = materials.add(StandardMaterial {
                    base_color: g.base_color,
                    base_color_texture: g.base_color_texture.clone(),
                    normal_map_texture: g.normal_map_texture.clone(),
                    occlusion_texture: g.occlusion_texture.clone(),
                    metallic_roughness_texture: g.metallic_roughness_texture.clone(),
                    perceptual_roughness: g.perceptual_roughness,
                    metallic: g.metallic,
                    alpha_mode: if leaves {
                        AlphaMode::Mask(0.5)
                    } else {
                        AlphaMode::Opaque
                    },
                    double_sided: leaves,
                    cull_mode: if leaves {
                        None
                    } else {
                        Some(bevy::render::render_resource::Face::Back)
                    },
                    ..Default::default()
                });
                parts.push((primitive.mesh.clone(), m));
            }
            if !parts.is_empty() {
                v.parts[k] = Some(parts);
            }
        }
        if v.height_m.is_none()
            && let Some(Some(parts)) = v.parts.first()
        {
            let top = parts
                .iter()
                .filter_map(|(m, _)| meshes.get(m)?.attribute(Mesh::ATTRIBUTE_POSITION).cloned())
                .filter_map(|a| match a {
                    bevy::mesh::VertexAttributeValues::Float32x3(p) => p
                        .iter()
                        .map(|q| q[1])
                        .fold(None, |a: Option<f32>, y| Some(a.map_or(y, |a| a.max(y)))),
                    _ => None,
                })
                .fold(None, |a: Option<f32>, y| Some(a.map_or(y, |a| a.max(y))));
            v.height_m = top.map(f64::from);
        }
    }
}

/// A placed tree: its foot (the body's frame), its turn, its height (m), whether it stands dead and its kind.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Spot {
    pub(crate) pos: DVec3,
    pub(crate) turn: DQuat,
    pub(crate) height_m: f64,
    pub(crate) dead: bool,
    pub(crate) species: forest::Species,
    /// The crown's diameter, m (Jucker's, the law's own).
    pub(crate) crown_m: f64,
}

/// The trees' level's cell `(face, i, j)` under the direction `d` and the level's cells along a face's edge.
fn tree_cell(body: &vd_terrain::BodyDefinition, d: DVec3) -> (vd_seed::bend::Face, i32, i32, u32) {
    let n_l = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let d = d.normalize();
    let face = vd_seed::bend::face_of(d.to_array());
    let (t, s) = vd_seed::bend::face_coords(face, d.to_array());
    let cell = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(n_l)).floor() as i32;
    (face, cell(t), cell(s), n_l)
}

/// A trees' level cell's side, metres (a face's edge is a quarter circle: R·(π/2)/n; the search square was twice too small
/// before).
fn tree_cell_m(body: &vd_terrain::BodyDefinition) -> f64 {
    body.radius_m() * std::f64::consts::FRAC_PI_2
        / f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG))
}

/// ★ THE LAW'S TREES OF A RECTANGLE of the trees' level (`face`, cells `i0..i1` × `j0..j1`; [`forest::trees_in`]), each on
/// the drawn ground over the sea; `None` while the climate record or the canopy's field is not here yet (a tile asks again).
pub(crate) fn rect_trees(
    realm: vd_core::pose::RealmId,
    (body, cache, words): (
        &vd_terrain::BodyDefinition,
        &vd_client::artifact_book::ArtifactCache,
        vd_terrain::substance::SubstanceWords,
    ),
    face: vd_seed::bend::Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
    stands: &mut std::collections::BTreeMap<u32, Option<Stand>>,
    log: bool,
) -> Option<Vec<Spot>> {
    let lattice = body.macro_lattice()?;
    let plants = cache
        .wind()
        .and_then(|w| vd_terrain::substance::CoverClimate::new(w, &words, cache.head.sea_m))?;
    let radius = body.radius_m();
    let n_l = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let level = vd_terrain::fine::points::Level::new(body.seed(), forest::TREE_LEVEL_ID, n_l)?;
    let tiles = cache.tiles();
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: cache.head.sea_m,
        words,
    };
    // ★ THE EDGE (B291): with the ground's plants by the cells' own law (`VD_BENCH_ECOTONE=sharp|spread`), each tree stands
    // by the same field's forest chance at its own point — the floor's and the trees' one edge; else by the nodes, as the
    // ground today. ★ THE CANOPY (B293, `VD_BENCH_ECOTONE=canopy`): each node's stand by the water (on grass-dominated land
    // too), each point's share the stand's stems RE-TILED at the point's own canopy share, `ln(1 − c(x)) / ln(1 − c̄)`.
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let canopy = vd_client::ecotone::draws_canopy();
    let field = std::cell::RefCell::new(
        vd_client::ecotone::draws_cells()
            .then(|| vd_client::ecotone::Field::new(body, cache, realm, &lattice, words))
            .flatten(),
    );
    if vd_client::ecotone::draws_cells() && field.borrow().is_none() {
        return None;
    }
    let edge = if field.borrow().is_some() {
        forest::Edge::Cells
    } else {
        forest::Edge::Nodes
    };
    // The canopy's reading: nodes with a stand / without, and the points' shares.
    let tally = std::cell::RefCell::new((0usize, 0usize, Vec::<f64>::new()));
    let mut stands_at = |c: vd_terrain::fine::points::CellId| {
        let face = vd_seed::bend::Face::from_index(c.face).unwrap_or(face);
        forest::nodes_around(&lattice, face, forest::TREE_RUNG, (c.i, c.j)).map(|(n, w)| {
            let stand = if canopy {
                let s = field.borrow_mut().as_mut().and_then(|f| f.water_stand(n));
                let mut t = tally.borrow_mut();
                if s.is_some() {
                    t.0 += 1;
                } else {
                    t.1 += 1;
                }
                s
            } else {
                *stands
                    .entry(n)
                    .or_insert_with(|| forest::node_stand(&ctx, &plants, n))
            };
            (stand, w)
        })
    };
    let mut local_at = |d: [Gf; 3]| {
        let mut held = field.borrow_mut();
        let Some(f) = held.as_mut() else {
            return Gf::ONE;
        };
        let dir = d.map(Gf::to_f64);
        let face = vd_seed::bend::face_of(dir);
        let (t, s) = vd_seed::bend::face_coords(face, dir);
        let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
        let (cu, cv) = (at(t), at(s));
        let nodes = forest::nodes_around(&lattice, face, 0, (cu.floor() as i32, cv.floor() as i32))
            .map(|(n, w)| (w.to_f64(), n));
        if !canopy {
            return Gf::from_f64(f.forest_at(face, (cu, cv), &nodes).unwrap_or(0.0));
        }
        // The stands' own cover round the point (their stems tile it) and the point's canopy share.
        let (mut cover, mut weight) = (0.0, 0.0);
        for &(w, n) in &nodes {
            if let Some(st) = f.water_stand(n) {
                cover += w * st.cover.to_f64();
                weight += w;
            }
        }
        let Some(c) = f.canopy_at(face, (cu, cv), &nodes) else {
            return Gf::ZERO;
        };
        {
            let mut t = tally.borrow_mut();
            if t.2.len() < 100_000 {
                t.2.push(c);
            }
        }
        if weight <= 0.0 {
            return Gf::ZERO;
        }
        let c_bar = (cover / weight).clamp(1.0e-3, 0.999);
        Gf::from_f64((1.0 - c.min(0.999)).ln() / (1.0 - c_bar).ln())
    };
    let trees = forest::trees_in(
        (&level, Gf::from_f64(radius)),
        face,
        (i0, i1, j0, j1),
        &mut stands_at,
        (&mut local_at, edge),
        // ★ THE SEED SHADOWS AND THE YOUNG TREES ROUND THEIR PARENTS (B295–B296, the default with the canopy law;
        // `VD_TREE_CLUMP=0` a run's control): the trees gathered round their canopy parents, the mean kept.
        canopy && !std::env::var("VD_TREE_CLUMP").is_ok_and(|v| v.trim() == "0"),
    );
    if canopy && log {
        let t = tally.borrow();
        let mut c = t.2.clone();
        c.sort_by(f64::total_cmp);
        let q = |p: f64| {
            c.get(((c.len().max(1) - 1) as f64 * p) as usize)
                .copied()
                .unwrap_or(f64::NAN)
        };
        tracing::info!(
            stands = t.0,
            none = t.1,
            points = c.len(),
            c10 = q(0.1),
            c50 = q(0.5),
            c90 = q(0.9),
            trees = trees.len(),
            "B293: the canopy's stands and the points' shares"
        );
    }
    let sea = radius + f64::from(cache.head.sea_m);
    let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    Some(
        trees
            .iter()
            .filter_map(|t| {
                let up = DVec3::from_array(t.dir.map(|x| x.raw() as f64 / unit)).normalize();
                let ground = vd_client::chunks::drawn_field_m(body, Some(cache), up.to_array(), 0)?;
                if ground <= sea {
                    return None;
                }
                let east = DVec3::Z.cross(up).try_normalize().unwrap_or(DVec3::X);
                let north = up.cross(east);
                let angle = t.turn.to_f64() * std::f64::consts::TAU;
                let x = east * angle.cos() + north * angle.sin();
                let rot = DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up)));
                Some(Spot {
                    pos: up * ground,
                    turn: rot,
                    height_m: t.height_m.to_f64(),
                    dead: t.dead,
                    species: t.species,
                    crown_m: t.crown_m.to_f64(),
                })
            })
            .collect(),
    )
}

// ★ T1b — THE TREES' TILES (`docs/investigation/2026-11-25/forest_by_law_design.md` §9: "the trees placed per tile by
// `forest::trees_in` on the builders' threads, never round the eye alone"). A tile is a square of the trees' level's cells;
// its trees are made ONCE on the trees' workers (the law over the tile with its seed shadows' margins — every tile its
// neighbours' trees, `forest::trees_in`), kept while the fine ground under it stays the same, and batched in the tile's own
// frame (a tree's foot against the tile's anchor), so the eye's move writes one placement a tile a frame and regroups only
// a near tile whose trees change their level of detail.

/// A tile's side in the trees' level's cells (~256 m at 2 m cells: the seed shadows' margins read about twice its area).
const TREE_TILE_CELLS: i32 = 128;

/// ★ THE CROWNS' PATTERN'S REACH (T2f, B299 "Crown pattern next": the law's own crowns past the meshes out to 1–2 km), metres:
/// the tiles out to it are made (MEASURED 2026-11-27: a 256 m tile 250–450 ms for ~1 500 trees on one worker — ~140 tiles,
/// ~20 s on two) and their crowns rasterised; past it the term's mean alone (an 8 m crown ~5 px at the reference view).
const PATTERN_REACH_M: f64 = 1_500.0;
/// A crown tile's side in texels: one a trees' cell.
pub(crate) const CROWN_TILE_TEXELS: u32 = TREE_TILE_CELLS as u32;
/// The crown tiles' ring round the eye, tiles a side (16 × 256 m: the pattern's reach both ways with room), and its slots.
const CROWN_RING: i32 = 16;
pub(crate) const CROWN_SLOTS: u32 = (CROWN_RING * CROWN_RING) as u32;
/// The crowns' table's bytes: four `vec4` of head, then a `vec4<i32>` a slot.
pub(crate) const CROWN_TABLE_BYTES: u64 = 16 * (4 + CROWN_SLOTS as u64);
/// The crown surface's height range the raster holds, metres (a byte: a quarter metre).
const CROWN_TOP_M: f64 = 64.0;

/// ★ A TILE'S CROWNS (T2f): each 2 m cell of the tile `(face, ti, tj)` — (R) the crowns' cover (each crown a disc of its law
/// diameter, its edge spread over a cell), (G) the highest crown's top surface over the ground there, (A) that crown's centre
/// over the ground (each crown a sphere of its own radius under its top; its shell between `2·A − G` and `G`; `CROWN_TOP_M`
/// the bytes' whole), (B) that tree's own keep draw in 64ths over its species group in the low two bits ([`crown_group`];
/// read at the nearest texel). Dead trees bear no crown.
fn crown_raster(
    trees: &[Spot],
    (face, ti, tj): (vd_seed::bend::Face, i32, i32),
    body: &vd_terrain::BodyDefinition,
) -> Vec<[u8; 4]> {
    let side = CROWN_TILE_TEXELS as usize;
    let n_l = f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG));
    let cell_m = tree_cell_m(body);
    let (u0, v0) = (
        f64::from(ti * TREE_TILE_CELLS),
        f64::from(tj * TREE_TILE_CELLS),
    );
    let mut out = vec![[0u8; 4]; side * side];
    let mut top = vec![-1.0f64; side * side];
    for t in trees.iter().filter(|t| !t.dead) {
        let d = t.pos.normalize().to_array();
        if vd_seed::bend::face_of(d) != face {
            continue;
        }
        let (a, b) = vd_seed::bend::face_coords(face, d);
        let u = (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l - u0;
        let v = (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l - v0;
        let r_m = (t.crown_m / 2.0).max(0.5);
        let r_c = r_m / cell_m;
        let word = (keep_draw(t.pos) << 2) | crown_group(t.species);
        let centre = (t.height_m - r_m).max(r_m * 0.5);
        let (x0, x1) = (
            (u - r_c - 1.0).floor() as i64,
            (u + r_c + 1.0).ceil() as i64,
        );
        let (y0, y1) = (
            (v - r_c - 1.0).floor() as i64,
            (v + r_c + 1.0).ceil() as i64,
        );
        for y in y0.max(0)..y1.min(side as i64) {
            for x in x0.max(0)..x1.min(side as i64) {
                let rho = ((x as f64 + 0.5 - u).powi(2) + (y as f64 + 0.5 - v).powi(2)).sqrt();
                let cover = (r_c + 0.5 - rho).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let k = y as usize * side + x as usize;
                let rho_m = (rho * cell_m).min(r_m);
                let h = (t.height_m - r_m + (r_m * r_m - rho_m * rho_m).sqrt()).max(0.0);
                out[k][0] = out[k][0].max((cover * 255.0).round() as u8);
                if h > top[k] {
                    top[k] = h;
                    out[k][1] = ((h / CROWN_TOP_M).clamp(0.0, 1.0) * 255.0).round() as u8;
                    out[k][2] = word;
                    out[k][3] = ((centre / CROWN_TOP_M).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
    }
    out
}

/// A tree's keep draw in 64ths (the handover's, [`tree_hash`]): the raster's and [`lod_of`]'s one number.
fn keep_draw(pos: DVec3) -> u8 {
    (tree_hash(pos) * 64.0).floor().min(63.0) as u8
}

/// A species' group in the crowns' table (the pattern's): fir and spruce 0, pine 1, beech 2, holm oak 3.
fn crown_group(species: forest::Species) -> u8 {
    match species {
        forest::Species::Pine => 1,
        forest::Species::Beech => 2,
        forest::Species::HolmOak => 3,
        _ => 0,
    }
}

/// ★ THE CROWNS' UPLOADS (T2f): the frame's new tiles' rasters by slot, and the crowns' table (the eye's chart frame and each
/// slot's tile, [`crown_table_bytes`]) — extracted each frame and written by the render world.
#[derive(bevy::prelude::Resource, Default)]
pub(crate) struct CrownUploads {
    pending: Vec<(u32, std::sync::Arc<Vec<[u8; 4]>>)>,
    table: Vec<u8>,
}

/// The render world's crown uploads: the rasters wait while the crown tiles' array is not prepared yet.
#[derive(bevy::prelude::Resource, Default)]
pub(crate) struct RenderCrownUploads {
    pending: Vec<(u32, std::sync::Arc<Vec<[u8; 4]>>)>,
    table: Vec<u8>,
}

/// Extract this frame's crown uploads.
pub(crate) fn extract_crown_uploads(
    mut render: bevy::prelude::ResMut<RenderCrownUploads>,
    main: bevy::render::Extract<Option<bevy::prelude::Res<CrownUploads>>>,
) {
    if let Some(m) = main.as_ref() {
        render.pending.extend(m.pending.iter().cloned());
        if !m.table.is_empty() {
            render.table.clone_from(&m.table);
        }
    }
}

/// Write the crown uploads: each raster into its slot's layer, the table into its buffer.
pub(crate) fn write_crown_uploads(
    mut uploads: bevy::prelude::ResMut<RenderCrownUploads>,
    images: bevy::prelude::Res<
        bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>,
    >,
    device: bevy::prelude::Res<bevy::render::renderer::RenderDevice>,
    queue: bevy::prelude::Res<bevy::render::renderer::RenderQueue>,
) {
    if !uploads.table.is_empty() {
        queue.write_buffer(&crate::detail::crown_buffer(&device), 0, &uploads.table);
    }
    let Some(image) = images.get(crate::detail::CROWN_TILES.id()) else {
        return;
    };
    let side = CROWN_TILE_TEXELS;
    for (slot, raster) in uploads.pending.drain(..) {
        queue.write_texture(
            bevy::render::render_resource::TexelCopyTextureInfo {
                texture: &image.texture,
                mip_level: 0,
                origin: bevy::render::render_resource::Origin3d {
                    x: 0,
                    y: 0,
                    z: slot,
                },
                aspect: bevy::render::render_resource::TextureAspect::All,
            },
            raster.as_flattened(),
            bevy::render::render_resource::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * side),
                rows_per_image: Some(side),
            },
            bevy::render::render_resource::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
    }
}

/// A trees' tile's slot in the crowns' ring.
fn crown_slot((_, ti, tj): TileId) -> u32 {
    (ti.rem_euclid(CROWN_RING) * CROWN_RING + tj.rem_euclid(CROWN_RING)) as u32
}

/// ★ THE CROWNS' TABLE (T2f): (0) the eye's place on its face's chart in trees' cells from its own tile's corner, the
/// pattern's reach, the cell's metres; (1, 2) the chart's cells a metre of the drawn world's three axes (the chart's local
/// linear map round the eye: over 2 km under half a metre off on this body); (3) the face, the eye's tile, one; then each
/// slot's tile (ti, tj, face, one where written).
fn crown_table_bytes(
    body: &vd_terrain::BodyDefinition,
    (eye, facing): (DVec3, DQuat),
    tiles: &std::collections::BTreeMap<TileId, TileState>,
) -> Vec<u8> {
    let n_l = f64::from(body.ladder().cells_per_edge(forest::TREE_RUNG));
    let face = vd_seed::bend::face_of(eye.normalize().to_array());
    let chart = |p: DVec3| {
        let (a, b) = vd_seed::bend::face_coords(face, p.normalize().to_array());
        (
            (vd_seed::bend::unbend(a) + 1.0) / 2.0 * n_l,
            (vd_seed::bend::unbend(b) + 1.0) / 2.0 * n_l,
        )
    };
    let (u, v) = chart(eye);
    let (ti, tj) = (
        (u.floor() as i32).div_euclid(TREE_TILE_CELLS),
        (v.floor() as i32).div_euclid(TREE_TILE_CELLS),
    );
    let h = 50.0;
    let mut ju = [0.0f32; 4];
    let mut jv = [0.0f32; 4];
    for (k, axis) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
        let b = facing.inverse() * axis;
        let (up, vp) = chart(eye + b * h);
        let (um, vm) = chart(eye - b * h);
        ju[k] = ((up - um) / (2.0 * h)) as f32;
        jv[k] = ((vp - vm) / (2.0 * h)) as f32;
    }
    let mut words: Vec<u8> = Vec::with_capacity(CROWN_TABLE_BYTES as usize);
    let f = |w: &mut Vec<u8>, x: [f32; 4]| x.iter().for_each(|v| w.extend(v.to_le_bytes()));
    let i = |w: &mut Vec<u8>, x: [i32; 4]| x.iter().for_each(|v| w.extend(v.to_le_bytes()));
    f(
        &mut words,
        [
            (u - f64::from(ti * TREE_TILE_CELLS)) as f32,
            (v - f64::from(tj * TREE_TILE_CELLS)) as f32,
            PATTERN_REACH_M as f32,
            tree_cell_m(body) as f32,
        ],
    );
    f(&mut words, ju);
    f(&mut words, jv);
    i(&mut words, [i32::from(face.index()), ti, tj, 1]);
    let mut slots = vec![[0i32; 4]; CROWN_SLOTS as usize];
    for (id, t) in tiles {
        if t.raster.is_some() && id.0 == face.index() {
            slots[crown_slot(*id) as usize] = [id.1, id.2, i32::from(id.0), 1];
        }
    }
    for s in slots {
        i(&mut words, s);
    }
    words
}
/// The trees' worker threads.
const TREE_WORKERS: usize = 2;
/// The tiles asked of the workers at once (the nearest first).
const TILES_IN_FLIGHT: usize = 4;
/// The frames between two readings of the held tiles' inputs (a finer ground's arrival places a tile's trees again).
const TILE_CHECK_FRAMES: u64 = 60;
/// The frames before a tile whose inputs were not here is asked again.
const TILE_RETRY_FRAMES: u64 = 120;
/// The eye's move, metres, after which a tile's levels of detail are read again.
const REGROUP_M: f64 = 4.0;

/// A tile: its face and its index along the face's two axes.
type TileId = (u8, i32, i32);

/// A tile's trees asked of the workers.
struct Job {
    generation: u64,
    realm: RealmId,
    body: std::sync::Arc<vd_terrain::BodyDefinition>,
    cache: std::sync::Arc<vd_client::artifact_book::ArtifactCache>,
    words: vd_terrain::substance::SubstanceWords,
    tile: TileId,
    sig: u64,
}

/// A tile's trees made: the job's generation, the tile, the inputs' fingerprint it was made on, its trees (`None`: an input
/// not here yet).
type Made = (
    u64,
    TileId,
    u64,
    Option<(Vec<Spot>, std::sync::Arc<Vec<[u8; 4]>>)>,
);

/// The trees' workers: the asked tiles and the made ones.
struct Workers {
    jobs: std::sync::Mutex<std::collections::VecDeque<Job>>,
    wake: std::sync::Condvar,
    made: std::sync::Mutex<Vec<Made>>,
}

/// The workers, started at the first ask.
fn workers() -> &'static Workers {
    static W: std::sync::OnceLock<&'static Workers> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let w: &'static Workers = Box::leak(Box::new(Workers {
            jobs: std::sync::Mutex::new(std::collections::VecDeque::new()),
            wake: std::sync::Condvar::new(),
            made: std::sync::Mutex::new(Vec::new()),
        }));
        for k in 0..TREE_WORKERS {
            let spawned = std::thread::Builder::new()
                .name(format!("vd-trees-{k}"))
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
                        let (face, ti, tj) = job.tile;
                        let started = std::time::Instant::now();
                        let trees = vd_seed::bend::Face::from_index(face).and_then(|f| {
                            let (i0, j0) = (ti * TREE_TILE_CELLS, tj * TREE_TILE_CELLS);
                            rect_trees(
                                job.realm,
                                (&job.body, &job.cache, job.words),
                                f,
                                (i0, i0 + TREE_TILE_CELLS, j0, j0 + TREE_TILE_CELLS),
                                &mut std::collections::BTreeMap::new(),
                                false,
                            )
                        });
                        let made = trees.map(|t| {
                            let raster = vd_seed::bend::Face::from_index(face)
                                .map_or_else(Vec::new, |f| {
                                    crown_raster(&t, (f, ti, tj), &job.body)
                                });
                            (t, std::sync::Arc::new(raster))
                        });
                        tracing::debug!(
                            tile = ?job.tile,
                            trees = made.as_ref().map_or(0, |m| m.0.len()),
                            ms = started.elapsed().as_millis() as u64,
                            "T1b: a tile's trees made"
                        );
                        w.made
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push((job.generation, job.tile, job.sig, made));
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "T1b: a trees' worker did not start");
            }
        }
        w
    })
}

/// ★ A TILE'S INPUTS' FINGERPRINT: the ground's digest, whether the climate record is here, and which 16 m and 128 m tiles are
/// held round the tile's centre `d` (the 3 × 3 the run-on's halo and the drawn ground read) — a finer tile's arrival there
/// changes it, and the tile's trees are made again.
fn tile_sig(cache: &vd_client::artifact_book::ArtifactCache, d: DVec3) -> u64 {
    let mut h = cache.head.digest[0] ^ u64::from(cache.wind().is_some());
    let d = d.normalize().to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    for (k, book) in [cache.finer(), cache.fine()].into_iter().enumerate() {
        let Some(book) = book else {
            continue;
        };
        let n = i64::from(book.edge_cells());
        let side = book.side() as i64;
        let at = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * n as f64).floor() as i64;
        let (tx, ty) = (at(t).div_euclid(side), at(s).div_euclid(side));
        let mut b = 0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (x, y) = ((tx + dx) * side + side / 2, (ty + dy) * side + side / 2);
                if x >= 0 && y >= 0 && x < n && y < n && book.sample0(face, x, y).is_some() {
                    h ^= 1 << (1 + b + 9 * k);
                }
                b += 1;
            }
        }
    }
    h
}

/// One tile held: its trees, each one's drawn variant and scale, its anchor and frame, its trees' levels and its batches.
struct TileState {
    trees: Vec<Spot>,
    drawn: Vec<Option<(usize, f32)>>,
    sig: u64,
    anchor: DVec3,
    frame: u64,
    /// Each tree's level of detail as last grouped (`u8::MAX`: not drawn).
    lods: Vec<u8>,
    grouped_at: Option<DVec3>,
    batches: Vec<Entity>,
    /// ★ Its crowns' raster (T2f), uploaded to its ring slot when made.
    raster: Option<std::sync::Arc<Vec<[u8; 4]>>>,
}

/// The trees' tiles of one realm.
#[derive(Default)]
pub(crate) struct Tiled {
    realm: Option<RealmId>,
    generation: u64,
    tiles: std::collections::BTreeMap<TileId, TileState>,
    /// The tiles asked and the fingerprint asked on.
    asked: std::collections::BTreeMap<TileId, u64>,
    /// The tiles whose inputs were not here, and the frame to ask again.
    retry: std::collections::BTreeMap<TileId, u64>,
    /// Each mesh's reach from its origin (the batches' bounds).
    reach: std::collections::BTreeMap<bevy::asset::AssetId<Mesh>, f32>,
    frames: u64,
}

/// The variant of a tree's kind and life nearest its law height, and its scale (`None`: a kind the packs lack — a named gap).
fn variant_of(
    variants: &[Variant],
    height: f64,
    dead: bool,
    species: forest::Species,
) -> Option<(usize, f32)> {
    let k = (0..variants.len())
        .filter(|&k| variants[k].dead == dead && variants[k].kinds.contains(&species))
        .min_by(|&a, &b| {
            let d = |k: usize| (variants[k].height_m.unwrap_or(1.0) - height).abs();
            d(a).total_cmp(&d(b))
        })?;
    Some((k, (height / variants[k].height_m.unwrap_or(height)) as f32))
}

/// A tree's level of detail by its distance from the eye (`u8::MAX`: past the reach, or in the capture's clearing): by its
/// variant's own switch points where the pack gives them — the first level whose screen height the tree's still meets,
/// `size · scale · bias / (2·d·tan(fov/2))` at the reference view's field — the last mesh level past them (the pack's
/// crossed card refused, V10: the far handover is T2's); else by the try's distances.
fn lod_of(pos: DVec3, eye: DVec3, variant: &Variant, scale: f32) -> u8 {
    let levels = variant.parts.len();
    let distance = (pos - eye).length();
    if distance > reach_m() || (pos - eye.normalize() * pos.length()).length() < clear_m() {
        return u8::MAX;
    }
    // ★ THE HANDOVER (T2d): past the band's start a tree is drawn while its own draw stands under the share kept there — the
    // ground's canopy term draws the rest (only with the crowns' table held; without it every tree to the reach).
    if crown_words()[0].z > 0.5 && (f64::from(keep_draw(pos)) + 0.5) / 64.0 >= keep_weight(distance)
    {
        return u8::MAX;
    }
    let lod = forced_lod().unwrap_or_else(|| match &variant.switch {
        Some((size, heights)) => {
            let tan = (vd_core::geometry::REFERENCE_VIEW_FOV_Y_RAD * 0.5).tan();
            let h = size * f64::from(scale) * lod_bias() / (2.0 * distance.max(0.1) * tan);
            heights
                .iter()
                .position(|&t| h >= t)
                .unwrap_or(heights.len())
        }
        None => LOD_TO_M
            .iter()
            .position(|&to| distance < to)
            .unwrap_or(LOD_TO_M.len()),
    });
    lod.min(levels.saturating_sub(1)) as u8
}

/// ★ THE TILED TREES (T1b): ask the workers for the tiles round the eye, take what they made, regroup the tiles whose trees
/// changed their level, place every tile's frame against the eye.
fn tiled_trees(
    (realm, body, cache, words): (
        RealmId,
        &std::sync::Arc<vd_terrain::BodyDefinition>,
        &std::sync::Arc<vd_client::artifact_book::ArtifactCache>,
        vd_terrain::substance::SubstanceWords,
    ),
    (centre, facing, eye): (DVec3, DQuat, DVec3),
    (meshes, materials): (&Assets<Mesh>, &Assets<StandardMaterial>),
    state: &mut TreeState,
    commands: &mut Commands,
    batches: &mut Query<&mut crate::tree_pass::TreeBatch>,
    uploads: &mut CrownUploads,
) {
    let w = workers();
    // (Last frame's rasters were extracted at its end.)
    uploads.pending.clear();
    let TreeState {
        variants, tiled, ..
    } = state;
    if tiled.realm != Some(realm) {
        for (_, t) in std::mem::take(&mut tiled.tiles) {
            for e in t.batches {
                commands.entity(e).despawn();
            }
        }
        tiled.asked.clear();
        tiled.retry.clear();
        tiled.realm = Some(realm);
        tiled.generation += 1;
        w.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
    tiled.frames += 1;
    let generation = tiled.generation;
    // The tiles round the eye within the reach, nearest first.
    let (face, ci, cj, n_l) = tree_cell(body, eye);
    let cell_m = tree_cell_m(body);
    // (The tiles out to the crowns' pattern's reach: the meshes' own within the trees' reach, the crowns' rasters past it.)
    let pattern = PATTERN_REACH_M.max(reach_m());
    let r = (pattern / cell_m).ceil() as i32;
    let fi = face.index();
    let mut wanted: Vec<(f64, TileId)> = Vec::new();
    for tj in (cj - r).div_euclid(TREE_TILE_CELLS)..=(cj + r).div_euclid(TREE_TILE_CELLS) {
        for ti in (ci - r).div_euclid(TREE_TILE_CELLS)..=(ci + r).div_euclid(TREE_TILE_CELLS) {
            let (i0, j0) = (ti * TREE_TILE_CELLS, tj * TREE_TILE_CELLS);
            let dx = (i0 - ci).max(ci - (i0 + TREE_TILE_CELLS)).max(0);
            let dy = (j0 - cj).max(cj - (j0 + TREE_TILE_CELLS)).max(0);
            let near = f64::from(dx).hypot(f64::from(dy)) * cell_m;
            if near <= pattern {
                wanted.push((near, (fi, ti, tj)));
            }
        }
    }
    wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let keep: std::collections::BTreeSet<TileId> = wanted.iter().map(|w| w.1).collect();
    // A tile's centre direction (its fingerprint's place).
    let centre_dir = |(_, ti, tj): TileId| {
        let at = |k: i32| {
            (f64::from(k * TREE_TILE_CELLS) + f64::from(TREE_TILE_CELLS) / 2.0) / f64::from(n_l)
                * 2.0
                - 1.0
        };
        DVec3::from_array(vd_seed::bend::direction(face, at(ti), at(tj)))
    };
    // What the workers made.
    let made: Vec<Made> = std::mem::take(
        &mut *w
            .made
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    for (g, tile, sig, trees) in made {
        if g != generation || tiled.asked.get(&tile) != Some(&sig) {
            continue;
        }
        tiled.asked.remove(&tile);
        let Some((trees, raster)) = trees else {
            tiled.retry.insert(tile, tiled.frames + TILE_RETRY_FRAMES);
            continue;
        };
        if !raster.is_empty() {
            uploads
                .pending
                .push((crown_slot(tile), std::sync::Arc::clone(&raster)));
        }
        if !keep.contains(&tile) {
            continue;
        }
        let drawn = trees
            .iter()
            .map(|t| variant_of(variants, t.height_m, t.dead, t.species))
            .collect();
        let anchor = trees.first().map_or(DVec3::ZERO, |t| t.pos);
        let frame = (generation << 48)
            ^ (u64::from(tile.0) << 40)
            ^ ((tile.1 as u32 as u64) << 20)
            ^ (tile.2 as u32 as u64 & 0xF_FFFF);
        let old = tiled.tiles.insert(
            tile,
            TileState {
                lods: Vec::new(),
                trees,
                drawn,
                sig,
                anchor,
                frame,
                grouped_at: None,
                batches: Vec::new(),
                raster: (!raster.is_empty()).then_some(raster),
            },
        );
        // The old batches stay until the new ones are made below (no frame without the tile's trees).
        if let (Some(old), Some(new)) = (old, tiled.tiles.get_mut(&tile)) {
            new.batches = old.batches;
        }
    }
    // Ask for the missing tiles, and again for a held tile whose inputs changed (read every [`TILE_CHECK_FRAMES`]).
    let check = tiled.frames.is_multiple_of(TILE_CHECK_FRAMES);
    let mut in_flight = tiled.asked.len();
    for &(_, tile) in &wanted {
        if in_flight >= TILES_IN_FLIGHT {
            break;
        }
        if tiled.asked.contains_key(&tile)
            || tiled.retry.get(&tile).is_some_and(|&at| at > tiled.frames)
        {
            continue;
        }
        let held = tiled.tiles.get(&tile).map(|t| t.sig);
        if held.is_some() && !check {
            continue;
        }
        let sig = tile_sig(cache, centre_dir(tile));
        if held == Some(sig) {
            continue;
        }
        tiled.retry.remove(&tile);
        tiled.asked.insert(tile, sig);
        in_flight += 1;
        w.jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(Job {
                generation,
                realm,
                body: std::sync::Arc::clone(body),
                cache: std::sync::Arc::clone(cache),
                words,
                tile,
                sig,
            });
        w.wake.notify_one();
    }
    // Tiles past the reach leave.
    let gone: Vec<TileId> = tiled
        .tiles
        .keys()
        .filter(|t| !keep.contains(t))
        .copied()
        .collect();
    for t in gone {
        if let Some(t) = tiled.tiles.remove(&t) {
            for e in t.batches {
                commands.entity(e).despawn();
            }
        }
    }
    // Regroup a tile made anew, or one whose trees changed their level since the eye's last read of it.
    let Tiled { tiles, reach, .. } = tiled;
    for tile in tiles.values_mut() {
        if tile
            .grouped_at
            .is_some_and(|at| (at - eye).length() < REGROUP_M)
        {
            continue;
        }
        let lods: Vec<u8> = tile
            .trees
            .iter()
            .zip(&tile.drawn)
            .map(|(t, d)| match d {
                Some((k, scale)) => lod_of(t.pos, eye, &variants[*k], *scale),
                None => u8::MAX,
            })
            .collect();
        let fresh = tile.grouped_at.is_none();
        tile.grouped_at = Some(eye);
        if !fresh && lods == tile.lods {
            continue;
        }
        tile.lods = lods;
        for e in tile.batches.drain(..) {
            commands.entity(e).despawn();
        }
        // (sub-tile, variant, level, part) → its trees, the feet against the tile's anchor.
        let mut groups: std::collections::BTreeMap<
            ([i32; 3], usize, usize, usize),
            Vec<crate::tree_pass::TreeInstance>,
        > = std::collections::BTreeMap::new();
        for ((t, d), &lod) in tile.trees.iter().zip(&tile.drawn).zip(&tile.lods) {
            let (Some((k, scale)), true) = (d, lod != u8::MAX) else {
                continue;
            };
            let lod = usize::from(lod);
            let foot = (t.pos - tile.anchor).as_vec3();
            let turn = t.turn.as_quat();
            let sub = (foot / TILE_M[lod.min(TILE_M.len() - 1)])
                .floor()
                .as_ivec3()
                .to_array();
            for i in 0..variants[*k].parts[lod].as_ref().map_or(0, Vec::len) {
                groups
                    .entry((sub, *k, lod, i))
                    .or_default()
                    .push(crate::tree_pass::TreeInstance {
                        foot_scale: [foot.x, foot.y, foot.z, *scale],
                        turn: [turn.x, turn.y, turn.z, turn.w],
                    });
            }
        }
        for ((_, k, lod, i), instances) in groups {
            let Some((mesh, material)) = variants[k].parts[lod]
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
                cutout: matches!(m.alpha_mode, AlphaMode::Mask(_)),
                double_sided: m.double_sided,
            };
            // The bound: every foot ± the mesh's reach from its origin at the tree's scale.
            let r = *reach.entry(mesh.id()).or_insert_with(|| {
                match meshes
                    .get(&mesh)
                    .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
                {
                    Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p
                        .iter()
                        .map(|v| Vec3::from(*v).length())
                        .fold(0.0, f32::max),
                    _ => 40.0,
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
                })
                .id();
            tile.batches.push(e);
        }
    }
    // Every tile's frame against the eye this frame.
    for tile in tiles.values() {
        let o = centre + facing * tile.anchor;
        let origin = Vec3::new(o.x as f32, o.y as f32, o.z as f32);
        let up = (facing * tile.anchor.normalize()).as_vec3();
        for &e in &tile.batches {
            if let Ok(mut b) = batches.get_mut(e) {
                b.origin = origin;
                b.facing = facing.as_quat();
                b.up = up;
            }
        }
    }
    uploads.table = crown_table_bytes(body, (eye, facing), &tiled.tiles);
    if tiled.frames.is_multiple_of(240) {
        tracing::info!(
            tiles = tiled.tiles.len(),
            wanted = wanted.len(),
            asked = tiled.asked.len(),
            trees = tiled.tiles.values().map(|t| t.trees.len()).sum::<usize>(),
            drawn = tiled
                .tiles
                .values()
                .map(|t| t.lods.iter().filter(|&&l| l != u8::MAX).count())
                .sum::<usize>(),
            batches = tiled.tiles.values().map(|t| t.batches.len()).sum::<usize>(),
            "T1b: the trees' tiles"
        );
    }
}
