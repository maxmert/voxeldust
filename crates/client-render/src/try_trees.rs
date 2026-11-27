//! ★ STEP 3b's TRY — THE OWNER'S FIRS PLACED BY THE FOREST LAW (rulings B284–B286; client-only, behind `VD_TREES`, off by
//! default; nothing crosses, no host reads it). The look of T0's law before T1's drawing (the design
//! `docs/investigation/2026-11-25/forest_by_law_design.md`).
//!
//! `VD_TREES=<folder>`: the owner's NatureManufacture firs (the Mountain Trees pack, outside git) converted to glTF by Blender
//! (`<variant>_lod<k>.gltf`: `fir_01_plant`, `fir_02_small`, `fir_03_medium`, `fir_06_forest`, `fir_08_dead_forest`; each the
//! bark and needle primitives). Around the eye, the trees of `vd_terrain::forest::trees_in` — the hashed Matérn points at the
//! 2 m rung, each kept with its stand's chance, its stand drawn among the four nodes round it, its size by the stand's
//! old-growth curve, dead by the snags' share — each on the drawn ground (`vd_client::chunks::drawn_field_m` at rung 0),
//! upright along the radial, turned by its own draw; drawn as the pack's variant nearest its height scaled to it exactly
//! (B286 item 4; the dead as the dead fir), its level of detail by its distance ([`LOD_TO_M`]).
//!
//! The try's interims (T1 replaces them): the point's own ground share one on all land over the sea (the soil law's bare cells,
//! the river's ground and the ecotone's 16 m cells owed), the engine's standard material and its entity per part (no instanced
//! pass, no foot morph, no wind), no far fold past [`REACH_M`].

use bevy::prelude::{
    AlphaMode, AssetServer, Assets, Commands, Component, Entity, Handle, Local, Mesh, Mesh3d,
    MeshMaterial3d, Query, Res, ResMut, StandardMaterial, Transform, Vec3, With,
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
/// Each level of detail's outer distance, metres (the last reaches [`REACH_M`]).
const LOD_TO_M: [f64; 3] = [60.0, 150.0, 300.0];
/// The eye's height over the body's radius under which trees are placed, metres.
const EYE_OVER_RADIUS_M: f64 = 30_000.0;
/// The frames between two placings while the eye stands (the climate record and the fine ground arrive after the first ones).
const REPLACE_FRAMES: u64 = 240;
/// The eye's move, metres, that places the trees again.
const REPLACE_M: f64 = 25.0;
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

/// The reach drawn, metres.
fn reach_m() -> f64 {
    std::env::var("VD_TREES_REACH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(REACH_M)
}

/// A placed tree's part.
#[derive(Component)]
pub(crate) struct TryTree;

/// One of the pack's variants: its name, whether it is the dead fir, its levels' glTFs and parts, its own height (metres).
struct Variant {
    name: String,
    dead: bool,
    /// The law's kinds this variant draws (by its pack's name).
    kinds: Vec<forest::Species>,
    levels: Vec<Handle<bevy::gltf::Gltf>>,
    parts: Vec<Option<Vec<(Handle<Mesh>, Handle<StandardMaterial>)>>>,
    height_m: Option<f64>,
}

/// The try's trees.
#[derive(Default)]
pub(crate) struct TreeState {
    variants: Vec<Variant>,
    /// Where the trees were placed from: the realm and the eye in its frame.
    anchor: Option<(RealmId, DVec3)>,
    /// The placed parts: entity, foot, turn, scale.
    placed: Vec<(Entity, DVec3, DQuat, f32)>,
    /// ★ T1a (`crate::tree_pass`, `VD_TREE_PASS=1`): the batches' entities, their trees' feet relative to the anchor.
    batches: Vec<Entity>,
    /// Each node's stand, read once.
    stands: std::collections::BTreeMap<u32, Option<Stand>>,
    frames: u64,
    print: u64,
}

/// ★ THE TREES (the try): load the variants, make their materials, place the law's trees round the eye on its realm's drawn
/// ground, and carry every part with its realm's drawn centre and facing each frame.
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
    mut placed_tf: Query<&mut Transform, With<TryTree>>,
    mut batches: Query<&mut crate::tree_pass::TreeBatch>,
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
    state.frames += 1;
    let moved = state
        .anchor
        .is_none_or(|(r, at)| r != realm || (at - eye).length() > REPLACE_M)
        || state.frames.is_multiple_of(REPLACE_FRAMES);
    if moved {
        let (Some(body), Some(cache)) = (terrain.lane.body(realm), terrain.lane.artifact(realm))
        else {
            return;
        };
        let Some(words) = terrain.lane.parents().details().nodes().words(realm) else {
            return;
        };
        if cache.wind().is_none() {
            return;
        }
        let spots = law_trees(realm, &body, cache, words, eye, &mut state.stands);
        let print = spots.iter().fold(spots.len() as u64, |h, (p, ..)| {
            h.rotate_left(5)
                ^ (p.x.round() as i64 as u64)
                ^ (p.y.round() as i64 as u64).rotate_left(21)
                ^ (p.z.round() as i64 as u64).rotate_left(42)
        });
        state.anchor = Some((realm, eye));
        if print == state.print && !state.placed.is_empty() {
            return;
        }
        state.print = print;
        for (e, ..) in state.placed.drain(..) {
            commands.entity(e).despawn();
        }
        for e in state.batches.drain(..) {
            commands.entity(e).despawn();
        }
        let batched = crate::tree_pass::on();
        // (128 m tile, variant, level, part) → its trees, the feet relative to the anchor (the eye where they were placed): a
        // batch per tile so the views cull it.
        let mut groups: std::collections::BTreeMap<
            ([i32; 3], usize, usize, usize),
            Vec<crate::tree_pass::TreeInstance>,
        > = std::collections::BTreeMap::new();
        let mut counts = vec![0usize; state.variants.len()];
        for (pos, rot, distance, height, is_dead, species) in spots {
            // The variant of the tree's own kind and life nearest its law height (none: a kind the packs lack, drawn as
            // nothing — a named gap), scaled to it exactly.
            let Some(k) = (0..state.variants.len())
                .filter(|&k| {
                    let v = &state.variants[k];
                    v.dead == is_dead && v.kinds.contains(&species)
                })
                .min_by(|&a, &b| {
                    let d = |k: usize| (state.variants[k].height_m.unwrap_or(1.0) - height).abs();
                    d(a).total_cmp(&d(b))
                })
            else {
                continue;
            };
            counts[k] += 1;
            let v = &state.variants[k];
            let scale = (height / v.height_m.unwrap_or(height)) as f32;
            let last = v.parts.len() - 1;
            let lod = forced_lod()
                .unwrap_or_else(|| {
                    LOD_TO_M
                        .iter()
                        .position(|&to| distance < to)
                        .unwrap_or(LOD_TO_M.len())
                })
                .min(last);
            if batched {
                let foot = (pos - eye).as_vec3();
                let turn = rot.as_quat();
                for i in 0..v.parts[lod].as_ref().map_or(0, Vec::len) {
                    let tile = (foot / TILE_M[lod.min(TILE_M.len() - 1)])
                        .floor()
                        .as_ivec3()
                        .to_array();
                    groups.entry((tile, k, lod, i)).or_default().push(
                        crate::tree_pass::TreeInstance {
                            foot_scale: [foot.x, foot.y, foot.z, scale],
                            turn: [turn.x, turn.y, turn.z, turn.w],
                        },
                    );
                }
                continue;
            }
            for (mesh, material) in v.parts[lod].clone().unwrap_or_default() {
                let e = commands
                    .spawn((
                        Mesh3d(mesh),
                        MeshMaterial3d(material),
                        Transform::IDENTITY,
                        TryTree,
                    ))
                    .id();
                state.placed.push((e, pos, rot, scale));
            }
        }
        for ((_, k, lod, i), instances) in groups {
            let Some((mesh, material)) = state.variants[k].parts[lod]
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
            let reach = match meshes
                .get(&mesh)
                .and_then(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
            {
                Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p
                    .iter()
                    .map(|v| Vec3::from(*v).length())
                    .fold(0.0, f32::max),
                _ => 40.0,
            };
            let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for t in &instances {
                let f = Vec3::new(t.foot_scale[0], t.foot_scale[1], t.foot_scale[2]);
                let r = reach * t.foot_scale[3];
                lo = lo.min(f - Vec3::splat(r));
                hi = hi.max(f + Vec3::splat(r));
            }
            let e = commands
                .spawn(crate::tree_pass::TreeBatch {
                    mesh,
                    look,
                    instances: instances.into(),
                    origin: Vec3::ZERO,
                    facing: bevy::math::Quat::IDENTITY,
                    frame: state.print,
                    bounds: (lo, hi),
                })
                .id();
            state.batches.push(e);
        }
        tracing::info!(
            batches = state.batches.len(),
            parts = state.placed.len(),
            per_variant = ?state.variants.iter().map(|v| v.name.as_str()).zip(counts).collect::<Vec<_>>(),
            "STEP 3b's TRY: the law's trees placed"
        );
    }
    // The batches' frame: the anchor against the eye this frame, the realm's facing.
    if let Some((_, anchor)) = state.anchor {
        let o = centre + facing * anchor;
        for &e in &state.batches {
            if let Ok(mut b) = batches.get_mut(e) {
                b.origin = Vec3::new(o.x as f32, o.y as f32, o.z as f32);
                b.facing = facing.as_quat();
            }
        }
    }
    for &(e, pos, rot, scale) in &state.placed {
        if let Ok(mut tf) = placed_tf.get_mut(e) {
            let p = centre + facing * pos;
            *tf = Transform {
                translation: Vec3::new(p.x as f32, p.y as f32, p.z as f32),
                rotation: (facing * rot).as_quat(),
                scale: Vec3::splat(scale),
            };
        }
    }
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
            }),
        }
    }
    tracing::info!(%dir, variants = state.variants.len(), "STEP 3b's TRY: the owner's firs placed by the forest law");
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

/// The law's trees round the eye `eye` (the body's frame): each one's foot, turn, distance from the eye, height (m), whether it
/// stands dead and its kind.
fn law_trees(
    realm: vd_core::pose::RealmId,
    body: &vd_terrain::BodyDefinition,
    cache: &vd_client::artifact_book::ArtifactCache,
    words: vd_terrain::substance::SubstanceWords,
    eye: DVec3,
    stands: &mut std::collections::BTreeMap<u32, Option<Stand>>,
) -> Vec<(DVec3, DQuat, f64, f64, bool, forest::Species)> {
    let Some(lattice) = body.macro_lattice() else {
        return Vec::new();
    };
    let Some(plants) = cache
        .wind()
        .and_then(|w| vd_terrain::substance::CoverClimate::new(w, &words, cache.head.sea_m))
    else {
        return Vec::new();
    };
    let radius = body.radius_m();
    let n_l = body.ladder().cells_per_edge(forest::TREE_RUNG);
    let Some(level) = vd_terrain::fine::points::Level::new(body.seed(), forest::TREE_LEVEL_ID, n_l)
    else {
        return Vec::new();
    };
    let d = eye.normalize();
    let face = vd_seed::bend::face_of(d.to_array());
    let (t, s) = vd_seed::bend::face_coords(face, d.to_array());
    let cell = |c: f64| ((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(n_l)).floor() as i32;
    let (ci, cj) = (cell(t), cell(s));
    // A face's edge is a quarter circle: a cell R·(π/2)/n on a side (the search square was twice too small before).
    let cell_m = radius * std::f64::consts::FRAC_PI_2 / f64::from(n_l);
    let r = (reach_m() / cell_m).ceil() as i32;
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
        (ci - r, ci + r, cj - r, cj + r),
        &mut stands_at,
        (&mut local_at, edge),
        // ★ THE SEED SHADOWS AND THE YOUNG TREES ROUND THEIR PARENTS (B295–B296, the default with the canopy law;
        // `VD_TREE_CLUMP=0` a run's control): the trees gathered round their canopy parents, the mean kept.
        canopy && !std::env::var("VD_TREE_CLUMP").is_ok_and(|v| v.trim() == "0"),
    );
    if canopy {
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
    trees
        .iter()
        .filter_map(|t| {
            let up = DVec3::from_array(t.dir.map(|x| x.raw() as f64 / unit)).normalize();
            let ground = vd_client::chunks::drawn_field_m(body, Some(cache), up.to_array(), 0)?;
            if ground <= sea {
                return None;
            }
            let pos = up * ground;
            let distance = (pos - eye).length();
            if distance > reach_m() {
                return None;
            }
            let foot = eye.normalize() * ground;
            if (pos - foot).length() < clear_m() {
                return None;
            }
            let east = DVec3::Z.cross(up).try_normalize().unwrap_or(DVec3::X);
            let north = up.cross(east);
            let angle = t.turn.to_f64() * std::f64::consts::TAU;
            let x = east * angle.cos() + north * angle.sin();
            let rot = DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up)));
            Some((pos, rot, distance, t.height_m.to_f64(), t.dead, t.species))
        })
        .collect()
}
