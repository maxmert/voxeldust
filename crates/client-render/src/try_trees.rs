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
        let spots = law_trees(&body, cache, words, eye, &mut state.stands);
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
        tracing::info!(
            parts = state.placed.len(),
            per_variant = ?state.variants.iter().map(|v| v.name.as_str()).zip(counts).collect::<Vec<_>>(),
            "STEP 3b's TRY: the law's trees placed"
        );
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
    let cell_m = 2.0 * radius * std::f64::consts::FRAC_PI_2 / f64::from(n_l);
    let r = (reach_m() / cell_m).ceil() as i32;
    let tiles = cache.tiles();
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: cache.head.sea_m,
        words,
    };
    let mut stands_at = |c: vd_terrain::fine::points::CellId| {
        let face = vd_seed::bend::Face::from_index(c.face).unwrap_or(face);
        forest::nodes_around(&lattice, face, forest::TREE_RUNG, (c.i, c.j)).map(|(n, w)| {
            (
                *stands
                    .entry(n)
                    .or_insert_with(|| forest::node_stand(&ctx, &plants, n)),
                w,
            )
        })
    };
    let trees = forest::trees_in(
        (&level, Gf::from_f64(radius)),
        face,
        (ci - r, ci + r, cj - r, cj + r),
        &mut stands_at,
        &|_d| Gf::ONE,
    );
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
