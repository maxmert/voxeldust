//! ★ STEP 3b's FIRST TRY — THE OWNER'S CONIFERS ON THE DRAWN GROUND (ruling B284; client-only, behind `VD_TREES`, off by
//! default; nothing crosses, no host reads it).
//!
//! `VD_TREES=<folder>`: the owner's NatureManufacture fir (`Fir_06_Forest`, the Mountain Trees pack, outside git) converted to
//! glTF by Blender (`fir_06_forest_lod0..3.gltf`, each the bark and needle primitives; the pack's Unity maps repacked for
//! glTF). Around the eye, on every land point whose 8 km node's cover law (`vd_terrain::substance::CoverClimate::cover`) names
//! CONIFER FOREST, a tree stands in each cell of a [`SPACING_M`] chart lattice with the cover's share as its chance, at a hashed
//! place in its cell, on the drawn ground (`vd_client::chunks::drawn_field_m` at rung 0: its distance from the body's centre), upright along the radial, turned by
//! the hash; its level of detail by its distance ([`LOD_TO_M`]).
//!
//! The try's interims, to be replaced by the 3b design's laws: the spacing (one tree to a crown's width, the canopy closed —
//! a stand's density law owed), one species and one size, the node's cover (the 16 m cells' ecotone owed), no far form past
//! [`REACH_M`] (the ground's texture canopy stands there), the engine's standard material (no wind, no translucency).

use bevy::prelude::{
    AlphaMode, AssetServer, Assets, Commands, Component, Entity, Handle, Local, Mesh, Mesh3d,
    MeshMaterial3d, Query, Res, ResMut, StandardMaterial, Transform, Vec3, With,
};
use vd_core::glam::{DMat3, DQuat, DVec3};
use vd_core::pose::RealmId;

/// The switch: the trees' folder.
const TREES_ENV: &str = "VD_TREES";

/// The trees' folder, when the switch names one.
pub(crate) fn trees_dir() -> Option<&'static str> {
    static DIR: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| std::env::var(TREES_ENV).ok());
    DIR.as_deref()
}

/// The lattice's cell, metres: one tree to a crown's width (the fir's crown ~8 m), the canopy closed — a NAMED INTERIM.
const SPACING_M: f64 = 8.0;
/// How far from the eye trees stand, metres.
const REACH_M: f64 = 400.0;
/// Each level of detail's outer distance, metres (the last reaches [`REACH_M`]).
const LOD_TO_M: [f64; 3] = [60.0, 150.0, 300.0];
/// The eye's height over the body's radius under which trees are placed, metres (the highest ground of a planet stands ~10 km
/// over it; the trees' reach is far smaller).
const EYE_OVER_RADIUS_M: f64 = 30_000.0;
/// The frames between two placings while the eye stands.
const REPLACE_FRAMES: u64 = 240;
/// The eye's move, metres, that places the trees again.
const REPLACE_M: f64 = 25.0;

/// A placed tree's part.
#[derive(Component)]
pub(crate) struct TryTree;

/// The try's trees: the loaded levels, their parts once here, and the placed parts.
#[derive(Default)]
pub(crate) struct TreeState {
    gltf: Vec<Handle<bevy::gltf::Gltf>>,
    /// Each level's parts (mesh, material), once its glTF and materials are here.
    parts: Vec<Option<Vec<(Handle<Mesh>, Handle<StandardMaterial>)>>>,
    /// Where the trees were placed from: the realm and the eye in its frame.
    anchor: Option<(RealmId, DVec3)>,
    placed: Vec<(Entity, DVec3, DQuat)>,
    /// Each node's cover (conifer's share; nought for any other form), read once.
    cover: std::collections::BTreeMap<u32, f64>,
    /// Frames since the trees were last placed, and the last placing's fingerprint.
    frames: u64,
    print: u64,
}

/// ★ THE TREES (the try): load the levels, make their materials, place the trees round the eye on its realm's drawn ground by
/// the cover law, and carry every part with its realm's drawn centre and facing each frame.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn place_trees(
    terrain: Res<crate::terrain::Terrain>,
    asset_server: Res<AssetServer>,
    gltfs: Res<Assets<bevy::gltf::Gltf>>,
    gltf_meshes: Res<Assets<bevy::gltf::GltfMesh>>,
    gltf_materials: Res<Assets<bevy::gltf::GltfMaterial>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut state: Local<TreeState>,
    mut commands: Commands,
    mut placed_tf: Query<&mut Transform, With<TryTree>>,
) {
    let Some(dir) = trees_dir() else {
        return;
    };
    if state.gltf.is_empty() {
        let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .map(|e| {
                e.filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "gltf"))
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        for path in names {
            let p = path.to_string_lossy().into_owned();
            state
                .gltf
                .push(asset_server.load_builder().override_unapproved().load(p));
            state.parts.push(None);
        }
        tracing::info!(%dir, levels = state.gltf.len(), "STEP 3b's TRY: the owner's firs on the drawn ground");
    }
    // Each level's parts, once its glTF, mesh and materials are here.
    for k in 0..state.gltf.len() {
        if state.parts[k].is_some() {
            continue;
        }
        let Some(mesh) = gltfs
            .get(&state.gltf[k])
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
            state.parts[k] = Some(parts);
        }
    }
    if state.parts.is_empty() || state.parts.iter().any(Option::is_none) {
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
    // Placed again when the eye moves, and every [`REPLACE_FRAMES`] frames (the climate record and the fine ground arrive after
    // the first frames; a placing that changes nothing spawns nothing).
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
        let spots = spots(&body, cache, words, eye, &mut state.cover);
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
        for (pos, rot, distance) in spots {
            let lod = LOD_TO_M
                .iter()
                .position(|&to| distance < to)
                .unwrap_or(LOD_TO_M.len())
                .min(state.parts.len() - 1);
            for (mesh, material) in state.parts[lod].clone().unwrap_or_default() {
                let e = commands
                    .spawn((
                        Mesh3d(mesh),
                        MeshMaterial3d(material),
                        Transform::IDENTITY,
                        TryTree,
                    ))
                    .id();
                state.placed.push((e, pos, rot));
            }
        }
        tracing::info!(
            trees = state.placed.len(),
            "STEP 3b's TRY: tree parts placed"
        );
    }
    for &(e, pos, rot) in &state.placed {
        if let Ok(mut tf) = placed_tf.get_mut(e) {
            let p = centre + facing * pos;
            *tf = Transform {
                translation: Vec3::new(p.x as f32, p.y as f32, p.z as f32),
                rotation: (facing * rot).as_quat(),
                scale: Vec3::ONE,
            };
        }
    }
}

/// The trees round the eye `eye` (the body's frame): each one's foot, turn and distance from the eye.
fn spots(
    body: &vd_terrain::BodyDefinition,
    cache: &vd_client::artifact_book::ArtifactCache,
    words: vd_terrain::substance::SubstanceWords,
    eye: DVec3,
    cover: &mut std::collections::BTreeMap<u32, f64>,
) -> Vec<(DVec3, DQuat, f64)> {
    let Some(lattice) = body.macro_lattice() else {
        return Vec::new();
    };
    let radius = body.radius_m();
    let sea = f64::from(cache.head.sea_m);
    let d = eye.normalize();
    let face = vd_seed::bend::face_of(d.to_array());
    let (t, s) = vd_seed::bend::face_coords(face, d.to_array());
    let (u0, v0) = (vd_seed::bend::unbend(t), vd_seed::bend::unbend(s));
    // The chart's step for the spacing (a face spans a quarter circle, near uniform once unbent).
    let step = SPACING_M / (radius * std::f64::consts::FRAC_PI_2) * 2.0;
    let n = (REACH_M / SPACING_M).ceil() as i64 + 1;
    let (ci, cj) = (
        ((u0 + 1.0) / step).floor() as i64,
        ((v0 + 1.0) / step).floor() as i64,
    );
    let edge = lattice.edge as i32;
    let tiles = cache.tiles();
    let ctx = vd_terrain::substance::Context {
        lattice: &lattice,
        rows: &**tiles,
        sea_m: cache.head.sea_m,
        words,
    };
    let climate = cache
        .wind()
        .and_then(|w| vd_terrain::substance::CoverClimate::new(w, &words, cache.head.sea_m));
    let unit = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    let mut out = Vec::new();
    // The try's counts: cells in reach, by the reason each was left.
    let mut counts = [0u32; 4];
    for j in (cj - n)..=(cj + n) {
        for i in (ci - n)..=(ci + n) {
            let h = hash(face as u64, i, j, cache.head.digest[1]);
            let (a, b, turn, roll) = (unit_of(h, 0), unit_of(h, 1), unit_of(h, 2), unit_of(h, 3));
            let (u, v) = (-1.0 + (i as f64 + a) * step, -1.0 + (j as f64 + b) * step);
            if !(-1.0..1.0).contains(&u) || !(-1.0..1.0).contains(&v) {
                continue;
            }
            let up = DVec3::from_array(vd_seed::bend::direction(face, u, v)).normalize();
            // (Along the ground at the eye's own height: a body's ground stands kilometres off its radius.)
            let distance = (up * eye.length() - eye).length();
            if distance > REACH_M + 100.0 {
                continue;
            }
            let node_of =
                |c: f64| (((c + 1.0) / 2.0 * f64::from(edge)).floor() as i32).clamp(0, edge - 1);
            let node = lattice.index(face, node_of(u), node_of(v));
            let share = *cover.entry(node).or_insert_with(|| {
                let Some(c) = &climate else {
                    return 0.0;
                };
                let Some(row) = ctx.rows.row(node) else {
                    return 0.0;
                };
                let Some(vd_terrain::substance::Ground::Land(land)) =
                    vd_terrain::substance::node(&ctx, node, None)
                else {
                    return 0.0;
                };
                let g = lattice.direction(node).map(|x| x.raw() as f64 / unit);
                let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                let dir = g.map(|x| vd_terrain::gf::Gf::from_f64(x / len));
                match c.cover(dir, row, &land) {
                    Some(c) if c.form == vd_terrain::substance::LifeForm::Conifer => c.share.to_f64(),
                    Some(c) => {
                        tracing::info!(node, form = ?c.form, share = c.share.to_f64(), "STEP 3b's TRY: a node not conifer");
                        0.0
                    }
                    None => 0.0,
                }
            });
            counts[0] += 1;
            if roll >= share {
                continue;
            }
            let Some(z) = vd_client::chunks::drawn_field_m(body, Some(cache), up.to_array(), 0)
            else {
                counts[1] += 1;
                continue;
            };
            // (The drawn field is the ground's distance from the body's centre.)
            if z <= radius + sea {
                counts[2] += 1;
                continue;
            }
            counts[3] += 1;
            let pos = up * z;
            let east = DVec3::Z.cross(up).try_normalize().unwrap_or(DVec3::X);
            let north = up.cross(east);
            let angle = turn * std::f64::consts::TAU;
            let x = east * angle.cos() + north * angle.sin();
            let rot = DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up)));
            out.push((pos, rot, (pos - eye).length()));
        }
    }
    tracing::info!(
        ?counts,
        nodes = cover.len(),
        conifer_nodes = cover.values().filter(|&&v| v > 0.0).count(),
        climate = climate.is_some(),
        sea,
        "STEP 3b's TRY: cells in reach, without ground, under the sea, kept"
    );
    out
}

/// A lattice cell's hash (SplitMix64 of the face, the cell and the world's salt).
fn hash(face: u64, i: i64, j: i64, salt: u64) -> u64 {
    let mut z = salt
        ^ face.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (j as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The `k`-th unit draw of a hash, in `[0, 1)`.
fn unit_of(h: u64, k: u32) -> f64 {
    let mut z = h.wrapping_add(u64::from(k + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}
