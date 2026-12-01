//! ★ B213's TRY — THE OWNER'S MOUNTAIN ASSETS PLACED BY LAW (client-only, each behind its own switch; off by default).
//!
//! `VD_STAMPS=<folder>`: the terrain stamps (`*.u16`, square 16-bit heights, written by the try's import from the owner's
//! NatureManufacture pack, kept outside git) loaded once at the start and handed to [`vd_client::stamps`], which blends them
//! into the drawn ground.

/// The stamps' folder.
const STAMPS_ENV: &str = "VD_STAMPS";

/// Loads the stamps once, before the app starts, when `VD_STAMPS` names their folder.
pub(crate) fn load_stamps() {
    let Ok(dir) = std::env::var(STAMPS_ENV) else {
        return;
    };
    let mut names: Vec<std::path::PathBuf> = match std::fs::read_dir(&dir) {
        Ok(entries) => entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "u16"))
            .collect(),
        Err(e) => {
            tracing::warn!(%dir, %e, "B213's TRY: the stamps' folder could not be read; no stamps");
            return;
        }
    };
    names.sort();
    let stamps: Vec<vd_client::stamps::Stamp> = names
        .iter()
        .filter_map(|path| {
            let bytes = std::fs::read(path).ok()?;
            let heights: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect();
            let side = (heights.len() as f64).sqrt() as usize;
            if side * side != heights.len() || side < 2 {
                return None;
            }
            let mean = heights.iter().map(|&h| f64::from(h)).sum::<f64>()
                / heights.len() as f64
                / 65_535.0;
            Some(vd_client::stamps::Stamp {
                side,
                heights,
                mean,
            })
        })
        .collect();
    tracing::info!(%dir, count = stamps.len(), "B213's TRY: the owner's stamps blend into the drawn ground");
    vd_client::stamps::install(stamps);
}

/// The mountain meshes' folder (`*.glb`, one mesh and one material each, the origin at the base's centre, Y up).
const MOUNTAINS_ENV: &str = "VD_MOUNTAIN_MESHES";

/// How many macro nodes about the eye's foot, each way, carry a mesh.
const MOUNTAIN_REACH_NODES: i32 = 5;

/// The mountain meshes' folder, when the switch names one.
pub(crate) fn mountains_dir() -> Option<&'static str> {
    static DIR: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| std::env::var(MOUNTAINS_ENV).ok());
    DIR.as_deref()
}

/// ★ THE IO THREADS' STACK, bytes (2026-12-01; MEASURED): the engine's glTF loader waits inside a task scope on its IO thread
/// (`GltfLoader::load_gltf` → `TaskPool::scope` → `block_on`), and while it waits that thread's executor runs the next queued
/// load inline — another glTF, which waits the same way — so every model queued at once nests one more loader on one stack.
/// A view that first asks for many plant and rock models (the far ridge over the gully, 1.2 km up; a savanna from 270 m)
/// overflowed the default 2 MiB and aborted the client (`IO Task Pool (2)` in the crash report, both before and after slice
/// V4); with 64 MiB the same view loads whole. Virtual memory only: a stack's pages are committed as they are touched.
pub(crate) const IO_THREAD_STACK_BYTES: usize = 64 * 1024 * 1024;

/// ★ THE IO POOL MADE BEFORE THE ENGINE'S (`bevy_app`'s `TaskPoolPlugin` takes a pool that exists, `IoTaskPool::get_or_init`):
/// the engine's own thread rule (a quarter of the cores, at least one, at most four; its `TaskPoolOptions` default) with
/// [`IO_THREAD_STACK_BYTES`] of stack. Called before the app is built.
pub(crate) fn io_pool() {
    let total = bevy::tasks::available_parallelism().max(1);
    let quarter = total as f64 * 0.25;
    let threads = (quarter.round() as usize).min(total).clamp(1, 4);
    bevy::tasks::IoTaskPool::get_or_init(|| {
        bevy::tasks::TaskPoolBuilder::default()
            .num_threads(threads)
            .thread_name("IO Task Pool".to_string())
            .stack_size(IO_THREAD_STACK_BYTES)
            .build()
    });
}

/// The asset plugin: the engine's default, but with the try's meshes' own loads let through from outside the assets'
/// folder (`Deny`: only a load that overrides it) while the switch names a folder.
pub(crate) fn asset_plugin() -> bevy::asset::AssetPlugin {
    bevy::asset::AssetPlugin {
        // (Step 3b's try: a glTF's own textures load as nested paths outside the folder, which no override reaches, so the
        // trees' switch lets every path through for its run.)
        unapproved_path_mode: if crate::try_trees::trees_dir().is_some() {
            bevy::asset::UnapprovedPathMode::Allow
        } else if mountains_dir().is_some() {
            bevy::asset::UnapprovedPathMode::Deny
        } else {
            bevy::asset::UnapprovedPathMode::default()
        },
        ..Default::default()
    }
}

/// A placed mountain mesh.
#[derive(bevy::prelude::Component)]
pub(crate) struct TryMountain;

/// The try's meshes: the loaded six and the placed ones by realm and node.
#[derive(Default)]
pub(crate) struct MountainState {
    loaded: Vec<(
        bevy::prelude::Handle<bevy::prelude::Mesh>,
        bevy::prelude::Handle<bevy::gltf::GltfMaterial>,
    )>,
    /// Each mesh's standard material, made from its glTF material once that is here.
    standard: Vec<Option<bevy::prelude::Handle<bevy::prelude::StandardMaterial>>>,
    frames: Box<u64>,
    placed: std::collections::BTreeMap<
        (vd_core::pose::RealmId, u32),
        (
            bevy::prelude::Entity,
            vd_core::glam::DVec3,
            vd_core::glam::DQuat,
            f64,
        ),
    >,
}

/// ★ THE MOUNTAIN MESHES BY LAW (B213's try, `VD_MOUNTAIN_MESHES`): over each drawn body with an artifact, one of the
/// owner's sculpted mountains on every macro node within [`MOUNTAIN_REACH_NODES`] of the eye's foot whose rows' range over
/// its 3 × 3 neighbourhood reaches [`vd_client::stamps::MOUNTAIN_FROM_M`]: picked and turned by a hash of the node, scaled so
/// its height is that range, its base on the neighbourhood's lowest row. Placed after the chunks, by the same drawn centre
/// and facing.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
pub(crate) fn place_mountains(
    terrain: bevy::prelude::Res<crate::terrain::Terrain>,
    asset_server: bevy::prelude::Res<bevy::prelude::AssetServer>,
    meshes: bevy::prelude::Res<bevy::prelude::Assets<bevy::prelude::Mesh>>,
    gltf_materials: bevy::prelude::Res<bevy::prelude::Assets<bevy::gltf::GltfMaterial>>,
    mut materials: bevy::prelude::ResMut<bevy::prelude::Assets<bevy::prelude::StandardMaterial>>,
    mut state: bevy::prelude::Local<MountainState>,
    mut commands: bevy::prelude::Commands,
    mut placed_tf: bevy::prelude::Query<
        &mut bevy::prelude::Transform,
        bevy::prelude::With<TryMountain>,
    >,
) {
    use vd_core::glam::{DMat3, DQuat, DVec3};
    // The stamps' own counts, every ten seconds or so (B213's try): held rows, the coarser level, the law's ground.
    *state.frames += 1;
    if vd_client::stamps::installed().is_some() && (*state.frames).is_multiple_of(600) {
        use std::sync::atomic::Ordering::Relaxed;
        tracing::info!(
            stamped = vd_client::stamps::STAMPED.load(Relaxed),
            on_the_coarser_level = vd_client::stamps::STAMPED_COARSE.load(Relaxed),
            unstamped = vd_client::stamps::UNSTAMPED.load(Relaxed),
            "B213's TRY: the stamps' cells"
        );
    }
    let Some(dir) = mountains_dir() else {
        return;
    };
    if state.loaded.is_empty() {
        let mut names: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
            .map(|e| {
                e.filter_map(Result::ok)
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "glb"))
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        for path in names {
            let p = path.to_string_lossy().into_owned();
            let mesh = asset_server
                .load_builder()
                .override_unapproved()
                .load(format!("{p}#Mesh0/Primitive0"));
            let material = asset_server
                .load_builder()
                .override_unapproved()
                .load(format!("{p}#Material0"));
            state.loaded.push((mesh, material));
            state.standard.push(None);
        }
        tracing::info!(%dir, count = state.loaded.len(), "B213's TRY: the owner's mountain meshes placed by law");
    }
    // Each glTF material as the engine's standard one, once it is here.
    for k in 0..state.loaded.len() {
        if state.standard[k].is_none()
            && let Some(g) = gltf_materials.get(&state.loaded[k].1)
        {
            let m = materials.add(bevy::prelude::StandardMaterial {
                base_color: g.base_color,
                base_color_texture: g.base_color_texture.clone(),
                normal_map_texture: g.normal_map_texture.clone(),
                occlusion_texture: g.occlusion_texture.clone(),
                perceptual_roughness: g.perceptual_roughness,
                metallic: g.metallic,
                ..Default::default()
            });
            state.standard[k] = Some(m);
        }
    }
    // Each mesh's height once it is here.
    let heights: Vec<Option<f64>> = state
        .loaded
        .iter()
        .map(|(m, _)| {
            match meshes
                .get(m)?
                .attribute(bevy::prelude::Mesh::ATTRIBUTE_POSITION)?
            {
                bevy::mesh::VertexAttributeValues::Float32x3(v) => {
                    let (lo, hi) = v.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
                        (lo.min(p[1]), hi.max(p[1]))
                    });
                    Some(f64::from(hi - lo))
                }
                _ => None,
            }
        })
        .collect();
    let mut keep = std::collections::BTreeSet::new();
    for (realm, centre, facing) in terrain.drawn_placements() {
        let (Some(body), Some(cache)) = (terrain.lane.body(realm), terrain.lane.artifact(realm))
        else {
            continue;
        };
        let Some(lattice) = body.macro_lattice() else {
            continue;
        };
        let Some(rows) = cache.rough_at_rung(&lattice, 0) else {
            continue;
        };
        let eye = facing.inverse() * -centre;
        let radius = body.radius_m();
        if eye.length() - radius > 50_000.0 {
            continue;
        }
        let d = eye.normalize();
        let face = vd_seed::bend::face_of(d.to_array());
        let (t, s) = vd_seed::bend::face_coords(face, d.to_array());
        let edge = lattice.edge as i32;
        let node_of = |c: f64| {
            (((vd_seed::bend::unbend(c) + 1.0) / 2.0 * f64::from(edge)).floor() as i32)
                .clamp(0, edge - 1)
        };
        let (fi, fj) = (node_of(t), node_of(s));
        for nj in (fj - MOUNTAIN_REACH_NODES)..=(fj + MOUNTAIN_REACH_NODES) {
            for ni in (fi - MOUNTAIN_REACH_NODES)..=(fi + MOUNTAIN_REACH_NODES) {
                if ni < 0 || nj < 0 || ni >= edge || nj >= edge {
                    continue;
                }
                let node = lattice.index(face, ni, nj);
                let Some(z) = rows.z_m(node) else {
                    continue;
                };
                let around: Vec<i16> = lattice
                    .neighbours(node)
                    .iter()
                    .filter_map(|&n| rows.z_m(n))
                    .collect();
                let lo = around.iter().copied().fold(z, i16::min);
                let hi = around.iter().copied().fold(z, i16::max);
                let range = f64::from(hi) - f64::from(lo);
                if range < vd_client::stamps::MOUNTAIN_FROM_M {
                    continue;
                }
                let (k, turn) = draw(node, cache.head.digest[1], state.loaded.len());
                let (Some(height), Some(material)) =
                    (heights.get(k).copied().flatten(), state.standard[k].clone())
                else {
                    continue;
                };
                let a = (f64::from(ni) + 0.5) / f64::from(edge) * 2.0 - 1.0;
                let b = (f64::from(nj) + 0.5) / f64::from(edge) * 2.0 - 1.0;
                let up = DVec3::from_array(vd_seed::bend::direction(face, a, b));
                let pos = up * (radius + f64::from(lo));
                let east = DVec3::Z.cross(up).try_normalize().unwrap_or(DVec3::X);
                let north = up.cross(east);
                let x = east * turn.cos() + north * turn.sin();
                let rot = DQuat::from_mat3(&DMat3::from_cols(x, up, x.cross(up)));
                let scale = range / height;
                keep.insert((realm, node));
                if !state.placed.contains_key(&(realm, node)) {
                    let mesh = state.loaded[k].0.clone();
                    let e = commands
                        .spawn((
                            bevy::prelude::Mesh3d(mesh),
                            bevy::prelude::MeshMaterial3d(material),
                            bevy::prelude::Transform::IDENTITY,
                            TryMountain,
                        ))
                        .id();
                    state.placed.insert((realm, node), (e, pos, rot, scale));
                }
            }
        }
        for (&(r, _), &(e, pos, rot, scale)) in
            state.placed.iter().filter(|((r, _), _)| *r == realm)
        {
            let _ = r;
            if let Ok(mut tf) = placed_tf.get_mut(e) {
                let p = centre + facing * pos;
                *tf = bevy::prelude::Transform {
                    translation: bevy::prelude::Vec3::new(p.x as f32, p.y as f32, p.z as f32),
                    rotation: (facing * rot).as_quat(),
                    scale: bevy::prelude::Vec3::splat(scale as f32),
                };
            }
        }
    }
    let gone: Vec<_> = state
        .placed
        .keys()
        .filter(|k| !keep.contains(*k))
        .copied()
        .collect();
    for k in gone {
        if let Some((e, ..)) = state.placed.remove(&k) {
            commands.entity(e).despawn();
        }
    }
}

/// A node's draw for the meshes: `(mesh, turn in radians)`, SplitMix64 of the node and the world's salt.
fn draw(node: u32, salt: u64, count: usize) -> (usize, f64) {
    let mut x = u64::from(node) ^ salt;
    let mut next = || {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let k = (next() % count.max(1) as u64) as usize;
    (
        k,
        (next() >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU,
    )
}
