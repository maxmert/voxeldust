//! ★ THE FAR TREES ON THE GPU (B360; the owner: "Let's go with GPU-driven culling. We need to draw all to the horizon").
//!
//! Every far tile's visible trees (`try_trees`: the far ring's very trees over their least pixels past the near ring's band)
//! stand ONCE in one GPU buffer, in chunks of [`CHUNK_TREES`] a tile owns, eight words a tree: its foot in the far frame (the
//! body's frame from one anchor), its scale, its turn (four signed bytes), its crown's stretch and its height (two halves), its
//! variant and its own draw. Each frame a compute pass (`far_cull.wesl`) reads every tree against the main view — the near
//! ring's band (the same draw against the same curve: never both, never neither), the far fade into the ground's term, its
//! least pixels and the view's frustum — and appends each one kept to its variant's list, counting it into that variant's
//! indirect draw; the trees' own pass then draws each variant ONCE by that count (`tree_pass` OCT_GPU), the vertex stage
//! reading its tree through the list. The CPU never touches a far tree after its upload (MEASURED before, the vertex stage
//! choosing among every instance of each visible batch: 2.0 million far trees within 4 km cost the glacier's view ~28 ms).
//! The study: `scratchpad/stripes/far_forest_research.md` (Ghost of Yōtei: a million far items culled on the GPU to ~60 000).

use std::sync::Arc;

use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::core_pipeline::prepass::DeferredPrepass;
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::prelude::*;
use bevy::render::mesh::allocator::MeshAllocator;
use bevy::render::render_resource::binding_types::{
    storage_buffer_read_only_sized, storage_buffer_sized, uniform_buffer_sized,
};
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferBinding, BufferDescriptor, BufferUsages, CachedComputePipelineId, ComputePassDescriptor,
    ComputePipelineDescriptor, PipelineCache, ShaderStages,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::view::ExtractedView;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

/// A chunk's trees: a far tile owns whole chunks.
pub(crate) const CHUNK_TREES: u32 = 4096;
/// The buffer's chunks (4 194 304 trees, 128 MiB of trees).
pub(crate) const MAX_CHUNKS: u32 = 1024;
/// A tree's words.
pub(crate) const TREE_WORDS: usize = 8;
/// The variants the lists and the draws hold.
pub(crate) const MAX_VARIANTS: usize = 64;
/// A variant's list starts at a multiple of this many entries (256 bytes: the storage offsets' alignment).
pub(crate) const LIST_ALIGN: u32 = 64;
/// An indirect indexed draw's words.
const ARGS_WORDS: usize = 5;
/// The cull's uniform: the view's clip matrix, the eye, the far frame's origin and facing, the bands, the pixels and the count;
/// ★ the pyramid's frame (its clip matrix, eye, far frame's origin and facing) and the pyramid's size, levels and validity.
const CULL_BYTES: u64 = 64 + 16 * 6 + 64 + 16 * 4;

/// ★ THE DEPTH PYRAMID (G2: occlusion): the view's depth after its prepass reduced to the farthest depth over each texel
/// (`far_pyramid.wesl`), level 0 at half the depth's size; the next frame's cull reads it with this frame's matrices.
struct Pyramid {
    _texture: bevy::render::render_resource::Texture,
    all: bevy::render::render_resource::TextureView,
    mips: Vec<bevy::render::render_resource::TextureView>,
    size0: UVec2,
    depth_size: UVec2,
}

/// A frame's words the pyramid is read with: its clip matrix, eye and far frame.
#[derive(Clone, Copy)]
struct PyramidFrame {
    clip_from_world: Mat4,
    eye: Vec3,
    origin: Vec3,
    facing: Quat,
}

/// One variant as the cull and the draw read it: its impostor's sphere (centre in its mesh's frame, radius), its frames a side,
/// its list's start and room (entries), and its quad's index count, first index and base vertex (the draw's words).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FarVariant {
    pub(crate) centre: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) frames: f32,
    pub(crate) base: u32,
    pub(crate) cap: u32,
    pub(crate) mesh: Option<AssetId<Mesh>>,
    /// Its crown's half width (from its stem's axis through the sphere's centre) and half height, its mesh's frame.
    pub(crate) extent: [f32; 2],
}

/// ★ THE MAIN WORLD'S FAR TREES THIS FRAME (`try_trees` fills it): the chunks written (their words) and cleared, the chunks in
/// use, the variants' table, and the far frame against the eye.
#[derive(Resource, Default)]
pub(crate) struct FarUploads {
    pub(crate) writes: Vec<(u32, Arc<[u32]>)>,
    pub(crate) clears: Vec<u32>,
    pub(crate) chunks: u32,
    pub(crate) variants: Vec<FarVariant>,
    pub(crate) frame: Option<(Vec3, Quat)>,
}

/// The render world's pending far uploads (the writes and clears gathered over the frames they wait for the buffer).
#[derive(Resource, Default)]
pub(crate) struct RenderFarUploads {
    writes: Vec<(u32, Arc<[u32]>)>,
    clears: Vec<u32>,
    chunks: u32,
    variants: Vec<FarVariant>,
    frame: Option<(Vec3, Quat)>,
}

/// ★ THE FAR TREES' GPU STATE.
#[derive(Resource)]
pub(crate) struct FarGpu {
    instances: Buffer,
    list: Buffer,
    pub(crate) args: Buffer,
    variants: Buffer,
    cull: Buffer,
    pub(crate) draw_group: Option<BindGroup>,
    pipeline: CachedComputePipelineId,
    cull_layout: BindGroupLayoutDescriptor,
    pub(crate) draw_layout: BindGroupLayoutDescriptor,
    /// Each variant's list start (entries) and whether it may draw this frame (its args written).
    pub(crate) bases: Vec<Option<u32>>,
    chunks: u32,
    live: bool,
    /// ★ THE COUNT'S READING (a measurement): every [`COUNT_EVERY`] frames the draws' words copied to a mapped buffer, the trees
    /// drawn summed and logged; its state (0 idle, 1 copied, 2 mapping, 3 mapped) and the frames.
    readback: Buffer,
    reading: Arc<std::sync::atomic::AtomicU32>,
    frames: std::sync::atomic::AtomicU32,
    /// ★ The depth pyramid, its pipelines and layouts, this frame's words and the words it was built with.
    pyramid: Option<Pyramid>,
    dummy: bevy::render::render_resource::TextureView,
    pyr_first: CachedComputePipelineId,
    pyr_down: CachedComputePipelineId,
    pyr_first_layout: BindGroupLayoutDescriptor,
    pyr_down_layout: BindGroupLayoutDescriptor,
    current: Option<PyramidFrame>,
    built: Option<PyramidFrame>,
}

/// The frames between two readings of the far trees drawn.
const COUNT_EVERY: u32 = 240;

/// The draw's layout (the trees' pass's group 1 under OCT_GPU): the trees, the kept list at the variant's offset, the variants.
pub(crate) fn draw_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "vd_far_trees_draw_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX,
            (
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(true, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    )
}

/// The plug-in: the uploads' extraction, the buffers, the cull before the prepasses.
pub(crate) struct FarTreesPlugin;

impl Plugin for FarTreesPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "far_cull.wesl");
        embedded_asset!(app, "far_pyramid.wesl");
        app.init_resource::<FarUploads>();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<RenderFarUploads>()
            .add_systems(bevy::render::ExtractSchedule, extract_far_uploads)
            .add_systems(RenderStartup, init_far_gpu)
            .add_systems(Render, prepare_far.in_set(RenderSystems::PrepareResources))
            .add_systems(
                Core3d,
                (
                    far_cull
                        .in_set(Core3dSystems::Prepass)
                        .before(bevy::core_pipeline::prepass::node::early_prepass),
                    far_pyramid
                        .after(Core3dSystems::Prepass)
                        .before(Core3dSystems::MainPass),
                ),
            );
    }
}

fn extract_far_uploads(
    mut render: ResMut<RenderFarUploads>,
    main: bevy::render::Extract<Option<Res<FarUploads>>>,
) {
    let Some(m) = main.as_ref() else {
        return;
    };
    render.writes.extend(m.writes.iter().cloned());
    render.clears.extend(m.clears.iter().copied());
    render.chunks = m.chunks;
    render.variants.clone_from(&m.variants);
    render.frame = m.frame;
}

fn init_far_gpu(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    assets: Res<AssetServer>,
) {
    let buffer = |label: &'static str, size: u64, usage: BufferUsages| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let trees = u64::from(MAX_CHUNKS) * u64::from(CHUNK_TREES);
    let cull_layout = BindGroupLayoutDescriptor::new(
        "vd_far_trees_cull_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                uniform_buffer_sized(false, std::num::NonZeroU64::new(CULL_BYTES)),
                bevy::render::render_resource::binding_types::texture_2d(
                    bevy::render::render_resource::TextureSampleType::Float { filterable: false },
                ),
            ),
        ),
    );
    let pyr_first_layout = BindGroupLayoutDescriptor::new(
        "vd_far_trees_pyramid_first",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    0,
                    bevy::render::render_resource::binding_types::texture_depth_2d(),
                ),
                (
                    1,
                    bevy::render::render_resource::binding_types::texture_storage_2d(
                        bevy::render::render_resource::TextureFormat::R32Float,
                        bevy::render::render_resource::StorageTextureAccess::WriteOnly,
                    ),
                ),
            ),
        ),
    );
    let pyr_down_layout = BindGroupLayoutDescriptor::new(
        "vd_far_trees_pyramid_down",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    2,
                    bevy::render::render_resource::binding_types::texture_2d(
                        bevy::render::render_resource::TextureSampleType::Float {
                            filterable: false,
                        },
                    ),
                ),
                (
                    3,
                    bevy::render::render_resource::binding_types::texture_storage_2d(
                        bevy::render::render_resource::TextureFormat::R32Float,
                        bevy::render::render_resource::StorageTextureAccess::WriteOnly,
                    ),
                ),
            ),
        ),
    );
    let pyramid_shader = load_embedded_asset!(assets.as_ref(), "far_pyramid.wesl");
    let pyr_first = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_far_trees_pyramid_first".into()),
        layout: vec![pyr_first_layout.clone()],
        shader: pyramid_shader.clone(),
        entry_point: Some("first".into()),
        ..default()
    });
    let pyr_down = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_far_trees_pyramid_down".into()),
        layout: vec![pyr_down_layout.clone()],
        shader: pyramid_shader,
        entry_point: Some("down".into()),
        ..default()
    });
    let pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_far_trees_cull".into()),
        layout: vec![cull_layout.clone()],
        shader: load_embedded_asset!(assets.as_ref(), "far_cull.wesl"),
        entry_point: Some("cull_trees".into()),
        ..default()
    });
    commands.insert_resource(FarGpu {
        instances: buffer(
            "vd_far_trees",
            trees * TREE_WORDS as u64 * 4,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ),
        list: buffer(
            "vd_far_trees_list",
            // (Twice the trees: a variant's list is bound at its start with the room of every tree.)
            (2 * trees + u64::from(LIST_ALIGN) * MAX_VARIANTS as u64) * 4,
            BufferUsages::STORAGE,
        ),
        args: buffer(
            "vd_far_trees_args",
            (MAX_VARIANTS * ARGS_WORDS * 4) as u64,
            BufferUsages::STORAGE
                | BufferUsages::INDIRECT
                | BufferUsages::COPY_DST
                | BufferUsages::COPY_SRC,
        ),
        variants: buffer(
            "vd_far_trees_variants",
            (MAX_VARIANTS * 12 * 4) as u64,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        ),
        cull: buffer(
            "vd_far_trees_cull",
            CULL_BYTES,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ),
        draw_group: None,
        pipeline,
        cull_layout,
        draw_layout: draw_layout(),
        bases: vec![None; MAX_VARIANTS],
        chunks: 0,
        live: false,
        readback: buffer(
            "vd_far_trees_count",
            (MAX_VARIANTS * ARGS_WORDS * 4) as u64,
            BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        ),
        reading: Arc::new(std::sync::atomic::AtomicU32::new(0)),
        frames: std::sync::atomic::AtomicU32::new(0),
        pyramid: None,
        dummy: {
            let t = device.create_texture(&bevy::render::render_resource::TextureDescriptor {
                label: Some("vd_far_trees_pyramid_dummy"),
                size: bevy::render::render_resource::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: bevy::render::render_resource::TextureDimension::D2,
                format: bevy::render::render_resource::TextureFormat::R32Float,
                usage: bevy::render::render_resource::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            t.create_view(&bevy::render::render_resource::TextureViewDescriptor::default())
        },
        pyr_first,
        pyr_down,
        pyr_first_layout,
        pyr_down_layout,
        current: None,
        built: None,
    });
}

fn words(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// ★ THE FRAME'S FAR STATE: the chunks written and cleared, the variants' table, each variant's draw words with its count
/// nought (the cull counts), the cull's uniform from the main view.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected
fn prepare_far(
    mut uploads: ResMut<RenderFarUploads>,
    gpu: Option<ResMut<FarGpu>>,
    queue: Res<RenderQueue>,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    allocator: Res<MeshAllocator>,
    views: Query<&ExtractedView, With<DeferredPrepass>>,
) {
    let Some(mut gpu) = gpu else {
        return;
    };
    // (The count's reading: map a copied buffer, then read and log it once mapped — the device polled for the map's callback.)
    use std::sync::atomic::Ordering;
    if gpu.reading.load(Ordering::Acquire) == 2
        && let Err(e) = device.poll(bevy::render::render_resource::PollType::Poll)
    {
        tracing::warn!(?e, "B360: the far trees' count's poll failed");
    }
    match gpu.reading.load(Ordering::Acquire) {
        1 => {
            gpu.reading.store(2, Ordering::Release);
            let flag = Arc::clone(&gpu.reading);
            gpu.readback.slice(..).map_async(
                bevy::render::render_resource::MapMode::Read,
                move |r| {
                    if let Err(e) = &r {
                        tracing::warn!(?e, "B360: the far trees' count did not map");
                    }
                    flag.store(if r.is_ok() { 3 } else { 0 }, Ordering::Release);
                },
            );
        }
        3 => {
            let drawn: Option<u64> = gpu.readback.slice(..).get_mapped_range().ok().map(|view| {
                view.chunks_exact(4 * ARGS_WORDS)
                    .map(|a| u64::from(u32::from_le_bytes([a[4], a[5], a[6], a[7]])))
                    .sum()
            });
            gpu.readback.unmap();
            gpu.reading.store(0, Ordering::Release);
            if let Some(drawn) = drawn {
                tracing::info!(
                    drawn,
                    chunks = gpu.chunks,
                    held = gpu.chunks * CHUNK_TREES,
                    "B360: the far trees drawn"
                );
            }
        }
        _ => {}
    }
    let chunk_bytes = u64::from(CHUNK_TREES) * TREE_WORDS as u64 * 4;
    for chunk in std::mem::take(&mut uploads.clears) {
        if chunk < MAX_CHUNKS {
            queue.write_buffer(
                &gpu.instances,
                u64::from(chunk) * chunk_bytes,
                &vec![0u8; chunk_bytes as usize],
            );
        }
    }
    for (chunk, data) in std::mem::take(&mut uploads.writes) {
        if chunk < MAX_CHUNKS && data.len() <= CHUNK_TREES as usize * TREE_WORDS {
            let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
            queue.write_buffer(&gpu.instances, u64::from(chunk) * chunk_bytes, &bytes);
        }
    }
    gpu.chunks = uploads.chunks.min(MAX_CHUNKS);
    // The variants' table and their draws' words (the count nought; a variant whose quad is not allocated yet draws nothing).
    let mut table = vec![0.0f32; MAX_VARIANTS * 12];
    let mut args = vec![0u32; MAX_VARIANTS * ARGS_WORDS];
    let mut bases = vec![None; MAX_VARIANTS];
    for (k, v) in uploads.variants.iter().enumerate().take(MAX_VARIANTS) {
        let slices = v.mesh.and_then(|m| {
            Some((
                allocator.mesh_vertex_slice(&m)?,
                allocator.mesh_index_slice(&m)?,
            ))
        });
        let cap = if slices.is_some() { v.cap } else { 0 };
        table[k * 12..k * 12 + 12].copy_from_slice(&[
            v.centre[0],
            v.centre[1],
            v.centre[2],
            v.radius,
            v.frames,
            v.base as f32,
            cap as f32,
            0.0,
            v.extent[0],
            v.extent[1],
            0.0,
            0.0,
        ]);
        if let Some((vertices, indices)) = slices
            && cap > 0
        {
            args[k * ARGS_WORDS..k * ARGS_WORDS + ARGS_WORDS].copy_from_slice(&[
                indices.range.end - indices.range.start,
                0,
                indices.range.start,
                vertices.range.start,
                0,
            ]);
            bases[k] = Some(v.base);
        }
    }
    queue.write_buffer(&gpu.variants, 0, &words(&table));
    let arg_bytes: Vec<u8> = args.iter().flat_map(|w| w.to_le_bytes()).collect();
    queue.write_buffer(&gpu.args, 0, &arg_bytes);
    gpu.bases = bases;
    // The cull's uniform from the main view (its unjittered clip matrix) and the far frame.
    let (Some(view), Some((origin, facing))) = (views.iter().next(), uploads.frame) else {
        gpu.live = false;
        return;
    };
    let clip_from_world = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
    let eye = view.world_from_view.translation();
    let mut u: Vec<f32> = clip_from_world.to_cols_array().to_vec();
    u.extend([eye.x, eye.y, eye.z, 0.0]);
    u.extend([origin.x, origin.y, origin.z, 0.0]);
    u.extend([facing.x, facing.y, facing.z, facing.w]);
    let (near_from, near_to, far_from, far_to, px, least) = crate::try_trees::far_bands();
    u.extend([near_from, near_to, far_from, far_to]);
    u.extend([px, least, 0.0, 0.0]);
    let mut bytes = words(&u);
    bytes.extend((gpu.chunks * CHUNK_TREES).to_le_bytes());
    bytes.extend([0u8; 12]);
    // ★ The pyramid's frame (the words it was built with, last frame) and its size, levels and validity.
    let built = gpu
        .built
        .filter(|_| gpu.pyramid.is_some() && occlusion_on());
    let b = built.unwrap_or(PyramidFrame {
        clip_from_world: Mat4::IDENTITY,
        eye: Vec3::ZERO,
        origin: Vec3::ZERO,
        facing: Quat::IDENTITY,
    });
    let mut p: Vec<f32> = b.clip_from_world.to_cols_array().to_vec();
    p.extend([b.eye.x, b.eye.y, b.eye.z, 0.0]);
    p.extend([b.origin.x, b.origin.y, b.origin.z, 0.0]);
    p.extend([b.facing.x, b.facing.y, b.facing.z, b.facing.w]);
    bytes.extend(words(&p));
    let (size0, levels) = gpu
        .pyramid
        .as_ref()
        .map_or((UVec2::ZERO, 0), |p| (p.size0, p.mips.len() as u32));
    for w in [size0.x, size0.y, levels, u32::from(built.is_some())] {
        bytes.extend(w.to_le_bytes());
    }
    queue.write_buffer(&gpu.cull, 0, &bytes);
    gpu.current = Some(PyramidFrame {
        clip_from_world,
        eye,
        origin,
        facing,
    });
    if gpu.draw_group.is_none() {
        let draw = device.create_bind_group(
            "vd_far_trees_draw",
            &cache.get_bind_group_layout(&gpu.draw_layout),
            &BindGroupEntries::sequential((
                gpu.instances.as_entire_binding(),
                bevy::render::render_resource::BindingResource::Buffer(BufferBinding {
                    buffer: &gpu.list,
                    offset: 0,
                    size: std::num::NonZeroU64::new(
                        u64::from(CHUNK_TREES) * u64::from(MAX_CHUNKS) * 4,
                    ),
                }),
                gpu.variants.as_entire_binding(),
            )),
        );
        gpu.draw_group = Some(draw);
    }
    gpu.live = gpu.chunks > 0;
}

/// ★ OCCLUSION (G2; `VD_FAR_OCCLUSION=0` off, a measurement's control): a far tree wholly behind the last frame's depth over its
/// rectangle is not drawn.
fn occlusion_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_FAR_OCCLUSION").is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE CULL: every far tree against the main view, before the prepasses draw it.
fn far_cull(
    _view: ViewQuery<&ExtractedView, With<DeferredPrepass>>,
    gpu: Option<Res<FarGpu>>,
    cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let Some(gpu) = gpu else {
        return;
    };
    let (true, Some(pipeline)) = (gpu.live, cache.get_compute_pipeline(gpu.pipeline)) else {
        return;
    };
    let pyramid = gpu.pyramid.as_ref().map_or(&gpu.dummy, |p| &p.all);
    let group = ctx.render_device().create_bind_group(
        "vd_far_trees_cull",
        &cache.get_bind_group_layout(&gpu.cull_layout),
        &BindGroupEntries::sequential((
            gpu.instances.as_entire_binding(),
            gpu.variants.as_entire_binding(),
            gpu.list.as_entire_binding(),
            gpu.args.as_entire_binding(),
            gpu.cull.as_entire_binding(),
            pyramid,
        )),
    );
    let group = &group;
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("vd_far_trees_cull"),
            timestamp_writes: None,
        });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups((gpu.chunks * CHUNK_TREES).div_ceil(256), 1, 1);
    drop(pass);
    // (The count's reading every so many frames.)
    use std::sync::atomic::Ordering;
    let frame = gpu.frames.fetch_add(1, Ordering::Relaxed);
    if frame.is_multiple_of(COUNT_EVERY) && gpu.reading.load(Ordering::Acquire) == 0 {
        // (The words are copied after the main view's draws read them: the copy rides this frame's next encoder use, so it
        // reads the cull's counts.)
        ctx.command_encoder().copy_buffer_to_buffer(
            &gpu.args,
            0,
            &gpu.readback,
            0,
            (MAX_VARIANTS * ARGS_WORDS * 4) as u64,
        );
        gpu.reading.store(1, Ordering::Release);
        if frame == 0 {
            tracing::info!(
                chunks = gpu.chunks,
                "B360: the far trees' first cull and count copy"
            );
        }
    }
}

/// ★ THE PYRAMID'S BUILD: the view's depth after its prepasses reduced level by level (made again when the depth's size
/// changes); the words it was built with kept for the next frame's cull.
fn far_pyramid(
    view: ViewQuery<
        (
            &bevy::core_pipeline::prepass::ViewPrepassTextures,
            &ExtractedView,
            Option<&bevy::camera::MainPassResolutionOverride>,
        ),
        With<DeferredPrepass>,
    >,
    gpu: Option<ResMut<FarGpu>>,
    cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (prepass, extracted, resolution) = view.into_inner();
    let (Some(mut gpu), Some(depth)) = (gpu, prepass.depth.as_ref()) else {
        return;
    };
    if !gpu.live || !occlusion_on() {
        return;
    }
    let (Some(first), Some(down)) = (
        cache.get_compute_pipeline(gpu.pyr_first),
        cache.get_compute_pipeline(gpu.pyr_down),
    ) else {
        return;
    };
    // (The view's viewport, not the texture: the picture renders at its scale into a corner of a full-size depth — MEASURED: a
    // pyramid over the whole texture culled every far tree over two thirds of the screen's height.)
    let size = depth.texture.texture.size();
    // (★ And the main pass's own resolution where the reconstruction sets one: the picture renders at its scale into the
    // texture's corner while the viewport states the whole — MEASURED: the stretched depth culled every far tree over two thirds
    // of the screen's height.)
    let render = resolution.map_or(
        UVec2::new(extracted.viewport.z, extracted.viewport.w),
        |r| r.0,
    );
    let depth_size = UVec2::new(
        render.x.min(size.width).max(1),
        render.y.min(size.height).max(1),
    );
    let device = ctx.render_device().clone();
    if gpu
        .pyramid
        .as_ref()
        .is_none_or(|p| p.depth_size != depth_size)
    {
        let size0 = UVec2::new(
            depth_size.x.div_ceil(2).max(1),
            depth_size.y.div_ceil(2).max(1),
        );
        let levels = 32 - size0.x.max(size0.y).leading_zeros();
        let texture = device.create_texture(&bevy::render::render_resource::TextureDescriptor {
            label: Some("vd_far_trees_pyramid"),
            size: bevy::render::render_resource::Extent3d {
                width: size0.x,
                height: size0.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: bevy::render::render_resource::TextureDimension::D2,
            format: bevy::render::render_resource::TextureFormat::R32Float,
            usage: bevy::render::render_resource::TextureUsages::STORAGE_BINDING
                | bevy::render::render_resource::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let all =
            texture.create_view(&bevy::render::render_resource::TextureViewDescriptor::default());
        let mips = (0..levels)
            .map(|l| {
                texture.create_view(&bevy::render::render_resource::TextureViewDescriptor {
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    ..default()
                })
            })
            .collect();
        gpu.pyramid = Some(Pyramid {
            _texture: texture,
            all,
            mips,
            size0,
            depth_size,
        });
        gpu.built = None;
    }
    let Some(pyr) = gpu.pyramid.as_ref() else {
        return;
    };
    let mut groups = Vec::with_capacity(pyr.mips.len());
    groups.push(device.create_bind_group(
        "vd_far_trees_pyramid_first",
        &cache.get_bind_group_layout(&gpu.pyr_first_layout),
        &BindGroupEntries::with_indices(((0, &depth.texture.default_view), (1, &pyr.mips[0]))),
    ));
    for l in 1..pyr.mips.len() {
        groups.push(device.create_bind_group(
            "vd_far_trees_pyramid_down",
            &cache.get_bind_group_layout(&gpu.pyr_down_layout),
            &BindGroupEntries::with_indices(((2, &pyr.mips[l - 1]), (3, &pyr.mips[l]))),
        ));
    }
    let size0 = pyr.size0;
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_far_trees_pyramid"),
                timestamp_writes: None,
            });
        for (l, group) in groups.iter().enumerate() {
            let w = (size0.x >> l).max(1);
            let h = (size0.y >> l).max(1);
            pass.set_pipeline(if l == 0 { first } else { down });
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
    }
    gpu.built = gpu.current;
}

/// Whether the far trees may draw this frame, and a variant's list offset (bytes) and draw words' offset (bytes).
pub(crate) fn variant_draw(gpu: &FarGpu, variant: u32) -> Option<(u32, u64)> {
    if !gpu.live {
        return None;
    }
    let base = (*gpu.bases.get(variant as usize)?)?;
    Some((base * 4, u64::from(variant) * (ARGS_WORDS * 4) as u64))
}

/// A tree's eight words: its foot in the far frame, its scale, its turn (four signed bytes), its stretch and height (two
/// halves), its variant and its own draw.
pub(crate) fn tree_words(
    foot: Vec3,
    scale: f32,
    turn: Quat,
    (stretch, height): (f32, f32),
    (variant, draw): (u16, u8),
) -> [u32; TREE_WORDS] {
    let snorm = |x: f32| ((x.clamp(-1.0, 1.0) * 127.0).round() as i8) as u8 as u32;
    let half = |x: f32| u32::from(f16_bits(x));
    [
        foot.x.to_bits(),
        foot.y.to_bits(),
        foot.z.to_bits(),
        scale.to_bits(),
        snorm(turn.x) | (snorm(turn.y) << 8) | (snorm(turn.z) << 16) | (snorm(turn.w) << 24),
        half(stretch) | (half(height) << 16),
        u32::from(variant) | (u32::from(draw) << 16),
        0,
    ]
}

/// An `f32`'s nearest IEEE half (the range the trees' stretch and height use: no overflow handling beyond a clamp).
fn f16_bits(x: f32) -> u16 {
    let x = x.clamp(-65000.0, 65000.0);
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    let mut h = sign | ((exp as u16) << 10) | ((mant >> 13) as u16);
    if mant & 0x1000 != 0 {
        h += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trees_words_hold_its_facts() {
        let w = tree_words(
            Vec3::new(1.5, -2.0, 3.25),
            1.25,
            Quat::from_rotation_y(0.7),
            (1.1, 23.5),
            (17, 42),
        );
        assert_eq!(f32::from_bits(w[0]), 1.5);
        assert_eq!(f32::from_bits(w[3]), 1.25);
        assert_eq!(w[6] & 0xffff, 17);
        assert_eq!(w[6] >> 16, 42);
        // The halves within a half's rounding.
        let h = |b: u32| {
            let e = ((b >> 10) & 0x1f) as i32 - 15;
            (1.0 + f64::from(b & 0x3ff) / 1024.0) * 2f64.powi(e)
        };
        assert!((h(w[5] & 0xffff) - 1.1).abs() < 1e-3);
        assert!((h(w[5] >> 16) - 23.5).abs() < 2e-2);
    }
}
