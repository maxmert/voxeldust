//! ★ THE TREES' OWN BATCHED PASS (T1a; `docs/investigation/2026-11-25/forest_by_law_design.md` §9; the owner's Q5 "our own
//! batched pass", B286, and "Good, build the drawing", B287).
//!
//! A [`TreeBatch`] is ONE mesh part of one variant's level of detail in one tile with every tree that draws it as an instance
//! (its foot in the batch's frame, its scale, its turn), and the batch's frame placed against the eye each frame (the floating
//! origin, as every ground piece; the frame's placement written ONCE a frame for all its batches). The batches join the
//! engine's OWN passes as phase items with this module's pipelines and ONE instanced draw each (Bevy 0.20's
//! `BinnedRenderPhaseType::NonMesh`, `examples/shader_advanced/custom_phase_item.rs`), culled by each view's and each
//! cascade's frustum, the phases changed by difference:
//! - the G-buffer (`AlphaMask3dDeferred` for the bark too — Bevy 0.20 draws `Opaque3dDeferred` only round mesh items — the
//!   foliage with its discard, the bark without) — the foliage
//!   DEPTH FIRST only under `VD_TREE_DEPTH_FIRST=1` (`AlphaMask3dPrepass`, then the G-buffer at EQUAL depth: measured not to
//!   pay, [`depth_first`]);
//! - every directional shadow cascade (`Shadow`): the depth with the cutout — ONLY THE CASCADES WHOSE SLICE THE BATCH'S
//!   SHADOW CAN REACH (T1b): a receiver at view depth `d` reads cascade `k` over `[(1 − overlap)·far_{k−1}, far_k]` (the
//!   engine's own blend), so a batch whose depths, widened by its height over the sun's slope, miss that slice is not drawn
//!   into it. MEASURED at the mixed beech stand 30 m over its ground (2026-11-27, the canopy law and the tiles; GPU,
//!   unpaced): 127.8 → 67.6 ms, the wall frame 175 → 103 ms, the pictures the same (mean 0.87 levels, the capture's own
//!   noise); `VD_TREE_SLICES=0` the control.
//!
//! So the trees are lit by the ground's deferred light. The trees' only drawing (`crate::try_trees`; T1c retired the try's
//! entity a part). MEASURED at the mixed beech stand 30 m over its ground (GPU, unpaced,
//! 2026-11-26): no trees 26 ms; the entities 75–78; this pass 81 (its view's trees ~14, its shadows ~41: the outer cascades hold
//! every batch of the 400 m reach — 698 / 1 978 / 3 069 / 3 093 of 3 093). No forward path (`VD_DEFERRED=0` draws no trees
//! through this pass).

use std::sync::Arc;

use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT;
use bevy::core_pipeline::deferred::{
    AlphaMask3dDeferred, DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT,
};
use bevy::core_pipeline::prepass::{
    AlphaMask3dPrepass, DeferredPrepass, MOTION_VECTOR_PREPASS_FORMAT, MotionVectorPrepass,
    OpaqueNoLightmap3dBatchSetKey, OpaqueNoLightmap3dBinKey,
};
use bevy::ecs::query::QueryItem;
use bevy::ecs::system::SystemParamItem;
use bevy::ecs::system::lifetimeless::{Read, SRes};
use bevy::mesh::{MeshVertexBufferLayoutRef, VertexBufferLayout};
use bevy::pbr::{
    LightEntity, PrepassPipeline, SetPrepassViewBindGroup, SetPrepassViewEmptyBindGroup, Shadow,
    ShadowBatchSetKey, ShadowBinKey,
};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::mesh::allocator::{MeshAllocator, MeshSlabs};
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_phase::{
    AddRenderCommand, BinnedRenderPhaseType, DrawFunctions, InputUniformIndex, PhaseItem,
    RenderCommand, RenderCommandResult, SetItemPipeline, TrackedRenderPass, ViewBinnedRenderPhases,
};
use bevy::render::render_resource::binding_types::{sampler, texture_2d, uniform_buffer_sized};
use bevy::render::render_resource::{
    AddressMode, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages, ColorTargetState, ColorWrites,
    CompareFunction, DepthBiasState, DepthStencilState, Face, FilterMode, FragmentState,
    MultisampleState, PipelineCache, PrimitiveState, RenderPipelineDescriptor, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderStages, SpecializedMeshPipeline,
    SpecializedMeshPipelineError, SpecializedMeshPipelines, StencilState, TextureSampleType,
    VertexAttribute, VertexFormat, VertexState, VertexStepMode,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_world::MainEntity;
use bevy::render::texture::GpuImage;
use bevy::render::view::{ExtractedView, RetainedViewEntity};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::Shader;

/// ★ DEPTH FIRST (`VD_TREE_DEPTH_FIRST=1`): the foliage's cutout in the depth prepass, then the G-buffer at EQUAL depth. MEASURED
/// at the mixed beech stand 30 m over the ground (2026-11-26): its prepass alone 77 ms of GPU against the entities' whole 68 ms
/// — a second geometry pass does not pay for the foliage, so the default draws it ONCE, its discard in the G-buffer, as the
/// engine's own alpha-masked materials do.
fn depth_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_TREE_DEPTH_FIRST").is_ok_and(|v| v.trim() == "1"))
}

/// One tree of a batch: its foot in the batch's frame and its scale (`w`), its turn (a unit quaternion, x y z w), its crown's
/// width over its height's scale (`stretch.x`: the law's crown diameter, `try_trees::variant_of`) and ★ its crown's radius
/// (`stretch.z`, m: its branches' reach, T3), and ★ its sway (T3, B304:
/// `try_trees::sway_of`) — its first mode's frequency (Hz), its crown top's deflection per square of the wind at its top
/// (m per (m/s)²), its height (m) and its phase (0–1).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TreeInstance {
    pub(crate) foot_scale: [f32; 4],
    pub(crate) turn: [f32; 4],
    pub(crate) stretch: [f32; 4],
    pub(crate) sway: [f32; 4],
}

/// A batch's look: the part's textures (the glTF's base colour, normal map, and the repacked occlusion–roughness–metallic
/// map), whether its alpha cuts out (the leaves and the needles), whether both faces show.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TreeLook {
    pub(crate) base: Handle<Image>,
    pub(crate) normal: Option<Handle<Image>>,
    pub(crate) orm: Option<Handle<Image>>,
    pub(crate) cutout: bool,
    pub(crate) double_sided: bool,
    /// ★ THE GRASS (`try_grass`, the grass design §4): each instance's keep and level tested in the vertex stage every frame
    /// against the band's curve (its rank and level in `stretch.w`, its level dither in `stretch.y`, its height in `sway.z`).
    pub(crate) grass: bool,
    /// ★ THE ROCKS (`try_rocks`, B327): each instance's keep and level tested in the vertex stage as the grass's, by the rocks'
    /// own band (to their 3 px, their size in `sway.z`); no wind.
    pub(crate) rock: bool,
    /// ★ LEAVES THAT PASS THE LIGHT (B368): the star's light from behind a leaf passes through it at the measured broad leaf's
    /// transmittance, as the grass blades' (`tree_pass.wesl` `PASSES_LIGHT`) — the grey willows' leaves, which carry their faces'
    /// own normals.
    pub(crate) passes_light: bool,
    /// ★ THE FAR TREES' PICTURES (2026-12-05, the owner: "let's work on the far distance trees … we can change and rewrite the
    /// laws we have about LODs of the trees"): the batch's mesh is a variant's octahedral impostor quad (`try_trees::oct_parts`)
    /// and its two textures the variant's baked frames — the base colours with their coverage, the normals with the depth; the
    /// shader picks the three frames round the view, steps each by its depth and writes the surface's own depth.
    pub(crate) impostor: bool,
    /// ★ A FAR TILE'S PICTURES (`try_trees::oct_far`): each instance's draw and height tested in the vertex stage every frame (the
    /// near ring's band, the far fade into the ground's term, three pixels); no cascade shadow.
    pub(crate) far: bool,
    /// ★ THE FAR TREES ON THE GPU (`crate::far_trees`): this variant's far trees drawn by the cull's count, each read through
    /// its list (no instance buffer; the batch's frame the far frame).
    pub(crate) gpu: Option<u32>,
}

/// ★ A BATCH: one mesh part, its look, its trees, and its frame against the eye this frame.
/// (Its render-world twin is synced by the extraction plug-in, which requires the sync component itself.)
#[derive(Component, Clone)]
pub(crate) struct TreeBatch {
    pub(crate) mesh: Handle<Mesh>,
    pub(crate) look: TreeLook,
    pub(crate) instances: Arc<[TreeInstance]>,
    /// The frame's origin against the eye (metres) and its rotation, the same for every batch of the frame `frame`.
    pub(crate) origin: Vec3,
    pub(crate) facing: Quat,
    pub(crate) frame: u64,
    /// The batch's bound in its own frame (every tree's foot ± its mesh's reach at its scale): the views' culling.
    pub(crate) bounds: (Vec3, Vec3),
    /// The ground's up at the batch in the view's axes (the sun's height there: how far its shadows reach).
    pub(crate) up: Vec3,
    /// ★ The wind at the crowns' tops in the frame's axes (m/s) and its turbulence's intensity (`w`; T3).
    pub(crate) wind: Vec4,
    /// ★ The season (B315, `try_trees::season_place`): the place among the record's seasons and their count (nought: none) —
    /// the grass's green or straw.
    pub(crate) season: bevy::math::Vec2,
    /// ★ THE HONAMI'S GUST FIELD (G2, `try_grass::gust_words`): its two bands' places for the frame's origin and their cells
    /// per metre, the drift's speed (m/s, the frame's axes) with the upper band's weight, the lower band's index and the field's
    /// scale to one RMS (nought: no gust field — the trees).
    pub(crate) gust: [Vec4; 4],
    /// ★ A far tile's pictures' reach (metres; nought for every other batch): the batch is not queued in a view whose eye stands
    /// farther from its bound (its trees all under their least pixels there).
    pub(crate) reach_m: f32,
    /// ★ A rocks batch's largest clast, its b-axis in metres (nought for every other batch, B396): the batch casts into no cascade
    /// whose texel is wider — a shadow under one texel shows in none of the map's.
    pub(crate) size_max_m: f32,
    /// ★ Its variant's crowns' own shade (B367, `try_trees::own_shade_table`; `None`: one — the grass, the rocks).
    pub(crate) own: Option<Arc<[f32; crate::try_trees::OWN_SHADE_WORDS]>>,
    /// ★ THE FADE IN (the rungs' blending in time, 2026-12-12; the owner: "Let's try"; `VD_OBJECT_FADE=1`): its tile's age over the
    /// arrival ramp since its objects first drew — a pixel of it is kept only where its place's hash is under it
    /// (`tree_pass.wesl`'s `faded_out`), so a tile's trees, shrubs, grass and rocks come in over half a second; one when settled.
    /// The same for every batch of its frame.
    pub(crate) fade: f32,
}

/// The render world's copy of a batch.
#[derive(Component, Clone)]
pub(crate) struct ExtractedTreeBatch {
    mesh: AssetId<Mesh>,
    base: AssetId<Image>,
    normal: Option<AssetId<Image>>,
    orm: Option<AssetId<Image>>,
    cutout: bool,
    double_sided: bool,
    grass: bool,
    rock: bool,
    passes_light: bool,
    impostor: bool,
    far: bool,
    gpu: Option<u32>,
    instances: Arc<[TreeInstance]>,
    origin: Vec3,
    facing: Quat,
    frame: u64,
    bounds: (Vec3, Vec3),
    up: Vec3,
    wind: Vec4,
    season: bevy::math::Vec2,
    gust: [Vec4; 4],
    reach_m: f32,
    size_max_m: f32,
    own: Option<Arc<[f32; crate::try_trees::OWN_SHADE_WORDS]>>,
    fade: f32,
}

impl bevy::render::sync_component::SyncComponent<RenderApp> for TreeBatch {
    type Target = ExtractedTreeBatch;
}

impl ExtractComponent<RenderApp> for TreeBatch {
    type QueryData = &'static TreeBatch;
    type QueryFilter = ();
    type Out = ExtractedTreeBatch;

    fn extract_component(batch: QueryItem<'_, '_, Self::QueryData>) -> Option<ExtractedTreeBatch> {
        Some(ExtractedTreeBatch {
            mesh: batch.mesh.id(),
            base: batch.look.base.id(),
            normal: batch.look.normal.as_ref().map(Handle::id),
            orm: batch.look.orm.as_ref().map(Handle::id),
            cutout: batch.look.cutout,
            double_sided: batch.look.double_sided,
            grass: batch.look.grass,
            rock: batch.look.rock,
            passes_light: batch.look.passes_light,
            impostor: batch.look.impostor,
            far: batch.look.far,
            gpu: batch.look.gpu,
            instances: Arc::clone(&batch.instances),
            origin: batch.origin,
            facing: batch.facing,
            frame: batch.frame,
            bounds: batch.bounds,
            up: batch.up,
            wind: batch.wind,
            season: batch.season,
            gust: batch.gust,
            reach_m: batch.reach_m,
            size_max_m: batch.size_max_m,
            own: batch.own.clone(),
            fade: batch.fade,
        })
    }
}

/// A batch's GPU state: its instances (its frame's placement and its look's group are shared, [`TreeShared`]). Held in
/// [`TreeShared::instances`] by the batch's render entity, made in the prepare stage, so a batch is drawn in the very frame it
/// arrives (FOUND 2026-11-27 in the window: held as a component inserted by command, a regrouped tile's new batches waited a
/// frame for it — while the eye moved the near tiles regrouped every few metres and their trees vanished).
pub(crate) struct TreeBatchGpu {
    instances: Buffer,
    count: u32,
    /// The instances' slice the buffer holds (its identity: a new slice, a new buffer).
    held: Arc<[TreeInstance]>,
}

/// The look's key: its three textures and ★ its own shade's table (B367: the table's identity, nought for none).
type LookKey = (
    AssetId<Image>,
    Option<AssetId<Image>>,
    Option<AssetId<Image>>,
    usize,
);

/// ★ WHAT THE BATCHES SHARE: each frame's placement (written ONCE a frame, last frame's kept for the motion) and each look's
/// bind group (made once its textures are on the GPU).
#[derive(Resource, Default)]
pub(crate) struct TreeShared {
    frames: std::collections::BTreeMap<u64, (Buffer, BindGroup, (Vec3, Quat))>,
    /// The clock's last frame (seconds since the start; the sway's motion reads both).
    clock: Option<(f64, f64)>,
    looks: std::collections::HashMap<LookKey, BindGroup>,
    /// Each batch's instances by its render entity.
    instances: std::collections::HashMap<Entity, TreeBatchGpu>,
}

fn look_key(b: &ExtractedTreeBatch) -> LookKey {
    (
        b.base,
        b.normal,
        b.orm,
        b.own.as_ref().map_or(0, |t| Arc::as_ptr(t) as usize),
    )
}

/// The pass's pipelines' shared parts.
#[derive(Resource)]
pub(crate) struct TreePipeline {
    view_motion: BindGroupLayoutDescriptor,
    view_still: BindGroupLayoutDescriptor,
    empty: BindGroupLayoutDescriptor,
    batch_layout: BindGroupLayoutDescriptor,
    look_layout: BindGroupLayoutDescriptor,
    /// ★ The far trees' draw layout (group 1 under OCT_GPU, `crate::far_trees::draw_layout`).
    far_draw: BindGroupLayoutDescriptor,
    shader: Handle<Shader>,
    sampler: Sampler,
    /// Whether the device clips no depth itself (the directional cascades' unclipped depth).
    depth_clip_control: bool,
}

/// Which of the engine's passes a pipeline draws in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TreePassKind {
    /// The view's depth prepass: depth, the motion, the cutout.
    Depth,
    /// The G-buffer: the surface words where the depth pass's depth is EQUAL (the cutout's second pass).
    Gbuffer,
    /// The G-buffer with its own depth (the opaque bark: no cutout, so no depth-first pass is worth its vertices).
    GbufferDirect,
    /// A directional shadow cascade: depth and the cutout.
    Shadow,
}

/// A pipeline's key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TreeKey {
    kind: TreePassKind,
    motion: bool,
    cutout: bool,
    double_sided: bool,
    normal_map: bool,
    orm: bool,
    unclipped: bool,
    grass: bool,
    rock: bool,
    passes_light: bool,
    impostor: bool,
    far: bool,
    gpu: bool,
}

/// The placement uniform's size: twelve `vec4<f32>` (this frame's and last frame's origin and facing, the wind, the two clocks
/// and their weights, ★ the way to the star and one where it shines — the grass's light through its blades, B313 — the honami's
/// four).
const PLACEMENT_BYTES: u64 = 192;

/// ★ A look's crowns' own shade's uniform (B367): sixteen `vec4` (`try_trees::OWN_SHADE_WORDS`).
const OWN_SHADE_BYTES: u64 = 4 * crate::try_trees::OWN_SHADE_WORDS as u64;

/// ★ THE SWAY'S CLOCKS (T3): the seconds since the start wrapped at this period, read twice half a period apart and faded into
/// each other over [`SWAY_CLOCK_FADE_S`] round each one's wrap — a `f32` of hours of play would step the leaves' flutter, a
/// plain wrap would jerk every tree at once.
const SWAY_CLOCK_PERIOD_S: f64 = 2048.0;
const SWAY_CLOCK_FADE_S: f64 = 128.0;

/// A bench's hold of the sway's clock rate (`VD_TREE_TIME_RATE`, never a default; 1 otherwise): a capture of a few frames a
/// second records the motion slowed and plays it back at the rate times its frames' — the leaves' flutter not aliased.
pub(crate) fn sway_time_rate() -> f64 {
    static RATE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *RATE.get_or_init(|| {
        std::env::var("VD_TREE_TIME_RATE")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v: &f64| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    })
}

/// The two clocks at `t` seconds and the first one's weight.
fn sway_clocks(t: f64) -> (f32, f32, f32) {
    let a = t.rem_euclid(SWAY_CLOCK_PERIOD_S);
    let b = (t + SWAY_CLOCK_PERIOD_S / 2.0).rem_euclid(SWAY_CLOCK_PERIOD_S);
    let w = (a.min(SWAY_CLOCK_PERIOD_S - a) / SWAY_CLOCK_FADE_S).clamp(0.0, 1.0);
    (a as f32, b as f32, w as f32)
}

impl SpecializedMeshPipeline for TreePipeline {
    type Key = TreeKey;

    fn specialize(
        &self,
        key: TreeKey,
        layout: &MeshVertexBufferLayoutRef,
    ) -> Result<RenderPipelineDescriptor, SpecializedMeshPipelineError> {
        let mut defs: Vec<bevy::shader::ShaderDefVal> = Vec::new();
        let mut attributes = vec![
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            Mesh::ATTRIBUTE_NORMAL.at_shader_location(1),
            Mesh::ATTRIBUTE_UV_0.at_shader_location(2),
        ];
        if layout.0.contains(Mesh::ATTRIBUTE_TANGENT) {
            attributes.push(Mesh::ATTRIBUTE_TANGENT.at_shader_location(3));
            defs.push("TANGENTS".into());
            if key.normal_map {
                defs.push("NORMAL_MAP".into());
            }
        }
        let vertex = layout.0.get_layout(&attributes)?;
        let instance = VertexBufferLayout {
            array_stride: std::mem::size_of::<TreeInstance>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 5,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 6,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 7,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 48,
                    shader_location: 8,
                },
            ],
        };
        if key.motion {
            defs.push("MOTION".into());
        }
        if key.cutout {
            defs.push("CUTOUT".into());
        }
        if key.double_sided {
            defs.push("DOUBLE_SIDED".into());
        }
        if key.grass {
            defs.push("GRASS".into());
        }
        if key.rock {
            defs.push("ROCKS".into());
        }
        if key.passes_light {
            defs.push("PASSES_LIGHT".into());
        }
        // (★ B367's bench: the crowns' own shade off — its control.)
        if std::env::var("VD_BENCH_OWN_SHADE").is_ok_and(|v| v.trim() == "0") {
            defs.push("OWN_SHADE_OFF".into());
        }
        if key.impostor {
            defs.push("IMPOSTOR".into());
            // (★ B365's bench: the pictures drawn without the shadow maps — the measured shade's control.)
            if std::env::var("VD_BENCH_PICTURES_UNSHADOWED").is_ok_and(|v| v.trim() == "1") {
                defs.push("PICTURES_UNSHADOWED".into());
            }
            // (★ the facets' spread on the star's light off: its bench control.)
            if std::env::var("VD_BENCH_PICTURE_SPREAD").is_ok_and(|v| v.trim() == "0") {
                defs.push("PICTURE_SPREAD_OFF".into());
            }
        }
        if key.far {
            defs.push("OCT_FAR".into());
        }
        if key.gpu {
            defs.push("OCT_GPU".into());
        }
        if key.orm {
            defs.push("ORM".into());
        }
        let motion_target = || ColorTargetState {
            format: MOTION_VECTOR_PREPASS_FORMAT,
            blend: None,
            write_mask: ColorWrites::ALL,
        };
        let plain = |format| ColorTargetState {
            format,
            blend: None,
            write_mask: ColorWrites::ALL,
        };
        // The targets match each pass's attachments exactly: the depth prepass's [normal, motion, −, −] (none at all when
        // no attachment is held), the G-buffer's [normal, motion, deferred, lighting pass], the cascade's none.
        let (targets, write, compare) = match key.kind {
            TreePassKind::Depth => {
                defs.push("DEPTH_PASS".into());
                let targets = if key.motion {
                    vec![None, Some(motion_target()), None, None]
                } else {
                    Vec::new()
                };
                (targets, true, CompareFunction::GreaterEqual)
            }
            TreePassKind::Gbuffer | TreePassKind::GbufferDirect => {
                defs.push("GBUFFER_PASS".into());
                let direct = key.kind == TreePassKind::GbufferDirect;
                if direct {
                    defs.push("DIRECT".into());
                }
                (
                    vec![
                        None,
                        key.motion.then(motion_target),
                        Some(plain(DEFERRED_PREPASS_FORMAT)),
                        Some(plain(DEFERRED_LIGHTING_PASS_ID_FORMAT)),
                    ],
                    direct,
                    if direct {
                        CompareFunction::GreaterEqual
                    } else {
                        CompareFunction::Equal
                    },
                )
            }
            TreePassKind::Shadow => {
                defs.push("DEPTH_PASS".into());
                (Vec::new(), true, CompareFunction::GreaterEqual)
            }
        };
        // (An impostor writes its surface's own depth: a fragment in every pass. ★ Under the fade in, every pass's fragment
        // keeps its share of the plant's pixels, the bark's and the rocks' shadows too: `tree_pass.wesl`'s `faded_out`.)
        let fragment_needed =
            !targets.is_empty() || key.cutout || key.impostor || crate::try_trees::object_fade_on();
        // (A cascade's or the depth prepass's cutout needs its fragment; the G-buffer always has one.)
        Ok(RenderPipelineDescriptor {
            label: Some(format!("vd_tree_pass_{:?}", key.kind).into()),
            layout: vec![
                if key.motion {
                    self.view_motion.clone()
                } else {
                    self.view_still.clone()
                },
                if key.gpu {
                    self.far_draw.clone()
                } else {
                    self.empty.clone()
                },
                self.batch_layout.clone(),
                self.look_layout.clone(),
            ],
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: defs.clone(),
                entry_point: Some("vertex".into()),
                buffers: if key.gpu {
                    vec![vertex]
                } else {
                    vec![vertex, instance]
                },
                constants: Default::default(),
            },
            fragment: fragment_needed.then(|| FragmentState {
                shader: self.shader.clone(),
                shader_defs: defs.clone(),
                entry_point: Some("fragment".into()),
                targets,
                ..default()
            }),
            primitive: PrimitiveState {
                cull_mode: (!key.double_sided).then_some(Face::Back),
                unclipped_depth: key.unclipped,
                ..default()
            },
            depth_stencil: Some(DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(write),
                depth_compare: Some(compare),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            ..default()
        })
    }
}

/// The plug-in: the batches' extraction, the pipelines, the draws in the five phases.
pub(crate) struct TreePassPlugin;

impl Plugin for TreePassPlugin {
    fn build(&self, app: &mut App) {
        // ★ THE CROWNS' UPLOADS (T2f, `crate::try_trees`): the main world's tiles' rasters and table, written by the render world.
        app.init_resource::<crate::try_trees::CrownUploads>();
        embedded_asset!(app, "tree_pass.wesl");
        app.add_plugins(ExtractComponentPlugin::<TreeBatch>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<SpecializedMeshPipelines<TreePipeline>>()
            .init_resource::<TreeShared>()
            .init_resource::<crate::try_trees::RenderCrownUploads>()
            .add_systems(ExtractSchedule, crate::try_trees::extract_crown_uploads)
            .add_render_command::<AlphaMask3dPrepass, DrawTree>()
            .add_render_command::<AlphaMask3dDeferred, DrawTree>()
            .add_render_command::<Shadow, DrawTree>()
            .add_systems(
                RenderStartup,
                init_tree_pipeline.after(bevy::pbr::init_prepass_pipeline),
            )
            .add_systems(
                Render,
                (
                    // ★ THE BATCHES PREPARED BEFORE THE QUEUE (2026-12-08, the descent film: the forest vanished while the eye
                    // went down through its last few hundred metres and came back ~1 s after it stopped): the queue skips a
                    // batch whose instances, frame or look are not here, and they were made in `PrepareResources`, AFTER the
                    // queue — so every new batch missed its first frame, and a tile's regroup (its old batches despawned, new
                    // ones spawned) left the tile undrawn for a frame. An eye moving more than `REGROUP_M` a frame regrouped
                    // the meshes' tiles every frame: never drawn. Prepared in `PrepareViews` (after the assets and the meshes,
                    // before the queue) a new batch draws in the frame it is made.
                    prepare_tree_batches.in_set(RenderSystems::PrepareViews),
                    crate::try_trees::write_crown_uploads.in_set(RenderSystems::PrepareResources),
                    queue_trees.in_set(RenderSystems::Queue),
                ),
            );
    }
}

fn init_tree_pipeline(
    mut commands: Commands,
    prepass: Res<PrepassPipeline>,
    device: Res<RenderDevice>,
    assets: Res<AssetServer>,
) {
    let batch_layout = BindGroupLayoutDescriptor::new(
        "vd_tree_batch_layout",
        &BindGroupLayoutEntries::single(
            // (The fragment reads the way to the star: the grass's light through its blades, B313.)
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer_sized(false, std::num::NonZeroU64::new(PLACEMENT_BYTES)),
        ),
    );
    let look_layout = BindGroupLayoutDescriptor::new(
        "vd_tree_look_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX_FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                texture_2d(TextureSampleType::Float { filterable: true }),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                // ★ The variant's crowns' own shade (B367; the vertex stage reads it).
                uniform_buffer_sized(false, std::num::NonZeroU64::new(OWN_SHADE_BYTES)),
            ),
        ),
    );
    let sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("vd_tree_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: bevy::render::render_resource::MipmapFilterMode::Linear,
        // The engine's own glTF sampler takes none; `VD_TREE_ANISO` a measurement's switch (1, 2, 4, 8, 16).
        anisotropy_clamp: crate::terrain::env_or("VD_TREE_ANISO", 1u16),
        ..default()
    });
    commands.insert_resource(TreePipeline {
        view_motion: prepass.view_layout_motion_vectors.clone(),
        view_still: prepass.view_layout_no_motion_vectors.clone(),
        empty: prepass.empty_layout.clone(),
        batch_layout,
        look_layout,
        far_draw: crate::far_trees::draw_layout(),
        shader: load_embedded_asset!(assets.as_ref(), "tree_pass.wesl"),
        sampler,
        depth_clip_control: device
            .features()
            .contains(bevy::render::render_resource::WgpuFeatures::DEPTH_CLIP_CONTROL),
    });
}

/// Words as the GPU reads them (little-endian on every target the game ships).
fn le_bytes(words: &[f32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The instances' vertex buffer: each tree's twelve words.
fn instance_bytes(instances: &[TreeInstance]) -> Vec<u8> {
    let words: Vec<f32> = instances
        .iter()
        .flat_map(|t| {
            t.foot_scale
                .into_iter()
                .chain(t.turn)
                .chain(t.stretch)
                .chain(t.sway)
        })
        .collect();
    le_bytes(&words)
}

/// The placement uniform's words: this frame's origin and facing, last frame's, ★ the wind at the crowns' tops in the frame's
/// axes with its turbulence's intensity (T3), and the sway's clocks ([`sway_clocks`]) this frame and last frame.
fn placement_words(
    (now, fade): ((Vec3, Quat), f32),
    last: (Vec3, Quat),
    wind: Vec4,
    clock: (f64, f64),
    sun: Vec4,
    season: bevy::math::Vec2,
    gust: [Vec4; 4],
) -> [f32; 48] {
    let (o, f) = now;
    let (po, pf) = last;
    let (a, b, w) = sway_clocks(clock.0);
    let (pa, pb, pw) = sway_clocks(clock.1);
    // (The gust field's drift since last frame, metres: its speed times the clocks' step — the motion's own reading.)
    let step = (clock.0 - clock.1) as f32;
    let [ga, gb, gv, gs] = gust;
    [
        o.x,
        o.y,
        o.z,
        // ★ (The frame's fade in, `TreeBatch::fade`: the origin's fourth word.)
        fade,
        f.x,
        f.y,
        f.z,
        f.w,
        po.x,
        po.y,
        po.z,
        0.0,
        pf.x,
        pf.y,
        pf.z,
        pf.w,
        wind.x,
        wind.y,
        wind.z,
        wind.w,
        a,
        b,
        pa,
        pb,
        w,
        pw,
        season.x,
        season.y,
        sun.x,
        sun.y,
        sun.z,
        sun.w,
        ga.x,
        ga.y,
        ga.z,
        ga.w,
        gb.x,
        gb.y,
        gb.z,
        gb.w,
        gv.x * step,
        gv.y * step,
        gv.z * step,
        gv.w,
        gs.x,
        gs.y,
        gs.z,
        gs.w,
    ]
}

/// ★ THE BATCHES' GPU STATE: the instances uploaded when they change; each frame's placement written once a frame (last
/// frame's kept for the motion); each look's bind group once its textures are on the GPU.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected
fn prepare_tree_batches(
    batches: Query<(Entity, &ExtractedTreeBatch)>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    pipeline: Option<Res<TreePipeline>>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    fallback: Res<bevy::render::texture::FallbackImage>,
    time: Res<bevy::time::Time>,
    mut shared: ResMut<TreeShared>,
    suns: Query<&bevy::pbr::ExtractedDirectionalLight>,
) {
    let Some(pipeline) = pipeline else {
        return;
    };
    // ★ THE WAY TO THE STAR (B313: the grass's light through its blades) — the brightest directional light's, one where it shines.
    let sun = suns
        .iter()
        .max_by(|a, b| a.illuminance.total_cmp(&b.illuminance))
        .filter(|l| l.illuminance > 0.0)
        .map_or(Vec4::ZERO, |l| l.transform.back().as_vec3().extend(1.0));
    // ★ THE CLOCK (T3): this frame's seconds and last frame's, once a frame for every batch.
    let t = time.elapsed_secs_f64() * sway_time_rate();
    let last = match shared.clock {
        Some((at, last)) if at == t => last,
        Some((at, _)) => at,
        None => t,
    };
    if shared.clock.is_none_or(|(at, _)| at != t) {
        shared.clock = Some((t, last));
    }
    let clock = (t, last);
    let mut seen_frames = std::collections::BTreeSet::new();
    let mut seen_batches = std::collections::HashSet::new();
    for (entity, batch) in &batches {
        seen_batches.insert(entity);
        // The frame: once a frame, whichever batch names it first.
        if seen_frames.insert(batch.frame) {
            let now = (batch.origin, batch.facing);
            match shared.frames.get_mut(&batch.frame) {
                Some((buffer, _, last)) => {
                    queue.write_buffer(
                        buffer,
                        0,
                        &le_bytes(&placement_words(
                            (now, batch.fade),
                            *last,
                            batch.wind,
                            clock,
                            sun,
                            batch.season,
                            batch.gust,
                        )),
                    );
                    *last = now;
                }
                None => {
                    let buffer = device.create_buffer(&BufferDescriptor {
                        label: Some("vd_tree_placement"),
                        size: PLACEMENT_BYTES,
                        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(
                        &buffer,
                        0,
                        &le_bytes(&placement_words(
                            (now, batch.fade),
                            now,
                            batch.wind,
                            clock,
                            sun,
                            batch.season,
                            batch.gust,
                        )),
                    );
                    let group = device.create_bind_group(
                        "vd_tree_frame_group",
                        &cache.get_bind_group_layout(&pipeline.batch_layout),
                        &BindGroupEntries::single(buffer.as_entire_binding()),
                    );
                    shared.frames.insert(batch.frame, (buffer, group, now));
                }
            }
        }
        // The look: once, when its textures are here.
        let key = look_key(batch);
        if !shared.looks.contains_key(&key)
            && let Some(base) = images.get(batch.base)
        {
            let normal = batch
                .normal
                .and_then(|n| images.get(n))
                .map_or(&fallback.d2.texture_view, |g| &g.texture_view);
            let orm = batch
                .orm
                .and_then(|n| images.get(n))
                .map_or(&fallback.d2.texture_view, |g| &g.texture_view);
            let own = device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("vd_tree_own_shade"),
                contents: &le_bytes(
                    batch
                        .own
                        .as_deref()
                        .unwrap_or(&[1.0; crate::try_trees::OWN_SHADE_WORDS]),
                ),
                usage: BufferUsages::UNIFORM,
            });
            let group = device.create_bind_group(
                "vd_tree_look_group",
                &cache.get_bind_group_layout(&pipeline.look_layout),
                &BindGroupEntries::sequential((
                    &base.texture_view,
                    normal,
                    orm,
                    &pipeline.sampler,
                    own.as_entire_binding(),
                )),
            );
            shared.looks.insert(key, group);
        }
        if batch.gpu.is_some()
            || shared
                .instances
                .get(&entity)
                .is_some_and(|g| Arc::ptr_eq(&g.held, &batch.instances))
        {
            continue;
        }
        let instances = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("vd_tree_instances"),
            contents: &instance_bytes(&batch.instances),
            usage: BufferUsages::VERTEX,
        });
        shared.instances.insert(
            entity,
            TreeBatchGpu {
                instances,
                count: batch.instances.len() as u32,
                held: Arc::clone(&batch.instances),
            },
        );
    }
    // Frames and batches no longer here leave.
    shared.frames.retain(|f, _| seen_frames.contains(f));
    shared.instances.retain(|e, _| seen_batches.contains(e));
}

/// The draw functions of the four phases.
#[derive(bevy::ecs::system::SystemParam)]
struct TreeDraws<'w> {
    depth_cutout: Res<'w, DrawFunctions<AlphaMask3dPrepass>>,
    gbuffer_cutout: Res<'w, DrawFunctions<AlphaMask3dDeferred>>,
    shadow: Res<'w, DrawFunctions<Shadow>>,
}

/// The four phases.
#[derive(bevy::ecs::system::SystemParam)]
struct TreePhases<'w> {
    depth_cutout: ResMut<'w, ViewBinnedRenderPhases<AlphaMask3dPrepass>>,
    gbuffer_cutout: ResMut<'w, ViewBinnedRenderPhases<AlphaMask3dDeferred>>,
    shadow: ResMut<'w, ViewBinnedRenderPhases<Shadow>>,
}

/// The queue's frames (a reading's pace).
static TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A camera's view as the queue reads it: its view, whether it writes the G-buffer and the motion, its cascades' views.
type TreeView = (
    &'static ExtractedView,
    Has<DeferredPrepass>,
    Has<MotionVectorPrepass>,
    Option<&'static bevy::pbr::ViewLightEntities>,
);

/// Which phase a batch stands in (for the queue's difference).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Slot {
    DepthCutout,
    GbufferCutout,
    Shadow,
}

/// ★ THE QUEUE: each view's phases change BY DIFFERENCE — a batch that enters a view's frustum is added, one that leaves it
/// removed, the rest untouched (MEASURED: 712 batches removed and added again in every phase of every view each frame cost more
/// CPU than the draws saved). A batch whose look, frame or mesh is not on the GPU yet waits. The foliage once in the G-buffer
/// with its discard, or depth first under `VD_TREE_DEPTH_FIRST=1`; the bark straight into the G-buffer; every directional
/// cascade.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected
fn queue_trees(
    pipeline: Option<Res<TreePipeline>>,
    mut pipelines: ResMut<SpecializedMeshPipelines<TreePipeline>>,
    cache: Res<PipelineCache>,
    meshes: Res<RenderAssets<RenderMesh>>,
    batches: Query<(Entity, &MainEntity, &ExtractedTreeBatch)>,
    views: Query<TreeView>,
    lights: Query<(Entity, &LightEntity, &ExtractedView)>,
    suns: Query<&bevy::pbr::ExtractedDirectionalLight>,
    shared: Res<TreeShared>,
    draws: TreeDraws,
    mut phases: TreePhases,
    mut placed: Local<std::collections::HashSet<(RetainedViewEntity, Slot, MainEntity)>>,
) {
    let Some(pipeline) = pipeline else {
        return;
    };
    let depth_first = depth_first();
    let draw_depth_cutout = draws.depth_cutout.read().id::<DrawTree>();
    let draw_gbuffer_cutout = draws.gbuffer_cutout.read().id::<DrawTree>();
    let draw_shadow = draws.shadow.read().id::<DrawTree>();
    // Each view's frustum, once a frame.
    let frustum_of = |view: &ExtractedView| {
        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        bevy::camera::primitives::Frustum(bevy::shape::ViewFrustum::from_clip_from_world(
            &clip_from_world,
        ))
    };
    let view_frusta: Vec<_> = views.iter().map(|(v, ..)| frustum_of(v)).collect();
    let light_frusta: Vec<_> = lights.iter().map(|(_, _, v)| frustum_of(v)).collect();
    // ★ THE CASCADES' SLICES (T1b): each directional cascade's camera, the view depths its receivers read it over —
    // `[(1 − overlap)·far_{k−1}, far_k]`, the engine's own blend — and the way to the sun. A batch is drawn into a cascade only
    // where its depths, widened by its shadow's reach, meet that slice (MEASURED in T1a: the outer cascades drew every batch
    // of the reach, ~41 of 81 ms).
    let mut slices: std::collections::BTreeMap<Entity, (Mat4, f32, f32, Vec3)> =
        std::collections::BTreeMap::new();
    // (`VD_TREE_SLICES=0`: every cascade by its box alone, a measurement's control.)
    let by_slice = !std::env::var("VD_TREE_SLICES").is_ok_and(|v| v.trim() == "0");
    for (view, _, _, light_views) in views.iter().filter(|_| by_slice) {
        let Some(light_views) = light_views else {
            continue;
        };
        let view_from_world = view.world_from_view.to_matrix().inverse();
        for &e in &light_views.lights {
            let Ok((
                _,
                LightEntity::Directional {
                    light_entity,
                    cascade_index,
                },
                _,
            )) = lights.get(e)
            else {
                continue;
            };
            let Ok(sun) = suns.get(*light_entity) else {
                continue;
            };
            let config = &sun.cascade_shadow_config;
            let Some(&far) = config.bounds.get(*cascade_index) else {
                continue;
            };
            let near = cascade_index
                .checked_sub(1)
                .and_then(|k| config.bounds.get(k))
                .map_or(0.0, |&b| (1.0 - config.overlap_proportion) * b);
            slices.insert(
                e,
                (view_from_world, near, far, sun.transform.back().as_vec3()),
            );
        }
    }
    let mut now: std::collections::HashSet<(RetainedViewEntity, Slot, MainEntity)> =
        std::collections::HashSet::with_capacity(placed.len());
    let slabs = MeshSlabs::default();
    for (entity, main, batch) in &batches {
        if !shared.looks.contains_key(&look_key(batch))
            || !shared.frames.contains_key(&batch.frame)
            || (batch.gpu.is_none() && !shared.instances.contains_key(&entity))
        {
            continue;
        }
        let Some(mesh) = meshes.get(batch.mesh) else {
            continue;
        };
        let aabb = bevy::camera::primitives::Aabb::from_min_max(batch.bounds.0, batch.bounds.1);
        let world_from_local =
            bevy::math::Affine3A::from_rotation_translation(batch.facing, batch.origin);
        let key = |kind, motion, unclipped| TreeKey {
            kind,
            motion,
            cutout: batch.cutout,
            double_sided: batch.double_sided,
            normal_map: batch.normal.is_some(),
            orm: batch.orm.is_some(),
            unclipped,
            grass: batch.grass,
            rock: batch.rock,
            passes_light: batch.passes_light,
            impostor: batch.impostor,
            far: batch.far,
            gpu: batch.gpu.is_some(),
        };
        let mut specialize = |k: TreeKey| {
            pipelines
                .specialize(&cache, &pipeline, k, &mesh.layout)
                .ok()
        };
        let bin = OpaqueNoLightmap3dBinKey {
            asset_id: batch.mesh.untyped(),
        };
        let set = |pipeline, draw_function| OpaqueNoLightmap3dBatchSetKey {
            pipeline,
            draw_function,
            material_bind_group_index: None,
            slabs,
        };
        for ((view, deferred, motion, _), frustum) in views.iter().zip(&view_frusta) {
            if !deferred || !frustum.intersects_obb(&aabb, &world_from_local, true, true) {
                continue;
            }
            // ★ (A far tile's batch past its trees' reach from this eye: nothing in it is drawn.)
            if batch.reach_m > 0.0 {
                let eye = world_from_local
                    .inverse()
                    .transform_point3(view.world_from_view.translation());
                let (lo, hi) = batch.bounds;
                if (lo - eye).max(eye - hi).max(Vec3::ZERO).length() > batch.reach_m {
                    continue;
                }
            }
            let v = view.retained_view_entity;
            if batch.cutout && depth_first {
                let (Some(depth), Some(gbuffer)) = (
                    specialize(key(TreePassKind::Depth, motion, false)),
                    specialize(key(TreePassKind::Gbuffer, motion, false)),
                ) else {
                    continue;
                };
                now.insert((v, Slot::DepthCutout, *main));
                now.insert((v, Slot::GbufferCutout, *main));
                if !placed.contains(&(v, Slot::DepthCutout, *main))
                    && let Some(p) = phases.depth_cutout.get_mut(&v)
                {
                    p.add(
                        set(depth, draw_depth_cutout),
                        bin.clone(),
                        (entity, *main),
                        InputUniformIndex::default(),
                        BinnedRenderPhaseType::NonMesh,
                    );
                }
                if !placed.contains(&(v, Slot::GbufferCutout, *main))
                    && let Some(p) = phases.gbuffer_cutout.get_mut(&v)
                {
                    p.add(
                        set(gbuffer, draw_gbuffer_cutout),
                        bin.clone(),
                        (entity, *main),
                        InputUniformIndex::default(),
                        BinnedRenderPhaseType::NonMesh,
                    );
                }
                continue;
            }
            let Some(gbuffer) = specialize(key(TreePassKind::GbufferDirect, motion, false)) else {
                continue;
            };
            // ★ THE BARK IN THE ALPHA-MASK PHASE TOO (its pipeline has no discard): Bevy 0.20's deferred node draws the
            // opaque phase only when it holds MESH items (`bevy_core_pipeline` `deferred/node.rs` 225–227: multidrawable,
            // batchable, unbatchable — never non-mesh items alone), so a bark queued there was never drawn while its shadow
            // was (FOUND 2026-11-27: the savanna's pines stood as crowns with no trunks since T1a).
            let slot = Slot::GbufferCutout;
            now.insert((v, slot, *main));
            if placed.contains(&(v, slot, *main)) {
                continue;
            }
            if let Some(p) = phases.gbuffer_cutout.get_mut(&v) {
                p.add(
                    set(gbuffer, draw_gbuffer_cutout),
                    bin.clone(),
                    (entity, *main),
                    InputUniformIndex::default(),
                    BinnedRenderPhaseType::NonMesh,
                );
            }
        }
        // A cascade keeps the casters between the star and its box: no near or far plane. (`VD_TREE_SHADOWS=0`: none, a
        // measurement's switch.)
        // (★ A far tile's pictures cast none: past the near ring a cascade's texel is a tree's size.)
        let shadows =
            !batch.far && !std::env::var("VD_TREE_SHADOWS").is_ok_and(|v| v.trim() == "0");
        // The batch's corners in the view's axes and its height along the ground's up.
        let corners: Vec<Vec3> = (0..8)
            .map(|k| {
                let (lo, hi) = batch.bounds;
                world_from_local.transform_point3(Vec3::new(
                    if k & 1 == 0 { lo.x } else { hi.x },
                    if k & 2 == 0 { lo.y } else { hi.y },
                    if k & 4 == 0 { lo.z } else { hi.z },
                ))
            })
            .collect();
        let height = corners
            .iter()
            .map(|c| (*c - batch.origin).dot(batch.up))
            .fold(0.0f32, f32::max);
        for ((light_view, light, view), frustum) in
            lights.iter().zip(&light_frusta).filter(|_| shadows)
        {
            if !matches!(light, LightEntity::Directional { .. })
                || !frustum.intersects_obb(&aabb, &world_from_local, false, false)
            {
                continue;
            }
            // ★ THE GRASS CASTS INTO THE NEAREST CASCADE ONLY (bevy_grass's `Near`; the grass design §4): its shadows under a
            // metre fall within that cascade's texels; past it the ground's own fold carries the sward's shading.
            if batch.grass
                && (matches!(light, LightEntity::Directional { cascade_index, .. } if *cascade_index > 0)
                    || std::env::var("VD_GRASS_SHADOWS").is_ok_and(|v| v.trim() == "0"))
            {
                // (`VD_GRASS_SHADOWS=0`: the grass casts none — a measurement of its shadow map's share of its tone.)
                continue;
            }
            // ★ A ROCKS BATCH CASTS INTO NO CASCADE WIDER A TEXEL THAN ITS LARGEST CLAST (B396, MEASURED: the rocks the landing's
            // GPU cost — desc36 with the rocks off drew 84–350 ms frames under 300 m against 1.2–2 s with them): a shadow under one
            // texel shows in none of the map's. The cascade's texel off its own view: its orthographic width over its picture's.
            if batch.rock && batch.size_max_m > 0.0 {
                let width_m = 2.0 / view.clip_from_view.x_axis.x.abs().max(f32::MIN_POSITIVE);
                let texel_m = width_m / (view.viewport.z.max(1) as f32);
                if batch.size_max_m < texel_m {
                    continue;
                }
            }
            if let Some(&(view_from_world, near, far, to_sun)) = slices.get(&light_view) {
                // The shadow's reach along the ground: the batch's height over the sun's slope (none culled under 3°).
                let sine = to_sun.dot(batch.up);
                let reach = if sine > 0.05 {
                    height * (1.0 - sine * sine).sqrt() / sine
                } else {
                    f32::INFINITY
                };
                let (lo, hi) =
                    corners
                        .iter()
                        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), c| {
                            let d = -view_from_world.transform_point3(*c).z;
                            (lo.min(d), hi.max(d))
                        });
                if hi + reach < near || lo - reach > far {
                    continue;
                }
            }
            let v = view.retained_view_entity;
            let Some(shadow) = specialize(key(
                TreePassKind::Shadow,
                false,
                pipeline.depth_clip_control,
            )) else {
                continue;
            };
            now.insert((v, Slot::Shadow, *main));
            if placed.contains(&(v, Slot::Shadow, *main)) {
                continue;
            }
            if let Some(p) = phases.shadow.get_mut(&v) {
                p.add(
                    ShadowBatchSetKey {
                        pipeline: shadow,
                        draw_function: draw_shadow,
                        material_bind_group_index: None,
                        slabs,
                    },
                    ShadowBinKey {
                        asset_id: batch.mesh.untyped(),
                    },
                    (entity, *main),
                    InputUniformIndex::default(),
                    BinnedRenderPhaseType::NonMesh,
                );
            }
        }
    }
    // A reading (every 240 frames): the views, the cascades and the batches each holds.
    let mut ticks = TICKS.load(std::sync::atomic::Ordering::Relaxed);
    ticks += 1;
    TICKS.store(ticks, std::sync::atomic::Ordering::Relaxed);
    if ticks.is_multiple_of(240) {
        let mut per: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for (v, slot, _) in &now {
            *per.entry(format!("{slot:?}@{v:?}")).or_default() += 1;
        }
        tracing::info!(
            batches = batches.iter().count(),
            views = views.iter().count(),
            light_views = lights.iter().count(),
            ?per,
            "T1a: the trees' batches in each view"
        );
    }
    // What stood last frame and stands no more leaves its phase.
    for &(v, slot, main) in placed.iter() {
        if now.contains(&(v, slot, main)) {
            continue;
        }
        match slot {
            Slot::DepthCutout => {
                if let Some(p) = phases.depth_cutout.get_mut(&v) {
                    p.remove(main);
                }
            }
            Slot::GbufferCutout => {
                if let Some(p) = phases.gbuffer_cutout.get_mut(&v) {
                    p.remove(main);
                }
            }
            Slot::Shadow => {
                if let Some(p) = phases.shadow.get_mut(&v) {
                    p.remove(main);
                }
            }
        }
    }
    *placed = now;
}

/// The draw: the prepass's view groups, the batch's and the look's, ONE instanced draw of the mesh part.
type DrawTree = (
    SetItemPipeline,
    SetPrepassViewBindGroup<0>,
    SetPrepassViewEmptyBindGroup<1>,
    SetTreeGroups,
    DrawTreeBatch,
);

/// Sets the batch's placement (2) and its look (3).
struct SetTreeGroups;

impl<P: PhaseItem> RenderCommand<P> for SetTreeGroups {
    type Param = SRes<TreeShared>;
    type ViewQuery = ();
    type ItemQuery = Read<ExtractedTreeBatch>;

    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w ExtractedTreeBatch>,
        shared: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let shared = shared.into_inner();
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };
        let (Some((_, frame, _)), Some(look)) = (
            shared.frames.get(&batch.frame),
            shared.looks.get(&look_key(batch)),
        ) else {
            return RenderCommandResult::Skip;
        };
        pass.set_bind_group(2, frame, &[]);
        pass.set_bind_group(3, look, &[]);
        RenderCommandResult::Success
    }
}

/// The batch's one instanced draw.
struct DrawTreeBatch;

impl<P: PhaseItem> RenderCommand<P> for DrawTreeBatch {
    type Param = (
        SRes<RenderAssets<RenderMesh>>,
        SRes<MeshAllocator>,
        SRes<TreeShared>,
        Option<SRes<crate::far_trees::FarGpu>>,
    );
    type ViewQuery = ();
    type ItemQuery = Read<ExtractedTreeBatch>;

    fn render<'w>(
        item_ref: &P,
        _view: (),
        item: Option<&'w ExtractedTreeBatch>,
        (meshes, allocator, shared, far): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(batch) = item else {
            return RenderCommandResult::Skip;
        };
        // ★ A far variant's trees on the GPU: its list bound at its offset, one indexed draw by the cull's count.
        if let Some(variant) = batch.gpu {
            let Some(far) = far else {
                return RenderCommandResult::Skip;
            };
            let far = far.into_inner();
            let (Some((list_offset, args_offset)), Some(group)) = (
                crate::far_trees::variant_draw(far, variant),
                far.draw_group.as_ref(),
            ) else {
                return RenderCommandResult::Skip;
            };
            let allocator = allocator.into_inner();
            let (Some(vertices), Some(indices)) = (
                allocator.mesh_vertex_slice(&batch.mesh),
                allocator.mesh_index_slice(&batch.mesh),
            ) else {
                return RenderCommandResult::Skip;
            };
            let Some(mesh) = meshes.into_inner().get(batch.mesh) else {
                return RenderCommandResult::Skip;
            };
            let RenderMeshBufferInfo::Indexed { index_format, .. } = &mesh.buffer_info else {
                return RenderCommandResult::Skip;
            };
            pass.set_bind_group(1, group, &[list_offset]);
            pass.set_vertex_buffer(0, vertices.buffer.slice(..));
            pass.set_index_buffer(indices.buffer.slice(..), *index_format);
            pass.draw_indexed_indirect(&far.args, args_offset);
            return RenderCommandResult::Success;
        }
        let Some(gpu) = shared.into_inner().instances.get(&item_ref.entity()) else {
            return RenderCommandResult::Skip;
        };
        let allocator = allocator.into_inner();
        let Some(mesh) = meshes.into_inner().get(batch.mesh) else {
            return RenderCommandResult::Skip;
        };
        let Some(vertices) = allocator.mesh_vertex_slice(&batch.mesh) else {
            return RenderCommandResult::Skip;
        };
        pass.set_vertex_buffer(0, vertices.buffer.slice(..));
        pass.set_vertex_buffer(1, gpu.instances.slice(..));
        match &mesh.buffer_info {
            RenderMeshBufferInfo::Indexed {
                index_format,
                count,
            } => {
                let Some(indices) = allocator.mesh_index_slice(&batch.mesh) else {
                    return RenderCommandResult::Skip;
                };
                pass.set_index_buffer(indices.buffer.slice(..), *index_format);
                pass.draw_indexed(
                    indices.range.start..(indices.range.start + count),
                    vertices.range.start as i32,
                    0..gpu.count,
                );
            }
            RenderMeshBufferInfo::NonIndexed => {
                pass.draw(vertices.range, 0..gpu.count);
            }
        }
        RenderCommandResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sway's two clocks fade into each other where each wraps: the first weighs nothing at its wrap, where the second
    /// stands half a period away from its own; and both stay continuous between frames.
    #[test]
    fn the_sway_clocks_wrap_unseen() {
        let (a, b, w) = sway_clocks(SWAY_CLOCK_PERIOD_S * 3.0);
        assert_eq!((a, w), (0.0, 0.0));
        assert_eq!(b, (SWAY_CLOCK_PERIOD_S / 2.0) as f32);
        let (_, _, w) = sway_clocks(SWAY_CLOCK_PERIOD_S * 3.0 + SWAY_CLOCK_PERIOD_S / 4.0);
        assert_eq!(w, 1.0);
        let (a0, b0, _) = sway_clocks(100.0);
        let (a1, b1, _) = sway_clocks(100.0 + 1.0 / 60.0);
        assert!((a1 - a0 - 1.0 / 60.0).abs() < 1e-4);
        assert!((b1 - b0 - 1.0 / 60.0).abs() < 1e-4);
    }
}
