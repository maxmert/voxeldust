//! ★ THE FORWARD PREPASS UNDER THE ONE GEOMETRY PASS (the temporal path's T3; `crate::measure::RenderMeasure::deferred`).
//!
//! Under the one geometry pass the ground draws in the engine's deferred prepass, and the sea stays forward
//! (`crate::terrain`'s sea material: its waves after the depth prepass, once a visible pixel). The engine, though, skips
//! its whole prepass on a camera with a deferred prepass (`bevy_core_pipeline`'s prepass node: "there will be a deferred
//! prepass instead"), so a forward material there wrote no depth and no motion before the main pass. MEASURED (the sea
//! stand, the window's path): the sea's fragment work 15.1–15.4 ms against 12.1–13.4 ms forward (its waves shaded under
//! every covered fragment), and no motion for the water, which the reconstruction reads to carry the waves' history.
//!
//! This node draws the engine's own forward prepass phases (opaque and masked) on such a camera, into the same depth and
//! motion targets, right before the deferred prepass — the engine's prepass node's own pass, step for step, without its
//! bail-out. The first pass to name a target clears it and the deferred prepass then loads it, so the ground drawn after
//! it is tested against the sea's depth, and the deferred prepass's own copy of the depth carries both.
//!
//! **Example.** The sea stand under `VD_DEFERRED=1`: this pass writes the sea sheets' depth and motion; the deferred
//! prepass writes the ground's surface words where the ground stands in front; the main pass shades the sea once per
//! visible pixel.

use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::prepass::{
    AlphaMask3dPrepass, DeferredPrepass, Opaque3dPrepass, ViewPrepassTextures,
};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::render_graph::{
    NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
};
use bevy::render::render_phase::{TrackedRenderPass, ViewBinnedRenderPhases};
use bevy::render::render_resource::{CommandEncoderDescriptor, RenderPassDescriptor, StoreOp};
use bevy::render::renderer::RenderContext;
use bevy::render::view::{ExtractedView, ViewDepthTexture};

/// The plug-in: the node, between the engine's prepass and its deferred prepass.
pub(crate) struct ForwardPrepassPlugin;

impl Plugin for ForwardPrepassPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_render_graph_node::<ViewNodeRunner<ForwardPrepassNode>>(
                Core3d,
                ForwardPrepassLabel,
            )
            .add_render_graph_edges(
                Core3d,
                (
                    Node3d::EarlyPrepass,
                    ForwardPrepassLabel,
                    Node3d::EarlyDeferredPrepass,
                ),
            );
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct ForwardPrepassLabel;

/// ★ THE PASS: on a camera with a deferred prepass, the forward materials' prepass (the engine skips it there).
#[derive(Default)]
struct ForwardPrepassNode;

impl ViewNode for ForwardPrepassNode {
    type ViewQuery = (
        &'static ExtractedCamera,
        &'static ExtractedView,
        &'static ViewDepthTexture,
        &'static ViewPrepassTextures,
        Option<&'static MainPassResolutionOverride>,
        Has<DeferredPrepass>,
    );

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (camera, view, depth, prepass, resolution_override, deferred): QueryItem<
            'w,
            '_,
            Self::ViewQuery,
        >,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        if !deferred {
            return Ok(());
        }
        let (Some(opaque_phases), Some(mask_phases)) = (
            world.get_resource::<ViewBinnedRenderPhases<Opaque3dPrepass>>(),
            world.get_resource::<ViewBinnedRenderPhases<AlphaMask3dPrepass>>(),
        ) else {
            return Ok(());
        };
        let (Some(opaque), Some(mask)) = (
            opaque_phases.get(&view.retained_view_entity),
            mask_phases.get(&view.retained_view_entity),
        ) else {
            return Ok(());
        };
        if opaque.is_empty() && mask.is_empty() {
            return Ok(());
        }
        let diagnostics = render_context.diagnostic_recorder();
        // The engine's prepass layout: the normal and the motion, and no target in the deferred prepass's two slots.
        let mut color_attachments = vec![
            prepass.normal.as_ref().map(|t| t.get_attachment()),
            prepass.motion_vectors.as_ref().map(|t| t.get_attachment()),
            None,
            None,
        ];
        if color_attachments.iter().all(Option::is_none) {
            color_attachments.clear();
        }
        let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Store));
        let viewport =
            Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override);
        let view_entity = graph.view_entity();
        render_context.add_command_buffer_generation_task(move |render_device| {
            let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("vd_forward_prepass_command_encoder"),
            });
            let pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("vd_forward_prepass"),
                color_attachments: &color_attachments,
                depth_stencil_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut pass = TrackedRenderPass::new(&render_device, pass);
            let span = diagnostics.pass_span(&mut pass, "vd_forward_prepass");
            if let Some(viewport) = viewport.as_ref() {
                pass.set_camera_viewport(viewport);
            }
            if let Err(err) = opaque.render(&mut pass, world, view_entity) {
                tracing::error!(?err, "the forward prepass's opaque phase failed");
            }
            if let Err(err) = mask.render(&mut pass, world, view_entity) {
                tracing::error!(?err, "the forward prepass's masked phase failed");
            }
            span.end(&mut pass);
            drop(pass);
            encoder.finish()
        });
        Ok(())
    }
}
