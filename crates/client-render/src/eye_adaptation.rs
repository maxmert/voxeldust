//! ★ THE EYE'S ADAPTATION AS THE CAMERA'S EXPOSURE (ruling B334; the law `vd_client::eye_adaptation`; the study
//! `docs/investigation/2026-12-01/eye_adaptation_sources.md`). Each frame the meter pass (`eye_meter.wesl`) reads the
//! log-average true luminance of the whole reconstructed view; the reading comes back a frame or two later (Bevy's
//! `gpu_readback`); the eye adapts toward it by the light-adaptation law, and the picture camera's exposure becomes the
//! reference exposure times the law's gain — a PRE-exposure: every pass that multiplies by the view's exposure (the ground,
//! the sky, the clouds) draws at it, so the 16-bit picture keeps its range at night. The star's illuminance stays the
//! reference's (`terrain::sun_lux` at the engine's default exposure), so the gain is the picture's own scale. The
//! reconstruction's and the clouds' histories are carried across an exposure's step (`reconstruction.rs`, `clouds.rs`).
//!
//! `VD_EYE_ADAPT=0` keeps the reference exposure (today's picture, a run's control).
//!
//! **Example.** Under the water the view's log-average falls ~15× under the sunlit view's; within half a second the
//! exposure rises ~4 stops and the blue water reads as the eye sees it.

use std::sync::{Arc, Mutex};

use bevy::asset::{RenderAssetUsages, embedded_asset, load_embedded_asset};
use bevy::camera::Exposure;
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::prelude::*;
use bevy::render::extract_component::{ExtractComponent, ExtractComponentPlugin};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::binding_types::{
    storage_buffer_sized, texture_2d, uniform_buffer,
};
use bevy::render::render_resource::{
    BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, CachedComputePipelineId,
    ComputePassDescriptor, ComputePipelineDescriptor, PipelineCache, ShaderStages, ShaderType,
    TextureSampleType, UniformBuffer,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::storage::{GpuShaderBuffer, ShaderBuffer};
use bevy::render::view::ViewTarget;
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

/// The picture camera the eye looks through (extracted, so the meter pass runs on its view alone).
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub(crate) struct EyeMetered;

/// The meter's buffer and this frame's picture unit, extracted for the render world.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub(crate) struct EyeMeterFrame {
    buffer: Handle<ShaderBuffer>,
    /// ★ The fixations' work (`eye_meter.wesl`'s `work`: the spots, then two words a spot row).
    work: Handle<ShaderBuffer>,
    /// cd/m² one picture value stands for at this frame's exposure.
    cd_per_value: f32,
}

/// ★ THE EYE'S STATE (the main world): the view's last metered log-average, the adapted luminance, cd/m², and the gain.
#[derive(Resource, Default)]
pub(crate) struct EyeState {
    target_cd: Option<f64>,
    adapted_cd: Option<f64>,
    /// ★ The bench's two loops' states (B368, [`slow_loop_s`]): the fast and the slow, cd/m².
    loops_cd: Option<(f64, f64)>,
    pub(crate) gain: Option<f64>,
    /// When the reading was last logged (`VD_EYE_LOG=1`), s.
    logged_at: f64,
}

/// ★ THE TWO LOOPS' SLOW TIME CONSTANT (B370: `vd_client::eye_adaptation::two_loops` the eye's law, its slow loop
/// [`vd_client::eye_adaptation::SLOW_LOOP_TAU_S`]); the bench's `VD_BENCH_EYE_SLOW_S=<s>` another, `=0` the one loop before B370
/// (Durand & Dorsey's, the control).
fn slow_loop_s() -> Option<f64> {
    static S: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("VD_BENCH_EYE_SLOW_S") {
        Ok(v) => v.trim().parse::<f64>().ok().filter(|s| *s > 0.0),
        Err(_) => Some(vd_client::eye_adaptation::SLOW_LOOP_TAU_S),
    })
}

/// The newest reading (the sum of the logs and the count), handed from the readback's observer.
#[derive(Resource, Default, Clone)]
struct EyeReading(Arc<Mutex<Option<(f32, f32)>>>);

pub(crate) struct EyeAdaptationPlugin;

impl Plugin for EyeAdaptationPlugin {
    fn build(&self, app: &mut App) {
        if !vd_client::eye_adaptation::on() {
            return;
        }
        embedded_asset!(app, "eye_meter.wesl");
        app.init_resource::<EyeState>()
            .init_resource::<EyeReading>()
            .add_plugins((
                ExtractComponentPlugin::<EyeMetered>::default(),
                ExtractResourcePlugin::<EyeMeterFrame>::default(),
            ))
            .add_systems(Update, (start_meter, adapt_eye).chain());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<MeterUniform>()
            .add_systems(RenderStartup, init_pipeline)
            .add_systems(Render, prepare_meter.in_set(RenderSystems::Prepare))
            .add_systems(
                Core3d,
                meter_pass
                    .in_set(Core3dSystems::EarlyPostProcess)
                    .after(crate::reconstruction::reconstruct)
                    .before(crate::points::points_pass),
            );
    }
}

/// The meter's buffer, its readback and the picture camera's mark, made once.
fn start_meter(
    mut commands: Commands,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    frame: Option<Res<EyeMeterFrame>>,
    reading: Res<EyeReading>,
    cams: Query<Entity, (With<crate::FollowCam>, Without<EyeMetered>)>,
) {
    for cam in &cams {
        commands.entity(cam).insert(EyeMetered);
    }
    if frame.is_some() {
        return;
    }
    let buffer = buffers.add(ShaderBuffer::new(
        vec![0.0f32; 2],
        RenderAssetUsages::RENDER_WORLD,
    ));
    let slot = reading.0.clone();
    commands
        .spawn(Readback::buffer(buffer.clone()))
        .observe(move |event: On<ReadbackComplete>| {
            let words: Vec<f32> = event
                .data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            if let (Some(&sum), Some(&count), Ok(mut held)) =
                (words.first(), words.get(1), slot.lock())
            {
                *held = Some((sum, count));
            }
        });
    let work = buffers.add(ShaderBuffer::new(
        vec![0.0f32; (MAX_SPOTS + 4 * MAX_SPOT_ROWS) as usize],
        RenderAssetUsages::RENDER_WORLD,
    ));
    commands.insert_resource(EyeMeterFrame {
        buffer,
        work,
        cd_per_value: 0.0,
    });
}

/// ★ THE EYE ADAPTS (the main world, each frame): the newest reading becomes the target, the adapted luminance steps toward
/// it by the law's time, and the picture camera's exposure is the reference exposure times the law's gain; the meter reads
/// the next frame's picture at that exposure.
fn adapt_eye(
    time: Res<Time>,
    reading: Res<EyeReading>,
    mut state: ResMut<EyeState>,
    terrain: Option<Res<crate::terrain::Terrain>>,
    mut frame: Option<ResMut<EyeMeterFrame>>,
    mut cams: Query<&mut Exposure, With<crate::FollowCam>>,
) {
    use vd_client::eye_adaptation as law;
    // The picture's unit: a white face square to the star draws one, at its illuminance outside the air over π.
    let Some(cd_per_unit) = terrain
        .as_ref()
        .and_then(|t| t.sun_star)
        .map(|(luma, distance_m)| {
            vd_client::eye_law::star_lux(luma, distance_m) / std::f64::consts::PI
        })
        .filter(|u| *u > 0.0)
    else {
        return;
    };
    if let Some((sum, count)) = reading.0.lock().ok().and_then(|mut r| r.take())
        && count > 0.0
    {
        state.target_cd = Some(f64::from(sum / count).exp());
    }
    let gain = state.target_cd.map_or(1.0, |target| {
        let dt = f64::from(time.delta_secs());
        let adapted = if let Some(slow_s) = slow_loop_s() {
            // ★ (B370: the two loops, the slow at its law's 28 s or the bench's.)
            let (f, s) = state.loops_cd.unwrap_or((target, target));
            let (f, s, a) = law::two_loops(f, s, target, dt, slow_s);
            state.loops_cd = Some((f, s));
            a
        } else {
            state
                .adapted_cd
                .map_or(target, |a| law::adapt(a, target, dt))
        };
        state.adapted_cd = Some(adapted);
        law::gain(adapted, cd_per_unit)
    });
    state.gain = Some(gain);
    // ★ (`VD_EYE_LOG=1`: the meter's target, the adapted luminance and the gain in stops, every two seconds — a reading.)
    if std::env::var("VD_EYE_LOG").is_ok_and(|v| v.trim() == "1") {
        let now = time.elapsed_secs_f64();
        if now - state.logged_at >= 2.0 {
            state.logged_at = now;
            tracing::info!(
                target_cd = state.target_cd.unwrap_or(f64::NAN),
                adapted_cd = state.adapted_cd.unwrap_or(f64::NAN),
                gain_stops = gain.log2(),
                cd_per_unit,
                fixation = vd_client::eye_adaptation::fixation_on(),
                "EYE the meter's reading"
            );
        }
    }
    let reference = Exposure::default().ev100;
    let ev100 = reference - gain.log2() as f32;
    for mut exposure in &mut cams {
        if (exposure.ev100 - ev100).abs() > 1e-4 {
            exposure.ev100 = ev100;
        }
    }
    if let Some(frame) = frame.as_deref_mut() {
        frame.cd_per_value = (cd_per_unit / gain) as f32;
    }
}

/// The meter's uniform: `Meter` in `eye_meter.wesl`.
#[derive(ShaderType, Clone, Copy, Default)]
struct MeterGpu {
    cd_per_value: f32,
    floor_cd: f32,
    size: UVec2,
    /// ★ The tangents of the view's half angles and the fixations' spots across and down.
    tan_half: Vec2,
    spots: UVec2,
}

/// ★ The fixations' spots at most (`eye_meter.wesl`'s `MAX_SPOTS`): 128 × 128, a view up to ~130° across at 1° each.
const MAX_SPOT_ROWS: u32 = 128;
const MAX_SPOTS: u32 = MAX_SPOT_ROWS * MAX_SPOT_ROWS;

/// ★ The spots across a view whose half angle has tangent `t`: one a degree at the centre (Ward Larson et al. 1997, eq. 1:
/// `S = 2·tan(θ/2)/0.01745`), at most [`MAX_SPOT_ROWS`].
fn spots_across(t: f32) -> u32 {
    let degree = (vd_client::eye_adaptation::FOVEA_DEG as f32).to_radians();
    ((2.0 * t / degree).round() as u32).clamp(1, MAX_SPOT_ROWS)
}

#[derive(Resource, Default)]
struct MeterUniform(UniformBuffer<MeterGpu>, bool);

#[derive(Resource)]
struct MeterPipeline {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    /// ★ The fixations' three passes.
    spots: CachedComputePipelineId,
    rows: CachedComputePipelineId,
    total: CachedComputePipelineId,
}

fn init_pipeline(mut commands: Commands, assets: Res<AssetServer>, cache: Res<PipelineCache>) {
    let layout = BindGroupLayoutDescriptor::new(
        "vd_eye_meter_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    0,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (1, uniform_buffer::<MeterGpu>(false)),
                (2, storage_buffer_sized(false, None)),
                (3, storage_buffer_sized(false, None)),
            ),
        ),
    );
    let shader = load_embedded_asset!(assets.as_ref(), "eye_meter.wesl");
    let queue = |entry: &str| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("vd_eye_{entry}").into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            entry_point: Some(entry.to_owned().into()),
            ..default()
        })
    };
    let (pipeline, spots, rows, total) = (
        queue("meter_view"),
        queue("meter_spots"),
        queue("meter_rows"),
        queue("meter_total"),
    );
    commands.insert_resource(MeterPipeline {
        layout,
        pipeline,
        spots,
        rows,
        total,
    });
}

/// This frame's unit and the picture's size into the meter's uniform.
fn prepare_meter(
    frame: Option<Res<EyeMeterFrame>>,
    views: Query<(&ViewTarget, &bevy::render::view::ExtractedView), With<EyeMetered>>,
    mut uniform: ResMut<MeterUniform>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    uniform.1 = false;
    let (Some(frame), Some((target, view))) = (frame, views.iter().next()) else {
        return;
    };
    let size = target.main_texture().size();
    // The view's half-angle tangents off its projection (a perspective view: the matrix's diagonal holds their inverses).
    let p = view.clip_from_view;
    let tan_half = Vec2::new(
        1.0 / p.x_axis.x.abs().max(1.0e-6),
        1.0 / p.y_axis.y.abs().max(1.0e-6),
    );
    uniform.0.set(MeterGpu {
        cd_per_value: frame.cd_per_value,
        floor_cd: vd_client::eye_law::NATURAL_NIGHT_SKY_CD_M2 as f32,
        size: UVec2::new(size.width, size.height),
        tan_half,
        spots: UVec2::new(spots_across(tan_half.x), spots_across(tan_half.y)),
    });
    uniform.0.write_buffer(&device, &queue);
    uniform.1 = frame.cd_per_value > 0.0;
}

/// ★ THE METER PASS: one workgroup over the reconstructed picture, before the star sprites.
fn meter_pass(
    view: ViewQuery<&ViewTarget, With<EyeMetered>>,
    frame: Option<Res<EyeMeterFrame>>,
    uniform: Res<MeterUniform>,
    pipeline: Option<Res<MeterPipeline>>,
    cache: Res<PipelineCache>,
    buffers: Res<RenderAssets<GpuShaderBuffer>>,
    mut ctx: RenderContext,
) {
    let target = view.into_inner();
    let (Some(frame), Some(pipeline), true) = (frame, pipeline, uniform.1) else {
        return;
    };
    let (Some(compute), Some(buffer), Some(work), Some(params)) = (
        cache.get_compute_pipeline(pipeline.pipeline),
        buffers.get(&frame.buffer),
        buffers.get(&frame.work),
        uniform.0.binding(),
    ) else {
        return;
    };
    // ★ The fixations' law (`VD_EYE_FIXATION=0`: the whole view's log-average, the control).
    let fixation = if vd_client::eye_adaptation::fixation_on() {
        match (
            cache.get_compute_pipeline(pipeline.spots),
            cache.get_compute_pipeline(pipeline.rows),
            cache.get_compute_pipeline(pipeline.total),
        ) {
            (Some(a), Some(b), Some(c)) => Some((a, b, c)),
            _ => return,
        }
    } else {
        None
    };
    let spots = uniform.0.get().spots;
    let device = ctx.render_device().clone();
    let group = device.create_bind_group(
        "vd_eye_meter_bind_group",
        &cache.get_bind_group_layout(&pipeline.layout),
        &BindGroupEntries::with_indices((
            (0, target.main_texture_view()),
            (1, params),
            (2, buffer.buffer.as_entire_binding()),
            (3, work.buffer.as_entire_binding()),
        )),
    );
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("vd_eye_meter"),
            timestamp_writes: None,
        });
    pass.set_bind_group(0, &group, &[]);
    if let Some((spots_pass, rows_pass, total_pass)) = fixation {
        pass.set_pipeline(spots_pass);
        pass.dispatch_workgroups(spots.x.div_ceil(8), spots.y.div_ceil(8), 1);
        pass.set_pipeline(rows_pass);
        pass.dispatch_workgroups(spots.y, 1, 1);
        pass.set_pipeline(total_pass);
        pass.dispatch_workgroups(1, 1, 1);
    } else {
        pass.set_pipeline(compute);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

#[cfg(test)]
mod tests {
    /// ★ THE LAW'S DISPLAY WHITE IS THE GATES' SEAT (B27): `vd_client::eye_adaptation` states it beside the harness's own.
    /// ★ The shader's fixations' constants are the law's.
    #[test]
    fn the_meters_constants_are_the_laws() {
        let s = include_str!("eye_meter.wesl");
        let read = |name: &str| -> f64 {
            s.lines()
                .find(|l| l.starts_with(&format!("const {name}: ")))
                .and_then(|l| l.split('=').nth(1))
                .map(|v| v.trim().trim_end_matches(';').trim_end_matches('u').parse().unwrap_or(f64::NAN))
                .unwrap_or(f64::NAN)
        };
        use vd_client::eye_adaptation as law;
        assert_eq!(read("FOVEAL_SHARE"), law::FOVEAL_SHARE);
        assert_eq!(read("FOVEA_DEG"), law::FOVEA_DEG);
        assert_eq!(read("FIXATION_SIGMA2"), law::FIXATION_SIGMA2);
        assert_eq!(read("FIXATION_NU"), law::FIXATION_NU);
        assert_eq!(read("MAX_SPOTS"), f64::from(super::MAX_SPOTS));
        let b = vd_client::eye_law::WEBER_COEFFICIENTS;
        for (k, name) in ["WEBER_B1", "WEBER_B2", "WEBER_B3", "WEBER_B4", "WEBER_B5"].iter().enumerate() {
            assert_eq!(read(name), b[k], "{name}");
        }
        // One spot a degree: a 45° view holds 47 rows down (Ward's eq. 1: 2·tan 22.5° / 0.01745).
        assert_eq!(super::spots_across(22.5f32.to_radians().tan()), 47);
    }

    #[test]
    fn the_laws_display_white_is_the_reference_seat() {
        assert_eq!(
            vd_client::eye_adaptation::DISPLAY_WHITE_CD_M2,
            vd_client_harness::eye::REFERENCE_DISPLAY.white_cd_m2
        );
    }
}
