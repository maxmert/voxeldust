//! `vd-client-render` (Tier-B, P1.5 Slice 3 T4) — the windowed Bevy client.
//!
//! This is the ONLY place wgpu/winit/Bevy live. It is a pure CONSUMER of the
//! renderer-free core: it reads an immutable [`RenderSnapshot`] the core thread
//! publishes lock-free (via `ArcSwap`) and writes injected [`InputAction`]s into the
//! SAME bounded mailbox `vdctl` feeds — so a windowed keypress is byte-identical to a
//! dev-control command, and the sim/netcode runs at a deterministic 20 Hz on its own
//! thread while this window interpolates smoothly at the display refresh rate.
//!
//! No prediction: poses come from [`RenderSnapshot::rendered`] (delivered + interpolated,
//! never extrapolated). Mouse-look turns the LOCAL camera immediately (a view-only
//! response); the rendered ENTITY orientation stays server-delivered. ALL branching
//! logic lives in `vd-client-harness` (Tier-A); this crate is the glue, proven by the
//! human-in-the-loop window + (T6) `G-RENDER-SMOKE`, not by `llvm-cov`.

/// ★ THE RENDER DIAGNOSTICS ARE A MEASUREMENT'S SWITCH (2026-09-24, the window's heat and its
/// crash): `VD_RENDER_DIAG=1` turns on the engine's per-pass timing and the GPU timestamp features
/// it needs; by default both are off. MEASURED in the window on the Apple M4 Pro: every pass's GPU
/// time read ZERO (the engine writes a pass's timestamps INSIDE the pass, which this GPU does not
/// offer), while the recorder still made a new timestamp set for every frame whose readback had
/// not returned — and when frames outran the readbacks the driver ran out of counter buffers
/// ("Failed to create counter sample buffer: Cannot allocate sample buffer"), the device was lost
/// and the window panicked in `Surface::present`: the owner's night-side crash of 2026-09-23 and
/// the unpaced window of 2026-09-24, one signature. The frame time (the engine's frame-time
/// diagnostic) stays on; it needs no GPU query.
///
/// Example: the owner flies the window and no counter buffer is ever made; a measurement that
/// wants the passes' CPU time runs the window with `VD_RENDER_DIAG=1`.
const RENDER_DIAG_ENV: &str = "VD_RENDER_DIAG";

fn render_diag() -> bool {
    std::env::var(RENDER_DIAG_ENV).is_ok_and(|v| v == "1")
}

/// ★ THE CAPTURE'S PICTURE FORMAT, STATED (the move to Bevy 0.20, UP3 item 8): what `TextureFormat::bevy_default()`
/// returns on Bevy 0.18 — 8-bit sRGB RGBA, the bytes the readback and every picture gate read — written down so a newer
/// Bevy cannot change the captured bytes' meaning in silence.
pub(crate) const CAPTURE_FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;

/// The render plugin. The GPU timestamps the diagnostics switch (D8-8's frame anatomy) and the GPU clock (`gpu_clock`)
/// read come with every feature the adapter offers.
fn timestamped_render_plugin() -> bevy::render::RenderPlugin {
    let settings = bevy::render::settings::WgpuSettings {
        // ★ STATED, NOT INHERITED (the move to Bevy 0.20, UP3 item 7): every feature the adapter offers — so the GPU
        // recipe's 64-bit integers (`SHADER_INT64`, F7) never hang on a default; Bevy 0.18's own default written down
        // (it also reads `WGPU_SETTINGS_PRIO`, which this statement retires).
        priority: bevy::render::settings::WgpuSettingsPriority::Functionality,
        // ★ NO FEATURE ASKED BEYOND THE ADAPTER'S (the move to Bevy 0.20): the timestamps were asked here on top, and
        // MEASURED on wgpu 30 the M4 no longer offers `TIMESTAMP_QUERY_INSIDE_ENCODERS` — a feature asked and not offered
        // ends the client at the device's creation. The clock stamps passes (`TIMESTAMP_QUERY`), which the adapter
        // offers; without it the clock says so and stays off (`gpu_clock`'s `finish`).
        ..Default::default()
    };
    bevy::render::RenderPlugin {
        render_creation: settings.into(),
        ..Default::default()
    }
}

/// The engine's render diagnostics, added only under [`RENDER_DIAG_ENV`]; the GPU's own clock,
/// only under its switch (`gpu_clock::GPU_CLOCK_ENV`).
struct RenderDiagSwitch;

impl Plugin for RenderDiagSwitch {
    fn build(&self, app: &mut App) {
        if render_diag() {
            app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
        }
        if gpu_clock::gpu_clock() {
            app.add_plugins(gpu_clock::GpuClockPlugin);
        }
        // ★ THE PIPELINE METER (G-NO-STALL): a reading for the stamp, always on (it counts the cache once a frame).
        app.add_plugins(pipeline_meter::PipelineMeterPlugin);
        // ★ THE MEMORY REPORT (`VD_MEM_LOG=1`; the orbit film's 17–26 GB client): a reading only.
        app.add_plugins(mem_report::MemReportPlugin);
    }
}

/// THE GPU SPIKE's handle on the graphics library (ruling V17 item 3): the bins' spike builds a
/// bare compute device with feature flags Bevy's app does not request.
pub use wgpu;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::time::Instant;

use arc_swap::ArcSwap;
use bevy::app::{AppExit, ScheduleRunnerPlugin};
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{CompositingSpace, RenderTarget};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::ecs::schedule::ScheduleLabel;
use bevy::image::TextureFormatPixelInfo;
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{
    Buffer, BufferDescriptor, BufferUsages, Extent3d, MapMode, PollType, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TextureFormat, TextureUsages,
};
use bevy::render::renderer::{RenderContext, RenderDevice};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderSystems};
use bevy::window::{CursorGrabMode, CursorOptions, ExitCondition, PrimaryWindow};
use bevy::winit::WinitPlugin;
use bevy_egui::{
    EguiContext, EguiContexts, EguiGlobalSettings, EguiPlugin, EguiPrimaryContextPass,
    EguiSchedule, PrimaryEguiContext, egui,
};
use crossbeam_channel::{Receiver, Sender};
use vd_client::net::ClientPhase;
use vd_client::realm_scene::{
    BodyKind, MARKER_CLASS_SRGB, MeshPrim, PrimTransform, RealmBox, Vertex, point_sprite_vertices,
    to_render_prims,
};
use vd_client::render_snapshot::RenderSnapshot;
use vd_client_harness::camera::FollowCamera;
use vd_client_harness::capture::{capture_rel_path, motion_rel_for, probe_rel_for};
use vd_client_harness::input_map::{self, MovementKeys, mouse_look};
use vd_client_harness::manifest::CaptureKind;
use vd_core::EntityId;
use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_devproto::InputAction;
// S11's star sprite: the custom material's surface. Spelled out rather than glob-imported so a reader
// can see which crate each name comes from — these span four of Bevy's sub-crates.
use bevy::mesh::{MeshVertexAttribute, MeshVertexBufferLayoutRef, VertexFormat};
use bevy::pbr::{MaterialPipeline, MaterialPipelineKey, MaterialPlugin};
use bevy::render::render_resource::{
    AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
};
use bevy::shader::ShaderRef;

// ---- render tuning (named consts; no inline magic numbers) ----------------------
const WINDOW_W: u32 = 1280;
const WINDOW_H: u32 = 720;
/// The scene clear color (sRGB) — the cleared-background of BOTH the windowed and the
/// headless-capture cameras (single-sourced so the two can never drift, and so the
/// G-RENDER-SMOKE content check measures content against the one true background). Deep-space
/// BLACK: every point of light is a REAL streamed realm, so the gaps between them are empty space
/// and must read as such (owner ruling 2026-08-20 — "No unreachable star sky spheres please!").
const CLEAR_SRGB: [f32; 3] = [0.0, 0.0, 0.0];
/// The dot marker's BASE world radius (m). `pub` so the pixel gates size the dot's projected
/// rectangle from the SAME base the renderer draws — through the one shared
/// `vd_client_harness::camera::marker_world_radius` floor (see `sync_world`'s marker scale).
///
/// TAKEN FROM Tier-A (`vd_client::realm_scene::POINT_SOURCE_BASE_RADIUS_M`), never restated: the
/// avatar dot and a unit-luminosity star marker are the SAME point-source ladder (window lane
/// Slice D), and two spellings of one convention is how they would drift.
pub const DOT_RADIUS: f32 = vd_client::realm_scene::POINT_SOURCE_BASE_RADIUS_M as f32;
/// Reference-scene extents so motion is VISIBLE in the empty stub world (P1.5 has no
/// terrain): a ground plate + a ring of distinct landmark pillars for parallax. Pure
/// render scaffolding — replaced wholesale by real terrain at P4, never extended.
const GROUND_HALF: f32 = 250.0;
const LANDMARK_RING_RADIUS: f32 = 25.0;
const LANDMARK_HEIGHT: f32 = 6.0;
const LANDMARK_COLORS: [Color; 8] = [
    Color::srgb(0.9, 0.3, 0.3),
    Color::srgb(0.9, 0.6, 0.2),
    Color::srgb(0.9, 0.9, 0.2),
    Color::srgb(0.3, 0.9, 0.3),
    Color::srgb(0.2, 0.8, 0.8),
    Color::srgb(0.3, 0.5, 0.95),
    Color::srgb(0.6, 0.3, 0.9),
    Color::srgb(0.9, 0.3, 0.7),
];
/// Offscreen capture resolution. Width chosen so `width*4` is NOT a multiple of 256
/// (1280*4 = 5120 IS a multiple → no padding; use 1284 to force the 256-byte row-pad
/// strip path that the readback must handle). Height even. PUBLIC so a capture-gate test
/// (`render_boxes_smoke`) can reconstruct the exact `fit_camera_to_scene` camera the offscreen
/// render used, and project a box's screen AABB against the very pixels it produced.
pub const CAPTURE_W: u32 = 1284;
/// THE reference view's row count (`vd_core::geometry::REFERENCE_VIEW_ROWS_PX`): the same number a
/// shard's drawable floor reads, so "one pixel" means the same thing on both sides.
pub const CAPTURE_H: u32 = vd_core::geometry::REFERENCE_VIEW_ROWS_PX as u32;
/// THE CAPTURE'S GRID: [`CAPTURE_W`] × [`CAPTURE_H`], or for a MEASUREMENT of the per-pixel work at a bigger window
/// `VD_CAPTURE_GRID=<w>x<h>` (the render grid; under the reconstruction the display grows from it by the render scale). The
/// ladder's detail rules read the reference view's pixel whatever this is, as the window's do at any size.
#[must_use]
pub fn capture_grid() -> UVec2 {
    static GRID: std::sync::OnceLock<UVec2> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        std::env::var("VD_CAPTURE_GRID")
            .ok()
            .and_then(|v| {
                let (w, h) = v.split_once('x')?;
                Some(UVec2::new(w.trim().parse().ok()?, h.trim().parse().ok()?))
            })
            .unwrap_or(UVec2::new(CAPTURE_W, CAPTURE_H))
    })
}

/// Frames to render before the first capture can serve (let the render world warm up +
/// the egui pass + the readback pipeline fill — the spike used 8).
const CAPTURE_PRE_ROLL: u32 = 8;

/// Which app to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    /// A real window for a human (winit + egui primary-context HUD).
    Windowed,
    /// Headless offscreen render → wgpu readback → PNG on request (the AGENT's eyes; no
    /// display needed). egui composites into the captured image via the multipass schedule.
    Capture,
}

/// A capture request from the dev-control listener to the render thread. The listener has
/// ALREADY done any `--at-tick` wait (reusing wait-until on the delivered universe tick),
/// so this is just "capture the current frame now → reply with the path".
pub struct CaptureJob {
    /// Screenshot (→ `shots/`) or one record Frame (→ `frames/`); also the manifest kind.
    pub kind: CaptureKind,
    /// Optional agent name for the file (else a frame counter).
    pub label: Option<String>,
    /// The render thread sends the result here (or an Err string).
    pub reply: Sender<Result<CaptureResult, String>>,
    /// THE EXACT FRAME (slice 8 step 6): serve this frame index and no other — the frame after
    /// the one a pair's first capture returned. `None` serves the freshest frame rendered at or
    /// after the request. An exact frame the ring no longer holds is refused (an `Err`), never
    /// stood in for by a later one.
    pub exact_frame: Option<u64>,
    /// ★ A CONVERGED STILL (the temporal path's T2; the design §12.2): the capture restarts every
    /// reconstructed view's history once (the tool's reset) and serves the first frame of a whole
    /// jitter cycle at or past the history's count cap (`vd_client::reconstruction::converged_frames`),
    /// so two captures of one stand read one history and one phase. Without the reconstruction it is
    /// the freshest frame, as any job.
    pub converge: bool,
    /// ★ THE FILES' OWN ANSWER (2026-10-01, the consecutive record under the reconstruction): with a
    /// sender here the render thread answers [`Self::reply`] the moment it serves the frame (its bytes
    /// taken), and sends the files' outcome here once they exist — so a consecutive record asks for its
    /// next frame at once, and the readback ring never runs past it. MEASURED before: under the
    /// reconstruction a frame wrote four files (the display picture, the probe, the render picture and
    /// the motion) before its answer, longer than the eight frames the ring holds, so every consecutive
    /// record ended after 8–11 frames. `None` answers once the files exist, as before.
    pub written: Option<Sender<Result<(), String>>>,
    /// ★ AROUND THE NEXT SCENE SWAP (G-CROSSING, the temporal path's T2; 2026-10-01): `(count, before)` —
    /// serve the frame `before` frames ahead of the first frame whose stamp counts more scene swaps than
    /// `count` (a boarding, a departure), from the readback ring, which a pending job keeps whole. The record
    /// goes on from it frame by frame, so the swap frame stands `before` frames into it. `None`: as any job.
    pub after_swap: Option<(u64, u64)>,
}

/// The result of a served capture.
#[derive(Clone)]
pub struct CaptureResult {
    /// The written PNG path (cwd-relative — `runs/<run>/shots/foo.png`): what `vdctl`
    /// reports so an agent can open it directly.
    pub path: String,
    /// The SAME path relative to the run dir (`shots/foo.png`) — what the manifest stores.
    pub rel_path: String,
    /// The freshest delivered universe tick sampled from the render snapshot AT capture time
    /// (NOT a post-roundtrip poll on the dev-control side, which drifts forward by the whole
    /// render round-trip) — so the manifest tick identifies the captured world. Residual: the
    /// served readback is up to `CAPTURE_PRE_ROLL` frames old, so this can lead the pixels by
    /// that bounded margin; far tighter than the unbounded post-roundtrip skew it replaces.
    pub freshest_tick: Option<u64>,
    /// The render cursor at capture time (the same snapshot), for the manifest.
    pub cursor: Option<f64>,
    /// THE FRAME'S OWN STAMP (slice 8 step 6): the terrain stamp of the very frame the pixels
    /// show — remembered per frame as the readbacks run one or two frames behind — and that
    /// frame's index. A state dump beside a record frame carries this stamp, so a pair of
    /// consecutive frames states its two drawn cameras and proves it is consecutive.
    pub frame: u64,
    pub stamp: Option<vd_devproto::DevTerrainStamp>,
}

/// The handles the bin wires into the window (constructed on the main thread before
/// `run_window`). Every field is `Send + Sync`, so the Bevy resource is plain.
pub struct RenderHandles {
    /// ★ THIS BUILD'S DECLARED RECIPE TAG (slice 7): a realm's surface statement must carry the same
    /// one before the terrain draws it.
    pub world_declared: u64,
    /// The lock-free render snapshot, published every step by the core thread.
    pub snapshot: Arc<ArcSwap<RenderSnapshot>>,
    /// The input mailbox — the SAME `SyncSender` the dev-control listener feeds.
    pub input: SyncSender<InputAction>,
    /// The SHARED shed-command counter (`DevState::dev_commands_dropped`): the window
    /// bumps it on a dropped input, so BOTH producers feed one observable back-pressure
    /// metric (the "back-pressure is never silent" rule).
    pub dropped: Arc<AtomicU64>,
    /// THE STARS ON SCREEN (`DevState::stars_drawn`, owner ruling 2026-09-02 R9 step 1): the
    /// window writes how many points of light its star cloud holds, the core thread reads it
    /// into the diagnosis surface. Zero while no cloud is drawn. The one instrument that can
    /// say "the sky is black" while the catalogue is held in full.
    pub stars_drawn: Arc<AtomicU64>,
    /// THE TERRAIN ON SCREEN (`DevState::terrain_chunks_drawn`, slice 7): the window writes how many
    /// terrain chunks it draws, the core thread reads it into the diagnosis surface.
    pub terrain_drawn: Arc<AtomicU64>,
    /// THE TERRAIN STILL BUILDING (`DevState::terrain_chunks_pending`, slice 7): how many chunks the
    /// lane has asked the workers for and not yet harvested.
    pub terrain_pending: Arc<AtomicU64>,
    /// The camera-mode instrument: the view code (`vd_devproto::CAMERA_MODE_*`) this renderer
    /// holds, written at start and on every switch so the dev state can name what the player sees.
    pub camera_mode: Arc<std::sync::atomic::AtomicU8>,
    /// The star probe: the renderer writes its own projection of its brightest drawn stars here
    /// every frame the cloud is placed (see `DevState::star_probe`).
    pub star_probe: Arc<std::sync::Mutex<Vec<vd_devproto::DevStarProbe>>>,
    /// The terrain stamp (slice 8p): the renderer writes what it measured about the ground it drew
    /// every frame a body is under the eye (see `DevState::terrain_stamp`).
    pub terrain_stamp: Arc<std::sync::Mutex<Option<vd_devproto::DevTerrainStamp>>>,
    /// ★ THE EYES FOR THE DISK CACHE (ruling B86 item 7): the terrain writes each body's eyes here every frame its eye is
    /// a reading in the picture's frame (see `vd_client::artifact_book::FineEye`).
    pub fine_eyes: vd_client::artifact_book::FineEyes,
    /// ★ THE LOOKS OF THE TOOLS (HR6; F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18): the listener adds each look
    /// that the mailbox took, and the window turns its camera by them as it does by the mouse. The view and the body are one, so
    /// a look that the camera did not hear of would be asked back.
    ///
    /// **Example.** A tool turns the player by 90° to a station. The window shows the station too.
    pub tool_looks: Arc<std::sync::Mutex<[f64; 2]>>,
    /// ★ THE STAMP'S READERS (ruling B22 step 2, the design's lever E8(d)): the dev-control
    /// listener adds one on every read of the state. The window assembles the stamp's heavy half —
    /// the band's gap walks and the named lists — only while a reader came within
    /// `terrain::STAMP_READER_WINDOW_S`; the panel's summary is assembled whatever it says. The
    /// headless capture assembles all of it on every frame, because its pictures carry their stamp.
    pub stamp_reads: Arc<AtomicU64>,
    /// ★ THE STAMP'S PERIOD IN THE WINDOW (2026-09-24, the window's heat): the core thread reads
    /// the stamp once per step, so the window assembles it once per step (`1 / step_hz` s) and
    /// not on every frame; the headless capture assembles it on every frame whatever this says,
    /// because its picture carries its own frame's stamp.
    pub stamp_period_s: f64,
    /// Liveness flag the core thread flips false when its loop EXITS (gateway Close / a link that ended / panic). The
    /// app ends when it sees false; a window that has the cause to tell stays with it ([`close_or_say_why`]).
    pub core_alive: Arc<AtomicBool>,
    /// The shared monotonic epoch the core anchored its render clock on (so this
    /// thread computes the display cursor in the same timeline).
    pub started_at: Instant,
    /// Windowed (human) or headless Capture (agent).
    pub mode: RenderMode,
    /// Capture requests (Capture mode only — `None` for Windowed). A `crossbeam`
    /// receiver so it can be a Bevy Resource (Send+Sync).
    pub captures: Option<Receiver<CaptureJob>>,
    /// Where capture PNGs land (Capture mode); the bin creates the run dir.
    pub runs_dir: PathBuf,
    /// PILOT VIEW (Capture mode only; window lane Slice D): render the capture from the AVATAR'S
    /// EYE along its DELIVERED FACING instead of the scene-fitting diagnostic framing.
    ///
    /// `false` (the default) keeps every existing box gate byte-identical: the offscreen camera
    /// frames the union of the whole drawn scene so every box lands in the readback. `true` is
    /// what the warp acceptance needs — the union framing barely moves on a flight between two
    /// fixed ring positions, so a system you fly toward cannot grow on screen, and the warp is a
    /// statement about what the PILOT sees. The camera itself is Tier-A
    /// (`vd_client_harness::camera::pilot_capture_camera`), so the pixel gate reconstructs exactly
    /// the camera the renderer used from the delivered pose it already reads.
    pub pilot_view: bool,
}

/// The capture framing choice, held as a Bevy resource so both camera systems read one value.
#[derive(Resource)]
struct CaptureView {
    pilot: bool,
}

/// The bin's handles, held as a Bevy resource (read by every system).
#[derive(Resource)]
struct Net {
    snapshot: Arc<ArcSwap<RenderSnapshot>>,
    input: SyncSender<InputAction>,
    dropped: Arc<AtomicU64>,
    stars_drawn: Arc<AtomicU64>,
    terrain_drawn: Arc<AtomicU64>,
    terrain_pending: Arc<AtomicU64>,
    camera_mode: Arc<std::sync::atomic::AtomicU8>,
    star_probe: Arc<std::sync::Mutex<Vec<vd_devproto::DevStarProbe>>>,
    terrain_stamp: Arc<std::sync::Mutex<Option<vd_devproto::DevTerrainStamp>>>,
    /// The eyes for the disk cache (see [`RenderHandles::fine_eyes`]).
    fine_eyes: vd_client::artifact_book::FineEyes,
    /// The looks of the tools since the last frame (see [`RenderHandles::tool_looks`]).
    tool_looks: Arc<std::sync::Mutex<[f64; 2]>>,
    /// The dev-control listener's reads of the state (see [`RenderHandles::stamp_reads`]).
    stamp_reads: Arc<AtomicU64>,
    core_alive: Arc<AtomicBool>,
    started_at: Instant,
}

impl Net {
    /// Whether the core's loop runs. The core publishes its last snapshot before it lowers the flag, so whoever reads
    /// `false` here reads that snapshot after it.
    fn core_runs(&self) -> bool {
        self.core_alive.load(Ordering::Acquire)
    }

    /// Why the session ended, for the player ([`RenderSnapshot::closing_words`]); `None` while the core runs.
    fn closing_words(&self) -> Option<String> {
        if self.core_runs() {
            return None;
        }
        self.snapshot.load().closing_words()
    }

    /// Give the core a look. A full mailbox refuses it, and the refusal is counted.
    fn says_the_look(&self, look: [f32; 2]) {
        let refused = self.input.try_send(InputAction::Look(look)).is_err();
        self.dropped.fetch_add(u64::from(refused), Ordering::Relaxed);
    }

    /// The looks that the tools gave since the last frame.
    fn takes_the_tools_looks(&self) -> [f64; 2] {
        let looks = self.tool_looks.lock();
        std::mem::take(&mut *looks.unwrap_or_else(std::sync::PoisonError::into_inner))
    }
}

/// The LOCAL first-person camera state (turns immediately on mouse-look; the entity
/// orient stays server-delivered) + the last movement keys we sent (latest-wins on the
/// wire, so we only resend on change).
#[derive(Resource)]
struct CameraState {
    cam: FollowCamera,
    last_movement: MovementKeys,
    /// THROWAWAY (test instrument): the selected throttle tier, `0..=THROTTLE_TIERS`. `]` raises it,
    /// `[` lowers it. It starts at the top because full throttle is the DESIGNED travel speed — the
    /// realm's own width in three minutes — and the tiers below it exist for close manoeuvring.
    throttle_tier: u8,
    /// THROWAWAY: the eased commanded magnitude the wire actually carries (see `THROTTLE_EASE_TAU_S`).
    throttle_now: f32,
    /// THROWAWAY: which end of the rating the ten tiers cover (owner, 2026-09-02). `\` swaps it (a pilot's test tool,
    /// PH30 item 3; `X` before the step 1 plan's §3.27). See [`input_map::ThrottleMode`].
    throttle_mode: input_map::ThrottleMode,
    /// ★ THE SUIT'S SWITCH BIT AS THE WINDOW LAST SENT IT (PH27, PH28; the track's decision under PH30, the step 1 plan's
    /// §3.27 items 3–4): the parity of the `X` presses. The shard turns the suit's switch over when the bit changes.
    suit_switch: bool,
    /// ★ THE REALM THE PICTURE LAST STOOD IN (owner, 2026-09-02: the facing crosses with the body and
    /// the view follows it). When it changes — a scene swap — the camera's yaw and pitch, which are numbers in that
    /// realm's frame, are read again in the new one. ★ Since F8-16a the camera itself does that, with the player's body
    /// ([`FollowCamera::follow`]); this one says when the picture changed.
    /// Without this a hull that has turned makes the view jump by the hull's rotation at boarding.
    /// `None` until the first avatar is delivered, which is also a swap: the server's facing is the truth.
    last_origin: Option<RealmId>,
    /// ★ WHICH VIEW THE PLAYER IS IN (D-MOVE-2; owner 2026-09-01). See [`CameraMode`].
    mode: CameraMode,
    /// ★ THE CAMERA LOCKED TO THE REALM'S OWN AXES (owner, 2026-09-02, at the controls of a hull):
    /// `L` toggles it. Locked, the eye looks along the realm's own forward (its −Z) and the mouse
    /// turns the REALM alone — a pilot's look is already the stick's turn on the wire, so applying
    /// it to the camera as well turned the eye twice for one motion and the camera flew around the
    /// hull. Unlocked, the mouse turns the camera as it always did (a walker looks around). THE
    /// PLAYER CHOOSES, with a key: nothing here asks what kind of realm holds them, and when a
    /// SEAT exists the seat will say who is at the controls.
    locked: bool,
}

impl CameraState {
    /// The camera of a player who logs in, of the window and of a headless capture alike.
    fn at_the_start() -> CameraState {
        CameraState {
            cam: FollowCamera::new(DVec3::Y),
            last_movement: MovementKeys::default(),
            throttle_tier: input_map::THROTTLE_TIERS,
            throttle_now: 0.0,
            // ★ THE FULL STICK AT THE START (the physics track's S1.6, decision 4, RULED BY PH30): the walker's legs and
            // suit read the stick as a fraction of their rating (B145), so the window starts at the warp ladder's top
            // tier, a stick of one. A pilot lowers the tier (`[`) or swaps the ladder (`\`) before pushing a hull.
            throttle_mode: input_map::ThrottleMode::Warp,
            suit_switch: false,
            last_origin: None,
            // A player starts in the chair; the mode key steps them out. See `CameraMode`.
            mode: CameraMode::FirstPerson,
            locked: false,
        }
    }
}

/// ★ THE TWO VIEWS, AND WHY THIS IS A MODE RATHER THAN A DISTANCE (owner ruling 2026-09-01).
///
/// A distance alone cannot express what changes between them, because more than the eye moves:
///
/// | | first person | third person |
/// |---|---|---|
/// | the eye | in the chair | behind and above the hull |
/// | the pilot | you ARE them | not drawn — you see the hull instead |
/// | the instruments | a cockpit panel | drawn AROUND the ship, as a strategy game draws them |
///
/// The owner's words: *"if we are flying the ship now and we switch to the third-person view, we
/// don't see the pilot in the chair, but we see the ship from outside, and if we distance far enough
/// we would see the HUD around the ship."* None of that is a number.
///
/// **AND THE WHEEL IS NOT FREE.** In the game the wheel belongs to some other mechanic, and camera
/// distance is one MODIFIED use of it. So the mode must not depend on the wheel existing — the wheel
/// adjusts a distance the mode already has.
#[derive(Clone, Copy, Debug, PartialEq)]
enum CameraMode {
    /// The eye sits at the avatar. The view every existing pixel gate was written against.
    FirstPerson,
    /// The eye sits behind and above what it follows, so the hull and its facing are visible.
    ///
    /// It carries its own distance because the distance means nothing in the other mode — a mode that
    /// stores a field it never reads is the shape somebody later reads by mistake.
    ThirdPerson {
        /// How far back the eye sits, in metres. It must clear the hull, or the camera sits inside the
        /// box and sees its inner faces.
        distance_m: f64,
    },
}

impl CameraMode {
    /// The instrument's code for this view (`vd_devproto::CAMERA_MODE_*`).
    fn code(&self) -> u8 {
        match self {
            CameraMode::FirstPerson => vd_devproto::CAMERA_MODE_FIRST_PERSON,
            CameraMode::ThirdPerson { .. } => vd_devproto::CAMERA_MODE_THIRD_PERSON,
        }
    }

    /// How far back and how far up this mode puts the eye. First person is `(0, 0)`, which returns
    /// EXACTLY the first-person eye — so the walking view and every gate on it stay untouched.
    fn chase(self) -> (f64, f64) {
        match self {
            CameraMode::FirstPerson => (0.0, 0.0),
            // The lift is a share of the distance, so the tilt stays consistent however far out the
            // eye goes. Pulling back without lifting would put the hull's own tail between the eye and
            // everything ahead of it.
            CameraMode::ThirdPerson { distance_m } => (distance_m, distance_m * CHASE_LIFT_SHARE),
        }
    }
}

/// How much the eye lifts, as a share of how far back it sits — the "back-top" view the owner asked
/// for. A quarter is a gentle downward tilt that keeps the hull and what is ahead of it both in frame.
const CHASE_LIFT_SHARE: f64 = 0.25;

#[cfg(test)]
mod camera_mode_tests {
    use super::{CHASE_LIFT_SHARE, CHASE_START_M, CameraMode};

    #[test]
    fn first_person_puts_the_eye_exactly_where_it_always_was() {
        // The walking view and every pixel gate written against it must be untouched by the addition
        // of a second mode.
        assert_eq!(CameraMode::FirstPerson.chase(), (0.0, 0.0));
        assert_eq!(
            CameraMode::FirstPerson.code(),
            vd_devproto::CAMERA_MODE_FIRST_PERSON
        );
        assert_eq!(
            CameraMode::ThirdPerson { distance_m: 1.0 }.code(),
            vd_devproto::CAMERA_MODE_THIRD_PERSON
        );
    }

    #[test]
    fn third_person_steps_back_and_lifts_a_share_of_the_step() {
        let (back, lift) = CameraMode::ThirdPerson { distance_m: 60.0 }.chase();
        assert!((back - 60.0).abs() < 1e-12);
        assert!((lift - 60.0 * CHASE_LIFT_SHARE).abs() < 1e-12);
    }

    #[test]
    fn the_tilt_stays_the_same_however_far_out_the_eye_goes() {
        // The lift is a SHARE, not a fixed height. A fixed height would flatten the view to nothing at
        // long range, and the hull's own tail would sit between the eye and everything ahead of it.
        let near = CameraMode::ThirdPerson { distance_m: 20.0 }.chase();
        let far = CameraMode::ThirdPerson { distance_m: 400.0 }.chase();
        assert!(((near.1 / near.0) - (far.1 / far.0)).abs() < 1e-12);
    }

    #[test]
    fn stepping_out_starts_clear_of_a_small_hull() {
        // The starting distance must put the eye OUTSIDE a hull, or switching the view shows the
        // inside faces of a box and reads as a rendering fault.
        let (back, _) = CameraMode::ThirdPerson {
            distance_m: CHASE_START_M,
        }
        .chase();
        assert!(back > 20.0, "clear of a twenty-metre ship: {back}");
    }
}

/// Where the eye starts when a player first steps out to third person: clear of a small hull, near
/// enough to read its facing at a glance.
const CHASE_START_M: f64 = 60.0;

/// The map from a delivered entity to its spawned Bevy dot entity.
#[derive(Resource, Default)]
struct DotEntities(BTreeMap<EntityId, Entity>);

/// The map from a realm to its spawned body entity AND the lawful author that drew it — the
/// SIBLING of [`DotEntities`] (the binary-render rule: the realm-box render is a DISTINCT path,
/// never bolted onto the dot path). Keyed by [`RealmId`] for a deterministic spawn/despawn order.
///
/// The stored [`BodyKind`] is what makes THE HANDOVER (window lane §2.8) mechanical: a realm whose
/// bag flips marker⇒self-look (it woke and states its own outline) or self-look⇒marker (it tore
/// down and its parent's ever-present point of light resumes) takes the other body IN THE SAME
/// FRAME, so exactly one of {marker, body} is ever on screen — never zero, never both. ★ ONE ENTITY
/// (the temporal path's T1 item 4): the handover puts the new body's mesh, material and placement
/// on the SAME entity, so the engine keeps the entity's previous placement and the realm's own motion
/// reaches the motion target in the handover's frame (a new entity has none, and its first frame
/// would read the eye's motion alone).
#[derive(Resource, Default)]
struct RealmBoxEntities(BTreeMap<RealmId, (Entity, BodyKind)>);

/// Marker: a rendered realm box (a translucent colored volume).
#[derive(Component)]
struct RealmBoxMarker;

/// How far inside the far plane the sky sits. A star ON the plane would flicker as the local scene's
/// own extent moves the plane frame by frame.
const SKY_DEPTH_MARGIN: f64 = 0.9;
/// The sky depth used when the camera is not perspective — a defensive value, never the live path.
const DEFAULT_SKY_FAR_M: f32 = 1.0e9;

/// Marker: THE star cloud (S11) — one entity for the whole galaxy.
#[derive(Component)]
struct StarPointMarker;

/// How many of the cloud's brightest stars the star probe reports (a diagnosis surface).
const STAR_PROBE_COUNT: usize = 48;

/// The custom vertex attributes the star sprite needs, beside `Mesh::ATTRIBUTE_POSITION`.
///
/// The position holds the star's CENTRE, repeated for all four corners, so Bevy still computes a
/// correct bounding box for the cloud. The corner sign is what the vertex shader expands.
pub(crate) const ATTRIBUTE_STAR_CORNER: MeshVertexAttribute =
    MeshVertexAttribute::new("StarCorner", 0x5741_0001, VertexFormat::Float32x2);
/// THE MORPH METRE of a ground vertex (slice 8 step 3, packed in step 5): how far along its own
/// radial the vertex stands from the next coarser rung's surface, one `f32` — shader location 8,
/// past the engine's own attributes. The sink is the rung's uniform, not an attribute.
pub(crate) const ATTRIBUTE_MORPH: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderMorphM", 0x5741_0012, VertexFormat::Float32);
const MORPH_SHADER_LOCATION: u32 = 8;
// ★ NO RADIAL ATTRIBUTE (ruling B89, the speed step): a ground vertex's unit direction from the body's centre was twelve
// bytes of each vertex's 44; the shaders now read it from the vertex's own place and the realm's centre in this frame's
// render space, which the realm's band table carries beside its step (`terrain::BandTableWords::set_frame`) — rewritten
// every frame like the rest of the table, so no material is rewritten as the eye moves. Shader location 9 stays free.
/// THE PACKED NORMAL of a ground vertex (ruling V18): two signed 16-bit numbers on the octahedron
/// (`vd_client::chunks::oct_encode`) — shader location 1, in the engine's normal's place; the
/// shader unfolds it. Four bytes against the engine's twelve.
pub(crate) const ATTRIBUTE_OCT_NORMAL: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderOctNormal", 0x5741_0015, VertexFormat::Snorm16x2);
const OCT_NORMAL_SHADER_LOCATION: u32 = 1;
/// The shader define under which a ground shader reads the packed normal instead of the
/// engine's; set by the mesh's own layout, so one shader serves both forms.
const OCT_NORMAL_SHADER_DEF: &str = "OCT_NORMAL";
/// THE SPLAT CORNER (D8-8's measurement): a far-rung chunk drawn as one camera-facing square per
/// surface vertex, one cell wide; the corner names which of the square's four corners this
/// vertex copy is, in view space — shader location 10, and the `SPLAT` define with it.
pub(crate) const ATTRIBUTE_SPLAT_CORNER: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderSplatCorner", 0x5741_0016, VertexFormat::Float32x2);
const SPLAT_SHADER_LOCATION: u32 = 10;
const SPLAT_SHADER_DEF: &str = "SPLAT";
/// THE MORPH NORMAL (D-TERRAIN-5 item 20): the shade the next coarser rung draws at the vertex's
/// morph target, packed like the vertex's own normal; the shader blends the two across the
/// fade-out band as it blends the positions — shader location 11, on every ground mesh.
pub(crate) const ATTRIBUTE_MORPH_NORMAL: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderMorphNormal", 0x5741_0018, VertexFormat::Snorm16x2);
const MORPH_NORMAL_SHADER_LOCATION: u32 = 11;
/// ★ THE SURFACE OF A GROUND VERTEX (ruling B75 item 4; `vd_client::chunks::ChunkGeometry::surface`): the bare rock's
/// share at the vertex and at its morph target, then two spare bytes — shader location 12, and the `GROUND_SURFACE`
/// define with it.
pub(crate) const ATTRIBUTE_SURFACE: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderSurface", 0x5741_0019, VertexFormat::Unorm8x4);
const SURFACE_SHADER_LOCATION: u32 = 12;
/// ★ THE HEIGHT OF A GROUND VERTEX over the ladder radius, metres (ruling B75 item 4): what the fade shader holds
/// against the realm's snow line — shader location 13, beside the surface.
pub(crate) const ATTRIBUTE_HEIGHT: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderHeight", 0x5741_001A, VertexFormat::Float32);
const HEIGHT_SHADER_LOCATION: u32 = 13;
const SURFACE_SHADER_DEF: &str = "GROUND_SURFACE";
/// ★ THE SEA'S WORDS (ruling B109): each water point's depth at its place and at its morph target, metres, and the
/// surface's slope variance (Cox & Munk) — shader location 14, and the `WATER_SURFACE` define that colours the sheet by
/// the medium's own law over its floor's paint.
pub(crate) const ATTRIBUTE_WATER: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderWater", 0x5741_001B, VertexFormat::Float32x4);
const WATER_SHADER_LOCATION: u32 = 14;
const WATER_SHADER_DEF: &str = "WATER_SURFACE";
/// ★ THE WHITECAPS' DEFINE (slice S4): a sea sheet's material whose wind passes the whitecaps' onset.
const SEA_FOAM_SHADER_DEF: &str = "SEA_FOAM";
/// ★ THE WAVES' MOTION'S DEFINE (slice S5): a sea material on the water's own surface (`vd_client::top`), whose vertices
/// move with the waves (`sea_motion` in both shader files' vertex stages).
/// ★ THE RELIEF'S NODES (the near-eye relief, R2): the vertex stage places a node's grid point on the drawn ground's base
/// map and lifts it by the materials' confirmed heights.
const RELIEF_SHADER_DEF: &str = "RELIEF";
const SEA_HEIGHT_SHADER_DEF: &str = "SEA_HEIGHT";
/// ★ THE WIND OVER EACH SEA POINT (slice S3): a vector in the planet's frame, m/s — shader location 15. The vertex stage
/// turns it into render space and hands it to the fragment stage in the tangent's slot (`VERTEX_TANGENTS`), which the
/// engine reads only for a normal or depth map, which the sea has none of.
pub(crate) const ATTRIBUTE_WIND: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderWind", 0x5741_001C, VertexFormat::Float32x3);
const WIND_SHADER_LOCATION: u32 = 15;
/// ★ THE RIVER UNDER EACH SEA POINT (R3, ruling B346; `vd_client::chunks::SeaSheet::river`): its flow along the point's east and
/// north, its stationary waves' wavenumber and one on a river's own water — shader location 18, and the `RIVER_CURRENT` define
/// that draws the rivers' stationary waves (`ladder_fade.wesl`'s `river_waves`).
pub(crate) const ATTRIBUTE_RIVER: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderRiver", 0x5741_0024, VertexFormat::Float32x4);
const RIVER_SHADER_LOCATION: u32 = 18;
const RIVER_SHADER_DEF: &str = "RIVER_CURRENT";
/// ★ THE CALM WATER'S REFLECTION OF ITS SURROUNDINGS (rulings B347–B350; ON BY DEFAULT since B350): the water's materials go through the
/// engine's transmissive phase (the opaque scene copied before them) and each water pixel's reflected ray is marched against the depth
/// prepass (`ladder_fade.wesl`'s `water_reflection`); `VD_WATER_SSR=0` (a run's control) reflects the sky alone.
const WATER_SSR_SHADER_DEF: &str = "WATER_SSR";

/// ★ THE REFLECTION'S CONTROL AND PROBES (2026-12-04, the red trunks; ruling B357): `VD_WATER_SSR_SUBTRACT=1` draws the former form (the
/// hit less an estimate of the sky, over the fully lit water); `VD_WATER_SSR_PROBE=seen` draws each water pixel the colour its ray reads,
/// `=neg` flags where the former form leaves a channel under nought — the shader defines each names (read once).
fn water_ssr_defs() -> &'static [&'static str] {
    static DEFS: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    DEFS.get_or_init(|| {
        let mut defs = Vec::new();
        if std::env::var("VD_WATER_SSR_SUBTRACT").is_ok_and(|v| v.trim() == "1") {
            defs.push("WATER_SSR_SUBTRACT");
        }
        match std::env::var("VD_WATER_SSR_PROBE")
            .as_deref()
            .map(str::trim)
        {
            Ok("seen") => defs.push("WATER_SSR_PROBE_SEEN"),
            Ok("neg") => defs.push("WATER_SSR_PROBE_NEG"),
            _ => {}
        }
        defs
    })
}

/// ★ THE REFLECTION'S LAST RUNG (B359): the water pieces whose cells are 32 m or finer (a few tens of km from the eye) go through
/// the engine's transmissive phase for the reflection's copy of the scene; coarser pieces draw in the opaque pass (MEASURED: the far
/// sea past the mountains drew black in the transmissive phase, open sea with the reflection off; the reflection's 400 m reach
/// spans a few pixels at most there, so it reflects nothing it could hold).
pub(crate) const WATER_SSR_TOP_RUNG: u8 = 5;

/// Whether the water's screen-space reflection is drawn (read once; `VD_WATER_SSR=0` turns it off).
pub(crate) fn water_ssr_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_WATER_SSR").map_or(true, |v| v.trim() != "0"))
}
/// ★ THE QUARTER OF A GROUND VERTEX in its chunk's footprint (the speed work, 2026-10-22; `vd_client::chunks::vertex_quarter`):
/// `x` the half along the face's first axis, `y` along its second (nought or one, as bytes) — shader location 16, and the
/// `QUARTERS` define with it. The vertex stage holds the vertex at its own height while its chunk's tag says the finer
/// ground over that quarter is not built (`vd_client::arrival::QUARTERS_SHIFT`).
pub(crate) const ATTRIBUTE_QUARTER: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderQuarter", 0x5741_001D, VertexFormat::Unorm8x4);
const QUARTER_SHADER_LOCATION: u32 = 16;
const QUARTERS_SHADER_DEF: &str = "QUARTERS";
/// ★ THE DETAIL MAP'S PLACE OF A GROUND VERTEX (ruling B124; `vd_client::chunks::detail_uv_of`): its two face-axis
/// coordinates in the extractor's quanta past the halo's first column, then its piece's slot in the detail atlas
/// (`detail::DetailLease`), then one — shader location 17, and the `DETAIL_MAP` define with it. The vertex stage hands
/// the place and the slot to the fragment stage in the tangent's slot, as the sea hands its wind (`VERTEX_TANGENTS`).
pub(crate) const ATTRIBUTE_DETAIL: MeshVertexAttribute =
    MeshVertexAttribute::new("LadderDetail", 0x5741_001E, VertexFormat::Uint16x4);
const DETAIL_SHADER_LOCATION: u32 = 17;
const DETAIL_SHADER_DEF: &str = "DETAIL_MAP";
/// ★ THE DETAIL OVER THE PIECE'S WHOLE TERRITORY (2026-12-17, the descent film's wave; `ladder_fade.wesl`'s `detail_whole`): the
/// detail map's finer half and the plants' words hand over across each piece's whole territory, log-linear in the distance —
/// A BENCH'S SWITCH (`VD_DETAIL_TERRITORY=1`): MEASURED on the descent (one session, the clouds held) the pictures 0.7 levels
/// apart and the ring the same, the front being the rungs' content (the 8/9 words' seam), not the band's width; the default
/// hands over across the fade-out band alone (`DETAIL_BAND`).
const DETAIL_BAND_SHADER_DEF: &str = "DETAIL_BAND";

/// Whether the detail hands over across the fade-out band alone (the default; `VD_DETAIL_TERRITORY=1` the whole territory).
fn detail_band_only() -> bool {
    static BAND: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !std::env::var("VD_DETAIL_TERRITORY").is_ok_and(|v| v.trim() == "1"));
    *BAND
}
/// The shading's diagnostic switch and its define (`VD_TERRAIN_DEBUG=1`).
const TERRAIN_DEBUG_ENV: &str = "VD_TERRAIN_DEBUG";
const TERRAIN_DEBUG_SHADER_DEF: &str = "TERRAIN_DEBUG";
const LIGHT_CASTER_SHADER_DEF: &str = "LIGHT_CASTER";
const LIGHT_CASTER_ENV: &str = "VD_TERRAIN_LIGHT_CASTER";
/// ★ THE MOTION'S CONTROL (the temporal path's T1, the design's control 1): `VD_MOTION_CONTROL=engine`
/// makes the ground's prepass write TODAY'S motion formula (the engine's previous transform moved by
/// this frame's displacement), which the motion truth gate must fail on the rows of new chunks. A
/// measurement's switch, read once per pipeline, as the caster's is.
const MOTION_CONTROL_SHADER_DEF: &str = "MOTION_CONTROL_ENGINE";
const MOTION_CONTROL_ENV: &str = "VD_MOTION_CONTROL";

/// ★ THE UNPACED CLIENT (2026-09-23, the performance measurements): `VD_CLIENT_UNPACED=1` runs
/// the headless loop as fast as the work allows and the window without vsync, so the stamp's
/// frame time is the frame's own work. A measurement's switch, never a product setting.
const UNPACED_ENV: &str = "VD_CLIENT_UNPACED";

fn unpaced() -> bool {
    std::env::var(UNPACED_ENV).is_ok_and(|v| v == "1")
}

/// ★ THE FRAME CAP (2026-09-24, the window's heat; the owner agreed to it as the PLAYER'S setting,
/// 60 frames a second by default): the window draws no more often than the cap, so a frame whose
/// work fits the period leaves the GPU idle for the rest of it. `VD_FRAME_CAP=<frames a second>`
/// sets it (until the settings screen exists) and `0` lifts it; `VD_CLIENT_UNPACED=1` lifts it for a
/// measurement of the work. MEASURED before it: on the adaptive display the window drew as fast as
/// the display refreshed — 98 frames a second at 16 954 km with the GPU at 96 % — so every saving
/// was spent on more frames and none on less heat. Each frame is the same picture; only how many
/// are drawn in a second changes.
///
/// Example: a pilot holds a hull still at 16 954 km; the window draws 60 frames a second and the
/// GPU rests between them, where it drew 98 and never rested.
const FRAME_CAP_ENV: &str = "VD_FRAME_CAP";
/// The player's default (the owner's word): frames a second.
const FRAME_CAP_DEFAULT_HZ: f64 = 60.0;

/// The cap's period and the next frame's earliest start.
#[derive(Resource, Debug, Default)]
struct FrameCap {
    period: Option<std::time::Duration>,
    next: Option<std::time::Instant>,
}

impl FrameCap {
    fn from_env() -> FrameCap {
        if unpaced() {
            return FrameCap::default();
        }
        let hz = std::env::var(FRAME_CAP_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(FRAME_CAP_DEFAULT_HZ);
        FrameCap {
            period: (hz.is_finite() && hz > 0.0)
                .then(|| std::time::Duration::from_secs_f64(1.0 / hz)),
            next: None,
        }
    }
}

/// Holds the frame at its end until the cap's period has run: on time, the cadence steps by one
/// period; late (a frame longer than the period), it restarts from now and carries no debt, so a
/// slow frame is never followed by a burst.
fn cap_frame_rate(mut cap: ResMut<FrameCap>) {
    let Some(period) = cap.period else {
        return;
    };
    let now = std::time::Instant::now();
    match cap.next {
        Some(next) if next > now => {
            std::thread::sleep(next - now);
            cap.next = Some(next + period);
        }
        _ => cap.next = Some(now + period),
    }
}

/// ★ THE WINDOW'S MEASUREMENT SWITCHES (2026-09-24, the window's heat): a window measured while
/// the owner's machine stays in use. Each is a measurement's switch, never a product setting.
/// `VD_WINDOW_FREE_CURSOR=1` leaves the pointer free (no lock, no hiding, no grab on a click);
/// `VD_WINDOW_CONTINUOUS=1` draws every frame while the window has no focus, as it does with the
/// focus (the engine's own default drops an unfocused window to 60 frames a second);
/// `VD_WINDOW_SCALE=<f>` draws the window at that scale factor instead of the display's (1 on a
/// Retina display draws a quarter of the pixels), which splits the pixels' cost from the rest;
/// `VD_WINDOW_ON_TOP=1` keeps the window above every other, because a covered window is
/// throttled by the system (MEASURED: a covered stand read 40 frames a second against 58).
///
/// Example: the flight script opens the owner's window over the home planet with the cursor free
/// and the drawing continuous, so the owner can keep typing in another window while the frame it
/// measures is the frame the pilot sees.
const FREE_CURSOR_ENV: &str = "VD_WINDOW_FREE_CURSOR";
const CONTINUOUS_ENV: &str = "VD_WINDOW_CONTINUOUS";
const WINDOW_SCALE_ENV: &str = "VD_WINDOW_SCALE";
const ON_TOP_ENV: &str = "VD_WINDOW_ON_TOP";
/// ★ THE FULL-SCREEN BENCH'S SWITCHES (ruling B22 step 2: 60 frames a second at FULL SCREEN,
/// 3 456 × 2 234 on the owner's display): `VD_WINDOW_FULLSCREEN=1` opens the window borderless over
/// the whole primary display; `VD_WINDOW_MSAA=<1|2|4|8>` states the camera's samples a pixel (the
/// engine's default is 4); `VD_WINDOW_BLOOM=0` leaves the bloom off while the sky keeps its HDR;
/// `VD_WINDOW_DIRECT_DRAWS=1` has the engine record one plain draw per chunk in place of its
/// indirect draws (which the Metal backend unrolls into one indirect draw per chunk anyway).
/// Each prices one piece of the full-screen frame by its absence; none is a product setting.
const FULLSCREEN_ENV: &str = "VD_WINDOW_FULLSCREEN";
const MSAA_ENV: &str = "VD_WINDOW_MSAA";
const BLOOM_ENV: &str = "VD_WINDOW_BLOOM";
const DIRECT_DRAWS_ENV: &str = "VD_WINDOW_DIRECT_DRAWS";

/// ★ THE SINK'S SCALE, a measurement's switch (`VD_TERRAIN_SINK_SCALE=k`, one by default): every rung's crossfade sink times
/// `k` — whether the lake's walls (DEFERRED's player-view defects (c)) are a coarser rung standing through a finer one by more
/// than its sink.
fn sink_scale() -> f64 {
    static K: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("VD_TERRAIN_SINK_SCALE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|k| k.is_finite() && *k > 0.0)
            .unwrap_or(1.0)
    })
}

/// What the window's measurement switches said at startup (ONE struct, read once).
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
struct WindowMeasure {
    free_cursor: bool,
    continuous: bool,
    scale: Option<f32>,
    on_top: bool,
    fullscreen: bool,
    msaa: Option<Msaa>,
    bloom: bool,
    direct_draws: bool,
}

impl Default for WindowMeasure {
    fn default() -> WindowMeasure {
        WindowMeasure {
            free_cursor: false,
            continuous: false,
            scale: None,
            on_top: false,
            fullscreen: false,
            msaa: None,
            bloom: true,
            direct_draws: false,
        }
    }
}

impl WindowMeasure {
    fn from_env() -> WindowMeasure {
        let on = |k: &str| std::env::var(k).is_ok_and(|v| v == "1");
        WindowMeasure {
            free_cursor: on(FREE_CURSOR_ENV),
            continuous: on(CONTINUOUS_ENV),
            on_top: on(ON_TOP_ENV),
            scale: std::env::var(WINDOW_SCALE_ENV)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|s| s.is_finite() && *s > 0.0),
            fullscreen: on(FULLSCREEN_ENV),
            msaa: std::env::var(MSAA_ENV).ok().and_then(|v| msaa_of(v.trim())),
            bloom: std::env::var(BLOOM_ENV).map_or(true, |v| v != "0"),
            direct_draws: on(DIRECT_DRAWS_ENV),
        }
    }

    /// The window's mode: borderless over the whole primary display under the full-screen switch,
    /// else a window.
    fn mode(self) -> bevy::window::WindowMode {
        if self.fullscreen {
            bevy::window::WindowMode::BorderlessFullscreen(bevy::window::MonitorSelection::Primary)
        } else {
            bevy::window::WindowMode::Windowed
        }
    }

    /// The window's resolution: the stated logical size, at the display's scale unless a
    /// measurement names another.
    fn resolution(self) -> bevy::window::WindowResolution {
        let resolution = bevy::window::WindowResolution::new(WINDOW_W, WINDOW_H);
        match self.scale {
            Some(scale) => resolution.with_scale_factor_override(scale),
            None => resolution,
        }
    }

    /// How often the window draws: the engine's game default, or every frame with or without the
    /// focus under the measurement switch.
    fn winit_settings(self) -> bevy::winit::WinitSettings {
        if self.continuous {
            bevy::winit::WinitSettings {
                focused_mode: bevy::winit::UpdateMode::Continuous,
                unfocused_mode: bevy::winit::UpdateMode::Continuous,
            }
        } else {
            bevy::winit::WinitSettings::game()
        }
    }

    /// The pointer at startup: locked and hidden for the pilot, free under the measurement switch.
    fn cursor(self) -> CursorOptions {
        if self.free_cursor {
            CursorOptions::default()
        } else {
            CursorOptions {
                grab_mode: CursorGrabMode::Locked,
                visible: false,
                ..default()
            }
        }
    }
}

/// The samples a pixel a measurement names: 1 (off), 2, 4 or 8; anything else names none.
fn msaa_of(word: &str) -> Option<Msaa> {
    match word {
        "1" => Some(Msaa::Off),
        "2" => Some(Msaa::Sample2),
        "4" => Some(Msaa::Sample4),
        "8" => Some(Msaa::Sample8),
        _ => None,
    }
}

/// THE GROUND'S VERTEX LAYOUT, for the fade material and the probe alike: the position, the
/// normal in whichever form the mesh carries (the packed one when the mesh has it, else the
/// engine's — the renderer packs by rung, `terrain::EXACT_NORMAL_RUNG`) and the morph metre (the
/// radial is the shader's own since ruling B89). The shader learns the form by a define. ★ `paint` (the fade material's): a mesh that
/// carries its surface (ruling B75 item 4) hands the vertex stage its rock and height and the
/// fragment stage the painted colour (the engine's vertex colour).
fn ground_vertex_layout(
    descriptor: &mut RenderPipelineDescriptor,
    layout: &MeshVertexBufferLayoutRef,
    light_caster: bool,
    paint: bool,
) -> Result<(), SpecializedMeshPipelineError> {
    let packed = layout.0.contains(ATTRIBUTE_OCT_NORMAL);
    let normal = if packed {
        descriptor
            .vertex
            .shader_defs
            .push(OCT_NORMAL_SHADER_DEF.into());
        ATTRIBUTE_OCT_NORMAL.at_shader_location(OCT_NORMAL_SHADER_LOCATION)
    } else {
        Mesh::ATTRIBUTE_NORMAL.at_shader_location(OCT_NORMAL_SHADER_LOCATION)
    };
    let mut attributes = vec![
        Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
        normal,
        ATTRIBUTE_MORPH.at_shader_location(MORPH_SHADER_LOCATION),
        ATTRIBUTE_MORPH_NORMAL.at_shader_location(MORPH_NORMAL_SHADER_LOCATION),
    ];
    if layout.0.contains(ATTRIBUTE_SPLAT_CORNER) {
        descriptor.vertex.shader_defs.push(SPLAT_SHADER_DEF.into());
        attributes.push(ATTRIBUTE_SPLAT_CORNER.at_shader_location(SPLAT_SHADER_LOCATION));
    }
    if layout.0.contains(ATTRIBUTE_QUARTER) {
        descriptor
            .vertex
            .shader_defs
            .push(QUARTERS_SHADER_DEF.into());
        attributes.push(ATTRIBUTE_QUARTER.at_shader_location(QUARTER_SHADER_LOCATION));
    }
    if paint && layout.0.contains(ATTRIBUTE_SURFACE) {
        attributes.push(ATTRIBUTE_SURFACE.at_shader_location(SURFACE_SHADER_LOCATION));
        attributes.push(ATTRIBUTE_HEIGHT.at_shader_location(HEIGHT_SHADER_LOCATION));
        descriptor
            .vertex
            .shader_defs
            .push(SURFACE_SHADER_DEF.into());
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader_defs.push(SURFACE_SHADER_DEF.into());
        }
        // ★ THE COLOUR GOES OUT ONLY WHERE IT IS READ (the speed step, part ten): a piece that paints from its detail map
        // sends no colour (its snow word rides the tangent's fourth slot, `ladder_fade.wesl`); the others paint from it.
        if !layout.0.contains(ATTRIBUTE_DETAIL) {
            descriptor.vertex.shader_defs.push("VERTEX_COLORS".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("VERTEX_COLORS".into());
            }
        }
        // ★ THE DETAIL MAP (ruling B124): a piece that leased a slot shades with its map.
        if layout.0.contains(ATTRIBUTE_DETAIL) {
            attributes.push(ATTRIBUTE_DETAIL.at_shader_location(DETAIL_SHADER_LOCATION));
            descriptor.vertex.shader_defs.push(DETAIL_SHADER_DEF.into());
            descriptor.vertex.shader_defs.push("VERTEX_TANGENTS".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push(DETAIL_SHADER_DEF.into());
                fragment.shader_defs.push("VERTEX_TANGENTS".into());
                if detail_band_only() {
                    fragment.shader_defs.push(DETAIL_BAND_SHADER_DEF.into());
                }
            }
        }
        // ★ THE SEA (ruling B109): a sheet carries its water's words beside its floor's paint.
        if layout.0.contains(ATTRIBUTE_WATER) {
            attributes.push(ATTRIBUTE_WATER.at_shader_location(WATER_SHADER_LOCATION));
            attributes.push(ATTRIBUTE_WIND.at_shader_location(WIND_SHADER_LOCATION));
            // ★ B347's pricing: the reflection of the surroundings, under its switch.
            if water_ssr_on()
                && let Some(fragment) = descriptor.fragment.as_mut()
            {
                fragment.shader_defs.push(WATER_SSR_SHADER_DEF.into());
                for def in water_ssr_defs() {
                    fragment.shader_defs.push((*def).into());
                }
            }
            // ★ R3 (B346): a sheet carrying its rivers' words draws their stationary waves.
            if layout.0.contains(ATTRIBUTE_RIVER) {
                attributes.push(ATTRIBUTE_RIVER.at_shader_location(RIVER_SHADER_LOCATION));
                descriptor.vertex.shader_defs.push(RIVER_SHADER_DEF.into());
                if let Some(fragment) = descriptor.fragment.as_mut() {
                    fragment.shader_defs.push(RIVER_SHADER_DEF.into());
                }
            }
            descriptor.vertex.shader_defs.push(WATER_SHADER_DEF.into());
            descriptor.vertex.shader_defs.push("VERTEX_TANGENTS".into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push(WATER_SHADER_DEF.into());
                fragment.shader_defs.push("VERTEX_TANGENTS".into());
                // ★ NO CONTACT-SHADOW MARCH ON THE SEA (ruling B253): the engine's screen-space march (its interim length
                // and thickness, `relief.rs`) starts from the sheet's REST place while the depth it marches through holds
                // the waves' moved surface, so it hit wherever the heave fell in its thickness — sharp-edged dark patches
                // and, where the rays leave the frustum, a straight band along the picture's edges. The water's light is
                // its own laws' (the medium law, B109; Cox–Munk's slopes with GGX's shadowing); the star's cascades and
                // the clouds' shadow still fall on it.
                fragment.shader_defs.retain(|d| {
                    !matches!(d, bevy::shader::ShaderDefVal::Bool(name, _) if name == "CONTACT_SHADOWS")
                });
            }
        }
    }
    // THE LIGHT CASTER: the prepass shader — the shadow passes' vertex stage, since no camera
    // prepass runs — skips the morph and the sink under this define and sinks the vertex by the
    // caster's sink; the fade shader ignores it. Set by the material's key (the shadow ladder's
    // casters), or by the ablation's switch for every mesh (a measurement, read once per
    // pipeline).
    if light_caster || std::env::var(LIGHT_CASTER_ENV).as_deref() == Ok("1") {
        descriptor
            .vertex
            .shader_defs
            .push(LIGHT_CASTER_SHADER_DEF.into());
    }
    if std::env::var(MOTION_CONTROL_ENV).as_deref() == Ok("engine") {
        descriptor
            .vertex
            .shader_defs
            .push(MOTION_CONTROL_SHADER_DEF.into());
    }
    // ★ THE SHADING'S DIAGNOSTIC (2026-10-30, the black pieces from 1 500 km): `VD_TERRAIN_DEBUG=1` paints a fragment whose
    // normal is not a number magenta, whose paint is not a number yellow and whose paint is black cyan, glowing, so the
    // picture says which of them a black piece is. A measurement's switch.
    if std::env::var(TERRAIN_DEBUG_ENV).as_deref() == Ok("1")
        && let Some(fragment) = descriptor.fragment.as_mut()
    {
        fragment.shader_defs.push(TERRAIN_DEBUG_SHADER_DEF.into());
    }
    // (A bench's reading, `VD_DEBUG_CANOPY_TERM=1`, B377's stair-steps: the ground painted by the canopy term's cover, the texel's
    // crowns word and the dropped share.)
    if std::env::var("VD_DEBUG_CANOPY_TERM").as_deref() == Ok("1")
        && let Some(fragment) = descriptor.fragment.as_mut()
    {
        fragment.shader_defs.push("CANOPY_DEBUG".into());
    }
    // ★ THE WORDS' RAMP (the rungs' blending in time, 2026-12-11; `VD_WORDS_RAMP=1`, `detail::words_ramp_on`): a landing
    // piece's materials fade in from the words drawn there before it.
    if detail::words_shader_on()
        && let Some(fragment) = descriptor.fragment.as_mut()
    {
        fragment.shader_defs.push("WORDS_RAMP".into());
        // ★ (B383's reading, `VD_DEBUG_PIECE_STATE=1`: each piece tinted by its state.)
        if detail::piece_state_debug() {
            fragment.shader_defs.push("PIECE_STATE_DEBUG".into());
        }
    }
    descriptor.vertex.buffers = vec![layout.0.get_layout(&attributes)?];
    Ok(())
}
pub(crate) const ATTRIBUTE_STAR_COLOR: MeshVertexAttribute =
    MeshVertexAttribute::new("StarColor", 0x5741_0002, VertexFormat::Float32x4);
pub(crate) const ATTRIBUTE_STAR_BASE_R: MeshVertexAttribute =
    MeshVertexAttribute::new("StarBaseRadius", 0x5741_0003, VertexFormat::Float32);

/// THE STAR SPRITE MATERIAL (S11): the apparent-size floor's constants, and nothing else.
///
/// ★ EVERY VALUE IS READ FROM TIER-A AT BIND TIME. The floor is `marker_world_radius`, which the pixel
/// gates also derive their asserted rectangle from. A copy of those numbers typed into the WGSL would
/// let the GPU draw one size while the gate asserts another — and each would look correct alone.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct StarSkyMaterial {
    #[uniform(0)]
    params: StarSkyParams,
}

#[derive(ShaderType, Debug, Clone, PartialEq)]
pub(crate) struct StarSkyParams {
    /// (Kept for the uniform's shape; the STAR path no longer reads it — a star is sized by its own
    /// flux now, not by the shared presence floor. The floor still governs realm markers.)
    min_apparent_radius_px: f32,
    tan_half_fov: f32,
    viewport_h_px: f32,
    /// Where the sky sits in depth (m) — just inside the camera's own far plane. The star's true
    /// direction is kept; only this depth slot is fixed. See `star_sky.wesl`.
    sky_radius_m: f32,
    /// ★ THE POINT-SOURCE LAW'S NUMBERS, from Tier-A's `StarTuning` — never typed here. The law lives
    /// in `vd_client::realm_scene::star_draw`, where it is unit-tested; the shader transliterates it.
    flux_gain_sqrt: f32,
    response_exponent: f32,
    halo_sigma_px: f32,
    halo_weight: f32,
    core_sigma_px: f32,
    min_crop_px: f32,
    cull_level: f32,
    /// ★ THE EYE'S THRESHOLD FOR A POINT OF LIGHT (ruling B253): Riccò's constant's five coefficients (Crumey 2014),
    /// from Tier-A's `vd_client::eye_law::RICCO_COEFFICIENTS` — `a1..a4` here, `a5` below.
    ricco_a: Vec4,
    ricco_a5: f32,
    /// The natural night sky's luminance (cd/m², `vd_client::eye_law::NATURAL_NIGHT_SKY_CD_M2`): the background the
    /// eye always has and the drawn sky leaves out.
    natural_sky_cd_m2: f32,
    /// ★ THE TRUE LUMINANCE OF ONE UNIT OF THE EXPOSED PICTURE, cd/m²: the true sun's illuminance (`eye_law::star_lux`
    /// of the brightest luminous row at the eye's distance) over π — the sun is drawn at `π / exposure` lux
    /// (`terrain::sun_lux`) and the picture holds light times the exposure, so a picture value `v` stands for
    /// `v · E_true / π` of the true sky. Nought with no sun in the window: every star drawn as under a dark sky.
    sky_cd_m2_per_value: f32,
}

impl Material for StarSkyMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://vd_client_render/star_sky.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "embedded://vd_client_render/star_sky.wesl".into()
    }
    /// ★ ADDITIVE, BECAUSE LIGHT ADDS (2026-08-29). This was `Blend`, where a nearer sprite REPLACES
    /// what is behind it — so two stars along one line of sight showed only the nearer, and a dense
    /// arm looked no brighter than a sparse one.
    ///
    /// Bevy maps `Add` to premultiplied-alpha blending, whose colour term is `src + dst·(1 - src.a)`.
    /// The fragment stage emits premultiplied colour with alpha ZERO, so that reduces exactly to
    /// `src + dst` — true addition. The Milky Way's glow is the sum of stars too faint to separate,
    /// and this is the mechanism that produces it rather than painting it.
    ///
    /// ★ IN THE OPAQUE PHASE, BEFORE THE SKY (slice 8s, design §5). The engine's sky pass runs after
    /// the opaque pass and before the transparent one, and composes `inscatter + transmittance × what
    /// is already drawn`. A star drawn in the transparent phase lands ON TOP of the finished sky at
    /// full brightness — stars through the noon sky, a defect. So the cloud draws in the opaque
    /// phase: the same true addition, set explicitly in `specialize` (`One + One`, no depth write —
    /// the depth stays cleared, so the sky pass reads every star pixel as SKY), and the air's
    /// transmittance dims the stars while the day's in-scatter hides them, which is the physical
    /// result. `Opaque` here names the PHASE; the blend state names the arithmetic.
    fn alpha_mode(&self) -> AlphaMode {
        AlphaMode::Opaque
    }
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<StarSkyMaterial>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let vertex_layout = layout.0.get_layout(&[
            Mesh::ATTRIBUTE_POSITION.at_shader_location(0),
            ATTRIBUTE_STAR_CORNER.at_shader_location(1),
            ATTRIBUTE_STAR_COLOR.at_shader_location(2),
            ATTRIBUTE_STAR_BASE_R.at_shader_location(3),
        ])?;
        descriptor.vertex.buffers = vec![vertex_layout];
        // True addition, and no depth write (see `alpha_mode`).
        let additive = bevy::render::render_resource::BlendComponent {
            src_factor: bevy::render::render_resource::BlendFactor::One,
            dst_factor: bevy::render::render_resource::BlendFactor::One,
            operation: bevy::render::render_resource::BlendOperation::Add,
        };
        if let Some(fragment) = descriptor.fragment.as_mut() {
            for target in fragment.targets.iter_mut().flatten() {
                target.blend = Some(bevy::render::render_resource::BlendState {
                    color: additive,
                    alpha: additive,
                });
            }
        }
        if let Some(depth) = descriptor.depth_stencil.as_mut() {
            depth.depth_write_enabled = Some(false);
        }
        Ok(())
    }
}

/// THE STAR CLOUD ON SCREEN — built ONCE per catalogue and never rebuilt (owner ruling 2026-09-02
/// R1: *"Galaxy is always visible, we just don't repopulate it, as it doesn't move"*).
///
/// Its vertices are metres from ONE reference cell of the galaxy's lattice, chosen when the cloud is
/// first built. Where the observer stands enters only as the cloud entity's TRANSFORM, recomputed
/// every frame from the SKY ANCHOR the gateway states on the realm lane — the origin realm placed
/// in the galaxy's frame — and the eye's own offset inside that realm. Parallax is that transform
/// moving. A crossing changes nothing here: the anchor names the new origin, the transform follows.
///
/// ★ WHAT THIS REPLACED. The cloud used to be keyed on the observer's OWN STAR SYSTEM, deleted on
/// every crossing and rebuilt by searching the catalogue for the realm the observer stood in. The
/// catalogue names star systems only, so a hull, a planet, a station, an area and the galaxy itself
/// all failed the search, and the sky went black for good — MEASURED 2026-09-01 inside a hull.
#[derive(Resource, Default)]
struct DrawnSky {
    /// `(generation, reference cell)` of the cloud on screen, or `None` while nothing is drawn.
    shown: Option<(u64, vd_core::glam::I64Vec3)>,
    /// The star probe's subjects: the brightest stars of the cloud on screen — realm, position
    /// relative to the reference (metres, the cloud's own local frame), amplitude at build.
    probe: Vec<(String, DVec3, f64)>,
    /// THE one cloud entity, held so a new catalogue (or a rebase) can replace it.
    cloud: Option<Entity>,
    /// WHY NOTHING IS DRAWN, the last stated reason (the instrument, 2026-09-18): the star gate read
    /// "held and never drawn" with no line saying which of the builder's exits fired. Logged on change.
    silent: Option<&'static str>,
    /// The material handle, held so the per-frame camera uniforms can be refreshed without touching
    /// the star data.
    material: Option<Handle<StarSkyMaterial>>,
}

/// The SHARED marker point-sprite assets: ONE unit vertex buffer for every point of light plus one
/// unlit emissive material per Morgan-Keenan spectral class (`vd_client::realm_scene::
/// MARKER_CLASS_SRGB`), built once at setup. This is what "a dot never costs a mesh" means in the
/// renderer (window lane §2.14's tier-0 rung): a sleeping star adds an entity and a transform, no
/// mesh build and no material allocation, however many of them the sky holds.
#[derive(Resource)]
struct MarkerAssets {
    mesh: Handle<Mesh>,
    class: Vec<Handle<StandardMaterial>>,
}

/// Shared dot render assets (one sphere mesh; own/other materials) built once at setup.
#[derive(Resource)]
struct DotAssets {
    mesh: Handle<Mesh>,
    own: Handle<StandardMaterial>,
    other: Handle<StandardMaterial>,
}

/// Marker: a rendered dot (an authoritative delivered entity).
#[derive(Component)]
struct Dot;

/// Marker: the follow camera.
#[derive(Component)]
pub(crate) struct FollowCam;

/// ★ THE RENDER FRAME (S5 — D-LOOK-3): the eye's position in the composed picture's own frame,
/// decided ONCE per frame by [`place_camera`] and read by everything that places geometry.
///
/// The camera itself sits at the RENDER ORIGIN (`Transform.translation == Vec3::ZERO`) carrying
/// only a rotation; every drawn thing is placed at `world - eye`, subtracted in `f64` and narrowed
/// to `f32` only at the end. That is the whole cure for D-LOOK-3: on THE world an absolute render
/// position is quantized to 16 m at a planet and 1.3e8 m at the star gap, and — worse — Bevy's
/// `Transform::looking_at` subtracts in `f32`, so a target one metre ahead of a `1e11` m eye
/// rounded to the eye itself and the camera silently fell back to facing world `-Z`.
///
/// `Default` (a zero eye) is the honest pre-login state: nothing is drawn yet.
#[derive(Resource, Default)]
struct RenderEye {
    eye: DVec3,
    /// ★ THE EYE ON THE LATTICE, WITH ITS UNIT (slice S4), so a drawn position is reduced against it
    /// BEFORE anything is flattened.
    ///
    /// The flattened `eye` above is kept for the paths that legitimately need a metre value (the camera
    /// transform itself), but every position drawn RELATIVE to the eye now reduces against this one.
    /// The difference is not cosmetic: at the star placement radius each independent flatten rounds by
    /// a quarter of a metre, so two ships flying in convoy drew a separation that was wrong and that
    /// flickered as they moved.
    ///
    /// `None` until the first frame that has a delivered avatar to stand at. Deliberately an option
    /// rather than a default: there is no default unit, and a position reduced against a guessed one is
    /// wrong by the ratio between the guess and the truth — which is the whole defect this slice exists
    /// to remove.
    eye_lattice: Option<(vd_core::pose::LatticePos, vd_core::pose::Tier)>,
    /// The camera's vertical FOV (rad) and viewport rows, sampled from the live camera — the two
    /// facts every apparent-size and near-plane derivation needs, read once per frame.
    view: Option<(f64, f64)>,
    /// ★ THE FRAME'S MOMENT (slice 8 step 6, the refuter's finding): the display time and the
    /// delivered snapshot the camera was placed from, sampled ONCE here and read by the terrain's
    /// wanted set, its stamp and its placement — so the picture, the chunks under it and the
    /// camera the stamp states are one instant. MEASURED with three samples a frame: a harvest
    /// of a few milliseconds between them put the drawn ground a metre ahead of the stamped eye
    /// at 528 m/s, a pixel at a kilometre, straight into the pop detector's floor.
    moment: Option<(f64, Arc<RenderSnapshot>)>,
    /// ★ THE BOARDING INSTRUMENT (2026-09-14, the walk-aboard blank): how many SCENE SWAPS the
    /// view has taken since the client started, and what the last one read — the facing it took
    /// from the delivered pose, the realm it left, the realm it entered, how many rows the new
    /// scene held, and whether the realm it LEFT still had a row there. It rides the frame's eye
    /// because `place_camera` decides both and the terrain reads both at the same instant: a
    /// pilot who walks aboard a hull and finds the planet's row gone from the swap's scene loses
    /// the planet's whole ladder on that frame.
    swaps: u64,
    swap: Option<vd_devproto::DevSceneSwap>,
    /// ★ THE CAMERA'S MEMORY (2026-09-15, the boarding's last seam): the stand it last placed,
    /// the two readings its jump is measured between, and its three counters. A frame whose own
    /// pose is stated in a realm other than the one the picture is composed in REFUSES that pose
    /// and places the held stand again — the last delivered eye, re-drawn. The client never moves
    /// the eye forward on its own. The RULE is `vd_client::ladder_view::EyeTrack`; this resource
    /// only carries it from frame to frame.
    track: vd_client::ladder_view::EyeTrack,
}

#[cfg(test)]
mod canaries;
mod clouds;
mod detail;
mod eye_adaptation;
mod far_trees;
pub mod gpu_check;
mod gpu_clock;
mod ground_materials;
mod measure;
mod mem_report;
mod motion_capture;
mod order_record;
mod pipeline_meter;
mod points;
mod reconstruction;
mod relief;
mod render_picture;
/// Run the client renderer. BLOCKS until exit; the bin MUST call this on the MAIN thread
/// (winit/the runner need it) with the core loop on a separate thread. Dispatches on the
/// mode: a real window (human) or headless offscreen capture (the agent's eyes).
/// EMBED THE STAR SHADER IN THE BINARY (S11).
///
/// This repo has no `assets/` directory and no asset path of any kind. Loading the WGSL from disk
/// would make a headless capture — and a deployed client — depend on finding a file beside the
/// binary. Embedding it removes that failure mode entirely: the shader ships inside the executable.
mod lightning;
mod sky;
mod snow_floor;
// ★ THE STORM'S CLOUD BY ITS PUBLISHED COMPOSITE (WP3): Field & Wood 2007's cyclone cover, the clouds' storm table.
mod storm_composite;
pub mod terrain;
mod tree_pass;
mod try_assets;
mod try_grass;
mod try_rocks;
mod try_trees;

/// ★ P0's BENCH DOOR (rulings B385–B389, `docs/investigation/2026-12-12/stateless_plants_design.md` §9): today's plant
/// placement read from a bench (`examples/plants_p0.rs`) — never drawn, never kept.
#[doc(hidden)]
pub mod plants_bench {
    /// One placed plant named by its candidate, with the facts a record would carry.
    #[derive(Clone, Copy, Debug)]
    pub struct BenchPlant {
        pub shrub: bool,
        pub face: u8,
        pub i: i32,
        pub j: i32,
        pub k: u8,
        /// The foot's distance from its candidate's direction, m (a check: nought).
        pub miss: f64,
        pub species: u8,
        pub height_m: f64,
        pub stem_cm: f64,
        pub crown_m: f64,
        pub dead: bool,
        pub canopy: f64,
        pub variant: Option<u16>,
    }

    /// Today's plants of a rectangle of the trees' level (`face`, cells `i0..i1` × `j0..j1`), shrubs too when asked.
    #[must_use]
    pub fn plants_of_rect(
        realm: vd_core::pose::RealmId,
        ground: (
            &vd_terrain::BodyDefinition,
            &vd_client::artifact_book::ArtifactCache,
            vd_terrain::substance::SubstanceWords,
        ),
        face: vd_seed::bend::Face,
        rect: (i32, i32, i32, i32),
        with_shrubs: bool,
    ) -> Option<Vec<BenchPlant>> {
        crate::try_trees::bench_plants(realm, ground, face, rect, with_shrubs)
    }

    /// The last rectangle's stages on this thread (setup, placement, ground and turn), nanoseconds.
    #[must_use]
    pub fn last_stages() -> (u64, u64, u64) {
        crate::try_trees::bench_last_stages()
    }

    /// The last rectangle's time in the points' canopy shares and in the stands (nanoseconds) and the shares' calls.
    #[must_use]
    pub fn last_split() -> (u64, u64, u64) {
        crate::try_trees::bench_last_split()
    }
}

struct StarSkyShaderPlugin;

impl Plugin for StarSkyShaderPlugin {
    fn build(&self, app: &mut App) {
        // The law's one module, importable by the star material and by the points pass (T2).
        bevy::shader::load_shader_library!(app, "star_law.wesl");
        bevy::asset::embedded_asset!(app, "star_sky.wesl");
    }
}

/// ★ THE PROBE (the voxel foundation, slice 8p; ruling V14 D8-7): a second picture, aligned to the
/// first, in which every pixel says WHAT drew it and HOW FAR it is. A second camera on its own render
/// layer draws the terrain's TWINS and the ruler's twin with this material, into a second image the
/// same copier reads back, written beside the picture as `<label>.probe.png`. The codec is Tier-A
/// (`vd_client_harness::probe`); this material's uniform is built by it and the gate reads pixels
/// through it, so the two cannot disagree. The colour classifier of slice 7 is retired by it.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub(crate) struct ProbeMaterial {
    #[uniform(0)]
    params: ProbeParams,
    /// ★ THE REALM'S BAND TABLE (the far-water design §10, slice R1a): the same buffer the
    /// ground's material reads, so the probe fades on the band the picture fades on.
    #[storage(1, read_only, buffer)]
    table: Buffer,
}

#[derive(ShaderType, Debug, Clone)]
pub(crate) struct ProbeParams {
    /// The R byte, `kind << 5 | rung`, from `probe_byte` — never typed here.
    code: f32,
    /// One cell of the rung, in metres: the distance channel's unit.
    cell_m: f32,
    /// The rung's sink in metres (x), like the ground's material (step 5); (y) the stand-in's
    /// sink, where a late chunk's ramp starts (slice R1c); (z) the row of the realm's band table
    /// this probe reads (the always-passed row for the ruler).
    sink: Vec4,
}

impl ProbeMaterial {
    /// The material for one kind at one rung: its row of the realm's band table, its sink, the
    /// stand-in's sink and the table itself.
    pub(crate) fn new(
        kind: u8,
        rung: u8,
        row: u8,
        (sink_m, stand_in_sink_m): (f64, f64),
        table: Buffer,
    ) -> ProbeMaterial {
        ProbeMaterial {
            params: ProbeParams {
                code: f32::from(vd_client_harness::probe::probe_byte(kind, rung)),
                cell_m: vd_seed::ladder::cell_m(rung) as f32,
                sink: Vec4::new(
                    (sink_m * sink_scale()) as f32,
                    stand_in_sink_m as f32,
                    f32::from(row),
                    0.0,
                ),
            },
            table,
        }
    }
}

/// ★ THE CROSSFADE (slice 8 step 3; ruling V14 D8-2, §5): the ground's own lit material, extended
/// with the GEOMORPH that slides a rung's vertices onto the next coarser surface across its
/// fade-out band, THE SINK that drops them under the next finer rung across its fade-in band
/// (`ladder_fade.wesl`, the vertex stage; each vertex carries its metre to the coarser surface,
/// `ATTRIBUTE_MORPH`, and the rung's sink rides the uniform), and THE FAR EDGE where a rung ends (the
/// fragment stage). One material per rung. ★ THE BANDS ARE NOT THE MATERIAL'S (the far-water
/// design §10, slice R1a): every material of a realm binds that realm's ONE band table, which the
/// renderer writes every frame (the Tier-A `band_table`), and holds only its row — so a moving
/// horizon rewrites a buffer and never a material. A `StandardMaterial` extension: the light, the
/// shadow and the paint are the engine's own; the shadow pass runs the same morph and sink
/// (`ladder_fade_prepass.wesl`), so the shadows fall from the surface the picture shows.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
#[bind_group_data(LadderFadeKey)]
pub(crate) struct LadderFade {
    /// THE LIGHT CASTER (the shadow ladder): a material whose meshes exist for the sun alone —
    /// the shadow pass's vertex stage skips the morph and the sink and sinks the vertex by the
    /// caster's own sink (`splat.y`) instead. A pipeline key, not a uniform.
    light_caster: bool,
    /// THE RUNG'S SINK in metres (x), step 5: a vertex's sink is its own radial (an attribute)
    /// times this. One number per rung, never rewritten. (y): THE STAND-IN'S SINK — the next
    /// coarser rung's — where a late chunk's arrival ramp starts (slice R1c; nought for a caster,
    /// which enters whole). (z): THE ROW of the realm's band table this material fades on — its
    /// own rung's, the drawn rung's for a caster (§24.5). (w): THE PICTURE CENSUS'S CONTROL, one on the
    /// control rung and nought elsewhere (`with_census_step`). Slot 100: the base material owns the
    /// slots below it.
    #[uniform(100)]
    sink: Vec4,
    /// THE RUNG'S CELL in metres (x): a splat's width (D8-8's measurement); read under the
    /// `SPLAT` define only. (y): THE CASTER'S SINK in metres, read under `LIGHT_CASTER` only —
    /// a coarse caster stands under the fine drawn ground by the two rungs' bound, so the drawn
    /// ground never shades itself against a surface that stands above it. (z): unused — ★ A
    /// DEPTH TIE-BREAK FOR THE WATER WAS TRIED HERE AND REFUTED (2026-09-23, ruling W18): a scale
    /// of the water's clip depth by one part in 2²⁰ is a millionth of the DISTANCE along the ray,
    /// eleven metres at 11 500 km, and at a grazing view it lifted the water over every coastal
    /// plain lower than that — MEASURED on the 6 376 km stand: the far coast dissolved MORE, not
    /// less. The water sheet then settled the near-tie in its own geometry, never in the depth;
    /// ruling B22 removed the sheet.
    #[uniform(100)]
    splat: Vec4,
    /// ★ THE GROUND MATERIALS' WORDS (the surface design §6, `ground_materials`): (x) the cost bench's reads a ground pixel
    /// (`VD_SURFACE_BENCH`, nought unless asked); (y) the bench's weight in the colour, held at nought so the picture
    /// does not change while the GPU pays the reads; (z) the bench's parts left out (`VD_SURFACE_PARTS_OFF`); (w) the units'
    /// bins a formation (S4c's look prototype, `VD_UNITS_BINS`; nought: the heavier member, as S4a).
    #[uniform(100)]
    surface: Vec4,
    /// ★ THE LAYERS (`detail::DetailAtlas::layer_words`): the layers held, the paint's rock, soil and snow layers (−1: none).
    #[uniform(100)]
    layers: Vec4,
    /// ★ EACH MATERIAL'S LAYER by its kind (`vd_client::ground_lattice::kind_layers`; kind `k` at `kinds[k / 4][k % 4]`,
    /// −1: none — that kind draws at its law colour): what the material words' kinds name.
    #[uniform(100)]
    kinds: [Vec4; detail::KIND_VEC4S],
    /// ★ EACH MATERIAL'S SECOND-SCALE LAYER (`vd_client::ground_lattice::macro_layers`, the kinds' order, −1: none): its
    /// class's large-period scan, whose ratio to its own mean multiplies the class's colour (the surface design §6.3 item 10).
    #[uniform(100)]
    macros: [Vec4; detail::KIND_VEC4S],
    /// ★ THE REALM'S AIR for the haze's cut (`vd_client::sky::haze_words`; nought: no air): a texture is read only while its
    /// contrast at the pixel's mip times the air's transmittance from the eye reaches a display level (ruling B182).
    #[uniform(100)]
    air: [Vec4; vd_client::sky::HAZE_VEC4S],
    /// ★ EACH MATERIAL'S SECOND SCAN (`vd_client::ground_lattice::variant_layers`, the kinds' order, −1: none; ruling B217):
    /// shown in zones by its class's second-scale scan.
    #[uniform(100)]
    variants: [Vec4; detail::KIND_VEC4S],
    /// ★ THE CROWNS' TABLE (T2c, `try_trees::crown_words`): the far forest's canopy term's band and the baked crowns. Last in
    /// the uniform (the prepass reads a prefix of it).
    #[uniform(100)]
    crowns: [Vec4; try_trees::CROWN_VEC4S],
    /// ★ THE GRASS TERM'S TABLE (B312, `try_grass::grass_words`): the clumps' sward baked by view and sun. After the crowns.
    #[uniform(100)]
    grass: [Vec4; try_grass::GRASS_VEC4S],
    /// ★ THE WHITECAPS (slice S4, ruling B128): a sea sheet's material whose wind passes the whitecaps' onset draws them
    /// (the `SEA_FOAM` define); any other draws none and pays nothing for them. A pipeline key, not a uniform.
    foam: bool,
    /// ★ THE WAVES' MOTION (slice S5): a sea material whose vertices are the water's own (the `SEA_HEIGHT` define) moves
    /// them with the waves; a pipeline key, not a uniform.
    height: bool,
    /// ★ THE REALM'S BAND TABLE (slice R1a): `(clock, rows[])` — one row per rung,
    /// `(in_lo, sink_end, out_lo, out_hi)` metres from the eye, and one always-passed row; the
    /// renderer rewrites it in its prepare stage every frame, in step with the placements.
    #[storage(101, read_only, buffer)]
    table: Buffer,
    /// ★ THE DETAIL ATLAS (ruling B124, `detail::DetailAtlas`): the fine level's pages and the own level's, one sampler,
    /// bound by every ground material of every realm; a mesh with no slot never reads them.
    #[texture(102, dimension = "2d_array")]
    #[sampler(103)]
    detail_fine: Handle<Image>,
    #[texture(104, dimension = "2d_array")]
    detail_own: Handle<Image>,
    /// ★ THE GROUND MATERIALS (the surface design §6, `ground_materials`): the import tool's arrays — colour + height,
    /// normal, roughness + occlusion — one layer a material and one sampler, bound by every ground material.
    #[texture(105, dimension = "2d_array")]
    #[sampler(106)]
    ground_colour: Handle<Image>,
    #[texture(107, dimension = "2d_array")]
    ground_normal: Handle<Image>,
    #[texture(108, dimension = "2d_array")]
    ground_surface: Handle<Image>,
    /// ★ THE LATTICE (`detail::DetailAtlas::lattice_buffer`): each layer's mean and period, then each detail slot's
    /// lattice words — the hex lattice's split of the piece's origin (`vd_client::ground_lattice`).
    #[storage(109, read_only, buffer)]
    lattice: Buffer,
    /// ★ THE MATERIAL WORDS (`vd_client::substance::material_map`, `detail::DetailAtlas`): per drawn piece's slot, the
    /// node laws' cover and rock colours and exposure, their textured kinds' shares and the kinds — read with the detail
    /// atlas's sampler, the kinds texel by texel.
    #[texture(110, dimension = "2d_array")]
    material_a: Handle<Image>,
    #[texture(111, dimension = "2d_array")]
    material_b: Handle<Image>,
    #[texture(112, dimension = "2d_array")]
    material_c: Handle<Image>,
    /// ★ EACH CLASS'S SECOND KIND AND ITS SPLIT (ruling B217, `vd_client::substance::pack`'s fourth), texel by texel.
    #[texture(114, dimension = "2d_array")]
    material_d: Handle<Image>,
    /// ★ THE CANOPY'S WORD (T2a, `vd_client::substance::pack`'s fifth): the crowns' cover and its broad-leaf share.
    #[texture(117, dimension = "2d_array")]
    material_e: Handle<Image>,
    /// ★ THE GRASS'S WORD (the grass design §5, `vd_client::substance::pack`'s sixth): the grass's share and the open green.
    #[texture(124, dimension = "2d_array")]
    material_f: Handle<Image>,
    /// ★ THE FINE PLANTS WORD (B359, `vd_client::substance::MaterialMap::g`): the crowns' cover and the bare rock at each piece
    /// column, on the own level's grid.
    #[texture(125, dimension = "2d_array")]
    material_g: Handle<Image>,
    /// ★ THE CROWNS' TABLE AND TILES (T2f, `try_trees`): the eye's chart frame and each ring slot's tile; each tile's crowns.
    #[storage(118, read_only, buffer)]
    crown_table: Buffer,
    #[texture(119, dimension = "2d_array")]
    crown_tiles: Handle<Image>,
    /// ★ THE CROWNS' IMPOSTORS (B301 item 5): each crown tile's cells' place in their crown's impostor; the impostors' colours
    /// and normals.
    #[texture(120, dimension = "2d_array")]
    crown_impostor: Handle<Image>,
    #[texture(121, dimension = "2d_array")]
    impostor_albedo: Handle<Image>,
    #[texture(122, dimension = "2d_array")]
    impostor_normal: Handle<Image>,
    /// ★ THE FAR TILES (B301 item 4): each far tile's trees' crown cover and mean top at 8 m.
    #[texture(123, dimension = "2d_array")]
    far_tiles: Handle<Image>,
    /// ★ THE ROCK RECORD'S BANDS (S4a, `vd_client::outcrop::StructureMap`): each material texel's four contacts (f32 metres
    /// over the ladder radius) and its five bands' rocks (four words), read texel by texel.
    #[texture(115, dimension = "2d_array", sample_type = "float", filterable = false)]
    structure_h: Handle<Image>,
    #[texture(116, dimension = "2d_array", sample_type = "u_int")]
    structure_k: Handle<Image>,
    /// ★ THE RELIEF'S BUFFER (the near-eye relief, R2; `relief::ReliefState`): its header, the frame's node records, each
    /// slot's column grid and base map — read by the relief's nodes and by rung 0's sink under them.
    #[storage(113, read_only, buffer)]
    relief: Buffer,
    /// ★ THE SNOW'S FLOOR (ruling B407, `snow_floor`): its header and each cell's rise and share — the ground near the eye
    /// rises by the drifted snow in every pass.
    #[storage(126, read_only, buffer)]
    drift: Buffer,
    /// ★ A RELIEF NODE'S MATERIAL (the `RELIEF` word): its meshes are the nodes' shared grid, placed from the buffer.
    relief_node: bool,
}

/// The fade material's pipeline key: whether its meshes are light casters, whether a sea sheet draws the whitecaps, and
/// whether they are the relief's nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LadderFadeKey {
    light_caster: bool,
    foam: bool,
    height: bool,
    relief_node: bool,
}

impl From<&LadderFade> for LadderFadeKey {
    fn from(m: &LadderFade) -> LadderFadeKey {
        LadderFadeKey {
            light_caster: m.light_caster,
            foam: m.foam,
            height: m.height,
            relief_node: m.relief_node,
        }
    }
}

impl LadderFade {
    /// The material of one rung: the row of the realm's band table it fades on, its sink and the
    /// stand-in's, its cell, and the table itself.
    pub(crate) fn new(
        row: u8,
        (sink_m, stand_in_sink_m): (f64, f64),
        cell_m: f64,
        table: Buffer,
        arrays: detail::DetailArrays,
        ((lattice, crowns), words, air, (relief, drift)): (
            (Buffer, Buffer),
            detail::LayerWords,
            [Vec4; vd_client::sky::HAZE_VEC4S],
            (Buffer, Buffer),
        ),
    ) -> LadderFade {
        let [
            material_a,
            material_b,
            material_c,
            material_d,
            material_e,
            material_f,
        ] = arrays.material;
        let [structure_h, structure_k] = arrays.structure;
        LadderFade {
            relief,
            drift,
            relief_node: false,
            light_caster: false,
            foam: false,
            height: false,
            sink: Vec4::new(
                (sink_m * sink_scale()) as f32,
                stand_in_sink_m as f32,
                f32::from(row),
                0.0,
            ),
            splat: Vec4::new(
                cell_m as f32,
                0.0,
                if try_grass::grass_dir().is_some() {
                    1.0
                } else {
                    0.0
                },
                // ★ THE SNOW'S PATCHY STAGES (`ladder_fade.wesl`'s `kinds_blend_staged`): on unless `VD_SNOW_STAGES=0`.
                if ground_materials::snow_stages() { 1.0 } else { 0.0 },
            ),
            surface: Vec4::new(
                ground_materials::surface_bench_reads() as f32,
                0.0,
                ground_materials::surface_parts() as f32,
                ground_materials::unit_bins() as f32,
            ),
            layers: words.layers,
            kinds: words.kinds,
            macros: words.macros,
            variants: words.variants,
            crowns: try_trees::crown_words(),
            grass: try_grass::grass_words(),
            air,
            table,
            detail_fine: arrays.fine,
            detail_own: arrays.own,
            ground_colour: ground_materials::GROUND_COLOUR,
            ground_normal: ground_materials::GROUND_NORMAL,
            ground_surface: ground_materials::GROUND_SURFACE,
            lattice,
            material_a,
            material_b,
            material_c,
            material_d,
            material_e,
            material_f,
            material_g: arrays.plants.clone(),
            crown_table: crowns,
            crown_tiles: detail::CROWN_TILES,
            crown_impostor: detail::CROWN_IMPOSTOR,
            impostor_albedo: detail::IMPOSTOR_ALBEDO,
            impostor_normal: detail::IMPOSTOR_NORMAL,
            far_tiles: detail::FAR_TILES,
            structure_h,
            structure_k,
        }
    }

    /// The same material with THE PICTURE CENSUS'S CONTROL on (`terrain::TerrainConfig::
    /// census_control_rung`): its prepass stands one depth step nearer than its main pass. `sink.w`
    /// holds the switch (one or nought); every other material keeps nought.
    pub(crate) fn with_census_step(mut self, on: bool) -> LadderFade {
        self.sink.w = f32::from(u8::from(on));
        self
    }

    /// The same material drawing the whitecaps (a sea sheet whose wind passes their onset), or not.
    pub(crate) fn with_foam(mut self, foam: bool) -> LadderFade {
        self.foam = foam;
        self
    }

    /// The same material moving its vertices with the waves (a sea material on the water's own surface), or not.
    pub(crate) fn with_height(mut self, height: bool) -> LadderFade {
        self.height = height;
        self
    }

    /// The same material drawing the relief's nodes (the `RELIEF` word).
    pub(crate) fn into_relief_node(mut self) -> LadderFade {
        self.relief_node = true;
        self
    }

    /// The same material as a light caster, sunk by `caster_sink_m`.
    pub(crate) fn into_light_caster(mut self, caster_sink_m: f64) -> LadderFade {
        self.light_caster = true;
        self.splat.y = caster_sink_m as f32;
        self
    }
}

impl bevy::pbr::MaterialExtension for LadderFade {
    fn vertex_shader() -> ShaderRef {
        "embedded://vd_client_render/ladder_fade.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "embedded://vd_client_render/ladder_fade.wesl".into()
    }
    fn prepass_vertex_shader() -> ShaderRef {
        "embedded://vd_client_render/ladder_fade_prepass.wesl".into()
    }
    fn prepass_fragment_shader() -> ShaderRef {
        "embedded://vd_client_render/ladder_fade_prepass.wesl".into()
    }
    // ★ THE ONE GEOMETRY PASS (T3): the deferred prepass runs the picture's own stages (`ladder_fade.wesl` under
    // `PREPASS_PIPELINE`), which also place the vertex in last frame and write the surface words.
    fn deferred_vertex_shader() -> ShaderRef {
        "embedded://vd_client_render/ladder_fade.wesl".into()
    }
    fn deferred_fragment_shader() -> ShaderRef {
        "embedded://vd_client_render/ladder_fade.wesl".into()
    }
    fn specialize(
        _pipeline: &bevy::pbr::MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        key: bevy::pbr::MaterialExtensionKey<LadderFade>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if key.bind_group_data.foam
            && let Some(fragment) = descriptor.fragment.as_mut()
        {
            fragment.shader_defs.push(SEA_FOAM_SHADER_DEF.into());
        }
        if key.bind_group_data.height {
            descriptor
                .vertex
                .shader_defs
                .push(SEA_HEIGHT_SHADER_DEF.into());
        }
        if key.bind_group_data.relief_node {
            descriptor.vertex.shader_defs.push(RELIEF_SHADER_DEF.into());
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push(RELIEF_SHADER_DEF.into());
            }
        }
        ground_vertex_layout(descriptor, layout, key.bind_group_data.light_caster, true)
    }
}

/// The ground's material type: the standard material with the crossfade.
pub(crate) type GroundMaterial = bevy::pbr::ExtendedMaterial<StandardMaterial, LadderFade>;

struct LadderFadeShaderPlugin;

impl Plugin for LadderFadeShaderPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "ladder_fade.wesl");
        bevy::asset::embedded_asset!(app, "ladder_fade_prepass.wesl");
        // ★ THE BAND TABLES (the far-water design §10, slice R1a): extracted after the frame's
        // main-world systems and written in the render world's prepare stage, so the bands and
        // the placements the picture draws are the same frame's.
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_systems(ExtractSchedule, terrain::extract_band_tables)
                .add_systems(
                    Render,
                    terrain::write_band_tables.in_set(RenderSystems::PrepareResources),
                )
                // ★ THE DETAIL ATLAS (ruling B124): the frame's leased maps written into their slots.
                .init_resource::<detail::RenderDetailUploads>()
                .add_systems(ExtractSchedule, detail::extract_detail_uploads)
                .add_systems(
                    Render,
                    detail::write_detail_uploads.in_set(RenderSystems::PrepareResources),
                );
        }
        app.add_systems(Startup, detail::create_detail_atlas);
        // ★ THE GROUND MATERIALS (the surface design §6): the import tool's arrays, or their stand-ins.
        app.add_systems(Startup, ground_materials::create_ground_materials);
    }
}

impl Material for ProbeMaterial {
    fn vertex_shader() -> ShaderRef {
        "embedded://vd_client_render/probe.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "embedded://vd_client_render/probe.wesl".into()
    }
    fn specialize(
        _pipeline: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        layout: &MeshVertexBufferLayoutRef,
        _key: MaterialPipelineKey<ProbeMaterial>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        ground_vertex_layout(descriptor, layout, false, false)
    }
}

struct ProbeShaderPlugin;

impl Plugin for ProbeShaderPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "probe.wesl");
    }
}

/// The render layer the probe camera sees and the twins live on; the picture's camera and every
/// drawn thing stay on the default layer, so nothing of the probe reaches the picture.
pub(crate) const PROBE_LAYER: usize = 1;
/// THE SHADOW LAYER (D8-8's shadow ladder): the coarse casters live here — the sun sees the
/// layer and the camera does not, so a caster chunk two rungs coarser than the drawn one throws
/// the shadow and never appears in the picture.
pub(crate) const SHADOW_LAYER: usize = 2;
/// The readback copiers' slots: the picture, the probe, the motion with its depth (T1, under the
/// motion prepass; `motion_capture`), and the render picture before the history (T2, under the
/// reconstruction; `render_picture`).
const COPIER_MAIN: u8 = 0;
const COPIER_PROBE: u8 = 1;
const COPIER_MOTION: u8 = 2;
const COPIER_RENDER: u8 = 3;

/// The probe camera: follows the picture's camera exactly (transform and projection, copied every
/// frame after the planes are derived), draws only [`PROBE_LAYER`], no tonemapping, no dither, no
/// multisampling — so a byte written by the probe material is the byte read back.
#[derive(Component)]
struct ProbeCam;

/// The probe's own image target (Capture mode), beside [`RenderTargetImage`].
#[derive(Resource)]
struct ProbeTargetImage(Handle<Image>);

/// The picture camera's view, read; the probe camera's view, written.
type PictureCameraQuery<'w, 's> =
    Query<'w, 's, (&'static Transform, &'static Projection), (With<FollowCam>, Without<ProbeCam>)>;
type ProbeCameraQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut Projection),
    (With<ProbeCam>, Without<FollowCam>),
>;

/// Copy the picture camera's transform and projection onto the probe camera, after
/// `derive_camera_planes` wrote the planes, so both draw the identical view.
fn follow_probe_camera(main: PictureCameraQuery, mut probe: ProbeCameraQuery) {
    let Some((t, p)) = main.iter().next() else {
        return;
    };
    for (mut pt, mut pp) in &mut probe {
        *pt = *t;
        *pp = p.clone();
    }
}

///
/// ★ THE EXIT CODE CARRIED (the move to Bevy 0.20, UP3 item 12): the app's own end — `None` for a clean close, the
/// failure code when Bevy ended it with an error (a GPU error on Bevy 0.19 and later asks for `AppExit::error()`), so the
/// process never reports success for a render that died.
pub fn run(handles: RenderHandles) -> Option<u8> {
    // ★ B213's TRY: the owner's stamps, when `VD_STAMPS` names their folder.
    try_assets::load_stamps();
    // The instrument's first reading: a player starts in the chair (see `CameraMode`).
    handles
        .camera_mode
        .store(CameraMode::FirstPerson.code(), Ordering::Relaxed);
    let exit = match handles.mode {
        RenderMode::Windowed => run_windowed(handles),
        RenderMode::Capture => run_capture(handles),
    };
    match exit {
        AppExit::Success => None,
        AppExit::Error(code) => Some(code.get()),
    }
}

/// The windowed app (winit window + egui primary-context HUD + winit input).
fn run_windowed(handles: RenderHandles) -> AppExit {
    tracing::info!("windowed client starting (Bevy {}x{})", WINDOW_W, WINDOW_H);
    let measure = WindowMeasure::from_env();
    if measure != WindowMeasure::default() {
        tracing::info!(?measure, "the window's measurement switches are set");
    }
    let render_measure = measure::RenderMeasure::from_env_window();
    try_assets::io_pool();
    App::new()
        .insert_resource(measure)
        .insert_resource(measure.winit_settings())
        .insert_resource(render_measure.clear_color(CLEAR_SRGB))
        .insert_resource(Net {
            snapshot: handles.snapshot,
            input: handles.input,
            dropped: handles.dropped,
            stars_drawn: handles.stars_drawn,
            terrain_drawn: handles.terrain_drawn,
            terrain_pending: handles.terrain_pending,
            camera_mode: handles.camera_mode,
            star_probe: handles.star_probe,
            terrain_stamp: handles.terrain_stamp,
            fine_eyes: handles.fine_eyes,
            tool_looks: handles.tool_looks,
            stamp_reads: handles.stamp_reads,
            core_alive: handles.core_alive,
            started_at: handles.started_at,
        })
        .insert_resource(CameraState::at_the_start())
        // A window is always the human's own first-person view; the pilot-view switch exists only
        // for the HEADLESS capture path (there is no scene-fitting framing here to decline).
        .insert_resource(CaptureView { pilot: false })
        .insert_resource(sky::SkyConfig::from_env())
        .insert_resource(sky::SkyMedia::default())
        .insert_resource(
            terrain::Terrain::new(
                terrain::TerrainConfig {
                    deferred: render_measure.deferred,
                    ..terrain::TerrainConfig::from_env()
                },
                handles.world_declared,
            )
            .with_stamp_period(handles.stamp_period_s),
        )
        .init_resource::<DotEntities>()
        .init_resource::<RealmBoxEntities>()
        .init_resource::<DrawnSky>() // S11: which sky is on screen, and around which system
        .init_resource::<RenderEye>()
        .add_plugins(
            DefaultPlugins
                .set(timestamped_render_plugin())
                .set(try_assets::asset_plugin())
                // ★ NO SOUND AND NO GAMEPAD YET (2026-09-24, the window's heat): the audio plugin
                // kept an output stream mixing silence for the whole session and the gamepad
                // backend a run-loop thread polled every frame, for a game with neither. They come
                // back with the first sound or the first gamepad binding.
                .disable::<bevy::audio::AudioPlugin>()
                .disable::<bevy::gilrs::GilrsPlugin>()
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Voxeldust — dev client".into(),
                        resolution: measure.resolution(),
                        mode: measure.mode(),
                        window_level: if measure.on_top {
                            bevy::window::WindowLevel::AlwaysOnTop
                        } else {
                            bevy::window::WindowLevel::Normal
                        },
                        // The same switch as the headless pace: no vsync, so the frame time
                        // is the work.
                        present_mode: if unpaced() {
                            bevy::window::PresentMode::AutoNoVsync
                        } else {
                            bevy::window::PresentMode::AutoVsync
                        },
                        ..default()
                    }),
                    // First-person: start the pointer LOCKED + hidden so mouse-look gets unbounded
                    // delta and never sticks at the window edge (the AAA FPS baseline). Esc releases
                    // it (click away / close); a click re-grabs — see `cursor_grab`.
                    primary_cursor_options: Some(measure.cursor()),
                    ..default()
                }),
        )
        // egui (multipass primary context — the default; auto-creates the window's
        // PrimaryEguiContext + its EguiPrimaryContextPass schedule).
        .add_plugins(EguiPlugin::default())
        // ★ AFTER `DefaultPlugins`, and that ORDER IS LOAD-BEARING (S11). `embedded_asset!` writes into
        // `EmbeddedAssetRegistry`, which `AssetPlugin` creates — registering earlier panics at startup
        // with "resource does not exist", which is a runtime failure no compile can catch. Measured:
        // the capture client exited 101 before its listener came up.
        .add_plugins((
            // THE FRAME'S ANATOMY (D8-8): the engine's frame-time diagnostic and its render
            // diagnostics (CPU and GPU time per render pass), read onto the terrain stamp.
            bevy::diagnostic::FrameTimeDiagnosticsPlugin::default(),
            RenderDiagSwitch,
            // ★ THE WINDOW'S ORDER RECORD (the move to Bevy 0.20, UP3 items 9–10): only under `VD_ORDER_RECORD`.
            order_record::OrderRecordPlugin,
            measure::RenderMeasurePlugin(render_measure),
            StarSkyShaderPlugin,
            MaterialPlugin::<StarSkyMaterial>::default(),
            // The ground's crossfade material (slice 8 step 3).
            LadderFadeShaderPlugin,
            sky::SkyLightRefreshPlugin,
            MaterialPlugin::<GroundMaterial>::default(),
            // T1: the motion target's sentinel (a window has no capture to read it back into).
            motion_capture::MotionCapturePlugin { readback: false },
            // T2: the reconstruction (it acts only on a camera the switch marks), then the points pass.
            reconstruction::ReconstructionPlugin,
            points::PointsPlugin,
            // ★ THE EYE'S ADAPTATION (ruling B334): the meter after the reconstruction, the camera's exposure by the law.
            eye_adaptation::EyeAdaptationPlugin,
            // ★ T1: the trees' own batched pass (their only drawing, under `VD_TREES`).
            tree_pass::TreePassPlugin,
            // (T3's forward prepass retired at Bevy 0.20: the engine's prepass draws the forward phases on a deferred camera.)
            // ★ The clouds' bench (ruling B131, slice C0), under `VD_CLOUDS=1`.
            clouds::CloudsPlugin,
        ))
        // ★ B360: the far trees on the GPU (their store, their cull, their draws in the trees' pass).
        .add_plugins(far_trees::FarTreesPlugin)
        .add_systems(Startup, (setup_scene, gpu_check::gpu_recipe_self_check))
        .add_systems(
            Update,
            (
                // ★ S5 — THE RENDER FRAME IS DECIDED FIRST, then everything is placed relative to
                // it, then the depth planes are read off what was drawn. The chain IS the law: a
                // body placed against last frame's eye is a body drawn in the wrong place.
                place_camera,
                (
                    sync_world,
                    // Sync the realm spheres, then despawn the stub-world scaffolding once they exist
                    // (chained so the despawn sees the just-spawned boxes the same frame — no scaffold
                    // flash in space).
                    (sync_realm_boxes, despawn_reference_scaffold).chain(),
                    // ★ THE TERRAIN (slice 7): asks, harvests and places the chunks of every realm
                    // that stated a surface, after the boxes so it reads the same eye.
                    // ★ THE SKY (slice 8s): after the terrain listed the bodies and placed the sun,
                    // BEFORE the placement publishes the frame's stamp (the sky's row rides it).
                    (
                        relief::relief_pixel,
                        relief::contact_shadows,
                        terrain::sync_terrain,
                        sky::sync_sky,
                        sky::judge_sky_light,
                        terrain::place_chunks,
                        try_assets::place_mountains,
                        try_trees::place_trees,
                        try_grass::place_grass,
                        try_rocks::place_rocks,
                        snow_floor::snow_floor,
                        lightning::lightning,
                        terrain::read_season,
                        clouds::publish_cloud_frame,
                    )
                        .chain(),
                    // S11: the galaxy. Independent of the box/dot lanes — it re-spawns only on a
                    // crossing or a new catalogue, so it is not chained into their per-frame work.
                    sync_star_sky,
                    place_reference_scaffold,
                ),
                derive_camera_planes,
            )
                .chain(),
        )
        .add_systems(Update, (input_system, cursor_grab, close_or_say_why))
        // ★ THE FRAME CAP (the player's setting, 60 by default): the frame's last system.
        .insert_resource(FrameCap::from_env())
        .add_systems(Last, cap_frame_rate)
        // The HUD draws in the egui pass (NOT Update — the 0.39 multipass idiom).
        .add_systems(EguiPrimaryContextPass, hud_primary)
        .run()
}

/// Windowed setup: the window follow-camera + the shared world.
fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    sky_config: Res<sky::SkyConfig>,
    measure: Res<WindowMeasure>,
    render_measure: Res<measure::RenderMeasure>,
) {
    // First-person follow camera — ORIENTED each frame by `place_camera` and always AT THE RENDER
    // ORIGIN (S5's camera-relative flatten). Its near/far are rewritten every frame by
    // `derive_camera_planes` from what is actually drawn; the spawned pair is only the first
    // frame's placeholder, never a declared reach.
    let mut cam = commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection::default()),
        Transform::from_translation(Vec3::ZERO).looking_at(Vec3::NEG_Z, Vec3::Y),
        FollowCam,
        // ★ STATED, NOT INHERITED (the move to Bevy 0.20, UP3 item 6): the tone curve and the dither Bevy 0.18's
        // `Camera3d` requires — the eye's rule (B27) copies this dither.
        tone_curve(),
        DebandDither::Enabled,
        // ★ STATED (the move to Bevy 0.20): linear blending into the main texture, 0.18's only kind; 0.20's absent
        // component means the same, its `Srgb` would give an LDR target gamma blending in a `Rgba8Unorm` texture.
        CompositingSpace::Linear,
    ));
    // THE FULL-SCREEN BENCH (ruling B22 step 2): a measurement may state the samples a pixel. ★ STATED, NOT INHERITED
    // (the move to Bevy 0.20, UP3 item 5): otherwise four, Bevy 0.18's own default written down, so a newer Bevy cannot
    // change it in silence; the prepass bundle below states its own (off) after it.
    if let Some(msaa) = measure.msaa {
        tracing::info!(
            ?msaa,
            "VD_WINDOW_MSAA — the camera's samples a pixel for this run"
        );
    }
    cam.insert(measure.msaa.unwrap_or(Msaa::Sample4));
    // ★ B347's pricing (`VD_WATER_SSR=1`): the engine copies the opaque scene for its transmissive phase only on a camera that asks.
    if water_ssr_on() {
        cam.insert(bevy::pbr::ScreenSpaceTransmission::default());
    }
    // The engine reads this switch only at the camera's spawn; the sun's shadow views follow it.
    if measure.direct_draws {
        cam.insert(bevy::render::view::NoIndirectDrawing);
        tracing::info!("VD_WINDOW_DIRECT_DRAWS=1 — one plain draw per chunk for this run");
    }
    // THE TEMPORAL PATH'S T0 (`measure`): the engine's depth and motion prepass, MSAA off — after
    // the MSAA switch, so the prepass's own sampling wins.
    if let Some(prepass) = render_measure.prepass_bundle() {
        cam.insert(prepass);
    }
    if let Some(motion) = render_measure.motion_prepass() {
        cam.insert(motion);
    }
    if let Some(deferred) = render_measure.deferred_prepass() {
        cam.insert(deferred);
    }
    if let Some(reconstruction) = render_measure.reconstruction_bundle() {
        cam.insert(reconstruction);
    }
    // ★ BLOOM IS OFF, AND ONE ENV VAR AWAY (owner, 2026-08-29: "skip bloom, but keep the possibility
    // to quickly enable for a test").
    //
    // The glow belongs in the SPRITE, not in a post-process: the two most astronomy-accurate
    // renderers ship without bloom, and a star's halo is a property of the eye rather than of the
    // camera. Bloom also spreads light from everything else in frame, which at a quarter of a million
    // point sources is a picture-wide wash rather than a per-star glow.
    //
    // But it is a LOOK decision, and a look decision is judged by looking. `VD_STAR_BLOOM=1` turns it
    // on for a run, alongside the HDR pass it needs — no rebuild, no code change, and off again by
    // unsetting it.
    if std::env::var("VD_STAR_BLOOM").is_ok_and(|v| v == "1") {
        cam.insert((bevy::post_process::bloom::Bloom::NATURAL, bevy::camera::Hdr));
        tracing::info!("VD_STAR_BLOOM=1 — bloom and HDR enabled for this run");
    }
    // ★ THE SKY NEEDS HDR (slice 8s, design §4.8): the atmosphere component requires it, and the
    // picture's brightness range is the sky's. Bloom with it, judged on the pictures (ask 3). The
    // engine's default grey ambient is a magic light: with the sky on, the dome lights the shadows.
    if sky_config.enabled {
        // ★ THE EDGE (owner's look, 2026-09-19): upstream's sky pass read ONE depth sample a
        // pixel and wrote one colour, so the multisampled terrain edge flattened into a stair —
        // MEASURED on the ground stand's horizon (no crossing pixel blended) and the far stand's
        // limb. SMAA in its place blended a third of the columns; the cure is in the vendored
        // pass itself, which now composites PER SAMPLE (`vendor/bevy_pbr/PATCH.md`), so the
        // engine's multisampling is the anti-alias again, as before the sky.
        cam.insert(bevy::camera::Hdr);
        // The bloom stays on unless the full-screen bench prices it by its absence.
        if measure.bloom {
            cam.insert(bevy::post_process::bloom::Bloom::NATURAL);
        } else {
            tracing::info!("VD_WINDOW_BLOOM=0 — no bloom for this run (the sky keeps its HDR)");
        }
        commands.insert_resource(bevy::light::GlobalAmbientLight::NONE);
    }
    setup_world(&mut commands, &mut meshes, &mut materials);
}

// (the windowed camera above; the shared world below — capture's offscreen camera lives
// in `run_capture` and reuses `setup_world`.)

/// The stub world's one key light, so the terrain's sun can retire it.
#[derive(Component)]
pub(crate) struct KeyLight;

/// Marker for the empty-stub-world reference scaffolding (the ground plate + the landmark pillars) — a
/// P1.5 MOTION reference, despawned by [`despawn_reference_scaffold`] the moment real realm content loads.
/// Carries its WORLD ANCHOR so [`place_reference_scaffold`] can re-express it in the render frame each
/// frame (S5): the camera is the origin now, so a fixture pinned at the composed origin has to move.
#[derive(Component)]
struct ReferenceScaffold(DVec3);

/// Despawn the reference scaffolding ONCE real realm content (any [`RealmBox`]) is present. The visual
/// universe — and the eventual game — ALWAYS has realm spheres, so the ground/pillars belong ONLY to the
/// empty P1.5 stub world (`render_smoke`, launched with NO `--realm-boxes`), never the SPACE view. Seamless:
/// they vanish as the boot realm scene loads. Registered in BOTH schedules: the capture path used to keep
/// them under a stale justification ("render_boxes_smoke checks the box, not these") — in fact the slab sat
/// at the origin of every realm-scene capture, inside every projected rectangle the pixel gates counted, so
/// the gates could pass with no realm box drawn at all (batch review). `render_smoke`'s empty-world content
/// floor is untouched: with no realm content this is a no-op.
fn place_reference_scaffold(
    render_eye: Res<RenderEye>,
    mut scaffold: Query<(&ReferenceScaffold, &mut Transform)>,
) {
    for (anchor, mut transform) in &mut scaffold {
        transform.translation =
            vd_client_harness::camera::eye_relative(anchor.0, render_eye.eye).as_vec3();
    }
}

/// Everything the picture actually draws, in the render frame — the dots, the realm bodies and the
/// stub scaffolding. Named once so the system signature and the reader agree on it.
type DrawnQuery<'w, 's> = Query<
    'w,
    's,
    &'static Transform,
    Or<(With<Dot>, With<RealmBoxMarker>, With<ReferenceScaffold>)>,
>;

/// ★ S5 — THE DERIVED DEPTH PLANES (D-LOOK-3). Read the near/far pair off WHAT WAS JUST DRAWN and
/// write it onto the camera, every frame. Runs last: every drawn transform is already in the render
/// frame, so a translation's own LENGTH is the view distance and its scale is the world radius (all
/// drawn meshes are UNIT geometry placed by scale — `to_render_prims`, the point sprite, the dot).
///
/// The law and its derivation live in `vd_client_harness::camera::depth_planes`; this is glue.
fn derive_camera_planes(
    render_eye: Res<RenderEye>,
    drawn: DrawnQuery,
    mut cam: Query<&mut Projection, With<FollowCam>>,
    mut frame: Local<u32>,
) {
    let Some((fov_y, viewport_h)) = render_eye.view else {
        return;
    };
    let subjects: Vec<(f64, f64)> = drawn
        .iter()
        .map(|t| {
            (
                f64::from(t.translation.length()),
                f64::from(t.scale.max_element()),
            )
        })
        .collect();
    let planes = vd_client_harness::camera::depth_planes(&subjects, fov_y, viewport_h);
    if let Some(mut projection) = cam.iter_mut().next()
        && let Projection::Perspective(p) = &mut *projection
    {
        p.near = planes.near as f32;
        p.far = planes.far as f32;
    }
    *frame += 1;
    if frame.is_multiple_of(terrain::DIAG_EVERY) {
        tracing::debug!(
            near = planes.near,
            far = planes.far,
            ?subjects,
            "terrain diag: planes"
        );
    }
}

fn despawn_reference_scaffold(
    boxes: Res<RealmBoxEntities>,
    scaffold: Query<Entity, With<ReferenceScaffold>>,
    mut commands: Commands,
) {
    if boxes.0.is_empty() {
        return;
    }
    for entity in &scaffold {
        commands.entity(entity).despawn();
    }
}

/// Spawn the key light, reference scene (ground + landmark pillars), and the shared dot
/// assets — identical for the windowed and capture cameras (DRY: one world, two views).
fn setup_world(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    // A single key light (dots are also emissive, so they read even unlit). Retired by the terrain's
    // sun the moment a star lights a drawn ground (`terrain::sync_terrain`).
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_xyz(30.0, 60.0, 20.0).looking_at(Vec3::ZERO, Vec3::Y),
        KeyLight,
    ));

    // Reference ground plate (a thin slab — motion reference for the empty stub world). Tagged
    // `ReferenceScaffold`: despawned the moment real realm content loads (never in the space view).
    commands.spawn((
        bevy::light::NotShadowCaster,
        Mesh3d(meshes.add(Cuboid::new(GROUND_HALF * 2.0, 0.2, GROUND_HALF * 2.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.06, 0.08, 0.11),
            perceptual_roughness: 1.0,
            ..default()
        })),
        Transform::from_xyz(0.0, -0.1, 0.0),
        ReferenceScaffold(DVec3::new(0.0, -0.1, 0.0)),
    ));
    // Landmark pillars in a ring — distinct colors give parallax as the player walks (stub-world only).
    let pillar = meshes.add(Cuboid::new(1.0, LANDMARK_HEIGHT, 1.0));
    for (i, color) in LANDMARK_COLORS.iter().enumerate() {
        let angle = i as f32 / LANDMARK_COLORS.len() as f32 * std::f32::consts::TAU;
        commands.spawn((
            bevy::light::NotShadowCaster,
            Mesh3d(pillar.clone()),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: *color,
                ..default()
            })),
            Transform::from_xyz(
                LANDMARK_RING_RADIUS * angle.cos(),
                LANDMARK_HEIGHT * 0.5,
                LANDMARK_RING_RADIUS * angle.sin(),
            ),
            ReferenceScaffold(DVec3::new(
                f64::from(LANDMARK_RING_RADIUS * angle.cos()),
                f64::from(LANDMARK_HEIGHT * 0.5),
                f64::from(LANDMARK_RING_RADIUS * angle.sin()),
            )),
        ));
    }

    // Shared dot assets (built once, reused per spawned dot).
    commands.insert_resource(DotAssets {
        // A UNIT sphere, scaled to the dot's WORLD RADIUS by `sync_world` — the same shape every
        // other drawn mesh has (`to_render_prims`, the point sprite). One convention: a drawn
        // entity's transform SCALE is its world radius, which is what lets `derive_camera_planes`
        // read the picture's own extents straight off the transforms it just wrote.
        mesh: meshes.add(Sphere::new(1.0)),
        own: materials.add(StandardMaterial {
            base_color: Color::srgb(0.2, 0.9, 1.0),
            emissive: LinearRgba::rgb(0.0, 0.6, 0.8),
            ..default()
        }),
        other: materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.8, 0.35),
            emissive: LinearRgba::rgb(0.12, 0.10, 0.0),
            ..default()
        }),
    });
    // The SHARED marker point-sprite assets (window lane Slice D): one unit vertex buffer + one
    // unlit emissive material per spectral class. `unlit` so a point of light reads at its stated
    // colour regardless of where the key light is — a star is not lit, it emits — which also makes
    // the pixel gates' local probes deterministic.
    commands.insert_resource(MarkerAssets {
        mesh: meshes.add(mesh_from_vertices(&point_sprite_vertices())),
        class: MARKER_CLASS_SRGB
            .iter()
            .map(|&[r, g, b]| {
                materials.add(StandardMaterial {
                    base_color: Color::srgb(r, g, b),
                    emissive: LinearRgba::rgb(r, g, b),
                    unlit: true,
                    ..default()
                })
            })
            .collect(),
    });
    // The stats HUD is drawn each frame by `hud_primary` via egui (no entity to spawn).
}

/// Keyboard → held movement (resent only on change; latest-wins on the wire); mouse →
/// the LOCAL camera turn (immediate) AND a `Look` delta to the server. Both ride the
/// shared mailbox — byte-identical to a `vdctl` injection.
fn input_system(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mouse: Res<AccumulatedMouseMotion>,
    net: Res<Net>,
    mut camera: ResMut<CameraState>,
) {
    // ★ THE VIEW AND THE BODY ARE ONE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18). A look that the server did
    // not hear goes to it again ([`FollowCamera::take_word`]): the view looks there already. And a tool's look turned the body,
    // so it turns the view too.
    if let Some(word) = camera.cam.take_word() {
        net.says_the_look(word);
    }
    let of_a_tool = net.takes_the_tools_looks();
    if of_a_tool != [0.0; 2] {
        camera.cam.apply_look(of_a_tool[0], of_a_tool[1]);
    }
    // ★ THE VIEW KEY SWITCHES THE MODE (D-MOVE-2, owner 2026-09-01). It is a MODE and not a distance
    // because more than the eye changes between them: in the chair you see a cockpit and you ARE the
    // pilot; outside you see the hull, the pilot is not drawn, and the instruments belong around the
    // ship rather than in front of your face.
    //
    // **THE PLAYER CHOOSES, so nothing here asks what kind of realm holds them.** Switching
    // automatically when the player's frame was a ship's would be a KIND TEST — wrong here for the
    // same reason it is wrong everywhere else: a station with engines, or anything else somebody
    // builds later, would need adding to a list. A key needs no list.
    if keys.just_pressed(KeyCode::KeyV) {
        camera.mode = match camera.mode {
            CameraMode::FirstPerson => CameraMode::ThirdPerson {
                distance_m: CHASE_START_M,
            },
            CameraMode::ThirdPerson { .. } => CameraMode::FirstPerson,
        };
        tracing::info!(mode = ?camera.mode, "view switched");
        net.camera_mode.store(camera.mode.code(), Ordering::Relaxed);
    }
    // THROWAWAY: `\` swaps the throttle between its two ladders — normal for a star system, warp for
    // the run between stars (owner, 2026-09-02). The tier is kept; only what it means changes. ★ `X` swapped it before
    // the step 1 plan's §3.27; the ladder is a pilot's test tool until a hull has its own controls (PH30 item 3).
    if keys.just_pressed(KeyCode::Backslash) {
        camera.throttle_mode = camera.throttle_mode.toggled();
        tracing::info!(mode = ?camera.throttle_mode, tier = camera.throttle_tier, "throttle mode");
    }
    // ★ THE SUIT'S SWITCH (PH27, PH28; the track's decision under PH30, the step 1 plan's §3.27 items 3–4): `X` flips the
    // switch bit, the parity of its presses. Every datagram carries the bit, and the shard turns the suit's switch over
    // when it changes. A press whose action the channel refuses is dropped whole, so the window's parity and the wire's
    // stay one.
    if keys.just_pressed(KeyCode::KeyX) {
        let next = !camera.suit_switch;
        match input_map::action(vd_core::controls::SUIT_SWITCH_INDEX, next) {
            Some(action) if net.input.try_send(action).is_ok() => {
                camera.suit_switch = next;
                tracing::info!(parity = next, "the suit's switch pressed");
            }
            _ => {
                net.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    if keys.just_pressed(KeyCode::KeyL) {
        camera.locked = !camera.locked;
        if camera.locked {
            // ★ LOCK = FACE THE NOSE (owner, 2026-09-02). The push follows the pilot's facing, so a
            // locked view along the nose must be a FACING along the nose, or the hull would fly where
            // the pilot last looked rather than where the locked eye looks. The one look that turns
            // the view onto the realm's own forward is sent — input, like any look — and
            // the local camera goes there at once. While locked the mouse sends nothing, so the
            // facing and the eye stay together. (Since F8-16a the look is the view's own, as each look of the mouse: the
            // delivered facing is older than the looks that are on their way still.)
            let to_nose = camera.cam.look_toward(DVec3::NEG_Z);
            camera.cam.apply_look(to_nose[0], to_nose[1]);
            net.says_the_look(to_nose.map(|angle| angle as f32));
        }
        tracing::info!(
            locked = camera.locked,
            "camera lock: locked = the pilot faces the nose and the eye holds the realm's own axes"
        );
    }
    // THROWAWAY (test instrument): `]` raises the throttle tier, `[` lowers it. The tier is announced
    // in the log because there is no HUD yet to show it.
    let raised = u8::from(keys.just_pressed(KeyCode::BracketRight));
    let lowered = u8::from(keys.just_pressed(KeyCode::BracketLeft));
    let tier = (camera.throttle_tier + raised)
        .min(input_map::THROTTLE_TIERS)
        .saturating_sub(lowered);
    if tier != camera.throttle_tier {
        camera.throttle_tier = tier;
        tracing::info!(tier, of = input_map::THROTTLE_TIERS, "throttle");
    }

    let mut movement = MovementKeys {
        forward: keys.pressed(KeyCode::KeyW),
        back: keys.pressed(KeyCode::KeyS),
        left: keys.pressed(KeyCode::KeyA),
        right: keys.pressed(KeyCode::KeyD),
        up: keys.pressed(KeyCode::Space),
        down: keys.pressed(KeyCode::ControlLeft),
        throttle: 0.0,
    };
    // Ease the COMMANDED magnitude toward the tier while a key is held, and toward zero when none is —
    // so the ship gathers way and loses it instead of starting and stopping dead. `held` is derived from
    // the keys we just read, so the ramp cannot disagree with what is pressed.
    let held = movement.axes().iter().any(|a| *a != 0.0)
        || movement.forward
        || movement.back
        || movement.left
        || movement.right
        || movement.up
        || movement.down;
    let target =
        f32::from(held) * input_map::throttle_magnitude(camera.throttle_mode, camera.throttle_tier);
    let alpha = 1.0 - (-time.delta_secs() / input_map::THROTTLE_EASE_TAU_S).exp();
    camera.throttle_now += (target - camera.throttle_now) * alpha;
    // Snap the last sliver so a release reaches a true standstill rather than creeping forever.
    let settled = camera.throttle_now < 1.0e-3 && target == 0.0;
    camera.throttle_now *= f32::from(!settled);
    movement.throttle = camera.throttle_now;

    // The eased magnitude changes every frame, so resend whenever the wire value moved at all.
    if movement != camera.last_movement {
        if net.input.try_send(movement.move_action()).is_err() {
            net.dropped.fetch_add(1, Ordering::Relaxed);
        }
        camera.last_movement = movement;
    }

    // THROWAWAY (the temporary control seam, owner 2026-09-02): `E` raises the nose of a realm that
    // flies on a stick and `Q` lowers it. They ride the wire as two action bits; the shard binds the
    // bits (see `vd_core::controls`). A release is sent after a press so a key that went down and up
    // inside one frame ends CLEAR — a bit left set would hold the nose up until the next press.
    // ★ `Shift` is the stick's boost (the physics track's S1.6): the legs run, a firing suit boosts; the same press and
    // release edges, so a key that went down and up inside one frame ends clear.
    for (key, index) in [
        (KeyCode::KeyQ, vd_core::controls::PILOT_PITCH_DOWN_INDEX),
        (KeyCode::KeyE, vd_core::controls::PILOT_PITCH_UP_INDEX),
        (KeyCode::ShiftLeft, vd_core::controls::BOOST_INDEX),
    ] {
        for pressed in [true, false] {
            let edge = if pressed {
                keys.just_pressed(key)
            } else {
                keys.just_released(key)
            };
            if edge
                && let Some(action) = input_map::action(index, pressed)
                && net.input.try_send(action).is_err()
            {
                net.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let delta = mouse.delta;
    if delta != Vec2::ZERO {
        // The ONE shared mapping (pixels → look delta); the camera and the server apply
        // the SAME values, so the local view and the delivered orient agree. On a hull the shard
        // reads NO turn from the look (owner, 2026-09-02): the mouse is the pilot's own eyes.
        // Locked: the mouse sends NOTHING and turns nothing — the facing stays on the nose and the
        // eye with it (see the `L` key above). Unlocked: the look turns the body on the server and
        // the local camera at once, the same values, so the view and the delivered facing agree.
        if !camera.locked
            && let InputAction::Look(look) = mouse_look(delta.x, delta.y)
        {
            camera
                .cam
                .apply_look(f64::from(look[0]), f64::from(look[1]));
            net.says_the_look(look);
        }
    }
}

/// First-person pointer discipline (windowed only): Esc RELEASES the cursor (so the human
/// can click away or close the window) and a left-click RE-GRABS it (locked + hidden). The
/// window starts locked (set in `WindowPlugin`), so mouse-look has unbounded delta from the
/// first frame and never sticks at the window edge. `Single` silently skips the system if the
/// window is gone (shutdown) — no panic. A session that ended lets the cursor go for good, so the player can close
/// the window ([`close_or_say_why`]).
fn cursor_grab(
    net: Res<Net>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    cursor: Single<&mut CursorOptions, With<PrimaryWindow>>,
    measure: Res<WindowMeasure>,
) {
    if measure.free_cursor {
        return;
    }
    let mut cursor = cursor.into_inner();
    if !net.core_runs() | keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    } else if buttons.just_pressed(MouseButton::Left) {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
}

/// ★ S5 — THE ONE CAMERA DECISION (D-LOOK-3), taken BEFORE anything is placed.
///
/// Places the follow camera and publishes the frame's [`RenderEye`]. Two things changed here and
/// both were measured defects:
///
/// 1. The camera now sits at the RENDER ORIGIN carrying only a rotation, and that rotation is
///    built in `f64` by `vd_client_harness::camera::look_rotation`. Bevy's `looking_at` subtracts
///    `target - translation` in `f32`; at a `1e8`–`1e15` m eye a one-metre-ahead target rounds to
///    the eye itself, the direction comes out ZERO and `look_to` falls back to `Dir3::NEG_Z` — the
///    camera faced world `-Z` regardless of the pilot, which is exactly why correctly-composed
///    subjects came back as EMPTY readback rectangles.
/// 2. The eye is decided BEFORE the dots and bodies are placed, so the apparent-size floor and the
///    eye-relative flatten both read THIS frame's eye instead of last frame's (the old O(0.1%)
///    scale skew is gone with the ordering, not absorbed by a tolerance).
fn place_camera(
    net: Res<Net>,
    mut camera: ResMut<CameraState>,
    view: Res<CaptureView>,
    mut eye: ResMut<RenderEye>,
    drawn: Res<DrawnSky>,
    mut cam: Query<(&mut Transform, &Camera, &Projection), With<FollowCam>>,
) {
    let Some((mut transform, cam_props, projection)) = cam.iter_mut().next() else {
        return; // no camera yet (the first frame)
    };
    eye.view = Some(camera_view(cam_props, projection));

    let now_s = net.started_at.elapsed().as_secs_f64();
    let snap = net.snapshot.load();
    eye.moment = Some((now_s, Arc::clone(&snap)));
    let own = snap.own_entity();
    let rendered = snap.rendered(now_s);
    let Some((_, _, own_pose)) = rendered.iter().find(|(id, _, _)| Some(*id) == own) else {
        return; // no delivered avatar yet — nothing to stand at
    };
    let own_world = snap.world_pos(own_pose);
    // ★ A SCENE SWAP RE-EXPRESSES THE VIEW (owner, 2026-09-02). The local yaw and pitch are numbers
    // in the frame the picture is drawn in; when that frame changes they mean another direction. So the camera's look is
    // turned once, at the swap, by the turn between the two realms, and the mouse continues from there. A walker who
    // steps into a hull that has turned keeps looking where they looked. ★ AMENDED BY F8-16a (ruling PH83; the step 1
    // plan's §3.124 item 3b, rule 14; `FollowCamera::follow`): before, the look was the delivered
    // facing, which is older than the picture and without the looks that are still on their way. And the look goes over
    // with the player's BODY, some ticks before the picture does.
    //
    // ★ THE UP, AND THE FIRST PICTURE'S LOOK, ARE THE DELIVERED FACING'S (2026-09-14, the boarding measurement): so a
    // destination shard that stores an arriving pose without deriving the look's angle pair from it hands the camera
    // the frame's default heading — `Dot::adopt_pose` in `vd-sim` is where that rule now lives. The reading
    // itself is NOT second-guessed here: the client renders what it is told.
    let picture = snap.drawn(now_s);
    let origin = picture.origin();
    // ★ THE CAMERA REFUSES A POSE STATED IN ANOTHER REALM (2026-09-15; the rule itself is
    // `vd_client::ladder_view::camera_stand`, beside the descent's own refusal). The own pose and
    // the picture's origin ride two lanes with two clocks: at a boarding the pose read the HULL
    // while the window still composed the PLANET's picture, and flattening it anyway put the eye
    // at the planet's centre, six thousand kilometres under the ground the pilot stands on. ★ Since F8-16a the client's
    // `Pictures` change the figure, the bodies and the stars in one frame, so this refusal is an instrument only.
    //
    // The swap is taken on an agreeing frame ONLY, which is also how the delivered FACING the swap
    // adopts is guaranteed to be a statement in the new origin's own frame — a facing read from a
    // refused pose is a direction in another realm.
    let stated = own_pose.frame.realm();
    let at_home = vd_client::ladder_view::pose_at_home(stated, origin);
    // ★ THE UP IS THE SERVER'S (ruling V11; 2026-09-20, the owner: "axes on any move of the
    // occupant are always broken"): the camera turned about the frame's +Y while the body
    // turns about the up it was BORN with — the delivered facing's own +Y (`Dot::adopt_pose`,
    // `session.rs`), which on a planet is the radial the stand states — so on any stand whose
    // radial was not +Y the mouse turned the eye about one axis and the body about another,
    // and W went where the body faced, not where the eye looked. The camera now takes the
    // same up and the look's angle pair in that up's frame, the server's own decomposition. ★ AMENDED BY F8-16a (the step 1
    // plan's §3.124 item 3b, rule 18): the facing's own +Y leans forward by as much as the player looks down, so the camera
    // reads the up off the turns of the body's looks, and the server hears again what it did not hear of them.
    let seen = if at_home {
        camera.cam.follow(&picture)
    } else {
        camera.cam
    };
    if at_home && origin != camera.last_origin {
        let from = camera.last_origin;
        let (yaw, pitch) = (camera.cam.yaw, camera.cam.pitch);
        camera.last_origin = origin;
        // ★ THE BOARDING INSTRUMENT (2026-09-14): what the NEW scene held at the swap. The
        // terrain forgets a realm's ladder the moment that realm's row is absent, so the one
        // number that decides whether a boarding costs the whole band is whether the realm the
        // pilot LEFT — the planet — still has a row in the level that carried the new origin.
        let rows = picture.level().len() as u64;
        let prev_origin_row = from.is_some_and(|p| picture.level().get(p).is_some());
        eye.swaps += 1;
        eye.swap = Some(vd_devproto::DevSceneSwap {
            yaw,
            pitch,
            from: from.map(|r| format!("{r:?}")),
            to: origin.map(|r| format!("{r:?}")),
            rows,
            prev_origin_row,
            own_frame: format!("{:?}", own_pose.frame),
        });
        tracing::info!(
            ?origin,
            ?from,
            yaw,
            pitch,
            rows,
            prev_origin_row,
            own_frame = ?own_pose.frame,
            swaps = eye.swaps,
            "scene swap: the look goes on in the new realm's frame"
        );
    }
    // PILOT VIEW (the headless acceptance): the avatar's eye along its SERVER-DELIVERED facing,
    // through the ONE Tier-A expression the pixel gates reconstruct the camera from — so an
    // injected `LookAt` turns the avatar and the agent's eyes together. Otherwise: the LOCAL
    // first-person basis, so mouse-look turns the view immediately.
    let (eye_pos, direction, up) = if view.pilot {
        let cam = vd_client_harness::camera::pilot_capture_camera(
            own_world,
            own_pose.orient,
            capture_grid().x as usize,
            capture_grid().y as usize,
        );
        (cam.eye, cam.target - cam.eye, cam.up)
    } else if camera.locked {
        // ★ LOCKED TO THE REALM (owner, 2026-09-02): the picture is drawn in the origin realm's own
        // frame, so its forward is a constant −Z and its up +Y here. First person: the eye at the
        // avatar, looking along the nose. Third person: the eye behind the tail and lifted, looking
        // the same way, so the hull sits ahead of the eye and the sky turns around both.
        let (back_m, lift_m) = camera.mode.chase();
        (
            own_world + DVec3::new(0.0, lift_m, back_m),
            DVec3::NEG_Z,
            DVec3::Y,
        )
    } else {
        // ★ THIRD PERSON WHEN A CHASE DISTANCE IS SET (D-MOVE-2). Zero — the default — returns
        // exactly the first-person eye, so the walking view and every pixel gate on it are unchanged.
        //
        // A pilot needs this and a walker does not: from inside a hull you cannot see the hull, and a
        // pilot must see which way the nose points to fly at all.
        let (back_m, lift_m) = camera.mode.chase();
        let e = seen.chase_eye(own_world, back_m, lift_m);
        (e, seen.forward(), seen.up)
    };
    // ★ THE EYE ON THE LATTICE (slice S4). The camera's own offset from the avatar is a SMALL local
    // displacement — a few metres — so carrying it as a lattice step is exact at any magnitude, unlike
    // the flattened `eye` above, which is a distance from the frame origin and rounds with it.
    let delivered = vd_client::ladder_view::EyeStand {
        eye: eye_pos,
        lattice: vd_core::pose::LatticePos::at(own_pose.cell, own_pose.pos)
            .translated(eye_pos - own_world, own_pose.tier),
        tier: own_pose.tier,
        direction,
        up,
    };
    // ★ THE EYE PROBE (2026-09-22, the on-foot ground): once a second, every reading the stand is
    // built from, so a wrong stand names the reading that made it.
    static EYE_PROBE_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if eye.swaps > 0
        && EYE_PROBE_FRAMES
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(60)
    {
        tracing::info!(
            cell = ?own_pose.cell,
            pos = ?own_pose.pos,
            tier = ?own_pose.tier,
            frame = ?own_pose.frame,
            own_world = ?own_world,
            eye_pos = ?eye_pos,
            up = ?up,
            stand_cell = ?delivered.lattice.cell(),
            stand_offset = ?delivered.lattice.offset(),
            "EYE PROBE"
        );
    }
    // THE DECISION AND ITS INSTRUMENT, both in Tier-A: this pose's stand, or the one the camera
    // last placed; and how far the eye moved against how far the pilot was delivered.
    let stand = eye.track.place(stated, origin, delivered);
    eye.eye = stand.eye;
    eye.eye_lattice = Some((stand.lattice, stand.tier));
    *transform = camera_transform(stand.direction, stand.up);
    // ★ THE STAR PROBE (2026-09-06): where THIS camera and THIS projection put the brightest stars
    // of the cloud on screen, published for the dev state. The cloud's placement is the same
    // `sky_cloud_transform` the sky system applies; the projection is Bevy's own for this camera.
    if let Some((_, reference)) = drawn.shown
        && let Some(anchor) = snap.sky_anchor_now(now_s)
    {
        let (translation, rotation) =
            vd_client::render_snapshot::sky_cloud_transform(reference, &anchor, stand.eye);
        let camera_global = bevy::transform::components::GlobalTransform::from(*transform);
        let probe: Vec<vd_devproto::DevStarProbe> = drawn
            .probe
            .iter()
            .filter_map(|(realm, local, amplitude)| {
                let world = (rotation * *local + translation).as_vec3();
                let on_screen = cam_props.world_to_viewport(&camera_global, world).ok()?;
                Some(vd_devproto::DevStarProbe {
                    realm: realm.clone(),
                    x: f64::from(on_screen.x),
                    y: f64::from(on_screen.y),
                    amplitude: *amplitude,
                })
            })
            .collect();
        *net.star_probe
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = probe;
    }
}

/// The camera's Bevy transform in the RENDER FRAME: at the origin, carrying the `f64`-built
/// rotation. The one place the S5 flatten's camera half is expressed.
fn camera_transform(direction: DVec3, up: DVec3) -> Transform {
    Transform::from_translation(Vec3::ZERO)
        .with_rotation(vd_client_harness::camera::look_rotation(direction, up).as_quat())
}

/// The camera facts every apparent-size and near-plane derivation needs: `(vertical fov, viewport
/// rows)`. Read once per frame by [`place_camera`] into [`RenderEye`].
fn camera_view(camera: &Camera, projection: &Projection) -> (f64, f64) {
    let fov_y = match projection {
        Projection::Perspective(p) => f64::from(p.fov),
        // Non-perspective projections do not occur here (both cameras declare Perspective);
        // fall back to the declared default rather than a magic number.
        _ => f64::from(PerspectiveProjection::default().fov),
    };
    let viewport_h = camera
        .physical_viewport_size()
        .map_or(f64::from(capture_grid().y), |s| f64::from(s.y));
    (fov_y, viewport_h)
}

/// Sync the dot entities to the delivered+interpolated snapshot (spawn/move/despawn), placed in the
/// RENDER FRAME (eye-relative — see [`RenderEye`]).
#[allow(clippy::too_many_arguments)]
fn sync_world(
    render_eye: Res<RenderEye>,
    assets: Res<DotAssets>,
    mut dots: ResMut<DotEntities>,
    mut commands: Commands,
    mut dot_tf: Query<&mut Transform, With<Dot>>,
) {
    // THE FRAME'S MOMENT: the snapshot and the instant the camera was placed from (see
    // `sync_realm_boxes`), never a second load.
    let Some((now_s, snap)) = render_eye.moment.clone() else {
        return; // no camera yet: nothing is placed relative to an eye
    };
    let own = snap.own_entity();
    let rendered = snap.rendered(now_s);

    // THE MARKER FLOOR context (the VU marker phase; batch review): a 0.5 m dot at a scene-fitted
    // camera's ~780 m eye subtends well under a pixel, so whether it rasterized AT ALL was sampling
    // luck — no pixel gate could be dot-sensitive, and a distant player was invisible in the window
    // too. Each dot is scaled so its apparent radius never falls below the shared
    // `DOT_MIN_APPARENT_RADIUS_PX` floor (`marker_world_radius` — the SAME derivation the gates
    // size their rectangles from). S5: the eye is THIS frame's (`place_camera` ran first), so the
    // old last-frame scale skew is gone. First-person (windowed) the own dot sits at the eye ⇒ the
    // base radius stands, byte-identical to the unscaled marker.
    let marker_scale = |rel: DVec3| -> Vec3 {
        let radius_m = match render_eye.view {
            Some((fov_y, viewport_h)) => vd_client_harness::camera::marker_world_radius(
                f64::from(DOT_RADIUS),
                rel.length(),
                fov_y,
                viewport_h,
            ),
            // No camera yet (the first frame): the base radius.
            None => f64::from(DOT_RADIUS),
        };
        Vec3::splat(radius_m as f32)
    };

    let mut seen: BTreeSet<EntityId> = BTreeSet::new();
    for (id, _sub, pose) in &rendered {
        seen.insert(*id);
        let world = snap.world_pos(pose); // a passthrough: the server ships pin-space positions
        // ★ SLICE S4 — REDUCE AGAINST THE EYE ON THE LATTICE, then flatten once. Flattening both
        // halves first made each round independently, and at the star placement radius that is a
        // quarter of a metre EACH — so two ships flying in convoy drew a wrong separation that
        // flickered as they moved. `None` only before the first delivered avatar, where the flattened
        // path is all there is and nothing is being compared to anything yet.
        // ★ THE CAMERA-RELATIVE FLATTEN: subtract the eye in f64, narrow to f32 once.
        let rel = match render_eye.eye_lattice {
            Some((eye, tier)) => vd_client_harness::camera::eye_relative_lattice(
                vd_core::pose::LatticePos::at(pose.cell, pose.pos),
                eye,
                tier,
            ),
            None => vd_client_harness::camera::eye_relative(world, render_eye.eye),
        };
        match dots.0.get(id) {
            // Existing dot: move it (available from the frame after it was spawned).
            Some(&entity) => {
                if let Ok(mut transform) = dot_tf.get_mut(entity) {
                    transform.translation = rel.as_vec3();
                    transform.scale = marker_scale(rel);
                }
            }
            // New dot: spawn it with the right material (own highlighted).
            None => {
                let material = if Some(*id) == own {
                    assets.own.clone()
                } else {
                    assets.other.clone()
                };
                let entity = commands
                    .spawn((
                        Mesh3d(assets.mesh.clone()),
                        MeshMaterial3d(material),
                        Transform::from_translation(rel.as_vec3()).with_scale(marker_scale(rel)),
                        bevy::light::NotShadowCaster,
                        Dot,
                    ))
                    .id();
                dots.0.insert(*id, entity);
            }
        }
    }
    // Despawn dots that are no longer delivered.
    dots.0.retain(|id, entity| {
        if seen.contains(id) {
            true
        } else {
            commands.entity(*entity).despawn();
            false
        }
    });
}

/// ★ THE STAR SKY (S11; owner ruling 2026-09-02 R1): ONE point cloud for the whole catalogue,
/// uploaded once and PLACED every frame by the sky anchor — never rebuilt for a crossing.
///
/// Per frame, in order: the material's camera uniforms are refreshed (the size floor is in pixels
/// and the camera can change); with no whole sky held or no anchor stated yet, nothing is drawn and
/// the drawn count says zero; otherwise the cloud is built if the catalogue changed (or, once per
/// galaxy-to-galaxy journey, if the placement has drifted past the single-precision bound — see
/// `sky_rebase_due`), and its transform is set from the anchor and the eye.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
fn sync_star_sky(
    net: Res<Net>,
    eye: Res<RenderEye>,
    mut drawn: ResMut<DrawnSky>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StarSkyMaterial>>,
    // ★ THE PICTURE'S CAMERA, BY NAME (2026-09-18). `Single` over every camera matched TWO once the
    // probe camera arrived (slice 8p) — and a `Single` that matches two SKIPS THE SYSTEM, silently:
    // the star cloud was never built in a capture client from that day on, and the star gate read
    // "held and never drawn" without a line to say why (the instrument below now says). The probe
    // camera is not the picture; the cloud reads the picture's own camera.
    camera: Single<(&Camera, &Projection), With<FollowCam>>,
    mut clouds: Query<(&mut Transform, Option<&mut points::PointsCloud>), With<StarPointMarker>>,
    mut commands: Commands,
    render_measure: Res<measure::RenderMeasure>,
    // The brightest luminous row's luminosity and distance (the sun the terrain placed), for the stars by day.
    terrain: Option<Res<terrain::Terrain>>,
) {
    // THE TEMPORAL PATH'S T0 (`measure`, `VD_STARS=0`): no star cloud is built — M-4 prices it, and
    // the picture census wants no star on its sky.
    if !render_measure.stars {
        return;
    }
    // THE UNIFORMS ARE REFRESHED EVERY FRAME, because the size floor is measured in PIXELS and the
    // camera can change: a window resize moves `viewport_h_px`, and the projection owns the field of
    // view. The star DATA is not touched here — only these four numbers.
    let (cam, projection) = *camera;
    let (fov_y, viewport_h_px) = camera_view(cam, projection);
    // ★ THE SKY'S DEPTH COMES FROM THE CAMERA'S OWN FAR PLANE, never a constant. `derive_camera_planes`
    // sets that plane from the LOCAL scene every frame, so a literal here would be beyond it on one
    // scene and inside it on another — and a star beyond the far plane is silently clipped, which is
    // the black sky nobody can explain. The margin keeps the cloud strictly inside.
    let far_m = match projection {
        Projection::Perspective(p) => f64::from(p.far),
        _ => f64::from(DEFAULT_SKY_FAR_M),
    };
    let tuning = vd_client::realm_scene::StarTuning::default();
    // ★ THE STARS BY DAY (ruling B253): the eye's point threshold reads the true light behind each star; the picture's
    // values become cd/m² through the true sun's illuminance (see `StarSkyParams::sky_cd_m2_per_value`).
    let ricco = vd_client::eye_law::RICCO_COEFFICIENTS;
    let sky_cd_m2_per_value = terrain
        .as_ref()
        .and_then(|t| t.sun_star)
        .map_or(0.0, |(luma, distance_m)| {
            vd_client::eye_law::star_lux(luma, distance_m) / std::f64::consts::PI
        });
    let params = StarSkyParams {
        min_apparent_radius_px: vd_client_harness::camera::DOT_MIN_APPARENT_RADIUS_PX as f32,
        tan_half_fov: (fov_y * 0.5).tan() as f32,
        viewport_h_px: viewport_h_px as f32,
        sky_radius_m: (far_m * SKY_DEPTH_MARGIN) as f32,
        // THE LAW'S NUMBERS, read from Tier-A. `StarTuning::default()` is the starting point the
        // owner judges by looking; nothing here is a literal.
        // ★ THE SQUARE ROOT, NOT THE GAIN (2026-09-07). The shader squares `base_radius / distance`
        // — about 1e-19 for a faint far star — and that square (1e-38) falls below the smallest
        // normal f32, which the GPU flushes to zero: flux 0, amplitude 0, star culled. MEASURED
        // with exact positions: a third of the stars under amplitude 0.11 painted nothing, and 0.11
        // is exactly where `(base/d)²` crosses the f32 floor. Scaled by √gain BEFORE the square,
        // the term stays near 1 across the whole sky. The Tier-A law is unchanged; only its f32
        // mirror is written in a form that survives f32.
        flux_gain_sqrt: (tuning.flux_gain.sqrt()) as f32,
        response_exponent: tuning.response_exponent as f32,
        halo_sigma_px: tuning.halo_sigma_px as f32,
        halo_weight: tuning.halo_weight as f32,
        core_sigma_px: tuning.core_sigma_px as f32,
        min_crop_px: tuning.min_crop_px as f32,
        cull_level: tuning.cull_level as f32,
        ricco_a: Vec4::new(
            ricco[0] as f32,
            ricco[1] as f32,
            ricco[2] as f32,
            ricco[3] as f32,
        ),
        ricco_a5: ricco[4] as f32,
        natural_sky_cd_m2: vd_client::eye_law::NATURAL_NIGHT_SKY_CD_M2 as f32,
        sky_cd_m2_per_value: sky_cd_m2_per_value as f32,
    };
    // ★ REWRITTEN ONLY WHEN A NUMBER CHANGED (2026-09-24, the window's heat): a rewritten material
    // makes the engine re-prepare its uniform and re-queue the star cloud, every frame, for the
    // same four numbers. A resize, a new field of view or a new far plane still rewrites it.
    if let Some(handle) = drawn.material.as_ref()
        && materials.get(handle).is_some_and(|m| m.params != params)
        && let Some(mut material) = materials.get_mut(handle)
    {
        material.params = params.clone();
    }
    // The points pass's copy of the law (the temporal path, T2), refreshed with the material's.
    for (_, cloud) in &mut clouds {
        if let Some(mut cloud) = cloud
            && cloud.params() != &params
        {
            cloud.set_params(params.clone());
        }
    }

    // ★ The anchor at the SAME render cursor the bodies are drawn from (owner 2026-09-04): the sky
    // and the bodies turn together when the hull turns — read from the frame's moment, the snapshot
    // the camera was placed from (see `sync_realm_boxes`), never a second load.
    let Some((now_s, snap)) = eye.moment.clone() else {
        return; // no camera yet: nothing is placed relative to an eye
    };
    let Some((sky, anchor)) = snap.sky().zip(snap.sky_anchor_now(now_s)) else {
        // No whole sky held, or the observer chain has not reached the galaxy yet: nothing is
        // drawn — never a wrong sky — and the instrument says so.
        if let Some(entity) = drawn.cloud.take() {
            commands.entity(entity).despawn();
        }
        drawn.shown = None;
        net.stars_drawn.store(0, Ordering::Relaxed);
        let reason = match (snap.sky().is_some(), snap.sky_anchor_now(now_s).is_some()) {
            (false, _) => "no whole sky held yet",
            (true, false) => "no sky anchor at the render cursor yet",
            (true, true) => "unreachable",
        };
        if drawn.silent != Some(reason) {
            drawn.silent = Some(reason);
            tracing::info!(
                reason,
                cursor = ?snap.cursor(now_s),
                "star sky: nothing drawn"
            );
        }
        return;
    };
    if drawn.silent.take().is_some() {
        tracing::info!(
            generation = sky.generation,
            "star sky: the whole sky and its anchor are in hand"
        );
    }
    // The reference the cloud on screen was built from, if it is still the right cloud: the same
    // catalogue, and a placement still inside the single-precision bound.
    let kept = drawn.shown.filter(|(generation, reference)| {
        let (translation, _) =
            vd_client::render_snapshot::sky_cloud_transform(*reference, &anchor, eye.eye);
        (*generation == sky.generation) && !vd_client::render_snapshot::sky_rebase_due(translation)
    });
    let reference = match kept {
        Some((_, reference)) => reference,
        None => {
            // A NEW CATALOGUE (or a rebase): replace the cloud. Leaving the old one would draw two
            // galaxies at once.
            if let Some(entity) = drawn.cloud.take() {
                commands.entity(entity).despawn();
            }
            drawn.shown = None;
            net.stars_drawn.store(0, Ordering::Relaxed);
            let reference = anchor.pos.cell();
            let points = sky.points_from(reference);
            let cloud = vd_client::render_snapshot::StarCloud::build(&points);
            if cloud.is_empty() {
                if drawn.silent != Some("the cloud is empty") {
                    drawn.silent = Some("the cloud is empty");
                    tracing::info!(rows = sky.rows.len(), "star sky: the cloud is empty");
                }
                return;
            }
            // ★ ONE MESH, ONE ENTITY, WHATEVER THE CENSUS. At 150,000 stars this is 14.4 MB of
            // vertices plus 3.6 MB of U32 indices, uploaded ONCE — against 150,000 `MeshUniform`
            // records rebuilt every frame if each star were its own entity. `U32` is forced:
            // 600,000 vertices overflow a `u16`.
            let mut mesh = Mesh::new(
                bevy::mesh::PrimitiveTopology::TriangleList,
                bevy::asset::RenderAssetUsages::default(),
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, cloud.positions.clone());
            mesh.insert_attribute(ATTRIBUTE_STAR_CORNER, cloud.corners.clone());
            mesh.insert_attribute(ATTRIBUTE_STAR_COLOR, cloud.colors.clone());
            mesh.insert_attribute(ATTRIBUTE_STAR_BASE_R, cloud.base_radius_m.clone());
            mesh.insert_indices(bevy::mesh::Indices::U32(cloud.indices.clone()));
            let material = materials.add(StarSkyMaterial {
                params: params.clone(),
            });
            let (translation, rotation) =
                vd_client::render_snapshot::sky_cloud_transform(reference, &anchor, eye.eye);
            drawn.cloud = Some(
                commands
                    .spawn((
                        Mesh3d(meshes.add(mesh)),
                        MeshMaterial3d(material.clone()),
                        bevy::light::NotShadowCaster,
                        // THE PLACEMENT: the anchor and the eye, folded in f64 and narrowed once.
                        // The shader applies this model transform; nothing else moves the sky.
                        Transform {
                            translation: translation.as_vec3(),
                            rotation: rotation.as_quat(),
                            scale: Vec3::ONE,
                        },
                        // ★ NO FRUSTUM CULLING (S11). The cloud's bounding box spans the whole
                        // galaxy — half-extents of about 4.6e18 m — and Bevy's visibility test
                        // against a box that large, in f32, is not a test worth trusting. The camera
                        // stands INSIDE it always, so culling could only ever remove the sky by
                        // mistake, never save work.
                        bevy::camera::visibility::NoFrustumCulling,
                        StarPointMarker,
                    ))
                    .id(),
            );
            // ★ THE TEMPORAL PATH (T2, the design §7.7): the cloud leaves the main passes (its own layer,
            // which no camera draws) and the points pass draws it after the reconstruction, at the
            // display size, by the same law.
            if let Some(entity) = drawn.cloud
                && render_measure.temporal
            {
                commands.entity(entity).insert((
                    points::PointsCloud::new(params, &cloud),
                    RenderLayers::layer(points::POINTS_LAYER),
                ));
            }
            drawn.material = Some(material);
            drawn.shown = Some((sky.generation, reference));
            // The probe's subjects: the brightest stars by the same law the shader mirrors, at the
            // eye's distance from the reference (the eye is the cloud's centre up to the anchor's
            // offset). Kept small — a diagnosis surface, not a second sky.
            let star_tuning = vd_client::realm_scene::StarTuning::default();
            let mut ranked: Vec<(String, DVec3, f64)> = sky
                .rows
                .iter()
                .zip(points.iter())
                .map(|(row, p)| {
                    let look = vd_client::realm_scene::marker_look(row.class_code, row.luma_lsun);
                    let draw = vd_client::realm_scene::star_draw(
                        look.base_radius_m,
                        p.pos_m.length(),
                        &star_tuning,
                    );
                    (format!("{:?}", row.realm), p.pos_m, draw.amplitude)
                })
                .collect();
            ranked.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
            ranked.truncate(STAR_PROBE_COUNT);
            drawn.probe = ranked;
            net.stars_drawn
                .store(points.len() as u64, Ordering::Relaxed);
            return;
        }
    };
    // THE PLACEMENT, EVERY FRAME: the anchor moved (the origin realm flew), or the eye moved inside
    // the origin. Either way the one cloud slides; near stars slide more than far ones, which is the
    // parallax — nothing draws it on purpose.
    let (translation, rotation) =
        vd_client::render_snapshot::sky_cloud_transform(reference, &anchor, eye.eye);
    for (mut transform, _) in &mut clouds {
        transform.translation = translation.as_vec3();
        transform.rotation = rotation.as_quat();
    }
}

/// ★ WHERE A ROW IS DRAWN, relative to the eye (slice 7 factors it out of `sync_realm_boxes` so the
/// terrain places its chunks with the SAME reduction): a row of the eye's own unit reduces on the
/// lattice; a row of another unit — a far realm — is placed from the sky anchor; and before the
/// first avatar, the plain f64 subtraction.
fn draw_center_of(
    rbox: &RealmBox,
    render_eye: &RenderEye,
    snap: &RenderSnapshot,
    now_s: f64,
) -> DVec3 {
    let far = |anchor: &vd_core::pose::StampedPose| {
        let (translation, rotation) = vd_client::render_snapshot::sky_cloud_transform(
            rbox.center.cell(),
            anchor,
            render_eye.eye,
        );
        translation + rotation * rbox.center.offset()
    };
    match (render_eye.eye_lattice, snap.sky_anchor_now(now_s)) {
        (Some((_, tier)), Some(anchor)) if rbox.tier != tier => far(&anchor),
        (Some((eye, tier)), _) => {
            vd_client_harness::camera::eye_relative_lattice(rbox.center, eye, tier)
        }
        (None, _) => vd_client_harness::camera::eye_relative(rbox.draw_center(), render_eye.eye),
    }
}

#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources/queries
fn sync_realm_boxes(
    render_eye: Res<RenderEye>,
    mut boxes: ResMut<RealmBoxEntities>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    markers: Res<MarkerAssets>,
    mut commands: Commands,
    mut box_tf: Query<&mut Transform, (With<RealmBoxMarker>, Without<FollowCam>)>,
) {
    // SLICE 6 S4 — ONE MOMENT. Resolve the realm boxes at the SAME display cursor `sync_world` samples
    // the entities at, so the ground and the player standing on it are drawn from one instant. This
    // used to read a scene the core thread had baked from the newest arrival, on a different schedule
    // entirely — which is what made their relative geometry jump.
    //
    // ★ AND FROM THE CAMERA'S OWN SNAPSHOT (2026-10-02, G-CROSSING at the boarding): the frame's
    // moment, never a second load. MEASURED: this system loaded the snapshot again after
    // `place_camera`, so when the core published the hull's level between the two loads the boxes
    // were placed in the hull's frame around an eye still standing in the planet's — the hull's box
    // stood 6 000 km off for one frame (50 levels on every pixel), while the terrain, which reads
    // the moment, stayed right.
    let Some((now_s, snap)) = render_eye.moment.clone() else {
        return; // no camera yet: nothing is placed relative to an eye
    };
    let scene = snap.scene_now(now_s);
    // The camera facts the apparent-size floor needs — THIS frame's (`place_camera` ran first),
    // the same pair `sync_world` scales the avatar dot by.
    let view = render_eye.view;
    let mut seen: BTreeSet<RealmId> = BTreeSet::new();
    for (realm, rbox) in scene.iter() {
        seen.insert(realm);
        // The box's OWN position, flattened ONCE through the ONE chokepoint. Slice 5: this used to
        // FABRICATE a zero pose purely to extract `-pin` from `world_pos`, then add a centre whose
        // coarse half had already been discarded — the client inventing an input to a
        // server-authoritative seam in order to do arithmetic it should not be doing. The box carries
        // its full position now, already measured from the realm this session stands in, and in the unit
        // the shipper stated for it — so there is nothing to subtract and no unit to pick.
        //
        // ★ S5 — THE CAMERA-RELATIVE FLATTEN: the composed centre is expressed in the RENDER FRAME
        // (eye at the origin) by an f64 subtraction, and only the RESULT is narrowed to f32. This
        // is what lets a body 2.2e15 m away be drawn at all: as an absolute f32 its position was
        // quantized to 1.3e8 m — the whole marker — and every f32 view matrix built from it lost
        // the camera's own facing (see `place_camera`).
        // ★ SLICE S4 — the box reduces against the eye ON THE LATTICE too, for the same reason: a
        // realm's drawn centre and the eye are both distances from the frame origin, and flattening
        // each before subtracting rounds them independently.
        // ★ A FAR ROW (2026-09-04): a box stated in a frame other than the one this session stands
        // in is a far realm the composer could not turn exactly — it rides in the sky's frame, and
        // it is placed from the sky anchor exactly as the star cloud is (one transform, f64,
        // narrowed once). Without an anchor it cannot be placed and is left where it was.
        let draw_center = draw_center_of(rbox, &render_eye, &snap, now_s);
        // Lower to render primitives (VERTICES) at that drawn centre — no shape branch here. THE
        // DRAW LAW's two arms are the two lawful AUTHORS, decided by the row's bag upstream in
        // Tier-A: a self-authored outline lowers through the shape tessellation; a parent-authored
        // point of light lowers to the ONE shared point sprite, sized by the apparent-size floor.
        let prims = match rbox.body {
            BodyKind::Look => to_render_prims(rbox, draw_center),
            BodyKind::Marker => marker_prims(rbox, draw_center, view),
        };
        match boxes.0.get(&realm) {
            // Existing body drawn by the SAME author: the outline geometry is fixed (config, not
            // delivered state) through P3, so only the transform can move (a hull-borne box at P8);
            // a marker's scale also breathes with its distance, so both ride the transform.
            Some(&(entity, kind)) if kind == rbox.body => {
                if let Ok(mut transform) = box_tf.get_mut(entity)
                    && let Some(prim) = prims.first()
                {
                    // ★ THE FACING ITS PARENT AUTHORED (D-MOVE-2). Without this a hull that turns
                    // shows the same face for ever, and a pilot has no way to see which way the nose
                    // points — which is the whole reason a ship is drawn as a box rather than a dot.
                    // Written only when it changes (2026-09-24): an equal write still marks it.
                    let placed = Transform {
                        translation: Vec3::from_array(prim.transform.translation),
                        rotation: Quat::from_array(prim.transform.rotation),
                        scale: Vec3::from_array(prim.transform.scale),
                    };
                    transform.set_if_neq(placed);
                }
            }
            // THE HANDOVER, both ways (window lane §2.8): the author changed — a sleeping child
            // woke and now states its own outline, or a departed one's look was pruned and its
            // parent's ever-present point of light resumed. The new body goes on the SAME entity IN
            // THIS FRAME, so the swap is atomic on screen (never zero drawn, never both) and the
            // entity keeps its previous placement (T1).
            Some(&(entity, _)) => spawn_body(
                realm,
                rbox,
                &prims,
                &markers,
                &mut meshes,
                &mut materials,
                &mut commands,
                &mut boxes,
                Some(entity),
            ),
            // New body: build it once and spawn it.
            None => spawn_body(
                realm,
                rbox,
                &prims,
                &markers,
                &mut meshes,
                &mut materials,
                &mut commands,
                &mut boxes,
                None,
            ),
        }
    }
    // Despawn bodies no longer in the scene (a realm that left the drawn set entirely — neither a
    // look nor a marker statement reached the composer, so nothing may be drawn for it).
    boxes.0.retain(|realm, (entity, _)| {
        if seen.contains(realm) {
            true
        } else {
            commands.entity(*entity).despawn();
            false
        }
    });
}

/// One MARKER body's render primitive: the SHARED unit point sprite at the drawn centre, scaled
/// to its base radius — the LARGER of the luma-derived √L radius and the parent's one stated
/// extent (look_horizon.md slice 1's presence floor, `marker_base_radius_m`) — after the ONE
/// apparent-size floor (`vd_client_harness::camera::marker_world_radius` — the same expression
/// the pixel gates size their rectangles from, so the drawn footprint and the asserted rectangle
/// cannot disagree). A luma-less marker (a non-glowing subject) draws in the box's own role
/// colour at its stated extent — never nothing.
fn marker_prims(rbox: &RealmBox, draw_center: DVec3, view: Option<(f64, f64)>) -> Vec<MeshPrim> {
    let base = vd_client::realm_scene::marker_base_radius_m(
        rbox.luma,
        vd_client::realm_scene::shape_extent_m(rbox.shape),
    );
    let color_rgba = vd_client::realm_scene::marker_color_rgba(rbox.color_rgba, rbox.luma);
    // `draw_center` is ALREADY in the render frame (eye at the origin), so its own length IS the
    // view distance the apparent-size floor needs — no second eye subtraction, no second unit.
    let radius = match view {
        Some((fov_y, viewport_h)) => vd_client_harness::camera::marker_world_radius(
            base,
            draw_center.length(),
            fov_y,
            viewport_h,
        ),
        None => base,
    };
    let r = radius as f32;
    vec![MeshPrim {
        vertices: point_sprite_vertices(),
        color_rgba,
        transform: PrimTransform {
            translation: [
                draw_center.x as f32,
                draw_center.y as f32,
                draw_center.z as f32,
            ],
            scale: [r, r, r],
            // A POINT SPRITE always faces the camera, so a facing means nothing to it. Stated
            // as identity rather than left out, so the field cannot be forgotten the day a
            // sprite grows a shape.
            rotation: [0.0, 0.0, 0.0, 1.0],
        },
    }]
}

/// The components of one realm's drawn body: its mesh, its material, its placement, no shadow, and
/// the realm-box mark. Both authors' bodies carry the same components, so a handover replaces
/// every one of them on the entity.
type BodyBundle = (
    Mesh3d,
    MeshMaterial3d<StandardMaterial>,
    Transform,
    bevy::light::NotShadowCaster,
    RealmBoxMarker,
);

/// Spawn one realm's body — or, at a handover, put it on the realm's `existing` entity — and record
/// WHICH lawful author drew it. A marker reuses the SHARED point sprite mesh + its spectral-class
/// material (no mesh build, no material allocation — §2.14's tier-0 rung); an outline builds its
/// own translucent volume. A body that lowers to nothing leaves nothing drawn for the realm.
#[allow(clippy::too_many_arguments)]
fn spawn_body(
    realm: RealmId,
    rbox: &RealmBox,
    prims: &[MeshPrim],
    markers: &MarkerAssets,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    commands: &mut Commands,
    boxes: &mut RealmBoxEntities,
    existing: Option<Entity>,
) {
    let body = match rbox.body {
        BodyKind::Look => realm_box_body(prims, rbox.luma.is_some(), meshes, materials),
        BodyKind::Marker => marker_body(prims, rbox, markers),
    };
    let Some(body) = body else {
        if let Some(entity) = existing {
            commands.entity(entity).despawn();
            boxes.0.remove(&realm);
        }
        return;
    };
    let entity = match existing {
        Some(entity) => {
            commands.entity(entity).insert(body);
            entity
        }
        None => commands.spawn(body).id(),
    };
    boxes.0.insert(realm, (entity, rbox.body));
}

/// One MARKER point sprite from the shared assets. Returns `None` if the marker lowered to no prim
/// (defensive — `marker_prims` always emits exactly one).
fn marker_body(prims: &[MeshPrim], rbox: &RealmBox, markers: &MarkerAssets) -> Option<BodyBundle> {
    let prim = prims.first()?;
    let (class_code, _) = rbox.luma.unwrap_or_default();
    let material = markers
        .class
        .get(usize::from(class_code))
        .or_else(|| markers.class.last())?;
    Some((
        Mesh3d(markers.mesh.clone()),
        MeshMaterial3d(material.clone()),
        Transform::from_translation(Vec3::from_array(prim.transform.translation))
            .with_scale(Vec3::from_array(prim.transform.scale)),
        bevy::light::NotShadowCaster,
        RealmBoxMarker,
    ))
}

/// Frame the OFFSCREEN capture camera on the whole realm-box scene (capture-only, V3): when a
/// `boxes.json` scene is loaded, point the camera at `fit_camera_to_scene` so EVERY box lands in the
/// readback — the deterministic capture camera the pixel proof (`render_boxes_smoke`) reconstructs
/// to project the box's screen AABB. Runs AFTER `sync_world` so, when a scene is present, the
/// box-framing view WINS over the follow-the-dot camera (a loaded scene means "show the boxes"). An
/// empty scene leaves the follow camera untouched (the existing behaviour). Tier-A math
/// (`fit_camera_to_scene`); this only applies the returned pose to the Bevy transform.
fn frame_scene_camera(
    view: Res<CaptureView>,
    mut eye: ResMut<RenderEye>,
    mut cam_tf: Query<&mut Transform, With<FollowCam>>,
) {
    // PILOT VIEW: the scene-fitting framing is DECLINED whole — `place_camera` already placed the
    // camera at the avatar's eye along its delivered facing, and this system is the only thing
    // that would override it (it is registered `.after(place_camera)` precisely to be the last word).
    if view.pilot {
        return;
    }
    // Framed on the SAME resolved-at-cursor scene the boxes are drawn from (slice 6 S4) — the frame's
    // moment, never a second load — otherwise the fitted frustum would silently track a different
    // instant than the pixels inside it.
    let Some((now_s, snap)) = eye.moment.clone() else {
        return; // no camera yet
    };
    let scene = snap.scene_now(now_s);
    // Framed in the SAME render space the boxes are drawn in. There is only one such space now — the
    // session's pin — because the server converts into it before shipping, so the pixel proof and this
    // camera agree by construction rather than by both assuming a zero origin.
    let Some(cam) = vd_client_harness::camera::fit_camera_to_scene(
        &scene,
        capture_grid().x as usize,
        capture_grid().y as usize,
    ) else {
        return; // empty scene (or degenerate viewport) → keep the follow camera
    };
    // ★ S5: the fitted eye is published as the RENDER FRAME's origin and the rotation is built in
    // f64 — a fitted standoff can be 1e11 m out, where `looking_at`'s f32 subtraction of two
    // like-sized coordinates loses whole kilometres of the view direction.
    if let Some(mut transform) = cam_tf.iter_mut().next() {
        // ★ MOVE BOTH HALVES OF THE EYE, OR THE PICTURE IS DRAWN FROM TWO PLACES AT ONCE.
        //
        // This used to write `eye.eye` alone. `place_camera` had already published the AVATAR's eye on
        // the lattice (`eye_lattice`), and BOTH placement systems — `sync_world` for dots and
        // `sync_realm_boxes` for bodies — read the lattice eye FIRST. So the camera turned to the
        // fitted three-quarter view while every body stayed placed relative to the avatar's standoff:
        // rotation and placement disagreed, and the scene swung off the edge of the frame.
        //
        // MEASURED: G-RENDER-SMOKE captured content_fraction 0.0177 against its 0.05 floor — five
        // times the HUD-only 0.0036 (so the scene WAS drawing) and five times below the 0.0983 this
        // exact scene recorded when the gate last passed. The reconstructed geometry put the home star
        // 33 degrees off axis, 40 px of it past the top edge.
        //
        // ★ AND THE FIX IS NOT TO LOWER THE FLOOR. 0.05 is calibrated and 0.0983 is the recorded pass;
        // moving it would bless a broken camera and retire the gate's ability to catch this ever again.
        //
        // The lattice eye is TRANSLATED rather than cleared. Clearing it would drop both readers onto
        // the flattened fallback, which is the exact path S4 replaced: two positions flattened
        // independently before subtraction round apart, which is what made a convoy's separation
        // flicker. Both eyes live in the same render frame, so this displacement is exact.
        let delta = cam.eye - eye.eye;
        if let Some((pos, tier)) = eye.eye_lattice {
            eye.eye_lattice = Some((pos.translated(delta, tier), tier));
        }
        eye.eye = cam.eye;
        *transform = camera_transform(cam.target - cam.eye, cam.up);
    }
}

/// One realm box's body from its lowered [`MeshPrim`]s (today exactly one per box): a Bevy `Mesh`
/// built from the prim VERTICES + a TRANSLUCENT [`StandardMaterial`] (`AlphaMode::Blend`,
/// DOUBLE-SIDED (`cull_mode: None`) so the shell renders from BOTH sides, `unlit` so the color is
/// legible regardless of lighting). Double-sided is the seamless mandate ("the moon does NOT
/// disappear when you enter the building"): the CONTAINER realm you are inside (e.g. the System, the
/// Galaxy) stays visible as the faint shell AROUND you, never culled to black — you see its far wall
/// through the near wall (honest translucency) plus every child box beyond it. An
/// earlier build back-face-culled these so a container you entered vanished from inside; that culling
/// was the bug the user hit, not a feature. Returns `None` if the box lowered to no prim (defensive).
///
/// ★ A BODY THAT STATES ITS OWN LIGHT IS OPAQUE (2026-09-04, the tenth flight: the owner saw the
/// star field's point through the star's own body). A container is a translucent volume because
/// you stand inside it and must see out; a glowing body has no interior to see through, and its
/// depth must hide the point of light the sky draws for it (owner ruling 2026-09-02 R1: the body
/// draws on top of its own point). Decided by data presence — the self-look carries `TAG_LUMA` —
/// never by kind. Example: the star of System 7 draws as a solid disc and its sky point is behind
/// it; System 7's own shell around the pilot stays translucent.
fn realm_box_body(
    prims: &[MeshPrim],
    lit: bool,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) -> Option<BodyBundle> {
    let prim = prims.first()?;
    let mesh = meshes.add(mesh_from_prim(prim));
    let [r, g, b, a] = prim.color_rgba;
    let (alpha, alpha_mode) = if lit {
        (1.0, AlphaMode::Opaque)
    } else {
        (a, AlphaMode::Blend)
    };
    let material = materials.add(StandardMaterial {
        base_color: Color::srgba(r, g, b, alpha),
        alpha_mode,
        cull_mode: None,
        unlit: true,
        ..default()
    });
    Some((
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::from_translation(Vec3::from_array(prim.transform.translation))
            .with_scale(Vec3::from_array(prim.transform.scale)),
        // AN OUTLINE CASTS NO SHADOW (M8-L, MEASURED 2026-09-09): the star system's look shell
        // is a translucent sphere AROUND the star, so the sun's light crossed it on the way to
        // every planet and the whole ground stood in the shell's shadow. Outlines and sprites
        // are drawings of a realm's reach, not bodies.
        bevy::light::NotShadowCaster,
        RealmBoxMarker,
    ))
}

/// Build a Bevy `Mesh` from a [`MeshPrim`]'s vertex buffer — a non-indexed triangle list of
/// positions + normals (the LOCAL unit geometry; the entity `Transform` scale/translation places
/// it). PURE glue: no shape branch, no logic — exactly the H4 seam (P4 greedy quads slot in here
/// unchanged, more vertices through the same path).
fn mesh_from_prim(prim: &MeshPrim) -> Mesh {
    mesh_from_vertices(&prim.vertices)
}

/// Build a Bevy `Mesh` from a Tier-A vertex buffer — the shared body of [`mesh_from_prim`] and the
/// one-time marker point-sprite build.
fn mesh_from_vertices(vertices: &[Vertex]) -> Mesh {
    let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.pos).collect();
    let normals: Vec<[f32; 3]> = vertices.iter().map(|v| v.normal).collect();
    Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
}

/// The windowed HUD: draw into the PRIMARY egui context (the 0.39 multipass idiom —
/// registered in `EguiPrimaryContextPass`, context via `EguiContexts::ctx_mut()` which
/// returns a `Result`, so this system returns `Result`).
fn hud_primary(
    mut contexts: EguiContexts,
    net: Res<Net>,
    camera: Res<CameraState>,
    keys: Res<ButtonInput<KeyCode>>,
    terrain: Option<Res<terrain::Terrain>>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    draw_loading(ctx, terrain.as_deref());
    draw_hud(ctx, &net);
    draw_pilot_panel(ctx, &net, &camera, &keys);
    draw_closing_words(ctx, &net);
    Ok(())
}

/// THROWAWAY — THE PILOT'S READOUT (owner, 2026-09-02): what the client already holds about the realm
/// the player stands in, on the right of the window. It reads NOTHING new off the wire: the realm's
/// placement in the galaxy is the sky anchor the gateway ships for the star cloud (its velocity is
/// the same fold, so the speed is the star system's own number for the hull), and the stick is what
/// this window last sent. The hull's RATED push is the hull's own row and never crosses to a screen,
/// so the panel shows the fraction of it the throttle commands; the berth tool prints the rating.
///
/// Windowed only. The capture HUD stays byte-for-byte what the pixel gates were measured against.
///
/// Example: the pilot holds `W` at tier 10. The panel reads the speed climbing tick by tick, the
/// throttle at the whole rating, and "yaw —" until they touch `A` or `D`.
fn draw_pilot_panel(
    ctx: &egui::Context,
    net: &Net,
    camera: &CameraState,
    keys: &ButtonInput<KeyCode>,
) {
    let now_s = net.started_at.elapsed().as_secs_f64();
    let snap = net.snapshot.load();
    let own = snap.own_entity();
    let in_realm = snap
        .rendered(now_s)
        .into_iter()
        .find(|(id, _, _)| Some(*id) == own)
        .map(|(_, _, pose)| snap.world_pos(&pose));
    let location = snap.location(now_s).unwrap_or_else(|| "—".to_owned());
    let axes = camera.last_movement.axes();
    let sign = |x: f32| match x.partial_cmp(&0.0) {
        Some(std::cmp::Ordering::Greater) => "+",
        Some(std::cmp::Ordering::Less) => "−",
        _ => "—",
    };
    let pitch = f32::from(keys.pressed(KeyCode::KeyE)) - f32::from(keys.pressed(KeyCode::KeyQ));
    egui::Area::new(egui::Id::new("vd_pilot"))
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-10.0, 10.0))
        .show(ctx, |ui| {
            ui.label("PILOT — temporary controls");
            ui.label(format!("realm:             {location}"));
            ui.label(match in_realm {
                Some(p) => format!("in realm (m):      {:.1}, {:.1}, {:.1}", p.x, p.y, p.z),
                None => "in realm (m):      —".to_owned(),
            });
            match snap.sky_anchor_now(now_s) {
                Some(a) => {
                    let p = a
                        .pos
                        .delta_m(vd_core::pose::LatticePos::ORIGIN, a.frame.tier());
                    ui.label(format!(
                        "realm in galaxy:   {:.4e}, {:.4e}, {:.4e} m",
                        p.x, p.y, p.z
                    ));
                    let speed = a.vel.length();
                    ui.label(format!(
                        "speed:             {speed:.1} m/s  ({:.3e} km/s)",
                        speed / 1000.0
                    ));
                    ui.label(format!(
                        "velocity (m/s):    {:.3e}, {:.3e}, {:.3e}",
                        a.vel.x, a.vel.y, a.vel.z
                    ));
                }
                None => {
                    ui.label("realm in galaxy:   — (no placement stated yet)");
                }
            }
            ui.label(format!(
                "throttle:          {:?} (\\ swaps)  tier {}/{}  →  {:.2e} of the rated push",
                camera.throttle_mode,
                camera.throttle_tier,
                input_map::THROTTLE_TIERS,
                camera.throttle_now
            ));
            ui.label(format!(
                "stick:             push fwd {} {:.2e}  up {} {:.2e}  |  yaw {}  pitch {}",
                sign(axes[0]),
                axes[0].abs(),
                sign(axes[2]),
                axes[2].abs(),
                sign(-axes[1]),
                sign(pitch)
            ));
            ui.label(format!(
                "camera:            {}  ({:?})",
                if camera.locked {
                    "facing the nose, eye locked (L frees)"
                } else {
                    "free look, you fly where you look (L faces the nose)"
                },
                camera.mode
            ));
            ui.label(
                "keys: W/S push  A/D yaw  E/Q nose up/down  Space/Ctrl up/down  ]/[ tier  X warp  V view",
            );
        });
}

/// Draw the player-stats HUD from the delivered snapshot (wire truth) into an egui
/// context — a floating top-left overlay. SHARED by the windowed primary-context pass and
/// the headless capture multipass (so the captured overlay is byte-for-byte the same HUD).
fn draw_hud(ctx: &egui::Context, net: &Net) {
    let now_s = net.started_at.elapsed().as_secs_f64();
    let snap = net.snapshot.load();
    let rendered = snap.rendered(now_s);
    let own = snap.own_entity();
    let pos = rendered
        .iter()
        .find(|(id, _, _)| Some(*id) == own)
        .map_or_else(
            || "—".to_owned(),
            // THROUGH THE ONE CHOKEPOINT, like everything that is drawn. `pose.pos` is only the sub-cell
            // remainder of a position; since the server began folding the whole-number part out, reading it
            // alone made this readout sit still while the player moved. It is the same call the geometry
            // above already goes through — the HUD was the one consumer hand-rolling its own arithmetic.
            |(_, _, pose)| {
                let w = snap.world_pos(pose);
                format!("{:.1}, {:.1}, {:.1}", w.x, w.y, w.z)
            },
        );
    let location = snap.location(now_s).unwrap_or_else(|| "—".to_owned());
    let entity = own.map(|e| e.to_string()).unwrap_or_else(|| "—".to_owned());
    let drawn = egui::Area::new(egui::Id::new("vd_hud"))
        .anchor(egui::Align2::LEFT_TOP, egui::vec2(10.0, 10.0))
        .show(ctx, |ui| {
            // One reading per line: a wrapped column hid the stamp behind its own words (slice 8p).
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.label("VOXELDUST — dev client");
            ui.label(format!("status:   {}", phase_label(snap.phase())));
            ui.label(format!("location: {location}"));
            ui.label(format!("entity:   {entity}"));
            ui.label(format!("position: {pos}"));
            ui.label(format!("visible:  {}", rendered.len()));
            // THE STAMP (slice 8p): what the renderer measured about the ground it draws — on the
            // picture, so the owner reads the scale off it; in the state, so the gate checks it.
            // The lines are formatted under the lock, so the stamp itself is never copied for them.
            let lines = net
                .terrain_stamp
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .map(stamp_lines);
            for line in lines.into_iter().flatten() {
                ui.label(line);
            }
        });
    // THE OVERLAY'S RECTANGLE goes on the stamp, in pixels: a picture compare leaves it out (its
    // tick readout differs between two runs of one code by design).
    let rect = drawn.response.rect;
    let ppp = ctx.pixels_per_point();
    if let Some(t) = net
        .terrain_stamp
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_mut()
    {
        t.hud_rect_px = [
            rect.min.x * ppp,
            rect.min.y * ppp,
            rect.max.x * ppp,
            rect.max.y * ppp,
        ];
    }
}

/// The stamp as HUD lines — one derivation, shared by the window and the capture.
fn stamp_lines(t: &vd_devproto::DevTerrainStamp) -> Vec<String> {
    let star = t.star.as_ref().map_or_else(
        || "work light (no star in the window)".to_owned(),
        |a| {
            format!(
                "star {:.1}° up, {:.1}° off the nose",
                a.elevation_deg, a.off_nose_deg
            )
        },
    );
    let ruler = t.ruler.as_ref().map_or_else(
        || "none (no probe in this mode, or the centre ray meets no drawn ground)".to_owned(),
        |r| {
            format!(
                "ball r {:.2} m at {:.1} m, rung {} ({} m cells)",
                r.radius_m, r.distance_m, r.rung, r.cell_m
            )
        },
    );
    let tick = t.tick.map_or_else(|| "—".to_owned(), |k| k.to_string());
    vec![
        format!(
            "ground:   {:.1} m over the recipe | horizon {:.2} km, dip {:.2}° | {}",
            t.altitude_m,
            t.horizon_m / 1000.0,
            t.horizon_dip_deg,
            t.biome
        ),
        format!(
            "drawn:    rungs {}..{} to {:.1} km | {} chunks {:?}, {} pending | {:.0}..{:.0} m",
            t.rung_min,
            t.rung_max,
            t.drawn_radius_m / 1000.0,
            t.chunks_drawn,
            t.chunks_per_rung,
            t.chunks_pending,
            t.chunk_nearest_m,
            t.chunk_farthest_m
        ),
        format!(
            "light:    {star} | {} | world {} | tick {tick}",
            t.realm, t.world
        ),
        format!("ruler:    {ruler}"),
    ]
}

/// End the headless capture when the core loop has stopped — a gateway `Close` drove the session
/// to `Closed`, the link to the gateway ended, or the worker thread died/panicked (its drop-guard
/// flips `core_alive`). The worker->app half of the bidirectional shutdown: nobody looks at this app,
/// and its log holds the cause.
fn exit_when_core_stops(net: Res<Net>, mut exit: MessageWriter<AppExit>) {
    if !net.core_runs() {
        exit.write(AppExit::Success);
    }
}

/// ★ THE WINDOW CLOSES OR SAYS WHY (ruling PH83; the step 1 plan's §3.118 item 3 (p)): when the core loop has stopped,
/// the window ends where the player left and where the core died with nothing to tell. Where the gateway or the link
/// ended the session, the last picture stays with the cause ([`draw_closing_words`]) until the player closes it.
///
/// **Example.** The gateway's computer loses its power while a player walks on a moon. Before, the window vanished five
/// to twenty seconds later, as if the game had crashed. Now the moon stays on the screen under the words "the
/// connection to the gateway ended; log in again to come back".
fn close_or_say_why(net: Res<Net>, mut exit: MessageWriter<AppExit>) {
    if !net.core_runs() & net.closing_words().is_none() {
        exit.write(AppExit::Success);
    }
}

/// Draw why the session ended ([`close_or_say_why`]): a dark layer over the last picture, over every other panel.
fn draw_closing_words(ctx: &egui::Context, net: &Net) {
    let Some(words) = net.closing_words() else {
        return;
    };
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::new("vd_closing_words"),
    ));
    let screen = ctx.viewport_rect();
    painter.rect_filled(screen, 0.0, egui::Color32::from_black_alpha(200));
    let bright = egui::Color32::from_gray(225);
    let galley = painter.layout(
        words,
        egui::FontId::proportional(24.0),
        bright,
        screen.width() * 0.8,
    );
    let size = galley.size();
    let corner = screen.center() - egui::vec2(size.x * 0.5, size.y + 8.0);
    painter.galley(corner, galley, bright);
    painter.text(
        screen.center() + egui::vec2(0.0, 24.0),
        egui::Align2::CENTER_CENTER,
        "Close the window to end the game.",
        egui::FontId::proportional(14.0),
        egui::Color32::from_gray(160),
    );
}

/// A player-facing label for the client lifecycle phase.
fn phase_label(phase: ClientPhase) -> &'static str {
    match phase {
        ClientPhase::Connecting => "connecting",
        ClientPhase::AwaitingWelcome => "authenticating",
        ClientPhase::AwaitingSubscription => "subscribing",
        ClientPhase::Active => "live",
        ClientPhase::Closed => "closed",
        ClientPhase::WorldRefused => "world refused",
    }
}

// ===================== headless offscreen capture (Slice-3 T5) =====================
// The recipe is the validated spike (docs/design/spikes/bevy-readback/): render the scene
// + the egui HUD into a RenderTarget::Image, copy that texture to a CPU buffer via a
// render-graph node each frame, and write a PNG when the dev-control listener asks. NO
// window/display — this is the AGENT's eyes (HR6). egui composites into the captured image
// via the multipass schedule (NOT the Screenshot component, which drops egui — issue #16689).

/// The custom egui pass for the offscreen camera's (non-primary) context.
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
struct OffscreenEguiPass;

/// The capture-request channel from the dev-control listener (crossbeam → Send+Sync Resource).
#[derive(Resource)]
struct CaptureChannel(Receiver<CaptureJob>);

/// Capture run state: the output dir + frame/shot counters.
#[derive(Resource)]
struct CaptureCfg {
    runs_dir: PathBuf,
    frame: u32,
    shot: u64,
}

/// The offscreen render-target image handle (main world), read by the PNG writer.
#[derive(Resource)]
struct RenderTargetImage(Handle<Image>);

/// The render-world → main-world readback channel (crossbeam: a Bevy Resource needs Sync,
/// which `std::sync::mpsc::Receiver` is not).
/// One readback: the copier's slot (picture or probe), the main-world frame it was extracted at,
/// THE TERRAIN STAMP extracted with it (slice 8 step 6: the stamp of the very frame the pixels
/// show, taken at the same extract, so a pair of consecutive frames states its two drawn
/// cameras), and the padded bytes.
type Readback = (u8, u64, Option<Arc<vd_devproto::DevTerrainStamp>>, Vec<u8>);
/// THE READBACK RING per slot (slice 8 step 6): the last [`READBACK_RING`] frames' readbacks
/// with their frame and terrain stamps, so a job may ask for the exact frame after the one it
/// was served last — two consecutive frames of one pair — while the drain runs a frame or two
/// behind.
type Readbacks =
    [std::collections::VecDeque<(u64, Option<Arc<vd_devproto::DevTerrainStamp>>, Vec<u8>)>; 4];
/// How many frames' readbacks each slot keeps: past the drain's own lag and one PNG's encode.
const READBACK_RING: usize = 8;
#[derive(Resource, Deref)]
struct MainWorldReceiver(crossbeam_channel::Receiver<Readback>);
#[derive(Resource, Deref)]
struct RenderWorldSender(crossbeam_channel::Sender<Readback>);

/// The headless capture app (no window): renders the scene + egui HUD into an Image, reads
/// it back each frame, writes a PNG on a dev-control request.
fn run_capture(handles: RenderHandles) -> AppExit {
    tracing::info!(
        "headless capture client starting ({}x{})",
        capture_grid().x,
        capture_grid().y
    );
    let captures = handles
        .captures
        .expect("Capture mode requires a capture channel");
    let render_measure = measure::RenderMeasure::from_env();
    try_assets::io_pool();
    App::new()
        .insert_resource(render_measure.clear_color(CLEAR_SRGB))
        .insert_resource(Net {
            snapshot: handles.snapshot,
            input: handles.input,
            dropped: handles.dropped,
            stars_drawn: handles.stars_drawn,
            terrain_drawn: handles.terrain_drawn,
            terrain_pending: handles.terrain_pending,
            camera_mode: handles.camera_mode,
            star_probe: handles.star_probe,
            terrain_stamp: handles.terrain_stamp,
            fine_eyes: handles.fine_eyes,
            tool_looks: handles.tool_looks,
            stamp_reads: handles.stamp_reads,
            core_alive: handles.core_alive,
            started_at: handles.started_at,
        })
        .insert_resource(CameraState::at_the_start())
        .insert_resource(CaptureView {
            pilot: handles.pilot_view,
        })
        .insert_resource(sky::SkyConfig::from_env())
        .insert_resource(sky::SkyMedia::default())
        .insert_resource(
            terrain::Terrain::new(
                terrain::TerrainConfig {
                    deferred: render_measure.deferred,
                    ..terrain::TerrainConfig::from_env()
                },
                handles.world_declared,
            )
            // The capture's pictures carry their stamp: every frame is read.
            .with_reader_always(),
        )
        .insert_resource(CaptureChannel(captures))
        .insert_resource(CaptureCfg {
            runs_dir: handles.runs_dir,
            frame: 0,
            shot: 0,
        })
        .init_resource::<DotEntities>()
        .init_resource::<RealmBoxEntities>()
        .init_resource::<DrawnSky>() // S11: which sky is on screen, and around which system
        .init_resource::<RenderEye>()
        .add_plugins(
            DefaultPlugins
                .set(timestamped_render_plugin())
                .set(try_assets::asset_plugin())
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                // No window/display server (headless): the runner drives frames instead.
                .disable::<WinitPlugin>()
                // No sound and no gamepad yet (see the window's app).
                .disable::<bevy::audio::AudioPlugin>()
                .disable::<bevy::gilrs::GilrsPlugin>(),
        )
        .add_plugins(EguiPlugin::default())
        // ★ AFTER `DefaultPlugins`, and that ORDER IS LOAD-BEARING (S11). `embedded_asset!` writes into
        // `EmbeddedAssetRegistry`, which `AssetPlugin` creates — registering earlier panics at startup
        // with "resource does not exist", which is a runtime failure no compile can catch. Measured:
        // the capture client exited 101 before its listener came up.
        .add_plugins((
            // THE FRAME'S ANATOMY (D8-8): the engine's frame-time diagnostic and its render
            // diagnostics (CPU and GPU time per render pass), read onto the terrain stamp.
            bevy::diagnostic::FrameTimeDiagnosticsPlugin::default(),
            RenderDiagSwitch,
            // ★ THE WINDOW'S ORDER RECORD (the move to Bevy 0.20, UP3 items 9–10): only under `VD_ORDER_RECORD`.
            order_record::OrderRecordPlugin,
            measure::RenderMeasurePlugin(render_measure),
            StarSkyShaderPlugin,
            MaterialPlugin::<StarSkyMaterial>::default(),
            // The ground's crossfade material (slice 8 step 3).
            LadderFadeShaderPlugin,
            sky::SkyLightRefreshPlugin,
            MaterialPlugin::<GroundMaterial>::default(),
            // The probe (slice 8p): Capture mode only — a window has no second picture.
            ProbeShaderPlugin,
            MaterialPlugin::<ProbeMaterial>::default(),
        ))
        .add_plugins(ImageCopyPlugin)
        // T1: the motion target's sentinel and, under the motion prepass, its readback.
        .add_plugins(motion_capture::MotionCapturePlugin {
            readback: render_measure.motion_prepass().is_some(),
        })
        .add_plugins((
            reconstruction::ReconstructionPlugin,
            points::PointsPlugin,
            eye_adaptation::EyeAdaptationPlugin,
            tree_pass::TreePassPlugin,
            render_picture::RenderPicturePlugin,
            clouds::CloudsPlugin,
        ))
        .add_plugins(far_trees::FarTreesPlugin)
        // ★ THE PACE (2026-09-23, the performance measurements): 60 Hz, so a headless flight
        // paces like a window; under `VD_CLIENT_UNPACED=1` the loop runs as fast as the work
        // allows, and the stamp's frame time is then the frame's own WORK and nothing else.
        // MEASURED before the switch: every stand's frame read 17–23 ms, a mix of the pace's
        // 16.7 ms and its misses, and the sheet's cost could not be read from it.
        .add_plugins(ScheduleRunnerPlugin::run_loop(if unpaced() {
            std::time::Duration::ZERO
        } else {
            std::time::Duration::from_secs_f64(1.0 / 60.0)
        }))
        // Headless: no window ⇒ no primary egui context; the offscreen camera owns its own.
        .add_systems(PreStartup, disable_primary_egui_context)
        .add_systems(Startup, (setup_capture, gpu_check::gpu_recipe_self_check))
        .add_systems(OffscreenEguiPass, hud_offscreen)
        .add_systems(
            Update,
            (
                // ★ S5 — the render frame first (`place_camera`), then the box-framing view gets the
                // last word on it (`frame_scene_camera`), then everything is placed relative to the
                // decided eye, then the depth planes are read off what was drawn.
                place_camera,
                frame_scene_camera,
                (
                    sync_world,
                    // Sync the realm boxes, then despawn the stub-world scaffolding once they exist —
                    // the SAME pair the windowed schedule runs. The capture path used to keep the
                    // ground plate + pillars forever, which parked a 500 m slab at the origin of every
                    // realm-scene capture and let the pixel gates pass on scaffold paint alone (batch
                    // review: the H2 confound). render_smoke (NO --realm-boxes) still keeps them: with
                    // no realm content the despawn is a no-op, so its content floor stands.
                    (sync_realm_boxes, despawn_reference_scaffold).chain(),
                    // ★ THE TERRAIN (slice 7): asks, harvests and places the chunks of every realm
                    // that stated a surface, after the boxes so it reads the same eye.
                    // ★ THE SKY (slice 8s): after the terrain listed the bodies and placed the sun,
                    // BEFORE the placement publishes the frame's stamp (the sky's row rides it).
                    (
                        relief::relief_pixel,
                        relief::contact_shadows,
                        terrain::sync_terrain,
                        sky::sync_sky,
                        sky::judge_sky_light,
                        terrain::place_chunks,
                        try_assets::place_mountains,
                        try_trees::place_trees,
                        try_grass::place_grass,
                        try_rocks::place_rocks,
                        snow_floor::snow_floor,
                        lightning::lightning,
                        terrain::read_season,
                        clouds::publish_cloud_frame,
                    )
                        .chain(),
                    // S11: the galaxy. Independent of the box/dot lanes — it re-spawns only on a
                    // crossing or a new catalogue, so it is not chained into their per-frame work.
                    sync_star_sky,
                    place_reference_scaffold,
                ),
                derive_camera_planes,
                // The probe camera takes the decided view and planes (slice 8p).
                follow_probe_camera,
            )
                .chain(),
        )
        .add_systems(Update, (serve_captures, exit_when_core_stops))
        .run()
}

/// Headless: stop bevy_egui auto-creating a primary (window) context — the offscreen
/// camera's `EguiSchedule` context is the only one.
fn disable_primary_egui_context(mut settings: ResMut<EguiGlobalSettings>) {
    settings.auto_create_primary_context = false;
}

/// Capture setup: the offscreen camera (renders to an Image, egui composited via the
/// multipass schedule) + the readback copier + the SHARED world.
fn setup_capture(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    render_device: Res<RenderDevice>,
    sky_config: Res<sky::SkyConfig>,
    render_measure: Res<measure::RenderMeasure>,
) {
    // ★ THE CAPTURE KEEPS ITS GRID (the temporal path's T2; the design §12.1): the render picture is
    // the reference view, and under the reconstruction with a render scale the DISPLAY picture grows to
    // that grid ÷ s. The probe takes the picture's path exactly — a display-size target whose top-left
    // grid its main pass draws, the same projection (the display's shape) and the same jitter — and
    // its file keeps the grid, the render picture's meter.
    let grid = capture_grid();
    let display = render_measure.capture_display(grid);
    let size = Extent3d {
        width: display.x,
        height: display.y,
        ..default()
    };
    let mut image = Image::new_target_texture(display.x, display.y, CAPTURE_FORMAT, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let handle = images.add(image);
    commands.insert_resource(RenderTargetImage(handle.clone()));
    commands.spawn(ImageCopier::new(
        handle.clone(),
        size,
        &render_device,
        COPIER_MAIN,
    ));
    // THE PROBE (slice 8p): the same format and size as the picture, its own copier slot, and a
    // camera that sees only the probe layer. sRGB like the picture: the probe material emits the
    // linear value whose stored byte is exact (see `probe.wesl`).
    let mut probe_image = Image::new_target_texture(display.x, display.y, CAPTURE_FORMAT, None);
    probe_image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let probe_handle = images.add(probe_image);
    commands.insert_resource(ProbeTargetImage(probe_handle.clone()));
    commands.spawn(ImageCopier::new(
        probe_handle.clone(),
        size,
        &render_device,
        COPIER_PROBE,
    ));
    let probe_cam = commands
        .spawn((
            Camera3d::default(),
            Camera {
                // Drawn before the picture's camera (a distinct order silences the ambiguity warning);
                // black is the probe's "nothing drew this pixel".
                order: -1,
                clear_color: ClearColorConfig::Custom(Color::BLACK),
                ..default()
            },
            Projection::Perspective(PerspectiveProjection::default()),
            Transform::from_translation(Vec3::ZERO).looking_at(Vec3::NEG_Z, Vec3::Y),
            RenderTarget::Image(probe_handle.into()),
            RenderLayers::layer(PROBE_LAYER),
            Tonemapping::None,
            DebandDither::Disabled,
            Msaa::Off,
            ProbeCam,
        ))
        .id();
    // ★ THE RENDER PICTURE FOR THE GATES (the temporal path's T2, §12.3): under the reconstruction the
    // frame's jittered picture before the history, through the gate's tone map, on the render grid beside
    // the probe, with a copier of its own.
    if render_measure.temporal {
        let mut render_image = Image::new_target_texture(grid.x, grid.y, CAPTURE_FORMAT, None);
        render_image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let render_handle = images.add(render_image);
        commands.insert_resource(render_picture::RenderPictureImage(render_handle.clone()));
        commands.spawn(ImageCopier::new(
            render_handle,
            Extent3d {
                width: grid.x,
                height: grid.y,
                ..default()
            },
            &render_device,
            COPIER_RENDER,
        ));
    }
    // Under the reconstruction the probe samples the render picture's points: the same jitter, and
    // under an up-scale the same drawn grid.
    if let Some(jitter) = render_measure.probe_jitter_bundle() {
        commands.entity(probe_cam).insert(jitter);
    }
    if display != grid {
        commands.entity(probe_cam).insert(measure::RenderGrid(grid));
    }
    let picture_cam = commands
        .spawn((
            Camera3d::default(),
            // The SAME projection the windowed camera declares — parity, so the two cameras cannot
            // diverge on a projection field. Both are rewritten every frame by `derive_camera_planes`
            // (S5): Bevy builds a reverse-Z INFINITE perspective, whose depth code is `near/z` and whose
            // relative resolution is therefore constant at every range, so the planes are a statement
            // about the picture rather than a clip distance anyone has to guess.
            Projection::Perspective(PerspectiveProjection::default()),
            Transform::from_translation(Vec3::ZERO).looking_at(Vec3::NEG_Z, Vec3::Y),
            // In Bevy 0.18 RenderTarget is a SEPARATE component (not a Camera field).
            RenderTarget::Image(handle.into()),
            // bevy_egui creates+manages a (non-primary) EguiContext on this entity and renders
            // its passes INTO this camera's image, so the readback composites scene + HUD.
            EguiSchedule::new(OffscreenEguiPass),
            FollowCam,
            // ★ STATED, NOT INHERITED (UP3 items 5–6): Bevy 0.18's default samples a pixel (the prepass bundle below
            // states its own, off, after it), and the tone curve and dither its `Camera3d` requires.
            Msaa::Sample4,
            tone_curve(),
            DebandDither::Enabled,
            // ★ STATED (the move to Bevy 0.20): linear blending, 0.18's only kind (the window camera's note).
            CompositingSpace::Linear,
        ))
        .id();
    if water_ssr_on() {
        commands
            .entity(picture_cam)
            .insert(bevy::pbr::ScreenSpaceTransmission::default());
    }
    // THE TEMPORAL PATH'S T0 (`measure`): the picture census runs here, on the picture's own camera.
    if let Some(prepass) = render_measure.prepass_bundle() {
        commands.entity(picture_cam).insert(prepass);
    }
    if let Some(motion) = render_measure.motion_prepass() {
        commands.entity(picture_cam).insert(motion);
    }
    if let Some(deferred) = render_measure.deferred_prepass() {
        commands.entity(picture_cam).insert(deferred);
    }
    if let Some(reconstruction) = render_measure.reconstruction_bundle() {
        commands.entity(picture_cam).insert(reconstruction);
    }
    if display != grid {
        commands
            .entity(picture_cam)
            .insert(measure::RenderGrid(grid));
    }
    // ★ THE SKY NEEDS HDR (slice 8s): the same pair the window's camera gets, and the dome as the
    // ambient light instead of the engine's grey. The probe camera never gets the sky.
    if sky_config.enabled {
        commands
            .entity(picture_cam)
            .insert((bevy::post_process::bloom::Bloom::NATURAL, bevy::camera::Hdr));
        commands.insert_resource(bevy::light::GlobalAmbientLight::NONE);
    }
    setup_world(&mut commands, &mut meshes, &mut materials);
}

/// ★ THE CLEAN CAPTURE (`VD_CAPTURE_CLEAN=1`, a capture's switch, never the product's; ruling B225's renders): the
/// capture leaves out the dev text and the ruler ball, so a picture shows the world alone. Off, the capture is the one
/// the pixel gates were measured against, byte for byte.
pub(crate) fn capture_clean() -> bool {
    static CLEAN: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("VD_CAPTURE_CLEAN").is_ok_and(|v| v == "1"));
    *CLEAN
}

/// The offscreen HUD: draw into the (non-primary) egui context bound to the Image camera.
fn hud_offscreen(
    mut ctx: Single<&mut EguiContext, Without<PrimaryEguiContext>>,
    net: Res<Net>,
    terrain: Option<Res<terrain::Terrain>>,
) {
    draw_loading(ctx.get_mut(), terrain.as_deref());
    if !capture_clean() {
        draw_hud(ctx.get_mut(), &net);
    }
}

/// ★ THE LOADING SCREEN (ruling B86 item 6; the owner: "put player at the starting position immediately, so whole
/// loading machinery can kick in, but show the loading screen over the gameplay in the meanwhile"): from the login until
/// the ground in view is complete (`Terrain::ground_ready`: every body the eye descends landed, no coarse stand-in and
/// nothing on the rough ground), a dark layer over the running game with the ground's progress. Under the dev text and
/// the pilot's panel, which stay readable; in the window and the capture alike. No teleport and no login path of its
/// own: the game runs under it exactly as in play.
///
/// **Example.** A player logs in aboard a hull over the home belt: the screen reads "Loading the ground" while the
/// planet's shard ships the tiles and the client builds its chunks, and goes the frame the last coarse stand-in has sunk.
///
/// `VD_LOADING_SCREEN=0` (a dev switch for pictures) leaves the screen out: an eye 300 km up holds its pieces on the rough
/// ground until the advance calculation (B86 item 6, not built) has solved the fine tiles of the whole disc it sees.
fn draw_loading(ctx: &egui::Context, terrain: Option<&terrain::Terrain>) {
    static SHOWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let shown =
        *SHOWN.get_or_init(|| std::env::var("VD_LOADING_SCREEN").map_or(true, |v| v.trim() != "0"));
    if !shown || terrain.is_some_and(|t| t.ground_ready) {
        return;
    }
    let (resident, wanted) = terrain.map_or((0, 0), |t| t.ground_progress);
    let share = if wanted > 0 {
        resident as f32 / wanted as f32
    } else {
        0.0
    };
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("vd_loading"),
    ));
    let screen = ctx.viewport_rect();
    painter.rect_filled(screen, 0.0, egui::Color32::from_rgb(14, 15, 19));
    let centre = screen.center();
    painter.text(
        centre - egui::vec2(0.0, 28.0),
        egui::Align2::CENTER_CENTER,
        "Loading the ground",
        egui::FontId::proportional(28.0),
        egui::Color32::from_gray(225),
    );
    let bar = egui::Rect::from_center_size(
        centre + egui::vec2(0.0, 16.0),
        egui::vec2(screen.width() * 0.4, 6.0),
    );
    painter.rect_filled(bar, 3.0, egui::Color32::from_gray(50));
    let mut done = bar;
    done.set_width(bar.width() * share.clamp(0.0, 1.0));
    painter.rect_filled(done, 3.0, egui::Color32::from_rgb(200, 150, 90));
    painter.text(
        centre + egui::vec2(0.0, 40.0),
        egui::Align2::CENTER_CENTER,
        format!("{resident} of {wanted} pieces of ground"),
        egui::FontId::proportional(14.0),
        egui::Color32::from_gray(150),
    );
}

/// ★ WHETHER FRAME `frame` SERVES A CONVERGED STILL asked at frame `asked_at` (the design §12.2): drawn at
/// least the converged count of frames after the tool's reset, which the ask raised, at the first phase of
/// a jitter cycle — so every run serves the same clock; any frame after the ask where the reconstruction
/// does not run.
fn converged_frame(
    frame: u64,
    asked_at: u64,
    reconstruction: Option<vd_devproto::DevReconstruction>,
) -> bool {
    match reconstruction {
        None => frame >= asked_at,
        Some(r) => {
            let needed = vd_client::reconstruction::converged_frames(
                r.phases,
                &vd_client::reconstruction::ReconstructionSettings::PROPOSED,
            );
            (frame >= asked_at + u64::from(needed))
                & (r.clock >= needed)
                & r.clock.is_multiple_of(r.phases.max(1))
        }
    }
}

#[cfg(test)]
mod converged_still_tests {
    /// ★ THE CONVERGED STILL'S FRAME (T2, the design §12.2): 64 frames past the reset at the cycle's first
    /// phase; not before the count, not off the phase, not a frame older than the ask; without the
    /// reconstruction any frame after the ask.
    #[test]
    fn a_converged_still_is_served_at_the_first_phase_past_the_count() {
        let row = |clock: u32, phases: u32| {
            Some(vd_devproto::DevReconstruction {
                clock,
                phases,
                ..Default::default()
            })
        };
        assert!(super::converged_frame(1064, 1000, row(64, 8)));
        assert!(super::converged_frame(1100, 1000, row(64, 32)));
        // Off the cycle's first phase, short of the count, or too soon after the ask.
        assert!(!super::converged_frame(1065, 1000, row(65, 8)));
        assert!(!super::converged_frame(1064, 1000, row(56, 8)));
        assert!(!super::converged_frame(1063, 1000, row(64, 8)));
        // No reconstruction: any frame at or after the ask.
        assert!(super::converged_frame(1000, 1000, None));
        assert!(!super::converged_frame(999, 1000, None));
    }
}

/// Serve at most one capture per frame: keep the freshest readback of the picture AND of the probe
/// (slice 8p — paired by the frame stamp the copier carries, so both PNGs show one frame), and once
/// a job is pending AND a pair RENDERED AFTER THE REQUEST exists, strip the row-padding, write the
/// PNGs, reply.
///
/// ★ A CAPTURE SHOWS A FRAME AT OR AFTER ITS REQUEST. The readback runs one or two frames behind the
/// world (pipelined rendering), and this used to serve the LATEST readback — a frame older than the
/// request. MEASURED on the first stamped hill picture (slice 8p): the gate waited until no chunk was
/// pending, asked for the picture, and the picture showed three chunks still pending and a black
/// gap on the ridge — the frame before the wait was satisfied. A job now remembers the frame it
/// arrived in and is served only by a readback stamped at or after it.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources
fn serve_captures(
    mut cfg: ResMut<CaptureCfg>,
    chan: Res<CaptureChannel>,
    receiver: Res<MainWorldReceiver>,
    target: Res<RenderTargetImage>,
    probe_target: Option<Res<ProbeTargetImage>>,
    render_target: Option<Res<render_picture::RenderPictureImage>>,
    images: Res<Assets<Image>>,
    net: Res<Net>,
    render_measure: Res<measure::RenderMeasure>,
    mut latest: Local<Readbacks>,
    mut pending: Local<Option<(CaptureJob, u64)>>,
    mut served_at: Local<Option<u64>>,
    mut tool_reset: ResMut<reconstruction::ToolReset>,
) {
    cfg.frame += 1;
    // THE RING IS KEPT ONLY AROUND A CAPTURE: while a job is pending, or within a ring's worth of
    // frames after the last served one (a pair's second frame is asked for by then); otherwise a
    // slot holds its freshest readback alone (MEASURED: a full ring is 62 MB of the client's
    // memory, held for nothing between captures).
    let keep = if pending.is_some()
        || served_at.is_some_and(|f| u64::from(cfg.frame).saturating_sub(f) <= READBACK_RING as u64)
    {
        READBACK_RING
    } else {
        1
    };
    while let Ok((slot, frame, stamp, data)) = receiver.try_recv() {
        let ring = &mut latest[usize::from(slot)];
        ring.push_back((frame, stamp, data));
        while ring.len() > keep {
            ring.pop_front();
        }
    }
    if pending.is_none()
        && let Ok(job) = chan.0.try_recv()
    {
        // ★ THE CONVERGED STILL (the design §12.2): the history restarts once, now (the tool's reset).
        tool_reset.0 += u64::from(job.converge);
        *pending = Some((job, u64::from(cfg.frame)));
    }
    let Some((job_ref, asked_at)) = pending.as_ref() else {
        return;
    };
    if cfg.frame < CAPTURE_PRE_ROLL {
        return;
    }
    // THE FRAME TO SERVE: the exact one the job names, or the freshest rendered at or after the
    // request. An exact frame the ring has already dropped is refused.
    let main = &latest[usize::from(COPIER_MAIN)];
    let newest = main.back().map(|(f, _, _)| *f);
    let served = match job_ref.exact_frame {
        Some(exact) => match main.iter().find(|(f, _, _)| *f == exact) {
            Some(hit) => Some(hit.clone()),
            None if newest.is_some_and(|n| n > exact) => {
                let Some((job, _)) = pending.take() else {
                    return;
                };
                let _ = job.reply.send(Err(format!(
                    "the exact frame {exact} has left the readback ring (newest {newest:?})"
                )));
                return;
            }
            None => None,
        },
        None if job_ref.converge => main
            .iter()
            .find(|(f, stamp, _)| {
                converged_frame(*f, *asked_at, stamp.as_ref().and_then(|s| s.reconstruction))
            })
            .cloned(),
        // ★ AROUND THE NEXT SCENE SWAP: the first frame past the stated swap count, less the frames
        // before it the job asks for (the oldest the ring still holds, if the ring is shorter).
        None if job_ref.after_swap.is_some() => job_ref.after_swap.and_then(|(count, before)| {
            let swap = main
                .iter()
                .find(|(_, stamp, _)| stamp.as_ref().is_some_and(|s| s.scene_swaps > count))?
                .0;
            let start = swap.saturating_sub(before);
            main.iter().find(|(f, _, _)| *f >= start).cloned()
        }),
        None => main.back().filter(|(f, _, _)| *f >= *asked_at).cloned(),
    };
    let Some((frame, stamp, bytes)) = served else {
        return; // the frame it asked for is still in flight — keep the job pending
    };
    // The probe of the SAME frame, when a probe target exists; the two copies are sent back to
    // back, so the ring holds it at the same drain or the next.
    let probe_bytes = match &probe_target {
        Some(_) => match latest[usize::from(COPIER_PROBE)]
            .iter()
            .find(|(f, _, _)| *f == frame)
        {
            Some((_, _, data)) => Some(data.clone()),
            None => return,
        },
        None => None,
    };
    // THE MOTION of the SAME frame under the motion prepass (T1): the motion target and the depth,
    // read back after the frame's own passes (`motion_capture`); an empty readback writes no file.
    let motion_bytes = match render_measure.motion_prepass() {
        Some(_) => match latest[usize::from(COPIER_MOTION)]
            .iter()
            .find(|(f, _, _)| *f == frame)
        {
            Some((_, _, data)) => Some(data.clone()),
            None => return,
        },
        None => None,
    };
    // THE RENDER PICTURE of the SAME frame under the reconstruction (T2): the gates' seam reading.
    let render_bytes = match &render_target {
        Some(_) => match latest[usize::from(COPIER_RENDER)]
            .iter()
            .find(|(f, _, _)| *f == frame)
        {
            Some((_, _, data)) => Some(data.clone()),
            None => return,
        },
        None => None,
    };
    let Some((job, _)) = pending.take() else {
        return;
    };
    *served_at = Some(u64::from(cfg.frame));
    // The serve counter: every served job takes a number, written or not (the fallback stem).
    let shot = cfg.shot;
    // Organize captures by kind: screenshots under `shots/`, record frames under `frames/`
    // (the manifest stores these run-relative paths). The requester usually supplies the
    // stem (a screenshot label, or `<base>-NNNN` per record frame); the shot counter is the
    // fallback.
    let fallback = match job.kind {
        CaptureKind::Screenshot => format!("shot-{shot:04}"),
        CaptureKind::Frame => format!("frame-{shot:04}"),
    };
    let stem = job.label.clone().unwrap_or(fallback);
    // The ONE Tier-A derivation of a capture's on-disk identity: kind → shots/|frames/, the
    // agent-supplied stem SANITIZED (a slashed/`..` label is contained to one component, so
    // it can never escape the run dir or desync the PNG↔state pairing).
    let rel = capture_rel_path(job.kind, &stem);
    let path = cfg.runs_dir.join(&rel);
    // Sample the alignment from the render snapshot AT serve time (not a dev-side
    // post-roundtrip poll), so the manifest tick identifies the captured world.
    let now_s = net.started_at.elapsed().as_secs_f64();
    let snap = net.snapshot.load();
    let result = CaptureResult {
        path: path.display().to_string(),
        rel_path: rel.clone(),
        freshest_tick: snap.freshest_tick(),
        cursor: snap.cursor(now_s),
        frame,
        stamp: stamp.map(|s| (*s).clone()),
    };
    cfg.shot += 1;
    // THE ENCODE OFF THE MAIN THREAD (slice 8 step 6): a PNG of the picture took the frame
    // thirty milliseconds on this thread — MEASURED on the walk leg with a pair every two
    // seconds, 51 → 42 frames a second. The image's shape is read here; the padding strip, the
    // encode and the write run on their own thread, which answers the job when the files exist.
    let picture = images.get(&target.0).cloned();
    let probe_image = probe_target
        .as_ref()
        .and_then(|p| images.get(&p.0).cloned());
    let render_image = render_target
        .as_ref()
        .and_then(|r| images.get(&r.0).cloned());
    let probe_path = cfg.runs_dir.join(probe_rel_for(&rel));
    let motion_path = cfg.runs_dir.join(motion_rel_for(&rel));
    let render_path = cfg
        .runs_dir
        .join(vd_client_harness::capture::render_rel_for(&rel));
    // The motion target is the picture camera's own: the picture's (display) size.
    let copied = picture.as_ref().map(|p| p.texture_descriptor.size);
    // ★ THE EARLY ANSWER (`CaptureJob::written`): the frame is served, so a consecutive record may ask
    // for the next one now; the files' outcome follows on the job's own sender.
    let CaptureJob {
        reply,
        written: files_done,
        ..
    } = job;
    if files_done.is_some() {
        let _ = reply.send(Ok(result.clone()));
    }
    std::thread::spawn(move || {
        let written = write_capture_png(&path, picture.as_ref(), &bytes, true, None)
            .and_then(|()| {
                match probe_bytes {
                    // The probe beside the picture — the Tier-A pairing rule names its path — on the
                    // render grid (its top-left, all of it without an up-scale).
                    Some(data) => write_capture_png(
                        &probe_path,
                        probe_image.as_ref(),
                        &data,
                        false,
                        Some(capture_grid()),
                    ),
                    None => Ok(()),
                }
            })
            .and_then(|()| match (motion_bytes, copied) {
                (Some(data), Some(copied)) => write_motion_file(&motion_path, &data, copied),
                _ => Ok(()),
            })
            .and_then(|()| match render_bytes {
                // The render picture beside the picture (T2), by the same pairing rule.
                Some(data) => {
                    write_capture_png(&render_path, render_image.as_ref(), &data, false, None)
                }
                None => Ok(()),
            });
        match &written {
            Ok(()) => tracing::info!(path = %result.path, "capture written"),
            Err(e) => tracing::warn!(error = %e, "capture failed"),
        }
        match files_done {
            Some(done) => {
                let _ = done.send(written);
            }
            None => {
                let _ = reply.send(written.map(|()| result));
            }
        }
    });
}

/// ★ THE MOTION FILE (T1): the copier's padded motion and depth, written as the motion census reads
/// them. The motion target is the picture camera's own, `copied` in size (the display picture's);
/// the file keeps the RENDER grid, its top-left 1 284 × 720 (the design §12.1), which is all of it
/// without an up-scale. An empty readback (no copy this frame) writes nothing, and the gate names the
/// missing file.
fn write_motion_file(path: &std::path::Path, raw: &[u8], copied: Extent3d) -> Result<(), String> {
    use vd_client_harness::motion_census::{MOTION_TEXEL_BYTES, MotionPicture};
    if raw.is_empty() {
        tracing::warn!(path = %path.display(), "no motion was copied for this frame");
        return Ok(());
    }
    let padded_row =
        RenderDevice::align_copy_bytes_per_row(copied.width as usize * MOTION_TEXEL_BYTES);
    let picture = MotionPicture::from_padded_window(
        capture_grid().x,
        capture_grid().y,
        copied.height,
        padded_row,
        raw,
    )
    .ok_or_else(|| "the motion readback does not hold the render grid".to_owned())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, picture.to_bytes()).map_err(|e| e.to_string())
}

/// Strip the 256-byte row padding from the raw readback bytes and encode a PNG to `path`; the
/// image is the offscreen target's own (its format and its size name the rows), cloned for the thread.
/// With `keep`, only the image's top-left `keep` rectangle is written (the probe's render grid).
///
/// ★ G-ALPHA (the temporal path's T2; the design §7.7 and §12.1) when `check_alpha`: every pixel of
/// the display picture must be opaque, because the saved PNG keeps all four channels and a sky pixel
/// with alpha nought would show the viewer's background in the owner's pictures. A picture that fails
/// is still written, and the log names the count.
fn write_capture_png(
    path: &std::path::Path,
    img: Option<&Image>,
    raw: &[u8],
    check_alpha: bool,
    keep: Option<UVec2>,
) -> Result<(), String> {
    let img = img.ok_or("offscreen image missing")?;
    let pixel_size = img
        .texture_descriptor
        .format
        .pixel_size()
        .map_err(|e| e.to_string())?;
    let size = img.texture_descriptor.size;
    let kept = keep.map_or(UVec2::new(size.width, size.height), |k| {
        k.min(UVec2::new(size.width, size.height))
    });
    let copied_row = size.width as usize * pixel_size;
    let row_bytes = kept.x as usize * pixel_size;
    let aligned = RenderDevice::align_copy_bytes_per_row(copied_row);
    let unpadded: Vec<u8> = if (row_bytes == aligned) & (kept.y == size.height) {
        raw.to_vec()
    } else {
        raw.chunks(aligned)
            .take(kept.y as usize)
            .flat_map(|row| &row[..row_bytes.min(row.len())])
            .copied()
            .collect()
    };
    if check_alpha && pixel_size == 4 {
        let clear = unpadded.chunks_exact(4).filter(|p| p[3] != u8::MAX).count();
        if clear > 0 {
            tracing::warn!(path = %path.display(), pixels = clear, "G-ALPHA: pixels of the display picture are not opaque");
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut copy = img.clone();
    copy.texture_descriptor.size = Extent3d {
        width: kept.x,
        height: kept.y,
        ..default()
    };
    copy.data = Some(unpadded);
    let dynamic = copy.try_into_dynamic().map_err(|e| e.to_string())?;
    dynamic.to_rgba8().save(path).map_err(|e| e.to_string())?;
    Ok(())
}

// ---- render-world image copy (ported verbatim-ish from the bevy headless_renderer
// ---- example via the spike; .unwrap()/.expect()/panic! replaced by guards for -D warnings).
struct ImageCopyPlugin;
impl Plugin for ImageCopyPlugin {
    fn build(&self, app: &mut App) {
        let (sender, receiver) = crossbeam_channel::unbounded();
        let render_app = app
            .insert_resource(MainWorldReceiver(receiver))
            .sub_app_mut(RenderApp);
        // Since Bevy 0.20 the copy is a root system after the cameras (in the frame's own commands).
        render_app.add_systems(
            bevy::render::renderer::RenderGraph,
            image_copy
                .in_set(bevy::render::renderer::RenderGraphSystems::Render)
                .after(bevy::core_pipeline::schedule::camera_driver),
        );
        render_app
            .insert_resource(RenderWorldSender(sender))
            .add_systems(ExtractSchedule, image_copy_extract)
            .add_systems(
                Render,
                receive_image_from_buffer.after(RenderSystems::Render),
            );
    }
}

/// The copiers extracted this render frame, with the main-world frame they were extracted at (so
/// the picture's and the probe's readbacks of one frame pair up in `serve_captures`).
#[derive(Clone, Default, Resource)]
struct ImageCopiers {
    copiers: Vec<ImageCopier>,
    frame: u64,
    stamp: Option<Arc<vd_devproto::DevTerrainStamp>>,
}

#[derive(Clone, Component)]
struct ImageCopier {
    buffer: Buffer,
    enabled: Arc<AtomicBool>,
    src_image: Handle<Image>,
    /// Which readback this is: `COPIER_MAIN`, `COPIER_PROBE` or `COPIER_RENDER`.
    slot: u8,
}

impl ImageCopier {
    fn new(
        src_image: Handle<Image>,
        size: Extent3d,
        render_device: &RenderDevice,
        slot: u8,
    ) -> ImageCopier {
        let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row(size.width as usize) * 4;
        let buffer = render_device.create_buffer(&BufferDescriptor {
            label: None,
            size: padded_bytes_per_row as u64 * size.height as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ImageCopier {
            buffer,
            src_image,
            enabled: Arc::new(AtomicBool::new(true)),
            slot,
        }
    }

    fn enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }
}

fn image_copy_extract(
    mut commands: Commands,
    image_copiers: Extract<Query<&ImageCopier>>,
    cfg: Extract<Option<Res<CaptureCfg>>>,
    net: Extract<Option<Res<Net>>>,
) {
    commands.insert_resource(ImageCopiers {
        copiers: image_copiers.iter().cloned().collect(),
        frame: cfg.as_ref().map_or(0, |c| u64::from(c.frame)),
        // THE TERRAIN STAMP of this very frame (slice 8 step 6), THE PUBLISHED ONE: the extract
        // runs after every main-world system of the frame — the placement that completed the
        // stamp AND the overlay that wrote its rectangle on it — so the stamp beside the pixels
        // is the frame's whole stamp. MEASURED with the resource's copy instead: the overlay's
        // rectangle read zero on every recorded frame, the judge masked nothing, and the
        // readouts that change while a hull turns set the turning leg's floor at 70 levels.
        stamp: net.as_ref().and_then(|n| {
            n.terrain_stamp
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .map(Arc::new)
        }),
    });
}

/// ★ THE CAPTURE'S COPY: every enabled copier's image into its buffer, in the frame's own commands.
fn image_copy(
    image_copiers: Option<Res<ImageCopiers>>,
    gpu_images: Option<Res<RenderAssets<bevy::render::texture::GpuImage>>>,
    mut ctx: RenderContext,
) {
    let (Some(image_copiers), Some(gpu_images)) = (image_copiers, gpu_images) else {
        return;
    };
    for image_copier in image_copiers.copiers.iter() {
        if !image_copier.enabled() {
            continue;
        }
        let Some(src_image) = gpu_images.get(&image_copier.src_image) else {
            continue;
        };
        let format = src_image.texture_descriptor.format;
        let size = src_image.texture_descriptor.size;
        let block_dimensions = format.block_dimensions();
        let Some(block_size) = format.block_copy_size(None) else {
            continue;
        };
        let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row(
            (size.width as usize / block_dimensions.0 as usize) * block_size as usize,
        );
        let Some(bytes_per_row) = std::num::NonZero::<u32>::new(padded_bytes_per_row as u32) else {
            continue;
        };
        // ★ THE COPY RIDES THE FRAME'S OWN COMMANDS (2026-09-29, the temporal path's T1): it is
        // recorded into the graph's own encoder, after the camera driver, so the queue runs it
        // after this frame's passes and it copies THIS frame's pixels. The headless example's own
        // encoder, submitted at once, ran BEFORE the frame's passes, so every capture held the
        // frame before its stamp. MEASURED on the turning leg (2026-09-29): in all 30
        // pairs of consecutive frames, the SECOND frame's probe matched the FIRST frame's depth
        // exactly (0 ground pixels off; the depth copied in the frame's own stream, T1), and
        // missed its own frame's depth by 25–121 ground pixels along every ridge.
        ctx.command_encoder().copy_texture_to_buffer(
            src_image.texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &image_copier.buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row.into()),
                    rows_per_image: None,
                },
            },
            size,
        );
    }
}

fn receive_image_from_buffer(
    image_copiers: Res<ImageCopiers>,
    render_device: Res<RenderDevice>,
    sender: Res<RenderWorldSender>,
    readout: Option<Res<reconstruction::ReconstructionReadout>>,
) {
    // THE FRAME'S RECONSTRUCTION ROW (the temporal path's T2) rides the frame's own stamp: the jitter
    // this very frame's render picture sampled, its sizes and the history's restarts (the gates, §12.3).
    let stamp = match (image_copiers.stamp.clone(), readout.and_then(|r| r.0)) {
        (Some(stamp), Some(row)) => {
            let mut with_row = (*stamp).clone();
            with_row.reconstruction = Some(row);
            Some(Arc::new(with_row))
        }
        (stamp, _) => stamp,
    };
    for image_copier in image_copiers.copiers.iter() {
        if !image_copier.enabled() {
            continue;
        }
        let buffer_slice = image_copier.buffer.slice(..);
        let (tx, rx) = crossbeam_channel::bounded(1);
        buffer_slice.map_async(MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if render_device.poll(PollType::wait_indefinitely()).is_err() {
            continue;
        }
        if !matches!(rx.recv(), Ok(Ok(()))) {
            continue;
        }
        // wgpu 30: the mapped range is a result; a refused range sends no picture for the frame.
        let Ok(bytes) = buffer_slice.get_mapped_range().map(|bytes| bytes.to_vec()) else {
            image_copier.buffer.unmap();
            continue;
        };
        let _ = sender.send((image_copier.slot, image_copiers.frame, stamp.clone(), bytes));
        image_copier.buffer.unmap();
    }
}

#[cfg(test)]
mod frame_moment_tests {
    use super::*;
    use vd_client::net::{ClientPhase, CloseCause};
    use vd_client::pictures::Pictures;
    use vd_client::render_clock::RenderClock;
    use vd_client::tuning::ClientInterpTuning;
    use vd_core::geometry::Boundary;
    use vd_core::pose::{FrameRef, StampedPose};
    use vd_wire::channels::SceneRow;

    /// A snapshot whose one drawn realm, the hull (a 12 × 6 × 40 m box), stands at `at` in the
    /// origin's frame, composed in `origin`.
    fn snapshot_with_hull(
        origin: RealmId,
        frame: FrameRef,
        hull: RealmId,
        at: DVec3,
    ) -> RenderSnapshot {
        let row = SceneRow {
            realm: hull,
            parent: Some(RealmId::Planet(42)),
            pose: StampedPose::at_rest(frame, at, vd_core::UniverseTick(100)),
            bag: vd_core::look::look_bag(&Boundary::Aabb {
                half: DVec3::new(6.0, 3.0, 20.0),
            }),
        };
        let mut pictures = Pictures::default();
        assert_eq!(pictures.on_level(origin, 1, &[row]), Ok(true));
        RenderSnapshot::new(
            pictures,
            RenderClock::new(ClientInterpTuning::DEFAULT),
            ClientPhase::Active,
        )
    }

    /// The core's handle, holding `published` as its newest snapshot.
    fn net_holding(published: RenderSnapshot) -> Net {
        let (input, _) = std::sync::mpsc::sync_channel(1);
        Net {
            snapshot: Arc::new(ArcSwap::from_pointee(published)),
            input,
            dropped: Arc::default(),
            stars_drawn: Arc::default(),
            terrain_drawn: Arc::default(),
            terrain_pending: Arc::default(),
            camera_mode: Arc::default(),
            star_probe: Arc::default(),
            terrain_stamp: Arc::default(),
            fine_eyes: Arc::default(),
            tool_looks: Arc::default(),
            stamp_reads: Arc::default(),
            core_alive: Arc::new(AtomicBool::new(true)),
            started_at: Instant::now(),
        }
    }

    /// ★ G-WINDOW-SAYS-WHY (ruling PH83; the step 1 plan's §3.118 item 3 (p)): the window stays only where it has a
    /// cause to tell: the gateway or the link ended the session. It ends where the player left and where the core died.
    /// A headless capture ends in each of these cases, so of the two systems below both ask for the end, the capture's
    /// alone, or none.
    #[test]
    fn g_window_says_why_only_a_cause_to_tell_keeps_the_window() {
        let rows = [
            (true, None),
            (false, None),
            (false, Some(CloseCause::Left)),
            (
                false,
                Some(CloseCause::Gateway("the world is full".to_owned())),
            ),
            (false, Some(CloseCause::LinkLost)),
        ];
        let seen = rows.map(|(runs, cause)| {
            let last = RenderSnapshot::new(
                Pictures::default(),
                RenderClock::new(ClientInterpTuning::DEFAULT),
                ClientPhase::Closed,
            );
            let net = net_holding(last.with_close_cause(cause));
            net.core_alive.store(runs, Ordering::Release);
            let speaks = net.closing_words().is_some();
            let mut app = App::new();
            app.insert_resource(net)
                .add_systems(Update, (close_or_say_why, exit_when_core_stops));
            app.update();
            (speaks, app.world().resource::<Messages<AppExit>>().len())
        });
        assert_eq!(
            seen,
            [(false, 0), (false, 2), (false, 2), (true, 1), (true, 1)],
            "[G-WINDOW-SAYS-WHY] for a core that runs, one that died, a player who left, a gateway that ended the \
             session and a link that ended: whether the window has words, and how many of the two apps end"
        );
    }

    /// ★ G-WINDOW-LOOKS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18; written before its run): the window's
    /// part of "the view and the body are one". The line loses a player's look of 60 pixels of the mouse. Required: a second
    /// after the mouse came to rest the window says the same look again, once, and the view does not turn by it; a tool's look
    /// turns the view, and nobody says it again; and `L` turns the view and the body to the nose by one look.
    ///
    /// PREDICTED on the window before: FAILS at each of the three: it says no look again, a tool's look leaves the view where it
    /// was, and `L` reads the delivered facing.
    ///
    /// **Example.** A player turns to a station, and the net drops that datagram. A second later `W` goes to the station.
    #[test]
    fn g_window_looks_the_server_hears_again_what_the_line_lost() {
        use vd_core::kinematics::orient_in_frame;
        use vd_core::{TickId, UniverseTick};
        use vd_wire::channels::{
            EntitySnap, RealmSnap, RealmSnapshotDatagram, SnapshotDatagram, SubId,
        };
        const ME: EntityId = EntityId(77);
        let (home, planet) = (RealmId::System(7), RealmId::Planet(3));
        let rests = |tick| {
            let frame = FrameRef::SystemSpace { system_seed: 7 };
            StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(tick))
        };
        let mut pictures = Pictures::default();
        pictures.set_own_entity(ME);
        pictures.set_tick_hz(20.0);
        let rows = [(home, None), (planet, Some(home))].map(|(realm, parent)| SceneRow {
            realm,
            parent,
            pose: rests(100),
            bag: vd_core::look::look_bag(&Boundary::Shell { r: 10.0 }),
        });
        assert_eq!(pictures.on_level(home, 1, &rows), Ok(true));
        let last = RenderSnapshot::new(
            Pictures::default(),
            RenderClock::new(ClientInterpTuning::DEFAULT),
            ClientPhase::Active,
        );
        let (input, says) = std::sync::mpsc::sync_channel(8);
        let net = Net {
            input,
            ..net_holding(last)
        };
        let tool_looks = Arc::clone(&net.tool_looks);
        let mut app = App::new();
        app.insert_resource(net)
            .insert_resource(CameraState::at_the_start())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .add_systems(Update, input_system);
        // The ticks from `from` on, with the body at `look`, and one frame of the window in each: every look that the window says,
        // and the camera's look behind them.
        let mut goes = |app: &mut App, ticks: std::ops::Range<u64>, look: [f64; 2]| {
            for tick in ticks {
                let (sub, at) = (SubId(0), UniverseTick(tick));
                pictures.on_poses(RealmSnapshotDatagram {
                    sub,
                    frame_id: tick,
                    source_tick: TickId(tick),
                    universe_tick: at,
                    origin_epoch: 1,
                    sky_anchor: None,
                    realms: vec![RealmSnap {
                        realm: planet,
                        frame: rests(tick).frame,
                        pose: rests(tick),
                    }],
                });
                let mut pose = rests(tick);
                pose.orient = orient_in_frame(DVec3::Y, look[0], look[1]);
                let figure = SnapshotDatagram {
                    sub,
                    frame_id: tick,
                    source_tick: TickId(tick),
                    universe_tick: at,
                    entities: vec![EntitySnap { entity: ME, pose }],
                };
                pictures.on_figures(&BTreeSet::from([sub]), figure);
                let moment = tick.saturating_sub(3).max(100) as f64;
                let mut camera = app.world_mut().resource_mut::<CameraState>();
                camera.cam.follow(&pictures.drawn_at(moment));
                app.update();
            }
            let cam = app.world().resource::<CameraState>().cam;
            let said: Vec<InputAction> = says.try_iter().collect();
            (said, [cam.yaw, cam.pitch])
        };
        let near = |one: [f64; 2], other: [f64; 2]| {
            (one[0] - other[0]).hypot(one[1] - other[1]) < 1.0e-6
        };
        assert_eq!(goes(&mut app, 100..104, [0.0; 2]), (vec![], [0.0; 2]));

        // The mouse turns, and the line loses that look.
        let InputAction::Look(look) = mouse_look(60.0, 20.0) else {
            unreachable!("the mouse gives a look")
        };
        let turned = look.map(f64::from);
        app.world_mut().resource_mut::<AccumulatedMouseMotion>().delta = Vec2::new(60.0, 20.0);
        app.update();
        app.world_mut().resource_mut::<AccumulatedMouseMotion>().delta = Vec2::ZERO;
        let (said, view) = goes(&mut app, 104..140, [0.0; 2]);
        let looks: Vec<[f64; 2]> = said
            .iter()
            .filter_map(|action| match action {
                InputAction::Look(look) => Some(look.map(f64::from)),
                _ => None,
            })
            .collect();
        assert_eq!((said.len(), looks.len()), (2, 2), "[G-WINDOW-LOOKS] {said:?}");
        assert!(looks.iter().all(|look| near(*look, turned)), "[G-WINDOW-LOOKS] {looks:?} for {turned:?}");
        assert!(near(view, turned), "[G-WINDOW-LOOKS] the view turned by itself: {view:?}");

        // The server heard it now. Then a tool turns the body.
        let (said, view) = goes(&mut app, 140..184, turned);
        assert_eq!(said, vec![]);
        assert!(near(view, turned), "{view:?}");
        *tool_looks.lock().expect("nobody panicked with it") = [0.5, 0.25];
        let with_the_tool = [turned[0] + 0.5, turned[1] + 0.25];
        let (said, view) = goes(&mut app, 184..224, with_the_tool);
        assert_eq!(said, vec![], "[G-WINDOW-LOOKS] a tool's look was said again");
        assert!(near(view, with_the_tool), "[G-WINDOW-LOOKS] the view behind a tool's look: {view:?}");

        // `L`: one look to the nose, for the view and for the body.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyL);
        app.update();
        let (said, view) = goes(&mut app, 224..224, [0.0; 2]);
        assert_eq!(said.len(), 1, "[G-WINDOW-LOOKS] {said:?}");
        let to_nose = with_the_tool.map(|angle| -angle);
        assert!(matches!(said[0], InputAction::Look(look) if near(look.map(f64::from), to_nose)), "{said:?}");
        assert!(near(view, [0.0; 2]), "[G-WINDOW-LOOKS] the view behind `L`: {view:?}");
    }

    /// ★ THE BOXES ARE PLACED FROM THE FRAME'S MOMENT (2026-10-02, G-CROSSING at the boarding): the
    /// snapshot the camera was placed from, never a newer one the core published since. MEASURED
    /// before: at a boarding the core published the hull's level between `place_camera`'s load and
    /// this system's own load, and the hull's box was placed in the hull's frame around an eye still
    /// standing in the planet's — 6 000 km off for one frame.
    ///
    /// **Example.** The camera stands in the planet's picture, the hull's box 30 m ahead of the eye.
    /// The core has just published the hull's own level (the hull at its own centre). The box stays
    /// 30 m ahead this frame; the next frame's camera takes the hull's level and the box with it.
    #[test]
    fn the_boxes_are_placed_from_the_frames_moment_not_a_newer_snapshot() {
        let planet = RealmId::Planet(42);
        let hull = RealmId::Ship(vd_core::ids::EntityId::pack(
            vd_core::entity_kind::EntityKind::Ship,
            1,
            7,
            0,
        ));
        let planet_frame = FrameRef::PlanetCentered { planet_seed: 42 };
        let at_moment = DVec3::new(0.0, 0.0, -30.0);
        let moment = snapshot_with_hull(planet, planet_frame, hull, at_moment);
        let newer = snapshot_with_hull(hull, planet_frame, hull, DVec3::new(5_000.0, 0.0, 0.0));
        let mut app = App::new();
        app.insert_resource(net_holding(newer))
            .insert_resource(RenderEye {
                moment: Some((0.0, Arc::new(moment))),
                ..RenderEye::default()
            })
            .init_resource::<RealmBoxEntities>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .insert_resource(MarkerAssets {
                mesh: Handle::default(),
                class: Vec::new(),
            })
            .add_systems(Update, sync_realm_boxes);
        app.update();
        let (entity, _) = app.world().resource::<RealmBoxEntities>().0[&hull];
        let placed = app
            .world()
            .get::<Transform>(entity)
            .expect("the hull's box is drawn")
            .translation;
        assert_eq!(placed, at_moment.as_vec3());
    }
}

/// ★ THE TONE CURVE: TonyMcMapface (the window's and the capture's); `VD_TONEMAP=agx|aces|blender|reinhard|none` another, a
/// bench's control for the look's comparisons (2026-11-28: the forest from orbit), never a mode anybody flies.
fn tone_curve() -> Tonemapping {
    match std::env::var("VD_TONEMAP").as_deref().map(str::trim) {
        Ok("agx") => Tonemapping::AgX,
        Ok("aces") => Tonemapping::AcesFitted,
        Ok("blender") => Tonemapping::BlenderFilmic,
        Ok("reinhard") => Tonemapping::ReinhardLuminance,
        Ok("none") => Tonemapping::None,
        _ => Tonemapping::TonyMcMapface,
    }
}
