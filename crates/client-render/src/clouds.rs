//! ★ THE CLOUDS (rulings B131, B132; `docs/investigation/2026-10-26/clouds_first_slices.md`) — TAKRAM'S THREE-CLOUDS PORTED
//! (`takram-design-engineering/three-geospatial` `packages/clouds`, MIT, © 2024 Shota Matsuda; THIRD_PARTY_NOTICES.md), step
//! K2 behind `VD_CLOUDS=1`: their four procedural textures built once on the card (`clouds_noise.wesl`), their march along
//! each texel's unjittered ray at half the display (`clouds_march.wesl`), complete every frame, laid over the display
//! picture after the reconstruction and the points pass, before bloom, as their effect lays it (`clouds_composite.wesl`).
//! Their three.js passes become this one node; their atmosphere's calls read the vendored air's tables.
//!
//! The weather and the volumes stand on the planet: the march reads the planet's turn from the terrain's drawn placement of
//! the sky's realm ([`CloudFrame`]). Their temporal resolve (K4, `clouds_resolve.wesl`); their Beer shadow map (K3,
//! `clouds_shadow.wesl`), marched before the main pass so the sun's light on the ground and the sea reads it (the vendored
//! `bevy_pbr::atmosphere::cloud_shadow`, its twelfth change) and the march reads it past its short march toward the sun. The
//! view from orbit and the planet's planes for the weather (K5, `clouds_sky.wesl`, `clouds_media.wesl`). Not yet: the
//! planet's climate as the weather (C1).
//!
//! **Example.** `VD_CLOUDS=1` at the walker's stand: takram's default sky — cumulus at 750–2 200 m in fields some kilometres
//! across, a thin high layer at 7.5 km — over the planet, lit by the sun through the air's own tables.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::core_pipeline::FullscreenShader;
use bevy::core_pipeline::prepass::ViewPrepassTextures;
use bevy::core_pipeline::schedule::{Core3d, Core3dSystems};
use bevy::math::{DQuat, DVec2, DVec3};
use bevy::pbr::cloud_shadow::{CloudShadowUniform, ViewCloudShadow};
use bevy::pbr::resources::{
    AtmosphereSampler, AtmosphereTextures, AtmosphereTransform, AtmosphereTransforms,
    AtmosphereTransformsOffset, GpuAtmosphere,
};
use bevy::pbr::{
    ExtractedAtmosphere, ExtractedDirectionalLight, GpuAtmosphereSettings, GpuLights,
    GpuScatteringMedium, LightMeta, ScatteringMediumSampler, ViewLightsUniformOffset,
};
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::{ComponentUniforms, DynamicUniformIndex};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_resource::binding_types::{
    sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, texture_2d_array,
    texture_3d, texture_depth_2d, texture_storage_2d, texture_storage_2d_array, texture_storage_3d,
    uniform_buffer, uniform_buffer_sized,
};
use bevy::render::render_resource::{
    AddressMode, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    BlendComponent, BlendFactor, BlendOperation, BlendState, Buffer, BufferDescriptor,
    BufferInitDescriptor, BufferUsages, CachedComputePipelineId, CachedRenderPipelineId,
    ColorTargetState, ColorWrites, ComputePassDescriptor, ComputePipelineDescriptor, Extent3d,
    FilterMode, FragmentState, PipelineCache, RenderPassDescriptor, RenderPipelineDescriptor,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, ShaderType,
    SpecializedRenderPipeline, SpecializedRenderPipelines, StorageTextureAccess, Texture,
    TextureDataOrder, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, UniformBuffer,
    VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::texture::{CachedTexture, TextureCache};
use bevy::render::view::{ExtractedView, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};
use vd_client::season::{
    season_adiabatic, season_air, season_base, season_capped, season_column, season_cover, season_step, season_sun,
    season_wind,
};
use vd_seed::bend::Face;
use vd_terrain::artifact::CoastCounts;

/// ★ THE BENCH'S DEBUG VIEW (`VD_CLOUDS_DEBUG=n`): one term of the march drawn as grey (1 the shadow map's optical depth
/// at the first cloud, 2 the march's toward the sun, 3 the far field's weight, 4 its cover, 5 the weather's level, 6 the
/// march's opacity, 7 its luminance, 8 the extinction); 9 the picture with the near march alone (15 with the far field alone,
/// the far/near switch's bench, 2026-12-19), 10 the picture with no
/// cloud and their shadows kept, 11 the picture with every shadow cascade marched every frame (the map's whole cost), 12 the
/// picture with the field standing still (no drift), 13 the ground coloured by the clouds' optical depth along the beam over it
/// (blue under 2, cyan to 5, green to 10, yellow to 20, orange to 50, red past); 14 the march's steps (Step 2's measure:
/// red those in a layer that found no cloud, green those lit in a cloud, blue those across gaps, each over 64); 20 the ground
/// coloured by the rain on it (WP4, W4.1: the share under rain times its rate — blue from 0.1 mm/h, cyan 0.5, green 1, yellow
/// 2, orange 5, red 10 — magenta where most of it falls as snow); 21 the near rain's inputs over the whole picture (red the
/// rain round the eye over 2 mm/h, green under the clouds' base and allowed, blue the snow's share); 23 the ground coloured by
/// the clouds' adiabatic fraction (ruling B420: blue under 0.01, cyan 0.03, green 0.1, yellow 0.3, orange 0.7, red past,
/// magenta capped); read once at start.
static CLOUDS_DEBUG: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
    std::env::var("VD_CLOUDS_DEBUG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
});
/// ★ THE BENCH'S LIVE WORDS (`VD_CLOUDS_BENCH_FILE=<path>`, 2026-12-21, the open and the closed deck): the file read again
/// four times a second, its words `name=number` apart by spaces or lines — `debug` the debug view in place of
/// [`CLOUDS_DEBUG`]'s, `noseason=1` the season dropped (the year's mean, as when the sky's row drops out), `nomap=1` the cover
/// read at each place with no map, and three counters whose change acts once: `rebake` (the cover map baked anew, no fade),
/// `retable` (the parent's and the visible tables measured again), `remarch` (every shadow cascade marched again) — so one login
/// shows every view of one state. No file, no words.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct BenchWords {
    debug: Option<u32>,
    no_season: bool,
    no_map: bool,
    rebake: u32,
    retable: u32,
    remarch: u32,
}

static BENCH_FILE: std::sync::LazyLock<Option<std::path::PathBuf>> =
    std::sync::LazyLock::new(|| std::env::var_os("VD_CLOUDS_BENCH_FILE").map(Into::into));

fn bench_words() -> BenchWords {
    static HELD: std::sync::Mutex<Option<(std::time::Instant, BenchWords)>> =
        std::sync::Mutex::new(None);
    let Some(path) = BENCH_FILE.as_ref() else {
        return BenchWords::default();
    };
    let mut held = HELD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((at, words)) = *held
        && at.elapsed().as_millis() < 250
    {
        return words;
    }
    let mut words = BenchWords::default();
    for word in std::fs::read_to_string(path)
        .unwrap_or_default()
        .split_whitespace()
    {
        let Some((name, value)) = word.split_once('=') else {
            continue;
        };
        let Ok(value) = value.parse::<u32>() else {
            continue;
        };
        match name {
            "debug" => words.debug = Some(value),
            "noseason" => words.no_season = value != 0,
            "nomap" => words.no_map = value != 0,
            "rebake" => words.rebake = value,
            "retable" => words.retable = value,
            "remarch" => words.remarch = value,
            _ => {}
        }
    }
    if held.is_none_or(|(_, before)| before != words) {
        tracing::info!(?words, "THE CLOUDS: the bench's live words");
    }
    *held = Some((std::time::Instant::now(), words));
    words
}

/// The debug view this frame: the live word, else the switch's.
fn clouds_debug() -> u32 {
    bench_words().debug.unwrap_or(*CLOUDS_DEBUG)
}

/// ★ The switch that restores the clouds' short march toward the sun (ruling B270: off by default).
pub const SUN_MARCH_ENV: &str = "VD_CLOUDS_SUN_MARCH";
/// ★ THE CHECKERBOARD (Step 2, rulings B271–B272; ON BY DEFAULT, the owner on the pairs: "Perfect"): one texel of every 2 × 2
/// block marched a frame, in turn, and the resolve carries the other three from the clouds' history — under a full deck at the
/// 2 km pose the clouds ~39 → ~12 ms. `VD_CLOUDS_CHECKER=0` marches every texel every frame again.
pub const CHECKER_ENV: &str = "VD_CLOUDS_CHECKER";
static CLOUDS_CHECKER: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| !std::env::var(CHECKER_ENV).is_ok_and(|v| v.trim() == "0"));
/// The bench's `VD_CLOUDS_NO_HISTORY=1`: the resolve takes each frame's march alone (its probe views as marched).
static CLOUDS_NO_HISTORY: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_CLOUDS_NO_HISTORY").is_ok_and(|v| v == "1"));

/// ★ The clouds' switch: ON BY DEFAULT (2026-10-31, the owner: "Enable clouds by default please"); the bench's
/// `VD_CLOUDS=0` draws none.
const CLOUDS_ENV: &str = "VD_CLOUDS";

/// ★ THE CLIMATE'S COVER SWITCH (rulings B133–B134): the climate's cover (C1, the parent field, the storms) BY DEFAULT with
/// the clouds (2026-10-31: takram's one uniform coverage is the look the owner refused, B133); the bench's
/// `VD_CLOUDS_CLIMATE_COVER=0` draws takram's coverage as the control.
const CLIMATE_COVER_ENV: &str = "VD_CLOUDS_CLIMATE_COVER";

/// The shader defs of the passes that read the cover (`TAKRAM_COVER` unless [`CLIMATE_COVER_ENV`]; `HIGH_TAKRAM`, the high
/// layer at takram's one coverage, under the bench's `VD_CLOUDS_HIGH_TAKRAM=1`).
fn cover_defs() -> Vec<bevy::shader::ShaderDefVal> {
    let mut defs: Vec<bevy::shader::ShaderDefVal> = Vec::new();
    if std::env::var(CLIMATE_COVER_ENV).is_ok_and(|v| v.trim() == "0") {
        defs.push("TAKRAM_COVER".into());
    }
    if std::env::var("VD_CLOUDS_HIGH_TAKRAM").is_ok_and(|v| v.trim() == "1") {
        defs.push("HIGH_TAKRAM".into());
    }
    if std::env::var("VD_CLOUDS_NO_FOLD").is_ok_and(|v| v.trim() == "1") {
        defs.push("NO_FOLD".into());
    }
    // ★ THE THICKNESS LAW'S BENCH (ruling B417; `clouds_media.wesl`'s `CLOUD_FORM`): `VD_CLOUDS_FORM=1` draws the low and middle
    // layers as one column whose cloud is the Gaussian thickness law's (Considine et al. 1997), no eraser. A bench only: the owner
    // chose the clouds drawn without it (ruling B426: "today, cured").
    if std::env::var("VD_CLOUDS_FORM").is_ok_and(|v| v.trim() == "1") {
        defs.push("CLOUD_FORM".into());
    }
    // ★ THE WET GROUND'S CONTROL (WP5 W5.2): `VD_WET=0` bakes no wetness (the ground dry as before); `VD_WET=hold` every place
    // wet through (the bench's view of the wet look itself).
    match std::env::var("VD_WET").as_deref().map(str::trim) {
        Ok("0") => defs.push("NO_WET".into()),
        Ok("hold") => defs.push("WET_HOLD".into()),
        _ => {}
    }
    // ★ OVERCAST'S HAZE (ruling B405, the owner's word owed): `VD_RAIN_HAZE=overcast` hazes the rain-filled air by Overcast's
    // own density (0.04 m⁻¹ × its storm², ~25× the measured extinction) in place of the law's — the bench's side for the owner.
    if std::env::var("VD_RAIN_HAZE").is_ok_and(|v| v.trim() == "overcast") {
        defs.push("OVERCAST_HAZE".into());
    }
    // ★ THE SUN'S SHORT MARCH, OFF BY DEFAULT (ruling B270): `VD_CLOUDS_SUN_MARCH=1` marches takram's samples toward the sun
    // before the shadow map again (~13 ms under a full cumulus deck at the 2 km pose).
    if std::env::var(SUN_MARCH_ENV).is_ok_and(|v| v.trim() == "1") {
        defs.push("SUN_MARCH".into());
    }
    if *CLOUDS_CHECKER {
        defs.push("CHECKER".into());
    }
    // ★ THE MARCH'S COST BY ITS PARTS (2026-10-31, the owner in the window: "movement is still very discrete" — 10–12 fps,
    // the march 20 ms of 57 at a quarter of the window's pixels): `VD_CLOUDS_COST=ground,onedraw,nodetail,gapjump,sunone,step15` drops or trims a part
    // to time it alone. Each changes the picture: a bench's reading, never a default.
    if let Ok(parts) = std::env::var("VD_CLOUDS_COST") {
        for part in parts.split(',').map(str::trim) {
            match part {
                "ground" => defs.push("COST_NO_GROUND".into()),
                "onedraw" => defs.push("COST_ONE_DRAW".into()),
                "nodetail" => defs.push("COST_NO_DETAIL".into()),
                "marchground" => defs.push("GROUND_BY_MARCH".into()),
                "gapjump" => defs.push("COST_GAP_JUMP".into()),
                "sunone" => defs.push("COST_SUN_ONE".into()),
                "step15" => defs.push("COST_STEP_COARSE".into()),
                // (2026-12-16, the descent's blinking cumulus: four times the samples over a layer's crossing — the march's
                // undersampling of a thin layer seen from high up, measured against the default.)
                "layer32" => defs.push("COST_LAYER_FINE".into()),
                // (The same blinks: one jitter pattern every frame — the march's 64-frame cycle against the default.)
                "jitterhold" => defs.push("COST_JITTER_HOLD".into()),
                _ => {}
            }
        }
    }
    defs
}

/// ★ THE CLOUDS IN THE SKY'S LIGHT's switch (ruling B157): OFF BY DEFAULT (2026-10-31, the owner in the window: "still its
/// super bright picture … bright clouds if they are under sunlight, but not the whole picture"). MEASURED with its control
/// (`VD_CLOUDS_SKY_LIGHT=air`: the pass writing the air's own texel alone): the ground 13 levels brighter than under the
/// engine's own sky light at the ground stand and 3.9 at 8 km, with no cloud over the eye — the clouds it adds moved it 0.26
/// more. Its clear sky is not the engine's, so it stays a bench's (`=1`) until the control equals `=0`.
fn sky_light_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VD_CLOUDS_SKY_LIGHT").is_ok_and(|v| matches!(v.trim(), "1" | "air"))
    })
}

/// Whether the clouds are drawn ([`CLOUDS_ENV`]).
#[must_use]
pub(crate) fn clouds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var(CLOUDS_ENV).is_ok_and(|v| v.trim() == "0"))
}

/// ★ TAKRAM'S TEXTURES' SIZES (`LocalWeather.ts`, `CloudShape.ts`, `CloudShapeDetail.ts`, `Turbulence.ts`): the local weather
/// 512² and the turbulence 128², each with its whole mip chain (their `generateMipmaps`); the shape 128³ and its detail 32³,
/// one level each (their linear filter).
const WEATHER_SIZE: u32 = 512;
const TURBULENCE_SIZE: u32 = 128;
const SHAPE_SIZE: u32 = 128;
const SHAPE_DETAIL_SIZE: u32 = 32;
/// The march's size: the display's over this, each way (takram's default resolution scale is one, with their temporal
/// upscale; half until K4 brings the upscale).
const MARCH_DIVISOR: u32 = 2;
/// The workgroups (`@workgroup_size` in the shaders): 2D and 3D generation, the march.
const GROUP_2D: u32 = 8;
const GROUP_3D: u32 = 4;
const MARCH_GROUP: u32 = 8;
/// ★ THE SKY TABLE (`clouds_sky.wesl`): the sun's elevation's sine from −1 to 1 across, nine heights from the sea's sphere to
/// 8 km down (a level surface's irradiance).
const SKY_TABLE_WIDTH: u32 = 128;
const SKY_TABLE_HEIGHTS: u32 = 9;
/// ★ THE COVERAGE TABLE (`clouds_cover.wesl`): the covers from nought to one across, the weather's levels down, the
/// weather's values counted in this many bins a level and channel (the low layer's, the middle layer's and, ruling B157,
/// the high layer's).
const COVER_STEPS: u32 = 256;
const COVER_BINS: u32 = 256;

/// ★ THE SHADOW MAP (takram's `qualityPresets`' `shadow` and `CloudLayers.DEFAULT`: squares of 512², the low and middle
/// layers shadowing between 750 and 2 200 m; ruling B153: SIX cascades, finest first, in place of their three).
const SHADOW_CASCADES: u32 = 6;
const SHADOW_MAP_SIZE: u32 = 512;
const SHADOW_BOTTOM_HEIGHT: f32 = 750.0;
const SHADOW_TOP_HEIGHT: f32 = 2200.0;
/// The map's least far end, metres from the eye: the clouds' own reach (takram's `maxRayDistance`, the march's
/// `MAX_RAY_DISTANCE`).
const SHADOW_FAR_M: f64 = 2.0e5;
/// ★ THE SPLITS (ruling B153; B133: the clouds' shadows at every height). The nearest cascade's texel is THE PENUMBRA — a
/// cloud's shadow edge on the ground is blurred by the star's disc over the light's path from the shadowing layers' bottom
/// to the sea's level, `θ·bottom/sin e` (9 m under the home planet's star at 51°), so the map draws the edge as sharp as
/// the sky makes it and no sharper; it reaches at least half the eye's height (a pixel's footprint at the foot grows with
/// the height). The last reaches the horizon over the clouds' tops (every cloud the eye sees), and the cascades between
/// stand in one ratio, so each texel grows with its distance as a pixel's footprint does. Each split is rounded up to a step
/// of a quarter octave, so the squares hold still while the eye climbs within a step. (takram split between even and
/// logarithmic by λ 0.6 from the camera's near plane: from the ground, 116 m texels round the eye's feet.)
const SHADOW_NEAR_HEIGHTS: f64 = 0.5;
const SHADOW_SPLIT_STEPS_AN_OCTAVE: f64 = 4.0;
/// The cloud shell's top (`clouds_media.wesl`'s `MAX_HEIGHT`): the last cascade reaches the horizon over it.
const CLOUD_TOP_M: f64 = 8000.0;
/// ★ THE SUN'S TOLERANCE: the map is marched again when the sun has moved enough to shift a cloud's shadow on the ground by
/// an eighth of the nearest cascade's texel (a shadow at the layers' top moves `top · Δ / sin² e` for a turn `Δ` of the sun at
/// elevation `e`); the elevation's sine is held at least this (a sun at the horizon casts no shadow worth a re-march).
/// ★ AND NEVER PAST THE STAR'S OWN DISC (2026-12-21): a shadow cast from any point of the disc lies inside the penumbra, so a
/// sun held within the disc's radius of today's moves no shadow's edge out of its own blur — at every place the eye sees, at
/// every height ([`shadow_sun_tolerance`]). The texel's rule alone reads the elevation at the eye's foot and grows with the
/// eye's height: 11° from 1 600 km, where the terminator is in view.
const SHADOW_SUN_TEXELS: f64 = 0.125;
const SHADOW_LOW_SUN_SIN: f64 = 0.05;
/// ★ THE DRIFT'S TOLERANCE FOR THE SHADOWS (ruling B153): a cascade is marched again when its shadows have moved an eighth of
/// its texel against where the readers draw them (the sun's rule, [`SHADOW_SUN_TEXELS`], for the clouds' motion). The readers
/// carry each cascade with the wind over the eye since its march (2026-10-31), so what moves them against the drawing is the
/// wind's departure from the eye's over the cascade and the clouds' own change of shape ([`shadow_residual_speed`]) — not
/// the fastest wind on the body, which re-marched the nearest cascade about eleven times a second.
const SHADOW_DRIFT_TEXELS: f64 = 0.125;

/// ★ THE COVER MAP (ruling B153; `clouds_cover_map.wesl`): a square of half floats a side over the eye's visible cap — from
/// the ground a texel of 0.6 km, a twentieth of the parent field's finest cells.
const COVER_MAP_SIZE: u32 = 1024;
/// It is baked again when the eye's foot has moved an eighth of its texel, its reach has changed step, the fastest wind has
/// carried the cover a texel since the bake (the readers follow the wind in between), a storm has moved an eighth of a
/// texel, or the climate's record changed.
const COVER_MAP_EYE_TEXELS: f64 = 0.125;
const COVER_MAP_DRIFT_TEXELS: f64 = 1.0;
/// ★ THE COVER MAP STANDING ON THE GROUND (2026-12-16, the owner on the descent film: "clouds flickering from time to time when
/// approaching"; `VD_CLOUDS_COVER_ANCHOR=1`, the bench's switch): MEASURED — a cluster of small cumulus on in one recorded
/// frame of three at 140–70 km, steady under a still eye (90 frames at 100 km), the period one cover-map texel of the foot's
/// travel (2.9 km at ~1 150 m/s: 2.5 s). The map re-centred on the foot every eighth of a texel slides its grid over the
/// ground, and the octaves the fold keeps 1–4 texels wide are point-sampled at its centres, so a place's cover swings with
/// the grid's phase and the clouds at their threshold switch. Under the switch the map keeps its centre until the foot has
/// moved this share of the cap's reach, its own reach that share wider (the cap stays inside) over as many more texels (the
/// texel today's): between re-centres every bake reads the same places, and a re-centre moves the map by whole texels of its
/// own grid with its axes carried along ([`anchored_frame`]), so near the eye the new texels fall on the old. MEASURED (the
/// descent 140 → 70 km, one session each, the final form `client-v22-rb47`): one-frame clouds 16 → 0 with the clock held,
/// 12 → 1 on the live clock. Every bake had also marched all six shadow cascades again (~3 bakes a second at the foot's
/// speed, now one a quarter reach) — the saving NOT measured: the capture's frame counts are its own writing's (one build
/// read 135 and 261 ms a frame in two runs). On by default; `VD_CLOUDS_COVER_ANCHOR=0` the before (the map on the foot every
/// eighth of a texel).
const COVER_MAP_ANCHOR_SHARE: f64 = 0.25;
static COVER_ANCHOR: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_CLOUDS_COVER_ANCHOR").map_or(true, |v| v != "0"));

/// ★ THE MAP'S WIND EPOCH (2026-12-16, the anchored map's live descent: a cloud pair gone between two recorded frames, the
/// shadows' light changing two frames before, every other frame steady): a bake because the fastest wind has carried the
/// cover a texel ([`COVER_MAP_DRIFT_TEXELS`]) samples the field again at the same ground points while the air has moved on, so
/// the clouds slide up to a texel against the grid at each such bake — the eye's grid-phase swing again, driven by the wind.
/// Under the anchor the map keeps the second its readers reckon the wind from (its epoch): the texel at `p` holds the place
/// `x` the air that stood at `p` at the epoch has reached, `x = p + u(x)·(t − epoch)` (the readers' own step, solved in the
/// bake), so a bake for the drift samples the same air and only the field's own change shows. The epoch moves on at a bake
/// once the fastest wind's drift since it passes half the anchor's share of the reach (the margin holds the foot's wander and
/// the drift together; hours at a still eye). `VD_CLOUDS_COVER_EPOCH=0` the before (the epoch every bake's own second).
static COVER_EPOCH: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_CLOUDS_COVER_EPOCH").map_or(true, |v| v != "0"));

/// ★ A CHANGE OF THE MAP FADES IN (2026-12-16, the anchored map's live descent: the one cloud event left, a pair of small
/// cumulus gone between two recorded frames, fell on the frame whose eye stood at the logged reach step, 106 374 m over the
/// sea): every bake changes what a place reads — the reach's quarter-octave step changes the texel 19 % and with it the fold
/// and the grid, a re-centre moves the far texels up to half a texel, the field's own change since the last bake lands at
/// once — so a cloud at its threshold switches in a frame. Under the anchor a bake over a map now keeps the old one (two
/// textures, alternating) and the readers mix the two, the old map's weight falling from one to nought over this many
/// seconds of the display's own time (a breath, not a frame; the clouds' clock may be held or running fast), no bake starting
/// before the fade ends; the shadows' cascades are marched again halfway and at the end. `VD_CLOUDS_COVER_FADE=0` the before.
const COVER_MAP_FADE_S: f64 = 2.0;
static COVER_FADE: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_CLOUDS_COVER_FADE").map_or(true, |v| v != "0"));

/// A map fading out ([`COVER_FADE`]): its bake, when the fade began, and whether the cascades were marched at its middle.
struct CoverFade {
    bake: CoverBake,
    since: std::time::Instant,
    halfway_marched: bool,
}

/// A cover map's statement for the readers at the clouds' second `now_s`: its frame, its reach, its seconds since its wind
/// epoch, `weight` (the current map's one; an old map's its fading weight) and the body's `radius`.
fn cover_uniform(b: &CoverBake, now_s: f64, weight: f32, radius: f64) -> CoverMapUniform {
    CoverMapUniform {
        centre: b.centre.as_vec3().extend((b.seconds - b.epoch) as f32),
        east: b.east.as_vec3().extend(0.0),
        north: b.centre.cross(b.east).as_vec3().extend(0.0),
        reach: Vec4::new(
            b.reach as f32,
            (now_s - b.epoch) as f32,
            weight,
            radius as f32,
        ),
    }
}

/// The cover map's texels a side: under the anchor a quarter more, so its texel stays the cap's own.
fn cover_map_size() -> u32 {
    if *COVER_ANCHOR {
        COVER_MAP_SIZE + COVER_MAP_SIZE / 4
    } else {
        COVER_MAP_SIZE
    }
}

/// A cover map's east at its centre `centre` (unit, planet-centred): the plane's axis round the body's pole.
fn cover_east(centre: DVec3) -> DVec3 {
    DVec3::Z
        .cross(centre)
        .try_normalize()
        .unwrap_or_else(|| DVec3::X.cross(centre).normalize())
}

/// ★ THE ANCHORED MAP'S CENTRE AND EAST for the foot `foot` (unit): the bake `b`'s own while the foot stays within `recentre`
/// (radians) of its centre; past that moved toward the foot by whole texels `texel_rad` of its own grid (the texels' centres
/// at half-texel offsets from it, so a whole-texel move keeps the lattice) along the great circle, the rotation that carries
/// the centre carrying its axes — MEASURED (its test): up to 160 km from the eye the new texels lie within 0.001–0.044 of a
/// texel of the old ones (a re-centre moves the map ~130 texels), toward the rim up to half a texel; a re-centre comes once a
/// quarter of the reach travelled, against the before's new grid every eighth of a texel.
fn anchored_frame(b: &CoverBake, foot: DVec3, recentre: f64, texel_rad: f64) -> (DVec3, DVec3) {
    let alpha = b.centre.angle_between(foot);
    let north = b.centre.cross(b.east);
    let dir = DVec2::new(foot.dot(b.east), foot.dot(north)).try_normalize();
    let steps = dir.map_or(DVec2::ZERO, |d| (d * alpha / texel_rad).round());
    let a = steps.length() * texel_rad;
    if alpha <= recentre || a <= 0.0 {
        return (b.centre, b.east);
    }
    let bearing = steps / steps.length();
    let towards = b.east * bearing.x + north * bearing.y;
    let centre = (b.centre * a.cos() + towards * a.sin()).normalize();
    let carried = DQuat::from_axis_angle(b.centre.cross(towards).normalize(), a) * b.east;
    (centre, (carried - centre * carried.dot(centre)).normalize())
}

/// ★ THE EDDIES' TURNOVER (ruling B153): an eddy of size `l` turns over in `l / δu(l)`, its speed `δu(l) = U·(l/L)^H` — the
/// parent field's own exponent (H = 1/3, Kolmogorov's: the same law that sets the field's spectrum sets its eddies'
/// speeds), the size law's break `L` ([`parent_break_m`]) turning over at the body's mean wind `U` (the largest eddies at the
/// mean flow's own speed; named). At Earth's 1 500 km break and 6 m/s: the break turns over in three days, 12.5 km cells
/// in three hours, a cumulus's 3.3 km shape in an hour, its 170 m detail in ten minutes.
const DRIFT_PARENT_H: f64 = 1.0 / 3.0;

/// ★ THE CLOUD SIZES' BREAK ON EARTH (Wood & Field 2011, J. Climate 24, §3d: the power law `n(L) ∝ L^−1.66` holds from
/// 0.1 km and turns down past 1 500–2 000 km, `L*` about 2 000 km in the mid-latitudes; the parent field's variance stops
/// growing at 1 500 km) — a NAMED Earth calibration of the break's share of the synoptic scale.
const EARTH_PARENT_BREAK_M: f64 = 1.5e6;

/// ★ THE PARENT'S BREAK ON A BODY (ruling B159): Wood & Field's hypothesis — the Rossby radius, setting the size of the
/// mid-latitude weather systems, sets the break of the cloud sizes — read as the body's synoptic scale (its climate record's,
/// the deformation radius at 45° of its mean air under its told spin) in Earth's share: `1 500 km · L_body / L_Earth`, both
/// by the same law (`vd_terrain::seasons::wind::synoptic_radius_m`). `None` for a record that states none.
fn parent_break_m(record: &vd_terrain::sea_wind::SeaWind) -> Option<f64> {
    let earth = vd_terrain::seasons::wind::earth_synoptic_radius_m().to_f64();
    (record.synoptic_m > 0 && earth > 0.0)
        .then(|| EARTH_PARENT_BREAK_M * f64::from(record.synoptic_m) / earth)
}
/// The parent's octaves the drift states (the media's `PARENT_MAX_OCTAVES`).
const DRIFT_PARENT_OCTAVES: usize = 16;
/// The tile's sizes (the media's): the weather tile repeats every hundredth of a face's quarter turn and holds eight cells, the
/// shape and the detail noise repeat every `1/repeat` metres.
const DRIFT_WEATHER_REPEAT: f64 = 100.0;
const DRIFT_TILE_CELLS: f64 = 8.0;
const DRIFT_SHAPE_M: f64 = 1.0 / 3.0e-4;
const DRIFT_DETAIL_M: f64 = 1.0 / 6.0e-3;

/// The turnover of an eddy `size_m` across under a mean wind `wind_ms` with the size law's break `break_m`, seconds
/// ([`DRIFT_PARENT_H`]).
fn turnover_s(size_m: f64, wind_ms: f64, break_m: f64) -> f64 {
    break_m / wind_ms * (size_m / break_m).powf(1.0 - DRIFT_PARENT_H)
}

/// The shape noise's and its detail's cells, metres (their repeats over the textures' sides, `SHAPE_SIZE` and
/// `SHAPE_DETAIL_SIZE`).
const DRIFT_SHAPE_CELL_M: f64 = DRIFT_SHAPE_M / SHAPE_SIZE as f64;
const DRIFT_DETAIL_CELL_M: f64 = DRIFT_DETAIL_M / SHAPE_DETAIL_SIZE as f64;

/// ★ HOW FAST A SHADOW MOVES AGAINST ITS DRAWING, m/s (2026-11-01; [`SHADOW_DRIFT_TEXELS`]): the readers carry a cascade with
/// the eye's wind `eye_wind`, so its shadows move against that by the largest departure of the wind over the cascade
/// (`winds`, at its edges) and by the clouds' own change of shape — each noise's two draws turned a quarter turn over its
/// eddy's turnover ([`drift_pair`]), an outline of its cells moving about a cell over that time (under a mean wind
/// `mean_wind` and the size law's break `break_m`; none with no time to turn over).
fn shadow_residual_speed(eye_wind: DVec3, winds: &[DVec3], mean_wind: f64, break_m: f64) -> f64 {
    let departure = winds
        .iter()
        .map(|w| (*w - eye_wind).length())
        .fold(0.0, f64::max);
    let reshaping = if mean_wind > 0.0 && break_m > 0.0 {
        std::f64::consts::FRAC_PI_2
            * f64::max(
                DRIFT_SHAPE_CELL_M / turnover_s(DRIFT_SHAPE_M, mean_wind, break_m),
                DRIFT_DETAIL_CELL_M / turnover_s(DRIFT_DETAIL_M, mean_wind, break_m),
            )
    } else {
        0.0
    };
    departure + reshaping
}

/// The drift's statement on the card: `CloudsDrift` in `clouds_media.wesl`.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct DriftPair {
    /// The turn's cosine and sine, and the two draws' ages, seconds.
    turn: Vec4,
    /// Each draw's own offset (xyz, in its field's units).
    a: Vec4,
    b: Vec4,
}

#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct CloudsDrift {
    parent: [DriftPair; DRIFT_PARENT_OCTAVES],
    weather: DriftPair,
    shape: DriftPair,
    detail: DriftPair,
    /// x: the parent's break, metres (ruling B159; nought for none: the climate's mean cover without the parent).
    body: Vec4,
}

/// A draw's offset: three fractions of `span` from the draw's own number (`field`, `octave`, `draw`), splitmix64's.
fn draw_offset(field: u64, octave: u64, draw: i64, span: f64) -> Vec4 {
    let mut x = (field << 56) ^ (octave << 48) ^ (draw as u64);
    let mut next = || {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    Vec4::new(
        (next() * span) as f32,
        (next() * span) as f32,
        (next() * span) as f32,
        0.0,
    )
}

/// ★ ONE SCALE'S TWO DRAWS at `seconds` (universe seconds) for a turnover `period`: the draw born a period before the current
/// one fades as the next grows, `(cos θ, sin θ)` with `θ` a quarter turn over a period, each carried since its own birth.
fn drift_pair(seconds: f64, period: f64, field: u64, octave: u64, span: f64) -> DriftPair {
    let s = seconds / period;
    let n = s.floor();
    let frac = s - n;
    let theta = std::f64::consts::FRAC_PI_2 * frac;
    DriftPair {
        turn: Vec4::new(
            theta.cos() as f32,
            theta.sin() as f32,
            ((frac + 1.0) * period) as f32,
            (frac * period) as f32,
        ),
        a: draw_offset(field, octave, n as i64, span),
        b: draw_offset(field, octave, n as i64 + 1, span),
    }
}

/// ★ THE DRIFT AT `seconds` (ruling B153) on a body of `radius_m` under a mean wind `wind_ms`, its parent broken at `break_m`
/// (ruling B159; nought for none); the field standing still (one draw of each, the parent's octaves at their still offsets)
/// with no time, no wind or no break.
fn drift_now(seconds: Option<f64>, wind_ms: f64, radius_m: f64, break_m: f64) -> CloudsDrift {
    let still = DriftPair {
        turn: Vec4::new(1.0, 0.0, 0.0, 0.0),
        ..default()
    };
    let mut drift = CloudsDrift {
        parent: std::array::from_fn(|k| DriftPair {
            a: (Vec3::new(17.31, 31.73, 7.13) * (k + 1) as f32).extend(0.0),
            ..still
        }),
        weather: still,
        shape: still,
        detail: still,
        body: Vec4::new(break_m as f32, 0.0, 0.0, 0.0),
    };
    let Some(seconds) = seconds.filter(|_| wind_ms > 0.0 && break_m > 0.0) else {
        return drift;
    };
    let turnover = |size_m| turnover_s(size_m, wind_ms, break_m);
    for (k, pair) in drift.parent.iter_mut().enumerate() {
        let size = break_m / 2f64.powi(k as i32);
        *pair = drift_pair(seconds, turnover(size), 0, k as u64, 1000.0);
    }
    let cells = std::f64::consts::FRAC_PI_2 * radius_m / DRIFT_WEATHER_REPEAT / DRIFT_TILE_CELLS;
    let tile = std::f64::consts::FRAC_PI_2 * radius_m / DRIFT_WEATHER_REPEAT;
    drift.weather = drift_pair(seconds, turnover(cells), 1, 0, tile);
    drift.shape = drift_pair(seconds, turnover(DRIFT_SHAPE_M), 2, 0, DRIFT_SHAPE_M);
    drift.detail = drift_pair(seconds, turnover(DRIFT_DETAIL_M), 3, 0, DRIFT_DETAIL_M);
    drift
}

/// ★ THE CLOUDS' WATER BY THE ADIABATIC LAW (ruling B157; the weather design's WL11): a water cloud's liquid water grows with
/// the height `h` over its base at the rate its rising air condenses it, `LWC = Γ_l·h` (the adiabatic cloud: Brenguier et al.
/// 2000), `Γ_l` from the body's own air at the base (its gravity, surface temperature and pressure and molar mass, the
/// charter's); its droplets a named number and spectrum; its extinction `β = (3/2)·LWC/(ρ_w·r_e)` (droplets far larger than
/// the light's wavelength: `Q_ext` → 2). A sample's medium is the adiabatic one times the weather's fullness there — the share
/// of the adiabatic water the entrained cloud keeps, the mixing INHOMOGENEOUS (Burnet & Brenguier 2007's measured cumulus), so
/// a diluted cloud thins by its droplets' number and keeps their size. Takram's density scale (0.2 m⁻¹ over a linear profile)
/// retires for the low and the middle layers; the high layer's ice keeps takram's own (its law owed).
const GAS_CONSTANT: f64 = 8.314_462_618;
/// Water's molar mass, kg/mol, and its latent heat of vaporisation at 0 °C, J/kg.
const WATER_MOLAR_KG: f64 = 18.015e-3;
const WATER_LATENT_J_KG: f64 = 2.501e6;
/// Liquid water's density, kg/m³.
const WATER_DENSITY: f64 = 1000.0;
/// ★ THE AIR'S HEAT CAPACITY: an ideal diatomic gas's, `c_p = (7/2)·R/μ` (the charter states the air's molar mass and no
/// more of its composition; a body's own molecules' degrees of freedom owed with its composition).
const DIATOMIC_CP_R: f64 = 3.5;
/// ★ THE DROPLETS (a NAMED Earth calibration, B41 item 2; ACE-2's numbers and Martin et al.'s spectra): the climate's cloud law
/// holds them — one source for the drawn clouds and the decks' sunlight (ruling B425).
use vd_terrain::seasons::cloud_heights::{DROPLETS_K_LAND, DROPLETS_K_SEA, DROPLETS_LAND_M3, DROPLETS_SEA_M3};
/// The water layers' bases and tops over the sea's sphere, metres (`clouds_media.wesl`'s takram heights, the low and the
/// middle; the base by the body's lifting condensation level owed).
const WATER_LAYER_BASES_M: [f64; 2] = [750.0, 1000.0];
const WATER_LAYER_TOPS_M: [f64; 2] = [1400.0, 2200.0];
/// ★ THE DROPLETS' PHASE (Jendersie & d'Eon 2023, SIGGRAPH Talks, eqs. 4–7: Henyey–Greenstein's forward peak blended with
/// Draine's phase, fitted to Mie scattering by droplets of mean diameter `d`, log-normal of σ 0.25 over 400–700 nm): the
/// mean diameter from the volume-mean radius, `d = 2·r_v·e^(−σ²)`.
const DROPLETS_SIGMA: f64 = 0.25;

/// Water's saturation vapour pressure over liquid at `t` kelvin, pascals (Bolton 1980).
fn saturation_pa(t: f64) -> f64 {
    611.2 * (17.67 * (t - 273.15) / (t - 29.65)).exp()
}

/// ★ THE ADIABATIC CONDENSATION RATE at a cloud's base (`t` kelvin, `p` pascals, gravity `g`, the air's gas constant `r_d`
/// and heat capacity `c_p`): kg of liquid water a m³ per metre of rise — the air's density times `(c_p/L)·(Γ_d − Γ_m)`, the
/// moist adiabat's lapse `Γ_m = g·(1 + L·r_s/(R_d·T))/(c_p + L²·r_s·ε/(R_d·T²))` (the AMS glossary's). Nought where water
/// cannot stand saturated (the vapour's pressure past the air's).
fn condensation_rate(t: f64, p: f64, g: f64, r_d: f64, c_p: f64) -> f64 {
    let e_s = saturation_pa(t);
    if e_s >= p || t <= 0.0 {
        return 0.0;
    }
    let eps = r_d * WATER_MOLAR_KG / GAS_CONSTANT;
    let r_s = eps * e_s / (p - e_s);
    let l = WATER_LATENT_J_KG;
    let gamma_m = g * (1.0 + l * r_s / (r_d * t)) / (c_p + l * l * r_s * eps / (r_d * t * t));
    (p / (r_d * t) * c_p / l * (g / c_p - gamma_m)).max(0.0)
}

/// The droplets' volume-mean radius, metres, in water `lwc` kg/m³ of `number` droplets a m³.
fn droplet_radius_m(lwc: f64, number: f64) -> f64 {
    (3.0 * lwc / (4.0 * std::f64::consts::PI * WATER_DENSITY * number)).cbrt()
}

/// ★ THE DROPLETS' PHASE'S MEAN COSINE at mean diameter `d_um` (µm; the fit's 5–50, held to it): the blend of its two lobes'
/// (Henyey–Greenstein's `g`, Draine's `g·(1 + α(3 + 2g²)/5)/(1 + α(1 + 2g²)/3)`).
fn droplet_asymmetry(d_um: f64) -> f64 {
    let d = d_um.clamp(5.0, 50.0);
    let g_hg = (-0.099_056_7 / (d - 1.671_54)).exp();
    let g_d = (-2.206_79 / (d + 3.910_29) - 0.428_934).exp();
    let alpha = (3.624_89 - 8.292_88 / (d + 5.528_25)).exp();
    let w_d = (-0.599_085 / (d - 0.641_583) - 0.665_888).exp();
    let g2 = g_d * g_d;
    let draine =
        g_d * (1.0 + alpha * (3.0 + 2.0 * g2) / 5.0) / (1.0 + alpha * (1.0 + 2.0 * g2) / 3.0);
    (1.0 - w_d) * g_hg + w_d * draine
}

/// ★ THE CLOUDS' WATER, the statement: `CloudWater` in `clouds_media.wesl`.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct CloudWater {
    /// Each water layer's condensation rate, kg/m³ of liquid water per metre over its base (x the low layer, y the middle).
    condensation: Vec4,
    /// The droplets' number a m³ (x over the sea, y over land) and their spectrum's `k` (z the sea's, w the land's).
    droplets: Vec4,
    /// x: the droplets' asymmetry, the slab law's `g` (the phase's mean cosine at the low layer's middle over the sea); y: the
    /// body's lapse, K/m (WP4: the rain's phase at a height).
    light: Vec4,
}

impl CloudWater {
    /// The body's clouds' water from its charter's air; `None` for a body that states no air or no surface temperature (no
    /// water cloud to draw).
    fn of(charter: &vd_core::look::BodyCharter) -> Option<CloudWater> {
        let g = f64::from(charter.gravity_mm_s2) / 1000.0;
        let t_s = f64::from(charter.t_surface_mk?) / 1000.0;
        let p_s = f64::from(charter.p_surf_pa?);
        let mu = f64::from(charter.mu_q8?) / 256.0 * 1.0e-3;
        if g <= 0.0 || mu <= 0.0 {
            return None;
        }
        let r_d = GAS_CONSTANT / mu;
        let c_p = DIATOMIC_CP_R * r_d;
        // The base: the surface air raised dry-adiabatically to it, its pressure by the hypsometric law over the mean.
        let rate = |z: f64| {
            let t_b = t_s - g / c_p * z;
            let p_b = p_s * (-g * z / (r_d * 0.5 * (t_s + t_b))).exp();
            condensation_rate(t_b, p_b, g, r_d, c_p)
        };
        let low = rate(WATER_LAYER_BASES_M[0]);
        let middle = rate(WATER_LAYER_BASES_M[1]);
        let mid_h = 0.5 * (WATER_LAYER_TOPS_M[0] - WATER_LAYER_BASES_M[0]);
        let d_um = 2.0e6
            * droplet_radius_m(low * mid_h, DROPLETS_SEA_M3)
            * (-DROPLETS_SIGMA * DROPLETS_SIGMA).exp();
        Some(CloudWater {
            condensation: Vec4::new(low as f32, middle as f32, 0.0, 0.0),
            droplets: Vec4::new(
                DROPLETS_SEA_M3 as f32,
                DROPLETS_LAND_M3 as f32,
                DROPLETS_K_SEA as f32,
                DROPLETS_K_LAND as f32,
            ),
            light: Vec4::new(
                droplet_asymmetry(d_um) as f32,
                // ★ The body's lapse (WP4: the rain's phase at a height), K/m — the climate's own law.
                vd_terrain::climate::lapse_rate_k_m(charter.gravity_mm_s2, charter.mu_q8).to_f64()
                    as f32,
                0.0,
                0.0,
            ),
        })
    }

    /// The statement's identity (its words' bits, folded), nought for none.
    fn key(&self) -> u64 {
        [self.condensation, self.droplets, self.light]
            .iter()
            .flat_map(|v| v.to_array())
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, x| {
                (h ^ u64::from(x.to_bits())).wrapping_mul(0x0100_0000_01b3)
            })
            .max(1)
    }
}

/// ★ THE LAND'S SHARE OF EACH CLIMATE CELL (ruling B157: the droplets over land and over the sea), from the coast counts the
/// client folds from its own mask (no byte crosses for it): the dry fine nodes and the lakes' (inland air) under the coarse
/// nodes whose centres fall in each cell, over all of them — on the coarsest level whose nodes still stand four to a cell
/// across. In the climate texture's order (`rows` bands south first, two columns a row, the first at longitude nought).
pub(crate) fn land_shares(counts: &CoastCounts, edge: u32, rows: u32) -> Vec<f32> {
    let columns = 2 * rows;
    let mut k = 1;
    while edge >> (k + 1) >= 2 * rows && counts.count(k + 1, Face::PosX, 0, 0).is_some() {
        k += 1;
    }
    let coarse = edge >> k;
    let under = f64::from(4u32.pow(k));
    let mut land = vec![0.0f64; (rows * columns) as usize];
    let mut all = vec![0.0f64; (rows * columns) as usize];
    for face in Face::ALL {
        for cj in 0..coarse {
            for ci in 0..coarse {
                let Some((wet, lake)) = counts.count(k, face, ci, cj) else {
                    continue;
                };
                let n = vd_seed::bend::direction(
                    face,
                    vd_seed::ladder::face_param(ci as i32, coarse),
                    vd_seed::ladder::face_param(cj as i32, coarse),
                );
                let lat = n[2].clamp(-1.0, 1.0).asin();
                let lon = n[1].atan2(n[0]);
                let row = (((lat / std::f64::consts::PI + 0.5) * f64::from(rows)).floor() as u32)
                    .min(rows - 1);
                let column = (((lon / std::f64::consts::TAU).rem_euclid(1.0) * f64::from(columns))
                    .floor() as u32)
                    .min(columns - 1);
                let cell = (row * columns + column) as usize;
                land[cell] += under - f64::from(wet - lake);
                all[cell] += under;
            }
        }
    }
    land.iter()
        .zip(&all)
        .map(|(l, a)| if *a > 0.0 { (l / a) as f32 } else { 0.0 })
        .collect()
}

/// ★ THE CLOUDS' FLOOR (ruling B161): a latitude–longitude grid of half a degree (55 km at the equator), rows south first, the
/// first column at longitude nought — the low layer's base over the sea's level (`clouds_media.wesl`'s `cloud_floor_tex`).
const CLOUD_FLOOR_COLUMNS: usize = 720;
const CLOUD_FLOOR_ROWS: usize = 360;
/// The ground's pyramid level the floor stands on: 32 km blocks on the home planet (a few to a floor texel) — the cumulus base
/// follows the ground's large forms; a hill under it does not lift it.
const CLOUD_GROUND_LEVEL: u32 = 2;
/// The clouds' shell and the shadow map's slab over the eye's cap move in these steps (they bound the march, so they hold
/// still while the eye travels within a step).
const SHELL_STEP_M: f64 = 250.0;

/// ★ THE GROUND UNDER THE CLOUDS (ruling B161), folded by the client from its own pyramid (no byte crosses for it): each floor
/// texel the mean of the level's blocks whose centres fall in it, over the sea's level (the sea's level itself under the sea:
/// the air rests on it, B25); a texel no block's centre reaches (near the poles) takes its neighbours' mean.
fn cloud_ground(level: &vd_terrain::artifact::PyramidField, edge: u32, sea_m: i16) -> Vec<f32> {
    let coarse = edge >> level.level;
    let (columns, rows) = (CLOUD_FLOOR_COLUMNS, CLOUD_FLOOR_ROWS);
    let mut sum = vec![0.0f64; rows * columns];
    let mut count = vec![0u32; rows * columns];
    for face in Face::ALL {
        for cj in 0..coarse {
            for ci in 0..coarse {
                let node = ((u32::from(face.index()) * coarse + cj) * coarse + ci) as usize;
                let Some(&z) = level.z_m.get(node) else {
                    continue;
                };
                let n = vd_seed::bend::direction(
                    face,
                    vd_seed::ladder::face_param(ci as i32, coarse),
                    vd_seed::ladder::face_param(cj as i32, coarse),
                );
                let lat = n[2].clamp(-1.0, 1.0).asin();
                let lon = n[1].atan2(n[0]);
                let row = (((lat / std::f64::consts::PI + 0.5) * rows as f64).floor() as usize)
                    .min(rows - 1);
                let column = (((lon / std::f64::consts::TAU).rem_euclid(1.0) * columns as f64)
                    .floor() as usize)
                    .min(columns - 1);
                sum[row * columns + column] += f64::from((i32::from(z) - i32::from(sea_m)).max(0));
                count[row * columns + column] += 1;
            }
        }
    }
    let mut ground: Vec<Option<f64>> = sum
        .iter()
        .zip(&count)
        .map(|(s, &c)| (c > 0).then(|| s / f64::from(c)))
        .collect();
    // The holes from their filled neighbours (east and west round the circle, north and south), pass after pass.
    while ground.iter().any(Option::is_none) {
        let last = ground.clone();
        for r in 0..rows {
            for c in 0..columns {
                if last[r * columns + c].is_some() {
                    continue;
                }
                let around = [
                    Some(r * columns + (c + 1) % columns),
                    Some(r * columns + (c + columns - 1) % columns),
                    (r + 1 < rows).then(|| (r + 1) * columns + c),
                    r.checked_sub(1).map(|r| r * columns + c),
                ];
                let held: Vec<f64> = around.iter().flatten().filter_map(|&i| last[i]).collect();
                if !held.is_empty() {
                    ground[r * columns + c] = Some(held.iter().sum::<f64>() / held.len() as f64);
                }
            }
        }
        if ground == last {
            break;
        }
    }
    ground
        .into_iter()
        .map(|g| g.unwrap_or(0.0) as f32)
        .collect()
}

/// A climate field `value` (per cell: `rows` bands south first, twice as many columns) at a latitude and longitude, between the
/// cells' centres (the poles' rows held, the longitudes round the circle).
fn cell_bilinear(rows: u32, value: &dyn Fn(usize) -> f64, lat: f64, lon: f64) -> f64 {
    let (cell_rows, cell_columns) = (rows as usize, 2 * rows as usize);
    let y = ((lat / std::f64::consts::PI + 0.5) * cell_rows as f64 - 0.5)
        .clamp(0.0, (cell_rows - 1) as f64);
    let x = (lon / std::f64::consts::TAU).rem_euclid(1.0) * cell_columns as f64 - 0.5;
    let (y0, fy) = (y.floor() as usize, y.fract());
    let y1 = (y0 + 1).min(cell_rows - 1);
    let fx = x - x.floor();
    let x0 = (x.floor() as i64).rem_euclid(cell_columns as i64) as usize;
    let x1 = (x0 + 1) % cell_columns;
    let cell = |r: usize, c: usize| value(r * cell_columns + c);
    let row = |r: usize| cell(r, x0) + (cell(r, x1) - cell(r, x0)) * fx;
    row(y0) + (row(y1) - row(y0)) * fy
}

/// The floor texel `i`'s centre's latitude and longitude.
fn floor_texel_place(i: usize) -> (f64, f64) {
    let (r, c) = (i / CLOUD_FLOOR_COLUMNS, i % CLOUD_FLOOR_COLUMNS);
    (
        ((r as f64 + 0.5) / CLOUD_FLOOR_ROWS as f64 - 0.5) * std::f64::consts::PI,
        (c as f64 + 0.5) / CLOUD_FLOOR_COLUMNS as f64 * std::f64::consts::TAU,
    )
}

/// ★ TAKRAM'S COLUMN (ruling B162): no spread, its 1 450 m from its low base to its middle layer's top, its 750 m base — the
/// column with no record's columns (`clouds_media.wesl`'s `cloud_column_tex`).
const TAKRAM_COLUMN: [f32; 4] = [0.0, 1450.0, 0.0, 750.0];

/// ★ THE CLOUDS' COLUMN over each floor texel (ruling B162): the season's bases' spread of the climate cells around it
/// (`columns`) and their condensation level over the ground (`bases`: the mixed layer's depth), between the cells' centres;
/// the depth TAKRAM'S and no tops' spread — INTERIM (2026-11-01, the owner in the window: "It's way worse now - clouds became
/// super dark and thin"): the law's depths ran on a climate with no day's heating (the afternoon's buoyancy ~π times the
/// season's mean), no ice's heat and its two humidities apart (B135), and stood a few hundred metres where fair-weather cumulus
/// stand 1–3 km; the record still carries them, the client reads them when those inputs are in (DEFERRED).
/// ★ UNDER THE THICKNESS LAW'S BENCH (`VD_CLOUDS_FORM=1`, ruling B418) the column is the record's own: its depth and its tops'
/// spread (the law's, the day's heating and the ice in since B163) in place of takram's — the law's water stands on the law's
/// column.
fn cloud_column(rows: u32, columns: &[[f64; 3]], bases: &[f64]) -> Vec<[f32; 4]> {
    let form = std::env::var("VD_CLOUDS_FORM").is_ok_and(|v| v.trim() == "1");
    (0..CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS)
        .map(|i| {
            let (lat, lon) = floor_texel_place(i);
            [
                cell_bilinear(rows, &|c| columns[c][0], lat, lon) as f32,
                if form {
                    cell_bilinear(rows, &|c| columns[c][1], lat, lon) as f32
                } else {
                    TAKRAM_COLUMN[1]
                },
                if form {
                    cell_bilinear(rows, &|c| columns[c][2], lat, lon) as f32
                } else {
                    TAKRAM_COLUMN[2]
                },
                cell_bilinear(rows, &|c| bases[c], lat, lon) as f32,
            ]
        })
        .collect()
}

/// ★ THE AIR UNDER THE CLOUDS over each floor texel (WP4, the weather design §18: the rain's phase by Jennings et al. 2018):
/// the season's surface air at the sea's level of the climate cells round it (`t_k`, kelvin) in degrees Celsius, their surface
/// humidity (`rh`, 255ths) as a share, between the cells' centres, and the texel's ground over the sea's level (nought with no
/// ground held) — the shader reads the air at a height by the body's lapse.
fn cloud_air(
    rows: u32,
    t_k: &[f64],
    rh: &[u8],
    ground: Option<&Arc<Vec<f32>>>,
    drying: Option<&Drying>,
) -> Vec<[f32; 4]> {
    let ground = ground.filter(|g| g.len() == CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS);
    (0..CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS)
        .map(|i| {
            let (lat, lon) = floor_texel_place(i);
            let t_c = cell_bilinear(rows, &|c| t_k[c], lat, lon) - FREEZING_K;
            let humidity = cell_bilinear(rows, &|c| f64::from(rh[c]), lat, lon) / 255.0;
            let z = ground.map_or(0.0, |g| f64::from(g[i]));
            let evaporation = drying.map_or(0.0, |d| {
                penman_mm_h(
                    t_c - d.words[2] * z,
                    humidity,
                    cell_bilinear(rows, &|c| d.sun[c], lat, lon),
                    cell_bilinear(rows, &|c| d.wind[c], lat, lon),
                    cell_bilinear(rows, &|c| d.cover[c], lat, lon),
                    d.words[0] * (-z / d.words[1]).exp(),
                )
            });
            [t_c as f32, humidity as f32, z as f32, evaporation as f32]
        })
        .collect()
}

/// ★ THE SEASON'S DRYING (WP5 W5.2): each climate cell's season sunlight at the surface (W/m²), wind (m/s) and cover, and the
/// body's air words (`CloudFrame::air_words`).
struct Drying {
    sun: Vec<f64>,
    wind: Vec<f64>,
    cover: Vec<f64>,
    words: [f64; 3],
}

/// ★ PENMAN'S OPEN-WATER EVAPORATION (Penman 1948, in FAO-56's units: Allen et al. 1998), mm an hour (nought or under: none),
/// of the air at `t_c` °C and `rh`, the season's sunlight `sun` W/m², wind `wind` m/s and cover, at the pressure `p_pa`:
/// `E = (Δ·R_n/λ + γ·f(u)·(e_s − e_a))/(Δ + γ)`, Penman's wind function `f(u) = 6.43·(1 + 0.536·u)` mm/day/kPa; `R_n` the
/// shortwave a wet surface keeps (FAO-56's reference albedo 0.23, named) less FAO-56's net longwave
/// `σT⁴·(0.34 − 0.14·√e_a)·(1.35·R_s/R_so − 0.35)`, the clear-sky ratio `R_s/R_so` read as `1 − 0.75·C` (a named proxy).
fn penman_mm_h(t_c: f64, rh: f64, sun: f64, wind: f64, cover: f64, p_pa: f64) -> f64 {
    const SIGMA_MJ: f64 = 4.903e-9;
    const LAMBDA_MJ_KG: f64 = 2.45;
    let e_s = 0.6108 * (17.27 * t_c / (t_c + 237.3)).exp();
    let e_a = rh * e_s;
    let delta = 4098.0 * e_s / ((t_c + 237.3) * (t_c + 237.3));
    let gamma = 0.000_665 * p_pa / 1_000.0;
    let r_s = sun * 0.0864;
    let clear = 1.0 - 0.75 * cover;
    let r_nl = SIGMA_MJ
        * (t_c + FREEZING_K).powi(4)
        * (0.34 - 0.14 * e_a.max(0.0).sqrt())
        * (1.35 * clear - 0.35);
    let r_n = 0.77 * r_s - r_nl;
    let e_day = (delta * r_n / LAMBDA_MJ_KG + gamma * 6.43 * (1.0 + 0.536 * wind) * (e_s - e_a)) / (delta + gamma);
    (e_day / 24.0).max(0.0)
}

/// Water's freezing point, kelvin (the air's Celsius in the rain's phase law).
const FREEZING_K: f64 = 273.15;

/// The census's lapse, K/m: Earth's 6.5 K/km — the census's snow share is a reading only (the shader reads the body's own
/// lapse from its charter).
static FREEZING_LAPSE: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| 0.0065);

/// ★ THE RAIN'S CENSUS (WP4, W4.1; the weather design §18's M-RAIN reading): the share of the globe under rain (a quarter of the
/// cover, area-weighted), the rate where it rains at the median and the ninetieth percentile of the raining area, and the snow's
/// share of the raining area at each texel's ground (`clouds_media.wesl`'s `rain_at`, by the census's lapse), logged with each
/// season's air.
fn rain_census(rows: u32, cover: &[f32], air: &[[f32; 4]], lapse: f64) {
    let (mut raining, mut area, mut snowing, mut rain_mm) = (0.0, 0.0, 0.0, 0.0);
    let mut rates: Vec<(f64, f64)> = Vec::new();
    for (i, a) in air.iter().enumerate() {
        let (lat, lon) = floor_texel_place(i);
        let w = lat.cos();
        area += w;
        let c = cell_bilinear(rows, &|k| f64::from(cover[k]), lat, lon);
        if c <= 0.0 {
            continue;
        }
        let mean = ((c - 0.245) / 0.125).exp() / 24.0;
        let share = 0.25 * c;
        let t_c = f64::from(a[0]) - lapse * f64::from(a[2]);
        let snow = 1.0 / (1.0 + (-10.04 + 1.41 * t_c + 0.09 * 100.0 * f64::from(a[1])).exp());
        raining += share * w;
        snowing += share * snow * w;
        rain_mm += mean * w;
        rates.push((mean / share, share * w));
    }
    rates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = rates.iter().map(|r| r.1).sum();
    let at = |q: f64| {
        let mut acc = 0.0;
        rates
            .iter()
            .find(|r| {
                acc += r.1;
                acc >= q * total
            })
            .map_or(0.0, |r| r.0)
    };
    tracing::info!(
        raining_share = raining / area.max(f64::MIN_POSITIVE),
        rate_median_mm_h = at(0.5),
        rate_p90_mm_h = at(0.9),
        snow_share = snowing / raining.max(f64::MIN_POSITIVE),
        mean_rain_mm_day = 24.0 * rain_mm / area.max(f64::MIN_POSITIVE),
        "THE CLOUDS: the rain's census (WP4): a quarter of the cover rains at the season's rain"
    );
}

/// ★ THE CLOUDS' FLOOR (ruling B161): over each floor texel the ground ([`cloud_ground`]) and the season's condensation level
/// of the climate cells around it (`bases`, `rows` bands south first, between the cells' centres; the poles' rows held).
fn cloud_floor(rows: u32, bases: &[f64], ground: &[f32]) -> Vec<f32> {
    let (cell_rows, cell_columns) = (rows as usize, 2 * rows as usize);
    let base_at = |lat: f64, lon: f64| -> f64 {
        let y = ((lat / std::f64::consts::PI + 0.5) * cell_rows as f64 - 0.5)
            .clamp(0.0, (cell_rows - 1) as f64);
        let x = (lon / std::f64::consts::TAU).rem_euclid(1.0) * cell_columns as f64 - 0.5;
        let (y0, fy) = (y.floor() as usize, y.fract());
        let y1 = (y0 + 1).min(cell_rows - 1);
        let fx = x - x.floor();
        let x0 = (x.floor() as i64).rem_euclid(cell_columns as i64) as usize;
        let x1 = (x0 + 1) % cell_columns;
        let cell = |r: usize, c: usize| bases[r * cell_columns + c];
        let row = |r: usize| cell(r, x0) + (cell(r, x1) - cell(r, x0)) * fx;
        row(y0) + (row(y1) - row(y0)) * fy
    };
    (0..CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS)
        .map(|i| {
            let (r, c) = (i / CLOUD_FLOOR_COLUMNS, i % CLOUD_FLOOR_COLUMNS);
            let lat = ((r as f64 + 0.5) / CLOUD_FLOOR_ROWS as f64 - 0.5) * std::f64::consts::PI;
            let lon = (c as f64 + 0.5) / CLOUD_FLOOR_COLUMNS as f64 * std::f64::consts::TAU;
            (f64::from(ground[i]) + base_at(lat, lon)) as f32
        })
        .collect()
}

/// ★ THE PARCELS' REACH (ruling B162; `clouds_media.wesl`'s `PARCEL_DEVIATE_REACH`): the largest deviate a place's parcel takes,
/// in its own spreads.
const PARCEL_DEVIATE_REACH: f64 = 4.6;

/// ★ THE COLUMNS' RANGE over the cap `reach` (radians) round the unit `foot`, metres over the sea's level (rulings B161, B162):
/// the lowest base and the highest top any parcel there may take — each texel's floor less its bases' reach, and its floor
/// plus its depth and its tops' reach ([`PARCEL_DEVIATE_REACH`]; takram's column where no column is held); takram's column
/// over its own base with no floor.
fn floor_range(floor: &[f32], column: &[[f32; 4]], foot: DVec3, reach: f64) -> (f64, f64) {
    if floor.len() != CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS {
        return (
            f64::from(SHADOW_BOTTOM_HEIGHT),
            f64::from(SHADOW_TOP_HEIGHT),
        );
    }
    let lat0 = foot.z.clamp(-1.0, 1.0).asin();
    let lon0 = foot.y.atan2(foot.x);
    let row_of = |lat: f64| ((lat / std::f64::consts::PI + 0.5) * CLOUD_FLOOR_ROWS as f64).floor();
    let first = row_of(lat0 - reach).max(0.0) as usize;
    let last = (row_of(lat0 + reach).max(0.0) as usize).min(CLOUD_FLOOR_ROWS - 1);
    let (mut lo, mut hi) = (f64::MAX, f64::MIN);
    for r in first..=last {
        let lat = ((r as f64 + 0.5) / CLOUD_FLOOR_ROWS as f64 - 0.5) * std::f64::consts::PI;
        // The row's span of longitude within the cap (the whole circle near a pole).
        let half = (reach / lat.cos().max(1.0e-6)).min(std::f64::consts::PI)
            + std::f64::consts::TAU / CLOUD_FLOOR_COLUMNS as f64;
        let width = CLOUD_FLOOR_COLUMNS as f64 / std::f64::consts::TAU;
        let from = ((lon0 - half) * width).floor() as i64;
        let to = ((lon0 + half) * width).ceil() as i64;
        for c in from..=to.min(from + CLOUD_FLOOR_COLUMNS as i64 - 1) {
            let i = r * CLOUD_FLOOR_COLUMNS + c.rem_euclid(CLOUD_FLOOR_COLUMNS as i64) as usize;
            let v = f64::from(floor[i]);
            let [spread, depth, top_spread, _] = column
                .get(i)
                .copied()
                .unwrap_or(TAKRAM_COLUMN)
                .map(f64::from);
            lo = lo.min(v - PARCEL_DEVIATE_REACH * spread);
            hi = hi.max(v + depth + PARCEL_DEVIATE_REACH * top_spread);
        }
    }
    (lo, hi)
}

/// ★ EACH FLOOR TEXEL'S HIGHEST TOP, metres over the sea's level: the highest any parcel there may take, as the march reads it
/// (`clouds_media.wesl`'s `layers_reach`; under the thickness law's bench, `form`, `form_reach` with `capped` the capped share,
/// its thin columns' least depth left out). Empty with no floor or no columns.
fn highest_tops(floor: &[f32], column: &[[f32; 4]], capped: &[f32], form: bool) -> Vec<f64> {
    if floor.len() != column.len() {
        return Vec::new();
    }
    floor
        .iter()
        .zip(column)
        .enumerate()
        .map(|(i, (floor, column))| {
            let floor = f64::from(*floor);
            let [spread, depth, top_spread, mixed] = column.map(f64::from);
            let hung = floor + depth + PARCEL_DEVIATE_REACH * top_spread;
            if !form {
                return hung;
            }
            let k = f64::from(capped.get(i).copied().unwrap_or(0.0));
            let hung = hung + PARCEL_DEVIATE_REACH * FORM_TOP_UNDULATION * (mixed + depth);
            let stood = floor
                + PARCEL_DEVIATE_REACH * spread
                + 2.0 * (depth + PARCEL_DEVIATE_REACH * (spread + top_spread));
            stood + (hung - stood) * k
        })
        .collect()
}

/// ★ EACH FLOOR TEXEL'S LOWEST BASE, metres over the sea's level: the lowest any parcel there may take, as the march reads it
/// ([`highest_tops`]' other end).
fn lowest_bases(floor: &[f32], column: &[[f32; 4]], capped: &[f32], form: bool) -> Vec<f64> {
    if floor.len() != column.len() {
        return Vec::new();
    }
    floor
        .iter()
        .zip(column)
        .enumerate()
        .map(|(i, (floor, column))| {
            let floor = f64::from(*floor);
            let [spread, depth, top_spread, mixed] = column.map(f64::from);
            let stood = floor - PARCEL_DEVIATE_REACH * spread;
            if !form {
                return stood;
            }
            let k = f64::from(capped.get(i).copied().unwrap_or(0.0));
            let hung = floor + depth
                - PARCEL_DEVIATE_REACH * (top_spread + FORM_TOP_UNDULATION * (mixed + depth))
                - 2.0 * (depth + PARCEL_DEVIATE_REACH * (spread + top_spread));
            stood + (hung - stood) * k
        })
        .collect()
}

/// The thickness law's capped tops' undulation, in the layer's depth (`clouds_media.wesl`'s `TOP_UNDULATION`).
const FORM_TOP_UNDULATION: f64 = 0.03;

/// ★ HOW FAST THE CLOUDS' REACH MOVES (2026-12-22): for each row of the floor's grid the greatest slope of the highest tops and
/// of the lowest bases, metres a radian of the body ([`grid_slopes`]) — what bounds the shadow march's steps over the clouds and
/// its end under them. The thickness law's reach is no straight function of its columns: twice its texels' slope, the bench's
/// margin.
fn reach_slopes(floor: &[f32], column: &[[f32; 4]], capped: &[f32], form: bool) -> Vec<f64> {
    let margin = if form { 2.0 } else { 1.0 };
    let tops = grid_slopes(&highest_tops(floor, column, capped, form));
    let bases = grid_slopes(&lowest_bases(floor, column, capped, form));
    tops.into_iter()
        .zip(bases)
        .map(|(top, base)| top.max(base) * margin)
        .collect()
}

/// For each row of the floor's grid the greatest slope of `heights` between its texels and their neighbours to the east and the
/// north, metres a radian of the body; empty without a whole grid. The shader reads the columns between the texels, so no place's
/// height changes faster than its texels' differences.
fn grid_slopes(heights: &[f64]) -> Vec<f64> {
    let (rows, columns) = (CLOUD_FLOOR_ROWS, CLOUD_FLOOR_COLUMNS);
    if heights.len() != rows * columns {
        return Vec::new();
    }
    let north_rad = std::f64::consts::PI / rows as f64;
    (0..rows)
        .map(|r| {
            let lat = ((r as f64 + 0.5) / rows as f64 - 0.5) * std::f64::consts::PI;
            let east_rad = std::f64::consts::TAU / columns as f64 * lat.cos();
            let at = |r: usize, c: usize| heights[r * columns + c % columns];
            let up = (r + 1).min(rows - 1);
            let (east, north) = (0..columns).fold((0.0f64, 0.0f64), |(east, north), c| {
                (
                    east.max((at(r, c + 1) - at(r, c)).abs()),
                    north.max((at(up, c) - at(r, c)).abs()),
                )
            });
            (east / east_rad).hypot(north / north_rad)
        })
        .collect()
}

/// The greatest of the rows' slopes (`slopes`, [`reach_slopes`]) within `reach` radians of the latitude whose sine is `sin_lat`, metres
/// a radian, a row past each edge with it; nought with none.
fn slope_within(slopes: &[f64], sin_lat: f64, reach: f64) -> f64 {
    let rows = slopes.len();
    if rows == 0 {
        return 0.0;
    }
    let row_of = |lat: f64| (lat / std::f64::consts::PI + 0.5) * rows as f64;
    let lat = sin_lat.clamp(-1.0, 1.0).asin();
    let first = (row_of(lat - reach) - 1.5).max(0.0) as usize;
    let last = ((row_of(lat + reach) + 1.5).max(0.0) as usize).min(rows - 1);
    slopes[first.min(last)..=last]
        .iter()
        .copied()
        .fold(0.0, f64::max)
}

/// ★ THE COVER MAP'S STATEMENT: `CoverMap` in `clouds_media.wesl`.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct CoverMapUniform {
    /// The map's centre, and the bake's seconds since its epoch ([`COVER_EPOCH`]).
    centre: Vec4,
    east: Vec4,
    north: Vec4,
    /// The cap's angular radius, the seconds since its epoch, one once baked, the body's radius.
    reach: Vec4,
}

/// What a view's cover map was last baked for: its centre (the eye's foot, a unit vector in the planet's frame), its reach
/// (radians), the second, the storms and the climate's record.
#[derive(Clone, Debug, PartialEq)]
struct CoverBake {
    centre: DVec3,
    /// The map's east at its centre (the plane's other axis `centre × east`): carried along a re-centre under the anchor.
    east: DVec3,
    reach: f64,
    seconds: f64,
    /// The second the readers reckon the wind's carry from ([`COVER_EPOCH`]; the bake's own second without it).
    epoch: f64,
    storms: Vec<GpuStorm>,
    record: Option<CoverKey>,
}

/// The land shares' identity: their climate record's and their coast counts' addresses.
type LandKey = (usize, usize);

/// The climate texture's identity: its record's, its land shares' and (ruling B161) the clouds' ground's addresses and the
/// season's step ([`season_step`]; `None` the year's mean).
type CoverKey = (usize, usize, usize, Option<i64>);

/// ★ THE CAP'S REACH, radians: the horizon over the clouds' tops from an eye `height_m` over a body of `radius_m` (every cloud
/// the eye sees, as the last shadow cascade's), at least [`SHADOW_FAR_M`], rounded up to a quarter octave.
fn cover_map_reach(height_m: f64, radius_m: f64) -> f64 {
    let h = height_m.max(0.0);
    let horizon =
        ((2.0 * radius_m * h).sqrt() + (2.0 * radius_m * CLOUD_TOP_M).sqrt()).max(SHADOW_FAR_M);
    (horizon.log2() * SHADOW_SPLIT_STEPS_AN_OCTAVE)
        .ceil()
        .exp2()
        .powf(1.0 / SHADOW_SPLIT_STEPS_AN_OCTAVE)
        / radius_m
}

/// ★ THE PLANET'S TURN FOR THE CLOUDS: the turn from render space into the frame of the planet whose air the sky draws (its
/// drawn placement's facing, inverted), so the weather and the volumes stand on the planet; `None` with no such realm drawn.
#[derive(Resource, Clone, Default, ExtractResource)]
#[extract_app(bevy::render::RenderApp)]
pub(crate) struct CloudFrame {
    planet_from_render: Option<Quat>,
    /// ★ THE PLANET'S STEP (step K4): last frame's render space from this frame's for a point on the planet — its last drawn
    /// placement after the inverse of this frame's — so the resolve carries a cloud's history with the planet; `None` on the
    /// first frame of a placement.
    last_from_now: Option<Mat4>,
    /// This frame's placement (centre, facing), the next frame's last.
    placement: Option<(DVec3, DQuat)>,
    /// ★ THE SKY'S BODY'S CLIMATE RECORD (C1): the year's cloud cover per climate cell rides it.
    climate: Option<Arc<vd_terrain::sea_wind::SeaWind>>,
    /// ★ THE SKY'S BODY'S STORMS (ruling B147 item 3, WP3): its storm systems as the weather book draws them at this
    /// frame's instant (one statement back), on the card's record.
    storms: Vec<GpuStorm>,
    /// ★ THE STAR'S DISC across the eye's sky, radians (the sky's own: the star's luminosity over the eye's distance): the
    /// shadows' penumbra (ruling B153); `None` with no star lighting the eye, and then no map.
    sun_disk: Option<f32>,
    /// ★ THE CLOUDS' SECOND (ruling B153): the universe's second this frame, the drift's clock; `None` before a snapshot.
    seconds: Option<f64>,
    /// ★ THE SEASON (ruling B155): the season's angle `λ` along the sky body's year, radians (the almanac's own: `sin δ =
    /// sin ε·sin λ`, nought at the north's spring equinox); `None` for an untilted body or before the declination's motion
    /// is read.
    season: Option<f64>,
    /// ★ THE CLOUDS' WATER (ruling B157): the sky body's, from its charter's air; `None` for a body with no air stated.
    water: Option<CloudWater>,
    /// ★ WHETHER THE NEAR RAIN MAY FALL ROUND THE EYE (WP4, W4.2): the eye stands in the sky's body's own realm (never in a child
    /// realm's cabin, SL3) and over its water.
    rain_allowed: bool,
    /// ★ THE SEASON'S SNOW ROWS (ruling B405, Overcast's lying snow): the sky's body's band rows and its ladder radius, m.
    season_snow: Option<(Vec<[f32; 4]>, f64)>,
    /// ★ THE SKY BODY'S AIR for the wet ground's drying (WP5 W5.2): its surface pressure (Pa), its scale height (m) and its lapse
    /// (K/m), from its charter; `None` for a body that states none.
    air_words: Option<[f64; 3]>,
    /// ★ THE LAND'S SHARE of each climate cell (ruling B157), for the record and the coast counts it was folded from (their
    /// addresses); `None` before both are here.
    land: Option<(LandKey, Arc<Vec<f32>>)>,
    /// ★ THE GROUND UNDER THE CLOUDS (ruling B161), for the pyramid level it was folded from (its address).
    ground: Option<(usize, Arc<Vec<f32>>)>,
}

/// ★ ONE STORM SYSTEM ON THE CARD (`Storm` in `clouds_media.wesl`): its centre's unit direction in the planet's frame, its
/// angular radius (its radius over the body's), its drift east and north (m/s), its central pressure's share of the
/// body's surface pressure (negative a low), and its strength on its life's curve.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct GpuStorm {
    centre: Vec3,
    reach: f32,
    drift: Vec2,
    depth: f32,
    strength: f32,
}

impl GpuStorm {
    /// The record of a system drawn by the weather book, on a body of `units`.
    fn of(
        system: &vd_client::weather_book::DrawnSystem,
        units: &vd_client::weather_book::WeatherUnits,
    ) -> GpuStorm {
        GpuStorm {
            centre: DVec3::from_array(system.dir).as_vec3(),
            reach: (system.radius_m / units.radius_m) as f32,
            drift: Vec2::new(system.drift_ms[0] as f32, system.drift_ms[1] as f32),
            depth: (system.dp_pa / units.surface_pa) as f32,
            strength: system.strength as f32,
        }
    }
}

/// ★ THE STORMS DRAWN THIS FRAME on the sky's body: the weather book's systems at the display's instant, on the body's
/// own units off its charter; none with no sky body, no charter with air, or no statement.
fn storms_of(terrain: &crate::terrain::Terrain) -> Vec<GpuStorm> {
    let Some(realm) = terrain.sky_realm else {
        return Vec::new();
    };
    let Some((book, tick)) = terrain.weather_now.as_ref() else {
        return Vec::new();
    };
    let Some(units) = terrain
        .sky_bodies
        .iter()
        .find(|b| b.realm == realm)
        .and_then(|b| vd_client::weather_book::WeatherUnits::of(&b.charter))
    else {
        return Vec::new();
    };
    book.systems_at(realm, *tick, &units)
        .iter()
        .map(|system| GpuStorm::of(system, &units))
        .collect()
}

/// The plug-in: the frame's extraction, the textures and the pipelines, the per-view march, and the node after the points
/// pass. Inert unless [`clouds_on`].
pub(crate) struct CloudsPlugin;

impl Plugin for CloudsPlugin {
    fn build(&self, app: &mut App) {
        if !clouds_on() {
            return;
        }
        embedded_asset!(app, "clouds_noise.wesl");
        embedded_asset!(app, "clouds_march.wesl");
        embedded_asset!(app, "clouds_composite.wesl");
        embedded_asset!(app, "clouds_resolve.wesl");
        embedded_asset!(app, "clouds_shadow.wesl");
        embedded_asset!(app, "clouds_sky.wesl");
        embedded_asset!(app, "clouds_cover.wesl");
        embedded_asset!(app, "clouds_cover_map.wesl");
        bevy::shader::load_shader_library!(app, "clouds_media.wesl");
        bevy::shader::load_shader_library!(app, "rain_law.wesl");
        embedded_asset!(app, "rain.wesl");
        embedded_asset!(app, "rain_particles.wesl");
        app.init_resource::<CloudFrame>()
            .add_plugins(ExtractResourcePlugin::<CloudFrame>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<SpecializedRenderPipelines<CloudsPipeline>>()
            .init_resource::<CloudsViews>()
            .add_systems(RenderStartup, init_clouds)
            // Before the view's bind groups, which bind its shadow map.
            .add_systems(
                Render,
                prepare_clouds.in_set(RenderSystems::PrepareResources),
            )
            // Since Bevy 0.20 the passes are systems of the view's schedule.
            .add_systems(
                Core3d,
                (
                    // The shadow map (and the cover map's bake) after the prepasses, before the main pass.
                    cloud_shadow_pass
                        .after(Core3dSystems::Prepass)
                        .before(Core3dSystems::MainPass),
                    // ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): after the air draws its sky-light cube and the cover
                    // map is baked, before the view's own map is filtered (the vendored generator's per-view system).
                    clouds_sky_light
                        .after(bevy::pbr::atmosphere_environment)
                        .after(cloud_shadow_pass)
                        .before(bevy::pbr::generate::view_environment_map_generator)
                        .before(Core3dSystems::MainPass),
                    // The march after the points pass, before the bloom.
                    clouds_pass
                        .in_set(Core3dSystems::EarlyPostProcess)
                        .after(crate::points::points_pass),
                ),
            );
    }
}

/// ★ THE PUBLISH: the planet's turn from the terrain's placement of the sky's realm this frame (after `place_chunks`).
pub(crate) fn publish_cloud_frame(
    terrain: Option<Res<crate::terrain::Terrain>>,
    frame: Option<ResMut<CloudFrame>>,
) {
    let (Some(terrain), Some(mut frame)) = (terrain, frame) else {
        return;
    };
    frame.climate = terrain.sky_climate();
    frame.storms = storms_of(&terrain);
    // ★ THE CLOUDS' WATER AND THE LAND'S SHARE (ruling B157): the sky body's charter's air, and the land under each climate
    // cell from the coast counts its artifact folds (once a record and its counts).
    frame.water = terrain
        .sky_bodies
        .iter()
        .find(|b| Some(b.realm) == terrain.sky_realm)
        .and_then(|b| CloudWater::of(&b.charter));
    frame.air_words = terrain
        .sky_bodies
        .iter()
        .find(|b| Some(b.realm) == terrain.sky_realm)
        .and_then(|b| {
            let c = &b.charter;
            Some([
                f64::from(c.p_surf_pa?),
                f64::from(c.scale_height_m?),
                vd_terrain::climate::lapse_rate_k_m(c.gravity_mm_s2, c.mu_q8).to_f64(),
            ])
        });
    let counts = terrain
        .sky_realm
        .and_then(|r| terrain.lane.artifact(r))
        .and_then(|a| a.counts().map(|(c, edge)| (Arc::clone(c), edge)));
    match (frame.climate.as_ref(), counts) {
        (Some(record), Some((counts, edge))) => {
            let key = (Arc::as_ptr(record) as usize, Arc::as_ptr(&counts) as usize);
            if frame.land.as_ref().is_none_or(|(k, _)| *k != key) {
                frame.land = Some((key, Arc::new(land_shares(&counts, edge, record.rows))));
            }
        }
        _ => frame.land = None,
    }
    // ★ THE GROUND UNDER THE CLOUDS (ruling B161): the sky body's pyramid folded onto the floor's grid, once a level.
    let level = terrain
        .sky_realm
        .and_then(|r| terrain.lane.artifact(r))
        .and_then(|a| {
            a.level(CLOUD_GROUND_LEVEL)
                .map(|l| (Arc::clone(l), a.head.edge, a.head.sea_m))
        });
    match level {
        Some((level, edge, sea_m)) => {
            let key = Arc::as_ptr(&level) as usize;
            if frame.ground.as_ref().is_none_or(|(k, _)| *k != key) {
                frame.ground = Some((key, Arc::new(cloud_ground(&level, edge, sea_m))));
            }
        }
        None => frame.ground = None,
    }
    frame.sun_disk = terrain.sun_disk;
    frame.seconds = terrain.cloud_seconds;
    // ★ THE SEASON (ruling B155): the terrain's reading this frame (`terrain::read_season`).
    frame.season = terrain.season;
    frame.season_snow = terrain.sky_season_snow();
    frame.rain_allowed = terrain.picture_realm.is_some()
        && terrain.picture_realm == terrain.sky_realm
        && terrain.eye_water_depth_m.is_none_or(|d| d <= 0.0);
    let now = terrain.sky_placement();
    frame.planet_from_render = now.map(|(_, facing)| facing.inverse().as_quat());
    // The step in f64: the turn between the two facings, and the shift that keeps a planet's point on the planet (small:
    // the camera's own motion in a frame), cast once.
    frame.last_from_now = match (frame.placement, now) {
        (Some((last_centre, last_facing)), Some((centre, facing))) => {
            let turn = last_facing * facing.inverse();
            let shift = last_centre - turn * centre;
            Some(Mat4::from_rotation_translation(
                turn.as_quat(),
                shift.as_vec3(),
            ))
        }
        _ => None,
    };
    frame.placement = now;
}

/// The march's uniform: `Clouds` in `clouds_march.wesl`.
#[derive(ShaderType, Clone, Copy, Default)]
struct CloudsUniform {
    view_from_clip: Mat4,
    world_from_view: Mat4,
    planet_from_render: Mat4,
    last_from_now: Mat4,
    last_clip_from_world: Mat4,
    pixel_rad: f32,
    frame: u32,
    /// The bench's debug view (`VD_CLOUDS_DEBUG`, nought for the picture): one term of the march as grey.
    debug: u32,
    /// ★ THE CLOUDS' SHELL over the eye's cap (ruling B161): its bottom and top over the sea's level.
    shell: Vec2,
    /// ★ THE FLASH IN THE CLOUDS (the night's whiteout cure, 2026-12-19): xyz the flash point in render space, w one while a
    /// flash lives (`lightning.rs`'s `BoltsNow::flash`); the march writes the clouds' factor for its light (`flash_out`).
    flash: Vec4,
}

/// The resolve's uniform: `Resolve` in `clouds_resolve.wesl` (takram's `temporalAlpha` 0.1).
#[derive(ShaderType, Clone, Copy, Default)]
struct ResolveUniform {
    has_history: u32,
    temporal_alpha: f32,
    /// ★ The checkerboard's texel of every 2 × 2 block marched this frame (0–3; ruling B271), 4 with no checkerboard.
    phase: u32,
    /// ★ THE EXPOSURE'S STEP (ruling B334, `eye_adaptation.rs`): this frame's camera exposure over the history's.
    exposure_step: f32,
}

/// ★ WHAT THE CLIENT STATES TO THE RAIN EACH FRAME (WP4, W4.2): `RainInput` in `clouds_march.wesl`.
#[derive(ShaderType, Clone, Copy, Default)]
struct RainInput {
    /// The air's velocity relative to the eye, render space, m/s; w the frame's wall seconds.
    air: Vec4,
    /// The planet's north axis in render space; w the eye's integration time, s.
    north: Vec4,
    /// x: one where the near rain may fall round the eye (`CloudFrame::rain_allowed`); y: where the near pass ends and the far
    /// rain's medium begins, m ([`rain_hand_over_m`]; nought with the near pass off); z: the bench's held rate
    /// ([`RAIN_HOLD_MM_H`]); w: one with the rain drawn ([`RAIN_ON`]).
    flags: Vec4,
}

/// ★ THE NEAR RAIN'S VIEW (WP4, W4.2): `RainView` in `rain.wesl`.
#[derive(ShaderType, Clone, Copy, Default)]
struct RainView {
    view_from_clip: Mat4,
    world_from_view: Mat4,
    /// x: one display pixel's angle, radians; zw: the display's size, pixels.
    pixel: Vec4,
    /// The unjittered projection times the view's inverse (the particles' quads, `rain_particles.wesl`).
    clip_from_world: Mat4,
}

/// ★ THE RAIN HERE's size on the card (`RainHere` in `clouds_march.wesl`): twelve four-word rows.
const RAIN_HERE_BYTES: u64 = 14 * 16;

/// ★ THE RAIN'S DROPS AND THE SNOW'S FLAKES, OVERCAST'S (ruling B405; `rain_particles.wesl`): Overcast's falling drops and
/// flakes ported whole. `VD_RAIN_PARTICLES=0` draws the sheets (W4.2) instead, the control; on by default.
static RAIN_PARTICLES: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_RAIN_PARTICLES").map_or(true, |v| v.trim() != "0"));

/// The bench's weather log (`VD_WEATHER_LOG=1`): the wind at the eye every few seconds, and once the cells' wind speeds.
static WEATHER_LOG: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_WEATHER_LOG").is_ok_and(|v| v.trim() == "1"));

/// The bench's view of the fresh snow (`VD_FRESH_DEBUG=1`).
static FRESH_DEBUG: std::sync::LazyLock<u8> =
    std::sync::LazyLock::new(|| std::env::var("VD_FRESH_DEBUG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));

/// ★ THE SEASON'S LINE AND GAIN at a latitude whose sine is `sin_lat` (`ladder_fade.wesl`'s `season_snow_at` on the same
/// rows: the header `[bands, …]`, then two bands a row `[line, gain, line, gain]`, each line held at the ground's top
/// (`SEASON_TOP_M`), the bands blended between their centres); `None` with no bands.
fn season_line_at(rows: &[[f32; 4]], sin_lat: f64) -> Option<(f64, f64)> {
    let bands = rows.first()?[0] as usize;
    if bands < 2 || rows.len() < 1 + bands.div_ceil(2) {
        return None;
    }
    let band = |i: usize| {
        let row = rows[1 + i / 2];
        let (line, gain) = if i % 2 == 1 { (row[2], row[3]) } else { (row[0], row[1]) };
        (f64::from(line), f64::from(gain))
    };
    let x = ((sin_lat.clamp(-1.0, 1.0).asin() / std::f64::consts::PI + 0.5) * bands as f64 - 0.5)
        .clamp(0.0, (bands - 1) as f64);
    let i = x.floor() as usize;
    let j = (i + 1).min(bands - 1);
    let ((la, ga), (lb, gb)) = (band(i), band(j));
    let (la, lb) = (la.min(SEASON_TOP_M), lb.min(SEASON_TOP_M));
    let w = x - i as f64;
    Some((la + (lb - la) * w, ga + (gb - ga) * w))
}

/// The ground's top for the season's line, m over the ladder radius (`ladder_fade.wesl`'s `SEASON_TOP_M`).
const SEASON_TOP_M: f64 = 9_100.0;

/// ★ THE WEATHER'S LATTICE PERIOD, m (ruling B405; `pbr_functions.wesl`'s `WEATHER_PERIOD_M`): the skewed lattice the puddles'
/// noise and the rain's ripples stand on, its unit cell about a third of a metre (Overcast's ripples' three cells a metre).
const WEATHER_PERIOD_M: f64 = 1.2;

/// Overcast's drops' and flakes' boxes, m a side (`rain_particles.wesl`'s `DROP_BOX`, `FLAKE_BOX`: the eye in each's middle).
const RAIN_DROP_BOX_M: f64 = 36.0;
const RAIN_FLAKE_BOX_M: f64 = 24.0;

/// The most drops and flakes drawn together (Overcast's downpour and blizzard with the cubes' extra height, and past them).
const RAIN_DROPS_MOST: u32 = 1 << 18;

/// The size of `Falling` in `rain_particles.wesl`: four words and five four-word rows.
const RAIN_FALLING_BYTES: u64 = 16 + 5 * 16;

/// The draws' indirect words: the drops and flakes, then Overcast's splashes (`rain_particles.wesl`'s `draw_args`).
const RAIN_DRAW_ARGS_BYTES: u64 = 2 * 16;

/// ★ THE CLIENT'S WORDS each frame (`RainBox` in `rain_particles.wesl`).
#[derive(ShaderType, Clone, Copy)]
struct RainBox {
    /// xyz: the eye's place in the planet's frame modulo the drops' box; w: one when the drops draw.
    eye_mod: Vec4,
    /// xyz: the climate's wind at the eye, the planet's frame, m/s; w: the frame's step, s.
    wind: Vec4,
    /// xyz: the eye's down, the planet's frame; w: the wall clock, s (wrapped).
    down: Vec4,
    /// xyz: the eye's place modulo the flakes' box; w: the most instances drawn.
    eye_mod_flakes: Vec4,
    /// The rotation from the planet's frame into render space.
    render_from_planet: Mat4,
    /// xyz: the eye's own velocity over the planet, the planet's frame, m/s (the far rain's grid stays in the world).
    eye_velocity: Vec4,
    /// ★ THE LIGHTNING'S BOLTS (ruling B407, `lightning.rs`): each line's points in render space (w its width, m), and each
    /// line's intensity, cd a metre (w the lines drawn).
    bolts: [Vec4; crate::lightning::LINES * crate::lightning::POINTS],
    bolt_lines: Vec4,
    /// ★ THE FLASH (`lightning.rs`'s `BoltsNow::flash`): xyz its point in render space, w its light, lm over the eye's time
    /// (nought: none); x the storm cloud's diffusing radius round it, m, y its illuminance at the eye, lux.
    flash: Vec4,
    flash_more: Vec4,
}

impl Default for RainBox {
    fn default() -> Self {
        RainBox {
            eye_mod: Vec4::ZERO,
            wind: Vec4::ZERO,
            down: Vec4::ZERO,
            eye_mod_flakes: Vec4::ZERO,
            render_from_planet: Mat4::IDENTITY,
            eye_velocity: Vec4::ZERO,
            bolts: [Vec4::ZERO; crate::lightning::LINES * crate::lightning::POINTS],
            bolt_lines: Vec4::ZERO,
            flash: Vec4::ZERO,
            flash_more: Vec4::ZERO,
        }
    }
}

/// ★ THE EYE'S INTEGRATION TIME, s (WP4, the weather design §18): the time over which the eye sums a moving drop into a
/// streak — Bloch's critical duration at daylight levels, ~20–30 ms (Webvision after Hart 1987; perceived smear grows to ~40
/// ms, Burr 1980), a NAMED reading until Barlow 1958 is read at source; its rise toward ~100 ms in the dark (rod vision) by the
/// eye's adaptation is owed.
pub(crate) const EYE_INTEGRATION_S: f32 = 0.025;

/// ★ THE FLASH FACTOR'S SCALE (the night's whiteout cure): the march stores the clouds' factor for the flash's light times
/// the exposure and this, so a half float holds it (a factor of ~10⁻⁷ m⁻² sr⁻¹ by a day's exposure of ~10⁻⁴ underflows);
/// the composite takes the flash's light over it.
pub(crate) const FLASH_FACTOR_SCALE: f32 = 1.0e9;
/// The flash's tint (Overcast's sky flash `(1.0, 1.05, 1.3)` at unit luminance), as the rain's pass takes it.
const FLASH_TINT: [f32; 3] = [0.9461, 0.9934, 1.2299];

/// ★ THE NEAR PASS'S LAYERS (`rain.wesl`'s `CELL_DENSITY`, `CELL_ALONG_M`, `LAYER_RATIO`, `CELL_LEAST_PIXELS`): the layer whose
/// cells across reach two display pixels ends the near pass, `d = √(1/(n·c·(q − 1)·2·δ))` for a pixel of `δ` radians — where the far
/// rain's medium begins (W4.3).
fn rain_hand_over_m(pixel_rad: f32) -> f32 {
    const CELL_DENSITY: f32 = 300.0;
    const CELL_ALONG_M: f32 = 0.3;
    const LAYER_RATIO: f32 = 1.25;
    const CELL_LEAST_PIXELS: f32 = 2.0;
    (1.0 / (CELL_DENSITY
        * CELL_ALONG_M
        * (LAYER_RATIO - 1.0)
        * CELL_LEAST_PIXELS
        * pixel_rad.max(1.0e-9)))
    .sqrt()
}

/// ★ THE BENCH'S HELD RAIN ROUND THE EYE (`VD_RAIN_HOLD_MM_H=<mm/h>`): the near pass drawn at a stated rate in place of the
/// law's (a bench's control, to judge the drawing at heavier rain than a calm body gives); nought, the default, the law's.
static RAIN_HOLD_MM_H: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
    std::env::var("VD_RAIN_HOLD_MM_H")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0.0)
});

/// ★ THE RAIN'S SWITCH (`VD_RAIN=0` draws no rain, near or far: the bench's control; on by default).
static RAIN_ON: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_RAIN").map_or(true, |v| v.trim() != "0"));

/// takram's `temporalAlpha`: the share of this frame's march in the resolve's blend.
const TEMPORAL_ALPHA: f32 = 0.1;

/// One of takram's textures: its view of every level, and one view a level for its generation.
struct CloudTexture {
    sampled: TextureView,
    levels: Vec<TextureView>,
    size: u32,
    _texture: Texture,
}

impl CloudTexture {
    fn new(device: &RenderDevice, label: &'static str, size: u32, volume: bool) -> CloudTexture {
        // Every texture with its whole mip chain (a volume's for the shadow map's band-limited reads, 2026-11-01).
        let levels = size.ilog2() + 1;
        let (dimension, view_dimension, depth) = if volume {
            (TextureDimension::D3, TextureViewDimension::D3, size)
        } else {
            (TextureDimension::D2, TextureViewDimension::D2, 1)
        };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: depth,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let level_view = |level: u32| {
            texture.create_view(&TextureViewDescriptor {
                label: Some(label),
                dimension: Some(view_dimension),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..default()
            })
        };
        CloudTexture {
            sampled: texture.create_view(&TextureViewDescriptor {
                label: Some(label),
                dimension: Some(view_dimension),
                ..default()
            }),
            levels: (0..levels).map(level_view).collect(),
            size,
            _texture: texture,
        }
    }
}

/// The four textures, the samplers, and whether the textures are built.
struct CloudTextures {
    local_weather: CloudTexture,
    turbulence: CloudTexture,
    shape: CloudTexture,
    shape_detail: CloudTexture,
    /// The sky's light by height and sun (written each frame before the march).
    sky_table: TextureView,
    _sky_table: Texture,
    /// The weather's values counted (`clouds_cover.wesl`) and the coverage that draws each cover at each level.
    cover_histogram: Buffer,
    coverage_lut: TextureView,
    _coverage_lut: Texture,
    /// ★ THE DEVIATES' TABLE (the thickness law's bench, ruling B418; `clouds_cover.wesl`'s `cover_deviates`): the weather's
    /// and the shape noise's own distribution functions at every level, their bins' edges across.
    deviate_table: TextureView,
    _deviate_table: Texture,
    /// ★ THE STORM'S CLOUD (WP3, `storm_composite`): the composite's clear-sky ratio over its background, halved into a
    /// byte (the ratio lies under two), on the composite's own 41 × 41 grid.
    storm_table: TextureView,
    _storm_table: Texture,
    /// ★ THE SHAPE'S EXPECTED VALUE (C5, `clouds_cover.wesl`'s `shape_mean`): across the weather's density, a layer a channel.
    shape_mean: TextureView,
    _shape_mean: Texture,
    /// ★ THE VISIBLE COVER's counts and THE COVERAGE that draws a cover, at every weather level (C5, `clouds_cover.wesl`'s
    /// `cover_visible`, `drawn_coverage`).
    visible_counts: Buffer,
    /// ★ THE VISIBLE COVER READ BACK (the bench's `VD_CLOUDS_VISIBLE_LOG=1`, 2026-12-19, the clouds' far/near switch): a copy of
    /// the counts, mapped once a table is built and logged (each coverage's visible share at each level, sea and land).
    visible_read: Buffer,
    visible_reading: Arc<std::sync::atomic::AtomicU8>,
    /// When the copy was made (the map waits for its frame's submission: the node runs more than once a frame).
    visible_copied: std::sync::Mutex<Option<std::time::Instant>>,
    drawn_coverage: TextureView,
    _drawn_coverage: Texture,
    /// ★ THE FAR PROFILE (C5): the near field's mean extinction by height for each visible cover, and its sums.
    profile_sums: Buffer,
    far_profile: TextureView,
    _far_profile: Texture,
    /// ★ THE PARENT FIELD (C5, `clouds_cover.wesl`'s `parent_sample`, `parent_table`): its samples, the body's radius, the
    /// threshold table, and the radius and the break (their bits) the table is wanted for and was built for — built again for
    /// each body.
    parent_samples: Buffer,
    parent_body: Buffer,
    parent_table: TextureView,
    _parent_table: Texture,
    parent_want: AtomicU64,
    parent_built: AtomicU64,
    /// ★ THE CLOUDS' WATER (ruling B157): its statement, and the statement's key the visible cover's and the far profile's
    /// tables are wanted for and were built for — measured again for each body's air.
    water: Buffer,
    water_want: AtomicU64,
    water_built: AtomicU64,
    /// Longitude repeating, latitude (and the table's cover) clamped.
    cover_sampler: Sampler,
    linear_repeat: Sampler,
    march_sampler: Sampler,
    built: AtomicBool,
}

/// The pass's layouts, pipelines and textures.
#[derive(Resource)]
struct CloudsPipeline {
    out3d_layout: BindGroupLayoutDescriptor,
    out2d_layout: BindGroupLayoutDescriptor,
    downsample_layout: BindGroupLayoutDescriptor,
    downsample3d_layout: BindGroupLayoutDescriptor,
    march_layout: BindGroupLayoutDescriptor,
    resolve_layout: BindGroupLayoutDescriptor,
    composite_layout: BindGroupLayoutDescriptor,
    shadow_layout: BindGroupLayoutDescriptor,
    sky_layout: BindGroupLayoutDescriptor,
    cover_layout: BindGroupLayoutDescriptor,
    local_weather: CachedComputePipelineId,
    turbulence: CachedComputePipelineId,
    shape: CachedComputePipelineId,
    shape_detail: CachedComputePipelineId,
    downsample: CachedComputePipelineId,
    downsample3d: CachedComputePipelineId,
    march: CachedComputePipelineId,
    resolve: CachedComputePipelineId,
    shadow: CachedComputePipelineId,
    sky: CachedComputePipelineId,
    cover_histogram: CachedComputePipelineId,
    cover_lut: CachedComputePipelineId,
    shape_mean: CachedComputePipelineId,
    shape_histogram: CachedComputePipelineId,
    cover_deviates: CachedComputePipelineId,
    visible_layout: BindGroupLayoutDescriptor,
    cover_visible: CachedComputePipelineId,
    drawn_coverage: CachedComputePipelineId,
    parent_layout: BindGroupLayoutDescriptor,
    parent_sample: CachedComputePipelineId,
    parent_table: CachedComputePipelineId,
    cover_map_layout: BindGroupLayoutDescriptor,
    cover_map: CachedComputePipelineId,
    /// ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): the march's bindings and the air's sky-light cube, read and written.
    sky_light_layout: BindGroupLayoutDescriptor,
    sky_light: CachedComputePipelineId,
    /// ★ THE RAIN HERE (WP4, W4.2): the march's bindings, one thread a frame.
    rain_here: CachedComputePipelineId,
    /// ★ THE NEAR RAIN (WP4, W4.2): its layout and shader (its pipeline a view's format's, `CloudsViews::rain_pipelines`).
    rain_layout: BindGroupLayoutDescriptor,
    rain_shader: Handle<Shader>,
    /// ★ THE RAIN AS PARTICLES (ruling B404, slice R1): the step's layout and pipeline, the draw's layout and shader.
    drops_step_layout: BindGroupLayoutDescriptor,
    drops_step: CachedComputePipelineId,
    drops_layout: BindGroupLayoutDescriptor,
    drops_shader: Handle<Shader>,
    composite_shader: Handle<Shader>,
    fullscreen: VertexState,
    textures: CloudTextures,
}

fn init_clouds(
    mut commands: Commands,
    fullscreen: Res<FullscreenShader>,
    assets: Res<AssetServer>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let out3d_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_out3d_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            ((
                0,
                texture_storage_3d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
            ),),
        ),
    );
    let out2d_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_out2d_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            ((
                1,
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
            ),),
        ),
    );
    let downsample_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_downsample_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    1,
                    texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                ),
                (2, texture_2d(TextureSampleType::Float { filterable: true })),
            ),
        ),
    );
    // ★ A VOLUME'S LEVEL from the one under it (2026-11-01: the shadow map reads the noises at its texel's scale).
    let downsample3d_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_downsample3d_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    0,
                    texture_storage_3d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                ),
                (3, texture_3d(TextureSampleType::Float { filterable: true })),
            ),
        ),
    );
    // The air's own bindings at the air's own numbers (`bevy_pbr::atmosphere::bindings`), then the march's (past the
    // builder's thirty-two, the cover map's and the drift's apart).
    let mut march_entries = BindGroupLayoutEntries::with_indices(
        ShaderStages::COMPUTE,
        (
            (0, uniform_buffer::<GpuAtmosphere>(true)),
            (1, uniform_buffer::<GpuAtmosphereSettings>(true)),
            (3, uniform_buffer::<bevy::render::view::ViewUniform>(true)),
            (4, uniform_buffer::<GpuLights>(true)),
            (5, texture_2d(TextureSampleType::Float { filterable: true })),
            (6, texture_2d(TextureSampleType::Float { filterable: true })),
            (7, sampler(SamplerBindingType::Filtering)),
            (8, texture_2d(TextureSampleType::Float { filterable: true })),
            (9, texture_2d(TextureSampleType::Float { filterable: true })),
            (12, sampler(SamplerBindingType::Filtering)),
            (20, uniform_buffer::<CloudsUniform>(false)),
            (
                21,
                texture_3d(TextureSampleType::Float { filterable: true }),
            ),
            (22, sampler(SamplerBindingType::Filtering)),
            (23, texture_depth_2d()),
            (
                24,
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
            ),
            (
                25,
                texture_3d(TextureSampleType::Float { filterable: true }),
            ),
            (
                26,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                27,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                28,
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
            ),
            (
                29,
                texture_2d_array(TextureSampleType::Float { filterable: true }),
            ),
            (30, uniform_buffer::<CloudShadowUniform>(false)),
            (
                31,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                33,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (34, sampler(SamplerBindingType::Filtering)),
            (
                35,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                66,
                texture_2d(TextureSampleType::Float { filterable: false }),
            ),
            (36, storage_buffer_read_only_sized(false, None)),
            (
                37,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                38,
                texture_2d(TextureSampleType::Float { filterable: false }),
            ),
            (
                39,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                50,
                texture_2d(TextureSampleType::Float { filterable: false }),
            ),
            (
                47,
                texture_2d(TextureSampleType::Float { filterable: false }),
            ),
        ),
    )
    .to_vec();
    march_entries.extend_from_slice(&BindGroupLayoutEntries::with_indices(
        ShaderStages::COMPUTE,
        (
            (
                52,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (53, uniform_buffer::<CoverMapUniform>(false)),
            (
                60,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (61, uniform_buffer::<CoverMapUniform>(false)),
            (54, uniform_buffer::<CloudsDrift>(false)),
            (56, uniform_buffer::<CloudWater>(false)),
            (
                58,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                59,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                62,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (63, storage_buffer_sized(false, None)),
            (64, uniform_buffer::<RainInput>(false)),
            // ★ The flash's factor in the clouds (`clouds_march.wesl`'s `flash_out`).
            (
                65,
                texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
            ),
        ),
    ));
    let march_layout = BindGroupLayoutDescriptor::new("vd_clouds_march_layout", &march_entries);
    // ★ THE SKY-LIGHT PASS (ruling B157): the march's bindings, the air's sky-view table and the cube (written only).
    let mut sky_light_entries = march_entries.clone();
    sky_light_entries.extend_from_slice(&BindGroupLayoutEntries::with_indices(
        ShaderStages::COMPUTE,
        (
            // ★ The air's frame (2026-10-31): the sky-view table's own, read back by the vendored
            // `direction_world_to_atmosphere`.
            (2, uniform_buffer::<AtmosphereTransform>(true)),
            (
                10,
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
            (
                57,
                texture_storage_2d_array(
                    TextureFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    ));
    let sky_light_layout =
        BindGroupLayoutDescriptor::new("vd_clouds_sky_light_layout", &sky_light_entries);
    let mut sky_light_defs = cover_defs();
    // The bench's control: the pass writes the air's own texel alone (`VD_CLOUDS_SKY_LIGHT=air`).
    if std::env::var("VD_CLOUDS_SKY_LIGHT").is_ok_and(|v| v.trim() == "air") {
        sky_light_defs.push("SKY_LIGHT_AIR_ONLY".into());
    }
    let sky_light = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_sky_light".into()),
        layout: vec![sky_light_layout.clone()],
        shader_defs: sky_light_defs,
        shader: load_embedded_asset!(assets.as_ref(), "clouds_march.wesl"),
        entry_point: Some("sky_light_clouds".into()),
        ..default()
    });
    // The sky table's pass: the air's own bindings at the air's own numbers, then the table.
    let sky_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_sky_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, uniform_buffer::<GpuAtmosphere>(true)),
                (1, uniform_buffer::<GpuAtmosphereSettings>(true)),
                (4, uniform_buffer::<GpuLights>(true)),
                (5, texture_2d(TextureSampleType::Float { filterable: true })),
                (6, texture_2d(TextureSampleType::Float { filterable: true })),
                (7, sampler(SamplerBindingType::Filtering)),
                (8, texture_2d(TextureSampleType::Float { filterable: true })),
                (9, texture_2d(TextureSampleType::Float { filterable: true })),
                (12, sampler(SamplerBindingType::Filtering)),
                (
                    14,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
            ),
        ),
    );
    // The shadow map's march: its statement and its layers, then the textures at the media module's numbers.
    let shadow_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_shadow_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, uniform_buffer::<CloudShadowUniform>(false)),
                (
                    1,
                    texture_storage_2d_array(
                        TextureFormat::Rgba16Float,
                        StorageTextureAccess::WriteOnly,
                    ),
                ),
                (2, uniform_buffer::<UVec4>(false)),
                (
                    21,
                    texture_3d(TextureSampleType::Float { filterable: true }),
                ),
                (22, sampler(SamplerBindingType::Filtering)),
                (
                    25,
                    texture_3d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    26,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    27,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    33,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (34, sampler(SamplerBindingType::Filtering)),
                (
                    35,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    66,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (36, storage_buffer_read_only_sized(false, None)),
                (
                    37,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    38,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    39,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    50,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    52,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (53, uniform_buffer::<CoverMapUniform>(false)),
                (
                    60,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (61, uniform_buffer::<CoverMapUniform>(false)),
                (54, uniform_buffer::<CloudsDrift>(false)),
                (56, uniform_buffer::<CloudWater>(false)),
                (
                    58,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    59,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
            ),
        ),
    );
    let resolve_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_resolve_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, texture_2d(TextureSampleType::Float { filterable: true })),
                (1, texture_2d(TextureSampleType::Float { filterable: true })),
                (2, texture_2d(TextureSampleType::Float { filterable: true })),
                (3, sampler(SamplerBindingType::Filtering)),
                (
                    4,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                (5, uniform_buffer::<ResolveUniform>(false)),
            ),
        ),
    );
    let composite_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_composite_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, texture_2d(TextureSampleType::Float { filterable: true })),
                (1, sampler(SamplerBindingType::Filtering)),
                // ★ The flash in the clouds: the march's factor and this frame's light (rgb, over the factor's scale).
                (2, texture_2d(TextureSampleType::Float { filterable: true })),
                (3, uniform_buffer_sized(false, None)),
            ),
        ),
    );
    let noise_shader = load_embedded_asset!(assets.as_ref(), "clouds_noise.wesl");
    let generator = |entry: &'static str, layout: &BindGroupLayoutDescriptor| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("vd_clouds_{entry}").into()),
            layout: vec![layout.clone()],
            shader: noise_shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let local_weather = generator("local_weather", &out2d_layout);
    let turbulence = generator("turbulence", &out2d_layout);
    let shape = generator("shape", &out3d_layout);
    let shape_detail = generator("shape_detail", &out3d_layout);
    let downsample = generator("downsample_2d", &downsample_layout);
    let downsample3d = generator("downsample_3d", &downsample3d_layout);
    let march = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_march".into()),
        layout: vec![march_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_march.wesl"),
        entry_point: Some("march".into()),
        ..default()
    });
    let rain_here = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_rain_here".into()),
        layout: vec![march_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_march.wesl"),
        entry_point: Some("rain_here_now".into()),
        ..default()
    });
    let rain_layout = BindGroupLayoutDescriptor::new(
        "vd_rain_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, uniform_buffer::<ViewUniform>(true)),
                (1, storage_buffer_read_only_sized(false, None)),
                (2, uniform_buffer::<RainView>(false)),
                (3, texture_depth_2d()),
            ),
        ),
    );
    let drops_step_layout = BindGroupLayoutDescriptor::new(
        "vd_rain_drops_step_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (1, storage_buffer_read_only_sized(false, None)),
                (3, uniform_buffer::<RainBox>(false)),
                (4, storage_buffer_sized(false, None)),
                (8, storage_buffer_sized(false, None)),
            ),
        ),
    );
    let drops_step = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_rain_drops_step".into()),
        layout: vec![drops_step_layout.clone()],
        shader: load_embedded_asset!(assets.as_ref(), "rain_particles.wesl"),
        entry_point: Some("advance_drops".into()),
        ..default()
    });
    let drops_layout = BindGroupLayoutDescriptor::new(
        "vd_rain_drops_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::VERTEX_FRAGMENT,
            (
                (0, uniform_buffer::<ViewUniform>(true)),
                (1, storage_buffer_read_only_sized(false, None)),
                (3, uniform_buffer::<RainBox>(false)),
                (5, uniform_buffer::<RainView>(false)),
                (6, texture_depth_2d()),
                (9, storage_buffer_read_only_sized(false, None)),
            ),
        ),
    );
    let resolve = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_resolve".into()),
        layout: vec![resolve_layout.clone()],
        shader: load_embedded_asset!(assets.as_ref(), "clouds_resolve.wesl"),
        entry_point: Some("resolve_clouds".into()),
        ..default()
    });
    let shadow = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_shadow".into()),
        layout: vec![shadow_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_shadow.wesl"),
        entry_point: Some("march_shadow_map".into()),
        ..default()
    });
    // The coverage table's passes: the weather texture at the media module's number, the counts, the table.
    let cover_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_cover_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    26,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (40, storage_buffer_sized(false, None)),
                (
                    41,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                (
                    21,
                    texture_3d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    42,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                (
                    25,
                    texture_3d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    67,
                    texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::WriteOnly),
                ),
            ),
        ),
    );
    let cover_shader = load_embedded_asset!(assets.as_ref(), "clouds_cover.wesl");
    let cover_pass = |entry: &'static str| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("vd_clouds_{entry}").into()),
            layout: vec![cover_layout.clone()],
            shader: cover_shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let cover_histogram = cover_pass("cover_histogram");
    let cover_lut = cover_pass("cover_lut");
    let shape_mean = cover_pass("shape_mean");
    let shape_histogram = cover_pass("shape_histogram");
    let cover_deviates = cover_pass("cover_deviates");
    // ★ THE VISIBLE COVER (C5): the full near medium's bindings at the media module's numbers, the counts and the table of the
    // coverage that draws a cover.
    let visible_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_visible_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    21,
                    texture_3d(TextureSampleType::Float { filterable: true }),
                ),
                (22, sampler(SamplerBindingType::Filtering)),
                (
                    25,
                    texture_3d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    26,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    27,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    38,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    66,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (43, storage_buffer_sized(false, None)),
                (
                    44,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                (45, storage_buffer_sized(false, None)),
                (
                    46,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                (56, uniform_buffer::<CloudWater>(false)),
            ),
        ),
    );
    // ★ THE PARENT FIELD'S THRESHOLD TABLE (C5): its samples, the table and the body's radius.
    let parent_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_parent_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (48, storage_buffer_sized(false, None)),
                (
                    49,
                    texture_storage_2d(TextureFormat::Rgba32Float, StorageTextureAccess::WriteOnly),
                ),
                (51, uniform_buffer::<Vec4>(false)),
            ),
        ),
    );
    let parent_pass = |entry: &'static str| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("vd_clouds_{entry}").into()),
            layout: vec![parent_layout.clone()],
            shader: cover_shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    // ★ THE COVER MAP'S BAKE (ruling B153): the climate, the storms, the parent's table, the map's statement, the drift, the map.
    let cover_map_layout = BindGroupLayoutDescriptor::new(
        "vd_clouds_cover_map_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    33,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (34, sampler(SamplerBindingType::Filtering)),
                (36, storage_buffer_read_only_sized(false, None)),
                (
                    37,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (
                    50,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (53, uniform_buffer::<CoverMapUniform>(false)),
                (54, uniform_buffer::<CloudsDrift>(false)),
                (
                    55,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                // (ruling B405) the body's lapse for the rain's phase and the ground's freeze in the wet ground's bake.
                (56, uniform_buffer::<CloudWater>(false)),
                // (ruling B405) the fresh snow's map.
                (
                    65,
                    texture_storage_2d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
                ),
                // (WP5 W5.2) the air under the clouds: the season's drying for the wet ground's bake.
                (
                    62,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
            ),
        ),
    );
    let cover_map = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_cover_map".into()),
        layout: vec![cover_map_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_cover_map.wesl"),
        entry_point: Some("bake_cover_map".into()),
        ..default()
    });
    let parent_sample = parent_pass("parent_sample");
    let parent_table = parent_pass("parent_table");
    let parent_samples = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_parent_samples"),
        contents: &vec![0u8; (PARENT_SAMPLES * 4) as usize],
        usage: BufferUsages::STORAGE,
    });
    let parent_body = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_parent_body"),
        contents: &[0u8; 16],
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let parent_texture = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_parent_table"),
        size: Extent3d {
            width: PARENT_TABLE_STEPS,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba32Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let visible_pass = |entry: &'static str| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("vd_clouds_{entry}").into()),
            layout: vec![visible_layout.clone()],
            shader: cover_shader.clone(),
            // (The thickness law's bench measures its own tables: the visible cover and the far profile of ITS medium.)
            shader_defs: cover_defs()
                .into_iter()
                .filter(|d| matches!(d, bevy::shader::ShaderDefVal::Bool(name, true) if name == "CLOUD_FORM"))
                .collect(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let cover_visible = visible_pass("cover_visible");
    let drawn_coverage = visible_pass("drawn_coverage");
    // ★ Each table twice (ruling B157): over the sea's droplets, then over land's.
    let visible_counts = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_visible_counts"),
        contents: &vec![0u8; VISIBLE_COUNTS_BYTES as usize],
        // (COPY_SRC for the bench's read back, `VD_CLOUDS_VISIBLE_LOG`.)
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    });
    let visible_read = device.create_buffer(&BufferDescriptor {
        label: Some("vd_clouds_visible_read"),
        size: VISIBLE_COUNTS_BYTES,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let profile_sums = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_profile_sums"),
        contents: &vec![0u8; (SURFACES * VISIBLE_STEPS * COLUMN_SAMPLES * 4) as usize],
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    });
    let water = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_water"),
        contents: &vec![0u8; CloudWater::min_size().get() as usize],
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    });
    let far_profile = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_far_profile"),
        size: Extent3d {
            width: DRAWN_COVERS,
            height: SURFACES * COLUMN_SAMPLES,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let drawn_coverage_table = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_drawn_coverage"),
        size: Extent3d {
            width: DRAWN_COVERS,
            height: SURFACES * VISIBLE_LEVELS,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    // ★ THE SHAPE'S EXPECTED VALUE (C5): a table across the weather's density, a layer a channel.
    let shape_mean_table = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_shape_mean"),
        size: Extent3d {
            width: SHAPE_MEAN_STEPS,
            // The table, and (ruling B153) the noises' own means in its second row.
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let weather_levels = WEATHER_SIZE.ilog2() + 1;
    let shape_levels = SHAPE_SIZE.ilog2() + 1;
    // The weather's high channel at every level, then (ruling B418's deviates' table) the shape noise's filtered reads at every
    // level.
    let cover_counts = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_cover_histogram"),
        contents: &vec![0u8; ((weather_levels + shape_levels) * COVER_BINS * 4) as usize],
        usage: BufferUsages::STORAGE,
    });
    let deviate_table = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_deviate_table"),
        size: Extent3d {
            width: COVER_BINS + 1,
            height: shape_levels,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba32Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let coverage_table = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_coverage_lut"),
        size: Extent3d {
            width: COVER_STEPS,
            height: weather_levels,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    // ★ THE STORM'S CLOUD (WP3): the published composite's clear-sky ratio, built once.
    let cells = crate::storm_composite::COMPOSITE_CELLS as u32;
    let storm_table = device.create_texture_with_data(
        &queue,
        &TextureDescriptor {
            label: Some("vd_clouds_storm_table"),
            size: Extent3d {
                width: cells,
                height: cells,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R8Unorm,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        TextureDataOrder::LayerMajor,
        &crate::storm_composite::clear_ratio()
            .iter()
            .map(|r| (r * 0.5 * 255.0).round() as u8)
            .collect::<Vec<u8>>(),
    );
    let cover_sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("vd_clouds_cover_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    let sky = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_sky".into()),
        layout: vec![sky_layout.clone()],
        shader: load_embedded_asset!(assets.as_ref(), "clouds_sky.wesl"),
        entry_point: Some("sky_light_table".into()),
        ..default()
    });
    let sky_table = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_sky_table"),
        size: Extent3d {
            width: SKY_TABLE_WIDTH,
            height: SKY_TABLE_HEIGHTS,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let linear_repeat = device.create_sampler(&SamplerDescriptor {
        label: Some("vd_clouds_linear_repeat"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        address_mode_w: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: bevy::render::render_resource::MipmapFilterMode::Linear,
        ..default()
    });
    let march_sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("vd_clouds_march_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    commands.insert_resource(CloudCover::of(&device, &queue, None, None, None, None, None));
    commands.insert_resource(CloudStorms::of(&device, &[]));
    commands.insert_resource(CloudsPipeline {
        out3d_layout,
        out2d_layout,
        downsample_layout,
        downsample3d_layout,
        march_layout,
        resolve_layout,
        composite_layout,
        shadow_layout,
        sky_layout,
        cover_layout,
        local_weather,
        turbulence,
        shape,
        shape_detail,
        downsample,
        downsample3d,
        march,
        resolve,
        shadow,
        sky,
        cover_histogram,
        cover_lut,
        shape_mean,
        shape_histogram,
        cover_deviates,
        visible_layout,
        cover_visible,
        drawn_coverage,
        parent_layout,
        parent_sample,
        parent_table,
        cover_map_layout,
        cover_map,
        sky_light_layout,
        sky_light,
        rain_here,
        rain_layout,
        rain_shader: load_embedded_asset!(assets.as_ref(), "rain.wesl"),
        drops_step_layout,
        drops_step,
        drops_layout,
        drops_shader: load_embedded_asset!(assets.as_ref(), "rain_particles.wesl"),
        composite_shader: load_embedded_asset!(assets.as_ref(), "clouds_composite.wesl"),
        fullscreen: fullscreen.to_vertex_state(),
        textures: CloudTextures {
            local_weather: CloudTexture::new(
                &device,
                "vd_clouds_local_weather",
                WEATHER_SIZE,
                false,
            ),
            turbulence: CloudTexture::new(&device, "vd_clouds_turbulence", TURBULENCE_SIZE, false),
            shape: CloudTexture::new(&device, "vd_clouds_shape", SHAPE_SIZE, true),
            shape_detail: CloudTexture::new(
                &device,
                "vd_clouds_shape_detail",
                SHAPE_DETAIL_SIZE,
                true,
            ),
            sky_table: sky_table.create_view(&TextureViewDescriptor::default()),
            _sky_table: sky_table,
            cover_histogram: cover_counts,
            coverage_lut: coverage_table.create_view(&TextureViewDescriptor::default()),
            _coverage_lut: coverage_table,
            deviate_table: deviate_table.create_view(&TextureViewDescriptor::default()),
            _deviate_table: deviate_table,
            storm_table: storm_table.create_view(&TextureViewDescriptor::default()),
            _storm_table: storm_table,
            shape_mean: shape_mean_table.create_view(&TextureViewDescriptor::default()),
            _shape_mean: shape_mean_table,
            visible_counts,
            visible_read,
            visible_reading: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            visible_copied: std::sync::Mutex::new(None),
            drawn_coverage: drawn_coverage_table.create_view(&TextureViewDescriptor::default()),
            _drawn_coverage: drawn_coverage_table,
            profile_sums,
            far_profile: far_profile.create_view(&TextureViewDescriptor::default()),
            _far_profile: far_profile,
            parent_samples,
            parent_body,
            parent_table: parent_texture.create_view(&TextureViewDescriptor::default()),
            _parent_table: parent_texture,
            parent_want: AtomicU64::new(0),
            parent_built: AtomicU64::new(0),
            water,
            water_want: AtomicU64::new(0),
            water_built: AtomicU64::new(0),
            cover_sampler,
            linear_repeat,
            march_sampler,
            built: AtomicBool::new(false),
        },
    });
}

/// ★ THE COMPOSITE (takram's `cloudsEffect.frag`): the picture times one less the clouds' alpha plus their premultiplied
/// light — the source's colour added, the destination's scaled by the source's alpha (the march stores one less the clouds'
/// alpha there); the picture's own alpha kept.
impl SpecializedRenderPipeline for CloudsPipeline {
    /// The view's own main-texture format (since Bevy 0.20 an LDR view's format follows its compositing space).
    type Key = TextureFormat;

    fn specialize(&self, format: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some("vd_clouds_composite".into()),
            layout: vec![self.composite_layout.clone()],
            vertex: self.fullscreen.clone(),
            fragment: Some(FragmentState {
                shader: self.composite_shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("composite".into()),
                constants: Default::default(),
                targets: vec![Some(ColorTargetState {
                    format,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::SrcAlpha,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::Zero,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    }),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            ..default()
        }
    }
}

/// ★ THE NEAR RAIN'S PIPELINE (WP4, W4.2; `rain.wesl`) for a view's format: one full-screen triangle over the display picture,
/// premultiplied — the picture times what the drops let through, plus their light; the picture's alpha kept.
fn rain_descriptor(pipeline: &CloudsPipeline, format: TextureFormat) -> RenderPipelineDescriptor {
    RenderPipelineDescriptor {
        label: Some("vd_rain".into()),
        layout: vec![pipeline.rain_layout.clone()],
        vertex: pipeline.fullscreen.clone(),
        fragment: Some(FragmentState {
            shader: pipeline.rain_shader.clone(),
            shader_defs: {
                let mut defs = Vec::new();
                if clouds_debug() == 21 {
                    defs.push("RAIN_DEBUG".into());
                }
                // The particles draw the rain (R1); the sheets keep the snow's flakes until slice R6.
                if *RAIN_PARTICLES {
                    defs.push("NO_RAIN_SHEETS".into());
                }
                defs
            },
            entry_point: Some("rain_fragment".into()),
            constants: Default::default(),
            targets: vec![Some(ColorTargetState {
                format,
                blend: Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::Zero,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                }),
                write_mask: ColorWrites::ALL,
            })],
        }),
        ..default()
    }
}

/// ★ THE RAIN'S DROPS' PIPELINE (ruling B404, slice R1; `rain_particles.wesl`) for a view's format: six vertices a drop, no
/// vertex buffer, premultiplied as the sheets' — the picture times what the drops let through, plus their light.
fn drops_descriptor(
    pipeline: &CloudsPipeline,
    format: TextureFormat,
    kind: usize,
) -> RenderPipelineDescriptor {
    // 0 the drops and flakes, 1 the splashes, 2 the far rain (a full-screen triangle), 3 the lightning's bolts (B407: their
    // alpha nought, so the premultiplied blend adds their light), 4 the sky's flash (a full-screen triangle, its light added).
    let (label, vertex, fragment) = [
        ("vd_rain_drops", "drop_vertex", "drop_fragment"),
        ("vd_rain_splashes", "splash_vertex", "splash_fragment"),
        ("vd_rain_far", "", "far_fragment"),
        ("vd_lightning_bolts", "bolt_vertex", "bolt_fragment"),
        ("vd_lightning_flash", "", "flash_fragment"),
    ][kind];
    RenderPipelineDescriptor {
        label: Some(label.into()),
        layout: vec![pipeline.drops_layout.clone()],
        vertex: if kind == 2 || kind == 4 {
            pipeline.fullscreen.clone()
        } else {
            VertexState {
                shader: pipeline.drops_shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some(vertex.into()),
                buffers: Vec::new(),
                constants: Default::default(),
            }
        },
        fragment: Some(FragmentState {
            shader: pipeline.drops_shader.clone(),
            shader_defs: Vec::new(),
            entry_point: Some(fragment.into()),
            constants: Default::default(),
            targets: vec![Some(ColorTargetState {
                format,
                blend: Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::Zero,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    },
                }),
                write_mask: ColorWrites::ALL,
            })],
        }),
        ..default()
    }
}

/// ★ THE PENUMBRA (ruling B153), metres: a star's disc `disc_rad` across (its angular diameter) blurs a cloud's shadow edge
/// over the light's path from the shadowing layers' bottom to the sea's level under a sun `sin_e` over the horizon (held at
/// least [`SHADOW_LOW_SUN_SIN`]).
fn shadow_penumbra(disc_rad: f64, sin_e: f64) -> f64 {
    disc_rad * f64::from(SHADOW_BOTTOM_HEIGHT) / sin_e.max(SHADOW_LOW_SUN_SIN)
}

/// ★ HOW FAR THE SUN MAY MOVE UNDER A MARCHED MAP, radians: the turn that shifts a shadow by [`SHADOW_SUN_TEXELS`] of the map's
/// nearest texel `texel_m` under a sun `sin_e` over the eye's horizon, and at most the star's disc's radius (`disc_rad` across).
fn shadow_sun_tolerance(texel_m: f64, sin_e: f64, disc_rad: f64) -> f64 {
    let sin_e = sin_e.max(SHADOW_LOW_SUN_SIN);
    (SHADOW_SUN_TEXELS * texel_m * sin_e * sin_e / f64::from(SHADOW_TOP_HEIGHT)).min(0.5 * disc_rad)
}

/// ★ THE SPLITS, metres of ground from the eye's foot (ruling B153): the nearest the reach of a square whose texel is the
/// penumbra `penumbra_m` and at least [`SHADOW_NEAR_HEIGHTS`] of the eye's height `height_m`, the last the horizon over the
/// clouds' tops on a body of radius `radius_m` (and at least [`SHADOW_FAR_M`]), the ones between in one ratio; each rounded
/// up to a quarter octave.
fn shadow_splits(height_m: f64, radius_m: f64, penumbra_m: f64) -> [f64; SHADOW_CASCADES as usize] {
    let h = height_m.max(0.0);
    let horizon = (2.0 * radius_m * h).sqrt() + (2.0 * radius_m * CLOUD_TOP_M).sqrt();
    let near = (0.5 * penumbra_m * f64::from(SHADOW_MAP_SIZE)).max(SHADOW_NEAR_HEIGHTS * h);
    let far = horizon.max(SHADOW_FAR_M).max(near);
    std::array::from_fn(|i| {
        let t = i as f64 / f64::from(SHADOW_CASCADES - 1);
        let split = near * (far / near).powf(t);
        (split.log2() * SHADOW_SPLIT_STEPS_AN_OCTAVE)
            .ceil()
            .exp2()
            .powf(1.0 / SHADOW_SPLIT_STEPS_AN_OCTAVE)
    })
}

/// A cascade's half width: its split (ground from the eye's foot) as the chord it can reach on a body of `radius_m` (the
/// horizontal distance falls short of the chord by `1 + θ²/8`), and the half texel its centre's snap may leave uncovered.
/// No margin for the layers over that ground: the readers take the finest square holding a point's own place across the
/// sun (ruling B153; the margin of the layers' top height made the nearest texel 116 m from the ground).
fn shadow_half_width(split: f64, radius_m: f64) -> f64 {
    let size = f64::from(SHADOW_MAP_SIZE);
    let angle = split / radius_m;
    split * (1.0 + angle * angle / 8.0) * size / (size - 1.0)
}

/// ★ THE MAP'S GEOMETRY, in the PLANET'S frame: the sun it is marched for, the squares' axes across it (the planet's own Z
/// across the sun), each cascade's split, and each cascade's centre in whole texels along those axes. The squares are
/// concentric round the eye's FOOT (takram fits each to a slice of the view's frustum, so every turn of the head moves it;
/// a square round the foot holds every point within its split for any turn, and from any height); the lattice stands on
/// the planet, so a cascade's square moves only when the eye crosses one of its texels or its split changes step.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShadowGeometry {
    sun: DVec3,
    right: DVec3,
    up: DVec3,
    splits: [f64; SHADOW_CASCADES as usize],
    keys: [(i64, i64); SHADOW_CASCADES as usize],
    radius_m: f64,
    /// ★ THE SHADOWING LAYERS' SLAB over the sea's level (ruling B161: the lowest floor's low base and the highest floor's
    /// middle top over the eye's cap; takram's 750–2 200 m by default).
    slab: (f32, f32),
}

impl ShadowGeometry {
    /// The geometry over `eye` (planet-centred) for `sun` (toward the sun), both in the planet's frame, on a body whose
    /// sea's sphere is `radius_m`, under a star whose disc is `disc_rad` across.
    fn new(eye: DVec3, sun: DVec3, radius_m: f64, disc_rad: f64) -> ShadowGeometry {
        let sun = sun.normalize();
        let mut right = DVec3::Z.cross(sun);
        if right.length_squared() < 1.0e-12 {
            right = DVec3::X.cross(sun);
        }
        let right = right.normalize();
        let up = sun.cross(right);
        let r = eye.length();
        let penumbra = shadow_penumbra(disc_rad, sun.dot(eye / r));
        let splits = shadow_splits(r - radius_m, radius_m, penumbra);
        let foot = eye * (radius_m / r);
        let keys = std::array::from_fn(|i| {
            let texel = 2.0 * shadow_half_width(splits[i], radius_m) / f64::from(SHADOW_MAP_SIZE);
            (
                (foot.dot(right) / texel).round() as i64,
                (foot.dot(up) / texel).round() as i64,
            )
        });
        ShadowGeometry {
            sun,
            right,
            up,
            splits,
            keys,
            radius_m,
            slab: (SHADOW_BOTTOM_HEIGHT, SHADOW_TOP_HEIGHT),
        }
    }

    /// The geometry with the shadowing layers' slab `slab` (bottom, top) over the sea's level.
    fn with_slab(self, slab: (f32, f32)) -> ShadowGeometry {
        ShadowGeometry { slab, ..self }
    }

    /// The nearest cascade's texel, metres.
    fn nearest_texel(&self) -> f64 {
        self.texel(0)
    }

    /// Cascade `i`'s texel, metres.
    fn texel(&self, i: usize) -> f64 {
        2.0 * shadow_half_width(self.splits[i], self.radius_m) / f64::from(SHADOW_MAP_SIZE)
    }

    /// The readers' statement: each square's centre (on the plane through the planet's centre across the sun; the line
    /// toward the sun through a point of the square is all a texel needs) and every axis turned into render space by
    /// `facing`. `light` the direction toward the light as it stands this frame, in render axes: the readers know the map's
    /// light by it, while the map may hold an older sun ([`shadow_sun`]).
    fn statement(&self, light: DVec3, facing: DQuat, bottom_radius: f32) -> CloudShadowUniform {
        let mut uniform = CloudShadowUniform {
            right: (facing * self.right).as_vec3().extend(0.0),
            up: (facing * self.up).as_vec3().extend(0.0),
            sun: (facing * self.sun).as_vec3().extend(0.0),
            light: light.normalize().as_vec3().extend(0.0),
            planet_from_render: Mat4::from_quat(facing.inverse().as_quat()),
            bottom_radius,
            top_height: self.slab.1,
            bottom_height: self.slab.0,
            count: SHADOW_CASCADES,
            ..default()
        };
        for (i, split) in self.splits.into_iter().enumerate() {
            let half = shadow_half_width(split, self.radius_m);
            let texel = 2.0 * half / f64::from(SHADOW_MAP_SIZE);
            let (x, y) = self.keys[i];
            let centre = self.right * (x as f64 * texel) + self.up * (y as f64 * texel);
            uniform.cascades[i] = (facing * centre).as_vec3().extend(half as f32);
        }
        uniform
    }

    /// The cascades whose square or split differs from `marched`'s, one bit each; all of them under another sun or with
    /// none marched.
    fn changed_since(&self, marched: Option<&ShadowGeometry>) -> u32 {
        match marched {
            Some(m) if m.sun == self.sun && m.slab == self.slab => (0..SHADOW_CASCADES as usize)
                .filter(|&i| m.keys[i] != self.keys[i] || m.splits[i] != self.splits[i])
                .fold(0, |mask, i| mask | 1 << i),
            _ => (1 << SHADOW_CASCADES) - 1,
        }
    }
}

/// The sun the map is marched for this frame: the one it holds while today's lies within the tolerance
/// ([`shadow_sun_tolerance`]), else today's. `eye` planet-centred, every vector in the planet's frame; `disc_rad` the star's
/// disc across.
fn shadow_sun(marched: Option<&ShadowGeometry>, sun: DVec3, eye: DVec3, disc_rad: f64) -> DVec3 {
    let sun = sun.normalize();
    let Some(marched) = marched else {
        return sun;
    };
    let tolerance =
        shadow_sun_tolerance(marched.nearest_texel(), sun.dot(eye.normalize()), disc_rad);
    if marched.sun.angle_between(sun) <= tolerance {
        marched.sun
    } else {
        sun
    }
}

/// A view's Beer shadow map: its layers (a cascade each), what they were last marched for, the mask of the cascades this
/// frame marches and the statement the readers bind.
struct ShadowMap {
    _texture: Texture,
    view: TextureView,
    marched: Option<ShadowGeometry>,
    /// ★ Each cascade's last march, universe seconds (ruling B153: the drift's tolerance is its own texel's).
    marched_at: [f64; SHADOW_CASCADES as usize],
    mask: UniformBuffer<UVec4>,
    statement: UniformBuffer<CloudShadowUniform>,
    /// ★ THE VIEW'S COVER MAP (ruling B153): its texture, its statement and what it was last baked for — two textures,
    /// the current one `cover_cur` and the one before it while it fades out ([`COVER_FADE`]), with its statement.
    _cover_textures: [Texture; 2],
    cover_views: [TextureView; 2],
    /// ★ The fresh snow's map beside each (ruling B405), baked with it and swapped with it.
    _fresh_textures: [Texture; 2],
    fresh_views: [TextureView; 2],
    cover_cur: usize,
    cover_statement: UniformBuffer<CoverMapUniform>,
    cover_prev_statement: UniformBuffer<CoverMapUniform>,
    cover_baked: Option<CoverBake>,
    cover_fade: Option<CoverFade>,
}

impl ShadowMap {
    fn new(device: &RenderDevice) -> ShadowMap {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("vd_clouds_shadow_map"),
            size: Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: SHADOW_CASCADES,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor {
            label: Some("vd_clouds_shadow_map"),
            dimension: Some(TextureViewDimension::D2Array),
            ..default()
        });
        let cover_texture = || {
            device.create_texture(&TextureDescriptor {
                label: Some("vd_clouds_cover_map"),
                size: Extent3d {
                    width: cover_map_size(),
                    height: cover_map_size(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let cover_textures = [cover_texture(), cover_texture()];
        let cover_views = cover_textures
            .each_ref()
            .map(|t| t.create_view(&TextureViewDescriptor::default()));
        let fresh_textures = [cover_texture(), cover_texture()];
        let fresh_views = fresh_textures
            .each_ref()
            .map(|t| t.create_view(&TextureViewDescriptor::default()));
        ShadowMap {
            _texture: texture,
            view,
            marched: None,
            marched_at: [f64::NEG_INFINITY; SHADOW_CASCADES as usize],
            mask: UniformBuffer::default(),
            statement: UniformBuffer::default(),
            _cover_textures: cover_textures,
            cover_views,
            _fresh_textures: fresh_textures,
            fresh_views,
            cover_cur: 0,
            cover_statement: UniformBuffer::default(),
            cover_prev_statement: UniformBuffer::default(),
            cover_baked: None,
            cover_fade: None,
        }
    }
}

/// Run `f` the first time `flag` is passed (a one-time diagnostic line).
fn once(flag: &AtomicBool, f: impl FnOnce()) {
    if !flag.swap(true, Ordering::Relaxed) {
        f();
    }
}

static PREPARE_SKIPPED: AtomicBool = AtomicBool::new(false);
static PREPARED: AtomicBool = AtomicBool::new(false);
static WAITING: AtomicBool = AtomicBool::new(false);
static MARCHED: AtomicBool = AtomicBool::new(false);

/// ★ THE STORMS ON THE CARD (WP3): this frame's systems, one record at least (an empty record reaches nowhere, so a body
/// with no storm reads none); written again only when the systems changed.
#[derive(Resource)]
struct CloudStorms {
    buffer: Buffer,
    drawn: Vec<GpuStorm>,
}

impl CloudStorms {
    /// The buffer of `storms` (an empty record for none).
    fn of(device: &RenderDevice, storms: &[GpuStorm]) -> CloudStorms {
        let records: Vec<GpuStorm> = if storms.is_empty() {
            vec![GpuStorm::default()]
        } else {
            storms.to_vec()
        };
        let mut bytes = bevy::render::render_resource::encase::StorageBuffer::new(Vec::<u8>::new());
        bytes
            .write(&records)
            .expect("the storms' records write into a growing buffer");
        let buffer = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("vd_clouds_storms"),
            contents: bytes.as_ref(),
            usage: BufferUsages::STORAGE,
        });
        CloudStorms {
            buffer,
            drawn: storms.to_vec(),
        }
    }
}

/// ★ THE SHAPE'S EXPECTED-VALUE TABLE's steps across the weather's density (C5).
const SHAPE_MEAN_STEPS: u32 = 64;
/// ★ THE VISIBLE COVER's coverages, columns and weather levels (`clouds_cover.wesl`'s `VISIBLE_STEPS`, `VISIBLE_COLUMNS`,
/// `VISIBLE_LEVELS`), and the covers across the table of the coverage that draws each.
const VISIBLE_STEPS: u32 = 64;
const VISIBLE_COLUMNS: u32 = 4096;
const VISIBLE_LEVELS: u32 = 6;
const DRAWN_COVERS: u32 = 64;
/// Each coverage's words in the visible counts (`clouds_cover.wesl`'s `VISIBLE_STRIDE`), and all the counts' bytes.
const VISIBLE_STRIDE: u32 = 3;
const VISIBLE_COUNTS_BYTES: u64 =
    4 * SURFACES as u64 * VISIBLE_LEVELS as u64 * VISIBLE_STEPS as u64 * VISIBLE_STRIDE as u64;
/// ★ THE PARENT FIELD's samples and its threshold table's steps across the mean cover (`clouds_cover.wesl`'s
/// `PARENT_SAMPLES`, the table's width).
const PARENT_SAMPLES: u32 = 4096;
const PARENT_TABLE_STEPS: u32 = 64;
/// The far profile's heights (`clouds_cover.wesl`'s `COLUMN_SAMPLES`).
const COLUMN_SAMPLES: u32 = 48;
/// ★ The surfaces each table is measured over (ruling B157): the sea's droplets, then land's (`clouds_cover.wesl`'s
/// `SURFACES`).
const SURFACES: u32 = 2;

/// ★ THE STORMS' TOLERANCE for the shadow map: the map is marched again when a storm's centre or edge has moved by more
/// than this share of the map's nearest texel on the ground, or its depth by more than [`SHADOW_STORM_DEPTH`] of itself, or
/// a storm was born or died — the sun's own rule ([`SHADOW_SUN_TEXELS`]) for the weather's motion.
const SHADOW_STORM_DEPTH: f32 = 1.0 / 64.0;

/// Whether `now`'s storms moved past the shadow map's tolerance since `marched` (radius `radius_m`, nearest texel `texel_m`).
fn storms_moved(marched: &[GpuStorm], now: &[GpuStorm], radius_m: f64, texel_m: f64) -> bool {
    if marched.len() != now.len() {
        return true;
    }
    let shift = (SHADOW_SUN_TEXELS * texel_m / radius_m) as f32;
    marched.iter().zip(now).any(|(a, b)| {
        a.centre.angle_between(b.centre) > shift
            || (a.reach - b.reach).abs() > shift
            || (a.depth - b.depth).abs() > SHADOW_STORM_DEPTH * a.depth.abs().max(b.depth.abs())
    })
}

/// ★ THE CLIMATE'S COVER ON THE CARD (C1): the year's cover of the sky's body's climate cells and (ruling B153) their year-mean
/// lower-branch wind east and north, m/s — an even latitude–longitude texture of half floats, built when the record arrives
/// or changes; one texel of no cover and no wind before it (no record, no cloud: a cover is computed, never assumed). Beside
/// it the wind's mean speed over the sphere (each cell by its area) and its fastest, for the drift's turnover and its
/// tolerances.
#[derive(Resource)]
struct CloudCover {
    view: TextureView,
    _texture: Texture,
    /// The record and the land shares the texture holds (their addresses) and its season's step, `None` for the empty texel.
    from: Option<CoverKey>,
    /// The wind's mean and fastest speed, m/s (nought with no record).
    mean_wind: f64,
    max_wind: f64,
    /// ★ The wind each climate cell carries the clouds with (east, north, m/s; rows south first, twice as many columns), so
    /// the shadows' drift reads the wind over the eye (2026-10-31); empty with no record.
    winds: Vec<[f64; 2]>,
    /// ★ THE PARENT'S BREAK, metres (ruling B159): the record's synoptic scale in Earth's share; nought with none.
    break_m: f64,
    /// ★ THE CLOUDS' FLOOR (ruling B161): its texture (one texel of takram's low base with no record's bases or no ground) and
    /// its texels on the CPU for the shell and the shadow map's slab over the eye's cap (empty with none).
    floor_view: TextureView,
    _floor_texture: Texture,
    floor: Vec<f32>,
    /// ★ THE CLOUDS' COLUMN (ruling B162): its texture on the floor's grid (one texel of takram's column with none) and its
    /// texels on the CPU for the shell's range (empty with none).
    column_view: TextureView,
    _column_texture: Texture,
    column: Vec<[f32; 4]>,
    /// ★ HOW FAST THE CLOUDS' REACH MOVES, a row of the floor's grid ([`reach_slopes`]; empty with no columns: one top and one
    /// base everywhere) — what bounds the shadow march's steps over the clouds and its end under them.
    slopes: Vec<f64>,
    /// ★ THE AIR UNDER THE CLOUDS (WP4, the weather design §18: the rain's phase): its texture on the floor's grid — the
    /// season's surface air at the sea's level (°C), the surface humidity (nought to one) and the ground under the texel (metres
    /// over the sea's level) — one empty texel with no record's air.
    air_view: TextureView,
    _air_texture: Texture,
}

/// An f32 as IEEE half-float bits, rounded to nearest (the climate's values lie well inside a half's range).
fn half_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    if exponent >= 31 {
        return sign | 0x7c00;
    }
    if exponent <= 0 {
        if exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - exponent) as u32;
        return sign | ((full + (1 << (shift - 1))) >> shift) as u16;
    }
    // Rounding may carry into the exponent, which is the right result (the next power of two).
    sign | ((((exponent as u32) << 10) | (mantissa >> 13)) + ((mantissa >> 12) & 1)) as u16
}

/// ★ THE POLES (ruling B157; the weather design's CR8): the climate's cells, row by row south first (`columns` a row: the
/// cover, the wind east and north, the land's share), with a GHOST ROW past each pole such that the texture's own linear
/// read halfway between it and the polar row — at the pole itself — gives the polar row's mean: the cover's and the land's
/// mean, and the wind's mean as one vector of the planet's frame seen in each column's own east and north. Every longitude
/// then meets in one value at the pole (the plain read drew a pinwheel of the polar row's cells there).
fn with_poles(cells: &[[f32; 4]], columns: usize) -> Vec<[f32; 4]> {
    let rows = cells.len() / columns;
    if rows == 0 {
        return cells.to_vec();
    }
    let ghost = |row: &[[f32; 4]], north_pole: bool| -> Vec<[f32; 4]> {
        let n = row.len() as f64;
        let (mut cover, mut land, mut wind) = (0.0, 0.0, DVec3::ZERO);
        // Each column's east and north in the pole's limit (its longitude at the column's centre).
        let axes = |c: usize| {
            let lon = (c as f64 + 0.5) / n * std::f64::consts::TAU;
            let east = DVec3::new(-lon.sin(), lon.cos(), 0.0);
            let toward = DVec3::new(lon.cos(), lon.sin(), 0.0);
            (east, if north_pole { -toward } else { toward })
        };
        for (c, v) in row.iter().enumerate() {
            let (east, north) = axes(c);
            cover += f64::from(v[0]);
            land += f64::from(v[3]);
            wind += east * f64::from(v[1]) + north * f64::from(v[2]);
        }
        let (cover, land, wind) = (cover / n, land / n, wind / n);
        row.iter()
            .enumerate()
            .map(|(c, v)| {
                let (east, north) = axes(c);
                [
                    (2.0 * cover - f64::from(v[0])) as f32,
                    (2.0 * wind.dot(east) - f64::from(v[1])) as f32,
                    (2.0 * wind.dot(north) - f64::from(v[2])) as f32,
                    (2.0 * land - f64::from(v[3])) as f32,
                ]
            })
            .collect()
    };
    let mut out = ghost(&cells[..columns], false);
    out.extend_from_slice(cells);
    out.extend(ghost(&cells[(rows - 1) * columns..], true));
    out
}

impl CloudCover {
    /// ★ THE WIND OVER A PLACE (2026-10-31): the climate cells' under the planet-frame direction `at`, between their centres
    /// as the clouds' own drift reads it (`clouds_media.wesl`'s `climate_wind`; past the outermost rows' centres those rows',
    /// where the card reads the poles' ghost rows), as a vector in the planet's frame — east along the axis's turn, north
    /// across it, as the clouds' own `wind_east_north`; nought with no record or at a pole.
    fn wind_at(&self, at: DVec3) -> DVec3 {
        let rows = ((self.winds.len() / 2) as f64).sqrt().round() as usize;
        if rows == 0 {
            return DVec3::ZERO;
        }
        let columns = 2 * rows;
        let n = at.normalize_or_zero();
        let lat = n.z.clamp(-1.0, 1.0).asin();
        let lon = n.y.atan2(n.x);
        let y =
            ((lat / std::f64::consts::PI + 0.5) * rows as f64 - 0.5).clamp(0.0, (rows - 1) as f64);
        let x = (lon / std::f64::consts::TAU).rem_euclid(1.0) * columns as f64 - 0.5;
        let (y0, fy) = (y.floor() as usize, y.fract());
        let y1 = (y0 + 1).min(rows - 1);
        let fx = x - x.floor();
        let x0 = (x.floor() as i64).rem_euclid(columns as i64) as usize;
        let x1 = (x0 + 1) % columns;
        let cell = |r: usize, c: usize| self.winds[r * columns + c];
        let mix =
            |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let [east, north] = mix(
            mix(cell(y0, x0), cell(y0, x1), fx),
            mix(cell(y1, x0), cell(y1, x1), fx),
            fy,
        );
        let across = DVec3::new(-n.y, n.x, 0.0);
        if across.length_squared() < 1.0e-12 {
            return DVec3::ZERO;
        }
        let east_dir = across.normalize();
        east_dir * east + n.cross(east_dir) * north
    }

    /// The texture of `record`'s cover at the season `season` (the year's mean with none), its wind and (ruling B157) the land's
    /// share of each cell (nought where not yet folded), or the empty texel.
    fn of(
        device: &RenderDevice,
        queue: &RenderQueue,
        record: Option<&Arc<vd_terrain::sea_wind::SeaWind>>,
        season: Option<f64>,
        land: Option<&Arc<Vec<f32>>>,
        ground: Option<&Arc<Vec<f32>>>,
        air_words: Option<[f64; 3]>,
    ) -> CloudCover {
        let step = record.zip(season).map(|(r, l)| season_step(l, r.seasons));
        let year = record.and_then(|r| {
            step.and_then(|k| season_cover(r, k))
                .or_else(|| r.year_cover())
                .map(|c| (r, c))
        });
        let held = year.is_some();
        // ★ B156: the season's wind where the record carries it, the year's otherwise.
        let winds = record.and_then(|r| step.and_then(|k| season_wind(r, k)));
        let (mut mean_wind, mut max_wind) = (0.0, 0.0);
        let mut cell_winds = Vec::new();
        let (width, height, data) = match year.as_ref() {
            Some((r, cover)) => {
                let (rows, columns) = (r.rows as usize, 2 * r.rows as usize);
                let mut cells = Vec::with_capacity(cover.len());
                let (mut sum, mut area) = (0.0, 0.0);
                for (i, c) in cover.iter().enumerate() {
                    let (east, north) = winds.as_ref().map_or(
                        (
                            f64::from(r.east_cms[i]) / 100.0,
                            f64::from(r.north_cms[i]) / 100.0,
                        ),
                        |w| w[i],
                    );
                    let speed = east.hypot(north);
                    let lat = ((i / columns) as f64 + 0.5) / rows as f64 * std::f64::consts::PI
                        - std::f64::consts::FRAC_PI_2;
                    sum += speed * lat.cos();
                    area += lat.cos();
                    max_wind = f64::max(max_wind, speed);
                    let land = land.and_then(|l| l.get(i)).copied().unwrap_or(0.0);
                    cells.push([*c, east as f32, north as f32, land]);
                    cell_winds.push([east, north]);
                }
                mean_wind = sum / area.max(f64::MIN_POSITIVE);
                let texels = with_poles(&cells, columns)
                    .iter()
                    .flatten()
                    .flat_map(|v| half_bits(*v).to_le_bytes())
                    .collect();
                (columns as u32, rows as u32 + 2, texels)
            }
            None => (1, 1, vec![0u8; 8]),
        };
        let texture = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("vd_clouds_cover"),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            &data,
        );
        // ★ THE CLOUDS' FLOOR (ruling B161): the season's condensation levels over the ground, where both are held.
        // (The bench's `VD_CLOUDS_FLOOR=0`: takram's layers over the sea, the floor's control.)
        let floor_on = std::env::var("VD_CLOUDS_FLOOR").map_or(true, |v| v.trim() != "0");
        let floor = match (
            record,
            step.zip(record).and_then(|(k, r)| season_base(r, k)),
            ground,
        ) {
            _ if !floor_on => Vec::new(),
            (Some(r), Some(bases), Some(g))
                if g.len() == CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS =>
            {
                cloud_floor(r.rows, &bases, g)
            }
            _ => Vec::new(),
        };
        if !floor.is_empty() {
            let mut sorted = floor.clone();
            sorted.sort_by(f32::total_cmp);
            tracing::info!(
                lowest_m = sorted[0],
                median_m = sorted[sorted.len() / 2],
                highest_m = sorted[sorted.len() - 1],
                "THE CLOUDS: the clouds' floor built (ruling B161): the low layer's base over the sea's level"
            );
        }
        // ★ THE CLOUDS' ADIABATIC FRACTION (ruling B420) beside the floor, over its texels: the record's cells between their
        // centres; one (the adiabatic water whole) with no record's fractions.
        let adiabatic: Vec<f32> = match (record, step.zip(record).and_then(|(k, r)| season_adiabatic(r, k))) {
            (Some(r), Some(cells)) if !floor.is_empty() => (0..CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS)
                .map(|i| {
                    let (lat, lon) = floor_texel_place(i);
                    cell_bilinear(r.rows, &|c| cells[c], lat, lon) as f32
                })
                .collect(),
            _ => Vec::new(),
        };
        if !adiabatic.is_empty() {
            let mut sorted = adiabatic.clone();
            sorted.sort_by(f32::total_cmp);
            let thin = sorted.iter().filter(|f| **f < 0.01).count() as f64 / sorted.len() as f64;
            tracing::info!(
                lowest = sorted[0],
                median = sorted[sorted.len() / 2],
                highest = sorted[sorted.len() - 1],
                texels_under_a_hundredth = thin,
                "THE CLOUDS: the clouds' adiabatic fraction built (ruling B420): the water their entraining parcels keep"
            );
        }
        // ★ THE CLOUDS' CAPPED SHARE (the thickness law's bench, ruling B418) beside them: one under a capped layer's inversion
        // (the deck hangs from its flat top), nought where the parcels lift (the cumulus stand on their bases), the record's
        // cells between their centres; nought with no record's columns.
        let capped: Vec<f32> = match (record, step.zip(record).and_then(|(k, r)| season_capped(r, k))) {
            (Some(r), Some(cells)) if !floor.is_empty() => (0..CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS)
                .map(|i| {
                    let (lat, lon) = floor_texel_place(i);
                    cell_bilinear(r.rows, &|c| cells[c], lat, lon) as f32
                })
                .collect(),
            _ => Vec::new(),
        };
        if !capped.is_empty() {
            let whole = capped.iter().filter(|k| **k >= 0.999).count() as f64 / capped.len() as f64;
            let none = capped.iter().filter(|k| **k <= 0.001).count() as f64 / capped.len() as f64;
            tracing::info!(
                capped_texels = whole,
                lifted_texels = none,
                "THE CLOUDS: the clouds' regimes built (ruling B418): the floor's texels under a capped layer and under lifted parcels"
            );
        }
        let (floor_width, floor_height, floor_data) = if floor.is_empty() {
            (
                1,
                1,
                [half_bits(SHADOW_BOTTOM_HEIGHT), half_bits(1.0), half_bits(0.0), half_bits(0.0)]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        } else {
            (
                CLOUD_FLOOR_COLUMNS as u32,
                CLOUD_FLOOR_ROWS as u32,
                floor
                    .iter()
                    .enumerate()
                    .flat_map(|(i, v)| {
                        let a = adiabatic.get(i).copied().unwrap_or(1.0);
                        let k = capped.get(i).copied().unwrap_or(0.0);
                        [half_bits(*v), half_bits(a), half_bits(k), half_bits(0.0)]
                    })
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
        };
        // ★ THE CLOUDS' COLUMN (ruling B162): the season's bases' spread, depth and tops' spread and the condensation level over
        // the ground, over the floor's texels, where the floor and the record's columns are held.
        let column = match (
            record,
            step.zip(record).and_then(|(k, r)| season_column(r, k)),
            step.zip(record).and_then(|(k, r)| season_base(r, k)),
        ) {
            (Some(r), Some(columns), Some(bases)) if !floor.is_empty() => {
                cloud_column(r.rows, &columns, &bases)
            }
            _ => Vec::new(),
        };
        if !column.is_empty() {
            let median = |k: usize| {
                let mut v: Vec<f32> = column.iter().map(|c| c[k]).collect();
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            tracing::info!(
                spread_median_m = median(0),
                depth_median_m = median(1),
                top_spread_median_m = median(2),
                "THE CLOUDS: the clouds' column built (ruling B162): each parcel on its own base and top"
            );
        }
        let (column_width, column_height, column_data) = if column.is_empty() {
            (
                1,
                1,
                TAKRAM_COLUMN
                    .iter()
                    .flat_map(|v| half_bits(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        } else {
            (
                CLOUD_FLOOR_COLUMNS as u32,
                CLOUD_FLOOR_ROWS as u32,
                column
                    .iter()
                    .flat_map(|c| c.iter().flat_map(|v| half_bits(*v).to_le_bytes()))
                    .collect(),
            )
        };
        let column_texture = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("vd_clouds_column"),
                size: Extent3d {
                    width: column_width,
                    height: column_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            &column_data,
        );
        // ★ THE AIR UNDER THE CLOUDS (WP4, the weather design §18): the season's surface air at the sea's level and the
        // surface humidity of the climate cells round each floor texel, between their centres, and the texel's ground.
        // ★ (WP5 W5.2) and the drying of wet ground there: Penman's open-water evaporation of the season (its fourth channel).
        let drying = match (
            step.zip(record).and_then(|(k, r)| season_sun(r, k)),
            winds.as_ref(),
            year.as_ref(),
            air_words,
        ) {
            (Some(sun), Some(w), Some((_, cover)), Some(words)) => Some(Drying {
                sun,
                wind: w.iter().map(|(e, n)| e.hypot(*n)).collect(),
                cover: cover.iter().map(|c| f64::from(*c)).collect(),
                words,
            }),
            _ => None,
        };
        let air = match (record, step.zip(record).and_then(|(k, r)| season_air(r, k))) {
            (Some(r), Some(t_k)) if r.rh.len() == t_k.len() => {
                cloud_air(r.rows, &t_k, &r.rh, ground, drying.as_ref())
            }
            _ => Vec::new(),
        };
        if let (false, Some((r, cover))) = (air.is_empty(), year.as_ref()) {
            rain_census(r.rows, cover, &air, *FREEZING_LAPSE);
        }
        let (air_width, air_height, air_data) = if air.is_empty() {
            (1, 1, vec![0u8; 8])
        } else {
            (
                CLOUD_FLOOR_COLUMNS as u32,
                CLOUD_FLOOR_ROWS as u32,
                air.iter()
                    .flat_map(|c| c.iter().flat_map(|v| half_bits(*v).to_le_bytes()))
                    .collect(),
            )
        };
        let air_texture = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("vd_clouds_air"),
                size: Extent3d {
                    width: air_width,
                    height: air_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            &air_data,
        );
        let floor_texture = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("vd_clouds_floor"),
                size: Extent3d {
                    width: floor_width,
                    height: floor_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                // (The floor, and beside it the clouds' adiabatic fraction, ruling B420, and their capped share, B418.)
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            &floor_data,
        );
        let form = std::env::var("VD_CLOUDS_FORM").is_ok_and(|v| v.trim() == "1");
        let slopes = reach_slopes(&floor, &column, &capped, form);
        CloudCover {
            view: texture.create_view(&TextureViewDescriptor::default()),
            _texture: texture,
            from: held.then(|| {
                (
                    record.map_or(0, |r| Arc::as_ptr(r) as usize),
                    land.map_or(0, |l| Arc::as_ptr(l) as usize),
                    ground.map_or(0, |g| Arc::as_ptr(g) as usize),
                    step,
                )
            }),
            mean_wind,
            max_wind,
            winds: cell_winds,
            break_m: record.and_then(|r| parent_break_m(r)).unwrap_or(0.0),
            floor_view: floor_texture.create_view(&TextureViewDescriptor::default()),
            _floor_texture: floor_texture,
            floor,
            column_view: column_texture.create_view(&TextureViewDescriptor::default()),
            _column_texture: column_texture,
            slopes,
            column,
            air_view: air_texture.create_view(&TextureViewDescriptor::default()),
            _air_texture: air_texture,
        }
    }
}

/// Each view's march and resolve uniforms and how many frames its history holds (by its render-world entity), and the
/// frame's count.
#[derive(Resource, Default)]
struct CloudsViews {
    uniforms: std::collections::BTreeMap<Entity, UniformBuffer<CloudsUniform>>,
    resolves: std::collections::BTreeMap<Entity, (UniformBuffer<ResolveUniform>, UVec2, u32, f32)>,
    shadow_maps: std::collections::BTreeMap<Entity, ShadowMap>,
    /// ★ THE DRIFT'S STATEMENT this frame (ruling B153), one for every view.
    drift: UniformBuffer<CloudsDrift>,
    frame: u32,
    /// ★ THE RAIN (WP4, W4.2), each view's: what the client states to it, the rain here (written by the card, read by the near
    /// pass), the near pass's view, and the eye's last place on the planet with its wall instant (the eye's own motion).
    rains: std::collections::BTreeMap<Entity, ViewRain>,
    /// The near rain's pipeline for each view format met.
    rain_pipelines: Vec<(TextureFormat, CachedRenderPipelineId)>,
    /// The rain's drops', splashes' and far rain's pipelines for each view format met (ruling B405).
    drop_pipelines: Vec<(TextureFormat, [CachedRenderPipelineId; 5])>,
}

/// ★ A VIEW'S RAIN (WP4, W4.2).
struct ViewRain {
    input: UniformBuffer<RainInput>,
    here: Buffer,
    /// ★ THE RAIN HERE READ BACK (ruling B407): its copy and the reading's state (0 idle, 1 copied, 2 mapping, 3 mapped), the
    /// fresh snow at the eye for the drifts round it (`snow_floor`).
    here_read: Buffer,
    reading: Arc<std::sync::atomic::AtomicU8>,
    view: UniformBuffer<RainView>,
    last_eye: Option<(DVec3, std::time::Instant)>,
    /// ★ THE DROPS AND FLAKES (ruling B405): what has fallen (the card's, kept between frames), the draw's indirect words (the
    /// step's), the client's words this frame, and the wall clock's start.
    falling: Buffer,
    draw_args: Buffer,
    rain_box: UniformBuffer<RainBox>,
    started: std::time::Instant,
    /// The lightning's lines drawn this frame (ruling B407), and whether a flash lights the sky.
    bolt_lines: u32,
    flash_on: bool,
}

/// A view's textures and composite pipeline this frame: the march, the motion, the resolve this frame writes and the one it
/// reads as its history (the two alternate by the frame's parity).
#[derive(Component)]
struct CloudsView {
    march: CachedTexture,
    motion: CachedTexture,
    /// ★ The clouds' factor for the flash's light (the night's whiteout cure): per unit of the flash's light, the light the
    /// marched cloud scatters toward the eye, times the exposure and [`FLASH_FACTOR_SCALE`].
    flash: CachedTexture,
    resolved: CachedTexture,
    history: CachedTexture,
    shadow_map: TextureView,
    /// The cascades the shadow's pass marches this frame (nought: none).
    shadow_mask: u32,
    /// ★ The view's cover map (ruling B153), and whether the shadow's pass bakes it this frame.
    cover_map: TextureView,
    /// ★ The fresh snow's map baked beside it (ruling B405).
    fresh_map: TextureView,
    /// The map before the last bake ([`COVER_FADE`]; read only while it fades out).
    cover_prev: TextureView,
    bake_cover: bool,
    size: UVec2,
    composite: CachedRenderPipelineId,
    /// ★ THE RAIN (WP4, W4.2): the rain here (the card's), what the client states to it, the near pass's view and pipeline.
    rain_here: Buffer,
    /// Its copy for the client's reading and the reading's state (ruling B407).
    rain_read: (Buffer, Arc<std::sync::atomic::AtomicU8>),
    rain_input: Buffer,
    rain_view: Buffer,
    rain_pipeline: Option<CachedRenderPipelineId>,
    /// ★ THE DROPS AND FLAKES (ruling B405): what has fallen, the draw's words, the client's words and the draw's pipeline.
    falling: Buffer,
    draw_args: Buffer,
    rain_box: Buffer,
    /// The drops' and flakes' pipeline, the splashes', the far rain's, the bolts', the sky's flash.
    drop_pipeline: Option<[CachedRenderPipelineId; 5]>,
    /// The lightning's lines drawn this frame (ruling B407), and whether a flash lights the sky.
    bolt_lines: u32,
    flash_on: bool,
}

/// A march-sized texture of this pass from the cache, by its label (a distinct label keeps its texture frame to frame).
fn march_texture(
    textures: &mut TextureCache,
    device: &RenderDevice,
    label: &'static str,
    size: UVec2,
) -> CachedTexture {
    textures.get(
        device,
        TextureDescriptor {
            label: Some(label),
            size: Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
    )
}

/// A view the clouds prepare: its camera, its target, last frame's camera and its air.
type CloudViewItems = (
    Entity,
    &'static ExtractedView,
    &'static ExtractedCamera,
    Option<&'static bevy::core_pipeline::prepass::PreviousViewData>,
    &'static GpuAtmosphere,
);

/// ★ THE PREPARE: each view with air gets its textures (half its display), its march uniform (the UNJITTERED rays, the
/// planet's turn and step, last frame's camera), its resolve uniform (a history only where the last frame resolved at this
/// size under the same planet's placement) and its composite pipeline.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources and queries
fn prepare_clouds(
    mut commands: Commands,
    views: Query<CloudViewItems, With<GpuAtmosphereSettings>>,
    lights: Query<&ExtractedDirectionalLight>,
    frame: Option<Res<CloudFrame>>,
    pipeline: Option<Res<CloudsPipeline>>,
    cache: Res<PipelineCache>,
    mut composites: ResMut<SpecializedRenderPipelines<CloudsPipeline>>,
    mut state: ResMut<CloudsViews>,
    mut textures: ResMut<TextureCache>,
    mut cover: ResMut<CloudCover>,
    mut storms: ResMut<CloudStorms>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let has_frame = frame.as_ref().map(|f| f.planet_from_render.is_some());
    let (Some(pipeline), Some(frame)) = (pipeline, frame) else {
        state.uniforms.clear();
        state.resolves.clear();
        state.shadow_maps.clear();
        return;
    };
    let (Some(turn), Some((_, facing))) = (frame.planet_from_render, frame.placement) else {
        once(&PREPARE_SKIPPED, || {
            tracing::info!(?has_frame, "THE CLOUDS: no planet's turn yet");
        });
        state.uniforms.clear();
        state.resolves.clear();
        state.shadow_maps.clear();
        return;
    };
    // ★ THE MAP'S SUN: the brightest directional light (the vendored reader shadows only the light it was marched for).
    let sun = lights
        .iter()
        .max_by(|a, b| a.illuminance.total_cmp(&b.illuminance))
        .map(|light| light.transform.back().as_dvec3());
    // ★ THE CLIMATE'S COVER: built again when the record changes or (ruling B155) its season steps on, and every shadow map
    // marched again on it.
    // (The bench's live words, [`BenchWords`].)
    let bench = bench_words();
    let season = frame.season.filter(|_| !bench.no_season);
    let (rebake, remarch) = {
        static LAST: std::sync::Mutex<BenchWords> = std::sync::Mutex::new(BenchWords {
            debug: None,
            no_season: false,
            no_map: false,
            rebake: 0,
            retable: 0,
            remarch: 0,
        });
        let mut last = LAST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let before = std::mem::replace(&mut *last, bench);
        if bench.retable != before.retable {
            pipeline.textures.parent_built.store(0, Ordering::Relaxed);
            pipeline.textures.water_built.store(0, Ordering::Relaxed);
        }
        (
            bench.rebake != before.rebake,
            bench.remarch != before.remarch,
        )
    };
    let record = frame.climate.as_ref();
    let land = frame.land.as_ref().map(|(_, l)| l);
    let ground = frame.ground.as_ref().map(|(_, g)| g);
    let address = record.filter(|r| r.year_cover().is_some()).map(|r| {
        (
            Arc::as_ptr(r) as usize,
            land.map_or(0, |l| Arc::as_ptr(l) as usize),
            ground.map_or(0, |g| Arc::as_ptr(g) as usize),
            season.map(|l| season_step(l, r.seasons)),
        )
    });
    if address != cover.from {
        *cover = CloudCover::of(
            &device,
            &queue,
            record,
            season,
            land,
            ground,
            frame.air_words,
        );
        for map in state.shadow_maps.values_mut() {
            map.marched = None;
        }
        tracing::info!(
            cover = address.is_some(),
            season_deg = season.map(f64::to_degrees),
            mean_wind_ms = cover.mean_wind,
            max_wind_ms = cover.max_wind,
            parent_break_km = cover.break_m / 1_000.0,
            "THE CLOUDS: the climate's cover changed (its record or its season's step)"
        );
    }
    // ★ THE CLOUDS' WATER (ruling B157): its statement written once a change; the tables built again on it.
    let water = frame.water;
    let water_key = water.map_or(0, |w| w.key());
    if pipeline
        .textures
        .water_want
        .swap(water_key, Ordering::Relaxed)
        != water_key
        && let Some(w) = water
    {
        let mut bytes = bevy::render::render_resource::encase::UniformBuffer::new(Vec::<u8>::new());
        if bytes.write(&w).is_ok() {
            queue.write_buffer(&pipeline.textures.water, 0, bytes.as_ref());
        }
        tracing::info!(
            condensation_low = w.condensation.x,
            condensation_middle = w.condensation.y,
            droplet_g = w.light.x,
            "THE CLOUDS: the clouds' water stated for the body's air"
        );
    }
    // ★ THE STORMS (WP3): their buffer written again when they changed.
    if frame.storms != storms.drawn {
        *storms = CloudStorms::of(&device, &frame.storms);
    }
    // The shadow's pass can march this frame: its pipeline and the clouds' textures are ready, and so are the tables it builds
    // first ([`build_parent`], [`build_visible`]: their pipelines, and a body with water stated) — else it returns early, and a
    // bake or a march would stand as done that no pass ran.
    let shadow_ready = pipeline.textures.built.load(Ordering::Relaxed)
        && water_key != 0
        && [
            pipeline.shadow,
            pipeline.parent_sample,
            pipeline.parent_table,
            pipeline.cover_visible,
            pipeline.drawn_coverage,
        ]
        .into_iter()
        .all(|id| cache.get_compute_pipeline(id).is_some());
    state.frame = state.frame.wrapping_add(1);
    let count = state.frame;
    let write_a = count.is_multiple_of(2);
    let mut seen = std::collections::BTreeSet::new();
    for (entity, view, camera, previous, air) in &views {
        let Some(target_size) = camera.physical_target_size else {
            continue;
        };
        // ★ THE PARENT'S TABLE wanted for this body's radius (C5) and its break (ruling B159): both written once a change.
        let break_m = cover.break_m as f32;
        let parent_key =
            (u64::from(air.inner_radius.to_bits()) << 32) | u64::from(break_m.to_bits());
        if pipeline
            .textures
            .parent_want
            .swap(parent_key, Ordering::Relaxed)
            != parent_key
        {
            queue.write_buffer(
                &pipeline.textures.parent_body,
                0,
                &[
                    air.inner_radius.to_le_bytes(),
                    break_m.to_le_bytes(),
                    [0; 4],
                    [0; 4],
                ]
                .concat(),
            );
        }
        let size = UVec2::new(
            target_size.x.div_ceil(MARCH_DIVISOR).max(1),
            target_size.y.div_ceil(MARCH_DIVISOR).max(1),
        );
        let march = march_texture(&mut textures, &device, "vd_clouds_march", size);
        let motion = march_texture(&mut textures, &device, "vd_clouds_motion", size);
        let flash = march_texture(&mut textures, &device, "vd_clouds_flash", size);
        let a = march_texture(&mut textures, &device, "vd_clouds_resolve_a", size);
        let b = march_texture(&mut textures, &device, "vd_clouds_resolve_b", size);
        let (resolved, history) = if write_a { (a, b) } else { (b, a) };
        let projection = view.clip_from_view;
        // ★ THE DRIFT this frame (ruling B153): every view's.
        let radius = f64::from(air.inner_radius);
        let now_s = frame.seconds.unwrap_or(0.0);
        // (The bench's view 12 holds the field still: the cover map against the field it bakes.)
        let clock = frame.seconds.filter(|_| clouds_debug() != 12);
        state
            .drift
            .set(drift_now(clock, cover.mean_wind, radius, cover.break_m));
        state.drift.write_buffer(&device, &queue);
        let shadow_map = state
            .shadow_maps
            .entry(entity)
            .or_insert_with(|| ShadowMap::new(&device));
        if rebake {
            shadow_map.cover_baked = None;
            shadow_map.cover_fade = None;
        }
        if remarch {
            shadow_map.marched = None;
        }
        let to_planet = facing.inverse();
        let eye = to_planet
            * (view.world_from_view.translation().as_dvec3() - air_centre(air).as_dvec3());
        // ★ THE COVER MAP (ruling B153): baked again over the eye's cap when the eye, the drift, a storm or the climate has
        // moved it on, once its pass can run; between bakes its readers follow the wind.
        let foot = eye.normalize();
        let reach = cover_map_reach(eye.length() - radius, radius);
        // ★ THE CLOUDS' SHELL AND THE SHADOW MAP'S SLAB over the eye's cap (ruling B161): from the lowest floor's low base to the
        // highest floor's middle top, in steps (takram's 750–2 200 m with no floor).
        let slab = {
            let (lo, top) = floor_range(&cover.floor, &cover.column, foot, reach);
            (
                (lo / SHELL_STEP_M).floor() * SHELL_STEP_M,
                (top / SHELL_STEP_M).ceil() * SHELL_STEP_M,
            )
        };
        if shadow_map
            .marched
            .as_ref()
            .is_none_or(|m| m.slab != (slab.0 as f32, slab.1 as f32))
        {
            tracing::info!(
                bottom_m = slab.0,
                top_m = slab.1,
                reach_slope_m_a_m = slope_within(&cover.slopes, foot.z, reach) / radius,
                eye_over_sea_m = eye.length() - radius,
                "THE CLOUDS: the shell over the eye's cap (ruling B161)"
            );
        }
        // (Under the anchor the map's own reach is the cap's and the share the foot may wander: `COVER_MAP_ANCHOR_SHARE`.)
        let cap_reach = reach;
        let reach = if *COVER_ANCHOR {
            reach * (1.0 + COVER_MAP_ANCHOR_SHARE)
        } else {
            reach
        };
        let texel_rad = 2.0 * reach / f64::from(cover_map_size());
        let recentre = if *COVER_ANCHOR {
            COVER_MAP_ANCHOR_SHARE * cap_reach
        } else {
            COVER_MAP_EYE_TEXELS * texel_rad
        };
        let cover_ready = shadow_ready && cache.get_compute_pipeline(pipeline.cover_map).is_some();
        // The fastest wind's carry since a second `since`, radians (the epoch's share of the anchor's margin).
        let epoch_on = *COVER_ANCHOR && *COVER_EPOCH;
        let drift_rad = |since: f64| {
            if epoch_on {
                cover.max_wind * (now_s - since).max(0.0) / radius
            } else {
                0.0
            }
        };
        let stale = shadow_map.cover_baked.as_ref().is_none_or(|b| {
            b.reach != reach
                || b.record != cover.from
                || b.centre.angle_between(foot) + drift_rad(b.epoch) > recentre
                || now_s < b.seconds
                || cover.max_wind * (now_s - b.seconds)
                    > COVER_MAP_DRIFT_TEXELS * texel_rad * radius
                || storms_moved(&b.storms, &frame.storms, radius, texel_rad * radius)
        });
        // (The bench's views 14 and 15 bake the map every frame under a still eye — 14 with its centre moved by up to half a
        // texel, 15 with its reach a quarter octave out every other frame: the cover map's own share of a moving eye's change.)
        let (bake_cover, centre, reach) = match clouds_debug() {
            14 => {
                let k = f64::from(count);
                let mut east = DVec3::Z.cross(foot);
                if east.length_squared() < 1.0e-12 {
                    east = DVec3::X.cross(foot);
                }
                let east = east.normalize();
                let shift = texel_rad
                    * DVec2::new((k * 0.754_877).fract() - 0.5, (k * 0.569_840).fract() - 0.5);
                let moved = (foot + east * shift.x + foot.cross(east) * shift.y).normalize();
                (cover_ready, moved, reach)
            }
            15 => {
                let out = reach
                    * if count.is_multiple_of(2) {
                        1.0
                    } else {
                        2f64.powf(0.25)
                    };
                (cover_ready, foot, out)
            }
            // (16: baked every frame where it stands — the bake's own repeatability.)
            16 => (cover_ready, foot, reach),
            // ([`COVER_FADE`]: no bake while the last one fades in.)
            _ => (
                stale && cover_ready && shadow_map.cover_fade.is_none(),
                foot,
                reach,
            ),
        };
        // Under the anchor a bake of the same reach keeps the map's centre and axes, or moves them by whole texels
        // ([`anchored_frame`]); a new reach, the bench's views and the before stand the map on the foot.
        // ([`COVER_EPOCH`]: the epoch kept while its drift is within half the margin, the re-centre then taking the rest.)
        let (centre, east, epoch) = match &shadow_map.cover_baked {
            Some(b) if *COVER_ANCHOR && b.reach == reach && centre == foot => {
                let epoch = if epoch_on && now_s >= b.epoch && drift_rad(b.epoch) <= 0.5 * recentre
                {
                    b.epoch
                } else {
                    now_s
                };
                let (centre, east) =
                    anchored_frame(b, foot, recentre - drift_rad(epoch), texel_rad);
                (centre, east, epoch)
            }
            _ => (centre, cover_east(centre), now_s),
        };
        // ([`COVER_FADE`]: a bake over a map writes the other texture and keeps the old map fading out; the bench's every-frame
        // views and the before bake in place.)
        let fade_on = *COVER_FADE && *COVER_ANCHOR && !matches!(clouds_debug(), 14..=16);
        let mut fade_began = false;
        if bake_cover && fade_on {
            if let Some(old) = shadow_map.cover_baked.take() {
                shadow_map.cover_fade = Some(CoverFade {
                    bake: old,
                    since: std::time::Instant::now(),
                    halfway_marched: false,
                });
                fade_began = true;
            }
            shadow_map.cover_cur ^= 1;
        }
        if bake_cover {
            shadow_map.cover_baked = Some(CoverBake {
                centre,
                east,
                reach,
                seconds: now_s,
                epoch,
                storms: frame.storms.clone(),
                record: cover.from,
            });
        }
        let cover_statement = match &shadow_map.cover_baked {
            Some(b) => cover_uniform(b, now_s, 1.0, radius),
            None => CoverMapUniform {
                reach: Vec4::new(reach as f32, 0.0, 0.0, radius as f32),
                ..default()
            },
        };
        // (The bench's `nomap`: no map stated, so every reader takes the place's own cover.)
        let cover_statement = if bench.no_map {
            CoverMapUniform {
                reach: cover_statement.reach.with_z(0.0),
                ..cover_statement
            }
        } else {
            cover_statement
        };
        shadow_map.cover_statement.set(cover_statement);
        shadow_map.cover_statement.write_buffer(&device, &queue);
        // ★ THE OLD MAP'S FADE ([`COVER_FADE`]): its weight by the display's time since the bake; the cascades marched again
        // halfway and as it ends (the shadows of the mixed cover), the fade then dropped.
        let mut fade_remarch = false;
        let old_weight = match &mut shadow_map.cover_fade {
            Some(f) => {
                let w = 1.0 - (f.since.elapsed().as_secs_f64() / COVER_MAP_FADE_S).clamp(0.0, 1.0);
                if w <= 0.5 && !f.halfway_marched {
                    f.halfway_marched = true;
                    fade_remarch = true;
                }
                w
            }
            None => 0.0,
        };
        if shadow_map.cover_fade.is_some() && old_weight <= 0.0 {
            shadow_map.cover_fade = None;
            fade_remarch = true;
        }
        let prev_statement = match &shadow_map.cover_fade {
            Some(f) => cover_uniform(&f.bake, now_s, old_weight as f32, radius),
            None => CoverMapUniform {
                reach: cover_statement.reach.with_z(0.0),
                ..cover_statement
            },
        };
        shadow_map.cover_prev_statement.set(prev_statement);
        shadow_map
            .cover_prev_statement
            .write_buffer(&device, &queue);
        // ★ THE MAP: its geometry over this eye in the planet's frame, the cascades that moved since their last march (all
        // of them under a new sun or a new cover map; ruling B153: each by its own texel's drift since its own march), and
        // the readers' statement — no cascades without a sun.
        let (statement, shadow_mask) = match sun.zip(frame.sun_disk) {
            Some((light, disc)) => {
                let sun = shadow_sun(
                    shadow_map.marched.as_ref(),
                    to_planet * light,
                    eye,
                    f64::from(disc),
                );
                let geometry = ShadowGeometry::new(eye, sun, radius, f64::from(disc))
                    .with_slab((slab.0 as f32, slab.1 as f32));
                // Each cascade's shadows against their drawing: the wind at its square's four edges against the eye's.
                let eye_wind = cover.wind_at(eye);
                let foot = eye.normalize();
                let east = DVec3::Z.cross(foot).try_normalize().unwrap_or(DVec3::X);
                let north = foot.cross(east);
                let drifted = (0..SHADOW_CASCADES as usize)
                    .filter(|&i| {
                        let angle = geometry.splits[i] / radius;
                        let edges = [east, -east, north, -north]
                            .map(|d| cover.wind_at(foot * angle.cos() + d * angle.sin()));
                        let speed =
                            shadow_residual_speed(eye_wind, &edges, cover.mean_wind, cover.break_m);
                        now_s < shadow_map.marched_at[i]
                            || speed * (now_s - shadow_map.marched_at[i])
                                > SHADOW_DRIFT_TEXELS * geometry.texel(i)
                    })
                    .fold(0, |mask, i| mask | 1 << i);
                // (The bench's view 11 marches every cascade every frame: the map's whole cost. Under [`COVER_FADE`] a bake
                // that begins a fade waits for its middle and its end.)
                let mask = if (bake_cover && !fade_began) || fade_remarch || clouds_debug() == 11 {
                    (1 << SHADOW_CASCADES) - 1
                } else {
                    geometry.changed_since(shadow_map.marched.as_ref()) | drifted
                };
                // Held as marched only once the pass can march it (else every cascade again next frame).
                if shadow_ready {
                    shadow_map.marched = Some(geometry);
                    for (i, at) in shadow_map.marched_at.iter_mut().enumerate() {
                        if mask & 1 << i != 0 {
                            *at = now_s;
                        }
                    }
                }
                let mut statement = geometry.statement(light, facing, air.inner_radius);
                statement.droplet_g = water.map_or(0.0, |w| w.light.x);
                // The reach's slopes over the cap and the slab's length under the lowest sun beyond it (2026-12-22).
                let beyond = (slab.1 - slab.0) / SHADOW_LOW_SUN_SIN / radius;
                statement.reach_slope =
                    (slope_within(&cover.slopes, foot.z, cap_reach + beyond) / radius) as f32;
                // ★ THE SHADOWS GLIDE WITH THE CLOUDS (2026-10-31, the owner: the shadows "moving not by moving, but by
                // switching off squared part of the shadow"): between two marches a cascade stood still while its clouds
                // drifted, then jumped, each cascade at its own moment. Each now states its drift since its march — the wind
                // over the eye times that time — and the ground reads it where the cloud now over a point then stood; a
                // march restates nought, so only the clouds' own change of shape over the interval remains.
                let wind = eye_wind;
                for (i, at) in shadow_map.marched_at.iter().enumerate() {
                    let age = if at.is_finite() {
                        (now_s - at).max(0.0)
                    } else {
                        0.0
                    };
                    statement.shift[i] = (facing * (wind * age)).as_vec3().extend(0.0);
                }
                (statement, mask)
            }
            None => (CloudShadowUniform::default(), 0),
        };
        // ★ THE WET GROUND'S MAP (WP5 W5.2): the cover map's frame this frame (its third channel the wetness the ground reads).
        let mut statement = statement;
        statement.wet_centre = cover_statement.centre;
        statement.wet_east = cover_statement.east;
        statement.wet_north = cover_statement.north;
        statement.wet_reach = cover_statement.reach;
        // ★ THE WEATHER'S LATTICE AT THE EYE (ruling B405, Overcast's puddles and ripples): the eye's place split in f64 on each
        // body plane, so the lighting adds each pixel's small offset from the eye and every cell is the world's own.
        let [wx, wy, wz] = vd_client::ground_lattice::split(eye.to_array(), WEATHER_PERIOD_M).map(|p| UVec4::from_array(p.words()));
        statement.weather_x = wx;
        statement.weather_y = wy;
        statement.weather_z = wz;
        // ★ THE SNOW LYING (ruling B405, Overcast's `snow.gdshaderinc`): the season's line at the eye's latitude as a radius
        // from the body's centre, m, and the depth a metre over it — the ground's own rows (`ladder_fade.wesl`'s
        // `season_snow_at`); each lit surface reads its own height against them.
        statement.snow_line = frame
            .season_snow
            .as_ref()
            .and_then(|(rows, ladder)| season_line_at(rows, eye.z / eye.length()).map(|(line, gain)| (line, gain, *ladder)))
            .map_or(Vec4::ZERO, |(line, gain, ladder)| Vec4::new((ladder + line) as f32, gain as f32, 1.0, 0.0));
        // (The bench's `VD_FRESH_DEBUG=1`: the fresh snow's share painted red, ten times, over every lit surface.)
        statement.snow_line.w = f32::from(*FRESH_DEBUG);
        // ★ The season's line for the snow's floor round the eye (ruling B407, `snow_floor`).
        crate::snow_floor::HERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).snow_line =
            (statement.snow_line.z > 0.5).then(|| (f64::from(statement.snow_line.x), f64::from(statement.snow_line.y)));
        shadow_map.statement.set(statement);
        shadow_map.statement.write_buffer(&device, &queue);
        shadow_map.mask.set(UVec4::new(shadow_mask, 0, 0, 0));
        shadow_map.mask.write_buffer(&device, &queue);
        if let Some(buffer) = shadow_map.statement.buffer() {
            commands.entity(entity).insert(ViewCloudShadow {
                texture: shadow_map.view.clone(),
                uniform: buffer.clone(),
                wet: shadow_map.cover_views[shadow_map.cover_cur].clone(),
                fresh: shadow_map.fresh_views[shadow_map.cover_cur].clone(),
                drift: crate::snow_floor::drift_buffer(&device),
            });
        }
        let shadow_view = shadow_map.view.clone();
        let cover_map = shadow_map.cover_views[shadow_map.cover_cur].clone();
        let fresh_map = shadow_map.fresh_views[shadow_map.cover_cur].clone();
        let cover_prev = shadow_map.cover_views[shadow_map.cover_cur ^ 1].clone();
        let uniform = state.uniforms.entry(entity).or_default();
        uniform.set(CloudsUniform {
            view_from_clip: projection.inverse(),
            world_from_view: view.world_from_view.to_matrix(),
            planet_from_render: Mat4::from_quat(turn),
            last_from_now: frame.last_from_now.unwrap_or(Mat4::IDENTITY),
            last_clip_from_world: previous.map_or(Mat4::IDENTITY, |p| p.unjittered_clip_from_world),
            pixel_rad: 2.0 / (projection.y_axis.y * size.y as f32),
            frame: count,
            debug: clouds_debug(),
            shell: Vec2::new(slab.0 as f32, slab.1.max(CLOUD_TOP_M) as f32),
            flash: {
                let held = crate::lightning::BOLTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                Vec4::new(held.flash[0], held.flash[1], held.flash[2], f32::from(u8::from(held.flash[3] > 0.0)))
            },
        });
        uniform.write_buffer(&device, &queue);
        // ★ A HISTORY only after a resolve at this size, with last frame's camera and the planet's step both known.
        let (resolve, last_size, resolved_frames, last_exposure) = state
            .resolves
            .entry(entity)
            .or_insert_with(|| (UniformBuffer::default(), UVec2::ZERO, 0, 0.0));
        let continues = *last_size == size
            && *resolved_frames > 0
            && previous.is_some()
            && frame.last_from_now.is_some();
        resolve.set(ResolveUniform {
            has_history: u32::from(continues),
            // ★ Under the checkerboard a texel takes a fresh march every fourth frame, blended by the share four frames of
            // the plain resolve would have given it (`1 − (1 − α)⁴`, 0.34): the same time a texel's history takes to follow.
            temporal_alpha: if *CLOUDS_NO_HISTORY {
                1.0
            } else if *CLOUDS_CHECKER {
                1.0 - (1.0 - TEMPORAL_ALPHA).powi(4)
            } else {
                TEMPORAL_ALPHA
            },
            phase: if *CLOUDS_CHECKER { count % 4 } else { 4 },
            exposure_step: if continues && *last_exposure > 0.0 {
                camera.exposure / *last_exposure
            } else {
                1.0
            },
        });
        resolve.write_buffer(&device, &queue);
        *last_size = size;
        *last_exposure = camera.exposure;
        *resolved_frames = if continues { *resolved_frames + 1 } else { 1 };
        let composite = composites.specialize(&cache, &pipeline, view.target_format);
        // ★ THE RAIN (WP4, W4.2): the air's velocity relative to the eye (the climate's wind there less the eye's own motion on
        // the planet, by the wall clock), the planet's north and the eye's integration time for the card's rain here; the near
        // pass's unjittered rays at the display's pixel.
        let wall = std::time::Instant::now();
        let rain = state.rains.entry(entity).or_insert_with(|| ViewRain {
            input: UniformBuffer::default(),
            here: device.create_buffer(&BufferDescriptor {
                label: Some("vd_rain_here"),
                size: RAIN_HERE_BYTES,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            here_read: device.create_buffer(&BufferDescriptor {
                label: Some("vd_rain_here_read"),
                size: RAIN_HERE_BYTES,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            reading: Arc::new(std::sync::atomic::AtomicU8::new(0)),
            view: UniformBuffer::default(),
            last_eye: None,
            falling: device.create_buffer(&BufferDescriptor {
                label: Some("vd_rain_falling"),
                size: RAIN_FALLING_BYTES,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            started: wall,
            bolt_lines: 0,
            flash_on: false,
            draw_args: device.create_buffer(&BufferDescriptor {
                label: Some("vd_rain_draw_args"),
                size: RAIN_DRAW_ARGS_BYTES,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
            rain_box: UniformBuffer::default(),
        });
        let (eye_velocity, dt) = match rain.last_eye {
            Some((last, at)) => {
                let dt = wall.duration_since(at).as_secs_f64();
                if dt > 0.0 && dt < 1.0 {
                    ((eye - last) / dt, dt)
                } else {
                    (DVec3::ZERO, 0.0)
                }
            }
            None => (DVec3::ZERO, 0.0),
        };
        rain.last_eye = Some((eye, wall));
        // ★ THE RAIN HERE READ BACK (ruling B407): the copy the node made mapped, then read — the fresh snow at the eye and the
        // eye's height over the sea's level — and with the climate's wind at the eye handed to the snow's floor.
        {
            use std::sync::atomic::Ordering as O;
            if rain.reading.load(O::Acquire) == 2
                && let Err(e) = device.poll(bevy::render::render_resource::PollType::Poll)
            {
                tracing::warn!(?e, "B407: the rain here's poll failed");
            }
            match rain.reading.load(O::Acquire) {
                1 => {
                    rain.reading.store(2, O::Release);
                    let flag = Arc::clone(&rain.reading);
                    rain.here_read.slice(..).map_async(bevy::render::render_resource::MapMode::Read, move |r| {
                        flag.store(if r.is_ok() { 3 } else { 0 }, O::Release);
                    });
                }
                3 => {
                    let words: Option<Vec<f32>> = rain.here_read.slice(..).get_mapped_range().ok().map(|view| {
                        view.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
                    });
                    rain.here_read.unmap();
                    rain.reading.store(0, O::Release);
                    if let Some(w) = words
                        && w.len() >= 14 * 4
                    {
                        let mut here = crate::snow_floor::HERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        here.fresh = Some(crate::snow_floor::FreshHere {
                            share: [w[48], w[49], w[50], w[51]],
                            eye_height_m: f64::from(w[15]),
                            eye_radius_m: eye.length(),
                        });
                        here.storm = Some(crate::snow_floor::StormHere {
                            rain_mm_h: f64::from(w[0]),
                            land: f64::from(w[52]),
                            floor_m: f64::from(w[53]),
                            top_m: f64::from(w[54]),
                            eye_height_m: f64::from(w[15]),
                        });
                    }
                }
                _ => {}
            }
            crate::snow_floor::HERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).wind = cover.wind_at(eye);
        }
        if *WEATHER_LOG {
            static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
            let mut last = LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if last.is_none_or(|t| t.elapsed().as_secs_f64() > 5.0) {
                if last.is_none() {
                    let mut speeds: Vec<f64> = cover.winds.iter().map(|w| w[0].hypot(w[1])).collect();
                    speeds.sort_by(f64::total_cmp);
                    let q = |p: f64| speeds.get(((speeds.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
                    eprintln!(
                        "WEATHER_CELLS n {} wind m/s p10 {:.2} p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}",
                        speeds.len(), q(0.1), q(0.5), q(0.9), q(0.99), q(1.0)
                    );
                }
                *last = Some(std::time::Instant::now());
                let w = cover.wind_at(eye);
                let n = eye.normalize_or_zero();
                eprintln!(
                    "WEATHER_EYE lat {:.3} lon {:.3} wind {:.2} m/s ({:.2}, {:.2}, {:.2})",
                    n.z.asin().to_degrees(), n.y.atan2(n.x).to_degrees(), w.length(), w.x, w.y, w.z
                );
            }
        }
        let air_render = facing * (cover.wind_at(eye) - eye_velocity);
        let north_render = facing * DVec3::Z;
        rain.input.set(RainInput {
            air: air_render.as_vec3().extend(dt as f32),
            north: north_render.as_vec3().extend(EYE_INTEGRATION_S),
            flags: Vec4::new(
                f32::from(u8::from(frame.rain_allowed)),
                if !*RAIN_ON {
                    0.0
                } else if *RAIN_PARTICLES {
                    // Overcast's drops and flakes are the near rain's elements; the law's medium runs from the eye.
                    1.0
                } else {
                    rain_hand_over_m(2.0 / (projection.y_axis.y * target_size.y as f32))
                },
                *RAIN_HOLD_MM_H,
                f32::from(u8::from(*RAIN_ON)),
            ),
        });
        rain.input.write_buffer(&device, &queue);
        rain.view.set(RainView {
            view_from_clip: projection.inverse(),
            world_from_view: view.world_from_view.to_matrix(),
            pixel: Vec4::new(
                2.0 / (projection.y_axis.y * target_size.y as f32),
                0.0,
                target_size.x as f32,
                target_size.y as f32,
            ),
            clip_from_world: projection * view.world_from_view.to_matrix().inverse(),
        });
        rain.view.write_buffer(&device, &queue);
        // ★ THE LIGHTNING'S BOLTS this frame (ruling B407).
        let bolt_words = {
            let held = crate::lightning::BOLTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut points = [Vec4::ZERO; crate::lightning::LINES * crate::lightning::POINTS];
            for (k, p) in held.points.iter().take(points.len()).enumerate() {
                points[k] = Vec4::from_array(*p);
            }
            let lines = (held.points.len() / crate::lightning::POINTS).min(crate::lightning::LINES);
            let i = held.intensity;
            (
                points,
                Vec4::new(i[0], i[1], i[2], lines as f32),
                Vec4::from_array(held.flash),
                Vec4::new(held.flash_radius_m, held.flash_lux_eye, 0.0, 0.0),
            )
        };
        rain.bolt_lines = bolt_words.1.w as u32;
        rain.flash_on = bolt_words.2.w > 0.0;
        // ★ THE DROPS' AND FLAKES' BOXES (ruling B405): the eye's place modulo each box in the planet's frame (f64 before the
        // cast, so a drop keeps its place in the world at any distance from the planet's centre), the wind, the eye's down, the
        // clock for the flakes' sway (wrapped at an hour: a flake's sway jumps once an hour, registered).
        let modulo = |side: f64| DVec3::new(eye.x.rem_euclid(side), eye.y.rem_euclid(side), eye.z.rem_euclid(side));
        let clock = wall.duration_since(rain.started).as_secs_f64() % 3_600.0;
        rain.rain_box.set(RainBox {
            eye_mod: modulo(RAIN_DROP_BOX_M)
                .as_vec3()
                .extend(f32::from(u8::from(*RAIN_ON && *RAIN_PARTICLES))),
            wind: cover.wind_at(eye).as_vec3().extend(dt as f32),
            down: (-eye.normalize()).as_vec3().extend(clock as f32),
            eye_mod_flakes: modulo(RAIN_FLAKE_BOX_M)
                .as_vec3()
                .extend(RAIN_DROPS_MOST as f32),
            render_from_planet: Mat4::from_quat(facing.as_quat()),
            eye_velocity: eye_velocity.as_vec3().extend(0.0),
            bolts: bolt_words.0,
            bolt_lines: bolt_words.1,
            flash: bolt_words.2,
            flash_more: bolt_words.3,
        });
        rain.rain_box.write_buffer(&device, &queue);
        // (Overcast's drops and flakes, ruling B405, draw both kinds; the sheets only as the control.)
        let rain_pipeline = if *RAIN_ON && !*RAIN_PARTICLES {
            let format = view.target_format;
            Some(
                match state.rain_pipelines.iter().find(|(f, _)| *f == format) {
                    Some((_, id)) => *id,
                    None => {
                        let id = cache.queue_render_pipeline(rain_descriptor(&pipeline, format));
                        state.rain_pipelines.push((format, id));
                        id
                    }
                },
            )
        } else {
            None
        };
        let drop_pipeline = if *RAIN_ON && *RAIN_PARTICLES {
            let format = view.target_format;
            Some(
                match state.drop_pipelines.iter().find(|(f, _)| *f == format) {
                    Some((_, ids)) => *ids,
                    None => {
                        let ids = [0, 1, 2, 3, 4]
                            .map(|k| cache.queue_render_pipeline(drops_descriptor(&pipeline, format, k)));
                        state.drop_pipelines.push((format, ids));
                        ids
                    }
                },
            )
        } else {
            None
        };
        let (rain_here, rain_input, rain_view, falling, draw_args, rain_box, rain_read) = {
            let rain = &state.rains[&entity];
            (
                rain.here.clone(),
                rain.input.buffer().cloned(),
                rain.view.buffer().cloned(),
                rain.falling.clone(),
                rain.draw_args.clone(),
                rain.rain_box.buffer().cloned(),
                (rain.here_read.clone(), Arc::clone(&rain.reading)),
            )
        };
        let (Some(rain_input), Some(rain_view), Some(rain_box)) = (rain_input, rain_view, rain_box) else {
            continue;
        };
        once(&PREPARED, || {
            tracing::info!(
                ?size,
                ?target_size,
                format = ?view.target_format,
                "THE CLOUDS: a view's march prepared"
            );
        });
        commands.entity(entity).insert(CloudsView {
            march,
            motion,
            flash,
            resolved,
            history,
            shadow_map: shadow_view,
            shadow_mask,
            cover_map,
            fresh_map,
            cover_prev,
            bake_cover,
            size,
            composite,
            rain_here,
            rain_read,
            rain_input,
            rain_view,
            rain_pipeline,
            falling,
            draw_args,
            rain_box,
            drop_pipeline,
            bolt_lines: state.rains.get(&entity).map_or(0, |r| r.bolt_lines),
            flash_on: state.rains.get(&entity).is_some_and(|r| r.flash_on),
        });
        seen.insert(entity);
    }
    state.uniforms.retain(|entity, _| seen.contains(entity));
    state.rains.retain(|entity, _| seen.contains(entity));
    state.resolves.retain(|entity, _| seen.contains(entity));
    state.shadow_maps.retain(|entity, _| seen.contains(entity));
}

/// ★ THE PARENT FIELD'S THRESHOLD TABLE (C5), for the body's radius whenever it changes (whichever node runs first): its
/// samples on the sphere, then each mean cover's threshold. False while its pipelines are not ready or no radius is known.
fn build_parent(
    render_context: &mut RenderContext,
    pipeline: &CloudsPipeline,
    cache: &PipelineCache,
) -> bool {
    let textures = &pipeline.textures;
    let want = textures.parent_want.load(Ordering::Relaxed);
    if want == 0 {
        return false;
    }
    if textures.parent_built.load(Ordering::Relaxed) == want {
        return true;
    }
    let (Some(sample), Some(table)) = (
        cache.get_compute_pipeline(pipeline.parent_sample),
        cache.get_compute_pipeline(pipeline.parent_table),
    ) else {
        return false;
    };
    let group = render_context.render_device().create_bind_group(
        "vd_clouds_parent_group",
        &cache.get_bind_group_layout(&pipeline.parent_layout),
        &BindGroupEntries::with_indices((
            (48, textures.parent_samples.as_entire_binding()),
            (49, &textures.parent_table),
            (51, textures.parent_body.as_entire_binding()),
        )),
    );
    let mut pass = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("vd_clouds_parent"),
            timestamp_writes: None,
        });
    pass.set_bind_group(0, &group, &[]);
    pass.set_pipeline(sample);
    pass.dispatch_workgroups(PARENT_SAMPLES.div_ceil(64), 1, 1);
    pass.set_pipeline(table);
    pass.dispatch_workgroups(PARENT_TABLE_STEPS.div_ceil(64), 1, 1);
    textures.parent_built.store(want, Ordering::Relaxed);
    tracing::info!(
        radius_m = f32::from_bits((want >> 32) as u32),
        break_km = f32::from_bits(want as u32) / 1_000.0,
        "THE CLOUDS: the parent field's table built for the body"
    );
    true
}

/// ★ THE TEXTURES, ONCE (whichever node runs first): each generated, then each 2D texture's levels each the mean of the
/// one under it. False while a generator's pipeline is not ready.
fn build_textures(
    render_context: &mut RenderContext,
    pipeline: &CloudsPipeline,
    cache: &PipelineCache,
) -> bool {
    let textures = &pipeline.textures;
    if textures.built.load(Ordering::Relaxed) {
        return true;
    }
    let (
        Some(local_weather),
        Some(turbulence),
        Some(shape),
        Some(shape_detail),
        Some(downsample),
        Some(downsample3d),
        Some(histogram),
        Some(lut),
        Some(shape_mean),
        Some(shape_histogram),
        Some(deviates),
    ) = (
        cache.get_compute_pipeline(pipeline.local_weather),
        cache.get_compute_pipeline(pipeline.turbulence),
        cache.get_compute_pipeline(pipeline.shape),
        cache.get_compute_pipeline(pipeline.shape_detail),
        cache.get_compute_pipeline(pipeline.downsample),
        cache.get_compute_pipeline(pipeline.downsample3d),
        cache.get_compute_pipeline(pipeline.cover_histogram),
        cache.get_compute_pipeline(pipeline.cover_lut),
        cache.get_compute_pipeline(pipeline.shape_mean),
        cache.get_compute_pipeline(pipeline.shape_histogram),
        cache.get_compute_pipeline(pipeline.cover_deviates),
    )
    else {
        return false;
    };
    let device = render_context.render_device().clone();
    textures.built.store(true, Ordering::Relaxed);
    {
        let mut pass =
            render_context
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("vd_clouds_textures"),
                    timestamp_writes: None,
                });
        for (texture, entry) in [
            (&textures.local_weather, local_weather),
            (&textures.turbulence, turbulence),
        ] {
            let group = device.create_bind_group(
                "vd_clouds_out2d_group",
                &cache.get_bind_group_layout(&pipeline.out2d_layout),
                &BindGroupEntries::with_indices(((1, &texture.levels[0]),)),
            );
            pass.set_pipeline(entry);
            pass.set_bind_group(0, &group, &[]);
            let groups = texture.size.div_ceil(GROUP_2D);
            pass.dispatch_workgroups(groups, groups, 1);
            for level in 1..texture.levels.len() {
                let group = device.create_bind_group(
                    "vd_clouds_downsample_group",
                    &cache.get_bind_group_layout(&pipeline.downsample_layout),
                    &BindGroupEntries::with_indices((
                        (1, &texture.levels[level]),
                        (2, &texture.levels[level - 1]),
                    )),
                );
                pass.set_pipeline(downsample);
                pass.set_bind_group(0, &group, &[]);
                let groups = (texture.size >> level).div_ceil(GROUP_2D).max(1);
                pass.dispatch_workgroups(groups, groups, 1);
            }
        }
        for (texture, entry) in [
            (&textures.shape, shape),
            (&textures.shape_detail, shape_detail),
        ] {
            let group = device.create_bind_group(
                "vd_clouds_out3d_group",
                &cache.get_bind_group_layout(&pipeline.out3d_layout),
                &BindGroupEntries::with_indices(((0, &texture.levels[0]),)),
            );
            pass.set_pipeline(entry);
            pass.set_bind_group(0, &group, &[]);
            let groups = texture.size.div_ceil(GROUP_3D);
            pass.dispatch_workgroups(groups, groups, groups);
            for level in 1..texture.levels.len() {
                let group = device.create_bind_group(
                    "vd_clouds_downsample3d_group",
                    &cache.get_bind_group_layout(&pipeline.downsample3d_layout),
                    &BindGroupEntries::with_indices((
                        (0, &texture.levels[level]),
                        (3, &texture.levels[level - 1]),
                    )),
                );
                pass.set_pipeline(downsample3d);
                pass.set_bind_group(0, &group, &[]);
                let groups = (texture.size >> level).div_ceil(GROUP_3D).max(1);
                pass.dispatch_workgroups(groups, groups, groups);
            }
        }
    }
    // ★ THE COVERAGE TABLE, once (C1): the weather's values counted at every level, then each cover's coverage.
    let group = device.create_bind_group(
        "vd_clouds_cover_group",
        &cache.get_bind_group_layout(&pipeline.cover_layout),
        &BindGroupEntries::with_indices((
            (26, &textures.local_weather.sampled),
            (40, textures.cover_histogram.as_entire_binding()),
            (41, &textures.coverage_lut),
            (21, &textures.shape.sampled),
            (42, &textures.shape_mean),
            (25, &textures.shape_detail.sampled),
            (67, &textures.deviate_table),
        )),
    );
    let mut pass = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("vd_clouds_cover_table"),
            timestamp_writes: None,
        });
    pass.set_bind_group(0, &group, &[]);
    pass.set_pipeline(histogram);
    let groups = textures.local_weather.size.div_ceil(GROUP_2D);
    pass.dispatch_workgroups(groups, groups, 1);
    pass.set_pipeline(lut);
    pass.dispatch_workgroups(
        COVER_STEPS.div_ceil(64),
        textures.local_weather.levels.len() as u32,
        1,
    );
    // ★ THE SHAPE'S EXPECTED VALUE (C5), once.
    pass.set_pipeline(shape_mean);
    pass.dispatch_workgroups(SHAPE_MEAN_STEPS.div_ceil(64), 1, 1);
    // ★ THE DEVIATES' TABLE (ruling B418), once: the shape noise's filtered reads counted at every level after the weather's
    // texels, then each level's distribution function.
    pass.set_pipeline(shape_histogram);
    let groups = SHAPE_SIZE.div_ceil(4);
    pass.dispatch_workgroups(groups, groups, groups);
    pass.set_pipeline(deviates);
    pass.dispatch_workgroups((COVER_BINS + 1).div_ceil(64), textures.shape.levels.len() as u32, 1);
    drop(pass);
    true
}

/// ★ THE VISIBLE COVER AND THE COVERAGE THAT DRAWS IT (C5), and THE FAR PROFILE, in their own pass (they read the shape's mean),
/// for the body's water (ruling B157: measured again whenever the clouds' water changes, over the sea's droplets and over
/// land's). False while the textures, the water or the pipelines are not ready.
fn build_visible(
    render_context: &mut RenderContext,
    pipeline: &CloudsPipeline,
    cache: &PipelineCache,
) -> bool {
    let textures = &pipeline.textures;
    let want = textures.water_want.load(Ordering::Relaxed);
    if want == 0 || !textures.built.load(Ordering::Relaxed) {
        return false;
    }
    if textures.water_built.load(Ordering::Relaxed) == want {
        if *VISIBLE_LOG {
            read_visible(render_context, textures);
        }
        return true;
    }
    let (Some(cover_visible), Some(drawn_coverage)) = (
        cache.get_compute_pipeline(pipeline.cover_visible),
        cache.get_compute_pipeline(pipeline.drawn_coverage),
    ) else {
        return false;
    };
    let device = render_context.render_device().clone();
    let group = device.create_bind_group(
        "vd_clouds_visible_group",
        &cache.get_bind_group_layout(&pipeline.visible_layout),
        &BindGroupEntries::with_indices((
            (21, &textures.shape.sampled),
            (22, &textures.linear_repeat),
            (25, &textures.shape_detail.sampled),
            (26, &textures.local_weather.sampled),
            (27, &textures.turbulence.sampled),
            (38, &textures.shape_mean),
            (66, &textures.deviate_table),
            (43, textures.visible_counts.as_entire_binding()),
            (44, &textures.drawn_coverage),
            (45, textures.profile_sums.as_entire_binding()),
            (46, &textures.far_profile),
            (56, textures.water.as_entire_binding()),
        )),
    );
    let encoder = render_context.command_encoder();
    encoder.clear_buffer(&textures.visible_counts, 0, None);
    encoder.clear_buffer(&textures.profile_sums, 0, None);
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("vd_clouds_visible_cover"),
        timestamp_writes: None,
    });
    pass.set_bind_group(0, &group, &[]);
    pass.set_pipeline(cover_visible);
    pass.dispatch_workgroups(
        VISIBLE_COLUMNS.div_ceil(64),
        VISIBLE_STEPS,
        SURFACES * VISIBLE_LEVELS,
    );
    pass.set_pipeline(drawn_coverage);
    pass.dispatch_workgroups(DRAWN_COVERS.div_ceil(64), SURFACES * VISIBLE_LEVELS, 1);
    drop(pass);
    if *VISIBLE_LOG && textures.visible_reading.load(Ordering::Acquire) == 0 {
        encoder.copy_buffer_to_buffer(
            &textures.visible_counts,
            0,
            &textures.visible_read,
            0,
            VISIBLE_COUNTS_BYTES,
        );
        textures.visible_reading.store(1, Ordering::Release);
        *textures.visible_copied.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::time::Instant::now());
    }
    textures.water_built.store(want, Ordering::Relaxed);
    tracing::info!(
        "THE CLOUDS: the visible cover's and the far profile's tables measured for the body's water"
    );
    true
}

/// ★ THE BENCH'S VISIBLE COVER LOG (`VD_CLOUDS_VISIBLE_LOG=1`, 2026-12-19): the near field's visible share (columns whose
/// optical depth from above reaches one) at each coverage and weather level, sea and land, logged once a table is built.
static VISIBLE_LOG: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_CLOUDS_VISIBLE_LOG").is_ok_and(|v| v == "1"));

/// The visible cover's copy mapped (a frame after it was made), then read and logged once.
fn read_visible(render_context: &mut RenderContext, textures: &CloudTextures) {
    use std::sync::atomic::Ordering as O;
    let device = render_context.render_device().clone();
    match textures.visible_reading.load(O::Acquire) {
        1 => {
            let copied = *textures.visible_copied.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if copied.is_none_or(|t| t.elapsed() < std::time::Duration::from_secs(1)) {
                return;
            }
            textures.visible_reading.store(2, O::Release);
            let flag = Arc::clone(&textures.visible_reading);
            textures
                .visible_read
                .slice(..)
                .map_async(bevy::render::render_resource::MapMode::Read, move |r| {
                    flag.store(if r.is_ok() { 3 } else { 0 }, O::Release);
                });
        }
        2 => {
            let _ = device.poll(bevy::render::render_resource::PollType::Poll);
        }
        3 => {
            let counts: Option<Vec<u32>> = textures.visible_read.slice(..).get_mapped_range().ok().map(|view| {
                view.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
            });
            textures.visible_read.unmap();
            textures.visible_reading.store(4, O::Release);
            if let Some(c) = counts {
                for table in 0..(SURFACES * VISIBLE_LEVELS) as usize {
                    let rows: Vec<String> = (0..VISIBLE_STEPS as usize)
                        .step_by(4)
                        .chain(std::iter::once(VISIBLE_STEPS as usize - 1))
                        .map(|step| {
                            let row = (table * VISIBLE_STEPS as usize + step) * VISIBLE_STRIDE as usize;
                            let n = f64::from(c[row].max(1));
                            let (tau, ln_tau) = (f64::from(c[row + 1]) / 100.0 / n, f64::from(c[row + 2]) / 1000.0 / n);
                            format!(
                                "{:.2}:{:.3} tau {:.1} chi {:.2}",
                                step as f64 / f64::from(VISIBLE_STEPS - 1),
                                f64::from(c[row]) / f64::from(VISIBLE_COLUMNS),
                                tau,
                                if tau > 0.0 { ln_tau.exp() / tau } else { 0.0 }
                            )
                        })
                        .collect();
                    tracing::info!(
                        surface = if table < VISIBLE_LEVELS as usize { "sea" } else { "land" },
                        level = table % VISIBLE_LEVELS as usize,
                        "THE CLOUDS' VISIBLE COVER (coverage:visible) {}",
                        rows.join(" ")
                    );
                }
            }
        }
        _ => {}
    }
}

/// The air's centre in the render world (since Bevy 0.20 the air states its frame, not its centre: the atmosphere entity
/// stands at the planet's centre at scale one, `crate::sky`, so its frame's origin is the centre).
fn air_centre(air: &GpuAtmosphere) -> Vec3 {
    air.world_to_atmosphere.inverse().w_axis.truncate()
}

/// A view's own inputs to the march's bind group: its clouds' textures, its depth, its air's tables and its medium.
struct MarchViewInputs<'a> {
    clouds_view: &'a CloudsView,
    depth: &'a TextureView,
    air: &'a AtmosphereTextures,
    medium: bevy::asset::AssetId<bevy::light::atmosphere::ScatteringMedium>,
}

/// The march's bind group and the air's bindings the sky table's pass reads too.
struct MarchGroup<'w> {
    group: bevy::render::render_resource::BindGroup,
    atmosphere: bevy::render::render_resource::BindingResource<'w>,
    settings: bevy::render::render_resource::BindingResource<'w>,
    lights: bevy::render::render_resource::BindingResource<'w>,
    medium: &'w GpuScatteringMedium,
    air_sampler: &'w AtmosphereSampler,
    medium_sampler: &'w ScatteringMediumSampler,
}

/// ★ THE MARCH'S BIND GROUP for a view (one source for the view's march and, ruling B157, the sky-light pass): the air's
/// bindings, the clouds' textures, tables and statements, and (`cube`) the air's sky-light cube at 57 on the sky-light
/// pass's layout. `None` while any input is not ready.
fn march_group<'w>(
    world: &'w World,
    device: &RenderDevice,
    pipeline: &CloudsPipeline,
    cache: &PipelineCache,
    view_entity: Entity,
    inputs: &MarchViewInputs,
    cube: Option<&TextureView>,
) -> Option<MarchGroup<'w>> {
    let textures = &pipeline.textures;
    let state = world.get_resource::<CloudsViews>()?;
    let atmospheres = world.get_resource::<ComponentUniforms<GpuAtmosphere>>()?;
    let settings = world.get_resource::<ComponentUniforms<GpuAtmosphereSettings>>()?;
    let view_uniforms = world.get_resource::<ViewUniforms>()?;
    let lights = world.get_resource::<LightMeta>()?;
    let air_sampler = world.get_resource::<AtmosphereSampler>()?;
    let medium_sampler = world.get_resource::<ScatteringMediumSampler>()?;
    let medium = world
        .get_resource::<bevy::render::render_asset::RenderAssets<GpuScatteringMedium>>()?
        .get(inputs.medium)?;
    let cover = world.get_resource::<CloudCover>()?;
    let storms = world.get_resource::<CloudStorms>()?;
    let atmosphere = atmospheres.binding()?;
    let settings = settings.binding()?;
    let view = view_uniforms.uniforms.binding()?;
    let lights = lights.view_gpu_lights.binding()?;
    let clouds = state
        .uniforms
        .get(&view_entity)
        .and_then(UniformBuffer::binding)?;
    let map = state.shadow_maps.get(&view_entity)?;
    let shadow = map.statement.binding()?;
    let cover_map = map.cover_statement.binding()?;
    let cover_prev = map.cover_prev_statement.binding()?;
    let drift = state.drift.binding()?;
    let clouds_view = inputs.clouds_view;
    let air = inputs.air;
    let mut entries = BindGroupEntries::with_indices((
        (0, atmosphere.clone()),
        (1, settings.clone()),
        (3, view),
        (4, lights.clone()),
        (5, &medium.density_lut_view),
        (6, &medium.scattering_lut_view),
        (7, medium_sampler.sampler()),
        (8, &air.transmittance_lut.default_view),
        (9, &air.multiscattering_lut.default_view),
        (12, &**air_sampler),
        (20, clouds),
        (21, &textures.shape.sampled),
        (22, &textures.linear_repeat),
        (23, inputs.depth),
        (24, &clouds_view.march.default_view),
        (28, &clouds_view.motion.default_view),
        (25, &textures.shape_detail.sampled),
        (26, &textures.local_weather.sampled),
        (27, &textures.turbulence.sampled),
        (29, &clouds_view.shadow_map),
        (30, shadow),
        (31, &textures.sky_table),
        (33, &cover.view),
        (34, &textures.cover_sampler),
        (35, &textures.coverage_lut),
        (66, &textures.deviate_table),
        (36, storms.buffer.as_entire_binding()),
        (37, &textures.storm_table),
        (38, &textures.shape_mean),
        (39, &textures.drawn_coverage),
        (50, &textures.parent_table),
        (47, &textures.far_profile),
    ))
    .to_vec();
    entries.extend_from_slice(&BindGroupEntries::with_indices((
        (52, &clouds_view.cover_map),
        (53, cover_map),
        (60, &clouds_view.cover_prev),
        (61, cover_prev),
        (54, drift),
        (56, textures.water.as_entire_binding()),
        (58, &cover.floor_view),
        (59, &cover.column_view),
        (62, &cover.air_view),
        (63, clouds_view.rain_here.as_entire_binding()),
        (64, clouds_view.rain_input.as_entire_binding()),
        (65, &clouds_view.flash.default_view),
    )));
    let layout = match cube {
        Some(cube) => {
            let frame = world
                .get_resource::<AtmosphereTransforms>()?
                .uniforms()
                .binding()?;
            entries.extend_from_slice(&BindGroupEntries::with_indices((
                (2, frame),
                (10, &air.sky_view_lut.default_view),
                (57, cube),
            )));
            &pipeline.sky_light_layout
        }
        None => &pipeline.march_layout,
    };
    Some(MarchGroup {
        group: device.create_bind_group(
            "vd_clouds_march_group",
            &cache.get_bind_group_layout(layout),
            &entries,
        ),
        atmosphere,
        settings,
        lights,
        medium,
        air_sampler,
        medium_sampler,
    })
}

/// ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): on a frame the engine draws and filters the view's sky-light cube, the
/// clouds are marched into it over the air (`clouds_march.wesl`'s `sky_light_clouds`), between the air's drawing and the
/// filtering — so the ground's and the water's sky light hold the clouds.
#[allow(clippy::type_complexity)]
fn clouds_sky_light(
    world: &World,
    view: ViewQuery<(
        &CloudsView,
        &ViewPrepassTextures,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
        &AtmosphereTextures,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ExtractedAtmosphere,
        Option<&bevy::pbr::AtmosphereProbeTextures>,
        Option<&bevy::pbr::AtmosphereEnvironmentMap>,
    )>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (
        clouds_view,
        prepass,
        view_offset,
        lights_offset,
        air,
        air_index,
        settings_index,
        frame_offset,
        extracted_air,
        probe,
        map,
    ) = view.into_inner();
    let (Some(probe), Some(map), true) = (probe, map, sky_light_on()) else {
        return;
    };
    if !bevy::pbr::generate::generator_runs(
        world.get_resource::<bevy::pbr::generate::EnvironmentMapRefresh>(),
    ) {
        return;
    }
    let (Some(pipeline), Some(cache)) = (
        world.get_resource::<CloudsPipeline>(),
        world.get_resource::<PipelineCache>(),
    ) else {
        return;
    };
    let Some(pass_pipeline) = cache.get_compute_pipeline(pipeline.sky_light) else {
        return;
    };
    let Some(depth) = prepass.depth_only_view() else {
        return;
    };
    if !build_textures(&mut ctx, pipeline, cache)
        || !build_parent(&mut ctx, pipeline, cache)
        || !build_visible(&mut ctx, pipeline, cache)
    {
        return;
    }
    let device = ctx.render_device().clone();
    let Some(group) = march_group(
        world,
        &device,
        pipeline,
        cache,
        view_entity,
        &MarchViewInputs {
            clouds_view,
            depth,
            air,
            medium: extracted_air.medium,
        },
        Some(&probe.environment),
    ) else {
        return;
    };
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("vd_clouds_sky_light"),
            timestamp_writes: None,
        });
    let span = diagnostics.pass_span(&mut pass, "vd_clouds_sky_light");
    pass.set_pipeline(pass_pipeline);
    pass.set_bind_group(
        0,
        &group.group,
        // In the layout's own order: the air's frame (binding 2) is the sky-light pass's last entry.
        &[
            air_index.index(),
            settings_index.index(),
            view_offset.offset,
            lights_offset.offset,
            frame_offset.index(),
        ],
    );
    pass.dispatch_workgroups(
        map.size.x.div_ceil(MARCH_GROUP),
        map.size.y.div_ceil(MARCH_GROUP),
        6,
    );
    span.end(&mut pass);
}

/// ★ THE SHADOW MAP'S PASS (step K3): before the main pass, so the sun's light on the ground and the sea and the clouds'
/// march read this frame's map.
fn cloud_shadow_pass(world: &World, view: ViewQuery<&CloudsView>, mut ctx: RenderContext) {
    let view_entity = view.entity();
    let clouds_view = view.into_inner();
    let (Some(pipeline), Some(cache), Some(state)) = (
        world.get_resource::<CloudsPipeline>(),
        world.get_resource::<PipelineCache>(),
        world.get_resource::<CloudsViews>(),
    ) else {
        return;
    };
    let Some(shadow) = cache.get_compute_pipeline(pipeline.shadow) else {
        return;
    };
    if !build_textures(&mut ctx, pipeline, cache)
        || !build_parent(&mut ctx, pipeline, cache)
        || !build_visible(&mut ctx, pipeline, cache)
    {
        return;
    }
    let Some((Some(statement), Some(mask), Some(cover_map), Some(cover_prev), Some(drift))) =
        state.shadow_maps.get(&view_entity).map(|m| {
            (
                m.statement.binding(),
                m.mask.binding(),
                m.cover_statement.binding(),
                m.cover_prev_statement.binding(),
                state.drift.binding(),
            )
        })
    else {
        return;
    };
    let textures = &pipeline.textures;
    let (Some(cover), Some(storms)) = (
        world.get_resource::<CloudCover>(),
        world.get_resource::<CloudStorms>(),
    ) else {
        return;
    };
    // ★ THE COVER MAP'S BAKE (ruling B153), before the shadow's march and the clouds' march read it.
    if clouds_view.bake_cover
        && let Some(bake) = cache.get_compute_pipeline(pipeline.cover_map)
    {
        let group = ctx.render_device().create_bind_group(
            "vd_clouds_cover_map_group",
            &cache.get_bind_group_layout(&pipeline.cover_map_layout),
            &BindGroupEntries::with_indices((
                (33, &cover.view),
                (34, &textures.cover_sampler),
                (36, storms.buffer.as_entire_binding()),
                (37, &textures.storm_table),
                (50, &textures.parent_table),
                (53, cover_map.clone()),
                (54, drift.clone()),
                (55, &clouds_view.cover_map),
                (56, textures.water.as_entire_binding()),
                (62, &cover.air_view),
                (65, &clouds_view.fresh_map),
            )),
        );
        let diagnostics = ctx.diagnostic_recorder();
        let diagnostics = diagnostics.as_deref();
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_clouds_cover_map"),
                timestamp_writes: None,
            });
        let span = diagnostics.pass_span(&mut pass, "vd_clouds_cover_map");
        pass.set_pipeline(bake);
        pass.set_bind_group(0, &group, &[]);
        let groups = cover_map_size().div_ceil(MARCH_GROUP);
        pass.dispatch_workgroups(groups, groups, 1);
        span.end(&mut pass);
    }
    if clouds_view.shadow_mask == 0 {
        return;
    }
    let group = ctx.render_device().create_bind_group(
        "vd_clouds_shadow_group",
        &cache.get_bind_group_layout(&pipeline.shadow_layout),
        &BindGroupEntries::with_indices((
            (0, statement),
            (1, &clouds_view.shadow_map),
            (2, mask),
            (21, &textures.shape.sampled),
            (22, &textures.linear_repeat),
            (25, &textures.shape_detail.sampled),
            (26, &textures.local_weather.sampled),
            (27, &textures.turbulence.sampled),
            (33, &cover.view),
            (34, &textures.cover_sampler),
            (35, &textures.coverage_lut),
            (66, &textures.deviate_table),
            (36, storms.buffer.as_entire_binding()),
            (37, &textures.storm_table),
            (38, &textures.shape_mean),
            (39, &textures.drawn_coverage),
            (50, &textures.parent_table),
            (52, &clouds_view.cover_map),
            (53, cover_map),
            (60, &clouds_view.cover_prev),
            (61, cover_prev),
            (54, drift),
            (56, textures.water.as_entire_binding()),
            (58, &cover.floor_view),
            (59, &cover.column_view),
        )),
    );
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("vd_clouds_shadow"),
            timestamp_writes: None,
        });
    let span = diagnostics.pass_span(&mut pass, "vd_clouds_shadow");
    pass.set_pipeline(shadow);
    pass.set_bind_group(0, &group, &[]);
    let groups = SHADOW_MAP_SIZE.div_ceil(MARCH_GROUP);
    pass.dispatch_workgroups(groups, groups, SHADOW_CASCADES);
    span.end(&mut pass);
}

/// ★ THE PASS: the textures once, then the march into the view's texture, then the composite onto the display picture.
#[allow(clippy::type_complexity)]
fn clouds_pass(
    world: &World,
    view: ViewQuery<(
        &ViewTarget,
        &CloudsView,
        &ViewPrepassTextures,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
        &AtmosphereTextures,
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &ExtractedAtmosphere,
    )>,
    mut ctx: RenderContext,
) {
    let view_entity = view.entity();
    let (
        target,
        clouds_view,
        prepass,
        view_offset,
        lights_offset,
        air,
        air_index,
        settings_index,
        extracted_air,
    ) = view.into_inner();
    let (Some(pipeline), Some(cache), Some(state)) = (
        world.get_resource::<CloudsPipeline>(),
        world.get_resource::<PipelineCache>(),
        world.get_resource::<CloudsViews>(),
    ) else {
        return;
    };
    let pipelines = (
        cache.get_compute_pipeline(pipeline.sky),
        cache.get_compute_pipeline(pipeline.march),
        cache.get_compute_pipeline(pipeline.resolve),
        cache.get_render_pipeline(clouds_view.composite),
    );
    let (Some(sky), Some(march), Some(resolve), Some(composite)) = pipelines else {
        once(&WAITING, || {
            tracing::info!("THE CLOUDS: the pipelines are not ready yet");
        });
        return;
    };
    let Some(depth) = prepass.depth_only_view() else {
        tracing::warn!("THE CLOUDS: the view holds no depth prepass");
        return;
    };
    if !build_textures(&mut ctx, pipeline, cache)
        || !build_parent(&mut ctx, pipeline, cache)
        || !build_visible(&mut ctx, pipeline, cache)
    {
        return;
    }
    let device = ctx.render_device().clone();
    let textures = &pipeline.textures;
    let Some(MarchGroup {
        group: march_group,
        atmosphere,
        settings,
        lights,
        medium,
        air_sampler,
        medium_sampler,
    }) = march_group(
        world,
        &device,
        pipeline,
        cache,
        view_entity,
        &MarchViewInputs {
            clouds_view,
            depth,
            air,
            medium: extracted_air.medium,
        },
        None,
    )
    else {
        return;
    };
    // ★ THE PASSES' OWN SPANS (the frame's anatomy): the march's compute pass reads `vd_clouds_march`, the composite
    // `vd_clouds_composite`.
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    // ★ THE SKY TABLE (step K5): the sky's light by height and sun, marched by the air's own march, before the march.
    let sky_group = device.create_bind_group(
        "vd_clouds_sky_group",
        &cache.get_bind_group_layout(&pipeline.sky_layout),
        &BindGroupEntries::with_indices((
            (0, atmosphere.clone()),
            (1, settings.clone()),
            (4, lights.clone()),
            (5, &medium.density_lut_view),
            (6, &medium.scattering_lut_view),
            (7, medium_sampler.sampler()),
            (8, &air.transmittance_lut.default_view),
            (9, &air.multiscattering_lut.default_view),
            (12, &**air_sampler),
            (14, &textures.sky_table),
        )),
    );
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_clouds_sky"),
                timestamp_writes: None,
            });
        pass.set_pipeline(sky);
        pass.set_bind_group(
            0,
            &sky_group,
            &[
                air_index.index(),
                settings_index.index(),
                lights_offset.offset,
            ],
        );
        pass.dispatch_workgroups(
            SKY_TABLE_WIDTH.div_ceil(MARCH_GROUP),
            SKY_TABLE_HEIGHTS.div_ceil(MARCH_GROUP),
            1,
        );
    }
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_clouds_march"),
                timestamp_writes: None,
            });
        let span = diagnostics.pass_span(&mut pass, "vd_clouds_march");
        pass.set_pipeline(march);
        pass.set_bind_group(
            0,
            &march_group,
            &[
                air_index.index(),
                settings_index.index(),
                view_offset.offset,
                lights_offset.offset,
            ],
        );
        // ★ Under the checkerboard (ruling B271) one thread a 2 × 2 block, each on the block's texel of this frame's turn — a
        // quarter of the threads, every one marching (a full grid's three idle lanes of four held each group to its slowest).
        let texels = if *CLOUDS_CHECKER {
            UVec2::new(
                clouds_view.size.x.div_ceil(2),
                clouds_view.size.y.div_ceil(2),
            )
        } else {
            clouds_view.size
        };
        pass.dispatch_workgroups(
            texels.x.div_ceil(MARCH_GROUP),
            texels.y.div_ceil(MARCH_GROUP),
            1,
        );
        span.end(&mut pass);
        once(&MARCHED, || {
            tracing::info!(size = ?clouds_view.size, "THE CLOUDS: the first march dispatched");
        });
    }
    // ★ THE RAIN HERE (WP4, W4.2): one thread on the march's bindings, after the march (the shadow map already marched).
    if let (true, Some(rain_here)) = (*RAIN_ON, cache.get_compute_pipeline(pipeline.rain_here)) {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_clouds_rain_here"),
                timestamp_writes: None,
            });
        pass.set_pipeline(rain_here);
        pass.set_bind_group(
            0,
            &march_group,
            &[
                air_index.index(),
                settings_index.index(),
                view_offset.offset,
                lights_offset.offset,
            ],
        );
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        // ★ The rain here copied for the client's reading (ruling B407: the fresh snow at the eye) when no reading is under way.
        let (read, state) = &clouds_view.rain_read;
        if state
            .compare_exchange(0, 1, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire)
            .is_ok()
        {
            ctx.command_encoder()
                .copy_buffer_to_buffer(&clouds_view.rain_here, 0, read, 0, RAIN_HERE_BYTES);
        }
    }
    // ★ THE DROPS' STEP (ruling B404, slice R1): after the rain here (their rate), each drop moved and the draw's count written.
    if let (true, Some(step)) = (
        clouds_view.drop_pipeline.is_some(),
        cache.get_compute_pipeline(pipeline.drops_step),
    ) {
        let group = device.create_bind_group(
            "vd_rain_drops_step_group",
            &cache.get_bind_group_layout(&pipeline.drops_step_layout),
            &BindGroupEntries::with_indices((
                (1, clouds_view.rain_here.as_entire_binding()),
                (3, clouds_view.rain_box.as_entire_binding()),
                (4, clouds_view.draw_args.as_entire_binding()),
                (8, clouds_view.falling.as_entire_binding()),
            )),
        );
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_rain_drops_step"),
                timestamp_writes: None,
            });
        pass.set_pipeline(step);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    // ★ THE RESOLVE (step K4): this frame's march over the planet-carried history.
    let Some(resolve_uniform) = state
        .resolves
        .get(&view_entity)
        .and_then(|(u, _, _, _)| u.binding())
    else {
        return;
    };
    let resolve_group = device.create_bind_group(
        "vd_clouds_resolve_group",
        &cache.get_bind_group_layout(&pipeline.resolve_layout),
        &BindGroupEntries::with_indices((
            (0, &clouds_view.march.default_view),
            (1, &clouds_view.motion.default_view),
            (2, &clouds_view.history.default_view),
            (3, &textures.march_sampler),
            (4, &clouds_view.resolved.default_view),
            (5, resolve_uniform),
        )),
    );
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("vd_clouds_resolve"),
                timestamp_writes: None,
            });
        let span = diagnostics.pass_span(&mut pass, "vd_clouds_resolve");
        pass.set_pipeline(resolve);
        pass.set_bind_group(0, &resolve_group, &[]);
        pass.dispatch_workgroups(
            clouds_view.size.x.div_ceil(MARCH_GROUP),
            clouds_view.size.y.div_ceil(MARCH_GROUP),
            1,
        );
        span.end(&mut pass);
    }
    // ★ THE FLASH'S LIGHT THIS FRAME (the night's whiteout cure): its luminous power over the eye's time in its tint, over the
    // factor's scale — the composite multiplies the march's factor by it at the display's rate, so the strokes' timing is
    // exact while the factor's shape follows the march (under the checkerboard, every texel's block written each frame).
    let flash_light = {
        let held = crate::lightning::BOLTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let k = held.flash[3] / FLASH_FACTOR_SCALE;
        [FLASH_TINT[0] * k, FLASH_TINT[1] * k, FLASH_TINT[2] * k, 0.0f32]
    };
    let flash_buffer = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_flash_light"),
        contents: &flash_light.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        usage: BufferUsages::UNIFORM,
    });
    let composite_group = device.create_bind_group(
        "vd_clouds_composite_group",
        &cache.get_bind_group_layout(&pipeline.composite_layout),
        &BindGroupEntries::with_indices((
            (0, &clouds_view.resolved.default_view),
            (1, &textures.march_sampler),
            (2, &clouds_view.flash.default_view),
            (3, flash_buffer.as_entire_binding()),
        )),
    );
    // ★ THE NEAR RAIN (WP4, W4.2): its group, drawn in the composite's pass after the clouds.
    let rain = clouds_view
        .rain_pipeline
        .and_then(|id| cache.get_render_pipeline(id))
        .zip(
            world
                .get_resource::<ViewUniforms>()
                .and_then(|v| v.uniforms.binding()),
        )
        .map(|(rain_pipeline, view_binding)| {
            let group = device.create_bind_group(
                "vd_rain_group",
                &cache.get_bind_group_layout(&pipeline.rain_layout),
                &BindGroupEntries::with_indices((
                    (0, view_binding),
                    (1, clouds_view.rain_here.as_entire_binding()),
                    (2, clouds_view.rain_view.as_entire_binding()),
                    (3, depth),
                )),
            );
            (rain_pipeline, group)
        });
    // ★ THE DROPS (ruling B404, slice R1): their group, drawn after the sheets in the composite's pass.
    let drops = clouds_view
        .drop_pipeline
        .and_then(|[a, b, f, l, s]| {
            cache
                .get_render_pipeline(a)
                .zip(cache.get_render_pipeline(b))
                .zip(cache.get_render_pipeline(f))
                .zip(cache.get_render_pipeline(l))
                .zip(cache.get_render_pipeline(s))
        })
        .zip(
            world
                .get_resource::<ViewUniforms>()
                .and_then(|v| v.uniforms.binding()),
        )
        .map(|(drop_pipeline, view_binding)| {
            let group = device.create_bind_group(
                "vd_rain_drops_group",
                &cache.get_bind_group_layout(&pipeline.drops_layout),
                &BindGroupEntries::with_indices((
                    (0, view_binding),
                    (1, clouds_view.rain_here.as_entire_binding()),
                    (3, clouds_view.rain_box.as_entire_binding()),
                    (5, clouds_view.rain_view.as_entire_binding()),
                    (6, depth),
                    (9, clouds_view.falling.as_entire_binding()),
                )),
            );
            (drop_pipeline, group)
        });
    let drops = drops.map(|(((((drops, splashes), far), bolts), flash), group)| (drops, splashes, far, bolts, flash, group));
    let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("vd_clouds_composite"),
        color_attachments: &[Some(target.get_color_attachment())],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, "vd_clouds_composite");
    pass.set_render_pipeline(composite);
    pass.set_bind_group(0, &composite_group, &[]);
    pass.draw(0..3, 0..1);
    span.end(&mut pass);
    if let Some((rain_pipeline, group)) = rain.as_ref() {
        let span = diagnostics.pass_span(&mut pass, "vd_rain");
        pass.set_render_pipeline(rain_pipeline);
        pass.set_bind_group(0, group, &[view_offset.offset]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
    }
    if let Some((drop_pipeline, splash_pipeline, far_pipeline, bolt_pipeline, flash_pipeline, group)) = drops.as_ref() {
        let span = diagnostics.pass_span(&mut pass, "vd_rain_drops");
        // Overcast's order: the far rain under the near drops and splashes.
        pass.set_render_pipeline(far_pipeline);
        pass.set_bind_group(0, group, &[view_offset.offset]);
        pass.draw(0..3, 0..1);
        pass.set_render_pipeline(splash_pipeline);
        pass.set_bind_group(0, group, &[view_offset.offset]);
        pass.draw_indirect(&clouds_view.draw_args, 16);
        pass.set_render_pipeline(drop_pipeline);
        pass.set_bind_group(0, group, &[view_offset.offset]);
        pass.draw_indirect(&clouds_view.draw_args, 0);
        // ★ THE SKY'S FLASH (Overcast's `flash.gdshaderinc`): the storm cloud lit from within and the rain round the strike.
        if clouds_view.flash_on {
            pass.set_render_pipeline(flash_pipeline);
            pass.set_bind_group(0, group, &[view_offset.offset]);
            pass.draw(0..3, 0..1);
        }
        // ★ THE LIGHTNING'S BOLTS (ruling B407, `lightning.rs`): each line's segments, six vertices a segment.
        if clouds_view.bolt_lines > 0 {
            pass.set_render_pipeline(bolt_pipeline);
            pass.set_bind_group(0, group, &[view_offset.offset]);
            pass.draw(0..(crate::lightning::POINTS as u32 - 1) * 6, 0..clouds_view.bolt_lines);
        }
        span.end(&mut pass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RADIUS: f64 = 6_371_000.0;

    /// An eye `height` metres over the planet's surface at `along` metres round its X axis from the +Y pole's side.
    fn eye_at(along: f64, height: f64) -> DVec3 {
        DVec3::new(along, RADIUS + height, 0.0)
    }

    fn sun() -> DVec3 {
        DVec3::new(0.3, 0.8, -0.2).normalize()
    }

    /// A star's disc as wide as the Sun's from Earth, radians.
    const DISC: f64 = 0.0093;

    /// A place's texel coordinates in a cover map of centre `c`, east `e` and texel `texel` (radians): the azimuthal
    /// equidistant plane's, in texels from the centre.
    fn texel_of(c: DVec3, e: DVec3, texel: f64, n: DVec3) -> DVec2 {
        let north = c.cross(e);
        let t = DVec2::new(n.dot(e), n.dot(north));
        t.normalize_or_zero() * c.angle_between(n) / texel
    }

    /// ★ THE ANCHORED MAP (2026-12-16, the descent's blinking cumulus): within the re-centre distance a bake keeps its centre
    /// and axes; past it the map moves by whole texels and its new texels' centres fall on the old grid's — MEASURED for a
    /// 1 500 km cap moved 1.3 times the re-centre distance, at three latitudes and bearings: within 0.001–0.044 of a texel
    /// up to 160 km from the new centre, 0.18–0.55 at 1 100–1 700 km (the azimuthal plane is not the same plane moved).
    #[test]
    fn anchored_map_moves_by_whole_texels_on_its_own_grid() {
        let reach = 1.5e6 / RADIUS;
        let texel = 2.0 * reach * 1.25 / f64::from(COVER_MAP_SIZE + COVER_MAP_SIZE / 4);
        let recentre = COVER_MAP_ANCHOR_SHARE * reach;
        for (lat, lon, bearing) in [
            (0.3_f64, 1.1_f64, 0.4_f64),
            (-1.2, -2.0, 2.5),
            (1.45, 0.2, -1.0),
        ] {
            let centre = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
            let east = cover_east(centre);
            let b = CoverBake {
                centre,
                east,
                reach: reach * 1.25,
                seconds: 0.0,
                epoch: 0.0,
                storms: Vec::new(),
                record: None,
            };
            let north = centre.cross(east);
            let toward = east * bearing.cos() + north * bearing.sin();
            let near =
                (centre * (0.5 * recentre).cos() + toward * (0.5 * recentre).sin()).normalize();
            assert_eq!(anchored_frame(&b, near, recentre, texel), (centre, east));
            let far =
                (centre * (1.3 * recentre).cos() + toward * (1.3 * recentre).sin()).normalize();
            let (c2, e2) = anchored_frame(&b, far, recentre, texel);
            assert!(
                c2.angle_between(far) < texel,
                "the new centre within a texel of the foot"
            );
            assert!(
                e2.dot(c2).abs() < 1.0e-12,
                "the carried east on the new tangent plane"
            );
            let moved = texel_of(centre, east, texel, c2);
            assert!(
                (moved - moved.round()).length() < 1.0e-6,
                "a whole-texel move: {moved}"
            );
            let n2 = c2.cross(e2);
            let off_grid = |i: f64, j: f64| {
                let off = DVec2::new(i, j) * texel;
                let a = off.length();
                let d = (e2 * off.x + n2 * off.y) / a;
                let place = (c2 * a.cos() + d * a.sin()).normalize();
                let old = texel_of(centre, east, texel, place) - DVec2::splat(0.5);
                (old - old.round()).length()
            };
            let near = [(10.5, -3.5), (-24.5, 17.5), (30.5, 30.5)].map(|(i, j)| off_grid(i, j));
            let far = [(300.5, -100.5), (-400.5, 250.5)].map(|(i, j)| off_grid(i, j));
            assert!(
                near.iter().all(|&d| d < 0.05),
                "the new grid on the old near the eye: {near:?}"
            );
            assert!(
                far.iter().all(|&d| d < 0.6),
                "the new grid on the old toward the rim: {far:?}"
            );
        }
    }

    /// The finest square holding `p` (render axes) as the vendored reader picks it — half a texel inside its edge, a metre
    /// of slack for f32 places at the planet's radius — or `None` past the map.
    fn reader_cascade(s: &CloudShadowUniform, p: DVec3) -> Option<usize> {
        let (right, up) = (s.right.truncate().as_dvec3(), s.up.truncate().as_dvec3());
        let inner = 0.5 - 0.5 / f64::from(SHADOW_MAP_SIZE);
        (0..s.count as usize).find(|&i| {
            let half = f64::from(s.cascades[i].w);
            let d = p - s.cascades[i].truncate().as_dvec3();
            d.dot(right).abs().max(d.dot(up).abs()) / (2.0 * half) < inner + 1.0 / (2.0 * half)
        })
    }

    /// ★ EVERY POINT THE READERS ASK ABOUT LIES IN A SQUARE (ruling B153): a ground point within a cascade's split of the
    /// eye's foot lies in that square or a finer one, the shadowing layers' top over it in that one or the next, and the
    /// ground at the last split in the map — on foot, at 60 km and at 400 km; the splits rise in one ratio and the last
    /// reaches the horizon over the clouds' tops.
    #[test]
    fn every_point_lies_in_a_square() {
        for height in [2.0, 60_000.0, 400_000.0] {
            let e = eye_at(0.0, height);
            let g = ShadowGeometry::new(e, sun(), RADIUS, DISC);
            let facing = DQuat::from_rotation_y(0.7);
            let s = g.statement(facing * sun(), facing, RADIUS as f32);
            assert_eq!(s.count, SHADOW_CASCADES);
            let toward = s.sun.truncate().as_dvec3();
            assert!(s.right.truncate().as_dvec3().dot(toward).abs() < 1.0e-6);
            assert!(s.up.truncate().as_dvec3().dot(toward).abs() < 1.0e-6);
            let horizon = (2.0 * RADIUS * height).sqrt() + (2.0 * RADIUS * CLOUD_TOP_M).sqrt();
            assert!(g.splits[SHADOW_CASCADES as usize - 1] >= horizon.max(SHADOW_FAR_M));
            for i in 1..SHADOW_CASCADES as usize {
                assert!(g.splits[i] > g.splits[i - 1], "{height} m: split {i}");
            }
            for (i, &split) in g.splits.iter().enumerate() {
                for k in 0..64 {
                    // A ground point `split` along the surface from the foot in direction `a`, and the layers' top over it.
                    let a = f64::from(k) * 0.37;
                    let angle = split / RADIUS;
                    let ground =
                        DVec3::new(angle.sin() * a.cos(), angle.cos(), angle.sin() * a.sin())
                            * RADIUS;
                    let on_ground = reader_cascade(&s, facing * ground);
                    assert!(
                        on_ground.is_some_and(|c| c <= i),
                        "{height} m: the ground at split {i} read in {on_ground:?}"
                    );
                    let lifted = ground * ((RADIUS + f64::from(SHADOW_TOP_HEIGHT)) / RADIUS);
                    let over = reader_cascade(&s, facing * lifted);
                    let last = SHADOW_CASCADES as usize - 1;
                    assert!(
                        over.is_some_and(|c| c <= (i + 1).min(last)),
                        "{height} m: the layers' top over split {i} read in {over:?}"
                    );
                }
            }
        }
    }

    /// ★ THE NEAREST TEXEL IS THE PENUMBRA on foot (rounded up a quarter octave at most), and the nearest split at least half
    /// the eye's height from on high; a lower sun widens the penumbra and the nearest square.
    #[test]
    fn the_nearest_texel_is_the_penumbra() {
        let e = eye_at(0.0, 2.0);
        let g = ShadowGeometry::new(e, sun(), RADIUS, DISC);
        let w = shadow_penumbra(DISC, sun().dot(e.normalize()));
        let size = f64::from(SHADOW_MAP_SIZE);
        assert!(g.nearest_texel() >= w);
        assert!(g.nearest_texel() <= w * 2f64.powf(0.25) * size / (size - 1.0) * (1.0 + 1.0e-9));
        let high = ShadowGeometry::new(eye_at(0.0, 400_000.0), sun(), RADIUS, DISC);
        assert!(high.splits[0] >= 0.5 * 400_000.0);
        let low_sun = DVec3::new(0.95, 0.2, 0.0).normalize();
        let low = ShadowGeometry::new(e, low_sun, RADIUS, DISC);
        assert!(low.splits[0] > g.splits[0]);
    }

    /// ★ THE LATTICE STANDS ON THE PLANET: an eye moved a tenth of the nearest texel keeps every square; one moved a whole
    /// texel across the sun moves the nearest; a new sun moves them all; a climb within a split's step keeps them.
    #[test]
    fn a_square_moves_only_with_its_texel() {
        let a = ShadowGeometry::new(eye_at(0.0, 2.0), sun(), RADIUS, DISC);
        let texel = a.nearest_texel();
        let near = ShadowGeometry::new(eye_at(0.1 * texel, 2.0), sun(), RADIUS, DISC);
        assert_eq!(near.changed_since(Some(&a)), 0);
        let far = ShadowGeometry::new(
            eye_at(0.0, 2.0) + a.right * (1.5 * texel),
            sun(),
            RADIUS,
            DISC,
        );
        assert_eq!(far.changed_since(Some(&a)) & 1, 1);
        let turned =
            ShadowGeometry::new(eye_at(0.0, 2.0), DVec3::new(0.31, 0.8, -0.2), RADIUS, DISC);
        assert_eq!(turned.changed_since(Some(&a)), (1 << SHADOW_CASCADES) - 1);
        assert_eq!(a.changed_since(None), (1 << SHADOW_CASCADES) - 1);
        let high = ShadowGeometry::new(eye_at(0.0, 100_000.0), sun(), RADIUS, DISC);
        let higher = ShadowGeometry::new(eye_at(0.0, 100_010.0), sun(), RADIUS, DISC);
        assert_eq!(high.splits, higher.splits);
    }

    /// ★ THE CLIMATE'S HALF FLOATS: the half's own values exact, rounding to nearest, the range's ends.
    #[test]
    fn half_bits_are_ieee_halves() {
        assert_eq!(half_bits(0.0), 0x0000);
        assert_eq!(half_bits(1.0), 0x3c00);
        assert_eq!(half_bits(0.5), 0x3800);
        assert_eq!(half_bits(-2.5), 0xc100);
        assert_eq!(half_bits(65504.0), 0x7bff);
        assert_eq!(half_bits(1.0e9), 0x7c00);
        assert_eq!(half_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(half_bits(2f32.powi(-14)), 0x0400);
        // 1 + 2⁻¹¹ lies half way: it rounds away from 1 (to 1 + 2⁻¹⁰).
        assert_eq!(half_bits(1.0 + 2f32.powi(-10)), 0x3c01);
        assert_eq!(half_bits(1.0 + 2f32.powi(-12)), 0x3c00);
    }

    /// ★ A SHADOW MOVES AGAINST ITS DRAWING by the wind's departure from the eye's and the clouds' own change of shape: none
    /// under one wind over a still field; the largest departure counts; Earth's break and 6 m/s reshape the detail's cells at
    /// a few centimetres a second.
    #[test]
    fn a_shadow_moves_by_the_winds_departure_and_its_own_reshaping() {
        let eye = DVec3::new(5.0, 1.0, 0.0);
        assert_eq!(shadow_residual_speed(eye, &[eye, eye], 6.0, 0.0), 0.0);
        let edges = [
            eye + DVec3::new(0.2, 0.0, 0.0),
            eye - DVec3::new(0.0, 0.5, 0.0),
        ];
        assert!(
            (shadow_residual_speed(eye, &edges, 0.0, EARTH_PARENT_BREAK_M) - 0.5).abs() < 1.0e-12
        );
        let reshaping = shadow_residual_speed(eye, &[eye], 6.0, EARTH_PARENT_BREAK_M);
        assert!(reshaping > 0.005 && reshaping < 0.1, "{reshaping}");
    }

    /// ★ THE TURNOVER LAW: the break turns over in its size over the mean wind, a twentieth of its size in a twentieth to the
    /// two-thirds as long.
    #[test]
    fn eddies_turn_over_by_their_size() {
        let l = EARTH_PARENT_BREAK_M;
        assert!((turnover_s(l, 6.0, l) - l / 6.0).abs() < 1.0e-6);
        let ratio = turnover_s(l / 20.0, 6.0, l) / turnover_s(l, 6.0, l);
        assert!((ratio - (1.0f64 / 20.0).powf(2.0 / 3.0)).abs() < 1.0e-12);
    }

    /// ★ THE BREAK BY THE SYNOPTIC SCALE (ruling B159): Earth's own synoptic scale breaks at Earth's 1 500 km, twice it at
    /// twice that, and a record that states none has no break.
    #[test]
    fn the_break_follows_the_synoptic_scale() {
        let earth = vd_terrain::seasons::wind::earth_synoptic_radius_m().to_f64();
        let record = |synoptic_m: u32| vd_terrain::sea_wind::SeaWind {
            rows: 1,
            east_cms: vec![0, 0],
            north_cms: vec![0, 0],
            speed_cms: vec![0, 0],
            seasons: 0,
            cover: Vec::new(),
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            synoptic_m,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: Vec::new(),
            season_sun_w_m2: Vec::new(),
            rh: Vec::new(),
            season_rain_share: Vec::new(),
            season_pet_share: Vec::new(),
            season_adiabatic: Vec::new(),
        };
        let at = |l: f64| parent_break_m(&record(l.round() as u32)).expect("a break");
        assert!((at(earth) / EARTH_PARENT_BREAK_M - 1.0).abs() < 1.0e-6);
        assert!((at(2.0 * earth) / at(earth) - 2.0).abs() < 1.0e-6);
        assert_eq!(parent_break_m(&record(0)), None);
    }

    /// ★ THE FIELD STANDS STILL with no clock or no wind: one draw of each, the parent's octaves at their still offsets.
    #[test]
    fn the_drift_stands_still_without_a_clock() {
        for d in [
            drift_now(None, 6.0, RADIUS, EARTH_PARENT_BREAK_M),
            drift_now(Some(1.0e9), 0.0, RADIUS, EARTH_PARENT_BREAK_M),
            drift_now(Some(1.0e9), 6.0, RADIUS, 0.0),
        ] {
            assert_eq!(d.weather.turn, Vec4::new(1.0, 0.0, 0.0, 0.0));
            assert_eq!(
                d.parent[2].a,
                (Vec3::new(17.31, 31.73, 7.13) * 3.0).extend(0.0)
            );
            assert_eq!(d.parent[2].turn.y, 0.0);
        }
    }

    /// ★ A DRAW NEVER JUMPS: across a turnover's end the draw that grew in is the one that then fades, at the same age, and
    /// the turn keeps the field's spread (cos² + sin² = 1).
    #[test]
    fn a_draw_carries_across_its_turnover() {
        let period = 3600.0;
        let edge = 1.792e9_f64.div_euclid(period) * period + period;
        let before = drift_pair(edge - 1.0e-3, period, 2, 0, 3333.0);
        let after = drift_pair(edge + 1.0e-3, period, 2, 0, 3333.0);
        assert_eq!(before.b, after.a);
        assert!((before.turn.w - after.turn.z).abs() < 0.01);
        assert!(before.turn.y > 0.9999 && after.turn.x > 0.9999);
        let mid = drift_pair(edge + 0.37 * period, period, 2, 0, 3333.0);
        assert!((mid.turn.x.powi(2) + mid.turn.y.powi(2) - 1.0).abs() < 1.0e-6);
        assert_ne!(after.a, after.b);
    }

    /// ★ THE SUN IS HELD within its tolerance and let go past it.
    #[test]
    fn the_sun_is_held_within_its_tolerance() {
        let e = eye_at(0.0, 2.0);
        let held = ShadowGeometry::new(e, sun(), RADIUS, DISC);
        let nudged = (sun() + DVec3::new(1.0e-7, 0.0, 0.0)).normalize();
        assert_eq!(shadow_sun(Some(&held), nudged, e, DISC), held.sun);
        let moved = (sun() + DVec3::new(1.0e-2, 0.0, 0.0)).normalize();
        assert_eq!(shadow_sun(Some(&held), moved, e, DISC), moved);
        assert_eq!(shadow_sun(None, nudged, e, DISC), nudged);
    }

    /// ★ THE MAP STATES ITS LIGHT WHILE IT HOLDS AN OLDER SUN (2026-12-21): with the light turned by almost the whole tolerance
    /// the map keeps the sun it was marched for, never one past the star's own disc, and its statement names the light as it
    /// stands — inside the readers' cone (`CLOUD_SHADOW_SAME_LIGHT`) from the ground to orbit. From 60 km up the held sun
    /// itself stands past that cone: read by it, every cloud shadow went out until the next march.
    #[test]
    fn the_map_states_its_light_while_it_holds_an_older_sun() {
        const CONE: f32 = 0.99999;
        let facing = DQuat::from_rotation_y(0.7);
        for height in [2.0, 2_000.0, 60_000.0, 1.6e6, 2.0e7] {
            let e = eye_at(0.0, height);
            let held = ShadowGeometry::new(e, sun(), RADIUS, DISC);
            let tolerance =
                shadow_sun_tolerance(held.nearest_texel(), sun().dot(e.normalize()), DISC);
            assert!(tolerance <= 0.5 * DISC, "{height} m: {tolerance} rad");
            let light = DQuat::from_axis_angle(held.right, 0.995 * tolerance) * sun();
            assert_eq!(
                shadow_sun(Some(&held), light, e, DISC),
                held.sun,
                "{height} m"
            );
            let s = held.statement(facing * light, facing, RADIUS as f32);
            let read = (facing * light).as_vec3();
            assert!(
                read.dot(s.light.truncate()) > CONE,
                "{height} m: the light named"
            );
            assert_eq!(
                read.dot(s.sun.truncate()) > CONE,
                height < 60_000.0,
                "{height} m: the held sun in the cone"
            );
            let past = DQuat::from_axis_angle(held.right, 1.1 * tolerance) * sun();
            assert!(
                shadow_sun(Some(&held), past, e, DISC).distance(past) < 1.0e-12,
                "{height} m: let go"
            );
        }
    }

    /// A charter at Earth's own words (the sky's test charter).
    fn earth_charter() -> vd_core::look::BodyCharter {
        vd_core::look::BodyCharter {
            gravity_mm_s2: 9_810,
            bulk_density_kgm3: 5_514,
            escape_velocity_mps: 11_186,
            insolation_q12: 4096,
            t_eq_mk: 255_000,
            t_surface_mk: Some(288_000),
            bond_albedo_q12: 1_229,
            mu_q8: Some(7_414),
            scale_height_m: Some(8_434),
            p_surf_pa: Some(101_325),
            tau_vis_q12: Some(399),
            tau_ir_q12: Some(3_523),
            day_s: Some(86_164),
            obliquity_cos_q1024: Some(939),
            water_km3: Some(1_386_000_000),
            sea_offset_mm: Some(0),
            elastic_thickness_m: Some(35_000),
            ecc_q16: 1_094,
            year_s: 31_558_150,
            flags: vd_core::look::CHARTER_FLAG_HAS_AIR | vd_core::look::CHARTER_FLAG_HAS_SEA | 2,
            gm_m3_s2: 398_600_441_800_000,
        }
    }

    /// ★ THE ADIABATIC LAW AT EARTH'S AIR (ruling B157): a base near 10 °C under 900 hPa condenses about two grams a cubic
    /// metre for each kilometre it rises (the textbook's 2 × 10⁻³ g m⁻⁴), and the body's own charter gives the same.
    #[test]
    fn the_rising_air_condenses_its_water() {
        let mu = 28.97e-3;
        let r_d = GAS_CONSTANT / mu;
        let rate = condensation_rate(283.15, 90_000.0, 9.81, r_d, DIATOMIC_CP_R * r_d);
        assert!((1.8e-6..2.3e-6).contains(&rate), "{rate}");
        // Boiling air holds no cloud.
        assert_eq!(
            condensation_rate(400.0, 10_000.0, 9.81, r_d, DIATOMIC_CP_R * r_d),
            0.0
        );
        let water = CloudWater::of(&earth_charter()).expect("an airy charter");
        assert!(
            (1.7e-6..2.3e-6).contains(&f64::from(water.condensation.x)),
            "{water:?}"
        );
        // The middle layer's base is colder, so it condenses less.
        assert!(water.condensation.y < water.condensation.x);
        // An airless body draws no water cloud.
        let airless = vd_core::look::BodyCharter {
            p_surf_pa: None,
            ..earth_charter()
        };
        assert_eq!(CloudWater::of(&airless), None);
    }

    /// ★ THE DROPLETS' ASYMMETRY (Jendersie & d'Eon 2023's blend, its mean cosine in closed form): 0.879 at 20 µm, as the
    /// light bench integrates it (`cloud_light_fit droplets`), and larger droplets scatter more forward.
    #[test]
    fn the_droplets_scatter_forward() {
        assert!((droplet_asymmetry(20.0) - 0.8793).abs() < 1.0e-3);
        assert!((droplet_asymmetry(10.0) - 0.8642).abs() < 1.0e-3);
        assert!(droplet_asymmetry(30.0) > droplet_asymmetry(20.0));
        // Held to the fit's own sizes.
        assert_eq!(droplet_asymmetry(1.0), droplet_asymmetry(5.0));
        let g = f64::from(CloudWater::of(&earth_charter()).expect("airy").light.x);
        assert!((0.86..0.89).contains(&g), "{g}");
    }

    /// ★ THE POLES (ruling B157): the read at a pole, halfway between the polar row and its ghost, is the polar row's mean
    /// cover and land and its mean wind as one vector — a flow straight across the pole keeps its ghost equal to its row.
    #[test]
    fn every_longitude_meets_at_the_pole() {
        let columns = 8;
        let lon = |c: usize| (c as f64 + 0.5) / columns as f64 * std::f64::consts::TAU;
        // Three rows: the south's polar row, a middle row, the north's polar row under a flow along the planet's x.
        let mut cells = Vec::new();
        for row in 0..3 {
            for c in 0..columns {
                let (east, north) = if row == 2 {
                    // x seen from the north pole's limit: east (−sin, cos, 0), north −(cos, sin, 0).
                    (-lon(c).sin(), -lon(c).cos())
                } else {
                    (1.0, 0.5)
                };
                cells.push([c as f32 / 7.0, east as f32, north as f32, (c % 2) as f32]);
            }
        }
        let out = with_poles(&cells, columns);
        assert_eq!(out.len(), 5 * columns);
        for c in 0..columns {
            let (ghost, polar) = (out[c], out[columns + c]);
            assert!(((ghost[0] + polar[0]) * 0.5 - 0.5).abs() < 1.0e-6);
            assert!(((ghost[3] + polar[3]) * 0.5 - 0.5).abs() < 1.0e-6);
            let (north_polar, north_ghost) = (out[3 * columns + c], out[4 * columns + c]);
            assert!((north_ghost[1] - north_polar[1]).abs() < 1.0e-5, "{c}");
            assert!((north_ghost[2] - north_polar[2]).abs() < 1.0e-5, "{c}");
        }
    }

    /// ★ THE CLOUDS' FLOOR (ruling B161): the ground under each texel and the season's condensation level of the cells round
    /// it — a uniform base over a uniform ground reads their sum everywhere, and a cell's own base at its centre.
    #[test]
    fn the_floor_is_the_ground_and_the_seasons_base() {
        let ground = vec![1_000.0f32; CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS];
        let floor = cloud_floor(2, &[500.0; 8], &ground);
        assert!(floor.iter().all(|&f| (f - 1_500.0).abs() < 1.0e-3));
        // One cell (the first row's second column) 900 m: the texel at its centre (45° S, 135° E) reads it.
        let mut bases = [500.0; 8];
        bases[1] = 900.0;
        let floor = cloud_floor(2, &bases, &ground);
        let (r, c) = (CLOUD_FLOOR_ROWS / 4, CLOUD_FLOOR_COLUMNS * 3 / 8);
        assert!(
            (floor[(r - 1) * CLOUD_FLOOR_COLUMNS + c] - 1_898.0).abs() < 10.0,
            "{}",
            floor[(r - 1) * CLOUD_FLOOR_COLUMNS + c]
        );
        assert!((floor[(CLOUD_FLOOR_ROWS - r) * CLOUD_FLOOR_COLUMNS + c] - 1_500.0).abs() < 1.0e-3);
    }

    /// ★ THE SHADOW'S MARCH TAKES THE EMPTY AIR IN WHOLE STEPS AND STEPS OVER NO CLOUD (2026-12-22; `clouds_shadow.wesl`'s
    /// `clear_steps`, its rule restated here): over a country of low clouds with a 4 km mountain in it, under suns from 60° down
    /// to 3°, a ray meets the same first sample under the clouds' tops as one that takes every step — within the march's 50,
    /// where at 3° the one that takes every step ends over them. ★ AND IT ENDS UNDER THEM ONLY WHERE NONE IS LEFT
    /// (`under_every_cloud`): no sample past its end stands over a base, though the bases fall 3.6 km beside the mountain.
    #[test]
    fn the_shadow_march_steps_over_no_cloud() {
        const MARCH: usize = 50;
        let texels = CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS;
        let mountain = 3;
        let floor: Vec<f32> = (0..texels)
            .map(|i| {
                if i % CLOUD_FLOOR_COLUMNS == mountain {
                    4_000.0
                } else {
                    400.0
                }
            })
            .collect();
        let column = vec![[20.0, 1_450.0, 0.0, 700.0]; texels];
        let tops = highest_tops(&floor, &column, &[], false);
        let bases = lowest_bases(&floor, &column, &[], false);
        assert_eq!((tops[0], tops[mountain]), (1_850.0, 5_450.0));
        assert_eq!((bases[0], bases[mountain]), (308.0, 3_908.0));
        let slope = slope_within(&reach_slopes(&floor, &column, &[], false), 0.0, 0.05) / RADIUS;
        // The mountain's rise over one texel of the equator (a little wider for the row past it).
        let texel = std::f64::consts::TAU / CLOUD_FLOOR_COLUMNS as f64;
        assert!(
            (slope * RADIUS * texel / 3_600.0 - 1.0).abs() < 5.0e-3,
            "{slope}"
        );
        let equator = CLOUD_FLOOR_ROWS / 2 * CLOUD_FLOOR_COLUMNS;
        let read = |heights: &[f64], lon: f64| {
            let x = lon.rem_euclid(std::f64::consts::TAU) / texel - 0.5;
            let at = |k: f64| {
                heights[equator + (k as i64).rem_euclid(CLOUD_FLOOR_COLUMNS as i64) as usize]
            };
            at(x.floor()) + (at(x.floor() + 1.0) - at(x.floor())) * (x - x.floor())
        };
        let slab = 5_500.0;
        let (mut ended_over, mut ended_under) = (0, 0);
        for degrees in [60.0f64, 20.0, 8.0, 5.0, 3.0] {
            for foot in [-4.0, -1.0, 0.5, 2.0, 3.4, 5.0].map(|k: f64| k * texel) {
                let (up, east) = (foot.sin_cos(), (-foot.sin(), foot.cos()));
                let (sin_e, cos_e) = degrees.to_radians().sin_cos();
                let sun = (up.1 * sin_e + east.0 * cos_e, up.0 * sin_e + east.1 * cos_e);
                let at = |t: f64| (up.1 * RADIUS + sun.0 * t, up.0 * RADIUS + sun.1 * t);
                let b = RADIUS * sin_e;
                let length = -b + (b * b + slab * (2.0 * RADIUS + slab)).sqrt();
                let step = (length / MARCH as f64).clamp(100.0, 1_000.0);
                // Whether a sample `s` down the ray stands under the tops, the gap over them and the ray's fall there.
                let sample = |s: f64| {
                    let p = at(length - s);
                    let r = p.0.hypot(p.1);
                    let (lon, height) = (p.1.atan2(p.0), r - RADIUS);
                    let fall = (p.0 * sun.0 + p.1 * sun.1) / r;
                    (height - read(&tops, lon), fall, read(&bases, lon) - height)
                };
                let every =
                    (0..=(length / step) as usize).find(|k| sample(*k as f64 * step).0 <= 0.0);
                let (mut k, mut taken) = (0usize, 0usize);
                let whole = loop {
                    if k as f64 * step > length || taken == MARCH {
                        break None;
                    }
                    let (gap, fall, _) = sample(k as f64 * step);
                    if gap <= 0.0 {
                        break Some(k);
                    }
                    k += (gap / ((fall + slope).max(1.0e-3) * step)).floor().max(1.0) as usize;
                    taken += 1;
                };
                assert_eq!(whole, every, "{degrees}° over {foot}");
                assert!(
                    every.is_some(),
                    "{degrees}° over {foot}: a cloud under every ray"
                );
                ended_over += usize::from(every.is_some_and(|k| k >= MARCH));
                let end = (0..=(length / step) as usize).find(|k| {
                    let (_, fall, under) = sample(*k as f64 * step);
                    under > 0.0 && fall > slope + (length - *k as f64 * step) / (2.0 * RADIUS)
                });
                if let Some(end) = end {
                    ended_under += 1;
                    assert!(
                        (end..=(length / step) as usize).all(|k| sample(k as f64 * step).2 > 0.0),
                        "{degrees}° over {foot}: a cloud past the ray's end"
                    );
                }
            }
        }
        assert!(
            ended_over > 0,
            "a low sun's ray that takes every step ends over the clouds"
        );
        assert!(
            ended_under > 0,
            "a high sun's ray ends under the clouds before the slab's end"
        );
        // No columns: one top and one base everywhere, and no slope.
        assert!(highest_tops(&floor, &[], &[], false).is_empty());
        assert!(lowest_bases(&floor, &[], &[], false).is_empty());
        assert_eq!(
            slope_within(&reach_slopes(&floor, &[], &[], false), 0.3, 0.1),
            0.0
        );
        // The thickness law's reach: a lifted column to twice its parcels' depth, a capped one its own top and its undulation.
        let form = highest_tops(&floor[..2], &column[..2], &[0.0, 1.0], true);
        assert!((form[0] - (400.0 + 92.0 + 2.0 * (1_450.0 + 92.0))).abs() < 1.0e-9);
        assert!((form[1] - (1_850.0 + 4.6 * 0.03 * 2_150.0)).abs() < 1.0e-9);
        // Its bases: a lifted column's own, a capped one's twice its parcels' depth under its lowest top.
        let form = lowest_bases(&floor[..2], &column[..2], &[0.0, 1.0], true);
        assert!((form[0] - 308.0).abs() < 1.0e-9);
        let lowest_top = 1_850.0 - 4.6 * 0.03 * 2_150.0;
        assert!((form[1] - (lowest_top - 2.0 * (1_450.0 + 92.0))).abs() < 1.0e-9);
    }

    /// ★ THE COLUMNS' RANGE over the eye's cap (rulings B161, B162): a high texel under the cap counts, one beyond it does not;
    /// with no column takram's 1 450 m over the floor, with one the bases' and the tops' reach; with no floor, takram's column.
    #[test]
    fn the_floor_range_reads_the_cap() {
        let foot = DVec3::X;
        assert_eq!(
            floor_range(&[], &[], foot, 0.05),
            (
                f64::from(SHADOW_BOTTOM_HEIGHT),
                f64::from(SHADOW_TOP_HEIGHT)
            )
        );
        let mut floor = vec![750.0f32; CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS];
        // Under the foot (latitude 0, longitude 0): the equator's row, the first column; far off: the antipode's.
        let under = CLOUD_FLOOR_ROWS / 2 * CLOUD_FLOOR_COLUMNS;
        floor[under] = 3_000.0;
        floor[under + CLOUD_FLOOR_COLUMNS / 2] = 9_000.0;
        floor[under + CLOUD_FLOOR_COLUMNS - 1] = 400.0;
        assert_eq!(floor_range(&floor, &[], foot, 0.05), (400.0, 4_450.0));
        let mut column = vec![[0.0f32, 200.0, 0.0, 500.0]; CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS];
        column[under] = [50.0, 1_000.0, 100.0, 600.0];
        let (lo, hi) = floor_range(&floor, &column, foot, 0.05);
        assert_eq!(
            (lo, hi),
            (400.0, 3_000.0 + 1_000.0 + PARCEL_DEVIATE_REACH * 100.0)
        );
        column[under + CLOUD_FLOOR_COLUMNS - 1] = [100.0, 200.0, 0.0, 500.0];
        assert_eq!(
            floor_range(&floor, &column, foot, 0.05).0,
            400.0 - PARCEL_DEVIATE_REACH * 100.0
        );
    }

    /// ★ THE COLUMN OVER THE FLOOR'S TEXELS (ruling B162): one cell's bases' spread everywhere reads that spread, the
    /// condensation level beside it; the depth takram's (the interim).
    #[test]
    fn the_column_reads_its_cells() {
        let column = cloud_column(2, &[[40.0, 300.0, 90.0]; 8], &[600.0; 8]);
        assert_eq!(column.len(), CLOUD_FLOOR_ROWS * CLOUD_FLOOR_COLUMNS);
        // (The depth takram's and no tops' spread: the interim.)
        assert!(column.iter().all(|c| *c == [40.0, 1450.0, 0.0, 600.0]));
    }

    /// ★ THE LAND'S SHARE (ruling B157): a world whose north is land and south is sea reads land in its northern cells and sea
    /// in its southern ones, from the coast counts alone.
    #[test]
    fn the_land_share_follows_the_coast() {
        let edge = 16u32;
        let nodes = 6 * edge * edge;
        let mut mask = vec![0u8; vd_terrain::artifact::coast_bytes(nodes as usize)];
        for face in Face::ALL {
            for j in 0..edge {
                for i in 0..edge {
                    let n = vd_seed::bend::direction(
                        face,
                        vd_seed::ladder::face_param(i as i32, edge),
                        vd_seed::ladder::face_param(j as i32, edge),
                    );
                    let node = (u32::from(face.index()) * edge + j) * edge + i;
                    // The south is the sea (word 1), the north land (word 0).
                    if n[2] < 0.0 {
                        mask[node as usize / 4] |= 1 << (2 * (node % 4));
                    }
                }
            }
        }
        let counts = CoastCounts::of(&mask, edge);
        let rows = 4;
        let land = land_shares(&counts, edge, rows);
        assert_eq!(land.len(), (rows * 2 * rows) as usize);
        let row = |r: u32| &land[(r * 2 * rows) as usize..((r + 1) * 2 * rows) as usize];
        assert!(row(0).iter().all(|&l| l == 0.0), "{land:?}");
        assert!(row(3).iter().all(|&l| l == 1.0), "{land:?}");
        assert!(row(1).iter().all(|&l| l < 0.25), "{land:?}");
        assert!(row(2).iter().all(|&l| l > 0.75), "{land:?}");
    }
}
