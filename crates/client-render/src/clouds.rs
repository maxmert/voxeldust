//! ★ THE CLOUDS (rulings B131, B132; `docs/investigation/2026-10-26/clouds_first_slices.md`) — TAKRAM'S THREE-CLOUDS PORTED
//! (`takram-design-engineering/three-geospatial` `packages/clouds`, MIT, © 2024 Shota Matsuda; THIRD_PARTY_NOTICES.md), step
//! K2 behind `VD_CLOUDS=1`: their four procedural textures built once on the card (`clouds_noise.wgsl`), their march along
//! each texel's unjittered ray at half the display (`clouds_march.wgsl`), complete every frame, laid over the display
//! picture after the reconstruction and the points pass, before bloom, as their effect lays it (`clouds_composite.wgsl`).
//! Their three.js passes become this one node; their atmosphere's calls read the vendored air's tables.
//!
//! The weather and the volumes stand on the planet: the march reads the planet's turn from the terrain's drawn placement of
//! the sky's realm ([`CloudFrame`]). Their temporal resolve (K4, `clouds_resolve.wgsl`); their Beer shadow map (K3,
//! `clouds_shadow.wgsl`), marched before the main pass so the sun's light on the ground and the sea reads it (the vendored
//! `bevy_pbr::atmosphere::cloud_shadow`, its twelfth change) and the march reads it past its short march toward the sun. The
//! view from orbit and the planet's planes for the weather (K5, `clouds_sky.wgsl`, `clouds_media.wgsl`). Not yet: the
//! planet's climate as the weather (C1).
//!
//! **Example.** `VD_CLOUDS=1` at the walker's stand: takram's default sky — cumulus at 750–2 200 m in fields some kilometres
//! across, a thin high layer at 7.5 km — over the planet, lit by the sun through the air's own tables.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::core_pipeline::FullscreenShader;
use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::prepass::ViewPrepassTextures;
use bevy::ecs::query::QueryItem;
use bevy::image::BevyDefault as _;
use bevy::math::{DQuat, DVec3};
use bevy::pbr::cloud_shadow::{CloudShadowUniform, ViewCloudShadow};
use bevy::pbr::resources::{AtmosphereSampler, AtmosphereTextures, GpuAtmosphere};
use bevy::pbr::{
    ExtractedAtmosphere, ExtractedDirectionalLight, GpuAtmosphereSettings, GpuLights,
    GpuScatteringMedium, LightMeta, ScatteringMediumSampler, ViewLightsUniformOffset,
};
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::{ComponentUniforms, DynamicUniformIndex};
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_graph::{
    NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
};
use bevy::render::render_resource::binding_types::{
    sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, texture_2d_array,
    texture_3d, texture_depth_2d, texture_storage_2d, texture_storage_2d_array, texture_storage_3d,
    uniform_buffer,
};
use bevy::render::render_resource::{
    AddressMode, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    BlendComponent, BlendFactor, BlendOperation, BlendState, Buffer, BufferInitDescriptor,
    BufferUsages, CachedComputePipelineId, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, FilterMode, FragmentState,
    PipelineCache, RenderPassDescriptor, RenderPipelineDescriptor, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages, ShaderType, SpecializedRenderPipeline,
    SpecializedRenderPipelines, StorageTextureAccess, Texture, TextureDataOrder, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension, UniformBuffer, VertexState,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy::render::texture::{CachedTexture, TextureCache};
use bevy::render::view::{ExtractedView, ViewTarget, ViewUniformOffset, ViewUniforms};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};
use vd_client::season::{season_cover, season_step, season_wind};
use vd_seed::bend::Face;
use vd_terrain::artifact::CoastCounts;

/// ★ THE BENCH'S DEBUG VIEW (`VD_CLOUDS_DEBUG=n`): one term of the march drawn as grey (1 the shadow map's optical depth
/// at the first cloud, 2 the march's toward the sun, 3 the far field's weight, 4 its cover, 5 the weather's level, 6 the
/// march's opacity, 7 its luminance, 8 the extinction); 9 the picture with the near march alone, 10 the picture with no
/// cloud and their shadows kept, 11 the picture with every shadow cascade marched every frame (the map's whole cost), 12 the
/// picture with the field standing still (no drift), 13 the ground coloured by the clouds' optical depth along the beam over it
/// (blue under 2, cyan to 5, green to 10, yellow to 20, orange to 50, red past); read once at start.
static CLOUDS_DEBUG: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
    std::env::var("VD_CLOUDS_DEBUG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
});

/// The clouds' switch (`VD_CLOUDS=1`), off by default until the owner's look.
const CLOUDS_ENV: &str = "VD_CLOUDS";

/// ★ THE CLIMATE'S COVER SWITCH (ruling B134): takram's one coverage is the interim under `VD_CLOUDS=1` until the cloud
/// layer's humidity lands; `VD_CLOUDS_CLIMATE_COVER=1` draws the climate's cover (C1) instead.
const CLIMATE_COVER_ENV: &str = "VD_CLOUDS_CLIMATE_COVER";

/// The shader defs of the passes that read the cover (`TAKRAM_COVER` unless [`CLIMATE_COVER_ENV`]; `HIGH_TAKRAM`, the high
/// layer at takram's one coverage, under the bench's `VD_CLOUDS_HIGH_TAKRAM=1`).
fn cover_defs() -> Vec<bevy::shader::ShaderDefVal> {
    let mut defs: Vec<bevy::shader::ShaderDefVal> = Vec::new();
    if !std::env::var(CLIMATE_COVER_ENV).is_ok_and(|v| v.trim() == "1") {
        defs.push("TAKRAM_COVER".into());
    }
    if std::env::var("VD_CLOUDS_HIGH_TAKRAM").is_ok_and(|v| v.trim() == "1") {
        defs.push("HIGH_TAKRAM".into());
    }
    if std::env::var("VD_CLOUDS_NO_FOLD").is_ok_and(|v| v.trim() == "1") {
        defs.push("NO_FOLD".into());
    }
    defs
}

/// ★ THE CLOUDS IN THE SKY'S LIGHT's switch (ruling B157): on, unless the bench's `VD_CLOUDS_SKY_LIGHT=0`.
fn sky_light_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_CLOUDS_SKY_LIGHT").is_ok_and(|v| v.trim() == "0"))
}

/// Whether the clouds are drawn ([`CLOUDS_ENV`]).
#[must_use]
pub(crate) fn clouds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var(CLOUDS_ENV).is_ok_and(|v| v.trim() == "1"))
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
/// ★ THE SKY TABLE (`clouds_sky.wgsl`): the sun's elevation's sine from −1 to 1 across, nine heights from the sea's sphere to
/// 8 km down (a level surface's irradiance).
const SKY_TABLE_WIDTH: u32 = 128;
const SKY_TABLE_HEIGHTS: u32 = 9;
/// ★ THE COVERAGE TABLE (`clouds_cover.wgsl`): the covers from nought to one across, the weather's levels down, the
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
/// The cloud shell's top (`clouds_media.wgsl`'s `MAX_HEIGHT`): the last cascade reaches the horizon over it.
const CLOUD_TOP_M: f64 = 8000.0;
/// ★ THE SUN'S TOLERANCE: the map is marched again when the sun has moved enough to shift a cloud's shadow on the ground by
/// an eighth of the nearest cascade's texel (a shadow at the layers' top moves `top · Δ / sin² e` for a turn `Δ` of the sun at
/// elevation `e`); the elevation's sine is held at least this (a sun at the horizon casts no shadow worth a re-march).
const SHADOW_SUN_TEXELS: f64 = 0.125;
const SHADOW_LOW_SUN_SIN: f64 = 0.05;
/// ★ THE DRIFT'S TOLERANCE FOR THE SHADOWS (ruling B153): a cascade is marched again when the fastest wind has carried the
/// clouds an eighth of its texel since its own march (the sun's rule, [`SHADOW_SUN_TEXELS`], for the clouds' motion).
const SHADOW_DRIFT_TEXELS: f64 = 0.125;

/// ★ THE COVER MAP (ruling B153; `clouds_cover_map.wgsl`): a square of half floats a side over the eye's visible cap — from
/// the ground a texel of 0.6 km, a twentieth of the parent field's finest cells.
const COVER_MAP_SIZE: u32 = 1024;
/// It is baked again when the eye's foot has moved an eighth of its texel, its reach has changed step, the fastest wind has
/// carried the cover a texel since the bake (the readers follow the wind in between), a storm has moved an eighth of a
/// texel, or the climate's record changed.
const COVER_MAP_EYE_TEXELS: f64 = 0.125;
const COVER_MAP_DRIFT_TEXELS: f64 = 1.0;

/// ★ THE EDDIES' TURNOVER (ruling B153): an eddy of size `l` turns over in `l / δu(l)`, its speed `δu(l) = U·(l/L)^H` — the
/// parent field's own exponent (H = 1/3, Kolmogorov's: the same law that sets the field's spectrum sets its eddies'
/// speeds), the size law's break `L` turning over at the body's mean wind `U` (the largest eddies at the mean flow's own
/// speed; named). The home planet's 6 m/s: the break turns over in three days, the parent's 12.5 km cells in three hours, a
/// cumulus's 3.3 km shape in an hour, its 170 m detail in ten minutes.
const DRIFT_PARENT_H: f64 = 1.0 / 3.0;
const DRIFT_BREAK_M: f64 = 1.5e6;
/// The parent's octaves the drift states (the media's `PARENT_MAX_OCTAVES`).
const DRIFT_PARENT_OCTAVES: usize = 16;
/// The tile's sizes (the media's): the weather tile repeats every hundredth of a face's quarter turn and holds eight cells, the
/// shape and the detail noise repeat every `1/repeat` metres.
const DRIFT_WEATHER_REPEAT: f64 = 100.0;
const DRIFT_TILE_CELLS: f64 = 8.0;
const DRIFT_SHAPE_M: f64 = 1.0 / 3.0e-4;
const DRIFT_DETAIL_M: f64 = 1.0 / 6.0e-3;

/// The turnover of an eddy `size_m` across under a mean wind `wind_ms`, seconds ([`DRIFT_PARENT_H`]).
fn turnover_s(size_m: f64, wind_ms: f64) -> f64 {
    DRIFT_BREAK_M / wind_ms * (size_m / DRIFT_BREAK_M).powf(1.0 - DRIFT_PARENT_H)
}

/// The drift's statement on the card: `CloudsDrift` in `clouds_media.wgsl`.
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

/// ★ THE DRIFT AT `seconds` (ruling B153) on a body of `radius_m` under a mean wind `wind_ms`; the field standing still (one
/// draw of each, the parent's octaves at their still offsets) with no time or no wind.
fn drift_now(seconds: Option<f64>, wind_ms: f64, radius_m: f64) -> CloudsDrift {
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
    };
    let Some(seconds) = seconds.filter(|_| wind_ms > 0.0) else {
        return drift;
    };
    for (k, pair) in drift.parent.iter_mut().enumerate() {
        let size = DRIFT_BREAK_M / 2f64.powi(k as i32);
        *pair = drift_pair(seconds, turnover_s(size, wind_ms), 0, k as u64, 1000.0);
    }
    let cells = std::f64::consts::FRAC_PI_2 * radius_m / DRIFT_WEATHER_REPEAT / DRIFT_TILE_CELLS;
    let tile = std::f64::consts::FRAC_PI_2 * radius_m / DRIFT_WEATHER_REPEAT;
    drift.weather = drift_pair(seconds, turnover_s(cells, wind_ms), 1, 0, tile);
    drift.shape = drift_pair(
        seconds,
        turnover_s(DRIFT_SHAPE_M, wind_ms),
        2,
        0,
        DRIFT_SHAPE_M,
    );
    drift.detail = drift_pair(
        seconds,
        turnover_s(DRIFT_DETAIL_M, wind_ms),
        3,
        0,
        DRIFT_DETAIL_M,
    );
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
/// ★ THE DROPLETS (a NAMED Earth calibration, B41 item 2: a body's own aerosol sources owed): the mean number per m³ in the
/// cleanest and the most polluted stratocumulus of ACE-2 (Pawlowska & Brenguier 2000, Tellus B 52: 55 and 244 cm⁻³), over
/// the sea and over land; and the spectrum's `k = r_v³/r_e³` (Martin, Johnson & Spice 1994: 0.80 maritime, 0.67
/// continental).
const DROPLETS_SEA_M3: f64 = 55.0e6;
const DROPLETS_LAND_M3: f64 = 244.0e6;
const DROPLETS_K_SEA: f64 = 0.80;
const DROPLETS_K_LAND: f64 = 0.67;
/// The water layers' bases and tops over the sea's sphere, metres (`clouds_media.wgsl`'s takram heights, the low and the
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

/// ★ THE CLOUDS' WATER, the statement: `CloudWater` in `clouds_media.wgsl`.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct CloudWater {
    /// Each water layer's condensation rate, kg/m³ of liquid water per metre over its base (x the low layer, y the middle).
    condensation: Vec4,
    /// The droplets' number a m³ (x over the sea, y over land) and their spectrum's `k` (z the sea's, w the land's).
    droplets: Vec4,
    /// x: the droplets' asymmetry, the slab law's `g` (the phase's mean cosine at the low layer's middle over the sea).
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
            light: Vec4::new(droplet_asymmetry(d_um) as f32, 0.0, 0.0, 0.0),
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
fn land_shares(counts: &CoastCounts, edge: u32, rows: u32) -> Vec<f32> {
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

/// ★ THE COVER MAP'S STATEMENT: `CoverMap` in `clouds_media.wgsl`.
#[derive(ShaderType, Clone, Copy, Default, Debug, PartialEq)]
struct CoverMapUniform {
    centre: Vec4,
    east: Vec4,
    north: Vec4,
    /// The cap's angular radius, the seconds since the bake, one once baked, the body's radius.
    reach: Vec4,
}

/// What a view's cover map was last baked for: its centre (the eye's foot, a unit vector in the planet's frame), its reach
/// (radians), the second, the storms and the climate's record.
#[derive(Clone, Debug, PartialEq)]
struct CoverBake {
    centre: DVec3,
    reach: f64,
    seconds: f64,
    storms: Vec<GpuStorm>,
    record: Option<CoverKey>,
}

/// The land shares' identity: their climate record's and their coast counts' addresses.
type LandKey = (usize, usize);

/// The climate texture's identity: its record's and its land shares' addresses and the season's step ([`season_step`]; `None`
/// the year's mean).
type CoverKey = (usize, usize, Option<i64>);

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
    /// ★ THE LAND'S SHARE of each climate cell (ruling B157), for the record and the coast counts it was folded from (their
    /// addresses); `None` before both are here.
    land: Option<(LandKey, Arc<Vec<f32>>)>,
}

/// ★ ONE STORM SYSTEM ON THE CARD (`Storm` in `clouds_media.wgsl`): its centre's unit direction in the planet's frame, its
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
        embedded_asset!(app, "clouds_noise.wgsl");
        embedded_asset!(app, "clouds_march.wgsl");
        embedded_asset!(app, "clouds_composite.wgsl");
        embedded_asset!(app, "clouds_resolve.wgsl");
        embedded_asset!(app, "clouds_shadow.wgsl");
        embedded_asset!(app, "clouds_sky.wgsl");
        embedded_asset!(app, "clouds_cover.wgsl");
        embedded_asset!(app, "clouds_cover_map.wgsl");
        bevy::shader::load_shader_library!(app, "clouds_media.wgsl");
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
            .add_render_graph_node::<ViewNodeRunner<CloudShadowNode>>(Core3d, CloudShadowLabel)
            .add_render_graph_edges(
                Core3d,
                (
                    Node3d::EndPrepasses,
                    CloudShadowLabel,
                    Node3d::StartMainPass,
                ),
            )
            .add_render_graph_node::<ViewNodeRunner<CloudsNode>>(Core3d, CloudsLabel)
            .add_render_graph_edges(
                Core3d,
                (crate::points::PointsLabel, CloudsLabel, Node3d::Bloom),
            );
    }

    // ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): after the air draws its sky-light cube and its tables and the clouds'
    // cover map is baked, before the engine filters the cube — placed once the air's and the generator's nodes stand (their
    // plugins add them as they finish).
    fn finish(&self, app: &mut App) {
        if !clouds_on() {
            return;
        }
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_render_graph_node::<ViewNodeRunner<CloudsSkyLightNode>>(
                Core3d,
                CloudsSkyLightLabel,
            )
            .add_render_graph_edges(
                Core3d,
                (
                    bevy::pbr::AtmosphereNode::Environment,
                    CloudsSkyLightLabel,
                    bevy::pbr::generate::GeneratorNode::Downsampling,
                ),
            )
            .add_render_graph_edges(
                Core3d,
                (bevy::pbr::AtmosphereNode::RenderLuts, CloudsSkyLightLabel),
            )
            .add_render_graph_edges(Core3d, (CloudShadowLabel, CloudsSkyLightLabel));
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
    frame.sun_disk = terrain.sun_disk;
    frame.seconds = terrain.cloud_seconds;
    // ★ THE SEASON (ruling B155): the terrain's reading this frame (`terrain::read_season`).
    frame.season = terrain.season;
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

/// The march's uniform: `Clouds` in `clouds_march.wgsl`.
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
}

/// The resolve's uniform: `Resolve` in `clouds_resolve.wgsl` (takram's `temporalAlpha` 0.1).
#[derive(ShaderType, Clone, Copy, Default)]
struct ResolveUniform {
    has_history: u32,
    temporal_alpha: f32,
}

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
        let levels = if volume { 1 } else { size.ilog2() + 1 };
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
    /// The weather's values counted (`clouds_cover.wgsl`) and the coverage that draws each cover at each level.
    cover_histogram: Buffer,
    coverage_lut: TextureView,
    _coverage_lut: Texture,
    /// ★ THE STORM'S CLOUD (WP3, `storm_composite`): the composite's clear-sky ratio over its background, halved into a
    /// byte (the ratio lies under two), on the composite's own 41 × 41 grid.
    storm_table: TextureView,
    _storm_table: Texture,
    /// ★ THE SHAPE'S EXPECTED VALUE (C5, `clouds_cover.wgsl`'s `shape_mean`): across the weather's density, a layer a channel.
    shape_mean: TextureView,
    _shape_mean: Texture,
    /// ★ THE VISIBLE COVER's counts and THE SHARE that draws a cover (C5, `clouds_cover.wgsl`'s `cover_visible`, `cover_share`).
    visible_counts: Buffer,
    cover_share: TextureView,
    _cover_share: Texture,
    /// ★ THE FAR PROFILE (C5): the near field's mean extinction by height for each visible cover, and its sums.
    profile_sums: Buffer,
    far_profile: TextureView,
    _far_profile: Texture,
    /// ★ THE PARENT FIELD (C5, `clouds_cover.wgsl`'s `parent_sample`, `parent_table`): its samples, the body's radius, the
    /// threshold table, and the radius (its bits) the table is wanted for and was built for — built again for each body.
    parent_samples: Buffer,
    parent_body: Buffer,
    parent_table: TextureView,
    _parent_table: Texture,
    parent_want: AtomicU32,
    parent_built: AtomicU32,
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
    march: CachedComputePipelineId,
    resolve: CachedComputePipelineId,
    shadow: CachedComputePipelineId,
    sky: CachedComputePipelineId,
    cover_histogram: CachedComputePipelineId,
    cover_lut: CachedComputePipelineId,
    shape_mean: CachedComputePipelineId,
    visible_layout: BindGroupLayoutDescriptor,
    cover_visible: CachedComputePipelineId,
    cover_share: CachedComputePipelineId,
    parent_layout: BindGroupLayoutDescriptor,
    parent_sample: CachedComputePipelineId,
    parent_table: CachedComputePipelineId,
    cover_map_layout: BindGroupLayoutDescriptor,
    cover_map: CachedComputePipelineId,
    /// ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): the march's bindings and the air's sky-light cube, read and written.
    sky_light_layout: BindGroupLayoutDescriptor,
    sky_light: CachedComputePipelineId,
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
                texture_2d(TextureSampleType::Float { filterable: false }),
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
            (54, uniform_buffer::<CloudsDrift>(false)),
            (56, uniform_buffer::<CloudWater>(false)),
        ),
    ));
    let march_layout = BindGroupLayoutDescriptor::new("vd_clouds_march_layout", &march_entries);
    // ★ THE SKY-LIGHT PASS (ruling B157): the march's bindings, the air's sky-view table and the cube (written only).
    let mut sky_light_entries = march_entries.clone();
    sky_light_entries.extend_from_slice(&BindGroupLayoutEntries::with_indices(
        ShaderStages::COMPUTE,
        (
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
    let sky_light = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_sky_light".into()),
        layout: vec![sky_light_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_march.wgsl"),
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
                    texture_2d(TextureSampleType::Float { filterable: false }),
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
                (54, uniform_buffer::<CloudsDrift>(false)),
                (56, uniform_buffer::<CloudWater>(false)),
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
            ),
        ),
    );
    let noise_shader = load_embedded_asset!(assets.as_ref(), "clouds_noise.wgsl");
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
    let march = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_march".into()),
        layout: vec![march_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_march.wgsl"),
        entry_point: Some("march".into()),
        ..default()
    });
    let resolve = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_resolve".into()),
        layout: vec![resolve_layout.clone()],
        shader: load_embedded_asset!(assets.as_ref(), "clouds_resolve.wgsl"),
        entry_point: Some("resolve_clouds".into()),
        ..default()
    });
    let shadow = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_shadow".into()),
        layout: vec![shadow_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_shadow.wgsl"),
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
            ),
        ),
    );
    let cover_shader = load_embedded_asset!(assets.as_ref(), "clouds_cover.wgsl");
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
    // ★ THE VISIBLE COVER (C5): the full near medium's bindings at the media module's numbers, the counts and the share table.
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
            ),
        ),
    );
    let cover_map = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("vd_clouds_cover_map".into()),
        layout: vec![cover_map_layout.clone()],
        shader_defs: cover_defs(),
        shader: load_embedded_asset!(assets.as_ref(), "clouds_cover_map.wgsl"),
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
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let cover_visible = visible_pass("cover_visible");
    let cover_share = visible_pass("cover_share");
    // ★ Each table twice (ruling B157): over the sea's droplets, then over land's.
    let visible_counts = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_visible_counts"),
        contents: &vec![0u8; (SURFACES * VISIBLE_STEPS * 2 * 4) as usize],
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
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
            width: COVER_SHARE_STEPS,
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
    let cover_share_table = device.create_texture(&TextureDescriptor {
        label: Some("vd_clouds_cover_share"),
        size: Extent3d {
            width: COVER_SHARE_STEPS,
            height: SURFACES,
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
    let cover_counts = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("vd_clouds_cover_histogram"),
        contents: &vec![0u8; (weather_levels * 3 * COVER_BINS * 4) as usize],
        usage: BufferUsages::STORAGE,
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
        shader: load_embedded_asset!(assets.as_ref(), "clouds_sky.wgsl"),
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
        mipmap_filter: FilterMode::Linear,
        ..default()
    });
    let march_sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("vd_clouds_march_sampler"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    commands.insert_resource(CloudCover::of(&device, &queue, None, None, None));
    commands.insert_resource(CloudStorms::of(&device, &[]));
    commands.insert_resource(CloudsPipeline {
        out3d_layout,
        out2d_layout,
        downsample_layout,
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
        march,
        resolve,
        shadow,
        sky,
        cover_histogram,
        cover_lut,
        shape_mean,
        visible_layout,
        cover_visible,
        cover_share,
        parent_layout,
        parent_sample,
        parent_table,
        cover_map_layout,
        cover_map,
        sky_light_layout,
        sky_light,
        composite_shader: load_embedded_asset!(assets.as_ref(), "clouds_composite.wgsl"),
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
            storm_table: storm_table.create_view(&TextureViewDescriptor::default()),
            _storm_table: storm_table,
            shape_mean: shape_mean_table.create_view(&TextureViewDescriptor::default()),
            _shape_mean: shape_mean_table,
            visible_counts,
            cover_share: cover_share_table.create_view(&TextureViewDescriptor::default()),
            _cover_share: cover_share_table,
            profile_sums,
            far_profile: far_profile.create_view(&TextureViewDescriptor::default()),
            _far_profile: far_profile,
            parent_samples,
            parent_body,
            parent_table: parent_texture.create_view(&TextureViewDescriptor::default()),
            _parent_table: parent_texture,
            parent_want: AtomicU32::new(0),
            parent_built: AtomicU32::new(0),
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
    type Key = bool;

    fn specialize(&self, hdr: Self::Key) -> RenderPipelineDescriptor {
        let format = if hdr {
            ViewTarget::TEXTURE_FORMAT_HDR
        } else {
            TextureFormat::bevy_default()
        };
        RenderPipelineDescriptor {
            label: Some("vd_clouds_composite".into()),
            layout: vec![self.composite_layout.clone()],
            vertex: self.fullscreen.clone(),
            fragment: Some(FragmentState {
                shader: self.composite_shader.clone(),
                shader_defs: Vec::new(),
                entry_point: Some("composite".into()),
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

/// ★ THE PENUMBRA (ruling B153), metres: a star's disc `disc_rad` across (its angular diameter) blurs a cloud's shadow edge
/// over the light's path from the shadowing layers' bottom to the sea's level under a sun `sin_e` over the horizon (held at
/// least [`SHADOW_LOW_SUN_SIN`]).
fn shadow_penumbra(disc_rad: f64, sin_e: f64) -> f64 {
    disc_rad * f64::from(SHADOW_BOTTOM_HEIGHT) / sin_e.max(SHADOW_LOW_SUN_SIN)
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
        }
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
    /// `facing`.
    fn statement(&self, facing: DQuat, bottom_radius: f32) -> CloudShadowUniform {
        let mut uniform = CloudShadowUniform {
            right: (facing * self.right).as_vec3().extend(0.0),
            up: (facing * self.up).as_vec3().extend(0.0),
            sun: (facing * self.sun).as_vec3().extend(0.0),
            planet_from_render: Mat4::from_quat(facing.inverse().as_quat()),
            bottom_radius,
            top_height: SHADOW_TOP_HEIGHT,
            bottom_height: SHADOW_BOTTOM_HEIGHT,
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
            Some(m) if m.sun == self.sun => (0..SHADOW_CASCADES as usize)
                .filter(|&i| m.keys[i] != self.keys[i] || m.splits[i] != self.splits[i])
                .fold(0, |mask, i| mask | 1 << i),
            _ => (1 << SHADOW_CASCADES) - 1,
        }
    }
}

/// The sun the map is marched for this frame: the one it holds while today's lies within the tolerance
/// ([`SHADOW_SUN_TEXELS`] of the map's own nearest texel), else today's. `eye` planet-centred, every vector in the planet's
/// frame.
fn shadow_sun(marched: Option<&ShadowGeometry>, sun: DVec3, eye: DVec3) -> DVec3 {
    let sun = sun.normalize();
    let Some(marched) = marched else {
        return sun;
    };
    let sin_e = sun.dot(eye.normalize()).max(SHADOW_LOW_SUN_SIN);
    let tolerance =
        SHADOW_SUN_TEXELS * marched.nearest_texel() * sin_e * sin_e / f64::from(SHADOW_TOP_HEIGHT);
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
    /// ★ THE VIEW'S COVER MAP (ruling B153): its texture, its statement and what it was last baked for.
    _cover_texture: Texture,
    cover_view: TextureView,
    cover_statement: UniformBuffer<CoverMapUniform>,
    cover_baked: Option<CoverBake>,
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
        let cover_texture = device.create_texture(&TextureDescriptor {
            label: Some("vd_clouds_cover_map"),
            size: Extent3d {
                width: COVER_MAP_SIZE,
                height: COVER_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let cover_view = cover_texture.create_view(&TextureViewDescriptor::default());
        ShadowMap {
            _texture: texture,
            view,
            marched: None,
            marched_at: [f64::NEG_INFINITY; SHADOW_CASCADES as usize],
            mask: UniformBuffer::default(),
            statement: UniformBuffer::default(),
            _cover_texture: cover_texture,
            cover_view,
            cover_statement: UniformBuffer::default(),
            cover_baked: None,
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
/// ★ THE VISIBLE COVER's coverages and columns (`clouds_cover.wgsl`'s `VISIBLE_STEPS`, `VISIBLE_COLUMNS`), and the share
/// table's steps across the cover.
const VISIBLE_STEPS: u32 = 64;
const VISIBLE_COLUMNS: u32 = 4096;
const COVER_SHARE_STEPS: u32 = 64;
/// ★ THE PARENT FIELD's samples and its threshold table's steps across the mean cover (`clouds_cover.wgsl`'s
/// `PARENT_SAMPLES`, the table's width).
const PARENT_SAMPLES: u32 = 4096;
const PARENT_TABLE_STEPS: u32 = 64;
/// The far profile's heights (`clouds_cover.wgsl`'s `COLUMN_SAMPLES`).
const COLUMN_SAMPLES: u32 = 48;
/// ★ The surfaces each table is measured over (ruling B157): the sea's droplets, then land's (`clouds_cover.wgsl`'s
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
    /// The texture of `record`'s cover at the season `season` (the year's mean with none), its wind and (ruling B157) the land's
    /// share of each cell (nought where not yet folded), or the empty texel.
    fn of(
        device: &RenderDevice,
        queue: &RenderQueue,
        record: Option<&Arc<vd_terrain::sea_wind::SeaWind>>,
        season: Option<f64>,
        land: Option<&Arc<Vec<f32>>>,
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
        let (width, height, data) = match year {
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
        CloudCover {
            view: texture.create_view(&TextureViewDescriptor::default()),
            _texture: texture,
            from: held.then(|| {
                (
                    record.map_or(0, |r| Arc::as_ptr(r) as usize),
                    land.map_or(0, |l| Arc::as_ptr(l) as usize),
                    step,
                )
            }),
            mean_wind,
            max_wind,
        }
    }
}

/// Each view's march and resolve uniforms and how many frames its history holds (by its render-world entity), and the
/// frame's count.
#[derive(Resource, Default)]
struct CloudsViews {
    uniforms: std::collections::BTreeMap<Entity, UniformBuffer<CloudsUniform>>,
    resolves: std::collections::BTreeMap<Entity, (UniformBuffer<ResolveUniform>, UVec2, u32)>,
    shadow_maps: std::collections::BTreeMap<Entity, ShadowMap>,
    /// ★ THE DRIFT'S STATEMENT this frame (ruling B153), one for every view.
    drift: UniformBuffer<CloudsDrift>,
    frame: u32,
}

/// A view's textures and composite pipeline this frame: the march, the motion, the resolve this frame writes and the one it
/// reads as its history (the two alternate by the frame's parity).
#[derive(Component)]
struct CloudsView {
    march: CachedTexture,
    motion: CachedTexture,
    resolved: CachedTexture,
    history: CachedTexture,
    shadow_map: TextureView,
    /// The cascades the shadow's pass marches this frame (nought: none).
    shadow_mask: u32,
    /// ★ The view's cover map (ruling B153), and whether the shadow's pass bakes it this frame.
    cover_map: TextureView,
    bake_cover: bool,
    size: UVec2,
    composite: CachedRenderPipelineId,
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
    let record = frame.climate.as_ref();
    let land = frame.land.as_ref().map(|(_, l)| l);
    let address = record.filter(|r| r.year_cover().is_some()).map(|r| {
        (
            Arc::as_ptr(r) as usize,
            land.map_or(0, |l| Arc::as_ptr(l) as usize),
            frame.season.map(|l| season_step(l, r.seasons)),
        )
    });
    if address != cover.from {
        *cover = CloudCover::of(&device, &queue, record, frame.season, land);
        for map in state.shadow_maps.values_mut() {
            map.marched = None;
        }
        tracing::info!(
            cover = address.is_some(),
            season_deg = frame.season.map(f64::to_degrees),
            mean_wind_ms = cover.mean_wind,
            max_wind_ms = cover.max_wind,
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
    // The shadow's pass can march this frame: its pipeline and the clouds' textures are ready.
    let shadow_ready = pipeline.textures.built.load(Ordering::Relaxed)
        && cache.get_compute_pipeline(pipeline.shadow).is_some();
    state.frame = state.frame.wrapping_add(1);
    let count = state.frame;
    let write_a = count.is_multiple_of(2);
    let mut seen = std::collections::BTreeSet::new();
    for (entity, view, camera, previous, air) in &views {
        let Some(target_size) = camera.physical_target_size else {
            continue;
        };
        // ★ THE PARENT'S TABLE wanted for this body's radius (C5): the radius written once a change.
        let radius_bits = air.bottom_radius.to_bits();
        if pipeline
            .textures
            .parent_want
            .swap(radius_bits, Ordering::Relaxed)
            != radius_bits
        {
            queue.write_buffer(
                &pipeline.textures.parent_body,
                0,
                &[air.bottom_radius.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat(),
            );
        }
        let size = UVec2::new(
            target_size.x.div_ceil(MARCH_DIVISOR).max(1),
            target_size.y.div_ceil(MARCH_DIVISOR).max(1),
        );
        let march = march_texture(&mut textures, &device, "vd_clouds_march", size);
        let motion = march_texture(&mut textures, &device, "vd_clouds_motion", size);
        let a = march_texture(&mut textures, &device, "vd_clouds_resolve_a", size);
        let b = march_texture(&mut textures, &device, "vd_clouds_resolve_b", size);
        let (resolved, history) = if write_a { (a, b) } else { (b, a) };
        let projection = view.clip_from_view;
        // ★ THE DRIFT this frame (ruling B153): every view's.
        let radius = f64::from(air.bottom_radius);
        let now_s = frame.seconds.unwrap_or(0.0);
        // (The bench's view 12 holds the field still: the cover map against the field it bakes.)
        let clock = frame.seconds.filter(|_| *CLOUDS_DEBUG != 12);
        state.drift.set(drift_now(clock, cover.mean_wind, radius));
        state.drift.write_buffer(&device, &queue);
        let shadow_map = state
            .shadow_maps
            .entry(entity)
            .or_insert_with(|| ShadowMap::new(&device));
        let to_planet = facing.inverse();
        let eye = to_planet
            * (view.world_from_view.translation().as_dvec3() - air.planet_center.as_dvec3());
        // ★ THE COVER MAP (ruling B153): baked again over the eye's cap when the eye, the drift, a storm or the climate has
        // moved it on, once its pass can run; between bakes its readers follow the wind.
        let foot = eye.normalize();
        let reach = cover_map_reach(eye.length() - radius, radius);
        let texel_rad = 2.0 * reach / f64::from(COVER_MAP_SIZE);
        let cover_ready = shadow_ready
            && cache.get_compute_pipeline(pipeline.cover_map).is_some()
            && cache.get_compute_pipeline(pipeline.parent_sample).is_some()
            && cache.get_compute_pipeline(pipeline.parent_table).is_some();
        let stale = shadow_map.cover_baked.as_ref().is_none_or(|b| {
            b.reach != reach
                || b.record != cover.from
                || b.centre.angle_between(foot) > COVER_MAP_EYE_TEXELS * texel_rad
                || now_s < b.seconds
                || cover.max_wind * (now_s - b.seconds)
                    > COVER_MAP_DRIFT_TEXELS * texel_rad * radius
                || storms_moved(&b.storms, &frame.storms, radius, texel_rad * radius)
        });
        let bake_cover = stale && cover_ready;
        if bake_cover {
            shadow_map.cover_baked = Some(CoverBake {
                centre: foot,
                reach,
                seconds: now_s,
                storms: frame.storms.clone(),
                record: cover.from,
            });
        }
        let cover_statement = match &shadow_map.cover_baked {
            Some(b) => {
                let mut east = DVec3::Z.cross(b.centre);
                if east.length_squared() < 1.0e-12 {
                    east = DVec3::X.cross(b.centre);
                }
                let east = east.normalize();
                CoverMapUniform {
                    centre: b.centre.as_vec3().extend(0.0),
                    east: east.as_vec3().extend(0.0),
                    north: b.centre.cross(east).as_vec3().extend(0.0),
                    reach: Vec4::new(
                        b.reach as f32,
                        (now_s - b.seconds) as f32,
                        1.0,
                        radius as f32,
                    ),
                }
            }
            None => CoverMapUniform {
                reach: Vec4::new(reach as f32, 0.0, 0.0, radius as f32),
                ..default()
            },
        };
        shadow_map.cover_statement.set(cover_statement);
        shadow_map.cover_statement.write_buffer(&device, &queue);
        // ★ THE MAP: its geometry over this eye in the planet's frame, the cascades that moved since their last march (all
        // of them under a new sun or a new cover map; ruling B153: each by its own texel's drift since its own march), and
        // the readers' statement — no cascades without a sun.
        let (statement, shadow_mask) = match sun.zip(frame.sun_disk) {
            Some((sun, disc)) => {
                let sun = shadow_sun(shadow_map.marched.as_ref(), to_planet * sun, eye);
                let geometry = ShadowGeometry::new(eye, sun, radius, f64::from(disc));
                let drifted = (0..SHADOW_CASCADES as usize)
                    .filter(|&i| {
                        now_s < shadow_map.marched_at[i]
                            || cover.max_wind * (now_s - shadow_map.marched_at[i])
                                > SHADOW_DRIFT_TEXELS * geometry.texel(i)
                    })
                    .fold(0, |mask, i| mask | 1 << i);
                // (The bench's view 11 marches every cascade every frame: the map's whole cost.)
                let mask = if bake_cover || *CLOUDS_DEBUG == 11 {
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
                let mut statement = geometry.statement(facing, air.bottom_radius);
                statement.droplet_g = water.map_or(0.0, |w| w.light.x);
                (statement, mask)
            }
            None => (CloudShadowUniform::default(), 0),
        };
        shadow_map.statement.set(statement);
        shadow_map.statement.write_buffer(&device, &queue);
        shadow_map.mask.set(UVec4::new(shadow_mask, 0, 0, 0));
        shadow_map.mask.write_buffer(&device, &queue);
        if let Some(buffer) = shadow_map.statement.buffer() {
            commands.entity(entity).insert(ViewCloudShadow {
                texture: shadow_map.view.clone(),
                uniform: buffer.clone(),
            });
        }
        let shadow_view = shadow_map.view.clone();
        let cover_map = shadow_map.cover_view.clone();
        let uniform = state.uniforms.entry(entity).or_default();
        uniform.set(CloudsUniform {
            view_from_clip: projection.inverse(),
            world_from_view: view.world_from_view.to_matrix(),
            planet_from_render: Mat4::from_quat(turn),
            last_from_now: frame.last_from_now.unwrap_or(Mat4::IDENTITY),
            last_clip_from_world: previous.map_or(Mat4::IDENTITY, |p| p.clip_from_world),
            pixel_rad: 2.0 / (projection.y_axis.y * size.y as f32),
            frame: count,
            debug: *CLOUDS_DEBUG,
        });
        uniform.write_buffer(&device, &queue);
        // ★ A HISTORY only after a resolve at this size, with last frame's camera and the planet's step both known.
        let (resolve, last_size, resolved_frames) = state
            .resolves
            .entry(entity)
            .or_insert_with(|| (UniformBuffer::default(), UVec2::ZERO, 0));
        let continues = *last_size == size
            && *resolved_frames > 0
            && previous.is_some()
            && frame.last_from_now.is_some();
        resolve.set(ResolveUniform {
            has_history: u32::from(continues),
            temporal_alpha: TEMPORAL_ALPHA,
        });
        resolve.write_buffer(&device, &queue);
        *last_size = size;
        *resolved_frames = if continues { *resolved_frames + 1 } else { 1 };
        let composite = composites.specialize(&cache, &pipeline, view.hdr);
        once(&PREPARED, || {
            tracing::info!(
                ?size,
                ?target_size,
                hdr = view.hdr,
                "THE CLOUDS: a view's march prepared"
            );
        });
        commands.entity(entity).insert(CloudsView {
            march,
            motion,
            resolved,
            history,
            shadow_map: shadow_view,
            shadow_mask,
            cover_map,
            bake_cover,
            size,
            composite,
        });
        seen.insert(entity);
    }
    state.uniforms.retain(|entity, _| seen.contains(entity));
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
        radius_m = f32::from_bits(want),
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
        Some(histogram),
        Some(lut),
        Some(shape_mean),
    ) = (
        cache.get_compute_pipeline(pipeline.local_weather),
        cache.get_compute_pipeline(pipeline.turbulence),
        cache.get_compute_pipeline(pipeline.shape),
        cache.get_compute_pipeline(pipeline.shape_detail),
        cache.get_compute_pipeline(pipeline.downsample),
        cache.get_compute_pipeline(pipeline.cover_histogram),
        cache.get_compute_pipeline(pipeline.cover_lut),
        cache.get_compute_pipeline(pipeline.shape_mean),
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
    drop(pass);
    true
}

/// ★ THE VISIBLE COVER AND THE SHARE THAT DRAWS IT (C5), and THE FAR PROFILE, in their own pass (they read the shape's mean),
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
        return true;
    }
    let (Some(cover_visible), Some(cover_share)) = (
        cache.get_compute_pipeline(pipeline.cover_visible),
        cache.get_compute_pipeline(pipeline.cover_share),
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
            (43, textures.visible_counts.as_entire_binding()),
            (44, &textures.cover_share),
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
    pass.dispatch_workgroups(VISIBLE_COLUMNS.div_ceil(64), VISIBLE_STEPS, SURFACES);
    pass.set_pipeline(cover_share);
    pass.dispatch_workgroups(COVER_SHARE_STEPS.div_ceil(64), SURFACES, 1);
    drop(pass);
    textures.water_built.store(want, Ordering::Relaxed);
    tracing::info!(
        "THE CLOUDS: the visible cover's and the far profile's tables measured for the body's water"
    );
    true
}

/// A view's own inputs to the march's bind group: its clouds' textures, its depth, its air's tables and its medium.
struct MarchViewInputs<'a> {
    clouds_view: &'a CloudsView,
    depth: &'a TextureView,
    air: &'a AtmosphereTextures,
    medium: bevy::asset::AssetId<bevy::pbr::ScatteringMedium>,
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
        (36, storms.buffer.as_entire_binding()),
        (37, &textures.storm_table),
        (38, &textures.shape_mean),
        (39, &textures.cover_share),
        (50, &textures.parent_table),
        (47, &textures.far_profile),
    ))
    .to_vec();
    entries.extend_from_slice(&BindGroupEntries::with_indices((
        (52, &clouds_view.cover_map),
        (53, cover_map),
        (54, drift),
        (56, textures.water.as_entire_binding()),
    )));
    let layout = match cube {
        Some(cube) => {
            entries.extend_from_slice(&BindGroupEntries::with_indices((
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

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct CloudsSkyLightLabel;

/// ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): on a frame the engine draws and filters the view's sky-light cube, the
/// clouds are marched into it over the air (`clouds_march.wgsl`'s `sky_light_clouds`), between the air's drawing and the
/// filtering — so the ground's and the water's sky light hold the clouds.
#[derive(Default)]
struct CloudsSkyLightNode;

impl ViewNode for CloudsSkyLightNode {
    type ViewQuery = (
        &'static CloudsView,
        &'static ViewPrepassTextures,
        &'static ViewUniformOffset,
        &'static ViewLightsUniformOffset,
        &'static AtmosphereTextures,
        &'static DynamicUniformIndex<GpuAtmosphere>,
        &'static DynamicUniformIndex<GpuAtmosphereSettings>,
        &'static ExtractedAtmosphere,
        Option<&'static bevy::pbr::AtmosphereProbeTextures>,
        Option<&'static bevy::pbr::AtmosphereEnvironmentMap>,
    );

    fn run(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (
            clouds_view,
            prepass,
            view_offset,
            lights_offset,
            air,
            air_index,
            settings_index,
            extracted_air,
            probe,
            map,
        ): QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let view_entity = graph.view_entity();
        let (Some(probe), Some(map), true) = (probe, map, sky_light_on()) else {
            return Ok(());
        };
        if !bevy::pbr::generate::generator_runs(world, view_entity, view_entity) {
            return Ok(());
        }
        let (Some(pipeline), Some(cache)) = (
            world.get_resource::<CloudsPipeline>(),
            world.get_resource::<PipelineCache>(),
        ) else {
            return Ok(());
        };
        let Some(pass_pipeline) = cache.get_compute_pipeline(pipeline.sky_light) else {
            return Ok(());
        };
        let Some(depth) = prepass.depth_view() else {
            return Ok(());
        };
        if !build_textures(render_context, pipeline, cache)
            || !build_parent(render_context, pipeline, cache)
            || !build_visible(render_context, pipeline, cache)
        {
            return Ok(());
        }
        let device = render_context.render_device().clone();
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
            return Ok(());
        };
        let diagnostics = render_context.diagnostic_recorder();
        let mut pass =
            render_context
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
            &[
                air_index.index(),
                settings_index.index(),
                view_offset.offset,
                lights_offset.offset,
            ],
        );
        pass.dispatch_workgroups(
            map.size.x.div_ceil(MARCH_GROUP),
            map.size.y.div_ceil(MARCH_GROUP),
            6,
        );
        span.end(&mut pass);
        Ok(())
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct CloudShadowLabel;

/// ★ THE SHADOW MAP'S PASS (step K3): before the main pass, so the sun's light on the ground and the sea and the clouds'
/// march read this frame's map.
#[derive(Default)]
struct CloudShadowNode;

impl ViewNode for CloudShadowNode {
    type ViewQuery = &'static CloudsView;

    fn run(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        clouds_view: QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let (Some(pipeline), Some(cache), Some(state)) = (
            world.get_resource::<CloudsPipeline>(),
            world.get_resource::<PipelineCache>(),
            world.get_resource::<CloudsViews>(),
        ) else {
            return Ok(());
        };
        let Some(shadow) = cache.get_compute_pipeline(pipeline.shadow) else {
            return Ok(());
        };
        if !build_textures(render_context, pipeline, cache)
            || !build_parent(render_context, pipeline, cache)
            || !build_visible(render_context, pipeline, cache)
        {
            return Ok(());
        }
        let Some((Some(statement), Some(mask), Some(cover_map), Some(drift))) =
            state.shadow_maps.get(&graph.view_entity()).map(|m| {
                (
                    m.statement.binding(),
                    m.mask.binding(),
                    m.cover_statement.binding(),
                    state.drift.binding(),
                )
            })
        else {
            return Ok(());
        };
        let textures = &pipeline.textures;
        let (Some(cover), Some(storms)) = (
            world.get_resource::<CloudCover>(),
            world.get_resource::<CloudStorms>(),
        ) else {
            return Ok(());
        };
        // ★ THE COVER MAP'S BAKE (ruling B153), before the shadow's march and the clouds' march read it.
        if clouds_view.bake_cover
            && let Some(bake) = cache.get_compute_pipeline(pipeline.cover_map)
        {
            let group = render_context.render_device().create_bind_group(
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
                )),
            );
            let diagnostics = render_context.diagnostic_recorder();
            let mut pass =
                render_context
                    .command_encoder()
                    .begin_compute_pass(&ComputePassDescriptor {
                        label: Some("vd_clouds_cover_map"),
                        timestamp_writes: None,
                    });
            let span = diagnostics.pass_span(&mut pass, "vd_clouds_cover_map");
            pass.set_pipeline(bake);
            pass.set_bind_group(0, &group, &[]);
            let groups = COVER_MAP_SIZE.div_ceil(MARCH_GROUP);
            pass.dispatch_workgroups(groups, groups, 1);
            span.end(&mut pass);
        }
        if clouds_view.shadow_mask == 0 {
            return Ok(());
        }
        let group = render_context.render_device().create_bind_group(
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
                (36, storms.buffer.as_entire_binding()),
                (37, &textures.storm_table),
                (38, &textures.shape_mean),
                (39, &textures.cover_share),
                (50, &textures.parent_table),
                (52, &clouds_view.cover_map),
                (53, cover_map),
                (54, drift),
                (56, textures.water.as_entire_binding()),
            )),
        );
        let diagnostics = render_context.diagnostic_recorder();
        let mut pass =
            render_context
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
        Ok(())
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct CloudsLabel;

/// ★ THE PASS: the textures once, then the march into the view's texture, then the composite onto the display picture.
#[derive(Default)]
struct CloudsNode;

impl ViewNode for CloudsNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static CloudsView,
        &'static ViewPrepassTextures,
        &'static ViewUniformOffset,
        &'static ViewLightsUniformOffset,
        &'static AtmosphereTextures,
        &'static DynamicUniformIndex<GpuAtmosphere>,
        &'static DynamicUniformIndex<GpuAtmosphereSettings>,
        &'static ExtractedAtmosphere,
    );

    fn run(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (
            target,
            clouds_view,
            prepass,
            view_offset,
            lights_offset,
            air,
            air_index,
            settings_index,
            extracted_air,
        ): QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let (Some(pipeline), Some(cache), Some(state)) = (
            world.get_resource::<CloudsPipeline>(),
            world.get_resource::<PipelineCache>(),
            world.get_resource::<CloudsViews>(),
        ) else {
            return Ok(());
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
            return Ok(());
        };
        let Some(depth) = prepass.depth_view() else {
            tracing::warn!("THE CLOUDS: the view holds no depth prepass");
            return Ok(());
        };
        if !build_textures(render_context, pipeline, cache)
            || !build_parent(render_context, pipeline, cache)
            || !build_visible(render_context, pipeline, cache)
        {
            return Ok(());
        }
        let device = render_context.render_device().clone();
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
            graph.view_entity(),
            &MarchViewInputs {
                clouds_view,
                depth,
                air,
                medium: extracted_air.medium,
            },
            None,
        )
        else {
            return Ok(());
        };
        // ★ THE PASSES' OWN SPANS (the frame's anatomy): the march's compute pass reads `vd_clouds_march`, the composite
        // `vd_clouds_composite`.
        let diagnostics = render_context.diagnostic_recorder();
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
            let mut pass =
                render_context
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
            let mut pass =
                render_context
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
            pass.dispatch_workgroups(
                clouds_view.size.x.div_ceil(MARCH_GROUP),
                clouds_view.size.y.div_ceil(MARCH_GROUP),
                1,
            );
            span.end(&mut pass);
            once(&MARCHED, || {
                tracing::info!(size = ?clouds_view.size, "THE CLOUDS: the first march dispatched");
            });
        }
        // ★ THE RESOLVE (step K4): this frame's march over the planet-carried history.
        let Some(resolve_uniform) = state
            .resolves
            .get(&graph.view_entity())
            .and_then(|(u, _, _)| u.binding())
        else {
            return Ok(());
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
            let mut pass =
                render_context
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
        let composite_group = device.create_bind_group(
            "vd_clouds_composite_group",
            &cache.get_bind_group_layout(&pipeline.composite_layout),
            &BindGroupEntries::with_indices((
                (0, &clouds_view.resolved.default_view),
                (1, &textures.march_sampler),
            )),
        );
        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("vd_clouds_composite"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let span = diagnostics.pass_span(&mut pass, "vd_clouds_composite");
        pass.set_render_pipeline(composite);
        pass.set_bind_group(0, &composite_group, &[]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
        Ok(())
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
            let s = g.statement(facing, RADIUS as f32);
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

    /// ★ THE TURNOVER LAW: the break turns over in its size over the mean wind, a twentieth of its size in a twentieth to the
    /// two-thirds as long.
    #[test]
    fn eddies_turn_over_by_their_size() {
        assert!((turnover_s(DRIFT_BREAK_M, 6.0) - DRIFT_BREAK_M / 6.0).abs() < 1.0e-6);
        let ratio = turnover_s(DRIFT_BREAK_M / 20.0, 6.0) / turnover_s(DRIFT_BREAK_M, 6.0);
        assert!((ratio - (1.0f64 / 20.0).powf(2.0 / 3.0)).abs() < 1.0e-12);
    }

    /// ★ THE FIELD STANDS STILL with no clock or no wind: one draw of each, the parent's octaves at their still offsets.
    #[test]
    fn the_drift_stands_still_without_a_clock() {
        for d in [
            drift_now(None, 6.0, RADIUS),
            drift_now(Some(1.0e9), 0.0, RADIUS),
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
        assert_eq!(shadow_sun(Some(&held), nudged, e), held.sun);
        let moved = (sun() + DVec3::new(1.0e-2, 0.0, 0.0)).normalize();
        assert_eq!(shadow_sun(Some(&held), moved, e), moved);
        assert_eq!(shadow_sun(None, nudged, e), nudged);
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
