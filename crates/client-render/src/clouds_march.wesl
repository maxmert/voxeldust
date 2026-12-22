// ★ THE CLOUDS' MARCH (ruling B132; takram's three-clouds, MIT, © 2024 Shota Matsuda — `three-geospatial/packages/clouds/
// src/shaders/clouds.frag` and `clouds.glsl`; THIRD_PARTY_NOTICES.md): their primary march with its weather, its media, its
// march toward the sun and the ground, its multiple-scattering octaves (Wrenninge et al. 2013), its powder, its sky light
// and its energy-conserving step (Hillaire 2016), ported as written with THEIR DEFAULTS (`CloudLayers.DEFAULT`, the
// `CloudsEffect` and `qualityPresets` defaults: a low layer at 750–1 400 m, a mid layer at 1 000–2 200 m, a high thin layer at
// 7 500–8 000 m, the coverage 0.3). Their weather stands on the cube-sphere's relaxed coordinates in the PLANET'S frame, 100
// tiles a face; their shape and detail volumes on the planet's metres.
//
// What differs, and why (each its step, `docs/investigation/2026-10-26/clouds_first_slices.md`): the sun's and the sky's
// light read the vendored air's tables (theirs reads Bruneton's precomputed atmosphere) — the sun through the transmittance
// table at each sample, the sky's scalar irradiance integrated from the sky-view table over the upper half at the eye; the air
// in front of a cloud from the transmittance table and the sky-view table (theirs: Bruneton's sky radiance to a point); the
// light shafts and their haze not yet (our air draws its own haze); the Beer shadow map read past the short march toward the
// sun (K3, `clouds_shadow.wesl`, read by `bevy_pbr::atmosphere::cloud_shadow`); every texel marched each frame
// (their temporal antialiasing mode, not their 4 × 4 upscale — sixteen frames of latency would ghost at a flight's speed),
// the jitter the interleaved gradient noise of the texel moved each frame (their spatio-temporal blue noise), each texel's
// front depth and its motion written for `clouds_resolve.wesl`; no screen derivatives in a compute stage, so the weather's
// level comes from the texel's footprint at the ray's start.

import bevy_pbr::atmosphere::bindings::{atmosphere, settings, view, lights, atmosphere_lut_sampler};
import bevy_pbr::atmosphere::types::CloudShadow;
import bevy_pbr::atmosphere::cloud_shadow::{cloud_shadow_column, cloud_shadow_cloud, cloud_slab_reflectance, cloud_diffuse_transmittance};
import bevy_pbr::atmosphere::functions::{get_eye_position, get_view_position, sample_transmittance_lut, raymarch_atmosphere, RAY_TO_SURFACE, sample_sky_view_lut, direction_world_to_atmosphere};
import bevy_pbr::atmosphere::bruneton_functions::ray_intersects_ground;
import bevy_pbr::render::utils::sample_cube_dir;
import vd_client_render::rain_law::{rain_lambda, snow_lambda, drop_speed, flake_speed, DROP_LEAST_MM, FLAKE_LEAST_MM};

import vd_client_render::clouds_media::{MIN_HEIGHT, MAX_HEIGHT, MIN_LAYER_HEIGHTS, MAX_LAYER_HEIGHTS, MIN_INTERVAL_HEIGHTS, MAX_INTERVAL_HEIGHTS, LOCAL_WEATHER_REPEAT, SHAPE_REPEAT, WEATHER_SIZE, remap_clamped, here_of, here_land, place_at, inside_layer_intervals, sample_weather, sample_media, layer_coverage_at, layer_coverage_of, local_cover, local_cover_at, here_with, interval_heights, cloud_floor_at, cloud_column_at, layers_of, layers_reach, takram_height, far_scales, layer_fractions, far_mean_extinction, far_in_cloud_depths, cover_chi, cloud_adiabatic_at, form_readings, form_reach, form_least_depth, form_far_depth, cloud_capped_at, media_own_column, media_own_above, media_own_below, shape_far_weight, remap_clamped4, WeatherSample, MediaSample, land_share, adiabatic_water, water, rain_at, rain_mapped, Rain, map_uv, cover_map, cover_map_tex, snow_share, cloud_air_tex, full_bilinear, floor_uv, cover_sampler, fresh_snow_over, bench_input};

struct Clouds {
    // The camera's UNJITTERED projection's inverse and its rotation and place (render space): the rays.
    view_from_clip: mat4x4<f32>,
    world_from_view: mat4x4<f32>,
    // The planet's frame from render space (a turn): the weather and the volumes stand on the planet.
    planet_from_render: mat4x4<f32>,
    // Last frame's render space from this frame's, for a point that stands on the planet (the planet's step between its two
    // drawn placements), and last frame's unjittered clip from its world: a cloud's motion on the screen.
    last_from_now: mat4x4<f32>,
    last_clip_from_world: mat4x4<f32>,
    // One texel of the march, radians.
    pixel_rad: f32,
    // The frame's count.
    frame: u32,
    // The bench's debug view (nought for the picture).
    debug: u32,
    // ★ THE CLOUDS' SHELL over the eye's cap (ruling B161): its bottom and top over the sea's level — the lowest floor's low
    // base and the highest floor's middle top (at least takram's 8 km).
    shell: vec2<f32>,
    // ★ THE FLASH IN THE CLOUDS (the night's whiteout cure): xyz the flash point in render space, w one while a flash lives.
    flash: vec4<f32>,
}

@group(0) @binding(20) var<uniform> clouds: Clouds;
@group(0) @binding(23) var scene_depth: texture_depth_2d;
@group(0) @binding(24) var march_out: texture_storage_2d<rgba16float, write>;
// Each texel's front depth (x, metres) and its motion on the screen since the frame before (y, z: this uv less last frame's).
@group(0) @binding(28) var motion_out: texture_storage_2d<rgba16float, write>;
// ★ THE FLASH'S FACTOR (the night's whiteout cure, `clouds.rs`'s `FLASH_FACTOR_SCALE`): per unit of the flash's light (lm), the
// light the marched cloud scatters toward the eye, times the exposure and the scale; the composite multiplies it by the light.
@group(0) @binding(65) var flash_out: texture_storage_2d<rgba16float, write>;
const FLASH_FACTOR_SCALE: f32 = 1.0e9;
// ★ THE BEER SHADOW MAP (step K3, `clouds_shadow.wesl`) and its statement: the shadow of the clouds beyond the short march
// toward the sun.
@group(0) @binding(29) var cloud_shadow_map: texture_2d_array<f32>;
@group(0) @binding(30) var<uniform> cloud_shadow: CloudShadow;
// ★ THE SKY'S LIGHT AT EVERY CLOUD (step K5, `clouds_sky.wesl`): a level surface's irradiance by the sun's elevation's sine
// (across) and the height (down).
@group(0) @binding(31) var sky_table: texture_2d<f32>;

// The march (`qualityPresets`' defaults).
const MAX_ITERATION_COUNT: i32 = 500;
const MIN_STEP_SIZE: f32 = 50.0;
const MAX_STEP_SIZE: f32 = 1000.0;
const MAX_RAY_DISTANCE: f32 = 2.0e5;
const PERSPECTIVE_STEP_SCALE: f32 = 1.01;
const MIN_DENSITY: f32 = 1.0e-5;
const MIN_EXTINCTION: f32 = 1.0e-5;
const MIN_TRANSMITTANCE: f32 = 1.0e-2;
const MAX_ITERATION_COUNT_TO_SUN: i32 = 2;
const MAX_ITERATION_COUNT_TO_GROUND: i32 = 3;
const MIN_SECONDARY_STEP_SIZE: f32 = 100.0;
const SECONDARY_STEP_SCALE: f32 = 2.0;
// The light (`CloudsMaterial`'s defaults).
const MULTI_SCATTERING_OCTAVES: i32 = 8;
const SCATTER_ANISOTROPY: vec2<f32> = vec2<f32>(0.7, -0.2);
const SCATTER_ANISOTROPY_MIX: f32 = 0.5;
const SKY_LIGHT_SCALE: f32 = 1.0;
const GROUND_BOUNCE_SCALE: f32 = 1.0;
const POWDER_SCALE: f32 = 0.8;
const POWDER_EXPONENT: f32 = 150.0;
const MIP_LEVEL_SCALE: f32 = 1.0;
const GROUND_ALBEDO: f32 = 0.3;
const PI: f32 = 3.14159265358979;
const RECIPROCAL_PI: f32 = 0.31830988618379;
const RECIPROCAL_PI4: f32 = 0.07957747154594767;
// A light this near the shadow map's own light (`CloudShadow::light`, as it stands this frame) is that light (the vendored
// reader's `CLOUD_SHADOW_SAME_LIGHT`).
const SAME_LIGHT: f32 = 0.99999;

// ★ THE PIXEL'S ANGLE the march's footprints read, radians: the view's march texel, or (ruling B157) the sky light's cube
// texel — each entry states it first.
var<private> march_pixel_rad: f32;

// The planet's frame of a render-space vector.
fn to_planet(v: vec3<f32>) -> vec3<f32> {
    return (clouds.planet_from_render * vec4<f32>(v, 0.0)).xyz;
}

fn henyey_greenstein(g: vec2<f32>, cos_theta: f32) -> vec2<f32> {
    let g2 = g * g;
    return RECIPROCAL_PI4 * ((1.0 - g2) / max(vec2<f32>(1.0e-7), pow(1.0 + g2 - 2.0 * g * cos_theta, vec2<f32>(1.5))));
}

// Two Henyey–Greenstein lobes, their anisotropy attenuated by `attenuation` (as Frostbite attenuates the phase) — takram's,
// kept for the high layer's ice (its crystals' phase owed).
fn phase_function(cos_theta: f32, attenuation: f32) -> f32 {
    let weights = vec2<f32>(1.0 - SCATTER_ANISOTROPY_MIX, SCATTER_ANISOTROPY_MIX);
    return dot(henyey_greenstein(SCATTER_ANISOTROPY * attenuation, cos_theta), weights);
}

// ★ THE DROPLETS' PHASE (ruling B157; Jendersie & d'Eon 2023, "An Approximate Mie Scattering Function for Fog and Cloud
// Rendering", SIGGRAPH Talks, eqs. 2–7): a Henyey–Greenstein forward peak blended with Draine's phase, the four parameters
// fitted to Mie scattering by water droplets of mean diameter `d_um` (µm; the fit's 5–50, a droplet at a cloud's very base
// held to its smallest). It scatters far more forward than takram's lobes (the mean cosine 0.86–0.89 against 0.25) and
// back a seventh as much: the thin cloud's bright rim toward the sun, the lit side by the diffuse light.
fn droplet_phase(cos_theta: f32, d_um: f32) -> f32 {
    let d = clamp(d_um, 5.0, 50.0);
    let g_hg = exp(-0.0990567 / (d - 1.67154));
    let g_d = exp(-2.20679 / (d + 3.91029) - 0.428934);
    let alpha = exp(3.62489 - 8.29288 / (d + 5.52825));
    let w_d = exp(-0.599085 / (d - 0.641583) - 0.665888);
    let lobes = henyey_greenstein(vec2<f32>(g_hg, g_d), cos_theta);
    let draine = lobes.y * (1.0 + alpha * cos_theta * cos_theta) / (1.0 + alpha * (1.0 + 2.0 * g_d * g_d) / 3.0);
    return (1.0 - w_d) * lobes.x + w_d * draine;
}

// The optical depth along a short secondary ray from `origin` (render space, planet-centred) in `direction`, and how far it
// marched (takram's `rayDistance` out-parameter: the shadow map adds the clouds beyond it).
struct SecondaryMarch {
    optical_depth: f32,
    distance: f32,
}

fn march_optical_depth(
    origin: vec3<f32>,
    direction: vec3<f32>,
    max_iterations: i32,
    mip_level: f32,
    jitter: f32,
    footprint_m: f32,
) -> SecondaryMarch {
    let iterations = i32(max(0.0, mix(f32(max_iterations + 1), 1.0, clamp(mip_level, 0.0, 1.0)) - jitter));
    if iterations == 0 {
        // takram's fudge for the mean optical depth.
        return SecondaryMarch(0.5, 0.0);
    }
    var step_size = MIN_SECONDARY_STEP_SIZE / f32(iterations);
    var next_distance = step_size * jitter;
    var optical_depth = 0.0;
    for (var i = 0; i < iterations; i++) {
        let position = next_distance * direction + origin;
        let planet = to_planet(position);
        let here = here_of(planet);
        let place = place_at(planet, here);
        let height = length(position) - atmosphere.inner_radius;
        let weather = sample_weather(
            place,
            height,
            here.layers,
            mip_level,
            vec4<f32>(1.0),
            layer_coverage_at(planet, here, mip_level),
        );
        let media = sample_media(weather, place, mip_level, jitter, footprint_m, here_land(here));
        optical_depth += media.extinction * step_size;
        next_distance += step_size;
        step_size *= SECONDARY_STEP_SCALE;
    }
    return SecondaryMarch(optical_depth, next_distance);
}

// ★ THE TWO-STREAM SOURCE (ruling B151): the diffuse light a cloud scatters toward the eye, per unit of the sun's beam, at
// `depth` (optical, along the line toward the sun) inside a column `column` deep along that line, the sun `mu0` over the local
// up and the light leaving toward the eye at `mu` (its upward share). The column is a conservative plane-parallel slab and
// its diffuse fluxes the δ-Eddington two-stream solution (Meador & Weaver 1980, the Eddington case, solved for a black floor;
// Joseph, Wiscombe & Weinman 1976's δ scaling) for water droplets of asymmetry `g` (ruling B157: the droplets' phase's own
// mean cosine, `water.light.x`); the source is the Eddington field's `I₀ + g·μ·I₁`. Takram's octaves past the first saturate past an optical depth of ~3 (from above a thick
// cloud reflected 0.30 of the light, the law 0.90 at τ 100); this source reaches the law (0.97; through the base 0.10, the
// law 0.10) — `crates/bins/examples/cloud_light_fit.rs`. The slab's law is the vendored reader's, one source with the ground's
// light under the cloud (ruling B153).
fn two_stream_source(depth: f32, column: f32, mu0: f32, mu: f32) -> f32 {
    let g = water.light.x;
    let f = g * g;
    let g_d = g / (1.0 + g);
    let gamma = 0.75 * (1.0 - g_d);
    let gamma3 = (2.0 - 3.0 * g_d * mu0) / 4.0;
    let gamma4 = 1.0 - gamma3;
    // δ-scaled vertical depths; `t / μ₀` is the δ-scaled depth along the beam.
    let t = (1.0 - f) * min(depth, column) * mu0;
    let r = cloud_slab_reflectance(column, mu0, g);
    let e = exp(-(1.0 - f) * min(depth, column));
    let net = r * mu0 + mu0 * (e - 1.0);
    let net_integral = r * mu0 * t + mu0 * (mu0 * (1.0 - e) - t);
    let sum = r * mu0 + 2.0 * gamma * net_integral + (gamma4 - gamma3) * mu0 * (1.0 - e);
    let i0 = sum / (2.0 * PI);
    let i1 = 3.0 * net / (4.0 * PI);
    return max(i0 + g * mu * i1, 0.0);
}

// ★ MULTIPLE SCATTERING (Wrenninge et al. 2013, as takram writes it) — no longer called by the march (ruling B151): octaves each attenuated, contributing and flattening
// by halves.
fn approximate_multiple_scattering(optical_depth: f32, cos_theta: f32) -> f32 {
    var coeffs = vec3<f32>(1.0);
    var scattering = 0.0;
    for (var i = 0; i < MULTI_SCATTERING_OCTAVES; i++) {
        scattering += coeffs.x * exp(-optical_depth * coeffs.y) * phase_function(cos_theta, coeffs.z);
        coeffs *= 0.5;
    }
    return scattering;
}

// ★ THE SUN'S IRRADIANCE at a point (render space, planet-centred) on a surface facing the sun: each light's, through the air's
// transmittance table, nought where the planet hides it.
fn sun_irradiance(position: vec3<f32>) -> vec3<f32> {
    let r = length(position);
    let up = position / r;
    var sum = vec3<f32>(0.0);
    for (var l = 0u; l < lights.n_directional_lights; l++) {
        let light = &lights.directional_lights[l];
        let mu = dot(up, (*light).direction_to_light);
        sum += (*light).color.rgb * sample_transmittance_lut(r, mu) * f32(!ray_intersects_ground(r, mu));
    }
    return sum;
}

fn sun_direction() -> vec3<f32> {
    if lights.n_directional_lights == 0u {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return lights.directional_lights[0].direction_to_light;
}

// The sky table's rows and its top row's height (`clouds_sky.wesl`).
const SKY_TABLE_HEIGHTS: f32 = 9.0;
const SKY_TABLE_TOP_M: f32 = 8000.0;
// ★ takram's sky term reads Bruneton's level irradiance times 2π as a cloud's scalar irradiance (their
// `GetSunAndSkyScalarIrradiance`: "integral over sphere yields 2π"), ported as written.
const TAKRAM_SKY_SCALAR: f32 = 6.283185307179586;

// ★ THE SKY'S LIGHT OVER A PLACE (render space, planet-centred): a level surface's irradiance (∫L cosθ dω), each colour, read
// from the table at the place's own height and its own sun's elevation (takram reads Bruneton's irradiance at each sample).
fn sky_light(position: vec3<f32>) -> vec3<f32> {
    let r = length(position);
    let mu_sun = dot(position / r, sun_direction());
    let size = vec2<f32>(textureDimensions(sky_table));
    let x = (mu_sun * 0.5 + 0.5) * size.x;
    let row = clamp((r - atmosphere.inner_radius) / SKY_TABLE_TOP_M, 0.0, 1.0) * (SKY_TABLE_HEIGHTS - 1.0) + 0.5;
    return textureSampleLevel(sky_table, atmosphere_lut_sampler, vec2<f32>(x, row) / size, 0.0).rgb;
}

// The light bounced from the ground under a sample (takram's `approximateRadianceFromGround`), through `below`: the cloud's
// optical depth under the sample, straight down.
//
// ★ THE CLOUD UNDER A SAMPLE FROM ITS OWN COLUMN (2026-10-31; the owner: "movement is still very discrete", the window at
// 10–12 fps): takram marched three steps down from every cloudy sample (a quarter of the clouds' time, MEASURED 4.0 of 15.3
// ms at the 600 m stand), and its march stopped some 230 m down. The two-stream law's slab already holds the whole column
// through the sample along the sun's line and the sample's depth into it from the top; the rest of that column is the
// cloud under the sample, and the slab's vertical depth is its depth along the beam times the sun's cosine over the up
// (`(column − depth)·μ₀`, the plane-parallel slab's own geometry).
// The ground stands straight under the sample, on its own line from the planet's centre: its cover is the sample's own,
// `cover` ([`local_cover_at`], read once).
fn radiance_from_ground(position: vec3<f32>, normal: vec3<f32>, height: f32, below: f32, cover: f32) -> vec3<f32> {
    let optical_depth = below;
    let ground = position - normal * height;
    let sun = sun_irradiance(ground) * max(dot(normal, sun_direction()), 0.0);
    // takram's coverage share of the sun on the ground, the climate's cover there (C1).
    let irradiance = sky_light(ground) + (1.0 - cover) * sun;
    return GROUND_ALBEDO * RECIPROCAL_PI * irradiance * exp(-optical_depth);
}

// ★ HOW FAR THE SHADOW MAP IS TOO COARSE AT `p` (render space, planet-centred) TO STATE HOW DEEP A SAMPLE STANDS (2026-12-22):
// nought where a texel is under a thirtieth of the ground the clouds' own form and their shadows on each other span — the
// shape noise's period, or `depth_m` of cloud under a sun `mu0` over the up where the shadows are longer —, one from a ninth.
// A coarser texel holds many tops, and its front lies under most of them. By the texel the map WANTS there (the eye's height
// `eye_height` and the place's distance from its foot), never its squares' own, which change with the height in steps of a
// quarter octave: the light then moves with the eye and never at a step.
const MAP_FINE_SHARE: f32 = 0.03;
const MAP_COARSE_SHARE: f32 = 0.11;
fn shadow_map_coarse(p: vec3<f32>, eye_height: f32, depth_m: f32, mu0: f32) -> f32 {
    let d = p - cloud_shadow.shift[0].xyz - cloud_shadow.cascades[0].xyz;
    let away = length(vec2<f32>(dot(d, cloud_shadow.right.xyz), dot(d, cloud_shadow.up.xyz)));
    // (The nearest square's half width is half the eye's height, `SHADOW_NEAR_HEIGHTS`.)
    let texel = max(eye_height, 2.0 * away) / f32(textureDimensions(cloud_shadow_map).x);
    let span = max(1.0 / SHAPE_REPEAT.x, depth_m * sqrt(max(1.0 - mu0 * mu0, 0.0)) / mu0);
    return smoothstep(MAP_FINE_SHARE, MAP_COARSE_SHARE, texel / span);
}

// ★ WHERE A STEP'S LIGHT STANDS INSIDE IT (2026-12-22), optical depth along the ray from the step's start: a step `depth` deep
// sends its light from its whole length, less of it from deeper in (`e^(−τ)`), so from `1 − Δ/(e^Δ − 1)` on the mean — half a
// thin step's depth, one optical depth into a thick one's. (From far off a step is an eighth of the layers, an optical depth
// of about ten in a thick cloud: lit at its start, every cloud stood as if on its own top.)
fn step_light_depth(depth: f32) -> f32 {
    if depth < 0.01 {
        return 0.5 * depth;
    }
    return 1.0 - depth / (exp(min(depth, 60.0)) - 1.0);
}

// The slope of a ray over the level (the sine of its fall) from which it meets a cloud's top, never its side.
const TOP_ON_SLOPE: f32 = 0.35;

// ★ THE LAYER'S CROSSING (step K5): from far off takram's perspective step (a hundredth of the distance) outgrows a layer —
// from orbit a 4 km step jumps the 1.5 km low band and leaves sparse specks — so a step is held to a share of the ray's
// crossing of the band it is in (`mu` the ray's sine of elevation there, held off nought at a grazing ray). From the ground
// takram's own step is the shorter.
@if(!COST_LAYER_FINE)
const LAYER_SAMPLES: f32 = 8.0;
// (The bench's `VD_CLOUDS_COST=layer32`: four times the samples over a layer's crossing.)
@if(COST_LAYER_FINE)
const LAYER_SAMPLES: f32 = 32.0;
const GRAZING_MU: f32 = 0.05;

// `height` over the sea's level, `layers` the low and middle layers' bounds there (ruling B162: the column's own depth).
fn layer_step(height: f32, layers: vec4<f32>, mu: f32) -> f32 {
    let thickness = select(
        MAX_LAYER_HEIGHTS.z - MIN_LAYER_HEIGHTS.z,
        max(layers.w - layers.x, 1.0),
        height < layers.w,
    );
    return thickness / (LAYER_SAMPLES * max(abs(mu), GRAZING_MU));
}

// ★ THE GAP'S EXIT (C5): the distance along the ray from `position` (`height` over the ground's sphere) to where it leaves the
// gap between the layers it is in — the nearer crossing of the gap's floor while the ray reaches it, else of its roof. A
// fixed stride over the gap (a kilometre from far off) left each ray inside the next layer at a depth that saw-toothed with
// its angle: rings of light round the eye's foot, since the layer's top is its brightest share.
// (Under the column's reach `reach` at the position: the gap's floor and roof as spheres there, the reach standing still over a
// step.)
fn gap_exit(position: vec3<f32>, direction: vec3<f32>, height: f32, reach: vec2<f32>) -> f32 {
    let bounds = interval_heights(reach);
    let inside = (vec3<f32>(height) > bounds[0]) & (vec3<f32>(height) < bounds[1]);
    let lo = dot(select(vec3<f32>(0.0), bounds[0], inside), vec3<f32>(1.0));
    let hi = dot(select(vec3<f32>(0.0), bounds[1], inside), vec3<f32>(1.0));
    let bottom = atmosphere.inner_radius;
    let r = height + bottom;
    let b = dot(direction, position) / r * r;
    // Down to the floor: `c` = r² − R², the nearer root in its stable form.
    let c_lo = (height - lo) * (height + lo + 2.0 * bottom);
    let disc_lo = b * b - c_lo;
    if b < 0.0 && disc_lo >= 0.0 {
        return c_lo / (-b + sqrt(disc_lo));
    }
    // Up to the roof (`c` < 0: one root ahead).
    let c_hi = (height - hi) * (height + hi + 2.0 * bottom);
    let disc_hi = b * b - c_hi;
    return select(-b + sqrt(disc_hi), -c_hi / (b + sqrt(disc_hi)), b > 0.0);
}

struct MarchResult {
    color: vec4<f32>,
    front_depth: f32,
    // The bench's probe at the first cloud: the shadow map's optical depth, the march's toward the sun, the extinction, the
    // far field's cover.
    probe: vec4<f32>,
    // ★ The bench's step count (view 14, Step 2's measure): the steps across a gap between layers, the steps in a layer
    // that found no cloud, the steps lit inside a cloud, and every step.
    counts: vec4<f32>,
    // ★ The flash's factor (the night's whiteout cure): the light toward the eye per unit of the flash's light.
    flash: f32,
}

fn march_clouds(
    ray_origin: vec3<f32>,
    ray_direction: vec3<f32>,
    near_far: vec2<f32>,
    cos_theta: f32,
    jitter: f32,
    ray_start_texels_per_pixel: f32,
    far: bool,
) -> MarchResult {
    var radiance_integral = vec3<f32>(0.0);
    var transmittance_integral = 1.0;
    var weighted_distance_sum = 0.0;
    var transmittance_sum = 0.0;
    let max_ray_distance = near_far.y - near_far.x;
    // The eye's height over the sea's level (the ray's origin stands where it enters the clouds' shell).
    let eye_height = length(ray_origin - near_far.x * ray_direction) - atmosphere.inner_radius;
    // (The bench's `VD_CLOUDS_COST=step15`: every step half as long again — Step 2's milder trim, a picture to judge.)
    @if(COST_STEP_COARSE)
    let step_trim = 1.5;
    @if(!COST_STEP_COARSE)
    let step_trim = 1.0;
    var step_size = (MIN_STEP_SIZE + (PERSPECTIVE_STEP_SCALE - 1.0) * near_far.x) * step_trim;
    // ★ THE FIRST STEP HELD TO THE LAYER'S CROSSING (C5): from far off the perspective step outgrows the whole cloud deck
    // (80 km from 8 000 km against 7.25 km of layers at the nadir), so the jittered start left most pixels under the ground
    // and the rest as specks; the start is jittered over the step the layer allows, as every later step is.
    let start_r = length(ray_origin);
    let start_n = normalize(to_planet(ray_origin));
    let start_layers = layers_of(cloud_floor_at(start_n), cloud_column_at(start_n), 0.0);
    let start_step = min(
        step_size,
        layer_step(start_r - atmosphere.inner_radius, start_layers, dot(ray_direction, ray_origin) / start_r),
    );
    var ray_distance = start_step * jitter * 2.0;
    // ★ THE FAR FIELD (C5): the pixel's share under cloud, read at its first cloudy sample.
    var far_cover = -1.0;
    // The far field's effective thickness at its place (Cahalan et al. 1994's `χ`, `cover_chi`).
    var far_chi = 1.0;
    var probe = vec4<f32>(0.0, 0.0, 0.0, -2.0);
    var counts = vec4<f32>(0.0);
    // ★ THE FLASH IN THE CLOUDS (the night's whiteout cure, 2026-12-19; the owner: "March it in the clouds"): the stroke's light
    // diffuses out from its point through the cloud's own field — at each lit sample the fluence a point source of unit light
    // makes in a scattering medium, the ballistic `1/(4πr²)` and, past a transport length, the diffusion's `3σ′/(4πr)` (Fick's
    // law, σ′ = σ(1 − g) the reduced extinction at the sample, an unbounded medium: an upper bound near a cloud's edge), seen as
    // the isotropic radiance `φ/(4π)` the sample scatters by its own extinction — so the glow follows the cloud's own density.
    var flash_integral = 0.0;
    let flash_on = clouds.flash.w > 0.5 && !far;
    let flash_at = (atmosphere.world_to_atmosphere * vec4<f32>(clouds.flash.xyz, 1.0)).xyz;
    for (var i = 0; i < MAX_ITERATION_COUNT; i++) {
        if ray_distance > max_ray_distance {
            break;
        }
        counts.w += 1.0;
        let position = ray_distance * ray_direction + ray_origin;
        let height = length(position) - atmosphere.inner_radius;
        let mip_level = log2(max(1.0, ray_start_texels_per_pixel + ray_distance * 1.0e-5));
        let planet = to_planet(position);
        // ★ The low and middle layers on the clouds' floor here (ruling B161), each parcel on its own base and top in the
        // column's reach (ruling B162); the gaps outside the reach skipped, the layer's step by the mean column.
        let n = normalize(planet);
        let floor = cloud_floor_at(n);
        let column = cloud_column_at(n);
        var reach = layers_reach(floor, column);
        // (The thickness law's bench: its columns' own reach, ruling B418.)
        @if(CLOUD_FORM)
        {
            reach = form_reach(floor, column, cloud_capped_at(n), cloud_adiabatic_at(n));
        }
        let mean_layers = layers_of(floor, column, 0.0);
        if inside_layer_intervals(height, reach) {
            step_size *= PERSPECTIVE_STEP_SCALE;
            let gap_step = mix(step_size, MAX_STEP_SIZE, min(1.0, mip_level));
            // ★ THE GAP CROSSED TO ITS EDGE (C5): never past the next layer's boundary; inside it by the jittered share of
            // the layer's own step, as the ray's start is.
            let exit = gap_exit(position, ray_direction, height, reach);
            // (The bench's `VD_CLOUDS_COST=gapjump`: every gap crossed to its edge in one step, whatever its length — the gaps'
            // stepping's price, Step 2's measure; unsafe where the layers' heights change along the ray.)
            @if(COST_GAP_JUMP)
            let jump = true;
            @if(!COST_GAP_JUMP)
            let jump = exit < gap_step;
            if jump {
                let mu = dot(ray_direction, position) / (height + atmosphere.inner_radius);
                let next = height + exit * mu + sign(mu);
                ray_distance += exit + min(step_size, layer_step(next, mean_layers, mu)) * jitter;
            } else {
                ray_distance += gap_step;
            }
            counts.x += 1.0;
            continue;
        }
        let crossing = layer_step(height, mean_layers, dot(ray_direction, position) / (height + atmosphere.inner_radius));
        var weather: WeatherSample;
        var media: MediaSample;
        // The place's cover and land's share, read once for every reader of them at this sample.
        var cover = 0.0;
        var land = 0.0;
        // (The thickness law's bench: the cloud above the sample in its own column and that whole column, vertical optical depths.)
        @if(CLOUD_FORM)
        var form_depths = vec2<f32>(0.0);
        if far {
            // ★ THE FAR FIELD (C5, the design's CR2): no weather and no noise — the near field's mean extinction here over
            // the place's cover, the medium of the clouds that stand on that share of the pixel.
            cover = local_cover(planet);
            land = land_share(planet);
            // The cloud's thickness for the thickness law's bench: one column of the law, the visible ones' effective depth
            // ([`form_far_depth`]), standing on its parcels' base or hanging under a capped layer's top as the near field's do.
            @if(CLOUD_FORM)
            let kept = cloud_adiabatic_at(n);
            @if(CLOUD_FORM)
            let h1 = form_least_depth(kept, land);
            @if(CLOUD_FORM)
            let own = form_far_depth(cover, column.y, h1);
            @if(CLOUD_FORM)
            let rise = height - floor - cloud_capped_at(n) * (column.y - own);
            @if(CLOUD_FORM)
            let mean = vec2<f32>(select(0.0, adiabatic_water(vec2<f32>(rise, 0.0), land).x, rise > 0.0 && rise < own), cover);
            @if(!CLOUD_FORM)
            let scales = far_scales(mean_layers);
            @if(!CLOUD_FORM)
            let mean = vec2<f32>(far_mean_extinction(cover, land, takram_height(height, mean_layers)) * scales.x, cover);
            if mean.x <= 0.0 || mean.y <= 1.0e-3 {
                step_size *= PERSPECTIVE_STEP_SCALE;
                ray_distance += min(mix(step_size, MAX_STEP_SIZE, min(1.0, mip_level)), crossing);
                counts.y += 1.0;
                continue;
            }
            if far_cover < 0.0 {
                far_cover = mean.y;
            }
            @if(!CLOUD_FORM)
            {
                weather.height_fraction = layer_fractions(height, mean_layers);
                weather.thickness = vec2<f32>(mean_layers.y - mean_layers.x, mean_layers.w - mean_layers.z);
                // ★ The in-cloud medium at the near clouds' effective thickness (Cahalan et al. 1994; `cover_chi`).
                far_chi = cover_chi(cover, land);
                media.extinction = mean.x / mean.y * far_chi;
                media.weight = vec4<f32>(0.5, 0.5, 0.0, 0.0);
                // The droplets at this height (ruling B157): the low layer's below its top, else the middle's.
                let droplets = adiabatic_water(weather.height_fraction.xy * weather.thickness, land);
                media.droplet_um = select(droplets.w, droplets.z, height <= mean_layers.y);
            }
            // (The thickness law's bench: at the water its clouds keep, ruling B420; each word the near sample's own rule.)
            @if(CLOUD_FORM)
            {
                weather.height_fraction = vec4<f32>(clamp((height - floor) / (2.0 * max(column.y, 1.0)), 0.0, 1.0), 0.0, 0.0, 0.0);
                media.extinction = mean.x * pow(clamp(kept, 1.0e-3, 1.0), 2.0 / 3.0);
                media.weight = vec4<f32>(1.0, 0.0, 0.0, 0.0);
                media.droplet_um = adiabatic_water(vec2<f32>(rise, 0.0), land).z;
                form_depths.y = pow(own / h1, 5.0 / 3.0);
                form_depths.x = form_depths.y * (1.0 - pow(rise / own, 5.0 / 3.0));
            }
            media.scattering = media.extinction;
            media.water_share = 1.0;
        } else {
            let here = here_with(planet, floor, column);
            // (The thickness law's bench: the clouds' adiabatic fraction and regime here, rulings B418, B420.)
            @if(CLOUD_FORM)
            {
                form_readings(n);
            }
            cover = local_cover_at(planet, here);
            land = here_land(here);
            let coverage = layer_coverage_of(cover, here, mip_level);
            // ★ NO COVERAGE, NO CLOUD (Step 2, the clouds' cost; exact): a layer's density is the weather remapped from
            // `1 − coverage·h` to that plus the filter's width (`sample_weather`), and the weather is at most one — so with
            // every layer's coverage nought the density is nought whatever the weather texture holds. Such a step is the empty
            // step below without the weather's placement and its texture reads: the same samples, the same picture (a clear
            // sky marched the whole layer at full price: MEASURED ~25 ms of 32 at m1032's 2 km pose, 2026-11-24).
            if !any(coverage > vec4<f32>(0.0)) {
                step_size *= PERSPECTIVE_STEP_SCALE;
                ray_distance += min(mix(step_size, MAX_STEP_SIZE, min(1.0, mip_level)), crossing);
                counts.y += 1.0;
                continue;
            }
            let place = place_at(planet, here);
            weather = sample_weather(place, height, here.layers, mip_level, vec4<f32>(1.0), coverage);
            if !any(weather.density > vec4<f32>(MIN_DENSITY)) {
                step_size *= PERSPECTIVE_STEP_SCALE;
                ray_distance += min(mix(step_size, MAX_STEP_SIZE, min(1.0, mip_level)), crossing);
                counts.y += 1.0;
                continue;
            }
            // ★ THE SAMPLE'S FOOTPRINT (C5): the pixel's angle at the sample's distance from the eye.
            media = sample_media(
                weather,
                place,
                mip_level,
                jitter,
                (near_far.x + ray_distance) * march_pixel_rad,
                land,
            );
            @if(CLOUD_FORM)
            {
                form_depths = vec2<f32>(media_own_above, media_own_column);
            }
        }
        let step = min(step_size, crossing);
        let footprint_m = (near_far.x + ray_distance) * march_pixel_rad;
        if media.extinction > MIN_EXTINCTION {
            counts.z += 1.0;
            let sun = sun_irradiance(position);
            let surface_normal = normalize(position);
            // ★ THE SUN'S LIGHT THROUGH THE SHADOW MAP ALONE BY DEFAULT (ruling B270, 2026-11-24, the owner on the pair: "I don't
            // see the difference, so maybe let's cut the cost right away, but please make is configurable, so we can enable it
            // later"): the clouds toward the sun read from the sample itself in the Beer shadow map, takram's short march
            // before it skipped — ~13 ms of the ~50 a full cumulus deck costs at m1032's 2 km pose, the picture 1.2 levels from
            // the march's against 0.5 between two runs. `VD_CLOUDS_SUN_MARCH=1` (`SUN_MARCH`) restores the march.
            @if(!SUN_MARCH)
            let to_sun = SecondaryMarch(0.0, 0.0);
            // (The bench's `VD_CLOUDS_COST=sunone`, with the march: one sample toward the sun — Step 2's milder trim.)
            @if(COST_SUN_ONE)
            let sun_iterations = 1;
            @if(!COST_SUN_ONE)
            let sun_iterations = MAX_ITERATION_COUNT_TO_SUN;
            @if(SUN_MARCH)
            let to_sun = march_optical_depth(
                position,
                sun_direction(),
                sun_iterations,
                mip_level,
                jitter,
                footprint_m,
            );
            var optical_depth = to_sun.optical_depth;
            // The whole column toward the sun through this point (the two-stream law's slab, ruling B151).
            var slab_column = 0.0;
            // ★ THE CLOUDS FARTHER TOWARD THE SUN, from the Beer shadow map (takram's `sampleShadowOpticalDepth`; their
            // filter at a low sun not yet), where the map was marched for this sun.
            if height < cloud_shadow.top_height && dot(sun_direction(), cloud_shadow.light.xyz) > SAME_LIGHT {
                let shadowed = cloud_shadow_cloud(
                    cloud_shadow,
                    cloud_shadow_map,
                    atmosphere_lut_sampler,
                    position,
                    to_sun.distance,
                );
                optical_depth += shadowed.x;
                slab_column = shadowed.y;
            }
            if probe.w < -1.5 {
                probe = vec4<f32>(
                    optical_depth - to_sun.optical_depth,
                    to_sun.optical_depth,
                    media.extinction,
                    select(cover, far_cover, far),
                );
            }
            // ★ THE SUN'S LIGHT (ruling B151): the single scattering and, in place of takram's octaves past it, the two-stream
            // law's diffuse light at this depth toward the sun in this column. ★ THE SINGLE SCATTERING BY THE DROPLETS (ruling
            // B157): their own phase (the high layer's ice keeps takram's), lit by the δ-scaled beam `e^(−(1−g²)·τ)` — the
            // light the droplets scatter into their forward peak still travels along the beam (the two-stream law's own δ
            // scaling), so the bare `e^(−τ)` lost it: the bench (`cloud_light_fit droplets own-g`) puts the slab's reflection
            // and transmission within the law's by 0.03 under a high sun (0.06 short at a low one, the law's own weak case),
            // where takram's lobes on the bare beam made up to 8 % more light than entered.
            let mu0 = max(dot(surface_normal, sun_direction()), GRAZING_MU);
            // The far field's own in-cloud depths (its medium's profile over the cover's share): the shadow map's coarse
            // cascades hold a mean transmittance, which as a cloud's own column would cap a half-covered texel near τ 0.7.
            // (The profile holds the low and the middle layers; the high thin layer keeps its own march's depths.)
            // ★ NEAR, THE SLAB IS THE SAMPLE'S OWN CLOUD (2026-12-22): how deep the clouds at its place are, from the shadow map
            // (`cloud_shadow_cloud`), and no less than what stands over the sample and under it in its own cloud
            // (`media_own_below`). How deep the sample stands is the map's reading where the map is fine; where a texel holds many
            // tops ([`shadow_map_coarse`]) and the ray comes from above, what the ray itself came through, to the light's place
            // in the step ([`step_light_depth`]). MEASURED on the clouds' own columns (texels of 200 m to 6 km, the map's four
            // lines a texel, against each column's exact light): the brightness within a hundredth on a closed deck, a
            // twentieth at a cover of 0.96, a tenth at 0.77 and a seventh at one half, the far field's own at every one of them,
            // and two thirds of the relief kept. Until then the slab was never under the MEAN column at the place's cover: a thin
            // column was lit like a thick one and a deck was a flat sheet.
            // Under the thickness law (the bench's) the column and the cloud over the sample are the law's own (`form_depths`).
            @if(!CLOUD_FORM)
            let low_or_middle = height <= mean_layers.w;
            @if(CLOUD_FORM)
            let low_or_middle = height <= reach.y;
            @if(!CLOUD_FORM)
            let depth_scale = far_scales(mean_layers).y;
            if far && low_or_middle {
                @if(!CLOUD_FORM)
                let in_cloud = far_in_cloud_depths(cover, land, takram_height(height, mean_layers)) * depth_scale / mu0 * far_chi;
                @if(CLOUD_FORM)
                let in_cloud = form_depths / mu0;
                optical_depth = in_cloud.x;
                slab_column = in_cloud.y;
            } else if low_or_middle {
                let coarse = shadow_map_coarse(position, eye_height, max(mean_layers.w - mean_layers.x, 1.0), mu0);
                @if(!CLOUD_FORM)
                {
                    let fall = -dot(ray_direction, surface_normal);
                    let by_ray = coarse * smoothstep(0.0, TOP_ON_SLOPE, fall);
                    var under = media_own_below;
                    if by_ray > 0.0 {
                        let inside = step_light_depth(media.extinction * step) * fall;
                        let over = -log(max(transmittance_integral, MIN_TRANSMITTANCE)) * fall;
                        optical_depth = mix(optical_depth, (over + inside) / mu0, by_ray);
                        under = max(under - inside * by_ray, 0.0);
                    }
                    slab_column = max(slab_column, optical_depth + under / mu0);
                }
                @if(CLOUD_FORM)
                {
                    optical_depth = mix(optical_depth, form_depths.x / mu0, coarse);
                    slab_column = max(slab_column, form_depths.y / mu0);
                }
            }
            let droplets_g = water.light.x;
            let phase = mix(
                phase_function(cos_theta, 1.0),
                droplet_phase(cos_theta, media.droplet_um),
                media.water_share,
            );
            let single = sun * exp(-(1.0 - droplets_g * droplets_g) * optical_depth) * phase;
            var diffuse = sun * two_stream_source(
                optical_depth,
                max(slab_column, optical_depth),
                mu0,
                -dot(ray_direction, surface_normal),
            );
            // takram's fudge for the light from the ground.
            @if(COST_NO_GROUND)
            let ground_bounce = false;
            @if(!COST_NO_GROUND)
            let ground_bounce = height < mean_layers.w && mip_level < 0.5;
            if ground_bounce {
                // (The bench's `VD_CLOUDS_COST=marchground`: takram's march down, the control of the column's reading.)
                @if(GROUND_BY_MARCH)
                let below = march_optical_depth(
                    position,
                    -surface_normal,
                    MAX_ITERATION_COUNT_TO_GROUND,
                    mip_level,
                    jitter,
                    footprint_m,
                )
                    .optical_depth;
                @if(!GROUND_BY_MARCH)
                let below = max(max(slab_column, optical_depth) - optical_depth, 0.0) * mu0;
                diffuse += radiance_from_ground(position, surface_normal, height, below, cover) * RECIPROCAL_PI4
                    * GROUND_BOUNCE_SCALE;
            }
            // takram's crude approximation of the sky's gradient, over the sky's light at the sample.
            let sky_gradient = dot(weather.height_fraction * 0.5 + 0.5, media.weight);
            diffuse += sky_light(position) * TAKRAM_SKY_SCALAR * RECIPROCAL_PI4 * sky_gradient * SKY_LIGHT_SCALE;
            // ★ THE POWDER (takram's, after Schneider 2015; ruling B157 names what it stands for): the diffuse light fades toward a
            // cloud's free surface over about one transport depth (the Milne problem's boundary layer) — at every surface, the
            // creases between the turrets too — while the column law sees only the boundary along the sun's line, so without
            // it the tops read as one flat sheet (the A/B of 2026-10-28). It darkens the diffuse light where the medium is
            // thin, never the beam's single scattering (a thin edge toward the sun is the droplets' bright rim). Its law (the
            // optical distance to the boundary itself) is owed.
            diffuse *= 1.0 - POWDER_SCALE * exp(-media.extinction * POWDER_EXPONENT);
            let radiance = (single + diffuse) * media.scattering;
            // The energy-conserving step (Hillaire 2016, 5.6.3).
            let transmittance = exp(-media.extinction * step);
            let clamped = max(media.extinction, 1.0e-7);
            radiance_integral += transmittance_integral * (radiance - radiance * transmittance) / clamped;
            if flash_on {
                let r = max(distance(position, flash_at), 1.0);
                let reduced = media.extinction * (1.0 - droplets_g);
                let fluence = (1.0 + 3.0 * reduced * r) / (12.566371 * r * r);
                flash_integral += transmittance_integral * (1.0 - transmittance) / clamped * media.scattering * fluence
                    * 0.07957747;
            }
            transmittance_integral *= transmittance;
            // The air in front (Hillaire 2016, 5.9.1): the transmittance-weighted depth.
            weighted_distance_sum += ray_distance * transmittance_integral;
            transmittance_sum += transmittance_integral;
        }
        if transmittance_integral <= MIN_TRANSMITTANCE {
            break;
        }
        step_size *= PERSPECTIVE_STEP_SCALE;
        ray_distance += step;
    }
    var result: MarchResult;
    result.probe = probe;
    result.counts = counts;
    result.flash = flash_integral;
    result.front_depth = select(-1.0, weighted_distance_sum / transmittance_sum, transmittance_sum > 0.0);
    result.color = vec4<f32>(radiance_integral, remap_clamped(transmittance_integral, 1.0, MIN_TRANSMITTANCE));
    // ★ THE FAR FIELD'S PIXEL (C5): its share under cloud shows the in-cloud look, the clear rest nothing — the two-state
    // mean of light and of opacity (the plain mean field would be too opaque, Jensen's inequality).
    if far {
        result.color *= max(far_cover, 0.0);
    }
    return result;
}

// The nearer and farther crossings of the spheres of `radii` round the planet's centre from `origin` (planet-centred) along
// `direction`; nought-less (−1) where a sphere is missed.
struct Crossings {
    first: vec4<f32>,
    second: vec4<f32>,
}

fn sphere_crossings(origin: vec3<f32>, direction: vec3<f32>, radii: vec4<f32>) -> Crossings {
    let b = 2.0 * dot(direction, origin);
    let c = dot(origin, origin) - radii * radii;
    let disc = b * b - 4.0 * c;
    let miss = disc < vec4<f32>(0.0);
    let s = sqrt(max(disc, vec4<f32>(0.0)));
    return Crossings(
        select((-b - s) * 0.5, vec4<f32>(-1.0), miss),
        select((-b + s) * 0.5, vec4<f32>(-1.0), miss),
    );
}

// takram's `getRayNearFar`: where a ray from `camera` along `ray_direction` (render space, planet-centred) enters and leaves
// the clouds' shell; −1 for a ray the ground stops before it reaches them.
fn ray_near_far(camera: vec3<f32>, ray_direction: vec3<f32>) -> vec2<f32> {
    let camera_r = length(camera);
    let camera_height = camera_r - atmosphere.inner_radius;
    let bottom = atmosphere.inner_radius;
    let crossings = sphere_crossings(camera, ray_direction, bottom + vec4<f32>(0.0, clouds.shell.x, clouds.shell.y, 0.0));
    let mu = dot(camera, ray_direction) / camera_r;
    let hits_ground = mu < 0.0 && camera_r * camera_r * (mu * mu - 1.0) + bottom * bottom >= 0.0;
    if camera_height < clouds.shell.x {
        if hits_ground {
            return vec2<f32>(-1.0);
        }
        return vec2<f32>(crossings.second.y, min(crossings.second.z, MAX_RAY_DISTANCE));
    }
    // ★ THE GROUND ENDS THE RAY (B227): where the shell's bottom stands under the ground (a cloud base under the sea level at
    // some texel), the ray the ground stops ends at the GROUND's own near crossing — the deeper sphere's crossing it never
    // reaches read −1 and dropped the whole ray (MEASURED 2026-11-11: a cloudless strip between the sea's horizon and the
    // deeper sphere's, the forest stand at 1 km).
    let ground_end = select(crossings.first.y, crossings.first.x, clouds.shell.x < 0.0);
    if camera_height < clouds.shell.y {
        return vec2<f32>(0.0, select(crossings.second.z, ground_end, hits_ground));
    }
    return vec2<f32>(crossings.first.z, select(crossings.second.z, ground_end, hits_ground));
}

// ★ THE WEATHER'S LEVEL at a ray's start `near` metres from the eye (the texel's footprint there in the local weather's
// texels; takram reads the screen's derivatives of the same coordinates), faded in with the eye's height as theirs is.
fn ray_mip_level(near: f32, camera_height: f32) -> f32 {
    let face_m = 0.5 * PI * atmosphere.inner_radius;
    let footprint_texels = near * march_pixel_rad / face_m * LOCAL_WEATHER_REPEAT.x * WEATHER_SIZE;
    let level = 0.5 * log2(max(1.0, footprint_texels * footprint_texels * 0.1)) * MIP_LEVEL_SCALE;
    return mix(0.0, level, min(1.0, 0.2 * camera_height / MAX_HEIGHT));
}

// ★ A RAY'S CLOUDS, NEAR AND FAR (C5): by the pixel's footprint where the ray enters the clouds — the near march while the
// clouds' cells are larger than it, the far field's two-state mean past them, both across the band between (no rung). `far`
// the far weight (one for the far field alone).
fn march_both(
    ray_origin: vec3<f32>,
    ray_direction: vec3<f32>,
    near_far: vec2<f32>,
    cos_theta: f32,
    jitter: f32,
    mip_level: f32,
    far: f32,
) -> MarchResult {
    var marched: MarchResult;
    marched.color = vec4<f32>(0.0);
    marched.front_depth = -1.0;
    marched.probe = vec4<f32>(0.0);
    marched.counts = vec4<f32>(0.0);
    marched.flash = 0.0;
    if far < 1.0 {
        marched = march_clouds(ray_origin, ray_direction, near_far, cos_theta, jitter, pow(2.0, mip_level), false);
    }
    if far > 0.0 {
        let distant = march_clouds(ray_origin, ray_direction, near_far, cos_theta, jitter, pow(2.0, mip_level), true);
        marched.counts += distant.counts;
        marched.color = mix(marched.color, distant.color, far);
        marched.flash *= 1.0 - far;
        if far >= 0.5 {
            marched.probe = distant.probe;
        }
        if marched.front_depth < 0.0 || far >= 0.5 {
            marched.front_depth = select(marched.front_depth, distant.front_depth, distant.front_depth >= 0.0);
        }
    }
    return marched;
}

// The interleaved gradient noise (Jimenez 2014): the march's jitter at a texel.
fn interleaved_gradient_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

// ★ THE CHECKERBOARD (Step 2, rulings B271–B272, on by default; `VD_CLOUDS_CHECKER=0` off, the shader's `CHECKER`): each frame one texel of every
// 2 × 2 block is marched, in turn by the frame's count; the resolve (`clouds_resolve.wesl`) carries the other three from the
// clouds' history. Its texel test is the resolve's own.
fn checker_marched(texel: vec2<u32>, frame: u32) -> bool {
    let phase = frame % 4u;
    return (texel.x & 1u) == (phase & 1u) && (texel.y & 1u) == (phase >> 1u);
}

@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) thread: vec3<u32>) {
    let size = textureDimensions(march_out);
    // The texel this thread marches: its own, or under the checkerboard its 2 × 2 block's of this frame's turn (the dispatch a
    // quarter of the grid's threads, so no group waits on idle lanes; `checker_marched` names the same texel).
    @if(!CHECKER)
    let texel = thread.xy;
    @if(CHECKER)
    let texel = thread.xy * 2u + vec2<u32>((clouds.frame % 4u) & 1u, (clouds.frame % 4u) >> 1u);
    if any(texel >= size) {
        return;
    }
    march_pixel_rad = clouds.pixel_rad;
    store_flash(texel, size, 0.0);
    let uv = (vec2<f32>(texel) + 0.5) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let at = clouds.view_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    let ray_direction = normalize((clouds.world_from_view * vec4<f32>(normalize(at.xyz / at.w), 0.0)).xyz);
    let camera = get_eye_position();
    let camera_height = length(camera) - atmosphere.inner_radius;
    let cos_theta = dot(sun_direction(), ray_direction);
    var near_far = ray_near_far(camera, ray_direction);
    // ★ THE SCENE STOPS THE RAY: the render picture's depth at this ray (reversed: nought is the sky).
    // ★ THE SCENE'S DEPTH IN ITS MAIN PASS'S REGION (2026-10-31, the owner in the window: a square without clouds and clouds
    // seen through the ground that should hide them): the clouds lie over the display picture (after the reconstruction),
    // while under the render scale the scene's depth fills only the top-left `main_pass_viewport` of its full-size target
    // (the engine's `MainPassResolutionOverride`), so the display's pixel reads the depth there, at its own place.
    let main = view.main_pass_viewport;
    let depth_min = vec2<i32>(main.xy);
    let depth_max = vec2<i32>(main.xy + main.zw) - 1;
    let depth_at = vec2<i32>(main.xy + uv * main.zw);
    let depth = textureLoad(scene_depth, clamp(depth_at, depth_min, depth_max), 0);
    // ★ THE SCENE STOPS THE RAY AT ITS FARTHEST DEPTH ROUND THE RAY (2026-11-01, the owner from orbit: "water and cloud
    // patches are fighting each other … blinking water squares through clouds"): the scene's depth is drawn on the render
    // grid under the reconstruction's jitter, the march's ray through this texel's centre — up to a render pixel apart, by
    // a different offset each phase. A surface seen aslant changes its distance by kilometres across a pixel (from 4 750 km,
    // the far side of the disc), more than the clouds stand over it, so one read stopped whole regions' rays short of their
    // clouds in some phases (MEASURED: blocks jumping 80 levels with the jitter's period, 8 phases at full scale, 18 at 0.67;
    // none without it). The ray's own surface lies within the reads of the 3 × 3 render pixels round it, so the scene stops
    // the ray only at the farthest of them (reversed: the least; the sky's nought lets the ray run on).
    var stop_depth = depth;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let at = clamp(depth_at + vec2<i32>(dx, dy), depth_min, depth_max);
            stop_depth = min(stop_depth, textureLoad(scene_depth, at, 0));
        }
    }
    if stop_depth > 0.0 {
        let hit = view.view_from_clip * vec4<f32>(ndc, stop_depth, 1.0);
        near_far.y = min(near_far.y, length(hit.xyz / hit.w));
    }
    // The scene's own distance along the ray, or far past the clouds where the ray meets the sky: where the texel's motion is
    // read when it holds no cloud.
    var scene_distance = 1.0e7;
    if depth > 0.0 {
        let hit = view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        scene_distance = length(hit.xyz / hit.w);
    }
    // The bench's view 13: the ground coloured by the clouds' optical depth along the beam over it (blue under 2, cyan to 5,
    // green to 10, yellow to 20, orange to 50, red past; clear ground as drawn).
    if clouds.debug == 13u {
        var tint = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if depth > 0.0 && dot(sun_direction(), cloud_shadow.light.xyz) > SAME_LIGHT {
            let tau = cloud_shadow_column(
                cloud_shadow,
                cloud_shadow_map,
                atmosphere_lut_sampler,
                camera + ray_direction * scene_distance,
                0.0,
            ).x;
            if tau >= 50.0 {
                tint = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            } else if tau >= 20.0 {
                tint = vec4<f32>(1.0, 0.5, 0.0, 0.0);
            } else if tau >= 10.0 {
                tint = vec4<f32>(1.0, 1.0, 0.0, 0.0);
            } else if tau >= 5.0 {
                tint = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            } else if tau >= 2.0 {
                tint = vec4<f32>(0.0, 1.0, 1.0, 0.0);
            } else if tau >= 0.5 {
                tint = vec4<f32>(0.0, 0.0, 1.0, 0.0);
            }
        }
        textureStore(march_out, texel, tint);
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    // The bench's view 22 (WP5, W5.2): the ground coloured by the wet map (the cover map's third channel), blue by its share.
    if clouds.debug == 22u {
        var tint = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if depth > 0.0 {
            let p = to_planet(camera + ray_direction * scene_distance);
            let source = map_uv(cover_map, normalize(p));
            if source.z < 1.0 {
                let wet = textureSampleLevel(cover_map_tex, cover_sampler, source.xy, 0.0).z;
                tint = vec4<f32>(0.0, 0.3 * wet, wet, 1.0 - wet);
            }
        }
        textureStore(march_out, texel, tint);
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    // The bench's view 23 (ruling B420's bench): the ground coloured by the clouds' adiabatic fraction over it (blue under a
    // hundredth, cyan to 0.03, green to 0.1, yellow to 0.3, orange to 0.7, red past; magenta where the layer is capped).
    if clouds.debug == 23u {
        var tint = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if depth > 0.0 {
            let n = normalize(to_planet(camera + ray_direction * scene_distance));
            let f = cloud_adiabatic_at(n);
            if cloud_capped_at(n) > 0.5 {
                tint = vec4<f32>(1.0, 0.0, 1.0, 0.0);
            } else if f >= 0.7 {
                tint = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            } else if f >= 0.3 {
                tint = vec4<f32>(1.0, 0.5, 0.0, 0.0);
            } else if f >= 0.1 {
                tint = vec4<f32>(1.0, 1.0, 0.0, 0.0);
            } else if f >= 0.03 {
                tint = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            } else if f >= 0.01 {
                tint = vec4<f32>(0.0, 1.0, 1.0, 0.0);
            } else {
                tint = vec4<f32>(0.0, 0.0, 1.0, 0.0);
            }
        }
        textureStore(march_out, texel, tint);
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    // The bench's views 24–29 (2026-12-21, the open and the closed deck): the clouds' inputs at the ground's points
    // (`clouds_media.wesl`'s `bench_input`), sky as drawn.
    if clouds.debug >= 24u && clouds.debug <= 29u {
        var tint = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if depth > 0.0 {
            tint = vec4<f32>(bench_input(to_planet(camera + ray_direction * scene_distance), clouds.debug), 0.0);
        }
        textureStore(march_out, texel, tint);
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    // The bench's view 20 (WP4, W4.1): the ground coloured by the rain falling on it, the share under rain times its rate (blue
    // from 0.1 mm/h, cyan from 0.5, green from 1, yellow from 2, orange from 5, red from 10), the snow's share over a half
    // magenta; dry ground as drawn.
    if clouds.debug == 20u {
        var tint = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        if depth > 0.0 {
            let rain = rain_at(to_planet(camera + ray_direction * scene_distance), 0.0);
            let r = rain.share * rain.rate_mm_h;
            if r >= 10.0 {
                tint = vec4<f32>(1.0, 0.0, 0.0, 0.0);
            } else if r >= 5.0 {
                tint = vec4<f32>(1.0, 0.5, 0.0, 0.0);
            } else if r >= 2.0 {
                tint = vec4<f32>(1.0, 1.0, 0.0, 0.0);
            } else if r >= 1.0 {
                tint = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            } else if r >= 0.5 {
                tint = vec4<f32>(0.0, 1.0, 1.0, 0.0);
            } else if r >= 0.1 {
                tint = vec4<f32>(0.0, 0.0, 1.0, 0.0);
            }
            if r >= 0.1 && rain.snow > 0.5 {
                tint = vec4<f32>(1.0, 0.0, 1.0, 0.0);
            }
        }
        textureStore(march_out, texel, tint);
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    // ★ THE FAR RAIN (W4.3) along this ray, from the near pass's end to the scene.
    let far_rain_here = far_rain(camera, ray_direction, rain_input.flags.y, scene_distance, clouds.pixel_rad);
    let eye_under_base = camera_height < cloud_floor_at(normalize(to_planet(camera)));
    if any(near_far < vec2<f32>(0.0)) || near_far.y < near_far.x {
        textureStore(
            march_out,
            texel,
            vec4<f32>(far_rain_here.light * view.exposure, far_rain_here.through),
        );
        textureStore(motion_out, texel, vec4<f32>(scene_distance, motion(uv, ray_direction, scene_distance), 0.0));
        return;
    }
    // The bench's view 10 draws no cloud; the ground keeps their shadows (the shadow map is marched apart).
    if clouds.debug == 10u {
        textureStore(march_out, texel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    let ray_origin = near_far.x * ray_direction + camera;
    // (The bench's view 16: the near march alone at the weather's finest level — the far/near switch's bench, 2026-12-19.)
    let mip_level = select(ray_mip_level(near_far.x, camera_height), 0.0, clouds.debug == 16u);
    // (The bench's `VD_CLOUDS_COST=jitterhold`: one jitter pattern every frame — the 64-frame cycle's share of the descent's
    // blinking cumulus, measured against the default.)
    @if(COST_JITTER_HOLD)
    let jitter_turn = 0.0;
    @if(!COST_JITTER_HOLD)
    let jitter_turn = 5.588238 * f32(clouds.frame % 64u);
    let jitter = interleaved_gradient_noise(vec2<f32>(texel) + jitter_turn);
    // (The bench's view 9 draws the near march alone; view 15 the far field alone, 2026-12-19, the far/near switch's bench.)
    let far = select(
        select(shape_far_weight(near_far.x * march_pixel_rad), 0.0, clouds.debug == 9u || clouds.debug == 16u),
        1.0,
        clouds.debug == 15u,
    );
    let marched = march_both(ray_origin, ray_direction, near_far, cos_theta, jitter, mip_level, far);
    var color = marched.color;
    var front_depth = scene_distance;
    // (The bench's view 14, Step 2's measure: red the steps in a layer that found no cloud, green the steps lit in a cloud,
    // blue the steps across gaps — each over 64, opaque.)
    if clouds.debug == 14u {
        textureStore(march_out, texel, vec4<f32>(marched.counts.yzx / 64.0, 0.0));
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    // (The probe views 1–8; from 9 the views draw the clouds.)
    if clouds.debug >= 1u && clouds.debug <= 8u {
        let p = marched.probe;
        var v = 0.0;
        switch clouds.debug {
            case 1u: { v = 1.0 - exp(-p.x); }
            case 2u: { v = 1.0 - exp(-p.y); }
            case 3u: { v = far; }
            case 4u: { v = max(p.w, 0.0); }
            case 5u: { v = mip_level / 10.0; }
            case 7u: { v = dot(color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * view.exposure; }
            case 8u: { v = p.z * 5.0; }
            default: { v = color.a; }
        }
        // (View 6: red the first cloud's distance, green the ray's end, both over 400 km.)
        if clouds.debug == 6u {
            let front = select(0.0, (near_far.x + marched.front_depth) / 4.0e5, marched.front_depth >= 0.0);
            textureStore(march_out, texel, vec4<f32>(front, near_far.y / 4.0e5, 0.0, 0.0));
            textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
            return;
        }
        textureStore(march_out, texel, vec4<f32>(vec3<f32>(v), 0.0));
        textureStore(motion_out, texel, vec4<f32>(scene_distance, 0.0, 0.0, 0.0));
        return;
    }
    if marched.front_depth >= 0.0 {
        front_depth = near_far.x + marched.front_depth;
        // ★ THE AIR IN FRONT (takram's `applyAerialPerspective`, Bruneton's sky radiance to a point): the cloud's light
        // through the air between and the air's own light over that stretch, by the vendored air's own march to the front
        // — the sky pass's, from the eye or from where the ray enters the air (step K5: the eye's tables held only for an
        // eye inside the air, and from orbit dimmed every cloud to a dark speck).
        let air = raymarch_atmosphere(camera, ray_direction, front_depth, settings.sky_max_samples, uv, RAY_TO_SURFACE);
        color = vec4<f32>(color.rgb * air.transmittance + air.inscattering * color.a, color.a);
    }
    // The far rain in front of the clouds for an eye under their base, behind them (over the scene) for one above.
    if far_rain_here.through < 1.0 {
        if eye_under_base {
            color = vec4<f32>(far_rain_here.light + far_rain_here.through * color.rgb, 1.0 - far_rain_here.through * (1.0 - color.a));
        } else {
            color = vec4<f32>(color.rgb + (1.0 - color.a) * far_rain_here.light, 1.0 - (1.0 - color.a) * far_rain_here.through);
        }
    }
    // Premultiplied: the composite lays the picture under by one less the alpha.
    textureStore(march_out, texel, vec4<f32>(color.rgb * view.exposure, 1.0 - color.a));
    textureStore(motion_out, texel, vec4<f32>(front_depth, motion(uv, ray_direction, front_depth), 0.0));
    // The flash's factor through the far rain in front, for an eye under the clouds' base.
    let through = select(1.0, far_rain_here.through, eye_under_base);
    store_flash(texel, size, marched.flash * through * view.exposure * FLASH_FACTOR_SCALE);
}

// The flash's factor at a texel — under the checkerboard into its whole 2 × 2 block, so a new strike's glow covers the view
// on its first frame (each texel's own the frame it is marched).
fn store_flash(texel: vec2<u32>, size: vec2<u32>, value: f32) {
    let v = vec4<f32>(value, 0.0, 0.0, 0.0);
    @if(!CHECKER)
    {
        textureStore(flash_out, texel, v);
    }
    @if(CHECKER)
    {
        let base = texel & vec2<u32>(~1u);
        for (var k = 0u; k < 4u; k++) {
            let at = min(base + vec2<u32>(k & 1u, k >> 1u), size - 1u);
            textureStore(flash_out, at, v);
        }
    }
}

// ★ THE CLOUDS IN THE SKY'S LIGHT (ruling B157): the air's sky-light cube (the engine filters it into the ground's and the
// water's sky light) drawn again with the clouds over the air — each texel the air's own (the vendored environment pass's
// read of the sky-view table, the same arithmetic) under the clouds along its ray from the eye, marched as the view's are
// (its footprint the cube texel's angle), through the air in front, unexposed — so the ground under an overcast takes the
// clouds' light in place of the open sky's blue, and the water reflects the clouds. No scene stops the ray (the ground
// does). Written, never read: MEASURED 2026-10-28, merely binding the engine's cube to read and write it (a pass that touched
// no texel) drew a veil with the cube's straight edges over the globe from orbit.
@group(0) @binding(57) var sky_light_cube: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn sky_light_clouds(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(sky_light_cube);
    if any(id.xy >= size) || id.z >= 6u {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    var ray_direction = sample_cube_dir(uv, id.z);
    // As the air's own environment pass: a cube map is left-handed.
    ray_direction.z = -ray_direction.z;
    // The air's own texel (the vendored environment pass's arithmetic).
    let air_eye = get_view_position();
    let sky = sample_sky_view_lut(length(air_eye), direction_world_to_atmosphere(ray_direction));
    textureStore(sky_light_cube, id.xy, id.z, vec4<f32>(sky, 1.0));
    // (The bench's `VD_CLOUDS_SKY_LIGHT=air`: the air's own texel alone, the control the pass must equal under clear sky.)
    @if(SKY_LIGHT_AIR_ONLY)
    return;
    ray_direction = normalize(ray_direction);
    march_pixel_rad = 0.5 * PI / f32(size.x);
    let camera = get_eye_position();
    // ★ ONLY THE SKY ABOVE THE EYE: the cube is one probe at the eye, and what the ground and the water read of it is the
    // sky over them — the rays that climb from the eye. A ray that falls sees the cloud deck from above (from orbit, the
    // whole planet's), light the probe would hand back to the ground under it (MEASURED 2026-10-28 from 8 000 km: a veil
    // over the globe, its edges the cube's faces, through the filter's coarse levels); those rays keep the air's own.
    if dot(ray_direction, camera) <= 0.0 {
        return;
    }
    let camera_height = length(camera) - atmosphere.inner_radius;
    let near_far = ray_near_far(camera, ray_direction);
    if any(near_far < vec2<f32>(0.0)) || near_far.y < near_far.x {
        return;
    }
    let ray_origin = near_far.x * ray_direction + camera;
    let mip_level = ray_mip_level(near_far.x, camera_height);
    let far = shape_far_weight(near_far.x * march_pixel_rad);
    let marched = march_both(
        ray_origin,
        ray_direction,
        near_far,
        dot(sun_direction(), ray_direction),
        0.5,
        mip_level,
        far,
    );
    var color = marched.color;
    if marched.front_depth >= 0.0 {
        let air = raymarch_atmosphere(
            camera,
            ray_direction,
            near_far.x + marched.front_depth,
            settings.sky_max_samples,
            uv,
            RAY_TO_SURFACE,
        );
        color = vec4<f32>(color.rgb * air.transmittance + air.inscattering * color.a, color.a);
    }
    textureStore(sky_light_cube, id.xy, id.z, vec4<f32>(sky * (1.0 - color.a) + color.rgb, 1.0));
}

// ★ THE RAIN HERE (WP4 slice W4.2, the weather design §18): what the near rain pass reads of the eye's place, once a frame —
// the rain falling round the eye (the share under rain times its rate there: the rain field's local mean, `rain_at` at the
// eye's own footprint), the snow's share at the eye's height, whether the eye stands under the clouds' base (the near drops
// fall only between the base and the ground; inside the cloud its own medium is the picture), and the light of a drop and of
// a flake. A DROP'S LIGHT: a falling drop refracts most of the sphere round it into the eye, so its radiance is close to the
// mean of its surroundings (Garg & Nayar 2004, "Detection and removal of rain from videos": about 0.94 of the environment's mean
// over the drop's ~165° view — a NAMED reading of their measurements, to verify at source) — here the overcast's own light
// from above (the sun's flux the cloud passes as diffuse light, the two-stream slab of the shadow map's column at the eye,
// `cloud_diffuse_transmittance`, and the clear sky's through the same slab) and the ground's below (its albedo under that
// light and the beam the cloud lets through), half and half. A FLAKE is a diffuse white body: its radiance the snow's albedo
// times the mean of the light from above and from the ground, over π.
struct RainHere {
    // x: the rain round the eye, mm/h; y: the snow's share; z: one under the clouds' base, nought inside or over them; w: the
    // eye's integration time, s.
    rain: vec4<f32>,
    // rgb: a drop's radiance, unexposed.
    drop: vec4<f32>,
    // rgb: a flake's radiance, unexposed.
    flake: vec4<f32>,
    // The eye's up (render space; w its height over the sea's level, m): where the sea's surface stops the near drops.
    eye: vec4<f32>,
    // ★ EACH KIND'S SHEETS (rain, then snow): the axis the drops move along relative to the eye (render space, unit; w their
    // speed along it, m/s) and the sheets' first cross direction (w the fall's scroll along the axis, m, wrapped).
    rain_axis: vec4<f32>,
    rain_across: vec4<f32>,
    snow_axis: vec4<f32>,
    snow_across: vec4<f32>,
    // ★ THE DROPS' LIGHT BY THE LINE OF SIGHT (ruling B404, slice R1: `rain_particles.wesl`): the sky's mean radiance over the eye
    // (the light from above over π) and the ground's under it; the star's beam the clouds let through to the eye and its
    // direction (render space).
    sky: vec4<f32>,
    ground: vec4<f32>,
    sun: vec4<f32>,
    sun_dir: vec4<f32>,
    // ★ THE FRESH SNOW AT THE EYE (ruling B407, the snow field and its drifts): its share of Overcast's layer at the four heights
    // of the fresh map (`clouds_media.wesl`'s `FRESH_HEIGHTS`), read back by the client for the drifts round the eye.
    fresh: vec4<f32>,
    // ★ THE STORM AT THE EYE (ruling B407, the lightning): the land's share of the place, the clouds' floor and their column's
    // top over the sea's level (m), read back by the client for the strikes round the eye.
    storm: vec4<f32>,
}
@group(0) @binding(63) var<storage, read_write> rain_here: RainHere;

// ★ WHAT THE CLIENT STATES TO THE RAIN EACH FRAME: the air's velocity relative to the eye (render space, m/s: the climate's
// wind at the eye less the eye's own motion; w the frame's wall seconds) and the planet's north axis in render space (the
// sheets' reference; w the eye's integration time, s).
struct RainInput {
    air: vec4<f32>,
    north: vec4<f32>,
    // x: one where the near rain may fall round the eye (the eye in the sky's body's own realm, over its water); y: where the near
    // pass ends and the far rain begins, m; z: the bench's held rate round the eye, mm/h (nought: the law's); w: one with the
    // rain drawn (the bench's `VD_RAIN=0` nought).
    flags: vec4<f32>,
}
@group(0) @binding(64) var<uniform> rain_input: RainInput;

// Garg & Nayar's drop: its radiance over its environment's mean (a named reading).
const DROP_OF_ENVIRONMENT: f32 = 0.94;
// Fresh snow's albedo (a named Earth reading: 0.8–0.9 in the visible, Warren 1982).
const SNOW_ALBEDO: f32 = 0.85;
// The diffuse field's mean slant cosine (the sky's light through a slab, a half's isotropic mean).
const DIFFUSE_MU: f32 = 0.5;
// ★ THE SHEETS' SCROLL WRAPS on a whole number of their cells along the axis (`rain.wesl`'s `CELL_ALONG_M` × its hash's
// period), so the pattern repeats exactly where it wraps.
const SCROLL_PERIOD_M: f32 = 307.2;

// ★ A KIND'S MEAN FALL SPEED, m/s, weighted as its streaks show (by the square of the size: a drop's share of the picture's
// light grows as D·min(D, pixel), the near drops' D²): the exponential spectrum `e^(−ΛD)` from its least visible size,
// eight steps of its weight (`rain_law.wesl`'s speeds).
fn fall_speed(lambda: f32, least_mm: f32, snow: bool) -> f32 {
    var sum = 0.0;
    var weight = 0.0;
    for (var i = 0; i < 8; i++) {
        let d = least_mm + (f32(i) + 0.5) * 1.0 / lambda;
        let w = d * d * exp(-lambda * (d - least_mm));
        let v = select(drop_speed(d), flake_speed(d), snow);
        sum += v * w;
        weight += w;
    }
    return sum / max(weight, 1.0e-12);
}

// A kind's sheets: the axis its drops move along relative to the eye and its first cross direction, from the air's
// velocity relative to the eye and the kind's fall `speed` down `up`; the scroll carried on from `last` by this frame.
fn sheets_of(up: vec3<f32>, speed: f32, last: f32) -> array<vec4<f32>, 2> {
    let motion = rain_input.air.xyz - up * speed;
    let v = length(motion);
    let axis = select(-up, motion / v, v > 1.0e-4);
    var reference = rain_input.north.xyz;
    if abs(dot(reference, axis)) > 0.9 {
        reference = normalize(cross(up, reference));
    }
    let across = normalize(cross(axis, reference));
    // (A scroll that is not a finite length restarts at nought, never carried on.)
    let carried = select(0.0, last, abs(last) < SCROLL_PERIOD_M);
    let scroll = (carried + min(v, 1.0e5) * rain_input.air.w) % SCROLL_PERIOD_M;
    return array<vec4<f32>, 2>(vec4<f32>(axis, v), vec4<f32>(across, scroll));
}

// The clouds' optical depth between a point and the star (the shadow map's depth beyond it), where the map was marched for this
// star; nought otherwise.
fn clouds_toward_sun(position: vec3<f32>) -> f32 {
    if dot(sun_direction(), cloud_shadow.light.xyz) > SAME_LIGHT {
        return cloud_shadow_column(cloud_shadow, cloud_shadow_map, atmosphere_lut_sampler, position, 0.0).x;
    }
    return 0.0;
}

// ★ THE LIGHT UNDER THE CLOUDS at a point (render space, planet-centred) whose clouds toward the star hold `tau`: the level
// irradiance from above (the star's flux the cloud passes as diffuse light by the two-stream slab, the clear sky's light through
// the same slab at the diffuse field's mean slant), on the ground (that and the beam the cloud lets through), and the mean
// radiance round the point (the light from above over π and the ground's under it, half and half).
struct UnderClouds {
    from_above: vec3<f32>,
    on_ground: vec3<f32>,
    environment: vec3<f32>,
}

fn under_clouds(position: vec3<f32>, tau: f32) -> UnderClouds {
    let up = normalize(position);
    let mu0 = max(dot(up, sun_direction()), 0.0);
    let g = water.light.x;
    let e_sun = sun_irradiance(position) * mu0;
    let t_beam = exp(-tau);
    let t_diffuse = cloud_diffuse_transmittance(tau, max(mu0, 1.0e-3), g);
    let tau_vertical = tau * mu0;
    let t_sky = cloud_diffuse_transmittance(tau_vertical / DIFFUSE_MU, DIFFUSE_MU, g) + exp(-tau_vertical / DIFFUSE_MU);
    var out: UnderClouds;
    out.from_above = e_sun * t_diffuse + sky_light(position) * t_sky;
    out.on_ground = out.from_above + e_sun * t_beam;
    out.environment = 0.5 * (out.from_above + GROUND_ALBEDO * out.on_ground) * RECIPROCAL_PI;
    return out;
}

// ★ THE FAR RAIN (WP4 slice W4.3, the weather design §18): the falling water under the clouds as a medium, from where the near
// pass's layers end (`RainInput.flags.y`) to the scene. Its extinction by geometric optics over the spectra (Q = 2): rain
// `0.365·R^0.63` km⁻¹ (Marshall & Palmer's second moment; Atlas 1953 measured visibility `11.6·R^−0.63` km against these
// numbers' 10.7), snow `3.912·S^0.66` km⁻¹ (Fujiyoshi et al. 1983) — each the place's share under rain times its rate's, the
// area's mean. The drops scatter, absorbing nearly nothing: the light they send toward the eye the star's beam under the clouds
// by their phase (Henyey–Greenstein at large drops' mean cosine 0.87, a NAMED reading of the geometric-optics limit, Hansen &
// Travis 1974) and the mean of the light round them. Log-spaced steps over the ray's stretch below the highest cloud base; only
// below the place's own base.
const RAIN_EXTINCTION_PER_KM: f32 = 0.365;
const RAIN_EXTINCTION_EXPONENT: f32 = 0.63;
const SNOW_EXTINCTION_PER_KM: f32 = 3.912;
const SNOW_EXTINCTION_EXPONENT: f32 = 0.66;
const RAIN_ASYMMETRY: f32 = 0.87;
// ★ THE DIFFRACTION'S HALF (2026-12-17, the sea stand: a bright veil toward the sun): half of a large drop's extinction (Q = 2,
// the extinction paradox; van de Hulst 1957) is diffraction inside about λ/D — half a milliradian — of straight ahead, light
// that reaches the eye from the drawn scene's own pixel; so the rain's medium is δ-scaled as the clouds' slab is (Joseph,
// Wiscombe & Weinman 1976): its extinction and scattering the other half, its phase the geometric part's own asymmetry
// `(g − f)/(1 − f)` = 0.74.
const RAIN_DIFFRACTION_SHARE: f32 = 0.5;
const FAR_RAIN_STEPS: i32 = 12;

struct FarRain {
    light: vec3<f32>,
    through: f32,
}

fn far_rain(camera: vec3<f32>, dir: vec3<f32>, from_m: f32, to_m: f32, footprint_rad: f32) -> FarRain {
    var out = FarRain(vec3<f32>(0.0), 1.0);
    // (The bench's `VD_RAIN=0`: no rain drawn at all, near or far — the control.)
    if rain_input.flags.w < 0.5 {
        return out;
    }
    // ★ THE STEPS SPAN THE RAIN'S OWN LAYER (2026-12-17, the sea stand: a sharp ring in the sky): the falling water stands under
    // the clouds' base, so the ray is walked only from the eye to where it leaves the base over the eye (the eye's own floor's
    // sphere; a far place's higher base registered) — walked to the shell's top, a whole log step left the layer at once as the
    // view steepened, a jump in the veil along one elevation.
    let top_r = atmosphere.inner_radius + max(cloud_floor_at(normalize(to_planet(camera))), 1.0);
    let top = sphere_crossings(camera, dir, vec4<f32>(top_r, 0.0, 0.0, 0.0));
    var a = max(from_m, 1.0);
    var b = to_m;
    if top.second.x < 0.0 {
        return out;
    }
    if length(camera) > top_r {
        a = max(a, top.first.x);
    }
    b = min(b, top.second.x);
    // ★ THE SEA'S SURFACE STOPS THE RAY (2026-12-17, the sea stand): the water is drawn after the depth the march reads, so a ray
    // that meets the sea would run on through the planet; it stops at the sea's level (the ground stops it in the depth).
    let sea = sphere_crossings(camera, dir, vec4<f32>(atmosphere.inner_radius, 0.0, 0.0, 0.0));
    if sea.first.x > 0.0 {
        b = min(b, sea.first.x);
    }
    if b <= a {
        return out;
    }
    let ratio = pow(b / a, 1.0 / f32(FAR_RAIN_STEPS));
    let g_geometric = (RAIN_ASYMMETRY - RAIN_DIFFRACTION_SHARE) / (1.0 - RAIN_DIFFRACTION_SHARE);
    let phase = henyey_greenstein(vec2<f32>(g_geometric), dot(dir, sun_direction())).x;
    var s0 = a;
    for (var i = 0; i < FAR_RAIN_STEPS; i++) {
        let s1 = s0 * ratio;
        let s = sqrt(s0 * s1);
        let p = camera + dir * s;
        let planet = to_planet(p);
        let n = normalize(planet);
        let height = length(p) - atmosphere.inner_radius;
        if height < cloud_floor_at(n) {
            let rain = rain_mapped(planet);
            if rain.share > 0.0 {
                let rate = max(rain.rate_mm_h, 1.0e-6);
                var sigma = (1.0 - RAIN_DIFFRACTION_SHARE) * rain.share * 1.0e-3 * mix(
                    RAIN_EXTINCTION_PER_KM * pow(rate, RAIN_EXTINCTION_EXPONENT),
                    SNOW_EXTINCTION_PER_KM * pow(rate, SNOW_EXTINCTION_EXPONENT),
                    rain.snow,
                );
                // (The bench's `VD_RAIN_HAZE=overcast`: Overcast's own haze, `haze_density × storm² × lerp(1, 0.6, snowy)` a
                // metre of rain-filled air, its storm from 0.55 (0.85 in snow) at the lightest rain to one at a downpour.)
                @if(OVERCAST_HAZE)
                {
                    let heavy = clamp(sqrt(rate / 10.0), 0.0, 1.0);
                    let storm = mix(mix(0.55, 0.85, rain.snow), 1.0, heavy);
                    sigma = rain.share * 0.04 * storm * storm * mix(1.0, 0.6, rain.snow);
                }
                let t = exp(-sigma * (s1 - s0));
                let tau = clouds_toward_sun(p);
                let source = sun_irradiance(p) * exp(-tau) * phase + under_clouds(p, tau).environment;
                out.light += out.through * (1.0 - t) * source;
                out.through *= t;
            }
        }
        s0 = s1;
    }
    return out;
}

// The fresh snow's footprint at the eye, m: the fresh map's own texel near the eye (the cover map's finest).
const FRESH_EYE_FOOTPRINT_M: f32 = 2000.0;

// ★ THE CLOUD THE EYE'S RAIN FALLS FROM (2026-12-19, WP6's high view: drops and streaks fell round an eye under a clear blue
// sky, in a gap between cumulus under the layer's mean top). The water falls out of a cloud, so the drops round the eye came
// from the drawn cloud upstream of their fall: the line from the eye against the drops' motion (`axis`, the fall and the
// air's carry), walked from the low and middle layers' lowest base to their highest top over the eye ([`layers_reach`]) through
// the same media the march draws (the high layer's ice does not rain). The share of that line's light the cloud stops,
// `1 − e^(−τ)`, is the share of the eye's falling water that has a cloud to fall from — nought in a gap, one under a cloud's
// core, between the two over a cloud's thin edge (no step as the eye passes under its rim).
const EYE_RAIN_STEPS: i32 = 24;

fn cloud_over_eye(camera: vec3<f32>, axis: vec3<f32>) -> f32 {
    let up = normalize(camera);
    let from_dir = -axis;
    let mu = dot(from_dir, up);
    if mu <= 0.05 {
        return 0.0;
    }
    let n = normalize(to_planet(camera));
    var reach = layers_reach(cloud_floor_at(n), cloud_column_at(n));
    @if(CLOUD_FORM)
    {
        reach = form_reach(cloud_floor_at(n), cloud_column_at(n), cloud_capped_at(n), cloud_adiabatic_at(n));
    }
    let height = length(camera) - atmosphere.inner_radius;
    if height >= reach.y {
        return 0.0;
    }
    let start = max(reach.x - height, 0.0) / mu;
    let step = ((reach.y - height) / mu - start) / f32(EYE_RAIN_STEPS);
    var tau = 0.0;
    for (var i = 0; i < EYE_RAIN_STEPS; i++) {
        let position = camera + from_dir * (start + (f32(i) + 0.5) * step);
        let planet = to_planet(position);
        let here = here_of(planet);
        @if(CLOUD_FORM)
        {
            form_readings(normalize(planet));
        }
        let place = place_at(planet, here);
        let weather = sample_weather(
            place,
            length(position) - atmosphere.inner_radius,
            here.layers,
            0.0,
            vec4<f32>(1.0, 1.0, 0.0, 0.0),
            layer_coverage_at(planet, here, 0.0),
        );
        let media = sample_media(weather, place, 0.0, 0.5, step, here_land(here));
        tau += media.extinction * step;
    }
    return tau;
}

@compute @workgroup_size(1, 1, 1)
fn rain_here_now() {
    var out: RainHere;
    let camera = get_eye_position();
    let p = to_planet(camera);
    let n = normalize(p);
    let height = length(camera) - atmosphere.inner_radius;
    let rain = rain_mapped(p);
    let air = full_bilinear(cloud_air_tex, floor_uv(n));
    // ★ THE EYE IN THE FALLING WATER (2026-12-17, the snow stand's film): the precipitation forms in the cloud and falls out of
    // its base, so it stands round an eye under the cloud's mean top — under its base or inside it (an eye on a mountain in the
    // cloud stands in falling snow); over the top, none (it read under the base alone, and a slope inside the cloud drew no flake
    // while the valley under it whitened).
    let under = height < cloud_floor_at(n) + cloud_column_at(n).y && rain_input.flags.x > 0.5;
    let up = normalize(camera);
    let snow = snow_share(air, height);
    // Each kind's sheets, their scroll carried on from the frame before (their sizes at the place's rate, as before the cloud's
    // share).
    let r = max(select(rain.share * rain.rate_mm_h, rain_input.flags.z, rain_input.flags.z > 0.0), 1.0e-3);
    let rain_sheets = sheets_of(up, fall_speed(rain_lambda(r), DROP_LEAST_MM, false), rain_here.rain_across.w);
    let snow_sheets = sheets_of(up, fall_speed(snow_lambda(r), FLAKE_LEAST_MM, true), rain_here.snow_across.w);
    // ★ Only the water with a cloud to fall from ([`cloud_over_eye`], along the kind the eye's fall mostly is).
    let fall_axis = select(rain_sheets[0].xyz, snow_sheets[0].xyz, snow >= 0.5);
    let from_cloud = select(0.0, 1.0 - exp(-cloud_over_eye(camera, fall_axis)), under && rain.share > 0.0);
    // (The bench's hold, `VD_RAIN_HOLD_MM_H`: the rain round the eye at a stated rate, the drawing judged at any rate.)
    let rate = select(rain.share * rain.rate_mm_h * from_cloud, rain_input.flags.z, rain_input.flags.z > 0.0);
    out.rain = vec4<f32>(rate, snow, select(0.0, 1.0, under), rain_input.north.w);
    let light = under_clouds(camera, clouds_toward_sun(camera));
    out.drop = vec4<f32>(DROP_OF_ENVIRONMENT * light.environment, 1.0);
    out.flake = vec4<f32>(SNOW_ALBEDO * 0.5 * (light.on_ground + GROUND_ALBEDO * light.on_ground) * RECIPROCAL_PI, 1.0);
    out.eye = vec4<f32>(up, height);
    let tau_sun = clouds_toward_sun(camera);
    out.sky = vec4<f32>(light.from_above * RECIPROCAL_PI, 1.0);
    // A white surface's radiance under the clouds here: the light the drops and flakes are seen in (Overcast's scene light).
    out.ground = vec4<f32>(light.on_ground * RECIPROCAL_PI, 1.0);
    out.sun = vec4<f32>(sun_irradiance(camera) * exp(-tau_sun), 1.0);
    out.sun_dir = vec4<f32>(sun_direction(), 0.0);
    out.rain_axis = rain_sheets[0];
    out.rain_across = rain_sheets[1];
    out.snow_axis = snow_sheets[0];
    out.snow_across = snow_sheets[1];
    out.fresh = fresh_snow_over(p, FRESH_EYE_FOOTPRINT_M);
    let floor_m = cloud_floor_at(n);
    out.storm = vec4<f32>(land_share(p), floor_m, floor_m + cloud_column_at(n).y, 0.0);
    rain_here = out;
}

// ★ A TEXEL'S MOTION (takram's velocity): the point `distance` metres along its ray, a point on the planet, carried into last
// frame's render space by the planet's step and projected by last frame's unjittered camera; this uv less last frame's.
fn motion(uv: vec2<f32>, ray_direction: vec3<f32>, distance: f32) -> vec2<f32> {
    let now = view.world_position + ray_direction * distance;
    let last = clouds.last_from_now * vec4<f32>(now, 1.0);
    let clip = clouds.last_clip_from_world * vec4<f32>(last.xyz / last.w, 1.0);
    let last_uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    return uv - last_uv;
}
