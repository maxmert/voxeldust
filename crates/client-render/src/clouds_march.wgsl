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
// sun (K3, `clouds_shadow.wgsl`, read by `bevy_pbr::atmosphere::cloud_shadow`); every texel marched each frame
// (their temporal antialiasing mode, not their 4 × 4 upscale — sixteen frames of latency would ghost at a flight's speed),
// the jitter the interleaved gradient noise of the texel moved each frame (their spatio-temporal blue noise), each texel's
// front depth and its motion written for `clouds_resolve.wgsl`; no screen derivatives in a compute stage, so the weather's
// level comes from the texel's footprint at the ray's start.

#import bevy_pbr::atmosphere::{
    bindings::{atmosphere, settings, view, lights, atmosphere_lut_sampler},
    types::CloudShadow,
    cloud_shadow::cloud_shadow_optical_depth,
    functions::{get_eye_position, sample_transmittance_lut, raymarch_atmosphere, RAY_TO_SURFACE},
    bruneton_functions::ray_intersects_ground,
}

#import vd_clouds::media::{
    MIN_HEIGHT, MAX_HEIGHT, MIN_LAYER_HEIGHTS, MAX_LAYER_HEIGHTS, LOCAL_WEATHER_REPEAT, WEATHER_SIZE, remap_clamped, globe,
    inside_layer_intervals, sample_weather, sample_media, layer_coverage, climate_cover,
}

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
}

@group(0) @binding(20) var<uniform> clouds: Clouds;
@group(0) @binding(23) var scene_depth: texture_depth_2d;
@group(0) @binding(24) var march_out: texture_storage_2d<rgba16float, write>;
// Each texel's front depth (x, metres) and its motion on the screen since the frame before (y, z: this uv less last frame's).
@group(0) @binding(28) var motion_out: texture_storage_2d<rgba16float, write>;
// ★ THE BEER SHADOW MAP (step K3, `clouds_shadow.wgsl`) and its statement: the shadow of the clouds beyond the short march
// toward the sun.
@group(0) @binding(29) var cloud_shadow_map: texture_2d_array<f32>;
@group(0) @binding(30) var<uniform> cloud_shadow: CloudShadow;
// ★ THE SKY'S LIGHT AT EVERY CLOUD (step K5, `clouds_sky.wgsl`): a level surface's irradiance by the sun's elevation's sine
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
// A light this near the shadow map's own light is that light (the vendored reader's `CLOUD_SHADOW_SAME_LIGHT`).
const SAME_LIGHT: f32 = 0.99999;

// The planet's frame of a render-space vector.
fn to_planet(v: vec3<f32>) -> vec3<f32> {
    return (clouds.planet_from_render * vec4<f32>(v, 0.0)).xyz;
}

fn henyey_greenstein(g: vec2<f32>, cos_theta: f32) -> vec2<f32> {
    let g2 = g * g;
    return RECIPROCAL_PI4 * ((1.0 - g2) / max(vec2<f32>(1.0e-7), pow(1.0 + g2 - 2.0 * g * cos_theta, vec2<f32>(1.5))));
}

// Two Henyey–Greenstein lobes, their anisotropy attenuated by `attenuation` (as Frostbite attenuates the phase).
fn phase_function(cos_theta: f32, attenuation: f32) -> f32 {
    let weights = vec2<f32>(1.0 - SCATTER_ANISOTROPY_MIX, SCATTER_ANISOTROPY_MIX);
    return dot(henyey_greenstein(SCATTER_ANISOTROPY * attenuation, cos_theta), weights);
}

// The optical depth along a short secondary ray from `origin` (render space, planet-centred) in `direction`, and how far it
// marched (takram's `rayDistance` out-parameter: the shadow map adds the clouds beyond it).
struct SecondaryMarch {
    optical_depth: f32,
    distance: f32,
}

fn march_optical_depth(origin: vec3<f32>, direction: vec3<f32>, max_iterations: i32, mip_level: f32, jitter: f32) -> SecondaryMarch {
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
        let g = globe(planet);
        let height = length(position) - atmosphere.bottom_radius;
        let weather = sample_weather(g, height, mip_level, vec4<f32>(1.0), layer_coverage(planet, mip_level));
        let media = sample_media(weather, planet, g, mip_level, jitter);
        optical_depth += media.extinction * step_size;
        next_distance += step_size;
        step_size *= SECONDARY_STEP_SCALE;
    }
    return SecondaryMarch(optical_depth, next_distance);
}

// ★ MULTIPLE SCATTERING (Wrenninge et al. 2013, as takram writes it): octaves each attenuated, contributing and flattening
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

// The sky table's rows and its top row's height (`clouds_sky.wgsl`).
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
    let row = clamp((r - atmosphere.bottom_radius) / SKY_TABLE_TOP_M, 0.0, 1.0) * (SKY_TABLE_HEIGHTS - 1.0) + 0.5;
    return textureSampleLevel(sky_table, atmosphere_lut_sampler, vec2<f32>(x, row) / size, 0.0).rgb;
}

// The light bounced from the ground under a sample (takram's `approximateRadianceFromGround`).
fn radiance_from_ground(position: vec3<f32>, normal: vec3<f32>, height: f32, mip_level: f32, jitter: f32) -> vec3<f32> {
    let optical_depth = march_optical_depth(position, -normal, MAX_ITERATION_COUNT_TO_GROUND, mip_level, jitter).optical_depth;
    let ground = position - normal * height;
    let sun = sun_irradiance(ground) * max(dot(normal, sun_direction()), 0.0);
    // takram's coverage share of the sun on the ground, the climate's cover there (C1).
    let irradiance = sky_light(ground) + (1.0 - climate_cover(to_planet(ground))) * sun;
    return GROUND_ALBEDO * RECIPROCAL_PI * irradiance * exp(-optical_depth);
}

// ★ THE LAYER'S CROSSING (step K5): from far off takram's perspective step (a hundredth of the distance) outgrows a layer —
// from orbit a 4 km step jumps the 1.5 km low band and leaves sparse specks — so a step is held to a share of the ray's
// crossing of the band it is in (`mu` the ray's sine of elevation there, held off nought at a grazing ray). From the ground
// takram's own step is the shorter.
const LAYER_SAMPLES: f32 = 8.0;
const GRAZING_MU: f32 = 0.05;

fn layer_step(height: f32, mu: f32) -> f32 {
    let thickness = select(
        MAX_LAYER_HEIGHTS.z - MIN_LAYER_HEIGHTS.z,
        MAX_LAYER_HEIGHTS.y - MIN_LAYER_HEIGHTS.x,
        height < MAX_LAYER_HEIGHTS.y,
    );
    return thickness / (LAYER_SAMPLES * max(abs(mu), GRAZING_MU));
}

struct MarchResult {
    color: vec4<f32>,
    front_depth: f32,
}

fn march_clouds(
    ray_origin: vec3<f32>,
    ray_direction: vec3<f32>,
    near_far: vec2<f32>,
    cos_theta: f32,
    jitter: f32,
    ray_start_texels_per_pixel: f32,
) -> MarchResult {
    var radiance_integral = vec3<f32>(0.0);
    var transmittance_integral = 1.0;
    var weighted_distance_sum = 0.0;
    var transmittance_sum = 0.0;
    let max_ray_distance = near_far.y - near_far.x;
    var step_size = MIN_STEP_SIZE + (PERSPECTIVE_STEP_SCALE - 1.0) * near_far.x;
    var ray_distance = step_size * jitter * 2.0;
    for (var i = 0; i < MAX_ITERATION_COUNT; i++) {
        if ray_distance > max_ray_distance {
            break;
        }
        let position = ray_distance * ray_direction + ray_origin;
        let height = length(position) - atmosphere.bottom_radius;
        let mip_level = log2(max(1.0, ray_start_texels_per_pixel + ray_distance * 1.0e-5));
        if inside_layer_intervals(height) {
            step_size *= PERSPECTIVE_STEP_SCALE;
            ray_distance += mix(step_size, MAX_STEP_SIZE, min(1.0, mip_level));
            continue;
        }
        let crossing = layer_step(height, dot(ray_direction, position) / (height + atmosphere.bottom_radius));
        let planet = to_planet(position);
        let g = globe(planet);
        let weather = sample_weather(g, height, mip_level, vec4<f32>(1.0), layer_coverage(planet, mip_level));
        if !any(weather.density > vec4<f32>(MIN_DENSITY)) {
            step_size *= PERSPECTIVE_STEP_SCALE;
            ray_distance += min(mix(step_size, MAX_STEP_SIZE, min(1.0, mip_level)), crossing);
            continue;
        }
        let step = min(step_size, crossing);
        let media = sample_media(weather, planet, g, mip_level, jitter);
        if media.extinction > MIN_EXTINCTION {
            let sun = sun_irradiance(position);
            let surface_normal = normalize(position);
            let to_sun = march_optical_depth(position, sun_direction(), MAX_ITERATION_COUNT_TO_SUN, mip_level, jitter);
            var optical_depth = to_sun.optical_depth;
            // ★ THE CLOUDS FARTHER TOWARD THE SUN, from the Beer shadow map (takram's `sampleShadowOpticalDepth`; their
            // filter at a low sun not yet), where the map was marched for this sun.
            if height < cloud_shadow.top_height && dot(sun_direction(), cloud_shadow.sun.xyz) > SAME_LIGHT {
                optical_depth += cloud_shadow_optical_depth(
                    cloud_shadow,
                    cloud_shadow_map,
                    atmosphere_lut_sampler,
                    position,
                    get_eye_position(),
                    to_sun.distance,
                );
            }
            var radiance = sun * approximate_multiple_scattering(optical_depth, cos_theta);
            // takram's fudge for the light from the ground.
            if height < MAX_LAYER_HEIGHTS.y && mip_level < 0.5 {
                radiance += radiance_from_ground(position, surface_normal, height, mip_level, jitter)
                    * RECIPROCAL_PI4 * GROUND_BOUNCE_SCALE;
            }
            // takram's crude approximation of the sky's gradient, over the sky's light at the sample.
            let sky_gradient = dot(weather.height_fraction * 0.5 + 0.5, media.weight);
            radiance += sky_light(position) * TAKRAM_SKY_SCALAR * RECIPROCAL_PI4 * sky_gradient * SKY_LIGHT_SCALE;
            radiance *= media.scattering;
            radiance *= 1.0 - POWDER_SCALE * exp(-media.extinction * POWDER_EXPONENT);
            // The energy-conserving step (Hillaire 2016, 5.6.3).
            let transmittance = exp(-media.extinction * step);
            let clamped = max(media.extinction, 1.0e-7);
            radiance_integral += transmittance_integral * (radiance - radiance * transmittance) / clamped;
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
    result.front_depth = select(-1.0, weighted_distance_sum / transmittance_sum, transmittance_sum > 0.0);
    result.color = vec4<f32>(radiance_integral, remap_clamped(transmittance_integral, 1.0, MIN_TRANSMITTANCE));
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

// The interleaved gradient noise (Jimenez 2014): the march's jitter at a texel.
fn interleaved_gradient_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(march_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let at = clouds.view_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    let ray_direction = normalize((clouds.world_from_view * vec4<f32>(normalize(at.xyz / at.w), 0.0)).xyz);
    let camera = get_eye_position();
    let camera_r = length(camera);
    let camera_height = camera_r - atmosphere.bottom_radius;
    let cos_theta = dot(sun_direction(), ray_direction);
    let bottom = atmosphere.bottom_radius;
    let crossings = sphere_crossings(camera, ray_direction, bottom + vec4<f32>(0.0, MIN_HEIGHT, MAX_HEIGHT, 0.0));
    let mu = dot(camera, ray_direction) / camera_r;
    let hits_ground = mu < 0.0 && camera_r * camera_r * (mu * mu - 1.0) + bottom * bottom >= 0.0;
    // takram's `getRayNearFar`.
    var near_far: vec2<f32>;
    if camera_height < MIN_HEIGHT {
        if hits_ground {
            near_far = vec2<f32>(-1.0);
        } else {
            near_far = vec2<f32>(crossings.second.y, min(crossings.second.z, MAX_RAY_DISTANCE));
        }
    } else if camera_height < MAX_HEIGHT {
        near_far = vec2<f32>(0.0, select(crossings.second.z, crossings.first.y, hits_ground));
    } else {
        near_far = vec2<f32>(crossings.first.z, select(crossings.second.z, crossings.first.y, hits_ground));
    }
    // ★ THE SCENE STOPS THE RAY: the render picture's depth at this ray (reversed: nought is the sky).
    let depth = textureLoad(scene_depth, vec2<i32>(uv * vec2<f32>(textureDimensions(scene_depth))), 0);
    if depth > 0.0 {
        let hit = view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        near_far.y = min(near_far.y, length(hit.xyz / hit.w));
    }
    // The scene's own distance along the ray, or far past the clouds where the ray meets the sky: where the texel's motion is
    // read when it holds no cloud.
    var scene_distance = 1.0e7;
    if depth > 0.0 {
        let hit = view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        scene_distance = length(hit.xyz / hit.w);
    }
    if any(near_far < vec2<f32>(0.0)) || near_far.y < near_far.x {
        textureStore(march_out, id.xy, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(motion_out, id.xy, vec4<f32>(scene_distance, motion(uv, ray_direction, scene_distance), 0.0));
        return;
    }
    let ray_origin = near_far.x * ray_direction + camera;
    // ★ THE WEATHER'S LEVEL at the ray's start: the texel's footprint there in the local weather's texels (takram reads the
    // screen's derivatives of the same coordinates), faded in with the camera's height as theirs is.
    let face_m = 0.5 * PI * bottom;
    let footprint_texels = near_far.x * clouds.pixel_rad / face_m * LOCAL_WEATHER_REPEAT.x * WEATHER_SIZE;
    var mip_level = 0.5 * log2(max(1.0, footprint_texels * footprint_texels * 0.1)) * MIP_LEVEL_SCALE;
    mip_level = mix(0.0, mip_level, min(1.0, 0.2 * camera_height / MAX_HEIGHT));
    let jitter = interleaved_gradient_noise(vec2<f32>(id.xy) + 5.588238 * f32(clouds.frame % 64u));
    let marched = march_clouds(ray_origin, ray_direction, near_far, cos_theta, jitter, pow(2.0, mip_level));
    var color = marched.color;
    var front_depth = scene_distance;
    if marched.front_depth >= 0.0 {
        front_depth = near_far.x + marched.front_depth;
        // ★ THE AIR IN FRONT (takram's `applyAerialPerspective`, Bruneton's sky radiance to a point): the cloud's light
        // through the air between and the air's own light over that stretch, by the vendored air's own march to the front
        // — the sky pass's, from the eye or from where the ray enters the air (step K5: the eye's tables held only for an
        // eye inside the air, and from orbit dimmed every cloud to a dark speck).
        let air = raymarch_atmosphere(camera, ray_direction, front_depth, settings.sky_max_samples, uv, RAY_TO_SURFACE);
        color = vec4<f32>(color.rgb * air.transmittance + air.inscattering * color.a, color.a);
    }
    // Premultiplied: the composite lays the picture under by one less the alpha.
    textureStore(march_out, id.xy, vec4<f32>(color.rgb * view.exposure, 1.0 - color.a));
    textureStore(motion_out, id.xy, vec4<f32>(front_depth, motion(uv, ray_direction, front_depth), 0.0));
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
