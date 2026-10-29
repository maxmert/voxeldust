// ★ THE CLOUDS' BEER SHADOW MAP (ruling B132; takram's three-clouds, MIT, © 2024 Shota Matsuda — `shadow.frag`, its
// `structuredSampling.glsl` after Bowles & Zimmermann's structured volume sampling, and `CascadedShadowMaps.ts`;
// THIRD_PARTY_NOTICES.md): each texel of each cascade's square marches the shadowing layers along the line toward the sun
// through it, from where that line meets their top, and stores what the readers need for the optical depth at any point of
// the line (`bevy_pbr::atmosphere::cloud_shadow`): the transmittance-weighted front, the mean extinction, the optical depth
// and its tail. Ported as written with their defaults (cascades of 512², fifty steps of 100–1 000 m, the low and middle layers
// shadowing between 750 and 2 200 m; the cascades' count and splits by ruling B153). What differs: no temporal jitter and so no shadow resolve (their structured
// sampling is stable by itself; the resolve is K3's second half if the look asks for it), the front stored in kilometres (a
// half float's 65 504 would drop a low sun's fronts), the line found in the planet's own frame from the square's centre and
// axes the prepare states (their light camera's inverse matrices), and the squares concentric round the eye on a lattice
// that stands on the planet, so a cascade is marched again only when its square or the sun moved (theirs: every frame).

#import bevy_pbr::atmosphere::types::CloudShadow
#import vd_clouds::media::{
    place_now, inside_layer_intervals, sample_weather, sample_media, layer_coverage, footprint_cover, footprint_optical_depth,
    land_share, LOCAL_WEATHER_REPEAT, WEATHER_SIZE, HALF_PI,
}

@group(0) @binding(0) var<uniform> shadow: CloudShadow;
@group(0) @binding(1) var shadow_out: texture_storage_2d_array<rgba16float, write>;
// The cascades marched this frame (x: one bit a cascade); the others keep what they hold, which is still their own (the
// prepare marks a cascade whenever its square or the sun moved).
@group(0) @binding(2) var<uniform> march_mask: vec4<u32>;

// The shadow's march (`qualityPresets`' `shadow` defaults) and the readers' tail (`ShadowMaterial`'s `opticalDepthTailScale`).
const MAX_ITERATION_COUNT: i32 = 50;
const MIN_STEP_SIZE: f32 = 100.0;
const MAX_STEP_SIZE: f32 = 1000.0;
const MIN_DENSITY: f32 = 1.0e-5;
const MIN_EXTINCTION: f32 = 1.0e-5;
const MIN_TRANSMITTANCE: f32 = 1.0e-4;
const OPTICAL_DEPTH_TAIL_SCALE: f32 = 2.0;
// The layers that cast shadows (`CloudLayers.DEFAULT`'s `shadow`: the low and the middle layer).
const SHADOW_LAYER_MASK: vec4<f32> = vec4<f32>(1.0, 1.0, 0.0, 0.0);
// ★ EACH CASCADE'S WEATHER LEVEL (ruling B153; `shadow.frag`'s `mipLevels` were takram's three cascades' 0, 0.5, 1): the
// march's own rule (`clouds_march.wgsl`) for a footprint of the cascade's texel, so any number of cascades reads the weather
// at the level its texel spans.
fn texel_weather_level(texel_m: f32) -> f32 {
    let footprint_texels = texel_m / (HALF_PI * shadow.bottom_radius) * LOCAL_WEATHER_REPEAT.x * WEATHER_SIZE;
    return 0.5 * log2(max(1.0, footprint_texels * footprint_texels * 0.1));
}
// The jitter's middle: one structure plane for every texel (no temporal jitter).
const JITTER: f32 = 0.5;

// GLSL's `mod`: x − y·⌊x / y⌋, never negative for a positive y.
fn glsl_mod(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

// ★ THE STRUCTURE'S NORMAL (takram's `getStructureNormal`): the icosahedron's vertices round the direction, sorted, weighted
// by a sharp exponential of their alignment, one chosen by the jitter.
fn structure_normal(direction: vec3<f32>, jitter: f32) -> vec3<f32> {
    let a = 0.85065080835204;
    let b = 0.5257311121191336;
    let k_t = 0.6180339887498948;
    let k_t2 = 0.38196601125010515;
    let abs_d = abs(direction);
    let selector1 = dot(abs_d, vec3<f32>(1.0, k_t2, -k_t));
    let selector2 = dot(abs_d, vec3<f32>(-k_t, 1.0, k_t2));
    let selector3 = dot(abs_d, vec3<f32>(k_t2, -k_t, 1.0));
    let octant = sign(direction);
    var v1 = select(vec3<f32>(-b, 0.0, a), vec3<f32>(a, b, 0.0), selector1 > 0.0) * octant;
    var v2 = select(vec3<f32>(a, -b, 0.0), vec3<f32>(0.0, a, b), selector2 > 0.0) * octant;
    var v3 = select(vec3<f32>(0.0, a, -b), vec3<f32>(b, 0.0, a), selector3 > 0.0) * octant;
    // Sort by the alignment with (0.5, 0.5, 1) (takram's `sortVertices`).
    let base = vec3<f32>(0.5, 0.5, 1.0);
    if dot(v1, base) > dot(v2, base) {
        let t = v1;
        v1 = v2;
        v2 = t;
    }
    if dot(v2, base) > dot(v3, base) {
        let t = v2;
        v2 = v3;
        v3 = t;
    }
    if dot(v1, base) > dot(v2, base) {
        let t = v1;
        v1 = v2;
        v2 = t;
    }
    let w = exp(vec3<f32>(dot(v1, direction), dot(v2, direction), dot(v3, direction)) * 40.0);
    let weights = w / (w.x + w.y + w.z);
    if jitter < weights.x {
        return v1;
    }
    if jitter < weights.x + weights.y {
        return v2;
    }
    return v3;
}

// ★ THE MARCH (takram's `marchClouds` in `shadow.frag`): `origin` and `direction` in the planet's frame; returns the front's
// distance (metres), the mean extinction, the optical depth and its tail.
// `footprint_m` the cascade's texel, metres (C5: the shape's expected value past it).
fn march_shadow(
    origin: vec3<f32>,
    direction: vec3<f32>,
    max_ray_distance: f32,
    mip_level: f32,
    footprint_m: f32,
) -> vec4<f32> {
    let normal = structure_normal(direction, JITTER);
    let period = clamp(max_ray_distance / f32(MAX_ITERATION_COUNT), MIN_STEP_SIZE, MAX_STEP_SIZE);
    let n_dot_d = dot(direction, normal);
    let step_size = period / abs(n_dot_d);
    var ray_distance = -glsl_mod(dot(origin, normal), period) / n_dot_d;
    if ray_distance < 0.0 {
        ray_distance += step_size;
    }
    var extinction_sum = 0.0;
    var max_optical_depth = 0.0;
    var max_optical_depth_tail = 0.0;
    var transmittance_integral = 1.0;
    var weighted_distance_sum = 0.0;
    var transmittance_sum = 0.0;
    var sample_count = 0;
    for (var i = 0; i < MAX_ITERATION_COUNT; i++) {
        if ray_distance > max_ray_distance {
            break;
        }
        let position = ray_distance * direction + origin;
        let height = length(position) - shadow.bottom_radius;
        if inside_layer_intervals(height) {
            ray_distance += step_size;
            continue;
        }
        let place = place_now(position);
        let weather = sample_weather(place, height, mip_level, SHADOW_LAYER_MASK, layer_coverage(position, mip_level));
        if any(weather.density > vec4<f32>(MIN_DENSITY)) {
            let media = sample_media(weather, place, mip_level, JITTER, footprint_m, land_share(position));
            if media.extinction > MIN_EXTINCTION {
                extinction_sum += media.extinction;
                max_optical_depth += media.extinction * step_size;
                transmittance_integral *= exp(-media.extinction * step_size);
                weighted_distance_sum += ray_distance * transmittance_integral;
                transmittance_sum += transmittance_integral;
                sample_count++;
            }
        }
        if transmittance_integral <= MIN_TRANSMITTANCE {
            // The tail beyond the least transmittance (takram's estimate).
            max_optical_depth_tail = min(
                OPTICAL_DEPTH_TAIL_SCALE * step_size * exp(f32(1 - sample_count)),
                step_size * 0.5,
            );
            break;
        }
        ray_distance += step_size;
    }
    if sample_count == 0 {
        return vec4<f32>(max_ray_distance, 0.0, 0.0, 0.0);
    }
    let front_depth = min(weighted_distance_sum / transmittance_sum, max_ray_distance);
    return vec4<f32>(front_depth, extinction_sum / f32(sample_count), max_optical_depth, max_optical_depth_tail);
}

@compute @workgroup_size(8, 8, 1)
fn march_shadow_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(shadow_out);
    if any(id.xy >= size) || id.z >= shadow.count || (march_mask.x & (1u << id.z)) == 0u {
        return;
    }
    // ★ THE TEXEL'S LINE: the point of the square under it (the readers' uv, inverted), then the planet's frame.
    let square = shadow.cascades[id.z];
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let across = (uv - 0.5) * 2.0 * square.w;
    let point_render = square.xyz + shadow.right.xyz * across.x - shadow.up.xyz * across.y;
    let point = (shadow.planet_from_render * vec4<f32>(point_render, 0.0)).xyz;
    let sun = normalize((shadow.planet_from_render * vec4<f32>(shadow.sun.xyz, 0.0)).xyz);
    // takram's `getRayNearFar`: from the sun-side crossing of the layers' top, down to the sun-side crossing of their bottom
    // (or through the whole top shell when the line misses the bottom).
    let b = dot(point, sun);
    let pp = dot(point, point);
    let top = shadow.bottom_radius + shadow.top_height;
    let bottom = shadow.bottom_radius + shadow.bottom_height;
    let disc_top = b * b - pp + top * top;
    if disc_top < 0.0 {
        textureStore(shadow_out, id.xy, id.z, vec4<f32>(0.0));
        return;
    }
    let top_near = -b + sqrt(disc_top);
    let disc_bottom = b * b - pp + bottom * bottom;
    var far_crossing = -b - sqrt(disc_top);
    if disc_bottom >= 0.0 {
        far_crossing = -b + sqrt(disc_bottom);
    }
    let origin = point + sun * top_near;
    let texel_m = 2.0 * square.w / f32(size.x);
    let raw = march_shadow(origin, -sun, top_near - far_crossing, texel_weather_level(texel_m), texel_m);
    // ★ THE TEXEL'S MEAN TRANSMITTANCE (C5): past the clouds' own scale the texel holds the place's cover of small clouds —
    // its whole path's optical depth and its mean extinction to the two-state mean's, its tail in proportion. The cover is
    // the place's where the line crosses the layers, midway along the marched stretch (the square's own point lies on the
    // plane through the planet's centre, a sun's elevation of arc away: MEASURED 2026-10-28, from 1 500 km the shadows
    // under a cloud mass read the cover of a clear place some 5 600 km off and all but vanished).
    let c = footprint_cover(origin - sun * (0.5 * (top_near - far_crossing)), texel_m);
    let depth = footprint_optical_depth(raw.z, c);
    let scale = select(1.0, depth / raw.z, raw.z > 1.0e-6);
    let marched = vec4<f32>(raw.x, raw.y * scale, depth, raw.w * scale);
    textureStore(shadow_out, id.xy, id.z, vec4<f32>(marched.x * 1.0e-3, marched.yzw));
}
