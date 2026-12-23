// ★ THE CLOUDS' BEER SHADOW MAP (ruling B132; takram's three-clouds, MIT, © 2024 Shota Matsuda — `shadow.frag`, its
// `structuredSampling.glsl` after Bowles & Zimmermann's structured volume sampling, and `CascadedShadowMaps.ts`;
// THIRD_PARTY_NOTICES.md): each texel of each cascade's square marches the shadowing layers along the line toward the sun
// through it, from where that line meets their top, and stores what the readers need for the optical depth at any point of
// the line (`bevy_pbr::atmosphere::cloud_shadow`): the transmittance-weighted front, the mean extinction, the mean light as an
// optical depth and the clouds' own column. Ported with their defaults (cascades of 512², fifty steps of 100–1 000 m, the low
// and middle layers; the cascades' count and splits by ruling B153). What differs: each line runs through its whole cloud (their
// estimate of the rest past τ 9.2 was metres), no temporal jitter and so no shadow resolve (their structured
// sampling is stable by itself; the resolve is K3's second half if the look asks for it), the front stored in kilometres (a
// half float's 65 504 would drop a low sun's fronts), the line found in the planet's own frame from the square's centre and
// axes the prepare states (their light camera's inverse matrices), and the squares concentric round the eye on a lattice
// that stands on the planet, so a cascade is marched again only when its square or the sun moved (theirs: every frame).

import bevy_pbr::atmosphere::types::CloudShadow;
import vd_client_render::clouds_media::{here_with, here_land, place_at, inside_layer_intervals, cloud_floor_at, cloud_column_at, form_readings, form_reach, cloud_capped_at, cloud_adiabatic_at, layers_reach, sample_weather, sample_media, layer_coverage_at, footprint_cover, footprint_optical_depth, LOCAL_WEATHER_REPEAT, WEATHER_SIZE, HALF_PI, media_noise_lods, media_detail_unseen, detail_unseen_at, noise_lods_for_spacing};

@group(0) @binding(0) var<uniform> shadow: CloudShadow;
@group(0) @binding(1) var shadow_out: texture_storage_2d_array<rgba16float, write>;
// The cascades marched this frame (x: one bit a cascade); the others keep what they hold, which is still their own (the
// prepare marks a cascade whenever its square or the sun moved).
@group(0) @binding(2) var<uniform> march_mask: vec4<u32>;

// The shadow's march (`qualityPresets`' `shadow` defaults).
const MAX_ITERATION_COUNT: i32 = 50;
const MIN_STEP_SIZE: f32 = 100.0;
const MAX_STEP_SIZE: f32 = 1000.0;
const MIN_DENSITY: f32 = 1.0e-5;
const MIN_EXTINCTION: f32 = 1.0e-5;
// Where a line's lit part ends: the clouds' mean extinction behind their front is read over it.
const MIN_TRANSMITTANCE: f32 = 1.0e-4;
// The layers that cast shadows (`CloudLayers.DEFAULT`'s `shadow`: the low and the middle layer).
const SHADOW_LAYER_MASK: vec4<f32> = vec4<f32>(1.0, 1.0, 0.0, 0.0);
// ★ EACH CASCADE'S WEATHER LEVEL (ruling B153; `shadow.frag`'s `mipLevels` were takram's three cascades' 0, 0.5, 1): the
// march's own rule (`clouds_march.wesl`) for a footprint of the cascade's texel, so any number of cascades reads the weather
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

// ★ THE EMPTY AIR OVER THE CLOUDS PASSED IN WHOLE STEPS (2026-12-22): how many steps of `step_size` metres a ray `gap` metres over
// the highest cloud top here may take at once, falling `fall` metres a metre while the tops rise at most `reach_slope` a metre
// of ground: no sample under a top is passed over, and every sample taken stands where it stood. Before it each step over the
// clouds took one of the march's 50, a kilometre at most. Under takram's 1.45 km of clouds that always reached them; under the
// law's floor (ruling B161) the slab is 5.5 km deep over a mountain country and 10.7 km over the cap seen from 1 600 km, so
// under a sun lower than ~4° and ~10° the march ended over the low clouds, and they cast no shadow.
fn clear_steps(gap: f32, fall: f32, step_size: f32) -> f32 {
    return max(1.0, floor(gap / (max(fall + shadow.reach_slope, 1.0e-3) * step_size)));
}

// ★ UNDER EVERY CLOUD (2026-12-22): whether a line under the lowest cloud base here, falling `fall` metres a metre with `left`
// metres to go, meets no cloud any more — it falls faster than the bases may (`reach_slope`), the body's curve allowed for.
fn under_every_cloud(fall: f32, left: f32) -> bool {
    return fall > shadow.reach_slope + left / (2.0 * shadow.bottom_radius);
}

// ★ THE MARCH (takram's `marchClouds` in `shadow.frag`): `origin` and `direction` in the planet's frame; returns the front's
// distance (metres), the lit part's mean extinction and the whole line's optical depth.
// `footprint_m` the cascade's texel, metres (C5: the shape's expected value past it).
// ★ THE LINE RUNS THROUGH ITS WHOLE CLOUD (2026-12-22): takram's stopped where a ten-thousandth of the beam was left (τ 9.2)
// and guessed the rest as `min(2·step·e^(1 − samples), step/2)`, metres of the step taken for an optical depth. MEASURED on
// the clouds' own columns: closed decks 16 deep read 42 at steps of 170 m, a low sun's 41 read 122, and another amount at
// every step — the near clouds a third too bright from high up, the ground under a deck with half of its light. The whole
// line takes some 3–4 samples of cloud where it took 2–3, under a low sun 4–7 where it took two, and it ends once it is under
// every cloud.
fn march_shadow(
    origin: vec3<f32>,
    direction: vec3<f32>,
    max_ray_distance: f32,
    mip_level: f32,
    footprint_m: f32,
) -> vec3<f32> {
    let normal = structure_normal(direction, JITTER);
    let period = clamp(max_ray_distance / f32(MAX_ITERATION_COUNT), MIN_STEP_SIZE, MAX_STEP_SIZE);
    let n_dot_d = dot(direction, normal);
    let step_size = period / abs(n_dot_d);
    var ray_distance = -glsl_mod(dot(origin, normal), period) / n_dot_d;
    if ray_distance < 0.0 {
        ray_distance += step_size;
    }
    var extinction_sum = 0.0;
    var optical_depth = 0.0;
    var transmittance_integral = 1.0;
    var weighted_distance_sum = 0.0;
    var transmittance_sum = 0.0;
    // The samples of the line's lit part.
    var sample_count = 0;
    var first_distance = max_ray_distance;
    for (var i = 0; i < MAX_ITERATION_COUNT; i++) {
        if ray_distance > max_ray_distance {
            break;
        }
        let position = ray_distance * direction + origin;
        let height = length(position) - shadow.bottom_radius;
        // ★ The low and middle layers on the clouds' floor (ruling B161), each parcel on its own base and top (ruling B162).
        let n = normalize(position);
        let floor = cloud_floor_at(n);
        let column = cloud_column_at(n);
        var reach = layers_reach(floor, column);
        // (The thickness law's bench: its columns' own reach, ruling B418.)
        @if(CLOUD_FORM)
        {
            reach = form_reach(floor, column, cloud_capped_at(n), cloud_adiabatic_at(n));
        }
        if height > reach.y {
            ray_distance += step_size * clear_steps(height - reach.y, -dot(direction, n), step_size);
            continue;
        }
        if height < reach.x && under_every_cloud(-dot(direction, n), max_ray_distance - ray_distance) {
            break;
        }
        if inside_layer_intervals(height, reach) {
            ray_distance += step_size;
            continue;
        }
        let here = here_with(position, floor, column);
        // (The thickness law's bench: the clouds' adiabatic fraction here, ruling B420.)
        @if(CLOUD_FORM)
        {
            form_readings(n);
        }
        let place = place_at(position, here);
        let weather = sample_weather(
            place,
            height,
            here.layers,
            mip_level,
            SHADOW_LAYER_MASK,
            layer_coverage_at(position, here, mip_level),
        );
        if any(weather.density > vec4<f32>(MIN_DENSITY)) {
            let media = sample_media(weather, place, mip_level, JITTER, footprint_m, here_land(here));
            if media.extinction > MIN_EXTINCTION {
                if sample_count == 0 {
                    first_distance = ray_distance;
                }
                if transmittance_integral > MIN_TRANSMITTANCE {
                    extinction_sum += media.extinction;
                    sample_count++;
                }
                optical_depth += media.extinction * step_size;
                transmittance_integral *= exp(-media.extinction * step_size);
                weighted_distance_sum += ray_distance * transmittance_integral;
                transmittance_sum += transmittance_integral;
            }
        }
        ray_distance += step_size;
    }
    if sample_count == 0 {
        return vec3<f32>(max_ray_distance, 0.0, 0.0);
    }
    // (A first sample that passes no light leaves nothing to weigh the front by, 0/0: the front is that sample's.)
    let weighted = weighted_distance_sum / max(transmittance_sum, 1.0e-30);
    let front_depth = min(select(first_distance, weighted, transmittance_sum > 1.0e-30), max_ray_distance);
    return vec3<f32>(front_depth, extinction_sum / f32(sample_count), optical_depth);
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
    let top = shadow.bottom_radius + shadow.top_height;
    let bottom = shadow.bottom_radius + shadow.bottom_height;
    let texel_m = 2.0 * square.w / f32(size.x);
    // ★ THE TEXEL'S LIGHT OVER ITS FOOTPRINT (2026-11-01, the owner: "shadow still patchy, not smooth … smoothen squares",
    // asked for one walking on the surface): a ground point takes the light of the star's whole disc, so its shadow is the
    // clouds' transmittance AVERAGED over the penumbra. One line through a texel's centre read the shape (26 m cells) and its
    // detail (5 m cells) at points a texel apart — 7 m at the nearest cascade, up to 360 m farther — so the map sampled the
    // noises' own grids and its shadows were the grid's: MEASURED straight down on held clouds, a map four times finer drew
    // other shadows (pieces joined and split, straight cuts gone). Reading the noises blurred to the texel instead moved thin
    // clouds (a blur before the cloud's threshold is not the light's mean after it). Now each texel is the MEAN LIGHT of
    // SHADOW_RAYS lines over its footprint (a rotated grid), its optical depth that mean's (the readers' beam is the mean
    // beam), each line reading the noises at the level its own spacing resolves (nought at the nearest cascade).
    media_noise_lods = noise_lods_for_spacing(0.5 * texel_m);
    media_detail_unseen = detail_unseen_at(media_noise_lods.y);
    let weather_level = texel_weather_level(texel_m);
    var columns = array<f32, SHADOW_RAYS>();
    // ★ THE TEXEL'S OWN CLOUDS (2026-12-22): beside the mean light, how deep the clouds here are — the geometric mean of the
    // columns of the lines that met cloud (Cahalan et al. 1994's effective thickness, the slab law's own mean over them), over
    // the clouds' share of the texel. The mean light's depth is the beam's: a texel with a hundredth of clear sky passes a
    // hundredth of it, depth 4.6 whatever its clouds hold — so read as the cloud a sample stands in it lit a closed deck a
    // fifth too dark as soon as a texel held unseen gaps, and by another amount at every step of the squares.
    var cloud_weight = 0.0;
    var cloud_log = 0.0;
    var front_weight = 0.0;
    var front_sum = 0.0;
    var extinction_sum = 0.0;
    // (Copied to a variable: an array value takes no index computed at run time.)
    var offsets = SHADOW_RAY_OFFSETS;
    for (var k = 0u; k < SHADOW_RAYS; k++) {
        let offset = offsets[k] * texel_m;
        let at = point + (shadow.planet_from_render * vec4<f32>(shadow.right.xyz * offset.x - shadow.up.xyz * offset.y, 0.0)).xyz;
        // takram's `getRayNearFar`: from the sun-side crossing of the layers' top, down to the sun-side crossing of their
        // bottom (or through the whole top shell when the line misses the bottom).
        let b = dot(at, sun);
        let pp = dot(at, at);
        let disc_top = b * b - pp + top * top;
        if disc_top < 0.0 {
            columns[k] = 0.0;
            continue;
        }
        let top_near = -b + sqrt(disc_top);
        let disc_bottom = b * b - pp + bottom * bottom;
        var far_crossing = -b - sqrt(disc_top);
        if disc_bottom >= 0.0 {
            far_crossing = -b + sqrt(disc_bottom);
        }
        let origin = at + sun * top_near;
        let raw = march_shadow(origin, -sun, top_near - far_crossing, weather_level, texel_m);
        // ★ THE TEXEL'S MEAN TRANSMITTANCE (C5): past the clouds' own scale the texel holds the place's cover of small clouds —
        // its whole path's optical depth to the two-state mean's, its clouds' own that path over their share. The cover
        // is the place's where the line crosses the layers, midway along the marched stretch (the square's own point lies on
        // the plane through the planet's centre, a sun's elevation of arc away: MEASURED 2026-10-28, from 1 500 km the shadows
        // under a cloud mass read the cover of a clear place some 5 600 km off and all but vanished).
        let c = footprint_cover(origin - sun * (0.5 * (top_near - far_crossing)), texel_m);
        columns[k] = footprint_optical_depth(raw.z, c);
        // The front and the clouds' own extinction of the lines that met cloud, each by the light its cloud took (the mean
        // light's readers stop at its depth, the clouds' at their own).
        let taken = 1.0 - exp(-columns[k]);
        front_weight += taken;
        front_sum += taken * raw.x;
        extinction_sum += taken * raw.y;
        let own = raw.z / c;
        let met = 1.0 - exp(-own);
        cloud_weight += met;
        cloud_log += met * log(max(own, 1.0e-6));
    }
    var marched = vec4<f32>(0.0);
    if front_weight > 0.0 {
        // The mean light's optical depth from the least deep line, `τ_min − ln(mean e^−(τ − τ_min))` — no floor under the
        // light: a floor of a millionth held every cloud's column at τ 13.8, and under that the slab's diffuse light passed
        // two to three times what τ 40 passes (MEASURED, the depth view: pale shadows).
        var least = columns[0];
        for (var k = 1u; k < SHADOW_RAYS; k++) {
            least = min(least, columns[k]);
        }
        var mean = 0.0;
        for (var k = 0u; k < SHADOW_RAYS; k++) {
            mean += exp(least - columns[k]);
        }
        let depth = least - log(mean / f32(SHADOW_RAYS));
        marched = vec4<f32>(
            front_sum / front_weight,
            extinction_sum / front_weight,
            depth,
            exp(cloud_log / max(cloud_weight, 1.0e-6)),
        );
    }
    textureStore(shadow_out, id.xy, id.z, vec4<f32>(marched.x * 1.0e-3, marched.yzw));
}

// ★ THE TEXEL'S LINES (2026-11-01): a rotated grid of four over the texel, offsets in texels from its centre (across, down).
const SHADOW_RAYS: u32 = 4u;
const SHADOW_RAY_OFFSETS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2<f32>(-0.375, -0.125),
    vec2<f32>(0.125, -0.375),
    vec2<f32>(0.375, 0.125),
    vec2<f32>(-0.125, 0.375),
);
