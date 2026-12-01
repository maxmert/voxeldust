// VOXELDUST PATCH (the move to Bevy 0.20, 2026-11-02): upstream's sky pass with our changes 2–7 re-based onto 0.20.1's
// WESL (PATCH.md). Under multisampling the fragment runs per sample (two entry points around one body, `sky`).
import package::atmosphere::{
    bindings::{view, settings, atmosphere, lights},
    bruneton_functions::sample_transmittance_lut_segment,
    functions::{
        sample_transmittance_lut,
        sample_sky_view_lut, direction_world_to_atmosphere,
        uv_to_ray_direction, uv_to_ndc, sample_aerial_view_lut,
        sample_sun_radiance, ndc_to_camera_dist, raymarch_atmosphere,
        get_view_position, pixel_sky_distance, get_depth_segment,
        sample_density_lut, get_eye_position, below_growth, sample_pixel_inscattering,
        ABSORPTION_DENSITY, SCATTERING_DENSITY, MIN_EXTINCTION, RAY_PIXEL_SKY, RAY_TO_SURFACE
    },
};

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@if(DUAL_SOURCE_BLENDING)
enable dual_source_blending;

@if(MULTISAMPLED)
@group(0) @binding(13) var depth_texture: texture_depth_multisampled_2d;
@else
@group(0) @binding(13) var depth_texture: texture_depth_2d;

// VOXELDUST PATCH (the air over a pixel marched once, 2026-09-24): the per-pixel march's result
// (`sky_air.wesl`): (in-scattered light, the samples' mean distance) and (transmittance, class).
@if(MULTISAMPLED)
@group(0) @binding(14) var air_light: texture_2d<f32>;
@if(MULTISAMPLED)
@group(0) @binding(15) var air_transmittance: texture_2d<f32>;

// The pixel's class (the values `sky_air.wesl` writes).
const AIR_SKY: f32 = 1.0;
const AIR_GROUND: f32 = 2.0;

struct RenderSkyOutput {
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(0) inscattering: vec4<f32>,
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(1) transmittance: vec4<f32>,
    @else
    @location(0) inscattering: vec4<f32>,
}

// VOXELDUST PATCH (per-sample sky): under multisampling the fragment runs ONCE PER SAMPLE (the
// `sample_index` builtin asks for it) and reads THAT sample's depth, so a multisampled edge between
// the ground and the sky keeps its coverage through this pass and the resolve blends it. Upstream
// reads sample 0 and writes one colour to every sample, which flattens the edge into a stair.
@if(MULTISAMPLED)
@fragment
fn main(in: FullscreenVertexOutput, @builtin(sample_index) sample_index: u32) -> RenderSkyOutput {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), i32(sample_index));
    let air_pixel = vec2<i32>(in.position.xy);
    return sky(in, depth, textureLoad(air_light, air_pixel, 0), textureLoad(air_transmittance, air_pixel, 0));
}

@if(!MULTISAMPLED)
@fragment
fn main(in: FullscreenVertexOutput) -> RenderSkyOutput {
    let depth = textureLoad(depth_texture, vec2<i32>(in.position.xy), 0);
    return sky(in, depth, vec4(0.0), vec4(0.0));
}

// VOXELDUST PATCH (the air over a pixel marched once, 2026-09-24): a sample no longer marches when
// its pixel was marched once by `sky_air.wesl` — an all-sky pixel takes that march as it is (the
// sample's own inputs are the pixel's); an all-ground pixel takes the march to the samples' mean
// distance and extends or shortens it to its own distance by ONE PARTIAL STEP of the same march
// (the medium at the partial step's middle, the march's own step formula), so every sample keeps
// its own transmittance and its own light. Any other pixel marches per sample, as before.
fn sky(in: FullscreenVertexOutput, depth: f32, air_l: vec4<f32>, air_t: vec4<f32>) -> RenderSkyOutput {
    let ray_dir_ws = uv_to_ray_direction(in.uv);
    let world_pos = get_view_position();
    let r = length(world_pos);
    let up = normalize(world_pos);
    let mu = dot(ray_dir_ws, up);
    // VOXELDUST PATCH (the air under its ground, 2026-09-30): the march starts at the TRUE eye, which
    // may stand under the ground sphere (over a dry sea floor); the tables' reads keep the lifted one.
    let eye_pos = get_eye_position();
    let eye_r = length(eye_pos);
    let eye_mu = dot(ray_dir_ws, normalize(eye_pos));
    let max_samples = settings.sky_max_samples;
    let should_raymarch = settings.rendering_method == 1u;
    let air_class = air_t.w;

    // VOXELDUST PATCH (being in the water, ruling B331's V3b): a pixel whose ray starts under the water (its point on the
    // near plane under the surface, by the eye's depth the game states in f64) sees through the water, never the air: the
    // water's beam transmittance and its single scattering of the sun's and the sky's light over its path inside the water,
    // and the light reaching what it meets dimmed by that point's own depth (`water_view`).
    if settings.water_on != 0u {
        let water_up = normalize(eye_pos);
        let forward = -view.world_from_view[2].xyz;
        let near_m = view.clip_from_view[3][2];
        let s_near = near_m / max(dot(ray_dir_ws, forward), 1.0e-4);
        let z_start = settings.water_depth_m - s_near * dot(ray_dir_ws, water_up);
        if z_start > 0.0 {
            var t_hit = 0.0;
            if depth != 0.0 {
                t_hit = ndc_to_camera_dist(vec3(uv_to_ndc(in.uv), depth));
            }
            let water = water_view(ray_dir_ws, water_up, z_start, t_hit);
            let water_in = water.inscattering * view.exposure;
            @if(DUAL_SOURCE_BLENDING)
            return RenderSkyOutput(vec4(water_in, 0.0), vec4(water.transmittance, 1.0));
            @if(!DUAL_SOURCE_BLENDING)
            return RenderSkyOutput(vec4(water_in, (water.transmittance.r + water.transmittance.g + water.transmittance.b) / 3.0));
        }
    }

    var transmittance: vec3<f32>;
    var inscattering: vec3<f32>;

    let sun_radiance = sample_sun_radiance(ray_dir_ws);

    // VOXELDUST PATCH (the tables the raymarch overwrites, 2026-09-24): under the raymarched mode
    // the lookup tables' values were read and then overwritten, so only the mode's own path reads.
    if depth == 0.0 {
        if should_raymarch {
            if air_class == AIR_SKY {
                inscattering = air_l.rgb;
                transmittance = air_t.rgb;
            } else {
                let t_max = pixel_sky_distance(eye_r, eye_mu);
                let result = raymarch_atmosphere(eye_pos, ray_dir_ws, t_max, max_samples, in.uv, RAY_PIXEL_SKY);
                inscattering = result.inscattering;
                transmittance = result.transmittance;
            }
        } else {
            let ray_dir_as = direction_world_to_atmosphere(ray_dir_ws);
            transmittance = sample_transmittance_lut(r, mu);
            inscattering = sample_sky_view_lut(r, ray_dir_as);
        }
        // VOXELDUST PATCH (the points pass, 2026-09-29): under the temporal path the points pass draws the
        // disc after the reconstruction, at the display size; the sky pass adds it only where it is asked to.
        if settings.sun_disk_on_sky != 0u {
            inscattering += sun_radiance * transmittance;
        }
    } else {
        let t = ndc_to_camera_dist(vec3(uv_to_ndc(in.uv), depth));
        if should_raymarch {
            if air_class == AIR_GROUND {
                // ONE PARTIAL STEP from the pixel's mean distance to this sample's own, inside the
                // air's segment exactly as the march clips it (a ray to a drawn surface: the ground
                // sphere never ends it).
                let segment = get_depth_segment(eye_r, eye_mu);
                let seg_end = max(segment.start, segment.end);
                let t_from = clamp(air_l.w, segment.start, seg_end);
                let t_to = clamp(t, segment.start, seg_end);
                let delta = t_to - t_from;
                let mid = eye_pos + ray_dir_ws * (0.5 * (t_from + t_to));
                let local_r = length(mid);
                let absorption = sample_density_lut(local_r, ABSORPTION_DENSITY);
                let growth = below_growth(atmosphere, local_r);
                let scattering = sample_density_lut(local_r, SCATTERING_DENSITY) + growth;
                let extinction = absorption + scattering;
                let step_transmittance = exp(-extinction * delta);
                let local_light = sample_pixel_inscattering(scattering, growth, ray_dir_ws, mid);
                inscattering = air_l.rgb
                    + air_t.rgb * (local_light - local_light * step_transmittance)
                        / max(extinction, MIN_EXTINCTION);
                transmittance = air_t.rgb * step_transmittance;
            } else {
                let result = raymarch_atmosphere(eye_pos, ray_dir_ws, t, max_samples, in.uv, RAY_TO_SURFACE);
                inscattering = result.inscattering;
                transmittance = result.transmittance;
            }
        } else {
            inscattering = sample_aerial_view_lut(in.uv, t);
            transmittance = sample_transmittance_lut_segment(r, mu, t);
        }
    }

    // exposure compensation
    inscattering *= view.exposure;

    @if(DUAL_SOURCE_BLENDING)
    return RenderSkyOutput(vec4(inscattering, 0.0), vec4(transmittance, 1.0));
    @if(!DUAL_SOURCE_BLENDING)
    let mean_transmittance = (transmittance.r + transmittance.g + transmittance.b) / 3.0;
    @if(!DUAL_SOURCE_BLENDING)
    return RenderSkyOutput(vec4(inscattering, mean_transmittance));
}

// VOXELDUST PATCH (being in the water, ruling B331's V3b; `docs/investigation/2026-12-01/water_volume_slices.md` §6–§7). THE
// SEA'S OWN WATER (ruling B332: Case 1 ocean water at the oceans' median chlorophyll, `vd_client::ocean_optics`), the same as
// the ground shader's (`ladder_fade.wesl`; `vd_client::chunks::WATER_*`, tests hold them equal to the law), per metre at 612,
// 549 and 464 nm: its absorption and backscattering; its δ-Eddington scattering `b (1 − g²)` and asymmetry `g/(1 + g)`
// (Joseph, Wiscombe & Weinman 1976: the particles' forward peak stays in its beam); its index; Gordon's (1989) factor of the
// diffuse attenuation `K = 1.0395 (a + b_b)/μ`.
const WATER_ABSORB: vec3<f32> = vec3<f32>(0.266997, 0.0604328, 0.0289423);
const WATER_BACKSCATTER: vec3<f32> = vec3<f32>(0.00162501, 0.00203659, 0.00304433);
const WATER_SCATTER_D: vec3<f32> = vec3<f32>(0.010947, 0.0127476, 0.0164477);
const WATER_PHASE_G: vec3<f32> = vec3<f32>(0.487669, 0.486319, 0.482035);
const WATER_INDEX: f32 = 1.333;
const WATER_GORDON: f32 = 1.0395;
const WATER_PI: f32 = 3.14159265;
// A segment that meets nothing: far past where the clearest channel's beam leaves one display level (~393 m).
const WATER_FAR_M: f32 = 1.0e5;
// The planar surface's margin along a ray going up (the waves' own height over the level, calm to a moderate sea).
const WATER_SURFACE_MARGIN_M: f32 = 0.5;

// The δ-scaled phase per channel: Henyey & Greenstein's at the scaled asymmetry, normalised over the sphere.
fn water_phase(cos_theta: f32) -> vec3<f32> {
    let g = WATER_PHASE_G;
    let d = 1.0 + g * g - 2.0 * g * cos_theta;
    return (1.0 - g * g) / (4.0 * WATER_PI * d * sqrt(d));
}

// Fresnel's unpolarised transmittance from a medium of index `n1` into one of `n2` at the incidence cosine `cos_i`; nought
// past the critical angle.
fn water_fresnel_t(cos_i: f32, n1: f32, n2: f32) -> f32 {
    let eta = n1 / n2;
    let sin_t2 = eta * eta * max(1.0 - cos_i * cos_i, 0.0);
    if sin_t2 >= 1.0 {
        return 0.0;
    }
    let cos_t = sqrt(1.0 - sin_t2);
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i);
    return 1.0 - 0.5 * (rs * rs + rp * rp);
}

// `∫_0^t e^{−k s} ds` per channel, its series where `k t` is small.
fn water_segment(k: vec3<f32>, t: f32) -> vec3<f32> {
    let kt = k * t;
    return select((1.0 - exp(-kt)) / k, vec3<f32>(t) * (1.0 - 0.5 * kt), abs(kt) < vec3<f32>(1.0e-4));
}

// The mean cosine of the sky's light refracted into the water: a uniform sky fills Snell's cone uniformly,
// `μ̄ = ⅔ (1 − cos³θ_c) / (1 − cos²θ_c)` with `cos θ_c = √(1 − 1/n²)` (0.842 for water).
fn water_sky_mean_cos() -> f32 {
    let cos_c = sqrt(1.0 - 1.0 / (WATER_INDEX * WATER_INDEX));
    return (2.0 / 3.0) * (1.0 - cos_c * cos_c * cos_c) / (1.0 - cos_c * cos_c);
}

struct WaterSky {
    // The sky's irradiance on the level at the surface, in the air and passed into the water (Fresnel's transmittance).
    air: vec3<f32>,
    water: vec3<f32>,
}

// The sky's light on the level at the surface: the sky table over the upper hemisphere, four rings in μ and eight azimuths.
fn water_sky_light(r: f32) -> WaterSky {
    var air = vec3<f32>(0.0);
    var water = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let mu = (f32(i) + 0.5) / 4.0;
        let s = sqrt(1.0 - mu * mu);
        let pass_in = water_fresnel_t(mu, 1.0, WATER_INDEX);
        for (var j = 0u; j < 8u; j++) {
            let phi = (f32(j) + 0.5) * (2.0 * WATER_PI / 8.0);
            let radiance = sample_sky_view_lut(r, vec3<f32>(s * sin(phi), mu, -s * cos(phi))) * mu;
            air += radiance;
            water += radiance * pass_in;
        }
    }
    // dω = dμ dφ: a quarter in μ, an eighth of 2π in φ.
    let w = 0.25 * 2.0 * WATER_PI / 8.0;
    return WaterSky(air * w, water * w);
}

// The light the water scatters toward the eye along `ray` from depth `z0` over `t` metres: the sun's refracted direct beam by
// the δ-scaled phase, and the diffuse light — the sky's, and the sun's own downwelling light less its direct beam, each falling
// with depth by Gordon's `K` — as an isotropic source of its scalar irradiance (`E/μ̄`). Each source's depth is linear along
// the ray, so each is in closed form, `∫ e^{−k s} ds`.
fn water_inscatter(ray: vec3<f32>, up: vec3<f32>, z0: f32, t: f32, r_surface: f32, sky: WaterSky) -> vec3<f32> {
    let v_up = dot(ray, up);
    let b = WATER_SCATTER_D;
    let c = WATER_ABSORB + b;
    let mu_sky = water_sky_mean_cos();
    let k_sky = WATER_GORDON * (WATER_ABSORB + WATER_BACKSCATTER) / mu_sky;
    let diffuse = b / (4.0 * WATER_PI * mu_sky);
    var light = diffuse * sky.water * exp(-k_sky * z0) * water_segment(c - k_sky * v_up, t);
    for (var i = 0u; i < lights.n_directional_lights; i++) {
        let to_light = lights.directional_lights[i].direction_to_light;
        let mu_s = dot(to_light, up);
        if mu_s <= 0.0 {
            continue;
        }
        let e_n = lights.directional_lights[i].color.rgb * sample_transmittance_lut(r_surface, mu_s);
        let mu_w = sqrt(1.0 - (1.0 - mu_s * mu_s) / (WATER_INDEX * WATER_INDEX));
        let beam = refract(-to_light, up, 1.0 / WATER_INDEX);
        // The irradiance across the refracted beam: the level's flux passed, over the beam's narrower cosine.
        let e_w = e_n * water_fresnel_t(mu_s, 1.0, WATER_INDEX) * mu_s / mu_w;
        let k_sun = WATER_GORDON * (WATER_ABSORB + WATER_BACKSCATTER) / mu_w;
        let direct = exp(-c * z0 / mu_w) * water_segment(c * (1.0 - v_up / mu_w), t);
        light += b * water_phase(dot(beam, -ray)) * e_w * direct;
        light += diffuse * e_w * mu_w * (exp(-k_sun * z0) * water_segment(c - k_sun * v_up, t) - direct);
    }
    return light;
}

// The light on the level at depth `z` over the light on the level in the air at the surface: what the water leaves of the
// sun's and the sky's light at a point it covers.
fn water_light_share(up: vec3<f32>, z: f32, r_surface: f32, sky: WaterSky) -> vec3<f32> {
    let k = WATER_GORDON * (WATER_ABSORB + WATER_BACKSCATTER);
    var air = sky.air;
    var under = sky.water * exp(-k * z / water_sky_mean_cos());
    for (var i = 0u; i < lights.n_directional_lights; i++) {
        let to_light = lights.directional_lights[i].direction_to_light;
        let mu_s = dot(to_light, up);
        if mu_s <= 0.0 {
            continue;
        }
        let e_n = lights.directional_lights[i].color.rgb * sample_transmittance_lut(r_surface, mu_s);
        let mu_w = sqrt(1.0 - (1.0 - mu_s * mu_s) / (WATER_INDEX * WATER_INDEX));
        air += e_n * mu_s;
        under += e_n * mu_s * water_fresnel_t(mu_s, 1.0, WATER_INDEX) * exp(-k * z / mu_w);
    }
    return under / max(air, vec3<f32>(1.0e-12));
}

struct WaterView {
    inscattering: vec3<f32>,
    transmittance: vec3<f32>,
}

// THE VIEW THROUGH THE WATER from an eye at depth `z0` along `ray` to the hit at `t_hit` (nought for none): the medium over
// the segment inside the water (never past the surface along a rising ray), the hit's light dimmed by its own depth; a
// rising ray that meets nothing ends on the surface seen from below — the sky in Snell's window, the deep water's own light
// past it (a flat surface; the drawn surface's own fragment draws the waves' window, `ladder_fade.wesl`).
fn water_view(ray: vec3<f32>, up: vec3<f32>, z0: f32, t_hit: f32) -> WaterView {
    let v_up = dot(ray, up);
    let c = WATER_ABSORB + WATER_SCATTER_D;
    let rising = v_up > 1.0e-4;
    let hit = t_hit > 0.0;
    let to_surface = select(WATER_FAR_M, z0 / max(v_up, 1.0e-4), rising);
    var t = select(to_surface, t_hit, hit);
    if hit & rising {
        t = min(t, to_surface + WATER_SURFACE_MARGIN_M);
    }
    let r_surface = atmosphere.inner_radius;
    let sky = water_sky_light(length(get_view_position()));
    var inscattering = water_inscatter(ray, up, z0, t, r_surface, sky);
    var transmittance = exp(-c * t);
    let z_hit = max(z0 - t * v_up, 0.0);
    if hit & (z_hit > WATER_SURFACE_MARGIN_M) {
        transmittance *= water_light_share(up, z_hit, r_surface, sky);
    }
    if !hit & rising {
        let out_dir = refract(ray, -up, WATER_INDEX);
        let reflected = reflect(ray, -up);
        let pass_out = water_fresnel_t(v_up, WATER_INDEX, 1.0);
        var surface = (1.0 - pass_out) * water_inscatter(reflected, up, 0.0, WATER_FAR_M, r_surface, sky);
        if pass_out > 0.0 {
            surface += pass_out * WATER_INDEX * WATER_INDEX
                * sample_sky_view_lut(length(get_view_position()), direction_world_to_atmosphere(out_dir));
        }
        inscattering += transmittance * surface;
    }
    return WaterView(inscattering, transmittance);
}

