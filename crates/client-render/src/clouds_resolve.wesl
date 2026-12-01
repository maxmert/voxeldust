// ★ THE CLOUDS' RESOLVE (ruling B132; takram's three-clouds, MIT, © 2024 Shota Matsuda — `cloudsResolve.frag`, its
// `temporalAntialiasing` mode, and `varianceClipping.glsl`; THIRD_PARTY_NOTICES.md): each texel's history, carried by the
// motion of the nearest cloud front in its 3 × 3 (the closest fragment), clipped into the box of its nine neighbours' mean
// and deviation (Salvi 2016; the clip toward the box's centre after Playdead's temporal reprojection), then blended a tenth
// toward this frame's march. A texel whose history falls off the screen, or a view with no history yet, takes this frame's
// march alone. The march stores one less the clouds' alpha in its fourth channel; the resolve carries it as it is.

struct Resolve {
    // One where last frame's resolve is this frame's history.
    has_history: u32,
    // The share of this frame's march in the blend (takram's `temporalAlpha`).
    temporal_alpha: f32,
    // ★ THE CHECKERBOARD (ruling B271): the texel of every 2 × 2 block marched this frame (0–3), 4 with every texel marched.
    phase: u32,
    // ★ THE EXPOSURE'S STEP (ruling B334): this frame's camera exposure over the history's; the light carried, the
    // transmittance kept.
    exposure_step: f32,
}

@group(0) @binding(0) var current_tex: texture_2d<f32>;
@group(0) @binding(1) var motion_tex: texture_2d<f32>;
@group(0) @binding(2) var history_tex: texture_2d<f32>;
@group(0) @binding(3) var history_sampler: sampler;
@group(0) @binding(4) var resolved: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> resolve: Resolve;

// ★ Whether the march wrote the texel `coord` this frame (every texel with no checkerboard; `clouds_march.wesl`'s
// `checker_marched`).
fn marched_now(coord: vec2<i32>) -> bool {
    if resolve.phase > 3u {
        return true;
    }
    let c = vec2<u32>(coord);
    return (c.x & 1u) == (resolve.phase & 1u) && (c.y & 1u) == (resolve.phase >> 1u);
}

// The motion of the nearest front among the texel's 3 × 3 marched this frame (takram's `getClosestFragment`; every 3 × 3
// holds at least one texel of the checkerboard's turn).
fn closest_motion(coord: vec2<i32>, size: vec2<i32>) -> vec2<f32> {
    var best = vec4<f32>(1.0e9, 0.0, 0.0, 0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = clamp(coord + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            if !marched_now(at) {
                continue;
            }
            let m = textureLoad(motion_tex, at, 0);
            if m.x < best.x {
                best = m;
            }
        }
    }
    return best.yz;
}

// ★ The mean of this frame's marches about a texel (its 3 × 3 marched this frame): a checkerboard's unmarched texel with no
// history to carry.
fn marched_mean(coord: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let at = clamp(coord + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            if marched_now(at) {
                sum += textureLoad(current_tex, at, 0);
                count += 1.0;
            }
        }
    }
    return sum / max(count, 1.0);
}

// Playdead's clip of the history toward the box's centre.
fn clip_aabb(current: vec4<f32>, history: vec4<f32>, lo: vec4<f32>, hi: vec4<f32>) -> vec4<f32> {
    let p_clip = 0.5 * (hi.rgb + lo.rgb);
    let e_clip = 0.5 * (hi.rgb - lo.rgb) + 1.0e-7;
    let v_clip = history - vec4<f32>(p_clip, current.a);
    let v_unit = v_clip.xyz / e_clip;
    let ma_unit = max(abs(v_unit.x), max(abs(v_unit.y), abs(v_unit.z)));
    if ma_unit > 1.0 {
        return vec4<f32>(p_clip, current.a) + v_clip / ma_unit;
    }
    return history;
}

// ★ VARIANCE CLIPPING over the nine texels (takram's `VARIANCE_9_SAMPLES`, its gamma one) — under the checkerboard over the
// texels of its 5 × 5 marched this frame (four to nine).
fn variance_clipping(coord: vec2<i32>, size: vec2<i32>, current: vec4<f32>, history: vec4<f32>) -> vec4<f32> {
    var moment1 = vec4<f32>(0.0);
    var moment2 = vec4<f32>(0.0);
    var count = 0.0;
    let reach = select(1, 2, resolve.phase <= 3u);
    for (var y = -reach; y <= reach; y++) {
        for (var x = -reach; x <= reach; x++) {
            let at = clamp(coord + vec2<i32>(x, y), vec2<i32>(0), size - 1);
            if !marched_now(at) {
                continue;
            }
            let n = textureLoad(current_tex, at, 0);
            moment1 += n;
            moment2 += n * n;
            count += 1.0;
        }
    }
    let mean = moment1 / count;
    let deviation = sqrt(max(moment2 / count - mean * mean, vec4<f32>(0.0)));
    let lo = mean - deviation;
    let hi = mean + deviation;
    return clip_aabb(clamp(mean, lo, hi), history, lo, hi);
}

@compute @workgroup_size(8, 8, 1)
fn resolve_clouds(@builtin(global_invocation_id) id: vec3<u32>) {
    let size_u = textureDimensions(current_tex);
    if any(id.xy >= size_u) {
        return;
    }
    let size = vec2<i32>(size_u);
    let coord = vec2<i32>(id.xy);
    // ★ Under the checkerboard a texel the march skipped this frame holds an older march: it is never read as this frame's.
    let marched = marched_now(coord);
    let current = select(marched_mean(coord, size), textureLoad(current_tex, coord, 0), marched);
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size_u);
    let last_uv = uv - closest_motion(coord, size);
    if resolve.has_history == 0u || any(last_uv < vec2<f32>(0.0)) || any(last_uv > vec2<f32>(1.0)) {
        textureStore(resolved, id.xy, current);
        return;
    }
    let held = textureSampleLevel(history_tex, history_sampler, last_uv, 0.0);
    let history = vec4<f32>(held.rgb * resolve.exposure_step, held.a);
    let clipped = variance_clipping(coord, size, current, history);
    textureStore(resolved, id.xy, select(clipped, mix(clipped, current, resolve.temporal_alpha), marched));
}
