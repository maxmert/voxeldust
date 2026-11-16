// ★ THE STARS' CULL (the speed step; the points pass, `points.rs`): one thread a star, before the points pass draws the
// cloud. A star whose sprite the points pass would rasterise this frame — bright enough by the law (`star_crop_px`: a
// star under the cull level collapses its quad) and with its grown square on the display picture — writes its two
// triangles into this frame's index list; the pass then draws that list alone, through the indirect draw this stage
// counts. The vertex stage, which reads the air's transmittance table for every corner, runs for the drawn stars only.
//
// ★ THE SAME ARITHMETIC AS THE VERTEX STAGE (`points.wesl`'s `star_vertex`, step for step): the star's direction at the
// sky's depth slot, its amplitude and crop by the one law, the square grown by half a pixel, each corner through the
// unjittered projection. A star kept here draws exactly what it drew; a star dropped here drew nothing on the picture.
// ONE STEP IS NOT HERE (ruling B253): the vertex stage also dims each star by the eye's share behind it (the sky's
// light, read from the reconstruction's history); this stage keeps every star the law alone keeps, a superset, so a
// star the sky hides is kept here and collapses its quad there.
//
// MEASURED before (the GPU's record, the walker's stand, the window's path): the points pass's vertex stage 0.8 ms a
// frame for 600 000 corners, while the display shows a fraction of the sky.

import vd_client_render::star_law::{StarSkyUniform, one_pixel_world_m, star_amplitude, star_crop_px};

struct Points {
    clip_from_view: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
    world_from_view: mat4x4<f32>,
    view_from_world: mat4x4<f32>,
    world_from_local: mat4x4<f32>,
}

// The indexed indirect draw's five words; the index count is counted here, the rest written before the frame.
struct DrawArgs {
    index_count: atomic<u32>,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> points: Points;
@group(0) @binding(1) var<uniform> star: StarSkyUniform;
// Each star's centre (metres from the cloud's reference cell) and its base radius, in the cloud's own order.
@group(0) @binding(2) var<storage, read> stars: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: DrawArgs;

// The sprite's growth (`points.wesl`'s `GROWTH_PX`).
const GROWTH_PX: f32 = 0.5;
// The corner signs in the cloud's own order (`vd_client::render_snapshot::StarCloud`).
const CORNERS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
);

// ★ ONE COUNTER BUMP A GROUP: each kept star takes its place in its group's run (a counter in the group's own memory),
// and the group's first thread reserves the run in the list with one bump of the shared counter. MEASURED before (a bump a
// kept star, the walker's stand): the cull 0.46–1.31 ms a frame, every kept star waiting on the one counter.
var<workgroup> group_count: atomic<u32>;
var<workgroup> group_base: u32;

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    if local == 0u {
        atomicStore(&group_count, 0u);
    }
    workgroupBarrier();
    let i = id.x;
    let kept = (i < arrayLength(&stars)) && keeps(i);
    var slot = 0u;
    if kept {
        slot = atomicAdd(&group_count, 1u);
    }
    workgroupBarrier();
    if local == 0u {
        group_base = atomicAdd(&args.index_count, 6u * atomicLoad(&group_count));
    }
    let base = workgroupUniformLoad(&group_base);
    if !kept {
        return;
    }
    let at = base + 6u * slot;
    let v = i * 4u;
    indices[at] = v;
    indices[at + 1u] = v + 1u;
    indices[at + 2u] = v + 2u;
    indices[at + 3u] = v;
    indices[at + 4u] = v + 2u;
    indices[at + 5u] = v + 3u;
}

// Whether star `i`'s sprite may cover a pixel this frame.
fn keeps(i: u32) -> bool {
    let s = stars[i];
    let world_pos = points.world_from_local * vec4<f32>(s.xyz, 1.0);
    let view_pos = points.view_from_world * world_pos;
    let dist_m = length(view_pos.xyz);
    let placed = normalize(view_pos.xyz) * star.sky_radius_m;
    let crop_px = star_crop_px(star, star_amplitude(star, s.w, dist_m));
    if crop_px <= 0.0 {
        return false;
    }
    let placed_radius_m = (crop_px + GROWTH_PX) * one_pixel_world_m(star, star.sky_radius_m);
    // The grown square's corners on the picture: kept when any part of it may cover a pixel. A square that crosses the
    // eye's plane is kept whole (the clip would cut it there).
    var lo = vec2<f32>(3.4e38);
    var hi = vec2<f32>(-3.4e38);
    var front = 0u;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let clip = points.clip_from_view * vec4<f32>(placed + vec3<f32>(CORNERS[k] * placed_radius_m, 0.0), 1.0);
        if clip.w > 0.0 {
            front = front + 1u;
            let ndc = clip.xy / clip.w;
            lo = min(lo, ndc);
            hi = max(hi, ndc);
        }
    }
    let on_screen = (front == 4u) && all(hi >= vec2<f32>(-1.0)) && all(lo <= vec2<f32>(1.0));
    return on_screen || ((front > 0u) && (front < 4u));
}
