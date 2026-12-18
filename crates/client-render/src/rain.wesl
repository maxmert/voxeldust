// ★ THE NEAR RAIN AND SNOW (WP4 slice W4.2, the weather design §18): the drops and flakes round the eye, drawn over the
// display picture after the clouds' composite, each display pixel by its own ray.
//
// THE LAYOUT (after Tatarchuk 2006, "Artist-directable real-time rain rendering in city environments", ATI ToyShop: layers of
// rain round the camera): the drops of one kind all move relative to the eye along ONE direction — the air's motion relative to
// the eye with the kind's fall (`clouds_march.wesl`'s `rain_here_now`) — so they stand on coaxial cylinders round that axis
// through the eye, a cylinder a layer at radii growing by a quarter, and each drop moves only along its cylinder's axis: its
// sheet coordinates are the angle round the axis (times the radius) and the distance along it, less the fall's scroll. The
// cells are fixed per layer — along the axis 0.3 m, across sized for one drop a cell at 300 visible drops a cubic metre (a
// whole number round the ring, never under two pixels) — so a change of the rain's rate only changes which drops stand (each
// cell's draws against the rate's presence), never where they stand. Past the layer whose cells reach two pixels a pixel holds
// more drops than the layers draw: the far rain's medium (W4.3) takes them.
//
// A DRAWN DROP: its size from its kind's spectrum (`rain_law.wesl`), its streak the axis's motion over the eye's integration
// time (`RainHere.rain.w`), its light its kind's (`RainHere.drop`, `.flake`). Its share of a pixel's light over that time: the
// share of the pixel's width it covers, `min(D, p)/p`, times the share of the time it holds a point of its path, `min(1, D/L)`
// (Garg & Nayar 2007, "Vision and rain": a drop's streak is its time over each pixel over the exposure). Drops nearer than the
// scene only (the scene's own depth).

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_render::view::View;
import vd_client_render::rain_law::{rain_lambda, snow_lambda, rain_number, snow_number, DROP_LEAST_MM, FLAKE_LEAST_MM, FLAKE_SIZE};

struct RainHere {
    rain: vec4<f32>,
    drop: vec4<f32>,
    flake: vec4<f32>,
    eye: vec4<f32>,
    rain_axis: vec4<f32>,
    rain_across: vec4<f32>,
    snow_axis: vec4<f32>,
    snow_across: vec4<f32>,
}

// The view's UNJITTERED projection's inverse and its rotation and place (render space); x of `pixel` one display pixel's
// angle, radians.
struct RainView {
    view_from_clip: mat4x4<f32>,
    world_from_view: mat4x4<f32>,
    pixel: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<storage, read> here: RainHere;
@group(0) @binding(2) var<uniform> rain_view: RainView;
@group(0) @binding(3) var scene_depth: texture_depth_2d;

const TWO_PI: f32 = 6.283185307179586;
const NEAREST_M: f32 = 0.3;
const LAYER_RATIO: f32 = 1.25;
const LAYERS: i32 = 24;
const CELL_ALONG_M: f32 = 0.3;
// The sheets' hash repeats every this many cells along (`clouds_march.wesl`'s `SCROLL_PERIOD_M` over `CELL_ALONG_M`).
const HASH_PERIOD: i32 = 1024;
const DROPS_PER_CELL: f32 = 3.0;
const CELL_DENSITY: f32 = 300.0;
const CELL_LEAST_PIXELS: f32 = 2.0;
// The longest streak the sheets follow, in cells along (a faster eye's streaks are cut there, registered).
const STREAK_CELLS: f32 = 7.0;

fn pcg3d(input: vec3<u32>) -> vec3<u32> {
    var v = input * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Four fractions from a drop's cell, layer, draw and kind.
fn drop_draws(cell: vec2<i32>, layer: i32, draw: i32, kind: u32) -> vec4<f32> {
    let a = pcg3d(vec3<u32>(bitcast<u32>(cell.x), bitcast<u32>(cell.y), u32(layer) * 16u + u32(draw) + kind * 4096u));
    let b = pcg3d(a.zxy ^ vec3<u32>(0x9e3779b9u));
    return vec4<f32>(vec4<u32>(a.xy, b.xy) >> vec4<u32>(8u)) / 16777216.0;
}

struct Drawn {
    light: vec3<f32>,
    through: f32,
}

// One kind's sheets along the ray `dir` up to the scene `scene` (metres): its axis and speed, its cross direction and scroll,
// its visible drops a cubic metre `number`, its spectrum's slope `lambda` from `least` mm, its light `radiance`.
fn sheets(
    dir: vec3<f32>,
    scene: f32,
    pixel: f32,
    integration_s: f32,
    axis_speed: vec4<f32>,
    across_scroll: vec4<f32>,
    number: f32,
    lambda: f32,
    least: f32,
    kind: u32,
    radiance: vec3<f32>,
    start: Drawn,
) -> Drawn {
    var out = start;
    let axis = axis_speed.xyz;
    let e1 = across_scroll.xyz;
    let e2 = cross(axis, e1);
    let s_a = dot(dir, axis);
    let radial = dir - axis * s_a;
    let rl = length(radial);
    // Looking along the axis the drops come straight at the eye (or leave it): no sheet holds them (registered).
    if rl < 1.0e-3 || number <= 0.0 {
        return out;
    }
    let turn = atan2(dot(radial, e2), dot(radial, e1)) / TWO_PI + 0.5;
    let along_tan = s_a / rl;
    let slant = sqrt(1.0 + along_tan * along_tan);
    let streak = axis_speed.w * integration_s;
    // Every loop's bound an integer held inside its range (a NaN cast to an integer is undefined on the card).
    let reach = clamp(i32(ceil(streak / CELL_ALONG_M)), 0, i32(STREAK_CELLS)) + 1;
    var d = NEAREST_M;
    for (var k = 0; k < LAYERS; k++) {
        let range = d * slant;
        let thick = d * (LAYER_RATIO - 1.0);
        let pixel_m = range * pixel;
        let sized = 1.0 / (CELL_DENSITY * CELL_ALONG_M * thick);
        if range > scene || out.through < 0.004 || sized < CELL_LEAST_PIXELS * pixel_m {
            break;
        }
        let rings = clamp(i32(round(TWO_PI * d / sized)), 1, 1048576);
        let ring = f32(rings);
        let cell_u = TWO_PI * d / ring;
        let u = turn * ring;
        let v = (d * along_tan - across_scroll.w) / CELL_ALONG_M;
        let held = number * cell_u * CELL_ALONG_M * thick;
        let draws = clamp(i32(ceil(held)), 0, i32(DROPS_PER_CELL));
        let presence = held / f32(max(draws, 1));
        let cu = i32(floor(u));
        let cv = i32(floor(v));
        // ★ A DROP ANYWHERE IN ITS CELL: where a drop's drawn half width reaches past a quarter of its cell across, the cells
        // either side are read too (an inset kept the far layers' drops in their cells' middles — a regular lattice, MEASURED
        // 2026-12-17 at the sea stand).
        let reach_across = select(0, 1, 0.5 * pixel_m > 0.25 * cell_u || 3.0e-3 > 0.25 * cell_u);
        for (var j = 0; j <= reach; j++) {
          for (var di = -reach_across; di <= reach_across; di++) {
            let column = cu + di;
            let cell = vec2<i32>(
                ((column % rings) + rings) % rings,
                (((cv + j) % HASH_PERIOD) + HASH_PERIOD) % HASH_PERIOD,
            );
            for (var i = 0; i < draws; i++) {
                let h = drop_draws(cell, k, i, kind);
                if presence <= 1.0 && h.x >= presence {
                    continue;
                }
                let size_mm = least - log(1.0 - 0.999 * h.w) / lambda;
                let width_m = select(size_mm, size_mm * FLAKE_SIZE, kind == 1u) * 1.0e-3;
                let half = 0.5 * max(width_m, pixel_m);
                var du = u - (f32(column) + h.y);
                du -= ring * round(du / ring);
                let across = abs(du) * cell_u;
                let ahead = (f32(cv + j) + h.z - v) * CELL_ALONG_M;
                if ahead < 0.0 || ahead > streak + width_m {
                    continue;
                }
                let cover = clamp((half + 0.5 * pixel_m - across) / pixel_m, 0.0, 1.0);
                var a = min(width_m, pixel_m) / pixel_m * min(1.0, width_m / max(streak, 1.0e-6)) * cover;
                if presence > 1.0 {
                    a = 1.0 - pow(1.0 - a, presence);
                }
                out.light += out.through * a * radiance;
                out.through *= 1.0 - a;
            }
          }
        }
        d *= LAYER_RATIO;
    }
    return out;
}

@fragment
fn rain_fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let r = here.rain;
    // (The bench's view 21: the near pass's inputs over the whole picture — red the rain round the eye over 2 mm/h, green one
    // under the clouds' base where the near rain may fall, blue the snow's share — opaque.)
    @if(RAIN_DEBUG)
    return vec4<f32>(r.x / 2.0, r.z, r.y, 1.0);
    if r.x <= 0.0 || r.z < 0.5 {
        return vec4<f32>(0.0);
    }
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let at = rain_view.view_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize((rain_view.world_from_view * vec4<f32>(normalize(at.xyz / at.w), 0.0)).xyz);
    // The scene's depth in its main pass's region (the clouds' march reads it so: under the render scale the scene fills the
    // top-left `main_pass_viewport` of its target).
    let main = view.main_pass_viewport;
    let depth_min = vec2<i32>(main.xy);
    let depth_max = vec2<i32>(main.xy + main.zw) - 1;
    let depth = textureLoad(scene_depth, clamp(vec2<i32>(main.xy + in.uv * main.zw), depth_min, depth_max), 0);
    var scene = 1.0e9;
    if depth > 0.0 {
        let hit = rain_view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        scene = length(hit.xyz / hit.w);
    }
    // The sea's surface stops the drops (the water is drawn after the depth read here): a falling ray meets the sea's level
    // at the eye's height over it, along its fall.
    let fall = -dot(dir, here.eye.xyz);
    if fall > 0.0 && here.eye.w > 0.0 {
        scene = min(scene, here.eye.w / fall);
    }
    var drawn = Drawn(vec3<f32>(0.0), 1.0);
    let rate = r.x;
    let snow = r.y;
    // (With the particles on, ruling B404's slice R1, they draw the rain; the sheets keep the snow's flakes until R6.)
    @if(!NO_RAIN_SHEETS)
    if snow < 0.999 {
        drawn = sheets(
            dir, scene, rain_view.pixel.x, r.w, here.rain_axis, here.rain_across,
            rain_number(rate) * (1.0 - snow), rain_lambda(rate), DROP_LEAST_MM, 0u, here.drop.rgb, drawn,
        );
    }
    if snow > 0.001 {
        drawn = sheets(
            dir, scene, rain_view.pixel.x, r.w, here.snow_axis, here.snow_across,
            snow_number(rate) * snow, snow_lambda(rate), FLAKE_LEAST_MM, 1u, here.flake.rgb, drawn,
        );
    }
    // Premultiplied: the blend keeps the picture times what passes, plus the drops' light.
    return vec4<f32>(drawn.light * view.exposure, 1.0 - drawn.through);
}
