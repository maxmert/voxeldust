// ★ THE RAIN'S DROPS AND THE SNOW'S FLAKES — OVERCAST'S, PORTED WHOLE (ruling B405; Alan Fischer's Overcast for Godot 4, MIT,
// `addons/overcast/shaders/falling.gdshaderinc`, `rain.gdshader`, `snow.gdshader` and `overcast_weather.gd`'s drops, flakes and
// their constants; THIRD_PARTY_NOTICES.md). Translated to WGSL and changed only where our rules force:
//   - its rain amount (0 dry … 1 a downpour) is the law's rate as its own forecast reads one: `√(mm/h ÷ 10)`
//     (`overcast_forecast.gd`'s `_DOWNPOUR`), the snow's share the law's (Jennings et al. 2018), the wind the climate's;
//   - the boxes stand in the planet's frame (each a cube of the box's horizontal side, the vertical fade at Overcast's own height,
//     the counts raised by the cube's extra height so the drops a cubic metre are Overcast's), falling along the eye's down;
//   - the fall each drop has made is kept in whole boxes and a rest (an integer count of the boxes fallen, and the rest under
//     one box), so a drop's own pace multiplies it exactly and the fall never wraps with a jump (Overcast wraps at 16 384 m);
//   - the light on them is the scene's under the clouds (`clouds_march.wesl`'s `rain_here_now`: a white surface's radiance);
//   - they are tested against the scene's depth by hand (drawn after the reconstruction, at the display's pixels).

import bevy_render::view::View;
import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

struct RainHere {
    rain: vec4<f32>,
    drop: vec4<f32>,
    flake: vec4<f32>,
    eye: vec4<f32>,
    rain_axis: vec4<f32>,
    rain_across: vec4<f32>,
    snow_axis: vec4<f32>,
    snow_across: vec4<f32>,
    sky: vec4<f32>,
    // rgb: a white surface's radiance under the clouds at the eye (the light the drops and flakes are seen in).
    ground: vec4<f32>,
    sun: vec4<f32>,
    sun_dir: vec4<f32>,
    fresh: vec4<f32>,
    storm: vec4<f32>,
}

// The client's words each frame (`clouds.rs`'s `RainBox`).
struct RainBox {
    // xyz: the eye's place in the planet's frame modulo the drops' box; w: one when the drops draw.
    eye_mod: vec4<f32>,
    // xyz: the climate's wind at the eye, the planet's frame, m/s; w: this frame's step, s.
    wind: vec4<f32>,
    // xyz: the eye's down, the planet's frame; w: the wall clock, s (wrapped; the flakes' sway and tumble).
    down: vec4<f32>,
    // xyz: the eye's place modulo the flakes' box; w: the most instances drawn.
    eye_mod_flakes: vec4<f32>,
    // The rotation from the planet's frame into render space.
    render_from_planet: mat4x4<f32>,
    // xyz: the eye's own velocity over the planet, the planet's frame, m/s (the far rain's grid stays in the world).
    eye_velocity: vec4<f32>,
    // ★ THE LIGHTNING'S BOLTS (ruling B407, `lightning.rs`): each line's points in render space (w its width, m), and each line's
    // intensity, cd a metre (w the lines drawn).
    bolts: array<vec4<f32>, 387>,
    bolt_lines: vec4<f32>,
    // ★ THE FLASH (`lightning.rs`'s `BoltsNow::flash`): xyz its point in render space, w its light, lm over the eye's time
    // (nought: none); x the storm cloud's diffusing radius round it, m (nought: no cloud), y its illuminance at the eye, lux.
    flash: vec4<f32>,
    flash_more: vec4<f32>,
}

struct RainView {
    view_from_clip: mat4x4<f32>,
    world_from_view: mat4x4<f32>,
    // x: one display pixel's angle, radians; zw: the display's size, pixels.
    pixel: vec4<f32>,
    clip_from_world: mat4x4<f32>,
}

struct DrawArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

// ★ WHAT FALLS, carried from frame to frame on the card (Overcast integrates `fallen` and `drift` on the CPU; here the rate is
// the card's own, so the card integrates them).
struct Falling {
    // Whole boxes the drops and the flakes have fallen at their own speed (wrapping as integers).
    drop_turns: u32,
    flake_turns: u32,
    drops: u32,
    flakes: u32,
    // The rest of each fall under one box, m; the drops' and the flakes' amounts (rainfall, snowfall).
    rest: vec4<f32>,
    // How far the wind has carried each, wrapped in its box (planet's frame, m).
    drop_drift: vec4<f32>,
    flake_drift: vec4<f32>,
    // x: the splashes drawn; y: whole streak gaps the far rain has fallen.
    more: vec4<u32>,
    // ★ THE FAR RAIN'S GRID (Overcast's `rain_haze.gdshader`): xy the eye's place on the grid less the wind's carry (east, north,
    // m, wrapped where the grid repeats), z the eye's height on it (m, wrapped), w the rest of the far fall under one gap.
    far: vec4<f32>,
}

@group(0) @binding(1) var<storage, read> here: RainHere;
@group(0) @binding(3) var<uniform> rain_box: RainBox;

// Overcast's constants (`overcast_weather.gd`, `rain.gdshader`, `snow.gdshader`).
const DROP_BOX: vec2<f32> = vec2<f32>(36.0, 24.0);
const FLAKE_BOX: vec2<f32> = vec2<f32>(24.0, 16.0);
const DROPS_LIGHT: f32 = 3000.0;
const DROPS_HEAVY: f32 = 40000.0;
const FLAKES_LIGHT: f32 = 8000.0;
const FLAKES_HEAVY: f32 = 50000.0;
const DOWNPOUR_MM_H: f32 = 10.0;
const DROP_COLOR: vec3<f32> = vec3<f32>(0.75, 0.8, 0.9);
const DROP_LIGHT: f32 = 0.85;
const FLAKE_COLOR: vec3<f32> = vec3<f32>(0.95, 0.96, 1.0);
const FLAKE_DIM: f32 = 0.7;
const FLAKE_SWAY: f32 = 0.35;
const FLAKE_SWAY_RATE: f32 = 1.3;
// Overcast's splashes (`splash.gdshader`, `overcast_weather.gd`): their counts, the seconds between one instance's splashes and
// how long each lasts, its droplets' spread and height, the box (m, square) round the eye, the opacity and the droplets.
const SPLASHES_LIGHT: f32 = 150.0;
const SPLASHES_HEAVY: f32 = 2500.0;
const SPLASH_PERIOD_S: f32 = 0.6;
const SPLASH_LIFE_S: f32 = 0.22;
const SPLASH_SPREAD_M: f32 = 0.22;
const SPLASH_HEIGHT_M: f32 = 0.11;
const SPLASH_BOX_M: f32 = 28.0;
const SPLASH_OPACITY: f32 = 0.6;
const SPLASH_DROPLETS: i32 = 7;
// Where a splash looks for the ground: this far under the eye at its spot (a walker's eye), and the most the ground found
// there may stand off it before the spot is left dry; the least a surface's up for rain to splash on it.
const SPLASH_EYE_M: f32 = 1.7;
const SPLASH_FLOOR_REACH_M: f32 = 4.0;
const SPLASH_UP: f32 = 0.7;
// ★ Overcast's far rain (`rain_haze.gdshader`, `overcast_weather.gd`): by horizontal distance from where the drops' box fades out
// to FAR_END, a column of streaks per CELL of a grid fixed in the world (repeating every WRAP cells), each streak a gap apart
// up its column; the far streaks' opacity at a downpour and the far flakes' at a blizzard.
const FAR_NEAR_M: f32 = 12.0;
const FAR_END_M: f32 = 50.0;
const FAR_CELL_M: f32 = 0.9;
const FAR_WRAP_CELLS: f32 = 1024.0;
const FAR_WRAP_M: f32 = 921.6;
const FAR_HEIGHT_WRAP_M: f32 = 4096.0;
const FAR_MAX_CELLS: i32 = 96;
const FAR_OPACITY: f32 = 0.6;
const FAR_SNOW_OPACITY: f32 = 0.8;

// The far streaks' gap, m: rain's five streak lengths, snow's 3 m (a column of flakes would read as beads).
fn far_gap(snow: bool, rainfall: f32, snowfall: f32) -> f32 {
    return select(mix_f(0.3, 0.55, clamp(rainfall, 0.0, 1.0)) * 5.0, 3.0, snow);
}
const TAU_RAIN: f32 = 6.283185307179586;

fn overcast_hash(n: u32) -> vec4<f32> {
    var v = vec4<u32>(n) * vec4<u32>(1597334677u, 3812015801u, 2798796415u, 1979697957u);
    v = (v.yzwx ^ (v >> vec4<u32>(15u))) * vec4<u32>(2246822519u, 3266489917u, 668265263u, 374761393u);
    v ^= v >> vec4<u32>(13u);
    return vec4<f32>(v) / 4294967295.0;
}

fn mix_f(a: f32, b: f32, t: f32) -> f32 {
    return a + (b - a) * t;
}

// The amount Overcast reads (0 dry … 1 a downpour, more past it), from the rate at the eye.
fn amount_of(rate: f32) -> f32 {
    return select(0.0, sqrt(rate / DOWNPOUR_MM_H), rate >= 0.05);
}

// The cube's extra height over Overcast's box: the counts are raised by it, so a cubic metre holds Overcast's drops.
fn cube_share(b: vec2<f32>) -> f32 {
    return b.x / b.y;
}

// ---------------------------------------------------------------------------------------------------------------------------
// THE STEP: one thread a frame — the amounts, the counts (the draw's indirect words), the falls and the drifts.

@group(0) @binding(4) var<storage, read_write> draw_args: array<DrawArgs, 2>;
@group(0) @binding(8) var<storage, read_write> falling_rw: Falling;

@compute @workgroup_size(1, 1, 1)
fn advance_drops() {
    var f = falling_rw;
    let on = here.rain.z > 0.5 && rain_box.eye_mod.w > 0.5;
    let amount = select(0.0, amount_of(here.rain.x), on);
    let snow = clamp(here.rain.y, 0.0, 1.0);
    let rainfall = amount * (1.0 - snow);
    let snowfall = amount * snow;
    let most = u32(rain_box.eye_mod_flakes.w);
    let drops = select(0.0, mix_f(DROPS_LIGHT, DROPS_HEAVY, rainfall) * cube_share(DROP_BOX), rainfall > 0.0);
    let flakes = select(0.0, mix_f(FLAKES_LIGHT, FLAKES_HEAVY, snowfall) * cube_share(FLAKE_BOX), snowfall > 0.0);
    f.drops = min(u32(drops), most);
    f.flakes = min(u32(flakes), most - f.drops);
    f.rest.z = rainfall;
    f.rest.w = snowfall;
    let dt = rain_box.wind.w;
    // Rain falls at its terminal speed, a few m/s for drizzle and ~9 for a downpour's big drops; flakes about a metre a second.
    let drop_fall = mix_f(6.0, 9.5, clamp(rainfall, 0.0, 1.0));
    let flake_fall = mix_f(0.8, 1.5, clamp(snowfall, 0.0, 1.0));
    f.rest.x += drop_fall * dt;
    let drop_whole = floor(f.rest.x / DROP_BOX.x);
    f.rest.x -= drop_whole * DROP_BOX.x;
    f.drop_turns += u32(drop_whole);
    f.rest.y += flake_fall * dt;
    let flake_whole = floor(f.rest.y / FLAKE_BOX.x);
    f.rest.y -= flake_whole * FLAKE_BOX.x;
    f.flake_turns += u32(flake_whole);
    let carried = rain_box.wind.xyz * dt;
    let d = f.drop_drift.xyz + carried;
    f.drop_drift = vec4<f32>(d - DROP_BOX.x * floor(d / DROP_BOX.x), 0.0);
    let e = f.flake_drift.xyz + carried;
    f.flake_drift = vec4<f32>(e - FLAKE_BOX.x * floor(e / FLAKE_BOX.x), 0.0);
    // ★ THE FAR RAIN'S GRID: the eye's motion along its east and north (the planet's frame at the eye) and up, less the wind's
    // carry, and the far streaks' fall in whole gaps and a rest.
    let up_p = -rain_box.down.xyz;
    let east_p = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), up_p) + vec3<f32>(1.0e-6, 0.0, 0.0));
    let north_p = cross(up_p, east_p);
    let moved = (rain_box.eye_velocity.xyz - rain_box.wind.xyz) * dt;
    let flat = f.far.xy + vec2<f32>(dot(moved, east_p), dot(moved, north_p));
    f.far = vec4<f32>(flat - FAR_WRAP_M * floor(flat / FAR_WRAP_M), 0.0, f.far.w);
    let height = f.far.z + dot(rain_box.eye_velocity.xyz, up_p) * dt;
    f.far.z = height - FAR_HEIGHT_WRAP_M * floor(height / FAR_HEIGHT_WRAP_M);
    let far_snow = snow >= 0.5;
    let gap = far_gap(far_snow, rainfall, snowfall);
    f.far.w += select(drop_fall, flake_fall, far_snow) * dt;
    let far_whole = floor(f.far.w / gap);
    f.far.w -= far_whole * gap;
    f.more.y += u32(far_whole);
    // Overcast's splashes: `splashes_light` at the least, `splashes_heavy` at a downpour.
    f.more.x = select(0u, u32(mix_f(SPLASHES_LIGHT, SPLASHES_HEAVY, rainfall)), rainfall > 0.0);
    falling_rw = f;
    draw_args[0] = DrawArgs(6u, f.drops + f.flakes, 0u, 0u);
    draw_args[1] = DrawArgs(6u, f.more.x, 0u, 0u);
}

// ---------------------------------------------------------------------------------------------------------------------------
// THE DRAW.

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(5) var<uniform> rain_view: RainView;
@group(0) @binding(6) var scene_depth: texture_depth_2d;
@group(0) @binding(9) var<storage, read> falling: Falling;
// ★ The clouds' resolved light and transmittance (`clouds.rs`; the sky's flash lights the cloud the pixel sees).
@group(0) @binding(10) var clouds_resolved: texture_2d<f32>;
@group(0) @binding(11) var clouds_sampler: sampler;

// ★ THE DROPS' FLASH (Overcast's `_DROP_FLASH`: the drops lit by the strike): the light a drop takes, the ground's (the
// illuminance on it over π, `here.ground`) and the flash's at the eye in the same units, `E/π`, in the flash's tint.
fn fall_light() -> vec3<f32> {
    return here.ground.rgb + FLASH_TINT * rain_box.flash_more.y * 0.31830989;
}

struct FallOut {
    @builtin(position) position: vec4<f32>,
    // xy: the quad's UV (Godot's: y down from the top edge); z: the fade; w: the distance from the eye, m.
    @location(0) uv_fade: vec4<f32>,
    // rgb: the colour seen; a: the opacity.
    @location(1) color: vec4<f32>,
    // x: one for a flake; y: its blur; z: its shade.
    @location(2) kind: vec4<f32>,
}

// A fall of `turns` whole boxes and `rest` metres at `pace`, in the box `side`: wrapped, the pace's share of the whole boxes
// counted exactly (sixteen fraction bits of the pace).
fn fallen(turns: u32, rest: f32, pace: f32, side: f32) -> f32 {
    let pace_q = u32(pace * 65536.0);
    let whole = f32((turns * pace_q) & 0xffffu) / 65536.0;
    return side * whole + rest * f32(pace_q) / 65536.0;
}

// Where `start` (a point in the unit box) stands after falling `down_m` metres and drifting by `drift`, wrapped round the eye:
// its offset from the eye in the planet's frame.
fn fall_place(start: vec3<f32>, down_m: f32, drift: vec3<f32>, eye_mod: vec3<f32>, side: f32) -> vec3<f32> {
    let p = start * side + drift + rain_box.down.xyz * down_m - eye_mod;
    return p - side * round(p / side);
}

// How much of one at `rel` to draw: faded toward its box's faces, right at the lens.
fn fall_fade(rel: vec3<f32>, up: vec3<f32>, b: vec2<f32>) -> f32 {
    let dist = length(rel);
    let v = dot(rel, up);
    let flat = length(rel - up * v);
    return smoothstep(b.x * 0.5, b.x * 0.3, flat) * smoothstep(b.y * 0.5, b.y * 0.35, abs(v)) * smoothstep(0.2, 1.0, dist);
}

// The quad's corner `c` (0..5) as Godot's QuadMesh: x and y in ±0.5, UV y down from the top.
fn corner_of(c: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5), vec2<f32>(0.5, -0.5),
        vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, -0.5),
    );
    return corners[c];
}

@vertex
fn drop_vertex(@builtin(vertex_index) c: u32, @builtin(instance_index) index: u32) -> FallOut {
    var out: FallOut;
    out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    let corner = corner_of(c);
    out.uv_fade = vec4<f32>(corner.x + 0.5, 0.5 - corner.y, 0.0, 0.0);
    let up = here.eye.xyz;
    let light = fall_light();
    let eye = view.world_position;
    let pixel_rad = rain_view.pixel.x;
    let time = rain_box.down.w;
    var world: vec3<f32>;
    var dist: f32;
    if index < falling.drops {
        // ★ A RAINDROP (rain.gdshader).
        let rainfall = falling.rest.z;
        let heavy = clamp(rainfall, 0.0, 1.0);
        let h = overcast_hash(index + 1u);
        let g = overcast_hash(index + 0x9e3779b9u);
        // Most drops are fine, a few are big: those fall faster, and catch more light.
        let size = g.x * g.x * g.x;
        let pace = mix_f(0.85, 1.2, size) * mix_f(0.95, 1.05, h.w);
        let speed = mix_f(6.0, 9.5, heavy) * pace;
        let len = mix_f(0.3, 0.55, heavy) * mix_f(0.75, 1.25, size);
        let down_m = fallen(falling.drop_turns, falling.rest.x, pace, DROP_BOX.x);
        let rel_p = fall_place(h.xyz, down_m, falling.drop_drift.xyz, rain_box.eye_mod.xyz, DROP_BOX.x);
        let rel = (rain_box.render_from_planet * vec4<f32>(rel_p, 0.0)).xyz;
        dist = length(rel);
        var fade = fall_fade(rel, up, DROP_BOX) * mix_f(0.5, 1.8, size);
        if fade <= 0.0 {
            return out;
        }
        let width = mix_f(0.004, 0.007, heavy) * mix_f(0.7, 1.8, size);
        let pixel = dist * pixel_rad;
        let w = max(width, pixel);
        // A drop shows by the sky it refracts, against what is behind it: bright against the ground, hardly at all against
        // the sky itself. Right by the eye a drop is a blur, not a bar across the view.
        fade *= width / w * mix_f(1.0, 0.35, smoothstep(-0.05, 0.5, dot(rel, up) / dist));
        fade *= mix_f(0.25, 1.0, smoothstep(0.8, 3.0, dist));
        let wind = (rain_box.render_from_planet * vec4<f32>(rain_box.wind.xyz, 0.0)).xyz;
        let flat_wind = wind - up * dot(wind, up);
        let axis = normalize(flat_wind - up * speed);
        let side = normalize(cross(axis, rel + vec3<f32>(1.0e-4)));
        world = eye + rel + side * corner.x * w + axis * corner.y * len;
        out.uv_fade.z = fade;
        out.color = vec4<f32>(DROP_COLOR * DROP_LIGHT * light, mix_f(0.3, 0.45, heavy));
        out.kind = vec4<f32>(0.0);
    } else {
        // ★ A SNOWFLAKE (snow.gdshader): slow, swaying, each a soft disc facing the camera.
        let i = index - falling.drops;
        let snowfall = falling.rest.w;
        let heavy = clamp(snowfall, 0.0, 1.0);
        let h = overcast_hash(i + 1u);
        let g = overcast_hash(i + 0x9e3779b9u);
        let down_m = fallen(falling.flake_turns, falling.rest.y, mix_f(0.7, 1.3, h.w), FLAKE_BOX.x);
        var rel_p = fall_place(h.xyz, down_m, falling.flake_drift.xyz, rain_box.eye_mod_flakes.xyz, FLAKE_BOX.x);
        var rel = (rain_box.render_from_planet * vec4<f32>(rel_p, 0.0)).xyz;
        // Each flake wanders either side of its line (the planet's east and north at the eye).
        let north = (rain_box.render_from_planet * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz;
        let east = normalize(cross(north, up) + vec3<f32>(1.0e-6, 0.0, 0.0));
        let north_flat = cross(up, east);
        let t = time * FLAKE_SWAY_RATE * mix_f(0.6, 1.4, g.x);
        let sway = FLAKE_SWAY * mix_f(0.4, 1.0, g.y) * vec2<f32>(sin(t + g.z * TAU_RAIN), cos(t * 0.73 + g.w * TAU_RAIN));
        rel += east * sway.x + north_flat * sway.y;
        dist = length(rel);
        var fade = fall_fade(rel, up, FLAKE_BOX);
        if fade <= 0.0 {
            return out;
        }
        let k = fract(g.z * 13.0);
        // Tumbling, a flake catches the light and loses it.
        let tumble = 0.5 + 0.5 * sin(time * mix_f(2.0, 7.0, h.w) + g.x * TAU_RAIN);
        let shade = mix_f(FLAKE_DIM, 1.0, k * k) * mix_f(0.75, 1.0, tumble);
        // How out of focus: a flake right by the eye is a big soft blur, not a sharp dot.
        let blur = 1.0 - smoothstep(0.5, 2.5, dist);
        // Most flakes are small; a few are clumps several times their size.
        let size = mix_f(0.018, 0.03, heavy) * mix_f(0.5, 2.2, g.y * g.y * g.y) * (1.0 + 2.5 * blur);
        let pixel = dist * pixel_rad;
        let w = max(size, pixel);
        // A disc's coverage goes as its area; a blurred one spreads the same light wider.
        fade *= (size / w) * (size / w) / mix_f(1.0, 4.0, blur);
        let right = (rain_view.world_from_view * vec4<f32>(1.0, 0.0, 0.0, 0.0)).xyz;
        let cam_up = (rain_view.world_from_view * vec4<f32>(0.0, 1.0, 0.0, 0.0)).xyz;
        world = eye + rel + (right * corner.x + cam_up * corner.y) * w;
        out.uv_fade.z = fade;
        out.color = vec4<f32>(FLAKE_COLOR * light, mix_f(0.8, 0.95, heavy));
        out.kind = vec4<f32>(1.0, blur, shade, 0.0);
    }
    out.uv_fade.w = dist;
    out.position = rain_view.clip_from_world * vec4<f32>(world, 1.0);
    return out;
}

@fragment
fn drop_fragment(in: FallOut) -> @location(0) vec4<f32> {
    let uv = in.uv_fade.xy;
    var a: f32;
    var color: vec3<f32>;
    if in.kind.x < 0.5 {
        // Brightest toward the head, tapering off to the tail and soft across.
        let profile = smoothstep(0.0, 0.25, uv.y) * smoothstep(1.0, 0.6, uv.y);
        let across = 1.0 - abs(uv.x * 2.0 - 1.0);
        a = min(in.color.a * in.uv_fade.z * profile * mix_f(0.5, 1.0, across), 1.0);
        color = in.color.rgb;
    } else {
        let r = length(uv * 2.0 - 1.0);
        a = min(in.color.a * in.uv_fade.z * smoothstep(1.0, mix_f(0.2, 0.0, in.kind.y), r), 1.0);
        color = in.color.rgb * mix_f(in.kind.z, 1.0, in.kind.y);
    }
    if a <= 0.0 {
        discard;
    }
    // The scene's depth at this display pixel, in its main pass's region: a drop behind the scene is not drawn.
    let main = view.main_pass_viewport;
    let suv = in.position.xy / rain_view.pixel.zw;
    let texel = clamp(vec2<i32>(main.xy + suv * main.zw), vec2<i32>(main.xy), vec2<i32>(main.xy + main.zw) - 1);
    let depth = textureLoad(scene_depth, texel, 0);
    if depth > 0.0 {
        let ndc = vec2<f32>(suv.x * 2.0 - 1.0, 1.0 - suv.y * 2.0);
        let hit = rain_view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        if length(hit.xyz / hit.w) < in.uv_fade.w {
            discard;
        }
    }
    return vec4<f32>(color * view.exposure * a, a);
}

// ---------------------------------------------------------------------------------------------------------------------------
// ★ THE SPLASHES (Overcast's `splash.gdshader`, ruling B405): each instance a splash of droplets thrown up and falling back, then
// it lands again somewhere else. Overcast places them on its rain floor (a baked height map); here, as Lagarde's Remember Me does,
// on the surface the scene's depth shows: the spot under the eye's foot level at a place drawn in Overcast's box, read along its
// pixel's ray, kept where it faces up and stands near that level (no rain floor yet: under cover it splashes too, registered).
// The droplets' look is Overcast's; the ring on standing water is the puddles' ripples (the lighting's).

struct SplashOut {
    @builtin(position) position: vec4<f32>,
    // xy: the quad's UV; z: the fade; w: the distance from the eye, m.
    @location(0) uv_fade: vec4<f32>,
    // rgb: the colour; a: the splash's age (0 … 1 its life).
    @location(1) color_age: vec4<f32>,
    // x: the splash's seed.
    @location(2) seed: vec4<f32>,
}

// The render-space point the scene's depth shows at a display uv, and whether one is drawn there.
fn scene_point(uv: vec2<f32>) -> vec4<f32> {
    let main = view.main_pass_viewport;
    let texel = clamp(vec2<i32>(main.xy + uv * main.zw), vec2<i32>(main.xy), vec2<i32>(main.xy + main.zw) - 1);
    let depth = textureLoad(scene_depth, texel, 0);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let v = rain_view.view_from_clip * vec4<f32>(ndc, max(depth, 1.0e-7), 1.0);
    let world = (rain_view.world_from_view * vec4<f32>(v.xyz / v.w, 1.0)).xyz;
    return vec4<f32>(world, select(0.0, 1.0, depth > 0.0));
}

fn display_uv(world: vec3<f32>) -> vec3<f32> {
    let clip = rain_view.clip_from_world * vec4<f32>(world, 1.0);
    let ndc = clip.xy / clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, clip.w);
}

@vertex
fn splash_vertex(@builtin(vertex_index) c: u32, @builtin(instance_index) index: u32) -> SplashOut {
    var out: SplashOut;
    out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    let corner = corner_of(c);
    out.uv_fade = vec4<f32>(corner.x + 0.5, 0.5 - corner.y, 0.0, 0.0);
    let time = rain_box.down.w;
    let h = overcast_hash(index + 3u);
    let t = time / SPLASH_PERIOD_S + h.w;
    let cycle = floor(t);
    let age = fract(t) * SPLASH_PERIOD_S / SPLASH_LIFE_S;
    if age >= 1.0 {
        return out;
    }
    let r = overcast_hash(index * 7919u + u32(i32(cycle) & 0x7fffffff) * 104729u + 11u);
    let up = here.eye.xyz;
    let eye = view.world_position;
    let north = (rain_box.render_from_planet * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz;
    let east = normalize(cross(north, up) + vec3<f32>(1.0e-6, 0.0, 0.0));
    let north_flat = cross(up, east);
    let spot = eye - up * SPLASH_EYE_M + (east * (r.x - 0.5) + north_flat * (r.y - 0.5)) * SPLASH_BOX_M;
    let at = display_uv(spot);
    if at.z <= 0.05 || any(at.xy < vec2<f32>(0.0)) || any(at.xy > vec2<f32>(1.0)) {
        return out;
    }
    let hit = scene_point(at.xy);
    if hit.w < 0.5 || abs(dot(hit.xyz - spot, up)) > SPLASH_FLOOR_REACH_M {
        return out;
    }
    let px = 2.0 / rain_view.pixel.zw;
    let ax = scene_point(at.xy + vec2<f32>(px.x, 0.0)).xyz - hit.xyz;
    let ay = scene_point(at.xy + vec2<f32>(0.0, px.y)).xyz - hit.xyz;
    let n = normalize(cross(ay, ax));
    if abs(dot(n, up)) < SPLASH_UP {
        return out;
    }
    let rel = hit.xyz - eye;
    let flat = length(rel - up * dot(rel, up));
    let fade = smoothstep(SPLASH_BOX_M * 0.5, SPLASH_BOX_M * 0.3, flat) * mix_f(0.6, 1.0, r.w);
    if fade <= 0.0 {
        return out;
    }
    let s = mix_f(0.7, 1.3, r.w);
    // Upright, turned to face the eye about the up.
    let side = normalize(cross(up, eye - hit.xyz) + vec3<f32>(1.0e-4, 0.0, 0.0));
    let world = hit.xyz + side * corner.x * SPLASH_SPREAD_M * s + up * ((corner.y + 0.5) * SPLASH_HEIGHT_M * s + 0.005);
    out.position = rain_view.clip_from_world * vec4<f32>(world, 1.0);
    out.uv_fade.z = fade;
    out.uv_fade.w = length(rel);
    out.color_age = vec4<f32>(DROP_COLOR * DROP_LIGHT * fall_light(), age);
    out.seed = vec4<f32>(r.z, 0.0, 0.0, 0.0);
    return out;
}

@fragment
fn splash_fragment(in: SplashOut) -> @location(0) vec4<f32> {
    let age = in.color_age.a;
    let seed = in.seed.x;
    // x across, −1 to 1; y up from the ground, 0 to 1.
    let q = vec2<f32>(in.uv_fade.x * 2.0 - 1.0, 1.0 - in.uv_fade.y);
    var a = 0.0;
    // Droplets thrown up, rising and falling back.
    for (var i = 0; i < SPLASH_DROPLETS; i++) {
        let fi = f32(i);
        let k1 = fract(seed * 13.7 + fi * 0.618);
        let k2 = fract(seed * 7.3 + fi * 0.382);
        let out_x = cos(k1 * TAU_RAIN) * mix_f(0.4, 1.0, k2);
        let rise = mix_f(0.45, 1.0, k1 * k2);
        let c = vec2<f32>(out_x * age, rise * 4.0 * age * (1.0 - age));
        let rad = mix_f(0.09, 0.045, age);
        a += smoothstep(rad, rad * 0.3, length((q - c) * vec2<f32>(1.0, SPLASH_HEIGHT_M / SPLASH_SPREAD_M * 2.0)))
            * select(0.0, 1.0, c.y >= 0.0);
    }
    a = min(a, 1.0) * SPLASH_OPACITY * in.uv_fade.z * (1.0 - age * age);
    if a <= 0.0 {
        discard;
    }
    // Hidden by what stands in front of it (grass, a stem), not by its own ground.
    let main = view.main_pass_viewport;
    let suv = in.position.xy / rain_view.pixel.zw;
    let texel = clamp(vec2<i32>(main.xy + suv * main.zw), vec2<i32>(main.xy), vec2<i32>(main.xy + main.zw) - 1);
    let depth = textureLoad(scene_depth, texel, 0);
    if depth > 0.0 {
        let ndc = vec2<f32>(suv.x * 2.0 - 1.0, 1.0 - suv.y * 2.0);
        let hit = rain_view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        if length(hit.xyz / hit.w) < in.uv_fade.w - 0.3 {
            discard;
        }
    }
    return vec4<f32>(in.color_age.rgb * view.exposure * a, a);
}

// ---------------------------------------------------------------------------------------------------------------------------
// ★ THE FAR RAIN (Overcast's `rain_haze.gdshader`'s streaks, ruling B405): past the drops' box, columns of falling streaks on a
// grid fixed in the world, found by stepping the view ray's track over the ground through the grid's cells (Amanatides & Woo);
// each drawn only in front of the scene. The haze Overcast draws with them is the law's far medium here (W4.3; Overcast's own
// density owed the owner's word). The grid stands on the eye's east and north and its up, carried with the eye's own motion and
// against the wind's (the step's `far`).

fn far_hash(a: f32, b: f32, c: f32) -> vec3<f32> {
    var v = vec3<u32>(bitcast<u32>(i32(a)), bitcast<u32>(i32(b)), bitcast<u32>(i32(c))) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3<f32>(v) / 4294967295.0;
}

fn far_cell_hash(cell: vec2<f32>, c: f32) -> vec3<f32> {
    let id = cell - FAR_WRAP_CELLS * floor(cell / FAR_WRAP_CELLS);
    return far_hash(id.x, id.y, c);
}

// In column `cell`, the streak slot at height `y`: metres above the slot's head, and its index.
fn far_slot(cell: vec2<f32>, y: f32, gap: f32) -> vec2<f32> {
    let hc = far_cell_hash(cell, 1.0);
    let pace = mix_f(0.85, 1.15, hc.x);
    // The column's fall at its own pace, the whole gaps' share exact (sixteen fraction bits of the pace).
    let pace_q = u32(pace * 65536.0);
    let fallen = gap * f32((falling.more.y * pace_q) & 0xffffu) / 65536.0 + falling.far.w * f32(pace_q) / 65536.0;
    let yy = y + fallen + hc.y * gap;
    return vec2<f32>(fract(yy / gap) * gap, floor(yy / gap));
}

// The streak, if any, in `slot` of column `cell` where the ray passes `miss` metres from it; `footprint` a pixel's width there.
fn far_streak(cell: vec2<f32>, slot: vec2<f32>, miss: f32, footprint: f32, length_m: f32, width_m: f32, presence: f32) -> f32 {
    let w = max(width_m, footprint);
    if miss >= w || far_cell_hash(cell, slot.y).x > presence {
        return 0.0;
    }
    let along = slot.x / length_m;
    let profile = smoothstep(0.0, 0.25, along) * smoothstep(1.0, 0.6, along);
    return profile * (width_m / w) * (1.0 - miss / w);
}

@fragment
fn far_fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let rainfall = falling.rest.z;
    let snowfall = falling.rest.w;
    let snow = here.rain.y >= 0.5;
    let amount = select(rainfall, snowfall, snow);
    if amount <= 0.0 {
        return vec4<f32>(0.0);
    }
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let at = rain_view.view_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize((rain_view.world_from_view * vec4<f32>(normalize(at.xyz / at.w), 0.0)).xyz);
    let main = view.main_pass_viewport;
    let texel = clamp(vec2<i32>(main.xy + in.uv * main.zw), vec2<i32>(main.xy), vec2<i32>(main.xy + main.zw) - 1);
    let depth = textureLoad(scene_depth, texel, 0);
    var dist = 1.0e9;
    if depth > 0.0 {
        let hit = rain_view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        dist = length(hit.xyz / hit.w);
    }
    let up = here.eye.xyz;
    let north = (rain_box.render_from_planet * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz;
    let east = normalize(cross(north, up) + vec3<f32>(1.0e-6, 0.0, 0.0));
    let north_flat = cross(up, east);
    let d = vec2<f32>(dot(dir, east), dot(dir, north_flat));
    let dir_up = dot(dir, up);
    let flat_len = length(d);
    if flat_len <= 0.001 {
        return vec4<f32>(0.0);
    }
    let heavy = clamp(amount, 0.0, 1.0);
    // The drops' (or the flakes') look far off: rain's streaks as the box's; a flake a dot no longer than it is wide.
    let flake = mix_f(0.018, 0.03, heavy);
    let length_m = select(mix_f(0.3, 0.55, heavy), flake * 1.5, snow);
    let width_m = select(mix_f(0.004, 0.007, heavy), flake, snow);
    let gap = far_gap(snow, rainfall, snowfall);
    // How full the slots are: the box's count over its downpour's (Overcast's `presence`), the opacity raised past it.
    let full = select(
        mix_f(DROPS_LIGHT, DROPS_HEAVY, rainfall) / DROPS_HEAVY,
        mix_f(FLAKES_LIGHT, FLAKES_HEAVY, snowfall) / FLAKES_HEAVY,
        snow,
    );
    let presence = clamp(full, 0.15, 1.0);
    let opacity = select(FAR_OPACITY, FAR_SNOW_OPACITY, snow) * max(full, 1.0);
    let pixel = rain_view.pixel.x;
    // Walked in the frame the wind carries them in, where every column stands still.
    let o = falling.far.xy;
    let eye_y = falling.far.z;
    let t0 = FAR_NEAR_M / flat_len;
    let t1 = min(FAR_END_M / flat_len, dist);
    var streak = 0.0;
    if t1 > t0 {
        let q = (o + d * t0) / FAR_CELL_M;
        var cell = floor(q);
        let step_dir = sign(d);
        let safe_d = vec2<f32>(select(1.0e-6, d.x, abs(d.x) > 1.0e-6), select(1.0e-6, d.y, abs(d.y) > 1.0e-6));
        let t_delta = abs(FAR_CELL_M / safe_d);
        var t_next = t0 + (cell + max(step_dir, vec2<f32>(0.0)) - q) * FAR_CELL_M / safe_d;
        var t = t0;
        let dd = dot(d, d);
        for (var i = 0; i < FAR_MAX_CELLS && t < t1; i++) {
            let column = (cell + mix(vec2<f32>(0.15), vec2<f32>(0.85), far_cell_hash(cell, 0.0).xy)) * FAR_CELL_M;
            var tc = clamp(dot(column - o, d) / dd, t0, t1);
            let slot_h = far_slot(cell, eye_y + dir_up * tc, gap);
            // A streak leans back upwind from its head: aimed again at where it is at that height.
            let leaned = column - far_lean() * slot_h.x;
            tc = clamp(dot(leaned - o, d) / dd, t0, t1);
            let miss = length(o + d * tc - leaned);
            let a = far_streak(cell, far_slot(cell, eye_y + dir_up * tc, gap), miss, tc * pixel, length_m, width_m, presence);
            if a > 0.0 {
                let flat_dist = tc * flat_len;
                streak += a * smoothstep(FAR_NEAR_M, FAR_NEAR_M + 4.0, flat_dist)
                    * smoothstep(FAR_END_M, FAR_END_M - 10.0, flat_dist);
            }
            if t_next.x < t_next.y {
                t = t_next.x;
                t_next.x += t_delta.x;
                cell.x += step_dir.x;
            } else {
                t = t_next.y;
                t_next.y += t_delta.y;
                cell.y += step_dir.y;
            }
        }
    }
    // Against the sky, rain has little to stand out from.
    streak *= mix_f(1.0, 0.35, smoothstep(-0.05, 0.5, dir_up));
    streak = min(streak * opacity, 1.0);
    if streak <= 0.0 {
        return vec4<f32>(0.0);
    }
    let light = fall_light();
    let color = select(DROP_COLOR * DROP_LIGHT * light, FLAKE_COLOR * light * mix_f(FLAKE_DIM, 1.0, 0.5), snow);
    return vec4<f32>(color * view.exposure * streak, streak);
}

// Metres the wind carries a far streak sideways per metre it falls (east, north): each streak leans with it.
fn far_lean() -> vec2<f32> {
    let up_p = -rain_box.down.xyz;
    let east_p = normalize(cross(vec3<f32>(0.0, 0.0, 1.0), up_p) + vec3<f32>(1.0e-6, 0.0, 0.0));
    let north_p = cross(up_p, east_p);
    let fall = select(mix_f(6.0, 9.5, clamp(falling.rest.z, 0.0, 1.0)), mix_f(0.8, 1.5, clamp(falling.rest.w, 0.0, 1.0)),
                      here.rain.y >= 0.5);
    return vec2<f32>(dot(rain_box.wind.xyz, east_p), dot(rain_box.wind.xyz, north_p)) / max(fall, 0.1);
}

// ---------------------------------------------------------------------------------------------------------------------------
// ★ THE LIGHTNING'S BOLTS (Overcast's `bolt.gdshader`, rulings B405, B407): one strip along each line's points, turned to face the
// eye, a white-hot core inside a soft blue glow, never thinner than two pixels (or a far bolt flickers away). Its light is the
// law's (`lightning.rs`): the line's intensity a metre over the strip's drawn width, Overcast's profile across it kept to that
// mean; dimmed by the rain between (the far medium's `0.365·R^0.63` km⁻¹) and hidden behind the scene.
const BOLT_POINTS: u32 = 129u;
const BOLT_COLOR: vec3<f32> = vec3<f32>(0.85, 0.9, 1.0);
// The profile's mean across the strip (`0.8·a²` and `1.5·smoothstep(0.65, 0.95, a)` over `a` from nought to one).
const BOLT_PROFILE_MEAN: f32 = 0.56666667;
const BOLT_RAIN_PER_KM: f32 = 0.365;

struct BoltOut {
    @builtin(position) position: vec4<f32>,
    // x: across the strip (−1 to 1); y: along it.
    @location(0) uv: vec2<f32>,
    // x: the strip's radiance at the profile's mean, cd/m²; y: the distance from the eye, m.
    @location(1) light: vec2<f32>,
}

@vertex
fn bolt_vertex(@builtin(vertex_index) c: u32, @builtin(instance_index) line: u32) -> BoltOut {
    var out: BoltOut;
    let seg = c / 6u;
    let corner = c % 6u;
    // Overcast's six: (i, −1), (i, 1), (i + 1, 1), (i, −1), (i + 1, 1), (i + 1, −1).
    let ends = array<u32, 6>(0u, 0u, 1u, 0u, 1u, 1u);
    let sides = array<f32, 6>(-1.0, 1.0, 1.0, -1.0, 1.0, -1.0);
    let k = seg + ends[corner];
    let base = line * BOLT_POINTS;
    let p = rain_box.bolts[base + k];
    // Each point's direction shared by the segments either side of it, so they join.
    let along = normalize(rain_box.bolts[base + min(k + 1u, BOLT_POINTS - 1u)].xyz - rain_box.bolts[base + max(k, 1u) - 1u].xyz);
    let to_eye = view.world_position - p.xyz;
    let dist = length(to_eye);
    let side = normalize(cross(along, to_eye) + vec3<f32>(1.0e-5));
    let half = max(p.w * 0.5, dist * rain_view.pixel.x * 2.0);
    let q = p.xyz + side * sides[corner] * half;
    out.position = rain_view.clip_from_world * vec4<f32>(q, 1.0);
    out.uv = vec2<f32>(sides[corner], f32(k) / f32(BOLT_POINTS - 1u));
    let intensity = select(select(rain_box.bolt_lines.z, rain_box.bolt_lines.y, line == 1u), rain_box.bolt_lines.x, line == 0u);
    out.light = vec2<f32>(intensity / (2.0 * half), dist);
    return out;
}

@fragment
// ★ THE SKY'S FLASH (Overcast's `flash.gdshaderinc`, its form; the light by law, the bolt's own): the clouds lit from within,
// brightest toward the strike, and the rain round it. Overcast multiplies the sky toward the flash and adds a glow, taking a
// third of it by day; here the light is the stroke's (`lightning.rs`: Krider's energy over the eye's time, lm), so the day's
// sky hides it by its own brightness and the night shows it whole:
// - THE CLOUD: a storm cloud diffuses the flash out through its surface — a sphere of the storm's half depth `R` round the flash
//   point carries its light `Φ` out over `4πR²`, a Lambertian surface of luminance `Φ/(4π²R²)`, seen over its disc's angle
//   (softly, the disc's own flux), where the pixel sees cloud (its transmittance's complement) and no scene stands before it;
// - THE RAIN: the rain's single scattering of the point source along the pixel's ray, its extinction the far medium's
//   `0.365·R^0.63` km⁻¹ (the bolt's), an isotropic phase (a stated simplification: drops scatter forward, so the side glow is
//   an upper bound), `Φσ/(16π²b)·[atan((L − l₀)/b) + atan(l₀/b)]` for a ray passing `b` from it, `l₀` along, to the scene or
//   twice the flash's distance.
const FLASH_TINT: vec3<f32> = vec3<f32>(0.9461, 0.9934, 1.2299);

@fragment
fn flash_fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let power = rain_box.flash.w;
    if power <= 0.0 {
        return vec4<f32>(0.0);
    }
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let at = rain_view.view_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize((rain_view.world_from_view * vec4<f32>(normalize(at.xyz / at.w), 0.0)).xyz);
    let main = view.main_pass_viewport;
    let texel = clamp(vec2<i32>(main.xy + in.uv * main.zw), vec2<i32>(main.xy), vec2<i32>(main.xy + main.zw) - 1);
    let depth = textureLoad(scene_depth, texel, 0);
    var scene = 1.0e30;
    if depth > 0.0 {
        let hit = rain_view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        scene = length(hit.xyz / hit.w);
    }
    let to_flash = rain_box.flash.xyz - view.world_position;
    let d = max(length(to_flash), 1.0);
    let l0 = dot(to_flash, dir);
    let b = max(length(to_flash - dir * l0), 1.0);
    var light = 0.0;
    let r = rain_box.flash_more.x;
    if r > 0.0 && scene > d - r {
        let theta = acos(clamp(l0 / d, -1.0, 1.0));
        let disc = atan(r / d);
        let cover = 1.0 - textureSampleLevel(clouds_resolved, clouds_sampler, in.uv, 0.0).a;
        light += power / (39.4784176 * r * r) * exp(-(theta * theta) / (disc * disc)) * cover;
    }
    let sigma = BOLT_RAIN_PER_KM * pow(max(here.rain.x, 0.0), 0.63) / 1000.0;
    let end = min(scene, max(l0, 0.0) + d);
    light += power * sigma / (157.913670 * b) * (atan((end - l0) / b) + atan(l0 / b));
    return vec4<f32>(FLASH_TINT * light * view.exposure, 0.0);
}

fn bolt_fragment(in: BoltOut) -> @location(0) vec4<f32> {
    let a = 1.0 - abs(in.uv.x);
    let profile = (BOLT_COLOR * a * a * 0.8 + vec3<f32>(smoothstep(0.65, 0.95, a)) * 1.5) / BOLT_PROFILE_MEAN;
    // The scene's depth at this display pixel: a bolt behind the ground is not drawn.
    let main = view.main_pass_viewport;
    let suv = in.position.xy / rain_view.pixel.zw;
    let texel = clamp(vec2<i32>(main.xy + suv * main.zw), vec2<i32>(main.xy), vec2<i32>(main.xy + main.zw) - 1);
    let depth = textureLoad(scene_depth, texel, 0);
    if depth > 0.0 {
        let ndc = vec2<f32>(suv.x * 2.0 - 1.0, 1.0 - suv.y * 2.0);
        let hit = rain_view.view_from_clip * vec4<f32>(ndc, depth, 1.0);
        if length(hit.xyz / hit.w) < in.light.y {
            discard;
        }
    }
    let through = exp(-BOLT_RAIN_PER_KM * pow(max(here.rain.x, 0.0), 0.63) * in.light.y / 1000.0);
    return vec4<f32>(profile * in.light.x * through * view.exposure, 0.0);
}

