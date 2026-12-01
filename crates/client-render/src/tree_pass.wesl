// ★ THE TREES' OWN BATCHED PASS (T1a; `docs/investigation/2026-11-25/forest_by_law_design.md` §9, the owner's "our own
// batched pass", B286/B287): ONE draw a batch — one mesh part of one variant's level of detail, every tree of it as an
// instance — into the engine's own passes, so the trees are lit by the ground's deferred light (the air, the sky light, the
// clouds' shadows, the haze) with no copy of it.
//
// DEPTH FIRST (`DEPTH_PASS`): the cutout runs ONCE, in the depth-only passes (the view's depth prepass and every shadow
// cascade), where the leaves' and needles' alpha discards; the surface pass (`GBUFFER_PASS`) then shades only the pixel the
// depth kept (its depth test EQUAL, no discard), so the GPU's hidden-surface removal works on the foliage — MEASURED on the
// ground (2026-11-03): a discard in the shading pass cost +9.4 ms against +4.4 ms without.
//
// THE PLACE: an instance stands in its batch's frame (its foot, its turn about the batch's up, its scale); the batch's frame
// is placed against the eye each frame (the floating origin, as every ground piece), last frame's beside it for the motion.

import bevy_pbr::render::mesh_view_bindings::view;
@if(MOTION) import bevy_pbr::prepass::bindings as prepass_bindings;
@if(GBUFFER_PASS) import bevy_pbr::deferred::functions::deferred_gbuffer_from_pbr_input;
@if(GBUFFER_PASS) import bevy_pbr::render::pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT};
@if(GBUFFER_PASS) import bevy_pbr::render::mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT;

// The batch's frame this frame and last: `origin.xyz` the frame's origin against the eye (metres), `facing` its rotation (a
// unit quaternion, x y z w).
struct Placement {
    origin: vec4<f32>,
    facing: vec4<f32>,
    prev_origin: vec4<f32>,
    prev_facing: vec4<f32>,
    // ★ THE WIND (T3, B304): at the crowns' tops in the frame's axes (m/s), its turbulence's intensity in `w`.
    wind: vec4<f32>,
    // The sway's two clocks (`tree_pass::sway_clocks`): this frame's (x, y) and last frame's (z, w), half a period apart.
    clock: vec4<f32>,
    // The first clock's weight this frame (x) and last frame (y).
    clock_w: vec4<f32>,
    // ★ The way to the star (xyz, the view's axes) and one where it shines (w; B313, the grass's light through its blades).
    sun: vec4<f32>,
    // ★ THE HONAMI'S GUST FIELD (G2, `try_grass::Gust`): the two bands' places at the frame's origin (cells, modulo the period)
    // and their cells per metre; the drift since last frame (m, the frame's axes) with the upper band's weight; the lower
    // band's index and the scale to one RMS (nought: no field).
    gust_a: vec4<f32>,
    gust_b: vec4<f32>,
    gust_v: vec4<f32>,
    gust_s: vec4<f32>,
}

@group(2) @binding(0) var<uniform> placement: Placement;

@group(3) @binding(0) var base_texture: texture_2d<f32>;
@group(3) @binding(1) var normal_texture: texture_2d<f32>;
@group(3) @binding(2) var orm_texture: texture_2d<f32>;
@group(3) @binding(3) var look_sampler: sampler;

// Every texture is read at the view's mip bias, as the engine's standard material reads its own (the reconstruction renders
// at a smaller scale and asks for a sharper level).

// The alpha a leaf or a needle covers (the pack's cutoff; the textures' mips keep the coverage at it, `ktx2_mips.py`).
const CUTOFF: f32 = 0.5;

struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @if(TANGENTS)
    @location(3) tangent: vec4<f32>,
    // The instance: its foot in the batch's frame and its scale (w), its turn (a unit quaternion).
    @location(5) foot_scale: vec4<f32>,
    @location(6) turn: vec4<f32>,
    // The crown's width over the height's scale (x): the law's crown diameter, the mesh's own across (x, z) beside its up (y);
    // ★ the crown's radius in metres (z: the branches' reach, T3).
    @location(7) stretch: vec4<f32>,
    // ★ The tree's sway (T3, `try_trees::sway_of`): its first mode's frequency (Hz), its top's deflection per square of the wind
    // at its top (m per (m/s)²), its height (m), its phase (0–1).
    @location(8) sway: vec4<f32>,
}

struct Varyings {
    // ★ INVARIANT: the surface pass tests its depth EQUAL against the depth pass's, so both must compute it bit for bit.
    @invariant @builtin(position) clip: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) world_tangent: vec4<f32>,
    // Last frame's clip place (x, y, w), for the motion.
    @location(4) previous_clip: vec3<f32>,
    // ★ The grass's green share at the season (B315; one for every other plant).
    @location(5) @interpolate(flat) green: f32,
    // ★ A rock's tint (B328): its kind's law colour over its mesh's own mean (one for every plant).
    @location(6) @interpolate(flat) tint: vec3<f32>,
}

// `v` turned by the unit quaternion `q`.
fn turned(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// ★ THE SWAY (T3, B304; the laws' sources in `try_trees::sway_of`): the first mode's shape `(z/H)^1.5` (the cantilever's, within
// 0.03), its mean lean under the crown's drag with the crown's streamlining (`(U/U₀)^V`, V −0.72, Mayhead 1973, from U₀ 4 m/s),
// and Davenport's response to the canopy's gusts — a slow lean following the eddies (their frequency `U_c/Λx`, ~0.15 Hz at
// 6 m/s, Raupach et al. 1996) and the mode's ring at its own frequency, each of RMS `(2 + V)·I_u` of the mean (`√R` ≈ 1.1 on
// the ring at the trees' damping ~0.06); the branches tuned near the stem's own frequency (Spatz et al. 2007's "multiple
// resonance", a Douglas fir), their motion `∝ U^(11/6)` (Tadrist et al. 2018) — ONE RULE FOR EVERY TREE, not the packs' own
// weights (each pack writes its own convention): a branch bends as a cantilever from the stem, `(3ξ² − ξ³)/2` with ξ its point's
// distance from the stem's axis over the crown's radius, ONE PHASE A BRANCH from its place on the stem (its azimuth and height,
// smooth across the crown: no card tears, neighbours move nearly together). THE FOLIAGE CARDS MOVE WITH THEIR BRANCH — a card is
// a twig's cluster, so a single leaf's 6–8 Hz flutter (Tadrist) drawn on it shook the whole card (the owner, B304: "leaves are
// too fast and bad"); a leaf's own flutter waits for foliage with a pivot per leaf.
const STREAM_V: f32 = -0.72;
const STREAM_U0: f32 = 4.0;
const GUST_HZ_AT_6: f32 = 0.15;
const RING_ROOT_R: f32 = 1.1;
const BRANCH_RATIO: f32 = 1.3;
const BRANCH_M_AT_6: f32 = 0.06;
const TAU: f32 = 6.2831853;

// ★ THE HONAMI (G2; the laws in `try_grass`: alfalfa's f₀ 1.05 Hz, Py et al. 2006; the pattern carried at 1.4 U_h, Dupont et al.
// 2010): the gusts over a grass canopy are ONE FIELD carried downwind — a 3D value noise in the body's axes (no chart, no tile's
// edge), read at two octave bands round the cell `λ/3.24` (`λ = c/f₀`, the noise's measured peak) — so a place sees them pass
// at the grass's own frequency, and its neighbours downwind a moment later. The lattice's value (in [−1, 1]) by a hash of the
// cell modulo the period 2¹⁶ (the CPU's place taken modulo the same), salted by the band.
fn gust_hash(c: vec3<i32>, salt: u32) -> f32 {
    var v = (bitcast<vec3<u32>>(c) & vec3<u32>(0xFFFFu)) * 1664525u + vec3<u32>(1013904223u) + vec3<u32>(salt * 2654435761u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return f32(v.x >> 8u) * (2.0 / 16777215.0) - 1.0;
}

// The value noise at `q` (cells) and its gradient (per cell): quintic interpolation, the gradient exact.
fn gust_noise(q: vec3<f32>, salt: u32) -> vec4<f32> {
    let fl = floor(q);
    let i = vec3<i32>(fl);
    let f = q - fl;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = gust_hash(i, salt);
    let b = gust_hash(i + vec3<i32>(1, 0, 0), salt);
    let c = gust_hash(i + vec3<i32>(0, 1, 0), salt);
    let d = gust_hash(i + vec3<i32>(1, 1, 0), salt);
    let e = gust_hash(i + vec3<i32>(0, 0, 1), salt);
    let g = gust_hash(i + vec3<i32>(1, 0, 1), salt);
    let h = gust_hash(i + vec3<i32>(0, 1, 1), salt);
    let k = gust_hash(i + vec3<i32>(1, 1, 1), salt);
    let k1 = b - a;
    let k2 = c - a;
    let k3 = e - a;
    let k4 = a - b - c + d;
    let k5 = a - c - e + h;
    let k6 = a - b - e + g;
    let k7 = -a + b + c - d + e - g - h + k;
    let value = a + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    let grad = du * vec3<f32>(
        k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
        k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
        k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y,
    );
    return vec4<f32>(value, grad);
}

// The gust field at a clump's foot (the frame's axes, from its origin), in its RMS: this frame's and last frame's (the field
// stood its drift farther upwind then: read by the gradient); nought with no field.
fn honami(foot: vec3<f32>) -> vec2<f32> {
    if placement.gust_s.y <= 0.0 {
        return vec2<f32>(0.0);
    }
    let salt = u32(placement.gust_s.x + 0.5);
    let na = gust_noise(placement.gust_a.xyz + foot * placement.gust_a.w, salt);
    let nb = gust_noise(placement.gust_b.xyz + foot * placement.gust_b.w, salt + 1u);
    let wb = placement.gust_v.w;
    let wa = 1.0 - wb;
    let norm = placement.gust_s.y / sqrt(wa * wa + wb * wb);
    let g = (wa * na.x + wb * nb.x) * norm;
    let back = wa * dot(na.yzw, placement.gust_v.xyz * placement.gust_a.w)
        + wb * dot(nb.yzw, placement.gust_v.xyz * placement.gust_b.w);
    return vec2<f32>(g, g + back * norm);
}

// The tree's displacement at time `t` of a point `rel` from its foot (the frame's axes) on a tree standing along `up` with its own
// horizontal axis `ax`, the branch's bend weight `w`; `gust` the honami's field there (`y` one where it drives the lean, the
// grass's: in place of a tree's own swell and ring).
fn sway_at(rel: vec3<f32>, up: vec3<f32>, ax: vec3<f32>, sway: vec4<f32>, w: f32, t: f32, gust: vec2<f32>) -> vec3<f32> {
    let u2 = dot(placement.wind.xyz, placement.wind.xyz);
    if u2 < 1.0e-4 || sway.z <= 0.0 {
        return vec3<f32>(0.0);
    }
    var dir = placement.wind.xyz - up * dot(placement.wind.xyz, up);
    let ld = length(dir);
    if ld < 1.0e-4 {
        return vec3<f32>(0.0);
    }
    dir = dir / ld;
    let u = sqrt(u2);
    let side = cross(up, dir);
    let gusty = (2.0 + STREAM_V) * placement.wind.w;
    let tt = t + sway.w * 97.0;
    // The mean lean under the streamlined crown's drag.
    let mean = sway.y * u2 * pow(max(u / STREAM_U0, 1.0), STREAM_V);
    // The eddies' slow swell (two incommensurate frequencies round the eddies', RMS one) and the mode's ring (RMS one).
    let fe = GUST_HZ_AT_6 * u / 6.0;
    let slow = 1.98 * (0.6 * sin(TAU * fe * tt) + 0.4 * sin(TAU * 0.37 * fe * tt + 1.3));
    let ring = 1.414 * sin(TAU * sway.x * tt);
    var swell = gusty * slow + gusty * RING_ROOT_R * ring;
    if gust.y > 0.5 {
        swell = gusty * gust.x;
    }
    let top = mean * (1.0 + swell);
    let z = clamp(dot(rel, up) / sway.z, 0.0, 1.2);
    let shape = pow(z, 1.5);
    let bend = top * shape;
    // (A cross-wind share of the ring: a tree's top traces an ellipse, not a line.)
    var d = dir * bend + side * (0.3 * mean * gusty * 1.414 * sin(TAU * sway.x * 0.93 * tt + 2.1)) * shape;
    // The stem keeps its length: the top drops by the bend's square over twice its height.
    d = d - up * (bend * bend / (2.0 * sway.z));
    // The branches (along the wind and bobbing, a quarter period apart) at one frequency a tree, each branch's phase from its
    // azimuth round the stem and its height (smooth: no step anywhere, the azimuth read by its cosine and sine).
    let hv = rel - up * dot(rel, up);
    let hl = length(hv);
    var ca = 1.0;
    var sa = 0.0;
    if hl > 1.0e-3 {
        ca = dot(hv, ax) / hl;
        sa = dot(hv, cross(up, ax)) / hl;
    }
    let phase = 2.1 * ca + 1.7 * sa + 0.9 * (ca * sa) + 0.35 * dot(rel, up);
    let branch = BRANCH_M_AT_6 * pow(u / 6.0, 1.8333) * gusty * w;
    let bp = TAU * sway.x * BRANCH_RATIO * tt + phase;
    d = d + (dir * sin(bp) + up * (0.5 * cos(bp))) * branch;
    return d;
}

// ★ THE GRASS'S BEND TURNS ITS LEAVES (G2): a blade bent along the wind by the mode's shape `top·(z/H)^1.5` leans at its slope
// `1.5·top·√(z/H)/H` there — its normal and tangent turned by it (the honami seen as the leaves' light passing, not only their
// place). The tilt as a vector along the wind (radians): a small turn about the bend's own axis.
fn grass_tilt(rel: vec3<f32>, up: vec3<f32>, sway: vec4<f32>, g: f32) -> vec3<f32> {
    let u2 = dot(placement.wind.xyz, placement.wind.xyz);
    if u2 < 1.0e-4 || sway.z <= 0.0 {
        return vec3<f32>(0.0);
    }
    let horizontal = placement.wind.xyz - up * dot(placement.wind.xyz, up);
    let ld = length(horizontal);
    if ld < 1.0e-4 {
        return vec3<f32>(0.0);
    }
    let u = sqrt(u2);
    let gusty = (2.0 + STREAM_V) * placement.wind.w;
    let top = sway.y * u2 * pow(max(u / STREAM_U0, 1.0), STREAM_V) * (1.0 + gusty * g);
    let z = clamp(dot(rel, up) / sway.z, 0.0, 1.2);
    return horizontal / ld * (1.5 * top * sqrt(z) / sway.z);
}

// A direction `n` turned by the small tilt `tilt` (along the wind) about the bend's axis: what stood along `up` leans downwind.
fn tilted(n: vec3<f32>, up: vec3<f32>, tilt: vec3<f32>) -> vec3<f32> {
    return normalize(n + tilt * dot(n, up) - up * dot(n, tilt));
}

// The sway at the two clocks `ta`, `tb` faded by the first one's weight `w` (each read only where it weighs).
fn sway_faded(
    rel: vec3<f32>,
    up: vec3<f32>,
    ax: vec3<f32>,
    sway: vec4<f32>,
    wt: f32,
    ta: f32,
    tb: f32,
    w: f32,
    gust: vec2<f32>,
) -> vec3<f32> {
    var d = vec3<f32>(0.0);
    if w > 0.0 {
        d = d + w * sway_at(rel, up, ax, sway, wt, ta, gust);
    }
    if w < 1.0 {
        d = d + (1.0 - w) * sway_at(rel, up, ax, sway, wt, tb, gust);
    }
    return d;
}

// ★ THE GRASS'S BAND (`try_grass`, the grass design §2.4 and §4; B311 "to 3 px, as the trees"): a clump `h` metres tall is
// `GRASS_PX_PER_H_OVER_D·h/d` pixels at the reference view (720 rows, 45°); it is kept with the chance `1 − smoothstep(d₀, d₁)`,
// d₁ its 12 px distance (B312: "12 px now, bake next"; amends B311's 3 px), d₀ = `GRASS_BAND_FROM`·d₁ (a NAMED INTERIM, measured under B27), by its fixed rank; its own level drawn
// on its side of its level switch (`GRASS_LEVEL_PX` pixels, a NAMED INTERIM until the pack's own switch points are read), each
// clump's switch dithered over a fifth of it. The same functions as `try_grass::grass_keep` and the ground's handover.
const GRASS_PX_PER_H_OVER_D: f32 = 869.1;
const GRASS_LAST_PX: f32 = 12.0;
const GRASS_BAND_FROM: f32 = 0.5;
const GRASS_LEVEL_PX: f32 = 12.0;
// The broad leaf's transmittance over its reflectance by band (`vd_client::substance::LEAF_TRANSMITTANCE`'s first row; a test
// holds them equal): the grass blades' light through them (B313).
const GRASS_LEAF_TRANSMITTANCE: vec3<f32> = vec3<f32>(1.10, 1.09, 0.0);
// The dry grass's colour over the green lawn's, by band (B315, `straw_fold.py`: the mean of USGS splib07a's Grass_Golden_Dry
// GDS480 and the meadow's dry grass NPV CA01-TACA-1 over Lawn_Grass GDS91, each folded as the law colours).
const GRASS_DRY_OVER_GREEN: vec3<f32> = vec3<f32>(3.8108, 1.9082, 2.4357);

// ★ THE ROCKS' BAND (`try_rocks::rock_keep`, B327; the same numbers, a test holds them equal): a clast `D` metres across is
// `ROCK_PX_PER_D_OVER_D·D/d` pixels; kept with the chance `1 − smoothstep(d₀, d₁)`, d₁ its 3 px distance (B298's objects),
// d₀ = `ROCK_BAND_FROM`·d₁ (the trees' handover share), by its fixed rank; its level by `ROCK_LEVEL_PX` (a NAMED INTERIM).
const ROCK_PX_PER_D_OVER_D: f32 = 869.1;
const ROCK_LAST_PX: f32 = 3.0;
const ROCK_BAND_FROM: f32 = 0.4;
const ROCK_LEVEL_PX: f32 = 24.0;

@if(ROCKS)
fn rock_drawn(d: f32, stretch: vec4<f32>, size: f32) -> bool {
    let level = floor(stretch.w * 0.5);
    let rank = stretch.w - 2.0 * level;
    let d1 = ROCK_PX_PER_D_OVER_D * size / ROCK_LAST_PX;
    let keep = 1.0 - smoothstep(ROCK_BAND_FROM * d1, d1, d);
    if rank >= keep {
        return false;
    }
    if level >= 2.0 {
        return true;
    }
    let switch_d = ROCK_PX_PER_D_OVER_D * size / ROCK_LEVEL_PX * (1.0 + 0.2 * (fract(stretch.y) - 0.5));
    return (level < 0.5) == (d < switch_d);
}

@if(GRASS)
fn grass_drawn(d: f32, stretch: vec4<f32>, h: f32) -> bool {
    let level = floor(stretch.w * 0.5);
    let rank = stretch.w - 2.0 * level;
    let d1 = GRASS_PX_PER_H_OVER_D * h / GRASS_LAST_PX;
    let keep = 1.0 - smoothstep(GRASS_BAND_FROM * d1, d1, d);
    if rank >= keep {
        return false;
    }
    if level >= 2.0 {
        return true;
    }
    let switch_d = GRASS_PX_PER_H_OVER_D * h / GRASS_LEVEL_PX * (1.0 + 0.2 * (fract(stretch.y) - 0.5));
    return (level < 0.5) == (d < switch_d);
}

// ★ THE GRASS'S GREEN SHARE AT THE SEASON (B315): its green seasons' bits (the instance's `stretch.y` whole part) at the place
// among the record's `n` seasons (`placement.clock_w.z`, `.w`), linear between the two seasons' centres round it; one with no
// season held.
fn grass_green_at(bits: u32, place: f32, n: f32) -> f32 {
    if n < 0.5 {
        return 1.0;
    }
    let count = u32(n + 0.5);
    let first = u32(floor(place)) % count;
    let next = (first + 1u) % count;
    let a = select(0.0, 1.0, ((bits >> first) & 1u) == 1u);
    let b = select(0.0, 1.0, ((bits >> next) & 1u) == 1u);
    return mix(a, b, fract(place));
}

@vertex
fn vertex(v: Vertex) -> Varyings {
    var out: Varyings;
    out.green = 1.0;
    out.tint = vec3<f32>(1.0);
    @if(ROCKS)
    {
        out.tint = vec3<f32>(v.sway.x, v.sway.y, v.sway.w);
        let foot = placement.origin.xyz + turned(placement.facing, v.foot_scale.xyz);
        if !rock_drawn(length(foot), v.stretch, v.sway.z) {
            out.clip = vec4<f32>(0.0);
            out.world_position = vec4<f32>(0.0);
            out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
            out.uv = vec2<f32>(0.0);
            out.world_tangent = vec4<f32>(0.0);
            out.previous_clip = vec3<f32>(0.0, 0.0, 1.0);
            return out;
        }
    }
    @if(GRASS)
    {
        let foot = placement.origin.xyz + turned(placement.facing, v.foot_scale.xyz);
        out.green = grass_green_at(u32(floor(v.stretch.y)), placement.clock_w.z, placement.clock_w.w);
        if !grass_drawn(length(foot), v.stretch, v.sway.z) {
            out.clip = vec4<f32>(0.0);
            out.world_position = vec4<f32>(0.0);
            out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
            out.uv = vec2<f32>(0.0);
            out.world_tangent = vec4<f32>(0.0);
            out.previous_clip = vec3<f32>(0.0, 0.0, 1.0);
            return out;
        }
    }
    let across = vec3<f32>(v.stretch.x, 1.0, v.stretch.x);
    let rel_rest = turned(v.turn, v.position * across * v.foot_scale.w);
    let up_tree = turned(v.turn, vec3<f32>(0.0, 1.0, 0.0));
    let ax_tree = turned(v.turn, vec3<f32>(1.0, 0.0, 0.0));
    // The branch's bend by its reach from the stem (a cantilever's shape).
    // (The grass's blades bend from their root: their weight is the mode's own, one at every height.)
    var reach = length(rel_rest - up_tree * dot(rel_rest, up_tree)) / max(v.stretch.z, 0.5);
    @if(GRASS)
    {
        reach = 0.0;
    }
    let xi = clamp(reach, 0.0, 1.0);
    let weights = 0.5 * xi * xi * (3.0 - xi);
    // ★ The honami's field at the clump's foot (G2; the trees none: their own swell).
    var gust = vec4<f32>(0.0);
    @if(GRASS)
    {
        let hn = honami(v.foot_scale.xyz);
        gust = vec4<f32>(hn.x, hn.y, 1.0, 0.0);
    }
    let local = rel_rest
        + sway_faded(
            rel_rest,
            up_tree,
            ax_tree,
            v.sway,
            weights,
            placement.clock.x,
            placement.clock.y,
            placement.clock_w.x,
            gust.xz,
        )
        + v.foot_scale.xyz;
    let world = placement.origin.xyz + turned(placement.facing, local);
    out.world_position = vec4<f32>(world, 1.0);
    out.clip = view.clip_from_world * out.world_position;
    // (A normal under a stretch: the inverse transpose, one over each axis's scale.)
    var n_frame = turned(v.turn, normalize(v.normal / across));
    var tilt = vec3<f32>(0.0);
    @if(GRASS)
    {
        tilt = grass_tilt(rel_rest, up_tree, v.sway, gust.x);
        n_frame = tilted(n_frame, up_tree, tilt);
    }
    out.world_normal = turned(placement.facing, n_frame);
    out.uv = v.uv;
    @if(TANGENTS)
    {
        var t_frame = turned(v.turn, normalize(v.tangent.xyz * across));
        @if(GRASS)
        {
            t_frame = tilted(t_frame, up_tree, tilt);
        }
        out.world_tangent = vec4<f32>(turned(placement.facing, t_frame), v.tangent.w);
    }
    @if(!TANGENTS)
    {
        out.world_tangent = vec4<f32>(0.0);
    }
    @if(MOTION)
    {
        let local_prev = rel_rest
            + sway_faded(
                rel_rest,
                up_tree,
                ax_tree,
                v.sway,
                weights,
                placement.clock.z,
                placement.clock.w,
                placement.clock_w.y,
                gust.yz,
            )
            + v.foot_scale.xyz;
        let previous = placement.prev_origin.xyz + turned(placement.prev_facing, local_prev);
        // Last frame's UNJITTERED clip place (the ground's rule, `ladder_fade_prepass.wesl`): the jitter is the
        // reconstruction's own, never motion.
        let p = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(previous, 1.0);
        out.previous_clip = vec3<f32>(p.x, p.y, p.w);
    }
    @if(!MOTION)
    {
        out.previous_clip = vec3<f32>(0.0, 0.0, 1.0);
    }
    return out;
}

// ★ THE DEPTH PASSES (the view's depth prepass, every shadow cascade): the cutout, and in the view's prepass the motion.
@if(DEPTH_PASS && MOTION)
struct DepthOut {
    @location(1) motion_vector: vec2<f32>,
}

// The motion: the engine's own rule (`bevy_pbr`'s prepass): this frame's unjittered clip place less last frame's, in the
// texture's half units with its V downward.
@if(MOTION)
fn motion_of(in: Varyings) -> vec2<f32> {
    let now = view.unjittered_clip_from_world * in.world_position;
    let previous = in.previous_clip.xy / in.previous_clip.z;
    return (now.xy / now.w - previous) * vec2<f32>(0.5, -0.5);
}

@if(DEPTH_PASS && MOTION)
@fragment
fn fragment(in: Varyings) -> DepthOut {
    @if(CUTOUT)
    if textureSampleBias(base_texture, look_sampler, in.uv, view.mip_bias).a < CUTOFF {
        discard;
    }
    var out: DepthOut;
    out.motion_vector = motion_of(in);
    return out;
}

@if(DEPTH_PASS && !MOTION)
@fragment
fn fragment(in: Varyings) {
    @if(CUTOUT)
    if textureSampleBias(base_texture, look_sampler, in.uv, view.mip_bias).a < CUTOFF {
        discard;
    }
}

// ★ THE SURFACE PASS (the engine's G-buffer): the pixel the depth pass kept, its surface words for the deferred light.
@if(GBUFFER_PASS)
struct GbufferOut {
    @if(MOTION)
    @location(1) motion_vector: vec2<f32>,
    @location(2) deferred: vec4<u32>,
    @location(3) deferred_lighting_pass_id: u32,
}

@if(GBUFFER_PASS)
@fragment
fn fragment(in: Varyings, @builtin(front_facing) front: bool) -> GbufferOut {
    let base = textureSampleBias(base_texture, look_sampler, in.uv, view.mip_bias);
    // The foliage drawn ONCE (the default, `DIRECT`): its cutout here; depth first, the depth pass did it.
    @if(DIRECT && CUTOUT)
    if base.a < CUTOFF {
        discard;
    }
    // The pack's mask map repacked as glTF's: occlusion (r), roughness (g), metallic (b); a part with none a rough
    // dielectric, unoccluded.
    var orm = vec4<f32>(1.0, 0.8, 0.0, 1.0);
    @if(ORM)
    {
        orm = textureSampleBias(orm_texture, look_sampler, in.uv, view.mip_bias);
    }
    var pbr = pbr_input_new();
    pbr.material.base_color = vec4<f32>(base.rgb * in.tint, 1.0);
    pbr.material.perceptual_roughness = orm.g;
    pbr.material.metallic = orm.b;
    pbr.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    pbr.diffuse_occlusion = vec3<f32>(orm.r);
    pbr.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;
    // A two-sided leaf's back face shows its own side: the normal turned to the eye.
    var n = normalize(in.world_normal);
    @if(DOUBLE_SIDED)
    {
        n = select(-n, n, front);
    }
    var mapped = n;
    @if(NORMAL_MAP)
    {
        let t = normalize(in.world_tangent.xyz - n * dot(n, in.world_tangent.xyz));
        let b = cross(n, t) * in.world_tangent.w;
        let tn = textureSampleBias(normal_texture, look_sampler, in.uv, view.mip_bias).xyz * 2.0 - 1.0;
        mapped = normalize(t * tn.x + b * tn.y + n * tn.z);
    }
    // ★ THE LIGHT THROUGH A BLADE (B313; the measured leaves' transmittance over their reflectance by band, B302's PROSPECT-5 at
    // ANGERS' mean, `vd_client::substance::LEAF_TRANSMITTANCE`): a blade the star lights from behind passes `T = R·τ` of its
    // light — written as the G-buffer holds one colour and one direct share (the canopy term's `as_gbuffer`): the passed light's
    // colour at the blade's own luminance and the shading normal leaned to the star by its share, so the engine's own light and
    // shadow map give it. (The sky's passed light is not drawn: registered.)
    var albedo = base.rgb * in.tint;
    // ★ THE STRAW (B315): out of its green seasons a blade's green texels (the law tool's soft weight on (G − R)/(G + R)) take
    // the measured dry grass's colour — USGS splib07a's dry grasses (Grass_Golden_Dry GDS480, the meadow's NPV CA01-TACA-1) over
    // the green lawn GDS91, folded as the law colours: the leaf's colour times that ratio by band.
    @if(GRASS)
    {
        let greenness = (base.g - base.r) / max(base.g + base.r, 1.0e-6);
        let ramp = clamp((greenness + 0.05) / 0.10, 0.0, 1.0);
        let leafy = ramp * ramp * (3.0 - 2.0 * ramp);
        albedo = mix(base.rgb, base.rgb * GRASS_DRY_OVER_GREEN, leafy * (1.0 - in.green));
    }
    @if(GRASS)
    {
        if placement.sun.w > 0.5 {
            let s = normalize(placement.sun.xyz);
            let ns = dot(mapped, s);
            if ns < 0.0 {
                let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
                let passed = albedo * GRASS_LEAF_TRANSMITTANCE * (-ns);
                let la = max(dot(albedo, luma), 1.0e-6);
                let lp = dot(passed, luma);
                if lp > 1.0e-6 {
                    let q = clamp(lp / la, 0.0, 1.0);
                    var t = mapped - s * ns;
                    if length(t) < 1.0e-4 {
                        t = n - s * dot(n, s);
                    }
                    mapped = normalize(q * s + sqrt(max(1.0 - q * q, 0.0)) * normalize(t));
                    albedo = passed * (la / lp);
                }
            }
        }
    }
    pbr.material.base_color = vec4<f32>(albedo, 1.0);
    pbr.world_normal = n;
    pbr.N = mapped;
    pbr.world_position = in.world_position;
    pbr.frag_coord = in.clip;
    pbr.V = normalize(view.world_position.xyz - in.world_position.xyz);
    var out: GbufferOut;
    out.deferred = deferred_gbuffer_from_pbr_input(pbr);
    out.deferred_lighting_pass_id = pbr.material.deferred_lighting_pass_id;
    @if(MOTION)
    {
        out.motion_vector = motion_of(in);
    }
    return out;
}
