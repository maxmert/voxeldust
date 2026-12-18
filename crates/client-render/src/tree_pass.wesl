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
@if(GBUFFER_PASS) import bevy_pbr::render::pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT, STANDARD_MATERIAL_FLAGS_RAIN_DRY_BIT};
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
// ★ THE CROWNS' OWN SHADE (B367, the owner: "Crowns' own shade"; `try_trees::own_shade_table`): the variant's star light over its
// unshadowed light — its kind's Cycles E over its picture's mean `max(n·l, 0)` — `[side · 25 + view · 5 + star]` on the crowns'
// table's zeniths (0, 30, 50, 65, 80), the star behind the eye then facing it; ones for the grass and the rocks.
@group(3) @binding(4) var<uniform> own_table: array<vec4<f32>, 16>;
// ★ Where the table holds its ramp, metres (from, to; `try_trees::OWN_SHADE_RAMP`, `own_shade_ramp`; a test): the trees' past the
// shadow maps' fine cascades, the shrubs' whole from the eye (B368), whole where `to ≤ from`.
const OWN_SHADE_RAMP: u32 = 50u;

// A zenith (degrees) on the crowns' table's grid: its lower index and the share toward the next.
fn shade_grid(deg: f32) -> vec2<f32> {
    let d = clamp(deg, 0.0, 80.0);
    if d < 30.0 {
        return vec2<f32>(0.0, d / 30.0);
    }
    if d < 50.0 {
        return vec2<f32>(1.0, (d - 30.0) / 20.0);
    }
    if d < 65.0 {
        return vec2<f32>(2.0, (d - 50.0) / 15.0);
    }
    return vec2<f32>(3.0, (d - 65.0) / 15.0);
}

fn own_word(k: u32) -> f32 {
    return own_table[k / 4u][k % 4u];
}

// One side's own shade at the view's and the star's grid places.
fn own_side(side: u32, gv: vec2<f32>, gs: vec2<f32>) -> f32 {
    let v0 = u32(gv.x);
    let v1 = min(v0 + 1u, 4u);
    let s0 = u32(gs.x);
    let s1 = min(s0 + 1u, 4u);
    let b = side * 25u;
    let lo = mix(own_word(b + v0 * 5u + s0), own_word(b + v0 * 5u + s1), gs.y);
    let hi = mix(own_word(b + v1 * 5u + s0), own_word(b + v1 * 5u + s1), gs.y);
    return mix(lo, hi, gv.y);
}

// ★ A TREE'S OWN SHADE at its foot (the world's axes, the eye at the view's place) under its own up: by the view's and the star's
// zeniths and the star's side, ramped in over its table's ramp (a tree's past the fine cascades, where the shadow maps no longer
// resolve its branches' own shade; a shrub's whole), one where no star shines over its crown.
fn own_shade(foot: vec3<f32>, up: vec3<f32>) -> f32 {
    if placement.sun.w < 0.5 {
        return 1.0;
    }
    let to_eye_v = view.world_position.xyz - foot;
    let d = length(to_eye_v);
    let from_m = own_word(OWN_SHADE_RAMP);
    let to_m = own_word(OWN_SHADE_RAMP + 1u);
    var w = 1.0;
    if to_m > from_m {
        w = smoothstep(from_m, to_m, d);
    }
    let s = normalize(placement.sun.xyz);
    let mu_s = dot(up, s);
    if w <= 0.0 || mu_s <= 0.0 {
        return 1.0;
    }
    let to_eye = to_eye_v / max(d, 1.0e-3);
    let mu_v = dot(up, to_eye);
    var w_behind = 0.5;
    let vh = to_eye - up * mu_v;
    let sh = s - up * mu_s;
    if length(vh) > 1.0e-4 && length(sh) > 1.0e-4 {
        w_behind = 0.5 * (1.0 + dot(normalize(vh), normalize(sh)));
    }
    let gv = shade_grid(degrees(acos(clamp(mu_v, 0.0, 1.0))));
    let gs = shade_grid(degrees(acos(clamp(mu_s, 0.0, 1.0))));
    let f = mix(own_side(1u, gv, gs), own_side(0u, gv, gs), w_behind);
    return mix(1.0, f, w);
}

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
    // ★ (w: the tree's crowns' own shade, B367 — the star light's share its own needles let through; one for the grass and rocks.)
    @location(6) @interpolate(flat) tint: vec4<f32>,
    // ★ THE FAR PICTURE (IMPOSTOR): the point on the quad in the mesh's own unstretched frame; the eye there (w one) or the
    // way to it (w nought: an orthographic view, a cascade); the three frames round the view (i, j each) and the first two's
    // weights; the sphere's centre (xyz) and radius (w); the tree's turn; its stretch times its scale (x), its scale (y), its
    // frames a side (z).
    @if(IMPOSTOR) @location(7) oct_local: vec3<f32>,
    @if(IMPOSTOR) @location(8) @interpolate(flat) oct_eye: vec4<f32>,
    @if(IMPOSTOR) @location(9) @interpolate(flat) oct_frames_a: vec4<f32>,
    @if(IMPOSTOR) @location(10) @interpolate(flat) oct_frames_b: vec4<f32>,
    @if(IMPOSTOR) @location(11) @interpolate(flat) oct_sphere: vec4<f32>,
    @if(IMPOSTOR) @location(12) @interpolate(flat) oct_turn: vec4<f32>,
    @if(IMPOSTOR) @location(13) @interpolate(flat) oct_size: vec4<f32>,
    @if(IMPOSTOR) @location(14) @interpolate(flat) oct_foot: vec3<f32>,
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

// ★ THE FADE IN (the rungs' blending in time, 2026-12-12; the owner: "Let's try"; `VD_OBJECT_FADE=1`, `tree_pass::TreeBatch::fade`):
// a batch's tile first drew less than the arrival ramp ago — its frame's fade, the origin's fourth word (one once settled) — so a
// pixel of it is kept only where the hash of its place in the frame (a cell of FADE_CELL_M, fixed on the plant: the pattern only
// grows) stands under the fade. One rule in every pass (the depth, the shadows, the surface), so a plant and its shadow come in
// together; the reconstruction sees a share of each plant's pixels kept that grows over half a second.
const FADE_CELL_M: f32 = 0.04;
const FADE_SALT: u32 = 7u;

fn faded_out(frame_p: vec3<f32>) -> bool {
    let fade = placement.origin.w;
    return fade < 1.0 && gust_hash(vec3<i32>(floor(frame_p / FADE_CELL_M)), FADE_SALT) * 0.5 + 0.5 >= fade;
}

// The same at a point in render space: its place in the batch's frame.
fn faded_out_at(world: vec3<f32>) -> bool {
    return faded_out(unturned(placement.facing, world - placement.origin.xyz));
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
// holds them equal): the grass blades' light through them (B313) and ★ the grey willows' leaves' (B368, `PASSES_LIGHT`).
const LEAF_TRANSMITTANCE: vec3<f32> = vec3<f32>(1.10, 1.09, 0.0);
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
// ★ The coarsest level under `ROCK_LEVEL2_PX` pixels (B396: the pack's third level, a tenth of the first's triangles, never drawn
// before — the landing's GPU cost; a NAMED INTERIM as the first switch).
const ROCK_LEVEL2_PX: f32 = 8.0;

@if(ROCKS)
fn rock_drawn(d: f32, stretch: vec4<f32>, size: f32) -> bool {
    let level = floor(stretch.w * 0.5);
    let rank = stretch.w - 2.0 * level;
    let d1 = ROCK_PX_PER_D_OVER_D * size / ROCK_LAST_PX;
    let keep = 1.0 - smoothstep(ROCK_BAND_FROM * d1, d1, d);
    if rank >= keep {
        return false;
    }
    // (The level's code: 0 near, 1 between the switches, 2 past the second, 3 a mesh of one level, 4 a second level of two.)
    if level >= 2.5 && level < 3.5 {
        return true;
    }
    let jitter = 1.0 + 0.2 * (fract(stretch.y) - 0.5);
    let s01 = ROCK_PX_PER_D_OVER_D * size / ROCK_LEVEL_PX * jitter;
    let s12 = ROCK_PX_PER_D_OVER_D * size / ROCK_LEVEL2_PX * jitter;
    if level < 0.5 {
        return d < s01;
    }
    if level < 1.5 {
        return d >= s01 && d < s12;
    }
    if level < 2.5 {
        return d >= s12;
    }
    return d >= s01;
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

// ★ THE FAR PICTURE (IMPOSTOR; `try_trees::oct_on`, 2026-12-05): a tree drawn as itself from its mesh's own bake over the upper
// hemisphere (`oct_bake.py`): FRAMES × FRAMES orthographic frames laid out hemi-octahedrally (Brucks 2018: a frame's centre uv
// in [−1, 1]² → x = (u + v)/2, y = (u − v)/2, z = 1 − |x| − |y| with z the mesh's up), each framing the tree's bounding sphere,
// its screen up the mesh's up made perpendicular to the frame's direction and its right `up × direction`. The quad faces the
// view round the sphere; the three frames round the view's direction are blended (the triangle of the grid holding it, by its
// barycentric weights); each frame's texel is found where the view's ray meets that frame's plane, then again where it meets
// the plane stood off by the texel's own depth (one step of parallax), and the surface's own depth is written.

// `v` turned by the inverse of the unit quaternion `q`.
fn unturned(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return turned(vec4<f32>(-q.xyz, q.w), v);
}

// A frame's direction (toward the eye) in the mesh's frame (y up), from its grid place `ij` among `frames` a side.
fn oct_dir(ij: vec2<f32>, frames: f32) -> vec3<f32> {
    let uv = (ij + 0.5) / frames * 2.0 - 1.0;
    let x = (uv.x + uv.y) * 0.5;
    let y = (uv.x - uv.y) * 0.5;
    let b = normalize(vec3<f32>(x, y, 1.0 - abs(x) - abs(y)));
    // (The bake's frame is z up: (x, y, z) there is (x, z, −y) here.)
    return vec3<f32>(b.x, b.z, -b.y);
}

// A frame's screen up and right (the bake's own): the mesh's up made perpendicular to the frame's direction, right `up × f`.
fn oct_basis(f: vec3<f32>) -> mat2x3<f32> {
    let up = normalize(vec3<f32>(0.0, 1.0, 0.0) - f * f.y);
    return mat2x3<f32>(cross(up, f), up);
}

// ★ A FAR TILE'S PICTURES (OCT_FAR; `try_trees::oct_far`, the same numbers — a test holds them equal): a tree is drawn where the
// near ring's band drops it (its own draw at or over the near band's keep: the near tiles draw it under, so never both and never
// neither), kept into the far band (under its keep there: the ground's term draws the rest) and over three pixels of the
// reference view.
const OCT_NEAR_FROM: f32 = 1750.0;
const OCT_NEAR_TO: f32 = 2500.0;
const OCT_FAR_FROM: f32 = 7000.0;
const OCT_FAR_TO: f32 = 8000.0;
const OCT_PX_PER_H_OVER_D: f32 = 869.1;
const OCT_LEAST_PX: f32 = 6.0;

@if(OCT_FAR)
fn oct_far_drawn(d: f32, draw: f32, h: f32) -> bool {
    let near_keep = 1.0 - smoothstep(OCT_NEAR_FROM, OCT_NEAR_TO, d);
    let far_keep = 1.0 - smoothstep(OCT_FAR_FROM, OCT_FAR_TO, d);
    return draw >= near_keep && draw < far_keep && OCT_PX_PER_H_OVER_D * h / max(d, 1.0) >= OCT_LEAST_PX;
}

// ★ THE FAR TREES ON THE GPU (OCT_GPU, `far_trees.rs`): the trees, the cull's kept list at this variant's offset, the variants.
@if(OCT_GPU) @group(1) @binding(0) var<storage, read> far_trees: array<vec4<u32>>;
@if(OCT_GPU) @group(1) @binding(1) var<storage, read> far_list: array<u32>;
@if(OCT_GPU) @group(1) @binding(2) var<storage, read> far_variants: array<vec4<f32>>;

// ★ A far tree's quad by its crown's own extent (OCT_GPU; MEASURED at the glacier: the sphere's square round a slim conifer is
// ~70 % discarded pixels): its half width and half height in its mesh's frame, the square's where nought.
var<private> oct_extent: vec2<f32> = vec2<f32>(0.0);

// The impostor's quad alone (OCT_GPU: no instance buffer; each tree read through the cull's list).
@if(OCT_GPU)
struct QuadVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
}

@if(OCT_GPU)
@vertex
fn vertex(q: QuadVertex, @builtin(instance_index) k: u32) -> Varyings {
    let g = far_list[k];
    let a = far_trees[2u * g];
    let b = far_trees[2u * g + 1u];
    let sh = unpack2x16float(b.y);
    let variant = b.z & 0xffffu;
    var v: Vertex;
    v.position = q.position;
    v.normal = q.normal;
    v.uv = q.uv;
    v.foot_scale = vec4<f32>(bitcast<f32>(a.x), bitcast<f32>(a.y), bitcast<f32>(a.z), bitcast<f32>(a.w));
    v.turn = normalize(unpack4x8snorm(b.x));
    v.stretch = vec4<f32>(sh.x, 0.0, 0.0, far_variants[3u * variant + 1u].x);
    oct_extent = far_variants[3u * variant + 2u].xy;
    v.sway = vec4<f32>((f32((b.z >> 16u) & 0xffu) + 0.5) / 64.0, 0.0, sh.y, 0.0);
    return impostor_vertex(v);
}

@if(IMPOSTOR && !OCT_GPU)
@vertex
fn vertex(v: Vertex) -> Varyings {
    return impostor_vertex(v);
}

@if(IMPOSTOR)
fn impostor_vertex(v: Vertex) -> Varyings {
    var out: Varyings;
    out.green = 1.0;
    out.tint = vec4<f32>(1.0);
    out.tint.w = own_shade(placement.origin.xyz + turned(placement.facing, v.foot_scale.xyz),
                           normalize(turned(placement.facing, turned(v.turn, vec3<f32>(0.0, 1.0, 0.0)))));
    @if(OCT_FAR && !OCT_GPU)
    {
        let foot_world = placement.origin.xyz + turned(placement.facing, v.foot_scale.xyz);
        if !oct_far_drawn(length(foot_world - view.world_position.xyz), v.sway.x, v.sway.z) {
            out.clip = vec4<f32>(0.0);
            out.world_position = vec4<f32>(0.0);
            out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
            out.uv = vec2<f32>(0.0);
            out.world_tangent = vec4<f32>(0.0);
            out.previous_clip = vec3<f32>(0.0, 0.0, 1.0);
            out.oct_local = vec3<f32>(0.0);
            out.oct_eye = vec4<f32>(0.0);
            out.oct_frames_a = vec4<f32>(0.0);
            out.oct_frames_b = vec4<f32>(0.0);
            out.oct_sphere = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            out.oct_turn = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            out.oct_size = vec4<f32>(1.0);
            out.oct_foot = vec3<f32>(0.0);
            return out;
        }
    }
    let centre = v.normal;
    let radius = length(v.position - v.normal) / max(length(v.uv), 1.0e-6);
    let frames = v.stretch.w;
    let s = v.foot_scale.w;
    let across = vec3<f32>(v.stretch.x, 1.0, v.stretch.x) * s;
    // The eye in the mesh's own unstretched frame, or the way to it for an orthographic view (a cascade: the sun's).
    let ortho = view.clip_from_view[3][3] > 0.5;
    var eye = vec4<f32>(0.0);
    var vdir: vec3<f32>;
    if ortho {
        let back = unturned(v.turn, unturned(placement.facing, view.world_from_view[2].xyz)) / across;
        vdir = normalize(back);
        eye = vec4<f32>(vdir, 0.0);
    } else {
        let e = unturned(v.turn, unturned(placement.facing, view.world_position.xyz - placement.origin.xyz)
            - v.foot_scale.xyz) / across;
        eye = vec4<f32>(e, 1.0);
        vdir = normalize(e - centre);
    }
    // The quad round the sphere, facing the view (a near eye sees the sphere a little wider than its radius).
    var reference = vec3<f32>(0.0, 1.0, 0.0);
    if abs(vdir.y) > 0.999 {
        reference = vec3<f32>(0.0, 0.0, 1.0);
    }
    let up_b = normalize(reference - vdir * dot(reference, vdir));
    let right_b = cross(up_b, vdir);
    var widen = 1.05;
    if !ortho {
        let dist = length(eye.xyz - centre);
        widen = widen * dist / sqrt(max(dist * dist - radius * radius, 0.25 * dist * dist));
    }
    // (A far tree's quad: across its crown's half width; up its half height from the side, its half width from above.)
    var half = vec2<f32>(radius);
    if oct_extent.x > 0.0 {
        half = vec2<f32>(oct_extent.x, mix(oct_extent.y, oct_extent.x, abs(vdir.y)));
    }
    let corner = centre + (right_b * v.uv.x * half.x + up_b * v.uv.y * half.y) * widen;
    let local = turned(v.turn, corner * across) + v.foot_scale.xyz;
    let world = placement.origin.xyz + turned(placement.facing, local);
    out.world_position = vec4<f32>(world, 1.0);
    out.clip = view.clip_from_world * out.world_position;
    out.world_normal = turned(placement.facing, turned(v.turn, vdir));
    out.uv = v.uv;
    out.world_tangent = vec4<f32>(0.0);
    // The three frames round the view's direction (the bake's z-up frame; under the horizon the horizon's).
    var b = vec3<f32>(vdir.x, -vdir.z, max(vdir.y, 0.0));
    b = b / max(abs(b.x) + abs(b.y) + b.z, 1.0e-6);
    let g = clamp((vec2<f32>(b.x + b.y, b.x - b.y) * 0.5 + 0.5) * frames - 0.5, vec2<f32>(0.0), vec2<f32>(frames - 1.0));
    let base = min(floor(g), vec2<f32>(frames - 2.0));
    let f = g - base;
    var second = base + vec2<f32>(1.0, 0.0);
    var w = vec3<f32>(1.0 - f.x, f.x - f.y, f.y);
    if f.y > f.x {
        second = base + vec2<f32>(0.0, 1.0);
        w = vec3<f32>(1.0 - f.y, f.y - f.x, f.x);
    }
    let third = base + vec2<f32>(1.0, 1.0);
    @if(OCT_FAR)
    {
        // (The nearest frame of the three: a far tree reads it alone.)
        var nearest = base;
        if w.y > w.x && w.y >= w.z {
            nearest = second;
        } else if w.z > w.x && w.z > w.y {
            nearest = third;
        }
        out.oct_local = corner;
        out.oct_eye = eye;
        out.oct_frames_a = vec4<f32>(nearest, nearest);
        out.oct_frames_b = vec4<f32>(nearest, 1.0, 0.0);
        out.oct_sphere = vec4<f32>(centre, radius);
        out.oct_turn = v.turn;
        out.oct_size = vec4<f32>(v.stretch.x * s, s, frames, 0.0);
        out.oct_foot = v.foot_scale.xyz;
        out.previous_clip = vec3<f32>(0.0, 0.0, 1.0);
        @if(MOTION)
        {
            let previous_far = placement.prev_origin.xyz + turned(placement.prev_facing, local);
            let p_far = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(previous_far, 1.0);
            out.previous_clip = vec3<f32>(p_far.x, p_far.y, p_far.w);
        }
        return out;
    }
    out.oct_local = corner;
    out.oct_eye = eye;
    out.oct_frames_a = vec4<f32>(base, second);
    out.oct_frames_b = vec4<f32>(third, w.x, w.y);
    out.oct_sphere = vec4<f32>(centre, radius);
    out.oct_turn = v.turn;
    out.oct_size = vec4<f32>(v.stretch.x * s, s, frames, 0.0);
    out.oct_foot = v.foot_scale.xyz;
    @if(MOTION)
    {
        let previous = placement.prev_origin.xyz + turned(placement.prev_facing, local);
        let p = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(previous, 1.0);
        out.previous_clip = vec3<f32>(p.x, p.y, p.w);
    }
    @if(!MOTION)
    {
        out.previous_clip = vec3<f32>(0.0, 0.0, 1.0);
    }
    return out;
}

// One frame's reading along the view's ray: its texel's place in the atlas (xy) after one step of parallax, and the surface's
// point in the mesh's frame where the ray meets that frame's plane stood off by the texel's depth.
@if(IMPOSTOR)
struct OctTap {
    uv: vec2<f32>,
    point: vec3<f32>,
}

@if(IMPOSTOR)
fn oct_place(o: vec3<f32>, r: vec3<f32>, f: vec3<f32>, centre: vec3<f32>, radius: f32, ij: vec2<f32>, frames: f32,
             off: f32) -> OctTap {
    let plane = centre + f * off;
    let t = dot(plane - o, f) / min(dot(r, f), -1.0e-4);
    let q = o + r * t;
    let basis = oct_basis(f);
    let d = q - centre;
    let x = clamp(dot(d, basis[0]) / radius, -0.995, 0.995);
    let y = clamp(dot(d, basis[1]) / radius, -0.995, 0.995);
    return OctTap((ij + vec2<f32>(0.5 + 0.5 * x, 0.5 - 0.5 * y)) / frames, q);
}

@if(IMPOSTOR)
struct OctSurface {
    albedo: vec3<f32>,
    cover: f32,
    normal: vec3<f32>,
    // The surface's point in the mesh's own unstretched frame (the strongest frame's).
    point: vec3<f32>,
    // ★ THE FACETS' SPREAD (2026-12-07, B365's measurement): the mean normal's length the read levels hold before it is made unit —
    // a texel's diffuse light is its facets' mean `n̄·l = |n̄| (n̂·l)` (exact where none faces away from the star), so a far
    // picture read at a coarse level (a crown's eighth a texel) is lit by its facets' share, never as one smooth face.
    spread: f32,
}

@if(IMPOSTOR)
fn oct_surface(in: Varyings) -> OctSurface {
    let centre = in.oct_sphere.xyz;
    let radius = in.oct_sphere.w;
    let frames = in.oct_size.z;
    // The view's ray through this point of the quad, in the mesh's frame (toward the tree).
    var o = in.oct_eye.xyz;
    var r = normalize(in.oct_local - o);
    if in.oct_eye.w < 0.5 {
        r = -in.oct_eye.xyz;
        o = in.oct_local - r * (4.0 * radius);
    }
    // ★ A FAR TILE'S TREE (OCT_FAR: a few pixels): the one frame nearest the view, read once where the ray meets its plane and the
    // surface stood off by that texel's depth — the three frames' blend and the parallax step buy nothing a few pixels wide.
    @if(OCT_FAR)
    {
        let ij = in.oct_frames_a.xy;
        let f = oct_dir(ij, frames);
        let tap = oct_place(o, r, f, centre, radius, ij, frames, 0.0);
        // ★ A FRAME NEVER READ UNDER EIGHT TEXELS A SIDE (B360, MEASURED at the glacier: at a frame's last levels its tree is one
        // texel as wide as its sphere, and the coverage held there made every far tree an opaque square three times its width — a
        // carpet over the slopes): the level clamped, the tree's own outline kept, its coverage under a pixel the reconstruction's
        // jitter's to average.
        let size = vec2<f32>(textureDimensions(base_texture, 0));
        let foot = max(length(dpdx(tap.uv) * size), length(dpdy(tap.uv) * size));
        let lod = clamp(log2(max(foot, 1.0e-6)) + view.mip_bias, 0.0, log2(size.x / frames) - 3.0);
        let a = textureSampleLevel(base_texture, look_sampler, tap.uv, lod);
        let n = textureSampleLevel(normal_texture, look_sampler, tap.uv, lod);
        var near_out: OctSurface;
        near_out.cover = a.a;
        near_out.albedo = a.rgb;
        let raw = n.xyz * 2.0 - 1.0;
        near_out.normal = raw / max(length(raw), 1.0e-4);
        near_out.spread = clamp(length(raw), 0.0, 1.0);
        near_out.point = tap.point + f * ((n.a * 2.0 - 1.0) * radius);
        return near_out;
    }
    var ijs = array<vec2<f32>, 3>(in.oct_frames_a.xy, in.oct_frames_a.zw, in.oct_frames_b.xy);
    let ws = vec3<f32>(in.oct_frames_b.z, in.oct_frames_b.w, 1.0 - in.oct_frames_b.z - in.oct_frames_b.w);
    var cover = 0.0;
    var albedo = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    var best = -1.0;
    var point = centre;
    for (var k = 0; k < 3; k++) {
        let ij = ijs[k];
        let f = oct_dir(ij, frames);
        let flat_tap = oct_place(o, r, f, centre, radius, ij, frames, 0.0);
        let d0 = textureSampleBias(normal_texture, look_sampler, flat_tap.uv, view.mip_bias).a;
        let tap = oct_place(o, r, f, centre, radius, ij, frames, (d0 * 2.0 - 1.0) * radius);
        let a = textureSampleBias(base_texture, look_sampler, tap.uv, view.mip_bias);
        let n = textureSampleBias(normal_texture, look_sampler, tap.uv, view.mip_bias);
        let wa = ws[k] * a.a;
        cover += wa;
        albedo += wa * a.rgb;
        normal += wa * (n.xyz * 2.0 - 1.0);
        if wa > best {
            best = wa;
            point = tap.point;
        }
    }
    var out: OctSurface;
    out.cover = cover;
    out.albedo = albedo / max(cover, 1.0e-4);
    out.normal = normal / max(length(normal), 1.0e-4);
    out.spread = clamp(length(normal) / max(cover, 1.0e-4), 0.0, 1.0);
    out.point = point;
    return out;
}

// A point of the mesh's own unstretched frame in the batch's frame.
@if(IMPOSTOR)
fn oct_in_frame(in: Varyings, p: vec3<f32>) -> vec3<f32> {
    let across = vec3<f32>(in.oct_size.x, in.oct_size.y, in.oct_size.x);
    return turned(in.oct_turn, p * across) + in.oct_foot;
}

@if(IMPOSTOR)
fn oct_depth(world: vec3<f32>) -> f32 {
    let c = view.clip_from_world * vec4<f32>(world, 1.0);
    return c.z / c.w;
}

@if(!IMPOSTOR)
@vertex
fn vertex(v: Vertex) -> Varyings {
    var out: Varyings;
    out.green = 1.0;
    out.tint = vec4<f32>(1.0);
    out.tint.w = own_shade(placement.origin.xyz + turned(placement.facing, v.foot_scale.xyz),
                           normalize(turned(placement.facing, turned(v.turn, vec3<f32>(0.0, 1.0, 0.0)))));
    @if(ROCKS)
    {
        out.tint = vec4<f32>(v.sway.x, v.sway.y, v.sway.w, 1.0);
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
    @if(IMPOSTOR) @builtin(frag_depth) depth: f32,
}

// The far picture's depth passes: its cover cut, its surface's own depth.
@if(DEPTH_PASS && !MOTION && IMPOSTOR)
struct DepthOnly {
    @builtin(frag_depth) depth: f32,
}

// The motion: the engine's own rule (`bevy_pbr`'s prepass): this frame's unjittered clip place less last frame's, in the
// texture's half units with its V downward.
@if(MOTION)
fn motion_of(in: Varyings) -> vec2<f32> {
    let now = view.unjittered_clip_from_world * in.world_position;
    let previous = in.previous_clip.xy / in.previous_clip.z;
    return (now.xy / now.w - previous) * vec2<f32>(0.5, -0.5);
}

@if(DEPTH_PASS && MOTION && IMPOSTOR)
@fragment
fn fragment(in: Varyings) -> DepthOut {
    let sfc = oct_surface(in);
    if sfc.cover < CUTOFF {
        discard;
    }
    let frame_p = oct_in_frame(in, sfc.point);
    if faded_out(frame_p) {
        discard;
    }
    let world = placement.origin.xyz + turned(placement.facing, frame_p);
    var out: DepthOut;
    out.depth = oct_depth(world);
    let previous = placement.prev_origin.xyz + turned(placement.prev_facing, frame_p);
    let p = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(previous, 1.0);
    let now = view.unjittered_clip_from_world * vec4<f32>(world, 1.0);
    out.motion_vector = (now.xy / now.w - p.xy / p.w) * vec2<f32>(0.5, -0.5);
    return out;
}

@if(DEPTH_PASS && !MOTION && IMPOSTOR)
@fragment
fn fragment(in: Varyings) -> DepthOnly {
    let sfc = oct_surface(in);
    if sfc.cover < CUTOFF {
        discard;
    }
    let frame_p = oct_in_frame(in, sfc.point);
    if faded_out(frame_p) {
        discard;
    }
    let world = placement.origin.xyz + turned(placement.facing, frame_p);
    var out: DepthOnly;
    out.depth = oct_depth(world);
    return out;
}

@if(DEPTH_PASS && MOTION && !IMPOSTOR)
@fragment
fn fragment(in: Varyings) -> DepthOut {
    @if(CUTOUT)
    if textureSampleBias(base_texture, look_sampler, in.uv, view.mip_bias).a < CUTOFF {
        discard;
    }
    if faded_out_at(in.world_position.xyz) {
        discard;
    }
    var out: DepthOut;
    out.motion_vector = motion_of(in);
    return out;
}

@if(DEPTH_PASS && !MOTION && !IMPOSTOR)
@fragment
fn fragment(in: Varyings) {
    @if(CUTOUT)
    if textureSampleBias(base_texture, look_sampler, in.uv, view.mip_bias).a < CUTOFF {
        discard;
    }
    if faded_out_at(in.world_position.xyz) {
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
    @if(IMPOSTOR) @builtin(frag_depth) depth: f32,
}

// ★ THE FAR PICTURE'S SURFACE (IMPOSTOR): the blended frames' base colour and normal (the mesh's frame turned to the view's),
// a rough dielectric, at the surface's own depth.
@if(GBUFFER_PASS && IMPOSTOR)
@fragment
fn fragment(in: Varyings) -> GbufferOut {
    let sfc = oct_surface(in);
    if sfc.cover < CUTOFF {
        discard;
    }
    let frame_p = oct_in_frame(in, sfc.point);
    if faded_out(frame_p) {
        discard;
    }
    let world = placement.origin.xyz + turned(placement.facing, frame_p);
    let across = vec3<f32>(in.oct_size.x, in.oct_size.y, in.oct_size.x);
    let n = normalize(turned(placement.facing, turned(in.oct_turn, sfc.normal / across)));
    var pbr = pbr_input_new();
    pbr.material.base_color = vec4<f32>(sfc.albedo, 1.0);
    pbr.material.perceptual_roughness = 0.8;
    pbr.material.metallic = 0.0;
    // (ruling B405) A crown's picture is its foliage: the rain's wet look leaves it as it is.
    pbr.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT | STANDARD_MATERIAL_FLAGS_RAIN_DRY_BIT;
    pbr.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;
    // (B365's bench `VD_BENCH_PICTURES_UNSHADOWED=1`: the pictures drawn without the shadow maps — the measured shade's control.)
    @if(PICTURES_UNSHADOWED)
    {
        pbr.flags = 0u;
    }
    // ★ The star's light by the facets' spread (the G-buffer's star byte, `vendor/bevy_pbr` PATCH.md; the bench's
    // `VD_BENCH_PICTURE_SPREAD=0` off).
    @if(!PICTURE_SPREAD_OFF)
    {
        pbr.directional_shadow_factor = sfc.spread;
    }
    // ★ And the crowns' own shade (B367; the bench's `VD_BENCH_OWN_SHADE=0` off).
    @if(!OWN_SHADE_OFF)
    {
        pbr.directional_shadow_factor = pbr.directional_shadow_factor * in.tint.w;
    }
    pbr.world_normal = n;
    pbr.N = n;
    pbr.world_position = vec4<f32>(world, 1.0);
    pbr.frag_coord = in.clip;
    pbr.V = normalize(view.world_position.xyz - world);
    var out: GbufferOut;
    out.deferred = deferred_gbuffer_from_pbr_input(pbr);
    out.deferred_lighting_pass_id = pbr.material.deferred_lighting_pass_id;
    out.depth = oct_depth(world);
    @if(MOTION)
    {
        let previous = placement.prev_origin.xyz + turned(placement.prev_facing, frame_p);
        let p = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(previous, 1.0);
        let now = view.unjittered_clip_from_world * vec4<f32>(world, 1.0);
        out.motion_vector = (now.xy / now.w - p.xy / p.w) * vec2<f32>(0.5, -0.5);
    }
    return out;
}

@if(GBUFFER_PASS && !IMPOSTOR)
@fragment
fn fragment(in: Varyings, @builtin(front_facing) front: bool) -> GbufferOut {
    let base = textureSampleBias(base_texture, look_sampler, in.uv, view.mip_bias);
    // The foliage drawn ONCE (the default, `DIRECT`): its cutout here; depth first, the depth pass did it.
    @if(DIRECT && CUTOUT)
    if base.a < CUTOFF {
        discard;
    }
    // ★ The fade in (`faded_out`); depth first, the depth pass did it.
    @if(DIRECT)
    if faded_out_at(in.world_position.xyz) {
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
    pbr.material.base_color = vec4<f32>(base.rgb * in.tint.rgb, 1.0);
    pbr.material.perceptual_roughness = orm.g;
    pbr.material.metallic = orm.b;
    pbr.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    // (ruling B405) The foliage's cards (leaves, needles, blades) stay as they are under the rain's wet look; bark and rock wet.
    @if(CUTOUT)
    {
        pbr.material.flags |= STANDARD_MATERIAL_FLAGS_RAIN_DRY_BIT;
    }
    pbr.diffuse_occlusion = vec3<f32>(orm.r);
    pbr.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;
    // ★ The crowns' own shade (B367; one for the grass and the rocks; the bench's `VD_BENCH_OWN_SHADE=0` off).
    @if(!OWN_SHADE_OFF)
    {
        pbr.directional_shadow_factor = in.tint.w;
    }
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
    var albedo = base.rgb * in.tint.rgb;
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
    @if(GRASS || PASSES_LIGHT)
    {
        if placement.sun.w > 0.5 {
            let s = normalize(placement.sun.xyz);
            let ns = dot(mapped, s);
            if ns < 0.0 {
                let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
                let passed = albedo * LEAF_TRANSMITTANCE * (-ns);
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
