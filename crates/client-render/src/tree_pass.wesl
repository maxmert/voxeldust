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

// The tree's displacement at time `t` of a point `rel` from its foot (the frame's axes) on a tree standing along `up` with its own
// horizontal axis `ax`, the branch's bend weight `w`.
fn sway_at(rel: vec3<f32>, up: vec3<f32>, ax: vec3<f32>, sway: vec4<f32>, w: f32, t: f32) -> vec3<f32> {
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
    let top = mean * (1.0 + gusty * slow + gusty * RING_ROOT_R * ring);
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

// The sway at the two clocks `ta`, `tb` faded by the first one's weight `w` (each read only where it weighs).
fn sway_faded(rel: vec3<f32>, up: vec3<f32>, ax: vec3<f32>, sway: vec4<f32>, wt: f32, ta: f32, tb: f32, w: f32) -> vec3<f32> {
    var d = vec3<f32>(0.0);
    if w > 0.0 {
        d = d + w * sway_at(rel, up, ax, sway, wt, ta);
    }
    if w < 1.0 {
        d = d + (1.0 - w) * sway_at(rel, up, ax, sway, wt, tb);
    }
    return d;
}

@vertex
fn vertex(v: Vertex) -> Varyings {
    var out: Varyings;
    let across = vec3<f32>(v.stretch.x, 1.0, v.stretch.x);
    let rel_rest = turned(v.turn, v.position * across * v.foot_scale.w);
    let up_tree = turned(v.turn, vec3<f32>(0.0, 1.0, 0.0));
    let ax_tree = turned(v.turn, vec3<f32>(1.0, 0.0, 0.0));
    // The branch's bend by its reach from the stem (a cantilever's shape).
    let reach = length(rel_rest - up_tree * dot(rel_rest, up_tree)) / max(v.stretch.z, 0.5);
    let xi = clamp(reach, 0.0, 1.0);
    let weights = 0.5 * xi * xi * (3.0 - xi);
    let local = rel_rest
        + sway_faded(rel_rest, up_tree, ax_tree, v.sway, weights, placement.clock.x, placement.clock.y, placement.clock_w.x)
        + v.foot_scale.xyz;
    let world = placement.origin.xyz + turned(placement.facing, local);
    out.world_position = vec4<f32>(world, 1.0);
    out.clip = view.clip_from_world * out.world_position;
    // (A normal under a stretch: the inverse transpose, one over each axis's scale.)
    out.world_normal = turned(placement.facing, turned(v.turn, normalize(v.normal / across)));
    out.uv = v.uv;
    @if(TANGENTS)
    {
        out.world_tangent = vec4<f32>(turned(placement.facing, turned(v.turn, normalize(v.tangent.xyz * across))), v.tangent.w);
    }
    @if(!TANGENTS)
    {
        out.world_tangent = vec4<f32>(0.0);
    }
    @if(MOTION)
    {
        let local_prev = rel_rest
            + sway_faded(rel_rest, up_tree, ax_tree, v.sway, weights, placement.clock.z, placement.clock.w, placement.clock_w.y)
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
    pbr.material.base_color = vec4<f32>(base.rgb, 1.0);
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
