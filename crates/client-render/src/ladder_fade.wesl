// THE CROSSFADE (the voxel foundation, slice 8 step 3; ruling V14 D8-2, §5) — the ground's own lit
// material, extended with the GEOMORPH that carries a rung onto the next coarser one across a band
// of distance, THE SINK that drops it under the next finer one, and THE FAR EDGE where it ends.
//
// Every vertex of a chunk at rung L carries ONE METRE (`morph_m`, step 5): how far along its own
// radial it stands from the rung L + 1 surface (computed by the client library from the same
// recipe when the chunk is built); the radial is the vertex's own unit direction from the body's
// centre (since ruling B89 its place less the centre the band table carries), and the target is the vertex plus the radial times the metre. Across the
// band `(out_lo, out_hi)` around the rung's switch distance, the vertex slides from its own
// position to that target, on its own distance from the eye: whole at `out_lo`, on the coarser
// surface at `out_hi`. At `out_hi` the two surfaces coincide, so the finer ends there (the
// fragment stage discards it at and past `out_hi`) without a pop, and the coarser, present
// everywhere, carries on.
//
// THE SINK. Nearer than its own fade-in edge `in_hi` — which is the finer rung's `out_hi`, the same
// line — the chunk drops along each vertex's radial by the rung's sink (`fade.sink.x`: the
// recipe's bound on the gap between the two fields plus a cell of each rung for the extractor's
// placement), from nothing at `in_hi` to the whole drop at `in_lo`. Under that drop the coarser mesh is certainly below the
// finer one, so it never shows through where the finer is whole, and where the finer is still
// building the sunk coarser shows instead of a hole (coarse before fine, SL8). Nothing is ever
// discarded on the near side: MEASURED before the sink, a partition by distance between two
// different meshes left one pixel of nothing on the line, where a grazing ray read the finer just
// past it and the coarser just before it; and before that, a coarse column drawn whole showed
// through the finer rung's territory wherever its surface stood over the finer (the dropped
// octaves cut both ways) — a tenth of the hill's pixels outside the bands on the wrong rung.
//
// Why a morph and not a dither. A dither gives every pixel to one of two rungs; MEASURED on the
// first crossfade flights, two surfaces that stand apart along a pixel's ray cannot share a
// weight (116 holes, all in bands), a weight read on the pixel's ray against a reference sphere
// is no distance where ground has relief (895 holes on the horizon rows), and with the coarser
// rung whole beneath a dithering finer one, a finer hill seen over a near crest dithers out onto
// a coarser surface that stands below the sightline (47 holes at 13–15 km). The morph makes the
// two surfaces the same before the switch; a dither between them then has nothing to hide.
//
// The bands are the Tier-A `vd_client::ladder_view::band_table`, one row per rung of the realm's
// ONE table buffer, rewritten every frame (slice R1a); the hysteresis pair that sizes them lives
// there too. The probe's own material carries the same
// morph, sink and far edge (`probe.wesl`), so what the probe reads is what the picture shows, and
// the shadow pass the same morph and sink (`ladder_fade_prepass.wesl`), so the shadows fall from
// the surface the picture shows. Every distance is read from the render frame's ORIGIN, where the
// eye stands (the floating origin: every chunk is placed against the eye) — the shadow pass's view
// is the light's, so a distance read from the view would morph the shadow caster elsewhere.

import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::position_world_to_clip;
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_types::STANDARD_MATERIAL_FLAGS_GROUND_SNOW_BIT;

// ★ THE ONE GEOMETRY PASS (the temporal path's T3, route G2; `crate::measure::RenderMeasure::deferred`): the engine runs
// this shader's stages in its DEFERRED PREPASS too (the material's deferred stages), where the vertex stage also places
// the vertex in last frame for the motion and the fragment stage writes the surface words the light pass lights,
// instead of the light. The vertex rule and the surface words are this file's, so the two paths draw one ground.
@if(PREPASS_PIPELINE) import bevy_pbr::prepass::io::{VertexOutput, FragmentOutput};
@if(PREPASS_PIPELINE) import bevy_pbr::prepass::bindings as prepass_bindings;
@if(PREPASS_PIPELINE) import bevy_pbr::deferred::functions::deferred_gbuffer_from_pbr_input;
@if(!PREPASS_PIPELINE) import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
@if(!PREPASS_PIPELINE) import bevy_pbr::render::pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing};
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::render::mesh_view_bindings as debug_views;
// ★ THE SURFACE FROM BELOW (ruling B331's V3c): the view's lights, air, and environment map, read by the water's own fragment.
@if(!PREPASS_PIPELINE && WATER_SURFACE) import bevy_pbr::render::mesh_view_bindings as under_views;
@if(!PREPASS_PIPELINE && WATER_SURFACE && ATMOSPHERE) import bevy_pbr::atmosphere::bruneton_functions as under_bruneton;
@if(!PREPASS_PIPELINE && WATER_SURFACE) import bevy_render::maths::quat_rotate;
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::atmosphere::functions::{calculate_visible_sun_ratio, clamp_to_surface, below_transmittance};
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::atmosphere::cloud_shadow::cloud_shadow_optical_depth;
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::atmosphere::bruneton_functions::transmittance_lut_r_mu_to_uv;
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::render::shadows::fetch_directional_shadow;

// ★ THE FAR EDGE BY THE CLIP DISTANCE (the surface design §6.3 item 12): a rung ends where it has become the coarser one —
// cut by the vertex stage's clip distance, so the fragment stage holds no discard and the GPU's hidden-surface removal
// shades each pixel's front ground once (MEASURED 2026-11-03, the textured ground at 600 m: +9.4 ms with the discard,
// +4.4 ms without). WebGPU's `clip_distances` (wgpu's `CLIP_DISTANCES`, on Metal `[[clip_distance]]`).
enable clip_distances;

struct LadderFade {
    // The rung's sink in metres (x), step 5; (z) this material's row of the band table.
    sink: vec4<f32>,
    // The rung's cell in metres (x): a splat's width (D8-8's measurement); (y) a caster's sink; (z) one where the grass's
    // clumps are drawn and the ground folds them (`try_grass`, the grass design §2.4).
    splat: vec4<f32>,
    // ★ The ground materials' words (`ground_materials`): (x) the cost bench's reads a pixel, (y) their weight (nought).
    surface: vec4<f32>,
    // ★ The layers (`detail::DetailAtlas::layer_words`): the layers held, the paint's rock, soil and snow layers (−1 none).
    layers: vec4<f32>,
    // ★ Each material's layer by its kind (`vd_client::ground_lattice::kind_layers`): kind `k` at `kinds[k / 4][k % 4]`, −1
    // none (it draws at its law colour).
    kinds: array<vec4<f32>, MATERIAL_KIND_VEC4S>,
    // ★ Each material's second-scale layer (`vd_client::ground_lattice::macro_layers`, the kinds' order, −1 none).
    macros: array<vec4<f32>, MATERIAL_KIND_VEC4S>,
    // ★ The realm's air for the haze's cut (`vd_client::sky::haze_words`; nought: no air).
    air: array<vec4<f32>, HAZE_VEC4S>,
    // ★ Each material's second scan (`vd_client::ground_lattice::variant_layers`, the kinds' order, −1 none; ruling B217).
    variants: array<vec4<f32>, MATERIAL_KIND_VEC4S>,
    // ★ The crowns' table (T2c, `try_trees::crown_words`; the far forest's canopy term). Last: the prepass reads a prefix.
    crowns: array<vec4<f32>, CROWN_VEC4S>,
    // ★ The grass term's table (B312, `try_grass::grass_words`; the clumps' sward baked by view and sun).
    grass: array<vec4<f32>, GRASS_VEC4S>,
}

// The crowns' table's `vec4`s (`try_trees::CROWN_VEC4S`) and its kinds (`try_trees::CROWN_KINDS`' count).
const CROWN_VEC4S: u32 = 141u;
const CROWN_KINDS: u32 = 7u;
// The grass term's table's `vec4`s (`try_grass::GRASS_VEC4S`).
const GRASS_VEC4S: u32 = 142u;

// The air's words (`vd_client::sky::HAZE_VEC4S`) and the steps the haze is integrated in (`vd_client::sky::HAZE_STEPS`).
const HAZE_VEC4S: u32 = 7u;
const HAZE_STEPS: u32 = 6u;
// A layer's contrast curves in the lattice's header (`detail::CURVE_VEC4S`).
const CURVE_VEC4S: u32 = 7u;
// A layer's relief words after every layer's curves (`detail::RELIEF_VEC4S`).
const RELIEF_VEC4S: u32 = 8u;
// A layer's heights' distribution after every layer's relief (`detail::CDF_VEC4S`; ruling B217): 65 shares a mip, 13 mips.
const CDF_VEC4S: u32 = 212u;
const CDF_POINTS: u32 = 65u;
// One display level of light from a normal's spread (`vd_client::ground_lattice::SLOPE_ONE_LEVEL`).
const SLOPE_ONE_LEVEL: f32 = 0.008921104;

// The `vec4`s of the kinds' layers (`detail::KIND_VEC4S`: seventeen materials, seven life forms' plants, the eleven kinds the
// wet ground, the shores, the forest floor and the sea floor add, and the snow's four patchy stages, four a `vec4`).
const MATERIAL_KIND_VEC4S: u32 = 10u;

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> fade: LadderFade;

// ★ THE GROUND MATERIALS (the surface design §6; `ground_materials`): the import tool's arrays, one layer a material.
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var ground_colour: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var ground_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var ground_normal: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var ground_surface: texture_2d_array<f32>;

// ★ THE COST BENCH (M1's first item, the surface design §6.3 item 14): `n` reads of the arrays at a material's period
// (2.7 m, the rock face's), alternating between the two planes the ground faces most (the biplanar projection's two),
// with the pixel's own derivatives under the reconstruction's mip bias at the window's 0.67 (log₂ 0.67 − 1 ≈ −1.6, §6.3
// item 13), each at its own offset and spread over the three arrays and their layers as the textured pass's taps will be;
// their sum, which the caller weighs by a uniform held at nought.
const BENCH_PERIOD_M: f32 = 2.7;
const BENCH_BIAS: f32 = -1.6;

// A point's two coordinates on the plane across the axis `a` (0 x, 1 y, 2 z): `vd_client::ground_lattice::PLANE_AXES`.
fn bench_plane(p: vec3<f32>, a: u32) -> vec2<f32> {
    return select(select(p.xy, p.xz, a == 1u), p.yz, a == 0u);
}

// ★ THE GROUND'S LATTICE (`detail::DetailAtlas::lattice_buffer`): a header of one vec4 a layer — its colour's linear mean
// (three floats' bits) and its period in metres — then each detail slot's block, three planes a layer, each
// `(base.x, base.y, frac.x bits, frac.y bits)` (`vd_client::ground_lattice::PlaneSplit::words`).
@group(constants::MATERIAL_BIND_GROUP) @binding(109) var<storage, read> ground_lattice: array<vec4<u32>>;

// ★ THE TEXTURED GROUND (the surface design §6.3 items 1, 2, 7, 8, 13; ruling B178 Q13 chart-free). Mikkelsen's
// practical hex-tiling (JCGT 2022, MIT): the triangle grid at his scale 2√3 in texture units, its three barycentric
// weights sharpened by his exponent and weighted by position only (item 7), each tap rotated and shifted by its hex's
// GLOBAL id — the piece's integer base (`vd_client::ground_lattice::split`) plus the small relative id — hashed by an
// integer PCG2D (Jarzynski & Olano 2020), never a sine; Quilez's biplanar choice of the two body planes the ground faces
// most; the taps and the planes blended so the variance is kept, `μ + Σ w (c − μ) / √Σ w²`, the mean exact (item 2);
// the normals composed as surface gradients (Mikkelsen 2020; item 8); every read takes the pixel's own derivatives
// under the view's mip bias (item 13).
const HEX_SCALE: f32 = 3.4641016;
const HEX_SHARPNESS: f32 = 7.0;
// A tap or a plane under this share of its blend is not read (its weight goes to the others).
const TAP_FLOOR: f32 = 0.01;
// The band where the projection's plane switches: the ground's up within this of two axes alike (~3°, a few hundred km on a
// planet), the two planes blended.
const PLANE_BAND: f32 = 0.05;
// The arrays' finest level's texels a side (4K); past its last mip a layer reads as its mean, so its reads stop.
const GROUND_TEXELS: f32 = 4096.0;
const GROUND_LAST_MIP: f32 = 12.0;
// The share under which a kind is not textured (one 8-bit level).
const SHARE_FLOOR: f32 = 0.0039;

// The integer hash PCG2D (Jarzynski & Olano 2020, "Hash Functions for GPU Rendering").
fn pcg2d(seed: vec2<u32>) -> vec2<u32> {
    var v = seed * 1664525u + vec2<u32>(1013904223u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    return v;
}

// One layer's reading on one plane or on both: the deviation from its mean blended with the variance kept (its weight
// sum's root already divided out), the slope in the body frame, the roughness and the occlusion.
struct LayerRead {
    deviation: vec3<f32>,
    slope: vec3<f32>,
    rough: f32,
    occlusion: f32,
    // ★ THE HEIGHT'S QUANTILE (ruling B217): the read height through the layer's distribution at its mip — uniform over the
    // layer — and how near the layer reads (nought past its last shown mip, where the quantile is a half).
    quantile: f32,
    near: f32,
}

// A vector's component by a run-time index, by selects (an index at run time keeps a value in memory on a tile-based GPU).
fn pick3(v: vec3<f32>, i: u32) -> f32 {
    return select(select(v.z, v.y, i == 1u), v.x, i == 0u);
}

// ★ THE GROUND'S OWN SCALE (the textured ground's projection): the hex lattice lies on a body plane (global, seamless), but
// the texture is read on the ground's own tangent plane. Two points of the ground whose offset on the plane across `a` is
// `(du, dv)` stand `−(r_u du + r_v dv) / r_a` apart along `a` (`r` the ground's own normal — a hillside's on a hillside,
// never the radial, which would stretch a slope by the angle between them), and their true offset's two words on the
// tangent axes `t` (the plane's first axis laid on the ground) and `b = r × t` are what the texture reads — so the grain
// keeps its size and shape wherever the ground leans on the plane (on the plane alone it stretches by `1 / r_a`, up to
// √3 near a cube corner). `m` maps a plane offset to the tangent one; `t` and `b` are in the body's order.
struct TangentMap {
    m: mat2x2<f32>,
    t: vec3<f32>,
    b: vec3<f32>,
}

// A body vector in the plane across `a`'s own order (its two axes, then `a`; `vd_client::ground_lattice::PLANE_AXES`).
fn to_plane(p: vec3<f32>, a: u32) -> vec3<f32> {
    return select(select(p, vec3<f32>(p.x, p.z, p.y), a == 1u), vec3<f32>(p.y, p.z, p.x), a == 0u);
}

// The plane's order back to the body's.
fn from_plane(p: vec3<f32>, a: u32) -> vec3<f32> {
    return select(select(p, vec3<f32>(p.x, p.z, p.y), a == 1u), vec3<f32>(p.z, p.x, p.y), a == 0u);
}

fn tangent_map(r: vec3<f32>, a: u32) -> TangentMap {
    let rp = to_plane(r, a);
    let ou = vec3<f32>(1.0, 0.0, -rp.x / rp.z);
    let ov = vec3<f32>(0.0, 1.0, -rp.y / rp.z);
    let t = normalize(vec3<f32>(1.0, 0.0, 0.0) - rp * rp.x);
    let b = cross(rp, t);
    return TangentMap(mat2x2<f32>(vec2<f32>(dot(ou, t), dot(ou, b)), vec2<f32>(dot(ov, t), dot(ov, b))),
                      from_plane(t, a), from_plane(b, a));
}

// One hex tap: the reading at the hex `id` (relative to the piece's base) of the skewed place `s`, turned and shifted by
// the hash of its GLOBAL id; the colour's deviation from the mean, the slope in the body's frame, the roughness and
// occlusion.
struct TapRead {
    deviation: vec3<f32>,
    slope: vec3<f32>,
    rough: f32,
    occlusion: f32,
    height: f32,
}

fn hex_tap(layer: u32, plane: u32, base: vec2<i32>, s: vec2<f32>, id: vec2<f32>, mean: vec3<f32>, dx: vec2<f32>,
           dy: vec2<f32>, last: vec2<f32>, lit: f32, tm: TangentMap) -> TapRead {
    let h = pcg2d(bitcast<vec2<u32>>(base + vec2<i32>(id)) ^ vec2<u32>(layer * 0x9e3779b9u, plane * 0x85ebca6bu));
    let shift = vec2<f32>(h >> vec2<u32>(8u)) / 16777216.0;
    let angle = f32(h.x & 0xffffu) * (6.2831853 / 65536.0);
    let c = cos(angle);
    let r = sin(angle);
    let turn = mat2x2<f32>(c, r, -r, c);
    // The pixel from its hex's centre: the skewed offset back to the plane, laid on the ground (`tm`), turned.
    let d = s - id;
    let uv = turn * (tm.m * (vec2<f32>(d.x + 0.5 * d.y, 0.8660254 * d.y) / HEX_SCALE)) + shift;
    let gx = turn * (tm.m * dx);
    let gy = turn * (tm.m * dy);
    let colour = textureSampleGrad(ground_colour, ground_sampler, uv, i32(layer), gx, gy);
    // The normals and the surface words while the light can show them (`lit`, the layer's normals' last mip less the
    // pixel's); past it a flat normal and the last mip's roughness and occlusion. The bench's switch 1: the colour alone.
    var n = vec2<f32>(0.0);
    var words = last;
    if lit > 0.0 && (u32(fade.surface.z) & 1u) == 0u {
        n = lit * (textureSampleGrad(ground_normal, ground_sampler, uv, i32(layer), gx, gy).xy * 2.0 - 1.0);
        words = mix(last, textureSampleGrad(ground_surface, ground_sampler, uv, i32(layer), gx, gy).xy, lit);
    }
    // The OpenGL map's y points up the image, against the texture's v: the height's slope on (u, v), turned back onto the
    // ground's tangent axes.
    let nz = sqrt(max(1.0 - dot(n, n), 1.0e-4));
    let slope = transpose(turn) * (vec2<f32>(-n.x, n.y) / nz);
    return TapRead(colour.rgb - mean, slope.x * tm.t + slope.y * tm.b, words.x, words.y, colour.a);
}

// ★ ONE LAYER ON ONE BODY PLANE: the three hex taps. `at`, `dx`, `dy` are the pixel's place from its piece's origin and
// its derivatives on the plane, metres; `last` the layer's last mip's roughness and occlusion. Every index is a constant.
fn hex_plane(layer: u32, slot: u32, plane: u32, mean: vec3<f32>, period: f32, at: vec2<f32>, dx: vec2<f32>,
             dy: vec2<f32>, last: vec2<f32>, lit: f32, tm: TangentMap) -> LayerRead {
    let layers = u32(fade.layers.x);
    let words = ground_lattice[lattice_block(slot, layer, plane)];
    let base = bitcast<vec2<i32>>(words.xy);
    let st = at / period * HEX_SCALE;
    let s = bitcast<vec2<f32>>(words.zw) + vec2<f32>(st.x - st.y * 0.57735027, st.y * 1.15470054);
    let cell = floor(s);
    let f = s - cell;
    let z = 1.0 - f.x - f.y;
    let up = select(0.0, 1.0, z < 0.0);
    let flip = 2.0 * up - 1.0;
    var w = pow(vec3<f32>(-z * flip, up - f.y * flip, up - f.x * flip), vec3<f32>(HEX_SHARPNESS));
    w = w / dot(w, vec3<f32>(1.0));
    w = select(w, vec3<f32>(0.0), w < vec3<f32>(TAP_FLOOR));
    // The bench's switch 4: the heaviest tap alone.
    if (u32(fade.surface.z) & 4u) != 0u {
        let top = max(w.x, max(w.y, w.z));
        w = select(vec3<f32>(0.0), vec3<f32>(1.0), w >= vec3<f32>(top));
    }
    w = w / dot(w, vec3<f32>(1.0));
    let bias = exp2(view.mip_bias) / period;
    let gx = dx * bias;
    let gy = dy * bias;
    var deviation = vec3<f32>(0.0);
    var slope = vec3<f32>(0.0);
    var rough = 0.0;
    var occlusion = 0.0;
    var height = 0.0;
    if w.x > 0.0 {
        let t = hex_tap(layer, plane, base, s, cell + vec2<f32>(up, up), mean, gx, gy, last, lit, tm);
        deviation += w.x * t.deviation;
        slope += w.x * t.slope;
        rough += w.x * t.rough;
        occlusion += w.x * t.occlusion;
        height += w.x * t.height;
    }
    if w.y > 0.0 {
        let t = hex_tap(layer, plane, base, s, cell + vec2<f32>(up, 1.0 - up), mean, gx, gy, last, lit, tm);
        deviation += w.y * t.deviation;
        slope += w.y * t.slope;
        rough += w.y * t.rough;
        occlusion += w.y * t.occlusion;
        height += w.y * t.height;
    }
    if w.z > 0.0 {
        let t = hex_tap(layer, plane, base, s, cell + vec2<f32>(1.0 - up, up), mean, gx, gy, last, lit, tm);
        deviation += w.z * t.deviation;
        slope += w.z * t.slope;
        rough += w.z * t.rough;
        occlusion += w.z * t.occlusion;
        height += w.z * t.height;
    }
    // The height rides in the quantile's slot here; `ground_layer` maps it through the layer's distribution. ★ ITS SPREAD
    // KEPT (ruling B253), as the colour's: the taps' weighted mean about the layer's mean height, over `√Σw²` — a plain
    // mean narrowed the heights at every hex border, so a share's picks leaned to the hex centres and the patches stood
    // on the hex lattice.
    return LayerRead(deviation / sqrt(dot(w, w)), slope, rough, occlusion, kept_spread(layer, height, w), 1.0);
}

// ★ A LAYER'S MEAN HEIGHT (its relief words' second; B180): the even mid-height for a layer the import stated no relief
// for, whose distribution is the straight line.
fn layer_height_mean(layer: u32) -> f32 {
    return select(0.5, relief_word(layer, 1u), relief_word(layer, 0u) > 0.0);
}

// ★ THE HEIGHTS' SPREAD KEPT THROUGH A MIX (ruling B253; Heitz & Neyret 2018's variance-preserving blend, as the colour's):
// the weighted mean `h` of independent reads, with weights `w` summing to one, moved back to a single read's spread about the
// layer's mean — `μ + (h − μ)/√Σw²`. One read alone is itself.
fn kept_spread(layer: u32, h: f32, w: vec3<f32>) -> f32 {
    let mu = layer_height_mean(layer);
    return mu + (h - mu) / sqrt(dot(w, w));
}

// ★ A LAYER'S HEIGHTS' DISTRIBUTION AT ONE MIP (ruling B217; `detail::CDF_VEC4S`): the share of its texels at or under `h`,
// linear between the even heights the import stated it at.
fn cdf_at(base: u32, mip: u32, h: f32) -> f32 {
    let x = clamp(h, 0.0, 1.0) * f32(CDF_POINTS - 1u);
    let k = min(u32(floor(x)), CDF_POINTS - 2u);
    let i = mip * CDF_POINTS + k;
    return mix(curve_word(base, i), curve_word(base, i + 1u), x - f32(k));
}

// ★ THE HEIGHT'S QUANTILE (ruling B217): a layer's height `h` read at the fractional mip `lod` through that mip's
// distribution (linear between the two mips around it) — uniform over the layer at every mip, so a class shown where its
// quantile passes `1 − share` covers exactly its share.
fn height_quantile(layer: u32, lod: f32, h: f32) -> f32 {
    let base = (2u + CURVE_VEC4S + RELIEF_VEC4S) * u32(fade.layers.x) + layer * CDF_VEC4S;
    let m = clamp(lod, 0.0, 12.0);
    let i0 = u32(floor(m));
    let i1 = min(i0 + 1u, 12u);
    return mix(cdf_at(base, i0, h), cdf_at(base, i1, h), m - floor(m));
}

// The mip a layer's reads take at a pixel (its footprint in the finest level's texels, under the view's bias).
fn ground_lod(period: f32, dp: vec3<f32>, dq: vec3<f32>) -> f32 {
    let foot = max(length(dp), length(dq)) / period * exp2(view.mip_bias) * GROUND_TEXELS;
    return log2(max(foot, 1.0e-6));
}

// ★ THE MIPS A LAYER SHOWS (`vd_client::ground_lattice::last_visible_mip`, the header's second vec4): its colour while the
// colour's contrast is a display level or more, its normals while they can move a white surface's light by a level.
fn ground_shown(layer: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(ground_lattice[u32(fade.layers.x) + layer].xy);
}

// How near a layer reads at a pixel: one while its colour shows, nought past its last shown mip.
fn ground_near(layer: u32, dp: vec3<f32>, dq: vec3<f32>) -> f32 {
    return clamp(ground_shown(layer).x - ground_lod(bitcast<f32>(ground_lattice[layer].w), dp, dq), 0.0, 1.0);
}

// ★ THE HAZE (the eye's rule with the air, ruling B182): the luminance transmittance from the eye (the render frame's
// origin) to `point` through the realm's air around `centre` — the sky's own terms and falloffs, every term at its floor
// value under the floor (B26), integrated in `HAZE_STEPS` midpoint steps over the part of the view inside the shell (an
// eye in space enters it at the top); the twin is `vd_client::sky::haze_transmittance`, held within 0.02 of a fine
// integration by its test. The geometry in units of the shell's radius, so the ray's test against it is exact in f32.
fn haze_density(term: u32, r: f32) -> f32 {
    let bottom = fade.air[0].x;
    let top = fade.air[0].y;
    if r > top {
        return 0.0;
    }
    let h = max(r - bottom, 0.0);
    let w = fade.air[1u + 2u * term];
    let f = fade.air[2u + 2u * term];
    if w.w < 0.5 {
        return exp(-h / max(f.x, 1.0));
    }
    let p = 1.0 - h / (top - bottom);
    return max(1.0 - abs(p - f.x) / (0.5 * f.y), 0.0);
}

fn haze_transmittance(point: vec3<f32>, centre: vec3<f32>) -> f32 {
    let top = fade.air[0].y;
    if top <= 0.0 {
        return 1.0;
    }
    var enter = 0.0;
    if length(centre) > top {
        let c = centre / top;
        let q = point / top;
        let pp = dot(q, q);
        let pc = dot(q, c);
        let disc = pc * pc - pp * (dot(c, c) - 1.0);
        if disc < 0.0 || pc <= 0.0 {
            return 1.0;
        }
        enter = clamp((pc - sqrt(disc)) / pp, 0.0, 1.0);
    }
    if enter >= 1.0 {
        return 1.0;
    }
    var tau = vec3<f32>(0.0);
    for (var i = 0u; i < HAZE_STEPS; i++) {
        let t = enter + (1.0 - enter) * (f32(i) + 0.5) / f32(HAZE_STEPS);
        let r = length(point * t - centre);
        tau += fade.air[1].xyz * haze_density(0u, r) + fade.air[3].xyz * haze_density(1u, r)
            + fade.air[5].xyz * haze_density(2u, r);
    }
    let ds = length(point) * (1.0 - enter) / f32(HAZE_STEPS);
    return dot(vec3<f32>(0.2126, 0.7152, 0.0722), exp(-tau * ds));
}

// A layer's measured contrast at the fractional mip `lod` (the import report's tables in the header, `detail.rs`'s
// curves): x its colour's display levels, y its normals' slope spread — linear between the two mips around it.
fn curve_word(base: u32, k: u32) -> f32 {
    let v = ground_lattice[base + k / 4u];
    return bitcast<f32>(v[k % 4u]);
}

// ★ A SLOT'S LATTICE WORDS for a layer and a plane (`detail::DetailAtlas::block_offset`): after the header's thirteen `vec4`s a
// layer (two of means and shown mips, the curves, the relief), three planes a layer a slot. ★ MEASURED 2026-11-04: the
// header grew (B183's curves, R2's relief) while this read stayed at two `vec4`s a layer, so every tap read other words —
// the walker's texture differed from one login to the next and seams stood at the pieces' borders.
fn lattice_block(slot: u32, layer: u32, plane: u32) -> u32 {
    let layers = u32(fade.layers.x);
    return (2u + CURVE_VEC4S + RELIEF_VEC4S + CDF_VEC4S) * layers + (slot * layers + layer) * 3u + plane;
}

// ★ A LAYER'S RELIEF WORD `k` (`detail::RELIEF_VEC4S`): 0 its metres, 1 its mean, 2 one where refused, 4 + m octave m's
// spread (normalised).
fn relief_word(layer: u32, k: u32) -> f32 {
    let layers = u32(fade.layers.x);
    return curve_word((2u + CURVE_VEC4S) * layers + layer * RELIEF_VEC4S, k);
}

fn ground_contrast(layer: u32, lod: f32) -> vec2<f32> {
    let base = 2u * u32(fade.layers.x) + layer * CURVE_VEC4S;
    let m = clamp(lod, 0.0, 12.0);
    let i0 = u32(floor(m));
    let i1 = min(i0 + 1u, 12u);
    let f = m - floor(m);
    let colour = mix(curve_word(base, i0), curve_word(base, i1), f);
    let normal = mix(curve_word(base, 13u + i0), curve_word(base, 13u + i1), f);
    return vec2<f32>(colour, normal);
}

// ★ ONE LAYER AT A PIXEL: the biplanar pair of the two body planes the normal `n` (body frame) leans on most, read while
// the layer's colour shows (`ground_shown`); past that the layer reads as its mean, its slope nought, its roughness and
// occlusion the last mip's; its normal and surface words only while its normals show.
fn ground_layer(layer: u32, slot: u32, local: vec3<f32>, dp: vec3<f32>, dq: vec3<f32>, up: vec3<f32>,
                colour_only: bool, haze: f32) -> LayerRead {
    let head = ground_lattice[layer];
    let mean = bitcast<vec3<f32>>(head.xyz);
    let period = bitcast<f32>(head.w);
    let last = textureSampleLevel(ground_surface, ground_sampler, vec2<f32>(0.5), i32(layer), GROUND_LAST_MIP).xy;
    let shown = ground_shown(layer);
    var out = LayerRead(vec3<f32>(0.0), vec3<f32>(0.0), last.x, last.y, 0.5, 0.0);
    let lod = ground_lod(period, dp, dq);
    var near = clamp(shown.x - lod, 0.0, 1.0);
    // The normals and the surface words while the light can show them; none for a colour-only read.
    var lit = select(clamp(shown.y - lod, 0.0, 1.0), 0.0, colour_only);
    // ★ THE HAZE'S CUT (B182): the air passes `haze` of the ground's light to the eye, so the layer's contrast at this mip
    // reaches the picture as that share of itself; read while it still makes a display level, fading over the last one.
    if near > 0.0 && haze < 1.0 {
        let contrast = ground_contrast(layer, lod) * haze;
        near = min(near, clamp(contrast.x - 1.0, 0.0, 1.0));
        lit = min(lit, clamp(contrast.y / SLOPE_ONE_LEVEL - 1.0, 0.0, 1.0));
    }
    if near <= 0.0 {
        return out;
    }
    // The plane the ground's up leans on most; the next one only in the band where the two swap (the projection's switch
    // blended, each read at the ground's own scale).
    let m = abs(up);
    let major = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
    let rest = select(vec2<u32>(0u, 1u), select(vec2<u32>(0u, 2u), vec2<u32>(1u, 2u), major == 0u), major != 2u);
    let second = select(rest.y, rest.x, pick3(m, rest.x) >= pick3(m, rest.y));
    let share = 0.5 * clamp(1.0 - (pick3(m, major) - pick3(m, second)) / PLANE_BAND, 0.0, 1.0);
    var w = vec2<f32>(1.0 - share, share);
    w = select(w, vec2<f32>(0.0), w < vec2<f32>(TAP_FLOOR));
    // The bench's switch 2: the major plane alone.
    if (u32(fade.surface.z) & 2u) != 0u {
        w = vec2<f32>(1.0, 0.0);
    }
    w = w / (w.x + w.y);
    var deviation = vec3<f32>(0.0);
    var slope = vec3<f32>(0.0);
    var rough = 0.0;
    var occlusion = 0.0;
    var height = 0.0;
    if w.x > 0.0 {
        let read = hex_plane(layer, slot, major, mean, period, bench_plane(local, major), bench_plane(dp, major),
                             bench_plane(dq, major), last, lit, tangent_map(up, major));
        deviation += w.x * read.deviation;
        slope += w.x * read.slope;
        rough += w.x * read.rough;
        occlusion += w.x * read.occlusion;
        height += w.x * read.quantile;
    }
    if w.y > 0.0 {
        let read = hex_plane(layer, slot, second, mean, period, bench_plane(local, second), bench_plane(dp, second),
                             bench_plane(dq, second), last, lit, tangent_map(up, second));
        deviation += w.y * read.deviation;
        slope += w.y * read.slope;
        rough += w.y * read.rough;
        occlusion += w.y * read.occlusion;
        height += w.y * read.quantile;
    }
    out.deviation = near * deviation / sqrt(dot(w, w));
    out.slope = near * slope;
    out.rough = mix(last.x, rough, near);
    out.occlusion = mix(last.y, occlusion, near);
    // (The two planes' heights mixed with their spread kept, as the taps', ruling B253.)
    out.quantile = height_quantile(layer, lod, kept_spread(layer, height, vec3<f32>(w, 0.0)));
    out.near = near;
    return out;
}

fn surface_bench(p: vec3<f32>, dp: vec3<f32>, dq: vec3<f32>, normal: vec3<f32>, n: u32) -> vec4<f32> {
    let m = abs(normal);
    let major = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
    let rest = select(vec2<u32>(0u, 1u), select(vec2<u32>(0u, 2u), vec2<u32>(1u, 2u), major == 0u), major != 2u);
    let second = select(rest.y, rest.x, pick3(m, rest.x) >= pick3(m, rest.y));
    let layers = max(textureNumLayers(ground_colour), 1u);
    let grad = exp2(BENCH_BIAS) / BENCH_PERIOD_M;
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < n; i++) {
        let a = select(second, major, i % 2u == 0u);
        let k = f32(i);
        let at = bench_plane(p, a) / BENCH_PERIOD_M + vec2<f32>(k * 0.371, k * 0.613);
        let dx = bench_plane(dp, a) * grad;
        let dy = bench_plane(dq, a) * grad;
        let layer = i32(i % layers);
        switch i % 3u {
            case 0u: {
                sum += textureSampleGrad(ground_colour, ground_sampler, at, layer, dx, dy);
            }
            case 1u: {
                sum += textureSampleGrad(ground_normal, ground_sampler, at, layer, dx, dy);
            }
            default: {
                sum += textureSampleGrad(ground_surface, ground_sampler, at, layer, dx, dy);
            }
        }
    }
    return sum;
}

// ★ THE REALM'S BAND TABLE (the far-water design §10, slice R1a): every rung's crossfade for this
// realm — one row per rung, (in_lo, sink_end, out_lo, out_hi) metres from the eye, and one row that
// is always passed — which the renderer rewrites in its prepare stage every frame, in step with
// the placements. The material holds only its row (`fade.sink.z`), so a moving horizon rewrites
// this buffer and never a material. `clock` is the arrival ramp's (slice R1c): this frame's clock (x)
// and the ramp's ticks (y); (z) LAST frame's clock and (w) the count of rows (the temporal path's T1).
// `step` is the realm's step from this frame's render space to last frame's (T1, a 3 × 4 matrix by
// rows), and `rows` holds this frame's rows and then LAST frame's, the same count: the motion
// prepass reads them (`ladder_fade_prepass.wesl`); this stage reads this frame's alone.
struct BandTable {
    clock: vec4<u32>,
    step: array<vec4<f32>, 3>,
    // ★ THE REALM'S FRAME (ruling B89): the body's centre in this frame's render space (xyz), and its spin axis there
    // (xyz) — a vertex's radial is its own place less the centre, so no vertex carries one.
    centre: vec4<f32>,
    pole: vec4<f32>,
    rows: array<vec4<f32>>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<storage, read> table: BandTable;

// ★ THE PIXEL'S HEIGHT OVER THE LADDER RADIUS (S4a): the eye's over it (`vd_client::substance::ladder_head_row`, the band
// table's row the pole row's last word names, exact on the CPU) plus the point's own over the eye's,
// `(2·R·(û·q) + |q|²) / (|p| + R)` with `q` the point, `û` and `R` the eye's radial and radius — no planet-scale number in
// f32; far under every contact where the realm states no head.
fn pixel_over_ladder(q: vec3<f32>) -> f32 {
    let at = u32(max(table.pole.w, 0.0));
    if at == 0u {
        return -1.0e30;
    }
    let head = table.rows[at];
    if head.w < 0.5 {
        return -1.0e30;
    }
    let eye = -table.centre.xyz;
    let r = length(eye);
    return head.x + (2.0 * dot(eye, q) + dot(q, q)) / (length(q + eye) + r);
}

// ★ THE DETAIL ATLAS (ruling B124; `detail.rs`, `vd_client::detail`): every drawn piece's detail map in a slot of two
// texture arrays — the FINE level (the next finer rung's columns over the piece, two to a cell) and the OWN level (the
// piece's own columns) — each texel the ground's normal at its column (`n·½ + ½`, the piece's local frame) and the
// narrower river's share there. A slot is a square of its page's DETAIL_SLOTS_ROW × DETAIL_SLOTS_ROW.
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var detail_fine: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var detail_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var detail_own: texture_2d_array<f32>;
const DETAIL_SLOTS_ROW: u32 = 8u;
const DETAIL_FINE_TEXELS: f32 = 128.0;
const DETAIL_OWN_TEXELS: f32 = 64.0;
// A piece's columns a side (`vd_terrain::chunk::CHUNK_EDGE`): the words' ramp maps a piece's place into its cover's by it.
const CHUNK_EDGE_CELLS: f32 = 62.0;

// ★ THE MATERIAL WORDS (`vd_client::substance`, the node laws on both hosts; `detail.rs`): per slot a grid of
// MATERIAL_TEXELS a side — sixteen over the piece's columns, one MATERIAL_STEP of them a texel, and a margin texel each
// side — in three arrays: (a) the cover's mean law colour (sRGB, decoded before the filter) and the node's bare-rock
// exposure; (b) the rock's mean law colour and its textured kind's share of the rock; (c) the cover's textured kind's share,
// the rock's and the cover's kinds (`vd_terrain::substance::Material`), read texel by texel, and one where written.
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var material_a: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(125) var material_g: texture_2d_array<f32>;
// The fine plants word's texels a slot side (`vd_client::detail::OWN_TEXELS`).
const FINE_PLANTS_TEXELS: f32 = 64.0;
@group(constants::MATERIAL_BIND_GROUP) @binding(111) var material_b: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(112) var material_c: texture_2d_array<f32>;
// ★ (d) each class's second kind and the heavier's split (ruling B217, `vd_client::substance::pack`'s fourth), texel by texel.
// ★ THE ROCK BEDS' SLOTS (B220 step three; `vd_client::substance::pack`'s fourth word): the relief lifts the bed's rock.
@group(constants::MATERIAL_BIND_GROUP) @binding(114) var material_d: texture_2d_array<f32>;
// ★ (e) THE CANOPY'S WORD (T2a, the forest design §10; `vd_client::substance::pack`'s fifth): the crowns' cover of the texel's
// ground and its broad-leaf share, linear, filtered between the texels as the colours are.
@group(constants::MATERIAL_BIND_GROUP) @binding(117) var material_e: texture_2d_array<f32>;
// ★ (f) THE GRASS'S WORD (the grass design §5; `vd_client::substance::pack`'s sixth): the grass's share of the cover as the
// ground draws it and the open ground's green between the crowns, linear, filtered between the texels as the colours are.
@group(constants::MATERIAL_BIND_GROUP) @binding(124) var material_f: texture_2d_array<f32>;
// ★ THE CROWNS' TABLE AND TILES (T2f, `try_trees::crown_table_bytes`, `crown_raster`): the eye's chart frame and each ring
// slot's tile; each tile's crowns at its 2 m cells — (cover, the top crown's surface over the ground in 64 m, its tree's keep
// draw in 64ths over its species group in the low two bits, its crown's centre over the ground in 64 m).
struct CrownTable {
    head: vec4<f32>,
    jac_u: vec4<f32>,
    jac_v: vec4<f32>,
    origin: vec4<i32>,
    slots: array<vec4<i32>, 576>,
    // ★ THE FAR RING (B301 item 4, `try_trees::far_raster`): the eye's far tile (face, ti, tj, one), the eye's near tile's
    // corner within it (trees' cells), each far slot's tile (ti, tj, face, one where written).
    far_origin: vec4<i32>,
    far_off: vec4<f32>,
    far_slots: array<vec4<i32>, 1600>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(118) var<storage, read> crown_table: CrownTable;
@group(constants::MATERIAL_BIND_GROUP) @binding(119) var crown_tiles: texture_2d_array<f32>;
// ★ THE CROWNS' IMPOSTORS (B301 item 5): each crown tile's cells' place in their top crown's impostor (u, v, layer, held);
// the impostors' premultiplied colours (coverage in a) and their normals (premultiplied, the up-facing share in a).
@group(constants::MATERIAL_BIND_GROUP) @binding(120) var crown_impostor: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(121) var impostor_albedo: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(122) var impostor_normal: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(123) var far_tiles: texture_2d_array<f32>;
// The far tiles' side in the trees' cells and in texels (`try_trees::FAR_TILE_CELLS`, `FAR_TEXELS`).
const FAR_TILE_CELLS: f32 = 512.0;
const FAR_TEXELS: f32 = 128.0;
const FAR_RING_SIDE: i32 = 40;

// ★ THE VERY TREES' COVER FAR (B301 item 4): at chart cells `uv` (the near chart's, from the eye's near tile's corner) the far
// tile's texel — (the share the trees' crowns cover, their mean top m) filtered — and whether held (`z` one).
// A far texel's side in the trees' cells (`FAR_TILE_CELLS / FAR_TEXELS`) and the far tiles' last level (`try_trees::FAR_MIPS`).
const FAR_TEXEL_CELLS: f32 = 4.0;
const FAR_LAST_MIP: f32 = 7.0;
// ★ THE VERY TREES' COVER FADES INTO THE LAW'S SHARE over these ground distances from the eye, the trees' cells (17–18 km at
// 2 m cells; B364, 7–8 km before): the ring holds every tile within 18 km (`try_trees::FAR_REACH_M`), so its tile-stepped edge
// never shows (MEASURED 2026-11-28 from 15 km straight down: the ring a square).
const FAR_FADE_CELLS: vec2<f32> = vec2<f32>(8500.0, 9000.0);
// ★ AND BY THE PIXEL (the owner, 2026-11-28: "believable … performant … no seams … not Earth specific"): the clumps' texture
// the ring adds to the law's share shows while the pixel's short side is under one far texel and is gone at three — where a
// pixel spans several clumps the eye reads their mean, so from high up the ring and the law past it are one view (MEASURED from
// 15 km straight down: a faint disc stood where the texture ended). The short side, so a grazing look keeps its texture.
const FAR_TEXTURE_TEXELS: vec2<f32> = vec2<f32>(1.0, 3.0);
// ★ The far pictures' fade (`try_trees::OCT_FAR_FADE_FROM · OCT_FAR_M`, `OCT_FAR_M`; B360): the canopy's relief over it.
const OCT_RELIEF_FROM_M: f32 = 7000.0;
const OCT_RELIEF_TO_M: f32 = 8000.0;
// ★ The near ring's pictures' band (`try_trees::OCT_FADE_FROM · OCT_NEAR_M`, `OCT_NEAR_M`; B360): past it the far crowns' shadow.
const OCT_NEAR_FROM_M: f32 = 1750.0;
const OCT_NEAR_TO_M: f32 = 2500.0;
// The far ring's cover at chart cells `uv` for a pixel whose footprint is `foot` cells: the two levels round the footprint's
// texel blended (a texel under a pixel takes its level's mean, never a speckle).
// ★ The far ring at one level (`lod`, whole) — the marches' one fetch a step.
fn far_cover_level(uv: vec2<f32>, lod: f32) -> vec3<f32> {
    let g = uv + crown_table.far_off.xy;
    let t = floor(g / FAR_TILE_CELLS);
    let ti = crown_table.far_origin.y + i32(t.x);
    let tj = crown_table.far_origin.z + i32(t.y);
    let slot = u32(((ti % FAR_RING_SIDE) + FAR_RING_SIDE) % FAR_RING_SIDE * FAR_RING_SIDE
                   + ((tj % FAR_RING_SIDE) + FAR_RING_SIDE) % FAR_RING_SIDE);
    let s = crown_table.far_slots[slot];
    if crown_table.far_origin.w != 1 || s.w != 1 || s.x != ti || s.y != tj || s.z != crown_table.far_origin.x {
        return vec3<f32>(0.0);
    }
    let v = textureSampleLevel(far_tiles, detail_sampler, (g - t * FAR_TILE_CELLS) / FAR_TILE_CELLS, slot, lod);
    return vec3<f32>(v.x, v.y * CROWN_TOP, 1.0);
}
fn far_cover_at(uv: vec2<f32>, foot: f32) -> vec3<f32> {
    let g = uv + crown_table.far_off.xy;
    let t = floor(g / FAR_TILE_CELLS);
    let ti = crown_table.far_origin.y + i32(t.x);
    let tj = crown_table.far_origin.z + i32(t.y);
    let slot = u32(((ti % FAR_RING_SIDE) + FAR_RING_SIDE) % FAR_RING_SIDE * FAR_RING_SIDE
                   + ((tj % FAR_RING_SIDE) + FAR_RING_SIDE) % FAR_RING_SIDE);
    let s = crown_table.far_slots[slot];
    if crown_table.far_origin.w != 1 || s.w != 1 || s.x != ti || s.y != tj || s.z != crown_table.far_origin.x {
        return vec3<f32>(0.0);
    }
    let local = (g - t * FAR_TILE_CELLS) / FAR_TILE_CELLS;
    let lod = clamp(log2(max(foot / FAR_TEXEL_CELLS, 1.0)), 0.0, FAR_LAST_MIP);
    let lo = floor(lod);
    let v = mix(textureSampleLevel(far_tiles, detail_sampler, local, slot, lo),
                textureSampleLevel(far_tiles, detail_sampler, local, slot, min(lo + 1.0, FAR_LAST_MIP)), lod - lo);
    return vec3<f32>(v.x, v.y * CROWN_TOP, 1.0);
}
// ★ THE COVER THE TREES' PICTURES LEAVE AT A DISTANCE (B363, the far canopy's first slice; `try_trees::FAR_CLASS_M`): a far tree is
// drawn only while it stands over its least pixels — under `OCT_LEAST_PX·d/OCT_PX_PER_H_OVER_D` metres at `d` no picture draws it —
// so the term draws the share of the texel's crowns that height leaves: the cumulative cover through the raster's knots (none at
// nought, the 10 m class's in alpha, the 20 m class's in blue, the whole at the crowns' top or 20 m). Below nought where the far ring
// holds nothing there.
const OCT_PX_PER_H_OVER_D: f32 = 869.1;
const OCT_LEAST_PX: f32 = 6.0;
fn far_dropped_at(uv: vec2<f32>, foot: f32, d: f32) -> f32 {
    let g = uv + crown_table.far_off.xy;
    let t = floor(g / FAR_TILE_CELLS);
    let ti = crown_table.far_origin.y + i32(t.x);
    let tj = crown_table.far_origin.z + i32(t.y);
    let slot = u32(((ti % FAR_RING_SIDE) + FAR_RING_SIDE) % FAR_RING_SIDE * FAR_RING_SIDE
                   + ((tj % FAR_RING_SIDE) + FAR_RING_SIDE) % FAR_RING_SIDE);
    let s = crown_table.far_slots[slot];
    if crown_table.far_origin.w != 1 || s.w != 1 || s.x != ti || s.y != tj || s.z != crown_table.far_origin.x {
        return -1.0;
    }
    let local = (g - t * FAR_TILE_CELLS) / FAR_TILE_CELLS;
    let lod = clamp(log2(max(foot / FAR_TEXEL_CELLS, 1.0)), 0.0, FAR_LAST_MIP);
    let lo = floor(lod);
    let v = mix(textureSampleLevel(far_tiles, detail_sampler, local, slot, lo),
                textureSampleLevel(far_tiles, detail_sampler, local, slot, min(lo + 1.0, FAR_LAST_MIP)), lod - lo);
    if v.x <= 1.0e-3 {
        return 1.0;
    }
    let h = OCT_LEAST_PX * d / OCT_PX_PER_H_OVER_D;
    let top = max(v.y * CROWN_TOP, 20.0 + 1.0e-3);
    var under = v.x;
    if h < 10.0 {
        under = v.a * h / 10.0;
    } else if h < 20.0 {
        under = mix(v.a, v.b, (h - 10.0) / 10.0);
    } else if h < top {
        under = mix(v.b, v.x, (h - 20.0) / (top - 20.0));
    }
    return clamp(under / v.x, 0.0, 1.0);
}

// ★ THE FAR CROWNS' SHADOW (B360: the far trees' pictures cast into no cascade past the near ring): from a ground point toward the
// star over the far ring's crowns (each 8 m texel's cover and mean top, the very trees'), one texel a step, the ray's height over
// the local ground its rise less the ground's own rise toward the star (a strip up a slope shades farther); each texel whose
// crowns the ray passes under takes the sun by their cover through the leaves' open share. One where the far ring holds nothing
// near the point.
const FAR_SUN_STEPS: u32 = 8u;
// The marches run only where a 64 m texel round the point is at least this share crowns (a stand or a strip, not scattered trees).
const FAR_MARCH_COVER: f32 = 0.25;
const FAR_SUN_OPAQUE: f32 = 0.85;
fn far_crown_sun(uv: vec2<f32>, h0: f32, up: vec3<f32>, normal: vec3<f32>, s: vec3<f32>) -> f32 {
    let mu_s = dot(up, s);
    if mu_s <= 0.02 {
        return 1.0;
    }
    let sh = s - up * mu_s;
    let len = length(sh);
    if len < 1.0e-4 {
        return 1.0;
    }
    // (Under a quarter of a 64 m texel round the point in crowns — scattered trees, their shadows under a pixel far off: no march.)
    if far_cover_level(uv, 3.0).x < FAR_MARCH_COVER {
        return 1.0;
    }
    let dir = sh / len;
    let duv = vec2<f32>(dot(crown_table.jac_u.xyz, dir), dot(crown_table.jac_v.xyz, dir));
    let cells_m = length(crown_table.jac_u.xyz);
    let texel_m = FAR_TEXEL_CELLS / max(cells_m, 1.0e-6);
    let ground_rise = -dot(normal, dir) / max(dot(normal, up), 0.2);
    let rise = max(mu_s / len - ground_rise, 0.02);
    var lit = 1.0;
    for (var k = 1u; k <= FAR_SUN_STEPS; k++) {
        let t = (f32(k) - 0.5) * 1.5 * texel_m;
        let h = h0 + t * rise;
        if h > FAR_RELIEF_TOP_M {
            break;
        }
        let fc = far_cover_level(uv + duv * t, 0.0);
        if fc.z > 0.5 && fc.x > 0.0 && h <= fc.y && h >= 0.3 * fc.y {
            lit *= 1.0 - FAR_SUN_OPAQUE * fc.x;
            if lit < 0.02 {
                break;
            }
        }
    }
    return lit;
}

// ★ THE FAR CANOPY'S RELIEF (B360: "not flat, with shadows and correct lighting"): past the far pictures' band the view's ray is
// stepped back from the crowns' height to the ground over the far ring's crowns (each 8 m texel solid where its crowns cover half
// of it, from 0.3 of its mean top to the top): the first texel the ray meets is the crown seen (the strip stands up toward the
// eye, its side shows), lit by the crowns' slope toward the star and by the star the crowns between let through; a ray that meets
// none sees the ground (the sparse crowns its own texel holds kept as the term's cover).
struct FarRelief {
    hit: bool,
    cover: f32,
    shape: f32,
    sun: f32,
}
const FAR_RELIEF_STEPS: u32 = 16u;
const FAR_RELIEF_TOP_M: f32 = 32.0;
fn far_top_at(uv: vec2<f32>) -> f32 {
    let fc = far_cover_level(uv, 0.0);
    return select(0.0, fc.y, fc.z > 0.5 && fc.x >= 0.5);
}
fn far_relief(uv: vec2<f32>, to_eye: vec3<f32>, up: vec3<f32>, normal: vec3<f32>, star: vec4<f32>) -> FarRelief {
    var out = FarRelief(false, 0.0, 1.0, 1.0);
    let ground = far_cover_at(uv, FAR_TEXEL_CELLS);
    out.cover = select(0.0, ground.x, ground.z > 0.5 && ground.x < 0.5);
    // (Under a quarter of a 64 m texel round the point in crowns: the ground's own.)
    if far_cover_level(uv, 3.0).x < FAR_MARCH_COVER {
        return out;
    }
    let mu_v = dot(up, to_eye);
    let vh = to_eye - up * mu_v;
    let lv = length(vh);
    if lv < 1.0e-4 || mu_v <= 0.0 {
        return out;
    }
    let e = vh / lv;
    let duv = vec2<f32>(dot(crown_table.jac_u.xyz, e), dot(crown_table.jac_v.xyz, e));
    let cells_m = length(crown_table.jac_u.xyz);
    let texel_m = FAR_TEXEL_CELLS / max(cells_m, 1.0e-6);
    // The ray's rise over the local ground per metre toward the eye (the ground's own rise that way taken off).
    let ground_rise = -dot(normal, e) / max(dot(normal, up), 0.2);
    let rise = max(mu_v / lv - ground_rise, 0.01);
    let step_m = texel_m;
    let s_top = FAR_RELIEF_TOP_M / rise;
    let n = min(u32(ceil(s_top / step_m)), FAR_RELIEF_STEPS);
    var found = -1.0;
    var hit_c = 0.0;
    var hit_top = 0.0;
    for (var k = 0u; k < n; k++) {
        let sm = (f32(n - k) - 0.5) * step_m;
        let h = sm * rise;
        let fc = far_cover_level(uv + duv * sm, 0.0);
        if fc.z > 0.5 && fc.x >= 0.5 && h <= fc.y && h >= 0.3 * fc.y {
            found = sm;
            hit_c = fc.x;
            hit_top = fc.y;
            break;
        }
    }
    if found < 0.0 {
        return out;
    }
    out.hit = true;
    out.cover = clamp(hit_c, 0.5, 0.999);
    let p = uv + duv * found;
    let h = found * rise;
    if star.w > 0.5 {
        let s = normalize(star.xyz);
        let mu_s = dot(up, s);
        let sh = s - up * mu_s;
        let ls = length(sh);
        if mu_s > 0.02 && ls > 1.0e-4 {
            let sd = sh / ls;
            let suv = vec2<f32>(dot(crown_table.jac_u.xyz, sd), dot(crown_table.jac_v.xyz, sd));
            // The crowns' slope toward the star (their tops' height across a texel each way) and across it.
            let g_s = (far_top_at(p + suv * texel_m) - far_top_at(p - suv * texel_m)) / (2.0 * texel_m);
            let cross_d = cross(up, sd);
            let cuv = vec2<f32>(dot(crown_table.jac_u.xyz, cross_d), dot(crown_table.jac_v.xyz, cross_d));
            let g_c = (far_top_at(p + cuv * texel_m) - far_top_at(p - cuv * texel_m)) / (2.0 * texel_m);
            let ns = (mu_s - g_s * ls) / sqrt(1.0 + g_s * g_s + g_c * g_c);
            out.shape = clamp(ns / max(mu_s, 0.05), 0.15, 2.5);
            out.sun = far_crown_sun(p, max(h, 0.5 * hit_top), up, normal, s);
        }
    }
    return out;
}

@group(constants::MATERIAL_BIND_GROUP) @binding(115) var structure_h: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(116) var structure_k: texture_2d_array<u32>;
const MATERIAL_TEXELS: f32 = 18.0;
const MATERIAL_STEP: f32 = 3.875;
// Today's paint's two kinds (`vd_client::substance::TODAY`): the weathered rock face and the moderate soil.
const KIND_ROCK_FACE: u32 = 5u;
const KIND_SOIL: u32 = 7u;
// The litters' kinds (`vd_client::ground_lattice::LITTER_BROADLEAF_KIND`, `LITTER_NEEDLE_KIND`).
const KIND_LITTER_BROADLEAF: i32 = 30;
const KIND_LITTER_NEEDLE: i32 = 31;

// ★ A CLASS'S TWO KINDS AT A FRAGMENT (ruling B217, textures' step two): the heavier, the other (the heavier itself where one
// kind holds the class) and the heavier's share of the two.
struct KindPair {
    k1: i32,
    k2: i32,
    split: f32,
}

// A texel's material words.
struct MaterialWords {
    cover: vec3<f32>,
    exposure: f32,
    rock: vec3<f32>,
    // ★ The wet rock's share (`vd_client::substance::TexelWords::rock_wet`: the rock the swash wets).
    wet: f32,
    cover_share: f32,
    rock_kind: u32,
    cover_kind: u32,
    rock_pair: KindPair,
    cover_pair: KindPair,
}

// A kind and its weight into four slots by kind: added where the kind holds a slot, else into the first empty one (a fifth
// kind is dropped — the four texels around a fragment name at most eight, and rarely more than three).
fn add_kind(k: ptr<function, vec4<i32>>, w: ptr<function, vec4<f32>>, kind: i32, weight: f32) {
    if weight <= 0.0 {
        return;
    }
    let same = (*k) == vec4<i32>(kind);
    if any(same) {
        *w = *w + select(vec4<f32>(0.0), vec4<f32>(weight), same);
        return;
    }
    let e = (*k) == vec4<i32>(-1);
    let first = vec4<bool>(e.x, e.y && !e.x, e.z && !e.x && !e.y, e.w && !e.x && !e.y && !e.z);
    *k = select(*k, vec4<i32>(kind), first);
    *w = select(*w, vec4<f32>(weight), first);
}

fn pick4f(v: vec4<f32>, i: u32) -> f32 {
    return select(select(select(v.w, v.z, i == 2u), v.y, i == 1u), v.x, i == 0u);
}

fn pick4i(v: vec4<i32>, i: u32) -> i32 {
    return select(select(select(v.w, v.z, i == 2u), v.y, i == 1u), v.x, i == 0u);
}

// The heaviest slot (the first of equals).
fn heaviest(w: vec4<f32>) -> u32 {
    var i = 0u;
    var m = w.x;
    if w.y > m {
        i = 1u;
        m = w.y;
    }
    if w.z > m {
        i = 2u;
        m = w.z;
    }
    if w.w > m {
        i = 3u;
    }
    return i;
}

// The two heaviest of four slots as a pair.
fn top_two(k: vec4<i32>, w: vec4<f32>) -> KindPair {
    let i1 = heaviest(w);
    let w1 = pick4f(w, i1);
    let rest = select(w, vec4<f32>(-1.0), vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(i1));
    let i2 = heaviest(rest);
    let w2 = max(pick4f(rest, i2), 0.0);
    let two = w2 > 0.0 && pick4i(k, i2) >= 0;
    return KindPair(pick4i(k, i1), select(pick4i(k, i1), pick4i(k, i2), two), select(1.0, w1 / (w1 + w2), two));
}

// ★ THE MATERIAL WORDS at a fragment of the slot whose square's corner is `corner` on page `page`, at the piece's own column
// `place`: the colours, the exposure and the shares filtered between the texels (the nodes' shares interpolated twice
// over, so no border follows the 8 km lattice), the kinds at the nearest texel. Today's paint where the slot holds no words
// (and under the bench's switch 16).
// ★ THE GULLY SNOW'S EXTRA AT A PIXEL (rulings B281, B282, `vd_client::snow_deposit`): the written byte's bits over the life
// form (sixteen steps, `depth_level`: nought none, then 5 cm·√2^(k − 1)), each texel's extra bilinear between the four round
// it; nought on a texel not written.
fn snow_deposit_m(corner: vec2<f32>, place: vec2<f32>, page: u32) -> f32 {
    let s = (place + 0.5) / MATERIAL_STEP + 1.0;
    let x = s - 0.5;
    let i0 = floor(x);
    let f = x - i0;
    var sum = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let o = vec2<f32>(f32(j & 1u), f32(j >> 1u));
        let w = select(1.0 - f.x, f.x, (j & 1u) == 1u) * select(1.0 - f.y, f.y, (j >> 1u) == 1u);
        let tt = vec2<i32>(corner * MATERIAL_TEXELS + clamp(i0 + o, vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
        let byte = u32(round(textureLoad(material_c, tt, i32(page), 0).a * 255.0));
        let level = (byte >> 3u) & 15u;
        let depth = select(0.0, 0.05 * exp2((f32(level) - 1.0) * 0.5), byte >= 128u && level > 0u);
        sum += w * depth;
    }
    return sum;
}

fn material_words(corner: vec2<f32>, place: vec2<f32>, page: u32, h: f32) -> MaterialWords {
    var words = material_words_near(corner, place, page, h);
    let s = (place + 0.5) / MATERIAL_STEP + 1.0;
    let t = vec2<i32>(corner * MATERIAL_TEXELS + clamp(floor(s), vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
    if textureLoad(material_c, t, i32(page), 0).a < 0.5 || (u32(fade.surface.z) & 16u) != 0u {
        return words;
    }
    // ★ THE KINDS BY FOUR TEXELS (ruling B217): each class's two kinds at the four texels around the fragment, each texel's
    // pair weighted by its bilinear weight and its split, summed by kind; the fragment's two heaviest and their split — so a
    // kind slides in across a texel's border instead of switching at it.
    let x = s - 0.5;
    let i0 = floor(x);
    let f = x - i0;
    var rk = vec4<i32>(-1);
    var rw = vec4<f32>(0.0);
    var ck = vec4<i32>(-1);
    var cw = vec4<f32>(0.0);
    var by_record = false;
    for (var j = 0u; j < 4u; j++) {
        let o = vec2<f32>(f32(j & 1u), f32(j >> 1u));
        let w = select(1.0 - f.x, f.x, (j & 1u) == 1u) * select(1.0 - f.y, f.y, (j >> 1u) == 1u);
        let tt = vec2<i32>(corner * MATERIAL_TEXELS + clamp(i0 + o, vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
        let cc = textureLoad(material_c, tt, i32(page), 0);
        let dd = textureLoad(material_d, tt, i32(page), 0);
        var r1 = i32(KIND_ROCK_FACE);
        var r2 = r1;
        var rs = 1.0;
        var c1 = i32(KIND_SOIL);
        var c2 = c1;
        var cs = 1.0;
        if cc.a >= 0.5 {
            r1 = i32(round(cc.g * 255.0));
            c1 = i32(round(cc.b * 255.0));
            let d0 = u32(round(dd.r * 255.0));
            r2 = i32(d0);
            rs = dd.g;
            c2 = i32(round(dd.b * 255.0));
            cs = dd.a;
        }
        // ★ THE ROCK RECORD (S4a): each texel's band at the pixel's own height, its two members in their split — four
        // texels weighed, so a contact slides across a texel's border.
        let rr = record_rock(tt, page, h);
        if rr.written {
            r1 = rr.k1;
            r2 = rr.k2;
            rs = rr.split;
            by_record = true;
        }
        add_kind(&rk, &rw, r1, w * rs);
        add_kind(&rk, &rw, r2, w * (1.0 - rs));
        add_kind(&ck, &cw, c1, w * cs);
        add_kind(&ck, &cw, c2, w * (1.0 - cs));
    }
    words.rock_pair = top_two(rk, rw);
    words.cover_pair = top_two(ck, cw);
    // ★ THE FLOOR AT THE PIECE'S COLUMNS (B359: the litter under the gullies' crowns drawn in the material texels' 3.875-column
    // steps, the leafless shrubs' bands stepped over it): where the cover's two kinds are a litter and another, the litter's
    // split and the cover's colour moved by the fine plants word's litter share of the cover less the texels' own (the
    // crowns' cover over the soil the rock leaves, `vd_client::ecotone::Field::fine_word`) — the floor's edge at the columns.
    let fp = fine_plants(corner, place, page);
    let lit1 = words.cover_pair.k1 == KIND_LITTER_BROADLEAF || words.cover_pair.k1 == KIND_LITTER_NEEDLE;
    let lit2 = words.cover_pair.k2 == KIND_LITTER_BROADLEAF || words.cover_pair.k2 == KIND_LITTER_NEEDLE;
    if fp.z > 0.0 && lit1 != lit2 {
        let uv = (corner * MATERIAL_TEXELS + s) / (f32(DETAIL_SLOTS_ROW) * MATERIAL_TEXELS);
        let coarse_bare = textureSampleLevel(material_a, detail_sampler, uv, page, 0.0).a;
        let coarse_canopy = textureSampleLevel(material_e, detail_sampler, uv, page, 0.0).r;
        let l_coarse = clamp(coarse_canopy / max(1.0 - coarse_bare, 0.05), 0.0, 1.0);
        let l_fine = clamp(fp.x / max(1.0 - fp.y, 0.05), 0.0, 1.0);
        let shift = (l_fine - l_coarse) * fp.z;
        words.cover_pair.split = clamp(words.cover_pair.split + select(-shift, shift, lit1), 0.0, 1.0);
        let litter = select(words.cover_pair.k2, words.cover_pair.k1, lit1);
        let other = select(words.cover_pair.k1, words.cover_pair.k2, lit1);
        let law_l = layer_law(kind_layer(u32(max(litter, 0))), words.cover);
        let law_o = layer_law(kind_layer(u32(max(other, 0))), words.cover);
        words.cover = max(words.cover + shift * (law_l - law_o), vec3<f32>(0.0));
    }
    // ★ THE ROCK RECORD: the rock's colour is its kinds' own law colours in their split (no province mean to keep), and its
    // strongest kind the second scale's.
    if by_record {
        let l1 = layer_law(kind_layer(u32(max(words.rock_pair.k1, 0))), words.rock);
        let l2 = layer_law(kind_layer(u32(max(words.rock_pair.k2, 0))), words.rock);
        words.rock = mix(l2, l1, words.rock_pair.split);
        words.rock_kind = u32(max(words.rock_pair.k1, 0));
    }
    return words;
}

// ★★ THE FAR FOREST'S CANOPY TERM (T2c, the forest design §4.3 and §10): past the trees drawn as meshes the ground draws the
// crowns of its texel's cover `c` itself — no impostor (V10). The crowns stand as independent grains on the ground (the
// Boolean model Li & Strahler's geometric optics rest on): a crown's visible opaque area at the view's zenith over its hull's
// area seen from straight above is the bake's `k_o` (`crown_bake.py`, each variant's last mesh level), so the ground shows
// through the crowns `P_v = (1 − c)^{k_o(θ_v)/μ_v}` and lies in the sun by `P_s = (1 − c)^{k_o(θ_s)/μ_s}`. The visible crowns
// take the bake's albedo, their direct light E (cosine times their own shade, behind or facing the sun) and their sky light;
// the light other crowns take from them is half a crown layer's path (`√P_s`, `√O_g`), the ground's sky the gap at the
// diffuse light's mean zenith (57.3°). Written as the G-buffer's albedo, its directional factor and its occlusion (the
// factor clamped at one: where the crowns want more than the flat ground's cosine, the written normal leans to the star).

// A zenith (degrees) on the bake's grid (0, 30, 50, 65, 80): its lower index and the weight toward the next.
fn crown_grid(deg: f32) -> vec2<f32> {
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

// The table's slot `slot` of kind `kind` (0 broad-leaf, 1 needle-leaf) at view zenith index `view`.
fn crown_slot(kind: u32, view: u32, slot: u32) -> vec4<f32> {
    return fade.crowns[1u + (kind * 5u + min(view, 4u)) * 4u + slot];
}

// E at view index `view`, sun index `sun`, behind the eye (`back` false) or facing it.
fn crown_e(kind: u32, view: u32, sun: u32, facing: bool) -> f32 {
    let a = crown_slot(kind, view, 1u);
    let b = crown_slot(kind, view, 2u);
    let c = crown_slot(kind, view, 3u);
    var behind = array<f32, 5>(a.y, a.z, a.w, b.x, b.y);
    var front = array<f32, 5>(b.z, b.w, c.x, c.y, c.z);
    var v = 0.0;
    for (var j = 0u; j < 5u; j++) {
        if j == min(sun, 4u) {
            v = select(behind[j], front[j], facing);
        }
    }
    return v;
}

// One kind's crowns at a view grid point `g` (index, weight): albedo (rgb) and k_o (w).
fn crown_look(kind: u32, g: vec2<f32>) -> vec4<f32> {
    let i = u32(g.x);
    return mix(crown_slot(kind, i, 0u), crown_slot(kind, i + 1u, 0u), g.y);
}

// One kind's sky light at a view grid point.
fn crown_sky(kind: u32, g: vec2<f32>) -> f32 {
    let i = u32(g.x);
    return mix(crown_slot(kind, i, 1u).x, crown_slot(kind, i + 1u, 1u).x, g.y);
}

// One kind's direct light at view and sun grid points, `w0` the weight of the sun behind the eye.
fn crown_direct(kind: u32, gv: vec2<f32>, gs: vec2<f32>, w0: f32) -> f32 {
    let iv = u32(gv.x);
    let is = u32(gs.x);
    var e = 0.0;
    for (var a = 0u; a < 2u; a++) {
        for (var b = 0u; b < 2u; b++) {
            let wv = select(1.0 - gv.y, gv.y, a == 1u);
            let ws = select(1.0 - gs.y, gs.y, b == 1u);
            let back = crown_e(kind, iv + a, is + b, false);
            let front = crown_e(kind, iv + a, is + b, true);
            e += wv * ws * mix(front, back, w0);
        }
    }
    return e;
}

// The crowns' table's kind of a canopy code (one more than the code; ★ B370: both shrub codes, low and tall, the shrub kind).
fn coded_kind(code: f32) -> u32 {
    return min(1u + u32(code + 0.5), CROWN_KINDS - 1u);
}

// ★ THE CROWNS' TWO KINDS (2026-12-08, `vd_client::ecotone::StandPair::code`; the descent film's straight edges — the texel named
// its first node's kind and the term stepped along the node lattice): the canopy word's code holds the heavier kind's code in
// its low three bits and the second's in the next three (nought: one kind alone), and its broad channel the heavier's share of
// the two where a second is named — the term blends their looks as the trees mix over the nodes' spacing (B233).
fn code_a(code: f32) -> f32 {
    return f32(u32(code + 0.5) & 7u);
}
fn code_b(code: f32) -> f32 {
    return f32((u32(code + 0.5) >> 3u) & 7u);
}

// ★ THE TERM'S CROWNS BY THEIR SPECIES (the canopy word's group code: one more than the group; nought, the broad-leaf and
// needle-leaf mix by the broad share): the table's look, sky and direct light at a view (and sun) grid point.
fn term_look(cw: vec3<f32>, g: vec2<f32>) -> vec4<f32> {
    let a = code_a(cw.z);
    if a >= 0.5 {
        let la = crown_look(coded_kind(a), g);
        let b = code_b(cw.z);
        if b < 0.5 {
            return la;
        }
        return mix(crown_look(coded_kind(b), g), la, clamp(cw.y, 0.0, 1.0));
    }
    return mix(crown_look(1u, g), crown_look(0u, g), clamp(cw.y, 0.0, 1.0));
}
fn term_sky(cw: vec3<f32>, g: vec2<f32>) -> f32 {
    let a = code_a(cw.z);
    if a >= 0.5 {
        let la = crown_sky(coded_kind(a), g);
        let b = code_b(cw.z);
        if b < 0.5 {
            return la;
        }
        return mix(crown_sky(coded_kind(b), g), la, clamp(cw.y, 0.0, 1.0));
    }
    return mix(crown_sky(1u, g), crown_sky(0u, g), clamp(cw.y, 0.0, 1.0));
}
fn term_direct(cw: vec3<f32>, gv: vec2<f32>, gs: vec2<f32>, w0: f32) -> f32 {
    let a = code_a(cw.z);
    if a >= 0.5 {
        let la = crown_direct(coded_kind(a), gv, gs, w0);
        let b = code_b(cw.z);
        if b < 0.5 {
            return la;
        }
        return mix(crown_direct(coded_kind(b), gv, gs, w0), la, clamp(cw.y, 0.0, 1.0));
    }
    return mix(crown_direct(1u, gv, gs, w0), crown_direct(0u, gv, gs, w0), clamp(cw.y, 0.0, 1.0));
}

// ★ THE CROWN LAYER'S JOINT GAP (the descent's dark ring, MEASURED 2026-11-27: the mean 0.47–0.54 of the meshes and the
// pattern over the same ground — it shaded every visible crown by `√p_s`, as if each stood halfway down the layer, where a
// grazing eye meets only the layer's sunlit top): the layer of optical depths `tv` (to the eye) and `ts` (to the star),
// the view's first hit at depth x (of the layer's) with density `tv·e^{−tv·x}`, the star reaching it along a path
// correlated with the view's by Kuusk's hotspot (Kuusk 1991; Nilson 1971 without it): the joint transmission
// `T(x) = exp(−(tv + ts)·x + √(tv·ts)·(l/Δ)·(1 − e^{−x·Δ/l}))`, Δ the two paths' parting per unit of depth, `l` the crowns'
// width over the layer's depth — one for the pattern's spheres, the finer view this mean folds. Returns the sunlit share of
// the whole pixel's crowns (`tv·∫₀¹T`, the seen crowns' sunlit part) and of its ground (`T(1)`, seen and sunlit).
//
// ★ AND EACH SEEN POINT'S OWN SPHERE (the descent's remaining ring, MEASURED 2026-11-27: the mean 0.72–0.86 of the meshes and
// the pattern, which lights each hit by its sphere's normal): a seen point x down the layer stands at height `z = 1 − 2x` on
// its crown's sphere, its normal leaning from the eye's side `v_h` toward the zenith, `n = √(1 − z²)·v_h + z·up`; the pattern's
// shape `1 + 0.75·(n·s − (2/3)·v·s)` (the bake's E is the whole lone tree's, `(2/3)·v·s` its mean) weighs the sunlit share
// — `shape.x = v_h·s`, `shape.y = up·s`, `shape.z = v·s`; with no star the shape is one.
fn layer_sunlit(tv: f32, ts: f32, delta: f32, shape: vec3<f32>, trunk: f32) -> vec2<f32> {
    let h = sqrt(tv * ts);
    var crowns = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let x = (f32(i) + 0.5) / 8.0;
        let z = 1.0 - 2.0 * x;
        let ns = sqrt(max(1.0 - z * z, 0.0)) * shape.x + z * shape.y;
        let weigh = clamp(1.0 + 0.75 * (ns - (2.0 / 3.0) * shape.z), 0.25, 1.75);
        crowns = crowns + layer_joint(tv, ts, h, delta, x) * weigh;
    }
    return vec2<f32>(tv * crowns / 8.0, layer_floor(tv, ts, h, delta, trunk));
}
// ★ THE FLOOR'S JOINT GAP UNDER THE TRUNKS (B302, the forest from orbit: the floor in the law's gaps read sunlit under every
// crown, as if the crowns reached the ground — from 15 km a third of the forest's green and nearly half its red): the floor
// stands `b` layer depths under the crowns (the trunks' free height over the crowns' depth — the pattern's own crowns, each a
// sphere of its law diameter under its top: `b = top/crown − 1`, `vd_client::ecotone::trunk_space`), so the view's and the
// star's paths to a floor point part by `(1 + b − x')·Δ` at the layer's depth x' and Kuusk's shared path is
// `h·(e^{−bΔ} − e^{−(1+b)Δ})/Δ` (Li & Strahler's mutual shadowing of crowns on stems; b nought: `layer_joint` at x one).
fn layer_floor(tv: f32, ts: f32, h: f32, delta: f32, b: f32) -> f32 {
    var shared_path = h;
    if delta > 1.0e-4 {
        shared_path = h * (exp(-b * delta) - exp(-(1.0 + b) * delta)) / delta;
    }
    return exp(-(tv + ts) + shared_path);
}
fn layer_joint(tv: f32, ts: f32, h: f32, delta: f32, x: f32) -> f32 {
    var shared_path = h * x;
    if delta > 1.0e-4 {
        shared_path = h * (1.0 - exp(-x * delta)) / delta;
    }
    return exp(-(tv + ts) * x + shared_path);
}

// ★ THE LAW'S CROWN AGAINST THE PACK'S (B370, the owner: "Opacity by the law's shape"): the meshes draw the pack's crowns at the
// law's height and crown width, so a crown stands `s = (d/h)_law / (d/h)_pack` wider for its height than the bake's (the table's
// kind's mean, `try_trees::crown_words`, each view's fourth slot's w). The law's: a tree's crown over its height from its trunk
// space (`1/(trunk + 1)`, the crown a sphere under its top); a shrub's LPJ-GUESS crown (1 m² low, 4 m² tall, the code) over its
// height (the word's w). One for the broad-leaf and needle-leaf mix (no species) and where the table holds no shape.
const LOW_SHRUB_CROWN_M2: f32 = 1.0;
const TALL_SHRUB_CROWN_M2: f32 = 4.0;
fn law_stretch(cw: vec3<f32>, w: f32) -> f32 {
    let a = code_a(cw.z);
    if a < 0.5 {
        return 1.0;
    }
    let pack = crown_slot(coded_kind(a), 0u, 3u).w;
    if pack <= 0.0 {
        return 1.0;
    }
    var law = 1.0 / (max(w, 0.0) + 1.0);
    if a > 4.5 {
        let area = select(LOW_SHRUB_CROWN_M2, TALL_SHRUB_CROWN_M2, a > 5.5);
        law = 2.0 * sqrt(area / 3.14159265) / max(w, 0.05);
    }
    return law / pack;
}

// ★ THE CROWNS' OPACITY AT A ZENITH BY THE LAW'S SHAPE (B370): a crown stretched `s` across its height seen at zenith `θ` is the
// bake's crown seen at `θ′`, `tan θ′ = tan θ / s` (the affine map takes the one to the other; the count of crowns a ray meets is
// kept), so its opacity per the cover's depth is `k(θ′)·cos θ / cos θ′` — the bake's own at the top view and wherever `s` is one;
// flat crowns (the shrubs' 0.7 × 2.26 m) neither shade their floor along a low star nor close a grazing view as the pack's do.
fn law_k(cw: vec3<f32>, w: f32, deg: f32) -> f32 {
    let s = law_stretch(cw, w);
    let t = radians(clamp(deg, 0.0, 89.0));
    let tp = atan(tan(t) / max(s, 1.0e-3));
    return term_look(cw, crown_grid(degrees(tp))).w * cos(t) / max(cos(tp), 1.0e-3);
}

// ★ THE CROWNS' OPACITY BY THE LEAF-AREA LAW (the owner, 2026-11-27, `try_trees::law_opacity`): the stand's leaf area
// `−ln(1 − c)/k` (Cai et al.'s green share, Beer's k 0.5) held in its crowns gives a crown's opacity from above
// `1 − (1 − c)^{1/c}`; the drawing reaches it within its foliage — at least the bake's own (never thinned), at most the foliage
// twice (`try_trees::drawn_opacity`, the meshes' inner copy) — so the bake's opacities at every angle are scaled by it.
fn crown_opacity_scale(cw: vec3<f32>, c_full: f32) -> f32 {
    let k0 = max(term_look(cw, crown_grid(0.0)).w, 1.0e-3);
    let c = clamp(c_full, 1.0e-4, 0.999);
    let law = 1.0 - pow(1.0 - c, 1.0 / c);
    return clamp(law, k0, 1.0 - (1.0 - k0) * (1.0 - k0)) / k0;
}

// ★ THE SKY A SEEN FLOOR TAKES under crowns `cw` (cover, broad share, species code) of full share `c_full` at the view's
// cosine `mu_v`: the joint gap of the view and the diffuse light (its mean zenith 57.3°, a quarter turn off the view's
// azimuth) over the view's own gap — the canopy term's ground, the pattern's floor and the meshes' floor alike (a floor seen
// through a hole in a canopy sees only that hole's cone of sky).
fn seen_floor_sky(cw: vec3<f32>, c_full: f32, mu_v: f32, trunk: f32, law_w: f32) -> f32 {
    let gap = 1.0 - clamp(cw.x, 0.0, 0.999);
    let depth = -log(gap);
    let ks = crown_opacity_scale(cw, c_full);
    let tv = depth * law_k(cw, law_w, degrees(acos(mu_v))) * ks / mu_v;
    let td = depth * law_k(cw, law_w, 57.3) * ks / 0.540;
    let tan_v = sqrt(max(1.0 - mu_v * mu_v, 0.0)) / mu_v;
    let joint = layer_floor(tv, td, sqrt(tv * td), sqrt(tan_v * tan_v + 2.43), trunk);
    return clamp(joint / max(exp(-tv), 1.0e-4), 0.0, 1.0);
}

struct CanopyLight {
    paint: vec3<f32>,
    occlusion: f32,
    lit: f32,
    normal: vec3<f32>,
    ground_seen: f32,
}

// The term's whole pixel and its crowns alone (the crowns a grazing ray meets nearer the eye than the pattern's march).
struct CanopyTerm {
    all: CanopyLight,
    crowns: CanopyLight,
    // The sky a SEEN floor takes (the joint gap of the view and the diffuse light over the view's gap): the pattern's seen
    // floor takes it too, so the two agree.
    seen_floor_sky: f32,
}

// Light `direct` and `ambient` (per unit of the star's and the sky's) on a surface of albedo `albedo`, written as the
// G-buffer's directional factor and occlusion over the normal `n` (the factor clamped at one: where the light wants more
// than the normal's cosine, the written normal leans to the star).
fn as_gbuffer(albedo_mix: vec3<f32>, direct: vec3<f32>, ambient: vec3<f32>, n0: vec3<f32>, up: vec3<f32>, s: vec3<f32>,
              sun_up: bool, ground_seen: f32) -> CanopyLight {
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let la = max(dot(albedo_mix, luma), 1.0e-6);
    // ★ THE COLOUR OF THE LIGHT THE PARTS REFLECT (B302, the forest from orbit): the G-buffer holds one colour and one share of
    // the star's light, so the pixel's colour is its parts' under the star — each part by its own direct light (a floor in the
    // crowns' shade adds little of its litter's colour), at the mixture's own luminance; where the star gives little, the
    // mixture's own colour (MEASURED 2026-11-28: the mixture by area alone left the sunlit litter's red in the far forest
    // whatever share of it the law lights).
    let ld = dot(direct, luma);
    let by_light = direct * (la / max(ld, 1.0e-6));
    let albedo = mix(albedo_mix, by_light, ld / (ld + 0.1 * la));
    var n = n0;
    let q = clamp(dot(direct, luma) / la, 0.0, 1.0);
    let ns = dot(n, s);
    var l = 0.0;
    if sun_up {
        if q <= ns {
            l = q / max(ns, 1.0e-4);
        } else {
            var t = n - s * ns;
            if length(t) < 1.0e-4 {
                t = up - s * dot(up, s);
            }
            n = normalize(q * s + sqrt(max(1.0 - q * q, 0.0)) * normalize(t));
            l = 1.0;
        }
    }
    return CanopyLight(albedo, clamp(dot(ambient, luma) / la, 0.0, 1.0), l, n, ground_seen);
}

// The canopy term at a pixel: the texel's crowns `cw` (cover, broad-leaf share) over the ground's own albedo `ground`, sky
// occlusion `occ`, direct share `lit` and normal `normal`; `up` the body's radial, `to_eye` the way to the eye, `star` the
// band table's star row (its fourth word one where a star shines).
fn canopy_term(cw: vec3<f32>, c_full: f32, ground: vec3<f32>, occ: f32, lit: f32, normal: vec3<f32>, up: vec3<f32>,
               to_eye: vec3<f32>, star: vec4<f32>, trunk: f32, law_w: f32) -> CanopyTerm {
    let gap = 1.0 - clamp(cw.x, 0.0, 0.999);
    let b = clamp(cw.y, 0.0, 1.0);
    let mu_v = clamp(dot(up, to_eye), 0.02, 1.0);
    let gv = crown_grid(degrees(acos(mu_v)));
    // ★ THE STAR'S PATH ON THE SLOPE (B363): the crowns stand vertical and are counted per horizontal area, so the view's gap reads
    // the vertical (as the trees' pictures draw it — MEASURED: the view's path on the slope revealed the floor on every slope facing
    // the eye, the far forest red-brown beside the green pictures); the star's path through the layer is counted against the
    // ground's normal, so a slope turned from the star shades its own canopy — the terrain's relief through the forest (MEASURED
    // before it at the glacier's south view: the far forest one flat tone over every slope; Schaaf, Li & Strahler 1994's sloped
    // canopies). The bench's switch 536870912: the star's path by the vertical (today's).
    var layer_n = normal;
    if (u32(fade.surface.z) & 536870912u) != 0u || dot(normal, up) < 0.05 {
        layer_n = up;
    }
    let mu_vl = mu_v;
    // (The crowns' opacity the drawing holds: the leaf-area law's within its foliage, `crown_opacity_scale`.)
    let ks = crown_opacity_scale(cw, c_full);
    var look = term_look(cw, gv);
    // ★ (B370: the opacity by the law's own crown at the view's zenith.)
    look.w = law_k(cw, law_w, degrees(acos(mu_v))) * ks;
    var p_v = pow(gap, look.w / mu_vl);
    // (B369's bench, the shrubs' term against their meshes: 268435456 the term's floor alone — no crown seen —, 1073741824 its crowns
    // alone — no floor seen.)
    if (u32(fade.surface.z) & 268435456u) != 0u {
        p_v = 1.0;
    }
    if (u32(fade.surface.z) & 1073741824u) != 0u {
        p_v = 0.0;
    }
    let sky = term_sky(cw, gv);
    // ★ THE SEEN FLOOR'S SKY (the descent, 2026-11-27: the floor under every canopy dimmed by the AVERAGE floor's sky gap read
    // black in the seen gaps — a floor the eye sees stands in a gap and sees more sky than the average): the layer's joint gap
    // of the view and the diffuse light (its mean zenith 57.3°, cos 0.540, a quarter turn from the view's azimuth, the turn's
    // mean), the seen floor's share of the pixel times its sky.
    let depth = -log(gap);
    let k_d = law_k(cw, law_w, 57.3) * ks;
    let tv = depth * look.w / mu_vl;
    let tan_v = sqrt(max(1.0 - mu_vl * mu_vl, 0.0)) / mu_vl;
    let floor_sky = layer_floor(tv, depth * k_d / 0.540, sqrt(tv * depth * k_d / 0.540), sqrt(tan_v * tan_v + 2.43), trunk);
    var e = 0.0;
    var mu_s = 0.0;
    var sunlit = vec2<f32>(0.0);
    let s = normalize(star.xyz);
    if star.w > 0.5 {
        mu_s = dot(up, s);
        let mu_sl = dot(layer_n, s);
        if mu_s > 0.02 && mu_sl > 0.02 {
            let gs = crown_grid(degrees(acos(mu_s)));
            let k_s = law_k(cw, law_w, degrees(acos(mu_s))) * ks;
            let parting = length((to_eye - up * mu_v) / mu_v - (s - up * mu_s) / mu_s);
            // (The seen crowns' lean toward the eye's side, its length the view's sine: straight down the seen points of a sphere
            // ring round its top, their mean lean nought — MEASURED 2026-11-28 from 15 km straight down: the side's unit vector
            // flipped across the nadir and drew a line through it.)
            let v_side = to_eye - up * dot(up, to_eye);
            sunlit = layer_sunlit(depth * look.w / mu_vl, depth * k_s / mu_sl, parting,
                                  vec3<f32>(dot(v_side, s), mu_s, dot(to_eye, s)), trunk);
            // The sun's azimuth from the eye's: behind the eye (one) to facing it (nought).
            let vh = to_eye - up * dot(up, to_eye);
            let sh = s - up * mu_s;
            let lv = length(vh);
            let ls = length(sh);
            var w0 = 0.5;
            if lv > 1.0e-4 && ls > 1.0e-4 {
                w0 = 0.5 * (1.0 + dot(vh / lv, sh / ls));
            }
            e = term_direct(cw, gv, gs, w0);
        }
    }
    let crowns = look.rgb;
    let seen = 1.0 - p_v;
    let albedo = p_v * ground + seen * crowns;
    // (The ground's own share by its own cosine, so no crown leaves the ground's light as it was.)
    let sun_up = star.w > 0.5 && (mu_s > 0.02 || dot(normal, s) > 0.0);
    let ground_cos = select(0.0, max(dot(normal, s), 0.0), star.w > 0.5);
    // The seen crowns' direct light: the bake's (their own leaves' shade) over the layer's sunlit share of them.
    let crown_direct = crowns * e * (sunlit.x / max(seen, 1.0e-4));
    // (The sky light takes no canopy's occlusion — neither the crowns' nor the ground's: the meshes nearer the eye take none,
    // and the two are one view (B27; MEASURED 2026-11-27: with it the far canopy read far darker than the same trees drawn
    // near). The direct light keeps the crowns' shade on each other and on the ground: the meshes cast theirs.)
    let crown_ambient = crowns * sky;
    let direct = ground * ground_cos * sunlit.y * lit + seen * crown_direct;
    let ambient = ground * occ * floor_sky + seen * crown_ambient;
    let all = as_gbuffer(albedo, direct, ambient, normalize(mix(normal, up, seen)), up, s, sun_up, p_v);
    let only = as_gbuffer(crowns, crown_direct, crown_ambient, up, up, s, star.w > 0.5 && mu_s > 0.02, 0.0);
    return CanopyTerm(all, only, clamp(floor_sky / max(p_v, 1.0e-4), 0.0, 1.0));
}

// ★★ THE LAW'S OWN CROWNS PAST THE MESHES (T2f, B299 "Crown pattern next"; the forest design §4.3's crowns splatted): each
// trees' tile's crowns rasterised on its worker (`try_trees::crown_raster`) and read here through the face chart's local
// linear map round the eye. A view ray marched down through the crowns' surface finds the first crown or the ground; a crown
// takes its kind's baked albedo, its own cap's normal and the leaves' share of the light inside a crown (the bake's overhead
// E against a sphere's mean cosine 2/3), and the sun a march toward it lets through; the ground its own light under the same
// march. A tree still drawn as a mesh (its own draw under the handover's keep share) is skipped.

// The crown tiles' side in cells (`try_trees::CROWN_TILE_TEXELS`), the ring's side (`CROWN_RING`), the raster's top (m).
const CROWN_TILE: f32 = 128.0;
// The impostors' side, texels (`try_trees::IMPOSTOR_SIDE`).
const IMPOSTOR_SIDE: u32 = 128u;
const CROWN_RING_SIDE: i32 = 24;
const CROWN_TOP: f32 = 64.0;
// The view march: its steps and its longest reach along the ground (m) — past it a grazing ray meets crowns it is not
// marched to (the term's mean holds there).
const CROWN_MARCH_STEPS: u32 = 16u;
const CROWN_MARCH_M: f32 = 90.0;
// The walk toward the star: through the crown layer alone (the ring's lowest crown base to its tallest top), cell by cell
// (B308: steps of 4 m from the ground cut a savanna's 1.5 m crowns' shadows into stamped copies), at most this many cells.
const CROWN_SUN_CELLS: u32 = 96u;

// The chart's cells of a drawn-world point `p` (from the eye), from the eye's tile's corner.
fn crown_uv(p: vec3<f32>) -> vec2<f32> {
    return crown_table.head.xy + vec2<f32>(dot(crown_table.jac_u.xyz, p), dot(crown_table.jac_v.xyz, p));
}

// ★ A CROWN'S IMPOSTOR at chart cells `uv`: the impostor's coordinates there (filtered: linear within a crown), its layer and
// whether held (the nearest texel's) — `w` nought where none.
fn crown_impostor_at(uv: vec2<f32>) -> vec4<f32> {
    let t = floor(uv / CROWN_TILE);
    let ti = crown_table.origin.y + i32(t.x);
    let tj = crown_table.origin.z + i32(t.y);
    let slot = u32(((ti % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE * CROWN_RING_SIDE
                   + ((tj % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE);
    let s = crown_table.slots[slot];
    if crown_table.origin.w != 1 || (s.w & 3) != 1 || s.x != ti || s.y != tj || s.z != crown_table.origin.x {
        return vec4<f32>(0.0);
    }
    let cell = uv - t * CROWN_TILE;
    let near = textureLoad(crown_impostor, vec2<i32>(clamp(floor(cell), vec2<f32>(0.0), vec2<f32>(CROWN_TILE - 1.0))),
                           i32(slot), 0);
    if near.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let f = textureSampleLevel(crown_impostor, detail_sampler, cell / CROWN_TILE, slot, 0.0);
    return vec4<f32>(f.x, f.y, near.z, 1.0);
}

// The crowns at chart cells `uv`: (cover, top m, centre m) filtered, the nearest texel's keep draw (64ths) and species group;
// `held` false where its tile is not here.
struct CrownTexel {
    v: vec3<f32>,
    draw: u32,
    group: u32,
    held: bool,
}
fn crown_texel(uv: vec2<f32>) -> CrownTexel {
    let t = floor(uv / CROWN_TILE);
    let ti = crown_table.origin.y + i32(t.x);
    let tj = crown_table.origin.z + i32(t.y);
    let slot = u32(((ti % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE * CROWN_RING_SIDE
                   + ((tj % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE);
    let s = crown_table.slots[slot];
    if crown_table.origin.w != 1 || (s.w & 3) != 1 || s.x != ti || s.y != tj || s.z != crown_table.origin.x {
        return CrownTexel(vec3<f32>(0.0), 0u, 0u, false);
    }
    let cell = uv - t * CROWN_TILE;
    let v = textureSampleLevel(crown_tiles, detail_sampler, cell / CROWN_TILE, slot, 0.0);
    let near = textureLoad(crown_tiles, vec2<i32>(clamp(floor(cell), vec2<f32>(0.0), vec2<f32>(CROWN_TILE - 1.0))),
                           i32(slot), 0);
    let word = u32(round(near.z * 255.0));
    // (The heights premultiplied by the cell's cover, `try_trees::crown_raster`: the filtered ones over the filtered cover.)
    let per = CROWN_TOP / max(v.x, 1.0e-3);
    return CrownTexel(vec3<f32>(v.x, v.y * per, v.w * per), word >> 2u, word & 3u, true);
}

// The crown shell at `uv` where its tree is not a mesh at the keep share `keep`: (its base, its top, its cover, its group); a
// cover of nought where none.
fn crown_shell(uv: vec2<f32>, keep: f32) -> vec4<f32> {
    let c = crown_texel(uv);
    if !c.held || c.v.x < 0.5 {
        return vec4<f32>(0.0);
    }
    // The handover: the tree whose own draw stands under the share kept is a mesh (`try_trees::lod_of`, the same 64ths).
    if (f32(c.draw) + 0.5) / 64.0 < keep {
        return vec4<f32>(0.0);
    }
    let top = c.v.y;
    let base = max(2.0 * c.v.z - top, 0.0);
    return vec4<f32>(base, top, c.v.x, f32(c.group));
}

// [`crown_shell`] at the nearest texel alone (one read: the marches'; the hit's shading reads the filtered shell).
fn crown_shell_near(uv: vec2<f32>, keep: f32) -> vec4<f32> {
    let t = floor(uv / CROWN_TILE);
    let ti = crown_table.origin.y + i32(t.x);
    let tj = crown_table.origin.z + i32(t.y);
    let slot = u32(((ti % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE * CROWN_RING_SIDE
                   + ((tj % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE);
    let s = crown_table.slots[slot];
    if crown_table.origin.w != 1 || (s.w & 3) != 1 || s.x != ti || s.y != tj || s.z != crown_table.origin.x {
        return vec4<f32>(0.0);
    }
    let cell = uv - t * CROWN_TILE;
    let v = textureLoad(crown_tiles, vec2<i32>(clamp(floor(cell), vec2<f32>(0.0), vec2<f32>(CROWN_TILE - 1.0))),
                        i32(slot), 0);
    let word = u32(round(v.z * 255.0));
    if v.x < 0.5 || (f32(word >> 2u) + 0.5) / 64.0 < keep {
        return vec4<f32>(0.0);
    }
    let per = CROWN_TOP / max(v.x, 1.0e-3);
    let top = v.y * per;
    return vec4<f32>(max(2.0 * v.w * per - top, 0.0), top, v.x, f32(word & 3u));
}

// Whether a point at height `h` lies inside a crown's shell `c`.
fn in_crown(c: vec4<f32>, h: f32) -> bool {
    return c.z > 0.5 && h >= c.x && h <= c.y;
}

// Whether the sun reaches a point `h` metres over the ground at chart cells `uv` past the crowns (one) or not.
fn crown_sun(uv: vec2<f32>, h: f32, up: vec3<f32>, s: vec3<f32>, keep: f32) -> f32 {
    let mu_s = dot(up, s);
    if mu_s <= 0.02 {
        return 0.0;
    }
    let sh = s - up * mu_s;
    let len = length(sh);
    if len < 1.0e-4 {
        return 1.0;
    }
    let duv = vec2<f32>(dot(crown_table.jac_u.xyz, sh), dot(crown_table.jac_v.xyz, sh)) / len;
    // ★ THE MARCH CLIMBS PAST THE RING'S TALLEST CROWN (the woodland's floor, MEASURED 2026-11-27: a march of 40 m along the
    // ground stopped 11 m up under a 15° star, so the pattern's floor stood sunlit where the meshes' crowns shade it — 1.6×
    // the meshes' light): its reach along the ground the tallest top's rise over the star's slope.
    let top = max(crown_table.jac_u.w, h);
    let reach = (top - h) * len / mu_s;
    // ★ THROUGH THE CROWN LAYER ALONE, CELL BY CELL (B308): from where the ray reaches the ring's lowest crown base, the ray
    // walks the raster's cells (a 2-D DDA) and each cell's column is tested against the heights the ray spans INSIDE it —
    // sampled in steps, a savanna's small opaque crowns (1.5–2 m) fell between the samples and their shadows read as combs (a
    // quarter-cell step cured it at +8.5 ms on the savanna's view; the walk costs a cell step's).
    let start = max(crown_table.jac_v.w - h, 0.0) * len / mu_s;
    let span = max(reach - start, 0.0);
    let rise = mu_s / len;
    let p0 = uv + duv * start;
    var cell = floor(p0);
    let step_c = vec2<f32>(select(-1.0, 1.0, duv.x >= 0.0), select(-1.0, 1.0, duv.y >= 0.0));
    let inv = vec2<f32>(1.0 / max(abs(duv.x), 1.0e-6), 1.0 / max(abs(duv.y), 1.0e-6));
    // Metres along the ray to the next cell edge on each axis, and between edges.
    var t_next = vec2<f32>(
        select(p0.x - cell.x, cell.x + 1.0 - p0.x, duv.x >= 0.0) * inv.x,
        select(p0.y - cell.y, cell.y + 1.0 - p0.y, duv.y >= 0.0) * inv.y,
    );
    var t = 0.0;
    var lit = 1.0;
    // ★ EACH CROWN SHADES ONCE: its identity its cells' word (its keep draw and group, `try_trees::crown_raster`: two
    // neighbours share one 1 time in 256); a crown shades when the ray enters another than the last.
    var last_id = 0xffffffffu;
    // (From the point itself — a crown's own surface, over the lowest base — its own cell is no shade.)
    var skip = start <= 0.0;
    for (var n = 0u; n < CROWN_SUN_CELLS; n++) {
        let t_out = min(min(t_next.x, t_next.y), span);
        // ★ An empty cell (its nearest texel holds no crown) is passed with one read; a cell that holds one is sampled four
        // times along the ray's crossing (each its crown filtered there, the heights the ray spans in its quarter): the
        // quarter-cell march's picture where crowns stand, a cell walk's cost where they do not.
        if !skip && crown_cell_held(cell + vec2<f32>(0.5)) {
            if h + (start + t) * rise > top {
                break;
            }
            // (Samples by the crossing's length in cells — a quarter cell each, one to four: a corner's short crossing needs one.)
            let quarters = u32(clamp(ceil((t_out - t) * length(duv) * 4.0), 1.0, 4.0));
            for (var q = 0u; q < quarters; q++) {
                let a = t + (t_out - t) * f32(q) / f32(quarters);
                let b = t + (t_out - t) * f32(q + 1u) / f32(quarters);
                let lo = h + (start + a) * rise;
                let hi = h + (start + b) * rise;
                let ct = crown_texel(p0 + duv * (0.5 * (a + b)));
                if !(ct.held && ct.v.x >= 0.5 && (f32(ct.draw) + 0.5) / 64.0 >= keep) {
                    continue;
                }
                let c = vec3<f32>(max(2.0 * ct.v.z - ct.v.y, 0.0), ct.v.y, ct.v.x);
                let id = ct.draw * 4u + ct.group;
                // A crown entered passes the sun by its kind's open share (the bake's), its edge by its filtered cover.
                // (Each crown its opaque equivalent, `try_trees::crown_raster`: its holes are in its smaller radius, so the
                // sun it passes is its leaves' own — their transmittance by band (B302 item 3,
                // `vd_client::substance::LEAF_TRANSMITTANCE`) times the leaves' colour, its luminance. MEASURED in the descent's
                // renders, 2026-11-27: without it the gaps under the crowns read navy-black.)
                if hi >= c.x && lo <= c.y && id != last_id {
                    last_id = id;
                    let kind = 2u + (id & 3u);
                    let tau = select(vec3<f32>(0.32, 0.35, 0.086), vec3<f32>(1.10, 1.09, 0.0), kind >= 4u);
                    let leaf = dot(tau * crown_look(kind, vec2<f32>(0.0, 0.0)).rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                    lit *= 1.0 - smoothstep(0.5, 1.0, c.z) * (1.0 - leaf);
                }
            }
        }
        skip = false;
        // (Past a hundredth of the light nothing more shows.)
        if t_out >= span || lit < 0.01 {
            break;
        }
        t = t_out;
        if t_next.x < t_next.y {
            cell.x += step_c.x;
            t_next.x += inv.x;
        } else {
            cell.y += step_c.y;
            t_next.y += inv.y;
        }
    }
    return lit;
}

// ★ HOW FAR THE NEAR TREES' TILE AT CHART CELLS `uv` HAS COME IN (B372; 2026-12-12): nought where it is not built, else its fade —
// its slot marked one with its crowns' raster, two without, and ★ four times its fade's remainder over SLOT_FADE_STEPS on top
// (`try_trees::crown_table_bytes`, `try_trees::tile_fade`: the trees come in over the arrival ramp), one once settled — the tile
// whose trees draw the place within the crowns' pattern's reach (the meshes, the near pictures and the pattern all come from it).
// The raster's readers take one alone (its two low bits).
const SLOT_FADE_STEPS: f32 = 1023.0;

fn near_tile_fade(uv: vec2<f32>) -> f32 {
    let t = floor(uv / CROWN_TILE);
    let ti = crown_table.origin.y + i32(t.x);
    let tj = crown_table.origin.z + i32(t.y);
    let slot = u32(((ti % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE * CROWN_RING_SIDE
                   + ((tj % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE);
    let sl = crown_table.slots[slot];
    let built = crown_table.origin.w == 1 && sl.w >= 1 && sl.x == ti && sl.y == tj && sl.z == crown_table.origin.x;
    return select(0.0, 1.0 - f32(sl.w >> 2u) / SLOT_FADE_STEPS, built);
}

// Whether a raster cell at chart cells `uv` holds a crown, by its nearest texel (or a neighbour's filtered edge: one read).
fn crown_cell_held(uv: vec2<f32>) -> bool {
    let t = floor(uv / CROWN_TILE);
    let ti = crown_table.origin.y + i32(t.x);
    let tj = crown_table.origin.z + i32(t.y);
    let slot = u32(((ti % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE * CROWN_RING_SIDE
                   + ((tj % CROWN_RING_SIDE) + CROWN_RING_SIDE) % CROWN_RING_SIDE);
    let sl = crown_table.slots[slot];
    if crown_table.origin.w != 1 || (sl.w & 3) != 1 || sl.x != ti || sl.y != tj || sl.z != crown_table.origin.x {
        return false;
    }
    let cell = uv - t * CROWN_TILE;
    let v = textureLoad(crown_tiles, vec2<i32>(clamp(floor(cell), vec2<f32>(0.0), vec2<f32>(CROWN_TILE - 1.0))),
                        i32(slot), 0);
    return v.x > 0.0;
}


struct CrownPattern {
    light: CanopyLight,
    // The share the pattern stands for: nought where its tile is not here, else the crown layer its march climbs through
    // (a grazing ray marched its reach along the ground climbs only part of the crowns' height; the term's mean the rest).
    held: f32,
}

// The crowns' height a march must climb through to stand whole (m; the tall canopy's tops).
const CROWN_LAYER_M: f32 = 30.0;


// The pixel's crowns or ground by the view march: `p` the ground point from the eye, the ground's own light `ground`, `occ`,
// `lit`, `normal`, `up`, `star`, the share of trees kept as meshes there `keep`, the texel's crowns' cover `cover`.
fn crown_pattern(p: vec3<f32>, ground: vec3<f32>, occ: f32, lit: f32, normal: vec3<f32>, up: vec3<f32>, star: vec4<f32>,
                 keep: f32, cover: f32, foot: f32) -> CrownPattern {
    let v = normalize(-p);
    let mu_v = clamp(dot(up, v), 0.02, 1.0);
    let vh = v - up * dot(up, v);
    let vlen = max(length(vh), 1.0e-4);
    let uv0 = crown_uv(p);
    if !crown_texel(uv0).held {
        return CrownPattern(CanopyLight(ground, occ, lit, normal, 1.0), 0.0);
    }
    let duv = vec2<f32>(dot(crown_table.jac_u.xyz, vh), dot(crown_table.jac_v.xyz, vh)) / vlen;
    // From where the ray stands at the crowns' top (or the march's reach) down to the ground: a crown's shell the first.
    let start = min(CROWN_TOP * vlen / mu_v, CROWN_MARCH_M);
    let climbed = clamp(start * mu_v / vlen / CROWN_LAYER_M, 0.0, 1.0);
    // A step about a cell along the ground, the march's steps at most.
    let steps = u32(clamp(ceil(start / (1.5 * crown_table.head.w)), 4.0, f32(CROWN_MARCH_STEPS)));
    var hit = -1.0;
    var outside = start;
    for (var k = 0u; k <= steps; k++) {
        let along = start * (1.0 - f32(k) / f32(steps));
        let shell = crown_shell_near(uv0 + duv * along, keep);
        let inside = in_crown(shell, along * mu_v / vlen);
        if inside {
            // Refined between the last point outside and this one inside.
            var a = outside;
            var b = along;
            // (The edge on the FILTERED shell — the cover's half level between the cells, no 2 m squares — and a coarse hit
            // the filtered shell does not hold is passed by.)
            if !in_crown(crown_shell(uv0 + duv * b, keep), b * mu_v / vlen) {
                outside = along;
                continue;
            }
            for (var r = 0u; r < 4u; r++) {
                let m = 0.5 * (a + b);
                if in_crown(crown_shell(uv0 + duv * m, keep), m * mu_v / vlen) {
                    b = m;
                } else {
                    a = m;
                }
            }
            // ★ THE CROWNS ARE THEIR OPAQUE EQUIVALENTS (`try_trees::crown_raster`: each a solid sphere of radius `r·√k`, so the
            // floor's gap is the law's at every view): the ray stops on the first it enters.
            hit = b;
            break;
        } else {
            outside = along;
        }
    }
    let s = normalize(star.xyz);
    let sun_up = star.w > 0.5;
    if hit < 0.0 {
        // The ground: its own light under the crowns' shade (its sky the near ground's: the meshes' ground takes no canopy's
        // occlusion, and the two must meet).
        let sun = select(0.0, crown_sun(uv0, 0.0, up, s, keep), sun_up);
        return CrownPattern(CanopyLight(ground, occ, lit * sun, normal, 1.0), climbed);
    }
    let uvh = uv0 + duv * hit;
    let h = hit * mu_v / vlen;
    let c = crown_shell(uvh, keep);
    let kind = 2u + u32(c.w + 0.5);
    // The crown's own sphere's normal: its top's slope gives the way out from its stem and the sphere's radius; the hit's
    // height over the centre gives its rise.
    let tx = crown_shell(uvh + vec2<f32>(1.0, 0.0), keep).y - crown_shell(uvh - vec2<f32>(1.0, 0.0), keep).y;
    let ty = crown_shell(uvh + vec2<f32>(0.0, 1.0), keep).y - crown_shell(uvh - vec2<f32>(0.0, 1.0), keep).y;
    var g = 0.5 * (tx * crown_table.jac_u.xyz + ty * crown_table.jac_v.xyz);
    g = g - up * dot(up, g);
    let top_n = normalize(up - g);
    let centre = 0.5 * (c.x + c.y);
    let rise_top = max(dot(top_n, up), 0.1);
    let radius = max((c.y - centre) / rise_top, 0.5);
    let rise = clamp((h - centre) / radius, -1.0, 1.0);
    var out = -g;
    if length(out) < 1.0e-4 {
        out = vh / vlen;
    }
    let n = normalize(up * rise + normalize(out) * sqrt(max(1.0 - rise * rise, 0.0)));
    let gv = crown_grid(degrees(acos(mu_v)));
    let look = crown_look(kind, gv);
    let sky = crown_sky(kind, gv);
    // ★ THE CROWN'S LIGHT IS THE BAKE'S (its kind's E at this view and sun — its leaves' own shade, their translucency —
    // the same the term's mean reads, so the pattern and the mean agree past its reach), SHAPED by its own sphere: its
    // cosine to the star about the visible hemisphere's mean (`(2/3)·(v·s)` for a sphere seen along v).
    var e = 0.0;
    var shape = 1.0;
    let mu_s = dot(up, s);
    if sun_up && mu_s > 0.02 {
        let gs = crown_grid(degrees(acos(mu_s)));
        let shs = s - up * mu_s;
        var w0 = 0.5;
        if length(shs) > 1.0e-4 {
            w0 = 0.5 * (1.0 + dot(vh / vlen, normalize(shs)));
        }
        e = crown_direct(kind, gv, gs, w0);
        shape = clamp(1.0 + 0.75 * (dot(n, s) - (2.0 / 3.0) * dot(v, s)), 0.25, 1.75);
    }
    let sun = select(0.0, crown_sun(uvh, h, up, s, keep), sun_up);
    // ★ THE CROWN'S OWN LOOK (B301 item 5, its impostor baked from above by `crown_impostor.py`): its leaves' colours, where
    // they cover and where they face up. Where the crown's leaves leave a hole the eye meets its inner leaves — lit by the sun
    // through the outer ones (Beer through half the crown's opaque depth, `(1 − k)^{1/2}` of it) and by half its sky; the
    // outer leaves lift so the crown's mean stays the bake's (`k·f + (1 − k)·inner = 1`, k its kind's opacity from above);
    // each outer leaf takes the direct light by its own up-facing over the crown's mean. Read at the mip whose texel is the
    // pixel's footprint, so far crowns take their means. Without an impostor, the bake's mean alone.
    let k_own = clamp(crown_look(kind, vec2<f32>(0.0, 0.0)).w, 0.05, 0.99);
    let inner_d = sqrt(1.0 - k_own);
    let inner_a = 0.5;
    var albedo = look.rgb;
    var f_d = 1.0;
    var f_a = 1.0;
    let imp = crown_impostor_at(uvh);
    // (The bench's switch 2097152: the pattern's crowns without their impostors' look — the bake's mean alone.)
    if imp.w > 0.5 && (u32(fade.surface.z) & 2097152u) == 0u {
        let layer = u32(imp.z + 0.5);
        let span = max(2.0 * radius / sqrt(k_own), 0.5);
        let lod = log2(max(foot * f32(IMPOSTOR_SIDE) / span, 1.0));
        let a = textureSampleLevel(impostor_albedo, detail_sampler, imp.xy, layer, lod);
        let nm = textureSampleLevel(impostor_normal, detail_sampler, imp.xy, layer, lod);
        let cover_i = clamp(a.a, 0.0, 1.0);
        if cover_i > 0.02 {
            albedo = a.rgb / cover_i;
        }
        let up_share = clamp(nm.a * 2.0 / max(cover_i, 1.0e-3), 0.0, 2.0);
        let outer_d = (1.0 - (1.0 - k_own) * inner_d) / k_own;
        let outer_a = (1.0 - (1.0 - k_own) * inner_a) / k_own;
        f_d = mix(inner_d, outer_d * up_share, cover_i);
        f_a = mix(inner_a, outer_a, cover_i);
    }
    // (The bench's switch 16777216: the pattern's crowns without their spheres' shape — the bake's mean light.)
    let shaped = select(shape, 1.0, (u32(fade.surface.z) & 16777216u) != 0u);
    let light = as_gbuffer(albedo, albedo * e * shaped * sun * f_d, albedo * sky * f_a, n, up, s,
                           sun_up && mu_s > 0.02, 0.0);
    return CrownPattern(light, climbed);
}

// ★ THE CANOPY AT A PIXEL (T2a): the crowns' cover and its broad-leaf share, filtered, the species group's code and (B302) the
// stand's trunk space over its crowns' depth (`vd_client::substance::TRUNK_SPACE_MAX` the byte's whole); nought where the slot
// holds no words.
const TRUNK_SPACE_MAX: f32 = 4.0;
// ★ THE SHRUBS' BAND (B321) — the same numbers as `try_trees::shrub_keep`'s (a test holds them equal): a shrub `h` tall is
// `SHRUB_PX_PER_H_OVER_D·h/d` pixels at the reference view, drawn to its three-pixel distance, thinned from its handover's share.
const SHRUB_PX_PER_H_OVER_D: f32 = 869.1;
const SHRUB_LAST_PX: f32 = 3.0;
const SHRUB_HANDOVER_FROM: f32 = 0.4;
fn canopy_word(corner: vec2<f32>, place: vec2<f32>, page: u32) -> vec4<f32> {
    let s = (place + 0.5) / MATERIAL_STEP + 1.0;
    let t = vec2<i32>(corner * MATERIAL_TEXELS + clamp(floor(s), vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
    if textureLoad(material_c, t, i32(page), 0).a < 0.5 {
        return vec4<f32>(0.0);
    }
    let uv = (corner * MATERIAL_TEXELS + s) / (f32(DETAIL_SLOTS_ROW) * MATERIAL_TEXELS);
    let f = textureSampleLevel(material_e, detail_sampler, uv, page, 0.0);
    // The crowns' species group at the nearest texel (a code, never filtered): one more than the group, nought none.
    let code = round(textureLoad(material_e, t, i32(page), 0).b * 255.0);
    // ★ The crowns' cover at the piece's own columns where the fine plants word holds it (B359), and their kind at the
    // nearest column (a code, never filtered) where that column is written.
    let fp = fine_plants(corner, place, page);
    let ft = vec2<i32>(corner * FINE_PLANTS_TEXELS + clamp(floor(place + 1.5), vec2<f32>(0.0),
                                                           vec2<f32>(FINE_PLANTS_TEXELS - 1.0)));
    let fg = textureLoad(material_g, ft, i32(page), 0);
    let kind = select(code, f32(u32(round(fg.b * 255.0)) & (FINE_LINE_FLAG - 1u)), fg.a > 0.5);
    return vec4<f32>(mix(f.r, fp.x, fp.z), f.g, kind, f.a * TRUNK_SPACE_MAX);
}

// ★ THE CROWNS' KINDS ROUND A PIXEL (2026-12-10, ruling B233; B377's stair-steps — MEASURED by the bench's paint on the descent: the
// term's look stepped along the rung-7 material texels' lines, ~500 m, where the kind code read at the NEAREST texel changed while the
// cover and the share were filtered): the codes of the four texels the filter reads (the fine word's four columns where it is
// written), each with its bilinear weight and its own share. `a` the code holding the most weight and its share `ya`; `b` the next
// code's, its share `yb` and its weight `wb` over the two (nought where one code holds them all, or the other is a shrub's).
struct CanopyKinds {
    a: f32,
    ya: f32,
    b: f32,
    yb: f32,
    wb: f32,
}
fn canopy_kinds(corner: vec2<f32>, place: vec2<f32>, page: u32, word: vec4<f32>) -> CanopyKinds {
    var codes = array<f32, 4>(word.z, word.z, word.z, word.z);
    var ys = array<f32, 4>(word.y, word.y, word.y, word.y);
    var ws = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let ft = vec2<i32>(corner * FINE_PLANTS_TEXELS + clamp(floor(place + 1.5), vec2<f32>(0.0),
                                                           vec2<f32>(FINE_PLANTS_TEXELS - 1.0)));
    if textureLoad(material_g, ft, i32(page), 0).a > 0.5 {
        // The fine word's columns (centres at `i + ½` of `place + 1`): their kinds, the material texels' share.
        let q = place + 1.0;
        let i0 = floor(q);
        let f = q - i0;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let o = vec2<f32>(f32(k & 1u), f32(k >> 1u));
            let c = vec2<i32>(corner * FINE_PLANTS_TEXELS + clamp(i0 + o, vec2<f32>(0.0), vec2<f32>(FINE_PLANTS_TEXELS - 1.0)));
            let g = textureLoad(material_g, c, i32(page), 0);
            if g.a > 0.5 {
                codes[k] = f32(u32(round(g.b * 255.0)) & (FINE_LINE_FLAG - 1u));
                let w = mix(1.0 - f, f, o);
                ws[k] = w.x * w.y;
            }
        }
    } else {
        // The material texels (centres at `i + ½` of `s`): each written texel's code and share.
        let s = (place + 0.5) / MATERIAL_STEP + 1.0 - 0.5;
        let i0 = floor(s);
        let f = s - i0;
        for (var k = 0u; k < 4u; k = k + 1u) {
            let o = vec2<f32>(f32(k & 1u), f32(k >> 1u));
            let t = vec2<i32>(corner * MATERIAL_TEXELS + clamp(i0 + o, vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
            if textureLoad(material_c, t, i32(page), 0).a > 0.5 {
                let e = textureLoad(material_e, t, i32(page), 0);
                codes[k] = round(e.b * 255.0);
                ys[k] = e.g;
                let w = mix(1.0 - f, f, o);
                ws[k] = w.x * w.y;
            }
        }
    }
    // Each distinct code's weight and its weighted share; the two heaviest. ★ A TEXEL WITH NO STAND (code nought) HAS NO VOTE
    // (2026-12-14, B233): its share of the crowns is its cover's, nought, already blended in the filtered cover — so the crowns
    // beside it are their neighbours' kind, thinning with the cover, never a kind called none switched on the texels' midline.
    // (Built while chasing the 3 000 km stair-steps, whose cause was another — the far design note §11; kept for its own reason.)
    var best = CanopyKinds(word.z, word.y, word.z, word.y, 0.0);
    var wa = 0.0;
    var wbest = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        var w = 0.0;
        var y = 0.0;
        for (var j = 0u; j < 4u; j = j + 1u) {
            if codes[j] == codes[k] {
                w = w + ws[j];
                y = y + ws[j] * ys[j];
            }
        }
        if w <= 0.0 || codes[k] < 0.5 {
            continue;
        }
        y = y / w;
        if w > wa {
            if wa > 0.0 && codes[k] != best.a {
                best.b = best.a;
                best.yb = best.ya;
                wbest = wa;
            }
            best.a = codes[k];
            best.ya = y;
            wa = w;
        } else if codes[k] != best.a && w > wbest {
            best.b = codes[k];
            best.yb = y;
            wbest = w;
        }
    }
    // (A shrub's code beside a tree's draws by the nearest alone: their bands differ — `SHRUB_HANDOVER_FROM`.)
    if wbest > 0.0 && (code_a(best.a) > 4.5) == (code_a(best.b) > 4.5) {
        best.wb = wbest / (wa + wbest);
    }
    return best;
}
fn mix_canopy_light(x: CanopyLight, y: CanopyLight, w: f32) -> CanopyLight {
    return CanopyLight(mix(x.paint, y.paint, w), mix(x.occlusion, y.occlusion, w), mix(x.lit, y.lit, w),
                       normalize(mix(x.normal, y.normal, w)), mix(x.ground_seen, y.ground_seen, w));
}

// ★ THE GRASS'S WORD at a fragment (the share of the cover, the open green), filtered; nought where the slot holds no words.
fn grass_word(corner: vec2<f32>, place: vec2<f32>, page: u32) -> vec2<f32> {
    let s = (place + 0.5) / MATERIAL_STEP + 1.0;
    let t = vec2<i32>(corner * MATERIAL_TEXELS + clamp(floor(s), vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
    if textureLoad(material_c, t, i32(page), 0).a < 0.5 {
        return vec2<f32>(0.0);
    }
    let uv = (corner * MATERIAL_TEXELS + s) / (f32(DETAIL_SLOTS_ROW) * MATERIAL_TEXELS);
    return textureSampleLevel(material_f, detail_sampler, uv, page, 0.0).rg;
}

// ★ THE GRASS'S BAND — the same numbers as `tree_pass.wesl`'s and `try_grass`'s (a test holds them equal): a clump `h` tall is
// `GRASS_PX_PER_H_OVER_D·h/d` pixels at the reference view; kept with the chance `1 − smoothstep(d₀, d₁)` to its 12 px distance (B312).
const GRASS_PX_PER_H_OVER_D: f32 = 869.1;
const GRASS_LAST_PX: f32 = 12.0;
const GRASS_BAND_FROM: f32 = 0.5;
// The grass's law colour (`vd_client::substance::PLANT_LAW_COLOUR`'s grass: USGS splib07a Lawn_Grass GDS91), linear.
const GRASS_LAW_COLOUR: vec3<f32> = vec3<f32>(0.060, 0.081, 0.028);
// ★ THE STRAW (B315; `tree_pass.wesl`'s same constant): the dry grass's colour over the green lawn's by band.
const GRASS_DRY_OVER_GREEN: vec3<f32> = vec3<f32>(3.8108, 1.9082, 2.4357);
// The share of the clumps' seen colour their green texels hold (the law tool's soft weight over the library's six textures,
// `grass_law2.py`: 0.42, 0.58, 0.38, 0.59, 0.90, 0.28 — their mean), the part that turns to straw out of season.
const GRASS_LEAFY_SHARE: f32 = 0.525;

// ★ THE GREEN SHARE AT A PIXEL (2026-12-14, B233: no straight line between kinds of ground at any rung): each of the four texels
// round it its own green share at the season ([`grass_green_at`] on its bits), bilinear between them — the straw grows in across
// a texel, never along the texels' grid as the nearest texel's bits drew it. (Built while chasing the 3 000 km stair-steps, whose
// cause was another — the far design note §11; kept for its own reason.) One with no season.
fn grass_green_blend(corner: vec2<f32>, place: vec2<f32>, page: u32, season: f32, n: f32) -> f32 {
    if n < 0.5 {
        return 1.0;
    }
    let s = (place + 0.5) / MATERIAL_STEP + 1.0;
    let x = s - 0.5;
    let i0 = floor(x);
    let f = x - i0;
    var sum = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let o = vec2<f32>(f32(j & 1u), f32(j >> 1u));
        let w = select(1.0 - f.x, f.x, (j & 1u) == 1u) * select(1.0 - f.y, f.y, (j >> 1u) == 1u);
        let tt = vec2<i32>(corner * MATERIAL_TEXELS + clamp(i0 + o, vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
        let word = textureLoad(material_f, tt, i32(page), 0);
        let bits = u32(round(word.b * 255.0)) + 256u * u32(round(word.a * 255.0));
        sum += w * grass_green_at(bits, season, n);
    }
    return sum;
}

// The green share at the season (as `tree_pass.wesl`'s `grass_green_at`): the bits at the place among `n` seasons, linear
// between the two centres round it; one with no season.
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

// ★ THE GRASS'S FOLD (the grass design §2.4, B227, B311 "no strict line … also for the far view"): the cover's mean colour with
// its grass share drawn as the clumps leave it — the sward (the grass's footprint `q/g` of the cover, Cai's green `g` within it,
// its leaf area `L = −2·ln(1 − g)` at his `k` ½) seen through the view's gap `(1 − g)^(1/μ)` and the clumps kept with the
// chance `k(d)` by the Boolean law: the texture draws `q/g·(1 − (1 − g)^((1 − k)/μ))`, so near the eye (k one) the ground
// under the clumps shows its soil, past their 3 px distance (k nought) the whole sward at the view's angle — at a grazing
// view nearly its whole footprint, from above its nadir share. The rest of the cover keeps its own colour.
fn grass_fold(cover: vec3<f32>, word: vec2<f32>, d: f32, mu: f32) -> vec3<f32> {
    let q = clamp(word.x, 0.0, 1.0);
    let g = clamp(word.y, 0.0, 0.999);
    if q < 1.0e-3 || g < 1.0e-3 {
        return cover;
    }
    // ★ With the grass term's bake held (B312), the cover keeps its non-grass colour: the term draws the sward the clumps leave.
    if fade.grass[0].x > 0.5 {
        return max((cover - q * GRASS_LAW_COLOUR) / max(1.0 - q, 1.0e-3), vec3<f32>(0.0));
    }
    let h = 0.5 * pow(-2.0 * log(1.0 - g), 2.0 / 3.0);
    let d1 = GRASS_PX_PER_H_OVER_D * h / GRASS_LAST_PX;
    let k = 1.0 - smoothstep(GRASS_BAND_FROM * d1, d1, d);
    let footprint = min(q / g, 1.0);
    let drawn = footprint * (1.0 - pow(1.0 - g, (1.0 - k) / max(mu, 0.02)));
    let rest = max((cover - q * GRASS_LAW_COLOUR) / max(1.0 - q, 1.0e-3), vec3<f32>(0.0));
    return max(cover + (drawn - q) * (GRASS_LAW_COLOUR - rest), vec3<f32>(0.0));
}

// ★ THE GRASS TERM'S TABLE (B312, `try_grass::grass_words`): a green's (index `gi`, −1 the open ground) and view index's seven.
fn grass_slot(gi: i32, vi: u32, slot: u32) -> vec4<f32> {
    if gi < 0 {
        // The open ground: no blades; the soil sees the whole sky and the sun at its own cosine (filled in by the caller).
        return vec4<f32>(0.0);
    }
    return fade.grass[2u + (u32(gi) * 5u + min(vi, 4u)) * 7u + slot];
}
// A value `k` of a green and view's seven (each slot four values).
fn grass_value(gi: i32, vi: u32, k: u32) -> f32 {
    let v = grass_slot(gi, vi, k / 4u);
    return pick4f(v, k % 4u);
}

// The sward at a green `g_t` (the texture's share of it) and view grid point `gv`: the seen blades' colour and cover, their sky
// and the seen soil's sky.
struct GrassLook {
    albedo: vec3<f32>,
    cover: f32,
    sky: f32,
    soil_sky: f32,
}
fn grass_green_grid(g: f32) -> vec3<f32> {
    // (index below, index above, weight): −1 the open ground at nought green.
    let gs = fade.grass[1];
    if g <= gs.x {
        return vec3<f32>(-1.0, 0.0, g / gs.x);
    }
    if g <= gs.y {
        return vec3<f32>(0.0, 1.0, (g - gs.x) / (gs.y - gs.x));
    }
    if g <= gs.z {
        return vec3<f32>(1.0, 2.0, (g - gs.y) / (gs.z - gs.y));
    }
    return vec3<f32>(2.0, 3.0, clamp((g - gs.z) / (gs.w - gs.z), 0.0, 1.0));
}
fn grass_look_at(gi: i32, vi: u32) -> GrassLook {
    if gi < 0 {
        return GrassLook(fade.grass[2u + vi * 7u].rgb, 0.0, 0.0, 1.0);
    }
    let a = grass_slot(gi, vi, 0u);
    let b = grass_slot(gi, vi, 1u);
    return GrassLook(a.rgb, a.w, b.x, b.y);
}
fn grass_look(g: f32, gv: vec2<f32>) -> GrassLook {
    let gg = grass_green_grid(g);
    let v0 = u32(gv.x);
    var out = GrassLook(vec3<f32>(0.0), 0.0, 0.0, 0.0);
    for (var a = 0u; a < 2u; a++) {
        for (var b = 0u; b < 2u; b++) {
            let wg = select(1.0 - gg.z, gg.z, a == 1u);
            let wv = select(1.0 - gv.y, gv.y, b == 1u);
            let l = grass_look_at(i32(select(gg.x, gg.y, a == 1u)), v0 + b);
            let w = wg * wv;
            // (The blades' colour weighted by their cover, so the open ground's row adds none.)
            out.albedo += w * l.albedo * l.cover;
            out.cover += w * l.cover;
            out.sky += w * l.sky * l.cover;
            out.soil_sky += w * l.soil_sky;
        }
    }
    out.albedo = out.albedo / max(out.cover, 1.0e-4);
    out.sky = out.sky / max(out.cover, 1.0e-4);
    return out;
}
// The blades' and the seen soil's direct light at a green, view and sun grid, `w0` the weight of the sun behind the eye.
fn grass_sun(g: f32, gv: vec2<f32>, gs: vec2<f32>, w0: f32, mu_s: f32) -> vec2<f32> {
    let gg = grass_green_grid(g);
    let v0 = u32(gv.x);
    let s0 = u32(gs.x);
    var e = 0.0;
    var soil = 0.0;
    var cover = 0.0;
    for (var a = 0u; a < 2u; a++) {
        let gi = i32(select(gg.x, gg.y, a == 1u));
        let wg = select(1.0 - gg.z, gg.z, a == 1u);
        for (var b = 0u; b < 2u; b++) {
            let wv = select(1.0 - gv.y, gv.y, b == 1u);
            for (var c = 0u; c < 2u; c++) {
                let ws = select(1.0 - gs.y, gs.y, c == 1u);
                let si = min(s0 + c, 4u);
                let w = wg * wv * ws;
                if gi < 0 {
                    // The open ground: its own cosine.
                    soil += w * mu_s;
                    continue;
                }
                let cv = grass_slot(gi, v0 + b, 0u).w;
                let eb = grass_value(gi, v0 + b, 6u + si);
                let ef = grass_value(gi, v0 + b, 11u + si);
                let sb = grass_value(gi, v0 + b, 16u + si);
                let sf = grass_value(gi, v0 + b, 21u + si);
                e += w * cv * mix(ef, eb, w0);
                cover += w * cv;
                soil += w * mix(sf, sb, w0);
            }
        }
    }
    return vec2<f32>(e / max(cover, 1.0e-4), soil);
}

// ★ THE MATERIAL WORDS AT THE NEAREST TEXEL ALONE (the relief's, which reads one kind a class): the colours, the exposure
// and the shares filtered, each class's pair its nearest kind whole. Today's paint where the slot holds no words.
// ★ THE ROCK RECORD'S BAND AT A TEXEL (S4a; `vd_client::outcrop::StructureMap`, `pack_bands`): the band whose contacts
// bracket the height `h` (metres over the ladder radius) — its coarse member's kind, its fine member's and the coarse share;
// unwritten where the texel holds no record (a world stored without it draws as before).
struct RecordRock {
    k1: i32,
    k2: i32,
    split: f32,
    written: bool,
}
fn record_rock(t: vec2<i32>, page: u32, h: f32) -> RecordRock {
    let k = textureLoad(structure_k, t, i32(page), 0);
    if (k.w & 0x80000000u) == 0u || h < -1.0e29 {
        return RecordRock(-1, -1, 1.0, false);
    }
    let c = textureLoad(structure_h, t, i32(page), 0);
    let band = u32(c.x < h) + u32(c.y < h) + u32(c.z < h) + u32(c.w < h);
    let word = select(select(k.z, k.y, band < 4u), k.x, band < 2u);
    let w = (word >> (16u * (band % 2u))) & 0xffffu;
    var split = f32((w >> 10u) & 63u) / 63.0;
    // ★ THE UNITS (S4c's look prototype; `ground_materials::unit_bins`): a bracketed band's own time coordinate cut into
    // `fade.surface.w` bins whose edges are unit tops with even odds, keyed by the band's age (`pack_bands`' fourth word); the
    // unit's rock is the coarse member where its own draw falls under the share, the fine member otherwise.
    let bins = u32(fade.surface.w);
    if bins > 0u && band >= 1u && band <= 3u {
        let age = (k.w >> (9u * (band - 1u))) & 511u;
        var lower = c[band - 1u];
        var upper = c[band];
        // Over the record's top (the drawn ground's hills over the column): still the top formation, its units continuing
        // upward at its own spacing — the time coordinate past one, read on the formation under the top contact.
        if upper > 1.0e8 && band >= 2u {
            upper = c[band - 1u];
            lower = c[band - 2u];
        }
        if age > 0u && upper > lower && upper < 1.0e8 && lower > -1.0e8 {
            let f = max((h - lower) / (upper - lower), 0.0);
            var bin = u32(f * f32(bins));
            for (var i = 0u; i < 16u; i = i + 1u) {
                if bin == 0u || (unit_key(age, bin, 1u) & 1u) == 1u {
                    break;
                }
                bin = bin - 1u;
            }
            let draw = f32(unit_key(age, bin, 2u) >> 8u) / 16777216.0;
            split = select(0.0, 1.0, draw < split);
        }
    }
    return RecordRock(i32(w & 31u), i32((w >> 5u) & 31u), split, true);
}
// The units' hash (PCG's output function over a 32-bit state) and a unit's key: its age, its bin and a salt (1: the boundary
// odds, 2: the rock's draw).
fn unit_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn unit_key(age: u32, bin: u32, salt: u32) -> u32 {
    return unit_hash(unit_hash((age * 2654435769u) ^ salt) ^ bin);
}
// ★ THE FINE PLANTS WORD (B359, `vd_client::substance::MaterialMap::g`): the crowns' cover of the ground and the bare rock's
// share at each piece column (the own level's grid), alpha one where written — read between the columns, unpremultiplied by
// the written share and blended over the material words' own by it (no edge where the 16 m level stops being held).
// ★ THE WORD'S BAND (the descent's wave, 2026-12-16; rulings B227, B233): the piece's whole share at the pixel (since 2026-12-17
// over its whole territory, `detail_whole(d)` times its arrival — the detail map's own `w`), set by the fragment before it reads a
// word; one elsewhere (its own words).
var<private> plants_whole: f32 = 1.0;

// ★ THE PLANTS WORD AS THE NEXT COARSER RUNG DRAWS IT (the descent's wave, 2026-12-16): the piece's words folded two by two — a
// coarser cell is a pair of the piece's columns along each axis (a piece's 62 columns start at an even global column), and the
// bilinear read at the pair's centre is their mean — read between the coarser cells' centres as the coarser piece reads its own.
// Premultiplied by the written share like the plane itself. MEASURED before: the plane held one word a column with no band, so
// every rung's edge was a step from its words to the coarser's — on the descent from 130 to 75 km the rung-8 ring's gully forests
// (256 m columns) swept outward over rung 9's (512 m) smooth ones, the network "loaded like a wave".
fn fine_plants_fold(corner: vec2<f32>, place: vec2<f32>, page: u32) -> vec4<f32> {
    let u = (place - 0.5) * 0.5;
    let i0 = floor(u);
    let f = u - i0;
    let rows = f32(DETAIL_SLOTS_ROW) * FINE_PLANTS_TEXELS;
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let o = vec2<f32>(f32(k & 1u), f32(k >> 1u));
        let p = 2.0 * (i0 + o) + 0.5;
        let wt = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y);
        acc += wt * textureSampleLevel(material_g, detail_sampler, (corner * FINE_PLANTS_TEXELS + p + 1.5) / rows, page, 0.0);
    }
    return acc;
}

fn fine_plants(corner: vec2<f32>, place: vec2<f32>, page: u32) -> vec3<f32> {
    let uv = (corner * FINE_PLANTS_TEXELS + place + 1.5) / (f32(DETAIL_SLOTS_ROW) * FINE_PLANTS_TEXELS);
    let g = textureSampleLevel(material_g, detail_sampler, uv, page, 0.0);
    let held = clamp(g.a, 0.0, 1.0);
    var bare = g.g / max(held, 1.0e-4);
    // ★ THE OUTCROP'S OWN LINE (ruling B363, `vd_client::ecotone::fine_potential_byte`): a column whose code carries the top bit
    // holds the 16 m law's soil potential about its bare line at the byte's half — the rock drawn inside the line, a narrow
    // edge (the ground's own crisp shape, never a texel's blurred share).
    let ft = vec2<i32>(corner * FINE_PLANTS_TEXELS + clamp(floor(place + 1.5), vec2<f32>(0.0),
                                                           vec2<f32>(FINE_PLANTS_TEXELS - 1.0)));
    let fl = textureLoad(material_g, ft, i32(page), 0);
    if fl.a > 0.5 && (u32(round(fl.b * 255.0)) & FINE_LINE_FLAG) != 0u {
        bare = smoothstep(0.5 - FINE_LINE_EDGE, 0.5 + FINE_LINE_EDGE, bare);
    }
    let own = vec3<f32>(g.r / max(held, 1.0e-4), bare, held);
    // ★ ACROSS THE PIECE'S FADE-OUT BAND (and over its arrival) the words go to the coarser rung's, as the detail map's normals do.
    if plants_whole >= 1.0 || !plants_band_on() {
        return own;
    }
    let c = fine_plants_fold(corner, place, page);
    let c_held = clamp(c.a, 0.0, 1.0);
    let coarse = vec3<f32>(c.r / max(c_held, 1.0e-4), c.g / max(c_held, 1.0e-4), c_held);
    return mix(coarse, own, plants_whole);
}

// The band's control (the before: each piece its own words to its edge): the bench's switch `VD_SURFACE_PARTS_OFF=4096`.
fn plants_band_on() -> bool {
    return (u32(fade.surface.z) & 4096u) == 0u;
}

// The fine plants word's line flag (`vd_client::ecotone::FINE_LINE_FLAG`) and the line's edge in the byte's units either side
// of its half (±0.12 of the soil potential: a narrow band beside the law's bare line).
const FINE_LINE_FLAG: u32 = 128u;
const FINE_LINE_EDGE: f32 = 0.03;
fn material_words_near(corner: vec2<f32>, place: vec2<f32>, page: u32, h: f32) -> MaterialWords {
    let today = MaterialWords(SOIL_ALBEDO, 0.0, ROCK_ALBEDO, 1.0, 1.0, KIND_ROCK_FACE, KIND_SOIL,
                              KindPair(i32(KIND_ROCK_FACE), i32(KIND_ROCK_FACE), 1.0),
                              KindPair(i32(KIND_SOIL), i32(KIND_SOIL), 1.0));
    let s = (place + 0.5) / MATERIAL_STEP + 1.0;
    let uv = (corner * MATERIAL_TEXELS + s) / (f32(DETAIL_SLOTS_ROW) * MATERIAL_TEXELS);
    let a = textureSampleLevel(material_a, detail_sampler, uv, page, 0.0);
    let b = textureSampleLevel(material_b, detail_sampler, uv, page, 0.0);
    let t = vec2<i32>(corner * MATERIAL_TEXELS + clamp(floor(s), vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
    let c = textureLoad(material_c, t, i32(page), 0);
    if c.a < 0.5 || (u32(fade.surface.z) & 16u) != 0u {
        return today;
    }
    var rk = i32(round(c.g * 255.0));
    let ck = i32(round(c.b * 255.0));
    var rock = b.rgb;
    // ★ THE ROCK RECORD (S4a): the band the pixel's own height stands in, its heavier member.
    let rr = record_rock(t, page, h);
    if rr.written {
        rk = select(rr.k2, rr.k1, rr.split >= 0.5);
        rock = layer_law(kind_layer(u32(rk)), b.rgb);
    }
    // ★ The bare rock at the piece's own columns where the fine plants word holds it (B359).
    let fp = fine_plants(corner, place, page);
    let exposure = mix(a.a, fp.y, fp.z);
    return MaterialWords(a.rgb, exposure, rock, b.a, c.r, u32(rk), u32(ck), KindPair(rk, rk, 1.0), KindPair(ck, ck, 1.0));
}

// ★★ THE RELIEF'S SHARED BLOCK — BEGIN (`ladder_fade_prepass.wesl` holds it word for word: `detail.rs`' test)
// ★ THE RELIEF'S BUFFER (the near-eye relief, R2; `relief.rs`): a header (the CPU's render pixel, the deepest hollow, the
// drawn reach, the star's angular diameter — B187), the frame's node records, each slot's column grid and base map.
@group(constants::MATERIAL_BIND_GROUP) @binding(113) var<storage, read> relief: array<vec4<f32>>;

// ★ THE SNOW'S DRIFTS (ruling B407; `snow_floor.rs`, Overcast's `drift.gdshaderinc`): the floor of half-metre cells round the
// eye — its header (the corner, the plane's two axes with each cell's metres, its up with the cells a side, the margin), then
// each cell's rise and share — and the ground raised by the drifted snow past Overcast's even layer, in every pass the ground
// draws, so a drift is the ground's own snow with no edge to float. Faded to nought over the floor's margin.
@group(constants::MATERIAL_BIND_GROUP) @binding(126) var<storage, read> drift: array<vec4<f32>>;

fn drift_cell(i: u32, j: u32) -> vec2<f32> {
    let k = j * u32(drift[3].w) + i;
    let v = drift[8u + k / 2u];
    return select(v.xy, v.zw, (k & 1u) == 1u);
}

// The drifted snow's rise at a render-space point (m): the four cells round it blended, faded over the margin; nought off it.
fn drift_rise(p: vec3<f32>) -> f32 {
    let corner = drift[0];
    if corner.w < 0.5 {
        return 0.0;
    }
    let n = drift[3].w;
    let q = p - corner.xyz;
    let x = dot(q, drift[1].xyz) / drift[1].w - 0.5;
    let y = dot(q, drift[2].xyz) / drift[2].w - 0.5;
    if x < 0.0 || y < 0.0 || x >= n - 1.0 || y >= n - 1.0 {
        return 0.0;
    }
    let i = u32(x);
    let j = u32(y);
    let f = vec2<f32>(x - f32(i), y - f32(j));
    let r = mix(
        mix(drift_cell(i, j).x, drift_cell(i + 1u, j).x, f.x),
        mix(drift_cell(i, j + 1u).x, drift_cell(i + 1u, j + 1u).x, f.x),
        f.y,
    );
    let edge = min(min(x, y), min(n - 1.0 - x, n - 1.0 - y));
    return r * clamp(edge / max(drift[4].x, 1.0), 0.0, 1.0);
}

// The rise a ground vertex takes (nought on water and on splats, which the drifts never reach).
@if((GROUND_SURFACE || LIGHT_CASTER || RELIEF) && !WATER_SURFACE && !SPLAT)
fn ground_drift(p: vec3<f32>) -> f32 {
    return drift_rise(p);
}
@if(!((GROUND_SURFACE || LIGHT_CASTER || RELIEF) && !WATER_SURFACE && !SPLAT))
fn ground_drift(p: vec3<f32>) -> f32 {
    return 0.0;
}
const RELIEF_SLOTS: u32 = 16u;
const RELIEF_MAX_NODES: u32 = 4096u;
const RELIEF_SIDE: u32 = 497u;
const RELIEF_GRID: u32 = 63u;
const RELIEF_PER_CELL: f32 = 8.0;
const RELIEF_QUADS: u32 = 32u;
const RELIEF_EDGE: f32 = 62.0;
// ★ A BASE SAMPLE NO RAY MET ON A MAP THAT MET NO GROUND AT ALL (`relief::MISSING`; elsewhere such a sample stands under
// the water, `vd_client::relief::fill_missing`).
const RELIEF_MISSING: f32 = 1.0e30;
// The octaves a layer's relief sums (`detail::RELIEF_VEC4S`' twelve spreads).
const RELIEF_OCTAVES: u32 = 12u;

// The bench's switch 1024 (`VD_SURFACE_PARTS_OFF`): the relief blinks — gone with rung 0's sink under it for four seconds,
// back for four, by the band table's clock (as switch 128 blinks the textured ground), so a pair of pictures or a price
// is read inside one login.
fn relief_blinked() -> bool {
    return (u32(fade.surface.z) & 1024u) != 0u && ((table.clock.x >> 12u) & 1u) == 1u;
}

// The first word of a slot's column grid, and of its base map.
fn relief_grid_at(slot: u32) -> u32 {
    return 1u + 2u * RELIEF_MAX_NODES + slot * 2u * RELIEF_GRID * RELIEF_GRID;
}

fn relief_heights_at(slot: u32) -> u32 {
    return relief_grid_at(RELIEF_SLOTS) + slot * ((RELIEF_SIDE * RELIEF_SIDE + 3u) / 4u);
}

// A vector's component by a run-time index, by selects.
fn pick4(v: vec4<f32>, i: u32) -> f32 {
    return select(select(select(v.w, v.z, i == 2u), v.y, i == 1u), v.x, i == 0u);
}

// A base map's sample `(i, j)`: the drawn ground's height over the reference radius, metres.
fn relief_sample(slot: u32, i: u32, j: u32) -> f32 {
    let k = j * RELIEF_SIDE + i;
    return pick4(relief[relief_heights_at(slot) + k / 4u], k % 4u);
}

// ★ THE BASE at a lattice point `at` of a slot's piece (cells, cell-centre coordinates): the column grid's point and radial
// bilinear between the whole points, the base map's height bilinear between its samples — the drawn ground there, in the
// reference piece's local frame (R1: within 0.5–2.5 mm of it at the 99.9th percentile).
struct ReliefBase {
    point: vec3<f32>,
    radial: vec3<f32>,
    // Whether a base sample under the point met no ground: the point is cut.
    cut: bool,
}

fn relief_base(slot: u32, at: vec2<f32>) -> ReliefBase {
    let g = clamp(floor(at), vec2<f32>(0.0), vec2<f32>(RELIEF_EDGE - 1.0));
    let f = at - g;
    let gi = vec2<u32>(g);
    let k00 = relief_grid_at(slot) + 2u * (gi.y * RELIEF_GRID + gi.x);
    let k10 = k00 + 2u;
    let k01 = k00 + 2u * RELIEF_GRID;
    let k11 = k01 + 2u;
    let p = mix(mix(relief[k00].xyz, relief[k10].xyz, f.x), mix(relief[k01].xyz, relief[k11].xyz, f.x), f.y);
    let r = normalize(mix(mix(relief[k00 + 1u].xyz, relief[k10 + 1u].xyz, f.x),
                          mix(relief[k01 + 1u].xyz, relief[k11 + 1u].xyz, f.x), f.y));
    let last = f32(RELIEF_SIDE - 1u);
    let s = clamp(at * RELIEF_PER_CELL, vec2<f32>(0.0), vec2<f32>(last));
    let s0 = min(floor(s), vec2<f32>(last - 1.0));
    let sf = s - s0;
    let si = vec2<u32>(s0);
    // ★ A MAP THAT MET NO GROUND (`RELIEF_MISSING`): the point is cut — no relief stands where no ground is drawn, and it
    // stands on the samples round it that met the ground, if any. MEASURED before (2026-11-09, the beach at a walker's eye):
    // read as the reference radius, the piece origin's, every sample no ray met stood a wall tens of metres tall.
    var q = vec4<f32>(relief_sample(slot, si.x, si.y), relief_sample(slot, si.x + 1u, si.y),
                      relief_sample(slot, si.x, si.y + 1u), relief_sample(slot, si.x + 1u, si.y + 1u));
    let held = q < vec4<f32>(0.5 * RELIEF_MISSING);
    let count = dot(select(vec4<f32>(0.0), vec4<f32>(1.0), held), vec4<f32>(1.0));
    let mean = dot(select(vec4<f32>(0.0), q, held), vec4<f32>(1.0)) / max(count, 1.0);
    q = select(vec4<f32>(mean), q, held);
    let h = mix(mix(q.x, q.y, sf.x), mix(q.z, q.w, sf.x), sf.y);
    return ReliefBase(p + r * h, r, count < 4.0);
}

// One hex tap of a layer's CONFIRMED HEIGHT (the colour array's alpha) at mip `lod`: the colour's own tap (`hex_tap`'s
// hash, turn and shift), read with no derivative.
fn relief_tap(layer: u32, plane: u32, base: vec2<i32>, s: vec2<f32>, id: vec2<f32>, lod: f32, tm: TangentMap) -> f32 {
    let h = pcg2d(bitcast<vec2<u32>>(base + vec2<i32>(id)) ^ vec2<u32>(layer * 0x9e3779b9u, plane * 0x85ebca6bu));
    let shift = vec2<f32>(h >> vec2<u32>(8u)) / 16777216.0;
    let angle = f32(h.x & 0xffffu) * (6.2831853 / 65536.0);
    let c = cos(angle);
    let r = sin(angle);
    let turn = mat2x2<f32>(c, r, -r, c);
    let d = s - id;
    let uv = turn * (tm.m * (vec2<f32>(d.x + 0.5 * d.y, 0.8660254 * d.y) / HEX_SCALE)) + shift;
    return textureSampleLevel(ground_colour, ground_sampler, uv, i32(layer), lod).a;
}

// A layer's confirmed height less its mean on one body plane at mip `lod`: the three hex taps, the variance kept (as the
// colour's blend, `hex_plane`).
fn relief_plane(layer: u32, slot: u32, plane: u32, period: f32, at: vec2<f32>, lod: f32, mean: f32,
                tm: TangentMap) -> f32 {
    let layers = u32(fade.layers.x);
    let words = ground_lattice[lattice_block(slot, layer, plane)];
    let base = bitcast<vec2<i32>>(words.xy);
    let st = at / period * HEX_SCALE;
    let s = bitcast<vec2<f32>>(words.zw) + vec2<f32>(st.x - st.y * 0.57735027, st.y * 1.15470054);
    let cell = floor(s);
    let f = s - cell;
    let z = 1.0 - f.x - f.y;
    let up = select(0.0, 1.0, z < 0.0);
    let flip = 2.0 * up - 1.0;
    var w = pow(vec3<f32>(-z * flip, up - f.y * flip, up - f.x * flip), vec3<f32>(HEX_SHARPNESS));
    w = w / dot(w, vec3<f32>(1.0));
    w = select(w, vec3<f32>(0.0), w < vec3<f32>(TAP_FLOOR));
    w = w / dot(w, vec3<f32>(1.0));
    var dev = 0.0;
    if w.x > 0.0 {
        dev += w.x * (relief_tap(layer, plane, base, s, cell + vec2<f32>(up, up), lod, tm) - mean);
    }
    if w.y > 0.0 {
        dev += w.y * (relief_tap(layer, plane, base, s, cell + vec2<f32>(up, 1.0 - up), lod, tm) - mean);
    }
    if w.z > 0.0 {
        dev += w.z * (relief_tap(layer, plane, base, s, cell + vec2<f32>(1.0 - up, up), lod, tm) - mean);
    }
    return dev / sqrt(dot(w, w));
}

// A layer's confirmed height less its mean at mip `lod`, over the planes the ground's own normal `up` leans on (as the
// colour's, `ground_layer`).
fn relief_layer(layer: u32, slot: u32, local: vec3<f32>, up: vec3<f32>, lod: f32, mean: f32) -> f32 {
    let period = bitcast<f32>(ground_lattice[layer].w);
    let m = abs(up);
    let major = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
    let rest = select(vec2<u32>(0u, 1u), select(vec2<u32>(0u, 2u), vec2<u32>(1u, 2u), major == 0u), major != 2u);
    let second = select(rest.y, rest.x, pick3(m, rest.x) >= pick3(m, rest.y));
    let share = 0.5 * clamp(1.0 - (pick3(m, major) - pick3(m, second)) / PLANE_BAND, 0.0, 1.0);
    var w = vec2<f32>(1.0 - share, share);
    w = select(w, vec2<f32>(0.0), w < vec2<f32>(TAP_FLOOR));
    w = w / (w.x + w.y);
    var dev = 0.0;
    if w.x > 0.0 {
        dev += w.x * relief_plane(layer, slot, major, period, bench_plane(local, major), lod, mean,
                                  tangent_map(up, major));
    }
    if w.y > 0.0 {
        dev += w.y * relief_plane(layer, slot, second, period, bench_plane(local, second), lod, mean,
                                  tangent_map(up, second));
    }
    return dev / sqrt(dot(w, w));
}

// ★ A LAYER'S RELIEF at a point `theta_d` (the render pixel times the distance) from the eye (`vd_client::relief`'s law):
// each octave `m` weighs `clamp(2√2·A·σ_m / (θ·d) − 1, 0, 1)` — whole from two pixels, gone at one — and the height is
// `A · Σ_m (seen_m − seen_{m−1}) · (level_m − μ)`, read only at the mips where the weights change. Nought for a layer with
// no relief or one refused (F2).
fn relief_height(layer: u32, slot: u32, local: vec3<f32>, up: vec3<f32>, theta_d: f32) -> f32 {
    let a = relief_word(layer, 0u);
    if a <= 0.0 || relief_word(layer, 2u) > 0.5 {
        return 0.0;
    }
    let mu = relief_word(layer, 1u);
    var h = 0.0;
    var last = 0.0;
    for (var m = 0u; m < RELIEF_OCTAVES; m++) {
        let seen = clamp(2.8284271 * a * relief_word(layer, 4u + m) / theta_d - 1.0, 0.0, 1.0);
        let step = seen - last;
        if step != 0.0 {
            h += step * relief_layer(layer, slot, local, up, f32(m), mu);
        }
        last = seen;
    }
    return a * h;
}

// ★ A RELIEF POINT (R2): the drawn ground's base at a lattice point, lifted along the ground's detail normal by the blended
// confirmed height of the materials there (`detail_shade`'s shares: the rock by the slope's law and the node's exposure,
// the cover by its share, the snow nought until its word is per pixel — the design §10's interim); in the reference
// piece's local frame, with its normal and its place on the detail map.
struct ReliefPoint {
    local: vec3<f32>,
    normal: vec3<f32>,
    height: f32,
    at: vec2<f32>,
    detail_slot: u32,
    // Whether the point stands where no ground is drawn (`ReliefBase::cut`).
    cut: bool,
}

@if(RELIEF)
fn relief_point(slot: u32, detail_slot: u32, at: vec2<f32>, instance_index: u32) -> ReliefPoint {
    let base = relief_base(slot, at);
    let world_from_local = mesh_functions::get_world_from_local(instance_index);
    let world = (world_from_local * vec4<f32>(base.point, 1.0)).xyz;
    let per_page = DETAIL_SLOTS_ROW * DETAIL_SLOTS_ROW;
    let page = detail_slot / per_page;
    let cell = detail_slot % per_page;
    let corner = vec2<f32>(f32(cell % DETAIL_SLOTS_ROW), f32(cell / DETAIL_SLOTS_ROW));
    let rows = f32(DETAIL_SLOTS_ROW);
    let fine_uv = (corner * DETAIL_FINE_TEXELS + 2.0 * at + 3.0) / (rows * DETAIL_FINE_TEXELS);
    let texel = textureSampleLevel(detail_fine, detail_sampler, fine_uv, page, 0.0);
    let local_n = normalize(texel.xyz * 2.0 - 1.0);
    let c = clamp(dot(local_n, base.radial), 0.0, 1.0);
    let tan2 = (1.0 - c * c) / max(c * c, 1e-6);
    let slope_rock = 1.0 - clamp(1.0 - tan2 / (SOIL_CRITICAL_SLOPE * SOIL_CRITICAL_SLOPE), 0.0, 1.0);
    let words = material_words_near(corner, at, page, pixel_over_ladder(world));
    // The bench's switch 1048576 as in the picture's composition (no rock by the pixel's own slope).
    let slope_part = select(slope_rock, 0.0, (u32(fade.surface.z) & 1048576u) != 0u);
    let rock = slope_part + (1.0 - slope_part) * words.exposure;
    let cover = (1.0 - rock) * words.cover_share;
    let kinds = vec2<i32>(kind_layer(words.rock_kind), kind_layer(words.cover_kind));
    // The render pixel at this point's distance: the CPU's (the header's x, the main camera's over the render grid's rows)
    // — never the view's own, which in the shadow pass is the sun's: both passes lift the point alike.
    let theta_d = relief[0].x * max(length(world), 1.0e-3);
    var h = 0.0;
    if kinds.x >= 0 && rock >= SHARE_FLOOR {
        h += rock * relief_height(u32(kinds.x), detail_slot, base.point, local_n, theta_d);
    }
    if kinds.y >= 0 && kinds.y != kinds.x && cover >= SHARE_FLOOR {
        h += cover * relief_height(u32(kinds.y), detail_slot, base.point, local_n, theta_d);
    }
    return ReliefPoint(base.point + local_n * h, local_n, h, at, detail_slot, base.cut);
}

// ★ A NODE'S GRID POINT (R2): the point `(i, j)` (its mesh position) of the node whose record its tag names — the node's
// corner, cells and level by the CPU's selection (`vd_client::relief::select`) — clamped to the piece's square; an odd
// point on the node's border is the mean of its two even neighbours (the coarser neighbour's edge, so two levels meet
// without a crack).
@if(RELIEF)
fn relief_node_point(instance_index: u32, position: vec3<f32>) -> ReliefPoint {
    let tag = mesh_functions::get_tag(instance_index);
    let r0 = relief[1u + 2u * tag];
    let r1 = relief[2u + 2u * tag];
    let slot = u32(r1.x);
    let detail_slot = u32(r1.y);
    let lattice = r0.z / f32(RELIEF_QUADS);
    let ij = vec2<u32>(round(position.xy));
    let at = clamp(r0.xy + vec2<f32>(ij) * lattice, vec2<f32>(0.0), vec2<f32>(RELIEF_EDGE));
    let side_x = ij.x == 0u || ij.x == RELIEF_QUADS;
    let side_y = ij.y == 0u || ij.y == RELIEF_QUADS;
    let odd = (side_x && (ij.y & 1u) == 1u) || (side_y && (ij.x & 1u) == 1u);
    var p = relief_point(slot, detail_slot, at, instance_index);
    if odd {
        let e = select(vec2<f32>(lattice, 0.0), vec2<f32>(0.0, lattice), side_x && (ij.y & 1u) == 1u);
        let a = relief_point(slot, detail_slot, clamp(at - e, vec2<f32>(0.0), vec2<f32>(RELIEF_EDGE)), instance_index);
        let b = relief_point(slot, detail_slot, clamp(at + e, vec2<f32>(0.0), vec2<f32>(RELIEF_EDGE)), instance_index);
        p = ReliefPoint(0.5 * (a.local + b.local), normalize(a.normal + b.normal), 0.5 * (a.height + b.height), at,
                        detail_slot, a.cut || b.cut);
    }
    return p;
}
// ★★ THE RELIEF'S SHARED BLOCK — END

// ★ THE TEXTURES' OWN SHADOW (ruling B187; the relief design §15): the star seen from a ground pixel over its textures'
// confirmed height — Tatarchuk's parallax self-shadow (ShaderX5, 2006), the star's disc its penumbra. The field is the
// pixel's materials' heights by their shares, `A · (H − μ)` metres a layer (R0's), on the projection's major plane; the march
// runs along the star laid on the ground from the pixel's footprint out to where no point of the field can rise over the ray,
// in SELF_SHADOW_STEPS steps a constant ratio apart, each height read at the mip whose texel is its step's spacing (the
// pixel's own at the pixel's), so a grain shadows its neighbour and a ridge the ground beyond it; the disc's visible share over
// a step is `½ − (Δ/x)/α` and the pixel's light the least of them. Nothing marched where the field's longest shadow is under
// one render pixel at the pixel's distance. MEASURED with equal steps (2026-11-04): eight of 1.7 cm at the 12° stand read the
// soil at a mip too smooth to rise 12° — no shadow anywhere.
const SELF_SHADOW_STEPS: u32 = 8u;
// The hex blend keeps the variance (`dev / √Σw²`, `√Σw²` ≥ 1/√3 over three taps): a field's rise over its own range's top.
const SELF_SHADOW_RISE: f32 = 1.7320508;
// The first of a layer's thirteen steepest slopes in its relief words (`detail::RELIEF_STEEP_AT`, B188).
const RELIEF_STEEP_AT: u32 = 16u;

// ★ A LAYER'S STEEPEST SLOPE from mip `lod` to its last (B188): the import's, a slope fewer than a 255th of a mip's texels pass;
// a library that measured none reads steeper than any star.
fn steep_from(layer: u32, lod: f32) -> f32 {
    var steep = 0.0;
    for (var m = u32(clamp(floor(lod), 0.0, GROUND_LAST_MIP)); m <= u32(GROUND_LAST_MIP); m++) {
        steep = max(steep, relief_word(layer, RELIEF_STEEP_AT + m));
    }
    return steep;
}

// A layer of the pixel's three (rock, cover, snow) by a run-time index.
fn kind_at(kinds: vec3<i32>, i: u32) -> i32 {
    return select(select(kinds.z, kinds.y, i == 1u), kinds.x, i == 0u);
}

// A vector with its component `i` set to `v`.
fn with3(a: vec3<f32>, i: u32, v: f32) -> vec3<f32> {
    return select(a, vec3<f32>(v), vec3<u32>(i) == vec3<u32>(0u, 1u, 2u));
}

// The field at `p` (the piece's frame): each material's confirmed height less its mean, metres, by its share, on the
// plane `plane` at its mip.
fn self_field(kinds: vec3<i32>, shares: vec3<f32>, slot: u32, plane: u32, p: vec3<f32>, tm: TangentMap,
              lods: vec3<f32>) -> f32 {
    var h = 0.0;
    for (var i = 0u; i < 3u; i++) {
        let s = pick3(shares, i);
        if s > 0.0 {
            let layer = u32(kind_at(kinds, i));
            let period = bitcast<f32>(ground_lattice[layer].w);
            h += s * relief_word(layer, 0u) * relief_plane(layer, slot, plane, period, bench_plane(p, plane),
                                                           pick3(lods, i), relief_word(layer, 1u), tm);
        }
    }
    return h;
}

// The share of the star's direct light the pixel's own textures let through (one: all of it). `sun` the direction to the
// star and `up` the ground's own normal, in the piece's frame (as `at`); `dp`, `dq` the pixel's footprint there; `d` its
// distance from the eye.
fn self_shadow(kinds: vec3<i32>, shares_in: vec3<f32>, slot: u32, at: vec3<f32>, dp: vec3<f32>, dq: vec3<f32>,
               up: vec3<f32>, sun: vec3<f32>, d: f32) -> f32 {
    let sin_e = dot(sun, up);
    let along = sun - up * sin_e;
    let cos_e = length(along);
    // A star under the ground's own plane leaves the light to the engine's `N·L`; one overhead throws no shadow.
    if sin_e <= 0.0 || cos_e <= 1.0e-4 {
        return 1.0;
    }
    let tan_e = sin_e / cos_e;
    let dir = along / cos_e;
    // The materials with a relief (each at its pixel's mip), and the field's highest rise.
    var shares = vec3<f32>(0.0);
    var lods = vec3<f32>(0.0);
    var rise = 0.0;
    for (var i = 0u; i < 3u; i++) {
        let k = kind_at(kinds, i);
        let s = pick3(shares_in, i);
        if k >= 0 && s >= SHARE_FLOOR {
            let a = relief_word(u32(k), 0u);
            if a > 0.0 && relief_word(u32(k), 2u) < 0.5 {
                shares = with3(shares, i, s);
                lods = with3(lods, i, ground_lod(bitcast<f32>(ground_lattice[u32(k)].w), dp, dq));
                rise += s * a * (1.0 - relief_word(u32(k), 1u)) * SELF_SHADOW_RISE;
            }
        }
    }
    // The law's reach: the longest shadow the field can throw, against one render pixel at this distance.
    if rise / tan_e < relief[0].x * d {
        return 1.0;
    }
    // ★ THE FIELD'S STEEPEST SLOPE (B188): no texel can rise over a star steeper than every slope the march would read — at
    // the pixel's own footprint (the view's mip bias off: the share a 255th of the texels holds is a display level of the
    // pixel's area only where a texel is the pixel). MEASURED before it: +2.89 ms at the walker (the star 74° up), where
    // nothing showed; read at the bias's sharper mip it skipped almost nothing (+3.78 ms).
    var steep = 0.0;
    for (var i = 0u; i < 3u; i++) {
        if pick3(shares, i) > 0.0 {
            steep += pick3(shares, i) * steep_from(u32(kind_at(kinds, i)), pick3(lods, i) - view.mip_bias);
        }
    }
    if steep * SELF_SHADOW_RISE < tan_e {
        return 1.0;
    }
    let m = abs(up);
    let plane = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
    let tm = tangent_map(up, plane);
    // The pixel's own height at its own mips; the march from its footprint to the longest shadow, a ratio a step.
    let h0 = self_field(kinds, shares, slot, plane, at, tm, lods);
    let length_m = max(rise - h0, 0.0) / tan_e;
    let first = max(length(dp), length(dq));
    if first <= 0.0 || length_m <= first {
        return 1.0;
    }
    let ratio = pow(length_m / first, 1.0 / f32(SELF_SHADOW_STEPS - 1u));
    let disc = max(relief[0].w, 1.0e-5);
    var lit = 1.0;
    var x = first;
    var spacing = first;
    for (var j = 0u; j < SELF_SHADOW_STEPS; j++) {
        // Each layer at the mip whose texel is this step's spacing, never finer than the pixel's own.
        var step_lods = lods;
        for (var i = 0u; i < 3u; i++) {
            if pick3(shares, i) > 0.0 {
                let period = bitcast<f32>(ground_lattice[u32(kind_at(kinds, i))].w);
                step_lods = with3(step_lods, i, max(pick3(lods, i), log2(max(spacing / period * GROUND_TEXELS, 1.0e-6))));
            }
        }
        let over = self_field(kinds, shares, slot, plane, at + dir * x, tm, step_lods) - (h0 + x * tan_e);
        lit = min(lit, clamp(0.5 - over / (x * disc), 0.0, 1.0));
        if lit <= 0.0 {
            break;
        }
        spacing = x * (ratio - 1.0);
        x = x * ratio;
    }
    return lit;
}

// A material's layer in the arrays, or −1 where they hold none.
fn kind_layer(kind: u32) -> i32 {
    let k = min(kind, 4u * MATERIAL_KIND_VEC4S - 1u);
    return i32(fade.kinds[k >> 2u][k & 3u]);
}

// A material's second-scale layer (its class's large scan), or −1 where the arrays hold none.
fn macro_layer(kind: u32) -> i32 {
    let k = min(kind, 4u * MATERIAL_KIND_VEC4S - 1u);
    return i32(fade.macros[k >> 2u][k & 3u]);
}

// ★ A material's second scan (ruling B217), or −1 where the arrays hold one.
fn kind_variant(kind: u32) -> i32 {
    let k = min(kind, 4u * MATERIAL_KIND_VEC4S - 1u);
    return i32(fade.variants[k >> 2u][k & 3u]);
}

// The snow's kind (`vd_terrain::substance::Material::Snow`).
const MATERIAL_SNOW: u32 = 14u;

// ★ THE KINDS' PAINT (the bench's switch 524288, 2026-11-10: which kind a beach draws): a false colour a cover kind — the
// quartz sand yellow, the mud brown, the wet swash sand blue, the wet ground's plants teal, the carbonate sand white, the dark
// sand magenta, the shingle orange, every life form's plants green, the broad-leaf litter red, the needle litter olive, the
// rocks and the weathered face grey, the young soil pink, any other kind red-brown (`vd_client::ground_lattice`'s kind ids:
// the seventeen materials, the seven life forms, then the kinds after the plants).
fn kind_paint(k: u32) -> vec3<f32> {
    switch k {
        case 12u: { return vec3<f32>(0.90, 0.80, 0.10); }
        case 24u: { return vec3<f32>(0.35, 0.20, 0.05); }
        case 25u: { return vec3<f32>(0.10, 0.30, 0.90); }
        case 26u: { return vec3<f32>(0.00, 0.50, 0.40); }
        case 27u: { return vec3<f32>(1.00, 1.00, 1.00); }
        case 28u: { return vec3<f32>(0.80, 0.00, 0.80); }
        case 29u: { return vec3<f32>(1.00, 0.45, 0.00); }
        // (B275's look: the broad-leaf litter red, the needle litter olive; the rocks and the weathered face grey, the young
        // soil pink.)
        case 30u: { return vec3<f32>(0.90, 0.10, 0.10); }
        case 31u: { return vec3<f32>(0.55, 0.55, 0.05); }
        case 6u: { return vec3<f32>(0.95, 0.60, 0.70); }
        default: {
            if k <= 5u {
                return vec3<f32>(0.55, 0.55, 0.55);
            }
            if k >= 17u && k < 24u {
                return vec3<f32>(0.10, 0.70, 0.10);
            }
            return vec3<f32>(0.50, 0.25, 0.25);
        }
    }
}

// ★ THE SECOND SCALE'S READ (the surface design §6.3 item 10): a class's large scan at the pixel — its LUMINANCE's ratio
// to its own mean, the same on every channel (one past its last shown mip; the import normalised its mean, so the class's
// mean colour is kept) — the law colour's hue stays the law's: MEASURED 2026-11-04, a ratio by channel carried the aerial
// scan's own grass green onto bare rock — and its slope.
struct MacroRead {
    ratio: vec3<f32>,
    slope: vec3<f32>,
    // Its height's quantile and how near it reads (ruling B217: the kinds' zones).
    quantile: f32,
    near: f32,
}

fn macro_read(layer: i32, share: f32, slot: u32, at: vec3<f32>, dp: vec3<f32>, dq: vec3<f32>, up: vec3<f32>,
              haze: f32) -> MacroRead {
    // The bench's switch 32: the second scale not read.
    if layer < 0 || share < SHARE_FLOOR || (u32(fade.surface.z) & 32u) != 0u {
        return MacroRead(vec3<f32>(1.0), vec3<f32>(0.0), 0.5, 0.0);
    }
    // The bench's switch 64: the second scale's colour alone (no normal or surface reads).
    let read = ground_layer(u32(layer), slot, at, dp, dq, up, (u32(fade.surface.z) & 64u) != 0u, haze);
    let mean = bitcast<vec3<f32>>(ground_lattice[u32(layer)].xyz);
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let ratio = 1.0 + dot(read.deviation, luma) / max(dot(mean, luma), 1.0e-3);
    return MacroRead(vec3<f32>(ratio), read.slope, read.quantile, read.near);
}

// The extractor's quanta a cell (`vd_terrain::VERTEX_QUANTUM`): a vertex's place is its quanta past the halo's first
// column.
const DETAIL_QUANTUM: f32 = 256.0;
// ★ THE SOIL'S CRITICAL SLOPE (`vd_terrain::surface::SOIL_CRITICAL_SLOPE`): the soil's share is `1 − (S/S_c)²` with
// `S = tan θ`, the rock the rest — the law the vertices' rock reads (`vd_client::surface::vertex_rock`), read here per
// pixel from the map's normal.
const SOIL_CRITICAL_SLOPE: f32 = 1.25;

// ★ THE SNOW'S HOLDING LAW (ruling B277; `docs/investigation/2026-11-25/snow_holding_sources.md`): over the snow line the
// supply is unlimited, so the snow on a slope is what the slope holds — SnowSlide's holding depth (Bernhardt & Schulz 2010,
// GRL 37 L11502, in the exponential reading Kneib et al. 2025 state as the original constants: `120·e^(−0.12·θ)` metres, θ
// in degrees, a 5 cm floor) — and the share of the ground it covers Helbig et al. 2015's (HESS 19, 1339):
// `tanh(1.30·HS/σ)`, `σ = HS^0.549 · μ^0.309`, μ the terrain's slope parameter (`2μ² = tan²θ` at a point; the correlation
// term at one). Shares 0.99 at 30°, 0.80 at 45°, 0.39 at 60°, 0.24 at 75°: the faces over 60° mostly bare (Blöschl &
// Kirnbauer 1992).
const SNOW_HOLD_M: f32 = 120.0;
const SNOW_HOLD_PER_DEG: f32 = 0.12;
const SNOW_HOLD_FLOOR_M: f32 = 0.05;
const SNOW_COVER_K: f32 = 1.30;
const SNOW_COVER_DEPTH_POW: f32 = 0.549;
const SNOW_COVER_SLOPE_POW: f32 = 0.309;

// The share of a slope whose tangent squared is `tan2` the snow covers `above_m` over its facet's line ([SNOW_HOLD_M]'s law;
// ruling B279's partial band: the depth the lesser of the slope's hold and the band's `gain` a metre over the line).
fn snow_held_share(tan2: f32, above_m: f32, gain: f32) -> f32 {
    if above_m <= 0.0 {
        return 0.0;
    }
    let t = sqrt(max(tan2, 0.0));
    let hold = max(SNOW_HOLD_M * exp(-SNOW_HOLD_PER_DEG * degrees(atan(t))), SNOW_HOLD_FLOOR_M);
    let held = select(hold, min(hold, gain * above_m), gain > 0.0);
    let mu = t * 0.70710678;
    if mu < 1e-4 {
        return 1.0;
    }
    let spread = pow(held, SNOW_COVER_DEPTH_POW) * pow(mu, SNOW_COVER_SLOPE_POW);
    return tanh(min(SNOW_COVER_K * held / spread, 20.0));
}

// The depth (m) of the snow a slope holds `above_m` over its line ([`snow_held_share`]'s `held`).
fn snow_held_depth(tan2: f32, above_m: f32, gain: f32) -> f32 {
    if above_m <= 0.0 {
        return 0.0;
    }
    let hold = max(SNOW_HOLD_M * exp(-SNOW_HOLD_PER_DEG * degrees(atan(sqrt(max(tan2, 0.0))))), SNOW_HOLD_FLOOR_M);
    return select(hold, min(hold, gain * above_m), gain > 0.0);
}

// ★ THE SNOW'S COVER AT A POINT (the weather's patchy stages, 2026-12-18; the weather design §19.3): Niu & Yang 2007 (JGR 112,
// D21101, eq. 4), the share of a flat ground a snow `d` metres deep hides, `tanh(d / (2.5·z0g·(ρ/ρ_new)^m))` — z0g the ground's
// roughness length, 0.01 m, ρ_new 100 kg/m³ and m 1.0 their stated values; ρ the pack's bulk density, Sturm et al. 2010's
// seasonal starting densities (J. Hydrometeorol. 11, 1380: 217–258 kg/m³ over their six classes) at their mean, 240 kg/m³, a
// named Earth calibration. Beside Helbig's share of a slope ([`snow_held_share`]), which knows no ground finer than the slope:
// a snow of 1 cm hides 17 % of the ground, 5 cm 68 %, 15 cm 99 %.
const SNOW_POINT_Z0_M: f32 = 0.01;
const SNOW_POINT_NEW_KG_M3: f32 = 100.0;
const SNOW_POINT_POWER: f32 = 1.0;
const SNOW_PACK_KG_M3: f32 = 240.0;

fn snow_point_share(depth_m: f32) -> f32 {
    if depth_m <= 0.0 {
        return 0.0;
    }
    let scale = 2.5 * SNOW_POINT_Z0_M * pow(SNOW_PACK_KG_M3 / SNOW_POINT_NEW_KG_M3, SNOW_POINT_POWER);
    return tanh(min(depth_m / scale, 20.0));
}

// This material's row of the table.
fn bands() -> vec4<f32> {
    return table.rows[u32(fade.sink.z)];
}

// THE TAG's parts (`vd_client::arrival`): the clock of the frame the chunk appeared in, 24 bits (its open quarters over them); the
// flag of a chunk that rises from its stand-in (without it, whole); ★ the own-height stand-in's three
// flags (2026-09-30; the owner: "Own height"): the chunk's stand-in stands at its own height (its ramp
// starts on the coarser surface itself), the chunk is drawn as a stand-in (it stands at its own height),
// and the stand-in is covered (its finer ground has all arrived: it sinks over the ramp from its clock).
const RAMP_FLAG: u32 = 0x80000000u;
const OWN_HEIGHT_FLAG: u32 = 0x40000000u;
const STAND_IN_FLAG: u32 = 0x20000000u;
const COVERED_FLAG: u32 = 0x10000000u;
const CLOCK_MASK: u32 = 0x00ffffffu;

// The tag's age at this frame's clock over the ramp (`vd_client::arrival::ramp_age`): a wrapping 24-bit
// difference, so the clock's wrap moves nothing.
fn age_now(tag: u32) -> f32 {
    let age = f32((table.clock.x - (tag & CLOCK_MASK)) & CLOCK_MASK) / f32(max(table.clock.y, 1u));
    return clamp(age, 0.0, 1.0);
}

// ★ THE ARRIVAL RAMP'S WEIGHT (the far-water design §10, slice R1c; `vd_client::arrival::ramp_weight`,
// step for step): nought in the frame a chunk landed, one half a second later, and one at once for a
// chunk that entered whole (its tag without the ramp's flag).
fn arrival(instance_index: u32) -> f32 {
    let tag = mesh_functions::get_tag(instance_index);
    return select(1.0, age_now(tag), (tag & RAMP_FLAG) != 0u);
}

// ★ THE SINK'S WEIGHT (`vd_client::arrival::sink_weight`, step for step): one for a chunk of its own
// ring, nought for a stand-in at its own height, and for a covered stand-in its age over the ramp.
fn sink_weight(tag: u32) -> f32 {
    let covered = select(0.0, age_now(tag), (tag & COVERED_FLAG) != 0u);
    return select(1.0, covered, (tag & STAND_IN_FLAG) != 0u);
}

// ★ THE OPEN QUARTERS (`vd_client::arrival::QUARTERS_SHIFT`, the speed work 2026-10-22): a set bit `qx + 2·qy` says the finer
// ground over that quarter of the chunk is not built yet, and the chunk's vertices there stand at their own height.
const QUARTERS_SHIFT: u32 = 24u;

// The quarter a vertex stands over, from its attribute (`ATTRIBUTE_QUARTER`: the two halves as nought or one); a mesh
// without one reads quarter four, never open.
fn quarter_open(tag: u32, quarter: u32) -> bool {
    return (quarter < 4u) && (((tag >> (QUARTERS_SHIFT + quarter)) & 1u) != 0u);
}

// ★ THE SINK'S WEIGHT OF A VERTEX over its quarter (`vd_client::arrival::sink_weight_at`): nought over an open quarter.
fn sink_weight_at(tag: u32, quarter: u32) -> f32 {
    return select(sink_weight(tag), 0.0, quarter_open(tag, quarter));
}

// ★ THE SHARE OF THE STAND-IN'S SINK a ramp starts under (`vd_client::arrival::start_sink_share`):
// nought when the stand-in stands at its own height.
fn start_share(tag: u32) -> f32 {
    return select(1.0, 0.0, (tag & OWN_HEIGHT_FLAG) != 0u);
}

// ★ A REBUILT PIECE (the rungs' blending in time, 2026-12-12; `vd_client::arrival::REBUILT_FLAG`): the covered flag without the
// stand-in's — a key the picture showed, built again, rising from its old build's drawn surface over the ramp.
fn tag_rebuilt(tag: u32) -> bool {
    return (tag & (COVERED_FLAG | STAND_IN_FLAG)) == COVERED_FLAG;
}

// ★ THE REBUILD'S WEIGHT (`vd_client::arrival::rebuild_weight`, step for step): a rebuilt piece's age over the ramp, one for
// every other tag.
fn rebuilt_now(tag: u32) -> f32 {
    return select(1.0, age_now(tag), tag_rebuilt(tag));
}

// The forward pass under a motion prepass defines the motion's switch too: the previous place is the deferred prepass's.
// ★ LAST FRAME (the one geometry pass, T3): the motion prepass's own words (`ladder_fade_prepass.wesl`, step for step) —
// last frame's band row, the realm's step into last frame's render space, and the tag's age, ramp and sink at last
// frame's clock.
@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
const MOTION_SENTINEL: f32 = 65504.0;

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn last_bands() -> vec4<f32> {
    return table.rows[table.clock.w + u32(fade.sink.z)];
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn step_point(y: vec3<f32>) -> vec3<f32> {
    return step_turn(y) + vec3<f32>(table.step[0].w, table.step[1].w, table.step[2].w);
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn step_turn(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(table.step[0].xyz, v),
        dot(table.step[1].xyz, v),
        dot(table.step[2].xyz, v),
    );
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn age_last(tag: u32) -> f32 {
    let diff = (table.clock.z - (tag & CLOCK_MASK)) & CLOCK_MASK;
    let age = f32(bitcast<i32>(diff << 8u) >> 8u) / f32(max(table.clock.y, 1u));
    return clamp(age, 0.0, 1.0);
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn last_arrival(instance_index: u32) -> f32 {
    let tag = mesh_functions::get_tag(instance_index);
    return select(1.0, age_last(tag), (tag & RAMP_FLAG) != 0u);
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn last_sink_weight_at(tag: u32, quarter: u32) -> f32 {
    let covered = select(0.0, age_last(tag), (tag & COVERED_FLAG) != 0u);
    let weight = select(1.0, covered, (tag & STAND_IN_FLAG) != 0u);
    return select(weight, 0.0, quarter_open(tag, quarter));
}

// ★ THE REBUILD'S WEIGHT AT LAST FRAME'S CLOCK (`vd_client::motion::previous_rebuild_weight`): a piece rebuilt after it reads nought.
@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn rebuilt_last(tag: u32) -> f32 {
    return select(1.0, age_last(tag), tag_rebuilt(tag));
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn whole_in(b: vec4<f32>, d: f32) -> f32 {
    return clamp((b.w - d) / (b.w - b.z), 0.0, 1.0);
}

@if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
fn risen_in(b: vec4<f32>, d: f32) -> f32 {
    return clamp((d - b.x) / (b.y - b.x), 0.0, 1.0);
}

struct FadeVertex {
    @builtin(instance_index) instance_index: u32,
    @location(0) position: vec3<f32>,
    @if(OCT_NORMAL)
    @location(1) oct_normal: vec2<f32>,
    @if(!OCT_NORMAL)
    @location(1) normal: vec3<f32>,
    // THE MORPH METRE (step 5): how far along its own radial the vertex stands from the next
    // coarser rung's surface; the target is the vertex plus its radial times this.
    @location(8) morph_m: f32,
    // THE MORPH NORMAL (item 20): the shade the next coarser rung draws at this vertex's target,
    // blended with the own normal across the fade-out band as the position is.
    @location(11) morph_normal: vec2<f32>,
    // ★ THE QUARTER (the speed work): the halves of the chunk's footprint the vertex stands over.
    @if(QUARTERS)
    @location(16) quarter: vec4<f32>,
    // ★ THE DETAIL MAP'S PLACE (ruling B124): the vertex's two face-axis quanta past the halo's first column, its piece's
    // slot, one.
    @if(DETAIL_MAP)
    @location(17) detail: vec4<u32>,
    // THE SPLAT CORNER (D8-8's measurement): which corner of the camera-facing square this copy
    // of the vertex is.
    @if(SPLAT)
    @location(10) corner: vec2<f32>,
    // ★ THE SURFACE (ruling B75 item 4): the bare rock's share at the vertex (x) and at its morph target (y).
    @if(GROUND_SURFACE)
    @location(12) surface: vec4<f32>,
    // ★ THE HEIGHT over the ladder radius, metres; the morph target stands `morph_m` higher on the same radial.
    @if(GROUND_SURFACE)
    @location(13) height_m: f32,
    // ★ THE SEA'S WORDS (ruling B109): the depth at the point (x) and at its morph target (y), metres; the surface's slope
    // variance (z).
    @if(WATER_SURFACE)
    @location(14) water: vec4<f32>,
    // ★ THE WIND OVER THE POINT (slice S3): a vector in the planet's frame along the sea's plane, m/s.
    @if(WATER_SURFACE)
    @location(15) wind: vec3<f32>,
    // ★ THE RIVER UNDER THE POINT (R3, ruling B346): its flow along the point's east and north, its stationary waves'
    // wavenumber (rad/m) and one on a river's own water.
    @if(RIVER_CURRENT)
    @location(18) river: vec4<f32>,
}

// ★ THE WATER'S OWN OPTICS (ruling B109's law; ruling B332's water), at the sRGB primaries' dominant wavelengths 612, 549 and
// 464 nm: THE SEA'S CASE 1 WATER at the oceans' median chlorophyll (`vd_client::ocean_optics`: pure water's absorption and
// scattering with the phytoplankton's, the yellow substance's and the particles' by their published laws), per metre — its
// absorption and backscattering; its δ-Eddington scattering `b (1 − g²)` and asymmetry `g/(1 + g)` (the view and the light
// under the surface, V3c); Gordon's (1989) factor of the diffuse attenuation.
const WATER_ABSORB: vec3<f32> = vec3<f32>(0.266997, 0.0604328, 0.0289423);
const WATER_BACKSCATTER: vec3<f32> = vec3<f32>(0.00162501, 0.00203659, 0.00304433);
const WATER_SCATTER_D: vec3<f32> = vec3<f32>(0.010947, 0.0127476, 0.0164477);
const WATER_PHASE_G: vec3<f32> = vec3<f32>(0.487669, 0.486319, 0.482035);
const WATER_GORDON: f32 = 1.0395;
// Water's refractive index: the sun's ray bends into the water by Snell's law.
const WATER_INDEX: f32 = 1.333;
// Austin (1974): the surface passes (1 - 0.043) / n² of the light that rises to it under the water up into the air.
const WATER_UP: f32 = 0.5386;
// Morel & Prieur (1977): deep water's irradiance reflectance under its surface, R∞ = 0.33 · b_b / a.
const WATER_DEEP_SHARE: f32 = 0.33;

// ★ THE PAINT TABLE (ruling B75 item 4): each cover's albedo, linear — THE LAW COLOURS (ruling B180 item 2: measured spectra
// folded under an equal-energy light, `docs/investigation/2026-11-03/ground_law_colours.md`), each also its texture's mean.
const ROCK_ALBEDO: vec3<f32> = vec3<f32>(0.198, 0.171, 0.142);
const SOIL_ALBEDO: vec3<f32> = vec3<f32>(0.225, 0.138, 0.075);
const SNOW_ALBEDO: vec3<f32> = vec3<f32>(0.949, 0.979, 0.981);
// ★ THE SEA FLOOR'S SEDIMENTS (rulings B333–B335, `vd_client::sea_floor`, a test holds them equal): the terrigenous sand under
// the water (the land's sand under Lekner & Dorf's wet law), shelf mud (Werdell & Roesler 2003), the carbonate sand (the in-water
// Bahamas ooid and Maritorena et al.'s coral sand).
const SEA_SAND_ALBEDO: vec3<f32> = vec3<f32>(0.146982, 0.124751, 0.090114);
const SEA_MUD_ALBEDO: vec3<f32> = vec3<f32>(0.053, 0.050, 0.047);
const SEA_CARBONATE_ALBEDO: vec3<f32> = vec3<f32>(0.609, 0.519, 0.383);

// ★ LEKNER & DORF 1988'S WET ALBEDO (`vd_client::wet::LEKNER_DORF`: water over a mineral of index 2 — water's normal
// reflectance, the share of the film's light its top sends back down, the facets' absorption ratio): a surface wet through.
const WET_LEKNER_DORF: vec3<f32> = vec3<f32>(0.02037, 0.47459, 1.08192);

// A surface's albedo wet through, from its dry albedo (`vd_client::wet::wet_albedo`), each channel alone.
fn wet_albedo(dry: vec3<f32>) -> vec3<f32> {
    let a_d = 1.0 - dry;
    let a_w = a_d * ((1.0 - a_d) * WET_LEKNER_DORF.z + a_d);
    return 1.0 - (1.0 - WET_LEKNER_DORF.x) * a_w / (1.0 - WET_LEKNER_DORF.y * (1.0 - a_w));
}

// ★ OVER THE SNOW LINE (ruling B75 item 4): the realm's line rides the band table's last row (`table.rows[2·count]`,
// `vd_terrain::surface::SnowLine`): its height over the ladder radius at a latitude's sine `s` is
// `x + y·s² + z·|s|`, and `w` is one where the realm draws snow at all. One over the line, nought under it.
fn snow_over(height_m: f32, sin_lat: f32) -> f32 {
    let line = table.rows[2u * table.clock.w];
    let at = line.x + line.y * sin_lat * sin_lat + line.z * abs(sin_lat);
    // (WP5 W5.1) or the season's pack holds snow there.
    return select(0.0, 1.0, ((line.w > 0.5) && (height_m >= at)) || season_snow_depth(height_m, sin_lat) > 0.0);
}

// ★ THE SNOW LINE AT A FACET (ruling B279; `vd_client::surface::snow_edge_row`, the row after the snow line's): the line
// the climate law puts at the pixel's latitude, moved by the melt energy the facet's own sun brings over flat ground's —
// `A·(B̄(facet) − B̄(flat))`, `B̄` the summer half-year's mean of the day's bracket `ω sin φ' sin δ + cos φ' cos δ sin ω`
// at its two declinations, `φ'` the facet's equivalent latitude (`sin φ' = n·P`, Lee 1962), `ω` the hour angle both the real
// horizon and the facet's allow. Flat ground keeps the climate's line; a shaded face's line lower, a sunny spur's higher.
fn half_day(sin_x: f32, cos_x: f32, sin_d: f32, cos_d: f32) -> f32 {
    return acos(clamp(-(sin_x * sin_d) / max(cos_x * cos_d, 1e-6), -1.0, 1.0));
}

fn melt_sun(sin_lat: f32, sin_eq: f32, edge: vec4<f32>) -> f32 {
    let hemi = select(-1.0, 1.0, sin_lat >= 0.0);
    let cos_lat = sqrt(max(1.0 - sin_lat * sin_lat, 0.0));
    let cos_eq = sqrt(max(1.0 - sin_eq * sin_eq, 0.0));
    var total = 0.0;
    for (var k = 0u; k < 2u; k++) {
        let sd = hemi * select(edge.z, edge.y, k == 0u);
        let cd = sqrt(max(1.0 - sd * sd, 0.0));
        let omega = min(half_day(sin_lat, cos_lat, sd, cd), half_day(sin_eq, cos_eq, sd, cd));
        total += omega * sin_eq * sd + cos_eq * cd * sin(omega);
    }
    return 0.5 * total;
}

fn snow_line_at(sin_lat: f32, n_dot_pole: f32) -> f32 {
    let line = table.rows[2u * table.clock.w];
    let edge = table.rows[2u * table.clock.w + 1u];
    let at = line.x + line.y * sin_lat * sin_lat + line.z * abs(sin_lat);
    if edge.w <= 0.0 {
        return at;
    }
    return at + edge.x * (melt_sun(sin_lat, n_dot_pole, edge) - melt_sun(sin_lat, sin_lat, edge));
}

// ★ THE SEASON'S SNOW (WP5 W5.1; `vd_client::season_snow::zonal_rows`): the band table's block after the ladder head (the pole
// row's last word names the ladder head's first row, `LADDER_HEAD_ROWS` rows): a header `[bands, 1, 0, 0]`, then two latitude
// bands a row `[line, gain, line, gain]` south first — the season pack's line over the ladder radius over each band's land and
// its snow's depth a metre over it. Between the bands' centres linearly; a band with no seasonal snow stands at the pack's top
// (its levels' last), so the line climbs smoothly into it — no edge along a parallel.
const SEASON_LADDER_HEAD_ROWS: u32 = 2u;
const SEASON_TOP_M: f32 = 9100.0;

fn season_band(at: u32, i: u32) -> vec2<f32> {
    let row = table.rows[at + 1u + i / 2u];
    let pair = select(row.xy, row.zw, (i & 1u) == 1u);
    return vec2<f32>(min(pair.x, SEASON_TOP_M), pair.y);
}

// The season's line (metres over the ladder radius) and the depth a metre over it at a latitude whose sine is `sin_lat`; the
// top and nought with no block.
fn season_snow_at(sin_lat: f32) -> vec2<f32> {
    let head = u32(max(table.pole.w, 0.0));
    if head == 0u {
        return vec2<f32>(SEASON_TOP_M, 0.0);
    }
    let at = head + SEASON_LADDER_HEAD_ROWS;
    let bands = u32(table.rows[at].x);
    if bands < 2u {
        return vec2<f32>(SEASON_TOP_M, 0.0);
    }
    let x = clamp((asin(clamp(sin_lat, -1.0, 1.0)) / 3.14159265 + 0.5) * f32(bands) - 0.5, 0.0, f32(bands - 1u));
    let i = u32(floor(x));
    let j = min(i + 1u, bands - 1u);
    return mix(season_band(at, i), season_band(at, j), x - f32(i));
}

// The season pack's snow depth at a height over the ladder radius `height_m` and a latitude's sine (nought or under: none).
fn season_snow_depth(height_m: f32, sin_lat: f32) -> f32 {
    let s = season_snow_at(sin_lat);
    return s.y * (height_m - s.x);
}

// How whole the rung is at a distance: one below its fade-out band, zero past it.
fn whole(d: f32) -> f32 {
    let b = bands();
    return clamp((b.w - d) / (b.w - b.z), 0.0, 1.0);
}

// ★ THE DETAIL OVER THE PIECE'S WHOLE TERRITORY (2026-12-17, the owner on the descent film: "1:39-1:45 - the rung change still as
// wave. Can we blend it? In general, would the blend work better for all far rungs?"): MEASURED on the film's frames (112 → 62
// km) — a ring centred under the eye, widening with the descent; inside it a patch's fine detail doubles within 1.7 s of film
// while its mean tone moves 1.5 levels. The rungs agree in content; each rung's whole sharpening was packed into its fade-out
// band (±10 % of its switch distance), swept outward as a front. The detail map's finer half and the plants' words (the
// appearance; the shape keeps its band) now hand over across the piece's whole territory: whole at its fade-in band's outer
// edge (the finer rung gone, whose own words are this piece's finer half), nought at its fade-out band's outer edge (where the
// coarser piece draws this piece's own words as its finer half), log-linear in the distance between — an octave of distance an
// octave of detail, as a mip's level (the hand-over by the pixel's size, ruling B18 Q5). A rung with no finer neighbour (rung
// 0, a bound with none) and the top rung keep the band's weight. Its price: the outer part of each territory draws its finer
// half partly folded — detail of a pixel or less at the rungs' sizing (B124, B125). A BENCH'S SWITCH (`VD_DETAIL_TERRITORY=1`): on
// the descent's pair the pictures stood 0.7 levels apart with the same ring — the front is the rungs' content (the 8/9 words'
// seam), not the band's width; the default hands over across the band alone (`DETAIL_BAND`).
fn detail_whole(d: f32) -> f32 {
    let b = bands();
    @if(DETAIL_BAND)
    let territory = false;
    @if(!DETAIL_BAND)
    let territory = b.y > 0.0 && b.w < 1.0e29 && b.w > b.y;
    if !territory {
        return whole(d);
    }
    return clamp(log(b.w / max(d, 1.0)) / log(b.w / b.y), 0.0, 1.0);
}

// How far the rung has risen from under the finer one: zero below its fade-in band, one where
// the sink ramp ends, a little past the fade-in edge.
fn risen(d: f32) -> f32 {
    let b = bands();
    return clamp((d - b.x) / (b.y - b.x), 0.0, 1.0);
}

// THE PACKED NORMAL (ruling V18): two signed 16-bit numbers on the octahedron, unfolded to the
// unit normal — the library's `oct_decode`, step for step.
fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = clamp(-n.z, 0.0, 1.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

// ★ THE SEA'S WAVES (slice S3; rulings B107, B110; `docs/investigation/2026-10-18/sea_waves_design.md`). The laws:
// Pierson & Moskowitz (1964), the fully developed wind sea, S(k) = (α/2) k⁻³ exp(−β (k_p/k)²) with ω_p = 0.855 g/U and
// β = 5/4 — the law's own form at its peak (their β = 0.74 goes with ω₀ = g/U₁₉.₅ and U₁₉.₅ ≈ 1.026 U₁₀: the same law);
// the TMA factor of the shallow water (Bouws et al. 1985, Kitaigorodskii's form); the spread of Hasselmann et al. (1980),
// cos^{2s}(θ/2), its exponents at the fully developed sea (U/c_p = 0.855); Cox & Munk (1954) the whole slope variance.
const WAVE_ALPHA: f32 = 0.0081;
const WAVE_BETA: f32 = 1.25;
const WAVE_PEAK: f32 = 0.855;
const COX_MUNK_FLOOR: f32 = 0.003;
const COX_MUNK_RATE: f32 = 0.00512;
const WAVE_DIRECTIONS: u32 = 48u;
// The directions walked at once (`vd_client::waves::WALK`).
const WAVE_WALK: u32 = 4u;
// ★ THE WHITECAPS (slice S4, ruling B128): Callaghan, de Leeuw, Cohen & O'Dowd (2008), the share of the sea white under a
// 10 m wind U (m/s), measured with its onset: none up to 3.70 m/s, W = 3.18 × 10⁻⁵ (U − 3.70)³ to 10.18 m/s, where it meets
// W = 4.82 × 10⁻⁶ (U + 1.98)³ (their two branches; Monahan & O'Muircheartaigh 1986 found whitecapping negligible under 3–4
// m/s); and Koepke (1984), the whitecaps' effective reflectance over their life, 0.22.
const WHITECAP_ONSET: f32 = 3.70;
const WHITECAP_LOW: f32 = 3.18e-5;
const WHITECAP_CROSS: f32 = 10.18;
const WHITECAP_HIGH: f32 = 4.82e-6;
const WHITECAP_SHIFT: f32 = 1.98;
const WHITECAP_REFLECTANCE: f32 = 0.22;
// Whitlock, Bartlett & Gurganus (1982): fresh sea foam's own reflectance in the visible, 0.55. Over a whitecap's area and life
// the mean is Koepke's, so fresh foam covers WHITECAP_REFLECTANCE / FOAM_REFLECTANCE = 0.4 of a whitecap.
const FOAM_REFLECTANCE: f32 = 0.55;
// The waves that break white: Banner, Gemmrich & Farmer (2002) measured the breaking from the spectrum's peak frequency to
// 2.48 times it; in deep water k ∝ f², so their wavenumbers run from the peak's to 2.48² times it.
const BREAKING_TOP: f32 = 6.1504;

// A band's profile at `u` periods along a direction (its fraction the place within the period), from its first row `row0`
// of `samples` samples, two to a row — each sample's slope and convergence with their steps to the next, half-float pairs
// in the row's words (`vd_client::waves::half_pair`): the wrap is the fraction's and a mask's.
fn wave_profile_at(row0: u32, u: f32, samples: u32) -> vec2<f32> {
    let x = fract(u) * f32(samples);
    let i0 = u32(x) & (samples - 1u);
    let r = bitcast<vec4<u32>>(table.rows[row0 + (i0 >> 1u)]);
    let words = select(r.xy, r.zw, (i0 & 1u) != 0u);
    let slope = unpack2x16float(words.x);
    let converge = unpack2x16float(words.y);
    return vec2<f32>(slope.x, converge.x) + fract(x) * vec2<f32>(slope.y, converge.y);
}

// The standard normal law's cumulative, Φ(x) = ½ (1 + erf(x/√2)), by Abramowitz & Stegun 7.1.26 (|error| < 1.5 × 10⁻⁷).
fn normal_cumulative(x: f32) -> f32 {
    let z = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = 1.0 - poly * exp(-z * z);
    return 0.5 + 0.5 * select(-erf, erf, x >= 0.0);
}

// The standard normal law's quantile at a share `p` in (0, 1), by Abramowitz & Stegun 26.2.23 (|error| < 4.5 × 10⁻⁴).
fn normal_quantile(p: f32) -> f32 {
    let q = min(p, 1.0 - p);
    let t = sqrt(-2.0 * log(q));
    let z = t - (2.515517 + t * (0.802853 + t * 0.010328)) / (1.0 + t * (1.432788 + t * (0.189269 + t * 0.001308)));
    return select(z, -z, p < 0.5);
}

// ★ THE SHARE OF THE SEA WHITE under the 10 m wind `u` (m/s), Callaghan et al. (2008).
fn whitecap_share(u: f32) -> f32 {
    let low = max(u - WHITECAP_ONSET, 0.0);
    let high = u + WHITECAP_SHIFT;
    return select(WHITECAP_LOW * low * low * low, WHITECAP_HIGH * high * high * high, u > WHITECAP_CROSS);
}

// ★ THE SEA'S SURFACE at a pixel: its normal, the slope variance its glint keeps, and the share of it covered by foam.
struct SeaSurface {
    normal: vec3<f32>,
    variance: f32,
    foam: f32,
}

// ★ THE SEA'S NORMAL AND ITS GLINT'S SLOPE VARIANCE at a point `p` (render space) under the wind `wind` (render space,
// m/s) over `depth` metres of water, for a pixel `foot` metres wide: each band adds its waves along its directions in the
// sea's plane, weighed by the spread at their angle to the wind and by THE PIXEL'S OWN FILTER — the footprint's box by its
// second moment, a wave of wavenumber k keeping H² = exp(−(k·foot)²/12) of its slope variance in the drawn normal — and
// the rest stays in Cox & Munk's variance, which the glint keeps less what the drawn waves show: one continuous rule with
// no step at any distance (W16, B16).
// ★ THE WHITECAPS BY THE SAME RULE (slice S4, ruling B128; `vd_client::waves`, the convergence): the water's orbital motion
// gathers the surface under the crests; its measure J = 1 + ∇·D sums each band's second channel as the slope sums its first,
// under the same filter. J − 1 is Gaussian with the variance the band rows state, so the share of the sea white under the
// wind's law W sets the threshold J_w = 1 + σ Φ⁻¹(W) (Dupuy & Bruneton 2012), and a pixel is white by the chance that its
// J — the drawn part plus the part its filter hides, Gaussian with the hidden variance — stands under it. Far out, where
// every band is hidden, the pixel's share is W itself: no step at any distance. ★ THE WAVES THAT BREAK (MEASURED 2026-10-24:
// with every band's convergence the white stood in pixel-sized specks on the short waves' crests, the 0.5–4 m bands carrying
// as much of J's variance as the swell): J sums the bands between the peak's wavenumber and BREAKING_TOP times it, each by
// its share of that range (in octaves), so the white stands on the crests of the waves that break. ★ THE FOAM GATHERS WHERE
// THE SURFACE CONVERGES (MEASURED 2026-10-24: one reflectance over the whole white stood every whitecap as a smooth oval disc,
// and a density on it as a mottled one): fresh foam (Whitlock's 0.55) covers 0.4 of a whitecap — Koepke's 0.22 its mean —
// and stands where the waves too short to break converge most, the share 0.4 of their convergence J_own under its own
// threshold, by the same chance rule under the pixel's filter. A band across the range's edge feeds both sums, so J_own is
// the short waves' J less its regression on the breaking waves' J (the part that J predicts): the foam's share of every
// whitecap is 0.4 wherever it stands, and the sea's mean reflectance W × 0.22. ★ ONLY WHERE THEY FORM (MEASURED 2026-10-24:
// the whitecaps' sums cost the calm sea stand's main pass about 2 ms, three pairs back to back, the profiles' size not the
// cause): the sums stand under the `SEA_FOAM` define, which a sheet's material carries only where its wind passes the onset.
fn sea_waves(p: vec3<f32>, wind: vec3<f32>, depth: f32, foot: f32) -> SeaSurface {
    let n = normalize(p - table.centre.xyz);
    let base = 2u * table.clock.w + 3u;
    let head = table.rows[base];
    let speed = length(wind);
    let cox_munk = COX_MUNK_FLOOR + COX_MUNK_RATE * speed;
    if head.x < 0.5 || speed < 0.1 {
        return SeaSurface(n, cox_munk, 0.0);
    }
    let g = head.y;
    let bands = u32(head.z);
    let samples = u32(head.w);
    let omega_p = WAVE_PEAK * g / speed;
    let kp2 = (omega_p * omega_p / g) * (omega_p * omega_p / g);
    var grad = vec3<f32>(0.0);
    var resolved = 0.0;
    @if(SEA_FOAM)
    let breaking_lo = log(omega_p * omega_p / g);
    @if(SEA_FOAM)
    let breaking_hi = breaking_lo + log(BREAKING_TOP);
    // The convergence's drawn part, its whole variance and the part the pixel's filter hides.
    @if(SEA_FOAM)
    var converge = 0.0;
    @if(SEA_FOAM)
    var converge_var = 0.0;
    @if(SEA_FOAM)
    var hidden_var = 0.0;
    // The convergence of the waves too short to break: its drawn part and its whole variance.
    @if(SEA_FOAM)
    var short_converge = 0.0;
    @if(SEA_FOAM)
    var short_var = 0.0;
    @if(SEA_FOAM)
    var short_hidden = 0.0;
    @if(SEA_FOAM)
    var shared_var = 0.0;
    let lists = base + 1u + 2u * bands;
    let weights = lists + bands * WAVE_DIRECTIONS;
    let row0 = weights + 2u * bands * WAVE_DIRECTIONS / WAVE_WALK;
    for (var b = 0u; b < bands; b++) {
        let band = table.rows[base + 1u + 2u * b];
        let list = table.rows[base + 2u + 2u * b];
        let count = u32(list.x);
        let k1 = band.y;
        let k2 = band.z;
        // The band's variance (the spectrum's closed integral over [k1, k2]) and the shallow water's factor.
        let km = sqrt(k1 * k2);
        let wh = sqrt(km * max(depth, 0.0));
        let tma = select(select(1.0, 1.0 - 0.5 * (2.0 - wh) * (2.0 - wh), wh <= 2.0), 0.5 * wh * wh, wh <= 1.0);
        let e = WAVE_ALPHA / (4.0 * WAVE_BETA * kp2) * (exp(-WAVE_BETA * kp2 / (k2 * k2)) - exp(-WAVE_BETA * kp2 / (k1 * k1))) * tma;
        // The share the pixel shows; a band under a ten-thousandth of it (its slopes a hundredth of their size, far under
        // one level of the picture) costs no reads.
        let h2 = exp(-(km * foot) * (km * foot) / 12.0);
        // The band's shares of the breaking range and of the waves past it, in octaves (the row's logarithms of k1, k2).
        @if(SEA_FOAM)
        let breaks = clamp((min(list.w, breaking_hi) - max(list.z, breaking_lo)) / (list.w - list.z), 0.0, 1.0);
        @if(SEA_FOAM)
        let shorter = clamp((list.w - max(list.z, breaking_hi)) / (list.w - list.z), 0.0, 1.0);
        @if(SEA_FOAM)
        converge_var += breaks * breaks * e * list.y;
        @if(SEA_FOAM)
        hidden_var += breaks * breaks * (1.0 - h2) * e * list.y;
        @if(SEA_FOAM)
        short_var += shorter * shorter * e * list.y;
        @if(SEA_FOAM)
        short_hidden += shorter * shorter * (1.0 - h2) * e * list.y;
        @if(SEA_FOAM)
        shared_var += breaks * shorter * e * list.y;
        if e < 1e-8 || h2 < 1e-4 {
            continue;
        }
        resolved += h2 * e * k1 * k2;
        // The band's list: the directions its spread keeps under the eye's wind, the strongest first — each row the
        // direction over the band's period with the eye's place along it in periods, each weight the root of its share.
        // Each direction's slope runs along its own direction; the part in the sea's plane is taken once, at the end (the
        // projection is linear, so the sum of the projections is the projection of the sum). ★ FOUR DIRECTIONS A STEP
        // (the speed step, part nine): their reads stand in flight together; a padded direction weighs nought.
        var band_grad = vec3<f32>(0.0);
        @if(SEA_FOAM)
        var band_converge = 0.0;
        let entry0 = lists + b * WAVE_DIRECTIONS;
        let weight0 = weights + 2u * b * WAVE_DIRECTIONS / WAVE_WALK;
        let profile = row0 + b * samples / 2u;
        for (var i = 0u; i < count; i += WAVE_WALK) {
            let d0 = table.rows[entry0 + i];
            let d1 = table.rows[entry0 + i + 1u];
            let d2 = table.rows[entry0 + i + 2u];
            let d3 = table.rows[entry0 + i + 3u];
            let w = table.rows[weight0 + 2u * (i / WAVE_WALK)];
            let s0 = wave_profile_at(profile, dot(p, d0.xyz) + d0.w, samples);
            let s1 = wave_profile_at(profile, dot(p, d1.xyz) + d1.w, samples);
            let s2 = wave_profile_at(profile, dot(p, d2.xyz) + d2.w, samples);
            let s3 = wave_profile_at(profile, dot(p, d3.xyz) + d3.w, samples);
            band_grad += (w.x * s0.x) * d0.xyz + (w.y * s1.x) * d1.xyz + (w.z * s2.x) * d2.xyz + (w.w * s3.x) * d3.xyz;
            @if(SEA_FOAM)
            let wc = table.rows[weight0 + 2u * (i / WAVE_WALK) + 1u];
            @if(SEA_FOAM)
            band_converge += dot(wc, vec4<f32>(s0.y, s1.y, s2.y, s3.y));
        }
        // The rows carry the directions over the period: the period turns them back.
        grad += (sqrt(h2 * e) * band.x) * band_grad;
        @if(SEA_FOAM)
        converge += breaks * sqrt(h2 * e) * band_converge;
        @if(SEA_FOAM)
        short_converge += shorter * sqrt(h2 * e) * band_converge;
    }
    grad = grad - dot(grad, n) * n;
    // The share white: the law's share W of the sea under the threshold J_w; the pixel's chance that its convergence, the
    // drawn part and the hidden Gaussian part, stands under it. A share stays short of the whole sea, the quantile's domain
    // (the law reaches it only past 50 m/s).
    @if(SEA_FOAM)
    let share = min(whitecap_share(speed), 0.9999999);
    @if(SEA_FOAM)
    if share <= 0.0 {
        return SeaSurface(normalize(n - grad), max(cox_munk - resolved, COX_MUNK_FLOOR), 0.0);
    }
    @if(SEA_FOAM)
    let below = sqrt(converge_var) * normal_quantile(share);
    @if(SEA_FOAM)
    let white = normal_cumulative((below - converge) / max(sqrt(hidden_var), 1e-4));
    @if(SEA_FOAM)
    let lean = shared_var / max(converge_var, 1e-12);
    @if(SEA_FOAM)
    let own = short_converge - lean * converge;
    @if(SEA_FOAM)
    let own_var = max(short_var - lean * shared_var, 1e-12);
    @if(SEA_FOAM)
    let gathered = sqrt(own_var) * normal_quantile(WHITECAP_REFLECTANCE / FOAM_REFLECTANCE);
    @if(SEA_FOAM)
    let fresh = normal_cumulative((gathered - own) / max(sqrt(min(short_hidden, own_var)), 1e-4));
    @if(SEA_FOAM)
    return SeaSurface(normalize(n - grad), max(cox_munk - resolved, COX_MUNK_FLOOR), white * fresh);
    @if(!SEA_FOAM)
    return SeaSurface(normalize(n - grad), max(cox_munk - resolved, COX_MUNK_FLOOR), 0.0);
}

// ★ THE BREAKING DEPTH (slice S5): McCowan (1894), a wave breaks when its height passes 0.78 of the water's depth; the
// sea's significant height `4σ` is held under it, so the water's motion fades to nought at the waterline.
const BREAKING_DEPTH: f32 = 0.78;

// ★ A BAND'S MOTION IN ITS OWN σ (slice S5; `vd_client::waves::MOTION_SIGMAS`): three for the lift and three for the shift.
const MOTION_SIGMAS: f32 = 6.0;
// ★ THE REST OF A BAND'S SPREAD'S SHARE OF THE LEAST MOTION DRAWN (ruling B157; `vd_client::waves::MOTION_REST`).
const MOTION_REST: f32 = 0.5;

// ★ THE WAVES' MOTION AT A WATER VERTEX (slice S5; rulings B128, B129; `vd_client::waves`, the motion rows): the water's
// own vertex (`vd_client::top`) at its rest place `p` (render space) moves by the surface particle's motion of deep water's
// linear theory — each component `a cos(k s + ψ)` up along the radial and `−a sin(k s + ψ)` along its direction (Phillips
// 1977: Gerstner's motion with the sea's own steepness, no chop setting) — summed over the bands as the fragment's slopes
// are (the same spectrum, shallow factor, spread and walk), at this frame's second (`now`) and the frame before's (`last`,
// the motion prepass's), the two in one walk of the directions. A band keeps `exp(−(k·f)²/12)` of its height under THE
// VERTEX'S FOOTPRINT `f` (the motion header's footprint per metre times the vertex's distance `dist` — the distance alone,
// never the rung: a finer rung's vertex and the coarser one under it move alike, B16). ★ ONLY THE MOTION AN EYE CAN SEE
// (`vd_client::waves::MOTION_FLOOR_PIXELS`): a band whose motion (MOTION_SIGMAS of its σ) stands under the header's least
// motion at the vertex (a quarter of the screen's pixel) adds none, fading in to twice that; past the whole sea's σ
// (Pierson & Moskowitz's closed integral, every band's variance a part of it) no band passes, and the vertex does no sum.
// The motion header: the footprint and the least drawn per metre of distance, the seconds since the frame before's.
// The sea's significant height stays under BREAKING_DEPTH of the depth, so the shore's vertex — shared with the ground's
// triangles — never leaves its place. The picture's pass reads `now` alone, the same arithmetic as the prepass's, so the
// two depths agree.
struct WaveMotion {
    now: vec3<f32>,
    last: vec3<f32>,
}

fn sea_motion(p: vec3<f32>, wind: vec3<f32>, depth: f32, dist: f32) -> WaveMotion {
    let still = WaveMotion(vec3<f32>(0.0), vec3<f32>(0.0));
    let base = 2u * table.clock.w + 3u;
    let head = table.rows[base];
    let speed = length(wind);
    if head.x < 0.5 || speed < 0.1 {
        return still;
    }
    let g = head.y;
    let bands = u32(head.z);
    let samples = u32(head.w);
    let lists = base + 1u + 2u * bands;
    let weights = lists + bands * WAVE_DIRECTIONS;
    let profiles = weights + 2u * bands * WAVE_DIRECTIONS / WAVE_WALK;
    let motion = profiles + bands * samples / 2u;
    let motion_view = table.rows[motion];
    let foot = dist * motion_view.x;
    let least = max(dist * motion_view.y, 1e-6);
    // The longest band (the last) is the last to fade: past its ten-thousandth no band moves the vertex.
    let longest = table.rows[base + 1u + 2u * (bands - 1u)];
    let k_long = sqrt(longest.y * longest.z) * foot;
    let omega_p = WAVE_PEAK * g / speed;
    let kp2 = (omega_p * omega_p / g) * (omega_p * omega_p / g);
    if foot <= 0.0 || k_long * k_long > 110.5 || MOTION_SIGMAS * sqrt(WAVE_ALPHA / (4.0 * WAVE_BETA * kp2)) <= least {
        return still;
    }
    let n = normalize(p - table.centre.xyz);
    let frame_span = bands * samples / 2u;
    var lift = vec2<f32>(0.0);
    var shift_now = vec3<f32>(0.0);
    var shift_last = vec3<f32>(0.0);
    var total = 0.0;
    for (var b = 0u; b < bands; b++) {
        let band = table.rows[base + 1u + 2u * b];
        let list = table.rows[base + 2u + 2u * b];
        let count = u32(list.x);
        let k1 = band.y;
        let k2 = band.z;
        let km = sqrt(k1 * k2);
        let wh = sqrt(km * max(depth, 0.0));
        let tma = select(select(1.0, 1.0 - 0.5 * (2.0 - wh) * (2.0 - wh), wh <= 2.0), 0.5 * wh * wh, wh <= 1.0);
        let e = WAVE_ALPHA / (4.0 * WAVE_BETA * kp2) * (exp(-WAVE_BETA * kp2 / (k2 * k2)) - exp(-WAVE_BETA * kp2 / (k1 * k1))) * tma;
        total += e;
        let h2 = exp(-(km * foot) * (km * foot) / 12.0);
        let a = sqrt(h2 * e);
        let seen = clamp(MOTION_SIGMAS * a / least - 1.0, 0.0, 1.0);
        if e < 1e-8 || h2 < 1e-4 || seen <= 0.0 {
            continue;
        }
        // ★ THE FRAME BEFORE ONLY WHERE IT DIFFERS (the motion prepass's): a band whose motion changes by under the least
        // drawn over the seconds since the frame before's (its deep-water frequency `√(g k)`, the fastest it turns) reads
        // this frame's profiles for both.
        let moving = MOTION_SIGMAS * a * sqrt(g * km) * motion_view.z >= least;
        var band_lift = vec2<f32>(0.0);
        var band_now = vec3<f32>(0.0);
        var band_last = vec3<f32>(0.0);
        let entry0 = lists + b * WAVE_DIRECTIONS;
        let weight0 = weights + 2u * b * WAVE_DIRECTIONS / WAVE_WALK;
        let rows_now = motion + 1u + b * samples / 2u;
        let rows_last = rows_now + frame_span;
        // ★ THE LEAST MOTION DRAWN, DIRECTION BY DIRECTION (ruling B157; `vd_client::waves::MOTION_FLOOR_PIXELS`): the
        // directions come strongest first with their shares summing to one, and the vertex stops once the ones it has not
        // read move it by under half the least motion drawn (their σ the band's over the share left; the other half is the
        // whole bands' rule) — the fragment's slopes still read every one.
        var spread = 0.0;
        for (var i = 0u; i < count; i += WAVE_WALK) {
            let d0 = table.rows[entry0 + i];
            let d1 = table.rows[entry0 + i + 1u];
            let d2 = table.rows[entry0 + i + 2u];
            let d3 = table.rows[entry0 + i + 3u];
            let w = table.rows[weight0 + 2u * (i / WAVE_WALK)];
            let u0 = dot(p, d0.xyz) + d0.w;
            let u1 = dot(p, d1.xyz) + d1.w;
            let u2 = dot(p, d2.xyz) + d2.w;
            let u3 = dot(p, d3.xyz) + d3.w;
            let s0 = wave_profile_at(rows_now, u0, samples);
            let s1 = wave_profile_at(rows_now, u1, samples);
            let s2 = wave_profile_at(rows_now, u2, samples);
            let s3 = wave_profile_at(rows_now, u3, samples);
            var l0 = s0;
            var l1 = s1;
            var l2 = s2;
            var l3 = s3;
            if moving {
                l0 = wave_profile_at(rows_last, u0, samples);
                l1 = wave_profile_at(rows_last, u1, samples);
                l2 = wave_profile_at(rows_last, u2, samples);
                l3 = wave_profile_at(rows_last, u3, samples);
            }
            band_lift += vec2<f32>(dot(w, vec4<f32>(s0.x, s1.x, s2.x, s3.x)), dot(w, vec4<f32>(l0.x, l1.x, l2.x, l3.x)));
            band_now += (w.x * s0.y) * d0.xyz + (w.y * s1.y) * d1.xyz + (w.z * s2.y) * d2.xyz + (w.w * s3.y) * d3.xyz;
            band_last += (w.x * l0.y) * d0.xyz + (w.y * l1.y) * d1.xyz + (w.z * l2.y) * d2.xyz + (w.w * l3.y) * d3.xyz;
            spread += dot(w, w);
            if MOTION_SIGMAS * a * sqrt(max(1.0 - spread, 0.0)) <= MOTION_REST * least {
                break;
            }
        }
        // The rows carry the directions over the period: the period turns them back.
        let c = a * seen;
        lift += c * band_lift;
        shift_now -= (c * band.x) * band_now;
        shift_last -= (c * band.x) * band_last;
    }
    shift_now = shift_now - dot(shift_now, n) * n;
    shift_last = shift_last - dot(shift_last, n) * n;
    let hold = min(1.0, BREAKING_DEPTH * max(depth, 0.0) / max(4.0 * sqrt(total), 1e-6));
    return WaveMotion(hold * (lift.x * n + shift_now), hold * (lift.y * n + shift_last));
}

// ★ THE EYE'S ROW (`vd_client::substance::ladder_head_row`, the band table's row the pole row's last word names): the eye's
// height over the ladder radius, the wind's speed under the eye (m/s), a narrower river's depth at its full share (metres;
// `vd_client::narrow_river`) and one where the row is written; all nought where the realm states no body.
fn eye_row() -> vec4<f32> {
    let at = u32(max(table.pole.w, 0.0));
    let row = table.rows[at];
    return select(vec4<f32>(0.0), row, at != 0u && row.w > 0.5);
}

// ★ THE SURROUNDINGS IN THE WATER (ruling B347's pricing; `VD_WATER_SSR=1`): the ray the water reflects toward the eye, marched in
// clip space from the pixel's place 400 m out (its steps denser near the surface) against the depth prepass; where it passes
// behind the drawn scene within a thickness that grows with the distance, the opaque scene's colour there (the engine's
// transmission copy, taken before the water) stands in the sky's place in the water's reflection — Schlick's Fresnel at the
// water's 0.02, faded at the picture's edges and as the surface roughens. A ray that leaves the picture or meets nothing keeps
// the sky (the engine's environment light, unchanged).
// ★ ITS TERMS, NOTHING SUBTRACTED (2026-12-04, the red trunks of B355, ruling B357 "Reflection first"): the march returns the hit's
// colour, the sky it replaces, Schlick's Fresnel and the hit's WEIGHT (its edge fade times the smooth surface's share; nought with no
// hit); the caller lowers the engine's own sky reflection by that weight (its specular occlusion — the engine's own screen-space
// reflection's form, Bevy's `use_ssr`) and adds the hit at it. MEASURED before: the former `fresnel·(seen − sky)` added over the lit
// water subtracted an ESTIMATE of the sky the engine had reflected (along the level surface's mirror, Schlick's) from a reflection the
// engine made along the waves' own normals by its split-sum response; where the estimate held more blue, a grey trunk's reflection
// went red-brown (`VD_WATER_SSR_PROBE=neg` marks where a channel fell under nought; `VD_WATER_SSR_SUBTRACT=1` draws that form).
@if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE)
struct WaterHit {
    seen: vec3<f32>,
    sky: vec3<f32>,
    fresnel: f32,
    weight: f32,
}

@if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE)
fn water_reflection(p: vec3<f32>, rough: f32) -> WaterHit {
    var none: WaterHit;
    none.seen = vec3<f32>(0.0);
    none.sky = vec3<f32>(0.0);
    none.fresnel = 0.0;
    none.weight = 0.0;
    let eye = view.world_position.xyz;
    let v = normalize(eye - p);
    // ★ THE RAY BY THE SURFACE'S SMOOTH PART (the level water, its radial): one coherent mirror ray a pixel; the waves' roughness
    // widens the read below instead of scattering each pixel's ray (MEASURED before: each pixel's own wave normal under the open
    // wind's roughness drew a speckled band, no mirror).
    let up = normalize(p - table.centre.xyz);
    let r = reflect(-v, up);
    if dot(r, up) <= 0.0 || rough > 0.75 {
        return none;
    }
    let reach = 400.0;
    let c0 = view.clip_from_world * vec4<f32>(p, 1.0);
    var c1 = view.clip_from_world * vec4<f32>(p + r * reach, 1.0);
    // Keep the segment in front of the eye (w past a small margin).
    if c1.w < 0.05 {
        let t = (c0.w - 0.05) / max(c0.w - c1.w, 1.0e-6);
        c1 = mix(c0, c1, t);
    }
    let size = view.viewport.zw;
    // ★ THE MARCH JITTERED BY THE PIXEL AND THE FRAME (B349's refinement): the steps' offset and the blur's turn drawn from a hash of
    // the pixel and the frame's clock, so the reconstruction's accumulation averages the hits through thin blades and the blur's taps
    // (MEASURED before: the fixed march drew the reflection blocky and patchy through the grass).
    let pix0 = (c0.xy / c0.w * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5)) * size;
    // ★ THE RAY'S SPAN ON THE PICTURE (B359, the black wedge at the far sea's horizon: `VD_WATER_SSR=0` drew open sea there): where
    // the reflected ray's reach covers only a few pixels the picture holds nothing for it to cross — the march's "hits" were the
    // surface's own neighbourhood, the dark ground under the water — so the reflection fades out under six pixels of span and is
    // gone under two; the sky the engine reflects stands.
    let pix1 = (c1.xy / c1.w * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5)) * size;
    let span_w = smoothstep(2.0, 6.0, length(pix1 - pix0));
    if span_w <= 0.0 {
        return none;
    }
    var seed = (u32(pix0.x) * 1973u) ^ (u32(pix0.y) * 9277u) ^ (table.clock.x * 26699u);
    seed = (seed ^ (seed >> 16u)) * 0x7feb352du;
    seed = (seed ^ (seed >> 15u)) * 0x846ca68bu;
    seed = seed ^ (seed >> 16u);
    let jitter = f32(seed & 0xffffu) / 65536.0;
    let turn = f32(seed >> 16u) / 65536.0 * 6.2831853;
    var hit = -1.0;
    var lo = 0.0;
    var prev_w = c0.w;
    let steps = 48u;
    for (var i = 1u; i <= steps; i++) {
        let t = (f32(i) - jitter) / f32(steps);
        let t2 = t * t;
        let q = mix(c0, c1, t2);
        let ndc = q.xyz / q.w;
        if abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 {
            break;
        }
        let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        let scene = textureLoad(under_views::depth_prepass_texture, vec2<i32>(uv * size + view.viewport.xy), 0);
        // Reverse depth: the ray behind the scene where its depth is the smaller; the gap as the view distances' (w ∝ 1/z).
        // ★ A HIT ONLY WHERE THE RAY CROSSES THE DRAWN SURFACE (ruling B351, the far river band): its gap behind the surface no
        // more than its own advance over this step (and half a metre for a thin surface), so the ray passed through that surface
        // between two samples. MEASURED before: a gap of 2 m + 2 % of the distance (52 m at 2.5 km) took every crown the rising
        // ray passed BEHIND as its hit, and a narrow river seen at a grazing 3° from 123 m mirrored the savanna seen from above —
        // an ochre band from the rung where its near water ended (`VD_WATER_SSR=0` drew the river one blue-grey water to the
        // horizon). A ray behind a nearer surface goes on; with no crossing the sky stands (the picture holds nothing more).
        let ray_w = q.w;
        if ndc.z < scene && scene > 0.0 {
            let scene_w = ray_w * ndc.z / scene;
            if ray_w - scene_w <= abs(ray_w - prev_w) + 0.5 {
                hit = t2;
                break;
            }
        }
        prev_w = ray_w;
        lo = t2;
    }
    if hit < 0.0 {
        return none;
    }
    // Refine between the last step in front and the hit.
    var a = lo;
    var b = hit;
    for (var k = 0u; k < 5u; k++) {
        let m = 0.5 * (a + b);
        let q = mix(c0, c1, m);
        let ndc = q.xyz / q.w;
        let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
        let scene = textureLoad(under_views::depth_prepass_texture, vec2<i32>(uv * size + view.viewport.xy), 0);
        if ndc.z < scene {
            b = m;
        } else {
            a = m;
        }
    }
    let q = mix(c0, c1, b);
    let ndc = q.xyz / q.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    // ★ THE READ WIDENED BY THE ROUGHNESS: GGX's α (the perceptual roughness squared) is the reflected lobe's half-width in radians
    // near the mirror; at the hit `b·reach` metres along the ray it spans that times the distance, seen from the eye over the hit's
    // own distance (`q.w`), on the screen by the projection's scale — nine taps on a disc (a Vogel spiral), held inside the picture.
    let alpha = rough * rough;
    let spread_ndc = alpha * (b * reach) / max(q.w, 1.0e-3) * view.clip_from_view[1][1];
    let radius_px = min(0.5 * spread_ndc * size.y, 0.06 * size.y);
    var seen = vec3<f32>(0.0);
    for (var k = 0u; k < 9u; k++) {
        let rr = radius_px * sqrt((f32(k) + 0.5) / 9.0);
        let ang = f32(k) * 2.39996323 + turn;
        let px = clamp(uv * size + rr * vec2<f32>(cos(ang), sin(ang)), vec2<f32>(0.5), size - vec2<f32>(1.5));
        seen += textureLoad(under_views::view_transmission_texture, vec2<i32>(px + view.viewport.xy), 0).rgb;
    }
    seen = seen / 9.0;
    let sky = under_sky(r, rough, false) * under_views::light_probes.intensity_for_view * view.exposure;
    let edge = smoothstep(1.0, 0.85, max(abs(ndc.x), abs(ndc.y)));
    let smooth_surface = 1.0 - smoothstep(0.5, 0.75, rough);
    let cos_v = max(dot(up, v), 0.0);
    var out: WaterHit;
    out.seen = seen;
    out.sky = sky;
    out.fresnel = 0.02 + 0.98 * pow(1.0 - cos_v, 5.0);
    out.weight = edge * smooth_surface * span_w;
    return out;
}

// ★ THE RIVERS' STATIONARY WAVES (R3, ruling B346; `vd_client::waves::RIVER_ROWS`, `vd_terrain::fine::hydraulics`): on a
// river's own water (`river`: its flow along the point's east and north, its wavenumber k0 and one, interpolated across the
// sheet's triangles — the bank's points carry nought, so the waves fade to the bank), the waves that stand still on its current
// over its bed (Dolcetti et al. 2022 eq. 8, k0 from the CPU), in the directions about upstream by Dolcetti & García Nava 2019's
// spread exp{b[cos(θ − π) − 1]}, their RMS height the named gravel steepness over k0 (no law gives it). Each direction of the
// block's (fixed on the planet, the eye's offset along it in periods) carries the two harmonics of the period about k0 over its
// part in the plane, their weights' squares summing to one (the variance kept, no step along a river); the pixel shows each by
// the footprint's filter, the rest is its glint's variance. Returns the slopes' gradient (render space) and that variance.
fn river_waves(p: vec3<f32>, river: vec4<f32>, foot: f32) -> vec4<f32> {
    let presence = river.w;
    if presence < 0.01 || river.z <= 0.0 {
        return vec4<f32>(0.0);
    }
    let k0 = river.z / presence;
    let base = 2u * table.clock.w + 3u;
    let head = table.rows[base];
    if head.x < 0.5 {
        return vec4<f32>(0.0);
    }
    let bands = u32(head.z);
    let samples = u32(head.w);
    let lists = base + 1u + 2u * bands;
    let weights = lists + bands * WAVE_DIRECTIONS;
    let profiles = weights + 2u * bands * WAVE_DIRECTIONS / WAVE_WALK;
    // After the waves' motion rows (its header and each band's two profiles).
    let at = profiles + bands * samples / 2u + 1u + bands * samples;
    let rhead = table.rows[at];
    let period = rhead.x;
    let count = u32(rhead.y);
    if period <= 0.0 || count == 0u {
        return vec4<f32>(0.0);
    }
    let spread = rhead.z;
    let r = normalize(p - table.centre.xyz);
    let east = normalize(cross(table.pole.xyz, r));
    let north = cross(r, east);
    let along = river.xy / presence;
    let downstream = normalize(east * along.x + north * along.y);
    var total = 0.0;
    for (var j = 0u; j < count; j++) {
        let d = table.rows[at + 1u + 2u * j].xyz;
        let t = d - dot(d, r) * r;
        let len = length(t);
        if len < 0.5 {
            continue;
        }
        total += exp(spread * (dot(t / len, -downstream) - 1.0));
    }
    if total <= 0.0 {
        return vec4<f32>(0.0);
    }
    let tau = 6.2831853;
    let sigma = rhead.w / k0;
    var grad = vec3<f32>(0.0);
    var hidden = 0.0;
    for (var j = 0u; j < count; j++) {
        let row = table.rows[at + 1u + 2u * j];
        let d = row.xyz;
        let t = d - dot(d, r) * r;
        let len = length(t);
        if len < 0.5 {
            continue;
        }
        let w = exp(spread * (dot(t / len, -downstream) - 1.0)) / total;
        if w < 1.0e-3 {
            continue;
        }
        let a = sigma * sqrt(2.0 * w) * presence;
        let psi = table.rows[at + 2u + 2u * j].x;
        let nf = k0 * period / (tau * len);
        let n0 = floor(nf);
        let part = nf - n0;
        let s = dot(d, p);
        for (var h = 0u; h < 2u; h++) {
            let n = n0 + f32(h);
            if n < 1.0 {
                continue;
            }
            let amp = a * select(sqrt(1.0 - part), sqrt(part), h == 1u);
            let kn = tau * n / period;
            let kappa = kn * len;
            let phase = kn * s + tau * fract(n * row.w) + psi;
            let keep = exp(-(kappa * foot) * (kappa * foot) / 24.0);
            grad += -amp * kn * sin(phase) * keep * t;
            hidden += 0.5 * amp * amp * kappa * kappa * (1.0 - keep * keep);
        }
    }
    return vec4<f32>(grad, hidden);
}

// ★ THE WIND UNDER THE EYE (ruling B344; `vd_client::substance::ladder_wind_row`, the ladder head's second row): its vector in
// this frame's render space (m/s); nought where the row is not written.
fn eye_wind() -> vec3<f32> {
    let at = u32(max(table.pole.w, 0.0));
    let row = table.rows[at + 1u];
    return select(vec3<f32>(0.0), row.xyz, at != 0u && row.w > 0.5);
}

// ★ A NARROWER RIVER'S TINT (slice V4, ruling B331; `vd_client::narrow_river`): the share `s` of the place its water covers
// (its width over the finest level's cell), and the water there by the sea's own law (the water's colour above): its bed — the
// ground's paint beneath, wet through by Lekner & Dorf's law ([`wet_albedo`]; the sea sand's own interim: Zhang & Voss 2006 put
// a submerged sand between its wet and dry albedo, the wet one the lower bound) — seen through its depth, the irradiance reflectance `R = R∞ (1 − e^(−2KH)) + A e^(−2KH)` (Maritorena,
// Morel & Gentili 1994) along the sun's ray bent into the water, passed up through the surface (Austin's factor). The depth is
// Leopold & Maddock's mean depth at the width `s` states, `H = H₁ s^0.8` (the river's `d ∝ Q^0.4`, `w ∝ Q^0.5`; `H₁` the depth
// at a full share, the eye's row). The light the surface reflects is the water's coat ([`sea_waves`], ruling B344).
fn river_paint(floor: vec3<f32>, share: f32, radial: vec3<f32>) -> vec3<f32> {
    let depth = eye_row().z * pow(max(share, 0.0), 0.8);
    let sun = table.rows[2u * table.clock.w + 2u];
    let cos_sun = select(1.0, max(dot(radial, sun.xyz), 0.0), sun.w > 0.5);
    let mu = sqrt(1.0 - (1.0 - cos_sun * cos_sun) / (WATER_INDEX * WATER_INDEX));
    let through = exp(-2.0 * (WATER_ABSORB + WATER_BACKSCATTER) / mu * depth);
    let deep = WATER_DEEP_SHARE * WATER_BACKSCATTER / WATER_ABSORB;
    return mix(floor, WATER_UP * mix(deep, wet_albedo(floor), through), share);
}


// ★ THE SHADE AND THE PAINT FROM A PIECE'S DETAIL MAP (ruling B124) at a fragment: both levels sampled at the fragment's
// place — the fine level's texel of the finer rung's column `a' = 2u + ½` is `a' + 2` (`vd_client::detail::FINE_FIRST`),
// the own level's of column `u` is `u + 1` (`OWN_FIRST`), each at its texel's centre — and blended across the fade-out
// band as the shape is (item 20: whole, the fine level; at the band's far edge the own level, which the next coarser
// piece shades with as ITS fine level there). The normal turns from the piece's frame into the world's; the rock is the
// slope's law at that normal (`vd_terrain::surface::rock_share`); the snow is the vertices' word over the line; the river
// the map's share.
struct DetailShade {
    normal: vec3<f32>,
    paint: vec3<f32>,
    // ★ The textured share of the pixel (nought: the material's own roughness stands), its roughness and occlusion.
    textured: f32,
    rough: f32,
    occlusion: f32,
    // ★ The share of the star's direct light the pixel's own textures let through (B187; one: all of it).
    lit: f32,
    // ★ The crowns' cover, its broad-leaf share, its species group's code (T2a; the canopy term's input) and the stand's trunk
    // space over its crowns' depth (B302).
    canopy: vec4<f32>,
    // ★ The narrower river's share of the pixel (slice V4): its water coat's strength ([`sea_waves`], ruling B344).
    river: f32,
}

// `dp`, `dq`: the pixel's world derivatives, taken where every pixel of its quad still runs.
// ★ THE COVERAGE-KEPT HEIGHT BLEND (ruling B217; the surface design §6.3 item 4): each class and each kind shows where its
// texture's height stands, in place of every texture's deviation mixed at its share's contrast. A layer's height read
// through its distribution is its QUANTILE, uniform over the layer at every mip (`height_quantile`), and the layers are
// independent, so every choice below covers exactly its share: the pixel's mean stays the law colours' and the far view's
// mean holds. The edges are soft over HEIGHT_BLEND_BAND of quantile (the try's number), and each choice fades back to its
// share as its layers' textures fade (past their last shown mip there is nothing to choose by).
const HEIGHT_BLEND_BAND: f32 = 0.06;

// One quantile `q` (uniform) against the share `t`: one where `q` passes `1 − t`, softly.
fn share_pick(t: f32, q: f32, near: f32) -> f32 {
    let band = min(HEIGHT_BLEND_BAND, min(t, 1.0 - t));
    let pick = select(t, smoothstep(1.0 - t - band, 1.0 - t + band, q), band > 1.0e-4);
    return mix(t, pick, near);
}

// Two independent quantiles' difference `d` (triangular over [−1, 1]) against the first's share `t`: one where `d` passes
// the threshold `t` sets (`P(d > θ) = t`), softly.
fn pair_pick(t: f32, d: f32, near: f32) -> f32 {
    let theta = select(sqrt(2.0 * (1.0 - t)) - 1.0, 1.0 - sqrt(2.0 * t), t <= 0.5);
    let band = min(HEIGHT_BLEND_BAND, 0.5 * (1.0 - abs(theta)));
    let pick = select(t, smoothstep(theta - band, theta + band, d), band > 1.0e-4 && t > 0.0 && t < 1.0);
    return mix(t, pick, near);
}

// The larger of two independent quantiles (its distribution `x²`) against the share `t`: one where it passes `√(1 − t)`.
fn max_pick(t: f32, q: f32, near: f32) -> f32 {
    let x = sqrt(1.0 - t);
    let band = min(HEIGHT_BLEND_BAND, min(x, 1.0 - x));
    let pick = select(t, smoothstep(x - band, x + band, q), band > 1.0e-4);
    return mix(t, pick, near);
}

// A layer's law colour (its sidecar's target, the header's first `vec4`), or `fallback` for no layer.
fn layer_law(layer: i32, fallback: vec3<f32>) -> vec3<f32> {
    return select(fallback, bitcast<vec3<f32>>(ground_lattice[u32(max(layer, 0))].xyz), layer >= 0);
}

// ★ A KIND'S SCANS IN ZONES (ruling B217, more textures): a kind with a second scan shows it where its class's second-scale
// scan's quantile `zone` passes a half (softly over VARIANT_BAND), its first scan elsewhere — only one read outside the band.
// Both scans are normalised to the kind's law colour, so the mean is the kind's either way. `zone` below nought: the first
// scan (the second scale far). Returns the read and the layer shown most.
const VARIANT_BAND: f32 = 0.06;
struct KindRead {
    read: LayerRead,
    layer: i32,
}
fn kind_read(primary: i32, variant: i32, zone: f32, slot: u32, at: vec3<f32>, dp: vec3<f32>, dq: vec3<f32>,
             up: vec3<f32>, haze: f32) -> KindRead {
    let v = select(0.0, smoothstep(0.5 - VARIANT_BAND, 0.5 + VARIANT_BAND, zone), variant >= 0 && variant != primary
                   && zone >= 0.0);
    if v <= 0.0 {
        return KindRead(ground_layer(u32(primary), slot, at, dp, dq, up, false, haze), primary);
    }
    if v >= 1.0 {
        return KindRead(ground_layer(u32(variant), slot, at, dp, dq, up, false, haze), variant);
    }
    let a = ground_layer(u32(primary), slot, at, dp, dq, up, false, haze);
    let b = ground_layer(u32(variant), slot, at, dp, dq, up, false, haze);
    return KindRead(LayerRead(mix(a.deviation, b.deviation, v), mix(a.slope, b.slope, v), mix(a.rough, b.rough, v),
                              mix(a.occlusion, b.occlusion, v), mix(a.quantile, b.quantile, v), max(a.near, b.near)),
                    select(primary, variant, v >= 0.5));
}

// ★ THE CLASSES BLENDED BY THEIR KINDS (ruling B217, textures' step two): the weights, the textured shares, each class's
// colour (its law colour and its near texture), the slope, the roughness and occlusion, and the layer each class shows most.
struct KindsBlend {
    w: vec3<f32>,
    tex: vec3<f32>,
    rock_c: vec3<f32>,
    cover_c: vec3<f32>,
    snow_c: vec3<f32>,
    slope: vec3<f32>,
    rough: f32,
    occlusion: f32,
    kinds: vec3<i32>,
}

// ★ EACH CLASS BY ITS TWO KINDS (ruling B218, the owner on the pairs: "The one in the middle looks more believable"): the
// rock's two kinds and the cover's two (`material_words`' pairs) each shown where its texture's height stands over the
// other's by its split (their quantiles' difference), at its own law colour — both shifted by one offset so the class's
// mean is still its law-colour mean; the rock over the rest where the higher of its two kinds' quantiles passes the
// threshold its share sets, the snow over the cover where its own quantile passes its share of the rest. The bench's switch
// 262144 shows the kinds in ZONES by the class's second-scale scan instead (`zones`: the rock's and the cover's
// second-scale quantile and nearness; the owner's other choice of B218's pairs). Five layers at most a pixel.
fn kinds_blend(words: MaterialWords, rock: f32, cover: f32, snow: f32, slot: u32, at: vec3<f32>, dp: vec3<f32>,
               dq: vec3<f32>, up: vec3<f32>, haze: f32, zones: vec4<f32>) -> KindsBlend {
    let none = LayerRead(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0, 0.5, 0.0);
    let lr1 = kind_layer(u32(max(words.rock_pair.k1, 0)));
    let lr2 = kind_layer(u32(max(words.rock_pair.k2, 0)));
    let lc1 = kind_layer(u32(max(words.cover_pair.k1, 0)));
    let lc2 = kind_layer(u32(max(words.cover_pair.k2, 0)));
    let ls = i32(fade.layers.w);
    let has_r = lr1 >= 0 && rock >= SHARE_FLOOR;
    let two_r = has_r && lr2 >= 0 && lr2 != lr1 && words.rock_pair.split < 1.0;
    let has_c = lc1 >= 0 && cover >= SHARE_FLOOR;
    let two_c = has_c && lc2 >= 0 && lc2 != lc1 && words.cover_pair.split < 1.0;
    let has_s = ls >= 0 && snow >= SHARE_FLOOR;
    var r1 = none;
    var r2 = none;
    var c1 = none;
    var c2 = none;
    var sn = none;
    // The second scans' zones: each class's second-scale quantile where that scale reads, else the first scans.
    let zr = select(-1.0, zones.x, zones.y > 0.0);
    let zc = select(-1.0, zones.z, zones.w > 0.0);
    var er1 = lr1;
    var er2 = lr2;
    var ec1 = lc1;
    var ec2 = lc2;
    if has_r {
        let k = kind_read(lr1, kind_variant(u32(max(words.rock_pair.k1, 0))), zr, slot, at, dp, dq, up, haze);
        r1 = k.read;
        er1 = k.layer;
    }
    if two_r {
        let k = kind_read(lr2, kind_variant(u32(max(words.rock_pair.k2, 0))), zr, slot, at, dp, dq, up, haze);
        r2 = k.read;
        er2 = k.layer;
    }
    if has_c {
        let k = kind_read(lc1, kind_variant(u32(max(words.cover_pair.k1, 0))), zc, slot, at, dp, dq, up, haze);
        c1 = k.read;
        ec1 = k.layer;
    }
    if two_c {
        let k = kind_read(lc2, kind_variant(u32(max(words.cover_pair.k2, 0))), zc, slot, at, dp, dq, up, haze);
        c2 = k.read;
        ec2 = k.layer;
    }
    if has_s {
        sn = ground_layer(u32(ls), slot, at, dp, dq, up, false, haze);
    }
    // The kinds within each class (their split), then the rock over the rest, then the snow over the cover.
    let rs = select(1.0, words.rock_pair.split, two_r);
    let cs = select(1.0, words.cover_pair.split, two_c);
    let by_zones = (u32(fade.surface.z) & 262144u) != 0u;
    let sel_r = select(1.0, select(pair_pick(rs, r1.quantile - r2.quantile, max(r1.near, r2.near)),
                                   share_pick(rs, zones.x, zones.y), by_zones), two_r);
    let sel_c = select(1.0, select(pair_pick(cs, c1.quantile - c2.quantile, max(c1.near, c2.near)),
                                   share_pick(cs, zones.z, zones.w), by_zones), two_c);
    var w_r = rock;
    if has_r && by_zones {
        w_r = share_pick(rock, mix(r2.quantile, r1.quantile, sel_r), mix(r2.near, r1.near, sel_r));
    } else if has_r {
        w_r = select(share_pick(rock, r1.quantile, r1.near),
                     max_pick(rock, max(r1.quantile, r2.quantile), max(r1.near, r2.near)), two_r);
    }
    let rest = cover + snow;
    let t = select(0.0, snow / rest, rest > 1.0e-6);
    let sel_s = select(t, share_pick(t, sn.quantile, sn.near), has_s);
    let w = vec3<f32>(w_r, (1.0 - w_r) * (1.0 - sel_s), (1.0 - w_r) * sel_s);
    // Each kind at its own law colour, the pair shifted so the class's mean is its law-colour mean.
    let law_r1 = layer_law(lr1, words.rock);
    let law_r2 = select(law_r1, layer_law(lr2, words.rock), two_r);
    let law_c1 = layer_law(lc1, words.cover);
    let law_c2 = select(law_c1, layer_law(lc2, words.cover), two_c);
    let rock_colour = mix(law_r2, law_r1, sel_r) + words.rock - mix(law_r2, law_r1, rs);
    let cover_colour = mix(law_c2, law_c1, sel_c) + words.cover - mix(law_c2, law_c1, cs);
    var out = KindsBlend(w, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0,
                         vec3<i32>(select(er2, er1, sel_r >= 0.5), select(ec2, ec1, sel_c >= 0.5), ls));
    out.tex = vec3<f32>(select(0.0, w.x, has_r), select(0.0, w.y, has_c), select(0.0, w.z, has_s));
    let rd = mix(r2.deviation, r1.deviation, sel_r);
    let cd = mix(c2.deviation, c1.deviation, sel_c);
    out.rock_c = w.x * rock_colour + out.tex.x * rd;
    out.cover_c = w.y * cover_colour + out.tex.y * cd;
    out.snow_c = w.z * SNOW_ALBEDO + out.tex.z * sn.deviation;
    out.slope = out.tex.x * mix(r2.slope, r1.slope, sel_r) + out.tex.y * mix(c2.slope, c1.slope, sel_c)
        + out.tex.z * sn.slope;
    out.rough = out.tex.x * mix(r2.rough, r1.rough, sel_r) + out.tex.y * mix(c2.rough, c1.rough, sel_c)
        + out.tex.z * sn.rough;
    out.occlusion = out.tex.x * mix(r2.occlusion, r1.occlusion, sel_r)
        + out.tex.y * mix(c2.occlusion, c1.occlusion, sel_c) + out.tex.z * sn.occlusion;
    return out;
}

// ★ THE SNOW'S PATCHY STAGES (the weather's CGAxis scans, 2026-12-18; the weather design §19.3): the photographed stages of a
// thin snow — grass with a little snow (and frozen grass), snow over grass and dirt, snow over a forest's litter, a dark rock's
// own snowy twin — each its layer's own snow share ([`layer_snow_share`], measured at import), between the kind it lies on
// (nought) and the snow whole (one). `vd_client::ground_lattice`'s kinds after the sea floor's.
const KIND_SNOW_GRASS_THIN: u32 = 35u;
const KIND_SNOW_GRASS_DEEP: u32 = 36u;
const KIND_SNOW_LITTER: u32 = 37u;
const KIND_SNOW_ROCK: u32 = 38u;
const NO_KIND: u32 = 0xffffffffu;

// A layer's own snow share (its header's shown word `z`, `detail::DetailAtlas::set_layers`; nought: no stage).
fn layer_snow_share(layer: i32) -> f32 {
    return select(0.0, bitcast<f32>(ground_lattice[u32(fade.layers.x) + u32(max(layer, 0))].z), layer >= 0);
}

// The stages over a kind, thinner first (`NO_KIND` none): the grass's two over the plants' grounds (the desert's, the tundra's,
// the grass's, the scrub's, the wet ground's); the dirt's over the bare ground, the soils, the alluvium and the mud; the litter's
// over the forest floors; the rock's over the rocks, the gravel, the regolith and the shingle. The sands, the salt, the ice and
// the sea floor's kinds take none (the snow over them by its own height, as before).
fn snow_stage_kinds(kind: u32) -> vec2<u32> {
    switch kind {
        case 18u, 19u, 20u, 21u, 26u: {
            return vec2<u32>(KIND_SNOW_GRASS_THIN, KIND_SNOW_GRASS_DEEP);
        }
        case 6u, 7u, 8u, 9u, 11u, 17u, 24u: {
            return vec2<u32>(KIND_SNOW_GRASS_DEEP, NO_KIND);
        }
        case 22u, 23u, 30u, 31u: {
            return vec2<u32>(KIND_SNOW_LITTER, NO_KIND);
        }
        case 0u, 1u, 2u, 3u, 4u, 5u, 10u, 15u, 29u: {
            return vec2<u32>(KIND_SNOW_ROCK, NO_KIND);
        }
        default: {
            return vec2<u32>(NO_KIND, NO_KIND);
        }
    }
}

// A region's chain: its stages' kinds and layers (−1 none) and their own snow shares, thinner first; and the segment round the
// snow's share `s` — its lower and upper stage (0 the bare kind, 1 and 2 the stages, 3 the snow) and the upper one's mean weight
// `u` in it, so `(1 − u)·f_lo + u·f_hi = s`: the region's mean snow is the law's share exactly.
struct SnowChain {
    kind: vec2<u32>,
    layer: vec2<i32>,
    share: vec2<f32>,
    lo: u32,
    hi: u32,
    u: f32,
}

fn snow_chain(kind: u32, s: f32) -> SnowChain {
    let k = snow_stage_kinds(kind);
    let l = vec2<i32>(select(-1, kind_layer(k.x), k.x != NO_KIND), select(-1, kind_layer(k.y), k.y != NO_KIND));
    let f = vec2<f32>(layer_snow_share(l.x), layer_snow_share(l.y));
    var c = SnowChain(k, l, f, 0u, 3u, s);
    let has1 = l.x >= 0 && f.x > 0.0 && f.x < 1.0;
    let has2 = has1 && l.y >= 0 && f.y > f.x && f.y < 1.0;
    if !has1 {
        return c;
    }
    if s <= f.x {
        c.hi = 1u;
        c.u = s / f.x;
    } else if has2 && s <= f.y {
        c.lo = 1u;
        c.hi = 2u;
        c.u = (s - f.x) / (f.y - f.x);
    } else {
        let top = select(f.x, f.y, has2);
        c.lo = select(1u, 2u, has2);
        c.u = (s - top) / (1.0 - top);
    }
    return c;
}

// The chain's weights — the bare kind, the first stage, the second, the snow — where the upper stage shows `sel` of the segment.
fn chain_weights(c: SnowChain, sel: f32) -> vec4<f32> {
    var w = vec4<f32>(0.0);
    w[c.lo] = 1.0 - sel;
    w[c.hi] = w[c.hi] + sel;
    return w;
}

// A region's stage reads (where its weight passes the floor): the lower stage read while the segment is not wholly the upper,
// the upper while it is not wholly the lower; `la`, `lb` the layers shown most (−1 none read).
struct StageReads {
    a: LayerRead,
    b: LayerRead,
    la: i32,
    lb: i32,
}

fn stage_reads(c: SnowChain, region: f32, zone: f32, slot: u32, at: vec3<f32>, dp: vec3<f32>, dq: vec3<f32>, up: vec3<f32>,
               haze: f32) -> StageReads {
    let none = LayerRead(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0, 0.5, 0.0);
    var r = StageReads(none, none, -1, -1);
    if region < SHARE_FLOOR {
        return r;
    }
    let one = (c.lo == 1u && c.u < 1.0) || (c.hi == 1u && c.u > 0.0);
    let two = (c.lo == 2u && c.u < 1.0) || (c.hi == 2u && c.u > 0.0);
    if one && c.layer.x >= 0 {
        let k = kind_read(c.layer.x, kind_variant(c.kind.x), zone, slot, at, dp, dq, up, haze);
        r.a = k.read;
        r.la = k.layer;
    }
    if two && c.layer.y >= 0 {
        let k = kind_read(c.layer.y, kind_variant(c.kind.y), zone, slot, at, dp, dq, up, haze);
        r.b = k.read;
        r.lb = k.layer;
    }
    return r;
}

// The upper stage's share of its segment, shown where its own texture stands highest ([`share_pick`]; the snow's read for the
// snow).
fn upper_pick(c: SnowChain, st: StageReads, sn: LayerRead) -> f32 {
    let q = select(select(sn.quantile, st.b.quantile, c.hi == 2u), st.a.quantile, c.hi == 1u);
    let near = select(select(sn.near, st.b.near, c.hi == 2u), st.a.near, c.hi == 1u);
    return share_pick(c.u, q, near);
}

// A region's colour, textured share, slope, roughness and occlusion from its weights `w` (bare, stages, snow left out): the
// bare kind at its law colour `law` with its read `bare` (`has_bare`), each stage at the law colour toward the snow's by its
// own share with its read.
struct RegionSum {
    colour: vec3<f32>,
    tex: f32,
    slope: vec3<f32>,
    rough: f32,
    occlusion: f32,
    shown: i32,
}

fn region_sum(w: vec4<f32>, law: vec3<f32>, bare: LayerRead, has_bare: bool, bare_layer: i32, c: SnowChain,
              st: StageReads) -> RegionSum {
    let t0 = select(0.0, w.x, has_bare);
    let t1 = select(0.0, w.y, st.la >= 0);
    let t2 = select(0.0, w.z, st.lb >= 0);
    var out: RegionSum;
    out.colour = w.x * law + t0 * bare.deviation
        + w.y * mix(law, SNOW_ALBEDO, c.share.x) + t1 * st.a.deviation
        + w.z * mix(law, SNOW_ALBEDO, c.share.y) + t2 * st.b.deviation;
    out.tex = t0 + t1 + t2;
    out.slope = t0 * bare.slope + t1 * st.a.slope + t2 * st.b.slope;
    out.rough = t0 * bare.rough + t1 * st.a.rough + t2 * st.b.rough;
    out.occlusion = t0 * bare.occlusion + t1 * st.a.occlusion + t2 * st.b.occlusion;
    out.shown = select(select(bare_layer, st.lb, w.z > max(w.x, w.y) && st.lb >= 0), st.la, w.y > max(w.x, w.z) && st.la >= 0);
    return out;
}

// ★ THE CLASSES BLENDED WITH THE SNOW'S STAGES (the snow's patchy stages; `VD_SNOW_STAGES=0` [`kinds_blend`]): the rock's region
// by its BARE share (`bare_rock`, before the snow) and the cover's the rest, each its two kinds by their split as before; then in
// each region the snow's share `snow` drawn through that region's chain ([`snow_chain`]) — so the snow lies on the rock as on
// the cover, every share kept (the rock `bare·(1 − snow)`, the snow `snow`, the cover the rest, as before). The stages count in
// their region's class (its second scale, its wet rock), the snow in the snow's.
fn kinds_blend_staged(words: MaterialWords, bare_rock: f32, snow: f32, slot: u32, at: vec3<f32>, dp: vec3<f32>,
                      dq: vec3<f32>, up: vec3<f32>, haze: f32, zones: vec4<f32>) -> KindsBlend {
    let none = LayerRead(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0, 0.5, 0.0);
    let lr1 = kind_layer(u32(max(words.rock_pair.k1, 0)));
    let lr2 = kind_layer(u32(max(words.rock_pair.k2, 0)));
    let lc1 = kind_layer(u32(max(words.cover_pair.k1, 0)));
    let lc2 = kind_layer(u32(max(words.cover_pair.k2, 0)));
    let ls = i32(fade.layers.w);
    let zr = select(-1.0, zones.x, zones.y > 0.0);
    let zc = select(-1.0, zones.z, zones.w > 0.0);
    let by_zones = (u32(fade.surface.z) & 262144u) != 0u;
    // The rock's region by its bare share and its kinds, read for the region's pick.
    let has_r = lr1 >= 0 && bare_rock >= SHARE_FLOOR;
    let two_r = has_r && lr2 >= 0 && lr2 != lr1 && words.rock_pair.split < 1.0;
    var r1 = none;
    var r2 = none;
    var er1 = lr1;
    var er2 = lr2;
    if has_r {
        let k = kind_read(lr1, kind_variant(u32(max(words.rock_pair.k1, 0))), zr, slot, at, dp, dq, up, haze);
        r1 = k.read;
        er1 = k.layer;
    }
    if two_r {
        let k = kind_read(lr2, kind_variant(u32(max(words.rock_pair.k2, 0))), zr, slot, at, dp, dq, up, haze);
        r2 = k.read;
        er2 = k.layer;
    }
    let rs = select(1.0, words.rock_pair.split, two_r);
    let sel_r = select(1.0, select(pair_pick(rs, r1.quantile - r2.quantile, max(r1.near, r2.near)),
                                   share_pick(rs, zones.x, zones.y), by_zones), two_r);
    var w_r = bare_rock;
    if has_r && by_zones {
        w_r = share_pick(bare_rock, mix(r2.quantile, r1.quantile, sel_r), mix(r2.near, r1.near, sel_r));
    } else if has_r {
        w_r = select(share_pick(bare_rock, r1.quantile, r1.near),
                     max_pick(bare_rock, max(r1.quantile, r2.quantile), max(r1.near, r2.near)), two_r);
    }
    let w_c = 1.0 - w_r;
    // Each region's chain by its first kind, and its stages read where they show.
    let ch_r = snow_chain(u32(max(words.rock_pair.k1, 0)), snow);
    let ch_c = snow_chain(u32(max(words.cover_pair.k1, 0)), snow);
    let st_r = stage_reads(ch_r, w_r, zr, slot, at, dp, dq, up, haze);
    let st_c = stage_reads(ch_c, w_c, zc, slot, at, dp, dq, up, haze);
    // The snow read where a region's segment reaches it.
    let need_s = ls >= 0 && ((w_r >= SHARE_FLOOR && ch_r.hi == 3u && ch_r.u > 0.0)
                             || (w_c >= SHARE_FLOOR && ch_c.hi == 3u && ch_c.u > 0.0));
    var sn = none;
    if need_s {
        sn = ground_layer(u32(ls), slot, at, dp, dq, up, false, haze);
    }
    // The cover's bare kinds where its segment still shows them.
    let has_c = lc1 >= 0 && w_c >= SHARE_FLOOR && ch_c.lo == 0u && ch_c.u < 1.0;
    let two_c = has_c && lc2 >= 0 && lc2 != lc1 && words.cover_pair.split < 1.0;
    var c1 = none;
    var c2 = none;
    var ec1 = lc1;
    var ec2 = lc2;
    if has_c {
        let k = kind_read(lc1, kind_variant(u32(max(words.cover_pair.k1, 0))), zc, slot, at, dp, dq, up, haze);
        c1 = k.read;
        ec1 = k.layer;
    }
    if two_c {
        let k = kind_read(lc2, kind_variant(u32(max(words.cover_pair.k2, 0))), zc, slot, at, dp, dq, up, haze);
        c2 = k.read;
        ec2 = k.layer;
    }
    let cs = select(1.0, words.cover_pair.split, two_c);
    let sel_c = select(1.0, select(pair_pick(cs, c1.quantile - c2.quantile, max(c1.near, c2.near)),
                                   share_pick(cs, zones.z, zones.w), by_zones), two_c);
    // The regions' weights through their chains.
    let wr = chain_weights(ch_r, upper_pick(ch_r, st_r, sn)) * w_r;
    let wc = chain_weights(ch_c, upper_pick(ch_c, st_c, sn)) * w_c;
    // Each kind at its own law colour, the pair shifted so the class's mean is its law-colour mean (as [`kinds_blend`]).
    let law_r1 = layer_law(lr1, words.rock);
    let law_r2 = select(law_r1, layer_law(lr2, words.rock), two_r);
    let law_c1 = layer_law(lc1, words.cover);
    let law_c2 = select(law_c1, layer_law(lc2, words.cover), two_c);
    let rock_colour = mix(law_r2, law_r1, sel_r) + words.rock - mix(law_r2, law_r1, rs);
    let cover_colour = mix(law_c2, law_c1, sel_c) + words.cover - mix(law_c2, law_c1, cs);
    let bare_r = LayerRead(mix(r2.deviation, r1.deviation, sel_r), mix(r2.slope, r1.slope, sel_r),
                           mix(r2.rough, r1.rough, sel_r), mix(r2.occlusion, r1.occlusion, sel_r), 0.5, 0.0);
    let bare_c = LayerRead(mix(c2.deviation, c1.deviation, sel_c), mix(c2.slope, c1.slope, sel_c),
                           mix(c2.rough, c1.rough, sel_c), mix(c2.occlusion, c1.occlusion, sel_c), 0.5, 0.0);
    let sum_r = region_sum(wr, rock_colour, bare_r, has_r, select(er2, er1, sel_r >= 0.5), ch_r, st_r);
    let sum_c = region_sum(wc, cover_colour, bare_c, has_c, select(ec2, ec1, sel_c >= 0.5), ch_c, st_c);
    let w_s = wr.w + wc.w;
    let t_s = select(0.0, w_s, need_s);
    var out = KindsBlend(vec3<f32>(wr.x + wr.y + wr.z, wc.x + wc.y + wc.z, w_s), vec3<f32>(sum_r.tex, sum_c.tex, t_s),
                         sum_r.colour, sum_c.colour, w_s * SNOW_ALBEDO + t_s * sn.deviation,
                         sum_r.slope + sum_c.slope + t_s * sn.slope, sum_r.rough + sum_c.rough + t_s * sn.rough,
                         sum_r.occlusion + sum_c.occlusion + t_s * sn.occlusion, vec3<i32>(sum_r.shown, sum_c.shown, ls));
    return out;
}

fn detail_shade_words(in: VertexOutput, dp: vec3<f32>, dq: vec3<f32>, wa: WordsAt) -> DetailShade {
    @if(DETAIL_MAP)
    let place = in.world_tangent;
    @if(DETAIL_MAP)
    let slot = u32(round(place.z));
    @if(DETAIL_MAP)
    let per_page = DETAIL_SLOTS_ROW * DETAIL_SLOTS_ROW;
    @if(DETAIL_MAP)
    let page = slot / per_page;
    @if(DETAIL_MAP)
    let cell = slot % per_page;
    @if(DETAIL_MAP)
    let corner = vec2<f32>(f32(cell % DETAIL_SLOTS_ROW), f32(cell / DETAIL_SLOTS_ROW));
    @if(DETAIL_MAP)
    let rows = f32(DETAIL_SLOTS_ROW);
    // ★ (The words' ramp: a rebuild's older build reads its normals' texels from its own slot too — the same footprint.)
    @if(DETAIL_MAP)
    let n_corner = select(corner, wa.corner, wa.normals);
    @if(DETAIL_MAP)
    let n_page = select(page, wa.page, wa.normals);
    @if(DETAIL_MAP)
    let n_place = select(place.xy, wa.place, wa.normals);
    @if(DETAIL_MAP)
    let fine_uv = (n_corner * DETAIL_FINE_TEXELS + 2.0 * n_place + 3.0) / (rows * DETAIL_FINE_TEXELS);
    @if(DETAIL_MAP)
    let own_uv = (n_corner * DETAIL_OWN_TEXELS + n_place + 1.5) / (rows * DETAIL_OWN_TEXELS);
    @if(DETAIL_MAP)
    let fine = textureSampleLevel(detail_fine, detail_sampler, fine_uv, n_page, 0.0);
    @if(DETAIL_MAP)
    let own = textureSampleLevel(detail_own, detail_sampler, own_uv, n_page, 0.0);
    @if(DETAIL_MAP && !RELIEF)
    let w = detail_whole(length(in.world_position.xyz)) * arrival(in.instance_index);
    // A relief node's tag is its record (`relief.rs`), never an arrival stamp: its ground is whole.
    @if(DETAIL_MAP && RELIEF)
    let w = 1.0;
    @if(DETAIL_MAP)
    plants_whole = w;
    @if(DETAIL_MAP)
    let texel = mix(own, fine, w);
    @if(DETAIL_MAP)
    let local = normalize(texel.xyz * 2.0 - 1.0);
    @if(DETAIL_MAP)
    let n = mesh_functions::mesh_normal_local_to_world(local, in.instance_index);
    @if(DETAIL_MAP)
    let radial = normalize(in.world_position.xyz - table.centre.xyz);
    @if(DETAIL_MAP)
    let c = clamp(dot(n, radial), 0.0, 1.0);
    @if(DETAIL_MAP)
    let tan2 = (1.0 - c * c) / max(c * c, 1e-6);
    @if(DETAIL_MAP)
    let slope_rock = 1.0 - clamp(1.0 - tan2 / (SOIL_CRITICAL_SLOPE * SOIL_CRITICAL_SLOPE), 0.0, 1.0);
    // ★ THE NODE LAWS' MATERIALS (`vd_client::substance`): the node's bare rock joins the slope's,
    // `1 − (1 − slope_rock)·(1 − exposure)`; the snow lies where the slope holds it, as before, on the node's gentle bare
    // rock too — `snow = (1 − slope_rock)·word`, the rock seen the rest of that; the rock at its province's mean law colour,
    // the cover (a soil by its weathering, the playa's salt, the regolith, the ice) at its own. Nought exposure: today's.
    @if(DETAIL_MAP)
    let over_ladder = pixel_over_ladder(in.world_position.xyz);
    @if(DETAIL_MAP)
    var words = material_words(wa.corner, wa.place, wa.page, over_ladder);
    // ★ THE GRASS'S FOLD ([`grass_fold`]; the bench's `VD_GRASS` draws the clumps — without it the ground keeps today's).
    @if(DETAIL_MAP)
    if fade.splat.z > 0.5 {
        let to_eye = view.world_position.xyz - in.world_position.xyz;
        words.cover = grass_fold(words.cover, grass_word(wa.corner, wa.place, wa.page), length(to_eye),
                                 abs(dot(normalize(to_eye), n)));
    }
    // ★ THE SNOW OVER THE FACET'S OWN LINE (ruling B279, [`snow_line_at`]): the pixel's height over the line its latitude
    // and its facing put it at, the snow thinning to nought at it through the partial band ([`snow_held_share`]); no line
    // drawn, no snow.
    @if(DETAIL_MAP)
    let sin_lat = dot(radial, table.pole.xyz);
    @if(DETAIL_MAP)
    let line_here = snow_line_at(sin_lat, dot(n, table.pole.xyz));
    @if(DETAIL_MAP)
    let line_drawn = table.rows[2u * table.clock.w].w > 0.5 && over_ladder > -1.0e29;
    @if(DETAIL_MAP)
    let above_line = select(-1.0, over_ladder - line_here, line_drawn);
    @if(DETAIL_MAP)
    let band_gain = table.rows[2u * table.clock.w + 1u].w;
    // ★ THE SNOW THE SLOPE HOLDS (ruling B277, [`snow_held_share`]) over the line; the ground it leaves bare shows its rock and
    // cover as it would without snow.
    // ★ AND THE GULLY SNOW (rulings B281, B282, [`snow_deposit_m`]): the deposit's extra over the place's own residual added to
    // the pixel's own, `G·(z − line) + extra` on the pixel's own line and height — the line's law the case of no extra, the
    // deposit's edge the ground's own contour.
    @if(DETAIL_MAP)
    let deposit = select(0.0, snow_deposit_m(wa.corner, wa.place, wa.page), line_drawn && band_gain > 0.0);
    // ★ AND THE SEASON'S PACK (WP5 W5.1, [`season_snow_depth`]): the snow a place holds the larger of the year-round cover and
    // the season's pack at its height, each held by the slope's law.
    @if(DETAIL_MAP)
    let season_depth = select(0.0, season_snow_depth(over_ladder, sin_lat), over_ladder > -1.0e29);
    @if(DETAIL_MAP)
    let line_above = above_line + deposit / max(band_gain, 1e-6);
    // ★ AND EACH AT A POINT BY ITS DEPTH ([`snow_point_share`], the snow's patchy stages; `VD_SNOW_STAGES=0` the before).
    @if(DETAIL_MAP)
    let staged = fade.splat.w > 0.5;
    @if(DETAIL_MAP)
    let snow = max(
        snow_held_share(tan2, line_above, band_gain)
            * select(1.0, snow_point_share(snow_held_depth(tan2, line_above, band_gain)), staged),
        snow_held_share(tan2, season_depth, 1.0)
            * select(1.0, snow_point_share(snow_held_depth(tan2, season_depth, 1.0)), staged),
    );
    // ★ The bench's switch 1048576 (`VD_SURFACE_PARTS_OFF`; the blotch note's option (a), with `VD_BENCH_SOIL_ROCK=1`): no
    // rock by the pixel's own slope — the texel's exposure carries the soil law's bare cells instead.
    @if(DETAIL_MAP)
    let slope_part = select(slope_rock, 0.0, (u32(fade.surface.z) & 1048576u) != 0u);
    @if(DETAIL_MAP)
    let bare_rock = slope_part + (1.0 - slope_part) * words.exposure;
    @if(DETAIL_MAP)
    let rock = bare_rock * (1.0 - snow);
    @if(DETAIL_MAP)
    var ground = words.rock * rock + SNOW_ALBEDO * snow + words.cover * (1.0 - rock - snow);
    // ★ THE TEXTURED GROUND (the surface design §6.3): each paint kind whose layer the arrays hold draws its texture in
    // place of its colour — whose mean IS that colour (the import tool normalised it), so where the texture's last mip
    // stands the picture is today's paint. The pixel's place and derivatives in its piece's own frame, the body's axes.
    @if(DETAIL_MAP)
    var shade = DetailShade(n, ground, 0.0, 0.0, 1.0, 1.0, canopy_word(wa.corner, wa.place, wa.page), 0.0);
    // The bench's switch 128: the textured ground on for four seconds and off for four, by the band table's clock (1 024
    // ticks a second, `vd_client::arrival::CLOCK_TICKS_PER_S`) — the price read inside one login (the same pieces, view).
    @if(DETAIL_MAP)
    let blink = (u32(fade.surface.z) & 128u) != 0u && ((table.clock.x >> 12u) & 1u) == 1u;
    @if(DETAIL_MAP)
    if fade.layers.x > 0.0 && !blink {
        let frame = mesh_functions::get_world_from_local(in.instance_index);
        let turn = transpose(mat3x3<f32>(frame[0].xyz, frame[1].xyz, frame[2].xyz));
        let at = turn * (in.world_position.xyz - frame[3].xyz);
        let at_dx = turn * dp;
        let at_dy = turn * dq;
        // The air's transmittance from the eye to this ground (the haze's cut). The bench's switch 256: no haze cut.
        let haze = select(haze_transmittance(in.world_position.xyz, table.centre.xyz), 1.0,
                          (u32(fade.surface.z) & 256u) != 0u);
        // The ground's own normal in the body's frame (the detail map's, filtered smooth): the projection's plane and the
        // tangent plane the texture is read on — on a hillside the hillside's, on a cliff a side plane.
        let up = local;
        // ★ THE STRONGEST ROCK OVER THE WHOLE ROCK PART (ruling B181 item 2): its pattern at its scan's full contrast, the
        // colour still the province's law-colour mean (the texture's deviations average out) — until the outcrop rule
        // (C14) gives each place one rock. The cover's strongest kind over its own share, the snow over its own; every
        // other kind is the base colour's untextured remainder, so the mean stays the share-weighted law colours. One
        // layer for both (today's paint never; a cover of the rock's own kind) is read once.
        var shares = vec3<f32>(rock, (1.0 - rock - snow) * words.cover_share, snow);
        let kinds = vec3<i32>(kind_layer(words.rock_kind), kind_layer(words.cover_kind), i32(fade.layers.w));
        let one_layer = kinds.x == kinds.y;
        if one_layer {
            shares = vec3<f32>(shares.x + shares.y, 0.0, shares.z);
        }
        var slope = vec3<f32>(0.0);
        var occlusion = 0.0;
        var diagnosis = vec3<f32>(0.0);
        let diagnose = (u32(fade.surface.z) & 8u) != 0u;
        let cover = 1.0 - rock - snow;
        // The classes' weights at the pixel, their textured shares, their colours and the layers the self-shadow reads.
        var w = vec3<f32>(rock, cover, snow);
        var tex = vec3<f32>(0.0);
        var rock_c = vec3<f32>(0.0);
        var cover_c = vec3<f32>(0.0);
        var snow_c = vec3<f32>(0.0);
        var shadow_kinds = kinds;
        // ★ THE SECOND SCALE read first (its ratio multiplies each class's colour below; its height's quantile sets the
        // kinds' zones, ruling B217).
        let m_rock = macro_read(macro_layer(words.rock_kind), rock, slot, at, at_dx, at_dy, up, haze);
        let m_cover = macro_read(macro_layer(words.cover_kind), cover, slot, at, at_dx, at_dy, up, haze);
        let m_snow = macro_read(macro_layer(MATERIAL_SNOW), snow, slot, at, at_dx, at_dy, up, haze);
        if one_layer || (u32(fade.surface.z) & 131072u) != 0u {
            // BEFORE B217 (one layer for rock and cover, or the bench's switch 131072): the rock, the cover and the snow
            // read where their class shows, every texture's deviation at its share's contrast.
            let has = vec3<bool>(kinds.x >= 0 && shares.x >= SHARE_FLOOR, kinds.y >= 0 && shares.y >= SHARE_FLOOR,
                                 kinds.z >= 0 && shares.z >= SHARE_FLOOR);
            let none = LayerRead(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0, 0.5, 0.0);
            var read_r = none;
            var read_c = none;
            var read_s = none;
            if has.x {
                read_r = ground_layer(u32(kinds.x), slot, at, at_dx, at_dy, up, false, haze);
            }
            if has.y {
                read_c = ground_layer(u32(kinds.y), slot, at, at_dx, at_dy, up, false, haze);
            }
            if has.z {
                read_s = ground_layer(u32(kinds.z), slot, at, at_dx, at_dy, up, false, haze);
            }
            tex = select(vec3<f32>(0.0), shares, has);
            rock_c = words.rock * w.x + tex.x * read_r.deviation;
            cover_c = words.cover * w.y + tex.y * read_c.deviation;
            snow_c = SNOW_ALBEDO * w.z + tex.z * read_s.deviation;
            slope = tex.x * read_r.slope + tex.y * read_c.slope + tex.z * read_s.slope;
            shade.rough = tex.x * read_r.rough + tex.y * read_c.rough + tex.z * read_s.rough;
            occlusion = tex.x * read_r.occlusion + tex.y * read_c.occlusion + tex.z * read_s.occlusion;
        } else {
            let zones = vec4<f32>(m_rock.quantile, m_rock.near, m_cover.quantile, m_cover.near);
            var b: KindsBlend;
            if staged {
                b = kinds_blend_staged(words, bare_rock, snow, slot, at, at_dx, at_dy, up, haze, zones);
            } else {
                b = kinds_blend(words, rock, cover, snow, slot, at, at_dx, at_dy, up, haze, zones);
            }
            w = b.w;
            tex = b.tex;
            rock_c = b.rock_c;
            cover_c = b.cover_c;
            snow_c = b.snow_c;
            slope = b.slope;
            shade.rough = b.rough;
            occlusion = b.occlusion;
            shadow_kinds = b.kinds;
        }
        shade.textured = tex.x + tex.y + tex.z;
        if diagnose {
            diagnosis = vec3<f32>(tex.x, tex.y, tex.z);
        }
        // ★ THE WET ROCK (B220 step two): the rock the swash wets, its colour wet through by Lekner & Dorf's law (the class's
        // own colour, its weight taken off and put back), its roughness by Lagarde 2013's film — the rough share kept by the
        // darkening's luminance ratio at half the wet share (`docs/investigation/2026-11-09/shore_kinds_sources.md` §7).
        var wet_gloss = 1.0;
        if words.wet > 0.0 && w.x > 0.0 {
            let dry_rock = rock_c / w.x;
            let wet_rock = wet_albedo(dry_rock);
            rock_c = mix(rock_c, wet_rock * w.x, words.wet);
            let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
            let factor = dot(wet_rock, luma) / max(dot(dry_rock, luma), 1.0e-4);
            wet_gloss = mix(1.0, factor, 0.5 * words.wet * w.x);
        }
        // ★ THE SECOND SCALE: each class's colour times its large scan's ratio, its slope beside the near's.
        shade.paint = rock_c * m_rock.ratio + cover_c * m_cover.ratio + snow_c * m_snow.ratio;
        // The bench's switch 524288: each class painted by its kind (the rock grey, the snow white, the cover `kind_paint`).
        if (u32(fade.surface.z) & 524288u) != 0u {
            shade.paint = w.x * vec3<f32>(0.30) + w.y * kind_paint(words.cover_kind) + w.z * vec3<f32>(0.95);
        }
        slope += w.x * m_rock.slope + w.y * m_cover.slope + w.z * m_snow.slope;
        // ★ THE TEXTURES' OWN SHADOW (ruling B187): the star's direct light the pixel's own textures let through — the
        // star from the band table's sun row (one in its fourth word where a star shines), turned into the piece's frame.
        // The bench's switch 32768 blinks it (four seconds out, four in).
        let star = table.rows[2u * table.clock.w + 2u];
        let shadow_out = (u32(fade.surface.z) & 32768u) != 0u && ((table.clock.x >> 12u) & 1u) == 1u;
        if star.w > 0.5 && !shadow_out {
            shade.lit = self_shadow(shadow_kinds, tex, slot, at, at_dx, at_dy, up, normalize(turn * star.xyz),
                                    length(in.world_position.xyz));
        }
        if shade.textured > 0.0 {
            shade.rough = shade.rough / shade.textured * wet_gloss;
            shade.occlusion = mix(1.0, occlusion / shade.textured, shade.textured);
            // The surface gradient (Mikkelsen 2020): the slope's part along the surface, taken off the normal.
            let along = slope - local * dot(local, slope);
            shade.normal = mesh_functions::mesh_normal_local_to_world(normalize(local - along), in.instance_index);
        }
        shade.paint = max(shade.paint, vec3<f32>(0.0));
        // The bench's switch 8: the diagnosis — red the layers' near share, green the textured share, blue ten times the
        // texture's deviation.
        if diagnose {
            shade.paint = diagnosis;
        }
        // The bench's switch 65536: the textures' own shadow painted — red its light (one: all the star's passes), green
        // one where a star shines, blue four times the star's sine over the ground's own plane.
        if (u32(fade.surface.z) & 65536u) != 0u {
            let sin_up = select(0.0, dot(normalize(turn * star.xyz), up), star.w > 0.5);
            shade.paint = vec3<f32>(shade.lit, select(0.0, 1.0, star.w > 0.5), clamp(4.0 * sin_up, 0.0, 1.0));
            shade.textured = 0.0;
        }
        // The bench's switch 512: the haze's transmittance itself, as a grey (one: none of the ground's light lost).
        if (u32(fade.surface.z) & 512u) != 0u {
            shade.paint = vec3<f32>(haze);
            shade.textured = 0.0;
        }
        // The bench's switch 4194304 (ruling B281's diagnosis): red the gully snow's routed depth (a metre full), green where
        // the piece's material word is written, blue the pixel's height under the line (100 m full).
        if (u32(fade.surface.z) & 4194304u) != 0u {
            let st = (place.xy + 0.5) / MATERIAL_STEP + 1.0;
            let tt = vec2<i32>(corner * MATERIAL_TEXELS + clamp(floor(st), vec2<f32>(0.0), vec2<f32>(MATERIAL_TEXELS - 1.0)));
            let written = textureLoad(material_c, tt, i32(page), 0).a >= 0.5;
            shade.paint = vec3<f32>(clamp(snow_deposit_m(corner, place.xy, page), 0.0, 1.0), select(0.0, 0.5, written),
                                    clamp(-above_line / 100.0, 0.0, 1.0));
            shade.textured = 0.0;
        }
        // The bench's switch 8192: the relief's height painted, grey a half and ten times the metres (red over, blue under).
        @if(RELIEF)
        if (u32(fade.surface.z) & 8192u) != 0u {
            let hh = clamp(10.0 * place.w, -0.5, 0.5);
            shade.paint = vec3<f32>(0.5 + hh, 0.5 - abs(hh), 0.5 - hh);
            shade.textured = 0.0;
        }
    }
    // ★ THE GRASS TERM (B312, the grass design §2.4; the trees' canopy term's pattern): the sward the clumps leave —
    // `g_t = 1 − (1 − g)^(1 − k)` of the open green, its footprint `q/g` of the cover — drawn by the bake of the clumps' own sward
    // (the seen blades' colour and cover at the view's zenith, their sky and direct light by the sun's zenith and side, the soil
    // seen through them), so the far grass is the clumps' own look and the band hands over with no tone step.
    @if(DETAIL_MAP)
    if fade.splat.z > 0.5 && fade.grass[0].x > 0.5 {
        let gw = grass_word(wa.corner, wa.place, wa.page);
        let q = clamp(gw.x, 0.0, 1.0);
        let g = clamp(gw.y, 0.0, 0.999);
        if q > 1.0e-3 && g > 1.0e-3 {
            let h = 0.5 * pow(-2.0 * log(1.0 - g), 2.0 / 3.0);
            let d1 = GRASS_PX_PER_H_OVER_D * h / GRASS_LAST_PX;
            // (The bench's term-only switch, the table's head y: no clumps, the term whole.)
            let k = select(1.0 - smoothstep(GRASS_BAND_FROM * d1, d1, length(in.world_position.xyz)), 0.0,
                           fade.grass[0].y > 0.5);
            // ★ THE CLUMPS' OWN SWARD: they carry the leaf area `(q/g)·L` spread over the whole cover (the Poisson clumps stand
            // everywhere at that density, `try_grass`), not `L` on a footprint — so the term's sward covers the whole cover at
            // the green that leaf area gives, `1 − (1 − g)^(q/g)`, less the clumps' kept share: `1 − (1 − g)^((q/g)·(1 − k))`.
            // (A footprint drew bare soil beside the sward at a grazing view, where the clumps hide every gap: a red step.)
            let g_t = 1.0 - pow(1.0 - g, min(q / g, 1.0) * (1.0 - k));
            let a_px = clamp(1.0 - rock - snow, 0.0, 1.0);
            if g_t > 1.0e-3 && a_px > 1.0e-3 {
                let to_eye = normalize(-in.world_position.xyz);
                let mu_v = clamp(dot(radial, to_eye), 0.02, 1.0);
                let gv = crown_grid(degrees(acos(mu_v)));
                let look = grass_look(g_t, gv);
                let star_row = table.rows[2u * table.clock.w + 2u];
                let s = normalize(star_row.xyz);
                var mu_s = 0.0;
                var e = vec2<f32>(0.0);
                if star_row.w > 0.5 {
                    mu_s = dot(radial, s);
                    if mu_s > 0.02 {
                        let vh = to_eye - radial * mu_v;
                        let sh = s - radial * mu_s;
                        var w0 = 0.5;
                        if length(vh) > 1.0e-4 && length(sh) > 1.0e-4 {
                            w0 = 0.5 * (1.0 + dot(normalize(vh), normalize(sh)));
                        }
                        e = grass_sun(g_t, gv, crown_grid(degrees(acos(mu_s))), w0, mu_s);
                    }
                }
                let base = shade.paint;
                // ★ THE SEASON (B315): the crowns' table's season word (its seasons × 1000 plus the place) and the texel's green
                // seasons; out of them the blades' green part turns to the measured straw.
                var green_now = 1.0;
                let sw = crown_table.far_off.w;
                if sw > 0.5 {
                    let n_seasons = floor(sw / 1000.0);
                    green_now = grass_green_blend(wa.corner, wa.place, wa.page, sw - 1000.0 * n_seasons, n_seasons);
                }
                let straw = 1.0 + GRASS_LEAFY_SHARE * (GRASS_DRY_OVER_GREEN - 1.0) * (1.0 - green_now);
                let blades = look.albedo * straw * look.cover;
                let albedo_mix = base * (1.0 - a_px) + a_px * (blades + base * (1.0 - look.cover));
                let ground_cos = select(0.0, max(dot(shade.normal, s), 0.0), star_row.w > 0.5);
                let direct = (base * (1.0 - a_px) * ground_cos + a_px * (blades * e.x + base * e.y)) * shade.lit;
                let ambient = (base * (1.0 - a_px) + a_px * (blades * look.sky + base * look.soil_sky)) * shade.occlusion;
                let sun_up = star_row.w > 0.5 && (mu_s > 0.02 || dot(shade.normal, s) > 0.0);
                let cl = as_gbuffer(albedo_mix, direct, ambient, shade.normal, radial, s, sun_up, 1.0);
                // (B368: no fold measured in the game — the far grass is its bake's own light; B314's fold multiplied the whole pixel,
                // its soil, rock and snow with it, by 0.3–2.0 with the view and the star's side.)
                shade.paint = cl.paint;
                // The blades are matte (as the crowns are): their seen share of the pixel takes the roughest surface — the
                // ground's own sheen at a grazing view into the star stays only where its soil shows.
                shade.rough = mix(shade.rough, 1.0, a_px * look.cover);
                shade.occlusion = cl.occlusion;
                shade.lit = cl.lit;
                shade.normal = cl.normal;
            }
        }
    }
    // ★ THE FAR CANOPY'S RELIEF (B360): read where the far pictures fade, for every pixel there (a ground point behind a strip sees
    // the strip's crowns over its own bare ground). ★ OFF BY DEFAULT since B363 (the bench's switch 67108864 turns it on): its
    // band is the far pictures' own and past it the far ring holds nothing to march; at the ring's edge its 8 m crown columns
    // stood as a comb, and its trees-only raster drew the shrubs' belt bare (MEASURED at the glacier's south view, `norel3_top.png`).
    var relief = FarRelief(false, 0.0, 1.0, 1.0);
    var relief_w = 0.0;
    @if(DETAIL_MAP)
    if fade.crowns[0].z > 0.5 && fade.crowns[0].w > 1.5 && code_a(shade.canopy.z) < 4.5
        && (u32(fade.surface.z) & 67108864u) != 0u {
        relief_w = smoothstep(OCT_RELIEF_FROM_M, OCT_RELIEF_TO_M, length(in.world_position.xyz));
        if relief_w > 0.0 {
            let rel_r = vec2<f32>(dot(crown_table.jac_u.xyz, in.world_position.xyz),
                                  dot(crown_table.jac_v.xyz, in.world_position.xyz));
            relief = far_relief(crown_table.head.xy + rel_r, normalize(-in.world_position.xyz), radial, shade.normal,
                                table.rows[2u * table.clock.w + 2u]);
            // (A crown met over bare ground takes the conifers' kind: the far ring names no species — registered.)
            if relief.hit && shade.canopy.x <= 0.001 {
                shade.canopy = vec4<f32>(relief.cover, 0.0, 1.0, shade.canopy.w);
            }
        }
    }
    // ★ THE FAR CROWNS' SHADOW (B360): past the near ring's band, where the far trees' pictures cast into no cascade — the GROUND's
    // sun alone (B363: MEASURED, applied to the whole pixel after the term it shaded the crowns' sunlit tops as if they stood on
    // the floor, the far term 1.5–2× darker than the trees' pictures over the same slopes, ~1.0–1.1 nearer than the band) — the
    // ground the pictures leave in the open whole, the floor under the term's crowns only for the pictures' share of them (the
    // term's own layer model shades the floor under the crowns it draws).
    @if(DETAIL_MAP)
    var far_sun = 1.0;
    @if(DETAIL_MAP)
    {
        let d_eye = length(in.world_position.xyz);
        let w_far = smoothstep(OCT_NEAR_FROM_M, OCT_NEAR_TO_M, d_eye);
        let star_far = table.rows[2u * table.clock.w + 2u];
        // (The bench's switch 134217728: no far crowns' shadow.)
        if w_far > 0.0 && star_far.w > 0.5 && fade.crowns[0].w > 1.5 && !relief.hit
            && (u32(fade.surface.z) & 134217728u) == 0u {
            let rel_far = vec2<f32>(dot(crown_table.jac_u.xyz, in.world_position.xyz),
                                    dot(crown_table.jac_v.xyz, in.world_position.xyz));
            far_sun = mix(1.0, far_crown_sun(crown_table.head.xy + rel_far, 0.0, radial, shade.normal,
                                             normalize(star_far.xyz)), w_far);
        }
    }
    @if(DETAIL_MAP)
    var far_sun_applied = false;
    // (A bench's reading, `VD_DEBUG_CANOPY_TERM=1`, B377's stair-steps: the cover the canopy term draws, the texel's crowns word and
    // the share the trees dropped — painted over the ground at the end.)
    @if(CANOPY_DEBUG)
    var canopy_dbg = vec3<f32>(0.0, 0.0, 0.0);
    // ★ THE FAR FOREST'S CANOPY TERM (T2c–T2d): past the band's start (the crowns' table's header x) the trees thin by their
    // own draws to nought at its end (y, the reach: `try_trees::keep_weight`, the same curve) and the ground draws the cover
    // the dropped ones leave, `1 − (1 − c)^{1 − w}` — whole past the reach (`VD_CANOPY_TERM=0`: the header's z nought, none).
    @if(DETAIL_MAP)
    if fade.crowns[0].z > 0.5 && shade.canopy.x > 0.001 {
        // ★ THE SHRUBS' OWN BAND (B321): a shrub texel (the code past the trees' groups) carries its shrubs' height in the trunk
        // slot — their meshes thin over [`SHRUB_HANDOVER_FROM`, 1] of its three-pixel distance (`try_trees::shrub_keep`, the same
        // curve) and the term draws what they leave; no crowns' pattern and no far ring (their crowns are no pattern's).
        let shrub = code_a(shade.canopy.z) > 4.5;
        let trunk = select(shade.canopy.w, 0.0, shrub);
        var dropped = smoothstep(fade.crowns[0].x, fade.crowns[0].y, length(in.world_position.xyz));
        // ★ (B363: with the far pictures, also the cover of the trees under their least pixels at this distance — no picture
        // draws them, so no ground between the pictures and the term stands bare.)
        // ★ THE CANOPY STANDS IN UNTIL THE TREES COME (B372, the owner: "Canopy stands in"): within the crowns' pattern's reach a
        // place's trees are its near tile's, within the pictures' reach past it its far tile's; where that tile is not built yet no
        // tree draws the place, so the term draws its whole cover (the trees' own fold) until they come — never bare floor.
        let d_eye = length(in.world_position.xyz);
        let near_reach = crown_table.head.z;
        let near_fade = near_tile_fade(crown_uv(in.world_position.xyz));
        var far_held = false;
        if fade.crowns[0].w > 1.5 && !shrub {
            let rel0 = vec2<f32>(dot(crown_table.jac_u.xyz, in.world_position.xyz),
                                 dot(crown_table.jac_v.xyz, in.world_position.xyz));
            let foot0 = max(length(dp), length(dq)) * length(crown_table.jac_u.xyz);
            let fd = far_dropped_at(crown_table.head.xy + rel0, foot0, d_eye);
            dropped = max(dropped, fd);
            far_held = fd > -0.5;
            // (Past the near tiles' reach, within the pictures' own, a far tile not yet held draws no picture there.)
            if !far_held && d_eye >= near_reach && d_eye < fade.crowns[0].y {
                dropped = 1.0;
            }
        }
        // (Within the near tiles' reach a place whose near tile is not built is drawn by its far tile's pictures only past the
        // near ring's band's start — `try_trees`: a far tile's trees where no near tile is, past the band — and by nothing nearer.)
        // ★ (2026-12-12: and while its trees come in, the term gives way to them over the same ramp — its whole cover at their
        // first frame, their split half a second later.)
        if d_eye < near_reach && !(far_held && d_eye >= OCT_NEAR_FROM_M) {
            dropped = mix(1.0, dropped, near_fade);
        }
        if shrub {
            let d1 = SHRUB_PX_PER_H_OVER_D * shade.canopy.w / SHRUB_LAST_PX;
            dropped = smoothstep(SHRUB_HANDOVER_FROM * d1, d1, length(in.world_position.xyz));
            // (B372: the shrubs are their near tile's too — the term whole where it is not built yet; ★ 2026-12-12: giving way to
            // them over the ramp they come in over.)
            if d_eye < near_reach {
                dropped = mix(1.0, dropped, near_fade);
            }
            // (The bench's `VD_SHRUB_TERM_ONLY=1`, the head's z two: the term whole at every distance.)
            if fade.crowns[0].z > 1.5 {
                dropped = 1.0;
            }
        }
        @if(CANOPY_DEBUG)
        // (2026-12-14: the heavier kind's code over six, the crowns' cover, the broad share.)
        canopy_dbg = vec3<f32>(code_a(shade.canopy.z) / 6.0, clamp(shade.canopy.x, 0.0, 1.0), clamp(shade.canopy.y, 0.0, 1.0));
        // (The meshes' floor seen between them takes the seen floor's sky too: the handover's two sides agree.)
        if dropped <= 0.0 {
            let mu_e = clamp(dot(radial, normalize(-in.world_position.xyz)), 0.02, 1.0);
            shade.occlusion = shade.occlusion * seen_floor_sky(shade.canopy.xyz, shade.canopy.x, mu_e, trunk, shade.canopy.w);
        }
        if dropped > 0.0 {
            let star_row = table.rows[2u * table.clock.w + 2u];
            // ★ THE VERY TREES' OWN COVER where the far ring holds it (B301 item 4: the clumps and gaps the law's trees make,
            // folded at 8 m, in place of the law's smooth share; its mean the law's), the law's share elsewhere.
            // (B303: the law's share as the very trees' own mean, the far tiles' fold `try_trees::far_fold` — one when none.)
            let fold = select(1.0, crown_table.far_off.z, crown_table.far_off.z > 0.0);
            var c_here = clamp(shade.canopy.x * fold, 0.0, 0.999);
            let rel = vec2<f32>(dot(crown_table.jac_u.xyz, in.world_position.xyz),
                                dot(crown_table.jac_v.xyz, in.world_position.xyz));
            let cells_m = length(crown_table.jac_u.xyz);
            let foot_cells = max(length(dp), length(dq)) * cells_m;
            let short_texels = min(length(dp), length(dq)) * cells_m / FAR_TEXEL_CELLS;
            let fc = far_cover_at(crown_table.head.xy + rel, foot_cells);
            // (The header's w: nought the law's crowns and the far ring, one the mean alone, ★ two the far pictures — the far
            // ring's very trees' cover for the share their band drops, no crown spheres.)
            if fc.z > 0.5 && (fade.crowns[0].w < 0.5 || fade.crowns[0].w > 1.5) && !shrub {
                let w = (1.0 - smoothstep(FAR_FADE_CELLS.x, FAR_FADE_CELLS.y, length(rel)))
                    * (1.0 - smoothstep(FAR_TEXTURE_TEXELS.x, FAR_TEXTURE_TEXELS.y, short_texels));
                c_here = mix(c_here, fc.x, w);
            }
            // ★ (The relief's crown or ground in place of the texel's flat cover.)
            c_here = mix(c_here, relief.cover, relief_w);
            let cover = 1.0 - pow(1.0 - clamp(c_here, 0.0, 0.999), dropped);
            // ★ THE KINDS BLENDED ACROSS THEIR TEXELS (B233; `canopy_kinds`): the term for the heavier code, and where a second
            // holds part of the texels' weight, for it too — the two mixed by their weights (one evaluation off the kinds' edges).
            let kinds = canopy_kinds(wa.corner, wa.place, wa.page, shade.canopy);
            let lit_term = shade.lit * mix(1.0, far_sun, 1.0 - dropped);
            var term = canopy_term(vec3<f32>(cover, kinds.ya, kinds.a), shade.canopy.x, shade.paint,
                                   shade.occlusion, lit_term, shade.normal, radial,
                                   normalize(-in.world_position.xyz),
                                   star_row, trunk, shade.canopy.w);
            if kinds.wb > 0.001 {
                let other = canopy_term(vec3<f32>(cover, kinds.yb, kinds.b), shade.canopy.x, shade.paint,
                                        shade.occlusion, lit_term, shade.normal, radial,
                                        normalize(-in.world_position.xyz),
                                        star_row, trunk, shade.canopy.w);
                term = CanopyTerm(mix_canopy_light(term.all, other.all, kinds.wb),
                                  mix_canopy_light(term.crowns, other.crowns, kinds.wb),
                                  mix(term.seen_floor_sky, other.seen_floor_sky, kinds.wb));
            }
            var t = term.all;
            // ★ (A crown the relief met: lit by its slope toward the star and by the star its neighbours let through.)
            if relief.hit {
                t.lit = mix(t.lit, t.lit * relief.shape * relief.sun, relief_w);
            }
            // (B368: no fold measured in the game — the far shrubs and trees are their crowns' bake's own light, the near meshes
            // brought to it by their own shade, `tree_pass.wesl` `own_shade`.)
            // ★ THE LAW'S OWN CROWNS (T2f) inside the pattern's reach (the table's head z), fading to the mean over its
            // last 15 % and wherever a tile is not here yet (`VD_CROWN_PATTERN=0`: the mean alone).
            let d = length(in.world_position.xyz);
            let reach = crown_table.head.z;
            let near = 1.0 - smoothstep(0.85 * reach, reach, d);
            if near > 0.0 && fade.crowns[0].w < 0.5 && !shrub {
                // ★ THE SEEN FLOOR'S SKY (the dark ring past the disc, MEASURED 2026-11-27 from 1 km: the mean 14 % under the
                // pattern beside it — the pattern's floor in a gap took the whole sky as open ground; a floor seen through a
                // hole in a 20 m canopy sees only that hole's cone of it): the joint gap over the seen one, the mean's own.
                let cp = crown_pattern(in.world_position.xyz, shade.paint, shade.occlusion * term.seen_floor_sky, shade.lit,
                                       shade.normal, radial, star_row, 1.0 - dropped, shade.canopy.x,
                                       max(length(dp), length(dq)));
                // ★ THE CROWNS NEARER THE EYE THAN THE MARCH (a grazing ray climbs only `held` of the crown layer in its
                // march): they stand in front of what the march found with the gap of the layer's rest — Li & Strahler's
                // `(1 − c)^{k_o·(1 − climbed)/μ_v}` — and show the mean's crowns there.
                let climbed = cp.held;
                let mu_v = clamp(dot(radial, normalize(-in.world_position.xyz)), 0.02, 1.0);
                let gv = crown_grid(degrees(acos(mu_v)));
                let k_v = law_k(shade.canopy.xyz, shade.canopy.w, degrees(acos(mu_v)))
                    * crown_opacity_scale(shade.canopy.xyz, shade.canopy.x);
                let clear = pow(1.0 - clamp(cover, 0.0, 0.999), k_v * (1.0 - climbed) / mu_v);
                var front = cp.light;
                front.paint = mix(term.crowns.paint, cp.light.paint, clear);
                front.occlusion = mix(term.crowns.occlusion, cp.light.occlusion, clear);
                front.lit = mix(term.crowns.lit, cp.light.lit, clear);
                front.normal = normalize(mix(term.crowns.normal, cp.light.normal, clear));
                front.ground_seen = cp.light.ground_seen * clear;
                let wp = near * select(0.0, 1.0, climbed > 0.0);
                t.paint = mix(t.paint, front.paint, wp);
                t.occlusion = mix(t.occlusion, front.occlusion, wp);
                t.lit = mix(t.lit, front.lit, wp);
                t.normal = normalize(mix(t.normal, front.normal, wp));
                t.ground_seen = mix(t.ground_seen, front.ground_seen, wp);
            }
            shade.paint = t.paint;
            shade.occlusion = t.occlusion;
            shade.lit = t.lit;
            far_sun_applied = true;
            shade.normal = t.normal;
            // The crowns are matte: their share of the pixel takes the roughest surface.
            shade.rough = mix(shade.rough, 1.0, 1.0 - t.ground_seen);
        }
    }
    // ★ (The far crowns' shadow on ground no term drew: the open ground between the pictures, whole.)
    @if(DETAIL_MAP)
    if !far_sun_applied {
        shade.lit = shade.lit * far_sun;
    }
    @if(DETAIL_MAP)
    shade.paint = river_paint(shade.paint, texel.w, radial);
    @if(DETAIL_MAP)
    shade.river = texel.w;
    // The bench's switch 33554432 (the far river band's A/B, ruling B351): the narrower river's tint painted magenta by its share.
    @if(DETAIL_MAP)
    if (u32(fade.surface.z) & 33554432u) != 0u && texel.w > 0.0 {
        shade.paint = mix(shade.paint, vec3<f32>(0.8, 0.0, 0.8), clamp(4.0 * texel.w, 0.0, 1.0));
    }
    // The bench's switch 8388608 (T2a's check): the canopy's word painted — green its cover, red the broad-leaf share of it, blue
    // the stand's trunk space (B302, its byte's whole at one).
    @if(DETAIL_MAP)
    if (u32(fade.surface.z) & 8388608u) != 0u {
        shade.paint = vec3<f32>(shade.canopy.x * shade.canopy.y, shade.canopy.x, shade.canopy.w / TRUNK_SPACE_MAX);
        shade.textured = 0.0;
    }
    // The bench's switch 2048: the relief's pixels tinted (which ground a picture shows) — after the water's paint, so a
    // relief pixel the detail map paints as water is tinted too.
    @if(DETAIL_MAP && RELIEF)
    if (u32(fade.surface.z) & 2048u) != 0u {
        shade.paint = mix(shade.paint, vec3<f32>(0.6, 0.1, 0.6), 0.35);
    }
    // (B377's stair-steps: the bench's paint over the shade, lit whole.)
    @if(CANOPY_DEBUG && DETAIL_MAP)
    shade.paint = canopy_dbg;
    @if(CANOPY_DEBUG && DETAIL_MAP)
    shade.lit = 1.0;
    @if(CANOPY_DEBUG && DETAIL_MAP)
    shade.occlusion = 1.0;
    @if(DETAIL_MAP)
    return shade;
    @if(!DETAIL_MAP)
    return DetailShade(in.world_normal, vec3<f32>(0.0), 0.0, 0.0, 1.0, 1.0, vec4<f32>(0.0), 0.0);
}

// ★ WHERE A PIXEL'S WORDS ARE READ (the rungs' blending in time, 2026-12-11): a slot's square corner and page, the place on its
// map, and whether the normals' texels are read there too (else the piece's own).
struct WordsAt {
    corner: vec2<f32>,
    page: u32,
    place: vec2<f32>,
    normals: bool,
}

fn words_at(slot: u32, place: vec2<f32>, normals: bool) -> WordsAt {
    let per_page = DETAIL_SLOTS_ROW * DETAIL_SLOTS_ROW;
    let cell = slot % per_page;
    return WordsAt(vec2<f32>(f32(cell % DETAIL_SLOTS_ROW), f32(cell / DETAIL_SLOTS_ROW)), slot / per_page, place, normals);
}

// ★ THE WORDS' RAMP'S RECORD of a slot (`detail::DetailAtlas::words_ramp`): past every slot's lattice block, one `vec4` a slot —
// the older words' slot plus one (nought: none), the place's mapping into them (`vd_client::arrival::ramp_mapping`), the clock
// the fade began.
@if(WORDS_RAMP)
fn words_ramp_record(slot: u32) -> vec4<u32> {
    let layers = u32(fade.layers.x);
    let slots = DETAIL_SLOTS_ROW * DETAIL_SLOTS_ROW * textureNumLayers(detail_own);
    return ground_lattice[(2u + CURVE_VEC4S + RELIEF_VEC4S + CDF_VEC4S) * layers + slots * layers * 3u + slot];
}

// ★ THE RECORD'S FOURTH WORD FOR AN OLD BUILD PAINTED PLAIN (`detail::WORDS_PLAIN`, 2026-12-12).
const WORDS_PLAIN: u32 = 1u;

// ★ THE PIECES' STATE TINT, a run's reading (B383, `VD_DEBUG_PIECE_STATE=1`, `detail::piece_state_bits`): a piece's paint tinted
// by the ground its map's fine level stood on — the whole ground untinted, the 128 m ground yellow, the rough ground red, its own
// level spread blue — incomplete pieces magenta, words waiting for canopy planes green.
fn piece_tint(s: DetailShade, w: u32) -> DetailShade {
    @if(!PIECE_STATE_DEBUG)
    return s;
    @if(PIECE_STATE_DEBUG)
    {
        if (w & 0x8000u) == 0u {
            return s;
        }
        let ground = (w >> 8u) & 3u;
        var tint = vec3<f32>(1.0);
        // (Mode 3: the piece's face — +X red, −X green, +Y blue, −Y yellow, +Z cyan, −Z magenta.)
        if ((w >> 10u) & 1u) == 1u {
            let face = (w >> 21u) & 7u;
            var faces = array<vec3<f32>, 6>(vec3<f32>(1.0, 0.2, 0.15), vec3<f32>(0.3, 1.0, 0.3), vec3<f32>(0.25, 0.45, 1.0),
                                            vec3<f32>(1.0, 0.85, 0.15), vec3<f32>(0.2, 1.0, 1.0), vec3<f32>(1.0, 0.25, 1.0));
            tint = faces[min(face, 5u)];
            var o = s;
            let luma = dot(s.paint, vec3<f32>(0.2126, 0.7152, 0.0722));
            o.paint = mix(s.paint, tint * (0.15 + luma), 0.7);
            return o;
        }
        // (Mode 2: the piece's rung — 10 and nearer untinted, 11 cyan, 12 magenta, 13 red, 14 blue, 15 yellow, 16 and up green.)
        if ((w >> 14u) & 1u) == 1u {
            let rung = (w >> 16u) & 31u;
            if rung == 11u {
                tint = vec3<f32>(0.2, 1.0, 1.0);
            } else if rung == 12u {
                tint = vec3<f32>(1.0, 0.25, 1.0);
            } else if rung == 13u {
                tint = vec3<f32>(1.0, 0.2, 0.15);
            } else if rung == 14u {
                tint = vec3<f32>(0.25, 0.45, 1.0);
            } else if rung == 15u {
                tint = vec3<f32>(1.0, 0.85, 0.15);
            } else if rung >= 16u {
                tint = vec3<f32>(0.3, 1.0, 0.3);
            }
            var o = s;
            let luma = dot(s.paint, vec3<f32>(0.2126, 0.7152, 0.0722));
            o.paint = select(s.paint, mix(s.paint, tint * (0.15 + luma), 0.7), any(tint != vec3<f32>(1.0)));
            return o;
        }
        if ground == 1u {
            tint = vec3<f32>(1.0, 0.85, 0.15);
        } else if ground == 2u {
            tint = vec3<f32>(1.0, 0.2, 0.15);
        } else if ground == 3u {
            tint = vec3<f32>(0.25, 0.45, 1.0);
        }
        if ((w >> 12u) & 1u) == 1u {
            tint = tint * vec3<f32>(1.0, 0.3, 1.0);
        }
        if ((w >> 13u) & 1u) == 1u {
            tint = tint * vec3<f32>(0.3, 1.0, 0.3);
        }
        var o = s;
        let luma = dot(s.paint, vec3<f32>(0.2126, 0.7152, 0.0722));
        o.paint = select(s.paint, mix(s.paint, tint * (0.15 + luma), 0.7), any(tint != vec3<f32>(1.0)));
        return o;
    }
}

// ★ AN OLD BUILD'S PLAIN LOOK (the rungs' blending in time, 2026-12-12; a rebuilt piece's fade, `detail::WORDS_PLAIN`): the old
// build drew no detail map, so it showed its vertices' law paint (the vertex stage's: the bare rock by the slope's law, the snow
// over the realm's line, the soil the rest) under its smooth light. Drawn here on the rebuild's own shape at the pixel, which at
// its landing IS the old build's surface (`vd_client::arrival::rebuilt_own`): the light by the drawn facet's own normal, the
// rock by the slope's law at it, the snow by the vertex stage's line word (its height the drawn one), no river share.
@if(DETAIL_MAP)
fn plain_shade(in: VertexOutput, dp: vec3<f32>, dq: vec3<f32>) -> DetailShade {
    let radial = normalize(in.world_position.xyz - table.centre.xyz);
    let facet = normalize(cross(dp, dq));
    let n = select(facet, -facet, dot(facet, radial) < 0.0);
    let c = clamp(dot(n, radial), 0.0, 1.0);
    let tan2 = (1.0 - c * c) / max(c * c, 1e-6);
    let rock = 1.0 - clamp(1.0 - tan2 / (SOIL_CRITICAL_SLOPE * SOIL_CRITICAL_SLOPE), 0.0, 1.0);
    let snow = (1.0 - rock) * clamp(in.world_tangent.w, 0.0, 1.0);
    let paint = ROCK_ALBEDO * rock + SNOW_ALBEDO * snow + SOIL_ALBEDO * (1.0 - rock - snow);
    return DetailShade(n, paint, 0.0, 1.0, 1.0, 1.0, vec4<f32>(0.0), 0.0);
}

// ★ THE DETAIL MAP SHADES AND PAINTS a pixel (ruling B124) from its piece's own words — ★ and under the words' ramp (the rungs'
// blending in time, 2026-12-11; `VD_WORDS_RAMP=1`) a piece that landed less than the arrival ramp ago is shaded from the words
// drawn at its place before it too (its cover's, or its old build's), the two mixed by the ramp's age: the materials fade in
// over half a second as the shape rises, never in one frame. One evaluation a pass of a loop (one copy of the code).
fn detail_shade(in: VertexOutput, dp: vec3<f32>, dq: vec3<f32>) -> DetailShade {
    @if(DETAIL_MAP)
    let slot = u32(round(in.world_tangent.z));
    @if(DETAIL_MAP)
    let own_at = words_at(slot, in.world_tangent.xy, false);
    @if(DETAIL_MAP && WORDS_RAMP && !RELIEF)
    {
        let r = words_ramp_record(slot);
        let age = clamp(f32((table.clock.x - r.z) & CLOCK_MASK) / f32(max(table.clock.y, 1u)), 0.0, 1.0);
        // ★ A REBUILT PIECE whose old build drew no map fades from that build's plain look (`plain_shade`, 2026-12-12).
        let plain = (r.w & 0xffu) == WORDS_PLAIN;
        if (r.x > 0u || plain) && age < 1.0 {
            let k = r.y & 15u;
            let o = vec2<f32>(f32((r.y >> 4u) & 0x3fffu), f32(r.y >> 18u));
            let older_at = words_at(max(r.x, 1u) - 1u, (in.world_tangent.xy + CHUNK_EDGE_CELLS * o) / f32(1u << k), k == 0u);
            var sum = DetailShade(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0.0, 0.0, 0.0, vec4<f32>(0.0), 0.0);
            for (var i = 0u; i < 2u; i++) {
                var at = older_at;
                var wt = 1.0 - age;
                if i == 1u {
                    at = own_at;
                    wt = age;
                }
                var s: DetailShade;
                if i == 0u && plain {
                    s = plain_shade(in, dp, dq);
                } else {
                    s = detail_shade_words(in, dp, dq, at);
                }
                sum.normal += wt * s.normal;
                sum.paint += wt * s.paint;
                sum.textured += wt * s.textured;
                sum.rough += wt * s.rough;
                sum.occlusion += wt * s.occlusion;
                sum.lit += wt * s.lit;
                sum.canopy = vec4<f32>(sum.canopy.xy + wt * s.canopy.xy, select(sum.canopy.z, s.canopy.z, wt >= 0.5),
                                       sum.canopy.w + wt * s.canopy.w);
                sum.river += wt * s.river;
            }
            sum.normal = normalize(sum.normal);
            return piece_tint(sum, r.w);
        }
        return piece_tint(detail_shade_words(in, dp, dq, own_at), r.w);
    }
    @if(DETAIL_MAP && (!WORDS_RAMP || RELIEF))
    return detail_shade_words(in, dp, dq, own_at);
    @if(!DETAIL_MAP)
    return DetailShade(in.world_normal, vec3<f32>(0.0), 0.0, 0.0, 1.0, 1.0, vec4<f32>(0.0), 0.0);
}

// ★ THE OLD BUILD'S OFFSET of a rebuilt piece's vertex (`vd_client::arrival::previous_bytes`): the half float in the quarter
// word's two spare bytes, metres along the radial to the surface its old build drew there; nought on every other piece.
fn vertex_previous_m(vertex: FadeVertex) -> f32 {
    @if(QUARTERS)
    return unpack2x16float(u32(round(vertex.quarter.z * 255.0)) | (u32(round(vertex.quarter.w * 255.0)) << 8u)).x;
    @if(!QUARTERS)
    return 0.0;
}

// The vertex's quarter (`qx + 2·qy`), or four (never open) for a mesh that carries none.
fn vertex_quarter(vertex: FadeVertex) -> u32 {
    @if(QUARTERS)
    return u32(vertex.quarter.x > 0.5) + 2u * u32(vertex.quarter.y > 0.5);
    @if(!QUARTERS)
    return 4u;
}

// ★ THE GROUND'S VERTEX OUTPUT: the engine's own (`forward_io` or the prepass's `io`, field for field, location for
// location, so the fragment stage takes the engine's struct) and the far edge's clip distance, which only a vertex stage
// may write.
struct GroundOutput {
    @builtin(position) position: vec4<f32>,
    @builtin(clip_distances) far_edge: array<f32, 1>,
    @if(!PREPASS_PIPELINE)
    @location(0) world_position: vec4<f32>,
    @if(!PREPASS_PIPELINE)
    @location(1) world_normal: vec3<f32>,
    @if(!PREPASS_PIPELINE && VERTEX_UVS_A)
    @location(2) uv: vec2<f32>,
    @if(!PREPASS_PIPELINE && VERTEX_UVS_B)
    @location(3) uv_b: vec2<f32>,
    @if(!PREPASS_PIPELINE && VERTEX_TANGENTS)
    @location(4) world_tangent: vec4<f32>,
    @if(!PREPASS_PIPELINE && VERTEX_COLORS)
    @location(5) color: vec4<f32>,
    @if(!PREPASS_PIPELINE && VERTEX_OUTPUT_INSTANCE_INDEX)
    @location(6) @interpolate(flat) instance_index: u32,
    @if(!PREPASS_PIPELINE && VISIBILITY_RANGE_DITHER)
    @location(7) @interpolate(flat) visibility_range_dither: i32,
    @if(PREPASS_PIPELINE && VERTEX_UVS_A)
    @location(0) uv: vec2<f32>,
    @if(PREPASS_PIPELINE && VERTEX_UVS_B)
    @location(1) uv_b: vec2<f32>,
    @if(PREPASS_PIPELINE && NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    @location(2) world_normal: vec3<f32>,
    @if(PREPASS_PIPELINE && NORMAL_PREPASS_OR_DEFERRED_PREPASS && VERTEX_TANGENTS)
    @location(3) world_tangent: vec4<f32>,
    @if(PREPASS_PIPELINE)
    @location(4) world_position: vec4<f32>,
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    @location(5) previous_world_position: vec4<f32>,
    @if(PREPASS_PIPELINE && UNCLIPPED_DEPTH_ORTHO_EMULATION)
    @location(6) unclipped_depth: f32,
    @if(PREPASS_PIPELINE && VERTEX_OUTPUT_INSTANCE_INDEX)
    @location(7) @interpolate(flat) instance_index: u32,
    @if(PREPASS_PIPELINE && VERTEX_COLORS)
    @location(8) color: vec4<f32>,
    @if(PREPASS_PIPELINE && VISIBILITY_RANGE_DITHER)
    @location(9) @interpolate(flat) visibility_range_dither: i32,
    // ★ THE RIVER UNDER THE POINT (R3, ruling B346), handed to the fragment stage beside the engine's own.
    @if(RIVER_CURRENT && !PREPASS_PIPELINE)
    @location(8) river: vec4<f32>,
}

// ★ THE RIVER'S WORD AS THE FRAGMENT STAGE TAKES IT (R3): the vertex stage's location 8 on a sheet that carries its rivers.
struct RiverIn {
    @location(8) river: vec4<f32>,
}

// The engine's output with the far edge: the clip distance is the band's far edge less the vertex's distance from the
// eye (the render frame's origin), cut where it is negative — the discard's own test, on the vertices.
fn ground_output(out: VertexOutput) -> GroundOutput {
    var g: GroundOutput;
    g.position = out.position;
    g.far_edge[0] = bands().w - length(out.world_position.xyz);
    g.world_position = out.world_position;
    @if(!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    g.world_normal = out.world_normal;
    @if(VERTEX_UVS_A)
    g.uv = out.uv;
    @if(VERTEX_UVS_B)
    g.uv_b = out.uv_b;
    @if(VERTEX_TANGENTS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS))
    g.world_tangent = out.world_tangent;
    @if(VERTEX_COLORS)
    g.color = out.color;
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    g.instance_index = out.instance_index;
    @if(VISIBILITY_RANGE_DITHER)
    g.visibility_range_dither = out.visibility_range_dither;
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    g.previous_world_position = out.previous_world_position;
    @if(PREPASS_PIPELINE && UNCLIPPED_DEPTH_ORTHO_EMULATION)
    g.unclipped_depth = out.unclipped_depth;
    return g;
}

// ★ THE RELIEF'S VERTEX (R2): a node's grid point on the drawn ground's base, lifted by the materials (`relief_node_point`);
// cut past the drawn reach, where rung 0 stands unsunk on the same ground.
@if(RELIEF)
@vertex
fn vertex(vertex: FadeVertex) -> GroundOutput {
    var out: VertexOutput;
    let p = relief_node_point(vertex.instance_index, vertex.position);
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let lying = (world_from_local * vec4<f32>(p.local, 1.0)).xyz;
    // ★ The drifted snow's rise (B407), along the point's radial.
    let world = lying + normalize(lying - table.centre.xyz) * ground_drift(lying);
    out.world_position = vec4<f32>(world, 1.0);
    out.position = position_world_to_clip(world);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(p.normal, vertex.instance_index);
    // The bench's switch 8192: the relief's height rides the snow word's place, for the fragment to paint (a diagnosis).
    @if(VERTEX_TANGENTS)
    out.world_tangent = vec4<f32>(p.at, f32(p.detail_slot), select(0.0, p.height, (u32(fade.surface.z) & 8192u) != 0u));
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    out.previous_world_position = vec4<f32>(step_point(world), 1.0);
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex.instance_index;
    var g = ground_output(out);
    g.far_edge[0] = select(relief[0].z - length(world), -1.0, relief_blinked() || p.cut);
    return g;
}

@if(!RELIEF)
@vertex
fn vertex(vertex: FadeVertex) -> GroundOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let own = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(vertex.position, 1.0));
    let d = length(own.xyz);
    // The vertex's radial — ★ its own place less the body's centre in this frame's render space (ruling B89: the realm's
    // band table carries the centre, rewritten every frame, so no vertex carries a radial and no material is rewritten
    // as the eye moves) — its target along it, and its sink along it: the morph in world space (step 5: one metre per
    // vertex, the sink one number per rung).
    let radial = normalize(own.xyz - table.centre.xyz);
    let coarser = own.xyz + radial * vertex.morph_m;
    let sink = radial * fade.sink.x;
    // ★ A REBUILT PIECE'S OWN PLACE (the rungs' blending in time, 2026-12-12; `vd_client::arrival::rebuilt_own`): its old
    // build's surface on the radial at its landing, its own place half a second later — the place the band's rule morphs and
    // sinks; every other piece's own place.
    let previous_m = vertex_previous_m(vertex);
    let own_place = own.xyz + radial * previous_m * (1.0 - rebuilt_now(mesh_functions::get_tag(vertex.instance_index)));
    // ★ THE ARRIVAL RAMP (slice R1c; `vd_client::arrival::RampVertex::placed`): a chunk that landed
    // late starts on its stand-in's drawn surface — the coarser surface on its radial, sunk by the
    // stand-in's sink (`fade.sink.y`) times this rung's wholeness, which IS the stand-in's unrisen
    // share — and rises into its own place over the ramp; a chunk that entered whole reads a = 1.
    // ★ THE OWN-HEIGHT STAND-IN (2026-09-30; `vd_client::stand_in`): a stand-in stands at its own
    // height (its sink's weight nought) until its finer ground has all arrived, then sinks under it
    // over the ramp; a chunk landing on a stand-in at its own height starts on the coarser surface.
    let tag = mesh_functions::get_tag(vertex.instance_index);
    let ramp = arrival(vertex.instance_index);
    let morphed = mix(
        coarser - radial * fade.sink.y * whole(d) * start_share(tag),
        mix(coarser, own_place, whole(d)) - sink * (1.0 - risen(d)) * sink_weight_at(tag, vertex_quarter(vertex)),
        ramp,
    );
    // THE SPLAT: the vertex as a camera-facing square one cell wide, spread in view space after
    // the morph and the sink, so it faces the eye by construction.
    @if(SPLAT)
    let view_pos = view.view_from_world * vec4<f32>(morphed, 1.0);
    // Two cells wide (MEASURED at one cell: 3 183 crack pixels between splats on the aloft
    // stand — surface-nets vertices stand up to 1.7 cells apart on a diagonal).
    @if(SPLAT)
    let splat_pos = view_pos.xyz + vec3<f32>(vertex.corner * fade.splat.x, 0.0);
    @if(SPLAT)
    out.world_position = view.world_from_view * vec4<f32>(splat_pos, 1.0);
    @if(SPLAT)
    out.position = view.clip_from_view * vec4<f32>(splat_pos, 1.0);
    @if(!SPLAT)
    out.world_position = vec4<f32>(morphed, 1.0);
    @if(!SPLAT)
    out.position = position_world_to_clip(out.world_position.xyz);
    @if(OCT_NORMAL)
    let own_normal = oct_decode(vertex.oct_normal);
    @if(!OCT_NORMAL)
    let own_normal = vertex.normal;
    // THE SHADE HANDS OVER WITH THE SHAPE (item 20): the same blend as the position's — and a late
    // chunk starts on its stand-in's shade, which is its morph normal (slice R1c).
    let local_normal = normalize(mix(oct_decode(vertex.morph_normal), own_normal, whole(d) * ramp));
    out.world_normal = mesh_functions::mesh_normal_local_to_world(local_normal, vertex.instance_index);
    // ★ RUNG 0 GIVES WAY UNDER THE RELIEF (the near-eye relief, R2; the design §5.1): inside the relief's drawn reach rung 0
    // drops along its own normal by the deepest hollow, whole inside half the reach, nought at it (the ladder's own ramp);
    // only rung 0 (its cell one metre) and only a piece with a detail map, as the relief stands over those alone.
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT)
    let relief_head = relief[0];
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT)
    let give = select(0.0, relief_head.y * clamp(2.0 * (1.0 - d / max(relief_head.z, 1.0e-3)), 0.0, 1.0),
                      fade.splat.x == 1.0 && relief_head.z > 0.0 && !relief_blinked());
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT)
    out.world_position = vec4<f32>(out.world_position.xyz - out.world_normal * give, 1.0);
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT)
    out.position = position_world_to_clip(out.world_position.xyz);
    // ★ THE SNOW'S DRIFTS (ruling B407): the ground raised along its radial by the drifted snow past the even layer.
    let drift_up = ground_drift(out.world_position.xyz);
    out.world_position = vec4<f32>(out.world_position.xyz + radial * drift_up, 1.0);
    out.position = select(out.position, position_world_to_clip(out.world_position.xyz), drift_up != 0.0);
    // ★ THE SURFACE HANDS OVER WITH THE SHAPE (ruling B75 item 4): the rock by the same blend as the shade, the height
    // by the same blend as the position, and the snow over the realm's line at that height — on the latitude's sine,
    // the radial's part along the body's spin axis (`vd_terrain::surface::POLE_AXIS`, carried by the band table). The
    // soil is the rest.
    @if(GROUND_SURFACE)
    let w = whole(d) * ramp;
    @if(GROUND_SURFACE)
    let rock = mix(vertex.surface.y, vertex.surface.x, w);
    @if(GROUND_SURFACE)
    let over_line = snow_over(vertex.height_m + vertex.morph_m * (1.0 - w) + dot(own_place - own.xyz, radial) * w,
                              dot(radial, table.pole.xyz));
    // ★ THE DETAIL MAP (ruling B124): the fragment stage paints from the map; it takes the place and the slot in the
    // tangent's slot, and the snow line's word in its fourth. ★ NO COLOUR OUT (the speed step, part ten): every output
    // of a vertex goes through memory on a tiled GPU, and MEASURED at the walker's stand the main pass's vertex stage
    // cost 8.35 ms against the prepass's 3.22 for the same vertices (20 numbers out against 12); a piece that paints
    // from its map read only the colour's fourth word, so the colour is not sent at all.
    @if(GROUND_SURFACE && DETAIL_MAP)
    out.world_tangent = vec4<f32>(
        f32(vertex.detail.x) / DETAIL_QUANTUM - 1.0,
        f32(vertex.detail.y) / DETAIL_QUANTUM - 1.0,
        f32(vertex.detail.z),
        over_line,
    );
    @if(GROUND_SURFACE && !DETAIL_MAP)
    let snow = (1.0 - rock) * over_line;
    @if(GROUND_SURFACE && !DETAIL_MAP)
    let ground = ROCK_ALBEDO * rock + SNOW_ALBEDO * snow + SOIL_ALBEDO * (1.0 - rock - snow);
    // ★ A NARROWER RIVER'S SHARE (slice W2): the part of the cell its water covers, by the same blend as the rock, seen as
    // deep water's own colour (the medium's law with no floor showing, as the sheet draws it far from a shore).
    @if(GROUND_SURFACE && !DETAIL_MAP)
    let river = mix(vertex.surface.w, vertex.surface.z, w);
    @if(GROUND_SURFACE && !DETAIL_MAP)
    out.color = vec4<f32>(river_paint(ground, river, radial), 1.0);
    // ★ THE SEA FLOOR'S SEDIMENT (rulings B333–B335, `vd_client::sea_floor`): under the water the floor is the sea's own — its
    // bare rock by the slope (as the ground's), the rest the sediment the laws lay there: the water vertex's surface word holds
    // its mud and its carbonate share in the place of the narrower river's (the sand the rest), on every rung, so the floor seen
    // through the water from above is the floor seen from under it.
    @if(WATER_SURFACE)
    let sea_sand = 1.0 - vertex.surface.z - vertex.surface.w;
    @if(WATER_SURFACE)
    out.color = vec4<f32>(
        ROCK_ALBEDO * rock + (1.0 - rock) * (SEA_SAND_ALBEDO * sea_sand + SEA_MUD_ALBEDO * vertex.surface.z
            + SEA_CARBONATE_ALBEDO * vertex.surface.w),
        1.0,
    );
    // ★ THE WATER'S COLOUR BY THE MEDIUM'S LAW (ruling B109): the floor's paint (above) seen through the water's depth —
    // the irradiance reflectance under the surface of water `H` deep over a floor of albedo `A` (Maritorena, Morel &
    // Gentili 1994), `R = R∞ (1 − e^(−2KH)) + A e^(−2KH)`, with the diffuse attenuation `K = (a + b_b) / μ` along the sun's
    // ray bent into the water, then passed up through the surface (Austin's factor). The depth hands over with the
    // shape, as the paint does; the alpha carries the slope variance to the fragment stage.
    @if(WATER_SURFACE)
    let depth = mix(vertex.water.y, vertex.water.x, w);
    // The sun's row (the band table's last, after the snow's): the direction to it, and one where a sun shines.
    @if(WATER_SURFACE)
    let sun = table.rows[2u * table.clock.w + 2u];
    @if(WATER_SURFACE)
    let cos_sun = select(1.0, max(dot(radial, sun.xyz), 0.0), sun.w > 0.5);
    @if(WATER_SURFACE)
    let mu = sqrt(1.0 - (1.0 - cos_sun * cos_sun) / (WATER_INDEX * WATER_INDEX));
    @if(WATER_SURFACE)
    let through = exp(-2.0 * (WATER_ABSORB + WATER_BACKSCATTER) / mu * depth);
    @if(WATER_SURFACE)
    let deep = WATER_DEEP_SHARE * WATER_BACKSCATTER / WATER_ABSORB;
    // The alpha carries the depth (the waves' shallow-water law reads it); the tangent's slot carries the wind, turned
    // into render space by the piece's own placement (a turn and a shift: its length is kept), and in its fourth word
    // ★ THE WATER'S OWN LEVEL (the speed step, part ten): how far along its radial the hand-over moved the vertex from
    // its place at the water's level (the morph toward the coarser rung, the sink under the finer one, the arrival
    // ramp), so the waves are read where the water stands. MEASURED before: the waves were read at the drawn place, and
    // the plane waves' phase moved with the sink across a rung's hand-over band — the band's pattern slid as the eye
    // moved, and changed with the sheet's own triangles (a thinned sheet interpolates its sink over larger ones).
    // ★ THE WET SHARE (the water's own surface, `vd_client::top`; the water word's fourth): across the shore's one cell
    // the water's colour gives way to the floor's own paint; on the water (one) the medium's law alone.
    @if(WATER_SURFACE)
    let water_colour = WATER_UP * mix(deep, out.color.rgb, through);
    @if(WATER_SURFACE)
    out.color = vec4<f32>(mix(out.color.rgb, water_colour, vertex.water.w), depth);
    @if(WATER_SURFACE)
    out.world_tangent = vec4<f32>(
        (world_from_local * vec4<f32>(vertex.wind, 0.0)).xyz,
        dot(out.world_position.xyz - own.xyz, radial),
    );
    // ★ THE WAVES' MOTION (slice S5): the water's vertex drawn where its particle stands now; the place handed to the
    // fragment stays its rest place, so the slopes, the whitecaps and the light read the particle the vertex moved. The
    // prepass draws the moved place itself (its motion reads it) — the same sum on the same words, so the two depths agree.
    @if(WATER_SURFACE && SEA_HEIGHT)
    let wave_motion = sea_motion(own.xyz, out.world_tangent.xyz, depth, d);
    @if(WATER_SURFACE && SEA_HEIGHT)
    out.position = position_world_to_clip(out.world_position.xyz + wave_motion.now);
    @if(WATER_SURFACE && SEA_HEIGHT && PREPASS_PIPELINE)
    out.world_position = vec4<f32>(out.world_position.xyz + wave_motion.now, 1.0);
    // ★ THE PREVIOUS PLACE (the one geometry pass, T3; the motion prepass's rule, `ladder_fade_prepass.wesl`, step for step;
    // `vd_client::motion::previous_placed`): the vertex's own place and radial carried into last frame's render space by
    // its realm's step and placed there by the same rule as `morphed`, on last frame's band row and ramp weight.
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_own = step_point(own.xyz);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_radial = step_turn(radial);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_d = length(last_own);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_b = last_bands();
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_coarser = last_own + last_radial * vertex.morph_m;
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_own_place = last_own + last_radial * previous_m * (1.0 - rebuilt_last(tag));
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let last_placed = mix(
        last_coarser - last_radial * fade.sink.y * whole_in(last_b, last_d) * start_share(tag),
        mix(last_coarser, last_own_place, whole_in(last_b, last_d))
            - last_radial * fade.sink.x * (1.0 - risen_in(last_b, last_d))
                * last_sink_weight_at(tag, vertex_quarter(vertex)),
        last_arrival(vertex.instance_index),
    );
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && SPLAT)
    let last_view = prepass_bindings::previous_view_uniforms.view_from_world;
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && SPLAT)
    let last_turn = mat3x3<f32>(last_view[0].xyz, last_view[1].xyz, last_view[2].xyz);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && SPLAT)
    let last_corner = transpose(last_turn) * vec3<f32>(vertex.corner * fade.splat.x, 0.0);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && SPLAT)
    out.previous_world_position = vec4<f32>(last_placed + last_corner, 1.0);
    // The waves' motion at the frame before's second, at the same particle, turned into last frame's render space.
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && !SPLAT && SEA_HEIGHT)
    out.previous_world_position = vec4<f32>(last_placed + step_turn(wave_motion.last), 1.0);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && !SPLAT && !SEA_HEIGHT)
    out.previous_world_position = vec4<f32>(last_placed, 1.0);
    // ★ RUNG 0'S SINK UNDER THE RELIEF in last frame too (R2: without it the history was read a sink away — a smear on a
    // still eye).
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS && GROUND_SURFACE && DETAIL_MAP && !SPLAT)
    out.previous_world_position = vec4<f32>(out.previous_world_position.xyz - step_turn(out.world_normal * give), 1.0);
    // The drifts' rise in last frame too (the floor stands in the world).
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    out.previous_world_position = vec4<f32>(out.previous_world_position.xyz + step_turn(radial * drift_up), 1.0);
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex.instance_index;
    var handed = ground_output(out);
    @if(RIVER_CURRENT && !PREPASS_PIPELINE)
    handed.river = vertex.river;
    return handed;
}

// ★ THE SURFACE FROM BELOW (ruling B331's V3c; `docs/investigation/2026-12-01/water_volume_slices.md` §6): a water fragment
// seen from under its surface draws the light passing DOWN through it, never a lit surface — inside Snell's window the sky's
// radiance along the refracted ray (the air's environment map) times Fresnel's transmittance and n² (the radiance gathered into
// the cone); the sun by Walter, Marschner, Li & Torrance's (2007) rough dielectric transmission at the waves' unresolved slope
// variance; the reflected share (all of it past the critical angle, 48.6°) the deep water's own light along the reflected ray —
// the single scattering of the sun's refracted beam and of the sky's light to infinite depth (the sky pass's own law,
// `render_sky.wesl`'s `water_inscatter`), the δ-scaled phase per channel.
const UNDER_PI: f32 = 3.14159265;

@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn under_fresnel_t(cos_i: f32, n1: f32, n2: f32) -> f32 {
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

@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn under_phase(cos_theta: f32) -> vec3<f32> {
    let g = WATER_PHASE_G;
    let d = 1.0 + g * g - 2.0 * g * cos_theta;
    return (1.0 - g * g) / (4.0 * UNDER_PI * d * sqrt(d));
}

// The environment map along `dir` at a perceptual roughness, as the engine reads it (its turn, its left-handed cube), with its
// intensity; nought where the view holds none.
@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn under_sky(dir: vec3<f32>, perceptual_roughness: f32, diffuse: bool) -> vec3<f32> {
    let probes = under_views::light_probes;
    if probes.view_cubemap_index < 0 {
        return vec3<f32>(0.0);
    }
    var d = quat_rotate(probes.view_rotation, dir);
    d.z = -d.z;
    let level = perceptual_roughness * f32(probes.smallest_specular_mip_level_for_view);
    var sampled = vec3<f32>(0.0);
    @if(ENVIRONMENT_MAP && !MULTIPLE_LIGHT_PROBES_IN_ARRAY)
    if diffuse {
        sampled = textureSampleLevel(under_views::diffuse_environment_map, under_views::environment_map_sampler, d, 0.0).rgb;
    } else {
        sampled = textureSampleLevel(under_views::specular_environment_map, under_views::environment_map_sampler, d, level).rgb;
    }
    @if(ENVIRONMENT_MAP && MULTIPLE_LIGHT_PROBES_IN_ARRAY)
    if diffuse {
        sampled = textureSampleLevel(
            under_views::diffuse_environment_maps[probes.view_cubemap_index],
            under_views::environment_map_sampler,
            d,
            0.0,
        ).rgb;
    } else {
        sampled = textureSampleLevel(
            under_views::specular_environment_maps[probes.view_cubemap_index],
            under_views::environment_map_sampler,
            d,
            level,
        ).rgb;
    }
    return sampled * probes.intensity_for_view;
}

// The sun's irradiance across its beam at the point `p` (render space): its light's colour through the air's transmittance.
@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn under_sun(p: vec3<f32>, to_sun: vec3<f32>) -> vec3<f32> {
    var e = under_views::lights.directional_lights[0].color.rgb;
    @if(ATMOSPHERE)
    let air = under_views::atmosphere;
    @if(ATMOSPHERE)
    let p_as = (air.world_to_atmosphere * vec4<f32>(p, 1.0)).xyz;
    @if(ATMOSPHERE)
    let uv = under_bruneton::transmittance_lut_r_mu_to_uv(air, max(length(p_as), air.inner_radius), dot(to_sun, normalize(p_as)));
    @if(ATMOSPHERE)
    e = e * textureSampleLevel(
        under_views::atmosphere_transmittance_texture,
        under_views::atmosphere_transmittance_sampler,
        uv,
        0.0,
    ).rgb;
    return e;
}

@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn under_ggx(cos_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = cos_h * cos_h * (a2 - 1.0) + 1.0;
    return a2 / (UNDER_PI * d * d);
}

@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn under_smith(cos_v: f32, alpha: f32) -> f32 {
    let c = abs(cos_v);
    return 2.0 * c / (c + sqrt(alpha * alpha + (1.0 - alpha * alpha) * c * c));
}

// The surface at `p` (render space, the waves' normal `wave_n` and their unresolved slope variance) seen from under it: its
// light toward the eye times the view's exposure, and one in `w`; nought in `w` where the eye stands over it.
@if(!PREPASS_PIPELINE && WATER_SURFACE)
fn water_from_below(p: vec3<f32>, wave_n: vec3<f32>, variance: f32) -> vec4<f32> {
    let up = normalize(p - table.centre.xyz);
    let to_eye = view.world_position.xyz - p;
    if dot(to_eye, up) >= 0.0 {
        return vec4<f32>(0.0);
    }
    let v = normalize(to_eye);
    // The waves' normal on the water's side, and the eye's ray rising to the surface.
    let n_w = -wave_n;
    let ray = -v;
    let cos_i = max(dot(v, n_w), 1.0e-4);
    let pass_out = under_fresnel_t(cos_i, WATER_INDEX, 1.0);
    let alpha = max(sqrt(variance), 1.0e-3);
    var light = vec3<f32>(0.0);
    if pass_out > 0.0 {
        light += pass_out * WATER_INDEX * WATER_INDEX * under_sky(refract(ray, n_w, WATER_INDEX), sqrt(alpha), false);
    }
    // The sun through the surface (Walter et al. 2007, eq. 21): the eye's direction `v` in the water (η 1.333), the sun's `o` in
    // the air (η 1), the half vector of transmission −(η_i v + η_o o), the waves' normal on the air's side.
    let to_sun = under_views::lights.directional_lights[0].direction_to_light;
    let sun_up = dot(to_sun, up);
    let e_sun = select(vec3<f32>(0.0), under_sun(p, to_sun), (under_views::lights.n_directional_lights > 0u) & (sun_up > 0.0));
    let o = to_sun;
    let h = normalize(-(WATER_INDEX * v + o));
    let cos_h = dot(h, wave_n);
    let i_h = dot(v, h);
    let o_h = dot(o, h);
    let i_n = abs(dot(v, wave_n));
    let o_n = dot(o, wave_n);
    if (cos_h > 0.0) & (o_n > 0.0) & (i_h < 0.0) & (o_h > 0.0) {
        let denom = WATER_INDEX * i_h + o_h;
        let f_t = abs(i_h) * o_h / max(i_n * o_n, 1.0e-6)
            * under_fresnel_t(abs(i_h), WATER_INDEX, 1.0)
            * under_smith(i_n, alpha) * under_smith(o_n, alpha) * under_ggx(cos_h, alpha)
            / max(denom * denom, 1.0e-6);
        light += f_t * e_sun * o_n;
    }
    // The deep water's own light along the reflected ray (the single scattering of the sun's beam and the sky's light to
    // infinite depth: `∫_0^∞ e^{−c s (1 − r_up/μ)} ds = 1 / (c (1 − r_up/μ))`).
    let r = reflect(ray, n_w);
    let r_up = dot(r, up);
    let b = WATER_SCATTER_D;
    let c = WATER_ABSORB + b;
    let cos_c = sqrt(1.0 - 1.0 / (WATER_INDEX * WATER_INDEX));
    let mu_sky = (2.0 / 3.0) * (1.0 - cos_c * cos_c * cos_c) / (1.0 - cos_c * cos_c);
    // The sky's irradiance on the level (the diffuse map holds it over π), passed into the water at a uniform sky's mean
    // transmittance (four rings, cosine-weighted).
    var pass_in_sky = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let mu = (f32(k) + 0.5) / 4.0;
        pass_in_sky += under_fresnel_t(mu, 1.0, WATER_INDEX) * mu;
    }
    pass_in_sky = pass_in_sky / 2.0;
    let e_sky = UNDER_PI * under_sky(up, 1.0, true) * pass_in_sky;
    // The diffuse light falls by Gordon's `K`, an isotropic source of its scalar irradiance; the sun's direct beam by the
    // δ-scaled phase, its own diffuse part the downwelling light less the beam (the sky pass's `water_inscatter`, to infinity).
    let k_part = WATER_GORDON * (WATER_ABSORB + WATER_BACKSCATTER);
    let diffuse = b / (4.0 * UNDER_PI * mu_sky);
    var deep = diffuse * e_sky / (c - k_part / mu_sky * r_up);
    if sun_up > 0.0 {
        let mu_w = sqrt(1.0 - (1.0 - sun_up * sun_up) / (WATER_INDEX * WATER_INDEX));
        let beam = refract(-to_sun, up, 1.0 / WATER_INDEX);
        let e_w = e_sun * under_fresnel_t(sun_up, 1.0, WATER_INDEX) * sun_up / mu_w;
        let direct = 1.0 / (c * (1.0 - r_up / mu_w));
        deep += b * under_phase(dot(beam, -r)) * e_w * direct;
        deep += diffuse * e_w * mu_w * (1.0 / (c - k_part / mu_w * r_up) - direct);
    }
    light += (1.0 - pass_out) * deep;
    return vec4<f32>(light * view.exposure, 1.0);
}

// THE FAR EDGE: the rung ends where it has become the coarser one — cut by the vertex stage's clip distance
// (`ground_output`), on the morphed vertices' distances interpolated across each triangle: a chord's sagitta nearer
// than the sphere, a fraction of a pixel at a rung's far edge, where its cells are a pixel or two — harmless, because
// the coarser rung is never cut on its near side and stands there.
// ★ THE FRAGMENT'S ENTRIES (R3, ruling B346): a sheet carrying its rivers' words takes the river's word beside the engine's
// output; every other piece reads none. One body for both.
@if(RIVER_CURRENT && !PREPASS_PIPELINE)
@fragment
fn fragment(in: VertexOutput, r: RiverIn, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    return fragment_with(in, is_front, r.river);
}

@if(!RIVER_CURRENT || PREPASS_PIPELINE)
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    return fragment_with(in, is_front, vec4<f32>(0.0));
}

fn fragment_with(in: VertexOutput, is_front: bool, river: vec4<f32>) -> FragmentOutput {
    // The pixel's footprint on the sea, metres (before any discard: a derivative wants every pixel of its quad).
    @if(WATER_SURFACE)
    let water_foot = max(length(dpdx(in.world_position.xyz)), length(dpdy(in.world_position.xyz)));
    // The cost bench's derivatives (taken here, where every pixel of the quad still runs).
    let bench_dp = dpdx(in.world_position.xyz);
    let bench_dq = dpdy(in.world_position.xyz);
    // The pixel's footprint on the ground, metres (a narrower river's waves' filter, B344).
    @if(DETAIL_MAP)
    let ground_foot = max(length(bench_dp), length(bench_dq));
    // ★ THE DETAIL MAP SHADES AND PAINTS (ruling B124); the geometric normal stays the mesh's, for the shadow's bias. Shaded
    // BEFORE the engine's surface words are made, so the textured ground's work does not hold them all in registers (a
    // tile-based GPU runs fewer pixels at once the more each holds).
    @if(DETAIL_MAP)
    let detail = detail_shade(in, bench_dp, bench_dq);
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    // ★ THE GROUND DRAWS THE SEASON'S SNOW ITSELF (the snow's patchy stages): the light pass's lying snow leaves the pack out.
    @if(DETAIL_MAP)
    if fade.splat.w > 0.5 {
        pbr_input.material.flags |= STANDARD_MATERIAL_FLAGS_GROUND_SNOW_BIT;
    }
    // ★ THE PAINT IS THE COLOUR (ruling B75 item 4): the engine multiplied it by the material's own colour, which stays
    // the look of a mesh with no surface.
    @if(GROUND_SURFACE && !DETAIL_MAP)
    pbr_input.material.base_color = vec4<f32>(in.color.rgb, 1.0);
    // ★ (B383's reading, `VD_DEBUG_PIECE_STATE=1`: a piece with no map draws cyan.)
    @if(GROUND_SURFACE && !DETAIL_MAP && !WATER_SURFACE && PIECE_STATE_DEBUG)
    {
        pbr_input.material.base_color = vec4<f32>(mix(in.color.rgb, vec3<f32>(0.1, 0.9, 0.9), 0.75), 1.0);
    }
    // ★ A REBUILT PIECE PAINTED BY ITS VERTICES (the rungs' blending in time, 2026-12-12): its light fades from its old build's —
    // the drawn surface's own facet, which at its landing is the old build's surface (`plain_shade`'s rule) — over the ramp.
    @if(GROUND_SURFACE && !DETAIL_MAP && !WATER_SURFACE && WORDS_RAMP)
    {
        let rebuilt = rebuilt_now(mesh_functions::get_tag(in.instance_index));
        if rebuilt < 1.0 {
            let radial = normalize(in.world_position.xyz - table.centre.xyz);
            let facet = normalize(cross(bench_dp, bench_dq));
            let n = select(facet, -facet, dot(facet, radial) < 0.0);
            pbr_input.N = normalize(mix(n, pbr_input.N, rebuilt));
        }
    }
    @if(DETAIL_MAP)
    pbr_input.N = detail.normal;
    @if(DETAIL_MAP)
    pbr_input.material.base_color = vec4<f32>(detail.paint, 1.0);
    @if(DETAIL_MAP)
    pbr_input.material.perceptual_roughness = mix(pbr_input.material.perceptual_roughness, detail.rough, detail.textured);
    @if(DETAIL_MAP)
    pbr_input.diffuse_occlusion = pbr_input.diffuse_occlusion * detail.occlusion;
    // ★ The star's direct light alone (never the sky's) by the textures' own shadow (B187): the forward path's lighting reads
    // it here, the one geometry pass through the G-buffer's patched byte (`vendor/bevy_pbr`, PATCH.md).
    @if(DETAIL_MAP)
    pbr_input.directional_shadow_factor = pbr_input.directional_shadow_factor * detail.lit;
    // ★ A NARROWER RIVER'S WATER COAT (slice V4, [`sea_waves`], ruling B344): over the river's share of the pixel the water's own
    // surface reflects (its normal level, its roughness the clean surface's at the wind), and the ground's own reflection
    // keeps the rest of the pixel (its normal reflectance by `1 − s`).
    // ★ ITS WAVES (ruling B344): the surface the sea's spectrum draws under the eye's wind over the river's own depth, by the
    // pixel's own filter — the waves and the glint the top draws on a wider river ([`sea_waves`]: its normal, and GGX's α the
    // rest's RMS slope), so a river keeps one look as it narrows past the column; Cox & Munk's clean surface where no wave is
    // drawn (no foam: the ground carries no `SEA_FOAM`). MEASURED before (2026-12-02): the coat's normal the level radial, a
    // 9 m stream from 71 m drew as a flat grey band beside the 30 m river's ripples and glint.
    @if(DETAIL_MAP)
    if detail.river > 0.0 {
        let river_sea = sea_waves(
            in.world_position.xyz,
            eye_wind(),
            eye_row().z * pow(detail.river, 0.8),
            ground_foot,
        );
        pbr_input.material.clearcoat = detail.river;
        pbr_input.material.clearcoat_perceptual_roughness = sqrt(sqrt(river_sea.variance));
        pbr_input.clearcoat_N = river_sea.normal;
        // The bench's switch 16777216 (the far river band's A/B, ruling B351): the coat calm — the clean surface's least roughness,
        // the level normal — as the sheltered water's law draws the near river.
        if (u32(fade.surface.z) & 16777216u) != 0u {
            pbr_input.material.clearcoat_perceptual_roughness = sqrt(sqrt(max(river_sea.variance - COX_MUNK_FLOOR, 1.0e-5)));
            pbr_input.clearcoat_N = normalize(in.world_position.xyz - table.centre.xyz);
        }
        pbr_input.material.reflectance = pbr_input.material.reflectance * sqrt(1.0 - detail.river);
    }
    // ★ THE WAVES AND THE GLINT (slice S3; ruling B109): the normal from the waves a pixel can show, and GGX's α the RMS
    // slope of the rest (√σ²), the engine's perceptual roughness √α.
    @if(WATER_SURFACE)
    let level = in.world_position.xyz - normalize(in.world_position.xyz - table.centre.xyz) * in.world_tangent.w;
    @if(WATER_SURFACE)
    let sea = sea_waves(level, in.world_tangent.xyz, in.color.a, water_foot);
    // ★ THE RIVER'S STATIONARY WAVES (R3, ruling B346; [`river_waves`]): on a narrower river's own water its current's waves'
    // slopes join the wind's, and what the pixel cannot show joins the glint's variance.
    @if(WATER_SURFACE)
    let current = river_waves(level, river, water_foot);
    @if(WATER_SURFACE)
    pbr_input.N = normalize(sea.normal - current.xyz);
    // ★ SHELTERED WATER (ruling B348; `vd_client::shelter`): on a narrower river's own water the wind's slopes are the wind it feels
    // (nought in a calm lee or under the onset: the sheet's wind there), with no Cox & Munk intercept — a regression's, never calm
    // water's (`rivers_sources.md` pass 7); the open sea and the lakes keep it.
    @if(WATER_SURFACE)
    let wind_variance = mix(sea.variance, max(sea.variance - COX_MUNK_FLOOR, 0.0), clamp(river.w, 0.0, 1.0));
    @if(WATER_SURFACE)
    pbr_input.material.perceptual_roughness = sqrt(sqrt(wind_variance + current.w));
    // ★ THE WHITECAPS (slice S4, ruling B128): the pixel's share covered by fresh foam diffuses the light at the foam's own
    // reflectance and scatters it at every angle (the foam's surface the roughest), over the water's own colour.
    @if(WATER_SURFACE)
    pbr_input.material.base_color = vec4<f32>(
        mix(pbr_input.material.base_color.rgb, vec3<f32>(FOAM_REFLECTANCE), sea.foam),
        pbr_input.material.base_color.a,
    );
    @if(WATER_SURFACE)
    pbr_input.material.perceptual_roughness = mix(pbr_input.material.perceptual_roughness, 1.0, sea.foam);
    // ★ THE ALPHA CARRIED THE DEPTH, NEVER A COVER (2026-10-20, the owner's pale squares on the far water): the water is
    // opaque, so the mask (kept for the far edge's prepass) never reads the depth. MEASURED before: the mask's 0.5 dropped
    // every water pixel less than half a metre deep, while the deep floor is cut from a 128th of a cell (0.125 m at rung
    // 4) — a delta's flat front 0.2 m under the old lake drew neither its floor nor its water, and the sky showed through.
    @if(WATER_SURFACE)
    pbr_input.material.base_color.a = 1.0;
    // ★ THE COST BENCH: the reads paid, their sum weighed by a uniform held at nought (the picture unchanged).
    let bench = surface_bench(in.world_position.xyz, bench_dp, bench_dq, in.world_normal, u32(fade.surface.x));
    pbr_input.material.base_color = vec4<f32>(
        pbr_input.material.base_color.rgb + bench.rgb * fade.surface.y,
        pbr_input.material.base_color.a,
    );
    // No discard (the far edge is the vertex stage's clip distance): the ground and the sea are opaque.
    // ★ THE SHADING'S DIAGNOSTIC (`VD_TERRAIN_DEBUG=1`, the forward path): what a black piece is, in dim hues the tone map
    // keeps (a bright flag turns white) — a normal that is not a number blue, a paint that is not a number yellow, a black
    // paint white-grey; then the lit colour below. The tests read the bits: Metal compiles with fast math, which folds
    // `x != x` to false.
    @if(TERRAIN_DEBUG)
    let paint = pbr_input.material.base_color.rgb;
    @if(TERRAIN_DEBUG)
    var flag = vec3<f32>(-1.0);
    @if(TERRAIN_DEBUG)
    if not_finite(pbr_input.N) {
        flag = vec3<f32>(0.0, 0.0, 0.4);
    } else if not_finite(paint) {
        flag = vec3<f32>(0.4, 0.4, 0.0);
    } else if dot(paint, vec3<f32>(1.0)) < 1.0e-4 {
        flag = vec3<f32>(0.2, 0.2, 0.2);
    }
    // ★ THE SURROUNDINGS IN THE WATER (B347–B352; B357's form): the reflected ray marched first, the engine's own sky reflection
    // lowered by the hit's weight (its specular occlusion) and the hit added at that weight after the lighting — nothing subtracted.
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE)
    let water_hit = water_reflection(in.world_position.xyz, pbr_input.material.perceptual_roughness);
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE && !WATER_SSR_SUBTRACT && !WATER_SSR_PROBE_NEG)
    pbr_input.specular_occlusion = pbr_input.specular_occlusion * (1.0 - water_hit.weight);
    var out: FragmentOutput;
    // ★ THE ONE GEOMETRY PASS (T3): the surface words go to the engine's G-buffer and its light pass lights them, once a
    // render pixel; the motion is the motion prepass's rule (this frame's unjittered clip place less last frame's).
    @if(PREPASS_PIPELINE)
    out.deferred = deferred_gbuffer_from_pbr_input(pbr_input);
    @if(PREPASS_PIPELINE)
    out.deferred_lighting_pass_id = pbr_input.material.deferred_lighting_pass_id;
    @if(PREPASS_PIPELINE && NORMAL_PREPASS)
    out.normal = vec4<f32>(in.world_normal * 0.5 + vec3<f32>(0.5), 1.0);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let clip_position_t = view.unjittered_clip_from_world * in.world_position;
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let clip_position = clip_position_t.xy / clip_position_t.w;
    // Since Bevy 0.20 `clip_from_world` carries last frame's jitter; the motion reads the unjittered one, as the engine's own
    // prepass does (0.18's `clip_from_world` was unjittered).
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let previous_clip_position_t = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * in.previous_world_position;
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let previous_clip_position = previous_clip_position_t.xy / previous_clip_position_t.w;
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    let motion = (clip_position - previous_clip_position) * vec2<f32>(0.5, -0.5);
    @if(PREPASS_PIPELINE && MOTION_VECTOR_PREPASS)
    out.motion_vector = select(motion, vec2<f32>(MOTION_SENTINEL), fade.sink.w > 0.5);
    @if(!PREPASS_PIPELINE)
    out.color = apply_pbr_lighting(pbr_input);
    @if(!PREPASS_PIPELINE)
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    // ★ THE SURROUNDINGS IN THE WATER (B347–B352, B357): the hit at its weight over the lit water (the engine's sky already lowered).
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE && !WATER_SSR_SUBTRACT && !WATER_SSR_PROBE_NEG)
    out.color = vec4<f32>(out.color.rgb + water_hit.fresnel * water_hit.weight * water_hit.seen, out.color.a);
    // The former form (`VD_WATER_SSR_SUBTRACT=1`, a control): the hit less the estimated sky, added over the fully lit water.
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE && WATER_SSR_SUBTRACT)
    out.color = vec4<f32>(
        out.color.rgb + water_hit.fresnel * water_hit.weight * (water_hit.seen - water_hit.sky),
        out.color.a,
    );
    // ★ THE PROBES (`VD_WATER_SSR_PROBE`): `seen` — the colour the ray reads where it hits (black elsewhere), at the picture's own
    // exposure; `neg` — the former form's sum, each channel under nought flagged at full strength in its own colour over the picture
    // dimmed to a quarter (the water where no channel falls under stays dim).
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE && WATER_SSR_PROBE_SEEN)
    out.color = vec4<f32>(select(vec3<f32>(0.0), water_hit.seen, water_hit.weight > 0.0), 1.0);
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE && WATER_SSR_PROBE_NEG)
    let former = out.color.rgb + water_hit.fresnel * water_hit.weight * (water_hit.seen - water_hit.sky);
    @if(!PREPASS_PIPELINE && WATER_SURFACE && WATER_SSR && DEPTH_PREPASS && !MULTISAMPLED && VIEW_TRANSMISSION_TEXTURE && WATER_SSR_PROBE_NEG)
    out.color = vec4<f32>(
        select(0.25 * max(former, vec3<f32>(0.0)), vec3<f32>(f32(former.r < 0.0), f32(former.g < 0.0), f32(former.b < 0.0)) * 4.0, any(former < vec3<f32>(0.0))),
        1.0,
    );
    // ★ THE SURFACE FROM BELOW (ruling B331's V3c): an eye under the water sees the light passing down through it.
    @if(!PREPASS_PIPELINE && WATER_SURFACE)
    let below = water_from_below(in.world_position.xyz, pbr_input.N, sea.variance);
    @if(!PREPASS_PIPELINE && WATER_SURFACE)
    if below.w > 0.5 {
        out.color = vec4<f32>(below.rgb, 1.0);
    }
    // The lit colour (the forward path), in dim hues the tone map keeps: not a number green (cyan on a piece with no
    // detail map), black red (magenta with no detail map) — so a piece still black after both is blackened past the
    // ground's own pass.
    @if(!PREPASS_PIPELINE && TERRAIN_DEBUG)
    var no_map = 0.4;
    @if(!PREPASS_PIPELINE && TERRAIN_DEBUG && DETAIL_MAP)
    no_map = 0.0;
    @if(!PREPASS_PIPELINE && TERRAIN_DEBUG)
    if flag.x >= 0.0 {
        out.color = vec4<f32>(flag, 1.0);
    } else if not_finite(out.color.rgb) {
        let term = light_term_flag(in.world_position, pbr_input.world_normal);
        // The sky's light, split: lit again at the sea's roughness (the environment's finer mips), and lit again with
        // no diffuse colour (no irradiance) — red: only the roughness clears it; yellow: only the diffuse; blue: either;
        // green: neither.
        var finer = pbr_input;
        finer.material.perceptual_roughness = 0.45;
        var dark = pbr_input;
        dark.material.base_color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        let finer_ok = !not_finite(apply_pbr_lighting(finer).rgb);
        let dark_ok = !not_finite(apply_pbr_lighting(dark).rgb);
        var split = vec3<f32>(0.0, 0.4, 0.0);
        if finer_ok && dark_ok {
            split = vec3<f32>(0.0, 0.0, 0.4);
        } else if finer_ok {
            split = vec3<f32>(0.4, 0.0, 0.0);
        } else if dark_ok {
            split = vec3<f32>(0.4, 0.4, 0.0);
        }
        out.color = select(vec4<f32>(split, 1.0), vec4<f32>(term, 1.0), term.x >= 0.0);
    } else if dot(out.color.rgb, vec3<f32>(1.0)) < 1.0e-6 {
        out.color = vec4<f32>(0.4, 0.0, no_map, 1.0);
    }
    return out;
}

// Whether any of `v` is infinite or not a number, by its bits (an exponent of all ones).
@if(TERRAIN_DEBUG)
fn not_finite(v: vec3<f32>) -> bool {
    let e = bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u);
    return any(e == vec3<u32>(0x7f800000u));
}

// The first term of the sun's light (`bevy_pbr::lighting::directional_light` and its shadow) that is not a number at a
// point, as a dim hue: the geometric normal blue, the light's colour grey, its shadow pink, the air's transmittance red,
// the air under the sphere orange, the sun's visible share yellow, the clouds' column purple; none, −1 (the sky's light).
@if(TERRAIN_DEBUG && !PREPASS_PIPELINE)
fn light_term_flag(p: vec4<f32>, geometric: vec3<f32>) -> vec3<f32> {
    if not_finite(geometric) {
        return vec3<f32>(0.0, 0.0, 0.4);
    }
    let light = debug_views::lights.directional_lights[0];
    if not_finite(light.color.rgb) {
        return vec3<f32>(0.3, 0.3, 0.3);
    }
    let L = light.direction_to_light;
    let view_z = dot(vec4<f32>(
        debug_views::view.view_from_world[0].z,
        debug_views::view.view_from_world[1].z,
        debug_views::view.view_from_world[2].z,
        debug_views::view.view_from_world[3].z,
    ), p);
    if not_finite(vec3<f32>(fetch_directional_shadow(0u, p, geometric, view_z))) {
        return vec3<f32>(0.4, 0.1, 0.25);
    }
    // Since Bevy 0.20 the view binds the air itself, its frame a matrix from the world.
    @if(ATMOSPHERE)
    let atmosphere = debug_views::atmosphere;
    @if(ATMOSPHERE)
    let p_as = (atmosphere.world_to_atmosphere * vec4<f32>(p.xyz, 1.0)).xyz;
    @if(ATMOSPHERE)
    let p_clamped = clamp_to_surface(atmosphere, p_as);
    @if(ATMOSPHERE)
    let r = length(p_clamped);
    @if(ATMOSPHERE)
    let mu = dot(L, normalize(p_clamped));
    @if(ATMOSPHERE)
    let uv = transmittance_lut_r_mu_to_uv(atmosphere, r, mu);
    @if(ATMOSPHERE)
    let t = textureSampleLevel(
        debug_views::atmosphere_transmittance_texture,
        debug_views::atmosphere_transmittance_sampler,
        uv,
        0.0,
    ).rgb;
    @if(ATMOSPHERE)
    if not_finite(t) {
        return vec3<f32>(0.4, 0.0, 0.0);
    }
    @if(ATMOSPHERE)
    if not_finite(below_transmittance(atmosphere, length(p_as), dot(L, normalize(p_as)))) {
        return vec3<f32>(0.4, 0.2, 0.0);
    }
    @if(ATMOSPHERE)
    if not_finite(vec3<f32>(calculate_visible_sun_ratio(atmosphere, r, mu, light.sun_disk_angular_size))) {
        return vec3<f32>(0.4, 0.4, 0.0);
    }
    @if(ATMOSPHERE)
    if dot(L, debug_views::cloud_shadow.sun.xyz) > 0.99999 {
        let column = cloud_shadow_optical_depth(
            debug_views::cloud_shadow,
            debug_views::cloud_shadow_texture,
            debug_views::atmosphere_transmittance_sampler,
            p_as,
            0.0,
        );
        if not_finite(vec3<f32>(column)) {
            return vec3<f32>(0.3, 0.0, 0.4);
        }
    }
    return vec3<f32>(-1.0);
}
