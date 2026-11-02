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
import bevy_pbr::render::pbr_functions::alpha_discard;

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
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::atmosphere::functions::{calculate_visible_sun_ratio, clamp_to_surface, below_transmittance};
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::atmosphere::cloud_shadow::cloud_shadow_optical_depth;
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::atmosphere::bruneton_functions::transmittance_lut_r_mu_to_uv;
@if(!PREPASS_PIPELINE && TERRAIN_DEBUG) import bevy_pbr::render::shadows::fetch_directional_shadow;

struct LadderFade {
    // The rung's sink in metres (x), step 5; (z) this material's row of the band table.
    sink: vec4<f32>,
    // The rung's cell in metres (x): a splat's width (D8-8's measurement); (y) a caster's sink.
    splat: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> fade: LadderFade;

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
// The extractor's quanta a cell (`vd_terrain::VERTEX_QUANTUM`): a vertex's place is its quanta past the halo's first
// column.
const DETAIL_QUANTUM: f32 = 256.0;
// ★ THE SOIL'S CRITICAL SLOPE (`vd_terrain::surface::SOIL_CRITICAL_SLOPE`): the soil's share is `1 − (S/S_c)²` with
// `S = tan θ`, the rock the rest — the law the vertices' rock reads (`vd_client::surface::vertex_rock`), read here per
// pixel from the map's normal.
const SOIL_CRITICAL_SLOPE: f32 = 1.25;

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
}

// ★ THE WATER'S OWN OPTICS (ruling B109), at the sRGB primaries' dominant wavelengths 612, 549 and 464 nm: pure water's
// absorption (Pope & Fry 1997), per metre, and its backscattering, half of Morel's (1974) b_w = 0.00288 (λ/500)^-4.32.
const WATER_ABSORB: vec3<f32> = vec3<f32>(0.2644, 0.0565, 0.0101);
const WATER_BACKSCATTER: vec3<f32> = vec3<f32>(0.000601, 0.000962, 0.001989);
// Water's refractive index: the sun's ray bends into the water by Snell's law.
const WATER_INDEX: f32 = 1.333;
// Austin (1974): the surface passes (1 - 0.043) / n² of the light that rises to it under the water up into the air.
const WATER_UP: f32 = 0.5386;
// Morel & Prieur (1977): deep water's irradiance reflectance under its surface, R∞ = 0.33 · b_b / a.
const WATER_DEEP_SHARE: f32 = 0.33;

// ★ THE PAINT TABLE (ruling B75 item 4): each cover's albedo, linear — a first table; the art has its own step.
const ROCK_ALBEDO: vec3<f32> = vec3<f32>(0.30, 0.29, 0.27);
const SOIL_ALBEDO: vec3<f32> = vec3<f32>(0.17, 0.12, 0.08);
const SNOW_ALBEDO: vec3<f32> = vec3<f32>(0.85, 0.87, 0.90);

// ★ OVER THE SNOW LINE (ruling B75 item 4): the realm's line rides the band table's last row (`table.rows[2·count]`,
// `vd_terrain::surface::SnowLine`): its height over the ladder radius at a latitude's sine `s` is
// `x + y·s² + z·|s|`, and `w` is one where the realm draws snow at all. One over the line, nought under it.
fn snow_over(height_m: f32, sin_lat: f32) -> f32 {
    let line = table.rows[2u * table.clock.w];
    let at = line.x + line.y * sin_lat * sin_lat + line.z * abs(sin_lat);
    return select(0.0, 1.0, (line.w > 0.5) && (height_m >= at));
}

// How whole the rung is at a distance: one below its fade-out band, zero past it.
fn whole(d: f32) -> f32 {
    let b = bands();
    return clamp((b.w - d) / (b.w - b.z), 0.0, 1.0);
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
    let base = 2u * table.clock.w + 2u;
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
    let base = 2u * table.clock.w + 2u;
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

// Deep water's own colour (the medium's law with no floor showing, as the sheet draws it far from a shore): what a
// narrower river's share paints.
fn water_body() -> vec3<f32> {
    return WATER_UP * WATER_DEEP_SHARE * WATER_BACKSCATTER / WATER_ABSORB;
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
}

fn detail_shade(in: VertexOutput) -> DetailShade {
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
    @if(DETAIL_MAP)
    let fine_uv = (corner * DETAIL_FINE_TEXELS + 2.0 * place.xy + 3.0) / (rows * DETAIL_FINE_TEXELS);
    @if(DETAIL_MAP)
    let own_uv = (corner * DETAIL_OWN_TEXELS + place.xy + 1.5) / (rows * DETAIL_OWN_TEXELS);
    @if(DETAIL_MAP)
    let fine = textureSampleLevel(detail_fine, detail_sampler, fine_uv, page, 0.0);
    @if(DETAIL_MAP)
    let own = textureSampleLevel(detail_own, detail_sampler, own_uv, page, 0.0);
    @if(DETAIL_MAP)
    let w = whole(length(in.world_position.xyz)) * arrival(in.instance_index);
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
    let rock = 1.0 - clamp(1.0 - tan2 / (SOIL_CRITICAL_SLOPE * SOIL_CRITICAL_SLOPE), 0.0, 1.0);
    @if(DETAIL_MAP)
    let snow = (1.0 - rock) * place.w;
    @if(DETAIL_MAP)
    let ground = ROCK_ALBEDO * rock + SNOW_ALBEDO * snow + SOIL_ALBEDO * (1.0 - rock - snow);
    @if(DETAIL_MAP)
    return DetailShade(n, mix(ground, water_body(), texel.w));
    @if(!DETAIL_MAP)
    return DetailShade(in.world_normal, vec3<f32>(0.0));
}

// The vertex's quarter (`qx + 2·qy`), or four (never open) for a mesh that carries none.
fn vertex_quarter(vertex: FadeVertex) -> u32 {
    @if(QUARTERS)
    return u32(vertex.quarter.x > 0.5) + 2u * u32(vertex.quarter.y > 0.5);
    @if(!QUARTERS)
    return 4u;
}

@vertex
fn vertex(vertex: FadeVertex) -> VertexOutput {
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
        mix(coarser, own.xyz, whole(d)) - sink * (1.0 - risen(d)) * sink_weight_at(tag, vertex_quarter(vertex)),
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
    // ★ THE SURFACE HANDS OVER WITH THE SHAPE (ruling B75 item 4): the rock by the same blend as the shade, the height
    // by the same blend as the position, and the snow over the realm's line at that height — on the latitude's sine,
    // the radial's part along the body's spin axis (`vd_terrain::surface::POLE_AXIS`, carried by the band table). The
    // soil is the rest.
    @if(GROUND_SURFACE)
    let w = whole(d) * ramp;
    @if(GROUND_SURFACE)
    let rock = mix(vertex.surface.y, vertex.surface.x, w);
    @if(GROUND_SURFACE)
    let over_line = snow_over(vertex.height_m + vertex.morph_m * (1.0 - w), dot(radial, table.pole.xyz));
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
    out.color = vec4<f32>(mix(ground, water_body(), river), 1.0);
    // ★ THE WATER'S COLOUR BY THE MEDIUM'S LAW (ruling B109): the floor's paint (above) seen through the water's depth —
    // the irradiance reflectance under the surface of water `H` deep over a floor of albedo `A` (Maritorena, Morel &
    // Gentili 1994), `R = R∞ (1 − e^(−2KH)) + A e^(−2KH)`, with the diffuse attenuation `K = (a + b_b) / μ` along the sun's
    // ray bent into the water, then passed up through the surface (Austin's factor). The depth hands over with the
    // shape, as the paint does; the alpha carries the slope variance to the fragment stage.
    @if(WATER_SURFACE)
    let depth = mix(vertex.water.y, vertex.water.x, w);
    // The sun's row (the band table's last, after the snow's): the direction to it, and one where a sun shines.
    @if(WATER_SURFACE)
    let sun = table.rows[2u * table.clock.w + 1u];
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
    let last_placed = mix(
        last_coarser - last_radial * fade.sink.y * whole_in(last_b, last_d) * start_share(tag),
        mix(last_coarser, last_own, whole_in(last_b, last_d))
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
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex.instance_index;
    return out;
}

// THE FAR EDGE: the rung ends where it has become the coarser one. The distance is the morphed
// fragment's own; the vertex stage read the unmorphed vertex's. The two differ by the morph's
// displacement, so the fringe ends a little before the surfaces coincide — harmless, because the
// coarser rung is never discarded on its near side and stands there.
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    // The pixel's footprint on the sea, metres (before any discard: a derivative wants every pixel of its quad).
    @if(WATER_SURFACE)
    let water_foot = max(length(dpdx(in.world_position.xyz)), length(dpdy(in.world_position.xyz)));
    if length(in.world_position.xyz) >= bands().w {
        discard;
    }
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    // ★ THE PAINT IS THE COLOUR (ruling B75 item 4): the engine multiplied it by the material's own colour, which stays
    // the look of a mesh with no surface.
    @if(GROUND_SURFACE && !DETAIL_MAP)
    pbr_input.material.base_color = vec4<f32>(in.color.rgb, 1.0);
    // ★ THE DETAIL MAP SHADES AND PAINTS (ruling B124); the geometric normal stays the mesh's, for the shadow's bias.
    @if(DETAIL_MAP)
    let detail = detail_shade(in);
    @if(DETAIL_MAP)
    pbr_input.N = detail.normal;
    @if(DETAIL_MAP)
    pbr_input.material.base_color = vec4<f32>(detail.paint, 1.0);
    // ★ THE WAVES AND THE GLINT (slice S3; ruling B109): the normal from the waves a pixel can show, and GGX's α the RMS
    // slope of the rest (√σ²), the engine's perceptual roughness √α.
    @if(WATER_SURFACE)
    let level = in.world_position.xyz - normalize(in.world_position.xyz - table.centre.xyz) * in.world_tangent.w;
    @if(WATER_SURFACE)
    let sea = sea_waves(level, in.world_tangent.xyz, in.color.a, water_foot);
    @if(WATER_SURFACE)
    pbr_input.N = sea.normal;
    @if(WATER_SURFACE)
    pbr_input.material.perceptual_roughness = sqrt(sqrt(sea.variance));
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
    // Since Bevy 0.20 the discard reads the material's flags and cutoff (the engine's own `pbr.wesl`, step for step).
    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color,
    );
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
