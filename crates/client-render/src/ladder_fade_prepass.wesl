// THE CROSSFADE'S PREPASS (slice 8 step 3): the ground's vertex stage for the shadow map and every
// other prepass — THE SAME GEOMORPH AND SINK as `ladder_fade.wesl`, so the shadows fall from the
// surface the picture shows — and THE SAME FAR EDGE (the vertex stage's clip distance), so past its edge a
// rung casts no shadow either (two coincident casters would fight in the shadow map). The base
// material is alpha-masked so the engine runs this fragment stage in the shadow pass.
//
// MEASURED before the prepass stage: the shadow pass ran the engine's own vertex stage on the
// unmorphed mesh, and at every fade-out edge the unmorphed finer rung stood over the
// morphed surface and shadowed it — 34 dark specks on the hill picture at 950 m, 1.9 km and
// 3.8 km, exactly the three edges inside the shadow's reach.
//
// The distance that drives the morph is read from the render frame's ORIGIN, where the eye stands
// (the floating origin: every chunk is placed against the eye), because this stage also runs in
// the shadow pass, whose view is the light's. The main stages read the same origin, so the three
// agree by construction.

import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::prepass::bindings as prepass_bindings;
import bevy_pbr::prepass::io::FragmentOutput;
import bevy_pbr::render::view_transformations::position_world_to_clip;

// ★ THE FAR EDGE BY THE CLIP DISTANCE (as `ladder_fade.wesl`; the surface design §6.3 item 12): the vertex stage cuts the
// rung past its edge, so no fragment stage of the ground discards.
enable clip_distances;

struct LadderFade {
    // The rung's sink in metres (x), step 5; (z) this material's row of the band table.
    sink: vec4<f32>,
    // The rung's cell in metres (x): a splat's width (D8-8's measurement); (y) a caster's sink.
    splat: vec4<f32>,
    // The ground materials' words and layers (`ladder_fade.wesl`); not read here.
    surface: vec4<f32>,
    layers: vec4<f32>,
    kinds: array<vec4<f32>, 5>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> fade: LadderFade;

// ★ THE REALM'S BAND TABLE (the far-water design §10, slice R1a): every rung's crossfade for this
// realm — one row per rung, (in_lo, sink_end, out_lo, out_hi) metres from the eye, and one row that
// is always passed — which the renderer rewrites in its prepare stage every frame, in step with
// the placements. The material holds only its row (`fade.sink.z`), so a moving horizon rewrites
// this buffer and never a material. `clock` is the arrival ramp's (slice R1c): this frame's clock (x)
// and the ramp's ticks (y); (z) LAST frame's clock and (w) the count of rows (the temporal path's T1).
// `step` is the realm's step from this frame's render space to last frame's (T1, a 3 × 4 matrix by
// rows), and `rows` holds this frame's rows and then LAST frame's, the same count.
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

// THE CENSUS'S DEPTH STEP: a thousandth of the depth (2⁻¹⁰), far above the depth buffer's own
// rounding (a 32-bit float keeps 2⁻²³) and far below any visible shift.
const CENSUS_DEPTH_STEP: f32 = 0.0009765625;

// ★ THE SEA'S WAVES' WORDS (slice S5), step for step with `ladder_fade.wesl`: the spectrum's constants, the directions'
// walk, and a band's profile at a place.
const WAVE_ALPHA: f32 = 0.0081;
const WAVE_BETA: f32 = 1.25;
const WAVE_PEAK: f32 = 0.855;
const WAVE_DIRECTIONS: u32 = 48u;
const WAVE_WALK: u32 = 4u;

fn wave_profile_at(row0: u32, u: f32, samples: u32) -> vec2<f32> {
    let x = fract(u) * f32(samples);
    let i0 = u32(x) & (samples - 1u);
    let r = bitcast<vec4<u32>>(table.rows[row0 + (i0 >> 1u)]);
    let words = select(r.xy, r.zw, (i0 & 1u) != 0u);
    let first = unpack2x16float(words.x);
    let second = unpack2x16float(words.y);
    return vec2<f32>(first.x, second.x) + fract(x) * vec2<f32>(first.y, second.y);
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


// THE MOTION CENSUS'S SENTINEL (T1; `vd_client_harness::motion_census::MOTION_SENTINEL`, the value the
// renderer clears the motion target to): the largest finite half float. Only the census's control
// writes it here.
const MOTION_SENTINEL: f32 = 65504.0;

// This material's row of the table.
fn bands() -> vec4<f32> {
    return table.rows[u32(fade.sink.z)];
}

// This material's row of LAST frame's table (T1): last frame's rows follow this frame's.
fn last_bands() -> vec4<f32> {
    return table.rows[table.clock.w + u32(fade.sink.z)];
}

// ★ THE REALM'S STEP (the temporal path's T1; `vd_client::motion::RealmStep`, step for step): a point
// drawn at `y` this frame stood at `step_point(y)` last frame, and a direction turns by
// `step_turn(v)`.
fn step_point(y: vec3<f32>) -> vec3<f32> {
    return step_turn(y) + vec3<f32>(table.step[0].w, table.step[1].w, table.step[2].w);
}

fn step_turn(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(table.step[0].xyz, v),
        dot(table.step[1].xyz, v),
        dot(table.step[2].xyz, v),
    );
}

// THE TAG's parts (`vd_client::arrival`): the clock of the frame the chunk appeared in, 24 bits (its open quarters over them); the
// flag of a chunk that rises from its stand-in (without it, whole); ★ the own-height stand-in's three
// flags (2026-09-30): the chunk's stand-in stands at its own height (its ramp starts on the coarser
// surface itself), the chunk is drawn as a stand-in (it stands at its own height), and the stand-in is
// covered (its finer ground has all arrived: it sinks over the ramp from its clock).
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

// ★ The tag's age at LAST frame's clock (T1; `vd_client::motion::previous_age`): read SIGNED, so a tag
// newer than last frame's clock reads nought — where the chunk stood. Read wrapping, that age would be
// about 2²⁸ ticks and read one: the vertex would seem to jump.
fn age_last(tag: u32) -> f32 {
    let diff = (table.clock.z - (tag & CLOCK_MASK)) & CLOCK_MASK;
    // The 24-bit difference read signed (`vd_client::motion::previous_age`): eight spare bits over the clock's.
    let age = f32(bitcast<i32>(diff << 8u) >> 8u) / f32(max(table.clock.y, 1u));
    return clamp(age, 0.0, 1.0);
}

// ★ THE ARRIVAL RAMP'S WEIGHT (the far-water design §10, slice R1c; `vd_client::arrival::ramp_weight`,
// step for step): nought in the frame a chunk landed, one half a second later, and one at once for a
// chunk that entered whole (its tag without the ramp's flag).
fn arrival(instance_index: u32) -> f32 {
    let tag = mesh_functions::get_tag(instance_index);
    return select(1.0, age_now(tag), (tag & RAMP_FLAG) != 0u);
}

// ★ THE RAMP'S WEIGHT AT LAST FRAME'S CLOCK (T1; `vd_client::motion::previous_ramp_weight`, step for
// step): a chunk that landed after last frame's clock reads nought, its stand-in's surface.
fn last_arrival(instance_index: u32) -> f32 {
    let tag = mesh_functions::get_tag(instance_index);
    return select(1.0, age_last(tag), (tag & RAMP_FLAG) != 0u);
}

// ★ THE SINK'S WEIGHT (`vd_client::arrival::sink_weight`, step for step): one for a chunk of its own
// ring, nought for a stand-in at its own height, and for a covered stand-in its age over the ramp — at
// this frame's clock, and at last frame's (`vd_client::motion::previous_sink_weight`).
fn sink_weight_of(tag: u32, age: f32) -> f32 {
    let covered = select(0.0, age, (tag & COVERED_FLAG) != 0u);
    return select(1.0, covered, (tag & STAND_IN_FLAG) != 0u);
}

// ★ THE OPEN QUARTERS (`vd_client::arrival::QUARTERS_SHIFT`, the speed work 2026-10-22): a set bit `qx + 2·qy` says the finer
// ground over that quarter of the chunk is not built yet, and the chunk's vertices there stand at their own height.
const QUARTERS_SHIFT: u32 = 24u;

// Whether `quarter` of the tag's chunk is open; quarter four (a mesh that carries none) never is.
fn quarter_open(tag: u32, quarter: u32) -> bool {
    return (quarter < 4u) && (((tag >> (QUARTERS_SHIFT + quarter)) & 1u) != 0u);
}

// ★ THE SINK'S WEIGHT OF A VERTEX over its quarter (`vd_client::arrival::sink_weight_at`, `vd_client::motion::
// previous_sink_weight_at`): nought over an open quarter, else the tag's own at that age.
fn sink_weight_at(tag: u32, age: f32, quarter: u32) -> f32 {
    return select(sink_weight_of(tag, age), 0.0, quarter_open(tag, quarter));
}

// ★ THE SHARE OF THE STAND-IN'S SINK a ramp starts under (`vd_client::arrival::start_sink_share`):
// nought when the stand-in stands at its own height.
fn start_share(tag: u32) -> f32 {
    return select(1.0, 0.0, (tag & OWN_HEIGHT_FLAG) != 0u);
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
    // THE SPLAT CORNER (D8-8's measurement): which corner of the camera-facing square this copy
    // of the vertex is.
    @if(SPLAT)
    @location(10) corner: vec2<f32>,
    // ★ THE SEA'S WORDS AND ITS WIND (slice S5; `ladder_fade.wesl`'s): the depth at the point (x) and at its morph target
    // (y), and the wind over the point in the planet's frame — the waves' motion reads them as the picture's stage does.
    @if(SEA_HEIGHT)
    @location(14) water: vec4<f32>,
    @if(SEA_HEIGHT)
    @location(15) wind: vec3<f32>,
}

// ★ THE STAGE'S OUTPUT: the engine's prepass output (`bevy_pbr`'s `prepass_io.wgsl`, the same
// locations) with its previous place cut to the smallest EXACT one (the temporal path's §5.2): last
// frame's clip x, y and w, three numbers in place of the engine's four-number world place. The clip
// place is linear in the world place, so it interpolates across the triangle as the world place does,
// and the fragment divides by w; without w the motion would bend across a large triangle, and the
// depth is not needed. The motion's output goes through memory for every drawn vertex, and the
// vertices do not shrink with the render scale, so each number counts.
struct FadeOutput {
    @builtin(position) position: vec4<f32>,
    // The far edge: the band's far edge less the vertex's distance from the eye (cut where negative).
    @builtin(clip_distances) far_edge: array<f32, 1>,
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    @location(2) world_normal: vec3<f32>,
    @location(4) world_position: vec4<f32>,
    @if(MOTION_VECTOR_PREPASS)
    @location(5) previous_clip: vec3<f32>,
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    @location(6) unclipped_depth: f32,
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    @location(7) @interpolate(flat) instance_index: u32,
}

// The fragment stage's input: the vertex output without the clip distance (a vertex-only word).
struct FadeInput {
    @builtin(position) position: vec4<f32>,
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    @location(2) world_normal: vec3<f32>,
    @location(4) world_position: vec4<f32>,
    @if(MOTION_VECTOR_PREPASS)
    @location(5) previous_clip: vec3<f32>,
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    @location(6) unclipped_depth: f32,
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    // naga 30 (Bevy 0.20) asks the integer output's flat interpolation explicitly, as WGSL states it.
    @location(7) @interpolate(flat) instance_index: u32,
}

fn whole(d: f32) -> f32 {
    return whole_in(bands(), d);
}

fn risen(d: f32) -> f32 {
    return risen_in(bands(), d);
}

// The wholeness and the rise under a given band row (this frame's or last frame's).
fn whole_in(b: vec4<f32>, d: f32) -> f32 {
    return clamp((b.w - d) / (b.w - b.z), 0.0, 1.0);
}

fn risen_in(b: vec4<f32>, d: f32) -> f32 {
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

// The vertex's quarter (`qx + 2·qy`), or four (never open) for a mesh that carries none.
fn vertex_quarter(vertex: FadeVertex) -> u32 {
    @if(QUARTERS)
    return u32(vertex.quarter.x > 0.5) + 2u * u32(vertex.quarter.y > 0.5);
    @if(!QUARTERS)
    return 4u;
}

@vertex
fn vertex(vertex: FadeVertex) -> FadeOutput {
    var out: FadeOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let own = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(vertex.position, 1.0));
    let d = length(own.xyz);
    // The vertex's radial — ★ its own place less the body's centre in this frame's render space (ruling B89: the realm's
    // band table carries the centre, rewritten every frame, so no vertex carries a radial and no material is rewritten
    // as the eye moves) — its target along it, and its sink along it: the morph in world space (step 5: one metre per
    // vertex, the sink one number per rung).
    let radial = normalize(own.xyz - table.centre.xyz);
    // THE LIGHT CASTER (the shadow ladder): the caster skips the morph and stands under the drawn
    // ground by the caster's own sink (the two rungs' bound), so the fine ground never shades
    // itself against a coarse surface that stands above it. MEASURED alone (round five): the work
    // per vertex is not the shadow's cost; the caster count is, which the ladder's coarse casters
    // cut. THE CASTER'S CROSSFADE: the bands here are the DRAWN rung's (the rung this caster casts
    // for), so the sink scales with that rung's wholeness — full where the finer chunk stands whole,
    // zero at the band's end where it has morphed onto this surface and the caster gives way to the
    // drawn chunk casting itself, unsunk: the shadow's edge moves with the crossfade, never at it.
    @if(LIGHT_CASTER)
    let morphed = own.xyz - radial * fade.splat.y * whole(d);
    // A caster enters whole (slice R1c): the shadow ladder's own chunks carry no ramp.
    @if(LIGHT_CASTER)
    let ramp = 1.0;
    @if(!LIGHT_CASTER)
    let coarser = own.xyz + radial * vertex.morph_m;
    @if(!LIGHT_CASTER)
    let sink = radial * fade.sink.x;
    // ★ THE ARRIVAL RAMP (slice R1c) and THE OWN-HEIGHT STAND-IN: the same start and rise and the same
    // sink's weight as the picture's vertex stage, so a late chunk's shadow rises with it.
    @if(!LIGHT_CASTER)
    let tag = mesh_functions::get_tag(vertex.instance_index);
    @if(!LIGHT_CASTER)
    let ramp = arrival(vertex.instance_index);
    @if(!LIGHT_CASTER)
    let morphed = mix(
        coarser - radial * fade.sink.y * whole(d) * start_share(tag),
        mix(coarser, own.xyz, whole(d)) - sink * (1.0 - risen(d)) * sink_weight_at(tag, age_now(tag), vertex_quarter(vertex)),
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
    // ★ THE WAVES' MOTION (slice S5; `ladder_fade.wesl`'s, step for step): the depth by the same blend as the shape, the
    // wind turned into render space, and the moved place — drawn and read for the motion.
    @if(SEA_HEIGHT)
    let depth = mix(vertex.water.y, vertex.water.x, whole(d) * ramp);
    @if(SEA_HEIGHT)
    let wind = (world_from_local * vec4<f32>(vertex.wind, 0.0)).xyz;
    @if(SEA_HEIGHT)
    let wave_motion = sea_motion(own.xyz, wind, depth, d);
    @if(SEA_HEIGHT)
    out.position = position_world_to_clip(out.world_position.xyz + wave_motion.now);
    @if(SEA_HEIGHT)
    out.world_position = vec4<f32>(out.world_position.xyz + wave_motion.now, 1.0);
    // THE PICTURE CENSUS'S CONTROL (the temporal path's T0; `TerrainConfig::census_control_rung`): the
    // control rung stands one depth step nearer here than in the main pass (reverse depth: nearer is
    // larger), so the main pass's depth test leaves its pixels unwritten and the census must count
    // them. `fade.sink.w` is nought on every other rung, so this multiplies by one.
    out.position.z = out.position.z * (1.0 + fade.sink.w * CENSUS_DEPTH_STEP);
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.unclipped_depth = out.position.z;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.position.z = min(out.position.z, 1.0);
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS && OCT_NORMAL)
    let own_normal = oct_decode(vertex.oct_normal);
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS && !OCT_NORMAL)
    let own_normal = vertex.normal;
    // THE SHADE HANDS OVER WITH THE SHAPE (item 20): the same blend as the position's.
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    let local_normal = normalize(mix(oct_decode(vertex.morph_normal), own_normal, whole(d) * ramp));
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    out.world_normal = mesh_functions::mesh_normal_local_to_world(local_normal, vertex.instance_index);
    // ★ THE PREVIOUS PLACE (the temporal path's T1; `vd_client::motion::previous_placed`, step for
    // step): the vertex's own place and its radial carried into last frame's render space by its
    // realm's step, and placed there by the same rule as `morphed` above, on LAST frame's band row
    // and ramp weight. The eye stands at the origin in both frames, so the distance is the carried
    // place's length. The engine's previous transform is not read: a chunk spawned this frame has
    // none (the engine reads its place now, a still pixel under a moving eye), and a chunk's own
    // morph and ramp move it inside the realm, which no transform carries.
    // ★ THE DESIGN'S CONTROL 1 (T1, `VD_MOTION_CONTROL=engine`): TODAY'S FORMULA — last frame's
    // placement from the engine's previous transform, moved by THIS frame's displacement. The motion
    // truth gate must FAIL it on the rows of chunks spawned in the frame, which hold no previous
    // transform in the engine. A measurement's switch; never the picture's path.
    @if(MOTION_VECTOR_PREPASS && MOTION_CONTROL_ENGINE)
    let previous_from_local = mesh_functions::get_previous_world_from_local(vertex.instance_index);
    @if(MOTION_VECTOR_PREPASS && MOTION_CONTROL_ENGINE)
    let previous_own = mesh_functions::mesh_position_local_to_world(previous_from_local, vec4<f32>(vertex.position, 1.0));
    @if(MOTION_VECTOR_PREPASS && MOTION_CONTROL_ENGINE)
    let last_world = previous_own.xyz + (out.world_position.xyz - own.xyz);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE)
    let last_own = step_point(own.xyz);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE)
    let last_radial = step_turn(radial);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE)
    let last_d = length(last_own);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE)
    let last_b = last_bands();
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && LIGHT_CASTER)
    let last_placed = last_own - last_radial * fade.splat.y * whole_in(last_b, last_d);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !LIGHT_CASTER)
    let last_coarser = last_own + last_radial * vertex.morph_m;
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !LIGHT_CASTER)
    let last_tag = mesh_functions::get_tag(vertex.instance_index);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !LIGHT_CASTER)
    let last_placed = mix(
        last_coarser - last_radial * fade.sink.y * whole_in(last_b, last_d) * start_share(last_tag),
        mix(last_coarser, last_own, whole_in(last_b, last_d))
            - last_radial * fade.sink.x * (1.0 - risen_in(last_b, last_d))
                * sink_weight_at(last_tag, age_last(last_tag), vertex_quarter(vertex)),
        last_arrival(vertex.instance_index),
    );
    // The splat's corner: last frame's square faced last frame's eye, so its offset is the corner
    // spread in last frame's view space and turned back into the world (a rigid view: the inverse
    // of its turn is its transpose).
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && SPLAT)
    let last_view = prepass_bindings::previous_view_uniforms.view_from_world;
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && SPLAT)
    let last_turn = mat3x3<f32>(last_view[0].xyz, last_view[1].xyz, last_view[2].xyz);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && SPLAT)
    let last_corner = transpose(last_turn) * vec3<f32>(vertex.corner * fade.splat.x, 0.0);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && SPLAT)
    let last_world = last_placed + last_corner;
    // The waves' motion at the frame before's second, at the same particle, turned into last frame's render space.
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !SPLAT && SEA_HEIGHT)
    let last_world = last_placed + step_turn(wave_motion.last);
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !SPLAT && !SEA_HEIGHT)
    let last_world = last_placed;
    // Since Bevy 0.20 `clip_from_world` carries last frame's jitter; the motion reads the unjittered one, as the engine's own
    // prepass does (0.18's `clip_from_world` was unjittered).
    @if(MOTION_VECTOR_PREPASS)
    let last_clip = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(last_world, 1.0);
    @if(MOTION_VECTOR_PREPASS)
    out.previous_clip = last_clip.xyw;
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex.instance_index;
    out.far_edge[0] = bands().w - length(out.world_position.xyz);
    return out;
}

// EVERY PREPASS'S FRAGMENT STAGE: with a target (a normal, a motion vector, an emulated depth) the stage returns it; with
// none — the shadow map, depth only — it returns nothing, as the engine's own alpha-mask prepass does. The far edge is
// the vertex stage's clip distance.
@if(PREPASS_FRAGMENT)
@fragment
fn fragment(in: FadeInput) -> FragmentOutput {
    var out: FragmentOutput;
    @if(NORMAL_PREPASS)
    out.normal = vec4<f32>(in.world_normal * 0.5 + vec3<f32>(0.5), 1.0);
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.frag_depth = in.unclipped_depth;
    // ★ THE MOTION (T1): the engine's own rule, step for step (`bevy_pbr`'s `prepass.wgsl`): this
    // frame's unjittered clip place less last frame's clip place (carried from the vertex stage as
    // x, y and w), in the texture's half units with its V downward.
    @if(MOTION_VECTOR_PREPASS)
    let clip_position_t = view.unjittered_clip_from_world * in.world_position;
    @if(MOTION_VECTOR_PREPASS)
    let clip_position = clip_position_t.xy / clip_position_t.w;
    @if(MOTION_VECTOR_PREPASS)
    let previous_clip_position = in.previous_clip.xy / in.previous_clip.z;
    @if(MOTION_VECTOR_PREPASS)
    let motion = (clip_position - previous_clip_position) * vec2<f32>(0.5, -0.5);
    // THE MOTION CENSUS'S CONTROL (T1): the census's control rung writes the sentinel as its motion,
    // so the motion census must count its pixels as uncovered. `fade.sink.w` is nought on every
    // other rung, and the select keeps their motion exactly.
    @if(MOTION_VECTOR_PREPASS)
    out.motion_vector = select(motion, vec2<f32>(MOTION_SENTINEL), fade.sink.w > 0.5);
    return out;
}
@if(!PREPASS_FRAGMENT)
@fragment
fn fragment(in: FadeInput) {
}
