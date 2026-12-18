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
    kinds: array<vec4<f32>, 8>,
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

// ★★ THE RELIEF'S DEPENDENCIES — BEGIN (each line `ladder_fade.wesl`'s own: `detail.rs`' test)
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var detail_fine: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var detail_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var ground_colour: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var ground_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(109) var<storage, read> ground_lattice: array<vec4<u32>>;
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var material_a: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(125) var material_g: texture_2d_array<f32>;
// The fine plants word's texels a slot side (`vd_client::detail::OWN_TEXELS`).
const FINE_PLANTS_TEXELS: f32 = 64.0;
@group(constants::MATERIAL_BIND_GROUP) @binding(111) var material_b: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(112) var material_c: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(115) var structure_h: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(116) var structure_k: texture_2d_array<u32>;
// ★ THE ROCK BEDS' SLOTS (B220 step three; `vd_client::substance::pack`'s fourth word): the relief lifts the bed's rock.
@group(constants::MATERIAL_BIND_GROUP) @binding(114) var material_d: texture_2d_array<f32>;
const HEX_SCALE: f32 = 3.4641016;
const HEX_SHARPNESS: f32 = 7.0;
const TAP_FLOOR: f32 = 0.01;
const PLANE_BAND: f32 = 0.05;
const SHARE_FLOOR: f32 = 0.0039;
const DETAIL_SLOTS_ROW: u32 = 8u;
const DETAIL_FINE_TEXELS: f32 = 128.0;
const MATERIAL_TEXELS: f32 = 18.0;
const MATERIAL_STEP: f32 = 3.875;
const KIND_ROCK_FACE: u32 = 5u;
const KIND_SOIL: u32 = 7u;
const SOIL_CRITICAL_SLOPE: f32 = 1.25;
const ROCK_ALBEDO: vec3<f32> = vec3<f32>(0.198, 0.171, 0.142);
const SOIL_ALBEDO: vec3<f32> = vec3<f32>(0.225, 0.138, 0.075);
const MATERIAL_KIND_VEC4S: u32 = 10u;
const CURVE_VEC4S: u32 = 7u;
const RELIEF_VEC4S: u32 = 8u;
// A layer's heights' distribution after every layer's relief (`detail::CDF_VEC4S`; ruling B217): 65 shares a mip, 13 mips.
const CDF_VEC4S: u32 = 212u;
const CDF_POINTS: u32 = 65u;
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
fn pick3(v: vec3<f32>, i: u32) -> f32 {
    return select(select(v.z, v.y, i == 1u), v.x, i == 0u);
}
fn to_plane(p: vec3<f32>, a: u32) -> vec3<f32> {
    return select(select(p, vec3<f32>(p.x, p.z, p.y), a == 1u), vec3<f32>(p.y, p.z, p.x), a == 0u);
}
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
fn bench_plane(p: vec3<f32>, a: u32) -> vec2<f32> {
    return select(select(p.xy, p.xz, a == 1u), p.yz, a == 0u);
}
fn curve_word(base: u32, k: u32) -> f32 {
    let v = ground_lattice[base + k / 4u];
    return bitcast<f32>(v[k % 4u]);
}
fn relief_word(layer: u32, k: u32) -> f32 {
    let layers = u32(fade.layers.x);
    return curve_word((2u + CURVE_VEC4S) * layers + layer * RELIEF_VEC4S, k);
}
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
    return vec3<f32>(g.r / max(held, 1.0e-4), bare, held);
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
fn layer_law(layer: i32, fallback: vec3<f32>) -> vec3<f32> {
    return select(fallback, bitcast<vec3<f32>>(ground_lattice[u32(max(layer, 0))].xyz), layer >= 0);
}
fn kind_layer(kind: u32) -> i32 {
    let k = min(kind, 4u * MATERIAL_KIND_VEC4S - 1u);
    return i32(fade.kinds[k >> 2u][k & 3u]);
}
struct TangentMap {
    m: mat2x2<f32>,
    t: vec3<f32>,
    b: vec3<f32>,
}
struct KindPair {
    k1: i32,
    k2: i32,
    split: f32,
}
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
// ★ A SLOT'S LATTICE WORDS for a layer and a plane (`detail::DetailAtlas::block_offset`): after the header's thirteen `vec4`s a
// layer (two of means and shown mips, the curves, the relief), three planes a layer a slot. ★ MEASURED 2026-11-04: the
// header grew (B183's curves, R2's relief) while this read stayed at two `vec4`s a layer, so every tap read other words —
// the walker's texture differed from one login to the next and seams stood at the pieces' borders.
fn lattice_block(slot: u32, layer: u32, plane: u32) -> u32 {
    let layers = u32(fade.layers.x);
    return (2u + CURVE_VEC4S + RELIEF_VEC4S + CDF_VEC4S) * layers + (slot * layers + layer) * 3u + plane;
}

// ★★ THE RELIEF'S DEPENDENCIES — END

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

// The bench's switch 16384 (`VD_SURFACE_PARTS_OFF`): the relief's nodes leave this stage alone, four seconds out and four in
// by the band table's clock, rung 0's sink kept (so nothing stands over the relief's dips) — under the deferred path this
// stage draws the shadow map only, so a pair inside one login shows the relief's cast shadow apart from its shade. With
// switch 1024 it leaves the picture too. MEASURED with the sink dropped too: the plain ground shaded the dips (a dark speckle).
fn relief_cast_blinked() -> bool {
    return relief_blinked() || ((u32(fade.surface.z) & 16384u) != 0u && ((table.clock.x >> 12u) & 1u) == 1u);
}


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

// ★ A REBUILT PIECE (the rungs' blending in time, 2026-12-12; `vd_client::arrival::REBUILT_FLAG`, `ladder_fade.wesl`'s): its
// weight at an age — the age for a rebuilt tag (the covered flag without the stand-in's), one for every other.
fn rebuilt_at(tag: u32, age: f32) -> f32 {
    return select(1.0, age, (tag & (COVERED_FLAG | STAND_IN_FLAG)) == COVERED_FLAG);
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

// ★ THE OLD BUILD'S OFFSET of a rebuilt piece's vertex (`ladder_fade.wesl`'s, step for step).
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

// ★ THE RELIEF'S VERTEX IN THE PREPASS (R2): the shadow pass and the camera's prepass place a node's grid point as the
// picture does (`relief_node_point`, the CPU's pixel, never the sun's view), so the relief casts the shadow of the surface
// it draws.
@if(RELIEF)
@vertex
fn vertex(vertex: FadeVertex) -> FadeOutput {
    var out: FadeOutput;
    let p = relief_node_point(vertex.instance_index, vertex.position);
    let world_from_local = mesh_functions::get_world_from_local(vertex.instance_index);
    let lying = (world_from_local * vec4<f32>(p.local, 1.0)).xyz;
    // ★ The drifted snow's rise (B407), along the point's radial.
    let world = lying + normalize(lying - table.centre.xyz) * ground_drift(lying);
    out.world_position = vec4<f32>(world, 1.0);
    out.position = position_world_to_clip(world);
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.unclipped_depth = out.position.z;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.position.z = min(out.position.z, 1.0);
    @if(NORMAL_PREPASS_OR_DEFERRED_PREPASS)
    out.world_normal = mesh_functions::mesh_normal_local_to_world(p.normal, vertex.instance_index);
    @if(MOTION_VECTOR_PREPASS)
    let last_clip = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world * vec4<f32>(step_point(world), 1.0);
    @if(MOTION_VECTOR_PREPASS)
    out.previous_clip = last_clip.xyw;
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex.instance_index;
    out.far_edge[0] = select(relief[0].z - length(world), -1.0, relief_cast_blinked() || p.cut);
    return out;
}

@if(!RELIEF)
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
    // ★ A REBUILT PIECE'S OWN PLACE (`ladder_fade.wesl`'s, step for step): its shadow and its depth rise with it.
    @if(!LIGHT_CASTER)
    let previous_m = vertex_previous_m(vertex);
    @if(!LIGHT_CASTER)
    let own_place = own.xyz + radial * previous_m * (1.0 - rebuilt_at(tag, age_now(tag)));
    @if(!LIGHT_CASTER)
    let morphed = mix(
        coarser - radial * fade.sink.y * whole(d) * start_share(tag),
        mix(coarser, own_place, whole(d)) - sink * (1.0 - risen(d)) * sink_weight_at(tag, age_now(tag), vertex_quarter(vertex)),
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
    // ★ RUNG 0 GIVES WAY UNDER THE RELIEF (`ladder_fade.wesl`'s, step for step: along the drawn normal, by the deepest hollow,
    // whole inside half the drawn reach): the shadow map and the forward path's prepass stand on the ground the picture
    // draws. MEASURED before (2026-11-04): this stage drew rung 0 unsunk, so in the shadow map it stood over the relief's
    // dips and shaded them.
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER && OCT_NORMAL)
    let give_own = oct_decode(vertex.oct_normal);
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER && !OCT_NORMAL)
    let give_own = vertex.normal;
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER)
    let give_normal = mesh_functions::mesh_normal_local_to_world(
        normalize(mix(oct_decode(vertex.morph_normal), give_own, whole(d) * ramp)),
        vertex.instance_index,
    );
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER)
    let relief_head = relief[0];
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER)
    let give = select(0.0, relief_head.y * clamp(2.0 * (1.0 - d / max(relief_head.z, 1.0e-3)), 0.0, 1.0),
                      fade.splat.x == 1.0 && relief_head.z > 0.0 && !relief_blinked());
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER)
    out.world_position = vec4<f32>(out.world_position.xyz - give_normal * give, 1.0);
    @if(GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER)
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
    // ★ THE SNOW'S DRIFTS (ruling B407; `ladder_fade.wesl`'s, step for step): the ground raised by the drifted snow.
    let drift_up = ground_drift(out.world_position.xyz);
    out.world_position = vec4<f32>(out.world_position.xyz + radial * drift_up, 1.0);
    out.position = select(out.position, position_world_to_clip(out.world_position.xyz), drift_up != 0.0);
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
    let last_own_place = last_own + last_radial * previous_m * (1.0 - rebuilt_at(last_tag, age_last(last_tag)));
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !LIGHT_CASTER)
    let last_placed = mix(
        last_coarser - last_radial * fade.sink.y * whole_in(last_b, last_d) * start_share(last_tag),
        mix(last_coarser, last_own_place, whole_in(last_b, last_d))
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
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !SPLAT && !SEA_HEIGHT && (!GROUND_SURFACE || !DETAIL_MAP || LIGHT_CASTER))
    let last_world = last_placed;
    // Rung 0's sink in last frame too (`ladder_fade.wesl`'s: without it the history is read a sink away).
    @if(MOTION_VECTOR_PREPASS && !MOTION_CONTROL_ENGINE && !SEA_HEIGHT && GROUND_SURFACE && DETAIL_MAP && !SPLAT && !LIGHT_CASTER)
    let last_world = last_placed - step_turn(give_normal * give);
    // Since Bevy 0.20 `clip_from_world` carries last frame's jitter; the motion reads the unjittered one, as the engine's own
    // prepass does (0.18's `clip_from_world` was unjittered).
    @if(MOTION_VECTOR_PREPASS)
    let last_clip = prepass_bindings::previous_view_uniforms.unjittered_clip_from_world
        * vec4<f32>(last_world + step_turn(radial * drift_up), 1.0);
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
