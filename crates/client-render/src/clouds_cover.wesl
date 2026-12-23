// ★ THE COVERAGE THAT DRAWS A COVER (C1, ruling B133): takram's weather draws a layer's cloud where `mix(w, 1, f) > 1 − c`
// at its widest height (`clouds_media.wesl`'s `sample_weather`: the weather `w`, the coverage filter's width `f`, the
// coverage `c`). THE HIGH LAYER'S (its thin ice covers its whole footprint): the share of the ground under cloud is the share
// of the weather over `1 − c/(1 − f)`, so this pass counts the high layer's channel at every level and writes, for each cover
// `C` from nought to one and each level, the coverage whose cloud covers exactly `C` of the ground: `c = (1 − f)(1 − q)`, `q`
// the weather's `(1 − C)` quantile. THE LOW AND THE MIDDLE LAYER'S, whose water the shape erodes, is MEASURED on their drawn
// columns ([`cover_visible`], [`drawn_coverage`]). The march reads each at the climate's cover and its own weather level, so the
// drawn cover is the climate's at every distance (the design's CR2: a far, coarser level keeps the near cover).

import vd_client_render::clouds_media::{local_weather_tex, shape_tex, shape_detail_tex, COVERAGE_FILTER_WIDTHS, SHAPE_AMOUNTS, MIN_LAYER_HEIGHTS, MAX_LAYER_HEIGHTS, TAKRAM_LAYERS, remap_clamped4, still_place, sample_weather, sample_media, parent_of, parent_raw, normal_cdf, form_effective_depth};

@group(0) @binding(40) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(41) var lut_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(42) var shape_mean_out: texture_storage_2d<rgba16float, write>;

// The shape noise's samples a side for its expected value (every `size / SHAPE_SAMPLES`-th texel each way).
const SHAPE_SAMPLES: u32 = 32u;

// ★ THE SHAPE'S EXPECTED VALUE (slice C5): for each weather density `d` across the table, the shape's threshold
// `remap(d, (1 − s)·amount, 1)` of each layer, averaged over the shape noise's texels — the far field's mean of the near one.
@compute @workgroup_size(64, 1, 1)
fn shape_mean(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(shape_mean_out);
    if id.x >= size.x {
        return;
    }
    let d = vec4<f32>(f32(id.x) / f32(size.x - 1u));
    let dims = textureDimensions(shape_tex);
    let stride = max(dims / SHAPE_SAMPLES, vec3<u32>(1u));
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    for (var z = 0u; z < dims.z; z += stride.z) {
        for (var y = 0u; y < dims.y; y += stride.y) {
            for (var x = 0u; x < dims.x; x += stride.x) {
                let s = textureLoad(shape_tex, vec3<u32>(x, y, z), 0).r;
                sum += remap_clamped4(d, vec4<f32>(1.0 - s) * SHAPE_AMOUNTS, vec4<f32>(1.0));
                count += 1.0;
            }
        }
    }
    textureStore(shape_mean_out, vec2<u32>(id.x, 0u), sum / count);
    // ★ THE DETAIL'S SPREAD BY ITS LEVELS (2026-12-22; the second row, its own cells to its last level across): the standard
    // deviation a read at each level loses (z) and the whole (w), of the values the march reads — filtered, at scattered places.
    let last = textureNumLevels(shape_detail_tex) - 1u;
    let lod = f32(id.x) / f32(size.x - 1u) * f32(last);
    let level = min(u32(lod), last);
    var own = vec2<f32>(0.0);
    var here = vec2<f32>(0.0);
    for (var k = 0u; k < SPREAD_SAMPLES; k++) {
        let p = fract(f32(k) * vec3<f32>(0.8191725134, 0.6710436067, 0.5497004779));
        let v = volume_trilinear(shape_detail_tex, 0u, p);
        let r = mix(
            volume_trilinear(shape_detail_tex, level, p),
            volume_trilinear(shape_detail_tex, min(level + 1u, last), p),
            lod - f32(level),
        );
        own += vec2<f32>(v, v * v);
        here += vec2<f32>(r, r * r);
    }
    own /= f32(SPREAD_SAMPLES);
    here /= f32(SPREAD_SAMPLES);
    let whole = max(own.y - own.x * own.x, 0.0);
    let kept = max(here.y - here.x * here.x, 0.0);
    let spread = vec2<f32>(sqrt(max(whole - kept, 0.0)), sqrt(whole));
    // ★ THE NOISES' OWN MEANS (ruling B153), the second row's first texel: the shape noise's and the detail noise's, about
    // which their two drawn instants turn.
    if id.x == 0u {
        var shape_sum = 0.0;
        var shape_count = 0.0;
        for (var z = 0u; z < dims.z; z += stride.z) {
            for (var y = 0u; y < dims.y; y += stride.y) {
                for (var x = 0u; x < dims.x; x += stride.x) {
                    shape_sum += textureLoad(shape_tex, vec3<u32>(x, y, z), 0).r;
                    shape_count += 1.0;
                }
            }
        }
        let detail_dims = textureDimensions(shape_detail_tex);
        var detail_sum = 0.0;
        for (var z = 0u; z < detail_dims.z; z++) {
            for (var y = 0u; y < detail_dims.y; y++) {
                for (var x = 0u; x < detail_dims.x; x++) {
                    detail_sum += textureLoad(shape_detail_tex, vec3<u32>(x, y, z), 0).r;
                }
            }
        }
        let detail_count = f32(detail_dims.x * detail_dims.y * detail_dims.z);
        textureStore(shape_mean_out, vec2<u32>(0u, 1u), vec4<f32>(shape_sum / shape_count, detail_sum / detail_count, spread));
    } else {
        textureStore(shape_mean_out, vec2<u32>(id.x, 1u), vec4<f32>(0.0, 0.0, spread));
    }
}

// The scattered places at which the detail's spread is measured (the R₃ sequence).
const SPREAD_SAMPLES: u32 = 4096u;

// A volume at a level, filtered as the sampler filters it (repeating), at `p` in its own unit (this pass holds no sampler).
fn volume_trilinear(tex: texture_3d<f32>, level: u32, p: vec3<f32>) -> f32 {
    let size = vec3<i32>(textureDimensions(tex, level));
    let x = p * vec3<f32>(size) - 0.5;
    let base = floor(x);
    let f = x - base;
    let i = vec3<i32>(base);
    let i0 = ((i % size) + size) % size;
    let i1 = (((i + 1) % size) + size) % size;
    let l = i32(level);
    let c000 = textureLoad(tex, vec3<i32>(i0.x, i0.y, i0.z), l).r;
    let c100 = textureLoad(tex, vec3<i32>(i1.x, i0.y, i0.z), l).r;
    let c010 = textureLoad(tex, vec3<i32>(i0.x, i1.y, i0.z), l).r;
    let c110 = textureLoad(tex, vec3<i32>(i1.x, i1.y, i0.z), l).r;
    let c001 = textureLoad(tex, vec3<i32>(i0.x, i0.y, i1.z), l).r;
    let c101 = textureLoad(tex, vec3<i32>(i1.x, i0.y, i1.z), l).r;
    let c011 = textureLoad(tex, vec3<i32>(i0.x, i1.y, i1.z), l).r;
    let c111 = textureLoad(tex, vec3<i32>(i1.x, i1.y, i1.z), l).r;
    return mix(
        mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
        mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y),
        f.z,
    );
}

const BINS: u32 = 256u;

@compute @workgroup_size(8, 8, 1)
fn cover_histogram(@builtin(global_invocation_id) id: vec3<u32>) {
    let levels = textureNumLevels(local_weather_tex);
    for (var l = 0u; l < levels; l++) {
        let size = textureDimensions(local_weather_tex, l);
        if all(id.xy < size) {
            let high = textureLoad(local_weather_tex, vec2<i32>(id.xy), i32(l)).b;
            atomicAdd(&histogram[l * BINS + min(u32(high * f32(BINS)), BINS - 1u)], 1u);
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cover_lut(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(lut_out);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let cover = f32(id.x) / f32(size.x - 1u);
    let base = id.y * BINS;
    var total = 0u;
    for (var b = 0u; b < BINS; b++) {
        total += atomicLoad(&histogram[base + b]);
    }
    // The weather's (1 − C) quantile, inside its bin by the bin's count.
    let goal = (1.0 - cover) * f32(total);
    var below = 0.0;
    var q = 1.0;
    for (var b = 0u; b < BINS; b++) {
        let count = f32(atomicLoad(&histogram[base + b]));
        if count > 0.0 && below + count >= goal {
            q = (f32(b) + (goal - below) / count) / f32(BINS);
            break;
        }
        below += count;
    }
    textureStore(lut_out, id.xy, vec4<f32>((1.0 - COVERAGE_FILTER_WIDTHS.z) * (1.0 - q), 0.0, 0.0, 1.0));
}

// ★ THE DEVIATES' TABLE (the thickness law's bench `VD_CLOUDS_FORM=1`, ruling B418): the shape noise's own distribution function
// at every level, so a read turns into a standard deviate exactly (the probability transform) whatever the noise's distribution;
// each row the function at the 257 edges of its 256 bins — every bin one of the texture's 8-bit values — of the values the
// march READS: the march reads the noise FILTERED (trilinear), so each texel's reads are counted at sub-positions inside it,
// filtered as the sampler filters (repeating), in a workgroup's own counts first. MEASURED on the way (2026-12-21): the weather
// texture's own function (by bisecting the coverage table, then by its texels' counts) left the drawn visible cover over the
// climate's past ~0.6 (0.82 at 0.76, 0.90 at 0.83, 0.97 at 0.89) — its filtered reads beside its empty ground (exact nought on ~
// a fifth of its texels) are values its texels hold almost none of — and its 8-bit bins stepped the column's thickness into
// wood-grain lines under the deck; the form's deviate is the cells' and the thermals' now (`clouds_media.wesl`'s
// `form_deviate`), the weather's no more.
@group(0) @binding(67) var deviate_out: texture_storage_2d<rgba32float, write>;

var<workgroup> local_counts: array<atomic<u32>, 256>;

fn value_bin(v: f32) -> u32 {
    return min(u32(round(clamp(v, 0.0, 1.0) * 255.0)), BINS - 1u);
}

// A workgroup's counts into the row `row` of the buffer, and cleared for the next.
fn flush_counts(row: u32, li: u32) {
    workgroupBarrier();
    for (var k = li; k < BINS; k += 64u) {
        let n = atomicExchange(&local_counts[k], 0u);
        if n > 0u {
            atomicAdd(&histogram[row * BINS + k], n);
        }
    }
    workgroupBarrier();
}

@compute @workgroup_size(4, 4, 4)
fn shape_histogram(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let weather_rows = textureNumLevels(local_weather_tex);
    let levels = textureNumLevels(shape_tex);
    for (var k = li; k < BINS; k += 64u) {
        atomicStore(&local_counts[k], 0u);
    }
    for (var l = 0u; l < levels; l++) {
        let size = textureDimensions(shape_tex, l);
        let texel = 1.0 / vec3<f32>(size);
        workgroupBarrier();
        if all(id < size) {
            for (var j = 0u; j < 8u; j++) {
                let sub = (vec3<f32>(f32(j & 1u), f32((j >> 1u) & 1u), f32(j >> 2u)) + 0.5) * 0.5;
                atomicAdd(&local_counts[value_bin(volume_trilinear(shape_tex, l, (vec3<f32>(id) + sub) * texel))], 1u);
            }
        }
        flush_counts(weather_rows + l, li);
    }
}

// The share of a row's counts (starting at `base`) in the bins under `edge`.
fn counts_under(base: u32, edge: u32) -> f32 {
    var total = 0u;
    var below = 0u;
    for (var b = 0u; b < BINS; b++) {
        let count = atomicLoad(&histogram[base + b]);
        total += count;
        below += select(0u, count, b < edge);
    }
    return f32(below) / f32(max(total, 1u));
}

@compute @workgroup_size(64, 1, 1)
fn cover_deviates(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(deviate_out);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let weather_rows = textureNumLevels(local_weather_tex);
    textureStore(deviate_out, id.xy, vec4<f32>(counts_under((weather_rows + id.y) * BINS, id.x), 0.0, 0.0, 1.0));
}

// ★ THE VISIBLE COVER OF A COVERAGE (C5): for each coverage across `VISIBLE_STEPS`, columns at random places through the low
// and the middle layer, each marched with the full near medium (the weather at each of its levels the near march reads, the
// shape, the detail) and counted VISIBLE where its optical depth reaches one (a cloud's edge from above: the light's e-fold).
// ★ MEASURED AT EVERY LEVEL, AND THE COVERAGE ITSELF READ FROM IT (2026-12-22). Before, only the finest level was measured, and
// the coverage went to the march through the footprint's share and a table of the weather's quantiles. That table's coverage is
// at most `1 − f` = 0.40 (every texel under some cloud), where the shape has eroded all but 0.37 of the columns over the sea and
// 0.42 over land: whatever cover the climate asked for past a third, the near clouds stood at that, while the far field drew the
// cover whole — the far/near switch of ruling B416.
@group(0) @binding(43) var<storage, read_write> visible_counts: array<atomic<u32>>;
@group(0) @binding(44) var drawn_out: texture_storage_2d<rgba16float, write>;
// ★ THE FAR PROFILE (C5): each coverage's extinction summed over the columns at each of the column's heights (in millionths
// of a metre⁻¹), and its table across the visible cover — the near field's mean extinction by height, which the far field
// draws as its clouds' in-cloud medium (the cover's share of each pixel under it).
@group(0) @binding(45) var<storage, read_write> profile_sums: array<atomic<u32>>;
@group(0) @binding(46) var far_out: texture_storage_2d<rgba16float, write>;
const PROFILE_UNIT: f32 = 1.0e6;

const VISIBLE_STEPS: u32 = 64u;
// Each coverage's words in the counts: the visible columns, their depths and their depths' logarithms.
const VISIBLE_STRIDE: u32 = 3u;
const VISIBLE_COLUMNS: u32 = 4096u;
// The weather's levels measured, from the finest: the near march ends where a pixel spans the shape's whole period (3.3 km,
// `shape_far_weight`), at level 2.4 on a body of 6 340 km and 5 on one of 1 100 km; a coarser reader takes the last.
const VISIBLE_LEVELS: u32 = 6u;
const COLUMN_SAMPLES: u32 = 48u;
// ★ Each table over the sea's droplets (0), then over land's (1) (ruling B157): their extinction differs by `(N·k)^⅓`.
const SURFACES: u32 = 2u;
// A column's place: on a sphere of the home planet's size (the noise's statistics do not depend on the radius).
const COLUMN_RADIUS_M: f32 = 6.342e6;
// The optical depth from above at which a column shows as cloud (the light's e-fold).
const VISIBLE_DEPTH: f32 = 1.0;

fn hash_u32(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn unit_f32(x: u32) -> f32 {
    return f32(hash_u32(x) >> 8u) / 16777216.0;
}

@compute @workgroup_size(64, 1, 1)
fn cover_visible(@builtin(global_invocation_id) id: vec3<u32>) {
    let column = id.x;
    let step = id.y;
    let surface = id.z / VISIBLE_LEVELS;
    let level = id.z % VISIBLE_LEVELS;
    if column >= VISIBLE_COLUMNS || step >= VISIBLE_STEPS || surface >= SURFACES {
        return;
    }
    let land = f32(surface);
    let row = id.z * VISIBLE_STEPS + step;
    let coverage = f32(step) / f32(VISIBLE_STEPS - 1u);
    // (The march's own jitter, one a ray: at the coarser levels it decides whether a ray reads the detail, `sample_media`.)
    let jitter = unit_f32(column + 2u * VISIBLE_COLUMNS);
    // A uniform place on the sphere (the column's own, the same for every coverage).
    let z = unit_f32(column * 2u) * 2.0 - 1.0;
    let phi = unit_f32(column * 2u + 1u) * 6.283185307;
    let ring = sqrt(max(0.0, 1.0 - z * z));
    let n = vec3<f32>(ring * cos(phi), ring * sin(phi), z);
    let bottom = MIN_LAYER_HEIGHTS.x;
    let top = MAX_LAYER_HEIGHTS.y;
    let dz = (top - bottom) / f32(COLUMN_SAMPLES);
    let mask = vec4<f32>(1.0, 1.0, 0.0, 0.0);
    let layers = vec4<f32>(coverage, coverage, 0.0, 0.0);
    var depth = 0.0;
    for (var k = 0u; k < COLUMN_SAMPLES; k++) {
        let height = bottom + (f32(k) + 0.5) * dz;
        let position = n * (COLUMN_RADIUS_M + height);
        let place = still_place(position);
        let weather = sample_weather(place, height, TAKRAM_LAYERS, f32(level), mask, layers);
        let media = sample_media(weather, place, f32(level), jitter, 0.0, land);
        depth += media.extinction * dz;
        // (The far field's profile is the finest level's.)
        if level == 0u {
            atomicAdd(
                &profile_sums[(surface * VISIBLE_STEPS + step) * COLUMN_SAMPLES + k],
                u32(media.extinction * PROFILE_UNIT + 0.5),
            );
        }
    }
    if depth >= VISIBLE_DEPTH {
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE], 1u);
        // ★ THE VISIBLE COLUMNS' DEPTHS (2026-12-19, the clouds' far/near switch): their optical depths' sum and their logarithms'
        // (hundredths, thousandths) — Cahalan et al. 1994's effective thickness `χ = e^⟨ln τ⟩ / ⟨τ⟩` of the near field's clouds.
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE + 1u], u32(depth * 100.0 + 0.5));
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE + 2u], u32(log(depth) * 1000.0 + 0.5));
    }
}

// ★ THE EFFECTIVE THICKNESS of a coverage's visible columns (`χ = e^⟨ln τ⟩ / ⟨τ⟩`, Cahalan et al. 1994): one where none is
// visible.
fn effective_thickness(row: u32) -> f32 {
    let n = f32(atomicLoad(&visible_counts[row * VISIBLE_STRIDE]));
    if n < 1.0 {
        return 1.0;
    }
    let tau = f32(atomicLoad(&visible_counts[row * VISIBLE_STRIDE + 1u])) / 100.0 / n;
    let ln_tau = f32(atomicLoad(&visible_counts[row * VISIBLE_STRIDE + 2u])) / 1000.0 / n;
    return clamp(exp(ln_tau) / max(tau, 1.0e-6), 0.0, 1.0);
}

// ★ THE COVERAGE THAT DRAWS A COVER (C5; at every level since 2026-12-22): for each visible cover across the table and, down it,
// each weather level over the sea's droplets, then over land's, the coverage whose visible fraction at that level is the cover
// (between the two measured coverages around it, linearly); a cover past the largest visible fraction any coverage reaches takes
// the last. The far field's profile beside it, from the finest level's rows.
@compute @workgroup_size(64, 1, 1)
fn drawn_coverage(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(drawn_out);
    let surface = id.y / VISIBLE_LEVELS;
    if id.x >= size.x || surface >= SURFACES {
        return;
    }
    // The surface's and the level's rows of the counts.
    let first = id.y * VISIBLE_STEPS;
    let target_cover = f32(id.x) / f32(size.x - 1u);
    let total = f32(VISIBLE_COLUMNS);
    var lo = VISIBLE_STEPS - 1u;
    var t = 0.0;
    for (var i = 0u; i + 1u < VISIBLE_STEPS; i++) {
        let f0 = f32(atomicLoad(&visible_counts[(first + i) * VISIBLE_STRIDE])) / total;
        let f1 = f32(atomicLoad(&visible_counts[(first + i + 1u) * VISIBLE_STRIDE])) / total;
        if f1 >= target_cover && f1 > f0 {
            t = clamp((target_cover - f0) / (f1 - f0), 0.0, 1.0);
            lo = i;
            break;
        }
    }
    let none = target_cover <= 0.0;
    let coverage = (f32(lo) + t) / f32(VISIBLE_STEPS - 1u);
    // ★ THE NEAR CLOUDS' EFFECTIVE THICKNESS (Cahalan et al. 1994, J. Atmos. Sci. 51, 2434, the effective thickness
    // approximation; 2026-12-19, the far/near switch): a field of clouds of optical depths τ reflects as one slab of
    // `χ·⟨τ⟩`, `χ = e^⟨ln τ⟩ / ⟨τ⟩` over its columns — the near field's own visible columns at this coverage (g). The far
    // field draws its in-cloud medium `χ` thinner, so its clouds reflect as the near field's do, not as their mean's slab.
    let hi = min(lo + 1u, VISIBLE_STEPS - 1u);
    let chi = mix(effective_thickness(first + lo), effective_thickness(first + hi), t);
    textureStore(drawn_out, id.xy, vec4<f32>(select(coverage, 0.0, none), select(chi, 1.0, none), 0.0, 0.0));
    if id.y % VISIBLE_LEVELS > 0u {
        return;
    }
    // The far profile at that coverage: the mean extinction by height over all columns (r), and (g) the mean optical depth
    // from each height up to the layers' top (the two-stream law's depth toward an overhead sun, ruling B151).
    let sums = surface * VISIBLE_STEPS;
    let dz = (MAX_LAYER_HEIGHTS.y - MIN_LAYER_HEIGHTS.x) / f32(COLUMN_SAMPLES);
    var above = 0.0;
    for (var k = COLUMN_SAMPLES; k > 0u; k--) {
        let row = k - 1u;
        let a = f32(atomicLoad(&profile_sums[(sums + lo) * COLUMN_SAMPLES + row]));
        let b = f32(atomicLoad(&profile_sums[(sums + hi) * COLUMN_SAMPLES + row]));
        let mean = select(mix(a, b, t) / (total * PROFILE_UNIT), 0.0, none);
        // (The thickness law's bench: its far column's depth over the mean one, the least visible depth's share of it down the
        // rows, `clouds_media.wesl`'s `form_far_depth`.)
        var effective = 0.0;
        @if(CLOUD_FORM)
        {
            effective = form_effective_depth(target_cover, (f32(row) + 0.5) / f32(COLUMN_SAMPLES));
        }
        // The row's centre lies half a row under the depth above it.
        textureStore(
            far_out,
            vec2<u32>(id.x, surface * COLUMN_SAMPLES + row),
            vec4<f32>(mean, above + 0.5 * mean * dz, effective, 0.0),
        );
        above += mean * dz;
    }
}

// ★ THE PARENT'S THRESHOLD TABLE (C5): the parent's resolved part sampled at random places on the body's sphere, then for each
// mean cover the threshold `t` whose share over the sphere, the mean of Φ((σ_L·n − t)/σ_s), is that cover — by bisection, so
// the place's cover keeps the climate's mean exactly whatever the noise's own distribution. Built again for each body.
@group(0) @binding(48) var<storage, read_write> parent_samples: array<f32>;
@group(0) @binding(49) var parent_out: texture_storage_2d<rgba32float, write>;
// x: the body's radius, y: its parent's break (ruling B159), metres.
@group(0) @binding(51) var<uniform> parent_body: vec4<f32>;

const PARENT_SAMPLES: u32 = 4096u;
const PARENT_BISECTIONS: u32 = 32u;
const PARENT_T_RANGE: f32 = 12.0;

@compute @workgroup_size(64, 1, 1)
fn parent_sample(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= PARENT_SAMPLES {
        return;
    }
    let radius = parent_body.x;
    let z = unit_f32(id.x * 2u + 7919u) * 2.0 - 1.0;
    let phi = unit_f32(id.x * 2u + 7920u) * 6.283185307;
    let ring = sqrt(max(0.0, 1.0 - z * z));
    let n = vec3<f32>(ring * cos(phi), ring * sin(phi), z);
    parent_samples[id.x] = parent_raw(n, radius, parent_of(radius, parent_body.y));
}

@compute @workgroup_size(64, 1, 1)
fn parent_table(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(parent_out);
    if id.x >= size.x {
        return;
    }
    let parent = parent_of(parent_body.x, parent_body.y);
    let count = f32(PARENT_SAMPLES);
    var mean = 0.0;
    for (var k = 0u; k < PARENT_SAMPLES; k++) {
        mean += parent_samples[k];
    }
    mean /= count;
    var variance = 0.0;
    for (var k = 0u; k < PARENT_SAMPLES; k++) {
        let d = parent_samples[k] - mean;
        variance += d * d;
    }
    let inv_std = select(0.0, inverseSqrt(variance / count), variance > 0.0);
    let cover = f32(id.x) / f32(size.x - 1u);
    var lo = -PARENT_T_RANGE;
    var hi = PARENT_T_RANGE;
    for (var b = 0u; b < PARENT_BISECTIONS; b++) {
        let t = 0.5 * (lo + hi);
        var share = 0.0;
        for (var k = 0u; k < PARENT_SAMPLES; k++) {
            let n = (parent_samples[k] - mean) * inv_std;
            share += normal_cdf((parent.large * n - t) / max(parent.small, 1.0e-6));
        }
        // The share falls as the threshold rises.
        if share / count > cover {
            lo = t;
        } else {
            hi = t;
        }
    }
    textureStore(parent_out, vec2<u32>(id.x, 0u), vec4<f32>(0.5 * (lo + hi), mean, inv_std, 0.0));
}
