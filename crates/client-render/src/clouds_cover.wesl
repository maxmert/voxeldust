// ★ THE COVERAGE THAT DRAWS A COVER (C1, ruling B133): takram's weather draws a layer's cloud where `mix(w, 1, f) > 1 − c`
// at its widest height (`clouds_media.wesl`'s `sample_weather`: the weather `w`, the coverage filter's width `f`, the
// coverage `c`), so the share of the ground under cloud is the share of the weather over `1 − c/(1 − f)`. This pass counts
// the weather texture's values at every level (the low layer's channel, the middle layer's and the high layer's) and
// writes, for each cover `C` from nought to one and each level, the coverage whose cloud covers exactly `C` of the ground:
// `c = (1 − f)(1 − q)`, `q` the weather's `(1 − C)` quantile. The march reads it at the climate's cover and its own weather level, so the drawn cover
// is the climate's at every distance (the design's CR2: a far, coarser level keeps the near cover).

import vd_client_render::clouds_media::{local_weather_tex, shape_tex, shape_detail_tex, COVERAGE_FILTER_WIDTHS, SHAPE_AMOUNTS, MIN_LAYER_HEIGHTS, MAX_LAYER_HEIGHTS, TAKRAM_LAYERS, remap_clamped4, still_place, sample_weather, sample_media, parent_of, parent_raw, normal_cdf};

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
        textureStore(shape_mean_out, vec2<u32>(0u, 1u), vec4<f32>(shape_sum / shape_count, detail_sum / detail_count, 0.0, 0.0));
    }
}

const BINS: u32 = 256u;

@compute @workgroup_size(8, 8, 1)
fn cover_histogram(@builtin(global_invocation_id) id: vec3<u32>) {
    let levels = textureNumLevels(local_weather_tex);
    for (var l = 0u; l < levels; l++) {
        let size = textureDimensions(local_weather_tex, l);
        if all(id.xy < size) {
            let w = textureLoad(local_weather_tex, vec2<i32>(id.xy), i32(l));
            let low = min(u32(w.r * f32(BINS)), BINS - 1u);
            let mid = min(u32(w.g * f32(BINS)), BINS - 1u);
            let high = min(u32(w.b * f32(BINS)), BINS - 1u);
            atomicAdd(&histogram[(l * 3u) * BINS + low], 1u);
            atomicAdd(&histogram[(l * 3u + 1u) * BINS + mid], 1u);
            atomicAdd(&histogram[(l * 3u + 2u) * BINS + high], 1u);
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
    var coverage = vec3<f32>(0.0);
    for (var channel = 0u; channel < 3u; channel++) {
        let base = (id.y * 3u + channel) * BINS;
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
        coverage[channel] = (1.0 - COVERAGE_FILTER_WIDTHS[channel]) * (1.0 - q);
    }
    textureStore(lut_out, id.xy, vec4<f32>(coverage, 1.0));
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

fn shape_trilinear(level: u32, p: vec3<f32>) -> f32 {
    let size = vec3<i32>(textureDimensions(shape_tex, level));
    let x = p - 0.5;
    let base = floor(x);
    let f = x - base;
    let i = vec3<i32>(base);
    let i0 = ((i % size) + size) % size;
    let i1 = (((i + 1) % size) + size) % size;
    let l = i32(level);
    let c000 = textureLoad(shape_tex, vec3<i32>(i0.x, i0.y, i0.z), l).r;
    let c100 = textureLoad(shape_tex, vec3<i32>(i1.x, i0.y, i0.z), l).r;
    let c010 = textureLoad(shape_tex, vec3<i32>(i0.x, i1.y, i0.z), l).r;
    let c110 = textureLoad(shape_tex, vec3<i32>(i1.x, i1.y, i0.z), l).r;
    let c001 = textureLoad(shape_tex, vec3<i32>(i0.x, i0.y, i1.z), l).r;
    let c101 = textureLoad(shape_tex, vec3<i32>(i1.x, i0.y, i1.z), l).r;
    let c011 = textureLoad(shape_tex, vec3<i32>(i0.x, i1.y, i1.z), l).r;
    let c111 = textureLoad(shape_tex, vec3<i32>(i1.x, i1.y, i1.z), l).r;
    return mix(
        mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
        mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y),
        f.z,
    );
}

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
    let weather_rows = textureNumLevels(local_weather_tex) * 3u;
    let levels = textureNumLevels(shape_tex);
    for (var k = li; k < BINS; k += 64u) {
        atomicStore(&local_counts[k], 0u);
    }
    for (var l = 0u; l < levels; l++) {
        let size = textureDimensions(shape_tex, l);
        workgroupBarrier();
        if all(id < size) {
            for (var j = 0u; j < 8u; j++) {
                let sub = (vec3<f32>(f32(j & 1u), f32((j >> 1u) & 1u), f32(j >> 2u)) + 0.5) * 0.5;
                atomicAdd(&local_counts[value_bin(shape_trilinear(l, vec3<f32>(id) + sub))], 1u);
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
    let weather_rows = textureNumLevels(local_weather_tex) * 3u;
    textureStore(deviate_out, id.xy, vec4<f32>(counts_under((weather_rows + id.y) * BINS, id.x), 0.0, 0.0, 1.0));
}

// ★ THE VISIBLE COVER OF A COVERAGE (C5): for each coverage across `VISIBLE_STEPS`, columns at random places through the low
// and the middle layer, each marched at the finest level with the full near medium (the weather, the shape, the detail),
// counted VISIBLE where its optical depth reaches one (a cloud's edge from above: the light's e-fold) and in the FOOTPRINT
// where the weather draws cloud at either layer's middle. Two counts a coverage.
@group(0) @binding(43) var<storage, read_write> visible_counts: array<atomic<u32>>;
@group(0) @binding(44) var share_out: texture_storage_2d<rgba16float, write>;
// ★ THE FAR PROFILE (C5): each coverage's extinction summed over the columns at each of the column's heights (in millionths
// of a metre⁻¹), and its table across the visible cover — the near field's mean extinction by height, which the far field
// draws as its clouds' in-cloud medium (the cover's share of each pixel under it).
@group(0) @binding(45) var<storage, read_write> profile_sums: array<atomic<u32>>;
@group(0) @binding(46) var far_out: texture_storage_2d<rgba16float, write>;
const PROFILE_UNIT: f32 = 1.0e6;

const VISIBLE_STEPS: u32 = 64u;
// Each coverage's words in the counts: the visible columns, the footprint's, the visible columns' depths and their logarithms.
const VISIBLE_STRIDE: u32 = 4u;
const VISIBLE_COLUMNS: u32 = 4096u;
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
    let level = id.y;
    let surface = id.z;
    if column >= VISIBLE_COLUMNS || level >= VISIBLE_STEPS || surface >= SURFACES {
        return;
    }
    let land = f32(surface);
    let row = surface * VISIBLE_STEPS + level;
    let coverage = f32(level) / f32(VISIBLE_STEPS - 1u);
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
        let weather = sample_weather(place, height, TAKRAM_LAYERS, 0.0, mask, layers);
        let media = sample_media(weather, place, 0.0, 0.5, 0.0, land);
        depth += media.extinction * dz;
        atomicAdd(&profile_sums[row * COLUMN_SAMPLES + k], u32(media.extinction * PROFILE_UNIT + 0.5));
    }
    let low_mid = 0.5 * (MIN_LAYER_HEIGHTS.x + MAX_LAYER_HEIGHTS.x);
    let mid_mid = 0.5 * (MIN_LAYER_HEIGHTS.y + MAX_LAYER_HEIGHTS.y);
    let a = sample_weather(still_place(n), low_mid, TAKRAM_LAYERS, 0.0, mask, layers).density;
    let b = sample_weather(still_place(n), mid_mid, TAKRAM_LAYERS, 0.0, mask, layers).density;
    if depth >= VISIBLE_DEPTH {
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE], 1u);
        // ★ THE VISIBLE COLUMNS' DEPTHS (2026-12-19, the clouds' far/near switch): their optical depths' sum and their logarithms'
        // (hundredths, thousandths) — Cahalan et al. 1994's effective thickness `χ = e^⟨ln τ⟩ / ⟨τ⟩` of the near field's clouds.
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE + 2u], u32(depth * 100.0 + 0.5));
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE + 3u], u32(log(depth) * 1000.0 + 0.5));
    }
    if a.x > 0.0 || b.y > 0.0 {
        atomicAdd(&visible_counts[row * VISIBLE_STRIDE + 1u], 1u);
    }
}

// ★ THE EFFECTIVE THICKNESS of a coverage's visible columns (`χ = e^⟨ln τ⟩ / ⟨τ⟩`, Cahalan et al. 1994): one where none is
// visible.
fn effective_thickness(row: u32) -> f32 {
    let n = f32(atomicLoad(&visible_counts[row * VISIBLE_STRIDE]));
    if n < 1.0 {
        return 1.0;
    }
    let tau = f32(atomicLoad(&visible_counts[row * VISIBLE_STRIDE + 2u])) / 100.0 / n;
    let ln_tau = f32(atomicLoad(&visible_counts[row * VISIBLE_STRIDE + 3u])) / 1000.0 / n;
    return clamp(exp(ln_tau) / max(tau, 1.0e-6), 0.0, 1.0);
}

// ★ THE SHARE TABLE (C5): for each visible cover across the table, the coverage whose visible fraction reaches it (between the
// two measured coverages around it, linearly), and that coverage's footprint share — the share the coverage table draws.
// A cover past the largest visible fraction any coverage reaches takes the whole footprint's share (the erosion's own limit).
@compute @workgroup_size(64, 1, 1)
fn cover_share(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(share_out);
    let surface = id.y;
    if id.x >= size.x || surface >= SURFACES {
        return;
    }
    // The surface's rows of the counts and the sums.
    let first = surface * VISIBLE_STEPS;
    let target_cover = f32(id.x) / f32(size.x - 1u);
    let total = f32(VISIBLE_COLUMNS);
    var share = f32(atomicLoad(&visible_counts[(first + VISIBLE_STEPS - 1u) * VISIBLE_STRIDE + 1u])) / total;
    var lo = VISIBLE_STEPS - 1u;
    var t = 0.0;
    for (var i = 0u; i + 1u < VISIBLE_STEPS; i++) {
        let f0 = f32(atomicLoad(&visible_counts[(first + i) * VISIBLE_STRIDE])) / total;
        let f1 = f32(atomicLoad(&visible_counts[(first + i + 1u) * VISIBLE_STRIDE])) / total;
        if f1 >= target_cover && f1 > f0 {
            t = clamp((target_cover - f0) / (f1 - f0), 0.0, 1.0);
            let s0 = f32(atomicLoad(&visible_counts[(first + i) * VISIBLE_STRIDE + 1u])) / total;
            let s1 = f32(atomicLoad(&visible_counts[(first + i + 1u) * VISIBLE_STRIDE + 1u])) / total;
            share = mix(s0, s1, t);
            lo = i;
            break;
        }
    }
    let none = target_cover <= 0.0;
    // ★ THE NEAR CLOUDS' EFFECTIVE THICKNESS (Cahalan et al. 1994, J. Atmos. Sci. 51, 2434, the effective thickness
    // approximation; 2026-12-19, the far/near switch): a field of clouds of optical depths τ reflects as one slab of
    // `χ·⟨τ⟩`, `χ = e^⟨ln τ⟩ / ⟨τ⟩` over its columns — the near field's own visible columns at this coverage (g). The far
    // field draws its in-cloud medium `χ` thinner, so its clouds reflect as the near field's do, not as their mean's slab.
    let hi_row = min(lo + 1u, VISIBLE_STEPS - 1u);
    let chi = mix(effective_thickness(first + lo), effective_thickness(first + hi_row), t);
    textureStore(share_out, vec2<u32>(id.x, surface), vec4<f32>(select(share, 0.0, none), select(chi, 1.0, none), 0.0, 0.0));
    // The far profile at that coverage: the mean extinction by height over all columns (r), and (g) the mean optical depth
    // from each height up to the layers' top (the two-stream law's depth toward an overhead sun, ruling B151).
    let hi = min(lo + 1u, VISIBLE_STEPS - 1u);
    let dz = (MAX_LAYER_HEIGHTS.y - MIN_LAYER_HEIGHTS.x) / f32(COLUMN_SAMPLES);
    var above = 0.0;
    for (var k = COLUMN_SAMPLES; k > 0u; k--) {
        let row = k - 1u;
        let a = f32(atomicLoad(&profile_sums[(first + lo) * COLUMN_SAMPLES + row]));
        let b = f32(atomicLoad(&profile_sums[(first + hi) * COLUMN_SAMPLES + row]));
        let mean = select(mix(a, b, t) / (total * PROFILE_UNIT), 0.0, none);
        // The row's centre lies half a row under the depth above it.
        textureStore(
            far_out,
            vec2<u32>(id.x, surface * COLUMN_SAMPLES + row),
            vec4<f32>(mean, above + 0.5 * mean * dz, 0.0, 0.0),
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
