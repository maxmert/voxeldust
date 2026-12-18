// ★ THE EYE'S METER (ruling B334; `vd_client::eye_adaptation`, the law; `eye_adaptation.rs`): the log-average of the true
// luminance over the whole view — the reconstructed display picture before the star sprites are added (they take no
// exposure and are no part of what the eye adapts to). One workgroup: each of its 256 invocations reads a share of a
// 256 × 256 grid spread over the picture, the luminance of each texel (CIE Y of linear sRGB) turned into cd/m² by the
// picture's unit at this frame's exposure, plus the natural night sky's luminance (the eye's floor), its natural log summed;
// the shared memory sums the invocations' sums. A texel that is not a finite, non-negative light is left out.

struct Meter {
    // cd/m² one picture value stands for at this frame's exposure (the star's `E/π` over the law's gain).
    cd_per_value: f32,
    // The natural night sky's luminance, cd/m² (Falchi et al. 2016).
    floor_cd: f32,
    // The picture's size, texels.
    size: vec2<u32>,
    // ★ The tangents of the view's half angles (horizontal, vertical) and the fixations' spots across and down (1° each).
    tan_half: vec2<f32>,
    spots: vec2<u32>,
}

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var<uniform> meter: Meter;
// The sum of the natural logs and the count of texels read (the fixations' law: the weighted sum and the weights).
@group(0) @binding(2) var<storage, read_write> reading: array<f32, 2>;
// ★ The fixations' work (`vd_client::eye_adaptation::fixation_adapting`): each spot's mean luminance, then each spot row's
// weighted sum and weights.
@group(0) @binding(3) var<storage, read_write> work: array<f32>;

// The law's constants (`vd_client::eye_adaptation`; a test holds them equal).
const FOVEAL_SHARE: f32 = 0.913;
const FOVEA_DEG: f32 = 1.0;
const FIXATION_SIGMA2: f32 = 0.22;
const FIXATION_NU: f32 = 0.45;
// The work's layout: the spots (at most 128 × 128), then four words a row (the visible spots' sum and weights, every spot's).
const MAX_SPOTS: u32 = 16384u;
// Crumey 2014's large patch threshold (`vd_client::eye_law::WEBER_COEFFICIENTS`; a test holds them equal).
const WEBER_B1: f32 = 9.606e-6;
const WEBER_B2: f32 = -4.112e-5;
const WEBER_B3: f32 = 5.019e-5;
const WEBER_B4: f32 = 4.837e-3;
const WEBER_B5: f32 = -4.884e-3;

fn weber_contrast(field: f32) -> f32 {
    let s = pow(field, -0.25);
    return sqrt(max(WEBER_B1 * s * s + WEBER_B2 * s + WEBER_B3, 0.0)) + WEBER_B4 * s + WEBER_B5;
}

const GRID: u32 = 256u;
const GROUP: u32 = 16u;
const Y_WEIGHTS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

var<workgroup> sums: array<f32, 256>;
var<workgroup> counts: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn meter_view(@builtin(local_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    var sum = 0.0;
    var count = 0.0;
    let size = vec2<f32>(meter.size);
    for (var j = id.y; j < GRID; j += GROUP) {
        for (var i = id.x; i < GRID; i += GROUP) {
            let at = vec2<u32>((vec2<f32>(f32(i), f32(j)) + 0.5) / f32(GRID) * size);
            let y = dot(textureLoad(picture, min(at, meter.size - 1u), 0).rgb, Y_WEIGHTS);
            if (y >= 0.0) && (y < 1.0e30) {
                sum += log(y * meter.cd_per_value + meter.floor_cd);
                count += 1.0;
            }
        }
    }
    sums[index] = sum;
    counts[index] = count;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if index < s {
            sums[index] += sums[index + s];
            counts[index] += counts[index + s];
        }
        workgroupBarrier();
    }
    if index == 0u {
        reading[0] = sums[0];
        reading[1] = counts[0];
    }
}

// ★ THE FIXATIONS' METER (2026-12-13; `vd_client::eye_adaptation::fixation_adapting`, Moon & Spencer 1945 and Clarke & Tatler
// 2014): pass 1, each 1° spot's mean true luminance (4 × 4 texels spread over it); pass 2, a workgroup a spot row, each spot's
// adapting luminance (its own share and the field's glare-weighted mean) weighted by where a viewer looks; pass 3, the rows
// summed into `reading`.
@compute @workgroup_size(8, 8, 1)
fn meter_spots(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = meter.spots;
    if gid.x >= n.x || gid.y >= n.y {
        return;
    }
    let size = vec2<f32>(meter.size);
    let lo = vec2<f32>(gid.xy) / vec2<f32>(n) * size;
    let span = size / vec2<f32>(n);
    var sum = 0.0;
    var count = 0.0;
    for (var b = 0u; b < 4u; b += 1u) {
        for (var a = 0u; a < 4u; a += 1u) {
            let at = vec2<u32>(lo + (vec2<f32>(f32(a), f32(b)) + 0.5) * 0.25 * span);
            let y = dot(textureLoad(picture, min(at, meter.size - 1u), 0).rgb, Y_WEIGHTS);
            if (y >= 0.0) && (y < 1.0e30) {
                sum += y * meter.cd_per_value;
                count += 1.0;
            }
        }
    }
    work[gid.y * n.x + gid.x] = select(0.0, sum / count, count > 0.0);
}

// A spot's direction (the view's axes) and its place in half the picture's width.
fn spot_dir(i: u32) -> vec3<f32> {
    let n = meter.spots;
    let nx = 2.0 * (f32(i % n.x) + 0.5) / f32(n.x) - 1.0;
    let ny = 1.0 - 2.0 * (f32(i / n.x) + 0.5) / f32(n.y);
    return normalize(vec3<f32>(nx * meter.tan_half.x, ny * meter.tan_half.y, 1.0));
}

var<workgroup> row_sums: array<f32, 64>;
var<workgroup> row_weights: array<f32, 64>;
var<workgroup> row_all_sums: array<f32, 64>;
var<workgroup> row_all_weights: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn meter_rows(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = meter.spots;
    let total = n.x * n.y;
    let y = wid.x;
    let half_fovea = 0.5 * FOVEA_DEG * 0.017453292;
    let aspect = meter.tan_half.y / meter.tan_half.x;
    var sum = 0.0;
    var weights = 0.0;
    var all_sum = 0.0;
    var all_weights = 0.0;
    for (var x = lid; x < n.x; x += 64u) {
        let i = y * n.x + x;
        let di = spot_dir(i);
        var glare = 0.0;
        var norm = 0.0;
        for (var j = 0u; j < total; j += 1u) {
            if j == i {
                continue;
            }
            let c = clamp(dot(di, spot_dir(j)), -1.0, 1.0);
            let theta = acos(c);
            if c <= 0.0 || theta <= half_fovea {
                continue;
            }
            let k = c / (theta * theta);
            glare += k * work[j];
            norm += k;
        }
        let own = work[i];
        let field = select(own, glare / norm, norm > 0.0);
        // ★ A viewer fixates only what is visible: the spot's light over the threshold of the glare scattered onto it.
        let veil = (1.0 - FOVEAL_SHARE) * field + meter.floor_cd;
        let adapting = FOVEAL_SHARE * own + (1.0 - FOVEAL_SHARE) * field;
        let nx = 2.0 * (f32(x) + 0.5) / f32(n.x) - 1.0;
        let ny = (1.0 - 2.0 * (f32(y) + 0.5) / f32(n.y)) * aspect;
        let w = exp(-(nx * nx) / (2.0 * FIXATION_SIGMA2) - ny * ny / (2.0 * FIXATION_NU * FIXATION_SIGMA2));
        let l = log(max(adapting, 0.0) + meter.floor_cd);
        all_sum += w * l;
        all_weights += w;
        if max(own, 0.0) >= weber_contrast(veil) * veil {
            sum += w * l;
            weights += w;
        }
    }
    row_sums[lid] = sum;
    row_weights[lid] = weights;
    row_all_sums[lid] = all_sum;
    row_all_weights[lid] = all_weights;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if lid < s {
            row_sums[lid] += row_sums[lid + s];
            row_weights[lid] += row_weights[lid + s];
            row_all_sums[lid] += row_all_sums[lid + s];
            row_all_weights[lid] += row_all_weights[lid + s];
        }
        workgroupBarrier();
    }
    if lid == 0u {
        work[MAX_SPOTS + 4u * y] = row_sums[0];
        work[MAX_SPOTS + 4u * y + 1u] = row_weights[0];
        work[MAX_SPOTS + 4u * y + 2u] = row_all_sums[0];
        work[MAX_SPOTS + 4u * y + 3u] = row_all_weights[0];
    }
}

@compute @workgroup_size(64, 1, 1)
fn meter_total(@builtin(local_invocation_index) lid: u32) {
    var sum = 0.0;
    var weights = 0.0;
    var all_sum = 0.0;
    var all_weights = 0.0;
    for (var y = lid; y < meter.spots.y; y += 64u) {
        sum += work[MAX_SPOTS + 4u * y];
        weights += work[MAX_SPOTS + 4u * y + 1u];
        all_sum += work[MAX_SPOTS + 4u * y + 2u];
        all_weights += work[MAX_SPOTS + 4u * y + 3u];
    }
    row_sums[lid] = sum;
    row_weights[lid] = weights;
    row_all_sums[lid] = all_sum;
    row_all_weights[lid] = all_weights;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if lid < s {
            row_sums[lid] += row_sums[lid + s];
            row_weights[lid] += row_weights[lid + s];
            row_all_sums[lid] += row_all_sums[lid + s];
            row_all_weights[lid] += row_all_weights[lid + s];
        }
        workgroupBarrier();
    }
    // The visible spots, else (the dark) every spot.
    if lid == 0u {
        let any = row_weights[0] > 0.0;
        reading[0] = select(row_all_sums[0], row_sums[0], any);
        reading[1] = select(row_all_weights[0], row_weights[0], any);
    }
}
