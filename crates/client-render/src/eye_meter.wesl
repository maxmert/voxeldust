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
}

@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var<uniform> meter: Meter;
// The sum of the natural logs and the count of texels read.
@group(0) @binding(2) var<storage, read_write> reading: array<f32, 2>;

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
