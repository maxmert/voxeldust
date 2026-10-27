// ★ THE COVERAGE THAT DRAWS A COVER (C1, ruling B133): takram's weather draws a layer's cloud where `mix(w, 1, f) > 1 − c`
// at its widest height (`clouds_media.wgsl`'s `sample_weather`: the weather `w`, the coverage filter's width `f`, the
// coverage `c`), so the share of the ground under cloud is the share of the weather over `1 − c/(1 − f)`. This pass counts
// the weather texture's values at every level (the low layer's channel and the middle layer's) and writes, for each cover
// `C` from nought to one and each level, the coverage whose cloud covers exactly `C` of the ground: `c = (1 − f)(1 − q)`, `q`
// the weather's `(1 − C)` quantile. The march reads it at the climate's cover and its own weather level, so the drawn cover
// is the climate's at every distance (the design's CR2: a far, coarser level keeps the near cover).

#import vd_clouds::media::{local_weather_tex, COVERAGE_FILTER_WIDTHS}

@group(0) @binding(40) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(41) var lut_out: texture_storage_2d<rgba16float, write>;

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
            atomicAdd(&histogram[(l * 2u) * BINS + low], 1u);
            atomicAdd(&histogram[(l * 2u + 1u) * BINS + mid], 1u);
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
    var coverage = vec2<f32>(0.0);
    for (var channel = 0u; channel < 2u; channel++) {
        let base = (id.y * 2u + channel) * BINS;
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
    textureStore(lut_out, id.xy, vec4<f32>(coverage, 0.0, 1.0));
}
