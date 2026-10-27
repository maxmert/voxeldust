#define_import_path vd_clouds::media

// ★ THE CLOUDS' WEATHER AND MEDIUM (ruling B132; takram's three-clouds, MIT, © 2024 Shota Matsuda — `clouds.glsl`'s
// `sampleWeather`, `sampleMedia` and their helpers, `core/cubeSphere`'s relaxed coordinates; THIRD_PARTY_NOTICES.md): one
// module the clouds' march (`clouds_march.wgsl`) and their Beer shadow map's march (`clouds_shadow.wgsl`) both read, with
// takram's defaults. Every place in the PLANET'S frame, planet-centred, metres.

@group(0) @binding(21) var shape_tex: texture_3d<f32>;
@group(0) @binding(22) var linear_repeat: sampler;
@group(0) @binding(25) var shape_detail_tex: texture_3d<f32>;
@group(0) @binding(26) var local_weather_tex: texture_2d<f32>;
@group(0) @binding(27) var turbulence_tex: texture_2d<f32>;
// ★ THE CLIMATE'S COVER (C1, ruling B133): the year's cloud cover of the planet's climate cells, an even latitude–longitude
// texture (the climate grid's, south at the first row), longitude repeating and latitude clamped; and the coverage that
// draws a cover (`clouds_cover.wgsl`: by the cover across, by the weather's level down; the low layer's in x, the middle
// layer's in y).
@group(0) @binding(33) var cover_tex: texture_2d<f32>;
@group(0) @binding(34) var cover_sampler: sampler;
@group(0) @binding(35) var coverage_lut: texture_2d<f32>;

// ★ TAKRAM'S DEFAULTS. The effect's: the coverage, the textures' repeats, the turbulence's displacement, the medium.
const COVERAGE: f32 = 0.3;
const LOCAL_WEATHER_REPEAT: vec2<f32> = vec2<f32>(100.0);
const SHAPE_REPEAT: vec3<f32> = vec3<f32>(3.0e-4);
const SHAPE_DETAIL_REPEAT: vec3<f32> = vec3<f32>(6.0e-3);
const TURBULENCE_REPEAT: vec2<f32> = vec2<f32>(20.0);
const TURBULENCE_DISPLACEMENT: f32 = 350.0;
const SCATTERING_COEFFICIENT: f32 = 1.0;
const ABSORPTION_COEFFICIENT: f32 = 0.0;
// The layers (`CloudLayers.DEFAULT`, packed as `updateCloudLayerUniforms` packs them; the fourth layer empty).
const MIN_LAYER_HEIGHTS: vec4<f32> = vec4<f32>(750.0, 1000.0, 7500.0, 0.0);
const MAX_LAYER_HEIGHTS: vec4<f32> = vec4<f32>(1400.0, 2200.0, 8000.0, 0.0);
const MIN_INTERVAL_HEIGHTS: vec3<f32> = vec3<f32>(0.0, 2200.0, 0.0);
const MAX_INTERVAL_HEIGHTS: vec3<f32> = vec3<f32>(750.0, 7500.0, 0.0);
const DENSITY_SCALES: vec4<f32> = vec4<f32>(0.2, 0.2, 0.003, 0.2);
const SHAPE_AMOUNTS: vec4<f32> = vec4<f32>(1.0, 1.0, 0.4, 1.0);
const SHAPE_DETAIL_AMOUNTS: vec4<f32> = vec4<f32>(1.0, 1.0, 0.0, 1.0);
const WEATHER_EXPONENTS: vec4<f32> = vec4<f32>(1.0);
const SHAPE_ALTERING_BIASES: vec4<f32> = vec4<f32>(0.35);
const COVERAGE_FILTER_WIDTHS: vec4<f32> = vec4<f32>(0.6, 0.6, 0.5, 0.6);
const DENSITY_EXP_TERMS: vec4<f32> = vec4<f32>(0.0);
const DENSITY_EXPONENTS: vec4<f32> = vec4<f32>(0.0);
const DENSITY_LINEAR_TERMS: vec4<f32> = vec4<f32>(0.75);
const DENSITY_CONSTANT_TERMS: vec4<f32> = vec4<f32>(0.25);
const MIN_HEIGHT: f32 = 750.0;
const MAX_HEIGHT: f32 = 8000.0;
// The local weather's size, texels a side.
const WEATHER_SIZE: f32 = 512.0;

const TWO_PI: f32 = 6.283185307179586;
const PI_MEDIA: f32 = 3.14159265358979;

// ★ THE CLIMATE'S COVER at a place (`position` in the planet's frame): the climate cells' year cover, between their centres.
fn climate_cover(position: vec3<f32>) -> f32 {
    let n = normalize(position);
    let lat = asin(clamp(n.z, -1.0, 1.0));
    let lon = atan2(n.y, n.x);
    return textureSampleLevel(cover_tex, cover_sampler, vec2<f32>(lon / TWO_PI + 1.0, lat / PI_MEDIA + 0.5), 0.0).r;
}

// ★ EACH LAYER'S COVERAGE at a place and a weather level (under `TAKRAM_COVER`, the interim of ruling B134, takram's own): the low and the middle layer's from the climate's cover there
// through the coverage table (so the drawn cover is the climate's), the high thin layer at takram's own coverage where the
// climate holds any cloud field (its own law is the weather step's), the fourth empty.
fn layer_coverage(position: vec3<f32>, mip_level: f32) -> vec4<f32> {
#ifdef TAKRAM_COVER
    // ★ THE INTERIM (ruling B134): takram's one coverage everywhere until the cloud layer's humidity lands; the climate's
    // cover under `VD_CLOUDS_CLIMATE_COVER=1`.
    return vec4<f32>(COVERAGE);
#endif
    let levels = vec2<f32>(textureDimensions(coverage_lut));
    let at = vec2<f32>(
        (climate_cover(position) * (levels.x - 1.0) + 0.5) / levels.x,
        (mip_level + 0.5) / levels.y,
    );
    let low_mid = textureSampleLevel(coverage_lut, cover_sampler, at, 0.0).xy;
    let any_field = f32(textureDimensions(cover_tex).x > 1u);
    return vec4<f32>(low_mid, COVERAGE * any_field, 0.0);
}

// takram's `remapClamped(x, a, b)`; an empty layer's range (a = b) reads as GLSL's x / 0 does, saturated.
fn remap_clamped(x: f32, a: f32, b: f32) -> f32 {
    let d = b - a;
    return clamp((x - a) / select(d, 1.0e-6, d == 0.0), 0.0, 1.0);
}

fn remap_clamped4(x: vec4<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let d = b - a;
    return clamp((x - a) / select(d, vec4<f32>(1.0e-6), d == vec4<f32>(0.0)), vec4<f32>(0.0), vec4<f32>(1.0));
}

// ★ THE WEATHER ON THE PLANET'S PLANES (step K5): takram's cube-sphere coordinates (`getCubeSphereUv`, mathproofs 2005's
// relaxation, their "TODO: tile and fix seams") stretched the weather 1.6 times across a cube edge — MEASURED, the clouds
// stood in streaks across it from 60 km — and met their neighbour face's tiles at a seam. The weather is now read on the
// planet's two planes most square to the point (Quilez's biplanar mapping, 2017: the major and the median axis, weighted by
// how square each is, the minor one's weight nought, so the weights are continuous everywhere), each plane tiled at
// takram's own scale (a hundred tiles a quarter turn, their face centre's), and the two blended by Heitz & Neyret 2018's
// histogram-preserving operator (the samples' departures from the texture's own mean over the weights' length), so the
// blend keeps the noise's spread and no band of thinner cloud marks the planes' meeting. The stretch is at most √2 (an
// edge, where the two planes share the weight).
struct Globe {
    // The point's coordinates on the major and the median plane, in weather tiles.
    a: vec2<f32>,
    b: vec2<f32>,
    // Their weights, summing to one.
    weights: vec2<f32>,
}

const HALF_PI: f32 = 1.5707963267948966;
// The sine at which an axis's plane starts to weigh (1/√3: the cube's corner, where all three are equal).
const PLANE_ONSET: f32 = 0.5773503;
// The weights' sharpness (Quilez's 8).
const PLANE_SHARPNESS: f32 = 8.0;

// The two coordinates of `n` across `axis` (0: yz, 1: zx, 2: xy).
fn across_axis(n: vec3<f32>, axis: u32) -> vec2<f32> {
    switch axis {
        case 0u: {
            return n.yz;
        }
        case 1u: {
            return n.zx;
        }
        default: {
            return n.xy;
        }
    }
}

// `position` in the planet's frame.
fn globe(position: vec3<f32>) -> Globe {
    let n = normalize(position);
    let an = abs(n);
    let major = select(select(2u, 1u, an.y >= an.z), 0u, an.x >= an.y && an.x >= an.z);
    let minor = select(select(2u, 1u, an.y < an.z), 0u, an.x < an.y && an.x < an.z);
    let median = 3u - major - minor;
    let w = pow(
        clamp((vec2<f32>(an[major], an[median]) - PLANE_ONSET) / (1.0 - PLANE_ONSET), vec2<f32>(0.0), vec2<f32>(1.0)),
        vec2<f32>(PLANE_SHARPNESS),
    );
    let scale = LOCAL_WEATHER_REPEAT.x / HALF_PI;
    return Globe(across_axis(n, major) * scale, across_axis(n, median) * scale, w / max(w.x + w.y, 1.0e-20));
}

// ★ A TILED TEXTURE ON THE GLOBE: its two planes' samples at `repeat` tiles a weather tile, blended keeping the texture's
// mean (its coarsest level) and its spread.
fn on_globe(tex: texture_2d<f32>, g: Globe, repeat: f32, level: f32) -> vec4<f32> {
    let mean = textureSampleLevel(tex, linear_repeat, vec2<f32>(0.5), f32(textureNumLevels(tex) - 1u));
    let a = textureSampleLevel(tex, linear_repeat, g.a * repeat, level) - mean;
    let b = textureSampleLevel(tex, linear_repeat, g.b * repeat, level) - mean;
    return mean + (a * g.weights.x + b * g.weights.y) / max(length(g.weights), 1.0e-6);
}

fn inside_layer_intervals(height: f32) -> bool {
    let inside = (vec3<f32>(height) > MIN_INTERVAL_HEIGHTS) & (vec3<f32>(height) < MAX_INTERVAL_HEIGHTS);
    return any(inside);
}

struct WeatherSample {
    height_fraction: vec4<f32>,
    density: vec4<f32>,
}

// A semicircle over each layer's normalized height, so the clouds round toward their tops.
fn shape_altering(height_fraction: vec4<f32>, bias: vec4<f32>) -> vec4<f32> {
    let biased = pow(height_fraction, bias);
    let x = clamp(biased * 2.0 - 1.0, vec4<f32>(-1.0), vec4<f32>(1.0));
    return 1.0 - x * x;
}

// `layer_mask` keeps the layers whose clouds are counted (takram's shadow layer mask in the shadow's march; all of them in
// the march).
fn sample_weather(g: Globe, height: f32, mip_level: f32, layer_mask: vec4<f32>, coverage: vec4<f32>) -> WeatherSample {
    var weather: WeatherSample;
    weather.height_fraction = remap_clamped4(vec4<f32>(height), MIN_LAYER_HEIGHTS, MAX_LAYER_HEIGHTS);
    let local_weather = pow(
        clamp(on_globe(local_weather_tex, g, 1.0, mip_level), vec4<f32>(0.0), vec4<f32>(1.0)),
        WEATHER_EXPONENTS,
    ) * layer_mask;
    let height_scale = shape_altering(weather.height_fraction, SHAPE_ALTERING_BIASES);
    // The coverage's modulation of the weather (takram after Skybolt's idea), each layer's own (C1).
    let factor = 1.0 - coverage * height_scale;
    weather.density = remap_clamped4(
        mix(local_weather, vec4<f32>(1.0), COVERAGE_FILTER_WIDTHS),
        factor,
        factor + COVERAGE_FILTER_WIDTHS,
    );
    return weather;
}

fn layer_density(height_fraction: vec4<f32>) -> vec4<f32> {
    return DENSITY_EXP_TERMS * exp(DENSITY_EXPONENTS * height_fraction) + DENSITY_LINEAR_TERMS * height_fraction
        + DENSITY_CONSTANT_TERMS;
}

struct MediaSample {
    weight: vec4<f32>,
    scattering: f32,
    extinction: f32,
}

// `position` planet-centred in the PLANET'S frame, metres.
fn sample_media(weather: WeatherSample, position: vec3<f32>, g: Globe, mip_level: f32, jitter: f32) -> MediaSample {
    var density = weather.density;
    let turbulence = TURBULENCE_DISPLACEMENT
        * (on_globe(turbulence_tex, g, TURBULENCE_REPEAT.x, 0.0).rgb * 2.0 - 1.0)
        * dot(density, remap_clamped4(weather.height_fraction, vec4<f32>(0.3), vec4<f32>(0.0)));
    let shape = textureSampleLevel(shape_tex, linear_repeat, (position + turbulence) * SHAPE_REPEAT, 0.0).r;
    density = remap_clamped4(density, vec4<f32>(1.0 - shape) * SHAPE_AMOUNTS, vec4<f32>(1.0));
    if mip_level * 0.5 + (jitter - 0.5) * 0.5 < 0.5 {
        let detail = textureSampleLevel(shape_detail_tex, linear_repeat, (position + turbulence) * SHAPE_DETAIL_REPEAT, 0.0).r;
        // Fluffy at the top and whippy at the bottom.
        var modifier = mix(
            vec4<f32>(pow(detail, 6.0)),
            vec4<f32>(1.0 - detail),
            remap_clamped4(weather.height_fraction, vec4<f32>(0.2), vec4<f32>(0.4)),
        );
        modifier = mix(vec4<f32>(0.0), modifier, SHAPE_DETAIL_AMOUNTS);
        density = remap_clamped4(density * 2.0, modifier * 0.5, vec4<f32>(1.0));
    }
    density = clamp(density * DENSITY_SCALES * layer_density(weather.height_fraction), vec4<f32>(0.0), vec4<f32>(1.0));
    var media: MediaSample;
    let sum = density.x + density.y + density.z + density.w;
    media.weight = density / max(sum, 1.0e-12);
    media.scattering = sum * SCATTERING_COEFFICIENT;
    media.extinction = sum * ABSORPTION_COEFFICIENT + media.scattering;
    return media;
}
