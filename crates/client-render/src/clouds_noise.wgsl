// ★ THE CLOUDS' TEXTURES (ruling B132): takram's three-clouds' four procedural textures (MIT, © 2024 Shota Matsuda;
// `three-geospatial/packages/clouds/src/shaders/{localWeather,cloudShape,cloudShapeDetail,turbulence}.frag`;
// THIRD_PARTY_NOTICES.md), generated once on the card as theirs are: the local weather (512², R the low layer's coverage, G
// the mid layer's, B the high layer's), the shape (128³, Perlin–Worley), the shape's detail (32³, a Worley fbm) and the
// turbulence (128², a curl of Perlin noise). Their noises as takram carries them: GLM's periodic Perlin noise (MIT, © 2005
// G-Truc Creation) and the tileable Worley noise of Sébastien Hillaire's TileableVolumeNoise (MIT, © 2017). A volume's
// single channel stands in red (core WebGPU writes no r8unorm from a compute stage).

@group(0) @binding(0) var out3d: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var out2d: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var in2d: texture_2d<f32>;
@group(0) @binding(3) var in3d: texture_3d<f32>;

// GLSL's `mod`: the floor's remainder (WGSL's `%` truncates).
fn gmod4(x: vec4<f32>, y: vec4<f32>) -> vec4<f32> {
    return x - y * floor(x / y);
}

fn gmod3(x: vec3<f32>, y: vec3<f32>) -> vec3<f32> {
    return x - y * floor(x / y);
}

fn mod289(x: vec4<f32>) -> vec4<f32> {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn permute(v: vec4<f32>) -> vec4<f32> {
    return mod289((v * 34.0 + 1.0) * v);
}

fn taylor_inv_sqrt(r: vec4<f32>) -> vec4<f32> {
    return 1.79284291400159 - 0.85373472095314 * r;
}

fn fade4(v: vec4<f32>) -> vec4<f32> {
    return v * v * v * (v * (v * 6.0 - 15.0) + 10.0);
}

// The four gradients a permuted corner set picks (GLM's `perlin(vec4, vec4)`, one of its four blocks).
struct Grads {
    x: vec4<f32>,
    y: vec4<f32>,
    z: vec4<f32>,
    w: vec4<f32>,
}

fn grads(ixy: vec4<f32>) -> Grads {
    var gx = ixy / 7.0;
    var gy = floor(gx) / 7.0;
    var gz = floor(gy) / 6.0;
    gx = fract(gx) - 0.5;
    gy = fract(gy) - 0.5;
    gz = fract(gz) - 0.5;
    let gw = vec4<f32>(0.75) - abs(gx) - abs(gy) - abs(gz);
    let sw = step(gw, vec4<f32>(0.0));
    gx -= sw * (step(vec4<f32>(0.0), gx) - 0.5);
    gy -= sw * (step(vec4<f32>(0.0), gy) - 0.5);
    return Grads(gx, gy, gz, gw);
}

fn corner(g: Grads, i: u32) -> vec4<f32> {
    return vec4<f32>(g.x[i], g.y[i], g.z[i], g.w[i]);
}

// ★ CLASSIC PERLIN NOISE, PERIODIC (GLM): `rep` the period on each axis.
fn perlin(position: vec4<f32>, rep: vec4<f32>) -> f32 {
    let pi0 = gmod4(floor(position), rep);
    let pi1 = gmod4(pi0 + 1.0, rep);
    let pf0 = fract(position);
    let pf1 = pf0 - 1.0;
    let ix = vec4<f32>(pi0.x, pi1.x, pi0.x, pi1.x);
    let iy = vec4<f32>(pi0.y, pi0.y, pi1.y, pi1.y);
    let ixy = permute(permute(ix) + iy);
    let ixy0 = permute(ixy + vec4<f32>(pi0.z));
    let ixy1 = permute(ixy + vec4<f32>(pi1.z));
    let g00 = grads(permute(ixy0 + vec4<f32>(pi0.w)));
    let g01 = grads(permute(ixy0 + vec4<f32>(pi1.w)));
    let g10 = grads(permute(ixy1 + vec4<f32>(pi0.w)));
    let g11 = grads(permute(ixy1 + vec4<f32>(pi1.w)));
    var g0000 = corner(g00, 0u);
    var g1000 = corner(g00, 1u);
    var g0100 = corner(g00, 2u);
    var g1100 = corner(g00, 3u);
    var g0001 = corner(g01, 0u);
    var g1001 = corner(g01, 1u);
    var g0101 = corner(g01, 2u);
    var g1101 = corner(g01, 3u);
    var g0010 = corner(g10, 0u);
    var g1010 = corner(g10, 1u);
    var g0110 = corner(g10, 2u);
    var g1110 = corner(g10, 3u);
    var g0011 = corner(g11, 0u);
    var g1011 = corner(g11, 1u);
    var g0111 = corner(g11, 2u);
    var g1111 = corner(g11, 3u);
    let norm00 = taylor_inv_sqrt(vec4<f32>(dot(g0000, g0000), dot(g0100, g0100), dot(g1000, g1000), dot(g1100, g1100)));
    g0000 *= norm00.x;
    g0100 *= norm00.y;
    g1000 *= norm00.z;
    g1100 *= norm00.w;
    let norm01 = taylor_inv_sqrt(vec4<f32>(dot(g0001, g0001), dot(g0101, g0101), dot(g1001, g1001), dot(g1101, g1101)));
    g0001 *= norm01.x;
    g0101 *= norm01.y;
    g1001 *= norm01.z;
    g1101 *= norm01.w;
    let norm10 = taylor_inv_sqrt(vec4<f32>(dot(g0010, g0010), dot(g0110, g0110), dot(g1010, g1010), dot(g1110, g1110)));
    g0010 *= norm10.x;
    g0110 *= norm10.y;
    g1010 *= norm10.z;
    g1110 *= norm10.w;
    let norm11 = taylor_inv_sqrt(vec4<f32>(dot(g0011, g0011), dot(g0111, g0111), dot(g1011, g1011), dot(g1111, g1111)));
    g0011 *= norm11.x;
    g0111 *= norm11.y;
    g1011 *= norm11.z;
    g1111 *= norm11.w;
    let n0000 = dot(g0000, pf0);
    let n1000 = dot(g1000, vec4<f32>(pf1.x, pf0.y, pf0.z, pf0.w));
    let n0100 = dot(g0100, vec4<f32>(pf0.x, pf1.y, pf0.z, pf0.w));
    let n1100 = dot(g1100, vec4<f32>(pf1.x, pf1.y, pf0.z, pf0.w));
    let n0010 = dot(g0010, vec4<f32>(pf0.x, pf0.y, pf1.z, pf0.w));
    let n1010 = dot(g1010, vec4<f32>(pf1.x, pf0.y, pf1.z, pf0.w));
    let n0110 = dot(g0110, vec4<f32>(pf0.x, pf1.y, pf1.z, pf0.w));
    let n1110 = dot(g1110, vec4<f32>(pf1.x, pf1.y, pf1.z, pf0.w));
    let n0001 = dot(g0001, vec4<f32>(pf0.x, pf0.y, pf0.z, pf1.w));
    let n1001 = dot(g1001, vec4<f32>(pf1.x, pf0.y, pf0.z, pf1.w));
    let n0101 = dot(g0101, vec4<f32>(pf0.x, pf1.y, pf0.z, pf1.w));
    let n1101 = dot(g1101, vec4<f32>(pf1.x, pf1.y, pf0.z, pf1.w));
    let n0011 = dot(g0011, vec4<f32>(pf0.x, pf0.y, pf1.z, pf1.w));
    let n1011 = dot(g1011, vec4<f32>(pf1.x, pf0.y, pf1.z, pf1.w));
    let n0111 = dot(g0111, vec4<f32>(pf0.x, pf1.y, pf1.z, pf1.w));
    let n1111 = dot(g1111, pf1);
    let f = fade4(pf0);
    let n_0w = mix(vec4<f32>(n0000, n1000, n0100, n1100), vec4<f32>(n0001, n1001, n0101, n1101), f.w);
    let n_1w = mix(vec4<f32>(n0010, n1010, n0110, n1110), vec4<f32>(n0011, n1011, n0111, n1111), f.w);
    let n_zw = mix(n_0w, n_1w, f.z);
    let n_yzw = mix(n_zw.xy, n_zw.zw, f.y);
    return 2.2 * mix(n_yzw.x, n_yzw.y, f.x);
}

// ★ PERLIN'S FBM (takram's `getPerlinNoise`): octaves at twice the frequency, half the weight each.
fn perlin_fbm(point: vec3<f32>, frequency: vec3<f32>, octaves: i32) -> f32 {
    var sum = 0.0;
    var weight_sum = 0.0;
    var weight = 1.0;
    var next = frequency;
    for (var i = 0; i < octaves; i++) {
        let p = vec4<f32>(point * next, 0.0);
        sum += perlin(p, vec4<f32>(next, 1.0)) * weight;
        weight_sum += weight;
        weight *= 0.5;
        next *= 2.0;
    }
    return sum / weight_sum;
}

fn hash(n: f32) -> f32 {
    return fract(sin(n + 1.951) * 43758.5453);
}

fn value_noise(x: vec3<f32>) -> f32 {
    let p = floor(x);
    var f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    let n = p.x + p.y * 57.0 + 113.0 * p.z;
    return mix(
        mix(mix(hash(n + 0.0), hash(n + 1.0), f.x), mix(hash(n + 57.0), hash(n + 58.0), f.x), f.y),
        mix(mix(hash(n + 113.0), hash(n + 114.0), f.x), mix(hash(n + 170.0), hash(n + 171.0), f.x), f.y),
        f.z,
    );
}

// ★ TILEABLE WORLEY NOISE (TileableVolumeNoise, as takram carries it): the squared distance to the nearest of each cell's
// points, the cell grid wrapped at `cell_count`, clamped to one.
fn worley(p: vec3<f32>, cell_count: f32) -> f32 {
    let cell = p * cell_count;
    var d = 1.0e10;
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            for (var z = -1; z <= 1; z++) {
                var tp = floor(cell) + vec3<f32>(f32(x), f32(y), f32(z));
                tp = cell - tp - value_noise(gmod3(tp, vec3<f32>(cell_count)));
                d = min(d, dot(tp, tp));
            }
        }
    }
    return clamp(d, 0.0, 1.0);
}

// The local weather's Worley fbm.
fn weather_worley_fbm(point: vec3<f32>, frequency0: f32, amplitude0: f32, lacunarity: f32, gain: f32, octaves: i32) -> f32 {
    var noise = 0.0;
    var frequency = frequency0;
    var amplitude = amplitude0;
    for (var i = 0; i < octaves; i++) {
        noise += amplitude * (1.0 - worley(point, frequency));
        frequency *= lacunarity;
        amplitude *= gain;
    }
    return noise;
}

// ★ THE LOCAL WEATHER (512²): the mid clouds (G), the low clouds less the mid (R), the high clouds (B).
@compute @workgroup_size(8, 8, 1)
fn local_weather(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out2d);
    if any(id.xy >= size) {
        return;
    }
    let point = vec3<f32>((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size), 0.0);
    let mid = smoothstep(1.0, 1.4, weather_worley_fbm(point + vec3<f32>(0.5), 8.0, 0.4, 2.0, 0.95, 4));
    let low = smoothstep(0.8, 1.4, weather_worley_fbm(point, 16.0, 0.4, 2.0, 0.95, 4));
    let high = smoothstep(-0.5, 0.5, perlin_fbm(point, vec3<f32>(6.0, 12.0, 1.0), 8));
    textureStore(out2d, id.xy, vec4<f32>(clamp(low - mid, 0.0, 1.0), mid, high, 1.0));
}

// The fbm of four Worley octaves, three ways (takram's `getWorleyFbm` in the shape's two volumes).
fn worley_octaves(point: vec3<f32>, cell_count: f32) -> f32 {
    let noise = vec4<f32>(
        1.0 - worley(point, cell_count * 1.0),
        1.0 - worley(point, cell_count * 2.0),
        1.0 - worley(point, cell_count * 4.0),
        1.0 - worley(point, cell_count * 8.0),
    );
    let fbm = vec3<f32>(
        dot(noise.xyz, vec3<f32>(0.625, 0.25, 0.125)),
        dot(noise.yzw, vec3<f32>(0.625, 0.25, 0.125)),
        dot(noise.zw, vec2<f32>(0.75, 0.25)),
    );
    return dot(fbm, vec3<f32>(0.625, 0.25, 0.125));
}

// The slice's point: the texel's centre on x and y, the slice's start on z (takram's `layer / size`).
fn slice_point(id: vec3<u32>, size: vec3<u32>) -> vec3<f32> {
    return vec3<f32>((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size.xy), f32(id.z) / f32(size.z));
}

// ★ THE SHAPE (128³): the Perlin–Worley eroded by the Worley fbm.
@compute @workgroup_size(4, 4, 4)
fn shape(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out3d);
    if any(id >= size) {
        return;
    }
    let point = slice_point(id, size);
    let perlin01 = clamp(perlin_fbm(point, vec3<f32>(8.0), 3), 0.0, 1.0);
    let cells = 4.0;
    let noise = vec3<f32>(
        1.0 - worley(point, cells * 2.0),
        1.0 - worley(point, cells * 8.0),
        1.0 - worley(point, cells * 14.0),
    );
    let fbm = dot(noise, vec3<f32>(0.625, 0.25, 0.125));
    let perlin_worley = fbm + perlin01 * (1.0 - fbm);
    let worley_fbm = worley_octaves(point, cells * 2.0);
    let value = (perlin_worley - (worley_fbm - 1.0)) / (1.0 - (worley_fbm - 1.0));
    textureStore(out3d, id, vec4<f32>(value, 0.0, 0.0, 1.0));
}

// ★ THE SHAPE'S DETAIL (32³): the Worley fbm.
@compute @workgroup_size(4, 4, 4)
fn shape_detail(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out3d);
    if any(id >= size) {
        return;
    }
    textureStore(out3d, id, vec4<f32>(worley_octaves(slice_point(id, size), 2.0), 0.0, 0.0, 1.0));
}

fn perlin3(point: vec3<f32>) -> f32 {
    return perlin_fbm(point, vec3<f32>(12.0), 3);
}

fn perlin3d(point: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        perlin3(point),
        perlin3(point.yzx + vec3<f32>(-19.1, 33.4, 47.2)),
        perlin3(point.zxy + vec3<f32>(74.2, -124.5, 99.4)),
    );
}

// ★ THE TURBULENCE (128²): the curl of three Perlin fields, mapped to [0, 1].
@compute @workgroup_size(8, 8, 1)
fn turbulence(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out2d);
    if any(id.xy >= size) {
        return;
    }
    let point = vec3<f32>((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size), 0.0);
    let delta = 0.1;
    let dx = vec3<f32>(delta, 0.0, 0.0);
    let dy = vec3<f32>(0.0, delta, 0.0);
    let dz = vec3<f32>(0.0, 0.0, delta);
    let px0 = perlin3d(point - dx);
    let px1 = perlin3d(point + dx);
    let py0 = perlin3d(point - dy);
    let py1 = perlin3d(point + dy);
    let pz0 = perlin3d(point - dz);
    let pz1 = perlin3d(point + dz);
    let curl = normalize(vec3<f32>(
        py1.z - py0.z - pz1.y + pz0.y,
        pz1.x - pz0.x - px1.z + px0.z,
        px1.y - px0.y - py1.x + py0.x,
    ) * (1.0 / (2.0 * delta)));
    textureStore(out2d, id.xy, vec4<f32>(0.5 * curl + 0.5, 1.0));
}

// ★ THE NEXT LEVEL of a 2D texture: the mean of the four texels under each.
@compute @workgroup_size(8, 8, 1)
fn downsample_2d(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out2d);
    if any(id.xy >= size) {
        return;
    }
    let base = vec2<i32>(id.xy) * 2;
    let sum = textureLoad(in2d, base, 0) + textureLoad(in2d, base + vec2<i32>(1, 0), 0)
        + textureLoad(in2d, base + vec2<i32>(0, 1), 0) + textureLoad(in2d, base + vec2<i32>(1, 1), 0);
    textureStore(out2d, id.xy, sum * 0.25);
}

// ★ A VOLUME'S LEVEL (2026-11-01): each texel the mean of the eight under it (the shadow map reads the shape and its detail
// at its texel's scale, `clouds_shadow.wgsl`).
@compute @workgroup_size(4, 4, 4)
fn downsample_3d(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out3d);
    if any(id >= size) {
        return;
    }
    let base = vec3<i32>(id) * 2;
    var sum = vec4<f32>(0.0);
    for (var k = 0; k < 8; k++) {
        sum += textureLoad(in3d, base + vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1), 0);
    }
    textureStore(out3d, id, sum * 0.125);
}
