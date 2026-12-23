// VOXELDUST PATCH (WESL since the move to Bevy 0.20): this module is `bevy_pbr::atmosphere::cloud_shadow`.
import package::atmosphere::types::CloudShadow;

// VOXELDUST PATCH (the clouds' shadow, 2026-10-26; ruling B132): the clouds' optical depth toward the sun over a point,
// read from their Beer shadow map (takram's three-clouds, MIT, © 2024 Shota Matsuda — `readShadowOpticalDepth`). The
// cascades are concentric squares round the eye's foot on the plane across the sun, finest first. `p` planet-centred in
// render axes, metres; `offset` the metres toward the sun already marched by the caller. Nought with no map, past the map,
// or where the map's top is behind the point.
fn cloud_shadow_optical_depth(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    offset: f32,
) -> f32 {
    return cloud_shadow_column_read(shadow, map, map_sampler, p, offset, true).x;
}

// VOXELDUST PATCH (ruling B153, 2026-10-28): the share of a cascade's half width where the next, coarser cascade takes over
// smoothly — no ring where the shadows coarsen.
const CLOUD_SHADOW_BAND: f32 = 0.2;

// VOXELDUST PATCH (ruling B151, 2026-10-28; its cascade by ruling B153): the same reading and, beside it, the whole column's
// optical depth along the line toward the sun at the point's texel: the texel's MEAN LIGHT as a depth, the ground's. THE CASCADE is the finest whose square holds the point's own place on the plane across
// the sun (its line toward the sun is all a texel holds), so a square needs no margin for the layers over its ground; in the
// outer band of a square the next one takes over smoothly.
fn cloud_shadow_column(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    offset: f32,
) -> vec2<f32> {
    return cloud_shadow_column_read(shadow, map, map_sampler, p, offset, false).xy;
}

// VOXELDUST PATCH (2026-12-22): THE CLOUD A POINT STANDS IN, for the clouds' own light — x the depth beyond the point along its
// line toward the sun, y the whole column of the texel's clouds (the geometric mean over its lines that met cloud): the slab
// the two-stream law lights the cloud by. The mean light's depth (`cloud_shadow_column`) falls to a few as soon as a texel
// holds a little clear sky, however deep its clouds are.
fn cloud_shadow_cloud(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    offset: f32,
) -> vec2<f32> {
    return cloud_shadow_column_read(shadow, map, map_sampler, p, offset, false).zw;
}

// VOXELDUST PATCH (2026-12-22): THE LIGHT THE CLOUDS PASS to a level ground at `p` under a sun `mu0` over it, shares of the
// beam's flux — x the beam left, y the diffuse light: the texel's clear share passes the beam whole, its clouds the slab's
// diffuse light by their OWN column. MEASURED on the clouds' own columns, texels of 20 m to 6 km against each column's own light:
// within a twenty-fifth at every size, where the slab as deep as the texel's mean light passed 1.2–1.36 times the truth under a
// deck as soon as a texel held several clouds — so the ground under one deck brightened as the eye rose.
fn cloud_shadow_ground_light(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    mu0: f32,
) -> vec2<f32> {
    let read = cloud_shadow_column_read(shadow, map, map_sampler, p, 0.0, true);
    let beam = exp(-read.x);
    let cloudy = clamp((1.0 - beam) / max(1.0 - exp(-read.z), 1.0e-6), 0.0, 1.0);
    return vec2<f32>(beam, cloudy * cloud_diffuse_transmittance(read.z, mu0, shadow.droplet_g));
}

// Both readings (x, y the mean light's; z, w the clouds' own), `smooth` by the cubic B-spline (the ground's: VOXELDUST PATCH, 2026-10-31, the owner on the shadows
// from the ground: "still squared" — a bilinear read's contours turn in each texel, so a shadow's edge ran in the map's
// stairs where a texel spans several pixels; the B-spline's are smooth, at a texel's softening, about the star's own
// penumbra at the nearest cascade) or bilinear (the clouds' march, whose reads are integrated along each ray).
fn cloud_shadow_column_read(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    offset: f32,
    smooth_read: bool,
) -> vec4<f32> {
    if shadow.count == 0u {
        return vec4<f32>(0.0);
    }
    // The map's rays began where the shadowing layers' top meets the line toward the sun.
    let top = shadow.bottom_radius + shadow.top_height;
    let b = dot(p, shadow.sun.xyz);
    let disc = b * b - (dot(p, p) - top * top);
    if disc < 0.0 {
        return vec4<f32>(0.0);
    }
    let to_top = -b + sqrt(disc);
    if to_top <= 0.0 {
        return vec4<f32>(0.0);
    }
    // The finest square holding the point, inside its edge by the read's reach (half a texel bilinear, two the B-spline's).
    let inner = 0.5 - select(0.5, 2.0, smooth_read) / f32(textureDimensions(map).x);
    var cascade = shadow.count;
    var q = vec2<f32>(0.0);
    for (var i = 0u; i < shadow.count; i++) {
        let square = shadow.cascades[i];
        // The point where the cloud now over `p` stood when this cascade was marched (the clouds' drift since then).
        let d = p - shadow.shift[i].xyz - square.xyz;
        q = vec2<f32>(dot(d, shadow.right.xyz), -dot(d, shadow.up.xyz)) / (2.0 * square.w);
        if max(abs(q.x), abs(q.y)) < inner {
            cascade = i;
            break;
        }
    }
    if cascade == shadow.count {
        return vec4<f32>(0.0);
    }
    let here = cloud_shadow_texel(map, map_sampler, q + 0.5, cascade, to_top, offset, smooth_read);
    let edge = max(abs(q.x), abs(q.y)) / inner;
    let next = smoothstep(1.0 - CLOUD_SHADOW_BAND, 1.0, edge);
    if next <= 0.0 || cascade + 1u >= shadow.count {
        return here;
    }
    let square = shadow.cascades[cascade + 1u];
    let d = p - shadow.shift[cascade + 1u].xyz - square.xyz;
    let q_next = vec2<f32>(dot(d, shadow.right.xyz), -dot(d, shadow.up.xyz)) / (2.0 * square.w);
    let there = cloud_shadow_texel(map, map_sampler, q_next + 0.5, cascade + 1u, to_top, offset, smooth_read);
    return mix(here, there, next);
}

// One cascade's reading at `uv`: the depth beyond the point and the whole column, the mean light's (xy) and the clouds' own (zw).
// r: the front's distance from the top, KILOMETRES (a low sun's front past 65 km stays inside a half float); g: the clouds' mean
// extinction; b: the texel's mean light as an optical depth; a: its clouds' own column.
fn cloud_shadow_texel(
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    uv: vec2<f32>,
    cascade: u32,
    to_top: f32,
    offset: f32,
    smooth_read: bool,
) -> vec4<f32> {
    var texel = textureSampleLevel(map, map_sampler, uv, cascade, 0.0);
    if smooth_read {
        texel = cloud_shadow_bspline(map, map_sampler, uv, cascade);
    }
    let to_front = max(0.0, to_top - offset - texel.r * 1000.0);
    let through = texel.g * to_front;
    return vec4<f32>(min(texel.b, through), texel.b, min(texel.a, through), texel.a);
}

// THE CUBIC B-SPLINE READ of a layer at `uv` from four bilinear taps (Sigg & Hadwiger 2005, GPU Gems 2 ch. 20): each pair of
// the 4 × 4 texels' weights folded into one tap between them.
fn cloud_shadow_bspline(map: texture_2d_array<f32>, map_sampler: sampler, uv: vec2<f32>, layer: u32) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(map));
    let at = uv * size - 0.5;
    let cell = floor(at);
    let f = at - cell;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    let w1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
    let w2 = (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0;
    let w3 = f3 / 6.0;
    let s0 = w0 + w1;
    let s1 = w2 + w3;
    let a = (cell - 0.5 + w1 / s0) / size;
    let b = (cell + 1.5 + w3 / s1) / size;
    return s0.y * (s0.x * textureSampleLevel(map, map_sampler, a, layer, 0.0)
            + s1.x * textureSampleLevel(map, map_sampler, vec2<f32>(b.x, a.y), layer, 0.0))
        + s1.y * (s0.x * textureSampleLevel(map, map_sampler, vec2<f32>(a.x, b.y), layer, 0.0)
            + s1.x * textureSampleLevel(map, map_sampler, b, layer, 0.0));
}

// VOXELDUST PATCH (rulings B151, B153, B157, 2026-10-28): THE CLOUD SLAB'S LAW, one source for the clouds' own light and the
// ground's under them. A cloud column is a conservative plane-parallel slab of water droplets of asymmetry `g` (the
// droplets' phase's mean cosine, the statement's `droplet_g`; ruling B157) under the δ-Eddington two-stream solution (Meador
// & Weaver 1980, the Eddington case; Joseph, Wiscombe & Weinman 1976's δ scaling, the forward peak `g²` left in the beam).

// The slab's reflectance (its whole flux back up, a share of the beam's) for a column `column` deep along the beam (optical,
// unscaled) under a sun `mu0` over the local up.
fn cloud_slab_reflectance(column: f32, mu0: f32, g: f32) -> f32 {
    let f = g * g;
    let g_d = g / (1.0 + g);
    let gamma = 0.75 * (1.0 - g_d);
    let gamma3 = (2.0 - 3.0 * g_d * mu0) / 4.0;
    let tau = (1.0 - f) * column * mu0;
    return (gamma * tau + (gamma3 - gamma * mu0) * (1.0 - exp(-(1.0 - f) * column))) / (1.0 + gamma * tau);
}

// ★ THE LIGHT A CLOUD PASSES TO THE GROUND AS DIFFUSE LIGHT (ruling B153), a share of the beam's flux: the slab's whole
// transmission (one less its reflectance — a conservative slab absorbs nothing) less the Beer beam the shadow already keeps
// (`e^−column`, the forward peak with it). Nought with no cloud; at τ 30 overhead about a quarter of the sun.
fn cloud_diffuse_transmittance(column: f32, mu0: f32, g: f32) -> f32 {
    return max(1.0 - cloud_slab_reflectance(column, mu0, g) - exp(-column), 0.0);
}
