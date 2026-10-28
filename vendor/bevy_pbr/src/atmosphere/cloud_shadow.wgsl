#define_import_path bevy_pbr::atmosphere::cloud_shadow

#import bevy_pbr::atmosphere::types::CloudShadow

// VOXELDUST PATCH (the clouds' shadow, 2026-10-26; ruling B132): the clouds' optical depth toward the sun over a point,
// read from their Beer shadow map (takram's three-clouds, MIT, © 2024 Shota Matsuda — `readShadowOpticalDepth`). The
// cascades are concentric squares round the eye's foot, each holding every point within its split of the foot along the
// ground at any height of the eye, so the cascade is chosen by that distance (takram chooses by the view's depth over squares
// fitted to the view's frustum, which every turn of the head moves). `p` and `eye` planet-centred in render axes, metres; `offset` the metres toward the sun already
// marched by the caller. Nought with no map, past the map, or where the map's top is behind the point.
fn cloud_shadow_optical_depth(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    eye: vec3<f32>,
    offset: f32,
) -> f32 {
    return cloud_shadow_column(shadow, map, map_sampler, p, eye, offset).x;
}

// VOXELDUST PATCH (ruling B151, 2026-10-28): the same reading and, beside it, the whole column's optical depth along the line
// toward the sun at the point's texel (the map's largest depth and its tail) — the slab the two-stream law lights the cloud by.
fn cloud_shadow_column(
    shadow: CloudShadow,
    map: texture_2d_array<f32>,
    map_sampler: sampler,
    p: vec3<f32>,
    eye: vec3<f32>,
    offset: f32,
) -> vec2<f32> {
    if shadow.count == 0u {
        return vec2<f32>(0.0);
    }
    // The point's distance from the eye's foot along the ground: its offset from the eye less its part along the eye's up.
    let up = normalize(eye);
    let from_eye = p - eye;
    let distance = length(from_eye - up * dot(from_eye, up));
    if distance >= shadow.splits[shadow.count - 1u] {
        return vec2<f32>(0.0);
    }
    var cascade = 0u;
    for (var i = 0u; i + 1u < shadow.count; i++) {
        if distance >= shadow.splits[i] {
            cascade = i + 1u;
        }
    }
    let square = shadow.cascades[cascade];
    let d = p - square.xyz;
    let uv = vec2<f32>(dot(d, shadow.right.xyz), -dot(d, shadow.up.xyz)) / (2.0 * square.w) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return vec2<f32>(0.0);
    }
    // The map's rays began where the shadowing layers' top meets the line toward the sun.
    let top = shadow.bottom_radius + shadow.top_height;
    let b = dot(p, shadow.sun.xyz);
    let disc = b * b - (dot(p, p) - top * top);
    if disc < 0.0 {
        return vec2<f32>(0.0);
    }
    let to_top = -b + sqrt(disc);
    if to_top <= 0.0 {
        return vec2<f32>(0.0);
    }
    // r: the front's distance from the top, KILOMETRES (a low sun's front past 65 km stays inside a half float); g: the mean
    // extinction; b: the largest optical depth; a: its tail.
    let texel = textureSampleLevel(map, map_sampler, uv, cascade, 0.0);
    let to_front = max(0.0, to_top - offset - texel.r * 1000.0);
    return vec2<f32>(min(texel.b + texel.a, texel.g * to_front), texel.b + texel.a);
}
