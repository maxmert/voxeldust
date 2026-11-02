// ★ THE SKY'S LIGHT AT EVERY CLOUD (ruling B132, step K5; takram's three-clouds, MIT, © 2024 Shota Matsuda — their
// `getCloudsSunSkyIrradiance`, Bruneton's sun and sky irradiance at each sample's own place; THIRD_PARTY_NOTICES.md): the
// sky's light over a point at a height and under a sun's elevation, for every pair, so the march reads it at each sample —
// a cloud 200 km off under another sun's elevation, and a cloud seen from orbit. Each entry is the hemisphere over the point
// marched by the vendored air's own march (`raymarch_atmosphere`, the sky pass's), in four elevations and eight azimuths:
// a level surface's irradiance (∫L cosθ dω) — the table stands in for Bruneton's precomputed irradiance texture, which the
// vendored air does not build; takram reads it as it is for the ground and times 2π as a cloud's scalar irradiance.

import bevy_pbr::atmosphere::bindings::{atmosphere, settings, lights};
import bevy_pbr::atmosphere::functions::{raymarch_atmosphere, pixel_sky_distance, RAY_PIXEL_SKY};

@group(0) @binding(14) var sky_table: texture_storage_2d<rgba16float, write>;

// The table's rows: this many heights from the sea's sphere to its top.
const SKY_TABLE_HEIGHTS: u32 = 9u;
// The top row's height, metres: the highest cloud layer's top (`clouds_media.wesl`'s `MAX_HEIGHT`).
const SKY_TABLE_TOP_M: f32 = 8000.0;
const ELEVATIONS: u32 = 4u;
const AZIMUTHS: u32 = 8u;
const PI: f32 = 3.14159265358979;

fn sun_direction() -> vec3<f32> {
    if lights.n_directional_lights == 0u {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return lights.directional_lights[0].direction_to_light;
}

// A unit vector square to `v`.
fn square_to(v: vec3<f32>) -> vec3<f32> {
    let a = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(v.x) > 0.7);
    return normalize(cross(v, a));
}

@compute @workgroup_size(8, 8, 1)
fn sky_light_table(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(sky_table);
    if id.x >= size.x || id.y >= SKY_TABLE_HEIGHTS {
        return;
    }
    // The column: the sun's elevation's sine over the point, from −1 to 1. The row: the point's height.
    let mu_sun = (f32(id.x) + 0.5) / f32(size.x) * 2.0 - 1.0;
    let height = f32(id.y) / f32(SKY_TABLE_HEIGHTS - 1u) * SKY_TABLE_TOP_M;
    let sun = sun_direction();
    let up = mu_sun * sun + sqrt(max(1.0 - mu_sun * mu_sun, 0.0)) * square_to(sun);
    let across = square_to(up);
    let along = cross(up, across);
    let position = up * (atmosphere.inner_radius + height);
    let r = length(position);
    var level = vec3<f32>(0.0);
    let d_el = 0.5 * PI / f32(ELEVATIONS);
    let d_az = 2.0 * PI / f32(AZIMUTHS);
    for (var e = 0u; e < ELEVATIONS; e++) {
        let el = (f32(e) + 0.5) * d_el;
        for (var a = 0u; a < AZIMUTHS; a++) {
            let az = (f32(a) + 0.5) * d_az;
            let direction = up * sin(el) + (across * cos(az) + along * sin(az)) * cos(el);
            let marched = raymarch_atmosphere(
                position,
                direction,
                pixel_sky_distance(r, sin(el)),
                settings.sky_max_samples,
                vec2<f32>(0.0),
                RAY_PIXEL_SKY,
            );
            let solid_angle = cos(el) * d_el * d_az;
            level += marched.inscattering * solid_angle * sin(el);
        }
    }
    textureStore(sky_table, vec2<u32>(id.x, id.y), vec4<f32>(level, 1.0));
}
