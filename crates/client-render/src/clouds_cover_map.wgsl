// ★ THE COVER MAP'S BAKE (ruling B153): over the eye's visible cap, an azimuthal equidistant square round the eye's foot,
// each texel the place's own cover as it stands now (the climate's cover drawn through the drifting parent field, under the
// storms) and the climate's wind there — the field the march and the shadow map then read in one fetch, carried by that
// wind until the next bake (`clouds_media.wgsl`'s `local_cover`). Texels past the cap's disc a texel are left at nought.

#import vd_clouds::media::{cover_map, place_cover, climate_wind}

@group(0) @binding(55) var cover_map_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn bake_cover_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(cover_map_out);
    if any(id.xy >= size) {
        return;
    }
    // The texel's place on the cap: its share of the radius and its bearing round the centre.
    let q = ((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size) - 0.5) * 2.0;
    let r = length(q);
    if r > 1.0 + 2.0 / f32(size.x) {
        textureStore(cover_map_out, id.xy, vec4<f32>(0.0));
        return;
    }
    let alpha = r * cover_map.reach.x;
    let bearing = select(vec2<f32>(0.0), q / r, r > 0.0);
    let n = normalize(
        cover_map.centre.xyz * cos(alpha) + (cover_map.east.xyz * bearing.x + cover_map.north.xyz * bearing.y) * sin(alpha),
    );
    textureStore(cover_map_out, id.xy, vec4<f32>(place_cover(n * cover_map.reach.w), climate_wind(n)));
}
