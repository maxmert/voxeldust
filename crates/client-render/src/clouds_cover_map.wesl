// ★ THE COVER MAP'S BAKE (ruling B153): over the eye's visible cap, an azimuthal equidistant square round the eye's foot,
// each texel the place's own cover as it stands now (the climate's cover drawn through the drifting parent field, under the
// storms) — the field the march and the shadow map then read in one fetch, carried by the climate's wind until the next
// bake (`clouds_media.wesl`'s `local_cover`; the wind read from the climate at each place, never from the map:
// `climate_wind`). Texels past the cap's disc a texel are left at nought.

import vd_client_render::clouds_media::{climate_wind, cover_map, place_cover_over, rain_share_over, wet_words_over, fresh_snow_over};

@group(0) @binding(55) var cover_map_out: texture_storage_2d<rgba16float, write>;
// ★ (ruling B405) the fresh snow lying at four heights over the sea's level (`clouds_media.wesl`'s `FRESH_HEIGHTS`): Overcast's
// snow settling while it snows.
@group(0) @binding(65) var fresh_map_out: texture_storage_2d<rgba16float, write>;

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
        textureStore(fresh_map_out, id.xy, vec4<f32>(0.0));
        return;
    }
    let alpha = r * cover_map.reach.x;
    let bearing = select(vec2<f32>(0.0), q / r, r > 0.0);
    let n = normalize(
        cover_map.centre.xyz * cos(alpha) + (cover_map.east.xyz * bearing.x + cover_map.north.xyz * bearing.y) * sin(alpha),
    );
    // ★ The texel's footprint on the ground (ruling B157): the parent's octaves finer than it are folded, never point-sampled.
    @if(NO_FOLD)
    let footprint_m = 0.0;
    @if(!NO_FOLD)
    let footprint_m = 2.0 * cover_map.reach.x / f32(size.x) * cover_map.reach.w;
    // ★ THE AIR THE TEXEL HOLDS (the map's wind epoch, clouds.rs `COVER_EPOCH`): the place `x` the air that stood at the
    // texel's place `p` at the epoch has reached by the bake, `x = p + u(x)·s` (`s` the bake's seconds since the epoch, the
    // centre's w) — the readers' own step `p = x − u(x)·s` solved for `x` by two fixed-point steps (the climate's wind turns
    // little over the drift); `x = p` at the epoch's own bake.
    let p = n * cover_map.reach.w;
    let s = cover_map.centre.w;
    var x = n;
    if s > 0.0 {
        x = normalize(p + climate_wind(x) * s);
        x = normalize(p + climate_wind(x) * s);
    }
    // (W4.3) the raining share beside the cover, in the second channel.
    let place = x * cover_map.reach.w;
    let wet = wet_words_over(place, footprint_m);
    textureStore(fresh_map_out, id.xy, fresh_snow_over(place, footprint_m));
    textureStore(
        cover_map_out,
        id.xy,
        vec4<f32>(
            place_cover_over(place, footprint_m),
            rain_share_over(place, footprint_m),
            // (WP5 W5.2) the ground's wetness by the rain that passed, for the ground's own read; (ruling B405) the puddles'
            // level, Overcast's, in the fourth.
            wet.x,
            wet.y,
        ),
    );
}
