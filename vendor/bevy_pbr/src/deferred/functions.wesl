import package::{
    render::{
        pbr_types::{PbrInput, pbr_input_new, STANDARD_MATERIAL_FLAGS_UNLIT_BIT},
        pbr_functions,
        rgb9e5,
        mesh_view_bindings::view,
        view_transformations::{position_ndc_to_world, uv_to_ndc},
    },
    deferred::types as deferred_types,
    prepass::io::FragmentOutput,
};
import bevy_render::utils::{octahedral_encode, octahedral_decode};

@if(MESHLET_MESH_MATERIAL_PASS) import package::meshlet::visibility_buffer_resolve::VertexOutput;
@else import package::prepass::io::VertexOutput;

@if(MOTION_VECTOR_PREPASS)
    import package::render::pbr_prepass_functions::calculate_motion_vector;

/// Creates the deferred gbuffer from a PbrInput.
fn deferred_gbuffer_from_pbr_input(in: PbrInput) -> vec4<u32> {
    // Only monochrome occlusion supported. May not be worth including at all.
    // Some models have baked occlusion, GLTF only supports monochrome.
    // Real time occlusion is applied in the deferred lighting pass.
    // Deriving luminance via Rec. 709. coefficients
    // https://en.wikipedia.org/wiki/Rec._709
    let rec_709_coeffs = vec3<f32>(0.2126, 0.7152, 0.0722);
    let diffuse_occlusion = dot(in.diffuse_occlusion, rec_709_coeffs);
    // Only monochrome specular supported.
    let reflectance = dot(in.material.reflectance, rec_709_coeffs);
    @if(WEBGL2) // More crunched for webgl so we can also fit depth.
    var props = deferred_types::pack_unorm3x4_plus_unorm_20_(vec4(
        reflectance,
        in.material.metallic,
        diffuse_occlusion,
        in.frag_coord.z));
    // VOXELDUST PATCH (the textures' own shadow, ruling B187): the byte upstream gives the clearcoat carries the pixel's
    // `directional_shadow_factor` — the share of the star's direct light its own surface lets through (the ground's
    // parallax self-shadow) — so the one geometry pass lights it as the forward path does. The game's one clearcoat, the water's
    // coat, rides the emissive word and the metallic byte instead (below).
    // VOXELDUST PATCH (the water's coat, slice V4): a coated pixel's metallic byte carries the coat's perceptual roughness.
    let coated = in.material.clearcoat > 0.0;
    @if(!WEBGL2)
    var props = deferred_types::pack_unorm4x8_(vec4(
        reflectance, // could be fewer bits
        select(in.material.metallic, in.material.clearcoat_perceptual_roughness, coated),
        diffuse_occlusion, // is this worth including?
        saturate(in.directional_shadow_factor)));
    var flags = deferred_types::deferred_flags_from_mesh_material_flags(in.flags, in.material.flags);
    let octahedral_normal = octahedral_encode(normalize(in.N));
    var base_color_srgb = vec3(0.0);
    var emissive = in.material.emissive.rgb;
    if ((in.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) != 0u) {
        // Material is unlit, use emissive component of gbuffer for color data.
        // Unlit materials are effectively emissive.
        emissive = in.material.base_color.rgb;
    } else {
        base_color_srgb = pow(in.material.base_color.rgb, vec3(1.0 / 2.2));
    }

    // Utilize the emissive channel to transmit the lightmap data. To ensure
    // it matches the output in forward shading, pre-multiply it with the
    // calculated diffuse color.
    let base_color = in.material.base_color.rgb;
    let metallic = in.material.metallic;
    let specular_transmission = in.material.specular_transmission;
    let diffuse_transmission = in.material.diffuse_transmission;
    let diffuse_color = pbr_functions::calculate_diffuse_color(
        base_color,
        metallic,
        specular_transmission,
        diffuse_transmission
    );
    emissive += in.lightmap_light * diffuse_color * view.exposure;

    // VOXELDUST PATCH (the water's coat, slice V4; `vd_client::narrow_river`): a surface with a clearcoat — the game's one coat,
    // the water a narrower river lays over its share of the ground — carries the coat's normal (its own, the water's level
    // surface, oct24 as the base normal) and strength (8 bits) in the emissive word and its perceptual roughness in the
    // metallic byte, its flag set; it draws no emission and no metal (the ground has neither). Upstream's deferred path drew
    // no clearcoat.
    var emissive_word = rgb9e5::vec3_to_rgb9e5_(emissive);
    if coated {
        emissive_word = deferred_types::pack_24bit_normal_and_flags(
            octahedral_encode(normalize(in.clearcoat_N)),
            u32(saturate(in.material.clearcoat) * 255.0 + 0.5),
        );
        flags |= deferred_types::DEFERRED_FLAGS_WATER_COAT_BIT;
    }
    let deferred = vec4(
        deferred_types::pack_unorm4x8_(vec4(base_color_srgb, in.material.perceptual_roughness)),
        emissive_word,
        props,
        deferred_types::pack_24bit_normal_and_flags(octahedral_normal, flags),
    );
    return deferred;
}

/// Creates a PbrInput from the deferred gbuffer.
fn pbr_input_from_deferred_gbuffer(frag_coord: vec4<f32>, gbuffer: vec4<u32>) -> PbrInput {
    var pbr = pbr_input_new();

    let flags = deferred_types::unpack_flags(gbuffer.a);
    let deferred_flags = deferred_types::mesh_material_flags_from_deferred_flags(flags);
    pbr.flags = deferred_flags.x;
    pbr.material.flags = deferred_flags.y;

    let base_rough = deferred_types::unpack_unorm4x8_(gbuffer.r);
    pbr.material.perceptual_roughness = base_rough.a;
    // VOXELDUST PATCH (the water's coat, slice V4): the emissive word holds the coat's normal and strength where its flag is set
    // (its roughness the metallic byte, below).
    let coated = (flags & deferred_types::DEFERRED_FLAGS_WATER_COAT_BIT) != 0u;
    pbr.material.clearcoat = select(0.0, f32(deferred_types::unpack_flags(gbuffer.g)) / 255.0, coated);
    let emissive = select(rgb9e5::rgb9e5_to_vec3_(gbuffer.g), vec3(0.0), coated);
    if ((pbr.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) != 0u) {
        pbr.material.base_color = vec4(emissive, 1.0);
        pbr.material.emissive = vec4(vec3(0.0), 0.0);
    } else {
        pbr.material.base_color = vec4(pow(base_rough.rgb, vec3(2.2)), 1.0);
        pbr.material.emissive = vec4(emissive, 0.0);
    }
    @if(WEBGL2) // More crunched for webgl so we can also fit depth.
    let props = deferred_types::unpack_unorm3x4_plus_unorm_20_(gbuffer.b);
    // Bias to 0.5 since that's the value for almost all materials.
    @if(WEBGL2)
    pbr.material.reflectance = vec3(saturate(props.r - 0.03333333333));
    @if(!WEBGL2)
    let props = deferred_types::unpack_unorm4x8_(gbuffer.b);
    // VOXELDUST PATCH (the textures' own shadow, ruling B187): the clearcoat's byte carries the directional shadow factor.
    @if(!WEBGL2) {
    pbr.material.reflectance = vec3(props.r);
    pbr.directional_shadow_factor = props.a;
    }
    // VOXELDUST PATCH (the water's coat, slice V4): a coated pixel's metallic byte is the coat's roughness; it has no metal.
    pbr.material.metallic = select(props.g, 0.0, coated);
    pbr.material.clearcoat_perceptual_roughness = select(0.0, props.g, coated);
    pbr.diffuse_occlusion = vec3(props.b);
    let octahedral_normal = deferred_types::unpack_24bit_normal(gbuffer.a);
    let N = octahedral_decode(octahedral_normal);

    // VOXELDUST PATCH (the deferred light's rectangle): the pixel's place on the screen is read against the MAIN PASS's
    // viewport, which the geometry drew into at the render size (`MainPassResolutionOverride`); upstream read the whole
    // target's viewport, so at a render size under the target's every lit pixel stood at a wrong world place. Without an
    // override the two viewports are one, and this is upstream's rule.
    let main_pass_uv = (frag_coord.xy - view.main_pass_viewport.xy) / view.main_pass_viewport.zw;
    let world_position = vec4(position_ndc_to_world(vec3(uv_to_ndc(main_pass_uv), frag_coord.z)), 1.0);
    let is_orthographic = view.clip_from_view[3].w == 1.0;
    let V = pbr_functions::calculate_view(world_position, is_orthographic);

    pbr.frag_coord = frag_coord;
    pbr.world_normal = N;
    pbr.world_position = world_position;
    pbr.N = N;
    pbr.V = V;
    // VOXELDUST PATCH (the water's coat, slice V4): a coat's own normal.
    pbr.clearcoat_N = select(N, octahedral_decode(deferred_types::unpack_24bit_normal(gbuffer.g)), coated);
    pbr.is_orthographic = is_orthographic;

    return pbr;
}

@if(PREPASS_PIPELINE)
fn deferred_output(in: VertexOutput, pbr_input: PbrInput) -> FragmentOutput {
    var out: FragmentOutput;

    // gbuffer
    out.deferred = deferred_gbuffer_from_pbr_input(pbr_input);
    // lighting pass id (used to determine which lighting shader to run for the fragment)
    out.deferred_lighting_pass_id = pbr_input.material.deferred_lighting_pass_id;
    // normal if required
    @if(NORMAL_PREPASS)
    out.normal = vec4(in.world_normal * 0.5 + vec3(0.5), 1.0);
    // motion vectors if required
    @if(MOTION_VECTOR_PREPASS && MESHLET_MESH_MATERIAL_PASS)
    out.motion_vector = in.motion_vector;
    @if(MOTION_VECTOR_PREPASS && !MESHLET_MESH_MATERIAL_PASS)
    out.motion_vector = calculate_motion_vector(in.world_position, in.previous_world_position);

    return out;
}
