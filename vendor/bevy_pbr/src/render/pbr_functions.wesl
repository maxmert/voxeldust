import package::{
    render::{
        pbr_types,
        pbr_bindings,
        mesh_view_bindings as view_bindings,
        mesh_view_types,
        pbr_lighting as lighting,
        pbr_lighting::{LAYER_BASE, LAYER_CLEARCOAT},
        clustered_forward as clustering,
        shadows,
        pbr_ambient as ambient,
        view_transformations,
        utils,
        mesh_types::{
            MESH_FLAGS_SHADOW_RECEIVER_BIT,
            MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT,
            MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT,
        },
    },
    ssr::raymarch,
};
import package::render::mesh_view_bindings::globals;
import package::render::view_transformations::{position_world_to_ndc};
import bevy_render::maths::{E, powsafe};

@if(STANDARD_MATERIAL_SPECULAR_TRANSMISSION) import package::transmission;

@if(IRRADIANCE_VOLUME) import package::light_probe::irradiance_volume;

@if(MESHLET_MESH_MATERIAL_PASS) import package::meshlet::visibility_buffer_resolve::VertexOutput;
@elif(PREPASS_PIPELINE) import package::prepass::io::VertexOutput;
@else import package::render::forward_io::VertexOutput;

@if(ENVIRONMENT_MAP) import package::light_probe::environment_map;

@if(TONEMAP_IN_SHADER) import bevy_core_pipeline::tonemapping::{tone_mapping, screen_space_dither};


/// Biasing info needed to sample from a texture. How this is done depends on
/// whether we're rendering meshlets or regular meshes.
struct SampleBias {
    @if(MESHLET_MESH_MATERIAL_PASS)
    ddx_uv: vec2<f32>,
    @if(MESHLET_MESH_MATERIAL_PASS)
    ddy_uv: vec2<f32>,
    @else   // MESHLET_MESH_MATERIAL_PASS
    mip_bias: f32,
}

/// This is the standard 4x4 ordered dithering pattern from [1].
///
/// We can't use `array<vec4<u32>, 4>` because they can't be indexed dynamically
/// due to Naga limitations. So instead we pack into a single `vec4` and extract
/// individual bytes.
///
/// [1]: https://en.wikipedia.org/wiki/Ordered_dithering#Threshold_map
const DITHER_THRESHOLD_MAP: vec4<u32> = vec4(
    0x0a020800,
    0x060e040c,
    0x09010b03,
    0x050d070f
);

/// Processes a visibility range dither value and discards the fragment if
/// needed.
///
/// Visibility ranges, also known as HLODs, are crossfades between different
/// levels of detail.
///
/// The `dither` value ranges from [-16, 16]. When zooming out, positive values
/// are used for meshes that are in the process of disappearing, while negative
/// values are used for meshes that are in the process of appearing. In other
/// words, when the camera is moving backwards, the `dither` value counts up from
/// -16 to 0 when the object is fading in, stays at 0 while the object is
/// visible, and then counts up to 16 while the object is fading out.
/// Distinguishing between negative and positive values allows the dither
/// patterns for different LOD levels of a single mesh to mesh together properly.
@if(VISIBILITY_RANGE_DITHER)
fn visibility_range_dither(frag_coord: vec4<f32>, dither: i32) {
    // If `dither` is 0, the object is visible.
    if (dither == 0) {
        return;
    }

    // If `dither` is less than -15 or greater than 15, the object is culled.
    if (dither <= -16 || dither >= 16) {
        discard;
    }

    // Otherwise, check the dither pattern.
    let coords = vec2<u32>(floor(frag_coord.xy)) % 4u;
    let threshold = i32((DITHER_THRESHOLD_MAP[coords.y] >> (coords.x * 8)) & 0xff);
    if ((dither >= 0 && dither + threshold >= 16) || (dither < 0 && 1 + dither + threshold <= 0)) {
        discard;
    }
}

fn alpha_discard(material_flags: u32, alpha_cutoff: f32, output_color: vec4<f32>) -> vec4<f32> {
    var color = output_color;
    let alpha_mode = material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_OPAQUE {
        // NOTE: If rendering as opaque, alpha should be ignored so set to 1.0
        color.a = 1.0;
    }

    else {
        // NOTE: `MAY_DISCARD` is only defined in the alpha to coverage case if MSAA
        // was off. This special situation causes alpha to coverage to fall back to
        // alpha mask.
        @if(MAY_DISCARD)
        if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK ||
                alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ALPHA_TO_COVERAGE {
            if color.a >= alpha_cutoff {
                // NOTE: If rendering as masked alpha and >= the cutoff, render as fully opaque
                color.a = 1.0;
            } else {
                // NOTE: output_color.a < in.material.alpha_cutoff should not be rendered
                discard;
            }
        }
    }

    return color;
}

fn prepare_world_normal(
    world_normal: vec3<f32>,
    double_sided: bool,
    is_front: bool,
) -> vec3<f32> {
    var output: vec3<f32> = world_normal;
    @if(!VERTEX_TANGENTS && !STANDARD_MATERIAL_NORMAL_MAP)
    // NOTE: When NOT using normal-mapping, if looking at the back face of a double-sided
    // material, the normal needs to be inverted. This is a branchless version of that.
    output = (f32(!double_sided || is_front) * 2.0 - 1.0) * output;
    return output;
}

fn winding_corrected_front_facing(mesh_flags: u32, is_front: bool) -> bool {
    let positive_determinant = (mesh_flags & MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT) != 0u;
    return is_front == positive_determinant;
}

/// Calculates the three TBN vectors according to [mikktspace]. Returns a matrix
/// with T, B, N columns in that order.
///
/// [mikktspace]: http://www.mikktspace.com/
fn calculate_tbn_mikktspace(world_normal: vec3<f32>, world_tangent: vec4<f32>) -> mat3x3<f32> {
    // NOTE: The mikktspace method of normal mapping explicitly requires that the world normal NOT
    // be re-normalized in the fragment shader. This is primarily to match the way mikktspace
    // bakes vertex tangents and normal maps so that this is the exact inverse. Blender, Unity,
    // Unreal Engine, Godot, and more all use the mikktspace method. Do not change this code
    // unless you really know what you are doing.
    // http://www.mikktspace.com/
    var N: vec3<f32> = world_normal;

    // NOTE: The mikktspace method of normal mapping explicitly requires that these NOT be
    // normalized nor any Gram-Schmidt applied to ensure the vertex normal is orthogonal to the
    // vertex tangent! Do not change this code unless you really know what you are doing.
    // http://www.mikktspace.com/
    var T: vec3<f32> = world_tangent.xyz;
    var B: vec3<f32> = world_tangent.w * cross(N, T);

@if(MESHLET_MESH_MATERIAL_PASS) {
    // https://www.jeremyong.com/graphics/2023/12/16/surface-gradient-bump-mapping/#a-note-on-mikktspace-usage
    let inverse_length_n = 1.0 / length(N);
    T *= inverse_length_n;
    B *= inverse_length_n;
    N *= inverse_length_n;
}

    return mat3x3(T, B, N);
}

fn apply_normal_mapping(
    standard_material_flags: u32,
    TBN: mat3x3<f32>,
    double_sided: bool,
    is_front: bool,
    in_Nt: vec3<f32>,
) -> vec3<f32> {
    // Unpack the TBN vectors.
    var T = TBN[0];
    var B = TBN[1];
    var N = TBN[2];

    // Nt is the tangent-space normal.
    var Nt = in_Nt;
    if (standard_material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_TWO_COMPONENT_NORMAL_MAP) != 0u {
        // Only use the xy components and derive z for 2-component normal maps.
        Nt = vec3<f32>(Nt.rg * 2.0 - 1.0, 0.0);
        Nt.z = sqrt(1.0 - Nt.x * Nt.x - Nt.y * Nt.y);
    } else {
        Nt = Nt * 2.0 - 1.0;
    }
    // Normal maps authored for DirectX require flipping the y component
    if (standard_material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_FLIP_NORMAL_MAP_Y) != 0u {
        Nt.y = -Nt.y;
    }

    if double_sided && !is_front {
        Nt = -Nt;
    }

    // NOTE: The mikktspace method of normal mapping applies maps the tangent-space normal from
    // the normal map texture in this way to be an EXACT inverse of how the normal map baker
    // calculates the normal maps so there is no error introduced. Do not change this code
    // unless you really know what you are doing.
    // http://www.mikktspace.com/
    N = Nt.x * T + Nt.y * B + Nt.z * N;

    return normalize(N);
}

/// Modifies the normal to achieve a better approximate direction from the
/// environment map when using anisotropy.
///
/// This follows the suggested implementation in the `KHR_materials_anisotropy` specification:
/// https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_anisotropy/README.md#image-based-lighting
@if(STANDARD_MATERIAL_ANISOTROPY)
fn bend_normal_for_anisotropy(lighting_input: ptr<function, lighting::LightingInput>) {
    // Unpack.
    let N = (*lighting_input).layers[LAYER_BASE].N;
    let roughness = (*lighting_input).layers[LAYER_BASE].roughness;
    let V = (*lighting_input).V;
    let anisotropy = (*lighting_input).anisotropy;
    let Ba = (*lighting_input).Ba;

    var bent_normal = normalize(cross(cross(Ba, V), Ba));

    // The `KHR_materials_anisotropy` spec states:
    //
    // > This heuristic can probably be improved upon
    let bendFactor = 1.0 - anisotropy * (1.0 - roughness);
    let bendFactorPow4 = bendFactor * bendFactor * bendFactor * bendFactor;
    bent_normal = normalize(mix(bent_normal, N, bendFactorPow4));

    // The `KHR_materials_anisotropy` spec states:
    //
    // > Mixing the reflection with the normal is more accurate both with and
    // > without anisotropy and keeps rough objects from gathering light from
    // > behind their tangent plane.
    let R = normalize(mix(reflect(-V, bent_normal), bent_normal, roughness * roughness));

    (*lighting_input).layers[LAYER_BASE].N = bent_normal;
    (*lighting_input).layers[LAYER_BASE].R = R;
}

/// NOTE: Correctly calculates the view vector depending on whether
/// the projection is orthographic or perspective.
fn calculate_view(
    world_position: vec4<f32>,
    is_orthographic: bool,
) -> vec3<f32> {
    var V: vec3<f32>;
    if is_orthographic {
        // Orthographic view vector
        V = normalize(vec3<f32>(view_bindings::view.clip_from_world[0].z, view_bindings::view.clip_from_world[1].z, view_bindings::view.clip_from_world[2].z));
    } else {
        // Only valid for a perspective projection
        V = normalize(view_bindings::view.world_position.xyz - world_position.xyz);
    }
    return V;
}

/// Diffuse strength is inversely related to metallicity, specular and diffuse transmission
fn calculate_diffuse_color(
    base_color: vec3<f32>,
    metallic: f32,
    specular_transmission: f32,
    diffuse_transmission: f32
) -> vec3<f32> {
    return base_color * (1.0 - metallic) * (1.0 - specular_transmission) *
        (1.0 - diffuse_transmission);
}

/// Remapping [0,1] reflectance to F0 for dielectrics
fn calculate_F0_dielectric(reflectance: vec3<f32>) -> vec3<f32> {
    return 0.16 * reflectance * reflectance;
}

/// Remapping [0,1] reflectance to F0
/// See https://google.github.io/filament/Filament.md.html#materialsystem/parameterization/remapping
fn calculate_F0(base_color: vec3<f32>, metallic: f32, reflectance: vec3<f32>) -> vec3<f32> {
    return mix(calculate_F0_dielectric(reflectance), base_color, metallic);
}

@if(CONTACT_SHADOWS && DEPTH_PREPASS)
fn calculate_contact_shadow(
    world_position: vec3<f32>,
    frag_coord: vec2<f32>,
    light_dir: vec3<f32>,
    contact_shadow_steps: u32,
) -> f32 {
    @if(BLUE_NOISE_TEXTURE)
    let noise_size = textureDimensions(view_bindings::blue_noise_texture, 0);
    @if(BLUE_NOISE_TEXTURE)
    let noise_layers = textureNumLayers(view_bindings::blue_noise_texture);
    @if(BLUE_NOISE_TEXTURE)
    let noise = textureLoad(
        view_bindings::blue_noise_texture,
        vec2<i32>(frag_coord) % vec2<i32>(noise_size),
        i32(view_bindings::globals.frame_count % noise_layers),
        0
    ).x;
    @else
    let noise = utils::interleaved_gradient_noise(frag_coord, view_bindings::globals.frame_count);

    let depth_size = vec2<f32>(textureDimensions(view_bindings::depth_prepass_texture));
    var rm = raymarch::depth_ray_march_new_from_depth(depth_size);
    raymarch::depth_ray_march_from_cs(&rm, position_world_to_ndc(world_position));
    raymarch::depth_ray_march_to_ws(&rm, world_position + light_dir * view_bindings::contact_shadows_settings.length);
    rm.linear_steps = contact_shadow_steps;
    rm.depth_thickness_linear_z = view_bindings::contact_shadows_settings.thickness;
    rm.march_behind_surfaces = true;
    rm.jitter = noise;

    let rm_result = raymarch::depth_ray_march_march(&rm);
    if rm_result.hit {
        return clamp((rm_result.hit_penetration_frac - 0.5) / (1.0 - 0.5), 0.0, 1.0);
    }
    return 1.0;
}

// VOXELDUST PATCH (WP5 W5.2, 2026-12-17; ruling B405 Overcast's puddles and ripples): THE SURFACE WET BY THE RAIN THAT PASSED.
// The clouds' cover map (the game's `clouds_media.wesl`'s `wet_words_over`) holds in its second channel the share of a place
// under rain now, in its third the share a film of rain still wets (the rain now and the rain the wind carried on over the
// season's drying time), in its fourth the puddles' level (that share weighted by each rain's heaviness: only a downpour fills
// them). A lit surface there is wet through by Lekner & Dorf 1988's law (water over a mineral of index 2, each colour channel
// alone; the game's `vd_client::wet::LEKNER_DORF`) as far as it is porous (one less its metalness), its roughness Overcast's
// (`addons/overcast/shaders/wet.gdshaderinc`, MIT: wet toward 0.3 at most, a puddle 0.02); on flat ground Overcast's PUDDLES
// (where its noise passes the edge the puddles' level sets) darker under the water, mirror-smooth and reflecting as water does
// (`PUDDLE_REFLECTANCE`, Fresnel's law; the ice `ICE_REFLECTANCE`), and while it rains Overcast's RIPPLES (rings spreading where drops land, three offset layers of cells a third of a
// metre, a ring 0.7 s). The noise and the cells stand on the weather's lattice: the eye's place split in f64 by the client
// (`cloud_shadow.weather_*`), each pixel's small offset from the eye added in f32, so every cell is the world's own. In the
// forward pass and the deferred lighting alike; nought off the map.
// The weather maps' place of a point (their uv, and one where the baked cap holds it).
@if(ATMOSPHERE && !PREPASS_FRAGMENT)
fn rain_map_uv(P: vec3<f32>) -> vec3<f32> {
    let s = view_bindings::cloud_shadow;
    if s.wet_reach.z < 0.5 || s.wet_reach.x <= 0.0 {
        return vec3<f32>(0.0);
    }
    let P_as = (view_bindings::atmosphere.world_to_atmosphere * vec4(P, 1.0)).xyz;
    let n = normalize((s.planet_from_render * vec4(P_as, 0.0)).xyz);
    let alpha = 2.0 * asin(min(0.5 * length(n - s.wet_centre.xyz), 1.0));
    let t = vec2<f32>(dot(n, s.wet_east.xyz), dot(n, s.wet_north.xyz));
    let l = length(t);
    let r = alpha / s.wet_reach.x;
    if r >= 1.0 - 2.0 / f32(textureDimensions(view_bindings::cloud_wet_texture).x) {
        return vec3<f32>(0.0);
    }
    let dir = select(vec2<f32>(0.0), t / l, l > 1.0e-12);
    return vec3<f32>(vec2<f32>(0.5) + 0.5 * r * dir, 1.0);
}

// ★ THE FRESH SNOW LYING at a point (ruling B405; the game's `clouds_media.wesl`'s `fresh_snow_over`): the share of Overcast's
// even layer the snow that passed still holds; nought off the map.
@if(ATMOSPHERE && !PREPASS_FRAGMENT)
fn rain_fresh_snow(P: vec3<f32>) -> f32 {
    let at = rain_map_uv(P);
    if at.z < 0.5 {
        return 0.0;
    }
    // The map holds it at four heights over the sea's level (the game's `FRESH_HEIGHTS`: 0, 1 500, 3 000, 4 500 m); this point's
    // own height between them.
    let f = textureSampleLevel(view_bindings::cloud_fresh_texture, view_bindings::atmosphere_transmittance_sampler, at.xy, 0.0);
    let P_as = (view_bindings::atmosphere.world_to_atmosphere * vec4(P, 1.0)).xyz;
    let h = clamp((length(P_as) - view_bindings::atmosphere.inner_radius) / 1500.0, 0.0, 3.0);
    let lo = mix(mix(f.x, f.y, clamp(h, 0.0, 1.0)), f.z, clamp(h - 1.0, 0.0, 1.0));
    return clamp(mix(lo, f.w, clamp(h - 2.0, 0.0, 1.0)), 0.0, 1.0);
}

// ★ THE SNOW'S FLOOR ROUND THE EYE (ruling B407; the game's `snow_floor.rs`, Overcast's drifts): at a point, the snow's share of
// the even layer the floor's cell holds (scoured in the open, full in the drifts), the floor's weight there (faded over its
// margin; nought off it) and the drifts' rise's slope along the floor's two axes (m a metre).
@if(ATMOSPHERE && !PREPASS_FRAGMENT)
fn rain_drift_cell(i: u32, j: u32) -> vec2<f32> {
    let k = j * u32(view_bindings::cloud_drift[3].w) + i;
    let v = view_bindings::cloud_drift[8u + k / 2u];
    return select(v.xy, v.zw, (k & 1u) == 1u);
}

@if(ATMOSPHERE && !PREPASS_FRAGMENT)
fn rain_drift(P: vec3<f32>) -> vec4<f32> {
    let corner = view_bindings::cloud_drift[0];
    if corner.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let au = view_bindings::cloud_drift[1];
    let av = view_bindings::cloud_drift[2];
    let n = view_bindings::cloud_drift[3].w;
    let q = P - corner.xyz;
    let x = dot(q, au.xyz) / au.w - 0.5;
    let y = dot(q, av.xyz) / av.w - 0.5;
    if x < 0.0 || y < 0.0 || x >= n - 1.0 || y >= n - 1.0 {
        return vec4<f32>(0.0);
    }
    let i = u32(x);
    let j = u32(y);
    let f = vec2<f32>(x - f32(i), y - f32(j));
    let a = rain_drift_cell(i, j);
    let b = rain_drift_cell(i + 1u, j);
    let c = rain_drift_cell(i, j + 1u);
    let d = rain_drift_cell(i + 1u, j + 1u);
    let share = mix(mix(a.y, b.y, f.x), mix(c.y, d.y, f.x), f.y);
    let du = mix(b.x - a.x, d.x - c.x, f.y) / au.w;
    let dv = mix(c.x - a.x, d.x - b.x, f.x) / av.w;
    let edge = min(min(x, y), min(n - 1.0 - x, n - 1.0 - y));
    return vec4<f32>(share, clamp(edge / max(view_bindings::cloud_drift[4].x, 1.0), 0.0, 1.0), du, dv);
}

@if(ATMOSPHERE && !PREPASS_FRAGMENT)
fn rain_ground_words(P: vec3<f32>) -> vec4<f32> {
    let s = view_bindings::cloud_shadow;
    if s.wet_reach.z < 0.5 || s.wet_reach.x <= 0.0 {
        return vec4<f32>(0.0);
    }
    let P_as = (view_bindings::atmosphere.world_to_atmosphere * vec4(P, 1.0)).xyz;
    let n = normalize((s.planet_from_render * vec4(P_as, 0.0)).xyz);
    let alpha = 2.0 * asin(min(0.5 * length(n - s.wet_centre.xyz), 1.0));
    let t = vec2<f32>(dot(n, s.wet_east.xyz), dot(n, s.wet_north.xyz));
    let l = length(t);
    let r = alpha / s.wet_reach.x;
    if r >= 1.0 - 2.0 / f32(textureDimensions(view_bindings::cloud_wet_texture).x) {
        return vec4<f32>(0.0);
    }
    let dir = select(vec2<f32>(0.0), t / l, l > 1.0e-12);
    let uv = vec2<f32>(0.5) + 0.5 * r * dir;
    // (Its fourth channel below nought is the frozen share of the wet: ice, Overcast's glaze.)
    return clamp(
        textureSampleLevel(view_bindings::cloud_wet_texture, view_bindings::atmosphere_transmittance_sampler, uv, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, -1.0),
        vec4<f32>(1.0),
    );
}

const RAIN_WET_LEKNER_DORF: vec3<f32> = vec3<f32>(0.02037, 0.47459, 1.08192);

fn rain_wet_albedo(dry: vec3<f32>) -> vec3<f32> {
    // `a_d` the dry surface's absorptance (one less its albedo), as the game's own law reads it.
    let a_d = 1.0 - dry;
    let a_w = a_d * ((1.0 - a_d) * RAIN_WET_LEKNER_DORF.z + a_d);
    return 1.0 - (1.0 - RAIN_WET_LEKNER_DORF.x) * a_w / (1.0 - RAIN_WET_LEKNER_DORF.y * (1.0 - a_w));
}

// The weather's lattice (the game's `clouds.rs`'s `WEATHER_PERIOD_M`; `vd_client::ground_lattice`'s skew, Mikkelsen's `2√3`).
const WEATHER_PERIOD_M: f32 = 1.2;
const WEATHER_HEX: f32 = 3.4641016;
// Overcast's ripples (`wet.gdshaderinc`): layers, a ring's life (s), its wavelength and reach (in cells), the tilt it puts on
// the water; its puddles' noise, two octaves at about 0.55 and 2.3 a metre (here whole groups of the lattice's cells: 5 and 1).
const RIPPLE_LAYERS: u32 = 3u;
const RIPPLE_LIFE_S: f32 = 0.7;
const RIPPLE_WAVE: f32 = 40.0;
const RIPPLE_REACH: f32 = 0.32;
const RIPPLE_TILT: f32 = 0.35;
const PUDDLE_COARSE_CELLS: i32 = 5;
const PUDDLE_FINE_CELLS: i32 = 1;
const PUDDLE_PLANE_BAND: f32 = 0.08;

// A point on the weather's lattice of one body plane: the integer base and the skewed coordinate past it.
struct WeatherPoint {
    base: vec2<i32>,
    s: vec2<f32>,
}

fn weather_point(row: vec4<u32>, uv: vec2<f32>) -> WeatherPoint {
    let st = uv / WEATHER_PERIOD_M * WEATHER_HEX;
    return WeatherPoint(
        bitcast<vec2<i32>>(row.xy),
        bitcast<vec2<f32>>(row.zw) + vec2<f32>(st.x - st.y * 0.57735027, st.y * 1.15470054),
    );
}

fn weather_hash(cell: vec2<i32>, salt: u32) -> f32 {
    var v = vec3<u32>(bitcast<u32>(cell.x), bitcast<u32>(cell.y), salt) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return f32(v.x >> 8u) / 16777216.0;
}

fn weather_floor_div(a: vec2<i32>, k: i32) -> vec2<i32> {
    return (a - (((a % k) + k) % k)) / k;
}

// Overcast's value noise over groups of `k` cells, exact at any distance from the body's centre.
fn weather_noise(w: WeatherPoint, k: i32, salt: u32) -> f32 {
    let cell = floor(w.s);
    let g = w.base + vec2<i32>(cell);
    let q = weather_floor_div(g, k);
    let r = (vec2<f32>(g - q * k) + (w.s - cell)) / f32(k);
    let f = r * r * (3.0 - 2.0 * r);
    return mix(
        mix(weather_hash(q, salt), weather_hash(q + vec2<i32>(1, 0), salt), f.x),
        mix(weather_hash(q + vec2<i32>(0, 1), salt), weather_hash(q + vec2<i32>(1, 1), salt), f.x),
        f.y,
    );
}

// Overcast's ripple slope at a point: the rings' height gradient along the plane's two axes (per cell).
fn weather_ripples(w: WeatherPoint, rainfall: f32, time: f32) -> vec2<f32> {
    var slope = vec2<f32>(0.0);
    let cell_m = WEATHER_PERIOD_M / WEATHER_HEX;
    for (var layer = 0u; layer < RIPPLE_LAYERS; layer++) {
        let q = w.s + f32(layer) * vec2<f32>(0.37, 0.61);
        let cell = floor(q);
        let g = w.base + vec2<i32>(cell);
        let t = time / RIPPLE_LIFE_S + weather_hash(g, 17u + layer);
        let cycle = u32(i32(floor(t)) & 0x7fffffff);
        let age = fract(t);
        // Each turn of the cell may or may not have a drop land in it, by how hard it is raining.
        let salt = cycle * 8u + layer;
        if weather_hash(g, 0x51ed270bu ^ salt) > rainfall {
            continue;
        }
        let centre = 0.35 + 0.3 * vec2<f32>(weather_hash(g, 0x2c1b3c6du ^ salt), weather_hash(g, 0x297a2d39u ^ salt));
        let ds = fract(q) - centre;
        // The skewed cell's offset in metres along the plane's axes.
        let d = vec2<f32>(ds.x + 0.5 * ds.y, 0.8660254 * ds.y) * cell_m;
        let r = length(d);
        let x = (r / cell_m - age * RIPPLE_REACH) * RIPPLE_WAVE;
        let env = exp(-x * x * 0.3) * (1.0 - age) * (1.0 - age);
        slope += d / max(r, 1.0e-6) * cos(x) * env;
    }
    return slope;
}

// The plane's two axes in the body's frame (across x the (y, z) plane, across y (x, z), across z (x, y)).
fn weather_axes(plane: u32) -> mat2x3<f32> {
    if plane == 0u {
        return mat2x3<f32>(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    if plane == 1u {
        return mat2x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    }
    return mat2x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0));
}

fn weather_row(plane: u32) -> vec4<u32> {
    let s = view_bindings::cloud_shadow;
    if plane == 0u {
        return s.weather_x;
    }
    if plane == 1u {
        return s.weather_y;
    }
    return s.weather_z;
}

// One plane's puddle noise (x) and ripple slope in the body's frame (yzw).
fn weather_plane(plane: u32, d: vec3<f32>, rainfall: f32, time: f32, ripples: bool) -> vec4<f32> {
    let axes = weather_axes(plane);
    let w = weather_point(weather_row(plane), vec2<f32>(dot(d, axes[0]), dot(d, axes[1])));
    let noise = weather_noise(w, PUDDLE_COARSE_CELLS, 0x68e31da4u) * 0.7 + weather_noise(w, PUDDLE_FINE_CELLS, 0xb5297a4du) * 0.3;
    var grad = vec3<f32>(0.0);
    if ripples {
        let s = weather_ripples(w, rainfall, time);
        grad = axes[0] * s.x + axes[1] * s.y;
    }
    return vec4<f32>(noise, grad);
}

// Overcast's lying snow (`snow.gdshaderinc`): the even layer that covers all (m), its albedo, the dark a dusting fills first.
const SNOW_LAYER_M: f32 = 0.3;
const SNOW_EDGE: f32 = 0.3;
const SNOW_ALBEDO_OVERCAST: vec3<f32> = vec3<f32>(0.8, 0.82, 0.85);
const SNOW_HOLLOWS: f32 = 1.2;
const SNOW_GROUND: f32 = 0.4;
const SNOW_FRAY: f32 = 0.5;
// Overcast's ice (`wet.gdshaderinc`): its frost's blotches and streaks over the glaze — ITS COLOURS BY LAW (2026-12-19, WP6's
// ice films; T9): a glaze is millimetres of clear ice, whose absorption in the visible (under 0.1 m⁻¹, Warren & Brandt 2008)
// leaves the ground under it its own colour, so it takes no tint (Overcast's (0.86, 0.93, 1.0) turned every glazed slope
// blue); its frost is ice crystals, white as snow — the ground's law snow colour (`ladder_fade.wesl`'s `SNOW_ALBEDO`, measured
// spectra under an equal-energy light) in place of Overcast's blue (0.75, 0.82, 0.9).
const ICE_FROST: vec3<f32> = vec3<f32>(0.949, 0.979, 0.981);
// ★ THE PUDDLE'S AND THE ICE'S OWN REFLECTANCE BY FRESNEL'S LAW (2026-12-19, WP6's films; T9 — no physical number drawn):
// a puddle's top is water, the glaze ice, each reflecting `((n − 1)/(n + 1))²` at normal incidence; the material's
// reflectance word carries it as `√(F0 / 0.16)` (Filament's mapping). Water n = 1.333 (F0 0.020373, the coat's
// `WATER_COAT_F0`), ice n = 1.31 (Warren & Brandt 2008, visible; F0 0.018009). Overcast's 1.0 and 0.9 (F0 0.16 and 0.13,
// eight and seven times the law's) made a puddle a metal sheet and the glazed slope blue.
const PUDDLE_REFLECTANCE: f32 = 0.35684;
const ICE_REFLECTANCE: f32 = 0.3355;

// The weather's lattice point of the plane the ground's up `up` (the planet's frame) leans on most, at the offset `d` from the
// eye (the planet's frame, m).
fn weather_major(up: vec3<f32>, d: vec3<f32>) -> WeatherPoint {
    let m = abs(up);
    let major = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
    let axes = weather_axes(major);
    return weather_point(weather_row(major), vec2<f32>(dot(d, axes[0]), dot(d, axes[1])));
}

fn wet_by_rain(raw: pbr_types::PbrInput) -> pbr_types::PbrInput {
    var out = raw;
@if(ATMOSPHERE && !PREPASS_FRAGMENT) {
    let s = view_bindings::cloud_shadow;
    // The foliage's cards stay as they are (Overcast wets and snows the ground and what is built).
    if (raw.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_RAIN_DRY_BIT) != 0u {
        return out;
    }
    let words = rain_ground_words(raw.world_position.xyz);
    let wet = words.z;
    let P_as = (view_bindings::atmosphere.world_to_atmosphere * vec4(raw.world_position.xyz, 1.0)).xyz;
    let up_render = normalize(P_as);
    let up = normalize((s.planet_from_render * vec4(P_as, 0.0)).xyz);
    let d = (s.planet_from_render * vec4(raw.world_position.xyz - view_bindings::view.world_position, 0.0)).xyz;
    var albedo = raw.material.base_color.rgb;
    var rough = raw.material.perceptual_roughness;
    var reflectance = raw.material.reflectance;
    var normal = raw.N;
    if wet > 0.0 {
        let porous = 1.0 - raw.material.metallic;
        albedo = mix(albedo, rain_wet_albedo(albedo), wet * porous);
        rough = mix(rough, min(rough, 0.3), wet);
        // ★ OVERCAST'S ICE where the wet ground's air freezes: the wet ground seen through its clear glaze, frosted in blotches,
        // glossy, unrippled.
        let ice = max(-words.w, 0.0) * wet;
        if ice > 0.0 {
            let w = weather_major(up, d);
            let blotch = smoothstep(0.35, 0.75, weather_noise(w, 3, 0x7feb352du));
            let streak = smoothstep(0.55, 0.85, weather_noise(w, 1, 0x846ca68bu));
            let frost = clamp(0.35 + 0.45 * blotch + 0.3 * streak, 0.0, 1.0);
            albedo = mix(albedo, mix(albedo, ICE_FROST, 0.35 * frost), ice);
            rough = mix(rough, 0.04, ice);
            reflectance = mix(reflectance, vec3<f32>(ICE_REFLECTANCE), ice);
        }
        // ★ OVERCAST'S PUDDLES on what faces up, and its RIPPLES on them while it rains.
        let puddles = max(words.w, 0.0);
        if puddles > 0.0 && dot(raw.N, up_render) > 0.95 {
            // How hard it rains here now: the share under rain by the heaviness of the rain that filled the puddles.
            let rainfall = words.y * clamp(puddles / max(wet, 1.0e-3), 0.0, 1.0);
            // Too small to see from here, the rings would only shimmer (Overcast's footprint against the cells).
            let pixel_m = length(raw.world_position.xyz - view_bindings::view.world_position) * 2.0
                / (view_bindings::view.clip_from_view[1][1] * view_bindings::view.main_pass_viewport.w);
            let ripple_k = smoothstep(0.15, 0.05, pixel_m * WEATHER_HEX / WEATHER_PERIOD_M);
            let ripples = rainfall > 0.0 && ripple_k > 0.0;
            let time = view_bindings::globals.time;
            // The plane the ground's up leans on most, the next one blended in the band where the two swap.
            let m = abs(up);
            let major = select(select(2u, 1u, m.y >= m.z), 0u, m.x >= m.y && m.x >= m.z);
            let rest = select(vec2<u32>(0u, 1u), select(vec2<u32>(0u, 2u), vec2<u32>(1u, 2u), major == 0u), major != 2u);
            let mm = vec3<f32>(m.x, m.y, m.z);
            let second = select(rest.y, rest.x, mm[rest.x] >= mm[rest.y]);
            let share = 0.5 * clamp(1.0 - (mm[major] - mm[second]) / PUDDLE_PLANE_BAND, 0.0, 1.0);
            var read = weather_plane(major, d, rainfall, time, ripples) * (1.0 - share);
            if share > 0.0 {
                read += weather_plane(second, d, rainfall, time, ripples) * share;
            }
            let edge = mix(1.05, 0.55, puddles);
            let pool = smoothstep(edge, edge + 0.05, read.x);
            if pool > 0.0 {
                // The ripples' slope, on the surface (its radial part off) and into render space.
                let grad_planet = read.yzw - up * dot(read.yzw, up);
                let grad = (transpose(s.planet_from_render) * vec4(grad_planet, 0.0)).xyz * pool * ripple_k;
                let shine = clamp(1.0 + (grad_planet.x + grad_planet.y + grad_planet.z) * pool * ripple_k * 1.2, 0.2, 2.5);
                albedo *= mix(1.0, 0.6, pool);
                rough = mix(rough, 0.02, pool);
                reflectance = clamp(mix(reflectance, vec3<f32>(PUDDLE_REFLECTANCE), pool) * shine, vec3<f32>(0.0), vec3<f32>(1.0));
                // The water's surface is level (Lagarde 2013: the normal lerped to the water's by the water held): the ground's
                // own relief under it no longer bends its mirror — MEASURED, a puddle over a scan's normals read as glittering
                // grain — and the rings tilt that level surface.
                normal = normalize(mix(normal, up_render, pool));
                normal = normalize(normal - grad * RIPPLE_TILT);
            }
        }
    }
    // ★ OVERCAST'S LYING SNOW (`snow.gdshaderinc`), after the wetting: the season's pack at this height (the ground's own rows,
    // `s.snow_line`: the depth over Overcast's even layer, 0.3 m, its settled share), only on what faces up — a dusting in
    // patches first (its noise, three octaves on the weather's lattice at about 0.45, 1.9 and 8 a metre: groups of 6, 2 and one
    // cell), the texture's dark hollows filled first, the edge frayed; then a layer over all of it. White, rough and dull where
    // it lies, its normal rounded toward the up.
    // The season's pack at this height, or the fresh snow the weather laid, whichever lies deeper. VOXELDUST PATCH (the snow's
    // patchy stages, 2026-12-18): the ground that drew the season's pack itself (its photographed stages) takes no second one.
    let ground_snow = (raw.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_GROUND_SNOW_BIT) != 0u;
    let season_lying = select(
        0.0,
        clamp(s.snow_line.y * (length(P_as) - s.snow_line.x) / SNOW_LAYER_M, 0.0, 1.0),
        s.snow_line.z > 0.5 && !ground_snow,
    );
    let fresh = rain_fresh_snow(raw.world_position.xyz);
    // ★ Round the eye the snow's floor holds the law's snow drifted by the wind (ruling B407, Overcast's drifts): its share in
    // place of the even layer's, faded into it over the floor's margin.
    let floor_snow = rain_drift(raw.world_position.xyz);
    let lying_any = mix(max(season_lying, fresh), floor_snow.x, floor_snow.y);
    // (The bench's view: the fresh snow's share, ten times, painted red.)
    if s.snow_line.w > 0.5 && s.snow_line.w < 1.5 {
        albedo = mix(albedo, vec3<f32>(1.0, 0.0, 0.0), clamp(10.0 * fresh, 0.0, 1.0));
    }
    // (`VD_FRESH_DEBUG=2`: the snow floor's share, blue where scoured under the law's, red where drifted over it.)
    if s.snow_line.w > 1.5 && floor_snow.y > 0.0 {
        let law = max(season_lying, fresh);
        albedo = mix(albedo, select(vec3<f32>(0.0, 0.2, 1.0), vec3<f32>(1.0, 0.1, 0.0), floor_snow.x > law),
                     clamp(4.0 * abs(floor_snow.x - law), 0.0, 1.0) * floor_snow.y);
    }
    if lying_any > 0.0 {
        let lying = lying_any;
        let ny = dot(raw.world_normal, up_render);
        if lying > 0.0 && ny >= 0.4 {
            let slope = smoothstep(0.4, 0.55, ny) * mix(0.8, 1.0, smoothstep(0.55, 0.9, ny));
            let settled = lying * slope;
            let w = weather_major(up, d);
            let n = weather_noise(w, 6, 0x1b873593u) * 0.6 + weather_noise(w, 2, 0xcc9e2d51u) * 0.3
                + weather_noise(w, 1, 0xe6546b64u) * 0.1;
            let fray = (weather_noise(w, 1, 0x85ebca6bu) - 0.5) * SNOW_FRAY;
            let ground = pow(dot(albedo, vec3<f32>(0.333)), 1.0 / 2.2);
            let hollow = (SNOW_GROUND - ground) * SNOW_HOLLOWS;
            let height = settled * 1.6 - 1.0 + n + fray + hollow;
            let thin = mix(0.55, 1.0, smoothstep(0.2, 0.9, settled));
            let k = clamp(height / SNOW_EDGE, 0.0, 1.0) * thin;
            if k > 0.0 {
                // Packed and drifted a little brighter here and duller there, over metres.
                let snow = SNOW_ALBEDO_OVERCAST * (0.93 + 0.1 * weather_noise(w, 10, 0xc2b2ae35u) + 0.04 * weather_noise(w, 2, 0x27d4eb2fu));
                albedo = mix(albedo, snow, k);
                rough = mix(rough, 0.75, k);
                reflectance = mix(reflectance, vec3<f32>(0.35), k);
                normal = normalize(mix(normal, up_render, k * 0.6));
                // The drift's own slope (Overcast's `overcast_drift_slope`): the ground's raised surface leans with it.
                let lean = (floor_snow.z * view_bindings::cloud_drift[1].xyz + floor_snow.w * view_bindings::cloud_drift[2].xyz)
                    * floor_snow.y * k;
                normal = normalize(normal - lean);
            }
        }
    }
    out.material.base_color = vec4<f32>(albedo, raw.material.base_color.a);
    out.material.perceptual_roughness = rough;
    out.material.reflectance = reflectance;
    out.N = normal;
}
    return out;
}

@if(!PREPASS_FRAGMENT)
fn apply_pbr_lighting(
    in_raw: pbr_types::PbrInput,
) -> vec4<f32> {
    // VOXELDUST PATCH (WP5 W5.2): the surface wet by the rain that passed, before its light.
    let in = wet_by_rain(in_raw);
    var output_color: vec4<f32> = in.material.base_color;

    let emissive = in.material.emissive;

    // calculate non-linear roughness from linear perceptualRoughness
    let metallic = in.material.metallic;
    let perceptual_roughness = in.material.perceptual_roughness;
    let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let ior = in.material.ior;
    let thickness = in.material.thickness;
    let reflectance = in.material.reflectance;
    let diffuse_transmission = in.material.diffuse_transmission;
    let specular_transmission = in.material.specular_transmission;

    let specular_transmissive_color = specular_transmission * in.material.base_color.rgb;

    let diffuse_occlusion = in.diffuse_occlusion;
    let specular_occlusion = in.specular_occlusion;

    // Neubelt and Pettineo 2013, "Crafting a Next-gen Material Pipeline for The Order: 1886"
    let NdotV = max(dot(in.N, in.V), 0.0001);
    let R = reflect(-in.V, in.N);

    // Do the above calculations again for the clearcoat layer. Remember that
    // the clearcoat can have its own roughness and its own normal.
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat = in.material.clearcoat;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_perceptual_roughness = in.material.clearcoat_perceptual_roughness;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_roughness = lighting::perceptualRoughnessToRoughness(clearcoat_perceptual_roughness);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_N = in.clearcoat_N;
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_NdotV = max(dot(clearcoat_N, in.V), 0.0001);
    @if(STANDARD_MATERIAL_CLEARCOAT)
    let clearcoat_R = reflect(-in.V, clearcoat_N);

    let diffuse_color = calculate_diffuse_color(
        output_color.rgb,
        metallic,
        specular_transmission,
        diffuse_transmission
    );

    // Diffuse transmissive strength is inversely related to metallicity and specular transmission, but directly related to diffuse transmission
    let diffuse_transmissive_color = output_color.rgb * (1.0 - metallic) * (1.0 - specular_transmission) * diffuse_transmission;

    // Calculate the world position of the second Lambertian lobe used for diffuse transmission, by subtracting material thickness
    let diffuse_transmissive_lobe_world_position = in.world_position - vec4<f32>(in.world_normal, 0.0) * thickness;

    let F0 = calculate_F0(output_color.rgb, metallic, reflectance);
    let F_ab = lighting::F_AB(perceptual_roughness, NdotV);

    var direct_light: vec3<f32> = vec3<f32>(0.0);

    // Transmitted Light (Specular and Diffuse)
    var transmitted_light: vec3<f32> = vec3<f32>(0.0);

    // Pack all the values into a structure.
    var lighting_input: lighting::LightingInput;
    lighting_input.layers[LAYER_BASE].NdotV = NdotV;
    lighting_input.layers[LAYER_BASE].N = in.N;
    lighting_input.layers[LAYER_BASE].R = R;
    lighting_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    lighting_input.layers[LAYER_BASE].roughness = roughness;
    lighting_input.P = in.world_position.xyz;
    lighting_input.V = in.V;
    lighting_input.diffuse_color = diffuse_color;
    lighting_input.metallic = metallic;
    lighting_input.F0_dielectric = calculate_F0_dielectric(reflectance);
    lighting_input.F0_metallic = output_color.rgb;
    lighting_input.F_ab = F_ab;
@if(STANDARD_MATERIAL_CLEARCOAT) {
    lighting_input.layers[LAYER_CLEARCOAT].NdotV = clearcoat_NdotV;
    lighting_input.layers[LAYER_CLEARCOAT].N = clearcoat_N;
    lighting_input.layers[LAYER_CLEARCOAT].R = clearcoat_R;
    lighting_input.layers[LAYER_CLEARCOAT].perceptual_roughness = clearcoat_perceptual_roughness;
    lighting_input.layers[LAYER_CLEARCOAT].roughness = clearcoat_roughness;
    lighting_input.clearcoat_strength = clearcoat;
}
@if(STANDARD_MATERIAL_ANISOTROPY) {
    lighting_input.anisotropy = in.anisotropy_strength;
    lighting_input.Ta = in.anisotropy_T;
    lighting_input.Ba = in.anisotropy_B;
}

    // And do the same for transmissive if we need to.
    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    var transmissive_lighting_input: lighting::LightingInput;
@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
    transmissive_lighting_input.layers[LAYER_BASE].NdotV = 1.0;
    transmissive_lighting_input.layers[LAYER_BASE].N = -in.N;
    transmissive_lighting_input.layers[LAYER_BASE].R = vec3(0.0);
    transmissive_lighting_input.layers[LAYER_BASE].perceptual_roughness = 1.0;
    transmissive_lighting_input.layers[LAYER_BASE].roughness = 1.0;
    transmissive_lighting_input.P = diffuse_transmissive_lobe_world_position.xyz;
    transmissive_lighting_input.V = -in.V;
    transmissive_lighting_input.diffuse_color = diffuse_transmissive_color;
    transmissive_lighting_input.metallic = 0.0;
    transmissive_lighting_input.F0_dielectric = vec3(0.0);
    transmissive_lighting_input.F0_metallic = vec3(0.0);
    transmissive_lighting_input.F_ab = vec2(0.1);
@if(STANDARD_MATERIAL_CLEARCOAT) {
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].NdotV = 0.0;
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].N = vec3(0.0);
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].R = vec3(0.0);
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].perceptual_roughness = 0.0;
    transmissive_lighting_input.layers[LAYER_CLEARCOAT].roughness = 0.0;
    transmissive_lighting_input.clearcoat_strength = 0.0;
}
@if(STANDARD_MATERIAL_ANISOTROPY) {
    transmissive_lighting_input.anisotropy = in.anisotropy_strength;
    transmissive_lighting_input.Ta = in.anisotropy_T;
    transmissive_lighting_input.Ba = in.anisotropy_B;
}
}

    let view_z = dot(vec4<f32>(
        view_bindings::view.view_from_world[0].z,
        view_bindings::view.view_from_world[1].z,
        view_bindings::view.view_from_world[2].z,
        view_bindings::view.view_from_world[3].z
    ), in.world_position);
    let cluster_index = clustering::view_fragment_cluster_index(in.frag_coord.xy, view_z, in.is_orthographic);
    var clusterable_object_index_ranges =
        clustering::unpack_clusterable_object_index_ranges(cluster_index);

    @if(CONTACT_SHADOWS)
    let contact_shadow_steps = view_bindings::contact_shadows_settings.linear_steps;
    @if(CONTACT_SHADOWS)
    let contact_shadow_enabled = contact_shadow_steps > 0u;

    // Point lights (direct)
    for (var i: u32 = clusterable_object_index_ranges.first_point_light_index_offset;
            i < clusterable_object_index_ranges.first_spot_light_index_offset;
            i = i + 1u) {
        let light_id = clustering::get_clusterable_object_id(i);

        // If we're lightmapped, disable diffuse contribution from the light if
        // requested, to avoid double-counting light.
        @if(LIGHTMAP)
        let enable_diffuse =
            (view_bindings::clustered_lights.data[light_id].flags &
                mesh_view_types::POINT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) != 0u;
        @else   // LIGHTMAP
        let enable_diffuse = true;

        var shadow: f32 = 1.0;
        if ((in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
                && (view_bindings::clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_point_shadow(light_id, in.world_position, in.world_normal, in.frag_coord.xy);
        }

        @if(CONTACT_SHADOWS && DEPTH_PREPASS)
        if contact_shadow_enabled && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u && shadow > 0.0 &&
                (view_bindings::clustered_lights.data[light_id].flags &
                    mesh_view_types::POINT_LIGHT_FLAGS_CONTACT_SHADOWS_ENABLED_BIT) != 0u {
            let L = normalize(view_bindings::clustered_lights.data[light_id].position_radius.xyz - in.world_position.xyz);
            shadow *= calculate_contact_shadow(in.world_position.xyz, in.frag_coord.xy, L, contact_shadow_steps);
        }

        let light_contrib = lighting::point_light(light_id, &lighting_input, enable_diffuse, true);
        direct_light += light_contrib * shadow;

@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
        // world position, inverted normal and view vectors, and the following simplified
        // values for a fully diffuse transmitted light contribution approximation:
        //
        // roughness = 1.0;
        // NdotV = 1.0;
        // R = vec3<f32>(0.0) // doesn't really matter
        // F_ab = vec2<f32>(0.1)
        // F0 = vec3<f32>(0.0)
        var transmitted_shadow: f32 = 1.0;
        if ((in.flags & (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)) == (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)
                && (view_bindings::clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            transmitted_shadow = shadows::fetch_point_shadow(light_id, diffuse_transmissive_lobe_world_position, -in.world_normal, in.frag_coord.xy);
        }

        let transmitted_light_contrib =
            lighting::point_light(light_id, &transmissive_lighting_input, enable_diffuse, true);
        transmitted_light += transmitted_light_contrib * transmitted_shadow;
}
    }

    // Spot lights (direct)
    for (var i: u32 = clusterable_object_index_ranges.first_spot_light_index_offset;
            i < clusterable_object_index_ranges.first_rect_light_index_offset;
            i = i + 1u) {
        let light_id = clustering::get_clusterable_object_id(i);

        // If we're lightmapped, disable diffuse contribution from the light if
        // requested, to avoid double-counting light.
        @if(LIGHTMAP)
        let enable_diffuse =
            (view_bindings::clustered_lights.data[light_id].flags &
                mesh_view_types::POINT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) != 0u;
        @else   // LIGHTMAP
        let enable_diffuse = true;

        var shadow: f32 = 1.0;
        if ((in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
                && (view_bindings::clustered_lights.data[light_id].flags &
                    mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow = shadows::fetch_spot_shadow(
                light_id,
                in.world_position,
                in.world_normal,
                view_bindings::clustered_lights.data[light_id].shadow_map_near_z,
                in.frag_coord.xy,
            );
        }

        @if(CONTACT_SHADOWS && DEPTH_PREPASS)
        if contact_shadow_enabled && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u && shadow > 0.0 &&
                (view_bindings::clustered_lights.data[light_id].flags &
                    mesh_view_types::POINT_LIGHT_FLAGS_CONTACT_SHADOWS_ENABLED_BIT) != 0u {
            let L = normalize(view_bindings::clustered_lights.data[light_id].position_radius.xyz - in.world_position.xyz);
            shadow *= calculate_contact_shadow(in.world_position.xyz, in.frag_coord.xy, L, contact_shadow_steps);
        }

        let light_contrib = lighting::spot_light(light_id, &lighting_input, enable_diffuse);
        direct_light += light_contrib * shadow;

@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
        // world position, inverted normal and view vectors, and the following simplified
        // values for a fully diffuse transmitted light contribution approximation:
        //
        // roughness = 1.0;
        // NdotV = 1.0;
        // R = vec3<f32>(0.0) // doesn't really matter
        // F_ab = vec2<f32>(0.1)
        // F0 = vec3<f32>(0.0)
        var transmitted_shadow: f32 = 1.0;
        if ((in.flags & (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)) == (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)
                && (view_bindings::clustered_lights.data[light_id].flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            transmitted_shadow = shadows::fetch_spot_shadow(
                light_id,
                diffuse_transmissive_lobe_world_position,
                -in.world_normal,
                view_bindings::clustered_lights.data[light_id].shadow_map_near_z,
                in.frag_coord.xy,
            );
        }

        let transmitted_light_contrib =
            lighting::spot_light(light_id, &transmissive_lighting_input, enable_diffuse);
        transmitted_light += transmitted_light_contrib * transmitted_shadow;
}
    }

    // directional lights (direct)
    let n_directional_lights = view_bindings::lights.n_directional_lights;
    for (var i: u32 = 0u; i < n_directional_lights; i = i + 1u) {
        // check if this light should be skipped, which occurs if this light does not intersect with the view
        // note point and spot lights aren't skippable, as the relevant lights are filtered in `assign_lights_to_clusters`
        let light = &view_bindings::lights.directional_lights[i];

        // If we're lightmapped, disable diffuse contribution from the light if
        // requested, to avoid double-counting light.
        @if(LIGHTMAP)
        let enable_diffuse =
            ((*light).flags &
                mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE_BIT) !=
                0u;
        @else   // LIGHTMAP
        let enable_diffuse = true;

        // VOXELDUST PATCH (the surface's own sunlit share, ruling B302): `directional_shadow_factor` is the share of the star's
        // direct light the surface itself lets through (the ground's parallax self-shadow, B187; the far forest's canopy term,
        // its crowns' and floor's sunlit shares) — no shadow map's word — so it applies whether or not the shadow maps are on
        // (MEASURED 2026-11-28: with the eye past the shadows' reach the maps are off and the far forest drew fully sunlit; one
        // for every other surface).
        var shadow: f32 = in.directional_shadow_factor;
        if ((in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u
                && (view_bindings::lights.directional_lights[i].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            shadow *= shadows::fetch_directional_shadow(i, in.world_position, in.world_normal, view_z, in.frag_coord.xy);
        }

        @if(CONTACT_SHADOWS && DEPTH_PREPASS)
        if contact_shadow_enabled && (in.flags & MESH_FLAGS_SHADOW_RECEIVER_BIT) != 0u && shadow > 0.0 &&
                (view_bindings::lights.directional_lights[i].flags &
                    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_CONTACT_SHADOWS_ENABLED_BIT) != 0u {
            let L = view_bindings::lights.directional_lights[i].direction_to_light;
            shadow *= calculate_contact_shadow(in.world_position.xyz, in.frag_coord.xy, L, contact_shadow_steps);
        }

        var light_contrib = lighting::directional_light(i, &lighting_input, enable_diffuse);

        @if(DIRECTIONAL_LIGHT_SHADOW_MAP_DEBUG_CASCADES)
        light_contrib = shadows::cascade_debug_visualization(light_contrib, i, view_z);
        direct_light += light_contrib * shadow;

@if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
        // world position, inverted normal and view vectors, and the following simplified
        // values for a fully diffuse transmitted light contribution approximation:
        //
        // roughness = 1.0;
        // NdotV = 1.0;
        // R = vec3<f32>(0.0) // doesn't really matter
        // F_ab = vec2<f32>(0.1)
        // F0 = vec3<f32>(0.0)
        var transmitted_shadow: f32 = 1.0;
        if ((in.flags & (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)) == (MESH_FLAGS_SHADOW_RECEIVER_BIT | MESH_FLAGS_TRANSMITTED_SHADOW_RECEIVER_BIT)
                && (view_bindings::lights.directional_lights[i].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
            transmitted_shadow = shadows::fetch_directional_shadow(i, diffuse_transmissive_lobe_world_position, -in.world_normal, view_z, in.frag_coord.xy);
        }

        let transmitted_light_contrib =
            lighting::directional_light(i, &transmissive_lighting_input, enable_diffuse);
        transmitted_light += transmitted_light_contrib * transmitted_shadow;
}
    }

@if(AREA_LIGHT_LUTS) {
    // Rect lights
    // This combines a clustered path if AVAILABLE_STORAGE_BUFFER_BINDINGS >= 3
    // and a non-clustered fallback for WebGL2.
@if(AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_start = clusterable_object_index_ranges.first_rect_light_index_offset;
@if(AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_end = clusterable_object_index_ranges.first_reflection_probe_index_offset;
@if(!AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_start = 0u;
@if(!AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
    let rect_light_end = view_bindings::lights.n_rect_lights;
    for (var i: u32 = rect_light_start; i < rect_light_end; i = i + 1u) {
@if(AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
        var light = lighting::unpack_clustered_rect_light(clustering::get_clusterable_object_id(i));
@if(!AVAILABLE_STORAGE_BUFFER_BINDINGS__GE_3)
        var light = view_bindings::lights.rect_lights[i];
        let enable_diffuse = true;
        let light_contrib = lighting::rect_light(&light, &lighting_input, enable_diffuse);
        direct_light += light_contrib;

    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION) {
        let transmitted_light_contrib =
            lighting::rect_light(&light, &transmissive_lighting_input, enable_diffuse);
        transmitted_light += transmitted_light_contrib;
    }
    }
}

    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    // NOTE: We use the diffuse transmissive color, the second Lambertian lobe's calculated
    // world position, inverted normal and view vectors, and the following simplified
    // values for a fully diffuse transmitted light contribution approximation:
    //
    // perceptual_roughness = 1.0;
    // NdotV = 1.0;
    // F0 = vec3<f32>(0.0)
    // diffuse_occlusion = vec3<f32>(1.0)
    transmitted_light += ambient::ambient_light(diffuse_transmissive_lobe_world_position, -in.N, -in.V, 1.0, diffuse_transmissive_color, vec3<f32>(0.0), 1.0, vec3<f32>(1.0));

    // Diffuse indirect lighting can come from a variety of sources. The
    // priority goes like this:
    //
    // 1. Lightmap (highest)
    // 2. Irradiance volume
    // 3. Environment map (lowest)
    //
    // When we find a source of diffuse indirect lighting, we stop accumulating
    // any more diffuse indirect light. This avoids double-counting if, for
    // example, both lightmaps and irradiance volumes are present.

    var indirect_light = vec3(0.0f);
    var found_diffuse_indirect = false;

@if(LIGHTMAP) {
    indirect_light += in.lightmap_light * diffuse_color;
    found_diffuse_indirect = true;
}

    @if(IRRADIANCE_VOLUME)
    // Irradiance volume light (indirect)
    if (!found_diffuse_indirect) {
        let irradiance_volume_light = irradiance_volume::irradiance_volume_light(
            in.world_position.xyz,
            in.N,
            &clusterable_object_index_ranges,
        );
        indirect_light += irradiance_volume_light * diffuse_color * diffuse_occlusion;
        found_diffuse_indirect = true;
    }

    // Environment map light (indirect)
@if(ENVIRONMENT_MAP) {
    // If screen space reflections are going to be used for this material, only
    // accumulate the diffuse part of the environment map light. The SSR shader
    // will accumulate the specular part (including the environment map fallback
    // if SSR misses).
    @if(SCREEN_SPACE_REFLECTIONS)
    let use_ssr = perceptual_roughness <= view_bindings::ssr_settings.max_perceptual_roughness
        && perceptual_roughness >= view_bindings::ssr_settings.min_perceptual_roughness;
    @else   // SCREEN_SPACE_REFLECTIONS
    let use_ssr = false;

    @if(STANDARD_MATERIAL_ANISOTROPY)
    var bent_normal_lighting_input = lighting_input;
    @if(STANDARD_MATERIAL_ANISOTROPY)
    bend_normal_for_anisotropy(&bent_normal_lighting_input);
    @if(STANDARD_MATERIAL_ANISOTROPY)
    let environment_map_lighting_input = &bent_normal_lighting_input;
    @else   // STANDARD_MATERIAL_ANISOTROPY
    let environment_map_lighting_input = &lighting_input;

    let environment_light = environment_map::environment_map_light(
        environment_map_lighting_input,
        &clusterable_object_index_ranges,
        found_diffuse_indirect,
    );

    indirect_light += environment_light.diffuse * diffuse_occlusion;
    if (!use_ssr) {
        indirect_light += environment_light.specular * specular_occlusion;
    }
}

    // Ambient light (indirect)
    // If we are lightmapped, disable the ambient contribution if requested.
    // This is to avoid double-counting ambient light. (It might be part of the lightmap)
    @if(LIGHTMAP)
    let enable_ambient = (view_bindings::lights.ambient_light_flags & mesh_view_types::AMBIENT_LIGHT_FLAGS_AFFECTS_LIGHTMAPPED_MESHES_BIT) != 0u;
    @else   // LIGHTMAP
    let enable_ambient = true;
    if (enable_ambient) {
        indirect_light += ambient::ambient_light(in.world_position, in.N, in.V, NdotV, diffuse_color, F0, perceptual_roughness, diffuse_occlusion);
    }

    // we'll use the specular component of the transmitted environment
    // light in the call to `specular_transmissive_light()` below
    var specular_transmitted_environment_light = vec3<f32>(0.0);

@if(ENVIRONMENT_MAP) {

@if(STANDARD_MATERIAL_DIFFUSE_OR_SPECULAR_TRANSMISSION) {
    // NOTE: We use the diffuse transmissive color, inverted normal and view vectors,
    // and the following simplified values for the transmitted environment light contribution
    // approximation:
    //
    // diffuse_color = vec3<f32>(1.0) // later we use `diffuse_transmissive_color` and `specular_transmissive_color`
    // NdotV = 1.0;
    // R = T // see definition below
    // F0 = vec3<f32>(1.0) (using F0_dielectric = 1, F0_metallic = 0 and metallic = 0)
    // diffuse_occlusion = 1.0
    //
    // (This one is slightly different from the other light types above, because the environment
    // map light returns both diffuse and specular components separately, and we want to use both)

    let T = -normalize(
        in.V + // start with view vector at entry point
        refract(in.V, -in.N, 1.0 / ior) * thickness // add refracted vector scaled by thickness, towards exit point
    ); // normalize to find exit point view vector

    var transmissive_environment_light_input: lighting::LightingInput;
    transmissive_environment_light_input.diffuse_color = vec3(1.0);
    transmissive_environment_light_input.layers[LAYER_BASE].NdotV = 1.0;
    transmissive_environment_light_input.P = in.world_position.xyz;
    transmissive_environment_light_input.layers[LAYER_BASE].N = -in.N;
    transmissive_environment_light_input.V = in.V;
    transmissive_environment_light_input.layers[LAYER_BASE].R = T;
    transmissive_environment_light_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    transmissive_environment_light_input.layers[LAYER_BASE].roughness = roughness;
    transmissive_environment_light_input.metallic = 0.0;
    transmissive_environment_light_input.F0_dielectric = vec3<f32>(1.0);
    transmissive_environment_light_input.F0_metallic = vec3<f32>(0.0);
    transmissive_environment_light_input.F_ab = vec2(0.1);
@if(STANDARD_MATERIAL_CLEARCOAT) {
    // No clearcoat.
    transmissive_environment_light_input.clearcoat_strength = 0.0;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].NdotV = 0.0;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].N = in.N;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].R = vec3(0.0);
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].perceptual_roughness = 0.0;
    transmissive_environment_light_input.layers[LAYER_CLEARCOAT].roughness = 0.0;
}

    let transmitted_environment_light = environment_map::environment_map_light(
        &transmissive_environment_light_input,
        &clusterable_object_index_ranges,
        false,
    );

    @if(STANDARD_MATERIAL_DIFFUSE_TRANSMISSION)
    transmitted_light += transmitted_environment_light.diffuse * diffuse_transmissive_color;
    @if(STANDARD_MATERIAL_SPECULAR_TRANSMISSION)
    specular_transmitted_environment_light = transmitted_environment_light.specular * specular_transmissive_color;

}

}

    var emissive_light = emissive.rgb * output_color.a;

    // "The clearcoat layer is on top of emission in the layering stack.
    // Consequently, the emission is darkened by the Fresnel term."
    //
    // <https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_clearcoat/README.md#emission>
    @if(STANDARD_MATERIAL_CLEARCOAT) {
    // VOXELDUST PATCH (the water's coat, slice V4): the coat's normal reflectance is water's.
    let clearcoat_fresnel = lighting::F_Schlick(lighting::WATER_COAT_F0, 1.0, clearcoat_NdotV);
    emissive_light = emissive_light * (1.0 - clearcoat * clearcoat_fresnel);
    }

    emissive_light = emissive_light * mix(1.0, view_bindings::view.exposure, emissive.a);

@if(STANDARD_MATERIAL_SPECULAR_TRANSMISSION) {
    transmitted_light += transmission::specular_transmissive_light(in.world_position, in.frag_coord.xyz, view_z, in.N, in.V, F0, ior, thickness, perceptual_roughness, specular_transmissive_color, specular_transmitted_environment_light).rgb;

    if (in.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ATTENUATION_ENABLED_BIT) != 0u
        && in.material.attenuation_distance != 0.0 {
        // Compute light attenuation using Beer's law.
        let transmittance = pow(
            in.material.attenuation_color.rgb,
            vec3<f32>(thickness / in.material.attenuation_distance),
        );
        transmitted_light *= transmittance;
    }
}

    // Total light
    output_color = vec4<f32>(
        (view_bindings::view.exposure * (transmitted_light + direct_light + indirect_light)) + emissive_light,
        output_color.a
    );

    output_color = clustering::cluster_debug_visualization(
        output_color,
        view_z,
        in.is_orthographic,
        clusterable_object_index_ranges,
        cluster_index,
    );

    return output_color;
}

@if(DISTANCE_FOG)
fn apply_fog(
    fog_params: mesh_view_types::Fog,
    input_color: vec4<f32>,
    fragment_world_position: vec3<f32>,
    view_world_position: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> vec4<f32> {
    let view_to_world = fragment_world_position.xyz - view_world_position.xyz;

    // `length()` is used here instead of just `view_to_world.z` since that produces more
    // high quality results, especially for denser/smaller fogs. we get a "curved"
    // fog shape that remains consistent with camera rotation, instead of a "linear"
    // fog shape that looks a bit fake
    let distance = length(view_to_world);

    // Calculate view_z for shadow cascade selection
    let view_pos = view_transformations::position_world_to_view(fragment_world_position);
    let view_z = view_pos.z;

    // Approximate surface normal using view direction for shadow sampling
    let view_direction_normal = normalize(-view_to_world);
    let fragment_world_position_vec4 = vec4<f32>(fragment_world_position, 1.0);

    var scattering = vec3<f32>(0.0);
    if fog_params.directional_light_color.a > 0.0 {
        let view_to_world_normalized = view_to_world / distance;
        let n_directional_lights = view_bindings::lights.n_directional_lights;
        for (var i: u32 = 0u; i < n_directional_lights; i = i + 1u) {
            let light = view_bindings::lights.directional_lights[i];
            let scattering_contribution = pow(
                max(
                    dot(view_to_world_normalized, light.direction_to_light),
                    0.0
                ),
                fog_params.directional_light_exponent
            ) * light.color.rgb * view_bindings::view.exposure;

            // Sample shadow map to attenuate inscattering in shadowed areas
            var shadow: f32 = 1.0;
            if ((light.flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u) {
                shadow = shadows::fetch_directional_shadow(i, fragment_world_position_vec4, view_direction_normal, view_z, frag_coord_xy);
            }
            scattering += scattering_contribution * shadow;
        }
    }

    if fog_params.mode == mesh_view_types::FOG_MODE_LINEAR {
        return package::render::fog::linear_fog(fog_params, input_color, distance, scattering);
    } else if fog_params.mode == mesh_view_types::FOG_MODE_EXPONENTIAL {
        return package::render::fog::exponential_fog(fog_params, input_color, distance, scattering);
    } else if fog_params.mode == mesh_view_types::FOG_MODE_EXPONENTIAL_SQUARED {
        return package::render::fog::exponential_squared_fog(fog_params, input_color, distance, scattering);
    } else if fog_params.mode == mesh_view_types::FOG_MODE_ATMOSPHERIC {
        return package::render::fog::atmospheric_fog(fog_params, input_color, distance, scattering);
    } else {
        return input_color;
    }
}

@if(PREMULTIPLY_ALPHA)
fn premultiply_alpha(standard_material_flags: u32, color: vec4<f32>) -> vec4<f32> {
// `Blend`, `Premultiplied` and `Alpha` all share the same `BlendState`. Depending
// on the alpha mode, we premultiply the color channels by the alpha channel value,
// (and also optionally replace the alpha value with 0.0) so that the result produces
// the desired blend mode when sent to the blending operation.
@if(BLEND_PREMULTIPLIED_ALPHA) {
    // For `BlendState::PREMULTIPLIED_ALPHA_BLENDING` the blend function is:
    //
    //     result = 1 * src_color + (1 - src_alpha) * dst_color
    let alpha_mode = standard_material_flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    if alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_ADD {
        // Here, we premultiply `src_color` by `src_alpha`, and replace `src_alpha` with 0.0:
        //
        //     src_color *= src_alpha
        //     src_alpha = 0.0
        //
        // We end up with:
        //
        //     result = 1 * (src_alpha * src_color) + (1 - 0) * dst_color
        //     result = src_alpha * src_color + 1 * dst_color
        //
        // Which is the blend operation for additive blending
        return vec4<f32>(color.rgb * color.a, 0.0);
    } else {
        // Here, we don't do anything, so that we get premultiplied alpha blending. (As expected)
        return color.rgba;
    }
}
// `Multiply` uses its own `BlendState`, but we still need to premultiply here in the
// shader so that we get correct results as we tweak the alpha channel
@if(BLEND_MULTIPLY) {
    // The blend function is:
    //
    //     result = dst_color * src_color + (1 - src_alpha) * dst_color
    //
    // We premultiply `src_color` by `src_alpha`:
    //
    //     src_color *= src_alpha
    //
    // We end up with:
    //
    //     result = dst_color * (src_color * src_alpha) + (1 - src_alpha) * dst_color
    //     result = src_alpha * (src_color * dst_color) + (1 - src_alpha) * dst_color
    //
    // Which is the blend operation for multiplicative blending with arbitrary mixing
    // controlled by the source alpha channel
    return vec4<f32>(color.rgb * color.a, color.a);
}
}

/// fog, alpha premultiply
/// for non-hdr cameras, tonemapping and debanding
fn main_pass_post_lighting_processing(
    pbr_input: pbr_types::PbrInput,
    input_color: vec4<f32>,
) -> vec4<f32> {
    var output_color = input_color;

    @if(DISTANCE_FOG)
    // fog
    if ((pbr_input.material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT) != 0u) {
        output_color = apply_fog(
            view_bindings::fog,
            output_color,
            pbr_input.world_position.xyz,
            view_bindings::view.world_position.xyz,
            pbr_input.frag_coord.xy,
        );
    }

@if(TONEMAP_IN_SHADER) {
    output_color = tone_mapping(output_color, view_bindings::view.color_grading);
@if(DEBAND_DITHER) {
    var output_rgb = output_color.rgb;
    output_rgb = powsafe(output_rgb, 1.0 / 2.2);
    output_rgb += screen_space_dither(pbr_input.frag_coord.xy);
    // This conversion back to linear space is required because our output texture format is
    // SRGB; the GPU will assume our output is linear and will apply an SRGB conversion.
    output_rgb = powsafe(output_rgb, 2.2);
    output_color = vec4(output_rgb, output_color.a);
}
}
    @if(PREMULTIPLY_ALPHA)
    output_color = premultiply_alpha(pbr_input.material.flags, output_color);
    return output_color;
}
