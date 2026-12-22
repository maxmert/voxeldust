struct Atmosphere {
    ground_albedo: vec3<f32>,
    /// Radius of the planet
    /// Units: m
    inner_radius: f32,
    /// Radius at which we consider the atmosphere to 'end' for out calculations (from center of planet)
    /// Units: m
    outer_radius: f32,
    /// Transform from world space to atmosphere space, inverse of the atmosphere entity's transform
    world_to_atmosphere: mat4x4<f32>,
    // VOXELDUST PATCH (the air under its ground, 2026-09-30; `AtmosphereBelow`): under the inner sphere every term holds
    // its value at the sphere and one term (the molecules) grows by its exponential law.
    below_scattering: vec3<f32>, // the growing term's scattering at the sphere, units: 1/m
    below_scale_height: f32, // its scale height, units: m
    below_extinction: vec3<f32>, // the whole medium's extinction at the sphere, units: 1/m
    below_floor_radius: f32, // no drawn ground stands lower; a pixel's sky ray ends here, units: m
}

struct AtmosphereSettings {
    transmittance_lut_size: vec2<u32>,
    multiscattering_lut_size: vec2<u32>,
    sky_view_lut_size: vec2<u32>,
    aerial_view_lut_size: vec3<u32>,
    transmittance_lut_samples: u32,
    multiscattering_lut_dirs: u32,
    multiscattering_lut_samples: u32,
    sky_view_lut_samples: u32,
    aerial_view_lut_samples: u32,
    aerial_view_lut_max_distance: f32,
    sky_max_samples: u32,
    rendering_method: u32,
    // VOXELDUST PATCH (the points pass): one where the sky pass adds the sun's disc on sky pixels; nought where the points
    // pass draws it after the reconstruction.
    sun_disk_on_sky: u32,
    // VOXELDUST PATCH (being in the water, ruling B331's V3b): one where a water stands over the eye's column, and the eye's
    // depth under it, metres (positive under the surface).
    water_on: u32,
    water_depth_m: f32,
}

/// "Atmosphere space" uses local up for the zenith so the horizon-detail
/// parameterization concentrates texels at the viewer's horizon. Azimuth uses a
/// world-fixed reference so the terminator stays stable when tilting the camera.
struct AtmosphereTransforms {
    world_from_atmosphere: mat4x4<f32>,
    atmosphere_from_world: mat4x4<f32>,
}

// VOXELDUST PATCH (the clouds' shadow, 2026-10-26; its cascades by ruling B153): the clouds' Beer shadow map's statement
// (`CloudShadowUniform`).
struct CloudShadow {
    cascades: array<vec4<f32>, 8>,
    // VOXELDUST PATCH (2026-10-31): each cascade's drift since its march (xyz, metres, render axes).
    shift: array<vec4<f32>, 8>,
    right: vec4<f32>,
    up: vec4<f32>,
    sun: vec4<f32>,
    planet_from_render: mat4x4<f32>,
    bottom_radius: f32,
    top_height: f32,
    bottom_height: f32,
    count: u32,
    // VOXELDUST PATCH (ruling B157): the cloud droplets' asymmetry, the slab law's `g` (the droplets' phase's mean cosine).
    droplet_g: f32,
    // VOXELDUST PATCH (2026-12-22): how fast the clouds' highest top rises and their lowest base falls along the ground there,
    // metres a metre: the map's march passes the empty air over the clouds in whole steps this bounds, and ends under them by it.
    reach_slope: f32,
    // VOXELDUST PATCH (WP5 W5.2, 2026-12-17): THE WET GROUND'S MAP — the clouds' cover map over the eye's cap (its third channel
    // the ground's wetness by the rain that passed), its frame in the planet's axes: its centre, east and north (unit vectors)
    // and its reach (x the cap's angular radius; z one once baked).
    wet_centre: vec4<f32>,
    wet_east: vec4<f32>,
    wet_north: vec4<f32>,
    wet_reach: vec4<f32>,
    // VOXELDUST PATCH (ruling B405): the eye's place on the weather's lattice, a row a body plane (base bits, fraction bits).
    weather_x: vec4<u32>,
    weather_y: vec4<u32>,
    weather_z: vec4<u32>,
    // VOXELDUST PATCH (ruling B405): the season's snow line (a radius, m), its depth a metre over it, one where it applies.
    snow_line: vec4<f32>,
    // VOXELDUST PATCH (2026-12-21): the direction toward THE LIGHT the map shadows, as it stands this frame — a reader knows
    // the map's light by it; `sun` is the direction the map was marched along, which may lag it by the map's own tolerance.
    light: vec4<f32>,
}
