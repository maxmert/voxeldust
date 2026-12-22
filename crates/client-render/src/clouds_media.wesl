
// ★ THE CLOUDS' WEATHER AND MEDIUM (ruling B132; takram's three-clouds, MIT, © 2024 Shota Matsuda — `clouds.glsl`'s
// `sampleWeather`, `sampleMedia` and their helpers, `core/cubeSphere`'s relaxed coordinates; THIRD_PARTY_NOTICES.md): one
// module the clouds' march (`clouds_march.wesl`) and their Beer shadow map's march (`clouds_shadow.wesl`) both read, with
// takram's defaults. Every place in the PLANET'S frame, planet-centred, metres.

@group(0) @binding(21) var shape_tex: texture_3d<f32>;
@group(0) @binding(22) var linear_repeat: sampler;
@group(0) @binding(25) var shape_detail_tex: texture_3d<f32>;
@group(0) @binding(26) var local_weather_tex: texture_2d<f32>;
@group(0) @binding(27) var turbulence_tex: texture_2d<f32>;
// ★ THE CLIMATE'S COVER (C1, ruling B133): the year's cloud cover of the planet's climate cells, an even latitude–longitude
// texture (the climate grid's, south at the first row), longitude repeating and latitude clamped; and the coverage that
// draws a cover (`clouds_cover.wesl`: by the cover across, by the weather's level down; the low layer's in x, the middle
// layer's in y).
@group(0) @binding(33) var cover_tex: texture_2d<f32>;
@group(0) @binding(34) var cover_sampler: sampler;
// ★ THE CLOUDS' FLOOR (ruling B161; `clouds.rs`'s `cloud_floor`): the low layer's base over the sea's level, half a degree a
// texel in latitude and longitude — the ground's 16 km mean (the sea's level under the sea) and the season's condensation level
// over it from the climate record; takram's 750 m everywhere with no record or no ground yet.
@group(0) @binding(58) var cloud_floor_tex: texture_2d<f32>;
// ★ THE CLOUDS' COLUMN (ruling B162; `clouds.rs`'s `cloud_floor`): on the floor's grid, the season's bases' spread (x), the
// clouds' depth over their condensation level (y) and the tops' spread (z) — the boundary layer's laws on the climate
// (`vd_terrain::seasons::cloud_heights`), metres — and the condensation level over the ground (w: the mixed layer's depth, the
// thermals' own size); takram's column (no spread, 1 450 m deep, its 750 m base) with no record.
@group(0) @binding(59) var cloud_column_tex: texture_2d<f32>;
// ★ THE AIR UNDER THE CLOUDS (WP4, the weather design §18; `clouds.rs`'s `cloud_air`): on the floor's grid, the season's
// surface air at the sea's level (x, °C), the surface humidity (y, a share) and the texel's ground over the sea's level (z, m);
// one empty texel with no record.
@group(0) @binding(62) var cloud_air_tex: texture_2d<f32>;
@group(0) @binding(35) var coverage_lut: texture_2d<f32>;
// ★ THE SKY BODY'S STORMS (WP3, ruling B147 item 3): its systems as the weather book draws them this frame (`GpuStorm` in
// `clouds.rs`; one empty record when none), and the storm's cloud by its published composite (Field & Wood 2007's clear-sky
// ratio over its background, halved into a byte, on its 41 × 41 grid of 100 km, east across and poleward up).
struct Storm {
    // The centre's unit direction in the planet's frame, and the angular radius (the radius over the body's).
    centre: vec3<f32>,
    reach: f32,
    // The drift east and north, m/s; the central pressure's share of the surface pressure (negative a low); the strength
    // on its life's curve.
    drift: vec2<f32>,
    depth: f32,
    strength: f32,
}
@group(0) @binding(36) var<storage, read> storms: array<Storm>;
@group(0) @binding(37) var storm_table: texture_2d<f32>;
// ★ THE SHAPE'S EXPECTED VALUE (slice C5, the design's CR2: an octave under the footprint becomes its expected effect): for
// each layer (x, y, z, w) and a weather density from nought to one (64 texels across), the shape's threshold
// `remap(d, (1 − s)·amount, 1)` averaged over the shape noise's own values — measured once on the card from the shape
// texture itself (`clouds_cover.wesl`'s `shape_mean`), so the far field carries the near field's mean.
@group(0) @binding(38) var shape_mean_tex: texture_2d<f32>;
// ★ THE COVERAGE THAT DRAWS A COVER (C5; at every weather level since 2026-12-22): for a visible cover (64 texels across, nought
// to one) and, down it, a weather level (the finest first) over the sea's droplets and then over land's, takram's coverage at
// which that share of the columns shows cloud (x) — the shape and the detail noise erode each footprint to a smaller visible
// cloud, so it is measured on whole columns (`clouds_cover.wesl`'s `cover_visible` and `drawn_coverage`, on the card) — and the
// visible columns' effective thickness (y, [`cover_chi`]).
@group(0) @binding(39) var drawn_coverage_tex: texture_2d<f32>;
// ★ THE FAR PROFILE (C5): for each visible cover across (64) and each height of the low and middle layers down (48, from the
// low layer's base to the middle layer's top), the near field's mean extinction there (`clouds_cover.wesl`).
@group(0) @binding(47) var far_profile_tex: texture_2d<f32>;
// ★ THE COVER MAP (ruling B153): the place's cover (x) and the climate's wind there (yzw, m/s in the planet's frame) over the
// eye's visible cap, an azimuthal equidistant square round the eye's foot, baked by `clouds_cover_map.wesl` when the eye, the
// drift or the storms have moved it on — so the march and the shadow map read the parent field, the climate and the storms
// in one fetch (each sample used to sum the parent's octaves itself: 20 of the march's 24 ms).
struct CoverMap {
    // The cap's centre (the eye's foot), its east and its north, unit vectors in the planet's frame; the centre's w the bake's
    // seconds since the map's wind epoch (clouds.rs `COVER_EPOCH`).
    centre: vec4<f32>,
    east: vec4<f32>,
    north: vec4<f32>,
    // x: the cap's angular radius; y: the seconds since the map's wind epoch; z: one once baked; w: the body's radius, metres.
    reach: vec4<f32>,
}
@group(0) @binding(52) var cover_map_tex: texture_2d<f32>;
@group(0) @binding(53) var<uniform> cover_map: CoverMap;
// ★ THE MAP BEFORE THE LAST BAKE WHILE THE NEW ONE FADES IN (clouds.rs `COVER_FADE`): its texture and its statement as the
// map's, its reach's z the old map's weight (nought: no fade, the binding then the current map's).
@group(0) @binding(60) var cover_prev_tex: texture_2d<f32>;
@group(0) @binding(61) var<uniform> cover_prev: CoverMap;
// ★ THE CLOUDS' DRIFT (ruling B153): every scale of the field stands on the air and is carried by the climate's wind, and
// decorrelates over its own eddy's turnover — two independent draws of the scale, each carried since its own birth, turned
// into each other by `(cos θ, sin θ)` so the field's mean and spread hold at every instant (the clouds.rs side states them).
struct DriftPair {
    // The turn's cosine and sine, and each draw's age, seconds.
    turn: vec4<f32>,
    // Each draw's own offset (xyz, in its field's units).
    a: vec4<f32>,
    b: vec4<f32>,
}
struct CloudsDrift {
    // The parent field's octaves, from its break down.
    parent: array<DriftPair, 16>,
    // The weather tile (and the turbulence on it), the shape noise and the detail noise.
    weather: DriftPair,
    shape: DriftPair,
    detail: DriftPair,
    // x: the parent's break, metres (ruling B159: the body's synoptic scale in Earth's share; nought for none).
    body: vec4<f32>,
}
@group(0) @binding(54) var<uniform> drift: CloudsDrift;
// ★ THE CLOUDS' WATER (ruling B157, `clouds.rs`'s `CloudWater`): each water layer's adiabatic condensation rate by the body's
// own air, the droplets' number and spectrum over the sea and over land, the droplets' asymmetry.
struct CloudWater {
    // kg/m³ of liquid water per metre over the layer's base: x the low layer, y the middle.
    condensation: vec4<f32>,
    // The droplets a m³ (x the sea's, y land's) and the spectrum's k = r_v³/r_e³ (z the sea's, w land's).
    droplets: vec4<f32>,
    // x: the droplets' asymmetry (the slab law's g); y: the body's lapse, K/m (WP4).
    light: vec4<f32>,
}
@group(0) @binding(56) var<uniform> water: CloudWater;

// ★ THE FAR PROFILE'S HEIGHTS a surface (ruling B157: the table holds the sea's rows, then land's).
const FAR_ROWS: f32 = 48.0;

// One far-profile channel at a cover's column `x` (texels, fractional) and a row `z` (texels, fractional, within one surface's
// rows), on the surface `s` (0 the sea, 1 land).
fn far_texel(x: f32, z: f32, s: u32) -> vec4<f32> {
    let width = textureDimensions(far_profile_tex).x;
    let i = u32(floor(x));
    let i1 = min(i + 1u, width - 1u);
    let fx = x - f32(i);
    let zc = clamp(z, 0.0, FAR_ROWS - 1.0);
    let j = u32(floor(zc));
    let j1 = min(j + 1u, u32(FAR_ROWS) - 1u);
    let fz = zc - f32(j);
    let base = s * u32(FAR_ROWS);
    let a = mix(textureLoad(far_profile_tex, vec2<u32>(i, base + j), 0), textureLoad(far_profile_tex, vec2<u32>(i1, base + j), 0), fx);
    let b = mix(textureLoad(far_profile_tex, vec2<u32>(i, base + j1), 0), textureLoad(far_profile_tex, vec2<u32>(i1, base + j1), 0), fx);
    return mix(a, b, fz);
}

// ★ THE IN-CLOUD DEPTHS of the far field at a place (ruling B151): its clouds' vertical optical depth from `height` up to the
// layers' top, and their whole column — the mean's over the cover's share (the clouds stand on that share), from the table's
// second channel, between the sea's droplets and land's by the land's share there (ruling B157). The two-stream law's slab
// where the shadow map's coarse cascades hold only a mean transmittance.
// At a place's cover `local` and land's share `land` (2026-10-31: a sample reads its place once, [`local_cover_at`] and
// [`here_land`], and hands them to every reader of them).
fn far_in_cloud_depths(local: f32, land: f32, height: f32) -> vec2<f32> {
    let cover = max(local, 1.0e-3);
    let x = clamp(cover, 0.0, 1.0) * f32(textureDimensions(far_profile_tex).x - 1u);
    let z = (height - MIN_LAYER_HEIGHTS.x) / (MAX_LAYER_HEIGHTS.y - MIN_LAYER_HEIGHTS.x) * FAR_ROWS - 0.5;
    let at = mix(far_texel(x, z, 0u).g, far_texel(x, z, 1u).g, land);
    return vec2<f32>(at / cover, far_column(local, land));
}

// The whole column alone: [`far_in_cloud_depths`]'s second.
fn far_column(local: f32, land: f32) -> f32 {
    let cover = max(local, 1.0e-3);
    let x = clamp(cover, 0.0, 1.0) * f32(textureDimensions(far_profile_tex).x - 1u);
    return mix(far_texel(x, 0.0, 0u).g, far_texel(x, 0.0, 1u).g, land) / cover;
}

// ★ THE FAR FIELD'S MEAN EXTINCTION at a place's cover `cover` and land's share `land` and a height (C5): the table at the
// cover, between its texels, between the sea's droplets and land's by the land's share (ruling B157); nought outside the low
// and middle layers.
fn far_mean_extinction(cover: f32, land: f32, height: f32) -> f32 {
    let z = (height - MIN_LAYER_HEIGHTS.x) / (MAX_LAYER_HEIGHTS.y - MIN_LAYER_HEIGHTS.x) * FAR_ROWS - 0.5;
    if z < -0.5 || z > FAR_ROWS - 0.5 {
        return 0.0;
    }
    let x = clamp(cover, 0.0, 1.0) * f32(textureDimensions(far_profile_tex).x - 1u);
    return mix(far_texel(x, z, 0u).r, far_texel(x, z, 1u).r, land);
}

// The drawn coverage's table at the visible cover `cover` and the weather's level `level` (each between its texels), between the
// sea's droplets' rows and land's by the land's share `land` (ruling B157).
fn drawn_at(cover: f32, land: f32, level: f32) -> vec2<f32> {
    let size = vec2<f32>(textureDimensions(drawn_coverage_tex));
    // (Half the rows are the sea's.)
    let levels = 0.5 * size.y;
    let x = (clamp(cover, 0.0, 1.0) * (size.x - 1.0) + 0.5) / size.x;
    let y = clamp(level, 0.0, levels - 1.0) + 0.5;
    let sea = textureSampleLevel(drawn_coverage_tex, cover_sampler, vec2<f32>(x, y / size.y), 0.0).xy;
    let ground = textureSampleLevel(drawn_coverage_tex, cover_sampler, vec2<f32>(x, (y + levels) / size.y), 0.0).xy;
    return mix(sea, ground, land);
}

// ★ THE NEAR CLOUDS' EFFECTIVE THICKNESS at the visible cover `cover` (Cahalan et al. 1994's `χ`, at the finest level): the far
// field's in-cloud medium is `χ` of its mean.
fn cover_chi(cover: f32, land: f32) -> f32 {
    return drawn_at(cover, land, 0.0).y;
}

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
// The composite's storm radius and its half width, km (`storm_composite.rs`), and its grid.
const COMPOSITE_RADIUS_KM: f32 = 900.0;
const COMPOSITE_HALF_KM: f32 = 2000.0;
const COMPOSITE_CELL_KM: f32 = 100.0;
const COMPOSITE_CELLS: f32 = 41.0;

// ★ THE STORMS' CLEAR SKY at a place (`n`, a unit direction in the planet's frame): over the sky body's lows, the product of
// each one's composite clear-sky ratio at the place's offset from its centre — in its own radii, east and poleward (the
// southern hemisphere's mirrored, as the composite's), along the great circle from its centre — to the power of its
// strength, so a storm born at nought clouds nothing and a full-strength storm multiplies the planet's clear sky by its
// composite. A high draws nothing of its own (no published composite of an anticyclone's cloud).
fn storms_clear(n: vec3<f32>) -> f32 {
    var clear = 1.0;
    let count = arrayLength(&storms);
    for (var i = 0u; i < count; i++) {
        let s = storms[i];
        if s.reach <= 0.0 || s.depth >= 0.0 || s.strength <= 0.0 {
            continue;
        }
        let cos_d = dot(n, s.centre);
        let radii = acos(clamp(cos_d, -1.0, 1.0)) / s.reach;
        if radii * COMPOSITE_RADIUS_KM >= COMPOSITE_HALF_KM {
            continue;
        }
        // The centre's east and north (at a pole, any east: the composite's ring is round there).
        var east = cross(vec3<f32>(0.0, 0.0, 1.0), s.centre);
        if dot(east, east) < 1.0e-12 {
            east = vec3<f32>(0.0, 1.0, 0.0);
        }
        east = normalize(east);
        let north = cross(s.centre, east);
        let along = n - s.centre * cos_d;
        let length_along = length(along);
        var heading = vec2<f32>(1.0, 0.0);
        if length_along > 1.0e-9 {
            heading = vec2<f32>(dot(along, east), dot(along, north)) / length_along;
        }
        let poleward = select(-1.0, 1.0, s.centre.z >= 0.0);
        let km = vec2<f32>(heading.x, heading.y * poleward) * radii * COMPOSITE_RADIUS_KM;
        let uv = ((km + COMPOSITE_HALF_KM) / COMPOSITE_CELL_KM + 0.5) / COMPOSITE_CELLS;
        let ratio = 2.0 * textureSampleLevel(storm_table, cover_sampler, uv, 0.0).r;
        clear *= pow(ratio, s.strength);
    }
    return clear;
}

// ★ THE CLIMATE TEXTURE'S PLACE of a unit direction: longitude across, latitude down over the cells' rows between the two
// ghost rows past the poles (ruling B157, `clouds.rs`'s `with_poles`: the read at a pole is the polar row's mean).
fn climate_uv(n: vec3<f32>) -> vec2<f32> {
    let lat = asin(clamp(n.z, -1.0, 1.0));
    let lon = atan2(n.y, n.x);
    let height = f32(textureDimensions(cover_tex).y);
    return vec2<f32>(lon / TWO_PI + 1.0, ((lat / PI_MEDIA + 0.5) * (height - 2.0) + 1.0) / height);
}

// ★ A CLIMATE TEXTURE BETWEEN ITS TEXELS IN FULL PRECISION (2026-12-17, the weather films): the sampler's own bilinear weights
// hold eight bits — steps of a 256th of a cell, 860 m on the home planet (B153 found them in the wind) — so a law thresholding a
// field read so (the rain's share by its cover, the snow's by the air's warmth, the wet film) drew its edge along a step: a
// straight line kilometres long, kinked at a step's corner (MEASURED at a stand 1.5 km up: the rain and the wet ground ending at
// straight lines, B233). The texel quad is weighted in full precision ([`full_bilinear`]).
// ★ THE QUAD THE SHADER CHOOSES ITSELF (2026-12-20, ruling B418: the default cumulus at 60 km held thin straight cracks along the
// climate grid's rows and columns — B233). A gather's quad is the hardware's own choice, at its own sub-texel precision, while
// its weights were the shader's `fract(uv·size − 0.5)`: in a thin band at every texel boundary the two disagreed and the four
// texels were weighted as their neighbours' — a wrong floor, cover or wind along a line. Here the quad's origin is the shader's
// own and its four texels are loaded, so the weights and the quad always agree; the sampler's addressing kept (`cover_sampler`:
// across repeats, down clamps to the edge).
fn full_bilinear(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(t));
    let x = uv * vec2<f32>(size) - 0.5;
    let base = floor(x);
    let f = x - base;
    let i = vec2<i32>(base);
    let u0 = ((i.x % size.x) + size.x) % size.x;
    let u1 = (((i.x + 1) % size.x) + size.x) % size.x;
    let v0 = clamp(i.y, 0, size.y - 1);
    let v1 = clamp(i.y + 1, 0, size.y - 1);
    let a = textureLoad(t, vec2<i32>(u0, v0), 0);
    let b = textureLoad(t, vec2<i32>(u1, v0), 0);
    let c = textureLoad(t, vec2<i32>(u0, v1), 0);
    let d = textureLoad(t, vec2<i32>(u1, v1), 0);
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// ★ THE CLIMATE'S COVER at a place (`position` in the planet's frame): the climate cells' cover, between their centres.
fn climate_cover(position: vec3<f32>) -> f32 {
    let uv = climate_uv(normalize(position));
    return full_bilinear(cover_tex, uv).x;
}

// ★ THE CLIMATE'S WIND at a place (ruling B153; the record's year-mean lower-branch wind, the cover texture's second and third
// channels, east and north, m/s), in the planet's frame; none at a pole, where the cells' east is no direction.
// ★ BETWEEN THE CELLS' CENTRES IN FULL PRECISION (2026-10-31, the owner: small clouds flickering in a fast flight): every
// draw of the field stands where the wind has carried it since its birth — `wind × age`, ages of hours (the weather tile's
// draws up to six) — so the wind must be ONE function of the place. The cover map carried it resampled at each bake as half
// floats: MEASURED under a still eye with the map baked every frame, its centre moved within half a texel, the cloud tops'
// turrets jumped (32-pixel blocks 32 levels at the median, 15 a frame past 3; the reach a quarter octave out: 29 and 12; at
// the same centre 0.13 and none — the bake itself repeats). A hundredth of a metre a second over 7 200 s moves the shape
// noise 72 m. The sampler's own weights hold a few bits (steps of a 256th of a cell, 860 m on the home planet), so the
// cells' four texels (two gathers, the sampler's own quad and addressing) are weighted here in full precision.
fn climate_wind(n: vec3<f32>) -> vec3<f32> {
    let uv = climate_uv(n);
    let w = full_bilinear(cover_tex, uv).yz;
    return wind_east_north(n, w);
}

// A wind east and north `w` (m/s) at the unit direction `n`, in the planet's frame; none at a pole.
fn wind_east_north(n: vec3<f32>, w: vec2<f32>) -> vec3<f32> {
    let across = vec3<f32>(-n.y, n.x, 0.0);
    let l = length(across);
    if l < 1.0e-6 {
        return vec3<f32>(0.0);
    }
    let east = across / l;
    return east * w.x + cross(n, east) * w.y;
}

// ★ THE LAND'S SHARE at a place (ruling B157; the climate texture's fourth channel, folded by the client from its coast
// counts): the droplets' air, the sea's or land's, between the cells' centres.
fn land_share(position: vec3<f32>) -> f32 {
    let uv = climate_uv(normalize(position));
    return clamp(full_bilinear(cover_tex, uv).w, 0.0, 1.0);
}

// ★ ONE PLACE'S READINGS (ruling B159's speed), read once for a sample and passed to each reader of them: the place's
// unit direction, the climate texture's texel there (the cover, the wind east and north, the land's share), where it stands
// on the cover map (its uv and its share of the map's radius; past the map's rim with no map) and the wind that carries the
// field there (the climate's, [`climate_wind`]). Each reader read them again for itself before — the same values, now once.
struct Here {
    n: vec3<f32>,
    climate: vec4<f32>,
    map: vec3<f32>,
    wind: vec3<f32>,
    // The low and middle layers' own bounds at this place, over the sea's level ([`layers_at`]).
    layers: vec4<f32>,
}

// The floor's grid's uv of the unit direction `n` (longitude across, latitude down from the south).
fn floor_uv(n: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(n.y, n.x) / TWO_PI + 1.0, asin(clamp(n.z, -1.0, 1.0)) / PI_MEDIA + 0.5);
}

// ★ THE CLOUDS' FLOOR at the unit direction `n` (ruling B161): the season's condensation level over the ground there, over the
// sea's level; takram's 750 m with no record.
fn cloud_floor_at(n: vec3<f32>) -> f32 {
    let uv = floor_uv(n);
    return full_bilinear(cloud_floor_tex, uv).x;
}

// ★ THE CLOUDS' ADIABATIC FRACTION at the unit direction `n` (ruling B420; the floor texture's second channel): the share of
// the adiabatic water the clouds there keep — the climate's entraining parcel's; one with no record's fractions.
fn cloud_adiabatic_at(n: vec3<f32>) -> f32 {
    return clamp(full_bilinear(cloud_floor_tex, floor_uv(n)).y, 0.0, 1.0);
}

// ★ THE SAMPLE'S ADIABATIC FRACTION (the thickness law's bench, ruling B420): set by a reader where it takes a place's readings
// (`cloud_adiabatic_at`), read by `sample_media` — one (the adiabatic water whole) unless a reader states it.
var<private> media_adiabatic: f32 = 1.0;

// ★ THE LEAST DEPTH OF A VISIBLE CLOUD (the thickness law's bench, rulings B418, B420): the depth `h₁` at which an adiabatic
// cloud's optical depth from above reaches one (`τ(h) = (3/5)·β₁·h^(5/3)`, `β₁` the extinction a metre over its base at the water
// it keeps — the adiabatic's `f^(2/3)`), over a surface whose land share is `land` (the droplets' air).
fn form_least_depth(adiabatic: f32, land: f32) -> f32 {
    let beta1 = adiabatic_water(vec2<f32>(1.0), land).x * pow(clamp(adiabatic, 1.0e-3, 1.0), 2.0 / 3.0);
    return pow(5.0 / (3.0 * max(beta1, 1.0e-9)), 0.6);
}

// ★ THE CLOUDS' CAPPED SHARE at the unit direction `n` (the thickness law's bench, ruling B418; `cloud_floor_tex`'s third
// channel): one under a capped layer's inversion, nought where the parcels lift, between where the cells' regimes differ.
fn cloud_capped_at(n: vec3<f32>) -> f32 {
    return clamp(full_bilinear(cloud_floor_tex, floor_uv(n)).z, 0.0, 1.0);
}

// The sample's capped share (ruling B418), as `media_adiabatic`: nought (the parcels lift) unless a reader states it.
var<private> media_capped: f32 = 0.0;

// The sample's column (ruling B162's: bases' spread, depth, tops' spread, mixed layer's depth), as `media_adiabatic`: takram's
// unless a reader states it.
var<private> media_column: vec4<f32> = vec4<f32>(0.0, 1450.0, 0.0, 750.0);

// The sample's parcel deviate `ξ` (ruling B162), set where a reader takes its layers ([`layers_at`]): nought unless one does.
var<private> media_xi: f32 = 0.0;

// ★ THE SAMPLE'S OWN WHOLE COLUMN, its vertical optical depth (the thickness law's bench; 2026-12-22), set by `sample_media`: a
// column `h` thick holds `τ = (h/h₁)^(5/3)` of its own water ([`form_least_depth`]'s `h₁` holds one) — the slab its light
// diffuses in.
var<private> media_own_column: f32 = 0.0;

// The cloud over the sample in that column, its vertical optical depth, set beside it.
var<private> media_own_above: f32 = 0.0;

// ★ THE SAMPLE'S OWN COLUMN UNDER IT (2026-12-22), its vertical optical depth down to its layer's base, set by `sample_media`: the
// adiabatic extinction grows as the 2/3 power of the height over the base ([`adiabatic_water`]), so from the base up to a sample
// it sums to three fifths of the sample's own times that height, at the fullness the sample has.
var<private> media_own_below: f32 = 0.0;

// A reader's place readings for the thickness law (rulings B418, B420): the water the clouds keep, their regime and their
// column at `n`.
fn form_readings(n: vec3<f32>) {
    media_adiabatic = cloud_adiabatic_at(n);
    media_capped = cloud_capped_at(n);
    media_column = cloud_column_at(n);
}

// ★ THE CLOUDS' COLUMN at the unit direction `n` (ruling B162; `cloud_column_tex`).
fn cloud_column_at(n: vec3<f32>) -> vec4<f32> {
    return full_bilinear(cloud_column_tex, floor_uv(n));
}

// ★ TAKRAM'S PAIR OVER THE LAW'S COLUMN (ruling B162): the low layer (750–1 400 m) and the middle (1 000–2 200 m) keep their
// own shares of the column from the base to the top — the low from nought to 650/1 450, the middle from 250/1 450 to one — so
// the column's base and top are the law's and its inner make-up takram's. Its own column: [`TAKRAM_LAYERS`].
const LOW_TOP_SHARE: f32 = 0.44827586;
const MIDDLE_BASE_SHARE: f32 = 0.17241379;
const TAKRAM_LAYERS: vec4<f32> = vec4<f32>(750.0, 1400.0, 1000.0, 2200.0);
const TAKRAM_DEPTH: f32 = 1450.0;

// ★ THE PARCEL'S DEVIATE (ruling B162): each place's thermal carries its own humidity excess, a field as wide as the thermals
// (the mixed layer's depth: two octaves of the media's gradient noise at the place over that depth, carried with the clouds'
// own shape draws and turned as they turn) over its own spread — a standard deviate. MEASURED (`gradnoise_std.py`, 2·10⁵
// points of this noise, octaves one and a half at twice the frequency): the spread 0.2138, the largest excursion 4.59 of it.
const PARCEL_NOISE_SPREAD: f32 = 0.2138;
const PARCEL_DEVIATE_REACH: f32 = 4.6;

fn parcel_noise(p: vec3<f32>) -> f32 {
    return parent_noise(p) + 0.5 * parent_noise(p * 2.0 + vec3<f32>(17.3, 31.7, 7.1));
}

// The parcels' field at `p` (metres) as wide as `width_m`: the field at the two fixed widths of whole powers of two round it,
// blended by the width's logarithm and held at the one field's spread (two independent fields at weights `1 − f` and `f`
// spread by `√((1 − f)² + f²)`). A width that changes from place to place never rescales the coordinates themselves — the
// body's metres over a width that varies moved the field by tens of its cells between two floor texels, cutting the clouds
// along the texels' rows (MEASURED, 2026-11-01).
// ★ EACH WIDTH ITS OWN PLACE IN THE NOISE ([`PARCEL_OFFSET`] for each power of two; 2026-12-21, B233): given to the coarser READ
// instead, the place of one and the same width changed where `width_m` passed a whole power of two (512 m, 1 024 m), and the
// field jumped along that width's iso-line — nearly straight between the climate's cells.
const PARCEL_OFFSET: vec3<f32> = vec3<f32>(5.1, 9.7, 3.3);
fn parcel_field(p: vec3<f32>, width_m: f32) -> f32 {
    let level = log2(max(width_m, 1.0));
    let k = floor(level);
    let f = level - k;
    let a = parcel_noise(p * exp2(-k) + PARCEL_OFFSET * k);
    let b = parcel_noise(p * exp2(-k - 1.0) + PARCEL_OFFSET * (k + 1.0));
    return (a * (1.0 - f) + b * f) / sqrt((1.0 - f) * (1.0 - f) + f * f);
}

fn parcel_deviate(position: vec3<f32>, here: Here, width_m: f32) -> f32 {
    let s = drift.shape;
    let a = parcel_field(position - here.wind * s.turn.z + s.a.xyz, width_m);
    let b = parcel_field(position - here.wind * s.turn.w + s.b.xyz, width_m);
    let turned = select(a, a * s.turn.x + b * s.turn.y, s.turn.y != 0.0);
    return clamp(turned / PARCEL_NOISE_SPREAD, -PARCEL_DEVIATE_REACH, PARCEL_DEVIATE_REACH);
}

// ★ THE LOW AND MIDDLE LAYERS' BOUNDS over the sea's level (ruling B162): a parcel `xi` deviates from the mean — its base
// `floor − spread·ξ` (the moister the lower), its top `floor + depth + top spread·ξ` (the moister the higher) — and takram's pair
// over that column; (low bottom, low top, middle bottom, middle top).
fn layers_of(floor: f32, column: vec4<f32>, xi: f32) -> vec4<f32> {
    let base = floor - column.x * xi;
    let top = max(floor + column.y + column.z * xi, base + 1.0);
    let depth = top - base;
    return vec4<f32>(base, base + LOW_TOP_SHARE * depth, base + MIDDLE_BASE_SHARE * depth, top);
}

// ★ THE COLUMN'S REACH over the sea's level (ruling B162): the lowest base and the highest top any parcel there may take.
fn layers_reach(floor: f32, column: vec4<f32>) -> vec2<f32> {
    return vec2<f32>(
        floor - PARCEL_DEVIATE_REACH * column.x,
        max(floor + column.y + PARCEL_DEVIATE_REACH * column.z, floor - PARCEL_DEVIATE_REACH * column.x + 1.0),
    );
}

// ★ THE THICKNESS LAW'S REACH (the bench's `VD_CLOUDS_FORM=1`, ruling B418): a column `h` thick stands on its parcel's base where
// the parcels lift and hangs from its parcel's top under a capped layer (`capped` the share between, `sample_media`), `h` at
// most twice its parcel's depth (the bench's bound, MARKED: 2–3 % of the columns at covers 0.3–0.72) — the lowest base and the
// highest top any column there may take. MEASURED before it: the march's reach was the parcels' alone (`layers_reach`, ~650 m
// over the floor at the record's medians) while a column stood to twice its depth, so every column past it was cut flat there.
// A visible column stands at least `h₁` deep ([`form_least_depth`] at the water `adiabatic` keeps, over the sea's droplets —
// the deepest of any place's).
fn form_reach(floor: f32, column: vec4<f32>, capped: f32, adiabatic: f32) -> vec2<f32> {
    let lowest_base = floor - PARCEL_DEVIATE_REACH * column.x;
    let highest_base = floor + PARCEL_DEVIATE_REACH * column.x;
    let deepest = max(
        2.0 * (column.y + PARCEL_DEVIATE_REACH * (column.x + column.z)),
        form_least_depth(adiabatic, 0.0),
    );
    // (A capped deck's top undulates by `TOP_UNDULATION` of the layer's depth over its parcels' tops.)
    let undulation = PARCEL_DEVIATE_REACH * TOP_UNDULATION * (column.w + column.y);
    let lowest_top = floor + column.y - PARCEL_DEVIATE_REACH * column.z - undulation;
    let highest_top = floor + column.y + PARCEL_DEVIATE_REACH * column.z + undulation;
    return vec2<f32>(
        mix(lowest_base, lowest_top - deepest, capped),
        max(mix(highest_base + deepest, highest_top, capped), lowest_base + 1.0),
    );
}

// ★ THE LAYERS AT A PLACE (ruling B162): its parcel's own base and top ([`layers_of`]) on the floor `floor` and the column
// `column` read there.
fn layers_at(position: vec3<f32>, here: Here, floor: f32, column: vec4<f32>) -> vec4<f32> {
    let xi = parcel_deviate(position, here, column.w);
    media_xi = xi;
    return layers_of(floor, column, xi);
}

// Each layer's height fraction at `height` over the sea's level under the low and middle layers' bounds `layers`; the high
// layer's at its own heights.
fn layer_fractions(height: f32, layers: vec4<f32>) -> vec4<f32> {
    return remap_clamped4(
        vec4<f32>(height),
        vec4<f32>(layers.x, layers.z, MIN_LAYER_HEIGHTS.z, MIN_LAYER_HEIGHTS.w),
        vec4<f32>(layers.y, layers.w, MAX_LAYER_HEIGHTS.z, MAX_LAYER_HEIGHTS.w),
    );
}

// ★ THE THICKNESS LAW'S FAR FIELD IS ONE COLUMN OF THE LAW (the bench's; 2026-12-22): a field of clouds of optical depths `τ`
// reflects as one slab of `e^⟨ln τ⟩` (Cahalan et al. 1994's effective thickness, `cover_chi`); under the law `τ = (h/h₁)^(5/3)`, so
// that slab is a column as thick as the visible columns' geometric mean, `e^⟨ln h⟩` — its water, its droplets and its light the
// near column's own. Here over their mean thickness, by the law's only two numbers: the visible cover `cover` and `least = h₁/h̄`
// (`h/h̄ = least + σ·(g − a)`, `g` the normal's tail past `a = Φ⁻¹(1 − C)`, `σ = (1 − least)/(φ(a)/C − a)`, at most twice the mean:
// `sample_media`'s own).
// MEASURED before it, from 1 600 km: the near clouds 1.30 times the far ones' light over the decks, 2.5–2.7 where the cover
// breaks. The far field read the table of another column (the whole adiabatic water, 1 450 m deep, cut at the mean thickness: no
// column's upper half) and darkened its light as a thin cloud's edge ([`march_clouds`]'s powder) by the MEAN of columns of many
// heights, thinner than any one of them. The model of both (each column's light by the two-stream law, covers 0.25–0.9, 500 and
// 1 000 m, a thirtieth to all of the water, the star from 62° to 8°): near over far 0.90–2.73 before, 0.94–1.11 after.
const FORM_FAR_COLUMNS: u32 = 64u;
fn form_effective_depth(cover: f32, least: f32) -> f32 {
    let c = clamp(cover, 1.0e-3, 1.0);
    let a = normal_quantile(1.0 - c);
    let sigma = max(1.0 - least, 0.0) / max(normal_pdf(a) / c - a, 1.0e-3);
    var sum = 0.0;
    for (var i = 0u; i < FORM_FAR_COLUMNS; i++) {
        let past = c * (f32(i) + 0.5) / f32(FORM_FAR_COLUMNS);
        sum += log(clamp(least + sigma * max(-normal_quantile(past) - a, 0.0), 1.0e-3, 2.0));
    }
    return exp(sum / f32(FORM_FAR_COLUMNS));
}

// That column's thickness, metres, at a place's visible cover, its parcels' mean depth `depth` and the least visible depth `h1`
// ([`form_effective_depth`] from the far table's third channel, `clouds_cover.wesl`'s `drawn_coverage`: `least` down its rows).
fn form_far_depth(cover: f32, depth: f32, h1: f32) -> f32 {
    let mean = max(max(depth, h1), 1.0);
    let x = clamp(cover, 0.0, 1.0) * f32(textureDimensions(far_profile_tex).x - 1u);
    return mean * far_texel(x, h1 / mean * FAR_ROWS - 0.5, 0u).b;
}

// ★ THE FAR FIELD ON THE LAW'S COLUMN (ruling B162): the far tables were measured on takram's column (750–2 200 m); a column
// `layers` reads them at its own height fraction, its extinction scaled by the adiabatic water's `(depth/1 450 m)^(2/3)` at the
// same fraction (the extinction of `Γ_l·h` grows as `h^(2/3)`) and its optical depths by `(depth/1 450 m)^(5/3)`.
fn takram_height(height: f32, layers: vec4<f32>) -> f32 {
    return MIN_LAYER_HEIGHTS.x + (height - layers.x) / max(layers.w - layers.x, 1.0) * TAKRAM_DEPTH;
}

fn far_scales(layers: vec4<f32>) -> vec2<f32> {
    let ratio = max(layers.w - layers.x, 1.0) / TAKRAM_DEPTH;
    return vec2<f32>(pow(ratio, 2.0 / 3.0), pow(ratio, 5.0 / 3.0));
}

fn here_of(position: vec3<f32>) -> Here {
    let n = normalize(position);
    return here_with(position, cloud_floor_at(n), cloud_column_at(n));
}

// The readings at `position` whose floor and column a caller has read already, its parcel's layers with them.
fn here_with(position: vec3<f32>, floor: f32, column: vec4<f32>) -> Here {
    var here = here_at(position);
    here.layers = layers_at(position, here, floor, column);
    return here;
}

// The readings at `position` but its layers.
fn here_at(position: vec3<f32>) -> Here {
    var here: Here;
    here.n = normalize(position);
    here.climate = full_bilinear(cover_tex, climate_uv(here.n));
    here.map = vec3<f32>(0.0, 0.0, 2.0);
    if cover_map.reach.z > 0.5 {
        here.map = cover_map_uv(here.n);
    }
    here.wind = climate_wind(here.n);
    return here;
}

// The land's share at a place's readings.
fn here_land(here: Here) -> f32 {
    return clamp(here.climate.w, 0.0, 1.0);
}

// ★ THE PARENT FIELD (C5; Wood & Field 2011 §4, after Marshak et al. 1994): a cloud stands where the parent field — the air's
// water column — passes a threshold, and a near-Kolmogorov parent (H = 1/3, the paper's Kolmogorov value; its fits read
// 0.2–0.35) gives the measured size law n(L) ∝ L^−1.66 from 0.1 km to its break, 1 500 km on Earth (MODIS, near-global) —
// on a body its synoptic scale in Earth's share (ruling B159, `clouds.rs`'s `parent_break_m`: Wood & Field's §3d, the
// Rossby radius sets the size of the weather systems and so the break). The weather tile draws the parent below its own coarsest cells (eight a repeat); this field draws
// it from those cells to the size law's break, on the sphere — no tile, no repeat. A parent of exponent H holds its variance
// per log of scale as L^2H, so the share above the tile's cells is σ_L² = (B^2H − s^2H) / (B^2H − f^2H) (B the break, s the
// cells, f the law's floor) and the tile's σ_s² the rest: on the home planet σ_L² = 0.96 (the cells 12.5 km), as Earth's
// cloud fields hold most of their variance past a few tens of kilometres (Sèze & Rossow 1991). The climate states the MEAN
// cover; the place's cover is the parent's share over its threshold given the field resolved here, Φ((σ_L·n − t)/σ_s), with
// `t` measured on the card so its mean over the sphere is the climate's cover exactly (`clouds_cover.wesl`'s `parent_table`).
const PARENT_H: f32 = 0.33333334;
const PARENT_FLOOR_M: f32 = 100.0;
// The weather tile's coarsest cells a repeat (`clouds_noise.wesl`'s middle layer: eight Worley cells).
const TILE_COARSEST_CELLS: f32 = 8.0;
const PARENT_MAX_OCTAVES: i32 = 16;
const INV_SQRT2: f32 = 0.70710678;

// @group(0) @binding(50): the parent's threshold table — for each mean cover across (64), the threshold `t`, the parent's mean
// and its reciprocal spread over the sphere (`clouds_cover.wesl`'s `parent_table`).
@group(0) @binding(50) var parent_tex: texture_2d<f32>;

struct Parent {
    // Its octaves (the last one's weight its fraction), the two spreads and its break (metres).
    octaves: f32,
    large: f32,
    small: f32,
    break_m: f32,
}

// The parent on a body of `radius` broken at `break_m` (nought: no parent): the tile's cells there, the octaves from the
// break down to them, the variance's split.
fn parent_of(radius: f32, break_m: f32) -> Parent {
    var parent: Parent;
    parent.break_m = break_m;
    if break_m <= PARENT_FLOOR_M {
        return parent;
    }
    let cells = HALF_PI * radius / LOCAL_WEATHER_REPEAT.x / TILE_COARSEST_CELLS;
    let two_h = 2.0 * PARENT_H;
    let top = pow(break_m, two_h);
    let mid = pow(min(cells, break_m), two_h);
    let floor = pow(PARENT_FLOOR_M, two_h);
    parent.octaves = clamp(log2(break_m / cells), 0.0, f32(PARENT_MAX_OCTAVES));
    parent.large = sqrt(max(top - mid, 0.0) / (top - floor));
    parent.small = sqrt(max(mid - floor, 0.0) / (top - floor));
    return parent;
}

// A lattice corner's gradient (a PCG hash of its cell, Jarzynski & Olano 2020).
fn parent_gradient(cell: vec3<i32>) -> vec3<f32> {
    var v = vec3<u32>(bitcast<vec3<u32>>(cell)) * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3<f32>(v >> vec3<u32>(8u)) / 8388608.0 - 1.0;
}

// Gradient noise at `p` (Perlin's, the quintic fade).
fn parent_noise(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var corners: array<f32, 8>;
    for (var k = 0; k < 8; k++) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        corners[k] = dot(parent_gradient(i + o), f - vec3<f32>(o));
    }
    let x00 = mix(corners[0], corners[1], u.x);
    let x10 = mix(corners[2], corners[3], u.x);
    let x01 = mix(corners[4], corners[5], u.x);
    let x11 = mix(corners[6], corners[7], u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// ★ THE PARENT'S RESOLVED PART at the unit `direction` on a body of `radius`: its octaves from the break down to the tile's
// cells, each weighted by its scale to the H (the last by its fraction), each its own offset.
fn parent_raw(direction: vec3<f32>, radius: f32, parent: Parent) -> f32 {
    var sum = 0.0;
    var scale = parent.break_m;
    let count = i32(ceil(parent.octaves));
    for (var k = 0; k < count; k++) {
        let weight = min(parent.octaves - f32(k), 1.0);
        let offset = vec3<f32>(17.31, 31.73, 7.13) * f32(k + 1);
        sum += weight * pow(scale, PARENT_H) * parent_noise(direction * (radius / scale) + offset);
        scale *= 0.5;
    }
    return sum;
}

// ★ THE PARENT AS IT STANDS NOW (ruling B153): each octave's two draws carried by the wind since their births and turned into
// each other (`drift.parent`), so every octave moves with the air and renews itself over its eddy's turnover while the
// field's mean and spread — and the threshold table measured on the still field — hold. ★ AND OVER A FOOTPRINT (ruling
// B157): an octave whose cells are finer than the reader's footprint `footprint_m` (metres) is not point-sampled — it fades
// out from a quarter of its scale to its whole scale (the shape's own rule, `shape_far_weight`), and the variance it held
// is returned (y, a share of the resolved part's) for the place's cover to fold into the unresolved spread, so the mean
// cover holds and the far field does not shimmer.
fn parent_raw_now(direction: vec3<f32>, radius: f32, parent: Parent, footprint_m: f32) -> vec2<f32> {
    let wind = climate_wind(direction) / radius;
    var sum = 0.0;
    var whole = 0.0;
    var kept = 0.0;
    var scale = parent.break_m;
    let count = i32(ceil(parent.octaves));
    for (var k = 0; k < count; k++) {
        let weight = min(parent.octaves - f32(k), 1.0) * pow(scale, PARENT_H);
        let fade = 1.0 - smoothstep(0.25, 1.0, footprint_m / scale);
        whole += weight * weight;
        kept += weight * weight * fade * fade;
        if fade > 0.0 {
            let d = drift.parent[k];
            var value = d.turn.x * parent_noise(normalize(direction - wind * d.turn.z) * (radius / scale) + d.a.xyz);
            if d.turn.y != 0.0 {
                value += d.turn.y * parent_noise(normalize(direction - wind * d.turn.w) * (radius / scale) + d.b.xyz);
            }
            sum += fade * weight * value;
        }
        scale *= 0.5;
    }
    return vec2<f32>(sum, select(0.0, 1.0 - kept / whole, whole > 0.0));
}

// The standard normal's distribution (erf after Abramowitz & Stegun 7.1.26, within 1.5 × 10⁻⁷): the tail past `|x|`, taken
// on the side `x` stands on — no difference of near-equal numbers and no product with a sign, so a chance far under the
// threshold is its own small number.
fn normal_cdf(x: f32) -> f32 {
    let z = abs(x) * INV_SQRT2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let tail = 0.5 * poly * exp(-z * z);
    return select(1.0 - tail, tail, x < 0.0);
}

// The standard normal's quantile (Abramowitz & Stegun 26.2.23, within 4.5 × 10⁻⁴), `p` held inside (10⁻⁶, 1 − 10⁻⁶).
fn normal_quantile(p: f32) -> f32 {
    let q = clamp(p, 1.0e-6, 1.0 - 1.0e-6);
    let tail = select(1.0 - q, q, q < 0.5);
    let t = sqrt(-2.0 * log(tail));
    let x = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    return select(x, -x, q < 0.5);
}

// The standard normal's density.
fn normal_pdf(x: f32) -> f32 {
    return 0.39894228 * exp(-0.5 * x * x);
}

// ★ THE DEVIATES' TABLE (the thickness law's bench `VD_CLOUDS_FORM=1`, ruling B418; `clouds_cover.wesl`'s `cover_deviates`):
// the shape noise's own distribution function at every level, of the values the march reads (filtered), each row's 257 edges of
// its 256 bins — every bin one of the texture's 8-bit values. A read becomes a standard deviate exactly through it (the
// probability transform, whatever the noise's own distribution).
@group(0) @binding(66) var deviate_tex: texture_2d<f32>;
const DEVIATE_BINS: u32 = 256u;

// A row's probability at the value `v`, across `v`'s 8-bit bin by `t` (nought its lower edge, one its upper).
fn table_probability(v: f32, row: u32, t: f32) -> f32 {
    let i = min(u32(round(clamp(v, 0.0, 1.0) * 255.0)), DEVIATE_BINS - 1u);
    let lo = textureLoad(deviate_tex, vec2<u32>(i, row), 0).x;
    let hi = textureLoad(deviate_tex, vec2<u32>(i + 1u, row), 0).x;
    return mix(lo, hi, clamp(t, 0.0, 1.0));
}

// ★ THE SHAPE NOISE'S DEVIATE of a read `v` at the level `lod`: a texel's own value at its bin's middle, a filtered value
// between two texels' across their bins (the mid-bin transform, continuous in `v`), the two levels round a fractional `lod`
// blended as the read blends them.
fn shape_deviate(v: f32, lod: f32) -> f32 {
    let x = clamp(v, 0.0, 1.0) * 255.0;
    let t = x - round(x) + 0.5;
    let last = textureNumLevels(shape_tex) - 1u;
    let l = clamp(lod, 0.0, f32(last));
    let l0 = u32(floor(l));
    var p = table_probability(v, l0, t);
    if l > f32(l0) && l0 < last {
        p = mix(p, table_probability(v, l0 + 1u, t), l - f32(l0));
    }
    return normal_quantile(p);
}

// ★ THE MESOSCALE CELLS (the thickness law's bench, ruling B418; the sources note's candidate B): their period over the boundary
// layer's depth, λ₁ : z_i 30–40 — 35–40 after the estimator's bias, "quite insensitive to whether the MCC type is open or closed"
// (Wood & Hartmann 2006, NE/SE Pacific MODIS; a MARKED Earth calibration, dimensionless) — the middle of 35–40.
const CELLS_PER_DEPTH: f32 = 37.5;
// The thickness's spectrum by the parent field's own exponent (H = 1/3): a band of scale `L` holds a share ∝ `L^(2H)` of its
// variance, so the thermals' band (the boundary layer's depth) holds `(z_i/λ₁)^(2H)` of the cells'.
const FORM_HURST: f32 = 1.0 / 3.0;
// The shape noise's own dominant cell, metres: its Worley of eight cells a period (`clouds_noise.wesl`'s `shape`, weight 0.625).
const SHAPE_CELL_M: f32 = 1.0 / (8.0 * SHAPE_REPEAT.x);
// ★ THE CAPPED DECK'S TOP UNDULATION over the boundary layer's depth (the thickness law's bench, ruling B418): the top of a
// stratocumulus deck under its inversion stands within a few hundredths of the layer's depth — airborne lidar, a stable marine
// layer: σ 6–14 m over 507–983 m (Brooks, AMS preprint 10.6); a convective marine deck: 30–40 m over ~900 m (Boers, Spinhirne &
// Hart 1988, via Brooks) — MARKED Earth readings, dimensionless, the middle of their 1–5 %; carried by the thermals' own field
// (an updraft domes the top it reaches).
const TOP_UNDULATION: f32 = 0.03;

// Each scale's place in the shape noise (its texture's metres), a step for each power of two: about a third of its period each
// way, so two neighbouring scales' reads are independent ([`cell_deviate`]).
const CELL_OFFSET: vec3<f32> = vec3<f32>(1234.5, 2345.6, 987.3);
// The turbulence's place in the shape noise (its texture's metres): apart from the cells' two reads, so the bands are independent.
const TURBULENCE_OFFSET: vec3<f32> = vec3<f32>(2771.3, 613.9, 1877.1);
// ★ THE TURBULENCE UNDER THE THERMALS (the thickness law's bench, ruling B418): the parcels' field `ξ` holds the thermals' two
// octaves (the mixed layer's depth `z_i` and its half, [`parcel_noise`]), so the column's deviate takes the eddies finer than
// those — from a quarter of `z_i` down — as its own band, the shape noise read at that width (the same spectrum's share,
// [`FORM_HURST`]): the clouds' sides and tops ragged at the scales a thermal's eddies have, by the law that sizes the cells.
const TURBULENCE_PER_DEPTH: f32 = 4.0;

// The cells' deviate of one draw at `p` (metres) for cells `period_m` wide: the shape noise at the two power-of-two scales round
// the period, each read its own standard deviate, blended by the period's logarithm and held standard (two independent deviates
// at weights `1 − f` and `f` over `√((1 − f)² + f²)`) — a period changing from place to place never rescales the coordinates
// themselves (`parcel_field`'s rule: the body's metres over a varying width cut the field along the texels' rows, B233).
// ★ The offset is the SCALE's, never the read's (2026-12-21): the coarser read alone carried it, so the field jumped where the
// period passed a scale (`z_i` 711 m, 1 422 m) — MEASURED at the 60 km stand, a straight edge with a corner across the deck,
// the iso-line of the layer's depth between the climate's cells.
fn cell_deviate(p: vec3<f32>, period_m: f32) -> f32 {
    // (A period under the noise's own cell reads it at finer coordinates, at the coarser level that keeps its texels' size.)
    let level = log2(max(period_m, 1.0) / SHAPE_CELL_M);
    let k = floor(level);
    let f = level - k;
    let lod_a = max(media_noise_lods.x - k, 0.0);
    let lod_b = max(media_noise_lods.x - k - 1.0, 0.0);
    let a = shape_deviate(
        textureSampleLevel(shape_tex, linear_repeat, (p * exp2(-k) + CELL_OFFSET * k) * SHAPE_REPEAT, lod_a).r,
        lod_a,
    );
    let b = shape_deviate(
        textureSampleLevel(shape_tex, linear_repeat, (p * exp2(-k - 1.0) + CELL_OFFSET * (k + 1.0)) * SHAPE_REPEAT, lod_b).r,
        lod_b,
    );
    return (a * (1.0 - f) + b * f) / sqrt((1.0 - f) * (1.0 - f) + f * f);
}

// ★ THE COLUMN'S DEVIATE `g` (the thickness law's bench, ruling B418): the mesoscale cells' (the shape noise sized to
// `λ₁ = 37.5·z_i`, `z_i` the layer's top over the ground, turned as the drift turns the shape's two draws) and the thermals'
// (the parcels' own deviate `ξ`, ruling B162: a moister thermal stands lower and reaches higher), by the spectrum's shares —
// a standard deviate at every place and turn, continuous (no tie, no bin's step: MEASURED before it, the weather texture's
// deviate drew wood-grain lines across the deck from below — each of its 8-bit bins one step of the column's thickness).
fn form_deviate(place: Place) -> f32 {
    let z_i = max(media_column.w + media_column.y, 1.0);
    let period = CELLS_PER_DEPTH * z_i;
    var cells = cell_deviate(place.shape_a, period);
    if place.shape_turn.y != 0.0 {
        cells = cells * place.shape_turn.x + cell_deviate(place.shape_b, period) * place.shape_turn.y;
    }
    let under_depth = pow(1.0 / CELLS_PER_DEPTH, 2.0 * FORM_HURST);
    let thermals = under_depth - form_turbulence_share();
    return sqrt(1.0 - under_depth) * cells + sqrt(thermals) * media_xi;
}

// The turbulence's share of the column's variance (its band, from `z_i/4` down, of the cells' whole spectrum).
fn form_turbulence_share() -> f32 {
    return pow(1.0 / (TURBULENCE_PER_DEPTH * CELLS_PER_DEPTH), 2.0 * FORM_HURST);
}

// The sample's height over the sea's level, as `sample_weather` read it (the turbulence's column, [`form_turbulence`]).
var<private> media_height: f32 = 0.0;

// ★ THE TURBULENCE'S DEVIATE at a place's COLUMN (its band's standard deviate, turned as the cells' draws turn): read where the
// column meets the sea's level, one value up its whole height — the thickness law's cover is a column's (its cloud one segment
// from its base to its top), so the eddies ruffle the columns' outlines and tops, never a column's cover. MEASURED before it
// (rb110, 2026-12-21): read in three dimensions, a column ~1 km deep drew ~4 independent eddies of `z_i/4` and counted as cloud
// wherever any one passed — the visible cover 3–4 points over the climate's at every cover (0.44 → 0.486).
fn form_turbulence(place: Place) -> f32 {
    let width = max(media_column.w + media_column.y, 1.0) / TURBULENCE_PER_DEPTH;
    let a = place.shape_a - normalize(place.shape_a) * media_height;
    var eddies = cell_deviate(a + TURBULENCE_OFFSET, width);
    if place.shape_turn.y != 0.0 {
        let b = place.shape_b - normalize(place.shape_b) * media_height;
        eddies = eddies * place.shape_turn.x + cell_deviate(b + TURBULENCE_OFFSET, width) * place.shape_turn.y;
    }
    return eddies;
}

// ★ THE CHANCE A COLUMN IS CLOUD at the sample (the thickness law's bench): its deviate past the threshold `t` (nought where none
// is, `t` past [`FORM_NONE`]), the resolved deviate `g` and the unresolved band's spread `s` — a step where every band is
// resolved, the normal's distribution where the footprint holds the finer eddies unseen (their mean; the cover kept exactly).
const FORM_NONE: f32 = 1.0e9;
fn form_chance(g: f32, t: f32, s: f32) -> f32 {
    if t >= FORM_NONE {
        return 0.0;
    }
    if s < 1.0e-4 {
        return select(0.0, 1.0, g >= t);
    }
    return normal_cdf((g - t) / s);
}

// The column's mean deviate where it is cloud (past `t`): `g` itself where every band is resolved, else the normal's mean over
// its tail past `t` (the inverse Mills ratio, the tail's share read on its own side).
fn form_cloudy_mean(g: f32, t: f32, s: f32) -> f32 {
    if s < 1.0e-4 {
        return max(g, t);
    }
    let u = (t - g) / s;
    return g + s * normal_pdf(u) / max(normal_cdf(-u), 1.0e-30);
}

// The threshold a column's deviate passes where a sample `position_m` into it (over its base where the parcels lift, under its
// top where a layer caps them) is cloud: past the visible columns' `a` and deep enough, `h = h₁ + σ_h·(g − a)` reaching it;
// none past the bound `bound_m` or outside the column.
fn form_threshold(position_m: f32, a: f32, h1: f32, sigma_h: f32, bound_m: f32) -> f32 {
    if position_m < 0.0 || position_m > bound_m {
        return FORM_NONE;
    }
    let over = max(position_m - h1, 0.0);
    if over <= 0.0 {
        return a;
    }
    return select(FORM_NONE, a + over / sigma_h, sigma_h > 1.0e-3);
}

// ★ THE PLACE'S COVER UNDER THE PARENT (C5): the share of the parent's tile part over its threshold, given the resolved part
// here, for the climate's mean cover `cover` (the table's two texels around it); the octaves finer than `footprint_m` folded
// into the unresolved spread (ruling B157: `σ_s'² = σ_s² + σ_L²·d`, `d` their share of the resolved variance).
fn parent_cover(position: vec3<f32>, cover: f32, footprint_m: f32) -> f32 {
    let radius = length(position);
    let parent = parent_of(radius, drift.body.x);
    if parent.large <= 0.0 || parent.small <= 0.0 {
        return cover;
    }
    let last = f32(textureDimensions(parent_tex).x - 1u);
    let x = clamp(cover, 0.0, 1.0) * last;
    let i = u32(floor(x));
    let j = min(i + 1u, u32(last));
    let a = textureLoad(parent_tex, vec2<u32>(i, 0u), 0);
    let b = textureLoad(parent_tex, vec2<u32>(j, 0u), 0);
    let t = mix(a.r, b.r, x - f32(i));
    let raw = parent_raw_now(position / radius, radius, parent, footprint_m);
    let n = (raw.x - a.g) * a.b;
    let spread = sqrt(parent.small * parent.small + parent.large * parent.large * raw.y);
    return normal_cdf((parent.large * n - t) / spread);
}

// (The bench's views 24–29, `clouds_march.wesl`: the clouds' inputs at a place on the ground, 2026-12-21.) The parent's
// deviate over its threshold there, as [`parent_cover`] takes it, before the normal's distribution.
fn bench_parent_argument(position: vec3<f32>, cover: f32, footprint_m: f32) -> f32 {
    let radius = length(position);
    let parent = parent_of(radius, drift.body.x);
    let last = f32(textureDimensions(parent_tex).x - 1u);
    let x = clamp(cover, 0.0, 1.0) * last;
    let i = u32(floor(x));
    let j = min(i + 1u, u32(last));
    let a = textureLoad(parent_tex, vec2<u32>(i, 0u), 0);
    let b = textureLoad(parent_tex, vec2<u32>(j, 0u), 0);
    let t = mix(a.r, b.r, x - f32(i));
    let raw = parent_raw_now(position / radius, radius, parent, footprint_m);
    let n = (raw.x - a.g) * a.b;
    let spread = sqrt(parent.small * parent.small + parent.large * parent.large * raw.y);
    return (parent.large * n - t) / spread;
}

// The input `view` at `position`: 24 the cover the readers take (the map's), 25 the place's own with no map, 26 the climate's
// mean, 27 the storms' clear share, 28 the parent's argument (red over its threshold, blue under it, a deviate a sixth), 29 the
// thickness law's column deviate (red over nought, blue under it, a deviate a third).
fn bench_input(position: vec3<f32>, view: u32) -> vec3<f32> {
    let n = normalize(position);
    if view == 24u {
        return vec3<f32>(local_cover(position));
    }
    if view == 25u {
        return vec3<f32>(place_cover(position));
    }
    if view == 26u {
        return vec3<f32>(climate_cover(position));
    }
    if view == 27u {
        return vec3<f32>(storms_clear(n));
    }
    var x = 0.0;
    if view == 28u {
        x = bench_parent_argument(position, climate_cover(position), 0.0) / 6.0;
    }
    @if(CLOUD_FORM)
    {
        if view == 29u {
            let here = here_of(position);
            form_readings(n);
            x = form_deviate(place_at(position, here)) / 3.0;
        }
    }
    return vec3<f32>(max(x, 0.0), 0.0, max(-x, 0.0));
}

// ★ THE PLACE'S OWN COVER (WP3, C5): the climate's mean cover drawn through the parent field as it stands now, its clear sky
// multiplied by each low's composite — what the cover map bakes, and what a place past the map reads.
fn place_cover(position: vec3<f32>) -> f32 {
    return place_cover_over(position, 0.0);
}

// The place's own cover as a reader of footprint `footprint_m` (metres) sees it (ruling B157: the cover map's texel).
fn place_cover_over(position: vec3<f32>, footprint_m: f32) -> f32 {
    let cover = parent_cover(position, climate_cover(position), footprint_m);
    return 1.0 - (1.0 - cover) * storms_clear(normalize(position));
}

// ★ THE RAIN (WP4 slice W4.1, the weather design §18). THE SEASON'S RAIN: the climate record's cover of a season IS its rain
// by the convective law (Slingo 1987, as PlaSim states it: `C = 0.245 + 0.125·ln P`, P mm/day — `vd_terrain::seasons::cover`,
// the record's `covers`), so the law's inverse reads the season's mean rain back from the cover the clouds draw, within the
// byte's 3 % (no new data; past the law's 0.8 ceiling the rain reads its least, 85 mm/day, registered). WHERE IT RAINS: a
// quarter of the cloud cover rains (King, Kummerow, van den Heever & Igel 2015, CloudSat: about 25 % of warm maritime clouds — a
// NAMED Earth calibration; cross-check Trenberth & Zhang 2018, 11 % of the time over 60° N–60° S), under the DENSEST clouds:
// the parent field's own share over the threshold the table gives for a quarter of the cover — inside the drawn clouds at
// every point (the same field over a higher threshold) — at the rate that keeps the season's rain, `R = P/(0.25·C)`. RAIN OR
// SNOW: the snow's share by the air at the ground and its humidity (Jennings, Winchell, Livneh & Molotch 2018, Nat. Commun. 9,
// 1148: `1/(1 + e^(α + βT + γRH))`, T °C, RH %).
const RAINING_SHARE: f32 = 0.25;
const CONVECTIVE_AT_ONE_MM: f32 = 0.245;
const CONVECTIVE_PER_EFOLD: f32 = 0.125;
const SNOW_ALPHA: f32 = -10.04;
const SNOW_BETA: f32 = 1.41;
const SNOW_GAMMA: f32 = 0.09;

struct Rain {
    // The share of the place under rain (nought to one: the parent field's, at the reader's footprint).
    share: f32,
    // The rate where it rains, mm of water an hour.
    rate_mm_h: f32,
    // The share of it that falls as snow.
    snow: f32,
}

// ★ THE SEASON'S MEAN RAIN, mm an hour, of the climate's cover `cover` (the convective law's inverse; none with no cover).
fn season_rain_mm_h(cover: f32) -> f32 {
    if cover <= 0.0 {
        return 0.0;
    }
    return exp((cover - CONVECTIVE_AT_ONE_MM) / CONVECTIVE_PER_EFOLD) / 24.0;
}

// ★ THE SNOW'S SHARE at a place's air `air` (`cloud_air_tex`) at `height` metres over the sea's level.
fn snow_share(air: vec4<f32>, height: f32) -> f32 {
    let t_c = air.x - water.light.y * height;
    return 1.0 / (1.0 + exp(SNOW_ALPHA + SNOW_BETA * t_c + SNOW_GAMMA * 100.0 * air.y));
}

// ★ THE RAIN AT A PLACE (`position` in the planet's frame) as a reader of footprint `footprint_m` sees it; the snow's share at
// the ground under it. None under takram's cover (the bench's control) or with no record's air.
fn rain_at(position: vec3<f32>, footprint_m: f32) -> Rain {
    var out: Rain;
    @if(TAKRAM_COVER)
    return out;
    let cover = climate_cover(position);
    let mean = season_rain_mm_h(cover);
    let raining = RAINING_SHARE * cover;
    if mean <= 0.0 || raining <= 0.0 || textureDimensions(cloud_air_tex).x <= 1u {
        return out;
    }
    let air = full_bilinear(cloud_air_tex, floor_uv(normalize(position)));
    out.share = parent_cover(position, raining, footprint_m);
    out.rate_mm_h = mean / raining;
    out.snow = snow_share(air, air.z);
    return out;
}

// ★ THE RAINING SHARE AS THE COVER MAP BAKES IT (W4.3): the parent field over a quarter of the cover's threshold at a place and
// footprint — read once a map texel a bake (`clouds_cover_map.wesl`, the map's second channel), never once a ray's step.
fn rain_share_over(position: vec3<f32>, footprint_m: f32) -> f32 {
    @if(TAKRAM_COVER)
    return 0.0;
    let cover = climate_cover(position);
    if season_rain_mm_h(cover) <= 0.0 {
        return 0.0;
    }
    return parent_cover(position, RAINING_SHARE * cover, footprint_m);
}

// ★ THE GROUND WET BY THE RAIN THAT PASSED (WP5 slice W5.2, the weather design §7.5): the share of a place a surface film still
// wets — the raining share now, and the rain that fell over the drying time `T`: the field carried by the wind (the air that rained
// on a place `τ` ago now stands `U·τ` downwind of it — Taylor's frozen field, the field's own turnover registered), weighted by
// what the film keeps, `e^(−τ/T)`, over two drying times. `T` the time a wet film of a millimetre (a named reading: a wet
// ground's surface store, Lagarde 2013's damp-to-wet range) takes to evaporate at the season's open-water rate (Penman 1948;
// `cloud_air_tex`'s fourth channel, mm/h); where nothing dries, the wind's reach stops at the parent field's break (the
// synoptic scale, past which the frozen field holds nothing).
const WET_FILM_MM: f32 = 1.0;
const WET_STEPS: i32 = 4;

fn wet_share_over(position: vec3<f32>, footprint_m: f32) -> f32 {
    return wet_words_over(position, footprint_m).x;
}

// ★ HOW HEAVY THE RAIN AT A PLACE (Overcast's amount, ruling B405: 0 dry … 1 a downpour, as its own forecast reads a rate —
// `√(mm/h ÷ 10)` — held at one): the place's rate where it rains, its season's rain over the raining share of its cover.
fn rain_heaviness_at(position: vec3<f32>) -> f32 {
    let cover = climate_cover(position);
    let raining = RAINING_SHARE * cover;
    if raining <= 0.0 {
        return 0.0;
    }
    return clamp(sqrt(season_rain_mm_h(cover) / raining / 10.0), 0.0, 1.0);
}

// The raining share at a place weighted by its heaviness (the puddles' fill: Overcast's ground fills its puddles to the
// rainfall's heaviness, so only a downpour fills them).
// Only what falls as rain wets (the snow's share lies instead: Jennings et al. 2018 at the place's ground, as the rain's phase).
fn rain_puddling_over(position: vec3<f32>, footprint_m: f32) -> vec2<f32> {
    let air = full_bilinear(cloud_air_tex, floor_uv(normalize(position)));
    let share = rain_share_over(position, footprint_m) * (1.0 - snow_share(air, air.z));
    return vec2<f32>(share, share * rain_heaviness_at(position));
}

// ★ THE WET GROUND FROZEN (Overcast's ice: "below freezing (0 °C) wet ground freezes over, freezing rain glazes it, and the ice
// thaws once it is warmer"): the share of the wet ground frozen by the air at the ground (the season's surface air by the body's
// lapse), over a band of a kelvin round water's freezing point (an interim band, registered).
const ICE_BAND_K: f32 = 1.0;

fn frozen_share(air: vec4<f32>) -> f32 {
    let t_c = air.x - water.light.y * air.z;
    return smoothstep(0.5 * ICE_BAND_K, -0.5 * ICE_BAND_K, t_c);
}

// ★ THE WET AND THE PUDDLES (x the wet share, y the puddles' level, Overcast's `ground.puddles`): the rain that passed over the
// drying time, each sample's raining share, and that share times its heaviness. Where the ground's air freezes, y carries the
// ice instead, as a negative share of the wet (a frozen puddle holds no water to ripple).
fn wet_words_over(position: vec3<f32>, footprint_m: f32) -> vec2<f32> {
    @if(TAKRAM_COVER || NO_WET)
    return vec2<f32>(0.0);
    let r = length(position);
    let n = position / r;
    let air = full_bilinear(cloud_air_tex, floor_uv(n));
    // (The bench's hold: soaked through with full puddles, frozen where the ground's air freezes.)
    @if(WET_HOLD)
    {
        let held_frozen = frozen_share(air);
        return vec2<f32>(1.0, 1.0 - 2.0 * held_frozen);
    }
    let wind = climate_wind(n);
    let u = length(wind);
    let reach = max(drift.body.x, 1.0);
    // The drying time, s; the farthest the wind carries the rain that is still drying, m.
    let t_dry = select(1.0e12, WET_FILM_MM / max(air.w, 1.0e-12) * 3600.0, air.w > 0.0);
    let far = min(2.0 * u * t_dry, reach);
    var wet = rain_puddling_over(position, footprint_m);
    if u > 0.0 {
        for (var k = 0; k < WET_STEPS; k++) {
            let s = (f32(k) + 0.5) / f32(WET_STEPS);
            let along = s * far;
            let tau = along / u;
            let weight = exp(-tau / t_dry) * (far / u) / (f32(WET_STEPS) * t_dry);
            wet += weight * rain_puddling_over(normalize(position + wind / u * along) * r, footprint_m);
        }
    }
    let held = clamp(wet, vec2<f32>(0.0), vec2<f32>(1.0));
    let frozen = frozen_share(air);
    return vec2<f32>(held.x, held.y * (1.0 - frozen) - held.x * frozen);
}

// ★ FRESH SNOW LYING (ruling B405, Overcast's snow settling while it snows): the share of Overcast's even layer (0.3 m) the
// snow that passed still holds — each sample's snowfall (its raining share × its rate where it rains × the snow's share,
// Jennings at its ground), mm of water an hour, summed over the time the wind took it here and kept by its melt: none melts
// where the ground's air freezes (it lies as far as the wind's reach, the synoptic scale's frozen field); above freezing the
// fresh layer melts by the degree-day law. Named Earth calibrations: fresh snow's density 100 kg/m³ (the layer 30 mm of water)
// and the degree-day factor 5 mm °C⁻¹ day⁻¹ (Hock 2003, snow 3–6).
const FRESH_LAYER_MM: f32 = 30.0;
const DEGREE_DAY_MM: f32 = 5.0;
const FRESH_STEPS: i32 = 8;
// The first step of the log-spaced past, s: the place's own snowfall over it, then the field the wind carried here.
const FRESH_FIRST_S: f32 = 600.0;

// The fresh snow's four heights over the sea's level, m (the map's four channels; the lighting reads each point's own height
// between them): the snow's phase and its melt change with the height, and a texel's mean ground is no mountain's.
const FRESH_HEIGHTS: vec4<f32> = vec4<f32>(0.0, 1500.0, 3000.0, 4500.0);

fn snow_mm_h_over(position: vec3<f32>, footprint_m: f32, height: f32) -> f32 {
    let air = full_bilinear(cloud_air_tex, floor_uv(normalize(position)));
    let cover = climate_cover(position);
    let raining = RAINING_SHARE * cover;
    if raining <= 0.0 {
        return 0.0;
    }
    return rain_share_over(position, footprint_m) * season_rain_mm_h(cover) / raining * snow_share(air, height);
}

fn fresh_snow_over(position: vec3<f32>, footprint_m: f32) -> vec4<f32> {
    return vec4<f32>(
        fresh_snow_at(position, footprint_m, FRESH_HEIGHTS.x),
        fresh_snow_at(position, footprint_m, FRESH_HEIGHTS.y),
        fresh_snow_at(position, footprint_m, FRESH_HEIGHTS.z),
        fresh_snow_at(position, footprint_m, FRESH_HEIGHTS.w),
    );
}

fn fresh_snow_at(position: vec3<f32>, footprint_m: f32, height: f32) -> f32 {
    @if(TAKRAM_COVER || NO_WET)
    return 0.0;
    let r = length(position);
    let n = position / r;
    let air = full_bilinear(cloud_air_tex, floor_uv(n));
    let wind = climate_wind(n);
    let u = length(wind);
    if u <= 0.0 {
        return 0.0;
    }
    let reach = max(drift.body.x, 1.0);
    let t_c = air.x - water.light.y * height;
    // The fresh layer's melting time, s (none below freezing).
    let melt_mm_s = DEGREE_DAY_MM * max(t_c, 0.0) / 86400.0;
    let t_melt = select(1.0e12, FRESH_LAYER_MM / max(melt_mm_s, 1.0e-12), melt_mm_s > 0.0);
    // The past walked in log-spaced steps (the recent snow counts most, a sample a step), from the place's own snowfall over the
    // first ten minutes to the farthest the wind carries snow that still lies.
    let tau_far = max(min(3.0 * t_melt, reach / u), 2.0 * FRESH_FIRST_S);
    var water_mm = snow_mm_h_over(position, footprint_m, height) * FRESH_FIRST_S / 3600.0;
    let ratio = log(tau_far / FRESH_FIRST_S);
    for (var k = 0; k < FRESH_STEPS; k++) {
        let tau = FRESH_FIRST_S * exp(ratio * (f32(k) + 0.5) / f32(FRESH_STEPS));
        let step_h = tau * ratio / f32(FRESH_STEPS) / 3600.0;
        let along = u * tau;
        water_mm += snow_mm_h_over(normalize(position + wind / u * along) * r, footprint_m, height) * step_h * exp(-tau / t_melt);
    }
    return clamp(water_mm / FRESH_LAYER_MM, 0.0, 1.0);
}

// ★ THE RAINING SHARE AT A PLACE FROM THE MAPS, as `local_cover_at` reads the cover (the same drift, the same fade); its own
// past the map's rim.
fn rain_share_at(position: vec3<f32>) -> f32 {
    let wind = climate_wind(normalize(position));
    let inner = cover_map_inner();
    let source = cover_map_uv(normalize(position - wind * cover_map.reach.y));
    if source.z >= inner {
        return rain_share_over(position, 0.0);
    }
    let now = textureSampleLevel(cover_map_tex, cover_sampler, source.xy, 0.0).y;
    let old_weight = cover_prev.reach.z;
    if old_weight > 0.0 {
        let old = map_uv(cover_prev, normalize(position - wind * cover_prev.reach.y));
        if old.z < inner {
            return mix(now, textureSampleLevel(cover_prev_tex, cover_sampler, old.xy, 0.0).y, old_weight);
        }
    }
    return now;
}

// ★ THE RAIN AT A PLACE FROM THE MAPS (W4.2's eye, W4.3's steps): `rain_at` with its share read from the maps.
fn rain_mapped(position: vec3<f32>) -> Rain {
    var out: Rain;
    @if(TAKRAM_COVER)
    return out;
    let cover = climate_cover(position);
    let mean = season_rain_mm_h(cover);
    let raining = RAINING_SHARE * cover;
    if mean <= 0.0 || raining <= 0.0 || textureDimensions(cloud_air_tex).x <= 1u {
        return out;
    }
    let air = full_bilinear(cloud_air_tex, floor_uv(normalize(position)));
    out.share = rain_share_at(position);
    out.rate_mm_h = mean / raining;
    out.snow = snow_share(air, air.z);
    return out;
}

// ★ THE COVER MAP'S PLACE of the unit direction `n`: its uv and its share of the cap's radius (one at the rim).
fn cover_map_uv(n: vec3<f32>) -> vec3<f32> {
    return map_uv(cover_map, n);
}

// The place of the unit direction `n` on the map stated by `m`.
fn map_uv(m: CoverMap, n: vec3<f32>) -> vec3<f32> {
    let alpha = 2.0 * asin(min(0.5 * length(n - m.centre.xyz), 1.0));
    let t = vec2<f32>(dot(n, m.east.xyz), dot(n, m.north.xyz));
    let s = length(t);
    let r = alpha / m.reach.x;
    let dir = select(vec2<f32>(0.0), t / s, s > 1.0e-12);
    return vec3<f32>(0.5 + 0.5 * r * dir, r);
}

// The map's rim a texel inside (the bilinear read stays within the baked disc).
fn cover_map_inner() -> f32 {
    return 1.0 - 2.0 / f32(textureDimensions(cover_map_tex).x);
}

// ★ THE COVER AT A PLACE (ruling B153): the cover map's where the air at `position` stood when the map was baked (the wind
// carries the cover between bakes), else the place's own; at its readings `here` ([`here_of`]).
fn local_cover_at(position: vec3<f32>, here: Here) -> f32 {
    let now = map_cover_at(position, here);
    // ★ A CHANGE OF THE MAP FADES IN (clouds.rs `COVER_FADE`): while the old map's weight stands, the cover is the two maps'
    // mix where the old one holds the place, so a cloud at its threshold thins or grows over the fade instead of switching.
    let old_weight = cover_prev.reach.z;
    if old_weight > 0.0 {
        let source = map_uv(cover_prev, normalize(position - here.wind * cover_prev.reach.y));
        if source.z < cover_map_inner() {
            return mix(now, textureSampleLevel(cover_prev_tex, cover_sampler, source.xy, 0.0).x, old_weight);
        }
    }
    return now;
}

// The cover at a place by the current map alone (the place's own past its rim).
fn map_cover_at(position: vec3<f32>, here: Here) -> f32 {
    let inner = cover_map_inner();
    if here.map.z < inner {
        let source = cover_map_uv(normalize(position - here.wind * cover_map.reach.y));
        if source.z < inner {
            return textureSampleLevel(cover_map_tex, cover_sampler, source.xy, 0.0).x;
        }
    }
    return place_cover(position);
}

fn local_cover(position: vec3<f32>) -> f32 {
    return local_cover_at(position, here_of(position));
}

// ★ THE SHARE OF A FOOTPRINT UNDER CLOUD, for its mean transmittance (C5, the design's CR2): where a footprint `footprint_m`
// is finer than the clouds' own scale every point is in cloud or not (one), past it the place's cover (the share of its
// area the clouds stand on, which C1's coverage table holds at every level) — by the footprint alone, smooth between.
// Under takram's interim coverage no cover is known: one.
fn footprint_cover(position: vec3<f32>, footprint_m: f32) -> f32 {
    @if(TAKRAM_COVER)
    return 1.0;
    @if(!TAKRAM_COVER)
    return mix(1.0, max(local_cover(position), 1.0e-3), shape_far_weight(footprint_m));
}

// ★ THE MEAN TRANSMITTANCE OF A FOOTPRINT AS AN OPTICAL DEPTH (C5): a footprint of mean optical depth `tau` whose share `c`
// is under cloud passes `1 − c·(1 − e^(−τ/c))` of the light (the clouds `τ/c` deep, the clear rest whole), not the plain
// `e^(−τ)` of the mean — which darkened every footprint holding a few small clouds (Jensen's inequality, the design's CR2).
// Wholly under cloud it keeps its own depth, however deep (2026-12-22: a floor of a millionth under the light held it at 13.8).
fn footprint_optical_depth(tau: f32, c: f32) -> f32 {
    if c >= 1.0 {
        return tau;
    }
    return -log(1.0 - c + c * exp(-tau / c));
}

// ★ THE ANVILS (ruling B157; Slingo 1987, QJRMS 113, the scheme whose convective law the climate's cover already is): deep
// convection spreads anvil cirrus over `2·(C − 0.3)` of the sky where its convective cloud `C` passes 0.3 — Slingo's test of
// a top above 400 hPa unread (the climate holds no convective top; the cover's own threshold stands for it). The storms'
// composite stays off this layer: it states the TOTAL cloud's ratio to its background over a 4 000 km square, and over a
// background with no anvil it drew the square itself (MEASURED from 8 000 km, a veil with straight edges); the storm's own
// high cloud waits for the cloud kinds by layer (registered). The high layer's cover at a place.
const ANVIL_ONSET: f32 = 0.3;
fn anvil_cover(position: vec3<f32>) -> f32 {
    return clamp(2.0 * (climate_cover(position) - ANVIL_ONSET), 0.0, 1.0);
}

// ★ EACH LAYER'S COVERAGE at a place and a weather level (under `TAKRAM_COVER`, the interim of ruling B134, takram's own): the
// low and the middle layer's from the place's cover there through the coverage measured on their drawn columns (so the drawn
// cover is the climate's), the high thin layer's from its anvils (ruling B157) through its own footprint's table, the fourth
// empty.
fn layer_coverage(position: vec3<f32>, mip_level: f32) -> vec4<f32> {
    return layer_coverage_at(position, here_of(position), mip_level);
}

// Each layer's coverage at a place's readings `here` ([`here_of`]).
fn layer_coverage_at(position: vec3<f32>, here: Here, mip_level: f32) -> vec4<f32> {
    return layer_coverage_of(local_cover_at(position, here), here, mip_level);
}

// Each layer's coverage at a place's cover `local` ([`local_cover_at`]) and readings `here`.
fn layer_coverage_of(local: f32, here: Here, mip_level: f32) -> vec4<f32> {
    // ★ THE CONTROL (ruling B134): takram's one coverage everywhere, under the bench's `VD_CLOUDS_CLIMATE_COVER=0`; the
    // climate's cover is the default (2026-10-31).
    @if(TAKRAM_COVER)
    return vec4<f32>(COVERAGE);
    let levels = vec2<f32>(textureDimensions(coverage_lut));
    // (The thickness law reads the place's visible cover itself: its cloud covers exactly that share by construction.)
    @if(CLOUD_FORM)
    {
        let anvils_form = clamp(2.0 * (here.climate.r - ANVIL_ONSET), 0.0, 1.0);
        let high_form_at = vec2<f32>((anvils_form * (levels.x - 1.0) + 0.5) / levels.x, (mip_level + 0.5) / levels.y);
        @if(HIGH_TAKRAM)
        let high_form = COVERAGE * f32(textureDimensions(cover_tex).x > 1u);
        @if(!HIGH_TAKRAM)
        let high_form = textureSampleLevel(coverage_lut, cover_sampler, high_form_at, 0.0).x;
        return vec4<f32>(clamp(local, 0.0, 1.0), 0.0, high_form, 0.0);
    }
    let low_mid = drawn_at(local, here_land(here), mip_level).x;
    let anvils = clamp(2.0 * (here.climate.r - ANVIL_ONSET), 0.0, 1.0);
    let high_at = vec2<f32>((anvils * (levels.x - 1.0) + 0.5) / levels.x, (mip_level + 0.5) / levels.y);
    @if(HIGH_TAKRAM)
    let high = COVERAGE * f32(textureDimensions(cover_tex).x > 1u);
    @if(!HIGH_TAKRAM)
    let high = textureSampleLevel(coverage_lut, cover_sampler, high_at, 0.0).x;
    return vec4<f32>(low_mid, low_mid, high, 0.0);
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

// ★ A TILED TEXTURE'S TWO DRAWS (ruling B153): each on the globe, turned into each other keeping the texture's mean and spread
// (`turn` the cosine and sine; one draw when the field stands still).
fn drawn_on_globe(tex: texture_2d<f32>, a: Globe, b: Globe, turn: vec2<f32>, repeat: f32, level: f32) -> vec4<f32> {
    let first = on_globe(tex, a, repeat, level);
    @if(COST_ONE_DRAW)
    return first;
    if turn.y == 0.0 {
        return first;
    }
    let mean = textureSampleLevel(tex, linear_repeat, vec2<f32>(0.5), f32(textureNumLevels(tex) - 1u));
    return mean + (first - mean) * turn.x + (on_globe(tex, b, repeat, level) - mean) * turn.y;
}

// ★ A NOISE'S TWO DRAWS (ruling B153) at `a` and `b` (metres), turned into each other about the noise's own `mean`, at the
// level `lod` (nought: the noise's own cells).
fn drawn_noise(
    tex: texture_3d<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    turn: vec2<f32>,
    repeat: vec3<f32>,
    mean: f32,
    lod: f32,
) -> f32 {
    let first = textureSampleLevel(tex, linear_repeat, a * repeat, lod).r;
    @if(COST_ONE_DRAW)
    return first;
    if turn.y == 0.0 {
        return first;
    }
    let second = textureSampleLevel(tex, linear_repeat, b * repeat, lod).r;
    return mean + (first - mean) * turn.x + (second - mean) * turn.y;
}

// The shape noise's and the detail noise's own means, and the detail's standard deviation as it is read (`clouds_cover.wesl`'s
// `shape_mean`, the table's second row).
fn noise_means() -> vec3<f32> {
    return textureLoad(shape_mean_tex, vec2<u32>(0u, 1u), 0).xyw;
}

// ★ THE DETAIL'S SPREAD THAT A READ AT THE LEVEL `lod` LOSES (2026-12-22), a standard deviation: nought at its own cells, the
// whole at its last level, where the read is its mean (measured on the texture, the table's second row down its levels).
fn detail_unseen_at(lod: f32) -> f32 {
    let last = f32(textureDimensions(shape_mean_tex).x - 1u);
    let x = clamp(lod / detail_last_level(), 0.0, 1.0) * last;
    let i = u32(floor(x));
    let a = textureLoad(shape_mean_tex, vec2<u32>(i, 1u), 0).z;
    let b = textureLoad(shape_mean_tex, vec2<u32>(min(i + 1u, u32(last)), 1u), 0).z;
    return mix(a, b, x - f32(i));
}

fn detail_last_level() -> f32 {
    return f32(textureNumLevels(shape_detail_tex) - 1u);
}

// ★ WHERE A SAMPLE READS THE FIELD (ruling B153): the weather tile's two draws on the globe, the shape noise's and the detail
// noise's (metres), and each pair's turn.
struct Place {
    weather_a: Globe,
    weather_b: Globe,
    weather_turn: vec2<f32>,
    shape_a: vec3<f32>,
    shape_b: vec3<f32>,
    shape_turn: vec2<f32>,
    detail_a: vec3<f32>,
    detail_b: vec3<f32>,
    detail_turn: vec2<f32>,
}

// The field standing still at `position` (the tables' measurements): one draw of each.
fn still_place(position: vec3<f32>) -> Place {
    let g = globe(position);
    let one = vec2<f32>(1.0, 0.0);
    return Place(g, g, one, position, position, one, position, position, one);
}

// ★ THE FIELD AS IT STANDS NOW at `position` (ruling B153): each draw where the air now at `position` stood at the draw's
// birth, at the draw's own offset.
fn place_now(position: vec3<f32>) -> Place {
    return place_at(position, here_of(position));
}

// The field as it stands now at a place's readings `here` ([`here_of`]).
fn place_at(position: vec3<f32>, here: Here) -> Place {
    let wind = here.wind;
    let w = drift.weather;
    let s = drift.shape;
    let d = drift.detail;
    return Place(
        globe(position - wind * w.turn.z + w.a.xyz),
        globe(position - wind * w.turn.w + w.b.xyz),
        w.turn.xy,
        position - wind * s.turn.z + s.a.xyz,
        position - wind * s.turn.w + s.b.xyz,
        s.turn.xy,
        position - wind * d.turn.z + d.a.xyz,
        position - wind * d.turn.w + d.b.xyz,
        d.turn.xy,
    );
}

// The gaps between the layers under a column's reach `reach` ([`layers_reach`], ruling B162): under the lowest base, and between
// the highest top and the high layer (none where the column reaches the high one).
fn interval_heights(reach: vec2<f32>) -> array<vec3<f32>, 2> {
    return array<vec3<f32>, 2>(
        vec3<f32>(MIN_INTERVAL_HEIGHTS.x, reach.y, MIN_INTERVAL_HEIGHTS.z),
        vec3<f32>(reach.x, MAX_INTERVAL_HEIGHTS.y, MAX_INTERVAL_HEIGHTS.z),
    );
}

fn inside_layer_intervals(height: f32, reach: vec2<f32>) -> bool {
    let bounds = interval_heights(reach);
    let inside = (vec3<f32>(height) > bounds[0]) & (vec3<f32>(height) < bounds[1]);
    return any(inside);
}

struct WeatherSample {
    height_fraction: vec4<f32>,
    density: vec4<f32>,
    // The low and middle layers' own thickness here, metres (ruling B162).
    thickness: vec2<f32>,
    // ★ THE THICKNESS LAW'S INPUTS (the bench's `VD_CLOUDS_FORM=1`, rulings B417, B418): the column's standard deviate `g`
    // ([`form_deviate`]), its parcel's depth `D` (m), the sample's height over its parcel's base and under its parcel's top
    // (m); and the visible cover `C`.
    form: vec4<f32>,
    form_cover: f32,
}

// A semicircle over each layer's normalized height, so the clouds round toward their tops.
fn shape_altering(height_fraction: vec4<f32>, bias: vec4<f32>) -> vec4<f32> {
    let biased = pow(height_fraction, bias);
    let x = clamp(biased * 2.0 - 1.0, vec4<f32>(-1.0), vec4<f32>(1.0));
    return 1.0 - x * x;
}

// `layer_mask` keeps the layers whose clouds are counted (takram's shadow layer mask in the shadow's march; all of them in
// the march).
// `height` is over the sea's level and `layers` the low and middle layers' bounds there ([`layers_at`]; [`TAKRAM_LAYERS`] for
// takram's own).
fn sample_weather(
    place: Place,
    height: f32,
    layers: vec4<f32>,
    mip_level: f32,
    layer_mask: vec4<f32>,
    coverage: vec4<f32>,
) -> WeatherSample {
    var weather: WeatherSample;
    weather.height_fraction = layer_fractions(height, layers);
    weather.thickness = vec2<f32>(layers.y - layers.x, layers.w - layers.z);
    let drawn = drawn_on_globe(local_weather_tex, place.weather_a, place.weather_b, place.weather_turn, 1.0, mip_level);
    let local_weather = pow(clamp(drawn, vec4<f32>(0.0), vec4<f32>(1.0)), WEATHER_EXPONENTS) * layer_mask;
    let height_scale = shape_altering(weather.height_fraction, SHAPE_ALTERING_BIASES);
    // The coverage's modulation of the weather (takram after Skybolt's idea), each layer's own (C1).
    let factor = 1.0 - coverage * height_scale;
    weather.density = remap_clamped4(
        mix(local_weather, vec4<f32>(1.0), COVERAGE_FILTER_WIDTHS),
        factor,
        factor + COVERAGE_FILTER_WIDTHS,
    );
    // ★ THE THICKNESS LAW (the bench's `VD_CLOUDS_FORM=1`, ruling B417; Considine et al. 1997, Wood & Hartmann 2006): the low and
    // middle layers one column from the parcel's base to its top, the weather's own deviate there, the coverage the place's
    // visible cover (`layer_coverage_of`); the column's thickness and its cloud in `sample_media`, which holds the droplets' air.
    @if(CLOUD_FORM)
    {
        media_height = height;
        let depth = max(layers.w - layers.x, 1.0);
        weather.form_cover = clamp(coverage.x, 0.0, 1.0) * layer_mask.x;
        weather.form = vec4<f32>(0.0, depth, height - layers.x, layers.w - height);
        if weather.form_cover > 1.0e-3 {
            weather.form.x = form_deviate(place);
        }
        // The column's height fraction over twice its parcel's depth (a thick column reaches past its parcel's); `sample_media`
        // sets it over the column's own base.
        weather.height_fraction.x = clamp((height - layers.x) / (2.0 * depth), 0.0, 1.0);
        weather.height_fraction.y = 0.0;
        weather.thickness = vec2<f32>(2.0 * depth, 1.0);
        // (The readers' early test: a column may stand here wherever the cover is not nought — a capped layer's hangs under its
        // parcel's base; its thickness and its place are decided in `sample_media`.)
        weather.density.x = select(0.0, 1.0, weather.form_cover > 1.0e-3);
        weather.density.y = 0.0;
    }
    return weather;
}

// ★ THE SHAPE'S EXPECTED THRESHOLD of each layer's weather density `d` (the table's two texels around it, linearly).
fn shape_expected(d: vec4<f32>) -> vec4<f32> {
    let last = f32(textureDimensions(shape_mean_tex).x - 1u);
    var out = vec4<f32>(0.0);
    for (var k = 0; k < 4; k++) {
        let x = clamp(d[k], 0.0, 1.0) * last;
        let i = u32(floor(x));
        let j = min(i + 1u, u32(last));
        let a = textureLoad(shape_mean_tex, vec2<u32>(i, 0u), 0)[k];
        let b = textureLoad(shape_mean_tex, vec2<u32>(j, 0u), 0)[k];
        out[k] = mix(a, b, x - f32(i));
    }
    return out;
}

// ★ HOW FAR THE SHAPE IS PAST ITS OWN FOOTPRINT (C5): nought while a sample's footprint `footprint_m` (metres) stays under a
// quarter of the shape noise's period, one from a whole period on (each sample then reads the shape's mean, no longer one
// random point of it), smooth between — by the distance alone, no rung.
fn shape_far_weight(footprint_m: f32) -> f32 {
    return smoothstep(0.25, 1.0, footprint_m * SHAPE_REPEAT.x);
}

fn layer_density(height_fraction: vec4<f32>) -> vec4<f32> {
    return DENSITY_EXP_TERMS * exp(DENSITY_EXPONENTS * height_fraction) + DENSITY_LINEAR_TERMS * height_fraction
        + DENSITY_CONSTANT_TERMS;
}

struct MediaSample {
    weight: vec4<f32>,
    scattering: f32,
    extinction: f32,
    // ★ THE DROPLETS (ruling B157): their mean diameter at the sample (µm, the water layers' extinction-weighted), and the
    // water layers' share of the sample's extinction (the rest the high layer's ice).
    droplet_um: f32,
    water_share: f32,
}

// ★ THE ADIABATIC WATER of the low and the middle layer at their heights over their bases `h` (metres), over a surface whose
// land share is `land` (ruling B157; `clouds.rs`'s `CloudWater`): each layer's extinction where the cloud holds its whole
// adiabatic water (x, y; m⁻¹) and its droplets' mean diameter (z, w; µm) — `LWC = Γ_l·h`, `r_v = (3·LWC/(4π·ρ_w·N))^⅓`,
// `r_e = r_v·k^−⅓`, `β = (3/2)·LWC/(ρ_w·r_e)`, `d = 2·r_v·e^(−σ²)` (Jendersie & d'Eon's mean diameter, σ 0.25).
const WATER_DENSITY: f32 = 1000.0;
const DROPLETS_SIGMA2: f32 = 0.0625;
fn adiabatic_water(h: vec2<f32>, land: f32) -> vec4<f32> {
    let lwc = max(water.condensation.xy * max(h, vec2<f32>(0.0)), vec2<f32>(1.0e-12));
    let number = mix(water.droplets.x, water.droplets.y, land);
    let k = mix(water.droplets.z, water.droplets.w, land);
    let r_v = pow(3.0 * lwc / (4.0 * PI_MEDIA * WATER_DENSITY * number), vec2<f32>(1.0 / 3.0));
    let r_e = r_v * pow(k, -1.0 / 3.0);
    let extinction = 1.5 * lwc / (WATER_DENSITY * r_e);
    return vec4<f32>(extinction, 2.0e6 * r_v * exp(-DROPLETS_SIGMA2));
}

// ★ THE LEVELS THE SHAPE AND ITS DETAIL ARE READ AT (x, y; 2026-11-01): nought — their own cells — unless a reader states
// coarser ones before it reads (the shadow map, [`noise_lods_for_spacing`]: its lines must not sample the noises' own grid).
var<private> media_noise_lods: vec2<f32>;
// The detail's spread that level loses ([`detail_unseen_at`]), stated with it.
var<private> media_detail_unseen: f32;

// ★ THE DETAIL'S THRESHOLD on each layer's shaped density `d` at a detail value `detail`: fluffy at a cloud's top, whippy at its
// foot (`top` one from two fifths of its height).
fn detailed(d: vec4<f32>, detail: f32, top: vec4<f32>) -> vec4<f32> {
    let modifier = mix(vec4<f32>(pow(detail, 6.0)), vec4<f32>(1.0 - detail), top) * SHAPE_DETAIL_AMOUNTS;
    return remap_clamped4(d * 2.0, modifier * 0.5, vec4<f32>(1.0));
}

// ★ THE NOISES' LEVELS for samples `spacing_m` apart (2026-11-01): the level whose cells are twice the spacing (the samples
// then hold every feature the level keeps — Nyquist), nought where the noise's own cells already are.
fn noise_lods_for_spacing(spacing_m: f32) -> vec2<f32> {
    let cells = vec2<f32>(
        1.0 / (SHAPE_REPEAT.x * f32(textureDimensions(shape_tex).x)),
        1.0 / (SHAPE_DETAIL_REPEAT.x * f32(textureDimensions(shape_detail_tex).x)),
    );
    return max(vec2<f32>(0.0), log2(2.0 * spacing_m / cells));
}

// `place` where the sample reads the field (`place_now`, or `still_place` for the tables); `footprint_m` the sample's footprint,
// metres (C5); `land` the land's share under it (ruling B157: the droplets' air).
fn sample_media(
    weather: WeatherSample,
    place: Place,
    mip_level: f32,
    jitter: f32,
    footprint_m: f32,
    land: f32,
) -> MediaSample {
    var density = weather.density;
    let swirl = drawn_on_globe(turbulence_tex, place.weather_a, place.weather_b, place.weather_turn, TURBULENCE_REPEAT.x, 0.0);
    let turbulence = TURBULENCE_DISPLACEMENT
        * (swirl.rgb * 2.0 - 1.0)
        * dot(density, remap_clamped4(weather.height_fraction, vec4<f32>(0.3), vec4<f32>(0.0)));
    let means = noise_means();
    // ★ THE SHAPE, AND ITS EXPECTED VALUE PAST ITS FOOTPRINT (C5): the near threshold on the noise, the far one its mean.
    let far = shape_far_weight(footprint_m);
    var shaped = vec4<f32>(0.0);
    if far < 1.0 {
        let shape = drawn_noise(
            shape_tex,
            place.shape_a + turbulence,
            place.shape_b + turbulence,
            place.shape_turn,
            SHAPE_REPEAT,
            means.x,
            media_noise_lods.x,
        );
        shaped = remap_clamped4(density, vec4<f32>(1.0 - shape) * SHAPE_AMOUNTS, vec4<f32>(1.0));
    }
    if far > 0.0 {
        shaped = mix(shaped, shape_expected(density), far);
    }
    density = shaped;
    // ★ THE THICKNESS LAW (the bench's `VD_CLOUDS_FORM=1`, rulings B417, B418; Considine, Curry & Wielicki 1997, tested by Wood &
    // Hartmann 2006): a column's cloud is `h = h̄ + σ_h·g` thick (`g` the column's standard deviate, [`form_deviate`]), cloud
    // where it reaches the depth `h₁` at which the cloud's optical depth from above reaches one — the visible cover `C` exactly,
    // `a = Φ⁻¹(1 − C)` — and its mean over the cloudy columns the parcel's depth `D`: `λ = φ(a)/C`, `σ_h = (D − h₁)/(λ − a)`,
    // `h̄ = h₁ − σ_h·a`. Where the parcels lift (Neggers' entraining parcel) the cloud stands on its parcel's base up `h`, its top
    // the free one; under a capped layer (Lilly's, under its inversion) it hangs from its parcel's top down `h`, its base the
    // free one (a deck varies at its base under a flat top, Wood & Hartmann 2006; the top undulates by a few hundredths of the
    // layer's depth, `TOP_UNDULATION`); the capped share between ([`cloud_capped_at`]).
    // Its water the adiabatic law's from its own base, at the share its parcels keep (ruling B420); no eraser — a cover past one
    // half draws one sheet with holes, toward one a closed deck, under it the field's own islands.
    var fractions = weather.height_fraction;
    // (Under the form: the sample's height over its own column's base, the adiabatic water's height.)
    var form_rise = 0.0;
    var form_extinction = 0.0;
    @if(CLOUD_FORM)
    {
        let g = weather.form.x;
        let c = weather.form_cover;
        let depth = weather.form.y;
        // The adiabatic extinction a metre over the base (`β = β₁·h^(2/3)`, so `τ(h) = (3/5)·β₁·h^(5/3)`), at the water the
        // clouds keep (ruling B420: the liquid water `f·Γ_l·h`, so the extinction `f^(2/3)` of the adiabatic's).
        let water_share = pow(clamp(media_adiabatic, 1.0e-3, 1.0), 2.0 / 3.0);
        let h1 = form_least_depth(media_adiabatic, land);
        var chance = 0.0;
        var rise = 0.0;
        var extinction = 0.0;
        // Only the visible columns (`g ≥ a`: `h ≥ h₁`) — the cover counts a column as cloud where its optical depth reaches one,
        // so a thinner one is no cloud (ruling B150 item 3: clear air, not haze). Where the water is too thin for the parcel's
        // depth to reach `h₁` (MEASURED: a third of the floor's texels keep under a hundredth of the adiabatic water — the
        // entraining parcel never saturating) the law's own boundary: `σ_h → 0`, every visible column `h₁` deep — the cover
        // kept, at the least cloud that is one. MEASURED before it: those columns were cut away by the bench's bound of twice
        // the depth, the cover lost there and its edge the fraction's iso-line between the climate's cells (straight steps).
        if c > 1.0e-3 {
            let a = normal_quantile(1.0 - c);
            let lambda = normal_pdf(a) / c;
            let sigma_h = max(depth - h1, 0.0) / max(lambda - a, 1.0e-3);
            let bound = max(2.0 * depth, h1);
            // ★ THE EDDIES UNDER THE THERMALS ([`TURBULENCE_PER_DEPTH`]): their band joins the column's deviate where the
            // sample's footprint resolves it (the shape's own rule: from a quarter of its width to one), its unseen part the
            // threshold's spread — a column's sides and top ragged at the eddies' scales, their mean where they are unseen.
            let width = max(media_column.w + media_column.y, 1.0) / TURBULENCE_PER_DEPTH;
            let seen = 1.0 - smoothstep(0.25, 1.0, footprint_m / width);
            let share = form_turbulence_share();
            var g_seen = g;
            if seen > 0.0 {
                g_seen += sqrt(share) * seen * form_turbulence(place);
            }
            let spread = sqrt(share * (1.0 - seen * seen));
            // Where the parcels lift: the sample `form.z` over its parcel's base, cloud where its column reaches it, its water
            // that height's.
            let t_lift = form_threshold(weather.form.z, a, h1, sigma_h, bound);
            let lift = form_chance(g_seen, t_lift, spread);
            // Under a capped layer: the sample `form.w` under its parcel's top (undulating by `TOP_UNDULATION` of the layer's
            // depth with the thermals' deviate), cloud where its column hangs down to it, its water the column's mean thickness
            // where it is cloud less that depth.
            let undulation = TOP_UNDULATION * max(media_column.w + media_column.y, 1.0) * media_xi;
            let under = weather.form.w + undulation;
            let t_cap = form_threshold(under, a, h1, sigma_h, bound);
            let cap = form_chance(g_seen, t_cap, spread);
            var cap_rise = 0.0;
            if cap > 0.0 {
                cap_rise = max(min(h1 + sigma_h * (form_cloudy_mean(g_seen, t_cap, spread) - a), bound) - under, 0.0);
            }
            let lift_water = adiabatic_water(vec2<f32>(weather.form.z, 0.0), land).x;
            let cap_water = adiabatic_water(vec2<f32>(cap_rise, 0.0), land).x;
            chance = mix(lift, cap, media_capped);
            // ★ THE WATER IT KEEPS scales its extinction, after its shape (ruling B420: `f^(2/3)` of the adiabatic's) — MEASURED
            // before (2026-12-21): read as the shape's density, takram's detail remap (`2d` against its erosion) doubled a thin
            // cloud's share where the detail was low and erased it where high, and left a whole one untouched (flat decks).
            extinction = water_share * mix(lift * lift_water, cap * cap_water, media_capped);
            rise = mix(max(weather.form.z, 0.0), cap_rise, media_capped);
            // The column's own share of its depth (the detail's "fluffy at the top, whippy at the bottom", the high layer's).
            let h_seen = min(h1 + sigma_h * max(g_seen - a, 0.0), bound);
            fractions.x = clamp(rise / max(h_seen, 1.0), 0.0, 1.0);
            media_own_column = pow(h_seen / h1, 5.0 / 3.0);
            media_own_above = media_own_column * (1.0 - pow(fractions.x, 5.0 / 3.0));
        }
        density.x = chance;
        density.y = 0.0;
        // ★ ITS WATER BY ITS OWN HEIGHT over its base (MEASURED 2026-12-21: read as a share of twice the parcel's depth, a
        // column deeper than that — every one where the parcel is shallower than `h₁` — held the water of that depth alone,
        // far under an optical depth of one: the lifted cells' clouds cut away, their edge the regime's straight iso-line).
        form_rise = rise;
        form_extinction = extinction;
    }
    // ★ THE DETAIL, AND ITS EXPECTED VALUE WHERE IT IS NOT READ (2026-12-22; the shape's own rule, C5). The threshold doubles the
    // density and then erodes it; dropped whole past the weather's level one, a cloud lost half its density there: the shadow
    // map's nearest square passes that level in one step (MEASURED on the descent's film at 623 km: every vein of a deck
    // brighter in one frame, 10 levels in a tile; its second square at 371 km), and between levels a half and one and a half the
    // march's rays drew the one cloud or the other, a grain. Now a reader that does not see the detail takes the threshold's
    // mean over the spread it does not see — the two values one standard deviation round it, each half (exact to the third
    // order) — so the cloud keeps its water at every distance and the detail alone fades. The march drops it by its level, a ray
    // at a time; a reader that states its own levels (the shadow map) reads it down to its last one, where the read is its mean.
    @if(COST_NO_DETAIL)
    let detail_on = false;
    @if(!COST_NO_DETAIL)
    let by_weather_level = mip_level * 0.5 + (jitter - 0.5) * 0.5 < 0.5;
    @if(!COST_NO_DETAIL)
    let by_own_level = media_noise_lods.y < detail_last_level();
    @if(!COST_NO_DETAIL)
    let detail_on = select(by_weather_level, by_own_level, media_noise_lods.y > 0.0);
    var detail = means.y;
    var unseen = means.z;
    if detail_on {
        detail = drawn_noise(
            shape_detail_tex,
            place.detail_a + turbulence,
            place.detail_b + turbulence,
            place.detail_turn,
            SHAPE_DETAIL_REPEAT,
            means.y,
            media_noise_lods.y,
        );
        unseen = media_detail_unseen;
    }
    let toward_top = remap_clamped4(fractions, vec4<f32>(0.2), vec4<f32>(0.4));
    if unseen > 0.0 {
        density = 0.5
            * (detailed(density, max(detail - unseen, 0.0), toward_top)
                + detailed(density, min(detail + unseen, 1.0), toward_top));
    } else {
        density = detailed(density, detail, toward_top);
    }
    // ★ THE MEDIUM (ruling B157): the low and the middle layer's by the adiabatic law, the weather's fullness the share of the
    // adiabatic water the cloud keeps; the high layer's ice at takram's own density (its law owed).
    var water_heights = fractions.xy * weather.thickness;
    @if(CLOUD_FORM)
    {
        water_heights.x = form_rise;
    }
    let adiabatic = adiabatic_water(water_heights, land);
    let takram = clamp(density * DENSITY_SCALES * layer_density(fractions), vec4<f32>(0.0), vec4<f32>(1.0));
    density = vec4<f32>(density.xy * adiabatic.xy, takram.z, 0.0);
    // (The thickness law's cloud: its chance at the sample times its water's extinction — the detail is in its deviate.)
    @if(CLOUD_FORM)
    {
        density.x = form_extinction;
    }
    // ★ NO SUB-VISIBLE CLOUD (ruling B150 item 3): the cover counts a column as cloud where its optical depth across the layer
    // reaches one (`clouds_cover.wesl`'s `cover_visible`), so a medium too thin to reach one across its whole layer is no
    // cloud by the same measure — takram's soft coverage ramp drew such wisps everywhere, and along an oblique ray over a
    // nearly clear place they read as a haze (60 km: σ ≈ 0.0004 m⁻¹ under a cover of 0.003). The tables are measured with it.
    // The low and the middle layers only — the cover's own; cirrus is thin by nature (τ 0.03–3) and keeps every wisp.
    let layer_thickness = max(
        vec4<f32>(weather.thickness, MAX_LAYER_HEIGHTS.z - MIN_LAYER_HEIGHTS.z, 1.0),
        vec4<f32>(1.0),
    );
    var sub_visible = density * layer_thickness < vec4<f32>(1.0);
    // (The thickness law draws only its visible columns, each whole: the test on one sample is not the column's, ruling B418.)
    @if(CLOUD_FORM)
    {
        sub_visible.x = false;
    }
    density = select(density, vec4<f32>(0.0), sub_visible & vec4<bool>(true, true, false, false));
    media_own_below = 0.6 * dot(density.xy, water_heights) * (SCATTERING_COEFFICIENT + ABSORPTION_COEFFICIENT);
    var media: MediaSample;
    let sum = density.x + density.y + density.z + density.w;
    media.weight = density / max(sum, 1.0e-12);
    media.scattering = sum * SCATTERING_COEFFICIENT;
    media.extinction = sum * ABSORPTION_COEFFICIENT + media.scattering;
    let wet = density.x + density.y;
    media.water_share = wet / max(sum, 1.0e-12);
    media.droplet_um = select(adiabatic.z, (density.x * adiabatic.z + density.y * adiabatic.w) / wet, wet > 0.0);
    return media;
}
