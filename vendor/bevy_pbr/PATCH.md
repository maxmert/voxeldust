# bevy_pbr 0.20.1 — the VOXELDUST patch (re-based from 0.18.1 on 2026-11-02; rulings B70, B174, B175)

A verbatim copy of `bevy_pbr` 0.20.1 from crates.io, wired by `[patch.crates-io]` in the workspace root, with the changes
below. Every hunk is marked `VOXELDUST PATCH`. The 0.18.1 record of each change (its measurement and its ruling) stays in
this file's git history (`git log -- vendor/bevy_pbr/PATCH.md`); the move's design is
`docs/investigation/2026-10-09/bevy_020_migration_design.md` (§4.9 the re-base, UQ7 (a)).

## KEPT (re-based onto 0.20.1's WESL shaders and its passes-as-systems)

| # | The change | Where (0.20.1) |
|---|---|---|
| 2 | THE SKY PER SAMPLE under multisampling: the sky fragment runs per sample (`@builtin(sample_index)`) and reads that sample's depth, so a ground/sky edge keeps its coverage (upstream still reads sample 0) | `atmosphere/render_sky.wesl` (two entry points around one body, `sky`) |
| 3 | THE MARCH READS ONLY ITS OWN PATH: under the raymarched mode the lookup tables are not read and overwritten; the aerial table (read only by the lookup branch) is not built | `render_sky.wesl`; `atmosphere/node.rs` (`atmosphere_luts`) |
| 4 | THE AIR OVER A PIXEL MARCHED ONCE (multisampled views): a compute pass marches each pixel once before the sky pass (two view-size Rgba32Float textures); the sky pass takes an all-sky pixel's march as it is, an all-ground pixel's by one partial step | `atmosphere/sky_air.wesl` (new), `resources.rs` (`sky_air` layout, `SkyAirPipeline`, `AtmosphereTextures::sky_air`, the bind groups), `node.rs` (`render_sky` dispatches it), bindings 14–15 of the MSAA sky layout |
| 5 | `AtmosphereSettings::sun_disk_on_sky` (the temporal path's points pass draws the disc after the reconstruction) | `atmosphere/mod.rs`, `types.wesl`, `render_sky.wesl` |
| 6 | THE AIR UNDER ITS GROUND (rulings B25, B26): the march starts at the TRUE eye; a pixel's ray runs through the air under the inner sphere to its depth or to the FLOOR sphere; one term may grow by its law under the sphere (nought in the game); the ground's sunlight crosses the air between it and the sphere. Since 0.20 `Atmosphere` lives in `bevy_light`, so `AtmosphereBelow` is ITS OWN COMPONENT on the atmosphere entity | `atmosphere/mod.rs` (`AtmosphereBelow`, `ExtractedAtmosphere::below`), `resources.rs` (`GpuAtmosphere::below_*`), `types.wesl`, `functions.wesl` (`below_growth`, `below_transmittance`, `sample_pixel_inscattering`, `get_eye_position`, the ray kinds `RAY_TABLE_SKY`/`RAY_TO_SURFACE`/`RAY_PIXEL_SKY`, `pixel_sky_distance`, `get_depth_segment`), `sky_view_lut.wesl`, `render/pbr_lighting.wesl` |
| 7 | THE SUN AT THE SPHERE: the visible-sun root's argument held at nought (a lifted radius under the sphere made it NaN) | `functions.wesl` (`calculate_visible_sun_ratio`) |
| — | THE CLOUDS' SHADOW (rulings B132, B153, B157): the clouds' Beer shadow map read by the sun's light on every lit surface, and the light a cloud column passes; a view without a `ViewCloudShadow` binds the fallback (no cascades) | `atmosphere/cloud_shadow.rs` + `cloud_shadow.wesl` (new), `types.wesl` (`CloudShadow`), `render/mesh_view_bindings.rs/.wesl` — **BINDINGS 39–40** (0.18's 32–33 are upstream's atmosphere bindings in 0.20), `render/pbr_lighting.wesl` |
| — | THE AIR'S STILL TABLES (2026-10-24): the transmittance and multiple-scattering tables built once per the words they read, not every frame | `resources.rs` (`AtmosphereStillLuts`, `StillLuts`, `StillKey`, `AtmosphereStillBuilt`), `node.rs` |
| — | THE MAP FILTERED ONCE: `EnvironmentMapRefresh` (redraw and refilter the generated environment maps only on the frames the app asks) and `generator_runs` | `light_probe/generate.rs`, `atmosphere/environment.rs` (`atmosphere_environment`) |
| — | THE VIEW'S MAP FILTERED AFTER ITS DRAWING (new at 0.20): upstream 0.20 downsamples and filters every generated map in the `Render` schedule BEFORE the views, so a view's own map (the air's sky-light cube on a camera, drawn by the view's `atmosphere_environment`) was filtered one frame after its drawing — and under `EnvironmentMapRefresh` a frame that drew the map never filtered it. A view's own map is now downsampled and filtered in the view's `Core3d` schedule (`view_environment_map_generator`), after the air's drawing (and the game's clouds drawn into it) and before the main pass, the same frame, as 0.18's per-view graph did; maps not on a view keep upstream's place | `light_probe/generate.rs` (`downsample_map`, `filter_map`, `view_environment_map_generator`), `atmosphere/mod.rs` (the order) |
| — | THE TEXTURES' OWN SHADOW IN THE G-BUFFER (ruling B187): the byte upstream gives the clearcoat (4 bits of it, 4 of its roughness) carries the pixel's `directional_shadow_factor` — the share of the star's direct light the ground's own textures let through (their parallax self-shadow) — and the light pass reads it back, so the one geometry pass lights it as the forward path does; the game draws no clearcoat (a deferred clearcoat reads nought) | `deferred/functions.wesl` (`deferred_gbuffer_from_pbr_input`, `pbr_input_from_deferred_gbuffer`) |
| — | THE SURFACE'S OWN SUNLIT SHARE WITHOUT THE MAPS (ruling B302): `directional_shadow_factor` (the textures' own shadow, the far forest's canopy term's sunlit shares) multiplies the star's direct light whether or not the shadow maps are on — upstream applies it only inside the shadow-map branch, so with the eye past the shadows' reach (the maps off) the far forest drew fully sunlit (MEASURED 2026-11-28 from 15 km and 400 km) | `render/pbr_functions.wesl` (`apply_pbr_lighting`, the directional lights) |
| — | THE DEFERRED LIGHT'S RECTANGLE: the deferred light pass lights the main pass's viewport at the render size (`MainPassResolutionOverride`) and reads each pixel against it (upstream lit the whole target) | `deferred/mod.rs` (`deferred_lighting`), `deferred/functions.wesl` |
| — | THE MARCH'S RECTANGLE (2026-11-10): the depth ray march (the contact shadows', the screen-space reflections') reads the depth prepass inside the main pass's viewport at the render size, each tap held a half texel inside it, and counts its steps in that viewport's pixels; upstream read its view-space coordinates across the whole depth texture, so at the window's 0.67 render scale the contact shadows drew straight-edged squares of false shadow (a walker's "slab", the coasts' quads) | `ssr/raymarch.wesl` (`main_pass_depth_uv`, `depth_sample_linear`, `depth_sample_nearest`, `depth_ray_march_march`) |
| — | PUBLIC for the game's passes: the pass systems `atmosphere_luts`, `atmosphere_environment`, `render_sky` (0.18's graph labels `AtmosphereNode` became these systems) and the probe's `AtmosphereEnvironmentMap`, `AtmosphereProbeTextures` | `atmosphere/mod.rs`, `resources.rs` |

## RETIRED TO UPSTREAM (UQ7 (a))

| # | The 0.18 change | Upstream 0.20.1 |
|---|---|---|
| 1 | The planet's centre stated (`Atmosphere::planet_center`) | The atmosphere ENTITY's `GlobalTransform` (#23651): the game spawns one at the planet's centre (`world_to_atmosphere`) |
| 8 | The sky table's eye and frame (built once on the CPU; the camera looking straight down made NaN) | The table marched from the true eye (#22938) and the frame from `atmosphere_transforms` with a world-fixed reference and its own fallback |
| 9 | The environment pass's diagnostic span | Upstream records `atmosphere_environment`, `atmosphere_luts`, `render_sky` (#25398) |
| — | The masked deferred ground drawn once (`material.rs`) | Upstream skips the masked phase for a deferred material |

## THE SHADER LANGUAGE

0.20 drops naga_oil: every module is WESL (`import package::…`, `@if(...)`). Our two new modules follow it: `sky_air.wesl`
(embedded) and `cloud_shadow.wesl` (a library, `bevy_pbr::atmosphere::cloud_shadow`).
