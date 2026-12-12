//! THE SKY ON SCREEN (slice 8s, `docs/investigation/2026-09-08/landforms/slice_8s_design.md`).
//!
//! The engine's atmosphere (Hillaire 2020 as Bevy 0.18 ships it, with the planet-centre patch in
//! `vendor/bevy_pbr`) draws ONE body's air a frame as a volume around a sphere: the sky dome, the
//! aerial perspective on every ground pixel, the sun's transmittance on the ground, the sun disc,
//! and the dome as the light that fills the shadows. This module WIRES it and computes nothing
//! physical: every number comes from `vd_client::sky` (the laws over the charter's words).
//!
//! Which body (design §7): among the bodies with air in the window, the one whose shell subtends
//! the largest angle at the eye — `top_radius / distance`. A body without air is never a
//! candidate; no candidate ⇒ no atmosphere on the camera, and the picture is what it was.
//!
//! Example: a pilot standing on an airless moon sees its planet's blue rim in the sky, because the
//! planet's shell is the largest in view; the ray to the moon's own ground crosses none of that
//! air, so the moon's horizon stays sharp and black-skied. No code names the moon or the planet.

use std::collections::BTreeMap;

use bevy::light::atmosphere::{Falloff, PhaseFunction, ScatteringMedium, ScatteringTerm};
use bevy::light::{Atmosphere, AtmosphereEnvironmentMapLight, SunDisk};
use bevy::pbr::{AtmosphereBelow, AtmosphereMode, AtmosphereSettings};
use bevy::prelude::*;
use vd_client::sky as laws;
use vd_core::glam::DVec3;
use vd_core::look::BodyCharter;
use vd_core::pose::RealmId;

use crate::terrain::{Terrain, env_or};

/// `VD_SKY=0` draws no atmosphere and no HDR (the picture as before 8s: the airless control).
const SKY_ENV: &str = "VD_SKY";
/// `VD_SKY_MODE=lut|ray`: the engine's lookup mode or its raymarched mode (design §6 measures).
const SKY_MODE_ENV: &str = "VD_SKY_MODE";
/// `VD_SKY_ENV_PX`: the sky-light environment map's edge, pixels.
const SKY_ENV_PX_ENV: &str = "VD_SKY_ENV_PX";
/// ★ THE SKY-LIGHT MAP'S EDGE: 256 pixels a face (the speed work, 2026-10-22; the engine's own default is 512). The engine
/// draws the air into this cube and filters it into the ground's and the water's sky light EVERY FRAME (the radiance mips
/// by importance sampling, the irradiance by 1 024 samples a texel), and that compute runs beside little else on the
/// GPU. MEASURED at the walker's stand under a low sun (4.5° up), the GPU frame (`VD_GPU_CLOCK=passes`, headless
/// 1284 × 720): 68.2 ms at 512, 57.3 ms at 256, 51.7 ms at 128; the picture against 512: no pixel past one level at 256
/// (1.8 % of the pixels by one level, the 8-bit rounding) and at 128 (3.6 %). The cloudless sky is smooth at a texel of
/// either size, and the water reads the map through its GGX lobe at the sea's roughness (perceptual ~0.45), many texels
/// wide at both; 128 is not taken while the water's reflection is unjudged in a picture.
const ENV_MAP_PX: u32 = 256;
/// ★ THE AIR'S MARCH, STEPS A PIXEL (ruling B126, 2026-10-23; the engine's own default is 16): the sky pass and the air's
/// once-a-pixel march (`sky_air.wesl`) integrate each pixel's air in this many steps. MEASURED on the window's path at a
/// full Retina screen (3194 × 1791 display, the 0.67 scale, this M4): the sky pass 5.95 ms at 16 steps, 4.33 at 12, 2.96 at
/// 8; at 8 the upper sky stands 5–7 levels darker (the march's own error over the air's whole height), the hazed ground
/// about one level. The owner, on the pictures side by side: *"I don't see the difference, so keep most performant"*.
const SKY_MARCH_STEPS: u32 = 8;
/// `VD_SKY_ENV_REFRESH=always`: the sky-light map drawn and filtered every frame (the engine's own way), for a run that
/// measures [`SkyLightRefresh`] against it.
const SKY_ENV_REFRESH_ENV: &str = "VD_SKY_ENV_REFRESH";
/// ★ THE SKY LIGHT'S TOLERANCE: half an 8-bit level of the picture (ruling B27's rounding). Between two refreshes no input
/// of the map may move the light it gives by more than this share.
const SKY_LIGHT_STEP: f64 = 0.5 / 255.0;
/// ★ THE SKY LIGHT'S FALLBACK: the map is drawn again at least every this many frames whatever its inputs did, so a cause
/// the rule does not read (a pipeline compiled late, a map made while its tables were still empty) lasts half a second at
/// sixty frames a second.
const SKY_LIGHT_FALLBACK_FRAMES: u32 = 30;
/// ★ `VD_SKY_FLAT=1`: THE CONTROL (design §3.3, G-SKY-CONTROL) — the planet centre as upstream Bevy
/// fixes it, `(0, −R, 0)` under the world origin, so the unpatched reading can be measured against
/// the patched one from the same stand. A measurement knob, never a mode anybody flies.
const SKY_FLAT_ENV: &str = "VD_SKY_FLAT";
/// ★ `VD_SKY_PICK=<planet seed>`: THE HANDOVER'S MEASUREMENT KNOB (design §7, S6) — hold the pick on
/// one body with air, so two pilots at ONE stand between two airy bodies take the two pictures a
/// handover would flip between, and their difference is what the flip costs. Never a mode anybody
/// flies; a body without air, or absent, leaves the rule in force.
const SKY_PICK_ENV: &str = "VD_SKY_PICK";

/// What the flags said at startup: the operational knobs, in ONE struct (no inline literals).
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkyConfig {
    pub enabled: bool,
    pub raymarched: bool,
    pub env_map_px: u32,
    pub env_refresh_always: bool,
    pub flat: bool,
    pub pick_hold: Option<u64>,
}

impl SkyConfig {
    #[must_use]
    pub fn from_env() -> SkyConfig {
        let mode: String = env_or(SKY_MODE_ENV, "ray".to_owned());
        SkyConfig {
            enabled: env_or(SKY_ENV, 1u8) != 0,
            raymarched: mode != "lut",
            env_map_px: env_or(SKY_ENV_PX_ENV, ENV_MAP_PX),
            env_refresh_always: env_or(SKY_ENV_REFRESH_ENV, String::new()) == "always",
            flat: env_or(SKY_FLAT_ENV, 0u8) != 0,
            pick_hold: std::env::var(SKY_PICK_ENV)
                .ok()
                .and_then(|v| v.trim().parse().ok()),
        }
    }
}

/// ★ THE SKY LIGHT DRAWN WHEN ITS INPUTS MOVED (the vendored ninth change, `EnvironmentMapRefresh`). The engine draws the
/// air into the sky-light cube and filters it into the ground's and the water's sky light; MEASURED at the walker's stand
/// (headless, `VD_GPU_CLOCK=passes`) one drawing and filtering is ~5.5 ms of the GPU frame at 256 a face, and the engine
/// did it every frame though its inputs barely move. The map is a function of the body's air, the eye's place in it (its
/// up and its height) and the sun (its direction, its light and its colour); this judges each frame whether any of them moved past
/// [`SkyLightTolerance`] since the map was last drawn, and tells the render world. The camera's own turn is not an input: the
/// engine draws the map in the world's axes from a sky table that turns with the camera (MEASURED 2026-10-22: a 1.2 rad
/// turn, the picture 0.6 s later against a map drawn every frame, max 1 level).
#[derive(Resource, Default)]
pub struct SkyLightRefresh {
    last: Option<(SkyLightInputs, laws::SkyTerms)>,
    frames_since: u32,
    redo: bool,
    /// The frames judged and the ones drawn, since the last log line.
    judged: u32,
    drawn: u32,
}

/// The judge states its share of drawn frames once every this many frames (the log, for a run that reads it).
const SKY_LIGHT_LOG_FRAMES: u32 = 1_200;

/// What the sky-light map is drawn from, in the render frame's axes (the eye at the origin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SkyLightInputs {
    pub realm: RealmId,
    /// The eye's up: its direction from the body's centre.
    pub up: DVec3,
    /// The eye's distance from the body's centre, metres.
    pub eye_r_m: f64,
    /// The sunlight's direction of travel.
    pub sun: DVec3,
    /// The sunlight's illuminance, lux, and its colour (linear).
    pub sun_lux: f64,
    pub sun_rgb: [f64; 3],
}

/// ★ HOW FAR AN INPUT MAY MOVE before the light it gives moves by [`SKY_LIGHT_STEP`], from the body's own air (first-order
/// bounds, each term of the air on its own falloff):
/// - THE HEIGHT: the air at the eye thins as `e^(−Δh/H)`, so the light scattered near the eye moves by `Δh/H` of itself;
///   the thinnest term (the smallest scale height `H`) sets the step: `Δh = step · H_min`.
/// - THE TURN of the sun or of the eye's up: the steepest change is the sunlight's own transmittance at the horizon,
///   `d ln T / dθ = Σ τ · dCh/dχ`, and Chapman's grazing slope there is `R / H` for a term of zenith depth `τ` and scale
///   height `H` around a body of radius `R`: `Δθ = step / Σ (τ · R / H)`.
///
/// **Example.** The home planet's air (molecules τ ≈ 0.25 in the blue over ~8.5 km, haze ~0.005 over ~1.2 km): the height
/// step ~2.4 m, the turn ~9 µrad (its 72-hour day turns the sun that far in ~0.4 s, so a still eye redraws the map about
/// every 23rd frame; a hull low at 8 km/s redraws it every frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SkyLightTolerance {
    pub height_m: f64,
    pub turn_rad: f64,
}

impl SkyLightTolerance {
    pub(crate) fn of(terms: &laws::SkyTerms) -> SkyLightTolerance {
        let shell_m = terms.top_radius_m - terms.bottom_radius_m;
        let mut h_min = f64::INFINITY;
        let mut slope = 0.0;
        for t in [
            Some(&terms.rayleigh),
            Some(&terms.mie),
            terms.ozone.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            // A layer (the ozone's tent) stands high over the eye: neither bound reads it.
            let laws::Falloff::Exponential { scale_share } = t.falloff else {
                continue;
            };
            let h_m = scale_share * shell_m;
            let per_m = (0..3)
                .map(|ch| t.scattering_per_m[ch] + t.absorption_per_m[ch])
                .fold(0.0, f64::max);
            let tau = per_m * h_m;
            h_min = h_min.min(h_m);
            slope += tau * terms.bottom_radius_m / h_m;
        }
        SkyLightTolerance {
            height_m: SKY_LIGHT_STEP * h_min,
            turn_rad: if slope > 0.0 {
                SKY_LIGHT_STEP / slope
            } else {
                0.0
            },
        }
    }
}

/// Whether the map's inputs moved past the tolerance since `last`.
pub(crate) fn sky_light_moved(
    last: &SkyLightInputs,
    now: &SkyLightInputs,
    tol: &SkyLightTolerance,
) -> bool {
    last.realm != now.realm
        || (now.eye_r_m - last.eye_r_m).abs() > tol.height_m
        || last.up.angle_between(now.up) > tol.turn_rad
        || last.sun.angle_between(now.sun) > tol.turn_rad
        || (now.sun_lux - last.sun_lux).abs() > SKY_LIGHT_STEP * last.sun_lux
        || (0..3)
            .any(|c| (now.sun_rgb[c] - last.sun_rgb[c]).abs() > SKY_LIGHT_STEP * last.sun_rgb[c])
}

/// THE SKY LIGHT'S JUDGE, after [`sync_sky`]: the map is drawn again when its body's air changed, an input moved past the
/// tolerance, or [`SKY_LIGHT_FALLBACK_FRAMES`] passed; with no air the engine draws no map and the judge says redo.
pub(crate) fn judge_sky_light(
    config: Res<SkyConfig>,
    terrain: Res<Terrain>,
    media: Res<SkyMedia>,
    suns: Query<(&Transform, &DirectionalLight)>,
    mut refresh: ResMut<SkyLightRefresh>,
) {
    let now = terrain.sky_realm.and_then(|realm| {
        let body = terrain.sky_bodies.iter().find(|b| b.realm == realm)?;
        let (terms, _) = media.by_realm.get(&realm)?;
        let (sun_at, light) = suns.get(terrain.sun?).ok()?;
        let inputs = SkyLightInputs {
            realm,
            up: (-body.centre).normalize_or_zero(),
            eye_r_m: body.centre.length(),
            sun: {
                let f = sun_at.forward();
                DVec3::new(f64::from(f.x), f64::from(f.y), f64::from(f.z))
            },
            sun_lux: f64::from(light.illuminance),
            sun_rgb: {
                let c = light.color.to_linear();
                [f64::from(c.red), f64::from(c.green), f64::from(c.blue)]
            },
        };
        Some((inputs, *terms))
    });
    refresh.frames_since = refresh.frames_since.saturating_add(1);
    let redo = config.env_refresh_always
        || refresh.frames_since >= SKY_LIGHT_FALLBACK_FRAMES
        || match (&refresh.last, &now) {
            (Some((last, last_terms)), Some((inputs, terms))) => {
                last_terms != terms || sky_light_moved(last, inputs, &SkyLightTolerance::of(terms))
            }
            _ => true,
        };
    refresh.redo = redo;
    if redo {
        refresh.frames_since = 0;
        refresh.last = now;
        refresh.drawn += 1;
    }
    refresh.judged += 1;
    if refresh.judged >= SKY_LIGHT_LOG_FRAMES {
        info!(
            drawn = refresh.drawn,
            judged = refresh.judged,
            "the sky light's map drawn on {} of {} frames",
            refresh.drawn,
            refresh.judged
        );
        refresh.judged = 0;
        refresh.drawn = 0;
    }
}

/// The judge's word into the render world, each frame.
fn extract_sky_light_refresh(
    mut commands: Commands,
    refresh: bevy::render::Extract<Option<Res<SkyLightRefresh>>>,
) {
    commands.insert_resource(bevy::pbr::generate::EnvironmentMapRefresh {
        redo: refresh.as_ref().is_none_or(|r| r.redo),
    });
}

/// The judge's resource and its word into the render world.
pub struct SkyLightRefreshPlugin;

impl Plugin for SkyLightRefreshPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SkyLightRefresh>();
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.add_systems(bevy::render::ExtractSchedule, extract_sky_light_refresh);
        }
    }
}

/// One medium asset per body, with the air it was built from. A realm's charter changes when its first
/// solve lands and it states its sea (the air then rests on the sea, ruling B25), so a medium whose air
/// differs from the body's air now is built again, and the camera takes the new air.
#[derive(Resource, Default)]
pub struct SkyMedia {
    by_realm: BTreeMap<RealmId, (laws::SkyTerms, Handle<ScatteringMedium>)>,
}

/// A body in the window with a charter, as `sync_terrain` lists it every frame: its centre in the
/// render frame (metres, the eye at the origin), its ladder's datum radius, its relief bound (the most
/// its surface falls under the datum) and its charter.
#[derive(Clone, Debug)]
pub(crate) struct SkyBody {
    pub realm: RealmId,
    pub centre: DVec3,
    pub radius_m: f64,
    pub relief_m: f64,
    pub charter: BodyCharter,
}

/// A law's RGB triple, narrowed to the engine's `f32`.
fn narrow(v: [f64; 3]) -> Vec3 {
    Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
}

/// The engine's air under its ground from the law's (the vendored "air under its ground"): a
/// narrowing to `f32` and nothing else.
fn below_of(b: &laws::Below) -> AtmosphereBelow {
    AtmosphereBelow {
        scattering: narrow(b.scattering_per_m),
        scale_height: b.scale_height_m as f32,
        extinction: narrow(b.extinction_per_m),
        floor_radius: b.floor_radius_m as f32,
    }
}

/// The engine's term from the law's term: a narrowing to `f32` and nothing else.
fn term_of(t: &laws::Term) -> ScatteringTerm {
    ScatteringTerm {
        absorption: narrow(t.absorption_per_m),
        scattering: narrow(t.scattering_per_m),
        falloff: match t.falloff {
            laws::Falloff::Exponential { scale_share } => Falloff::Exponential {
                scale: scale_share as f32,
            },
            laws::Falloff::Tent { center, width } => Falloff::Tent {
                center: center as f32,
                width: width as f32,
            },
        },
        phase: match t.phase {
            laws::Phase::Rayleigh => PhaseFunction::Rayleigh,
            laws::Phase::Mie { asymmetry } => PhaseFunction::Mie {
                asymmetry: asymmetry as f32,
            },
            laws::Phase::Isotropic => PhaseFunction::Isotropic,
        },
    }
}

/// A body's medium: its Rayleigh, its aerosol and (where the body is earth-like) its ozone, at
/// the engine's default table resolutions.
fn medium_of(terms: &laws::SkyTerms, realm: RealmId) -> ScatteringMedium {
    let defaults = ScatteringMedium::default();
    let mut list = vec![term_of(&terms.rayleigh), term_of(&terms.mie)];
    if let Some(ozone) = terms.ozone.as_ref() {
        list.push(term_of(ozone));
    }
    ScatteringMedium::new(defaults.falloff_resolution, defaults.phase_resolution, list)
        .with_label(format!("sky of {realm:?}"))
}

/// The pick (design §7): the body with air whose shell subtends the largest angle at the eye — or
/// the body the measurement knob holds, where it has air.
fn pick(bodies: &[SkyBody], hold: Option<u64>) -> Option<(&SkyBody, laws::SkyTerms)> {
    let airy: Vec<(&SkyBody, laws::SkyTerms)> = bodies
        .iter()
        .filter_map(|b| laws::sky_terms(&b.charter, b.radius_m, b.relief_m).map(|t| (b, t)))
        .collect();
    if let Some(seed) = hold
        && let Some(held) = airy.iter().find(|(b, _)| b.realm == RealmId::Planet(seed))
    {
        return Some(*held);
    }
    airy.into_iter().max_by(|(a, ta), (b, tb)| {
        laws::shell_angle(ta.top_radius_m, a.centre.length())
            .total_cmp(&laws::shell_angle(tb.top_radius_m, b.centre.length()))
    })
}

/// The picture's cameras with whatever air settings they hold.
type SkyCameras<'w, 's> =
    Query<'w, 's, (Entity, Option<&'static mut AtmosphereSettings>), With<super::FollowCam>>;

/// ★ THE ONE AIR ENTITY (the move to Bevy 0.20, UQ7 (a); retires the vendored first change): Bevy 0.20 places a planet's
/// air by an `Atmosphere` ENTITY's transform at the planet's centre, and picks for each camera the atmosphere whose origin
/// is NEAREST. The client keeps AT MOST ONE such entity — the body its own rule chose (the largest shell angle at the eye,
/// [`pick`]) — so the engine's choice and ours cannot disagree (R21).
#[derive(Component)]
pub(crate) struct SkyAir;

/// The one air entity, if it stands.
type SkyAirs<'w, 's> = Query<'w, 's, (Entity, &'static mut Transform), With<SkyAir>>;

/// THE SKY SYSTEM: after the terrain listed the bodies and placed the sun, put the chosen body's
/// air on the picture's camera (or take it off), move its centre with the eye, size the sun disc,
/// and state it all on the stamp.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources and queries
pub(crate) fn sync_sky(
    config: Res<SkyConfig>,
    mut terrain: ResMut<Terrain>,
    mut media: ResMut<SkyMedia>,
    mut assets: ResMut<Assets<ScatteringMedium>>,
    mut cams: SkyCameras,
    mut airs: SkyAirs,
    mut commands: Commands,
    render_measure: Res<crate::measure::RenderMeasure>,
) {
    if !config.enabled {
        return;
    }
    let chosen = pick(&terrain.sky_bodies, config.pick_hold).map(|(b, t)| (b.clone(), t));
    let Some((body, terms)) = chosen else {
        for (cam, settings) in &mut cams {
            if settings.is_some() {
                commands
                    .entity(cam)
                    .remove::<(AtmosphereSettings, AtmosphereEnvironmentMapLight)>();
            }
        }
        for (air, _) in &airs {
            commands.entity(air).despawn();
        }
        if let (Some(sun), Some(_)) = (terrain.sun, terrain.sun_disk.take()) {
            commands.entity(sun).remove::<SunDisk>();
        }
        return;
    };
    let bottom = terms.bottom_radius_m as f32;
    let planet_center = if config.flat {
        Vec3::new(0.0, -bottom, 0.0)
    } else {
        Vec3::new(
            body.centre.x as f32,
            body.centre.y as f32,
            body.centre.z as f32,
        )
    };
    let (medium, rebuilt) = match media.by_realm.get(&body.realm) {
        Some((held, handle)) if *held == terms => (handle.clone(), false),
        _ => {
            let handle = assets.add(medium_of(&terms, body.realm));
            media.by_realm.insert(body.realm, (terms, handle.clone()));
            (handle, true)
        }
    };
    let same_body = terrain.sky_realm == Some(body.realm) && !rebuilt;
    // ★ THE LOOKUP MODE'S REACH (design §6, S5): the engine's table of the air in front of the
    // ground covers a fixed distance (32 km by default) and repeats its last value beyond it, so
    // it is set PER FRAME to the drawn radius — the table reaches as far as the drawn ground. The
    // stamp states it; the measurement judges the mode.
    let lut_far_m = terrain.stamp.as_ref().map_or(
        AtmosphereSettings::default().aerial_view_lut_max_distance,
        |s| s.drawn_radius_m as f32,
    );
    // The air entity: the same body's moves its centre with the eye; another body's (or none yet) is made anew, scale one.
    let air_entity = airs.iter().next().map(|(e, _)| e);
    match (air_entity, same_body) {
        (Some(air), true) => {
            if let Ok((_, mut transform)) = airs.get_mut(air) {
                transform.translation = planet_center;
            }
        }
        _ => {
            for (air, _) in &airs {
                commands.entity(air).despawn();
            }
            commands.spawn((
                SkyAir,
                Atmosphere {
                    inner_radius: bottom,
                    outer_radius: terms.top_radius_m as f32,
                    ground_albedo: Vec3::splat(terms.ground_albedo as f32),
                    medium: medium.clone(),
                },
                below_of(&terms.below),
                Transform::from_translation(planet_center),
            ));
        }
    }
    for (cam, settings) in &mut cams {
        match settings {
            // The same body's air: only the table's reach moves with the eye (its centre moved above).
            Some(mut settings) if same_body => {
                settings.aerial_view_lut_max_distance = lut_far_m;
                // ★ BEING IN THE WATER (ruling B331's V3b): the eye's depth under its water, as the terrain read it.
                let water = terrain
                    .eye_water_depth_m
                    .filter(|_| vd_client::under_water::medium_on())
                    .map(|d| d as f32);
                if settings.water_depth_m != water {
                    settings.water_depth_m = water;
                }
            }
            _ => {
                commands.entity(cam).insert((
                    AtmosphereSettings {
                        rendering_method: if config.raymarched {
                            AtmosphereMode::Raymarched
                        } else {
                            AtmosphereMode::LookupTexture
                        },
                        aerial_view_lut_max_distance: lut_far_m,
                        // THE TEMPORAL PATH (T2): the points pass draws the sun's disc after the
                        // reconstruction, so the sky pass adds none (the vendored fifth change).
                        sun_disk_on_sky: !render_measure.temporal,
                        sky_max_samples: SKY_MARCH_STEPS,
                        ..default()
                    },
                    AtmosphereEnvironmentMapLight {
                        size: UVec2::splat(config.env_map_px),
                        ..default()
                    },
                ));
            }
        }
    }
    terrain.sky_realm = Some(body.realm);
    // The sun disc: the star's luminosity over THE EYE'S distance to it, on the sun the terrain
    // placed — never the picked body's insolation (S6's finding).
    let disk = terrain
        .sun_star
        .and_then(|(luma, distance_m)| laws::sun_disk_angle_rad(luma, distance_m))
        .map(|a| a as f32);
    if let Some(sun) = terrain.sun
        && disk != terrain.sun_disk
    {
        match disk {
            Some(angular_size) => {
                commands.entity(sun).insert(SunDisk {
                    angular_size,
                    intensity: 1.0,
                });
            }
            None => {
                commands.entity(sun).remove::<SunDisk>();
            }
        }
        terrain.sun_disk = disk;
    }
    let eye_r_m = body.centre.length();
    if let Some(stamp) = terrain.stamp.as_mut() {
        stamp.sky = Some(vd_devproto::state::DevSkyStamp {
            realm: format!("{:?}", body.realm),
            bottom_m: terms.bottom_radius_m,
            top_m: terms.top_radius_m,
            eye_r_m,
            raymarched: config.raymarched,
            lut_far_m: f64::from(lut_far_m),
            flat: config.flat,
            pick_held: config
                .pick_hold
                .is_some_and(|seed| body.realm == RealmId::Planet(seed)),
            sun_disk_deg: disk.map_or(0.0, |a| f64::from(a).to_degrees()),
            rayleigh_ratio: terms.rayleigh_550_per_m / laws::EARTH_RAYLEIGH_550_PER_M,
            ozone: terms.ozone.is_some(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::look::{CHARTER_FLAG_HAS_AIR, CHARTER_FLAG_HAS_SEA};

    /// A charter at Earth's own words (the laws' own test charter, `vd_client::sky`).
    fn earth_terms() -> laws::SkyTerms {
        let charter = BodyCharter {
            gravity_mm_s2: 9_810,
            bulk_density_kgm3: 5_514,
            escape_velocity_mps: 11_186,
            insolation_q12: 4096,
            t_eq_mk: 255_000,
            t_surface_mk: Some(288_000),
            bond_albedo_q12: 1_229,
            mu_q8: Some(7_414),
            scale_height_m: Some(8_434),
            p_surf_pa: Some(101_325),
            tau_vis_q12: Some(399),
            tau_ir_q12: Some(3_523),
            day_s: Some(86_164),
            obliquity_cos_q1024: Some(939),
            water_km3: Some(1_386_000_000),
            sea_offset_mm: Some(0),
            elastic_thickness_m: Some(35_000),
            ecc_q16: 1_094,
            year_s: 31_558_150,
            flags: CHARTER_FLAG_HAS_AIR | CHARTER_FLAG_HAS_SEA | 2,
            gm_m3_s2: 398_600_441_800_000,
        };
        laws::sky_terms(&charter, 6.371e6, 9_500.0).expect("an airy charter")
    }

    #[test]
    fn the_sky_lights_tolerance_reads_the_bodys_own_air() {
        let tol = SkyLightTolerance::of(&earth_terms());
        // The haze's ~1.2 km scale height sets the height step: half a level of it, a few metres.
        assert!(tol.height_m > 1.0, "{tol:?}");
        assert!(tol.height_m < 5.0, "{tol:?}");
        // The grazing slope of the sunlight's transmittance, a few hundred per radian: a turn of ~10 µrad.
        assert!(tol.turn_rad > 2e-6, "{tol:?}");
        assert!(tol.turn_rad < 2e-5, "{tol:?}");
    }

    #[test]
    fn the_map_is_drawn_again_only_when_an_input_moves_past_its_tolerance() {
        let tol = SkyLightTolerance {
            height_m: 2.0,
            turn_rad: 1e-5,
        };
        let still = SkyLightInputs {
            realm: RealmId::Planet(7),
            up: DVec3::Z,
            eye_r_m: 6.4e6,
            sun: DVec3::X,
            sun_lux: 100_000.0,
            sun_rgb: [1.0, 0.9, 0.8],
        };
        assert!(!sky_light_moved(&still, &still, &tol));
        let mut v = still;
        v.eye_r_m += 1.9;
        assert!(!sky_light_moved(&still, &v, &tol));
        v.eye_r_m += 0.2;
        assert!(sky_light_moved(&still, &v, &tol));
        let turn = |a: f64| DVec3::new(a.sin(), 0.0, a.cos());
        let mut v = still;
        v.up = turn(5e-6);
        assert!(!sky_light_moved(&still, &v, &tol));
        v.up = turn(2e-5);
        assert!(sky_light_moved(&still, &v, &tol));
        let mut v = still;
        v.sun = DVec3::new(1.0, 2e-5, 0.0).normalize();
        assert!(sky_light_moved(&still, &v, &tol));
        let mut v = still;
        v.sun_lux *= 1.001;
        assert!(!sky_light_moved(&still, &v, &tol));
        v.sun_lux = still.sun_lux * 1.01;
        assert!(sky_light_moved(&still, &v, &tol));
        let mut v = still;
        v.sun_rgb[2] *= 1.001;
        assert!(!sky_light_moved(&still, &v, &tol));
        v.sun_rgb[2] = still.sun_rgb[2] * 1.01;
        assert!(sky_light_moved(&still, &v, &tol));
        let mut v = still;
        v.realm = RealmId::Planet(8);
        assert!(sky_light_moved(&still, &v, &tol));
    }
}
