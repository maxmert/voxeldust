//! ★ OVERCAST'S LIGHTNING (rulings B405, B407; alanfischer/overcast's `overcast_weather.gd` `strike`, `_bolt`,
//! `shaders/bolt.gdshader`, MIT), ported whole with the laws as its inputs.
//!
//! **WHEN (law).** Strikes come round the eye as a Poisson process at the rain's own rate. Petersen & Rutledge 1998 (JGR 103,
//! D12) measured the rain yield, the rain's mass for each cloud-to-ground flash: about 10⁸ kg a flash over the mid-latitude
//! continents, 4·10⁸ kg over the tropical continents and 10¹⁰ kg over the tropical sea. Here the yield is blended in its
//! logarithm by the place's land share (the sea's at every latitude, the land's by its tropics), a NAMED Earth calibration.
//! The rate is the rain at the eye (`clouds_march.wesl`'s rain here, read back) over a disc of [`REACH_DEFAULT_M`], divided by that
//! yield. Overcast's own gaps (25–45 s in light rain, 4–10 s in a downpour) are its look and are not used. The bench's
//! `VD_LIGHTNING_EVERY_S` holds a mean gap for films.
//!
//! **WHERE AND WHAT (Overcast's).** A strike lands at a random place in the disc, at 0.2–1.1 of its reach (Overcast's). The
//! bolt runs from the ground into the cloud, its top 1.1–1.7 of the cloud's floor over the landing (Overcast's
//! `_BOLT_HEIGHT`), set off sideways by up to a quarter of it. The bolt is 16 segments, each point wandering off the one
//! before (jitter 0.6 of a segment, damped by 0.85), with one or two branches. It is struck twice: a stroke, then a fainter
//! return stroke 0.11 s later at 0.75 of it. Each stroke is drawn for 0.25 s, fading; its light dies by e^(−t/0.07 s), and the
//! flash ends at 0.6 s.
//!
//! **HOW BRIGHT (law, in place of Overcast's look).** A natural return stroke radiates about 870 J a metre of its channel
//! between 0.4 and 1.1 µm (Krider, Dawson & Uman 1968, JGR 73: about 1 % of the ~10⁵ J/m it dissipates; read as cited). That
//! is turned into light at sunlight's efficacy, 93 lm/W (a NAMED interim: no published efficacy of lightning's line spectrum).
//! MEASURED first (session 142): the 20 kJ a whole stroke of Quick & Krider's rocket-triggered lightning (small currents, a
//! lower segment) drew the bolt ~200× too faint to see against a day's cloud. The eye sums so brief a flash only over its critical
//! duration (Bloch's law; the rain's own `EYE_INTEGRATION_S`, 25 ms in daylight): a stroke is seen at its energy over that
//! time, at its start, then fades by Overcast's shape. MEASURED first (session 140): spread over Overcast's 0.25 s fade the
//! bolt drew ~40 cd/m², unseen against a day's cloud. The bolt's line takes the stroke's light over its length. The flash is
//! a point light in the cloud at 0.6 of the bolt's height (Overcast's flash point), with no shadow. At 2 km a 5 km bolt lights
//! the ground to about 300 lux for an instant: a flicker under a day's storm, the land lit as by day at night.
//!
//! **THE CHANNEL'S FINE TURNS (law).** Overcast's 16 points keep the bolt's course; between them the channel turns as Hill 1968
//! (JGR 73) measured on photographed strokes: a mean absolute turn of about 16° between adjacent short segments (17° in later
//! readings), its segments 5–100 m (Petrarca et al. 2017's reading of the data). Each of Overcast's segments is cut into
//! [`SUB`] steps of drawn lengths, each turned off the last by a normal draw of that mean, and the walk bridged so it ends on
//! Overcast's next point. MEASURED first (session 143): Overcast's 200 m segments read as a few straight strokes at 1–3 km.
//!
//! **THE SKY'S AND THE DROPS' FLASH (Overcast's `flash.gdshaderinc`, `_DROP_FLASH`; the light the stroke's).** Overcast lights
//! the sky toward the bolt and adds a glow, a third of it by day, and lifts the drops' light. Here the flash's own light does
//! it: THE CLOUD in its own march (ruling B411, `clouds_march.wesl`'s flash factor: at each lit sample the fluence a point
//! source makes in a scattering medium, ballistic and diffused by Fick's law past a transport length, seen as the radiance the
//! sample scatters — the glow follows the cloud's own density; the composite multiplies the stored factor by the frame's light);
//! THE RAIN by its single scattering along each ray (`rain_particles.wesl`'s `flash_fragment`, the drops' forward phase); THE
//! DROPS by its illuminance at the eye, `Φ/(4πd²)`, as they take the ground's (`fall_light`). By day the sky's own light hides
//! it; at night it lights the cloud. MEASURED first (session 149): the sphere of the storm's half depth drew a smooth disc and
//! the night frames white.
//!
//! **THE COARSE JOINTS (MEASURED, 2026-12-18).** Overcast's damped walk turns its segments by 31° on average (a simulation
//! of the walk), twice Hill's 16°: the bolt reads as a few long strokes because successive turns lean the same way (the walk
//! is damped), not because they are too small. Sharper joints would go against the law; left as Overcast's.
//!
//! Thunder waits for a sound system (registered).

use std::sync::Mutex;

use bevy::prelude::{Commands, Entity, Local, PointLight, Query, Res, Transform};
use vd_core::glam::DVec3;

/// The disc round the eye whose strikes are drawn, m (Overcast's area, here the reach a flash is seen in rain; a NAMED interim;
/// the bench's `VD_LIGHTNING_REACH_M` another).
const REACH_DEFAULT_M: f64 = 10_000.0;
static REACH: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| {
    std::env::var("VD_LIGHTNING_REACH_M").ok().and_then(|v| v.trim().parse().ok()).filter(|r: &f64| *r > 0.0).unwrap_or(REACH_DEFAULT_M)
});
/// ★ PETERSEN & RUTLEDGE 1998's RAIN YIELDS, kg of rain a cloud-to-ground flash: the mid-latitude continents, the tropical
/// continents, the tropical sea (NAMED Earth calibrations).
const YIELD_LAND_KG: f64 = 1.0e8;
const YIELD_TROPICAL_LAND_KG: f64 = 4.0e8;
const YIELD_SEA_KG: f64 = 1.0e10;
/// The tropics' edge for the land's yield, degrees of latitude (the yields' own tropical sites lie within it).
const TROPICS_DEG: f64 = 23.44;
/// ★ A RETURN STROKE'S LIGHT: its radiated energy between 0.4 and 1.1 µm a metre of channel, J/m (Krider, Dawson & Uman
/// 1968), and the efficacy it is seen at, lm/W (sunlight's, a NAMED interim).
const STROKE_RADIANT_J_M: f64 = 870.0;
const EFFICACY_LM_W: f64 = 93.0;
/// Overcast's bolt: segments, the top over the cloud's floor, the strokes (time, brightness), the light's decay and the flash's
/// length, s, a stroke's drawn fade, s, and the bolt's width, m.
const SEGMENTS: usize = 16;
const BOLT_HEIGHT: [f64; 2] = [1.1, 1.7];
const STROKES: [[f64; 2]; 2] = [[0.0, 1.0], [0.11, 0.75]];
const STROKE_DECAY_S: f64 = 0.07;
const FLASH_LENGTH_S: f64 = 0.6;
const STROKE_FADE_S: f64 = 0.25;
const BOLT_WIDTH_M: f64 = 2.2;
/// The bolts' lines drawn at once (the main channel and two branches).
pub(crate) const LINES: usize = 3;
/// ★ Hill 1968's fine turns: the steps each of Overcast's segments is cut into, and the mean absolute turn between steps,
/// radians (16°; a normal draw of σ = mean·√(π/2)).
const SUB: usize = 8;
const HILL_MEAN_TURN_RAD: f64 = 16.0 * std::f64::consts::PI / 180.0;
pub(crate) const POINTS: usize = SEGMENTS * SUB + 1;

/// The bench's held mean gap between strikes, s (`VD_LIGHTNING_EVERY_S`), and the switch (`VD_LIGHTNING=0` none).
static HELD_GAP_S: std::sync::LazyLock<Option<f64>> = std::sync::LazyLock::new(|| {
    std::env::var("VD_LIGHTNING_EVERY_S").ok().and_then(|v| v.trim().parse().ok()).filter(|g: &f64| *g > 0.0)
});
/// The bench's gain on the bolt's drawn light (`VD_LIGHTNING_GAIN`, one otherwise): a check that the bolt draws, never the look.
static GAIN: std::sync::LazyLock<f64> = std::sync::LazyLock::new(|| {
    std::env::var("VD_LIGHTNING_GAIN").ok().and_then(|v| v.trim().parse().ok()).filter(|g: &f64| *g > 0.0).unwrap_or(1.0)
});
static LIGHTNING_ON: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_LIGHTNING").map_or(true, |v| v.trim() != "0"));

/// ★ THE BOLTS THIS FRAME, for the rain's pass (`clouds.rs` fills `RainBox`'s bolt words from it): each line's points in this
/// frame's render space with its width (w, m), and its line intensity, cd a metre (nought: not drawn).
#[derive(Clone, Debug, Default)]
pub(crate) struct BoltsNow {
    pub(crate) points: Vec<[f32; 4]>,
    pub(crate) intensity: [f32; LINES],
    /// ★ THE FLASH (the sky's and the drops', Overcast's `flash.gdshaderinc` and `_DROP_FLASH`): its point in render space and
    /// its light, lm over the eye's time (nought: none); the cloud's diffusing radius round it, m (the storm's half depth;
    /// nought: no cloud); and its illuminance at the eye, lux.
    pub(crate) flash: [f32; 4],
    pub(crate) flash_radius_m: f32,
    pub(crate) flash_lux_eye: f32,
}

pub(crate) static BOLTS: Mutex<BoltsNow> = Mutex::new(BoltsNow {
    points: Vec::new(),
    intensity: [0.0; LINES],
    flash: [0.0; 4],
    flash_radius_m: 0.0,
    flash_lux_eye: 0.0,
});

/// ★ THE RAIN'S STRIKE RATE round the eye, a second: the rain over the disc over its yield (Petersen & Rutledge).
#[must_use]
pub(crate) fn strike_rate(rain_mm_h: f64, land: f64, lat_deg: f64) -> f64 {
    let tropical = (1.0 - (lat_deg.abs() - TROPICS_DEG + 5.0).clamp(0.0, 10.0) / 10.0).clamp(0.0, 1.0);
    let land_yield = (YIELD_LAND_KG.ln() + (YIELD_TROPICAL_LAND_KG.ln() - YIELD_LAND_KG.ln()) * tropical).exp();
    let y = (YIELD_SEA_KG.ln() + (land_yield.ln() - YIELD_SEA_KG.ln()) * land.clamp(0.0, 1.0)).exp();
    let kg_s = rain_mm_h.max(0.0) / 3600.0 * std::f64::consts::PI * *REACH * *REACH;
    kg_s / y
}

/// A small hash's uniform draw (the strike's own seed and a draw's index).
fn draw(seed: u64, k: u64) -> f64 {
    let mut x = seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// One strike: its lines (the body's frame), the flash's point and its start.
struct Strike {
    lines: Vec<(Vec<DVec3>, f64)>,
    flash_at: DVec3,
    started: std::time::Instant,
    length_m: f64,
}

#[derive(Default)]
pub(crate) struct LightningState {
    strike: Option<Strike>,
    /// The next strike's wait, s, and the rate it was drawn at (a rate moved by a fifth draws it again: the process keeps no
    /// memory).
    next_in_s: Option<(f64, f64)>,
    last: Option<std::time::Instant>,
    count: u64,
    light: Option<Entity>,
}

/// ★ Overcast's `_bolt`: a jagged line from `from` to `to`, each point wandering off the one before across the line (in the
/// plane square to `up`), the walk damped; the last point exact.
fn bolt(from: DVec3, to: DVec3, up: DVec3, seed: u64, k0: u64) -> Vec<DVec3> {
    let east = up.any_orthonormal_vector();
    let north = up.cross(east);
    let jitter = from.distance(to) / SEGMENTS as f64 * 0.6;
    let mut walk = DVec3::ZERO;
    (0..=SEGMENTS)
        .map(|i| {
            let t = i as f64 / SEGMENTS as f64;
            let p = from.lerp(to, t) + if i < SEGMENTS { walk } else { DVec3::ZERO };
            let k = k0 + 2 * i as u64;
            walk += east * (draw(seed, k) * 2.0 - 1.0) * jitter + north * (draw(seed, k + 1) * 2.0 - 1.0) * jitter;
            walk *= 0.85;
            p
        })
        .collect()
}

/// A standard normal draw (Box–Muller) from two uniform draws.
fn normal(seed: u64, k: u64) -> f64 {
    let u = draw(seed, k).max(1.0e-12);
    let v = draw(seed, k + 1);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// ★ THE CHANNEL'S FINE TURNS (Hill 1968): each of the coarse points' segments cut into [`SUB`] steps of drawn lengths, each
/// step turned off the one before by a normal draw of Hill's mean absolute turn about a drawn axis, the walk bridged (its end's
/// miss spread back along it by length) so it ends on the next coarse point.
fn tortuous(coarse: &[DVec3], seed: u64, k0: u64) -> Vec<DVec3> {
    let sigma = HILL_MEAN_TURN_RAD * (std::f64::consts::PI / 2.0).sqrt();
    let mut out = vec![coarse[0]];
    let mut k = k0;
    let mut dir = (coarse[1] - coarse[0]).normalize_or_zero();
    for w in coarse.windows(2) {
        let (a, b) = (w[0], w[1]);
        let span = a.distance(b);
        let lengths: Vec<f64> = (0..SUB).map(|i| 0.2 + draw(seed, k + i as u64)).collect();
        k += SUB as u64;
        let total: f64 = lengths.iter().sum();
        let mut walk = vec![a];
        let mut p = a;
        for (i, l) in lengths.iter().enumerate() {
            let turn = normal(seed, k + 2 * i as u64) * sigma;
            let axis = dir.any_orthonormal_vector();
            let spin = draw(seed, k + 2 * i as u64 + 1) * std::f64::consts::TAU;
            let axis = vd_core::glam::DQuat::from_axis_angle(dir, spin) * axis;
            // Turned off the last, and drawn back toward the coarse course so the walk keeps Overcast's shape.
            dir = (vd_core::glam::DQuat::from_axis_angle(axis, turn) * dir + (b - p).normalize_or_zero() * 0.35).normalize_or_zero();
            p += dir * span * l / total;
            walk.push(p);
        }
        k += 2 * SUB as u64;
        let miss = b - p;
        let mut along = 0.0;
        for (i, q) in walk.iter_mut().enumerate().skip(1) {
            along += lengths[i - 1] / total;
            *q += miss * along;
        }
        out.extend_from_slice(&walk[1..]);
    }
    out
}

/// ★ THE STRIKES ROUND THE EYE: the next strike's time from the law's rate, a strike's bolt and flash, its light each frame.
pub(crate) fn lightning(
    terrain: Res<crate::terrain::Terrain>,
    mut state: Local<LightningState>,
    mut commands: Commands,
    mut lights: Query<(&mut PointLight, &mut Transform)>,
) {
    let now = std::time::Instant::now();
    let dt = state.last.map_or(0.0, |l| now.duration_since(l).as_secs_f64()).min(1.0);
    state.last = Some(now);
    let light = *state.light.get_or_insert_with(|| {
        commands
            .spawn((
                PointLight { intensity: 0.0, range: (2.0 * *REACH) as f32, radius: 0.0, shadow_maps_enabled: false, ..Default::default() },
                Transform::default(),
            ))
            .id()
    });
    let mut bolts = BoltsNow::default();
    let placed = terrain.drawn_placements().find(|(realm, centre, facing)| {
        terrain.lane.body(*realm).is_some_and(|b| {
            (facing.inverse() * -*centre).length() - b.radius_m() < crate::try_trees::EYE_OVER_RADIUS_M
        })
    });
    let here = crate::snow_floor::here();
    if let (true, Some((realm, centre, facing)), Some(storm)) = (*LIGHTNING_ON, placed, here.storm) {
        let eye = facing.inverse() * -centre;
        let lat = (eye.z / eye.length()).asin().to_degrees();
        let rate = HELD_GAP_S.map_or_else(|| strike_rate(storm.rain_mm_h, storm.land, lat), |g| 1.0 / g);
        // The next strike's wait, drawn from the rate (a Poisson process); a new rate draws it again.
        if state.next_in_s.is_some_and(|(_, at)| (rate - at).abs() > 0.2 * at.max(1.0e-12)) {
            state.next_in_s = None;
        }
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let count = state.count;
        let (wait, _) = state.next_in_s.get_or_insert_with(|| {
            let u = draw(count ^ 0x5A17, salt).max(1.0e-9);
            (if rate > 0.0 { -u.ln() / rate } else { f64::INFINITY }, rate)
        });
        *wait -= dt;
        let due = *wait <= 0.0;
        if due && let (Some(body), Some(cache)) = (terrain.lane.body(realm), terrain.lane.artifact(realm)) {
            state.count += 1;
            state.next_in_s = None;
            let seed = state.count.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ (eye.x.to_bits() >> 7);
            let up = eye.normalize();
            let east = up.any_orthonormal_vector();
            let north = up.cross(east);
            let angle = draw(seed, 1) * std::f64::consts::TAU;
            let out = east * angle.cos() + north * angle.sin();
            let at = (eye + out * *REACH * (0.2 + 0.9 * draw(seed, 2))).normalize();
            let ground = vd_client::chunks::drawn_field_m(body, Some(&**cache), at.to_array(), 0).unwrap_or(body.radius_m());
            let landing = at * ground;
            // The cloud's floor over the landing (its height over the sea's level, the eye's own over it read alike).
            let sea = eye.length() - storm.eye_height_m;
            let cloud = (sea + storm.floor_m - ground).max(300.0);
            let top = landing
                + at * cloud * (BOLT_HEIGHT[0] + (BOLT_HEIGHT[1] - BOLT_HEIGHT[0]) * draw(seed, 3))
                + out * (draw(seed, 4) * 0.5 - 0.25) * cloud;
            let mut lines = vec![(tortuous(&bolt(landing, top, at, seed, 100), seed, 1000), 1.0)];
            let branches = 1 + usize::from(draw(seed, 5) > 0.5);
            for b in 0..branches {
                let k = 200 + 100 * b as u64;
                let from = landing.lerp(top, 0.35 + 0.4 * draw(seed, k));
                let side = out.cross(at) * (draw(seed, k + 1) * 2.0 - 1.0);
                let to = from + (side + out * 0.4 - at).normalize() * (0.15 + 0.2 * draw(seed, k + 2)) * cloud;
                lines.push((tortuous(&bolt(to, from, at, seed, k + 10), seed, 5000 + 1000 * b as u64), 0.5));
            }
            let length_m: f64 = lines
                .iter()
                .map(|(p, _)| p.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>())
                .sum();
            state.strike = Some(Strike { lines, flash_at: landing.lerp(top, 0.6), started: now, length_m });
            if std::env::var("VD_WEATHER_LOG").is_ok_and(|v| v.trim() == "1") {
                eprintln!(
                    "LIGHTNING strike {} at {:.0} m, cloud floor {:.0} m over the ground (top {:.0} m over the sea), rate {:.5}/s, \
                     rain {:.2} mm/h, land {:.2}",
                    state.count,
                    landing.distance(eye),
                    cloud,
                    storm.top_m,
                    rate,
                    storm.rain_mm_h,
                    storm.land
                );
            }
        }
        // The strike's light this frame.
        let mut flash = 0.0;
        if let Some(strike) = &state.strike {
            let t = now.duration_since(strike.started).as_secs_f64();
            if t >= FLASH_LENGTH_S.max(STROKES[1][0] + STROKE_FADE_S) {
                state.strike = None;
            } else {
                // The flash: each stroke's light dying away (Overcast's), the stroke's energy over its decay.
                let k = STROKES
                    .iter()
                    .filter(|s| t >= s[0])
                    .map(|s| s[1] * (-(t - s[0]) / STROKE_DECAY_S).exp())
                    .fold(0.0, f64::max);
                let seen_s = f64::from(crate::clouds::EYE_INTEGRATION_S);
                flash = if t < FLASH_LENGTH_S { k * STROKE_RADIANT_J_M * strike.length_m * EFFICACY_LM_W / seen_s } else { 0.0 };
                // The bolt: each stroke drawn fading over its life, its energy over the line's length and that life.
                let drawn = STROKES
                    .iter()
                    .filter(|s| t >= s[0] && t < s[0] + STROKE_FADE_S)
                    .map(|s| s[1] * (1.0 - (t - s[0]) / STROKE_FADE_S))
                    .fold(0.0, f64::max);
                let per_m = STROKE_RADIANT_J_M * EFFICACY_LM_W / seen_s / (4.0 * std::f64::consts::PI);
                for (i, (points, width)) in strike.lines.iter().enumerate().take(LINES) {
                    for p in points {
                        let r = (centre + facing * *p).as_vec3();
                        bolts.points.push([r.x, r.y, r.z, (BOLT_WIDTH_M * width) as f32]);
                    }
                    bolts.intensity[i] = (per_m * drawn * *GAIN) as f32;
                }
                let at = (centre + facing * strike.flash_at).as_vec3();
                if let Ok((mut l, mut tr)) = lights.get_mut(light) {
                    tr.translation = at;
                    l.intensity = flash as f32;
                }
                // ★ The sky's and the drops' flash (`rain_particles.wesl`'s `flash_fragment`, `fall_light`): its light, the
                // storm cloud's half depth it diffuses through, and its illuminance at the eye, `Φ / (4π·d²)`.
                let d = strike.flash_at.distance(eye).max(1.0);
                bolts.flash = [at.x, at.y, at.z, flash as f32];
                bolts.flash_radius_m = (0.5 * (storm.top_m - storm.floor_m)).max(0.0) as f32;
                bolts.flash_lux_eye = (flash / (4.0 * std::f64::consts::PI * d * d)) as f32;
            }
        }
        if flash <= 0.0
            && let Ok((mut l, _)) = lights.get_mut(light)
        {
            l.intensity = 0.0;
        }
    } else if let Ok((mut l, _)) = lights.get_mut(light) {
        l.intensity = 0.0;
    }
    *BOLTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = bolts;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_strikes_follow_the_rain_by_its_yield() {
        // 10 mm/h over mid-latitude land: 8.7·10⁵ kg/s over the disc, one strike every ~115 s.
        let r = strike_rate(10.0, 1.0, 45.0);
        assert!((1.0 / r - 114.6).abs() < 1.0, "{}", 1.0 / r);
        // Over the sea a hundred times rarer; in the tropics' land four times.
        assert!((strike_rate(10.0, 0.0, 45.0) * 100.0 - r).abs() < 1.0e-9);
        assert!((strike_rate(10.0, 1.0, 0.0) * 4.0 - r).abs() < 1.0e-9);
        assert_eq!(strike_rate(0.0, 1.0, 45.0), 0.0);
    }

    #[test]
    fn a_bolt_runs_from_its_foot_to_its_top_in_its_segments() {
        let (from, to) = (DVec3::new(0.0, 0.0, 6.0e6), DVec3::new(0.0, 0.0, 6.0e6 + 1500.0));
        let p = bolt(from, to, DVec3::Z, 7, 0);
        assert_eq!(p.len(), SEGMENTS + 1);
        let fine = tortuous(&p, 7, 100);
        assert_eq!(fine.len(), POINTS);
        // Every coarse point kept: the fine walk ends each segment on Overcast's next point.
        for (i, q) in p.iter().enumerate() {
            assert!(fine[i * SUB].distance(*q) < 1.0e-6, "{i}");
        }
        // Hill's turns: the mean absolute turn between fine steps of the order of his 16°.
        let turns: Vec<f64> = fine
            .windows(3)
            .map(|w| (w[1] - w[0]).normalize().angle_between((w[2] - w[1]).normalize()).to_degrees())
            .collect();
        let mean = turns.iter().sum::<f64>() / turns.len() as f64;
        assert!(mean > 8.0 && mean < 40.0, "{mean}");
        assert_eq!(p[0], from);
        assert_eq!(p[SEGMENTS], to);
        assert!(p.iter().all(|q| (q.x * q.x + q.y * q.y).sqrt() < 600.0));
    }
}
