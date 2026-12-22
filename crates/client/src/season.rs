//! ★ THE CLIMATE RECORD AT A SEASON (rulings B155–B157): the record carries each of the chain's seasons' cover and wind per
//! climate cell; a reader at the sky's own season (the angle `λ` along the year, nought at the north's spring equinox, read off
//! the drawn sky by the almanac's law in `vd-client-render`) takes each cell between the two seasons whose centres stand round
//! it, linearly, in steps of 1/256 of a season. One rule for the clouds' cover and wind and (ruling B157) the waves' wind.

use vd_core::glam::DVec3;
use vd_core::pose::RealmId;

/// ★ THE SEASON'S STEPS (ruling B155): a season's cover is drawn again each 1/256 of a season (about two hours of the home
/// planet's year) — the blend between two seasons changes by under half a percent of the cover between two draws.
pub const SEASON_STEPS: f64 = 256.0;

/// The season `season` (the angle `λ`, radians) on a record of `seasons` even seasons (season 0 starting at the north's
/// spring equinox, the chain's own): its place among the seasons' centres, in their steps.
#[must_use]
pub fn season_step(season: f64, seasons: u32) -> i64 {
    let place = (season / std::f64::consts::TAU).rem_euclid(1.0) * f64::from(seasons) - 0.5;
    (place * SEASON_STEPS).floor() as i64
}

/// The two seasons whose centres stand round a season's step on a record of `seasons`, and the later one's weight.
#[must_use]
pub fn season_pair(step: i64, seasons: usize) -> (usize, usize, f32) {
    let place = step as f64 / SEASON_STEPS;
    let first = place.floor() as i64;
    (
        first.rem_euclid(seasons as i64) as usize,
        (first + 1).rem_euclid(seasons as i64) as usize,
        (place - first as f64) as f32,
    )
}

/// ★ THE COVER AT A SEASON'S STEP (ruling B155): each cell's cover between the two seasons whose centres stand round the step,
/// linearly (the record's seasons in the chain's order through the year), nought to one.
#[must_use]
pub fn season_cover(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<f32>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0 || record.cover.len() != seasons * n {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    Some(
        (0..n)
            .map(|c| {
                (f32::from(record.cover[a * n + c]) * (1.0 - w)
                    + f32::from(record.cover[b * n + c]) * w)
                    / 255.0
            })
            .collect(),
    )
}

/// ★ THE CLOUDS' BASE AT A SEASON'S STEP (ruling B161): each cell's condensation level over its ground between the two seasons
/// round the step, metres; `None` for a record without the seasons' bases.
#[must_use]
pub fn season_base(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<f64>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0 || record.season_base_m.len() != seasons * n {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    Some(
        (0..n)
            .map(|c| {
                f64::from(record.season_base_m[a * n + c]) * (1.0 - w)
                    + f64::from(record.season_base_m[b * n + c]) * w
            })
            .collect(),
    )
}

/// ★ THE CLOUDS' ADIABATIC FRACTION AT A SEASON'S STEP (ruling B420): each cell's share of the adiabatic water its clouds keep
/// (nought to one) between the two seasons round the step; `None` for a record without it.
#[must_use]
pub fn season_adiabatic(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<f64>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0 || record.season_adiabatic.len() != seasons * n {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    Some(
        (0..n)
            .map(|c| {
                (f64::from(record.season_adiabatic[a * n + c]) * (1.0 - w)
                    + f64::from(record.season_adiabatic[b * n + c]) * w)
                    / 255.0
            })
            .collect(),
    )
}

/// ★ THE CLOUDS' CAPPED SHARE AT A SEASON'S STEP (the thickness law's bench `VD_CLOUDS_FORM=1`, ruling B418): one where a
/// cell's clouds are Lilly's capped layer under its inversion, nought where its parcels lift freely — read off the record's own
/// columns (a tops' spread of nought with the water adiabatic whole, which only the capped branch of `cloud_heights` writes),
/// season by season, then between the two seasons round the step, so a cell changing regime fades across the step's
/// seasons; `None` for a record without the seasons' columns and fractions.
#[must_use]
pub fn season_capped(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<f64>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0
        || record.season_top_spread_m.len() != seasons * n
        || record.season_adiabatic.len() != seasons * n
    {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    let capped = |s: usize, c: usize| {
        if record.season_top_spread_m[s * n + c] == 0 && record.season_adiabatic[s * n + c] == u8::MAX {
            1.0
        } else {
            0.0
        }
    };
    Some((0..n).map(|c| capped(a, c) * (1.0 - w) + capped(b, c) * w).collect())
}

/// ★ THE CLOUDS' COLUMN AT A SEASON'S STEP (ruling B162): each cell's bases' spread, clouds' depth over their condensation
/// level and tops' spread between the two seasons round the step, metres; `None` for a record without the seasons' columns.
#[must_use]
pub fn season_column(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<[f64; 3]>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    let held = |column: &[u16]| column.len() == seasons * n;
    if seasons == 0
        || !held(&record.season_spread_m)
        || !held(&record.season_depth_m)
        || !held(&record.season_top_spread_m)
    {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    let at = |column: &[u16], c: usize| {
        f64::from(column[a * n + c]) * (1.0 - w) + f64::from(column[b * n + c]) * w
    };
    Some(
        (0..n)
            .map(|c| {
                [
                    at(&record.season_spread_m, c),
                    at(&record.season_depth_m, c),
                    at(&record.season_top_spread_m, c),
                ]
            })
            .collect(),
    )
}

/// ★ THE WIND AT A SEASON'S STEP (ruling B156): each cell's wind east and north between the two seasons round the step,
/// m/s; `None` for a record without the seasons' winds.
#[must_use]
pub fn season_wind(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<(f64, f64)>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0
        || record.season_east_cms.len() != seasons * n
        || record.season_north_cms.len() != seasons * n
    {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    let at = |column: &[i16], c: usize| {
        (f64::from(column[a * n + c]) * (1.0 - w) + f64::from(column[b * n + c]) * w) / 100.0
    };
    Some(
        (0..n)
            .map(|c| {
                (
                    at(&record.season_east_cms, c),
                    at(&record.season_north_cms, c),
                )
            })
            .collect(),
    )
}

/// ★ THE SURFACE AIR AT A SEASON'S STEP (WP4, the weather design §18: the rain's phase): each cell's surface air at the sea's
/// level between the two seasons round the step, kelvin (the record's whole kelvin over its base); `None` for a record without
/// the seasons' air.
#[must_use]
pub fn season_air(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<f64>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0 || record.season_t_k.len() != seasons * n {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    let base = vd_terrain::sea_wind::SEASON_T_BASE_K as f64;
    Some(
        (0..n)
            .map(|c| {
                base + f64::from(record.season_t_k[a * n + c]) * (1.0 - w)
                    + f64::from(record.season_t_k[b * n + c]) * w
            })
            .collect(),
    )
}

/// ★ THE SUNLIGHT AT THE SURFACE AT A SEASON'S STEP (WP5 W5.2: the wet ground's drying): each cell's season sunlight reaching
/// the surface between the two seasons round the step, W/m²; `None` for a record without it.
#[must_use]
pub fn season_sun(record: &vd_terrain::sea_wind::SeaWind, step: i64) -> Option<Vec<f64>> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0 || record.season_sun_w_m2.len() != seasons * n {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    Some(
        (0..n)
            .map(|c| {
                f64::from(record.season_sun_w_m2[a * n + c]) * (1.0 - w)
                    + f64::from(record.season_sun_w_m2[b * n + c]) * w
            })
            .collect(),
    )
}

/// ★ THE ORBIT'S PROBE (ruling B155): the body's motion round its star is read across at least this many seconds of the
/// universe's clock (tens of kilometres on the home planet's orbit, far past the placements' f64 rounding).
pub const SEASON_PROBE_S: f64 = 1.0;

/// ★ THE SEASON'S ANGLE (ruling B155; the almanac's `λ`, `sin δ = sin ε·sin λ`, nought at the north's spring equinox): the sun's
/// angle along the orbit from the node where it crosses the body's equator going north — `at` the body from its star, `pole`
/// its north and `normal` its orbit's normal, all in one set of axes that does not turn. No sign to guess near a solstice:
/// the declination's own rate vanishes there, the orbit's motion never. `None` for an untilted body.
#[must_use]
pub fn season_angle(at: DVec3, pole: DVec3, normal: DVec3) -> Option<f64> {
    let node = pole.cross(normal);
    if node.length_squared() < 1.0e-12 {
        return None;
    }
    let node = node.normalize();
    let quarter = normal.cross(node);
    let sun = -at.normalize();
    Some(sun.dot(quarter).atan2(sun.dot(node)))
}

/// ★ ONE FRAME'S SKY for the season's reader: the body the sky is over, its place from its star system's origin and its pole
/// (both in the system's own axes, which do not turn), and the universe's second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeasonSky {
    pub body: RealmId,
    pub at: DVec3,
    pub pole: DVec3,
    pub universe_s: f64,
}

/// ★ THE SEASON READ OFF THE DRAWN SKY (ruling B155; one reading for the clouds and, ruling B157, the waves): each frame the
/// sky body's place from its star system's origin and its pole (in the system's own axes, which do not turn), the orbit's
/// normal off that place's motion over [`SEASON_PROBE_S`], then the season's angle.
///
/// ★ HELD THROUGH A GAP (2026-12-22): a frame whose window lacks the star's or the body's row reads nothing (its server stood
/// still for some seconds), and the last season stands while the orbit, at the rate this reader measured, cannot have carried
/// it one of the record's steps ([`season_step`]); past that the reader forgets all and says none. Without the hold one lost row
/// drew every cloud again from the year's mean cover, and again from the season's a moment later. Another body's sky starts the
/// reader anew.
///
/// **Example.** The home planet's server stands still for 12 s while a pilot watches the sea of clouds: the season moves one
/// step in some two hours, so her clouds stay as they are.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeasonReader {
    /// The body whose sky this reader reads.
    body: Option<RealmId>,
    /// The universe's second and the body's place at the probe's last reading.
    probe: Option<(f64, DVec3)>,
    /// The orbit's normal last read (unit), and the rate the body goes round its star, radians a second.
    normal: Option<(DVec3, f64)>,
    /// The client's own second and the season of the last reading.
    last: Option<(f64, f64)>,
}

impl SeasonReader {
    /// The season this frame: `sky` the frame's sky (`None`: no body, no system or no clock in this frame's window), `now_s`
    /// the client's own second, `seasons` the record's seasons (the step the hold may not pass).
    pub fn read(&mut self, sky: Option<SeasonSky>, now_s: f64, seasons: u32) -> Option<f64> {
        let Some(sky) = sky else {
            return self.held(now_s, seasons);
        };
        if self.body != Some(sky.body) {
            *self = SeasonReader {
                body: Some(sky.body),
                ..SeasonReader::default()
            };
        }
        match self.probe {
            Some((then, before)) if sky.universe_s - then >= SEASON_PROBE_S => {
                let turned = before.cross(sky.at);
                if turned.length_squared() > 0.0 {
                    let radians = (turned.length() / (before.length() * sky.at.length()))
                        .min(1.0)
                        .asin();
                    self.normal = Some((turned.normalize(), radians / (sky.universe_s - then)));
                }
                self.probe = Some((sky.universe_s, sky.at));
            }
            Some((then, _)) if sky.universe_s >= then => {}
            _ => self.probe = Some((sky.universe_s, sky.at)),
        }
        let season = self
            .normal
            .and_then(|(normal, _)| season_angle(sky.at, sky.pole, normal));
        self.last = season.map(|season| (now_s, season));
        season
    }

    /// The last season while the orbit cannot have moved it one step of a record of `seasons` seasons; past that, nothing.
    fn held(&mut self, now_s: f64, seasons: u32) -> Option<f64> {
        let step = std::f64::consts::TAU / (SEASON_STEPS * f64::from(seasons));
        let held = self
            .normal
            .zip(self.last)
            .filter(|((_, rate), (at_s, _))| (now_s - at_s) * rate < step)
            .map(|(_, (_, season))| season);
        if held.is_none() {
            *self = SeasonReader::default();
        }
        held
    }
}

/// ★ ONE CELL'S WIND AT A SEASON'S STEP (ruling B157, the waves' reader): east and north, m/s, between the two seasons round
/// the step; `None` for a record without the seasons' winds or a cell past it.
#[must_use]
pub fn season_cell_wind(
    record: &vd_terrain::sea_wind::SeaWind,
    cell: usize,
    step: i64,
) -> Option<(f64, f64)> {
    let n = record.east_cms.len();
    let seasons = record.seasons as usize;
    if seasons == 0
        || cell >= n
        || record.season_east_cms.len() != seasons * n
        || record.season_north_cms.len() != seasons * n
    {
        return None;
    }
    let (a, b, w) = season_pair(step, seasons);
    let w = f64::from(w);
    let at = |column: &[i16]| {
        (f64::from(column[a * n + cell]) * (1.0 - w) + f64::from(column[b * n + cell]) * w) / 100.0
    };
    Some((at(&record.season_east_cms), at(&record.season_north_cms)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ A SEASON'S STEP draws its own season at its centre and the two seasons' mean at the equinox between the last and
    /// the first.
    #[test]
    fn a_season_draws_its_own_cover() {
        let record = vd_terrain::sea_wind::SeaWind {
            rows: 1,
            east_cms: vec![0, 0],
            north_cms: vec![0, 0],
            speed_cms: vec![0, 0],
            seasons: 4,
            cover: vec![0, 255, 51, 102, 102, 51, 204, 0],
            season_east_cms: vec![100, -100, 200, -200, 300, -300, 400, -400],
            season_north_cms: vec![0, 10, 0, 20, 0, 30, 0, 40],
            synoptic_m: 0,
            season_base_m: vec![400, 1_600, 500, 1_800, 600, 2_000, 700, 2_200],
            season_spread_m: vec![40, 120, 50, 130, 60, 140, 70, 150],
            season_depth_m: vec![200, 2_000, 300, 2_200, 400, 2_400, 500, 2_600],
            season_top_spread_m: vec![0, 900, 0, 1_000, 0, 1_100, 0, 1_200],
            season_t_k: Vec::new(),
            season_sun_w_m2: Vec::new(),
            rh: Vec::new(),
            season_rain_share: Vec::new(),
            season_pet_share: Vec::new(),
            season_adiabatic: vec![255, 0, 255, 51, 204, 102, 255, 0],
        };
        let centre_of_second = std::f64::consts::TAU * 1.5 / 4.0;
        let step = season_step(centre_of_second, 4);
        assert_eq!(step, 256);
        let cover = season_cover(&record, step).expect("seasons held");
        assert!(
            (cover[0] - 51.0 / 255.0).abs() < 1.0e-6 && (cover[1] - 102.0 / 255.0).abs() < 1.0e-6
        );
        let wind = season_wind(&record, step).expect("winds held");
        assert_eq!(wind, vec![(2.0, 0.0), (-2.0, 0.2)]);
        let equinox = season_cover(&record, season_step(0.0, 4)).expect("seasons held");
        let equinox_wind = season_wind(&record, season_step(0.0, 4)).expect("winds held");
        assert_eq!(equinox_wind, vec![(2.5, 0.0), (-2.5, 0.25)]);
        // ★ The clouds' base (ruling B161): the second season's own at its centre, the last and the first's mean between.
        assert_eq!(season_base(&record, step), Some(vec![500.0, 1_800.0]));
        assert_eq!(
            season_base(&record, season_step(0.0, 4)),
            Some(vec![550.0, 1_900.0])
        );
        // ★ The clouds' column (ruling B162): the second season's own at its centre.
        assert_eq!(
            season_column(&record, step),
            Some(vec![[50.0, 300.0, 0.0], [130.0, 2_200.0, 1_000.0]])
        );
        assert!((equinox[0] - (204.0 + 0.0) / 2.0 / 255.0).abs() < 1.0e-6);
        assert!((equinox[1] - (0.0 + 255.0) / 2.0 / 255.0).abs() < 1.0e-6);
        // ★ The clouds' adiabatic fraction (ruling B420) and the capped share (ruling B418): the first cell's clouds are capped
        // (no spread of the tops, the water whole) in every season but the third, so half way from the second season to the
        // third half of them are; the second cell's never are.
        let half_way = season_step(std::f64::consts::TAU / 2.0, 4);
        assert_eq!(season_adiabatic(&record, step), Some(vec![1.0, 0.2]));
        assert_eq!(season_adiabatic(&record, half_way), Some(vec![0.9, 0.3]));
        assert_eq!(season_capped(&record, step), Some(vec![1.0, 0.0]));
        assert_eq!(season_capped(&record, half_way), Some(vec![0.5, 0.0]));
        let no_fraction = vd_terrain::sea_wind::SeaWind {
            season_adiabatic: Vec::new(),
            ..record
        };
        assert_eq!(season_adiabatic(&no_fraction, step), None);
        assert_eq!(season_capped(&no_fraction, step), None);
    }

    /// ★ THE SEASON'S ANGLE agrees with the almanac's law round a whole orbit: a body orbiting in the XY plane with its pole
    /// tilted 55° — at every place `sin δ = sin ε·sin λ`, and λ grows as the body goes round; none for an untilted body.
    #[test]
    fn the_season_follows_the_orbit() {
        let normal = DVec3::Z;
        let pole = vd_core::glam::DQuat::from_axis_angle(DVec3::Y, 55f64.to_radians()) * DVec3::Z;
        let tilt = pole.angle_between(normal);
        let mut last: Option<f64> = None;
        for k in 0..64 {
            let a = f64::from(k) / 64.0 * std::f64::consts::TAU;
            let at = DVec3::new(a.cos(), a.sin(), 0.0) * 1.5e11;
            let l = season_angle(at, pole, normal).expect("tilted");
            let sin_dec = (-at.normalize()).dot(pole);
            assert!(
                (sin_dec - tilt.sin() * l.sin()).abs() < 1.0e-9,
                "{k}: δ against λ"
            );
            if let Some(prev) = last {
                let step = (l - prev).rem_euclid(std::f64::consts::TAU);
                assert!(step > 0.0 && step < 0.2, "{k}: λ moves on with the orbit");
            }
            last = Some(l);
        }
        assert!(season_angle(DVec3::X, DVec3::Z, DVec3::Z).is_none());
    }

    /// ★ THE READER waits a probe's span for the orbit's normal, then reads the season every frame; a lost sky keeps the last
    /// season while the orbit cannot have moved it one step (the body here goes round a millionth of a radian a second: a step
    /// of four seasons takes 6 136 s), and forgets it past that; another body's sky starts the reader anew.
    #[test]
    fn the_reader_reads_the_orbit_off_the_motion() {
        let pole = vd_core::glam::DQuat::from_axis_angle(DVec3::Y, 55f64.to_radians()) * DVec3::Z;
        let sky = |body: u64, s: f64| {
            let a = s * 1.0e-6;
            Some(SeasonSky {
                body: RealmId::Planet(body),
                at: DVec3::new(a.cos(), a.sin(), 0.0) * 1.5e11,
                pole,
                universe_s: s,
            })
        };
        let place = |s: f64| sky(7, s).expect("a sky").at;
        let mut reader = SeasonReader::default();
        assert_eq!(reader.read(sky(7, 0.0), 100.0, 4), None);
        assert_eq!(reader.read(None, 100.2, 4), None, "nothing read yet");
        assert_eq!(reader.read(sky(7, 0.0), 100.3, 4), None);
        assert_eq!(reader.read(sky(7, 0.5), 100.5, 4), None);
        let season = reader.read(sky(7, 1.0), 101.0, 4).expect("the normal read");
        assert_eq!(Some(season), season_angle(place(1.0), pole, DVec3::Z));
        // The sky gone: the last season stands, on this same reading, until a step's time has passed.
        assert_eq!(reader.read(None, 113.0, 4), Some(season));
        assert_eq!(reader.read(None, 101.0 + 6_100.0, 4), Some(season));
        // The sky back: read again at once, on the normal held; a body that stood still for a probe's span states no new one.
        assert_eq!(reader.read(sky(7, 1.0), 6_202.0, 4), Some(season));
        let stood = sky(7, 1.0).map(|s| SeasonSky {
            universe_s: 1.0 + SEASON_PROBE_S,
            ..s
        });
        assert_eq!(reader.read(stood, 6_202.5, 4), Some(season));
        assert!(reader.read(sky(7, 3.0), 6_203.0, 4) > Some(season));
        // A clock that runs back starts the probe again, the normal kept.
        assert!(reader.read(sky(7, 0.2), 6_204.0, 4).is_some());
        // Another body: nothing of the first one's season.
        assert_eq!(reader.read(sky(8, 0.3), 6_205.0, 4), None);
        assert!(reader.read(sky(8, 1.3), 6_206.0, 4).is_some());
        // Past a step's time the hold ends, and the reader is as new.
        assert_eq!(reader.read(None, 6_206.0 + 6_200.0, 4), None);
        assert_eq!(reader, SeasonReader::default());
    }

    /// ★ ONE CELL'S WIND agrees with the whole record's, and a record without the seasons' winds has none.
    #[test]
    fn one_cell_reads_the_seasons_wind() {
        let record = vd_terrain::sea_wind::SeaWind {
            rows: 1,
            east_cms: vec![0, 0],
            north_cms: vec![0, 0],
            speed_cms: vec![0, 0],
            seasons: 4,
            cover: vec![0; 8],
            season_east_cms: vec![100, -100, 200, -200, 300, -300, 400, -400],
            season_north_cms: vec![0, 10, 0, 20, 0, 30, 0, 40],
            synoptic_m: 0,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: Vec::new(),
            season_sun_w_m2: Vec::new(),
            rh: Vec::new(),
            season_rain_share: Vec::new(),
            season_pet_share: Vec::new(),
            season_adiabatic: Vec::new(),
        };
        let step = season_step(0.0, 4);
        let all = season_wind(&record, step).expect("winds held");
        assert_eq!(season_cell_wind(&record, 1, step), Some(all[1]));
        assert_eq!(season_cell_wind(&record, 2, step), None);
        assert_eq!(season_capped(&record, step), None);
        let bare = vd_terrain::sea_wind::SeaWind {
            seasons: 0,
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            ..record
        };
        assert_eq!(season_cell_wind(&bare, 0, step), None);
        assert_eq!(season_wind(&bare, step), None);
        assert_eq!(season_cover(&bare, step), None);
        assert_eq!(season_base(&bare, step), None);
        assert_eq!(season_column(&bare, step), None);
        assert_eq!(season_adiabatic(&bare, step), None);
        assert_eq!(season_capped(&bare, step), None);
    }
}
