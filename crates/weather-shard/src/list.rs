//! ★ THE STORM LIST, A CLOSED FORM OF (THE EPOCH, THE TICK) (the weather design §3.3 WM3, §3.6, §17; rulings B147, B148):
//! the storm systems alive on a body at an instant, from its laws and a secret epoch — so a body that sleeps, or a shard
//! that restarts, comes back to the same storms, and nobody predicts them from the world's seed.
//!
//! - **Births.** Each hemisphere's waves are born at the rate its belts' laws give — round each belt `m = 2π·a·cos φ / λ`
//!   waves alive on average at its fastest row (the Poisson mean, WL16), so `m / L̄` born a second for the belt's mean life
//!   `L̄` — in buckets of one weather step: a bucket's count is a Poisson draw from a counter hash of (the epoch, the
//!   hemisphere, the bucket), and each birth's moment, belt, row and longitude from the same hash (the longitude uniform,
//!   by the belt's symmetry). ★ ACROSS THE BELT (the census picture, 2026-10-27: every storm on one line of latitude): a
//!   birth's row is drawn across the belt's rows by each row's own net growth `σ − 1/τ_E`, and lives that row's life.
//! - **A wave is a low and a high** (the Eady mode's own surface pressure, a sinusoid along the belt — WL13): each birth is
//!   one low and one high half its wavelength east of it, the two sharing one life, so the same mean of each and never a
//!   high born on top of a low (the census picture: independent draws overlapped them).
//! - **The season a birth reads** is the season of ITS bucket: the almanac's angle now, carried back along the year at the
//!   almanac's own rate, in one of [`SEASON_QUANTA`] quanta of the year. A storm is FIXED AT ITS BIRTH — its belt, its life,
//!   its season's place along the year — so a season that moves on, or a belt that closes, never takes a living storm away or
//!   adds one in its middle age: no storm pops.
//! - **The life** (WL18): growth at the Eady rate `σ` for [`GROWTH_EFOLDS`] e-folds, then decay at the Ekman spin-down `τ_E`
//!   for [`DECAY_SHARE`] of it; the strength rises from nought and falls back to nought at a finite age.
//! - **The track** (WL17): from its belt's core it moves with the steering layer's wind — the mean wind of the lower half of
//!   the air's mass (the surface wind plus the thermal wind at that layer's mean height) — on the sphere, [`TRACK_STEP_S`] at
//!   a time, the season along its own track; so its track is a function of its birth alone, walked once and kept.
//! - **The strength** (WL27): its wind the [`WIND_SHARE`] of the shear velocity times its strength, its central pressure by
//!   the gradient balance at its deformation radius (a high's wind inside the anticyclone's own limit `f·R/2`).
//! - **An edited storm** (the owner's question of 2026-10-27, the design §17 W2.2) is one more birth given from outside the
//!   formula — its id, its kind, its moment, its place — that lives and drifts by the same laws.
//! - **A restart** walks the same buckets with the same hash: the same births; a birth's quantum is read off the almanac's
//!   rate carried back, so only a bucket within the orbit's eccentricity's error of a quantum's edge can read the next
//!   quantum (its rate a 1 024th of the year apart — a different draw in about one bucket in ten million).
//!
//! **Example.** Earth's words on an all-sea world: about four lows and four highs round each hemisphere's belt, each living
//! three to four days, born near 60° and drifting east with the westerlies at about 12 m/s.

use std::collections::{BTreeMap, BTreeSet};

use crate::laws::Air;
use crate::season::{SeasonAir, belts, season_air};
use glam::DVec3;
use vd_core::rng::{SplitMix64, child_seed};
use vd_terrain::sea_wind::SeasonRows;

/// ★ THE GROWTH'S E-FOLDS, genesis to peak — a NAMED Earth calibration (the design §17.2): 1.76 = 51 h ÷ 29 h, Cornér,
/// Bouvier & Sinclair 2026's median genesis-to-peak time over the laws' own Earth growth. The law owed: a finite-amplitude
/// growth law.
pub const GROWTH_EFOLDS: f64 = 1.76;

/// ★ THE DECAY'S SHARE OF THE SPIN-DOWN, peak to death — a NAMED Earth calibration (§17.2): 0.165 = 1.3 d ÷ 7.9 d, Laurila et
/// al. 2021's median cold-season life less the time to the peak, over the laws' own Earth spin-down at 45°. The law owed: a
/// decay law of a mature storm.
pub const DECAY_SHARE: f64 = 0.165;

/// ★ THE WIND SHARE OF THE SHEAR VELOCITY — a NAMED Earth calibration (§17.2): 1.12 = 30.2 m/s ÷ 27 m/s, Cornér et al.
/// 2025's average ERA5 storm's 850 hPa wind over the laws' own shear velocity at the Earth-words aquaplanet's core. The law
/// owed: an eddy energy law.
pub const WIND_SHARE: f64 = 1.12;

/// ★ THE SEASON'S QUANTA A YEAR for births: a birth reads the belts of its bucket's quantum of the year (a third of a day on
/// the home planet's 402-day year, the chain's 16 seasons blended between — a step in the birth rate of a part in a
/// thousand, never a step in a living storm).
pub const SEASON_QUANTA: i64 = 1_024;

/// ★ THE TRACK'S STEP, seconds: a storm's centre moves along its steering wind an hour at a time (the part of an hour since
/// by the wind of the hour it is in), so its track is a function of its birth alone and walked once.
pub const TRACK_STEP_S: f64 = 3_600.0;

/// The list's own draw stream ("STORMS").
const LIST_SALT: u64 = 0x0000_5354_4f52_4d53;

/// The molar gas constant, J/(mol·K) — the climate's own.
const GAS_CONSTANT: f64 = vd_terrain::climate::GAS_CONSTANT_J_MOL_K;

/// A storm's kind: a low or a high.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StormKind {
    /// A cyclone: its pressure under its surroundings'.
    Low,
    /// An anticyclone: its pressure over them.
    High,
}

/// What a body is for its storms: its air (its spin as told), its seasons, its column.
#[derive(Clone, Debug, PartialEq)]
pub struct StormBody {
    /// The body's air.
    pub air: Air,
    /// Its seasons' air by latitude (the chain's, server-private).
    pub rows: SeasonRows,
    /// Its air's scale height, metres.
    pub scale_height_m: f64,
    /// Its surface pressure, Pa.
    pub surface_pa: f64,
}

/// The body's instant, off its almanac: the time, the season's angle along the year and the season's rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Now {
    /// Seconds since the universe's epoch.
    pub now_s: f64,
    /// The season's angle `λ`, radians (`vd_core::almanac::Sun::season_angle`).
    pub season_angle: f64,
    /// How fast it moves, rad/s (`vd_core::almanac::Sun::orbit_rate`).
    pub season_rate: f64,
}

/// One storm system at an instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Storm {
    /// Its identity: stable over its life, unique within an epoch.
    pub id: u64,
    /// A low or a high.
    pub kind: StormKind,
    /// Its birth, seconds since the epoch of the universe.
    pub born_s: f64,
    /// Its centre's latitude and longitude, radians.
    pub lat: f64,
    pub lon: f64,
    /// Its age and its whole life, seconds.
    pub age_s: f64,
    pub life_s: f64,
    /// Its strength on its life's curve, nought to one.
    pub strength: f64,
    /// Its radius, metres (a quarter of its Eady wavelength).
    pub radius_m: f64,
    /// Its central pressure against its surroundings', Pa (negative a low).
    pub dp_pa: f64,
    /// Its drift east and north, m/s.
    pub drift_east_ms: f64,
    pub drift_north_ms: f64,
}

/// ★ A STORM GIVEN FROM OUTSIDE THE FORMULA (an edited storm): its id, its kind, its birth and its place; it lives and drifts
/// by the same laws as the formula's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditedStorm {
    pub id: u64,
    pub kind: StormKind,
    pub born_s: f64,
    pub lat: f64,
    pub lon: f64,
}

/// An edited storm's bytes: the id, the kind, the birth, the latitude, the longitude.
const EDITED_BYTES: usize = 33;

impl EditedStorm {
    /// The bytes a store keeps: the id, the kind (0 a low, 1 a high), the birth, the latitude, the longitude, little-endian.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(EDITED_BYTES);
        out.extend_from_slice(&self.id.to_le_bytes());
        out.push(u8::from(self.kind == StormKind::High));
        for v in [self.born_s, self.lat, self.lon] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// The edited storm of `bytes`; `None` for bytes of another length or kind.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<EditedStorm> {
        let bytes: &[u8; EDITED_BYTES] = bytes.try_into().ok()?;
        let word = |at: usize| {
            let mut w = [0u8; 8];
            w.copy_from_slice(&bytes[at..at + 8]);
            w
        };
        let kind = match bytes[8] {
            0 => StormKind::Low,
            1 => StormKind::High,
            _ => return None,
        };
        Some(EditedStorm {
            id: u64::from_le_bytes(word(0)),
            kind,
            born_s: f64::from_le_bytes(word(9)),
            lat: f64::from_le_bytes(word(17)),
            lon: f64::from_le_bytes(word(25)),
        })
    }
}

/// The laws read at one season: the air, the season's air, the column.
#[derive(Clone, Copy)]
struct Setting<'a> {
    air: &'a Air,
    season: &'a SeasonAir,
    scale_height_m: f64,
}

impl<'a> Setting<'a> {
    fn of(body: &'a StormBody, season: &'a SeasonAir) -> Setting<'a> {
        Setting {
            air: &body.air,
            season,
            scale_height_m: body.scale_height_m,
        }
    }
}

/// The laws at one latitude of the season: its temperature, the gradient a storm feels there, its Eady growth, its
/// spin-down, its deformation radius and its wavelength.
#[derive(Clone, Copy, Debug)]
struct Local {
    t_k: f64,
    dt_dy: f64,
    growth: f64,
    spin_down_s: f64,
    radius_m: f64,
    wavelength_m: f64,
}

/// The fractional row of latitude `lat` among the season's rows (the end rows beyond the end rows' centres).
fn row_at(season: &SeasonAir, lat: f64) -> f64 {
    let rows = season.lat.len();
    ((lat + std::f64::consts::FRAC_PI_2) / std::f64::consts::PI * rows as f64 - 0.5)
        .clamp(0.0, (rows - 1) as f64)
}

fn local(setting: &Setting<'_>, lat: f64) -> Local {
    let (air, season) = (setting.air, setting.season);
    let r = row_at(season, lat).round() as usize;
    let t_k = season.temperature_at(lat);
    let radius_m = air.deformation_radius(lat, t_k);
    let dt_dy = season.storm_gradient(r, air.radius_m, radius_m);
    Local {
        t_k,
        dt_dy,
        growth: air.eady_growth(t_k, dt_dy),
        spin_down_s: air.spin_down_s(lat, t_k),
        radius_m,
        wavelength_m: air.eady_wavelength(lat, t_k),
    }
}

/// A storm's life fixed at its birth: its whole life, its time growing, its growth rate and its spin-down.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Life {
    life_s: f64,
    grow_s: f64,
    growth: f64,
    spin_down_s: f64,
}

fn life_of(here: &Local) -> Life {
    let grow_s = if here.growth > 0.0 {
        GROWTH_EFOLDS / here.growth
    } else {
        0.0
    };
    Life {
        life_s: grow_s + DECAY_SHARE * here.spin_down_s,
        grow_s,
        growth: here.growth,
        spin_down_s: here.spin_down_s,
    }
}

/// ★ THE LIFE'S CURVE: the strength at `age` of a life `life` that grows for `grow` at the rate `growth` and then decays at
/// the spin-down `spin_down` — nought at birth and at death, one at the peak, exponential in each phase as its law.
#[must_use]
pub fn strength(age: f64, life: f64, grow: f64, growth: f64, spin_down: f64) -> f64 {
    if !(0.0..=life).contains(&age) {
        return 0.0;
    }
    if age < grow {
        let top = (growth * grow).exp_m1();
        return (growth * age).exp_m1() / top;
    }
    let decay = life - grow;
    if decay <= 0.0 {
        return 1.0;
    }
    let tail = (-decay / spin_down).exp();
    (((-(age - grow) / spin_down).exp()) - tail) / (1.0 - tail)
}

/// The steering layer's wind at `lat`, east and north, m/s: the season's surface wind plus the thermal wind at the mean
/// height of the lower half of the air's mass (`H·ln(4/3)`).
fn steering(setting: &Setting<'_>, lat: f64, here: &Local) -> (f64, f64) {
    let season = setting.season;
    let x = row_at(season, lat);
    let r0 = x.floor() as usize;
    let r1 = (r0 + 1).min(season.lat.len() - 1);
    let w = x - r0 as f64;
    let at = |column: &[f64]| column[r0] * (1.0 - w) + column[r1] * w;
    let shear = setting.air.thermal_wind(lat, here.t_k, here.dt_dy);
    let height = setting.scale_height_m * (4.0f64 / 3.0).ln();
    (at(&season.east_ms) + shear * height, at(&season.north_ms))
}

/// The unit vector of (`lat`, `lon`).
fn unit(lat: f64, lon: f64) -> DVec3 {
    DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
}

/// ★ A MOVE ON THE SPHERE: from (`lat`, `lon`) along the wind (`east`, `north`) m/s for `dt` seconds on a body of radius
/// `radius_m` — along the great circle the wind points, so a storm near a pole moves as it does anywhere else.
fn moved(lat: f64, lon: f64, east: f64, north: f64, dt: f64, radius_m: f64) -> (f64, f64) {
    let p = unit(lat, lon);
    let e = DVec3::new(-lon.sin(), lon.cos(), 0.0);
    let n = DVec3::new(-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos());
    let step = (e * east + n * north) * (dt / radius_m);
    let angle = step.length();
    if angle <= 0.0 {
        return (lat, lon);
    }
    let q = (p * angle.cos() + step / angle * angle.sin()).normalize();
    // The unit vector's rounding may carry its component a part in 10¹⁶ past one: asin's own domain, not a cap.
    (q.z.clamp(-1.0, 1.0).asin(), q.y.atan2(q.x))
}

/// One storm, fixed at its birth, with its track walked so far.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Birth {
    id: u64,
    kind: StormKind,
    born_s: f64,
    /// The season's angle at its birth (its quantum's centre) and the season's rate then.
    lambda0: f64,
    season_rate: f64,
    life: Life,
    /// Whole track steps walked, and where they reached.
    steps: u64,
    lat: f64,
    lon: f64,
}

/// One row of a belt a wave can be born at: its latitude, its share of the belt's births (its net growth's share), the life
/// a wave born there lives and its wavelength.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Site {
    lat: f64,
    share: f64,
    life: Life,
    wavelength_m: f64,
}

/// One belt of a quantum: its waves' birth rate and the rows they are born at.
#[derive(Clone, Debug, PartialEq)]
struct BeltBirths {
    rate: f64,
    sites: Vec<Site>,
}

/// One quantum of the year: its centre's season angle and, by hemisphere, its belts and their total birth rate.
struct Quantum {
    lambda: f64,
    belts: [Vec<BeltBirths>; 2],
    rate: [f64; 2],
}

/// The angle of quantum `index`'s centre, radians.
fn quantum_centre(index: i64) -> f64 {
    (index as f64 + 0.5) * std::f64::consts::TAU / SEASON_QUANTA as f64
}

/// The quantum (not yet wrapped into the year) that the season's angle `lambda` falls in.
fn quantum_index(lambda: f64) -> i64 {
    (lambda / (std::f64::consts::TAU / SEASON_QUANTA as f64)).floor() as i64
}

fn quantum_of(body: &StormBody, index: i64) -> Option<Quantum> {
    let lambda = quantum_centre(index);
    let season = season_air(&body.rows, lambda)?;
    let setting = Setting::of(body, &season);
    let air = &body.air;
    let mut out: [Vec<BeltBirths>; 2] = [Vec::new(), Vec::new()];
    for belt in belts(air, &season) {
        // Each row of the belt by its own net growth; the count round the belt at its fastest row.
        let sites: Vec<Site> = (belt.rows.0..=belt.rows.1)
            .filter_map(|r| {
                let (lat, t) = (season.lat[r], season.t_k[r]);
                let reach = air.deformation_radius(lat, t);
                let net = air.zone_growth(lat, t, season.storm_gradient(r, air.radius_m, reach))?;
                let here = local(&setting, lat);
                Some(Site {
                    lat,
                    share: net,
                    life: life_of(&here),
                    wavelength_m: here.wavelength_m,
                })
            })
            .collect();
        let total: f64 = sites.iter().map(|s| s.share).sum();
        let core_lat = season.lat[belt.core];
        let core = local(&setting, core_lat);
        let count = std::f64::consts::TAU * air.radius_m * core_lat.cos() / core.wavelength_m;
        let sites: Vec<Site> = sites
            .into_iter()
            .map(|s| Site {
                share: s.share / total,
                ..s
            })
            .collect();
        // The rate that keeps `m` waves alive on average over the rows' own lives.
        let mean_life: f64 = sites.iter().map(|s| s.share * s.life.life_s).sum();
        out[usize::from(core_lat >= 0.0)].push(BeltBirths {
            rate: count / mean_life,
            sites,
        });
    }
    let rate = [0, 1].map(|h| out[h].iter().map(|b| b.rate).sum());
    Some(Quantum {
        lambda,
        belts: out,
        rate,
    })
}

/// ★ A READING of one belt (the census, §17 W2.4): its hemisphere (0 south), its birth rate (waves a second) and its rows —
/// each a latitude (radians), its share of the births and the life of a wave born there (seconds).
#[derive(Clone, Debug, PartialEq)]
pub struct BeltReading {
    pub hemisphere: usize,
    pub rate: f64,
    pub rows: Vec<(f64, f64, f64)>,
}

impl BeltReading {
    /// The waves alive on average: the rate times the rows' mean life.
    #[must_use]
    pub fn alive(&self) -> f64 {
        self.rate * self.mean_life_s()
    }

    /// The mean life of a wave born in the belt, seconds.
    #[must_use]
    pub fn mean_life_s(&self) -> f64 {
        self.rows.iter().map(|r| r.1 * r.2).sum()
    }
}

/// The belts at the season's angle `lambda`.
#[must_use]
pub fn belt_reading(body: &StormBody, lambda: f64) -> Vec<BeltReading> {
    let index = quantum_index(lambda).rem_euclid(SEASON_QUANTA);
    quantum_of(body, index).map_or_else(Vec::new, |q| {
        q.belts
            .iter()
            .enumerate()
            .flat_map(|(hemisphere, belts)| {
                belts.iter().map(move |b| BeltReading {
                    hemisphere,
                    rate: b.rate,
                    rows: b
                        .sites
                        .iter()
                        .map(|s| (s.lat, s.share, s.life.life_s))
                        .collect(),
                })
            })
            .collect()
    })
}

/// The number of births of a Poisson draw of mean `mean` from the unit `u` (the inverse of its distribution).
fn poisson(mean: f64, u: f64) -> u32 {
    let mut k = 0u32;
    let mut p = (-mean).exp();
    let mut cumulative = p;
    while u > cumulative && p > 0.0 {
        k += 1;
        p *= mean / f64::from(k);
        cumulative += p;
    }
    k
}

/// ★ THE STORM LIST OF ONE BODY: steps forward one weather step at a time, drawing each new bucket's births and walking each
/// living storm's track on; a fresh list at any instant gives the same storms as one stepped to it.
pub struct StormList {
    epoch: u64,
    step_s: f64,
    body: StormBody,
    /// The longest life any quantum of the year gives a storm — how far back a fresh list looks.
    window_s: Option<f64>,
    /// The next bucket to draw; `None` for a fresh list.
    next_bucket: Option<i64>,
    last_now_s: f64,
    quanta: BTreeMap<i64, Quantum>,
    births: Vec<Birth>,
    edited: BTreeMap<u64, (EditedStorm, Option<Birth>)>,
}

impl StormList {
    /// A fresh list of `body`'s storms under the secret `epoch`, drawn in buckets of `step_s` seconds.
    #[must_use]
    pub fn new(epoch: u64, step_s: f64, body: StormBody) -> StormList {
        StormList {
            epoch,
            step_s,
            body,
            window_s: None,
            next_bucket: None,
            last_now_s: f64::NEG_INFINITY,
            quanta: BTreeMap::new(),
            births: Vec::new(),
            edited: BTreeMap::new(),
        }
    }

    /// The body this list reads.
    #[must_use]
    pub fn body(&self) -> &StormBody {
        &self.body
    }

    /// ★ THE EDITED STORMS, given whole: each lives by the laws from its birth; one no longer given is gone.
    pub fn set_edited(&mut self, edited: &[EditedStorm]) {
        let mut next = BTreeMap::new();
        for e in edited {
            let kept = self
                .edited
                .get(&e.id)
                .filter(|(was, _)| was == e)
                .and_then(|k| k.1);
            next.insert(e.id, (*e, kept));
        }
        self.edited = next;
    }

    /// The longest life of any quantum of the year (computed once: every quantum's belts).
    fn window(&mut self) -> f64 {
        if let Some(w) = self.window_s {
            return w;
        }
        let w = (0..SEASON_QUANTA)
            .filter_map(|i| quantum_of(&self.body, i))
            .flat_map(|q| {
                q.belts
                    .into_iter()
                    .flatten()
                    .flat_map(|b| b.sites.into_iter().map(|s| s.life.life_s))
            })
            .fold(0.0, f64::max);
        self.window_s = Some(w);
        w
    }

    /// The quantum of the year at time `t_s`, its season carried back from `now` at the season's rate.
    fn quantum_at(&mut self, now: &Now, t_s: f64) -> Option<&Quantum> {
        let lambda = now.season_angle - now.season_rate * (now.now_s - t_s);
        let key = quantum_index(lambda).rem_euclid(SEASON_QUANTA);
        if !self.quanta.contains_key(&key) {
            let q = quantum_of(&self.body, key)?;
            self.quanta.insert(key, q);
        }
        self.quanta.get(&key)
    }

    /// Draw bucket `bucket`'s births.
    fn draw(&mut self, now: &Now, bucket: i64) {
        let (epoch, step, a) = (self.epoch, self.step_s, self.body.air.radius_m);
        let t_b = bucket as f64 * step;
        let Some(q) = self.quantum_at(now, t_b) else {
            return;
        };
        let mut born = Vec::new();
        for hemisphere in 0..2usize {
            let rate = q.rate[hemisphere];
            if rate <= 0.0 {
                continue;
            }
            let key = hemisphere as u64;
            let mut draw =
                SplitMix64::new(child_seed(epoch, LIST_SALT, (key << 56) ^ bucket as u64));
            for j in 0..poisson(rate * step, draw.next_f64()) {
                let born_s = t_b + draw.next_f64() * step;
                let pick = draw.next_f64() * rate;
                let row = draw.next_f64();
                let lon = draw.next_f64() * std::f64::consts::TAU;
                let belts = &q.belts[hemisphere];
                let mut acc = 0.0;
                let belt = belts
                    .iter()
                    .find(|b| {
                        acc += b.rate;
                        pick < acc
                    })
                    .unwrap_or(&belts[belts.len() - 1]);
                let mut acc = 0.0;
                let site = belt
                    .sites
                    .iter()
                    .find(|s| {
                        acc += s.share;
                        row < acc
                    })
                    .unwrap_or(&belt.sites[belt.sites.len() - 1]);
                // The wave's high half its wavelength east of its low, on the same circle of latitude.
                let east = site.wavelength_m / 2.0 / (a * site.lat.cos().max(f64::EPSILON));
                let wave = ((bucket as u64) << 8) | u64::from(j);
                for (kind, at) in [(StormKind::Low, lon), (StormKind::High, lon + east)] {
                    born.push(Birth {
                        id: child_seed(
                            epoch,
                            LIST_SALT ^ key,
                            (wave << 1) | u64::from(kind == StormKind::High),
                        ),
                        kind,
                        born_s,
                        lambda0: q.lambda,
                        season_rate: now.season_rate,
                        life: site.life,
                        steps: 0,
                        lat: site.lat,
                        lon: at.rem_euclid(std::f64::consts::TAU),
                    });
                }
            }
        }
        self.births.extend(born);
    }

    /// An edited storm's birth: at its own moment, in its own quantum of the year.
    fn edited_birth(&mut self, now: &Now, e: &EditedStorm) -> Option<Birth> {
        let lambda0 = self.quantum_at(now, e.born_s)?.lambda;
        let season = season_air(&self.body.rows, lambda0)?;
        Some(Birth {
            id: e.id,
            kind: e.kind,
            born_s: e.born_s,
            lambda0,
            season_rate: now.season_rate,
            life: life_of(&local(&Setting::of(&self.body, &season), e.lat)),
            steps: 0,
            lat: e.lat,
            lon: e.lon,
        })
    }

    /// ★ THE STORMS ALIVE at `now`, the edited storms with them, sorted by id: the new buckets drawn, the dead dropped, each
    /// living storm's track walked on. A clock that went back starts the list again (the closed form).
    pub fn step(&mut self, now: Now) -> Vec<Storm> {
        if now.now_s < self.last_now_s {
            self.next_bucket = None;
            self.births.clear();
            for e in self.edited.values_mut() {
                e.1 = None;
            }
        }
        self.last_now_s = now.now_s;
        let window = self.window();
        let step = self.step_s;
        let last = (now.now_s / step).floor() as i64;
        let earliest = ((now.now_s - window) / step).floor() as i64;
        let first = self.next_bucket.map_or(earliest, |b| b.max(earliest));
        for bucket in first..=last {
            self.draw(&now, bucket);
        }
        self.next_bucket = Some(last + 1);
        let unborn: Vec<EditedStorm> = self
            .edited
            .values()
            .filter(|(_, b)| b.is_none())
            .map(|(e, _)| *e)
            .collect();
        for e in unborn {
            let made = self.edited_birth(&now, &e);
            if let Some(entry) = self.edited.get_mut(&e.id) {
                entry.1 = made;
            }
        }
        // The dead go; the quanta no living bucket reads go.
        self.births
            .retain(|b| b.born_s + b.life.life_s >= now.now_s);
        let at = |t: f64| quantum_index(now.season_angle - now.season_rate * (now.now_s - t));
        let (lo, hi) = (at(now.now_s - window), at(now.now_s));
        let keep: BTreeSet<i64> = (lo.min(hi)..=hi.max(lo))
            .take(SEASON_QUANTA as usize)
            .map(|i| i.rem_euclid(SEASON_QUANTA))
            .collect();
        self.quanta.retain(|k, _| keep.contains(k));
        let body = &self.body;
        let mut out: Vec<Storm> = self
            .births
            .iter_mut()
            .chain(self.edited.values_mut().filter_map(|e| e.1.as_mut()))
            .filter_map(|b| alive(body, b, now.now_s))
            .collect();
        out.sort_by_key(|s| s.id);
        out
    }
}

/// The steering wind at `lat` in the season `lambda`.
fn wind_at(body: &StormBody, lambda: f64, lat: f64) -> Option<(f64, f64)> {
    let season = season_air(&body.rows, lambda)?;
    let setting = Setting::of(body, &season);
    Some(steering(&setting, lat, &local(&setting, lat)))
}

/// One storm at `now_s`, its track walked on to its age; `None` before its birth or after its death.
fn alive(body: &StormBody, b: &mut Birth, now_s: f64) -> Option<Storm> {
    let age = now_s - b.born_s;
    if !(0.0..=b.life.life_s).contains(&age) {
        return None;
    }
    let a = body.air.radius_m;
    // The whole steps of its age, each by the wind at its start and the season along its own track.
    let whole = (age / TRACK_STEP_S).floor() as u64;
    while b.steps < whole {
        let lambda = b.lambda0 + b.season_rate * (b.steps as f64 * TRACK_STEP_S);
        let (u, v) = wind_at(body, lambda, b.lat)?;
        (b.lat, b.lon) = moved(b.lat, b.lon, u, v, TRACK_STEP_S, a);
        b.steps += 1;
    }
    // The part of a step since, by the wind of the step it is in: continuous at every step's edge.
    let lambda = b.lambda0 + b.season_rate * (whole as f64 * TRACK_STEP_S);
    let (u, v) = wind_at(body, lambda, b.lat)?;
    let (lat, lon) = moved(b.lat, b.lon, u, v, age - whole as f64 * TRACK_STEP_S, a);
    // Where it stands now, by the season along its track now.
    let season = season_air(&body.rows, b.lambda0 + b.season_rate * age)?;
    let setting = Setting::of(body, &season);
    let here = local(&setting, lat);
    let (drift_east_ms, drift_north_ms) = steering(&setting, lat, &here);
    let s = strength(
        age,
        b.life.life_s,
        b.life.grow_s,
        b.life.growth,
        b.life.spin_down_s,
    );
    // The wind: the share of the shear velocity times the strength; the pressure by the gradient balance at the radius.
    let shear_velocity =
        body.air.thermal_wind(lat, here.t_k, here.dt_dy).abs() * body.air.tropopause_m;
    let f = body.air.effective_coriolis(lat, here.t_k);
    let rho = body.surface_pa * body.air.molar_mass_kg_mol / (GAS_CONSTANT * here.t_k);
    let wind = WIND_SHARE * shear_velocity * s;
    let r = here.radius_m;
    let dp_pa = match b.kind {
        StormKind::Low => -rho * (f * wind * r + wind * wind),
        // The anticyclone's gradient wind cannot pass f·R/2: the law's own limit.
        StormKind::High => {
            let v = wind.min(f * r / 2.0);
            rho * (f * v * r - v * v)
        }
    };
    Some(Storm {
        id: b.id,
        kind: b.kind,
        born_s: b.born_s,
        lat,
        lon: lon.rem_euclid(std::f64::consts::TAU),
        age_s: age,
        life_s: b.life.life_s,
        strength: s,
        radius_m: here.wavelength_m / 4.0,
        dp_pa,
        drift_east_ms,
        drift_north_ms,
    })
}

/// ★ AN EDITED STORM'S LIFE (the owner's tool's door, §17 W2.2): the whole life and the time to its peak, seconds, of a
/// storm born at latitude `lat` (radians) in the season `season_angle` on `body` — the laws the list gives it; `None` for a
/// record with no season.
#[must_use]
pub fn edited_life(body: &StormBody, season_angle: f64, lat: f64) -> Option<(f64, f64)> {
    let index = quantum_index(season_angle).rem_euclid(SEASON_QUANTA);
    let season = season_air(&body.rows, quantum_centre(index))?;
    let life = life_of(&local(&Setting::of(body, &season), lat));
    Some((life.life_s, life.grow_s))
}

/// ★ THE STORMS ALIVE at `now` under the secret `epoch` on `body`, with the `edited` storms — the closed form (a fresh list).
#[must_use]
pub fn storms_at(
    epoch: u64,
    step_s: f64,
    body: &StormBody,
    now: Now,
    edited: &[EditedStorm],
) -> Vec<Storm> {
    let mut list = StormList::new(epoch, step_s, body.clone());
    list.set_edited(edited);
    list.step(now)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::season::row_latitude;

    /// Earth's air on a cold-poled world with westerlies in the mid-latitudes; with `even` a second season with no
    /// contrast (no storms).
    fn earth(even: bool) -> StormBody {
        let rows = 90usize;
        let lat: Vec<f64> = (0..rows).map(|r| row_latitude(r, rows)).collect();
        let poled: Vec<i32> = lat
            .iter()
            .map(|l| (1_000.0 * (300.0 - 50.0 * l.sin().powi(2))).round() as i32)
            .collect();
        let east: Vec<i32> = lat
            .iter()
            .map(|l| (1_000.0 * (8.0 * (2.0 * l).sin().abs() - 3.0)).round() as i32)
            .collect();
        let seasons: u32 = if even { 2 } else { 1 };
        let mut t_mk = poled;
        let mut east_mms = east.clone();
        if even {
            t_mk.extend(vec![288_000; rows]);
            east_mms.extend(east);
        }
        StormBody {
            air: Air {
                radius_m: 6.371e6,
                gravity_mps2: 9.81,
                spin_radps: 7.292e-5,
                molar_mass_kg_mol: 0.028_96,
                tropopause_m: 11_000.0,
            },
            rows: SeasonRows {
                rows: rows as u32,
                seasons,
                t_mk,
                east_mms,
                north_mms: vec![0; rows * seasons as usize],
            },
            scale_height_m: 8_500.0,
            surface_pa: 101_325.0,
        }
    }

    /// An Earth year's season rate.
    const YEAR_RATE: f64 = std::f64::consts::TAU / (365.25 * 86_400.0);

    fn now(t: f64) -> Now {
        Now {
            now_s: t,
            season_angle: (0.3 + YEAR_RATE * (t - 1.0e9)).rem_euclid(std::f64::consts::TAU),
            season_rate: YEAR_RATE,
        }
    }

    #[test]
    fn the_life_rises_from_nought_to_one_and_falls_back_at_a_finite_age() {
        let (growth, spin_down) = (1.0e-5, 6.8e5);
        let grow = GROWTH_EFOLDS / growth;
        let life = grow + DECAY_SHARE * spin_down;
        assert_eq!(strength(0.0, life, grow, growth, spin_down), 0.0);
        assert!((strength(grow, life, grow, growth, spin_down) - 1.0).abs() < 1.0e-12);
        assert!(strength(life, life, grow, growth, spin_down).abs() < 1.0e-12);
        assert_eq!(strength(-1.0, life, grow, growth, spin_down), 0.0);
        assert_eq!(strength(life + 1.0, life, grow, growth, spin_down), 0.0);
        let mid = strength(grow / 2.0, life, grow, growth, spin_down);
        assert!(mid > 0.0 && mid < 0.5, "{mid}");
        // A life with no decay ends at its peak.
        assert_eq!(strength(5.0, 5.0, 5.0, growth, spin_down), 1.0);
        // On Earth's laws: about a day and a half to the peak, three to four days in all.
        let air = earth(false).air;
        let here = Local {
            t_k: 250.0,
            dt_dy: -40.0 / 4.5e6,
            growth: air.eady_growth(250.0, -40.0 / 4.5e6),
            spin_down_s: air.spin_down_s(45f64.to_radians(), 250.0),
            radius_m: 1.0e6,
            wavelength_m: 4.0e6,
        };
        let l = life_of(&here);
        assert!(
            (1.5..2.5).contains(&(l.grow_s / 86_400.0)),
            "{} d",
            l.grow_s / 86_400.0
        );
        assert!(
            (2.5..4.5).contains(&(l.life_s / 86_400.0)),
            "{} d",
            l.life_s / 86_400.0
        );
        // No growth: the life is its decay alone.
        let calm = life_of(&Local {
            growth: 0.0,
            ..here
        });
        assert_eq!(calm.grow_s, 0.0);
        assert!((calm.life_s - DECAY_SHARE * here.spin_down_s).abs() < 1.0e-9);
    }

    #[test]
    fn a_stepped_list_is_the_closed_form_of_the_epoch_and_the_tick() {
        let body = earth(false);
        let start = 1.0e9;
        let mut list = StormList::new(7, 10.0, body.clone());
        assert_eq!(list.body(), &body);
        let a = list.step(now(start));
        assert!(!a.is_empty(), "a cold-poled world has storms");
        assert_eq!(a, storms_at(7, 10.0, &body, now(start), &[]));
        assert_ne!(a, storms_at(8, 10.0, &body, now(start), &[]));
        // Stepped a day and a half on in weather steps, then read fresh at the same instant: the same storms.
        let mut t = start;
        let mut stepped = Vec::new();
        while t < start + 1.5 * 86_400.0 {
            t += 10.0;
            stepped = list.step(now(t));
        }
        let fresh = storms_at(7, 10.0, &body, now(t), &[]);
        assert_eq!(stepped.len(), fresh.len());
        for (x, y) in stepped.iter().zip(&fresh) {
            assert_eq!(x.id, y.id);
            assert!(
                (x.lat - y.lat).abs() < 1.0e-9 && (x.lon - y.lon).abs() < 1.0e-9,
                "{x:?} {y:?}"
            );
            assert!((x.dp_pa - y.dp_pa).abs() < 1.0e-6);
        }
        // Both kinds, both hemispheres; every storm alive, its strength inside its curve, a low's pressure under its
        // surroundings' and a high's over.
        assert!(stepped.iter().any(|x| x.kind == StormKind::Low));
        assert!(stepped.iter().any(|x| x.kind == StormKind::High));
        assert!(stepped.iter().any(|x| x.lat < 0.0));
        assert!(stepped.iter().any(|x| x.lat > 0.0));
        for x in &stepped {
            assert!((0.0..=x.life_s).contains(&x.age_s));
            assert!((0.0..=1.0).contains(&x.strength));
            assert_eq!(x.dp_pa < 0.0, x.kind == StormKind::Low && x.strength > 0.0);
        }
        // Ten seconds on, the same storms carry on, ten seconds older and a little further along.
        let later = list.step(now(t + 10.0));
        let kept: Vec<_> = later
            .iter()
            .filter(|x| stepped.iter().any(|y| y.id == x.id))
            .collect();
        assert!(kept.len() + 2 >= stepped.len());
        for x in kept {
            let y = stepped
                .iter()
                .find(|y| y.id == x.id)
                .expect("the same storm");
            assert!((x.age_s - y.age_s - 10.0).abs() < 1.0e-6);
            let moved_m = unit(x.lat, x.lon).distance(unit(y.lat, y.lon)) * body.air.radius_m;
            assert!(moved_m < 600.0, "{moved_m} m in ten seconds");
        }
        // A clock that goes back starts the list again: the closed form at that instant.
        assert_eq!(list.step(now(start)), a);
    }

    #[test]
    fn a_season_that_closes_its_belts_takes_no_living_storm_away() {
        // Two seasons — cold-poled, then even — and a fast year: the belts close within days.
        let body = earth(true);
        let rate = std::f64::consts::TAU / (20.0 * 86_400.0);
        let at = |t: f64| Now {
            now_s: t,
            season_angle: (0.2 + rate * t).rem_euclid(std::f64::consts::TAU),
            season_rate: rate,
        };
        let mut list = StormList::new(3, 60.0, body);
        let mut t = 1.0e6;
        let mut seen = list.step(at(t));
        while seen.is_empty() {
            t += 3_600.0;
            seen = list.step(at(t));
        }
        // Step on half the year while the season turns even: each storm lives its whole life and no older one appears —
        // and storms born before the belts closed live on in the season that has none.
        let mut lived_on = false;
        for _ in 0..(10 * 86_400 / 60) {
            t += 60.0;
            let now_list = list.step(at(t));
            for s in &seen {
                let present = now_list.iter().any(|x| x.id == s.id);
                assert_eq!(present, t <= s.born_s + s.life_s, "storm {} at {t}", s.id);
            }
            for x in &now_list {
                assert!(
                    seen.iter().any(|s| s.id == x.id) || x.age_s <= 60.0,
                    "a storm {} appeared {} s old",
                    x.id,
                    x.age_s
                );
            }
            let closed = list
                .quantum_at(&at(t), t)
                .is_some_and(|q| q.rate == [0.0, 0.0]);
            lived_on |= closed && !now_list.is_empty();
            seen = now_list;
        }
        assert!(lived_on, "the storms outlive their belts");
    }

    #[test]
    fn the_counts_are_the_laws_poisson_means() {
        let body = earth(false);
        let q = quantum_of(&body, 0).expect("a quantum");
        // One belt a hemisphere, born across its rows; its waves alive on average are its fastest row's m.
        assert_eq!((q.belts[0].len(), q.belts[1].len()), (1, 1));
        let belt = &q.belts[1][0];
        assert!(
            belt.sites.len() > 3,
            "a belt of many rows: {}",
            belt.sites.len()
        );
        assert!((belt.sites.iter().map(|s| s.share).sum::<f64>() - 1.0).abs() < 1.0e-12);
        let expected: f64 = belt.rate
            * belt
                .sites
                .iter()
                .map(|s| s.share * s.life.life_s)
                .sum::<f64>();
        let core = belt
            .sites
            .iter()
            .max_by(|x, y| x.share.total_cmp(&y.share))
            .expect("a row");
        let m = std::f64::consts::TAU * body.air.radius_m * core.lat.cos()
            / body
                .air
                .eady_wavelength(core.lat, 300.0 - 50.0 * core.lat.sin().powi(2));
        assert!((expected - m).abs() < 0.05 * m, "{expected} against {m}");
        let samples = 120;
        let mut lats = std::collections::BTreeSet::new();
        let mean = (0..samples)
            .map(|k| {
                let list = storms_at(3, 10.0, &body, now(1.0e9 + f64::from(k) * 86_400.0), &[]);
                for x in &list {
                    lats.insert((x.lat.to_degrees() * 10.0).round() as i64);
                }
                list.iter()
                    .filter(|x| x.kind == StormKind::Low && x.lat > 0.0)
                    .count() as f64
            })
            .sum::<f64>()
            / f64::from(samples);
        assert!(
            (mean - expected).abs() < 0.25 * expected + 0.5,
            "{mean} against {expected}"
        );
        // Born across the belt: many latitudes, not one line.
        assert!(lats.len() > 20, "{} latitudes", lats.len());
    }

    #[test]
    fn the_belts_reading_states_each_belt_and_its_waves_alive() {
        let body = earth(false);
        let read = belt_reading(&body, 0.3);
        assert_eq!(
            read.iter().map(|b| b.hemisphere).collect::<Vec<_>>(),
            vec![0, 1]
        );
        for b in &read {
            assert!(b.alive() > 1.0 && b.mean_life_s() > 86_400.0, "{b:?}");
        }
        let mut empty = earth(false);
        empty.rows.rows = 0;
        assert!(belt_reading(&empty, 0.3).is_empty());
    }

    #[test]
    fn a_wave_is_a_low_and_a_high_half_its_wavelength_apart_sharing_one_life() {
        let body = earth(false);
        let list = storms_at(5, 10.0, &body, now(1.0e9), &[]);
        let lows: Vec<&Storm> = list.iter().filter(|s| s.kind == StormKind::Low).collect();
        assert!(!lows.is_empty());
        for low in lows {
            let high = list
                .iter()
                .find(|s| s.kind == StormKind::High && s.born_s == low.born_s)
                .expect("its wave's high");
            assert_eq!((high.life_s, high.age_s), (low.life_s, low.age_s));
            // On one circle of latitude, east of the low by about half the wave (both drift alike).
            assert!(
                (high.lat - low.lat).abs() < 1.0e-9,
                "{} {}",
                high.lat,
                low.lat
            );
            let east = (high.lon - low.lon).rem_euclid(std::f64::consts::TAU);
            assert!(east > 0.0 && east < std::f64::consts::PI, "{east}");
        }
    }

    #[test]
    fn an_edited_storm_lives_and_drifts_by_the_same_laws() {
        let body = earth(false);
        let edited = EditedStorm {
            id: 42,
            kind: StormKind::Low,
            born_s: 1.0e9,
            lat: 50f64.to_radians(),
            lon: 0.0,
        };
        let mut list = StormList::new(9, 10.0, body.clone());
        list.set_edited(&[edited]);
        let day = list.step(now(1.0e9 + 86_400.0));
        let it = day
            .iter()
            .find(|x| x.id == 42)
            .expect("the edited storm lives");
        assert!(
            it.lon > 0.0 && it.lon < 1.0,
            "it drifts east with the westerlies: {}",
            it.lon
        );
        assert!(it.dp_pa < 0.0);
        // Given again unchanged it keeps its walked track; taken away it is gone.
        list.set_edited(&[edited]);
        let again = list.step(now(1.0e9 + 86_400.0 + 10.0));
        assert_eq!(again.iter().filter(|x| x.id == 42).count(), 1);
        list.set_edited(&[]);
        assert!(
            list.step(now(1.0e9 + 86_400.0 + 20.0))
                .iter()
                .all(|x| x.id != 42)
        );
        // A clock that goes back with an edited storm given: born again, the same.
        list.set_edited(&[edited]);
        let back = list.step(now(1.0e9 + 86_400.0));
        assert_eq!(back.iter().find(|x| x.id == 42), Some(it));
        let earlier = list.step(now(1.0e9 + 3_600.0));
        assert!(earlier.iter().any(|x| x.id == 42));
        // Long after its life it is gone.
        assert!(
            storms_at(9, 10.0, &body, now(1.0e9 + 30.0 * 86_400.0), &[edited])
                .iter()
                .all(|x| x.id != 42)
        );
        // Its bytes round-trip; other bytes are refused.
        let high = EditedStorm {
            kind: StormKind::High,
            ..edited
        };
        for e in [edited, high] {
            assert_eq!(EditedStorm::from_bytes(&e.to_bytes()), Some(e));
        }
        assert_eq!(EditedStorm::from_bytes(&[0; 32]), None);
        let mut bad = edited.to_bytes();
        bad[8] = 2;
        assert_eq!(EditedStorm::from_bytes(&bad), None);
        // A Poisson draw: nought at the bottom, more births for a larger unit.
        assert_eq!(poisson(0.5, 0.0), 0);
        assert!(poisson(3.0, 0.999) >= 6);
    }

    #[test]
    fn an_edited_storms_life_is_the_lists_own() {
        let body = earth(false);
        let lat = 55f64.to_radians();
        let (life, grow) = edited_life(&body, 0.3, lat).expect("a season");
        assert!(grow > 0.0 && life > grow, "{life} {grow}");
        // Born `grow` before an instant, the list draws it at its peak then.
        let edited = EditedStorm {
            id: 5,
            kind: StormKind::Low,
            born_s: 1.0e9 - grow,
            lat,
            lon: 0.0,
        };
        let at = Now {
            now_s: 1.0e9,
            season_angle: 0.3,
            season_rate: 0.0,
        };
        let it = storms_at(1, 10.0, &body, at, &[edited]);
        let s = it.iter().find(|x| x.id == 5).expect("alive");
        assert!((s.strength - 1.0).abs() < 1.0e-9, "{}", s.strength);
        let mut empty = earth(false);
        empty.rows.rows = 0;
        assert_eq!(edited_life(&empty, 0.3, lat), None);
    }

    #[test]
    fn a_move_on_the_sphere_crosses_a_pole_and_a_record_with_no_rows_has_no_storms() {
        // Northward through the pole: it comes down the other side.
        let (lat, lon) = moved(89f64.to_radians(), 0.0, 0.0, 20.0, 2.0e4, 6.371e6);
        assert!(lat < 89f64.to_radians() && lon.abs() > 3.0, "{lat} {lon}");
        // No wind, no move.
        assert_eq!(moved(0.5, 0.25, 0.0, 0.0, 100.0, 6.371e6), (0.5, 0.25));
        // East along the equator: the longitude grows by the arc.
        let (lat, lon) = moved(0.0, 0.0, 10.0, 0.0, 1.0e4, 6.371e6);
        assert!(lat.abs() < 1.0e-12 && (lon - 1.0e5 / 6.371e6).abs() < 1.0e-12);
        // A record with no rows has no quantum, no storm, and an edited storm on it is never born.
        let mut empty = earth(false);
        empty.rows.rows = 0;
        assert!(quantum_of(&empty, 0).is_none());
        let edited = EditedStorm {
            id: 1,
            kind: StormKind::High,
            born_s: 1.0e9,
            lat: 0.5,
            lon: 0.0,
        };
        assert!(storms_at(1, 10.0, &empty, now(1.0e9), &[edited]).is_empty());
    }
}
