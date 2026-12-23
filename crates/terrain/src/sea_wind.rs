//! ★ THE SEA'S WIND (ruling B109; the sea's look, `docs/investigation/2026-10-18/sea_light_design.md` Q2): the year's
//! surface wind of each climate cell, from the seasons' chain run once on a body's STORED ground — the planet's shard
//! computes it when it loads, keeps it beside the artifact and ships it (SL6 yes, B107 Q1). The sun's glint reads its
//! speed by Cox & Munk (1954); the waves (slice S3) read its direction. The same function on the same words gives the
//! same bytes on any number of cores (the chain joins its seasons in their order).
//!
//! ★ VERSION 2 (ruling B133, C1): the record also carries each season's CLOUD COVER per cell
//! ([`crate::seasons::cover`]), one byte a cell a season — the climate's cloud fields, crossing once per solve with the
//! record (the weather design's WA2, SL6 yes by ruling B131). ★ VERSION 3 (ruling B149): the cover is the CONVECTIVE LAW on
//! the season's rain ([`crate::seasons::cover::convective_cover`]), no longer Sundqvist's on the column's saturation; a
//! version-2 record recomputes through the wind job. ★ VERSION 4 (ruling B156, SL6 yes: "agree to send it to the client"):
//! the record also carries EACH SEASON'S WIND per cell east and north, whole centimetres a second (the cells' law and the
//! heated winds' land–sea departures, the season's own) — the clouds drift with the season's wind; a version-3 record
//! recomputes through the wind job. ★ VERSION 5 (ruling B159, SL6 yes: "Agree with both"): the record also carries the
//! body's SYNOPTIC SCALE, the deformation radius at 45° of its mean air under its told spin
//! ([`crate::seasons::wind::synoptic_radius_m`], whole metres) — the client sizes its cloud fields' largest scale by it
//! (Wood & Field 2011's break) and cannot read the spin exactly; a version-4 record recomputes through the wind job.
//! ★ VERSION 6 (ruling B161, SL6 yes: "Yes, build it"): the record also carries EACH SEASON'S CLOUD BASE per cell, whole
//! metres over the cell's ground — the season's surface air lifted to its condensation level
//! ([`crate::seasons::condensation`], Romps 2017, on the energy balance's surface humidity); the client stands its low cloud
//! layers on it over its own ground; a version-5 record recomputes through the wind job.
//! ★ VERSION 7 (ruling B162, SL6 yes: "Agree to send"): the record also carries EACH SEASON'S CLOUD COLUMN per cell — the bases'
//! spread, the clouds' depth over their condensation level and the tops' spread, whole metres ([`crate::seasons::
//! cloud_heights`]: the boundary layer's laws on the climate's own state) — so the client stands each cloud on its own base
//! and its own top; a version-6 record recomputes through the wind job. ★ VERSION 8 (the same ruling, the same day): the
//! spreads are THE CLOUDS' OWN — the moist tail of the parcels that condense, the season's cover's share of them (the
//! truncated Gaussian's spread); a version-7 record (the spread of all the air at the layer's top) recomputes. ★ VERSION 9
//! (2026-11-01, ruling B163): the columns at THE DAY'S HEIGHT (over land the noon's surplus of sunlight shared by the land's
//! evaporative fraction) and with THE ICE'S HEAT in the rising parcel; a version-8 record recomputes. ★ VERSION 10 (ruling
//! B220, the cover law forward; the season record of B178 Q3, B165's "accept the data transfer to the client when
//! necessary"): the record also carries EACH SEASON'S SURFACE AIR per cell at the sea's level, whole kelvin over
//! [`SEASON_T_BASE_K`] (one byte a cell a season, 0.26 MB on the home planet) — the client lapses it to each node's own
//! height for the plants' climate (`crate::substance::cover`: the coldest and warmest season, the degree-days, the growing
//! season); a version-9 record recomputes through the wind job. ★ VERSION 11 (the same ruling, the cover's share by Cai et
//! al. 2025): the record also carries EACH SEASON'S SUNLIGHT REACHING THE SURFACE per cell, whole W/m² (Trenberth, Fasullo &
//! Kiehl 2009's split of the kept sunlight, two bytes a cell a season, 0.52 MB on the home planet), and EACH CELL'S SURFACE
//! HUMIDITY the energy balance read, in 255ths (one byte a cell, 16 KB) — the plants' light and the air's dryness
//! (`crate::substance::fapar_max`); a version-10 record recomputes through the wind job. ★ VERSION 12 (ruling B221, the wet
//! ground; B178 Q3's season record, "the wetness by season"): the record also carries EACH SEASON'S SHARE OF ITS CELL'S YEAR
//! of rain and of potential evaporation, in 255ths (one byte each a cell a season, 0.52 MB on the home planet) — each node
//! spreads its own year's rain and PET (its row's) over the seasons by its cell's shares for its bucket
//! (`crate::substance::WetClimate`); a version-11 record recomputes through the wind job. ★ VERSION 13 (ruling B420): each season's
//! clouds' adiabatic fraction per cell, in 255ths (one byte a cell a season, 0.26 MB on the home planet) — the climate's entraining
//! parcel against its undiluted twin (`crate::seasons::cloud_heights`); a version-12 record recomputes through the wind job.
//! ★ VERSION 14 (the same ruling, 2026-12-21): the fraction is the clouds' OWN parcels' (the cover's share at its mean excess —
//! the mean parcel mixed dry in its first step and kept nothing over most of the sea) and no parcel rises past the tropopause
//! (a deep parcel ran to not-a-number); the bytes' layout unchanged, a version-13 record recomputes through the wind job.
//! ★ VERSION 15 (rulings B422–B425, 2026-12-21): the capped decks are Lilly's layer driven by its top's longwave loss under the
//! free troposphere's own air (the convecting air's moist adiabat by the weak temperature gradient, the latitude circle's beyond
//! the cells' edge) — a stable surface under sinking air stands its deck, a decoupled layer none; the bytes' layout unchanged,
//! a version-14 record recomputes through the wind job.
//!
//! **Example.** The home planet's shard loads its stored world, runs the chain once (about twelve calls of spin-up on 14
//! cores), and ships 16 200 cells of six bytes, sixteen seasons' covers of a byte, sixteen seasons' winds of four, sixteen
//! seasons' cloud bases of two and their cloud columns of six (3.46 MB): the trade wind east of the coast stand blows about
//! 7 m/s from the east, the subtropics' cells hold no cloud, and the sea's cumulus stand some 430 m over the water.

use crate::BodyDefinition;
use crate::artifact::{Artifact, DRY_M, FACIES_SHIFT};
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::seasons::chain::{CLIMATE_ROWS, SeasonState, seasonal_climate};
use crate::solve::{FACIES_SEA, SolveWords, WORD_FLAG_TIDALLY_LOCKED, Z_STEPS_PER_M};

/// The surface wind's version word: a reader refuses any other.
pub const SEA_WIND_VERSION: u32 = 15;

/// The kelvin a season's surface-air byte counts from (ruling B220): 173 K to 428 K in whole kelvin, every climate a plant
/// or an ice sheet reads inside it.
pub const SEASON_T_BASE_K: i64 = 173;

/// ★ THE YEAR'S SURFACE WIND of each cell of the climate grid (`crate::seasons::grid::ClimateGrid` of [`SeaWind::rows`]
/// latitude bands over the body's radius), whole centimetres a second: the mean of the seasons' winds east and north,
/// and the mean of their speeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeaWind {
    /// The climate grid's latitude bands.
    pub rows: u32,
    /// The year's mean wind toward the east, cm/s, per cell.
    pub east_cms: Vec<i16>,
    /// The year's mean wind toward the north, cm/s, per cell.
    pub north_cms: Vec<i16>,
    /// The year's mean wind speed, cm/s, per cell.
    pub speed_cms: Vec<u16>,
    /// The seasons the cover holds (the chain's, in their order through the year).
    pub seasons: u32,
    /// ★ EACH SEASON'S CLOUD COVER per cell, in 255ths, season after season (`seasons · cells` bytes).
    pub cover: Vec<u8>,
    /// ★ EACH SEASON'S WIND per cell east and north, whole cm/s, season after season (`seasons · cells` words each; ruling
    /// B156).
    pub season_east_cms: Vec<i16>,
    pub season_north_cms: Vec<i16>,
    /// ★ THE SYNOPTIC SCALE, whole metres (ruling B159): the deformation radius at 45° of the body's mean air; nought for
    /// none.
    pub synoptic_m: u32,
    /// ★ EACH SEASON'S CLOUD BASE per cell, whole metres over the cell's ground, season after season (`seasons · cells`
    /// words; ruling B161).
    pub season_base_m: Vec<u16>,
    /// ★ EACH SEASON'S CLOUD COLUMN per cell, whole metres, season after season (`seasons · cells` words each; ruling B162):
    /// the bases' spread (one standard deviation), the clouds' depth over their condensation level, the tops' spread.
    pub season_spread_m: Vec<u16>,
    pub season_depth_m: Vec<u16>,
    pub season_top_spread_m: Vec<u16>,
    /// ★ EACH SEASON'S SURFACE AIR per cell at the sea's level, whole kelvin over [`SEASON_T_BASE_K`], season after season
    /// (`seasons · cells` bytes; ruling B220).
    pub season_t_k: Vec<u8>,
    /// ★ EACH SEASON'S SUNLIGHT REACHING THE SURFACE per cell, whole W/m², season after season (`seasons · cells` words;
    /// ruling B220).
    pub season_sun_w_m2: Vec<u16>,
    /// ★ EACH CELL'S SURFACE HUMIDITY, the energy balance's, in 255ths (`cells` bytes; ruling B220).
    pub rh: Vec<u8>,
    /// ★ EACH SEASON'S SHARE OF ITS CELL'S YEAR OF RAIN AND OF POTENTIAL EVAPORATION, in 255ths, season after season
    /// (`seasons · cells` bytes each; ruling B221) — a reader takes each season's share of the bytes' own sum.
    pub season_rain_share: Vec<u8>,
    pub season_pet_share: Vec<u8>,
    /// ★ EACH SEASON'S CLOUDS' ADIABATIC FRACTION per cell, in 255ths, season after season (`seasons · cells` bytes; ruling
    /// B420): the water the clouds keep over the adiabatic (`crate::seasons::cloud_heights::CloudColumn::adiabatic`).
    pub season_adiabatic: Vec<u8>,
}

impl SeaWind {
    /// ★ THE YEAR'S MEAN COVER of each cell, nought to one (the seasons' mean); `None` with no season held.
    #[must_use]
    pub fn year_cover(&self) -> Option<Vec<f32>> {
        let n = self.east_cms.len();
        let seasons = self.seasons as usize;
        if seasons == 0 || self.cover.len() != seasons * n {
            return None;
        }
        Some(
            (0..n)
                .map(|c| {
                    (0..seasons)
                        .map(|s| f32::from(self.cover[s * n + c]))
                        .sum::<f32>()
                        / (255.0 * seasons as f32)
                })
                .collect(),
        )
    }
}

/// ★ WHETHER A WORLD HAS A SEA'S WIND: the seasons' chain runs on its body (air with a day of its own, not star-locked —
/// the solve's own climate source) and its stored world holds a sea. The one rule the shard reads to wait for it and
/// [`sea_wind`] reads to compute it.
#[must_use]
pub fn blows(words: &SolveWords, artifact: &Artifact) -> bool {
    let air = words.p_surf_pa.is_some_and(|p| p > 0) & words.day_s.is_some();
    let locked = words.flags & WORD_FLAG_TIDALLY_LOCKED != 0;
    air & !locked & (artifact.sea_m != DRY_M)
}

/// ★ THE SEA'S WIND of `artifact`, a body's stored world: `None` where the world has none ([`blows`]).
#[must_use]
pub fn sea_wind(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &SolveWords,
    artifact: &Artifact,
    threads: usize,
) -> Option<SeaWind> {
    climate_of(body, lattice, words, artifact, threads).map(|(wind, _)| wind)
}

/// ★ ONE RUN OF THE CHAIN ON THE STORED WORLD (rulings B109, B220): its stored ground, its connected ocean, its sea's level;
/// `None` where the world has no wind ([`blows`]). [`climate_of`] reads the record from it; a bench reads its seasons.
#[must_use]
pub fn stored_chain(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &SolveWords,
    artifact: &Artifact,
    threads: usize,
) -> Option<SeasonState> {
    if !blows(words, artifact) {
        return None;
    }
    // The stored ground in the solve's sixteenths, the connected ocean from the rows' own facies, the sea's level.
    let z: Vec<i32> = artifact
        .rows
        .iter()
        .map(|r| i32::from(r.z_m) * Z_STEPS_PER_M)
        .collect();
    let ocean: Vec<bool> = artifact
        .rows
        .iter()
        .map(|r| (r.receiver_facies >> FACIES_SHIFT) & FACIES_SEA != 0)
        .collect();
    let sea = crate::climate::SeaView {
        level: i32::from(artifact.sea_m) * Z_STEPS_PER_M,
        ocean: &ocean,
    };
    let mut state = SeasonState::new(lattice, threads);
    let _ = seasonal_climate(body, lattice, words, &z, Some(sea), threads, &mut state);
    Some(state)
}

/// ★ THE STORED WORLD'S CLIMATE (rulings B109, B147): the sea's wind that ships and, from the same one run of the chain,
/// each season's air by latitude ([`SeasonRows`]) that the planet's shard keeps for its storms; `None` where the world has
/// no wind ([`blows`]).
#[must_use]
pub fn climate_of(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &SolveWords,
    artifact: &Artifact,
    threads: usize,
) -> Option<(SeaWind, SeasonRows)> {
    let state = stored_chain(body, lattice, words, artifact, threads)?;
    let mut wind = quantised(CLIMATE_ROWS as u32, &state.last_wind);
    wind.seasons = state.last_season_saturation.len() as u32;
    // ★ B156: each season's own wind, the cells' law plus the heated winds' departures, as the year's columns are written.
    wind.season_east_cms = state
        .last_season_winds
        .iter()
        .flat_map(|w| sum(&w.cell_east, &w.dep_east).into_iter().map(whole_cms))
        .collect();
    wind.season_north_cms = state
        .last_season_winds
        .iter()
        .flat_map(|w| sum(&w.cell_north, &w.dep_north).into_iter().map(whole_cms))
        .collect();
    // ★ B159: the synoptic scale of the body's mean air under its told spin (the chain's own `Ω`).
    let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI)
        / Gf::from_i64(i64::from(words.day_s.unwrap_or(0).max(1)));
    wind.synoptic_m = crate::seasons::wind::synoptic_radius_of(
        &crate::seasons::balance::balance_words(body, words),
        omega,
        lattice.radius_m(),
    )
    .map_or(0, |l| u32::try_from(l.to_i64_floor()).unwrap_or(u32::MAX));
    wind.cover = covers(
        &state
            .last_season_air
            .iter()
            .map(|air| air.rain.clone())
            .collect::<Vec<_>>(),
    );
    wind.season_base_m = cloud_bases(body, words, &state);
    // ★ B162: each season's cloud column by the boundary layer's laws.
    let ([spread, depth, top_spread], adiabatic) =
        crate::seasons::cloud_heights::columns(body, words, lattice, &state, threads);
    wind.season_spread_m = spread;
    wind.season_depth_m = depth;
    wind.season_top_spread_m = top_spread;
    wind.season_adiabatic = adiabatic;
    // ★ B220: each season's surface air at the sea's level, the plants' climate's one input from the chain.
    wind.season_t_k = state
        .last_season_air
        .iter()
        .flat_map(|air| {
            air.t_k.iter().map(|&t| {
                ((t + Gf::HALF).to_i64_floor() - SEASON_T_BASE_K).clamp(0, i64::from(u8::MAX)) as u8
            })
        })
        .collect();
    // ★ B220: each season's sunlight at the surface (the kept sunlight's downward share at the surface) and each cell's
    // humidity, the plants' light and the air's dryness.
    let down = Gf::from_f64(
        crate::seasons::vapour::SURFACE_SW_DOWN_SHARE / crate::seasons::vapour::SURFACE_SW_SHARE,
    );
    wind.season_sun_w_m2 = state
        .last_season_air
        .iter()
        .flat_map(|air| {
            air.sunlit_w_m2.iter().map(move |&s| {
                ((s * down + Gf::HALF).to_i64_floor()).clamp(0, i64::from(u16::MAX)) as u16
            })
        })
        .collect();
    wind.rh = state
        .last_rh
        .iter()
        .map(|&r| ((r * Gf::from_i64(255) + Gf::HALF).to_i64_floor()).clamp(0, 255) as u8)
        .collect();
    // ★ B221: each season's share of its cell's year of rain and of potential evaporation.
    let air = &state.last_season_air;
    wind.season_rain_share = season_shares(&air.iter().map(|a| &a.rain).collect::<Vec<_>>());
    wind.season_pet_share = season_shares(&air.iter().map(|a| &a.pet).collect::<Vec<_>>());
    Some((wind, season_rows(&state, CLIMATE_ROWS)))
}

/// ★ EACH SEASON'S SHARE OF ITS CELL'S YEAR of one of the seasons' fields (ruling B221: the rain, the potential
/// evaporation; `fields` season by season, each per cell), in 255ths, season after season; a cell with none of it holds
/// nought every season.
fn season_shares(fields: &[&Vec<Gf>]) -> Vec<u8> {
    let cells = fields.first().map_or(0, |f| f.len());
    let years: Vec<Gf> = (0..cells)
        .map(|c| {
            fields
                .iter()
                .fold(Gf::ZERO, |y, f| y + f[c].greater(Gf::ZERO))
        })
        .collect();
    fields
        .iter()
        .flat_map(|f| {
            (0..cells).map(|c| {
                if years[c] > Gf::ZERO {
                    ((f[c].greater(Gf::ZERO) / years[c] * Gf::from_i64(255) + Gf::HALF)
                        .to_i64_floor())
                    .clamp(0, 255) as u8
                } else {
                    0
                }
            })
        })
        .collect()
}

/// ★ EACH SEASON'S CLOUD BASE per cell (ruling B161), whole metres over the cell's ground: the season's surface air at the
/// cell's ground (its sea-level temperature less the lapse over the ground's height, the body's sea-level pressure by the
/// barometric law over the mean of the two temperatures) with the energy balance's surface humidity, lifted to its
/// condensation level ([`crate::seasons::condensation::condensation_level_m`]), held inside its word.
fn cloud_bases(body: &BodyDefinition, words: &SolveWords, state: &SeasonState) -> Vec<u16> {
    let g = Gf::from_i64(i64::from(body.facts().gravity_mm_s2)) / Gf::from_i64(1_000);
    let lapse = crate::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8);
    let p_sea = crate::seasons::balance::balance_words(body, words).p_surf_pa;
    let r_dry = Gf::from_f64(287.04);
    state
        .last_season_air
        .iter()
        .flat_map(|air| {
            air.t_k
                .iter()
                .zip(&state.last_height_m)
                .zip(&state.last_rh)
                .map(move |((&t0, &h), &rh)| {
                    let t = t0 - lapse * h;
                    let p = p_sea * (-(g * h) / (r_dry * Gf::HALF * (t0 + t))).exp();
                    let base = crate::seasons::condensation::condensation_level_m(p, t, rh, g);
                    (base + Gf::HALF)
                        .to_i64_floor()
                        .clamp(0, i64::from(u16::MAX)) as u16
                })
        })
        .collect()
}

/// The season rows' version word: a reader refuses any other.
pub const SEASON_ROWS_VERSION: u32 = 1;

/// ★ EACH SEASON'S AIR BY LATITUDE (ruling B147; the weather design §17 W2.1): the zonal means of the chain's surface air on
/// the climate grid's equal-angle rows (row 0 the southernmost), season after season in the chain's order through the year
/// — the temperature in millikelvin and the wind east and north in millimetres a second. SERVER-PRIVATE: the planet's storms
/// read it; it never crosses (the shipped record is [`SeaWind`]).
///
/// **Example.** The home planet's northern winter: its row at 55° N about 255 K with a westerly of a few metres a second, its
/// equator about 300 K — the gradient its storms grow on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeasonRows {
    /// The climate grid's rows.
    pub rows: u32,
    /// The seasons through the year.
    pub seasons: u32,
    /// Each season's rows' mean temperature, mK (`seasons · rows` words).
    pub t_mk: Vec<i32>,
    /// Each season's rows' mean wind toward the east, mm/s.
    pub east_mms: Vec<i32>,
    /// Each season's rows' mean wind toward the north, mm/s.
    pub north_mms: Vec<i32>,
}

impl SeasonRows {
    /// The bytes the store keeps: the version, the rows, the seasons, then the three columns, little-endian.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(12 + 12 * self.t_mk.len());
        b.extend_from_slice(&SEASON_ROWS_VERSION.to_le_bytes());
        b.extend_from_slice(&self.rows.to_le_bytes());
        b.extend_from_slice(&self.seasons.to_le_bytes());
        for column in [&self.t_mk, &self.east_mms, &self.north_mms] {
            for v in column {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        b
    }

    /// The rows out of [`SeasonRows::to_bytes`]'s form; `None` for another version or a short or long record.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<SeasonRows> {
        let word = |i: usize| -> Option<u32> {
            Some(u32::from_le_bytes(
                b.get(4 * i..4 * i + 4)?.try_into().ok()?,
            ))
        };
        let (rows, seasons) = (word(1)?, word(2)?);
        let n = rows as usize * seasons as usize;
        if (word(0)? != SEASON_ROWS_VERSION) | (b.len() != 12 + 12 * n) {
            return None;
        }
        let column = |k: usize| -> Vec<i32> {
            b[12 + 4 * n * k..12 + 4 * n * (k + 1)]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        Some(SeasonRows {
            rows,
            seasons,
            t_mk: column(0),
            east_mms: column(1),
            north_mms: column(2),
        })
    }
}

/// A field's mean over each of `rows` equal rows (row-major), in `scale`ths of its unit, rounded to the nearest.
fn zonal_means(field: &[Gf], rows: usize, scale: i64) -> Vec<i32> {
    let cols = field.len().div_euclid(rows);
    (0..rows)
        .map(|r| {
            let sum = field[r * cols..(r + 1) * cols]
                .iter()
                .fold(Gf::ZERO, |acc, &v| acc + v);
            (sum / Gf::from_i64(cols as i64) * Gf::from_i64(scale) + Gf::HALF).to_i64_floor() as i32
        })
        .collect()
}

/// Each season's zonal means off the chain's last run on `rows` climate rows, rounded to the nearest whole unit.
#[must_use]
pub fn season_rows(state: &SeasonState, rows: usize) -> SeasonRows {
    let mean_rows = |field: &[Gf], scale: i64| zonal_means(field, rows, scale);
    SeasonRows {
        rows: rows as u32,
        seasons: state.last_season_air.len() as u32,
        t_mk: state
            .last_season_air
            .iter()
            .flat_map(|air| mean_rows(&air.t_k, 1_000))
            .collect(),
        east_mms: state
            .last_season_winds
            .iter()
            .flat_map(|w| mean_rows(&sum(&w.cell_east, &w.dep_east), 1_000))
            .collect(),
        north_mms: state
            .last_season_winds
            .iter()
            .flat_map(|w| mean_rows(&sum(&w.cell_north, &w.dep_north), 1_000))
            .collect(),
    }
}

/// Each season's cover in 255ths from its rain per cell (kg/m²/s), rounded to the nearest, season after season.
fn covers(rain: &[Vec<Gf>]) -> Vec<u8> {
    rain.iter()
        .flat_map(|season| {
            season.iter().map(|&r| {
                (crate::seasons::cover::convective_cover(r) * Gf::from_i64(255) + Gf::HALF)
                    .to_i64_floor()
                    .clamp(0, 255) as u8
            })
        })
        .collect()
}

/// A season's wind: the cells' law and the heated winds' departures, cell by cell.
fn sum(a: &[Gf], b: &[Gf]) -> Vec<Gf> {
    a.iter().zip(b).map(|(x, y)| *x + *y).collect()
}

/// A wind in whole cm/s, rounded to the nearest, held inside its word.
fn whole_cms(v: Gf) -> i16 {
    (v * Gf::from_i64(100) + Gf::HALF)
        .to_i64_floor()
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

/// The year's winds in whole cm/s, rounded to the nearest, held inside their words.
fn quantised(rows: u32, wind: &[[Gf; 3]]) -> SeaWind {
    let cms = |v: Gf| (v * Gf::from_i64(100) + Gf::HALF).to_i64_floor();
    SeaWind {
        rows,
        east_cms: wind.iter().map(|w| whole_cms(w[0])).collect(),
        north_cms: wind.iter().map(|w| whole_cms(w[1])).collect(),
        speed_cms: wind
            .iter()
            .map(|w| cms(w[2]).clamp(0, i64::from(u16::MAX)) as u16)
            .collect(),
        seasons: 0,
        cover: Vec::new(),
        season_east_cms: Vec::new(),
        season_north_cms: Vec::new(),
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
    }
}

impl SeaWind {
    /// The bytes the store keeps and the wire carries: the version, the rows, the cell count, the seasons, then the three
    /// wind columns, little-endian, the seasons' covers, the seasons' winds east then north, the synoptic scale, the
    /// seasons' cloud bases and their cloud columns (the bases' spread, the depth, the tops' spread), the seasons' surface
    /// air, the seasons' sunlight at the surface, the cells' humidity, the seasons' shares of the rain and of the potential
    /// evaporation, the seasons' clouds' adiabatic fractions.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.east_cms.len();
        let mut b = Vec::with_capacity(16 + 6 * n + self.cover.len());
        b.extend_from_slice(&SEA_WIND_VERSION.to_le_bytes());
        b.extend_from_slice(&self.rows.to_le_bytes());
        b.extend_from_slice(&(n as u32).to_le_bytes());
        b.extend_from_slice(&self.seasons.to_le_bytes());
        for v in &self.east_cms {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.north_cms {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.speed_cms {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.cover);
        for v in self.season_east_cms.iter().chain(&self.season_north_cms) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.synoptic_m.to_le_bytes());
        for v in self
            .season_base_m
            .iter()
            .chain(&self.season_spread_m)
            .chain(&self.season_depth_m)
            .chain(&self.season_top_spread_m)
        {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.season_t_k);
        for v in &self.season_sun_w_m2 {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&self.rh);
        b.extend_from_slice(&self.season_rain_share);
        b.extend_from_slice(&self.season_pet_share);
        b.extend_from_slice(&self.season_adiabatic);
        b
    }

    /// The wind out of [`SeaWind::to_bytes`]'s form; `None` for another version or a short or long record.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<SeaWind> {
        let word = |i: usize| -> Option<u32> {
            Some(u32::from_le_bytes(
                b.get(4 * i..4 * i + 4)?.try_into().ok()?,
            ))
        };
        let n = word(2)? as usize;
        let seasons = word(3)?;
        let m = seasons as usize * n;
        if (word(0)? != SEA_WIND_VERSION) | (b.len() != 20 + 7 * n + 19 * m) {
            return None;
        }
        let words = |from: usize| -> Vec<i16> {
            b[from..from + 2 * m]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let unsigned = |from: usize| -> Vec<u16> {
            b[from..from + 2 * m]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let column = |k: usize| -> Vec<[u8; 2]> {
            b[16 + 2 * n * k..16 + 2 * n * (k + 1)]
                .chunks_exact(2)
                .map(|c| [c[0], c[1]])
                .collect()
        };
        Some(SeaWind {
            rows: word(1)?,
            east_cms: column(0).into_iter().map(i16::from_le_bytes).collect(),
            north_cms: column(1).into_iter().map(i16::from_le_bytes).collect(),
            speed_cms: column(2).into_iter().map(u16::from_le_bytes).collect(),
            seasons,
            cover: b[16 + 6 * n..16 + 6 * n + m].to_vec(),
            season_east_cms: words(16 + 6 * n + m),
            season_north_cms: words(16 + 6 * n + 3 * m),
            synoptic_m: u32::from_le_bytes(
                b[16 + 6 * n + 5 * m..20 + 6 * n + 5 * m].try_into().ok()?,
            ),
            season_base_m: unsigned(20 + 6 * n + 5 * m),
            season_spread_m: unsigned(20 + 6 * n + 7 * m),
            season_depth_m: unsigned(20 + 6 * n + 9 * m),
            season_top_spread_m: unsigned(20 + 6 * n + 11 * m),
            season_t_k: b[20 + 6 * n + 13 * m..20 + 6 * n + 14 * m].to_vec(),
            season_sun_w_m2: unsigned(20 + 6 * n + 14 * m),
            rh: b[20 + 6 * n + 16 * m..20 + 7 * n + 16 * m].to_vec(),
            season_rain_share: b[20 + 7 * n + 16 * m..20 + 7 * n + 17 * m].to_vec(),
            season_pet_share: b[20 + 7 * n + 17 * m..20 + 7 * n + 18 * m].to_vec(),
            season_adiabatic: b[20 + 7 * n + 18 * m..20 + 7 * n + 19 * m].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE WIND'S BYTES ROUND-TRIP, and a record of another version or length is refused.
    ///
    /// **Example.** Three cells of the trades: east −700 cm/s, north 50, speed 720; read back word for word.
    #[test]
    fn the_winds_bytes_round_trip_and_a_wrong_record_is_refused() {
        let w = SeaWind {
            rows: 90,
            east_cms: vec![-700, 0, 300],
            north_cms: vec![50, -20, 0],
            speed_cms: vec![720, 30, 310],
            seasons: 2,
            cover: vec![0, 128, 255, 255, 0, 64],
            season_east_cms: vec![-650, 10, 280, -720, -15, 330],
            season_north_cms: vec![40, -25, 5, 60, -10, -5],
            synoptic_m: 4_321_000,
            season_base_m: vec![430, 1_600, 2_800, 425, 1_550, 2_900],
            season_spread_m: vec![40, 130, 0, 55, 90, 12],
            season_depth_m: vec![214, 2_400, 25, 600, 5_450, 75],
            season_top_spread_m: vec![0, 900, 0, 0, 1_200, 98],
            season_t_k: vec![127, 100, 80, 115, 96, 70],
            season_sun_w_m2: vec![250, 180, 0, 310, 1_200, 5],
            rh: vec![204, 60, 0],
            season_rain_share: vec![200, 128, 0, 55, 127, 0],
            season_pet_share: vec![100, 120, 255, 155, 135, 0],
            season_adiabatic: vec![255, 200, 128, 255, 90, 0],
        };
        let b = w.to_bytes();
        assert_eq!(b.len(), 16 + 18 + 6 + 24 + 4 + 12 + 36 + 6 + 12 + 3 + 12 + 6);
        assert_eq!(SeaWind::from_bytes(&b), Some(w));
        assert_eq!(SeaWind::from_bytes(&b[..b.len() - 1]), None);
        let mut other = b.clone();
        other[0] = 1;
        assert_eq!(SeaWind::from_bytes(&other), None);
        assert_eq!(SeaWind::from_bytes(&b[..8]), None);
        assert_eq!(SeaWind::from_bytes(&b[..14]), None);
    }

    /// ★ THE YEAR'S COVER is the seasons' mean in whole parts; a record with no season, or a short cover, holds none.
    #[test]
    fn the_season_rows_round_trip_and_a_wrong_record_is_refused() {
        let r = SeasonRows {
            rows: 2,
            seasons: 2,
            t_mk: vec![250_000, 300_000, 260_000, 299_000],
            east_mms: vec![-3_000, 7_500, 0, 1],
            north_mms: vec![10, -10, 20, -20],
        };
        let b = r.to_bytes();
        assert_eq!(SeasonRows::from_bytes(&b), Some(r.clone()));
        assert_eq!(SeasonRows::from_bytes(&b[..b.len() - 1]), None);
        let mut other = b.clone();
        other[0] = 9;
        assert_eq!(SeasonRows::from_bytes(&other), None);
        assert_eq!(SeasonRows::from_bytes(&[1, 2]), None);
    }

    #[test]
    fn a_rows_mean_is_its_cells_mean() {
        let field: Vec<Gf> = [250.0, 252.0, 254.0, 300.0, 301.0, 302.5]
            .iter()
            .map(|&v| Gf::from_f64(v))
            .collect();
        assert_eq!(zonal_means(&field, 2, 1_000), vec![252_000, 301_167]);
    }

    #[test]
    fn the_years_cover_is_the_seasons_mean() {
        let mut w = SeaWind {
            rows: 90,
            east_cms: vec![0, 0],
            north_cms: vec![0, 0],
            speed_cms: vec![0, 0],
            seasons: 2,
            cover: vec![0, 255, 255, 255],
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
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
        assert_eq!(w.year_cover(), Some(vec![0.5, 1.0]));
        w.cover.pop();
        assert_eq!(w.year_cover(), None);
        w.seasons = 0;
        w.cover.clear();
        assert_eq!(w.year_cover(), None);
    }

    /// ★ EACH SEASON'S SHARE OF ITS CELL'S YEAR (ruling B221): a cell's four seasons of rain 1, 1, 2 and 0 hold 64, 64, 128
    /// and 0 of 255; a cell with no rain nought every season; a negative season's rate counts as none.
    #[test]
    fn each_seasons_share_of_its_cells_year() {
        let g = Gf::from_f64;
        let seasons = [
            vec![g(1.0), g(0.0)],
            vec![g(1.0), g(-1.0)],
            vec![g(2.0), g(0.0)],
            vec![g(0.0), g(0.0)],
        ];
        let shares = season_shares(&seasons.iter().collect::<Vec<_>>());
        assert_eq!(shares, vec![64, 0, 64, 0, 128, 0, 0, 0]);
        assert_eq!(season_shares(&[]), Vec::<u8>::new());
    }

    /// ★ EACH SEASON'S COVER BY THE LAW, in 255ths, season after season.
    #[test]
    fn the_covers_follow_the_law_season_by_season() {
        let per_day = |mm: f64| Gf::from_f64(mm / 86_400.0);
        let c = covers(&[
            vec![per_day(0.0), per_day(1.0e4)],
            vec![per_day(1.0), per_day(0.1)],
        ]);
        let one_mm =
            (crate::seasons::cover::convective_cover(per_day(1.0)).to_f64() * 255.0).round() as u8;
        assert_eq!(c, vec![0, 204, one_mm, 0]);
    }

    /// ★ THE YEAR'S WIND IN WHOLE cm/s: rounded to the nearest and held inside its word.
    #[test]
    fn the_wind_is_rounded_to_whole_centimetres_and_held_in_its_word() {
        let w = quantised(
            90,
            &[
                [Gf::from_f64(-7.004), Gf::from_f64(0.506), Gf::from_f64(7.2)],
                [Gf::from_f64(1e4), Gf::from_f64(-1e4), Gf::from_f64(1e4)],
            ],
        );
        assert_eq!(w.east_cms, vec![-700, i16::MAX]);
        assert_eq!(w.north_cms, vec![51, i16::MIN]);
        assert_eq!(w.speed_cms, vec![720, u16::MAX]);
    }
}
