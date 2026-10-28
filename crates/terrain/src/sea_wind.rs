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
//! recomputes through the wind job.
//!
//! **Example.** The home planet's shard loads its stored world, runs the chain once (about twelve calls of spin-up on 14
//! cores), and ships 16 200 cells of six bytes, sixteen seasons' covers of a byte and sixteen seasons' winds of four
//! (1.39 MB): the trade wind east of the coast stand blows about 7 m/s from the east, and the subtropics' cells hold no
//! cloud.

use crate::BodyDefinition;
use crate::artifact::{Artifact, DRY_M, FACIES_SHIFT};
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::seasons::chain::{CLIMATE_ROWS, SeasonState, seasonal_climate};
use crate::solve::{FACIES_SEA, SolveWords, WORD_FLAG_TIDALLY_LOCKED, Z_STEPS_PER_M};

/// The surface wind's version word: a reader refuses any other.
pub const SEA_WIND_VERSION: u32 = 4;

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
    wind.cover = covers(
        &state
            .last_season_air
            .iter()
            .map(|air| air.rain.clone())
            .collect::<Vec<_>>(),
    );
    Some((wind, season_rows(&state, CLIMATE_ROWS)))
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
    }
}

impl SeaWind {
    /// The bytes the store keeps and the wire carries: the version, the rows, the cell count, the seasons, then the three
    /// wind columns, little-endian, the seasons' covers, and the seasons' winds east then north.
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
        if (word(0)? != SEA_WIND_VERSION) | (b.len() != 16 + 6 * n + 5 * m) {
            return None;
        }
        let words = |from: usize| -> Vec<i16> {
            b[from..from + 2 * m]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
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
        };
        let b = w.to_bytes();
        assert_eq!(b.len(), 16 + 18 + 6 + 24);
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
        };
        assert_eq!(w.year_cover(), Some(vec![0.5, 1.0]));
        w.cover.pop();
        assert_eq!(w.year_cover(), None);
        w.seasons = 0;
        w.cover.clear();
        assert_eq!(w.year_cover(), None);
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
