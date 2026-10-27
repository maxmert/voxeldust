//! ★ THE SEA'S WIND (ruling B109; the sea's look, `docs/investigation/2026-10-18/sea_light_design.md` Q2): the year's
//! surface wind of each climate cell, from the seasons' chain run once on a body's STORED ground — the planet's shard
//! computes it when it loads, keeps it beside the artifact and ships it (SL6 yes, B107 Q1). The sun's glint reads its
//! speed by Cox & Munk (1954); the waves (slice S3) read its direction. The same function on the same words gives the
//! same bytes on any number of cores (the chain joins its seasons in their order).
//!
//! ★ VERSION 2 (ruling B133, C1): the record also carries each season's CLOUD COVER per cell
//! ([`crate::seasons::cover`], Sundqvist's law on the season's column saturation), one byte a cell a season — the climate's
//! cloud fields, crossing once per solve with the record (the weather design's WA2, SL6 yes by ruling B131).
//!
//! **Example.** The home planet's shard loads its stored world, runs the chain once (about twelve calls of spin-up on 14
//! cores), and ships 16 200 cells of six bytes and sixteen seasons' covers of a byte (356 KB): the trade wind east of the
//! coast stand blows about 7 m/s from the east, and the subtropics' cells hold no cloud.

use crate::BodyDefinition;
use crate::artifact::{Artifact, DRY_M, FACIES_SHIFT};
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::seasons::chain::{CLIMATE_ROWS, SeasonState, seasonal_climate};
use crate::solve::{FACIES_SEA, SolveWords, WORD_FLAG_TIDALLY_LOCKED, Z_STEPS_PER_M};

/// The surface wind's version word: a reader refuses any other.
pub const SEA_WIND_VERSION: u32 = 2;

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
    wind.cover = covers(&state.last_season_saturation);
    Some(wind)
}

/// Each season's cover in 255ths, rounded to the nearest, season after season.
fn covers(saturation: &[Vec<Gf>]) -> Vec<u8> {
    saturation
        .iter()
        .flat_map(|season| {
            season.iter().map(|&r| {
                (crate::seasons::cover::cover_of(r) * Gf::from_i64(255) + Gf::HALF)
                    .to_i64_floor()
                    .clamp(0, 255) as u8
            })
        })
        .collect()
}

/// The year's winds in whole cm/s, rounded to the nearest, held inside their words.
fn quantised(rows: u32, wind: &[[Gf; 3]]) -> SeaWind {
    let cms = |v: Gf| (v * Gf::from_i64(100) + Gf::HALF).to_i64_floor();
    SeaWind {
        rows,
        east_cms: wind
            .iter()
            .map(|w| cms(w[0]).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16)
            .collect(),
        north_cms: wind
            .iter()
            .map(|w| cms(w[1]).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16)
            .collect(),
        speed_cms: wind
            .iter()
            .map(|w| cms(w[2]).clamp(0, i64::from(u16::MAX)) as u16)
            .collect(),
        seasons: 0,
        cover: Vec::new(),
    }
}

impl SeaWind {
    /// The bytes the store keeps and the wire carries: the version, the rows, the cell count, the seasons, then the three
    /// wind columns, little-endian, and the seasons' covers.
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
        if (word(0)? != SEA_WIND_VERSION) | (b.len() != 16 + 6 * n + seasons as usize * n) {
            return None;
        }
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
            cover: b[16 + 6 * n..].to_vec(),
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
        };
        let b = w.to_bytes();
        assert_eq!(b.len(), 16 + 18 + 6);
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
    fn the_years_cover_is_the_seasons_mean() {
        let mut w = SeaWind {
            rows: 90,
            east_cms: vec![0, 0],
            north_cms: vec![0, 0],
            speed_cms: vec![0, 0],
            seasons: 2,
            cover: vec![0, 255, 255, 255],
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
        let c = covers(&[
            vec![Gf::from_f64(0.5), Gf::ONE],
            vec![Gf::from_f64(0.8), Gf::from_f64(2.0)],
        ]);
        let mid =
            (crate::seasons::cover::cover_of(Gf::from_f64(0.8)).to_f64() * 255.0).round() as u8;
        assert_eq!(c, vec![0, 255, mid, 255]);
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
