//! ★ THE PLANET'S LIVE WEATHER ON ITS SHARD (rulings B147, B148; the weather design §3.6–§3.7, §17 W2.2): the storm list
//! (`vd_weather_shard::list`) behind the sim's weather seam (`vd_sim::stub::weather::WeatherProvider`), armed by the body's
//! facts — a told charter with air and the chain's season rows beside its world — never by a shard kind (HR3).
//!
//! - **The epoch** is drawn once, at the planet's first armed boot ever, from the entropy seam (WQ8 (a): the OS's own
//!   random source), and kept in the realm store's weather family; every later boot reads it, so a restart comes back to
//!   the same storms. It is never logged or shipped.
//! - **The air** is the told charter's: its gravity, its air's molar mass, its surface and equilibrium temperatures (the
//!   tropopause by the skin law, the design's U-W3 — measured beside Robinson & Catling's, §17.1), its scale height and
//!   its pressure; the spin is the told turn's, read each step (B137 Q1), the list built again only when it moves past the
//!   told row's own grid.
//! - **The edited storms** are the store's rows of the family's second sub-tag (no tool writes them yet).
//!
//! **Example.** The home planet's shard boots on its stored world: its epoch row is read, its 16 seasons' rows are in hand,
//! and every ten seconds the list answers the storms alive in its season now.

use vd_core::look::BodyCharter;
use vd_sim::io::{Entropy, Store};
use vd_sim::stub::built_store::{edited_storm_key, edited_storms_prefix, weather_epoch_key};
use vd_sim::stub::weather::{WeatherProvider, WeatherRow};
use vd_terrain::sea_wind::SeasonRows;
use vd_weather_shard::laws::Air;
use vd_weather_shard::list::{EditedStorm, Now, StormBody, StormKind, StormList};
use vd_weather_shard::season::tropopause_skin_m;

/// ★ THE WEATHER STEP, seconds — an operational number (the weather design §4: one statement a step; G-WEATHER-CONVERGE
/// proves its size at the census): the list's birth bucket and how often the shard asks for its storms.
pub const WEATHER_STEP_S: f64 = 10.0;

/// The planet's weather epoch: the one its store holds, or a fresh draw written to it (staged and committed); `None` when
/// the entropy source cannot answer. The flag says whether it was drawn now.
pub fn epoch_of(store: &mut dyn Store, entropy: &mut dyn Entropy) -> Option<(u64, bool)> {
    if let Some(bytes) = store.get(&weather_epoch_key())
        && let Ok(word) = <[u8; 8]>::try_from(bytes.as_ref())
    {
        return Some((u64::from_le_bytes(word), false));
    }
    let epoch = entropy.draw_u64()?;
    store.put(&weather_epoch_key(), &epoch.to_le_bytes().to_vec().into());
    store.commit();
    Some((epoch, true))
}

/// The edited storms the store holds (rows that do not read are skipped).
#[must_use]
pub fn edited_storms(store: &dyn Store) -> Vec<EditedStorm> {
    store
        .scan(&edited_storms_prefix())
        .into_iter()
        .filter_map(|(_, bytes)| EditedStorm::from_bytes(&bytes))
        .collect()
}

/// Write one edited storm (staged; the caller commits) — the owner's tool's door, none yet.
pub fn write_edited_storm(store: &mut dyn Store, storm: &EditedStorm) {
    store.put(&edited_storm_key(storm.id), &storm.to_bytes().into());
}

/// ★ THE BODY FOR ITS STORMS from its told charter, its radius and its season rows; `None` for an airless body or one
/// whose charter states no surface or no column (no weather to step). The spin is set at each step.
#[must_use]
pub fn storm_body(radius_m: f64, charter: &BodyCharter, rows: SeasonRows) -> Option<StormBody> {
    let molar_mass_kg_mol = f64::from(charter.mu_q8?) / 256.0 / 1_000.0;
    let surface_k = f64::from(charter.t_surface_mk?) / 1_000.0;
    let mut air = Air {
        radius_m,
        gravity_mps2: f64::from(charter.gravity_mm_s2) / 1_000.0,
        spin_radps: 0.0,
        molar_mass_kg_mol,
        tropopause_m: 0.0,
    };
    let lapse = vd_terrain::climate::LAPSE_MOIST_SHARE * air.gravity_mps2 / air.heat_capacity();
    air.tropopause_m = tropopause_skin_m(surface_k, f64::from(charter.t_eq_mk) / 1_000.0, lapse);
    Some(StormBody {
        air,
        rows,
        scale_height_m: f64::from(charter.scale_height_m?),
        surface_pa: f64::from(charter.p_surf_pa?),
    })
}

/// ★ THE SHARD'S WEATHER SOURCE: the storm list of its body under its epoch, built at the first step on the told spin.
pub struct ShardWeather {
    epoch: u64,
    body: StormBody,
    edited: Vec<EditedStorm>,
    list: Option<StormList>,
}

impl ShardWeather {
    /// The source of `body`'s storms under `epoch`, with the store's `edited` storms.
    #[must_use]
    pub fn new(epoch: u64, body: StormBody, edited: Vec<EditedStorm>) -> ShardWeather {
        ShardWeather {
            epoch,
            body,
            edited,
            list: None,
        }
    }
}

/// ★ THE GENERATION of an epoch: its two halves folded — a new epoch (a lost store) gives another generation, so a client
/// drops its book; the epoch itself never crosses.
#[must_use]
pub fn generation_of(epoch: u64) -> u32 {
    ((epoch >> 32) ^ epoch) as u32
}

/// The told spin's own grid: a component rounded half a picoradian per second each way, so its length moves by at most a
/// step's diagonal between two rows of one unchanged spin.
const TOLD_SPIN_GRID_RADPS: f64 =
    1.732_050_807_568_877_2 / vd_wire::intershard::TOLD_SPIN_UNITS_PER_RADPS;

impl WeatherProvider for ShardWeather {
    fn step_s(&self) -> f64 {
        WEATHER_STEP_S
    }

    fn generation(&self) -> u32 {
        generation_of(self.epoch)
    }

    fn storms(
        &mut self,
        now_s: f64,
        season_angle: f64,
        season_rate: f64,
        spin_radps: f64,
    ) -> Vec<WeatherRow> {
        let moved = self
            .list
            .as_ref()
            .is_none_or(|l| (l.body().air.spin_radps - spin_radps).abs() > TOLD_SPIN_GRID_RADPS);
        if moved {
            let mut body = self.body.clone();
            body.air.spin_radps = spin_radps;
            let mut list = StormList::new(self.epoch, WEATHER_STEP_S, body);
            list.set_edited(&self.edited);
            self.list = Some(list);
        }
        let Some(list) = self.list.as_mut() else {
            return Vec::new();
        };
        list.step(Now {
            now_s,
            season_angle,
            season_rate,
        })
        .into_iter()
        .map(|s| WeatherRow {
            id: s.id,
            low: s.kind == StormKind::Low,
            lat: s.lat,
            lon: s.lon,
            radius_m: s.radius_m,
            dp_pa: s.dp_pa,
            drift_east_ms: s.drift_east_ms,
            drift_north_ms: s.drift_north_ms,
            strength: s.strength,
        })
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_sim::io::mem::{FixedEntropy, MemStore};

    #[test]
    fn the_epoch_is_drawn_once_and_kept() {
        let mut store = MemStore::default();
        assert_eq!(epoch_of(&mut store, &mut FixedEntropy(None)), None);
        assert_eq!(
            epoch_of(&mut store, &mut FixedEntropy(Some(7))),
            Some((7, true))
        );
        // Every later boot reads it, whatever the source would draw.
        assert_eq!(
            epoch_of(&mut store, &mut FixedEntropy(Some(9))),
            Some((7, false))
        );
        // The edited storms' rows round-trip; a row that does not read is skipped.
        let storm = EditedStorm {
            id: 3,
            kind: StormKind::High,
            born_s: 1.0e9,
            lat: 0.5,
            lon: 1.0,
        };
        write_edited_storm(&mut store, &storm);
        store.put(&edited_storm_key(4), &vec![1, 2, 3].into());
        store.commit();
        assert_eq!(edited_storms(&store), vec![storm]);
    }
}
