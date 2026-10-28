//! ★ THE BODY'S LIVE WEATHER ON ITS SHARD (rulings B147, B148; the weather design §3.7, §17 W2.2): every weather step the
//! shard asks its weather source for the storms alive now, in its season now, on its body turning as its parent tells it —
//! and holds the list for the lane (WA1) and the stamp. The sim never names the weather's laws: the composition root
//! injects the source ([`WeatherSource`]), as it injects the field and the ground.
//!
//! - **The season** is the almanac's (the star in this body's own sky off its told row): its angle along the year from the
//!   declination, its rate and the told tilt ([`vd_core::almanac::Sun::season_angle`]).
//! - **The spin** is the told turn's rate (B137 Q1: read from the parent, never generated).
//! - **A stale reading is refused** (SL1 clause 6): an almanac older than one weather step, or no told turn, and the step
//!   waits — counted and said once.
//!
//! **Example.** The home planet's shard, told its row each tick, steps its weather every ten seconds: the season's angle
//! 253°, its spin 2.42 × 10⁻⁵ rad/s; the source answers the storms alive now.

use std::collections::BTreeMap;

use super::StubStats;
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use vd_core::NodeId;
use vd_core::ids::UniverseTick;
use vd_core::pose::RealmId;
use vd_wire::channels::{BulkMsg, WeatherStatement, WeatherSystem, WeatherUnits};
use vd_wire::session_flow::BulkAudience;

/// One storm system as the shard holds it (the source's answer, before the lane's grids).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherRow {
    /// Its identity, stable over its life.
    pub id: u64,
    /// A low (`true`) or a high.
    pub low: bool,
    /// Its centre's latitude and longitude in the body's own axes, radians.
    pub lat: f64,
    pub lon: f64,
    /// Its radius, metres.
    pub radius_m: f64,
    /// Its central pressure against its surroundings', Pa.
    pub dp_pa: f64,
    /// Its drift east and north, m/s.
    pub drift_east_ms: f64,
    pub drift_north_ms: f64,
    /// Its strength on its life's curve, nought to one.
    pub strength: f64,
}

/// ★ THE WEATHER SOURCE the composition root injects: the body's storms by its laws and its secret epoch.
pub trait WeatherProvider: Send + Sync {
    /// The weather step, seconds (an operational number of the composition root's one config).
    fn step_s(&self) -> f64;
    /// The generation of the body's weather epoch: it changes when the epoch does (a lost store), never otherwise.
    fn generation(&self) -> u32;
    /// The storms alive at `now_s` (seconds since the universe's epoch) in the season `season_angle` (radians along the
    /// year), moving at `season_rate` (rad/s), on a body turning at `spin_radps`.
    fn storms(
        &mut self,
        now_s: f64,
        season_angle: f64,
        season_rate: f64,
        spin_radps: f64,
    ) -> Vec<WeatherRow>;
}

/// The injected source: `None` until the body's weather is armed (a body with no air, a body still solving, a rig).
#[derive(Resource, Default)]
pub struct WeatherSource(pub Option<Box<dyn WeatherProvider>>);

impl std::fmt::Debug for WeatherSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeatherSource")
            .field("armed", &self.0.is_some())
            .finish()
    }
}

/// ★ THE LIST THE SHARD HOLDS: its storms at the last weather step, the step's instant and the season it was read in.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct WeatherList {
    /// The last step's tick; `None` before the first.
    pub at: Option<UniverseTick>,
    /// The epoch's generation and the step's index (its start over the step's length).
    pub generation: u32,
    pub step: u64,
    /// The season's angle it was read in, radians.
    pub season_angle: f64,
    /// The storms alive then, sorted by id.
    pub rows: Vec<WeatherRow>,
}

/// ★ THE SYSTEM, each synced tick: when a weather step is due, read the season off the almanac and the spin off the told
/// turn and ask the source for the storms; a stale almanac or no told turn waits, counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_weather(
    clock: Res<ClockSample>,
    config: Res<super::StubConfig>,
    almanac: Res<super::almanac::Almanac>,
    turn: Res<super::drive::FrameTurn>,
    told: Res<super::told::ToldCharter>,
    mut source: ResMut<WeatherSource>,
    mut list: ResMut<WeatherList>,
    mut stats: ResMut<StubStats>,
) {
    let Some(provider) = source.0.as_mut() else {
        return;
    };
    let tick_hz = 1.0 / config.tick_dt_s;
    let now_s = vd_core::kinematics::secs_since_epoch(clock.universe_tick.0, tick_hz);
    let step_s = provider.step_s();
    let due = list
        .at
        .is_none_or(|at| now_s - vd_core::kinematics::secs_since_epoch(at.0, tick_hz) >= step_s);
    if !due {
        return;
    }
    // The season off the almanac — refused when older than one step — and the told tilt; the spin off the told turn.
    let fresh = almanac
        .0
        .filter(|(_, at)| now_s - vd_core::kinematics::secs_since_epoch(at.0, tick_hz) <= step_s);
    let tilt_cos = told
        .0
        .as_ref()
        .and_then(|h| h.charter.obliquity_cos_q1024)
        .map(|q| f64::from(q) / 1_024.0);
    let season = fresh
        .zip(tilt_cos)
        .and_then(|((sun, _), c)| sun.season_angle(c).map(|l| (l, sun.orbit_rate)));
    let (Some((season_angle, season_rate)), Some(spin)) = (season, turn.0.map(|w| w.length()))
    else {
        stats.weather_waits += 1;
        return;
    };
    list.rows = provider.storms(now_s, season_angle, season_rate, spin);
    list.at = Some(clock.universe_tick);
    list.generation = provider.generation();
    list.step = (now_s / step_s).floor() as u64;
    list.season_angle = season_angle;
    stats.weather_steps += 1;
}

/// ★ THE GATEWAYS' WANTS of this beat (`GatewayToShard::WeatherWant`): by asking gateway, the generation and step it holds.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct WeatherWants(pub BTreeMap<NodeId, Option<(u32, u64)>>);

/// ★ THE WANT ARRIVES: recorded for this realm (a newer want from the same gateway replaces the older), refused and counted
/// for any other.
pub(crate) fn on_weather_want(
    from: NodeId,
    realm: RealmId,
    held: Option<(u32, u64)>,
    own: RealmId,
    wants: &mut WeatherWants,
    stats: &mut StubStats,
) {
    if realm != own {
        stats.weather_wants_foreign += 1;
        return;
    }
    wants.0.insert(from, held);
    stats.weather_wants_received += 1;
}

/// ★ THE STATEMENT of the list's last step, on the body's grids read off its told charter; `None` before the first step or
/// with no air in the charter. A system outside its field is left out and counted (a defect, never clipped).
fn statement(
    realm: RealmId,
    list: &WeatherList,
    units: &WeatherUnits,
    stats: &mut StubStats,
) -> Option<WeatherStatement> {
    let at = list.at?;
    let systems = list
        .rows
        .iter()
        .filter_map(|r| {
            let dir = [
                r.lat.cos() * r.lon.cos(),
                r.lat.cos() * r.lon.sin(),
                r.lat.sin(),
            ];
            let written = WeatherSystem::written(
                units,
                r.id,
                r.low,
                dir,
                r.radius_m,
                r.dp_pa,
                [r.drift_east_ms, r.drift_north_ms],
                r.strength,
            );
            if written.is_none() {
                stats.weather_rows_refused += 1;
                tracing::error!(
                    id = r.id,
                    ?r,
                    "a storm system outside its body's grids: left out of the statement"
                );
            }
            written
        })
        .collect();
    Some(WeatherStatement {
        realm,
        generation: list.generation,
        step: list.step,
        at,
        systems,
    })
}

/// ★ THE ANSWER, each tick after the inbound: to every gateway that wanted this beat, the list's last statement when it is
/// newer than what the gateway holds — on the realm audience, once; nothing kept of who asked.
#[allow(clippy::too_many_arguments)]
pub(crate) fn answer_weather_wants(
    config: Res<super::StubConfig>,
    authority: Res<super::RealmAuthority>,
    told: Res<super::told::ToldCharter>,
    list: Res<WeatherList>,
    mut wants: ResMut<WeatherWants>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    if wants.0.is_empty() {
        return;
    }
    let asked = std::mem::take(&mut wants.0);
    let (Some(realm_fence), Some(units)) = (
        authority.0,
        told.0.as_ref().and_then(|h| WeatherUnits::of(&h.charter)),
    ) else {
        return;
    };
    let Some(stated) = statement(config.realm, &list, &units, &mut stats) else {
        return;
    };
    let bytes = postcard::to_allocvec(&BulkMsg::WeatherStatement(stated.clone()))
        .expect("closed wire enums serialize infallibly");
    for (gateway, held) in asked {
        let newer = held
            .is_none_or(|(generation, step)| generation != stated.generation || step < stated.step);
        if newer {
            super::artifact_ship::push_bulk(
                &mut outbox,
                gateway,
                realm_fence,
                BulkAudience::Realm(config.realm),
                crate::io::bytes(bytes.clone()),
            );
            stats.weather_statements_sent += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_system_outside_its_grids_is_left_out_and_counted() {
        let units = WeatherUnits {
            radius_m: 6.4e6,
            surface_pa: 1.0e5,
            wave_speed_ms: 290.0,
        };
        let row = WeatherRow {
            id: 9,
            low: false,
            lat: 0.2,
            lon: -1.0,
            radius_m: 1.0e6,
            dp_pa: 800.0,
            drift_east_ms: 5.0,
            drift_north_ms: 0.0,
            strength: 0.4,
        };
        let list = WeatherList {
            at: Some(UniverseTick(5)),
            generation: 1,
            step: 2,
            season_angle: 0.0,
            rows: vec![
                row,
                WeatherRow {
                    id: 10,
                    strength: 2.0,
                    ..row
                },
            ],
        };
        let mut stats = StubStats::default();
        let stated = statement(RealmId::Planet(1), &list, &units, &mut stats).expect("a step");
        assert_eq!(stated.systems.len(), 1);
        assert_eq!(stated.systems[0].id, 9);
        assert_eq!(stats.weather_rows_refused, 1);
        // Before the first step there is nothing to state.
        assert_eq!(
            statement(
                RealmId::Planet(1),
                &WeatherList::default(),
                &units,
                &mut stats
            ),
            None
        );
    }
}
