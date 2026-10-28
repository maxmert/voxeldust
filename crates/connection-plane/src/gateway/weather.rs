//! ★ THE WEATHER'S LANE — the gateway's side (ruling B147 WA1; the weather design §4.5): the planet's live storm list
//! reaches every client that draws the planet, through this gateway alone (B88: one path), as the artifact does.
//!
//! 1. ASKS, once a beat, the shard of every drawn realm whose composed look states air (`CHARTER_FLAG_HAS_AIR`, never a
//!    star, a hull or an airless body) for its statement newer than the one held (`GatewayToShard::WeatherWant`); the
//!    shard answers only with what is newer and keeps no list of subscribers.
//! 2. KEEPS the newest statement per realm (`BulkFor { audience: Realm }`), opaque but for its header — one copy however
//!    many sessions draw the realm.
//! 3. RELAYS it, unread, to every session that draws the realm and negotiated [`WEATHER_MINOR`], once per statement
//!    (inside `ServerControlMsg::ArtifactPart`, the bulk relay every realm's bytes ride).
//! 4. FORGETS a realm's statement when no session draws the realm any more.
//!
//! **Example.** A pilot in orbit draws the home planet: each beat its shard is asked; every ten seconds a statement of
//! about a hundred bytes comes back and goes to her, and to the second pilot beside her from the same copy.

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_core::{NodeId, SessionId};
use vd_sim::io::MsgClass;
use vd_sim::runtime::OutboundBox;
use vd_wire::channels::{ServerControlMsg, WeatherStatement};
use vd_wire::session_flow::GatewayToShard;

use super::routing::{push_control, push_to_shard};
use super::{GatewaySessions, GatewayStats, SessionPhase};

/// ★ The minor a session must have negotiated to read a weather statement (`BulkMsg::WeatherStatement`, minor 44).
pub(crate) const WEATHER_MINOR: u16 = 44;

/// One realm's newest statement, as this gateway keeps it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GatewayWeather {
    /// The node it came from.
    pub(crate) shard: NodeId,
    /// Its generation and step: what the next want says is held.
    pub(crate) generation: u32,
    pub(crate) step: u64,
    /// The `BulkMsg` bytes, relayed unread.
    pub(crate) bytes: Vec<u8>,
}

/// ★ A STATEMENT ARRIVES: kept when it is the realm's first, of another generation, or of a later step; an older one is
/// counted and dropped.
pub(crate) fn cache_statement(
    from: NodeId,
    statement: &WeatherStatement,
    bytes: Vec<u8>,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let newer = sessions
        .weather
        .get(&statement.realm)
        .is_none_or(|held| held.generation != statement.generation || held.step < statement.step);
    if !newer {
        stats.weather_statements_stale += 1;
        return;
    }
    sessions.weather.insert(
        statement.realm,
        GatewayWeather {
            shard: from,
            generation: statement.generation,
            step: statement.step,
            bytes,
        },
    );
    stats.weather_statements_cached += 1;
}

/// The realms an Active session draws whose composed look states air, by session.
fn drawn_with_air(sessions: &GatewaySessions) -> BTreeMap<SessionId, BTreeSet<RealmId>> {
    let mut out = BTreeMap::new();
    for (sid, session) in &sessions.by_session {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        // The charter is the parent's statement spliced into the realm's look (ruling B140): read off the composed look.
        let realms: BTreeSet<RealmId> = super::artifact::drawn_realms(session)
            .filter(|realm| {
                super::artifact::composed_look_in(&sessions.windows, *realm)
                    .and_then(|bag| vd_core::look::charter_of_bag(&bag).ok().flatten())
                    .is_some_and(|c| c.flags & vd_core::look::CHARTER_FLAG_HAS_AIR != 0)
            })
            .collect();
        out.insert(*sid, realms);
    }
    out
}

/// ★ THE BEAT: forget what nobody draws, ask for what is newer, relay what a session has not been sent.
pub(crate) fn serve_weather(
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let drawn = drawn_with_air(sessions);
    let any: BTreeSet<RealmId> = drawn.values().flatten().copied().collect();
    sessions.weather.retain(|realm, _| any.contains(realm));
    sessions
        .weather_sent
        .retain(|(sid, realm), _| drawn.get(sid).is_some_and(|r| r.contains(realm)));
    for realm in &any {
        let Some(shard) = sessions.realm_heads.get(realm).copied() else {
            stats.weather_wants_unresolved += 1;
            continue;
        };
        let held = sessions.weather.get(realm).map(|w| (w.generation, w.step));
        push_to_shard(
            outbox,
            shard,
            MsgClass::Control,
            &GatewayToShard::WeatherWant {
                realm: *realm,
                held,
            },
        );
        stats.weather_wants_sent += 1;
    }
    for (sid, realms) in &drawn {
        let Some(session) = sessions.by_session.get(sid) else {
            continue;
        };
        if session.negotiated_minor < WEATHER_MINOR {
            continue;
        }
        for realm in realms {
            let Some(cache) = sessions.weather.get(realm) else {
                continue;
            };
            let mark = (cache.generation, cache.step);
            if sessions.weather_sent.get(&(*sid, *realm)) == Some(&mark) {
                continue;
            }
            push_control(
                outbox,
                session.client,
                &ServerControlMsg::ArtifactPart {
                    bytes: cache.bytes.clone(),
                },
            );
            sessions.weather_sent.insert((*sid, *realm), mark);
            stats.weather_statements_served += 1;
        }
    }
}
