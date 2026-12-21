//! ★ F7-6, A SILENT COPY ASKS FOR ITS SESSION'S HEAD (ruling PH71; the step 1 plan's §3.101 item 3 (a); D-PHYS-1
//! (rrrrr); the track's decisions under PH30, NOT A RULING). The game's client states its stick at each of its steps, so
//! a copy whose stick is past its life is a copy whose input stopped: its gateway died, its gateway paused it, or a link
//! between them is cut. Such a copy asks the directory for its session's head at each renewal beat while it is due; a
//! head with no record ends it as a log-out ends it, and a head with a record holds its next ask to the first beat past
//! the session row's own reassign deadline.
//!
//! Owns: which copy is silent ([`is_silent`]), the asks at a renewal beat ([`silent_session_reads`]), and the answer
//! ([`on_session_head`]).
//!
//! Does NOT own: the end of a copy once it is departing (`realm_head::pending_grant_op` revokes its lease, and F6-2's
//! arm of `realm_head::on_directory_reply` removes it at the head with no record), the renewal beat itself
//! (`realm_head::request_pending_grants`), nor the stick's life (`Dot::stick_is_held`). It names no kind of thing and no
//! kind of realm: any copy that a session moves (a walker, the pilot of a hull) follows the same rule.
//!
//! **Example.** A player's gateway dies while the player walks on the planet. The orchestrator latches the gateway and
//! its reaper revokes the player's session row; at its next ask the planet's shard gets the head with no record, and
//! the player's body leaves the planet as at a log-out.

use crate::runtime::ClockSample;
use crate::stub::{Dot, RequestInFlight, StubConfig, StubStats, stick_life_ticks};
use std::collections::BTreeMap;
use vd_core::{NodeId, SessionId, TickId};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp, OwnerRecord};

/// ★ WHETHER `dot` IS A SILENT COPY at the local tick `now` (§3.101 item 3 (a), as CORRECTED before the build): it is
/// owned (it simulates), granted, not departing, has a client, no crossing of its thing is in flight here, and its stick
/// is past its life. A body with no client (a re-home landed it, and no gateway names it yet) is keyed by its own number,
/// which no session row names, so it never asks: its join or its own hand-over decides it. Straight-line (HR5).
///
/// **Example.** A player holds `W` on the planet, and the gateway dies: 4 ticks after the player's last input the copy is
/// silent.
#[must_use]
pub(crate) fn is_silent(
    dot: &Dot,
    in_flight: &RequestInFlight,
    now: TickId,
    life: u64,
    orchestrator: NodeId,
) -> bool {
    dot.authority.simulates()
        & dot.granted
        & !dot.departing
        & dot.has_client(orchestrator)
        & !in_flight.0.contains_key(&dot.entity)
        & !dot.stick_is_held(now, life)
}

/// ★ THE ASKS AT A RENEWAL BEAT (§3.101 item 3 (a)): each silent copy that is due (its schedule at or before `now`)
/// asks for its session's head, and its next ask moves one tick on, so a lost answer is asked again at the next beat.
/// Counted by `session_heads_asked`. One pass over the copies at the beat that already walks them for their renewals.
///
/// **Example.** A player's link to the planet's shard is cut. At the next beat the player's copy asks once; the answer
/// names the gateway, so the copy waits until the session row's deadline before it asks again.
pub(crate) fn silent_session_reads(
    dots: &mut BTreeMap<SessionId, Dot>,
    in_flight: &RequestInFlight,
    config: &StubConfig,
    now: TickId,
    stats: &mut StubStats,
) -> Vec<DirectoryOp> {
    let life = stick_life_ticks(config);
    let reads: Vec<DirectoryOp> = dots
        .iter_mut()
        .filter(|(_, dot)| {
            is_silent(dot, in_flight, now, life, config.orchestrator) & (now >= dot.session_ask_at)
        })
        .map(|(session, dot)| {
            dot.session_ask_at = TickId(now.0.saturating_add(1));
            DirectoryOp::HeadRead {
                key: DirectoryKey::Session(*session),
            }
        })
        .collect();
    stats.session_heads_asked += reads.len() as u64;
    reads
}

/// ★ THE ANSWER TO A SILENT COPY'S ASK (§3.101 item 3 (a)): the head `record` of the session `session`. A copy that is
/// not silent now (its input came back, it left, it hands over, it has no client) or not here is kept as it is. A silent
/// copy with NO RECORD becomes departing, as a log-out's detach makes it (its lease is revoked at the next tick, and the
/// head with no record of its player removes it), counted by `sessions_ended_at_head`. A silent copy with A RECORD asks
/// next at the first beat past the row's reassign deadline (`lease_expires + max_self_fence_grace_ticks + 1`, in the
/// universe's ticks, mapped onto the local clock, at least one tick on). The rule reads "no record" alone: a session
/// never moves to another gateway, its id is minted once (F8-4), and its fence is fixed at its grant (F7-3).
///
/// **Example.** The reaper revoked the session of a player whose gateway died. The planet's shard gets the head with no
/// record, and the player's copy leaves as at a log-out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_session_head(
    session: SessionId,
    record: Option<&OwnerRecord>,
    config: &StubConfig,
    clock: &ClockSample,
    in_flight: &RequestInFlight,
    dots: &mut BTreeMap<SessionId, Dot>,
    // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 item 3 (a)): the index of the copies that wait.
    waiting: &mut crate::stub::waiting::WaitingCopies,
    stats: &mut StubStats,
) {
    let life = stick_life_ticks(config);
    let Some(dot) = dots
        .get_mut(&session)
        .filter(|dot| is_silent(dot, in_flight, clock.local_tick, life, config.orchestrator))
    else {
        return;
    };
    match record {
        None => {
            dot.departing = true;
            // ★ F7-9: the departing copy waits for its revoke, asked from the index at the next tick.
            waiting.join(session, clock.local_tick.0);
            stats.sessions_ended_at_head += 1;
        }
        Some(record) => {
            dot.session_ask_at = next_ask(record, config.max_self_fence_grace_ticks, clock);
        }
    }
}

/// The local tick of a silent copy's next ask after a head with a record: one tick past the row's reassign deadline
/// (`lease_expires + max_grace`), in the universe's ticks, mapped onto the local clock, at least one tick on.
/// Straight-line (HR5).
///
/// **Example.** At the universe tick 1 000 the head says that the lease runs to 1 040, and the max grace is 100 ticks:
/// the copy asks next 141 local ticks later.
#[must_use]
fn next_ask(record: &OwnerRecord, max_grace: u64, clock: &ClockSample) -> TickId {
    let deadline = record
        .lease_expires
        .0
        .saturating_add(max_grace)
        .saturating_add(1);
    let wait = deadline.saturating_sub(clock.universe_tick.0).max(1);
    TickId(clock.local_tick.0.saturating_add(wait))
}
