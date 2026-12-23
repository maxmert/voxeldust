//! ★ F8-13, ONE PASS AT THE RENEWAL BEAT (ruling PH83; the step 1 plan's §3.114 part (c); D-PHYS-1 (uuuuuuu); the
//! track's decisions under PH30, NOT A RULING). At each renewal beat the shard reads each copy of its book once: the
//! copy's renewal, F7-6's question (is it silent, and is its ask due?) and F8-7's (is it a picture copy whose ask is
//! due?). Before F8-13 each of the three passed over the whole book.
//!
//! Owns: the pass ([`read_copy`]) and the asks that it gathers ([`BeatAsks`]). Does NOT own: the three rules
//! (`Dot::renews_its_lease`, `silent_copy::ask_at_beat`, `stale_picture::asks_at_beat`), the beat itself nor what
//! leaves (`realm_head::request_pending_grants`). It names no kind of thing and no kind of realm.
//!
//! **Example.** 10 000 players stand on the home planet. At each beat the planet's shard reads their copies once,
//! renews 10 000 leases, and asks for the head of each session whose input stopped.
//!
//! Cost: one read of each copy at each beat. Crash: nothing is kept between two beats.

use crate::stub::waiting::Tombstones;
use crate::stub::{Dot, HandoffHolds, RequestInFlight, StubConfig, StubStats, stick_life_ticks};
use std::collections::BTreeSet;
use vd_core::{EntityId, Fence, SessionId, TickId};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};

/// What the rules of one beat read beside the copy itself.
pub(crate) struct BeatView<'a> {
    pub(crate) in_flight: &'a RequestInFlight,
    pub(crate) holds: &'a HandoffHolds,
    pub(crate) tombs: &'a Tombstones,
    pub(crate) config: &'a StubConfig,
    pub(crate) now: TickId,
}

/// The asks that one beat's pass gathered, beside the renewals that it gives one by one.
#[derive(Debug, Default)]
pub(crate) struct BeatAsks {
    /// The silent copies' asks for their sessions' heads, in the book's order (F7-6).
    pub(crate) sessions: Vec<DirectoryOp>,
    /// The things of the picture copies that are due, each one once and in order (F8-7).
    pub(crate) pictures: BTreeSet<EntityId>,
}

impl BeatAsks {
    /// The asks in their order: the sessions' heads first, then the things' heads. Counted as before F8-13.
    pub(crate) fn into_ops(self, stats: &mut StubStats) -> impl Iterator<Item = DirectoryOp> {
        stats.session_heads_asked += self.sessions.len() as u64;
        stats.picture_heads_asked += self.pictures.len() as u64;
        self.sessions
            .into_iter()
            .chain(
                self.pictures
                    .into_iter()
                    .map(|entity| DirectoryOp::HeadRead {
                        key: DirectoryKey::Entity(entity),
                    }),
            )
    }
}

/// ★ ONE COPY AT THE BEAT: its asks go into `asks`, and its renewal is the answer (a copy that holds its thing's lease
/// here renews it; a departing copy, a copy before its grant and a ghost of a newer holder do not).
pub(crate) fn read_copy(
    session: SessionId,
    dot: &mut Dot,
    view: &BeatView<'_>,
    asks: &mut BeatAsks,
) -> Option<(DirectoryKey, Fence)> {
    let life = stick_life_ticks(view.config);
    asks.sessions.extend(crate::stub::silent_copy::ask_at_beat(
        session,
        dot,
        view.in_flight,
        view.now,
        life,
        view.config.orchestrator,
    ));
    asks.pictures
        .extend(crate::stub::stale_picture::asks_at_beat(
            session,
            dot,
            view.holds,
            view.tombs,
            view.now,
            view.config,
        ));
    (dot.granted & !dot.departing & dot.renews_its_lease())
        .then_some((DirectoryKey::Entity(dot.entity), dot.entity_fence))
}
