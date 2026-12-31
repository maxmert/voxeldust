//! WHO HAS A PLAYER WHOM NOBODY NAMES ANY MORE (the physics track's F8-17b, ruling PH86; the step 1 plan's §3.128): the
//! player is told that nobody has them, and logs in again.
//!
//! A player's body is in the memory of one computer alone, until the computers keep their players on the disk (P7). Where
//! that computer ends, the body is lost with it. Before, nobody told the player: the session went on, the picture too, and
//! no key did anything, for as long as the player sat there.
//!
//! Owns: the count of the beats in which nobody named a player, the two signs that the player can be lost, the question to
//! the directory, and the end of such a session.
//!
//! ★ THE TWO SIGNS.
//! - THE PLAYER'S REALM SPEAKS, AND IT NAMES NO PLAYER, for as long as a figure is left out of the pictures before it is not
//!   there ([`left_out_ticks`]). The gateway looks for the player's row once a beat already (ruling B88, [`SessionEye`]). A
//!   beat without that row counts only where the computer that must have the player said a newer level in it. So a computer
//!   that hangs, that pauses or that is cut off counts nothing, for however long.
//! - THE PLAYER'S COMPUTER ENDED ([`EndedPeers`]). The launcher that started it says so, and that is certain. In the game this
//!   is the usual one: a realm that nobody else wants does not start again.
//!
//! ★ NO SIGN ENDS A SESSION. The gateway asks the directory who has the player, by the read that exists, and the answer
//! decides ([`nobody_has`]).
//!
//! Does NOT own: the way back. The player logs in again, as after each end of a session.
//!
//! **Example.** Ann floats beside her ship in System 7, and System 7's computer crashes. Two seconds later the launcher says
//! that it ended. The gateway asks who has Ann, and the directory names the computer that ended. Ann reads "the place where
//! you stood has stopped; log in again to come back".
//!
//! [`EndedPeers`]: vd_sim::runtime::EndedPeers
//! [`SessionEye`]: super::session::SessionEye

use super::{
    GatewayConfig, GatewaySessions, GatewayStats, RealmHeads, Session, WindowBook, end_session_of,
    push_control, push_directory, session_target, window_keepalive_cadence,
};
use vd_core::pose::RealmId;
use vd_core::{EntityId, Fence, NodeId, UniverseTick};
use vd_sim::runtime::OutboundBox;
use vd_wire::channels::{ServerControlMsg, left_out_ticks};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp, OwnerRecord};

/// What the player reads where nobody has them ([`ends_with_no_body`]).
const NO_BODY: &str = "the place where you stood has stopped; log in again to come back";

/// What the gateway missed of one player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Missed {
    /// In how many beats in a row the player's computer spoke and nobody named the player.
    beats: u64,
    /// The newest level of that computer at the last beat.
    heard: Option<UniverseTick>,
    /// Whether nobody named the player in the last beat.
    is_unseen: bool,
    /// Whether the player's computer ended.
    is_gone: bool,
}

impl Missed {
    /// A beat is over: whether nobody named the player in it, and the newest level that the player's computer `said`.
    fn beat(&mut self, is_unseen: bool, said: Option<UniverseTick>) {
        let speaks = said > self.heard;
        let counted = self.beats + u64::from(speaks);
        self.beats = if is_unseen { counted } else { 0 };
        self.heard = self.heard.max(said);
        self.is_unseen = is_unseen;
    }

    /// Whether the gateway looks for the player.
    fn is_looked_for(&self, config: &GatewayConfig) -> bool {
        let left_out = left_out_ticks(config.tick_hz).div_ceil(window_keepalive_cadence(config));
        self.is_gone | (self.beats >= left_out)
    }
}

/// Whether a hand-over of the session's player is open here. It has an end of its own, and its request came from the
/// computer that has the player.
fn is_handed_over(session: &Session) -> bool {
    session.open_progress().next().is_some()
}

/// ★ THE PLAYER'S BEAT, at the session's own turn (see the module's head): whether anybody named the player since the last
/// one. Where nobody did for too long, or where the player's computer ended, the gateway asks who has the player, and again
/// at each further beat.
///
/// The computer that must have the player is the one that serves the realm in which the player stands. While the stick's
/// computer did not say yet that the player is there, it is that one.
pub(crate) fn beat(
    session: &mut Session,
    (windows, heads): (&WindowBook, &RealmHeads),
    config: &GatewayConfig,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let serves = session.realm.and_then(|realm| heads.of(realm));
    let comes = session_target(session, config);
    let has_the_player = if session.is_there {
        serves
    } else {
        Some(comes)
    };
    let said = has_the_player.and_then(|node| windows.newest_of(node));
    let is_free = !is_handed_over(session);
    let is_unseen = session.eye.wanted & is_free;
    session.eye.missed.beat(is_unseen, said);
    let looked_for = is_free & session.eye.missed.is_looked_for(config);
    let Some(player) = session.eye.entity.filter(|_| looked_for) else {
        return;
    };
    stats.players_sought += 1;
    push_directory(
        outbox,
        config.orchestrator,
        DirectoryOp::HeadRead {
            key: DirectoryKey::Entity(player),
        },
    );
}

/// ★ THE REALMS WHOSE COMPUTER THE GATEWAY ASKS FOR because of a player whom nobody named in the last beat. Another
/// computer can have taken such a realm over, and nobody says so to a gateway whose player alone looks at the realm. No
/// realm where each player is named.
///
/// **Example.** The machine of System 7's computer burns, and thirteen seconds later another one runs System 7. The gateway
/// asks who serves System 7, opens its windows there, and hears that nobody names Ann.
pub(crate) fn realms_of_the_unseen(
    sessions: &GatewaySessions,
) -> impl Iterator<Item = RealmId> + '_ {
    let held = sessions.by_session.values();
    let unseen = held.filter(|session| session.plays() & session.eye.missed.is_unseen);
    unseen.filter_map(|session| session.realm)
}

/// ★ THE COMPUTERS `ended` ENDED, and the body of each player who stood there is lost with them. One pass over the sessions,
/// in a tick with such a word alone.
pub(crate) fn hears_who_ended(
    ended: &[NodeId],
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
) {
    if ended.is_empty() {
        return;
    }
    for session in sessions.by_session.values_mut() {
        let was_there = ended.contains(&session_target(session, config));
        session.eye.missed.is_gone |= was_there;
    }
}

/// ★ WHETHER NOBODY HAS THE PLAYER of `session`, where the gateway looks for them and the directory says `record`:
/// - there is no record of the player; or
/// - the record names the stick's own computer still, with no hand-over on its way, and it says nothing new. (A login says no
///   fence, so the first one that the gateway hears is not new. And of a computer that ended no fence is.)
///
/// A record that says something new moves the stick ([`super::on_player_head`]). A session that pauses is not ended here: its
/// own head decides.
pub(crate) fn nobody_has(
    session: &Session,
    record: Option<OwnerRecord>,
    config: &GatewayConfig,
) -> bool {
    let missed = &session.eye.missed;
    let looked_for = !is_handed_over(session) & missed.is_looked_for(config);
    let is_the_old_word = |record: OwnerRecord| {
        let is_here = record.authority.node() == session_target(session, config);
        let is_known = session.holder_fence != Fence::GENESIS;
        let is_new = is_known & session.holder_fence.is_stale_against(record.fence);
        is_here & record.in_transfer.is_none() & (missed.is_gone | !is_new)
    };
    session.plays() & looked_for & record.is_none_or(is_the_old_word)
}

/// ★ THE END OF A SESSION WHOSE PLAYER NOBODY HAS: as a `Bye` ends it, and the client reads why ([`NO_BODY`]). The player's
/// record goes back to the directory at its own fence, because the computer that it names cannot do it: a record that moved
/// in the meantime stays, and so does one whose hand-over began.
pub(crate) fn ends_with_no_body(
    client: NodeId,
    (player, record): (EntityId, Option<OwnerRecord>),
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    stats.sessions_closed_no_body += 1;
    tracing::warn!(
        client = client.0,
        player = %player,
        named = ?record.map(|record| record.authority.node()),
        "nobody has the player of a session: the computer with the player's body ended or started again. The session ends, \
         and the client is told why (F8-17b)"
    );
    end_session_of(client, config, sessions, outbox);
    if let Some(record) = record {
        push_directory(
            outbox,
            config.orchestrator,
            DirectoryOp::LeaseRevoke {
                key: DirectoryKey::Entity(player),
                fence: record.fence,
            },
        );
    }
    let reason = NO_BODY.to_owned();
    push_control(outbox, client, &ServerControlMsg::Close { reason });
}
