//! THE CLIENT'S TWO DIRECTIONS: what it says, and what it is told.
//!
//! Owns: the control conversation (hello, resume, subscribe, close) with the gateway as the SOLE
//! ticket validator, the input datagram's hot routing decision plus the cold cut-marker observation
//! that follows it, and the fan that turns one shard frame into one tagged frame per subscriber at
//! that subscriber's own sub id and accepted fence.
//!
//! Does NOT own: the credential's meaning (`crate::tickets`) or the route it uses (`routing`). A
//! shard never sees a credential, and the fan never invents a fence.

use super::ground::SessionGround;
use super::{
    GatewayConfig, GatewaySessions, GatewayStats, InputRouting, RouteSnapshot, Session, SessionHot,
    SessionMint, SessionPhase, SubTable, push_control, push_directory, push_input, push_left,
    push_to_shard, route_input, session_target, waits_behind,
};
use crate::tickets;
use crate::window;
use arc_swap::ArcSwap;
use bevy_ecs::prelude::{Res, ResMut};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use vd_core::pose::RealmId;
use vd_core::{EntityId, Fence, NodeId, SessionId, TickId};
use vd_sim::io::MsgClass;
use vd_sim::io::PeerResetCause;
use vd_sim::runtime::{LostWord, LostWords, NodeIdentity, OutboundBox};
use vd_wire::channels::{ClientControlMsg, ServerControlMsg, SubId, WorldHalf};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp};
use vd_wire::session_flow::{
    GatewayToShard, ShardToGateway, peek_snapshot_frame_id, retag_snapshot_sub,
};
use vd_wire::version::ProtoVersion;

/// Announce "this entity is YOUR avatar" to one client — the DUAL-signal that carries the
/// pure-renderer migration (S4). It ALWAYS pushes `AuthorityChanged{entity, sub}` (the sub-keyed
/// signal an OLD, node-AWARE minor<2 client re-points render authority with) AND — to a peer that
/// negotiated minor >= 2 — the node-AGNOSTIC `OwnEntity{entity}` (which names ONLY the entity, no
/// sub / owning node). A pure-renderer client reads `OwnEntity` and IGNORES `AuthorityChanged`; an
/// old client reads `AuthorityChanged` and ignores the (withheld-anyway) `OwnEntity`. The gateway
/// emits BOTH so a rolling fleet of both client versions renders the same avatar without a flag day.
pub(crate) fn announce_own_entity(
    outbox: &mut OutboundBox,
    client: NodeId,
    negotiated_minor: u16,
    entity: EntityId,
    sub: SubId,
) {
    // The sub-keyed re-point for a node-AWARE (minor<2) client. Always emitted (harmless to a
    // pure-renderer client, which drops it as an ignored variant).
    push_control(
        outbox,
        client,
        &ServerControlMsg::AuthorityChanged { entity, sub },
    );
    // The node-AGNOSTIC own-entity signal (sender-gates-variants): withheld from a minor<2 peer
    // (it would desync an old decoder), sent to minor>=2 (the pure-renderer client's own-entity cue).
    if negotiated_minor >= 2 {
        push_control(outbox, client, &ServerControlMsg::OwnEntity { entity });
    }
}

/// Handle one client control message. The gateway is the SOLE ticket validator;
/// shards never see a credential.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_client_control(
    bytes: &[u8],
    client: NodeId,
    config: &GatewayConfig,
    identity: &NodeIdentity,
    sessions: &mut GatewaySessions,
    mint: &mut SessionMint,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let Ok(msg) = postcard::from_bytes::<ClientControlMsg>(bytes) else {
        stats.undecodable += 1;
        return;
    };
    match msg {
        ClientControlMsg::Hello { version, login } => {
            let Some(negotiated) = ProtoVersion::negotiate(ProtoVersion::CURRENT, version) else {
                stats.version_rejected += 1;
                // The refusal names its CAUSE (`refusal_reason`), because from minor 8 there are two and
                // they call for different action: a major mismatch is "different protocol generation";
                // a minor below the floor is "same generation, your build predates frame-anchored
                // positions — update it". Both used to report the major-mismatch sentence, which would
                // have sent an operator hunting a generation split that was not there. Both still land
                // on the ONE `version_rejected` counter — the cause is in the sentence, not a new stat.
                push_control(
                    outbox,
                    client,
                    &ServerControlMsg::Close {
                        reason: ProtoVersion::CURRENT.refusal_reason(version),
                    },
                );
                return;
            };
            if tickets::validate_login(&config.auth_verifying_key, &login).is_err() {
                stats.logins_rejected += 1;
                push_control(
                    outbox,
                    client,
                    &ServerControlMsg::Close {
                        reason: "login ticket rejected".to_owned(),
                    },
                );
                return;
            }
            // A `Hello` from a node that already holds a session (2026-09-05, the vanished-client
            // wedge). A client sends `Hello` exactly once, while it has never been welcomed; a
            // second one from the same node id is therefore a NEW PROCESS — the pilot's client was
            // killed and started again — never a duplicate. The old session is ended the way a
            // `Bye` ends it, its staged frames are forgotten, and the login proceeds as a fresh one.
            // Before this rule the second `Hello` was ignored as "a duplicate on a live connection",
            // the dead session stayed, and the new client waited for a `Welcome` that never came.
            // Ordered BEFORE the capacity check: a re-login must not be refused because its own
            // dead session still holds a slot.
            if sessions.by_client.contains_key(&client) {
                stats.sessions_replaced_by_relogin += 1;
                end_session_of(client, config, sessions, outbox);
                outbox.forget_peer(client);
            }
            if sessions.by_session.len() >= config.tuning.max_sessions {
                stats.sessions_refused_capacity += 1;
                push_control(
                    outbox,
                    client,
                    &ServerControlMsg::Close {
                        reason: "gateway at session capacity".to_owned(),
                    },
                );
                return;
            }
            // Propose a session id; the DIRECTORY INSERT is the authoritative mint.
            let proposed = mint.propose();
            // The ASKED fence. ★ F7-3: the directory may grant a later one (past its water), and the mint takes the
            // granted fence from the head (`directory::on_directory_reply`).
            let fence = Fence::GENESIS.next();
            sessions.by_session.insert(
                proposed,
                Session {
                    // A fresh session holds no sky until it says otherwise (S11).
                    sky_held: None,
                    sky_parts_sent: 0,
                    ground: std::collections::BTreeMap::new(),
                    ground_turn: None,
                    eye: Default::default(),
                    held_bulk: Vec::new(),
                    client,
                    account: login.account,
                    fence,
                    phase: SessionPhase::AwaitingDirectory,
                    next_sub: 0,
                    // RLM 5f-3d: no home yet — the home realm is DERIVED (and its shard resolved) strictly
                    // downstream of the committed lease, so a fresh session routes at `config.shard` in
                    // BOTH modes (and its input is dropped anyway until `Active`). A dynamic session's
                    // route is retargeted through the sole `store_route` primitive at the home resolve.
                    home_shard: None,
                    // No commit and no head moved the player yet (F4).
                    holder_fence: Fence::GENESIS,
                    home_rid: None,
                    // The composed feed starts cold: the first fold bumps the epoch 0→1 and ships
                    // the first level; the counter and the baseline fill with it.
                    realm_feed_frame_id: 0,
                    scene: crate::scene::SentScene::default(),
                    // No home resolved yet ⇒ nowhere to measure a spawn from. Filled in the same place
                    // (and by the same descent) as the home lineage, strictly after the committed lease.
                    spawn: None,
                    bootstrap_deadline: None,
                    // Armed at the Active transition (the attach); irrelevant while still logging in.
                    confirmed_at: TickId(0),
                    negotiated_minor: negotiated.minor,
                    transfer: None,
                    earlier: Vec::new(),
                    subs: BTreeMap::new(),
                    // THE WINDOW LANE (Slice B): no home yet ⇒ the player stands in no realm, and an empty shadow
                    // scene — both fill strictly downstream (the descent / the attach frame).
                    realm: None,
                    arrived: None,
                    is_there: false,
                    slot: None,
                    shadow: window::ShadowScene::default(),
                    hot: Arc::new(SessionHot {
                        route: ArcSwap::from_pointee(RouteSnapshot {
                            authority: config.shard,
                            fence: Fence::GENESIS,
                            cut: None,
                        }),
                        last_input_seq: AtomicU64::new(0),
                        subs: ArcSwap::from_pointee(SubTable::default()),
                    }),
                },
            );
            sessions.by_client.insert(client, proposed);
            push_directory(
                outbox,
                config.orchestrator,
                DirectoryOp::LeaseGrant {
                    key: DirectoryKey::Session(proposed),
                    owner: AuthorityRef::Gateway(identity.node_id),
                    fence,
                },
            );
        }
        ClientControlMsg::Resume { .. } => {
            // Resume/adoption lands in P3; refusing is honest, not silent.
            stats.resumes_refused += 1;
            push_control(
                outbox,
                client,
                &ServerControlMsg::Close {
                    reason: "resume is not available yet".to_owned(),
                },
            );
        }
        ClientControlMsg::Bye => {
            end_session_of(client, config, sessions, outbox);
        }
        // No transfers in P1: a cut confirmation has nothing to bind to.
        // Pongs are liveness echoes; the P1 gateway sends no pings.
        // THE RECEIVER STATES WHAT IT HOLDS (S11). Recorded against the session, because the session
        // is the thing that holds a sky — the gateway does not, and the shard must not try to.
        //
        // A session that never says this is treated as holding nothing, which is the safe default: it
        // is served the sky it may already have, rather than being denied one it does not.
        ClientControlMsg::SkyHeld { generation } => {
            if let Some(entry) = sessions
                .by_client
                .get(&client)
                .copied()
                .and_then(|session| sessions.by_session.get_mut(&session))
            {
                entry.sky_held = Some(generation);
                stats.sky_held_stated += 1;
            }
        }
        ClientControlMsg::CutEmitted { .. } | ClientControlMsg::Pong { .. } => {}
        // THE VOXEL WIRE PLANT (slice 4). The arms are on the wire so their indices are fixed; the
        // forward to the session's authority shard (R-5) lands with the placement rule in slice 10,
        // and the world comparison (R-9) lands with the generator in slice 5. Until then each is
        // COUNTED, never silently dropped, and the client hears nothing: a refusal it could act on
        // needs a rule to name a reason, and inventing one here would be a placeholder.
        ClientControlMsg::WorldAction { .. } => {
            stats.world_actions_unrouted += 1;
        }
        // ★ THE WORLD HELLO (slice 5; SL10 clause 3, R-9): the client states its declared world
        // generation and its measured arithmetic profile. Either half differing from this gateway's is
        // refused by name — the pair that differs and WHICH half, the declared half first — and the
        // refusal is BINDING: the session ends, exactly as a version refusal ends it, so nothing is
        // drawn against the wrong recipe. A client that states nothing is served as today; slice 7
        // makes the statement mandatory when the client links the generator.
        ClientControlMsg::HelloWorld { declared, measured } => {
            stats.world_hello_stated += 1;
            let ours = config.world;
            let mismatch = if declared != ours.declared {
                Some((ours.declared, declared, WorldHalf::Declared))
            } else if measured != ours.measured {
                Some((ours.measured, measured, WorldHalf::Measured))
            } else {
                None
            };
            if let Some((ours, theirs, half)) = mismatch {
                stats.world_refused += 1;
                push_control(
                    outbox,
                    client,
                    &ServerControlMsg::WorldRefused { ours, theirs, half },
                );
                end_session_of(client, config, sessions, outbox);
            }
        }
        // ★ THE ARTIFACT HELD (slice 8c stage C4c): the client states it holds a realm's head and
        // pyramid at a digest, so the serve passes over the realm.
        ClientControlMsg::ArtifactHeld { realm, digest } => {
            if let Some(ground) = served(client, realm, sessions, stats) {
                ground.holds(digest);
                stats.artifact_held_stated += 1;
            }
        }
        // ★ A TILE THE CLIENT HOLDS IS NEVER SENT (rulings B81 Q3 and B86 item 7: "the shard never sends a piece the
        // client holds"; the client's disk cache names its tiles the moment it reads them): the finest level of each
        // tile that the client states counts as served, so the serve passes over it. The message names 128 m tiles (its
        // shape carries no fine level; a statement of the 16 m tiles is owed a wire step, SL6).
        ClientControlMsg::FineHeld { realm, tiles } => {
            if let Some(ground) = served(client, realm, sessions, stats) {
                let l1 = vd_terrain::fine::level::FineLevel::L1.id();
                stats.fine_held_stated += tiles.len() as u64;
                for (face, tx, ty, level) in tiles {
                    ground.states((l1, face, tx, ty), level);
                }
            }
        }
    }
}

/// ★ WHOSE STATEMENT OF A REALM'S GROUND COUNTS (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (n)): the record
/// of that ground in the session of `client`, where the session was served the realm's head, or stated the artifact
/// that this gateway holds, and did not forget the realm since ([`super::ground::forget_for_session`]). Any other
/// statement is late: it would stand for ever, and the realm's return would bring no ground. It is counted, and nothing
/// is lost with it: the client says it again at the realm's next head.
///
/// **Example.** A pilot flies out of a system, and in the same moment the pilot's client says that it holds the
/// planet's ground. An hour later the pilot comes back. The planet is served from its head again.
fn served<'a>(
    client: NodeId,
    realm: RealmId,
    sessions: &'a mut GatewaySessions,
    stats: &mut GatewayStats,
) -> Option<&'a mut SessionGround> {
    let id = sessions.by_client.get(&client)?;
    let session = sessions.by_session.get_mut(id)?;
    let cached = sessions.artifacts.get(&realm).map(|a| a.digest);
    let counts = |ground: &&mut SessionGround| {
        (ground.parts > 0) | (cached.is_some() & (ground.held == cached))
    };
    let ground = session.ground.get_mut(&realm).filter(counts);
    stats.held_stated_late += u64::from(ground.is_none());
    ground
}

/// The transport says a peer is gone: its dialed-in connection died, a new process now speaks for
/// its node id, or a reliable frame toward it could not be delivered. If that peer holds a session,
/// the session ends exactly as a `Bye` ends it, and the frames staged toward the peer are forgotten.
/// A peer without a session (a shard, an unknown node) is not a session fact and is left alone.
///
/// Example: the pilot closes the window client with a kill. Twenty seconds later the transport
/// reports the connection lost; the gateway detaches the pilot's session at the home shard,
/// revokes its lease, and drops the levels it had queued for a process that no longer exists.
pub(crate) fn on_peer_gone(
    node: NodeId,
    cause: PeerResetCause,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    if !sessions.by_client.contains_key(&node) {
        return;
    }
    match cause {
        PeerResetCause::ConnectionLost => stats.sessions_closed_peer_lost += 1,
        PeerResetCause::Reincarnated => stats.sessions_closed_peer_reincarnated += 1,
    }
    end_session_of(node, config, sessions, outbox);
    outbox.forget_peer(node);
}

/// Why a client is logged out that lost a word, as the player reads it ([`end_sessions_that_lost_a_word`]).
fn why_a_word_is_lost(loss: LostWord) -> &'static str {
    match loss {
        LostWord::LineTooSlow => "the connection could not keep up with the game",
        LostWord::TooLong => "a message of the game was too long for the connection",
    }
}

/// ★ A CLIENT THAT LOST A WORD IS LOGGED OUT, AND IT HEARS WHY (F8-15e, ruling PH83; the step 1 plan's §3.123 item 3
/// (e)): so many words waited for its line that the node's last flush dropped one of them, or a word was longer than any
/// frame ([`LostWords`]). A word is said once, so from there on the client could draw a wrong picture for good. Its
/// session ends as a `Bye` ends it, what waited for it goes, and the reason goes to it as soon as its line takes it. The
/// player logs in again.
///
/// It stands before the inbound pass: where the client's connection ended in the same tick and its next program logs
/// in, the end of the connection drops the reason too, and the new login begins with nothing before it. A computer of
/// the cluster that lost a word holds no session, and nothing is done here.
///
/// **Example.** A player sits in a tunnel for minutes, with a line that carries almost nothing. The word that a hull
/// took the player on board is the oldest that waits, and it goes. Before, the player came out of the tunnel and saw
/// the star system from outside the hull until the next login. Now the player reads that the connection was too slow.
pub(crate) fn end_sessions_that_lost_a_word(
    config: Res<GatewayConfig>,
    lost: Res<LostWords>,
    mut sessions: ResMut<GatewaySessions>,
    mut stats: ResMut<GatewayStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    for (client, loss) in &lost.0 {
        if !end_session_of(*client, &config, &mut sessions, &mut outbox) {
            continue;
        }
        stats.sessions_closed_slow_line += u64::from(*loss == LostWord::LineTooSlow);
        stats.sessions_closed_long_word += u64::from(*loss == LostWord::TooLong);
        let reason = why_a_word_is_lost(*loss).to_owned();
        tracing::warn!(
            client = client.0,
            reason,
            "a client lost a word of the game: its session ends, and the client is told why (F8-15e)"
        );
        outbox.forget_peer(*client);
        push_control(&mut outbox, *client, &ServerControlMsg::Close { reason });
    }
}

/// End the session `client` holds: drop it from both maps and both runtime indexes, release its
/// claims, detach it at its routing target, and revoke its lease. The ONE exit for a session that
/// leaves by its client's word (`Bye`), by its client's death (`on_peer_gone`), or by its client's
/// return as a new process (a second `Hello`). Returns whether a session existed.
pub(crate) fn end_session_of(
    client: NodeId,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    outbox: &mut OutboundBox,
) -> bool {
    let Some(session_id) = sessions.by_client.get(&client).copied() else {
        return false;
    };
    let session = remove_session(sessions, session_id);
    // WEDGE-1 (pinned to Slice 2 — DEFERRED D-23): a Bye mid-transfer drops the
    // session + its journal; subsequent saga commands for it then count as
    // `transfer_unroutable` with NO producer to unstick the pinned saga. The real
    // backstop is the Slice-2 saga timeout/abort producer; pin loud here so the
    // dropped in-flight transfer is never silent.
    // ★ F6-5 (ruling PH68; §3.98): each open hand-over of the session, the earlier ones too. ★ F6-2 (ruling PH56) ended
    // the pin: each hand-over ends at its next deadline, where the session has no head (`SagaEvent::SessionEnded`).
    for tp in session.open_progress() {
        tracing::warn!(
            session = %session_id,
            transfer = tp.transfer.0,
            "client Bye dropped a session with an in-flight transfer — the hand-over \
             ends at its next deadline as a log-out ends (F6-2)"
        );
    }
    // 5f-3d: the detach goes to the session's ROUTING TARGET — its dynamically resolved home shard
    // when it has one, else the static `config.shard` (the ONE `session_target` path, HR3).
    // RLM 5f-4 closes D-34's A1 (authority-following detach) HERE: `CommitAuthority` now re-points
    // `home_shard` to the transfer dest, so after a crossing this target IS the current authority and
    // the detach reaches the shard that actually holds the `SessionTable` entry (it used to go to the
    // source and leak the dest's). The COMPOSITED-SUBS clause remains owed — this detaches only the
    // CURRENT authority, while the source retains its own sub/ghost until `ReleaseSubscribe`.
    // Still NOT a `session.subs.keys()` scan — `subs` is empty at login (would regress login→Bye).
    push_to_shard(
        outbox,
        session_target(&session, config),
        MsgClass::Control,
        &GatewayToShard::DetachSession {
            session: session_id,
            fence: session.fence,
        },
    );
    push_directory(
        outbox,
        config.orchestrator,
        DirectoryOp::LeaseRevoke {
            key: DirectoryKey::Session(session_id),
            fence: session.fence,
        },
    );
    true
}

/// Remove `session_id` from both maps and every runtime index and release its claims: the steps that every
/// exit of a session shares (`end_session_of`, `close_session_at_head`). Each caller then tells the shard and
/// the directory what its own exit needs. The caller holds the session (the two maps are kept in sync).
fn remove_session(sessions: &mut GatewaySessions, session_id: SessionId) -> Session {
    let session = sessions
        .by_session
        .remove(&session_id)
        .expect("session maps are kept in sync");
    sessions.by_client.remove(&session.client);
    // RLM 5f-3d: drop this session from BOTH runtime indexes before anything else — every exit from
    // the dynamic-home machinery runs through the ONE `end_home_wait` / `release_session_claims`
    // pair, so a `Bye` mid-boot can never leave a waiting-index entry or a roster refcount behind.
    // A STATIC session takes the `None` arm of both (no-op ⇒ byte-identical). RLM 5f-4/5f-4e: the
    // release covers ALL THREE roles (home shard, an in-flight transfer's crossing dest, and the
    // DEMOTING SOURCE home a committed crossing stashed), so a `Bye` anywhere in the demote tail —
    // where the dest is claimed twice and the source still holds one — drops every node to zero.
    sessions.end_home_wait(session_id, session.home_rid);
    sessions.release_session_claims(&session);
    // ★ The player leaves the index with its session (F4); a session that never attached has no player.
    if let Some(entity) = session.eye.entity {
        sessions.by_entity.remove(&entity);
    }
    session
}

/// ★ THE END OF A SESSION BY ITS OWN HEAD (F8-3; ruling PH62; the step 1 plan's §3.92 item 3 (f), the track's
/// decisions under PH30): the head of a session that was welcomed names another holder or no record, so its
/// lease is gone for good and the session ends here. The client is closed (`ServerControlMsg::Close`; the player
/// logs in again — P3's resume ticket is later). Where no record is left, the shard is told as at a `Bye`, so the
/// player's body leaves with its session. Where another holder holds the record, the shard is not told: the
/// session there is that holder's, and a detach at this gateway's old fence would speak for a session it does not
/// hold. ★ A login that waits for the start of its realm asked no shard, so none is told (F8-16c, rule B-12). No revoke
/// either way: the record is not this gateway's. The caller holds the session.
///
/// Example: the orchestrator ended a hand-over whose session had no head, and revoked the walker's session
/// (F6-2). The walker's fenced session reads its head when the link heals, finds no record, and is closed; the
/// planet's shard removes the walker's body.
pub(crate) fn close_session_at_head(
    session_id: SessionId,
    no_record: bool,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let session = remove_session(sessions, session_id);
    stats.sessions_closed_after_fence += 1;
    tracing::warn!(
        session = %session_id,
        no_record,
        "a session's own head names another holder or no record — its lease is gone, so its client \
         is closed (F8-3)"
    );
    push_control(
        outbox,
        session.client,
        &ServerControlMsg::Close {
            reason: "the session's lease ended".to_owned(),
        },
    );
    let asked_a_shard = !matches!(session.phase, SessionPhase::AwaitingHomeRealm { .. });
    if no_record & asked_a_shard {
        push_to_shard(
            outbox,
            session_target(&session, config),
            MsgClass::Control,
            &GatewayToShard::DetachSession {
                session: session_id,
                fence: session.fence,
            },
        );
    }
}

/// Route one client input datagram (HOT decision + bookkeeping), then COLD-observe the
/// transfer cut marker — strictly OFF the SPIKE-2a hot path (`route_input` is unchanged).
pub(crate) fn on_client_input(
    bytes: &[u8],
    client: NodeId,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let Some(session_id) = sessions.by_client.get(&client).copied() else {
        stats.inputs_unroutable += 1;
        return;
    };
    // Guarded lookup, never `[]`: the two session maps are kept in sync by construction,
    // but a desync must DROP-and-count on this 20Hz path, never panic the gateway
    // (R2 lineage — a routing-map slip is a counted unroutable, not a crash).
    let Some(session) = sessions.by_session.get_mut(&session_id) else {
        stats.inputs_unroutable += 1;
        return;
    };
    if !matches!(session.phase, SessionPhase::Active { .. }) {
        stats.inputs_unroutable += 1;
        return;
    }
    // HOT: the benched route decision (ArcSwap load + one atomic). Unchanged.
    match route_input(&session.hot, bytes) {
        InputRouting::Forward { to } => {
            // ★ The record of a player who is about to leave that computer may lack it (F8-16a, rule 18).
            let leaves = session.transfer.as_mut().filter(|tp| !tp.committed());
            if let Some(progress) = leaves {
                let most = config.tuning.max_buffered_inputs;
                let _ = waits_behind(&mut progress.given, bytes.to_vec(), most);
            }
            push_input(outbox, to, session_id, session, bytes.to_vec());
        }
        InputRouting::Buffer => {
            // COLD: hold the seq>marker frame in the session's cut buffer for the dest
            // (drained at CommitAuthority). The hot `route_input` only DECIDED Buffer; the
            // buffer lives on the cold `TransferProgress`, never on `SessionHot` (HR1).
            // `route_input` returns Buffer ONLY when `route.cut` is Some, which `apply_freeze`
            // installs together with the in-flight `transfer` — so `transfer` is Some here by
            // construction (`expect`, the unreachable-arm shape). Bounded: over cap, drop the
            // OLDEST (latest-wins input) + count.
            let tp = session
                .transfer
                .as_mut()
                .expect("an installed cut implies an in-flight transfer (apply_freeze sets both)");
            let most = config.tuning.max_buffered_inputs;
            stats.dest_inputs_dropped += waits_behind(&mut tp.dest_buffer, bytes.to_vec(), most);
            stats.inputs_buffered_for_dest += 1;
        }
        InputRouting::Deduped => stats.inputs_deduped += 1,
        InputRouting::Malformed => stats.inputs_malformed += 1,
    }
    // S3: the in-band cut marker is RETIRED (the cut is server-timed — `apply_request_cut` self-acks
    // `CutConfirmed`, `apply_freeze` derives the seq at install time). A client `CUT_MARKER` is now an
    // ordinary input already routed above; there is no per-input marker observation left to do, so
    // this hot-ish path drops the former cold marker decode.
}

/// Fan one shard's `EntityRemoved` to that shard's subscribers as [`ServerControlMsg::Event`] —
/// the reliable per-entity eviction (the remove message, proto_minor 14). The same subscriber walk
/// as the frame fan (`subscribers_of`, per-shard accepted fence), but TYPED and
/// per-session minor-gated: a peer that negotiated below 14 is withheld the variant
/// (sender-gates-variants) and keeps the frozen-figure gap this message closes. A removal stale
/// against a session's accepted fence is refused for THAT session and counted apart
/// (`stale_removals_dropped`) — a demoted old owner must not evict what the live owner streams.
///
/// ★ The session of the removed player is told nothing, and its picture of that realm goes on no longer (F8-16a;
/// [`window::ShadowScene::is_left`]).
///
/// ★ A SESSION THAT PAUSES IS TOLD TOO (F8-16a, ruling PH83; FOUND by a review): the realm's computer says a removal once.
/// **Example.** The gateway is cut from the orchestrator for four seconds, and a friend walks out of the player's hull
/// meanwhile. Before, the friend's figure stood in the hull for as long as the player stayed there.
pub(crate) fn fan_entity_removed(
    from: NodeId,
    realm_fence: Fence,
    entity: EntityId,
    at: vd_core::UniverseTick,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    // ★ THE PLAYER'S OWN COPY ENDED in the realm whose picture the client still has (F8-16a, the end of rule 10). The session
    // is found by its player: the release of the hand-over can have closed its subscription there already.
    let GatewaySessions {
        by_session,
        by_entity,
        realm_heads,
        ..
    } = &mut *sessions;
    let own = by_entity.get(&entity);
    let own = own.and_then(|session| by_session.get_mut(session));
    own.into_iter().for_each(|session| {
        let drawn = session.shadow.origin;
        let shown_by = drawn.and_then(|realm| realm_heads.of(realm));
        session.shadow.is_left |= shown_by == Some(from);
    });
    for session_id in sessions.subscribers_of(from) {
        let Some(session) = sessions.by_session.get(&session_id) else {
            stats.frame_sub_desync += 1;
            continue;
        };
        // The OWNER of the removed entity is never told to evict its own avatar: the removal is a
        // fact about the OLD realm (the ghost band closed there) while the owner's truth is its
        // live dest sub — evicting would blink the one figure that must never blink, for exactly
        // one datagram interval, in the middle of a crossing. Bystanders have no other source of
        // the fact; the owner IS the fact's source.
        if session.player() == Some(entity) {
            continue;
        }
        let table = session.hot.subs.load();
        let Some(entry) = table.lookup(from) else {
            stats.frame_sub_desync += 1;
            continue;
        };
        let accepted = entry.accepted;
        drop(table);
        if realm_fence.is_stale_against(accepted) {
            stats.stale_removals_dropped += 1;
            continue;
        }
        if session.negotiated_minor < 14 {
            continue;
        }
        push_left(outbox, session.client, entity, at);
    }
}

/// THE INTEREST's remove (D-9, slice 2; ★ no shard says it any more since F8-16c, and an older shard's word is still
/// taken): `entity` left `session`'s interest on shard `from`. Told to
/// that ONE session as the existing `EntityRemoved` — the same fence and minor checks as the fan,
/// and never for the session's own avatar (the shard never names it, but the guard is structural). A session that pauses is
/// told too, as in the fan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fan_out_of_interest(
    from: NodeId,
    realm_fence: Fence,
    session_id: SessionId,
    entity: EntityId,
    at: vd_core::UniverseTick,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let Some(session) = sessions.by_session.get(&session_id) else {
        stats.interest_recipient_unsubscribed += 1;
        return;
    };
    if session.player() == Some(entity) {
        return;
    }
    let table = session.hot.subs.load();
    let Some(entry) = table.lookup(from) else {
        stats.interest_recipient_unsubscribed += 1;
        return;
    };
    let accepted = entry.accepted;
    drop(table);
    if realm_fence.is_stale_against(accepted) {
        stats.stale_removals_dropped += 1;
        return;
    }
    if session.negotiated_minor < 14 {
        return;
    }
    push_left(outbox, session.client, entity, at);
    stats.interest_removals_fanned += 1;
}

/// Fan one shard frame (from shard `from`) out to that shard's subscribers, each at ITS sub
/// id and ITS per-shard accepted fence. THE INTEREST (D-9, slice 2): a `FrameFor` names its
/// recipients, and only those are served; a `Frame` is for every subscriber. The READ-plane heart (1d.2a): iterate ONLY
/// subscribers-of-`from` (H2 reverse index, O(subscribers) not O(all sessions)) and resolve
/// each session's `SubEntry` for `from` off the wait-free hot `SubTable`.
pub(crate) fn on_shard_frame(
    from: NodeId,
    bytes: &[u8],
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let (realm_fence, source_tick, snapshot_bytes, recipients) =
        match postcard::from_bytes::<ShardToGateway>(bytes) {
            Ok(ShardToGateway::Frame {
                realm_fence,
                source_tick,
                snapshot_bytes,
            }) => (realm_fence, source_tick, snapshot_bytes, None),
            Ok(ShardToGateway::FrameFor {
                realm_fence,
                source_tick,
                recipients,
                snapshot_bytes,
            }) => (realm_fence, source_tick, snapshot_bytes, Some(recipients)),
            Ok(_) | Err(_) => {
                stats.undecodable += 1;
                return;
            }
        };
    let named = recipients.is_some();
    // Peek the body ONCE off the wire. A malformed body fails HERE and the whole frame is abandoned (counted once) — and
    // because the peek validates the leading `sub` varint, the per-session `retag_snapshot_sub` below is then INFALLIBLE
    // (`.expect()`), so there is no second decode-error region.
    if peek_snapshot_frame_id(&snapshot_bytes).is_err() {
        stats.undecodable += 1;
        return;
    }
    let mut body = ShardBody::new(from, realm_fence, &snapshot_bytes);
    // ★ F6-4 (ruling PH74; the step 1 plan's §3.104 item 3 (b)): the sessions whose hand-over saw its own picture for the
    // first time in this frame; they join the gateway's set after the loop, which holds `&mut` of a session.
    let mut seen = Vec::new();
    // ★ The named sessions that have no picture of `from`: one of them can be a player who comes there (F8-16a, rule 14).
    let mut unopened = named.then(Vec::new);
    let targets = recipients.unwrap_or_else(|| sessions.subscribers_of(from));
    for session_id in targets {
        let Some(session) = sessions.by_session.get_mut(&session_id) else {
            // For a whole-realm frame the reverse index and `by_session` are kept in sync by
            // `open_sub`/the drain-sweep, so a missing session is an index/table desync (counted,
            // never silent). For a named recipient it is a session the shard still holds a dot for
            // and the gateway has already closed (a Bye racing the body): counted apart.
            if named {
                stats.interest_recipient_unsubscribed += 1;
            } else {
                stats.frame_sub_desync += 1;
            }
            continue;
        };
        // D-3 Slice 5b: a SELF-FENCED session no longer acts as authority — it is served NO frames (its
        // subs linger inert in the reverse index until the connection ends or a ResumeTicket adoption
        // re-homes it). A still-attaching session has no subs and is never in this index. Active only.
        // A NAMED recipient that is not Active is the attach racing the first body: counted.
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            if named {
                stats.interest_recipient_unsubscribed += 1;
            }
            continue;
        }
        // Resolve THIS session's sub + per-shard accepted fence off the wait-free hot `SubTable`,
        // then RELEASE that borrow (the values are `Copy`) so we may advance the cold watermark.
        // A subscriber-in-index ALWAYS has a `SubEntry` (republished together by `publish_subs`);
        // a `None` is an invariant breach, counted (C2 honesty floor), never silent.
        let table = session.hot.subs.load();
        let Some(entry) = table.lookup(from) else {
            if named {
                stats.interest_recipient_unsubscribed += 1;
            } else {
                stats.frame_sub_desync += 1;
            }
            unopened.iter_mut().for_each(|ids| ids.push(session_id));
            continue;
        };
        let picture = (entry.sub, entry.accepted);
        drop(table);
        if body.goes_to(session, picture, stats, outbox) {
            seen.push(session_id);
        }
    }
    sessions.own_pictures_seen.extend(seen);
    let said = (source_tick, realm_fence);
    sessions.early.hear(from, said, unopened, &snapshot_bytes);
}

/// ★ THE BODIES THAT CAME BEFORE THE WORD "THE PLAYER IS HERE" go to the client behind it (F8-16a, ruling PH83; the step 1
/// plan's §3.124 item 3b, rule 14; [`super::early`]): the word opened `picture`, the number of the picture and the fence
/// from which it accepts a body. A session that pauses gets no body, as in each tick of its pause.
///
/// **Example.** A player flies into their own ship, and the ship's row of the player comes one tick before the word. The
/// client gets the word and then that row.
pub(crate) fn on_picture_opened(
    from: NodeId,
    session_id: SessionId,
    entity: EntityId,
    picture: (SubId, Fence),
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let early = sessions.early.behind_the_word(from, session_id, entity);
    let session = sessions.by_session.get_mut(&session_id);
    let Some(session) = session.filter(|session| session.plays()) else {
        return;
    };
    let mut sees = false;
    for came in &early {
        let mut body = ShardBody::new(from, came.realm_fence, &came.bytes);
        sees |= body.goes_to(session, picture, stats, outbox);
    }
    sessions
        .own_pictures_seen
        .extend(sees.then_some(session_id));
}

/// One body of a computer on its way to the clients that read it.
struct ShardBody<'a> {
    from: NodeId,
    realm_fence: Fence,
    bytes: &'a [u8],
    /// SCALE-1: the snapshot body re-tagged ONCE per distinct sub-id into a SHARED `Arc`; the
    /// per-session fan-out is then a cheap fence check + refcount bump, never an O(entities)
    /// re-allocation per subscriber.
    ///
    /// There is NO per-pin memo beside it any more, because there is nothing to memoise: the shard already
    /// shipped every occupant measured in the frame of the realm the session is standing in. A router that
    /// re-expressed the body per pin had to hold every parent's authored placement of every child to do it —
    /// the world-wide graph this arc deleted — and it paid an O(entities) decode-and-re-encode per distinct
    /// pin on the one hop that must stay sub-millisecond. The re-tag is a leading-varint splice with
    /// no decode at all.
    retagged: BTreeMap<SubId, vd_sim::io::Bytes>,
    /// ★ THE BODY, DECODED AT MOST ONCE (ruling B88), and only when a session behind it wants its eye this beat.
    decoded: Option<Option<vd_wire::channels::SnapshotDatagram>>,
}

impl<'a> ShardBody<'a> {
    /// The body `bytes` of the computer `from`, whose sub id was read already ([`peek_snapshot_frame_id`]).
    fn new(from: NodeId, realm_fence: Fence, bytes: &'a [u8]) -> Self {
        ShardBody {
            from,
            realm_fence,
            bytes,
            retagged: BTreeMap::new(),
            decoded: None,
        }
    }

    /// The body goes to the client of `session` on its picture `sub`, which accepts it from the fence `accepted` on.
    /// Whether a hand-over of the session saw its own picture for the first time with it.
    fn goes_to(
        &mut self,
        session: &mut Session,
        (sub, accepted): (SubId, Fence),
        stats: &mut GatewayStats,
        outbox: &mut OutboundBox,
    ) -> bool {
        // Per-shard fence (NOT the session-global route fence): the source sub accepts source
        // frames at the source realm fence; the dest sub accepts dest frames at the dest realm
        // fence. A demoted old owner's stale frame is dropped + counted (fence rule 5).
        if self.realm_fence.is_stale_against(accepted) {
            stats.stale_frames_dropped += 1;
            return false;
        }
        // ★ THE EYE, ONCE A BEAT (ruling B88): the avatar's position in the realm it stands in, read off an accepted
        // frame of that realm's own shard; a frame that does not hold the avatar leaves the want for the next one.
        // ★ IN THE REALM THAT THE PLAYER STANDS IN, AND IN NO OTHER (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b): in
        // the ticks round a hand-over two computers say the player's row, the new one and the copy at the old one. The first
        // row that is read in a realm is the tick from which the client can be shown that realm ([`Session::arrived`]). And
        // only from the word on that the player is there ([`Session::is_there`]).
        if session.eye.wanted
            && session.is_there
            && let Some(entity) = session.eye.entity
            && let Some(seen) = super::artifact::avatar_at(&mut self.decoded, self.bytes, entity)
            && session.realm == Some(seen.realm)
        {
            session.eye.at = Some((seen.realm, seen.at));
            session.eye.vel = seen.vel;
            session.eye.wanted = false;
            session.arrived.get_or_insert((seen.realm, seen.tick));
        }
        // ★ F6-4 (ruling PH74; the step 1 plan's §3.104 item 3 (a)): an ACCEPTED frame forwarded to this session is its
        // own picture of `from`; each of its open hand-overs past its commit toward `from` has now seen it. A stale-dropped
        // frame (above) counts for nothing.
        let sees = session.see_own_picture(self.from);
        let bytes = self.bytes;
        let body =
            self.retagged.entry(sub).or_insert_with(|| {
                vd_sim::io::bytes(retag_snapshot_sub(bytes, sub).expect(
                    "the frame_id peek validated the sub varint, so the re-tag is infallible",
                ))
            });
        outbox.0.push((
            session.client,
            MsgClass::Snapshot,
            body.clone(),
            vd_sim::io::Durability::Ephemeral,
        ));
        sees
    }
}
