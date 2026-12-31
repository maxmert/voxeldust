//! WHAT A SHARD SAYS BACK: the attach/detach lifecycle and a demand shard's greeting.
//!
//! Owns: the shard-control reply arms — a session attached, detached, refused — and the greeting of a
//! demand-spawned shard, which ADMITS THE SENDER'S WORDS: from then on this gateway reads what that node says as a
//! shard's word (`GatewaySessions::announced_shards`). It gives no address: where the shard listens, this node asks the
//! orchestrator.
//!
//! Does NOT own: the shard's authority. Which node holds a realm is the directory's answer, learned
//! through `directory`; nothing here promotes a peer by having heard from it.

use super::routing::push_bulk;
use super::{
    GatewayConfig, GatewaySessions, GatewayStats, Session, SessionPhase, WindowRow,
    announce_own_entity, fan_entity_removed, fan_out_of_interest, on_picture_opened,
    on_window_relayed, on_window_row, session_target, store_route,
};
use vd_core::pose::RealmId;
use vd_core::{EntityId, Fence, NodeId, SessionId};
use vd_sim::runtime::{ClockSample, OutboundBox};
use vd_wire::channels::{ServerControlMsg, SubId};
use vd_wire::intershard::{InterShardFlow, ShardPresence};
use vd_wire::session_flow::ShardToGateway;

/// RLM 5f RG-3 — consume a demand shard's reactive greeting. It admits the sender's words (below) and claims
/// NOTHING else: no address (the gateway asks the orchestrator for it), no realm, no `dynamic_shards` role —
/// a presence has no session and no lifetime. A body that is not a `ShardPresence` (any other
/// `InterShardFlow` arm, or undecodable bytes) counts `undecodable` exactly as the pre-RG-3 fallthrough did.
pub(crate) fn on_shard_presence(
    from: NodeId,
    bytes: &[u8],
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    match postcard::from_bytes::<InterShardFlow>(bytes) {
        Ok(InterShardFlow::ShardPresence(ShardPresence { local_tick })) => {
            stats.presence_announces += 1;
            // THE GREETING NOW ADMITS THE NODE, and this line is why the fleet was mute.
            //
            // It used to be "learned for reply, no roster claim": the mesh learned a return lane, and the
            // node stayed a stranger for dispatch. So a demand-spawned shard could boot, hold a realm,
            // own a player and speak every tick, and every word was discarded — measured on this gate at
            // 14,884 refused frames from one cluster, all from the very planet the player had re-homed
            // into. The player was authoritative there and had never once been told where they were.
            //
            // Node class is a LIFECYCLE fact and it now comes from the node's own announcement over the
            // authenticated mesh, for as long as it keeps announcing. It is NOT a transfer's claim: the
            // old admission rode `PrepareSubscribe`, so a node was a shard only while a hand-off said so,
            // which is a fact about one hand-off standing in for a fact about a process.
            //
            // ⚠ WHAT THIS LEANS ON, stated rather than assumed: "I am a shard" is SELF-ASSERTED over the
            // shared cluster credential — the same boundary every other inter-node claim already trusts,
            // and the same one DEFERRED.md records as insufficient for a real deployment (D-RLM-8), with
            // the cloud preflight already REFUSING demand mode until per-node trust lands (D-RLM-7). So
            // this admits exactly what that veto already contains, and no more. The orchestrator-attested
            // version is the upgrade that rides with per-node trust, not a second mechanism.
            if sessions.announced_shards.insert(from) {
                tracing::info!(
                    from = from.0,
                    local_tick = local_tick.0,
                    "shard announced itself — admitted for dispatch, so what it says can reach players",
                );
            }
        }
        Ok(_) | Err(_) => stats.undecodable += 1,
    }
}

/// ★ THE PLAYER STANDS IN THE REALM THAT THIS PICTURE SHOWS (F4; ruling PH50; the step 1 plan's §3.77 item 5): one function for
/// a picture that the holder's word just opened, and for one that is open already when a re-home brings the player back.
/// - THE REALM follows the avatar: the picture's FRAME names it (`CommitAuthority` names a node and a directory key,
///   neither of which says which realm that is). The composer reads the realms round it in the book ([`super::Parents`])
///   next pass, bumps the origin epoch, and emits the swap level — ordered AFTER the `AuthorityChanged` below on the same
///   reliable stream (§2.7).
/// - THE EYE (ruling B88) is read again off this realm's frames, ★ and the picture turns to this realm when the first own
///   row in it is here (F8-16a, [`Session::arrived`]).
/// - THE READ-PLANE RE-POINT (FORK 0a) announces BOTH signals: a node-aware client re-points its render authority to `sub`
///   via `AuthorityChanged`; a pure-renderer client (minor >= 2) already renders this entity latest-wins by EntityId and
///   just re-confirms `OwnEntity` (idempotent). The client learns WHICH entity is its avatar, never WHICH node.
///
/// **Example.** A player flies from System 7 into the galaxy, sees the galaxy, and the galaxy's shard dies. The picture of
/// System 7 is still open: the player stands in System 7 again, under the galaxy and then System 7.
pub(crate) fn avatar_stands_in(
    session: &mut Session,
    entity: EntityId,
    sub: SubId,
    realm: RealmId,
    outbox: &mut OutboundBox,
) {
    session.realm = Some(realm);
    session.arrived = None;
    session.eye.entity = Some(entity);
    session.eye.wanted = true;
    announce_own_entity(
        outbox,
        session.client,
        session.negotiated_minor,
        entity,
        sub,
    );
}

/// Handle a shard control reply (attach/detach lifecycle), from shard `from`.
pub(crate) fn on_shard_control(
    from: NodeId,
    bytes: &[u8],
    config: &GatewayConfig,
    clock: &ClockSample,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let Ok(msg) = postcard::from_bytes::<ShardToGateway>(bytes) else {
        stats.undecodable += 1;
        return;
    };
    match msg {
        ShardToGateway::SessionAttached {
            session: session_id,
            entity,
            frame,
            realm_fence,
        } => {
            // 5f-3d: the sub + the route must land on the session's ROUTING TARGET (its resolved home
            // shard, else the static `config.shard`), captured while we hold the session below — as is its
            // home realm, so the per-realm bootstrap can be left once the borrow ends.
            let target;
            let home_rid;
            {
                let Some(session) = sessions.by_session.get_mut(&session_id) else {
                    // Attach reply for a session that left meanwhile: ignore (the
                    // detach path already ran).
                    return;
                };
                // Promote ONLY from AwaitingAttach. A duplicate reply for an already-Active session is
                // idempotent (as before); CRUCIALLY a late/duplicate `SessionAttached` straggler must
                // NEVER resurrect a `SelfFenced` session (D-3 Slice 5b) — `SessionAttached` is re-emitted
                // on every `AttachSession` retry and rides the gateway↔shard link, which can be HEALTHY
                // while the gateway↔orchestrator link (that drove the self-fence) is partitioned, so a
                // straggler can arrive after `Active → SelfFenced`. Re-promoting it would re-arm the grace
                // clock and resume input/frame egress — re-opening the exact split-brain window the
                // self-fence exists to close. (AwaitingDirectory — an attach before the grant — is
                // likewise not promotable here.) ★ F8-3: only the session's own head, which names this
                // gateway at the session's fence, makes a fenced session `Active` again
                // (`directory::on_directory_reply`).
                if !matches!(session.phase, SessionPhase::AwaitingAttach) {
                    return;
                }
                // THE sole route-mutation primitive: one atomic store (P2 NOW drives this same
                // `store_route` from `CommitAuthority`'s `store_holder`). Attach SETS a fresh
                // realm fence (its distinct carry policy); commit/cut CARRY it.
                let authority = session.hot.route.load().authority;
                store_route(&session.hot, authority, realm_fence, None);
                session.phase = SessionPhase::Active { entity };
                // ★ WHAT THE SHARD SENT WHILE THE SESSION ACTIVATED goes out now (2026-09-22).
                flush_held_bulk(session, stats, outbox);
                // The player stands in the realm of the attach's frame.
                // ★ THE CHAIN REACHES THE ROOT ON A STATIC ATTACH TOO (owner ruling 2026-09-02 R9 step 2). A one-realm
                // chain opens no window on the parent and lifts no sky anchor — MEASURED on the dual cluster: the
                // star-sky gate held 233,220 stars and drew none. The gateway's book knows the world that it booted with
                // and each login's home (F8-15e). For a realm that neither names (a built one, attached to statically)
                // the chain ends open: counted here, and the next beat asks where the realm stands.
                session.realm = Some(frame.realm());
                let chain = sessions.parents.chain(frame.realm());
                stats.attach_lineage_unresolved += u64::from(chain.is_open);
                sessions
                    .parents
                    .is_served(frame.realm(), from, clock.local_tick);
                // RLM 5f-3d: the pre-Active bootstrap window CLOSES here — the session is LIVE, so the
                // bounded TTL no longer applies to it. Already `None` for a static session (byte-identical).
                session.bootstrap_deadline = None;
                target = session_target(session, config);
                home_rid = session.home_rid;
                // D-3 Slice 5b: going Active IS a fresh round-trip confirmation (the directory granted
                // and the shard attached) — arm the self-fence deadline from here.
                session.confirmed_at = clock.heard_since();
                session.is_there = true;
            }
            // RLM 5f-3d: the `Active` promote is THE terminator of this session's home bootstrap — it leaves
            // the per-realm wait HERE (the head resolve deliberately does not, so the demand stays re-seeded
            // across the attach round-trip). The realm's entry is pruned with its last member, so a fully
            // attached mass login leaves the index empty. `None` (a static session) is the no-op arm.
            sessions.end_home_wait(session_id, home_rid);
            // ★ The session is in the world: the directory's head of its player finds it (F4).
            sessions.by_entity.insert(entity, session_id);
            // Open the login sub on the session's routing TARGET at the realm fence — the FIRST `open_sub`
            // caller (the transfer dest is the second, 1d.2b). `open_sub` pushes
            // SubscriptionOpened BEFORE publishing the SubTable (X1) and indexes the fan-out.
            let sub = sessions
                .open_sub(session_id, target, frame, realm_fence, outbox)
                .expect("session present (we just held it above this tick)");
            let session = sessions
                .by_session
                .get_mut(&session_id)
                .expect("session present");
            // ★ THE AVATAR, for the eye the ground's pieces are chosen from (ruling B88): read off the next frame.
            session.eye.entity = Some(entity);
            session.eye.wanted = true;
            session.eye.missed = Default::default(); // the player is there (F8-17b)
            announce_own_entity(
                outbox,
                session.client,
                session.negotiated_minor,
                entity,
                sub,
            );
            // The composed scene (proto_minor 18): the login LEVEL is emitted by the composer —
            // `compose_scenes` — the pass after this session's chain windows confirm (the first
            // fold bumps the epoch 0→1 and ships the full level + datagrams). Nothing scene-shaped
            // is emitted here any more: one author, one lane, one moment (§2.4).
        }
        ShardToGateway::SessionDetached { .. } => {
            // The session was already removed on Bye; the confirmation closes the loop.
        }
        ShardToGateway::SubscriptionReady {
            session: session_id,
            entity,
            frame,
            realm_fence,
        } => {
            // FORK 0a (Track R / 1d.2b): the dest (`from`) adopted the crossing entity and is
            // readable. Open a SECOND per-session sub on `from` at the DEST realm fence and
            // RE-POINT the avatar's render authority to it — the read-plane analog of the
            // write-plane `CommitAuthority`. The client then composites the source copy as
            // non-authoritative (renders the avatar ONCE, from the dest sub — invariant A1).
            //
            // ★ The word names the realm that the shard serves, and so it teaches the book also where it is refused below
            // (F8-15e).
            let (realm, now) = (frame.realm(), clock.local_tick);
            sessions.parents.is_served(realm, from, now);
            let Some(session) = sessions.by_session.get_mut(&session_id) else {
                stats.transfer_unroutable += 1; // absent session: counted, never a panic
                return;
            };
            let is_holder = from == session_target(session, config);
            session.is_there |= is_holder;
            session.slot = session.slot.filter(|_| !is_holder); // its answer (F8-16c)
            if session.subs.contains_key(&from) {
                // Its picture is open: the word is said again, or the player came back into it (`avatar_stands_in` ran
                // with the move of the stick).
                return;
            }
            // ★ ONLY THE ROUTE'S OWN SHARD SPEAKS FOR THE PLAYER (F4; ruling PH50; the step 1 plan's §3.77 item 5). A shard
            // becomes the holder only after this gateway's `Committed`, and a re-home's holder only after the directory
            // gave it the player, so a lawful word comes from the shard that the route names. Example: the orchestrator
            // took the galaxy's shard as dead and the player is back in System 7; the galaxy's old word comes late and
            // moves nothing. Where the head of a re-home comes after the new holder's word, that word is refused here and
            // the holder says it again when the input slot reaches it.
            if !is_holder {
                stats.former_holder_words_refused += 1;
                return;
            }
            // (What the way in says of the realm round this one is read each tick, from the prepare on: `window_lane.rs`,
            // F8-16a.)
            let sub = sessions
                .open_sub(session_id, from, frame, realm_fence, outbox)
                .expect("session present (held immutably just above this tick)");
            let session = sessions
                .by_session
                .get_mut(&session_id)
                .expect("session present (held immutably just above this tick)");
            avatar_stands_in(session, entity, sub, realm, outbox);
            let picture = (sub, realm_fence);
            on_picture_opened(from, session_id, entity, picture, sessions, stats, outbox);
        }
        ShardToGateway::RealmSceneDelta { .. } => {
            // ★TOMBSTONE (Slice C2, minor 19): the per-observer scene delta's PRODUCER is deleted
            // (§2.9 shrinks that emit to the ids-only membership verdict) and its client fan went
            // at the Slice-C1 flag day. A frame still decodes — its discriminant is reserved
            // forever — so it lands here: counted, dropped, never served.
            stats.old_scene_deltas_dropped += 1;
        }
        // THE REMOVE MESSAGE's fan (proto_minor 14, D-4(a)): the shard permanently stopped
        // emitting `entity` — every Active subscriber of that shard is told to evict its track,
        // each checked against ITS per-shard accepted fence and ITS negotiated minor.
        ShardToGateway::EntityRemoved {
            realm_fence,
            entity,
            at,
        } => {
            fan_entity_removed(from, realm_fence, entity, at, sessions, stats, outbox);
        }
        // THE INTEREST (D-9, slice 2): one occupant left ONE observer's interest. Delivered to that
        // session alone as the existing remove message — the client wire is unchanged.
        ShardToGateway::EntityOutOfInterest {
            realm_fence,
            session,
            entity,
            at,
        } => {
            fan_out_of_interest(
                from,
                realm_fence,
                session,
                entity,
                at,
                sessions,
                stats,
                outbox,
            );
        }
        // ★ THE BULK RELAY (slice 8c stage C4c, the artifact ship): a shard's bytes for the sessions
        // it NAMES are relayed to each one as `ServerControlMsg::ArtifactPart`, never decoded here;
        // a session that is not Active, not behind this gateway, or negotiated under minor 32 is
        // skipped and counted. ★ No tile rides it since ruling B88 (one path: every viewer's tiles
        // come from the realm's cache); it stays the relay for what a realm owes named sessions
        // (slice 9's rows). A shard's answer to an ARTIFACT WANT rides the REALM audience and is
        // CACHED for every session that draws the realm (`artifact.rs`, the far-view ship). The
        // window-holder audience has no producer and stays COUNTED.
        ShardToGateway::BulkFor {
            realm_fence,
            audience,
            bytes,
        } => match audience {
            vd_wire::session_flow::BulkAudience::Sessions(named) => {
                relay_bulk(from, realm_fence, &named, bytes, sessions, stats, outbox);
            }
            vd_wire::session_flow::BulkAudience::Realm(realm) => {
                super::artifact::cache_artifact_part(
                    from,
                    realm,
                    bytes,
                    clock.local_tick,
                    sessions,
                    stats,
                );
            }
            vd_wire::session_flow::BulkAudience::WindowHolders(_) => {
                stats.bulk_for_unrouted += 1;
            }
        },
        ShardToGateway::Frame { .. }
        | ShardToGateway::FrameFor { .. }
        | ShardToGateway::RealmFrame { .. } => {
            // Entity/realm frames ride the Snapshot / RealmSnapshot datagram classes; one on the
            // reliable Control stream is a peer bug (FA-2c: a RealmFrame is forwarded by
            // `on_shard_realm_frame`, dispatched from `MsgClass::RealmSnapshot`, never here).
            stats.undecodable += 1;
        }
        // THE WINDOW LANE (docs/design/window_lane.md §2.2): every row is ATTESTED fail-closed
        // (known window, roster-head sender, admissible body) and then INGESTED into the
        // window's composer state (Slice B — `window.rs`, shadow-first: measured, never served).
        // The reliable lanes (bodies, membership) arrive here on Control; the per-tick
        // `WindowFrame` datagram arrives via `on_shard_realm_frame` — BOTH run the ONE
        // `on_window_row` rule.
        ShardToGateway::WindowFramePart {
            window,
            at,
            part,
            parts,
            hop,
            rows,
            ..
        } => on_window_row(
            from,
            window,
            WindowRow::part(at, hop, rows, part, parts),
            config,
            sessions,
            stats,
        ),
        // The older arm, read as a whole one-part frame (minor 35).
        ShardToGateway::WindowFrame {
            window,
            at,
            hop,
            rows,
            ..
        } => on_window_row(
            from,
            window,
            WindowRow::part(at, hop, rows, 0, 1),
            config,
            sessions,
            stats,
        ),
        // ★ RETIRED (S11, owner ruling 2026-08-27 — "we're passing the Galaxy just once over reliable
        // lane"). No shard states a sky any more: the GATEWAY folds the galaxy at boot and states it
        // once (`window_lane::emit_sky`). A shard folded its sky from the realms IT booted, which made
        // the sky a property of which shard you were subscribed to.
        //
        // The FORWARDING is deleted rather than left dormant. Dead code that tests keep exercising is a
        // false green — the tests pass over a path production never uses, and this session already
        // found two gates that certified nothing. Counted here so a shard that has not caught up is
        // VISIBLE rather than silently dropped.
        ShardToGateway::StarCatalogue { .. } | ShardToGateway::StarSkyAlive { .. } => {
            stats.sky_from_shard_refused += 1;
        }
        ShardToGateway::WindowStaticRows {
            window,
            rows,
            authored_at,
            ..
        } => {
            on_window_row(
                from,
                window,
                WindowRow::StaticRows { rows, authored_at },
                config,
                sessions,
                stats,
            );
        }
        ShardToGateway::WindowBody {
            window,
            subject,
            stmt,
            authored_at,
            ..
        } => {
            on_window_row(
                from,
                window,
                WindowRow::Body {
                    subject,
                    stmt,
                    authored_at,
                },
                config,
                sessions,
                stats,
            );
        }
        ShardToGateway::WindowMembership {
            window,
            added,
            removed,
        } => {
            on_window_row(
                from,
                window,
                WindowRow::Membership { added, removed },
                config,
                sessions,
                stats,
            );
        }
        // THE Q2 RELAY's forward leg (Slice C1, mesh minor 17; owner-approved 2026-08-16 —
        // owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): a live child's
        // sealed self-authored statements, forwarded verbatim by its parent. Admitted HERE,
        // against the CHILD's identity, by `on_window_relayed`.
        ShardToGateway::WindowRelayed {
            window,
            child,
            child_fence,
            statements,
            interior,
            ..
        } => {
            on_window_relayed(
                from,
                window,
                child,
                child_fence,
                &statements,
                interior,
                config,
                sessions,
                stats,
            );
        }
    }
}

/// ★ THE RELAY of one shard's bulk bytes to the sessions it named: each Active session behind this
/// gateway whose sub on `from` is at or past the shard's fence, and whose negotiated minor knows
/// the arm, gets the bytes as one `ArtifactPart`; every other name is counted, never guessed at.
/// ★ HOW MUCH OF A SHARD'S BULK A SESSION HOLDS WHILE IT ACTIVATES, in bytes (2026-09-23;
/// before it a COUNT of sixty-four parts, the oldest dropped, which would throw away the head and
/// the coarsest pyramid levels of any planet whose burst outran the activation — a bound made
/// right on reading, no loss to it measured). The home planet's whole
/// artifact is about sixteen megabytes (the pyramid's six levels at two words a node, the coast
/// mask, the tiles under the boots); sixteen of those hold a session that wakes in a system of
/// many bodies. Past the cap the NEWEST part is refused and counted, so what a session holds is
/// what arrived first — the heads and the coarse levels, which are what its first frame needs. A
/// session that never activates is closed by its own TTL, so the hold is bounded in time too.
pub(crate) const HELD_BULK_BYTES_CAP: usize = 16 * 16 * 1024 * 1024;

/// ★ THE HELD BULK DELIVERED on the session's activation, in the order it arrived.
pub(crate) fn flush_held_bulk(
    session: &mut super::session::Session,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    for bytes in std::mem::take(&mut session.held_bulk) {
        push_bulk(
            outbox,
            session.client,
            &ServerControlMsg::ArtifactPart { bytes },
        );
        stats.artifact_parts_relayed += 1;
    }
}

pub(crate) fn relay_bulk(
    from: NodeId,
    realm_fence: Fence,
    named: &[SessionId],
    bytes: Vec<u8>,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    if named.is_empty() {
        stats.bulk_for_unrouted += 1;
        return;
    }
    for session_id in named {
        let Some(session) = sessions.by_session.get_mut(session_id) else {
            stats.bulk_for_unrouted += 1;
            tracing::warn!(
                ?session_id,
                ?from,
                "a shard's bulk names a session this gateway does not hold"
            );
            continue;
        };
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            // ★ HELD, NOT DROPPED: the shard already counts these bytes as sent. ★ AND THE HOLD
            // IS BOUNDED IN BYTES, THE NEWEST REFUSED (2026-09-23): the shard ships a planet's
            // artifact head first and its coarsest level next, and a count cap that dropped the
            // OLDEST would throw exactly those away for a session that activates slowly — and no
            // request lane exists to ask for a lost part. A message that would carry the hold
            // past its byte cap is refused and counted instead, so what arrived first is what the
            // session gets. Stated, not measured: no session was seen to lose a part to the old
            // cap (the twelve urgent chunks that led here were far planets whose artifacts had not
            // arrived at all, `docs/design/DEFERRED.md`), so this is a bound made right, not a cure.
            let held: usize = session.held_bulk.iter().map(Vec::len).sum();
            if held + bytes.len() > HELD_BULK_BYTES_CAP {
                stats.bulk_for_unrouted += 1;
                continue;
            }
            session.held_bulk.push(bytes.clone());
            stats.bulk_for_held += 1;
            continue;
        }
        let stale = session
            .hot
            .subs
            .load()
            .lookup(from)
            .is_some_and(|entry| realm_fence.is_stale_against(entry.accepted));
        if stale {
            stats.bulk_for_unrouted += 1;
            tracing::warn!(
                ?session_id,
                ?from,
                ?realm_fence,
                "a shard's bulk carries a stale realm fence for the session"
            );
            continue;
        }
        if session.negotiated_minor < 32 {
            stats.bulk_for_unrouted += 1;
            tracing::warn!(
                ?session_id,
                ?from,
                minor = session.negotiated_minor,
                "a shard's bulk for a session under the minor that reads it"
            );
            continue;
        }
        push_bulk(
            outbox,
            session.client,
            &ServerControlMsg::ArtifactPart {
                bytes: bytes.clone(),
            },
        );
        stats.artifact_parts_relayed += 1;
    }
}
