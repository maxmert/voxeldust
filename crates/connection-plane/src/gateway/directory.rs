//! THE DIRECTORY REPLIES: the session mint confirmed, and the realm heads the gateway routes on.
//!
//! Owns: the reply arms for the three obligations that ride this seam — the `Session` head that
//! confirms or denies a mint and re-confirms a live lease, the `Realm` head that resolves where
//! a session's home is currently running, and ★ the `Entity` head that says where a re-home took a
//! player (F4; `transfer::on_player_head` acts on it), or that nobody has the player any more (F8-17b; `seek`).
//!
//! Does NOT own: the directory's decision. A reply is believed on its fence, never on its
//! plausibility; a stale or refused record leaves the gateway exactly where it was.

use super::{
    GatewayConfig, GatewaySessions, GatewayStats, SessionPhase, close_session_at_head,
    demand_for_home, home_placement, on_home_realm_head, on_player_head, push_control,
    push_directory, push_to_shard, session_target,
};
use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::{SessionId, TickId};
use vd_sim::io::MsgClass;
use vd_sim::runtime::{ClockSample, LeaseClock, NodeIdentity, OutboundBox};
use vd_wire::channels::ServerControlMsg;
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::{
    AuthorityRef, DirectoryKey, DirectoryOp, DirectoryReply, OwnerRecord,
};
use vd_wire::session_flow::GatewayToShard;
use vd_wire::version::ProtoVersion;

/// Handle a directory reply. THREE gateway obligations ride this seam: the `Session` head confirms (or denies)
/// the mint, re-confirms an Active lease (D-3) and ★ ends a login that waits where its lease is gone (F8-16c), — RLM 5f-3d —
/// the `Realm` head names the node owning
/// a pre-Active session's DYNAMIC HOME realm (5f-3c discarded this arm), and ★ the `Entity` head of a player names
/// the shard that a re-home gave it to (F4; ruling PH50). Everything else (Ship heads,
/// CAS outcomes, clock samples) carries no gateway obligation.
pub(crate) fn on_directory_reply(
    reply: DirectoryReply,
    config: &GatewayConfig,
    identity: &NodeIdentity,
    (clock, leases): (&ClockSample, &LeaseClock),
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    // ★ THE PAUSE'S PROBE (F8-3): a reply proves the round trip to the directory, so the next recheck reads
    // the head of every fenced session (`liveness::renew_and_recheck_sessions`).
    sessions.directory_heard = true;
    let (session_id, record) = match reply {
        DirectoryReply::Head {
            key: DirectoryKey::Session(session_id),
            record,
        } => (session_id, record),
        // RLM 5f-3d — the dynamic-home route resolve (this arm used to be discarded).
        DirectoryReply::Head {
            key: DirectoryKey::Realm(home_rid),
            record,
        } => {
            // THE WINDOW LANE (Slice B, §2.6.2): EVERY `Realm` head answer feeds the window
            // derivation's realm→node map — the lawful source for a lineage ANCESTOR's node
            // (the cadence poll in `drive_windows` asks; this is the answer landing). Pruned
            // on the same beat to the realms the Active sessions actually name.
            if let Some(owner) = &record {
                let node = owner.authority.node();
                sessions.realm_heads.holds(home_rid, node, owner.fence);
                sessions.parents.is_served(home_rid, node, clock.local_tick);
            }
            on_home_realm_head(home_rid, record, sessions, stats, outbox);
            return;
        }
        // ★ WHERE A RE-HOME TOOK A PLAYER (F4; ruling PH50): the orchestrator sends this head by itself.
        DirectoryReply::Head {
            key: DirectoryKey::Entity(entity),
            record,
        } => {
            on_player_head(entity, record, config, sessions, stats, outbox);
            return;
        }
        // Ship heads, CAS outcomes and clock samples carry no gateway obligation.
        _ => return,
    };
    let Some(session) = sessions.by_session.get_mut(&session_id) else {
        // The session left while the reply was in flight, or it was never this life's.
        // ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (c)): a row that names this gateway is released.
        release_unheld(session_id, record, identity, config, stats, outbox);
        return;
    };
    // ★ THE GRANTED FENCE (F7-3; ruling PH65; the step 1 plan's §3.95 item 3 (c)): the directory grants a first lease
    // past its water, so a session that waits for its mint takes the fence of a head that names this gateway, and it is
    // granted at that fence (the Welcome, the attach, the inputs, the renewals and the revoke carry it). A head that
    // names another holder, or no record, stays a refusal; a session that holds a player keeps the exact test below.
    //
    // Example: a player logs out, and the directory's water is 6. The next login on this gateway asks for its session
    // at fence 1 and is granted at fence 7, so the gateway welcomes the client at fence 7.
    session.fence = match (&session.phase, record) {
        (SessionPhase::AwaitingDirectory, Some(head))
            if head.authority == AuthorityRef::Gateway(identity.node_id) =>
        {
            head.fence
        }
        _ => session.fence,
    };
    let no_record = record.is_none();
    let own = record.filter(|r| {
        r.authority == AuthorityRef::Gateway(identity.node_id) && r.fence == session.fence
    });
    let granted = own.is_some();
    // D-3 Slice 5b: an Active session's `Session`-head reply is a RECHECK round-trip (not a mint). An
    // affirming head RE-ARMS the proactive self-fence deadline (we just heard from the directory).
    //
    // ★ THE PAUSE (F8-3; ruling PH62; the step 1 plan's §3.92 item 3 (f), the track's decisions under PH30):
    // the head of a session that holds a player — `Active`, or `SelfFenced` by the lapse — decides it:
    // - this gateway at the session's fence: an `Active` session is confirmed; a fenced one is `Active` again
    //   with the same player (`sessions_resumed`), so its stick routes and its frames flow again;
    // - another holder, or no record: the lease is gone for good (this gateway never grants a session again
    //   once it is `Active`), so the client is closed at once (`sessions_closed_after_fence`) — the reactive
    //   fence no longer leaves an inert session behind (CORRECTED at the build: the design's text read "the
    //   next read closes it"; a second read would only repeat the same answer).
    //
    // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): A HEAD THAT IS TOO OLD CHANGES NOTHING
    // ([`LeaseTerms::confirmed_at`](vd_sim::directory::LeaseTerms::confirmed_at)): an `Active` session keeps its older
    // confirmation, and a fenced one stays fenced. Each session is renewed at each beat, fenced or not, so the answer at the next
    // recheck speaks of a fresh renewal.
    let held = match session.phase {
        SessionPhase::Active { entity } | SessionPhase::SelfFenced { entity } => Some(entity),
        SessionPhase::AwaitingDirectory
        | SessionPhase::AwaitingHomeRealm { .. }
        | SessionPhase::AwaitingAttach => None,
    };
    if let Some(entity) = held {
        let fenced = matches!(session.phase, SessionPhase::SelfFenced { .. });
        if let Some(record) = own {
            let Some(at) = config.lease_terms().confirmed_at(&record, clock, leases) else {
                stats.session_heads_too_old += 1;
                return;
            };
            session.confirmed_at = session.confirmed_at.max(at);
            session.phase = SessionPhase::Active { entity };
            stats.sessions_resumed += u64::from(fenced);
            return;
        }
        stats.sessions_self_fenced_revoked += u64::from(!fenced);
        close_session_at_head(session_id, no_record, config, sessions, stats, outbox);
        return;
    }
    // ★ A LOGIN THAT WAITS LEARNS THAT ITS SESSION IS OVER (F8-16c, ruling PH83; the step 1 plan's §3.125, rule B-12): the
    // session was welcomed at its fence and waits for its realm or for its shard. A head of its own changes nothing. Any
    // other head says that its lease is gone for good, so its client is told now, and not half a second after it got in.
    if !matches!(session.phase, SessionPhase::AwaitingDirectory) {
        if !granted {
            close_session_at_head(session_id, no_record, config, sessions, stats, outbox);
        }
        return;
    }
    if granted {
        // The mint is committed. Welcome the client; attach to the shard.
        //
        // RLM 5f-3d — ONE derivation for the whole dynamic decision (HR3, and the CRITIQUE-3 correctness
        // invariant): in DYNAMIC mode ([`GatewayConfig::dynamic_home_mode`] — the config gate `armed` AND
        // `clock.synced`) we server-derive the home demand ONCE here and use it for BOTH the seed emit and
        // the wait, so "a session entered `AwaitingHomeRealm` ⇒ a `SpinUp` demand was seeded for EXACTLY
        // that realm" holds by construction rather than by two agreeing conditions. In STATIC mode this is
        // `None` and everything below is the EXACT pre-5f-3d flow: phase `AwaitingAttach`, Welcome,
        // UniverseRate, `AttachSession` to `config.shard` — same order, same bytes, no extra head-read.
        //
        // MF3 — the gate is THREE-way, not two. `armed & !synced` must HOLD, never fall through to the
        // static arm: on an ARMED cluster `config.shard` is NOT this player's home (it may not even be a
        // live node), so attaching there would either serve the player from the WRONG shard undetected or
        // spin an unbounded attach retry with no TTL behind it (nothing sets `bootstrap_deadline`
        // on the static arm). Holding costs nothing and is invisible to the client: no Welcome yet, so no
        // client-visible artifact, and the `AwaitingDirectory` retry arm re-sends the IDEMPOTENT `LeaseGrant`
        // — the next reply (clock now synced) takes the dynamic arm. Counted, never silent. (That repeated
        // re-grant is also what keeps the already-committed lease fresh through the hold: an idempotent
        // re-grant at the same owner+fence REFRESHES `lease_expires`, so this hold needs no renewal of its
        // own — unlike the post-Welcome dynamic-home hold, which is why MF2 widened the renew set.)
        if config.seed_injector.armed & !clock.synced {
            stats.logins_held_pre_sync += 1;
            return;
        }
        // The ONE forest descend per login (5f-3d: every later re-drive reuses this coord). It
        // yields BOTH halves of the answer — which realm, and where inside it. The POSE half is
        // recorded in EVERY mode (T2's forced re-derivation: since the star became a body at
        // the home centre, an attach with no pose would drop the account inside the Star realm
        // — the static chain measured exactly that as a frozen unresolvable crossing); the
        // COORD half still gates the dynamic demand alone.
        let (coord, spawn) = home_placement(&config.seed_injector, session.account);
        session.spawn = Some(spawn);
        let home = if config.dynamic_home_mode(clock.synced) {
            // The home's path says who stands in whom, where nothing said it better (F8-15e): a home that is stored in
            // a hull can be older than the hull's last crossing.
            sessions.parents.stored(&coord, clock.local_tick);
            Some(coord)
        } else {
            None
        };
        // The lowered directory key of the very realm this login is about to demand.
        let home_rid = home.as_ref().map(RealmCoord::lowered);
        session.phase = match home_rid {
            // DYNAMIC: hold here until this realm's shard is routable (there is no node to attach to yet).
            // The phase carries ONLY the realm id — the lineage + the cadence anchor live once per realm in
            // `home_bootstraps` (indexed below).
            Some(home_rid) => SessionPhase::AwaitingHomeRealm { home_rid },
            // STATIC: the pre-5f-3d transition, unchanged.
            None => SessionPhase::AwaitingAttach,
        };
        // The STANDING home identity (never cleared — it outlives the phase payload); `None` when static.
        session.home_rid = home_rid;
        push_control(
            outbox,
            session.client,
            &ServerControlMsg::Welcome {
                version: ProtoVersion::CURRENT,
                session: session_id,
                session_fence: session.fence,
                epoch: clock.epoch,
            },
        );
        // Relay the cluster tick rate to a minor-1+ client (sender-gates-variants),
        // so it drives its render cursor at the server's rate, not a guess.
        if session.negotiated_minor >= 1 {
            push_control(
                outbox,
                session.client,
                &ServerControlMsg::UniverseRate {
                    tick_hz: config.tick_hz,
                },
            );
        }
        // Captured while the `session` borrow is live — the per-realm index insert below needs them once it
        // has ended.
        let account = session.account;
        let since = clock.own_time();
        // The DYNAMIC arm hands the descended lineage out here so the index insert can own it (the demand
        // consumes its own copy). `None` for a static login.
        let wait_seed: Option<(RealmId, RealmCoord)> = match home {
            // STATIC (the byte-identical default): attach to the session's routing target, which for a
            // session that never resolves a home IS `config.shard`.
            None => {
                push_to_shard(
                    outbox,
                    session_target(session, config),
                    MsgClass::Control,
                    &GatewayToShard::AttachSession {
                        session: session_id,
                        fence: session.fence,
                        account: session.account,
                        // ★ THE SAME POSE THE RETRY CARRIES (fixed 2026-08-21, the gate-pass arc).
                        // This used to send `None`, on the reasoning that a static login descends no
                        // realm so there is "nothing honest to send" — but the descent twelve lines
                        // above happens in EVERY mode precisely because T2 measured that an attach
                        // with no pose drops the account at the home centre, i.e. INSIDE the Star
                        // realm, as a frozen unresolvable crossing. And the retry in
                        // `liveness.rs` has always sent `session.spawn`, under a comment promising
                        // that "a re-attach must not be able to place the avatar anywhere else than
                        // the attempt it repeats".
                        //
                        // So the two producers of ONE value disagreed, and WHICH ONE the shard saw
                        // first decided where a static login landed. MEASURED on the process parity
                        // gate (2026-08-21, nine runs): the same two-account login landed both dots
                        // at the realm origin on six runs and at the T2 standoff (z =
                        // 1.0614053982415949e10 m) on three, with no input and no code change
                        // between them. It was invisible until the world became real — on the walk
                        // fixture the standoff is ZERO, so `None` and `Some(origin)` are the same
                        // place. The static process gates already fly from the standoff.
                        spawn: Some(spawn),
                    },
                );
                None
            }
            // RLM 5f-3c/5f-3d — THE TRUSTED GATEWAY SEED INJECTOR + THE DYNAMIC-HOME HOLD. This arm is the
            // cluster-attested proof an AUTHENTICATED login LANDED: it is reached ONLY strictly downstream
            // of `validate_login` success AND a directory-CAS-committed `Session` lease owned by THIS
            // gateway at THIS fence (`granted`), on the `AwaitingDirectory →` transition — so it fires
            // EXACTLY ONCE per login (a re-driven grant re-enters and returns at the
            // `AwaitingHomeRealm`/`AwaitingAttach`/`Active` guards above, never here). The demand carries
            // NO client-supplied coord: the client's only spatial input is its authenticated `AccountId`
            // (the abuse boundary — a raw client speaks only `ClientControlMsg`).
            //
            // We emit NO `AttachSession` here: the home shard does not exist yet. The client has already
            // been `Welcome`d (above) and stays held in `AwaitingHomeRealm` — no `Close`, no teleport, no
            // attach to a wrong shard — until the `Realm` head names its node.
            Some(home) => {
                let rid = home.lowered();
                // The BOUNDED hold (CRITIQUE-1): a deadline spanning this phase AND the dynamic-target
                // `AwaitingAttach`. `saturating_add` so a huge TTL cannot wrap into an instant expiry.
                session.bootstrap_deadline = Some(TickId(
                    clock
                        .local_tick
                        .0
                        .saturating_add(config.seed_injector.bootstrap_ttl_ticks),
                ));
                // (a) SEED the home demand — the whole ancestor chain spins up (the 5f-3a ride) — riding the
                // EXISTING `RealmDemand` arm on `MsgClass::Saga` (Reliable; the flow is `ReDriven`, so the
                // default `Ephemeral` is correct). NO new wire arm, no grown `AttachSession`. Built through
                // the SAME `demand_for_home` every re-drive uses (HR3).
                outbox.push_flow(
                    config.orchestrator,
                    MsgClass::Saga,
                    &InterShardFlow::RealmDemand(demand_for_home(
                        home.clone(),
                        account,
                        clock.universe_tick,
                    )),
                );
                // (b) POLL the home realm's directory head — the EXISTING `HeadRead`/`Head` pair, whose
                // reply carries the owning node once the spawned shard takes its realm lease.
                push_directory(
                    outbox,
                    config.orchestrator,
                    DirectoryOp::HeadRead {
                        key: DirectoryKey::Realm(rid),
                    },
                );
                Some((rid, home))
            }
        };
        // Index the member LAST: `session`'s borrow of `sessions` must end before this. `None` (static) ⇒
        // no-op ⇒ the bootstrap index stays empty on an unarmed gateway.
        if let Some((home_rid, coord)) = wait_seed {
            sessions.begin_home_wait(session_id, home_rid, coord, since, account);
        }
    } else {
        // Mint refused (id collision or foreign holder): close loudly; the client
        // retries login with a fresh Hello.
        stats.session_mints_refused += 1;
        let client = session.client;
        sessions.by_session.remove(&session_id);
        sessions.by_client.remove(&client);
        push_control(
            outbox,
            client,
            &ServerControlMsg::Close {
                reason: "session mint refused by the directory".to_owned(),
            },
        );
    }
}

/// ★ F7-6, A GATEWAY RELEASES A ROW THAT IT DOES NOT HOLD (ruling PH71; the step 1 plan's §3.101 item 3 (c); D-PHYS-1
/// (rrrrr); the track's decisions under PH30, NOT A RULING): a `Session` head whose record names this gateway, for a
/// session that is not in its book, is released at once (`LeaseRevoke` at the record's fence), counted by
/// `sessions_released_unheld`. A head with no record, or one that names another holder, does nothing, so the revoke's
/// own answer ends the exchange. The heads that come so: the directory's probe of a row of this gateway's earlier life
/// (the orchestrator's reaper, §3.101 item 3 (b)), and the answer to a read or a grant that was in flight when the
/// session left. Straight-line (HR5).
///
/// **Example.** The gateway's process starts again under its number. The directory still holds the row of a player of
/// its earlier life and sends its head; the new life holds no such session, so it releases the row, and the player's
/// copy on the planet leaves at its next ask.
fn release_unheld(
    session_id: SessionId,
    record: Option<OwnerRecord>,
    identity: &NodeIdentity,
    config: &GatewayConfig,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let Some(head) =
        record.filter(|head| head.authority == AuthorityRef::Gateway(identity.node_id))
    else {
        return;
    };
    push_directory(
        outbox,
        config.orchestrator,
        DirectoryOp::LeaseRevoke {
            key: DirectoryKey::Session(session_id),
            fence: head.fence,
        },
    );
    stats.sessions_released_unheld += 1;
}
