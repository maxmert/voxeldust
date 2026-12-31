//! THE WORLD BUILD AND THE INBOUND DISPATCH: where the gateway's systems are installed, and where
//! each delivered message is handed to one.
//!
//! Owns: the one registration a gateway binary calls, the schedule order, and the per-tick drain
//! that refuses a stranger's frame before any lane sees it.
//!
//! Does NOT own: any per-kind fork. The same systems are installed everywhere; configuration, not
//! code selection, decides what a deployment does.

use super::{
    GatewayConfig, GatewaySessions, GatewayStats, Parents, SessionMint, answer_the_prepares,
    compose_scenes, drive_pending_sessions, drive_windows, end_sessions_that_lost_a_word,
    expire_home_bootstrap, is_routable_shard, on_client_control, on_client_input,
    on_directory_reply, on_peer_gone, on_shard_control, on_shard_frame, on_shard_presence,
    on_shard_realm_frame, on_shard_roster, on_transfer_control, recompute_delivery_watermarks,
    refuse_unknown_sender, renew_and_recheck_sessions, self_fence_lapsed_sessions,
};
use bevy_ecs::prelude::{IntoScheduleConfigs, Res, ResMut, Schedule, World};
use vd_sim::io::{Inbound, MsgClass};
use vd_sim::runtime::{ClockSample, EndedPeers, InboundBox, LeaseClock, NodeIdentity, OutboundBox};
use vd_wire::intershard::InterShardFlow;

/// Install the gateway's systems and resources onto a node's world and schedule.
///
/// ★ `life` is this life's draw (F8-4; ruling PH63; the step 1 plan's §3.93): the gateway's session ids start from it,
/// so a gateway that starts again never proposes a session id of an earlier life; and so do the numbers of its copies
/// of the grounds (F8-15d). An argument, so no caller can leave it out: production draws it from the operating system's
/// own random source at each boot; a rig states it, and a rig that builds the gateway again gives it a new number.
pub fn register_gateway(
    world: &mut World,
    schedule: &mut Schedule,
    config: GatewayConfig,
    life: vd_sim::io::LifeDraw,
) {
    let session_seed = config.session_seed;
    let mut sessions = GatewaySessions::of(life);
    // ★ Who stands in whom, as the world itself says it (F8-15e): the realms that this gateway booted with.
    sessions.parents = Parents::of_world(config.seed_injector.world.regions());
    // ★ F8-16c (the step 1 plan's §3.126, rule C-5): the clock's follower gives it its beat, where the node has one.
    world.init_resource::<LeaseClock>();
    world.insert_resource(config);
    world.insert_resource(sessions);
    world.insert_resource(SessionMint::new(life, session_seed));
    world.insert_resource(GatewayStats::default());
    schedule.add_systems(
        (
            end_sessions_that_lost_a_word,
            process_gateway_inbound,
            forget_ended_shards,
            self_fence_lapsed_sessions,
            // RLM 5f-3d: the bounded dynamic-home bootstrap reaper. AFTER `process_gateway_inbound` so a
            // home head (or a `SessionAttached`) applied THIS tick pre-empts a spurious expiry — the same
            // ordering rationale as the self-fence — and BEFORE `drive_pending_sessions` so an expired
            // session is never re-driven after it was Closed. INERT for a static gateway (no session
            // carries a bootstrap window ⇒ no wire bytes ⇒ byte-identical).
            expire_home_bootstrap,
            drive_pending_sessions,
            renew_and_recheck_sessions,
            // THE WINDOW LANE (docs/design/window_lane.md §2.3): derive/open/close the
            // per-session chain windows + the keep-alive re-assert. AFTER the session drivers, so
            // a session promoted Active (or ended) THIS tick is served (or torn down) in the same
            // pass. INERT with zero Active sessions — zero window state, zero wire bytes.
            drive_windows,
            // THE WINDOW LANE's composer (§2.6/§4 — LIVE since Slice C1, the flag day): fold the
            // attested window statements per session at one universe tick and EMIT the composed
            // picture — the level on every epoch bump, the reliable delta on membership/body
            // change, the per-tick datagram on every fresh fold. LAST, after the ingest and the
            // window diff, so a level admitted this tick folds AND ships this tick (and a
            // crossing's swap level is ordered after the AuthorityChanged the inbound pass
            // pushed, on the same reliable stream — §2.7).
            compose_scenes,
        )
            .chain(),
    );
}

/// ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (c)): the greeting of a shard that ended goes. It stands
/// behind the inbound pass, because the last greeting of that shard can come in the tick of the word. The word comes
/// from the launcher that started the shard, so no shard that runs is ever forgotten here.
///
/// **Example.** Fifty ships land in an hour, and their computers end. The gateway held their fifty numbers for ever.
///
/// ★ And the body of each player who stood there is lost with it (F8-17b, [`super::seek`]).
fn forget_ended_shards(
    ended: Res<EndedPeers>,
    config: Res<GatewayConfig>,
    mut sessions: ResMut<GatewaySessions>,
) {
    for node in &ended.0 {
        let _ = sessions.announced_shards.remove(node);
    }
    super::seek::hears_who_ended(&ended.0, &config, &mut sessions);
}

/// ---------------------------------------------------------------------------
/// Control-plane systems (cold paths)
/// ---------------------------------------------------------------------------
#[allow(clippy::too_many_arguments)] // bevy system: each resource is one parameter
fn process_gateway_inbound(
    // ResMut (was Res): `on_transfer_control` `.take()`s the one-shot `reject_next_prepare` lever
    // (3g abort-leg). Every other read in this body (`config.orchestrator`, `config.is_known_shard`)
    // derefs the `ResMut` read-only, so no other edit.
    mut config: ResMut<GatewayConfig>,
    identity: Res<NodeIdentity>,
    clock: Res<ClockSample>,
    // ★ F8-16c (the step 1 plan's §3.126, rule C-5): the age of a session's lease is read on it.
    leases: Res<LeaseClock>,
    inbox: Res<InboundBox>,
    mut sessions: ResMut<GatewaySessions>,
    mut mint: ResMut<SessionMint>,
    mut stats: ResMut<GatewayStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    // Cold drain-sweep FIRST (off the hot path): remove subs that were marked `Draining` in a
    // PRIOR tick. A sub closed (marked Draining) while processing this tick's inbound stays
    // routable through the rest of this tick's batch (its straggler is drained), then is swept
    // at the START of the next tick — the one-tick grace (C2 / X1).
    sessions.sweep_draining();
    // ★ The silence of everybody is counted in this gateway's ticks too (F8-16a, `words.rs`).
    sessions.windows.spoken.is_now(clock.local_tick.0);
    for msg in &inbox.0 {
        let (from, class, bytes) = match msg {
            Inbound::Wire { from, class, bytes } => (*from, class, bytes),
            // THE TRANSPORT'S WORD ON A PEER (2026-09-05, the vanished-client wedge). A dialed-in
            // connection died, or a new process speaks for a node id: if that node holds a session,
            // the session ends. A notice about a shard is not a session fact and changes nothing here.
            // ★ F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (e)): a client's connection IS its session, so
            // `ConnectionLost` names a client, and it stands behind the client's last word and before the first word of
            // the next connection of that client. What is staged toward the client at this place is for nobody, also
            // where no session stands. Example: a login with a wrong ticket is answered, and the player's link drops in
            // that tick. The answer must not wait here for the player's next login and end it.
            Inbound::PeerReset { node, cause } => {
                on_peer_gone(
                    *node,
                    *cause,
                    &config,
                    &mut sessions,
                    &mut stats,
                    &mut outbox,
                );
                if *cause == vd_sim::io::PeerResetCause::ConnectionLost {
                    outbox.forget_peer(*node);
                }
                continue;
            }
            // A reliable frame toward a CLIENT could not be delivered: that client is gone. Toward a shard it is the
            // saga runtime's business (liveness), not a session's. The io-prod mesh says it never about a client
            // (F8-15a): it dials no client, and the end of a client's link is a `PeerReset`. The harness's fabric still
            // can.
            Inbound::NodeUnreachable { to, .. } => {
                on_peer_gone(
                    *to,
                    vd_sim::io::PeerResetCause::ConnectionLost,
                    &config,
                    &mut sessions,
                    &mut stats,
                    &mut outbox,
                );
                continue;
            }
            // A local shed says nothing about anybody's liveness, and a link that stands again is no word of a session.
            // ★ F8-15a (the step 1 plan's §3.118 item 3 (n)): a full lane sheds nothing any more. What the lane does
            // not take waits, and the ground's serve asks for room first, so there is nothing to send again.
            Inbound::SendShed { .. } | Inbound::NodeReachable { .. } => continue,
        };
        // Node-class dispatch (FORK 5): orchestrator → routable-shard → client-fallthrough. The orderING
        // (orchestrator first) keeps a shard NodeId from ever colliding with the orchestrator role; node
        // roles are disjoint by construction. The shard test is the STABLE `config.known_shards` UNION the
        // RUNTIME `dynamic_shards` roster of demand-spawned home shards (5f-3d), NEVER the mutable
        // per-session `subscribed_shards` — so a subscription refcount slip cannot mis-class a client.
        if from == config.orchestrator {
            match class {
                // The orchestrator→gateway Saga class carries an InterShardFlow envelope:
                // a DirectoryReply (session-grant head) OR a Saga(TransferControl) command.
                // Decode ONCE and dispatch by variant (the dispatch split that lets them
                // coexist on one class without mis-decoding into each other).
                MsgClass::Saga => match postcard::from_bytes::<InterShardFlow>(bytes) {
                    Ok(InterShardFlow::DirectoryReply(reply)) => on_directory_reply(
                        reply,
                        &config,
                        &identity,
                        (&clock, &leases),
                        &mut sessions,
                        &mut stats,
                        &mut outbox,
                    ),
                    // The TransferControl consumer (the gateway counterpart to the saga
                    // runtime): the no-authority-move phases (1c.2); the route-touching
                    // phases park until 1c.3/1c.4.
                    Ok(InterShardFlow::Saga(cmd)) => on_transfer_control(
                        cmd,
                        &mut config,
                        &mut sessions,
                        &mut stats,
                        &mut outbox,
                    ),
                    // WHO MAY BE HEARD, from the party that decides it. The ownership record's list of
                    // realm-holding nodes replaces three inferences: a boot roster that cannot know about
                    // a realm spun up later, a node's own claim about itself, and a transfer's claim that
                    // died with the transfer. Applied as a LEVEL — the whole set, latest tick wins — so a
                    // missed message is corrected by the next change rather than leaving this router deaf
                    // to a live shard.
                    Ok(InterShardFlow::ShardRoster(roster)) => {
                        on_shard_roster(roster, &mut sessions, &mut stats);
                    }
                    // ★ THE SKY FOLLOWS THE HULL (the ruler switch, slice 5; F8-15e): where a driven realm
                    // stands, for every chain that holds it.
                    Ok(InterShardFlow::ExteriorMoved(moved)) => {
                        let now = clock.local_tick;
                        super::home::on_exterior_moved(&moved, now, &mut sessions, &mut stats);
                    }
                    Ok(_) | Err(_) => stats.undecodable += 1,
                },
                // Membership (clock sync) is consumed by the follower system.
                MsgClass::Membership => {}
                _ => stats.undecodable += 1,
            }
        } else if matches!(class, MsgClass::Saga) {
            // RLM 5f RG-3: the ONLY non-orchestrator `Saga` frame is a demand-spawned shard's reactive
            // greeting (`ShardPresence`) — a routable shard sends Control/Snapshot/RealmSnapshot and a client
            // Control/Input, never Saga. It names no route: the gateway asks the orchestrator for the shard's
            // address when it first has something to say to it. Hoisted ABOVE `is_routable_shard` because a
            // greeting arrives BEFORE the shard is on the runtime roster (it becomes routable only when a
            // session's home resolves), so it would otherwise fall to the client arm and be miscounted
            // `undecodable`.
            on_shard_presence(from, bytes, &mut sessions, &mut stats);
        } else if is_routable_shard(&config, &sessions, from) {
            match class {
                // ★ Both lanes carry the same message type (F8-15a): on the Bulk lane come the answers to this
                // gateway's wants of the ground.
                MsgClass::Control | MsgClass::Bulk => on_shard_control(
                    from,
                    bytes,
                    &config,
                    &clock,
                    &mut sessions,
                    &mut stats,
                    &mut outbox,
                ),
                MsgClass::Snapshot => {
                    on_shard_frame(from, bytes, &mut sessions, &mut stats, &mut outbox);
                }
                MsgClass::RealmSnapshot => {
                    on_shard_realm_frame(from, bytes, &config, &mut sessions, &mut stats);
                }
                _ => stats.undecodable += 1,
            }
        } else {
            // A client connection.
            match class {
                MsgClass::Control => on_client_control(
                    bytes,
                    from,
                    &config,
                    &identity,
                    &mut sessions,
                    &mut mint,
                    &mut stats,
                    &mut outbox,
                ),
                MsgClass::Input => {
                    on_client_input(bytes, from, &config, &mut sessions, &mut stats, &mut outbox);
                }
                // NEITHER a shard, NOR a class a client may send. That is a fact about the SENDER, not
                // about the bytes, and it used to share an outcome with "a client sent rubbish". See
                // `refuse_unknown_sender`.
                _ => refuse_unknown_sender(from, *class, &sessions, &mut stats),
            }
        }
    }
    // After draining the tick's inbound, report each open hand-over whose session's own picture of its destination
    // forwarded a frame after its commit (★ F6-4, the step 1 plan's §3.104; 1d.5a's pass over every watcher before it).
    // Run once per tick, NOT per frame — no 20Hz regression (D-24).
    recompute_delivery_watermarks(&mut sessions, &config, &mut outbox);
    // ★ And answer each prepare whose destination this gateway hears now (F8-16a, rule 8): after the inbound, because a level
    // of this tick can be the first one.
    answer_the_prepares(&config, &clock, &mut sessions, &mut outbox);
}
