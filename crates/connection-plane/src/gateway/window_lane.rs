//! THE WINDOW LANE, gateway side: which windows to hold open, what may be admitted through them,
//! and the fold that becomes a client's scene.
//!
//! Owns: the per-tick derivation of the wanted window set from the chains that the Active sessions stand in,
//! the keep-alive that re-asserts them, the admission rules every arriving statement must pass
//! (sender is the head, subject is on the author's own attested roster, newest-wins), the park-and-
//! drain for statements that raced their author's first roster, and the composer pass.
//!
//! Does NOT own: the world. The gateway composes from statements REALMS authored about themselves
//! and about their own direct children; it never regenerates a placement, never opens a sealed
//! relay, and never invents a row for a realm that is not running (SL3).

use super::{
    Chain, GatewayConfig, GatewaySessions, GatewayStats, GatewayWindow, Parents, SessionPhase,
    SubState, WindowBook, child_of, push_bulk, push_control, push_directory, push_picture,
    push_to_shard, session_target, turn_of, window_keepalive_cadence, window_tuning,
};
use crate::look::LookTable;
use crate::scene::{Picture, change_in_parts, in_parts};
use crate::window;
use bevy_ecs::prelude::{Res, ResMut};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use vd_core::UniverseTick;
use vd_core::pose::{FrameRef, RealmId};
use vd_core::{EntityId, Fence, NodeId};
use vd_sim::io::MsgClass;
use vd_sim::runtime::{ClockSample, OutboundBox};
use vd_wire::channels::{
    CONSERVATIVE_DATAGRAM_BUDGET, RealmDatagramHead, RealmSnap, SceneRow, ServerControlMsg, SubId,
    realm_datagram_tails,
};
use vd_wire::intershard::InteriorRelay;
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};
use vd_wire::session_flow::{
    BodyStmt, GatewayToShard, RelayedStatement, ShardToGateway, WindowId, WindowScope,
    open_relay_statements, window_body_admissible, window_sender_is_head,
};

/// One window the gateway currently WANTS open (the per-tick derivation's row).
#[derive(Debug, PartialEq, Eq)]
struct DesiredWindow {
    shard: NodeId,
    scope: WindowScope,
    author_realm: RealmId,
}

/// Every window that the sessions want open: each place once, in the order that the sessions name them.
#[derive(Debug, Default)]
struct Wanted {
    windows: Vec<DesiredWindow>,
    places: BTreeSet<(NodeId, Option<RealmId>)>,
}

impl Wanted {
    /// Windows are SHARED per (shard, scope) across sessions (§2.6.2): the first session that names a place opens it.
    fn want(&mut self, shard: NodeId, scope: WindowScope, author_realm: RealmId) {
        if self.places.insert((shard, child_of(scope))) {
            self.windows.push(DesiredWindow {
                shard,
                scope,
                author_realm,
            });
        }
    }
}

/// THE WINDOW DERIVATION, Slice B's session/stream-only FULL chain (`docs/design/window_lane.md`
/// §2.6.2 — the Slice-A seed-forest parent lookup is DELETED): per Active session,
/// - an [`WindowScope::Occupants`] window on every ACTIVE subscription's shard (the realm the
///   sub's own frame names — and during a crossing hand-off BOTH ends, the §2.7 "hold both
///   chains through the overlap" posture riding the existing dual-sub pattern for free), and
/// - a [`WindowScope::Child`] window per adjacent pair of each chain (parent P ⊃ child C), opened on
///   the node [`GatewaySessions::realm_heads`] names for P — the gateway's one book ([`super::Parents`]) says
///   WHICH realms, the gateway's routing state + the directory's
///   `Realm` heads say WHERE. A parent whose node is not resolved yet simply gets no window (the
///   head poll in [`drive_windows`] keeps asking); nothing is guessed. ★ F8-15e (ruling PH83; the step 1 plan's §3.123
///   item 3 (a)): each chain is read once for each realm that holds a player.
///
/// Zero Active sessions derive the empty set — zero window state, structurally. ★ Its cost follows the sessions and
/// what they stand in, never the windows (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 3
/// (a)): before, each wanted place searched all the places before it, 1 000 sessions some millions of compares at each
/// tick.
fn desired_windows(sessions: &GatewaySessions, chains: &[Chain]) -> Wanted {
    let mut out = Wanted::default();
    for session in sessions.by_session.values() {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        for (node, record) in &session.subs {
            if record.state != SubState::Active {
                continue; // a draining sub is on its way out — never a fresh window
            }
            // A frame always names its realm since S9 — the skip this used to need could not fire.
            out.want(*node, WindowScope::Occupants, record.frame.realm());
        }
    }
    for pair in chains.iter().flat_map(|chain| chain.realms.windows(2)) {
        let (parent, child) = (pair[0], pair[1]);
        let Some(parent_node) = sessions.realm_heads.get(&parent) else {
            continue; // no resolved head yet — the cadence poll keeps asking
        };
        out.want(*parent_node, WindowScope::Child(child), parent);
    }
    out
}

/// Each live realm-head answer that the gateway's OWN routing state gives: every Active sub's (node, frame) IS one (the
/// shard serving that realm is the node the sub rides). The directory's `Realm` heads fill the ancestors that no
/// session subscribed to (`directory::on_directory_reply`, asked again at each beat).
fn refresh_realm_heads(sessions: &mut GatewaySessions) {
    let GatewaySessions {
        by_session,
        realm_heads,
        ..
    } = sessions;
    for session in by_session.values() {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        let active = session.subs.iter();
        let active = active.filter(|(_, record)| record.state == SubState::Active);
        // A frame always names its realm since S9 — the skip this used to need could not fire.
        realm_heads.extend(active.map(|(node, record)| (record.frame.realm(), *node)));
    }
}

/// Let go of each realm head that no session names any more: by the chain it stands in (`chained`), by its subs, or by a
/// ground that its picture names (★ THE FAR-VIEW SHIP: a planet seen from orbit is nobody's lineage ancestor, and a want
/// must still be addressed). Zero sessions ⇒ an empty map, the structural teardown truth.
///
/// At the keep-alive beat (the physics track's F8-15c): a head that nobody names is read by nobody, so it may stand one
/// beat longer. Before, this ran at each tick, and to find the grounds it searched each window for each realm that each
/// session draws.
fn prune_realm_heads(
    sessions: &mut GatewaySessions,
    grounds: &BTreeMap<RealmId, [u64; 2]>,
    chained: &BTreeSet<RealmId>,
) {
    let mut named: BTreeSet<RealmId> = grounds.keys().copied().collect();
    named.extend(chained);
    for session in sessions.by_session.values() {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        let active = session.subs.values();
        let active = active.filter(|record| record.state == SubState::Active);
        named.extend(active.map(|record| record.frame.realm()));
    }
    sessions
        .realm_heads
        .retain(|realm, _| named.contains(realm));
}

/// STATE THE GALAXY to every client that does not hold it (S11).
///
/// ★ ONE SKY, ONE AUTHOR. The gateway folded this at boot from the whole world; no shard states a sky
/// any more. A shard's sky was its OWN realms', so the sky a player received depended on which shard
/// they were subscribed to — a home system shard states one star, its own, and a player never draws
/// their own star because they are standing inside it. Measured on a dual cluster: the galaxy shard
/// held 3, the client held 1, and drew 0.
///
/// ★ AND IT ALSO BEATS. The liveness beat says "this sky is still current", so it must come from the
/// party that authors the sky. It is unconditional, because on a galaxy that never changes SILENCE is
/// the healthy case and is indistinguishable from a dead emitter without it.
fn emit_sky(
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    if config.sky.is_empty() {
        return; // a gateway booted without a world states no sky, rather than a wrong one
    }
    // CUT ONCE, PER GENERATION — see `GatewaySessions::sky_cut` for what this cost every beat.
    if sessions.sky_cut.as_ref().map(|(g, _)| *g) != Some(config.sky_generation) {
        sessions.sky_cut = Some((
            config.sky_generation,
            vd_wire::channels::partition_stars(&config.sky, SKY_PART_BUDGET_BYTES),
        ));
    }
    // Split the borrow by FIELD so the cut can be read while the session table is walked mutably.
    let GatewaySessions {
        by_session,
        sky_cut,
        ..
    } = sessions;
    let parts = &sky_cut.as_ref().expect("the cut was just made").1;
    let total = parts.len() as u32;
    for session in by_session.values_mut() {
        // THE BEAT goes to everyone, held sky or not: it is the statement that nothing changed.
        push_control(
            outbox,
            session.client,
            &ServerControlMsg::SkyAlive {
                generation: config.sky_generation,
            },
        );
        stats.sky_alive_beats_sent += 1;
        if session.sky_held == Some(config.sky_generation) {
            stats.sky_parts_skipped += total as u64;
            continue; // this client holds this sky — the whole point of the exchange
        }
        // ★ PACED, NOT FIRE-HOSED (2026-08-29). This sent EVERY part on EVERY beat until the client
        // confirmed. MEASURED at S12's census: 233 220 rows = 10.72 MB in 1 309 parts, re-sent whole
        // on each beat, per client. A client cannot ingest that in one beat, so it never confirms, so
        // it is sent again — and the flood drowns the login handshake on the same reliable link. The
        // symptom is a client stuck at "authenticating" with the gateway logging a MUST-BE-0
        // contiguity alert thousands of times.
        //
        // The register predicted exactly this: "at 14.2 MB the one-time transfer needs parts,
        // acknowledgement and resumption, and none of that can be exercised until the census rises at
        // S12." The census has risen.
        //
        // So a beat carries a BOUNDED number of parts, and the client's own held-mark decides when to
        // stop. A part the client already holds costs nothing to skip; a part it lacks arrives on a
        // later beat. The transfer still completes — it simply does not shout the whole sky at a
        // socket that cannot drink it.
        let mut next = session.sky_parts_sent.min(total);
        let last = (next + SKY_PARTS_PER_BEAT).min(total);
        // ★ EACH PART IS SENT ONCE. NO WRAP (2026-08-29).
        //
        // This used to restart at part 0 after a full pass, as insurance against a lost part. That
        // insurance is now both unnecessary and harmful:
        //
        //  * UNNECESSARY — the reliable inbound path no longer discards anything. It waits for room
        //    and lets QUIC's flow control slow the sender, so a part put on the wire arrives.
        //  * HARMFUL — a client that has not finished assembling gets the whole catalogue again, and
        //    again, forever. That is 256 KB decoded on its main thread every beat with nothing to
        //    show for it, which is exactly the movement stutter the owner reported.
        //
        // A client that holds the sky says so and is skipped by the check above. A client that does
        // not is still receiving its first pass. Either way there is no reason to say it twice.
        //
        // ★ AND ONLY WHILE THE LINE HAS ROOM (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (n)): the stars go
        // on the ground's own lane, before the ground's tiles of this beat.
        while (next < last) & (outbox.bulk_room(session.client) > 0) {
            push_bulk(
                outbox,
                session.client,
                &ServerControlMsg::StarCatalogue {
                    generation: config.sky_generation,
                    part: next,
                    parts: total,
                    rows: parts[next as usize].clone(),
                },
            );
            stats.star_catalogue_parts_sent += 1;
            next += 1;
        }
        session.sky_parts_sent = next;
    }
}

/// How large one part of the catalogue may be. Stated once, here, so a test can reason about it.
const SKY_PART_BUDGET_BYTES: usize = 8 * 1024;

/// How many catalogue parts one beat may carry to one client.
///
/// ★ A PACE, NOT A CAP — the whole sky still arrives, over as many beats as it takes. At 8 KB a part this is 256 KB per
/// beat per client, a tenth of what the ground's lane takes, so the stars leave the ground its share. The unpaced
/// version sent 10.72 MB per beat and starved the login handshake.
const SKY_PARTS_PER_BEAT: u32 = 32;

/// THE WINDOW LANE's gateway driver (Slice A — `docs/design/window_lane.md` §2.3/§4): derive the
/// wanted window set from the Active sessions' own routing state, DIFF it against the held set
/// (close what stopped being derivable — a session ended, crossed away, or its parent sub
/// drained; open what appeared), and re-assert every held window on the derived keep-alive
/// cadence. Zero sessions ⇒ zero desired ⇒ every window closed and the map empty — the teardown
/// gate's structural half. On the same beat it states the sky, asks for and serves the grounds and
/// the weather, and lets go of the heads and the looks that no picture names. It draws nothing: the
/// pictures are [`compose_scenes`]'s.
pub(crate) fn drive_windows(
    config: Res<GatewayConfig>,
    clock: Res<ClockSample>,
    mut sessions: ResMut<GatewaySessions>,
    mut stats: ResMut<GatewayStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    let sessions = &mut *sessions;
    refresh_realm_heads(sessions);
    let chains = sessions.chains();
    let desired = desired_windows(sessions, &chains);
    let stale: Vec<WindowId> = sessions
        .windows
        .all()
        .filter(|(_, held)| {
            !desired
                .places
                .contains(&(held.shard(), child_of(held.scope())))
        })
        .map(|(id, _)| id)
        .collect();
    for id in stale {
        let held = sessions
            .windows
            .close(id)
            .expect("listed from this same book one expression above");
        push_to_shard(
            &mut outbox,
            held.shard(),
            MsgClass::Control,
            &GatewayToShard::WindowClose { window: id },
        );
        stats.window_close_sent += 1;
    }
    for wanted in desired.windows {
        if sessions.windows.holds(wanted.shard, wanted.scope) {
            continue;
        }
        let id = WindowId(sessions.next_window + 1); // ids start at 1 — 0 is never issued
        sessions.next_window += 1;
        push_to_shard(
            &mut outbox,
            wanted.shard,
            MsgClass::Control,
            &GatewayToShard::WindowOpen {
                window: id,
                scope: wanted.scope,
                // A FRESH WINDOW HOLDS NOTHING, so it is served the whole roster (S11).
                static_held: None,
            },
        );
        // (No runtime-roster claim: an open window is ITSELF a dispatch source — see the window
        // arm of `is_routable_shard` — so the session-role refcounts stay exactly the three
        // documented roles and a window cannot unbalance them.)
        let window = GatewayWindow::new(wanted.shard, wanted.scope, wanted.author_realm);
        sessions.windows.open(id, window);
        stats.window_open_sent += 1;
    }
    // ★ THE GALAXY CROSSES ONCE (S11; owner ruling 2026-08-27). The gateway holds the whole sky and
    // states it to a client that does not hold it — on the same beat the keep-alive uses, so it needs
    // no timer of its own and repairs itself if a part is lost.
    //
    // "ONCE" is enforced by the client's own statement, not by a memory here: a session that has
    // confirmed this generation is skipped, and a session that crosses to another star system is still
    // holding the same sky, so nothing crosses again. That is the whole saving.
    if vd_sim::directory::due_this_tick(window_keepalive_cadence(&config), clock.local_tick.0) {
        emit_sky(&config, sessions, &mut stats, &mut outbox);
        // The digest of each ground that a picture names, for the prune of the heads and for the serve below.
        let drawn_artifacts = super::artifact::drawn_artifacts(sessions);
        let chained = chains.iter().flat_map(|chain| &chain.realms);
        let chained: BTreeSet<RealmId> = chained.copied().collect();
        // (What stands round a player whose session pauses stays too.)
        let mut stays = sessions.round_the_paused();
        stays.extend(&chained);
        prune_realm_heads(sessions, &drawn_artifacts, &stays);
        sessions.looks.sweep();
        for (id, held) in sessions.windows.all() {
            push_to_shard(
                &mut outbox,
                held.shard(),
                MsgClass::Control,
                &GatewayToShard::WindowOpen {
                    window: id,
                    scope: held.scope(),
                    // ★ THE COUNTER THE KEEP-ALIVE COMPARES (S11). Stating what we hold is what stops
                    // the shard re-sending the whole static roster twice a second, for ever — 28.4 MB/s
                    // per window at the S12 census, on the reliable lane.
                    static_held: held.ingest.static_digest(),
                },
            );
            stats.window_keepalives_sent += 1;
        }
        // ---- Slice B: the lineage-ancestor head poll, on the SAME beat (§2.6.2) ----
        // For every realm round a chain's own one, re-read `HeadRead{Realm(p)}` — the EXISTING
        // directory pair, no new wire arm. Re-polled even when resolved (a re-homed ancestor's
        // head answer self-heals the window's pointing within one beat); deduped across sessions.
        let round = chains.iter().flat_map(|chain| chain.realms.windows(2));
        let mut parents: BTreeSet<RealmId> = round.map(|pair| pair[0]).collect();
        // ★ THE FAR-VIEW SHIP: the realms whose artifact a picture names and whose head this
        // gateway has not resolved are polled on the same beat, and some of the others again.
        for realm in drawn_artifacts.keys() {
            if !sessions.realm_heads.contains_key(realm) {
                parents.insert(*realm);
            }
        }
        parents.extend(holders_turn(
            &mut sessions.holder_asked,
            &drawn_artifacts,
            config.tuning.asks.turns,
        ));
        // ★ THE ARTIFACTS: asked for and kept here (`artifact.rs`), served below.
        super::artifact::ask_for_artifacts(
            &config,
            &clock,
            &drawn_artifacts,
            sessions,
            &mut stats,
            &mut outbox,
        );
        // ★ THE WEATHER (ruling B147 WA1): asked each beat, kept once, relayed per session (`weather.rs`).
        super::weather::serve_weather(sessions, &mut stats, &mut outbox);
        // ★ WHERE THE REALMS STAND (F8-15e, `parents.rs`): the driven ones, a share of them each beat, and those that
        // nobody placed, on the same pair. The orchestrator answers a read of a realm's exterior key, and of a player's
        // key, with the note of a place.
        let places = ask_for_places(&config, sessions, &chains, (chained, stays), &clock);
        let heads = parents.into_iter().map(DirectoryKey::Realm).chain(places);
        for key in heads {
            push_directory(
                &mut outbox,
                config.orchestrator,
                DirectoryOp::HeadRead { key },
            );
            stats.window_head_reads_sent += 1;
        }
    }
    // ★ THE GROUND, by places and at each tick (F8-15d, `ground.rs`): each session has its own turn in a beat.
    super::ground::serve_grounds(&config, &clock, sessions, &mut stats, &mut outbox);
}

/// ★ THE BOOK OF PARENTS AT ITS BEAT (F8-15e): what no chain names leaves the book, and the keys by which this beat asks
/// for a place come back. `chained` are the realms of the chains, and `stays` are these with the realms round the paused
/// players; a login that still waits for its home names its home's path too.
fn ask_for_places(
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    chains: &[Chain],
    (mut chained, mut stays): (BTreeSet<RealmId>, BTreeSet<RealmId>),
    clock: &ClockSample,
) -> Vec<DirectoryKey> {
    let (asks, now) = (&config.tuning.asks, clock.local_tick);
    let homes = sessions.home_bootstraps.values();
    let homes = homes.flat_map(|wait| wait.coord.lineage_realms());
    let homes: Vec<RealmId> = homes.collect();
    chained.extend(&homes);
    stays.extend(&homes);
    let heads = &sessions.realm_heads;
    sessions.parents.let_go(&stays, heads, now, asks);
    let mut keys = sessions.parents.turn(&chained, asks);
    let open = sessions.parents.open_turn(chains, asks);
    let beat = now.0 / window_keepalive_cadence(config);
    keys.extend(players_in(sessions, &open, beat));
    keys
}

/// One player in each realm of `stood`, by the player's own key, and at the next `beat` the next one: where the
/// directory's record of one player names a computer that left, that player's key gets no answer.
fn players_in(
    sessions: &GatewaySessions,
    stood: &BTreeSet<RealmId>,
    beat: u64,
) -> Vec<DirectoryKey> {
    if stood.is_empty() {
        return Vec::new(); // the steady state: no pass over the sessions
    }
    let mut there: BTreeMap<RealmId, Vec<EntityId>> = BTreeMap::new();
    let held = sessions.by_session.iter();
    let players = held.filter_map(|(id, held)| held.realm.zip(sessions.entity_of(*id)));
    for (realm, player) in players.filter(|(realm, _)| stood.contains(realm)) {
        there.entry(realm).or_default().push(player);
    }
    let asks = there.values().map(|players| {
        let next = beat % players.len() as u64;
        DirectoryKey::Entity(players[next as usize])
    });
    asks.collect()
}

/// ★ WHO STILL HOLDS THE GROUNDS (F8-15d): the realms of the drawn grounds whose holder this beat asks for again, so that
/// each one has its turn in `turns` beats, going round by their names. Another computer can take a realm over, and nobody
/// tells a gateway so whose sessions see the realm from outside alone: before, that gateway said its views to the dead
/// computer for as long as anybody drew the realm.
///
/// **Example.** A pilot flies in orbit over the home planet while the planet's computer dies. Another one takes the
/// planet over; within ten beats the gateway asks who holds the planet, and the ground ahead of the pilot comes from
/// that one.
pub(crate) fn holders_turn(
    last: &mut Option<RealmId>,
    drawn: &BTreeMap<RealmId, [u64; 2]>,
    turns: usize,
) -> Vec<RealmId> {
    let drawn: BTreeSet<RealmId> = drawn.keys().copied().collect();
    turn_of(last, &drawn, drawn.len().div_ceil(turns))
}

/// THE COMPOSER's per-tick pass (`docs/design/window_lane.md` §2.6/§2.7 — LIVE since Slice C1,
/// the flag day): per Active session, derive the chain (session/stream-only), pick the fresh
/// common tick, FOLD once per (origin, tick) shared across sessions (§2.14 — the memo below),
/// roll the per-session scene (epoch, holds, dead-hop exits, monotone-T), EMIT the composed
/// picture — the full level on every epoch bump (ordered after the crossing's AuthorityChanged
/// on the same reliable stream), the reliable delta on membership/body change, the per-tick
/// composed datagram on every fresh fold.
pub(crate) fn compose_scenes(
    config: Res<GatewayConfig>,
    clock: Res<ClockSample>,
    mut sessions: ResMut<GatewaySessions>,
    mut stats: ResMut<GatewayStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    compose_scenes_pass(&config, &clock, &mut sessions, &mut stats, &mut outbox);
}

/// The composer pass proper, a plain function so the unit tier can drive it over a hand-built
/// session table (the `one_active_session` pattern) — every classify arm reachable without a
/// full rig tick.
pub(crate) fn compose_scenes_pass(
    config: &GatewayConfig,
    clock: &ClockSample,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let tuning = window_tuning(config);
    let restate_due =
        vd_sim::directory::due_this_tick(window_keepalive_cadence(config), clock.local_tick.0);
    // THE ROSTER-DRIVEN PRUNE (`docs/design/window_lane.md` §2.8's departure mirror, Slice D),
    // before anything is composed from these stores: a realm that stopped stating its own look —
    // it tore down, or its parent's relay holder TTL-expired it — loses that look after the
    // derived roster-loss window, and is drawn no more. The prune clock is each
    // window's OWN levels (look_horizon.md §3.5 C6; F8-15e part (i): their count) — never this
    // gateway's clock, so a gateway a few ticks adrift cannot evict a stamp early.
    for held in sessions.windows.all_mut() {
        let (looks, relays) = held.ingest.prune_stale(&tuning);
        stats.window_looks_pruned += looks;
        stats.window_relay_levels_pruned += relays;
        // THE WINDOW FRAME'S PARTS (minor 35): a tick that did not become whole within the ring's
        // span is dropped undrawn, and a pass whose newest tick still waits on a part is counted —
        // before minor 35 that pass drew the part alone.
        stats.window_part_ticks_expired += held.ingest.expire_parts(&tuning);
        stats.window_pictures_awaiting_parts += u64::from(held.ingest.awaiting_part());
        // A statement about a child that no roster names has the age of a look too, read at the beat.
        if restate_due {
            stats.window_waits_ended += held.end_the_waits(tuning.look_ttl_ticks);
        }
    }
    // Field-split borrows: the window map is read-only here; the sessions are rolled.
    let GatewaySessions {
        windows,
        looks,
        by_session,
        parents,
        ..
    } = sessions;
    let windows = &*windows;
    let parents = &*parents;
    let rows: Vec<window::CatalogRow> = windows
        .all()
        .map(|(id, w)| window::CatalogRow {
            window: id,
            scope: w.scope(),
            author: w.author(),
            confirmed: w.ingest.confirmed(&tuning),
        })
        .collect();
    let catalog = window::Catalog::of(&rows);
    // The §2.14 shared-fold memo: ONE fold per (origin, tick) per gateway tick, shared across
    // every session standing in that origin. Local to the pass — nothing global accumulates.
    let mut memo: BTreeMap<(RealmId, u64), SharedFold> = BTreeMap::new();
    let mut standings: BTreeMap<RealmId, Standing<'_>> = BTreeMap::new();
    let mut chains_held = 0u64;
    let mut sky_anchored = 0u64;
    for session in by_session.values_mut() {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        let target = session_target(session, config);
        let origin_frame = session
            .subs
            .get(&target)
            .filter(|r| r.state == SubState::Active)
            .map(|r| r.frame);
        let (Some(origin_frame), Some(origin)) = (origin_frame, origin_frame.map(FrameRef::realm))
        else {
            // The login race (§2.6.6): no standing realm yet — the composed feed is WITHHELD,
            // counted, never guessed.
            stats.window_unresolved_standing += 1;
            continue;
        };
        let standing = standings.entry(origin).or_insert_with(|| {
            Standing::of(origin, &catalog, windows, parents, &tuning, restate_due)
        });
        stats.window_chain_cycle += u64::from(standing.cycled);
        let Standing {
            authors,
            windows: hops,
            ingests,
            prefix,
            newest: t,
            covers_lineage,
            hop_pending,
            ..
        } = standing;
        let (prefix, t) = (*prefix, *t);
        let (covers_lineage, hop_pending) = (*covers_lineage, *hop_pending);
        if authors.is_empty() {
            stats.window_unresolved_standing += 1;
            continue;
        }
        chains_held += 1;
        // §2.7's same-T swap: a CROSSING's first level in the new origin is composed at the SAME
        // universe tick as the last old-epoch emission whenever the new chain's rings still
        // retain that stamp (they hold a derived span, so at the realm-lane cadence they do) —
        // every body's position across the swap is then the exact same-tick re-expression under
        // the new chain, screen deltas bounded by one tick of true motion (the crossing
        // no-flicker gate measures exactly this). If the stamp aged out, the freshest common
        // stamp serves and the gate still bounds the delta.
        let crossing = session.shadow.origin.is_some_and(|o| o != origin);
        // The same-T preference as ONE filtered option (every guard's false side is a reachable
        // branch INSIDE the closure): keep the old tick only when this IS a crossing, the whole
        // new chain is fresh, and every ring still retains that stamp. Otherwise the freshest
        // common stamp serves and the no-flicker gate still bounds the delta.
        let same_t = session.shadow.last_t.filter(|t_old| {
            crossing
                && prefix == ingests.len()
                && ingests.iter().all(|i| i.level_at(*t_old).is_some())
        });
        let t = same_t.or(t);
        // Cost discipline (§2.14): a scene already AT this common tick with an unchanged chain
        // has nothing new to fold — skip the fold AND the scene roll (never a hold, never a
        // stall; the ring already carries this tick).
        let already_current = (t == session.shadow.last_t)
            & (session.shadow.origin == Some(origin))
            & (session.shadow.chain_authors == *authors)
            & t.is_some();
        let mut level_shipped = false;
        if !already_current {
            let fold = t.map(|t| {
                if let Some(shared) = memo.get_mut(&(origin, t.0)) {
                    stats.window_fold_hits += 1;
                    if !shared.verified {
                        // §2.14's exactness proof, MEASURED once per shared fold: it must equal
                        // a per-session recompute bit-for-bit (asserted 0 by the parity gate).
                        let per_session = compose_fresh(
                            origin,
                            origin_frame,
                            t,
                            authors,
                            ingests,
                            prefix,
                            config.sky_frame,
                            config.tick_hz,
                        );
                        stats.window_fold_divergence += fold_divergence(&shared.fold, &per_session);
                        shared.verified = true;
                    }
                    Arc::clone(&shared.fold)
                } else {
                    let fold = compose_fresh(
                        origin,
                        origin_frame,
                        t,
                        authors,
                        ingests,
                        prefix,
                        config.sky_frame,
                        config.tick_hz,
                    );
                    stats.window_folds += 1;
                    stats.window_composed_rows += fold.rows.len() as u64;
                    stats.window_relay_rows_composed += fold.relay_rows;
                    stats.window_relay_descent_refused += fold.relay_descent_refused;
                    stats.window_relay_stamp_missing += fold.relay_stamp_missing;
                    stats.window_relay_unrostered += fold.relay_unrostered;
                    stats.window_relay_stamp_skew_ticks = stats
                        .window_relay_stamp_skew_ticks
                        .max(fold.relay_stamp_skew_ticks);
                    stats.window_relay_moving_skew_ticks = stats
                        .window_relay_moving_skew_ticks
                        .max(fold.relay_moving_skew_ticks);
                    stats.window_relay_depth_max =
                        stats.window_relay_depth_max.max(fold.relay_depth_max);
                    stats.window_instant_mismatch += fold.instant_refused;
                    stats.window_rotated_refused += fold.rotated_refused;
                    stats.window_far_rows += fold.far_rows;
                    stats.window_cross_tier_refused += fold.cross_tier_refused;
                    stats.window_alien_rows += fold.alien_rows;
                    stats.window_hop_invalid += fold.hop_invalid;
                    stats.window_dedup_disagree += fold.dedup_disagree;
                    stats.window_dedup_max_dev_cells = stats
                        .window_dedup_max_dev_cells
                        .max(fold.dedup_max_dev_cells);
                    stats.window_full_chain_folds +=
                        u64::from((fold.fresh_levels == authors.len()) & (authors.len() >= 2));
                    let fold = Arc::new(fold);
                    memo.insert((origin, t.0), SharedFold::of(Arc::clone(&fold)));
                    fold
                }
            });
            let prev_t = session.shadow.last_t;
            let own = ingests.first();
            session.shadow.own_levels = own.map_or(0, |own| own.levels_between(prev_t, t));
            let report = session.shadow.advance_covering(
                origin,
                authors,
                fold,
                &tuning,
                covers_lineage,
                hop_pending,
            );
            stats.window_compose_hold_ticks += report.holds;
            stats.window_hop_dead += report.dead_hops;
            stats.window_t_monotone_stalled += u64::from(report.stalled);
            stats.window_origin_swap_deferred += u64::from(report.swap_deferred);
            stats.window_origin_swap_forced += u64::from(report.swap_forced);
            stats.window_trace_rows += trace_drawn_rows(
                config.trace_realm_kind,
                session.client,
                &session.shadow,
                authors.len(),
                prefix,
                covers_lineage,
                hop_pending,
            );
            // ---- THE LIVE EMISSIONS (Slice C1 — §2.4/§2.7) ----------------------------------
            let epoch = session.shadow.origin_epoch;
            // Did THIS pass advance the fold tick? ONE option, computed once (HR5: the two
            // emission guards below read it without a short-circuit side no run can reach) —
            // `None` both for a pass that folded nothing (an unconfirmed chain's session) and
            // for the same-T crossing swap (whose level carries the poses instead).
            let t_advanced = if session.shadow.last_t == prev_t {
                None
            } else {
                session.shadow.last_t
            };
            let picture = Picture {
                origin,
                authors,
                windows: hops,
                ingests,
                shadow: &session.shadow,
            };
            if report.epoch_bumped {
                // THE SWAP LEVEL: one full composed level in the new origin — the atomic-swap
                // signal the client replaces its scene on. Ordered AFTER any AuthorityChanged the
                // inbound pass pushed this tick, on the same reliable control stream (§2.7).
                // (No tick: a login whose realm has said no level yet. Its level names that realm alone, at rest.)
                let t_level = session.shadow.last_t.unwrap_or(vd_core::UniverseTick(0));
                stats.window_looks_carried +=
                    session
                        .scene
                        .level(&picture, t_level, tuning.hold_ttl_ticks, looks);
                let rows = session.scene.rows(&picture, origin_frame, t_level, None);
                push_level(outbox, session.client, (origin, epoch), rows);
                stats.scene_levels_sent += 1;
                level_shipped = true;
            } else if let Some(t_now) = t_advanced {
                // The reliable DELTA on membership/body change at a stable epoch (§2.6.5 step 8):
                // each realm that joined, left or looks another way than the client was told. Pose
                // motion never rides here — it is the datagram's cargo below.
                //
                // THE LOOK SHELF (2026-09-04): a drawn row whose chain windows state no look yet
                // (the hand-over churn) keeps the last look this session emitted, for one hold.
                let change = session
                    .scene
                    .follow(&picture, t_now, tuning.hold_ttl_ticks, looks);
                stats.window_looks_carried += change.carried;
                if !change.is_empty() {
                    let told = Some(&change.told);
                    let added = session.scene.rows(&picture, origin_frame, t_now, told);
                    let removed = change.gone;
                    // ★ WHAT THE CLIENT FORGETS, THE SESSION FORGETS (2026-09-27): a realm that
                    // leaves the drawn set takes its artifact with it at the client, so this
                    // session's record of what it holds and was sent for that realm ends too —
                    // else a realm that leaves and returns between two beats is never served again
                    // (MEASURED: a far planet whole at the client left its picture for a moment
                    // and stayed unheld for 900 s).
                    for realm in &removed {
                        super::ground::forget_for_session(session, *realm);
                    }
                    let words = change_in_parts(added, &removed);
                    stats.scene_deltas_sent += words.len() as u64;
                    push_changes(outbox, session.client, (origin, epoch), words);
                }
            }
            // THE PER-TICK COMPOSED DATAGRAM: a fresh fold landed ⇒ ship the drawn set's poses
            // (fresh rows at T + held strata at their old stamps, declared per row — §2.6.4),
            // MTU-partitioned, the per-session monotone frame id stamped by this pass (lawful:
            // a composed row is a NEW row this plane authors from attested inputs). The ORIGIN
            // never rides a datagram row (its own frame is the tail — the head≠tail law).
            if let Some(t_now) = t_advanced {
                // ★ THE SKY ANCHOR RIDES EVERY CHUNK OF THE TICK (owner ruling 2026-09-02 R1), and
                // a tick with an anchor and NO drawn row still ships one datagram: a pilot alone in
                // a hull with nothing else in range must still be told where the galaxy is.
                sky_anchored += u64::from(session.shadow.sky_anchor().is_some());
                // The rows are encoded once for all the sessions that see this fold and nothing beside it.
                let shared = memo
                    .get_mut(&(origin, t_now.0))
                    .filter(|shared| session.shadow.draws_only(&shared.fold));
                let own: Vec<Vec<u8>>;
                let tails: &[Vec<u8>] = match shared {
                    Some(shared) => shared
                        .tails
                        .get_or_insert_with(|| datagram_tails(&session.shadow)),
                    None => {
                        own = datagram_tails(&session.shadow);
                        &own
                    }
                };
                session.realm_feed_frame_id += u64::from(!tails.is_empty());
                let head = RealmDatagramHead {
                    sub: SubId(0),
                    frame_id: session.realm_feed_frame_id,
                    source_tick: clock.local_tick,
                    universe_tick: t_now,
                    origin_epoch: epoch,
                };
                for tail in tails {
                    outbox.0.push((
                        session.client,
                        MsgClass::RealmSnapshot,
                        vd_sim::io::bytes(head.with_tail(tail)),
                        vd_sim::io::Durability::Ephemeral,
                    ));
                    stats.scene_datagrams_sent += 1;
                }
            }
        }
        // ★ NOT WHILE A SWAP WAITS (F8-15c, the step 1 plan's §3.120 item 3 (g)): until the new chain is whole, the
        // scene is still the picture of the realm that the player left, and its rows stand in that realm's frame. A
        // level that names the new realm with those rows throws the whole picture to another place. The client keeps
        // what it has, and the swap's own level comes within one hold. Example: a walker on the third planet steps
        // aboard a hull on the beat; before, the planet's rows were stated as if they stood round the hull, for some
        // ticks.
        let swapped = session.shadow.origin == Some(origin);
        let restates = restate_due & !level_shipped & swapped;
        // ★ NOR TO A CLIENT THAT HAS NOT TAKEN THE WORDS BEFORE IT (F8-15e, the step 1 plan's §3.123 item 3 (e)). Said
        // twice a second, the whole picture is the one word whose size and pace the line has to carry; on a line that
        // cannot, each one more makes every other word wait longer. What changes goes as always, and the next beat asks
        // again. ★ AND A PICTURE THAT ONE WORD DOES NOT HOLD IS NOT SAID AGAIN (a review's finding): its first part alone
        // would take the rest out of the client's picture until the other parts come.
        let whole = |outbox: &OutboundBox| {
            !outbox.is_behind(session.client) & session.scene.fits_one_word()
        };
        let waits = restates && !whole(outbox);
        stats.scene_levels_withheld += u64::from(waits);
        if let Some(t_level) = session.shadow.last_t.filter(|_| restates & !waits) {
            // ★ THE LEVEL IS RESTATED ON THE KEEP-ALIVE BEAT (2026-09-04, the sixteenth
            // flight's lesson): a client that refused one level (it was malformed, or its
            // decode failed) stays at its old epoch and holds every later datagram until the
            // next epoch bump — a freeze nobody on the server can see. The beat re-states the
            // whole level at the CURRENT epoch, so a client behind catches up within two
            // beats, and a client already current replaces its scene in place (same epoch:
            // tracks kept, nothing forgotten). The baseline resets with it, so the next delta
            // diffs against what was actually stated. Example: the client refuses one level
            // at the hand-over into the star realm; half a second later the beat restates it,
            // and the pilot sees at most a short hold, never a frozen sky.
            let picture = Picture {
                origin,
                authors,
                windows: hops,
                ingests,
                shadow: &session.shadow,
            };
            stats.window_looks_carried +=
                session
                    .scene
                    .level(&picture, t_level, tuning.hold_ttl_ticks, looks);
            let rows = session.scene.rows(&picture, origin_frame, t_level, None);
            let epoch = session.shadow.origin_epoch;
            push_level(outbox, session.client, (origin, epoch), rows);
            stats.scene_levels_restated += 1;
        }
        session.shadow.chain_covers_lineage = covers_lineage;
    }
    let gaps = standings.values().map(Standing::stamp_gap);
    stats.window_chains_held = chains_held;
    stats.window_sky_anchored = sky_anchored;
    stats.window_chain_stamp_gap_max = gaps.max().unwrap_or(0);
}

/// ★ TELL `client` THE WHOLE PICTURE in the realm `at.0` and its epoch `at.1`. Where one word does not hold it (F8-15e, a
/// review's finding; [`crate::scene::PICTURE_PART_BYTES`]), the first part is the level that turns the picture, and each
/// other part joins it in the same tick, as a change of the same epoch.
fn push_level(outbox: &mut OutboundBox, client: NodeId, at: (RealmId, u64), rows: Vec<SceneRow>) {
    let mut parts = in_parts(rows).into_iter();
    let level = ServerControlMsg::RealmRegistry {
        origin: at.0,
        origin_epoch: at.1,
        rows: parts.next().unwrap_or_default(),
    };
    push_picture(outbox, client, &level);
    push_changes(outbox, client, at, parts.map(|part| (part, Vec::new())));
}

/// Tell `client` what changed in its picture in the realm `at.0` at the epoch `at.1`, a word for each of `words`.
fn push_changes(
    outbox: &mut OutboundBox,
    client: NodeId,
    at: (RealmId, u64),
    words: impl IntoIterator<Item = (Vec<SceneRow>, Vec<RealmId>)>,
) {
    for (added, removed) in words {
        let change = ServerControlMsg::RealmSceneDelta {
            origin: at.0,
            origin_epoch: at.1,
            added,
            removed,
        };
        push_control(outbox, client, &change);
    }
}

/// ★ WHAT EVERY SESSION THAT STANDS IN ONE REALM READS ALIKE in one tick (F8-15c, the step 1 plan's §3.120 item 3 (a)):
/// the chain of the windows up from that realm, and the tick that the chain folds at. It follows from the realm and the
/// windows alone, so a pass makes it once for each realm.
///
/// **Example.** A thousand players stand on the home planet: the chain planet, star system, galaxy, universe and the
/// newest tick that the four windows share are found once, and not a thousand times.
struct Standing<'a> {
    /// The authors of the chain, leaf first. None where no window is open on the realm itself.
    authors: Vec<RealmId>,
    /// The window of each author, and what it heard.
    windows: Vec<WindowId>,
    ingests: Vec<&'a window::WindowIngest>,
    /// Whether the chain was cut where it came to one realm twice ([`window::Chain::cycled`]).
    cycled: bool,
    /// How many windows of the chain, leaf first, share a tick, and the newest tick that they share. None while the
    /// realm's own window did not say all of its opening ([`window::WindowIngest::confirmed`]).
    prefix: usize,
    newest: Option<vd_core::UniverseTick>,
    /// ★ Whether the windows show the whole chain that the book names (F8-15e, [`super::Parents::chain`]), and whether
    /// what is missing is on its way: the next window waits for the words of its opening, or the book waits for the name of
    /// the realm round the outermost one.
    covers_lineage: bool,
    hop_pending: bool,
}

impl<'a> Standing<'a> {
    /// What the sessions in `origin` read. With `says`, it says in the log where a chain stops short.
    fn of(
        origin: RealmId,
        catalog: &window::Catalog,
        windows: &'a WindowBook,
        parents: &Parents,
        tuning: &window::WindowTuning,
        says: bool,
    ) -> Standing<'a> {
        let round = parents.chain(origin);
        let chain = window::derive_chain(origin, catalog);
        let ingests = chain.hops.iter().map(|hop| &windows[&hop.window].ingest);
        let ingests: Vec<&window::WindowIngest> = ingests.collect();
        let own = ingests.first().filter(|own| own.confirmed(tuning));
        let (prefix, newest) = own.map_or((0, None), |_| window::fresh_prefix(&ingests));
        let hops = ingests.len();
        let standing = Standing {
            authors: chain.hops.iter().map(|hop| hop.author).collect(),
            windows: chain.hops.iter().map(|hop| hop.window).collect(),
            ingests,
            cycled: chain.cycled,
            prefix,
            newest,
            covers_lineage: round.is_covered_by(hops),
            hop_pending: window::hop_pending(&round.realms, hops, catalog)
                | round.waits_for_a_name(hops),
        };
        if says & (prefix < standing.ingests.len()) {
            standing.say_where_it_stops();
        }
        standing
    }

    /// ★ SAY WHERE THE CHAIN STOPS (2026-09-02), once a beat: a chain whose fresh prefix is shorter than its length
    /// folds no sky, and every refusal counter reads zero.
    fn say_where_it_stops(&self) {
        let hops = self.authors.iter().zip(&self.ingests);
        let stamps: Vec<(RealmId, Option<u64>, Option<u64>, usize)> = hops
            .map(|(author, ingest)| {
                let ticks: Vec<u64> = ingest.ticks().map(|t| t.0).collect();
                let (first, last) = (ticks.first().copied(), ticks.last().copied());
                (*author, first, last, ticks.len())
            })
            .collect();
        tracing::warn!(
            prefix = self.prefix,
            hops = self.ingests.len(),
            ?stamps,
            "the chain's fresh prefix stops short — per hop: (author, oldest, newest, count)"
        );
    }

    /// How far the newest level of a hop stands from the origin's, at most: [`u64::MAX`] for a hop with none.
    fn stamp_gap(&self) -> u64 {
        let newest = |ingest: &&window::WindowIngest| ingest.newest().map(|t| t.0);
        let mut hops = self.ingests.iter().map(newest);
        let Some(own) = hops.next().flatten() else {
            return 0;
        };
        let gaps = hops.map(|hop| hop.map_or(u64::MAX, |hop| own.abs_diff(hop)));
        gaps.max().unwrap_or(0)
    }
}

/// One fold of a pass and what its sessions share of it.
struct SharedFold {
    fold: Arc<window::Composed>,
    /// The divergence instrument's once-latch: the FIRST session that shares the fold recomputes it per-session and
    /// compares bit-level (§2.14's exactness measurement); later ones just share — so the instrument costs at most ONE
    /// extra fold per (origin, tick), never O(sessions).
    verified: bool,
    /// The fold's rows as the datagrams carry them, made for the first session that sees the fold and nothing beside
    /// it.
    tails: Option<Vec<Vec<u8>>>,
}

impl SharedFold {
    fn of(fold: Arc<window::Composed>) -> SharedFold {
        SharedFold {
            fold,
            verified: false,
            tails: None,
        }
    }
}

/// The drawn rows of a scene and its sky anchor, cut into the tails of the tick's datagrams.
fn datagram_tails(scene: &window::ShadowScene) -> Vec<Vec<u8>> {
    crate::tally::made("the encoded rows of a picture");
    let mut rows = scene.drawn_rows().map(|r| RealmSnap {
        realm: r.realm,
        frame: r.frame,
        pose: r.pose,
    });
    let sky_anchor = scene.sky_anchor();
    realm_datagram_tails(sky_anchor.as_ref(), &mut rows, CONSERVATIVE_DATAGRAM_BUDGET)
}

/// ★ THE PER-TICK TRACE (2026-09-05): one log line per drawn row of `kind` for this session, at
/// this fold — the composed pose in the origin's frame (metres), its relative velocity, its
/// distance, whether it is FRESH (in the newest fold) or HELD (a departed or lagging stratum,
/// advanced by its velocity), and the chain's state. `target: "vd_trace"`, read off the gateway's
/// log by a script into a per-tick table. Returns how many rows were logged. `None` logs nothing.
/// Example: `VD_TRACE_REALM=Star` and a pilot flying past the star: every tick one line says where
/// the star is relative to the hull and whether that pose is fresh or held.
pub(crate) fn trace_drawn_rows(
    kind: Option<vd_core::realm_path::RealmKindTag>,
    client: NodeId,
    scene: &window::ShadowScene,
    hops: usize,
    prefix: usize,
    covers_lineage: bool,
    hop_pending: bool,
) -> u64 {
    let Some(kind) = kind else {
        return 0;
    };
    let t = scene.last_t.map_or(0, |t| t.0);
    let mut logged = 0u64;
    for row in scene.drawn_rows() {
        if vd_core::worldgen::level_of(row.realm).kind != kind {
            continue;
        }
        let fresh = scene
            .fold
            .as_ref()
            .is_some_and(|c| c.rows.iter().any(|r| r.realm == row.realm));
        let source = if fresh { "fresh" } else { "held" };
        let pos = row
            .pose
            .pos
            .separation(vd_core::pose::LatticePos::ORIGIN, row.pose.frame.tier())
            .metres();
        let vel = row.pose.vel;
        tracing::info!(
            target: "vd_trace",
            t,
            stamp = row.pose.universe_tick.0,
            client = ?client,
            realm = ?row.realm,
            source,
            stratum = row.stratum,
            x = pos.x, y = pos.y, z = pos.z,
            vx = vel.x, vy = vel.y, vz = vel.z,
            dist = pos.length(),
            hops, prefix, covers_lineage, hop_pending,
            "trace row"
        );
        logged += 1;
    }
    logged
}

/// The §2.14 divergence verdict, split out so BOTH arms are unit-drivable (HR5): 1 when a
/// shared fold does not equal its per-session recompute bit-for-bit (must never happen —
/// asserted 0 by the parity gate; nonzero would mean the fold is not a pure function of its
/// attested inputs), else 0.
pub(crate) fn fold_divergence(shared: &window::Composed, per_session: &window::Composed) -> u64 {
    u64::from(per_session != shared)
}

/// One fresh fold: resolve each fresh chain level's stamped-`t` window level and run the
/// composer. Monomorphic straight-line (HR5) — the branching lives in `window::compose`.
#[allow(clippy::too_many_arguments)]
fn compose_fresh(
    origin: RealmId,
    origin_frame: FrameRef,
    t: UniverseTick,
    authors: &[RealmId],
    ingests: &[&window::WindowIngest],
    prefix: usize,
    sky_frame: Option<FrameRef>,
    tick_hz: u32,
) -> window::Composed {
    let rosters: Vec<window::Roster<'_>> = ingests[..prefix]
        .iter()
        .map(|i| {
            i.roster_at(t)
                .expect("fresh_prefix only names ticks every prefix level retains")
        })
        .collect();
    let mut fold = window::compose_in(
        origin,
        origin_frame,
        t,
        authors,
        &rosters,
        prefix,
        ingests,
        sky_frame,
        tick_hz,
    );
    if let Some(sky) = sky_frame {
        window::place_sky_anchor(&mut fold, origin_frame, sky);
    }
    fold
}

/// THE Q2 RELAY's receiving admission (Slice C1, mesh minor 17; owner-approved 2026-08-16 —
/// `docs/design/owner_decisions_2026-08-15.md` addendum + `docs/design/window_lane.md` §5
/// RULINGS): the FORWARDING parent must be the window's roster head (the same sender attestation
/// every direct row runs); the CHILD must be vouched by the parent's own attested roster (the
/// stream-only child set — the same source the direct marker admission uses); the child's own
/// fence orders incarnations (a deposed zombie's relay is refused); the seal opens HERE — the
/// first and only party to read it — and every inner statement is admitted against the CHILD's
/// identity with the existing predicates ([`window_body_admissible`] with the child as the
/// stating realm; its markers vouched by its own relayed level's roster). Admitted bodies land in
/// the window ingest's ONE body store, so the §2.8 marker⇒look handover needs nothing new
/// downstream (a waking realm's look upgrades its drawn body by data presence); relayed interior
/// LEVELS are held per child — the Slice-D interior compose's input, stored + counted and
/// deliberately unconsumed until that slice (the Slice-A discipline).
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_window_relayed(
    from: NodeId,
    window_id: WindowId,
    child: RealmId,
    child_fence: Fence,
    statements: &[u8],
    interior: Vec<InteriorRelay>,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let GatewaySessions { windows, looks, .. } = sessions;
    let Some(held) = windows.get_mut(window_id) else {
        stats.window_unknown_row += 1;
        return;
    };
    if !window_sender_is_head(from, Some(held.shard())) {
        stats.window_sender_mismatch += 1;
        tracing::warn!(
            sender = from.0,
            head = held.shard().0,
            window = window_id.0,
            "forged-sender window relay dropped (fail-closed attestation)"
        );
        return;
    }
    if !held.ingest.rosters(child) {
        // PARKED, not dropped (the same first-roster race as the direct markers — the relay is
        // forwarded send-on-change, once): counted, held newest-fence-wins, re-admitted through
        // the full admission the moment the author's level vouches the child. The interior
        // parks WITH its relay (slice 3) — same seal, same race, same drain.
        stats.window_relay_unvouched += 1;
        held.keep_relay(child, (child_fence, statements.to_vec(), interior));
        return;
    }
    admit_relay(
        held,
        looks,
        child,
        child_fence,
        statements,
        &interior,
        &window_tuning(config),
        stats,
    );
}

/// The ONE relay admission (direct + drained-parked), applied AFTER the sender + roster vouches:
/// the child's fence orders incarnations, the seal opens HERE (the first and only reader), and
/// every inner statement runs the existing predicates against the CHILD's identity. Since look
/// horizon slice 3 (owner-approved 2026-08-17 — look_horizon.md RULINGS + §2 ASK A) the relay
/// also carries the child's held GRANDCHILD batches, sealed the whole way: each is vouched
/// against the child's own attested roster, fence-ordered by the existing per-realm map, opened
/// HERE, and admits ONLY the author's own picture — see [`admit_interior_relay`].
#[allow(clippy::too_many_arguments)]
fn admit_relay(
    held: &mut GatewayWindow,
    looks: &mut LookTable,
    child: RealmId,
    child_fence: Fence,
    statements: &[u8],
    interior: &[InteriorRelay],
    tuning: &window::WindowTuning,
    stats: &mut GatewayStats,
) {
    if !held.ingest.admit_relay_fence(child, child_fence) {
        stats.window_relay_stale += 1;
        return;
    }
    let Ok(opened) = open_relay_statements(statements) else {
        stats.window_relay_undecodable += 1;
        return;
    };
    // The child's own roster, read once for the statements that follow its newest level: a batch states a body for each
    // of the child's own children.
    let mut children = None;
    for statement in opened {
        match statement {
            RelayedStatement::Level { at, rows } => {
                children = None;
                if held.ingest.ingest_relay_level(child, at, rows, tuning) {
                    stats.window_relays_ingested += 1;
                } else {
                    stats.window_relay_stale += 1;
                }
            }
            RelayedStatement::Body {
                subject,
                stmt,
                authored_at,
            } => {
                let children =
                    children.get_or_insert_with(|| held.ingest.relay_child_roster(child));
                if !window_body_admissible(&stmt, subject, child, children) {
                    stats.window_misauthored_body += 1;
                    tracing::warn!(
                        %subject,
                        %child,
                        "mis-authored RELAYED body dropped (fail-closed admission against the child)"
                    );
                    continue;
                }
                if held.ingest.ingest_look(looks, subject, &stmt, authored_at) {
                    stats.window_relays_ingested += 1;
                } else {
                    stats.window_body_stale += 1;
                }
            }
        }
    }
    // THE SEALED INTERIOR FORWARD's admission (look_horizon.md §3.2, AFTER the child's own
    // batch: its freshly ingested Level IS the roster the grandchildren are vouched against).
    let children = children.unwrap_or_else(|| held.ingest.relay_child_roster(child));
    for entry in interior {
        admit_interior_relay(held, looks, (child, &children), entry, stats);
    }
}

/// ONE forwarded grandchild batch's admission (look_horizon.md §3.2's three rules, monomorphic —
/// every refusal arm its own named unit, HR5):
/// 1. the named grandchild must appear in the RELAYING child's own attested roster
///    ([`window::WindowIngest::relay_child_roster`] — the existing vouch); otherwise refuse +
///    count `window_relay_interior_unvouched` — a VIOLATION counter, gates assert 0;
/// 2. its fence orders against the existing per-realm fence map
///    ([`window::WindowIngest::admit_relay_fence`], already keyed by realm id — it generalises
///    unchanged); a deposed grandchild incarnation counts `window_relay_stale`;
/// 3. from the opened batch, admit ONLY the author's own picture (a `SelfLook` whose subject IS
///    the author): its `Level` and its markers describe depth-3 subjects, for which no row can
///    exist — dropped + counted `window_relay_interior_filtered` (an EXPECTED-nonzero counter,
///    never asserted zero); a `SelfLook` about anyone else is a mis-authored body
///    (`window_misauthored_body`), same as every other lane.
///
/// An admitted picture lands in the ONE body store (the marker⇒look handover needs nothing new
/// downstream) and the subject joins the window's interior-admitted set — the third disjunct of
/// the bag's member test (§3.4.5: the forward gate was the middle realm's membership decision,
/// so arrival IS the verdict).
fn admit_interior_relay(
    held: &mut GatewayWindow,
    looks: &mut LookTable,
    (child, children): (RealmId, &BTreeSet<RealmId>),
    entry: &InteriorRelay,
    stats: &mut GatewayStats,
) {
    if !children.contains(&entry.child) {
        stats.window_relay_interior_unvouched += 1;
        tracing::warn!(
            grandchild = %entry.child,
            %child,
            "interior relay naming an unrostered grandchild refused (fail-closed vouch)"
        );
        return;
    }
    if !held
        .ingest
        .admit_relay_fence(entry.child, entry.child_fence)
    {
        stats.window_relay_stale += 1;
        return;
    }
    let Ok(opened) = open_relay_statements(&entry.own) else {
        stats.window_relay_undecodable += 1;
        return;
    };
    for statement in opened {
        match statement {
            RelayedStatement::Body {
                subject,
                stmt: stmt @ BodyStmt::SelfLook { .. },
                authored_at,
            } if subject == entry.child => {
                if held.ingest.ingest_look(looks, subject, &stmt, authored_at) {
                    held.ingest.admit_interior(subject, authored_at);
                    stats.window_relays_ingested += 1;
                } else {
                    stats.window_body_stale += 1;
                }
            }
            RelayedStatement::Body {
                stmt: BodyStmt::SelfLook { .. },
                ..
            } => {
                stats.window_misauthored_body += 1;
            }
            RelayedStatement::Level { .. } | RelayedStatement::Body { .. } => {
                stats.window_relay_interior_filtered += 1;
            }
        }
    }
}

/// One admitted window statement's payload, handed to the composer's ingest AFTER attestation —
/// the Slice-B shape of the one ingest rule (the Slice-A `Option<(RealmId, &BodyStmt)>` grew a
/// typed row per statement kind when the engine started consuming).
pub(crate) enum WindowRow {
    /// One part of one tick's level: `part` of `parts` (minor 35). The older `WindowFrame` arm is
    /// read as a whole one-part frame, part 0 of 1.
    Level {
        level: window::WindowLevel,
        part: u32,
        parts: u32,
    },
    Body {
        subject: RealmId,
        stmt: BodyStmt,
        authored_at: UniverseTick,
    },
    Membership {
        added: Vec<RealmId>,
        removed: Vec<RealmId>,
    },
    /// The author's STATIC roster (slice S10) — its direct children that do not move, stated once on
    /// the reliable lane instead of riding every tick's frame.
    StaticRows {
        rows: Vec<vd_wire::channels::RealmSnap>,
        authored_at: UniverseTick,
    },
}

impl WindowRow {
    /// One part of one tick's level, as a window frame states it: `part` of `parts`, the hop unboxed.
    pub(crate) fn part(
        at: UniverseTick,
        hop: Option<Box<vd_wire::session_flow::HopRow>>,
        rows: Vec<vd_wire::channels::RealmSnap>,
        part: u32,
        parts: u32,
    ) -> WindowRow {
        WindowRow::Level {
            level: window::WindowLevel {
                at,
                hop: hop.map(|b| *b),
                rows,
            },
            part,
            parts,
        }
    }
}

/// THE WINDOW LANE's ingest rule (docs/design/window_lane.md §2.2/§2.6.6), ONE rule for every row
/// kind on both carrying lanes, fail-closed in three layers:
/// 1. the window must be one THIS gateway holds open — a straggler from a closed window (or a
///    forged id) drops by id mismatch, exactly the `WindowId` contract;
/// 2. the sender must BE the head the gateway's own routing state resolved for the stating realm
///    when it derived the window (the directory-head answer `home_shard`/the session subs/the
///    realm-head poll named) — [`window_sender_is_head`] driven with that head in hand;
/// 3. a body statement's authorship must be admissible ([`window_body_admissible`]): a look only
///    about the author itself (SL3), a marker or a charter only about the author's DIRECT children
///    (R4, B140) — the child set read from the author's OWN attested full-roster rows (§2.6.2: the
///    seed-forest second source is DELETED; the stream is the only vouching knowledge). A statement
///    about a child that comes before the roster that names the child waits for that roster
///    (`window_body_preroster`), fail-closed, never served on faith.
///
/// A row that passes is INGESTED into the window's composer state (`window_rows_ingested` —
/// Slice B retired Slice A's deliberate unconsumed counter). Still SHADOW: no client sees any of
/// it; the composed emissions ride `compose_scenes`.
pub(crate) fn on_window_row(
    from: NodeId,
    window_id: WindowId,
    row: WindowRow,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let GatewaySessions { windows, looks, .. } = sessions;
    let Some(held) = windows.get_mut(window_id) else {
        stats.window_unknown_row += 1;
        return;
    };
    if !window_sender_is_head(from, Some(held.shard())) {
        stats.window_sender_mismatch += 1;
        tracing::warn!(
            sender = from.0,
            head = held.shard().0,
            window = window_id.0,
            "forged-sender window row dropped (fail-closed attestation)"
        );
        return;
    }
    match row {
        // ★ A TICK ENTERS THE RING ONLY WHOLE (minor 35): a part of a tick still missing others is
        // held apart and composes nothing, so a late part can no longer take its realms out of the
        // picture for a tick.
        WindowRow::Level { level, part, parts } => {
            match held
                .ingest
                .ingest_part(level, part, parts, &window_tuning(config))
            {
                window::Ingested::Applied => {
                    stats.window_rows_ingested += 1;
                    drain_parked(held, looks, &window_tuning(config), stats);
                }
                window::Ingested::Partial => stats.window_parts_held += 1,
                window::Ingested::BehindRing => stats.window_level_refused += 1,
                window::Ingested::MalformedPart => {
                    stats.window_parts_malformed += 1;
                    tracing::warn!(
                        window = window_id.0,
                        part,
                        parts,
                        "a window frame part that cannot make its tick whole dropped (fail-closed)"
                    );
                }
            }
        }
        WindowRow::Body {
            subject,
            stmt,
            authored_at,
        } => {
            // ★ A STATEMENT ABOUT A CHILD WAITS FOR THE ROSTER THAT NAMES THE CHILD, whatever it states (the physics
            // track's F8-15a, ruling PH83; the step 1 plan's §3.118, G-CHARTER-FIRST). Only a marker waited before. A
            // charter (B140) rides the reliable `Control` class and the level a datagram, and the transport keeps no
            // order across classes: MEASURED at a login on the real programs, 23 charters of the home system came
            // before its first level, each one was dropped as mis-authored, and each planet had no charter until the
            // next keep-alive, up to one beat later.
            if !matches!(stmt, BodyStmt::SelfLook { .. }) && !held.ingest.rosters(subject) {
                // PARKED, not dropped (Slice C1). Counted as before; re-admitted through the SAME
                // predicate the moment either door lands (fail-closed meanwhile — nothing composes
                // it while parked).
                //
                // ★ THE QUESTION IS "DOES THE ROSTER NAME THIS ONE", NOT "HAS ANY ROSTER ARRIVED"
                // (fixed 2026-08-28). This read `!held.ingest.confirmed()`, and `confirmed()` was
                // true as soon as EITHER door had spoken. A realm's children reach us by two:
                // movers ride the per-tick level, statics ride the reliable roster. The shard
                // sends them level -> markers -> static roster, so a STATIC child's marker always
                // arrives in the gap. The level had landed, so the gate said "I have a roster" and
                // judged the marker against a roster that structurally could not contain it. The
                // marker was dropped as mis-authored, and the roster lane never says the same
                // thing twice, so the realm was never drawn again.
                //
                // MEASURED, driving that exact order: after the level, `confirmed()` was true while
                // `rosters(star)` = false; the marker counted `window_misauthored_body = 1` with
                // zero parked; and after the static roster landed the held marker was still None.
                // The home star vanished from the drawn scene while all nine sibling planets drew
                // — `render_boxes_smoke` red on the drawn-vs-world set.
                //
                // `rosters` is the predicate this always wanted: it reads BOTH doors, and its own
                // comment warned that consulting the level alone "would refuse every static
                // child's marker as unvouched — silently, and only at real scale." It was written
                // for the admission and never wired to the park gate.
                //
                // THE TRADE, STATED: a statement whose subject is genuinely NOT a child now parks
                // instead of being dropped and counted. The park map is bounded at one slot for each
                // kind of statement about a subject, and nothing composes a parked statement.
                stats.window_body_preroster += 1;
                held.keep_body(subject, stmt, authored_at);
                return;
            }
            admit_body(held, looks, window_id, subject, stmt, authored_at, stats);
        }
        WindowRow::Membership { added, removed } => {
            held.ingest.ingest_membership(&added, &removed);
            stats.window_rows_ingested += 1;
        }
        WindowRow::StaticRows { rows, authored_at } => {
            held.ingest.ingest_static_rows(rows, authored_at);
            stats.window_rows_ingested += 1;
            // A roster landing can un-park a statement that was waiting for one: the static lane is the
            // only roster a realm with no moving children ever states.
            drain_parked(held, looks, &window_tuning(config), stats);
        }
    }
}

/// The ONE body admission: the subject rule against the author's OWN attested roster (both of its doors, as the park
/// gate reads it), then newest-wins ingest — counted per outcome, never patched.
fn admit_body(
    held: &mut GatewayWindow,
    looks: &mut LookTable,
    window_id: WindowId,
    subject: RealmId,
    stmt: BodyStmt,
    authored_at: vd_core::UniverseTick,
    stats: &mut GatewayStats,
) {
    let vouched = held.ingest.rosters(subject).then_some(subject);
    let children: BTreeSet<RealmId> = vouched.into_iter().collect();
    if !window_body_admissible(&stmt, subject, held.author(), &children) {
        stats.window_misauthored_body += 1;
        tracing::warn!(
            %subject,
            author = %held.author(),
            window = window_id.0,
            "mis-authored window body dropped (fail-closed admission)"
        );
        return;
    }
    take_body(held, looks, subject, &stmt, authored_at, stats);
}

/// Hand an admitted statement to the composer: the newest one stays, and either outcome is counted.
fn take_body(
    held: &mut GatewayWindow,
    looks: &mut LookTable,
    subject: RealmId,
    stmt: &BodyStmt,
    authored_at: UniverseTick,
    stats: &mut GatewayStats,
) {
    if held.ingest.ingest_look(looks, subject, stmt, authored_at) {
        stats.window_rows_ingested += 1;
    } else {
        stats.window_body_stale += 1;
    }
}

/// Drain the statements that came before the roster that names their child (Slice C1): every parked body and
/// relay whose subject the NOW-attested roster vouches re-runs the same admission it would have
/// met in order; the rest stay parked for the next roster.
///
/// Each whole level passes here, so with nothing that waits it reads no row (the physics track's F8-15a: it built the
/// set of the whole roster at each level of each window). **Example.** 10 000 ships stand parked round a player's
/// planet: a quiet level costs the drain two reads of an empty map.
pub(crate) fn drain_parked(
    held: &mut GatewayWindow,
    looks: &mut LookTable,
    tuning: &window::WindowTuning,
    stats: &mut GatewayStats,
) {
    if held.waiting.is_empty() {
        return;
    }
    let named = held.ingest.rostered();
    let ready: BTreeSet<RealmId> = named
        .filter(|child| held.waiting.contains_key(child))
        .collect();
    for child in ready {
        let waited = held.waiting.remove(&child).unwrap_or_default();
        for (stmt, authored_at) in waited.bodies {
            take_body(held, looks, child, &stmt, authored_at, stats);
        }
        if let Some((child_fence, statements, interior)) = waited.relay {
            admit_relay(
                held,
                looks,
                child,
                child_fence,
                &statements,
                &interior,
                tuning,
                stats,
            );
        }
    }
}

/// Ingest one WINDOW LEVEL, arriving on the realm-lane datagram class.
///
/// The window lane's per-tick statement is FireAndForget/Unreliable, so it rides THIS class (the
/// realm-lane tick) rather than the reliable Control stream — and runs the SAME attested ingest
/// rule as the Control-borne rows: unknown window, forged sender or stale fence is dropped and
/// counted, never composed.
///
/// ★TOMBSTONE (window lane Slice C2, minor 19): the OLD realm datagram
/// ([`ShardToGateway::RealmFrame`]) also arrived here, and this function used to fan its opaque
/// body to every subscriber. That fan died at the minor-18 flag day (the composed feed became the
/// client's one scene author) and its last consumer — the Slice-B parity comparator — dies here,
/// its measurement discharged with the lanes it measured. A `RealmFrame` frame is now counted and
/// dropped, never served.
pub(crate) fn on_shard_realm_frame(
    from: NodeId,
    bytes: &[u8],
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    match postcard::from_bytes::<ShardToGateway>(bytes) {
        Ok(ShardToGateway::WindowFramePart {
            window,
            at,
            part,
            parts,
            hop,
            rows,
            ..
        }) => on_window_row(
            from,
            window,
            WindowRow::part(at, hop, rows, part, parts),
            config,
            sessions,
            stats,
        ),
        // The older arm, read as a whole one-part frame.
        Ok(ShardToGateway::WindowFrame {
            window,
            at,
            hop,
            rows,
            ..
        }) => on_window_row(
            from,
            window,
            WindowRow::part(at, hop, rows, 0, 1),
            config,
            sessions,
            stats,
        ),
        // The tombstoned old realm datagram: decodable forever (its discriminant is reserved),
        // produced by nobody, served to nobody — counted so a revived producer is visible.
        Ok(ShardToGateway::RealmFrame { .. }) => stats.old_realm_frames_dropped += 1,
        Ok(_) | Err(_) => stats.undecodable += 1,
    }
}
