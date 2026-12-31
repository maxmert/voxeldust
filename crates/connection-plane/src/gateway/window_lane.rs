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
    Chain, GatewayConfig, GatewaySessions, GatewayStats, GatewayWindow, Parents, Relayed, Session,
    SubState, WindowBook, child_of, push_bulk, push_control, push_directory, push_picture,
    push_to_shard, session_target, turn_of, window_keepalive_cadence, window_tuning,
};
use crate::look::LookTable;
use crate::scene::{Picture, change_in_parts, in_parts};
use crate::window::{self, Turn};
use crate::words::{Beyond, Last};
use bevy_ecs::prelude::{Res, ResMut};
use std::cmp::Reverse;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;
use vd_core::pose::{FrameRef, RealmId};
use vd_core::{EntityId, Fence, NodeId, SessionId, TickId, UniverseTick};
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
    /// The realm that the shard serves, where somebody said it.
    author: Option<RealmId>,
}

/// Every window that the sessions want open: each place once, in the order that the sessions name them.
#[derive(Debug, Default)]
struct Wanted {
    windows: Vec<DesiredWindow>,
    /// Where the window of each place stands in `windows`.
    places: BTreeMap<(NodeId, Option<RealmId>), usize>,
    /// ★ Who comes to which computer ([`Session::comes_to`]; F8-16a, rule 14).
    coming: BTreeMap<NodeId, BTreeSet<SessionId>>,
}

impl Wanted {
    /// ★ ALL THAT ONE WHO STANDS IN `realm` READS OF IT on the computer `shard` (F8-17b, rule (n)): what the realm says to everybody, and the window of
    /// those who stand in it. The second one waits for the realm's name.
    fn want_to_stand(&mut self, shard: NodeId, realm: Option<RealmId>) {
        self.want(shard, WindowScope::Occupants, realm);
        realm
            .into_iter()
            .for_each(|realm| self.want(shard, WindowScope::Child(realm), Some(realm)));
    }

    /// Windows are SHARED per (shard, scope) across sessions (§2.6.2): the first session that names a place opens it, and
    /// the first one that knows its realm names it.
    fn want(&mut self, shard: NodeId, scope: WindowScope, author: Option<RealmId>) {
        match self.places.entry((shard, child_of(scope))) {
            Entry::Vacant(place) => {
                place.insert(self.windows.len());
                self.windows.push(DesiredWindow {
                    shard,
                    scope,
                    author,
                });
            }
            Entry::Occupied(place) => {
                let wanted = &mut self.windows[*place.get()];
                wanted.author = wanted.author.or(author);
            }
        }
    }
}

/// THE WINDOW DERIVATION, Slice B's session/stream-only FULL chain (`docs/design/window_lane.md`
/// §2.6.2 — the Slice-A seed-forest parent lookup is DELETED): per Active session,
/// - the two windows of one who stands in it ([`Wanted::want_to_stand`]) for the realm of every ACTIVE subscription (the realm the
///   sub's own frame names — and during a crossing hand-off BOTH ends, the §2.7 "hold both
///   chains through the overlap" posture riding the existing dual-sub pattern for free), ★ on the computer that serves the
///   realm now (F8-16a): where the subscription's own one died and another one took the realm over, on that one. So a
///   realm has one such pair, and nobody reads a dead computer's,
/// - ★ the same two on each computer that the player comes to, from the prepare of the hand-over on, and on the one
///   whose picture is still drawn (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rules 10 and 11), and
/// - per adjacent pair of each chain (parent P ⊃ child C) a [`WindowScope::Child`] window for the lookers in C, and ★ the [`WindowScope::Occupants`] window
///   on which P speaks to everybody (F8-17b, rule (n); one for all children of P), both opened on
///   the node [`GatewaySessions::realm_heads`] names for P — the gateway's one book ([`super::Parents`]) says
///   WHICH realms, the gateway's routing state + the directory's
///   `Realm` heads say WHERE. A parent whose node is not resolved yet simply gets no window (the
///   head poll in [`drive_windows`] keeps asking); nothing is guessed. ★ F8-15e (ruling PH83; the step 1 plan's §3.123
///   item 3 (a)): each chain is read once for each realm that holds a player.
///
/// (Active, or paused: [`Session::has_a_picture`].) No such session derives the empty set — zero window state,
/// structurally. ★ Its cost follows the sessions and
/// what they stand in, never the windows (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 3
/// (a)): before, each wanted place searched all the places before it, 1 000 sessions some millions of compares at each
/// tick.
fn desired_windows(sessions: &GatewaySessions, chains: &[Chain]) -> Wanted {
    let mut out = Wanted::default();
    for (id, session) in &sessions.by_session {
        if !session.has_a_picture() {
            continue;
        }
        for (node, record) in &session.subs {
            if record.state != SubState::Active {
                continue; // a draining sub is on its way out — never a fresh window
            }
            // A frame always names its realm since S9 — the skip this used to need could not fire.
            let realm = record.frame.realm();
            let node = sessions.realm_heads.of(realm).unwrap_or(*node);
            out.want_to_stand(node, Some(realm));
        }
        let drawn = session.still_draws();
        let drawn = drawn.and_then(|realm| Some((realm, sessions.realm_heads.of(realm)?)));
        if let Some((realm, node)) = drawn {
            out.want_to_stand(node, Some(realm));
        }
        for node in session.comes_to() {
            out.want_to_stand(node, sessions.parents.served_by(node));
            out.coming.entry(node).or_default().insert(*id);
        }
    }
    for pair in chains.iter().flat_map(|chain| chain.realms.windows(2)) {
        let (parent, child) = (pair[0], pair[1]);
        let Some(parent_node) = sessions.realm_heads.of(parent) else {
            continue; // no resolved head yet — the cadence poll keeps asking
        };
        out.want(parent_node, WindowScope::Occupants, Some(parent));
        out.want(parent_node, WindowScope::Child(child), Some(parent));
    }
    out
}

/// ★ WHERE EACH HAND-OVER LEADS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 11): the window that the prepare
/// opened says which realm the next computer serves, and the way in says what is round that realm ([`Parents::came`]). So
/// the windows round it open some ticks before the player comes, and the new picture is whole when the player is there.
/// Before, the gateway heard both with the player, and the picture waited for the windows' round trip.
///
/// **Example.** A player in System 7 walks toward a hull that flies by, and nobody at this gateway watches that hull. Two
/// ticks behind the prepare the hull's own look names it, and the gateway asks System 7 what is round the hull. When the
/// player is in the hull, the planets, the star and the galaxy are there.
fn learn_the_ways(sessions: &mut GatewaySessions, now: TickId) {
    let GatewaySessions {
        by_session,
        windows,
        parents,
        ..
    } = sessions;
    let there = by_session.values();
    let there = there.filter(|session| session.has_a_picture());
    for way in there.flat_map(Session::open_progress) {
        if let Some(realm) = windows.realm_on(way.dest) {
            parents.is_served(realm, way.dest, now);
        }
        let ends = parents
            .served_by(way.dest)
            .zip(parents.served_by(way.source));
        if let Some((realm, left)) = ends {
            parents.came(realm, left, now);
        }
    }
}

/// ★ WHICH OLD WAYS UP ARE OVER (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 15; [`Parents::before`]):
/// - the one whose new way shows the realm: each window of it up to the outermost realm speaks for itself, and the one round
///   the realm that moved said its levels behind the old way's last word ([`window::View::is_settled`]);
/// - and the one that shows nothing: the realm that was left never said a level of the realm that moved, as where the first
///   word about its parent was wrong.
///
/// So the windows of the old way close when the picture needs them no more. (Where the new way never comes, the old one ends
/// at the beat by its age, [`Parents::let_go`]. ★ And a picture that stands, because its own realm is silent, loses nothing by
/// the end of a way: [`window::ShadowScene::go_on`], F8-16c.)
pub(super) fn end_the_old_ways(sessions: &mut GatewaySessions, tuning: &window::WindowTuning) {
    let GatewaySessions {
        parents,
        windows,
        realm_heads,
        ..
    } = sessions;
    let round = |parent: RealmId, child: RealmId| {
        let node = realm_heads.of(parent)?;
        windows.round(node, child)
    };
    parents.end_the_old_ways(|parents, realm, left| {
        let last = round(left, realm).and_then(window::View::newest);
        let is_settled = |pair: &[RealmId]| {
            let since = last.filter(|_| pair[1] == realm);
            let view = round(pair[0], pair[1]);
            view.is_some_and(|view| view.is_settled(since, tuning))
        };
        let new_way = parents.chain(realm);
        last.is_none() || new_way.realms.windows(2).all(is_settled)
    });
}

/// Each live realm-head answer that the gateway's OWN routing state gives: every Active sub's (node, frame) IS one (the
/// shard serving that realm is the node the sub rides), ★ at the fence that the shard said with it (`heads.rs`, F8-16a:
/// a player who stays at a dead computer takes nobody's sky). The directory's `Realm` heads fill the ancestors that no
/// session subscribed to (`directory::on_directory_reply`, asked again at each beat).
fn refresh_realm_heads(sessions: &mut GatewaySessions) {
    let GatewaySessions {
        by_session,
        realm_heads,
        ..
    } = sessions;
    for session in by_session.values() {
        if !session.has_a_picture() {
            continue;
        }
        let active = session.subs.iter();
        let active = active.filter(|(_, record)| record.state == SubState::Active);
        // A frame always names its realm since S9 — the skip this used to need could not fire.
        active.for_each(|(node, record)| {
            realm_heads.holds(record.frame.realm(), *node, record.accepted);
        });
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
        if !session.has_a_picture() {
            continue;
        }
        let active = session.subs.values();
        let active = active.filter(|record| record.state == SubState::Active);
        named.extend(active.map(|record| record.frame.realm()));
    }
    sessions.realm_heads.retain(|realm| named.contains(&realm));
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
    learn_the_ways(sessions, clock.local_tick);
    refresh_realm_heads(sessions);
    let tuning = window_tuning(&config);
    end_the_old_ways(sessions, &tuning);
    let chains = sessions.chains(Session::has_a_picture);
    let desired = desired_windows(sessions, &chains);
    sessions
        .early
        .are_for(desired.coming, tuning.hold_ttl_ticks);
    let stale: Vec<WindowId> = sessions
        .windows
        .all()
        .filter(|(_, held)| {
            !desired
                .places
                .contains_key(&(held.shard(), child_of(held.scope())))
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
            let known = wanted.author.iter();
            known.for_each(|realm| sessions.windows.names(wanted.shard, *realm));
            continue;
        }
        let id = sessions.mint_window();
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
        let window = GatewayWindow::new(wanted.shard, wanted.scope, wanted.author);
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
    if clock.beats(window_keepalive_cadence(&config)) {
        emit_sky(&config, sessions, &mut stats, &mut outbox);
        // The digest of each ground that a picture names, for the prune of the heads and for the serve below.
        let drawn_artifacts = super::artifact::drawn_artifacts(sessions);
        let chained = chains.iter().flat_map(|chain| &chain.realms);
        let chained: BTreeSet<RealmId> = chained.copied().collect();
        prune_realm_heads(sessions, &drawn_artifacts, &chained);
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
                    // per window at the S12 census, on the reliable lane. ★ And whom each looker has in range
                    // (F8-17b, stage S4t): a thousand pilots in one star system had a million names a beat.
                    static_held: held.ingest.list_digest(held.scope()),
                },
            );
            stats.window_keepalives_sent += 1;
        }
        // ---- Slice B: the lineage-ancestor head poll, on the SAME beat (§2.6.2) ----
        // For every realm round a chain's own one, re-read `HeadRead{Realm(p)}` — the EXISTING
        // directory pair, no new wire arm. Re-polled even when resolved (a re-homed ancestor's
        // head answer self-heals the window's pointing within one beat); deduped across sessions.
        // ★ A SESSION THAT PAUSES ASKS FOR NOTHING (F8-15e; and F8-16a, which keeps its windows open): its gateway does not
        // hear the orchestrator, and each question would wait in the queue of that cable before a word that counts.
        let asking = sessions.chains(Session::plays);
        let round = asking.iter().flat_map(|chain| chain.realms.windows(2));
        let mut parents: BTreeSet<RealmId> = round.map(|pair| pair[0]).collect();
        // ★ And the realm of each player whom nobody named in the last beat: another computer can have taken it over (F8-17b, `seek.rs`).
        parents.extend(super::seek::realms_of_the_unseen(sessions));
        // ★ THE FAR-VIEW SHIP: the realms whose artifact a picture names and whose head this
        // gateway has not resolved are polled on the same beat, and some of the others again.
        if !asking.is_empty() {
            let known = &sessions.realm_heads;
            let unknown = drawn_artifacts.keys().copied();
            parents.extend(unknown.filter(|realm| known.of(*realm).is_none()));
            parents.extend(holders_turn(
                &mut sessions.holder_asked,
                &drawn_artifacts,
                config.tuning.asks.turns,
            ));
        }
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
        let places = ask_for_places(&config, sessions, &asking, chained, &clock);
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
/// for a place come back. `chained` are the realms of all chains, and `asking` the chains of the players who do not pause;
/// a login that still waits for its home names its home's path too.
fn ask_for_places(
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    asking: &[Chain],
    mut chained: BTreeSet<RealmId>,
    clock: &ClockSample,
) -> Vec<DirectoryKey> {
    let (asks, now) = (&config.tuning.asks, clock.local_tick);
    let homes = sessions.home_bootstraps.values();
    let homes = homes.flat_map(|wait| wait.coord.lineage_realms());
    let asked = asking.iter().flat_map(|chain| chain.realms.iter().copied());
    let asked: BTreeSet<RealmId> = asked.chain(homes).collect();
    chained.extend(&asked);
    let heads = &sessions.realm_heads;
    let holds = |node, realm| heads.of(realm) == Some(node);
    sessions.parents.let_go(&chained, holds, now, asks);
    let mut keys = sessions.parents.turn(&asked, asks);
    let open = sessions.parents.open_turn(asking, asks);
    let beat = clock.own_time().0 / window_keepalive_cadence(config);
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
/// common tick, FOLD once per (origin, tick) shared across sessions (§2.14 — the memo of [`Pass`]),
/// roll the per-session scene (epoch, holds, dead-hop exits, monotone-T), EMIT the composed
/// picture — the full level on every epoch bump (ordered after the crossing's AuthorityChanged
/// on the same reliable stream), the reliable delta on membership/body change, the per-tick
/// composed datagram on every fresh fold. ★ A player who is handed over keeps the old realm's picture until the new
/// one's is ready (F8-16a, [`Pass::shows`]).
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
    let restate_due = clock.beats(window_keepalive_cadence(config));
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
    // The steps of the ways up are the windows of the lookers. (Each of them has its author from the first.)
    let lookers = windows.all();
    let lookers = lookers.filter_map(|(id, held)| {
        let round = child_of(held.scope()).zip(held.author());
        round.map(|(child, author)| (id, child, author))
    });
    let rows: Vec<window::CatalogRow> = lookers
        .map(|(id, child, author)| window::CatalogRow {
            window: id,
            child,
            author,
            confirmed: windows.view(id).confirmed(&tuning),
        })
        .collect();
    let there = by_session.values().filter(|session| session.plays());
    let before = Before::of(there, config);
    let mut pass = Pass {
        config,
        local_tick: clock.local_tick,
        tuning,
        restate_due,
        catalog: window::Catalog::of(&rows),
        windows,
        parents,
        before,
        standings: BTreeMap::new(),
        memo: BTreeMap::new(),
        chains_held: 0,
        sky_anchored: 0,
    };
    let mut says = Says {
        looks,
        stats,
        outbox,
    };
    let there = by_session.values_mut();
    let there = there.filter(|session| session.plays());
    there.for_each(|session| pass.shows(session, &mut says));
    let gaps = pass.standings.values().map(|standing| standing.stamp_gap());
    says.stats.window_chains_held = pass.chains_held;
    says.stats.window_sky_anchored = pass.sky_anchored;
    says.stats.window_chain_stamp_gap_max = gaps.max().unwrap_or(0);
}

/// ONE PASS OF THE COMPOSER: what its sessions read alike, and the counts of the pass.
struct Pass<'a> {
    config: &'a GatewayConfig,
    local_tick: TickId,
    tuning: window::WindowTuning,
    /// Whether this is the tick of the keep-alive beat, at which the whole pictures are said again.
    restate_due: bool,
    catalog: window::Catalog,
    windows: &'a WindowBook,
    parents: &'a Parents,
    /// ★ The pictures that the players had before this pass (F8-16c, rule 17).
    before: Before,
    standings: BTreeMap<RealmId, Rc<Standing<'a>>>,
    /// The §2.14 shared-fold memo: ONE fold per (origin, tick) per gateway tick, shared across
    /// every session standing in that origin. Local to the pass — nothing global accumulates.
    memo: BTreeMap<(RealmId, u64), SharedFold>,
    chains_held: u64,
    sky_anchored: u64,
}

/// The frame of the realm that the player's own subscription shows now, where it speaks.
fn own_frame(session: &Session, config: &GatewayConfig) -> Option<FrameRef> {
    let own = session.subs.get(&session_target(session, config));
    let own = own.filter(|record| record.state == SubState::Active);
    own.map(|record| record.frame)
}

/// ★ THE PICTURES THAT THE PLAYERS HAVE WHEN A PASS BEGINS (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17), by the realm whose next picture
/// goes on from them: the one in which a player's picture is drawn, and the one to which it turns. Each picture stands there once, with the
/// realm that it is drawn in: the players of one realm share it.
///
/// The players of one realm share the next picture too. So where somebody comes in who had a thing in the old picture, the others there have it
/// too, for as long as it goes on. And nobody who comes in takes a thing from the others, whatever the old picture knew of it.
///
/// **Example.** A shuttle docks into a carrier in System 7, and in that moment a pilot flies in from the galaxy. The pilot's first picture in
/// System 7 goes on from the last one in the galaxy, which has the shuttle.
#[derive(Default)]
struct Before(BTreeMap<RealmId, Vec<(RealmId, Arc<window::Composed>)>>);

impl Before {
    fn of<'s>(sessions: impl Iterator<Item = &'s Session>, config: &GatewayConfig) -> Before {
        let mut before = Before::default();
        let pictures = sessions.filter_map(|session| {
            let drawn = session.shadow.origin.zip(session.shadow.fold.as_ref())?;
            Some((session, drawn))
        });
        for (session, (origin, picture)) in pictures {
            let next = own_frame(session, config).map(FrameRef::realm);
            let next = next.filter(|next| *next != origin);
            for realm in [Some(origin), next].into_iter().flatten() {
                let held = before.0.entry(realm).or_default();
                if !held.iter().any(|(_, held)| Arc::ptr_eq(held, picture)) {
                    crate::tally::made("a picture that the next one goes on from");
                    held.push((origin, Arc::clone(picture)));
                }
            }
        }
        before
    }

    /// The pictures from which the next one in `origin` goes on.
    fn of_the_next_in(&self, origin: RealmId) -> Last<'_> {
        Last(Some(self.0.get(&origin).map_or(&[], Vec::as_slice)))
    }
}

/// What a pass writes into.
struct Says<'a> {
    looks: &'a mut LookTable,
    stats: &'a mut GatewayStats,
    outbox: &'a mut OutboundBox,
}

impl<'a> Pass<'a> {
    /// ★ ONE SESSION'S PICTURE IN THIS TICK (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rules 10 and 12): the
    /// picture of the realm that is drawn goes on first, then it turns to the realm that the player's own subscription
    /// shows now, where that is another one and its picture is ready. Where the player's copy in the drawn realm ended
    /// before that, the picture stands ([`window::ShadowScene::is_left`]).
    ///
    /// The commit of a hand-over moves the player's stick, and the new computer has the player some ticks later, or a
    /// hundred ticks later where its line is cut. Before, the picture followed the stick: from the commit until the new
    /// realm's picture was made the client was told nothing.
    ///
    /// **Example.** A player walks from System 7 into a hull, whose computer has the player five ticks behind the commit. In
    /// each of these ticks the client gets System 7's picture, and in the sixth tick System 7's first and then the hull's,
    /// both of one instant.
    fn shows(&mut self, session: &mut Session, says: &mut Says<'_>) {
        let next = own_frame(session, self.config);
        let drawn = session.shadow.frame;
        // The login race (§2.6.6): no standing realm yet — the composed feed is WITHHELD,
        // counted, never guessed.
        says.stats.window_unresolved_standing += u64::from(drawn.or(next).is_none());
        let realm = drawn.map(FrameRef::realm);
        let other = next.filter(|next| Some(next.realm()) != realm);
        // The player is back in the realm that is drawn: its picture goes on.
        session.shadow.is_left &= next.is_none() | other.is_some();
        let drawn = drawn.filter(|_| !session.shadow.is_left);
        let mut is_told = drawn.is_some_and(|drawn| self.goes_on(session, drawn, says));
        match other {
            Some(next) => is_told |= self.turns_to(session, next, says),
            // The player stands in the realm that is drawn, so no other picture is waited for.
            None => session.shadow.swap_waits = None,
        }
        if self.restate_due & !is_told {
            self.restates(session, says);
        }
    }

    /// What the sessions in `origin` read, found once in the pass.
    fn standing(&mut self, origin: RealmId) -> Rc<Standing<'a>> {
        let (windows, parents) = (self.windows, self.parents);
        let (catalog, tuning, says) = (&self.catalog, &self.tuning, self.restate_due);
        let found = || Standing::of(origin, catalog, windows, parents, tuning, says);
        let standing = self.standings.entry(origin);
        Rc::clone(standing.or_insert_with(|| Rc::new(found())))
    }

    /// ★ THE PICTURE THAT IS DRAWN GOES ON in its own realm ([`window::ShadowScene::go_on`]). Whether the client was told the
    /// whole of it.
    fn goes_on(&mut self, session: &mut Session, drawn: FrameRef, says: &mut Says<'_>) -> bool {
        let standing = self.standing(drawn.realm());
        if !standing.is_open(says.stats) {
            return false;
        }
        self.chains_held += 1;
        self.goes_to_the_newest(session, drawn, &standing, says)
    }

    /// The picture in the frame `drawn` goes on to the newest tick that the windows of `standing` show together.
    fn goes_to_the_newest(
        &mut self,
        session: &mut Session,
        drawn: FrameRef,
        standing: &Standing<'_>,
        says: &mut Says<'_>,
    ) -> bool {
        let t = standing.newest;
        let shadow = &mut session.shadow;
        shadow.chain_covers_lineage = standing.covers_lineage;
        // Cost discipline (§2.14): a scene already AT this common tick with an unchanged chain
        // has nothing new to fold — skip the fold AND the scene roll (never a hold, never a
        // stall; the ring already carries this tick).
        let is_current = (t == shadow.last_t) & (shadow.chain_authors == standing.authors);
        if is_current & t.is_some() {
            return false;
        }
        let fold = t.map(|t| self.fold(drawn, standing, t, says.stats));
        let before = shadow.last_t;
        let own = standing.views.first().copied();
        let (lacks, spoken) = (&standing.lacks, &self.windows.spoken);
        shadow.own_levels = own.map_or(0, |own| own.levels_between(before, t));
        let last = own.and_then(window::View::newest);
        let hold = self.tuning.hold_ttl_ticks;
        shadow.own_is_silent = last.is_some_and(|last| spoken.is_ahead_of(last, hold));
        let report = shadow.go_on(&standing.authors, fold, &self.tuning, lacks, spoken);
        self.tells(session, standing, report, before, says)
    }

    /// ★ THE PICTURE TURNS TO THE REALM OF `next` where that one is ready ([`window::ShadowScene::turns_now`]): the client is
    /// told the whole new picture and its poses, both of the tick at which it meets the old one ([`window::meeting_tick`]).
    /// Whether it was told.
    ///
    /// §2.7's same-T swap: every body's position across the change is the exact same-tick re-expression under the new
    /// chain, so nothing on the screen moves by more than its own true motion (the crossing no-flicker gate measures it).
    ///
    /// ★ THE NEW PICTURE GOES ON TO ITS NEWEST TICK IN THE SAME PASS (F8-16a, found on the real path). The player's own
    /// figure is not made here: its rows come with each tick of the new realm's computer. Where the old picture kept the
    /// turn waiting, they are some ticks ahead of the tick at which the pictures meet. **Example.** A player floats off a
    /// planet that moves at 30 km/s, and the planet's computer is not heard any more. The turn comes four ticks after the
    /// player's first row in System 7. Without this the client drew the player 1.6 ticks ahead of the planet for a frame:
    /// 2 400 m beside it.
    fn turns_to(&mut self, session: &mut Session, next: FrameRef, says: &mut Says<'_>) -> bool {
        let standing = self.standing(next.realm());
        if !standing.is_open(says.stats) {
            return false;
        }
        let arrived = session.arrived.filter(|(realm, _)| *realm == next.realm());
        let arrived = arrived.map(|(_, at)| at);
        // A login has no picture to meet, so it takes the newest tick.
        let shadow = &session.shadow;
        let limit = shadow.origin.and(arrived.or(shadow.last_t));
        let is_whole = standing.is_whole_beside(shadow);
        let meets = window::meeting_tick(&standing.views, limit, &self.tuning);
        let meets = meets.filter(|_| is_whole);
        let from = arrived.zip(meets).map(|(arrived, at)| arrived.max(at));
        let coming = window::Coming {
            newest: standing.newest_of_its_own(),
            from,
        };
        let turn = session.shadow.turns_now(next.realm(), coming, &self.tuning);
        says.stats.window_origin_swap_deferred += u64::from(turn == Turn::Waits);
        says.stats.window_origin_swap_forced += u64::from(turn == Turn::IsForced);
        if turn == Turn::Waits {
            return false;
        }
        self.chains_held += u64::from(session.shadow.origin.is_none());
        let at = meets.or(standing.newest);
        let ends = session.shadow.last_t.zip(at);
        says.stats.window_origin_swap_apart += u64::from(ends.is_some_and(|(old, new)| new > old));
        let fold = at.map(|at| self.fold(next, &standing, at, says.stats));
        let report = session.shadow.turn(next, &standing.authors, fold);
        session.shadow.chain_covers_lineage = standing.covers_lineage;
        let told = self.tells(session, &standing, report, None, says);
        let _ = self.goes_to_the_newest(session, next, &standing, says);
        told
    }

    /// The picture that the windows of `standing` show together at the tick `t`, in the frame `frame` of the realm that
    /// they stand round. It is made for the first session that asks and shared by the others (§2.14).
    fn fold(
        &mut self,
        frame: FrameRef,
        standing: &Standing<'_>,
        t: UniverseTick,
        stats: &mut GatewayStats,
    ) -> Arc<window::Composed> {
        let (origin, config) = (frame.realm(), self.config);
        let went = |realm: RealmId, at: UniverseTick| self.parents.noted(realm, at);
        let beyond = Beyond {
            spoken: &self.windows.spoken,
            went: &went,
            last: self.before.of_the_next_in(origin),
        };
        let compose = || {
            compose_fresh(
                origin,
                frame,
                t,
                &standing.authors,
                &standing.views,
                standing.prefix,
                config.sky_frame,
                beyond,
                &self.tuning,
            )
        };
        if let Some(shared) = self.memo.get_mut(&(origin, t.0)) {
            stats.window_fold_hits += 1;
            if !shared.verified {
                // §2.14's exactness proof, MEASURED once per shared fold: it must equal
                // a per-session recompute bit-for-bit (asserted 0 by the parity gate).
                stats.window_fold_divergence += fold_divergence(&shared.fold, &compose());
                shared.verified = true;
            }
            return Arc::clone(&shared.fold);
        }
        let fold = compose();
        stats.window_folds += 1;
        stats.window_composed_rows += fold.rows.len() as u64;
        stats.window_relay_rows_composed += fold.relay_rows;
        stats.window_levels_gone_on += fold.levels_gone_on;
        stats.window_gone_on_ticks_max = stats.window_gone_on_ticks_max.max(fold.gone_on_ticks);
        stats.window_rows_kept += fold.rows_kept;
        stats.window_relay_stamp_missing += fold.relay_stamp_missing;
        stats.window_relay_unrostered += fold.relay_unrostered;
        stats.window_relay_stamp_skew_ticks = stats
            .window_relay_stamp_skew_ticks
            .max(fold.relay_stamp_skew_ticks);
        stats.window_relay_moving_skew_ticks = stats
            .window_relay_moving_skew_ticks
            .max(fold.relay_moving_skew_ticks);
        stats.window_relay_depth_max = stats.window_relay_depth_max.max(fold.relay_depth_max);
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
        let hops = standing.authors.len();
        stats.window_full_chain_folds += u64::from((fold.fresh_levels == hops) & (hops >= 2));
        let fold = Arc::new(fold);
        let shared = SharedFold::of(Arc::clone(&fold));
        self.memo.insert((origin, t.0), shared);
        fold
    }

    /// THE LIVE EMISSIONS (Slice C1 — §2.4/§2.7): tell the client what the step `report` did to its picture, whose newest
    /// tick was `before`: the whole of it where the epoch went up, else what changed in it; and the poses of the picture's
    /// tick, where that is another one. Whether the whole of it went out.
    fn tells(
        &mut self,
        session: &mut Session,
        standing: &Standing<'_>,
        report: window::AdvanceReport,
        before: Option<UniverseTick>,
        says: &mut Says<'_>,
    ) -> bool {
        let Says {
            looks,
            stats,
            outbox,
        } = says;
        stats.window_compose_hold_ticks += report.holds;
        stats.window_hop_dead += report.dead_hops;
        stats.window_t_monotone_stalled += u64::from(report.stalled);
        stats.window_origin_swap_deferred += u64::from(report.swap_deferred);
        stats.window_origin_swap_forced += u64::from(report.swap_forced);
        stats.window_trace_rows += trace_drawn_rows(
            self.config.trace_realm_kind,
            session.client,
            &session.shadow,
            standing.authors.len(),
            standing.prefix,
            standing.covers_lineage,
            standing.hop_pending,
        );
        let hold = self.tuning.hold_ttl_ticks;
        let frame = session.shadow.frame;
        let frame = frame.expect("a picture that took a step stands in a frame");
        let (origin, epoch) = (frame.realm(), session.shadow.origin_epoch);
        // Did THIS step bring another tick? ONE option, computed once (HR5: the two emission guards below read it
        // without a short-circuit side no run can reach) — `None` for a step that took no fold (an unconfirmed chain).
        let newer = session.shadow.last_t.filter(|at| before != Some(*at));
        let picture = standing.picture(origin, &session.shadow);
        if report.epoch_bumped {
            // THE SWAP LEVEL: one full composed level in the new origin — the atomic-swap
            // signal the client replaces its scene on. Ordered AFTER any AuthorityChanged the
            // inbound pass pushed this tick, on the same reliable control stream (§2.7).
            // (No tick: a login whose realm has said no level yet. Its level names that realm alone, at rest.)
            let t_level = session.shadow.last_t.unwrap_or(UniverseTick(0));
            crate::tally::tells(session.client, &session.shadow);
            stats.window_looks_carried += session.scene.level(&picture, t_level, hold, looks);
            let rows = session.scene.rows(&picture, frame, t_level, None);
            push_level(outbox, session.client, (origin, epoch), rows);
            stats.scene_levels_sent += 1;
        } else if let Some(t_now) = newer {
            // The reliable DELTA on membership/body change at a stable epoch (§2.6.5 step 8):
            // each realm that joined, left or looks another way than the client was told. Pose
            // motion never rides here — it is the datagram's cargo below.
            //
            // THE LOOK SHELF (2026-09-04): a drawn row whose chain windows state no look yet
            // (the hand-over churn) keeps the last look this session emitted, for one hold.
            crate::tally::tells(session.client, &session.shadow);
            let change = session.scene.follow(&picture, t_now, hold, looks);
            stats.window_looks_carried += change.carried;
            if !change.is_empty() {
                let told = Some(&change.told);
                let added = session.scene.rows(&picture, frame, t_now, told);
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
        // THE PER-TICK COMPOSED DATAGRAM: a fresh fold landed ⇒ ship the drawn set's poses,
        // MTU-partitioned, the per-session monotone frame id stamped by this pass (lawful:
        // a composed row is a NEW row this plane authors from attested inputs). The ORIGIN
        // never rides a datagram row (its own frame is the tail — the head≠tail law).
        if let Some(t_now) = newer {
            // ★ THE SKY ANCHOR RIDES EVERY CHUNK OF THE TICK (owner ruling 2026-09-02 R1), and a tick with no drawn row
            // ships one datagram too: a pilot alone in a hull with nothing else in range must still be told where the
            // galaxy is, and (F8-16b) up to which tick the picture is whole.
            self.sky_anchored += u64::from(session.shadow.sky_anchor().is_some());
            // The rows are encoded once for all the sessions that see this fold: a picture is a fold of this pass, and nothing
            // beside it.
            let shared = self.memo.get_mut(&(origin, t_now.0));
            let shared = shared.expect("the pass made the fold that the picture took");
            let tails = shared
                .tails
                .get_or_insert_with(|| datagram_tails(&session.shadow));
            session.realm_feed_frame_id += 1;
            let head = RealmDatagramHead {
                sub: SubId(0),
                frame_id: session.realm_feed_frame_id,
                source_tick: self.local_tick,
                universe_tick: t_now,
                origin_epoch: epoch,
            };
            for tail in tails.iter() {
                outbox.0.push((
                    session.client,
                    MsgClass::RealmSnapshot,
                    vd_sim::io::bytes(head.with_tail(tail)),
                    vd_sim::io::Durability::Ephemeral,
                ));
                stats.scene_datagrams_sent += 1;
            }
        }
        report.epoch_bumped
    }

    /// ★ THE LEVEL IS RESTATED ON THE KEEP-ALIVE BEAT (2026-09-04, the sixteenth
    /// flight's lesson): a client that refused one level (it was malformed, or its
    /// decode failed) stays at its old epoch and holds every later datagram until the
    /// next epoch bump — a freeze nobody on the server can see. The beat re-states the
    /// whole level at the CURRENT epoch, so a client behind catches up within two
    /// beats, and a client already current replaces its scene in place (same epoch:
    /// tracks kept, nothing forgotten). The baseline resets with it, so the next delta
    /// diffs against what was actually stated. Example: the client refuses one level
    /// at the hand-over into the star realm; half a second later the beat restates it,
    /// and the pilot sees at most a short hold, never a frozen sky.
    ///
    /// ★ IT IS THE PICTURE OF THE REALM THAT IS DRAWN, in that realm's own frame, also while the next one is waited for
    /// (F8-15c, the step 1 plan's §3.120 item 3 (g), and F8-16a). Example: a walker on the third planet steps aboard a hull
    /// on the beat; before F8-15c the planet's rows were stated as if they stood round the hull, for some ticks.
    ///
    /// ★ NOT TO A CLIENT THAT HAS NOT TAKEN THE WORDS BEFORE IT (F8-15e, the step 1 plan's §3.123 item 3 (e)). Said
    /// twice a second, the whole picture is the one word whose size and pace the line has to carry; on a line that
    /// cannot, each one more makes every other word wait longer. What changes goes as always, and the next beat asks
    /// again. ★ AND A PICTURE THAT ONE WORD DOES NOT HOLD IS NOT SAID AGAIN (a review's finding): its first part alone
    /// would take the rest out of the client's picture until the other parts come.
    fn restates(&mut self, session: &mut Session, says: &mut Says<'_>) {
        let drawn = session.shadow.frame.zip(session.shadow.last_t);
        let drawn = drawn.map(|(frame, at)| (frame, at, self.standing(frame.realm())));
        let drawn = drawn.filter(|(.., standing)| !standing.authors.is_empty());
        let Some((frame, t_level, standing)) = drawn else {
            return;
        };
        let Says {
            looks,
            stats,
            outbox,
        } = says;
        let waits = outbox.is_behind(session.client) | !session.scene.fits_one_word();
        stats.scene_levels_withheld += u64::from(waits);
        if waits {
            return;
        }
        let (origin, epoch) = (frame.realm(), session.shadow.origin_epoch);
        let picture = standing.picture(origin, &session.shadow);
        let hold = self.tuning.hold_ttl_ticks;
        stats.window_looks_carried += session.scene.level(&picture, t_level, hold, looks);
        let rows = session.scene.rows(&picture, frame, t_level, None);
        push_level(outbox, session.client, (origin, epoch), rows);
        stats.scene_levels_restated += 1;
    }
}

/// ★ TELL `client` THE WHOLE PICTURE in the realm `at.0` and its epoch `at.1`. Where one word does not hold it (F8-15e, a
/// review's finding; [`vd_wire::framing::LIST_WORD_BYTES`]), the first part is the level that turns the picture, and each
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
    /// The window of each author, and the author's realm as the looker of that window reads it.
    windows: Vec<WindowId>,
    views: Vec<window::View<'a>>,
    /// Whether the chain was cut where it came to one realm twice ([`window::Chain::cycled`]).
    cycled: bool,
    /// How many windows of the chain, leaf first, make the picture, and the newest tick that they say together
    /// ([`window::fresh_prefix`]). None while the realm's own window did not say all of its opening
    /// ([`window::View::confirmed`]).
    prefix: usize,
    newest: Option<vd_core::UniverseTick>,
    /// ★ Whether the windows show the whole chain that the book names (F8-15e, [`super::Parents::chain`]), and whether
    /// what is missing is on its way: the next window waits for the words of its opening, or the book waits for the name of
    /// the realm round the outermost one.
    covers_lineage: bool,
    hop_pending: bool,
    /// ★ What the picture of these windows lacks (F8-16a). Nothing in the steady state.
    lacks: window::Lacks,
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
        let own = catalog.own_of(origin).map(|window| windows.view(window));
        // ★ OF TWO WAYS UP THE PICTURE TAKES THE ONE THAT SHOWS MORE OF IT (F8-16a, rule 15), of two that show it alike the
        // one whose words stand nearer to the newest one of the player's own realm, and then the one that the book names. So a
        // hull that crossed keeps its old way until each window of the new one speaks, and it takes the word of the computer
        // that has the hull as soon as there is one.
        let rank = |child: RealmId, way: &[window::ChainHop]| {
            let off = |hop: &window::ChainHop| {
                let view = windows.view(hop.window);
                view.stands_off(own?, &windows.spoken, tuning)
            };
            let parts = way.iter().map_while(|hop| Some((hop.author, off(hop)?)));
            let top = parts.clone().last().map_or(child, |(author, _)| author);
            (
                Reverse(parents.chain(top).realms.len()),
                Reverse(parts.map(|(_, off)| off).max()),
                parents.is_in(child, way[0].author),
            )
        };
        let chain = window::derive_chain(origin, catalog, &rank);
        let views = chain.hops.iter().map(|hop| windows.view(hop.window));
        let views: Vec<window::View<'_>> = views.collect();
        let own = own.filter(|own| own.confirmed(tuning));
        let prefix = own.map(|_| window::fresh_prefix(&views, &windows.spoken, tuning));
        let (prefix, newest) = prefix.unwrap_or_default();
        // What stands round the outermost realm of the windows, one more of the chain or nothing at all.
        let top = chain.hops.last().map(|hop| parents.chain(hop.author));
        let authors: Vec<RealmId> = chain.hops.iter().map(|hop| hop.author).collect();
        let asks = |top: &&Chain| window::hop_pending(&top.realms, 1, catalog);
        let above = top.as_ref().filter(asks);
        let above = above.and_then(|top| top.realms.split_last());
        let above = above.map_or(&[][..], |(_, above)| above);
        let lacks = window::Lacks {
            parts: authors.iter().skip(prefix).chain(above).copied().collect(),
            is_open: top.as_ref().is_some_and(|top| top.waits_for_a_name(1)),
        };
        let standing = Standing {
            authors,
            windows: chain.hops.iter().map(|hop| hop.window).collect(),
            views,
            cycled: chain.cycled,
            prefix,
            newest,
            covers_lineage: top.as_ref().is_some_and(|top| top.is_covered_by(1)),
            hop_pending: !above.is_empty() | lacks.is_open,
            lacks,
        };
        if says & (prefix < standing.views.len()) {
            standing.say_where_it_stops();
        }
        standing
    }

    /// Whether the realm has a window at all. A realm that has none is not drawn, and that is counted (§2.6.6).
    fn is_open(&self, stats: &mut GatewayStats) -> bool {
        stats.window_chain_cycle += u64::from(self.cycled);
        stats.window_unresolved_standing += u64::from(self.authors.is_empty());
        !self.authors.is_empty()
    }

    /// ★ Whether the windows show the whole picture that is to be had beside the drawn one of `shadow` (F8-16a): the realm's
    /// own window speaks, and the picture lacks no part that the drawn one shows.
    fn is_whole_beside(&self, shadow: &window::ShadowScene) -> bool {
        (self.prefix > 0) & !shadow.shows_more_than(&self.lacks)
    }

    /// The newest tick that the realm's own window heard.
    fn newest_of_its_own(&self) -> Option<UniverseTick> {
        self.views.first().and_then(|own| own.newest())
    }

    /// The picture that a session draws of these windows, with the poses of `shadow`.
    fn picture<'b>(&'b self, origin: RealmId, shadow: &'b window::ShadowScene) -> Picture<'b> {
        Picture {
            origin,
            authors: &self.authors,
            windows: &self.windows,
            views: &self.views,
            shadow,
        }
    }

    /// ★ SAY WHERE THE CHAIN STOPS (2026-09-02), once a beat: a chain whose fresh prefix is shorter than its length
    /// folds no sky, and every refusal counter reads zero.
    fn say_where_it_stops(&self) {
        let hops = self.authors.iter().zip(&self.views);
        let stamps: Vec<(RealmId, Option<u64>, Option<u64>, usize)> = hops
            .map(|(author, view)| {
                let ticks: Vec<u64> = view.ticks().map(|t| t.0).collect();
                let (first, last) = (ticks.last().copied(), ticks.first().copied());
                (*author, first, last, ticks.len())
            })
            .collect();
        tracing::warn!(
            prefix = self.prefix,
            hops = self.views.len(),
            ?stamps,
            "the chain's fresh prefix stops short — per hop: (author, oldest, newest, count)"
        );
    }

    /// How far the newest level of a hop stands from the origin's, at most: [`u64::MAX`] for a hop with none.
    fn stamp_gap(&self) -> u64 {
        let newest = |view: &window::View<'_>| view.newest().map(|t| t.0);
        let mut hops = self.views.iter().map(newest);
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
    /// The fold's rows as the datagrams carry them, made for the first session that sees the fold.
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
/// distance, and the chain's state. `target: "vd_trace"`, read off the gateway's
/// log by a script into a per-tick table. Returns how many rows were logged. `None` logs nothing.
/// Example: `VD_TRACE_REALM=Star` and a pilot flying past the star: every tick one line says where
/// the star is relative to the hull.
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

/// One fresh fold: what each realm of the chain says for the tick `t` ([`window::View::level_for`]), and the
/// composer over it. Monomorphic straight-line (HR5) — the branching lives in `window::compose`.
#[allow(clippy::too_many_arguments)]
fn compose_fresh(
    origin: RealmId,
    origin_frame: FrameRef,
    t: UniverseTick,
    authors: &[RealmId],
    views: &[window::View<'_>],
    prefix: usize,
    sky_frame: Option<FrameRef>,
    beyond: Beyond<'_>,
    tuning: &window::WindowTuning,
) -> window::Composed {
    let fresh = &views[..prefix];
    // (The window above relays the same author's words, one hop later.)
    let above = fresh.iter().skip(1).zip(authors);
    let above = above.map(|(above, author)| above.inside_of(*author));
    let above = above.chain(std::iter::repeat(None));
    let levels = fresh.iter().zip(above).map(|(view, relayed)| {
        let level = view.level_for(t, relayed, tuning);
        level.expect("a picture's tick is one that each window of its prefix can say")
    });
    let levels: Vec<window::Level<'_>> = levels.collect();
    let rosters = fresh.iter().zip(&levels);
    let rosters = rosters.map(|(view, level)| view.roster_of(level, tuning));
    let rosters: Vec<window::Roster<'_>> = rosters.collect();
    let mut fold = window::compose_in(
        origin,
        origin_frame,
        t,
        authors,
        &rosters,
        prefix,
        views,
        sky_frame,
        beyond,
        tuning,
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
    let is_named = held.ingest.named_lately(child);
    let said = (!is_named).then(|| said_in(statements)).flatten();
    if !is_named & !held.ingest.opened_behind(said) {
        // PARKED, not dropped (the same first-roster race as the direct markers — the relay is
        // forwarded send-on-change, once): counted, held newest-fence-wins, re-admitted through
        // the full admission the moment the author's level vouches the child. The interior
        // parks WITH its relay (slice 3) — same seal, same race, same drain.
        stats.window_relay_unvouched += 1;
        let relay = Relayed {
            fence: child_fence,
            said,
            statements: statements.to_vec(),
            interior,
        };
        held.keep_relay(child, relay);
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

/// The tick of the newest level in a sealed batch of a child's statements. None where it holds none, or does not open. It is asked
/// of a batch alone whose child nobody named here ([`window::WindowIngest::opened_behind`]).
fn said_in(statements: &[u8]) -> Option<UniverseTick> {
    let opened = open_relay_statements(statements).unwrap_or_default();
    let levels = opened.iter().filter_map(|statement| match statement {
        RelayedStatement::Level { at, .. } => Some(*at),
        RelayedStatement::Body { .. } => None,
    });
    levels.max()
}

/// The ONE relay admission (direct + drained-parked), applied AFTER the sender + roster vouches:
/// the child's fence orders incarnations, the seal opens HERE (the one reader of what it says), and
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
///
/// ★ WHICH WORD COMES ON WHICH WINDOW THE SHARD DECIDES (F8-17b, `window_book.rs`), and each half of a picture is read of its own window: so a list on
/// the window for everybody, or a row on a looker's window, changes no picture.
pub(crate) fn on_window_row(
    from: NodeId,
    window_id: WindowId,
    row: WindowRow,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let GatewaySessions { windows, looks, .. } = sessions;
    // ★ A REALM'S OWN LOOK NAMES ITS COMPUTER (F8-16a, `window_book.rs`): the look is about the realm that says it (SL3), and
    // the sender is the one that the link proved.
    if let WindowRow::Body {
        subject,
        stmt: BodyStmt::SelfLook { .. },
        ..
    } = &row
    {
        windows.names(from, *subject);
    }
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
            let (at, tuning) = (level.at, window_tuning(config));
            match held.ingest.ingest_part(level, part, parts, &tuning) {
                window::Ingested::Applied => {
                    stats.window_rows_ingested += 1;
                    drain_parked(held, looks, &tuning, stats);
                    windows.spoken.hear(at, &tuning);
                    windows.passes_inside(window_id, at, &tuning);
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
            match held.scope() {
                // ★ On the window for everybody the names are of those who stand still no more (F8-17b, stage S4t).
                WindowScope::Occupants => held.ingest.ingest_gone(&removed),
                WindowScope::Child(_) => held.ingest.ingest_membership(&added, &removed),
            }
            stats.window_rows_ingested += 1;
        }
        WindowRow::StaticRows { rows, authored_at } => {
            let tuning = window_tuning(config);
            held.ingest.ingest_static_rows(rows, authored_at, &tuning);
            stats.window_rows_ingested += 1;
            // A roster landing can un-park a statement that was waiting for one: the static lane is the
            // only roster a realm with no moving children ever states.
            drain_parked(held, looks, &tuning, stats);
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
    // (An own look named its window before it came here; what is said of a child asks for no author.)
    let author = held.author().unwrap_or(subject);
    if !window_body_admissible(&stmt, subject, author, &children) {
        stats.window_misauthored_body += 1;
        tracing::warn!(
            %subject,
            %author,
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
        if let Some(relay) = waited.relay {
            admit_waited(held, looks, (child, &relay), tuning, stats);
        }
    }
    for (child, relay) in held.takes_the_early() {
        admit_waited(held, looks, (child, &relay), tuning, stats);
    }
}

/// [`admit_relay`] for a batch that waited.
fn admit_waited(
    held: &mut GatewayWindow,
    looks: &mut LookTable,
    (child, relay): (RealmId, &Relayed),
    tuning: &window::WindowTuning,
    stats: &mut GatewayStats,
) {
    let Relayed {
        fence,
        statements,
        interior,
        ..
    } = relay;
    admit_relay(
        held, looks, child, *fence, statements, interior, tuning, stats,
    );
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
