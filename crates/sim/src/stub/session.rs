//! THE GATEWAY↔SHARD SESSION LANE: attach, admit, adopt, detach.
//!
//! Owns: the dispatch of every [`GatewayToShard`] message, the ONE admit-pose seam a login births
//! its dot through, the transfer-destination input slot (including the one buffered until this
//! realm's lease lands), the grant-flip that turns a provisional dot into an authoritative one, and
//! the replies that go back the other way.
//!
//! Does NOT own: the credential. A shard NEVER sees a ticket — it acts on a `(SessionId, Fence)`
//! handed over this lane and drops a stale-fence input with a logged reason. Nor does it own the
//! directory round-trip that makes a grant real (`realm_head`).

use super::{
    DiscardReason, Dot, Dots, EntityMint, GhostColliderRegistration, InputLog, OpenWindows,
    StubConfig, StubStats, apply_input, mint_entity, on_window_close, on_window_open,
};
use crate::authority::{Authority, AuthorityCmd};
use crate::io::{Durability, MsgClass};
use crate::runtime::{ClockSample, NodeIdentity, OutboundBox};
use bevy_ecs::prelude::{ResMut, Resource};
use std::collections::BTreeMap;
use vd_core::glam::DVec3;
use vd_core::kinematics::{self};
use vd_core::pose::{LatticePos, StampedPose};
use vd_core::{AccountId, EntityId, Fence, NodeId, SessionId, UniverseTick};
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp, OwnerRecord};
use vd_wire::session_flow::{GatewayToShard, ShardToGateway};

/// One transfer-destination input slot, as its gateway sent it. Where this shard's realm lease has not landed, it is held
/// until then (Stage B2 — closes DEFERRED D-8's app-drop loss point). The gateway emits `OpenInputSlot` exactly ONCE for
/// each move of the route (at `apply_commit`, ★ and since F4 at the directory's head of a re-home) and the saga is
/// forward-only past the commit, so dropping the slot for a late lease stranded the adopt PERMANENTLY — the reproduced
/// fence-7 strand (rehome_one_mechanism §4v, fact 3). Held here instead and drained the moment the lease is affirmed; the
/// adopt HeadRead pump then flips the grant and `PendingCrossings` drains as usual.
#[derive(Debug, Clone, Copy, PartialEq)]
struct InputSlot {
    fence: Fence,
    account: AccountId,
    resume_from_seq: u64,
    subject: DirectoryKey,
    from: NodeId,
}

/// Input slots buffered awaiting the realm lease, keyed by session (Stage B2). Holds ≤(concurrent
/// inbound transfers) entries transiently. ★ A SLOT KEEPS NO LIFE (slice 2's part 2d; the step 1 plan's §3.68 item 6):
/// the gateway sends it ONCE, so a slot that left after W ticks would strand a live adopt for ever, where a waiting
/// crossing is sent again by its saga ([`PendingCrossings`]). An entry whose lease never lands stays until the shard's
/// restart (registered, D-PHYS-1). Example: a player crosses into the galaxy while the galaxy's shard waits for its
/// lease; the slot waits with it, and the player is adopted when the lease comes.
#[derive(Resource, Debug, Default)]
pub struct PendingInputSlots(BTreeMap<SessionId, InputSlot>);

/// Read-only context for one gateway-message dispatch.
pub(crate) struct GatewayMsgCtx<'a> {
    pub(crate) config: &'a StubConfig,
    pub(crate) identity: &'a NodeIdentity,
    pub(crate) clock: &'a ClockSample,
    pub(crate) realm_fence: Option<Fence>,
}

/// Resolve the BIRTH pose for a login-admitted avatar — THE one admit-pose seam (HR3): every login births
/// its dot through here, with NO origin/home fork (only the pose value differs).
///
/// TWO SOURCES, asked in order, and BOTH must already be measured from THIS realm's own centre:
///   1. `offered` — the pose the gateway put in `AttachSession`, already measured from this realm's centre.
///      It is descended there over a private copy of the whole seed forest, which is the one place in the
///      login path where a party that owns no realm still does realm arithmetic. That is a KNOWN OPEN
///      BREACH, not a design: the descent belongs level by level in the chain, and the reason it is not
///      there yet is a bootstrap circularity measured in `home_placement` (gateway.rs) and asserted by
///      `nothing_of_the_home_lineage_is_running_at_the_instant_the_login_descent_must_answer`. Whoever
///      offers the pose, THIS end is unchanged: it is checked, never converted.
///   2. `config.spawn_poses` — this realm's OWN stored poses, keyed by account. Empty today; the P7 durable
///      per-realm pose store fills exactly this map, and a per-realm store's poses are realm-local by
///      construction. Nothing on the boot path fills it any more.
///
/// Neither ⇒ origin-at-rest in `config.frame` — the literal every rig has always taken.
///
/// A POSE IN THE WRONG FRAME IS REFUSED, COUNTED AND LOGGED, and the avatar births at the origin instead.
/// This is the whole point of the change. It used to be handed to [`rebind_pose_to_dest`] with an identity
/// frame context, which RENAMED the frame and moved no number — so a stored universe-absolute (145 m from
/// its star, 3 m above its planet) was planted 3 m… from the star, 145 m from where the player left. The
/// number was never converted; it just started claiming to be local. After the fold's removal there is no
/// universe-root frame anybody may measure in at all, so there is nothing left to relabel FROM: a pose that
/// is not in this shard's frame is a routing mistake, and the honest answer is to say so out loud rather
/// than plant the player somewhere arbitrary.
///
/// Concrete (non-generic); every arm is exercised by the unit tests; no wall-clock/rng (the `tick` is the
/// clock's). The chosen pose is [`StampedPose::sanitized`] (a config / P7-store / wire pose can never
/// poison the sim) and RE-STAMPED to the current tick.
pub(crate) fn resolve_spawn_pose(
    config: &StubConfig,
    account: AccountId,
    offered: Option<StampedPose>,
    tick: UniverseTick,
    stats: &mut StubStats,
) -> StampedPose {
    let origin = StampedPose::at_rest(config.frame, DVec3::ZERO, tick);
    let Some(stored) = offered.or_else(|| config.spawn_poses.get(&account).copied()) else {
        return origin;
    };
    let stored = StampedPose {
        universe_tick: tick,
        ..stored.sanitized()
    };
    if stored.frame != config.frame {
        stats.spawn_poses_refused += 1;
        tracing::error!(
            offered_frame = ?stored.frame,
            own_frame = ?config.frame,
            realm = %config.realm,
            "a spawn pose measured in a frame this realm is not — birthing at the origin instead. \
             A realm cannot convert a position into its own frame: it does not know where it itself \
             sits, and the party that put it there must state the pose in this frame or not at all.",
        );
        return origin;
    }
    stored
}

/// Handle one gateway→shard message.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_gateway_msg(
    bytes: &[u8],
    from: NodeId,
    ctx: &GatewayMsgCtx<'_>,
    dots: &mut Dots,
    mint: &mut EntityMint,
    log: &mut InputLog,
    pending_slots: &mut PendingInputSlots,
    registration: &mut GhostColliderRegistration,
    windows: &mut OpenWindows,
    wants: &mut crate::stub::artifact_ship::ArtifactWants,
    weather_wants: &mut crate::stub::weather::WeatherWants,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let Ok(msg) = postcard::from_bytes::<GatewayToShard>(bytes) else {
        stats.undecodable += 1;
        tracing::error!("undecodable gateway->shard message");
        return;
    };
    match msg {
        GatewayToShard::AttachSession {
            session,
            fence,
            account,
            spawn,
        } => {
            // An avatar cannot exist on a shard that doesn't own its realm yet:
            // defer (counted); the gateway retries attach until it sees the reply.
            let Some(realm_fence) = ctx.realm_fence else {
                stats.attaches_deferred += 1;
                return;
            };
            // ★ F8-11 PART B (ruling PH80; the step 1 plan's §3.110 part B (f) and (g)): a copy of the session with
            // another account is an earlier life's. The attach ends it as a log-out ends it, and answers nothing and
            // makes no copy; the gateway's own retry makes the new account's copy after the old one left.
            if ends_another_accounts_copy(
                dots,
                session,
                account,
                fence,
                ctx.clock.local_tick.0,
                stats,
            ) {
                return;
            }
            // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 item 8a (i)): whether this attach makes the copy.
            let Dots(book, indexes) = &mut *dots;
            let fresh = !book.contains_key(&session);
            // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the book's own insert keeps its index by the
            // thing. It makes the copy only where the session holds none, as the entry did, so the mint advances only then.
            let mut born = || {
                let entity = mint_entity(mint, ctx.identity.node_id);
                // Birth at the pose the gateway measured against THIS realm (or this realm's own stored
                // one), or at the origin when there is none. ONE admit path — only the pose value changes;
                // the Ghost birth → LeaseGrant → Promote → SessionAttached flow is unchanged.
                let pose =
                    resolve_spawn_pose(ctx.config, account, spawn, ctx.clock.universe_tick, stats);
                Dot {
                    last_stick: None,
                    walk_stick: None,
                    stick_at: vd_core::TickId(0),
                    stick_said: UniverseTick(0),
                    session_ask_at: vd_core::TickId(0),
                    // ★ THE LOGIN RECORDS (S1.6, B145's interim until the characters' records, B146): a new player starts
                    // with the human body and the login suit; from here they are the player's and cross with it (PH32
                    // item 1). It waits for its final ground (PH22). The table of kinds makes them (PH33): the one place
                    // that makes a player, until P7's saved record restores one.
                    walker: super::kinds::born_at_login(ctx.config),
                    entity,
                    account,
                    session_fence: fence,
                    gateway: from,
                    granted: false,
                    input_active: false,
                    adopting: false,
                    // Born a Ghost: a pre-grant login simulates NOTHING (`simulates()==false`),
                    // so it emits no frame until the LoggedIn grant flip Promotes it Ghost→Owned
                    // at the recorded grant fence (the IDENTICAL Promote the transfer-dest uses).
                    authority: Authority::Ghost {
                        source_fence: Fence::GENESIS,
                        since_tick: ctx.clock.local_tick,
                    },
                    departing: false,
                    entity_fence: Fence::GENESIS,
                    pose,
                    // The angles come FROM the pose, never from zero: the integrator rebuilds the
                    // orientation from them every tick, so a birth that zeroed them would face the
                    // dot at the frame's default no matter what pose it was handed
                    // (`kinematics::yaw_pitch_from_orient` — the two stores of one truth).
                    yaw: kinematics::yaw_pitch_in_frame(pose.orient * DVec3::Y, pose.orient).0,
                    pitch: kinematics::yaw_pitch_in_frame(pose.orient * DVec3::Y, pose.orient).1,
                    // The stand's own up (ruling V11, `D-TERRAIN-4`): a planet spawn states the
                    // radial; a space spawn states the frame's `+Y`, which is what it always was.
                    up: pose.orient * DVec3::Y,
                    last_applied_seq: None,
                    // Seed to the spawn offset: tick-1's swept segment is degenerate. Origin when no stored
                    // pose (byte-identical to the old `DVec3::ZERO`); the stored offset otherwise.
                    look_extent_m: vd_core::look::OCCUPANT_FIGURE_EXTENT_M,
                    prev_offset: pose.pos,
                    prev_at: pose.universe_tick,
                    before_bytes: None,
                    // ★ F7-4: a login is placed by no hand-over.
                    placed_by: None,
                }
            };
            if fresh {
                book.insert(session, born());
            }
            let dot = book
                .get_mut(&session)
                .expect("this attach made the copy, or an earlier attach did");
            // Idempotent re-attach: refresh the fence if the gateway's advanced.
            if fence > dot.session_fence {
                dot.session_fence = fence;
            }
            if dot.granted {
                // Authority recorded: confirm (idempotently, on every retry).
                let reply = ShardToGateway::SessionAttached {
                    session,
                    entity: dot.entity,
                    frame: ctx.config.frame,
                    realm_fence,
                };
                push_session_reply(outbox, from, &reply);
            } else {
                // The avatar exists ONLY provisionally until the directory records its grant. No reply yet — the
                // gateway retries attach. ★ F7-9, THE ATTACH'S OWN ASK (ruling PH75; the step 1 plan's §3.105 item 8a
                // (i)): the attach that makes the copy asks at once, and the copy joins the index of the copies that wait
                // at its next ask (`stub::waiting`, asked by `request_pending_grants`). An attach that comes again asks
                // nothing: the gateway says the attach again at its own cadence, and the index asks at the
                // retry interval. Example: 500 logins during a cut of the link to the orchestrator ask 500 times at once,
                // then 500 times at each retry interval, never at each tick.
                if fresh {
                    let op = DirectoryOp::LeaseGrant {
                        key: DirectoryKey::Entity(dot.entity),
                        owner: AuthorityRef::Shard(ctx.identity.node_id),
                        fence: Fence::GENESIS.next(),
                    };
                    outbox.push_flow(
                        ctx.config.orchestrator,
                        MsgClass::Saga,
                        &InterShardFlow::Directory(op),
                    );
                }
                indexes.waiting.join(
                    session,
                    crate::stub::waiting::next_ask(
                        ctx.clock.local_tick.0,
                        ctx.config.realm_recheck_interval,
                    ),
                );
            }
        }
        GatewayToShard::SessionInput {
            session,
            fence,
            input_bytes,
        } => {
            apply_input(dots, log, ctx, session, fence, &input_bytes);
        }
        GatewayToShard::DetachSession { session, fence } => {
            match dots.0.get_mut(&session) {
                Some(dot) if fence.is_stale_against(dot.session_fence) => {
                    log.record_discarded(session, None, DiscardReason::StaleFence);
                }
                Some(_) => {
                    // Where the copy stays until its record is given back, the SessionDetached reply waits for that too.
                    if leaves_with_its_login(dots, session, ctx.clock.local_tick.0) {
                        push_session_reply(
                            outbox,
                            from,
                            &ShardToGateway::SessionDetached { session },
                        );
                    }
                }
                None => {
                    // Idempotent: detaching an unknown session still confirms.
                    push_session_reply(outbox, from, &ShardToGateway::SessionDetached { session });
                }
            }
        }
        GatewayToShard::OpenInputSlot {
            session,
            fence,
            account,
            resume_from_seq,
            subject,
        } => {
            // A transfer-DESTINATION input slot. The gateway sends this only AFTER the
            // directory committed authority to this shard (the saga's `commit_cas`), so the
            // shard may APPLY this session's input even before its own per-entity grant
            // records: the post-marker cut buffer the gateway held drains here. The dot is
            // `input_active` and ADOPTS the transfer subject (1c.8): its entity becomes the
            // SUBJECT id (the record the CAS moved here), so the adopt HeadRead lands on that
            // record and flips `granted` (authority-held). It STAYS a Ghost (`simulates()==false`)
            // — it renders nowhere (no pose carried) until the saga `Promote` flips it in
            // `on_saga_promote` (1d.5b.3b; `apply_crossing` only STORES the pose) — and gets
            // no `SessionAttached` reply (the source still owns the client connection — R2).
            // ★ A player that a re-home landed here already is not adopted again (F4): see `adopt_input_slot`.
            let slot = InputSlot {
                fence,
                account,
                resume_from_seq,
                subject,
                from,
            };
            let Some(realm_fence) = ctx.realm_fence else {
                // No realm lease yet: BUFFER + count (Stage B2 — closes DEFERRED D-8's app-drop loss
                // point, reproduced live as the fence-7 permanent strand, rehome_one_mechanism §4v
                // fact 3). The saga is forward-only past the commit, so hold the slot, and
                // `drain_pending_input_slots` replays it the moment the lease lands. (★ Since F8-16c the gateway says
                // the word again until this shard answers it, so the hold saves some ticks and nothing more.)
                stats.input_slots_deferred += 1;
                pending_slots.0.insert(session, slot);
                tracing::warn!(
                    ?session,
                    ?subject,
                    "OpenInputSlot BUFFERED — no realm lease yet; the adopt drains when the lease lands"
                );
                return;
            };
            adopt_input_slot(
                session,
                slot,
                realm_fence,
                ctx.config,
                ctx.clock,
                dots,
                registration,
                stats,
                outbox,
            );
        }
        GatewayToShard::WindowOpen {
            window,
            scope,
            static_held,
        } => {
            on_window_open(
                windows,
                from,
                window,
                scope,
                static_held,
                ctx.config,
                ctx.clock.local_tick,
                stats,
            );
        }
        GatewayToShard::WindowClose { window } => {
            on_window_close(windows, from, window, stats);
        }
        // ASK FOR THE SKY — RETIRED (S11, owner ruling 2026-08-27). A shard states no sky at all now:
        // the GATEWAY holds the galaxy and states it ONCE. The arm stays on the wire because deleting a
        // variant renumbers every later one, and a positional test guards that. Still COUNTED, so a
        // gateway that has not caught up is visible rather than silently ignored.
        GatewayToShard::SkyRequest => {
            stats.sky_requests_taken += 1;
        }
        // A SESSION's WORLD ACTION (the voxel foundation, slice 4 plant; R-5): the arm is on the wire
        // so its index is fixed, and the placement path that consumes it is slice 10's. Until then it
        // is COUNTED, never silently dropped, and the client hears nothing: a refusal it could act on
        // needs the placement rule to name a reason, and inventing one here would be a stand-in.
        GatewayToShard::SessionAction { .. } => {
            stats.session_actions_unrouted += 1;
        }
        // ★ THE ARTIFACT WANT (the far-view ship): a gateway that draws this realm asks for its
        // artifact; the emitter answers on the next tick, paced.
        GatewayToShard::ArtifactWant {
            realm,
            digest,
            view,
        } => {
            crate::stub::artifact_ship::on_artifact_want(
                from, realm, digest, view, ctx.config, wants, stats,
            );
        }
        // ★ THE WEATHER WANT (ruling B147 WA1): recorded for this beat; the answer goes after the inbound.
        GatewayToShard::WeatherWant { realm, held } => {
            crate::stub::weather::on_weather_want(
                from,
                realm,
                held,
                ctx.config.realm,
                weather_wants,
                stats,
            );
        }
    }
}

/// The session key of a body with no client ([`Dot::has_client`]): the thing's own number. The same messages give the
/// same key at a replay, and one lookup finds the body when its client's slot comes.
pub(crate) fn clientless_key(entity: EntityId) -> SessionId {
    SessionId(entity.0)
}

/// ★ THE WORD "THE PLAYER IS HERE" (F4, ruling PH50; the step 1 plan's §3.77 item 6), to the gateway of the body's client:
/// this shard holds the player, so the gateway opens this shard's picture for the client and points the avatar at it. The
/// shard says it at a promote, at the landing of a re-home whose body has a client, and at an input slot that meets a
/// player who lives here. The gateway believes it only from the shard that its route names, and a second word changes
/// nothing there.
///
/// ★ IT GOES BEHIND EACH OTHER WORD OF THE TICK (F8-15e, a review's finding; [`OutboundBox::push_behind`]): in the tick in
/// which a player arrives, the fold judges what is in the player's range, and this shard states it to the windows of the
/// player's gateway. So the gateway has heard all of that when it hears this word, and the new picture is whole.
///
/// **Example.** Another player of the gateway stands far out in the galaxy, so the galaxy's picture is open there, with
/// no System 7 in it. A pilot flies out of System 7. The gateway hears "System 7 is in range", "System 7 stands here" and
/// then "the pilot is here", and the pilot's picture goes over to the galaxy's with System 7 in it. Before, the word of
/// the pilot came first, and where the three came in two ticks, the star system went out for one.
pub(crate) fn say_the_player_is_here(
    session: SessionId,
    dot: &Dot,
    config: &StubConfig,
    realm_fence: Fence,
    outbox: &mut OutboundBox,
) {
    let word = ShardToGateway::SubscriptionReady {
        session,
        entity: dot.entity,
        frame: config.frame,
        realm_fence,
    };
    let bytes = postcard::to_allocvec(&word).expect("closed wire enums serialize infallibly");
    outbox.push_behind(dot.gateway, MsgClass::Control, crate::io::bytes(bytes));
}

/// The last system of a shard's tick: the words that go behind the other ones ([`OutboundBox::push_behind`]).
pub(crate) fn close_the_tick(mut outbox: ResMut<OutboundBox>) {
    outbox.close_the_tick();
}

/// ★ F8-11, THE WORD OF A SESSION NAMES ITS ACCOUNT (ruling PH80; the step 1 plan's §3.110 part B (f); D-PHYS-1
/// (zzzzzz)): whether the copy of `session` here carries another account than the word's `account`. A session id names
/// one login, so such a copy is the player of an earlier life of the gateway, whose new life gave the id again (by
/// chance after F8-4, or by a defect). Each such word is counted (`session_words_other_account`) and answers nothing.
/// Where its `fence` is not older than the copy's session fence, it ends that copy as a log-out ends it
/// ([`leaves_with_its_login`]). Where the word is older (a late word of the earlier life), nothing else changes. One lookup;
/// no walk.
///
/// **Example.** A gateway's computer starts again under its number, and by chance the first login of its new life gets
/// the session id of a player of its earlier life, whose body stands on the planet's shard. The new account's attach
/// ends that body as a log-out ends it, and the gateway's next attach makes the new account's own player.
fn ends_another_accounts_copy(
    dots: &mut Dots,
    session: SessionId,
    account: AccountId,
    fence: Fence,
    now: u64,
    stats: &mut StubStats,
) -> bool {
    let Some(dot) = dots.0.get(&session).filter(|dot| dot.account != account) else {
        return false;
    };
    stats.session_words_other_account += 1;
    if !fence.is_stale_against(dot.session_fence) {
        // An input slot that leaves at once tells its gateway nothing: its session is another account's now.
        let _ = leaves_with_its_login(dots, session, now);
    }
    true
}

/// ★ THE COPY OF `session` LEAVES WITH ITS LOGIN: A COPY THAT ASKED FOR A RECORD LEAVES WHEN THAT RECORD IS GIVEN BACK (F8-16c,
/// rule B-16; ruling PH83; the step 1 plan's §3.125; D-PHYS-1 (dddddddddddddd); FOUND by the sweep of random faults). Whether it
/// left at once. The caller found the copy.
/// - A granted copy departs, once: it stays held until the directory confirms its revoke (authority is released AT the
///   directory, mirroring the grant). No input applies to it. The revoke is asked from the index of the copies that wait at the
///   next tick, then at the retry interval (F7-9), and the head with no record removes it (F6-2).
/// - A login before its grant departs too. Its ask is on its way, so the directory makes the record, and somebody has to give it
///   back. The copy goes on asking at the retry interval, because an ask can be lost; the first answer tells it the record's fence
///   ([`ended_login_hears`]), and the revoke at that fence goes at the next tick.
/// - An input slot before its adopt goes at once: its record belongs to the hand-over, and the orchestrator ends that one (F6-2).
///
/// A copy before its grant or its adopt never emitted, so nobody hears that a figure left.
///
/// **Example.** A player logs in to the home planet and closes the window at once. The planet's computer keeps the player's name for
/// one round trip and gives the record back. Before, it forgot the player at the log-out, and the directory named the planet's
/// computer as the player's for good; behind a broken cable the player was then marked as lost.
fn leaves_with_its_login(dots: &mut Dots, session: SessionId, now: u64) -> bool {
    let Dots(book, indexes) = dots;
    let dot = book
        .get_mut(&session)
        .expect("the caller found the copy of this session");
    if dot.adopting & !dot.granted {
        book.remove(&session);
        return true;
    }
    if !dot.departing {
        dot.departing = true;
        if dot.granted {
            indexes.waiting.join(session, now);
        }
    }
    false
}

/// ★ A LOGIN THAT ENDED HEARS ITS RECORD (F8-16c, rule B-16): the directory's head of the player `entity` names a holder. Whether
/// the copy of the player here is one of a login that ended before its grant ([`Dot::ended_before_its_grant`]).
/// - Where the record names this shard (`node`), it is the login's own. The copy keeps its fence and asks for the revoke at the next
///   tick. A later head with another fence corrects it.
/// - Where it names another computer, nothing here is to be given back, and the copy goes.
///
/// The record is the player's own, so this reads no lease of the realm: a login that ended in a pause hears it too.
///
/// **Example.** The orchestrator stands on another continent, and its answer to a login takes a second and a half. The player
/// closed the window long before. The answer says the record's fence, and the planet's computer gives the record back at it.
pub(crate) fn ended_login_hears(
    entity: EntityId,
    record: &OwnerRecord,
    node: NodeId,
    now: u64,
    dots: &mut Dots,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> bool {
    let Dots(book, indexes) = dots;
    let Some(session) = book
        .copies_of(entity)
        .find(|(_, dot)| dot.ended_before_its_grant())
        .map(|(session, _)| session)
    else {
        return false;
    };
    if record.authority == AuthorityRef::Shard(node) {
        let dot = book.get_mut(&session).expect("this copy was just found");
        if dot.entity_fence != record.fence {
            dot.entity_fence = record.fence;
            indexes.waiting.join(session, now);
            stats.ended_logins_heard += 1;
        }
    } else {
        let dot = book.remove(&session).expect("this copy was just found");
        push_session_reply(
            outbox,
            dot.gateway,
            &ShardToGateway::SessionDetached { session },
        );
    }
    true
}

/// ADOPT a transfer-destination input slot — the body of `GatewayToShard::OpenInputSlot`, extracted so
/// the lease-affirm drain replays a buffered slot through the IDENTICAL path (one adopt rule, two
/// callers — Stage B2). Mints the adopt-Ghost dot, gates staleness, arms input from the owning
/// gateway, seeds the resume watermark.
///
/// ★ ONE PLAYER HAS ONE BODY (F4, ruling PH50; the step 1 plan's §3.77 item 6). A re-home can land the player here before
/// its slot comes, because the two come from two senders. Then the slot makes no body:
/// - THE JOIN: the body with no client takes the slot's session, gateway, account, fence and the number of the last stick
///   (`input_slots_joined`). One lookup finds it ([`clientless_key`]).
/// - A player who lives here already is named to the gateway ([`say_the_player_is_here`]): that gateway has moved the
///   route to this shard, and it waits for this word before it shows this shard's picture.
///
/// **Example.** The galaxy's shard dies, and a player comes back to System 7's new shard. One tick later the slot says that
/// the sticks after number 64 come from this gateway. The body takes the player's session, the shard answers that the
/// player is here, and stick 65 moves the player.
#[allow(clippy::too_many_arguments)]
fn adopt_input_slot(
    session: SessionId,
    slot: InputSlot,
    realm_fence: Fence,
    config: &StubConfig,
    clock: &ClockSample,
    dots: &mut Dots,
    registration: &mut GhostColliderRegistration,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let InputSlot {
        fence,
        account,
        resume_from_seq,
        subject,
        from,
    } = slot;
    // Extract the SUBJECT EntityId to ADOPT. A non-Entity subject (e.g. a Realm-subject
    // saga, which the FSM proptests drive through CommitAuthority) is a COUNTED no-op —
    // never an extraction panic: the dest only adopts an Entity transfer.
    let Some(subject_entity) = subject.transfer_subject_entity() else {
        stats.input_slots_malformed += 1;
        tracing::warn!(
            ?subject,
            "OpenInputSlot carried a non-Entity subject — no adopt (counted no-op)"
        );
        return;
    };
    // ★ F8-11 PART B (ruling PH80; the step 1 plan's §3.110 part B (f) and (h)): a copy of the session with another
    // account is an earlier life's. The slot ends it as a log-out ends it, and arms nothing and says nothing; the new
    // player's hand-over then finds no copy here, and its run of "no copy" answers brings it to the live owner of the
    // realm of its flushed place, where the gateway sends its slot again (F4). Checked before THE JOIN, so that the
    // join never puts a body over the earlier life's copy.
    if ends_another_accounts_copy(dots, session, account, fence, clock.local_tick.0, stats) {
        return;
    }
    // ★ THE JOIN (F4; see the doc above).
    let clientless = clientless_key(subject_entity);
    let lands_first = dots
        .0
        .get(&clientless)
        .is_some_and(|d| !d.has_client(config.orchestrator));
    if lands_first {
        let mut dot = dots.0.remove(&clientless).expect("just found");
        dot.account = account;
        dot.gateway = from;
        dot.session_fence = fence;
        dot.last_applied_seq = Some(resume_from_seq);
        dots.0.insert(session, dot);
        // The sweep finds the body of a kept copy by the body's key (`ghost::feed_source_ghosts`), so the rows follow
        // it: ★ each entry of the thing (F7-5; two re-homes can flip one body before its slot comes). A body that came
        // back to its own shard after a restart has no such row.
        for copy in registration.of_mut(subject_entity) {
            copy.session = session;
        }
        stats.input_slots_joined += 1;
    }
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the book's own insert keeps its index by the thing. It
    // makes the slot only where the session holds no copy, as the entry did.
    if !dots.0.contains_key(&session) {
        let slot = Dot {
            last_stick: None,
            walk_stick: None,
            stick_at: vd_core::TickId(0),
            stick_said: UniverseTick(0),
            session_ask_at: vd_core::TickId(0),
            // ★ NO THING BEFORE ITS BYTES (PH32 item 1, PH33; the step 1 plan's §3.33 item 2): the slot holds no state until
            // the crossing lands the thing from its own bytes; the promote waits for the crossing, and the law steps no thing
            // with no state.
            walker: None,
            entity: subject_entity, // 1c.8 ADOPT: the transferred subject id, not a fresh mint
            account,
            session_fence: fence,
            gateway: from,
            granted: false,
            input_active: false,
            adopting: true,
            // THE frozen ghost mirror, born Ghost (NOT Frozen) so the later promote is a legal
            // Promote (Ghost→Owned); `source_fence: GENESIS` is strictly stale vs the CAS
            // fence, so the `on_saga_promote` Promote succeeds (1d.5b.3b — relocated out of
            // `apply_crossing`, which now only STORES the crossed pose).
            authority: Authority::Ghost {
                source_fence: Fence::GENESIS,
                since_tick: clock.local_tick,
            },
            departing: false,
            entity_fence: Fence::GENESIS, // the adopt HeadRead fills the real CAS fence
            pose: StampedPose::at_rest(config.frame, DVec3::ZERO, clock.universe_tick),
            yaw: 0.0,
            pitch: 0.0,
            up: DVec3::Y,
            last_applied_seq: None,
            // Seed to the spawn offset (origin): tick-1's swept segment is degenerate.
            look_extent_m: vd_core::look::OCCUPANT_FIGURE_EXTENT_M,
            prev_offset: LatticePos::ORIGIN,
            prev_at: clock.universe_tick,
            // ★ The slot keeps an input before the bytes here (rider (x)).
            before_bytes: None,
            // ★ F7-4: an input slot waits for its promote, which sets it.
            placed_by: None,
        };
        dots.0.insert(session, slot);
    }
    let dot = dots
        .0
        .get_mut(&session)
        .expect("this slot made the copy, or the session held one");
    // STALE-GATEWAY-DROP (the binding day-one rule, `wire::session_flow`): a slot whose
    // fence is BELOW the dot's session fence is a replay or a partitioned old gateway —
    // drop it, never re-arm input (1d adds departing/revoking states this guards). A
    // fresh mint set `session_fence := fence`, so it is never stale against itself.
    if fence.is_stale_against(dot.session_fence) {
        stats.input_slots_stale += 1;
        return;
    }
    // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 items 3 (a), 8a (iii) and 8a (iv)): a slot that waits for its grant
    // joins the index of the copies that wait (asked at the next tick, then at the retry interval), and a new adopt of a
    // copy ends its life as a tombstone. Example: a late slot of a player that went elsewhere asks for its head at the
    // retry interval, and its tombstone's life starts at the head's answer.
    if dot.waits_for_directory() {
        dots.1.waiting.join(session, clock.local_tick.0);
    }
    dots.1.tombs.end(session);
    // SECURITY / HR1: only arm input from the gateway that owns the session — a shard must
    // never apply input for a session it was not legitimately routed. ★ CORRECTED by F8-16a (rule 18): the slot opens
    // where the player comes ([`Dot::opens_its_slot`]), also on a copy of an earlier stay. Before, only a copy that was
    // never granted opened one, so a player who came back lost each look until the promote. It seeds the number that
    // the player's record holds: the inputs behind it act in order, and one that the record holds is refused.
    if dot.gateway == from && dot.opens_its_slot(resume_from_seq) {
        // OBSERVABILITY: record the gateway-EMITTED resume watermark (unmutated) so the
        // cross-cut conservation gate can assert it equals the client's CUT_MARKER seq
        // (D-28). Distinct from `dot.last_applied_seq`, which advances as the drained
        // batch applies — this latch holds the AS-RECEIVED value.
        stats.last_input_slot_resume = Some(resume_from_seq);
        dot.session_fence = fence; // a word of an older fence was refused above
    }
    // ★ THE PLAYER LIVES HERE ALREADY (F4): its gateway moved the route here and waits for the word.
    if dot.authority.simulates() & (dot.gateway == from) {
        say_the_player_is_here(session, dot, config, realm_fence, outbox);
    }
}

/// Drain every input slot buffered while the realm lease was absent, through the IDENTICAL adopt
/// path (Stage B2). Called at the lease-affirm None→Some flip; the adopt HeadRead pump then flips
/// each dot's grant, and `PendingCrossings` drains at that flip — completing a crossing that the
/// dropped-slot posture stranded permanently (rehome_one_mechanism §4v fact 3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_pending_input_slots(
    pending_slots: &mut PendingInputSlots,
    realm_fence: Fence,
    config: &StubConfig,
    clock: &ClockSample,
    dots: &mut Dots,
    registration: &mut GhostColliderRegistration,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    for (session, slot) in std::mem::take(&mut pending_slots.0) {
        stats.input_slots_drained += 1;
        tracing::info!(
            ?session,
            subject = ?slot.subject,
            "draining a buffered OpenInputSlot — the realm lease just landed"
        );
        adopt_input_slot(
            session,
            slot,
            realm_fence,
            config,
            clock,
            dots,
            registration,
            stats,
            outbox,
        );
    }
}

pub(crate) fn push_session_reply(outbox: &mut OutboundBox, to: NodeId, reply: &ShardToGateway) {
    let bytes = postcard::to_allocvec(reply).expect("closed wire enums serialize infallibly");
    outbox.0.push((
        to,
        MsgClass::Control,
        crate::io::bytes(bytes),
        Durability::Ephemeral,
    ));
}

/// THE REMOVE MESSAGE's shard emit (proto_minor 14, D-4(a)): this shard PERMANENTLY stopped
/// emitting `entity`, so every gateway still holding a subscribed session here is told once, on the
/// reliable Control lane, stamped with this realm's fence (the gateway refuses a demoted old
/// owner's stale removal per subscriber) and this shard's universe tick (the client's resurrect
/// guard against a straggler datagram). The fan is the REMAINING dots' gateways — after the
/// removal, exactly the bystanders whose clients hold the departed figure's track. A shard whose
/// last dot just left has nobody left to tell, and the sub teardown that follows is the client's
/// realm-scene exit anyway. Called ONLY from a stop-emitting site: the HOLD's END (some ticks behind the
/// SpawnV2 take-over proof (F8-16a), or the hold-TTL expiry — slice F's vanish moment, while the retained dot
/// lives on silently as the return target), the band-exit ghost despawn (idempotent on clients
/// that already evicted at the hold's end), and a detach completing at the directory. Never from the
/// demote itself — the retained ghost emits through the whole hold window.
pub(crate) fn push_entity_removed(
    dots: &Dots,
    realm_fence: Fence,
    entity: EntityId,
    at: UniverseTick,
    outbox: &mut OutboundBox,
) {
    let mut gateways: Vec<NodeId> = dots.0.values().map(|d| d.gateway).collect();
    gateways.sort_unstable();
    gateways.dedup();
    for gateway in gateways {
        // RETAINED, not Ephemeral (review-caught): this is a PRODUCER-LESS reliable one-shot —
        // neither emit site re-fires (a redelivered Despawn finds the dot gone; a redelivered
        // directory head finds nobody departing) — so a shard crash between the emit and the
        // send would otherwise lose the removal FOREVER, and a lost removal is a permanent
        // frozen figure on every bystander's screen. The same argument that puts
        // `GhostFlow::Despawn` on the durable outbox (io/mod.rs `Durability`) puts this there.
        let bytes = postcard::to_allocvec(&ShardToGateway::EntityRemoved {
            realm_fence,
            entity,
            at,
        })
        .expect("closed wire enums serialize infallibly");
        outbox.0.push((
            gateway,
            MsgClass::Control,
            crate::io::bytes(bytes),
            Durability::Retained,
        ));
    }
}

/// A `SessionAttached` reply plus the gateway it routes to (the login grant-flip's egress).
pub(crate) struct AttachEgress {
    pub(crate) gateway: NodeId,
    pub(crate) reply: ShardToGateway,
}

/// The outcome of a grant-flip — three mutually-exclusive caller obligations (1d.1/1d.2c).
pub(crate) enum GrantFlip {
    /// A LOGIN attach flipped: push the `SessionAttached` egress.
    LoggedIn(AttachEgress),
    /// A transfer-dest ADOPT flipped (R2 — no re-home): the dot becomes granted + STAYS a Ghost
    /// (`simulates()==false`, emits no client frames). 1d.5b.3b: the dest read-sub is NO LONGER
    /// announced here — `SubscriptionReady` RELOCATED to `on_saga_promote` (announced only when the
    /// dest genuinely promotes Ghost→Owned), so until promote the client's render authority stays on
    /// the SOURCE sub. The caller only drains the flipped session's buffered crossing (if any); the
    /// `session` is carried so the drain needs no second lookup.
    Adopted { session: SessionId },
    /// No ungranted dot matched (a duplicate grant head): idempotent no-op.
    NoOp,
}

/// Flip the matching provisional dot to `granted` at the recorded fence. Monomorphic (the loop +
/// the login/adopt branching live here) so the reply arm stays a branchless dispatch (HR5).
///
/// - login (`!adopting`): granted := true, Promote Ghost→Owned (now `simulates()`) → `LoggedIn`
///   (push SessionAttached).
/// - adopt (`adopting`): granted := true, adopting cleared, the dot STAYS Ghost (NO Promote here —
///   the saga `Promote` flips it in `on_saga_promote`, 1d.5b.3b; `apply_crossing` only STORES the
///   pose), NO SessionAttached (R2 — the source owns the client) → `Adopted` (the caller drains the crossing).
///
/// Guarded by `!dot.granted` so a duplicate grant head is idempotent (`NoOp`, no second flip).
pub(crate) fn flip_grant(
    dots: &mut crate::stub::CopyBook,
    entity: EntityId,
    fence: Fence,
    config: &StubConfig,
    realm_fence: Fence,
) -> GrantFlip {
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index,
    // in the order of their sessions; the first one that is not granted, as the pass over the book found it.
    let Some(session) = dots
        .copies_of(entity)
        .find(|(_, dot)| dot_grant_target(dot, entity))
        .map(|(session, _)| session)
    else {
        return GrantFlip::NoOp;
    };
    let dot = dots
        .get_mut(&session)
        .expect("the index just named this copy");
    dot.granted = true;
    dot.entity_fence = fence; // the recorded authority fence (== the CAS new_fence)
    if dot.adopting {
        // Transfer-dest adopt: held but not rendered, no re-home (1c.8). Clear the adopt marker
        // so the dot becomes a normal granted holder (the dest dot). The dot STAYS Ghost
        // (`simulates()==false`) — it emits no client frames yet. 1d.5b.3b: the dest read-sub is
        // NOT announced here — `SubscriptionReady` moved to `on_saga_promote` (announced only at
        // the genuine Ghost→Owned promote), so the client stays on the SOURCE sub until then and
        // the demote-before-promote ordering is strict. The caller only drains the crossing.
        dot.adopting = false;
        return GrantFlip::Adopted { session };
    }
    // Login Promote: Ghost{GENESIS} → Owned at the recorded grant fence (strictly > GENESIS,
    // so infallible) — the IDENTICAL Ghost→Owned machinery the transfer-dest uses (kind-generic).
    dot.authority = dot
        .authority
        .apply(AuthorityCmd::Promote { new_fence: fence })
        .expect("login Ghost{GENESIS} promotes at the recorded grant fence (strictly > GENESIS)");
    GrantFlip::LoggedIn(AttachEgress {
        gateway: dot.gateway,
        reply: ShardToGateway::SessionAttached {
            session,
            entity,
            frame: config.frame,
            realm_fence,
        },
    })
}

/// Whether a dot is the (single) ungranted holder of `entity` awaiting its grant flip.
/// Monomorphic predicate (the `&&` short-circuit is covered once here, not in the loop body).
#[must_use]
fn dot_grant_target(dot: &Dot, entity: EntityId) -> bool {
    (dot.entity == entity) & !dot.granted
}
