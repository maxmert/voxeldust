//! ★ F4's GATES AT ONE SHARD (ruling PH50; the step 1 plan's §3.77 items 6, 7 and 10; every gate and its prediction was
//! written before its run): one player has one body, and the gateway hears where the player is, in each order of the
//! re-home and the input slot. Each tolerance is exact: bit for bit, or a count. The rigs are G-SEAM's: the home planet's
//! field, its told turn, its level and its plain ground, at the game's step (0.02 s).
//!
//! Example: a player walks on the home planet's floor and crosses, and the shard that should take it dies. The
//! orchestrator gives the player to this shard (the re-home and the directory's head), and the gateway sends the player's
//! input slot. The two come from two senders, so they come in any order.

use super::seam::{
    N, T0, home_rig, log_in, moved_to_n, on_the_floor, records_of, same_walker, stick_at, tick_at,
    walker_on,
};
use super::*;

use crate::stub::pause::RealmPause;

/// The node that held the player before the hand-over whose destination died.
const OLD_OWNER: NodeId = NodeId(99);
/// The directory's fence of the re-home: the player's grant at 1, the crossing's commit at 2, the re-home's at 3.
const RE_HOMED: Fence = Fence(3);
/// The tick when the re-home lands.
const LANDS: u64 = N + 4;
/// The number of the last stick that the gateway forwarded before the input slot.
const LAST_STICK: u64 = 64;

/// The player's record as its source shipped it at the tick `N`: the pose and the bytes of a walk on the home planet's
/// floor.
type Record = (StampedPose, Vec<u8>);

/// See [`Record`].
fn shipped() -> Record {
    let source = walker_on(&moved_to_n(on_the_floor(), [1.0, 0.0, 0.0]));
    (source.pose, records_of(&source.walker()).blob(SUBJECT))
}

/// The record of the same player standing on the floor at the tick `at`.
fn standing_at(at: u64) -> Record {
    let pose = StampedPose::at_rest(config().frame, on_the_floor(), UniverseTick(at));
    (pose, records_of(&login()).blob(SUBJECT))
}

/// The re-home of `entity` from `source`, as the orchestrator sends it at its commit: the command, then the directory's
/// head, which names this shard.
fn re_homed(entity: EntityId, source: NodeId, record: &Record) -> Vec<Inbound> {
    let (pose, state) = record.clone();
    let key = DirectoryKey::Entity(entity);
    let re_home = InterShardFlow::ReHome(ReHomeCmd {
        transfer: TransferId(7),
        universe_epoch: vd_core::EpochId(1),
        subject: key,
        new_fence: RE_HOMED,
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseAndState { pose, state },
        source,
    });
    vec![
        wire_msg(ORCH, MsgClass::Saga, &re_home),
        head(key, SHARD, RE_HOMED),
    ]
}

/// The player's input slot from its gateway, with the number of the last stick that the gateway forwarded.
fn slot_of(entity: EntityId) -> Inbound {
    let key = DirectoryKey::Entity(entity);
    open_input_slot_subj(SESSION, GATEWAY, LAST_STICK, Fence(1), key)
}

/// The sticks that follow the slot: a copy of the last one (it was read elsewhere already), then a new one, backward.
fn sticks() -> Vec<Inbound> {
    [LAST_STICK, LAST_STICK + 1]
        .map(|seq| input_msg(seq, Fence(1), [-1.0, 0.0, 0.0], [0.0, 0.0]))
        .to_vec()
}

/// The word "the player `entity` is here", as the gateway must hear it.
fn here(entity: EntityId) -> ShardToGateway {
    ShardToGateway::SubscriptionReady {
        session: SESSION,
        entity,
        frame: config().frame,
        realm_fence: Fence(1),
    }
}

/// What one order of the messages leaves at the shard.
#[derive(Debug, PartialEq)]
struct Left {
    /// How many bodies the player has.
    bodies: usize,
    /// The body under the session's key: its gateway, its account, the session's fence, its authority, its recorded fence
    /// and the number of its last stick.
    held: Option<(NodeId, AccountId, Fence, Authority, Fence, Option<u64>)>,
    /// The ghost book's row of the player: the node of the retained copy, and the key of the body that it mirrors.
    copy: Option<(NodeId, SessionId)>,
    /// What the shard said to the gateway, for each tick of the order.
    said: Vec<Vec<ShardToGateway>>,
    /// The sticks from [`LAST_STICK`] on: the numbers applied, and each refused one with its reason.
    sticks: (Vec<u64>, Vec<(Option<u64>, DiscardReason)>),
    /// How many slots took a body with no client.
    joined: u64,
}

/// Reads what is left of `entity` at `rig`, where `said` came out of the ticks of the order.
fn left_at(rig: &Rig, entity: EntityId, said: Vec<Vec<ShardToGateway>>) -> Left {
    let dots = rig.world.resource::<Dots>();
    let log = rig.world.resource::<InputLog>();
    Left {
        bodies: dots.0.values().filter(|d| d.entity == entity).count(),
        held: dots.0.get(&SESSION).map(|d| {
            (
                d.gateway,
                d.account,
                d.session_fence,
                d.authority,
                d.entity_fence,
                d.last_applied_seq,
            )
        }),
        copy: rig
            .world
            .resource::<GhostColliderRegistration>()
            .of(entity)
            .next()
            .map(|n| (n.source, n.session)),
        said,
        sticks: (
            log.applied()
                .into_iter()
                .map(|(_, seq)| seq)
                .filter(|seq| *seq >= LAST_STICK)
                .collect(),
            log.discarded()
                .into_iter()
                .map(|(_, seq, reason)| (seq, reason))
                .collect(),
        ),
        joined: rig.world.resource::<StubStats>().input_slots_joined,
    }
}

/// Plays `order` on `rig`: each entry is one tick, from the tick `from` on. Returns what is left of `entity`.
fn played(rig: &mut Rig, entity: EntityId, from: u64, order: Vec<Vec<Inbound>>) -> Left {
    let said = order
        .into_iter()
        .zip(from..)
        .map(|(inbound, t)| gw_replies(&tick_at(rig, t, inbound)))
        .collect();
    left_at(rig, entity, said)
}

/// (i) THE LANDING, THEN THE SLOT, at a shard of `kind` that held nothing of the player. `source` is the node that the
/// re-home names as the owner before the hand-over.
fn landing_then_slot(kind: NodeKind, source: NodeId, record: &Record) -> (Left, Rig) {
    let mut rig = home_rig(kind);
    let slot_and_sticks = [vec![slot_of(SUBJECT)], sticks()].concat();
    let order = vec![re_homed(SUBJECT, source, record), slot_and_sticks];
    let left = played(&mut rig, SUBJECT, LANDS, order);
    (left, rig)
}

/// (ii) THE SLOT, ITS GRANT, THEN THE LANDING, at a shard of `kind` that held nothing of the player.
fn slot_then_landing(kind: NodeKind, record: &Record) -> (Left, Rig) {
    let mut rig = home_rig(kind);
    let order = vec![
        vec![slot_of(SUBJECT)],
        vec![adopted_head(RE_HOMED)],
        re_homed(SUBJECT, OLD_OWNER, record),
        sticks(),
    ];
    let left = played(&mut rig, SUBJECT, LANDS - 2, order);
    (left, rig)
}

/// (iii) THE KEPT BODY FLIPS, THEN THE SLOT, at a shard of `kind` that the player left: the shard is the source of the
/// hand-over whose destination died, so it keeps the player's retained copy. Returns the player's entity too.
fn kept_body_then_slot(kind: NodeKind) -> (Left, EntityId) {
    let mut rig = home_rig(kind);
    log_in(&mut rig, on_the_floor());
    for t in T0..=N {
        let _ = tick_at(&mut rig, t, vec![stick_at(t, [1.0, 0.0, 0.0])]);
    }
    let walker = walker_on(&rig);
    let entity = walker.entity;
    let record = (walker.pose, records_of(&walker.walker()).blob(entity));
    let _ = tick_at(&mut rig, N + 1, vec![demote_msg(entity, Fence(2))]);
    let slot_and_sticks = [vec![slot_of(entity)], sticks()].concat();
    let order = vec![re_homed(entity, SHARD, &record), slot_and_sticks];
    (played(&mut rig, entity, LANDS, order), entity)
}

/// ★ G-ONE-BODY (§3.77 item 10). A re-home lands a player at a shard, and the player's input slot comes before it or after
/// it: (i) the landing, then the slot; (ii) the slot, its grant, then the landing; (iii) the kept body flips, then the
/// slot. Required in each order: one body, under the session's key, with the gateway, the account, the session's fence,
/// the re-home's fence and the number of the last stick; the ghost book names that body; the stick that follows works, and
/// a copy of the last stick is refused where the slot gave its number. In (i) and (ii) the body's place, speed, facing and
/// records are equal, bit for bit. The word "the player is here" is said once in (i), by the slot, once in (ii), by the
/// landing, and twice in (iii). On a star system's shard and on a planet's shard (HR4), with equal results.
///
/// Predicted on today's code: FAILED. (i) has two bodies, and the stick reaches the empty one; no order says the word.
#[test]
fn g_one_body_a_player_has_one_body_in_each_order_of_the_re_home_and_the_slot() {
    let record = shipped();
    let runs = [system_kind(), planet_kind()].map(|kind| {
        let (first, landed_first) = landing_then_slot(kind, OLD_OWNER, &record);
        let (second, slot_first) = slot_then_landing(kind, &record);
        let (third, entity) = kept_body_then_slot(kind);
        // The body of a re-homed player after the stick that follows its slot.
        let body = || {
            Some((
                GATEWAY,
                AccountId(5),
                Fence(1),
                Authority::Owned { fence: RE_HOMED },
                RE_HOMED,
                Some(LAST_STICK + 1),
            ))
        };
        let a_copy_refused = || {
            (
                vec![LAST_STICK + 1],
                vec![(Some(LAST_STICK), DiscardReason::DuplicateSeq)],
            )
        };
        assert_eq!(
            [&first, &second, &third],
            [
                &Left {
                    bodies: 1,
                    held: body(),
                    copy: Some((OLD_OWNER, SESSION)),
                    said: vec![vec![], vec![here(SUBJECT)]],
                    sticks: a_copy_refused(),
                    joined: 1,
                },
                &Left {
                    bodies: 1,
                    held: body(),
                    copy: Some((OLD_OWNER, SESSION)),
                    said: vec![vec![], vec![], vec![here(SUBJECT)], vec![]],
                    sticks: a_copy_refused(),
                    joined: 0,
                },
                &Left {
                    bodies: 1,
                    held: body(),
                    copy: None,
                    said: vec![vec![here(entity)], vec![here(entity)]],
                    sticks: (vec![LAST_STICK, LAST_STICK + 1], vec![]),
                    joined: 0,
                },
            ],
            "{kind:?}: (i) the landing, then the slot; (ii) the slot, its grant, then the landing; (iii) the kept body"
        );
        let label = format!("{kind:?}: the landing first against the slot first");
        let (a, b) = (walker_on(&landed_first), walker_on(&slot_first));
        same_walker(&a, &b, &label);
        assert_eq!(a.walker(), b.walker(), "{label}: the records");
        a
    });
    let label = "G-IDENTICAL: a star system's shard against a planet's shard";
    same_walker(&runs[0], &runs[1], label);
    assert_eq!(runs[0].walker(), runs[1].walker(), "{label}: the records");
}

/// ★ THE JOIN WITH NO COPY (★ ADDED after the shard's build; the step 1 plan's §3.78; written before its own run): order (i) at
/// the shard that the player left, after that shard started again and lost its bodies. The re-home names this very shard as the
/// source, so the ghost book has no row of a copy. Required: the slot joins the landed body as in (i), and the ghost book
/// still has no row. On a star system's shard and on a planet's shard (HR4).
///
/// **Example.** A player flies out of System 7. System 7's shard starts again, and the galaxy's shard dies. The player is
/// back in System 7, and its stick moves it.
///
/// Predicted: PASS, because the join reads the ghost book's row only where one is.
#[test]
fn the_slot_joins_a_player_that_is_back_at_its_own_restarted_shard() {
    let record = shipped();
    for kind in [system_kind(), planet_kind()] {
        let (left, _) = landing_then_slot(kind, SHARD, &record);
        assert_eq!(
            left,
            Left {
                bodies: 1,
                held: Some((
                    GATEWAY,
                    AccountId(5),
                    Fence(1),
                    Authority::Owned { fence: RE_HOMED },
                    RE_HOMED,
                    Some(LAST_STICK + 1),
                )),
                copy: None,
                said: vec![vec![], vec![here(SUBJECT)]],
                sticks: (
                    vec![LAST_STICK + 1],
                    vec![(Some(LAST_STICK), DiscardReason::DuplicateSeq)],
                ),
                joined: 1,
            },
            "{kind:?}"
        );
    }
}

/// The promote of the player at `fence`, as the orchestrator sends it for `transfer`.
fn promote_at(transfer: TransferId, fence: Fence) -> Inbound {
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer,
        subject: DirectoryKey::Entity(SUBJECT),
        new_fence: fence,
        step_id: PROMOTE_STEP,
        source: OLD_OWNER,
    });
    wire_msg(ORCH, MsgClass::Saga, &promote)
}

/// A hand-over that brings the player to `rig` by the real messages, one for each tick from `from` on: the crossing at
/// `fence`, the input slot, the directory's head, the promote. Returns what is left of the player.
fn crosses_in(
    rig: &mut Rig,
    transfer: TransferId,
    fence: Fence,
    from: u64,
    record: &Record,
) -> Left {
    let (pose, state) = record.clone();
    let order = vec![
        vec![crossing_msg_with(transfer, fence, pose, state)],
        vec![slot_of(SUBJECT)],
        vec![adopted_head(fence)],
        vec![promote_at(transfer, fence)],
    ];
    played(rig, SUBJECT, from, order)
}

/// The realm of `rig` pauses with the body that it owns (its lease lapses in a hole of its words), and its head names this
/// shard again at the tick `N`. No lease lapses after that.
fn its_realm_pauses_and_goes_on(rig: &mut Rig) {
    let lapses_after = |rig: &mut Rig, ticks: u64| {
        let mut timers = rig.world.resource_mut::<StubConfig>();
        timers.realm_recheck_interval = 2;
        timers.self_fence_grace_ticks = ticks;
    };
    lapses_after(rig, 5);
    let _ = tick_at(rig, N - 5, vec![]);
    assert!(
        rig.world.resource::<RealmPause>().is_paused(),
        "the realm pauses"
    );
    lapses_after(rig, 0);
    let own = head(DirectoryKey::Realm(config().realm), SHARD, Fence(1));
    let _ = tick_at(rig, N, vec![own]);
    assert_eq!(
        (
            rig.world.resource::<RealmPause>().is_paused(),
            walker_on(rig).authority
        ),
        (false, Authority::Paused { fence: Fence(2) }),
        "the realm goes on, and the body waits for its own head"
    );
}

/// ★ G-OLDER-BODY (★ ADDED after G-FORMER-HOLDER's red run stopped the galaxy's shard; the step 1 plan's §3.78; written
/// before its own run). A shard owns a body of the player at fence 2, and the directory gives the player to this shard
/// again at fence 4. Required: the promote makes that body the owner at fence 4, at the arriving place, with the arriving
/// records; one body; and it equals, bit for bit, the body of a shard that held nothing (the control). On a star system's
/// shard and on a planet's shard (HR4). ★ ADDED after the review (written before its run; predicted: PASS, by part 2b's guard
/// `Authority::step_is_late`): a late promote at fence 2 after it, with its row gone, leaves the body owned at fence 4 and is
/// counted as late.
///
/// ★ CORRECTED by F8-16a (the step 1 plan's §3.124 item 4): the landing stops the older body, so the shard does not say
/// "the player is here" at the slot, two ticks before the promote; and ★ ADDED: a third rig, whose older body is PAUSED
/// when the thing arrives anew (the realm's lease lapsed; its head comes one tick before the crossing, and the player's
/// own head between the slot and the promote). Required of it: the same as of the other two. Before the cure it FAILED as
/// predicted: the player's own head made the paused body the owner at fence 4, so the promote was late, and the gateway
/// never heard that the player is here.
///
/// **Example.** The galaxy's shard is cut off from the orchestrator when a player arrives, so the orchestrator takes it as
/// dead and gives the player back to System 7 at fence 3. Then the link is good again, the held promote at fence 2 comes,
/// and the galaxy owns an older body of the player. Later the player flies into the galaxy again, at fence 4.
///
/// Predicted on today's code: FAILED, the promote at fence 4 stops the shard (a panic in `promote_apply`).
#[test]
fn g_older_body_a_promote_at_a_newer_fence_takes_the_body_that_the_shard_owns() {
    let record = shipped();
    for kind in [system_kind(), planet_kind()] {
        let [mut older, mut paused] = [home_rig(kind), home_rig(kind)];
        let [first, _] = [&mut older, &mut paused].map(|rig| {
            let stood = standing_at(T0 + 9);
            crosses_in(rig, TransferId(7), Fence(2), T0 + 10, &stood)
        });
        its_realm_pauses_and_goes_on(&mut paused);
        let [second, third] = [&mut older, &mut paused]
            .map(|rig| crosses_in(rig, TransferId(8), Fence(4), N + 1, &record));
        let mut empty = home_rig(kind);
        let control = crosses_in(&mut empty, TransferId(8), Fence(4), N + 1, &record);
        // A body that the shard owns at `fence`. The shard says the player's word at the promote alone.
        let owned_at = |fence: Fence| Left {
            bodies: 1,
            held: Some((
                GATEWAY,
                AccountId(5),
                Fence(1),
                Authority::Owned { fence },
                fence,
                Some(LAST_STICK),
            )),
            copy: Some((OLD_OWNER, SESSION)),
            said: vec![vec![], vec![], vec![], vec![here(SUBJECT)]],
            sticks: (vec![], vec![]),
            joined: 0,
        };
        assert_eq!(
            [first, second, third, control],
            [Fence(2), Fence(4), Fence(4), Fence(4)].map(owned_at),
            "{kind:?}: the first hand-over; the next one on the older body, on the paused older body, and on a shard that \
             held nothing"
        );
        for (name, rig) in [("older", &older), ("paused older", &paused)] {
            let label = format!("{kind:?}: the {name} body against a shard that held nothing");
            let (a, b) = (walker_on(rig), walker_on(&empty));
            same_walker(&a, &b, &label);
            assert_eq!(a.walker(), b.walker(), "{label}: the records");
        }
        // ★ ADDED after the review: the older promote comes after the newer one, and its row is gone.
        let late = |rig: &Rig| rig.world.resource::<StubStats>().promotes_late;
        let before = late(&older);
        older.world.insert_resource(AppliedSteps::default());
        let _ = tick_at(&mut older, N + 5, vec![promote_at(TransferId(7), Fence(2))]);
        let body = walker_on(&older);
        assert_eq!(
            (body.authority, body.entity_fence, late(&older) - before),
            (Authority::Owned { fence: Fence(4) }, Fence(4), 1),
            "{kind:?}: a late promote at fence 2 after the promote at fence 4"
        );
    }
}

/// ★ G-NO-CLIENT (★ ADDED at the shard's build; the step 1 plan's §3.78; written before its run). A re-home lands a player
/// at a shard that held nothing of it, at a place from where the player leaves the realm at once, and the player's input
/// slot comes one tick later. Required: the body asks for no crossing while it has no client, because the orchestrator
/// finds no gateway for it; at the slot's tick it asks once, under the session's own key. On a star system's shard and on
/// a planet's shard (HR4), with equal results.
///
/// **Example.** A player flies out of System 7 and the galaxy's shard dies. System 7 runs on a new shard, which held nothing
/// of the player. The player is back at the edge and leaves again: one tick after its landing, with its own session.
///
/// Predicted on today's code: FAILED. The request goes at the landing, under the key made from the player's number. No
/// session has that key, so the orchestrator starts no crossing for it, and the latch refuses the next request.
#[test]
fn g_no_client_a_player_asks_for_a_crossing_when_its_client_is_there() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = Rig::with_config_and_kind(config(), kind);
        rig.grant_realm();
        plant_dock_regions(&mut rig);
        // Deep inside the child realm's shell, so the player belongs to the child: it leaves this realm.
        let place = DVec3::new(100.0, 0.0, 0.0);
        let pose = StampedPose::at_rest(config().frame, place, UniverseTick(100));
        let record = (pose, records_of(&login()).blob(SUBJECT));
        let order = [
            re_homed(SUBJECT, OLD_OWNER, &record),
            vec![slot_of(SUBJECT)],
            vec![],
        ];
        let mut asked = Vec::new();
        for (inbound, t) in order.into_iter().zip(2..) {
            rig.set_local_tick(t);
            asked.push(
                crossing_requests(&rig.tick(inbound))
                    .into_iter()
                    .map(|r| (r.subject, r.to_realm, r.session, r.subject_fence))
                    .collect::<Vec<_>>(),
            );
        }
        let own = (
            DirectoryKey::Entity(SUBJECT),
            OTHER_REALM,
            SESSION,
            RE_HOMED,
        );
        let held_back = rig
            .world
            .resource::<StubStats>()
            .crossing_durable_no_session;
        assert_eq!(
            (asked, held_back),
            (vec![vec![], vec![own], vec![]], 1),
            "{kind:?}: the requests at the landing, at the slot, and one tick later; the requests held back"
        );
    }
}
