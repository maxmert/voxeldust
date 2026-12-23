//! ★ F7-4 (ruling PH66; the step 1 plan's §3.96): THE TWO WINDOWS OF F6-1's ORDER TO DEMOTE. A copy knows the hand-over
//! that placed it (window 1: an order that comes after the hand-over's rows left), and a thing that a shard holds at an
//! older fence than its own head, where the head names another holder, stops holding it there (window 2: an order that
//! never comes). Each prediction was written before its run (§3.96 item 5).
//!
//! Example: the galaxy's shard took a player's promote at fence 2 and lost only its acknowledgement; a re-home took the
//! player back to System 7 at fence 3, and its order comes to the galaxy 300 ticks later. The galaxy's copy becomes a
//! ghost, and the galaxy opens no hold, so it draws no frozen copy of the player at the seam.

use super::late::hull_envelope;
use super::*;

/// Another node: the one that holds the thing after it left this shard.
const ELSEWHERE: NodeId = NodeId(77);

/// The hand-over that brings the hull into the rig's realm in these gates.
const HULL_IN: TransferId = TransferId(61);

/// The crossing of the player or of the hull that a gate latches at this shard (a crossing in flight from here).
const IN_FLIGHT: TransferId = TransferId(9);

/// The player's copy at the rig's shard, where a copy is here (found by its thing: a re-home's copy has a key of its
/// own).
fn copy_of(rig: &Rig) -> Option<Authority> {
    rig.world
        .resource::<Dots>()
        .0
        .values()
        .find(|d| d.entity == SUBJECT)
        .map(|d| d.authority)
}

/// Whether the rig's shard holds a hold as the player's source (a hold makes a ghost emit, and the realm speak for it).
fn holds_source(rig: &Rig) -> bool {
    rig.world
        .resource::<HandoffHolds>()
        .0
        .contains_key(&(SUBJECT, HoldRole::Source))
}

/// Whether the player's copy simulates at the rig's shard.
fn copy_simulates(rig: &Rig) -> bool {
    copy_of(rig).is_some_and(|authority| authority.simulates())
}

/// The order to demote the player at `new_owner_fence` in the hand-over `transfer`.
fn order_of(transfer: TransferId, new_owner_fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer,
            subject: DirectoryKey::Entity(SUBJECT),
            new_owner_fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// The messages that make the player's copy here by the hand-over with id 7 at fence 2: the grant, the crossing and the
/// promote, as one lane delivers them (G-DEMOTE-FIRST's case (d)).
fn promoted_here() -> Vec<Inbound> {
    vec![
        open_input_slot(SESSION, GATEWAY, 5),
        adopted_head(Fence(2)),
        crossing_msg(TransferId(7), Fence(2), crossing_pose()),
        promote_msg(Fence(2), NodeId(99)),
    ]
}

/// What ★ G-ORDER-PAST-W reads at one shard: (the fence of the player's copy at the end, whether the copy simulated at
/// any tick, whether the shard held a hold as the player's source at any tick, whether it acknowledged the order).
type OrderReading = (Fence, bool, bool, bool);

/// G-ORDER-PAST-W's run at a shard of the kind `kind`, with the rows' life W ([`WAIT_TICKS`]) and the hold armed: each
/// of `before` in a tick of its own, W + 1 ticks with no message (the hand-over's rows leave), then `order`, the order
/// to demote of the hand-over `demoted`.
fn order_past_w_run(
    kind: NodeKind,
    demoted: TransferId,
    before: Vec<Inbound>,
    order: Inbound,
) -> OrderReading {
    let armed = StubConfig {
        rows_life_ticks: WAIT_TICKS,
        handoff_hold_ttl_ticks: 1_000,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(armed, kind);
    rig.grant_realm();
    let (mut simulated, mut held) = (false, false);
    let ticks = before
        .into_iter()
        .map(Some)
        .chain((0..=WAIT_TICKS).map(|_| None));
    // The rig runs the schedule directly, so each tick sets its own local tick (the rows' life counts local ticks).
    let mut now = 1;
    for message in ticks {
        now += 1;
        rig.set_local_tick(now);
        let _ = rig.tick(message.into_iter().collect());
        simulated |= copy_simulates(&rig);
        held |= holds_source(&rig);
    }
    rig.set_local_tick(now + 1);
    let sent = rig.tick(vec![order]);
    simulated |= copy_simulates(&rig);
    held |= holds_source(&rig);
    (
        copy_of(&rig)
            .expect("a copy of the player is here at the end")
            .fence(),
        simulated,
        held,
        saga_ack_to_orch(&sent, TransferControlAck::DemoteAck { transfer: demoted }),
    )
}

/// ★ G-ORDER-PAST-W (F7-4, window 1; ruling PH66; the step 1 plan's §3.96 item 5; written before its run): an order to
/// demote comes to a copy after the rows of the hand-over that placed it left the shard (W + 1 ticks after its last
/// row). Three cases, each on a star system's and a planet's shard kind with equal readings (HR4):
/// - (g) THE PROMOTED COPY: the hand-over 7 promoted the copy here at fence 2, and its order at fence 3 comes (a
///   re-home took the player away). Required as G-DEMOTE-FIRST's (d): the copy simulated, then holds fence 3; no hold.
/// - (h) THE RE-HOMED COPY: the hand-over 7's re-home placed the copy here at fence 2, and its order at fence 3 comes.
///   Required as G-DEMOTE-FIRST's (e).
/// - (i) THE TRUE SOURCE: the hand-over 7 brought the player here, and the hand-over 8 takes it away at fence 3.
///   Required as G-DEMOTE-FIRST's (f): the hold opens (the anti-vacuity of the hold's clause).
///
/// Predicted on `e99c7fdc`: (g) and (h) FAIL by the hold (the order reads the copy as the source's once the rows left),
/// (i) PASS. After the build: every case PASS. The control (1), the order's test by the rows alone: (g) and (h) fail.
///
/// ★ CORRECTED after its first run (a defect of the test, not of the prediction): the run did not set the rig's local
/// tick, which stayed at 1, so the rows never left and the whole gate passed on `e99c7fdc`. Each tick now sets its own
/// local tick, as the rows' life counts local ticks.
#[test]
fn g_order_past_w_a_copy_that_its_hand_over_placed_opens_no_hold_after_the_rows_left() {
    let re_homed = || {
        vec![
            re_home_msg(Fence(2), NodeId(99), DirectoryKey::Entity(SUBJECT)),
            head(DirectoryKey::Entity(SUBJECT), SHARD, Fence(2)),
        ]
    };
    let readings = [system_kind(), planet_kind()].map(|kind| {
        [
            order_past_w_run(
                kind,
                TransferId(7),
                promoted_here(),
                order_of(TransferId(7), Fence(3)),
            ),
            order_past_w_run(
                kind,
                TransferId(7),
                re_homed(),
                order_of(TransferId(7), Fence(3)),
            ),
            order_past_w_run(
                kind,
                TransferId(8),
                promoted_here(),
                order_of(TransferId(8), Fence(3)),
            ),
        ]
    });
    let required = [
        (Fence(3), true, false, true),
        (Fence(3), true, false, true),
        (Fence(3), true, true, true),
    ];
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x (g) a copy that the hand-over promoted here and (h) a \
         copy that its re-home placed here open no hold when its order comes after its rows left; (i) the true source \
         holds"
    );
}

/// What ★ G-STALE-COPY reads at one shard after the head: (the fence of the player's copy, whether it simulates,
/// whether the shard holds a hold as the player's source, whether it sent the gateway a detach, the copies fenced by
/// their own head, the heads left to a crossing in flight here).
type CopyReading = (Fence, bool, bool, bool, u64, u64);

/// G-STALE-COPY's run at a shard of the kind `kind` (the hold armed): the player's copy owned here at fence 2, a
/// crossing of the player latched here where `latched`, then `the_head` in one tick.
fn stale_copy_run(kind: NodeKind, latched: bool, the_head: Inbound) -> CopyReading {
    let armed = StubConfig {
        handoff_hold_ttl_ticks: 1_000,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(armed, kind);
    rig.grant_realm();
    for message in promoted_here() {
        let _ = rig.tick(vec![message]);
    }
    assert_eq!(
        copy_of(&rig).map(|authority| (authority.fence(), authority.simulates())),
        Some((Fence(2), true)),
        "the fixture: the player's copy is owned here at fence 2"
    );
    let latch = [(SUBJECT, IN_FLIGHT)];
    rig.world
        .resource_mut::<RequestInFlight>()
        .0
        .extend(latch.into_iter().take(usize::from(latched)));
    let sent = rig.tick(vec![the_head]);
    let copy = copy_of(&rig).expect("a copy of the player is here");
    let stats = rig.world.resource::<StubStats>();
    (
        copy.fence(),
        copy.simulates(),
        holds_source(&rig),
        gw_replies(&sent).contains(&ShardToGateway::SessionDetached { session: SESSION }),
        stats.stale_copies_fenced,
        stats.stale_heads_in_flight,
    )
}

/// ★ G-STALE-COPY (F7-4, the stale holder's rule for a player; ruling PH66; the step 1 plan's §3.96 item 5; written
/// before its run): the player's copy is owned here at fence 2, and one head of the player's key comes. Four cases,
/// each on a star system's and a planet's shard kind with equal readings (HR4):
/// - (a) ANOTHER SHARD AT FENCE 3 (the order of a re-home never came): required a ghost at fence 3 that does not
///   simulate, no hold, no detach to the gateway, counted once by `stale_copies_fenced`.
/// - (b) THE SAME, WITH A CROSSING OF THE PLAYER IN FLIGHT HERE: required owned at fence 2 (its own order comes),
///   counted once by `stale_heads_in_flight`.
/// - (c) ANOTHER SHARD AT FENCE 2: required owned at fence 2, both counters 0.
/// - (d) THIS SHARD AT FENCE 3: required owned at fence 2, both counters 0.
///
/// Predicted on `e99c7fdc` (the counters added and never counted, so the test builds): (a) FAILS (owned at fence 2),
/// (b) FAILS by its counter, (c) and (d) PASS. The controls: (3), no exception for a crossing in flight: (b) fails;
/// (5), the rule off: (a) fails.
#[test]
fn g_stale_copy_a_head_of_another_holder_at_a_newer_fence_fences_the_owned_copy() {
    let key = DirectoryKey::Entity(SUBJECT);
    let readings = [system_kind(), planet_kind()].map(|kind| {
        [
            stale_copy_run(kind, false, head(key, ELSEWHERE, Fence(3))),
            stale_copy_run(kind, true, head(key, ELSEWHERE, Fence(3))),
            stale_copy_run(kind, false, head(key, ELSEWHERE, Fence(2))),
            stale_copy_run(kind, false, head(key, SHARD, Fence(3))),
        ]
    });
    let required = [
        (Fence(3), false, false, false, 1, 0),
        (Fence(2), true, false, false, 0, 1),
        (Fence(2), true, false, false, 0, 0),
        (Fence(2), true, false, false, 0, 0),
    ];
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x (a) another holder at a newer fence fences the copy \
         with no hold and no detach; (b) a crossing in flight here keeps it for its own order; (c) a fence that is not \
         newer and (d) a head of this shard keep it owned"
    );
}

/// The rig's realm on a shard of the kind `kind`, with its lease and its forest, and the hull adopted as its child with
/// its lease at fence 7 (the envelope of [`HULL_IN`] and its head, as the orchestrator sends them at the commit).
fn hull_child_rig(kind: NodeKind) -> (Rig, RealmId, EntityId) {
    let entity = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    let hull = RealmId::Ship(entity);
    let _ = rig.tick(vec![
        hull_envelope(entity, HULL_IN, Fence(7), 300.0),
        head(DirectoryKey::Ship(entity), SHARD, Fence(7)),
    ]);
    assert_eq!(
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        Some(Fence(7)),
        "the fixture: the realm holds the hull's lease at fence 7"
    );
    (rig, hull, entity)
}

/// What ★ G-STALE-LEASE reads at one shard after the head: (whether the realm still carries the hull, the hull's lease,
/// the hulls released, the hulls released by their own head, the heads left to a crossing in flight here).
type HullStaleReading = (bool, Option<Fence>, u64, u64, u64);

/// G-STALE-LEASE's run at a shard of the kind `kind`: the hull a child here with its lease at fence 7, a crossing of
/// the hull latched here where `latched`, then each of the hull's `heads` (the node that it names and its fence) in a
/// tick of its own.
fn stale_hull_run(kind: NodeKind, latched: bool, heads: &[(NodeId, Fence)]) -> HullStaleReading {
    let (mut rig, hull, entity) = hull_child_rig(kind);
    let latch = [(entity, IN_FLIGHT)];
    rig.world
        .resource_mut::<RequestInFlight>()
        .0
        .extend(latch.into_iter().take(usize::from(latched)));
    for (node, fence) in heads {
        let _ = rig.tick(vec![head(DirectoryKey::Ship(entity), *node, *fence)]);
    }
    let stats = rig.world.resource::<StubStats>();
    (
        rig.world
            .resource::<RealmRegions>()
            .direct_child(OWN_REALM, hull)
            .is_some(),
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        stats.exterior_released,
        stats.stale_hulls_released,
        stats.stale_heads_in_flight,
    )
}

/// ★ G-STALE-LEASE (F7-4, the stale holder's rule for a hull; ruling PH66; the step 1 plan's §3.96 item 5; written
/// before its run): the hull is this realm's child with its lease at fence 7, and one head of the hull's key comes.
/// Three cases, each on a star system's and a planet's shard kind with equal readings (HR4):
/// - (a) ANOTHER NODE AT FENCE 8 (the order of a re-home never came): required released (not carried, no lease),
///   counted once by `exterior_released` and by `stale_hulls_released`.
/// - (b) THE SAME, WITH A CROSSING OF THE HULL IN FLIGHT HERE: required carried (the lease as today's rule leaves it),
///   counted once by `stale_heads_in_flight`.
/// - (c) ANOTHER NODE AT FENCE 6: required carried, the three counters 0.
///
/// Predicted on `e99c7fdc`: (a) FAILS (carried, the lease dropped), (b) FAILS by its counter only, (c) PASS. The
/// controls: (3), no exception for a crossing in flight: (b) fails; (5), the rule off: (a) fails.
///
/// ★ CORRECTED by F8-13 (ruling PH83; the step 1 plan's §3.114 item 9 (h)): in (c) and (d) the realm KEEPS the lease (at
/// fence 7 and at fence 9). A late head of another node took it before, for one round trip; a fence that is not newer
/// than the held lease takes nothing now.
///
/// ★ RENAMED at the build: F1b's gates carry the name G-STALE-HULL (rows 1 to 18), so this gate is G-STALE-LEASE.
///
/// ★ (d) ADDED at the build, after the cure's first run and before its own run: THE LATE HEADS IN REVERSE ORDER. The
/// hull's head names this shard at fence 9; then a late head of this shard at fence 6 and a late head of another node
/// at fence 8 come, each in a tick of its own (a network that reorders one link). Required: carried, the lease at fence
/// 9 (★ F8-13; none before, because a head of another node dropped it and the hull asked again), the three counters 0.
/// Predicted: PASS on `e99c7fdc` (no rule releases a hull with a lease); FAILS on the cure's first form (the late head
/// of this shard lowers the lease to fence 6, so the late head of another node at fence 8 releases a hull that the
/// directory names here); PASS once a head that names this shard never lowers a held lease (the guard, §3.96 item 8).
#[test]
fn g_stale_lease_a_head_of_another_node_at_a_newer_fence_releases_the_hull() {
    let readings = [system_kind(), planet_kind()].map(|kind| {
        [
            stale_hull_run(kind, false, &[(ELSEWHERE, Fence(8))]),
            stale_hull_run(kind, true, &[(ELSEWHERE, Fence(8))]),
            stale_hull_run(kind, false, &[(ELSEWHERE, Fence(6))]),
            stale_hull_run(
                kind,
                false,
                &[(SHARD, Fence(9)), (SHARD, Fence(6)), (ELSEWHERE, Fence(8))],
            ),
        ]
    });
    let required = [
        (false, None, 1, 1, 0),
        (true, None, 0, 0, 1),
        (true, Some(Fence(7)), 0, 0, 0),
        (true, Some(Fence(9)), 0, 0, 0),
    ];
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x (a) another node at a newer fence releases the hull; \
         (b) a crossing in flight here keeps it for its own order; (c) a fence that is not newer keeps it and its \
         lease; (d) late heads in reverse order never lower the lease and never take it, so they release nothing"
    );
}

/// The fences at which the rig's shard renewed the player's key in `sent`.
fn player_renewals(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<Fence> {
    flows_to(sent, ORCH)
        .into_iter()
        .filter_map(|flow| match flow {
            InterShardFlow::Directory(DirectoryOp::LeaseRenew {
                key: DirectoryKey::Entity(SUBJECT),
                fence,
            }) => Some(fence),
            _ => None,
        })
        .collect()
}

/// G-RENEW-SET's run at a shard of the kind `kind` with a renewal at each tick: each of `messages` in a tick of its
/// own, then the fences at which one more tick renews the player's key.
fn renewals_after(kind: NodeKind, messages: Vec<Inbound>) -> Vec<Fence> {
    let renewing = StubConfig {
        lease_renew_interval_ticks: 1,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(renewing, kind);
    rig.grant_realm();
    for message in messages {
        let _ = rig.tick(vec![message]);
    }
    player_renewals(&rig.tick(vec![]))
}

/// ★ G-RENEW-SET (F7-4, a copy that knows a newer holder does not renew; ruling PH66; the step 1 plan's §3.96 item 5;
/// written before its run): the renewals of three copies of the player, each on a star system's and a planet's shard
/// kind with equal readings (HR4): an owned copy renews at its fence 2; an arrival granted at fence 2 before its
/// promote renews at fence 2; a retained ghost after its order at fence 3 renews nothing (the directory gave the lease
/// to another holder).
///
/// Predicted on `e99c7fdc`: the ghost renews at its old fence 2 (FAILS). The control (4), no exception for such a
/// ghost: it fails.
#[test]
fn g_renew_set_a_ghost_of_a_newer_holder_renews_no_lease() {
    let arrival = || {
        vec![
            open_input_slot(SESSION, GATEWAY, 5),
            adopted_head(Fence(2)),
            crossing_msg(TransferId(7), Fence(2), crossing_pose()),
        ]
    };
    let retained = || {
        promoted_here()
            .into_iter()
            .chain([order_of(TransferId(8), Fence(3))])
            .collect()
    };
    let readings = [system_kind(), planet_kind()].map(|kind| {
        [
            renewals_after(kind, promoted_here()),
            renewals_after(kind, arrival()),
            renewals_after(kind, retained()),
        ]
    });
    let required = [vec![Fence(2)], vec![Fence(2)], vec![]];
    assert_eq!(
        readings,
        [required.clone(), required],
        "(a star system's shard kind, a planet's shard kind) x the owned copy and the granted arrival renew at fence \
         2; the retained ghost of a newer holder renews nothing"
    );
}
