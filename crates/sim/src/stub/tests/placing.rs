//! ★ SLICE 2's PART 2d, THE HEAD DECIDES A STEP THAT PLACES A THING (ruling PH49; the step 1 plan's §3.65 item 2): a
//! hull's envelope and a re-home each come after the directory's commit, and the orchestrator sends the subject's head
//! right after the step. A step with no row and no state guard waits for that head: a head that names this shard at the
//! step's fence applies it; a newer head, or one that names another node, refuses it; with no head the shard asks.
//! Each prediction was written before its run (§3.65 item 7).
//!
//! Example: a copy of a hull's envelope into System 7 at fence 7 comes after the hull left for the galaxy at fence 9.
//! System 7 holds no row and no lease of the hull, so only the head can say that the copy is late.

use super::late::{hull_bytes, hull_envelope, hull_pose, hull_x_m};
use super::*;
use crate::stub::placing::{HeldArrival, PlacingStep, PlacingSteps, Verdict, verdict};

/// The hand-over that brings the hull into the rig's realm in these gates.
const HULL_IN: TransferId = TransferId(61);

/// Another node: the one that holds the hull after it left.
const ELSEWHERE: NodeId = NodeId(77);

/// The rig's realm on a shard of the kind `kind`, with its lease and its forest, and a hull that it does not hold: no
/// row, no lease, not on its roster.
fn hull_rig_on(kind: NodeKind) -> (Rig, RealmId, EntityId) {
    hull_rig_with(config(), kind)
}

/// As [`hull_rig_on`], with the shard's configuration `cfg`.
fn hull_rig_with(cfg: StubConfig, kind: NodeKind) -> (Rig, RealmId, EntityId) {
    let entity = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    let mut rig = Rig::with_config_and_kind(cfg, kind);
    rig.grant_realm();
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    (rig, RealmId::Ship(entity), entity)
}

/// The flows that the shard sent to the orchestrator in `sent`. A message of another type (the shard sends one at a
/// re-home) does not decode as a flow, and this reading passes it over, as `saga_ack_to_orch` does.
fn orch_flows(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<InterShardFlow> {
    sent.iter()
        .filter(|(to, _, _)| *to == ORCH)
        .filter_map(|(_, _, bytes)| postcard::from_bytes(bytes).ok())
        .collect()
}

/// How many times the shard asked the orchestrator for the head of `key` in `sent`.
fn asks(sent: &[(NodeId, MsgClass, Vec<u8>)], key: DirectoryKey) -> usize {
    let ask = InterShardFlow::Directory(DirectoryOp::HeadRead { key });
    orch_flows(sent).into_iter().filter(|f| *f == ask).count()
}

/// Whether the shard asked the orchestrator for the head of `key` in `sent`.
fn asked_for(sent: &[(NodeId, MsgClass, Vec<u8>)], key: DirectoryKey) -> bool {
    asks(sent, key) > 0
}

/// What a placing gate reads for a hull at one shard after one tick: (adoptions, the hull's place along x if the realm
/// holds it, the hull's lease, the step acknowledged, the step's row, refused steps, the hull's head asked for).
type HullReading = (u64, Option<f64>, Option<Fence>, bool, bool, u64, bool);

/// The hull's [`HullReading`] at `rig` after a tick that sent `sent` for the step `transfer`, whose acknowledgement is
/// `ack` and whose row is `step_id`.
fn hull_reading(
    rig: &Rig,
    hull: RealmId,
    entity: EntityId,
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    ack: &InterShardFlow,
    transfer: TransferId,
    step_id: u32,
) -> HullReading {
    let stats = rig.world.resource::<StubStats>();
    let held = rig
        .world
        .resource::<RealmRegions>()
        .direct_child(OWN_REALM, hull)
        .is_some();
    (
        stats.exterior_adopted,
        held.then(|| hull_x_m(rig, hull)),
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        orch_flows(sent).contains(ack),
        rig.world
            .resource::<AppliedSteps>()
            .is_applied(transfer, step_id),
        stats.placing_steps_refused,
        asked_for(sent, DirectoryKey::Ship(entity)),
    )
}

/// The envelope's acknowledgement.
fn envelope_ack(transfer: TransferId) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::Accepted {
        transfer_id: transfer,
        step_id: STUB_CROSSING_STEP,
    })
}

/// G-PLACE-HULL's one case on the shard kind `kind`: the hull's envelope at fence 7 (300 m along x), and after it the
/// head that `after` gives (or none), in one delivery.
fn place_hull_case(kind: NodeKind, after: Option<(NodeId, Fence)>) -> HullReading {
    let (mut rig, hull, entity) = hull_rig_on(kind);
    let mut inbound = vec![hull_envelope(entity, HULL_IN, Fence(7), 300.0)];
    inbound.extend(after.map(|(node, fence)| head(DirectoryKey::Ship(entity), node, fence)));
    let sent = rig.tick(inbound);
    hull_reading(
        &rig,
        hull,
        entity,
        &sent,
        &envelope_ack(HULL_IN),
        HULL_IN,
        STUB_CROSSING_STEP,
    )
}

/// ★ G-PLACE-HULL (H1; the step 1 plan's §3.65 item 7; written before its run). A realm with no row and no lease of a
/// hull gets the hull's envelope at fence 7, and after it the hull's head:
/// - (i) at fence 9 on another node: no adoption, no row, no acknowledgement, one refused step, no head read;
/// - (ii) at fence 7 on this node: the hull adopted at 300 m with its lease at fence 7, acknowledged, its row kept;
/// - (iii) none: nothing adopted or acknowledged, no row, and a head read sent (the step waits);
/// - (iv) at fence 6 on this node (older than the step): as (iii).
///
/// On a star system's and a planet's shard kind, with equal readings (HR4).
///
/// Predicted on today's code: (i), (iii) and (iv) FAIL (the hull is adopted and acknowledged at once; in (i) the head
/// then drops only the lease; in (iv) the older head lowers the lease to fence 6); (ii) PASS.
#[test]
fn g_place_hull_a_head_decides_a_hull_s_envelope_with_no_row() {
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            [
                place_hull_case(kind, Some((ELSEWHERE, Fence(9)))),
                place_hull_case(kind, Some((SHARD, Fence(7)))),
                place_hull_case(kind, None),
                place_hull_case(kind, Some((SHARD, Fence(6)))),
            ],
            [
                (0, None, None, false, false, 1, false),
                (1, Some(300.0), Some(Fence(7)), true, true, 0, false),
                (0, None, None, false, false, 0, true),
                (0, None, None, false, false, 0, true),
            ],
            "{kind:?}: (i) a head at a newer fence on another node refuses the envelope; (ii) the head that names \
             this shard at the step's fence applies it; (iii) with no head the step waits and the shard asks; (iv) \
             an older head leaves the step waiting, and the shard asks"
        );
    }
}

/// A re-home of the hull at `fence` with its bytes, the hull 900 m along x.
fn hull_re_home(entity: EntityId, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReHome(ReHomeCmd {
            transfer: TransferId(54),
            universe_epoch: vd_core::EpochId(1),
            subject: DirectoryKey::Ship(entity),
            new_fence: fence,
            step_id: RE_HOME_STEP,
            state: ReHomeState::PoseAndState {
                pose: hull_pose(900.0),
                state: hull_bytes(RealmId::Ship(entity)),
            },
            source: ELSEWHERE,
        }),
    )
}

/// The re-home's acknowledgement.
fn re_home_ack(transfer: TransferId) -> InterShardFlow {
    InterShardFlow::SagaAck(TransferControlAck::PromoteAck { transfer })
}

/// G-PLACE-REHOME's hull case on the shard kind `kind`: the hull's re-home at fence 7, and after it the head that
/// `after` gives (or none).
fn re_home_hull_case(kind: NodeKind, after: Option<(NodeId, Fence)>) -> HullReading {
    let (mut rig, hull, entity) = hull_rig_on(kind);
    let mut inbound = vec![hull_re_home(entity, Fence(7))];
    inbound.extend(after.map(|(node, fence)| head(DirectoryKey::Ship(entity), node, fence)));
    let sent = rig.tick(inbound);
    hull_reading(
        &rig,
        hull,
        entity,
        &sent,
        &re_home_ack(TransferId(54)),
        TransferId(54),
        RE_HOME_STEP,
    )
}

/// What G-PLACE-REHOME reads for a player at one shard after one tick: (a dot holds the player, its authority, the
/// step acknowledged, the step's row, refused steps, the player's head asked for).
type PlayerReading = (bool, Option<Authority>, bool, bool, u64, bool);

/// G-PLACE-REHOME's player case on the shard kind `kind`: a target with no dot of the player gets its re-home at fence
/// 4, and after it the head that `after` gives (or none).
fn re_home_player_case(kind: NodeKind, after: Option<(NodeId, Fence)>) -> PlayerReading {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    rig.set_local_tick(5);
    let key = DirectoryKey::Entity(SUBJECT);
    let mut inbound = vec![re_home_msg(Fence(4), ELSEWHERE, key)];
    inbound.extend(after.map(|(node, fence)| head(key, node, fence)));
    let sent = rig.tick(inbound);
    let dot = rig
        .world
        .resource::<Dots>()
        .0
        .values()
        .find(|d| d.entity == SUBJECT)
        .map(|d| d.authority);
    (
        dot.is_some(),
        dot,
        orch_flows(&sent).contains(&re_home_ack(TransferId(7))),
        rig.world
            .resource::<AppliedSteps>()
            .is_applied(TransferId(7), RE_HOME_STEP),
        rig.world.resource::<StubStats>().placing_steps_refused,
        asked_for(&sent, key),
    )
}

/// ★ G-PLACE-REHOME (H2; the step 1 plan's §3.65 item 7; written before its run). A target with no row and no copy of a
/// thing gets its re-home, and after it the thing's head as in G-PLACE-HULL (i) to (iv): a player at fence 4, and a
/// hull at fence 7 (900 m along x). Required as in G-PLACE-HULL: (i) refused, nothing restored or acknowledged; (ii)
/// restored (the player owned at fence 4; the hull at 900 m, its lease at fence 7) and acknowledged; (iii) and (iv)
/// nothing restored and a head read sent. On a star system's and a planet's shard kind, with equal readings (HR4).
///
/// Predicted on today's code: (i), (iii) and (iv) FAIL (the thing is restored and acknowledged at once); (ii) PASS.
#[test]
fn g_place_rehome_a_head_decides_a_re_home_with_no_row() {
    let owned = Some(Authority::Owned { fence: Fence(4) });
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            (
                [
                    re_home_player_case(kind, Some((ELSEWHERE, Fence(5)))),
                    re_home_player_case(kind, Some((SHARD, Fence(4)))),
                    re_home_player_case(kind, None),
                    re_home_player_case(kind, Some((SHARD, Fence(3)))),
                ],
                [
                    re_home_hull_case(kind, Some((ELSEWHERE, Fence(9)))),
                    re_home_hull_case(kind, Some((SHARD, Fence(7)))),
                    re_home_hull_case(kind, None),
                    re_home_hull_case(kind, Some((SHARD, Fence(6)))),
                ]
            ),
            (
                [
                    (false, None, false, false, 1, false),
                    (true, owned, true, true, 0, false),
                    (false, None, false, false, 0, true),
                    (false, None, false, false, 0, true),
                ],
                [
                    (0, None, None, false, false, 1, false),
                    (1, Some(900.0), Some(Fence(7)), true, true, 0, false),
                    (0, None, None, false, false, 0, true),
                    (0, None, None, false, false, 0, true),
                ]
            ),
            "{kind:?}, the player and then the hull: (i) a head at a newer fence on another node refuses the \
             re-home; (ii) the head that names this shard at the re-home's fence restores the thing; (iii) with no \
             head the re-home waits and the shard asks; (iv) an older head leaves the re-home waiting"
        );
    }
}

/// G-PLACE-STALE's one case on the shard kind `kind`: the realm holds a copy of the hull at 300 m with no lease (a copy
/// re-planted from its file, before its own head read is answered), and the hull's envelope at fence 9 (500 m) comes
/// with the head at fence 9 that names this shard — the head after the envelope, or before it when `head_first`.
/// Returns (the hull's place along x, its lease, the step acknowledged, adoptions).
fn stale_copy_case(kind: NodeKind, head_first: bool) -> (f64, Option<Fence>, bool, u64) {
    let (mut rig, hull, entity) = hull_rig_on(kind);
    // The copy: adopted at fence 5, then its lease and its row gone, as after a restart from the realm's file. ★ CORRECTED
    // at the build (part 2d): the copy's envelope brings the head that its commit sends, so the copy lands.
    let _ = rig.tick(vec![
        hull_envelope(entity, TransferId(60), Fence(5), 300.0),
        head(DirectoryKey::Ship(entity), SHARD, Fence(5)),
    ]);
    rig.world
        .resource_mut::<ExteriorAuthority>()
        .0
        .remove(&hull);
    rig.world.insert_resource(AppliedSteps::default());
    let step = hull_envelope(entity, HULL_IN, Fence(9), 500.0);
    let named = head(DirectoryKey::Ship(entity), SHARD, Fence(9));
    let inbound = if head_first {
        vec![named, step]
    } else {
        vec![step, named]
    };
    let sent = rig.tick(inbound);
    (
        hull_x_m(&rig, hull),
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull)
            .copied(),
        orch_flows(&sent).contains(&envelope_ack(HULL_IN)),
        rig.world.resource::<StubStats>().exterior_adopted,
    )
}

/// ★ G-PLACE-STALE (the correction of §3.65 item 2; written before its run). A realm holds a copy of a hull re-planted
/// from its file, with no lease (F1b's boot window), and the hull's envelope at fence 9 comes, the head at fence 9 that
/// names this realm right after it. Required: the hull is adopted from the envelope (at 500 m, its lease at fence 9),
/// acknowledged. On a star system's and a planet's shard kind, with equal readings (HR4).
///
/// Its control, the head BEFORE the envelope (the form that §3.65 item 2 corrected): the head gives the realm the lease
/// at fence 9, and D1 refuses the envelope as late; the copy keeps its place at 300 m.
///
/// Predicted on today's code: PASS (today the envelope adopts at once), and the control FAILS (D1 since PH48; a head
/// before its step comes only from a fabric that reorders). After the build: PASS, and the control FAILS.
#[test]
fn g_place_stale_the_envelope_and_not_the_re_planted_copy_places_the_hull() {
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            stale_copy_case(kind, false),
            (500.0, Some(Fence(9)), true, 2),
            "{kind:?}: the envelope places the hull, and the head after it gives the lease"
        );
    }
}

/// ★ G-PLACE-STALE's control (the head BEFORE the envelope): predicted to FAIL on today's code and after the build —
/// the copy keeps its place at 300 m. It runs as a test that asserts the failure's readings, so the suite stays green
/// while it shows why the head comes after the step.
#[test]
fn g_place_stale_control_a_head_before_its_envelope_keeps_the_stale_copy() {
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            stale_copy_case(kind, true),
            (300.0, Some(Fence(9)), true, 1),
            "{kind:?}: the control: the head first gives the lease, and D1 refuses the envelope as late"
        );
    }
}

// ===================== the wait itself: how long a step waits, and which step the book keeps =====================

/// What G-PLACE-WAIT reads of one step at one shard: at tick 10 and at tick 11 (the steps that wait, the asks for the
/// head); the steps that wait one tick before the end; then at the end (the steps that wait, the count that left, the
/// things landed, the step acknowledged, its row); then one tick after the end, where the step comes again with its head
/// (the things landed, the step acknowledged, its row).
type WaitReading = (
    [(usize, usize); 2],
    usize,
    (usize, u64, u64, bool, bool),
    (u64, bool, bool),
);

/// A step of G-PLACE-WAIT, with the key and the fence that its head names, its acknowledgement and its row.
struct WaitingStep {
    key: DirectoryKey,
    fence: Fence,
    row: (TransferId, u32),
    ack: InterShardFlow,
    step: Inbound,
}

/// The envelope of the hull `hull` at fence 7, 300 m along x.
fn envelope_step(hull: EntityId) -> WaitingStep {
    WaitingStep {
        key: DirectoryKey::Ship(hull),
        fence: Fence(7),
        row: (HULL_IN, STUB_CROSSING_STEP),
        ack: envelope_ack(HULL_IN),
        step: hull_envelope(hull, HULL_IN, Fence(7), 300.0),
    }
}

/// The player's re-home at fence 4 (it needs no hull).
fn re_home_step(_hull: EntityId) -> WaitingStep {
    let key = DirectoryKey::Entity(SUBJECT);
    WaitingStep {
        key,
        fence: Fence(4),
        row: (TransferId(7), RE_HOME_STEP),
        ack: re_home_ack(TransferId(7)),
        step: re_home_msg(Fence(4), ELSEWHERE, key),
    }
}

/// G-PLACE-WAIT's run on the shard kind `kind` with the wait `life` (ticks): the step that `of` makes comes twice in one
/// delivery at tick 10 with no head, and the shard ticks on to `end` and one tick more, as [`WaitReading`] says.
fn wait_run(kind: NodeKind, life: u32, end: u64, of: fn(EntityId) -> WaitingStep) -> WaitReading {
    let cfg = StubConfig {
        rows_life_ticks: life,
        ..config()
    };
    let (mut rig, _, hull) = hull_rig_with(cfg, kind);
    let step = of(hull);
    let waits = |rig: &Rig| rig.world.resource::<PlacingSteps>().len();
    let landed = |rig: &Rig| {
        let stats = rig.world.resource::<StubStats>();
        stats.exterior_adopted + stats.re_home_adopted
    };
    let row = |rig: &Rig| {
        rig.world
            .resource::<AppliedSteps>()
            .is_applied(step.row.0, step.row.1)
    };
    let acked = |sent: &[(NodeId, MsgClass, Vec<u8>)]| orch_flows(sent).contains(&step.ack);
    rig.set_local_tick(COMES_AT);
    let sent = rig.tick(vec![step.step.clone(), step.step.clone()]);
    let first = (waits(&rig), asks(&sent, step.key));
    rig.set_local_tick(COMES_AT + 1);
    let sent = rig.tick(vec![]);
    let second = (waits(&rig), asks(&sent, step.key));
    rig.set_local_tick(end - 1);
    let _ = rig.tick(vec![]);
    let before = waits(&rig);
    rig.set_local_tick(end);
    let sent = rig.tick(vec![]);
    let at_the_end = (
        waits(&rig),
        rig.world.resource::<StubStats>().placing_steps_waited_out,
        landed(&rig),
        acked(&sent),
        row(&rig),
    );
    rig.set_local_tick(end + 1);
    let sent = rig.tick(vec![step.step.clone(), head(step.key, SHARD, step.fence)]);
    (
        [first, second],
        before,
        at_the_end,
        (landed(&rig), acked(&sent), row(&rig)),
    )
}

/// ★ G-PLACE-WAIT (the step 1 plan's §3.67 item 4; written before its run). A step that places a thing comes twice in one
/// delivery at the local tick 10, with no head, and W is 256 ticks. Required, all exact, for a hull's envelope and for a
/// player's re-home:
/// - at tick 10 one step waits and the shard asks for the head once; at tick 11 it waits on and the shard asks nothing;
/// - at tick 265 it still waits; at tick 266 it is gone, counted once, with nothing landed, no acknowledgement, no row;
/// - at tick 267 the step comes again with its head (a live saga sends its step again): it lands, acknowledged, its row
///   kept.
///
/// With W = 0 (disarmed, the unit rigs only) the step still waits at tick 2 570, and it lands at tick 2 571 as above. On
/// a star system's and a planet's shard kind, with equal readings (HR4).
///
/// Predicted: PASS.
#[test]
fn g_place_wait_a_step_with_no_head_leaves_after_w_ticks_counted() {
    let steps: [fn(EntityId) -> WaitingStep; 2] = [envelope_step, re_home_step];
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            steps.map(|of| wait_run(kind, WAIT_TICKS, COMES_AT + u64::from(WAIT_TICKS), of)),
            [(
                [(1, 1), (1, 0)],
                1,
                (0, 1, 0, false, false),
                (1, true, true),
            ); 2],
            "{kind:?}: a hull's envelope and a player's re-home leave after W ticks, counted, and land when sent again"
        );
        assert_eq!(
            steps.map(|of| wait_run(kind, 0, COMES_AT + 10 * u64::from(WAIT_TICKS), of)),
            [(
                [(1, 1), (1, 0)],
                1,
                (1, 0, 0, false, false),
                (1, true, true),
            ); 2],
            "{kind:?}: with W = 0 no step leaves by its wait"
        );
    }
}

/// A held envelope of the hand-over `transfer` at `fence`, as the book keeps it.
fn held_step(transfer: u128, fence: u64) -> PlacingStep {
    let entity = EntityId::pack(EntityKind::Ship, 1, 1, 0);
    PlacingStep::Arrival(Box::new(HeldArrival {
        transfer: TransferId(transfer),
        step_id: STUB_CROSSING_STEP,
        fence: Fence(fence),
        entity,
        to_realm: OWN_REALM,
        pose: hull_pose(300.0),
        spin: DVec3::ZERO,
        came: crate::stub::Handed {
            pose: hull_pose(300.0),
            spin: DVec3::ZERO,
            to: OWN_REALM,
        },
        state: hull_bytes(RealmId::Ship(entity)),
    }))
}

/// The directory's record that names `node` at `fence`.
fn record_of(node: NodeId, fence: u64) -> vd_wire::seams::directory::OwnerRecord {
    vd_wire::seams::directory::OwnerRecord {
        authority: AuthorityRef::Shard(node),
        fence: Fence(fence),
        lease_expires: UniverseTick(1_000),
        in_transfer: None,
    }
}

/// What G-PLACE-BOOK reads after two steps of one hull came, the first at tick 10 and the second at tick 20: the step
/// that waits (its hand-over and its fence), the steps refused, and the tick when the waiting step leaves with a wait of
/// 100 ticks.
fn book_after(first: PlacingStep, second: PlacingStep) -> (Option<(u128, u64)>, u64, u64) {
    let key = DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0));
    let filled = || {
        let mut book = PlacingSteps::default();
        let mut stats = StubStats::default();
        book.park(key, first.clone(), 10, &mut stats);
        book.park(key, second.clone(), 20, &mut stats);
        (book, stats.placing_steps_refused)
    };
    let (mut book, refused) = filled();
    let mut outbox = OutboundBox::default();
    let mut stats = StubStats::default();
    let leaves = (0..)
        .find(|now| {
            book.end_of_drain(*now, 100, ORCH, &mut stats, &mut outbox);
            book.is_empty()
        })
        .expect("a waiting step leaves");
    let (mut book, _) = filled();
    let waits = [7, 9]
        .into_iter()
        .find_map(|fence| book.decide(key, Some(&record_of(SHARD, fence)), SHARD, &mut stats))
        .map(|step| (step.transfer().0, step.fence().0));
    (waits, refused, leaves)
}

/// ★ G-PLACE-BOOK (the step 1 plan's §3.67 items 3 and 4; written before its run): which step the book keeps when two
/// steps of one hull wait, the first from tick 10 at fence 7 (or 9), the second from tick 20. Required, all exact (the
/// step that waits, the steps refused, the tick when it leaves with a wait of 100 ticks):
/// - (a) the same step again: it stays, nothing refused, and its wait still starts at tick 10;
/// - (b) a step of another hand-over at a smaller fence: the first stays, one refused, its wait from tick 10;
/// - (c) a step of another hand-over at a larger fence: the second takes the place, one refused, its wait from tick 20;
/// - (d) ★ the same hand-over at a larger fence (a saga's second re-home of one thing): as (c);
/// - (e) ★ ADDED with the cure, before its run: the same hand-over at a smaller fence: as (b).
///
/// Predicted on the book's first form: (a) to (c) PASS, (d) FAILS (the first form compares the hand-over alone, so the
/// old step stays, the new one is dropped, and nothing is counted). After the cure: PASS.
#[test]
fn g_place_book_the_newest_step_waits_and_a_second_delivery_keeps_its_wait() {
    assert_eq!(
        [
            book_after(held_step(61, 7), held_step(61, 7)),
            book_after(held_step(61, 9), held_step(62, 7)),
            book_after(held_step(61, 7), held_step(62, 9)),
            book_after(held_step(61, 7), held_step(61, 9)),
            book_after(held_step(61, 9), held_step(61, 7)),
        ],
        [
            (Some((61, 7)), 0, 110),
            (Some((61, 9)), 1, 110),
            (Some((62, 9)), 1, 120),
            (Some((61, 9)), 1, 120),
            (Some((61, 9)), 1, 110),
        ],
        "(a) the same step keeps its wait; (b) and (e) a smaller fence is refused; (c) and (d) a larger one takes the place"
    );
}

/// ★ G-PLACE-VERDICT (the step 1 plan's §3.67 item 4; written before its run): what a head says to a step at fence 7.
/// Predicted: PASS.
#[test]
fn g_place_verdict_only_this_shard_at_the_step_s_fence_applies_it() {
    let says = |record: Option<(NodeId, u64)>| {
        let record = record.map(|(node, fence)| record_of(node, fence));
        verdict(Fence(7), record.as_ref(), SHARD)
    };
    assert_eq!(
        [
            says(None),
            says(Some((SHARD, 9))),
            says(Some((ELSEWHERE, 9))),
            says(Some((ELSEWHERE, 7))),
            says(Some((SHARD, 7))),
            says(Some((SHARD, 6))),
            says(Some((ELSEWHERE, 6))),
        ],
        [
            Verdict::Refuse,
            Verdict::Refuse,
            Verdict::Refuse,
            Verdict::Refuse,
            Verdict::Apply,
            Verdict::Wait,
            Verdict::Wait,
        ],
        "no record, a newer fence, or another node at the step's fence refuses the step; an older head leaves it"
    );
}

/// ★ G-PLACE-LEASE (the step 1 plan's §3.67 items 2.4 and 4; written before its run): a player's re-home at fence 4 waits,
/// the shard loses its realm's lease, and the head names this shard at fence 4. Required: nothing lands, no
/// acknowledgement, `re_home_without_realm` 1, and the book is empty (the step leaves; a live saga sends it again). On a
/// star system's and a planet's shard kind, with equal readings (HR4).
///
/// Predicted: PASS.
#[test]
fn g_place_lease_a_decided_re_home_lands_nothing_where_the_realm_s_lease_is_gone() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = Rig::with_config_and_kind(config(), kind);
        rig.grant_realm();
        let key = DirectoryKey::Entity(SUBJECT);
        let _ = rig.tick(vec![re_home_msg(Fence(4), ELSEWHERE, key)]);
        let waited = rig.world.resource::<PlacingSteps>().len();
        rig.world.resource_mut::<RealmAuthority>().0 = None;
        let sent = rig.tick(vec![head(key, SHARD, Fence(4))]);
        let stats = rig.world.resource::<StubStats>();
        assert_eq!(
            (
                waited,
                rig.world.resource::<PlacingSteps>().len(),
                rig.world.resource::<Dots>().0.len(),
                orch_flows(&sent).contains(&re_home_ack(TransferId(7))),
                (stats.re_home_without_realm, stats.re_home_adopted),
            ),
            (1, 0, 0, false, (1, 0)),
            "{kind:?}: the re-home leaves the book, counted, and nothing lands"
        );
    }
}
