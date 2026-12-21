//! ★ F7-9, NO PASS OVER ALL AT EACH TICK (ruling PH75; the step 1 plan's §3.105): the copies that wait for the directory
//! ask at a retry interval from one index, and a tombstone leaves the book at the end of the rows' life. Each prediction
//! was written before its run (§3.105 item 4).
//!
//! **Example.** 500 players log in to the home planet at the start of a 2 s cut of the link between the planet's shard and
//! the orchestrator, and the retry interval is 10 ticks. The shard sends 5 000 asks in place of 50 000. 100 players come
//! back to System 7 from a galaxy whose links were cut, and the galaxy's 100 fenced copies leave 256 ticks later.

use super::*;

/// Another node: the one that holds the thing after it left this shard.
const ELSEWHERE: NodeId = NodeId(77);

/// The retry interval of the gates that arm one (ticks).
const RETRY: u64 = 10;

/// The asks of the directory for things that the shard sent to the orchestrator: (the grants, the head reads, the
/// revokes), each with its thing.
fn entity_asks(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> [Vec<EntityId>; 3] {
    let mut asks: [Vec<EntityId>; 3] = Default::default();
    for flow in to_orch(sent) {
        let InterShardFlow::Directory(op) = flow else {
            continue;
        };
        match op {
            DirectoryOp::LeaseGrant {
                key: DirectoryKey::Entity(entity),
                ..
            } => asks[0].push(entity),
            DirectoryOp::HeadRead {
                key: DirectoryKey::Entity(entity),
            } => asks[1].push(entity),
            DirectoryOp::LeaseRevoke {
                key: DirectoryKey::Entity(entity),
                ..
            } => asks[2].push(entity),
            _ => {}
        }
    }
    asks
}

/// The login of `session` through the rig's gateway.
fn attach_of(session: SessionId) -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::AttachSession {
            session,
            fence: Fence(1),
            account: AccountId(5),
            spawn: None,
        },
    )
}

/// The directory's head of `entity` with no record (a revoke that is recorded).
fn no_record(entity: EntityId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(entity),
            record: None,
        }),
    )
}

/// One tick of `rig` at the local tick `now`, with `inbound`.
fn at(rig: &mut Rig, now: u64, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    rig.set_local_tick(now);
    rig.tick(inbound)
}

/// ★ G-ASK-CADENCE (§3.105 gate 1; written before its run): 100 logins wait for their grants, and no answer comes for
/// 100 ticks; the retry interval is 10 ticks. Required: each copy asks in its first tick, and the shard sends 1 000 asks
/// in the 100 ticks (the first tick's 100, then 100 at each tenth tick). Predicted on `29904abd` with the scaffold:
/// FAILS (10 000 asks: one for each copy at each tick).
#[test]
fn g_ask_cadence_a_hundred_waiting_logins_ask_once_a_retry_interval() {
    let mut rig = Rig::with_config(StubConfig {
        realm_recheck_interval: RETRY,
        ..config()
    });
    rig.grant_realm();
    let mut logins: Vec<Inbound> = (1..=100u64)
        .map(|n| attach_of(SessionId(u128::from(n))))
        .collect();
    let mut first_tick = BTreeSet::new();
    let mut total = 0;
    for now in 1..=100u64 {
        let [grants, _, _] = entity_asks(&at(&mut rig, now, std::mem::take(&mut logins)));
        total += grants.len();
        if now == 1 {
            first_tick.extend(grants);
        }
    }
    assert_eq!(
        (first_tick.len(), total),
        (100, 1_000),
        "(the copies that asked in their first tick, the asks in 100 ticks)"
    );
}

/// ★ G-ASK-INDEX (§3.105 gate 2, RESTATED before its run; written before its run): after each tick each waiting copy of
/// the book is in the index, and an entry whose copy waits no more leaves at its next due pass (the retry interval 10
/// ticks). Two logins at tick 1 (they join); the grant of the first one at tick 2 (its entry leaves at its due pass, by
/// tick 12); its log-out at tick 13 (it joins again); the log-out's head with no record at tick 15 (its entry leaves at
/// its due pass, by tick 25). The second login waits throughout. Required: (each waiting copy indexed after each tick,
/// the first indexed after tick 12, after tick 13, after tick 25) = (true, false, true, false). Predicted on `29904abd`
/// with the scaffold: FAILS (no copy is in the index: (false, false, false, false)).
#[test]
fn g_ask_index_a_waiting_copy_is_indexed_and_leaves_the_index_at_its_due_pass() {
    let mut rig = Rig::with_config(StubConfig {
        realm_recheck_interval: RETRY,
        ..config()
    });
    rig.grant_realm();
    let (first, second) = (SessionId(1), SessionId(2));
    let mut all_indexed = true;
    let mut indexed_after = BTreeMap::new();
    let mut entity = None;
    for now in 1..=25u64 {
        let inbound = match now {
            1 => vec![attach_of(first), attach_of(second)],
            2 => {
                let thing = rig.world.resource::<Dots>().0[&first].entity;
                let _ = entity.insert(thing);
                vec![head(DirectoryKey::Entity(thing), SHARD, Fence(1))]
            }
            13 => vec![wire_msg(
                GATEWAY,
                MsgClass::Control,
                &GatewayToShard::DetachSession {
                    session: first,
                    fence: Fence(1),
                },
            )],
            15 => vec![no_record(entity.expect("the first login's thing"))],
            _ => Vec::new(),
        };
        let _ = at(&mut rig, now, inbound);
        let dots = rig.world.resource::<Dots>();
        all_indexed &= dots.waiting_copies_are_indexed();
        let _ = indexed_after.insert(now, dots.is_in_wait_index(first));
    }
    assert_eq!(
        (
            all_indexed,
            indexed_after[&12],
            indexed_after[&13],
            indexed_after[&25]
        ),
        (true, false, true, false),
        "(each waiting copy indexed after each tick, the first login's entry after its grant's due pass, after its \
         log-out, after its revoke's due pass)"
    );
}

/// ★ G-ASK-AT-EACH-TICK (§3.105 gate 3; written before its run): with a retry interval of 0, a waiting copy asks at each
/// tick, as before F7-9. A login at tick 1 and an input slot at tick 1, no answer for 10 ticks. Required: (the login's
/// grants, the slot's head reads) = (10, 9): the login asks at tick 1 and at each tick after it; the slot asks at each
/// tick after the one that made it. Predicted: PASSES before and after the build.
#[test]
fn g_ask_at_each_tick_a_retry_interval_of_0_asks_at_each_tick() {
    let mut rig = Rig::new();
    rig.grant_realm();
    let (mut grants, mut reads) = (0, 0);
    for now in 1..=10u64 {
        let inbound = if now == 1 {
            vec![
                attach_of(SessionId(1)),
                open_input_slot(SessionId(2), GATEWAY, 5),
            ]
        } else {
            Vec::new()
        };
        let [granted, read, _] = entity_asks(&at(&mut rig, now, inbound));
        grants += granted.len();
        reads += read.iter().filter(|e| **e == SUBJECT).count();
    }
    assert_eq!(
        (grants, reads),
        (10, 9),
        "(the login's grants, the slot's head reads)"
    );
}

/// One message of a gate's fixture, made from what the rig holds before its tick.
type Step = Box<dyn Fn(&Rig) -> Inbound>;

/// The messages that make the player's copy here by the hand-over with id 7 at fence 2: the input slot, the grant, the
/// crossing and the promote, as one lane delivers them (as F7-4's gates make it).
fn promoted_here() -> Vec<Step> {
    vec![
        Box::new(|_| open_input_slot(SESSION, GATEWAY, 5)),
        Box::new(|_| adopted_head(Fence(2))),
        Box::new(|_| crossing_msg(TransferId(7), Fence(2), crossing_pose())),
        Box::new(|_| promote_msg(Fence(2), NodeId(99))),
    ]
}

/// The messages that make a login's copy owned here at fence 1: the attach, then the grant of its thing.
fn granted_login() -> Vec<Step> {
    vec![
        Box::new(|_| attach_of(SESSION)),
        Box::new(|rig| head(DirectoryKey::Entity(login_thing(rig)), SHARD, Fence(1))),
    ]
}

/// Whether the rig's book holds a copy of `entity`, and whether that copy simulates.
fn copy_of(rig: &Rig, entity: EntityId) -> (bool, bool) {
    rig.world
        .resource::<Dots>()
        .0
        .values()
        .find(|d| d.entity == entity)
        .map_or((false, false), |d| (true, d.authority.simulates()))
}

/// What a tombstone gate reads: (the copy is in the book at the last tick of its life, at the tick after it, the shard
/// told its gateway that the session detached, the tombstones that left).
type TombReading = (bool, bool, bool, u64);

/// A tombstone gate's run on a shard of the kind `kind` with the rows' life W ([`WAIT_TICKS`]): each of `before` in a
/// tick of its own, then `fence` (the message that makes the copy of `entity` a tombstone, or not), then W - 1 ticks with
/// `later` at the 10th of them, then one tick more.
fn tomb_run(
    kind: NodeKind,
    before: Vec<Step>,
    latch: Option<TransferId>,
    fence: impl Fn(&Rig) -> Inbound,
    later: Vec<Inbound>,
    entity: impl Fn(&Rig) -> EntityId,
) -> (TombReading, bool) {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            rows_life_ticks: WAIT_TICKS,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    let mut now = 1;
    for step in before {
        now += 1;
        let message = step(&rig);
        let _ = at(&mut rig, now, vec![message]);
    }
    let thing = entity(&rig);
    if let Some(transfer) = latch {
        let _ = rig
            .world
            .resource_mut::<RequestInFlight>()
            .0
            .insert(thing, transfer);
    }
    now += 1;
    let fenced_at = now;
    let message = fence(&rig);
    let mut detached = gw_replies(&at(&mut rig, now, vec![message]))
        .contains(&ShardToGateway::SessionDetached { session: SESSION });
    let mut later = Some(later);
    for tick in fenced_at + 1..fenced_at + u64::from(WAIT_TICKS) {
        let inbound = if tick == fenced_at + 10 {
            later.take().unwrap_or_default()
        } else {
            Vec::new()
        };
        detached |= gw_replies(&at(&mut rig, tick, inbound))
            .contains(&ShardToGateway::SessionDetached { session: SESSION });
    }
    let (there_before, _) = copy_of(&rig, thing);
    detached |= gw_replies(&at(&mut rig, fenced_at + u64::from(WAIT_TICKS), Vec::new()))
        .contains(&ShardToGateway::SessionDetached { session: SESSION });
    let (there_after, simulates) = copy_of(&rig, thing);
    (
        (
            there_before,
            there_after,
            detached,
            rig.world.resource::<StubStats>().tombstones_ended,
        ),
        simulates,
    )
}

/// ★ G-TOMB-STALE (§3.105 gate 4; written before its run): the player's copy is owned here at fence 2, and the head of
/// another holder at fence 3 comes; F7-4's stale rule fences the copy. Required on a star system's and a planet's shard
/// kind with equal readings (HR4): the copy is here at the last tick of W, it leaves at W after the fence, no word goes
/// to its gateway, and one tombstone left: (true, false, false, 1). Predicted on `29904abd` with the scaffold: FAILS (it
/// stays: (true, true, false, 0)).
#[test]
fn g_tomb_stale_a_copy_that_the_stale_rule_fenced_leaves_at_the_end_of_the_rows_life() {
    let readings = [system_kind(), planet_kind()].map(|kind| {
        tomb_run(
            kind,
            promoted_here(),
            None,
            |_| head(DirectoryKey::Entity(SUBJECT), ELSEWHERE, Fence(3)),
            Vec::new(),
            |_| SUBJECT,
        )
        .0
    });
    assert_eq!(
        readings,
        [(true, false, false, 1); 2],
        "(a star system's shard kind, a planet's) x (here at the last tick of W, here after W, a detach to the gateway, \
         the tombstones that left)"
    );
}

/// The directory's head of `entity` that names `node` at `fence`, with the key locked by the hand-over `transfer`: a
/// crossing of the thing is in flight, and its commit has not cleared the lock.
fn locked_head(entity: EntityId, node: NodeId, fence: Fence, transfer: TransferId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(entity),
            record: Some(vd_wire::seams::directory::OwnerRecord {
                authority: AuthorityRef::Shard(node),
                fence,
                lease_expires: UniverseTick(1_000),
                in_transfer: Some(transfer),
            }),
        }),
    )
}

/// The head that a case of G-TOMB-SLOT gives to the slot, and the head that it gives 10 ticks later, if any.
type SlotCase = (fn() -> Inbound, Option<fn() -> Inbound>);

/// ★ G-TOMB-SLOT (§3.105 gate 5; cases (a) and (b) written before their run; ★ cases (c) and (d) ADDED after the build's
/// first runs, before their run, by item 9's correction A): an input slot of the player, then the head of the player's
/// key. Four cases on a star system's and a planet's shard kind with equal readings (HR4): (a) the head names another
/// holder at fence 3: the slot leaves W ticks after that head, (true, false); (b) the head names this shard at fence 3:
/// the slot is granted and stays, (true, true); (c) the head names another holder at fence 3 with the key locked by a
/// hand-over (the slot is the destination copy of a crossing before its commit): the slot stays, (true, true); (d) the
/// head of (a), and 10 ticks later the head of (c) (a new hand-over of the thing locked its key): the slot stays,
/// (true, true). Predicted on `29904abd` with the scaffold: (a) FAILS (it stays), (b) PASSES. Predicted on the build
/// before correction A: (a) and (b) PASS, (c) and (d) FAIL ((true, false): the slot leaves at W).
#[test]
fn g_tomb_slot_an_input_slot_whose_head_names_another_holder_leaves_at_the_end_of_the_rows_life() {
    let elsewhere: fn() -> Inbound = || head(DirectoryKey::Entity(SUBJECT), ELSEWHERE, Fence(3));
    let here: fn() -> Inbound = || head(DirectoryKey::Entity(SUBJECT), SHARD, Fence(3));
    let locked: fn() -> Inbound = || locked_head(SUBJECT, ELSEWHERE, Fence(3), TransferId(7));
    let cases: [SlotCase; 4] = [
        (elsewhere, None),
        (here, None),
        (locked, None),
        (elsewhere, Some(locked)),
    ];
    let readings = [system_kind(), planet_kind()].map(|kind| {
        cases.map(|(first, then)| {
            let ((before, after, _, _), _) = tomb_run(
                kind,
                vec![Box::new(|_: &Rig| open_input_slot(SESSION, GATEWAY, 5)) as Step],
                None,
                move |_| first(),
                then.map(|later| vec![later()]).unwrap_or_default(),
                |_| SUBJECT,
            );
            (before, after)
        })
    });
    assert_eq!(
        readings,
        [[(true, false), (true, true), (true, true), (true, true)]; 2],
        "(a star system's shard kind, a planet's) x ((a) another holder, (b) this shard, (c) another holder with the key \
         locked, (d) (a) then (c)) x (here at the last tick of W, here after W)"
    );
}

/// The order to demote `entity` at `new_owner_fence` in the hand-over `transfer`.
fn order_of(entity: EntityId, transfer: TransferId, new_owner_fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer,
            subject: DirectoryKey::Entity(entity),
            new_owner_fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// The thing of the rig's login copy ([`SESSION`]).
fn login_thing(rig: &Rig) -> EntityId {
    rig.world.resource::<Dots>().0[&SESSION].entity
}

/// ★ G-TOMB-FORMER (§3.105 gate 6; written before its run): two orders to demote, on a star system's and a planet's shard
/// kind with equal readings (HR4). (a) A FORMER HOLDER: the hand-over 7 promoted the player's copy here at fence 2, and
/// its order at fence 3 comes with no crossing of the player in flight here (F6-1's order to a former holder): the copy
/// leaves at W, (true, false). (b) THE SOURCE: the player logged in here, its crossing 9 is in flight here, and the order
/// of that crossing at fence 2 comes: the copy is the seam copy, and it does not leave by this rule, (true, true).
/// Predicted on `29904abd` with the scaffold: (a) FAILS (it stays), (b) PASSES.
#[test]
fn g_tomb_former_a_former_holder_s_copy_leaves_and_the_source_s_seam_copy_stays() {
    let readings = [system_kind(), planet_kind()].map(|kind| {
        let ((former_before, former_after, _, _), _) = tomb_run(
            kind,
            promoted_here(),
            None,
            |_| order_of(SUBJECT, TransferId(7), Fence(3)),
            Vec::new(),
            |_| SUBJECT,
        );
        let ((source_before, source_after, _, _), _) = tomb_run(
            kind,
            granted_login(),
            Some(TransferId(9)),
            |rig| order_of(login_thing(rig), TransferId(9), Fence(2)),
            Vec::new(),
            login_thing,
        );
        [(former_before, former_after), (source_before, source_after)]
    });
    assert_eq!(
        readings,
        [[(true, false), (true, true)]; 2],
        "(a star system's shard kind, a planet's) x ((a) a former holder, (b) the source) x (here at the last tick of W, \
         here after W)"
    );
}

/// ★ G-TOMB-REVIVED (§3.105 gate 7; written before its run): the copy of G-TOMB-STALE, and 10 ticks after the stale rule
/// fenced it, a re-home lands the player on it again at fence 4. Required on a star system's and a planet's shard kind
/// with equal readings (HR4): the copy is here after W and simulates, no tombstone left: ((true, true, false, 0), true).
/// Predicted: PASSES before and after the build.
#[test]
fn g_tomb_revived_a_tombstone_that_a_later_step_makes_live_again_stays() {
    let readings = [system_kind(), planet_kind()].map(|kind| {
        tomb_run(
            kind,
            promoted_here(),
            None,
            |_| head(DirectoryKey::Entity(SUBJECT), ELSEWHERE, Fence(3)),
            re_home_and_head(Fence(4), ELSEWHERE, DirectoryKey::Entity(SUBJECT)),
            |_| SUBJECT,
        )
    });
    assert_eq!(
        readings,
        [((true, true, false, 0), true); 2],
        "(a star system's shard kind, a planet's) x ((here at the last tick of W, here after W, a detach, the \
         tombstones that left), the copy simulates after W)"
    );
}

/// The median of one run's times, µs.
fn median_us(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// ★ G-ASK-COST (§3.105 item 4, the cost; a release build on this Mac; written before its run): the shard's pass of its
/// asks (`request_pending_grants` alone) with 10 000 granted copies and none waiting, five runs of 1 000 passes; each
/// reading the median of a run, µs. PREDICTED: on `29904abd` with the scaffold 10 to 50 µs (the walk of the book); after
/// the build at most 1 µs.
/// `cargo test --release -p vd-sim --lib g_ask_cost -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn g_ask_cost_the_pass_of_the_asks_reads_no_copy_that_does_not_wait() {
    let mut medians = Vec::new();
    for _ in 0..5 {
        let mut rig = Rig::new();
        rig.grant_realm();
        for n in 1..=10_000u64 {
            insert_owned_dot(
                &mut rig,
                SessionId(u128::from(n)),
                EntityId::pack(EntityKind::Player, 9, n, 1),
                DVec3::ZERO,
            );
        }
        // One schedule for each rig: a system runs only on the world it was made for.
        let mut schedule = Schedule::default();
        schedule.add_systems(crate::stub::realm_head::request_pending_grants);
        let mut times = Vec::with_capacity(1_000);
        for now in 0..1_000u64 {
            rig.set_local_tick(now + 2);
            let start = std::time::Instant::now();
            schedule.run(&mut rig.world);
            times.push(start.elapsed().as_secs_f64() * 1.0e6);
            rig.world.resource_mut::<OutboundBox>().0.clear();
        }
        medians.push(median_us(times));
    }
    println!(
        "G-ASK-COST: the pass of the asks beside 10 000 granted copies, µs a pass (five runs): {medians:?}"
    );
}
