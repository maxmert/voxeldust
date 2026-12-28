//! THE INTEREST (D-9, foundation slice 2): a client's bytes grow with its neighbours, never with
//! the realm's population. The pure plan is pinned first; then the emission is driven through the
//! real shard schedule with real attaches, and every body, recipient and notice is read back.

use super::*;
use crate::stub::interest::{
    CellKey, InterestHeld, InterestRule, Observer, PlacedRow, cell_of, cell_steps, interest_rule,
    plan_interest, take_steps,
};
use std::collections::{BTreeMap, BTreeSet};

// ---- the pure plan --------------------------------------------------------------------------

#[test]
fn a_cube_key_floors_toward_minus_infinity_and_steps_are_the_largest_axis_difference() {
    assert_eq!(
        cell_of(DVec3::new(0.5, -0.5, 99.0), 10.0),
        CellKey(0, -1, 9)
    );
    assert_eq!(
        cell_of(DVec3::new(-0.0, 10.0, -10.0), 10.0),
        CellKey(0, 1, -1)
    );
    assert_eq!(cell_steps(CellKey(0, 0, 0), CellKey(2, -1, 1)), 2);
    assert_eq!(cell_steps(CellKey(5, 5, 5), CellKey(5, 5, 5)), 0);
    assert_eq!(cell_steps(CellKey(0, 0, 0), CellKey(0, 0, -7)), 7);
}

#[test]
fn the_rule_is_one_reach_of_the_largest_look_and_a_horizon_of_buffer_plus_tick() {
    let rule = interest_rule(0.5, 0.05);
    let expected =
        vd_core::geometry::visibility_reach_m(0.5, vd_core::geometry::drawable_theta_min_rad());
    assert_eq!(rule.side_m, expected);
    assert!(
        (rule.side_m - 869.1).abs() < 1.0,
        "a one-metre figure is one pixel at ~869 m: {}",
        rule.side_m
    );
    assert!((rule.horizon_s - 0.17).abs() < 1e-12);
    // A standing crowd takes one step; a closing speed that covers half a cube in the horizon
    // takes one more; a kilometre a second, each way, takes one more too (340 m in the horizon).
    assert_eq!(take_steps(rule, 0.0), 1);
    assert_eq!(take_steps(rule, rule.side_m * 0.5 / rule.horizon_s), 2);
    assert_eq!(take_steps(rule, 2000.0), 2);
}

fn obs(session: u64, cell: CellKey) -> Observer {
    Observer {
        session: SessionId(u128::from(session)),
        gateway: GATEWAY,
        cell,
        speed_mps: 0.0,
    }
}

fn row(entity: u64, cell: CellKey) -> PlacedRow {
    PlacedRow {
        entity: EntityId(u128::from(entity)),
        cell,
        speed_mps: 0.0,
    }
}

const RULE: InterestRule = InterestRule {
    side_m: 100.0,
    horizon_s: 0.17,
};

/// The figures that `session` was shown in the last tick: the ones in the cubes that it held.
fn shown(held: &InterestHeld, session: SessionId) -> BTreeSet<EntityId> {
    let is_held = |cell: &CellKey| held.cubes[&session].contains(cell);
    let stood = held.stood.iter().filter(|(_, cell)| is_held(cell));
    stood.map(|(entity, _)| *entity).collect()
}

/// ★ THE PLAN AS IT WAS BEFORE F8-16c, with the set of all shown figures for each observer: the specification of the hold.
fn by_figures(
    observers: &[Observer],
    rows: &[PlacedRow],
    shown: &mut BTreeMap<SessionId, BTreeSet<EntityId>>,
) -> BTreeMap<CellKey, Vec<SessionId>> {
    let mut cells: BTreeMap<CellKey, Vec<EntityId>> = BTreeMap::new();
    let mut fastest_row = 0.0_f64;
    for row in rows {
        cells.entry(row.cell).or_default().push(row.entity);
        fastest_row = fastest_row.max(row.speed_mps);
    }
    let last = std::mem::take(shown);
    let nobody = BTreeSet::new();
    let mut recipients: BTreeMap<CellKey, Vec<SessionId>> = BTreeMap::new();
    for obs in observers {
        let take = take_steps(RULE, obs.speed_mps + fastest_row);
        let was = last.get(&obs.session).unwrap_or(&nobody);
        let now = shown.entry(obs.session).or_default();
        for (cell, stand) in &cells {
            let steps = cell_steps(*cell, obs.cell);
            let is_kept = (steps <= take + 1) & stand.iter().any(|e| was.contains(e));
            if (steps <= take) | is_kept {
                now.extend(stand);
                recipients.entry(*cell).or_default().push(obs.session);
            }
        }
    }
    recipients
}

/// ★ G-SAME-PLAN (F8-16c, rule B-2; ruling PH83; the step 1 plan's §3.125; written before its run): the hold by cubes is the hold by
/// figures. In two hundred stories twelve figures and six observers walk, fly, leave and come back for eighty ticks, and
/// each tick names the same observers for each cube. PREDICTED: passes.
#[test]
fn g_same_plan_the_hold_by_cubes_is_the_hold_by_figures() {
    let mut kept = 0;
    for story in 1..=200_u64 {
        let mut seed = story;
        let mut draw = |most: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % most
        };
        let mut places: Vec<(i64, i64)> = (0..18)
            .map(|_| (draw(9) as i64 - 4, draw(3) as i64 - 1))
            .collect();
        let (mut held, mut figures) = (InterestHeld::default(), BTreeMap::new());
        for tick in 0..80 {
            for (x, y) in &mut places {
                *x += [-1, 0, 0, 0, 1][draw(5) as usize];
                *y += [-1, 0, 0, 0, 0, 0, 1][draw(7) as usize];
            }
            let cell = |(x, y): (i64, i64)| CellKey(x, y, 0);
            let mut rows: Vec<PlacedRow> = Vec::new();
            let mut observers: Vec<Observer> = Vec::new();
            for (nth, place) in (0..).zip(&places) {
                let (is_away, speed_mps) =
                    (draw(12) == 0, [0.0, 0.0, 0.0, 700.0][draw(4) as usize]);
                let figure = PlacedRow {
                    speed_mps: speed_mps * f64::from(u8::from(nth == 0)),
                    ..row(nth, cell(*place))
                };
                let observer = Observer {
                    speed_mps,
                    ..obs(nth, cell(*place))
                };
                (!is_away & (nth < 12)).then(|| rows.push(figure));
                (!is_away & (nth >= 12)).then(|| observers.push(observer));
            }
            let plan = plan_interest(RULE, &observers, &rows, &mut held);
            let said = by_figures(&observers, &rows, &mut figures);
            assert_eq!(plan.recipients, said, "story {story}, tick {tick}");
            kept += plan.recipients.values().map(Vec::len).sum::<usize>();
        }
    }
    assert!(kept > 50_000, "the stories hold cubes: {kept}");
}

/// ★ G-TURNS (F8-16c, rule B-1; ruling PH83; the step 1 plan's §3.125; written before its code): a line that is full carries only one
/// part of each tick's order, always at the same place of it. Required: each body comes within three seconds (60 ticks at
/// 20 a second) also where the line carries one in twenty, so no cube is out for the five seconds after which a client
/// takes its figures for gone. For each number of bodies up to four hundred, and at three places of the order.
///
/// PREDICTED on the text before: FAILS (with one order for ever the other bodies never come). With the turn: 5, 13, 34 and
/// 55 ticks at the most for a half, a fifth, a tenth and a twentieth.
#[test]
fn g_turns_a_line_that_is_full_starves_no_cube() {
    let longest_wait = |bodies: usize, share: usize, at: usize| {
        let carries = (bodies / share).max(1);
        let mut came = vec![0_u64; bodies];
        let mut longest = 0;
        for tick in 1..=600_u64 {
            for place in at * bodies / 3..at * bodies / 3 + carries {
                let body = (crate::stub::interest::first_body(tick, bodies) + place) % bodies;
                longest = longest.max(tick - came[body]);
                came[body] = tick;
            }
        }
        came.iter().map(|tick| 600 - tick).fold(longest, u64::max)
    };
    for (share, most) in [(2, 5), (5, 13), (10, 34), (20, 55)] {
        let bodies = (share..=400).flat_map(|bodies| [0, 1, 2].map(|at| (bodies, at)));
        let waits = bodies.map(|(bodies, at)| longest_wait(bodies, share, at));
        assert_eq!(waits.max(), Some(most), "one in {share}");
    }
    assert_eq!(crate::stub::interest::first_body(7, 0), 0, "nobody is here");
}

#[test]
fn the_plan_takes_the_cubes_within_one_step_and_names_each_cubes_holders() {
    let mut held = InterestHeld::default();
    let observers = [obs(1, CellKey(0, 0, 0)), obs(2, CellKey(5, 0, 0))];
    let rows = [
        row(11, CellKey(0, 0, 0)),
        row(12, CellKey(1, 1, 0)),
        row(13, CellKey(2, 0, 0)),
        row(21, CellKey(5, 0, 0)),
    ];
    let plan = plan_interest(RULE, &observers, &rows, &mut held);
    let s1 = SessionId(1);
    let s2 = SessionId(2);
    let recipients: BTreeMap<CellKey, Vec<SessionId>> = [
        (CellKey(0, 0, 0), vec![s1]),
        (CellKey(1, 1, 0), vec![s1]),
        (CellKey(5, 0, 0), vec![s2]),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        plan.recipients, recipients,
        "the cube two steps out is not taken"
    );
    let first = [EntityId(11), EntityId(12)].into_iter().collect();
    assert_eq!(shown(&held, s1), first);
    assert_eq!(shown(&held, s2), [EntityId(21)].into_iter().collect());
}

#[test]
fn a_held_cube_is_kept_one_step_further_out_and_dropped_past_that() {
    let mut held = InterestHeld::default();
    let a = SessionId(1);
    // Tick 1: the row is one step away — taken.
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(9, CellKey(1, 0, 0))],
        &mut held,
    );
    assert_eq!(plan.recipients.len(), 1);
    // Tick 2: two steps away — outside the take, inside the drop: still held.
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(9, CellKey(2, 0, 0))],
        &mut held,
    );
    assert_eq!(plan.recipients.get(&CellKey(2, 0, 0)), Some(&vec![a]));
    // Tick 3: three steps — dropped.
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(9, CellKey(3, 0, 0))],
        &mut held,
    );
    assert!(plan.recipients.is_empty());
    // Tick 4: two steps again. It was not shown in the last tick, so it is not taken before it comes one step nearer.
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(9, CellKey(2, 0, 0))],
        &mut held,
    );
    assert!(plan.recipients.is_empty());
    // Tick 5: the row returns — shown again.
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(9, CellKey(0, 0, 0))],
        &mut held,
    );
    assert_eq!(plan.recipients.get(&CellKey(0, 0, 0)), Some(&vec![a]));
    // A stranger standing two steps out beside nobody shown before is NOT taken: the keep is for
    // a figure the observer was shown, never a free extra step for everybody.
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(9, CellKey(0, 0, 0)), row(10, CellKey(2, 0, 0))],
        &mut held,
    );
    assert_eq!(plan.recipients.get(&CellKey(2, 0, 0)), None);
    assert_eq!(shown(&held, a), [EntityId(9)].into_iter().collect());
}

#[test]
fn an_observer_that_left_takes_its_hold_with_it_and_a_fast_row_widens_every_take() {
    let mut held = InterestHeld::default();
    let _ = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0)), obs(2, CellKey(9, 9, 9))],
        &[row(1, CellKey(0, 0, 0))],
        &mut held,
    );
    assert_eq!(held.cubes.len(), 2);
    // Observer 2 is gone; its hold goes with it.
    let _ = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(1, CellKey(0, 0, 0))],
        &mut held,
    );
    assert_eq!(held.cubes.len(), 1);
    // A row closing at 2 km/s is taken from four cubes further out than a standing one.
    let fast = PlacedRow {
        entity: EntityId(7u128),
        cell: CellKey(4, 0, 0),
        speed_mps: 2000.0,
    };
    let plan = plan_interest(
        RULE,
        &[obs(1, CellKey(0, 0, 0))],
        &[row(1, CellKey(0, 0, 0)), fast],
        &mut held,
    );
    assert_eq!(
        plan.recipients.get(&CellKey(4, 0, 0)),
        Some(&vec![SessionId(1)]),
        "take = 1 + ceil(2000 * 0.17 / 100) = 5 steps"
    );
}

// ---- the emission through the real schedule ------------------------------------------------

/// What one tick sent: `(to, class, bytes)` per frame.
type Sent = Vec<(NodeId, MsgClass, Vec<u8>)>;

const SESSION_B: SessionId = SessionId(2);

fn at(m: DVec3) -> StampedPose {
    StampedPose::at_rest(config().frame, m, UniverseTick(100))
}

/// A rig whose shard has a region of its own (root ⊃ own), so it speaks in its own frame and every
/// occupant's row is PLACED in it — the production shape; a bare rig has no frame and every row is
/// foreign-labelled.
fn planted_rig() -> Rig {
    let mut rig = Rig::new();
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region()]);
    rig
}

/// Log two occupants in at the given positions (the full attach flow each), then run one quiet
/// tick and return what left toward the gateway.
fn two_occupants(a: DVec3, b: DVec3) -> (Rig, Vec<(NodeId, MsgClass, Vec<u8>)>) {
    let mut rig = planted_rig();
    rig.grant_realm();
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(at(a)));
    let _ = rig.confirm_entity_grant(SESSION);
    let _ = rig.attach_request_with(SESSION_B, GATEWAY, Some(at(b)));
    let _ = rig.confirm_entity_grant(SESSION_B);
    let sent = rig.tick(vec![]);
    (rig, sent)
}

/// The interest counters, read as a snapshot so a test can diff ONE tick (the attach ticks emit
/// bodies of their own).
fn counters(rig: &Rig) -> (u64, u64) {
    let s = rig.world.resource::<StubStats>();
    (s.interest_bodies, s.interest_rows_shipped)
}

/// One quiet tick and the counters it added.
fn quiet_tick(rig: &mut Rig) -> (Sent, (u64, u64)) {
    let before = counters(rig);
    let sent = rig.tick(vec![]);
    let after = counters(rig);
    (sent, (after.0 - before.0, after.1 - before.1))
}

/// Every snapshot-class envelope that left toward the gateway this tick.
fn bodies(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<ShardToGateway> {
    sent.iter()
        .filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Snapshot))
        .map(|(_, _, bytes)| postcard::from_bytes(bytes).expect("envelope"))
        .collect()
}

/// The rows delivered to each session this tick: a `Frame` reaches every session the shard holds
/// (the gateway fans it to every subscriber); a `FrameFor` reaches the sessions it names.
fn rows_per_session(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    all: &[SessionId],
) -> BTreeMap<SessionId, Vec<EntityId>> {
    let mut out: BTreeMap<SessionId, Vec<EntityId>> = BTreeMap::new();
    for body in bodies(sent) {
        let (recipients, bytes) = match body {
            ShardToGateway::Frame { snapshot_bytes, .. } => (all.to_vec(), snapshot_bytes),
            ShardToGateway::FrameFor {
                recipients,
                snapshot_bytes,
                ..
            } => (recipients, snapshot_bytes),
            other => panic!("a snapshot-class envelope is a body, got {other:?}"),
        };
        let snap: SnapshotDatagram = postcard::from_bytes(&bytes).expect("snapshot");
        for s in recipients {
            out.entry(s)
                .or_default()
                .extend(snap.entities.iter().map(|e| e.entity));
        }
    }
    out
}

fn notices(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<(SessionId, EntityId)> {
    gw_replies(sent)
        .into_iter()
        .filter_map(|m| match m {
            ShardToGateway::EntityOutOfInterest {
                session, entity, ..
            } => Some((session, entity)),
            _ => None,
        })
        .collect()
}

/// Entity ids are minted, not ordered by session: compare row sets sorted.
fn sorted(mut v: Vec<EntityId>) -> Vec<EntityId> {
    v.sort();
    v
}

fn entity_of(rig: &Rig, session: SessionId) -> EntityId {
    rig.world.resource::<Dots>().0[&session].entity
}

#[test]
fn two_neighbours_share_one_whole_realm_body_and_two_strangers_each_get_their_own() {
    // Ten metres apart: one cube or two adjacent ones, every observer holds them all, so the body
    // rides the whole-realm arm — exactly what a lone pilot's shard sent before this slice.
    let (rig, sent) = two_occupants(DVec3::ZERO, DVec3::new(10.0, 0.0, 0.0));
    let (ea, eb) = (entity_of(&rig, SESSION), entity_of(&rig, SESSION_B));
    let per = rows_per_session(&sent, &[SESSION, SESSION_B]);
    assert_eq!(sorted(per[&SESSION].clone()), sorted(vec![ea, eb]));
    assert_eq!(sorted(per[&SESSION_B].clone()), sorted(vec![ea, eb]));
    assert!(
        bodies(&sent)
            .iter()
            .all(|b| matches!(b, ShardToGateway::Frame { .. })),
        "a body every observer holds is the whole-realm arm"
    );
    assert!(notices(&sent).is_empty());
    let mut rig = rig;
    let (_, (bodies_n, rows_n)) = quiet_tick(&mut rig);
    assert_eq!(
        (bodies_n, rows_n),
        (1, 4),
        "one body, 2 rows × 2 recipients"
    );
    assert_eq!(
        rig.world.resource::<StubStats>().interest_rule_reset,
        1,
        "the first tick sets the cube side"
    );

    // Ten kilometres apart: eleven cubes between them, so each observer receives its own row only,
    // in a body that names it and nobody else.
    let (rig, sent) = two_occupants(DVec3::ZERO, DVec3::new(10_000.0, 0.0, 0.0));
    let (ea, eb) = (entity_of(&rig, SESSION), entity_of(&rig, SESSION_B));
    let per = rows_per_session(&sent, &[SESSION, SESSION_B]);
    assert_eq!(per[&SESSION], vec![ea]);
    assert_eq!(per[&SESSION_B], vec![eb]);
    let named: Vec<Vec<SessionId>> = bodies(&sent)
        .into_iter()
        .filter_map(|b| match b {
            ShardToGateway::FrameFor { recipients, .. } => Some(recipients),
            _ => None,
        })
        .collect();
    assert_eq!(named, vec![vec![SESSION], vec![SESSION_B]]);
    let mut rig = rig;
    let (_, (bodies_n, rows_n)) = quiet_tick(&mut rig);
    assert_eq!(
        (bodies_n, rows_n),
        (2, 2),
        "two bodies of one row, one recipient each"
    );
}

/// ★ RESTATED by F8-16c (rule B-2): nobody is told. The client takes a figure for gone that five seconds of pictures leave out.
#[test]
fn an_occupant_that_walks_out_of_reach_is_named_no_more_and_returns() {
    let (mut rig, sent) = two_occupants(DVec3::ZERO, DVec3::new(10.0, 0.0, 0.0));
    let (ea, eb) = (entity_of(&rig, SESSION), entity_of(&rig, SESSION_B));
    let both = sorted(vec![ea, eb]);
    let seen =
        |sent: &Sent| sorted(rows_per_session(sent, &[SESSION, SESSION_B])[&SESSION].clone());
    assert_eq!(seen(&sent), both);
    let mut walks_to = |x: f64| {
        let mut dots = rig.world.resource_mut::<Dots>();
        dots.0.get_mut(&SESSION_B).expect("B").pose = at(DVec3::new(x, 0.0, 0.0));
        let sent = rig.tick(vec![]);
        assert!(notices(&sent).is_empty(), "nobody is told at {x} m");
        seen(&sent)
    };
    assert_eq!(walks_to(10_000.0), vec![ea], "each one sees itself alone");
    assert_eq!(walks_to(10_000.0), vec![ea], "still apart");
    assert_eq!(walks_to(10.0), both, "B is back");
}

/// ★ G-CROWD-LEAVES AT THE SHARD (F8-16c, rule B-2; ruling PH83; the step 1 plan's §3.125; D-PHYS-1 (ffffffffffff); written before
/// its code): forty people leave the reach of three players in one tick. Required: the shard says no word about it, and its
/// next bodies name the three players alone.
///
/// PREDICTED on the text before: FAILS (240 words: each one of the forty for each of the three, and the other way round).
///
/// **Example.** Three pilots fly away from a festival. The station's computer says nothing about the people whom the pilots
/// see no more, and no other word of the station waits behind such a crowd of words.
#[test]
fn g_crowd_leaves_the_shard_says_no_word_of_a_crowd_that_is_out_of_reach() {
    let mut rig = planted_rig();
    rig.grant_realm();
    let sessions: Vec<SessionId> = (10..53).map(SessionId).collect();
    for (nth, session) in (0..).zip(&sessions) {
        let beside = at(DVec3::new(f64::from(nth) * 0.5, 0.0, 0.0));
        let _ = rig.attach_request_with(*session, GATEWAY, Some(beside));
        let _ = rig.confirm_entity_grant(*session);
    }
    let words = |sent: &Sent| {
        let to_gateway = sent.iter().filter(|(to, ..)| *to == GATEWAY);
        to_gateway
            .filter(|(_, class, _)| *class == MsgClass::Control)
            .count()
    };
    let _ = rig.tick(vec![]);
    let quiet = words(&rig.tick(vec![]));
    let (pilots, crowd) = sessions.split_at(3);
    for session in pilots {
        let mut dots = rig.world.resource_mut::<Dots>();
        dots.0.get_mut(session).expect("a pilot").pose = at(DVec3::new(20_000.0, 0.0, 0.0));
    }
    let sent = rig.tick(vec![]);
    assert_eq!((notices(&sent).len(), words(&sent)), (0, quiet));
    let per = rows_per_session(&sent, &sessions);
    let seen =
        |who: &[SessionId]| -> BTreeSet<usize> { who.iter().map(|s| per[s].len()).collect() };
    assert_eq!(
        (seen(pilots), seen(crowd)),
        (BTreeSet::from([3]), BTreeSet::from([40]))
    );
}

/// ★ G-TURNS THROUGH THE REAL TICK (F8-16c, rule B-1; written before its code): four people stand far from each other, so each tick has
/// four bodies. Required: over eighty ticks each of the four is the last body of a tick, and each tick says all four.
///
/// PREDICTED on the text before: FAILS (the same one is the last at each tick).
#[test]
fn g_turns_each_tick_begins_with_another_body() {
    let mut rig = planted_rig();
    rig.grant_realm();
    for nth in 0..4_u64 {
        let session = SessionId(u128::from(nth) + 10);
        let far = at(DVec3::new(20_000.0 * nth as f64, 0.0, 0.0));
        let _ = rig.attach_request_with(session, GATEWAY, Some(far));
        let _ = rig.confirm_entity_grant(session);
    }
    let named = |body: &ShardToGateway| match body {
        ShardToGateway::FrameFor { recipients, .. } => recipients.clone(),
        other => panic!("each body is for one of them, got {other:?}"),
    };
    let mut last: BTreeMap<Vec<SessionId>, usize> = BTreeMap::new();
    for tick in 0..80 {
        let bodies = bodies(&rig.tick(vec![]));
        let all: BTreeSet<Vec<SessionId>> = bodies.iter().map(named).collect();
        assert_eq!((bodies.len(), all.len()), (4, 4), "tick {tick}");
        *last.entry(named(&bodies[3])).or_default() += 1;
    }
    assert_eq!(last.len(), 4, "each one was the last: {last:?}");
    assert!(
        last.values().all(|ticks| *ticks >= 18),
        "each as often: {last:?}"
    );
}

#[test]
fn a_row_that_cannot_be_placed_in_this_frame_ships_to_everybody_counted() {
    // A row wearing a frame this shard cannot restate into its own (the fed-ghost degrade) is
    // unplaced: it rides the whole-realm arm to every observer rather than vanishing into no cube.
    let (mut rig, _) = two_occupants(DVec3::ZERO, DVec3::new(10_000.0, 0.0, 0.0));
    let (ea, eb) = (entity_of(&rig, SESSION), entity_of(&rig, SESSION_B));
    rig.world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION_B)
        .expect("B")
        .pose
        .frame = foreign_frame();
    let before = rig.world.resource::<StubStats>().interest_rows_unplaced;
    let sent = rig.tick(vec![]);
    let per = rows_per_session(&sent, &[SESSION, SESSION_B]);
    assert_eq!(
        sorted(per[&SESSION].clone()),
        sorted(vec![ea, eb]),
        "the unplaced row reaches A too"
    );
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.interest_rows_unplaced - before, 1);
    assert!(stats.entity_rows_foreign_labelled >= 1);
}

#[test]
fn a_bigger_figure_re_keys_the_cubes_and_the_hold_starts_over() {
    let (mut rig, _) = two_occupants(DVec3::ZERO, DVec3::new(10.0, 0.0, 0.0));
    assert_eq!(rig.world.resource::<StubStats>().interest_rule_reset, 1);
    rig.world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION_B)
        .expect("B")
        .look_extent_m = 2.0;
    let _ = rig.tick(vec![]);
    let held = rig.world.resource::<InterestHeld>();
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.interest_rule_reset, 2);
    assert!((held.side_m - interest_rule(2.0, 0.05).side_m).abs() < 1e-9);
    // And the hold was rebuilt for this tick: both observers were shown both figures.
    assert_eq!(held.cubes.len(), 2);
    assert_eq!([SESSION, SESSION_B].map(|s| shown(held, s).len()), [2, 2]);
}

#[test]
fn each_observers_rows_grow_with_its_neighbours_not_with_the_realms_population() {
    // THE OWED GATE (D-9): four groups of thirty-two, twenty kilometres apart (23 cubes). Every observer
    // receives its own group — thirty-two rows — while the realm holds a hundred and twenty-eight.
    // Whole-realm emission would ship 128 × 128 rows a tick; this ships 128 × 32.
    let mut rig = planted_rig();
    rig.grant_realm();
    let mut sessions = Vec::new();
    for group in 0..4u64 {
        for i in 0..32u64 {
            let session = SessionId(u128::from(group * 32 + i + 10));
            let pos = DVec3::new(group as f64 * 20_000.0 + i as f64 * 0.5, 0.0, 0.0);
            let _ = rig.attach_request_with(session, GATEWAY, Some(at(pos)));
            let _ = rig.confirm_entity_grant(session);
            sessions.push(session);
        }
    }
    let (sent, (bodies_n, rows_n)) = quiet_tick(&mut rig);
    let per = rows_per_session(&sent, &sessions);
    assert_eq!(per.len(), 128, "every observer was served");
    for (session, rows) in &per {
        assert_eq!(rows.len(), 32, "{session:?} receives its own group only");
    }
    assert_eq!(rows_n, 128 * 32);
    // One body per group per MTU chunk: thirty-two rows exceed one datagram, so each group ships
    // in the same number of chunks, and every chunk names the same thirty-two recipients.
    let mut recipient_sets: Vec<Vec<SessionId>> = bodies(&sent)
        .into_iter()
        .filter_map(|b| match b {
            ShardToGateway::FrameFor { recipients, .. } => Some(recipients),
            _ => None,
        })
        .collect();
    recipient_sets.sort();
    recipient_sets.dedup();
    assert_eq!(recipient_sets.len(), 4, "four groups, four recipient sets");
    assert!(recipient_sets.iter().all(|r| r.len() == 32));
    assert_eq!(bodies_n % 4, 0, "the same chunk count per group");
    assert!(rows_n < 128 * 128);
    // And the dense case — everyone in one place — keeps everyone seeing everyone.
    let mut dense = planted_rig();
    dense.grant_realm();
    let mut all = Vec::new();
    for i in 0..128u64 {
        let session = SessionId(u128::from(i + 10));
        let _ = dense.attach_request_with(
            session,
            GATEWAY,
            Some(at(DVec3::new(i as f64 * 0.5, 0.0, 0.0))),
        );
        let _ = dense.confirm_entity_grant(session);
        all.push(session);
    }
    let sent = dense.tick(vec![]);
    let per = rows_per_session(&sent, &all);
    assert!(per.values().all(|rows| rows.len() == 128));
}

/// What `run` takes, in milliseconds of the wall's time.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let starts = std::time::Instant::now();
    run();
    starts.elapsed().as_secs_f64() * 1e3
}

/// ★ WHAT THE PLAN COSTS IN A CROWD (F8-16c; ruling PH83): a thousand people who see each other. By figures, as before, and by
/// cubes. PREDICTED (release): 50 to 150 ms before, under 1 ms after.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_the_cost_of_the_plan_in_a_crowd() {
    let hall: Vec<CellKey> = (0..8).map(|n| CellKey(n & 1, n >> 1 & 1, n >> 2)).collect();
    for people in [128_u64, 1_000] {
        let cell = |n: u64| hall[n as usize % hall.len()];
        let observers: Vec<Observer> = (0..people).map(|n| obs(n, cell(n))).collect();
        let rows: Vec<PlacedRow> = (0..people).map(|n| row(n, cell(n))).collect();
        let (mut held, mut figures) = (InterestHeld::default(), BTreeMap::new());
        let mut least = [f64::MAX; 2];
        for _ in 0..12 {
            let old = wall_ms(|| drop(by_figures(&observers, &rows, &mut figures)));
            let new = wall_ms(|| drop(plan_interest(RULE, &observers, &rows, &mut held)));
            least = [least[0].min(old), least[1].min(new)];
        }
        eprintln!(
            "{people} people: by figures {:.3} ms, by cubes {:.3} ms",
            least[0], least[1]
        );
    }
}
