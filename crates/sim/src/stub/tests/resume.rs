//! ★ F8-13, WHAT A REALM SAYS AT ITS RESUME (ruling PH83; the step 1 plan's §3.114 parts (a) and (b), gates 3, 5 and 6;
//! D-PHYS-1 (ccccccc), (vvvvvv) and (ffffffff)). A realm that paused ([`super::pause`]) resumes at its own head. From
//! then each paused child asks for its lease at the retry interval; the lanes that state its ships wait until each
//! paused ship's own head came, at most one cadence; and a paused player counts among the realm's players from the
//! first tick. Each prediction was written before its run (§3.114 item 4).
//!
//! **Example.** The galaxy's computer comes back after an outage of 6 s. A ship flew home to System 7 in that time, on
//! another computer. The galaxy says nothing about its ships until the ship's own head names System 7, and then its
//! picture does not hold the ship. The galaxy's one paused player keeps System 7 awake at each tick of the resume.

use super::containment::drive_hull;
use super::loose::empties;
use super::pause::{
    BERTH, GRANT_AT, HULL_VEL, LAPSE_AT, RECHECK, holding_rig, hull, realm_head, ship, tick_at,
    ticks, walker,
};
use super::*;
use crate::stub::authored::MovingChildren;
use crate::stub::pause::RealmPause;

/// The shard that holds the ships after they left this realm.
const ELSEWHERE: NodeId = NodeId(66);

/// The shard of the realm's parent, which takes the relay.
const UP: NodeId = NodeId(40);

/// Both shard kinds of each gate (HR4).
fn two_kinds() -> [(NodeKind, &'static str); 2] {
    [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ]
}

/// The gateway's word that opens the window `window` for everybody, or keeps it alive.
pub(super) fn window_opens(window: WindowId) -> Inbound {
    opens(GATEWAY, window.0, WindowScope::Occupants)
}

// ── G-CHILD-AT-RESUME ───────────────────────────────────────────────────────────────────────────────────────────────

/// The realm's resume in G-CHILD-AT-RESUME.
const BACK_AT: u64 = LAPSE_AT + 10;

/// How long the children's heads do not answer after the resume (ticks).
const UNANSWERED: u64 = 20;

/// The realm's three ships.
fn three_ships() -> [EntityId; 3] {
    [1, 2, 3].map(|n| EntityId::pack(EntityKind::Ship, 1, n, 7))
}

/// What G-CHILD-AT-RESUME reads: the ships' asks while the realm is paused; the ticks after the resume at which each
/// ship asks; the ships' asks after their own heads; each ship's lease then; whether a ship is still paused.
type ChildrenReading = (usize, [Vec<u64>; 3], usize, Vec<(RealmId, Fence)>, bool);

/// One run of G-CHILD-AT-RESUME on a shard of the kind `kind`.
fn children_run(kind: NodeKind) -> ChildrenReading {
    let ships = three_ships();
    let mut rig = holding_rig(kind);
    let mut regions = vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(OWN_REALM, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
    ];
    regions.extend(ships.iter().zip([-300.0, 0.0, 300.0]).map(|(s, x)| {
        region(
            RealmId::Ship(*s),
            Some(OWN_REALM),
            DVec3::new(x, -500.0, 0.0),
            20.0,
        )
    }));
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(regions).with_own_realm(OWN_REALM);
    rig.world.resource_mut::<ExteriorAuthority>().0 = ships
        .iter()
        .map(|s| (RealmId::Ship(*s), Fence(1)))
        .collect();
    let asks = |sent: &[(NodeId, MsgClass, Vec<u8>)]| -> Vec<EntityId> {
        to_orch(sent)
            .into_iter()
            .filter_map(|flow| match flow {
                InterShardFlow::Directory(DirectoryOp::LeaseGrant {
                    key: DirectoryKey::Ship(entity),
                    ..
                }) => Some(entity),
                _ => None,
            })
            .collect()
    };
    ticks(&mut rig, GRANT_AT + 1, LAPSE_AT);
    let paused: usize = (LAPSE_AT + 1..BACK_AT)
        .map(|t| asks(&tick_at(&mut rig, t, vec![])).len())
        .sum();
    // The realm's own head comes at each tick from the resume on, so its own lease stays confirmed.
    let confirmed = || vec![realm_head(SHARD, Fence(1))];
    let _ = tick_at(&mut rig, BACK_AT, confirmed());
    let mut asked: [Vec<u64>; 3] = Default::default();
    for t in 1..=UNANSWERED {
        let at = asks(&tick_at(&mut rig, BACK_AT + t, confirmed()));
        for (ticks, ship) in asked.iter_mut().zip(&ships) {
            ticks.extend(at.iter().filter(|s| *s == ship).map(|_| t));
        }
    }
    let answers = ships.map(|s| head(DirectoryKey::Ship(s), SHARD, Fence(1)));
    let _ = tick_at(
        &mut rig,
        BACK_AT + UNANSWERED + 1,
        confirmed().into_iter().chain(answers).collect(),
    );
    let after: usize = (2..=UNANSWERED)
        .map(|t| asks(&tick_at(&mut rig, BACK_AT + UNANSWERED + t, confirmed())).len())
        .sum();
    let leases = &rig.world.resource::<ExteriorAuthority>().0;
    (
        paused,
        asked,
        after,
        leases
            .iter()
            .map(|(child, fence)| (*child, *fence))
            .collect(),
        rig.world.resource::<MovingChildren>().has_paused(),
    )
}

/// ★ G-CHILD-AT-RESUME (§3.114 gate 3; written before its run): a realm with three ships pauses for 10 ticks and
/// resumes at tick R, at a retry interval of 2 ticks. No ship asks while the realm is paused. Over the 20 ticks after R
/// each ship asks 10 times: at R+1, R+3 and so on to R+19. After its own head each ship holds its lease at fence 1,
/// none is paused, and none asks. On two shard kinds (HR4). Predicted on the scaffold: FAILS (20 asks for each ship).
///
/// **Example.** System 7's computer comes back after an outage with three ships parked. The orchestrator is slow to
/// answer: each ship asks once in each half second, not at each step of System 7's clock.
#[test]
fn g_child_at_resume_each_paused_child_asks_at_once_and_then_once_in_each_interval() {
    let odd: Vec<u64> = (1..UNANSWERED).step_by(RECHECK as usize).collect();
    let leases: Vec<(RealmId, Fence)> = three_ships()
        .iter()
        .map(|s| (RealmId::Ship(*s), Fence(1)))
        .collect();
    for (kind, name) in two_kinds() {
        assert_eq!(
            children_run(kind),
            (
                0,
                [odd.clone(), odd.clone(), odd.clone()],
                0,
                leases.clone(),
                false
            ),
            "{name}: (asks in the pause, the ticks after the resume at which each ship asks, asks after the answers, \
             the leases, a ship is paused)"
        );
    }
}

// ── G-PICTURE-CHILDREN ──────────────────────────────────────────────────────────────────────────────────────────────

/// The second ship: it rests at its berth.
fn parked() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 62, 9)
}

fn parked_realm() -> RealmId {
    RealmId::Ship(parked())
}

/// The resume of G-PICTURE-CHILDREN: later than the life of a window that the gateway opened before the pause (26 ticks in
/// this rig; ★ RESTATED by F8-16b, which made that life longer).
const PICTURE_BACK_AT: u64 = LAPSE_AT + 25;

/// The window that the gateway opened before the pause and stated no more.
const OLD_WINDOW: WindowId = WindowId(3);

/// The children that each lane stated in one tick: the window's frame, its static roster, the relay to the parent
/// (`None`: the lane said nothing in that tick), and whether the opening of the players' window ended (nobody, or `None`).
type Lanes = [Option<Vec<RealmId>>; 4];

/// The realms of `levels`, in order; `None` where the lane sent no level.
fn stated(levels: Vec<Vec<RealmSnap>>) -> Option<Vec<RealmId>> {
    let spoke = !levels.is_empty();
    let mut realms: Vec<RealmId> = levels.into_iter().flatten().map(|row| row.realm).collect();
    realms.sort();
    spoke.then_some(realms)
}

fn lanes_of(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Lanes {
    let relayed = window_relays(sent)
        .into_iter()
        .flat_map(|(_, relay)| {
            vd_wire::session_flow::open_relay_statements(&relay.own).expect("a sealed batch opens")
        })
        .filter_map(|statement| match statement {
            vd_wire::session_flow::RelayedStatement::Level { rows, .. } => Some(rows),
            vd_wire::session_flow::RelayedStatement::Body { .. } => None,
        })
        .collect();
    let (still, ends) = still_and_ends(sent, &[WindowId(1), OLD_WINDOW]);
    [
        stated(
            window_frames(sent)
                .into_iter()
                .map(|(_, _, _, _, rows)| rows)
                .collect(),
        ),
        stated(still.into_iter().map(|(_, _, rows)| rows).collect()),
        stated(relayed),
        stated(ends.into_iter().map(|_| vec![]).collect()),
    ]
}

/// What G-PICTURE-CHILDREN reads: the three lanes at the resume's tick and at the two ticks after it; how many ticks
/// the frames and the relay waited; the windows that ran out and the windows that are open, at the resume's tick.
type PictureReading = ([Lanes; 3], u64, (u64, u64));

/// One run of G-PICTURE-CHILDREN on a shard of the kind `kind`: the realm holds a city that never moves, a ship that
/// flies and a ship that rests. The gateway opens [`OLD_WINDOW`] before the pause and does not state it again. The
/// realm pauses, and it resumes at [`PICTURE_BACK_AT`], where the gateway opens its two windows here. The two ships' heads come
/// one tick later and name `answer` (`None`: no head comes).
fn picture_children_run(kind: NodeKind, answer: Option<(NodeId, Fence)>) -> PictureReading {
    let mut rig = holding_rig(kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(OWN_REALM, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
        region(OTHER_REALM, Some(OWN_REALM), WINDOW_CHILD_CENTER, 100.0),
        region(hull(), Some(OWN_REALM), BERTH, 20.0),
        region(parked_realm(), Some(OWN_REALM), -BERTH, 20.0),
    ])
    .with_own_realm(OWN_REALM);
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    rig.world
        .resource_mut::<ExteriorAuthority>()
        .0
        .extend([(hull(), Fence(1)), (parked_realm(), Fence(1))]);
    drive_hull(&mut rig, hull(), DVec3::ZERO, HULL_VEL);
    drive_hull(&mut rig, parked_realm(), DVec3::ZERO, DVec3::ZERO);
    rig.world
        .resource_mut::<MovingChildren>()
        .integrator_mut()
        .rest(parked_realm());
    let _ = tick_at(&mut rig, GRANT_AT + 1, vec![window_opens(OLD_WINDOW)]);
    ticks(&mut rig, GRANT_AT + 2, PICTURE_BACK_AT - 1);
    assert!(
        rig.world.resource::<RealmPause>().is_paused(),
        "precondition: the realm is paused"
    );
    let at_resume = tick_at(
        &mut rig,
        PICTURE_BACK_AT,
        [vec![realm_head(SHARD, Fence(1))], opens_inside(OWN_REALM)].concat(),
    );
    let stats = rig.world.resource::<StubStats>();
    let windows = (stats.window_ttl_expired, stats.windows_open);
    let heads = answer.map_or_else(Vec::new, |(node, fence)| {
        [ship(), parked()]
            .map(|s| head(DirectoryKey::Ship(s), node, fence))
            .to_vec()
    });
    let next = tick_at(&mut rig, PICTURE_BACK_AT + 1, heads);
    let last = tick_at(&mut rig, PICTURE_BACK_AT + 2, vec![]);
    (
        [lanes_of(&at_resume), lanes_of(&next), lanes_of(&last)],
        rig.world.resource::<StubStats>().windows_held_at_resume,
        windows,
    )
}

/// ★ G-PICTURE-CHILDREN (§3.114 gate 5; written before its run, CORRECTED after its first run and by F8-15e part (i); RESTATED by F8-17b, rule (n):
/// the end of the players' opening is a word of its own): at the resume's tick R no lane speaks, and the window that ran out in the pause is gone.
/// - (i) At R+1 both ships' heads name this shard: the frame states the ship that flies, the relay both ships and the city, and the
///   static roster the city and the parked ship; the lanes waited one tick.
/// - (ii) At R+1 both heads name another shard at a newer fence: the frame speaks and states no ship, the relay and the
///   static roster state the city alone.
/// - (iii) No head comes: the lanes say nothing at R and R+1, and at R+2, one cadence after the resume, they state both
///   ships where they are.
///
/// On two shard kinds (HR4). Predicted on the scaffold: FAILS in each case (the frame and the relay state both ships at
/// R). ★ THE ROSTER WAITS TOO (F8-15e part (i), the second reader's finding; ruling PH83; the step 1 plan's §3.123), and so does the end of the opening: the gateway
/// makes a picture of a window whose opening ended. Before, it came at R, before what the children say of their inside and before the first level.
/// PREDICTED on the text before: FAILS at R (the roster stated the city). ★ RESTATED by F8-17b, rule (o): a ship at rest stands still as a city does, so it
/// is a row of the roster and of no frame. (Before, a ship was a row of each frame, also at rest.)
///
/// **Example.** The orchestrator brought a ship home to System 7 while the galaxy's computer was cut off. At the heal
/// the galaxy's first window frame holds each ship that is in the galaxy, and not the ship that went home.
#[test]
fn g_picture_children_the_lanes_wait_for_the_paused_childrens_own_heads() {
    let city = vec![OTHER_REALM];
    let flies = vec![hull()];
    let stand = vec![OTHER_REALM, parked_realm()];
    let mut every = [flies.clone(), stand.clone()].concat();
    every.sort();
    let silent: Lanes = [None, None, None, None];
    let ends = Some(vec![]);
    let whole: Lanes = [Some(flies), Some(stand), Some(every), ends.clone()];
    let no_ship: Lanes = [Some(vec![]), Some(city.clone()), Some(city), ends];
    // One window ran out in the pause, and the two new ones are open.
    let windows = (1, 2);
    for (kind, name) in two_kinds() {
        let (stays, held, open) = picture_children_run(kind, Some((SHARD, Fence(1))));
        assert_eq!(
            (&stays[0], &stays[1], held, open),
            (&silent, &whole, 1, windows),
            "{name} (i): ((the frame, the roster, the relay) at R, at R+1, ticks waited, windows (ran out, open)): \
             both ships are here"
        );
        let (left, held, open) = picture_children_run(kind, Some((ELSEWHERE, Fence(2))));
        assert_eq!(
            (&left[0], &left[1], held, open),
            (&silent, &no_ship, 1, windows),
            "{name} (ii): ((the frame, the roster, the relay) at R, at R+1, ticks waited, windows (ran out, open)): \
             both ships left"
        );
        let (unanswered, held, open) = picture_children_run(kind, None);
        assert_eq!(
            (unanswered, held, open),
            ([silent.clone(), silent.clone(), whole.clone()], 2, windows),
            "{name} (iii): ((the frame, the roster, the relay) at R, R+1 and R+2, ticks waited, windows (ran out, \
             open)): no head came"
        );
    }
}

// ── G-PAUSED-COUNTS ─────────────────────────────────────────────────────────────────────────────────────────────────

/// The resume of G-PAUSED-COUNTS: two ticks after the lapse.
const COUNTS_BACK_AT: u64 = LAPSE_AT + 2;

/// What the realm said about its players and its child in one tick: the `Empty` reports, whether it demanded the child,
/// and the child's changes in the window's membership (added, removed).
type Said = (usize, bool, Vec<(Vec<RealmId>, Vec<RealmId>)>);

fn said(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Said {
    let child = child_coord_of(OWN_REALM, OTHER_REALM);
    (
        empties(sent),
        demands(sent).iter().any(|d| d.child == child),
        window_memberships(sent)
            .into_iter()
            .map(|(_, _, added, removed)| (added, removed))
            .collect(),
    )
}

/// A realm of the kind `kind` with one child, and a player 200 m from the child's centre where `player`.
fn beside_a_child(kind: NodeKind, player: bool) -> Rig {
    let mut rig = holding_rig(kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        own_region(),
        RealmRegion {
            aoi: aoi_band(3),
            ..region(OTHER_REALM, Some(OWN_REALM), WINDOW_CHILD_CENTER, 100.0)
        },
    ])
    .with_own_realm(OWN_REALM);
    if player {
        insert_owned_dot(&mut rig, SESSION, walker(), DVec3::new(700.0, 0.0, 0.0));
    }
    rig
}

/// One run of G-PAUSED-COUNTS on a shard of the kind `kind`: [`beside_a_child`]. The gateway opens its windows at tick 2
/// and states them again at tick 6, the realm pauses at tick 7 and resumes two ticks later, and the player's own head
/// comes at the tick after. What the realm said at the window's opening, at the resume and at the tick after it.
fn counts_run(kind: NodeKind, player: bool) -> [Said; 3] {
    let mut rig = beside_a_child(kind, player);
    let opened = tick_at(&mut rig, GRANT_AT + 1, opens_inside(OWN_REALM));
    ticks(&mut rig, GRANT_AT + 2, LAPSE_AT - 2);
    let _ = tick_at(&mut rig, LAPSE_AT - 1, opens_inside(OWN_REALM));
    ticks(&mut rig, LAPSE_AT, COUNTS_BACK_AT - 1);
    assert!(
        rig.world.resource::<RealmPause>().is_paused(),
        "precondition: the realm is paused"
    );
    let resumed = tick_at(&mut rig, COUNTS_BACK_AT, vec![realm_head(SHARD, Fence(1))]);
    let next = tick_at(
        &mut rig,
        COUNTS_BACK_AT + 1,
        vec![head(DirectoryKey::Entity(walker()), SHARD, Fence(1))],
    );
    [said(&opened), said(&resumed), said(&next)]
}

/// ★ G-PAUSED-COUNTS (§3.114 gate 6; written before its run): a realm holds one player beside one child in the player's
/// interest, pauses for two ticks and resumes at tick R. At R, before the player's own head, the realm reports no
/// `Empty`, it demands the child, and the player's window loses nothing; at R+1 the same. The control: with no player
/// the realm reports `Empty` at R and demands nothing. On two shard kinds (HR4). Predicted on the scaffold: FAILS (at R
/// one `Empty`, no demand and the child removed from the window; at R+1 the child added again).
///
/// **Example.** One player stands on the home planet near a city when the planet's computer loses its link for 6 s. At
/// the resume the planet does not say that it is empty, the city stays demanded, and the player's window keeps the
/// city.
#[test]
fn g_paused_counts_a_paused_player_keeps_its_realm_its_child_and_its_window() {
    let quiet: Said = (0, true, vec![]);
    let nobody: Said = (1, false, vec![]);
    for (kind, name) in two_kinds() {
        assert_eq!(
            counts_run(kind, true),
            [
                (0, true, vec![(vec![OTHER_REALM], vec![])]),
                quiet.clone(),
                quiet.clone()
            ],
            "{name}: (Empty reports, the child demanded, the window's (added, removed)) at the opening, at R and at R+1"
        );
        assert_eq!(
            counts_run(kind, false),
            [nobody.clone(), nobody.clone(), nobody.clone()],
            "{name}, the control with no player: the same readings"
        );
    }
}

// ── G-OCCUPIED-AT-RESUME ────────────────────────────────────────────────────────────────────────────────────────────

/// The shard of the realm's child in G-OCCUPIED-AT-RESUME.
const DOWN: NodeId = NodeId(67);

/// ★ G-OCCUPIED-AT-RESUME (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (f), written before
/// its run): a realm with one player tells its parent "occupied" and tells the child beside the player "somebody looks at
/// you", each one at each beat (2 ticks). It pauses for 28 ticks, longer than the parent and the child keep the words (20
/// ticks), and it resumes at a tick that is no beat: it says both at that tick. At the next tick, a beat, it says both
/// again. The control: a realm with no player says nothing at any of these ticks. On two shard kinds (HR4). Predicted
/// before the cure: FAILS (nothing at the resume's tick). CORRECTED after its first run: the first form planted no
/// regions, so the realm said nothing at the first tick either; and it read the word to the parent alone.
///
/// **Example.** The home planet's computer comes back after an outage of 6 s with a player on the planet, near a city.
/// The star system forgot in that time that somebody is on the planet, and the city forgot that somebody looks at it.
/// Both hear it at the first tick, not up to half a second later.
#[test]
fn g_occupied_at_resume_a_realm_says_at_its_first_tick_that_somebody_is_in_it() {
    let back_at = (LAPSE_AT + 28) | 1;
    assert!(
        !back_at.is_multiple_of(RECHECK),
        "precondition: no beat at the resume"
    );
    let words = |sent: &[(NodeId, MsgClass, Vec<u8>)]| {
        let up = child_live_bits(sent)
            .into_iter()
            .filter(|(to, _)| *to == UP)
            .count();
        let down = interests(sent)
            .into_iter()
            .filter(|(to, said)| (*to == DOWN) & said.look_inside_from_m.is_some())
            .count();
        (up, down)
    };
    let run = |kind: NodeKind, player: bool| {
        let mut rig = beside_a_child(kind, player);
        rig.world.insert_resource(ParentRealmNode(Some(UP)));
        rig.world
            .insert_resource(ChildRealmNodes([(OTHER_REALM, DOWN)].into()));
        let first = words(&tick_at(&mut rig, GRANT_AT + 1, vec![]));
        ticks(&mut rig, GRANT_AT + 2, back_at - 1);
        assert!(
            rig.world.resource::<RealmPause>().is_paused(),
            "precondition: the realm is paused"
        );
        let resumed = words(&tick_at(
            &mut rig,
            back_at,
            vec![realm_head(SHARD, Fence(1))],
        ));
        let next = words(&tick_at(&mut rig, back_at + 1, vec![]));
        [first, resumed, next]
    };
    for (kind, name) in two_kinds() {
        assert_eq!(
            (run(kind, true), run(kind, false)),
            ([(1, 1); 3], [(0, 0); 3]),
            "{name}: (the word \"occupied\" to the parent, the word \"somebody looks at you\" to the child) at the first \
             tick, at the resume and at the tick after it: (with a player, with none)"
        );
    }
}
