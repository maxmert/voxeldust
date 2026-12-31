//! ★ F8-13, A STATEMENT THAT GOES OUT ON A CHANGE IS COMPARED WITHOUT ITS TICK (ruling PH83; the step 1 plan's §3.114
//! part (f), gate 13; D-PHYS-1 (hhhhhhhh)). Each row of a level carries the tick of its book. The static roster of a
//! window and the relay to the parent compared their rows with that tick inside, so while the universe clock ran each
//! of them went out at each tick. The older gates of both lanes hold the universe tick, so they could not see it. Each
//! prediction was written before its run (§3.114 item 4).
//!
//! **Example.** A planet holds one city and one parked ship, and a player stands there for an hour. The planet's shard
//! says once where the city is, and it tells its star system twice a second what the planet's picture holds.

use super::containment::drive_hull;
use super::pause::{BERTH, hull};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use vd_wire::held::{ListDigest, ListEntry};

/// The rig's beat (ticks): the re-check, the gateway's keep-alive and the relay's re-assert.
const BEAT: u64 = 10;

/// The first tick of a run, and the universe's tick then.
const START: u64 = 2;
const UNIVERSE_AT_START: u64 = 102;

/// The shard of the realm's parent.
const UP: NodeId = NodeId(40);

/// The window of the players inside the realm.
const WINDOW: WindowId = WindowId(1);

/// One tick of the rig: its local tick, the universe's tick and the inbound.
fn step(
    rig: &mut Rig,
    local: u64,
    universe: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    clock.local_tick = TickId(local);
    clock.universe_tick = UniverseTick(universe);
    rig.tick(inbound)
}

/// The realm's forest: a city that never moves, its centre at `city`, and a ship at its berth.
fn forest(city: DVec3) -> RealmRegions {
    RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(OWN_REALM, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
        region(OTHER_REALM, Some(OWN_REALM), city, 100.0),
        region(hull(), Some(OWN_REALM), BERTH, 20.0),
    ])
    .with_own_realm(OWN_REALM)
}

/// Park the ship at its berth: it rests.
fn park(rig: &mut Rig) {
    drive_hull(rig, hull(), DVec3::ZERO, DVec3::ZERO);
    rig.world
        .resource_mut::<MovingChildren>()
        .integrator_mut()
        .rest(hull());
}

/// A shard of the kind `kind` that holds its realm, with a city, a parked ship on its lease and its parent's node
/// known.
fn quiet_rig(kind: NodeKind) -> Rig {
    quiet_rig_at(kind, 1.0 / 20.0, BEAT)
}

/// [`quiet_rig`] at a step of `tick_dt_s` seconds and a beat of `beat` ticks.
fn quiet_rig_at(kind: NodeKind, tick_dt_s: f64, beat: u64) -> Rig {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm_recheck_interval: beat,
            tick_dt_s,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    *rig.world.resource_mut::<RealmRegions>() = forest(WINDOW_CHILD_CENTER);
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    rig.world
        .resource_mut::<ExteriorAuthority>()
        .0
        .insert(hull(), Fence(1));
    park(&mut rig);
    rig
}

/// The gateway's keep-alive for the window; it states the number of the roster `held` that it holds.
fn keep_alive(held: Option<&Vec<RealmSnap>>) -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::WindowOpen {
            window: WINDOW,
            scope: WindowScope::Occupants,
            static_held: held.map(|rows| {
                let rows = rows.iter().map(ListEntry::row);
                rows.collect::<ListDigest>().number()
            }),
        },
    )
}

/// What the lanes said over some ticks: the tick and the rows of each roster, the tick and the names of those who stand still no more, the ticks of the relays, and how
/// many frames the window got.
#[derive(Default)]
struct Said {
    rosters: Vec<(u64, Vec<RealmSnap>)>,
    gone: Vec<(u64, Vec<RealmId>)>,
    relays: Vec<u64>,
    frames: usize,
}

impl Said {
    /// Add what `sent` says, at the count `at`.
    fn hear(&mut self, at: u64, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        let words = still_and_ends(sent, &[WINDOW]).0.into_iter();
        self.rosters.extend(words.map(|(_, _, rows)| (at, rows)));
        let gone = window_memberships(sent).into_iter();
        self.gone.extend(gone.map(|(_, _, _, left)| (at, left)));
        self.relays.extend(window_relays(sent).iter().map(|_| at));
        self.frames += window_frames(sent).len();
    }

    /// The rows of the newest roster.
    fn newest(&self) -> Option<&Vec<RealmSnap>> {
        self.rosters.last().map(|(_, rows)| rows)
    }

    /// The ticks of the rosters.
    fn roster_ticks(&self) -> Vec<u64> {
        self.rosters.iter().map(|(at, _)| *at).collect()
    }
}

/// The x of each one in the realm's frame (m) and the row's tick, in a roster.
fn places_of(rows: &[RealmSnap]) -> Vec<(RealmId, f64, UniverseTick)> {
    rows.iter()
        .map(|row| {
            let at = row
                .pose
                .pos
                .delta_m(LatticePos::ORIGIN, row.pose.frame.tier());
            (row.realm, at.x, row.pose.universe_tick)
        })
        .collect()
}

/// ★ G-STATED-ONCE (i) to (iii) (§3.114 gate 13; written before its run): one window is open, and the universe clock
/// moves one tick at each step.
/// - (i) Over 100 ticks, with a keep-alive at each 10th that states the number of the roster that the gateway holds: 1
///   roster, 11 relays (the first one, and one at each beat of 10 ticks) and 100 frames.
/// - (ii) A keep-alive that states no number brings the roster once, with the tick of that statement (★ F8-17b, stage S4t: where the last
///   whole one is a window's life ago, and 100 ticks are more than that): the city and the parked ship. Then the city stands 10 m farther: one word at that tick, with
///   the new place of the city alone.
/// - (iii) The ship flies for 20 ticks: a relay at each of them, and no roster; and once, at the first of them, that the ship stands still no more.
///
/// On two shard kinds (HR4). Predicted on the scaffold: FAILS at (i) (100 rosters and 100 relays). ★ RESTATED by F8-17b, rule (o): the parked ship is a row of the
/// roster. (Before, it was a row of each frame.)
///
/// **Example.** A player walks in the city for five seconds. Before F8-13 the planet said 250 times where the city is.
#[test]
fn g_stated_once_a_city_and_a_parked_ship_are_stated_on_a_change_while_the_clock_runs() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = quiet_rig(kind);
        let universe = |local: u64| UNIVERSE_AT_START + local - START;
        // (i) The hundred ticks.
        let mut said = Said::default();
        for local in START..START + 100 {
            let beat = (local - START).is_multiple_of(BEAT);
            let inbound: Vec<Inbound> = beat
                .then(|| keep_alive(said.newest()))
                .into_iter()
                .collect();
            let sent = step(&mut rig, local, universe(local), inbound);
            said.hear(local, &sent);
        }
        let beats: Vec<u64> = std::iter::once(START)
            .chain((START + 1..START + 100).filter(|local| local.is_multiple_of(BEAT)))
            .collect();
        assert_eq!(
            (said.roster_ticks(), &said.relays, said.frames),
            (vec![START], &beats, 100),
            "{name} (i): (the ticks of the rosters, the ticks of the relays, the frames)"
        );
        assert_eq!(
            beats.len(),
            11,
            "{name}: the first relay and one at each beat"
        );
        // (ii) A gateway that holds nothing, then a city that stands 10 m farther.
        let mut again = Said::default();
        let empty_handed = START + 100;
        let moved = empty_handed + 5;
        for local in empty_handed..moved + 5 {
            let mut inbound = Vec::new();
            if local == empty_handed {
                inbound.push(keep_alive(None));
            }
            if local == moved {
                *rig.world.resource_mut::<RealmRegions>() =
                    forest(WINDOW_CHILD_CENTER + DVec3::X * 10.0);
            }
            let sent = step(&mut rig, local, universe(local), inbound);
            again.hear(local, &sent);
        }
        let of = |at: u64, rows: &[(RealmId, f64)]| {
            let row = |(realm, x): &(RealmId, f64)| (*realm, *x, UniverseTick(universe(at)));
            (at, rows.iter().map(row).collect::<Vec<_>>())
        };
        let (city, ship) = (WINDOW_CHILD_CENTER.x, (hull(), BERTH.x));
        assert_eq!(
            again
                .rosters
                .iter()
                .map(|(at, rows)| (*at, places_of(rows)))
                .collect::<Vec<_>>(),
            vec![
                of(empty_handed, &[(OTHER_REALM, city), ship]),
                of(moved, &[(OTHER_REALM, city + 10.0)])
            ],
            "{name} (ii): the tick of each roster and its rows (the realm, its x, the row's tick)"
        );
        // (iii) The ship flies.
        drive_hull(&mut rig, hull(), DVec3::ZERO, DVec3::X);
        let flight = moved + 5..moved + 25;
        let mut flown = Said::default();
        for local in flight.clone() {
            let beat = local.is_multiple_of(BEAT);
            let inbound: Vec<Inbound> = beat
                .then(|| keep_alive(again.newest()))
                .into_iter()
                .collect();
            let sent = step(&mut rig, local, universe(local), inbound);
            flown.hear(local, &sent);
        }
        let takes_off = flight.start;
        assert_eq!(
            (flown.roster_ticks(), flown.gone, flown.relays),
            (
                vec![],
                vec![(takes_off, vec![hull()])],
                flight.collect::<Vec<u64>>()
            ),
            "{name} (iii): (the ticks of the rosters, who stands still no more, the ticks of the relays) while the ship flies"
        );
    }
}

/// ★ G-STATED-ONCE (iv) (§3.114 gate 13; written before its run): the shard runs at a third of its rate, so the
/// universe clock moves 3 ticks at each step, and the ship is parked. After the first relay the next ones come at the
/// steps whose periods hold a beat of the shard's own time. So no two of them are more than 12 universe ticks apart, and
/// the parent, which drops a relay after three beats and one tick, holds one at each tick. On two shard kinds (HR4).
/// Predicted on the scaffold: FAILS (a relay at each step).
///
/// (★ RESTATED by F8-17b, rule (m): the shard's beat was a number of its ticks, and the rule of the universe's clock, one beat behind the
/// last relay, held the bound alone; its own case is (v) now. The steps were 4, 8, 12, 16, 18, 22, 26, 28, 32, 36 and 38, with the same widest
/// gap.)
///
/// **Example.** The galaxy's computer is so busy that its shard runs at a third of its rate. The universe's shard still
/// hears of the galaxy's star systems each half second, and not each second and a half.
#[test]
fn g_stated_once_a_slow_shard_says_its_quiet_picture_again_in_each_beat_of_time() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = quiet_rig(kind);
        let mut said = Said::default();
        for n in 0..=40 {
            let mut clock = rig.world.resource_mut::<ClockSample>();
            (clock.passed, clock.hung) = (3, 2 * n);
            let sent = step(&mut rig, START + n, UNIVERSE_AT_START + 3 * n, vec![]);
            said.hear(n, &sent);
        }
        assert_eq!(
            said.relays,
            vec![0, 3, 6, 10, 13, 16, 20, 23, 26, 30, 33, 36, 40],
            "{name}: the steps at which the relay went out"
        );
        let widest = said
            .relays
            .windows(2)
            .map(|pair| 3 * (pair[1] - pair[0]))
            .max();
        assert_eq!(widest, Some(12), "{name}: the widest gap (universe ticks)");
    }
}

/// ★ G-STATED-ONCE (v) (F8-17b, rule (m); the step 1 plan's §3.128; written before its run, behind a red cell of G-EDGE-PICTURE that nobody had
/// predicted): THE UNIVERSE'S CLOCK LEAPS. The shard does not hear the orchestrator: from tick 12 to tick 26 its universe clock stands, and at
/// tick 27 it goes on by fifteen ticks at once. The ship is parked. The realm says its quiet picture at each beat of its own time, also while that
/// clock stands, and once more in the very tick of the leap: the gateway counts the age of a picture by the universe's clock, so every picture
/// from before the leap is old in one moment. On two shard kinds (HR4). PREDICTED on the text before the rule (the own beats alone): FAILS, no
/// relay goes at tick 27.
///
/// **Example.** The cable between the orchestrator and a planet's computer was out for five seconds, and a player who floats down to the planet does
/// not see it any more. The cable is whole again and the planet's clock is right: the planet stands in the next picture, and not half a second later.
#[test]
fn g_stated_once_a_shard_whose_clock_leaps_says_its_quiet_picture_at_once() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = quiet_rig(kind);
        let mut said = Said::default();
        for local in START..=41 {
            let stands = (12..27).contains(&local);
            let heard = if stands { 12 } else { local };
            let sent = step(&mut rig, local, UNIVERSE_AT_START + heard - START, vec![]);
            said.hear(local, &sent);
        }
        assert_eq!(
            said.relays,
            vec![2, 10, 20, 27, 30, 40],
            "{name}: the ticks at which the relay went out"
        );
    }
}

/// The relays that `sent` carries to the parent: the realm's name in each of them.
fn relayed_as(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<RealmCoord> {
    window_relays(sent)
        .into_iter()
        .map(|(_, relay)| relay.child)
        .collect()
}

/// ★ G-RELAY-NEW-HOUSE (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (b), written before
/// its run): the realm stated its quiet picture at tick 2. At tick 5 its parent states a lineage, so the realm has
/// another name: the picture goes out again at that tick, under the new name. At tick 7 the same parent states the same
/// lineage once more (a parent whose new life holds no picture of its children): the picture goes out at once again.
/// Then it goes out at the beat at tick 10 alone. On two shard kinds (HR4). Predicted before the cure: FAILS (the
/// ticks 2 and 10 alone: the memo did not know of the new name).
///
/// **Example.** A ship flies from System 7 into the galaxy. The galaxy refuses each picture that still names System 7
/// as the ship's house. When the galaxy tells the ship its new name, the ship's picture reaches the galaxy at once, not
/// half a second later, so a player who watches from the galaxy sees the ship's inside without a gap.
#[test]
fn g_relay_new_house_a_realm_that_moved_house_says_its_quiet_picture_again_at_once() {
    let old = config().own_coord;
    let moved = child_coord_of(ROOT_REALM, OWN_REALM);
    assert_ne!(old, moved, "precondition: the statement renames the realm");
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = quiet_rig(kind);
        let mut said = Vec::new();
        for local in START..=BEAT + 2 {
            let told = (local == 5) | (local == 7);
            let inbound: Vec<Inbound> = told
                .then(|| {
                    wire_msg(
                        UP,
                        MsgClass::Saga,
                        &InterShardFlow::LineageStated(vd_wire::intershard::LineageStated {
                            child: moved.clone(),
                            parent_fence: Fence(3),
                            at: UniverseTick(UNIVERSE_AT_START),
                        }),
                    )
                })
                .into_iter()
                .collect();
            let sent = step(&mut rig, local, UNIVERSE_AT_START + local, inbound);
            said.extend(relayed_as(&sent).into_iter().map(|coord| (local, coord)));
        }
        assert_eq!(
            said,
            vec![
                (START, old.clone()),
                (5, moved.clone()),
                (7, moved.clone()),
                (BEAT, moved.clone())
            ],
            "{name}: the tick of each relay and the name that the realm has in it"
        );
    }
}

/// ★ G-RELAY-MOVING-ROW (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (c), written before
/// its run): a ship that flies at 1 m/s is paused, so no pass steps it and its row says the same place and the same
/// velocity at each tick. The gateway moves a relayed row on by its velocity from the tick of its relay, so the relay
/// goes out at each of the seven ticks 2 to 8 while the ship is paused. Then the ship rests: the relay goes out once at
/// tick 9 (the ship's velocity is nought now) and at the beat at tick 10 alone, up to tick 15. On two shard kinds (HR4).
/// Predicted before the cure: FAILS (no relay at the ticks 4 to 8). RUN: FAILED, with none at the ticks 3 to 8 (the
/// prediction FAILED AS WRITTEN at tick 3).
///
/// **Example.** The galaxy resumes after an outage, and the head of a ship that flew at 200 m/s does not come. With a
/// picture each half second the gateway draws the ship 100 m ahead of its place, and back at the next picture. With a
/// picture at each tick it stands 10 to 20 m ahead of its place and does not jump.
#[test]
fn g_relay_moving_row_a_row_with_a_velocity_is_never_quiet() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = quiet_rig(kind);
        drive_hull(&mut rig, hull(), DVec3::ZERO, DVec3::X);
        rig.world
            .resource_mut::<MovingChildren>()
            .pause_child(hull(), Fence(1));
        let place = |rig: &Rig| {
            rig.world
                .resource::<MovingChildren>()
                .motion_of(hull())
                .expect("the ship is held")
                .place()
        };
        let stood = place(&rig);
        let mut relays = Vec::new();
        for local in START..=8 {
            let sent = step(&mut rig, local, UNIVERSE_AT_START + local, vec![]);
            relays.extend(relayed_as(&sent).iter().map(|_| local));
        }
        assert_eq!(place(&rig), stood, "{name}: the paused ship stands");
        assert_eq!(
            relays,
            (START..=8).collect::<Vec<u64>>(),
            "{name}: the ticks of the relays while a paused ship's row has a velocity"
        );
        park(&mut rig);
        let mut rests = Vec::new();
        for local in 9..=15 {
            let sent = step(&mut rig, local, UNIVERSE_AT_START + local, vec![]);
            rests.extend(relayed_as(&sent).iter().map(|_| local));
        }
        assert_eq!(
            rests,
            vec![9, BEAT],
            "{name}: the ticks of the relays when the ship rests"
        );
    }
}

/// The ship turns on the spot by `spin` (rad/s, in the realm's axes) from now on.
fn turn(rig: &mut Rig, spin: DVec3) {
    let now = rig.world.resource::<ClockSample>().universe_tick;
    let mut held = rig.world.resource_mut::<MovingChildren>();
    let stands = held.motion_of(hull()).expect("the ship is held");
    let (place, tier) = (stands.place(), stands.tier());
    let turning = AuthoredMotion::new(place, DVec3::ZERO, stands.orient(), spin, tier);
    held.adopt(hull(), turning, now);
}

/// ★ G-RELAY-TURN-ENDS (F8-16a; ruling PH83; the step 1 plan's §3.124 rule 16; FOUND by a review; written before its run): A
/// TURN THAT ENDED IS SAID TWICE. The ship turns on the spot by half a radian a second up to tick 4, and then its pilot stops
/// the turn. The relay goes out at the ticks 2, 3 and 4, in each of which the ship faces otherwise; ONCE MORE at tick 5, with
/// the facing of tick 4; and at the beat at tick 10 alone. The gateway reads how a thing turns off two words of it, so with no
/// second word of the last facing it turned the ship on until the beat. On two shard kinds (HR4). Predicted before the cure:
/// FAILS (no relay at tick 5).
///
/// **Example.** A pilot turns a parked ship on its pad toward the exit and lets the key go. A player who looks on from System
/// 7 sees the ship stop. Before, it turned on for half a second in the player's picture, and then it snapped back.
#[test]
fn g_relay_turn_ends_the_last_facing_of_a_turn_is_said_twice() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = quiet_rig(kind);
        turn(&mut rig, DVec3::Y * 0.5);
        let mut said = Vec::new();
        for local in START..=BEAT + 2 {
            if local == 5 {
                turn(&mut rig, DVec3::ZERO);
            }
            let sent = step(&mut rig, local, UNIVERSE_AT_START + local, vec![]);
            let motion = rig.world.resource::<MovingChildren>().motion_of(hull());
            let faces = motion.expect("the ship is held").orient();
            said.extend(relayed_as(&sent).iter().map(|_| (local, faces)));
        }
        let ticks: Vec<u64> = said.iter().map(|(at, _)| *at).collect();
        assert_eq!(ticks, [2, 3, 4, 5, BEAT], "{name}: the ticks of the relays");
        let turned = said.windows(2).map(|two| two[0].1 != two[1].1);
        assert_eq!(
            turned.collect::<Vec<bool>>(),
            [true, true, false, false],
            "{name}: whether the ship faces otherwise than in the relay before"
        );
    }
}

/// The shard of the realm's child in G-RELAY-HITCH.
const DOWN: NodeId = NodeId(67);

/// How many ticks after its arrival the realm still holds the picture that its child sent up once, on a shard of the
/// kind `kind` with `tick_hz` ticks in a second and a beat of `beat` ticks.
fn held_for(kind: NodeKind, tick_hz: u32, beat: u64) -> u64 {
    let mut rig = quiet_rig_at(kind, 1.0 / f64::from(tick_hz), beat);
    rig.world
        .insert_resource(ChildRealmNodes([(OTHER_REALM, DOWN)].into()));
    let picture = wire_msg(
        DOWN,
        MsgClass::Saga,
        &InterShardFlow::WindowRelay(vd_wire::intershard::WindowRelay {
            child: child_coord_of(OWN_REALM, OTHER_REALM),
            realm_fence: Fence(1),
            own: vd_wire::session_flow::seal_relay_statements(&[]),
            interior: Vec::new(),
        }),
    );
    let _ = step(&mut rig, START, UNIVERSE_AT_START, vec![picture]);
    let holds = |rig: &Rig| {
        rig.world
            .resource::<RelayHeld>()
            .statements_for(OTHER_REALM)
            .is_some()
    };
    assert!(holds(&rig), "precondition: the realm holds the picture");
    (1..=200)
        .find(|after| {
            let _ = step(&mut rig, START + after, UNIVERSE_AT_START + after, vec![]);
            !holds(&rig)
        })
        .expect("the realm lets the picture go within 200 ticks")
        - 1
}

/// ★ G-RELAY-HITCH (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (d), written before its
/// run): the shard's half. A quiet child sends its picture up once in each beat. Its shard stops for one second just
/// before a beat, so its parent hears nothing for one beat and one second: the parent holds the picture for exactly
/// that time and one tick more, and then lets it go. That is 31 ticks at 20 Hz with a beat of 10 ticks, and 76 ticks at
/// 50 Hz with a beat of 25. On two shard kinds (HR4). Predicted before the cure: FAILS (21 and 51 ticks: the limit was
/// written for a picture that goes out at each tick).
///
/// **Example.** All ships on the home planet are parked, so the planet tells its star system twice a second what its
/// picture holds. The planet's computer stops for one second. A player who looks at the planet from its star system sees
/// the ships all the time.
#[test]
fn g_relay_hitch_a_parent_holds_a_quiet_picture_for_one_beat_and_one_second() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            [held_for(kind, 20, 10), held_for(kind, 50, 25)],
            [31, 76],
            "{name}: how long it holds the picture (ticks): (at 20 Hz, at 50 Hz)"
        );
    }
}
