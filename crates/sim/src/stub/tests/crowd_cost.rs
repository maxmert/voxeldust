//! ★ F8-17b's TIMING READING OF A STAR SYSTEM FULL OF PILOTS (ruling PH83; the step 1 plan's §3.128): what a realm's computer
//! spends on the pilots who fly in it, step by step, and what it sends. A reading and no gate: run it in release.
//!
//! **Example.** A thousand pilots fly in System 7. In the first shape they are one crowd, and each one sees all of the others. In
//! the second shape each one is alone, 200 km from the next one.

use super::long_gap::{F, secs, system_rig_with, tick_to};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::containment::evaluate_realm_boundaries;
use crate::stub::{RelayHeld, relay::RelayHeldEntry};
use bevy_ecs::schedule::{IntoScheduleConfigs, Schedule};
use vd_core::geometry::{AoiConfig, ContainmentBand};
use vd_core::pose::Tier;
use vd_wire::session_flow::{RelayedStatement, seal_relay_statements};

/// How far a ship of 100 m is seen, metres: its size over the drawable angle, 1.15 mrad.
const SEEN_M: f64 = 87_000.0;
/// The speed of the ships, m/s.
const SPEED_MPS: f64 = 1_000.0;

/// One reading.
#[derive(Clone, Copy)]
struct Crowd {
    ships: u32,
    gateways: u32,
    /// From one ship to the next, metres.
    apart_m: f64,
    /// How many ships more stand parked beside them, each one [`BERTHS_M`] from the next one.
    parked: u32,
}

/// From one parked ship to the next, metres.
const BERTHS_M: f64 = 200.0;

/// The n-th ship.
fn ship(n: u32) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 7, n))
}

/// The gateway of the n-th ship's pilot.
fn gateway_of(n: u32, crowd: Crowd) -> NodeId {
    NodeId(20_000 + u64::from(n % crowd.gateways))
}

/// The computer of the n-th ship.
fn node_of(n: u32) -> NodeId {
    NodeId(30_000 + u64::from(n))
}

/// Where the n-th ship is at the tick `t`: the ships fly along Z side by side, in a square. The parked ones, which come behind them, stand in a square too.
fn at(n: u32, t: u64, crowd: Crowd) -> DVec3 {
    if n >= crowd.ships {
        let side = f64::from(crowd.parked).sqrt().ceil();
        let n = f64::from(n - crowd.ships);
        return DVec3::new(n % side, (n / side).floor(), 0.0) * BERTHS_M;
    }
    let side = f64::from(crowd.ships).sqrt().ceil();
    let (row, column) = ((f64::from(n) / side).floor(), f64::from(n) % side);
    DVec3::new(
        column * crowd.apart_m,
        row * crowd.apart_m,
        SPEED_MPS * secs(t),
    )
}

/// What a ship's computer says of the ship: an empty inside, and its look.
fn says(t: u64) -> Vec<u8> {
    let half = DVec3::splat(50.0);
    let bag = vd_core::look::self_look_bag(&Boundary::Aabb { half }, None);
    seal_relay_statements(&[
        RelayedStatement::Level {
            at: UniverseTick(t),
            rows: Vec::new(),
        },
        RelayedStatement::Body {
            subject: ship(0),
            stmt: BodyStmt::SelfLook { bag },
            authored_at: UniverseTick(t),
        },
    ])
}

/// Every word that keeps the crowd alive, as if it came at this tick: each ship's bit, each window's keep-alive (without its
/// re-assert), and each ship's relay, which speaks of the tick `said`. Whether the ships said these relays in this tick, so that they go on: `speaks`.
fn keeps_alive(rig: &mut Rig, crowd: Crowd, said: u64, speaks: bool) {
    let now = rig.world.resource::<ClockSample>().local_tick;
    let bits = (0..crowd.ships).map(|n| {
        let entry = ChildLiveEntry {
            home: node_of(n),
            fence: Fence(1),
            at: UniverseTick(100),
            last_seen: now,
        };
        (ship(n), entry)
    });
    rig.world.resource_mut::<ChildLiveness>().0.extend(bits);
    let own = says(said);
    let mut held = rig.world.resource_mut::<RelayHeld>();
    for n in 0..crowd.ships {
        let word = RelayHeldEntry {
            seen: now,
            fence: Fence(1),
            own: own.clone(),
            interior: Vec::new(),
        };
        held.hear(ship(n), word);
    }
    if !speaks {
        held.take_news();
    }
    rig.world.resource_mut::<OpenWindows>().stay(now);
}

/// Every gateway of the crowd says all of its windows on System 7 at this tick, each one with the number of the list that it was told: one for everybody, and
/// one round the ship of each of its pilots.
fn windows_say_themselves(rig: &mut Rig, crowd: Crowd) {
    let now = rig.world.resource::<ClockSample>().local_tick;
    let now = (now, window_life_ticks(&config()));
    let mut windows = rig.world.resource_mut::<OpenWindows>();
    let everybodys = (0..crowd.gateways).map(|n| (n, 0, WindowScope::Occupants));
    let pilots = (0..crowd.ships).map(|n| (n, u64::from(n) + 1, WindowScope::Child(ship(n))));
    for (n, window, scope) in everybodys.chain(pilots) {
        let place = (gateway_of(n, crowd), WindowId(window));
        let held = windows.number_told(place);
        windows.open(place, scope, held, now);
    }
}

/// System 7 with its crowd, some ticks behind their coming.
fn a_crowd(crowd: Crowd) -> Rig {
    let mut rig = system_rig_with(system_kind(), config());
    let own = config().realm;
    let door = ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0);
    let door = door.expect("a door's band");
    let seen = AoiConfig::for_velocity_safe(SEEN_M, 1.0, 2.0, 0.0, 0.05, 20, 0.0);
    let seen = seen.expect("a live band");
    let all = crowd.ships + crowd.parked;
    let ships = (0..all).map(|n| RealmRegion {
        band: door,
        aoi: seen,
        ..region_box(ship(n), Some(own), at(n, F - 5, crowd), DVec3::splat(50.0))
    });
    let space = region(own, Some(ROOT_REALM), DVec3::ZERO, 1.0e12);
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new([root_region(), space].into_iter().chain(ships).collect())
            .with_own_realm(own);
    // (★ CORRECTED, FOUND by a reader: each ship says how far it is seen. Without that word a ship of 100 m comes into range at 6.6 km alone, so a pilot of the
    // big crowd had some hundred ships in range and not a thousand, and none of the parked ones.)
    for n in 0..all {
        let at = (Fence(1), UniverseTick(F - 5));
        let mut regions = rig.world.resource_mut::<RealmRegions>();
        regions.set_child_reach(ship(n), at, SEEN_M as u64, 0);
    }
    rig.world.resource_mut::<RealmAuthority>().0 = Some(Fence(1));
    rig.world.insert_resource(ParentRealmNode(Some(ANCESTOR)));
    for n in 0..all {
        let place = LatticePos::from_metres(at(n, F - 5, crowd), Tier::Fine);
        let stands = n >= crowd.ships;
        let speed_mps = if stands { 0.0 } else { SPEED_MPS };
        let motion = AuthoredMotion::new(
            place,
            DVec3::Z * speed_mps,
            glam::DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
        );
        let mut book = rig.world.resource_mut::<MovingChildren>();
        book.adopt(ship(n), motion, UniverseTick(F - 5));
        if stands {
            book.integrator_mut().rest(ship(n));
        }
        let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
        leases.0.insert(ship(n), Fence(1));
        let mut nodes = rig.world.resource_mut::<ChildRealmNodes>();
        nodes.0.insert(ship(n), node_of(n));
    }
    windows_say_themselves(&mut rig, crowd);
    for t in F - 4..=F {
        // (The clock first: the words of this tick carry it.)
        rig.world.resource_mut::<ClockSample>().local_tick = TickId(t - 90);
        keeps_alive(&mut rig, crowd, F, true);
        drop(tick_to(&mut rig, t, vec![]));
    }
    rig
}

/// What waits in the outbox, by class: how many messages and how many bytes; and the outbox empty.
fn sent(rig: &mut Rig) -> BTreeMap<String, (usize, usize)> {
    let mut by_class: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (_, class, bytes, _) in rig.take_sent() {
        let entry = by_class.entry(format!("{class:?}")).or_default();
        entry.0 += 1;
        entry.1 += bytes.len();
    }
    by_class
}

/// The lowest time of `rounds` runs of `step`, milliseconds, each one behind `before`.
#[allow(clippy::disallowed_methods)]
fn lowest_ms(
    rig: &mut Rig,
    rounds: u32,
    step: &mut Schedule,
    mut before: impl FnMut(&mut Rig),
) -> f64 {
    let mut lowest = f64::MAX;
    for _ in 0..rounds {
        before(rig);
        rig.world.resource_mut::<OutboundBox>().0.clear();
        let start = std::time::Instant::now();
        step.run(&mut rig.world);
        lowest = lowest.min(start.elapsed().as_secs_f64() * 1e3);
    }
    lowest
}

/// One crowd's line: each step alone in an ordinary tick and on a beat, and what it sends.
fn read_a_crowd(crowd: Crowd) {
    let mut rig = a_crowd(crowd);
    let rounds = 5;
    let mut steps: Vec<(&str, Schedule)> = Vec::new();
    let mut add = |name: &'static str, systems: Schedule| steps.push((name, systems));
    let one = |build: &dyn Fn(&mut Schedule)| {
        let mut schedule = Schedule::default();
        build(&mut schedule);
        schedule
    };
    add(
        "the places",
        one(&|s| {
            s.add_systems((author_placements, crate::stub::told::tell_rows).chain());
        }),
    );
    add(
        "the scan",
        one(&|s| {
            s.add_systems(evaluate_realm_boundaries);
        }),
    );
    add(
        "the interest",
        one(&|s| {
            s.add_systems(evaluate_realm_aoi);
        }),
    );
    add(
        "the frames and the relays",
        one(&|s| {
            s.add_systems(emit_realm_frames);
        }),
    );
    add(
        "the rosters",
        one(&|s| {
            s.add_systems(emit_window_rosters);
        }),
    );
    println!(
        "    {} ships, {:.0} km apart, {} gateways, {} parked, {} pairs in range:",
        crowd.ships,
        crowd.apart_m / 1e3,
        crowd.gateways,
        crowd.parked,
        rig.world.resource::<crate::stub::ranges::Ranges>().pairs()
    );
    for (kind, is_beat) in [("a tick", false), ("a beat", true)] {
        // (A beat of this rig: a local tick that half a second divides.)
        let t = if is_beat { 1_090 } else { 1_091 };
        let (mut all_ms, mut all_bytes, mut all_words) = (0.0, 0, 0);
        for (name, step) in &mut steps {
            let ms = lowest_ms(&mut rig, rounds, step, |rig| {
                {
                    let mut clock = rig.world.resource_mut::<ClockSample>();
                    clock.universe_tick = UniverseTick(t);
                    clock.local_tick = TickId(t - 90);
                }
                keeps_alive(rig, crowd, if is_beat { t } else { F }, is_beat);
                if is_beat {
                    windows_say_themselves(rig, crowd);
                }
            });
            let said = sent(&mut rig);
            let words: usize = said.values().map(|(words, _)| words).sum();
            let bytes: usize = said.values().map(|(_, bytes)| bytes).sum();
            println!(
                "      {kind}: {name:<26} {ms:9.3} ms, {words:>8} messages, {:9.1} kB",
                bytes as f64 / 1e3
            );
            all_ms += ms;
            all_words += words;
            all_bytes += bytes;
        }
        println!(
            "      {kind}: {:<26} {all_ms:9.3} ms, {all_words:>8} messages, {:9.1} kB",
            "ALL",
            all_bytes as f64 / 1e3
        );
    }
}

/// ★ G-ONCE (rule (n)): what a gateway hears of a crowd in which everybody sees everybody. In a tick in which no ship says anything of itself: the level in
/// its parts, once, and to each pilot's window where the pilot's own ship is. Where each ship speaks: its word once to each gateway. Where the gateways say
/// their windows again: the realm's look to each gateway, and no word of a ship. (★ RESTATED by its stage S4t: and no list. Before, the whole list came to each
/// pilot's window at each beat.)
///
/// **Example.** Forty pilots of one gateway fly together in System 7, and each of the forty ships says twice a second what is in it. The gateway hears forty
/// such words. Before, it heard each of them forty times: 1 600.
#[test]
fn g_once_a_gateway_hears_each_word_once_however_many_pilots_look() {
    for (ships, gateways) in [(10, 1), (40, 1), (40, 2)] {
        let crowd = Crowd {
            ships,
            gateways,
            apart_m: 1_000.0,
            parked: 0,
        };
        let mut rig = a_crowd(crowd);
        let mut hears = |t: u64, speaks: bool, says_again: bool| {
            rig.world.resource_mut::<ClockSample>().local_tick = TickId(t - 90);
            keeps_alive(&mut rig, crowd, t, speaks);
            if says_again {
                windows_say_themselves(&mut rig, crowd);
            }
            let sent = tick_to(&mut rig, t, vec![]);
            let frames = window_frames(&sent);
            let (hops, levels): (Vec<_>, Vec<_>) = frames.into_iter().partition(|f| f.3.is_some());
            let rows: usize = levels.iter().map(|f| f.4.len()).sum();
            assert!(levels.len() < rows, "a part holds some ten rows");
            let words = sent.iter().filter(|(_, _, word)| {
                let word = postcard::from_bytes::<ShardToGateway>(word);
                matches!(word, Ok(ShardToGateway::WindowRelayed { .. }))
            });
            let (words, lists) = (words.count(), words_of_names(&sent).len());
            let rosters = window_static_rows(&sent).len();
            (
                rows,
                hops.len(),
                words,
                lists,
                window_bodies(&sent).len(),
                rosters,
            )
        };
        let (n, g) = (ships as usize, gateways as usize);
        let quiet = (n * g, n, 0, 0, 0, 0);
        assert_eq!(
            hears(F + 1, false, false),
            quiet,
            "{n} pilots, {g} gateways"
        );
        assert_eq!(hears(F + 2, true, false), (n * g, n, n * g, 0, 0, 0));
        assert_eq!(hears(F + 3, false, false), quiet);
        assert_eq!(hears(F + 4, false, true), (n * g, n, 0, 0, g, 0));
        assert_eq!(hears(F + 5, false, false), quiet);
    }
}

/// ★ A STAR SYSTEM FULL OF PILOTS: 100, 300 and 1 000 ships that fly, in one crowd and each one alone, for one gateway and for four.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_a_star_system_full_of_pilots() {
    let ask = std::env::var("VD_CROWD").unwrap_or_default();
    let asked: Vec<f64> = ask.split(',').filter_map(|n| n.parse().ok()).collect();
    let cases = if let [ships, gateways, apart_m] = asked[..] {
        vec![(ships as u32, gateways as u32, apart_m)]
    } else {
        vec![
            (100, 1, 1_000.0),
            (300, 1, 1_000.0),
            (1_000, 1, 1_000.0),
            (1_000, 4, 1_000.0),
            (100, 1, 200_000.0),
            (300, 1, 200_000.0),
            (1_000, 1, 200_000.0),
        ]
    };
    for (ships, gateways, apart_m) in cases {
        read_a_crowd(Crowd {
            ships,
            gateways,
            apart_m,
            parked: 0,
        });
    }
}

/// ★ A PORT FULL OF PARKED SHIPS (stage S5): a hundred pilots fly beside 1 000 and 10 000 ships that stand, and each pilot has all of them in range. What does a
/// tick cost the star system's computer, and what does the one gateway of these pilots hear? And how many bytes is one still row?
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_a_port_full_of_parked_ships() {
    println!("    one still row: {} bytes", one_still_row());
    for parked in [0, 1_000, 10_000] {
        read_a_crowd(Crowd {
            ships: 100,
            gateways: 1,
            apart_m: 1_000.0,
            parked,
        });
    }
}

/// How many bytes the row of a parked ship holds in a word of the still list, far out in its star system.
fn one_still_row() -> usize {
    let (realm, at_m) = (ship(9), DVec3::new(9.1e12, 8.0e12, 7.0e12));
    let space = FrameRef::SystemSpace { system_seed: 7 };
    let row = RealmSnap {
        realm,
        frame: frame_of(realm),
        pose: StampedPose::at_rest(space, at_m, UniverseTick(F)),
    };
    postcard::to_allocvec(&row).expect("a row encodes").len()
}

/// One run of one system, milliseconds.
#[allow(clippy::disallowed_methods)]
fn once_ms(rig: &mut Rig, step: &mut Schedule) -> f64 {
    rig.world.resource_mut::<OutboundBox>().0.clear();
    let start = std::time::Instant::now();
    step.run(&mut rig.world);
    start.elapsed().as_secs_f64() * 1e3
}

fn only_the_interest() -> Schedule {
    let mut schedule = Schedule::default();
    schedule.add_systems(evaluate_realm_aoi);
    schedule
}

/// ★ A GALAXY'S FIRST LOOK: a realm with 279 380 children that stand, each seen from ten astronomical units on, starts with one pilot in it, and with a
/// hundred. The first run numbers the children and builds their index; what do the first run and the later ones cost?
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_a_galaxys_first_look() {
    const CENSUS: u64 = 279_380;
    let own = config().realm;
    let seen = AoiConfig::for_velocity_safe(1.5e12, 1.0, 2.0, 0.0, 0.05, 20, 0.0);
    let seen = seen.expect("a live band");
    for pilots in [1, 100] {
        let mut dice = vd_core::rng::SplitMix64::new(5);
        let mut unit = || (dice.next_u64() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0;
        let mut rig = system_rig_with(system_kind(), config());
        let stars = (0..CENSUS).map(|n| RealmRegion {
            aoi: seen,
            ..region_box(
                RealmId::Station(n),
                Some(own),
                DVec3::new(unit(), unit(), unit()) * 4.0e15,
                DVec3::splat(1.0e9),
            )
        });
        let space = region(own, Some(ROOT_REALM), DVec3::ZERO, 1.0e16);
        let all = [root_region(), space].into_iter().chain(stars).collect();
        *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(all).with_own_realm(own);
        rig.world.resource_mut::<RealmAuthority>().0 = Some(Fence(1));
        for n in 0..pilots {
            let (session, entity) = (SessionId(u128::from(n) + 1), player(n + 1));
            insert_owned_dot(&mut rig, session, entity, DVec3::X * 1.0e13 * f64::from(n));
        }
        let mut places = Schedule::default();
        places.add_systems(author_placements);
        let mut interest = only_the_interest();
        for (run, t) in (F + 1..=F + 8).enumerate() {
            {
                let mut clock = rig.world.resource_mut::<ClockSample>();
                clock.universe_tick = UniverseTick(t);
                clock.local_tick = TickId(t - 90);
            }
            let book_ms = once_ms(&mut rig, &mut places);
            let ms = once_ms(&mut rig, &mut interest);
            let ranges = rig.world.resource::<crate::stub::ranges::Ranges>();
            println!(
                "    {pilots:>3} pilots, run {run}: the places {book_ms:9.3} ms, the interest {ms:9.3} ms, {} pairs judged, {} held",
                ranges.judged,
                ranges.pairs()
            );
        }
    }
}

/// ★ A HUNDRED SHIPS LEAVE IN ONE TICK a crowd of a thousand that all see each other: what the next look costs beside an ordinary one.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_a_hundred_ships_leave_together() {
    let crowd = Crowd {
        ships: 1_000,
        gateways: 1,
        apart_m: 1_000.0,
        parked: 0,
    };
    let mut rig = a_crowd(crowd);
    let mut interest = only_the_interest();
    let mut places = Schedule::default();
    places.add_systems(author_placements);
    let mut left = 0;
    for t in F + 1..=F + 9 {
        {
            let mut clock = rig.world.resource_mut::<ClockSample>();
            clock.universe_tick = UniverseTick(t);
            clock.local_tick = TickId(t - 90);
        }
        keeps_alive(&mut rig, crowd, F, false);
        let leave = if t % 3 == 0 { 100 } else { 0 };
        for n in left..left + leave {
            let world = &mut rig.world;
            world.resource_mut::<MovingChildren>().release(ship(n));
            world.resource_mut::<RealmRegions>().release_child(ship(n));
        }
        left += leave;
        once_ms(&mut rig, &mut places);
        let ms = once_ms(&mut rig, &mut interest);
        println!("    tick {t}: {leave:>3} ships leave, the interest {ms:9.3} ms");
    }
}
