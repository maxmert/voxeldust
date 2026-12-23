//! ★ F8-15c (ruling PH83; the step 1 plan's §3.120): the gateway's own passes with many players — the rig of a fleet,
//! and the readings of what one tick of the gateway costs with it.

use super::*;
use bevy_ecs::prelude::IntoScheduleConfigs;

/// The shape of a fleet: how many players fly, what each picture shows.
#[derive(Clone, Copy, Debug)]
struct Fleet {
    /// The players.
    players: u64,
    /// The ships that they fly in: player `k` flies in ship `k % ships`.
    ships: u64,
    /// The planets of System 7 that move in each picture (each one with a look, a charter and a solved ground).
    planets: u64,
    /// The hulls that stand parked in the realm which holds the ships (its static roster).
    parked: u64,
}

/// Ship `k` of a fleet, and the computer that runs it.
fn fleet_ship(k: u64) -> (EntityId, NodeId) {
    (EntityId(u128::from(1_000_000 + k)), NodeId(20_000 + k))
}

/// The client of player `k` of a fleet.
fn fleet_client(k: u64) -> NodeId {
    NodeId(100_000 + k)
}

/// The realm of parked hull `k`.
fn parked_hull(k: u64) -> RealmId {
    RealmId::Ship(EntityId(u128::from(5_000_000 + k)))
}

/// The frame of a realm of a fleet's world.
fn frame_of(realm: RealmId) -> FrameRef {
    match realm {
        RealmId::System(system_seed) => FrameRef::SystemSpace { system_seed },
        RealmId::Galaxy(galaxy_seed) => FrameRef::GalaxySpace { galaxy_seed },
        RealmId::Planet(planet_seed) => FrameRef::PlanetCentered { planet_seed },
        RealmId::Ship(ship) => FrameRef::ShipLocal { ship },
        _ => FrameRef::UniverseSpace,
    }
}

/// One row of a level: `realm` at `x_m` metres from the author's centre.
fn row_at(author: RealmId, realm: RealmId, x_m: f64, at: UniverseTick) -> RealmSnap {
    RealmSnap {
        realm,
        frame: frame_of(realm),
        pose: StampedPose::at_rest(frame_of(author), DVec3::new(x_m, 0.0, 0.0), at),
    }
}

/// ★ A FLEET (F8-15c): each player is in the game aboard its ship, every ship in System 7 of Galaxy 1. Each session
/// reads its own ship's computer, and its chain is Universe, Galaxy 1, System 7 and its ship. The three realms above
/// have a known computer. No window is open yet: the gateway's own pass opens them.
fn a_fleet(fleet: Fleet) -> Rig {
    let mut rig = Rig::new();
    let mut sessions = GatewaySessions::default();
    let mut outbox = OutboundBox::default();
    for (realm, node) in [
        (RealmId::Universe, 1_000),
        (RealmId::Galaxy(1), 1_001),
        (RealmId::System(7), 1_002),
    ] {
        sessions.realm_heads.insert(realm, NodeId(node));
    }
    for k in 0..fleet.players {
        let (ship, node) = fleet_ship(k % fleet.ships);
        let (sid, client) = (SessionId(u128::from(k)), fleet_client(k));
        let mut session = active_session();
        session.client = client;
        session.phase = SessionPhase::Active {
            entity: EntityId(u128::from(k)),
        };
        session.home_shard = Some(node);
        session.lineage = vec![
            RealmId::Universe,
            RealmId::Galaxy(1),
            RealmId::System(7),
            RealmId::Ship(ship),
        ];
        sessions.by_client.insert(client, sid);
        sessions.by_session.insert(sid, session);
        let opened = sessions.open_sub(
            sid,
            node,
            FrameRef::ShipLocal { ship },
            Fence(1),
            &mut outbox,
        );
        assert_eq!(opened, Some(SubId(0)));
    }
    rig.world.insert_resource(sessions);
    rig
}

/// What the authors say once: each realm's own look, each planet's look and charter, and the roster of the parked hulls
/// with the verdict that names them.
fn say_the_looks(rig: &mut Rig, fleet: Fleet) {
    let at = UniverseTick(99);
    let (system, hull) = (RealmId::System(7), parked_hull);
    let hull_look = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 20.0 });
    let sessions = &mut *rig.world.resource_mut::<GatewaySessions>();
    let looks = &mut sessions.looks;
    for held in sessions.windows.all_mut() {
        let author = held.author();
        let look = |bag: Vec<u8>| BodyStmt::SelfLook { bag };
        let mut say = |realm: RealmId, stmt: &BodyStmt| {
            assert!(held.ingest.ingest_look(looks, realm, stmt, at));
        };
        say(author, &look(hull_look.clone()));
        let in_the_system = u64::from(author == system);
        for p in 0..fleet.planets * in_the_system {
            let bag = planet_look_bag(p, 6.4e6, [p, 2]);
            say(RealmId::Planet(p), &look(bag));
            let charter = BodyStmt::Charter {
                bag: planet_charter_bag(),
            };
            say(RealmId::Planet(p), &charter);
        }
        let parked = fleet.parked * in_the_system;
        for k in 0..parked {
            say(hull(k), &look(hull_look.clone()));
        }
        // A real parent's verdict names each child in range: the planets and the parked hulls.
        let planets = (0..fleet.planets * in_the_system).map(RealmId::Planet);
        let named: Vec<RealmId> = planets.chain((0..parked).map(hull)).collect();
        held.ingest.ingest_membership(&named, &[]);
        let rows = (0..parked).map(|k| row_at(system, hull(k), 1.0e6 + 100.0 * k as f64, at));
        held.ingest.ingest_static_rows(rows.collect(), at);
    }
}

/// The level that `held`'s author states for tick `at`: System 7 names its planets and the ship that the window asks
/// about, each realm above names the one realm of the chain, and a ship names no child.
fn level_of(held: &GatewayWindow, fleet: Fleet, at: UniverseTick) -> window::WindowLevel {
    let author = held.author();
    let in_the_system = u64::from(author == RealmId::System(7));
    let planets = (0..fleet.planets * in_the_system)
        .map(|p| row_at(author, RealmId::Planet(p), 1.0e9 * (p + 1) as f64, at));
    let asked = child_of(held.scope());
    window::WindowLevel {
        at,
        hop: asked.map(|child| vd_wire::session_flow::HopRow {
            child,
            placement: vd_core::frame::FramePlacement::moving(
                DVec3::new(-5.0e8, 0.0, 0.0),
                DVec3::ZERO,
            ),
        }),
        rows: planets
            .chain(asked.map(|child| row_at(author, child, 5.0e8, at)))
            .collect(),
    }
}

/// How long `pass` took, in milliseconds.
// The seam ban targets PRODUCTION wall-clock reads; a reading of elapsed time is exactly what Instant is for (the
// SPIKE-2a exemption, same reasoning).
#[allow(clippy::disallowed_methods)]
fn took_ms<T>(pass: impl FnOnce() -> T) -> (f64, T) {
    let started = std::time::Instant::now();
    let out = pass();
    (started.elapsed().as_secs_f64() * 1.0e3, out)
}

/// The steps of one tick that a reading names, in the order of its numbers. The last one is what a tick does for each
/// session beside its picture: the sweep of its closing subscriptions, its lease, its login and the readiness sample.
const STEPS: [&str; 6] = [
    "the frames in",
    "the window pass",
    "the picture pass",
    "one message of each client",
    "the drawn grounds",
    "the passes over the sessions alone",
];

/// Run one tick of `fleet`'s gateway at the local tick `tick` and give the time of each of [`STEPS`], with the bytes
/// and the number of the messages that the tick sends.
fn one_tick(
    rig: &mut Rig,
    passes: &mut [Schedule; 3],
    fleet: Fleet,
    tick: u64,
) -> ([f64; 6], usize, usize) {
    let tuning = window_tuning(rig.world.resource::<GatewayConfig>());
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let levels: Vec<window::WindowLevel> = sessions
        .windows
        .all()
        .map(|(_, held)| level_of(held, fleet, UniverseTick(tick)))
        .collect();
    let (frames_ms, refused) = took_ms(|| {
        sessions
            .windows
            .all_mut()
            .zip(levels)
            .filter_map(|(held, level)| {
                (held.ingest.ingest_frame(level, &tuning) != window::Ingested::Applied).then_some(1)
            })
            .sum::<u32>()
    });
    assert_eq!(refused, 0, "each frame is whole");
    rig.world.resource_mut::<ClockSample>().local_tick = TickId(tick);
    let (windows_ms, ()) = took_ms(|| passes[0].run(&mut rig.world));
    let (pictures_ms, ()) = took_ms(|| passes[1].run(&mut rig.world));
    let (config, sessions) = (
        rig.world.resource::<GatewayConfig>(),
        rig.world.resource::<GatewaySessions>(),
    );
    let (senders_ms, shards) = took_ms(|| {
        (0..fleet.players)
            .filter(|&k| is_routable_shard(config, sessions, fleet_client(k)))
            .count()
    });
    assert_eq!(shards, 0, "no client is a shard");
    let (grounds_ms, drawn) = took_ms(|| super::super::artifact::drawn_artifacts(sessions).len());
    assert_eq!(drawn as u64, fleet.planets, "each planet states its ground");
    let mut outbox = rig.world.resource_mut::<OutboundBox>();
    let sent = std::mem::take(&mut outbox.0);
    let bytes = sent.iter().map(|(_, _, bytes, _)| bytes.len()).sum();
    let (alone_ms, _) = took_ms(|| {
        let world = &mut rig.world;
        world.resource_mut::<GatewaySessions>().sweep_draining();
        passes[2].run(world);
        world
            .resource::<GatewaySessions>()
            .freshest_session_confirmed()
    });
    let took = [
        frames_ms,
        windows_ms,
        pictures_ms,
        senders_ms,
        grounds_ms,
        alone_ms,
    ];
    (took, sent.len(), bytes)
}

/// The rig of `fleet` after its first tick, tick 101, and the passes of [`one_tick`], each one in its own schedule.
fn a_flying_fleet(fleet: Fleet) -> (Rig, [Schedule; 3]) {
    let mut rig = a_fleet(fleet);
    let mut passes = [(); 3].map(|()| vd_sim::schedule::tick_schedule());
    passes[0].add_systems(drive_windows);
    passes[1].add_systems(compose_scenes);
    let alone = (
        self_fence_lapsed_sessions,
        expire_home_bootstrap,
        drive_pending_sessions,
        renew_and_recheck_sessions,
    );
    passes[2].add_systems(alone.chain());
    passes[0].run(&mut rig.world);
    let open = rig.world.resource::<GatewaySessions>().windows_open_count();
    assert_eq!(open as u64, 2 * fleet.ships + 2, "the windows");
    say_the_looks(&mut rig, fleet);
    let _the_first = one_tick(&mut rig, &mut passes, fleet, 101);
    (rig, passes)
}

/// ★ G-PASS-WORK (F8-15c, ruling PH83; asked for by the review of its code): WHAT A TICK MAKES, IT MAKES ONCE FOR EACH
/// REALM THAT PLAYERS STAND IN, and what it reads off all the windows, it reads once. Two players and then fifty fly in
/// one hull, then fifty in fifty hulls, with twenty planets and ten parked hulls in each picture. PREDICTED: PASSES; it
/// FAILS where a player makes a catalog, a chain, a fold, its looks or its rows again, or where a player's own pass
/// walks over the windows.
#[test]
fn g_pass_work_a_tick_makes_each_picture_once_for_each_realm() {
    let work = |players, ships| {
        let fleet = Fleet {
            players,
            ships,
            planets: 20,
            parked: 10,
        };
        let (mut rig, mut passes) = a_flying_fleet(fleet);
        // An ordinary tick, and one on the beat, which states each level again.
        [102, 125].map(|tick| {
            let folds = rig.stats().window_folds;
            crate::tally::take();
            let (_, messages, _) = one_tick(&mut rig, &mut passes, fleet, tick);
            let made = crate::tally::take();
            assert!(messages as u64 >= players, "each player hears its picture");
            (made, rig.stats().window_folds - folds)
        })
    };
    // Two of the walks are the rig's own: it says the frame of each window.
    let made = |ships, walks| {
        let made = [
            ("a walk over the windows", walks),
            ("a catalog", 1),
            ("a chain", ships),
            ("the encoded rows of a picture", ships),
        ];
        (BTreeMap::from(made), ships)
    };
    for (players, ships) in [(2, 1), (50, 1), (50, 50)] {
        assert_eq!(
            work(players, ships),
            [made(ships, 2 + 3), made(ships, 2 + 4)],
            "[G-PASS-WORK] {players} players in {ships} hulls"
        );
    }
}

/// ★ G-GATEWAY-COST (F8-15c, ruling PH83; the step 1 plan's §3.120; a reading in a release build on this Mac, not a
/// gate; its prediction written before its run): one tick of the gateway with a fleet, five ordinary ticks and one tick
/// of the keep-alive beat. The reading names each of [`STEPS`] (the smallest and the largest of the five) and the
/// beat's own.
///
/// `cargo test --release -p vd-connection-plane --lib g_gateway_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_gateway_cost_one_tick_with_a_fleet_of_players_in_their_own_ships() {
    let fleet = |players, ships, planets, parked| Fleet {
        players,
        ships,
        planets,
        parked,
    };
    for fleet in [
        fleet(100, 100, 20, 0),
        fleet(300, 300, 20, 0),
        fleet(1_000, 1_000, 20, 0),
        fleet(2_000, 2_000, 20, 0),
        fleet(1_000, 1, 20, 0),
        fleet(1_000, 1_000, 200, 0),
        fleet(100, 100, 20, 1_000),
        fleet(10, 10, 20, 10_000),
    ] {
        let (mut rig, mut passes) = a_flying_fleet(fleet);
        let mut spread = [[f64::MAX, 0.0]; 6];
        let mut sent = (0, 0);
        for tick in 102..107 {
            let (took, messages, bytes) = one_tick(&mut rig, &mut passes, fleet, tick);
            sent = (messages, bytes);
            for (slot, took) in spread.iter_mut().zip(took) {
                *slot = [slot[0].min(took), slot[1].max(took)];
            }
        }
        let beat = one_tick(&mut rig, &mut passes, fleet, 125);
        assert_eq!(rig.stats().window_chains_held, fleet.players);
        println!("G-GATEWAY-COST, {fleet:?}:");
        for (k, step) in STEPS.iter().enumerate() {
            println!(
                "  {step}: {:.3} to {:.3} ms a tick; on the beat {:.3} ms",
                spread[k][0], spread[k][1], beat.0[k]
            );
        }
        println!(
            "  a tick sends {} messages of {} bytes; the beat {} of {}",
            sent.0, sent.1, beat.1, beat.2
        );
    }
}

/// The planet that a crowd stands on, its radius, and the band of its solved ground (its lowest and highest metres and
/// its sea).
const CROWDED: (RealmId, f64, (i32, i32, i16)) = (
    RealmId::Planet(10),
    super::story::GROUND_R_M,
    (-7_000, 8_000, 0),
);

/// The spread of a crowd's places: player `k`'s unit direction from the planet's centre, each one about 60 m from the
/// next one round one place.
fn crowd_dir(k: u64) -> DVec3 {
    let (a, b) = ((k % 32) as f64 * 1.0e-5, (k / 32) as f64 * 1.0e-5);
    DVec3::new(0.6 + a, 0.05 + b, 0.8).normalize()
}

/// ★ A CROWD ON THE GROUND (F8-15c): `n` players who stand `above_m` metres over one planet's radius, each one at its
/// own place, and this gateway holds the planet's look, its charter and its whole artifact.
fn a_crowd(n: u64, above_m: f64) -> GatewaySessions {
    let (home, radius_m, band) = CROWDED;
    let mut sessions = GatewaySessions::default();
    cache_whole(&mut sessions, home, [1, 2], 1, 100);
    let mut ingest = window::WindowIngest::default();
    let looks = &mut sessions.looks;
    let at = UniverseTick(5);
    let look = BodyStmt::SelfLook {
        bag: planet_look_bag(10, radius_m, [1, 2]),
    };
    let charter = BodyStmt::Charter {
        bag: planet_charter_bag(),
    };
    assert!(ingest.ingest_look(looks, home, &look, at));
    assert!(ingest.ingest_look(looks, home, &charter, at));
    let bag = window::composed_look(home, &[&ingest]).expect("the planet's look is held");
    let body = crate::look::body_of_bag(&bag).expect("a planet with a charter is a body");
    let held = sessions.artifacts.get_mut(&home).expect("cached above");
    held.band = band;
    held.levels = vd_terrain::artifact::pyramid_levels(&body.macro_lattice().expect("a lattice"));
    let own = GatewayWindow::new(SHARD, WindowScope::Occupants, home);
    sessions.windows.open(WindowId(1), heard(own, ingest));
    for k in 0..n {
        let mut session = session_drawing(home, &[]);
        tell_the_looks(&mut session, &sessions.windows, &mut sessions.looks);
        session.client = fleet_client(k);
        session.eye.at = Some((home, (crowd_dir(k) * (radius_m + above_m)).to_array()));
        sessions
            .by_session
            .insert(SessionId(u128::from(k)), session);
    }
    sessions
}

/// ★ G-GROUND-BEAT (F8-15c, ruling PH83; the step 1 plan's §3.120; a reading in a release build on this Mac, not a
/// gate; its prediction written before its run): one beat of the ground's serve for a crowd on one planet, and the one
/// call that names the fine tiles of one view, by its height.
///
/// `cargo test --release -p vd-connection-plane --lib g_ground_beat -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_ground_beat_one_serve_for_a_crowd_on_one_planet() {
    use vd_terrain::fine::level::FineLevel;
    let (home, radius_m, band) = CROWDED;
    let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
    let sessions = a_crowd(1, 2.0);
    let ingest = &sessions.windows[&WindowId(1)].ingest;
    let bag = window::composed_look(home, &[ingest]).expect("a look");
    let (body_ms, read) = took_ms(|| {
        let reads = (0..100).map(|_| crate::look::body_of_bag(&bag));
        reads.collect::<Vec<_>>()
    });
    let body = read[0].expect("a body");
    println!(
        "G-GROUND-BEAT: the body read off its look {:.4} ms",
        body_ms / 100.0
    );
    for above_m in [2.0, 3.0e3, 5.0e4, 6.0e5, 6.0e6] {
        for level in [FineLevel::L1, FineLevel::L2] {
            let dir = crowd_dir(0).to_array();
            let (ms, named) = took_ms(|| {
                let calls = (0..20).map(|_| {
                    let radial_m = radius_m + above_m;
                    vd_terrain::artifact::fine_needs_of_head(
                        level, &body, band, dir, radial_m, pixel_rad,
                    )
                    .len()
                });
                calls.collect::<Vec<_>>()
            });
            println!(
                "  {above_m} m up, level {}: {} tiles named, {:.4} ms a call",
                level.id(),
                named[0],
                ms / 20.0
            );
        }
    }
    for (n, above_m) in [(1, 2.0), (10, 2.0), (100, 2.0), (1_000, 2.0), (100, 6.0e5)] {
        let mut sessions = a_crowd(n, above_m);
        let mut stats = GatewayStats::default();
        let mut outbox = OutboundBox::default();
        let mut took = Vec::new();
        for beat in 1..4 {
            let clock = ClockSample {
                local_tick: TickId(25 * beat),
                universe_tick: UniverseTick(100),
                epoch: EpochId(1),
                synced: true,
            };
            let (ms, ()) = took_ms(|| {
                super::super::artifact::serve_artifacts(
                    &config(),
                    &clock,
                    &BTreeMap::from([(home, [1, 2])]),
                    &mut sessions,
                    &mut stats,
                    &mut outbox,
                );
            });
            took.push(ms);
        }
        println!("  a crowd of {n}, {above_m} m up: a beat {took:.3?} ms");
    }
}
