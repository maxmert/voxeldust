//! ★ F8-15c (ruling PH83; the step 1 plan's §3.120): the gateway's own passes with many players — the rig of a fleet,
//! and the readings of what one tick of the gateway costs with it.

use super::ground::{ground_part, levels_of, plants_part, rows_part};
use super::*;
use crate::gateway::artifact::{GatewayArtifact, cache_artifact_part};
use crate::gateway::ground::{OPEN_STEPS, STEPS_PER_TICK};
use bevy_ecs::prelude::IntoScheduleConfigs;
use vd_core::ground_place::{Place, PlaceId};
use vd_terrain::fine::place::PlaceName;
use vd_wire::channels::BulkMsg;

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
        sessions.realm_heads.is_given(realm, NodeId(node));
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
        session.realm = Some(RealmId::Ship(ship));
        let system = [RealmId::Universe, RealmId::Galaxy(1), RealmId::System(7)];
        sessions
            .parents
            .stand(&[system[0], system[1], system[2], RealmId::Ship(ship)]);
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

/// What the authors say once: each realm's own look, each planet's look and charter, and the roster of the parked hulls to everybody; to the lookers in
/// each realm the verdict that names the planets and the parked hulls, and the end of the opening (F8-17b, rule (n)).
fn say_the_looks(rig: &mut Rig, fleet: Fleet) {
    let at = UniverseTick(99);
    let (system, hull) = (RealmId::System(7), parked_hull);
    let hull_look = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 20.0 });
    let tuning = window_tuning(rig.world.resource::<GatewayConfig>());
    let sessions = &mut *rig.world.resource_mut::<GatewaySessions>();
    let looks = &mut sessions.looks;
    for held in sessions.windows.all_mut() {
        let author = held.author().expect("a window with a name");
        let in_the_system = u64::from(author == system);
        let parked = fleet.parked * in_the_system;
        if child_of(held.scope()).is_some() {
            // A real parent's verdict names each child in range: the planets and the parked hulls.
            let planets = (0..fleet.planets * in_the_system).map(RealmId::Planet);
            let named: Vec<RealmId> = planets.chain((0..parked).map(hull)).collect();
            held.ingest.ingest_membership(&named, &[]);
            held.ingest.ingest_static_rows(Vec::new(), at, &tuning);
            continue;
        }
        let look = |bag: Vec<u8>| BodyStmt::SelfLook { bag };
        let mut say = |realm: RealmId, stmt: &BodyStmt| {
            assert!(held.ingest.ingest_look(looks, realm, stmt, at));
        };
        say(author, &look(hull_look.clone()));
        for p in 0..fleet.planets * in_the_system {
            let bag = planet_look_bag(p, 6.4e6, [p, 2]);
            say(RealmId::Planet(p), &look(bag));
            let charter = BodyStmt::Charter {
                bag: planet_charter_bag(),
            };
            say(RealmId::Planet(p), &charter);
        }
        for k in 0..parked {
            say(hull(k), &look(hull_look.clone()));
        }
        let rows = (0..parked).map(|k| row_at(system, hull(k), 1.0e6 + 100.0 * k as f64, at));
        held.ingest.ingest_whole_roster(rows.collect(), at);
    }
}

/// What `held`'s author says there for tick `at` (F8-17b, rule (n)). To everybody: System 7 names its planets, each realm above names the one realm of the
/// chain, and a ship names nobody. To the lookers in one of its children: where that child stands. To those who stand in the realm itself nothing.
///
/// (No pilot of a fleet has another one in range, so System 7 names no hull here. A crowd that is in one range has a reading of its own:
/// [`reading_a_crowd_in_one_star_system_at_the_gateway`].)
fn level_of(held: &GatewayWindow, fleet: Fleet, at: UniverseTick) -> Option<window::WindowLevel> {
    let author = held.author().expect("a window with a name");
    let rows = match author {
        RealmId::System(_) => (0..fleet.planets)
            .map(|p| row_at(author, RealmId::Planet(p), 1.0e9 * (p + 1) as f64, at))
            .collect(),
        RealmId::Galaxy(_) => vec![row_at(author, RealmId::System(7), 5.0e8, at)],
        RealmId::Universe => vec![row_at(author, RealmId::Galaxy(1), 5.0e8, at)],
        _ => Vec::new(),
    };
    let nothing = window::WindowLevel {
        at,
        hop: None,
        rows: Vec::new(),
    };
    match child_of(held.scope()) {
        None => Some(window::WindowLevel { rows, ..nothing }),
        Some(child) if child == author => None,
        Some(child) => {
            let placement =
                vd_core::frame::FramePlacement::moving(DVec3::new(-5.0e8, 0.0, 0.0), DVec3::ZERO);
            let hop = Some(vd_wire::session_flow::HopRow { child, placement });
            Some(window::WindowLevel { hop, ..nothing })
        }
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
    let config = rig.world.resource::<GatewayConfig>().clone();
    let world = &mut rig.world;
    let sessions = world.resource::<GatewaySessions>();
    let words = sessions.windows.all().filter_map(|(id, held)| {
        let level = level_of(held, fleet, UniverseTick(tick))?;
        Some((held.shard(), id, level))
    });
    let words: Vec<(NodeId, WindowId, window::WindowLevel)> = words.collect();
    let said = words.len() as u64;
    let heard = world.resource::<GatewayStats>().window_rows_ingested;
    let (frames_ms, ()) = took_ms(|| {
        let hears = |world: &mut World, mut sessions: bevy_ecs::prelude::Mut<GatewaySessions>| {
            let mut stats = world.resource_mut::<GatewayStats>();
            for (from, id, level) in words {
                let row = WindowRow::Level {
                    level,
                    part: 0,
                    parts: 1,
                };
                on_window_row(from, id, row, &config, &mut sessions, &mut stats);
            }
        };
        world.resource_scope(hears);
    });
    let heard = world.resource::<GatewayStats>().window_rows_ingested - heard;
    assert_eq!(heard, said, "each frame is whole");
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
    // Of each ship its own two windows, and the one round it in System 7; what System 7 says to everybody; the galaxy's two, and the universe's.
    let open = rig.world.resource::<GatewaySessions>().windows_open_count();
    assert_eq!(open as u64, 3 * fleet.ships + 1 + 2 + 2, "the windows");
    say_the_looks(&mut rig, fleet);
    let _the_first = one_tick(&mut rig, &mut passes, fleet, 101);
    (rig, passes)
}

/// ★ G-PASS-WORK (F8-15c, ruling PH83; asked for by the review of its code): WHAT A TICK MAKES, IT MAKES ONCE FOR EACH
/// REALM THAT PLAYERS STAND IN, and what it reads off all the windows, it reads once. Two players and then fifty fly in
/// one hull, then fifty in fifty hulls, with twenty planets and ten parked hulls in each picture. PREDICTED: PASSES; it
/// FAILS where a player makes a catalog, a chain, a fold, its looks or its rows again, or where a player's own pass
/// walks over the windows.
///
/// ★ AND WHERE NOTHING HAPPENS NOTHING IS LOOKED FOR (F8-16c, the step 1 plan's §3.126 item 6): each computer says its tick, and
/// nobody comes or leaves. So no fold asks what a computer knows of a realm, and no level is searched for one that left.
/// PREDICTED: FAILS before the two savings. RUN then: 4 / 4 / 100 looks a tick (two a fold; the fold of a realm with a second
/// player is made twice, by the instrument of §2.14) and 4 / 4 / 102 searches (one a window).
///
/// ★ The windows of this rig are some ticks old. So each fold asks the galaxy's window and the universe's who left the hull, and
/// the universe's who left System 7, twice each (F8-17b, `Folding::told_elsewhere`). Two seconds later nobody asks:
/// `g_quiet_fold_nobody_aboard_and_nobody_gone_cost_nothing`.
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
    // One of the walks is the rig's own: it says the frame of each window.
    let made = |players, ships, walks| {
        let folds = ships + u64::from(players > ships);
        let made = [
            ("a look into a further window of a way", 2 * 3 * folds),
            ("a walk over the windows", walks),
            ("a catalog", 1),
            ("a chain", ships),
            ("a picture that the next one goes on from", ships),
            ("the encoded rows of a picture", ships),
        ];
        (BTreeMap::from(made), ships)
    };
    for (players, ships) in [(2, 1), (50, 1), (50, 50)] {
        assert_eq!(
            work(players, ships),
            [1 + 3, 1 + 4].map(|walks| made(players, ships, walks)),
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
    crate::tally::RESTS.set(true);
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
    let bag = window::composed_look(home, &[ingest.view()]).expect("the planet's look is held");
    let body = crate::look::body_of_bag(&bag).expect("a planet with a charter is a body");
    let held = sessions.artifacts.get_mut(&home).expect("cached above");
    held.band = band;
    held.levels = vd_terrain::artifact::pyramid_levels(&body.macro_lattice().expect("a lattice"));
    let own = GatewayWindow::new(SHARD, WindowScope::Occupants, home);
    opens_whole(&mut sessions.windows, WindowId(1), heard(own, ingest));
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

/// Pilot `k` of a crowd at the tick `tick` of the game's twenty a second: where it is and how it moves, 3 km over the
/// planet at `speed` metres a second, each pilot along its own great circle.
fn pilot(k: u64, speed: f64, tick: u64) -> (DVec3, DVec3) {
    let turn = k as f64 * 0.37;
    let from = DVec3::new(turn.cos(), turn.sin(), (k as f64 * 0.11).sin()).normalize();
    let along = from.cross(DVec3::new(0.3, -0.2, 1.0)).normalize();
    let radial_m = CROWDED.1 + 3.0e3;
    let (sin, cos) = (speed * tick as f64 / 20.0 / radial_m).sin_cos();
    let at_m = (from * cos + along * sin) * radial_m;
    (at_m, (along * cos - from * sin) * speed)
}

/// ★ A CROWD ON ONE PLANET AND ITS PILOTS, tick by tick (F8-15d): the players of [`a_crowd`], and those of them who fly
/// ([`pilot`]), at the game's twenty ticks a second.
struct Crowd {
    config: GatewayConfig,
    sessions: GatewaySessions,
    stats: GatewayStats,
    outbox: OutboundBox,
    /// The pilots: the player, its great circle, and its speed.
    pilots: Vec<(u64, u64, f64)>,
    tick: u64,
    /// The open places that the planet's computer answered for.
    answered: BTreeSet<PlaceId>,
}

/// What the ground's serve did in one tick: its time in milliseconds, the names of the places that it opened, the names
/// that it looked at, the messages that went to clients, the words to the planet's computer, and the turns that came
/// while the player's last one still waited.
#[derive(Clone, Copy, Debug, Default)]
struct Served {
    ms: f64,
    opened: u64,
    looked: u64,
    sent: u64,
    words: u64,
    late: u64,
}

impl Crowd {
    /// `stand` players 2 m over the ground, then `fly` pilots at 1 km/s and `dash` pilots at 8 km/s, all of them new. A
    /// player's turn comes at each `beat` ticks.
    fn of((stand, fly, dash): (u64, u64, u64), beat: u64) -> Crowd {
        let pilots = (0..fly + dash).map(|k| (stand + k, k, if k < fly { 1.0e3 } else { 8.0e3 }));
        Crowd {
            config: GatewayConfig {
                tick_hz: 20,
                session_recheck_interval: beat,
                ..config()
            },
            sessions: a_crowd(stand + fly + dash, 2.0),
            stats: GatewayStats::default(),
            outbox: OutboundBox::default(),
            pilots: pilots.collect(),
            tick: 0,
            answered: BTreeSet::new(),
        }
    }

    /// The gateway's copy of the planet's ground.
    fn copy(&mut self) -> &mut GatewayArtifact {
        let copy = self.sessions.artifacts.get_mut(&CROWDED.0);
        copy.expect("the planet's ground")
    }

    /// How many names the open places hold.
    fn names(&mut self) -> usize {
        self.copy()
            .places
            .iter()
            .map(|place| place.tiles.len())
            .sum()
    }

    /// One tick: the pilots fly on, the gateway serves, and each client's line takes all that came. Where the ground
    /// `is_here`, the planet's computer answers at once for every place that opened.
    fn flies(&mut self, is_here: bool) -> Served {
        for (player, circle, speed) in &self.pilots {
            let (at_m, vel) = pilot(*circle, *speed, self.tick);
            let id = SessionId(u128::from(*player));
            let session = self.sessions.by_session.get_mut(&id).expect("a pilot");
            session.eye.at = Some((CROWDED.0, at_m.to_array()));
            session.eye.vel = vel.to_array();
        }
        let clock = ClockSample {
            local_tick: TickId(100 + self.tick),
            universe_tick: UniverseTick(100),
            epoch: EpochId(1),
            synced: true,
            ..ClockSample::default()
        };
        self.tick += 1;
        let counts = |stats: &GatewayStats| {
            let sent = (stats.artifact_parts_served, stats.artifact_wants_sent);
            (stats.ground_names, sent, stats.ground_turns_late)
        };
        let before = counts(&self.stats);
        let (ms, ()) = took_ms(|| {
            super::super::ground::serve_grounds(
                &self.config,
                &clock,
                &mut self.sessions,
                &mut self.stats,
                &mut self.outbox,
            );
        });
        let after = counts(&self.stats);
        self.outbox.0.clear();
        self.outbox.2.clear();
        let opened = self.answers(clock.local_tick, is_here);
        Served {
            ms,
            opened,
            looked: after.0 - before.0 - opened,
            sent: after.1.0 - before.1.0,
            words: after.1.1 - before.1.1,
            late: after.2 - before.2,
        }
    }

    /// The names of the places that opened since the last tick; where the ground `is_here`, every record that their
    /// readers take lands now, each one in one message.
    fn answers(&mut self, at: TickId, is_here: bool) -> u64 {
        let mut answered = std::mem::take(&mut self.answered);
        let places = &self.copy().places;
        answered.retain(|id| places.get(*id).is_some());
        let new = places.iter().filter(|place| answered.insert(place.id));
        let new: Vec<Arc<Place>> = new.cloned().collect();
        self.answered = answered;
        for place in new.iter().filter(|_| is_here) {
            let takes_plants = PlaceName::of_id(place.id.0).takes_plants();
            for tile in &place.tiles {
                let mut parts: Vec<BulkMsg> = if tile.0 == 0 {
                    vec![rows_part(CROWDED.0, *tile)]
                } else {
                    let levels = (place.need..levels_of(tile.0)).rev();
                    let ground = levels.map(|level| ground_part(CROWDED.0, *tile, level));
                    ground.collect()
                };
                parts.extend(takes_plants.then(|| plants_part(CROWDED.0, *tile)));
                for part in parts {
                    let bytes = postcard::to_allocvec(&part).expect("a part encodes");
                    let (sessions, stats) = (&mut self.sessions, &mut self.stats);
                    cache_artifact_part(DEST, CROWDED.0, bytes, at, sessions, stats);
                }
            }
        }
        new.iter().map(|place| place.tiles.len() as u64).sum()
    }
}

/// ★ G-GROUND-PILOTS (F8-15d; found by the last cost reading; written before its run): PILOTS OVER GROUND OF THEIR OWN
/// ARE SERVED IN TIME. Forty pilots log in at one moment and fly at 8 km/s, each one over ground that nobody else
/// reads. No tick opens more names than its share and those of one pilot. After some seconds each pilot's turn is done
/// before the next one. And the gateway's book of the ground stops growing: what the pilots left behind closes as fast
/// as new ground opens.
///
/// PREDICTED on the text before the cure: FAILS (turns are late in every beat, and the book grows without end).
#[test]
fn g_ground_pilots_forty_fast_pilots_are_served_in_time() {
    const BEAT: u64 = 5;
    let mut crowd = Crowd::of((0, 0, 40), BEAT);
    let mut story = Vec::new();
    for _ in 0..22 {
        let beat = [(); BEAT as usize].map(|()| crowd.flies(false));
        let late: u64 = beat.iter().map(|tick| tick.late).sum();
        let opened = beat.iter().map(|tick| tick.opened).max();
        story.push((opened.expect("a beat's ticks"), late, crowd.names()));
    }
    // (One pilot's places hold fewer names than a tick's share.)
    let share = (STEPS_PER_TICK / OPEN_STEPS) as u64;
    let most = story.iter().map(|(opened, ..)| *opened).max();
    let most = most.expect("a story of some beats");
    assert!(
        (share..2 * share).contains(&most),
        "{most} opened in a tick"
    );
    let late: Vec<u64> = story.iter().map(|(_, late, _)| *late).collect();
    assert_eq!(
        late[15..].iter().sum::<u64>(),
        0,
        "[G-GROUND-PILOTS] {late:?} late"
    );
    // (Its size moves by some hundredths while the pilots cross from cell to cell, so four beats are read together.)
    let book: Vec<usize> = story.iter().map(|(.., names)| *names).collect();
    let [then, now] = [13..17, 18..22].map(|beats| book[beats].iter().sum::<usize>());
    assert!(
        40 * now <= 41 * then,
        "[G-GROUND-PILOTS] the book holds {book:?}"
    );
}

/// ★ THE READING OF THE GROUND'S TICK (F8-15d, ruling PH83; the step 1 plan's §3.122; its prediction written before its
/// run): what one tick of the serve costs for a crowd on one planet, and with pilots who fly over it. First the
/// gateway has no tile of the ground, so the reading counts the names and the words; then the ground is here, and every
/// record goes to who lacks it in a message of its own.
///
/// `cargo test --release -p vd-connection-plane --lib reading_one_tick_of_the_ground -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_one_tick_of_the_ground_for_a_crowd_and_its_pilots() {
    const BEAT: u64 = 10;
    for (who, is_here, beats) in [
        ((1, 0, 0), false, 40),
        ((1_000, 0, 0), false, 40),
        ((0, 200, 0), false, 40),
        ((0, 0, 20), false, 40),
        ((1_000, 200, 20), false, 40),
        ((1_000, 0, 0), true, 40),
        ((0, 200, 0), true, 20),
        ((0, 0, 20), true, 20),
    ] {
        let mut crowd = Crowd::of(who, BEAT);
        let (stand, fly, dash) = who;
        println!(
            "THE GROUND'S TICK, {stand} stand, {fly} at 1 km/s, {dash} at 8 km/s, the ground is here: {is_here}"
        );
        for beat in 0..beats {
            let ticks = [(); BEAT as usize].map(|()| crowd.flies(is_here));
            let ms = ticks.map(|tick| tick.ms);
            let (mean, most) = (
                ms.iter().sum::<f64>() / 10.0,
                ms.into_iter().fold(0.0, f64::max),
            );
            let a_tick = |of: &dyn Fn(&Served) -> u64| ticks.iter().map(of).sum::<u64>() / BEAT;
            let late: u64 = ticks.iter().map(|tick| tick.late).sum();
            if [0, 1, 2, 5, 9, 13, 19, 39].contains(&beat) {
                println!(
                    "  beat {beat}: a tick {mean:.3} ms, the longest {most:.3} ms; {} opened, {} looked at, {} messages, {} words a tick; {late} turns late; {} names in the book",
                    a_tick(&|tick| tick.opened),
                    a_tick(&|tick| tick.looked),
                    a_tick(&|tick| tick.sent),
                    a_tick(&|tick| tick.words),
                    crowd.names(),
                );
            }
        }
    }
}

/// ★ F8-17b's READING OF THE GATEWAY WITH A CROWD (ruling PH83; the step 1 plan's §3.128; its prediction written before its run):
/// `pilots` pilots in ships of their own, all in System 7 and each one in the range of all the others. Every word comes as its bytes, as
/// System 7's computer says it since rule (n): at each tick one level with every ship in it, and to each pilot where that pilot's ship is; and at each beat
/// what each ship says of itself, once. (Before, each window round a ship had a level with every ship in it, and what each ship says of itself.)
/// The reading names the words in, the window pass and the picture pass.
///
/// ★ With `VD_WING=20` the pilots fly in wings of twenty, and each one has the own wing in range alone. System 7's level names them all, because each of them is in the
/// range of somebody at this gateway (stage S6, rule (q)).
///
/// ★ With `VD_LATE=1` System 7's computer says nothing for twelve ticks more. With `VD_STRANGERS=1000` a thousand more ships fly there that none of these pilots has in range, and all of them
/// leave in one tick at the end.
///
/// `VD_CROWD=100,300 cargo test --release -p vd-connection-plane --lib reading_a_crowd_in_one_star_system -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_a_crowd_in_one_star_system_at_the_gateway() {
    crate::tally::RESTS.set(true);
    let ask = std::env::var("VD_CROWD").unwrap_or_else(|_| "100,300".to_owned());
    let wing = std::env::var("VD_WING").ok();
    let wing = wing.and_then(|n| n.parse::<usize>().ok());
    let strangers = std::env::var("VD_STRANGERS").ok();
    let strangers = strangers.and_then(|n| n.parse::<u64>().ok()).unwrap_or(0);
    let late = std::env::var("VD_LATE").map_or(0, |_| 12_u64);
    let mut ticks = vec![
        ("a tick", 102_u64),
        ("a tick", 103),
        ("a beat", 125),
        ("a tick", 126),
    ];
    ticks.extend((127..127 + late).map(|at| ("System 7 is late", at)));
    let gone = 127 + late;
    let behind = (gone + 1..gone + 4).map(|at| ("a tick", at));
    ticks.extend(std::iter::once(("the strangers leave", gone)).chain(behind));
    let system = RealmId::System(7);
    for pilots in ask.split(',').filter_map(|n| n.parse::<u64>().ok()) {
        let fleet = Fleet {
            players: pilots,
            ships: pilots,
            planets: 0,
            parked: 0,
        };
        let wing = wing.unwrap_or(pilots as usize);
        let (mut rig, mut passes) = a_flying_fleet(fleet);
        let hull_look = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 20.0 });
        let ships: Vec<RealmId> = {
            let ships = (0..pilots).map(|k| RealmId::Ship(fleet_ship(k).0));
            ships.collect()
        };
        // Everybody is in the range of the own wing, and one wing is the whole crowd where none is asked for.
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let mut round: Vec<(WindowId, NodeId, RealmId)> = Vec::new();
        let mut for_all: Vec<(WindowId, NodeId)> = Vec::new();
        for (id, held) in sessions.windows.all() {
            let is_the_system = held.author() == Some(system);
            let child = child_of(held.scope()).filter(|_| is_the_system);
            round.extend(child.map(|child| (id, held.shard(), child)));
            for_all.extend((is_the_system & child.is_none()).then_some((id, held.shard())));
        }
        assert_eq!(for_all.len(), 1, "System 7 speaks once to everybody");
        for (id, _, child) in &round {
            let held = sessions.windows.get_mut(*id).expect("just named");
            let place = ships.iter().position(|ship| ship == child);
            let first = place.expect("a ship of the crowd") / wing * wing;
            let named = ships.iter().skip(first).take(wing).copied();
            held.ingest
                .ingest_membership(&named.collect::<Vec<_>>(), &[]);
        }
        assert_eq!(round.len() as u64, pilots, "one window round each ship");
        let config = rig.world.resource::<GatewayConfig>().clone();
        println!(
            "A CROWD of {pilots} pilots in one star system, each one in the range of the own wing of {wing}:"
        );
        for (kind, tick) in ticks.iter().copied() {
            let at = UniverseTick(tick);
            let others = pilots..pilots + strangers * u64::from(tick < gone);
            let others = others.map(|k| RealmId::Ship(fleet_ship(k).0));
            let is_said = kind != "System 7 is late";
            let named: Vec<RealmId> = ships.iter().copied().chain(others).collect();
            let rows: Vec<RealmSnap> = named
                .iter()
                .zip(0_u32..)
                .map(|(ship, k)| {
                    let mut row = row_at(system, *ship, 5.0e8 + 1.0e3 * f64::from(k), at);
                    row.pose.vel = DVec3::new(0.0, 0.0, 1.0e3);
                    row
                })
                .collect();
            let mut chunks = vd_wire::channels::partition_window_rows(&rows, 1_100);
            chunks.truncate(chunks.len() * usize::from(is_said));
            let parts = chunks.len() as u32;
            let mut words: Vec<(NodeId, Vec<u8>)> = Vec::new();
            let mut says = |shard: NodeId, frame: &ShardToGateway| {
                let bytes = postcard::to_allocvec(frame).expect("a frame encodes");
                words.push((shard, bytes));
            };
            for (part, rows) in (0u32..).zip(&chunks) {
                let (window, shard) = for_all[0];
                let frame = ShardToGateway::WindowFramePart {
                    realm_fence: Fence(1),
                    window,
                    at,
                    part,
                    parts,
                    hop: None,
                    rows: rows.clone(),
                };
                says(shard, &frame);
            }
            for (window, shard, child) in round.iter().filter(|_| is_said) {
                let hop = Some(Box::new(vd_wire::session_flow::HopRow {
                    child: *child,
                    placement: vd_core::frame::FramePlacement::moving(
                        DVec3::new(-5.0e8, 0.0, 0.0),
                        DVec3::ZERO,
                    ),
                }));
                let frame = ShardToGateway::WindowFramePart {
                    realm_fence: Fence(1),
                    window: *window,
                    at,
                    part: 0,
                    parts: 1,
                    hop,
                    rows: Vec::new(),
                };
                says(*shard, &frame);
            }
            // The other realms of the way say their level as in any fleet.
            let sessions = rig.world.resource::<GatewaySessions>();
            let others = sessions.windows.all();
            let others = others.filter(|(_, held)| held.author() != Some(system));
            let others = others
                .filter_map(|(id, held)| Some((held.shard(), id, level_of(held, fleet, at)?)));
            let others: Vec<(NodeId, WindowId, window::WindowLevel)> = others.collect();
            let hears =
                |world: &mut World, mut sessions: bevy_ecs::prelude::Mut<GatewaySessions>| {
                    let mut stats = world.resource_mut::<GatewayStats>();
                    for (from, id, level) in others {
                        let row = WindowRow::Level {
                            level,
                            part: 0,
                            parts: 1,
                        };
                        on_window_row(from, id, row, &config, &mut sessions, &mut stats);
                    }
                };
            rig.world.resource_scope(hears);
            let bytes: usize = words.iter().map(|(_, bytes)| bytes.len()).sum();
            let world = &mut rig.world;
            let (frames_ms, ()) = took_ms(|| {
                world.resource_scope(
                    |world, mut sessions: bevy_ecs::prelude::Mut<GatewaySessions>| {
                        let mut stats = world.resource_mut::<GatewayStats>();
                        for (from, bytes) in &words {
                            on_shard_realm_frame(*from, bytes, &config, &mut sessions, &mut stats);
                        }
                    },
                );
            });
            // What each ship says of itself, once a beat, to everybody.
            let mut relays: Vec<(NodeId, Vec<u8>)> = Vec::new();
            if kind == "a beat" {
                for (window, shard) in &for_all {
                    for ship in &ships {
                        let own = vd_wire::session_flow::seal_relay_statements(&[
                            vd_wire::session_flow::RelayedStatement::Level {
                                at,
                                rows: Vec::new(),
                            },
                            vd_wire::session_flow::RelayedStatement::Body {
                                subject: *ship,
                                stmt: BodyStmt::SelfLook {
                                    bag: hull_look.clone(),
                                },
                                authored_at: at,
                            },
                        ]);
                        let relayed = ShardToGateway::WindowRelayed {
                            realm_fence: Fence(1),
                            window: *window,
                            child: *ship,
                            child_fence: Fence(1),
                            statements: own,
                            interior: Vec::new(),
                        };
                        let bytes = postcard::to_allocvec(&relayed).expect("a relay encodes");
                        relays.push((*shard, bytes));
                    }
                }
            }
            let relay_bytes: usize = relays.iter().map(|(_, bytes)| bytes.len()).sum();
            let (relays_ms, ()) = took_ms(|| {
                world.resource_scope(
                    |world, mut sessions: bevy_ecs::prelude::Mut<GatewaySessions>| {
                        let mut stats = world.resource_mut::<GatewayStats>();
                        for (from, bytes) in &relays {
                            let word = postcard::from_bytes::<ShardToGateway>(bytes);
                            let Ok(ShardToGateway::WindowRelayed {
                                window,
                                child,
                                child_fence,
                                statements,
                                interior,
                                ..
                            }) = word
                            else {
                                continue;
                            };
                            on_window_relayed(
                                *from,
                                window,
                                child,
                                child_fence,
                                &statements,
                                interior,
                                &config,
                                &mut sessions,
                                &mut stats,
                            );
                        }
                    },
                );
            });
            world.resource_mut::<ClockSample>().local_tick = TickId(tick);
            let (windows_ms, ()) = took_ms(|| passes[0].run(world));
            world.resource_mut::<OutboundBox>().0.clear();
            let (pictures_ms, ()) = took_ms(|| passes[1].run(world));
            let sent = std::mem::take(&mut world.resource_mut::<OutboundBox>().0);
            let out: usize = sent.iter().map(|(_, _, bytes, _)| bytes.len()).sum();
            println!(
                "  {kind} {tick}: the levels in {frames_ms:.2} ms ({} messages, {:.1} MB), the relays in {relays_ms:.2} ms ({} messages, {:.1} MB), \
                 the window pass {windows_ms:.2} ms, the pictures {pictures_ms:.2} ms ({} messages out, {:.1} MB)",
                words.len(),
                bytes as f64 / 1e6,
                relays.len(),
                relay_bytes as f64 / 1e6,
                sent.len(),
                out as f64 / 1e6,
            );
        }
    }
}
