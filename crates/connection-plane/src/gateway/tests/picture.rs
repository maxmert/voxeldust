//! THE SMALL GATES OF A PICTURE (the physics track's F8-15e part (g), ruling PH83; the step 1 plan's §3.123): what waits
//! at a window has an age, only a picture takes the place of a picture, and each row that a picture leaves out is counted.

use super::story::{NEAR, THIRD};
use super::*;
use vd_core::frame::FramePlacement;
use vd_core::glam::I64Vec3;
use vd_core::pose::LatticePos;
use vd_wire::session_flow::{HopRow, seal_relay_statements};

const HULL: RealmId = RealmId::Station(42);
const HULL_SPACE: FrameRef = FrameRef::StationLocal { station_seed: 42 };
const FAR: RealmId = RealmId::System(8);
const GALAXY: RealmId = RealmId::Galaxy(1);
const GALAXY_SPACE: FrameRef = FrameRef::GalaxySpace { galaxy_seed: 1 };
const GALAXY_NODE: NodeId = NodeId(1_001);

fn row(realm: RealmId, frame: FrameRef, round: FrameRef, at: u64) -> RealmSnap {
    let pose = StampedPose::at_rest(round, DVec3::X, UniverseTick(at));
    RealmSnap { realm, frame, pose }
}

fn hull(at: u64) -> RealmSnap {
    row(HULL, HULL_SPACE, SYS7, at)
}

/// The third planet in System 7.
fn planet(at: u64) -> RealmSnap {
    let frame = FrameRef::PlanetCentered { planet_seed: 3 };
    row(THIRD, frame, SYS7, at)
}

/// A window on the players of System 7, at System 7's computer.
fn near_window() -> GatewayWindow {
    GatewayWindow::new(SHARD, WindowScope::Occupants, NEAR)
}

/// Levels that a client is told: each one's realm, its epoch and its rows.
type Levels<Row> = Vec<(RealmId, u64, Vec<Row>)>;

/// One pass of the composer at the gateway's tick `now`, and everything that it says.
fn said(sessions: &mut GatewaySessions, stats: &mut GatewayStats, now: u64) -> OutboundBox {
    let clock = ClockSample {
        local_tick: TickId(now),
        ..test_clock()
    };
    let mut outbox = OutboundBox::default();
    compose_scenes_pass(&config(), &clock, sessions, stats, &mut outbox);
    outbox
}

/// One pass of the composer at the gateway's tick `now`, and the levels that it tells.
fn pass(sessions: &mut GatewaySessions, stats: &mut GatewayStats, now: u64) -> Levels<SceneRow> {
    scene_levels(&said(sessions, stats, now))
}

/// ★ G-WAIT-AGE (F8-15e part (g)): the star system's computer states what a hull is, and another hull's own picture
/// comes through it; no roster names either of them. What waits goes when it waited longer than a look lives, by the
/// window's own clock and at the beat, and what is said again waits on. A window that hears no level has no clock, and
/// nothing leaves it. PREDICTED on the text before: FAILS (it waited for as long as the window stood open).
#[test]
fn g_wait_age_a_statement_that_no_roster_names_goes_after_the_life_of_a_look() {
    let cfg = config();
    let beat = window_keepalive_cadence(&cfg);
    let life = window_tuning(&cfg).look_ttl_ticks;
    let mut sessions = GatewaySessions::default();
    sessions.windows.open(WindowId(1), near_window());
    let mut stats = GatewayStats::default();
    let states = |sessions: &mut GatewaySessions, stats: &mut GatewayStats, realm, at| {
        let row = WindowRow::Body {
            subject: realm,
            stmt: BodyStmt::Charter { bag: vec![1] },
            authored_at: UniverseTick(at),
        };
        on_window_row(SHARD, WindowId(1), row, &cfg, sessions, stats);
    };
    let level = |sessions: &mut GatewaySessions, stats: &mut GatewayStats, at| {
        let level = WindowRow::part(UniverseTick(at), None, vec![hull(at)], 0, 1);
        on_window_row(SHARD, WindowId(1), level, &cfg, sessions, stats);
    };
    let waiting = |sessions: &GatewaySessions| -> Vec<RealmId> {
        let held = &sessions.windows[&WindowId(1)].waiting;
        held.keys().copied().collect()
    };
    let (gone, again, relayed) = (RealmId::Station(1), RealmId::Station(2), THIRD);
    // Before the first level nothing has an age.
    states(&mut sessions, &mut stats, gone, 100);
    let (fence, statements) = (Fence(1), Vec::new());
    on_window_relayed(
        SHARD,
        WindowId(1),
        relayed,
        fence,
        &statements,
        Vec::new(),
        &cfg,
        &mut sessions,
        &mut stats,
    );
    for now in 1..=4 * life {
        pass(&mut sessions, &mut stats, now);
    }
    assert_eq!(waiting(&sessions), [relayed, gone]);
    // The levels come: from the first beat on, the two have one life, and a beat ends it. The other hull is stated at
    // each beat.
    let first = 4 * life + 1;
    for now in first..=first + life + 2 * beat {
        level(&mut sessions, &mut stats, now);
        if now % beat == 0 {
            states(&mut sessions, &mut stats, again, now);
        }
        pass(&mut sessions, &mut stats, now);
        if now <= first + life {
            assert_eq!(waiting(&sessions)[..2], [relayed, gone], "tick {now}");
        }
    }
    assert_eq!(waiting(&sessions), [again]);
    assert_eq!(stats.window_waits_ended, 2);
}

/// ★ G-WAIT-AGE, A COMPUTER THAT HANGS (F8-15e part (i); written after a control showed that no gate held this rule):
/// System 7's computer states what a crate is, and hangs for ten lives of a look; the word that names the crate is still
/// behind that statement on the line. What waits stays for one life OF LEVELS, and the time in which none comes is no part
/// of it. PREDICTED: PASSES; with an age by the ticks it FAILS at the first beat behind the silence.
///
/// **Example.** A crate comes down on the third planet in the tick in which the planet's computer begins to make its
/// ground, and that takes ten seconds. The next level names the crate, and what the crate is stands here already.
#[test]
fn g_wait_age_a_statement_waits_for_the_name_while_its_computer_hangs() {
    let cfg = config();
    let life = window_tuning(&cfg).look_ttl_ticks;
    let crate_ = RealmId::Station(1);
    let mut sessions = GatewaySessions::default();
    sessions.windows.open(WindowId(1), near_window());
    let mut stats = GatewayStats::default();
    let mut waits = |now: u64, speaks: bool, states: bool| {
        if speaks {
            let level = WindowRow::part(UniverseTick(now), None, vec![hull(now)], 0, 1);
            on_window_row(SHARD, WindowId(1), level, &cfg, &mut sessions, &mut stats);
        }
        if states {
            let row = WindowRow::Body {
                subject: crate_,
                stmt: BodyStmt::Charter { bag: vec![1] },
                authored_at: UniverseTick(now),
            };
            on_window_row(SHARD, WindowId(1), row, &cfg, &mut sessions, &mut stats);
        }
        pass(&mut sessions, &mut stats, now);
        let held = &sessions.windows[&WindowId(1)].waiting;
        (held.contains_key(&crate_), stats.window_waits_ended)
    };
    let back = 100 + 10 * life;
    assert_eq!(waits(100, true, true), (true, 0));
    for now in 101..back {
        assert_eq!(
            waits(now, false, false),
            (true, 0),
            "tick {now} of the silence"
        );
    }
    for now in back..back + life {
        assert_eq!(waits(now, true, false), (true, 0), "tick {now} behind it");
    }
    // One life of levels is over, and the next beat ends it.
    let beat = window_keepalive_cadence(&cfg);
    let after: Vec<(bool, u64)> = (0..beat)
        .map(|t| waits(back + life + t, true, false))
        .collect();
    assert_eq!(after.last(), Some(&(false, 1)));
}

/// ★ G-SILENT-REALM AT THE GATEWAY (F8-15e part (g)): a player stands in System 7 and sees a hull there. The player walks
/// aboard, and the hull's computer says nothing for a while; System 7's says at each tick where the hull is. The client
/// is told nothing at all: it keeps System 7 where it stood. The hull's words bring the hull's picture at their own tick,
/// with System 7 round it. PREDICTED on the text before: FAILS (after one hold a level of the tick 0 that held the hull
/// alone, and System 7 left the picture).
#[test]
fn g_silent_realm_a_player_keeps_the_picture_until_the_next_one_is_here() {
    let cfg = config();
    let (mut sessions, session, _) = one_active_session();
    sessions.parents.stand(&[NEAR]);
    let mut stats = GatewayStats::default();
    sessions.windows.open(WindowId(1), near_window());
    // A computer's words at one window in one tick: its level and its still children.
    let hears =
        |sessions: &mut GatewaySessions, stats: &mut GatewayStats, (from, id), at, hop, rows| {
            let at = UniverseTick(at);
            let still = WindowRow::StaticRows {
                rows: Vec::new(),
                authored_at: at,
            };
            for word in [WindowRow::part(at, hop, rows, 0, 1), still] {
                on_window_row(from, WindowId(id), word, &cfg, sessions, stats);
            }
        };
    let near_hears = |sessions: &mut GatewaySessions, stats: &mut GatewayStats, at| {
        hears(sessions, stats, (SHARD, 1), at, None, vec![hull(at)]);
        let hop = HopRow {
            child: HULL,
            placement: FramePlacement::moving(DVec3::X, DVec3::ZERO),
        };
        if sessions.windows.get_mut(WindowId(3)).is_some() {
            let rows = vec![hull(at)];
            hears(sessions, stats, (SHARD, 3), at, Some(Box::new(hop)), rows);
        }
    };
    near_hears(&mut sessions, &mut stats, 100);
    let told = |levels: Levels<SceneRow>| -> Levels<(RealmId, u64)> {
        let row = |row: &SceneRow| (row.realm, row.pose.universe_tick.0);
        let level =
            |(origin, epoch, rows): (_, _, Vec<_>)| (origin, epoch, rows.iter().map(row).collect());
        levels.into_iter().map(level).collect()
    };
    let first = told(pass(&mut sessions, &mut stats, 1));
    assert_eq!(first, [(NEAR, 1, vec![(NEAR, 100), (HULL, 100)])]);
    // Aboard: the hull's window is open, and its computer is silent. System 7 says where the hull is, at a window of its
    // own too.
    sessions.parents.stand(&[NEAR, HULL]);
    let aboard = GatewayWindow::new(DEST, WindowScope::Occupants, HULL);
    sessions.windows.open(WindowId(2), aboard);
    let round = GatewayWindow::new(SHARD, WindowScope::Child(HULL), NEAR);
    sessions.windows.open(WindowId(3), round);
    let (frame, mut outbox) = (hull(100).frame, OutboundBox::default());
    let _ = sessions.open_sub(session, DEST, frame, Fence(5), &mut outbox);
    let player = sessions.by_session.get_mut(&session);
    player.expect("the player is logged in").home_shard = Some(DEST);
    let silent = 10 * window_tuning(&cfg).hold_ttl_ticks;
    for now in 2..=silent {
        near_hears(&mut sessions, &mut stats, 100 + now);
        let words = said(&mut sessions, &mut stats, now).0;
        assert_eq!(words, [], "the client hears nothing in tick {now}");
    }
    assert_eq!(stats.window_origin_swap_deferred, silent - 1);
    let at = 101 + silent;
    near_hears(&mut sessions, &mut stats, at);
    hears(&mut sessions, &mut stats, (DEST, 2), at, None, Vec::new());
    let levels = told(pass(&mut sessions, &mut stats, silent + 1));
    assert_eq!(levels, [(HULL, 2, vec![(HULL, at), (NEAR, at)])]);
}

/// A pilot who leaves System 7 for the galaxy, and the windows round them (F8-15e part (h)). System 7 and System 8 stand
/// still in the galaxy, a planet moves in System 7, and the pilot's picture must hold the three of them at each tick.
struct Flight {
    sessions: GatewaySessions,
    session: SessionId,
    stats: GatewayStats,
    now: u64,
}

impl Flight {
    /// The pilot's player stands in `realm` at the computer `node`, and `lineage` leads down to it.
    fn stands(&mut self, node: NodeId, frame: FrameRef, lineage: &[RealmId]) {
        self.sessions.parents.stand(lineage);
        let mut outbox = OutboundBox::default();
        let _ = self
            .sessions
            .open_sub(self.session, node, frame, Fence(5), &mut outbox);
        let player = self.sessions.by_session.get_mut(&self.session);
        player.expect("the player is logged in").home_shard = Some(node);
    }

    /// The gateway opens the window `id`.
    fn opens(&mut self, id: u64, node: NodeId, scope: WindowScope, author: RealmId) {
        let window = GatewayWindow::new(node, scope, author);
        self.sessions.windows.open(WindowId(id), window);
    }

    /// The window `id` hears `word` from its computer.
    fn hears(&mut self, id: u64, word: WindowRow) {
        let id = WindowId(id);
        let from = self.sessions.windows[&id].shard();
        on_window_row(
            from,
            id,
            word,
            &config(),
            &mut self.sessions,
            &mut self.stats,
        );
    }

    /// The window `id` hears the level of tick `at`, with the way to `child`.
    fn level(&mut self, id: u64, at: u64, child: Option<RealmId>, rows: Vec<RealmSnap>) {
        let placement = FramePlacement::moving(DVec3::X, DVec3::ZERO);
        let hop = child.map(|child| Box::new(HopRow { child, placement }));
        self.hears(id, WindowRow::part(UniverseTick(at), hop, rows, 0, 1));
    }

    /// The window `id` hears in tick `at` who stands still.
    fn still(&mut self, id: u64, at: u64, rows: Vec<RealmSnap>) {
        let authored_at = UniverseTick(at);
        self.hears(id, WindowRow::StaticRows { rows, authored_at });
    }

    /// The galaxy's window `id` hears what goes with its opening, in the shard's order: what System 7 says of its planet,
    /// that both star systems are in range, and last that they stand still.
    fn galaxy_opens(&mut self, id: u64, at: u64) {
        let planet = RelayedStatement::Level {
            at: UniverseTick(at),
            rows: vec![planet(at)],
        };
        on_window_relayed(
            GALAXY_NODE,
            WindowId(id),
            NEAR,
            Fence(1),
            &seal_relay_statements(&[planet]),
            Vec::new(),
            &config(),
            &mut self.sessions,
            &mut self.stats,
        );
        let list = WindowRow::Membership {
            added: vec![NEAR, FAR],
            removed: Vec::new(),
        };
        self.hears(id, list);
        let system = |realm, system_seed| {
            let frame = FrameRef::SystemSpace { system_seed };
            row(realm, frame, GALAXY_SPACE, at)
        };
        self.still(id, at, vec![system(NEAR, 7), system(FAR, 8)]);
    }

    /// One pass of the composer: the realm that the pilot's picture stands in, and who of the three it lacks.
    fn sees(&mut self) -> (RealmId, Vec<RealmId>) {
        self.now += 1;
        pass(&mut self.sessions, &mut self.stats, self.now);
        let shadow = &self.sessions.by_session[&self.session].shadow;
        let origin = shadow.origin.expect("a picture");
        let is_there = |realm: &RealmId| (*realm == origin) | shadow.drawn_row(*realm).is_some();
        let lacks = [NEAR, FAR, THIRD]
            .into_iter()
            .filter(|realm| !is_there(realm));
        (origin, lacks.collect())
    }

    /// One pass of the composer: the look of `realm` in each word that tells it to the client.
    fn bags_of(&mut self, realm: RealmId) -> Vec<Vec<u8>> {
        self.now += 1;
        let words = said(&mut self.sessions, &mut self.stats, self.now).0;
        let words = words.iter();
        let words: Vec<_> = words
            .map(|(to, class, bytes, _)| (*to, *class, bytes.to_vec()))
            .collect();
        let rows = decode_controls(&words, CLIENT)
            .into_iter()
            .flat_map(|word| match word {
                ServerControlMsg::RealmRegistry { rows, .. } => rows,
                ServerControlMsg::RealmSceneDelta { added, .. } => added,
                _ => Vec::new(),
            });
        rows.filter(|row| row.realm == realm)
            .map(|row| row.bag)
            .collect()
    }

    /// A player who stands in System 7 and looks round for six ticks, from tick 100 on.
    fn on_foot() -> Flight {
        let mut flight = Flight::of_nobody();
        flight.opens(1, SHARD, WindowScope::Occupants, NEAR);
        flight.opens(2, GALAXY_NODE, WindowScope::Child(NEAR), GALAXY);
        flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
        flight.still(1, 100, Vec::new());
        flight.galaxy_opens(2, 100);
        for at in 100..=105 {
            flight.level(1, at, None, vec![hull(at), planet(at)]);
            flight.level(2, at, Some(NEAR), Vec::new());
            assert_eq!(flight.sees(), (NEAR, vec![]), "tick {at}");
        }
        flight
    }

    /// A pilot who flies a hull in System 7 and looks round for six ticks, from tick 100 on.
    fn in_near() -> Flight {
        let mut flight = Flight::of_nobody();
        flight.opens(1, DEST, WindowScope::Occupants, HULL);
        flight.opens(2, SHARD, WindowScope::Child(HULL), NEAR);
        flight.opens(3, GALAXY_NODE, WindowScope::Child(NEAR), GALAXY);
        flight.stands(DEST, HULL_SPACE, &[GALAXY, NEAR, HULL]);
        flight.still(1, 100, Vec::new());
        flight.still(2, 100, Vec::new());
        flight.galaxy_opens(3, 100);
        for at in 100..=105 {
            flight.level(1, at, None, Vec::new());
            flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
            flight.level(3, at, Some(NEAR), Vec::new());
            assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        }
        flight
    }

    /// The pilot of [`Flight::in_near`], whose hull then crosses into the galaxy: its window at System 7 closes, and one at
    /// the galaxy opens.
    fn aboard() -> Flight {
        let mut flight = Flight::in_near();
        flight.sessions.windows.close(WindowId(2));
        flight.sessions.windows.close(WindowId(3));
        flight.opens(4, GALAXY_NODE, WindowScope::Child(HULL), GALAXY);
        flight.sessions.parents.stand(&[GALAXY, HULL]);
        flight.level(1, 106, None, Vec::new());
        assert_eq!(flight.sees(), (HULL, vec![]), "the new window is silent");
        flight
    }

    fn of_nobody() -> Flight {
        let (sessions, session, _) = one_active_session();
        Flight {
            sessions,
            session,
            stats: GatewayStats::default(),
            now: 0,
        }
    }

    /// The galaxy's level of tick `at` round the pilot's hull.
    fn round_the_hull(&mut self, at: u64) {
        let hull = row(HULL, HULL_SPACE, GALAXY_SPACE, at);
        self.level(4, at, Some(HULL), vec![hull]);
    }
}

/// ★ G-OPENING, A PLAYER WALKS OUT (F8-15e part (h), a review's finding): the galaxy's window is new, and its words come on
/// two lanes. Its level names nobody, because no star system moves, and who stands still comes three ticks later. The
/// player keeps the picture of System 7 for those ticks, and the next picture holds both star systems and the planet.
/// PREDICTED on the text of e17: FAILS at the first level (the picture was the galaxy alone).
#[test]
fn g_opening_a_player_who_walks_out_keeps_the_picture() {
    let mut flight = Flight::on_foot();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    assert_eq!(flight.sees(), (NEAR, vec![]), "the new window is silent");
    for at in 106..=112 {
        flight.level(1, at, None, Vec::new());
        flight.level(2, at, Some(NEAR), Vec::new());
        flight.level(3, at, None, Vec::new());
        if at == 109 {
            flight.galaxy_opens(3, at);
        }
        let origin = if at < 109 { NEAR } else { GALAXY };
        assert_eq!(flight.sees(), (origin, vec![]), "tick {at}");
    }
}

/// ★ G-OPENING, A HULL FLIES OUT WITH ITS PILOT (F8-15e part (h)): the pilot's realm stays, and the realm round it is
/// another one now. The galaxy's words for the hull come three ticks behind its levels. PREDICTED on the text of e18:
/// FAILS at the first level (the galaxy's part of the picture was the new level at once, without a star system).
#[test]
fn g_opening_a_pilot_whose_hull_flies_out_keeps_the_picture() {
    let mut flight = Flight::aboard();
    for at in 107..=112 {
        flight.level(1, at, None, Vec::new());
        flight.round_the_hull(at);
        if at == 109 {
            flight.galaxy_opens(4, at);
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    let scene = &flight.sessions.by_session[&flight.session].shadow;
    assert!(scene.held.is_empty(), "nothing of the old chain is held");
}

/// ★ G-OPENING, TWO COMPUTERS THAT SHARE NO TICK YET (F8-15e part (h)): the galaxy is heard three ticks before the hull,
/// so its first level is of a tick that the hull's own window does not hold for three ticks. PREDICTED on the text of
/// e18: FAILS at the first level (System 7's part went when the new window spoke, and the new one had no tick).
#[test]
fn g_opening_the_old_picture_stands_until_the_two_computers_share_a_tick() {
    let mut flight = Flight::aboard();
    flight.galaxy_opens(4, 110);
    for at in 107..=112 {
        flight.level(1, at, None, Vec::new());
        flight.round_the_hull(at + 3);
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    let scene = &flight.sessions.by_session[&flight.session].shadow;
    assert!(scene.held.is_empty(), "nothing of the old chain is held");
}

/// ★ G-STILL, A HULL THAT HANGS WHILE IT IS HANDED OVER (F8-15e part (i), the second reader's finding; ruling PH83; the
/// step 1 plan's §3.123; written before its run): the galaxy speaks for the hull from the first tick on. The hull's own
/// computer says its next level two holds later, and the galaxy's level of that tick comes one pass behind it. The
/// pilot's picture holds both star systems and the planet at each pass. PREDICTED on the text before: FAILS at the first
/// pass after the silence (all three were gone for that pass).
#[test]
fn g_still_a_hull_that_hangs_while_it_is_handed_over_keeps_its_picture() {
    let mut flight = Flight::aboard();
    let (hold, beat) = (
        window_tuning(&config()).hold_ttl_ticks,
        window_keepalive_cadence(&config()),
    );
    let back = 107 + 2 * hold;
    for at in 107..back {
        flight.round_the_hull(at);
        // (The galaxy says who is there, and says it again at each beat.)
        if at % beat == 109 % beat {
            flight.galaxy_opens(4, at);
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    for at in back..back + 5 {
        flight.level(1, at, None, Vec::new());
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}, the hull alone");
        flight.round_the_hull(at);
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    let scene = &flight.sessions.by_session[&flight.session].shadow;
    assert_eq!(scene.last_t, Some(UniverseTick(back + 4)));
    assert!(scene.held.is_empty(), "nothing of the old chain is held");
}

/// ★ G-STILL, ANOTHER COMPUTER HANGS (F8-15e part (i); found by the first run of its cure): System 7's computer stops
/// under a pilot whose hull flies there, and the hull's own computer and the galaxy's go on. The hull's part of the
/// picture goes on as soon as the windows share no older tick, one ring later, and waits for nobody; System 7's part and
/// the galaxy's are held beside it for one hold more. PREDICTED: PASSES on the text before part (i); it FAILS where a
/// picture waits for each computer that hangs.
///
/// **Example.** A player stands on the third planet while the star system's computer hangs for ten seconds. The ships near
/// the player stand still for one second, and not for two and a half.
#[test]
fn g_still_where_another_computer_hangs_the_players_own_realm_goes_on() {
    let mut flight = Flight::in_near();
    let tuning = window_tuning(&config());
    let (ring, hold) = (tuning.ring_span_ticks, tuning.hold_ttl_ticks);
    for at in 106..=106 + ring + hold {
        flight.level(1, at, None, Vec::new());
        flight.level(3, at, Some(NEAR), Vec::new());
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        let scene = &flight.sessions.by_session[&flight.session].shadow;
        let drawn = if at <= 105 + ring { 105 } else { at };
        assert_eq!(scene.last_t, Some(UniverseTick(drawn)));
    }
    let past = 107 + ring + hold;
    flight.level(1, past, None, Vec::new());
    flight.level(3, past, Some(NEAR), Vec::new());
    assert_eq!(flight.sees(), (HULL, vec![NEAR, FAR, THIRD]));
}

/// ★ G-STILL, A PAUSE (F8-15e part (i), the second reader's finding; written before its run): the gateway loses the
/// directory's word for some seconds, so the pilot's session pauses and its windows close. It goes on, and its windows
/// open anew. The hull's computer speaks at once, System 7's one beat later and the galaxy's two beats later, as their own
/// realms may go on. The pilot sees the old picture until the new one is whole. PREDICTED on the text before: FAILS at the
/// first level (the planet and both star systems were gone for two beats).
///
/// **Example.** The orchestrator's computer starts again in five seconds. A pilot flies over the third planet meanwhile:
/// the picture stands still, and goes on with the planet, the star and the galaxy in it.
#[test]
fn g_still_a_pilot_who_was_paused_sees_everybody_again() {
    let mut flight = Flight::in_near();
    let beat = window_keepalive_cadence(&config());
    let entity = EntityId(77);
    let turns = |flight: &mut Flight, phase: SessionPhase| {
        let session = flight.sessions.by_session.get_mut(&flight.session);
        session.expect("the player is logged in").phase = phase;
    };
    turns(&mut flight, SessionPhase::SelfFenced { entity });
    for id in 1..=3 {
        flight.sessions.windows.close(WindowId(id));
    }
    for now in 1_000..1_000 + 4 * beat {
        let words = said(&mut flight.sessions, &mut flight.stats, now).0;
        assert_eq!(words, [], "a paused player is told nothing");
    }
    turns(&mut flight, SessionPhase::Active { entity });
    flight.opens(5, DEST, WindowScope::Occupants, HULL);
    flight.opens(6, SHARD, WindowScope::Child(HULL), NEAR);
    flight.opens(7, GALAXY_NODE, WindowScope::Child(NEAR), GALAXY);
    assert_eq!(flight.sees(), (HULL, vec![]), "the new windows are silent");
    let back = 200;
    for n in 0..=2 * beat {
        let at = back + n;
        flight.level(5, at, None, Vec::new());
        if n >= beat {
            flight.level(6, at, Some(HULL), vec![hull(at), planet(at)]);
        }
        for (first, id) in [(0, 5), (beat, 6)] {
            if n == first {
                flight.still(id, at, Vec::new());
            }
        }
        if n == 2 * beat {
            flight.galaxy_opens(7, at);
            flight.level(7, at, Some(NEAR), Vec::new());
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    let scene = &flight.sessions.by_session[&flight.session].shadow;
    assert_eq!(scene.last_t, Some(UniverseTick(back + 2 * beat)));
    assert!(scene.held.is_empty(), "nothing of the old picture is held");
}

/// ★ G-AGE, THE REALM UNDER A PLAYER (F8-15e part (i), the second reader's finding; written before its run): System 7's
/// computer hangs for longer than a look lives. Its first level comes at once, and it says its look again with its next
/// beat. The client is never told that the realm has no look. PREDICTED on the text before: FAILS at the first level (it
/// told the realm with no look, and the client drew nothing there for up to half a second).
#[test]
fn g_age_the_realm_of_a_player_keeps_its_look_when_its_computer_hung() {
    let mut flight = Flight::on_foot();
    let bag = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 1.0e3 });
    let look = WindowRow::Body {
        subject: NEAR,
        stmt: BodyStmt::SelfLook { bag: bag.clone() },
        authored_at: UniverseTick(105),
    };
    flight.hears(1, look);
    let speaks = |flight: &mut Flight, at: u64| {
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
    };
    speaks(&mut flight, 106);
    assert_eq!(flight.bags_of(NEAR), std::slice::from_ref(&bag));
    let cfg = config();
    let back = 108 + window_tuning(&cfg).look_ttl_ticks;
    for at in 107..back {
        flight.level(2, at, Some(NEAR), Vec::new());
        assert_eq!(flight.sees(), (NEAR, vec![]), "tick {at}");
    }
    let mut told = 0;
    for at in back..back + window_keepalive_cadence(&cfg) {
        speaks(&mut flight, at);
        for said in flight.bags_of(NEAR) {
            assert_eq!(said, bag, "tick {at}");
            told += 1;
        }
    }
    assert!(told > 0, "a beat tells the whole picture");
}

/// ★ G-OPENING, A COMPUTER THAT NEVER SAYS WHO STANDS STILL (F8-15e part (h)): the wait has an end, one hold after the
/// first level. PREDICTED: PASSES on the text of e18 too.
#[test]
fn g_opening_a_player_waits_one_hold_at_most_for_the_last_word() {
    let mut flight = Flight::on_foot();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    let hold = window_tuning(&config()).hold_ttl_ticks;
    for at in 106..=106 + hold {
        flight.level(1, at, None, Vec::new());
        flight.level(2, at, Some(NEAR), Vec::new());
        flight.level(3, at, None, Vec::new());
        let (origin, lacks) = flight.sees();
        if at < 106 + hold {
            assert_eq!((origin, lacks), (NEAR, vec![]), "tick {at}");
        } else {
            assert_eq!((origin, lacks), (GALAXY, vec![NEAR, FAR, THIRD]));
        }
    }
}

/// ★ A ROW THAT IS TOO FAR TO COUNT IS COUNTED (F8-15e part (g)): a pilot in System 7 and a star system that stands ten
/// thousand million million metres away, with no sky to place it in. PREDICTED on the text before: FAILS (the row was
/// left out and stood in no count).
#[test]
fn a_row_that_is_too_far_to_count_stands_in_the_gateways_counts() {
    let (mut sessions, _, _) = one_active_session();
    sessions.parents.stand(&[GALAXY, NEAR]);
    let far = RealmSnap {
        pose: StampedPose {
            pos: LatticePos::at(I64Vec3::new(5_000_000_000_000_000, 0, 0), DVec3::ZERO),
            ..StampedPose::at_rest(GALAXY_SPACE, DVec3::ZERO, UniverseTick(100))
        },
        realm: RealmId::System(9),
        frame: FrameRef::SystemSpace { system_seed: 9 },
    };
    let round = HopRow {
        child: NEAR,
        placement: FramePlacement::moving(DVec3::ZERO, DVec3::ZERO),
    };
    let round = Box::new(round);
    let mut stats = GatewayStats::default();
    let cfg = config();
    let galaxy = GatewayWindow::new(DEST, WindowScope::Child(NEAR), GALAXY);
    let windows = [
        (1, near_window(), None, vec![]),
        (2, galaxy, Some(round), vec![far]),
    ];
    for (id, window, hop, rows) in windows {
        let (id, from) = (WindowId(id), window.shard());
        let window = heard(window, window::WindowIngest::default());
        sessions.windows.open(id, window);
        let level = WindowRow::part(UniverseTick(100), hop, rows, 0, 1);
        on_window_row(from, id, level, &cfg, &mut sessions, &mut stats);
    }
    let levels = pass(&mut sessions, &mut stats, 1);
    let realms: Vec<RealmId> = levels[0].2.iter().map(|row| row.realm).collect();
    assert_eq!(realms, [NEAR, GALAXY]);
    assert_eq!(stats.window_cross_tier_refused, 1);
}
