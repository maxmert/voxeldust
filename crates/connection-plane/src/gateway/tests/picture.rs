//! THE SMALL GATES OF A PICTURE (the physics track's F8-15e part (g), ruling PH83; the step 1 plan's §3.123): what waits
//! at a window has an age, only a picture takes the place of a picture, and each row that a picture leaves out is counted.

use super::super::window_lane::end_the_old_ways;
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
    opens_whole(&mut sessions.windows, WindowId(1), near_window());
    let mut stats = GatewayStats::default();
    let states = |sessions: &mut GatewaySessions, stats: &mut GatewayStats, realm, at| {
        let row = WindowRow::Body {
            subject: realm,
            stmt: BodyStmt::Charter { bag: vec![1] },
            authored_at: UniverseTick(at),
        };
        hears_whole(SHARD, WindowId(1), row, &cfg, sessions, stats);
    };
    let level = |sessions: &mut GatewaySessions, stats: &mut GatewayStats, at| {
        let level = WindowRow::part(UniverseTick(at), None, vec![hull(at)], 0, 1);
        hears_whole(SHARD, WindowId(1), level, &cfg, sessions, stats);
    };
    let waiting = |sessions: &GatewaySessions| -> Vec<RealmId> {
        let held = &sessions.windows[&for_all(&sessions.windows, WindowId(1))].waiting;
        held.keys().copied().collect()
    };
    let (gone, again, relayed) = (RealmId::Station(1), RealmId::Station(2), THIRD);
    // Before the first level nothing has an age.
    states(&mut sessions, &mut stats, gone, 100);
    let (fence, statements) = (Fence(1), Vec::new());
    relays_whole(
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

/// ★ G-LAST-RELAY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND by a story on the line where the two lanes come
/// apart; written before the cure): THE LAST WORD OF WHAT STANDS IN A HULL COUNTS, also where it comes behind the level that names the
/// hull no more. System 7's levels go on one lane, and what its children say on another one. System 7 named the hull a moment ago,
/// and its words know still that the hull left them, so they vouch for that word. What is said of a hull that no level named
/// waits as before, and so does what comes when nobody knows of the hull any more: two silences behind the level that named it no more
/// (RESTATED with the life of these notes). PREDICTED on the text before: FAILS at the first claim (the word waits, and nobody ever reads it).
///
/// **Example.** A walker steps out of a ship onto the third planet, and in the next tick a carrier flies out of System 7. What the
/// carrier said of its hangar comes three ticks behind that. The walker saw the shuttle in the hangar from aboard, and sees it go
/// with the carrier now. Before, the hangar was empty until the galaxy's computer told of it.
#[test]
fn g_last_relay_what_a_hull_said_of_its_inside_counts_behind_the_level_without_it() {
    let known = 2 * window_tuning(&config()).silent_ttl_ticks;
    let mut heard = Relays::new();
    heard.level(100, vec![hull(100), planet(100)]);
    heard.level(101, vec![planet(101)]);
    assert_eq!(heard.says(HULL, 100), (true, 0), "a moment ago");
    let stranger = RealmId::Station(43);
    assert_eq!(heard.says(stranger, 100), (false, 1), "named by nobody");
    for at in 102..101 + known {
        heard.level(at, vec![planet(at)]);
    }
    assert_eq!(heard.says(HULL, 101), (true, 1), "one tick before that");
    heard.level(101 + known, vec![planet(101 + known)]);
    assert_eq!(heard.says(HULL, 102), (false, 2), "forgotten");
}

/// ★ G-LAST-RELAY 2, A WINDOW THAT OPENED BEHIND IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND by a wide run of the
/// stories; written before the cure): WHAT WAS SAID BEFORE THE FIRST LEVEL OF A WINDOW NEEDS NO NAME THERE. The window's first level is
/// of tick 101, and the hull left System 7 with that tick. What the hull said of its inside is of tick 100, and System 7's computer
/// forwards it. The window cannot know whom System 7 named then. It counts at once where it comes behind the level, and with the level
/// where it comes before it. What is said of the first level's own tick waits for a name as before. PREDICTED on the text before: FAILS
/// (both wait, and nobody ever reads them).
///
/// **Example.** A pilot flies into System 7, and in that tick a carrier flies out of it. The pilot sees the shuttle in the carrier's
/// hangar from the first picture on. Before, the hangar was empty until the galaxy's computer told of it.
#[test]
fn g_last_relay_a_window_that_opened_behind_it_needs_no_name() {
    let mut behind = Relays::new();
    behind.level(101, vec![planet(101)]);
    assert_eq!(behind.says(HULL, 100), (true, 0), "behind the first level");
    let other = RealmId::Station(43);
    assert_eq!(
        behind.says(other, 101),
        (false, 1),
        "of the level's own tick"
    );
    let mut before = Relays::new();
    assert_eq!(before.says(HULL, 100), (false, 1), "before the first level");
    assert_eq!(before.says(other, 101), (false, 2));
    before.level(101, vec![planet(101)]);
    assert_eq!([HULL, other].map(|of| before.holds(of)), [Some(100), None]);
    let waits = &before.sessions.windows[&for_all(&before.sessions.windows, WindowId(1))].waiting;
    assert_eq!(waits.keys().copied().collect::<Vec<_>>(), [other]);
}

/// A window on System 7's computer, for the gates of what a hull says of its inside.
struct Relays {
    sessions: GatewaySessions,
    stats: GatewayStats,
}

impl Relays {
    fn new() -> Relays {
        let mut sessions = GatewaySessions::default();
        opens_whole(&mut sessions.windows, WindowId(1), near_window());
        Relays {
            sessions,
            stats: GatewayStats::default(),
        }
    }

    /// System 7's level of tick `at` comes.
    fn level(&mut self, at: u64, rows: Vec<RealmSnap>) {
        let level = WindowRow::part(UniverseTick(at), None, rows, 0, 1);
        let (sessions, stats) = (&mut self.sessions, &mut self.stats);
        hears_whole(SHARD, WindowId(1), level, &config(), sessions, stats);
    }

    /// What the hull `of` says at the tick `at` of the crate in it comes, as System 7 forwards it: whether the window holds that, and how
    /// often a word had to wait so far.
    fn says(&mut self, of: RealmId, at: u64) -> (bool, u64) {
        let crate_space = FrameRef::StationLocal { station_seed: 7 };
        let said = RelayedStatement::Level {
            at: UniverseTick(at),
            rows: vec![row(RealmId::Station(7), crate_space, HULL_SPACE, at)],
        };
        let statements = seal_relay_statements(&[said]);
        let (window, fence, cfg) = (WindowId(1), Fence(1), config());
        let (sessions, stats) = (&mut self.sessions, &mut self.stats);
        relays_whole(
            SHARD,
            window,
            of,
            fence,
            &statements,
            Vec::new(),
            &cfg,
            sessions,
            stats,
        );
        (
            self.holds(of) == Some(at),
            self.stats.window_relay_unvouched,
        )
    }

    /// The tick of the newest word that the window holds of the inside of the hull `of`.
    fn holds(&self, of: RealmId) -> Option<u64> {
        let inside = self.sessions.windows[&for_all(&self.sessions.windows, WindowId(1))]
            .ingest
            .inside_of(of);
        let newest = inside.and_then(|words| words.newest());
        newest.map(|level| level.at.0)
    }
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
    opens_whole(&mut sessions.windows, WindowId(1), near_window());
    let mut stats = GatewayStats::default();
    let mut waits = |now: u64, speaks: bool, states: bool| {
        if speaks {
            let level = WindowRow::part(UniverseTick(now), None, vec![hull(now)], 0, 1);
            hears_whole(SHARD, WindowId(1), level, &cfg, &mut sessions, &mut stats);
        }
        if states {
            let row = WindowRow::Body {
                subject: crate_,
                stmt: BodyStmt::Charter { bag: vec![1] },
                authored_at: UniverseTick(now),
            };
            hears_whole(SHARD, WindowId(1), row, &cfg, &mut sessions, &mut stats);
        }
        pass(&mut sessions, &mut stats, now);
        let held = &sessions.windows[&for_all(&sessions.windows, WindowId(1))].waiting;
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
/// is told no other picture. ★ CORRECTED BY F8-16a (ruling PH83; the step 1 plan's §3.124 item 3b, rule 10): System 7 goes
/// on under the player for all that time; before, it stood still. The hull's words and the player's own row there bring
/// the hull's picture at their own tick, with System 7 round it. PREDICTED on the text before part (g): FAILS (after one
/// hold a level of the tick 0 that held the hull alone, and System 7 left the picture).
#[test]
fn g_silent_realm_a_player_keeps_the_picture_until_the_next_one_is_here() {
    let cfg = config();
    let (mut sessions, session, _) = one_active_session();
    sessions.parents.stand(&[NEAR]);
    let mut stats = GatewayStats::default();
    opens_whole(&mut sessions.windows, WindowId(1), near_window());
    // A computer's words at one window in one tick: its level and its still children.
    let hears =
        |sessions: &mut GatewaySessions, stats: &mut GatewayStats, (from, id), at, hop, rows| {
            let at = UniverseTick(at);
            let still = WindowRow::StaticRows {
                rows: Vec::new(),
                authored_at: at,
            };
            for word in [WindowRow::part(at, hop, rows, 0, 1), still] {
                hears_whole(from, WindowId(id), word, &cfg, sessions, stats);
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
    opens_whole(&mut sessions.windows, WindowId(2), aboard);
    let round = GatewayWindow::new(SHARD, WindowScope::Child(HULL), NEAR);
    opens_whole(&mut sessions.windows, WindowId(3), round);
    let (frame, mut outbox) = (hull(100).frame, OutboundBox::default());
    let _ = sessions.open_sub(session, DEST, frame, Fence(5), &mut outbox);
    let player = sessions.by_session.get_mut(&session);
    player.expect("the player is logged in").home_shard = Some(DEST);
    let silent = 10 * window_tuning(&cfg).hold_ttl_ticks;
    for now in 2..=silent {
        near_hears(&mut sessions, &mut stats, 100 + now);
        let levels = pass(&mut sessions, &mut stats, now);
        assert!(levels.iter().all(|(origin, ..)| *origin == NEAR), "{now}");
        let shadow = &sessions.by_session[&session].shadow;
        let shows = (shadow.origin, shadow.origin_epoch, shadow.last_t);
        assert_eq!(shows, (Some(NEAR), 1, Some(UniverseTick(100 + now))));
    }
    assert_eq!(stats.window_origin_swap_deferred, silent - 1);
    let at = 101 + silent;
    near_hears(&mut sessions, &mut stats, at);
    hears(&mut sessions, &mut stats, (DEST, 2), at, None, Vec::new());
    arrives(&mut sessions, session, HULL, at);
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
        opens_whole(&mut self.sessions.windows, WindowId(id), window);
    }

    /// The window `id` hears `word` from its computer.
    fn hears(&mut self, id: u64, word: WindowRow) {
        let id = WindowId(id);
        let from = self.sessions.windows[&id].shard();
        hears_whole(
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

    /// The window `id` hears in tick `at` that its computer said all of its opening: a word for the lookers alone (F8-17b), which says nothing of who stands
    /// still there.
    fn ends_opening(&mut self, id: u64, at: u64) {
        let (id, authored_at) = (WindowId(id), UniverseTick(at));
        let (from, rows) = (self.sessions.windows[&id].shard(), Vec::new());
        let word = WindowRow::StaticRows { rows, authored_at };
        let (sessions, stats) = (&mut self.sessions, &mut self.stats);
        on_window_row(from, id, word, &config(), sessions, stats);
    }

    /// The galaxy's window `id` hears what goes with its opening, in the shard's order: what System 7 says of its planet,
    /// that both star systems are in range, and last that they stand still.
    fn galaxy_opens(&mut self, id: u64, at: u64) {
        let planet = RelayedStatement::Level {
            at: UniverseTick(at),
            rows: vec![planet(at)],
        };
        relays_whole(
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

    /// The window `id` hears in tick `at` who stands in `of`, as its parent passes it on.
    fn relays(&mut self, id: u64, of: RealmId, at: u64, rows: Vec<RealmSnap>) {
        let at = UniverseTick(at);
        let inside = RelayedStatement::Level { at, rows };
        let id = WindowId(id);
        relays_whole(
            self.sessions.windows[&id].shard(),
            id,
            of,
            Fence(1),
            &seal_relay_statements(&[inside]),
            Vec::new(),
            &config(),
            &mut self.sessions,
            &mut self.stats,
        );
    }

    /// The window `id` hears the look that `of` says of itself, as its parent passes it on.
    fn relays_a_look(&mut self, id: u64, of: RealmId, bag: &[u8]) {
        let look = RelayedStatement::Body {
            subject: of,
            stmt: BodyStmt::SelfLook { bag: bag.to_vec() },
            authored_at: UniverseTick(105),
        };
        let id = WindowId(id);
        relays_whole(
            self.sessions.windows[&id].shard(),
            id,
            of,
            Fence(1),
            &seal_relay_statements(&[look]),
            Vec::new(),
            &config(),
            &mut self.sessions,
            &mut self.stats,
        );
    }

    /// One pass of the composer: the realm that the pilot's picture stands in, and who of the three it lacks.
    fn sees(&mut self) -> (RealmId, Vec<RealmId>) {
        self.now += 1;
        pass(&mut self.sessions, &mut self.stats, self.now);
        // (What is heard before the next pass comes in the next tick.)
        self.sessions.windows.spoken.is_now(self.now + 1);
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

    /// System 7's window on its players and the galaxy's window round System 7, which said all of their opening. Nobody looks on.
    fn over_near() -> Flight {
        let mut flight = Flight::of_nobody();
        flight.opens(1, SHARD, WindowScope::Occupants, NEAR);
        flight.opens(2, GALAXY_NODE, WindowScope::Child(NEAR), GALAXY);
        flight.still(1, 100, Vec::new());
        flight.galaxy_opens(2, 100);
        flight
    }

    /// Another player logs in. The words are said to that one from now on ([`Flight::stands`], [`Flight::sees`]).
    fn another_player(&mut self) {
        let (mut one, session, _) = one_active_session();
        let player = one.by_session.remove(&session).expect("a player");
        let player = Session {
            client: CLIENT2,
            ..player
        };
        self.session = SessionId(0xB0B);
        self.sessions.by_session.insert(self.session, player);
    }

    /// Whether the player's picture has `realm`.
    fn has(&self, realm: RealmId) -> bool {
        let shadow = &self.sessions.by_session[&self.session].shadow;
        shadow.drawn_row(realm).is_some()
    }

    /// A player who stands in System 7 and looks round for six ticks, from tick 100 on.
    fn on_foot() -> Flight {
        let mut flight = Flight::over_near();
        flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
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

    /// The pilot of [`Flight::in_near`], whose hull then crosses into the galaxy: a window at the galaxy round the hull opens.
    /// ★ The two of the old way stay open meanwhile (F8-16a, rule 15), and System 7 says nothing more about the hull. (They
    /// closed in the older text.)
    fn aboard() -> Flight {
        let mut flight = Flight::in_near();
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

    /// The galaxy's levels of tick `at` round the pilot's hull, and round System 7.
    fn round_the_hull(&mut self, at: u64) {
        let hull = row(HULL, HULL_SPACE, GALAXY_SPACE, at);
        self.level(4, at, Some(HULL), vec![hull]);
        self.level(3, at, Some(NEAR), vec![hull]);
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
    // (The player is there from the first tick on, and System 7 goes on to say what moves in it, F8-16a.)
    arrives(&mut flight.sessions, flight.session, GALAXY, 106);
    for at in 106..=112 {
        flight.level(1, at, None, vec![hull(at), planet(at)]);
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
    assert_eq!(scene.chain_authors, [HULL, GALAXY], "the new way up");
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
    assert_eq!(scene.chain_authors, [HULL, GALAXY], "the new way up");
}

/// ★ G-OPENING, A HULL THAT NOBODY NAMED YET (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 12; written after a
/// control showed that no gate held it): a player steps from System 7 into a hull, and this gateway never heard where the hull
/// stands. The word that says it comes three ticks behind the hull's own levels, and System 7's window round the hull opens
/// then. The player keeps the picture of System 7 for these ticks, and the hull's picture comes whole. PREDICTED: PASSES;
/// without the rule it FAILS at the first level (the picture is the hull alone, and the sky is gone).
///
/// **Example.** A gateway starts, and the first player who comes through it steps aboard a ship. The stars stay while the
/// gateway asks where the ship is.
#[test]
fn g_opening_a_player_keeps_the_picture_until_somebody_says_where_the_hull_stands() {
    let mut flight = Flight::on_foot();
    flight.opens(3, DEST, WindowScope::Occupants, HULL);
    flight.stands(DEST, HULL_SPACE, &[]);
    flight.still(3, 106, Vec::new());
    arrives(&mut flight.sessions, flight.session, HULL, 106);
    for at in 106..=112 {
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
        flight.level(3, at, None, Vec::new());
        if at == 109 {
            flight.sessions.parents.stand(&[GALAXY, NEAR, HULL]);
            flight.opens(4, SHARD, WindowScope::Child(HULL), NEAR);
            flight.still(4, at, Vec::new());
        }
        if at >= 109 {
            flight.level(4, at, Some(HULL), vec![hull(at), planet(at)]);
        }
        let origin = if at < 109 { NEAR } else { HULL };
        assert_eq!(flight.sees(), (origin, vec![]), "tick {at}");
    }
}

/// ★ G-OPENING, A REALM THAT DID NOT SAY ALL OF ITS OPENING (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 12;
/// written after a control showed that no gate held it): System 7's computer died and the galaxy's hangs, so a pilot sees the
/// hull alone. The pilot steps out into System 7 at its new computer. That one says its levels at once, and who stands still
/// there three ticks later. The pilot keeps the picture of the hull for these ticks, although System 7 shows no part less, and
/// then System 7 comes whole. PREDICTED: PASSES; without the rule it FAILS at the first level (an empty star system).
#[test]
fn g_opening_a_realm_that_did_not_say_all_of_its_opening_is_no_picture() {
    let mut flight = Flight::in_near();
    let (alone, anew) = (vec![NEAR, FAR, THIRD], NodeId(77));
    let out = 107 + window_tuning(&config()).silent_ttl_ticks;
    for at in 106..out {
        flight.level(1, at, None, Vec::new());
        let seen = flight.sees();
        assert_eq!(seen.0, HULL, "tick {at}");
        assert!((at + 1 < out) | (seen.1 == alone), "tick {at}: {seen:?}");
    }
    flight.opens(5, anew, WindowScope::Occupants, NEAR);
    flight.stands(anew, SYS7, &[GALAXY, NEAR]);
    arrives(&mut flight.sessions, flight.session, NEAR, out);
    for at in out..out + 5 {
        flight.level(1, at, None, Vec::new());
        flight.level(5, at, None, vec![planet(at)]);
        if at == out + 3 {
            flight.still(5, at, Vec::new());
        }
        let whole = (NEAR, vec![FAR]);
        let sees = [(HULL, alone.clone()), whole];
        assert_eq!(flight.sees(), sees[usize::from(at >= out + 3)], "tick {at}");
    }
}

/// ★ G-LOGIN, A HULL THAT NOBODY NAMED YET (F8-16a, rule 12; written after a control showed that no gate held it): a player who
/// logs in aboard such a hull has no picture that could go on, so the hull's own picture comes at its first level, and the sky
/// joins it when somebody says where the hull stands. ★ The same for a player who was told System 7 at the login and saw
/// nothing of it, because its computer said no level, before the hull took them (ADDED after the next run of that control).
#[test]
fn g_login_aboard_a_hull_that_nobody_named_the_hull_comes_first() {
    let goes_aboard = |mut flight: Flight| {
        flight.opens(1, DEST, WindowScope::Occupants, HULL);
        flight.stands(DEST, HULL_SPACE, &[]);
        flight.still(1, 100, Vec::new());
        arrives(&mut flight.sessions, flight.session, HULL, 100);
        flight.level(1, 100, None, Vec::new());
        flight.sees()
    };
    let mut saw_nothing = Flight::of_nobody();
    saw_nothing.opens(2, SHARD, WindowScope::Occupants, NEAR);
    saw_nothing.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    arrives(&mut saw_nothing.sessions, saw_nothing.session, NEAR, 99);
    assert_eq!(saw_nothing.sees(), (NEAR, vec![FAR, THIRD]), "the fixture");
    let seen = [Flight::of_nobody(), saw_nothing].map(goes_aboard);
    let hull_alone = (HULL, vec![NEAR, FAR, THIRD]);
    assert_eq!(seen, [hull_alone.clone(), hull_alone]);
}

/// ★ G-WHO-STAYS (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; written before its run): FROM WHICH PICTURES THE NEXT ONE GOES ON. A hull
/// leaves System 7's words with tick 106, and nobody says more of it (but in 5). By its last word it flies on for whoever had it, and for nobody else: for as many
/// ticks as a new picture waits for an old one ([`crate::window::WindowTuning::overlap_ticks`]: 150 ms, so eight at 50 ticks a second).
/// 1. A player in System 7 sees it in these pictures.
/// 2. Who logs in there in tick 106, alone, does not see it.
/// 3. The players of one realm share their picture. So who logs in beside the first player sees it too.
/// 4. Who comes in from the galaxy in tick 106 sees it, because the picture in the galaxy had it.
/// 5. Somebody steps out of the hull into System 7 in tick 106. The word of that comes with the levels of tick 107, and with that tick the hull
///    flies out into the galaxy, whose computer names it from tick 109 on. The player sees the hull all along: it was round them. (★ RESTATED
///    after a control showed that this case held nothing: its first picture in System 7 was of tick 105, which names the hull.)
/// 6. ★ NOBODY WHO COMES IN TAKES IT FROM THE OTHERS (F44; FOUND while this gate was written, and by three random stories). A second player
///    comes in from System 8 in tick 107. System 8's computer had named the hull in tick 106, and nobody tells System 7's players of that yet.
///    The first player sees it as in 1.
///
/// PREDICTED: PASSES but for 6. On the text before, of all these pictures the one with the newest word of the hull decided. So the hull is out from
/// tick 107 on.
#[test]
fn g_who_stays_a_last_word_keeps_a_hull_for_whoever_had_it() {
    // What System 7 and the galaxy say in tick `at`, and System 7's part in the galaxy's word for the players there.
    let part = |at: u64| -> Vec<RealmSnap> {
        let hull = (at <= 105).then(|| hull(at));
        hull.into_iter().chain([planet(at)]).collect()
    };
    let says = |flight: &mut Flight, at: u64| {
        flight.level(1, at, None, part(at));
        flight.level(2, at, Some(NEAR), Vec::new());
    };
    // Whether the player has the hull in each picture from tick 106 up to the first one in which it is out for everybody, all of System 7. `moves` is what
    // happens before it.
    let out = 106 + window_tuning(&config()).overlap_ticks;
    let stays = |mut flight: Flight, moves: &dyn Fn(&mut Flight, u64)| {
        let seen = (106..=out).map(|at| {
            says(&mut flight, at);
            moves(&mut flight, at);
            assert_eq!(flight.sees().0, NEAR, "tick {at}");
            flight.has(HULL)
        });
        seen.collect::<Vec<bool>>()
    };
    let steps_into_near = |flight: &mut Flight, at: u64| {
        flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
        arrives(&mut flight.sessions, flight.session, NEAR, at);
    };
    let sees_it: Vec<bool> = (106..=out).map(|at| at < out).collect();
    let sees_nothing = vec![false; sees_it.len()];
    let one = stays(Flight::on_foot(), &|_, _| {});
    assert_eq!(one, sees_it, "1. a player in System 7");
    let mut alone = Flight::over_near();
    (100..=105).for_each(|at| says(&mut alone, at));
    alone.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    let two = stays(alone, &|_, _| {});
    assert_eq!(two, sees_nothing, "2. a login alone");
    let mut beside = Flight::on_foot();
    beside.another_player();
    beside.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    let three = stays(beside, &|_, _| {});
    assert_eq!(three, sees_it, "3. a login beside a player");
    let mut from_the_galaxy = Flight::over_near();
    from_the_galaxy.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    from_the_galaxy.galaxy_opens(3, 100);
    from_the_galaxy.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    for at in 100..=105 {
        says(&mut from_the_galaxy, at);
        from_the_galaxy.level(3, at, None, Vec::new());
        from_the_galaxy.relays(3, NEAR, at, part(at));
        assert_eq!(from_the_galaxy.sees().0, GALAXY, "tick {at}");
        assert!(from_the_galaxy.has(HULL), "tick {at}");
    }
    // (The old picture goes on to the tick in which the player is in System 7, and then the new one takes its place.)
    let out_of_the_galaxy = |flight: &mut Flight, at: u64| {
        if at == 106 {
            flight.level(3, at, None, Vec::new());
            flight.relays(3, NEAR, at, part(at));
            steps_into_near(flight, at);
        }
    };
    let four = stays(from_the_galaxy, &out_of_the_galaxy);
    assert_eq!(four, sees_it, "4. from the galaxy");
    let mut from_the_hull = Flight::over_near();
    from_the_hull.opens(3, DEST, WindowScope::Occupants, HULL);
    from_the_hull.opens(4, SHARD, WindowScope::Child(HULL), NEAR);
    from_the_hull.still(3, 100, Vec::new());
    from_the_hull.still(4, 100, Vec::new());
    from_the_hull.stands(DEST, HULL_SPACE, &[GALAXY, NEAR, HULL]);
    let all_say = |flight: &mut Flight, at: u64| {
        let in_near = (at <= 106).then(|| hull(at));
        let in_near: Vec<RealmSnap> = in_near.into_iter().chain([planet(at)]).collect();
        let round = (at >= 109).then(|| row(HULL, HULL_SPACE, GALAXY_SPACE, at));
        flight.level(1, at, None, in_near.clone());
        flight.level(2, at, Some(NEAR), round.into_iter().collect());
        flight.level(3, at, None, Vec::new());
        // (Nobody says to a hull where it stands in the realm that it left.)
        if at <= 106 {
            flight.level(4, at, Some(HULL), in_near);
        }
    };
    for at in 100..=106 {
        all_say(&mut from_the_hull, at);
        assert_eq!(from_the_hull.sees().0, HULL, "tick {at}");
    }
    let (now, into) = (
        TickId(from_the_hull.now),
        super::chains::place(&[GALAXY, HULL]),
    );
    let parents = &mut from_the_hull.sessions.parents;
    let _ = parents.moved(&into, GALAXY_NODE, UniverseTick(107), now);
    for at in 107..=110 {
        all_say(&mut from_the_hull, at);
        if at == 107 {
            steps_into_near(&mut from_the_hull, 106);
        }
        assert_eq!(from_the_hull.sees().0, NEAR, "tick {at}");
        assert!(from_the_hull.has(HULL), "5. out of the hull, tick {at}");
    }
    let mut with_a_guest = Flight::on_foot();
    let first = with_a_guest.session;
    with_a_guest.opens(3, DEST, WindowScope::Occupants, FAR);
    with_a_guest.opens(4, GALAXY_NODE, WindowScope::Child(FAR), GALAXY);
    with_a_guest.still(3, 100, Vec::new());
    with_a_guest.galaxy_opens(4, 100);
    let far = FrameRef::SystemSpace { system_seed: 8 };
    let far_says = |flight: &mut Flight, at: u64| {
        let hull = (at == 106).then(|| row(HULL, HULL_SPACE, far, at));
        flight.level(3, at, None, hull.into_iter().collect());
        flight.level(4, at, Some(FAR), Vec::new());
    };
    (100..=105).for_each(|at| far_says(&mut with_a_guest, at));
    with_a_guest.another_player();
    let guest = with_a_guest.session;
    with_a_guest.stands(DEST, far, &[GALAXY, FAR]);
    with_a_guest.session = first;
    let comes = |flight: &mut Flight, at: u64| {
        far_says(flight, at);
        flight.session = guest;
        if at == 107 {
            assert!(flight.has(HULL), "the guest had it in System 8");
            steps_into_near(flight, at);
        }
        flight.session = first;
    };
    let six = stays(with_a_guest, &comes);
    assert_eq!(six, sees_it, "6. a guest from System 8");
}

/// ★ G-OPENING-ENDS (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)): A NEW LOOKER WAITS FOR THE END OF THEIR OWN OPENING, ALSO WHERE THE REALM SPEAKS TO THIS
/// GATEWAY SINCE LONG. A pilot walks aboard a hull in System 7 with tick 103. System 7's words for everybody are here since tick 100, with a freighter that is parked out
/// of the hull's range. What belongs to the new looker comes on their own window: the hull's place at each tick, the list with tick 105, and behind it the end.
/// Until then the pilot keeps the picture of System 7. PREDICTED: PASSES (a control that reads the end of the shared words' opening fails here: the picture of tick 103
/// would show the freighter, because no list says that it is out of range).
#[test]
fn g_opening_ends_a_new_looker_waits_for_their_own_list() {
    let mut flight = Flight::over_near();
    let parked = RealmId::Planet(9);
    let freighter = |at: u64| row(parked, planet(at).frame, planet(at).pose.frame, at);
    flight.still(1, 100, vec![freighter(100)]);
    flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    let mut seen = Vec::new();
    for at in 100..=107_u64 {
        if at == 103 {
            flight.stands(DEST, HULL_SPACE, &[GALAXY, NEAR, HULL]);
            flight.opens(3, DEST, WindowScope::Occupants, HULL);
            flight.opens(4, SHARD, WindowScope::Child(HULL), NEAR);
            flight.still(3, at, Vec::new());
            arrives(&mut flight.sessions, flight.session, HULL, at);
        }
        flight.level(1, at, None, vec![planet(at), hull(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
        if at >= 103 {
            flight.level(3, at, None, Vec::new());
            flight.level(4, at, Some(HULL), vec![planet(at), hull(at)]);
        }
        if at == 105 {
            let list = WindowRow::Membership {
                added: vec![THIRD],
                removed: Vec::new(),
            };
            flight.hears(4, list);
            flight.ends_opening(4, at);
        }
        let origin = flight.sees().0;
        seen.push((at, origin, flight.has(parked)));
    }
    let before = (100..=104).map(|at| (at, NEAR, true));
    let aboard = (105..=107).map(|at| (at, HULL, false));
    assert_eq!(seen, before.chain(aboard).collect::<Vec<_>>());
}

/// ★ G-RIM (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n); written before the cure; FOUND by the comparison of the two gateways' pictures): A SHIP
/// THAT IS PARKED AT THE RIM OF A PLAYER'S RANGE LEAVES THE PICTURE THE SAME WAY WHOEVER ELSE LOOKS. System 7 says once to all who stands still there,
/// and the player's own list says who of them is in range. PREDICTED on the text before: 1 PASSES, 2 and 3 FAIL (the ship left with the list).
/// 1. Nobody else has the ship in range, so System 7's next word about all who stand still names it no more. It is in the pictures of as many ticks more as a new picture
///    waits for an old one ([`crate::window::WindowTuning::overlap_ticks`]: 150 ms).
/// 2. Another player here has it in range, so System 7 names it on. The same.
/// 3. The player's list comes one tick before that word. No picture between the two is without the ship.
///
/// **Example.** Two pilots fly past a parked freighter, one of them farther out. The freighter leaves the range of that one, and it goes out of the
/// picture as if the other pilot was not there.
#[test]
fn g_rim_a_parked_ship_leaves_a_range_the_same_way_whoever_else_looks() {
    // The ship is out of range with tick 106; `ends` is the tick from which System 7 names it no more. Is it in the pictures of the next ticks?
    let last = 105 + window_tuning(&config()).overlap_ticks;
    let leaves = |ends: Option<u64>| {
        let mut flight = Flight::over_near();
        flight.still(1, 100, vec![hull(100)]);
        flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
        let list = |came: &[RealmId], left: &[RealmId]| WindowRow::Membership {
            added: came.to_vec(),
            removed: left.to_vec(),
        };
        flight.hears(1, list(&[HULL], &[]));
        (100..=last + 2)
            .map(|at| {
                if at == 106 {
                    flight.hears(1, list(&[], &[HULL]));
                }
                if ends == Some(at) {
                    flight.still(1, at, Vec::new());
                }
                flight.level(1, at, None, vec![planet(at)]);
                flight.level(2, at, Some(NEAR), Vec::new());
                assert_eq!(flight.sees().0, NEAR, "tick {at}");
                flight.has(HULL)
            })
            .collect::<Vec<bool>>()
    };
    let is_there = |until: u64| -> Vec<bool> { (100..=last + 2).map(|at| at <= until).collect() };
    assert_eq!(leaves(Some(106)), is_there(last), "1. nobody else looks");
    assert_eq!(leaves(None), is_there(last), "2. somebody else looks");
    assert_eq!(
        leaves(Some(107)),
        is_there(last + 1),
        "3. the list comes first"
    );
}

/// ★ G-WHO-STAYS 2 (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F45; FOUND by a story of the second cast; written before its run): A NEW
/// PICTURE CAN BE OF AN EARLIER TICK THAN THE ONE BEFORE. A hull flies out of System 7 into the galaxy. System 7 names it up to tick 105, and the
/// galaxy's computer from tick 107 on. A player in the galaxy has it in the picture of tick 107 by the galaxy's word. Then the player flies into
/// System 7, whose computer is one tick later, so the first picture there is of tick 106. The hull is in it, where System 7 said it last, as it
/// is for each player in System 7. And it is in the next pictures, by the galaxy's word.
///
/// PREDICTED on the text before: FAILS in the picture of tick 106 alone. The galaxy's word of tick 107 is newer than System 7's last one, so the
/// old picture kept nobody by that one, and the hull was out for one picture.
#[test]
fn g_who_stays_in_a_picture_of_the_tick_before() {
    let part = |at: u64| -> Vec<RealmSnap> {
        let hull = (at <= 105).then(|| hull(at));
        hull.into_iter().chain([planet(at)]).collect()
    };
    let galaxy_says = |flight: &mut Flight, at: u64| {
        let hull = (at >= 107).then(|| row(HULL, HULL_SPACE, GALAXY_SPACE, at));
        let hull: Vec<RealmSnap> = hull.into_iter().collect();
        flight.level(2, at, Some(NEAR), hull.clone());
        flight.level(3, at, None, hull);
        flight.relays(3, NEAR, at, part(at));
    };
    let mut flight = Flight::over_near();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.galaxy_opens(3, 100);
    flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    let tick = |flight: &Flight| {
        let shadow = &flight.sessions.by_session[&flight.session].shadow;
        shadow.last_t.expect("a picture").0
    };
    for at in 100..=107 {
        galaxy_says(&mut flight, at);
        assert_eq!(flight.sees().0, GALAXY, "tick {at}");
        assert_eq!((tick(&flight), flight.has(HULL)), (at, true));
        // (System 7's computer is one tick later.)
        flight.level(1, at - 1, None, part(at - 1));
    }
    flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    arrives(&mut flight.sessions, flight.session, NEAR, 106);
    let seen = [106, 107, 108].map(|at| {
        if at > 106 {
            galaxy_says(&mut flight, at + 1);
            flight.level(1, at, None, part(at));
        }
        assert_eq!(flight.sees().0, NEAR, "tick {at}");
        (tick(&flight), flight.has(HULL))
    });
    assert_eq!(seen, [(106, true), (107, true), (108, true)]);
}

/// ★ G-WAY-BACK, THE WINDOWS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 15; written before its run): when
/// the old way up of a hull is over. A pilot's hull flies from System 7 into the galaxy, and the galaxy's window round the
/// hull opens with the note.
/// 1. While that window is silent, the way through System 7 stays, however long that takes.
/// 2. It stays until the galaxy's window said more levels than a new picture waits for an old one, and all of its opening. ★ Here its first list is of one tick
///    behind its first level, and a level from before that list does not count (F8-17b, rule (o); CORRECTED with it: one tick later than before).
/// 3. Then the hull turns back at once. The window on System 7 round the hull is still open, with its levels of the time
///    before. They are no word of the new time: the way through the galaxy stays until System 7 said as many new ones. And
///    of the two ways the picture takes the one with the newer words: the galaxy's, until System 7 names the hull again.
/// 4. A way whose old window never said a level of the hull ends at once: it shows nothing.
///
/// The pilot's picture holds both star systems and the planet at each tick.
#[test]
fn g_way_back_an_old_way_is_over_when_the_new_one_shows_the_hull() {
    let tuning = window_tuning(&config());
    let mut flight = Flight::in_near();
    let moves = |flight: &mut Flight, round: &[RealmId], node: NodeId, at: u64| {
        let path = [&[GALAXY], round, &[HULL]].concat();
        let path = super::chains::place(&path);
        let now = TickId(flight.now);
        let _ = flight
            .sessions
            .parents
            .moved(&path, node, UniverseTick(at), now);
        end_the_old_ways(&mut flight.sessions, &tuning);
    };
    let ways = |flight: &Flight| -> Vec<Vec<RealmId>> {
        let parents = &flight.sessions.parents;
        let ways = parents.before(&parents.chain(HULL)).into_iter();
        ways.map(|way| way.realms).collect()
    };
    let (near_way, galaxy_way) = (vec![GALAXY, NEAR, HULL], vec![GALAXY, HULL]);
    // (The gateway knows both computers, and the galaxy's window round the hull opens with the note.)
    for (realm, node) in [(NEAR, SHARD), (GALAXY, GALAXY_NODE)] {
        flight.sessions.realm_heads.is_given(realm, node);
    }
    flight.opens(4, GALAXY_NODE, WindowScope::Child(HULL), GALAXY);
    moves(&mut flight, &[], GALAXY_NODE, 106);
    assert_eq!(ways(&flight), std::slice::from_ref(&near_way));
    // 1. and 2.
    let speaks = 116;
    let opens = speaks + 1;
    let whole = opens + tuning.overlap_ticks;
    for at in 106..=whole {
        flight.level(1, at, None, Vec::new());
        let round = row(HULL, HULL_SPACE, GALAXY_SPACE, at);
        flight.level(3, at, Some(NEAR), vec![round]);
        if at >= speaks {
            flight.level(4, at, Some(HULL), vec![round]);
        }
        if at == opens {
            flight.galaxy_opens(4, at);
        }
        if at % 25 == 0 {
            flight.galaxy_opens(3, at);
        }
        end_the_old_ways(&mut flight.sessions, &tuning);
        let is_over = at == whole;
        assert_eq!(ways(&flight).is_empty(), is_over, "tick {at}");
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    // 3. The hull turns back: System 7's window round it still holds the levels up to tick 105.
    let back = whole + 1;
    moves(&mut flight, &[NEAR], SHARD, back);
    assert_eq!(ways(&flight), std::slice::from_ref(&galaxy_way));
    let speaks = back + 2;
    for at in back..=speaks + tuning.overlap_ticks {
        flight.level(1, at, None, Vec::new());
        if at >= speaks {
            flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
        }
        flight.level(3, at, Some(NEAR), Vec::new());
        end_the_old_ways(&mut flight.sessions, &tuning);
        let is_over = at == speaks + tuning.overlap_ticks;
        assert_eq!(ways(&flight).is_empty(), is_over, "tick {at}");
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        let scene = &flight.sessions.by_session[&flight.session].shadow;
        let way = if at < speaks { &galaxy_way } else { &near_way };
        assert!(scene.chain_authors.iter().eq(way.iter().rev()), "tick {at}");
    }
    // 4. The first word about another hull was wrong: nobody ever saw it in the galaxy.
    let other = super::chains::hull(9);
    let _ = flight.sessions.parents.moved(
        &super::chains::place(&[GALAXY, other]),
        GALAXY_NODE,
        UniverseTick(200),
        TickId(flight.now),
    );
    let _ = flight.sessions.parents.moved(
        &super::chains::place(&[GALAXY, NEAR, other]),
        SHARD,
        UniverseTick(201),
        TickId(flight.now),
    );
    let parents = &flight.sessions.parents;
    assert_eq!(parents.before(&parents.chain(other)).len(), 1);
    end_the_old_ways(&mut flight.sessions, &tuning);
    let parents = &flight.sessions.parents;
    assert!(parents.before(&parents.chain(other)).is_empty());
}

/// ★ G-TWO-WAYS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 15; written after a control showed that no gate
/// held it): of two ways up the picture takes the one that shows more. A pilot's hull flies from System 7 down into the realm
/// of the third planet. The planet's computer names the hull at once, and System 7's window round the planet speaks five
/// ticks later. Until then the way through System 7 shows both star systems and the planet, and then the new one does.
///
/// PREDICTED: PASSES; where a way that shows less is as good, it FAILS at the planet's first level (the star systems are
/// gone for five ticks).
#[test]
fn g_two_ways_the_one_that_shows_more_is_taken() {
    let mut flight = Flight::in_near();
    let planet_node = NodeId(1_013);
    flight.opens(4, planet_node, WindowScope::Child(HULL), THIRD);
    flight.opens(5, SHARD, WindowScope::Child(THIRD), NEAR);
    flight.sessions.parents.stand(&[GALAXY, NEAR, THIRD, HULL]);
    flight.still(4, 106, Vec::new());
    for at in 106..=115 {
        flight.level(1, at, None, Vec::new());
        flight.level(3, at, Some(NEAR), Vec::new());
        let landed = row(HULL, HULL_SPACE, planet(at).frame, at);
        flight.level(4, at, Some(HULL), vec![landed]);
        if at == 111 {
            flight.still(5, at, Vec::new());
        }
        if at >= 111 {
            flight.level(5, at, Some(THIRD), vec![planet(at)]);
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    let scene = &flight.sessions.by_session[&flight.session].shadow;
    assert_eq!(scene.chain_authors, [HULL, THIRD, NEAR, GALAXY]);
}

/// ★ G-TWO-WAYS, ALIKE (F8-16a, rule 15; written after a control showed that no gate held it): where two ways up show as much
/// of the picture and their words stand equally near, the one that the book names is taken. A pilot flew out of System 7 and is
/// back. The galaxy's last word of the hull is one tick old, and System 7's first word is one tick ahead, because the frame
/// between them was lost.
///
/// PREDICTED: PASSES; where the book has no voice, it FAILS (the galaxy's way, whose window opened last).
#[test]
fn g_two_ways_of_two_that_are_alike_the_books_one_is_taken() {
    let mut flight = Flight::aboard();
    flight.galaxy_opens(4, 106);
    for at in 107..=109 {
        flight.level(1, at, None, Vec::new());
        flight.round_the_hull(at);
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
    }
    let ways = |flight: &Flight| {
        let scene = &flight.sessions.by_session[&flight.session].shadow;
        scene.chain_authors.clone()
    };
    assert_eq!(ways(&flight), [HULL, GALAXY]);
    flight.sessions.parents.stand(&[GALAXY, NEAR, HULL]);
    flight.level(1, 110, None, Vec::new());
    flight.level(2, 111, Some(HULL), vec![hull(111), planet(111)]);
    flight.level(3, 110, Some(NEAR), Vec::new());
    assert_eq!(flight.sees(), (HULL, vec![]));
    assert_eq!(ways(&flight), [HULL, NEAR, GALAXY]);
}

/// ★ G-BACK, THE GALAXY HANGS (F8-16a; written after a control showed that no gate held it): a player floats out of System 7
/// for longer than one hold, and the galaxy's computer hangs. The player is back, and System 7's picture goes on in that tick.
/// Only behind a silence of System 7 itself would the picture wait for the galaxy, because everybody comes back then.
///
/// PREDICTED: PASSES; where nobody counts the levels that System 7 said meanwhile, it FAILS (the picture stands for a look's
/// life more).
#[test]
fn g_back_a_picture_waits_for_nobody_where_its_own_realm_spoke() {
    fn shadow(flight: &mut Flight) -> &mut window::ShadowScene {
        let session = flight.sessions.by_session.get_mut(&flight.session);
        &mut session.expect("the player is logged in").shadow
    }
    let ttl = window_tuning(&config()).silent_ttl_ticks;
    let mut flight = Flight::on_foot();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    shadow(&mut flight).is_left = true;
    let back = 105 + ttl + 2;
    for at in 106..back {
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        assert_eq!(flight.sees(), (NEAR, vec![]), "tick {at}");
        assert_eq!(shadow(&mut flight).last_t, Some(UniverseTick(105)));
    }
    flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    flight.level(1, back, None, vec![hull(back), planet(back)]);
    assert_eq!(flight.sees(), (NEAR, vec![FAR]), "the galaxy is silent");
    assert_eq!(shadow(&mut flight).last_t, Some(UniverseTick(back)));
}

/// ★ G-BACK (F8-16a, rules 10 and 12; written after the controls showed that no gate held them): a player floats out of
/// System 7, and the galaxy's computer is heard and never names the player. The copy in System 7 ends, so System 7's
/// picture stands. Then the player is back in System 7: its picture goes on at once, and nothing is left of the wait for the
/// galaxy. When the player floats out again, the galaxy has one whole hold again.
///
/// **Example.** A player steps over the edge of System 7 and back in the same second. The ships round the player fly on.
#[test]
fn g_back_a_player_who_comes_back_sees_the_realm_go_on() {
    let hold = window_tuning(&config()).hold_ttl_ticks;
    let mut flight = Flight::on_foot();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.ends_opening(3, 105);
    let mut at = 105;
    let mut speaks = |flight: &mut Flight| {
        at += 1;
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
        flight.level(3, at, None, Vec::new());
        assert_eq!(flight.sees(), (NEAR, vec![]), "tick {at}");
        let shadow = &flight.sessions.by_session[&flight.session].shadow;
        (shadow.last_t == Some(UniverseTick(at)), shadow.swap_waits)
    };
    for out in 0..2 {
        flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
        let session = flight.sessions.by_session.get_mut(&flight.session);
        session.expect("the player is logged in").shadow.is_left = true;
        for level in 1..hold {
            let (goes_on, waits) = speaks(&mut flight);
            assert!(!goes_on, "the old picture stands");
            let passed = waits.map(|(realm, waited)| (realm, waited.passed()));
            assert_eq!(passed, Some((GALAXY, level)), "time {out}");
        }
        flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
        assert_eq!(speaks(&mut flight), (true, None));
    }
}

/// ★ G-PICTURE-STANDS, BEHIND THE RELEASE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, the end of rule 10; FOUND by
/// a review; written before the cure): a player walks from System 7 into the galaxy. The galaxy's figures reach the client,
/// so the hand-over is released and the subscription in System 7 closes; the player's own row got lost, so the picture waits
/// for it. Then the player's copy in System 7 ends. From that word on System 7's picture stands: nothing follows the player
/// there any more, and that computer does not ask for the player what others see. The word of another player's end changes
/// nothing, and neither does a word from a computer that does not serve System 7.
///
/// RED on the text before: the picture went on, because the end was heard only where the subscription was open.
#[test]
fn g_picture_stands_where_the_copy_ends_behind_the_release() {
    let mut flight = Flight::on_foot();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.ends_opening(3, 105);
    flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    let own = EntityId(77);
    let sessions = &mut flight.sessions;
    sessions.by_entity.insert(own, flight.session);
    sessions.realm_heads.is_given(NEAR, SHARD);
    let player = sessions.by_session.get_mut(&flight.session);
    let player = player.expect("the player is logged in");
    let _ = player.subs.remove(&SHARD);
    let mut at = 105;
    let mut goes_on = |flight: &mut Flight| {
        at += 1;
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
        flight.level(3, at, None, Vec::new());
        assert_eq!(flight.sees(), (NEAR, vec![]), "tick {at}");
        let shown = flight.sessions.by_session[&flight.session].shadow.last_t;
        shown == Some(UniverseTick(at))
    };
    let ends = |flight: &mut Flight, from: NodeId, entity: EntityId| {
        let mut outbox = OutboundBox::default();
        let at = UniverseTick(106);
        let (sessions, stats) = (&mut flight.sessions, &mut flight.stats);
        fan_entity_removed(from, Fence(5), entity, at, sessions, stats, &mut outbox);
    };
    assert!(goes_on(&mut flight));
    ends(&mut flight, SHARD, EntityId(8));
    ends(&mut flight, DEST, own);
    assert!(goes_on(&mut flight), "the copy in System 7 is there");
    ends(&mut flight, SHARD, own);
    assert!(!goes_on(&mut flight), "it ended, so the picture stands");
}

/// ★ G-LOGIN (F8-16a, rule 12; written after a control showed that no gate held it): a login has no picture that the new one
/// must meet, so its first picture is of the newest tick, and it is the only one of that pass. (The player's own row came two
/// ticks before.)
#[test]
fn g_login_the_first_picture_is_of_the_newest_tick() {
    let mut flight = Flight::of_nobody();
    flight.opens(1, SHARD, WindowScope::Occupants, NEAR);
    flight.opens(2, GALAXY_NODE, WindowScope::Child(NEAR), GALAXY);
    flight.stands(SHARD, SYS7, &[GALAXY, NEAR]);
    flight.still(1, 100, Vec::new());
    flight.galaxy_opens(2, 100);
    for at in 100..=105 {
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
    }
    arrives(&mut flight.sessions, flight.session, NEAR, 103);
    assert_eq!(flight.sees(), (NEAR, vec![]));
    let scene = &flight.sessions.by_session[&flight.session].shadow;
    let shown = (scene.last_t, flight.stats.window_folds);
    assert_eq!(shown, (Some(UniverseTick(105)), 1));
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
}

/// ★ G-STILL, NOTHING LEAVES A PICTURE THAT STANDS (F8-16c, rule C-6; FOUND by a random story; written before the cure): a pilot's
/// hull flies from System 7 into the galaxy, and its own computer hangs right behind the crossing. The galaxy names the hull
/// more than one hold behind the hull's last word, so no picture of that word can be made of the galaxy's window, and its
/// fourth level ends the old way up. The pilot keeps the old picture, with both star systems and the planet in it, and with
/// the planet's look at each beat. When the hull's computer speaks again, the picture goes on by the new way, whole at once.
///
/// (Five frames in a row of the galaxy's other window got lost behind the crossing. So the picture stands one tick before the
/// hull's last word, and the end of the old way let it go on by that tick. ★ With an overlap of eight ticks that window lets go of its last word before the gap while
/// the old way still holds. The word behind the gap is nearer to the hull's last one then, so the picture goes on by that tick, and nothing leaves it.)
///
/// RED on the text before: at the galaxy's fourth level the picture was the hull alone, for as long as its computer hung.
///
/// **Example.** A pilot flies out of System 7, and the program of the pilot's ship hangs for two seconds. The picture stands
/// still for that time, and the stars and the planets stay in it.
#[test]
fn g_still_nothing_leaves_the_picture_of_a_hull_that_hangs() {
    let tuning = window_tuning(&config());
    let beat = window_keepalive_cadence(&config());
    let mut flight = Flight::in_near();
    for (realm, node) in [(NEAR, SHARD), (GALAXY, GALAXY_NODE)] {
        flight.sessions.realm_heads.is_given(realm, node);
    }
    let bag = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 6.4e6 });
    let list = WindowRow::Membership {
        added: vec![THIRD],
        removed: Vec::new(),
    };
    flight.hears(2, list);
    flight.relays_a_look(2, THIRD, &bag);
    flight.opens(4, GALAXY_NODE, WindowScope::Child(HULL), GALAXY);
    let (path, now) = (super::chains::place(&[GALAXY, HULL]), TickId(flight.now));
    let parents = &mut flight.sessions.parents;
    let _ = parents.moved(&path, GALAXY_NODE, UniverseTick(107), now);
    let ends = |flight: &mut Flight| {
        end_the_old_ways(&mut flight.sessions, &tuning);
        let parents = &flight.sessions.parents;
        parents.before(&parents.chain(HULL)).is_empty()
    };
    let shown = |flight: &Flight| {
        let scene = &flight.sessions.by_session[&flight.session].shadow;
        (scene.last_t.map(|at| at.0), scene.chain_authors.clone())
    };
    let round = |at: u64| vec![row(HULL, HULL_SPACE, GALAXY_SPACE, at)];
    flight.level(1, 106, None, Vec::new());
    flight.level(2, 106, Some(HULL), vec![hull(106), planet(106)]);
    flight.level(3, 106, Some(NEAR), Vec::new());
    let told = flight.bags_of(THIRD);
    assert_eq!(told, std::slice::from_ref(&bag), "the last whole tick");
    flight.level(1, 107, None, Vec::new());
    let speaks = 107 + tuning.hold_ttl_ticks + 1;
    let over = speaks + tuning.overlap_ticks;
    let is_let_go = 112 + tuning.ring_span_ticks + 1;
    let old = |at: u64| {
        let stands = if at < is_let_go { 106 } else { 107 };
        (Some(stands), vec![HULL, NEAR, GALAXY])
    };
    for at in 107..=over {
        if at > 111 {
            flight.level(3, at, Some(NEAR), round(at));
        }
        if at >= speaks {
            flight.level(4, at, Some(HULL), round(at));
        }
        if at == speaks {
            flight.galaxy_opens(4, at);
        }
        assert_eq!(ends(&mut flight), at == over, "tick {at}");
        if at == over {
            // (The windows of a way that is over close in the same tick.)
            for id in 2..=3 {
                closes_whole(&mut flight.sessions.windows, WindowId(id));
            }
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        assert_eq!(shown(&flight), old(at), "tick {at}");
    }
    let told: Vec<Vec<u8>> = (0..beat).flat_map(|_| flight.bags_of(THIRD)).collect();
    assert_eq!(told, [bag], "a beat tells the whole picture again");
    let back = over + 1;
    flight.level(1, back, None, Vec::new());
    flight.level(4, back, Some(HULL), round(back));
    assert_eq!(flight.sees(), (HULL, vec![]), "the hull speaks again");
    assert_eq!(shown(&flight), (Some(back), vec![HULL, GALAXY]));
}

/// ★ G-STILL, A REALM THAT IS LATE FOR GOOD (F8-16c, rule C-6): the words of a hull's own computer come more than one hold behind
/// all others, and then the galaxy's computer dies. Its last word goes on for as long as at any other hull. Then the
/// picture waits for it for the life of a look, by the hull's own levels, and goes on without it.
///
/// PREDICTED: FAILS on the text before (the picture went on at once); without the end of the wait it would stand for good.
///
/// ★ While such a picture lacks nothing it is one scene: the client is told to begin anew once, when the wait is over, and not at each
/// tick. (ADDED for a condition of the wait that no gate held.)
#[test]
fn g_still_a_realm_that_is_late_for_good_waits_for_a_looks_life_at_most() {
    let tuning = window_tuning(&config());
    let mut flight = Flight::in_near();
    let late = tuning.hold_ttl_ticks + 9;
    let shadow = |flight: &Flight| {
        let shadow = &flight.sessions.by_session[&flight.session].shadow;
        (shadow.last_t, shadow.origin_epoch)
    };
    let shown = |flight: &Flight| shadow(flight).0;
    let near = |flight: &mut Flight, at: u64| {
        flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
    };
    for at in 106..106 + late {
        near(&mut flight, at);
        flight.level(3, at, Some(NEAR), Vec::new());
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}, the hull hangs");
    }
    let (_, epoch) = shadow(&flight);
    let last = 106 + late + 10;
    let gone = last + tuning.silent_ttl_ticks + 1;
    let goes = gone + tuning.look_ttl_ticks;
    for at in 106..=goes {
        flight.level(1, at, None, Vec::new());
        near(&mut flight, at + late);
        if at + late <= last {
            flight.level(3, at + late, Some(NEAR), Vec::new());
        }
        let whole = (HULL, vec![]);
        let without_the_galaxy = (HULL, vec![FAR]);
        let sees = if at < goes { whole } else { without_the_galaxy };
        assert_eq!(flight.sees(), sees, "tick {at}");
        let stands = (gone..goes).contains(&at);
        let is_of = if stands { gone - 1 } else { at };
        assert_eq!(shown(&flight), Some(UniverseTick(is_of)), "tick {at}");
    }
    assert_eq!(shadow(&flight).1, epoch + 1, "a scene begins once");
}

/// ★ G-STILL, ANOTHER COMPUTER HANGS (F8-15e part (i); found by the first run of its cure): System 7's computer stops
/// under a pilot whose hull flies there, and the hull's own computer and the galaxy's go on. ★ RESTATED by F8-16a (ruling
/// PH83; the step 1 plan's §3.124 item 3b, rule 16): the picture waits for System 7 for five ticks, which is as late as a
/// client that draws 120 ms behind can take a word at 50 ticks a second. Then it is of the hull's newest tick, and System
/// 7's last word goes on in it: a computer that is silent has no voice in the choice of the tick. Before, the whole picture
/// stood for one ring, and then System 7's part was held for one hold more. System 7, and what is above it, leaves the
/// picture after the same time as before. PREDICTED on the text before: FAILS at tick 111 (the picture stood at tick 105).
///
/// **Example.** A player stands on the third planet while the star system's computer hangs for ten seconds. The ships near
/// the player fly on, and the star system does so by its last word for two seconds. Then the star and the other planets are
/// gone, until their computer speaks again.
#[test]
fn g_still_where_another_computer_hangs_the_players_own_realm_goes_on() {
    let mut flight = Flight::in_near();
    let tuning = window_tuning(&config());
    let last = 105 + tuning.silent_ttl_ticks;
    for at in 106..=last {
        flight.level(1, at, None, Vec::new());
        flight.level(3, at, Some(NEAR), Vec::new());
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        let scene = &flight.sessions.by_session[&flight.session].shadow;
        let drawn = if at > 105 + tuning.late_ticks {
            at
        } else {
            105
        };
        assert_eq!(scene.last_t, Some(UniverseTick(drawn)), "tick {at}");
    }
    flight.level(1, last + 1, None, Vec::new());
    flight.level(3, last + 1, Some(NEAR), Vec::new());
    assert_eq!(flight.sees(), (HULL, vec![NEAR, FAR, THIRD]));
    // System 7 speaks again: everybody is back in that tick.
    let back = last + 2;
    flight.level(1, back, None, Vec::new());
    flight.level(2, back, Some(HULL), vec![hull(back), planet(back)]);
    flight.level(3, back, Some(NEAR), Vec::new());
    assert_eq!(flight.sees(), (HULL, vec![]));
}

/// ★ G-STILL, EVERYBODY PAUSES (F8-16a, rule 16; written before its run): no window hears a word for more than one hold, as
/// where the orchestrator is out and each realm pauses (F8-3). Then the hull's computer goes on, System 7's five ticks
/// later and the galaxy's five more. Nothing in a realm that paused catches up the time, so no last word goes on over it:
/// the picture stands at its old tick until the three have spoken again. PREDICTED on the first text of rule 16: FAILS at
/// the hull's first word (the picture was of that tick, with System 7 moved on by the whole pause).
///
/// **Example.** The orchestrator's computer starts again in five seconds. A freighter flies past the pilot at 200 m/s, and it
/// stands still while its realm pauses. Before the cure the pilot saw it 1 km ahead for half a second, and then back.
#[test]
fn g_still_no_word_goes_on_over_a_pause_of_everybody() {
    let mut flight = Flight::in_near();
    let back = 107 + 2 * window_tuning(&config()).hold_ttl_ticks;
    let shown = |flight: &Flight| flight.sessions.by_session[&flight.session].shadow.last_t;
    for now in 106..back {
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {now}");
    }
    for at in back..back + 10 {
        flight.level(1, at, None, Vec::new());
        if at >= back + 5 {
            flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        assert_eq!(shown(&flight), Some(UniverseTick(105)), "tick {at}");
    }
    let at = back + 10;
    flight.level(1, at, None, Vec::new());
    flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
    flight.level(3, at, Some(NEAR), Vec::new());
    assert_eq!(flight.sees(), (HULL, vec![]));
    assert_eq!(shown(&flight), Some(UniverseTick(at)));
}

/// ★ G-STILL, THE CLOCK STANDS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; FOUND by a review): the
/// orchestrator's program hangs for more than one hold. The clock is its word, so no tick passes for anybody, and each realm
/// pauses. Then it goes on with the next tick: the hull's computer at once, System 7's five ticks later and the galaxy's five
/// more. The picture stands at its old tick until the three have spoken again. RED on the text before: at the hull's sixth
/// level the picture went on, and the planet and both star systems moved by words from before the pause.
#[test]
fn g_still_a_pause_in_which_the_clock_stands_is_one_too() {
    let mut flight = Flight::in_near();
    let shown = |flight: &Flight| flight.sessions.by_session[&flight.session].shadow.last_t;
    for pass in 0..=window_tuning(&config()).hold_ttl_ticks {
        assert_eq!(flight.sees(), (HULL, vec![]), "pass {pass}");
    }
    for at in 106..116 {
        flight.level(1, at, None, Vec::new());
        if at >= 111 {
            flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
        }
        assert_eq!(flight.sees(), (HULL, vec![]), "tick {at}");
        assert_eq!(shown(&flight), Some(UniverseTick(105)), "tick {at}");
    }
    flight.level(1, 116, None, Vec::new());
    flight.level(2, 116, Some(HULL), vec![hull(116), planet(116)]);
    flight.level(3, 116, Some(NEAR), Vec::new());
    assert_eq!(flight.sees(), (HULL, vec![]));
    assert_eq!(shown(&flight), Some(UniverseTick(116)));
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
    // (Its windows stay open since F8-16a, and what they hear is told to nobody. Here they close, which is the harder case.)
    for at in 106..110 {
        flight.level(1, at, None, Vec::new());
        flight.level(2, at, Some(HULL), vec![hull(at), planet(at)]);
        flight.level(3, at, Some(NEAR), Vec::new());
        let words = said(&mut flight.sessions, &mut flight.stats, at).0;
        assert_eq!(words, [], "a paused player is told nothing");
    }
    for id in 1..=3 {
        closes_whole(&mut flight.sessions.windows, WindowId(id));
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

/// ★ G-OPENING, A COMPUTER THAT NEVER ENDS AN OPENING (F8-15e part (h)): the wait has an end, one hold after the
/// first level. PREDICTED: PASSES on the text of e18 too. (★ RESTATED by F8-17b, rule (n): the galaxy said long ago to everybody who stands still in it, so the two star
/// systems are in the picture. No list came for the player, so what is in System 7 is not.)
#[test]
fn g_opening_a_player_waits_one_hold_at_most_for_the_last_word() {
    let mut flight = Flight::on_foot();
    flight.opens(3, GALAXY_NODE, WindowScope::Occupants, GALAXY);
    flight.stands(GALAXY_NODE, GALAXY_SPACE, &[GALAXY]);
    let hold = window_tuning(&config()).hold_ttl_ticks;
    // (The player is there from the first tick on, and System 7 goes on to say what moves in it, F8-16a.)
    arrives(&mut flight.sessions, flight.session, GALAXY, 106);
    for at in 106..=106 + hold {
        flight.level(1, at, None, vec![hull(at), planet(at)]);
        flight.level(2, at, Some(NEAR), Vec::new());
        flight.level(3, at, None, Vec::new());
        let (origin, lacks) = flight.sees();
        if at < 106 + hold {
            assert_eq!((origin, lacks), (NEAR, vec![]), "tick {at}");
        } else {
            assert_eq!((origin, lacks), (GALAXY, vec![THIRD]));
        }
    }
}

/// ★ G-EYE, A TURN IS NO WAY (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3c; FOUND by the story whose hulls turn):
/// a hull stands over a planet, 6 400 km from its middle, and puts its nose down by 50° a second. The eye of its pilot
/// stands still over the ground, so the gateway asks for no ground ahead of it. It is read where the hull stands beside the
/// planet in System 7, and where the planet holds the hull and turns itself; and then with a hull that flies at 8 km/s.
/// Another planet's ground is asked for by the hull's way too: that planet is 70 million km off, and a 64-bit number keeps
/// a turn there to 8 µm/s, so the gate allows 20. PREDICTED on the text before: FAILS (5 585 km/s over the ground).
///
/// **Example.** A pilot over the home planet looks for a place to land, and puts the nose of the hull down. The ground
/// under the hull comes, and the planet's computer is not asked for the ground of another continent at each half second.
#[test]
fn g_eye_a_turn_of_the_hull_is_no_way_over_the_ground() {
    use super::super::artifact::{session_motion, session_view};
    use vd_core::glam::DQuat;
    let turn = DVec3::Y * 50.0_f64.to_radians();
    let (hull_faces, planet_faces) = (DQuat::from_rotation_y(1.0), DQuat::from_rotation_z(0.4));
    let (over_m, planet_m) = (DVec3::new(0.0, 0.0, 6.4e6), DVec3::new(4.0e10, 1.0e9, 0.0));
    let (planet_goes, day) = (DVec3::new(0.0, 3.0e4, 0.0), DVec3::Z * 2.0e-4);
    let row = |realm, frame, round, (at_m, vel, orient): (DVec3, DVec3, DQuat)| RealmSnap {
        realm,
        frame,
        pose: StampedPose {
            vel,
            orient,
            ..StampedPose::at_rest(round, at_m, UniverseTick(100))
        },
    };
    let hop = |child, (at_m, velocity, orientation): (DVec3, DVec3, DQuat), angular_velocity| {
        let placement = FramePlacement {
            orientation,
            angular_velocity,
            ..FramePlacement::moving(at_m, velocity)
        };
        Some(Box::new(HopRow { child, placement }))
    };
    let ground = FrameRef::PlanetCentered { planet_seed: 3 };
    let (other, other_ground) = (
        RealmId::Planet(4),
        FrameRef::PlanetCentered { planet_seed: 4 },
    );
    let other_at = (
        DVec3::new(-3.0e10, 0.0, 0.0),
        DVec3::new(0.0, 0.0, 2.0e4),
        DQuat::IDENTITY,
    );
    let close = |read: DVec3, wanted: DVec3, within: f64| {
        assert!(read.distance(wanted) <= within, "{read:?} and {wanted:?}");
    };
    for flies in [DVec3::ZERO, DVec3::new(8.0e3, 0.0, 0.0)] {
        // Beside the planet: both stand in System 7.
        let mut flight = Flight::of_nobody();
        flight.opens(1, DEST, WindowScope::Occupants, HULL);
        flight.opens(2, SHARD, WindowScope::Child(HULL), NEAR);
        flight.stands(DEST, HULL_SPACE, &[NEAR, HULL]);
        let hull_at = (planet_m + over_m, planet_goes + flies, hull_faces);
        let planet_at = (planet_m, planet_goes, planet_faces);
        let rows = vec![
            row(HULL, HULL_SPACE, SYS7, hull_at),
            row(THIRD, ground, SYS7, planet_at),
            row(other, other_ground, SYS7, other_at),
        ];
        flight.still(1, 100, Vec::new());
        flight.still(2, 100, Vec::new());
        flight.hears(
            1,
            WindowRow::part(UniverseTick(100), None, Vec::new(), 0, 1),
        );
        flight.hears(
            2,
            WindowRow::part(UniverseTick(100), hop(HULL, hull_at, turn), rows, 0, 1),
        );
        flight.sees();
        let session = &flight.sessions.by_session[&flight.session];
        let own = planet_faces.inverse();
        close(session_motion(session, THIRD), own * flies, 1.0e-6);
        let view = session_view(session, THIRD).expect("the planet is drawn");
        close(
            DVec3::from_array(view.dir) * view.radial_m,
            own * over_m,
            1.0e-2,
        );
        close(
            session_motion(session, other),
            planet_goes + flies - other_at.1,
            2.0e-5,
        );
        // Over the ground of the planet's own realm, which turns by its day.
        let mut flight = Flight::of_nobody();
        flight.opens(1, DEST, WindowScope::Occupants, HULL);
        flight.opens(2, SHARD, WindowScope::Child(HULL), THIRD);
        flight.opens(3, GALAXY_NODE, WindowScope::Child(THIRD), NEAR);
        flight.stands(DEST, HULL_SPACE, &[NEAR, THIRD, HULL]);
        let hull_at = (over_m, flies, hull_faces);
        let rows = vec![
            row(THIRD, ground, SYS7, planet_at),
            row(other, other_ground, SYS7, other_at),
        ];
        for id in 1..=3 {
            flight.still(id, 100, Vec::new());
        }
        flight.hears(
            1,
            WindowRow::part(UniverseTick(100), None, Vec::new(), 0, 1),
        );
        let hulls = vec![row(HULL, HULL_SPACE, ground, hull_at)];
        flight.hears(
            2,
            WindowRow::part(UniverseTick(100), hop(HULL, hull_at, turn), hulls, 0, 1),
        );
        flight.hears(
            3,
            WindowRow::part(UniverseTick(100), hop(THIRD, planet_at, day), rows, 0, 1),
        );
        flight.sees();
        let session = &flight.sessions.by_session[&flight.session];
        close(session_motion(session, THIRD), flies, 1.0e-6);
        let view = session_view(session, THIRD).expect("the planet is drawn");
        close(DVec3::from_array(view.dir) * view.radial_m, over_m, 1.0e-2);
        let goes = planet_goes + planet_faces * flies + day.cross(planet_faces * over_m);
        close(session_motion(session, other), goes - other_at.1, 2.0e-5);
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
        opens_whole(&mut sessions.windows, id, window);
        let level = WindowRow::part(UniverseTick(100), hop, rows, 0, 1);
        hears_whole(from, id, level, &cfg, &mut sessions, &mut stats);
    }
    let levels = pass(&mut sessions, &mut stats, 1);
    let realms: Vec<RealmId> = levels[0].2.iter().map(|row| row.realm).collect();
    assert_eq!(realms, [NEAR, GALAXY]);
    assert_eq!(stats.window_cross_tier_refused, 1);
}
