//! ★ THE GROUND SERVED BY PLACES (F8-15d, ruling PH83; the step 1 plan's §3.122): the gateway's half, tick by tick over
//! a small planet, with no network between the parts.
//!
//! The planet's computer is [`GroundComputer`], a small model of a planet's shard: it answers by that shard's rules,
//! with a memory of its own. (The two real halves run together in vd-tests, `ground_arrives_e2e.rs`.) Each player
//! stands where the test puts it, and its client keeps every message that came. So a tile that never came is a hole in
//! the ground, and a message that came twice is time of a slow line lost.
//!
//! **Example.** A pilot flies away over the horizon and comes back eleven ticks later. The gateway still has the ground
//! of the old place, the planet's computer still counts it as sent, and the client still has it: nothing goes, nothing
//! lacks.

use super::ground::{GroundComputer, ground_part, levels_of, plants_part, reads, rows_part};
use super::story::GROUND_R_M;
use super::*;
use crate::gateway::artifact::{
    GatewayArtifact, Statement, ask_for_artifacts, cache_artifact_part, drawn_artifacts,
    session_view, session_views,
};
use crate::gateway::ground::{
    OPEN_STEPS, PLACE_KEPT_HOLDS, SEND_STEPS, STEPS_PER_GO, STEPS_PER_TICK, SessionGround,
    TILES_REMEMBERED, forget_for_session, serve_grounds,
};
use crate::gateway::routing::push_to_shard;
use crate::gateway::window_lane::holders_turn;
use vd_core::ground_place::GroundTile;
use vd_sim::io::{Bytes, Durability, LifeDraw, waiting_weight};
use vd_sim::runtime::{BULK_AHEAD_BYTES, OutboundStagingCap, bulk_weight};
use vd_terrain::fine::place::{PlaceName, PlaceRules};
use vd_wire::channels::BulkMsg;
use vd_wire::session_flow::{ArtifactView, CopyStatement};

/// The planet, and the solved ground that it states.
const PLANET: RealmId = RealmId::Planet(7);
const DIGEST: [u64; 2] = [3, 1];
/// Its radius, metres: 32 nodes along a face, so 96 tiles of the 128 m level and 6 144 of the 16 m level.
const RADIUS_M: f64 = 32.0 * 8_192.0 * 2.0 / std::f64::consts::PI;
/// Its nodes along a face, each one a 16 m tile.
const NODES: u32 = 32;
/// The planet's computer, and the one that takes the planet over.
const HOLDER: NodeId = NodeId(1_000);
const OTHER_HOLDER: NodeId = NodeId(1_001);
/// A beat and a hold of the gateway, in ticks.
const BEAT: u64 = 5;
const HOLD: u64 = 2 * BEAT + 1;
/// How many records the planet's computer sends in one tick.
const PACE: usize = 400;
/// Two places of the planet that name no fine tile together: one near the middle of a cube's face, and one beside a
/// corner of the cube on the other side.
const HERE: DVec3 = DVec3::new(0.3, 0.2, 1.0);
const THERE: DVec3 = DVec3::new(-1.0, 0.97, -0.96);

/// The point `above_m` metres over the planet's radius in the direction `dir`.
fn over(dir: DVec3, above_m: f64) -> DVec3 {
    dir.normalize() * (RADIUS_M + above_m)
}

/// The client of player `k`, and the player of a client.
fn client_of(k: u64) -> NodeId {
    NodeId(100_000 + k)
}

fn player_of(client: NodeId) -> Option<u64> {
    client.0.checked_sub(client_of(0).0)
}

/// One player's client.
struct Client {
    /// Every message of the ground that came, in order.
    came: Vec<Bytes>,
    /// How many bytes its line carries a tick, and how many wait for it.
    carries: usize,
    waits: usize,
}

/// What is on its way from one computer to another, in the order that it was sent, each with the tick that it is due
/// at.
struct Way<T>(Vec<(u64, NodeId, T)>);

impl<T> Way<T> {
    /// One more, due at `due`, and never before what was sent earlier.
    fn sends(&mut self, due: u64, node: NodeId, what: T) {
        let last = self.0.last().map_or(0, |(last, ..)| *last);
        self.0.push((due.max(last), node, what));
    }

    /// What is due by the tick `at`.
    fn due(&mut self, at: u64) -> Vec<(NodeId, T)> {
        let later = self.0.partition_point(|(due, ..)| *due <= at);
        let due = self.0.drain(..later);
        due.map(|(_, node, what)| (node, what)).collect()
    }
}

/// ★ THE GATEWAY, A PLANET WITH A SOLVED GROUND, ITS COMPUTER AND THE PLAYERS, tick by tick.
struct Field {
    at: u64,
    config: GatewayConfig,
    sessions: GatewaySessions,
    stats: GatewayStats,
    outbox: OutboundBox,
    /// What each client that draws the planet was told of its ground.
    told: Ground,
    computers: BTreeMap<NodeId, GroundComputer>,
    /// The beat of the planet's computers, in ticks.
    beat: u64,
    /// The planet's computer stands still until this tick: it hears nothing and says nothing.
    still: u64,
    /// Whether the cable toward the planet's computer is cut, so that the gateway's words for it wait at the gateway.
    /// Past what the staging holds the oldest of the passing ones go, as the node of a gateway does it
    /// (`vd_node::app::shed_over_cap`).
    cut: bool,
    /// How many bytes the staging holds for one computer.
    staging: usize,
    /// How many ticks a word and a part take, and how many parts the computer says in one tick.
    way: u64,
    pace: usize,
    /// Whether the pyramid's parts are lost on their way to the gateway.
    loses_pyramid: bool,
    words: Way<GatewayToShard>,
    parts: Way<BulkMsg>,
    clients: BTreeMap<u64, Client>,
}

/// The look of the small planet with the gravity `gravity_mm_s2`: another gravity is another body.
fn small_look(gravity_mm_s2: u32) -> Vec<u8> {
    let charter = vd_core::look::charter_of_bag(&planet_charter_bag());
    let charter = charter.expect("a charter's bag").expect("a charter");
    let charter = vd_core::look::charter_bag(&vd_core::look::BodyCharter {
        gravity_mm_s2,
        bulk_density_kgm3: 3_344,
        ..charter
    });
    crate::look::composed_bag(&planet_look_bag(7, RADIUS_M, DIGEST), Some(&charter))
}

/// What the words weigh together that wait at the gateway.
fn weighs(outbox: &OutboundBox) -> usize {
    let words = outbox.0.iter().filter(|frame| frame.1 != MsgClass::Bulk);
    words
        .map(|(_, _, bytes, _)| waiting_weight(bytes.len()))
        .sum()
}

impl Field {
    /// The planet with its computer, and nobody yet.
    fn new() -> Field {
        Field::beside(BEAT)
    }

    /// The planet with a computer whose own beat is `beat` ticks, and nobody yet.
    fn beside(beat: u64) -> Field {
        let bag = small_look(330);
        let mut sessions = GatewaySessions::default();
        sessions.realm_heads.is_given(PLANET, HOLDER);
        let computer = GroundComputer::new(PLANET, DIGEST, &bag, beat);
        Field {
            at: 0,
            config: GatewayConfig {
                session_recheck_interval: BEAT,
                ..config()
            },
            told: Ground {
                realm: PLANET,
                digest: DIGEST,
                look: sessions.looks.share(PLANET, &bag),
            },
            sessions,
            stats: GatewayStats::default(),
            outbox: OutboundBox::default(),
            computers: BTreeMap::from([(HOLDER, computer)]),
            beat,
            still: 0,
            cut: false,
            staging: OutboundStagingCap::default().bytes,
            way: 1,
            pace: PACE,
            loses_pyramid: false,
            words: Way(Vec::new()),
            parts: Way(Vec::new()),
            clients: BTreeMap::new(),
        }
    }

    /// The planet with one player who stands still at [`HERE`], for `ticks` ticks.
    fn with_one_player(ticks: u64) -> Field {
        let mut field = Field::new();
        field.puts(0, over(HERE, 2.0), DVec3::ZERO);
        field.runs(ticks);
        field
    }

    /// Player `k` stands at `at_m`, metres from the planet's centre, and moves at `vel`. A player that comes new draws
    /// the planet from now on, over a line that carries everything at once.
    fn puts(&mut self, k: u64, at_m: DVec3, vel: DVec3) {
        let told = &self.told;
        let session = self.sessions.by_session.entry(SessionId(k.into()));
        let session = session.or_insert_with(|| {
            let mut session = session_drawing(PLANET, &[]);
            session.client = client_of(k);
            session.scene = SentScene::naming(vec![told.clone()]);
            session
        });
        session.eye.at = Some((PLANET, at_m.to_array()));
        session.eye.vel = vel.to_array();
        self.clients.entry(k).or_insert_with(|| Client {
            came: Vec::new(),
            carries: usize::MAX,
            waits: 0,
        });
    }

    /// Player `k` draws the planet from now on, by the look that the field states, or draws it no more: then the client
    /// lets go of all that it has of it.
    fn draws(&mut self, k: u64, draws: bool) {
        let session = self.sessions.by_session.get_mut(&SessionId(k.into()));
        let session = session.expect("a player");
        let told = draws.then(|| self.told.clone());
        session.scene = SentScene::naming(told.into_iter().collect());
        if !draws {
            forget_for_session(session, PLANET);
            self.clients.get_mut(&k).expect("a player").came.clear();
        }
    }

    /// `waits` bytes wait for player `k`, whose line carries `carries` bytes a tick from now on.
    fn line(&mut self, k: u64, waits: usize, carries: usize) {
        let client = self.clients.get_mut(&k).expect("a player");
        (client.waits, client.carries) = (waits, carries);
        self.outbox.2.insert(client_of(k), waits);
    }

    /// Another computer holds the planet from now on; the one before is dead.
    fn takes_over(&mut self, holder: NodeId) {
        let computer = GroundComputer::new(PLANET, DIGEST, self.told.look.bag(), self.beat);
        self.computers = BTreeMap::from([(holder, computer)]);
    }

    /// The planet's computer comes back with the ground `digest`, and each player's client is told so.
    fn solved_as(&mut self, digest: [u64; 2]) {
        self.told.digest = digest;
        let computer = GroundComputer::new(PLANET, digest, self.told.look.bag(), self.beat);
        self.computers = BTreeMap::from([(HOLDER, computer)]);
        for session in self.sessions.by_session.values_mut() {
            session.scene = SentScene::naming(vec![self.told.clone()]);
        }
    }

    /// Another computer holds the planet from now on, and the directory names it at once.
    fn moves_to(&mut self, holder: NodeId) {
        self.takes_over(holder);
        self.sessions.realm_heads.is_given(PLANET, holder);
    }

    /// Player `k`'s client lets go of all that came to it.
    fn lets_go(&mut self, k: u64) {
        self.clients.get_mut(&k).expect("a player").came.clear();
    }

    /// The oldest `count` of the words that are on their way are lost.
    fn loses(&mut self, count: usize) {
        let on_the_way = self.words.0.len();
        self.words.0.drain(..count.min(on_the_way));
    }

    /// A part lands at the gateway now, as the planet's computer says it.
    fn lands(&mut self, part: &BulkMsg) {
        self.lands_from(HOLDER, part);
    }

    /// A part lands at the gateway now, as the computer `node` says it.
    fn lands_from(&mut self, node: NodeId, part: &BulkMsg) {
        let bytes = postcard::to_allocvec(part).expect("a part encodes");
        let (sessions, stats) = (&mut self.sessions, &mut self.stats);
        cache_artifact_part(node, PLANET, bytes, TickId(self.at), sessions, stats);
    }

    /// One tick: what is due lands; the gateway asks and serves; the lines carry; the computers hear and answer. Gives
    /// the words that the gateway said.
    fn tick(&mut self) -> Vec<GatewayToShard> {
        self.at += 1;
        let at = self.at;
        let (sessions, stats, outbox) = (&mut self.sessions, &mut self.stats, &mut self.outbox);
        for (from, part) in self.parts.due(at) {
            if self.loses_pyramid & matches!(part, BulkMsg::ArtifactPyramid { .. }) {
                continue;
            }
            let bytes = postcard::to_allocvec(&part).expect("a part encodes");
            cache_artifact_part(from, PLANET, bytes, TickId(at), sessions, stats);
        }
        let clock = ClockSample {
            local_tick: TickId(at),
            universe_tick: UniverseTick(100),
            epoch: EpochId(1),
            synced: true,
            ..ClockSample::default()
        };
        if at.is_multiple_of(BEAT) {
            let drawn = drawn_artifacts(sessions);
            ask_for_artifacts(&self.config, &clock, &drawn, sessions, stats, outbox);
        }
        serve_grounds(&self.config, &clock, sessions, stats, outbox);
        let mut over = weighs(outbox).saturating_sub(self.staging);
        outbox.0.retain(|(_, class, bytes, durability)| {
            let passes = (*class != MsgClass::Bulk) & (*durability == Durability::Passing);
            let goes = (over > 0) & passes;
            over = over.saturating_sub(waiting_weight(bytes.len()) * usize::from(goes));
            !goes
        });
        let mut said = Vec::new();
        for (to, class, bytes, durability) in std::mem::take(&mut outbox.0) {
            if class == MsgClass::Bulk {
                let client = player_of(to).and_then(|k| self.clients.get_mut(&k));
                let client = client.expect("a player's client");
                client.waits += bulk_weight(bytes.len());
                client.came.push(bytes);
            } else if self.cut {
                outbox.0.push((to, class, bytes, durability));
            } else {
                let word: GatewayToShard = postcard::from_bytes(&bytes).expect("a word");
                self.words.sends(at + self.way, to, word.clone());
                said.push(word);
            }
        }
        // Each client says that it holds the realm's head and pyramid, once all of it came.
        let copy = sessions.artifacts.get(&PLANET);
        if let Some((digest, whole)) =
            copy.and_then(|copy| Some((copy.digest, copy.newest.as_ref()?)))
        {
            for session in sessions.by_session.values_mut() {
                let client = player_of(session.client).and_then(|k| self.clients.get(&k));
                let came = &client.expect("a player's client").came;
                let ground = session.ground.get_mut(&PLANET);
                let ground = ground.filter(|ground| ground.held != Some(digest));
                if let Some(ground) = ground
                    && whole.stream.iter().all(|part| came.contains(part))
                {
                    ground.holds(digest);
                }
            }
        }
        for client in self.clients.values_mut() {
            // (The longest record of these tests has three parts.)
            let most = BULK_AHEAD_BYTES + 3 * bulk_weight(1);
            assert!(client.waits <= most, "{} bytes wait", client.waits);
            client.waits = client.waits.saturating_sub(client.carries);
        }
        let clients = &self.clients;
        outbox.count_bulk(&|to| {
            let client = player_of(to).and_then(|k| clients.get(&k));
            client.map_or(0, |client| client.waits)
        });
        if at < self.still {
            return said;
        }
        for (to, word) in self.words.due(at) {
            // (A dead computer hears nothing.)
            if let Some(computer) = self.computers.get_mut(&to) {
                computer.hears(at, &word);
            }
        }
        for (node, computer) in &mut self.computers {
            for part in computer.says(at, self.pace) {
                self.parts.sends(at + self.way, *node, part);
            }
        }
        said
    }

    /// `ticks` ticks, and every word that the gateway said in them.
    fn runs(&mut self, ticks: u64) -> Vec<GatewayToShard> {
        (0..ticks).flat_map(|_| self.tick()).collect()
    }

    /// The gateway's copy of the planet's ground.
    fn copy(&self) -> &GatewayArtifact {
        &self.sessions.artifacts[&PLANET]
    }

    /// The newest whole statement of the planet's ground, as the gateway has it.
    fn newest(&self) -> &Statement {
        self.copy().newest.as_ref().expect("a whole statement")
    }

    fn computer(&self) -> &GroundComputer {
        self.computers.values().next().expect("a computer")
    }

    /// How the places of the planet are named.
    fn rules(&self) -> &PlaceRules {
        &self.computer().rules
    }

    fn session(&mut self, k: u64) -> &mut Session {
        let session = self.sessions.by_session.get_mut(&SessionId(k.into()));
        session.expect("a player")
    }

    /// The record of what the gateway sent to player `k`.
    fn record(&mut self, k: u64) -> &mut SessionGround {
        let ground = self.session(k).ground.get_mut(&PLANET);
        ground.expect("a served ground")
    }

    /// Player `k`'s own view.
    fn view(&self, k: u64) -> ArtifactView {
        let session = &self.sessions.by_session[&SessionId(k.into())];
        session_view(session, PLANET).expect("a player with a view")
    }

    /// The places that a view reads: the artifact's own tiles', the fine ground's, and the plants'.
    fn places(&self, view: &ArtifactView) -> [Vec<PlaceName>; 3] {
        let (rules, dir, radial_m) = (self.rules(), view.dir, view.radial_m);
        let fine = rules.fine(dir, radial_m, None);
        let plants = rules.plants(dir, radial_m, &fine);
        let base = rules.base(dir, radial_m, None).into_iter().collect();
        [base, fine, plants]
    }

    /// The fine tile that the first view of the places `HERE` reads first, at the 128 m level (1) or the 16 m level
    /// (2).
    fn nearest(&self, level: u8) -> GroundTile {
        let at = over(HERE, 2.0);
        let view = ArtifactView {
            dir: (at / at.length()).to_array(),
            radial_m: at.length(),
        };
        let [_, fine, _] = self.places(&view);
        let name = fine.into_iter().find(|name| name.level == level);
        let name = name.expect("a place of the level");
        let (face, tx, ty) = self.rules().tiles(name)[0];
        (level, face, tx, ty)
    }

    /// ★ WHAT PLAYER `k` LACKS where it stands: how many records of the fine ground, by the exact call of its own eye;
    /// how many of the artifact's own tiles; and the plants of how many tiles, by the exact measure of the standing
    /// trees.
    fn lacks(&self, k: u64) -> [usize; 3] {
        let (view, body) = (self.view(k), &self.computer().body);
        let came: BTreeSet<&Bytes> = self.clients[&k].came.iter().collect();
        let lack = |parts: Vec<BulkMsg>| {
            let parts = parts.iter().map(ground_message);
            parts.filter(|part| !came.contains(part)).count()
        };
        let ground = reads(body, &view);
        assert!(!ground.is_empty(), "the view reads nothing");
        let levels = ground.iter().flat_map(|&(tile, need)| {
            let levels = need..levels_of(tile.0);
            levels.map(move |level| ground_part(PLANET, tile, level))
        });
        let [base, ..] = self.places(&view);
        let rows = self.rules().tiles(base[0]).into_iter();
        let rows = rows.map(|(face, tx, ty)| rows_part(PLANET, (0, face, tx, ty)));
        let whole = ground
            .iter()
            .filter(|(tile, need)| (tile.0 == 2) & (*need == 0));
        let whole: BTreeSet<GroundTile> = whole.map(|(tile, _)| *tile).collect();
        let nodes = |face: u8| (0..NODES * NODES).map(move |n| (face, n % NODES, n / NODES));
        let eye = [(view.dir, view.radial_m)];
        let trees = (0..6).flat_map(nodes).filter(|&(face, tx, ty)| {
            let is_near =
                vd_terrain::artifact::trees_within_of_head(body, (0, 0, 0), (face, tx, ty), &eye);
            is_near | whole.contains(&(2, face, tx, ty))
        });
        let trees = trees.map(|(face, tx, ty)| plants_part(PLANET, (2, face, tx, ty)));
        [levels.collect(), rows.collect(), trees.collect()].map(lack)
    }

    /// How many messages came to player `k` more than once.
    fn twice(&self, k: u64) -> usize {
        let came = &self.clients[&k].came;
        came.len() - came.iter().collect::<BTreeSet<_>>().len()
    }

    /// The messages that came to player `k`.
    fn came(&self, k: u64) -> &[Bytes] {
        &self.clients[&k].came
    }
}

/// The views that words state, `None` for a want of the head.
fn stated(words: &[GatewayToShard]) -> Vec<Option<ArtifactView>> {
    let views = words.iter().map(|word| {
        let GatewayToShard::ArtifactWant { view, .. } = word else {
            panic!("another word: {word:?}")
        };
        *view
    });
    views.collect()
}

/// What each of these words states of the gateway's own copy: `None` for a player's view and for a want of the head.
fn statements(views: &[Option<ArtifactView>]) -> Vec<Option<CopyStatement>> {
    let stated = |view: &Option<ArtifactView>| view.and_then(|view| view.statement());
    views.iter().map(stated).collect()
}

/// Whether each of these words is the gateway's statement of its own copy.
fn are_statements(views: &[Option<ArtifactView>]) -> Vec<bool> {
    statements(views).iter().map(Option::is_some).collect()
}

/// ★ THE ORDER OF A PLAYER'S GROUND (rulings B86 item 3, B87, B88 and B386 to B393): the realm's head; the artifact's
/// own tiles; the pyramid; then place by place the nearest fine tile first, each one from its coarsest level to the one
/// that the place reads; then the plants, the standing trees' tiles first. The gateway has the whole ground when the
/// player comes.
#[test]
fn a_view_gets_the_nearest_tile_first_each_one_from_its_coarsest_level() {
    let mut field = Field::with_one_player(60);
    assert_eq!(field.lacks(0), [0; 3]);
    field.puts(1, over(HERE, 2.0), DVec3::ZERO);
    field.runs(20);
    let view = field.view(1);
    let [base, fine, plants] = field.places(&view);
    let stream = &field.newest().stream;
    let mut expected = vec![stream[0].clone()];
    for (face, tx, ty) in field.rules().tiles(base[0]) {
        expected.push(ground_message(&rows_part(PLANET, (0, face, tx, ty))));
    }
    expected.extend(stream[1..].iter().cloned());
    let mut held: BTreeMap<GroundTile, u8> = BTreeMap::new();
    for name in &fine {
        for (face, tx, ty) in field.rules().tiles(*name) {
            let tile = (name.level, face, tx, ty);
            let held = held.entry(tile).or_insert_with(|| levels_of(name.level));
            while *held > name.need {
                *held -= 1;
                expected.push(ground_message(&ground_part(PLANET, tile, *held)));
            }
        }
    }
    let mut trees = BTreeSet::new();
    for name in plants {
        for (face, tx, ty) in field.rules().tiles(name) {
            let is_new = trees.insert((face, tx, ty));
            let part = plants_part(PLANET, (2, face, tx, ty));
            expected.extend(is_new.then(|| ground_message(&part)));
        }
    }
    let came = field.came(1);
    let other = came.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!((came.len(), other), (expected.len(), None));
    assert!(expected.len() > 500, "{} messages", expected.len());
}

/// ★ A LEVEL THAT IS NOT HERE HOLDS EVERY FINER ONE OF ITS TILE BACK, and its landing brings them all: a client builds
/// a finer level on the coarser one.
#[test]
fn a_level_that_is_not_here_holds_the_finer_ones_of_its_tile_back() {
    let mut field = Field::new();
    // The computer says the head and the pyramid alone.
    field.pace = 0;
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(20);
    let tile = field.nearest(1);
    assert_eq!(levels_of(1), 6);
    let record = |level: u8| ground_message(&ground_part(PLANET, tile, level));
    let before = field.came(0).len();
    for level in [1, 4, 0, 5, 2] {
        field.lands(&ground_part(PLANET, tile, level));
    }
    field.runs(BEAT);
    assert_eq!(field.came(0)[before..], [5, 4].map(record));
    field.lands(&ground_part(PLANET, tile, 3));
    field.runs(BEAT);
    assert_eq!(field.came(0)[before..], [5, 4, 3, 2, 1, 0].map(record));
}

/// ★ WHAT A CLIENT HOLDS GOES NO SECOND TIME (rulings B81 Q3 and B86 item 7). A player logs in, and the client's disk
/// cache has the pyramid, one tile whole and one from its level 2 up: it says so once it has the realm's head. The rest
/// comes, and of these two tiles the levels 1 and 0 of the second alone.
#[test]
fn what_a_client_holds_goes_no_second_time() {
    let mut field = Field::with_one_player(60);
    let [_, fine, _] = field.places(&field.view(0));
    let near = field.rules().tiles(fine[0]);
    let tiles = [near[0], near[1]].map(|(face, tx, ty)| (1, face, tx, ty));
    // The line has room for one message: the head.
    field.puts(1, over(HERE, 2.0), DVec3::ZERO);
    field.line(1, BULK_AHEAD_BYTES - 1, 0);
    field.runs(BEAT);
    let stream = field.newest().stream.clone();
    assert_eq!(field.came(1), &stream[..1]);
    let record = field.record(1);
    record.holds(DIGEST);
    record.states(tiles[0], 0);
    record.states(tiles[1], 2);
    field.line(1, 0, usize::MAX);
    field.runs(20);
    let came: BTreeSet<&Bytes> = field.came(1).iter().collect();
    let came_of = |tile: GroundTile| -> Vec<u8> {
        let levels = (0..levels_of(tile.0)).filter(|level| {
            let record = ground_message(&ground_part(PLANET, tile, *level));
            came.contains(&record)
        });
        levels.collect()
    };
    assert_eq!(tiles.map(came_of), [vec![], vec![0, 1]]);
    assert_eq!(
        stream[1..]
            .iter()
            .filter(|part| came.contains(part))
            .count(),
        0
    );
    // What the client said it holds is all that did not come.
    let levels = usize::from(levels_of(1));
    assert_eq!(field.lacks(1), [levels + levels - 2, 0, 0]);
    assert_eq!(field.twice(1), 0);
}

/// ★ A RECORD THAT STARTS INSIDE THE ROOM GOES WHOLE, AND THE REST WAITS FOR THE LINE (F8-15a, §3.118 item 3 (n)). One
/// byte of room is left at the player's turn: the first record of the ground goes, all three parts of it, and nothing
/// more. The line stands still at the next turn: nothing goes, and the turn is counted. Then the line is free again.
#[test]
fn a_record_that_starts_inside_the_room_goes_whole_and_the_rest_waits() {
    let mut field = Field::new();
    field.pace = 0;
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(20);
    let tile = field.nearest(1);
    let coarsest = levels_of(1) - 1;
    let BulkMsg::FineTilePart { bytes: whole, .. } = ground_part(PLANET, tile, coarsest) else {
        panic!("a fine record")
    };
    let cut = |part: u32| BulkMsg::FineTilePart {
        realm: PLANET,
        level: tile.0,
        face: tile.1,
        tx: tile.2,
        ty: tile.3,
        part,
        parts: 3,
        bytes: if part == 0 {
            whole.clone()
        } else {
            vec![part as u8]
        },
    };
    for part in 0..3 {
        field.lands(&cut(part));
    }
    field.lands(&ground_part(PLANET, tile, coarsest - 1));
    let before = field.came(0).len();
    field.line(0, BULK_AHEAD_BYTES - 1, 0);
    let held = field.stats.artifact_serves_held;
    field.runs(BEAT);
    let parts = [0, 1, 2].map(|part| ground_message(&cut(part)));
    assert_eq!(field.came(0)[before..], parts);
    assert_eq!(field.stats.artifact_serves_held, held);
    field.runs(BEAT);
    assert_eq!(field.came(0)[before..], parts);
    assert_eq!(field.stats.artifact_serves_held, held + 1);
    field.line(0, 0, usize::MAX);
    field.runs(BEAT);
    let next = ground_message(&ground_part(PLANET, tile, coarsest - 1));
    assert_eq!(field.came(0)[before + 3..], [next]);
}

/// ★ TWO VIEWS OF ONE PLACE HAVE ONE READER. A pilot flies at 8 km/s, so the pilot's own view and the views ahead name
/// some places together. A second pilot comes to the same line, and the gateway has it all: it looks at each name of
/// each place once for the second pilot, and once more where a go of the pilot ended inside a name.
#[test]
fn two_views_of_one_place_have_one_reader() {
    let mut field = Field::new();
    let (at, along) = (over(HERE, 3_000.0), HERE.cross(DVec3::X).normalize());
    field.puts(0, at, along * 8_000.0);
    field.runs(100);
    let before = (field.stats.ground_names, field.stats.artifact_parts_served);
    field.puts(1, at, along * 8_000.0);
    field.runs(40);
    let lead = field.config.fine_lead;
    let session = &field.sessions.by_session[&SessionId(1)];
    let views = session_views(session, PLANET, lead, field.rules());
    let mut named = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let mut all = 0;
    for view in &views {
        for (named, places) in named.iter_mut().zip(field.places(view)) {
            all += places.len();
            named.extend(places);
        }
    }
    let places = named.iter().flatten();
    let tiles: usize = places.map(|name| field.rules().tiles(*name).len()).sum();
    assert!(views.len() > 1, "{} views", views.len());
    let distinct: usize = named.iter().map(BTreeSet::len).sum();
    assert!(distinct < all, "{distinct} places of {all}");
    let looks = field.stats.ground_names - before.0;
    let sent = (field.stats.artifact_parts_served - before.1) as usize;
    let goes = (tiles + SEND_STEPS * sent).div_ceil(STEPS_PER_GO);
    let once = tiles as u64..=(tiles + goes) as u64;
    assert!(
        once.contains(&looks),
        "{looks} looks at {tiles} names, {goes} goes"
    );
    assert_eq!((field.lacks(1), field.twice(1)), ([0; 3], 0));
}

/// ★ THE GROUND OF A LANDING COMES WHILE THE PILOT IS STILL FAR (rulings B386 to B393). A hull falls from 300 km
/// straight to one place, ten minutes away. Some beats later the pilot's client has the ground and the plants of that
/// place, as a viewer two kilometres over it reads them.
#[test]
fn the_ground_of_a_landing_comes_while_the_pilot_is_still_far() {
    let mut field = Field::new();
    let far = over(HERE, 300_000.0);
    field.puts(0, far, HERE.normalize() * -500.0);
    field.runs(100);
    let ground_m = field.rules().highest_m() - RADIUS_M;
    let there = over(HERE, ground_m + field.config.fine_lead.landing_view_m);
    field.puts(0, there, DVec3::ZERO);
    assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
}

/// ★ A LEVEL'S LANDING IS NEWS TO THE PLACES THAT READ IT ALONE. A far tile stands in the two coarsest places of a
/// player's view: one reads it at the mean level 5, the other at 5 and 4. Its six records land one by one, the coarsest
/// first. The gateway looks at the tile three times; the four finer records, which nobody here reads, cost no look.
#[test]
fn a_levels_landing_is_news_to_the_places_that_read_it_alone() {
    let mut field = Field::new();
    field.pace = 0;
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(20);
    let [_, fine, _] = field.places(&field.view(0));
    let far = fine.iter().filter(|name| name.level == 1);
    let mut read_at: BTreeMap<(u8, u32, u32), Vec<u8>> = BTreeMap::new();
    for name in far {
        for tile in field.rules().tiles(*name) {
            read_at.entry(tile).or_default().push(name.need);
        }
    }
    let far = read_at.iter().find(|(_, needs)| **needs == [4, 5]);
    let (face, tx, ty) = *far.expect("a far tile").0;
    let looked: Vec<u64> = (0..levels_of(1))
        .rev()
        .map(|level| {
            let before = field.stats.ground_names;
            field.lands(&ground_part(PLANET, (1, face, tx, ty), level));
            field.runs(BEAT);
            field.stats.ground_names - before
        })
        .collect();
    assert_eq!(looked, [2, 1, 0, 0, 0, 0]);
}

/// ★ A PLAYER ALONE WAITS FOR NOBODY. The gateway has the whole ground, and a player comes to it. One go takes
/// [`STEPS_PER_GO`] steps and the player's places hold more names, so its serve takes some goes; no other player waits,
/// so they follow each other in the tick of its turn, and the ground is whole then.
#[test]
fn a_player_alone_gets_its_ground_in_the_tick_of_its_turn() {
    let mut field = Field::with_one_player(60);
    field.puts(1, over(HERE, 2.0), DVec3::ZERO);
    let before = field.stats.ground_names;
    let waited = (1..=BEAT).find(|_| {
        field.tick();
        !field.came(1).is_empty()
    });
    assert!(waited.is_some(), "the player has a turn in each beat");
    let looked = field.stats.ground_names - before;
    assert!(looked > STEPS_PER_GO as u64, "{looked} names in one go");
    assert_eq!((field.lacks(1), field.twice(1)), ([0; 3], 0));
}

/// ★ A SESSION THAT STANDS STILL LEAVES THE QUEUE (the pause of F8-3, §3.92). Five hundred players log in at once, and
/// one of them still waits for a go when its session loses the directory's word. Nothing goes to it while it stands
/// still. Then its own head comes back, and it gets the rest of its ground.
#[test]
fn a_session_that_stands_still_leaves_the_queue() {
    const CROWD: u64 = 500;
    let mut field = Field::with_one_player(60);
    for k in 1..=CROWD {
        field.puts(k, over(HERE, 2.0), DVec3::ZERO);
    }
    field.runs(2);
    let waits = (1..=CROWD).rfind(|k| field.session(*k).ground_turn.is_some());
    let waits = waits.expect("a crowd waits");
    let SessionPhase::Active { entity } = field.session(waits).phase else {
        panic!("a player in the game")
    };
    field.session(waits).phase = SessionPhase::SelfFenced { entity };
    let has = field.came(waits).len();
    field.runs(60);
    assert_eq!(field.came(waits).len(), has);
    assert_eq!(field.session(waits).ground_turn, None);
    assert_ne!(field.lacks(waits), [0; 3]);
    field.session(waits).phase = SessionPhase::Active { entity };
    field.runs(20);
    for k in [1, waits, CROWD] {
        assert_eq!((field.lacks(k), field.twice(k)), ([0; 3], 0));
    }
}

/// ★ G-GROUND-PAUSE (F8-15e part (i), the second reader's finding; ruling PH83; the step 1 plan's §3.123; written before
/// its run): A PAUSE DROPS NO COPY OF A GROUND. The planet's only player stands still for some beats, because its session
/// lost the directory's word: once for less than a place is kept, and once for more. The gateway keeps its copy of the
/// ground and asks for none, and the player gets nothing twice. PREDICTED on the text before: FAILS (the first beat of
/// the pause dropped the copy, and the planet's computer sent it again).
///
/// **Example.** A thousand players of one gateway stand still for five seconds, on fifty planets. When they go on, no
/// planet's computer sends its ground a second time.
#[test]
fn g_ground_pause_a_pause_drops_no_copy_of_a_ground() {
    let mut field = Field::with_one_player(60);
    let SessionPhase::Active { entity } = field.session(0).phase else {
        panic!("a player in the game")
    };
    for beats in [3, 30] {
        assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
        field.session(0).phase = SessionPhase::SelfFenced { entity };
        let said = field.runs(beats * BEAT);
        let asks = stated(&said).iter().filter(|view| view.is_none()).count();
        assert_eq!((asks, field.stats.artifact_caches_evicted), (0, 0));
        field.session(0).phase = SessionPhase::Active { entity };
        field.runs(60);
    }
    assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
}

/// ★ G-GROUND-BEAT: A CROWD THAT STANDS STILL COSTS A FEW WORDS A BEAT. Fifty players stand round one place and have
/// their ground. Over two beats the gateway looks at no name and sends no message; it says one view for each player a
/// beat, and after the views of each tick it states its own copy once.
#[test]
fn g_ground_beat_a_crowd_that_stands_still_costs_a_few_words_a_beat() {
    const CROWD: u64 = 50;
    let mut field = Field::new();
    for k in 0..CROWD {
        let beside = DVec3::new(1.0e-5 * k as f64, 0.0, 0.0);
        field.puts(k, over(HERE + beside, 2.0), DVec3::ZERO);
    }
    field.runs(80);
    for k in [0, CROWD - 1] {
        assert_eq!((field.lacks(k), field.twice(k)), ([0; 3], 0));
    }
    let done = |field: &Field| {
        let stats = &field.stats;
        (stats.ground_names, stats.artifact_parts_served)
    };
    let before = done(&field);
    for _ in 0..2 * BEAT {
        // (A fifth of the crowd has its turn at each tick.)
        let mut turn = vec![false; (CROWD / BEAT) as usize];
        turn.push(true);
        assert_eq!(are_statements(&stated(&field.tick())), turn);
    }
    assert_eq!(done(&field), before);
}

/// ★ G-GROUND-WORDS (F8-15d, the second review's points A3 and A4; written before its run): EACH VIEW STANDS BETWEEN
/// TWO STATEMENTS OF THE GATEWAY'S OWN COPY, not more than a beat before it and in its own tick after it. A player
/// alone costs one of them a beat. Where the last one is older than a beat, another one goes before the view. They
/// state the tick, for how long the gateway keeps a ground, and which copy it speaks for.
///
/// Example: a pilot stands on the home planet. For two beats nobody knows where its eye is, because the pilot crosses
/// into a hull; then the pilot is back.
#[test]
fn g_ground_words_each_view_stands_between_two_statements() {
    let mut field = Field::new();
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    let first = stated(&field.runs(20));
    let wants = first.iter().take_while(|word| word.is_none()).count();
    let first = are_statements(&first[wants..]);
    assert_eq!(first[..5], [true, false, true, false, true]);
    field.runs(40);
    let words = |field: &mut Field| stated(&field.runs(BEAT));
    let kept = PLACE_KEPT_HOLDS * HOLD;
    let copy = field.copy().life;
    let at = |tick: u64| {
        let at = TickId(tick);
        Some(CopyStatement { at, kept, copy })
    };
    assert_eq!(statements(&words(&mut field)), [None, at(65)]);
    field.session(0).eye.at = None;
    assert_eq!([words(&mut field), words(&mut field)], [vec![], vec![]]);
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    let back = statements(&words(&mut field));
    assert_eq!(back, [at(80), None, at(80)]);
    assert_eq!(statements(&words(&mut field)), [None, at(85)]);
}

/// ★ A PLACE CLOSES SIX HOLDS AFTER THE LAST WORD THAT NAMED IT, and its tiles leave the memory with it, a beat later
/// at most. That is what the gateway states with that word, so nobody counts on more. A part of such a tile that comes
/// after that finds no reader: it is dropped and counted.
#[test]
fn a_place_closes_six_holds_after_its_last_word_and_its_tiles_leave() {
    // (The player's turn is at each fifth tick, so the last word that names the place is said at the tick 60. A 16 m
    // tile: on so small a planet the coarse places of every view reach all the 128 m tiles.)
    let mut field = Field::with_one_player(59);
    let last = statements(&stated(&field.tick()));
    let last = last.last().copied().flatten().expect("a statement");
    let kept = PLACE_KEPT_HOLDS * HOLD;
    assert_eq!((last.at, last.kept), (TickId(60), kept));
    let tile = field.nearest(2);
    let holds = |field: &Field| {
        let copy = field.copy();
        let has_plants = copy.plants_of(tile).next().is_some();
        (copy.ground_of(tile, 0).is_some(), has_plants)
    };
    field.puts(0, over(THERE, 2.0), DVec3::ZERO);
    field.runs(PLACE_KEPT_HOLDS * HOLD);
    assert_eq!(holds(&field), (true, true));
    field.runs(BEAT);
    assert_eq!(holds(&field), (false, false));
    assert_eq!(field.lacks(0), [0; 3]);
    let before = field.stats.artifact_parts_unread;
    field.lands(&ground_part(PLANET, tile, 0));
    field.lands(&plants_part(PLANET, tile));
    assert_eq!(field.stats.artifact_parts_unread - before, 2);
    assert_eq!(holds(&field), (false, false));
}

/// ★ A CROWD'S OLD PLACES CLOSE A SHARE AT EACH TICK. Six hundred players stand each at a place of its own, and come
/// together at one landing field. Six holds after that their old places close: no tick forgets more names than its
/// share and the names of one place, and in the end the landing field's places alone are open.
#[test]
fn a_crowds_old_places_close_a_share_at_each_tick() {
    const CROWD: u64 = 600;
    // (The planet's computer hears nothing more: this is about the gateway's own book.)
    let mut field = Field::with_one_player(20);
    field.still = u64::MAX;
    let mut dice = Dice(7);
    for k in 0..CROWD {
        field.puts(k, over(dice.dir(), 2.0), DVec3::ZERO);
    }
    field.runs(20);
    let names = |field: &Field| -> Vec<usize> {
        let open = field.copy().places.iter();
        open.map(|place| place.tiles.len()).collect()
    };
    let crowd = names(&field);
    let largest = crowd.iter().max().copied().expect("open places");
    let all: usize = crowd.iter().sum();
    for k in 0..CROWD {
        field.puts(k, over(HERE, 2.0), DVec3::ZERO);
    }
    let mut most = 0;
    for _ in 0..PLACE_KEPT_HOLDS * HOLD + 10 * BEAT {
        let before: usize = names(&field).iter().sum();
        field.tick();
        let after: usize = names(&field).iter().sum();
        most = most.max(before.saturating_sub(after));
    }
    // A beat looks at every open place once, so without a bound a tick would close a fifth of them.
    let share = crate::gateway::ground::FORGET_NAMES_PER_TICK;
    assert!(all / BEAT as usize > share + largest, "{all} names");
    assert!(
        (share / 2..=share + largest).contains(&most),
        "{most} in a tick"
    );
    let left = field.places(&field.view(0)).concat();
    let left: BTreeSet<PlaceName> = left.into_iter().collect();
    let left = left.iter().map(|name| field.rules().tiles(*name).len());
    let left: usize = left.sum();
    assert_eq!(names(&field).iter().sum::<usize>(), left);
}

/// ★ G-GROUND-COME-BACK: A PLAYER GOES AWAY AND COMES BACK, after a beat and after some holds up to ten, at each tick
/// of the beat, over a short line to the planet's computer and over a long one. The player lacks nothing in the end and
/// nothing came twice; and a player who comes there after that gets the whole ground.
///
/// The gateway states for how long it keeps a place, and the planet's computer counts on that and on the gateway's own
/// clock. Where the computer counted on more than the gateway keeps, the tiles of the place would never come again.
#[test]
fn g_ground_come_back_nothing_lacks_and_nothing_comes_twice() {
    let mut failed = Vec::new();
    for way in [1, 20] {
        for away in [
            BEAT,
            HOLD,
            3 * HOLD,
            4 * HOLD,
            5 * HOLD,
            6 * HOLD,
            7 * HOLD,
            10 * HOLD,
        ] {
            for phase in 0..BEAT {
                failed.extend(come_back(BEAT, way, away, phase));
            }
        }
    }
    assert!(failed.is_empty(), "[G-GROUND-COME-BACK] {failed:?}");
}

/// What two players lack in the end, and how much came twice.
type Ends = [([usize; 3], usize); 2];

/// A player goes away for `away` ticks and comes back, and another one follows a beat later, beside a planet's computer
/// whose beat is `beat` ticks, over a way of `way` ticks; `phase` moves it all inside the gateway's beat. Gives the
/// flight and its end where the end is not whole and once.
fn come_back(beat: u64, way: u64, away: u64, phase: u64) -> Option<([u64; 4], Ends)> {
    let mut field = Field::beside(beat);
    field.way = way;
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(100 + phase);
    assert_eq!(field.lacks(0), [0; 3]);
    field.puts(0, over(THERE, 2.0), DVec3::ZERO);
    field.runs(away);
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(BEAT + 2);
    field.puts(1, over(HERE, 2.0), DVec3::ZERO);
    field.runs(100);
    let ends = [0, 1].map(|k| (field.lacks(k), field.twice(k)));
    (ends != [([0; 3], 0); 2]).then_some(([beat, way, away, phase], ends))
}

/// ★ G-GROUND-BEATS: THE TWO COMPUTERS NEED NO COMMON BEAT. The planet's computer has a beat of its own, less than half
/// as long as the gateway's, twice as long or four times. A player goes away and comes back as in G-GROUND-COME-BACK:
/// the ground is whole in the end, and nothing came twice.
///
/// PREDICTED on the text before the cure: FAILS where the computer's beat is the longer one and the place was empty for
/// more than six of the gateway's holds, because the computer counts by its own beat.
#[test]
fn g_ground_beats_the_two_computers_need_no_common_beat() {
    let mut failed = Vec::new();
    for beat in [2, 2 * BEAT, 4 * BEAT] {
        for away in [HOLD, 5 * HOLD, 6 * HOLD, 7 * HOLD, 10 * HOLD] {
            for phase in [0, 3] {
                failed.extend(come_back(beat, 1, away, phase));
            }
        }
    }
    assert!(failed.is_empty(), "[G-GROUND-BEATS] {failed:?}");
}

/// ★ G-GROUND-ONE-COPY: A HEAD THAT COMES LATE OPENS NO COPY THAT NOBODY ASKED FOR. A word and a part take six ticks,
/// longer than a beat, so the gateway asks for the head three times before the first one is here, and three heads
/// come. Between them the player looks away from the planet for some ticks, so the gateway lets its copy go, and then
/// the player looks again. At each tick where that can happen no copy opens while nobody looks, and the player lacks
/// nothing in the end.
///
/// PREDICTED on the text before the cure: FAILS (the last head opens a copy after the gateway let the first one go; the
/// tiles behind it find no reader there, and the planet's computer never sends them again).
#[test]
fn g_ground_one_copy_a_late_head_opens_no_copy_that_nobody_asked_for() {
    let mut failed = Vec::new();
    for k in 0..BEAT {
        for stops in 19..=25 {
            for back in [2, 4, 6] {
                let mut field = Field::new();
                field.way = 6;
                field.puts(k, over(HERE, 2.0), DVec3::ZERO);
                field.runs(stops);
                field.draws(k, false);
                let (mut gone, mut opened) = (false, false);
                for _ in 0..back {
                    field.runs(1);
                    let is_here = field.sessions.artifacts.contains_key(&PLANET);
                    opened |= gone & is_here;
                    gone |= !is_here;
                }
                field.draws(k, true);
                field.runs(80);
                let end = (field.lacks(k), field.twice(k), opened);
                failed.extend((end != ([0; 3], 0, false)).then_some((k, stops, back, end)));
            }
        }
    }
    assert!(failed.is_empty(), "[G-GROUND-ONE-COPY] {failed:?}");
}

/// ★ A DEAD COMPUTER'S LATE HEAD TAKES NO COPY'S PLACE. Another computer took the planet over, and the gateway has the
/// ground from it. Then the head comes that the dead computer sent before its end: the copy stays, whether the
/// directory names the new computer in that tick or, for a moment, nobody.
///
/// PREDICTED on the text before the cure: FAILS (the late head opens a copy of its own in the place of the whole one).
#[test]
fn a_dead_computers_late_head_takes_no_copys_place() {
    let mut field = Field::with_one_player(60);
    let mut dead = GroundComputer::new(PLANET, DIGEST, field.told.look.bag(), BEAT);
    field.takes_over(OTHER_HOLDER);
    field.sessions.realm_heads.is_given(PLANET, OTHER_HOLDER);
    field.runs(60);
    let copy = |field: &Field| (field.copy().shard, field.copy().life);
    let before = copy(&field);
    assert_eq!(before.0, OTHER_HOLDER);
    let want = GatewayToShard::ArtifactWant {
        realm: PLANET,
        digest: DIGEST,
        view: None,
    };
    dead.hears(0, &want);
    let head = &dead.says(0, 0)[0];
    let stray = field.stats.artifact_parts_stray;
    field.lands(head);
    field.sessions.realm_heads.retain(|realm| realm != PLANET);
    field.lands(head);
    field.sessions.realm_heads.is_given(PLANET, OTHER_HOLDER);
    assert_eq!(copy(&field), before);
    assert_eq!(field.stats.artifact_parts_stray, stray + 2);
    field.runs(20);
    assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
}

/// ★ G-GROUND-FLIP (F8-15d, the second look's point A5; written before its run): A HEAD FROM A COMPUTER THAT THE
/// DIRECTORY NAMES NO MORE OPENS NO COPY. The directory names another computer for the planet, so the gateway asks that
/// one; then it names the first one again, before the answer comes. The answer comes: the good copy stays, and nothing
/// of the ground goes anywhere a second time.
///
/// PREDICTED on the text before the cure: FAILS (the head is at the digest that was asked for, from the computer that
/// was asked, so it takes the good copy's place).
#[test]
fn g_ground_flip_a_former_holders_head_takes_no_copys_place() {
    let mut field = Field::with_one_player(60);
    let copy = |field: &Field| (field.copy().shard, field.copy().life);
    let before = copy(&field);
    field.sessions.realm_heads.is_given(PLANET, OTHER_HOLDER);
    let asked = stated(&field.runs(BEAT));
    assert!(asked.contains(&None), "[G-GROUND-FLIP] nobody was asked");
    field.sessions.realm_heads.is_given(PLANET, HOLDER);
    let mut other = GroundComputer::new(PLANET, DIGEST, field.told.look.bag(), BEAT);
    let want = GatewayToShard::ArtifactWant {
        realm: PLANET,
        digest: DIGEST,
        view: None,
    };
    other.hears(0, &want);
    let stray = field.stats.artifact_parts_stray;
    for part in other.says(0, 0) {
        field.lands_from(OTHER_HOLDER, &part);
    }
    assert_eq!(copy(&field), before, "[G-GROUND-FLIP]");
    assert_eq!(field.stats.artifact_parts_stray, stray + 2);
    let asked = stated(&field.runs(4 * BEAT));
    assert!(!asked.contains(&None), "[G-GROUND-FLIP] asked again");
    assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
}

/// ★ G-GROUND-OTHER-WORLD (F8-15d, the second look's point A3; written before its run): WORDS ABOUT THE OLDER WORLD
/// HOLD NOTHING OF THE NEW ONE BACK. The planet's computer comes back with a ground that was solved again, so the
/// planet states another digest. The player's line is slow: it has room for the new head alone, and the client's words
/// about the older ground's tiles are still on their way. They name a tile and no world. The new ground comes whole.
///
/// PREDICTED on the text before the cure: FAILS (the words count for the new ground, and those tiles never come).
#[test]
fn g_ground_other_world_late_words_hold_nothing_of_the_new_one_back() {
    const AGAIN: [u64; 2] = [3, 2];
    let mut field = Field::with_one_player(60);
    let tiles = [1, 2].map(|level| field.nearest(level));
    field.solved_as(AGAIN);
    // (The client lets its older ground go at the new head.)
    field.lets_go(0);
    field.line(0, BULK_AHEAD_BYTES - 1, 0);
    field.runs(4 * BEAT);
    assert_eq!(field.came(0).len(), 1, "the head alone");
    let record = field.record(0);
    tiles.iter().for_each(|tile| record.states(*tile, 0));
    field.line(0, 0, usize::MAX);
    field.runs(60);
    let end = (field.lacks(0), field.twice(0));
    assert_eq!(end, ([0; 3], 0), "[G-GROUND-OTHER-WORLD]");
    // A word that comes behind the client's word about the new head counts.
    let record = field.record(0);
    let far = (1, 0, 9, 9);
    record.states(far, 3);
    assert_eq!(record.fine.get(&far), Some(&3));
}

/// ★ G-GROUND-BACK (F8-15d, the third reader's point 12; written before its run): A GROUND THAT IS STATED AGAIN BEHIND
/// ANOTHER ONE BEGINS AT ITS HEAD. At another ground's head a client lets go of everything that it has of the realm.
///
/// **Example.** The home planet's computer dies, and the one that takes the planet over has an older ground in its
/// store. A pilot's client gets that ground's head, and lets its own ground go. Some seconds later the first computer
/// is back with the first ground, and the pilot gets all of it.
///
/// 1. The other ground's head went, and nothing more of it: the first ground comes whole, from its head on.
/// 2. So it does where the client's word "I hold the first ground" was on its way meanwhile: it lands behind the other
///    head, or behind the planet's word that it states the first ground again.
/// 3. The line was full, so the other head never went: the client has the first ground, and no head goes to it.
///
/// PREDICTED on the text before the cure: FAILS at 1 and at 2 (the first ground counts as held, so its head never goes,
/// and the client has nothing under its tiles); 3 PASSES.
#[test]
fn g_ground_back_a_ground_that_is_stated_again_begins_at_its_head() {
    const OTHER: [u64; 2] = [3, 2];
    let there_and_back = |waits: usize, late: [bool; 2]| {
        let mut field = Field::with_one_player(60);
        field.solved_as(OTHER);
        field.line(0, waits, 0);
        let goes = waits < BULK_AHEAD_BYTES;
        if goes {
            field.lets_go(0);
        }
        let has = field.came(0).len();
        field.runs(4 * BEAT);
        assert_eq!(field.came(0).len(), has + usize::from(goes), "one head");
        if goes {
            field.lets_go(0);
        }
        if late[0] {
            field.record(0).holds(DIGEST);
        }
        field.solved_as(DIGEST);
        field.runs(2 * BEAT);
        if late[1] {
            field.record(0).holds(DIGEST);
        }
        field.line(0, 0, usize::MAX);
        field.runs(60);
        let (stream, came) = (&field.newest().stream, field.came(0));
        let heads = came.iter().filter(|part| *part == &stream[0]).count();
        let is_whole = stream.iter().all(|part| came.contains(part));
        (heads, is_whole, field.lacks(0))
    };
    let one = BULK_AHEAD_BYTES - 1;
    let ends = [
        there_and_back(one, [false, false]),
        there_and_back(one, [true, false]),
        there_and_back(one, [false, true]),
        there_and_back(BULK_AHEAD_BYTES, [false, false]),
    ];
    assert_eq!(ends, [(1, true, [0; 3]); 4], "[G-GROUND-BACK]");
}

/// Two players at one place, and a plants piece of three messages: the first player gets it whole, the second one's
/// line is full after its first message. The piece comes again, in `parts` messages, from the same computer or, where
/// it `moves`, from the next one, and then the line has room. What came to each of them, by its place among the
/// messages of the older piece and then of the newer one.
fn a_piece_comes_again(parts: u32, moves: bool) -> [Vec<Option<usize>>; 2] {
    let mut field = Field::with_one_player(60);
    field.puts(1, over(HERE, 2.0), DVec3::ZERO);
    field.runs(60);
    let [_, _, plants] = field.places(&field.view(0));
    let (face, tx, ty) = field.rules().tiles(plants[0])[0];
    // (A piece that the planet's computer of these tests never sends.)
    let rocks = |parts: u32| {
        let part = move |part: u32| BulkMsg::PlantsPart {
            realm: PLANET,
            face,
            tx,
            ty,
            piece: vd_terrain::plants::record::ROCKS_PIECE,
            part,
            parts,
            bytes: vec![1],
        };
        (0..parts).map(part).collect::<Vec<BulkMsg>>()
    };
    let (older, newer) = (rocks(3), rocks(parts));
    let had = [0, 1].map(|k| field.came(k).len());
    field.line(1, BULK_AHEAD_BYTES - 1, 0);
    older.iter().for_each(|part| field.lands(part));
    field.runs(2 * BEAT);
    let mut node = HOLDER;
    if moves {
        node = OTHER_HOLDER;
        field.moves_to(node);
        field.runs(60);
    }
    newer.iter().for_each(|part| field.lands_from(node, part));
    field.line(1, 0, usize::MAX);
    field.runs(2 * BEAT);
    let all = older.iter().chain(&newer).map(ground_message);
    let all: Vec<Bytes> = all.collect();
    let place = |part: &Bytes| all.iter().position(|one| one == part);
    [0, 1].map(|k: usize| {
        let came = field.came(k as u64)[had[k]..].iter();
        came.map(place).collect()
    })
}

/// ★ G-GROUND-SAME-PIECE (F8-15d; found by the two hundred evenings, number 140; written before its run): THE SAME
/// PIECE ONCE MORE IS NO OTHER ONE. A client that has half of it gets the rest, and nothing twice.
///
/// **Example.** The gateway's words for the home planet's computer waited so long that the oldest ones were thrown
/// away. That computer cannot be sure that a valley's trees are still at the gateway, so it sends them again. They are.
/// A pilot's slow line has the first of their three messages. The pilot gets the other two.
///
/// PREDICTED on the text before the cure: FAILS (the first message goes to the slow line a second time).
#[test]
fn g_ground_same_piece_a_piece_that_comes_again_as_it_was_goes_on() {
    let whole = vec![Some(0), Some(1), Some(2)];
    let ends = a_piece_comes_again(3, false);
    assert_eq!(ends, [whole.clone(), whole], "[G-GROUND-SAME-PIECE]");
}

/// ★ G-GROUND-PIECE (F8-15d, the third reader's point 7; written before its run): A PLANTS PIECE THAT COMES AGAIN WITH
/// OTHER BYTES GOES FROM ITS FIRST MESSAGE ON to a client that has half of the older one.
///
/// **Example.** A pilot's slow line has the first of three messages of a forest's rocks when another computer takes the
/// home planet over. A lake drained there meanwhile, so that computer makes the rocks anew, in two messages. The pilot
/// gets both of them.
///
/// 1. The piece comes again in the same copy, or from another computer: the client gets both messages of the newer one.
///    The older one's two messages that lacked never go.
/// 2. A client that has the piece whole keeps it: nothing of the newer one goes to it.
///
/// PREDICTED on the text before the cure: FAILS at 1 (the second message of the newer piece goes alone, and the client
/// never has it whole).
#[test]
fn g_ground_piece_a_piece_that_is_made_anew_goes_from_its_first_message() {
    let whole = vec![Some(0), Some(1), Some(2)];
    let anew = vec![Some(0), Some(3), Some(4)];
    let ends = [false, true].map(|moves| a_piece_comes_again(2, moves));
    let expected = [[whole.clone(), anew.clone()], [whole, anew]];
    assert_eq!(ends, expected, "[G-GROUND-PIECE]");
}

/// ★ G-GROUND-TRIM (F8-15d, the third reader's point 10; written before its run): A 128 m TILE TAKES NO OTHER TILE'S
/// PLANTS ALONG. A pilot flew a long way, so the record of the pilot's ground is over its bound. Among the 128 m tiles
/// that no open place names are some with the same numbers as the 16 m tiles under the pilot. They leave the record,
/// and the plants under the pilot stay in it: when another computer takes the planet over, nothing goes a second time.
///
/// PREDICTED on the text before the cure: FAILS (the plants under the pilot go once more).
#[test]
fn g_ground_trim_a_far_tile_takes_no_other_tiles_plants_along() {
    let mut field = Field::with_one_player(60);
    let [_, fine, plants] = field.places(&field.view(0));
    let tiles = |field: &Field, names: &[PlaceName]| -> BTreeSet<GroundTile> {
        let tiles = names.iter().flat_map(|name| {
            let tiles = field.rules().tiles(*name).into_iter();
            tiles.map(|(face, tx, ty)| (name.level, face, tx, ty))
        });
        tiles.collect()
    };
    let named = tiles(&field, &fine);
    let leafy = tiles(&field, &plants).into_iter();
    let far: Vec<GroundTile> = leafy
        .map(|(_, face, tx, ty)| (1, face, tx, ty))
        .filter(|tile| !named.contains(tile))
        .collect();
    assert!(far.len() > 10, "{} tiles", far.len());
    let record = field.record(0);
    far.iter().for_each(|tile| record.states(*tile, 0));
    // (Names behind the real ones in the record's order: they put it over its bound.)
    for k in 0..40_000 {
        record.states((2, 9, k, 0), 0);
    }
    field.runs(4 * BEAT);
    let record = field.record(0);
    let left = far.iter().filter(|tile| record.fine.contains_key(*tile));
    assert_eq!(left.count(), 0, "they left the record");
    field.moves_to(OTHER_HOLDER);
    field.runs(80);
    let end = (field.lacks(0), field.twice(0));
    assert_eq!(end, ([0; 3], 0), "[G-GROUND-TRIM]");
}

/// ★ G-GROUND-AGAIN: A COMPUTER THAT SENDS THE STREAM AGAIN IS NOT ASKED AGAIN WHILE IT SENDS. The planet's pyramid has
/// four hundred parts, and its computer sends sixteen a tick. Half of them are here when that computer starts again
/// under its own number. It answers the gateway's next want from the first part on, and for thirteen ticks, more than
/// two beats, each part that comes is here already. The gateway asks it once, and has the whole ground.
///
/// PREDICTED on the text before the cure: FAILS (a part that is here already is no sign of life, so the gateway asks
/// again at each beat, the computer begins again each time, and the ground never comes).
#[test]
fn g_ground_again_a_stream_that_is_sent_again_is_not_asked_for_again() {
    const PARTS: u32 = 400;
    let mut field = Field::new();
    let mut computer = field.computers.remove(&HOLDER).expect("the computer");
    let head = |computer: &mut GroundComputer| {
        let want = GatewayToShard::ArtifactWant {
            realm: PLANET,
            digest: DIGEST,
            view: None,
        };
        computer.hears(0, &want);
        computer.says(0, 0).swap_remove(0)
    };
    let part = |part: u32| BulkMsg::ArtifactPyramid {
        realm: PLANET,
        level: 1,
        part,
        parts: PARTS,
        z_m: vec![0; 4],
        water_m: Vec::new(),
    };
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    let (mut next, mut wants, mut has_ended) = (PARTS, Vec::new(), false);
    for tick in 1..=200 {
        let said = field.tick();
        if stated(&said).contains(&None) {
            wants.push(tick);
            field.lands(&head(&mut computer));
            next = 0;
        }
        let upto = PARTS.min(next + 16);
        for k in next..upto {
            field.lands(&part(k));
        }
        next = upto;
        if (PARTS / 2..PARTS).contains(&next) & !has_ended {
            (next, has_ended) = (PARTS, true);
        }
    }
    assert_eq!(wants.len(), 2, "[G-GROUND-AGAIN] asked at {wants:?}");
    assert!(field.copy().newest.is_some(), "[G-GROUND-AGAIN]");
}

/// ★ G-GROUND-CUT: A CUT CABLE COSTS NO WORD THAT COUNTS. Nine hundred players stand round one landing field when the
/// cable toward the planet's computer is cut, and it stays cut for ten seconds. Each beat adds nine hundred views. The
/// gateway holds half a megabyte for one computer here, so the fifth beat passes it (★ RESTATED by F8-17c: the game's
/// gateway holds 4 MiB, and before 4 096 words). A view is worth nothing after the next one, and it says so
/// of itself ([`Durability::Passing`]): the oldest views go, and the words that count stay. The cable is back: the
/// newest views are enough, and everybody has the ground.
///
/// PREDICTED on the text before the cure: FAILS (no word passes, so the oldest ones that count go with the views).
#[test]
fn g_ground_cut_a_cut_cable_costs_no_word_that_counts() {
    const CROWD: u64 = 900;
    let mut field = Field::with_one_player(60);
    (field.cut, field.staging) = (true, 512 * 1024);
    // (A word that counts, said as the cable was cut: a want of the head.)
    let want = GatewayToShard::ArtifactWant {
        realm: PLANET,
        digest: DIGEST,
        view: None,
    };
    push_to_shard(&mut field.outbox, HOLDER, MsgClass::Control, &want);
    let counts = field.outbox.0[0].clone();
    for k in 1..=CROWD {
        field.puts(k, over(THERE, 2.0), DVec3::ZERO);
    }
    let mut most = 0;
    for _ in 0..200 {
        field.tick();
        most = most.max(weighs(&field.outbox));
    }
    // The box is full to the last view.
    let room = field.staging - waiting_weight(200)..=field.staging;
    assert!(room.contains(&most), "[G-GROUND-CUT] {most} bytes wait");
    let kept = field.outbox.0.iter().filter(|frame| **frame == counts);
    assert_eq!(kept.count(), 1, "[G-GROUND-CUT] the word that counts");
    assert_eq!(field.lacks(0), [0; 3]);
    assert_ne!(field.lacks(1), [0; 3], "nobody had this ground before");
    field.cut = false;
    field.runs(60);
    for k in [0, 1, CROWD] {
        assert_eq!((field.lacks(k), field.twice(k)), ([0; 3], 0));
    }
}

/// ★ G-GROUND-TAKEOVER: ANOTHER COMPUTER TAKES THE PLANET OVER while its ground is on the way to a player. The gateway
/// says its views to the dead one until the directory names the new one, then it asks that one for the head. The first
/// word of the new copy is the gateway's statement of it, the views follow, and the rest of the ground comes. What the
/// player has stays, and nothing of it comes a second time.
#[test]
fn g_ground_takeover_the_rest_comes_from_the_new_computer_and_nothing_twice() {
    let mut field = Field::new();
    field.pace = 40;
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(20);
    field.takes_over(OTHER_HOLDER);
    field.runs(40);
    let halfway = field.lacks(0);
    assert!(
        halfway[0] > 100,
        "{halfway:?} lack while the planet is dead"
    );
    let (life, has) = (field.copy().life, field.came(0).len());
    field.sessions.realm_heads.is_given(PLANET, OTHER_HOLDER);
    let said = stated(&field.runs(2 * BEAT));
    let asked = said.iter().position(Option::is_none);
    let asked = asked.expect("the new computer is asked for the head");
    let new = field.copy().life;
    let of_new = |word: &Option<CopyStatement>| word.is_some_and(|word| word.copy == new);
    let begins = statements(&said).iter().position(of_new);
    let begins = begins.expect("the new copy is stated");
    assert!(begins > asked);
    assert_eq!(are_statements(&said)[begins..][..2], [true, false]);
    field.runs(80);
    let copy = field.copy();
    assert_eq!((copy.shard, copy.life), (OTHER_HOLDER, life + 1));
    assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
    assert!(field.came(0).len() > has + 100);
}

/// ★ G-GROUND-STREAM (F8-15d, the second review's point A2; written before its run): A WANT OF THE HEAD STARTS THE
/// STREAM OVER AND NOTHING ELSE. The planet's pyramid does not come for eighty ticks, so the gateway asks for the head
/// again and again. The player's tiles came meanwhile, and the planet's computer sends none of them a second time.
///
/// Example: a pilot lands on the home planet, whose pyramid is a hundred parts, over a slow line between the computers.
///
/// PREDICTED on the text before the cure: FAILS (each want starts the computer's record over, so all the tiles come
/// again after each of them).
#[test]
fn g_ground_stream_a_want_of_the_head_brings_no_tile_again() {
    let lands = |loses_pyramid: bool| {
        let mut field = Field::new();
        field.puts(0, over(HERE, 2.0), DVec3::ZERO);
        field.loses_pyramid = loses_pyramid;
        let mut said = stated(&field.runs(80));
        field.loses_pyramid = false;
        said.extend(stated(&field.runs(40)));
        assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
        // (Each want brings the head, and it counts as kept.)
        let wants = said.iter().filter(|word| word.is_none()).count() as u64;
        (wants, field.stats.artifact_parts_cached - wants)
    };
    let ((once, all), (wants, came)) = (lands(false), lands(true));
    assert_eq!(once, 1);
    assert!(wants > 5, "[G-GROUND-STREAM] {wants} wants of the head");
    assert_eq!(came, all, "[G-GROUND-STREAM] parts that landed");
}

/// ★ THE COPIES OF TWO LIVES HAVE OTHER NUMBERS (F8-15d): a gateway that starts again counts its copies from its new
/// life's own draw, so a planet's computer never takes the first copy of this life for one of the last life.
#[test]
fn the_copies_of_two_lives_have_other_numbers() {
    let copies = |life: u64| {
        let mut sessions = GatewaySessions::of(LifeDraw(life));
        [(); 100].map(|()| sessions.next_copy())
    };
    let all = [copies(1), copies(2)].concat();
    assert!(all.iter().all(|copy| *copy < CopyStatement::NUMBERS));
    assert_eq!(all.iter().collect::<BTreeSet<_>>().len(), 200);
}

/// ★ G-GROUND-SHARE: A THOUSAND PLAYERS LOG IN AT ONCE, AND A PILOT WHO COMES AFTER THEM WAITS SOME TICKS. No tick does
/// more work than its share, one go, and the opening of one player's places. One go of a player ends at its own share,
/// so the first tick gives something to each player whose turn it is: the ground nearest to each one's feet goes before
/// anybody's far hills. The pilot's first tile comes within a beat and one round of the players before it.
#[test]
fn g_ground_share_a_crowd_that_logs_in_leaves_room_for_a_pilot() {
    const CROWD: u64 = 1_000;
    let mut field = Field::with_one_player(60);
    let [base, fine, plants] = field.places(&field.view(0));
    let names = [base, fine, plants].concat().into_iter();
    let names: usize = names.map(|name| field.rules().tiles(name).len()).sum();
    // A tick's work in steps: the looks and the messages. The places of the crowd are open; the pilot's open in one
    // tick.
    let work = |field: &Field| {
        let stats = &field.stats;
        stats.ground_names as usize + SEND_STEPS * stats.artifact_parts_served as usize
    };
    for k in 1..=CROWD {
        field.puts(k, over(HERE, 2.0), DVec3::ZERO);
    }
    let pilot = CROWD + 1;
    let mut most = 0;
    let mut waited = None;
    let mut first = 0;
    for tick in 0..200 {
        if tick == BEAT {
            field.puts(pilot, over(THERE, 2.0), DVec3::ZERO);
        }
        let before = work(&field);
        field.tick();
        most = most.max(work(&field) - before);
        if tick == 0 {
            let served = (1..=CROWD).filter(|k| !field.came(*k).is_empty());
            first = served.count();
        }
        let has = (tick >= BEAT) && !field.came(pilot).is_empty();
        waited = waited.or(has.then(|| tick - BEAT));
    }
    assert_eq!(first as u64, CROWD / BEAT, "served in one tick");
    assert!(most > STEPS_PER_TICK / 2, "the crowd is a crowd: {most}");
    let bound = STEPS_PER_TICK + 2 * STEPS_PER_GO + OPEN_STEPS * names;
    assert!(most <= bound, "{most} steps in one tick");
    // One go of each player of the crowd, at the tick's share.
    let round = (CROWD * STEPS_PER_GO as u64).div_ceil(STEPS_PER_TICK as u64);
    let waited = waited.expect("the pilot is served");
    assert!(
        waited <= BEAT + round + 1,
        "the pilot waited {waited} ticks"
    );
    for k in [1, CROWD, pilot] {
        assert_eq!((field.lacks(k), field.twice(k)), ([0; 3], 0));
    }
}

/// ★ NO VIEW IS SAID WHERE THE GATEWAY COULD NOT NAME WHAT COMES. The first client was told a look without the star
/// system's charter, so nobody knows the terrain's body: it gets the head and the pyramid, and no tile. Then a second
/// client is told the whole look: the body is the planet's and not the viewer's, so both views are said and both get
/// their ground. A player at the planet's centre, one at no number and one whose eye was never read have no view: the
/// head and the pyramid alone.
#[test]
fn no_view_is_said_where_the_body_or_the_eye_is_not_known() {
    let mut field = Field::new();
    let told = field.told.clone();
    let bare = planet_look_bag(7, RADIUS_M, DIGEST);
    field.told.look = field.sessions.looks.share(PLANET, &bare);
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    let said = stated(&field.runs(40));
    assert_eq!(said, [None], "the want of the head alone");
    assert_eq!(field.came(0), field.newest().stream);
    field.told = told;
    field.puts(1, over(THERE, 2.0), DVec3::ZERO);
    field.runs(60);
    for k in [0, 1] {
        assert_eq!((field.lacks(k), field.twice(k)), ([0; 3], 0));
    }
    let nowhere = [DVec3::ZERO, DVec3::splat(f64::NAN), over(HERE, 2.0)];
    for (k, at_m) in (2..).zip(nowhere) {
        field.puts(k, at_m, DVec3::ZERO);
    }
    field.session(4).eye.at = None;
    let said = stated(&field.runs(BEAT));
    assert_eq!(are_statements(&said), [false, true, false, true]);
    for k in 2..5 {
        assert_eq!(field.came(k), field.newest().stream);
    }
}

/// ★ ANOTHER BODY UNDER THE SAME DIGEST STARTS THE GROUND OVER at the gateway: its places are not the ones that were
/// named. The star system states another gravity for the planet; the gateway lets its copy go, asks for the head again,
/// and names the new body's places. The client keeps what it has, because the ground's digest is the same.
#[test]
fn another_body_under_the_same_digest_starts_the_ground_over() {
    let mut field = Field::with_one_player(60);
    let life = field.copy().life;
    field.told.look = field.sessions.looks.share(PLANET, &small_look(400));
    field.draws(0, true);
    let known = field.told.look.body().copied().expect("a body");
    assert_ne!(known, field.computer().body);
    field.takes_over(HOLDER);
    let said = stated(&field.runs(60));
    assert_eq!(said.iter().filter(|view| view.is_none()).count(), 1);
    assert_eq!(field.copy().life, life + 1);
    assert_eq!((field.lacks(0), field.twice(0)), ([0; 3], 0));
}

/// ★ THE RECORD OF A LONG FLIGHT STAYS SMALL. It holds 40 000 tiles of a long way, so it is over its bound: over the
/// next beats the names that no open place holds leave it, some at each turn, and the names of the player's own places
/// stay. The player stood elsewhere before; back there, the ground comes once more and nothing lacks.
#[test]
fn the_record_of_a_long_flight_stays_small() {
    let mut field = Field::with_one_player(60);
    field.puts(0, over(THERE, 2.0), DVec3::ZERO);
    field.runs(100);
    let [_, fine, _] = field.places(&field.view(0));
    let named = fine.iter().flat_map(|name| {
        let tiles = field.rules().tiles(*name).into_iter();
        tiles.map(|(face, tx, ty)| (name.level, face, tx, ty))
    });
    let named: BTreeSet<GroundTile> = named.collect();
    let record = field.record(0);
    // (Behind the real names in the record's order, so that the ones of the place before come to the look first.)
    for k in 0..40_000 {
        record.states((2, 9, k, 0), 0);
    }
    // Some 8 000 names too many, and a turn looks at about a thousand.
    field.runs(BEAT * 60);
    let record = field.record(0);
    let left = record.fine.len();
    assert!(left <= TILES_REMEMBERED, "{left} tiles remembered");
    assert!(named.iter().all(|tile| record.fine.contains_key(tile)));
    assert_eq!(field.twice(0), 0);
    field.puts(0, over(HERE, 2.0), DVec3::ZERO);
    field.runs(60);
    assert_eq!(field.lacks(0), [0; 3]);
    assert!(field.twice(0) > 300, "{} came again", field.twice(0));
}

/// ★ EACH DRAWN GROUND HAS ITS TURN TO BE ASKED FOR ITS HOLDER: of 25 grounds three at each beat, going round by their
/// names; one ground alone at every beat; none where nothing is drawn.
#[test]
fn each_drawn_ground_has_its_turn_to_be_asked_for_its_holder() {
    let drawn = (0..25).map(|p| (RealmId::Planet(p), DIGEST));
    let drawn: BTreeMap<RealmId, [u64; 2]> = drawn.collect();
    let mut last = None;
    let asked = (0..9).flat_map(|_| holders_turn(&mut last, &drawn, 10));
    let asked: Vec<RealmId> = asked.collect();
    let round = drawn.keys().cycle().take(27).copied();
    assert_eq!(asked, round.collect::<Vec<_>>());
    // A beat with nothing drawn keeps the place in the round.
    let stood = last;
    assert_eq!(holders_turn(&mut last, &BTreeMap::new(), 10), []);
    assert_eq!((last, last.is_some()), (stood, true));
    let one = BTreeMap::from([(PLANET, DIGEST)]);
    let twice = [(); 2].map(|()| holders_turn(&mut last, &one, 10));
    assert_eq!(twice, [[PLANET], [PLANET]]);
}

/// ★ G-GROUND-HOLDER: THE GATEWAY FOLLOWS A PLANET TO ANOTHER COMPUTER, though its players see the planet from outside
/// alone. The whole gateway runs. A player in System 7 draws planet 7, whose ground came whole from its computer. The
/// directory names another computer now, and no message says so. Within ten beats the gateway asks the directory again,
/// and at the next beat it asks the new computer for the ground. PREDICTED on the text before the cure: FAILS, the
/// directory is never asked again while the planet is drawn.
#[test]
fn g_ground_holder_a_ground_follows_its_planet_to_another_computer() {
    let mut rig = Rig::new();
    let _ = rig.login();
    let own = FrameRef::PlanetCentered { planet_seed: 7 };
    let frame = ShardToGateway::WindowFrame {
        realm_fence: Fence(1),
        window: WindowId(1),
        at: UniverseTick(5),
        hop: None,
        rows: vec![snap(PLANET, own, SYS7, 30.0, 5)],
    };
    let relayed = ShardToGateway::WindowRelayed {
        realm_fence: Fence(1),
        window: WindowId(1),
        child: PLANET,
        child_fence: Fence(9),
        statements: vd_wire::session_flow::seal_relay_statements(&[RelayedStatement::Body {
            subject: PLANET,
            stmt: BodyStmt::SelfLook {
                bag: planet_look_bag(7, GROUND_R_M, DIGEST),
            },
            authored_at: UniverseTick(5),
        }]),
        interior: Vec::new(),
    };
    let _ = rig.tick(vec![
        sees(PLANET),
        wire(SHARD, MsgClass::RealmSnapshot, &frame),
        wire(SHARD, MsgClass::Control, &relayed),
    ]);
    // The gateway knows the planet's computer, and has the whole ground from it.
    let sessions = &mut *rig.world.resource_mut::<GatewaySessions>();
    sessions.realm_heads.is_given(PLANET, DEST);
    cache_whole(sessions, PLANET, DIGEST, 1, 1);
    let question = InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Realm(PLANET),
    });
    let question = postcard::to_allocvec(&question).expect("a question encodes");
    let want = GatewayToShard::ArtifactWant {
        realm: PLANET,
        digest: DIGEST,
        view: None,
    };
    let want = postcard::to_allocvec(&want).expect("a want encodes");
    let (mut asked, mut wanted) = (None, None);
    for beat in 1..=12 {
        set_tick(&mut rig, 25 * beat);
        let sent = rig.tick(vec![]);
        let is_sent = |node: NodeId, bytes: &Vec<u8>| {
            sent.iter()
                .any(|(to, _, said)| (*to == node) && (said == bytes))
        };
        wanted = wanted.or(is_sent(OTHER_HOLDER, &want).then_some(beat));
        assert!(!is_sent(DEST, &want), "the copy is whole: nothing to ask");
        if asked.is_none() && is_sent(ORCH, &question) {
            asked = Some(beat);
            set_tick(&mut rig, 25 * beat + 1);
            let answer = realm_head(PLANET, Some(OTHER_HOLDER));
            let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &answer)]);
        }
    }
    let asked = asked.expect("[G-GROUND-HOLDER] the directory is asked again");
    assert!(asked <= 10, "asked at the beat {asked}");
    assert_eq!(wanted, Some(asked + 1), "the new computer is asked");
}

/// The dice of a story.
struct Dice(u64);

impl Dice {
    /// The next number, under `n`.
    fn roll(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.roll(n) == 0
    }

    /// One of `choices`.
    fn of<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.roll(choices.len() as u64) as usize]
    }

    /// A direction.
    fn dir(&mut self) -> DVec3 {
        let side = [(); 3].map(|()| self.roll(2_001) as f64 - 1_000.0);
        (DVec3::from_array(side) + DVec3::splat(0.5)).normalize()
    }
}

/// What a story held, so that a run can say that it was one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Told {
    /// How often a player went away at 1 km/s or faster, and was somewhere else at once.
    flights: u32,
    jumps: u32,
    /// How often a player drew the planet no more.
    leaves: u32,
    /// How often the planet's computer started again, and how often another one took the planet over.
    restarts: u32,
    takeovers: u32,
    /// How many words were lost, and how often the planet's computer stood still.
    lost: u32,
    stands: u32,
}

/// ★ ONE STORY of `ticks` ticks: four players stand, fly at up to 8 km/s, are planted again somewhere else, stop to
/// draw the planet and draw it again; their lines stand still, carry little or all; the words take one tick or twenty,
/// and now and then the oldest of them are lost; the planet's computer stands still for up to sixty ticks, starts
/// again, or another one takes the planet over, and the directory says so some ticks later; each computer has a beat of
/// its own. Then it is quiet for a while. Gives what each player lacks and what came twice, and what the story held.
fn story(seed: u64, ticks: u64) -> (Vec<([usize; 3], usize)>, Told) {
    let mut dice = Dice(0x9E37_79B9_7F4A_7C15 ^ (seed + 1));
    let mut field = Field::new();
    let mut told = Told::default();
    let (mut holder, mut named) = (HOLDER, None);
    let mut players = [(DVec3::ZERO, DVec3::ZERO, true); 4];
    for (at_m, ..) in &mut players {
        *at_m = over(dice.dir(), 2.0);
    }
    for tick in 1..=ticks {
        for (k, (at_m, vel, draws)) in (0..).zip(&mut players) {
            if dice.one_in(40) {
                let speed = dice.of(&[0.0, 100.0, 1.0e3, 8.0e3]);
                *vel = dice.dir() * speed;
                told.flights += u32::from(speed >= 1.0e3);
            }
            if dice.one_in(120) {
                *at_m = over(dice.dir(), dice.of(&[2.0, 3.0e3, 6.0e4]));
                told.jumps += 1;
            }
            // A tick of the flight, never under the ground.
            *at_m += *vel / 50.0;
            *at_m = at_m.normalize() * at_m.length().max(RADIUS_M + 2.0);
            field.puts(k, *at_m, *vel);
            if dice.one_in(150) {
                *draws = !*draws;
                field.draws(k, *draws);
                told.leaves += u32::from(!*draws);
            }
            if dice.one_in(60) {
                let client = field.clients.get_mut(&k).expect("a player");
                client.carries = dice.of(&[0, 4_000, 40_000, usize::MAX]);
            }
        }
        if dice.one_in(100) {
            field.way = 1 + dice.roll(20);
        }
        if dice.one_in(60) {
            let waits = field.words.0.len() as u64;
            let lost = dice.roll(waits + 1);
            field.loses(lost as usize);
            told.lost += lost as u32;
        }
        if dice.one_in(120) {
            field.still = tick + dice.roll(60);
            told.stands += 1;
        }
        if dice.one_in(150) {
            field.beat = dice.of(&[2, BEAT, 2 * BEAT, 4 * BEAT]);
            field.takes_over(holder);
            told.restarts += 1;
        }
        if dice.one_in(200) {
            holder = dice.of(&[HOLDER, OTHER_HOLDER]);
            field.takes_over(holder);
            named = Some(tick + dice.roll(60));
            told.takeovers += 1;
        }
        if named.is_some_and(|at| at <= tick) {
            field.sessions.realm_heads.is_given(PLANET, holder);
            named = None;
        }
        field.tick();
    }
    // The end: everybody draws the planet and stands still, and every line is free.
    field.sessions.realm_heads.is_given(PLANET, holder);
    (field.way, field.pace, field.still) = (1, 4 * PACE, 0);
    for (k, (at_m, _, draws)) in (0..).zip(players) {
        field.puts(k, at_m, DVec3::ZERO);
        if !draws {
            field.draws(k, true);
        }
        field.clients.get_mut(&k).expect("a player").carries = usize::MAX;
    }
    field.runs(150);
    let ends = (0..4).map(|k| (field.lacks(k), field.twice(k)));
    (ends.collect(), told)
}

/// ★ G-GROUND-STORY: whatever happens to the players, to their lines and to the planet's computer, in the end nobody
/// lacks a tile that the exact call of the own eye names, and nothing came twice while the client drew the planet.
fn stories(seeds: std::ops::Range<u64>, ticks: u64) {
    let whole = vec![([0; 3], 0); 4];
    let mut all = Told::default();
    for seed in seeds {
        let (ends, told) = story(seed, ticks);
        assert_eq!(ends, whole, "[G-GROUND-STORY] seed {seed}, {told:?}");
        all.flights += told.flights;
        all.jumps += told.jumps;
        all.leaves += told.leaves;
        all.restarts += told.restarts;
        all.takeovers += told.takeovers;
        all.lost += told.lost;
        all.stands += told.stands;
    }
    let least = [
        all.flights,
        all.jumps,
        all.leaves,
        all.restarts,
        all.takeovers,
        all.lost,
        all.stands,
    ];
    assert!(least.iter().all(|times| *times > 3), "{all:?}");
}

#[test]
fn g_ground_story_nobody_lacks_a_tile_and_none_comes_twice() {
    stories(0..12, 300);
}

/// `cargo test --release -p vd-connection-plane --lib g_ground_story_three -- --ignored`
#[test]
#[ignore = "a wide sweep of stories: run in a release build"]
fn g_ground_story_three_hundred_stories() {
    stories(0..300, 500);
}
