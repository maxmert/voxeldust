//! ★ A STORY OF MANY COMPUTERS AGAINST ONE GATEWAY (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): the rig of
//! the gates that read what each client was told.
//!
//! The story plays the computers of a small world: a galaxy of two star systems, planets, a moon, parked and flying
//! hulls. It answers each window that the gateway opens and states each realm's frame at each tick. A fixed draw lets
//! things happen: a look or a charter changes; a hull crosses between the two star systems with its pilot aboard; a
//! walker boards a hull and comes back. On a calm line ([`Line::Calm`]) a verdict also names a child or lets go of it,
//! and a hull parks or flies off. On a late line ([`Line::Late`]) the same happens, and each computer is heard some
//! ticks late, so a picture stands at a tick that some windows have left behind. On a line that comes apart
//! ([`Line::Apart`]) each computer's words come some ticks behind its levels too: they are two lanes. On a bad line
//! ([`Line::Bad`]) a frame is lost, comes late or comes in parts, and a computer stops for a while. On a line with pauses
//! ([`Line::Pauses`]) the orchestrator is out from time to time: each session pauses and each computer stops, and they go
//! on one after the other; and a hull that crossed often turns back at once. In a script ([`Line::Script`]) nothing
//! happens but what the test does.
//!
//! ★ A COMPUTER SPEAKS AS A SHARD DOES (F8-15e): its level goes on one lane; on the other one it says what its children
//! say of themselves, the list of the realms in range, the looks and the charters, and last its still children in range,
//! also where nobody stands still. At a keep-alive it says each of them again; the still children only where the gateway
//! holds others.
//!
//! The story remembers the world of the last ticks ([`Story::stood`]), so a gate can hold a picture against the world
//! itself and not against what the gateway made of it.
//!
//! **Example.** Two players fly aboard one hull: they share each fold, and one of them is told the same picture as the
//! other. Beside them a walker on the third planet boards a hull, and the walker's picture turns to the hull's frame.

use super::*;
use std::ops::Range;
use vd_core::frame::FramePlacement;
use vd_wire::session_flow::{HopRow, seal_relay_statements};

/// The keep-alive beat of a story, in ticks: short, so a story of some hundred ticks holds many beats.
pub(super) const BEAT: u64 = 5;

/// One hold of a story's gateway and a tick: a hull crosses once in this time at most, so the parts of a picture that one
/// crossing holds are not there any more when the next one comes. (On a line with pauses it can turn back at once.)
const HOLD: u64 = 2 * BEAT + 2;

/// How long an outage of the orchestrator can last on a line with pauses, in ticks.
pub(super) const OUTAGE: u64 = 60;

/// ★ A computer that says nothing for longer than so many ticks HANGS ([`Story::hangs_round`]): where a player's hull
/// crosses in that time, the gateway can come to the end of its hold before the new computer speaks.
const HANGS: u64 = 5;

const UNIVERSE: RealmId = RealmId::Universe;
const GALAXY: RealmId = RealmId::Galaxy(1);
pub(super) const NEAR: RealmId = RealmId::System(7);
const FAR: RealmId = RealmId::System(8);
pub(super) const THIRD: RealmId = RealmId::Planet(3);

/// The star systems of the story: they stand still in the galaxy, and each list names them.
pub(super) const STAR_SYSTEMS: [RealmId; 2] = [NEAR, FAR];

/// What the messages of a story go through, and with it what may happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Line {
    /// Each frame comes whole and in its tick; the verdicts and the parked hulls change.
    Calm,
    /// As the calm line, with each computer heard nought to two ticks late, each one always by the same number.
    Late,
    /// As the late line, and each computer's words come up to three ticks behind its levels, always by the same number.
    /// No hull parks: a shard never says that a ship stands still.
    Apart,
    /// Frames are lost, late or cut in two; computers stop; the verdicts and the parked hulls stand.
    Bad,
    /// Each computer is heard up to one tick late, and its words up to one tick behind its levels. From time to time the
    /// orchestrator is out: everybody stands still, and goes on in a tick of their own.
    Pauses,
    /// Nothing happens by itself: the test moves the world.
    Script,
}

/// The radius of a planet with a solved ground, in metres: 1 216 nodes of 8 192 m along a cube's face. The terrain cuts
/// a stated radius to whole nodes, so an eye over a round one stands some ten kilometres higher than the test says.
pub(super) const GROUND_R_M: f64 = 1_216.0 * 8_192.0 * 2.0 / std::f64::consts::PI;

/// How many ticks of the world a story remembers: more than any ring of the gateway holds.
const REMEMBERED: u64 = 64;

pub(super) fn ship(k: u64) -> RealmId {
    RealmId::Ship(EntityId(u128::from(1_000_000 + k)))
}

/// The frame of a realm of the story.
fn frame_in(realm: RealmId) -> FrameRef {
    match realm {
        RealmId::System(system_seed) => FrameRef::SystemSpace { system_seed },
        RealmId::Galaxy(galaxy_seed) => FrameRef::GalaxySpace { galaxy_seed },
        RealmId::Planet(planet_seed) => FrameRef::PlanetCentered { planet_seed },
        RealmId::Star(star_seed) => FrameRef::StarCentered { star_seed },
        RealmId::Ship(ship) => FrameRef::ShipLocal { ship },
        _ => FrameRef::UniverseSpace,
    }
}

/// One realm of the story: where its parent holds it, and what it says about itself.
#[derive(Clone, Debug)]
pub(super) struct Place {
    pub(super) node: NodeId,
    pub(super) parent: Option<RealmId>,
    at_m: DVec3,
    pub(super) vel: DVec3,
    /// Whether its parent states it at each tick, or once.
    pub(super) moves: bool,
    /// The number of its look: another number is another look.
    look: u64,
    /// The number of the charter that its parent states; none for a realm with no charter.
    charter: Option<u64>,
    /// The ticks in which its computer says nothing.
    sleeps: Range<u64>,
    /// How many ticks late its computer is heard.
    lag: u64,
    /// How many ticks its words come behind its levels.
    apart: u64,
    /// The number of its solved ground; none for a realm with no ground.
    pub(super) ground: Option<u64>,
    /// Whether it ever moved in another way than a straight line says.
    pub(super) turned: bool,
}

impl Place {
    /// Where it stands in its parent's frame at tick `at`.
    pub(super) fn here(&self, at: u64) -> DVec3 {
        self.at_m + self.vel * (at as f64 / 50.0)
    }
}

/// One window as the computer behind it holds it, with what was said there last.
#[derive(Clone, Debug)]
struct Open {
    node: NodeId,
    scope: WindowScope,
    /// The digest of the still rows that the gateway holds: none before the first ones, and none where it says that it
    /// holds none.
    holds: Option<u64>,
    /// The children that this window's verdict leaves out.
    unseen: BTreeSet<RealmId>,
    /// Whether the whole list is due, also where it names nobody: at the open and at each keep-alive.
    is_due: bool,
    members: BTreeSet<RealmId>,
    bodies: BTreeMap<RealmId, u64>,
    relays: BTreeMap<RealmId, u64>,
}

/// A message on its way to the gateway.
struct Word {
    /// The tick in which the gateway hears it.
    at: u64,
    message: Inbound,
    /// The window that it is for, and what it says of that window's opening.
    window: WindowId,
    tells: Tells,
}

/// What a message says of the opening of a window.
enum Tells {
    /// Who is in range now, and who is it no more.
    Range(Vec<RealmId>, Vec<RealmId>),
    /// Who stands still: the last word of the opening.
    Still,
    Other,
}

/// What the gateway heard of the opening of one window, by the messages as they came.
#[derive(Default)]
struct Heard {
    in_range: BTreeSet<RealmId>,
    is_served: bool,
}

/// The world, its players and what is still on its way.
pub(super) struct Story {
    draw: u64,
    line: Line,
    places: BTreeMap<RealmId, Place>,
    open: BTreeMap<WindowId, Open>,
    /// The messages on their way, in the order that they were said.
    on_the_way: Vec<Word>,
    /// What the gateway heard so far, for each window.
    heard: BTreeMap<WindowId, Heard>,
    /// The players: each one's client and the realm that it stands in.
    pub(super) players: Vec<(NodeId, RealmId)>,
    /// The first tick at which the second hull may cross again.
    crosses_again: u64,
    /// The subscriptions that a crossing leaves behind, each with the tick at which it ends.
    leaving: Vec<(u64, NodeId, NodeId)>,
    /// How often a computer named somebody who stands still.
    pub(super) rosters: u64,
    /// The world of the last ticks, by tick ([`Story::stood`]).
    past: BTreeMap<u64, BTreeMap<RealmId, Place>>,
    /// The ticks in which a client's session pauses.
    pauses: BTreeMap<NodeId, Range<u64>>,
    /// The tick in which the orchestrator is back from its last outage, and the first one in which it may go out again.
    back_at: u64,
    out_again: u64,
    /// The tick in which the second hull turns back, and the last one in which anybody crossed.
    turns_back: Option<u64>,
    crossed_at: u64,
    /// When the computer of each realm spoke last, and when it hung last ([`HANGS`]).
    spoke: BTreeMap<RealmId, u64>,
    hung: BTreeMap<RealmId, u64>,
    /// How many outages there were, and how many quick turns.
    pub(super) outages: u64,
    pub(super) quick_turns: u64,
}

impl Story {
    /// A story of the draw `seed`, and its rig with every player in the game.
    pub(super) fn new(seed: u64, line: Line) -> (Story, Rig) {
        let mut places = BTreeMap::new();
        let mut place = |realm: RealmId, node: u64, parent, x_m: f64, speed: f64| {
            let place = Place {
                node: NodeId(node),
                parent,
                at_m: DVec3::new(x_m, x_m / 8.0, 0.0),
                vel: DVec3::new(0.0, speed, speed / 4.0),
                moves: speed != 0.0,
                look: 1,
                charter: matches!(realm, RealmId::Planet(_)).then_some(1),
                sleeps: 0..0,
                lag: 0,
                apart: 0,
                ground: None,
                turned: false,
            };
            places.insert(realm, place);
        };
        place(UNIVERSE, 1_000, None, 0.0, 0.0);
        place(GALAXY, 1_001, Some(UNIVERSE), 0.0, 0.0);
        // Both star systems stand so near to the galaxy's centre that a hull counts the way there in its own step: a
        // picture leaves out a row that it cannot state.
        place(NEAR, 1_002, Some(GALAXY), 3.0e15, 0.0);
        place(FAR, 1_003, Some(GALAXY), 4.0e15, 0.0);
        place(RealmId::Star(7), 1_004, Some(NEAR), 0.0, 0.0);
        for p in 1..=4 {
            place(
                RealmId::Planet(p),
                1_010 + p,
                Some(NEAR),
                4.0e10 * p as f64,
                3.0e4,
            );
        }
        for p in 5..=6 {
            place(
                RealmId::Planet(p),
                1_010 + p,
                Some(FAR),
                5.0e10 * p as f64,
                2.0e4,
            );
        }
        place(RealmId::Planet(31), 1_031, Some(THIRD), 4.0e8, 1.0e3);
        for k in 1..=4 {
            place(
                ship(k),
                20_000 + k,
                Some(NEAR),
                9.0e9 + 1.0e4 * k as f64,
                200.0,
            );
        }
        place(ship(5), 20_005, Some(FAR), 9.0e9, 300.0);
        for k in 10..16 {
            place(
                ship(k),
                20_000 + k,
                Some(NEAR),
                9.1e9 + 1.0e4 * k as f64,
                0.0,
            );
        }
        // Two hulls stand parked on the third planet, beside the walker.
        for k in 16..18 {
            place(
                ship(k),
                20_000 + k,
                Some(THIRD),
                GROUND_R_M + 1.0e2 * k as f64,
                0.0,
            );
        }
        let stands = [ship(1), ship(1), ship(2), THIRD, ship(5), NEAR, ship(4)];
        let clients = (0u64..).map(|k| NodeId(100_000 + k));
        let mut story = Story {
            draw: seed,
            line,
            places,
            open: BTreeMap::new(),
            on_the_way: Vec::new(),
            heard: BTreeMap::new(),
            players: clients.zip(stands).collect(),
            crosses_again: 0,
            leaving: Vec::new(),
            rosters: 0,
            past: BTreeMap::new(),
            pauses: BTreeMap::new(),
            back_at: 0,
            out_again: 3 * BEAT,
            turns_back: None,
            crossed_at: 0,
            spoke: BTreeMap::new(),
            hung: BTreeMap::new(),
            outages: 0,
            quick_turns: 0,
        };
        let realms: Vec<RealmId> = story.places.keys().copied().collect();
        for realm in &realms {
            if matches!(line, Line::Late | Line::Apart) {
                let lag = story.roll(3);
                story.lags(*realm, lag);
            }
            if line == Line::Apart {
                let apart = story.roll(4);
                story.places.get_mut(realm).expect("a realm").apart = apart;
            }
            if line == Line::Pauses {
                let (lag, apart) = (story.roll(2), story.roll(2));
                let place = story.places.get_mut(realm).expect("a realm");
                (place.lag, place.apart) = (lag, apart);
            }
        }
        let mut rig = Rig::new();
        rig.ends_openings = false;
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        config.session_recheck_interval = BEAT;
        config.sky_frame = Some(frame_in(GALAXY));
        story.names_the_computers(&mut rig);
        for (client, realm) in std::mem::take(&mut story.players) {
            story.logs_in(&mut rig, 0, client, realm);
        }
        (story, rig)
    }

    /// A new player behind `client` comes into the game at tick `at`, in `realm`.
    pub(super) fn logs_in(&mut self, rig: &mut Rig, at: u64, client: NodeId, realm: RealmId) {
        let sid = SessionId(u128::from(client.0));
        let mut session = active_session();
        session.client = client;
        session.phase = SessionPhase::Active {
            entity: EntityId(u128::from(client.0)),
        };
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        sessions.by_client.insert(client, sid);
        sessions.by_session.insert(sid, session);
        self.players.push((client, realm));
        self.stand(rig, at, client, realm);
    }

    /// The next number of the draw, under `n`.
    fn roll(&mut self, n: u64) -> u64 {
        self.draw ^= self.draw << 13;
        self.draw ^= self.draw >> 7;
        self.draw ^= self.draw << 17;
        self.draw % n
    }

    /// The world as it stood at tick `at`, one of the last ticks.
    pub(super) fn stood(&self, at: u64) -> &BTreeMap<RealmId, Place> {
        &self.past[&at]
    }

    /// What the messages of this story go through.
    pub(super) fn line(&self) -> Line {
        self.line
    }

    /// Whether the gateway heard all that the opening of `window` says, by the messages as they came.
    pub(super) fn is_served(&self, window: WindowId) -> bool {
        self.heard.get(&window).is_some_and(|heard| heard.is_served)
    }

    /// Whether the list that the gateway heard at `window` names `realm`.
    pub(super) fn names(&self, window: WindowId, realm: RealmId) -> bool {
        let heard = self.heard.get(&window);
        heard.is_some_and(|heard| heard.in_range.contains(&realm))
    }

    /// The computer of `realm` is heard `lag` ticks late from now on.
    pub(super) fn lags(&mut self, realm: RealmId, lag: u64) {
        self.places.get_mut(&realm).expect("a realm").lag = lag;
    }

    /// The computer of `realm` says nothing before tick `until`.
    pub(super) fn stops(&mut self, realm: RealmId, until: u64) {
        self.places.get_mut(&realm).expect("a realm").sleeps = 0..until;
    }

    /// Whether the session of `client` pauses in tick `at`.
    pub(super) fn pauses(&self, client: NodeId, at: u64) -> bool {
        let pause = self.pauses.get(&client);
        pause.is_some_and(|pause| pause.contains(&at))
    }

    /// ★ Whether a computer round the one of `realm` hung a moment ago ([`HANGS`]). After its first word a picture is whole
    /// again some ticks later, as late as a frame comes.
    pub(super) fn hangs_round(&self, realm: RealmId, at: u64) -> bool {
        let lineage = self.lineage(realm);
        let mut round = lineage.iter().filter(|other| **other != realm);
        round.any(|other| self.hung.get(other).is_some_and(|hung| hung + HANGS >= at))
    }

    /// ★ THE ORCHESTRATOR GOES OUT in tick `at` (the pause of F8-3). Each session and each computer stands still from a tick
    /// of its own on, within a beat, as its last word from the directory grows old. When the orchestrator is back, each
    /// session goes on within a beat, at the answer to its own head; a computer waits one beat more at most, for the heads
    /// of its children.
    fn goes_out(&mut self, at: u64) {
        let back = at + BEAT + self.roll(OUTAGE);
        let realms: Vec<RealmId> = self.places.keys().copied().collect();
        for realm in realms {
            let sleeps = at + self.roll(BEAT)..back + self.roll(2 * BEAT);
            self.places.get_mut(&realm).expect("a realm").sleeps = sleeps;
        }
        let clients: Vec<NodeId> = self.players.iter().map(|(client, _)| *client).collect();
        for client in clients {
            let pause = at + self.roll(BEAT)..back + self.roll(BEAT);
            self.pauses.insert(client, pause);
        }
        (self.back_at, self.out_again) = (back, back + 4 * BEAT + self.roll(40));
        self.outages += 1;
    }

    /// `realm` stands at `at_m` in `parent`'s frame at tick `at` and moves with `vel` from there.
    pub(super) fn puts(
        &mut self,
        realm: RealmId,
        at: u64,
        parent: RealmId,
        at_m: DVec3,
        vel: DVec3,
    ) {
        let place = self.places.get_mut(&realm).expect("a realm");
        (place.parent, place.vel) = (Some(parent), vel);
        (place.at_m, place.moves) = (at_m - vel * (at as f64 / 50.0), vel != DVec3::ZERO);
        place.turned = true;
    }

    /// Where `realm` stands in its parent's frame at tick `at`, and how it moves there.
    pub(super) fn stands_at(&self, realm: RealmId, at: u64) -> (DVec3, DVec3) {
        let place = &self.places[&realm];
        (place.here(at), place.vel)
    }

    /// The computer of `realm`.
    pub(super) fn node_of(&self, realm: RealmId) -> NodeId {
        self.places[&realm].node
    }

    /// The gateway knows the computer of each realm, as the directory tells it.
    pub(super) fn names_the_computers(&self, rig: &mut Rig) {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let nodes = self
            .places
            .iter()
            .map(|(realm, place)| (*realm, place.node));
        sessions.realm_heads.extend(nodes);
    }

    /// `realm` has a solved ground from now on, or another one.
    pub(super) fn solves(&mut self, realm: RealmId) {
        let place = self.places.get_mut(&realm).expect("a realm");
        (place.ground, place.look) = (Some(place.ground.unwrap_or(0) + 1), place.look + 1);
    }

    /// The realms from the root down to `realm`.
    fn lineage(&self, realm: RealmId) -> Vec<RealmId> {
        let up = std::iter::successors(Some(realm), |r| self.places[r].parent);
        let mut chain: Vec<RealmId> = up.collect();
        chain.reverse();
        chain
    }

    /// The player behind `client` stands in `realm` from tick `at` on; the realm that it left is heard for some ticks
    /// more.
    pub(super) fn stand(&mut self, rig: &mut Rig, at: u64, client: NodeId, realm: RealmId) {
        let (node, lineage) = (self.places[&realm].node, self.lineage(realm));
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        sessions.parents.stand(&lineage);
        let sid = sessions.by_client[&client];
        let session = sessions.by_session.get_mut(&sid).expect("a player");
        let left = session.subs.keys().filter(|old| **old != node);
        let end = at + 2 * BEAT;
        self.leaving.extend(left.map(|old| (end, client, *old)));
        self.leaving
            .retain(|(_, who, old)| (*who != client) | (*old != node));
        let record = SubRecord {
            sub: SubId(0),
            frame: frame_in(realm),
            accepted: Fence(1),
            state: SubState::Active,
        };
        session.subs.insert(node, record);
        (session.home_shard, session.realm) = (Some(node), Some(realm));
        let player = self.players.iter_mut().find(|(who, _)| *who == client);
        player.expect("a player").1 = realm;
    }

    /// One of the known realms, by the draw.
    fn any_realm(&mut self) -> RealmId {
        let k = self.roll(self.places.len() as u64) as usize;
        *self.places.keys().nth(k).expect("a realm")
    }

    /// What happens in the world in tick `at`.
    fn live(&mut self, rig: &mut Rig, at: u64) {
        if self.line != Line::Script {
            self.draws(rig, at);
        }
        for (realm, place) in &self.places {
            let spoke = self.spoke.entry(*realm).or_insert(at);
            if !place.sleeps.contains(&at) {
                *spoke = at;
            } else if at > *spoke + HANGS {
                self.hung.insert(*realm, at);
            }
        }
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        for client in self.pauses.keys() {
            let sid = sessions.by_client[client];
            let session = sessions.by_session.get_mut(&sid).expect("a player");
            let entity = EntityId(u128::from(client.0));
            session.phase = if self.pauses(*client, at) {
                SessionPhase::SelfFenced { entity }
            } else {
                SessionPhase::Active { entity }
            };
        }
        for (_, client, node) in self.leaving.iter().filter(|(end, ..)| *end <= at) {
            let sid = sessions.by_client[client];
            let session = sessions.by_session.get_mut(&sid).expect("a player");
            session.subs.remove(node);
        }
        self.leaving.retain(|(end, ..)| *end > at);
    }

    /// What the draw lets happen in tick `at`.
    fn draws(&mut self, rig: &mut Rig, at: u64) {
        if self.roll(8) == 0 {
            let realm = self.any_realm();
            self.places.get_mut(&realm).expect("a realm").look += 1;
        }
        if self.roll(16) == 0 {
            let realm = self.any_realm();
            let place = self.places.get_mut(&realm).expect("a realm");
            place.charter = place.charter.map(|said| said + 1);
        }
        let (hull_crosses, walker_crosses) = (self.roll(40) == 0, self.roll(40) == 0);
        // Nobody crosses while the orchestrator is out, and until each session goes on.
        let is_out = (self.line == Line::Pauses) & (at < self.back_at + BEAT);
        let turns_back = self.turns_back == Some(at);
        if (hull_crosses & (at >= self.crosses_again) & !is_out) | turns_back {
            // The second hull crosses to the other star system, with its pilot aboard, and flies on without a jump.
            let from = self.places[&ship(2)].parent.expect("a star system");
            let to = if from == NEAR { FAR } else { NEAR };
            let between = self.places[&from].here(at) - self.places[&to].here(at);
            let place = self.places.get_mut(&ship(2)).expect("a hull");
            (place.parent, place.at_m) = (Some(to), place.at_m + between);
            self.crosses_again = at + HOLD;
            let (client, realm) = self.players[2];
            self.stand(rig, at, client, realm);
            self.crossed_at = at;
            self.quick_turns += u64::from(turns_back);
            if (self.line == Line::Pauses) & !turns_back {
                self.turns_back = (self.roll(3) > 0).then(|| at + 1 + self.roll(4));
            }
        }
        if walker_crosses & !is_out {
            self.crossed_at = at;
            // The walker boards the fourth hull, or steps out on the third planet.
            let (client, realm) = self.players[3];
            let next = if realm == THIRD { ship(4) } else { THIRD };
            self.stand(rig, at, client, next);
        }
        // What only some kinds of line know.
        let (names, parks, stops) = (self.roll(6) == 0, self.roll(16) == 0, self.roll(32) == 0);
        let calm = !matches!(self.line, Line::Bad | Line::Pauses) & !self.open.is_empty();
        if names & calm {
            let (realm, k) = (self.any_realm(), self.roll(self.open.len() as u64) as usize);
            let window = self.open.values_mut().nth(k).expect("an open window");
            // The star systems are always in range: no picture may lack one ([`STAR_SYSTEMS`]).
            if !window.unseen.remove(&realm) & !STAR_SYSTEMS.contains(&realm) {
                window.unseen.insert(realm);
            }
        }
        if parks & calm & (self.line != Line::Apart) {
            let realm = ship(10 + self.roll(8));
            let place = self.places.get_mut(&realm).expect("a hull");
            place.moves = !place.moves;
            place.vel = DVec3::new(0.0, 150.0, 0.0) * f64::from(u8::from(place.moves));
            place.turned = true;
        }
        if stops & (self.line == Line::Bad) {
            let (realm, wakes) = (self.any_realm(), at + 10 + self.roll(50));
            self.stops(realm, wakes);
        }
        // A pause begins when the orchestrator was not heard for seconds, so nobody crossed in the last ones.
        let settled = at >= self.crossed_at + HOLD;
        if (self.line == Line::Pauses) & (at >= self.out_again) & settled {
            self.goes_out(at);
        }
    }

    /// The row of `child` as its parent states it for tick `at`.
    fn row(&self, child: RealmId, at: u64) -> RealmSnap {
        let place = &self.places[&child];
        let parent = place.parent.expect("a child has a parent");
        RealmSnap {
            realm: child,
            frame: frame_in(child),
            pose: StampedPose {
                vel: place.vel,
                ..StampedPose::at_rest(frame_in(parent), place.here(at), UniverseTick(at))
            },
        }
    }

    /// The hop of a window that asks about `child`.
    fn hop(&self, child: RealmId, at: u64) -> Box<HopRow> {
        let pose = self.row(child, at).pose;
        let placement = FramePlacement {
            origin_cell: pose.pos.cell(),
            origin: pose.pos.offset(),
            velocity: pose.vel,
            ..FramePlacement::identity()
        };
        Box::new(HopRow { child, placement })
    }

    fn children(&self, of: RealmId) -> Vec<RealmId> {
        let own = self.places.iter().filter(|(_, p)| p.parent == Some(of));
        own.map(|(realm, _)| *realm).collect()
    }

    /// The look of `realm`: its number is its size. A planet with a solved ground states the ground's digest.
    fn look(&self, realm: RealmId) -> BodyStmt {
        let place = &self.places[&realm];
        if let (Some(ground), RealmId::Planet(seed)) = (place.ground, realm) {
            return BodyStmt::SelfLook {
                bag: planet_look_bag(seed, GROUND_R_M, [seed, ground]),
            };
        }
        let r = 1.0e3 + place.look as f64;
        BodyStmt::SelfLook {
            bag: vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r }),
        }
    }

    /// The charter of the number `said`.
    fn charter(said: u64) -> BodyStmt {
        let read = vd_core::look::charter_of_bag(&planet_charter_bag());
        let mut charter = read.expect("a charter's own bag").expect("a charter");
        charter.t_eq_mk += said as u32;
        BodyStmt::Charter {
            bag: vd_core::look::charter_bag(&charter),
        }
    }

    /// Whether the computer of `realm` runs at tick `at`.
    fn speaks(&self, realm: RealmId, at: u64) -> bool {
        !self.places[&realm].sleeps.contains(&at)
    }

    /// What `child`'s computer says about itself and its own children, sealed, as its parent forwards it, with the
    /// stamp `stamp` on each statement.
    fn relayed(
        &self,
        window: WindowId,
        child: RealmId,
        at: u64,
        stamp: UniverseTick,
    ) -> ShardToGateway {
        let own = self.children(child);
        let rows = own.iter().map(|c| self.row(*c, at));
        let level = RelayedStatement::Level {
            at: stamp,
            rows: rows
                .map(|mut row| {
                    row.pose.universe_tick = stamp;
                    row
                })
                .collect(),
        };
        let body = |subject: RealmId, stmt: BodyStmt| RelayedStatement::Body {
            subject,
            stmt,
            authored_at: stamp,
        };
        let charters = own.iter().filter_map(|c| {
            let said = self.places[c].charter?;
            Some(body(*c, Story::charter(said)))
        });
        let said = [level, body(child, self.look(child))];
        let statements: Vec<RelayedStatement> = said.into_iter().chain(charters).collect();
        let running = own.iter().filter(|c| self.speaks(**c, at));
        let interior = running.map(|c| InteriorRelay {
            child: *c,
            child_fence: Fence(1),
            own: seal_relay_statements(&[body(*c, self.look(*c))]),
        });
        ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window,
            child,
            child_fence: Fence(1),
            statements: seal_relay_statements(&statements),
            interior: interior.collect(),
        }
    }

    /// Hear what the gateway sent in the tick before: the windows that it opened, asserted again and closed.
    fn hear(&mut self, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        let computers: BTreeSet<NodeId> = self.places.values().map(|p| p.node).collect();
        for (node, _, bytes) in sent.iter().filter(|(node, ..)| computers.contains(node)) {
            match postcard::from_bytes::<GatewayToShard>(bytes) {
                Ok(GatewayToShard::WindowOpen {
                    window,
                    scope,
                    static_held,
                }) => {
                    let fresh = Open {
                        node: *node,
                        scope,
                        holds: None,
                        unseen: BTreeSet::new(),
                        is_due: true,
                        members: BTreeSet::new(),
                        bodies: BTreeMap::new(),
                        relays: BTreeMap::new(),
                    };
                    let open = self.open.entry(window).or_insert(fresh);
                    // A keep-alive serves the bodies, the list and the relays again, and the still rows where the gateway
                    // holds others.
                    open.holds = static_held;
                    open.is_due = true;
                    open.bodies.clear();
                    open.relays.clear();
                }
                Ok(GatewayToShard::WindowClose { window }) => {
                    self.open.remove(&window);
                }
                _ => {}
            }
        }
    }

    /// Everything that the gateway hears in tick `at`, with what the computers say in it.
    fn say(&mut self, at: u64) -> Vec<Inbound> {
        let windows: Vec<WindowId> = self.open.keys().copied().collect();
        for id in windows {
            let node = self.open[&id].node;
            let author = self.places.iter().find(|(_, place)| place.node == node);
            let author = *author.expect("a computer of the story").0;
            if self.speaks(author, at) {
                self.say_at(id, author, at);
            }
        }
        let on_the_way = std::mem::take(&mut self.on_the_way);
        let (due, later): (Vec<Word>, Vec<Word>) =
            on_the_way.into_iter().partition(|word| word.at <= at);
        self.on_the_way = later;
        due.into_iter().map(|word| self.comes(word)).collect()
    }

    /// The gateway hears `word` now.
    fn comes(&mut self, word: Word) -> Inbound {
        let heard = self.heard.entry(word.window).or_default();
        match word.tells {
            Tells::Range(added, removed) => {
                heard.in_range.extend(added);
                heard.in_range.retain(|realm| !removed.contains(realm));
            }
            Tells::Still => heard.is_served = true,
            Tells::Other => {}
        }
        word.message
    }

    /// What `author` says at the window `id` in tick `at`, in the order of a shard's tick: its level on one lane; on the
    /// other one what its children say, who is in range, the looks and the charters, and last who stands still.
    fn say_at(&mut self, id: WindowId, author: RealmId, at: u64) {
        let mut open = self.open.remove(&id).expect("an open window");
        let children = self.children(author);
        let place = &self.places[&author];
        let (own_look, comes) = (place.look, at + place.lag + place.apart);
        let (level_comes, node) = (at + place.lag, open.node);
        let all: BTreeSet<RealmId> = children.iter().copied().collect();
        // A hull that crossed is no child of this author any more: its window has no hop, and closes soon.
        let asked = match open.scope {
            WindowScope::Child(child) => Some(child).filter(|child| all.contains(child)),
            WindowScope::Occupants => None,
        };
        let hop = asked.map(|child| self.hop(child, at));
        let moves = |child: &&RealmId| self.places[*child].moves;
        let (moving, still): (Vec<&RealmId>, Vec<&RealmId>) = children.iter().partition(moves);
        let rows: Vec<RealmSnap> = moving.iter().map(|c| self.row(**c, at)).collect();
        let mut words: Vec<(ShardToGateway, Tells)> = Vec::new();
        for child in children.iter().filter(|c| self.speaks(**c, at)) {
            // A statement is compared without its tick: a child that nothing changes says it again at the beat alone.
            let said = self.relayed(id, *child, at, UniverseTick(0));
            let said = postcard::to_allocvec(&said).expect("a relay encodes");
            let said = vd_sim::stub::relay::statement_digest(&said);
            if open.relays.insert(*child, said) != Some(said) {
                words.push((self.relayed(id, *child, at, UniverseTick(at)), Tells::Other));
            }
        }
        let seen: BTreeSet<RealmId> = all.difference(&open.unseen).copied().collect();
        let is_due = std::mem::replace(&mut open.is_due, false);
        if is_due | (seen != open.members) {
            let known = |realm: &&RealmId| !is_due & open.members.contains(*realm);
            let added: Vec<RealmId> = seen.iter().filter(|r| !known(r)).copied().collect();
            let removed: Vec<RealmId> = open.members.difference(&seen).copied().collect();
            let list = ShardToGateway::WindowMembership {
                window: id,
                added: added.clone(),
                removed: removed.clone(),
            };
            words.push((list, Tells::Range(added, removed)));
            open.members = seen;
        }
        let charters = children.iter().filter_map(|c| {
            let said = self.places[c].charter?;
            Some((*c, said, Story::charter(said)))
        });
        let own_look = (author, own_look, self.look(author));
        for (subject, said, stmt) in std::iter::once(own_look).chain(charters) {
            if open.bodies.insert(subject, said) != Some(said) {
                let look = ShardToGateway::WindowBody {
                    realm_fence: Fence(1),
                    window: id,
                    subject,
                    stmt,
                    authored_at: UniverseTick(at),
                };
                words.push((look, Tells::Other));
            }
        }
        // Who stands still in range, and the child that the window is for. In no order that the gateway keeps: the digest
        // is of the rows as they are said.
        let is_told =
            |child: &&&RealmId| open.members.contains(**child) | (asked == Some(***child));
        let still = still.iter().rev().filter(is_told);
        let still: Vec<RealmSnap> = still.map(|c| self.row(**c, 0)).collect();
        let encoded = postcard::to_allocvec(&still).expect("rows encode");
        let digest = Some(vd_sim::stub::relay::statement_digest(&encoded));
        if digest != open.holds {
            open.holds = digest;
            self.rosters += u64::from(!still.is_empty());
            let rows = ShardToGateway::WindowStaticRows {
                realm_fence: Fence(1),
                window: id,
                authored_at: UniverseTick(at),
                rows: still,
            };
            words.push((rows, Tells::Still));
        }
        self.frame(level_comes, at, id, node, hop, rows);
        let words = words.into_iter().map(|(message, tells)| Word {
            at: comes,
            message: wire(node, MsgClass::Control, &message),
            window: id,
            tells,
        });
        self.on_the_way.extend(words);
        self.open.insert(id, open);
    }

    /// Send the frame of tick `at` as the line carries it: whole in the tick `comes`, or on a bad line lost, late or in two
    /// parts.
    fn frame(
        &mut self,
        comes: u64,
        at: u64,
        window: WindowId,
        node: NodeId,
        hop: Option<Box<HopRow>>,
        rows: Vec<RealmSnap>,
    ) {
        let bad = self.line == Line::Bad;
        let parts = 1 + u32::from((self.roll(4) == 0) & bad);
        let share = rows.len().div_ceil(parts as usize);
        for part in 0..parts {
            let own = rows.iter().skip(part as usize * share).take(share);
            let message = ShardToGateway::WindowFramePart {
                realm_fence: Fence(1),
                window,
                at: UniverseTick(at),
                part,
                parts,
                hop: hop.clone(),
                rows: own.copied().collect(),
            };
            let message = wire(node, MsgClass::RealmSnapshot, &message);
            let (fate, wait) = (self.roll(12), 1 + self.roll(3));
            let late = u64::from((fate == 1) & bad) * wait;
            if (fate != 0) | !bad {
                self.on_the_way.push(Word {
                    at: comes + late,
                    message,
                    window,
                    tells: Tells::Other,
                });
            }
        }
    }

    /// Run tick `at` and give what the gateway sent.
    pub(super) fn tick(&mut self, rig: &mut Rig, at: u64) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        self.tick_with(rig, at, Vec::new())
    }

    /// Run tick `at` with what somebody beside the story says in it, and give what the gateway sent.
    pub(super) fn tick_with(
        &mut self,
        rig: &mut Rig,
        at: u64,
        beside: Vec<Inbound>,
    ) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        self.live(rig, at);
        self.past.insert(at, self.places.clone());
        self.past.remove(&at.wrapping_sub(REMEMBERED));
        let mut inbound = self.say(at);
        inbound.extend(beside);
        let mut clock = rig.world.resource_mut::<ClockSample>();
        (clock.local_tick, clock.universe_tick) = (TickId(at), UniverseTick(at));
        let sent = rig.tick(inbound);
        self.hear(&sent);
        sent
    }
}
