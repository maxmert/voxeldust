//! ★ A STORY OF MANY COMPUTERS AGAINST ONE GATEWAY (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): the rig of
//! the gates that read what each client was told.
//!
//! The story plays the computers of a small world: a galaxy of two star systems, planets, a moon, parked and flying
//! hulls. It answers each window that the gateway opens and states each realm's frame at each tick. A fixed draw lets
//! things happen: a look or a charter changes; a hull crosses between the two star systems with its pilot aboard; a
//! walker boards a hull and comes back. On a calm line ([`Line::Calm`]) a verdict also names a child or lets go of it,
//! and a hull parks or flies off. On a late line ([`Line::Late`]) the same happens, and each computer is heard some
//! ticks late, so a picture stands at a tick that some windows have left behind. On a bad line ([`Line::Bad`]) a frame
//! is lost, comes late or comes in parts, and a computer stops for a while. In a script ([`Line::Script`]) nothing
//! happens but what the test does.
//!
//! The story remembers the world of the last ticks ([`Story::stood`]), so a gate can hold a picture against the world
//! itself and not against what the gateway made of it.
//!
//! **Example.** Two players fly aboard one hull: they share each fold, and one of them is told the same picture as the
//! other. Beside them a walker on the third planet boards a hull, and the walker's picture turns to the hull's frame.

use super::*;
use vd_core::frame::FramePlacement;
use vd_wire::session_flow::{HopRow, seal_relay_statements};

/// The keep-alive beat of a story, in ticks: short, so a story of some hundred ticks holds many beats.
pub(super) const BEAT: u64 = 5;

const UNIVERSE: RealmId = RealmId::Universe;
const GALAXY: RealmId = RealmId::Galaxy(1);
pub(super) const NEAR: RealmId = RealmId::System(7);
const FAR: RealmId = RealmId::System(8);
pub(super) const THIRD: RealmId = RealmId::Planet(3);

/// What the messages of a story go through, and with it what may happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Line {
    /// Each frame comes whole and in its tick; the verdicts and the parked hulls change.
    Calm,
    /// As the calm line, with each computer heard nought to two ticks late, each one always by the same number.
    Late,
    /// Frames are lost, late or cut in two; computers stop; the verdicts and the parked hulls stand.
    Bad,
    /// Nothing happens by itself: the test moves the world.
    Script,
}

/// The radius of a planet with a solved ground, in metres: 1 216 nodes of 8 192 m along a cube's face. The terrain cuts a
/// stated radius to whole nodes, so an eye over a round one stands some ten kilometres higher than the test says.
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
    /// The tick at which its computer speaks again; a computer that runs has a tick in the past.
    wakes: u64,
    /// How many ticks late its computer is heard.
    lag: u64,
    /// The number of its solved ground; none for a realm with no ground.
    pub(super) ground: Option<u64>,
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
    /// The digest of the still rows that the gateway says it holds.
    holds: Option<u64>,
    /// The children that this window's verdict leaves out.
    unseen: BTreeSet<RealmId>,
    members: BTreeSet<RealmId>,
    bodies: BTreeMap<RealmId, u64>,
    relays: BTreeMap<RealmId, u64>,
}

/// The world, its players and what is still on its way.
pub(super) struct Story {
    draw: u64,
    line: Line,
    places: BTreeMap<RealmId, Place>,
    open: BTreeMap<WindowId, Open>,
    /// The messages that come later, each with its tick.
    late: Vec<(u64, Inbound)>,
    /// The players: each one's client and the realm that it stands in.
    pub(super) players: Vec<(NodeId, RealmId)>,
    /// The subscriptions that a crossing leaves behind, each with the tick at which it ends.
    leaving: Vec<(u64, NodeId, NodeId)>,
    /// How often a computer said its still rows.
    pub(super) rosters: u64,
    /// The world of the last ticks, by tick ([`Story::stood`]).
    past: BTreeMap<u64, BTreeMap<RealmId, Place>>,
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
                wakes: 0,
                lag: 0,
                ground: None,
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
            late: Vec::new(),
            players: clients.zip(stands).collect(),
            leaving: Vec::new(),
            rosters: 0,
            past: BTreeMap::new(),
        };
        let realms: Vec<RealmId> = story.places.keys().copied().collect();
        for realm in realms.into_iter().filter(|_| line == Line::Late) {
            let lag = story.roll(3);
            story.lags(realm, lag);
        }
        let mut rig = Rig::new();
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

    /// The computer of `realm` is heard `lag` ticks late from now on.
    pub(super) fn lags(&mut self, realm: RealmId, lag: u64) {
        self.places.get_mut(&realm).expect("a realm").lag = lag;
    }

    /// The computer of `realm` says nothing before tick `until`.
    pub(super) fn stops(&mut self, realm: RealmId, until: u64) {
        self.places.get_mut(&realm).expect("a realm").wakes = until;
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
        (session.home_shard, session.lineage) = (Some(node), lineage);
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
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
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
        if hull_crosses {
            // The second hull crosses to the other star system, with its pilot aboard.
            let place = self.places.get_mut(&ship(2)).expect("a hull");
            place.parent = Some(if place.parent == Some(NEAR) {
                FAR
            } else {
                NEAR
            });
            let (client, realm) = self.players[2];
            self.stand(rig, at, client, realm);
        }
        if walker_crosses {
            // The walker boards the fourth hull, or steps out on the third planet.
            let (client, realm) = self.players[3];
            let next = if realm == THIRD { ship(4) } else { THIRD };
            self.stand(rig, at, client, next);
        }
        // What only some kinds of line know.
        let (names, parks, stops) = (self.roll(6) == 0, self.roll(16) == 0, self.roll(32) == 0);
        let calm = (self.line != Line::Bad) & !self.open.is_empty();
        if names & calm {
            let (realm, k) = (self.any_realm(), self.roll(self.open.len() as u64) as usize);
            let window = self.open.values_mut().nth(k).expect("an open window");
            if !window.unseen.remove(&realm) {
                window.unseen.insert(realm);
            }
        }
        if parks & calm {
            let realm = ship(10 + self.roll(8));
            let place = self.places.get_mut(&realm).expect("a hull");
            place.moves = !place.moves;
            place.vel = DVec3::new(0.0, 150.0, 0.0) * f64::from(u8::from(place.moves));
        }
        if stops & (self.line == Line::Bad) {
            let (realm, wakes) = (self.any_realm(), at + 10 + self.roll(50));
            self.stops(realm, wakes);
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
        self.places[&realm].wakes <= at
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
                        members: BTreeSet::new(),
                        bodies: BTreeMap::new(),
                        relays: BTreeMap::new(),
                    };
                    let open = self.open.entry(window).or_insert(fresh);
                    // A keep-alive serves the bodies and the relays again, and the still rows where the gateway holds
                    // others.
                    open.holds = static_held;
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

    /// Everything that the computers say in tick `at`.
    fn say(&mut self, at: u64) -> Vec<Inbound> {
        let late = std::mem::take(&mut self.late);
        let (due, later): (Vec<_>, Vec<_>) = late.into_iter().partition(|(tick, _)| *tick <= at);
        self.late = later;
        let mut out: Vec<Inbound> = due.into_iter().map(|(_, message)| message).collect();
        let windows: Vec<WindowId> = self.open.keys().copied().collect();
        for id in windows {
            let node = self.open[&id].node;
            let author = self.places.iter().find(|(_, place)| place.node == node);
            let (author, place) = author.expect("a computer of the story");
            let (author, lag) = (*author, place.lag);
            if self.speaks(author, at) {
                let mut own = Vec::new();
                self.say_at(&mut own, id, author, at);
                let (now, later) = if lag == 0 {
                    (own, Vec::new())
                } else {
                    (Vec::new(), own)
                };
                out.extend(now);
                self.late.extend(later.into_iter().map(|m| (at + lag, m)));
            }
        }
        out
    }

    /// What `author` says at the window `id` in tick `at`: the verdict and the still rows before the frame, then the
    /// looks, the charters and what its children say.
    fn say_at(&mut self, out: &mut Vec<Inbound>, id: WindowId, author: RealmId, at: u64) {
        let mut open = self.open.remove(&id).expect("an open window");
        let (node, children) = (open.node, self.children(author));
        let control = |message: &ShardToGateway| wire(node, MsgClass::Control, message);
        let all: BTreeSet<RealmId> = children.iter().copied().collect();
        let seen: BTreeSet<RealmId> = all.difference(&open.unseen).copied().collect();
        if seen != open.members {
            out.push(control(&ShardToGateway::WindowMembership {
                window: id,
                added: seen.difference(&open.members).copied().collect(),
                removed: open.members.difference(&seen).copied().collect(),
            }));
            open.members = seen;
        }
        let (moving, still): (Vec<RealmId>, Vec<RealmId>) =
            children.iter().partition(|c| self.places[*c].moves);
        // In no order that the gateway keeps: the digest is of the rows as they are said.
        let still: Vec<RealmSnap> = still.iter().rev().map(|c| self.row(*c, 0)).collect();
        let encoded = postcard::to_allocvec(&still).expect("rows encode");
        let digest = vd_sim::stub::relay::statement_digest(&encoded);
        let digest = (!still.is_empty()).then_some(digest);
        if digest != open.holds {
            (open.holds, self.rosters) = (digest, self.rosters + 1);
            out.push(control(&ShardToGateway::WindowStaticRows {
                realm_fence: Fence(1),
                window: id,
                authored_at: UniverseTick(at),
                rows: still,
            }));
        }
        // A hull that crossed is no child of this author any more: its window has no hop, and closes soon.
        let asked = match open.scope {
            WindowScope::Child(child) => Some(child).filter(|child| all.contains(child)),
            WindowScope::Occupants => None,
        };
        let hop = asked.map(|child| self.hop(child, at));
        let rows: Vec<RealmSnap> = moving.iter().map(|c| self.row(*c, at)).collect();
        self.frame(out, at, id, node, hop, rows);
        let charters = children.iter().filter_map(|c| {
            let said = self.places[c].charter?;
            Some((*c, said, Story::charter(said)))
        });
        let own_look = (author, self.places[&author].look, self.look(author));
        for (subject, said, stmt) in std::iter::once(own_look).chain(charters) {
            if open.bodies.insert(subject, said) != Some(said) {
                out.push(control(&ShardToGateway::WindowBody {
                    realm_fence: Fence(1),
                    window: id,
                    subject,
                    stmt,
                    authored_at: UniverseTick(at),
                }));
            }
        }
        for child in children.iter().filter(|c| self.speaks(**c, at)) {
            // A statement is compared without its tick: a child that nothing changes says it again at the beat alone.
            let said = self.relayed(id, *child, at, UniverseTick(0));
            let said = postcard::to_allocvec(&said).expect("a relay encodes");
            let said = vd_sim::stub::relay::statement_digest(&said);
            if open.relays.insert(*child, said) != Some(said) {
                out.push(control(&self.relayed(id, *child, at, UniverseTick(at))));
            }
        }
        self.open.insert(id, open);
    }

    /// Send one frame as the line carries it: whole, or on a bad line lost, late or in two parts.
    fn frame(
        &mut self,
        out: &mut Vec<Inbound>,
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
            match fate {
                0 if bad => {}
                1 if bad => self.late.push((at + wait, message)),
                _ => out.push(message),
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
