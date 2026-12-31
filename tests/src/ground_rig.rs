//! ★ THE GROUND RIG (the physics track's F8-15d, ruling PH83; the step 1 plan's §3.122): a planet whose solved ground
//! goes to its players through the parts that the game runs: the planet's shard with its two ships, the star system's
//! shard that states the planet's charter, the gateway with its cache, and the network between them.
//!
//! Two gates run it, each over another [`Ground`]:
//! - G-GROUND-ARRIVES (`tests/tests/ground_arrives_e2e.rs`) states a ground of its own, in small messages, and tells
//!   the story of a long evening: cut cables, late words, a computer that starts again.
//! - G-GROUND-JOINED (vd-bins, `fine_source/tests/joined.rs`) gives the shard THE GAME'S OWN PROVIDER over the game's
//!   own artifact source. It stands there because both are the shard program's, and nothing may depend on a bin.
//!
//! WHY TWO. Each side of the way has its own tests, and each of them plays the other side. A review of F8-15d found
//! that the provider sent all the levels of a tile in one record, and that the gateway files a record as one level: no
//! player would have got the near ground, and every test was green. Only a gate that joins the two can see that.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use vd_connection_plane::gateway::GatewayStats;
use vd_core::geometry::{AoiConfig, Boundary, ContainmentBand, ParentCentre, RealmRegion};
use vd_core::glam::DVec3;
use vd_core::ground_place::GroundTile;
use vd_core::ids::{AccountId, EntityId, NodeId};
use vd_core::look::{BodyCharter, CHARTER_FLAG_SOLID_SURFACE, SurfaceStmt, charter_bag};
use vd_core::pose::{FrameRef, LatticePos, RealmId, Tier};
use vd_harness::client::ScriptedClient;
use vd_harness::fabric::{FaultFabric, LinkPolicy};
use vd_harness::topology::{Topology, TraceEvent};
use vd_sim::io::{Bytes, waiting_weight};
use vd_sim::runtime::OutboundStagingCap;
use vd_sim::stub::artifact_ship::{ArtifactSource, ArtifactWants, TileSource};
use vd_sim::stub::fine_ship::{FineSource, FineTiles};
use vd_sim::stub::{ChildCharters, StubConfig};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::place::PlaceRules;
use vd_terrain::sea_wind::SeaWind;
use vd_terrain::{BodyDefinition, BodyFacts};

use crate::rigs::{PLANET, SYSTEM, TICK_S, metres, report, world_of};
use crate::{
    DEST, GATEWAY, SHARD, p1_client, p2_cluster_planet_in_system, plant_regions,
    set_shard_subject_offset, start_gateway,
};

/// The planet's seed, its gravity and its density, as its realm and its star system state them.
const SEED: u64 = 7;
const GRAVITY_MM_S2: u32 = 330;
const DENSITY_KGM3: u32 = 3_344;
/// Its nodes along a face, and so its radius, metres: 96 tiles of the 128 m level and 6 144 of the 16 m level.
pub const NODES: u32 = 32;
pub const RADIUS_M: f64 = NODES as f64 * 8_192.0 * 2.0 / std::f64::consts::PI;

/// ★ THE CLUSTER'S BEAT, in ticks: half a second at the gateway, and at the shards too, as the game's launchers set it.
/// (The rigs' own shards have a beat of 4 ticks. A view would then count for 9 ticks there, and the gateway says it
/// once in 10.)
const BEAT: u64 = 10;

/// How many places of the planet the players go to.
const PLACES: usize = 18;

/// How many players the gateway takes at one time.
const MOST_PLAYERS: usize = 8;

/// ★ FOR HOW MANY SECONDS NOTHING MAY COME while a ground is not whole ([`Rig::arrives`]). MEASURED: five over a cable
/// that loses every third message, while the ground of a new place is asked for, and less than one in two hundred
/// evenings.
const STILL_S: u32 = 10;

/// For how many seconds a ground may come at all: more than seven times the longest one that was measured.
const MOST_S: u32 = 600;

/// ★ PLACE `k` OF THE EVENING, by its direction from the planet's centre: the places lie along a spiral from one pole
/// to the other, 46 degrees from each other at the least, so the ground round one player's feet is new to a player who
/// stood at the others.
fn place(k: usize) -> DVec3 {
    let up = 1.0 - (2 * k + 1) as f64 / PLACES as f64;
    let turn = k as f64 * std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let level = (1.0 - up * up).sqrt();
    DVec3::new(level * turn.cos(), level * turn.sin(), up)
}

/// The places of an evening, one after the other.
pub fn places() -> impl Iterator<Item = DVec3> {
    (0..PLACES).map(place)
}

/// The planet's body, as its star system's charter states it.
#[must_use]
pub fn planet_body() -> BodyDefinition {
    let facts = BodyFacts::new(GRAVITY_MM_S2, DENSITY_KGM3);
    BodyDefinition::from_seed(SEED, RADIUS_M, facts).expect("a body")
}

/// An even climate, four seasons long: no wind and no cloud, and warmth, light and rain enough for the plants' laws to
/// be read. Every column is whole, so its record reads back.
#[must_use]
pub fn even_climate() -> SeaWind {
    let (rows, cells) = (4, 32);
    let seasons = 4 * cells;
    SeaWind {
        rows,
        east_cms: vec![0; cells],
        north_cms: vec![0; cells],
        speed_cms: vec![0; cells],
        seasons: 4,
        cover: vec![0; seasons],
        season_east_cms: vec![0; seasons],
        season_north_cms: vec![0; seasons],
        synoptic_m: 0,
        season_base_m: vec![0; seasons],
        season_spread_m: vec![0; seasons],
        season_depth_m: vec![0; seasons],
        season_top_spread_m: vec![0; seasons],
        season_t_k: vec![110; seasons],
        season_sun_w_m2: vec![200; seasons],
        rh: vec![128; cells],
        season_rain_share: vec![64; seasons],
        season_pet_share: vec![64; seasons],
        season_adiabatic: vec![255; seasons],
    }
}

/// How many mean levels a tile of the fine level `level` has, its raster among them.
#[must_use]
pub fn levels_of(level: u8) -> u8 {
    FineLevel::from_id(level).map_or(0, |level| level.mean_levels() as u8 + 1)
}

/// ★ THE GROUND THAT A GATE GIVES TO THE PLANET'S SHARD, and what a client must get of it, each message as the client
/// gets it. (The same question has the same answer at any time, so the rig asks each one once; but for the stream,
/// which can say more after a while: [`Rig::says_more`].)
pub trait Ground {
    /// The sources of the two ships at a planet's computer that has just started.
    fn computer(&self) -> (Box<dyn TileSource>, Box<dyn FineTiles>);
    /// The planet's lowest and highest ground over the radius and its sea, metres, as the head states them; and how
    /// many levels the pyramid has.
    fn band(&self) -> ((i32, i32, i16), u32);
    /// The lowest and the highest ground that a client draws anywhere, metres over the radius.
    fn drawn_m(&self) -> (f64, f64);
    /// Every part of the stream after the head.
    fn stream(&self) -> Vec<Bytes>;
    /// One of the artifact's own tiles.
    fn rows(&self, tile: GroundTile) -> Vec<Bytes>;
    /// A fine tile's ground from the mean level `need` up.
    fn ground(&self, tile: GroundTile, need: u8) -> Vec<Bytes>;
    /// A 16 m tile's plants.
    fn plants(&self, tile: GroundTile) -> Vec<Bytes>;
    /// The far record.
    fn far(&self) -> Vec<Bytes>;
}

/// The planet in its star system: its realm reaches farther than its surface, so a player on the ground is inside it.
fn forest() -> Vec<RealmRegion> {
    let band = ContainmentBand::for_containment_velocity_safe(2.0, 2.0, 2.0, TICK_S, 1.0);
    let band = band.expect("a containment band");
    let root = RealmId::System(1);
    let region = |realm, frame, (at_m, tier), (bound_m, look_m): (f64, f64), parent| RealmRegion {
        realm,
        center: ParentCentre::authored(LatticePos::from_metres(at_m, tier)),
        frame,
        shape: Boundary::Shell { r: bound_m },
        look: Some(Boundary::Shell { r: look_m }),
        band,
        aoi: AoiConfig::for_velocity_safe(bound_m, 2.0, 3.0, 100.0, TICK_S, 20, 0.0)
            .expect("an interest band"),
        parent,
    };
    let system = FrameRef::SystemSpace { system_seed: 7 };
    let planet = FrameRef::PlanetCentered { planet_seed: SEED };
    let away = DVec3::new(1.0e9, 0.0, 0.0);
    vec![
        region(
            root,
            FrameRef::SystemSpace { system_seed: 1 },
            (DVec3::ZERO, Tier::Galaxy),
            (1.0e12, 1.0e12),
            None,
        ),
        region(
            SYSTEM,
            system,
            (DVec3::ZERO, Tier::Galaxy),
            (1.0e10, 1.0e10),
            Some(root),
        ),
        region(
            PLANET,
            planet,
            (away, system.tier()),
            (4.0 * RADIUS_M, RADIUS_M),
            Some(SYSTEM),
        ),
    ]
}

/// What the star system states about the planet.
fn charter() -> Vec<u8> {
    charter_bag(&BodyCharter {
        gravity_mm_s2: GRAVITY_MM_S2,
        bulk_density_kgm3: DENSITY_KGM3,
        escape_velocity_mps: 330,
        insolation_q12: 4_096,
        t_eq_mk: 255_000,
        t_surface_mk: None,
        bond_albedo_q12: 1_200,
        mu_q8: None,
        scale_height_m: None,
        p_surf_pa: None,
        tau_vis_q12: None,
        tau_ir_q12: None,
        day_s: None,
        obliquity_cos_q1024: None,
        water_km3: None,
        sea_offset_mm: None,
        elastic_thickness_m: None,
        ecc_q16: 0,
        year_s: 34_766_100,
        flags: CHARTER_FLAG_SOLID_SURFACE,
        gm_m3_s2: 9_190_000_000,
    })
}

/// ★ THE RIG: the orchestrator, the gateway, the planet's shard with its solved ground, the star system's shard, and
/// the players' clients.
pub struct Rig<G: Ground> {
    pub topo: Topology,
    pub fabric: FaultFabric,
    pub ground: G,
    body: BodyDefinition,
    rules: PlaceRules,
    /// The planet's lowest and highest ground over the radius and its sea, metres, as the head states them.
    band: (i32, i32, i16),
    /// Each client, and where its player was put last; and how many players ever logged in.
    pub clients: BTreeMap<NodeId, DVec3>,
    joined: u64,
    /// Every head that the planet's computers stated.
    heads: BTreeSet<Vec<u8>>,
    /// What the ground gave, by the question.
    known: RefCell<BTreeMap<Question, Vec<Bytes>>>,
}

/// What the rig asks its ground: which messages, for which tile, from which mean level up.
type Question = (Part, GroundTile, u8);

/// The messages, each once.
fn distinct(came: &[Vec<u8>]) -> BTreeSet<&[u8]> {
    came.iter().map(Vec::as_slice).collect()
}

/// The kinds of messages that a ground has.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Part {
    Stream,
    Rows,
    Ground,
    Plants,
    Far,
}

/// How long a view of a ground is on the line, about (bytes): what a gateway says to a planet's computer.
const A_VIEW: usize = 70;

/// The tile of a question that names none.
const NO_TILE: GroundTile = (0, 0, 0, 0);

impl<G: Ground> Rig<G> {
    /// The cluster is up, the planet states its solved ground, and nobody plays.
    pub fn new(seed: u64, ground: G) -> Rig<G> {
        Rig::beside(seed, ground, BEAT)
    }

    /// The same, with a planet's computer whose own beat is `beat` ticks.
    pub fn beside(seed: u64, ground: G, beat: u64) -> Rig<G> {
        // (Each lane of a link keeps its order, as the shipped network's streams do.)
        let fabric = FaultFabric::with_lane_order(seed, 2);
        let mut topo = p2_cluster_planet_in_system(&fabric, MOST_PLAYERS);
        let holds = |topo: &mut Topology, node, realm| {
            let held = &report(&topo.inspect_all(), node).held_realms.clone();
            held.iter().any(|(held, _)| *held == realm)
        };
        let up = (0..200).find(|_| {
            topo.step();
            holds(&mut topo, SHARD, PLANET) && holds(&mut topo, DEST, SYSTEM)
        });
        assert!(up.is_some(), "the planet's and the system's shard are up");
        for (node, beat) in [(SHARD, beat), (DEST, BEAT)] {
            plant_regions(&mut topo, node, forest(), BTreeMap::new());
            let mut config = world_of(&mut topo, node).resource_mut::<StubConfig>();
            config.realm_recheck_interval = beat;
        }
        let charters = ChildCharters(BTreeMap::from([(PLANET, charter())]));
        world_of(&mut topo, DEST).insert_resource(charters);
        let mut config = world_of(&mut topo, SHARD).resource_mut::<StubConfig>();
        config.surface = Some(SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: SEED },
            generator: 7,
        });
        config.sea_mm = Some(0);
        let body = planet_body();
        let (band, levels) = ground.band();
        let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
        let rules = PlaceRules::of(&body, band, levels, pixel_rad).expect("a macro lattice");
        let mut rig = Rig {
            topo,
            fabric,
            ground,
            body,
            rules,
            band,
            clients: BTreeMap::new(),
            joined: 0,
            heads: BTreeSet::new(),
            known: RefCell::default(),
        };
        rig.computer_starts();
        rig
    }

    /// The planet's computer starts: it has the ground, and knows nothing of what it sent before.
    pub fn computer_starts(&mut self) {
        let (tiles, fine) = self.ground.computer();
        self.heads.insert(tiles.head().to_vec());
        let world = world_of(&mut self.topo, SHARD);
        world.resource_mut::<StubConfig>().artifact = Some(tiles.digest());
        world.insert_resource(ArtifactWants::default());
        world.insert_resource(vd_sim::stub::fine_ship::OpenGround::default());
        world.insert_resource(ArtifactSource(Some(tiles)));
        world.insert_resource(FineSource(Some(fine)));
    }

    /// ★ THE PLANET'S COMPUTER HAS MORE TO SAY about the ground that it states already, and says it with a newer
    /// source: its climate was still being computed, for example, and is known now.
    pub fn says_more(&mut self, tiles: Box<dyn TileSource>) {
        self.heads.insert(tiles.head().to_vec());
        world_of(&mut self.topo, SHARD).insert_resource(ArtifactSource(Some(tiles)));
        self.known.borrow_mut().remove(&(Part::Stream, NO_TILE, 0));
    }

    /// The gateway's computer stops, and a new gateway starts under its number: it knows nobody, and every player has
    /// to log in again.
    pub fn gateway_starts(&mut self) {
        let shards = BTreeSet::from([SHARD, DEST]);
        start_gateway(&mut self.topo, &self.fabric, shards, MOST_PLAYERS);
        self.clients.clear();
    }

    /// The gateway's node has room for `views` views of a ground, for a computer that takes none; past that it throws the
    /// oldest ones away.
    pub fn has_room_for(&mut self, views: usize) {
        let bytes = views * waiting_weight(A_VIEW);
        world_of(&mut self.topo, GATEWAY).insert_resource(OutboundStagingCap { bytes });
    }

    /// How many words the gateway's node threw away in the last tick, because too many waited for one computer.
    #[must_use]
    pub fn threw_away(&self) -> u64 {
        let mut steps = self.topo.trace().iter().rev();
        let last = steps.find_map(|step| match step {
            TraceEvent::Stepped {
                node: GATEWAY,
                shed,
                ..
            } => Some(*shed),
            _ => None,
        });
        last.unwrap_or_default()
    }

    /// The player of `client` logs out.
    pub fn leaves(&mut self, client: NodeId) {
        self.client(client).send_bye();
        self.clients.remove(&client);
    }

    pub fn client(&mut self, client: NodeId) -> &mut ScriptedClient {
        let node = self.topo.node_mut(client).expect("a client");
        let node = node.as_any_mut().expect("a client opts into downcasting");
        node.downcast_mut().expect("a scripted client")
    }

    /// The point two metres over the highest ground in the direction `dir`.
    fn over(&self, dir: DVec3) -> DVec3 {
        dir.normalize() * (RADIUS_M + self.ground.drawn_m().1 + 2.0)
    }

    /// One more player logs in, and stands over `dir` as soon as it is in the game.
    pub fn joins(&mut self, dir: DVec3) -> NodeId {
        let k = self.joined;
        self.joined += 1;
        let client = NodeId(100 + k);
        let account = AccountId(1_000 + u128::from(k));
        let node = p1_client(&self.fabric, client, account, |_| None);
        self.topo.add_node(Box::new(node));
        let is_in = (0..200).find(|_| {
            self.topo.step();
            self.client(client).view.own_entity.is_some()
        });
        assert!(is_in.is_some(), "player {k} is in the game");
        self.stands(client, dir);
        client
    }

    /// The player of `client` stands over `dir` from now on.
    pub fn stands(&mut self, client: NodeId, dir: DVec3) {
        let (entity, at) = (self.entity(client), self.over(dir));
        let is_set = set_shard_subject_offset(&mut self.topo, SHARD, entity, at);
        assert!(is_set, "the planet's shard holds the player");
        self.clients.insert(client, at);
    }

    fn entity(&mut self, client: NodeId) -> EntityId {
        let own = self.client(client).view.own_entity;
        own.expect("a player in the game")
    }

    pub fn runs(&mut self, ticks: u64) {
        for _ in 0..ticks {
            self.topo.step();
        }
    }

    /// The link between the gateway and the planet's shard, both ways.
    pub fn link(&self, policy: LinkPolicy) {
        self.fabric.set_policy(SHARD, GATEWAY, policy);
        self.fabric.set_policy(GATEWAY, SHARD, policy);
    }

    /// ★ THE FINE TILES THAT A CLIENT NEEDS for an eye at `eye`, metres from the planet's centre, each with the finest
    /// mean level that it is needed at: by the exact call of the client, over the ground that it draws.
    #[must_use]
    pub fn fine_needs(&self, eye: DVec3) -> BTreeMap<GroundTile, u8> {
        let radial_m = eye.length();
        let dir = (eye / radial_m).to_array();
        let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
        let (low_m, high_m, sea_m) = self.band;
        let body = &self.body;
        let banded = body.with_fine_band_m(low_m, high_m, sea_m);
        let banded = banded.expect("a band");
        let lattice = body.macro_lattice().expect("a macro lattice");
        let relief_m = banded.ground_range_m().1;
        let mut needs = BTreeMap::new();
        for level in [FineLevel::L1, FineLevel::L2] {
            let under = self.under();
            let named = vd_terrain::artifact::fine_needs(
                level, &banded, &lattice, dir, radial_m, under, relief_m, pixel_rad,
            );
            assert!(!named.is_empty(), "the eye reads {level:?}");
            let tiles = named.into_iter();
            needs.extend(tiles.map(|((face, tx, ty), need)| ((level.id(), face, tx, ty), need)));
        }
        needs
    }

    /// The lowest and the highest ground under any eye, metres from the centre.
    fn under(&self) -> (f64, f64) {
        let (low_m, high_m) = self.ground.drawn_m();
        (RADIUS_M + low_m, RADIUS_M + high_m)
    }

    /// The ground's answer to `question`, from the memory where it was asked before.
    fn part(&self, question: Question) -> Vec<Bytes> {
        let known = self.known.borrow().get(&question).cloned();
        known.unwrap_or_else(|| {
            let (part, tile, need) = question;
            let made = match part {
                Part::Stream => self.ground.stream(),
                Part::Rows => self.ground.rows(tile),
                Part::Ground => self.ground.ground(tile, need),
                Part::Plants => self.ground.plants(tile),
                Part::Far => self.ground.far(),
            };
            self.known.borrow_mut().insert(question, made.clone());
            made
        })
    }

    /// ★ WHAT A CLIENT NEEDS FOR AN EYE AT `eye`, but for the head: the stream after it, the artifact's own tiles, the
    /// fine ground, the plants, and the far record.
    fn needs(&self, eye: DVec3) -> [Vec<Bytes>; 5] {
        let radial_m = eye.length();
        let dir = (eye / radial_m).to_array();
        let fine = self.fine_needs(eye);
        let is_whole = |tile: &GroundTile| fine.get(tile) == Some(&0);
        let nodes = |face: u8| (0..NODES * NODES).map(move |n| (face, n % NODES, n / NODES));
        let trees = (0..6).flat_map(nodes).filter(|&(face, tx, ty)| {
            let (tile, eye) = ((face, tx, ty), [(dir, radial_m)]);
            let near =
                vd_terrain::artifact::trees_within_of_head(&self.body, self.band, tile, &eye);
            near | is_whole(&(FineLevel::L2.id(), face, tx, ty))
        });
        let trees = trees.flat_map(|(face, tx, ty)| {
            let tile = (FineLevel::L2.id(), face, tx, ty);
            self.part((Part::Plants, tile, 0))
        });
        let base = self.rules.base(dir, radial_m, Some(self.under()));
        let base = self.rules.tiles(base.expect("a direction")).into_iter();
        let base = base.flat_map(|(face, tx, ty)| self.part((Part::Rows, (0, face, tx, ty), 0)));
        let records = fine.iter();
        let records = records.flat_map(|(tile, need)| self.part((Part::Ground, *tile, *need)));
        [
            self.part((Part::Stream, NO_TILE, 0)),
            base.collect(),
            records.collect(),
            trees.collect(),
            self.part((Part::Far, NO_TILE, 0)),
        ]
    }

    /// How many of the messages that an eye at `eye` needs the client lacks, and how many came to it more than once.
    /// (A head too, with the stream. Any head of this ground will do: a client that holds the ground takes a late part
    /// under the head that it has.)
    fn lacks(&mut self, client: NodeId, eye: DVec3) -> ([usize; 5], usize) {
        let (needs, heads) = (self.needs(eye), self.heads.clone());
        let client = self.client(client);
        let since = &client.ground[client.ground_left..];
        let twice = since.len() - distinct(since).len();
        let all = distinct(&client.ground);
        let lack = |parts: Vec<Bytes>| {
            let lacks = parts.iter().filter(|part| !all.contains(&part[..]));
            lacks.count()
        };
        let mut lacks = needs.map(lack);
        lacks[0] += usize::from(!heads.iter().any(|head| all.contains(&head[..])));
        (lacks, twice)
    }

    /// What each client lacks where its player stands; `None` until the client sees its player where the player was
    /// put.
    fn ends(&mut self) -> Vec<Option<([usize; 5], usize)>> {
        let clients: Vec<(NodeId, DVec3)> = self.clients.iter().map(|(c, at)| (*c, *at)).collect();
        let ends = clients.into_iter().map(|(client, at)| {
            let entity = self.entity(client);
            let pose = self.client(client).view.poses.get(&entity).copied()?;
            let eye = metres(&pose);
            let is_there = (pose.frame.realm() == PLANET) & (eye.distance(at) <= 0.01);
            is_there.then(|| self.lacks(client, eye))
        });
        ends.collect()
    }

    /// The player of `client` goes to a place whose ground its client does not have. (On so small a planet it knows
    /// some of the far tiles from its other places.)
    pub fn goes(&mut self, client: NodeId, dir: DVec3) {
        let at = self.over(dir);
        let (lacks, _) = self.lacks(client, at);
        assert!(lacks[2] > 200, "the client has this ground: {lacks:?}");
        self.stands(client, dir);
    }

    /// How many parts of a ground came to the gateway.
    fn came_to_the_gateway(&mut self) -> u64 {
        let stats = world_of(&mut self.topo, GATEWAY).resource::<GatewayStats>();
        stats.artifact_parts_cached + stats.artifact_parts_unread
    }

    /// ★ SOME SECONDS LATER EVERY CLIENT HAS THE WHOLE GROUND that its player's eye reads, and nothing came twice. The
    /// rig waits for as long as more of it comes, to a client or to the gateway, and gives up where nothing came for
    /// [`STILL_S`] seconds, or where the ground is not whole after [`MOST_S`]. (Over a cable that loses every third message
    /// the ground of two players is 1 394 messages and needs 83 seconds.)
    ///
    /// ★ CORRECTED by F8-16 (FOUND by the rig's own run): it looked at the clients alone. A planet's computer that starts
    /// again says the first player's ground first, which the gateway asks for again and which its client has already. Over
    /// a cable that loses messages that takes ten seconds, and the second player's ground comes behind it: MEASURED, 11
    /// seconds without one part at that client, and the whole ground after 31.
    pub fn arrives(&mut self, what: &str) {
        let whole = vec![Some(([0; 5], 0)); self.clients.len()];
        let (mut last, mut still, mut waits) = ((Vec::new(), 0), 0, 0);
        while last.0 != whole {
            self.runs(20);
            let now = (self.ends(), self.came_to_the_gateway());
            still = if now == last { still + 1 } else { 0 };
            waits += 1;
            let twice: usize = now.0.iter().flatten().map(|(_, twice)| twice).sum();
            assert!(
                (still < STILL_S) & (waits < MOST_S) & (twice == 0),
                "[the ground] {what}: lacks and doubles {:?}",
                now.0
            );
            last = now;
        }
    }
}
