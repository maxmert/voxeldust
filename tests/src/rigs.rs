//! ★ THE TWO RIGS OF THE REAL CROSSINGS (S0, the sweep's tool; ruling PH57; the physics track's step 1 plan §3.87 section 5).
//!
//! The matrix of real crossings (`tests/crossing_matrix_e2e.rs`) built these rigs, and S0 MOVED them here with no change, so
//! the matrix and the sweep (`tests/crossing_sweep_e2e.rs`) build the same topology:
//! - THE HULL RIG (rig A): System 7, the galaxy and System 8 on their own shards, a hull's realm on its own node, the
//!   orchestrator with its store and the gateway ([`boot_hull_cell`], [`boot_hull_rig`]);
//! - THE PLANET RIG (rig B): a planet in System 7 on two shards, the orchestrator and the gateway ([`boot_planet_cell`],
//!   [`boot_planet_rig`]).
//!
//! A player logs in through the gateway and moves by its own stick ([`Stick`], [`steered`]); a loose thing moves by the law
//! of the realm that holds it ([`seed_loose`]); a hull flies by the stick of the player aboard it. The reads take each node's
//! own world, because the harness's inspect surface carries no records.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};

use vd_core::built::{BlueprintId, BuiltBody, BuiltFacts};
use vd_core::fence::Fence;
use vd_core::frame::FramePlacement;
use vd_core::geometry::{AoiConfig, Boundary, ContainmentBand, ParentCentre, RealmRegion};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::{AccountId, EntityId, NodeId, SessionId, UniverseTick};
use vd_core::kinematics::secs_since_epoch;
use vd_core::placement::MotionFn;
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose, Tier, frame_for_realm};
use vd_harness::client::{InputCmd, ScriptedClient};
use vd_harness::fabric::{FaultFabric, LinkPolicy};
use vd_harness::topology::{InspectReport, Topology};
use vd_sim::io::mem::MemStore;
use vd_sim::stub::StubStats;
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};

use crate::{
    DEST, GALAXY, GALAXY_SEED, HULL_NODE, ORCH, RigD3, SHARD, entity_head_node,
    hull_crossing_cluster_durable_orch, hull_realm, live_sagas, p1_client,
    p2_cluster_planet_in_system, p2_cluster_planet_in_system_d3, plant_regions, read_subject,
    realm_fence, saga_states,
};

// ── The reads: what a node holds, read off its own world ──────────────────────────────────────────────────────

/// The node of the rigs' one client.
pub const CLIENT: NodeId = NodeId(100);

/// The star system that each rig holds.
pub const SYSTEM: RealmId = RealmId::System(7);

/// The planet of the planet rig.
pub const PLANET: RealmId = RealmId::Planet(7);

/// The scenario rigs' tick (`stub_config`): every shard of these rigs steps 0.05 s, at the time factor 1.
pub const TICK_S: f64 = 0.05;

/// ★ HOW MUCH LATER A COMPUTER'S CLOCK IS RIGHT AGAIN BEHIND A SILENCE THAT WAS LONGER THAN THE CLOCK'S REACH (F8-16c, the step 1 plan's §3.126,
/// rule C-5 (a)), ticks. At most four words of the clock wait for one computer (`vd_sim::runtime::CLOCK_WORDS_AHEAD`). Behind the silence these
/// four come first; the orchestrator counts them as taken, and then it says the newest one. (Before C-5 the words of all ticks waited, and the
/// newest one came with them.)
///
/// **Example.** The cable of System 7's computer is out for five seconds, at 20 ticks a second. The planets there stand for the last 2.65 seconds of
/// them and for 0.15 seconds more.
pub const CLOCK_COMES_BACK: usize = 3;

/// The world of a shard node of the rig (the orchestrator is a shard node too).
pub fn world_of(topo: &mut Topology, node: NodeId) -> &mut bevy_ecs::world::World {
    topo.node_mut(node)
        .expect("the node is in the rig")
        .as_any_mut()
        .expect("a shard node opts into downcasting")
        .downcast_mut::<vd_node::ShardNode<vd_harness::fabric::FabricTransport>>()
        .expect("a shard node")
        .world_mut()
}

/// A shard's counters now.
pub fn stats(topo: &mut Topology, node: NodeId) -> StubStats {
    world_of(topo, node).resource::<StubStats>().clone()
}

/// The report of `id` among `reports`.
pub fn report(reports: &[(NodeId, InspectReport)], id: NodeId) -> &InspectReport {
    &reports
        .iter()
        .find(|(n, _)| *n == id)
        .expect("the node is in the rig")
        .1
}

/// The universe tick that `node`'s clock reads now.
pub fn now_on(topo: &mut Topology, node: NodeId) -> UniverseTick {
    world_of(topo, node)
        .resource::<vd_sim::runtime::ClockSample>()
        .universe_tick
}

/// Step the cluster one tick as the shipped client sees it. The shipped client never pauses at a cut: the cut is
/// server-timed since S6, and the gateway routes a stamped marker as an ordinary input. The harness's scripted client still
/// pauses at the marker it stamps, so it is resumed before each tick (★ CORRECTED after the first run, the step 1 plan's
/// §3.49: the paused client stopped the player's stick at its first crossing). A cluster with no client steps as it is.
pub fn tick(topo: &mut Topology) {
    if let Some(node) = topo.node_mut(CLIENT)
        && let Some(any) = node.as_any_mut()
        && let Some(client) = any.downcast_mut::<ScriptedClient>()
    {
        client.resume_input();
    }
    topo.step();
}

/// Step at most `max` ticks until `cond` holds; the count of steps it took, or `None`.
pub fn step_until(
    topo: &mut Topology,
    max: u64,
    mut cond: impl FnMut(&mut Topology) -> bool,
) -> Option<u64> {
    for n in 1..=max {
        tick(topo);
        if cond(topo) {
            return Some(n);
        }
    }
    None
}

/// What a node holds for a player: whether it simulates it, whether it is the retained copy of a crossing, its records'
/// bytes (`None` where no state landed), whether it wears a suit, and its pose.
#[derive(Clone, Debug)]
pub struct Held {
    pub simulates: bool,
    pub copy: bool,
    pub records: Option<Vec<u8>>,
    pub suit: Option<bool>,
    pub pose: StampedPose,
}

/// What `node` holds for the player `entity`, if anything.
pub fn held(topo: &mut Topology, node: NodeId, entity: EntityId) -> Option<Held> {
    world_of(topo, node)
        .resource::<vd_sim::stub::Dots>()
        .0
        .values()
        .find(|d| d.entity == entity)
        .map(|d| Held {
            simulates: d.authority.simulates(),
            copy: matches!(d.authority, vd_sim::authority::Authority::Ghost { .. }),
            records: d.walker.as_ref().map(|w| w.records().blob(entity)),
            suit: d.walker.as_ref().map(|w| w.suit.is_some()),
            pose: d.pose,
        })
}

/// Whether `node` simulates `entity` now.
pub fn simulates_on(topo: &mut Topology, node: NodeId, entity: EntityId) -> bool {
    held(topo, node, entity).is_some_and(|h| h.simulates)
}

/// The count of `session`'s inputs that `node` applied.
pub fn applied_count(topo: &mut Topology, node: NodeId, session: SessionId) -> usize {
    report(&topo.inspect_all(), node)
        .applied_inputs
        .iter()
        .filter(|(s, _)| *s == session)
        .count()
}

/// A pose's place, in metres from its frame's origin.
pub fn metres(p: &StampedPose) -> DVec3 {
    p.pos.delta_m(LatticePos::ORIGIN, p.frame.tier())
}

/// The stick the cell's player holds along one axis: +1 forward, −1 back, 0 still. The script reads it at each tick, so
/// the cell turns the player as a person at the keys would. Beside it the turn of the mouse since the last input.
#[derive(Clone, Default)]
pub struct Stick(pub Arc<AtomicI32>, Arc<Mutex<[f64; 2]>>);

impl Stick {
    pub fn set(&self, value: i32) {
        self.0.store(value, Ordering::SeqCst);
    }

    /// The mouse turns by `look`, yaw and pitch, radians: the next input says it, once.
    pub fn looks(&self, look: [f64; 2]) {
        let mut turned = self.1.lock().expect("the rig runs on one thread");
        *turned = [0, 1].map(|n| turned[n] + look[n]);
    }

    /// The turn of the mouse since the last input.
    fn takes_the_look(&self) -> [f32; 2] {
        let mut turned = self.1.lock().expect("the rig runs on one thread");
        std::mem::take(&mut *turned).map(|angle| angle as f32)
    }
}

/// A logged-in player whose script holds `stick` on the movement axis `axis` (0 is forward: the facing's −Z).
pub fn steered(fabric: &FaultFabric, stick: &Stick, axis: usize) -> ScriptedClient {
    let held_stick = stick.clone();
    p1_client(fabric, CLIENT, AccountId(1000), move |_view| {
        let mut movement = [0.0_f32; 3];
        #[allow(clippy::cast_precision_loss)]
        let value = held_stick.0.load(Ordering::SeqCst) as f32;
        movement[axis] = value;
        let look = held_stick.takes_the_look();
        Some(InputCmd { movement, look })
    })
}

/// Wait until the player's input applies on `node` and its walker holds state there, then five ticks more, so the suit's
/// first step has set its switch (the records then stay fixed while no switch key is pressed).
pub fn wait_until_live(topo: &mut Topology, node: NodeId, session: SessionId, subject: EntityId) {
    let live = step_until(topo, 200, |t| {
        applied_count(t, node, session) > 0
            && held(t, node, subject).is_some_and(|h| h.simulates && h.records.is_some())
    });
    assert!(
        live.is_some(),
        "the player's input applies on its login shard and its walker holds state there",
    );
    for _ in 0..5 {
        tick(topo);
    }
}

/// The walk-scale containment band of every region here: a thing enters 2 m inside a shell and leaves 2 m outside it.
pub fn walk_band() -> ContainmentBand {
    ContainmentBand::for_containment_velocity_safe(2.0, 2.0, 2.0, TICK_S, 1.0)
        .expect("a valid walk-scale band")
}

/// Where the planet rig's planet stands in System 7's frame.
pub const PLANET_AT_M: DVec3 = DVec3::new(2_000.0, 0.0, 0.0);

/// The planet's shell.
pub const PLANET_SHELL_M: f64 = 20.0;

/// System 7's shell in the planet rig.
pub const PLANET_SYSTEM_SHELL_M: f64 = 10_000.0;

/// The planet-and-star forest of M1–M3: an ambient root, System 7 (10 km), and Planet 7 (a 20 m shell) at
/// `planet_at_m` in System 7's frame (2 km from the star's centre in M1–M3; ★ PH44, M12: a centre off the cell's
/// corner, the step 1 plan's §3.54). The planet does not move: its stored centre is its place.
pub fn planet_in_system_forest_at(planet_at_m: DVec3) -> Vec<RealmRegion> {
    let band = walk_band();
    let root = RealmId::System(1);
    let shell = |r: f64| Boundary::Shell { r };
    let system_tier = FrameRef::SystemSpace { system_seed: 7 }.tier();
    vec![
        RealmRegion {
            realm: root,
            center: ParentCentre::authored(LatticePos::ORIGIN),
            frame: FrameRef::SystemSpace { system_seed: 1 },
            shape: shell(1.0e9),
            look: Some(shell(1.0e9)),
            band,
            aoi: AoiConfig::inert(),
            parent: None,
        },
        RealmRegion {
            realm: SYSTEM,
            center: ParentCentre::authored(LatticePos::ORIGIN),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            shape: shell(PLANET_SYSTEM_SHELL_M),
            look: Some(shell(PLANET_SYSTEM_SHELL_M)),
            band,
            aoi: AoiConfig::inert(),
            parent: Some(root),
        },
        RealmRegion {
            realm: PLANET,
            center: ParentCentre::authored(LatticePos::from_metres(planet_at_m, system_tier)),
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            shape: shell(PLANET_SHELL_M),
            look: Some(shell(PLANET_SHELL_M)),
            band,
            aoi: AoiConfig::inert(),
            parent: Some(SYSTEM),
        },
    ]
}

/// Boot the planet-and-star rig with a logged-in player on the planet, plant the forest on both shards, and wait until
/// the player is live there. The player holds a still stick.
pub fn boot_planet_cell(fabric: &FaultFabric, stick: &Stick) -> (Topology, SessionId, EntityId) {
    boot_planet_cell_at(fabric, stick, PLANET_AT_M)
}

/// [`boot_planet_cell`] with the planet's centre at `planet_at_m` (★ PH44, M12).
pub fn boot_planet_cell_at(
    fabric: &FaultFabric,
    stick: &Stick,
    planet_at_m: DVec3,
) -> (Topology, SessionId, EntityId) {
    let cluster = p2_cluster_planet_in_system(fabric, 8);
    boot_planet_rig(cluster, fabric, stick, planet_at_m)
}

/// [`boot_planet_cell_at`] on the cluster `topo`, built before.
pub fn boot_planet_rig(
    mut topo: Topology,
    fabric: &FaultFabric,
    stick: &Stick,
    planet_at_m: DVec3,
) -> (Topology, SessionId, EntityId) {
    topo.add_node(Box::new(steered(fabric, stick, 0)));
    let warm = step_until(&mut topo, 200, |t| {
        let r = t.inspect_all();
        !report(&r, SHARD).held_entities.is_empty()
            && report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == SYSTEM)
    });
    assert!(
        warm.is_some(),
        "the player logs in on the planet and the star system's shard holds its realm",
    );
    plant_regions(
        &mut topo,
        SHARD,
        planet_in_system_forest_at(planet_at_m),
        BTreeMap::new(),
    );
    plant_regions(
        &mut topo,
        DEST,
        planet_in_system_forest_at(planet_at_m),
        BTreeMap::new(),
    );
    let (session, subject, _) = read_subject(&mut topo);
    wait_until_live(&mut topo, SHARD, session, subject);
    (topo, session, subject)
}

// ── The planet that flies ─────────────────────────────────────────────────────────────────────────────────────

/// The planet's own frame, and System 7's.
pub const PLANET_FRAME: FrameRef = FrameRef::PlanetCentered { planet_seed: 7 };
/// See [`PLANET_FRAME`].
pub const SYSTEM_FRAME: FrameRef = FrameRef::SystemSpace { system_seed: 7 };

/// The flying planet's shell, metres.
pub const FLYING_SHELL_M: f64 = 400.0;

/// The flying planet's velocity in System 7's frame, m/s.
pub const FLYING_VEL: DVec3 = DVec3::new(0.0, 0.0, 30_000.0);

/// The flying planet's place in System 7's frame at `secs`.
pub fn flying_planet_at(secs: f64) -> FramePlacement {
    let centre = LatticePos::from_metres(
        DVec3::new(2.0e6, 0.0, 0.0) + FLYING_VEL * secs,
        SYSTEM_FRAME.tier(),
    );
    FramePlacement {
        origin_cell: centre.cell(),
        origin: centre.offset(),
        velocity: FLYING_VEL,
        orientation: DQuat::IDENTITY,
        angular_velocity: DVec3::ZERO,
    }
}

/// ★ THE PLANET RIG WITH A PLANET THAT FLIES AT 30 km/s (F8-16): System 7 and its planet on their own shards, the
/// orchestrator with its store, the gateway, and a player who is live on the planet. The player wears no suit, so they
/// float where their velocity takes them. With `d3` the leases of the shipped cloud set are armed.
///
/// **Example.** A test that shifts anything by one tick sees the planet 1 500 m off.
pub fn boot_flying_planet(
    fabric: &FaultFabric,
    d3: Option<RigD3>,
) -> (Topology, MemStore, SessionId, EntityId) {
    let stick = Stick::default();
    let (mut topo, store) = p2_cluster_planet_in_system_d3(fabric, 8, &[], d3);
    topo.add_node(Box::new(steered(fabric, &stick, 0)));
    let warm = step_until(&mut topo, 200, |t| {
        let r = t.inspect_all();
        let held = &report(&r, DEST).held_realms;
        let holds = held.iter().any(|(realm, _)| *realm == SYSTEM);
        !report(&r, SHARD).held_entities.is_empty() && holds
    });
    assert!(
        warm.is_some(),
        "the player logs in and System 7's computer holds its realm"
    );
    let root = RealmId::System(1);
    let ambient = live_region(root, None, DVec3::ZERO, 1.0e12, Tier::Fine);
    let system = live_region(SYSTEM, Some(root), DVec3::ZERO, 1.0e10, Tier::Fine);
    let planet = live_region(
        PLANET,
        Some(SYSTEM),
        DVec3::ZERO,
        FLYING_SHELL_M,
        Tier::Fine,
    );
    let flies: BTreeMap<RealmId, MotionFn> =
        [(PLANET, MotionFn(Arc::new(flying_planet_at)))].into();
    for (node, own, flies) in [(SHARD, PLANET, BTreeMap::new()), (DEST, SYSTEM, flies)] {
        *world_of(&mut topo, node).resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(vec![ambient, system, planet])
                .with_own_realm(own)
                .with_moving_children(flies);
    }
    let (session, subject, _) = read_subject(&mut topo);
    wait_until_live(&mut topo, SHARD, session, subject);
    let world = world_of(&mut topo, SHARD);
    let mut dots = world.resource_mut::<vd_sim::stub::Dots>();
    let dot = dots.0.get_mut(&session).expect("the player");
    dot.walker.as_mut().expect("its state").suit = None;
    (topo, store, session, subject)
}

/// The player `who` on the computer `node` floats now at `at_m` from the flying planet's centre with the velocity `vel`,
/// both seen from the planet: in the tick in which that computer's last pass left them, because its next step goes on from
/// there.
pub fn floats_beside(
    topo: &mut Topology,
    node: NodeId,
    (session, subject): (SessionId, EntityId),
    (at_m, vel): (DVec3, DVec3),
) {
    let here = held(topo, node, subject).expect("the player");
    let at = here.pose.universe_tick;
    let mut pose = StampedPose::at_rest(PLANET_FRAME, at_m, at);
    pose.vel = vel;
    pose.orient = here.pose.orient;
    if node == DEST {
        let planet = flying_planet_at(secs_since_epoch(at.0, 1.0 / TICK_S));
        let centre = LatticePos::at(planet.origin_cell, planet.origin);
        pose.frame = SYSTEM_FRAME;
        pose.pos = centre.translated(at_m, SYSTEM_FRAME.tier());
        pose.vel += FLYING_VEL;
    }
    let world = world_of(topo, node);
    let mut dots = world.resource_mut::<vd_sim::stub::Dots>();
    dots.0.get_mut(&session).expect("the player").pose = pose;
}

/// What the shipped client draws of the player beside the flying planet at one moment.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// The moment that is drawn, in universe ticks.
    pub moment: f64,
    /// The realm of the picture.
    pub origin: Option<RealmId>,
    /// Whether the player's own figure is in the picture.
    pub is_there: bool,
    /// Where the player stands, seen from the planet in System 7's axes, metres. `None` where the picture holds no player, or
    /// no planet to see it from.
    pub place: Option<DVec3>,
    /// The ticks of the two words between which the player is drawn.
    pub words: Option<(u64, u64)>,
}

/// What the shipped client draws now ([`Seen`]).
pub fn seen(client: &ScriptedClient) -> Option<Seen> {
    let drawn = client.drawn()?;
    let figures = client.pictures.figures();
    let own = drawn.figures().into_iter();
    let own = own.filter(|(entity, ..)| Some(*entity) == figures.own_entity());
    let own = own.map(|(.., pose)| figures.world_pos(&pose)).next();
    let planet = drawn.scene().get(PLANET).map(|shown| shown.draw_center());
    Some(Seen {
        moment: drawn.at(),
        origin: drawn.origin(),
        is_there: own.is_some(),
        place: own.zip(planet).map(|(own, planet)| own - planet),
        words: drawn.words_of(None).map(|(first, next)| (first.0, next.0)),
    })
}

/// The galaxy of the hull rig.
pub fn galaxy() -> RealmId {
    RealmId::Galaxy(GALAXY_SEED)
}

/// One live region of the hull rig: `centre_m` in the PARENT's frame at the parent's tier; the region's own frame is its
/// realm's. Live interest bands, as the world's regions carry (a hull states its push to its parent only on the
/// interest cadence, and the cadence runs only for a forest whose bands are live).
pub fn live_region(
    realm: RealmId,
    parent: Option<RealmId>,
    centre_m: DVec3,
    r: f64,
    parent_tier: Tier,
) -> RealmRegion {
    RealmRegion {
        realm,
        center: ParentCentre::authored(LatticePos::from_metres(centre_m, parent_tier)),
        frame: match realm {
            RealmId::Ship(ship) => FrameRef::ShipLocal { ship },
            other => frame_for_realm(other, None).expect("a seeded realm resolves a frame"),
        },
        shape: Boundary::Shell { r },
        look: Some(Boundary::Shell { r }),
        band: walk_band(),
        aoi: AoiConfig::for_velocity_safe(r, 2.0, 3.0, 100.0, TICK_S, 20, 0.0)
            .expect("a live interest band"),
        parent,
    }
}

/// Where the hull rig's hull is berthed, in System 7's frame.
pub const BERTH_M: DVec3 = DVec3::new(0.0, 0.0, -30.0);

/// The hull's shell.
pub const HULL_SHELL_M: f64 = 20.0;

/// System 8's centre in the galaxy's frame.
pub const SYSTEM_8_CENTRE_M: DVec3 = DVec3::new(0.0, 0.0, -3_000.0);

/// System 8's shell.
pub const SYSTEM_8_SHELL_M: f64 = 1_000.0;

/// What the hull rig's hull is: its bound, its look and its facts (a 100 m/s² engine).
pub fn hull_body() -> BuiltBody {
    BuiltBody {
        realm: hull_realm(),
        owner: AccountId(1),
        blueprint: BlueprintId(1),
        bound: Boundary::Shell { r: HULL_SHELL_M },
        look: Boundary::Shell { r: HULL_SHELL_M },
        facts: BuiltFacts {
            mass_g: 1_000_000_000,
            cross_section_mm2: 400_000_000,
            drag_micro: 0,
            // 100 m/s², as the hull test's hull.
            max_push_micro_mps2: 100_000_000,
            max_turn_micro_radps2: 1_000_000,
        },
        fence: Fence(1),
    }
}

/// Plant the hull rig's forest: the galaxy, System 7 (a `system_7_shell_m` shell at the galaxy's centre), System 8 (1 km,
/// 3 km down −Z), and, where `berth` is true, a hull berthed 30 m from System 7's centre (a 20 m shell) with no one
/// aboard.
pub fn plant_hull_rig(topo: &mut Topology, system_7_shell_m: f64, berth: bool) {
    let galaxy_root = live_region(galaxy(), None, DVec3::ZERO, 1.0e12, Tier::Galaxy);
    let system_7 = live_region(
        SYSTEM,
        Some(galaxy()),
        DVec3::ZERO,
        system_7_shell_m,
        Tier::Galaxy,
    );
    let system_8 = live_region(
        RealmId::System(8),
        Some(galaxy()),
        SYSTEM_8_CENTRE_M,
        SYSTEM_8_SHELL_M,
        Tier::Galaxy,
    );
    let hull = hull_realm();
    let berth_region = live_region(hull, Some(SYSTEM), BERTH_M, HULL_SHELL_M, Tier::Fine);
    {
        let world = world_of(topo, SHARD);
        let regions = if berth {
            vec![galaxy_root, system_7, berth_region]
        } else {
            vec![galaxy_root, system_7]
        };
        *world.resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(regions).with_own_realm(SYSTEM);
        if berth {
            world
                .resource_mut::<vd_sim::stub::authored::MovingChildren>()
                .adopt(
                    hull,
                    vd_sim::stub::authored::AuthoredMotion::new(
                        berth_region.center.in_parents_frame(),
                        DVec3::ZERO,
                        DQuat::IDENTITY,
                        DVec3::ZERO,
                        Tier::Fine,
                    ),
                    UniverseTick(0),
                );
            world
                .resource_mut::<vd_sim::stub::ChildRealmNodes>()
                .0
                .insert(hull, HULL_NODE);
        }
    }
    {
        let world = world_of(topo, GALAXY);
        *world.resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(vec![galaxy_root, system_7, system_8])
                .with_own_realm(galaxy());
    }
    {
        let world = world_of(topo, DEST);
        *world.resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(vec![galaxy_root, system_8])
                .with_own_realm(RealmId::System(8));
    }
    if berth {
        let world = world_of(topo, HULL_NODE);
        *world.resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(vec![
                live_region(SYSTEM, None, DVec3::ZERO, system_7_shell_m, Tier::Galaxy),
                berth_region,
            ])
            .with_own_realm(hull);
        world.insert_resource(vd_sim::stub::drive::OwnBody(Some(hull_body())));
    }
}

/// Boot the hull rig with a logged-in player on System 7 (a still stick), plant the forest, and wait until the player is
/// live there.
pub fn boot_hull_cell(
    fabric: &FaultFabric,
    stick: &Stick,
    system_7_shell_m: f64,
    berth: bool,
) -> (Topology, SessionId, EntityId) {
    let (topo, _store, session, subject) =
        boot_hull_cell_with_store(fabric, stick, system_7_shell_m, berth);
    (topo, session, subject)
}

/// [`boot_hull_cell`] with the orchestrator's store (★ G-COUNT for each thing; the step 1 plan's §3.75).
pub fn boot_hull_cell_with_store(
    fabric: &FaultFabric,
    stick: &Stick,
    system_7_shell_m: f64,
    berth: bool,
) -> (Topology, MemStore, SessionId, EntityId) {
    let (cluster, store) = hull_crossing_cluster_durable_orch(fabric, 8);
    let (topo, session, subject) = boot_hull_rig(cluster, fabric, stick, system_7_shell_m, berth);
    (topo, store, session, subject)
}

/// [`boot_hull_cell`] on the cluster `topo`, built before.
pub fn boot_hull_rig(
    mut topo: Topology,
    fabric: &FaultFabric,
    stick: &Stick,
    system_7_shell_m: f64,
    berth: bool,
) -> (Topology, SessionId, EntityId) {
    topo.add_node(Box::new(steered(fabric, stick, 0)));
    let hull = hull_realm();
    let warm = step_until(&mut topo, 400, |t| {
        let r = t.inspect_all();
        let holds = |node: NodeId, realm: RealmId| {
            report(&r, node)
                .held_realms
                .iter()
                .any(|(held_realm, _)| *held_realm == realm)
        };
        !report(&r, SHARD).held_entities.is_empty()
            && holds(SHARD, SYSTEM)
            && holds(GALAXY, galaxy())
            && holds(DEST, RealmId::System(8))
            && holds(HULL_NODE, hull)
    });
    assert!(
        warm.is_some(),
        "the player logs in on System 7, and each shard of the rig holds its realm",
    );
    plant_hull_rig(&mut topo, system_7_shell_m, berth);
    let (session, subject, _) = read_subject(&mut topo);
    wait_until_live(&mut topo, SHARD, session, subject);
    (topo, session, subject)
}

/// The shards that hold the hull as a driven child now.
pub fn hull_holders(topo: &mut Topology) -> Vec<NodeId> {
    [SHARD, GALAXY, DEST]
        .into_iter()
        .filter(|node| {
            world_of(topo, *node)
                .resource::<vd_sim::stub::authored::MovingChildren>()
                .moves(hull_realm())
        })
        .collect()
}

/// The far side of a crossing out: the head moved and the far node simulates the player.
pub fn crossed_to(topo: &mut Topology, node: NodeId, subject: EntityId) -> bool {
    entity_head_node(topo, subject) == Some(node) && simulates_on(topo, node, subject)
}

/// Seed a loose thing on `node` in `frame` at `place_m` with `vel`, under `realm`'s lease: the cell's fixture. Its pose
/// as seeded (no write made it).
#[allow(clippy::too_many_arguments)]
pub fn seed_loose(
    topo: &mut Topology,
    node: NodeId,
    realm: RealmId,
    entity: EntityId,
    frame: FrameRef,
    place_m: DVec3,
    vel: DVec3,
) -> StampedPose {
    let fence = realm_fence(topo, realm);
    let pose = StampedPose {
        vel,
        ..StampedPose::at_rest(frame, place_m, now_on(topo, node))
    };
    world_of(topo, node)
        .resource_mut::<vd_sim::stub::OwnedTransients>()
        .0
        .insert(
            entity,
            vd_sim::stub::Transient {
                pose,
                anchor_fence: fence,
                status: vd_sim::stub::TransientStatus::Held { outbound: None },
                prev_at: pose.universe_tick,
                prev_offset: pose.pos,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
    pose
}

/// The pose of the loose thing `entity` on `node`, if `node` holds it.
pub fn loose_pose(topo: &mut Topology, node: NodeId, entity: EntityId) -> Option<StampedPose> {
    world_of(topo, node)
        .resource::<vd_sim::stub::OwnedTransients>()
        .0
        .get(&entity)
        .map(|t| t.pose)
}

/// Run `f` on the scenario's scripted client.
pub fn with_client<R>(topo: &mut Topology, f: impl FnOnce(&mut ScriptedClient) -> R) -> R {
    with_client_on(topo, CLIENT, f)
}

/// The same for the client on the machine `node`.
pub fn with_client_on<R>(
    topo: &mut Topology,
    node: NodeId,
    f: impl FnOnce(&mut ScriptedClient) -> R,
) -> R {
    let client = topo
        .node_mut(node)
        .expect("the client is in the cluster")
        .as_any_mut()
        .expect("clients opt into downcasting")
        .downcast_mut::<ScriptedClient>()
        .expect("the node is a ScriptedClient");
    f(client)
}

/// Hold (or release) every message that `from` sends `to`: the fault fabric's partition of that one directed link.
pub fn hold_link(fabric: &FaultFabric, from: NodeId, to: NodeId, held_on_the_link: bool) {
    fabric.set_policy(
        from,
        to,
        LinkPolicy {
            partitioned: held_on_the_link,
            ..LinkPolicy::default()
        },
    );
}

/// One leg of a flight: step until `over` holds and no hand-over is live.
pub fn fly_on(topo: &mut Topology, what: &str, mut over: impl FnMut(&mut Topology) -> bool) {
    let took = step_until(topo, 1_200, |t| over(t) && live_sagas(t) == 0);
    assert!(
        took.is_some(),
        "the flight: {what} within 1 200 ticks: sagas {:?}",
        saga_states(topo),
    );
}

/// The directory's record of `key` now.
pub fn head_of(topo: &mut Topology, key: DirectoryKey) -> Option<OwnerRecord> {
    world_of(topo, ORCH)
        .resource::<vd_node::orchestrator::DirectoryRes>()
        .0
        .head(key)
}
