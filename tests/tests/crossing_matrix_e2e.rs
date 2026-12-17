//! ★ THE MATRIX OF REAL CROSSINGS (S1.9 part 3; ruling PH42; the step 1 plan's §3.48).
//!
//! The owner's condition (PH42): real things cross by the shipped path, between real shard kinds, a ship shard
//! included. So no cell here teleports a thing across a seam:
//! - a player logs in through the gateway and moves by its own stick (the client's script holds the stick);
//! - a loose thing moves by the law of the realm that holds it;
//! - a hull flies by the stick of the player aboard it (the seat's interim).
//!
//! THE CELLS (the table of §3.48):
//! - M1: a player walks out of its planet into its star system, walks on until the copy that the planet keeps of it
//!   goes, and then walks back into the planet (the copy's band; a return with no copy).
//! - M2: the same player turns back at once after its promote (a return that lands on the copy).
//! - M3a: a player with no suit coasts across the seam (its records with no suit; its speed kept, bit for bit).
//! - M3b: a player with no suit falls across the seam by the pull of the planet's body, on both realms' fields.
//! - M4: a player flies by its suit into a berthed hull's shell (a ship shard takes it), and its stick flies the hull out
//!   of its star system, through the galaxy and into the next star system.
//! - M5: a loose thing coasts out of the hull's shell into the star system, and on into the galaxy.
//! - M6: a player walks out of its star system into the galaxy (real profiles), and back after its copy goes.
//! - M7: the control: a crossing inside one node makes no copy.
//! - M8 (ADDED after the second run, §3.49): a player that logs out near the seam leaves no copy behind.
//! - M9 (ADDED after the second run, §3.49): a delete held on the link does not remove a return that landed on the copy.
//!
//! THE ONE CHECK OF A COAST (ADDED by ruling PH44; the step 1 plan's §3.54–§3.55): `vd_tests::coast` holds each
//! statement of a coasting thing, in every realm on its path, within half a grid unit a write of its true line, and
//! each hop within its own write and its gap's steps. It names no kind of thing and no kind of realm:
//! - M3a (e) and M5 (e) (ADDED): the check on M3a's player and on M5's loose thing; no older clause changed its value
//!   (★ CORRECTED, §3.55: M5's (a′) and (b) read `record_drift_bound_m` in place of the literal);
//! - M10: a loose thing passes through a berthed hull (DOWN and UP) and on into the galaxy;
//! - M11: a loose thing leaves a moving hull turned 30° from its star system's axes;
//! - M12: a loose thing passes through a planet's realm whose centre is off the grid;
//! - M13: a player with no suit coasts through the galaxy into the next star system;
//! - M14: a hull with no one aboard coasts out of its star system into the galaxy (its rows are its statements).
//!
//! ★ T6, ONE HOLDER AT EACH TICK (ADDED after the third run; §3.55): every coast cell reads HR2's two per-tick laws
//! over every node at each tick that it observes, and M14 reads its hull's one parent. M10 FAILS at T6: System 7 keeps
//! the thing after the galaxy takes it up (an older defect, D-PHYS-1 (jjj); not cured here).
//!
//! ★ G-RETIRED (ADDED by ruling PH49; the step 1 plan's §3.68 item 10): a player, a loose thing and a hull with its pilot
//! each cross out of System 7, back and out again. After the rows' life nothing of a hand-over is left. Then each step of
//! the ended hand-overs comes a second time, and it changes nothing: one function for all things.
//!
//! ★ G-REHOME-AGAIN and G-LOWERED-LEASE (ADDED after a review of part 2d; the step 1 plan's §3.70 items 7 and 8): the
//! orchestrator refuses a request older than its subject's head, so a holder's fence must be the head's fence. A player and
//! a hull that a re-home brought back leave again, and a hull whose lease an older head lowered still leaves its parent.
//!
//! ★ G-LOST-GRANT and G-LOOSE-DEAD-DEST d (ADDED with slice 2's part 2f; the step 1 plan's §3.73 item 9): a loose thing is
//! never lost where the orchestrator's question comes before its grant, and none leaves toward a dead shard. Both cells
//! read at each tick that some live shard has a copy of the thing, because T6 reads only that never two hold it.
//!
//! ★ G-COUNT FOR EACH THING and G-BURST b (ADDED with slice 2's part 2g; the step 1 plan's §3.75 item 5): G-RETIRED's
//! flights also read that the orchestrator's store holds no record of their hand-overs; and 100 crates cross out of
//! System 7 while 100 others cross into it, beside 900 that stand there: none is lost, none has two holders, nothing of
//! the hand-overs is left, and a crate in the burst moves bit for bit as it does alone.
//!
//! THE ORDER (PH42 item 3): this file runs FIRST on the code before part 3 (`67edfaa1`; the plan's §3.49), and then on
//! the build with no edit (§3.50). A cell that is red before part 3 shows an older defect. The tolerances are the
//! plan's, written before the first run (PH-Q14); a reading is printed, never asserted.
//!
//! THE TIER: the in-process harness (the virtual clock and the fault fabric), a real login through the gateway, and the
//! real shard profiles where the rig has them (M4–M6). The process cluster session stays owed (B74).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use vd_core::built::{BlueprintId, BuiltBody, BuiltFacts};
use vd_core::entity_kind::EntityKind;
use vd_core::fence::Fence;
use vd_core::geometry::{AoiConfig, Boundary, ContainmentBand, ParentCentre, RealmRegion};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::{AccountId, EntityId, NodeId, SessionId, UniverseTick};
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose, Tier, frame_for_realm};
use vd_harness::client::{InputCmd, ScriptedClient};
use vd_harness::fabric::{FaultFabric, LinkPolicy, SentCopy};
use vd_harness::topology::{InspectReport, Topology};
use vd_sim::io::MsgClass;
use vd_sim::io::mem::MemStore;
use vd_sim::stub::StubStats;
use vd_tests::coast::{CoastLine, LegReading, SeamReading, Trace, row_pose, seam, truth_row};
use vd_tests::{
    DEST, GALAXY, GALAXY_SEED, GATEWAY, HULL_NODE, HandOverCensus, HandOverSets, ORCH, SHARD,
    armed_rows_life_ticks, crossing_requests_refused, entity_head_node, hand_over_census,
    hand_over_sets, hull_crossing_cluster_durable_orch, hull_entity, hull_realm, live_sagas,
    p1_client, p2_cluster_cohost, p2_cluster_planet_in_system, plant_regions,
    plant_seed_neighbourhood_held, read_subject, realm_fence, saga_states,
};
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::{DirectoryKey, DirectoryReply, OwnerRecord};

const CLIENT: NodeId = NodeId(100);
const SYSTEM: RealmId = RealmId::System(7);
const PLANET: RealmId = RealmId::Planet(7);
/// The scenario rigs' tick (`stub_config`): every shard of these rigs steps 0.05 s, at the time factor 1.
const TICK_S: f64 = 0.05;
/// ★ THE LAW'S REACH FOR THE RIG'S WALKER (the step 1 plan's §3.48 item 1; G-REACH's first answer; ADDED after the second
/// run, §3.49). The rig's suit (push 40 m/s², top 2 m/s) and the human body (the legs: push 3 m/s², top 6 m/s; the jump
/// 2.906 m/s), at the cruise 2 m/s, with no pull, over the window of 20 steps of 0.05 s (1 s):
/// `(2 + min(40 × 1, max(6 − 2, 0)) + 2.906 + 0) × 1 = 8.906 m`.
const SUIT_WALKER_REACH_M: f64 = 8.906;
/// The same law for a player with no suit, thrown at 3 m/s with no pull (M3a): the legs are its one actuator,
/// `(3 + min(3 × 1, max(6 − 3, 0)) + 2.906 + 0) × 1 = 8.906 m`.
const THROWN_WALKER_REACH_M: f64 = 8.906;

// ── The reads: what a node holds, read off its own world (the harness's inspect surface carries no records) ──

fn world_of(topo: &mut Topology, node: NodeId) -> &mut bevy_ecs::world::World {
    topo.node_mut(node)
        .expect("the node is in the rig")
        .as_any_mut()
        .expect("a shard node opts into downcasting")
        .downcast_mut::<vd_node::ShardNode<vd_harness::fabric::FabricTransport>>()
        .expect("a shard node")
        .world_mut()
}

fn stats(topo: &mut Topology, node: NodeId) -> StubStats {
    world_of(topo, node).resource::<StubStats>().clone()
}

fn report(reports: &[(NodeId, InspectReport)], id: NodeId) -> &InspectReport {
    &reports
        .iter()
        .find(|(n, _)| *n == id)
        .expect("the node is in the rig")
        .1
}

fn now_on(topo: &mut Topology, node: NodeId) -> UniverseTick {
    world_of(topo, node)
        .resource::<vd_sim::runtime::ClockSample>()
        .universe_tick
}

/// Step at most `max` ticks until `cond` holds; the count of steps it took, or `None`.
/// Step the cluster one tick as the shipped client sees it. The shipped client never pauses at a cut: the cut is
/// server-timed since S6, and the gateway routes a stamped marker as an ordinary input. The harness's scripted client still
/// pauses at the marker it stamps, so it is resumed before each tick (★ CORRECTED after the first run, the step 1 plan's
/// §3.49: the paused client stopped the player's stick at its first crossing). A cluster with no client steps as it is.
fn tick(topo: &mut Topology) {
    if let Some(node) = topo.node_mut(CLIENT)
        && let Some(any) = node.as_any_mut()
        && let Some(client) = any.downcast_mut::<ScriptedClient>()
    {
        client.resume_input();
    }
    topo.step();
}

fn step_until(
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
struct Held {
    simulates: bool,
    copy: bool,
    records: Option<Vec<u8>>,
    suit: Option<bool>,
    pose: StampedPose,
}

fn held(topo: &mut Topology, node: NodeId, entity: EntityId) -> Option<Held> {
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

fn simulates_on(topo: &mut Topology, node: NodeId, entity: EntityId) -> bool {
    held(topo, node, entity).is_some_and(|h| h.simulates)
}

/// Change the player's dot on `node` in place (its walker or its pose): the cell's fixture, before any crossing.
fn with_player(
    topo: &mut Topology,
    node: NodeId,
    entity: EntityId,
    f: impl FnOnce(&mut vd_sim::stub::Dot),
) {
    let mut dots = world_of(topo, node).resource_mut::<vd_sim::stub::Dots>();
    let dot = dots
        .0
        .values_mut()
        .find(|d| d.entity == entity)
        .expect("the node holds the player");
    f(dot);
}

/// The anchor of the copy that `node` registered for `entity` (the place where it crossed), if any.
fn copy_anchor(topo: &mut Topology, node: NodeId, entity: EntityId) -> Option<LatticePos> {
    world_of(topo, node)
        .resource::<vd_sim::stub::GhostColliderRegistration>()
        .0
        .get(&entity)
        .map(|n| n.anchor)
}

fn copies_registered(topo: &mut Topology, node: NodeId) -> usize {
    world_of(topo, node)
        .resource::<vd_sim::stub::GhostColliderRegistration>()
        .0
        .len()
}

fn applied_count(topo: &mut Topology, node: NodeId, session: SessionId) -> usize {
    report(&topo.inspect_all(), node)
        .applied_inputs
        .iter()
        .filter(|(s, _)| *s == session)
        .count()
}

fn metres(p: &StampedPose) -> DVec3 {
    p.pos.delta_m(LatticePos::ORIGIN, p.frame.tier())
}

// ── The client: a player that holds its own stick ────────────────────────────────────────────────────────────

/// The stick the cell's player holds along one axis: +1 forward, −1 back, 0 still. The script reads it at each tick, so
/// the cell turns the player as a person at the keys would.
#[derive(Clone, Default)]
struct Stick(Arc<AtomicI32>);

impl Stick {
    fn set(&self, value: i32) {
        self.0.store(value, Ordering::SeqCst);
    }
}

/// A logged-in player whose script holds `stick` on the movement axis `axis` (0 is forward: the facing's −Z).
fn steered(fabric: &FaultFabric, stick: &Stick, axis: usize) -> ScriptedClient {
    let held_stick = stick.clone();
    p1_client(fabric, CLIENT, AccountId(1000), move |_view| {
        let mut movement = [0.0_f32; 3];
        #[allow(clippy::cast_precision_loss)]
        let value = held_stick.0.load(Ordering::SeqCst) as f32;
        movement[axis] = value;
        Some(InputCmd {
            movement,
            look: [0.0, 0.0],
        })
    })
}

/// Wait until the player's input applies on `node` and its walker holds state there, then five ticks more, so the suit's
/// first step has set its switch (the records then stay fixed while no switch key is pressed).
fn wait_until_live(topo: &mut Topology, node: NodeId, session: SessionId, subject: EntityId) {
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

// ── The regions: each cell plants its own, with the sizes it states (no seed fixture decides them) ───────────

/// The walk-scale containment band of every region here: a thing enters 2 m inside a shell and leaves 2 m outside it.
fn walk_band() -> ContainmentBand {
    ContainmentBand::for_containment_velocity_safe(2.0, 2.0, 2.0, TICK_S, 1.0)
        .expect("a valid walk-scale band")
}

const PLANET_AT_M: DVec3 = DVec3::new(2_000.0, 0.0, 0.0);
const PLANET_SHELL_M: f64 = 20.0;
const PLANET_SYSTEM_SHELL_M: f64 = 10_000.0;

/// The planet-and-star forest of M1–M3: an ambient root, System 7 (10 km), and Planet 7 (a 20 m shell) at
/// `planet_at_m` in System 7's frame (2 km from the star's centre in M1–M3; ★ PH44, M12: a centre off the cell's
/// corner, the step 1 plan's §3.54). The planet does not move: its stored centre is its place.
fn planet_in_system_forest_at(planet_at_m: DVec3) -> Vec<RealmRegion> {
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
fn boot_planet_cell(fabric: &FaultFabric, stick: &Stick) -> (Topology, SessionId, EntityId) {
    boot_planet_cell_at(fabric, stick, PLANET_AT_M)
}

/// [`boot_planet_cell`] with the planet's centre at `planet_at_m` (★ PH44, M12).
fn boot_planet_cell_at(
    fabric: &FaultFabric,
    stick: &Stick,
    planet_at_m: DVec3,
) -> (Topology, SessionId, EntityId) {
    let mut topo = p2_cluster_planet_in_system(fabric, 8);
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

fn galaxy() -> RealmId {
    RealmId::Galaxy(GALAXY_SEED)
}

/// One live region of the hull rig: `centre_m` in the PARENT's frame at the parent's tier; the region's own frame is its
/// realm's. Live interest bands, as the world's regions carry (a hull states its push to its parent only on the
/// interest cadence, and the cadence runs only for a forest whose bands are live).
fn live_region(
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

const BERTH_M: DVec3 = DVec3::new(0.0, 0.0, -30.0);
const HULL_SHELL_M: f64 = 20.0;
const SYSTEM_8_CENTRE_M: DVec3 = DVec3::new(0.0, 0.0, -3_000.0);
const SYSTEM_8_SHELL_M: f64 = 1_000.0;

fn hull_body() -> BuiltBody {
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
fn plant_hull_rig(topo: &mut Topology, system_7_shell_m: f64, berth: bool) {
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
fn boot_hull_cell(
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
fn boot_hull_cell_with_store(
    fabric: &FaultFabric,
    stick: &Stick,
    system_7_shell_m: f64,
    berth: bool,
) -> (Topology, MemStore, SessionId, EntityId) {
    let (mut topo, store) = hull_crossing_cluster_durable_orch(fabric, 8);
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
    (topo, store, session, subject)
}

/// The shards that hold the hull as a driven child now.
fn hull_holders(topo: &mut Topology) -> Vec<NodeId> {
    [SHARD, GALAXY, DEST]
        .into_iter()
        .filter(|node| {
            world_of(topo, *node)
                .resource::<vd_sim::stub::authored::MovingChildren>()
                .moves(hull_realm())
        })
        .collect()
}

// ── M1, M2, M6: a player out and back by its own stick ──────────────────────────────────────────────────────

/// The far side of a crossing out: the head moved and the far node simulates the player.
fn crossed_to(topo: &mut Topology, node: NodeId, subject: EntityId) -> bool {
    entity_head_node(topo, subject) == Some(node) && simulates_on(topo, node, subject)
}

/// THE OUT-AND-BACK WALK (M1, M6): out of the source's realm by the stick, on until the copy goes, back by the stick.
fn out_and_back_after_the_copy_goes(
    label: &str,
    topo: &mut Topology,
    stick: &Stick,
    session: SessionId,
    subject: EntityId,
    far: NodeId,
) {
    let shipped = held(topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the source holds the player's records");

    // (a) OUT, by the stick.
    stick.set(1);
    let out = step_until(topo, 600, |t| crossed_to(t, far, subject));
    assert!(
        out.is_some(),
        "[{label}] (a) the crossing out commits within 600 ticks of the first stick: head {:?}, sagas {:?}",
        entity_head_node(topo, subject),
        saga_states(topo),
    );
    let promoted_at = now_on(topo, far);
    // (b) The records crossed bit for bit.
    assert_eq!(
        held(topo, far, subject).and_then(|h| h.records),
        Some(shipped.clone()),
        "[{label}] (b) the far node holds the records the source shipped, bit for bit",
    );
    // (c) The source keeps the copy, and the far node registered it.
    assert_eq!(
        held(topo, SHARD, subject).map(|h| h.copy),
        Some(true),
        "[{label}] (c) the source keeps the player's copy after the promote",
    );
    let anchor =
        copy_anchor(topo, far, subject).expect("the far node registers the copy at the promote");

    // (c) ON, until the copy goes.
    let gone = step_until(topo, 3_000, |t| {
        stats(t, far).ghost_band_exits >= 1 && stats(t, SHARD).ghost_despawns >= 1
    });
    let at = held(topo, far, subject).expect("the far node holds the player");
    let from_anchor_m = at.pose.pos.delta_m(anchor, at.pose.frame.tier()).length();
    let ticks = now_on(topo, far).0.saturating_sub(promoted_at.0);
    println!(
        "[{label}] reading: the copy went {ticks} ticks after the promote, the player {from_anchor_m:.4} m from the \
         place it crossed, at {:.4} m/s (band exits {}, deletes at the source {})",
        at.pose.vel.length(),
        stats(topo, far).ghost_band_exits,
        stats(topo, SHARD).ghost_despawns,
    );
    assert!(
        gone.is_some(),
        "[{label}] (c) within 3 000 ticks the far node counts one band exit and the source one delete",
    );
    assert_eq!(
        held(topo, SHARD, subject).map(|h| h.copy),
        None,
        "[{label}] (c) the source holds no copy after the delete",
    );
    // ★ ADDED after the second run (the step 1 plan's §3.49): part 3's claim. The copy goes only once the player is past
    // the law's reach for its own motion, here the rig's suit at its cruise (`SUIT_WALKER_REACH_M`).
    assert!(
        from_anchor_m > SUIT_WALKER_REACH_M,
        "[{label}] (c) the copy goes only past the law's reach ({SUIT_WALKER_REACH_M} m): it went at {from_anchor_m} m",
    );

    // (d) BACK, by the stick.
    let applied_before = applied_count(topo, SHARD, session);
    stick.set(-1);
    let back = step_until(topo, 600, |t| crossed_to(t, SHARD, subject));
    assert!(
        back.is_some(),
        "[{label}] (d) the return commits within 600 ticks of the turn: head {:?}, sagas {:?}",
        entity_head_node(topo, subject),
        saga_states(topo),
    );
    assert_eq!(
        held(topo, SHARD, subject).and_then(|h| h.records),
        Some(shipped),
        "[{label}] (d) the source holds the same records again, bit for bit",
    );
    let resumed = step_until(topo, 120, |t| {
        applied_count(t, SHARD, session) > applied_before
    });
    assert!(
        resumed.is_some(),
        "[{label}] (d) the source applies the player's input again",
    );
    let settled = step_until(topo, 600, |t| live_sagas(t) == 0);
    assert!(
        settled.is_some(),
        "[{label}] the sagas settle: {:?}",
        saga_states(topo)
    );
    println!(
        "[{label}] reading: after the return the far node keeps {} copy registration(s), the source {}",
        copies_registered(topo, far),
        copies_registered(topo, SHARD),
    );
}

#[test]
fn m1_a_player_walks_out_of_its_planet_and_back_after_its_copy_goes() {
    let fabric = FaultFabric::new(0x0051_9301, 2);
    let stick = Stick::default();
    let (mut topo, session, subject) = boot_planet_cell(&fabric, &stick);
    out_and_back_after_the_copy_goes("M1", &mut topo, &stick, session, subject, DEST);
}

/// ★ THE CELL'S CONDITION (ADDED after the second run; the track's decision under PH30, the step 1 plan's §3.49): a
/// return lands on the copy where the seam's dead zone (the containment band's inset plus its outset, the walk a player
/// that turns back makes before it can enter again) is shorter than the player's reach. Here the dead zone is 4 m and
/// the reach 8.906 m (`SUIT_WALKER_REACH_M`). On a wider seam the copy goes first, and the return lands on a new dot, as
/// M1 (d) shows.
#[test]
fn m2_a_player_that_turns_back_at_its_promote_lands_on_its_copy() {
    let fabric = FaultFabric::new(0x0051_9302, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the planet holds the player's records");

    stick.set(1);
    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(out.is_some(), "the crossing out commits within 600 ticks");
    // At once: the stick turns back.
    stick.set(-1);
    let deletes_before = stats(&mut topo, SHARD).ghost_despawns;
    let landed_before = stats(&mut topo, SHARD).crossings_applied;
    // ★ ADDED after the second run (the step 1 plan's §3.49): the second run passed while the planet deleted the copy
    // before the return (deletes 0 → 1), so the return landed on a new dot and the cell did not test its claim. Each
    // event's tick is now read, and the claim is checked: the copy stays until the return's promote, and the return
    // lands on it.
    let mut deleted_at = None;
    let mut landed_at = None;
    let back = step_until(&mut topo, 600, |t| {
        let s = stats(t, SHARD);
        let n = now_on(t, SHARD).0;
        if deleted_at.is_none() && s.ghost_despawns > deletes_before {
            deleted_at = Some(n);
        }
        if landed_at.is_none() && s.crossings_applied > landed_before {
            landed_at = Some(n);
        }
        crossed_to(t, SHARD, subject)
    });
    println!(
        "[M2] reading: the return took {back:?} ticks; the planet deleted the copy at {deleted_at:?}, the return landed at \
         {landed_at:?}, its promote at {:?} (universe ticks)",
        back.map(|_| now_on(&mut topo, SHARD).0),
    );
    assert!(
        back.is_some(),
        "the return lands and its promote flips it within 600 ticks of the turn: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    assert_eq!(
        (deleted_at, landed_at.is_some()),
        (None, true),
        "the copy stays until the return's promote, and the return lands on it",
    );
    assert_eq!(
        held(&mut topo, SHARD, subject).and_then(|h| h.records),
        Some(shipped),
        "the planet holds the same records again, bit for bit",
    );
    assert!(
        step_until(&mut topo, 600, |t| live_sagas(t) == 0).is_some(),
        "the sagas settle: {:?}",
        saga_states(&mut topo),
    );
}

// ── M3: a player with no suit ───────────────────────────────────────────────────────────────────────────────

/// Take the suit off the player and set its velocity (the cell's fixture: a player thrown with no suit).
fn throw_without_suit(
    topo: &mut Topology,
    subject: EntityId,
    place_m: Option<DVec3>,
    vel_mps: DVec3,
) {
    let now = now_on(topo, SHARD);
    with_player(topo, SHARD, subject, |dot| {
        dot.walker
            .as_mut()
            .expect("the player holds its state")
            .suit = None;
        if let Some(place) = place_m {
            dot.pose = StampedPose::at_rest(dot.pose.frame, place, now);
        }
        dot.pose.vel = vel_mps;
    });
}

#[test]
fn m3a_a_player_with_no_suit_coasts_across_the_seam_with_its_speed() {
    let fabric = FaultFabric::new(0x0051_9331, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    let thrown = DVec3::new(0.0, 0.0, -3.0);
    throw_without_suit(&mut topo, subject, None, thrown);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the planet holds the player's records");
    // (e) ★ ADDED (ruling PH44; the step 1 plan's §3.54): each tick notes each holder's statement and System 7's head
    // book, for the one check of a coast at the cell's end.
    let thrown_at = held(&mut topo, SHARD, subject)
        .expect("the planet holds the player")
        .pose
        .universe_tick;
    let observe = |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        trace.note("planet", player_statement(t, SHARD, subject));
        trace.note("S7", player_statement(t, DEST, subject));
        trace.note_book("S7 book", head_book(t, DEST, SYSTEM));
    };
    let mut trace = Trace::default();

    let out = step_until(&mut topo, 600, |t| {
        observe(t, &mut trace);
        crossed_to(t, DEST, subject)
    });
    assert!(
        out.is_some(),
        "the coast carries the player across the seam within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let far = held(&mut topo, DEST, subject).expect("the star system holds the player");
    assert_eq!(
        far.suit,
        Some(false),
        "the star system's walker wears no suit"
    );
    assert_eq!(
        far.records,
        Some(shipped.clone()),
        "the records with no suit crossed, bit for bit"
    );
    let anchor = copy_anchor(&mut topo, DEST, subject)
        .expect("the star system registers the copy at the promote");
    let exits_before = stats(&mut topo, DEST).ghost_band_exits;
    let mut speeds = Vec::new();
    let mut exit_m = None;
    for n in 0..600 {
        tick(&mut topo);
        observe(&mut topo, &mut trace);
        let now = held(&mut topo, DEST, subject).expect("the star system holds the player");
        if n < 40 {
            speeds.push(now.pose.vel);
        }
        if exit_m.is_none() && stats(&mut topo, DEST).ghost_band_exits > exits_before {
            exit_m = Some(now.pose.pos.delta_m(anchor, now.pose.frame.tier()).length());
        }
        if n >= 40 && exit_m.is_some() {
            break;
        }
    }
    assert_eq!(
        far.pose.vel, thrown,
        "the speed at the promote is the speed the planet shipped, bit for bit"
    );
    assert!(
        speeds.iter().all(|v| *v == thrown),
        "no pull acts, so the speed stays the same, bit for bit: {speeds:?}",
    );
    println!(
        "[M3a] reading: the records are {} bytes; the copy went at {exit_m:?} m from the place it crossed",
        shipped.len(),
    );
    // ★ ADDED after the second run (the step 1 plan's §3.49): part 3's claim for a player with no suit. Its copy goes, and
    // only once the player is past the law's reach for its own motion (`THROWN_WALKER_REACH_M`).
    let exit_m = exit_m.expect("the copy goes within 600 ticks of the promote");
    assert!(
        exit_m > THROWN_WALKER_REACH_M,
        "the copy goes only past the law's reach ({THROWN_WALKER_REACH_M} m): it went at {exit_m} m",
    );

    // (e) ★ ADDED (PH44; §3.54): the one check over the path, from the first statement after the throw's first step:
    // the planet's realm, then System 7 (through the planet's static row).
    let line0 = CoastLine::from_statement(
        trace
            .first_from("planet", thrown_at.0 + 1)
            .expect("the planet stepped the thrown player"),
        TICK_S,
    );
    let t1 = trace
        .first_from("S7", 0)
        .expect("System 7 states the player")
        .universe_tick;
    let line1 = line0.carried(
        t1,
        planet_rig_system(),
        &planet_rig_truth(t1, PLANET_AT_M),
        0,
    );
    assert_coast(
        &trace,
        "[M3a (e)]",
        &[
            line0.check_all(
                "[M3a (e)] T1/T2 the planet's realm",
                trace.statements("planet", thrown_at.0 + 1..),
            ),
            line1.check_all("[M3a (e)] T1/T2 System 7", trace.statements("S7", ..)),
            static_rows(
                &trace,
                "S7 book",
                planet_rig_planet(),
                |at| planet_rig_truth(at, PLANET_AT_M),
                "[M3a (e)] T4 the planet's rows in System 7",
            ),
        ],
        &[(
            "[M3a (e)] T3 out of the planet",
            seam_at(&trace, ("planet", "S7 book", "S7"), t1),
        )],
    );
}

/// The pull of a body at `centre` (a point mass, `gm` in m³/s²): the field of the realm that holds the body.
fn pull_of(gm: f64, centre: DVec3) -> vd_core::law::FieldFn {
    vd_core::law::FieldFn(Arc::new(move |p: DVec3, _secs: f64| {
        let d = p - centre;
        let r2 = d.length_squared();
        -d * (gm / (r2 * r2.sqrt()))
    }))
}

#[test]
fn m3b_a_player_with_no_suit_falls_across_the_seam_by_the_bodys_pull() {
    // The planet's body: G·M 960 m³/s² at its centre. Thrown out at 8 m/s from 15 m, the player climbs to 30 m (past the
    // shell's outer edge, 22 m) and falls back.
    const GM: f64 = 960.0;
    let fabric = FaultFabric::new(0x0051_9332, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    // Each realm states the body's pull: the planet at its own centre, the star system at the place it authors for it.
    world_of(&mut topo, SHARD).insert_resource(vd_sim::stub::drive::RealmField(Some(pull_of(
        GM,
        DVec3::ZERO,
    ))));
    world_of(&mut topo, DEST).insert_resource(vd_sim::stub::drive::RealmField(Some(pull_of(
        GM,
        PLANET_AT_M,
    ))));
    throw_without_suit(
        &mut topo,
        subject,
        Some(DVec3::new(0.0, 0.0, -15.0)),
        DVec3::new(0.0, 0.0, -8.0),
    );

    // UP: the throw carries the player out.
    let up = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(
        up.is_some(),
        "the throw carries the player out of the planet: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let top = held(&mut topo, DEST, subject).expect("the star system holds the player");
    assert_eq!(
        top.suit,
        Some(false),
        "the star system's walker wears no suit"
    );
    let speed_at_up = top.pose.vel.length();

    // DOWN: the pull brings it back across the seam. The slowest speed on the star system is the top of the climb.
    let mut slowest = f64::INFINITY;
    let down = step_until(&mut topo, 1_200, |t| {
        if let Some(h) = held(t, DEST, subject).filter(|h| h.simulates) {
            slowest = slowest.min(h.pose.vel.length());
        }
        crossed_to(t, SHARD, subject)
    });
    assert!(
        down.is_some(),
        "the pull brings the player back into the planet: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let fell = held(&mut topo, SHARD, subject).expect("the planet holds the player");
    assert_eq!(fell.suit, Some(false), "the planet's walker wears no suit");
    let speed_at_down = fell.pose.vel.length();
    println!(
        "[M3b] reading: {speed_at_up:.6} m/s at the promote up, {slowest:.6} m/s at the slowest, {speed_at_down:.6} m/s \
         at the promote down, {:.4} m from the planet's centre",
        metres(&fell.pose).length(),
    );
    assert!(
        speed_at_down > slowest,
        "the player falls toward the body: {speed_at_down} m/s at the promote down against {slowest} m/s at the top",
    );
}

// ── M4: a player boards a hull by its suit; its stick flies the hull to the next star system ──────────────────

#[test]
fn m4_a_player_boards_a_hull_and_its_stick_flies_the_hull_to_the_next_system() {
    let fabric = FaultFabric::new(0x0051_9304, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("System 7 holds the player's records");
    let pushes_before = stats(&mut topo, SHARD).child_drive_received;

    // (a) BOARD: the player flies by its suit into the hull's shell.
    stick.set(1);
    let boarded = step_until(&mut topo, 600, |t| crossed_to(t, HULL_NODE, subject));
    assert!(
        boarded.is_some(),
        "(a) the boarding commits within 600 ticks of the first stick: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    assert_eq!(
        held(&mut topo, HULL_NODE, subject).and_then(|h| h.records),
        Some(shipped),
        "(a) the ship shard holds the records System 7 shipped, the suit included, bit for bit",
    );

    // The stick flies the hull for one second, then the hull coasts.
    let mut head_moved = Vec::new();
    for _ in 0..20 {
        tick(&mut topo);
        let head = entity_head_node(&mut topo, subject);
        if head != Some(HULL_NODE) {
            head_moved.push(head);
        }
    }
    stick.set(0);
    // (b) The hull's push reaches System 7.
    let pushed = step_until(&mut topo, 200, |t| {
        stats(t, SHARD).child_drive_received > pushes_before
    });
    assert!(
        pushed.is_some(),
        "(b) the push of the hull under the player's stick reaches System 7",
    );

    // (c) OUT to the galaxy, IN to System 8.
    let mut galaxy_held = false;
    let mut hull_copies = 0_usize;
    let into_8 = step_until(&mut topo, 4_000, |t| {
        let head = entity_head_node(t, subject);
        if head != Some(HULL_NODE) {
            head_moved.push(head);
        }
        for node in [SHARD, GALAXY, DEST, HULL_NODE] {
            if world_of(t, node)
                .resource::<vd_sim::stub::GhostColliderRegistration>()
                .0
                .contains_key(&hull_entity())
            {
                hull_copies += 1;
            }
        }
        let holders = hull_holders(t);
        galaxy_held |= holders == vec![GALAXY];
        holders == vec![DEST]
    });
    assert!(
        into_8.is_some(),
        "(c) the hull leaves System 7 for the galaxy and enters System 8 within 4 000 ticks: holders {:?}",
        hull_holders(&mut topo),
    );
    assert!(galaxy_held, "(c) the galaxy held the hull on the way");
    assert_eq!(hull_copies, 0, "(d) no node registers a copy of the hull");
    assert_eq!(
        head_moved,
        Vec::<Option<NodeId>>::new(),
        "(e) the player's head stays on the ship shard while the hull crosses",
    );
    println!(
        "[M4] reading: the player's copy on System 7: {:?}; the ship shard registers it: {}; the ship shard's band \
         exits {}, skips {}",
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        copy_anchor(&mut topo, HULL_NODE, subject).is_some(),
        stats(&mut topo, HULL_NODE).ghost_band_exits,
        stats(&mut topo, HULL_NODE).ghost_feed_skipped,
    );
    // ★ ADDED after the second run (the step 1 plan's §3.49): the verdict on the boarded player's copy. The hull is in
    // System 8, so the copy that System 7's node keeps at the boarding place is near nothing of the player. The claim: once
    // its hull has left the star system, no node keeps a copy of the player there, and the ship shard registers none.
    // Part 3 does not reach it (a pilot states no reach, and the seam itself moved); REGISTERED as the seam that left.
    assert_eq!(
        (
            held(&mut topo, SHARD, subject).map(|h| h.copy),
            copy_anchor(&mut topo, HULL_NODE, subject).is_some(),
        ),
        (None, false),
        "(f) after its hull left System 7, System 7's node keeps no copy of the player and the ship shard registers none",
    );
}

// ── PH44: the one check of a coast across every crossing (the step 1 plan's §3.54) ──────────────────────────

/// ★ A VELOCITY OFF THE nm/s GRID (§3.54): the seeds of M10, M11 and M12 and M14's hull move along each axis, mostly
/// along −Z.
const OFF_GRID_VEL: DVec3 = DVec3::new(0.012_345_678_9, -0.006_543_2, -3.000_001_7);

/// The hull's own frame.
fn hull_frame() -> FrameRef {
    FrameRef::ShipLocal {
        ship: hull_entity(),
    }
}

/// A realm's own frame.
fn frame_of(realm: RealmId) -> FrameRef {
    frame_for_realm(realm, None).expect("a seeded realm resolves a frame")
}

/// `realm`'s head book on `node`, if it published one: the book a hop converted through at its instant.
fn head_book(topo: &mut Topology, node: NodeId, realm: RealmId) -> Option<PlacementBook> {
    world_of(topo, node)
        .resource::<vd_sim::stub::Placements>()
        .0
        .head(realm)
        .cloned()
}

/// A player's statement on `node`: its pose where the node holds its records and does not keep it as a copy.
fn player_statement(topo: &mut Topology, node: NodeId, subject: EntityId) -> Option<StampedPose> {
    held(topo, node, subject)
        .filter(|h| !h.copy && h.records.is_some())
        .map(|h| h.pose)
}

/// Notes a loose thing's statement on each `(name, arriving name, node)`: under the name in any state, and under the
/// arriving name where it is a fresh arrival (the converted pose before its first step there).
fn note_loose(
    topo: &mut Topology,
    trace: &mut Trace,
    entity: EntityId,
    holders: &[(&'static str, &'static str, NodeId)],
) {
    for &(name, arriving, node) in holders {
        let held = world_of(topo, node)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&entity)
            .map(|t| {
                (
                    t.pose,
                    matches!(t.status, vd_sim::stub::TransientStatus::Arriving { .. }),
                )
            });
        trace.note(name, held.map(|(pose, _)| pose));
        trace.note(
            arriving,
            held.filter(|(_, fresh)| *fresh).map(|(pose, _)| pose),
        );
    }
}

/// Seed a loose thing on `node` in `frame` at `place_m` with `vel`, under `realm`'s lease: the cell's fixture. Its pose
/// as seeded (no write made it).
#[allow(clippy::too_many_arguments)]
fn seed_loose(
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
                prev_offset: pose.pos,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
    pose
}

/// THE GALAXY'S TRUTH BOOK at `at`, by the rig's own numbers: System 7 at the galaxy's centre, System 8 3 km down −Z.
fn galaxy_truth(at: UniverseTick) -> PlacementBook {
    let row = |m: DVec3| {
        truth_row(
            LatticePos::from_metres(m, Tier::Galaxy),
            DVec3::ZERO,
            DQuat::IDENTITY,
        )
    };
    PlacementBook::new(
        frame_of(galaxy()),
        at,
        vec![
            (frame_of(SYSTEM), row(DVec3::ZERO)),
            (frame_of(RealmId::System(8)), row(SYSTEM_8_CENTRE_M)),
        ],
    )
}

/// The hull's TRUE LINE in System 7's frame: at its berth, with `vel` and `facing` since `from` (the rig's adoption).
fn hull_line(vel: DVec3, facing: DQuat, from: UniverseTick) -> CoastLine {
    CoastLine::seeded(
        StampedPose {
            frame: frame_of(SYSTEM),
            pos: LatticePos::from_metres(BERTH_M, Tier::Fine),
            vel,
            orient: facing,
            universe_tick: from,
        },
        TICK_S,
    )
}

/// SYSTEM 7'S TRUTH BOOK at `at` in the hull rig: the hull's row from its true line.
fn system_7_truth(at: UniverseTick, hull: &CoastLine) -> PlacementBook {
    let truth = hull.truth_at(at);
    PlacementBook::new(
        frame_of(SYSTEM),
        at,
        vec![(hull_frame(), truth_row(truth.pos, truth.vel, truth.orient))],
    )
}

/// System 7's frame in the planet rig.
fn planet_rig_system() -> FrameRef {
    FrameRef::SystemSpace { system_seed: 7 }
}

/// The planet's frame in the planet rig.
fn planet_rig_planet() -> FrameRef {
    FrameRef::PlanetCentered { planet_seed: 7 }
}

/// SYSTEM 7'S TRUTH BOOK at `at` in the planet rig: the planet's centre at `planet_at_m`, a static row.
fn planet_rig_truth(at: UniverseTick, planet_at_m: DVec3) -> PlacementBook {
    PlacementBook::new(
        planet_rig_system(),
        at,
        vec![(
            planet_rig_planet(),
            truth_row(
                LatticePos::from_metres(planet_at_m, planet_rig_system().tier()),
                DVec3::ZERO,
                DQuat::IDENTITY,
            ),
        )],
    )
}

/// The hop's instant: the first fresh arrival noted under `arriving` at a stamp of `after` or later.
fn hop_at(trace: &Trace, arriving: &'static str, after: UniverseTick) -> UniverseTick {
    trace
        .first_from(arriving, after.0)
        .unwrap_or_else(|| {
            panic!("a fresh arrival is noted under {arriving:?} at or after {after:?}")
        })
        .universe_tick
}

/// T3 at the hop whose receiver states the thing first at `first_at` (§3.54): the `source`'s last statement at or
/// before `first_at` (the statement it shipped: its hop's instant `T`), mapped through the `author`'s head book at `T`,
/// against the `receiver`'s first statement, carried on over the gap. ★ CORRECTED after the first run (the step 1
/// plan's §3.55): the source's statement AT `first_at` holds for a loose thing only (the receiver notes its converted
/// pose before its first step, at `T`); a walker's receiver steps the gap in the tick it lands it, so its first
/// statement is later than `T`, and its source states nothing after `T`.
fn seam_at(
    trace: &Trace,
    (source, author, receiver): (&'static str, &'static str, &'static str),
    first_at: UniverseTick,
) -> SeamReading {
    let first = trace
        .at(receiver, first_at.0)
        .unwrap_or_else(|| panic!("{receiver} holds a statement at {first_at:?}"));
    let from = *trace
        .statements(source, ..=first_at.0)
        .last()
        .unwrap_or_else(|| panic!("{source} holds a statement at or before {first_at:?}"));
    let book = trace.book(author, from.universe_tick.0).unwrap_or_else(|| {
        panic!(
            "{author} holds a head book at the hop's instant {:?}",
            from.universe_tick
        )
    });
    seam(&from, book, &first, TICK_S)
}

/// T4 for a static row (§3.54): `author`'s row of `frame` at each instant, against the truth book's row (no write
/// makes a static row, so the bound is the double's own rounding).
fn static_rows(
    trace: &Trace,
    author: &'static str,
    frame: FrameRef,
    truth: impl Fn(UniverseTick) -> PlacementBook,
    label: &str,
) -> LegReading {
    let rows = trace.rows(author, frame);
    let first = rows
        .first()
        .unwrap_or_else(|| panic!("{author} states a row of {frame:?}"));
    let truth_pose =
        row_pose(&truth(first.universe_tick), frame).expect("the truth book holds the row");
    CoastLine::from_statement(truth_pose, TICK_S).check_all(label, rows.iter())
}

/// THE READINGS OF A PATH, printed before any assert (a red cell shows every leg's numbers), then each asserted.
fn assert_coast(trace: &Trace, cell: &str, legs: &[LegReading], seams: &[(&str, SeamReading)]) {
    let holders = trace.holders();
    let t6 = format!("{cell} T6 one holder at each tick");
    for leg in legs {
        println!("{}", leg.line());
    }
    for (label, reading) in seams {
        println!("{}", reading.line(label));
    }
    println!("{}", holders.line(&t6));
    for leg in legs {
        leg.assert_within();
    }
    for (label, reading) in seams {
        reading.assert_within(label);
    }
    holders.assert_one(&t6);
}

/// ★ T6 (ADDED after the run; the step 1 plan's §3.55): the holders at this tick, read by HR2's two per-tick laws over
/// every node's report ([`Trace::note_holders`]).
fn note_holders(topo: &mut Topology, trace: &mut Trace) {
    let at = now_on(topo, SHARD);
    let reports = topo.inspect_all();
    trace.note_holders(at, &reports);
}

// ── M5: a loose thing coasts out of the hull into its star system and on into the galaxy ─────────────────────

fn loose_pose(topo: &mut Topology, node: NodeId, entity: EntityId) -> Option<StampedPose> {
    world_of(topo, node)
        .resource::<vd_sim::stub::OwnedTransients>()
        .0
        .get(&entity)
        .map(|t| t.pose)
}

#[test]
fn m5_a_loose_thing_coasts_out_of_a_hull_into_its_star_system_and_on_into_the_galaxy() {
    let fabric = FaultFabric::new(0x0051_9305, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let debris = EntityId::pack(EntityKind::Debris, HULL_NODE.0 as u32, 1, 0);
    let hull_frame = FrameRef::ShipLocal {
        ship: hull_entity(),
    };
    let start_m = DVec3::new(0.0, 0.0, -5.0);
    let vel = DVec3::new(0.0, 0.0, -3.0);
    let fence = realm_fence(&mut topo, hull_realm());
    let seeded_at = now_on(&mut topo, HULL_NODE);
    let pose = StampedPose {
        vel,
        ..StampedPose::at_rest(hull_frame, start_m, seeded_at)
    };
    world_of(&mut topo, HULL_NODE)
        .resource_mut::<vd_sim::stub::OwnedTransients>()
        .0
        .insert(
            debris,
            vd_sim::stub::Transient {
                pose,
                anchor_fence: fence,
                status: vd_sim::stub::TransientStatus::Held { outbound: None },
                prev_offset: pose.pos,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );

    let copies = |t: &mut Topology| {
        [SHARD, GALAXY, DEST, HULL_NODE]
            .into_iter()
            .map(|node| {
                usize::from(
                    world_of(t, node)
                        .resource::<vd_sim::stub::GhostColliderRegistration>()
                        .0
                        .contains_key(&debris),
                )
            })
            .sum::<usize>()
    };
    // (e) ★ ADDED (ruling PH44; the step 1 plan's §3.54): the one check of a coast over the whole path. Each tick notes
    // each holder's statement and each author's head book.
    let observe = |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            debris,
            &[
                ("hull", "hull arriving", HULL_NODE),
                ("S7", "S7 arriving", SHARD),
                ("galaxy", "galaxy arriving", GALAXY),
            ],
        );
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);

    // (a) OUT of the hull, into System 7. The ship shard's place of it is kept at each tick, by the pose's own stamp.
    let mut in_hull: BTreeMap<u64, DVec3> = BTreeMap::new();
    let into_7 = step_until(&mut topo, 600, |t| {
        observe(t, &mut trace);
        if let Some(p) = loose_pose(t, HULL_NODE, debris) {
            in_hull.insert(p.universe_tick.0, metres(&p));
        }
        loose_pose(t, SHARD, debris).is_some()
    });
    assert!(
        into_7.is_some(),
        "(a) System 7 holds the loose thing within 600 ticks: on the ship shard {:?}",
        loose_pose(&mut topo, HULL_NODE, debris),
    );
    // (a′) ★ ADDED after the second run (the step 1 plan's §3.49; this tolerance written before its run): THE SEAM'S OWN
    // STEP. Each frame's place is read off the true line (the hull's frame: the start plus the coast; System 7: the berth
    // plus that). At System 7's first stamp, its offset from the line is within one step's grid bound (0.5 µm on each
    // axis) of the ship shard's offset at the same stamp; where the ship shard holds no sample at that stamp, the bound
    // grows by 0.5 µm a step from its last sample before it.
    let first_7 = loose_pose(&mut topo, SHARD, debris).expect("System 7 holds the loose thing");
    let s7 = first_7.universe_tick.0;
    let (sh, hull_m) = in_hull
        .range(..=s7)
        .next_back()
        .map(|(s, m)| (*s, *m))
        .expect("the ship shard held the loose thing before System 7 did");
    #[allow(clippy::cast_precision_loss)]
    let line = |s: u64| start_m + vel * ((s - seeded_at.0) as f64 * TICK_S);
    let seam_m = ((metres(&first_7) - BERTH_M - line(s7)) - (hull_m - line(sh)))
        .abs()
        .max_element();
    // ★ CORRECTED (PH44; the step 1 plan's §3.55): the bound through the one count of writes every coast check reads,
    // the value unchanged (0.5 µm a write).
    let seam_bound_m = vd_core::law::record_drift_bound_m(1 + s7 - sh);
    println!(
        "[M5] reading: the seam's own step {:.4} µm (System 7's first stamp {s7}, the ship shard's sample at {sh}; the \
         bound {:.4} µm)",
        seam_m * 1.0e6,
        seam_bound_m * 1.0e6,
    );
    assert!(
        seam_m <= seam_bound_m,
        "(a′) the seam adds no step past one step's grid bound: {seam_m} m against {seam_bound_m} m",
    );
    // (b) Its place is the berth plus its own coast, and its velocity the seeded one, at every tick in System 7.
    let mut worst_m = 0.0_f64;
    let mut speeds_off = Vec::new();
    let mut ticks_in_7 = 0;
    // ★ CORRECTED after the first run (the step 1 plan's §3.49): the first run held the place to 1 µm and FAILED as
    // written (31.75 µm at the 157th step). The cause is the record's grid, which rounds a steady step one way (0.2 µm a
    // step at 3 m/s, the same in the hull's frame and in System 7; the hull stays at its berth bit for bit). PH40 kept
    // that grid's bound as the claim for a coasting thing: at most 0.5 µm a step off its true line on each axis. The
    // check is now that claim, at each sampled step.
    let mut worst_share = 0.0_f64;
    for _ in 0..40 {
        let Some(at) = loose_pose(&mut topo, SHARD, debris) else {
            break;
        };
        ticks_in_7 += 1;
        let steps = at.universe_tick.0 - seeded_at.0;
        #[allow(clippy::cast_precision_loss)]
        let since_s = steps as f64 * TICK_S;
        let expected = BERTH_M + start_m + vel * since_s;
        let off_m = (metres(&at) - expected).abs().max_element();
        worst_m = worst_m.max(off_m);
        // ★ CORRECTED (PH44; §3.55): the same bound through the one count of writes, the value unchanged.
        let bound_m = vd_core::law::record_drift_bound_m(steps);
        worst_share = worst_share.max(off_m / bound_m);
        if at.vel != vel {
            speeds_off.push(at.vel);
        }
        tick(&mut topo);
        observe(&mut topo, &mut trace);
    }
    println!(
        "[M5] reading: in System 7 for {ticks_in_7} sampled ticks, the place at most {:.3} µm off the berth plus the \
         coast, at most {:.3} of the grid's bound",
        worst_m * 1.0e6,
        worst_share,
    );
    assert!(
        worst_share <= 1.0,
        "(b) the place in System 7 is the berth plus the coast within the grid's bound (PH40: 0.5 µm a step on each \
         axis): at most {worst_m} m, {worst_share} of the bound"
    );
    assert_eq!(
        speeds_off,
        Vec::<DVec3>::new(),
        "(b) the velocity is the seeded one, bit for bit"
    );
    assert_eq!(copies(&mut topo), 0, "(c) no node registers a copy of it");

    // (d) ON into the galaxy.
    let into_galaxy = step_until(&mut topo, 4_000, |t| {
        observe(t, &mut trace);
        loose_pose(t, GALAXY, debris).is_some()
    });
    assert!(
        into_galaxy.is_some(),
        "(d) the galaxy holds the loose thing within 4 000 ticks: in System 7 {:?}",
        loose_pose(&mut topo, SHARD, debris),
    );
    let in_galaxy = loose_pose(&mut topo, GALAXY, debris).expect("the galaxy holds it");
    assert_eq!(
        in_galaxy.vel, vel,
        "(d) the velocity in the galaxy is the seeded one, bit for bit"
    );
    assert_eq!(copies(&mut topo), 0, "(c) no node registers a copy of it");

    // (e) ★ ADDED (PH44; §3.54): 40 ticks in the galaxy, then the one check over the path: the hull's realm, System 7
    // (through the still hull's row), and the galaxy (through System 7's static row, a tier change).
    for _ in 0..40 {
        tick(&mut topo);
        observe(&mut topo, &mut trace);
    }
    let still_hull = hull_line(DVec3::ZERO, DQuat::IDENTITY, UniverseTick(0));
    let t1 = hop_at(&trace, "S7 arriving", UniverseTick(0));
    let t2 = hop_at(&trace, "galaxy arriving", t1);
    let line0 = CoastLine::seeded(pose, TICK_S);
    let line1 = line0.carried(
        t1,
        frame_of(SYSTEM),
        &system_7_truth(t1, &still_hull),
        still_hull.writes(t1),
    );
    let line2 = line1.carried(t2, frame_of(galaxy()), &galaxy_truth(t2), 0);
    let hull_rows = trace.rows("S7 book", hull_frame);
    assert_coast(
        &trace,
        "[M5 (e)]",
        &[
            line0.check_all(
                "[M5 (e)] T1/T2 the hull's realm (the ship's shard)",
                trace.statements("hull", ..),
            ),
            line1.check_all("[M5 (e)] T1/T2 System 7", trace.statements("S7", ..)),
            line2.check_all("[M5 (e)] T1/T2 the galaxy", trace.statements("galaxy", ..)),
            still_hull.check_all("[M5 (e)] T4 the hull's rows in System 7", hull_rows.iter()),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M5 (e)] T4 System 7's rows in the galaxy",
            ),
        ],
        &[
            (
                "[M5 (e)] T3 out of the hull",
                seam_at(&trace, ("hull", "S7 book", "S7"), t1),
            ),
            (
                "[M5 (e)] T3 into the galaxy",
                seam_at(&trace, ("S7", "galaxy book", "galaxy"), t2),
            ),
        ],
    );
}

// ── M10–M14: the one check of a coast on new paths (ruling PH44; the step 1 plan's §3.54) ─────────────────────

/// Step `max` ticks at most until `cond`, noting each tick; panics with `what` past the budget (T5).
fn hop_within(
    topo: &mut Topology,
    trace: &mut Trace,
    observe: &dyn Fn(&mut Topology, &mut Trace),
    max: u64,
    what: &str,
    mut cond: impl FnMut(&mut Topology, &Trace) -> bool,
) -> u64 {
    let took = step_until(topo, max, |t| {
        observe(t, trace);
        cond(t, trace)
    });
    took.unwrap_or_else(|| panic!("T5: {what} within {max} ticks"))
}

/// Step `n` ticks, noting each.
fn note_ticks(
    topo: &mut Topology,
    trace: &mut Trace,
    observe: &dyn Fn(&mut Topology, &mut Trace),
    n: u32,
) {
    for _ in 0..n {
        tick(topo);
        observe(topo, trace);
    }
}

#[test]
fn m10_a_loose_thing_passes_through_a_berthed_hull_and_on_into_the_galaxy() {
    let fabric = FaultFabric::new(0x0051_9310, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let thing = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let seed = seed_loose(
        &mut topo,
        SHARD,
        SYSTEM,
        thing,
        frame_of(SYSTEM),
        DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37),
        OFF_GRID_VEL,
    );
    // ★ A READING OF T6's CAUSE (ADDED after the run; §3.55): each change of System 7's state of the thing, with the
    // clock's tick. Two hand-overs from System 7 at one realm fence show one batch id.
    let s7_states = std::cell::RefCell::new(Vec::<(u64, String)>::new());
    let s7_states_ref = &s7_states;
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            thing,
            &[
                ("S7", "S7 arriving", SHARD),
                ("hull", "hull arriving", HULL_NODE),
                ("galaxy", "galaxy arriving", GALAXY),
            ],
        );
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
        let state = world_of(t, SHARD)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&thing)
            .map_or_else(|| "none".to_owned(), |x| format!("{:?}", x.status));
        let at = now_on(t, SHARD).0;
        let mut states = s7_states_ref.borrow_mut();
        if states.last().map(|(_, last)| last) != Some(&state) {
            states.push((at, state));
        }
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);
    // T5: into the hull (600 ticks), out of it (600), into the galaxy (4 000), and 40 ticks there.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "the ship's shard holds the thing",
        |t, _| loose_pose(t, HULL_NODE, thing).is_some(),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "System 7 holds the thing again",
        |_, tr| tr.first_from("S7 arriving", 0).is_some(),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        4_000,
        "the galaxy holds the thing",
        |t, _| loose_pose(t, GALAXY, thing).is_some(),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);
    for (at, state) in s7_states.borrow().iter() {
        println!("[M10] reading: System 7's state of the thing from tick {at}: {state}");
    }
    let still_hull = hull_line(DVec3::ZERO, DQuat::IDENTITY, UniverseTick(0));
    let t1 = hop_at(&trace, "hull arriving", UniverseTick(0));
    let t2 = hop_at(&trace, "S7 arriving", t1);
    let t3 = hop_at(&trace, "galaxy arriving", t2);
    let line0 = CoastLine::seeded(seed, TICK_S);
    let line1 = line0.carried(
        t1,
        hull_frame(),
        &system_7_truth(t1, &still_hull),
        still_hull.writes(t1),
    );
    let line2 = line1.carried(
        t2,
        frame_of(SYSTEM),
        &system_7_truth(t2, &still_hull),
        still_hull.writes(t2),
    );
    let line3 = line2.carried(t3, frame_of(galaxy()), &galaxy_truth(t3), 0);
    let hull_rows = trace.rows("S7 book", hull_frame());
    assert_coast(
        &trace,
        "[M10]",
        &[
            line0.check_all(
                "[M10] T1/T2 System 7, before the hull",
                trace.statements("S7", ..t2.0),
            ),
            line1.check_all(
                "[M10] T1/T2 the hull's realm (the ship's shard)",
                trace.statements("hull", ..),
            ),
            line2.check_all(
                "[M10] T1/T2 System 7, after the hull",
                trace.statements("S7", t2.0..),
            ),
            line3.check_all("[M10] T1/T2 the galaxy", trace.statements("galaxy", ..)),
            still_hull.check_all("[M10] T4 the hull's rows in System 7", hull_rows.iter()),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M10] T4 System 7's rows in the galaxy",
            ),
        ],
        &[
            (
                "[M10] T3 into the hull",
                seam_at(&trace, ("S7", "S7 book", "hull"), t1),
            ),
            (
                "[M10] T3 out of the hull",
                seam_at(&trace, ("hull", "S7 book", "S7"), t2),
            ),
            (
                "[M10] T3 into the galaxy",
                seam_at(&trace, ("S7", "galaxy book", "galaxy"), t3),
            ),
        ],
    );
}

/// System 7 adopts the hull again at its berth, with `vel` and `facing` (the facing on its grid): the cell's fixture.
/// The instant the record speaks at, and the hull's true line from it. ★ CORRECTED after the first run (the step 1
/// plan's §3.55): the record speaks at the writer's last pass (the next pass steps it one step a tick from there), and
/// that pass ran one tick before the clock that `now_on` reads between ticks (RUN: the head book's instant is that
/// clock less one; the cause, that a shard takes the clock's word late in its tick, is read from the order record's
/// example, not measured). The first form took the clock's tick and put the true line one step behind the rows. And the
/// speed may stand off its grid (M14's does): the seed's write counts it; only the facing must stand on its grid, as
/// the truth's row reads it.
fn move_the_hull(topo: &mut Topology, vel: DVec3, facing: DQuat) -> (UniverseTick, CoastLine) {
    let berth = LatticePos::from_metres(BERTH_M, Tier::Fine);
    let record =
        vd_sim::stub::authored::AuthoredMotion::new(berth, vel, facing, DVec3::ZERO, Tier::Fine);
    assert_eq!(
        record.orient(),
        facing,
        "the rig's facing stands on the record's grid",
    );
    let at = head_book(topo, SHARD, SYSTEM)
        .expect("System 7 publishes its head book")
        .at();
    world_of(topo, SHARD)
        .resource_mut::<vd_sim::stub::authored::MovingChildren>()
        .adopt(hull_realm(), record, at);
    (at, hull_line(vel, facing, at))
}

/// A facing of 30° about (0.3, 1, 0.2), written onto the facing's grid: one write leaves it as it is.
fn turned_facing() -> DQuat {
    let turn = DQuat::from_axis_angle(DVec3::new(0.3, 1.0, 0.2).normalize(), 30_f64.to_radians());
    let on_grid = vd_sim::stub::authored::AuthoredMotion::new(
        LatticePos::ORIGIN,
        DVec3::ZERO,
        turn,
        DVec3::ZERO,
        Tier::Fine,
    )
    .orient();
    assert_ne!(on_grid, DQuat::IDENTITY, "the facing is turned");
    on_grid
}

#[test]
fn m11_a_loose_thing_leaves_a_moving_turned_hull_into_its_star_system() {
    let fabric = FaultFabric::new(0x0051_9311, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 1_000.0, true);
    let (moved_at, hull) = move_the_hull(&mut topo, DVec3::new(1.0, 0.5, -0.7), turned_facing());
    let skew_before = stats(&mut topo, SHARD).placement_skew_clamped;
    let thing = EntityId::pack(EntityKind::Debris, HULL_NODE.0 as u32, 1, 0);
    let seed = seed_loose(
        &mut topo,
        HULL_NODE,
        hull_realm(),
        thing,
        hull_frame(),
        DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37),
        OFF_GRID_VEL,
    );
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            thing,
            &[
                ("hull", "hull arriving", HULL_NODE),
                ("S7", "S7 arriving", SHARD),
            ],
        );
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);
    // T5: out of the moving hull (600 ticks), and 40 ticks in System 7.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "System 7 holds the thing",
        |t, _| loose_pose(t, SHARD, thing).is_some(),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);
    println!(
        "[M11] reading: System 7's placement_skew_clamped {skew_before} before, {} after",
        stats(&mut topo, SHARD).placement_skew_clamped,
    );

    let t1 = hop_at(&trace, "S7 arriving", UniverseTick(0));
    let line0 = CoastLine::seeded(seed, TICK_S);
    let line1 = line0.carried(
        t1,
        frame_of(SYSTEM),
        &system_7_truth(t1, &hull),
        hull.writes(t1),
    );
    // The rows from the first pass after the adoption (the book of the adoption's own tick is older than it).
    let hull_rows: Vec<StampedPose> = trace
        .rows("S7 book", hull_frame())
        .into_iter()
        .filter(|row| row.universe_tick > moved_at)
        .collect();
    assert_coast(
        &trace,
        "[M11]",
        &[
            line0.check_all(
                "[M11] T1/T2 the moving, turned hull's realm (the ship's shard)",
                trace.statements("hull", ..),
            ),
            line1.check_all("[M11] T1/T2 System 7 (turned)", trace.statements("S7", ..)),
            hull.check_all(
                "[M11] T4 the moving hull's rows in System 7",
                hull_rows.iter(),
            ),
        ],
        &[(
            "[M11] T3 out of the moving, turned hull",
            seam_at(&trace, ("hull", "S7 book", "S7"), t1),
        )],
    );
}

/// M12's planet: its centre off the cell's corner in System 7's frame (§3.54).
const PLANET_OFF_CELL_M: DVec3 = DVec3::new(2_000.000_123_4, -0.000_045_6, 0.000_078_9);

#[test]
fn m12_a_loose_thing_passes_through_a_planets_realm_whose_centre_is_off_the_grid() {
    let fabric = FaultFabric::new(0x0051_9312, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_planet_cell_at(&fabric, &stick, PLANET_OFF_CELL_M);
    let thing = EntityId::pack(EntityKind::Debris, DEST.0 as u32, 1, 0);
    let seed = seed_loose(
        &mut topo,
        DEST,
        SYSTEM,
        thing,
        planet_rig_system(),
        PLANET_OFF_CELL_M + DVec3::new(0.000_123_4, -0.000_045_6, 30.000_000_37),
        OFF_GRID_VEL,
    );
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            thing,
            &[
                ("S7", "S7 arriving", DEST),
                ("planet", "planet arriving", SHARD),
            ],
        );
        trace.note_book("S7 book", head_book(t, DEST, SYSTEM));
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);
    // T5: into the planet's realm (600 ticks), out of it (600), and 40 ticks in System 7.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "the planet's shard holds the thing",
        |t, _| loose_pose(t, SHARD, thing).is_some(),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "System 7 holds the thing again",
        |_, tr| tr.first_from("S7 arriving", 0).is_some(),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);

    let truth = |at: UniverseTick| planet_rig_truth(at, PLANET_OFF_CELL_M);
    let t1 = hop_at(&trace, "planet arriving", UniverseTick(0));
    let t2 = hop_at(&trace, "S7 arriving", t1);
    let line0 = CoastLine::seeded(seed, TICK_S);
    let line1 = line0.carried(t1, planet_rig_planet(), &truth(t1), 0);
    let line2 = line1.carried(t2, planet_rig_system(), &truth(t2), 0);
    assert_coast(
        &trace,
        "[M12]",
        &[
            line0.check_all(
                "[M12] T1/T2 System 7, before the planet",
                trace.statements("S7", ..t2.0),
            ),
            line1.check_all(
                "[M12] T1/T2 the planet's realm",
                trace.statements("planet", ..),
            ),
            line2.check_all(
                "[M12] T1/T2 System 7, after the planet",
                trace.statements("S7", t2.0..),
            ),
            static_rows(
                &trace,
                "S7 book",
                planet_rig_planet(),
                truth,
                "[M12] T4 the planet's rows in System 7 (off the grid)",
            ),
        ],
        &[
            (
                "[M12] T3 into the planet",
                seam_at(&trace, ("S7", "S7 book", "planet"), t1),
            ),
            (
                "[M12] T3 out of the planet",
                seam_at(&trace, ("planet", "S7 book", "S7"), t2),
            ),
        ],
    );
}

#[test]
fn m13_a_player_with_no_suit_coasts_through_the_galaxy_into_the_next_star_system() {
    let fabric = FaultFabric::new(0x0051_9313, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, false);
    // ★ CORRECTED after the second run (the step 1 plan's §3.55): the speed off the grid on each axis. The design's
    // (0, 0, −20) m/s steps exactly 1 m a tick (1 024 whole cells), so its legs could show no drift at all.
    throw_without_suit(
        &mut topo,
        subject,
        Some(DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37)),
        DVec3::new(0.012_345_678_9, -0.006_543_2, -20.000_001_7),
    );
    let thrown_at = now_on(&mut topo, SHARD);
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        trace.note("S7", player_statement(t, SHARD, subject));
        trace.note("galaxy", player_statement(t, GALAXY, subject));
        trace.note("S8", player_statement(t, DEST, subject));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
    };
    let mut trace = Trace::default();
    // T5: into the galaxy (600 ticks), into System 8 (2 600), and 40 ticks there.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "the galaxy takes the player",
        |t, _| crossed_to(t, GALAXY, subject),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        2_600,
        "System 8 takes the player",
        |t, _| crossed_to(t, DEST, subject),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);

    let line0 = CoastLine::from_statement(
        trace
            .first_from("S7", thrown_at.0 + 1)
            .expect("System 7 stepped the thrown player"),
        TICK_S,
    );
    let t1 = trace
        .first_from("galaxy", 0)
        .expect("the galaxy states the player")
        .universe_tick;
    let t2 = trace
        .first_from("S8", 0)
        .expect("System 8 states the player")
        .universe_tick;
    let line1 = line0.carried(t1, frame_of(galaxy()), &galaxy_truth(t1), 0);
    let line2 = line1.carried(t2, frame_of(RealmId::System(8)), &galaxy_truth(t2), 0);
    assert_coast(
        &trace,
        "[M13]",
        &[
            line0.check_all(
                "[M13] T1/T2 System 7",
                trace.statements("S7", thrown_at.0 + 1..),
            ),
            line1.check_all("[M13] T1/T2 the galaxy", trace.statements("galaxy", ..)),
            line2.check_all("[M13] T1/T2 System 8", trace.statements("S8", ..)),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M13] T4 System 7's rows in the galaxy",
            ),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(RealmId::System(8)),
                galaxy_truth,
                "[M13] T4 System 8's rows in the galaxy",
            ),
        ],
        &[
            (
                "[M13] T3 into the galaxy",
                seam_at(&trace, ("S7", "galaxy book", "galaxy"), t1),
            ),
            (
                "[M13] T3 into System 8",
                seam_at(&trace, ("galaxy", "galaxy book", "S8"), t2),
            ),
        ],
    );
}

#[test]
fn m14_a_hull_with_no_one_aboard_coasts_out_of_its_star_system_into_the_galaxy() {
    let fabric = FaultFabric::new(0x0051_9314, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let (moved_at, hull) = move_the_hull(&mut topo, OFF_GRID_VEL, DQuat::IDENTITY);
    let gap_before = stats(&mut topo, GALAXY).arrival_gap_ticks_max;
    let skew_before = stats(&mut topo, GALAXY).placement_skew_clamped;
    let observe = |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
    };
    let mut trace = Trace::default();
    // T5: into the galaxy (2 000 ticks), and 40 ticks of rows there. The adoption's pass is noted as it happens: the
    // catch-up steps the record to the writer's last pass of the tick it lands in (its head book's instant then).
    let mut adopted_at = None;
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        2_000,
        "the galaxy adopts the hull",
        |t, _| {
            let moves = world_of(t, GALAXY)
                .resource::<vd_sim::stub::authored::MovingChildren>()
                .moves(hull_realm());
            if moves && adopted_at.is_none() {
                adopted_at = head_book(t, GALAXY, galaxy()).map(|book| book.at());
            }
            moves
        },
    );
    note_ticks(&mut topo, &mut trace, &observe, 41);
    let gap = stats(&mut topo, GALAXY).arrival_gap_ticks_max;
    println!(
        "[M14] reading: the galaxy adopted the hull at its pass {adopted_at:?} after a gap of {gap} ticks (the stat \
         {gap_before} before); the galaxy's placement_skew_clamped {skew_before} before, {} after",
        stats(&mut topo, GALAXY).placement_skew_clamped,
    );

    let in_7: Vec<StampedPose> = trace
        .rows("S7 book", hull_frame())
        .into_iter()
        .filter(|row| row.universe_tick > moved_at)
        .collect();
    let in_galaxy = trace.rows("galaxy book", hull_frame());
    let first = *in_galaxy.first().expect("the galaxy states the hull's row");
    // The hop's instant (§3.54 T3): the adoption's pass less its gap, where the stat was nought before the hop.
    let hop = adopted_at
        .filter(|_| gap_before == 0)
        .map(|at| UniverseTick(at.0 - gap));
    let line1 = hull.carried(
        hop.unwrap_or(UniverseTick(first.universe_tick.0 - 1)),
        frame_of(galaxy()),
        &galaxy_truth(hop.unwrap_or(UniverseTick(first.universe_tick.0 - 1))),
        0,
    );
    let mut seams = Vec::new();
    match hop {
        Some(at) => {
            let from = in_7
                .iter()
                .find(|row| row.universe_tick == at)
                .expect("System 7 states the hull's row at the hop's instant");
            let book = trace
                .book("galaxy book", at.0)
                .expect("the galaxy's head book at the hop's instant");
            seams.push(("[M14] T3 into the galaxy", seam(from, book, &first, TICK_S)));
        }
        None => println!(
            "[M14] T3 NOT CHECKED: the hop's instant is not known (the gap's stat was {gap_before} before)"
        ),
    }
    assert_coast(
        &trace,
        "[M14]",
        &[
            hull.check_all("[M14] T1/T2 the hull's rows in System 7", in_7.iter()),
            line1.check_all(
                "[M14] T1/T2 the hull's rows in the galaxy",
                in_galaxy.iter(),
            ),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M14] T4 System 7's rows in the galaxy",
            ),
        ],
        &seams,
    );
    // ★ T6 FOR A CARRIER (ADDED after the run; the step 1 plan's §3.55): one parent states the hull's row at each
    // instant (SL1: the parent is the only writer).
    let one_parent = trace.row_authors(&["S7 book", "galaxy book"], hull_frame());
    let label = "[M14] T6 one parent states the hull's row at each instant";
    println!("{}", one_parent.line(label));
    one_parent.assert_one(label);
}

// ── M6: a player out of its star system into the galaxy and back (real profiles) ─────────────────────────────

#[test]
fn m6_a_player_walks_out_of_its_star_system_into_the_galaxy_and_back_after_its_copy_goes() {
    let fabric = FaultFabric::new(0x0051_9306, 2);
    let stick = Stick::default();
    let (mut topo, session, subject) = boot_hull_cell(&fabric, &stick, 20.0, false);
    out_and_back_after_the_copy_goes("M6", &mut topo, &stick, session, subject, GALAXY);
}

// ── M7: the control — a crossing inside one node makes no copy ──────────────────────────────────────────────

#[test]
fn m7_a_crossing_inside_one_node_makes_no_copy() {
    let fabric = FaultFabric::new(0x0051_9307, 2);
    let mut topo = p2_cluster_cohost(&fabric, 8);
    // Movement[1] drives the player along +X, toward the co-hosted Planet 7 (the one-node walk test's own stick).
    let stick = Stick::default();
    stick.set(1);
    topo.add_node(Box::new(steered(&fabric, &stick, 1)));
    let ready = step_until(&mut topo, 150, |t| {
        let r = t.inspect_all();
        report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == PLANET)
            && !report(&r, SHARD).held_entities.is_empty()
    });
    assert!(
        ready.is_some(),
        "the node holds Planet 7 and the logged-in player"
    );
    let held_realms = BTreeSet::from([SYSTEM, PLANET, RealmId::Area(7)]);
    plant_seed_neighbourhood_held(&mut topo, SHARD, 0, &held_realms);
    let (_session, subject, _) = read_subject(&mut topo);

    let mut registered = 0_usize;
    let mut crossed_at: Option<u64> = None;
    for n in 0..600_u64 {
        tick(&mut topo);
        registered += copies_registered(&mut topo, SHARD);
        if crossed_at.is_none() && report(&topo.inspect_all(), ORCH).crossings_started >= 1 {
            crossed_at = Some(n);
        }
        if crossed_at.is_some_and(|t0| n - t0 >= 60) {
            break;
        }
    }
    assert!(
        crossed_at.is_some(),
        "the player's stick carried it across a seam inside the node"
    );
    assert_eq!(
        entity_head_node(&mut topo, subject),
        Some(SHARD),
        "the crossing stayed on the node"
    );
    assert_eq!(registered, 0, "no copy registration is made on the node");
    let s = stats(&mut topo, SHARD);
    assert_eq!(
        (s.ghost_band_exits, s.ghost_despawns, s.ghost_feed_skipped),
        (0, 0, 0),
        "the node counts no band exit, no delete and no skip",
    );
}

// ── M8 and M9 (ADDED after the second run, the step 1 plan's §3.49): the owner leaves, and a delete in flight ──────────

/// Run `f` on the scenario's scripted client.
fn with_client<R>(topo: &mut Topology, f: impl FnOnce(&mut ScriptedClient) -> R) -> R {
    let client = topo
        .node_mut(CLIENT)
        .expect("the client is in the cluster")
        .as_any_mut()
        .expect("clients opt into downcasting")
        .downcast_mut::<ScriptedClient>()
        .expect("the node is a ScriptedClient");
    f(client)
}

#[test]
fn m8_a_player_that_logs_out_near_the_seam_leaves_no_copy() {
    let fabric = FaultFabric::new(0x0051_9308, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    stick.set(1);
    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(
        out.is_some(),
        "the crossing out commits within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    // The player stops near the place it crossed: a released stick, and its suit holds it still.
    stick.set(0);
    let anchor = copy_anchor(&mut topo, DEST, subject)
        .expect("the star system registers the copy at the promote");
    for _ in 0..10 {
        tick(&mut topo);
    }
    let near = held(&mut topo, DEST, subject).expect("the star system holds the player");
    let near_m = near
        .pose
        .pos
        .delta_m(anchor, near.pose.frame.tier())
        .length();
    assert!(
        near_m < 2.0,
        "the fixture: the player stands inside today's band of the copy (2 m), so no band exit ends the copy: {near_m} m",
    );
    // The player logs out.
    with_client(&mut topo, ScriptedClient::send_bye);
    let released = step_until(&mut topo, 600, |t| held(t, DEST, subject).is_none());
    assert!(
        released.is_some(),
        "the star system releases the player within 600 ticks of its logout",
    );
    // The claim: the copy goes too, and no node registers it.
    let cleaned = step_until(&mut topo, 600, |t| {
        held(t, SHARD, subject).is_none() & (copies_registered(t, DEST) == 0)
    });
    println!(
        "[M8] reading: the player stood {near_m:.4} m from the place it crossed; {:?} ticks after the release the planet \
         holds {:?} of it, and the star system registers {} copy",
        cleaned,
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        copies_registered(&mut topo, DEST),
    );
    assert!(
        cleaned.is_some(),
        "within 600 ticks of the release, the planet's node keeps no copy of the player and the star system registers none",
    );
}

/// Hold (or release) every message that `from` sends `to`: the fault fabric's partition of that one directed link.
fn hold_link(fabric: &FaultFabric, from: NodeId, to: NodeId, held_on_the_link: bool) {
    fabric.set_policy(
        from,
        to,
        LinkPolicy {
            partitioned: held_on_the_link,
            ..LinkPolicy::default()
        },
    );
}

#[test]
fn m9_a_delete_held_on_the_link_does_not_remove_a_return_that_landed_on_the_copy() {
    let fabric = FaultFabric::new(0x0051_9309, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the planet holds the player's records");

    // (a) OUT, by the stick. From the promote on, the link from the star system's node to the planet's node holds what
    // it carries, so the copy's delete waits there. The return's state comes from the orchestrator, on another link.
    stick.set(1);
    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(
        out.is_some(),
        "(a) the crossing out commits within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    hold_link(&fabric, DEST, SHARD, true);
    // (b) ON, past the copy's edge: the star system's band exit sends the delete, and the link holds it.
    let exited = step_until(&mut topo, 3_000, |t| stats(t, DEST).ghost_band_exits >= 1);
    assert!(
        exited.is_some(),
        "(b) the star system counts the copy's band exit within 3 000 ticks",
    );
    assert_eq!(
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        Some(true),
        "(b) the delete waits on the link, so the planet keeps its copy",
    );
    // (c) BACK, by the stick: the return lands on the copy.
    stick.set(-1);
    let landed_before = stats(&mut topo, SHARD).crossings_applied;
    let landed = step_until(&mut topo, 1_200, |t| {
        stats(t, SHARD).crossings_applied > landed_before
    });
    assert!(
        landed.is_some(),
        "(c) the return lands on the planet's node within 1 200 ticks of the turn: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    // The race, set by the fixture: the orchestrator's link to the planet's node holds the promote, and the held delete
    // goes. The fabric delivers a held message within its retry delay (2 ticks) of the release.
    hold_link(&fabric, ORCH, SHARD, true);
    let at_landing = held(&mut topo, SHARD, subject).map(|h| (h.simulates, h.copy));
    hold_link(&fabric, DEST, SHARD, false);
    for _ in 0..10 {
        tick(&mut topo);
    }
    let after_delete = held(&mut topo, SHARD, subject).map(|h| (h.simulates, h.copy));
    hold_link(&fabric, ORCH, SHARD, false);
    let back = step_until(&mut topo, 600, |t| crossed_to(t, SHARD, subject));
    println!(
        "[M9] reading: the planet's dot (simulates, copy) at the landing {at_landing:?}, after the held delete went \
         {after_delete:?}; the return's promote after {back:?} ticks; the planet's deletes {}",
        stats(&mut topo, SHARD).ghost_despawns,
    );
    assert_eq!(
        at_landing,
        Some((false, true)),
        "the fixture: the return landed on the copy and waits for its promote",
    );
    assert_eq!(
        after_delete,
        Some((false, true)),
        "(d) the held delete leaves the dot that the return landed on",
    );
    assert!(
        back.is_some(),
        "(e) the return's promote flips it within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    assert_eq!(
        held(&mut topo, SHARD, subject).and_then(|h| h.records),
        Some(shipped),
        "(e) the planet holds the same records again, bit for bit",
    );
    assert!(
        step_until(&mut topo, 600, |t| live_sagas(t) == 0).is_some(),
        "the sagas settle: {:?}",
        saga_states(&mut topo),
    );
}

// ── ★ G-RETIRED (ADDED by ruling PH49; the step 1 plan's §3.68 item 10): each step of an ended hand-over, a second time ──
//
// A THING crosses out of System 7 into the galaxy, back into System 7 and out again, by the shipped path: a player by its
// stick, a loose thing by the law, a hull by its pilot's stick (the pilot boarded it first, so a ship shard crosses too).
// Each hand-over ends before the thing turns. The fabric keeps a copy of each message. Then:
// (iii) after the rows' life (W) and a margin no shard holds a row, a waiting step or a kept batch, no saga is live, and
//       the orchestrator refused no request; ★ ADDED with part 2g (G-COUNT for each thing): its store holds no saga record
//       and no token record;
// then each step of the hand-overs comes again, one at a time and in its order; the next one waits until nothing of the
// last one is open (no live saga, no `Arriving` copy, no kept batch). So the late pair of a loose thing (a late request
// and a late batch in one saga's life; §3.68 item 9, limit 1) is not run here. The steps that go to the gateway, and the
// gateway's own messages to the shards, are not in this gate (limit 5).
// (ii)  the thing's holder, place, motion and records at each tick are bit for bit those of a run with no late copy;
// (i)   one holder at each tick (T6), and one parent of the hull;
// (iv)  after another W nothing of a hand-over is left.
// The stick changes at each tick, so a step that only holds the thing for one tick shows at (ii).

/// The hull rig's shards.
const HULL_RIG_SHARDS: [NodeId; 4] = [SHARD, GALAXY, DEST, HULL_NODE];
/// The margin of a rest over the rows' life, in ticks: two re-drive periods of a saga.
const REST_MARGIN_TICKS: usize = 16;
/// The ticks between a late copy and the check that nothing is open: the copy arrives, is answered, and the answer
/// arrives.
const COPY_SETTLE_TICKS: usize = 4;

/// ★ A THING AT THE END OF ITS FLIGHT (G-RETIRED): three hand-overs (a hull's pilot boarded before them), each ended.
struct Flight {
    fabric: FaultFabric,
    topo: Topology,
    /// The orchestrator's store.
    store: MemStore,
    stick: Stick,
    /// The stick at each even tick and at each odd tick after the flight.
    sways: [i32; 2],
    /// The entities whose copies the gate reads.
    things: Vec<EntityId>,
}

/// Whether `flow` is a step of a hand-over. Each arm states its class here, so a new arm does not pass unread.
fn is_hand_over_step(flow: &InterShardFlow) -> bool {
    match flow {
        InterShardFlow::Transfer(_)
        | InterShardFlow::Saga(_)
        | InterShardFlow::SagaAck(_)
        | InterShardFlow::FlushSource(_)
        | InterShardFlow::TransferAck(_)
        | InterShardFlow::Demote(_)
        | InterShardFlow::Promote(_)
        | InterShardFlow::TransientRelease(_)
        | InterShardFlow::TransientDrop(_)
        | InterShardFlow::ReleaseComplete(_)
        | InterShardFlow::TransientAbandon(_)
        | InterShardFlow::ReHome(_)
        | InterShardFlow::TransientDiscard(_)
        | InterShardFlow::ReSolicitBatch(_)
        | InterShardFlow::CrossingRequest(_)
        | InterShardFlow::TransientCrossingRequest(_)
        | InterShardFlow::TransientCrossingGrant(_)
        | InterShardFlow::CrossingAborted(_)
        | InterShardFlow::CrossingAbortedAck(_)
        | InterShardFlow::ExteriorCrossingRequest(_)
        | InterShardFlow::TransientReSolicit(_)
        | InterShardFlow::TransientPromote(_)
        | InterShardFlow::TransientDiscardCopy(_) => true,
        // The directory's own lane (a late lease or a late head is §3.66's registered finding), the copy at the seam, the
        // realms' lives, looks and placements.
        InterShardFlow::Directory(_)
        | InterShardFlow::DirectoryReply(_)
        | InterShardFlow::Ghost(_)
        | InterShardFlow::RealmDemand(_)
        | InterShardFlow::ShardPresence(_)
        | InterShardFlow::OccupantInterest(_)
        | InterShardFlow::ProxySceneSet(_)
        | InterShardFlow::RealmCascade(_)
        | InterShardFlow::EntityInterest(_)
        | InterShardFlow::EntityCascade(_)
        | InterShardFlow::ShardRoster(_)
        | InterShardFlow::ChildLive(_)
        | InterShardFlow::RealmObservation(_)
        | InterShardFlow::RealmShapeObservation(_)
        | InterShardFlow::ChildSceneSet(_)
        | InterShardFlow::WindowRelay(_)
        | InterShardFlow::RealmInterest(_)
        | InterShardFlow::ChildDrive(_)
        | InterShardFlow::ChildFacts(_)
        | InterShardFlow::LineageStated(_)
        | InterShardFlow::ExteriorMoved(_)
        | InterShardFlow::PeerLocate(_)
        | InterShardFlow::PeerLocated(_)
        | InterShardFlow::ReachStated(_)
        | InterShardFlow::ChildFelt(_)
        | InterShardFlow::PlacementTold(_) => false,
    }
}

/// The steps of the flight's hand-overs that come again, each with its words: every hand-over message to a shard or to the
/// orchestrator, in the order of the sends, each distinct one once. Of the gateway's messages only its answers to the
/// orchestrator are here.
fn steps_of(sent: Vec<SentCopy>) -> Vec<(String, SentCopy)> {
    let mut seen = BTreeSet::new();
    sent.into_iter()
        .filter(|copy| (copy.to != GATEWAY) & ((copy.from != GATEWAY) | (copy.to == ORCH)))
        .filter_map(|copy| {
            let flow = postcard::from_bytes::<InterShardFlow>(&copy.bytes).ok()?;
            let first_time = seen.insert((copy.from, copy.to, copy.bytes.clone()));
            let words: String = format!("{flow:?}").chars().take(220).collect();
            (first_time & is_hand_over_step(&flow))
                .then(|| (format!("{:?} to {:?}: {words}", copy.from, copy.to), copy))
        })
        .collect()
}

/// ★ WHAT THE SHARDS HOLD OF `thing` (G-RETIRED (ii)), as text, in every book that can hold it: an occupant's dot (its
/// holder state, its place and motion, its look and its records' bytes), a loose thing that moves or rests, a driven
/// child's motion, lease and region. A float's text is the shortest one that reads back to the same bits, so equal text is
/// equal bits. Two things are not read: a loose copy that waits for its promote (`Arriving`), which is no holder, and
/// the hand-over's own marks on a walker (a hold shows in the place, because the stick changes at each tick).
fn held_of(topo: &mut Topology, thing: EntityId) -> Vec<String> {
    let carried = RealmId::Ship(thing);
    let mut lines = Vec::new();
    for (node, own) in [
        (SHARD, SYSTEM),
        (GALAXY, galaxy()),
        (DEST, RealmId::System(8)),
        (HULL_NODE, hull_realm()),
    ] {
        let world = world_of(topo, node);
        for d in world.resource::<vd_sim::stub::Dots>().0.values() {
            if d.entity == thing {
                let records = d.walker.as_ref().map(|w| w.records().blob(thing));
                let holds = (d.authority, d.entity_fence, d.granted, d.departing);
                let look = (d.yaw, d.pitch, d.up);
                let seq = d.last_applied_seq;
                lines.push(format!(
                    "{node:?} holds {holds:?}, input {seq:?}, {:?}, look {look:?}, records {records:?}",
                    d.pose,
                ));
            }
        }
        let owned = world.resource::<vd_sim::stub::OwnedTransients>();
        for t in [owned.0.get(&thing), owned.still().get(&thing)]
            .into_iter()
            .flatten()
        {
            if !matches!(t.status, vd_sim::stub::TransientStatus::Arriving { .. }) {
                lines.push(format!("{node:?} holds {t:?}"));
            }
        }
        let motion = world
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .motion_of(carried);
        let lease = world
            .resource::<vd_sim::stub::ExteriorAuthority>()
            .0
            .get(&carried);
        let region = world
            .resource::<vd_sim::stub::RealmRegions>()
            .direct_child(own, carried);
        if motion.is_some() | lease.is_some() | region.is_some() {
            lines.push(format!(
                "{node:?} carries it: {motion:?}, lease {lease:?}, {region:?}"
            ));
        }
    }
    lines
}

/// ★ A RUN AFTER THE FLIGHT (G-RETIRED): what the shards held of the things at each tick, the holders (T6), and the late
/// copies with the tick that each one came before.
#[derive(Default)]
struct AfterFlight {
    held: Vec<Vec<String>>,
    came: Vec<(usize, String)>,
    trace: Trace,
}

/// The two books that can state the hull's row in this rig.
const SYSTEM_7_BOOK: &str = "System 7's book";
const GALAXY_BOOK: &str = "the galaxy's book";

impl AfterFlight {
    /// Step `ticks` ticks on, the stick swayed, and read each one.
    fn step(&mut self, flight: &mut Flight, ticks: usize) {
        for _ in 0..ticks {
            flight.stick.set(flight.sways[self.held.len() % 2]);
            let topo = &mut flight.topo;
            tick(topo);
            note_holders(topo, &mut self.trace);
            self.trace
                .note_book(SYSTEM_7_BOOK, head_book(topo, SHARD, SYSTEM));
            self.trace
                .note_book(GALAXY_BOOK, head_book(topo, GALAXY, galaxy()));
            let held = flight
                .things
                .iter()
                .flat_map(|thing| held_of(topo, *thing))
                .collect();
            self.held.push(held);
        }
    }

    /// The first tick whose holders, places, motions or records are not those of `control`: the tick after the flight, the
    /// last late copy before it, and the lines of each run.
    fn first_difference(&self, control: &AfterFlight) -> Option<String> {
        let at = (0..self.held.len()).find(|n| self.held.get(*n) != control.held.get(*n))?;
        let last = self
            .came
            .iter()
            .rfind(|(before, _)| *before <= at)
            .map_or("no copy came yet", |(_, words)| words);
        Some(format!(
            "tick {at} after the flight, the last copy: {last}\n  with the copies: {:#?}\n  without them: {:#?}",
            self.held[at],
            control.held.get(at),
        ))
    }
}

/// The rows that the shards hold, with their lives, as text (a failed census prints them), and each shard's local tick.
fn rows_of(topo: &mut Topology) -> String {
    HULL_RIG_SHARDS
        .map(|node| {
            let now = world_of(topo, node)
                .resource::<vd_sim::runtime::ClockSample>()
                .local_tick;
            let rows = world_of(topo, node).resource::<vd_sim::stub::AppliedSteps>();
            format!("{node:?} at {now:?}: {rows:?}")
        })
        .join("\n  ")
}

/// The census of the hull rig at which nothing of a hand-over is left, in a shard, at the orchestrator or in its store.
fn nothing_left() -> HandOverCensus {
    HandOverCensus {
        sets: HandOverSets::nought(HULL_RIG_SHARDS.len()),
        saga_records: 0,
        token_records: 0,
    }
}

/// ★ G-RETIRED for the thing that `fly` flies: the claims (i) to (iv) above, and the count of requests that the
/// orchestrator refuses among the late copies: (older than their subject's head, a hull's from a sender that does not hold
/// it). One function for all things.
fn late_steps_change_nothing(label: &str, fly: fn() -> Flight, refused: (u64, u64)) {
    let life = usize::try_from(armed_rows_life_ticks()).expect("the rows' life fits");
    let rest = life + REST_MARGIN_TICKS;

    let mut flight = fly();
    let steps = steps_of(flight.fabric.take_sent());
    let mut run = AfterFlight::default();
    run.step(&mut flight, rest);
    assert_eq!(
        (
            hand_over_census(&mut flight.topo, &HULL_RIG_SHARDS, &flight.store),
            crossing_requests_refused(&mut flight.topo),
        ),
        (nothing_left(), (0, 0)),
        "[{label}] (iii) after the flight and {rest} ticks nothing of a hand-over is left, and no request was refused: {}",
        rows_of(&mut flight.topo),
    );
    let mut longest = 0;
    let mut open = None;
    for (words, copy) in &steps {
        run.came.push((run.held.len(), words.clone()));
        flight.fabric.send_again(copy);
        run.step(&mut flight, COPY_SETTLE_TICKS);
        let mut waited = 0;
        while open.is_none() {
            let sets = hand_over_sets(&mut flight.topo, &HULL_RIG_SHARDS);
            let waits = sets.live_sagas + sets.arriving.iter().chain(&sets.kept).sum::<usize>();
            if waits == 0 {
                break;
            }
            if waited == life {
                open = Some((words.clone(), sets));
                break;
            }
            run.step(&mut flight, 1);
            waited += 1;
        }
        longest = longest.max(COPY_SETTLE_TICKS + waited);
        if open.is_some() {
            break;
        }
    }
    run.step(&mut flight, rest);
    let left = hand_over_census(&mut flight.topo, &HULL_RIG_SHARDS, &flight.store);
    let counted = crossing_requests_refused(&mut flight.topo);
    println!(
        "[{label}] reading: {} of {} steps came again, the longest wait {longest} ticks; {} ticks read after the flight; \
         requests refused: {} late, {} from a sender that does not hold the hull",
        run.came.len(),
        steps.len(),
        run.held.len(),
        counted.0,
        counted.1,
    );

    let mut control_flight = fly();
    let mut control = AfterFlight::default();
    control.step(&mut control_flight, run.held.len());
    let difference = run.first_difference(&control);
    assert!(
        difference.is_none(),
        "[{label}] (ii) the late copies change what the shards hold at {}",
        difference.unwrap_or_default(),
    );
    assert_eq!(
        open, None,
        "[{label}] a late copy leaves nothing open after {life} ticks"
    );
    let holders = run.trace.holders();
    println!("{}", holders.line(&format!("[{label}] (i) the holder")));
    holders.assert_one(&format!("[{label}] (i) one holder at each tick"));
    for thing in &flight.things {
        let parents = run.trace.row_authors(
            &[SYSTEM_7_BOOK, GALAXY_BOOK],
            FrameRef::ShipLocal { ship: *thing },
        );
        println!(
            "{}",
            parents.line(&format!("[{label}] (i) the parents of {thing}"))
        );
        assert_eq!(
            parents.doubled,
            vec![],
            "[{label}] (i) at most one parent states {thing}'s row at each instant",
        );
    }
    assert_eq!(
        (left, counted),
        (nothing_left(), refused),
        "[{label}] (iv) after another {rest} ticks nothing of a hand-over is left; and the requests refused (late, from a \
         sender that does not hold the hull)",
    );
}

/// One leg of a flight: step until `over` holds and no hand-over is live.
fn fly_on(topo: &mut Topology, what: &str, mut over: impl FnMut(&mut Topology) -> bool) {
    let took = step_until(topo, 1_200, |t| over(t) && live_sagas(t) == 0);
    assert!(
        took.is_some(),
        "the flight: {what} within 1 200 ticks: sagas {:?}",
        saga_states(topo),
    );
}

/// A player flies by its stick out of System 7, back and out again, and on until its copy at the seam goes.
fn a_player_flies_out_back_and_out() -> Flight {
    let fabric = FaultFabric::new(0x0051_9315, 2);
    let stick = Stick::default();
    let (mut topo, store, _session, player) =
        boot_hull_cell_with_store(&fabric, &stick, 20.0, false);
    fabric.keep_sent(MsgClass::Saga);
    for (value, to) in [(1, GALAXY), (-1, SHARD), (1, GALAXY)] {
        stick.set(value);
        fly_on(&mut topo, "the player crosses", |t| {
            crossed_to(t, to, player)
        });
    }
    fly_on(&mut topo, "the player's copy at the seam goes", |t| {
        held(t, SHARD, player).is_none() & (copies_registered(t, GALAXY) == 0)
    });
    Flight {
        fabric,
        topo,
        store,
        stick,
        sways: [1, -1],
        things: vec![player],
    }
}

/// A loose thing coasts at 3 m/s out of System 7, back and out again. The law flies it; the cell only turns it round at the
/// far side of a seam, as a wall would.
fn a_loose_thing_coasts_out_back_and_out() -> Flight {
    let fabric = FaultFabric::new(0x0051_9316, 2);
    let stick = Stick::default();
    let (mut topo, store, _session, _player) =
        boot_hull_cell_with_store(&fabric, &stick, 20.0, false);
    let thing = EntityId::pack(
        EntityKind::Debris,
        u32::try_from(SHARD.0).expect("the node id fits"),
        0x0C15,
        0,
    );
    seed_loose(
        &mut topo,
        SHARD,
        SYSTEM,
        thing,
        frame_of(SYSTEM),
        DVec3::ZERO,
        DVec3::new(0.0, 0.0, 3.0),
    );
    fabric.keep_sent(MsgClass::Saga);
    let settled = vd_sim::stub::TransientStatus::Held { outbound: None };
    for (from, to) in [(SHARD, GALAXY), (GALAXY, SHARD), (SHARD, GALAXY)] {
        let mut owned = world_of(&mut topo, from).resource_mut::<vd_sim::stub::OwnedTransients>();
        let mut turned = owned.0.remove(&thing).expect("the holder has the thing");
        turned.pose.vel = -turned.pose.vel;
        owned.0.insert(thing, turned);
        fly_on(&mut topo, "the loose thing crosses", |t| {
            let on = |t: &mut Topology, node| {
                let owned = world_of(t, node).resource::<vd_sim::stub::OwnedTransients>();
                owned.0.get(&thing).map(|copy| copy.status)
            };
            (on(t, to) == Some(settled)) & on(t, from).is_none()
        });
    }
    Flight {
        fabric,
        topo,
        store,
        stick,
        sways: [0, 0],
        things: vec![thing],
    }
}

/// The motion that the galaxy states for the hull, if it carries it.
fn hull_in_the_galaxy(topo: &mut Topology) -> Option<vd_sim::stub::authored::AuthoredMotion> {
    world_of(topo, GALAXY)
        .resource::<vd_sim::stub::authored::MovingChildren>()
        .motion_of(hull_realm())
}

/// A player boards the berthed hull by its stick, and its stick then flies the hull out of System 7, back and out again.
/// The hull's engine is 2 m/s², so that the pilot can turn it. The pilot flies on to 100 m from System 7's centre and
/// brakes there until the hull stands (★ CORRECTED after the first run: the hull stood 2 m past the seam, drifted back and
/// crossed a fourth time in the rest).
fn a_hull_flies_out_back_and_out() -> Flight {
    let fabric = FaultFabric::new(0x0051_9317, 2);
    let stick = Stick::default();
    let (mut topo, store, _session, pilot) = boot_hull_cell_with_store(&fabric, &stick, 60.0, true);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    fabric.keep_sent(MsgClass::Saga);
    stick.set(1);
    fly_on(&mut topo, "the pilot boards", |t| {
        crossed_to(t, HULL_NODE, pilot)
    });
    for (value, to) in [(1, GALAXY), (-1, SHARD), (1, GALAXY)] {
        stick.set(value);
        fly_on(&mut topo, "the hull crosses", |t| hull_holders(t) == [to]);
    }
    fly_on(&mut topo, "the hull flies on, clear of the seam", |t| {
        hull_in_the_galaxy(t).is_some_and(|motion| motion.metres().z < -100.0)
    });
    stick.set(-1);
    fly_on(&mut topo, "the pilot brakes the hull", |t| {
        hull_in_the_galaxy(t).is_some_and(|motion| motion.vel_mps().z >= 0.0)
    });
    Flight {
        fabric,
        topo,
        store,
        stick,
        sways: [1, -1],
        things: vec![hull_entity(), pilot],
    }
}

#[test]
fn g_retired_a_players_late_steps_change_nothing() {
    late_steps_change_nothing(
        "G-RETIRED, a player",
        a_player_flies_out_back_and_out,
        (3, 0),
    );
}

#[test]
fn g_retired_a_loose_things_late_steps_change_nothing() {
    late_steps_change_nothing(
        "G-RETIRED, a loose thing",
        a_loose_thing_coasts_out_back_and_out,
        (0, 0),
    );
}

#[test]
fn g_retired_a_hulls_and_its_pilots_late_steps_change_nothing() {
    late_steps_change_nothing("G-RETIRED, a hull", a_hull_flies_out_back_and_out, (2, 2));
}

// ── ★ G-REHOME-AGAIN (ADDED after a review of part 2d; the step 1 plan's §3.70 item 7): after a re-home, out once more ──
//
// The orchestrator refuses a request that is older than its subject's head. A re-home gives the thing to its old shard at a
// NEWER fence, so that shard's next request must state the newer fence. A thing flies out of System 7; the galaxy's shard
// dies when the directory names it; the re-home brings the thing back; it flies on toward the dead galaxy; then the
// galaxy's shard lives again:
// (a) the re-home brings the thing back: System 7 holds it, and the directory names System 7. ★ CORRECTED after the first
//     run: a hull's saga ends; a player's waits on without end (D-36, older than part 2d: the gateway still looks at the
//     dead shard for the player's picture), so `Leaver::stays` states how many sagas stay;
// (b) toward the dead galaxy at least one request is refused as such. The check of the fence comes first, so the request
//     passed it;
// (c) the galaxy's shard lives again: the thing crosses into the galaxy and this hand-over ends;
// (d) no request was refused as late or from a wrong sender; at each tick at most one live shard simulates the thing, and
//     at most one parent states a hull's row;
// (e) ★ ADDED after the first run: the saga that stays sends its re-home to System 7 again and again. For two lives of the
//     rows more the thing stays in the galaxy at its fence, and System 7 places nothing: its row left, so the thing's own
//     state and then the directory's head refuse each copy.

/// ★ A THING THAT FLIES OUT OF SYSTEM 7 with its stick held outward, and what the gate reads of it at each tick.
struct Leaver {
    fabric: FaultFabric,
    topo: Topology,
    /// The client's stick: the player's own, or the pilot's.
    stick: Stick,
    /// The key under which the directory names its holder.
    key: DirectoryKey,
    thing: EntityId,
    trace: Trace,
    /// The most live shards that simulated it at one tick.
    most: usize,
    /// How many sagas stay live after its re-home: none for a hull, and one for a player until D-36 is cured.
    stays: usize,
}

impl Leaver {
    /// Step at most `max` ticks until `over` holds, and read the thing at each one; the count of ticks, or `None`.
    fn until(&mut self, max: u64, over: impl Fn(&mut Leaver) -> bool) -> Option<u64> {
        for n in 1..=max {
            tick(&mut self.topo);
            self.trace
                .note_book(SYSTEM_7_BOOK, head_book(&mut self.topo, SHARD, SYSTEM));
            self.trace
                .note_book(GALAXY_BOOK, head_book(&mut self.topo, GALAXY, galaxy()));
            let simulating = self
                .live_shards()
                .into_iter()
                .filter(|node| simulates_on(&mut self.topo, *node, self.thing))
                .count();
            self.most = self.most.max(simulating);
            if over(self) {
                return Some(n);
            }
        }
        None
    }

    fn live_shards(&self) -> Vec<NodeId> {
        let dead = self.topo.dead_nodes();
        HULL_RIG_SHARDS
            .into_iter()
            .filter(|node| !dead.contains(node))
            .collect()
    }

    /// Whether the thing is at `node`, its hand-over ended: the directory names `node`, `node` is the one live shard that
    /// simulates it or carries it as a driven child, and only the sagas that stay are live.
    fn is_at(&mut self, node: NodeId) -> bool {
        let carried = RealmId::Ship(self.thing);
        let holders: Vec<NodeId> = self
            .live_shards()
            .into_iter()
            .filter(|node| {
                let carries = world_of(&mut self.topo, *node)
                    .resource::<vd_sim::stub::authored::MovingChildren>()
                    .moves(carried);
                carries | simulates_on(&mut self.topo, *node, self.thing)
            })
            .collect();
        let named = head_of(&mut self.topo, self.key).map(|record| record.authority.node());
        (holders == [node]) & (named == Some(node)) & (live_sagas(&mut self.topo) == self.stays)
    }

    /// Fly out of System 7, let the galaxy's shard die at the commit, and wait for the re-home: (the ticks to the commit, the
    /// head's fence then, the ticks to the return).
    fn out_and_re_homed(&mut self) -> (Option<u64>, Option<Fence>, Option<u64>) {
        let committed = self.until(1_200, |run| {
            saga_states(&mut run.topo)
                .iter()
                .any(|state| state.starts_with("Demoting"))
        });
        let left_at = head_of(&mut self.topo, self.key).map(|record| record.fence);
        self.fabric.kill(GALAXY);
        let back = self.until(1_500, |run| run.is_at(SHARD));
        (committed, left_at, back)
    }

    /// The copies of a re-home that System 7 refused: (by its row, by the thing's own state, by the directory's head).
    fn re_homes_refused(&mut self) -> (u64, u64, u64) {
        let read = stats(&mut self.topo, SHARD);
        (
            read.re_home_redelivered,
            read.re_homes_late,
            read.placing_steps_refused,
        )
    }

    /// The requests that the orchestrator refused toward a dead shard.
    fn refused_toward_the_dead(&mut self) -> u64 {
        world_of(&mut self.topo, ORCH)
            .resource::<vd_node::saga_runtime::SagaRuntimeRes>()
            .crossing_dest_dead()
    }
}

/// The directory's record of `key` now.
fn head_of(topo: &mut Topology, key: DirectoryKey) -> Option<OwnerRecord> {
    world_of(topo, ORCH)
        .resource::<vd_node::orchestrator::DirectoryRes>()
        .0
        .head(key)
}

/// ★ G-REHOME-AGAIN for the thing that `boot` sends out of System 7: the claims (a) to (d) above. One function for all things.
fn a_rehomed_thing_leaves_again(label: &str, boot: fn() -> Leaver) {
    let mut run = boot();
    let (committed, left_at, back) = run.out_and_re_homed();
    let back_at = head_of(&mut run.topo, run.key);
    let stayed = saga_states(&mut run.topo);
    let before = run.refused_toward_the_dead();
    let _ = run.until(200, |_| false);
    let toward_the_dead = run.refused_toward_the_dead() - before;
    let while_dead = crossing_requests_refused(&mut run.topo);
    // The shard that comes back keeps its own world, as a shard that was cut off does.
    drop(run.fabric.reregister(GALAXY));
    let again = run.until(1_200, |run| run.is_at(GALAXY));
    let refused = crossing_requests_refused(&mut run.topo);
    // (e) the saga that stays sends its re-home on, past the life of System 7's rows.
    let in_the_galaxy = head_of(&mut run.topo, run.key);
    let copies = run.re_homes_refused();
    let _ = run.until(2 * u64::from(armed_rows_life_ticks()), |_| false);
    let copies_after = run.re_homes_refused();
    let refused_then = (
        copies_after.0 - copies.0,
        copies_after.1 - copies.1,
        copies_after.2 - copies.2,
    );
    let still = (run.is_at(GALAXY), head_of(&mut run.topo, run.key));
    println!(
        "[{label}] reading: out after {committed:?} ticks at {left_at:?}; back after {back:?} ticks at {:?}, the sagas \
         that stay {stayed:?}; {toward_the_dead} requests refused toward the dead galaxy; in the galaxy {again:?} ticks \
         after its shard lives again, at {:?}; requests refused as late or from a wrong sender {refused:?}; at most {} \
         live shards simulated it; copies of the re-home that System 7 refused by its row, by the state and by the head: \
         {copies:?} until then, {refused_then:?} in two lives of the rows more",
        back_at.map(|record| record.fence),
        in_the_galaxy.map(|record| record.fence),
        run.most,
    );
    assert!(
        committed.is_some(),
        "[{label}] the fixture: the thing leaves System 7, and its saga passes the commit",
    );
    assert!(
        back.is_some(),
        "[{label}] (a) the re-home brings the thing back to System 7: head {back_at:?}, sagas {stayed:?}",
    );
    assert!(
        toward_the_dead >= 1,
        "[{label}] (b) a request toward the dead galaxy passes the check of the fence; refused as late or from a wrong \
         sender: {while_dead:?}",
    );
    assert!(
        again.is_some(),
        "[{label}] (c) the thing leaves System 7 again when the galaxy's shard lives again: head {:?}, sagas {:?}, \
         refused {refused:?}",
        head_of(&mut run.topo, run.key),
        saga_states(&mut run.topo),
    );
    assert_eq!(
        refused,
        (0, 0),
        "[{label}] (d) no request was refused as late or from a wrong sender",
    );
    assert!(
        run.most <= 1,
        "[{label}] (d) {} live shards simulated the thing at one tick",
        run.most
    );
    let parents = run.trace.row_authors(
        &[SYSTEM_7_BOOK, GALAXY_BOOK],
        FrameRef::ShipLocal { ship: run.thing },
    );
    println!("{}", parents.line(&format!("[{label}] (d) the parents")));
    assert_eq!(
        parents.doubled,
        vec![],
        "[{label}] (d) at most one parent states the hull's row at each instant",
    );
    assert_eq!(
        still,
        (true, in_the_galaxy),
        "[{label}] (e) the thing stays in the galaxy at its fence while its re-home comes to System 7 again",
    );
    assert_eq!(
        refused_then.2 > 0,
        run.stays > 0,
        "[{label}] (e) the directory's head refuses the copies of a re-home that stays, and only those: {refused_then:?}",
    );
}

/// A player that flies out of System 7 by its own stick.
fn a_player_leaves() -> Leaver {
    let fabric = FaultFabric::new(0x0051_9318, 2);
    let stick = Stick::default();
    let (topo, _session, player) = boot_hull_cell(&fabric, &stick, 20.0, false);
    stick.set(1);
    Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Entity(player),
        thing: player,
        trace: Trace::default(),
        most: 0,
        stays: 1,
    }
}

/// A hull that its pilot flies out of System 7 (the pilot boarded it first, and that hand-over ended).
fn a_hull_leaves() -> Leaver {
    let fabric = FaultFabric::new(0x0051_9319, 2);
    let (topo, stick, _pilot) = a_piloted_hull(&fabric);
    Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Ship(hull_entity()),
        thing: hull_entity(),
        trace: Trace::default(),
        most: 0,
        stays: 0,
    }
}

/// The hull rig with a pilot that boarded the berthed hull by its stick and holds it outward. The hull's engine is 2 m/s²,
/// so that the pilot can turn it.
fn a_piloted_hull(fabric: &FaultFabric) -> (Topology, Stick, EntityId) {
    let stick = Stick::default();
    let (mut topo, _session, pilot) = boot_hull_cell(fabric, &stick, 60.0, true);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    stick.set(1);
    fly_on(&mut topo, "the pilot boards", |t| {
        crossed_to(t, HULL_NODE, pilot)
    });
    (topo, stick, pilot)
}

#[test]
fn g_rehome_again_a_player_that_came_back_leaves_again() {
    a_rehomed_thing_leaves_again("G-REHOME-AGAIN, a player", a_player_leaves);
}

#[test]
fn g_rehome_again_a_hull_that_came_back_leaves_again() {
    a_rehomed_thing_leaves_again("G-REHOME-AGAIN, a hull", a_hull_leaves);
}

/// ★ D-36 AND D-37, THE PART THAT IS OWED, RUN (★ ADDED after G-REHOME-AGAIN's first run; the step 1 plan's §3.70 item 7). It
/// states a defect, older than part 2d, so that its cure turns it round: after a re-home the gateway still sends the
/// player's stick to the dead shard.
///
/// Example: a player flies out of System 7 at 2 m/s, and the galaxy's shard dies at the commit. The re-home brings the
/// player back to System 7 as an arrival, which holds its speed until its first stick there. The player lets the stick go.
/// Its suit would stop it in 1 tick (40 m/s²), but each stick goes to the dead galaxy. So the hold never ends, and 60
/// ticks later the player still flies on at 2 m/s.
#[test]
fn d36_the_stick_of_a_rehomed_player_still_goes_to_the_dead_shard() {
    let mut run = a_player_leaves();
    let (_, _, back) = run.out_and_re_homed();
    assert!(back.is_some(), "the re-home brings the player back");
    let speed = |run: &mut Leaver| {
        held(&mut run.topo, SHARD, run.thing)
            .expect("System 7 holds the player")
            .pose
            .vel
            .length()
    };
    let at_the_return = speed(&mut run);
    run.stick.set(0);
    let _ = run.until(60, |_| false);
    let after_the_release = speed(&mut run);
    println!(
        "[D-36] reading: the player's speed at its return {at_the_return} m/s, and 60 ticks after it let the stick go \
         {after_the_release} m/s",
    );
    assert_eq!(
        (at_the_return, after_the_release),
        (2.0, 2.0),
        "the stick does not reach the player yet (D-36); a cure makes the second speed 0",
    );
}

// ── ★ G-LOWERED-LEASE (ADDED after the same review; the step 1 plan's §3.70 item 8): an older head, then the hull leaves ──
//
// A parent holds its hull at a lease, and the lease takes the fence of each head that names the parent. A second copy of an
// older head lowers it (limit (eeee)), and the parent never reads the hull's head again by itself. Its request then states
// the lowered fence, and the orchestrator refuses it as late:
// (a) the fixture: the late head lowers the lease;
// (b) the hull still leaves that parent, and its hand-over ends;
// (c) the orchestrator refused the first attempt's requests only: the request and its 3 re-drives.

/// The lease at which `parent` holds the hull, if it holds it.
fn lease_at(topo: &mut Topology, parent: NodeId) -> Option<Fence> {
    world_of(topo, parent)
        .resource::<vd_sim::stub::ExteriorAuthority>()
        .0
        .get(&hull_realm())
        .copied()
}

/// The oldest head of the hull that the orchestrator sent to `parent` and that names `parent`: its fence and its message.
fn oldest_head_for(sent: Vec<SentCopy>, parent: NodeId) -> (Fence, SentCopy) {
    sent.into_iter()
        .filter(|copy| (copy.from == ORCH) & (copy.to == parent))
        .filter_map(
            |copy| match postcard::from_bytes::<InterShardFlow>(&copy.bytes) {
                Ok(InterShardFlow::DirectoryReply(DirectoryReply::Head {
                    key: DirectoryKey::Ship(hull),
                    record: Some(record),
                })) if (hull == hull_entity()) & (record.authority.node() == parent) => {
                    Some((record.fence, copy))
                }
                _ => None,
            },
        )
        .min_by_key(|(fence, _)| *fence)
        .expect("the orchestrator told the parent that it holds the hull")
}

/// The hull's place and speed along the way out of System 7 (its −Z), in metres and metres a second, from the parent that
/// carries it now; `None` while no parent carries it. System 7 stands at the galaxy's centre, so both state one line.
fn hull_on_the_way_out(topo: &mut Topology) -> Option<(f64, f64)> {
    let parent = *hull_holders(topo).first()?;
    let motion = world_of(topo, parent)
        .resource::<vd_sim::stub::authored::MovingChildren>()
        .motion_of(hull_realm())?;
    Some((-motion.metres().z, -motion.vel_mps().z))
}

/// The pilot's stick outward, always.
fn fly_out(_out_m: f64, _out_mps: f64) -> i32 {
    1
}

/// The pilot's stick to System 7's centre, and there the hull stops: it pushes toward the centre, and it brakes where the
/// way that is left is 1.5 times the stopping way of the engine (2 m/s²) or less.
fn fly_to_the_centre(out_m: f64, out_mps: f64) -> i32 {
    let stops_at = out_m + 1.5 * out_mps * out_mps.abs() / (2.0 * 2.0);
    if stops_at > 0.0 { -1 } else { 1 }
}

/// ★ G-LOWERED-LEASE for the parent that the hull reaches after `legs` (each one the stick and the parent it ends at): the
/// late head lowers the lease from `lease.0` to `lease.1`; then the pilot flies the hull by `pilot` to `next`. One function
/// for both kinds of parent. ★ CORRECTED after the red run: the pilot brakes inside System 7, because the hull came in at
/// about 20 m/s and left its 120 m on the other side before the first attempt's 228 ticks (11.4 s) were over.
fn a_hull_leaves_at_a_lowered_lease(
    label: &str,
    legs: &[(i32, NodeId)],
    lease: (Fence, Fence),
    (pilot, next): (fn(f64, f64) -> i32, NodeId),
) {
    let fabric = FaultFabric::new(0x0051_931A, 2);
    fabric.keep_sent(MsgClass::Saga);
    let (mut topo, stick, _pilot) = a_piloted_hull(&fabric);
    for (value, to) in legs {
        stick.set(*value);
        fly_on(&mut topo, "the hull crosses", |t| hull_holders(t) == [*to]);
    }
    let parent = legs.last().expect("the flight has a leg").1;
    let held = lease_at(&mut topo, parent);
    let (older, late_head) = oldest_head_for(fabric.take_sent(), parent);
    fabric.send_again(&late_head);
    for _ in 0..COPY_SETTLE_TICKS {
        tick(&mut topo);
    }
    let lowered = lease_at(&mut topo, parent);
    let left = step_until(&mut topo, 1_200, |t| {
        if let Some((out_m, out_mps)) = hull_on_the_way_out(t) {
            stick.set(pilot(out_m, out_mps));
        }
        (hull_holders(t) == [next]) & (live_sagas(t) == 0)
    });
    let refused = crossing_requests_refused(&mut topo);
    println!(
        "[{label}] reading: the lease {held:?}, after the late head at {older:?} {lowered:?}; at the next parent after \
         {left:?} ticks; requests refused as late or from a wrong sender {refused:?}",
    );
    assert_eq!(
        (held, lowered),
        (Some(lease.0), Some(lease.1)),
        "[{label}] (a) the fixture: the late head lowers the lease",
    );
    assert!(
        left.is_some(),
        "[{label}] (b) the hull leaves its parent: holders {:?}, the lease {:?}, refused {refused:?}",
        hull_holders(&mut topo),
        lease_at(&mut topo, parent),
    );
    assert_eq!(
        refused,
        (4, 0),
        "[{label}] (c) the first attempt's requests are refused as late: the request and its 3 re-drives",
    );
}

#[test]
fn g_lowered_lease_a_hull_still_leaves_a_star_system() {
    a_hull_leaves_at_a_lowered_lease(
        "G-LOWERED-LEASE, a star system",
        &[(1, GALAXY), (-1, SHARD)],
        (Fence(3), Fence(1)),
        (fly_out, GALAXY),
    );
}

#[test]
fn g_lowered_lease_a_hull_still_leaves_the_galaxy() {
    a_hull_leaves_at_a_lowered_lease(
        "G-LOWERED-LEASE, the galaxy",
        &[(1, GALAXY), (-1, SHARD), (1, GALAXY)],
        (Fence(4), Fence(2)),
        (fly_to_the_centre, SHARD),
    );
}

// ── ★ G-LOST-GRANT and G-LOOSE-DEAD-DEST (ADDED by slice 2's part 2f; the step 1 plan's §3.73): a loose thing is held ───
//
// A loose thing has no record in the directory: its shard's copy is all that there is of it. So both cells read, at each
// tick, that some live shard has a copy of the thing (T6 reads that never two hold it; it cannot see a lost thing).

/// ★ A LOOSE THING UNDER WATCH: its holders at each tick (T6), and the first tick at which no live shard had a copy of it.
struct LooseWatch {
    topo: Topology,
    thing: EntityId,
    trace: Trace,
    /// The ticks watched so far.
    ticks: u64,
    /// The first watched tick at which no live shard had a copy of the thing, moving or at rest.
    lost_at: Option<u64>,
}

impl LooseWatch {
    /// The hull rig with a loose thing in System 7's book at 15 m from its centre, coasting out at 3 m/s. System 7's shell
    /// is 20 m.
    fn coasting_out(fabric: &FaultFabric, seq: u64) -> LooseWatch {
        let (mut topo, _session, _player) = boot_hull_cell(fabric, &Stick::default(), 20.0, false);
        let thing = EntityId::pack(
            EntityKind::Debris,
            u32::try_from(SHARD.0).expect("the node id fits"),
            seq,
            0,
        );
        seed_loose(
            &mut topo,
            SHARD,
            SYSTEM,
            thing,
            frame_of(SYSTEM),
            DVec3::new(0.0, 0.0, 15.0),
            DVec3::new(0.0, 0.0, 3.0),
        );
        LooseWatch {
            topo,
            thing,
            trace: Trace::default(),
            ticks: 0,
            lost_at: None,
        }
    }

    /// Each live shard that has a copy of the thing, with the copy's status.
    fn copies(&mut self) -> Vec<(NodeId, vd_sim::stub::TransientStatus)> {
        let dead = self.topo.dead_nodes();
        let mut found = Vec::new();
        for node in HULL_RIG_SHARDS {
            let owned = world_of(&mut self.topo, node).resource::<vd_sim::stub::OwnedTransients>();
            let copy = owned
                .0
                .get(&self.thing)
                .or_else(|| owned.still().get(&self.thing));
            if let Some(t) = copy.filter(|_| !dead.contains(&node)) {
                found.push((node, t.status));
            }
        }
        found
    }

    /// Step at most `max` ticks until `over` holds, and read the thing at each one; the count of ticks, or `None`.
    fn until(&mut self, max: u64, over: impl Fn(&mut LooseWatch) -> bool) -> Option<u64> {
        for n in 1..=max {
            tick(&mut self.topo);
            self.ticks += 1;
            note_holders(&mut self.topo, &mut self.trace);
            if self.copies().is_empty() {
                self.lost_at.get_or_insert(self.ticks);
            }
            if over(self) {
                return Some(n);
            }
        }
        None
    }

    /// Whether `node`'s shard is the only one that has a copy of the thing, free there, with no hand-over live.
    fn is_settled_at(&mut self, node: NodeId) -> bool {
        let free = vd_sim::stub::TransientStatus::Held { outbound: None };
        (self.copies() == [(node, free)]) & (live_sagas(&mut self.topo) == 0)
    }

    /// The orchestrator's counts: requests refused toward a dead shard, and hand-overs that ended by the abandon.
    fn refused_and_abandoned(&mut self) -> (u64, u64) {
        let runtime =
            world_of(&mut self.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        (
            runtime.crossing_dest_dead(),
            runtime.dest_unreachable_resolutions(),
        )
    }
}

/// ★ G-LOST-GRANT (rule R2; the step 1 plan's §3.73 items 2, 3 and 9; written before its run): the orchestrator's question
/// of a crate's hand-over comes to System 7 before the grants of it. A real lane keeps its order, so there this is the case
/// of a lost grant (the orchestrator dies between its store's write and its send); the harness loses no message, so the
/// link holds the grants back. The fabric tries a held message again every 5 ticks. With T the tick of the first grant,
/// the grants (one each 5 ticks, at the crate's requests) are tried at T + 1, T + 6, T + 11 and T + 16, and the question
/// (sent at T + 8) at T + 9 and T + 14. The link opens after T + 11. Required:
/// (i) the fixture: the question comes before every grant;
/// (ii) at each tick some live shard has a copy of the crate, and never two hold it;
/// (iii) within 200 ticks the galaxy holds it, free, and no hand-over lives.
///
/// Predicted on the code before part 2f: FAILS at (ii), about 8 ticks after the question: System 7 ships the hand-over
/// with no crate, then again with it; the galaxy ends it as a hand-over that moved nothing, and System 7 removes its copy.
#[test]
fn g_lost_grant_a_question_before_its_grant_never_loses_the_crate() {
    let fabric = FaultFabric::new(0x0051_9321, 4);
    let mut run = LooseWatch::coasting_out(&fabric, 0x0C21);
    let asked = run.until(200, |run| live_sagas(&mut run.topo) == 1);
    hold_link(&fabric, ORCH, SHARD, true);
    let _ = run.until(11, |_| false);
    hold_link(&fabric, ORCH, SHARD, false);
    // System 7's readings: questions answered with no item, and the grants that came (that moved the crate, of another
    // stay, with no effect).
    let read = |run: &mut LooseWatch| {
        let s = stats(&mut run.topo, SHARD);
        (
            s.transient_re_solicits_empty,
            (
                s.transient_grants_applied,
                s.transient_grant_other_stay,
                s.transient_grant_noop,
            ),
        )
    };
    let at_release = read(&mut run);
    let question = run.until(10, |run| {
        stats(&mut run.topo, SHARD).transient_re_solicits_empty > 0
    });
    let at_question = read(&mut run);
    let there = run.until(200, |run| run.is_settled_at(GALAXY));
    let (copies, sagas) = (run.copies(), saga_states(&mut run.topo));
    println!(
        "[G-LOST-GRANT] reading: the crate asked after {asked:?} ticks; System 7 at the release {at_release:?}, at the \
         question ({question:?} ticks on) {at_question:?}, at the end {:?}; the crate settled in the galaxy {there:?} \
         ticks after the question; the first tick with no copy {:?} of {} watched; copies {copies:?}, sagas {sagas:?}",
        read(&mut run),
        run.lost_at,
        run.ticks,
    );
    assert_eq!(
        (asked.is_some(), at_release, at_question),
        (true, (0, (0, 0, 0)), (1, (0, 0, 0))),
        "(i) the fixture: the question comes to System 7 before every grant",
    );
    assert_eq!(
        run.lost_at, None,
        "(ii) at each tick some live shard has a copy of the crate",
    );
    let holders = run.trace.holders();
    println!("{}", holders.line("G-LOST-GRANT (ii)"));
    holders.assert_one("G-LOST-GRANT (ii)");
    assert!(
        there.is_some(),
        "(iii) within 200 ticks the galaxy holds the crate and no hand-over lives: copies {copies:?}, sagas {sagas:?}",
    );
}

/// ★ G-LOOSE-DEAD-DEST d (the step 1 plan's §3.73 items 5 and 9; written before its run): the galaxy's shard dies before a
/// crate flies out of System 7. Required:
/// (i) the fixture: the orchestrator refuses at least one request as toward a dead shard;
/// (ii) for 200 ticks after the first such request System 7 holds the crate, free, no hand-over lives, and none ended by
///     the abandon;
/// (iii) the galaxy's shard lives again: within 200 ticks the galaxy holds the crate, free, and no hand-over lives;
/// (iv) at each tick some live shard has a copy of the crate, and never two hold it.
///
/// Example: a crate flies out of System 7 while the galaxy's shard is down. It flies on in System 7's book, and it goes
/// into the galaxy when the shard is back.
///
/// Predicted on the code before part 2f: FAILS (no request is refused; the hand-over toward the dead shard starts, and its
/// abandon removes the crate from System 7, which lives and holds it).
#[test]
fn g_loose_dead_dest_d_a_crate_stays_in_its_star_system_until_the_galaxys_shard_is_back() {
    let fabric = FaultFabric::new(0x0051_9322, 2);
    let mut run = LooseWatch::coasting_out(&fabric, 0x0C22);
    fabric.kill(GALAXY);
    let refused = run.until(200, |run| run.refused_and_abandoned().0 > 0);
    let mut not_free = None;
    for n in 1..=200 {
        let _ = run.until(1, |_| false);
        if !run.is_settled_at(SHARD) {
            not_free.get_or_insert((n, run.copies(), saga_states(&mut run.topo)));
        }
    }
    let while_dead = run.refused_and_abandoned();
    // The shard that comes back keeps its own world, as a shard that was cut off does.
    drop(fabric.reregister(GALAXY));
    let there = run.until(200, |run| run.is_settled_at(GALAXY));
    let (copies, sagas) = (run.copies(), saga_states(&mut run.topo));
    println!(
        "[G-LOOSE-DEAD-DEST d] reading: the first request refused after {refused:?} ticks; in the 200 ticks after it the \
         first tick where System 7 did not hold the crate free {not_free:?}; refused and abandoned {while_dead:?}; in the \
         galaxy {there:?} ticks after its shard lives again; the first tick with no copy {:?} of {} watched; copies \
         {copies:?}, sagas {sagas:?}",
        run.lost_at, run.ticks,
    );
    assert!(
        refused.is_some(),
        "(i) the fixture: a request toward the dead galaxy is refused",
    );
    assert_eq!(
        (not_free, while_dead.1),
        (None, 0),
        "(ii) System 7 holds the crate free while the galaxy's shard is dead, and no hand-over is abandoned",
    );
    assert!(
        there.is_some(),
        "(iii) the crate goes into the galaxy when its shard lives again: copies {copies:?}, sagas {sagas:?}",
    );
    assert_eq!(
        run.lost_at, None,
        "(iv) at each tick some live shard has a copy of the crate",
    );
    let holders = run.trace.holders();
    println!("{}", holders.line("G-LOOSE-DEAD-DEST d (iv)"));
    holders.assert_one("G-LOOSE-DEAD-DEST d (iv)");
}

// ── ★ G-BURST b (ADDED by slice 2's part 2g; the step 1 plan's §3.75 item 5): a burst of hand-overs by the shipped path ──
//
// System 7's shell is 60 m: a thing leaves it at 62 m and enters it at 58 m from its centre. 100 crates start at 55 m and
// coast out at 3 m/s, 100 others start in the galaxy at 65 m and coast in at 3 m/s, each in its own direction. So all 200
// meet their edge in the same tick, after 7 m. 900 more crates stand in System 7. The law moves every crate. ★ CORRECTED
// after the first run: with a shell of 20 m the crates that came in left System 7 again on its far side, 314 ticks after
// the start, inside the gate's own rest; 60 m gives them 800 ticks.

/// System 7's shell in the burst, in metres.
const BURST_SHELL_M: f64 = 60.0;
/// The crates that cross out of System 7, and as many that cross into it.
const BURST_EACH_WAY: u32 = 100;
/// The crates that stand in System 7 during the burst.
const BURST_STANDING: u32 = 900;
/// The ticks of the burst that the bit-for-bit clause compares: the flight to the edge takes 47, a hand-over about 12.
const BURST_COMPARED_TICKS: usize = 160;

/// One crate of the burst: where it starts, in the frame of the realm that holds it, and its speed.
#[derive(Clone, Copy)]
struct BurstCrate {
    thing: EntityId,
    from: NodeId,
    to: NodeId,
    place_m: DVec3,
    vel: DVec3,
}

/// The `n`-th crate of the burst: first those that cross out, then those that cross in, then those that stand. The
/// directions lie evenly on a ball, by the golden angle.
fn burst_crate(n: u32) -> BurstCrate {
    let all = 2 * BURST_EACH_WAY + BURST_STANDING;
    let z = 1.0 - (2.0 * f64::from(n) + 1.0) / f64::from(all);
    let turn = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt()) * f64::from(n);
    let flat = (1.0 - z * z).sqrt();
    let way = DVec3::new(flat * turn.cos(), flat * turn.sin(), z);
    let (from, to, out_m, out_mps) = if n < BURST_EACH_WAY {
        (SHARD, GALAXY, BURST_SHELL_M - 5.0, 3.0)
    } else if n < 2 * BURST_EACH_WAY {
        (GALAXY, SHARD, BURST_SHELL_M + 5.0, -3.0)
    } else {
        (SHARD, SHARD, 10.0, 0.0)
    };
    BurstCrate {
        thing: EntityId::pack(
            EntityKind::Debris,
            u32::try_from(SHARD.0).expect("the node id fits"),
            0x0C30,
            n,
        ),
        from,
        to,
        place_m: way * out_m,
        vel: way * out_mps,
    }
}

/// ★ A RUN OF THE BURST: the cluster, what the shards held of the named crates at each tick, the peak of each set, and the
/// first tick at which a crate had no copy or more than one holder.
struct BurstRun {
    topo: Topology,
    store: MemStore,
    held: Vec<Vec<Vec<String>>>,
    peak: HandOverSets,
    broken: Option<String>,
}

/// The larger of two readings of each set.
fn larger(a: &HandOverSets, b: &HandOverSets) -> HandOverSets {
    let each = |a: &[usize], b: &[usize]| -> Vec<usize> {
        a.iter().zip(b).map(|(x, y)| *x.max(y)).collect()
    };
    HandOverSets {
        rows: each(&a.rows, &b.rows),
        kept: each(&a.kept, &b.kept),
        waiting: each(&a.waiting, &b.waiting),
        arriving: each(&a.arriving, &b.arriving),
        departing: each(&a.departing, &b.departing),
        pending_crossings: each(&a.pending_crossings, &b.pending_crossings),
        placing_steps: each(&a.placing_steps, &b.placing_steps),
        live_sagas: a.live_sagas.max(b.live_sagas),
        tokens: a.tokens.max(b.tokens),
    }
}

impl BurstRun {
    /// The hull rig with `crates` in the books of their shards, each at its start.
    fn with(crates: &[BurstCrate]) -> BurstRun {
        let fabric = FaultFabric::new(0x0051_9323, 2);
        let (mut topo, store, _session, _player) =
            boot_hull_cell_with_store(&fabric, &Stick::default(), BURST_SHELL_M, false);
        for c in crates {
            let realm = if c.from == SHARD { SYSTEM } else { galaxy() };
            seed_loose(
                &mut topo,
                c.from,
                realm,
                c.thing,
                frame_of(realm),
                c.place_m,
                c.vel,
            );
        }
        BurstRun {
            topo,
            store,
            held: Vec::new(),
            peak: HandOverSets::nought(HULL_RIG_SHARDS.len()),
            broken: None,
        }
    }

    /// For each crate with a copy at some shard: how many copies it has, and how many of them hold it.
    fn copies(&mut self) -> BTreeMap<EntityId, (usize, usize)> {
        let mut found: BTreeMap<EntityId, (usize, usize)> = BTreeMap::new();
        for node in HULL_RIG_SHARDS {
            let owned = world_of(&mut self.topo, node).resource::<vd_sim::stub::OwnedTransients>();
            for c in (0..2 * BURST_EACH_WAY + BURST_STANDING).map(|n| burst_crate(n).thing) {
                if let Some(copy) = owned.0.get(&c).or_else(|| owned.still().get(&c)) {
                    let entry = found.entry(c).or_default();
                    entry.0 += 1;
                    entry.1 += usize::from(copy.status.is_held());
                }
            }
        }
        found
    }

    /// Step `ticks` ticks on, and read each one: what the shards hold of `named`, the sets, and the copies of `crates`.
    fn step(&mut self, ticks: usize, crates: &[BurstCrate], named: &[BurstCrate]) {
        for _ in 0..ticks {
            tick(&mut self.topo);
            let held = named
                .iter()
                .map(|c| held_of(&mut self.topo, c.thing))
                .collect();
            self.held.push(held);
            let sets = hand_over_sets(&mut self.topo, &HULL_RIG_SHARDS);
            self.peak = larger(&self.peak, &sets);
            let copies = self.copies();
            let wrong = crates
                .iter()
                .map(|c| (c.thing, copies.get(&c.thing).copied().unwrap_or((0, 0))))
                .find(|(_, (copies, holders))| (*copies == 0) | (*holders > 1));
            if let (None, Some((thing, (copies, holders)))) = (&self.broken, wrong) {
                self.broken = Some(format!(
                    "tick {}: {thing} has {copies} copies and {holders} holders",
                    self.held.len(),
                ));
            }
        }
    }
}

/// ★ G-BURST b (rulings PH46 to PH48; the step 1 plan's §3.75 item 5; written before its run): 100 crates coast out of
/// System 7 into the galaxy and 100 others coast from the galaxy into System 7 at once, beside 900 that stand in System 7.
/// Required, exact:
/// (i) at each tick each of the 1 100 crates has a copy at some shard, and none has two holders;
/// (ii) the peaks: 200 live hand-overs, 200 go-tokens, and at each of the two shards 300 rows, 100 copies that wait for
///      their promote and 100 released ones; nothing else of a hand-over;
/// (iii) each crate ends at its far shard, free; after the rows' life nothing of a hand-over is left, also in the
///       orchestrator's store;
/// (iv) the first, the middle and the last crate of each group: what the shards hold of it at each of 160 ticks is bit for
///      bit what they hold of the same crate that crosses alone.
///
/// Predicted: PASS on the code before the index by hand-over and after it.
#[test]
fn g_burst_b_a_hundred_crates_cross_each_way_at_once_beside_nine_hundred() {
    let crates: Vec<BurstCrate> = (0..2 * BURST_EACH_WAY + BURST_STANDING)
        .map(burst_crate)
        .collect();
    let last = BURST_EACH_WAY - 1;
    let named: Vec<BurstCrate> = [0, last / 2, last]
        .into_iter()
        .flat_map(|n| [n, BURST_EACH_WAY + n])
        .map(burst_crate)
        .collect();
    let life = usize::try_from(armed_rows_life_ticks()).expect("the rows' life fits");
    let mut run = BurstRun::with(&crates);
    run.step(
        BURST_COMPARED_TICKS + life + REST_MARGIN_TICKS,
        &crates,
        &named,
    );
    let settled = vd_sim::stub::TransientStatus::Held { outbound: None };
    let mut not_there = Vec::new();
    for c in &crates {
        let at = world_of(&mut run.topo, c.to)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&c.thing)
            .map(|copy| copy.status);
        if at != Some(settled) {
            not_there.push((c.thing, at));
        }
    }
    let left = hand_over_census(&mut run.topo, &HULL_RIG_SHARDS, &run.store);
    println!("[G-BURST b] reading: the peaks {:?}", run.peak);
    let each = BURST_EACH_WAY as usize;
    let two = |n: usize| vec![n, n, 0, 0];
    assert_eq!(run.broken, None, "(i) the first tick that breaks the claim");
    assert_eq!(
        run.peak,
        HandOverSets {
            rows: two(3 * each),
            arriving: two(each),
            departing: two(each),
            live_sagas: 2 * each,
            tokens: 2 * each,
            ..HandOverSets::nought(HULL_RIG_SHARDS.len())
        },
        "(ii) the peaks: System 7, the galaxy, System 8, the hull; the orchestrator",
    );
    assert_eq!(
        (not_there, left),
        (vec![], nothing_left()),
        "(iii) the crates that are not free at their far shard, and what the hand-overs left",
    );
    for (k, c) in named.iter().enumerate() {
        let mut alone = BurstRun::with(std::slice::from_ref(c));
        alone.step(BURST_COMPARED_TICKS, &[*c], std::slice::from_ref(c));
        let differs = (0..BURST_COMPARED_TICKS)
            .find(|n| run.held[*n][k] != alone.held[*n][0])
            .map(|n| (n, run.held[n][k].clone(), alone.held[n][0].clone()));
        assert_eq!(
            differs, None,
            "(iv) {}: the first tick that differs: in the burst, alone",
            c.thing
        );
    }
}
