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
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose, Tier, frame_for_realm};
use vd_harness::client::{InputCmd, ScriptedClient};
use vd_harness::fabric::{FaultFabric, LinkPolicy};
use vd_harness::topology::{InspectReport, Topology};
use vd_sim::stub::StubStats;
use vd_tests::{
    DEST, GALAXY, GALAXY_SEED, HULL_NODE, ORCH, SHARD, entity_head_node, hull_crossing_cluster,
    hull_entity, hull_realm, live_sagas, p1_client, p2_cluster_cohost, p2_cluster_planet_in_system,
    plant_regions, plant_seed_neighbourhood_held, read_subject, realm_fence, saga_states,
};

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

/// The planet-and-star forest of M1–M3: an ambient root, System 7 (10 km), and Planet 7 (a 20 m shell) at 2 km from the
/// star's centre. The planet does not move: its stored centre is its place.
fn planet_in_system_forest() -> Vec<RealmRegion> {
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
            center: ParentCentre::authored(LatticePos::from_metres(PLANET_AT_M, system_tier)),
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
    plant_regions(&mut topo, SHARD, planet_in_system_forest(), BTreeMap::new());
    plant_regions(&mut topo, DEST, planet_in_system_forest(), BTreeMap::new());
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
    let mut topo = hull_crossing_cluster(fabric, 8);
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

    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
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

    // (a) OUT of the hull, into System 7. The ship shard's place of it is kept at each tick, by the pose's own stamp.
    let mut in_hull: BTreeMap<u64, DVec3> = BTreeMap::new();
    let into_7 = step_until(&mut topo, 600, |t| {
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
    #[allow(clippy::cast_precision_loss)]
    let seam_bound_m = 0.5e-6 * (1 + s7 - sh) as f64;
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
        #[allow(clippy::cast_precision_loss)]
        let bound_m = 0.5e-6 * steps as f64;
        worst_share = worst_share.max(off_m / bound_m);
        if at.vel != vel {
            speeds_off.push(at.vel);
        }
        tick(&mut topo);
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
