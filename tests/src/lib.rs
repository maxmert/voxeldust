//! # vd-tests — accumulated scenario suites
//!
//! Shared scenario builders/fixtures used by the integration tests in `tests/tests/`.
//! Standing rule: every phase ADDS scenarios; nothing is deleted. The accumulated
//! suite re-running green is the release gate for every later phase.

pub mod coast;
pub mod frame_fixture;
pub mod ground_rig;
pub mod rigs;

use std::collections::{BTreeMap, BTreeSet};
use vd_connection_plane::gateway::{
    AskTuning, GatewayConfig, GatewayStats, SeedInjectorConfig, TransportTuning, register_gateway,
};
use vd_connection_plane::tickets;

use vd_core::entity_kind::{DurabilityClass, EntityKind};
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_core::{AccountId, EntityId, EpochId, Fence, NodeId, SessionId, TickId, TransferId};
use vd_harness::client::{DeliveredWorldView, InputCmd, ScriptedClient};
use vd_harness::fabric::{CrashWhen, FabricTransport, FaultFabric};
use vd_harness::oracle::{
    AuthorityViolation, verify_authority_settled, verify_authority_unique_excluding,
    verify_transient_authority_held_excluding, verify_transient_conservation_tick_excluding,
    verify_transient_loss_budget,
};
use vd_harness::topology::{InspectReport, StaggerPlan, Topology};
use vd_node::ShardNode;
use vd_node::app::{NodeConfig, build_app};
use vd_node::follower::register_clock_follower;
use vd_node::orchestrator::{DirectoryRes, OrchestratorConfig, register_orchestrator_with_store};
use vd_node::saga_runtime::{ActiveTransfer, SagaRuntimeRes};
use vd_sim::capability::{CapRequest, NodeKind, ShardProfile};
use vd_sim::directory::DirectoryTuning;
use vd_sim::io::mem::{MemHub, MemSpawner, MemStore};
use vd_sim::saga::{LivenessTuning, SagaCtx};
use vd_sim::stub::{StubConfig, register_stub_shard};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, OwnerRecord};

/// The canonical P1 node ids (one orchestrator, one gateway, one stub shard;
/// clients from 100 upward).
pub const ORCH: NodeId = NodeId(1);
/// ★ D10: the base of each rig shard's life draw (one life for each shard, from its node id).
pub const RIG_LIFE: u64 = 0x5eed_0000_0000_0000;
pub const GATEWAY: NodeId = NodeId(2);
pub const SHARD: NodeId = NodeId(3);
/// The transfer DESTINATION shard (P2): a second stub in a distinct realm a player crosses INTO.
pub const DEST: NodeId = NodeId(4);
/// ★ A SPARE COMPUTER (F4's gates; ruling PH50): in a rig built for it, a shard starts under this number in the middle of the
/// scenario ([`start_shard`]). The orchestrator sends its clock to the number from the start; nobody answers there before.
pub const SPARE: NodeId = NodeId(10);

/// The auth service's signing key for test-minted login tickets.
pub const AUTH_SIGNING_KEY: [u8; 32] = [0x42; 32];

#[must_use]
pub fn auth_verifying_key() -> [u8; 32] {
    ed25519_dalek::SigningKey::from_bytes(&AUTH_SIGNING_KEY)
        .verifying_key()
        .to_bytes()
}

/// P1 world parameters shared by every scenario.
#[must_use]
pub fn stub_config() -> StubConfig {
    StubConfig {
        realm: RealmId::System(7),
        own_coord: StubConfig::root_coord(RealmId::System(7)),
        boot_ticks_p99: 0,
        // RLM 5f-3b: empty ⇒ origin-at-rest login (byte-identical); the P7 store fills it later.
        spawn_poses: std::collections::BTreeMap::new(),
        // Single-realm (co-hosting is exercised by the --triple straight-walk smoke, not these cluster
        // scenarios — their crossings target realms hosted by OTHER shards). Byte-identical default.
        held_realms: StubConfig::single_realm(RealmId::System(7)),
        frame: FrameRef::SystemSpace { system_seed: 7 },
        move_speed_mps: 2.0,
        // ★ THE RIG'S SUIT (the physics track's S1.6): it reaches the rig's speed in one tick.
        login_suit: StubConfig::rig_suit(2.0, 0.05),
        tick_dt_s: 0.05,
        // Realm SUBJECTIVE-time factor; 1.0 = objective universe time (byte-identical default).
        time_multiplier: 1.0,
        orchestrator: ORCH,
        mint_seed: 11,
        // Large window: the oracle must see a whole short test run.
        input_log_capacity: 1_000_000,
        // A small NON-ZERO recheck interval (the EXISTING knob, not a new magic number) so the
        // SOURCE periodically re-reads its REALM-lease head and self-fences the whole shard on a
        // lease revocation. The 1c.8 per-entity granted-key poll is GONE (1d.5b.2): the source
        // ENTITY self-fence is now driven by the saga-pushed ordered `Demote`, not a directory poll.
        realm_recheck_interval: 4,
        // D-3 INERT here: the cluster scenarios do not exercise the lease-renewal heartbeat (the D-3
        // cells set it explicitly). 0 = no heartbeat, matching pre-D-3 behavior.
        lease_renew_interval_ticks: 0,
        lease_ttl_ticks: 0,
        // D-3 Slice 5 INERT here (grace 0 vetoes the proactive self-fence even with recheck active);
        // the self-fence cells set it explicitly. Pre-D-3 behavior: no proactive fence.
        self_fence_grace_ticks: 0,
        max_self_fence_grace_ticks: 0,
        snapshot_datagram_budget: 1100,
        // Slice 3e / C-3: the containment re-home trigger tuning. INERT here (the cluster scenarios plant
        // no `RealmRegions`, so `evaluate_realm_boundaries` early-returns — behaviour-identical).
        boundary: vd_core::geometry::BoundaryTuning::DEFAULT,
        // The scenario library's stub realms state no seed-shaped surface (slice 5).
        surface: None,
        sea_mm: None,
        artifact: None,
        // D-WORLD-2: ARMED via THE production derivation (`crossing_redrive_env` — the same pair
        // every launcher hands its shards), so an unresolved-dest crossing re-drives a bounded
        // number of times and then aborts locally instead of stranding the entity forever.
        request_ttl_ticks: armed_request_ttl_ticks(),
        crossing_redrive_budget: armed_crossing_redrive_budget(),
        // ★ Slice 2's part 2d: the rows' life W, armed by the production derivation.
        rows_life_ticks: armed_rows_life_ticks(),
        // ★ PH52: the dwell disarmed — a fixture's shard has no store (`RealmStore` is `None`), so no thing at rest
        // would go dormant either way.
        dormant_after_ticks: 0,
        // ARMED, via THE production derivation (slice F review finding: the fixtures ran 0 while
        // the shipped boot fence REFUSES an armed world at 0 — the whole demote→take-over fill was
        // inert in every in-process scenario). Same two inputs the demand spawner and the static
        // launcher read (`static_handoff_hold_env`), so the fixtures run the shipped posture.
        handoff_hold_ttl_ticks: armed_handoff_hold_ticks(1.0 / 0.05),
    }
}

/// The hand-off hold budget, derived exactly as production derives it (`vd-bins`
/// `static_handoff_hold_env` = the demand spawner's arrival-shield duration) — the fixtures must
/// run the SHIPPED posture, not a disarmed variant the boot fence would refuse.
#[must_use]
pub fn armed_handoff_hold_ticks(tick_hz: f64) -> u32 {
    let rlm = vd_node::rlm_runtime::resolve_rlm_tuning(true, tick_hz as u32, 0, 0);
    let saga = vd_sim::saga::SagaTuning::default();
    u32::try_from(vd_sim::rlm::derive_arrival_shield_ticks(&rlm, &saga)).unwrap_or(u32::MAX)
}

/// The bounds of the universe's clock at 20 ticks a second, derived exactly as the shipped programs derive them (F8-16b).
#[must_use]
pub fn clock_bounds() -> vd_sim::rlm::ClockBounds {
    vd_sim::rlm::ClockBounds::of_hold(u64::from(armed_handoff_hold_ticks(20.0)), 20)
}

/// The armed crossing-request ttl, derived exactly as production derives it (`vd-bins`
/// `crossing_redrive_env` — the D-WORLD-2 cure): the window strictly outlasting the worst HEALTHY
/// saga resolve, after which a stranded latch re-emits its request.
#[must_use]
pub fn armed_request_ttl_ticks() -> u32 {
    vd_sim::saga::derive_request_ttl_ticks(&vd_sim::saga::SagaTuning::default())
}

/// The crossing re-drive budget, derived exactly as production derives it (`vd-bins`
/// `crossing_redrive_env` — the D-WORLD-2 cure): re-drives spent before the source-local
/// exhaustion abort clears the strand latch.
#[must_use]
pub fn armed_crossing_redrive_budget() -> u32 {
    vd_sim::saga::derive_crossing_redrive_budget(&vd_sim::saga::SagaTuning::default())
}

/// ★ The rows' life W (slice 2's part 2d), derived exactly as production derives it (`vd-bins` `crossing_redrive_env`):
/// how long a shard keeps a hand-over's rows, and how long a placing step waits for its head and a crossing for its dot.
#[must_use]
pub fn armed_rows_life_ticks() -> u32 {
    vd_sim::saga::derive_rows_life_ticks(&vd_sim::saga::SagaTuning::default())
}

/// The DEST stub's params: a DISTINCT realm (`System(8)`) + frame + mint seed so it is a
/// genuinely separate shard the player transfers INTO (not a clone of the source).
#[must_use]
pub fn dest_stub_config() -> StubConfig {
    StubConfig {
        realm: RealmId::System(8),
        // Override the inherited `{System(7)}` — this shard hosts System 8 (single-realm).
        own_coord: StubConfig::root_coord(RealmId::System(8)),
        held_realms: StubConfig::single_realm(RealmId::System(8)),
        frame: FrameRef::SystemSpace { system_seed: 8 },
        mint_seed: 17,
        ..stub_config()
    }
}

/// The PLANET login shard for the frame-conversion gate: [`SHARD`] hosts `Planet(7)`, the seed forest's
/// planet, which its star authors 20 m out from the system centre. A player logs in HERE, so the avatar is
/// born in the PLANET's own frame — and walking out of the planet is then a genuine UPWARD hand-off, the
/// direction only the parent can compute.
///
/// `own_coord` is the REAL root-rooted lineage (Universe → Galaxy → System → Planet), not a one-level
/// stub: leaving a realm reads the shard's own lineage to decide who to hand the occupant to, so a shard
/// that wrongly believes it is a root hands them to the ambient root instead of to its star.
#[must_use]
pub fn planet_stub_config() -> StubConfig {
    StubConfig {
        realm: RealmId::Planet(7),
        own_coord: vd_core::worldgen::coord_of_realm(
            &vd_physics::worldgen::realm_regions_for(FRAME_UNIVERSE_SEED),
            RealmId::Planet(7),
        )
        .expect("the seed forest gives Planet 7 a lineage back to the root"),
        held_realms: StubConfig::single_realm(RealmId::Planet(7)),
        frame: FrameRef::PlanetCentered { planet_seed: 7 },
        mint_seed: 29,
        ..stub_config()
    }
}

/// The universe seed the frame-conversion cluster's shards and their planted neighbourhoods share.
pub const FRAME_UNIVERSE_SEED: u64 = 0;

/// THE PARENT-AND-CHILD CLUSTER: orchestrator + gateway + [`SHARD`] hosting `Planet(7)` (where the player
/// logs in) + [`DEST`] hosting `System(7)`, the planet's own star — the one party that holds "I put that
/// planet at 20 m". An occupant leaving the planet is handed UP to it, which is the whole subject of the
/// frame-conversion arc.
#[must_use]
pub fn p2_cluster_planet_in_system(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    p2_cluster_planet_in_system_and(fabric, max_sessions, &[])
}

/// [`p2_cluster_planet_in_system`], with the numbers of the shards that start later (`spares`).
#[must_use]
pub fn p2_cluster_planet_in_system_and(
    fabric: &FaultFabric,
    max_sessions: usize,
    spares: &[NodeId],
) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        [&[GATEWAY, SHARD, DEST], spares].concat(),
        vec![(SHARD, planet_stub_config()), (DEST, stub_config())],
        StaggerPlan::lockstep(),
        MemStore::new(),
        default_directory_tuning(),
    )
}

/// ★ S0 (the sweep, G-SWEEP; ruling PH57; the step 1 plan's §3.87 section 5): [`p2_cluster_planet_in_system_and`] with the
/// orchestrator's store retained, so the sweep can build the orchestrator again from it (its fault F-d) and count the
/// store's records of the hand-overs. The cluster is built as [`p2_cluster_planet_in_system_and`] builds it.
///
/// **Example.** The sweep stops the orchestrator of the planet rig at tick 300 and builds it again from this store at
/// tick 340; the player's hand-over that was open goes on from the store's record.
#[must_use]
pub fn p2_cluster_planet_in_system_durable(
    fabric: &FaultFabric,
    max_sessions: usize,
    spares: &[NodeId],
) -> (Topology, MemStore) {
    p2_cluster_planet_in_system_d3(fabric, max_sessions, spares, None)
}

/// ★ S0's H21: [`p2_cluster_planet_in_system_durable`] with the shipped cloud D-3 set armed (`d3`; `None` builds it as
/// before).
#[must_use]
pub fn p2_cluster_planet_in_system_d3(
    fabric: &FaultFabric,
    max_sessions: usize,
    spares: &[NodeId],
    d3: Option<RigD3>,
) -> (Topology, MemStore) {
    let store = MemStore::new();
    let topo = build_cluster_kinds_d3(
        fabric,
        max_sessions,
        [&[GATEWAY, SHARD, DEST], spares].concat(),
        vec![
            (SHARD, NodeKind::StubShard, planet_stub_config()),
            (DEST, NodeKind::StubShard, stub_config()),
        ],
        StaggerPlan::lockstep(),
        store.clone(),
        default_directory_tuning(),
        d3,
    );
    (topo, store)
}

/// The MIDDLE link of the three-level chain cluster: the node hosting `Planet(7)`.
pub const CHAIN_MID: NodeId = NodeId(6);
/// The TOP link of the three-level chain cluster: the node hosting `System(7)`, the planet's own star.
pub const CHAIN_TOP: NodeId = NodeId(7);

/// The DEEPEST login shard: [`SHARD`] hosts `Area(7)`, the box the seed forest puts 5 m from its planet's
/// centre. A player logging in here stands three levels down, which is what makes the chain above them
/// longer than one leg.
///
/// `own_coord` is the REAL root-rooted lineage (Universe → Galaxy → System → Planet → Area), so this shard
/// knows who its parent is — and, per the ground rule, nothing else about where it sits.
#[must_use]
pub fn area_stub_config() -> StubConfig {
    StubConfig {
        realm: RealmId::Area(7),
        own_coord: vd_core::worldgen::coord_of_realm(
            &vd_physics::worldgen::realm_regions_for(FRAME_UNIVERSE_SEED),
            RealmId::Area(7),
        )
        .expect("the seed forest gives Area 7 a lineage back to the root"),
        held_realms: StubConfig::single_realm(RealmId::Area(7)),
        frame: FrameRef::AreaLocal {
            planet_seed: 7,
            area_seed: 7,
        },
        mint_seed: 31,
        ..stub_config()
    }
}

/// The TOP of the chain cluster: `System(7)` with its REAL lineage coord rather than the one-level stub
/// [`stub_config`] carries. That matters here: with the real lineage it knows it has a galaxy above it and
/// asks the directory for it every cadence — and gets nothing, because no shard is running that realm. So
/// the chain stops exactly where the world stops being spun up, which is the property under test, and not
/// because anything counted levels.
#[must_use]
pub fn chain_system_stub_config() -> StubConfig {
    StubConfig {
        own_coord: vd_core::worldgen::coord_of_realm(
            &vd_physics::worldgen::realm_regions_for(FRAME_UNIVERSE_SEED),
            RealmId::System(7),
        )
        .expect("the seed forest gives System 7 a lineage back to the root"),
        mint_seed: 37,
        ..stub_config()
    }
}

/// THE THREE-LEVEL CHAIN CLUSTER: orchestrator + gateway + [`SHARD`] hosting `Area(7)` (where the player
/// logs in) + [`CHAIN_MID`] hosting `Planet(7)` (which holds "I put that area 5 m out") + [`CHAIN_TOP`]
/// hosting `System(7)` (which holds "I put that planet 20 m out"). Three separate hosts, three separate
/// realms, and two separate numbers no single party holds both of — which is what it takes to tell a
/// per-level addition apart from one party folding a whole chain by itself.
#[must_use]
pub fn p2_cluster_area_in_planet_in_system(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, CHAIN_MID, CHAIN_TOP],
        vec![
            (SHARD, area_stub_config()),
            (CHAIN_MID, planet_stub_config()),
            (CHAIN_TOP, chain_system_stub_config()),
        ],
        StaggerPlan::lockstep(),
        MemStore::new(),
        default_directory_tuning(),
    )
}

/// Plant the seed neighbourhood on `node` with its interest bands LIVE — the same geometry
/// [`plant_seed_neighbourhood`] plants (the walk forest is byte-identical between the two presets; only
/// the interest band differs), so a shard evaluates the identical world and additionally cares about
/// where the players are. `occupant_v_max_mps` and `tick_dt_s` are the live cluster's, so the band's
/// anti-thrash pad is measured against the speed the sim integrates and the rate it ticks at.
///
/// Without this a shard never asks the directory who its parent is, so nothing about an occupant ever
/// leaves the realm they are standing in.
pub fn plant_demand_neighbourhood(
    topo: &mut Topology,
    node: NodeId,
    universe_seed: u64,
    hosted_realm: RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
) {
    plant_demand_neighbourhood_with_movers(
        topo,
        node,
        universe_seed,
        hosted_realm,
        occupant_v_max_mps,
        tick_dt_s,
        &BTreeMap::new(),
    );
}

/// [`plant_demand_neighbourhood`] plus the direct children that ORBIT — the pair of production builders
/// `shard.rs` boots a demand shard with (`RealmRegions::new(..).with_moving_children(..)`).
///
/// The walk forest's own bodies are all STATIC, and a static child makes a shard's whole realm lane empty:
/// it authors nothing per tick, so it ships nothing and cascades nothing. A scenario about what descends
/// the chain therefore has to give some body a turn, exactly as a scenario about what a moving realm draws
/// like already does — otherwise it is measuring an empty feed.
pub fn plant_demand_neighbourhood_with_movers(
    topo: &mut Topology,
    node: NodeId,
    universe_seed: u64,
    hosted_realm: RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    movers: &BTreeMap<RealmId, vd_physics::celestial::OrbitalElements>,
) {
    plant_demand_neighbourhood_with_movers_and_regions(
        topo,
        node,
        universe_seed,
        hosted_realm,
        occupant_v_max_mps,
        tick_dt_s,
        movers,
        &[],
    );
}

/// [`plant_demand_neighbourhood_with_movers`] plus PLAYER-BUILT structures appended to the shard's
/// roster — exactly the shape player-built content takes when it lands (see the fixture-forest note in
/// `vd_physics::worldgen`): a world is bodies, and where a region came from is not something anything
/// downstream asks. NOT a second world — the seed neighbourhood is planted verbatim and the extras ride
/// beside it, as a placed station or area would.
#[allow(clippy::too_many_arguments)]
pub fn plant_demand_neighbourhood_with_movers_and_regions(
    topo: &mut Topology,
    node: NodeId,
    universe_seed: u64,
    hosted_realm: RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    movers: &BTreeMap<RealmId, vd_physics::celestial::OrbitalElements>,
    extra_regions: &[vd_core::geometry::RealmRegion],
) {
    let scope: BTreeSet<RealmId> =
        vd_physics::worldgen::realm_neighbourhood_for(universe_seed, hosted_realm)
            .iter()
            .map(|r| r.realm)
            .collect();
    let mut regions: Vec<vd_core::geometry::RealmRegion> =
        vd_physics::worldgen::realm_regions_for_walk_config(
            universe_seed,
            &vd_physics::worldgen::UniverseConfig::walk_demand(occupant_v_max_mps, tick_dt_s),
        )
        .into_iter()
        .filter(|r| scope.contains(&r.realm))
        .collect();
    regions.extend_from_slice(extra_regions);
    with_node(topo, node, |s| {
        set_roster(
            s,
            vd_sim::stub::RealmRegions::new(regions)
                .with_moving_children(vd_physics::motion::kepler_motion_fns(movers.clone())),
        );
    });
}

/// task #149 — the CO-HOSTING login shard: the SAME [`SHARD`] node HOSTS its System 7 realm AND co-hosts the
/// nested Planet 7 + Area 7 child realms (the un-hosted-child cure). So a dot that walks from System 7 into
/// Planet 7 / Area 7 re-homes to a realm THIS node ALSO heads — `head(Realm(Area 7))` resolves to SHARD
/// (SOURCE==DEST), the degenerate case of the ONE uniform orchestrator saga. Matches the worldgen forest
/// (System 7 ⊃ Planet 7 ⊃ Area 7), so `plant_seed_neighbourhood` gives the shard all three regions.
#[must_use]
pub fn cohost_stub_config() -> StubConfig {
    StubConfig {
        held_realms: BTreeSet::from([RealmId::System(7), RealmId::Planet(7), RealmId::Area(7)]),
        ..stub_config()
    }
}

/// task #149 — the SOURCE==DEST cluster: orchestrator + gateway + ONE co-hosting [`SHARD`] (System 7 +
/// Planet 7 + Area 7). A durable dot that walks into Planet 7 / Area 7 drives the uniform crossing saga with
/// the SAME node as both source and dest — proving the co-hosted re-home completes (no local short-circuit).
#[must_use]
pub fn p2_cluster_cohost(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD],
        vec![(SHARD, cohost_stub_config())],
        StaggerPlan::lockstep(),
        MemStore::new(),
        default_directory_tuning(),
    )
}

/// C-6c — the GALAXY shard (`RealmId::System(GALAXY_SEED)`, the seed forest's between-systems space): the
/// shard that OWNS the between-space + System 7/System 8 as its children, so a SIBLING crossing routes
/// THROUGH it (leave System 7 → land in the Galaxy → the Galaxy shard sees the entry into System 8). This
/// is the shard the 3-shard round-trip needs so `head(Realm(Galaxy))` resolves and authority can REST in
/// the between-space. Matches `vd_core::worldgen`'s `GALAXY`.
pub const GALAXY: NodeId = NodeId(5);
/// The Galaxy realm seed — must match `vd_core::worldgen`'s `GALAXY`, the between-systems space.
///
/// ★ S9: that realm is `RealmId::Galaxy(1)`, not the `System(1)` stand-in it used to borrow. The SEED
/// is unchanged, so this shard hosts the identical realm and no fixture distance moved.
pub const GALAXY_SEED: u64 = 1;

/// The GALAXY stub's params: hosts `System(GALAXY_SEED)` (the between-space), a distinct mint seed so its
/// entities never alias the systems' (source=11, dest=17, galaxy=23).
#[must_use]
pub fn galaxy_stub_config() -> StubConfig {
    StubConfig {
        realm: RealmId::Galaxy(GALAXY_SEED),
        // Override the inherited `{System(7)}` — this shard hosts the Galaxy (single-realm; its System
        // 7/8 children are hosted by OTHER shards, so no co-hosting is needed on the Galaxy).
        own_coord: StubConfig::root_coord(RealmId::Galaxy(GALAXY_SEED)),
        held_realms: StubConfig::single_realm(RealmId::Galaxy(GALAXY_SEED)),
        frame: FrameRef::GalaxySpace {
            galaxy_seed: GALAXY_SEED,
        },
        mint_seed: 23,
        ..stub_config()
    }
}

/// The shared cluster spine: an orchestrator + a gateway + N stub shards on a fabric-backed
/// topology, built in a fixed order (orchestrator, gateway, then shards in list order — the
/// `p1_cluster` baseline must stay byte-identical). `clock_peers` are the nodes the
/// orchestrator drives the universe clock to; EVERY follower shard must be listed or its clock
/// never advances. Clients are added by the caller.
/// The cluster orchestrator's config (shared by `build_cluster` + the D-6 orchestrator-kill rebuild, so
/// a rebuilt orchestrator is built IDENTICALLY — same clock/tuning → a clean recover).
#[must_use]
pub fn orch_config(
    clock_peers: Vec<NodeId>,
    roster: BTreeMap<NodeId, ShardProfile>,
) -> OrchestratorConfig {
    OrchestratorConfig {
        epoch: EpochId(1),
        clock: clock_bounds(),
        clock_peers,
        directory: DirectoryTuning {
            lease_ttl_ticks: 1_000,
            ..DirectoryTuning::default()
        },
        // Slice 2a: the deadline producer runs LIVE in the capstone cluster (dev values 8/24).
        saga: vd_sim::saga::SagaTuning::default(),
        // D-3: kill-equivalent (n == 1) so the existing crash cells confirm a permanent kill on the
        // first NodeUnreachable; the CSCALE-1 flap cells override to n == 3 via set_liveness_tuning.
        liveness: vd_sim::saga::LivenessTuning::default(),
        // D-37: the re-home target roster (the D-6 rebuild passes the IDENTICAL one → clean recover).
        roster,
        // RLM Step 3: INERT reconciler (the cluster scenarios do not exercise realm lifecycle).
        rlm: vd_sim::rlm::RlmTuning::default(),
    }
}

/// D-37: the re-home target roster for a stub cluster — every stub shard maps to the EMPTY profile (a
/// bare-point P3 shard has no voxel/block caps). `select_rehome_target` picks the lowest LIVE one.
fn stub_roster(shard_ids: impl IntoIterator<Item = NodeId>) -> BTreeMap<NodeId, ShardProfile> {
    let empty = ShardProfile::build(CapRequest::default()).expect("empty profile is coherent");
    shard_ids.into_iter().map(|id| (id, empty)).collect()
}

/// A throwaway RLM realm spawner for the P2/P3 cluster harnesses. RLM is INERT in these clusters (the
/// reconciler never sweeps ⇒ this is never invoked); it only satisfies the boot signature. The dedicated
/// RLM E2E (`realm_lifecycle_e2e.rs`) builds its own inspectable spawner tied to the shared hub.
fn harness_spawner() -> Box<dyn vd_sim::io::RealmSpawner + Send + Sync> {
    Box::new(MemSpawner::new(MemHub::new(), NodeId(1_000_000), 8))
}

/// The default orchestrator directory tuning: a long lease, the REAPER INERT (interval 0). Every cluster
/// uses this EXCEPT the D-37 standing-re-home cell ([`reaping_directory_tuning`]) — keeping the reaper
/// CELL-3-SPECIFIC so a short lease does not spuriously lapse + reap the other crash cells' live owners.
fn default_directory_tuning() -> DirectoryTuning {
    DirectoryTuning {
        lease_ttl_ticks: 1_000,
        ..DirectoryTuning::default()
    }
}

/// D-37 Slice 3b: the CELL-3-SPECIFIC directory tuning that ARMS the standing re-home — a SHORT lease (the
/// dead source's Entity lease is already lapsed by the time it is confirmed dead) + a non-zero reaper
/// interval (the sweep that detects the lapsed + confirmed-dead + unlocked orphan and arms its re-home).
/// Deliberately NOT the cluster default (a short global lease would lapse + perturb every other cell).
fn reaping_directory_tuning() -> DirectoryTuning {
    DirectoryTuning {
        lease_ttl_ticks: 16,
        reaper_interval_ticks: 8,
        ..DirectoryTuning::default()
    }
}

/// ★ S0's H20 and H21 (the physics track's step 1 plan, §3.88): THE SHIPPED MESH'S RE-DIAL CONSTANTS, restated here
/// because vd-tests does not depend on vd-io-prod: `vd_io_prod::mesh::DEFAULT_CONFIRM_UNREACHABLE_AFTER_RETRIES`,
/// `DEFAULT_REDIAL_BACKOFF_MIN` and `DEFAULT_REDIAL_BACKOFF_MAX`. A change of the mesh's constants must change these.
pub const MESH_CONFIRM_RETRIES: u32 = 3;
/// The mesh's first re-dial interval ([`MESH_CONFIRM_RETRIES`]).
pub const MESH_BACKOFF_MIN: std::time::Duration = std::time::Duration::from_millis(50);
/// The mesh's largest re-dial interval ([`MESH_CONFIRM_RETRIES`]).
pub const MESH_BACKOFF_MAX: std::time::Duration = std::time::Duration::from_secs(5);
/// ★ H32: how long a silent link lives where no lease is renewed (`vd_io_prod::mesh`'s idle time, the profile of the
/// tests and of a cluster on one machine).
pub const MESH_LINK_IDLE_WITHOUT_LEASES: std::time::Duration = std::time::Duration::from_secs(20);

/// The rigs' tick rate: 20 ticks a second (`stub_config().tick_dt_s` is 0.05 s, and the gateway's `tick_hz` is 20).
pub const RIG_TICK_HZ: u32 = 20;

/// ★ S0's H20: THE SHIPPED MESH'S RE-DIALS AT `tick_hz` (`vd_io_prod::mesh`): the k-th re-dial falls at the sum of the
/// first k intervals, the first [`MESH_BACKOFF_MIN`] and each next one twice the one before, up to
/// [`MESH_BACKOFF_MAX`], rounded up to whole ticks; after the first interval at the cap, one re-dial each cap; the
/// notices from the re-dial [`MESH_CONFIRM_RETRIES`] on. ★ H32 (F8-15a; the step 1 plan's §3.118 item 3 (c) and (d)):
/// one notice for the peer, and a link that stood outlives its peer's silence by the lease's life and the self-fence's
/// grace of the cloud D-3 set (`vd_io_prod::boot`'s `ResolvedD3::link_idle`).
///
/// **Example.** At 20 ticks a second a silent link lives 100 ticks. Then: re-dials at 1, 3, 7, 15, 31, 63, 127 and 227
/// ticks, then every 100 ticks; the notices from the third re-dial (7 ticks) on.
#[must_use]
pub fn mesh_redial(tick_hz: u32) -> vd_harness::fabric::Redial {
    let cloud = DirectoryTuning::cloud(tick_hz);
    mesh_redial_on_links_of(
        tick_hz,
        cloud.lease_ttl_ticks + cloud.self_fence_grace_ticks,
    )
}

/// ★ H32: [`mesh_redial`] where no lease is renewed: a silent link lives [`MESH_LINK_IDLE_WITHOUT_LEASES`].
#[must_use]
pub fn mesh_redial_without_leases(tick_hz: u32) -> vd_harness::fabric::Redial {
    mesh_redial_on_links_of(
        tick_hz,
        MESH_LINK_IDLE_WITHOUT_LEASES.as_secs() * u64::from(tick_hz),
    )
}

/// ★ H32: THE RE-DIALS AS THE RIGS HAD THEM BEFORE F8-15a: a cut is known at the first held message, and each reliable
/// lane that holds one gives its own notices. The sweep's pinned tapes keep them: each tape shows its defect on the
/// network of its day. A rule of the game must hold there too, because toward a peer without a link the shipped mesh
/// also gives its notices from the first message on.
#[must_use]
pub fn mesh_redial_before_f8_15(tick_hz: u32) -> vd_harness::fabric::Redial {
    vd_harness::fabric::Redial {
        each_lane: true,
        ..mesh_redial_on_links_of(tick_hz, 0)
    }
}

/// The mesh's series of re-dials at `tick_hz`, over links that live `link_lives` ticks in a silence.
fn mesh_redial_on_links_of(tick_hz: u32, link_lives: u64) -> vd_harness::fabric::Redial {
    let ticks = |d: std::time::Duration| (d.as_micros() * u128::from(tick_hz)).div_ceil(1_000_000);
    let mut fires = Vec::new();
    let mut step = MESH_BACKOFF_MIN.min(MESH_BACKOFF_MAX);
    let mut sum = std::time::Duration::ZERO;
    while step < MESH_BACKOFF_MAX {
        sum += step;
        fires.push(u64::try_from(ticks(sum)).expect("a re-dial's tick fits a u64"));
        step = (step * 2).min(MESH_BACKOFF_MAX);
    }
    sum += MESH_BACKOFF_MAX;
    fires.push(u64::try_from(ticks(sum)).expect("a re-dial's tick fits a u64"));
    vd_harness::fabric::Redial {
        fires,
        then_every: u64::try_from(ticks(MESH_BACKOFF_MAX)).expect("the cap's ticks fit a u64"),
        first_notice: usize::try_from(MESH_CONFIRM_RETRIES).expect("the retries fit a usize"),
        link_lives,
        each_lane: false,
    }
}

/// ★ S0's H21 (the physics track's step 1 plan, §3.88): THE SHIPPED CLOUD D-3 SET AT A TICK RATE, as `resolve_d3`
/// (`vd_io_prod::boot`) gives it in the cloud profile, EXCEPT THE LEASE REAPER: the orchestrator's directory and
/// liveness, and the renewal, the re-check and the self-fence of each shard and of the gateway. The reaper stays off
/// because its follow-up is the realm lifecycle (a reaped realm is launched again), which the rigs do not run.
///
/// **Example.** At 20 ticks a second: a lease of 40 ticks, a renewal and a re-check each 10 ticks, a self-fence 60 ticks
/// after a node's last confirmation, and a death confirmed by 3 notices with no word between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigD3 {
    /// The orchestrator's directory: `DirectoryTuning::cloud` (the sweep's rigs turn the reaper off).
    pub directory: DirectoryTuning,
    /// The orchestrator's liveness: `LivenessTuning::cloud`.
    pub liveness: LivenessTuning,
    /// Each holder's renewal of its leases (the cloud directory's renewal).
    pub renew_ticks: u64,
    /// Each shard's re-check of its realm head and the gateway's of its sessions (the cloud's half a second).
    pub recheck_ticks: u64,
    /// Each holder's self-fence after its last confirmation (the cloud directory's grace).
    pub self_fence_grace_ticks: u64,
}

impl RigD3 {
    /// The shipped cloud set at `tick_hz`, the reaper off.
    #[must_use]
    pub fn cloud_without_reaper(tick_hz: u32) -> RigD3 {
        RigD3 {
            directory: DirectoryTuning {
                reaper_interval_ticks: 0,
                ..DirectoryTuning::cloud(tick_hz)
            },
            ..RigD3::cloud(tick_hz)
        }
    }

    /// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 4, gates 5 to 8): THE SHIPPED CLOUD SET AT `tick_hz`, WITH ITS
    /// REAPER, as `resolve_d3` gives it in the cloud profile.
    ///
    /// **Example.** At 20 ticks a second the reaper sweeps the directory each 4 ticks, and a lapsed row whose holder is
    /// latched dead goes 100 ticks past its lease's expiry.
    #[must_use]
    pub fn cloud(tick_hz: u32) -> RigD3 {
        let directory = DirectoryTuning::cloud(tick_hz);
        RigD3 {
            directory,
            liveness: LivenessTuning::cloud(),
            renew_ticks: directory.lease_renew_interval_ticks,
            recheck_ticks: u64::from(tick_hz) / 2,
            self_fence_grace_ticks: directory.self_fence_grace_ticks,
        }
    }

    /// A shard's config with this set armed.
    #[must_use]
    pub fn arm(&self, cfg: StubConfig) -> StubConfig {
        StubConfig {
            realm_recheck_interval: self.recheck_ticks,
            lease_renew_interval_ticks: self.renew_ticks,
            // ★ F8-16c (§3.126, rule C-5): the holder's own copy of a lease's length.
            lease_ttl_ticks: self.directory.lease_ttl_ticks,
            self_fence_grace_ticks: self.self_fence_grace_ticks,
            // ★ F7-6 (§3.101 item 3 (a)): the holder's local copy of the reassign deadline's term.
            max_self_fence_grace_ticks: self.directory.max_self_fence_grace_ticks,
            ..cfg
        }
    }
}

fn build_cluster(
    fabric: &FaultFabric,
    max_sessions: usize,
    clock_peers: Vec<NodeId>,
    shards: Vec<(NodeId, StubConfig)>,
    stagger: StaggerPlan,
    orch_store: MemStore,
    directory: DirectoryTuning,
) -> Topology {
    build_cluster_kinds(
        fabric,
        max_sessions,
        clock_peers,
        shards
            .into_iter()
            .map(|(id, cfg)| (id, NodeKind::StubShard, cfg))
            .collect(),
        stagger,
        orch_store,
        directory,
    )
}

/// The hull's own shard in the ruler-switch cluster ([`hull_crossing_cluster`]).
pub const HULL_NODE: NodeId = NodeId(9);

/// ★ THE RULER-SWITCH CLUSTER: an orchestrator, a gateway, System 7 and System 8 under one galaxy, and a
/// hull's own shard — every shard with its REAL capability profile, because the movement lanes and the
/// exterior scan are gated on what a shard IS (a star system integrates its children; a hull pushes
/// itself). The regions, the berth and the pilot are planted by the scenario.
#[must_use]
pub fn hull_crossing_cluster(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    hull_crossing_cluster_durable_orch(fabric, max_sessions).0
}

/// ★ [`hull_crossing_cluster`] with the orchestrator's store RETAINED (slice 2's part 2g; the step 1 plan's §3.75): the
/// returned handle lets a census count the store's saga and token records. Example: after a hull's round trip the store
/// holds no record of its hand-overs.
#[must_use]
pub fn hull_crossing_cluster_durable_orch(
    fabric: &FaultFabric,
    max_sessions: usize,
) -> (Topology, MemStore) {
    hull_crossing_cluster_and(fabric, max_sessions, &[])
}

/// [`hull_crossing_cluster_durable_orch`], with the numbers of the shards that start later (`spares`).
#[must_use]
pub fn hull_crossing_cluster_and(
    fabric: &FaultFabric,
    max_sessions: usize,
    spares: &[NodeId],
) -> (Topology, MemStore) {
    hull_crossing_cluster_d3(fabric, max_sessions, spares, None)
}

/// ★ S0's H21: [`hull_crossing_cluster_and`] with the shipped cloud D-3 set armed (`d3`; `None` builds it as before).
#[must_use]
pub fn hull_crossing_cluster_d3(
    fabric: &FaultFabric,
    max_sessions: usize,
    spares: &[NodeId],
    d3: Option<RigD3>,
) -> (Topology, MemStore) {
    let store = MemStore::new();
    let system = |seed: u64, mint: u64| StubConfig {
        realm: RealmId::System(seed),
        own_coord: galaxy_coord().child(vd_core::realm_path::RealmLevel::new(
            vd_core::realm_path::RealmKindTag::System,
            seed,
        )),
        held_realms: StubConfig::single_realm(RealmId::System(seed)),
        frame: FrameRef::SystemSpace { system_seed: seed },
        mint_seed: mint,
        ..stub_config()
    };
    let hull = hull_realm();
    let hull_cfg = StubConfig {
        realm: hull,
        own_coord: system(7, 0)
            .own_coord
            .child(vd_core::worldgen::level_of(hull)),
        held_realms: StubConfig::single_realm(hull),
        frame: FrameRef::ShipLocal {
            ship: hull_entity(),
        },
        mint_seed: 29,
        ..stub_config()
    };
    let topo = build_cluster_kinds_d3(
        fabric,
        max_sessions,
        [&[GATEWAY, SHARD, GALAXY, DEST, HULL_NODE], spares].concat(),
        vec![
            (
                SHARD,
                NodeKind::Shard(vd_sim::capability::profiles::system().expect("a system profile")),
                system(7, 11),
            ),
            (
                GALAXY,
                NodeKind::Shard(vd_sim::capability::profiles::galaxy().expect("a galaxy profile")),
                galaxy_stub_config(),
            ),
            (
                DEST,
                NodeKind::Shard(vd_sim::capability::profiles::system().expect("a system profile")),
                system(8, 17),
            ),
            (
                HULL_NODE,
                NodeKind::Shard(vd_sim::capability::profiles::ship().expect("a ship profile")),
                hull_cfg,
            ),
        ],
        StaggerPlan::lockstep(),
        store.clone(),
        default_directory_tuning(),
        d3,
    );
    (topo, store)
}

/// The galaxy's own coord in the ruler-switch cluster (one level: `Galaxy(GALAXY_SEED)`).
#[must_use]
pub fn galaxy_coord() -> vd_core::realm_coord::RealmCoord {
    StubConfig::root_coord(RealmId::Galaxy(GALAXY_SEED))
}

/// The one hull of the ruler-switch cluster.
#[must_use]
pub fn hull_entity() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 1, 0)
}

/// The hull as a realm.
#[must_use]
pub fn hull_realm() -> RealmId {
    RealmId::Ship(hull_entity())
}

/// [`build_cluster`] with each shard's node KIND stated: the ruler-switch cluster needs real profiles.
fn build_cluster_kinds(
    fabric: &FaultFabric,
    max_sessions: usize,
    clock_peers: Vec<NodeId>,
    shards: Vec<(NodeId, NodeKind, StubConfig)>,
    stagger: StaggerPlan,
    orch_store: MemStore,
    directory: DirectoryTuning,
) -> Topology {
    build_cluster_kinds_d3(
        fabric,
        max_sessions,
        clock_peers,
        shards,
        stagger,
        orch_store,
        directory,
        None,
    )
}

/// [`build_cluster_kinds`] with the shipped cloud D-3 set armed on the orchestrator, the gateway and each shard (★ S0's
/// H21; `None` builds the cluster as before, D-3 inert, and `directory` the orchestrator's directory).
#[allow(clippy::too_many_arguments)]
fn build_cluster_kinds_d3(
    fabric: &FaultFabric,
    max_sessions: usize,
    clock_peers: Vec<NodeId>,
    shards: Vec<(NodeId, NodeKind, StubConfig)>,
    stagger: StaggerPlan,
    orch_store: MemStore,
    directory: DirectoryTuning,
    d3: Option<RigD3>,
) -> Topology {
    let mut topo = Topology::new(fabric.clone(), stagger);

    let mut orch = build_app(
        NodeConfig {
            node_id: ORCH,
            kind: NodeKind::Orchestrator,
        },
        fabric.register(ORCH),
    );
    let (world, schedule) = orch.parts_mut();
    // D-6: the orchestrator is built against a durable Store. Normal clusters pass a fresh (genesis)
    // `MemStore` (transparent); the D-6 orchestrator-kill driver passes a RETAINED handle so a rebuilt
    // orchestrator re-hydrates the SAME committed WAL.
    let roster = stub_roster(shards.iter().map(|(id, _, _)| *id));
    // D-37 Slice 3b: override the directory tuning (reaper/lease) — most clusters pass the inert default;
    // the standing-re-home cell passes the reaping tuning.
    let mut oc = orch_config(clock_peers, roster);
    oc.directory = directory;
    if let Some(d3) = d3 {
        oc.directory = d3.directory;
        oc.liveness = d3.liveness;
    }
    register_orchestrator_with_store(
        world,
        schedule,
        &oc,
        Box::new(orch_store),
        harness_spawner(),
        // RLM 5e-3b: the crash-recovery launch seed — EMPTY for the in-process MemSpawner (byte-identical).
        vd_node::rlm_runtime::LaunchSeed::new(),
    );
    topo.add_node(Box::new(orch));

    // The STABLE routable-shard roster (FORK 5 / 1d.2): EVERY shard in the cluster, so a
    // (render-ready) dest's frames are node-class-dispatchable. The login shard `SHARD` is
    // always a member.
    let known_shards: std::collections::BTreeSet<NodeId> =
        shards.iter().map(|(id, _, _)| *id).collect();
    // ★ F8-4: the first life of the rig's gateway states the draw 0, so its session ids are those of the rig before
    // F8-4 (`session_seed` XOR 0) and no older scenario changes; [`start_gateway`] draws another one.
    topo.add_node(rig_gateway(
        fabric.register(GATEWAY),
        known_shards,
        max_sessions,
        d3,
        0,
    ));

    for (id, kind, cfg) in shards {
        let cfg = match d3 {
            Some(d3) => d3.arm(cfg),
            None => cfg,
        };
        // ★ D10: one life for each shard of the rig, from its node id ([`start_shard`] draws another one).
        topo.add_node(rig_shard(
            fabric.register(id),
            id,
            kind,
            cfg,
            RIG_LIFE ^ id.0,
        ));
    }

    topo
}

/// ★ THE AUDIT OF THE SLOT'S REPEATED WORD (F8-16c, rule B-3; ruling PH83; the step 1 plan's §3.125): with `VD_SLOT_AGAIN=1` each gateway of
/// a scenario says the word of a player's slot again at EACH tick until its answer, so in each crossing some words of it
/// come between the commit and the promote. Every scenario passes with it as without.
const SLOT_KEY: &str = "VD_SLOT_AGAIN";

/// The gateway of a rig as a process that has just started: its transport, the shards it may route to, its session
/// bound, the rig's D-3 set (`None`: D-3 inert) and the life's draw of the process (F8-4).
fn rig_gateway(
    transport: FabricTransport,
    known_shards: BTreeSet<NodeId>,
    max_sessions: usize,
    d3: Option<RigD3>,
    life: u64,
) -> Box<ShardNode<FabricTransport>> {
    let mut gateway = build_app(
        NodeConfig {
            node_id: GATEWAY,
            kind: NodeKind::Gateway,
        },
        transport,
    );
    let mut asks = AskTuning::derive(&vd_sim::saga::SagaTuning::default());
    if std::env::var(SLOT_KEY).is_ok() {
        asks.slot_again_ticks = 1;
    }
    let (world, schedule) = gateway.parts_mut();
    register_clock_follower(world, schedule, ORCH, clock_bounds());
    register_gateway(
        world,
        schedule,
        GatewayConfig {
            orchestrator: ORCH,
            // No world booted in a fixture, so the gateway states no sky (S11).
            sky: Vec::new(),
            sky_generation: 0,
            sky_frame: None,
            shard: SHARD,
            known_shards,
            auth_verifying_key: auth_verifying_key(),
            session_seed: 23,
            // THE CLUSTER'S OWN TICK RATE (20 Hz — `stub_config().tick_dt_s == 0.05`). It used to
            // read 50 here, which put the gateway and its shards on two different clocks: the
            // window keep-alive beat is derived from THIS rate and the shard's window TTL from
            // the shard's, so a 50 Hz gateway re-asserted every 25 ticks against a TTL sized in
            // 20 Hz beats — and every window LAPSED between beats. Invisible while the old
            // scenery lanes ran beside the window lane; a frozen picture once they were deleted
            // (window lane Slice C2). One cluster, one clock.
            tick_hz: 20,
            // The scenario library's gateway states a fixed world identity (slice 5); no client in
            // these scenarios states a world hello.
            world: vd_terrain::WorldIdentity {
                declared: 0,
                measured: 0,
            },
            // The send-ahead's lead, as the gateway binary states it (ruling B86 item 4).
            fine_lead: vd_connection_plane::gateway::FineLead::STATED,
            trace_realm_kind: None,
            // D-3 INERT: the cluster scenarios do not exercise the session heartbeat (the D-3 cells do; ★ S0's H21
            // arms the shipped cloud set, `d3`).
            lease_renew_interval_ticks: d3.map_or(0, |d3| d3.renew_ticks),
            lease_ttl_ticks: d3.map_or(0, |d3| d3.directory.lease_ttl_ticks),
            // D-3 Slice 5b INERT here (grace 0 vetoes the proactive self-fence; the self-fence cells set
            // these explicitly). Pre-D-3 behavior: no recheck, no proactive fence.
            session_recheck_interval: d3.map_or(0, |d3| d3.recheck_ticks),
            self_fence_grace_ticks: d3.map_or(0, |d3| d3.self_fence_grace_ticks),
            // 3g abort-leg lever INERT for every cluster (behaviour-identical); `arm_gateway_reject`
            // sets it live on the gateway node when a test wants the pre-CAS abort.
            reject_next_prepare: None,
            // 5f-3c: the trusted-gateway seed injector is UNARMED here ⇒ INERT (byte-identical: the
            // cluster scenarios pre-spawn their shards, so no login-driven RealmDemand is emitted).
            // The world is EXPLICIT (the walk fixture, lowered): `Default` — which built a world
            // silently inside the shipped gateway library — is deleted (D-WORLD-5, batch review).
            seed_injector: SeedInjectorConfig::inert(
                vd_physics::worldgen::WorldView::hand_placed(
                    &vd_physics::worldgen::UniverseConfig::walk_scale(),
                )
                .lowered(),
            ),
            tuning: TransportTuning {
                max_sessions,
                max_buffered_inputs: TransportTuning::DEFAULT_MAX_BUFFERED_INPUTS,
                asks,
            },
        },
        vd_sim::io::LifeDraw(life),
    );
    Box::new(gateway)
}

/// ★ A GATEWAY THAT STARTS IN THE MIDDLE OF A SCENARIO (F8-4's gates; ruling PH63; the step 1 plan's §3.93): a new
/// process with the gateway's number, built as the rig's gateway with D-3 inert. It remembers nothing: the old process
/// is gone with its sessions, and the messages that nobody took come to the new one. Its life's draw is of this tick,
/// so no life repeats (F8-4).
///
/// **Example.** The computer of the gateway stops, and the same computer comes back with the same number. Each player
/// who was online logs in again.
pub fn start_gateway(
    topo: &mut Topology,
    fabric: &FaultFabric,
    known_shards: BTreeSet<NodeId>,
    max_sessions: usize,
) {
    start_gateway_d3(topo, fabric, known_shards, max_sessions, None);
}

/// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 4, gate 6): [`start_gateway`] with a rig's D-3 set (`None`: D-3
/// inert, as [`start_gateway`]). The new process renews and re-checks its sessions as the one before it did.
///
/// **Example.** The gateway of a cloud rig stops, and a new process starts at once under its number; it renews the
/// sessions of its own life each 10 ticks, and none of the life before it.
pub fn start_gateway_d3(
    topo: &mut Topology,
    fabric: &FaultFabric,
    known_shards: BTreeSet<NodeId>,
    max_sessions: usize,
    d3: Option<RigD3>,
) {
    let life = RIG_LIFE ^ GATEWAY.0 ^ (topo.tick().0 << 16);
    topo.replace_node(rig_gateway(
        fabric.reregister(GATEWAY),
        known_shards,
        max_sessions,
        d3,
        life,
    ));
}

/// ★ F8-11 (ruling PH80; the step 1 plan's §3.110 item 4 (7)): [`start_gateway`] with a STATED life's draw, so that a
/// test can make a new life repeat the draw of an earlier one: its session ids then come again by force. A fixture of
/// G-ACCOUNT-E2E only; a real process draws its life from the operating system (F8-4), so two lives meet on one id only
/// by chance.
///
/// **Example.** The computer of the gateway stops and comes back under its number with the draw of its first life (0),
/// so the first login of its new life gets the session id of the first login of its earlier life.
pub fn start_gateway_with_life(
    topo: &mut Topology,
    fabric: &FaultFabric,
    known_shards: BTreeSet<NodeId>,
    max_sessions: usize,
    life: u64,
) {
    topo.replace_node(rig_gateway(
        fabric.reregister(GATEWAY),
        known_shards,
        max_sessions,
        None,
        life,
    ));
}

/// One shard of a rig as a process that has just started: its transport, its number, its kind, its realm's config, and the
/// life number of the process (D10).
fn rig_shard(
    transport: FabricTransport,
    node_id: NodeId,
    kind: NodeKind,
    cfg: StubConfig,
    life: u64,
) -> Box<ShardNode<FabricTransport>> {
    let mut shard = build_app(NodeConfig { node_id, kind }, transport);
    let (world, schedule) = shard.parts_mut();
    register_clock_follower(world, schedule, cfg.orchestrator, clock_bounds());
    register_stub_shard(world, schedule, cfg, vd_sim::io::LifeDraw(life));
    Box::new(shard)
}

/// ★ A SHARD THAT STARTS IN THE MIDDLE OF A SCENARIO (F4's gates; ruling PH50; the step 1 plan's §3.80): a new process with the
/// number `id`, built as every shard of the rig. It remembers nothing: where the rig has the number already, the old
/// process is gone with its memory, and the messages that nobody took come to the new one. Its life number is of this tick, so no
/// life repeats (D10).
///
/// **Example.** The computer of System 7's shard stops. Another computer starts a shard for System 7, or the same computer
/// comes back with the same number.
pub fn start_shard(
    topo: &mut Topology,
    fabric: &FaultFabric,
    id: NodeId,
    kind: NodeKind,
    cfg: StubConfig,
) {
    let life = RIG_LIFE ^ id.0 ^ (topo.tick().0 << 16);
    if topo.node_mut(id).is_some() {
        topo.replace_node(rig_shard(fabric.reregister(id), id, kind, cfg, life));
    } else {
        topo.add_node(rig_shard(fabric.register(id), id, kind, cfg, life));
    }
}

/// Build the canonical P1 cluster (orchestrator + gateway + ONE stub shard) onto a
/// fabric-backed topology. Clients are added by the caller.
#[must_use]
pub fn p1_cluster(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD],
        vec![(SHARD, stub_config())],
        StaggerPlan::lockstep(),
        MemStore::new(), // a fresh (genesis) store — this cluster is not rebuilt
        default_directory_tuning(),
    )
}

/// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 4, gates 5 to 8): [`p1_cluster`] with a rig's D-3 set armed on
/// the orchestrator, the gateway and the shard. With [`RigD3::cloud`] the reaper runs as in the cloud.
///
/// **Example.** A player walks on System 7 through the one gateway; the gateway renews its session each 10 ticks, the
/// shard renews the player's lease each 10 ticks, and the orchestrator's reaper sweeps each 4 ticks.
#[must_use]
pub fn p1_cluster_d3(fabric: &FaultFabric, max_sessions: usize, d3: RigD3) -> Topology {
    build_cluster_kinds_d3(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD],
        vec![(SHARD, NodeKind::StubShard, stub_config())],
        StaggerPlan::lockstep(),
        MemStore::new(),
        default_directory_tuning(),
        Some(d3),
    )
}

/// Build the P2 transfer cluster: P1 plus a SECOND stub shard at [`DEST`] in a distinct realm,
/// with `DEST` added to the orchestrator's clock peers so it follows the clock and wins its own
/// realm lease — the source/dest pair a cross-shard transfer hands a player between.
#[must_use]
pub fn p2_cluster(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, DEST],
        vec![(SHARD, stub_config()), (DEST, dest_stub_config())],
        StaggerPlan::lockstep(),
        MemStore::new(), // a fresh (genesis) store — this cluster is not rebuilt
        default_directory_tuning(),
    )
}

/// D-37 Slice 3b: the P2 transfer cluster with the REAPING directory tuning (short lease + non-zero reaper
/// interval) so the standing reaper-driven re-home (CELL 3) actually fires in the full kill scenario.
/// Identical to [`p2_cluster`] otherwise. CELL-3-specific (the other crash cells keep the inert default).
#[must_use]
pub fn p2_cluster_reaping(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, DEST],
        vec![(SHARD, stub_config()), (DEST, dest_stub_config())],
        StaggerPlan::lockstep(),
        MemStore::new(),
        reaping_directory_tuning(),
    )
}

/// The P2 transfer cluster whose orchestrator is built against a caller-RETAINED `MemStore` (D-6): the
/// returned handle lets the orchestrator-kill driver rebuild the orchestrator against the SAME committed
/// WAL (the kill-9 analog). Identical to [`p2_cluster`] otherwise.
#[must_use]
pub fn p2_cluster_durable_orch(fabric: &FaultFabric, max_sessions: usize) -> (Topology, MemStore) {
    let store = MemStore::new();
    let topo = build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, DEST],
        vec![(SHARD, stub_config()), (DEST, dest_stub_config())],
        StaggerPlan::lockstep(),
        store.clone(),
        default_directory_tuning(),
    );
    (topo, store)
}

/// The P2 transfer cluster under a deliberate `StaggerPlan` (D-7b): the source/dest process the
/// handoff at SKEWED local ticks, so a per-tick conservation gate can prove the structural
/// drop-before-promote never double-holds even when one shard lags the other.
#[must_use]
pub fn p2_cluster_staggered(
    fabric: &FaultFabric,
    max_sessions: usize,
    stagger: StaggerPlan,
) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, DEST],
        vec![(SHARD, stub_config()), (DEST, dest_stub_config())],
        stagger,
        MemStore::new(), // a fresh (genesis) store — this cluster is not rebuilt
        default_directory_tuning(),
    )
}

/// C-6c — the 3-SHARD GALAXY cluster: orchestrator + gateway + THREE stub shards — System 7 (the login
/// shard, [`SHARD`]), the Galaxy between-space ([`GALAXY`], `System(GALAXY_SEED)`), and System 8
/// ([`DEST`]) — so a dot re-homes through the FULL containment chain System 7 → Galaxy → System 8 → Galaxy
/// → System 7. All three shards win their realm leases through the REAL directory, and the gateway's
/// `known_shards` = {SHARD, GALAXY, DEST} routes every shard's frames. This is the harness-tier substrate
/// for the round-trip gate; the seed-forest containment neighbourhood is planted per-shard by the caller.
#[must_use]
pub fn p3_galaxy_cluster(fabric: &FaultFabric, max_sessions: usize) -> Topology {
    build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, GALAXY, DEST],
        vec![
            (SHARD, stub_config()),
            (GALAXY, galaxy_stub_config()),
            (DEST, dest_stub_config()),
        ],
        StaggerPlan::lockstep(),
        MemStore::new(), // a fresh (genesis) store — this cluster is not rebuilt
        default_directory_tuning(),
    )
}

/// ★ C-6c's GALAXY cluster with the orchestrator's store RETAINED (slice 2's census, G-COUNT; the step 1 plan's
/// §3.59): identical to [`p3_galaxy_cluster`], and the returned handle lets the census count the store's saga and
/// token records.
#[must_use]
pub fn p3_galaxy_cluster_durable_orch(
    fabric: &FaultFabric,
    max_sessions: usize,
) -> (Topology, MemStore) {
    let store = MemStore::new();
    let topo = build_cluster(
        fabric,
        max_sessions,
        vec![GATEWAY, SHARD, GALAXY, DEST],
        vec![
            (SHARD, stub_config()),
            (GALAXY, galaxy_stub_config()),
            (DEST, dest_stub_config()),
        ],
        StaggerPlan::lockstep(),
        store.clone(),
        default_directory_tuning(),
    );
    (topo, store)
}

/// ★ THE SETS THAT A HAND-OVER LEAVES BEHIND, at each shard, and the orchestrator's live sagas and go-tokens (slice 2's
/// G-COUNT and G-RETIRED; the step 1 plan's §3.59, §3.68 and §3.71): the exact size of each one. At rest, after the rows'
/// life, each one is nought ([`HandOverSets::nought`]). Example: a player goes out of System 7 into the galaxy and back;
/// after the rows' life no shard keeps a row, a kept id, a copy in a hand-over tier or a waiting step for it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HandOverSets {
    /// Each shard's step journal rows, in the order of the shards asked for.
    pub rows: Vec<usize>,
    /// Each shard's kept ids: batches with no adopted thing that it acknowledges at each tick.
    pub kept: Vec<usize>,
    /// Each shard's batches with no thing that wait for the next emit.
    pub waiting: Vec<usize>,
    /// Each shard's `Arriving` copies.
    pub arriving: Vec<usize>,
    /// Each shard's `Departing` copies.
    pub departing: Vec<usize>,
    /// Each shard's crossings that wait for their dot's adopt.
    pub pending_crossings: Vec<usize>,
    /// Each shard's placing steps that wait for their subject's head (part 2d).
    pub placing_steps: Vec<usize>,
    /// The orchestrator's live sagas.
    pub live_sagas: usize,
    /// The orchestrator's go-tokens in its RAM (★ MOVED here by slice 2's part 2e, so G-RETIRED reads them too).
    pub tokens: usize,
}

impl HandOverSets {
    /// The reading of `shards` shards at which nothing of a hand-over is left.
    #[must_use]
    pub fn nought(shards: usize) -> HandOverSets {
        let none = || vec![0; shards];
        HandOverSets {
            rows: none(),
            kept: none(),
            waiting: none(),
            arriving: none(),
            departing: none(),
            pending_crossings: none(),
            placing_steps: none(),
            live_sagas: 0,
            tokens: 0,
        }
    }
}

/// ★ THE HAND-OVER CENSUS (slice 2's G-COUNT; the step 1 plan's §3.59): the exact size of each set that a hand-over
/// leaves behind, at each shard and at the orchestrator. At rest, after the limit, each one is nought. Example: a crate
/// goes out of System 7 into the galaxy and back; when it rests in System 7 again, no shard keeps a row, a kept id or
/// a copy in a hand-over tier for it, and the orchestrator keeps no saga, token or store record for its two batches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HandOverCensus {
    /// Each shard's sets and the orchestrator's live sagas and go-tokens.
    pub sets: HandOverSets,
    /// The store's saga snapshots.
    pub saga_records: usize,
    /// The store's go-token records.
    pub token_records: usize,
}

/// ★ Read the sets of `shards` and the orchestrator's live sagas and go-tokens ([`HandOverSets`]).
#[must_use]
pub fn hand_over_sets(topo: &mut Topology, shards: &[NodeId]) -> HandOverSets {
    let mut sets = HandOverSets::default();
    for n in shards {
        let (rows, kept, waiting, arriving, departing, pending, placing) =
            with_node(topo, *n, |s| {
                let w = s.world_mut();
                let owned = w.resource::<vd_sim::stub::OwnedTransients>();
                let tier = |arriving: bool| {
                    owned
                        .0
                        .walk()
                        .filter(|(_, t)| match t.status {
                            vd_sim::stub::TransientStatus::Arriving { .. } => arriving,
                            vd_sim::stub::TransientStatus::Departing { .. } => !arriving,
                            _ => false,
                        })
                        .count()
                };
                (
                    w.resource::<vd_sim::stub::AppliedSteps>().len(),
                    owned.2.kept(),
                    owned.2.waiting(),
                    tier(true),
                    tier(false),
                    w.resource::<vd_sim::stub::PendingCrossings>().len(),
                    w.resource::<vd_sim::stub::PlacingSteps>().len(),
                )
            });
        sets.rows.push(rows);
        sets.kept.push(kept);
        sets.waiting.push(waiting);
        sets.arriving.push(arriving);
        sets.departing.push(departing);
        sets.pending_crossings.push(pending);
        sets.placing_steps.push(placing);
    }
    sets.live_sagas = live_sagas(topo);
    sets.tokens = with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<SagaRuntimeRes>()
            .batch_goes()
            .len()
    });
    sets
}

/// ★ Read the hand-over census of `shards` and of the orchestrator whose store is `store` (slice 2's G-COUNT).
#[must_use]
pub fn hand_over_census(
    topo: &mut Topology,
    shards: &[NodeId],
    store: &MemStore,
) -> HandOverCensus {
    let sets = hand_over_sets(topo, shards);
    let (saga_records, token_records) = vd_node::saga_runtime::hand_over_records(store);
    HandOverCensus {
        sets,
        saga_records,
        token_records,
    }
}

/// ★ THE HAND-OVER COUNTERS (slice 2's G-COUNT): each shard's counters that a step of a hand-over moves (a request,
/// a grant, a batch, an adopt, an acknowledgement again, a release, a promote, a re-solicit), then the orchestrator's
/// grants and token writes. At rest none of them moves.
#[must_use]
pub fn hand_over_counters(topo: &mut Topology, shards: &[NodeId]) -> Vec<u64> {
    let mut counters = Vec::new();
    for n in shards {
        let s = shard_stats(topo, *n);
        counters.extend([
            s.transient_crossings_requested,
            s.transient_grants_applied,
            s.transient_grant_noop,
            s.transient_grant_other_stay,
            s.transients_emitted,
            s.transient_batches_with_no_thing,
            s.transients_adopted,
            s.transients_adopt_redelivered,
            s.transient_batches_kept,
            s.batch_adopts_redriven,
            s.transients_handed_off,
            s.transient_release_noop,
            s.transients_promoted,
            s.transient_drop_noop,
            s.re_solicits_received,
            s.crossings_requested,
            s.crossings_applied,
            s.crossings_redriven,
        ]);
    }
    let (granted, writes) = with_orchestrator(topo, |orch| {
        let rt = orch.world_mut().resource::<SagaRuntimeRes>();
        (rt.transient_crossings_granted(), rt.batch_go_writes())
    });
    counters.extend([granted, writes]);
    counters
}

/// Borrow a topology node downcast to its concrete `ShardNode<FabricTransport>` so scenario code
/// can drive/read it directly (orchestrator = saga producer + directory; gateway = route/stats).
fn with_node<R>(
    topo: &mut Topology,
    id: NodeId,
    f: impl FnOnce(&mut ShardNode<FabricTransport>) -> R,
) -> R {
    let node = topo.node_mut(id).expect("node present");
    let shard = node
        .as_any_mut()
        .expect("ShardNode opts into downcasting")
        .downcast_mut::<ShardNode<FabricTransport>>()
        .expect("the node is a ShardNode");
    f(shard)
}

/// ★ THE ROSTER OF A COMPUTER, NAMED AS ITS OWN REALM'S (`StubConfig::realm`), as the game's boot names it (`bin/shard.rs`). A
/// roster with no name keeps no index of its children and takes no reach of them, so each child would owe the lineage for good
/// (F8-16c, rule B-4; FOUND by the liveness test: a planet said twice as many live bits to its star as the contract states).
fn set_roster(shard: &mut ShardNode<FabricTransport>, roster: vd_sim::stub::RealmRegions) {
    let world = shard.world_mut();
    let own = world.resource::<StubConfig>().realm;
    *world.resource_mut::<vd_sim::stub::RealmRegions>() = roster.with_own_realm(own);
}

/// Borrow the orchestrator's concrete node — the saga producer + the directory live there.
fn with_orchestrator<R>(
    topo: &mut Topology,
    f: impl FnOnce(&mut ShardNode<FabricTransport>) -> R,
) -> R {
    with_node(topo, ORCH, f)
}

/// Slice 3g abort-leg: ARM the gateway's one-shot `reject_next_prepare` lever (the SOLE way to drive a
/// crossing-origin durable saga into its pre-CAS abort in a cluster — the gateway is the durable Prepare
/// decider). The NEXT `PrepareSubscribe` the gateway would answer `Ready` instead replies
/// `Prepared{ Rejected(reject) }`, then the gateway self-clears the lever (one-shot). `GatewayConfig` is a
/// live `#[derive(Resource)]` inserted by `register_gateway`, so `resource_mut::<GatewayConfig>()` mutates it.
pub fn arm_gateway_reject(
    topo: &mut Topology,
    reject: vd_wire::seams::transfer_control::PrepareReject,
) {
    with_node(topo, GATEWAY, |gw| {
        gw.world_mut()
            .resource_mut::<GatewayConfig>()
            .reject_next_prepare = Some(reject);
    });
}

/// Read the player's transfer SUBJECT live from the orchestrator directory: the `Session`, the
/// single `Entity` record (the avatar), and the fence it is recorded at — the CAS expectation
/// is the DIRECTORY record's fence, never a hardcoded literal or the shard's own copy.
#[must_use]
pub fn read_subject(topo: &mut Topology) -> (SessionId, EntityId, Fence) {
    with_orchestrator(topo, |orch| {
        let dir = orch.world_mut().resource::<DirectoryRes>();
        let mut session = None;
        let mut entity = None;
        for (key, record) in dir.0.entries() {
            match key {
                DirectoryKey::Session(s) => session = Some(*s),
                DirectoryKey::Entity(e) => entity = Some((*e, record.fence)),
                _ => {}
            }
        }
        let session = session.expect("the session is recorded");
        let (entity, fence) = entity.expect("the avatar entity is recorded");
        (session, entity, fence)
    })
}

/// Trigger a REAL transfer through the orchestrator's saga runtime — the same producer 1d
/// shards will use (never hand-fed acks): it emits the real
/// `PrepareSubscribe → RequestCut → FreezeSource → CommitAuthority` over the fabric.
///
/// ★ THE SOURCE KNOWS OF IT (F8-16a; the step 1 plan's §3.124): each durable hand-over begins with its source's own request,
/// and the source's latch names it until it ends. By that latch the flush starts the thing's hold, and an input behind the
/// record counts at the destination alone. So this rig latches the request as the source does. Before, the flush was a
/// stranger's for the source, and with the lanes' order the source counted an input behind its record as its own.
pub fn trigger_transfer(topo: &mut Topology, ctx: SagaCtx) {
    if let (DurabilityClass::Durable, DirectoryKey::Entity(entity)) = (ctx.class, ctx.subject) {
        with_node(topo, ctx.source, |source| {
            let world = source.world_mut();
            let now = world.resource::<vd_sim::runtime::ClockSample>().local_tick;
            let mut asked = world.resource_mut::<vd_sim::stub::RequestInFlight>();
            asked.0.insert(entity, ctx.transfer);
            let mut progress = world.resource_mut::<vd_sim::stub::CrossingProgress>();
            let state = progress.0.entry(entity).or_default();
            state.last_commit_tick = Some(now);
            state.latched_crossing = Some(vd_sim::stub::LatchedCrossing {
                to_realm: ctx.to_realm,
                subject_fence: ctx.expected_fence,
                session: ctx.session,
                exterior: false,
                to_parent: ctx.to_parent,
            });
        });
    }
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource_mut::<SagaRuntimeRes>()
            .start_transfer(ctx, GATEWAY);
    });
}

/// Read a realm's recorded fence from the orchestrator directory (D-7: the transient go-token /
/// adopt anchor fence is read from the directory, never a hardcoded literal).
#[must_use]
pub fn realm_fence(topo: &mut Topology, realm: RealmId) -> Fence {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<DirectoryRes>()
            .0
            .head(DirectoryKey::Realm(realm))
            .expect("realm recorded")
            .fence
    })
}

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): the directory names `node` as the holder of `realm` now, at the
/// next fence, as it does when another computer takes the realm of a computer that nobody hears. So the first computer can hold
/// no loose thing of the realm any more.
pub fn realm_goes_to(topo: &mut Topology, realm: RealmId, node: NodeId) {
    let fence = realm_fence(topo, realm).next();
    let now = vd_core::UniverseTick(topo.tick().0);
    with_orchestrator(topo, |orch| {
        let dir = &mut orch.world_mut().resource_mut::<DirectoryRes>().0;
        let _ = dir.grant(
            DirectoryKey::Realm(realm),
            AuthorityRef::Shard(node),
            fence,
            now,
        );
    });
}

/// The seeded Debris origin (D-7b) — the SINGLE source of the crossing pose's `pos0`/`tick0`, shared
/// by [`seed_transient_crossing`] AND the e2e ballistic-trajectory assertion, so the expected
/// trajectory can NEVER silently drift from what the seed actually writes (no-drift discipline).
pub const TRANSIENT_SEED_POS0: vd_core::glam::DVec3 = vd_core::glam::DVec3::new(4.0, 5.0, 6.0);
/// See [`TRANSIENT_SEED_POS0`] — the seeded crossing pose's analytic-clock origin `tick0`.
pub const TRANSIENT_SEED_TICK0: vd_core::UniverseTick = vd_core::UniverseTick(1);

/// D-7: seed a Debris transient on the SOURCE shard ([`SHARD`]) as a pending Crossing to the DEST
/// realm — the TEST-driven boundary-heuristic stand-in (the autonomous geometric trigger is P4/P5).
/// The matching batch saga must be triggered separately via [`trigger_transfer`] with a Transient
/// ctx carrying the SAME `batch` id. `anchor` is the source's realm-lease fence; `dst_realm_fence`
/// the dest's (both via [`realm_fence`]).
pub fn seed_transient_crossing(
    topo: &mut Topology,
    entity: EntityId,
    batch: TransferId,
    anchor: Fence,
    dst_realm_fence: Fence,
    vel: vd_core::glam::DVec3,
) {
    // The seeded pose is stated in the DEST realm's frame — what a LAWFUL travel chain delivers
    // (SL2: out into the shared parent and in again; these two systems are SIBLINGS with no shared
    // parent region planted, so nothing on the way could convert). The dest's receiver guard
    // (`place_arriving_pose`, audit :105/:374/:384) now REFUSES what it cannot measure: a pose left
    // in the SOURCE's frame no longer adopts — see `seed_transient_crossing_in_frame` and the
    // p3 mis-framed refusal gate.
    seed_transient_crossing_in_frame(
        topo,
        entity,
        batch,
        anchor,
        dst_realm_fence,
        vel,
        dest_stub_config().frame,
    );
}

/// [`seed_transient_crossing`] with an EXPLICIT pose frame — the p3 frame-sensitivity gate seeds a
/// crossing whose pose stays in the SOURCE's frame to prove the dest's convert-or-refuse guard.
pub fn seed_transient_crossing_in_frame(
    topo: &mut Topology,
    entity: EntityId,
    batch: TransferId,
    anchor: Fence,
    dst_realm_fence: Fence,
    vel: vd_core::glam::DVec3,
    frame: vd_core::pose::FrameRef,
) {
    with_node(topo, SHARD, |s| {
        let pose = vd_core::pose::StampedPose {
            vel,
            ..vd_core::pose::StampedPose::at_rest(frame, TRANSIENT_SEED_POS0, TRANSIENT_SEED_TICK0)
        };
        s.world_mut()
            .resource_mut::<vd_sim::stub::OwnedTransients>()
            .0
            .insert(
                entity,
                vd_sim::stub::Transient {
                    pose,
                    anchor_fence: anchor,
                    status: vd_sim::stub::TransientStatus::Crossing {
                        dest: DEST,
                        to_realm: dest_stub_config().realm,
                        dst_realm_fence,
                        batch,
                        to_parent: None,
                    },
                    // Slice 3d: the geometric-trigger prev-offset seed (the test plants no boundaries,
                    // so it is never read — seed to the pose offset for the degenerate first segment).
                    prev_at: pose.universe_tick,
                    prev_offset: pose.pos,
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
    });
}

/// The ambient ROOT realm (`parent: None`) for a crossing-e2e region forest — a huge shell covering
/// everything, so the `container` fold is total (an entity is ALWAYS in ≥1 realm).
pub const CROSSING_ROOT_REALM: RealmId = RealmId::System(0);

/// Build a velocity-safe [`ContainmentBand`](vd_core::geometry::ContainmentBand) for a crossing-e2e region,
/// sized against the dot's own walk speed (the only motion in these fixtures) so it can never flap.
fn crossing_band() -> vd_core::geometry::ContainmentBand {
    vd_core::geometry::ContainmentBand::for_containment_velocity_safe(
        50.0,  // inset (m inside to acquire)
        100.0, // outset_min (m outside to release)
        stub_config().move_speed_mps,
        stub_config().tick_dt_s,
        1.0, // k_safety_extra
    )
    .expect("valid crossing containment band")
}

/// One `RealmRegion` shell at the origin of `realm`'s frame, radius `r`, nested under `parent`.
fn crossing_region(
    realm: RealmId,
    parent: Option<RealmId>,
    r: f64,
) -> vd_core::geometry::RealmRegion {
    use vd_core::pose::{LatticePos, frame_for_realm};
    vd_core::geometry::RealmRegion {
        realm,
        center: vd_core::geometry::ParentCentre::authored(LatticePos::ORIGIN),
        frame: frame_for_realm(realm, None).expect("System realm always resolves a frame"),
        shape: vd_core::geometry::Boundary::Shell { r },
        look: Some(vd_core::geometry::Boundary::Shell { r }),
        band: crossing_band(),
        aoi: vd_core::geometry::AoiConfig::inert(),
        parent,
    }
}

/// Slice 3g (C-3 CONTAINMENT) — install a REGION forest into the SOURCE shard's ([`SHARD`]) `RealmRegions`
/// resource, ARMING the containment re-home trigger (`evaluate_realm_boundaries` early-returns while the
/// registry is empty, so the cluster is behaviour-identical until this plant). The caller owns the region
/// set. INERT until this call.
pub fn plant_crossing_boundaries(
    topo: &mut Topology,
    regions: Vec<vd_core::geometry::RealmRegion>,
) {
    with_node(topo, SHARD, |s| {
        set_roster(s, vd_sim::stub::RealmRegions::new(regions));
    });
}

/// C-6c — plant the SEED-DERIVED containment neighbourhood (`vd_physics::worldgen::realm_neighbourhood_for`)
/// on the shard `node` (its own realm + ancestors + owned children). ARMS the containment detector on that
/// shard so a re-home is driven by seed geometry, not an authored fixture. `universe_seed` matches the
/// shard's boot seed. NOTE (D-WORLD-5): the geometry comes from the walk-forest FIXTURE path
/// (`realm_regions_for` → `generate_walk_forest`), NOT the world the production `shard.rs` boot computes
/// (`generate_system_forest`); the scenario-tier re-base onto THE world is ledgered.
pub fn plant_seed_neighbourhood(
    topo: &mut Topology,
    node: NodeId,
    universe_seed: u64,
    hosted_realm: RealmId,
) {
    let regions = vd_physics::worldgen::realm_neighbourhood_for(universe_seed, hosted_realm);
    with_node(topo, node, |s| {
        set_roster(s, vd_sim::stub::RealmRegions::new(regions));
    });
}

/// task #149 — plant the seed-derived containment neighbourhood for the UNION of a CO-HOSTED held set
/// (`vd_physics::worldgen::realm_neighbourhood_for_held`) — the same UNION FOLD the production `shard.rs`
/// boot runs for a multi-realm shard, over the walk-forest FIXTURE geometry, not THE world (D-WORLD-5,
/// see `plant_seed_neighbourhood` above). A single-realm `plant_seed_neighbourhood` gives only its own realm +
/// ancestors + DIRECT children — so a shard co-hosting `{System 7, Planet 7, Area 7}` needs THIS to evaluate
/// Area 7 (a GRANDCHILD of System 7, absent from System 7's own neighbourhood).
pub fn plant_seed_neighbourhood_held(
    topo: &mut Topology,
    node: NodeId,
    universe_seed: u64,
    held: &BTreeSet<RealmId>,
) {
    let regions = vd_physics::worldgen::realm_neighbourhood_for_held(universe_seed, held);
    with_node(topo, node, |s| {
        set_roster(s, vd_sim::stub::RealmRegions::new(regions));
    });
}

/// Plant the seed-derived neighbourhood on `node` AND tell it which of its direct children ORBIT —
/// `RealmRegions::new(..).with_moving_children(..)`, the exact pair of production builders `shard.rs`
/// boots with.
///
/// The seed forest's own planets are STATIC (a hand-placed walk fixture), so without this no harness
/// scenario contains a realm that MOVES — and a static realm makes every frame conversion the identity,
/// which is precisely the case that proves nothing. A shard given a mover authors its live placement once
/// per tick on the realm lane, which is the only lane that can tell anyone where an orbiting body is.
/// Plant an EXPLICIT region forest (and mover roster) on `node` — the seed-free twin of
/// [`plant_seed_neighbourhood_with_movers`].
///
/// WHY A TEST NEEDS THIS. The seed forests are the two worlds this tree ships, and their PROPORTIONS are
/// what a whole class of fault depends on: an arrival error that lands comfortably inside the walk
/// world's ten-metre planet lands OUTSIDE the demand world's four-metre one, on the same code and the
/// same arithmetic. A gate that can only ask the question at one set of proportions cannot see that
/// class at all, which is exactly how a suite stays green while the game is unplayable.
pub fn plant_regions(
    topo: &mut Topology,
    node: NodeId,
    regions: Vec<vd_core::geometry::RealmRegion>,
    movers: std::collections::BTreeMap<RealmId, vd_physics::celestial::OrbitalElements>,
) {
    with_node(topo, node, |s| {
        set_roster(
            s,
            vd_sim::stub::RealmRegions::new(regions.clone())
                .with_moving_children(vd_physics::motion::kepler_motion_fns(movers.clone())),
        );
    });
}

pub fn plant_seed_neighbourhood_with_movers(
    topo: &mut Topology,
    node: NodeId,
    universe_seed: u64,
    hosted_realm: RealmId,
    movers: BTreeMap<RealmId, vd_physics::celestial::OrbitalElements>,
) {
    let mut regions = vd_physics::worldgen::realm_neighbourhood_for(universe_seed, hosted_realm);
    // (No realm of this forest has a range, so nobody can have one of them in range. A picture shows a realm that moves
    // only where its player has it in range (F8-17b, rules (o) and (q)). So each mover gets a range here, as each realm of
    // the game has one.)
    for moves in regions.iter_mut().filter(|r| movers.contains_key(&r.realm)) {
        let bound_m = moves.shape.finite_extent();
        let range = vd_core::geometry::AoiConfig::for_velocity_safe(
            bound_m,
            2.0,
            3.0,
            100.0,
            rigs::TICK_S,
            20,
            0.0,
        );
        moves.aoi = range.expect("a live interest band");
    }
    with_node(topo, node, |s| {
        set_roster(
            s,
            vd_sim::stub::RealmRegions::new(regions)
                .with_moving_children(vd_physics::motion::kepler_motion_fns(movers.clone())),
        );
    });
}

/// Put the dot whose `entity == subject` on shard `node` at `off` in `frame`, stamped at that shard's OWN
/// current universe tick — the whole pose, not one field of it.
///
/// The tick matters as much as the number here. The gateway composes each row at THAT ROW'S own instant,
/// so an occupant carrying a stale tick is legitimately drawn against where its realm was at that stale
/// instant. A gate about two feeds agreeing therefore has to state the instant it is asking about, or it
/// is measuring the carry rather than the composition. Returns whether the dot was found.
pub fn set_shard_subject_pose_now(
    topo: &mut Topology,
    node: NodeId,
    subject: EntityId,
    frame: FrameRef,
    off: vd_core::glam::DVec3,
) -> bool {
    with_node(topo, node, |s| {
        let at = s
            .world_mut()
            .resource::<vd_sim::runtime::ClockSample>()
            .universe_tick;
        let dots = s.world_mut().resource_mut::<vd_sim::stub::Dots>();
        for dot in dots.into_inner().0.values_mut() {
            if dot.entity == subject {
                dot.pose = StampedPose::at_rest(frame, off, at);
                return true;
            }
        }
        false
    })
}

/// [`set_shard_subject_pose_now`] with the OFFSET COMPUTED FROM THE STAMPED TICK: `off_at` receives
/// the shard's current universe tick and returns the frame-local offset to script at that instant —
/// the fixture for an occupant that must ride a MOVING target (the crossing-render gate scripts the
/// rider at the area's live orbital placement, computed from the same elements the shard authors
/// with, at the same tick the pose is stamped at). Returns whether the dot was found.
pub fn set_shard_subject_pose_now_with(
    topo: &mut Topology,
    node: NodeId,
    subject: EntityId,
    frame: FrameRef,
    off_at: impl Fn(vd_core::UniverseTick) -> vd_core::glam::DVec3,
) -> bool {
    with_node(topo, node, |s| {
        let at = s
            .world_mut()
            .resource::<vd_sim::runtime::ClockSample>()
            .universe_tick;
        let dots = s.world_mut().resource_mut::<vd_sim::stub::Dots>();
        for dot in dots.into_inner().0.values_mut() {
            if dot.entity == subject {
                dot.pose = StampedPose::at_rest(frame, off_at(at), at);
                return true;
            }
        }
        false
    })
}

/// C-6c — set the dot whose `entity == subject` on shard `node` to frame-local `off` (find it in `Dots`).
/// Returns true if found + set. The adopted/owned dot's manual write survives into
/// `evaluate_realm_boundaries` the same tick (schedule order: process_inbound → evaluate_realm_boundaries),
/// so the seed-forest detector re-homes it based on its scripted position — the round-trip's waypoint driver.
pub fn set_shard_subject_offset(
    topo: &mut Topology,
    node: NodeId,
    subject: EntityId,
    off: vd_core::glam::DVec3,
) -> bool {
    with_node(topo, node, |s| {
        let dots = s.world_mut().resource_mut::<vd_sim::stub::Dots>();
        for dot in dots.into_inner().0.values_mut() {
            if dot.entity == subject {
                // ★ IN THE DOT'S OWN FRAME'S STEP (slice S9), not always millimetres. A pose is
                // counted in the unit of the realm it is standing in, and a galaxy counts in two
                // metres. Writing 100 m as millimetre cells and letting the galaxy read them as its
                // own put the subject 2048× further out than the fixture asked for — far outside the
                // realm, so the hop under test never fired.
                dot.pose.pos = vd_core::pose::LatticePos::from_metres(off, dot.pose.frame.tier());
                return true;
            }
        }
        false
    })
}

/// Stamp the dot whose `entity == subject` on shard `node` with `frame`, leaving its position untouched —
/// the mis-routing driver. A pose carrying a frame the RECEIVER was never told the position of is exactly
/// what a sibling hand-off looks like on the wire, and it used to land silently: the number stayed put and
/// only the label changed. Returns whether the dot was found. Test-only, like its offset twin.
pub fn set_shard_subject_frame(
    topo: &mut Topology,
    node: NodeId,
    subject: EntityId,
    frame: FrameRef,
) -> bool {
    with_node(topo, node, |s| {
        let dots = s.world_mut().resource_mut::<vd_sim::stub::Dots>();
        for dot in dots.into_inner().0.values_mut() {
            if dot.entity == subject {
                dot.pose.frame = frame;
                return true;
            }
        }
        false
    })
}

/// ★ A SHARD'S COUNTERS (PH33's reading of a forward re-home in the real flow; not a gate): the whole
/// [`vd_sim::stub::StubStats`] of shard `node`.
///
/// **Example.** After the crash matrix kills the destination, the reading shows which re-home arm the live
/// source ran (`re_home_flipped` or `re_home_adopted`) and the gap its arrival carried.
#[must_use]
pub fn shard_stats(topo: &mut Topology, node: NodeId) -> vd_sim::stub::StubStats {
    with_node(topo, node, |s| {
        s.world_mut().resource::<vd_sim::stub::StubStats>().clone()
    })
}

/// ★ WHETHER SHARD `node` HOLDS THE SUBJECT WITH ITS OWN STATE (PH33's reading; not a gate): `None` when the shard
/// holds no dot for the subject, else whether that dot holds the thing's state (a player's records).
#[must_use]
pub fn shard_subject_has_state(
    topo: &mut Topology,
    node: NodeId,
    subject: EntityId,
) -> Option<bool> {
    with_node(topo, node, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .find(|d| d.entity == subject)
            .map(|d| d.walker.is_some())
    })
}

/// State, on the SOURCE shard, the pre-conversion a real source would have computed — the one thing a
/// HAND-FED transfer cannot do for itself.
///
/// The clusters that drive a transfer through [`trigger_transfer`] plant NO region forest: their subject
/// is the saga, the cut and the directory, not the geometry. So the source shard has never been told where
/// `System(8)` sits and ships the occupant's pose in its OWN frame — and a receiver may only accept a pose
/// measured in its own frame or in one of its direct children's. This stamps the subject's pose in the
/// destination's frame, which is exactly what a source that DID author the destination's placement would
/// have shipped. The POSITION is untouched: every realm in these fixtures rests on the origin, so this
/// moves no number and changes no byte of what the gates measure.
///
/// It used to be unnecessary because the saga RELABELLED the pose in flight — stamping the destination's
/// frame onto a position measured somewhere else, which made every hand-off look well-formed and is the
/// defect the frame-conversion arc removes.
pub fn stamp_subject_pose_in_dest_frame(topo: &mut Topology, entity: EntityId) {
    assert!(
        set_shard_subject_frame(topo, SHARD, entity, dest_stub_config().frame),
        "the hand-fed subject's pose is stamped in the destination's frame before the transfer",
    );
}

/// task #149 — the AUTHORITATIVE pose FRAME of the dot whose `entity == subject` on shard `node`, or `None`
/// if that shard holds no such dot. The frame flips to the dest realm's canonical frame once a re-home's
/// dest adopt runs `place_arriving_pose` — on a co-hosted (source==dest) re-home that adopt is THIS node's
/// own promote, so the frame advances to the child realm (Planet/Area) here. The source==dest e2e reads
/// this to prove the crossed pose ends in the `AreaLocal` frame (the "Area label never flips" fix).
#[must_use]
pub fn shard_subject_frame(
    topo: &mut Topology,
    node: NodeId,
    subject: EntityId,
) -> Option<FrameRef> {
    with_node(topo, node, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .find(|d| d.entity == subject)
            .map(|d| d.pose.frame)
    })
}

/// C-6c — the node the directory records as `head(Entity(subject))`'s authority (arm-agnostic `.node()`),
/// or `None` if the subject is not (yet) recorded. This is `head(Realm(subject))` in the containment sense:
/// the shard that OWNS the dot's authority — it flips through System 7 → Galaxy → System 8 → Galaxy →
/// System 7 as the dot re-homes. Read straight off the orchestrator's ONE directory.
#[must_use]
pub fn entity_head_node(topo: &mut Topology, subject: EntityId) -> Option<NodeId> {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<DirectoryRes>()
            .0
            .head(DirectoryKey::Entity(subject))
            .map(|r| r.authority.node())
    })
}

/// Slice 3g (C-3 CONTAINMENT) — the crossing-e2e convenience: plant a 3-level forest on the SOURCE
/// (root ⊃ own(`System(7)`) ⊃ dest(`System(8)`)), all origin-coincident at the dot's SPAWN offset
/// (`DVec3::ZERO` in the source frame — where login places the avatar, stub.rs `login`). The dot is a
/// MEMBER of the DEST region from spawn, so its deepest container is the DEST realm — `should_rehome`
/// fires a re-home to `System(8)` (the containment twin of the old `should_commit` Inward path). The OWN
/// region (`System(7)`) is the realm the shard owns the subject in, so a dot inside ONLY it would NOT
/// re-home; the deeper dest region is what triggers the crossing.
///
/// **M2 (load-bearing):** the dest region's `realm` MUST byte-equal the realm the DEST shard actually holds
/// ([`dest_stub_config`]`.realm`) so the orchestrator's `handle_crossing_request` resolves the dest head and
/// starts the saga; a mismatch silently counts `crossing_unresolved` (a vacuous green). The dest shell (r =
/// 1000 m) dwarfs the ~0.1 m/tick walk, so the dot stays a member for the whole run.
pub fn plant_one_crossing_shell(topo: &mut Topology) {
    let root = crossing_region(CROSSING_ROOT_REALM, None, 1.0e9);
    let own = crossing_region(stub_config().realm, Some(CROSSING_ROOT_REALM), 100_000.0);
    // M2: the dest region's realm byte-equals the realm the DEST shard holds, so the dest head resolves.
    let dest = crossing_region(dest_stub_config().realm, Some(stub_config().realm), 1000.0);
    plant_crossing_boundaries(topo, vec![root, own, dest]);
}

/// C-3 CONTAINMENT — DISARM the SOURCE shard's containment trigger by emptying its `RealmRegions`. Under
/// containment a re-home is POSITION-driven, so an abort resets the source's cooldown and the still-in-region
/// dot re-fires the SAME re-home next tick (the intended behaviour: the entity did not move). An abort test
/// that wants to observe EXACTLY ONE crossing (the one that aborts) calls this once the crossing has started,
/// so the source stops re-homing — leaving the abort as the terminal event under test.
pub fn clear_crossing_boundaries(topo: &mut Topology) {
    with_node(topo, SHARD, |s| {
        *s.world_mut().resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::default();
    });
}

/// Slice 3g — seed an OWNED `Held{outbound: None}` Debris transient on the SOURCE ([`SHARD`]), positioned
/// INSIDE the planted crossing band (at `pos`, in the source frame), so the geometric dwell fires its
/// Transient fan-out (`TransientCrossingRequest`) — the HR2 second-class autonomous crossing (no
/// test-seeded `Crossing` status, no hand-fed batch). `anchor` is the source's realm-lease fence (via
/// [`realm_fence`]). The dot is at rest (`vel = 0`), so its `prev_offset == pos` (a degenerate first
/// segment) and it stays a member of the shell centered at spawn.
pub fn seed_held_transient(
    topo: &mut Topology,
    entity: EntityId,
    anchor: Fence,
    pos: vd_core::glam::DVec3,
) {
    with_node(topo, SHARD, |s| {
        let pose =
            vd_core::pose::StampedPose::at_rest(stub_config().frame, pos, TRANSIENT_SEED_TICK0);
        s.world_mut()
            .resource_mut::<vd_sim::stub::OwnedTransients>()
            .0
            .insert(
                entity,
                vd_sim::stub::Transient {
                    pose,
                    anchor_fence: anchor,
                    status: vd_sim::stub::TransientStatus::Held { outbound: None },
                    prev_at: pose.universe_tick,
                    prev_offset: pose.pos,
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
    });
}

/// C-6c — seed an OWNED `Held` transient (a Debris) on ANY shard `node` at frame-local `pos` (the generic
/// twin of [`seed_held_transient`], which is SHARD-only). `anchor` is that shard's realm-lease fence. A
/// transient re-homes via the batched `TransientGo` path (HR2 second class) with NO client cut-marker, so
/// it self-drives across shards — the round-trip subject whose OWNERSHIP (which shard holds it) flips
/// through the containment chain without the gateway session-migration a durable dot's directory head needs.
pub fn seed_held_transient_on(
    topo: &mut Topology,
    node: NodeId,
    frame: FrameRef,
    entity: EntityId,
    anchor: Fence,
    pos: vd_core::glam::DVec3,
) {
    with_node(topo, node, |s| {
        let pose = vd_core::pose::StampedPose::at_rest(frame, pos, TRANSIENT_SEED_TICK0);
        s.world_mut()
            .resource_mut::<vd_sim::stub::OwnedTransients>()
            .0
            .insert(
                entity,
                vd_sim::stub::Transient {
                    pose,
                    anchor_fence: anchor,
                    status: vd_sim::stub::TransientStatus::Held { outbound: None },
                    // ★ THE SEEDED FRAME'S OWN STEP (slice S9), matching the pose beside it: a
                    // prior counted in a different unit than the position it is compared against is
                    // a swept-membership test over a segment that never happened.
                    prev_at: vd_core::UniverseTick(0),
                    prev_offset: vd_core::pose::LatticePos::from_metres(pos, frame.tier()),
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
    });
}

/// C-6c — set a HELD transient's frame-local offset on shard `node` (find it in `OwnedTransients`). Returns
/// true if found + set. The manual write survives into `evaluate_realm_boundaries` the same tick, so the
/// seed-forest detector re-homes the transient based on its scripted waypoint position.
pub fn set_transient_offset_on(
    topo: &mut Topology,
    node: NodeId,
    entity: EntityId,
    off: vd_core::glam::DVec3,
) -> bool {
    with_node(topo, node, |s| {
        let mut owned = s
            .world_mut()
            .resource_mut::<vd_sim::stub::OwnedTransients>();
        if let Some(mut t) = owned.0.remove(&entity) {
            // ★ IN THE TRANSIENT'S OWN FRAME'S STEP (slice S9) — see `set_shard_subject_offset`.
            t.pose.pos = vd_core::pose::LatticePos::from_metres(off, t.pose.frame.tier());
            owned.0.insert(entity, t);
            true
        } else {
            false
        }
    })
}

/// C-6c — remove the transient `entity` from shard `node`'s `OwnedTransients` (a no-op if absent). Used by
/// the round-trip driver to drop a completed leg's fresh subject so the next leg's holder read is clean.
pub fn remove_transient_on(topo: &mut Topology, node: NodeId, entity: EntityId) {
    with_node(topo, node, |s| {
        s.world_mut()
            .resource_mut::<vd_sim::stub::OwnedTransients>()
            .0
            .remove(&entity);
    });
}

/// C-6c — which of `nodes` currently HOLDS the transient `entity` authoritatively (the `is_held()` subset of
/// its `owned_transients`), or `None` if no shard holds it. This is the transient's OWNERSHIP head (the HR2
/// analog of `head(Realm(subject))` — a transient has no directory row by design). It flips through
/// System 7 → Galaxy → System 8 → Galaxy → System 7 as the transient re-homes.
#[must_use]
pub fn transient_holder(
    reports: &[(NodeId, InspectReport)],
    nodes: &[NodeId],
    entity: EntityId,
) -> Option<NodeId> {
    nodes.iter().copied().find(|n| {
        reports
            .iter()
            .find(|(id, _)| id == n)
            .is_some_and(|(_, r)| r.owned_transients.iter().any(|(e, _)| *e == entity))
    })
}

/// Total transients DROPPED as a LOSS (self-fence, no hand-off) across the source + dest shards
/// (D-7) — 0 on the happy path (a clean adopt-before-drop hand-off is NOT a loss).
#[must_use]
pub fn transient_dropped_total(topo: &mut Topology) -> u64 {
    [SHARD, DEST]
        .into_iter()
        .map(|n| {
            with_node(topo, n, |s| {
                s.world_mut()
                    .resource::<vd_sim::stub::StubStats>()
                    .transients_dropped
            })
        })
        .sum()
}

/// The SOURCE shard's count of `TransientBatch` envelopes EMITTED (D-7c G-TIER ack-cost dimension) —
/// one per batch, regardless of item count. The K-batch gate asserts this == K (round-trip cost is
/// O(batches), not O(items)).
#[must_use]
pub fn source_transients_emitted(topo: &mut Topology) -> u64 {
    with_node(topo, SHARD, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::StubStats>()
            .transients_emitted
    })
}

/// Read ONE `StubStats` counter off a shard node — for gate assertions that need a counter
/// `InspectReport` does not carry (e.g. the band-exit Despawn mechanism counters, the transient
/// adopt's convert-or-refuse counter).
pub fn shard_stat(
    topo: &mut Topology,
    node: NodeId,
    read: impl FnOnce(&vd_sim::stub::StubStats) -> u64,
) -> u64 {
    with_node(topo, node, |s| {
        read(s.world_mut().resource::<vd_sim::stub::StubStats>())
    })
}

/// Is the SOURCE-role hand-off HOLD for `entity` still OPEN on `node`? The slice-F emit gate reads
/// exactly this key (`emits` = `simulates() | (retained-ghost & Source-hold-open)`), so the band-exit
/// capstone asserts the leaver's self-emit stopped AT HOLD CLOSURE — long before band exit.
pub fn source_hold_open(topo: &mut Topology, node: NodeId, entity: EntityId) -> bool {
    with_node(topo, node, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::HandoffHolds>()
            .0
            .contains_key(&(entity, vd_sim::stub::HoldRole::Source))
    })
}

/// D-7c G-TIER: seed a BURST of `count` distinct Debris transients on the SOURCE shard ([`SHARD`]),
/// ALL carrying the SAME `batch` id (so `emit_transient_batch` aggregates them into ONE envelope +
/// ONE go-token — the burst-isolation claim). Entity seqs are `seq_base..seq_base+count` (give each
/// batch a DISTINCT `seq_base` so K batches do not collide on entity id). Returns the seeded entity
/// set (for the `held_at_dest` positive guard). Reuses [`seed_transient_crossing`] (DRY); rest poses.
pub fn seed_transient_burst(
    topo: &mut Topology,
    batch: TransferId,
    count: u32,
    seq_base: u64,
    anchor: Fence,
    dst_realm_fence: Fence,
) -> BTreeSet<EntityId> {
    let mut seeded = BTreeSet::new();
    for i in 0..count {
        let entity = EntityId::pack(
            EntityKind::Debris,
            SHARD.0 as u32,
            seq_base + u64::from(i),
            0,
        );
        seed_transient_crossing(
            topo,
            entity,
            batch,
            anchor,
            dst_realm_fence,
            vd_core::glam::DVec3::ZERO,
        );
        seeded.insert(entity);
    }
    seeded
}

/// How many of the `entities` the DEST shard holds AUTHORITATIVELY (D-7c G-TIER positive guard — the
/// drop-axis vacuity closer: proves all N burst items actually settled at the DEST, not silently
/// dropped). Reads `owned_transients` (the `is_held()` subset) at DEST.
#[must_use]
pub fn held_at_dest(reports: &[(NodeId, InspectReport)], entities: &BTreeSet<EntityId>) -> usize {
    reports
        .iter()
        .filter(|(n, _)| *n == DEST)
        .flat_map(|(_, r)| r.owned_transients.iter())
        .filter(|(e, _)| entities.contains(e))
        .count()
}

/// The DURABLE-relevant projection of one node's [`InspectReport`], filtered to the durable subject
/// (D-7c DURABLE-UNAFFECTED-BY-BURST). Projects ONLY fields a transient burst must NEVER perturb (the
/// subject's directory row + held authority/pose/pending/departing/ghost + its live saga); EXCLUDES
/// the legitimately-moving transient/wire fields (`owned_transients`, `held_transient_poses`,
/// `batch_goes`, `committed_goes`, `batch_go_writes`, `transient_loss`, `held_realms`, `trace_bytes`). `PartialEq` (NOT
/// `Eq` — `StampedPose` carries `f64`); a deterministic same-seed run yields bit-identical poses.
#[derive(Clone, Debug, PartialEq)]
pub struct DurableProjection {
    pub directory_subject: Option<OwnerRecord>,
    pub directory_session: Option<OwnerRecord>,
    pub held_subject: Vec<(EntityId, Fence)>,
    pub held_pose_subject: Vec<(EntityId, StampedPose)>,
    pub pending_subject: Vec<EntityId>,
    pub departing_subject: Vec<EntityId>,
    pub ghost_subject: bool,
    pub active_durable: Vec<ActiveTransfer>,
}

/// Project the durable subject's footprint from every node's report (D-7c). The differential gate
/// asserts this is byte-identical with vs without a concurrent transient burst — any diff is a burst
/// leak into the durable path = an HR1/HR2 violation. PRECONDITION: byte-identity holds only under the
/// ZERO `LinkPolicy` (`p2_cluster` installs no faults); a faulted variant would need invariant-equality
/// (same terminal directory record + applied-input multiset), not raw `assert_eq!` on this projection.
#[must_use]
pub fn durable_subset(
    reports: &[(NodeId, InspectReport)],
    subject: EntityId,
    session: SessionId,
) -> Vec<(NodeId, DurableProjection)> {
    reports
        .iter()
        .map(|(node, r)| {
            (
                *node,
                DurableProjection {
                    directory_subject: r
                        .directory
                        .iter()
                        .find_map(|(k, rec)| (*k == DirectoryKey::Entity(subject)).then_some(*rec)),
                    directory_session: r.directory.iter().find_map(|(k, rec)| {
                        (*k == DirectoryKey::Session(session)).then_some(*rec)
                    }),
                    held_subject: r
                        .held_entities
                        .iter()
                        .filter(|(e, _)| *e == subject)
                        .copied()
                        .collect(),
                    held_pose_subject: r
                        .held_poses
                        .iter()
                        .filter(|(e, _)| *e == subject)
                        .copied()
                        .collect(),
                    pending_subject: r
                        .pending_entities
                        .iter()
                        .filter(|e| **e == subject)
                        .copied()
                        .collect(),
                    departing_subject: r
                        .departing_entities
                        .iter()
                        .filter(|e| **e == subject)
                        .copied()
                        .collect(),
                    ghost_subject: r.ghost_dots.contains(&subject),
                    active_durable: r
                        .active_transfers
                        .iter()
                        .filter(|at| at.subject == DirectoryKey::Entity(subject))
                        .copied()
                        .collect(),
                },
            )
        })
        .collect()
}

/// The `Debug` state strings of every live saga on the orchestrator (the admin `views()`
/// surface) — the deterministic phase observable the cut-window choreography polls on.
#[must_use]
pub fn saga_states(topo: &mut Topology) -> Vec<String> {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<SagaRuntimeRes>()
            .views()
            .into_iter()
            .map(|v| v.state)
            .collect()
    })
}

/// Live saga count on the orchestrator.
#[must_use]
pub fn live_sagas(topo: &mut Topology) -> usize {
    with_orchestrator(topo, |orch| {
        orch.world_mut().resource::<SagaRuntimeRes>().live()
    })
}

/// ★ The orchestrator's live sagas, each as the admin snapshot shows it (its id, state and start tick): a reading for
/// a cell that ends with a saga still live (D-PHYS-1 (jjj)'s cure, the step 1 plan's §3.58).
#[must_use]
pub fn live_saga_views(topo: &mut Topology) -> Vec<vd_wire::admin::SagaView> {
    with_orchestrator(topo, |orch| {
        orch.world_mut().resource::<SagaRuntimeRes>().views()
    })
}

/// ★ (jjj)'s cells (ruling PH46): the orchestrator's answers to loose things' requests — the grants it sent and the
/// requests whose destination realm had no head. A cell's report reads them beside each shard's grant arms, so every
/// request is accounted for: answered, unresolved, or still on its way when the cell ends.
#[must_use]
pub fn transient_grants_on_orchestrator(topo: &mut Topology) -> (u64, u64) {
    with_orchestrator(topo, |orch| {
        let rt = orch.world_mut().resource::<SagaRuntimeRes>();
        (
            rt.transient_crossings_granted(),
            rt.transient_dest_unresolved(),
        )
    })
}

/// ★ F8-10 (the step 1 plan's §3.109): the refusals of a loose thing's batch that the orchestrator heard, as two
/// counts: the refusals that moved a live hand-over in `AwaitAdopt` to the keep at its source, and the refusals that
/// named no such hand-over of the refusing node (counted, no change). A reading of a cell's cost.
#[must_use]
pub fn transient_refusals_on_orchestrator(topo: &mut Topology) -> (u64, u64) {
    with_orchestrator(topo, |orch| {
        let rt = orch.world_mut().resource::<SagaRuntimeRes>();
        (rt.transient_refusals(), rt.transient_refusals_foreign())
    })
}

/// ★ G-RETIRED (the step 1 plan's §3.68 item 10): the requests of a durable crossing that the orchestrator refused: the
/// late ones (older than their subject's head), and a hull's requests from a sender that does not hold the hull.
#[must_use]
pub fn crossing_requests_refused(topo: &mut Topology) -> (u64, u64) {
    with_orchestrator(topo, |orch| {
        let rt = orch.world_mut().resource::<SagaRuntimeRes>();
        (rt.crossing_request_late(), rt.exterior_request_unattested())
    })
}

/// D-7d — the count of dead-SOURCE self-promote resolutions on the orchestrator (the SOURCE-kill cell's
/// anti-vacuity observable: `> 0` proves the resolution actually fired, not that the happy path ran).
#[must_use]
pub fn source_unreachable_resolutions(topo: &mut Topology) -> u64 {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<SagaRuntimeRes>()
            .source_unreachable_resolutions()
    })
}

/// D-7d — the count of dead-DEST abandon resolutions on the orchestrator (the DEST-kill cell's
/// anti-vacuity observable).
#[must_use]
pub fn dest_unreachable_resolutions(topo: &mut Topology) -> u64 {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<SagaRuntimeRes>()
            .dest_unreachable_resolutions()
    })
}

/// D-3 — total `NodeUnreachable` notices the orchestrator observed (the CSCALE-1 flap cell's anti-vacuity
/// observable: `> 0` proves the blip genuinely exercised the path the old code would have abandoned on).
#[must_use]
pub fn liveness_notices(topo: &mut Topology) -> u64 {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<SagaRuntimeRes>()
            .liveness_notices()
    })
}

/// D-7d — the total handover-attributable loss for `kind`, summed across every node's `transient_loss`
/// (the budget gate's population). Used by the DEST-kill cell to assert a NON-ZERO, within-budget loss.
#[must_use]
pub fn total_handover_loss(reports: &[(NodeId, InspectReport)], kind: EntityKind) -> u64 {
    reports
        .iter()
        .flat_map(|(_, r)| r.transient_loss.iter())
        .filter(|(k, _)| *k == kind)
        .map(|(_, n)| *n)
        .sum()
}

/// The gateway's count of client inputs BUFFERED for the transfer dest (the `seq > marker` cut
/// buffer fills) — so the conservation gate can assert the buffer/DRAIN path was actually
/// exercised, not merely that the dest applied SOMETHING post-marker (which a direct-forward
/// after the route swap also satisfies). Read via a gateway downcast (vd-harness does not depend
/// on connection-plane, so `GatewayStats` cannot ride `InspectReport`).
#[must_use]
pub fn gateway_buffered_count(topo: &mut Topology) -> u64 {
    with_node(topo, GATEWAY, |gw| {
        gw.world_mut()
            .resource::<GatewayStats>()
            .inputs_buffered_for_dest
    })
}

/// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 4, gate 6): the gateway's count of `Session` heads that named it for
/// a session that it does not hold, each released at once (part (c)). Read via a gateway downcast.
///
/// **Example.** The gateway's process starts again; the directory sends the head of a row of its earlier life, and the
/// count grows by one.
#[must_use]
pub fn gateway_sessions_released_unheld(topo: &mut Topology) -> u64 {
    with_node(topo, GATEWAY, |gw| {
        gw.world_mut()
            .resource::<GatewayStats>()
            .sessions_released_unheld
    })
}

/// ★ F7-6 (§3.101 item 4, gates 6 and 8): the orchestrator's count of lapsed `Session` rows whose head its reaper sent to
/// a holder that is not latched dead (part (b)).
///
/// **Example.** A row of a gateway's earlier life gets its head once, 7 s after its last renewal: the count grows by one.
#[must_use]
pub fn orchestrator_session_rows_probed(topo: &mut Topology) -> u64 {
    with_orchestrator(topo, |orch| {
        orch.world_mut()
            .resource::<SagaRuntimeRes>()
            .session_rows_probed()
    })
}

/// Build one scripted client with a freshly minted (real, Ed25519) login ticket.
#[must_use]
pub fn p1_client(
    fabric: &FaultFabric,
    id: NodeId,
    account: AccountId,
    script: impl FnMut(&DeliveredWorldView) -> Option<InputCmd> + Send + 'static,
) -> ScriptedClient {
    let ticket = tickets::mint_login(&AUTH_SIGNING_KEY, account, EpochId(1), id.0);
    ScriptedClient::new(fabric.register(id), GATEWAY, ticket, script)
}

/// A script that walks straight forward forever.
pub fn walk_forward() -> impl FnMut(&DeliveredWorldView) -> Option<InputCmd> + Send + 'static {
    |_view: &DeliveredWorldView| {
        Some(InputCmd {
            movement: [1.0, 0.0, 0.0],
            look: [0.0, 0.0],
        })
    }
}

// ====================================================================================================
// P3 Slice 1 — the crash/fault recovery matrix harness (the kill-9 thesis headline). ONE data-driven
// driver over a cell table (DRY, HR2-additive: parameterized on `DurabilityClass`); the dead-node-aware
// oracle (vd-harness) makes the deferred kill cells HONEST (a corpse never false-passes AUTHORITY-UNIQUE).
// SCOPE: crash+resurrect (fabric at-least-once recovers) + permanent kill (handled cell aborts to a live
// source; D-37 cells park/orphan honestly). Drop/partition + the seed-driven breadth chaos are P3 Slice 1b.
// ====================================================================================================

/// The crash-matrix client (distinct from the in-process capstone CLIENT 100, but same id is fine —
/// only one client per scenario).
pub const FAULT_CLIENT: NodeId = NodeId(100);

/// The fault a scenario injects at a chosen saga phase.
#[derive(Clone, Copy, Debug)]
pub enum Fault {
    /// Temporary crash (`CrashWhen` phase) then resurrect `after` ticks later — the fabric's
    /// at-least-once redelivers the unacked message on resurrection (the common-case recovery).
    CrashResurrect { after: u64 },
    /// Permanent death of the victim — sends toward it bounce `NodeUnreachable`; recovery depends on
    /// the cell (a pre-freeze dest-kill aborts to the live source; the rest park/orphan honestly, D-37).
    Kill,
}

/// One crash-matrix cell: crash/kill `victim` once the saga reaches `at_phase`, at the `crash_when`
/// sub-tick phase. `class` feeds `SagaCtx.class` (HR2 — Transient/Guided plug in additively, no
/// match-on-class in the driver).
#[derive(Clone, Copy, Debug)]
pub struct Scenario {
    pub class: DurabilityClass,
    pub victim: NodeId,
    pub at_phase: &'static str,
    pub crash_when: CrashWhen,
    pub fault: Fault,
    /// D-37 Slice 3b: this cell expects the STANDING reaper-driven re-home (CELL 3 — a pre-freeze SOURCE
    /// kill leaves a dead-owner orphan no live saga heals). When set, the scenario uses the REAPING cluster
    /// ([`p2_cluster_reaping`]: short lease + non-zero reaper interval) and runs the FULL quiesce window
    /// (the aborted saga tombstones BEFORE the reaper arms the re-home, so an early `live_sagas == 0` break
    /// would exit before the parked re-home saga is armed). Every other cell leaves this `false`.
    pub standing_rehome: bool,
}

/// The asserted end state of a scenario. Data-carrying (not 3 bare arms) so the deferred D-37 cells
/// name WHERE the orphan/park sits — proven HONEST (not false-green) by the dead-node-aware oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndState {
    /// The transfer COMMITTED + settled at `node` (the recovered happy path).
    SettledAt(NodeId),
    /// A clean abort returned the avatar to the live SOURCE, lock cleared, saga terminal. NOTE: NO
    /// permanent-kill cell reaches this (killing the source/gateway makes THEM dead → an orphan; the
    /// abort-to-a-LIVE-source path is a NON-kill abort — a spatial rejection or a transient-fault
    /// pre-freeze timeout that heals). Exercised in P3 Slice 1b (when the Drop/Partition faults land).
    AbortedToSource,
    /// D-37 (RED, owed D-3+D-6): the saga PARKED (re-driving toward a dead node), directory names the
    /// dead `authority_at`; the dead-aware oracle surfaces the orphan rather than false-passing a corpse.
    ParkedHalfOpen { authority_at: NodeId },
    /// D-37 (RED): the saga TOMBSTONED to a dead-owner orphan (directory names the dead `authority_at`,
    /// lock cleared, no live saga) — the dead-aware oracle surfaces it (the orphan is a HeldNowhere: a
    /// dead owner holds nothing, so the fence value is moot here).
    DeadOwnerOrphan { authority_at: NodeId },
    /// D-37 entity-recovery slices (0/2, INTERMEDIATE): the ENTITY self-promoted / re-homed to the LIVE
    /// owner `entity_at` (it is no longer an orphan), but the dead SOURCE shard's REALM is STILL orphaned
    /// — the STANDING realm re-home is owed at Slice 3/4. GREEN entity, honest-RED realm; Slice 4 flips
    /// the cell to [`EndState::SettledAt`].
    EntityRecoveredRealmOrphaned { entity_at: NodeId },
    /// D-7d TRANSIENT analogue of [`EndState::SettledAt`]: the batch committed + settled at `node`'s
    /// HELD set (a transient has NO directory row), proven by the dead-aware held-set + a fired
    /// SOURCE-unreachable self-promote resolution; ZERO loss. (Dead source mid-handoff → the go-token
    /// authorizes the dest self-promote.)
    BatchCommittedAt { node: NodeId },
    /// D-7d accounted-loss outcome: the batch was DROPPED (the dead-DEST abandon) — held at NO live
    /// shard, lost WITHIN the `kind`'s `LossBudget` AND non-zero (anti-vacuity), via a fired
    /// DEST-unreachable resolution. (Dead dest mid-handoff → drop-within-budget, the transient answer.)
    BatchDroppedWithinBudget { kind: EntityKind },
}

fn fault_report(reports: &[(NodeId, InspectReport)], id: NodeId) -> &InspectReport {
    &reports
        .iter()
        .find(|(n, _)| *n == id)
        .expect("node present")
        .1
}

/// Step at most `max` ticks until `cond` holds; panic if never (bounded, deterministic).
fn fault_step_until(topo: &mut Topology, max: u64, mut cond: impl FnMut(&mut Topology) -> bool) {
    for _ in 0..max {
        topo.step();
        if cond(topo) {
            return;
        }
    }
    panic!("crash-matrix condition not reached within {max} ticks");
}

/// The orchestrator's directory record for the subject entity (the authority-of-record).
#[must_use]
fn fault_entity_record(reports: &[(NodeId, InspectReport)], entity: EntityId) -> OwnerRecord {
    fault_report(reports, ORCH)
        .directory
        .iter()
        .find_map(|(k, r)| (*k == DirectoryKey::Entity(entity)).then_some(*r))
        .expect("the subject entity is recorded in the directory")
}

/// Drive ONE crash-matrix scenario over the real fabric: warm up + trigger the transfer, drive to
/// `sc.at_phase` (asserting the saga is genuinely there — anti-vacuity), inject the fault, then
/// quiesce (settle, or cap for a parked cell). Returns the topology, the transferred entity, and the
/// dead-node set for the dead-aware oracle.
#[must_use]
pub fn run_fault_scenario(seed: u64, sc: Scenario) -> (Topology, EntityId, BTreeSet<NodeId>) {
    let fabric = FaultFabric::new(seed, 2);
    // D-37 Slice 3b: the standing-re-home cell needs the REAPING cluster (short lease + reaper) so the
    // orphan is detected + re-homed post-kill; every other cell uses the inert-reaper default.
    let mut topo = if sc.standing_rehome {
        p2_cluster_reaping(&fabric, 8)
    } else {
        p2_cluster(&fabric, 8)
    };
    topo.add_node(Box::new(p1_client(
        &fabric,
        FAULT_CLIENT,
        AccountId(1000),
        walk_forward(),
    )));
    // WARMUP: the player logs in + walks; the SOURCE grants its avatar and the DEST wins its realm.
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        !fault_report(&r, SHARD).held_entities.is_empty()
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let (session, entity, fence) = read_subject(&mut topo);
    // The pose is stamped for whoever will actually RECEIVE it. On every cell but one that is the
    // destination, so the fixture states the pre-conversion a real source would compute. The exception is
    // a PERMANENTLY KILLED destination: the subject never reaches it, and the orchestrator forward
    // re-homes it back to the live SOURCE — whose own frame the pose is already in, so stamping it for
    // the corpse would make the survivor refuse the entity it is meant to recover.
    let dest_is_dead_for_good = sc.victim == DEST && matches!(sc.fault, Fault::Kill);
    if !dest_is_dead_for_good {
        stamp_subject_pose_in_dest_frame(&mut topo, entity);
    }
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: TransferId(1),
            session,
            subject: DirectoryKey::Entity(entity),
            expected_fence: fence,
            source: SHARD,
            dest: DEST,
            class: sc.class,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    // Drive to the target saga phase (the client auto-stamps the CUT_MARKER on RequestCut; the saga
    // progresses on its acks — no marker pause/resume needed for the crash matrix).
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t).iter().any(|s| s.starts_with(sc.at_phase))
    });
    // ANTI-VACUITY: the saga is GENUINELY in the target phase on the fire tick (not advanced past it).
    assert!(
        saga_states(&mut topo)
            .iter()
            .any(|s| s.starts_with(sc.at_phase)),
        "the saga is in phase {} when the fault fires (anti-vacuity)",
        sc.at_phase,
    );
    match sc.fault {
        Fault::CrashResurrect { after } => {
            let fire = topo.tick().0 + 1;
            topo.schedule_crash(sc.victim, TickId(fire), sc.crash_when);
            topo.schedule_resurrect(sc.victim, TickId(fire + after));
        }
        Fault::Kill => fabric.kill(sc.victim),
    }
    // QUIESCE: settle to terminal, or cap (a D-37 parked cell never quiesces — the assert handles it).
    // D-37 Slice 3b: a standing-re-home cell must NOT break at the FIRST `live_sagas == 0` — the aborted
    // saga tombstones (live 0) BEFORE the reaper detects the lapsed orphan + arms the re-home (live 1 again,
    // parked) a few sweeps later. Run the FULL window so the parked re-home saga is armed by the end.
    for _ in 0..120 {
        topo.step();
        if !sc.standing_rehome && live_sagas(&mut topo) == 0 {
            break;
        }
    }
    let dead = topo.dead_nodes();
    (topo, entity, dead)
}

/// Assert the scenario reached its expected [`EndState`], using the dead-node-aware oracle so a killed
/// participant's corpse can neither false-pass uniqueness nor false-RED a legitimate park.
pub fn assert_end_state(
    topo: &mut Topology,
    entity: EntityId,
    dead: &BTreeSet<NodeId>,
    expected: EndState,
) {
    // The orphan that the dead-aware oracle MUST surface for a directory record naming a dead node:
    // the entity half returns HeldNowhere (the recorded owner holds nothing live) before the realm half.
    let orphan = |authority_at: NodeId| AuthorityViolation::HeldNowhere {
        entity,
        recorded: format!("{:?}", AuthorityRef::Shard(authority_at)),
    };
    match expected {
        EndState::SettledAt(node) => {
            // Post-recovery the LIVE view (a resurrect cell has no dead nodes, so inspect_live ==
            // inspect_all here) must be consistent + settled, with the avatar held once at `node`.
            let reports = topo.inspect_live();
            verify_authority_unique_excluding(&reports, dead)
                .expect("AUTHORITY-UNIQUE holds after recovery");
            verify_authority_settled(&reports).expect("settled after recovery");
            assert_eq!(
                live_sagas(topo),
                0,
                "the saga reached terminal (recovered to Done)"
            );
            assert!(
                fault_report(&reports, node)
                    .held_entities
                    .iter()
                    .any(|(e, _)| *e == entity),
                "the entity settled at {node} after recovery",
            );
        }
        EndState::AbortedToSource => {
            let reports = topo.inspect_all();
            let rec = fault_entity_record(&reports, entity);
            assert_eq!(
                rec.authority,
                AuthorityRef::Shard(SHARD),
                "aborted back to the source"
            );
            assert_eq!(rec.in_transfer, None, "the directory lock cleared on abort");
            assert_eq!(live_sagas(topo), 0, "the abort reached terminal");
            assert!(
                fault_report(&reports, SHARD)
                    .held_entities
                    .iter()
                    .any(|(e, _)| *e == entity),
                "the source still owns the avatar (never demoted)",
            );
            // FENCE-9 (the abort-path fence-neutrality fix): the surviving source's HELD fence equals the
            // directory's RECORDED fence — `abort_clear` did NOT bump (an abort is no ownership change), so
            // there is no owner-vs-directory split that would strand the source / wedge a logout LeaseRevoke.
            verify_authority_unique_excluding(&reports, dead)
                .expect("AUTHORITY-UNIQUE holds after the abort (no fence divergence — FENCE-9)");
            // SETTLED (parity with the SettledAt arm): the abort left NO lingering pending/departing/ghost
            // set — the AbortTransfer compensator tore the dest ghost down. Catches a leaked teardown that
            // the uniqueness check (which excludes Ghosts) would miss — load-bearing for a future
            // signal-grant / compound abort that is likelier to leak.
            verify_authority_settled(&reports)
                .expect("settled after the abort (no leaked dest ghost)");
        }
        EndState::ParkedHalfOpen { authority_at } => {
            let reports = topo.inspect_all();
            assert!(
                live_sagas(topo) >= 1,
                "the saga is PARKED (no recovery without D-37)"
            );
            let rec = fault_entity_record(&reports, entity);
            assert_eq!(
                rec.authority,
                AuthorityRef::Shard(authority_at),
                "the directory names the dead node {authority_at}",
            );
            // The dead-aware oracle surfaces the EXACT orphan (HeldNowhere at the dead node) — pinned
            // to the variant, not a loose is_err (HR5): a real split-brain would be WrongHolderCount.
            assert_eq!(
                verify_authority_unique_excluding(&reports, dead),
                Err(orphan(authority_at)),
                "the dead-aware oracle surfaces the orphan (NOT a false-passing corpse)",
            );
        }
        EndState::DeadOwnerOrphan { authority_at } => {
            let reports = topo.inspect_all();
            assert_eq!(
                live_sagas(topo),
                0,
                "the saga tombstoned (gateway-acked abort)"
            );
            let rec = fault_entity_record(&reports, entity);
            assert_eq!(
                rec.authority,
                AuthorityRef::Shard(authority_at),
                "the directory names the dead owner {authority_at}",
            );
            assert_eq!(rec.in_transfer, None, "the lock cleared (abort_clear)");
            assert_eq!(
                verify_authority_unique_excluding(&reports, dead),
                Err(orphan(authority_at)),
                "the dead-aware oracle surfaces the exact dead-owner orphan",
            );
        }
        EndState::EntityRecoveredRealmOrphaned { entity_at } => {
            // D-37 entity-recovery slices (0/2): the ENTITY self-promoted/re-homed to the LIVE `entity_at`
            // (no longer an orphan), but the dead SOURCE shard's REALM is still orphaned — the STANDING
            // realm re-home is owed at Slice 3/4. The dead-aware oracle honestly surfaces ONLY the realm
            // orphan now (the entity check PASSES), proving the entity recovery without false-passing the
            // realm gap. (vd-tests is the integration tier, not coverage-gated, so `matches!` is fine.)
            let reports = topo.inspect_all();
            let rec = fault_entity_record(&reports, entity);
            assert_eq!(
                rec.authority,
                AuthorityRef::Shard(entity_at),
                "the entity recovered to the live owner {entity_at}",
            );
            assert!(
                matches!(
                    verify_authority_unique_excluding(&reports, dead),
                    Err(AuthorityViolation::RealmHeldNowhere { .. })
                ),
                "the entity is no longer the orphan; the ONLY remaining orphan is the dead SOURCE shard's \
                 REALM (the standing realm re-home is owed at Slice 3/4): {:?}",
                verify_authority_unique_excluding(&reports, dead),
            );
        }
        // The TRANSIENT end states are held-set / loss-budget shaped (no directory row) — asserted by
        // [`assert_transient_end_state`], never this directory-shaped durable asserter.
        EndState::BatchCommittedAt { .. } | EndState::BatchDroppedWithinBudget { .. } => {
            panic!(
                "transient end states are asserted by assert_transient_end_state, not assert_end_state"
            )
        }
    }
}

/// ★ F8-16c: the state in which a loose hand-over waits for its source's word that the old copy is over (a prefix of the
/// saga's `Debug`).
pub const AT_AWAIT_COMPLETE: &str = "BatchHandoff { phase: AwaitComplete";

/// Drive ONE crash-matrix scenario for a TRANSIENT batch (D-7d) — the held-set/loss-budget sibling of
/// [`run_fault_scenario`] (which is directory-shaped to the bone; a transient writes ZERO directory rows,
/// so forcing both through one driver would need a forbidden match-on-class). REUSES the shared spine
/// (cluster, realm-lease warmup, `seed_transient_crossing`, a Transient `trigger_transfer`, the
/// `Fault`/`CrashWhen` enums, `schedule_crash`/`kill`/`dead_nodes`) verbatim; only the transient-shaped
/// 40% differs (warmup waits for BOTH realm leases; drive-to-phase matches the `BatchHandoff` string;
/// per-tick conservation is dead-aware; quiesce on `live_sagas == 0`). Returns the topo + the debris
/// entity + the dead-node set for [`assert_transient_end_state`].
#[must_use]
pub fn run_transient_fault_scenario(
    seed: u64,
    sc: Scenario,
) -> (Topology, EntityId, BTreeSet<NodeId>) {
    let fabric = FaultFabric::new(seed, 2);
    let mut topo = p2_cluster(&fabric, 8);
    // WARMUP: BOTH shards win their realm leases (the source to cross from, the dest to adopt into).
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        fault_report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == RealmId::System(7))
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let src_fence = realm_fence(&mut topo, RealmId::System(7));
    let dst_fence = realm_fence(&mut topo, RealmId::System(8));
    // Seed a 1-item Debris crossing SHARD→DEST and trigger the matching Transient batch saga.
    let debris = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let batch = TransferId(1);
    seed_transient_crossing(
        &mut topo,
        debris,
        batch,
        src_fence,
        dst_fence,
        vd_core::glam::DVec3::ZERO,
    );
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: batch,
            session: SessionId(0),
            subject: DirectoryKey::Realm(RealmId::System(8)),
            expected_fence: dst_fence,
            source: SHARD,
            dest: DEST,
            class: sc.class,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    // Drive to the target `BatchHandoff` phase (the saga progresses on the choreography acks).
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t).iter().any(|s| s.starts_with(sc.at_phase))
    });
    assert!(
        saga_states(&mut topo)
            .iter()
            .any(|s| s.starts_with(sc.at_phase)),
        "the saga is in phase {} when the fault fires (anti-vacuity)",
        sc.at_phase,
    );
    match sc.fault {
        Fault::CrashResurrect { after } => {
            let fire = topo.tick().0 + 1;
            topo.schedule_crash(sc.victim, TickId(fire), sc.crash_when);
            topo.schedule_resurrect(sc.victim, TickId(fire + after));
        }
        Fault::Kill => fabric.kill(sc.victim),
    }
    // PHASE 1 — drive to SAGA quiescence: the dead-resolution fires ~2 redrive windows after the kill
    // (the first Timeout re-emit bounces `NodeUnreachable` → marks the node dead; the next due injects
    // the resolution), tombstoning the saga. Dead-aware per-tick TRANSIENT-CONSERVATION holds EVERY tick
    // (a killed participant's corpse is excluded, so a stale Held claim is never a phantom holder).
    // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): a hand-over whose source died for good stays open behind the
    // promote alone. Nobody says here that the source's process ended, and a computer behind a broken cable reads the same.
    let source_died = matches!(sc.fault, Fault::Kill) & (sc.victim == SHARD);
    let mut settled = false;
    for i in 0..160 {
        topo.step();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, TickId(i))
            .expect("no transient COUNTED-held by two LIVE shards at any tick under the crash");
        let open = saga_states(&mut topo);
        let waits = open.iter().all(|s| s.starts_with(AT_AWAIT_COMPLETE));
        if open.is_empty() | (source_died & waits) {
            settled = true;
            break;
        }
    }
    assert!(
        settled,
        "the transient crash scenario did not reach saga quiescence"
    );
    // PHASE 2 — let the RESOLUTION'S EGRESS settle: the saga tombstones the SAME tick it emits the
    // self-promote (→ the dest flips `Arriving→Held`) / abandon (→ the source drops + buckets the loss),
    // so the SURVIVOR processes it only AFTER quiescence. Conservation still holds each settle tick.
    for i in 0..24 {
        topo.step();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, TickId(i)).expect(
            "no transient COUNTED-held by two LIVE shards while the resolution egress settles",
        );
    }
    let dead = topo.dead_nodes();
    (topo, debris, dead)
}

/// Assert a TRANSIENT crash scenario reached its expected [`EndState`] (D-7d), held-set / loss-budget
/// shaped (a transient has no directory row). The dead-aware `TRANSIENT-AUTHORITY-HELD` holds in EVERY
/// outcome (no double-hold; corpses excluded). `BatchCommittedAt` = the debris held SINGLY at the live
/// survivor + a fired source-unreachable resolution + zero loss; `BatchDroppedWithinBudget` = held at NO
/// live shard + a within-budget NON-ZERO loss + a fired dest-unreachable resolution.
pub fn assert_transient_end_state(
    topo: &mut Topology,
    debris: EntityId,
    dead: &BTreeSet<NodeId>,
    expected: EndState,
) {
    let reports = topo.inspect_all();
    verify_transient_authority_held_excluding(&reports, dead)
        .expect("TRANSIENT-AUTHORITY-HELD (dead-aware) holds after the crash settles");
    let live_holders: Vec<NodeId> = reports
        .iter()
        .filter(|(n, _)| !dead.contains(n))
        .filter(|(_, r)| r.owned_transients.iter().any(|(e, _)| *e == debris))
        .map(|(n, _)| *n)
        .collect();
    match expected {
        EndState::BatchCommittedAt { node } => {
            // OUTCOME-only (reusable by BOTH the SOURCE-kill cell AND the crash-resurrect control, which
            // reaches the same outcome WITHOUT a resolution): the debris settled SINGLY at the live
            // survivor, zero loss. Each cell adds its mechanism check (resolution fired vs NOT fired).
            assert_eq!(
                live_holders,
                vec![node],
                "the debris settled at the live survivor, held by exactly one shard"
            );
            assert_eq!(
                transient_dropped_total(topo),
                0,
                "BatchCommittedAt is ZERO loss (the item was kept, not dropped)"
            );
        }
        EndState::BatchDroppedWithinBudget { kind } => {
            assert!(
                live_holders.is_empty(),
                "the abandoned debris is held at NO live shard: {live_holders:?}"
            );
            verify_transient_loss_budget(&reports, kind)
                .expect("the loss is within the kind's budget");
            assert!(
                total_handover_loss(&reports, kind) > 0,
                "anti-vacuity: a loss was actually counted (not a silent vanish)"
            );
            assert!(
                dest_unreachable_resolutions(topo) > 0,
                "the dead-dest abandon resolution actually fired (anti-vacuity)"
            );
        }
        _ => panic!("assert_transient_end_state handles only the transient end states"),
    }
}

/// D-3 CSCALE-1 e2e: a recoverable BLIP (flap) toward a HEALTHY dest during a transient `BatchHandoff`
/// must NOT abandon the batch — the cure. The orchestrator is tuned to `n_consecutive_unreachable = 3`
/// (the prod margin), so the flap's `NodeUnreachable{DEST}` notices (the orch→dest promote bouncing)
/// never reach the confirmation threshold; the dest is never confirmed dead, the flap heals, the promote
/// redelivers, and the batch lands at DEST with zero loss. RED before Slice 3 (one `NodeUnreachable` →
/// `dead_participants` → the cheap-redrive abandon → irreversible loss of a HEALTHY batch). Returns the
/// settled topology + the debris entity (no node is killed, so the dead set is empty at the assert).
#[must_use]
pub fn run_transient_dest_flap(seed: u64) -> (Topology, EntityId) {
    let fabric = FaultFabric::new(seed, 2);
    let mut topo = p2_cluster(&fabric, 8);
    // The CSCALE-1 margin: a short blip (< 3 consecutive notices) never confirms the dest dead.
    with_orchestrator(&mut topo, |o| {
        o.world_mut()
            .resource_mut::<SagaRuntimeRes>()
            .set_liveness_tuning(LivenessTuning {
                n_consecutive_unreachable: 3,
            });
    });
    // WARMUP: both shards win their realm leases (the source to cross from, the dest to adopt into).
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        fault_report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == RealmId::System(7))
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let src_fence = realm_fence(&mut topo, RealmId::System(7));
    let dst_fence = realm_fence(&mut topo, RealmId::System(8));
    let debris = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let batch = TransferId(1);
    seed_transient_crossing(
        &mut topo,
        debris,
        batch,
        src_fence,
        dst_fence,
        vd_core::glam::DVec3::ZERO,
    );
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: batch,
            session: SessionId(0),
            subject: DirectoryKey::Realm(RealmId::System(8)),
            expected_fence: dst_fence,
            source: SHARD,
            dest: DEST,
            class: DurabilityClass::Transient,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    // Drive to AwaitRelease (BEFORE AwaitPromote), so the orch→DEST promote — emitted on the AwaitPromote
    // transition — bounces during the flap window opened next.
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t)
            .iter()
            .any(|s| s.starts_with("BatchHandoff { phase: AwaitRelease"))
    });
    // FLAP orch→DEST for a short window: the promote bounces (`NodeUnreachable{DEST}` → record_unreachable),
    // but < 3 consecutive + clear-on-ack → never confirmed; the flap heals → promote redelivers → done.
    fabric.flap(ORCH, DEST, TickId(topo.tick().0 + 10));
    for _ in 0..200 {
        topo.step();
        if live_sagas(&mut topo) == 0 {
            break;
        }
    }
    // Settle the handoff's terminal egress (the dest's promote-ack → the source retires).
    for _ in 0..24 {
        topo.step();
    }
    (topo, debris)
}

/// REBUILD the orchestrator on its existing identity (D-6 kill-9 recovery): drop the running World (its
/// in-memory saga set / directory / clock — gone with the process RAM) and stand up a FRESH one that
/// RE-HYDRATES from `store`. Mirrors a real restart: [`FaultFabric::reregister`] hands the rebuilt process
/// a fresh transport on the prior peer links (the at-least-once unacked ledger redelivers what the dead
/// process never acked) and [`Topology::replace_node`] swaps the new World in. Built IDENTICALLY to the
/// original (same [`orch_config`]) so recovery is a clean re-hydrate. Pass the RETAINED handle from
/// [`p2_cluster_durable_orch`] to recover; pass a fresh `MemStore::new()` to model a NON-durable restart
/// (the anti-theater control — nothing is recovered). The caller has typically `kill`ed the node first.
pub fn rebuild_orchestrator(topo: &mut Topology, fabric: &FaultFabric, store: MemStore) {
    let mut orch = build_app(
        NodeConfig {
            node_id: ORCH,
            kind: NodeKind::Orchestrator,
        },
        fabric.reregister(ORCH),
    );
    let (world, schedule) = orch.parts_mut();
    register_orchestrator_with_store(
        world,
        schedule,
        // D-6 rebuild: the IDENTICAL roster the original cluster used ({SHARD, DEST} stub shards) so the
        // rebuilt orchestrator recovers to the same re-home config (a clean recover).
        &orch_config(vec![GATEWAY, SHARD, DEST], stub_roster([SHARD, DEST])),
        Box::new(store),
        harness_spawner(),
        // RLM 5e-3b: the crash-recovery launch seed — EMPTY for the in-process MemSpawner (byte-identical).
        vd_node::rlm_runtime::LaunchSeed::new(),
    );
    topo.replace_node(Box::new(orch));
}

/// ★ S0 (the sweep's fault F-d; ruling PH57; the step 1 plan's §3.87 section 5): [`rebuild_orchestrator`] for a rig of
/// its own. The new process gets the rig's own clock peers and its own roster of shards, as the rig's builder gave them
/// first, so its recovery from `store` reads the same config. `fabric.reregister` gives it a fresh transport.
///
/// **Example.** The hull rig's orchestrator crashes. It is built again with the clock peers of the gateway, System 7, the
/// galaxy, System 8, the hull's node and the spare, and with the roster of the four shards that the rig started with.
pub fn rebuild_orchestrator_as(
    topo: &mut Topology,
    fabric: &FaultFabric,
    store: MemStore,
    clock_peers: Vec<NodeId>,
    roster_shards: &[NodeId],
) {
    rebuild_orchestrator_as_d3(topo, fabric, store, clock_peers, roster_shards, None);
}

/// ★ S0's H21: [`rebuild_orchestrator_as`] with the shipped cloud D-3 set (`d3`; `None` rebuilds it as before).
pub fn rebuild_orchestrator_as_d3(
    topo: &mut Topology,
    fabric: &FaultFabric,
    store: MemStore,
    clock_peers: Vec<NodeId>,
    roster_shards: &[NodeId],
    d3: Option<RigD3>,
) {
    let mut orch = build_app(
        NodeConfig {
            node_id: ORCH,
            kind: NodeKind::Orchestrator,
        },
        fabric.reregister(ORCH),
    );
    let (world, schedule) = orch.parts_mut();
    let mut config = orch_config(clock_peers, stub_roster(roster_shards.iter().copied()));
    config.directory = default_directory_tuning();
    if let Some(d3) = d3 {
        config.directory = d3.directory;
        config.liveness = d3.liveness;
    }
    register_orchestrator_with_store(
        world,
        schedule,
        &config,
        Box::new(store),
        harness_spawner(),
        vd_node::rlm_runtime::LaunchSeed::new(),
    );
    topo.replace_node(Box::new(orch));
}

/// The outcome of an orchestrator kill-9 + rebuild ([`run_orch_kill_transient`] / [`run_orch_kill_durable`]).
pub struct OrchKillOutcome {
    /// The cluster, settled (recovered) or frozen right after the rebuild (anti-theater).
    pub topo: Topology,
    /// The transferred subject — a debris item (transient) or a player avatar (durable).
    pub subject: EntityId,
    /// Dead nodes after the rebuild — EMPTY (the orchestrator is alive again), for the dead-aware oracle.
    pub dead: BTreeSet<NodeId>,
    /// `saga_states` captured the INSTANT the rebuilt orchestrator boots, before it re-drives anything —
    /// THE recovery evidence: a `BatchHandoff` saga (re-hydrated from the retained WAL) when durable,
    /// EMPTY (nothing survived the dropped World) for the fresh-store anti-theater control.
    pub recovered_states: Vec<String>,
}

/// D-6 e2e: kill-9 the orchestrator MID-`BatchHandoff` of a live transient batch, then rebuild it. With
/// `durable`, the rebuilt orchestrator re-hydrates the retained durable WAL, re-drives the in-flight
/// handoff to `Done`, and the debris settles at [`DEST`] with zero loss — an orchestrator crash mid-handoff
/// never wedges nor loses the batch. With `!durable` (rebuilt against a FRESH empty store) it recovers
/// NOTHING — the anti-theater control proving the recovery rides the persisted WAL, not in-process World
/// survival across the kill. Conservation is asserted EVERY tick of the re-drive (no transient is ever
/// COUNTED-held by two live shards across the orchestrator's death + recovery).
#[must_use]
pub fn run_orch_kill_transient(seed: u64, durable: bool) -> OrchKillOutcome {
    let fabric = FaultFabric::new(seed, 2);
    let (mut topo, store) = p2_cluster_durable_orch(&fabric, 8);
    // WARMUP: BOTH shards win their realm leases (the source to cross from, the dest to adopt into).
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        fault_report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == RealmId::System(7))
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let src_fence = realm_fence(&mut topo, RealmId::System(7));
    let dst_fence = realm_fence(&mut topo, RealmId::System(8));
    let debris = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let batch = TransferId(1);
    seed_transient_crossing(
        &mut topo,
        debris,
        batch,
        src_fence,
        dst_fence,
        vd_core::glam::DVec3::ZERO,
    );
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: batch,
            session: SessionId(0),
            subject: DirectoryKey::Realm(RealmId::System(8)),
            expected_fence: dst_fence,
            source: SHARD,
            dest: DEST,
            class: DurabilityClass::Transient,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    // Drive to the `BatchHandoff` tail — the saga is quiescent-but-persisted (the kill target).
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t).iter().any(|s| s.starts_with("BatchHandoff"))
    });
    assert!(
        saga_states(&mut topo)
            .iter()
            .any(|s| s.starts_with("BatchHandoff")),
        "anti-vacuity: the saga is in BatchHandoff when the orchestrator is killed"
    );
    // The orchestrator PERSISTED durable state before the kill — else the recovery is vacuous. (The
    // BatchHandoff assert above proves the saga is the in-flight thing; the cell's `recovered_states`
    // assert proves the saga specifically rehydrated. This is the "there IS a committed WAL" floor.)
    assert!(
        !store.is_empty(),
        "the orchestrator committed durable state (incl. the in-flight saga) before the kill"
    );
    // KILL-9: `crash` (not `kill`) is the restart-able death — the orchestrator's in-process inbound is
    // cleared (RAM lost), but the at-least-once ledger HOLDS the in-flight shard acks (e.g. a dest
    // copy's acknowledgement, `CopyAdopted` since D10, sent while it is down) for redelivery once it is
    // back; `kill` is permanent death
    // (bounces + DROPS those acks, which the producer-less `AwaitAdopt` phase could never re-solicit).
    // The World itself dies at `replace_node` below — `crash` + rehydrated `replace_node` = kill-9+restart.
    fabric.crash(ORCH);
    // OUTAGE: a few ticks down — the orchestrator is skipped; the dest adopts off the source's envelope
    // and acknowledges its copy (`CopyAdopted`, D10), which the fabric HOLDS (blocked on the crashed
    // orchestrator, rescheduled).
    // Conservation holds even here (the dead orchestrator is excluded; the dest's `Arriving` is uncounted).
    for _ in 0..4 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick)
            .expect("no transient COUNTED-held by two LIVE shards while the orchestrator is down");
    }
    // REBUILD on the SAME identity: durable → re-hydrate the retained store; anti-theater → a FRESH
    // (empty) store, which recovers NOTHING (the proof the retained WAL is load-bearing).
    let recover_store = if durable {
        store.clone()
    } else {
        MemStore::new()
    };
    rebuild_orchestrator(&mut topo, &fabric, recover_store);
    // THE recovery evidence — captured the instant the rebuilt World boots, before it re-drives.
    let recovered_states = saga_states(&mut topo);
    if !durable {
        // The anti-theater control stops here: nothing re-hydrated, so there is nothing to re-drive.
        let dead = topo.dead_nodes();
        return OrchKillOutcome {
            topo,
            subject: debris,
            dead,
            recovered_states,
        };
    }
    // QUIESCE: the re-hydrated saga re-arms (since=0) → the deadline producer re-emits the `BatchHandoff`
    // egress, the redelivered acks land, the handoff completes. Conservation holds EVERY tick.
    let mut settled = false;
    for _ in 0..200 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick).expect(
            "no transient COUNTED-held by two LIVE shards at any tick across the orchestrator kill-9",
        );
        if live_sagas(&mut topo) == 0 {
            settled = true;
            break;
        }
    }
    assert!(
        settled,
        "the rebuilt orchestrator re-drove the in-flight transient batch to quiescence"
    );
    // Let the recovered handoff's resolution egress settle (mirror `run_transient_fault_scenario`).
    for _ in 0..24 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick)
            .expect("conservation holds while the recovered handoff's egress settles");
    }
    let dead = topo.dead_nodes();
    OrchKillOutcome {
        topo,
        subject: debris,
        dead,
        recovered_states,
    }
}

/// ★ G-END-KILL (D-PHYS-1 (jjj)'s end, rules E-1 and E-3; ruling PH46; the step 1 plan's §3.58, written before
/// the code): a hand-over that moves no thing ends after the orchestrator's kill and rebuild.
///
/// 1. The source's saga for a loose thing waits in `BatchHandoff`, persisted in the orchestrator's store.
/// 2. The orchestrator is KILLED: the fabric drops each message toward it (`kill`, not `crash`).
/// 3. Only then the source holds the thing in `Crossing`, at a point inside its own realm (System 7's shell),
///    so the emit refuses the thing as a stale exit: the batch ships with no item (E-1), and the destination's
///    one acknowledgement of it is dropped.
/// 4. The orchestrator is rebuilt from its retained store, and the re-drive runs for at most 200 ticks, with
///    the conservation check at each tick.
///
/// Returns the outcome, the count of live sagas at the end, and the source's count of stale exits (the
/// anti-vacuity reading: the emit refused the thing). PREDICTED on the tree before E-1 and E-3: the saga waits for
/// the 200 ticks (no batch ships); with E-1 alone it waits too (the one acknowledgement is lost).
#[must_use]
pub fn run_orch_kill_empty_batch(seed: u64) -> (OrchKillOutcome, usize, u64) {
    let fabric = FaultFabric::new(seed, 2);
    let (mut topo, store) = p2_cluster_durable_orch(&fabric, 8);
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        fault_report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == RealmId::System(7))
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let src_fence = realm_fence(&mut topo, RealmId::System(7));
    let dst_fence = realm_fence(&mut topo, RealmId::System(8));
    // The source's own realm, so the emit can find that the thing never left it (System 8 is not in the roster).
    plant_crossing_boundaries(
        &mut topo,
        vec![
            crossing_region(CROSSING_ROOT_REALM, None, 1.0e9),
            crossing_region(stub_config().realm, Some(CROSSING_ROOT_REALM), 100_000.0),
        ],
    );
    let debris = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let batch = TransferId(1);
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: batch,
            session: SessionId(0),
            subject: DirectoryKey::Realm(RealmId::System(8)),
            expected_fence: dst_fence,
            source: SHARD,
            dest: DEST,
            class: DurabilityClass::Transient,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t).iter().any(|s| s.starts_with("BatchHandoff"))
    });
    assert!(
        saga_states(&mut topo)
            .iter()
            .any(|s| s.starts_with("BatchHandoff")),
        "anti-vacuity: the saga is in BatchHandoff when the orchestrator is killed"
    );
    assert!(
        !store.is_empty(),
        "the orchestrator committed the saga before the kill"
    );
    fabric.kill(ORCH);
    seed_transient_crossing_in_frame(
        &mut topo,
        debris,
        batch,
        src_fence,
        dst_fence,
        vd_core::glam::DVec3::ZERO,
        stub_config().frame,
    );
    for _ in 0..4 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick)
            .expect("no transient COUNTED-held by two LIVE shards while the orchestrator is dead");
    }
    rebuild_orchestrator(&mut topo, &fabric, store.clone());
    let recovered_states = saga_states(&mut topo);
    for _ in 0..200 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick)
            .expect("no transient COUNTED-held by two LIVE shards at any tick of the re-drive");
        if live_sagas(&mut topo) == 0 {
            break;
        }
    }
    let live = live_sagas(&mut topo);
    let stale_exits = with_node(&mut topo, SHARD, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::StubStats>()
            .flush_stale_exit
    });
    let dead = topo.dead_nodes();
    (
        OrchKillOutcome {
            topo,
            subject: debris,
            dead,
            recovered_states,
        },
        live,
        stale_exits,
    )
}

/// ★ G-END-AGAIN-KILL's driver (limit (d)'s cure, E-3 again, end to end; a review of 2c; the track's decision under
/// PH30; the step 1 plan's §3.64; written before its run).
///
/// 1. As [`run_orch_kill_empty_batch`] steps 1 and 3, with the orchestrator alive: the source's emit refuses the thing
///    as a stale exit, so the batch ships with no item (E-1), and the destination keeps it (E-3).
/// 2. The saga runs to its promote, which ends the destination's keep. At the first tick at which the keep has ended,
///    the orchestrator is KILLED, so the proof "ended" toward it is dropped.
/// 3. The orchestrator is rebuilt from its retained store: the saga waits in `AwaitPromote` with no id (the id lives in
///    RAM only). The re-drive runs for at most 1 000 ticks, with the conservation check at each tick.
///
/// Returns the outcome (its recovered states are the states before the kill, then after the rebuild), the count of
/// live sagas at the end, and the counts (the destination's keeps, the source's re-solicits that shipped no item).
#[must_use]
pub fn run_orch_kill_after_an_empty_keep_ended(seed: u64) -> (OrchKillOutcome, usize, (u64, u64)) {
    let fabric = FaultFabric::new(seed, 2);
    let (mut topo, store) = p2_cluster_durable_orch(&fabric, 8);
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        fault_report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == RealmId::System(7))
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let src_fence = realm_fence(&mut topo, RealmId::System(7));
    let dst_fence = realm_fence(&mut topo, RealmId::System(8));
    plant_crossing_boundaries(
        &mut topo,
        vec![
            crossing_region(CROSSING_ROOT_REALM, None, 1.0e9),
            crossing_region(stub_config().realm, Some(CROSSING_ROOT_REALM), 100_000.0),
        ],
    );
    let debris = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let batch = TransferId(1);
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: batch,
            session: SessionId(0),
            subject: DirectoryKey::Realm(RealmId::System(8)),
            expected_fence: dst_fence,
            source: SHARD,
            dest: DEST,
            class: DurabilityClass::Transient,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t).iter().any(|s| s.starts_with("BatchHandoff"))
    });
    seed_transient_crossing_in_frame(
        &mut topo,
        debris,
        batch,
        src_fence,
        dst_fence,
        vd_core::glam::DVec3::ZERO,
        stub_config().frame,
    );
    let kept_at_dest = |t: &mut Topology| {
        with_node(t, DEST, |s| {
            s.world_mut()
                .resource::<vd_sim::stub::OwnedTransients>()
                .2
                .kept()
        })
    };
    fault_step_until(&mut topo, 200, |t| kept_at_dest(t) == 1);
    fault_step_until(&mut topo, 400, |t| kept_at_dest(t) == 0);
    let mut recovered_states = saga_states(&mut topo);
    fabric.kill(ORCH);
    for _ in 0..4 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick)
            .expect("no transient COUNTED-held by two LIVE shards while the orchestrator is dead");
    }
    rebuild_orchestrator(&mut topo, &fabric, store.clone());
    recovered_states.extend(saga_states(&mut topo));
    for _ in 0..1_000 {
        topo.step();
        let tick = topo.tick();
        let dead = topo.dead_nodes();
        let reports = topo.inspect_all();
        verify_transient_conservation_tick_excluding(&reports, &dead, tick)
            .expect("no transient COUNTED-held by two LIVE shards at any tick of the re-drive");
        if live_sagas(&mut topo) == 0 {
            break;
        }
    }
    let live = live_sagas(&mut topo);
    let kept = with_node(&mut topo, DEST, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::StubStats>()
            .transient_batches_kept
    });
    let re_solicits_empty = with_node(&mut topo, SHARD, |s| {
        s.world_mut()
            .resource::<vd_sim::stub::StubStats>()
            .transient_re_solicits_empty
    });
    let dead = topo.dead_nodes();
    (
        OrchKillOutcome {
            topo,
            subject: debris,
            dead,
            recovered_states,
        },
        live,
        (kept, re_solicits_empty),
    )
}

/// For how many ticks a rebuilt orchestrator's links are dialed before its first tick, where its words wait for it.
const LINKS_STAND: u32 = 8;

/// D-6 e2e: kill-9 the orchestrator mid-saga of a live DURABLE player transfer, then rebuild it — the
/// P3 headline for the class that carries PLAYERS (zero loss, AUTHORITY-UNIQUE). The durable twin of
/// [`run_orch_kill_transient`]: a separate driver because the durable path is directory-shaped (a client
/// logs in + walks, the avatar is a directory `Entity` record, the saga runs the full
/// `Preparing→…→Demoting→Promoting` choreography) where the transient is held-set-shaped — forcing both
/// through one driver would need a forbidden match-on-class. The SHARED spine is reused verbatim:
/// `p2_cluster_durable_orch` (retained Store), `fault_step_until`, `fabric.crash` + `rebuild_orchestrator`,
/// the `recovered_states` capture, the quiesce loop. Drive to `at_phase`, `crash` the orchestrator, rebuild
/// from the retained store (or a FRESH one for the anti-theater control), and let the rehydrated saga
/// re-drive. POST-commit phases (e.g. `Demoting`) re-drive forward to `Done`; the cell asserts via
/// [`assert_end_state`]. With `!durable_store` the rebuilt orchestrator recovers NOTHING (the control).
///
/// ★ `silent_ticks` (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2): for how many ticks the rebuilt orchestrator hears
/// nobody, as a new process does while its links are dialed. With nought its links stand before its first tick
/// ([`LINKS_STAND`]): the words that waited for it lie in its line then, and it reads them before it judges a deadline.
#[must_use]
pub fn run_orch_kill_durable(
    seed: u64,
    at_phase: &str,
    durable_store: bool,
    silent_ticks: u64,
) -> OrchKillOutcome {
    let fabric = FaultFabric::new(seed, 2);
    let (mut topo, store) = p2_cluster_durable_orch(&fabric, 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        FAULT_CLIENT,
        AccountId(1000),
        walk_forward(),
    )));
    // WARMUP: the player logs in + walks; the SOURCE grants its avatar and the DEST wins its realm.
    fault_step_until(&mut topo, 80, |t| {
        let r = t.inspect_all();
        !fault_report(&r, SHARD).held_entities.is_empty()
            && fault_report(&r, DEST)
                .held_realms
                .iter()
                .any(|(realm, _)| *realm == RealmId::System(8))
    });
    let (session, entity, fence) = read_subject(&mut topo);
    stamp_subject_pose_in_dest_frame(&mut topo, entity);
    trigger_transfer(
        &mut topo,
        SagaCtx {
            exterior: false,
            transfer: TransferId(1),
            session,
            subject: DirectoryKey::Entity(entity),
            expected_fence: fence,
            source: SHARD,
            dest: DEST,
            class: DurabilityClass::Durable,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::System(8),
            to_parent: None,
        },
    );
    // Drive to the target saga phase (the client auto-stamps the CUT_MARKER on RequestCut).
    fault_step_until(&mut topo, 60, |t| {
        saga_states(t).iter().any(|s| s.starts_with(at_phase))
    });
    assert!(
        saga_states(&mut topo)
            .iter()
            .any(|s| s.starts_with(at_phase)),
        "anti-vacuity: the saga is in the target phase when the orchestrator is killed"
    );
    assert!(
        !store.is_empty(),
        "the orchestrator committed durable state (incl. the in-flight saga) before the kill"
    );
    // KILL-9: `crash` (restart-able) clears the orchestrator's in-process inbound (RAM lost) while the
    // at-least-once ledger HOLDS the in-flight shard acks for redelivery; the World dies at `replace_node`.
    fabric.crash(ORCH);
    // OUTAGE: a few ticks down. The client keeps emitting to the GATEWAY (unaffected by the orchestrator
    // crash); the source/dest acks are held for redelivery. (No per-tick AUTHORITY-UNIQUE here — that
    // oracle reads the directory on the crashed orchestrator; the end-state assert covers recovery.)
    for _ in 0..4 {
        topo.step();
    }
    let recover_store = if durable_store {
        store.clone()
    } else {
        MemStore::new()
    };
    rebuild_orchestrator(&mut topo, &fabric, recover_store);
    let recovered_states = saga_states(&mut topo);
    if !durable_store {
        let dead = topo.dead_nodes();
        return OrchKillOutcome {
            topo,
            subject: entity,
            dead,
            recovered_states,
        };
    }
    // (★ CORRECTED: on a fabric whose links are dialed anew the first tick heard nobody, so the cell with nought leaned on the
    // plain fabric. FOUND by a run in the lanes' order.)
    if silent_ticks == 0 {
        topo.hang(ORCH, LINKS_STAND);
    }
    for is_silent in [true, false] {
        for node in [SHARD, DEST, GATEWAY] {
            rigs::hold_link(&fabric, node, ORCH, is_silent & (silent_ticks > 0));
        }
        for _ in 0..silent_ticks * u64::from(is_silent) {
            topo.step();
        }
    }
    // QUIESCE: the re-hydrated saga re-arms (since=0) → the deadline producer re-drives the choreography
    // (POST-commit phases re-emit Demote/Promote idempotently → forward to Done at DEST; a PRE-commit phase
    // fires the abort deadline → ThawSource → terminal Aborted at SOURCE, ★ F8-16b: unless the word that it waits for
    // lies in the line, which is read first). Either way the saga tombstones.
    for _ in 0..200 {
        topo.step();
        if live_sagas(&mut topo) == 0 {
            break;
        }
    }
    // SETTLE the terminal egress: the saga tombstones the SAME tick it emits its last action (the final
    // Promote/ReleaseComplete on the commit path, or the ThawSource + AbortTransfer teardown on the abort
    // path), so the SOURCE/DEST applies it only AFTER quiescence (mirror `run_transient_fault_scenario`).
    // (The abort path is FENCE-NEUTRAL — no fence sync to wait for; this lets the dest ghost teardown land.)
    for _ in 0..24 {
        topo.step();
    }
    let dead = topo.dead_nodes();
    OrchKillOutcome {
        topo,
        subject: entity,
        dead,
        recovered_states,
    }
}
