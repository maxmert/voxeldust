//! ★ THE GATES OF F8-14a: ONE ROW FOR ONE REALM, AT THE PLACE THAT THE DIRECTORY GIVES (ruling PH83; the step 1 plan's
//! §3.115 item 4, gates 1 to 7 and 10; written before their runs). Each gate runs the orchestrator's own systems of one
//! tick in their order: the demands of the inbox, the commits of the crossings, the realm manager. A shard is its keys in
//! the directory and its process at the launcher; two gateways hold a session each.
//!
//! The world: the `Universe` at the shard 49 and its `Galaxy 1` at the shard 50 (two anchors, which the launcher does not
//! run), star systems in that galaxy, and hulls. A hull's path has its parent's path above it.

use std::sync::{Arc, Mutex};

use bevy_ecs::prelude::World;
use bevy_ecs::schedule::IntoScheduleConfigs;
use vd_core::entity_kind::EntityKind;
use vd_core::incarnation::IncarnationCookie;
use vd_core::realm_path::{RealmKindTag, RealmLevel};
use vd_core::{EntityId, SessionId};
use vd_sim::directory::DirectoryTuning;
use vd_sim::io::mem::{MemHub, MemSpawner, MemStore};
use vd_sim::runtime::{ClockSample, OutboundBox};
use vd_wire::intershard::DemandVerb;
use vd_wire::seams::directory::{AuthorityRef, CasOutcome, DirectoryOp};

use super::*;
use crate::orchestrator::{DirectoryRes, DynamicClockPeers, OrchestratorStats, serve_directory};
use crate::rlm_spawn::{
    Found, LaunchBackend, LaunchIntent, LaunchSpec, LaunchStore, LaunchWord, SpawnCore,
    SpawnTuning, Survivor,
};
use crate::saga_runtime::SagaRuntimeRes;

/// The shards of the Universe and of the galaxy: anchors, under the launcher's band of nodes. (★ CORRECTED after the
/// first run: the Universe had no shard, so the first sweep of each run started one, as the parent of each wanted row.)
pub(super) const UNIVERSE: NodeId = NodeId(49);
pub(super) const GALAXY: NodeId = NodeId(50);
/// The two gateways, each with one session.
const GATEWAYS: [NodeId; 2] = [NodeId(5), NodeId(6)];

/// The lineage `Universe / Galaxy 1`.
pub(super) fn galaxy() -> RealmCoord {
    let levels = vec![
        RealmLevel::new(RealmKindTag::Universe, 0),
        RealmLevel::new(RealmKindTag::Galaxy, 1),
    ];
    RealmCoord::from_path(RealmPath::from_levels(levels)).expect("two levels have a leaf")
}

/// The star system `n` of that galaxy.
pub(super) fn system(n: u64) -> RealmCoord {
    galaxy().child(RealmLevel::new(RealmKindTag::System, n))
}

/// The hull `n`: its exterior key, its realm, and its lineage under `above`.
pub(super) fn exterior(n: u64) -> DirectoryKey {
    DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, n, 0))
}
pub(super) fn hull(n: u64) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, n, 0))
}
pub(super) fn hull_in(above: &RealmCoord, n: u64) -> RealmCoord {
    above.child(level_of(hull(n)))
}

/// The key of the player `n`.
fn player(n: u64) -> DirectoryKey {
    DirectoryKey::Entity(EntityId::pack(EntityKind::Player, 1, n, 0))
}

/// A demand that comes in a tick: the lineage that its sender names, the word, and the sender's own tick.
type Said<'a> = (&'a RealmCoord, DemandVerb, u64);

/// The hand-overs that commit in this tick, as the saga runtime commits them: the key of the thing, and the shard that
/// takes it.
#[derive(Resource, Default)]
struct Commits(Vec<(DirectoryKey, NodeId)>);

/// The saga runtime's part of the tick: each key goes to its new holder (a hull's exterior key to its new parent's
/// shard).
fn commit_crossings(
    clock: Res<ClockSample>,
    mut commits: ResMut<Commits>,
    mut dir: ResMut<DirectoryRes>,
) {
    for (key, node) in std::mem::take(&mut commits.0) {
        let fence = dir.0.head(key).expect("somebody holds it").fence;
        let to = AuthorityRef::Shard(node);
        assert_eq!(
            dir.0.commit_cas(key, fence, to, clock.universe_tick),
            CasOutcome::Won {
                new_fence: fence.next()
            },
            "(the crossing of {key:?} commits)"
        );
    }
}

/// One orchestrator's realm lifecycle over a launcher.
struct Rig {
    world: World,
    now: u64,
    /// The keys whose heads somebody reads in the next tick, each with its reader (F8-15e).
    reads: Vec<(NodeId, DirectoryKey)>,
}

impl Rig {
    /// An orchestrator at tick 100 with the Universe and the galaxy at their anchors.
    fn new(rlm: RlmReconcilerRes, dir: DirectoryCore) -> Rig {
        crate::init_test_tracing();
        let mut world = World::new();
        world.insert_resource(ClockSample::default());
        world.insert_resource(InboundBox::default());
        world.insert_resource(DirectoryRes(dir));
        world.insert_resource(SagaRuntimeRes::with_tuning(
            vd_sim::saga::SagaTuning::default(),
        ));
        world.insert_resource(DynamicClockPeers::default());
        world.insert_resource(OutboundBox::default());
        world.insert_resource(crate::peer_book::PeerBook::default());
        world.insert_resource(Commits::default());
        world.insert_resource(OrchestratorStats::default());
        world.insert_resource(rlm);
        let mut rig = Rig {
            world,
            now: 100,
            reads: Vec::new(),
        };
        let universe = galaxy().parent().expect("a galaxy has a parent");
        rig.hold(universe.lowered(), UNIVERSE);
        rig.hold(galaxy().lowered(), GALAXY);
        for (i, gateway) in GATEWAYS.into_iter().enumerate() {
            let session = DirectoryKey::Session(SessionId(1 + i as u128));
            let _ = rig.dir().grant(
                session,
                AuthorityRef::Gateway(gateway),
                Fence(1),
                UniverseTick(0),
            );
        }
        rig
    }

    fn dir(&mut self) -> &mut DirectoryCore {
        &mut self.world.resource_mut::<DirectoryRes>().into_inner().0
    }

    fn rlm(&self) -> &RlmReconcilerRes {
        self.world.resource::<RlmReconcilerRes>()
    }

    /// The shard `node` takes `realm`'s key, as it does at its boot.
    fn hold(&mut self, realm: RealmId, node: NodeId) {
        let shard = AuthorityRef::Shard(node);
        let _ = self
            .dir()
            .grant(DirectoryKey::Realm(realm), shard, Fence(1), UniverseTick(0));
    }

    /// The hull `n` stands with the parent whose shard is `node` (a grant of its exterior key).
    fn stand(&mut self, n: u64, node: NodeId) {
        let shard = AuthorityRef::Shard(node);
        let _ = self
            .dir()
            .grant(exterior(n), shard, Fence(1), UniverseTick(0));
    }

    /// The hull `n` crosses in the next tick: its new parent's shard is `node`.
    fn cross(&mut self, n: u64, node: NodeId) {
        let mut commits = self.world.resource_mut::<Commits>();
        commits.0.push((exterior(n), node));
    }

    /// The player `n` is in the realm of the shard `node` (F8-15e).
    fn put(&mut self, n: u64, node: NodeId) {
        let shard = AuthorityRef::Shard(node);
        let _ = self
            .dir()
            .grant(player(n), shard, Fence(1), UniverseTick(0));
    }

    /// In the next tick `reader` reads the head of `key`.
    fn read(&mut self, reader: NodeId, key: DirectoryKey) {
        self.reads.push((reader, key));
    }

    /// One tick of the orchestrator with the demands `said` in its inbox. Returns the notes that it sent, each with its
    /// gateway.
    fn tick(&mut self, said: &[Said<'_>]) -> Vec<(NodeId, ExteriorMoved)> {
        self.now += 1;
        self.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(self.now);
        let demands = said.iter().map(|(child, verb, at)| Inbound::Wire {
            from: GALAXY,
            class: MsgClass::Saga,
            bytes: postcard::to_allocvec(&InterShardFlow::RealmDemand(
                vd_wire::intershard::RealmDemand {
                    child: (*child).clone(),
                    parent_fence: Fence(1),
                    verb: *verb,
                    universe_tick: UniverseTick(*at),
                },
            ))
            .expect("encode")
            .into(),
        });
        let reads = std::mem::take(&mut self.reads).into_iter();
        let reads = reads.map(|(from, key)| Inbound::Wire {
            from,
            class: MsgClass::Saga,
            bytes: postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::HeadRead { key }))
                .expect("encode")
                .into(),
        });
        self.world.resource_mut::<InboundBox>().0 = demands.chain(reads).collect();
        let mut tick = vd_sim::schedule::tick_schedule();
        tick.add_systems(
            (
                record_realm_demands,
                serve_directory,
                commit_crossings,
                reconcile_realm_lifecycle,
                send_launcher_orders,
            )
                .chain(),
        );
        tick.run(&mut self.world);
        std::mem::take(&mut self.world.resource_mut::<OutboundBox>().0)
            .into_iter()
            .filter_map(|(to, _, bytes, _)| match postcard::from_bytes(&bytes) {
                Ok(InterShardFlow::ExteriorMoved(moved)) => Some((to, moved)),
                _ => None,
            })
            .collect()
    }

    /// The rows of `realm`: the path of each one, the tick of its newest demand, and that of its newest `Empty`.
    fn rows(&self, realm: RealmId) -> Vec<(RealmPath, u64, Option<u64>)> {
        self.rlm()
            .ledger()
            .iter()
            .filter(|(path, _)| path.realm_id() == Some(realm))
            .map(|(path, cell)| {
                (
                    path.clone(),
                    cell.last_demand_tick.0,
                    cell.last_empty_tick.map(|tick| tick.0),
                )
            })
            .collect()
    }

    /// The paths of `realm`'s rows.
    fn paths(&self, realm: RealmId) -> Vec<RealmPath> {
        self.rows(realm).into_iter().map(|row| row.0).collect()
    }

    /// How many realms wait for their place in the tree.
    fn waiting(&self) -> usize {
        self.rlm().moving.len()
    }

    /// Whether each realm that can move has one row, at the place that the directory gives.
    fn one_row_each(&self) -> bool {
        self.rlm()
            .one_row_each(&self.world.resource::<DirectoryRes>().0)
    }
}

/// The note that both gateways hear: the child's lineage, its parent's shard and the tick of the change.
fn told(child: &RealmCoord, parent: NodeId, at: u64) -> Vec<(NodeId, ExteriorMoved)> {
    GATEWAYS
        .into_iter()
        .map(|gateway| told_to(gateway, child, parent, at))
        .collect()
}

/// The same note, as `gateway` hears it.
fn told_to(
    gateway: NodeId,
    child: &RealmCoord,
    parent: NodeId,
    at: u64,
) -> (NodeId, ExteriorMoved) {
    let note = ExteriorMoved {
        child: child.clone(),
        parent_node: parent,
        at: UniverseTick(at),
    };
    (gateway, note)
}

/// ★ GATE G-PLACE-ASKED (F8-15e; ruling PH83; the step 1 plan's §3.123 item 4; written before its run): A GATEWAY THAT
/// READS THE EXTERIOR KEY OF A HULL HEARS WHERE THE HULL STANDS, by the note of a crossing, dated with the tick of the
/// answer. A ship stands in System 7 with a small ship in its bay. Required, exact, at each step:
/// 1. one gateway asks for the ship: it alone hears `System 7 / ship`, once, and a tick with no question brings nothing;
/// 2. both gateways ask for the small ship, one of them twice: each hears the whole path once;
/// 3. a shard that reads the same key, and a gateway that reads the key of a realm that nothing drives, hear no note;
/// 4. the ship flies into the galaxy in the tick of a question: every gateway hears the crossing's note, and the answer
///    names the galaxy too, never the star system that the ship just left;
/// 5. a ship that nobody holds, and one whose parent's place the directory does not name yet, bring no note and are
///    counted; when the place is known, the next question is answered.
///
/// PREDICTED on the code before F8-15e: FAILS at step 1 (the head alone comes back, and it names a shard).
///
/// **Example.** The cable between the orchestrator and one gateway is cut while the ship leaves System 7. The pilot at
/// that gateway sees System 7 round the ship, until the gateway asks, hears `galaxy / ship` and shows the galaxy.
#[test]
fn g_place_asked_a_gateway_that_reads_an_exterior_key_hears_the_place() {
    let (mut rig, _) = armed();
    let [first, second] = GATEWAYS;
    let (planets, wild) = (NodeId(107), NodeId(108));
    rig.hold(system(7).lowered(), planets);
    rig.hold(hull(1), NodeId(201));
    rig.hold(hull(2), NodeId(202));
    rig.stand(1, planets);
    rig.stand(2, NodeId(201));
    let (ship, small) = (hull_in(&system(7), 1), hull_in(&hull_in(&system(7), 1), 2));
    let rows: [Said<'_>; 5] = [
        (&galaxy(), DemandVerb::KeepAlive, 101),
        (&system(7), DemandVerb::KeepAlive, 101),
        (&system(8), DemandVerb::KeepAlive, 101),
        (&ship, DemandVerb::KeepAlive, 101),
        (&small, DemandVerb::KeepAlive, 101),
    ];
    let _ = rig.tick(&rows);
    let counts = |rig: &Rig| (rig.rlm().places_told, rig.rlm().places_unknown);

    rig.read(first, exterior(1));
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        [told_to(first, &ship, planets, rig.now)],
        "(1) the ship's place, to the gateway that asked"
    );
    assert_eq!(rig.tick(&[]), [], "(1) one answer to one question");

    for reader in [first, second, first] {
        rig.read(reader, exterior(2));
    }
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        told(&small, NodeId(201), rig.now),
        "(2) the small ship's whole path, once to each gateway"
    );
    assert_eq!(counts(&rig), (3, 0));

    rig.read(NodeId(201), exterior(2));
    rig.read(first, DirectoryKey::Realm(system(7).lowered()));
    assert_eq!(rig.tick(&[]), [], "(3) no note for these two");

    rig.cross(1, GALAXY);
    rig.read(second, exterior(1));
    let heard = rig.tick(&[]);
    let there = hull_in(&galaxy(), 1);
    let mut both = told(&there, GALAXY, rig.now);
    both.push(told_to(second, &there, GALAXY, rig.now));
    assert_eq!(heard, both, "(4) the crossing's note, and the same answer");
    assert_eq!(counts(&rig), (4, 0));

    rig.stand(3, wild);
    rig.read(first, exterior(3));
    rig.read(first, exterior(4));
    assert_eq!(rig.tick(&[]), [], "(5) no place to tell");
    assert_eq!(counts(&rig), (4, 2));
    rig.hold(system(8).lowered(), wild);
    rig.read(first, exterior(3));
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        [told_to(first, &hull_in(&system(8), 3), wild, rig.now)],
        "(5) the place is known now"
    );
    assert_eq!(counts(&rig), (5, 2));
}

/// ★ GATE G-PLACE-PLAYER (F8-15e; ruling PH83; the step 1 plan's §3.123 item 4; written before its run): A GATEWAY THAT
/// READS THE KEY OF A PLAYER HEARS WHERE THE PLAYER'S REALM STANDS, also where nothing drives that realm. Required, exact,
/// at each step:
/// 1. a player in System 8: the gateway that asks hears `Universe / Galaxy 1 / System 8` and the galaxy's shard, once;
/// 2. a player in a small ship in the bay of a ship in System 7: the whole path, and the shard of the ship;
/// 3. the first player's hand-over into the galaxy commits in the tick of the question: the answer names the galaxy;
/// 4. a shard that reads the key hears no note;
/// 5. a player whom nobody holds, one whose shard holds no realm, one whose shard holds two, and one in a star system
///    round which no shard holds the galaxy bring no note and are counted.
///
/// PREDICTED on the text before the cure: FAILS at step 1, the head alone comes back.
///
/// **Example.** A pilot arrives at a far star, and this gateway never heard of the star. It asks where the pilot is, and
/// hears that the pilot is in System 8, and System 8 in Galaxy 1.
#[test]
fn g_place_player_a_gateway_that_reads_a_players_key_hears_where_its_realm_stands() {
    let (mut rig, _) = armed();
    let [first, second] = GATEWAYS;
    let (near, far) = (NodeId(107), NodeId(108));
    rig.hold(system(7).lowered(), near);
    rig.hold(system(8).lowered(), far);
    rig.hold(hull(1), NodeId(201));
    rig.hold(hull(2), NodeId(202));
    rig.stand(1, near);
    rig.stand(2, NodeId(201));
    rig.put(1, far);
    rig.put(2, NodeId(202));
    let small = hull_in(&hull_in(&system(7), 1), 2);
    let rows: [Said<'_>; 6] = [
        (&galaxy(), DemandVerb::KeepAlive, 101),
        (&system(7), DemandVerb::KeepAlive, 101),
        (&system(8), DemandVerb::KeepAlive, 101),
        (&system(10), DemandVerb::KeepAlive, 101),
        (&system(11), DemandVerb::KeepAlive, 101),
        (&small, DemandVerb::KeepAlive, 101),
    ];
    let _ = rig.tick(&rows);
    let counts = |rig: &Rig| (rig.rlm().places_told, rig.rlm().places_unknown);

    rig.read(first, player(1));
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        [told_to(first, &system(8), GALAXY, rig.now)],
        "(1) the star system's place, to the gateway that asked"
    );
    assert_eq!(rig.tick(&[]), [], "(1) one answer to one question");

    rig.read(second, player(2));
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        [told_to(second, &small, NodeId(201), rig.now)],
        "(2) the small ship's whole path"
    );

    let mut commits = rig.world.resource_mut::<Commits>();
    commits.0.push((player(1), GALAXY));
    rig.read(first, player(1));
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        [told_to(first, &galaxy(), UNIVERSE, rig.now)],
        "(3) where the player is after this tick's commits"
    );

    rig.read(near, player(2));
    assert_eq!(rig.tick(&[]), [], "(4) a shard hears the head alone");
    assert_eq!(counts(&rig), (3, 0));

    let (lonely, anchor) = (NodeId(110), NodeId(111));
    rig.put(3, lonely);
    rig.put(4, anchor);
    rig.hold(system(10).lowered(), anchor);
    rig.hold(system(11).lowered(), anchor);
    for n in [3, 4, 5] {
        rig.read(first, player(n));
    }
    assert_eq!(rig.tick(&[]), [], "(5) no place to tell");
    assert_eq!(counts(&rig), (3, 3));
    let galaxys = DirectoryKey::Realm(galaxy().lowered());
    let _ = rig.dir().revoke(galaxys, Fence(1));
    rig.put(6, far);
    rig.read(first, player(6));
    let heard = rig.tick(&[]);
    assert_eq!(heard, [], "(5) no shard holds the galaxy");
    assert_eq!(counts(&rig), (3, 4));
}

/// ★ GATE G-PLACE-ASKED, WITH NO LAUNCHER (F8-15e; written before its run): the answers come at each tick, also from a
/// realm manager whose sweep is inert, because a cluster of fixed computers has pilots too.
#[test]
fn g_place_asked_an_inert_realm_manager_answers_too() {
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
    let rlm = RlmReconcilerRes::new(RlmTuning::default(), Box::new(launcher));
    let mut rig = Rig::new(rlm, DirectoryCore::new(DirectoryTuning::default()));
    rig.hold(system(7).lowered(), NodeId(107));
    rig.stand(1, NodeId(107));
    let ship = hull_in(&system(7), 1);
    let _ = rig.tick(&[(&ship, DemandVerb::KeepAlive, 101)]);
    rig.read(GATEWAYS[1], exterior(1));
    let heard = rig.tick(&[]);
    assert_eq!(
        heard,
        [told_to(GATEWAYS[1], &ship, NodeId(107), rig.now)],
        "the ship's place, to the gateway that asked"
    );
}

/// A budget with short times, so a realm stops in a few ticks.
pub(super) fn short() -> RlmTuning {
    let tuning = RlmTuning {
        demand_ttl_ticks: 10,
        empty_grace_ticks: 5,
        teardown_cooldown_ticks: 2,
        teardown_drain_ticks: 2,
        spinup_cooldown_ticks: 2,
        launch_ttl_ticks: 6,
        ..RlmTuning::cloud(20)
    };
    assert_eq!(tuning.validate(), Ok(()), "(a lawful tuning)");
    tuning
}

/// An orchestrator with a launcher in the process, and a handle to that launcher.
fn armed() -> (Rig, MemSpawner) {
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
    let rlm = RlmReconcilerRes::new(short(), Box::new(launcher.clone()));
    (
        Rig::new(rlm, DirectoryCore::new(DirectoryTuning::default())),
        launcher,
    )
}

/// The node that the launcher started for the realm at `path` and that is not in the directory yet.
fn launched(rig: &Rig, path: &RealmPath) -> NodeId {
    let nodes = &rig.rlm().launches.minted[path];
    *nodes.keys().next_back().expect("a launch in flight")
}

/// ★ GATE 1, G-ONE-ROW: a hull with a small ship in its bay flies from System 7 into the galaxy, and then five statements
/// come, in each of their 120 orders: the old parent's late keep-alive, the hull's own keep-alive and its `Empty` under
/// the old path, the new parent's keep-alive, and a keep-alive of the small ship under the old path. Required after each
/// statement, exact: one row of the hull and one of the small ship, each at its place, with the newest of the ticks that
/// came so far. PREDICTED on today's code: FAILS at the first statement that names the old path (two rows of the hull).
///
/// **Example.** The ship left System 7 at tick 102. System 7's keep-alive of tick 103 still names `System 7 / ship`, and
/// it goes into the row `galaxy / ship`.
#[test]
fn g_one_row_a_late_statement_makes_no_second_row_in_any_order() {
    let (old, new) = (hull_in(&system(7), 1), hull_in(&galaxy(), 1));
    let (small_old, small_new) = (hull_in(&old, 2), hull_in(&new, 2));
    let statements: [Said<'_>; 5] = [
        (&old, DemandVerb::KeepAlive, 103),
        (&old, DemandVerb::KeepAlive, 104),
        (&old, DemandVerb::Empty, 105),
        (&new, DemandVerb::KeepAlive, 106),
        (&small_old, DemandVerb::KeepAlive, 107),
    ];
    let mut orders: Vec<Vec<usize>> = vec![vec![]];
    for _ in 0..statements.len() {
        orders = orders
            .into_iter()
            .flat_map(|order| {
                (0..statements.len())
                    .filter(|i| !order.contains(i))
                    .map(|i| [order.clone(), vec![i]].concat())
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    assert_eq!(orders.len(), 120, "(each order of the five statements)");
    for order in orders {
        let (mut rig, _) = armed();
        rig.hold(system(7).lowered(), NodeId(107));
        rig.hold(hull(1), NodeId(201));
        rig.hold(hull(2), NodeId(202));
        rig.stand(1, NodeId(107));
        rig.stand(2, NodeId(201));
        let _ = rig.tick(&[
            (&galaxy(), DemandVerb::KeepAlive, 101),
            (&system(7), DemandVerb::KeepAlive, 101),
            (&old, DemandVerb::KeepAlive, 101),
            (&small_old, DemandVerb::KeepAlive, 101),
        ]);
        rig.cross(1, GALAXY);
        let _ = rig.tick(&[]);
        let (mut demand, mut empty, mut small) = (101, None, 101);
        for i in &order {
            let _ = rig.tick(&[statements[*i]]);
            match *i {
                2 => empty = Some(105),
                4 => small = 107,
                _ => demand = demand.max(statements[*i].2),
            }
            assert_eq!(
                (rig.rows(hull(1)), rig.rows(hull(2)), rig.one_row_each()),
                (
                    vec![(new.path().clone(), demand, empty)],
                    vec![(small_new.path().clone(), small, None)],
                    true
                ),
                "[G-ONE-ROW] (the order {order:?}, after the statement {i}: the hull's rows, the small ship's rows, \
                 and the harness's check)"
            );
        }
        assert_eq!(rig.waiting(), 0, "(no realm waits for its place)");
    }
}

/// ★ GATE 2, G-HULL-SHUTS: a hull flies from System 7 into the galaxy with a late keep-alive of System 7. Its pilot stays
/// aboard for 100 ticks, so the hull says a keep-alive at each of them, while the empty System 7 and the empty System 9 (a
/// realm with no crossing) each say `Empty`. Then the pilot logs out, and the hull says `Empty` too. Required, exact: the
/// launcher stops the shards of System 7 and System 9 in the same tick, and the hull's shard as many ticks after its last
/// keep-alive; it starts none of them again. PREDICTED on today's code: FAILS (the row under the old path never hears an
/// `Empty`, so it holds System 7 awake for as long as the hull's shard runs).
///
/// ★ CORRECTED after the red run, which FAILED for another reason than its prediction: the gate's first form let the hull
/// say `Empty` at once, and said that on the code before F8-14a neither shard ever stops. There the hull stopped after 11
/// ticks, System 7 after 14 and System 9 after 13: the hull's new row heard its `Empty`, and no teardown reads another row
/// of the same realm. So the harm is the old star system while the hull runs, and this form reads it.
///
/// **Example.** A pilot flies the ship out of System 7 and on to System 8, an hour away. System 7's computer stops a few
/// seconds after the ship left, as the computer of any empty star system does. Before the cure it ran for that hour.
#[test]
fn g_hull_shuts_the_old_star_system_stops_while_the_hull_flies_on() {
    let (mut rig, launcher) = armed();
    let (sky, home, other) = (galaxy(), system(7), system(9));
    let (old, new) = (hull_in(&home, 1), hull_in(&sky, 1));
    let _ = rig.tick(&[
        (&sky, DemandVerb::KeepAlive, 101),
        (&home, DemandVerb::KeepAlive, 101),
        (&other, DemandVerb::KeepAlive, 101),
        (&old, DemandVerb::KeepAlive, 101),
    ]);
    let nodes = [&home, &other, &old].map(|coord| {
        let node = launched(&rig, coord.path());
        rig.hold(coord.lowered(), node);
        node
    });
    rig.stand(1, nodes[0]);
    rig.cross(1, GALAXY);
    let _ = rig.tick(&[]);
    let _ = rig.tick(&[
        (&sky, DemandVerb::KeepAlive, 103),
        (&home, DemandVerb::KeepAlive, 103),
        (&other, DemandVerb::KeepAlive, 103),
        (&old, DemandVerb::KeepAlive, 103),
    ]);
    // The tick of each realm's last keep-alive: the pilot is aboard for 100 ticks more.
    let last_alive = [103, 103, 203];
    let mut stopped = [None; 3];
    for _ in 0..300 {
        let at = rig.now + 1;
        let aboard = [DemandVerb::Empty, DemandVerb::KeepAlive][usize::from(at <= last_alive[2])];
        let _ = rig.tick(&[
            (&sky, DemandVerb::KeepAlive, at),
            (&home, DemandVerb::Empty, at),
            (&other, DemandVerb::Empty, at),
            (&new, aboard, at),
        ]);
        let live = launcher.live_nodes();
        for (i, node) in nodes.iter().enumerate() {
            let gone = !live.contains(node);
            stopped[i] = stopped[i].or(gone.then(|| at - last_alive[i]));
        }
    }
    println!(
        "  reading [G-HULL-SHUTS]: System 7, System 9 and the hull stopped {stopped:?} ticks after their last keep-alive"
    );
    assert_eq!(
        (
            stopped,
            stopped[1].is_some(),
            launcher.live_nodes(),
            rig.rlm().spins_requested
        ),
        ([stopped[1]; 3], true, BTreeSet::new(), 3),
        "[G-HULL-SHUTS] (the ticks from the last keep-alive to the stop of System 7, System 9 and the hull; System 9 \
         stops; the shards that still run; the starts)"
    );
}

/// ★ GATE 3, G-ONE-START: a hull flew from System 7 into the galaxy; System 7's late keep-alive names the old path and
/// the galaxy's names the new one; then the hull's shard dies. Required, exact: the next sweep orders one start, and no
/// sweep orders another one while that launch is in flight. PREDICTED on today's code: FAILS (two starts in one sweep:
/// each of the two rows is wanted, and neither one holds a launch).
///
/// **Example.** The ship's computer crashes one second after the ship left System 7. One new computer starts for the
/// ship, never two that both believe that they run it.
#[test]
fn g_one_start_a_hull_that_moved_gets_one_new_shard() {
    let (mut rig, launcher) = armed();
    let (sky, home) = (galaxy(), system(7));
    let (old, new) = (hull_in(&home, 1), hull_in(&sky, 1));
    let boarding = [
        (&sky, DemandVerb::KeepAlive, 101),
        (&home, DemandVerb::KeepAlive, 101),
        (&old, DemandVerb::KeepAlive, 101),
    ];
    let _ = rig.tick(&boarding);
    let nodes = [&home, &old].map(|coord| {
        let node = launched(&rig, coord.path());
        rig.hold(coord.lowered(), node);
        node
    });
    rig.stand(1, nodes[0]);
    rig.cross(1, GALAXY);
    let _ = rig.tick(&[]);
    let _ = rig.tick(&[
        (&old, DemandVerb::KeepAlive, 103),
        (&new, DemandVerb::KeepAlive, 103),
    ]);
    let before = rig.rlm().spins_requested;
    launcher.crash(nodes[1]);
    let starts: Vec<u64> = (0..5)
        .map(|_| {
            let _ = rig.tick(&[]);
            rig.rlm().spins_requested - before
        })
        .collect();
    assert_eq!(
        starts, [1; 5],
        "[G-ONE-START] the starts so far, after each of the five sweeps that follow the crash (a launch in flight stands \
         for 6 ticks)"
    );
}

/// What one run of gate 4 shows after each tick: the paths of the hull's rows, and how many realms wait for their place.
type Seen = Vec<(Vec<RealmPath>, usize)>;

/// The cases of gates 4 and 7: System 7 (the shard 107) holds hull 1, whose own shard is 201; the shard 110 holds two
/// realms, Systems 10 and 11, as an anchor of a rig can; the crossings `at` their tick (from the first one of the run on),
/// and the realms that a demand names from a tick on. Returns what the ledger shows and the notes, tick by tick.
fn moves(
    hull_runs: bool,
    crossings: &[(usize, NodeId)],
    named: &[(usize, RealmCoord)],
    ticks: usize,
) -> (Seen, Vec<Vec<(NodeId, ExteriorMoved)>>) {
    let (mut rig, _) = armed();
    let (sky, home) = (galaxy(), system(7));
    let old = hull_in(&home, 1);
    for (n, node) in [(7, 107), (8, 108), (9, 109), (10, 110), (11, 110)] {
        rig.hold(system(n).lowered(), NodeId(node));
    }
    if hull_runs {
        rig.hold(hull(1), NodeId(201));
    }
    rig.stand(1, NodeId(107));
    let _ = rig.tick(&[
        (&sky, DemandVerb::KeepAlive, 101),
        (&home, DemandVerb::KeepAlive, 101),
        (&old, DemandVerb::KeepAlive, 101),
    ]);
    (0..ticks)
        .map(|tick| {
            for (_, node) in crossings.iter().filter(|(at, _)| *at == tick) {
                rig.cross(1, *node);
            }
            let at = rig.now + 1;
            let said: Vec<Said<'_>> = named
                .iter()
                .filter(|(from, _)| *from == tick)
                .map(|(_, coord)| (coord, DemandVerb::KeepAlive, at))
                .collect();
            let notes = rig.tick(&said);
            assert!(rig.one_row_each(), "(tick {tick}: one row, at its place)");
            ((rig.paths(hull(1)), rig.waiting()), notes)
        })
        .unzip()
}

/// ★ GATE 4, G-MOVE-WAITS: a crossing whose new place is not known in its tick waits, and it lands in the first tick in
/// which the directory and the ledger name the place. Required, exact, each case alone (the hull's row and the realms
/// that wait, tick by tick):
/// (i) the hull crosses into System 9 at tick 0, and the first demand that names System 9 comes at tick 3: the hull's row
///     moves at tick 3;
/// (ii) the hull's own shard is dead when the hull crosses into the galaxy: the row moves in the tick of the crossing;
/// (iii) the hull crosses into System 9 (no path) at tick 0 and on into System 8 (a path since tick 1) at tick 2: the row
///     moves to System 8 at tick 2, and the first demand of System 9 at tick 3 moves nothing;
/// (iv) a parked hull that no shard runs stands with System 7 (a grant): nothing waits, and no row is made;
/// (v) ★ ADDED after the review of F8-14a's code: the hull crosses at tick 0 to the shard that holds Systems 10 and 11, so
///     the directory names its new parent's shard and not which of the two realms is the parent. The new parent's
///     keep-alive names `System 11 / hull` at tick 2, and the row moves there at tick 2.
/// PREDICTED on today's code: (i) and (ii) FAIL (the move is dropped); (iii) and (iv) PASS. (v) on F8-14a's first text:
/// FAILS (two rows from tick 2 on, and the hull waits for ever).
///
/// **Example.** The orchestrator restarts, and a ship crosses into System 9 before System 9's computer said a word. When
/// it speaks, the ship's row goes there, and nothing holds System 7 awake any more.
#[test]
fn g_move_waits_a_crossing_lands_when_its_place_is_known() {
    let under = |n: u64| vec![hull_in(&system(n), 1).path().clone()];
    let sky = vec![hull_in(&galaxy(), 1).path().clone()];
    let (first, _) = moves(true, &[(0, NodeId(109))], &[(3, system(9))], 5);
    let (second, _) = moves(false, &[(0, GALAXY)], &[], 2);
    let (third, _) = moves(
        true,
        &[(0, NodeId(109)), (2, NodeId(108))],
        &[(1, system(8)), (3, system(9))],
        5,
    );
    let (mut parked, _) = armed();
    parked.hold(system(7).lowered(), NodeId(107));
    parked.stand(1, NodeId(107));
    let notes = parked.tick(&[(&system(7), DemandVerb::KeepAlive, 101)]);
    let fourth = (parked.paths(hull(1)), parked.waiting(), notes);
    let (fifth, _) = moves(
        true,
        &[(0, NodeId(110))],
        &[(2, hull_in(&system(11), 1))],
        4,
    );
    assert_eq!(
        (first, second, third, fourth, fifth),
        (
            vec![
                (under(7), 1),
                (under(7), 1),
                (under(7), 1),
                (under(9), 0),
                (under(9), 0)
            ],
            vec![(sky.clone(), 0), (sky, 0)],
            vec![
                (under(7), 1),
                (under(7), 1),
                (under(8), 0),
                (under(8), 0),
                (under(8), 0)
            ],
            (vec![], 0, vec![]),
            vec![(under(7), 1), (under(7), 1), (under(11), 0), (under(11), 0)]
        ),
        "[G-MOVE-WAITS] (i) to (v)"
    );
}

/// ★ GATE 5, G-MOVE-UNDER: a carrier (hull 1) with a small ship (hull 2) in its bay crosses from System 7 into System 8.
/// The small ship has a row, a launch in flight, a streak of two failed launches and a launch record. Required, exact: in
/// the tick of the commit all of it stands under System 8, and nothing under the carrier's old path; then the carrier and
/// the small ship stay awake, and System 7, which says `Empty`, is stopped. PREDICTED on today's code: FAILS (the small
/// ship's row, launch and streak stay under System 7).
///
/// **Example.** A carrier flies to the next star system with a small ship in its bay. Before the cure the small ship's
/// row kept the empty System 7 awake for as long as the small ship ran.
#[test]
fn g_move_under_everything_in_a_hull_moves_with_it() {
    let (mut rig, launcher) = armed();
    let (sky, home, there) = (galaxy(), system(7), system(8));
    let (old, new) = (hull_in(&home, 1), hull_in(&there, 1));
    let (small_old, small_new) = (hull_in(&old, 2), hull_in(&new, 2));
    let _ = rig.tick(&[
        (&sky, DemandVerb::KeepAlive, 101),
        (&home, DemandVerb::KeepAlive, 101),
        (&there, DemandVerb::KeepAlive, 101),
        (&old, DemandVerb::KeepAlive, 101),
    ]);
    let nodes = [&home, &there, &old].map(|coord| {
        let node = launched(&rig, coord.path());
        rig.hold(coord.lowered(), node);
        node
    });
    rig.stand(1, nodes[0]);
    rig.stand(2, nodes[2]);
    let _ = rig.tick(&[(&small_old, DemandVerb::KeepAlive, 102)]);
    let small = launched(&rig, small_old.path());
    let _ = rig
        .world
        .resource_mut::<RlmReconcilerRes>()
        .launches
        .fail_streak
        .insert(small_old.path().clone(), 2);
    rig.cross(1, nodes[1]);
    let _ = rig.tick(&[]);
    let under = |rig: &Rig| {
        let launches = &rig.rlm().launches;
        (
            [hull(1), hull(2)].map(|realm| rig.paths(realm)),
            launches.minted.keys().cloned().collect::<Vec<_>>(),
            launches.fail_streak.clone(),
            [nodes[2], small].map(|node| launcher.path_of(node)),
        )
    };
    let path = |coord: &RealmCoord| coord.path().clone();
    assert_eq!(
        under(&rig),
        (
            [vec![path(&new)], vec![path(&small_new)]],
            vec![path(&small_new)],
            BTreeMap::from([(path(&small_new), 2)]),
            [Some(path(&new)), Some(path(&small_new))]
        ),
        "[G-MOVE-UNDER] in the tick of the commit: the rows of the carrier and of the small ship, the launches in \
         flight, the streaks, and the launcher's records of the two shards"
    );
    rig.hold(hull(2), small);
    for _ in 0..100 {
        let at = rig.now + 1;
        let _ = rig.tick(&[
            (&sky, DemandVerb::KeepAlive, at),
            (&home, DemandVerb::Empty, at),
            (&there, DemandVerb::KeepAlive, at),
            (&new, DemandVerb::KeepAlive, at),
            (&small_old, DemandVerb::KeepAlive, at), // the small ship did not hear its new lineage yet
        ]);
    }
    assert_eq!(
        (launcher.live_nodes(), rig.one_row_each()),
        (BTreeSet::from([nodes[1], nodes[2], small]), true),
        "[G-MOVE-UNDER] (100 ticks later: the shards that run, all but System 7's; the harness's check)"
    );
}

/// The processes of a machine, which outlive the orchestrator's process, and the words that one life of the launcher has
/// not taken yet, which do not.
#[derive(Clone, Default)]
struct Processes {
    run: Arc<Mutex<BTreeSet<NodeId>>>,
    words: Arc<Mutex<Vec<LaunchWord>>>,
}

impl Processes {
    fn say(&self, word: LaunchWord) {
        self.words.lock().expect("one thread").push(word);
    }
}

impl LaunchBackend for Processes {
    fn mint_cookie(&self, node: NodeId) -> IncarnationCookie {
        IncarnationCookie(u128::from(node.0))
    }
    fn start(&self, spec: LaunchSpec) {
        let _ = self.run.lock().expect("one thread").insert(spec.node);
        self.say(LaunchWord::Runs {
            node: spec.node,
            pid: 9_000,
        });
    }
    fn stop(&self, node: NodeId) {
        let _ = self.run.lock().expect("one thread").remove(&node);
        self.say(LaunchWord::Ended {
            node,
            reason: "stopped".into(),
        });
    }
    fn take_words(&self) -> Vec<LaunchWord> {
        std::mem::take(&mut self.words.lock().expect("one thread"))
    }
    fn adopt(&self, recorded: &[LaunchIntent]) -> Found {
        let run = self.run.lock().expect("one thread");
        let judge = |record: &LaunchIntent| {
            if run.contains(&record.node) {
                Survivor::Lives
            } else {
                Survivor::Ended {
                    reason: "no process".into(),
                }
            }
        };
        Found {
            judged: recorded.iter().map(judge).collect(),
            strangers: vec![],
        }
    }
    fn forget(&self, _: NodeId) {}
    fn book_peer(&self, _: NodeId, _: std::net::SocketAddr) {}
}

/// One life of the launcher over its file and the machine's processes.
fn launcher_of(disk: &MemStore, processes: &Processes) -> SpawnCore<Processes> {
    let tuning = SpawnTuning {
        first_node: 1000,
        first_port: 42_000,
        port_limit: 65_536,
        bind_host: std::net::Ipv4Addr::LOCALHOST,
    };
    let of_this_life = Processes {
        run: Arc::clone(&processes.run),
        words: Arc::default(),
    };
    let file = LaunchStore::synchronous(Box::new(disk.clone()));
    SpawnCore::rehydrate(file, &mut MemStore::new(), of_this_life, tuning, vec![])
}

/// Where the orchestrator ends in a run of [`a_restart`].
#[derive(Clone, Copy, PartialEq)]
enum Ends {
    /// Right after the commit of the crossing: the launcher's file still names the hull's old place.
    AfterTheCommit,
    /// After the whole tick of the commit: the file names the new place, and the notes to the gateways wait in the
    /// orchestrator's memory for their links, so they go with it.
    AfterTheTick,
}

/// The run of gate 6: the orchestrator starts System 7's shard and the hull's, the hull's shard does not hold its key
/// yet, the hull crosses into the galaxy, and the orchestrator ends there (`ends`). A second hull stands parked in System
/// 7, and no shard runs it. The next life starts on the directory and the launcher's file as they stood, and the galaxy
/// says that the hull is wanted, at each of eight ticks. Returns the launches of the next life as the launcher's file
/// names them after its first tick, the starts that it ordered, and its notes, tick by tick.
fn a_restart(ends: Ends) -> (LaunchSeed, u64, Vec<Vec<(NodeId, ExteriorMoved)>>) {
    let (disk, processes) = (MemStore::new(), Processes::default());
    let launcher = launcher_of(&disk, &processes);
    let (sky, home) = (galaxy(), system(7));
    let (old, new) = (hull_in(&home, 1), hull_in(&sky, 1));
    let rlm = RlmReconcilerRes::new(short(), Box::new(launcher));
    let mut rig = Rig::new(rlm, DirectoryCore::new(DirectoryTuning::default()));
    let _ = rig.tick(&[
        (&sky, DemandVerb::KeepAlive, 101),
        (&home, DemandVerb::KeepAlive, 101),
        (&old, DemandVerb::KeepAlive, 101),
    ]);
    let node = launched(&rig, home.path());
    rig.hold(home.lowered(), node);
    rig.stand(1, node);
    rig.stand(2, node);
    let _ = rig.tick(&[]);
    if ends == Ends::AfterTheTick {
        rig.cross(1, GALAXY);
        assert_eq!(
            rig.tick(&[]),
            told(&new, GALAXY, 103),
            "(the notes that no gateway gets)"
        );
    } else {
        let fence = rig
            .dir()
            .head(exterior(1))
            .expect("the hull has a parent")
            .fence;
        let won = rig.dir().commit_cas(
            exterior(1),
            fence,
            AuthorityRef::Shard(GALAXY),
            UniverseTick(103),
        );
        assert_eq!(
            won,
            CasOutcome::Won {
                new_fence: fence.next()
            },
            "(the crossing commits, and the orchestrator ends)"
        );
    }
    let records: Vec<_> = rig
        .dir()
        .entries()
        .map(|(key, record)| (*key, *record))
        .collect();

    let launcher = launcher_of(&disk, &processes);
    let seed = launcher.launch_ledger_seed();
    let rlm = RlmReconcilerRes::with_launch_seed(short(), Box::new(launcher), seed);
    let dir = DirectoryCore::restore(DirectoryTuning::default(), records, Fence(1));
    let mut rig = Rig::new(rlm, dir);
    rig.now = 103;
    let mut after_one = LaunchSeed::new();
    let notes = (0..8)
        .map(|tick| {
            let at = rig.now + 1;
            let notes = rig.tick(&[
                (&sky, DemandVerb::KeepAlive, at),
                (&new, DemandVerb::KeepAlive, at),
            ]);
            if tick == 0 {
                after_one = launcher_of(&disk, &processes).launch_ledger_seed();
            }
            notes
        })
        .collect();
    (after_one, rig.rlm().spins_requested, notes)
}

/// ★ GATE 6, G-MOVE-BOOT: the orchestrator ends between the commit of a crossing and the write of the hull's launch
/// record, and starts again on what its disks held; the hull's shard was started one tick before, so it has no key yet.
/// Required, exact: after the first tick the launcher's file names the hull's shard under the galaxy, and the next life
/// orders no start of the hull although the galaxy wants it. PREDICTED on today's code: FAILS (the record stays under
/// System 7, and the sweep orders a second start under the galaxy).
///
/// **Example.** The power fails in the tick in which a ship leaves System 7. After the restart the ship has one computer.
#[test]
fn g_move_boot_a_restart_after_the_commit_moves_the_launch_record_and_starts_nothing() {
    let (records, starts, _) = a_restart(Ends::AfterTheCommit);
    let launched_at = |node: u64, at: u64| BTreeMap::from([(NodeId(node), UniverseTick(at))]);
    assert_eq!(
        (records, starts),
        (
            LaunchSeed::from([
                (system(7).path().clone(), launched_at(1000, 101)),
                (hull_in(&galaxy(), 1).path().clone(), launched_at(1001, 101)),
            ]),
            0
        ),
        "[G-MOVE-BOOT] (the launcher's file after the first tick of the next life; the starts that it ordered in 8 ticks)"
    );
}

/// ★ GATE 6 (b), G-MOVE-BOOT (ADDED after the review of F8-14a's code, written before its run): the orchestrator and the
/// galaxy's shard end together, right after the tick in which the hull crossed into the galaxy. The hull's shard still
/// boots, so it holds no key; its launch record stands under the galaxy. In the next life the galaxy's realm key is gone
/// (the reaper took it from the dead shard) and the hull's exterior key still names that dead shard (a live hand-over owns
/// it), so the directory names no place for the hull. System 7 did not hear yet that the hull left, and it says for eight
/// ticks that `System 7 / hull` is wanted. Required, exact: the hull's one row stands where its launch record stands, and
/// no second shard of the hull starts. PREDICTED on F8-14a's first text: FAILS (a row under System 7, and a second start).
///
/// **Example.** The power fails in one half of the machine room as a ship leaves System 7. The ship's computer still
/// starts, and it stays the ship's only one.
#[test]
fn g_move_boot_b_a_statement_with_no_place_goes_where_the_launch_record_stands() {
    let (disk, processes) = (MemStore::new(), Processes::default());
    let (home, new) = (system(7), hull_in(&galaxy(), 1));
    let first_life = launcher_of(&disk, &processes);
    let mut rlm = RlmReconcilerRes::new(short(), Box::new(first_life));
    for coord in [&home, &new] {
        rlm.ledger
            .record_demand(coord, DemandVerb::KeepAlive, UniverseTick(101), Fence(1));
    }
    let mut rig = Rig::new(rlm, DirectoryCore::new(DirectoryTuning::default()));
    for _ in 0..2 {
        let _ = rig.tick(&[]); // both starts are ordered, and their processes run
    }

    let launcher = launcher_of(&disk, &processes);
    let seed = launcher.launch_ledger_seed();
    let [own, of_home] = [&new, &home].map(|coord| seed[coord.path()].clone());
    assert_eq!([own.len(), of_home.len()], [1, 1], "(one shard of each)");
    let rlm = RlmReconcilerRes::with_launch_seed(short(), Box::new(launcher), seed);
    let mut rig = Rig::new(rlm, DirectoryCore::new(DirectoryTuning::default()));
    for node in of_home.keys() {
        rig.hold(home.lowered(), *node);
    }
    rig.stand(1, GALAXY);
    let gone = DirectoryKey::Realm(galaxy().lowered());
    assert_eq!(
        rig.dir().revoke(gone, Fence(1)),
        RevokeOutcome::Revoked,
        "(the dead galaxy's key)"
    );
    for _ in 0..8 {
        let at = rig.now + 1;
        let _ = rig.tick(&[
            (&home, DemandVerb::KeepAlive, at),
            (&hull_in(&home, 1), DemandVerb::KeepAlive, at),
        ]);
    }
    let launched: LaunchSeed = launcher_of(&disk, &processes)
        .launch_ledger_seed()
        .into_iter()
        .filter(|(path, _)| path.realm_id() == Some(hull(1)))
        .collect();
    assert_eq!(
        (rig.paths(hull(1)), launched),
        (
            vec![new.path().clone()],
            BTreeMap::from([(new.path().clone(), own)])
        ),
        "[G-MOVE-BOOT (b)] (the hull's rows; the launch records of the hull)"
    );
}

/// ★ GATE 7, G-MOVE-NOTE: the runs of gates 4 and 6, with two gateways that hold a session each. Required, exact: each
/// gateway hears each move once, in the tick in which it lands, with the hull's new lineage, the shard that holds its
/// exterior key and THE TICK OF THE CHANGE (a gateway refuses a note that is older than the one it holds): (i) at tick 3
/// with tick 0's stamp; (ii) at tick 0; (iii) System 8's at tick 2, and never one for System 9; the restart: one in the
/// first tick of the next life. PREDICTED on today's code: FAILS ((i), (ii) and the restart tell nobody).
///
/// ★ ADDED after the review of F8-14a's code, written before its run: (v) of gate 4 (a shard that holds two realms): at
/// tick 2 with tick 0's stamp; and THE RESTART AFTER THE WHOLE TICK, where the notes went with the orchestrator's memory:
/// one in the first tick of the next life, with that tick's stamp, for the hull that runs, and none for the parked one.
/// PREDICTED on F8-14a's first text: both FAIL (nobody is told, so the pilot's picture stands in System 7 until the hull
/// crosses again).
///
/// **Example.** A pilot flies a ship into System 9 one second after the orchestrator's restart. The pilot's gateway hears
/// "the ship stands in System 9" as soon as System 9 has a name, and it hears that once.
#[test]
fn g_move_note_each_gateway_hears_each_move_once_when_it_lands() {
    let stamp = 102; // the first tick of a run of `moves`
    let (_, first) = moves(true, &[(0, NodeId(109))], &[(3, system(9))], 5);
    let (_, second) = moves(false, &[(0, GALAXY)], &[], 2);
    let (_, third) = moves(
        true,
        &[(0, NodeId(109)), (2, NodeId(108))],
        &[(1, system(8)), (3, system(9))],
        5,
    );
    let (_, fifth) = moves(
        true,
        &[(0, NodeId(110))],
        &[(2, hull_in(&system(11), 1))],
        4,
    );
    let boots = [Ends::AfterTheCommit, Ends::AfterTheTick].map(|ends| a_restart(ends).2);
    let at = |n: u64| hull_in(&system(n), 1);
    let sky = hull_in(&galaxy(), 1);
    let quiet = Vec::new;
    assert_eq!(
        (first, second, third, fifth),
        (
            vec![
                quiet(),
                quiet(),
                quiet(),
                told(&at(9), NodeId(109), stamp),
                quiet()
            ],
            vec![told(&sky, GALAXY, stamp), quiet()],
            vec![
                quiet(),
                quiet(),
                told(&at(8), NodeId(108), stamp + 2),
                quiet(),
                quiet()
            ],
            vec![quiet(), quiet(), told(&at(11), NodeId(110), stamp), quiet()],
        ),
        "[G-MOVE-NOTE] (i), (ii), (iii) and (v), tick by tick"
    );
    let mut after_boot = vec![told(&sky, GALAXY, 104)];
    after_boot.extend(vec![quiet(); 7]);
    assert_eq!(
        boots,
        [after_boot.clone(), after_boot],
        "[G-MOVE-NOTE] after a restart: the orchestrator ended after the commit, and after the whole tick"
    );
}

/// What stands at the launcher and in the realm manager for the hulls 1 and 2: their rows, the launches in flight, the
/// streaks, and the launcher's record of each node of `nodes`.
type Standing = (
    [Vec<RealmPath>; 2],
    LaunchSeed,
    BTreeMap<RealmPath, u32>,
    Vec<Option<RealmPath>>,
);

fn standing(rig: &Rig, launcher: &MemSpawner, nodes: &[NodeId]) -> Standing {
    let launches = &rig.rlm().launches;
    (
        [hull(1), hull(2)].map(|realm| rig.paths(realm)),
        launches.minted.clone(),
        launches.fail_streak.clone(),
        nodes.iter().map(|node| launcher.path_of(*node)).collect(),
    )
}

/// ★ GATE 12, G-MOVE-TOGETHER (ADDED after the review of F8-14a's code, which found the code right and no gate for it;
/// written before its run). Required, exact:
/// (a) a carrier flies from System 7 to System 8, and in the same tick the small ship leaves the carrier's bay into System
///     7; both have a row, a launch in flight and a streak. After that tick all of it stands at `System 8 / carrier` and at
///     `System 7 / small ship`, and each gateway hears both. For each order of the two keys (the carrier is hull 1, or
///     hull 2), because the moves of a tick land in the order of the keys;
/// (b) a file of an older build names two shards of one hull, at two paths, each with a streak: after the first tick both
///     launches stand at the hull's place, the longer streak stays, and nothing starts.
/// PREDICTED on F8-14a's first text: PASSES.
///
/// **Example.** A fighter leaves the bay of its carrier in the same twentieth of a second in which the carrier jumps to
/// the next star system. The fighter stays in System 7, and the carrier is in System 8.
#[test]
fn g_move_together_a_carrier_and_the_ship_that_leaves_it_land_in_one_tick() {
    let (sky, home, there) = (galaxy(), system(7), system(8));
    let path = |coord: &RealmCoord| coord.path().clone();
    for (carrier, small) in [(1u64, 2u64), (2, 1)] {
        let (mut rig, launcher) = armed();
        let bay = hull_in(&home, carrier);
        rig.hold(home.lowered(), NodeId(107));
        rig.hold(there.lowered(), NodeId(108));
        rig.hold(hull(carrier), NodeId(201));
        rig.stand(carrier, NodeId(107));
        rig.stand(small, NodeId(201));
        // The carrier's shard ended: a new one starts, and it does not hold the carrier's key yet.
        let key = DirectoryKey::Realm(hull(carrier));
        let _ = rig.tick(&[
            (&sky, DemandVerb::KeepAlive, 101),
            (&home, DemandVerb::KeepAlive, 101),
            (&there, DemandVerb::KeepAlive, 101),
            (&bay, DemandVerb::KeepAlive, 101),
            (&hull_in(&bay, small), DemandVerb::KeepAlive, 101),
        ]);
        let second = launched(&rig, hull_in(&bay, small).path());
        assert_eq!(rig.dir().revoke(key, Fence(1)), RevokeOutcome::Revoked);
        let _ = rig.tick(&[]);
        let first = launched(&rig, bay.path());
        {
            let mut rlm = rig.world.resource_mut::<RlmReconcilerRes>();
            let streaks = &mut rlm.launches.fail_streak;
            let _ = streaks.insert(path(&bay), 2);
            let _ = streaks.insert(path(&hull_in(&bay, small)), 1);
        }
        rig.cross(carrier, NodeId(108));
        rig.cross(small, NodeId(107));
        let notes = rig.tick(&[]);
        let (new, out) = (hull_in(&there, carrier), hull_in(&home, small));
        let mut both = [
            (carrier, told(&new, NodeId(108), 103)),
            (small, told(&out, NodeId(107), 103)),
        ];
        both.sort_by_key(|(n, _)| *n); // the moves of a tick are told in the order of the keys
        let rows = [1, 2].map(|n| vec![if n == carrier { path(&new) } else { path(&out) }]);
        assert_eq!(
            (standing(&rig, &launcher, &[first, second]), notes),
            (
                (
                    rows,
                    LaunchSeed::from([
                        (path(&new), BTreeMap::from([(first, UniverseTick(102))])),
                        (path(&out), BTreeMap::from([(second, UniverseTick(101))])),
                    ]),
                    BTreeMap::from([(path(&new), 2), (path(&out), 1)]),
                    vec![Some(path(&new)), Some(path(&out))]
                ),
                both.into_iter().flat_map(|(_, notes)| notes).collect()
            ),
            "[G-MOVE-TOGETHER (a)] (the carrier is hull {carrier}: the rows of the hulls 1 and 2, the launches in \
             flight, the streaks, the launcher's records; the notes)"
        );
        assert_eq!(rig.waiting(), 0, "(no realm waits for its place)");
    }

    let (old, new) = (hull_in(&home, 1), hull_in(&sky, 1));
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
    let nodes = [&old, &new].map(|coord| {
        launcher
            .spawn_realm(coord, UniverseTick(1))
            .expect("a shard")
    });
    let at_one = |node: NodeId| BTreeMap::from([(node, UniverseTick(1))]);
    let seed = LaunchSeed::from([
        (path(&old), at_one(nodes[0])),
        (path(&new), at_one(nodes[1])),
    ]);
    let mut rlm = RlmReconcilerRes::with_launch_seed(short(), Box::new(launcher.clone()), seed);
    let _ = rlm.launches.fail_streak.insert(path(&old), 3);
    let _ = rlm.launches.fail_streak.insert(path(&new), 1);
    let mut rig = Rig::new(rlm, DirectoryCore::new(DirectoryTuning::default()));
    rig.stand(1, GALAXY);
    let _ = rig.tick(&[
        (&sky, DemandVerb::KeepAlive, 101),
        (&new, DemandVerb::KeepAlive, 101),
    ]);
    let launches = &rig.rlm().launches;
    assert_eq!(
        (
            launches.minted[new.path()].keys().copied().collect(),
            launches.minted.len(),
            launches.fail_streak.clone(),
            nodes.map(|node| launcher.path_of(node)),
            rig.rlm().spins_requested
        ),
        (
            BTreeSet::from(nodes),
            1,
            BTreeMap::from([(path(&new), 3)]),
            [Some(path(&new)), Some(path(&new))],
            0
        ),
        "[G-MOVE-TOGETHER (b)] (the hull's launches in flight, the paths with a launch, the streaks, the launcher's \
         records, the starts)"
    );
}

/// ★ GATE 14, G-STREAK-GOES (ADDED with the cures of the review of F8-14a's code, written before its run): each launch of
/// a hull dies before it registers, and after a while nothing wants the hull any more. Required, exact: after no tick a
/// streak of failed launches stands without a row of its realm; at the end neither one stands; and when the hull crosses
/// after that, the harness's check holds. PREDICTED without the streak's end in the sweep: FAILS (the streak stays for
/// ever, at a path that the hull leaves with its next crossing).
///
/// **Example.** A ship's computer fails three times, and the pilot logs out. The list forgets the ship's three failures
/// with the ship's row, so a pilot who comes back a day later waits for no old failure.
#[test]
fn g_streak_goes_with_the_row_of_its_realm() {
    let (mut rig, launcher) = armed();
    let (sky, home) = (galaxy(), system(7));
    let old = hull_in(&home, 1);
    rig.hold(home.lowered(), NodeId(107));
    rig.stand(1, NodeId(107));
    let (mut streaks, mut alone) = (0, 0);
    for tick in 0..80 {
        let at = rig.now + 1;
        let parents: [Said<'_>; 2] = [
            (&sky, DemandVerb::KeepAlive, at),
            (&home, DemandVerb::KeepAlive, at),
        ];
        let wanted: [Said<'_>; 1] = [(&old, DemandVerb::KeepAlive, at)];
        let said = [&parents[..], &wanted[..usize::from(tick < 30)]].concat();
        let _ = rig.tick(&said);
        for node in launcher.live_nodes() {
            launcher.crash(node); // the hull's computer ends before it registers
        }
        let launches = &rig.rlm().launches;
        streaks += launches.fail_streak.len();
        let rows = rig.rlm().ledger();
        let rowless = launches
            .fail_streak
            .keys()
            .filter(|path| rows.get(path).is_none());
        alone += rowless.count();
    }
    rig.cross(1, GALAXY);
    let _ = rig.tick(&[]);
    assert_eq!(
        (
            streaks > 0,
            alone,
            rig.rows(hull(1)),
            rig.rlm().launches.fail_streak.len(),
            rig.one_row_each()
        ),
        (true, 0, vec![], 0, true),
        "[G-STREAK-GOES] (a streak stood; the ticks in which one stood without its row; the hull's rows and the streaks \
         at the end; the harness's check after the crossing)"
    );
}

/// ★ GATE 10, G-MOVE-COST (a timing reading, with the tolerance of the step 1 plan's §3.115 item 4): `rows` rows (a
/// tenth of them star systems, the others hulls in them), a tenth of the hulls with a launch record, and 100 hulls that
/// cross from one star system into another one in one tick. The parts: the settling of the 100 moves, and the settling of
/// a quiet tick. THE TOLERANCE, stated before the run: at most 20 µs for each move at 10 000 rows, and at most twice the
/// cost at 1 000 rows; a quiet tick under 1 µs.
///
/// ★ EXTENDED after the review of F8-14a's code: each of the 100 hulls has a small ship in its bay (one row under it),
/// and 50 of those small ships have a launch in flight and a streak, so the pass over the launches is in the time.
///
/// ★ CORRECTED after its first runs, which FAILED AS WRITTEN (3.9 µs a move at 1 000 rows and 16.5 at 10 000; 1.2 µs a
/// quiet tick), by two faults of the reading; the tolerance stands. (1) It read the launcher of the test rigs, which
/// passes over all its records for each move (90 against 900 of them); now it reads the launcher of the game over a store
/// in memory. (2) The time of the quiet tick held the release of the 100 notes of the tick before it; now the notes go
/// first, and the reading is the mean of 1 000 quiet ticks.
///
/// `cargo test --release -p vd-node --lib g_move_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_move_cost_a_move_costs_its_own_rows() {
    let median = |mut at: Vec<f64>| {
        at.sort_by(f64::total_cmp);
        at[at.len() / 2]
    };
    let cost = |rows: u64| {
        let systems = rows / 10;
        let launcher = launcher_of(&MemStore::new(), &Processes::default());
        let mut rlm = RlmReconcilerRes::new(short(), Box::new(launcher));
        let mut dir = DirectoryCore::new(DirectoryTuning::default());
        let grant = |dir: &mut DirectoryCore, key: DirectoryKey, node: u64| {
            let shard = AuthorityRef::Shard(NodeId(node));
            let _ = dir.grant(key, shard, Fence(1), UniverseTick(0));
        };
        for n in 0..systems {
            grant(
                &mut dir,
                DirectoryKey::Realm(system(n).lowered()),
                1_000 + n,
            );
            rlm.ledger
                .record_demand(&system(n), DemandVerb::KeepAlive, UniverseTick(1), Fence(1));
        }
        for n in 0..rows - systems {
            let coord = hull_in(&system(n % systems), n);
            grant(&mut dir, exterior(n), 1_000 + n % systems);
            rlm.ledger
                .record_demand(&coord, DemandVerb::KeepAlive, UniverseTick(1), Fence(1));
            if n % 10 == 0 {
                let _ = rlm.spawner.spawn_realm(&coord, UniverseTick(1));
            }
        }
        for n in 0..100 {
            let coord = hull_in(&hull_in(&system(n % systems), n), 1_000_000 + n);
            grant(&mut dir, DirectoryKey::Realm(hull(n)), 500_000 + n);
            grant(&mut dir, exterior(1_000_000 + n), 500_000 + n);
            rlm.ledger
                .record_demand(&coord, DemandVerb::KeepAlive, UniverseTick(1), Fence(1));
            if n % 2 == 0 {
                rlm.exec_spinup(&coord, UniverseTick(1));
                let _ = rlm.launches.fail_streak.insert(coord.path().clone(), 1);
            }
        }
        let _ = rlm.settle_moves(&mut dir, UniverseTick(1));
        let mut moved_us = Vec::new();
        let mut quiet_us = Vec::new();
        for round in 1..=21u64 {
            for n in 0..100 {
                let fence = dir.head(exterior(n)).expect("a parent").fence;
                let to = AuthorityRef::Shard(NodeId(1_000 + (n + round) % systems));
                let _ = dir.commit_cas(exterior(n), fence, to, UniverseTick(round));
            }
            let mut told = Vec::new();
            moved_us.push(
                super::tests::wall_ms(|| {
                    told = rlm.settle_moves(&mut dir, UniverseTick(round));
                    let _ = rlm.end_tick(); // the launch records' commit (F8-14b: at the end of the tick)
                }) * 10.0,
            );
            assert_eq!(told.len(), 100, "(each hull moved)");
            drop(told);
            quiet_us.push(super::tests::wall_ms(|| {
                for _ in 0..1_000 {
                    let _ = rlm.settle_moves(&mut dir, UniverseTick(round));
                }
            }));
        }
        (median(moved_us), median(quiet_us))
    };
    let (few, many) = (cost(1_000), cost(10_000));
    println!(
        "  reading [G-MOVE-COST]: µs a move at 1 000 rows {:.3} and at 10 000 rows {:.3}; µs a quiet tick {:.3} and \
         {:.3}",
        few.0, many.0, few.1, many.1
    );
    assert_eq!(
        (many.0 <= 20.0, many.0 <= 2.0 * few.0, many.1 < 1.0),
        (true, true, true),
        "[G-MOVE-COST] (at most 20 µs a move; at most twice the cost at 1 000 rows; a quiet tick under 1 µs)"
    );
}
