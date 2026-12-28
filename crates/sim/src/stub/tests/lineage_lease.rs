//! ★ F8-5, N7's CURE AT ONE SHARD (ruling PH69; the step 1 plan's §3.99 item 6). A realm that newly holds a child's lease
//! owes the child its lineage and reads the child's realm head (part (a)); the realm's own lease states the lineage to
//! each owed child whose node it knows (part (a2)); only a statement whose coord names this realm as the child's parent
//! pays the debt (part (b)); a misrouted live bit of an owed child reads the child's head again (part (c)); a realm that
//! applies a lineage states its reach again to its new parent (part (d)). Each gate runs on a star system's and a
//! planet's shard kind (HR4), and each reads only messages and counters that the code before F8-5 has, so its red run
//! is real. Each prediction was written before its run (§3.99 item 6).
//!
//! Example: System 7's computer starts again just after a ship flew back into System 7 from the galaxy. Its new life
//! plants the ship again from its file and takes the ship's lease; at that lease it tells the ship "you are in System
//! 7", so the ship's drives name System 7 again, and the pilot's stick moves the ship.

use super::containment::lineage_statements;
use super::kinds::{re_homed_hull, restarted, ship_head};
use super::*;

/// The node of the hull's own realm (its shard), as the directory names it.
const HULL_NODE: NodeId = NodeId(77);

/// Another shard: the one that a head names where it does not name this shard.
const ELSEWHERE: NodeId = NodeId(66);

/// The node of the realm's parent, in G-REACH-AT-APPLY (the child's side).
const UP: NodeId = NodeId(40);

/// The directory's head of `realm`: held by `node` at `fence`, with no lock.
fn realm_head_of(realm: RealmId, node: NodeId, fence: u64) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Realm(realm),
            record: Some(vd_wire::seams::directory::OwnerRecord {
                authority: AuthorityRef::Shard(node),
                fence: Fence(fence),
                lease_expires: UniverseTick(1_000),
                in_transfer: None,
            }),
        }),
    )
}

/// How many reads of `realm`'s realm head the shard sent the orchestrator.
fn head_reads(sent: &[(NodeId, MsgClass, Vec<u8>)], realm: RealmId) -> usize {
    let read = InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Realm(realm),
    });
    to_orch(sent).iter().filter(|flow| **flow == read).count()
}

/// The lineage statements that the shard sent: their node, coord and fence.
fn statements(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<(NodeId, RealmCoord, Fence)> {
    lineage_statements(sent)
        .into_iter()
        .map(|(to, ls)| (to, ls.child, ls.parent_fence))
        .collect()
}

/// The hull's coord under this realm: the coord that a statement of this realm names.
fn coord_here(hull: RealmId) -> RealmCoord {
    config().own_coord.child(level_of(hull))
}

/// The hull's coord under another parent (System 77): the coord of a hull that did not hear this realm.
fn coord_elsewhere(hull: RealmId) -> RealmCoord {
    child_coord_of(PARENT_REALM, hull)
}

/// What the hull's realm states that it IS, from the hull's node, under `coord`.
fn facts_from(coord: RealmCoord) -> Inbound {
    facts_of(HULL_NODE, coord)
}

/// What a small ship's realm states that it IS, from its `node`, under `coord`.
fn facts_of(node: NodeId, coord: RealmCoord) -> Inbound {
    wire_msg(
        node,
        MsgClass::Saga,
        &InterShardFlow::ChildFacts(vd_wire::intershard::ChildFacts {
            child: coord,
            child_fence: Fence(1),
            at: UniverseTick(1),
            mass_g: 50_000_000,
            cross_section_mm2: 12_000_000,
            drag_micro: 820_000,
            declared: vd_wire::intershard::DeclaredStates::default(),
        }),
    )
}

/// How far the hull's realm states that it is seen, from the hull's node, under `coord`.
fn reach_from(coord: RealmCoord) -> Inbound {
    reach_of(HULL_NODE, coord)
}

/// How far a small ship's realm states that it is seen, from its `node`, under `coord`.
fn reach_of(node: NodeId, coord: RealmCoord) -> Inbound {
    wire_msg(
        node,
        MsgClass::Saga,
        &InterShardFlow::ReachStated(vd_wire::intershard::ReachStated {
            child: coord,
            child_fence: Fence(1),
            at: UniverseTick(1),
            size_reach_m: 20,
            light_reach_m: 20,
        }),
    )
}

/// The hull realm's live bit (it holds occupants), from the hull's node, under `coord`.
fn live_from(coord: RealmCoord) -> Inbound {
    wire_msg(
        HULL_NODE,
        MsgClass::SignalDelta,
        &InterShardFlow::ChildLive(vd_wire::intershard::ChildLive {
            child: coord,
            fence: Fence(1),
            at: UniverseTick(1),
        }),
    )
}

/// This realm owes the hull its lineage (as an adoption makes it owe).
fn owe(rig: &mut Rig, hull: RealmId) {
    crate::stub::lineage::lineage_owed(
        hull,
        &mut rig
            .world
            .resource_mut::<crate::stub::lineage::LineageOwed>(),
    );
}

/// The hull's lease at this shard.
fn lease_of(rig: &Rig, hull: RealmId) -> Option<Fence> {
    rig.world
        .resource::<ExteriorAuthority>()
        .0
        .get(&hull)
        .copied()
}

/// One run of G-LINEAGE-AT-LEASE on a shard of the kind `kind`.
fn at_lease_run(kind: NodeKind, name: &str) {
    let (hull, entity) = re_homed_hull();
    // (i) The realm holds its own lease; the hull's `Ship` head that names this shard gives the lease, and the shard
    // reads the hull's realm head once.
    let mut rig = restarted(kind, hull, None, true, None);
    let _ = rig.tick(vec![]);
    let sent = rig.tick(vec![ship_head(entity, Some(SHARD), 7, false)]);
    assert_eq!(
        (lease_of(&rig, hull), head_reads(&sent, hull)),
        (Some(Fence(7)), 1),
        "{name} (i): a lease newly given reads the hull's realm head once"
    );
    // (ii) The reply names the hull's node: one statement to it, this realm's coord plus the hull's level, at this
    // realm's fence.
    let sent = rig.tick(vec![realm_head_of(hull, HULL_NODE, 2)]);
    assert_eq!(
        statements(&sent),
        vec![(HULL_NODE, coord_here(hull), Fence(1))],
        "{name} (ii): the reply states the lineage to the hull's node"
    );
    // (iii) A second `Ship` head that names this shard: the lease was held before it, so no second read.
    let sent = rig.tick(vec![ship_head(entity, Some(SHARD), 7, false)]);
    assert_eq!(
        head_reads(&sent, hull),
        0,
        "{name} (iii): a lease held before the head reads nothing"
    );
    // (iv) On a second rig a `Ship` head names another node: no lease and no read.
    let mut rig = restarted(kind, hull, None, true, None);
    let _ = rig.tick(vec![]);
    let sent = rig.tick(vec![ship_head(entity, Some(ELSEWHERE), 7, false)]);
    assert_eq!(
        (lease_of(&rig, hull), head_reads(&sent, hull)),
        (None, 0),
        "{name} (iv): a head of another node gives no lease and reads nothing"
    );
    // (v) On a third rig the realm holds no lease of its own: the `Ship` head gives the lease and the read goes; the
    // reply sends no statement (no fence of the realm); the realm head that gives this realm its lease then states the
    // lineage once.
    let mut rig = restarted(kind, hull, None, false, None);
    let _ = rig.tick(vec![]);
    let sent = rig.tick(vec![ship_head(entity, Some(SHARD), 7, false)]);
    let read = head_reads(&sent, hull);
    let sent = rig.tick(vec![realm_head_of(hull, HULL_NODE, 2)]);
    let before = statements(&sent);
    let sent = rig.tick(vec![realm_head_of(config().realm, SHARD, 1)]);
    assert_eq!(
        (read, before, statements(&sent)),
        (1, vec![], vec![(HULL_NODE, coord_here(hull), Fence(1))]),
        "{name} (v): the realm's own lease states the lineage to the owed hull"
    );
}

/// ★ G-LINEAGE-AT-LEASE (§3.99 item 6; parts (a) and (a2)): a lease newly given owes the hull its lineage and reads the
/// hull's realm head; the reply states the lineage; a lease held before the head reads nothing; a head of another node
/// gives nothing; a realm with no lease of its own states the lineage at its own lease. Predicted on `1b5e51e4`: FAILS
/// at (i) (no read). On a star system's and a planet's shard kind.
#[test]
fn g_lineage_at_lease_a_lease_newly_given_owes_the_lineage_on_two_shard_kinds() {
    at_lease_run(system_kind(), "system");
    at_lease_run(planet_kind(), "planet");
}

/// A rig of `kind` that holds its realm and the hull's lease, owes the hull its lineage, and knows the hull's node (the
/// reply that teaches it also states the lineage once).
fn owed_rig(kind: NodeKind) -> (Rig, RealmId) {
    let (hull, _) = re_homed_hull();
    let mut rig = restarted(kind, hull, None, true, Some(Fence(7)));
    owe(&mut rig, hull);
    let _ = rig.tick(vec![realm_head_of(hull, HULL_NODE, 2)]);
    (rig, hull)
}

/// How many statements the next read of the hull's realm head sends: 1 while the debt stands, 0 after it is paid.
fn stated_at_next_read(rig: &mut Rig, hull: RealmId) -> usize {
    let sent = rig.tick(vec![realm_head_of(hull, HULL_NODE, 2)]);
    statements(&sent).len()
}

/// One run of G-LINEAGE-PAID-BY-ME on a shard of the kind `kind`.
fn paid_run(kind: NodeKind, name: &str) {
    let (mut rig, hull) = owed_rig(kind);
    let _ = rig.tick(vec![facts_from(coord_elsewhere(hull))]);
    let after_facts = stated_at_next_read(&mut rig, hull);
    let _ = rig.tick(vec![reach_from(coord_elsewhere(hull))]);
    let after_reach = stated_at_next_read(&mut rig, hull);
    let _ = rig.tick(vec![facts_from(coord_here(hull))]);
    let after_my_facts = stated_at_next_read(&mut rig, hull);
    let _ = rig.tick(vec![reach_from(coord_here(hull))]);
    let after_my_reach = stated_at_next_read(&mut rig, hull);
    assert_eq!(
        (after_facts, after_reach, after_my_facts, after_my_reach),
        (1, 1, 1, 0),
        "{name}: facts and a reach that name another parent leave the debt, facts that name this realm leave it too, \
         and the reach that names this realm pays it"
    );
}

/// ★ G-LINEAGE-PAID-BY-ME (§3.99 item 6; part (b)): only a statement whose coord names this realm as the hull's parent
/// pays the debt. Predicted on `1b5e51e4`: FAILS (the misrouted facts pay). On a star system's and a planet's shard kind.
///
/// ★ RESTATED by F8-16c's rule B-4 (ii) (the step 1 plan's §3.125): the hull's facts pay nothing any more, also where they
/// name this realm. The reach that this realm takes pays, and each child says one.
#[test]
fn g_lineage_paid_by_me_only_a_statement_that_names_this_realm_pays_on_two_shard_kinds() {
    paid_run(system_kind(), "system");
    paid_run(planet_kind(), "planet");
}

/// One run of G-LINEAGE-MISROUTE-READ on a shard of the kind `kind`.
fn misroute_run(kind: NodeKind, name: &str) {
    let (mut rig, hull) = owed_rig(kind);
    // (1) An owed hull's live bit names another parent: one read of the hull's realm head.
    let sent = rig.tick(vec![live_from(coord_elsewhere(hull))]);
    let owed = head_reads(&sent, hull);
    // (2) An owed hull's live bit that names this realm is received, and reads nothing by part (c).
    let sent = rig.tick(vec![live_from(coord_here(hull))]);
    let mine = head_reads(&sent, hull);
    // (3) After the debt is paid, the misrouted bit reads nothing.
    crate::stub::lineage::lineage_heard(
        hull,
        &mut rig
            .world
            .resource_mut::<crate::stub::lineage::LineageOwed>(),
    );
    let sent = rig.tick(vec![live_from(coord_elsewhere(hull))]);
    let paid = head_reads(&sent, hull);
    assert_eq!(
        (owed, mine, paid),
        (1, 0, 0),
        "{name}: only a misrouted live bit of an owed hull reads its head"
    );
}

/// ★ G-LINEAGE-MISROUTE-READ (§3.99 item 6; part (c)): a misrouted live bit of an owed hull reads the hull's realm head,
/// so a lost statement is stated again. Predicted on `1b5e51e4`: FAILS at (1) (no read). On a star system's and a
/// planet's shard kind.
#[test]
fn g_lineage_misroute_read_a_misrouted_live_bit_of_an_owed_child_reads_its_head_on_two_shard_kinds()
{
    misroute_run(system_kind(), "system");
    misroute_run(planet_kind(), "planet");
}

/// The retry interval and the max self-fence grace of G-LINEAGE-CADENCE (ticks).
const CADENCE: u64 = 4;
const CADENCE_GRACE: u64 = 100;

/// The local tick of the first reply about the hull's head in G-LINEAGE-CADENCE.
const FIRST_REPLY_AT: u64 = 10;

/// The run of G-LINEAGE-CADENCE (ticks from the first reply), and the ticks of its three events.
const REPLIES_TO: u64 = 400;
const MISROUTED_AT: u64 = 130;
const MOVED_AT: u64 = 72;
const HEARD_AT: u64 = 62;

/// A shard of `kind` that owes the hull its lineage, at the retry interval [`CADENCE`] and the max grace
/// [`CADENCE_GRACE`]. No reply about the hull's head came yet.
fn cadence_rig(kind: NodeKind) -> (Rig, RealmId) {
    let (hull, _) = re_homed_hull();
    let mut rig = restarted(kind, hull, None, true, Some(Fence(7)));
    {
        let mut cfg = rig.world.resource_mut::<StubConfig>();
        cfg.realm_recheck_interval = CADENCE;
        cfg.max_self_fence_grace_ticks = CADENCE_GRACE;
    }
    owe(&mut rig, hull);
    (rig, hull)
}

/// The statements of the hull's lineage over [`REPLIES_TO`] ticks, each one as (its tick from the first reply, its
/// node). A reply about the hull's head comes each [`CADENCE`] ticks and names the node and the fence that `head_at`
/// gives for its tick; `event` comes beside it, in one tick.
fn stated_over(
    rig: &mut Rig,
    hull: RealmId,
    head_at: impl Fn(u64) -> (NodeId, u64),
    event: Option<(u64, Inbound)>,
) -> Vec<(u64, NodeId)> {
    let mut event = event;
    (0..=REPLIES_TO)
        .flat_map(|t| {
            rig.set_local_tick(FIRST_REPLY_AT + t);
            let mut inbound: Vec<Inbound> = event
                .take_if(|(at, _)| *at == t)
                .map(|(_, message)| message)
                .into_iter()
                .collect();
            let (node, fence) = head_at(t);
            inbound.extend(
                t.is_multiple_of(CADENCE)
                    .then(|| realm_head_of(hull, node, fence)),
            );
            let stated = statements(&rig.tick(inbound));
            stated.into_iter().map(move |(node, _, _)| (t, node))
        })
        .collect()
}

/// One run of G-LINEAGE-CADENCE on a shard of the kind `kind`.
fn lineage_cadence_run(kind: NodeKind, name: &str) {
    let to = |node: NodeId, ticks: &[u64]| -> Vec<(u64, NodeId)> {
        ticks.iter().map(|t| (*t, node)).collect()
    };
    // (i) No sign of the hull: the wait grows to the grace.
    let (mut rig, hull) = cadence_rig(kind);
    let silent = stated_over(&mut rig, hull, |_| (HULL_NODE, 2), None);
    let held_back = rig.world.resource::<StubStats>().lineage_held_back;
    assert_eq!(
        (silent, held_back),
        (to(HULL_NODE, &[0, 4, 12, 28, 60, 124, 224, 324]), 93),
        "{name} (i): (the statements, the replies that stated nothing) of 101 replies"
    );
    // (ii) A live bit that names another parent proves that the hull speaks and did not hear: the wait starts again.
    let (mut rig, hull) = cadence_rig(kind);
    let misrouted = live_from(coord_elsewhere(hull));
    let spoke = stated_over(
        &mut rig,
        hull,
        |_| (HULL_NODE, 2),
        Some((MISROUTED_AT, misrouted)),
    );
    assert_eq!(
        spoke,
        to(
            HULL_NODE,
            &[0, 4, 12, 28, 60, 124, 132, 140, 156, 188, 252, 352]
        ),
        "{name} (ii): a misrouted live bit at tick {MISROUTED_AT} brings the next statement to the next reply"
    );
    // (iii) The hull's shard moved to another node: that node is told at its first reply.
    let (mut rig, hull) = cadence_rig(kind);
    let moved = stated_over(
        &mut rig,
        hull,
        |t| [(HULL_NODE, 2), (ELSEWHERE, 3)][usize::from(t >= MOVED_AT)],
        None,
    );
    let mut wanted = to(HULL_NODE, &[0, 4, 12, 28, 60]);
    wanted.extend(to(ELSEWHERE, &[72, 76, 84, 100, 132, 196, 296, 396]));
    assert_eq!(
        moved, wanted,
        "{name} (iii): the hull's new node is told at once, and its own wait grows from there"
    );
    // (iv) The hull's reach that this realm takes ends the statements.
    let (mut rig, hull) = cadence_rig(kind);
    let heard = reach_from(coord_here(hull));
    let ended = stated_over(&mut rig, hull, |_| (HULL_NODE, 2), Some((HEARD_AT, heard)));
    assert_eq!(
        ended,
        to(HULL_NODE, &[0, 4, 12, 28, 60]),
        "{name} (iv): the hull's reach at tick {HEARD_AT} ends the statements"
    );
}

/// ★ G-LINEAGE-CADENCE (F8-13; ruling PH83; the step 1 plan's §3.114 gate 9, written before its run; D-PHYS-1
/// (vvvvvvv)): at a retry interval of 4 ticks and a max grace of 100, a reply about an owed hull's head comes each 4
/// ticks for 400 ticks. (i) The realm states the lineage at the ticks 0, 4, 12, 28, 60, 124, 224 and 324. (ii) A live
/// bit of the hull that names another parent, at tick 130, brings the next statement to the next reply. (iii) Another
/// node of the hull is told at once. (iv) The hull's reach ends the statements (★ RESTATED by F8-16c's rule B-4 (ii);
/// before it, its facts did). On two shard kinds (HR4). Predicted on the scaffold: FAILS at (i) (101 statements).
///
/// **Example.** The galaxy took a ship that left System 7, and the galaxy's link to the ship's computer is cut for 20
/// s. The galaxy sends the ship 8 statements of its new home in that time, not one at each answer of the directory.
#[test]
fn g_lineage_cadence_an_owed_lineage_is_said_again_at_a_wait_that_grows_on_two_shard_kinds() {
    lineage_cadence_run(system_kind(), "system");
    lineage_cadence_run(planet_kind(), "planet");
}

/// Every reach statement that `sent` carries to `to`.
fn reaches_to(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    to: NodeId,
) -> Vec<vd_wire::intershard::ReachStated> {
    sent.iter()
        .filter(|(node, _, _)| *node == to)
        .filter_map(
            |(_, _, bytes)| match postcard::from_bytes::<InterShardFlow>(bytes) {
                Ok(InterShardFlow::ReachStated(rs)) => Some(rs),
                _ => None,
            },
        )
        .collect()
}

/// One run of G-REACH-AT-APPLY on a shard of the kind `kind` (the child's side).
fn reach_run(kind: NodeKind, name: &str) {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            own_coord: child_coord_of(PARENT_REALM, OWN_REALM),
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    // The realm states its reach once, and says nothing while it holds.
    let first = rig.tick(vec![]);
    let quiet = rig.tick(vec![]);
    let (once, then) = (reaches_to(&first, UP).len(), reaches_to(&quiet, UP).len());
    // Its parent states a new lineage; within the two ticks after it the realm states its reach under the new coord.
    let moved = child_coord_of(ROOT_REALM, OWN_REALM);
    let a = rig.tick(vec![wire_msg(
        UP,
        MsgClass::Saga,
        &InterShardFlow::LineageStated(vd_wire::intershard::LineageStated {
            child: moved.clone(),
            parent_fence: Fence(3),
            at: UniverseTick(1),
        }),
    )]);
    let b = rig.tick(vec![]);
    let coords: Vec<RealmCoord> = reaches_to(&a, UP)
        .into_iter()
        .chain(reaches_to(&b, UP))
        .map(|rs| rs.child)
        .collect();
    assert_eq!(
        (
            once,
            then,
            rig.world.resource::<StubStats>().lineage_applied,
            coords
        ),
        (1, 0, 1, vec![moved]),
        "{name}: a realm that applies a lineage states its reach again to its new parent, once"
    );
}

/// ★ G-REACH-AT-APPLY (§3.99 item 6; part (d)): a realm that applies a lineage states its reach to its new parent with
/// its new coord. Predicted on `1b5e51e4`: FAILS (no reach: it did not change). On a star system's and a planet's shard
/// kind.
#[test]
fn g_reach_at_apply_a_realm_that_moved_house_states_its_reach_again_on_two_shard_kinds() {
    reach_run(system_kind(), "system");
    reach_run(planet_kind(), "planet");
}

/// The hull realm of G-LINEAGE-WAITS: a carrier, and the small ship that is docked in it.
fn carrier() -> (RealmId, EntityId) {
    let entity = EntityId::pack(EntityKind::Ship, 1, 71, 0);
    (RealmId::Ship(entity), entity)
}

fn docked() -> (RealmId, EntityId) {
    let entity = EntityId::pack(EntityKind::Ship, 1, 72, 0);
    (RealmId::Ship(entity), entity)
}

/// What G-LINEAGE-WAITS reads: the carrier's own name, how many statements it applied and how many it discarded.
type Heard = (RealmCoord, u64, u64);

/// One run of G-LINEAGE-WAITS on a shard of the kind `kind`: the carrier stands in System 7 (its parent's node is
/// [`UP`]), and the galaxy's shard ([`ELSEWHERE`]) states a new lineage at tick 2. Then the heads of `drains` come, the
/// first drain in the statement's own tick and the others at the ticks that they name.
fn lineage_waits_run(kind: NodeKind, drains: &[(u64, EntityId, NodeId)]) -> Heard {
    let (own, entity) = carrier();
    let (inner, _) = docked();
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm: own,
            held_realms: StubConfig::single_realm(own),
            frame: frame_of(own),
            own_coord: child_coord_of(PARENT_REALM, own),
            realm_recheck_interval: 0,
            max_self_fence_grace_ticks: WAITS_AT_MOST,
            ..config()
        },
        kind,
    );
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(own, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
        region(inner, Some(own), DVec3::new(0.0, 100.0, 0.0), 20.0),
    ])
    .with_own_realm(own);
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    assert_eq!(
        DirectoryKey::exterior_of(own),
        Some(DirectoryKey::Ship(entity)),
        "precondition: the carrier reads its parent from its own exterior key"
    );
    let last = drains.iter().map(|(at, _, _)| *at).max().unwrap_or(2);
    for local in 2..=last {
        rig.set_local_tick(local);
        let statement = (local == 2).then(|| {
            wire_msg(
                ELSEWHERE,
                MsgClass::Saga,
                &InterShardFlow::LineageStated(vd_wire::intershard::LineageStated {
                    child: child_coord_of(ROOT_REALM, own),
                    parent_fence: Fence(3),
                    at: UniverseTick(1),
                }),
            )
        });
        let heads = drains
            .iter()
            .filter(|(at, _, _)| *at == local)
            .map(|(_, ship, node)| ship_head(*ship, Some(*node), 5, false));
        let _ = rig.tick(statement.into_iter().chain(heads).collect());
    }
    let stats = rig.world.resource::<StubStats>();
    (
        rig.world.resource::<StubConfig>().own_coord.clone(),
        stats.lineage_applied,
        stats.lineage_discarded,
    )
}

/// The longest wait between two statements of one lineage in G-LINEAGE-WAITS (ticks).
const WAITS_AT_MOST: u64 = 100;

/// ★ G-LINEAGE-WAITS (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (e), written before its
/// run): a carrier flew from System 7 into the galaxy, and the galaxy's statement of the carrier's new name comes before
/// the directory's word that the galaxy holds the carrier. The carrier keeps the statement until that word comes:
/// - (i) in the statement's tick the head of a ship that is docked in the carrier comes; one tick later the carrier's own
///   head names the galaxy: the carrier has its new name;
/// - (ii) an old answer about the carrier itself, which still names System 7, comes first: the same;
/// - (iii) the directory names System 7 at each tick 3 to 101, and the galaxy at tick 102, 100 ticks after the statement:
///   by then the galaxy has said it again, so the old statement is dropped at tick 102 where the head does not name its
///   sender, and it is still applied there where the head names it;
/// - (iv) as (iii), but the head at tick 102 names System 7: the statement is dropped, and the carrier keeps its name.
///
/// On two shard kinds (HR4). Predicted before the cure: (i), (ii) and (iii) FAIL (the first head drops the statement),
/// (iv) PASSES.
///
/// **Example.** A carrier with a docked fighter jumps out of System 7. The answer about the fighter's own key reaches the
/// carrier just before the answer about the carrier. Before the cure the carrier forgot its new name at the fighter's
/// answer, and it sent its pushes to the galaxy under its old name until the galaxy told it again, up to 5 s later.
#[test]
fn g_lineage_waits_a_statement_waits_for_the_realms_own_head_on_two_shard_kinds() {
    let (own, entity) = carrier();
    let (_, inner) = docked();
    let (old, new) = (
        child_coord_of(PARENT_REALM, own),
        child_coord_of(ROOT_REALM, own),
    );
    let system_7: Vec<(u64, EntityId, NodeId)> =
        (3..WAITS_AT_MOST + 2).map(|at| (at, entity, UP)).collect();
    let and_then = |node: NodeId| {
        let last = (WAITS_AT_MOST + 2, entity, node);
        [system_7.clone(), vec![last]].concat()
    };
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            [
                lineage_waits_run(kind, &[(2, inner, SHARD), (3, entity, ELSEWHERE)]),
                lineage_waits_run(kind, &[(2, entity, UP), (3, entity, ELSEWHERE)]),
                lineage_waits_run(kind, &and_then(ELSEWHERE)),
                lineage_waits_run(kind, &and_then(UP)),
            ],
            [
                (new.clone(), 1, 0),
                (new.clone(), 1, 0),
                (new.clone(), 1, 0),
                (old.clone(), 0, 1)
            ],
            "{name}: (the carrier's name, statements applied, statements dropped) in the cases (i) to (iv)"
        );
    }
}

// ── ★ G-LINEAGE-DOWN (F8-14a; ruling PH83; the step 1 plan's §3.115 item 4 gate 8) ──────────────────────────────────

/// The second small ship in the carrier's bay, and the node of its realm. The carrier does not know that node at first.
fn docked_second() -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 73, 0))
}
const SECOND_NODE: NodeId = NodeId(78);

/// What comes to the carrier in one tick of G-LINEAGE-DOWN.
#[derive(Clone, Copy)]
enum Comes {
    /// The statement of the carrier's new parent (the galaxy), from this node.
    Stated(NodeId),
    /// The directory's head of the carrier's own exterior key, which names this node.
    Holder(NodeId),
    /// The directory gives the carrier's realm its lease.
    Lease,
    /// The directory's head of a small ship's realm, which names its node.
    Head(RealmId, NodeId),
    /// A small ship's two words, its facts and then its reach, under the carrier's new name.
    Words(RealmId, NodeId),
    /// A small ship's two words under the carrier's OLD name: the ship did not hear the new one yet.
    OldWords(RealmId, NodeId),
    /// Nothing.
    Quiet,
}

/// What the carrier sends in one tick of G-LINEAGE-DOWN: the lineages that it states, each with its node, and how many
/// times it reads the realm head of the first and of the second small ship.
type Sent = (Vec<(NodeId, RealmCoord, Fence)>, [usize; 2]);

/// One run of G-LINEAGE-DOWN on a shard of the kind `kind`: the carrier stands in System 77 (its parent's node is
/// [`UP`]), and holds the exterior lease of the two small ships in its bay. It knows the first one's node alone, and it
/// owes no lineage. It holds its own realm's lease where `leased`. What it sends in each tick of `comes`, from the local
/// tick 101 on (no beat of the retry interval of 4 ticks falls on that tick).
fn lineage_down_run(kind: NodeKind, leased: bool, comes: &[Comes]) -> Vec<Sent> {
    let (own, entity) = carrier();
    let (first, _) = docked();
    let second = docked_second();
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm: own,
            held_realms: StubConfig::single_realm(own),
            frame: frame_of(own),
            own_coord: child_coord_of(PARENT_REALM, own),
            realm_recheck_interval: CADENCE,
            max_self_fence_grace_ticks: CADENCE_GRACE,
            ..config()
        },
        kind,
    );
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(own, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
        region(first, Some(own), DVec3::new(0.0, 100.0, 0.0), 20.0),
        region(second, Some(own), DVec3::new(0.0, -100.0, 0.0), 20.0),
    ])
    .with_own_realm(own);
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    rig.world.resource_mut::<ExteriorAuthority>().0 =
        BTreeMap::from([(first, Fence(7)), (second, Fence(8))]);
    rig.world
        .insert_resource(ChildRealmNodes(BTreeMap::from([(first, HULL_NODE)])));
    if leased {
        grant_realm_for(&mut rig, own);
    }
    comes
        .iter()
        .enumerate()
        .map(|(i, comes)| {
            rig.set_local_tick(101 + i as u64);
            let inbound = match *comes {
                Comes::Stated(from) => vec![wire_msg(
                    from,
                    MsgClass::Saga,
                    &InterShardFlow::LineageStated(vd_wire::intershard::LineageStated {
                        child: child_coord_of(ROOT_REALM, own),
                        parent_fence: Fence(3),
                        at: UniverseTick(1),
                    }),
                )],
                Comes::Holder(node) => vec![ship_head(entity, Some(node), 5, false)],
                Comes::Lease => vec![realm_head_of(own, SHARD, 1)],
                Comes::Head(ship, node) => vec![realm_head_of(ship, node, 2)],
                Comes::Words(ship, node) => {
                    let coord = child_coord_of(ROOT_REALM, own).child(level_of(ship));
                    vec![facts_of(node, coord.clone()), reach_of(node, coord)]
                }
                Comes::OldWords(ship, node) => {
                    let coord = child_coord_of(PARENT_REALM, own).child(level_of(ship));
                    vec![facts_of(node, coord.clone()), reach_of(node, coord)]
                }
                Comes::Quiet => vec![],
            };
            let sent = rig.tick(inbound);
            let reads = [first, second].map(|ship| head_reads(&sent, ship));
            (statements(&sent), reads)
        })
        .collect()
}

/// ★ G-LINEAGE-DOWN (F8-14a; the step 1 plan's §3.115 item 4 gate 8, written before its run): a carrier with two small
/// ships in its bay flies from System 77 into the galaxy, and the galaxy states the carrier's new name. The carrier holds
/// the exterior lease of both small ships, and knows the node of the first one alone. Required, exact, on two shard
/// kinds (HR4):
/// - (i) in the tick of the statement the first small ship is told `galaxy / carrier / small ship` once, and the realm
///   head of the second one is read once; its answer, one tick later, tells the second one; the same statement again
///   owes nothing; a head of the first ship inside the retry interval of 4 ticks states nothing, and one after it states
///   the name again; after the two words of both ships under the new name no head states anything;
/// - (ii) the statement comes from a node that the directory did not name yet: nobody is told, and in the tick in which
///   the carrier's own exterior key names that node both ships are owed as in (i);
/// - (iii) the carrier holds no lease of its own realm yet: the statement tells nobody, the answer about the second ship
///   tells nobody, and the carrier's own lease tells both;
/// - (iv) ★ ADDED after the review of F8-14a's code: the first small ship says its two words under the carrier's OLD name
///   (its shard was still booting and did not hear). That pays nothing: the next head of the ship after the retry interval
///   states the new name again, and the ship's two words under the new name end it.
///
/// ★ RESTATED by F8-16c's rule B-4 (ii) (the step 1 plan's §3.125): each small ship says both words, as a real one does. The
/// reach pays now; before, the facts alone did.
///
/// Predicted on the code before F8-14a: FAILS in each case (no small ship is told). (iv) on F8-14a's first text: FAILS (the
/// facts under the old name pay, because they name the same carrier, so the ship keeps its old name).
///
/// **Example.** A carrier with two small ships in its bay jumps out of System 77. Before the cure each small ship called
/// itself `System 77 / carrier / small ship` until its shard started again, and each keep-alive about a player in it woke
/// the empty System 77.
#[test]
fn g_lineage_down_a_new_ancestry_goes_on_to_each_leased_child_on_two_shard_kinds() {
    let (own, _) = carrier();
    let (first, _) = docked();
    let second = docked_second();
    let new = |ship: RealmId| child_coord_of(ROOT_REALM, own).child(level_of(ship));
    let to_first = || (HULL_NODE, new(first), Fence(1));
    let to_second = || (SECOND_NODE, new(second), Fence(1));
    let nothing = || (vec![], [0, 0]);
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let told = lineage_down_run(
            kind,
            true,
            &[
                Comes::Stated(UP),
                Comes::Head(second, SECOND_NODE),
                Comes::Stated(UP),
                Comes::Head(first, HULL_NODE),
                Comes::Head(first, HULL_NODE),
                Comes::Words(first, HULL_NODE),
                Comes::Words(second, SECOND_NODE),
                Comes::Quiet,
                Comes::Head(first, HULL_NODE),
                Comes::Head(second, SECOND_NODE),
            ],
        );
        assert_eq!(
            told,
            vec![
                (vec![to_first()], [0, 1]),
                (vec![to_second()], [0, 0]),
                nothing(),
                nothing(),
                (vec![to_first()], [0, 0]),
                nothing(),
                nothing(),
                nothing(),
                nothing(),
                nothing(),
            ],
            "[G-LINEAGE-DOWN (i)] {name}: (the lineages stated, the reads of the two heads), tick by tick"
        );
        let held = lineage_down_run(
            kind,
            true,
            &[Comes::Stated(ELSEWHERE), Comes::Holder(ELSEWHERE)],
        );
        assert_eq!(
            held,
            vec![nothing(), (vec![to_first()], [0, 1])],
            "[G-LINEAGE-DOWN (ii)] {name}: a held statement, and then the head that names its sender"
        );
        let unleased = lineage_down_run(
            kind,
            false,
            &[
                Comes::Stated(UP),
                Comes::Head(second, SECOND_NODE),
                Comes::Lease,
            ],
        );
        assert_eq!(
            unleased,
            vec![
                (vec![], [0, 1]),
                nothing(),
                (vec![to_first(), to_second()], [0, 0]),
            ],
            "[G-LINEAGE-DOWN (iii)] {name}: a carrier that holds no lease of its own realm yet"
        );
        let old_name = lineage_down_run(
            kind,
            true,
            &[
                &[
                    Comes::Stated(UP),
                    Comes::OldWords(first, HULL_NODE),
                    Comes::Quiet,
                    Comes::Quiet,
                    Comes::Head(first, HULL_NODE),
                    Comes::Words(first, HULL_NODE),
                ][..],
                &[Comes::Quiet; 7],
                &[Comes::Head(first, HULL_NODE)],
            ]
            .concat(),
        );
        let mut wanted = vec![nothing(); 14];
        wanted[0] = (vec![to_first()], [0, 1]);
        wanted[4] = (vec![to_first()], [0, 0]);
        assert_eq!(
            old_name, wanted,
            "[G-LINEAGE-DOWN (iv)] {name}: words under the carrier's old name pay nothing"
        );
    }
}

/// ★ G-LINEAGE-ONE-PARENT (F8-14a, ADDED after the review of its code; the step 1 plan's §3.115 item 4 gate 13, written
/// before its run): since F8-14a one parent can state two names to the same child, because the parent itself moved. A
/// small ship stands in a carrier's bay, and the carrier's shard (the ship's parent, which the ship knows) states
/// `galaxy / carrier / small ship` at its tick 20. Then its older statement of tick 10, `System 7 / carrier / small ship`,
/// comes late. Required, exact, on two shard kinds (HR4): the small ship keeps the newer name and counts one late
/// statement; a statement of tick 30 (the carrier flew back) gives it the name of System 7 again. The shipped lane keeps
/// the order of one sender; this rule holds without it. PREDICTED on F8-14a's first text: FAILS (the late statement is
/// applied, and nobody tells the ship again).
///
/// **Example.** A carrier jumps out of System 7 with a fighter in its bay. An old message comes late, and the fighter still
/// says that it is in the galaxy.
#[test]
fn g_lineage_one_parent_an_older_name_from_the_same_parent_is_dropped_on_two_shard_kinds() {
    let (above, _) = carrier();
    let (own, _) = docked();
    let under = |root: RealmId| child_coord_of(root, above).child(level_of(own));
    let (home, away) = (under(PARENT_REALM), under(ROOT_REALM));
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut rig = Rig::with_config_and_kind(
            StubConfig {
                realm: own,
                held_realms: StubConfig::single_realm(own),
                frame: frame_of(own),
                own_coord: home.clone(),
                ..config()
            },
            kind,
        );
        *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
            root_region(),
            region(above, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
            region(own, Some(above), DVec3::ZERO, 20.0),
        ])
        .with_own_realm(own);
        rig.world.insert_resource(ParentRealmNode(Some(UP)));
        let names: Vec<(RealmCoord, u64)> = [(&away, 20), (&home, 10), (&away, 20), (&home, 30)]
            .into_iter()
            .zip(2u64..)
            .map(|((child, at), local)| {
                rig.set_local_tick(local);
                let stated = InterShardFlow::LineageStated(vd_wire::intershard::LineageStated {
                    child: child.clone(),
                    parent_fence: Fence(3),
                    at: UniverseTick(at),
                });
                let _ = rig.tick(vec![wire_msg(UP, MsgClass::Saga, &stated)]);
                let late = rig.world.resource::<StubStats>().lineage_late;
                (rig.world.resource::<StubConfig>().own_coord.clone(), late)
            })
            .collect();
        assert_eq!(
            names,
            [
                (away.clone(), 0),
                (away.clone(), 1),
                (away.clone(), 1),
                (home.clone(), 1)
            ],
            "[G-LINEAGE-ONE-PARENT] {name}: (the ship's own name, the late statements) after each statement"
        );
    }
}

/// The shard of the planet that the carrier of G-LINEAGE-NEWEST flies into at last.
const LAST_PARENT: NodeId = NodeId(67);

/// What comes to the carrier in G-LINEAGE-NEWEST: a parent's statement, from its node, at its tick, or the directory's
/// head of the carrier's own key, which names a node.
#[derive(Clone, Copy)]
enum Told {
    Stated(NodeId, RealmId, u64),
    Head(NodeId),
}

/// One run of G-LINEAGE-NEWEST on a shard of the kind `kind`: the carrier stands in System 7 (its parent's node is
/// [`UP`]), and `told` comes, each at its tick. The carrier's own name and its parent's node at the end.
fn lineage_newest_run(kind: NodeKind, told: &[(u64, Told)]) -> (RealmCoord, Option<NodeId>) {
    let (own, entity) = carrier();
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm: own,
            held_realms: StubConfig::single_realm(own),
            frame: frame_of(own),
            own_coord: child_coord_of(PARENT_REALM, own),
            realm_recheck_interval: 0,
            max_self_fence_grace_ticks: WAITS_AT_MOST,
            ..config()
        },
        kind,
    );
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(own, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(own);
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    let last = told.iter().map(|(at, _)| *at).max().unwrap_or(2);
    for local in 2..=last {
        rig.set_local_tick(local);
        let inbound = told
            .iter()
            .filter(|(at, _)| *at == local)
            .map(|(_, told)| match *told {
                Told::Head(node) => ship_head(entity, Some(node), 5, false),
                Told::Stated(from, parent, at) => wire_msg(
                    from,
                    MsgClass::Saga,
                    &InterShardFlow::LineageStated(vd_wire::intershard::LineageStated {
                        child: child_coord_of(parent, own),
                        parent_fence: Fence(3),
                        at: UniverseTick(at),
                    }),
                ),
            })
            .collect();
        let _ = rig.tick(inbound);
    }
    (
        rig.world.resource::<StubConfig>().own_coord.clone(),
        rig.world.resource::<ParentRealmNode>().0,
    )
}

/// ★ G-LINEAGE-NEWEST (F8-13, ADDED after the second review of its code; the step 1 plan's §3.114 item 9 (j), written
/// before its run): a carrier's newest name wins over an older one that waits or that comes late. The carrier flew from
/// System 7 into the galaxy (the galaxy's shard states that at its tick 100) and on into a planet's realm (that shard
/// states it at tick 130):
/// - (i) the galaxy's statement waits; the directory names the planet's shard, whose statement is applied; then a late
///   answer names the galaxy: the carrier keeps the planet's name;
/// - (ii) both wait, the galaxy's older one came last; the directory names the planet's shard: the carrier takes the
///   planet's name at once;
/// - (iii) the planet's statement is applied; then the galaxy's older one comes, and a late answer names the galaxy: the
///   carrier keeps the planet's name.
///
/// In each case the next answer names the planet's shard again, and the reading is after it. On two shard kinds (HR4).
/// Predicted before the cure: (i) and (iii) FAIL (the carrier takes the galaxy's name, and nobody tells it again, because
/// the planet's shard heard its facts); (ii) FAILS (the carrier keeps System 7's name).
///
/// **Example.** A carrier jumps from System 7 through the galaxy to the home planet. Two old messages about the galaxy
/// come late. The carrier stays "in the home planet", so its pushes reach the shard that moves it.
#[test]
fn g_lineage_newest_the_newest_name_wins_over_one_that_waits_or_comes_late_on_two_shard_kinds() {
    let (own, _) = carrier();
    let galaxy = |tick: u64| (tick, Told::Stated(ELSEWHERE, ROOT_REALM, 100));
    let planet = |tick: u64| (tick, Told::Stated(LAST_PARENT, OTHER_REALM, 130));
    let names = |tick: u64, node: NodeId| (tick, Told::Head(node));
    let wanted = (child_coord_of(OTHER_REALM, own), Some(LAST_PARENT));
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            [
                lineage_newest_run(
                    kind,
                    &[
                        galaxy(2),
                        names(3, LAST_PARENT),
                        planet(4),
                        names(5, ELSEWHERE),
                        names(6, LAST_PARENT),
                    ],
                ),
                lineage_newest_run(kind, &[planet(2), galaxy(2), names(3, LAST_PARENT)]),
                lineage_newest_run(
                    kind,
                    &[
                        names(2, LAST_PARENT),
                        planet(3),
                        galaxy(4),
                        names(5, ELSEWHERE),
                        names(6, LAST_PARENT),
                    ],
                ),
            ],
            [wanted.clone(), wanted.clone(), wanted.clone()],
            "{name}: (the carrier's own name, its parent's node) at the end of the cases (i) to (iii)"
        );
    }
}
