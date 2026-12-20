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
    wire_msg(
        HULL_NODE,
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
    wire_msg(
        HULL_NODE,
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
    let after_mine = stated_at_next_read(&mut rig, hull);
    assert_eq!(
        (after_facts, after_reach, after_mine),
        (1, 1, 0),
        "{name}: facts and a reach that name another parent leave the debt; facts that name this realm pay it"
    );
}

/// ★ G-LINEAGE-PAID-BY-ME (§3.99 item 6; part (b)): only a statement whose coord names this realm as the hull's parent
/// pays the debt. Predicted on `1b5e51e4`: FAILS (the misrouted facts pay). On a star system's and a planet's shard kind.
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
