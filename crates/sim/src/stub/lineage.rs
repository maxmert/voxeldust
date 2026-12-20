//! ★ THE HULL IS TOLD (the ruler switch, slice 3; owner-approved 2026-09-03 — the plan's §3.7 and its
//! ask 2, THE ONE NEW DATUM).
//!
//! After an adoption the new parent authors the hull's placement, but the hull's own shard still
//! believes its OLD parent: every drive datagram, every occupancy bit and every fact it sends names
//! the old coord and is refused as misrouted, and its facts were stated to a parent that no longer
//! holds it. So the parent STATES the hull's new lineage to it — its own coord plus the hull's level —
//! once it learns the hull's node from the directory, and again on every head read of the hull until
//! the hull's facts arrive (which they do only after the hull applied the statement). The hull applies
//! it only from the node the directory names as its exterior's holder; a statement from anybody else
//! is held and the exterior head is re-read, so a deposed or hostile sender can name nothing.
//!
//! On apply the hull: replaces its own coord, points its up-lanes at the sender, forgets what facts it
//! stated (so they go out again to the new parent), re-arms its occupancy edge, and re-points its own
//! row's parent in its forest. Nothing here tells the hull where it is.
//!
//! ★ F8-5, N7's CURE (ruling PH69; the step 1 plan's §3.99 item 4): (a) a lease newly given owes the child its lineage
//! (a realm's new life plants its hulls from its file and takes their leases, so it must tell them again where they
//! stand); (a2) the realm's own lease states the lineage to each owed child whose node it knows; (b) only a statement
//! whose coord names this realm as the child's parent pays the debt; (c) a misrouted live bit of an owed child reads the
//! child's realm head again; (d) the apply forgets the stated reach too, so the new parent gets it.
//!
//! Example: System 7's computer starts again just after a ship flew back into System 7 from the galaxy. Its new life
//! plants the ship from its file; the ship's first head that names it gives the lease, and the realm tells the ship
//! `Universe / Galaxy 1 / System 7 / Ship hull`. The ship's next drive names System 7, and the stick moves it again.
//!
//! Example: the galaxy adopts a hull that left System 7. The directory answers the galaxy with the
//! hull's node; the galaxy states `Universe / Galaxy 1 / Ship hull`. The hull's next drive datagram
//! names that coord, the galaxy admits it, and the hull's mass follows on the reliable lane.

use super::drive::StatedFacts;
use super::reach::StatedReach;
use super::realm_head::{ExteriorAuthority, ParentRealmNode};
use super::{RealmRegions, StubConfig, StubStats};
use crate::io::MsgClass;
use crate::runtime::OutboundBox;
use bevy_ecs::prelude::Resource;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::ids::UniverseTick;
use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::{Fence, NodeId};
use vd_wire::intershard::{InterShardFlow, LineageStated};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};

/// THE PARENT'S SIDE: the children whose lineage this realm still owes a statement — inserted at an
/// adoption and (★ F8-5) at a lease newly given, cleared when the child's facts or reach arrive under a coord that names
/// this realm (the proof it heard), or at the child's release. Default EMPTY.
#[derive(Resource, Debug, Default)]
pub struct LineageOwed(pub BTreeSet<RealmId>);

/// THE CHILD'S SIDE: a statement held until the directory names its sender as this realm's exterior
/// holder. `None` almost always.
#[derive(Resource, Debug, Default)]
pub struct PendingLineage(pub Option<(LineageStated, NodeId)>);

/// The child's and the parent's lineage stores, bundled so the dispatch stays legible.
pub(crate) struct LineageSide<'a> {
    pub stated: &'a mut StatedFacts,
    pub was_occupied: &'a mut super::aoi::WasOccupied,
    pub owed: &'a mut LineageOwed,
    pub pending: &'a mut PendingLineage,
    /// ★ F8-5, part (d): the reach this realm stated, forgotten at an apply as the stated facts are.
    pub reach: &'a mut StatedReach,
}

/// The parent states an owed child's lineage to the node the directory just named for it. Called from
/// the child-head reply arm, so it re-states on every read until the child's facts clear the debt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn state_lineage_if_owed(
    child: RealmId,
    node: Option<NodeId>,
    config: &StubConfig,
    realm_fence: Option<Fence>,
    tick: UniverseTick,
    owed: &LineageOwed,
    outbox: &mut OutboundBox,
    stats: &mut StubStats,
) {
    let (Some(node), Some(parent_fence), true) = (node, realm_fence, owed.0.contains(&child))
    else {
        return;
    };
    let coord = config.own_coord.child(vd_core::worldgen::level_of(child));
    outbox.push_flow(
        node,
        MsgClass::Saga,
        &InterShardFlow::LineageStated(LineageStated {
            child: coord,
            parent_fence,
            at: tick,
        }),
    );
    stats.lineage_stated += 1;
    tracing::info!(%child, own = %config.realm, ?node, "LINEAGE STATED to an adopted child");
}

/// The child's facts arrived: it has heard its lineage, and the debt is paid.
pub(crate) fn lineage_heard(child: RealmId, owed: &mut LineageOwed) {
    owed.0.remove(&child);
}

/// ★ F8-5, PART (b) (ruling PH69; the step 1 plan's §3.99 item 4): ONLY A STATEMENT THAT NAMES THIS REALM PAYS. A child's
/// facts or reach end the debt only where their coord names this realm as the child's parent: a statement under another
/// parent proves that the child did NOT hear. Example: a ship's reach changes while the ship still names the galaxy;
/// System 7 refuses the reach as misrouted and keeps the debt, so the ship is told again.
pub(crate) fn heard_by(statement: &RealmCoord, own_realm: RealmId, owed: &mut LineageOwed) {
    if statement.parent().map(|p| p.lowered()) == Some(own_realm) {
        lineage_heard(statement.lowered(), owed);
    }
}

/// Read `child`'s realm head: the reply names the child's node and states the lineage that this realm owes it.
fn read_child_head(child: RealmId, config: &StubConfig, outbox: &mut OutboundBox) {
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::Directory(DirectoryOp::HeadRead {
            key: DirectoryKey::Realm(child),
        }),
    );
}

/// ★ F8-5, PART (a): A LEASE NEWLY GIVEN OWES THE LINEAGE. Called at a child's `Ship` head with whether this realm held
/// the child's lease before the head and after it. Where the head gave the lease newly, this realm owes the child its
/// lineage and reads the child's realm head; the reply states the lineage as after an adoption. There is no test of the
/// child's facts (the law's fence): a lease given again after a pause states the same coord once more, and the child
/// applies it and states its facts and its reach again.
///
/// Example: System 7's new life plants a ship from its file; the ship's first head that names this shard gives the
/// lease, and System 7 tells the ship that it stands in System 7.
pub(crate) fn owed_at_lease(
    child: RealmId,
    (held_before, held_after): (bool, bool),
    config: &StubConfig,
    owed: &mut LineageOwed,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    if held_before | !held_after {
        return;
    }
    lineage_owed(child, owed);
    stats.lineage_owed_at_lease += 1;
    read_child_head(child, config, outbox);
}

/// ★ F8-5, PART (a2): THE REALM'S OWN LEASE STATES EACH OWED CHILD. Called once where a realm head gave this realm its
/// own lease (it held none before the head): each owed child whose node this realm knows is told its lineage at the new
/// fence. The walk is over the owed set only, once. Example: a new life takes its ship's lease and reads the ship's realm
/// head before its own realm's lease comes; the statement that the reply could not send (no fence) goes now.
pub(crate) fn state_owed_at_affirm(
    child_nodes: &BTreeMap<RealmId, NodeId>,
    config: &StubConfig,
    realm_fence: Fence,
    tick: UniverseTick,
    owed: &LineageOwed,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let before = stats.lineage_stated;
    for child in &owed.0 {
        state_lineage_if_owed(
            *child,
            child_nodes.get(child).copied(),
            config,
            Some(realm_fence),
            tick,
            owed,
            outbox,
            stats,
        );
    }
    stats.lineage_stated_at_affirm += stats.lineage_stated - before;
}

/// ★ F8-5, PART (c): A MISROUTED LIVE BIT OF AN OWED CHILD READS ITS HEAD. The child names another parent, so it did not
/// hear its lineage: this realm reads the child's realm head, and the reply states the lineage again. A child that this
/// realm does not owe reads nothing. Example: the statement to a ship was lost; the ship's next live bit (about half a
/// second later) still names the galaxy, and System 7 tells the ship again.
pub(crate) fn read_if_owed(
    child: RealmId,
    config: &StubConfig,
    owed: &LineageOwed,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    if !owed.0.contains(&child) {
        return;
    }
    stats.lineage_misroute_reads += 1;
    read_child_head(child, config, outbox);
}

/// THE CHILD RECEIVES a lineage statement. Misrouted (not about me) ⇒ refused, counted. From the node
/// my exterior head names ⇒ applied at once. From anybody else ⇒ held, and my exterior head re-read;
/// the reply applies or discards it (`apply_pending_lineage`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_lineage_stated(
    ls: LineageStated,
    from: NodeId,
    config: &mut StubConfig,
    regions: &mut RealmRegions,
    parent_node: &mut ParentRealmNode,
    (stated, reach): (&mut StatedFacts, &mut StatedReach),
    was_occupied: &mut super::aoi::WasOccupied,
    pending: &mut PendingLineage,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    if ls.child.lowered() != config.realm {
        stats.lineage_misrouted += 1;
        return;
    }
    if parent_node.0 == Some(from) {
        apply_lineage(
            ls,
            from,
            config,
            regions,
            parent_node,
            (stated, reach),
            was_occupied,
            stats,
        );
        return;
    }
    stats.lineage_held_unattested += 1;
    if let Some(key) = DirectoryKey::exterior_of(config.realm) {
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::Directory(DirectoryOp::HeadRead { key }),
        );
    }
    pending.0 = Some((ls, from));
}

/// After an exterior head reply moved `parent_node`: a held statement from that very node is applied;
/// one from any other node is discarded — the directory did not name its sender.
pub(crate) fn apply_pending_lineage(
    config: &mut StubConfig,
    regions: &mut RealmRegions,
    parent_node: &mut ParentRealmNode,
    (stated, reach): (&mut StatedFacts, &mut StatedReach),
    was_occupied: &mut super::aoi::WasOccupied,
    pending: &mut PendingLineage,
    stats: &mut StubStats,
) {
    let Some((ls, from)) = pending.0.take() else {
        return;
    };
    if parent_node.0 == Some(from) {
        apply_lineage(
            ls,
            from,
            config,
            regions,
            parent_node,
            (stated, reach),
            was_occupied,
            stats,
        );
    } else {
        stats.lineage_discarded += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_lineage(
    ls: LineageStated,
    from: NodeId,
    config: &mut StubConfig,
    regions: &mut RealmRegions,
    parent_node: &mut ParentRealmNode,
    (stated, reach): (&mut StatedFacts, &mut StatedReach),
    was_occupied: &mut super::aoi::WasOccupied,
    stats: &mut StubStats,
) {
    let new_parent = ls.child.parent().map(|p| p.lowered());
    tracing::info!(
        own = %config.realm,
        was = ?config.own_coord.parent().map(|p| p.lowered()),
        now = ?new_parent,
        ?from,
        "LINEAGE APPLIED: this realm moved house — its facts go out again to its new parent",
    );
    config.own_coord = ls.child;
    parent_node.0 = Some(from);
    stated.0 = None;
    // ★ F8-5, part (d): the reach goes out again too, so the new parent holds it (and its debt is paid by it).
    reach.0 = None;
    was_occupied.0 = false;
    if let Some(p) = new_parent {
        regions.reparent_own(p);
    }
    stats.lineage_applied += 1;
}

/// The parent's debt begins at an adoption.
pub(crate) fn lineage_owed(child: RealmId, owed: &mut LineageOwed) {
    owed.0.insert(child);
}

#[allow(dead_code)]
type Lease = ExteriorAuthority;
