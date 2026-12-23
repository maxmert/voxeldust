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
//! row's parent in its forest. Nothing here tells the hull where it is. ★ F8-13: it forgets the picture that it sent up
//! too, so the new parent gets it at once and under the new name.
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
//! ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (e); D-PHYS-1 (vvvvvvv)): A LINEAGE IS SAID AGAIN AT A CADENCE
//! THAT GROWS ([`SaidAgain`]): at once to a node that was not told, and to the same node one retry interval later, then
//! twice as long each time, at most the max self-fence grace. Before F8-13 it went out at each reply about the child's
//! head, so on a cut link the statements stacked, and the child applied all of them at the heal.
//!
//! ★ F8-13 (ADDED after the review of its code; §3.114 item 9 (e)): ONLY THE HEAD OF THE CHILD'S OWN EXTERIOR KEY DECIDES
//! A HELD STATEMENT, and a head that does not name its sender keeps it until the parent has said it again
//! ([`HeldLineage`]). Before it the head of any ship decided, so the head of a ship docked in a carrier, or an answer that
//! was on its way before the hand-over, dropped the carrier's new name, and the next statement came up to one grace later.
//!
//! ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 3 (f); D-PHYS-1 (vvvvvvvv)): A NEW ANCESTRY GOES ON DOWN. A
//! statement that changes this realm's own coord changes the first words of each child's coord too, so the realm owes
//! its lineage to each child whose exterior lease it holds, and it tells each one whose node it knows at once
//! ([`tell_leased_children`]). One hop at a time: each child does the same for its own children.
//!
//! Example: a carrier with a small ship in its bay flies from System 7 to System 8. System 8 tells the carrier where it
//! stands, and the carrier tells the small ship `Universe / Galaxy 1 / System 8 / carrier / small ship`.
//!
//! Example: the galaxy adopts a hull that left System 7. The directory answers the galaxy with the
//! hull's node; the galaxy states `Universe / Galaxy 1 / Ship hull`. The hull's next drive datagram
//! names that coord, the galaxy admits it, and the hull's mass follows on the reliable lane.

use super::drive::StatedFacts;
use super::reach::StatedReach;
use super::realm_head::{ExteriorAuthority, ParentRealmNode};
use super::relay::RelayShip;
use super::{RealmRegions, StubConfig, StubStats, aoi_recheck_cadence};
use crate::io::MsgClass;
use crate::runtime::OutboundBox;
use bevy_ecs::prelude::Resource;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::ids::UniverseTick;
use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::{Fence, NodeId, TickId};
use vd_wire::intershard::{InterShardFlow, LineageStated};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};

/// THE PARENT'S SIDE: the children whose lineage this realm still owes a statement — inserted at an
/// adoption and (★ F8-5) at a lease newly given, cleared when the child's facts or reach arrive under a coord that names
/// this realm (the proof it heard), or at the child's release. Default EMPTY.
///
/// ★ F8-13: the second field holds, for each owed child that was told, when it was told last and how long the next
/// statement waits.
#[derive(Resource, Debug, Default)]
pub struct LineageOwed(
    pub BTreeSet<RealmId>,
    pub(crate) BTreeMap<RealmId, SaidAgain>,
);

/// ★ F8-13 (part (e)): the last statement of an owed lineage: the node it went to, the shard's local tick, and the wait
/// before the next one to the same node.
///
/// **Example.** The galaxy's link to a ship's computer is cut for 20 s, and the galaxy owes the ship its lineage. At an
/// interval of 4 ticks and a grace of 100 it states it at the ticks 0, 4, 12, 28, 60, 124, 224 and 324, 8 times and not
/// 101.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SaidAgain {
    node: NodeId,
    said: u64,
    wait: u64,
}

impl SaidAgain {
    /// Whether the wait of this statement is over at the local tick `now`.
    fn is_over(self, now: u64) -> bool {
        now >= self.said.saturating_add(self.wait)
    }

    /// The statement that follows `last` (the last one to the same node, if any) at `now`: its wait is the retry
    /// interval, or twice the last wait, at most `most` and at least the interval. Straight-line (HR5).
    fn after(last: Option<SaidAgain>, node: NodeId, now: u64, retry: u64, most: u64) -> SaidAgain {
        let wait = last.map_or(retry, |said| {
            said.wait.saturating_mul(2).min(most.max(retry))
        });
        SaidAgain {
            node,
            said: now,
            wait,
        }
    }
}

/// THE CHILD'S SIDE: a statement held until the directory names its sender as this realm's exterior
/// holder (`None` almost always), and ★ (F8-13; the step 1 plan's §3.114 item 9 (j)) the sender and its tick of the
/// statement that this realm applied last, if any.
#[derive(Resource, Debug, Default)]
pub struct PendingLineage(
    pub(crate) Option<HeldLineage>,
    pub(crate) Option<(NodeId, UniverseTick)>,
);

/// ★ A STATEMENT THAT WAITS FOR THE DIRECTORY (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9
/// (e)): what it says, the node that sent it, and the shard's local tick at which it came. The directory's answer about
/// this realm's own exterior key decides it: an answer that names the sender applies it; an answer that names another
/// node keeps it, because that answer may be older than the hand-over, until the parent has said it again
/// ([`said_again_within`]). A statement that is not older takes its place, an older one never does ([`on_lineage_stated`]),
/// and any statement that this realm applies ends it.
///
/// **Example.** A carrier flies from System 7 into the galaxy, and the galaxy's statement reaches the carrier 40 ms
/// before the directory's answer that the galaxy holds it. An older answer, which still names System 7, comes first: the
/// carrier keeps the statement, and the next answer gives it its new name.
#[derive(Debug, PartialEq)]
pub(crate) struct HeldLineage {
    stated: LineageStated,
    from: NodeId,
    since: TickId,
}

/// The longest time between two statements of one lineage to one node (ticks), while the parent hears the directory: the
/// longest wait of [`SaidAgain`], and at least the cadence at which the parent reads the child's head.
fn said_again_within(config: &StubConfig) -> u64 {
    config
        .max_self_fence_grace_ticks
        .max(aoi_recheck_cadence(config))
}

/// The child's and the parent's lineage stores, bundled so the dispatch stays legible.
pub(crate) struct LineageSide<'a> {
    pub stated: &'a mut StatedFacts,
    pub was_occupied: &'a mut super::aoi::WasOccupied,
    pub owed: &'a mut LineageOwed,
    pub pending: &'a mut PendingLineage,
    /// ★ F8-5, part (d): the reach this realm stated, forgotten at an apply as the stated facts are.
    pub reach: &'a mut StatedReach,
    /// ★ F8-13 (§3.114 item 9 (b)): the picture this realm sent up last, forgotten at an apply as the stated facts are.
    pub relay: &'a mut RelayShip,
}

/// The parent states an owed child's lineage to the node the directory just named for it. Called from
/// the child-head reply arm, so it re-states until the child's facts clear the debt. ★ F8-13 (part (e)): to a node that
/// was told, only where the wait of the last statement is over ([`SaidAgain`]); a statement held back is counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn state_lineage_if_owed(
    child: RealmId,
    node: Option<NodeId>,
    config: &StubConfig,
    realm_fence: Option<Fence>,
    (tick, now): (UniverseTick, TickId),
    owed: &mut LineageOwed,
    outbox: &mut OutboundBox,
    stats: &mut StubStats,
) {
    let (Some(node), Some(parent_fence), true) = (node, realm_fence, owed.0.contains(&child))
    else {
        return;
    };
    let last = owed.1.get(&child).copied().filter(|said| said.node == node);
    if last.is_some_and(|said| !said.is_over(now.0)) {
        stats.lineage_held_back += 1;
        return;
    }
    let said = SaidAgain::after(
        last,
        node,
        now.0,
        config.realm_recheck_interval,
        config.max_self_fence_grace_ticks,
    );
    owed.1.insert(child, said);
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
    owed.1.remove(&child);
}

/// ★ F8-5, PART (b) (ruling PH69; the step 1 plan's §3.99 item 4): ONLY A STATEMENT THAT NAMES THIS REALM PAYS. A child's
/// facts or reach end the debt only where their coord names this realm as the child's parent: a statement under another
/// parent proves that the child did NOT hear. Example: a ship's reach changes while the ship still names the galaxy;
/// System 7 refuses the reach as misrouted and keeps the debt, so the ship is told again.
///
/// ★ F8-14a (ADDED after the review of its code; the step 1 plan's §3.115 item 3 (f)): the statement names this realm BY
/// ITS WHOLE LINEAGE (`own`). A realm owes its children its own new lineage too, and a child that did not hear that still
/// names the same parent. Example: a carrier flew from System 7 into the galaxy while the small ship in its bay still
/// booted; the ship's first facts name `System 7 / carrier / small ship`, so the carrier tells it again.
pub(crate) fn heard_by(statement: &RealmCoord, own: &RealmCoord, owed: &mut LineageOwed) {
    if statement.parent().as_ref() == Some(own) {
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
/// fence. The walk is over the owed set only, once. Example: a new life takes its ship's lease and reads the ship's
/// realm head before its own realm's lease comes; the statement that the reply could not send (no fence) goes now. ★
/// F8-13: the new fence is news to each child, so no wait of an older statement holds.
pub(crate) fn state_owed_at_affirm(
    child_nodes: &BTreeMap<RealmId, NodeId>,
    config: &StubConfig,
    realm_fence: Fence,
    at: (UniverseTick, TickId),
    owed: &mut LineageOwed,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let before = stats.lineage_stated;
    owed.1.clear();
    let children: Vec<RealmId> = owed.0.iter().copied().collect();
    for child in children {
        state_lineage_if_owed(
            child,
            child_nodes.get(&child).copied(),
            config,
            Some(realm_fence),
            at,
            owed,
            outbox,
            stats,
        );
    }
    stats.lineage_stated_at_affirm += stats.lineage_stated - before;
}

/// ★ F8-14a, THE CHILDREN HEAR A NEW ANCESTRY (ruling PH83; the step 1 plan's §3.115 item 3 (f)). Called after a
/// statement or a head that can apply a lineage, with this realm's coord of before it. Where the coord changed, each
/// child of `leased` (the children whose exterior lease this realm holds) is owed its lineage: one whose node this realm
/// knows is told at once, and for another one the child's realm head is read, whose answer states it. A child that did
/// not hear is told again by F8-13's cadence, and the child's facts pay the debt, as after an adoption. A realm that
/// holds no lease of its own yet states nothing: its own lease states each owed child ([`state_owed_at_affirm`]).
///
/// The walk over the leased children runs once for each new ancestry, never at a tick.
///
/// **Example.** A carrier with ten small ships in its bay crosses from System 7 into the galaxy. The galaxy tells the
/// carrier its new lineage, and the carrier tells each of the ten ships once.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tell_leased_children(
    coord_before: &RealmCoord,
    leased: &BTreeMap<RealmId, Fence>,
    child_nodes: &BTreeMap<RealmId, NodeId>,
    config: &StubConfig,
    realm_fence: Option<Fence>,
    at: (UniverseTick, TickId),
    owed: &mut LineageOwed,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    if *coord_before == config.own_coord {
        return;
    }
    for child in leased.keys().copied() {
        lineage_owed(child, owed);
        stats.lineage_owed_at_ancestry += 1;
        let node = child_nodes.get(&child).copied();
        if node.is_none() {
            read_child_head(child, config, outbox);
        }
        state_lineage_if_owed(child, node, config, realm_fence, at, owed, outbox, stats);
    }
}

/// ★ F8-5, PART (c): A MISROUTED LIVE BIT OF AN OWED CHILD READS ITS HEAD. The child names another parent, so it did
/// not hear its lineage: this realm reads the child's realm head, and the reply states the lineage again. A child that
/// this realm does not owe reads nothing. Example: the statement to a ship was lost; the ship's next live bit (about
/// half a second later) still names the galaxy, and System 7 tells the ship again. ★ F8-13: the bit proves that the
/// child speaks and did not hear, so the wait of the last statement goes back to one retry interval.
pub(crate) fn read_if_owed(
    child: RealmId,
    config: &StubConfig,
    owed: &mut LineageOwed,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    if !owed.0.contains(&child) {
        return;
    }
    if let Some(said) = owed.1.get_mut(&child) {
        said.wait = said.wait.min(config.realm_recheck_interval);
    }
    stats.lineage_misroute_reads += 1;
    read_child_head(child, config, outbox);
}

/// THE CHILD RECEIVES a lineage statement at the shard's local tick `now`. Misrouted (not about me) ⇒ refused, counted.
/// From the node my exterior head names ⇒ applied at once. From anybody else ⇒ held, and my exterior head re-read;
/// the reply applies it, keeps it or discards it (`apply_pending_lineage`).
///
/// ★ F8-13 (the step 1 plan's §3.114 item 9 (j)): THE NEWEST STATEMENT WINS. A statement from a node that the directory
/// does not name, whose tick is older than that of the statement this realm applied last or holds, is late: it is
/// dropped and counted (`lineage_late`). A parent that is right although its clock runs behind says it again, and the
/// directory names it by then.
///
/// ★ F8-14a (ADDED after the review of its code; the step 1 plan's §3.115 item 3 (f)): the known parent can state two
/// names, because it moved itself, so its statement that is older than its last one applied is late too.
///
/// **Example.** A carrier jumps from System 7 through the galaxy to the home planet. The galaxy's statement of tick 100
/// comes after the planet's statement of tick 130: the carrier drops it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_lineage_stated(
    ls: LineageStated,
    from: NodeId,
    now: TickId,
    config: &mut StubConfig,
    regions: &mut RealmRegions,
    parent_node: &mut ParentRealmNode,
    side: &mut LineageSide<'_>,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    if ls.child.lowered() != config.realm {
        stats.lineage_misrouted += 1;
        return;
    }
    let applied = side.pending.1;
    if parent_node.0 == Some(from) {
        if applied.is_some_and(|(node, at)| (node == from) & (ls.at < at)) {
            stats.lineage_late += 1;
            return;
        }
        apply_lineage(ls, from, config, regions, parent_node, side, stats);
        return;
    }
    if let Some(key) = DirectoryKey::exterior_of(config.realm) {
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::Directory(DirectoryOp::HeadRead { key }),
        );
    }
    let held_at = side.pending.0.as_ref().map(|held| held.stated.at);
    if held_at
        .max(applied.map(|(_, at)| at))
        .is_some_and(|newest| ls.at < newest)
    {
        stats.lineage_late += 1;
        return;
    }
    stats.lineage_held_unattested += 1;
    side.pending.0 = Some(HeldLineage {
        stated: ls,
        from,
        since: now,
    });
}

/// The directory answered about the exterior key `answered` at the shard's local tick `now`, and `parent_node` holds the
/// answer. A held statement from the node that it names is applied. ★ F8-13 (§3.114 item 9 (e)): an answer about another
/// ship's key decides nothing, and one that names another node keeps the statement until the parent has said it again
/// ([`said_again_within`]); then it is discarded — the directory did not name its sender.
pub(crate) fn apply_pending_lineage(
    answered: DirectoryKey,
    now: TickId,
    config: &mut StubConfig,
    regions: &mut RealmRegions,
    parent_node: &mut ParentRealmNode,
    side: &mut LineageSide<'_>,
    stats: &mut StubStats,
) {
    if DirectoryKey::exterior_of(config.realm) != Some(answered) {
        return;
    }
    let Some(held) = side.pending.0.take() else {
        return;
    };
    if parent_node.0 == Some(held.from) {
        apply_lineage(
            held.stated,
            held.from,
            config,
            regions,
            parent_node,
            side,
            stats,
        );
    } else if now.0.saturating_sub(held.since.0) < said_again_within(config) {
        side.pending.0 = Some(held);
    } else {
        stats.lineage_discarded += 1;
    }
}

fn apply_lineage(
    ls: LineageStated,
    from: NodeId,
    config: &mut StubConfig,
    regions: &mut RealmRegions,
    parent_node: &mut ParentRealmNode,
    side: &mut LineageSide<'_>,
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
    // ★ F8-13 (§3.114 item 9 (j)): no older statement waits on, and a later one is compared with this one's tick.
    *side.pending = PendingLineage(None, Some((from, ls.at)));
    side.stated.0 = None;
    // ★ F8-5, part (d): the reach goes out again too, so the new parent holds it (and its debt is paid by it).
    side.reach.0 = None;
    // ★ F8-13 (§3.114 item 9 (b)): the picture goes out again too, under the new name. A quiet picture is said once in
    // each beat, and the one that carried the old name was refused, so without this the new parent had none for up to one
    // beat.
    side.relay.0 = None;
    side.was_occupied.0 = false;
    if let Some(p) = new_parent {
        regions.reparent_own(p);
    }
    stats.lineage_applied += 1;
}

/// The parent's debt begins at an adoption, and (F8-5) at a lease newly given. ★ F8-13: a new debt is news to the
/// child, so no wait of an older statement holds.
pub(crate) fn lineage_owed(child: RealmId, owed: &mut LineageOwed) {
    owed.0.insert(child);
    owed.1.remove(&child);
}

#[allow(dead_code)]
type Lease = ExteriorAuthority;
