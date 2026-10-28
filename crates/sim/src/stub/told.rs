//! ★ WHAT A PARENT TELLS ITS CHILD ABOUT ITSELF (the star system's physics, rulings B136, B137 Q3, B139, B140; SL1 clause
//! 2 — the downward statement core's vocabulary reserved).
//!
//! The star system computes each bodied child's whole charter — what it IS and how it MOVES — with the one generator's
//! laws, and TELLS it: the child never derives its own (B140). The parent states it to the node the directory names for
//! the child, on every head read of the child (the lineage statement's rhythm), so a lost statement heals at the next
//! read and a child that boots later is told at its first. The child holds it as a stamped, read-only reading (clause 2):
//! applied only from the node the directory names as its parent realm's, only for its own world, only with a parent fence
//! no older than the one it holds — and never passed on (clause 4).
//!
//! Example: the home system's shard reads the home planet's head, learns its node and tells it its charter (gravity
//! 9 818 mm/s², day 259 597 s, tilt cosine 586/1024, …); the planet's shard, which knew nothing of its own motion, now
//! holds the charter its world is solved from.

use super::realm_head::{ChildRealmNodes, ParentRealmNode, RealmAuthority};
use super::{StubConfig, StubStats};
use crate::io::MsgClass;
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use vd_core::frame::FramePlacement;
use vd_core::ids::UniverseTick;
use vd_core::look::BodyCharter;
use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId};
use vd_wire::intershard::{InterShardFlow, PlacementTold, Told, ToldRow};

/// The world a told statement belongs to: the generator's declared tag, planted by the boot; a statement of another world
/// is refused. Zero on a rig, which tells and is told nothing.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorldTag(pub u64);

/// THE CHILD'S SIDE: the charter its parent told it, with the parent's fence and the instant — `None` until told.
#[derive(Resource, Debug, Default)]
pub struct ToldCharter(pub Option<HeldCharter>);

/// One told charter, as the child holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldCharter {
    /// The charter itself — what this realm's body IS and how it moves, as its parent computed it.
    pub charter: BodyCharter,
    /// The fence of the parent that told it (a deposed parent's later word is refused).
    pub parent_fence: Fence,
    /// The instant it was told.
    pub at: UniverseTick,
}

/// ★ THE CHILD'S SIDE, LIVE (ruling B137 Q3): the row its parent authored for it, the newest held — `None` until told.
/// A stamped, read-only reading (SL1 clause 2): its consumers read only what it says about this realm's own turning, and
/// past its bound it is refused (clause 6, [`turn_of_told`]).
#[derive(Resource, Debug, Default)]
pub struct ToldPlacement(pub Option<HeldRow>);

/// One told row, as the child holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeldRow {
    /// The row its parent authored for it, read back off its grids.
    pub placement: FramePlacement,
    /// The fence of the parent that told it.
    pub parent_fence: Fence,
    /// The instant the parent authored it.
    pub at: UniverseTick,
}

/// Both sides' stores, bundled so the dispatch stays legible.
pub(crate) struct ToldSide<'a> {
    pub world: WorldTag,
    pub held: &'a mut ToldCharter,
    pub row: &'a mut ToldPlacement,
    pub charters: &'a super::window::ChildCharters,
}

/// THE PARENT'S SIDE: tell `child` its charter at the node the directory just named for it, when this realm holds one for
/// it. Called from the child-head reply arm, so it re-tells on every read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tell_charter(
    child: RealmId,
    node: Option<NodeId>,
    config: &StubConfig,
    realm_fence: Option<Fence>,
    world: WorldTag,
    tick: UniverseTick,
    charters: &super::window::ChildCharters,
    outbox: &mut OutboundBox,
    stats: &mut StubStats,
) {
    let (Some(node), Some(parent_fence), Some(bag)) = (node, realm_fence, charters.0.get(&child))
    else {
        return;
    };
    outbox.push_flow(
        node,
        MsgClass::Saga,
        &InterShardFlow::PlacementTold(PlacementTold {
            child: config.own_coord.child(vd_core::worldgen::level_of(child)),
            parent_fence,
            at: tick,
            world: world.0,
            told: Told::Charter { bag: bag.clone() },
        }),
    );
    stats.told_sent += 1;
}

/// THE CHILD'S SIDE: a statement its parent made about it. Refused and counted when it names another realm, comes from a
/// node the directory does not name as the parent's, belongs to another world, carries an older parent fence than the one
/// held, or does not decode; held otherwise (the newest wins). A charter and a live row are held apart, each the newest of
/// its kind.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_placement_told(
    pt: PlacementTold,
    from: NodeId,
    config: &StubConfig,
    parent_node: &ParentRealmNode,
    world: WorldTag,
    held: &mut ToldCharter,
    row: &mut ToldPlacement,
    stats: &mut StubStats,
) {
    if pt.child.lowered() != config.realm {
        stats.told_misrouted += 1;
        return;
    }
    if parent_node.0 != Some(from) {
        // Not attested: the directory has not named this sender as my parent's holder (yet). Nothing is held — the
        // parent re-tells on its next read of my head.
        stats.told_unattested += 1;
        return;
    }
    if pt.world != world.0 {
        stats.told_other_world += 1;
        return;
    }
    match pt.told {
        Told::Charter { bag } => hold_charter(bag, pt.parent_fence, pt.at, held, stats),
        Told::Row(told) => hold_row(told, pt.parent_fence, pt.at, row, stats),
    }
}

/// A told charter, held when its parent fence is no older than the one held.
fn hold_charter(
    bag: Vec<u8>,
    parent_fence: Fence,
    at: UniverseTick,
    held: &mut ToldCharter,
    stats: &mut StubStats,
) {
    if held
        .0
        .as_ref()
        .is_some_and(|h| h.parent_fence > parent_fence)
    {
        stats.told_stale += 1;
        return;
    }
    let Ok(Some(charter)) = vd_core::look::charter_of_bag(&bag) else {
        stats.told_undecodable += 1;
        return;
    };
    held.0 = Some(HeldCharter {
        charter,
        parent_fence,
        at,
    });
    stats.told_applied += 1;
}

/// A told row, held when it is newer — by parent fence, then instant — than the one held (a late datagram of the
/// unreliable carrier is refused, never a step back).
fn hold_row(
    told: ToldRow,
    parent_fence: Fence,
    at: UniverseTick,
    row: &mut ToldPlacement,
    stats: &mut StubStats,
) {
    if row
        .0
        .as_ref()
        .is_some_and(|h| (h.parent_fence, h.at) >= (parent_fence, at))
    {
        stats.told_row_stale += 1;
        return;
    }
    row.0 = Some(HeldRow {
        placement: told.placement(),
        parent_fence,
        at,
    });
    stats.told_row_applied += 1;
}

/// The instant of the last book whose rows this parent told: a book is told once (a tick that authors no newer book —
/// a catch-up's repeat — tells nothing; MEASURED in the cluster, 54 % of the rows a planet received were such repeats).
#[derive(Resource, Debug, Default)]
pub struct ToldRowsAt(pub Option<UniverseTick>);

/// ★ THE PARENT'S SIDE, LIVE (ruling B137 Q3): each tick, right after the one writer authored this realm's book, tell each
/// RUNNING child this realm holds a node for its own row — on the unreliable carrier, the next book restating it whole. A
/// short list (the children whose heads were read), never a walk of every child (SL9). Each book is told once. A rig
/// (world tag nought) tells nothing, as it tells no charter.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tell_rows(
    config: Res<StubConfig>,
    placements: Res<super::placement::Placements>,
    child_nodes: Res<ChildRealmNodes>,
    authority: Res<RealmAuthority>,
    world: Res<WorldTag>,
    mut told_at: ResMut<ToldRowsAt>,
    mut outbox: ResMut<OutboundBox>,
    mut stats: ResMut<StubStats>,
) {
    let (Some(fence), Some(book), true) =
        (authority.0, placements.0.head(config.realm), world.0 != 0)
    else {
        return;
    };
    if told_at.0 == Some(book.at()) {
        return;
    }
    told_at.0 = Some(book.at());
    for (child, node) in &child_nodes.0 {
        let Some(row) = vd_core::pose::frame_for_realm(*child, Some(config.realm))
            .and_then(|frame| book.of(frame))
        else {
            continue;
        };
        outbox.push_flow(
            *node,
            // The UNRELIABLE shard-to-shard carrier, as the child's own drive rides up it: the next tick restates the
            // whole row, so a lost datagram is corrected before anybody could read the gap.
            MsgClass::SignalDelta,
            &InterShardFlow::PlacementTold(PlacementTold {
                child: config.own_coord.child(vd_core::worldgen::level_of(*child)),
                parent_fence: fence,
                at: book.at(),
                world: world.0,
                told: Told::Row(ToldRow::of(&row)),
            }),
        );
        stats.told_rows_sent += 1;
    }
}

/// ★ THE FRAME'S OWN TURN, READ OFF THE TOLD ROW (ruling B137 Q1: the planet's physics reads its spin rate from its
/// parent, never generates it): the angular velocity the parent authored, carried into this realm's OWN axes
/// (`q⁻¹·ω`), while the row is within the drive's own stale bound (D-SL1-2's third fence, SL1 clause 6); past it the turn
/// is refused — the turning terms stop and the lapse is counted and said aloud. Runs before the one writer, so the
/// integrator reads the turn of the row held as the tick begins.
///
/// **Example.** The home planet's row says it turns at 2.42 × 10⁻⁵ rad/s about its tilted pole in the system's axes; in
/// its own axes that is `(0, 0, 2.42 × 10⁻⁵)`, the rate its children's Coriolis and centrifugal terms read.
pub(crate) fn turn_of_told(
    clock: Res<ClockSample>,
    row: Res<ToldPlacement>,
    mut turn: ResMut<super::drive::FrameTurn>,
    mut stats: ResMut<StubStats>,
) {
    let fresh = row.0.filter(|h| {
        clock.universe_tick.0.saturating_sub(h.at.0) <= super::drive::DRIVE_STALE_AFTER_TICKS
    });
    let now = fresh.map(|h| h.placement.orientation.inverse() * h.placement.angular_velocity);
    if now.is_none() && turn.0.is_some() {
        stats.told_row_lapsed += 1;
        tracing::warn!(
            realm_tick = clock.universe_tick.0,
            "the parent's told row is past its bound: the turning terms stop until it is told again"
        );
    }
    turn.0 = now;
}
