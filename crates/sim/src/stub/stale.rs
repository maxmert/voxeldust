//! ★ F7-4, THE STALE HOLDER (ruling PH66; the step 1 plan's §3.96 item 3 (c); the track's decisions under PH30, NOT A
//! RULING): a shard that holds a thing at a fence older than the head of the thing's own key, where the head names
//! another holder, stops holding the thing there. The order to demote that would have stopped it never came (window 2:
//! the orchestrator died between a late promote and its order, after the hand-over ended), and the head comes in answer
//! to the next refused renewal of the thing's lease (D-3's net, at the orchestrator's directory).
//!
//! Owns: the rule for a player's owned copy ([`stale_copy_at_head`]) and the rule for a hull that this realm holds by a
//! lease ([`stale_hull_at_head`]).
//!
//! Does NOT own: the other rules of a head (the caller's arms: a head that names this shard, a head with no record
//! (F6-2), a paused thing (F8-3, F7-2), F1b's berth row), the release of a hull (`stub::exterior::release_exterior`),
//! nor the order to demote (`stub::saga_arms::on_saga_demote`). It names no kind of thing and no kind of realm: a copy
//! and a hull each follow the head of their own key, and the one test is the same for both (another holder, a newer
//! fence, no crossing in flight here).
//!
//! **Example.** The galaxy's shard took a player's promote at fence 2 and lost only its acknowledgement. A re-home took
//! the player back to System 7 at fence 3, and the orchestrator died before the order reached the galaxy. At its next
//! renewal of the player's lease at fence 2 the galaxy gets the player's head, which names System 7 at fence 3. The
//! galaxy's copy becomes a ghost of System 7's copy, so one shard simulates the player again.

use crate::authority::{Authority, AuthorityCmd};
use crate::stub::{ExteriorAuthority, RequestInFlight, StubStats};
use vd_core::pose::RealmId;
use vd_core::{EntityId, NodeId, TickId};
use vd_wire::seams::directory::{AuthorityRef, OwnerRecord};

/// ★ THE STALE HOLDER'S RULE FOR A PLAYER'S COPY (§3.96 item 3 (c)). `record` is the head of the player's key, and it
/// names another holder (the caller's test). An owned copy of the player here at a fence older than the head's:
/// - with no crossing of the player in flight here, becomes a ghost of the head's holder at the head's fence
///   (`Owned -> Paused -> Ghost`), counted by `stale_copies_fenced`. It opens no hold, it leaves the latch as it is,
///   and it says nothing to the gateway (the gateway's route names the holder already).
/// - with a crossing of the player in flight here, waits for its own order, counted by `stale_heads_in_flight`.
///
/// Any other copy (no owned copy, or a fence that is not older) stays as it is. Monomorphic (HR5).
pub(crate) fn stale_copy_at_head(
    entity: EntityId,
    record: &OwnerRecord,
    at_tick: TickId,
    in_flight: &RequestInFlight,
    dots: &mut crate::stub::CopyBook,
    // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 item 3 (b)): the fenced copy is a tombstone.
    tombs: &mut crate::stub::waiting::Tombstones,
    stats: &mut StubStats,
) {
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let found = dots
        .copies_of(entity)
        .find(|(_, d)| (d.entity == entity) & owned_older_than(&d.authority, record))
        .map(|(session, _)| session);
    let Some((session, dot)) =
        found.and_then(|session| dots.get_mut(&session).map(|dot| (session, dot)))
    else {
        return;
    };
    if in_flight.0.contains_key(&entity) {
        stats.stale_heads_in_flight += 1;
        return;
    }
    dot.authority = dot
        .authority
        .apply(AuthorityCmd::Pause)
        .and_then(|paused| {
            paused.apply(AuthorityCmd::Demote {
                new_owner_fence: record.fence,
                at_tick,
            })
        })
        .expect("an owned copy pauses, and a paused copy demotes at a newer fence");
    // ★ F7-9: it holds nothing of the player now, and its life as a tombstone starts (it leaves after the rows' life).
    tombs.start(session, crate::stub::waiting::TombState::of(dot), at_tick.0);
    stats.stale_copies_fenced += 1;
}

/// Whether a copy is owned at a fence older than the head's. Monomorphic (HR5).
fn owned_older_than(authority: &Authority, record: &OwnerRecord) -> bool {
    matches!(authority, Authority::Owned { fence } if *fence < record.fence)
}

/// ★ THE STALE HOLDER'S RULE FOR A HULL (§3.96 item 3 (c)): whether the caller releases the hull `child` at the head
/// `record` of its own key. A hull that this realm holds by a lease at a fence older than the head's, where the head
/// names another node:
/// - with no crossing of the hull in flight here, is released (`true`), counted by `stale_hulls_released`: its new
///   holder has it.
/// - with a crossing of the hull in flight here, waits for its own order (`false`), counted by `stale_heads_in_flight`;
///   the lease's own rule drops the lease, as before.
///
/// Any other head (this node, no record, a fence that is not newer) and a hull carried with no lease keep their rules
/// (`false`). Monomorphic (HR5).
pub(crate) fn stale_hull_at_head(
    child: EntityId,
    record: Option<&OwnerRecord>,
    self_node: NodeId,
    exterior: &ExteriorAuthority,
    in_flight: &RequestInFlight,
    stats: &mut StubStats,
) -> bool {
    let lease = exterior.0.get(&RealmId::Ship(child)).copied();
    let stale = match (lease, record) {
        (Some(lease), Some(head)) => {
            (head.authority != AuthorityRef::Shard(self_node)) & (lease < head.fence)
        }
        _ => false,
    };
    if !stale {
        return false;
    }
    let in_flight_here = in_flight.0.contains_key(&child);
    stats.stale_heads_in_flight += u64::from(in_flight_here);
    stats.stale_hulls_released += u64::from(!in_flight_here);
    !in_flight_here
}
