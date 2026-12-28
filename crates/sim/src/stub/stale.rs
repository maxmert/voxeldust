//! ★ F7-4, THE STALE HOLDER (ruling PH66; the step 1 plan's §3.96 item 3 (c); the track's decisions under PH30, NOT A
//! RULING): a shard that holds a thing at a fence older than the head of the thing's own key, where the head names
//! another holder, stops holding the thing there. The order to demote that would have stopped it never came (window 2:
//! the orchestrator died between a late promote and its order, after the hand-over ended), and the head comes in answer
//! to the next refused renewal of the thing's lease (D-3's net, at the orchestrator's directory).
//!
//! Owns: the rule for a player's owned copy ([`stale_copy_at_head`]), the rule for a hull that this realm holds by a
//! lease ([`stale_hull_at_head`]), ★ and the rule for a copy whose new owner speaks before the order to demote comes
//! ([`ends_at_the_new_owners_word`], F8-16a).
//!
//! Does NOT own: the other rules of a head (the caller's arms: a head that names this shard, a head with no record
//! (F6-2), a paused thing (F8-3, F7-2), F1b's berth row), the release of a hull (`stub::exterior::release_exterior`),
//! nor the order to demote (`stub::saga_arms::on_saga_demote`). It names no kind of thing and no kind of realm: a copy
//! and a hull each follow the head of their own key, and the one test is the same for both (another holder, a newer
//! fence, no crossing here whose order can still be on its way, `CrossingProgress::awaits_its_order`).
//!
//! **Example.** The galaxy's shard took a player's promote at fence 2 and lost only its acknowledgement. A re-home took
//! the player back to System 7 at fence 3, and the orchestrator died before the order reached the galaxy. At its next
//! renewal of the player's lease at fence 2 the galaxy gets the player's head, which names System 7 at fence 3. The
//! galaxy's copy becomes a ghost of System 7's copy, so one shard simulates the player again.

use crate::authority::{Authority, AuthorityCmd};
use crate::stub::{
    Dot, HandoffHolds, HoldRole, RequestInFlight, StubStats, note_take_over, open_hold,
};
use vd_core::{EntityId, Fence, NodeId, SessionId, TickId};
use vd_wire::seams::directory::{AuthorityRef, OwnerRecord};

/// The holds of this shard, and how many ticks the hold of a source lives ([`crate::stub::source_hold_ticks`]).
pub(crate) type SourceHolds<'a> = (&'a mut HandoffHolds, u32);

/// ★ A COPY THAT HEARS OF ITS THING'S NEW HOLDER BY THE DIRECTORY'S HEAD (F8-16a; the step 1 plan's §3.124 items 3 and 6;
/// a review found both cases). The head at `fence` says what the order to demote says, and that order can come later, or
/// never. The copy is a ghost already; what it had here ends as at the order:
/// - its crossing in flight here ends, so its request is not said again;
/// - a copy whose thing this shard's flush handed over is the source's copy: its hold opens, so it goes on in this
///   realm's picture until the take-over's word. The new owner's delete ends the copy. ★ Where the head is of a LATER owner,
///   past the first commit behind the copy's own fence, the thing left the realm behind the edge too, and that owner says
///   nothing to this shard: the copy has its last ticks, as behind the take-over's word (FOUND by a reader);
/// - any other copy holds nothing of its thing, and its life as a tombstone starts (it leaves after the rows' life).
///
/// **Example.** A player's record left System 7 for the galaxy, and System 7's line to the orchestrator was cut for four
/// seconds, so System 7 paused. When the line is back, the player's own head names the galaxy one tick before the order to
/// demote comes. Before, System 7's picture lost the player in that tick, and System 7 asked for the crossing again and
/// again, each 2.85 s.
pub(crate) fn ends_at_the_head(
    session: SessionId,
    dot: &Dot,
    (fence, at_tick): (Fence, TickId),
    in_flight: &mut RequestInFlight,
    (holds, hold_ticks): SourceHolds<'_>,
    tombs: &mut crate::stub::waiting::Tombstones,
    stats: &mut StubStats,
) {
    let was_in_flight = in_flight.0.remove(&dot.entity).is_some();
    stats.crossing_latches_cleared += u64::from(was_in_flight);
    if crate::stub::kinds::is_handed_over(dot) {
        let key = (dot.entity, HoldRole::Source);
        open_hold(holds, key, fence, at_tick, hold_ticks);
        if fence > dot.entity_fence.next() {
            let _ = note_take_over(holds, key, fence, at_tick);
        }
    } else {
        tombs.start(session, crate::stub::waiting::TombState::of(dot), at_tick.0);
    }
}

/// ★ THE STALE HOLDER'S RULE FOR A PLAYER'S COPY (§3.96 item 3 (c)). `record` is the head of the player's key, and it
/// names another holder (the caller's test). An owned copy of the player here at a fence older than the head's:
/// - where a crossing of the player here awaits its order (`awaits_its_order`, the caller's
///   `CrossingProgress::awaits_its_order`), waits for it, counted by `stale_heads_in_flight`.
/// - else becomes a ghost of the head's holder at the head's fence (`Owned -> Paused -> Ghost`), counted by
///   `stale_copies_fenced`. It says nothing to the gateway (the gateway's route names the holder already). ★ F8-16a:
///   what it had here ends as at the order to demote ([`ends_at_the_head`]).
///
/// Any other copy (no owned copy, or a fence that is not older) stays as it is. Monomorphic (HR5).
#[allow(clippy::too_many_arguments)]
pub(crate) fn stale_copy_at_head(
    entity: EntityId,
    record: &OwnerRecord,
    at_tick: TickId,
    awaits_its_order: bool,
    in_flight: &mut RequestInFlight,
    holds: SourceHolds<'_>,
    dots: &mut crate::stub::Dots,
    stats: &mut StubStats,
) {
    // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 item 3 (b)): the fenced copy is a tombstone.
    let crate::stub::Dots(dots, indexes) = dots;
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
    if awaits_its_order {
        stats.stale_heads_in_flight += 1;
        return;
    }
    dot.authority = fenced(dot.authority, record.fence, at_tick);
    stats.stale_copies_fenced += 1;
    let tombs = &mut indexes.tombs;
    ends_at_the_head(
        session,
        dot,
        (record.fence, at_tick),
        in_flight,
        holds,
        tombs,
        stats,
    );
}

/// ★ A WORD OF THE NEW OWNER PROVES THE COMMIT, SO IT DOES HERE WHAT THE ORDER TO DEMOTE DOES (F8-16a; the step 1 plan's
/// §3.124 items 3 and 6; FOUND by the sweep of random faults). The new owner of `entity` at `fence` says that it took the
/// thing over, or it deletes this shard's copy, and the order has not come yet: each lane keeps its own order alone, and a
/// source that is cut off for longer than D-3's horizon gives no answer before the promote. Where this shard's copy still
/// holds the thing at an older fence, it becomes a ghost of the new owner, and what it had here ends as at the order
/// ([`ends_at_the_head`]): the hold of a copy that this shard handed over opens, so the word finds the hold that it ends.
/// The order that comes later finds a ghost at its own fence, or no copy, and gets its answer.
///
/// A copy whose fence is not older stays as it is: the thing came back, and the word is late. Counted by
/// `copies_fenced_by_new_owner`. Monomorphic (HR5).
///
/// **Example.** The galaxy's computer is cut off for 15 seconds, and in that moment a player floats down into System 7.
/// System 7 takes the player over and deletes the galaxy's copy. When the cable is back, the delete comes first. Before, it
/// found nothing to delete, so a friend in the galaxy saw the player stand at System 7's edge for 13 seconds more, and
/// the galaxy kept the copy for as long as the player stayed in System 7.
pub(crate) fn ends_at_the_new_owners_word(
    entity: EntityId,
    (fence, at_tick): (Fence, TickId),
    in_flight: &mut RequestInFlight,
    holds: SourceHolds<'_>,
    dots: &mut crate::stub::Dots,
    stats: &mut StubStats,
) {
    let crate::stub::Dots(dots, indexes) = dots;
    let is_left = |dot: &Dot| dot.authority.holds() & (dot.authority.fence() < fence);
    let found = dots
        .copies_of(entity)
        .find(|(_, dot)| is_left(dot))
        .map(|(session, _)| session);
    let Some((session, dot)) =
        found.and_then(|session| dots.get_mut(&session).map(|dot| (session, dot)))
    else {
        return;
    };
    dot.authority = fenced(dot.authority, fence, at_tick);
    stats.copies_fenced_by_new_owner += 1;
    let (at, tombs) = ((fence, at_tick), &mut indexes.tombs);
    ends_at_the_head(session, dot, at, in_flight, holds, tombs, stats);
}

/// A copy that holds its thing, once a new holder at the newer `fence` has it: a ghost of that holder. An owned copy pauses
/// first. Monomorphic (HR5).
fn fenced(holds: Authority, fence: Fence, at_tick: TickId) -> Authority {
    let paused = holds.apply(AuthorityCmd::Pause).unwrap_or(holds);
    let demote = AuthorityCmd::Demote {
        new_owner_fence: fence,
        at_tick,
    };
    paused
        .apply(demote)
        .expect("a copy that holds its thing at an older fence demotes at a newer one")
}

/// Whether a copy is owned at a fence older than the head's. Monomorphic (HR5).
fn owned_older_than(authority: &Authority, record: &OwnerRecord) -> bool {
    matches!(authority, Authority::Owned { fence } if *fence < record.fence)
}

/// ★ THE STALE HOLDER'S RULE FOR A HULL (§3.96 item 3 (c)): whether the caller releases a hull at the head `record` of its
/// own key. A hull that this realm `held` at a fence older than the head's, where the head names another node (`held` is
/// the hull's lease here; ★ F8-16a: with no lease, the fence that its crossing in flight left at,
/// `CrossingProgress::left_at`):
/// - where a crossing of the hull here awaits its order (`awaits_its_order`, as for a copy), waits for it (`false`),
///   counted by `stale_heads_in_flight`; the lease's own rule drops the lease, as before.
/// - else is released (`true`), counted by `stale_hulls_released`: its new holder has it.
///
/// Any other head (this node, no record, a fence that is not newer) and a hull carried with no lease and no crossing keep
/// their rules (`false`). Monomorphic (HR5).
///
/// **Example.** A hull's crossing out of the galaxy was committed, and the order to let it go was lost. The first head that
/// names System 7 takes the galaxy's lease of the hull and waits for the order. The next head past the budget meets no
/// lease, and it still releases the hull.
pub(crate) fn stale_hull_at_head(
    record: Option<&OwnerRecord>,
    self_node: NodeId,
    held: Option<Fence>,
    awaits_its_order: bool,
    stats: &mut StubStats,
) -> bool {
    let stale = match (held, record) {
        (Some(held), Some(head)) => {
            (head.authority != AuthorityRef::Shard(self_node)) & (held < head.fence)
        }
        _ => false,
    };
    if !stale {
        return false;
    }
    stats.stale_heads_in_flight += u64::from(awaits_its_order);
    stats.stale_hulls_released += u64::from(!awaits_its_order);
    !awaits_its_order
}
