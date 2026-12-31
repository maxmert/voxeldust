//! THE HAND-OFF HOLD LEDGER: what a shard still speaks for after it has stopped owning it.
//!
//! Owns: the per-`(subject, end)` holds a shard opens when it is a party to a crossing, their
//! budget, and the two questions they answer — does this realm still count the subject at its Empty
//! gate, and does its retained ghost still emit. Without them a shard goes silent the instant it
//! stops owning a subject, which is exactly the moment a crossing is happening and the moment
//! seamlessness is strictest.
//!
//! Does NOT own: a pose. The subject's pose is the retained ghost dot's, full stop — a copy kept
//! here would be a second store that only provably agrees today. RAM-only by design: a hold is a
//! live-crossing courtesy, and the crossing's own machinery carries the correctness.

use super::Dot;
use bevy_ecs::prelude::Resource;
use std::collections::BTreeMap;
use vd_core::{EntityId, Fence, TickId};

/// How long the hold of a source lives ([`crate::stub::source_hold`]), in ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HoldLife {
    /// In all, from its beginning on. With none no hold ever opens.
    pub(crate) ticks: u32,
    /// Behind the word of the take-over ([`vd_wire::channels::copy_ticks`]).
    pub(crate) copy: u64,
}

/// WHICH END of a hand-off this shard is holding — never a shard KIND (HR3). The compound key
/// `(EntityId, HoldRole)` is what lets a SAME-NODE re-home hold BOTH ends at once; a bare entity key
/// could not express that, and a same-node re-home is the common case on a co-hosting shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HoldRole {
    /// This shard is handing the subject AWAY.
    Source,
    /// This shard is RECEIVING the subject.
    Dest,
}

/// One in-progress hand-off this shard is a party to.
///
/// WHY IT EXISTS: without it a shard goes SILENT the instant it stops owning a subject — it stops keeping
/// the destination's children warm (the keep-alive is cleared when it applies the ordered `Demote`, see
/// `on_saga_demote`) and its own realm can go EMPTY mid-window, muting the SL7 `ChildLive` beat its parent's
/// liveness rides on (`speaks_for` is what keeps a held subject counting as presence until the take-over
/// lands). Since the render clock started driving what is drawn, a realm whose feed stops now FREEZES at
/// its last pose rather than drifting — and it would freeze at exactly the moment a crossing happens,
/// which is when the seamlessness rule is strictest.
///
/// ARMED BY `handoff_hold_ttl_ticks`: every helper below returns immediately at `0`, so a shard with an
/// unarmed budget behaves exactly as it did before the ledger existed. ★ F8-16a: an armed hold lasts for
/// [`crate::stub::source_hold`], as long as the hand-over's rows live.
///
/// NO POSE HERE (FG-2). The subject's pose is the retained ghost dot's, full stop — the dot is the single
/// pose truth (slice F deleted its last cross-shard writer, `refresh_source_ghost`, with the whole fed-ghost
/// pose feed; the surviving writers are the input integrator and the crossing adopt). ★ AMENDED by F8-16a (the
/// step 1 plan's §3.124 item 3): while the hold is open this shard steps that dot on by the hold rule, for one
/// window from the record's tick, and then it stands at the seam (`stub::walker`). The destination steps the same
/// record by the same rule, so the picture goes on, and nobody is told a pose. A copy kept here would
/// be a second store that would only provably agree today, which is precisely the kind of agreement that
/// stops holding the day someone adds a writer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandoffHold {
    /// The fence the TAKE-OVER will carry. A hold is closed by a FENCE COMPARE against this, never by a
    /// boolean latch — a PRIOR crossing's replayed take-over must be structurally refused rather than
    /// silently honoured, which on an at-least-once mesh is a reachable delivery, not a hypothetical.
    pub takeover_fence: Fence,
    /// The local tick this hold OPENED. The budget is TOTAL from here: a same-fence re-open leaves it
    /// untouched, so a saga re-drive heartbeat can never keep a realm alive forever.
    pub opened_at: TickId,
    /// ★ F8-16a: the local tick in which the take-over's word came, or a head that names a later owner. The hold ends
    /// [`HoldLife::copy`] ticks later.
    pub taken_at: Option<TickId>,
    /// ★ F8-16a: the new owner deleted this shard's copy at this fence while the hold was open. The copy goes with the
    /// hold ([`note_delete`]).
    pub deleted_at: Option<Fence>,
}

/// The in-progress hand-offs this shard is a party to, keyed by `(subject, which end)`. RAM-only by
/// design — a hold is a live-crossing courtesy, not a durable fact; a shard restart legitimately drops
/// every one of them and the crossing's own machinery (which IS durable) carries the correctness.
#[derive(Resource, Default, Debug)]
pub struct HandoffHolds(pub BTreeMap<(EntityId, HoldRole), HandoffHold>);

/// What [`open_hold`] did — returned rather than inferred so a test asserts the exact arm instead of a
/// shape. The five arms are the whole state space and each is separately reachable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldOutcome {
    /// `ttl == 0` — the inert arm every rig takes today.
    Inert,
    /// No hold existed for this `(subject, end)`.
    Opened,
    /// A hold existed at an OLDER take-over fence — a genuinely newer crossing replaces it.
    Superseded,
    /// A hold existed at the SAME fence — a re-delivered Demote for the crossing already recorded. The
    /// budget is deliberately NOT restarted; that is the whole immortality guard.
    Refreshed,
    /// A hold existed at a NEWER fence — a delayed redelivery of a PRIOR crossing arriving after a second
    /// crossing already opened a fresh hold. Refused, because honouring it would rewind the ledger to a
    /// crossing that has already been superseded.
    RefusedStale,
}

/// Open (or update) a hold. Monomorphic; every arm separately reachable and separately asserted. The
/// compare reads the stored FENCE (not the entry) so the same-fence arm has nothing to bind and nothing
/// to write — THE IMMORTALITY GUARD is that `opened_at` survives a re-delivered Demote untouched, so a
/// saga that re-drives its demote every tick can never extend its own budget.
pub(crate) fn open_hold(
    holds: &mut HandoffHolds,
    key: (EntityId, HoldRole),
    takeover_fence: Fence,
    now: TickId,
    life: HoldLife,
) -> HoldOutcome {
    if life.ticks == 0 {
        return HoldOutcome::Inert; // the disarmed arm: nothing is ever inserted
    }
    let opened = HandoffHold {
        takeover_fence,
        opened_at: now,
        taken_at: None,
        deleted_at: None,
    };
    match holds.0.get(&key).map(|h| h.takeover_fence) {
        None => {
            holds.0.insert(key, opened);
            HoldOutcome::Opened
        }
        Some(existing) if takeover_fence > existing => {
            holds.0.insert(key, opened);
            HoldOutcome::Superseded
        }
        Some(existing) if takeover_fence == existing => HoldOutcome::Refreshed,
        Some(_) => HoldOutcome::RefusedStale,
    }
}

/// Note a POSITIVE take-over proof: an owner of the thing at the hold's fence or at a newer one. A stale proof (a replayed
/// take-over from a superseded crossing) leaves the hold as it is, and a repeated one leaves the first one's tick.
///
/// ★ A NEWER FENCE PROVES IT TOO (F8-16a, found on the real path): a re-home lands the thing at the fence of its own commit.
/// Example: a player floats down to a planet, and the gateway does not hear the planet's computer, so the player has no slot
/// there. After 24 ticks the orchestrator lands the player from its record at fence 4. System 7's copy waited for a
/// take-over at fence 3 and stood in the picture until its rows' life ended, 13 s later.
///
/// ★ F8-16a (the step 1 plan's §3.124 item 3): THE HOLD ENDS [`HoldLife::copy`] TICKS LATER, at the prune, which tells each client
/// once that the copy went. Before, the hold ended here, so the last row of the old realm stood one tick before the first
/// row of the new one, and a player's picture had no tick at which it could change without a jump. Example: a player
/// floats out of the third planet at 30 km/s. The planet's picture still shows the player in the tick of System 7's first
/// row, and in the two ticks behind it.
///
/// The proof is the destination's ghost feed, which a SAME-NODE re-home does not send (there is nobody to
/// send it to). Such a hold therefore runs to its budget rather than closing early — harmless, because on
/// one shard the subject is simply Owned again by the receiving realm, so both consumers already answer
/// yes through ownership and the stale entry only sits there until the prune takes it.
pub(crate) fn note_take_over(
    holds: &mut HandoffHolds,
    key: (EntityId, HoldRole),
    proof: Fence,
    now: TickId,
) -> bool {
    let hold = holds.0.get_mut(&key);
    let hold = hold.filter(|h| h.takeover_fence <= proof);
    hold.map(|h| h.taken_at.get_or_insert(now)).is_some()
}

/// ★ THE DELETE OF THE COPY WHILE ITS HOLD IS OPEN (F8-16a; the step 1 plan's §3.124 item 3; found by a review): whether
/// the copy goes with the hold, and not now. The delete is a word of the new owner, so it proves the take-over too, and
/// the copy has its last ticks ([`HoldLife::copy`]) in the picture. A delete with no open hold, or one of an older hand-over, is not
/// this rule's.
///
/// **Example.** A player floats out of the planet while the star system's computer is cut off for a moment, so the player
/// crosses 17 m late, farther than they can come back. The star system's computer deletes the planet's copy in the tick in
/// which it takes the player over. A friend at the planet's edge sees the player for three ticks more, until the star
/// system's own picture shows them. Before, the player was gone for two ticks.
pub(crate) fn note_delete(
    holds: &mut HandoffHolds,
    entity: EntityId,
    fence: Fence,
    now: TickId,
) -> bool {
    let key = (entity, HoldRole::Source);
    let is_open = note_take_over(holds, key, fence, now);
    if let Some(hold) = holds.0.get_mut(&key).filter(|_| is_open) {
        hold.deleted_at = Some(fence);
    }
    is_open
}

/// Close a hold unconditionally — the terminals where the subject is simply gone (a detach, an abort, a
/// realm losing its lease). No fence to compare against, because there is no take-over to prove.
pub(crate) fn close_hold(holds: &mut HandoffHolds, key: (EntityId, HoldRole)) -> bool {
    holds.0.remove(&key).is_some()
}

/// Whether a hold is still inside its budget, ★ and, once the take-over's word came, inside the copy's last
/// ticks ([`HoldLife::copy`], F8-16a). `saturating_sub` makes a BACKWARDS clock read as age zero (still live) rather than
/// wrapping to a colossal age and expiring everything at once.
pub(crate) fn hold_live(h: &HandoffHold, now: TickId, life: HoldLife) -> bool {
    let age = |at: TickId| now.0.saturating_sub(at.0);
    (age(h.opened_at) < u64::from(life.ticks)) & h.taken_at.is_none_or(|at| age(at) < life.copy)
}

/// Drop every expired hold, returning the DROPPED KEYS, ★ each with the delete that waited for its end
/// ([`HandoffHold::deleted_at`]). Called UNGATED at the top of the inbound
/// pass so an expired hold is reclaimed even on a shard that has lost its lease and is doing
/// nothing else. The keys go back to the caller because an expired SOURCE hold is a leaver-vanish
/// moment (slice F): the retained ghost stops emitting the instant the hold dies, and the
/// bystanders' clients must be told — the TTL backstop covers the take-over proof that never
/// arrives (a logout mid-crossing kills the dest dot before it can send one). ★ F8-16a: a hold whose
/// take-over's word came ends here too, [`HoldLife::copy`] ticks behind that word.
pub(crate) fn prune_holds(
    holds: &mut HandoffHolds,
    now: TickId,
    life: HoldLife,
) -> Vec<((EntityId, HoldRole), Option<Fence>)> {
    let mut dropped = Vec::new();
    holds.0.retain(|key, h| {
        let live = hold_live(h, now, life);
        if !live {
            dropped.push((*key, h.deleted_at));
        }
        live
    });
    dropped
}

/// Is this shard STILL PARTY to a hand-off of `entity` — i.e. has it let go of the subject but not yet
/// seen the take-over land? THE ARMED CONSUMER SIDE of the ledger, and the answer to two questions that
/// used to be answered by ownership alone: does this realm still count the subject at its Empty gate
/// (so its one-bit `ChildLive` heartbeat keeps beating — no pose crosses; the per-occupant position
/// up-relay is DELETED, Step 5 slice D), and does this realm still count itself occupied.
///
/// Freshness is re-checked here rather than trusted from the inbound prune, because the prune runs on
/// inbound and this runs during the authoring pass — a hold that aged out between them must read expired
/// at the moment it is USED, never one tick late.
#[must_use]
pub(crate) fn handing_over(
    holds: &HandoffHolds,
    entity: EntityId,
    now: TickId,
    life: HoldLife,
) -> bool {
    holds
        .0
        .get(&(entity, HoldRole::Source))
        .is_some_and(|h| hold_live(h, now, life))
}

/// Does this shard still SPEAK FOR this occupant — because it owns them, or because it is mid-hand-off
/// of them? ONE answer serving both places that used to ask "do we own them": whether this realm's
/// one-bit occupancy heartbeat keeps beating to its parent, and whether this realm considers itself
/// occupied (the Empty gate). Both are LOCAL — no pose leaves the shard (the per-occupant up-relay is
/// DELETED, Step 5 slice D). Deriving them from one predicate is what stops a realm reporting itself
/// empty in the same tick its bit still says someone is here.
///
/// ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (b); D-PHYS-1 (ffffffff)): A PAUSED COPY COUNTS TOO
/// ([`Authority::holds`](crate::authority::Authority::holds)). After a resume the realm holds each paused player, and
/// the player's own head has not answered yet. Before F8-13 such a player looked at nothing and occupied nothing for
/// that round trip, so a realm that held only paused players reported itself empty (ruling PH52: a realm that holds a
/// player never stops). Example: System 7 holds one player and comes back after an outage of 6 s; it never reports
/// `Empty`, and the player's window keeps each planet that it held.
///
/// Bitwise `|`, never `||` — both operands' false arms stay coverable (HR5). At a disarmed budget the
/// right operand is constant-false and this reduces to the copies that this shard holds.
#[must_use]
pub(crate) fn speaks_for(holds: &HandoffHolds, d: &Dot, now: TickId, life: HoldLife) -> bool {
    d.authority.holds() | handing_over(holds, d.entity, now, life)
}
