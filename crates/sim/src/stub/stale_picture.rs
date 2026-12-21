//! ★ F8-7, A PICTURE COPY WHOSE REGISTRAR CAN END IT NO MORE (ruling PH77; the step 1 plan's §3.107; D-PHYS-1 (yyyyy),
//! N2; the track's decisions under PH30, NOT A RULING). At its own demote a source keeps its copy of the thing as the
//! thing's return target (a retained ghost, S1.9 part 3). Only the copy's REGISTRAR, the shard that took the thing from
//! it, ends that copy: by a delete at the band exit, or when its own copy of the thing leaves. Where the registrar can do
//! that no more, the copy stayed for ever (N2). The copy has three forms (§3.107 item 2 (b)): the registrar lost the
//! thing (a crash or a death, (cc)); a re-home took the thing to another shard at a newer fence, whose delete never meets
//! the copy's own fence; the registrar's new life took the thing again at the same fence and registered the copy again
//! (the copy is lawful then).
//!
//! THE RULE: a picture copy asks for its thing's head at the renewal beat, once in each period of the max self-fence
//! grace from its own start tick plus that grace ([`picture_head_reads`]). At a head that names another holder with no
//! lock, a picture copy starts its life as a tombstone where the head's fence is newer than the copy's own (a newer
//! holder), or where the head's fence is the copy's own and its record ran past its reassign deadline (a lapsed
//! registrar) ([`picture_at_head`]). F7-9's end removes it W ticks later where it is still the same. A crossing that lands
//! on a copy ends its life as a tombstone ([`crossing_lands`]): the copy is that crossing's destination.
//!
//! Owns: which copy is a picture copy ([`is_picture_copy`]), when it asks ([`is_due`]), the asks, the answer, and the end
//! of a tombstone's life at a crossing. Does NOT own: the registrar's delete (`ghost::feed_source_ghosts`), the head with
//! no record (F6-2's arm of `realm_head::on_directory_reply`), nor the end of a tombstone (`waiting::end_tombstones`). It
//! names no kind of thing and no kind of realm (HR2, PH55).
//!
//! **Example.** A player walks from System 7 into the galaxy, and then the galaxy's shard crashes, which loses the player
//! ((cc), P7). System 7's copy of the player asks for the player's head 5 s after its demote and again every 5 s. When the
//! galaxy's record has run past its reassign deadline, the copy becomes a tombstone, and it leaves 256 ticks later.
//!
//! Cost: no byte a copy (the schedule reads the copy's own start tick); one test of each copy at each renewal beat, in a
//! pass of its own beside the beat's other passes over the book (the renewals, F7-6's silent reads; MEASURED about 3 ns a
//! copy with nothing due, G-PICTURE-COST); one ask and its reply for each picture copy in each period of the max grace.
//! Crash: all of it is in RAM with the book, and a restart drops it; a lost ask or answer is asked again in the next
//! period.

use crate::authority::Authority;
use crate::runtime::ClockSample;
use crate::stub::waiting::{TombState, Tombstones};
use crate::stub::{CopyBook, Dot, Dots, HandoffHolds, HoldRole, StubConfig, StubStats};
use std::collections::BTreeSet;
use vd_core::{EntityId, SessionId, TickId};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp, OwnerRecord};

/// ★ WHETHER `dot`, THE COPY OF `session`, IS A PICTURE COPY (§3.107 item 3 (a)): a retained ghost (granted, not departing,
/// past genesis; `ghost::is_retained_ghost`) that adopts nothing, whose hold as the source is closed (it is drawn no more),
/// and that is no tombstone. Straight-line (HR5).
///
/// **Example.** A player crossed from the planet into System 7 10 s ago; the planet's copy of the player is a picture
/// copy. During the first 3 s after the demote, while its hold is open and the planet still draws it, it is not.
#[must_use]
pub(crate) fn is_picture_copy(
    dot: &Dot,
    session: SessionId,
    holds: &HandoffHolds,
    tombs: &Tombstones,
) -> bool {
    crate::stub::is_retained_ghost(dot)
        & !dot.adopting
        & !holds.0.contains_key(&(dot.entity, HoldRole::Source))
        & !tombs.holds(session)
}

/// ★ WHETHER A PICTURE COPY THAT STARTED AT `since` IS DUE AT THE BEAT `now` (§3.107 item 3 (a)): its age `a` meets
/// `a ≥ G` and `(a − G) mod G < I`, with `G` the max self-fence grace and `I` the renewal interval, so that one beat in
/// each period of `G` ticks asks, from the first period on. `G = 0` is never due. Straight-line (HR5).
///
/// **Example.** The grace is 100 ticks and the beat comes each 10 ticks: a copy demoted at the local tick 20 asks at the
/// beats 120, 220, 320 and so on.
#[must_use]
pub(crate) fn is_due(since: TickId, now: TickId, grace: u64, interval: u64) -> bool {
    let age = now.0.saturating_sub(since.0);
    (age >= grace)
        & age
            .saturating_sub(grace)
            .checked_rem(grace)
            .is_some_and(|into_period| into_period < interval)
}

/// The start tick of a ghost (the local tick of its demote), else `None`. Monomorphic (HR5).
fn since_of(authority: &Authority) -> Option<TickId> {
    match authority {
        Authority::Ghost { since_tick, .. } => Some(*since_tick),
        _ => None,
    }
}

/// ★ THE ASKS AT A RENEWAL BEAT (§3.107 item 3 (a)): each thing with a picture copy here that is due at the local tick
/// `now` is asked for once (`HeadRead { Entity }`), counted by `picture_heads_asked`. One pass over the book at the beat,
/// beside the beat's own passes for the renewals and F7-6's silent reads. A paused realm holds no lease, so its beat does
/// not run and it asks nothing.
///
/// **Example.** A player stands still 3 m inside System 7 after it walked in from the planet. At each fifth second after
/// the planet's demote, the planet's shard asks once for the player's head.
pub(crate) fn picture_head_reads(
    book: &CopyBook,
    tombs: &Tombstones,
    holds: &HandoffHolds,
    config: &StubConfig,
    now: TickId,
    stats: &mut StubStats,
) -> Vec<DirectoryOp> {
    let (grace, interval) = (
        config.max_self_fence_grace_ticks,
        config.lease_renew_interval_ticks,
    );
    let things: BTreeSet<EntityId> = book
        .iter()
        .filter(|(session, dot)| {
            is_picture_copy(dot, **session, holds, tombs)
                & since_of(&dot.authority).is_some_and(|since| is_due(since, now, grace, interval))
        })
        .map(|(_, dot)| dot.entity)
        .collect();
    stats.picture_heads_asked += things.len() as u64;
    things
        .into_iter()
        .map(|entity| DirectoryOp::HeadRead {
            key: DirectoryKey::Entity(entity),
        })
        .collect()
}

/// ★ THE ANSWER (§3.107 item 3 (b)): at the head `record` of `entity`, which names another holder, each picture copy of
/// the thing here starts its life as a tombstone at the local tick of `clock` where the head has no lock and:
/// - (b1) A NEWER HOLDER: the head's fence is newer than the copy's own, counted by `stale_pictures_newer`;
/// - (b2) A LAPSED REGISTRAR: the head's fence is the copy's own, D-3's renewals are on, and the shard's universe tick is
///   past the record's reassign deadline (`lease_expires + max_self_fence_grace_ticks`), counted by
///   `stale_pictures_lapsed`.
///
/// Any other head changes nothing, and the copy asks again in its next period. The caller calls it at a head that names
/// another holder alone.
///
/// **Example.** A re-home took a player to the planet's spare shard at fence 8, and the old source keeps its copy at
/// fence 7. The head (the spare, fence 8) makes that copy a tombstone, and it leaves 256 ticks later.
pub(crate) fn picture_at_head(
    entity: EntityId,
    record: &OwnerRecord,
    config: &StubConfig,
    clock: &ClockSample,
    holds: &HandoffHolds,
    dots: &mut Dots,
    stats: &mut StubStats,
) {
    let Dots(book, indexes) = dots;
    let open = record.in_transfer.is_none();
    let lapsed = (config.lease_renew_interval_ticks != 0)
        & (clock.universe_tick.0
            > record
                .lease_expires
                .0
                .saturating_add(config.max_self_fence_grace_ticks));
    let ended: Vec<(SessionId, TombState, bool)> = book
        .copies_of(entity)
        .filter(|(session, dot)| {
            (dot.entity == entity) & is_picture_copy(dot, *session, holds, &indexes.tombs)
        })
        .filter_map(|(session, dot)| {
            let own = dot.authority.fence();
            let newer = record.fence > own;
            let ends = open & (newer | ((record.fence == own) & lapsed));
            ends.then(|| (session, TombState::of(dot), newer))
        })
        .collect();
    for (session, state, newer) in ended {
        indexes.tombs.start(session, state, clock.local_tick.0);
        stats.stale_pictures_newer += u64::from(newer);
        stats.stale_pictures_lapsed += u64::from(!newer);
    }
}

/// ★ A CROSSING THAT LANDS ON A COPY ENDS ITS LIFE AS A TOMBSTONE (§3.107 item 3 (c)): where a crossing `landed` on the
/// copy of `session` (its step applied now), the copy is that crossing's destination, so its life as a tombstone ends
/// (counted by `tombstones_ended_by_crossing`); its promote or its own rules decide it. A crossing that did not land
/// (stale, late, or a redelivery) changes nothing.
///
/// **Example.** The planet's copy of a player is a tombstone, and the player walks back into the planet 250 ticks later.
/// The crossing lands on the copy, the copy stays, and the promote finds it 6 ticks later.
pub(crate) fn crossing_lands(
    tombs: &mut Tombstones,
    session: SessionId,
    landed: bool,
    stats: &mut StubStats,
) {
    let ends = landed & tombs.holds(session);
    stats.tombstones_ended_by_crossing += u64::from(ends);
    if ends {
        tombs.end(session);
    }
}
