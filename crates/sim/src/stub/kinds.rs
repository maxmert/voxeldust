//! ★ THE TABLE OF KINDS (PH33, 2026-12-14; the step 1 plan's §3.33 item 1): the stub's one per-kind surface for a thing
//! that crosses a realm boundary, the interim form of HR2's `TransferableKind` (D-31). The crossing code (the receiver,
//! the source's flush, the re-home, the input slot) asks this table, and never names a kind or a thing's own state; a
//! fence holds it to that (`tests/tests/crate_isolation.rs`, G-KIND-FENCE).
//!
//! Each row states, for its kind:
//! - the spin that rides with the pose ([`spin_of`]; nought for a kind that states none);
//! - where the thing lands, and how it lands from its own bytes ([`land`], [`restore`]; a child's re-home under its
//!   exterior key, [`re_home_child`], F1);
//! - its bytes out at the source's flush, with the start of its own hold where the flush is its crossing's
//!   ([`hand_over`]);
//! - the login's first spawn ([`born_at_login`]: B145's interim, the one place that makes a player until P7's saved
//!   record).
//!
//! Today the table has two rows: a player lands as an occupant of the realm, and a hull lands as a child realm of its new
//! parent. A thing whose kind has no row never starts a durable crossing: its source asks the table first ([`crosses`])
//! and keeps it (the step 1 plan's §3.35). A kind with no row that arrives anyway is refused at the receiver and counted
//! (`crossing_kind_refused`); its bytes are never read as a default (HR2). A new kind is one new row, and the crossing
//! code does not change. A transient kind needs no row: it crosses by the batch, which holds any transient kind.
//!
//! The mismatch with the binding trait (registered against D-31): the trait takes a `World` and an `Entity`; the rows here
//! take the stub's own stores (the occupants' table, the moving children's book).
//!
//! **Example.** A player hovers over the home planet's sea with the suit's switch on and flies into a hull's realm. The
//! hull's shard reads the player's 104 bytes by the player's row and lands the player as an occupant, with the suit and
//! its switch on. A named construction (a durable kind with no row yet) at the same boundary finds no row: the hull's
//! shard keeps it, counts it and requests no crossing.

use super::exterior::{AdoptSide, Arrived};
use super::walker::Walker;
use super::{
    AppliedSteps, Dot, Dots, Handed, HandsOver, PendingCrossings, RealmRegions, StubConfig,
    StubStats,
};
use crate::runtime::OutboundBox;
use vd_core::entity_kind::EntityKind;
use vd_core::glam::DVec3;
use vd_core::ids::UniverseTick;
use vd_core::occupant::{Records, RecordsRefused};
use vd_core::placement::PlacementLedger;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{EntityId, Fence, TransferId};

/// Where a thing of one kind lands at its destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lands {
    /// A child realm of its new parent (a hull): the moving children's book.
    Child,
    /// An occupant of the realm (a player): the occupants' table.
    Occupant,
    /// No row: the thing is refused.
    Nowhere,
}

/// ★ THE ROW OF A THING'S KIND: the one place in the crossing's path that names a kind. [`crosses`] and [`land`] both read
/// it, so the source's answer and the receiver's answer cannot differ.
fn lands(entity: EntityId) -> Lands {
    match EntityKind::from_tag(entity.kind_tag()) {
        Ok(EntityKind::Ship) => Lands::Child,
        Ok(EntityKind::Player) => Lands::Occupant,
        _ => Lands::Nowhere,
    }
}

/// ★ WHETHER A THING CAN CROSS ON A DURABLE LANE (the step 1 plan's §3.35): yes when its kind has a row on the table (a
/// child or an occupant). The source asks it before it requests a durable crossing, the occupant's or the exterior's, and
/// keeps a thing whose kind has no row; the receiver's refusal ([`land`]) reads the same row. A transient kind does not
/// ask: it crosses by the batch, which holds any transient kind.
///
/// **Example.** A player and a hull cross. A named construction has no row yet: its shard keeps it and never asks for its
/// crossing, so no saga starts and the directory never moves it.
pub(crate) fn crosses(entity: EntityId) -> bool {
    lands(entity) != Lands::Nowhere
}

/// ★ THE SPIN THAT RIDES WITH THE POSE, by the thing's row: a hull's exterior states its spin (the star system's physics,
/// design §3.7); every other kind states none (nought). The receiver reads it from the bytes before it places the pose.
pub(crate) fn spin_of(entity: EntityId, state: &[u8]) -> DVec3 {
    match lands(entity) {
        Lands::Child => super::exterior::shipped_spin(state),
        Lands::Occupant | Lands::Nowhere => DVec3::ZERO,
    }
}

/// ★ WHY A THING'S BYTES DO NOT RESTORE IT (PH33; the step 1 plan's §3.33 item 3). Each refuses the whole landing, and
/// nothing takes a default in place of the bytes (HR2).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum RestoreRefused {
    /// The thing's kind has no occupant row on the table.
    #[error("the kind tag {0} has no occupant row on the table of kinds")]
    NoRow(u8),
    /// The occupant's records do not read.
    #[error(transparent)]
    Records(#[from] RecordsRefused),
}

/// ★ A THING'S OWN STATE, READ WHOLE FROM ITS BYTES BY ITS ROW (PH33): today an occupant's records — its body, its suit
/// with the suit's switch, and the switch key's parity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Restored(Records);

impl Restored {
    /// ★ THE STATE LANDS ON ITS OCCUPANT: from now on all of it is the bytes', and the state of its stick and its steps
    /// starts clear. Call it before the pose's write ([`Dot::adopt_pose`]), which makes the thing an arrival.
    pub(crate) fn land_on(self, dot: &mut Dot) {
        dot.walker = Some(Walker::from_records(self.0));
    }
}

/// ★ A THING RESTORED FROM ITS BYTES AS AN OCCUPANT (PH33; the step 1 plan's §3.33 items 1 and 3), or the reason it is
/// refused: a kind with no occupant row, or records that do not read.
///
/// **Example.** The orchestrator re-homes a player to the home planet's shard with the player's 104 bytes. This read
/// gives the human body and the EVA suit with its switch on. A hull's bytes find no occupant row and are refused.
pub(crate) fn restore(entity: EntityId, state: &[u8]) -> Result<Restored, RestoreRefused> {
    match lands(entity) {
        Lands::Occupant => Ok(Restored(Records::from_blob(entity, state)?)),
        Lands::Child | Lands::Nowhere => Err(RestoreRefused::NoRow(entity.kind_tag())),
    }
}

/// ★ THE BYTES OUT AT THE SOURCE'S FLUSH, WITH THE START OF THE THING'S OWN HOLD (PH33; S1.9 parts 1 and 2): an
/// occupant's records by its kind's schema (104 bytes with a suit, 78 without), and from now on its own push holds its
/// speed while its crossing stays in flight. `None` for an occupant whose own state has not landed: nothing to hand over.
///
/// ★ `record` is the record that leaves; its tick starts the thing's window, and its frame names the seam (F8-16a,
/// [`HandsOver::leaves`]). Only the flush of the crossing in flight here comes here (F8-16c, rule B-10). Example: a player
/// leaves System 7 a second time; a late copy of the first crossing's flush comes before the second crossing's own flush, and
/// the player's suit still pushes.
pub(crate) fn hand_over(dot: &mut Dot, record: &StampedPose) -> Option<Vec<u8>> {
    let (entity, heard) = (dot.entity, dot.last_applied_seq);
    dot.walker.as_mut().map(|walker| {
        walker.hands_over = Some(HandsOver::leaves(walker.hands_over, record, heard));
        walker.records().blob(entity)
    })
}

/// ★ WHETHER THIS SHARD'S FLUSH HANDED THE OCCUPANT OVER (F4, ruling PH50; the step 1 plan's §3.79): yes from that flush
/// ([`hand_over`]) until an abort gives it back (★ F8-16a: the copy that the demote leaves here keeps it, and goes on
/// while its hold is open). An occupant whose own state has not landed was never flushed.
///
/// **Example.** A player's records left System 7 for the galaxy. The player's suit holds its speed, and its crossing request
/// stays, although its path touches System 7's edge again.
pub(crate) fn is_handed_over(dot: &Dot) -> bool {
    dot.walker
        .as_ref()
        .is_some_and(|walker| walker.hands_over.is_some())
}

/// ★ HOW FAR THE THING CAN GO IN THE NEXT WINDOW, BY ITS ROW (the physics track's S1.9 part 3; the step 1 plan's §3.48
/// item 3): the reach that its own law stated at its last step here (an occupant's walker), or `None` where it states none
/// (its own state has not landed, or it was not stepped since its login, its landing or its arrival). The copy at the seam
/// reads it here, so `ghost.rs` names no kind and no thing's own state.
///
/// **Example.** A player walks at 1.4 m/s on the home planet's plain: its last step stated 11.3 m. A player at the controls
/// of a ship goes nowhere by itself and states nought (F8-16a), from the tick on in which it stands there.
pub(crate) fn stated_reach_m(dot: &Dot) -> Option<f64> {
    dot.walker
        .as_ref()
        .and_then(|walker| walker.window_travel_m)
}

/// ★ THE LOGIN'S FIRST SPAWN (B145's interim, with ruling PH22's wait for the final ground): the one place that makes a
/// player, until P7's saved record restores a returning player from its own bytes (`player_ckpt`, D-37 slice 4).
pub(crate) fn born_at_login(config: &StubConfig) -> Option<Walker> {
    Some(Walker::born(config))
}

/// One arrival at the destination's receiver, its pose and spin already placed in this realm's frame.
#[derive(Clone, Copy)]
pub(crate) struct Arrival<'a> {
    pub transfer: TransferId,
    pub step_id: u32,
    pub fence: Fence,
    pub entity: EntityId,
    pub to_realm: RealmId,
    pub pose: StampedPose,
    pub spin: DVec3,
    /// ★ The record as it came (F8-16a; the step 1 plan's §3.124 item 4): an arrival that waits here longer than the
    /// window is placed once more from it.
    pub came: Handed,
    pub state: &'a [u8],
}

/// The destination's stores that an arrival may land in.
pub(crate) struct Landing<'a> {
    pub config: &'a StubConfig,
    pub regions: &'a mut RealmRegions,
    pub adopt: AdoptSide<'a>,
    pub dots: &'a mut Dots,
    pub applied: &'a mut AppliedSteps,
    pub pending: &'a mut PendingCrossings,
    pub tick: UniverseTick,
    pub stats: &'a mut StubStats,
    pub outbox: &'a mut OutboundBox,
    /// ★ The book where a child's envelope with no row and no state guard waits for its head (slice 2's part 2d).
    pub waits: super::placing::WaitSide<'a>,
}

/// ★ AN ARRIVAL LANDS BY ITS ROW (PH33; the step 1 plan's §3.33 item 1): a hull as its new parent's child
/// (`exterior::adopt_exterior`); a player as an occupant from its own records, read whole
/// (`crossing_receive::land_occupant`), or refused and counted where they do not read (`crossing_records_refused`, HR2);
/// a kind with no row refused and counted (`crossing_kind_refused`): not buffered, not acked, its bytes never read. The
/// source keeps such a thing before it asks ([`crosses`]), so a refusal here needs a source that did not ask.
///
/// **Example.** A named construction crosses from a hull's realm into the home planet's realm, sent by a source that did
/// not ask the table. Its kind has no row, so the planet's shard refuses it here. The directory has committed it to the
/// planet's shard, so the saga re-drives the promote without end, and no shard holds the construction whole: that strand
/// is why the source asks first.
pub(crate) fn land(arrival: Arrival<'_>, side: Landing<'_>) {
    match lands(arrival.entity) {
        Lands::Child => super::exterior::adopt_exterior(
            &arrival,
            side.config,
            side.regions,
            side.adopt,
            side.applied,
            side.waits,
            side.tick,
            side.stats,
            side.outbox,
        ),
        Lands::Occupant => match restore(arrival.entity, arrival.state) {
            Ok(restored) => super::crossing_receive::land_occupant(
                &arrival,
                restored,
                side.waits.now,
                side.dots,
                side.applied,
                side.pending,
                side.config,
                side.stats,
                side.outbox,
            ),
            Err(err) => {
                side.stats.crossing_records_refused += 1;
                tracing::error!(
                    %err,
                    transfer = ?arrival.transfer,
                    entity = %arrival.entity,
                    bytes = arrival.state.len(),
                    "refusing a crossing whose records this shard cannot read — the entity is NOT adopted"
                );
            }
        },
        Lands::Nowhere => {
            side.stats.crossing_kind_refused += 1;
            tracing::error!(
                transfer = ?arrival.transfer,
                entity = %arrival.entity,
                kind_tag = arrival.entity.kind_tag(),
                "refusing a crossing of a kind with no row on the table of kinds — the thing is NOT adopted"
            );
        }
    }
}

/// One re-home of a child at its target (F1): the thing that its exterior key names, the re-home's fence, its pose as its
/// source flushed it, and its bytes where the saga held them.
pub(crate) struct ChildReHome {
    pub entity: EntityId,
    pub fence: Fence,
    pub pose: StampedPose,
    pub bytes: Option<Vec<u8>>,
}

/// The target's stores that a re-homed child lands in.
pub(crate) struct ChildLanding<'a> {
    pub config: &'a StubConfig,
    pub regions: &'a mut RealmRegions,
    pub placements: &'a PlacementLedger,
    pub adopt: AdoptSide<'a>,
    pub tick: UniverseTick,
    pub stats: &'a mut StubStats,
    pub outbox: &'a mut OutboundBox,
}

/// ★ A CHILD RE-HOMED FROM ITS EXTERIOR BYTES (F1; the step 1 plan's §3.37 item 3): a re-home under an exterior (`Ship`)
/// key lands its thing as the target realm's child, only where its row is a child and only from its bytes. In order:
/// - a pose with no bytes builds nothing (`re_home_without_state`), as for an occupant (PH33);
/// - a thing whose row is not a child is refused (`re_home_state_refused`): its bytes cannot restore it as a child;
/// - the pose and the spin that its bytes state are placed in this realm's frame by the crossing's own call
///   (`place_arriving_motion`; else `arrivals_unplaceable`);
/// - the exterior lands from its bytes (`exterior::adopt_child`; unreadable bytes are refused, `exterior_arrival_refused`).
///
/// Returns whether the child landed; the caller journals the step and acks only then.
///
/// **Example.** The galaxy's shard dies after a hull's commit. The orchestrator re-homes the hull's `Ship` key to System 7
/// with the hull's exterior bytes. System 7 reads the hull's spin from the bytes, places the flushed pose in its own frame
/// and adopts the hull as its child again. A player's id under a `Ship` key finds no child row and lands nowhere.
pub(crate) fn re_home_child(home: ChildReHome, side: ChildLanding<'_>) -> bool {
    let ChildReHome {
        entity,
        fence,
        pose,
        bytes,
    } = home;
    let Some(state) = bytes else {
        side.stats.re_home_without_state += 1;
        tracing::error!(
            %entity,
            "refusing a child's re-home with a pose and no bytes — nothing is built"
        );
        return false;
    };
    if lands(entity) != Lands::Child {
        side.stats.re_home_state_refused += 1;
        tracing::error!(
            %entity,
            kind_tag = entity.kind_tag(),
            "refusing a re-home of an exterior key whose thing has no child row — nothing lands"
        );
        return false;
    }
    let raw = pose.sanitized();
    let placed = super::place_arriving_motion(
        raw,
        spin_of(entity, &state),
        side.config.realm,
        side.config,
        side.regions,
        side.placements,
        side.stats,
    );
    let (pose, spin) = match placed {
        Ok(placed) => placed,
        Err(err) => {
            side.stats.arrivals_unplaceable += 1;
            tracing::error!(
                %err,
                %entity,
                arriving = ?raw.frame,
                own = ?side.config.realm,
                "refusing a child's re-home this shard cannot place — nothing lands"
            );
            return false;
        }
    };
    super::exterior::adopt_child(
        fence,
        entity,
        Arrived {
            to_realm: side.config.realm,
            pose,
            spin,
            state: &state,
        },
        side.config,
        side.regions,
        side.adopt,
        side.tick,
        side.stats,
        side.outbox,
    )
}
