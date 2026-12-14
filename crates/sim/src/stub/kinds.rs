//! ★ THE TABLE OF KINDS (PH33, 2026-12-14; the step 1 plan's §3.33 item 1): the stub's one per-kind surface for a thing
//! that crosses a realm boundary, the interim form of HR2's `TransferableKind` (D-31). The crossing code (the receiver,
//! the source's flush, the re-home, the input slot) asks this table, and never names a kind or a thing's own state; a
//! fence holds it to that (`tests/tests/crate_isolation.rs`, G-KIND-FENCE).
//!
//! Each row states, for its kind:
//! - the spin that rides with the pose ([`spin_of`]; nought for a kind that states none);
//! - where the thing lands, and how it lands from its own bytes ([`land`], [`restore`]);
//! - its bytes out at the source's flush, with the start of its own hold over the hand-over ([`hand_over`]);
//! - the login's first spawn ([`born_at_login`]: B145's interim, the one place that makes a player until P7's saved
//!   record).
//!
//! Today the table has two rows: a player lands as an occupant of the realm, and a hull lands as a child realm of its new
//! parent. A kind with no row is refused at the receiver and counted (`crossing_kind_refused`); its bytes are never read
//! as a default (HR2). A new kind is one new row, and the crossing code does not change.
//!
//! The mismatch with the binding trait (registered against D-31): the trait takes a `World` and an `Entity`; the rows here
//! take the stub's own stores (the occupants' table, the moving children's book).
//!
//! **Example.** A player hovers over the home planet's sea with the suit's switch on and flies into a hull's realm. The
//! hull's shard reads the player's 104 bytes by the player's row and lands the player as an occupant, with the suit and
//! its switch on. A dropped block that crosses the same boundary finds no row: the hull's shard refuses it and counts it.

use super::exterior::AdoptSide;
use super::walker::Walker;
use super::{AppliedSteps, Dot, Dots, PendingCrossings, RealmRegions, StubConfig, StubStats};
use crate::runtime::OutboundBox;
use vd_core::entity_kind::EntityKind;
use vd_core::glam::DVec3;
use vd_core::ids::UniverseTick;
use vd_core::occupant::{Records, RecordsRefused};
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

/// ★ THE ROW OF A THING'S KIND: the one place in the crossing's path that names a kind.
fn lands(entity: EntityId) -> Lands {
    match EntityKind::from_tag(entity.kind_tag()) {
        Ok(EntityKind::Ship) => Lands::Child,
        Ok(EntityKind::Player) => Lands::Occupant,
        _ => Lands::Nowhere,
    }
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
/// gives the human body and the EVA suit with its switch on. A dropped block's bytes find no occupant row and are refused.
pub(crate) fn restore(entity: EntityId, state: &[u8]) -> Result<Restored, RestoreRefused> {
    match lands(entity) {
        Lands::Occupant => Ok(Restored(Records::from_blob(entity, state)?)),
        Lands::Child | Lands::Nowhere => Err(RestoreRefused::NoRow(entity.kind_tag())),
    }
}

/// ★ THE BYTES OUT AT THE SOURCE'S FLUSH, WITH THE START OF THE THING'S OWN HOLD (PH33; S1.9 parts 1 and 2): an
/// occupant's records by its kind's schema (104 bytes with a suit, 78 without), and from now on its own push holds its
/// speed while its crossing stays in flight. `None` for an occupant whose own state has not landed: nothing to hand over.
pub(crate) fn hand_over(dot: &mut Dot) -> Option<Vec<u8>> {
    let entity = dot.entity;
    dot.walker.as_mut().map(|walker| {
        walker.hands_over = true;
        walker.records().blob(entity)
    })
}

/// ★ THE LOGIN'S FIRST SPAWN (B145's interim, with ruling PH22's wait for the final ground): the one place that makes a
/// player, until P7's saved record restores a returning player from its own bytes (`player_ckpt`, D-37 slice 4).
pub(crate) fn born_at_login(config: &StubConfig) -> Option<Walker> {
    Some(Walker::born(config))
}

/// One arrival at the destination's receiver, its pose and spin already placed in this realm's frame.
pub(crate) struct Arrival<'a> {
    pub transfer: TransferId,
    pub step_id: u32,
    pub fence: Fence,
    pub entity: EntityId,
    pub to_realm: RealmId,
    pub pose: StampedPose,
    pub spin: DVec3,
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
}

/// ★ AN ARRIVAL LANDS BY ITS ROW (PH33; the step 1 plan's §3.33 item 1): a hull as its new parent's child
/// (`exterior::adopt_exterior`); a player as an occupant from its own records, read whole
/// (`crossing_receive::land_occupant`), or refused and counted where they do not read (`crossing_records_refused`, HR2);
/// a kind with no row refused and counted (`crossing_kind_refused`): not buffered, not acked, its bytes never read.
///
/// **Example.** A dropped block crosses from a hull's realm into the home planet's realm. Its kind has no row, so the
/// planet's shard refuses it here, and the saga times out and aborts: the hull's shard keeps the block.
pub(crate) fn land(arrival: Arrival<'_>, side: Landing<'_>) {
    match lands(arrival.entity) {
        Lands::Child => super::exterior::adopt_exterior(
            arrival.transfer,
            arrival.step_id,
            arrival.fence,
            arrival.entity,
            arrival.to_realm,
            arrival.pose,
            arrival.spin,
            arrival.state,
            side.config,
            side.regions,
            side.adopt,
            side.applied,
            side.tick,
            side.stats,
            side.outbox,
        ),
        Lands::Occupant => match restore(arrival.entity, arrival.state) {
            Ok(restored) => super::crossing_receive::land_occupant(
                &arrival,
                restored,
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
