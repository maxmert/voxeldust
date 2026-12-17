//! THE TRANSIENT LANE: debris and projectiles, crossing in BATCHES.
//!
//! Owns: the transients this shard tracks, their Held/Arriving/Departing tiers, the book's two parts
//! (the moving things and the things at rest), and the four-phase batch hand-off (release → adopt →
//! promote → complete) with its dead-source and dead-destination closures.
//!
//! Does NOT own how a loose thing moves. ★ S1.8 (ruling PH39; the step 1 plan's §3.45): the realm's
//! one law steps each held moving thing (`stub::loose`, outside this module's fences) and moves a
//! thing that comes to rest into the book's second part; the closed-form re-advance is gone.
//!
//! Does NOT own: a second transfer machinery. Durable and transient are a POLICY FAN-OUT on ONE
//! set of machinery (HR2) — the difference is the commit point, not the code path. A transient is
//! never a directory record, which is why a thousand-piece burst writes zero directory rows; that
//! isolation is the whole reason the tier exists.

use super::{
    AppliedSteps, Dots, Placements, RealmAuthority, RealmRegions, RequestInFlight, StepOutcome,
    StubConfig, StubStats, flush_pose_for_dest, place_arriving_pose,
};
use crate::io::{Durability, MsgClass};
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::entity_kind::{DurabilityClass, EntityKind, continuity_of};
use vd_core::glam::DVec3;
use vd_core::kinematics::{self};
use vd_core::placement::PlacementLedger;
use vd_core::pose::{LatticePos, RealmId, StampedPose};
use vd_core::{EntityId, Fence, NodeId, TransferId};
use vd_wire::intershard::{
    CopyOutcome, GENESIS_STAY, InterShardFlow, TRANSFER_SCHEMA_VERSION, TRANSIENT_ABANDON_STEP,
    TRANSIENT_BATCH_STEP, TRANSIENT_COMPLETE_STEP, TRANSIENT_DISCARD_STEP, TRANSIENT_DROP_STEP,
    TRANSIENT_RELEASE_STEP, TransferAck, TransferEnvelope, TransientCopy, TransientCrossingGrant,
    TransientHandoff, TransientItem, TransientReSolicit, TransitionPayload, transient_batch_id,
};

/// One TRANSIENT (debris/projectile) this shard tracks (D-7). Pose-only for D-7a — the ballistic
/// `(pose0, v0)` blob that lets the dest re-advance closed-form is D-7b (`TransientItem.state`). The
/// `Held` subset (Arriving EXCLUDED) is the authoritative ground truth; a transient is NEVER a
/// directory `OwnerRecord` (a 1000-debris burst writes ZERO directory rows — burst isolation, HR2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transient {
    pub pose: StampedPose,
    /// The realm-lease fence the set is anchored to (set at adopt = the dest realm fence). The
    /// `TRANSIENT-AUTHORITY-HELD` oracle cross-checks this against the shard's realm fence + a
    /// committed go-token.
    pub anchor_fence: Fence,
    pub status: TransientStatus,
    /// Slice 3d — the frame-local offset at the END of the previous tick, the START endpoint of THIS
    /// tick's swept boundary segment in `evaluate_realm_boundaries` (the transient twin of
    /// `Dot::prev_offset`). Seeded to the pose offset at every construction site so tick-1's segment
    /// is degenerate, then written LAST each evaluation tick — anti-tunneling over the whole segment.
    /// INERT in production through P3 (the boundary registry is EMPTY).
    pub prev_offset: LatticePos,
    /// ★ THE STAY (D-PHYS-1 (jjj)'s cure; ruling PH46; the step 1 plan's §3.56): the id of the hand-over that
    /// began this copy's stay at this shard — the batch's id at its adopt, or `vd_wire::intershard::GENESIS_STAY`
    /// for a thing seeded here. It is kept while the thing rests and wakes. The crossing request carries it, the
    /// orchestrator mints the next batch's id from it (`transient_batch_id`), and the grant handler flips the thing
    /// only on its own stay's grant. The crossing's own bookkeeping, like `Held`'s outbound id: it names no kind and
    /// no state of the thing. Example: a crate's second stay in System 7 began under the id of its second crossing,
    /// so its third crossing takes its own id.
    ///
    /// ★ ADDED (the end of a hand-over that moves no thing; the step 1 plan's §3.58): the stay is the id of the last
    /// hand-over that ENDED with this copy holding the thing. A hand-over that moved no thing also ends a stay: a
    /// crate whose emit was refused (rule E-1) or that came to rest between its request and its grant (rule E-2)
    /// takes that hand-over's id, so its next request names a new hand-over.
    pub stay: TransferId,
}

/// A transient's lifecycle tier (D-7) — the Held-vs-Arriving split is the transient twin of the
/// durable Owned-vs-Ghost split that makes adopt-before-drop free of a double-held tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransientStatus {
    /// AUTHORITATIVELY held by this shard (COUNTED + rendered). `outbound` is `None` for a settled
    /// transient; it is set to the batch id once the item has been EMITTED in a crossing batch — the
    /// item stays authoritative (adopt-before-drop) until the orchestrator's `TransientRelease` for
    /// that batch flips it to `Departing`.
    Held { outbound: Option<TransferId> },
    /// A SOURCE-side pending crossing (the TEST-seeded boundary-heuristic stand-in — the autonomous
    /// geometric trigger is P4/P5): `emit_transient_batch` drains it into ONE `TransientBatch`
    /// envelope to `dest` and transitions the item to `Held{outbound: Some(batch)}`. The item is
    /// still COUNTED here (it has not left yet).
    Crossing {
        dest: NodeId,
        to_realm: RealmId,
        dst_realm_fence: Fence,
        batch: TransferId,
        /// ★DEAD FIELD — carried from the [`TransientCrossingGrant`] and read by NOTHING: the
        /// consumer it existed for (`rebind_pose_to_dest`) is DELETED (D-PLACE-1); the DEST forms
        /// its frame from its own ROSTER (`arrival_frame`). Kept only because the grant's wire shape
        /// carries it (postcard is positional); flag-day removal ledgered D-WIRE-1.
        to_parent: Option<RealmId>,
    },
    /// A mid-flight adopted copy at the DEST (UNCOUNTED — the Ghost analogue: excluded from the
    /// conservation count AND from rendering), tagged with its batch. Flips to `Held{outbound: None}`
    /// on the batch's `TransientDrop` (= PROMOTE; the transient twin of the ordered Ghost→Owned).
    ///
    /// ★ ITS ADOPT ID (D10; ruling PH48, the SL6 yes; wire minor 53; the step 1 plan's §3.60 item 2 and §3.62): the
    /// id of the application of the batch that made this copy — this life's own id ([`AdoptIds`]), never 0. The
    /// acknowledgement, the promote and the discard of one copy name it, so a promote acts only on the copy that
    /// the orchestrator was told of. Example: the galaxy adopts a crate of batch B under the id a1; after a restart it
    /// adopts B again under a2; a late promote of a1 finds no copy of a1.
    Arriving { batch: TransferId, adopt: u64 },
    /// A SOURCE-side RELEASED copy (D-7b), retained UNCOUNTED and UNRENDERED across the handoff gap:
    /// on `TransientRelease` the source flips `Held{outbound:Some(b)}→Departing{b}` (so it stops both
    /// counting and rendering BEFORE the dest promotes — the holder set is never `{source,dest}`), and
    /// removes it only on `ReleaseComplete` (after the dest's promote-confirm). Retaining it (rather
    /// than removing on release) lets a dest-crash-mid-promote re-drive the promote against a
    /// still-extant copy. The source-side twin of the durable retained Ghost.
    Departing { batch: TransferId },
}

impl TransientStatus {
    /// Is this transient AUTHORITATIVELY held by its shard (COUNTED for conservation + render)? `Held`
    /// and the pre-emit `Crossing` count (the source still owns a crossing item until release);
    /// `Arriving` (dest mid-flight) and `Departing` (source released, retained) do NOT — the two
    /// UNCOUNTED tiers that make the holder set transit `{source}→{}→{dest}`, never `{source,dest}`.
    /// Monomorphic — the SINGLE answer to "does this shard hold this transient", mirroring
    /// `Authority::simulates` for durable dots.
    #[must_use]
    pub fn is_held(&self) -> bool {
        match self {
            TransientStatus::Held { .. } | TransientStatus::Crossing { .. } => true,
            TransientStatus::Arriving { .. } | TransientStatus::Departing { .. } => false,
        }
    }

    /// Is this transient MID-TRANSFER (D-7b.3) — i.e. losing it to a realm self-fence is an in-flight
    /// transfer LOSS (counted against the kind's `LossBudget`), NOT a resident eviction? Everything
    /// EXCEPT a settled `Held{outbound: None}`: a source item flagged-to-cross (`Crossing`), emitted
    /// and awaiting release (`Held{outbound: Some}`), released-and-retained (`Departing`), or a dest
    /// mid-flight copy (`Arriving`). Monomorphic predicate — the SINGLE answer to "is this a handover
    /// loss".
    #[must_use]
    pub fn is_in_handover(&self) -> bool {
        match self {
            TransientStatus::Held { outbound: None } => false,
            TransientStatus::Held { outbound: Some(_) }
            | TransientStatus::Crossing { .. }
            | TransientStatus::Arriving { .. }
            | TransientStatus::Departing { .. } => true,
        }
    }
}

/// The transients this shard tracks, by entity id (D-7). The `is_held()` subset is the
/// `TRANSIENT-AUTHORITY-HELD` oracle ground truth — anchored to the realm-lease fence, never the
/// directory. Sits beside `Dots`/`GhostColliderRegistration` (a sibling held-set, not a fork).
///
/// ★ TWO PARTS (S1.8; the step 1 plan's §3.45 item 5): the first holds the MOVING things (every tier),
/// the second ([`StillThings`]) the things AT REST. A thing at rest is held and settled, so the
/// walks over the moving map (containment, the batch emit, the adoption re-drive, the law's pass)
/// never read it, and its old stamp never reaches the ledger. The walks that must see every held
/// thing read both parts: the interest rows, containment's live set, the self-fence and the
/// harness's report.
///
/// ★ THE THIRD PART ((jjj)'s end; ruling PH46; the step 1 plan's §3.58): the hand-overs that move no
/// thing ([`EmptyBatches`]). It holds no thing, so no walk over the things reads it.
///
/// ★ THE FOURTH PART (D10; ruling PH48; the step 1 plan's §3.60 item 2.1): this life's adopt ids ([`AdoptIds`]).
/// ★ THE INDEX BY STAY (a part of D8; the step 1 plan's §3.62 item 3): the first two parts each keep the pairs
/// (stay, thing) of their copies ([`MovingThings`], [`StillThings`]), so a hand-over's copies are found by its id,
/// never by a walk.
#[derive(Resource, Debug, Default)]
pub struct OwnedTransients(
    pub MovingThings,
    pub StillThings,
    pub EmptyBatches,
    pub AdoptIds,
);

impl OwnedTransients {
    /// The book of a new life of a shard: empty, with the adopt ids of the life whose draw is `life`.
    #[must_use]
    pub fn for_life(life: AdoptLife) -> Self {
        Self(
            MovingThings::default(),
            StillThings::default(),
            EmptyBatches::default(),
            AdoptIds::new(life),
        )
    }

    /// The things at rest (the book's second part).
    #[must_use]
    pub fn still(&self) -> &StillThings {
        &self.1
    }

    /// ★ Every thing whose copy here, moving or at rest, holds the stay `stay` (the index by stay; no walk).
    pub fn with_stay(&self, stay: TransferId) -> impl Iterator<Item = EntityId> + '_ {
        self.0.with_stay(stay).chain(self.1.with_stay(stay))
    }

    /// ★ G-INDEX-DEST's check (the step 1 plan's §3.62 item 12): whether each part's index holds exactly the pairs
    /// (stay, thing) of its copies, without the genesis stay. A full walk: for tests, never on a tick.
    #[must_use]
    pub fn stay_index_is_exact(&self) -> bool {
        (self.0.by_stay.0 == StayIndex::of(&self.0.things).0)
            & (self.1.by_stay.0 == StayIndex::of(&self.1.things).0)
    }
}

/// ★ THE INDEX BY STAY (a part of D8; ruling PH48; the step 1 plan's §3.62 item 3): the pairs (stay, thing) of one
/// part of the book, without the genesis stay (a thing seeded here began no hand-over's stay here). It holds ids,
/// never a thing; a lookup is a range of it, never a walk over the things. The part that owns it keeps it exact at
/// each insert, removal and change of a stay.
///
/// **Example.** The galaxy adopts a crate from System 7 in hand-over B: the copy goes in with the pair (B, crate).
/// B's promote finds the crate by that pair, and the crate's removal at its next departure removes the pair.
#[derive(Debug, Default)]
struct StayIndex(BTreeSet<(TransferId, EntityId)>);

impl StayIndex {
    /// The index of `things` built from them whole (G-INDEX-DEST's reference).
    fn of(things: &BTreeMap<EntityId, Transient>) -> Self {
        let mut index = Self::default();
        for (entity, t) in things {
            index.add(*entity, t.stay);
        }
        index
    }

    /// The copy of `entity` holds `stay`: its pair goes in (no pair for the genesis stay).
    fn add(&mut self, entity: EntityId, stay: TransferId) {
        if stay != GENESIS_STAY {
            self.0.insert((stay, entity));
        }
    }

    /// The copy of `entity` no longer holds `stay` (it left, or its stay changed): its pair goes.
    fn remove(&mut self, entity: EntityId, stay: TransferId) {
        self.0.remove(&(stay, entity));
    }

    /// Every thing whose copy holds `stay`, in order.
    fn with_stay(&self, stay: TransferId) -> impl Iterator<Item = EntityId> + '_ {
        self.0
            .range((stay, EntityId(0))..=(stay, EntityId(u128::MAX)))
            .map(|&(_, entity)| entity)
    }
}

/// ★ THE MOVING THINGS (the book's first part, S1.8) WITH THEIR INDEX BY STAY (a part of D8; ruling PH48; the step 1
/// plan's §3.62 item 3): the moving copies by entity, every tier. Each insert and each removal goes through this type,
/// so its index holds exactly the pairs of its copies; a change of a copy's stay goes through
/// [`MovingThings::restay`], never through a copy changed in place. The reads are the map's own (`Deref`).
#[derive(Debug, Default)]
pub struct MovingThings {
    things: BTreeMap<EntityId, Transient>,
    by_stay: StayIndex,
}

impl std::ops::Deref for MovingThings {
    type Target = BTreeMap<EntityId, Transient>;

    fn deref(&self) -> &Self::Target {
        &self.things
    }
}

impl MovingThings {
    /// The copy `thing` of `entity` goes in, with its pair; a copy already here is replaced (its pair goes) and
    /// returned.
    pub fn insert(&mut self, entity: EntityId, thing: Transient) -> Option<Transient> {
        let old = self.things.insert(entity, thing);
        if let Some(o) = &old {
            self.by_stay.remove(entity, o.stay);
        }
        self.by_stay.add(entity, thing.stay);
        old
    }

    /// The copy of `entity` leaves, with its pair; `None` if no copy is here.
    pub fn remove(&mut self, entity: &EntityId) -> Option<Transient> {
        let old = self.things.remove(entity);
        if let Some(o) = &old {
            self.by_stay.remove(*entity, o.stay);
        }
        old
    }

    /// A copy to change in place (its tier, pose or anchor). ★ Its stay changes only by [`MovingThings::restay`].
    pub fn get_mut(&mut self, entity: &EntityId) -> Option<&mut Transient> {
        self.things.get_mut(entity)
    }

    /// Every copy to change in place. ★ A stay changes only by [`MovingThings::restay`].
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Transient> {
        self.things.values_mut()
    }

    /// Every copy with its entity, to change in place. ★ A stay changes only by [`MovingThings::restay`].
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&EntityId, &mut Transient)> {
        self.things.iter_mut()
    }

    /// The copy of `entity` takes the stay `stay`, and its pair moves with it (rule E-1); a no-op where no copy is.
    pub(crate) fn restay(&mut self, entity: EntityId, stay: TransferId) {
        if let Some(t) = self.things.get_mut(&entity) {
            self.by_stay.remove(entity, t.stay);
            t.stay = stay;
            self.by_stay.add(entity, stay);
        }
    }

    /// Every thing whose moving copy holds `stay` (the index; no walk).
    pub fn with_stay(&self, stay: TransferId) -> impl Iterator<Item = EntityId> + '_ {
        self.by_stay.with_stay(stay)
    }

    /// ★ THE PROMOTE OF ONE COPY (D10; ruling PH48; the step 1 plan's §3.62 items 2.1, 2.3 and 2.4): each `Arriving` copy
    /// of the hand-over `stay` whose adopt id is `adopt` becomes held, anchored at `fence` (its stay does not change).
    /// The other copies of that stay are read only. By the index; no walk.
    pub(crate) fn promote_copies(
        &mut self,
        stay: TransferId,
        adopt: u64,
        fence: Fence,
    ) -> StayCopies {
        let Self { things, by_stay } = self;
        by_stay
            .with_stay(stay)
            .fold(StayCopies::default(), |found, entity| {
                things
                    .get_mut(&entity)
                    .map_or(found, |copy| found.read(copy, stay, adopt, fence))
            })
    }

    /// ★ THE DISCARD OF ONE COPY (D10; ruling PH48; the step 1 plan's §3.62 item 9): each `Arriving` copy of the
    /// hand-over `stay` whose adopt id is `adopt` leaves, with its pair. How many left. By the index; no walk.
    pub(crate) fn remove_arriving(&mut self, stay: TransferId, adopt: u64) -> u64 {
        let copy = TransientStatus::Arriving { batch: stay, adopt };
        let leaving: Vec<EntityId> = self
            .by_stay
            .with_stay(stay)
            .filter(|entity| self.things.get(entity).is_some_and(|t| t.status == copy))
            .collect();
        for entity in &leaving {
            self.remove(entity);
        }
        leaving.len() as u64
    }

    /// Every copy leaves, with every pair (the self-fence).
    pub(crate) fn clear(&mut self) {
        self.things.clear();
        self.by_stay.0.clear();
    }
}

/// ★ WHAT A PROMOTE FINDS OF ITS HAND-OVER (D10; ruling PH48; the step 1 plan's §3.62 item 2): the moving copies whose
/// stay is the promote's hand-over, read by the index.
///
/// **Example.** The galaxy holds the crate of hand-over B as `Arriving` with the id a2, and a late promote of B names
/// a1: the promote finds a copy of another id (`other_id`) and promotes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StayCopies {
    /// The `Arriving` copies with the promote's id that became held (item 2.1).
    pub(crate) promoted: u64,
    /// A copy of the hand-over in a tier other than `Arriving` (item 2.3: the hand-over ended here).
    pub(crate) held: bool,
    /// An `Arriving` copy of the hand-over with another id (item 2.4).
    pub(crate) other_id: bool,
}

impl StayCopies {
    /// One copy whose stay is `stay`: promoted where it is the `Arriving` copy of (`stay`, `adopt`), else read.
    /// Monomorphic (HR5).
    fn read(mut self, copy: &mut Transient, stay: TransferId, adopt: u64, fence: Fence) -> Self {
        match copy.status {
            TransientStatus::Arriving { batch, adopt: id } if (batch == stay) & (id == adopt) => {
                copy.status = TransientStatus::Held { outbound: None };
                copy.anchor_fence = fence;
                self.promoted += 1;
            }
            TransientStatus::Arriving { .. } => self.other_id = true,
            TransientStatus::Held { .. }
            | TransientStatus::Crossing { .. }
            | TransientStatus::Departing { .. } => self.held = true,
        }
        self
    }
}

/// ★ THE DESTINATION'S ANSWER TO A PROMOTE (D10; ruling PH48; the step 1 plan's §3.62 item 2): the proof's outcome, or
/// `None` for no proof. The order of item 2: a copy of the promote's id promoted (2.1) → "promoted"; else the kept batch
/// of its id ended (2.2) → "ended"; else a copy of the hand-over held here or at rest (2.3) → "promoted"; else an
/// `Arriving` copy or a kept batch of the hand-over with another id (2.4) → no proof; else (2.5) → "no copy".
///
/// **Example.** The orchestrator restarted and lost the id; its query (the id 0) finds the crate of hand-over B at rest
/// in the galaxy, so the answer is "promoted" (2.3).
pub(crate) fn promote_outcome(
    promoted: bool,
    ended: bool,
    held: bool,
    other: bool,
) -> Option<CopyOutcome> {
    if ended & !promoted {
        Some(CopyOutcome::Ended)
    } else if promoted | held {
        Some(CopyOutcome::Promoted)
    } else if other {
        None
    } else {
        Some(CopyOutcome::NoCopy)
    }
}

/// ★ THE LOOSE THINGS AT REST (S1.8; the step 1 plan's §3.45 items 5–8): each thing's record as it
/// rested (held and settled, its velocity nought) and the patches of ground under it — the lookup a
/// changed patch wakes it by. The realm does NOT keep the ground under a thing at rest (item 8): the
/// patches are only the wake's lookup.
///
/// **Example.** A rock rests on the home planet's plain over patch 1. No pass visits it. When the
/// tile of patch 1 changes, the change wakes it: it leaves this part and the law steps it again.
///
/// ★ THE INDEX BY STAY (a part of D8; ruling PH48; the step 1 plan's §3.62 item 3): the pairs (stay, thing) of the
/// things at rest, kept at each rest, removal and change of a stay, so a promote finds a resting copy by its stay
/// with no pass over the things at rest (S1.8 refused that pass).
#[derive(Debug, Default)]
pub struct StillThings {
    things: BTreeMap<EntityId, Transient>,
    on_patch: BTreeMap<u64, BTreeSet<EntityId>>,
    patches_of: BTreeMap<EntityId, Vec<u64>>,
    by_stay: StayIndex,
}

impl StillThings {
    /// How many things rest.
    #[must_use]
    pub fn len(&self) -> usize {
        self.things.len()
    }

    /// Whether nothing rests.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.things.is_empty()
    }

    /// The thing at rest, if `entity` rests here.
    #[must_use]
    pub fn get(&self, entity: &EntityId) -> Option<&Transient> {
        self.things.get(entity)
    }

    /// ★ The thing at rest takes the stay `stay`, and its pair moves with it ((jjj)'s end, rule E-2: a resting thing's
    /// own grant moves its stay); a no-op where it does not rest. The patches under it do not change.
    pub(crate) fn restay(&mut self, entity: EntityId, stay: TransferId) {
        if let Some(t) = self.things.get_mut(&entity) {
            self.by_stay.remove(entity, t.stay);
            t.stay = stay;
            self.by_stay.add(entity, stay);
        }
    }

    /// Every thing at rest whose copy holds `stay` (the index; no walk).
    pub fn with_stay(&self, stay: TransferId) -> impl Iterator<Item = EntityId> + '_ {
        self.by_stay.with_stay(stay)
    }

    /// Every thing at rest, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {
        self.things.iter()
    }

    /// The patches under a thing at rest (the wake's lookup), if it rests here.
    #[must_use]
    pub fn patches_of(&self, entity: &EntityId) -> Option<&[u64]> {
        self.patches_of.get(entity).map(Vec::as_slice)
    }

    /// The thing comes to rest over `patches`: it joins this part (a thing already here is replaced).
    pub(crate) fn rest(&mut self, entity: EntityId, thing: Transient, patches: Vec<u64>) {
        self.remove(&entity);
        for p in &patches {
            self.on_patch.entry(*p).or_default().insert(entity);
        }
        self.patches_of.insert(entity, patches);
        self.by_stay.add(entity, thing.stay);
        self.things.insert(entity, thing);
    }

    /// The thing leaves this part (a wake, an adoption of the same id, a removal); `None` if it did not rest here.
    pub(crate) fn remove(&mut self, entity: &EntityId) -> Option<Transient> {
        for p in self.patches_of.remove(entity).unwrap_or_default() {
            let emptied = self.on_patch.get_mut(&p).is_some_and(|set| {
                set.remove(entity);
                set.is_empty()
            });
            if emptied {
                self.on_patch.remove(&p);
            }
        }
        let thing = self.things.remove(entity);
        if let Some(t) = &thing {
            self.by_stay.remove(*entity, t.stay);
        }
        thing
    }

    /// ★ THE WAKE (item 6): every thing over any of `patches` leaves this part, each once, in order.
    pub(crate) fn wake_over(&mut self, patches: &[u64]) -> Vec<(EntityId, Transient)> {
        let over: BTreeSet<EntityId> = patches
            .iter()
            .filter_map(|p| self.on_patch.get(p))
            .flatten()
            .copied()
            .collect();
        over.into_iter()
            .filter_map(|e| self.remove(&e).map(|t| (e, t)))
            .collect()
    }

    /// Every thing leaves this part (the self-fence).
    pub(crate) fn clear(&mut self) {
        self.things.clear();
        self.on_patch.clear();
        self.patches_of.clear();
        self.by_stay.0.clear();
    }
}

/// ★ THE HAND-OVERS THAT MOVE NO THING (D-PHYS-1 (jjj)'s end; ruling PH46; the step 1 plan's §3.58): the book's
/// third part. It holds ids, never a thing, and it names no kind and no state of a thing.
/// - At a SOURCE: the batches with no item that wait for this tick's emit (rule E-2: the grant of a resting
///   thing's own stay). The emit ships each one and empties this list.
/// - At a DESTINATION: the batches that it applied for the first time and adopted no item from (rule E-3). It
///   acknowledges each at each tick, as it does a batch whose things wait as `Arriving`, until the batch's
///   promote, its discard or the realm's self-fence.
///
/// **Example.** A projectile from a ship's gun passes through a small hull's realm within one tick. At the emit
/// the hull's realm does not hold the projectile's point, so the star system keeps the projectile and ships its
/// batch with no item. The hull's shard keeps the batch's id here and acknowledges it at each tick until the
/// orchestrator's promote, so the hand-over ends although no projectile moved.
///
/// ★ EACH KEPT BATCH'S ADOPT ID (D10; ruling PH48; the step 1 plan's §3.60 item 2.2): a kept batch keeps the id of
/// its application, so its acknowledgement, its promote and the discard of one copy name it, as for an `Arriving`
/// copy.
#[derive(Debug, Default)]
pub struct EmptyBatches {
    waiting: BTreeMap<TransferId, EmptyBatch>,
    kept: BTreeMap<TransferId, u64>,
}

/// Where a waiting batch with no item goes: its grant's destination node, realm and realm fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EmptyBatch {
    dest: NodeId,
    to_realm: RealmId,
    dst_realm_fence: Fence,
}

impl EmptyBatches {
    /// How many batches with no item wait for the next emit (at a source).
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// How many batches with no adopted item this shard acknowledges at each tick (at a destination).
    #[must_use]
    pub fn kept(&self) -> usize {
        self.kept.len()
    }

    /// A batch with no item waits for the next emit, toward the grant's destination.
    fn wait(&mut self, grant: &TransientCrossingGrant) {
        self.waiting.insert(
            grant.batch,
            EmptyBatch {
                dest: grant.dest,
                to_realm: grant.to_realm,
                dst_realm_fence: grant.dst_realm_fence,
            },
        );
    }

    /// Every waiting batch leaves the list for the emit.
    fn take_waiting(&mut self) -> BTreeMap<TransferId, EmptyBatch> {
        std::mem::take(&mut self.waiting)
    }

    /// A batch applied for the first time with no adopted item, under the adopt id `adopt`: acknowledged at each
    /// tick until its end.
    fn keep(&mut self, batch: TransferId, adopt: u64) {
        self.kept.insert(batch, adopt);
    }

    /// The adopt id of the kept batch `batch`, if this shard keeps it.
    #[must_use]
    pub fn kept_id(&self, batch: TransferId) -> Option<u64> {
        self.kept.get(&batch).copied()
    }

    /// The batch's end by the old discard, which names no id (a batch not kept is a no-op).
    fn end(&mut self, batch: TransferId) {
        self.kept.remove(&batch);
    }

    /// ★ D10 (ruling PH48; the step 1 plan's §3.62 items 2.2 and 9): the end of the kept batch (`batch`, `adopt`) by its
    /// promote or by the discard of that copy. Whether it ended: a batch kept with another id, or not kept, stays as it
    /// is.
    fn end_copy(&mut self, batch: TransferId, adopt: u64) -> bool {
        let ends = self.kept_id(batch) == Some(adopt);
        if ends {
            self.kept.remove(&batch);
        }
        ends
    }

    /// Every id leaves (the self-fence).
    fn clear(&mut self) {
        self.waiting.clear();
        self.kept.clear();
    }
}

/// ★ THE LIFE'S DRAW (D10; ruling PH48, the SL6 yes; wire minor 53; the step 1 plan's §3.60 item 2.1): the one 64-bit
/// number that each life of a shard draws at its boot, before it adopts anything. Production draws it from the
/// operating system's own random source; a rig states it. Refused as its source: a boot count in the realm's store
/// (a shard with no store has none), the universe tick (0 until the first clock sync) and the realm's lease fence (an
/// adopt needs no lease, and the fence starts again after a revoke).
///
/// **Example.** The galaxy's shard restarts and draws a new number, so the ids of its new copies differ from the ids
/// of the copies that it lost, and a late promote of a lost copy finds nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdoptLife(pub u64);

/// ★ THE ADOPT IDS OF ONE LIFE (D10; ruling PH48; the step 1 plan's §3.60 item 2.1): an adopt id is the life's draw
/// plus the count of this life's new ids (wrapping), and never 0 (0 is the query's id: it names no copy, §3.62 item 4).
/// For one batch, an id of a late promote equals the id of a copy of another life only when the two draws differ by
/// the difference of the two counts: about one chance in 2^64 for each such pair. In RAM: a restart draws again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdoptIds {
    life: u64,
    count: u64,
}

impl AdoptIds {
    /// The ids of the life whose draw is `life`; none minted yet.
    #[must_use]
    pub fn new(life: AdoptLife) -> Self {
        Self {
            life: life.0,
            count: 0,
        }
    }

    /// The next new id of this life. It skips 0 (at most one count is spent for nothing), and it never gives an
    /// earlier id of this life again before 2^64 ids.
    pub fn mint(&mut self) -> u64 {
        let next = self.count.wrapping_add(1);
        let skip = u64::from(self.life.wrapping_add(next) == 0);
        self.count = next.wrapping_add(skip);
        self.life.wrapping_add(self.count)
    }
}

// ---------------------------------------------------------------------------
// Slice 3d/3e — the per-shard geometric transfer-TRIGGER state (`evaluate_realm_boundaries`).
// INERT in production through P3: the trigger early-returns on an EMPTY `RealmBoundaries` registry
// (the composer plants none — behaviour-identical), so ALL of the state below stays untouched in a
// real run; the tests populate `RealmBoundaries` to exercise every arm.
// ---------------------------------------------------------------------------

/// SOURCE consumer of the orchestrator's `TransientCrossingGrant` (Slice 3e): the grant carries the
/// resolved dest + fence + batch id for a transient this shard flagged via `TransientCrossingRequest`,
/// so flip the SOURCE Transient `Held → Crossing{dest, to_realm, dst_realm_fence, batch, to_parent}` — the
/// five grant fields match `TransientStatus::Crossing` EXACTLY (a straight field assign). `emit_transient_
/// batch` then ships it. A grant for a NON-Entity subject, an UNKNOWN transient, or a non-`Held` one (a
/// redelivery after the flip) is a counted no-op (degrade, never panic). Monomorphic so every arm is
/// covered once (HR5).
///
/// ★ ONLY ITS OWN STAY'S GRANT (D-PHYS-1 (jjj)'s cure; ruling PH46; the step 1 plan's §3.56 item 3): the source
/// derives the id the orchestrator minted for the thing's current stay (`transient_batch_id` of the thing, this
/// realm, this realm's lease fence and the copy's `stay`) and flips the thing only on a grant of that id. A grant
/// of another stay — a late grant of an earlier hand-over — never moves the thing (C3): counted,
/// `transient_grant_other_stay`. A shard with no realm lease derives no id: counted, `transient_grant_no_lease`.
///
/// ★ A RESTING THING'S OWN GRANT ((jjj)'s end, rule E-2; ruling PH46; the step 1 plan's §3.58): a thing that came
/// to rest between its request and its grant does not cross, but its saga waits for a batch. So the thing takes the
/// grant's id as its stay and stays at rest, and a batch with no item waits for this tick's emit (the book's third
/// part): the hand-over ends with no thing moved, and the thing's next crossing has its own id. Counted,
/// `transient_grant_at_rest`. Each other grant that moves no thing stays a counted no-op in this slice: an empty
/// batch for it could reach a destination that is not its saga's (D-PHYS-1 (kkk)), and that destination would keep
/// the batch's id without end (rule E-3).
pub(crate) fn on_transient_crossing_grant(
    grant: TransientCrossingGrant,
    own_realm: RealmId,
    realm_fence: Option<Fence>,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
) {
    let Some(entity) = grant.subject.transfer_subject_entity() else {
        stats.transient_grant_no_entity += 1;
        return;
    };
    let Some(fence) = realm_fence else {
        stats.transient_grant_no_lease += 1;
        return;
    };
    let own_id = |stay| transient_batch_id(grant.subject, own_realm, fence, stay);
    let OwnedTransients(moving, still, empty, _) = owned;
    // Flip ONLY a SETTLED `Held{outbound: None}` transient → Crossing. A `Held{outbound: Some}` (already
    // emitted this batch), a `Crossing` (already flipped), or an Arriving/Departing (mid-handoff) item is
    // a counted no-op — so a REDELIVERED grant never re-flips + re-emits an in-flight batch (at-least-once).
    match moving.get_mut(&entity) {
        Some(t) if matches!(t.status, TransientStatus::Held { outbound: None }) => {
            if grant.batch == own_id(t.stay) {
                t.status = TransientStatus::Crossing {
                    dest: grant.dest,
                    to_realm: grant.to_realm,
                    dst_realm_fence: grant.dst_realm_fence,
                    batch: grant.batch,
                    to_parent: grant.to_parent,
                };
                stats.transient_grants_applied += 1;
            } else {
                // Another stay's grant: it never moves this stay's thing (C3).
                stats.transient_grant_other_stay += 1;
            }
        }
        // One already crossing/emitted/handing-off (a redelivery) — counted no-op.
        Some(_) => stats.transient_grant_noop += 1,
        None => match still.get(&entity).map(|t| t.stay) {
            // ★ E-2: the thing rested between its request and its grant. It takes the id and stays at rest; its
            // batch ships with no item at this tick's emit. ★ D8: its pair in the index moves with its stay.
            Some(stay) if grant.batch == own_id(stay) => {
                still.restay(entity, grant.batch);
                empty.wait(&grant);
                stats.transient_grant_at_rest += 1;
            }
            Some(_) => stats.transient_grant_other_stay += 1,
            // Unknown transient — counted no-op.
            None => stats.transient_grant_noop += 1,
        },
    }
}

/// Re-stamp every SIMULATING durable dot's pose to the current tick (Stage B4 machinery fix — the
/// cure for rehome_one_mechanism §4u refutation 8). A durable pose advanced its stamp ONLY when
/// input applied, so an input-idle (parked) occupant was measured — by the containment scan AND the
/// hand-off flush, both of which resolve MOVING-child placements at the POSE's stamp — against a
/// world frozen at its last-input tick: a planet could sweep straight through a parked ship and no
/// crossing would ever fire. The loose things move every tick too (★ S1.8: the realm's law steps each
/// held one, `stub::loose`); this is the SAME freshness on the durable tier (HR2: one machinery — the
/// class split was an accident, not a design). Players are `Frozen` continuity, so [`kinematics::advance_continuity`] is a pure
/// re-stamp: position untouched — stopped means stopped at P3 (P5 inertia rides this same seam).
pub(crate) fn readvance_dots(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    in_flight: Res<RequestInFlight>,
    mut dots: ResMut<Dots>,
) {
    let now = clock.universe_tick;
    for dot in dots.0.values_mut().filter(|d| d.authority.simulates()) {
        // A dot whose CROSSING IS LATCHED keeps its stamp FROZEN (the up-observation arc's ride
        // measurement): from the latch to the demote BOTH shards legitimately own-emit the avatar
        // for a few ticks, and a re-stamped source row carries a tick as fresh as the destination's
        // — the client's track then flip-flops between the two SPACES at tick granularity for the
        // whole saga tail. Freezing the stamp at the latch makes the destination's rows strictly
        // newer, so the one legitimate frame change (the crossing cut) wins monotonically. The
        // freshness this system exists for (a parked ship measured against a moving world) is not
        // lost: a latched dot's re-decisions are suppressed anyway (the latch's Occupied arm), and
        // the flush re-validation measures the CONVERTED pose in the destination's own band.
        if in_flight.0.contains_key(&dot.entity) {
            continue;
        }
        // `saturating_sub` is monotonic-forward-only (a backward target yields dt = 0), accel is ZERO (empty space through P4). ★ ONE STEP LENGTH (S1.4): the
        // realm's time factor dilates the step, as it does the walk and the driven children's step.
        let dt_s = now.0.saturating_sub(dot.pose.universe_tick.0) as f64
            * config.tick_dt_s
            * config.time_multiplier;
        dot.pose = kinematics::advance_continuity(
            continuity_of(dot.entity),
            dot.pose,
            DVec3::ZERO,
            dt_s,
            now,
        );
    }
}

/// SOURCE system (D-7): drain the pending transient crossings (`TransientStatus::Crossing`, the
/// TEST-seeded boundary-heuristic stand-in — the autonomous geometric trigger is P4/P5) into ONE
/// `TransientBatch` envelope per dest realm (G-TIER: one envelope per batch, never per item), and
/// transition each emitted item to `Held{outbound: Some(batch)}` (still authoritative — the source
/// holds it until the orchestrator's `TransientDrop`, adopt-before-drop). A shard without its realm
/// lease ships nothing (the Crossing items were dropped on the self-fence).
///
/// ★ EACH GRANT GIVES ONE BATCH ((jjj)'s end, rules E-1 and E-2; ruling PH46; the step 1 plan's §3.58): a batch whose
/// thing the check below refuses still ships, with no item, and the thing takes the batch's id as its stay; and each
/// batch with no item that a resting thing's own grant queued (the book's third part) ships here too. So the saga
/// that waits for the batch ends, and no later hand-over of the thing can mint that id again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_transient_batch(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    regions: Res<RealmRegions>,
    placements: Res<Placements>,
    authority: Res<RealmAuthority>,
    mut owned: ResMut<OwnedTransients>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    let Some(src_realm_fence) = authority.0 else {
        return;
    };
    // One pass: collect each Crossing item into its batch group AND mark it sent in place (no second
    // fallible lookup — the in-place mutate avoids an uncoverable None arm, HR5).
    let OwnedTransients(moving, _, empty, _) = &mut *owned;
    // ★ D8: the copies that rule E-1 gives a new stay, re-indexed after the pass.
    let mut spent: Vec<(EntityId, TransferId)> = Vec::new();
    // ★ E-2: the batches with no item that resting things' own grants queued ship with the rest.
    let mut batches: BTreeMap<TransferId, BatchOut> = empty
        .take_waiting()
        .into_iter()
        .map(|(batch, e)| {
            (
                batch,
                BatchOut {
                    dest: e.dest,
                    to_realm: e.to_realm,
                    dst_realm_fence: e.dst_realm_fence,
                    items: Vec::new(),
                },
            )
        })
        .collect();
    for (entity, t) in moving.iter_mut() {
        if let TransientStatus::Crossing {
            dest,
            to_realm,
            dst_realm_fence,
            batch,
            ..
        } = t.status
        {
            // ★ E-1: the batch ships whether its thing does or not.
            let group = batches.entry(batch).or_insert(BatchOut {
                dest,
                to_realm,
                dst_realm_fence,
                items: Vec::new(),
            });
            // THE SOURCE'S HALF OF THE CONVERSION, through the SAME helper the durable flush uses
            // (HR3, one rule): convert only into a realm this shard AUTHORS the placement of, and
            // otherwise ship the pose VERBATIM in this shard's own frame, for whoever does know.
            //
            // This was the FOURTH relabel — an unconditional identity rebind that stamped the
            // destination's frame onto the pose without moving the number. See
            // `flush_pose_for_dest` for what that costs once realms stop sitting on top of each other.
            //
            // The RECEIVER'S half now exists too: `adopt_transient_batch` runs the SAME
            // `place_arriving_pose` guard as the durable ingress (the KNOWN GAP this comment used to
            // state is CLOSED — audit :105/:374/:384), so an UPWARD hand-off's child-frame pose gets
            // the child's placement ADDED by the receiver, and a pose the receiver cannot measure is
            // refused + counted, never stored verbatim.
            let Some(pose) = flush_pose_for_dest(
                t.pose,
                to_realm,
                &config,
                &regions,
                &placements.0,
                clock.universe_tick,
                &mut stats,
                true,
            ) else {
                // Counted + logged inside the helper. KEEP IT: the item goes back to plain `Held`, so
                // this shard is still its authority and it is still somewhere real. Shipping it anyway
                // would hand a peer a position nobody computed; dropping it while marking it sent would
                // strand it in a batch that never existed.
                //
                // ★ E-1: its batch still ships, with no item, so the saga that waits for it ends; and the thing
                // takes the batch's id as its stay, so its next crossing has its own id (the id is spent).
                t.status = TransientStatus::Held { outbound: None };
                spent.push((*entity, batch));
                continue;
            };
            group.items.push(TransientItem {
                entity: *entity,
                pose,
                state: Vec::new(),
            });
            t.status = TransientStatus::Held {
                outbound: Some(batch),
            };
        }
    }
    for (entity, batch) in spent {
        moving.restay(entity, batch);
    }
    for (batch, g) in batches {
        stats.transient_batches_with_no_thing += u64::from(g.items.is_empty());
        ship_batch(batch, g, src_realm_fence, &config, &clock, &mut outbox);
        stats.transients_emitted += 1;
    }
}

/// One batch on its way out: its destination's node, realm and realm fence, and its items. The emit's and the
/// re-solicit's one form (HR3).
struct BatchOut {
    dest: NodeId,
    to_realm: RealmId,
    dst_realm_fence: Fence,
    items: Vec<TransientItem>,
}

/// The envelope of the batch `batch` toward its destination, on the durable lane: the emit's and the re-solicit's
/// one form (HR3). It counts nothing; each caller counts its own batches.
fn ship_batch(
    batch: TransferId,
    out: BatchOut,
    src_realm_fence: Fence,
    config: &StubConfig,
    clock: &ClockSample,
    outbox: &mut OutboundBox,
) {
    let env = TransferEnvelope {
        transfer_id: batch,
        universe_epoch: clock.epoch,
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence: out.dst_realm_fence,
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: config.realm,
            to_realm: out.to_realm,
            src_realm_fence,
            dst_realm_fence: out.dst_realm_fence,
            source_tick: clock.local_tick,
            items: out.items,
        },
    };
    outbox.push_flow_durable(
        out.dest,
        MsgClass::Saga,
        &InterShardFlow::Transfer(env),
        Durability::Retained,
    );
}

/// DEST adopt of a transient batch (D-7): journal the batch step idempotently; on FIRST delivery,
/// run THE RECEIVER'S CONVERSION on each item ([`place_arriving_pose`] — the SAME rule the durable
/// crossing and the D-37 re-home ingresses run; this was the third place a pose enters a shard and
/// the only one without the guard, audit :105/:374/:384) and insert the placed items into
/// `OwnedTransients` as the uncounted `Arriving` tier (anchored to the batch's committed realm
/// fence); ALWAYS ack `BatchAdopted` to the orchestrator (at-least-once — the ack GATES the
/// adopt-before-drop `TransientDrop`, so a lost ack must be re-ackable). A redelivery re-acks
/// WITHOUT re-adopting (the items are already Arriving/Held).
///
/// CONVERT-OR-REFUSE, as policy fan-out on the ONE machinery (HR2), not a fork: an item whose pose
/// this shard cannot measure (a frame it was never told the placement of, or an instant its book
/// does not retain) is REFUSED — counted (`transient_arrivals_unplaceable`) + logged, NEVER stored
/// verbatim to be read later as an own-frame number by AoI/containment. Where a DURABLE refusal
/// aborts the whole crossing (the source keeps authority until the saga re-drives), a TRANSIENT
/// item is one of a batched swarm whose source releases on the batch ack, so the refusal is an
/// accounted per-item loss within the Transient class budget — the batch still acks and the
/// placeable items still adopt.
///
/// ★ A BATCH THAT ADOPTS NO THING ((jjj)'s end, rule E-3; ruling PH46; the step 1 plan's §3.58): on its first
/// application a batch from which no item was adopted (it had none, or each was refused) is KEPT in the book's
/// third part, so `redrive_pending_adoptions` acknowledges it at each tick until its promote, its discard or the
/// realm's self-fence, as it does a batch whose things wait as `Arriving`: a lost acknowledgement never strands
/// its saga. A batch that the journal holds already gets one acknowledgement and is not kept again.
///
/// ★ ONE APPLICATION, ONE ADOPT ID (D10; ruling PH48; the step 1 plan's §3.62 item 8, which ★ CORRECTS §3.60 item
/// 2.3's adopt): the application's id is the id of a copy of this batch that waits here as `Arriving` (found by an
/// item's key, never a walk), else a new id of this life ([`AdoptIds`]). An item whose thing holds a copy here that
/// this batch's stay began adds no copy (the hand-over ended here, or its copy waits). A first application in which
/// no item adopted and no item found such a copy keeps the batch under a new id (rule E-3). The acknowledgement
/// ([`TransferAck::CopyAdopted`]) names the id; an application that the journal holds already acknowledges the id of
/// its items' `Arriving` copies or of the kept batch, and with neither it sends nothing (a copy of the batch that is
/// held, or a kept batch that ended, needs no acknowledgement). ★ CORRECTED by E-3 again and its guard (the step 1
/// plan's §3.63 and §3.64; [`keep_again`]): with neither, it acknowledges the id of any copy of the batch that waits
/// here as `Arriving` (found by the index by stay), and a batch with no item of whose stay this shard holds no copy is
/// kept again with a new id.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adopt_transient_batch(
    transfer: TransferId,
    to_realm: RealmId,
    dst_realm_fence: Fence,
    items: Vec<TransientItem>,
    config: &StubConfig,
    regions: &RealmRegions,
    placements: &PlacementLedger,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    // ★ D10: the id of this batch's copies that wait here (one batch, one id at one shard), if any.
    let mut adopt: Option<u64> = items
        .iter()
        .find_map(|item| arriving_id(owned, item.entity, transfer));
    let no_item = items.is_empty();
    match applied.journal_step(transfer, TRANSIENT_BATCH_STEP) {
        StepOutcome::FirstApply => {
            let mut adopted = false;
            // ★ D10: whether an item found a copy here whose stay this batch began.
            let mut found_stay = false;
            for item in items {
                // SANITIZE network input at the decode-ingress chokepoint (D-7b): a corrupt /
                // diverged sender could carry NaN/Inf, which would poison the ballistic
                // re-advance + the render — never trust the wire pose.
                let sanitized = item.pose.sanitized();
                // THE RECEIVER'S CONVERSION — an UPWARD hand-off arrives in the child's frame and
                // only THIS realm can add where it put that child (SL1); a pose already in this
                // realm's frame passes verbatim; anything else is the refusal arm below.
                let pose = match place_arriving_pose(
                    sanitized, to_realm, config, regions, placements, stats,
                ) {
                    Ok(placed) => placed,
                    Err(err) => {
                        stats.transient_arrivals_unplaceable += 1;
                        tracing::error!(
                            %err,
                            transfer = ?transfer,
                            entity = %item.entity,
                            arriving = ?sanitized.frame,
                            into = ?to_realm,
                            own = ?config.realm,
                            "refusing a transient item this shard cannot place — NOT adopted (a \
                             counted loss within the Transient class budget)"
                        );
                        continue;
                    }
                };
                // ★ D1, THE STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): an item
                // whose thing this shard holds already never takes its place ([`item_may_land`]).
                if !item_may_land(owned, item.entity, transfer) {
                    stats.transient_items_already_here += 1;
                    found_stay |= holds_stay(owned, item.entity, transfer);
                    continue;
                }
                let id = *adopt.get_or_insert_with(|| owned.3.mint());
                // ★ ONE THING, ONE PLACE (S1.8): the batch's record replaced a copy at rest, as it replaced a moving
                // one. ★ CORRECTED by D1: a copy at rest is a held copy, so it refuses the item above, and the record
                // replaces only a moving copy that gives way.
                owned.0.insert(
                    item.entity,
                    Transient {
                        pose,
                        anchor_fence: dst_realm_fence,
                        status: TransientStatus::Arriving {
                            batch: transfer,
                            adopt: id,
                        },
                        // Seed to the adopted pose offset: the first evaluation segment is degenerate.
                        prev_offset: pose.pos,
                        // ★ (jjj)'s cure: this batch began the thing's stay here (PH46).
                        stay: transfer,
                    },
                );
                stats.transients_adopted += 1;
                adopted = true;
            }
            // ★ E-3: no thing waits as `Arriving` to bring this batch's acknowledgement again, so the id does. ★ D10:
            // not where an item found a copy whose stay this batch began (the hand-over ended here, or its copy waits).
            if !(adopted | found_stay) {
                let id = *adopt.get_or_insert_with(|| owned.3.mint());
                owned.2.keep(transfer, id);
                stats.transient_batches_kept += 1;
            }
        }
        StepOutcome::AlreadyApplied => {
            stats.transients_adopt_redelivered += 1;
            adopt = adopt
                .or(owned.2.kept_id(transfer))
                .or_else(|| keep_again(no_item, transfer, owned, stats));
        }
    }
    if let Some(adopt) = adopt {
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                transfer_id: transfer,
                step_id: TRANSIENT_BATCH_STEP,
                adopt,
            }),
        );
    }
}

/// ★ E-3 AGAIN FOR A BATCH WITH NO ITEM (the track's decision under PH30; the step 1 plan's §3.63; ★ CORRECTS §3.62
/// item 8's "with neither it sends nothing" for a batch with no item): a batch that holds no item comes again in this
/// life after its kept id ended here (its promote ended it, the discard of its copy, or a self-fence). It is kept again
/// with a new id and acknowledged, as at its first application. The row of the batch's step guards a THING against a
/// second copy; a batch with no item holds no thing, so the row does not stop its keep. This gives an id to a saga that
/// lost its own: a restarted orchestrator asks with the query, finds "no copy", and re-solicits the source, which ships
/// the batch with no item again. With no live saga, the orchestrator answers the acknowledgement with the discard of
/// that copy. A batch with an item keeps item 8's rule: no second copy and no acknowledgement in one life.
///
/// Example: a crate came to rest in System 7 between its request and its grant, so hand-over B moves no thing. The
/// galaxy keeps B, and the promote ends it; the orchestrator dies before the proof comes. At its next boot it asks the
/// galaxy with the query, finds no copy, and re-solicits System 7, which ships B with no item again. The galaxy keeps B
/// again with a new id, and the saga promotes that id and ends.
///
/// ★ THE GUARD: ONE BATCH, ONE ID AT ONE SHARD (a review of 2c; the track's decision under PH30; the step 1 plan's
/// §3.64; ★ CORRECTS the first form, which kept the batch again wherever no kept id named it). Before the mint, the
/// index by stay tells what this shard holds of the hand-over (no walk):
/// - a copy of it that waits here as `Arriving`: the batch takes that copy's id, and nothing is kept. The first form
///   minted a second id there; the saga takes the newest id, so its promote ended the keep with the proof "ended", and
///   the discard of the first id then removed the thing's only copy, counted as a late copy and not as a loss;
/// - a copy of it held here, moving or at rest: the hand-over ended here, so nothing is kept and nothing is sent (item
///   8's rule; a saga that lost its id gets its proof from the query);
/// - neither: a batch with no item is kept again with a new id (E-3 again); a batch with an item sends nothing.
///
/// Example: System 8's shard adopts a crate in hand-over B after System 7's first re-ship, and then System 7's shard
/// restarts. System 7's second re-solicit finds no crate, so B comes to System 8 again with no item. System 8 sends the
/// id of the crate's waiting copy again and keeps nothing, so the saga promotes the crate.
fn keep_again(
    no_item: bool,
    transfer: TransferId,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
) -> Option<u64> {
    let waiting = owned
        .with_stay(transfer)
        .find_map(|entity| arriving_id(owned, entity, transfer));
    let holds = owned.with_stay(transfer).next().is_some();
    waiting.or_else(|| {
        (no_item & !holds).then(|| {
            let id = owned.3.mint();
            owned.2.keep(transfer, id);
            stats.transient_batches_kept += 1;
            id
        })
    })
}

/// ★ D10: the adopt id of the copy of `entity` that waits here as `Arriving` in the batch `batch`, if one waits (a
/// lookup by key; no walk).
pub(crate) fn arriving_id(
    owned: &OwnedTransients,
    entity: EntityId,
    batch: TransferId,
) -> Option<u64> {
    match owned.0.get(&entity).map(|t| t.status) {
        Some(TransientStatus::Arriving { batch: b, adopt }) if b == batch => Some(adopt),
        _ => None,
    }
}

/// ★ D10: whether the copy of `entity` here, moving or at rest, holds the stay `stay` (a lookup by key; no walk).
fn holds_stay(owned: &OwnedTransients, entity: EntityId, stay: TransferId) -> bool {
    owned
        .0
        .get(&entity)
        .or_else(|| owned.1.get(&entity))
        .is_some_and(|t| t.stay == stay)
}

/// ★ D1, THE LOOSE ADOPT'S STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): whether an
/// item of the batch `transfer` may take its place here. The answer reads the copy that this shard holds for the
/// thing, never a row, so the adopt gives the same result with its row and without it. The item lands where this
/// shard holds no copy, or a moving copy that gives way ([`copy_gives_way`]). A copy at rest is a held copy, so it
/// never gives way. Two lookups, no walk.
///
/// Example: a crate rests in the galaxy in the stay that batch B began. A copy of B comes after the galaxy's row for B
/// left, and the crate stays held; the copy is counted (`transient_items_already_here`) and acknowledged.
pub(crate) fn item_may_land(
    owned: &OwnedTransients,
    entity: EntityId,
    transfer: TransferId,
) -> bool {
    owned.1.get(&entity).is_none()
        & owned
            .0
            .get(&entity)
            .is_none_or(|copy| copy_gives_way(copy, transfer))
}

/// ★ D1: whether a moving copy gives way to an item of the batch `transfer`. Monomorphic (HR5):
/// - a `Departing` copy of another stay gives way: the thing came back before its old source retired that copy. A
///   `Departing` copy whose stay this batch began does not: a late copy of the batch never takes its place;
/// - the source's own copy in this batch (`Held` with this batch as its outbound) gives way: the hand-over's two realms
///   share this shard, and the arriving copy takes the place of the one that leaves (a co-hosted crossing);
/// - a copy in any other counted tier (`Held`, `Crossing`) and an `Arriving` copy never give way: the thing is held
///   here, or it arrives here in a hand-over (this one, or another).
///
/// Example: a crate leaves the galaxy for System 8 (its galaxy copy `Departing`) and comes straight back in a new batch;
/// the new batch's copy takes the place of the `Departing` copy.
fn copy_gives_way(copy: &Transient, transfer: TransferId) -> bool {
    match copy.status {
        TransientStatus::Departing { .. } => copy.stay != transfer,
        TransientStatus::Held {
            outbound: Some(batch),
        } => batch == transfer,
        TransientStatus::Held { outbound: None }
        | TransientStatus::Crossing { .. }
        | TransientStatus::Arriving { .. } => false,
    }
}

/// CA-1 S3/S4 DEST LIVENESS — re-emit `BatchAdopted` every tick for each DISTINCT batch this shard still
/// holds `Arriving`. This is the liveness half of the over-discard guarantee: the orchestrator's
/// `dest_adopted` latch is set from a `BatchAdopted` in the inbox, so re-presenting the ack every tick means
/// a transiently-lost single ack never strands the batch (the latch is re-established the next tick the ack
/// lane delivers) — and on the exact budget-maturity tick the ack is in the inbox to be latched pre-scan.
/// Gated PURELY on `Arriving`-presence (adopt is LEASE-FREE — NO authority/realm gate; a `self_fence`
/// would have already dropped the `Arriving` items via `self_fence_drop_transients`, so a self-fenced
/// holder naturally re-drives nothing). DISTINCT batches only (`BTreeSet`, deterministic order): a batch of
/// N items yields ONE ack, not N — the MMO-scale discipline (a 1000-bullet batch is one re-drive, never
/// 1000). Idempotent at the orchestrator: a re-driven `BatchAdopted` on a saga past `AwaitAdopt` is absorbed
/// by the FSM catch-all. TERMINATION: a permanently-orphaned `Arriving` item is dropped by the realm
/// self-fence (`self_fence_grace_ticks > 0`, enforced at prod boot) → the re-drive then stops (nothing
/// Arriving); in a finite test rig it is bounded by the run length.
///
/// ★ THE KEPT BATCHES TOO ((jjj)'s end, rule E-3; ruling PH46; the step 1 plan's §3.58): each batch that this shard
/// applied with no adopted item is acknowledged here at each tick, until its promote, its discard or the realm's
/// self-fence ends it (the book's third part). One acknowledgement a batch, never one a thing.
///
/// ★ EACH COPY BY ITS ADOPT ID (D10; ruling PH48; the step 1 plan's §3.60 item 2.3): one acknowledgement for each
/// distinct (batch, adopt id) that waits here ([`TransferAck::CopyAdopted`]), so the orchestrator learns the id of
/// each copy that it can promote, and a copy that no live hand-over can promote gets its discard.
pub(crate) fn redrive_pending_adoptions(
    config: Res<StubConfig>,
    owned: Res<OwnedTransients>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    let mut copies: BTreeSet<(TransferId, u64)> =
        owned.2.kept.iter().map(|(b, a)| (*b, *a)).collect();
    for t in owned.0.values() {
        if let TransientStatus::Arriving { batch, adopt } = t.status {
            copies.insert((batch, adopt));
        }
    }
    for (batch, adopt) in copies {
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                transfer_id: batch,
                step_id: TRANSIENT_BATCH_STEP,
                adopt,
            }),
        );
        stats.batch_adopts_redriven += 1;
    }
}

/// SOURCE — phase 1 of the structural drop-before-promote (D-7b): on `TransientRelease` flip this
/// batch's `Held{outbound: Some(b)}` items to the UNCOUNTED `Departing{b}` tier (the source stops
/// counting + rendering BEFORE the dest promotes — a clean hand-off, NOT a loss) and ALWAYS ack
/// `DropApplied`(`TRANSIENT_RELEASE_STEP`) to gate the dest promote. Journaled idempotent: a
/// redelivery re-acks WITHOUT re-flipping (at-least-once). The item is RETAINED (not removed) so a
/// dest-crash-mid-promote can re-drive against it; `on_release_complete` retires it later.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_transient_release(
    rel: TransientHandoff,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
    config: &StubConfig,
    outbox: &mut OutboundBox,
) {
    match applied.journal_step(rel.transfer, TRANSIENT_RELEASE_STEP) {
        StepOutcome::FirstApply => {
            for t in owned.0.values_mut() {
                if let TransientStatus::Held { outbound: Some(b) } = t.status
                    && b == rel.transfer
                {
                    t.status = TransientStatus::Departing { batch: b };
                    stats.transients_handed_off += 1;
                }
            }
        }
        StepOutcome::AlreadyApplied => stats.transient_release_noop += 1,
    }
    // ALWAYS ack (at-least-once — the ack GATES the dest promote, so a lost ack must be re-ackable).
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::DropApplied {
            transfer_id: rel.transfer,
            step_id: TRANSIENT_RELEASE_STEP,
        }),
    );
}

/// DEST — phase 2 (PROMOTE, D-7b): on `TransientDrop` flip this batch's `Arriving{b}` items to
/// authoritative `Held{outbound: None}`, re-anchoring to the batch's commit fence, and ALWAYS ack
/// `DropApplied`(`TRANSIENT_DROP_STEP`) (the promote-confirm that drives the source `ReleaseComplete`).
/// Reachable only after the source released (the orchestrator gates it on the source's `DropApplied`),
/// so the source is already uncounted — the holder set is never `{source, dest}`. Journaled idempotent.
///
/// ★ THE PROMOTE OF ONE COPY (D10; ruling PH48; wire minor 53): the promote arrives as
/// [`InterShardFlow::TransientPromote`], names the adopt id of the copy, and gets [`TransferAck::PromoteProof`].
/// ★ THE ANSWER READS THE STATE, NEVER THE ROW (the step 1 plan's §3.62 item 2; ★ CORRECTS the stage before the rules,
/// which promoted every `Arriving` copy of the batch and always proved "promoted"): the promote of (B, a) promotes the
/// `Arriving` copies of (B, a) and ends the kept batch (B, a); its proof says what this shard holds of B
/// ([`promote_outcome`]): "promoted", "ended" or "no copy", or no proof where only a copy of B with another id waits
/// here (the re-drive then gives that id to the saga). The row of step 12 only counts a promote that came again
/// (`transient_drop_noop`); the answer is the same with the row and without it. By the index; no walk.
///
/// **Example.** The galaxy restarted after it adopted a crate in hand-over B, and the batch came again, so the crate
/// waits with a new id a2. A late promote of a1 promotes nothing and gets no proof (counted,
/// `transient_promote_other_copy`); the promote of a2 promotes the crate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_transient_promote(
    promote: TransientCopy,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
    config: &StubConfig,
    outbox: &mut OutboundBox,
) {
    stats.transient_drop_noop += u64::from(
        applied.journal_step(promote.transfer, TRANSIENT_DROP_STEP) == StepOutcome::AlreadyApplied,
    );
    let OwnedTransients(moving, still, empty, _) = owned;
    let found = moving.promote_copies(promote.transfer, promote.adopt, promote.fence);
    stats.transients_promoted += found.promoted;
    // ★ E-3 with D10: the promote of (B, a) ends the kept batch (B, a) only.
    let ended = empty.end_copy(promote.transfer, promote.adopt);
    let held = found.held | still.with_stay(promote.transfer).next().is_some();
    let other = found.other_id | empty.kept_id(promote.transfer).is_some();
    match promote_outcome(found.promoted > 0, ended, held, other) {
        Some(outcome) => outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::TransferAck(TransferAck::PromoteProof {
                transfer_id: promote.transfer,
                step_id: TRANSIENT_DROP_STEP,
                adopt: promote.adopt,
                outcome,
            }),
        ),
        None => stats.transient_promote_other_copy += 1,
    }
}

/// ★ THE DISCARD OF ONE COPY (D10; ruling PH48; wire minor 53; the step 1 plan's §3.62 item 9): the orchestrator's
/// answer to an acknowledgement (B, a) that no live hand-over can promote: it came after the promote's proof, from a
/// node that is not the hand-over's destination, or for a hand-over that ended (D2). It removes the `Arriving` copies
/// of (B, a) (found by the index), ends the kept batch (B, a), and writes the row of step 11, so a later copy of the
/// batch in this life adds no copy. It acts by the state at each delivery, never gated by a row of its own: a later
/// copy with a newer id gets its own discard. Each removed copy is counted as a late copy
/// (`transient_late_copies_discarded`), never as a loss: the thing is held where its hand-over put it. No
/// acknowledgement (no saga waits for it). The old discard ([`on_transient_discard`], no id) stays for the resolution
/// before the adopt at a dead source.
///
/// **Example.** A crate's batch comes late to the galaxy after the crate went on to System 8. The galaxy adopts the late
/// copy with a new id and acknowledges it; no live hand-over can promote it, so the orchestrator answers with the
/// discard of that copy, and the galaxy removes it. The crate stays only in System 8.
pub(crate) fn on_transient_discard_copy(
    copy: TransientCopy,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
) {
    let _ = applied.journal_step(copy.transfer, TRANSIENT_BATCH_STEP);
    stats.transient_late_copies_discarded += owned.0.remove_arriving(copy.transfer, copy.adopt);
    owned.2.end_copy(copy.transfer, copy.adopt);
}

/// ★ D5's RE-SOLICIT (ruling PH47's SL6 word; wire minor 52; the step 1 plan's §3.62 item 7): the orchestrator asks this
/// source to ship a hand-over's batch again, because the hand-over's destination holds nothing of it ("no copy"). The
/// source finds the thing by its key (two lookups, no walk):
/// - it holds the thing in that hand-over (`Crossing` of the batch, `Held` with the batch as its outbound, or
///   `Departing` of the batch): it ships the batch again to the destination that the re-solicit names (the node, the
///   realm and the realm's fence, as the grant named them), with the thing at its current pose, by the emit's own
///   conversion. A `Crossing` copy becomes `Held` with the batch as its outbound (the emit does not ship it again); the
///   other tiers stay. A refused conversion is rule E-1: the thing stays here as a held copy, takes the batch's id as
///   its stay, and the batch ships with no item (a later retire finds no `Departing` copy to remove). ★ CORRECTED BY
///   RULE R1 (a review of 2c; the track's decision under PH30; the step 1 plan's §3.64): rule E-1 only for a
///   `Crossing` copy, which no batch carried yet. A refused conversion of a copy that the hand-over shipped before
///   (`Held` with the batch as its outbound, or `Departing` of the batch) ships nothing, and the copy stays as it is,
///   counted (`transient_re_solicits_refused`); the saga asks again at its next timeout. A copy of the thing can wait
///   at the destination (an earlier re-ship, or a late copy of the first batch), so a thing taken back here could be
///   held twice. ★ REGISTERED (D-PHYS-1 (bbbb); read in the code, NOT RUN): the conversion reads the frozen pose at
///   the head book's instant of now, so where the destination moved away from it (a planet on its orbit, a flying
///   hull), or the pose lies inside this realm again, the refusal lasts while this source lives and the thing is
///   stranded here (its end: a design item of 2d);
/// - else: it ships the batch with no item (rule E-1's form), counted (`transient_re_solicits_empty`);
/// - with no realm lease: it ships nothing, counted (`transient_re_solicits_no_lease`; registered: the saga waits until
///   the lease returns or the source dies).
///
/// **Example.** System 8's shard restarts after it adopted a crate from the galaxy, before the crate's promote. The
/// galaxy's copy is `Departing`. The promote finds no copy in System 8, so the orchestrator re-solicits the galaxy, and
/// the galaxy ships the crate's batch again to System 8, which adopts it with a new id. If the galaxy's conversion
/// refuses at that tick, the galaxy ships nothing and keeps its `Departing` copy (R1): the first re-ship can still
/// land in System 8, and its promote must find the crate held nowhere else.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_transient_re_solicit(
    re_solicit: TransientReSolicit,
    realm_fence: Option<Fence>,
    config: &StubConfig,
    clock: &ClockSample,
    regions: &RealmRegions,
    placements: &PlacementLedger,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let Some(src_realm_fence) = realm_fence else {
        stats.transient_re_solicits_no_lease += 1;
        return;
    };
    // ★ R1: no items at all (not an empty list) where a refused conversion meets a copy that the hand-over shipped
    // before: nothing ships.
    let Some(items) = re_ship_items(re_solicit, config, clock, regions, placements, owned, stats)
    else {
        stats.transient_re_solicits_refused += 1;
        return;
    };
    stats.transient_re_solicits_reshipped += u64::from(!items.is_empty());
    stats.transient_re_solicits_empty += u64::from(items.is_empty());
    ship_batch(
        re_solicit.transfer,
        BatchOut {
            dest: re_solicit.dest,
            to_realm: re_solicit.to_realm,
            dst_realm_fence: re_solicit.dst_realm_fence,
            items,
        },
        src_realm_fence,
        config,
        clock,
        outbox,
    );
}

/// ★ D5: the items that a re-solicit ships — the thing, where this source holds it in the hand-over and its conversion
/// passes; else none. The copy's new tier and stay go in through the moving part's own insert, so its index pair
/// follows (rule E-1 where the conversion refuses). ★ R1 (the step 1 plan's §3.64): `None` (ship nothing, the copy as it
/// is) where the conversion refuses a copy that the hand-over shipped before ([`shipped_in`]); rule E-1 only for a
/// copy that no batch carried yet.
#[allow(clippy::too_many_arguments)]
fn re_ship_items(
    re_solicit: TransientReSolicit,
    config: &StubConfig,
    clock: &ClockSample,
    regions: &RealmRegions,
    placements: &PlacementLedger,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
) -> Option<Vec<TransientItem>> {
    let batch = re_solicit.transfer;
    let found = re_solicit
        .subject
        .transfer_subject_entity()
        .and_then(|entity| owned.0.get(&entity).map(|t| (entity, *t)))
        .filter(|(_, t)| holds_in(t.status, batch));
    let Some((entity, copy)) = found else {
        return Some(Vec::new());
    };
    let pose = flush_pose_for_dest(
        copy.pose,
        re_solicit.to_realm,
        config,
        regions,
        placements,
        clock.universe_tick,
        stats,
        true,
    );
    let (status, stay, items) = match pose {
        Some(pose) => (
            after_re_ship(copy.status, batch),
            copy.stay,
            Some(vec![TransientItem {
                entity,
                pose,
                state: Vec::new(),
            }]),
        ),
        // ★ R1: a copy that this hand-over shipped before stays as it is, and nothing ships.
        None if shipped_in(copy.status) => (copy.status, copy.stay, None),
        // ★ E-1: the thing stays here, held, and the batch's id is its stay.
        None => (
            TransientStatus::Held { outbound: None },
            batch,
            Some(Vec::new()),
        ),
    };
    owned.0.insert(
        entity,
        Transient {
            status,
            stay,
            ..copy
        },
    );
    items
}

/// ★ D5: whether a copy in `status` holds its thing in the hand-over `batch` at this source: `Crossing` of the batch,
/// `Held` with the batch as its outbound, or `Departing` of the batch. Monomorphic (HR5).
pub(crate) fn holds_in(status: TransientStatus, batch: TransferId) -> bool {
    match status {
        TransientStatus::Crossing { batch: b, .. }
        | TransientStatus::Held { outbound: Some(b) }
        | TransientStatus::Departing { batch: b } => b == batch,
        TransientStatus::Held { outbound: None } | TransientStatus::Arriving { .. } => false,
    }
}

/// ★ R1 (the step 1 plan's §3.64): whether a copy that holds its thing in a hand-over ([`holds_in`]) was shipped in it
/// before: `Held` with the batch as its outbound, or `Departing` of the batch. A `Crossing` copy was not (no batch
/// carried it yet). Monomorphic (HR5).
///
/// Example: the galaxy released a crate in hand-over B (its copy `Departing`), so a copy of the crate in B can wait in
/// System 8; a `Crossing` crate waits for this tick's emit, and no copy of it in B is anywhere else.
fn shipped_in(status: TransientStatus) -> bool {
    !matches!(status, TransientStatus::Crossing { .. })
}

/// ★ D5: a copy's tier after its batch ships again: a `Crossing` copy is marked sent (`Held` with the batch as its
/// outbound), as the emit marks it; the other tiers stay.
fn after_re_ship(status: TransientStatus, batch: TransferId) -> TransientStatus {
    match status {
        TransientStatus::Crossing { .. } => TransientStatus::Held {
            outbound: Some(batch),
        },
        other => other,
    }
}

/// SOURCE — phase 3 (D-7b): on `ReleaseComplete` (after the dest's promote-confirm) RETIRE this
/// batch's retained `Departing{b}` items. STATE-idempotent (like the durable retained-ghost teardown,
/// `remove_retained_ghost`): a redelivery finds no `Departing` item and is a counted no-op
/// (`transient_release_noop`). D-7d: it now ALWAYS acks `DropApplied`(`TRANSIENT_COMPLETE_STEP`) — the
/// `SourceRetired` signal that drives the saga's `BatchHandoff` tail to `Done` (so a lost
/// `ReleaseComplete` is RE-DRIVEN by the saga's `AwaitComplete` Timeout, not left until a realm
/// self-fence). The ack fires on BOTH paths (removed + already-gone) so a redelivery is still ackable;
/// the orchestrator's tombstoned saga absorbs the duplicate as a no-op.
pub(crate) fn on_release_complete(
    rc: TransientHandoff,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
    config: &StubConfig,
    outbox: &mut OutboundBox,
) {
    let mut to_remove: Vec<EntityId> = Vec::new();
    for (entity, t) in owned.0.iter() {
        if let TransientStatus::Departing { batch } = t.status
            && batch == rc.transfer
        {
            to_remove.push(*entity);
        }
    }
    if to_remove.is_empty() {
        stats.transient_release_noop += 1;
    } else {
        for entity in to_remove {
            owned.0.remove(&entity);
        }
    }
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::DropApplied {
            transfer_id: rc.transfer,
            step_id: TRANSIENT_COMPLETE_STEP,
        }),
    );
}

/// SOURCE — D-7d dead-DEST resolution: on `TransientAbandon` (the dest died mid-handoff, so the only
/// promote target is gone) DROP this batch's retained items — `Departing{b}` (already released) OR
/// `Held{outbound: Some(b)}` (the dest died before the source released) — as an ACCOUNTED loss: each is
/// removed + bucketed into `transients_lost_in_handover` by kind (the SAME budget the realm self-fence
/// feeds — DRY, so `verify_transient_loss_budget` reads ONE honest population) + counted in
/// `transients_departure_cancelled`. Journaled idempotent (`TRANSIENT_ABANDON_STEP`): a redelivery
/// short-circuits, so the loss counts EXACTLY once. A corrupt kind tag (HR2 — never decode-to-default)
/// is still removed but NOT bucketed (no kind to attribute the loss to — the `Err` arm).
pub(crate) fn on_transient_abandon(
    abandon: TransientHandoff,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
) {
    match applied.journal_step(abandon.transfer, TRANSIENT_ABANDON_STEP) {
        StepOutcome::FirstApply => {
            let mut to_remove: Vec<EntityId> = Vec::new();
            for (entity, t) in owned.0.iter() {
                let in_batch = match t.status {
                    TransientStatus::Departing { batch } => batch == abandon.transfer,
                    TransientStatus::Held {
                        outbound: Some(batch),
                    } => batch == abandon.transfer,
                    _ => false,
                };
                if in_batch {
                    to_remove.push(*entity);
                }
            }
            for entity in to_remove {
                owned.0.remove(&entity);
                stats.transients_departure_cancelled += 1;
                if let Ok(kind) = EntityKind::from_tag(entity.kind_tag()) {
                    *stats.transients_lost_in_handover.entry(kind).or_insert(0) += 1;
                }
            }
        }
        StepOutcome::AlreadyApplied => stats.transient_release_noop += 1,
    }
}

/// DEST — R-6d3c NEVER-restart closure: on `TransientDiscard` (the source died in
/// `BatchHandoff::AwaitAdopt`, PRE-adopt, so the batch is being counted lost) REMOVE any
/// `Arriving{batch==transfer}` item as an ACCOUNTED loss AND POISON `(transfer, TRANSIENT_BATCH_STEP)`
/// — so a LATE outbox replay of the batch adopts as `AlreadyApplied` and never re-inserts an orphan
/// (the exact silent-loss interleave; `adopt_transient_batch` hits its `AlreadyApplied` arm,
/// `stub.rs` `TRANSIENT_BATCH_STEP`). Journaled idempotent by `(transfer, TRANSIENT_DISCARD_STEP)`: a
/// redelivery short-circuits, so the loss counts EXACTLY once. Ack-FREE — the resolving saga is
/// terminal (mirroring `on_transient_abandon`). A corrupt kind tag (HR2 — never decode-to-default) is
/// still removed + counted in `transients_discarded_source_crash` but NOT bucketed (the `Err` arm).
pub(crate) fn on_transient_discard(
    discard: TransientHandoff,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
) {
    match applied.journal_step(discard.transfer, TRANSIENT_DISCARD_STEP) {
        StepOutcome::FirstApply => {
            // POISON the adopt: record `(transfer, TRANSIENT_BATCH_STEP)` so a late replayed
            // `adopt_transient_batch` is `AlreadyApplied` (never re-inserts). The return value is
            // ignored — we only need the row present. (If the adopt already ran, this is a harmless
            // no-op insert; its `Arriving` items are then removed by the loop below.)
            let _ = applied.journal_step(discard.transfer, TRANSIENT_BATCH_STEP);
            let mut to_remove: Vec<EntityId> = Vec::new();
            for (entity, t) in owned.0.iter() {
                if let TransientStatus::Arriving { batch, .. } = t.status
                    && batch == discard.transfer
                {
                    to_remove.push(*entity);
                }
            }
            for entity in to_remove {
                owned.0.remove(&entity);
                stats.transients_discarded_source_crash += 1;
                if let Ok(kind) = EntityKind::from_tag(entity.kind_tag()) {
                    *stats.transients_lost_in_handover.entry(kind).or_insert(0) += 1;
                }
            }
        }
        StepOutcome::AlreadyApplied => stats.transient_release_noop += 1,
    }
    // ★ E-3: the discard ends a kept batch's acknowledgements (a batch not kept is a no-op).
    owned.2.end(discard.transfer);
}

/// On a realm SELF-FENCE (the lease was taken over / revoked), DROP every transient this shard
/// tracked (D-7) — they were anchored to the now-lost lease with NO hand-off: a counted LOSS (the
/// declared-loss path; D-7b's `LossBudget` gate reads `transients_dropped`). Durable dots are
/// RETAINED (authority.rs owns them); only the held-set-anchored transients are lost. The `+= 0` on
/// an empty set is a covered straight-line no-op (the happy path never loses the realm).
pub(crate) fn self_fence_drop_transients(owned: &mut OwnedTransients, stats: &mut StubStats) {
    // GROSS eviction count (ops visibility) — every tier, and ★ every thing at rest (S1.8: the book's
    // second part; a thing at rest is settled, so it is a resident eviction, never a hand-over loss).
    stats.transients_dropped += (owned.0.len() + owned.1.len()) as u64;
    // HANDOVER-attributable per-kind LOSS (the D-7b.3 budget gate reads THIS, never the gross count):
    // only `is_in_handover()` items are an in-flight transfer loss; a settled `Held{outbound: None}`
    // is a resident eviction OUT of budget scope. A corrupt kind tag (HR2 — never decode-to-default)
    // is counted GROSS but NOT bucketed (the `Err` arm — it has no kind to attribute the loss to).
    for (entity, t) in owned.0.iter() {
        if t.status.is_in_handover()
            && let Ok(kind) = EntityKind::from_tag(entity.kind_tag())
        {
            *stats.transients_lost_in_handover.entry(kind).or_insert(0) += 1;
        }
    }
    owned.0.clear();
    owned.1.clear();
    // ★ (jjj)'s end: the hand-overs that move no thing go too (they hold no thing, so nothing is lost).
    owned.2.clear();
}
