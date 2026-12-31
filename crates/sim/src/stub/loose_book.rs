//! THE BOOK OF LOOSE THINGS: the debris and projectiles that this shard tracks, each copy in its tier.
//!
//! Owns: the record of one copy ([`Transient`]), its lifecycle tiers ([`TransientStatus`]), and the book's four parts
//! ([`OwnedTransients`]): the moving things ([`MovingThings`]), the things at rest ([`StillThings`]), the hand-overs
//! that move no thing ([`EmptyBatches`]) and this life's adopt ids ([`AdoptIds`]); and the indexes that find the copies of
//! one hand-over.
//!
//! Does NOT own: a step of a hand-over (`stub::transient`: the emit, the adopt, the release, the promote, the retire and
//! their closures), nor how a loose thing moves (`stub::loose`, the realm's one law).
//!
//! ★ THE AWAKE AND THE DORMANT (ruling PH52; the step 1 plan's §3.83 items 2, 3 and 5): the second part keeps which
//! things at rest are awake (observers of the fold) and a log of its changes for their rows (`stub::rest_rows`); the
//! first part keeps the pins of the woken things whose delete is not proven yet.
//!
//! ★ NO STEP OF A HAND-OVER WALKS THIS BOOK (slice 2's part 2g: D8's rest and D-PHYS-1 (ppp); rulings PH46 to PH48; the
//! step 1 plan's §3.75): the maps are private to this module. A step finds its copies by the indexes. A pass over every
//! copy has one name, `walk` (to read) or `walk_motions` (to change a motion, never a tier or a stay), and a text fence
//! lists the modules that may call them, each with its reason (`crate_isolation.rs`).
//!
//! **Example.** 1 000 shells fly in System 7, and one of them crosses into the galaxy. Its release reads the index by
//! hand-over, finds that one shell and marks it released; it reads none of the other 999.

use crate::io::LifeDraw;
use crate::stub::handed::{Handed, HandsOver};
use crate::stub::stand::Patch;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::glam::DVec3;
use vd_core::placement::PlacementLedger;
use vd_core::pose::{LatticePos, RealmId, StampedPose};
use vd_core::{EntityId, Fence, NodeId, TransferId, UniverseTick};
use vd_wire::intershard::{GENESIS_STAY, TransientCrossingGrant};

/// One TRANSIENT (debris/projectile) this shard tracks (D-7). Pose-only for D-7a — the ballistic
/// `(pose0, v0)` blob that lets the dest re-advance closed-form is D-7b (`TransientItem.state`). The
/// `Held` subset (Arriving EXCLUDED) is the authoritative ground truth; a transient is NEVER a
/// directory `OwnerRecord` (a 1000-debris burst writes ZERO directory rows — burst isolation, HR2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transient {
    pub pose: StampedPose,
    /// The realm-lease fence the set is anchored to (set at adopt = the dest realm fence). The
    /// `TRANSIENT-AUTHORITY-HELD` oracle cross-checks this against a committed go-token, and against the
    /// shard's own realm lease at this fence or a newer one (★ CORRECTED by S0, (aaaa): a new life may hold
    /// its realm at a newer fence than the hand-over that placed the thing).
    pub anchor_fence: Fence,
    pub status: TransientStatus,
    /// Slice 3d — where the scan read this thing last, and ★ at which tick (F8-16b, rule 7): the START endpoint of THIS
    /// tick's swept boundary segment in `evaluate_realm_boundaries` (the transient twin of
    /// `Dot::prev_offset`). Seeded to the pose at every construction site so tick-1's segment
    /// is degenerate, then written LAST each evaluation tick — anti-tunneling over the whole segment.
    pub prev_offset: LatticePos,
    pub prev_at: UniverseTick,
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
    /// ★ ITS ADOPT ID (D10; ruling PH48, the SL6 yes; wire minor 54; the step 1 plan's §3.60 item 2 and §3.62): the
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

/// ★ A COPY'S PLACE IN A HAND-OVER (slice 2's part 2g; the step 1 plan's §3.75 item 2): the four tiers in which a
/// hand-over holds a copy — the first word of each entry of the index by hand-over ([`MovingThings::in_tier`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HandOverTier {
    /// The copy waits to leave ([`TransientStatus::Crossing`]): the next emit ships it.
    Crossing,
    /// The copy left, and its realm still counts it ([`TransientStatus::Held`] with the batch as its outbound): the
    /// release flips it.
    Outbound,
    /// The copy is released ([`TransientStatus::Departing`]): the retire removes it.
    Departing,
    /// The copy was adopted here ([`TransientStatus::Arriving`]): it waits for its promote.
    Arriving,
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

    /// ★ THE HAND-OVER THAT HOLDS THIS COPY, and the copy's place in it; `None` for a free one, a settled
    /// `Held{outbound: None}` (slice 2's part 2g; it ★ REPLACES `is_in_handover`, which gave only the yes or no). The one
    /// reading behind the index by hand-over. It also answers whether a copy that a realm's self-fence drops is an
    /// in-flight transfer LOSS (counted against the kind's `LossBudget`, D-7b.3) or a resident eviction: a loss is a copy
    /// in a hand-over. Monomorphic (HR5).
    #[must_use]
    pub fn hand_over(&self) -> Option<(HandOverTier, TransferId)> {
        match *self {
            TransientStatus::Held { outbound: None } => None,
            TransientStatus::Held {
                outbound: Some(batch),
            } => Some((HandOverTier::Outbound, batch)),
            TransientStatus::Crossing { batch, .. } => Some((HandOverTier::Crossing, batch)),
            TransientStatus::Departing { batch } => Some((HandOverTier::Departing, batch)),
            TransientStatus::Arriving { batch, .. } => Some((HandOverTier::Arriving, batch)),
        }
    }
}

/// The transients this shard tracks, by entity id (D-7). The `is_held()` subset is the
/// `TRANSIENT-AUTHORITY-HELD` oracle ground truth — anchored to the realm-lease fence, never the
/// directory. Sits beside `Dots`/`GhostColliderRegistration` (a sibling held-set, not a fork).
///
/// ★ TWO PARTS (S1.8; the step 1 plan's §3.45 item 5): the first holds the MOVING things (every tier),
/// the second ([`StillThings`]) the things AT REST. A thing at rest is held and settled, so the
/// passes over the moving things (containment's scan, the law's pass) never read it, and its old stamp
/// never reaches the ledger. The passes that must see every held thing read both parts: the interest
/// rows, containment's live set, the self-fence's gross count and the harness's report.
///
/// ★ THE THIRD PART ((jjj)'s end; ruling PH46; the step 1 plan's §3.58): the hand-overs that move no
/// thing ([`EmptyBatches`]). It holds no thing, so no pass over the things reads it.
///
/// ★ THE FOURTH PART (D10; ruling PH48; the step 1 plan's §3.60 item 2.1): this life's adopt ids ([`AdoptIds`]).
/// ★ THE INDEX BY STAY (a part of D8; the step 1 plan's §3.62 item 3): the first two parts each keep the pairs
/// (stay, thing) of their copies ([`MovingThings`], [`StillThings`]), so a hand-over's copies are found by its id,
/// never by a walk. ★ THE INDEX BY HAND-OVER (D8's rest; slice 2's part 2g; §3.75 item 2): the first part also keeps
/// the copies that are in a hand-over, each by its tier and its hand-over.
#[derive(bevy_ecs::prelude::Resource, Debug, Default)]
pub struct OwnedTransients(
    pub MovingThings,
    pub StillThings,
    pub EmptyBatches,
    pub AdoptIds,
);

impl OwnedTransients {
    /// ★ Whether this computer cannot know yet what it has of the hand-over `transfer` (F8-16c; ruling PH83; the step 1 plan's
    /// §3.126, rule C-4): it did not read its realm's file in this life, and it finds nothing of the hand-over. By the indexes; no
    /// walk.
    ///
    /// **Example.** The planet's new computer hears of a crate in the tick of its first lease. The crate can lie in the planet's
    /// file, which it reads behind the words of that tick.
    pub(crate) fn cannot_know_yet(&self, transfer: TransferId) -> bool {
        let finds = self.with_stay(transfer).next().is_some() | self.2.kept_id(transfer).is_some();
        !self.1.is_read() & !finds
    }

    /// The book of a new life of a shard: empty, with the adopt ids of the life whose draw is `life`.
    #[must_use]
    pub fn for_life(life: LifeDraw) -> Self {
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

    /// ★ The moving copy of `entity` comes to rest over `patches` (S1.8; the step 1 plan's §3.45 items 4 and 5): it leaves
    /// the first part, with its entries, for the second; a no-op where no moving copy is.
    pub(crate) fn rest(&mut self, entity: EntityId, patches: Vec<Patch>) {
        if let Some(thing) = self.0.remove(&entity) {
            self.1.rest(entity, thing, patches);
        }
    }

    /// ★ THE INDEXES ARE EXACT (G-INDEX-DEST, the step 1 plan's §3.62 item 12; slice 2's part 2g, §3.75 item 5): whether
    /// each index holds exactly the entries of its copies — each part's index by stay (without the genesis stay) and the
    /// moving part's index by hand-over (without the free copies). A full walk: for a test and for the harness, which
    /// asserts it after each step of each shard; never on a tick of the game.
    #[must_use]
    pub fn indexes_are_exact(&self) -> bool {
        (self.0.by_stay.0 == StayIndex::of(&self.0.things).0)
            & (self.0.by_hand_over.0 == HandOverIndex::of(&self.0.things).0)
            & (self.1.by_stay.0 == StayIndex::of(&self.1.things).0)
            // ★ PH52: each awake thing rests here, and each pin names a moving copy.
            & self.1.awake.iter().all(|e| self.1.things.contains_key(e))
            & self.0.pinned.keys().all(|e| self.0.things.contains_key(e))
            // ★ F8-16a: each record is of a moving copy in a hand-over; each window, and each mark of a landing, of a copy.
            & self.0.records.keys().all(|e| self.0.is_in_a_hand_over(e))
            & self.0.windows.keys().all(|e| self.0.things.contains_key(e))
            & self.0.lands.iter().all(|e| self.0.things.contains_key(e))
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
    /// The index of `things` built from them whole (the exactness check's reference).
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

/// ★ THE INDEX BY HAND-OVER (D8's rest and D-PHYS-1 (ppp); slice 2's part 2g; the step 1 plan's §3.75 item 2): one entry
/// for each moving copy that is in a hand-over — its tier, the hand-over's id and the thing. A free copy has no entry, so
/// with nothing in a hand-over the index is empty, and a tick's emit and re-drive read nothing. [`MovingThings`] keeps it
/// exact at each insert, removal and change of a tier; no step touches it.
///
/// Why not the index by stay: a copy that leaves in hand-over B keeps the stay that brought it here, so its release, its
/// retire and its abandon name an id that the index by stay does not hold.
///
/// **Example.** A crate leaves System 7 in hand-over B: its entry goes (waits to leave, B, crate) → (left, B, crate) →
/// (released, B, crate), and the retire removes the entry with the copy.
#[derive(Debug, Default)]
struct HandOverIndex(BTreeSet<(HandOverTier, TransferId, EntityId)>);

impl HandOverIndex {
    /// The index of `things` built from them whole (the exactness check's reference).
    fn of(things: &BTreeMap<EntityId, Transient>) -> Self {
        let mut index = Self::default();
        for (entity, t) in things {
            index.add(*entity, t.status);
        }
        index
    }

    /// The copy of `entity` is in `status`: its entry goes in (no entry for a free copy).
    fn add(&mut self, entity: EntityId, status: TransientStatus) {
        if let Some((tier, batch)) = status.hand_over() {
            self.0.insert((tier, batch, entity));
        }
    }

    /// The copy of `entity` is no longer in `status` (it left, or its tier changed): its entry goes.
    fn remove(&mut self, entity: EntityId, status: TransientStatus) {
        if let Some((tier, batch)) = status.hand_over() {
            self.0.remove(&(tier, batch, entity));
        }
    }

    /// Every thing whose copy is in `tier` of the hand-over `batch`, in order.
    fn in_tier(
        &self,
        tier: HandOverTier,
        batch: TransferId,
    ) -> impl Iterator<Item = EntityId> + '_ {
        self.0
            .range((tier, batch, EntityId(0))..=(tier, batch, EntityId(u128::MAX)))
            .map(|&(_, _, entity)| entity)
    }

    /// Every (hand-over, thing) in `tier`, in order.
    fn every_in_tier(
        &self,
        tier: HandOverTier,
    ) -> impl Iterator<Item = (TransferId, EntityId)> + '_ {
        let first = (tier, TransferId(0), EntityId(0));
        let last = (tier, TransferId(u128::MAX), EntityId(u128::MAX));
        self.0
            .range(first..=last)
            .map(|&(_, batch, entity)| (batch, entity))
    }
}

/// ★ THE MOVING THINGS (the book's first part, S1.8) WITH THEIR TWO INDEXES: by stay (a part of D8; ruling PH48; the step
/// 1 plan's §3.62 item 3) and by hand-over (D8's rest; slice 2's part 2g; §3.75 items 2 and 3). The moving copies by
/// entity, every tier. Each insert, each removal, each change of a tier ([`MovingThings::set_status`]) and each change of a
/// stay ([`MovingThings::restay`]) goes through this type, so each index holds exactly the entries of its copies.
///
/// ★ CORRECTS §3.62 item 3, which left the map's own reads open to every caller (`Deref`): the map is private. A caller
/// looks a copy up by its thing's id, finds the copies of a hand-over by the indexes, or makes the one pass over every copy
/// ([`MovingThings::walk`], [`MovingThings::walk_motions`]), which a text fence allows to the listed modules only.
#[derive(Debug, Default)]
pub struct MovingThings {
    things: BTreeMap<EntityId, Transient>,
    by_stay: StayIndex,
    by_hand_over: HandOverIndex,
    /// ★ THE PINS (ruling PH52; the step 1 plan's §3.83 item 5): each woken thing whose row's delete is not proven on
    /// the disk yet, with the number of the batch that holds the delete (`stub::rest_rows`). The containment makes no
    /// crossing request for a pinned copy, so a crash can bring back only a thing that did not leave.
    pinned: BTreeMap<EntityId, u64>,
    /// ★ THE LAST PASS (F8-15d, rule W): the universe tick up to which the realm's last pass moved the held copies
    /// ([`MovingThings::waits_for_ground`]).
    passed_at: UniverseTick,
    /// ★ THE RECORDS OF THE COPIES IN A HAND-OVER (F8-16a; the step 1 plan's §3.124 items 4 and 9): of a copy that waits
    /// for its promote, the record as it came; of a copy that left, the record as it left. A free copy has none.
    records: BTreeMap<EntityId, Handed>,
    /// ★ THE WINDOW OF EACH COPY THAT LEFT (F8-16a; the step 1 plan's §3.124 item 4; FOUND by a reader): since when it hands
    /// over, and where it stands past its window, as a player's copy ([`HandsOver`]). From its emit until its hand-over ends
    /// here ([`MovingThings::take_up_their_motions`]).
    windows: BTreeMap<EntityId, HandsOver>,
    /// ★ THE COPIES THAT A PROMOTE GAVE TO THIS SHARD SINCE THE REALM'S LAST PASS (F8-16b, rule 5; FOUND by a reader): the
    /// ticks before are the time of their hand-over, and they take them whatever pause lies in them
    /// ([`MovingThings::take_lands`]).
    lands: BTreeSet<EntityId>,
}

/// ★ ONE MOVING COPY'S MOTION, TO CHANGE IN PLACE (slice 2's part 2g; the step 1 plan's §3.75 item 3): its pose, and the
/// place and the tick at which the scan read it last; its tier and its stay to read only, so no pass changes either of them behind an
/// index.
///
/// **Example.** The law's pass moves each held shell of System 7 one step: it writes the shell's place and its velocity,
/// and it reads the tier to know whether the shell may come to rest.
#[derive(Debug)]
pub(crate) struct CopyMotion<'a> {
    pub(crate) pose: &'a mut StampedPose,
    pub(crate) prev_offset: &'a mut LatticePos,
    pub(crate) prev_at: &'a mut UniverseTick,
    pub(crate) status: TransientStatus,
    pub(crate) stay: TransferId,
    /// ★ Whether the copy is pinned (ruling PH52; [`MovingThings::pin`]): the containment does not read it at this
    /// tick.
    pub(crate) pinned: bool,
    /// ★ Of a copy that left, its window (F8-16a; [`MovingThings::leaves`]), to read only.
    pub(crate) hands_over: Option<HandsOver>,
}

/// A lookup by the thing's id, for a caller that knows the copy is here (a panic where it is not, as a map's own index).
impl std::ops::Index<&EntityId> for MovingThings {
    type Output = Transient;

    fn index(&self, entity: &EntityId) -> &Transient {
        &self.things[entity]
    }
}

impl MovingThings {
    /// The copy of `entity`, if one is here.
    #[must_use]
    pub fn get(&self, entity: &EntityId) -> Option<&Transient> {
        self.things.get(entity)
    }

    /// Whether a copy of `entity` is here.
    #[must_use]
    pub fn contains_key(&self, entity: &EntityId) -> bool {
        self.things.contains_key(entity)
    }

    /// How many copies are here, every tier.
    #[must_use]
    pub fn len(&self) -> usize {
        self.things.len()
    }

    /// Whether no copy is here.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.things.is_empty()
    }

    /// ★ THE ONE PASS OVER EVERY MOVING COPY, to read, in the order of the things. Never in a step of a hand-over (the
    /// no-walk fence).
    pub fn walk(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {
        self.things.iter()
    }

    /// ★ THE ONE PASS OVER EVERY MOVING COPY, to change its motion ([`CopyMotion`]), in the order of the things. Never in a
    /// step of a hand-over (the no-walk fence).
    pub(crate) fn walk_motions(&mut self) -> impl Iterator<Item = (EntityId, CopyMotion<'_>)> {
        let (pinned, windows) = (&self.pinned, &self.windows);
        self.things.iter_mut().map(move |(entity, copy)| {
            // (A free copy has none, and nothing is looked up for it.)
            let left = copy.status.hand_over();
            let hands_over = left.and_then(|_| windows.get(entity).copied());
            (
                *entity,
                CopyMotion {
                    pose: &mut copy.pose,
                    prev_offset: &mut copy.prev_offset,
                    prev_at: &mut copy.prev_at,
                    status: copy.status,
                    stay: copy.stay,
                    pinned: pinned.contains_key(entity),
                    hands_over,
                },
            )
        })
    }

    /// The copy `thing` of `entity` goes in, with its entries; a copy already here is replaced (its entries go) and
    /// returned.
    pub fn insert(&mut self, entity: EntityId, thing: Transient) -> Option<Transient> {
        let old = self.remove(&entity);
        self.things.insert(entity, thing);
        self.by_stay.add(entity, thing.stay);
        self.by_hand_over.add(entity, thing.status);
        old
    }

    /// ★ G-INDEX's INSTRUMENT (the step 1 plan's §3.75 item 5; unit tests only): `thing` goes into the map and into no
    /// index, so a step that walks the map acts on it and a step that reads the index does not.
    #[cfg(test)]
    pub(crate) fn plant_behind_the_index(&mut self, entity: EntityId, thing: Transient) {
        self.things.insert(entity, thing);
    }

    /// The copy of `entity` leaves, with its entries, its pin, its record, its window and its mark; `None` if no copy is here.
    pub fn remove(&mut self, entity: &EntityId) -> Option<Transient> {
        self.pinned.remove(entity);
        self.records.remove(entity);
        self.windows.remove(entity);
        self.lands.remove(entity);
        let old = self.things.remove(entity);
        if let Some(o) = &old {
            self.by_stay.remove(*entity, o.stay);
            self.by_hand_over.remove(*entity, o.status);
        }
        old
    }

    /// ★ The copy of `entity` takes the tier `status`, and its entry moves with it (slice 2's part 2g); a no-op where no
    /// copy is. ★ F8-16a: a copy that is free again keeps no record.
    pub(crate) fn set_status(&mut self, entity: EntityId, status: TransientStatus) {
        if let Some(t) = self.things.get_mut(&entity) {
            self.by_hand_over.remove(entity, t.status);
            t.status = status;
            self.by_hand_over.add(entity, status);
        }
        if !self.is_in_a_hand_over(&entity) {
            self.records.remove(&entity);
        }
    }

    /// Whether a copy of `entity` is here in a hand-over.
    fn is_in_a_hand_over(&self, entity: &EntityId) -> bool {
        let copy = self.things.get(entity);
        copy.is_some_and(|t| t.status.hand_over().is_some())
    }

    /// ★ The copy of `entity` keeps the record `record` until its hand-over ends (F8-16a): an arrival its record as it
    /// came, a copy that left its record as it left. For a copy that is in a hand-over.
    ///
    /// **Example.** A crate leaves the third planet, and System 7's shard starts again before the crate's promote. The
    /// planet's shard still keeps the crate's record, so the batch that it sends again carries the same place at the same
    /// tick.
    pub(crate) fn keep_record(&mut self, entity: EntityId, record: Handed) {
        self.records.insert(entity, record);
    }

    /// ★ THE COPY OF `entity` LEAVES IN ITS BATCH with the record `record` (F8-16a, items 4 and 9): the book keeps the record
    /// ([`MovingThings::keep_record`]), and from the record's tick on the copy takes one window of steps.
    pub(crate) fn leaves(&mut self, entity: EntityId, record: Handed) {
        self.keep_record(entity, record);
        let hands = HandsOver::leaves(None, &record.pose, None); // nobody steers it
        self.windows.insert(entity, hands);
    }

    /// ★ PAST ITS WINDOW A COPY THAT LEFT STANDS AT THE SEAM (F8-16a, item 4; FOUND by a reader): at the tick `now` each held
    /// one is where its window of `window` ticks ended, at rest in the frame of the realm at the seam ([`HandsOver::stand`]),
    /// as a player's copy is. The realm's pass calls it behind its steps. By the copies that left alone; no walk.
    ///
    /// **Example.** A crate floats out of the third planet, and the cable between the planet's computer and System 7's is cut
    /// for five seconds. After one window the crate stands beside the planet's edge, and there System 7 takes it over.
    /// Before, it floated on for all that time, so it went back 23 m in the moment of the take-over.
    pub(crate) fn stand_at_their_seams(
        &mut self,
        now: UniverseTick,
        window: u64,
        placements: &PlacementLedger,
    ) {
        for (entity, hands) in &mut self.windows {
            let copy = self.things.get_mut(entity);
            let is_past = now.0 > hands.last_step(window);
            if let Some(copy) = copy.filter(|copy| copy.status.is_held() & is_past) {
                (copy.pose, _) = hands.stand((copy.pose, DVec3::ZERO), placements, now);
            }
        }
    }

    /// ★ A HAND-OVER THAT ENDED HERE WITH ITS THING GIVES IT ITS OWN MOTION BACK (F8-16a, item 2; F8-10): each copy that left
    /// and is free again goes on from where it is, with the speed that it had when its window ended
    /// ([`HandsOver::own_motion`]). The realm's pass calls it before its steps. By the copies that left alone; no walk.
    ///
    /// **Example.** A crate floats out of a ship toward a star system that cannot place it. After five seconds the ship's
    /// computer hears that the crate stays. The crate stood beside the ship, and now it floats on from there.
    pub(crate) fn take_up_their_motions(&mut self, placements: &PlacementLedger) {
        let things = &mut self.things;
        self.windows.retain(|entity, hands| {
            let copy = things.get_mut(entity);
            let Some(copy) = copy.filter(|copy| copy.status.hand_over().is_none()) else {
                return true;
            };
            let own = hands.own_motion(&copy.pose, placements);
            copy.pose = own.map_or(copy.pose, |(pose, _)| pose);
            false
        });
    }

    /// ★ The copies that a promote gave to this shard since the last pass; the book forgets them.
    pub(crate) fn take_lands(&mut self) -> BTreeSet<EntityId> {
        std::mem::take(&mut self.lands)
    }

    /// ★ The copies `waits` took no step in this pass, because their ground is on its way: they still land.
    pub(crate) fn still_lands(&mut self, waits: BTreeSet<EntityId>) {
        self.lands = waits;
    }

    /// The record that the copy of `entity` keeps ([`MovingThings::keep_record`]).
    pub(crate) fn record(&self, entity: &EntityId) -> Option<Handed> {
        self.records.get(entity).copied()
    }

    /// The copy of `entity` takes the stay `stay`, and its pair moves with it (rules E-1 and R2); a no-op where no
    /// copy is.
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

    /// ★ Every thing whose copy is in `tier` of the hand-over `batch`, in order (the index; no walk): what a release, a
    /// retire, an abandon or a discard of `batch` acts on.
    pub(crate) fn in_tier(
        &self,
        tier: HandOverTier,
        batch: TransferId,
    ) -> impl Iterator<Item = EntityId> + '_ {
        self.by_hand_over.in_tier(tier, batch)
    }

    /// ★ Every (hand-over, thing) whose copy is in `tier`, in order (the index; no walk): what an emit ships and what the
    /// re-drive acknowledges.
    pub(crate) fn every_in_tier(
        &self,
        tier: HandOverTier,
    ) -> impl Iterator<Item = (TransferId, EntityId)> + '_ {
        self.by_hand_over.every_in_tier(tier)
    }

    /// ★ Every thing whose copy is in a hand-over, any tier (the index; no walk): what a realm's self-fence loses.
    pub(crate) fn in_hand_overs(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.by_hand_over.0.iter().map(|&(_, _, entity)| entity)
    }

    /// ★ THE PROMOTE OF ONE COPY (D10; ruling PH48; the step 1 plan's §3.62 items 2.1, 2.3 and 2.4): each `Arriving` copy
    /// of the hand-over `stay` whose adopt id is `adopt` becomes held, anchored at `fence` (its stay does not change), and
    /// its entry in the index by hand-over goes. The other copies of that stay are read only. By the index; no walk.
    ///
    /// ★ THE RECORD OF A PROMOTED COPY GOES (F8-16a; the step 1 plan's §3.124 item 4): `placed_again` reads it with the
    /// tick that the copy speaks at, and where it gives a pose, that is the copy's pose from now on. ★ The realm's next pass
    /// knows that the copy just landed ([`MovingThings::take_lands`]).
    pub(crate) fn promote_copies(
        &mut self,
        stay: TransferId,
        adopt: u64,
        fence: Fence,
        placed_again: &mut dyn FnMut(&Handed, UniverseTick) -> Option<StampedPose>,
    ) -> StayCopies {
        let Self {
            things,
            by_stay,
            by_hand_over,
            records,
            lands,
            ..
        } = self;
        by_stay
            .with_stay(stay)
            .fold(StayCopies::default(), |found, entity| {
                things.get_mut(&entity).map_or(found, |copy| {
                    let before = copy.status;
                    let found = found.read(copy, stay, adopt, fence);
                    by_hand_over.remove(entity, before);
                    by_hand_over.add(entity, copy.status);
                    let is_free = copy.status.hand_over().is_none();
                    let came = is_free.then(|| records.remove(&entity)).flatten();
                    if let Some(came) = came {
                        lands.insert(entity);
                        if let Some(pose) = placed_again(&came, copy.pose.universe_tick) {
                            copy.pose = pose;
                        }
                    }
                    found
                })
            })
    }

    /// ★ THE DISCARD OF ONE COPY (D10; ruling PH48; the step 1 plan's §3.62 item 9): each `Arriving` copy of the
    /// hand-over `stay` whose adopt id is `adopt` leaves, with its entries. How many left. By the index; no walk.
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

    /// Every copy leaves, with every entry, every pin, every record, every window and every mark (the self-fence).
    pub(crate) fn clear(&mut self) {
        self.things.clear();
        self.by_stay.0.clear();
        self.by_hand_over.0.clear();
        self.pinned.clear();
        self.records.clear();
        self.windows.clear();
        self.lands.clear();
    }

    /// ★ THE PIN (ruling PH52; the step 1 plan's §3.83 item 5): the woken copy of `entity` waits for the proof of the
    /// batch `batch`, which holds its row's delete. Example: a crate on the home planet wakes at tick 5 000; the batch
    /// of tick 5 000 deletes its row, and the crate asks for no crossing until a later commit proves that batch.
    pub(crate) fn pin(&mut self, entity: EntityId, batch: u64) {
        self.pinned.insert(entity, batch);
    }

    /// ★ The pin of `entity` ends when the batch `batch` is proven, if it is that batch's pin (a later wake's pin
    /// stays).
    pub(crate) fn unpin(&mut self, entity: EntityId, batch: u64) {
        if self.pinned.get(&entity) == Some(&batch) {
            self.pinned.remove(&entity);
        }
    }

    /// Whether the copy of `entity` is pinned.
    #[must_use]
    pub fn is_pinned(&self, entity: &EntityId) -> bool {
        self.pinned.contains_key(entity)
    }

    /// ★ The realm's pass over the held copies moved them up to the universe tick `now` (F8-15d, rule W).
    pub(crate) fn passed(&mut self, now: UniverseTick) {
        self.passed_at = now;
    }

    /// ★ WHETHER THE COPY OF `entity` WAITS FOR ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122): it is held here,
    /// and its record speaks at a tick before the realm's last pass, which brings every held copy to its own tick but
    /// the ones whose ground is on its way. Such a copy leaves in no batch until it has its steps.
    ///
    /// **Example.** A crate falls out of the home planet's realm beside a tile that was let go. The pass of tick 100
    /// leaves its record at tick 99, so no batch takes it at tick 100; at tick 102 it has its steps, and it leaves with
    /// its place of tick 102.
    pub(crate) fn waits_for_ground(&self, entity: &EntityId) -> bool {
        self.things
            .get(entity)
            .is_some_and(|copy| copy.status.is_held() & (copy.pose.universe_tick < self.passed_at))
    }

    /// How many copies are pinned.
    #[must_use]
    pub fn pins(&self) -> usize {
        self.pinned.len()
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

/// ★ THE LOOSE THINGS AT REST (S1.8; the step 1 plan's §3.45 items 5–8): each thing's record as it
/// rested (held and settled, its velocity nought) and the patches of ground under it — the lookup a
/// changed patch wakes it by. The realm does NOT keep the ground under a thing at rest (item 8): the
/// patches are only the wake's lookup.
///
/// ★ EACH PATCH WITH ITS GROUND'S WORD (F8-15d; the step 1 plan's §3.122): the word of the ground that the thing came
/// to rest on. A ground that comes back with that word wakes nothing; another word, a finer ground that comes or a tile
/// that was made again, wakes the thing.
///
/// **Example.** A rock rests on the home planet's plain over patch 1. No pass visits it. When the
/// tile of patch 1 is made again, the change wakes it: it leaves this part and the law steps it again.
///
/// ★ THE INDEX BY STAY (a part of D8; ruling PH48; the step 1 plan's §3.62 item 3): the pairs (stay, thing) of the
/// things at rest, kept at each rest, removal and change of a stay, so a promote finds a resting copy by its stay
/// with no pass over the things at rest (S1.8 refused that pass). A thing at rest is in no hand-over, so this part needs no
/// index by hand-over.
///
/// ★ THE AWAKE AND THE DORMANT (ruling PH52; the step 1 plan's §3.83 items 2 and 3): a thing at rest is AWAKE from its
/// rest until its dwell ends and its row is proven on the disk, then DORMANT (`stub::rest_rows`). Only an awake thing
/// is an observer of the fold ([`StillThings::walk_awake`]) and keeps its realm occupied
/// ([`StillThings::any_awake`]); a changed patch wakes either. Each change of this part goes into a small log
/// ([`RowChange`]), which `stub::rest_rows` drains once a tick into the realm's own store; the self-fence empties the
/// log and starts the book's next life.
#[derive(Debug, Default)]
pub struct StillThings {
    things: BTreeMap<EntityId, Transient>,
    on_patch: BTreeMap<u64, BTreeSet<EntityId>>,
    patches_of: BTreeMap<EntityId, Vec<Patch>>,
    by_stay: StayIndex,
    /// ★ The awake things (PH52, item 2): a subset of `things`.
    awake: BTreeSet<EntityId>,
    /// ★ The changes since the last drain, one net change a thing (PH52, item 3).
    changes: BTreeMap<EntityId, RowChange>,
    /// ★ The book's life (PH52, items 3 and 6): one more at each self-fence.
    life: u64,
    /// ★ Whether the realm's own file was read in this life (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4).
    is_read: bool,
}

/// ★ ONE CHANGE OF THE BOOK'S SECOND PART FOR ITS ROW (ruling PH52; the step 1 plan's §3.83 item 3), the net change of
/// one thing since the last drain: a rest writes the row and starts the dwell, a change of stay writes the row, and a
/// departure deletes it.
///
/// **Example.** A crate rests at tick 1 000 ([`RowChange::Rested`]); its own stay's grant comes at the same tick, and
/// the change stays `Rested`, with the new stay in its row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowChange {
    /// The thing came to rest (or rested again).
    Rested,
    /// The thing at rest took another stay.
    Restayed,
    /// The thing left this part (a wake).
    Left,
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
    /// own grant moves its stay; rule R2: so does the question of its own stay's hand-over); a no-op where it does not
    /// rest. The patches under it do not change.
    pub(crate) fn restay(&mut self, entity: EntityId, stay: TransferId) {
        if let Some(t) = self.things.get_mut(&entity) {
            self.by_stay.remove(entity, t.stay);
            t.stay = stay;
            self.by_stay.add(entity, stay);
            self.note(entity, RowChange::Restayed);
        }
    }

    /// Every thing at rest whose copy holds `stay` (the index; no walk).
    pub fn with_stay(&self, stay: TransferId) -> impl Iterator<Item = EntityId> + '_ {
        self.by_stay.with_stay(stay)
    }

    /// ★ THE ONE PASS OVER EVERY THING AT REST, to read, in order. Never in a step of a hand-over (the no-walk fence).
    /// ★ ITS OWN NAME (F5; ruling PH51; the step 1 plan's §3.81 item 6): a fence lists the modules that may make it,
    /// and the containment's scan is not one of them.
    pub fn walk_at_rest(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {
        self.things.iter()
    }

    /// ★ THE PASS OVER THE AWAKE THINGS (ruling PH52; the step 1 plan's §3.83 items 2 and 10), to read, in order: the
    /// fold's observers at rest. A fence lists the fold as the one module that may make it.
    pub fn walk_awake(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {
        self.awake
            .iter()
            .filter_map(|e| self.things.get_key_value(e))
    }

    /// ★ Whether any thing at rest is awake (PH52, item 2): a realm whose things at rest are all dormant is not
    /// occupied by them.
    #[must_use]
    pub fn any_awake(&self) -> bool {
        !self.awake.is_empty()
    }

    /// ★ Whether `entity` rests here awake (PH52, item 2).
    #[must_use]
    pub fn is_awake(&self, entity: &EntityId) -> bool {
        self.awake.contains(entity)
    }

    /// ★ How many things at rest are awake (PH52, item 2).
    #[must_use]
    pub fn awake_count(&self) -> usize {
        self.awake.len()
    }

    /// ★ THE THING GOES DORMANT (ruling PH52; the step 1 plan's §3.83 items 2 and 4): it stays here, and it stops
    /// looking. Whether it was awake.
    pub(crate) fn sleep(&mut self, entity: EntityId) -> bool {
        self.awake.remove(&entity)
    }

    /// ★ The record and the patches of the thing at rest, for its row (PH52, item 3).
    #[must_use]
    pub fn row_of(&self, entity: &EntityId) -> Option<(&Transient, &[Patch])> {
        self.things
            .get(entity)
            .zip(self.patches_of.get(entity).map(Vec::as_slice))
    }

    /// ★ The changes since the last drain leave the log, one net change a thing in order (PH52, item 3).
    pub(crate) fn take_changes(&mut self) -> BTreeMap<EntityId, RowChange> {
        std::mem::take(&mut self.changes)
    }

    /// ★ The book's life (PH52, items 3 and 6): one more at each self-fence.
    #[must_use]
    pub fn life(&self) -> u64 {
        self.life
    }

    /// ★ Whether the realm's own file was read in this life (F8-16c; rule C-4). Before that this computer does not know which things
    /// lie in its realm.
    #[must_use]
    pub fn is_read(&self) -> bool {
        self.is_read
    }

    /// ★ The realm's own file is read now ([`restore_things_at_rest`](crate::stub::rest_rows::restore_things_at_rest)).
    pub(crate) fn reads_its_file(&mut self) {
        self.is_read = true;
    }

    /// ★ THE BOOT'S PLANT (ruling PH52; the step 1 plan's §3.83 item 6): a thing read back from the realm's own store
    /// joins this part awake, and no change is logged (its row is in the store); the rows' module ends its dwell
    /// (★ CORRECTED by the build, §3.84: no thing is planted dormant). Whether it was planted: a thing that rests here
    /// already is not.
    pub(crate) fn plant(
        &mut self,
        entity: EntityId,
        thing: Transient,
        patches: Vec<Patch>,
    ) -> bool {
        if self.things.contains_key(&entity) {
            return false;
        }
        self.insert(entity, thing, patches);
        self.awake.insert(entity);
        true
    }

    /// The net change of `entity` since the last drain (PH52, item 3): a change of stay after a rest stays a rest.
    fn note(&mut self, entity: EntityId, change: RowChange) {
        let net = match (self.changes.get(&entity), change) {
            (Some(RowChange::Rested), RowChange::Restayed) => RowChange::Rested,
            (_, change) => change,
        };
        self.changes.insert(entity, net);
    }

    /// The thing joins this part's maps and indexes (no state, no log).
    fn insert(&mut self, entity: EntityId, thing: Transient, patches: Vec<Patch>) {
        for p in &patches {
            self.on_patch.entry(p.id).or_default().insert(entity);
        }
        self.patches_of.insert(entity, patches);
        self.by_stay.add(entity, thing.stay);
        self.things.insert(entity, thing);
    }

    /// The patches under a thing at rest (the wake's lookup), each with the word of the ground that it came to rest on,
    /// if it rests here.
    #[must_use]
    pub fn patches_of(&self, entity: &EntityId) -> Option<&[Patch]> {
        self.patches_of.get(entity).map(Vec::as_slice)
    }

    /// The thing comes to rest over `patches`: it joins this part (a thing already here is replaced), awake, and its
    /// rest is logged (PH52).
    pub(crate) fn rest(&mut self, entity: EntityId, thing: Transient, patches: Vec<Patch>) {
        self.remove(&entity);
        self.insert(entity, thing, patches);
        self.awake.insert(entity);
        self.note(entity, RowChange::Rested);
    }

    /// The thing leaves this part (a wake, an adoption of the same id, a removal); `None` if it did not rest here.
    pub(crate) fn remove(&mut self, entity: &EntityId) -> Option<Transient> {
        for p in self.patches_of.remove(entity).unwrap_or_default() {
            let emptied = self.on_patch.get_mut(&p.id).is_some_and(|set| {
                set.remove(entity);
                set.is_empty()
            });
            if emptied {
                self.on_patch.remove(&p.id);
            }
        }
        let thing = self.things.remove(entity);
        if let Some(t) = &thing {
            self.by_stay.remove(*entity, t.stay);
            // ★ PH52: it leaves awake or dormant, and its departure is logged.
            self.awake.remove(entity);
            self.note(*entity, RowChange::Left);
        }
        thing
    }

    /// ★ THE WAKE (item 6): every thing over any patch of `changed` leaves this part, each once, in order; but one that
    /// came to rest on that very ground rests on (F8-15d: the ground only came back into the memory). ★ And a record that the realm took
    /// back wakes nothing (F8-17a, rule (i)): the ground there is another one only when it is made again.
    pub(crate) fn wake_over(&mut self, changed: &[Patch]) -> Vec<(EntityId, Transient)> {
        let mut over = BTreeSet::new();
        for patch in changed.iter().filter(|patch| patch.word != Patch::UNKNOWN) {
            let there = self.on_patch.get(&patch.id).into_iter().flatten();
            let knows = |e: &&EntityId| self.patches_of.get(*e).is_some_and(|p| p.contains(patch));
            over.extend(there.filter(|e| !knows(e)).copied());
        }
        over.into_iter()
            .filter_map(|e| self.remove(&e).map(|t| (e, t)))
            .collect()
    }

    /// Every thing leaves this part (the self-fence). ★ PH52: the log is emptied and nothing is written (the realm's
    /// next holder reads the rows), and the book's next life starts.
    pub(crate) fn clear(&mut self) {
        self.things.clear();
        self.on_patch.clear();
        self.patches_of.clear();
        self.by_stay.0.clear();
        self.awake.clear();
        self.changes.clear();
        self.life += 1;
        self.is_read = false;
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
pub(crate) struct EmptyBatch {
    pub(crate) dest: NodeId,
    pub(crate) to_realm: RealmId,
    pub(crate) dst_realm_fence: Fence,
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
    pub(crate) fn wait(&mut self, grant: &TransientCrossingGrant) {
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
    pub(crate) fn take_waiting(&mut self) -> BTreeMap<TransferId, EmptyBatch> {
        std::mem::take(&mut self.waiting)
    }

    /// A batch applied for the first time with no adopted item, under the adopt id `adopt`: acknowledged at each
    /// tick until its end.
    pub(crate) fn keep(&mut self, batch: TransferId, adopt: u64) {
        self.kept.insert(batch, adopt);
    }

    /// The adopt id of the kept batch `batch`, if this shard keeps it.
    #[must_use]
    pub fn kept_id(&self, batch: TransferId) -> Option<u64> {
        self.kept.get(&batch).copied()
    }

    /// Every kept batch with its adopt id, in order (what the re-drive acknowledges with the waiting copies).
    pub(crate) fn every_kept(&self) -> impl Iterator<Item = (TransferId, u64)> + '_ {
        self.kept.iter().map(|(batch, adopt)| (*batch, *adopt))
    }

    /// The batch's end by the old discard, which names no id (a batch not kept is a no-op).
    pub(crate) fn end(&mut self, batch: TransferId) {
        self.kept.remove(&batch);
    }

    /// ★ D10 (ruling PH48; the step 1 plan's §3.62 items 2.2 and 9): the end of the kept batch (`batch`, `adopt`) by its
    /// promote or by the discard of that copy. Whether it ended: a batch kept with another id, or not kept, stays as it
    /// is.
    pub(crate) fn end_copy(&mut self, batch: TransferId, adopt: u64) -> bool {
        let ends = self.kept_id(batch) == Some(adopt);
        if ends {
            self.kept.remove(&batch);
        }
        ends
    }

    /// Every id leaves (the self-fence).
    pub(crate) fn clear(&mut self) {
        self.waiting.clear();
        self.kept.clear();
    }
}

/// ★ THE ADOPT IDS OF ONE LIFE (D10; ruling PH48; the step 1 plan's §3.60 item 2.1): an adopt id is the life's draw
/// ([`LifeDraw`]) plus the count of this life's new ids (wrapping), and never 0 (0 is the query's id: it names no copy,
/// §3.62 item 4).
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
    pub fn new(life: LifeDraw) -> Self {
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
