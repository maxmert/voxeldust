//! THE TRANSIENT LANE: debris and projectiles, crossing in BATCHES.
//!
//! Owns: the steps of a loose thing's hand-over — the grant, the emit, the adopt, the re-drive of the
//! acknowledgements, and the four-phase batch hand-off (release → adopt → promote → complete) with its
//! dead-source and dead-destination closures.
//!
//! Does NOT own the book that these steps change: the copies, their tiers and their indexes are
//! `stub::loose_book`. ★ NO STEP HERE WALKS THE BOOK (slice 2's part 2g: D8's rest and D-PHYS-1 (ppp); the
//! step 1 plan's §3.75): each one finds the copies of its hand-over by an index, so its cost follows the
//! things that cross, never the things that the shard holds. A text fence refuses a walk in this module
//! (`crate_isolation.rs`).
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
    AppliedSteps, Dots, EmptyBatch, HandOverTier, Handed, OwnedTransients, Placements,
    RealmAuthority, RealmRegions, RequestInFlight, StepOutcome, StubConfig, StubStats, Transient,
    TransientStatus, UnplaceableArrival, flush_pose_for_dest, place_arriving_pose, placed_again,
};
use crate::io::{Durability, MsgClass};
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::entity_kind::{DurabilityClass, EntityKind, continuity_of};
use vd_core::glam::DVec3;
use vd_core::kinematics::{self};
use vd_core::placement::PlacementLedger;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{EntityId, Fence, TransferId, UniverseTick};
use vd_wire::intershard::{
    CopyOutcome, CrossingAborted, InterShardFlow, TRANSFER_SCHEMA_VERSION, TRANSIENT_ABANDON_STEP,
    TRANSIENT_BATCH_STEP, TRANSIENT_COMPLETE_STEP, TRANSIENT_DISCARD_STEP, TRANSIENT_DROP_STEP,
    TRANSIENT_RELEASE_STEP, TransferAck, TransferEnvelope, TransferStepRejectReason, TransientCopy,
    TransientCrossingGrant, TransientHandoff, TransientItem, TransientReSolicit, TransitionPayload,
    transient_batch_id,
};
use vd_wire::seams::directory::DirectoryKey;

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
    match moving.get(&entity).copied() {
        Some(t) if matches!(t.status, TransientStatus::Held { outbound: None }) => {
            if grant.batch == own_id(t.stay) {
                // ★ Part 2g: the book moves the copy's tier and its entry in the index by hand-over.
                moving.set_status(
                    entity,
                    TransientStatus::Crossing {
                        dest: grant.dest,
                        to_realm: grant.to_realm,
                        dst_realm_fence: grant.dst_realm_fence,
                        batch: grant.batch,
                        to_parent: grant.to_parent,
                    },
                );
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
        // ★ A WALKER THAT WAITS FOR ITS GROUND KEEPS ITS STAMP TOO (F8-15d, rule W): its place speaks at that tick, so
        // the frame, a flush and its own next steps read a true record, and it takes the ticks that it missed.
        if in_flight.0.contains_key(&dot.entity) | dot.waits_for_ground() {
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
///
/// ★ IT READS ONLY THE COPIES THAT WAIT TO LEAVE (slice 2's part 2g; the step 1 plan's §3.75 item 2): the index by
/// hand-over, in the order of the hand-overs and of the things in each, so each batch's items and the batches' order are
/// the ones that the older pass over every moving copy gave. With nothing that waits it reads nothing. Example: 10 000
/// shells fly in System 7 and one waits to leave: the emit reads that one.
///
/// ★ A COPY THAT WAITS FOR ITS GROUND LEAVES WHEN IT HAS ITS STEPS (F8-15d, rule W; the step 1 plan's §3.122): its
/// record speaks at an older tick, so it stays in its tier for the next tick's emit, counted (`hand_overs_waited`).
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
    let OwnedTransients(moving, _, empty, _) = &mut *owned;
    // ★ E-2: the batches with no item that resting things' own grants queued ship with the rest.
    let mut batches: BTreeMap<TransferId, BatchOut> = empty
        .take_waiting()
        .into_iter()
        .map(|(batch, to)| (batch, BatchOut::with_no_item(to)))
        .collect();
    // ★ Part 2g: the copies that wait to leave, by the index (each one read whole before the book changes).
    let leaving: Vec<Leaving> = moving
        .every_in_tier(HandOverTier::Crossing)
        .filter_map(|(_, entity)| moving.get(&entity).and_then(|copy| leaving(entity, copy)))
        .collect();
    for item in leaving {
        if moving.waits_for_ground(&item.entity) {
            stats.hand_overs_waited += 1;
            continue;
        }
        // ★ E-1: the batch ships whether its thing does or not.
        let group = batches
            .entry(item.batch)
            .or_insert(BatchOut::with_no_item(item.to));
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
            item.pose,
            item.to.to_realm,
            &config,
            &regions,
            &placements.0,
            clock.universe_tick,
            &mut stats,
        ) else {
            // Counted + logged inside the helper. KEEP IT: the item goes back to plain `Held`, so
            // this shard is still its authority and it is still somewhere real. Shipping it anyway
            // would hand a peer a position nobody computed; dropping it while marking it sent would
            // strand it in a batch that never existed.
            //
            // ★ E-1: its batch still ships, with no item, so the saga that waits for it ends; and the thing
            // takes the batch's id as its stay, so its next crossing has its own id (the id is spent).
            moving.set_status(item.entity, TransientStatus::Held { outbound: None });
            moving.restay(item.entity, item.batch);
            continue;
        };
        group.items.push(TransientItem {
            entity: item.entity,
            pose,
            state: Vec::new(),
        });
        moving.set_status(
            item.entity,
            TransientStatus::Held {
                outbound: Some(item.batch),
            },
        );
        // ★ F8-16a: the record as it leaves, for a batch that is asked for again, and the window of the copy that stays.
        moving.leaves(item.entity, as_shipped(pose, item.to.to_realm));
    }
    for (batch, g) in batches {
        stats.transient_batches_with_no_thing += u64::from(g.items.is_empty());
        ship_batch(batch, g, src_realm_fence, &config, &clock, &mut outbox);
        stats.transients_emitted += 1;
    }
}

/// ★ The record of a loose thing, `pose`, that goes to the realm `to` (F8-16a). A loose thing states no spin.
fn as_shipped(pose: StampedPose, to: RealmId) -> Handed {
    Handed {
        pose,
        spin: DVec3::ZERO,
        to,
    }
}

/// One copy that waits to leave, as the emit reads it: the thing, its pose, its batch, and where the batch goes.
pub(crate) struct Leaving {
    pub(crate) entity: EntityId,
    pub(crate) pose: StampedPose,
    pub(crate) batch: TransferId,
    pub(crate) to: EmptyBatch,
}

/// What the emit reads of the copy of `entity`, or `None` for a copy that does not wait to leave (the index gives no such
/// copy). Monomorphic (HR5).
pub(crate) fn leaving(entity: EntityId, copy: &Transient) -> Option<Leaving> {
    match copy.status {
        TransientStatus::Crossing {
            dest,
            to_realm,
            dst_realm_fence,
            batch,
            ..
        } => Some(Leaving {
            entity,
            pose: copy.pose,
            batch,
            to: EmptyBatch {
                dest,
                to_realm,
                dst_realm_fence,
            },
        }),
        TransientStatus::Held { .. }
        | TransientStatus::Departing { .. }
        | TransientStatus::Arriving { .. } => None,
    }
}

/// One batch on its way out: its destination's node, realm and realm fence, and its items. The emit's and the
/// re-solicit's one form (HR3).
struct BatchOut {
    to: EmptyBatch,
    items: Vec<TransientItem>,
}

impl BatchOut {
    /// The batch that goes to `to`, with no item yet.
    fn with_no_item(to: EmptyBatch) -> Self {
        Self {
            to,
            items: Vec::new(),
        }
    }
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
        fence: out.to.dst_realm_fence,
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: config.realm,
            to_realm: out.to.to_realm,
            src_realm_fence,
            dst_realm_fence: out.to.dst_realm_fence,
            source_tick: clock.local_tick,
            items: out.items,
        },
    };
    outbox.push_flow_durable(
        out.to.dest,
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
/// ★ THE STATE FIRST, THEN THE ROW: ONE BATCH, ONE ID AT ONE SHARD (D3, D10 and E-3; rulings PH46, PH48 and PH49; the step
/// 1 plan's §3.68 item 3, which ★ REPLACES the rules of §3.62 item 8, §3.63 and §3.64 in one form): the rows have a life
/// ([`AppliedSteps`]), so the answer for a batch reads what this shard holds of it, and gives the same result with its
/// row and without it:
/// 1. A copy of the batch waits here as `Arriving` (found by the index by stay; no walk), or the batch is kept here: its
///    id is acknowledged again ([`TransferAck::CopyAdopted`]). Nothing lands, and nothing new is kept. A second id
///    would cost the thing: the saga takes the newest id, so it would promote a kept batch that holds nothing, and the
///    waiting copy, the thing's only one, would get its discard.
/// 2. The batch's first application (no row), with nothing of it waiting here: each item lands where D1 lets it
///    ([`item_may_land`]), and the landed copies share one new id of this life ([`AdoptIds`]).
/// 3. Nothing landed and nothing waits: the batch is KEPT in the book's third part under a new id where [`is_kept`] says
///    so (rule E-3), and [`redrive_pending_adoptions`] acknowledges it at each tick until its promote, its discard or
///    the realm's self-fence, as it does a batch whose things wait. So a lost acknowledgement never strands its saga.
/// 4. Otherwise nothing is acknowledged. ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): where this shard holds
///    a thing of the batch's stay, the hand-over ended here, and this shard says so with the promote's proof ("promoted"),
///    so a hand-over that a late request started a second time ends, and its source's copy goes. (It said nothing, and
///    such a hand-over waited for ever.) Else the row says "applied" and the copy was lost (the self-fence): nothing is
///    sent, the row leaves W ticks after the adopt, and the next delivery lands the thing.
///
/// Example: System 8's shard adopts a crate in hand-over B after System 7's first re-ship, and then System 7's shard
/// restarts. System 7's second re-solicit finds no crate, so B comes to System 8 again with no item. System 8 sends the
/// id of the crate's waiting copy again and keeps nothing, with B's row and without it, so the saga promotes the crate.
///
/// ★ LIMIT 11.1, A THING THAT COMES BACK MEETS A LATE COPY (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65
/// item 3): a batch with no row here, of which nothing waits here, whose item meets a copy of its thing that waits here
/// as `Arriving` in another batch waits whole: it is not applied (no row, no copy, no acknowledgement), and its items are
/// counted (`transient_items_waited`). Of the two hand-overs one is late, because a source starts a hand-over only for a
/// thing that it holds. Where the waiting copy is the late one, its acknowledgement brings its discard, and the source
/// ships this batch again at its saga's next timeout (D5's re-solicit). Where this batch is the late one, it has no saga,
/// so nothing sends it again. Before part 2d, D1 refused such an item and E-3 kept the batch with no item; the saga then
/// promoted the empty batch and retired the source's copy, so the thing was lost with no count. Example: a late copy
/// of a crate's old batch waits in the galaxy as (B1, a1), and the crate comes back from System 7 in B2. The galaxy
/// does not apply B2; the orchestrator discards (B1, a1); at B2's next timeout System 7 ships B2 again, and the galaxy
/// adopts it.
///
/// ★ F8-10, A BATCH THAT THIS SHARD CANNOT PLACE IS REFUSED WHOLE (ruling PH79; the step 1 plan's §3.109 part (a);
/// D-PHYS-1 (hhhhhhh)): each item is converted BEFORE the row. Where the batch has no row here, carries at least one
/// item, this shard holds nothing of it (no waiting copy, no kept batch, no thing of its stay) and cannot place any of
/// its items, this shard writes no row, keeps nothing, and refuses the batch to the orchestrator
/// ([`TransferAck::Rejected`] at [`TRANSIENT_BATCH_STEP`]), which tells the source to keep its things. A redelivery is
/// checked again in the same way. Before F8-10 such a batch was kept with no item (rule E-3), its acknowledgement let
/// the source release the thing, and no shard held the thing. A batch with no item and a batch whose item D1 refuses
/// keep rules 1 to 4. Example: a crate floats out of a hull just after the hull flew from System 7 into the galaxy, and
/// the hull's realm still names System 7 as its parent. System 7 holds no row of the hull, so it refuses the batch, and
/// the crate floats on in the hull's realm until the realm hears the galaxy.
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
    // ★ THE STATE FIRST: the id that this batch has here already, of a copy that waits or of the batch kept.
    let waiting = owned
        .with_stay(transfer)
        .find_map(|entity| arriving_id(owned, entity, transfer))
        .or(owned.2.kept_id(transfer));
    let here_already = waiting.is_some() | applied.is_applied(transfer, TRANSIENT_BATCH_STEP);
    // ★ LIMIT 11.1: such a batch whose item meets another batch's `Arriving` copy waits whole (one lookup an item).
    let waited: u64 = items
        .iter()
        .map(|item| u64::from(waits_in_another_batch(owned, item.entity, transfer)))
        .sum();
    if (waited > 0) & !here_already {
        stats.transient_items_waited += waited;
        return;
    }
    stats.transients_adopt_redelivered += u64::from(here_already);
    let no_item = items.is_empty();
    let holds = owned.with_stay(transfer).next().is_some();
    // The items land at the first application only, and only where nothing of the batch waits here. ★ F8-10: each one
    // is converted before the row, so a batch that this shard cannot place at all writes no row.
    let landing = if here_already { Vec::new() } else { items };
    let placed: Vec<Placed> = landing
        .into_iter()
        .map(|item| {
            // SANITIZE network input at the decode-ingress chokepoint (D-7b): a corrupt /
            // diverged sender could carry NaN/Inf, which would poison the ballistic
            // re-advance + the render — never trust the wire pose.
            // THE RECEIVER'S CONVERSION — an UPWARD hand-off arrives in the child's frame and
            // only THIS realm can add where it put that child (SL1); a pose already in this
            // realm's frame passes verbatim; anything else is the refusal arm below.
            let pose = item.pose.sanitized();
            let placed = place_arriving_pose(pose, to_realm, config, regions, placements, stats);
            (item, placed)
        })
        .collect();
    if refuses_whole(here_already | holds, &placed) {
        refuse_batch(transfer, placed.len(), config, stats, outbox);
        return;
    }
    let first = applied.journal_step(transfer, TRANSIENT_BATCH_STEP) == StepOutcome::FirstApply;
    // ★ D10: the batch's one id at this shard.
    let mut adopt: Option<u64> = waiting;
    for (item, placed) in placed {
        let pose = match placed {
            Ok(placed) => placed,
            Err(err) => {
                stats.transient_arrivals_unplaceable += 1;
                tracing::error!(
                    %err,
                    transfer = ?transfer,
                    entity = %item.entity,
                    arriving = ?item.pose.frame,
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
                // Seed to the adopted pose: the line of the first evaluation begins at the record's place and tick.
                prev_offset: pose.pos,
                prev_at: pose.universe_tick,
                // ★ (jjj)'s cure: this batch began the thing's stay here (PH46).
                stay: transfer,
            },
        );
        // ★ F8-16a: the record as it came, until the promote.
        let came = as_shipped(item.pose.sanitized(), to_realm);
        owned.0.keep_record(item.entity, came);
        stats.transients_adopted += 1;
    }
    // ★ E-3 AND E-3 AGAIN: no thing waits as `Arriving` to bring this batch's acknowledgement again, so the kept id does.
    if adopt.is_none() & is_kept(first, no_item, holds) {
        let id = owned.3.mint();
        owned.2.keep(transfer, id);
        stats.transient_batches_kept += 1;
        adopt = Some(id);
    }
    // ★ F8-16c (rule B-9): the thing is here by this very hand-over, so its destination proves it.
    let proven = adopt.is_none() & holds;
    stats.transient_batches_proven += u64::from(proven);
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
    } else if proven {
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::TransferAck(TransferAck::PromoteProof {
                transfer_id: transfer,
                step_id: TRANSIENT_DROP_STEP,
                adopt: 0,
                outcome: CopyOutcome::Promoted,
            }),
        );
    }
}

/// ★ E-3 AND E-3 AGAIN: whether a batch from which nothing landed, and of which nothing waits here, is kept with a new id.
/// Monomorphic (HR5).
/// - At its first application (`first`): where it has no item, or where this shard holds no thing of its stay (`holds`:
///   each item was refused, a counted loss or a thing that another stay holds here). A batch with no item is kept
///   although the thing is here, because the source and the destination can be one shard (rules E-1 and E-2 give the
///   thing this batch's id there).
/// - At a redelivery: where it has no item and this shard holds no thing of its stay (its kept id ended here, and a saga
///   that lost its own id asks again).
///
/// Example: a crate came to rest in System 7 between its request and its grant, so hand-over B moves no thing. The
/// galaxy keeps B, and the promote ends it; the orchestrator dies before the proof comes. At its next boot it asks the
/// galaxy with the query, finds no copy, and re-solicits System 7, which ships B with no item again. The galaxy keeps B
/// again with a new id, and the saga promotes that id and ends.
fn is_kept(first: bool, no_item: bool, holds: bool) -> bool {
    (first & (no_item | !holds)) | (no_item & !holds)
}

/// ★ F8-10: an item of a batch, with the receiver's conversion of its pose.
type Placed = (TransientItem, Result<StampedPose, UnplaceableArrival>);

/// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (a)): whether a batch is refused whole: it carries at least one
/// item, this shard holds nothing of it (`held`: a waiting copy, the kept batch, its row or a thing of its stay), and
/// it cannot place any of its items. Monomorphic (HR5). Example: the one crate of a batch stands in the frame of a hull
/// whose row this shard does not hold, and nothing of the batch is here: refused.
fn refuses_whole(held: bool, placed: &[Placed]) -> bool {
    let any_placed = placed.iter().any(|(_, placed)| placed.is_ok());
    !held & !placed.is_empty() & !any_placed
}

/// ★ F8-10 (§3.109 part (a)): the refusal of a batch that this shard cannot place: counted, logged and sent to the
/// orchestrator, which tells the source to keep its things. No row, no keep.
fn refuse_batch(
    transfer: TransferId,
    items: usize,
    config: &StubConfig,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    stats.transient_batches_refused += 1;
    tracing::warn!(
        transfer = ?transfer,
        items,
        own = ?config.realm,
        "REFUSED A BATCH THAT THIS SHARD CANNOT PLACE: no row, nothing kept; its source keeps its things (F8-10)",
    );
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::Rejected {
            transfer_id: transfer,
            step_id: TRANSIENT_BATCH_STEP,
            reason: TransferStepRejectReason::SpatialPrecondition,
        }),
    );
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

/// ★ LIMIT 11.1 (slice 2's part 2d): whether the copy of `entity` here waits as `Arriving` in a batch other than
/// `transfer` (a lookup by key; no walk). Example: the crate's late copy waits in the galaxy as (B1, a1), and B2 brings
/// the crate: true for B2, false for a copy of B1.
fn waits_in_another_batch(owned: &OwnedTransients, entity: EntityId, transfer: TransferId) -> bool {
    match owned.0.get(&entity).map(|t| t.status) {
        Some(TransientStatus::Arriving { batch, .. }) => batch != transfer,
        _ => false,
    }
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
/// hand-over goes on at the first `BatchAdopted` that it reads, so re-presenting the ack every tick means
/// a transiently-lost single ack never strands the batch (the next tick's ack moves it) — and on the exact
/// budget-maturity tick the ack is in the inbox, which the orchestrator reads before it judges (F8-16b).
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
///
/// ★ IT READS ONLY THE COPIES THAT WAIT (slice 2's part 2g; the step 1 plan's §3.75 item 2): the index by hand-over. With
/// nothing that waits it reads nothing.
pub(crate) fn redrive_pending_adoptions(
    config: Res<StubConfig>,
    owned: Res<OwnedTransients>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (b)): a paused realm sends no acknowledgement again.
    pause: Res<crate::stub::pause::RealmPause>,
) {
    if pause.is_paused() {
        return;
    }
    let waiting = owned
        .0
        .every_in_tier(HandOverTier::Arriving)
        .filter_map(|(batch, entity)| {
            arriving_id(&owned, entity, batch).map(|adopt| (batch, adopt))
        });
    let copies: BTreeSet<(TransferId, u64)> = owned.2.every_kept().chain(waiting).collect();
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
///
/// ★ The items of this batch by the index by hand-over, never by a walk (slice 2's part 2g; the step 1 plan's §3.75
/// item 2); so are the retire's, the abandon's and the old discard's below.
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
            let batch = rel.transfer;
            let left: Vec<EntityId> = owned.0.in_tier(HandOverTier::Outbound, batch).collect();
            for entity in left {
                owned
                    .0
                    .set_status(entity, TransientStatus::Departing { batch });
                stats.transients_handed_off += 1;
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
/// ★ THE PROMOTE OF ONE COPY (D10; ruling PH48; wire minor 54): the promote arrives as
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
///
/// ★ A PROMOTE THAT COMES LATE PLACES THE COPY ONCE MORE from its record (F8-16a; the step 1 plan's §3.124 item 4;
/// [`placed_again`]). Example: a crate floats out of the third planet, and the promote comes five seconds later. The crate
/// stands beside the planet, which flew 150 km in that time.
pub(crate) fn on_transient_promote(
    promote: TransientCopy,
    owned: &mut OwnedTransients,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
    config: &StubConfig,
    (regions, placements): (&RealmRegions, &PlacementLedger),
    outbox: &mut OutboundBox,
) {
    stats.transient_drop_noop += u64::from(
        applied.journal_step(promote.transfer, TRANSIENT_DROP_STEP) == StepOutcome::AlreadyApplied,
    );
    let OwnedTransients(moving, still, empty, _) = owned;
    let mut again = |came: &Handed, placed_at: UniverseTick| {
        placed_again(came, placed_at, config, regions, placements, stats).map(|(pose, _)| pose)
    };
    let found = moving.promote_copies(promote.transfer, promote.adopt, promote.fence, &mut again);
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

/// ★ THE DISCARD OF ONE COPY (D10; ruling PH48; wire minor 54; the step 1 plan's §3.62 item 9): the orchestrator's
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

/// ★ D5's RE-SOLICIT (ruling PH47's SL6 word; wire minor 53; the step 1 plan's §3.62 item 7): the orchestrator asks this
/// source to ship a hand-over's batch again, because the hand-over's destination holds nothing of it ("no copy"). The
/// source finds the thing by its key (two lookups, no walk):
/// - ★ THE HAND-OVER SHIPPED THE THING (`Held` with the batch as its outbound, or `Departing` of the batch): the batch
///   leaves again, to the destination that the re-solicit names (the node, the realm and the realm's fence, as the grant
///   named them), WITH THE THING'S RECORD AS IT LEFT (F8-16a; the step 1 plan's §3.124 item 9), and the copy's tier
///   stays. The record speaks at its own tick, and the destination steps the thing from there. So nothing is converted a
///   second time. (The second conversion that this replaces spoke at the tick of the question with an older place,
///   D-PHYS-1 (wwwwwww), and a destination that had moved away refused it, (bbbb).) A shipped copy with no record for that
///   realm ships nothing, and stays as it is, counted (`transient_re_solicits_refused`): rule R1 (§3.64), because a copy
///   of the thing can wait at the destination, and a thing taken back here could be held twice;
/// - ★ THE THING WAITS TO LEAVE (`Crossing` of the batch): nothing leaves now, and the copy stays as it is, counted
///   (`hand_overs_waited`). The emit of this tick ships it after the tick's steps, or of the tick in which its ground is
///   here (F8-15d, rule W), so its first record speaks at its own tick;
/// - else: it ships the batch with no item (rule E-1's form), counted (`transient_re_solicits_empty`). ★ RULE R2
///   (slice 2's part 2f; the step 1 plan's §3.73 item 3): where the thing is free here and its own stay gives this
///   hand-over's id, the thing takes that id as its stay ([`spend_id`]);
/// - with no realm lease: it ships nothing, counted (`transient_re_solicits_no_lease`; registered: the saga waits until
///   the lease returns or the source dies).
///
/// **Example.** System 8's shard restarts after it adopted a crate from the galaxy, before the crate's promote. The
/// galaxy's copy is `Departing`. The promote finds no copy in System 8, so the orchestrator re-solicits the galaxy, and
/// the galaxy ships the crate's batch again to System 8 with the crate's first record. System 8 adopts it with a new id,
/// and steps the crate from the tick at which it left the galaxy.
pub(crate) fn on_transient_re_solicit(
    re_solicit: TransientReSolicit,
    realm_fence: Option<Fence>,
    config: &StubConfig,
    clock: &ClockSample,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let Some(src_realm_fence) = realm_fence else {
        stats.transient_re_solicits_no_lease += 1;
        return;
    };
    let Some(items) = re_ship_items(re_solicit, config.realm, src_realm_fence, owned, stats) else {
        return;
    };
    stats.transient_re_solicits_reshipped += u64::from(!items.is_empty());
    stats.transient_re_solicits_empty += u64::from(items.is_empty());
    ship_batch(
        re_solicit.transfer,
        BatchOut {
            to: EmptyBatch {
                dest: re_solicit.dest,
                to_realm: re_solicit.to_realm,
                dst_realm_fence: re_solicit.dst_realm_fence,
            },
            items,
        },
        src_realm_fence,
        config,
        clock,
        outbox,
    );
}

/// ★ D5: the things that a re-solicit ships ([`on_transient_re_solicit`]): the thing with its record as it left, where the
/// hand-over shipped it; none where this source does not hold it in the hand-over, whose batch then spends its id
/// ([`spend_id`], rule R2). `None`: nothing ships now, counted. No copy changes here but by [`spend_id`].
fn re_ship_items(
    re_solicit: TransientReSolicit,
    own_realm: RealmId,
    fence: Fence,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
) -> Option<Vec<TransientItem>> {
    let found = re_solicit
        .subject
        .transfer_subject_entity()
        .and_then(|entity| owned.0.get(&entity).map(|t| (entity, t.status)))
        .filter(|(_, status)| holds_in(*status, re_solicit.transfer));
    let Some((entity, status)) = found else {
        let _ = spend_id(
            re_solicit.subject,
            re_solicit.transfer,
            own_realm,
            fence,
            owned,
        );
        return Some(Vec::new());
    };
    if !shipped_in(status) {
        stats.hand_overs_waited += 1;
        return None;
    }
    let left = owned.0.record(&entity);
    let left = left.filter(|left| left.to == re_solicit.to_realm);
    stats.transient_re_solicits_refused += u64::from(left.is_none());
    left.map(|left| {
        vec![TransientItem {
            entity,
            pose: left.pose,
            state: Vec::new(),
        }]
    })
}

/// ★ RULE R2, A BATCH THAT LEAVES WITH NO ITEM SPENDS ITS ID (slice 2's part 2f; the track's decision under PH30; the
/// step 1 plan's §3.73 item 3): where the question of the hand-over B finds the thing free here (held and moving in no
/// hand-over, or at rest) and the thing's own stay gives B, the thing takes B as its stay, as in rules E-1 and E-2. A
/// later grant of B then finds another stay and moves nothing, and the thing's next hand-over has its own id. The three
/// rules are one: ONE ID LEAVES ITS SOURCE WITH ITS THING OR WITHOUT IT, NEVER BOTH. A thing in another hand-over, or
/// with another stay, changes nothing: B is not an id that this stay gives. Two lookups by the thing's key; no walk. It gives
/// back whether the thing took the id.
///
/// ★ THE KEEP SPENDS THE ID TOO (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9; [`keep_at_refusal`]).
///
/// **Example.** The orchestrator starts the hand-over B of a crate and its grant is late. The crate falls back into
/// System 7, and the question of B ships B with no item to the galaxy. Without this rule the crate, out again in the
/// same stay, asked again and got the grant of B: the galaxy had B already, so the crate that left with it was lost.
/// Now the crate's stay is B, the late grant of B moves nothing, and the crate leaves with a new id C.
fn spend_id(
    subject: DirectoryKey,
    batch: TransferId,
    own_realm: RealmId,
    fence: Fence,
    owned: &mut OwnedTransients,
) -> bool {
    let Some(entity) = subject.transfer_subject_entity() else {
        return false;
    };
    let OwnedTransients(moving, still, _, _) = owned;
    let stay = moving
        .get(&entity)
        .filter(|t| t.status == TransientStatus::Held { outbound: None })
        .or_else(|| still.get(&entity))
        .map(|t| t.stay);
    let own_id = |stay| transient_batch_id(subject, own_realm, fence, stay);
    let is_spent = stay.map(own_id) == Some(batch);
    if is_spent {
        // The thing is in one of the two parts; `restay` does nothing in the other one.
        moving.restay(entity, batch);
        still.restay(entity, batch);
    }
    is_spent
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

/// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (c); D-PHYS-1 (hhhhhhh)): THE SOURCE KEEPS THE THING whose
/// hand-over took it nowhere. A moving copy that holds the thing in `batch` ([`holds_in`]) is `Held` again with no
/// outbound, and takes the batch's id as
/// its stay (rule E-1's form: the id is spent, so the thing's next hand-over has its own id). Returns whether a copy was
/// kept. ★ CORRECTED (F8-16a): the law steps the copy for one window from its record's tick, and past it the
/// copy stands at the seam; the law's next pass gives it its own motion back there. Lookups by the thing's key; no walk.
/// Monomorphic (HR5).
///
/// ★ A RELEASED COPY TOO (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): the orchestrator says the keep also where
/// the destination lost its copy behind the release, while this source was silent. Then the `Departing` copy is the only
/// one left. (It stayed as it was, and nobody stepped that thing any more.)
///
/// ★ THE KEEP SPENDS THE ID (F8-16c; the step 1 plan's §3.125, rule B-9; found by the wide sweep of faults): the orchestrator
/// says the keep also where the source was cut off before the grant came. Then the thing never left: it is free here, moving or
/// at rest. Where its own stay gives this hand-over's id, the thing takes the id as its stay, as in rule R2 ([`spend_id`]), so
/// no older grant and no older request of that id can move it any more. `own` is this realm and the fence of its lease, held
/// now or held when the realm paused: the keep often comes in a pause. (The keep changed nothing at such a thing. The old
/// grant that came behind it took the thing out, and the request of that tick began the same hand-over a second time. The
/// thing then stood at the edge for 14 seconds, or two computers held it for a quarter of a second.)
///
/// **Example.** System 7 refused the crate that floated out of the hull, and the orchestrator tells the ship's shard to
/// keep it. The crate's copy, `Held` with the batch as its outbound, is `Held` again, and the crate floats on in the
/// hull's realm. After its dwell it asks again, with a new id.
pub(crate) fn keep_at_refusal(
    owned: &mut OwnedTransients,
    keep: CrossingAborted,
    entity: EntityId,
    own: (RealmId, Option<Fence>),
) -> bool {
    let batch = keep.transfer;
    let moving = &mut owned.0;
    let status = moving.get(&entity).map(|t| t.status);
    if status.is_some_and(|status| holds_in(status, batch)) {
        moving.set_status(entity, TransientStatus::Held { outbound: None });
        moving.restay(entity, batch);
        return true;
    }
    let (own_realm, lease) = own;
    lease.is_some_and(|fence| spend_id(keep.subject, batch, own_realm, fence, owned))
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

/// SOURCE — phase 3 (D-7b): on `ReleaseComplete` (after the dest's promote-confirm) RETIRE this
/// batch's retained `Departing{b}` items. STATE-idempotent (like the durable retained-ghost teardown,
/// `remove_retained_ghost`): a redelivery finds no `Departing` item and is a counted no-op
/// (`transient_release_noop`). D-7d: it now ALWAYS acks `DropApplied`(`TRANSIENT_COMPLETE_STEP`) — the
/// `SourceRetired` signal that drives the saga's `BatchHandoff` tail to `Done` (so a lost
/// `ReleaseComplete` is RE-DRIVEN by the saga's `AwaitComplete` Timeout, not left until a realm
/// self-fence). The ack fires on BOTH paths (removed + already-gone) so a redelivery is still ackable;
/// the orchestrator's tombstoned saga absorbs the duplicate as a no-op.
///
/// ★ EVERY COPY OF THE HAND-OVER GOES (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1 (lllllllllllll)):
/// also one that never heard its release (`Held` with the batch as its outbound). The orchestrator says this word only
/// behind the destination's proof, so the thing lives there. Counted as the release counts it (`transients_handed_off`).
///
/// **Example.** System 7's cable breaks behind the crate's batch, and the galaxy takes the crate alone. Behind the heal this
/// is the first word of the crate that System 7 hears, and System 7's old crate goes.
pub(crate) fn on_release_complete(
    rc: TransientHandoff,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
    config: &StubConfig,
    outbox: &mut OutboundBox,
) {
    let batch = rc.transfer;
    let unheard: Vec<EntityId> = owned.0.in_tier(HandOverTier::Outbound, batch).collect();
    stats.transients_handed_off += unheard.len() as u64;
    let released = owned.0.in_tier(HandOverTier::Departing, batch);
    let retired: Vec<EntityId> = released.chain(unheard).collect();
    stats.transient_release_noop += u64::from(retired.is_empty());
    for entity in &retired {
        owned.0.remove(entity);
    }
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::DropApplied {
            transfer_id: batch,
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
            let batch = abandon.transfer;
            let lost: Vec<EntityId> = owned
                .0
                .in_tier(HandOverTier::Departing, batch)
                .chain(owned.0.in_tier(HandOverTier::Outbound, batch))
                .collect();
            for entity in lost {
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
            let lost: Vec<EntityId> = owned
                .0
                .in_tier(HandOverTier::Arriving, discard.transfer)
                .collect();
            for entity in lost {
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
    // only an item IN A HAND-OVER is an in-flight transfer loss (★ part 2g: the index by hand-over holds
    // exactly those); a settled `Held{outbound: None}` is a resident eviction OUT of budget scope. A
    // corrupt kind tag (HR2 — never decode-to-default) is counted GROSS but NOT bucketed (the `Err` arm —
    // it has no kind to attribute the loss to).
    for entity in owned.0.in_hand_overs() {
        if let Ok(kind) = EntityKind::from_tag(entity.kind_tag()) {
            *stats.transients_lost_in_handover.entry(kind).or_insert(0) += 1;
        }
    }
    owned.0.clear();
    owned.1.clear();
    // ★ (jjj)'s end: the hand-overs that move no thing go too (they hold no thing, so nothing is lost).
    owned.2.clear();
}
