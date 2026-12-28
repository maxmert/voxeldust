//! THE SCHEDULED SYSTEMS: the orchestrator's tick, and the one barrier that ends it.
//!
//! Owns: the per-tick drive (new triggers, then what the inbox brought, then the due deadlines: ★ F8-16b, nobody is judged
//! before the orchestrator read what they said), and the GROUP-COMMIT BARRIER that runs strictly last and flushes everything
//! this tick staged.
//!
//! Does NOT own: any effect of its own. Every system here delegates — it decides only ORDER, and the
//! order is the point: nothing is durable until the barrier says so, and the barrier is one place.

use super::{
    DirSnapshot, LiveSaga, NoCopyRun, PendingStart, SagaRuntimeRes, StoreKey, StoreRes,
    ack_to_event, commit_result, deliver, drop_applied_event, encode, handle_crossing_request,
    handle_exterior_crossing_request, handle_transient_crossing_request, process_rehome_starts,
    reap_lapsed_leases, run_to_quiescence, scan_deadlines_with, speaks_for_its_realm,
    the_record_came, waits_for_its_promote,
};
use crate::orchestrator::{DirectoryRes, UniverseClockRes};
use bevy_ecs::prelude::{Res, ResMut};
use vd_core::{EpochId, Fence, NodeId, TransferId, UniverseTick};
use vd_sim::directory::DirectoryCore;
use vd_sim::io::{Inbound, MsgClass, Store};
use vd_sim::runtime::{ClockSample, InboundBox, OutboundBox};
use vd_sim::saga::{self, BatchHandoffPhase, SagaEvent, SagaState};
use vd_wire::intershard::{
    CopyOutcome, CrossingAborted, FLUSH_SOURCE_STEP, InterShardFlow, PROMOTE_STEP,
    TRANSIENT_BATCH_STEP, TRANSIENT_DISCARD_STEP, TRANSIENT_DROP_STEP, TransferAck, TransientCopy,
    TransientCrossingRequest,
};
use vd_wire::seams::transfer_control::TransferControlAck;

/// Process the create-on-trigger queue: per-key-serialize via `lock_transfer`, `start` the
/// FSM, and run its initial actions to quiescence.
fn process_starts(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    outbox: &mut OutboundBox,
    epoch: EpochId,
    now: UniverseTick,
) {
    let starts = std::mem::take(&mut runtime.pending);
    start_each(starts, runtime, dir, outbox, epoch, now);
}

/// ★ D2a, PERSIST-BEFORE-EFFECT FOR A GRANT (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): the loose
/// sagas that this tick's requests queued start in THIS tick, after the inbox, so the commit barrier stores each saga
/// and its go-token before the outbox sends its grant. "No live saga" then always means "the hand-over ended", which is
/// D2's condition. A durable start keeps its tick: it waits in the queue for the next tick's [`process_starts`], as
/// before. No walk: the queue holds only this tick's starts. ★ Since part 2f (§3.73 item 4) the loose starts have their
/// own map, by id ([`SagaRuntimeRes::loose_starts`]).
///
/// Example: the orchestrator grants a crate's crossing out of System 7 and dies at the end of that tick. Its store holds
/// the crate's saga, so at its next boot the galaxy's first acknowledgement drives that saga.
pub(crate) fn process_loose_starts(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    outbox: &mut OutboundBox,
    epoch: EpochId,
    now: UniverseTick,
) {
    let loose = std::mem::take(&mut runtime.loose_starts)
        .into_values()
        .collect();
    start_each(loose, runtime, dir, outbox, epoch, now);
}

/// Start each queued saga (the body of [`process_starts`], shared with [`process_loose_starts`]).
fn start_each(
    starts: Vec<PendingStart>,
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    outbox: &mut OutboundBox,
    epoch: EpochId,
    now: UniverseTick,
) {
    for PendingStart { ctx, gateway } in starts {
        // GUARD (audit D6-1): a re-trigger for an ALREADY-LIVE transfer is a no-op — never CLOBBER an
        // in-flight saga. The durable path's `lock_transfer` already refuses a second saga (the subject
        // is `in_transfer`-locked), but a TRANSIENT batch takes NO lock, so an unconditional re-insert
        // would overwrite its live `BatchHandoff` saga (resetting the choreography). One key → one saga.
        if runtime.sagas.contains_key(&ctx.transfer) {
            continue;
        }
        // Per-key serialization (DURABLE only): `lock_transfer` sets the directory `in_transfer`.
        // FALSE means the subject is absent OR already transferring — refuse to start (a
        // spurious/duplicate trigger is a no-op, never a second concurrent saga on the same key). A
        // TRANSIENT batch is NOT in the directory (`locks_directory_key(Transient)=false`) — burst
        // isolation is STRUCTURAL: a debris burst takes ZERO directory locks, so it can never
        // serialize against / wedge a concurrent Durable saga (HR2). The short-circuit `&&` is
        // HR5-coverable here: `locks_directory_key` is exercised true (Durable) AND false (Transient),
        // and its true arm's `lock_transfer` is exercised both ways (the durable happy path = ok; the
        // unrecorded-subject refusal = fail) — so every branch of both operands is hit.
        if locks_directory_key(ctx.class) && !dir.lock_transfer(ctx.subject, ctx.transfer) {
            continue;
        }
        let (state, actions) = saga::start(&ctx);
        runtime.sagas.insert(
            ctx.transfer,
            LiveSaga {
                ctx,
                state,
                gateway,
                since: now,
                flushed_pose: None, // filled when the source flushes (after Freezing)
                flushed_state: Vec::new(),
                dead_observed_since: None,
                adopt: None,
                opened: now,
                no_copy: NoCopyRun::default(),
            },
        );
        // Durable start = PrepareSubscribe (no EmitCrossing yet); transient start = the go-token
        // (collected by run_to_quiescence). `None` flush_pose is correct for both at start.
        let (final_state, tombstone, rejected, batch_gos) = run_to_quiescence(
            &ctx,
            gateway,
            state,
            actions,
            dir,
            outbox,
            epoch,
            now,
            None,
            &[],
            0,
        );
        commit_result(
            runtime,
            ctx.transfer,
            final_state,
            tombstone,
            rejected,
            batch_gos,
            now,
        );
    }
}

/// Whether a saga of this class takes a directory `in_transfer` LOCK at start (HR2 fan-out, the
/// burst-isolation seam): `Durable` subjects are per-entity `OwnerRecord`s serialized by the
/// directory; `Transient` batches are NOT in the directory at all (held-set anchored, committed by
/// the batched go-token), so a debris burst takes zero locks and can never wedge a Durable saga. An
/// explicit `match` (not `matches!`) so both arms are covered regions (HR5).
#[must_use]
fn locks_directory_key(class: vd_core::entity_kind::DurabilityClass) -> bool {
    match class {
        vd_core::entity_kind::DurabilityClass::Durable => true,
        vd_core::entity_kind::DurabilityClass::Transient => false,
    }
}

/// ★ D10's phases before the proof (ruling PH48; the step 1 plan's §3.62 item 6.2): a loose saga in `AwaitAdopt`,
/// `AwaitRelease`, `AwaitPromote` or `PromoteAlone` has no proof of its promote yet, so it takes its destination's
/// newest adopt id. `AwaitComplete` (after the proof) and every other state take none. Monomorphic (HR5).
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): in these phases the hand-over goes on with its next realm's computer
/// ([`goes_on_with_its_realm`](super::goes_on_with_its_realm)).
pub(crate) fn before_proof(state: SagaState) -> bool {
    matches!(
        state,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt
                | BatchHandoffPhase::AwaitRelease
                | BatchHandoffPhase::AwaitPromote
                | BatchHandoffPhase::PromoteAlone,
            ..
        }
    )
}

/// ★ D10 (§3.62 items 5 and 6.4): the phases that the promote's proof moves — `AwaitPromote` and `PromoteAlone`.
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): and `AwaitAdopt`. A destination that holds the thing by this
/// very hand-over answers its batch with the proof: the hand-over ended once, and a late request started it again.
pub(crate) fn awaits_proof(state: SagaState) -> bool {
    matches!(
        state,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt
                | BatchHandoffPhase::AwaitPromote
                | BatchHandoffPhase::PromoteAlone,
            ..
        }
    )
}

/// ★ D10 (§3.62 item 6.2): whether a live saga takes the adopt id of an acknowledgement from node `from` — only from its
/// destination, and only before its proof ([`before_proof`]).
pub(crate) fn takes_adopt_id(live: &LiveSaga, from: NodeId) -> bool {
    (live.ctx.dest == from) & before_proof(live.state)
}

/// ★ D10's ACKNOWLEDGEMENT (ruling PH48; wire minor 54; the step 1 plan's §3.62 item 6.2): an acknowledgement (B, a)
/// from node n. A live saga B whose destination is n, before its proof, takes the id a (the newest acknowledgement;
/// the re-drive's next one replaces a late one), and the call returns whether the saga also takes `BatchAdopted` (only
/// in `AwaitAdopt`). Any other acknowledgement — after the proof, from a node that is not the destination, or for a
/// hand-over with no live saga (it ended, D2) — gets the discard of that one copy, sent to n; no saga changes. One
/// lookup; no walk. The discard is plain (`ReDriven`): n acknowledges the copy again at its next tick, which sends the
/// discard again.
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): so does the acknowledgement of a destination that has not the thing's
/// next realm any more, or not yet ([`speaks_for_its_realm`]).
///
/// Example: the galaxy adopts a late copy of a crate's batch with the id a2 after the crate's hand-over ended. No saga
/// is live for that batch, so the orchestrator sends the galaxy the discard of the copy (B, a2), and the galaxy removes
/// it.
pub(crate) fn adopt_for(
    runtime: &mut SagaRuntimeRes,
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
    from: NodeId,
    transfer: TransferId,
    adopt: u64,
) -> bool {
    match runtime.sagas.get_mut(&transfer) {
        Some(live) if takes_adopt_id(live, from) & speaks_for_its_realm(dir, live, from) => {
            live.adopt = Some(adopt);
            matches!(
                live.state,
                SagaState::BatchHandoff {
                    phase: BatchHandoffPhase::AwaitAdopt,
                    ..
                }
            )
        }
        _ => {
            outbox.push_flow(
                from,
                MsgClass::Saga,
                &InterShardFlow::TransientDiscardCopy(TransientCopy {
                    transfer,
                    step_id: TRANSIENT_DISCARD_STEP,
                    fence: Fence::GENESIS,
                    adopt,
                }),
            );
            false
        }
    }
}

/// ★ D10's PROOF (ruling PH48; wire minor 54; the step 1 plan's §3.62 item 6.4): a proof (B, a, outcome) from node n.
/// While the live saga B waits for its proof ([`awaits_proof`]) and n is its destination:
/// - "promoted" or "ended", for any id, is the destination's proof (`DestDropApplied`): each states a fact about the
///   past (a copy with the stay B is held there, or the batch that moved no thing ended there), so an older id's proof
///   is still true;
/// - "no copy" for the saga's own id (0 for the query) is `DestHoldsNoCopy`: the destination holds nothing of B. ★ F8-16c
///   (ruling PH83; the step 1 plan's §3.125, rule B-9): in `PromoteAlone` the source can hold the only copy, so the saga
///   tells it to keep the thing. A loss is counted only where the source can hold no copy any more
///   (`batch_lost_source_crash`); a source that started again holds nothing, says so, and its shard counts the keep that
///   found nothing (`crossing_abort_stale`). ★ The saga forgets the id of that copy (F8-16c; ruling PH83; the step 1 plan's
///   §3.126, rule C-4): the copy is gone. So the promote asks with the query until the next copy brings its own id.
///
/// Any other proof (an older id's "no copy", a proof after the saga moved on, from another node, ★ from a destination that has not
/// the thing's next realm (rule C-4), or for no live saga) changes nothing and is counted (`transient_other_proofs`). Two lookups;
/// no walk.
pub(crate) fn proof_for(
    runtime: &mut SagaRuntimeRes,
    dir: &DirectoryCore,
    from: NodeId,
    transfer: TransferId,
    adopt: u64,
    outcome: CopyOutcome,
) -> Option<SagaEvent> {
    let found = runtime
        .sagas
        .get_mut(&transfer)
        .filter(|live| (live.ctx.dest == from) & awaits_proof(live.state))
        .filter(|live| speaks_for_its_realm(dir, live, from))
        .and_then(|live| {
            let event = proof_event(outcome, adopt == live.adopt.unwrap_or(0));
            live.adopt = live
                .adopt
                .filter(|_| event != Some(SagaEvent::DestHoldsNoCopy));
            event
        });
    runtime.transient_other_proofs += u64::from(found.is_none());
    found
}

/// ★ F7-1, AN ANSWER "NO COPY" TO A DURABLE PROMOTE (ruling PH60; the step 1 plan's §3.90 item 3 (c)): whether the proof
/// (B, `step`, `outcome`) from node `from` arms the run of the live hand-over B. It arms the run only where all four
/// hold: the outcome is "no copy", the step is the durable promote's (`PROMOTE_STEP`; the loose lane's proof names
/// `TRANSIENT_DROP_STEP`), B waits for its promote ([`waits_for_its_promote`]: `Promoting` with no re-home), and `from`
/// is B's first destination. Then the run starts at `now` where it has none, the answer is fresh, and it is counted
/// (`promote_no_copy_answers`); it moves nothing else. Each other proof goes on to [`proof_for`]. One lookup; no walk.
///
/// **Example.** The galaxy answers "no copy" to a player's promote at tick 9 after the hand-over was stored: the run
/// starts at tick 9. The same answer from System 7 (not the destination), or after a re-home took the player back to
/// System 7, arms nothing.
pub(crate) fn no_copy_arms(
    runtime: &mut SagaRuntimeRes,
    from: NodeId,
    transfer: TransferId,
    step: u32,
    outcome: CopyOutcome,
    now: UniverseTick,
) -> bool {
    let answers = (outcome == CopyOutcome::NoCopy) & (step == PROMOTE_STEP);
    let Some(live) = runtime
        .sagas
        .get_mut(&transfer)
        .filter(|live| answers & (live.ctx.dest == from) & waits_for_its_promote(&live.state))
    else {
        return false;
    };
    let _ = live.no_copy.since.get_or_insert(now);
    live.no_copy.fresh = true;
    runtime.promote_no_copy_answers += 1;
    true
}

/// ★ F6-1, THE PROMOTE'S OWN ACKNOWLEDGEMENT (ruling PH55; the step 1 plan's §3.86 item 4): whether an acknowledgement
/// from node `from` moves its saga. In `Promoting`, the state that a `PromoteAck` changes, only the promoter's
/// `PromoteAck` moves the saga ([`promoter`]); a `PromoteAck` of another node there moves nothing and is counted
/// (`promote_acks_foreign`). ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A (b)): in `ReHomeDemoting` only the
/// demoter's `DemoteAck` moves the saga ([`demoter`]); a `DemoteAck` of another node there moves nothing and is counted
/// (`demote_acks_foreign`). Every other acknowledgement, a `PromoteAck` in any other state and a `DemoteAck` in any
/// other state, goes on as before: there it changes nothing already, or (a crossing's `Demoting`) each one moves it.
/// One lookup; no walk.
///
/// ★ The promoter's acknowledgement ends the run of answers "no copy" that came before it (F8-16b, ruling PH83; the step 1
/// plan's §3.124 part A2): the destination holds the thing now. Before, one late answer in front of the acknowledgement kept
/// the run alive, and the next deadline took the thing away from the computer that held it.
///
/// ★ The promoter's acknowledgement counts only where the promoter has the realm of the thing's place (F8-16c; ruling PH83; the step
/// 1 plan's §3.126, rule C-4; [`speaks_for_its_realm`]). Else it is counted with those of another node, and the next deadline
/// takes the thing to that realm's computer.
///
/// ★ AND SO DOES THE GATEWAY'S WORD THAT THE PLAYER SEES THEIR NEXT PICTURE (`DeliveredToObservers`; the same rule): it is about a
/// picture of the promoter's, so it counts only where the promoter has that realm. Else it moves nothing and is counted
/// (`deliveries_foreign`). No word is lost: the gateway says it again in each tick while the hand-over is open, and from a
/// re-home on it speaks about the new computer's picture. (Before, a picture that waited on a broken cable ended the hand-over in
/// the ticks before the next deadline, and the player stood nowhere.)
///
/// Example: a player's commit names the galaxy at fence 2, the galaxy's links are cut, and a re-home brings the player
/// back to System 7 at fence 3. When the links are good again, the galaxy's late acknowledgement of the promote at fence
/// 2 comes. The saga waits for System 7's acknowledgement, so the galaxy's one moves nothing and is counted.
pub(crate) fn ack_moves_its_saga(
    runtime: &mut SagaRuntimeRes,
    dir: &DirectoryCore,
    from: NodeId,
    ack: &TransferControlAck,
) -> bool {
    let Some(live) = runtime.sagas.get_mut(&ack.transfer()) else {
        return true;
    };
    let (foreign, counted) = match ack {
        TransferControlAck::PromoteAck { .. } => {
            let speaks = speaks_for_its_realm(dir, live, from);
            let is_foreign = promoter(live).is_some_and(|node| (node != from) | !speaks);
            if !is_foreign {
                live.no_copy = NoCopyRun::default();
            }
            (is_foreign, &mut runtime.promote_acks_foreign)
        }
        // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A (b)): only the demoter's `DemoteAck` moves a re-home
        // that waits for it.
        TransferControlAck::DemoteAck { .. } => {
            let is_foreign = demoter(live).is_some_and(|node| node != from);
            (is_foreign, &mut runtime.demote_acks_foreign)
        }
        TransferControlAck::DeliveredToObservers { .. } => {
            let is_foreign =
                promoter(live).is_some_and(|node| !speaks_for_its_realm(dir, live, node));
            (is_foreign, &mut runtime.deliveries_foreign)
        }
        _ => return true,
    };
    *counted += u64::from(foreign);
    !foreign
}

/// ★ F8-11, THE DEMOTER (ruling PH80; the step 1 plan's §3.110 part A (b)): the node whose `DemoteAck` moves `live` —
/// in `ReHomeDemoting`, the hand-over's first destination, which the re-home ordered to demote; `None` in any other
/// state (a crossing's `Demoting` takes each `DemoteAck` of its hand-over, as before).
fn demoter(live: &LiveSaga) -> Option<NodeId> {
    match live.state {
        SagaState::ReHomeDemoting { .. } => Some(live.ctx.dest),
        _ => None,
    }
}

/// ★ F6-1: the node whose `PromoteAck` moves `live` — in `Promoting`, the re-home's target where the hand-over re-homed,
/// else its first destination; `None` in any other state.
fn promoter(live: &LiveSaga) -> Option<NodeId> {
    match live.state {
        SagaState::Promoting { rehome_target, .. } => Some(rehome_target.unwrap_or(live.ctx.dest)),
        _ => None,
    }
}

/// ★ F6-3, THE SOURCE'S REFUSAL OF ITS FLUSH (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): whether a
/// `TransferAck::Rejected` at `FLUSH_SOURCE_STEP` from node `from` cancels its saga. It cancels only when all three
/// hold: the saga is live, `from` is its source, and the saga still waits for its flush (`Freezing` with no flush
/// landed). Each refusal that cancels is counted (`flush_refusals`), and each other one too (`flush_refusals_foreign`).
/// One lookup; no walk.
///
/// Example: a player turns back 1 m inside System 7's edge just after System 7 asked to hand it to the galaxy. At the
/// flush the player is inside System 7 again, so System 7 refuses its flush and the orchestrator cancels the hand-over:
/// the gateway thaws the player's stick at once, and no hand-over stays open. The same refusal from the galaxy's shard,
/// or after the flush landed, changes nothing and is counted.
pub(crate) fn flush_refusal_cancels(
    runtime: &mut SagaRuntimeRes,
    from: NodeId,
    transfer: TransferId,
) -> bool {
    let cancels = runtime.sagas.get(&transfer).is_some_and(|live| {
        (live.ctx.source == from) & matches!(live.state, SagaState::Freezing { flushed: false, .. })
    });
    runtime.flush_refusals += u64::from(cancels);
    runtime.flush_refusals_foreign += u64::from(!cancels);
    cancels
}

/// ★ F8-10, THE DESTINATION'S REFUSAL OF A LOOSE THING'S BATCH (ruling PH79; the step 1 plan's §3.109 part (b);
/// D-PHYS-1 (hhhhhhh)): whether a `TransferAck::Rejected` at `TRANSIENT_BATCH_STEP` from node `from` moves its saga to
/// `KeepAtSource`. It does only when all three hold: the saga is live, `from` is its destination, and the saga waits
/// for the adopt (`AwaitAdopt`). Each refusal that moves it is counted (`transient_refusals`), and each other one too
/// (`transient_refusals_foreign`). One lookup; no walk.
///
/// ★ AND WHERE THE PROMOTE WAITS (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): the destination lost its copy, so the
/// source gave the thing once more, and now the destination cannot place it. It counts only from the computer that has the realm
/// ([`speaks_for_its_realm`]), and only where the saga knows no copy there: a refusal beside a known copy was said before that copy.
/// (Before, each new batch was refused, and no computer moved the thing any more, because its source had released it.)
///
/// Example: a crate floats out of a hull just after the hull flew from System 7 into the galaxy, and its hand-over
/// comes to System 7, which holds no row of the hull. System 7 refuses the batch, and the saga tells the ship's shard
/// to keep the crate. The same refusal from another node, or a second copy of it, changes nothing and is counted.
pub(crate) fn batch_refusal_keeps(
    runtime: &mut SagaRuntimeRes,
    dir: &DirectoryCore,
    from: NodeId,
    transfer: TransferId,
) -> bool {
    let keeps = runtime
        .sagas
        .get(&transfer)
        .is_some_and(|live| match live.state {
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitAdopt,
                ..
            } => live.ctx.dest == from,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                ..
            } => live.adopt.is_none() & speaks_for_its_realm(dir, live, from),
            _ => false,
        });
    runtime.transient_refusals += u64::from(keeps);
    runtime.transient_refusals_foreign += u64::from(!keeps);
    keeps
}

/// ★ F8-10 (§3.109 part (b)): whether a `CrossingAbortedAck` from node `from` acknowledges the keep of a live loose
/// saga: the saga is in `KeepAtSource`, `from` is its source, and the acknowledgement names its subject. One lookup; no
/// walk. Each other acknowledgement falls to the durable abort replies' arm, as before.
pub(crate) fn keep_acknowledged(
    runtime: &SagaRuntimeRes,
    from: NodeId,
    ack: &CrossingAborted,
) -> bool {
    runtime.sagas.get(&ack.transfer).is_some_and(|live| {
        (live.ctx.source == from)
            & (live.ctx.subject == ack.subject)
            & matches!(
                live.state,
                SagaState::BatchHandoff {
                    phase: BatchHandoffPhase::KeepAtSource,
                    ..
                }
            )
    })
}

/// ★ D10: the event of a proof whose sender and phase pass ([`proof_for`]); `own_id` says whether it names the saga's
/// own id (0 for the query).
fn proof_event(outcome: CopyOutcome, own_id: bool) -> Option<SagaEvent> {
    match outcome {
        CopyOutcome::Promoted | CopyOutcome::Ended => Some(SagaEvent::DestDropApplied),
        CopyOutcome::NoCopy => own_id.then_some(SagaEvent::DestHoldsNoCopy),
    }
}

/// ★ D10's REQUEST PROOF (ruling PH48; the step 1 plan's §3.62 item 5): a loose thing's crossing request proves the
/// promote of the hand-over that began its stay, when it comes from that saga's destination node, names the saga's
/// thing (its subject) and the saga's destination realm (as the realm the thing leaves), and carries the saga's id as
/// its stay — while the saga waits for its proof. Only a counted copy asks (fact 1.1), and only that hand-over's adopt
/// gave the copy that stay at that node (fact 1.3). One lookup by the stay; no walk. No new data: the request carries the
/// stay since minor 52.
/// ★ CORRECTED (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): it comes from the computer that HAS that realm
/// ([`speaks_for_its_realm`]), and not from the node with which the hand-over began. The realm's new computer reads the thing from
/// the realm's file, and the thing can ask to leave before the hand-over's next deadline.
///
/// Example: the galaxy promoted a crate from System 7 in hand-over B, and the proof was lost. The crate flies on toward
/// System 8, and its request names the stay B. The saga of B takes the request as its proof first.
pub(crate) fn request_proves(
    runtime: &SagaRuntimeRes,
    dir: &DirectoryCore,
    req: &TransientCrossingRequest,
    from: NodeId,
) -> bool {
    runtime.sagas.get(&req.stay).is_some_and(|live| {
        (live.ctx.subject == req.subject)
            & (live.ctx.to_realm == req.from_realm)
            & awaits_proof(live.state)
            & speaks_for_its_realm(dir, live, from)
    })
}

/// The orchestrator saga-runtime system: process new triggers, drive every live saga forward on the
/// acks delivered this tick, then FIRE due deadlines (Slice 2a). Runs on the orchestrator's
/// single-threaded schedule; the directory CAS is a direct in-process call (no await, no lock across a send).
///
/// ★ THE LINE FIRST, THEN THE JUDGEMENT (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2). Where the orchestrator's
/// computer hangs, the clock of the universe goes on by the ticks of the hang in one step. The answers of that time lie in
/// the line, and they are read before a deadline is judged. And a deadline counts the ticks that the orchestrator lived
/// ([`LiveSagas::did_not_live`]), because its line can still be empty in that step. Before, the scan came first: it gave up
/// each hand-over that waited for an answer, and it could count a crate as lost that the destination held.
///
/// **Example.** A player flies from System 7 into the galaxy, System 7 says where the player is, and in that moment the
/// orchestrator's computer reads a slow disk for five seconds. When it goes on, it reads the word of System 7, and the
/// player goes over.
pub fn drive_sagas_core(
    inbox: Res<InboundBox>,
    clock: Res<ClockSample>,
    mut dir: ResMut<DirectoryRes>,
    mut runtime: ResMut<SagaRuntimeRes>,
    mut outbox: ResMut<OutboundBox>,
    // The launcher's ledger (an orchestrator holds one; a node that launches nothing has none):
    // the reaper's third leg reads it beside the latch (2026-09-06).
    rlm: Option<Res<crate::rlm_runtime::RlmReconcilerRes>>,
) {
    let now = clock.universe_tick;
    let epoch = clock.epoch;
    runtime.sagas.did_not_live(clock.elapsed.saturating_sub(1));
    process_starts(&mut runtime, &mut dir.0, &mut outbox, epoch, now);
    // The launcher's word (an orchestrator holds a launcher; a node that launches nothing has none): a node that the
    // launcher minted and that runs no more. D-3's reaper reads it beside the latch (2026-09-06), and ★ F8-2 part (c)
    // (ruling PH61; the step 1 plan's §3.91 item 3 (c)) the deadline scan latches each retired party of a hand-over.
    let retired = |node: NodeId| rlm.as_ref().is_some_and(|r| r.retired(node));
    // ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (c) and (d)): and of those, each one whose process ended:
    // a hand-over waits for nothing of it, and the tracker keeps nothing about it.
    let ended = |node: NodeId| rlm.as_ref().is_some_and(|r| r.ended(node));
    for msg in &inbox.0 {
        // `from` is the transport ORIGIN — carried past the class filter because the transient crossing
        // consumer (3f-C) replies to it (a transient has no directory `OwnerRecord`, so the connection it
        // arrived on is the only authoritative reply address). The other saga-driving arms ignore it.
        let (from, class, bytes) = match msg {
            // D-3 CLEAR-ON-ACK: ANY successful inbound from a peer is proof it is alive — clear its
            // unreachable evidence (done at the TOP, BEFORE the class filter, so a peer that only sends
            // `LeaseRenew`/Directory ops — not saga acks — still un-marks itself; this is why no separate
            // `serve_directory` clear is needed: both systems read the same inbox, this one sees it all).
            Inbound::Wire { from, class, bytes } => {
                runtime.liveness.record_ack(*from);
                (*from, class, bytes)
            }
            // D-3: a delivery failure toward `to` — record one unreachable notice. The evidence-gated
            // tracker confirms `to` dead only after `n_consecutive_unreachable` with no word of it between
            // (so a recoverable blip never confirms a healthy peer; F8-16b: however far apart they are);
            // `scan_deadlines` resolves a `BatchHandoff` whose source/dest is CONFIRMED dead.
            // ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (c)): a notice about a node that ended can still
            // come, because it was on its way before the mesh forgot the node (F8-15b); the launcher's word says all of
            // it already.
            Inbound::NodeUnreachable { to, .. } => {
                if !ended(*to) {
                    runtime.liveness.record_unreachable(*to, now);
                }
                runtime.liveness_notices += 1;
                continue;
            }
            // R-4d M3: a LOCAL send shed says NOTHING about `to`'s liveness — routing it to
            // `record_unreachable` would false-confirm a live-but-ack-stalled peer dead and trip a
            // destructive re-home. Count it and CONTINUE; NEVER touch the liveness tracker, and NEVER
            // clear liveness evidence (a shed is orthogonal to the peer's inbound stream — `record_ack`
            // still fires only on `Inbound::Wire`).
            Inbound::SendShed { .. } => {
                runtime.sends_shed += 1;
                continue;
            }
            // A peer reset is a SESSION fact. The saga runtime binds durable flows to a NODE: a
            // restarted shard is the same node and its at-least-once flows replay to it by design,
            // so nothing here changes. Counted, never fed to the liveness tracker.
            Inbound::PeerReset { .. } => {
                runtime.peer_resets += 1;
                continue;
            }
            // ★ F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (o)): a link to `node` stands again, so the
            // notices that named it count no more. A node that has nothing to say would keep them until its next word,
            // and this orchestrator would take them for a sign that its own cable is out.
            Inbound::NodeReachable { node } => {
                runtime.liveness.record_ack(*node);
                continue;
            }
        };
        if *class != MsgClass::Saga {
            continue;
        }
        // Two saga-driving inbound arms ride MsgClass::Saga to the orchestrator: the gateway's
        // SagaAck (route-swap phases) and the SOURCE's TransferAck::SourceFlushed (the pose). The
        // DEST's crossing ack is decoded-and-dropped (1d.1 — see below). Directory ops are
        // `serve_directory`'s; Saga commands / FlushSource flow OUT, never in.
        match postcard::from_bytes::<InterShardFlow>(bytes) {
            // ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): a `PromoteAck` moves only its promoter's saga.
            Ok(InterShardFlow::SagaAck(ack)) => {
                if ack_moves_its_saga(&mut runtime, &dir.0, from, &ack) {
                    deliver(
                        &mut runtime,
                        &mut dir.0,
                        &mut outbox,
                        epoch,
                        now,
                        ack.transfer(),
                        ack_to_event(ack),
                    );
                }
            }
            Ok(InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                transfer_id,
                drained_seq,
                pose,
                state,
                ..
            })) => {
                // STASH the pose BEFORE stepping the event, so an EmitCrossing reachable on this
                // same tick (once both freeze + flush have landed) reads it.
                the_record_came(&mut runtime, transfer_id, pose, state);
                deliver(
                    &mut runtime,
                    &mut dir.0,
                    &mut outbox,
                    epoch,
                    now,
                    transfer_id,
                    SagaEvent::SourceFlushed { drained_seq },
                );
            }
            // D-7d adopt-before-drop PHASE 1: the dest ADOPTED the batch (uncounted `Arriving`) → drive
            // the LIVE saga's `BatchHandoff` tail (`AwaitAdopt→AwaitRelease`, emitting `TransientRelease`
            // to the source). Routing through `deliver` (not the old read-only handler) is what keeps the
            // saga alive across the handoff so `scan_deadlines` can resolve a stranded item (D-7d kills).
            // ★ D10 (ruling PH48; wire minor 54): the acknowledgement names the copy's adopt id, which the saga keeps
            // for its promote. ★ THE SENDER'S RULE (§3.62 item 6.2; ★ CORRECTS the stage before the rules): see
            // [`adopt_for`] — only `AwaitAdopt` also takes `BatchAdopted`, so an acknowledgement in a later phase
            // stages no snapshot of an unchanged saga.
            Ok(InterShardFlow::TransferAck(TransferAck::CopyAdopted {
                transfer_id,
                adopt,
                ..
            })) => {
                if adopt_for(&mut runtime, &dir.0, &mut outbox, from, transfer_id, adopt) {
                    deliver(
                        &mut runtime,
                        &mut dir.0,
                        &mut outbox,
                        epoch,
                        now,
                        transfer_id,
                        SagaEvent::BatchAdopted,
                    );
                }
            }
            // ★ D10: the promote's proof. ★ THE PROOF'S RULES (§3.62 item 6.4; ★ CORRECTS the stage before the rules,
            // in which every proof proved the promote): see [`proof_for`]. ★ F7-1 (ruling PH60; §3.90 item 3 (c)): a
            // durable promote's answer "no copy" arms its hand-over's run ([`no_copy_arms`]) and moves nothing else.
            Ok(InterShardFlow::TransferAck(TransferAck::PromoteProof {
                transfer_id,
                step_id,
                adopt,
                outcome,
            })) => {
                let event = if no_copy_arms(&mut runtime, from, transfer_id, step_id, outcome, now)
                {
                    None
                } else {
                    proof_for(&mut runtime, &dir.0, from, transfer_id, adopt, outcome)
                };
                if let Some(event) = event {
                    deliver(
                        &mut runtime,
                        &mut dir.0,
                        &mut outbox,
                        epoch,
                        now,
                        transfer_id,
                        event,
                    );
                }
            }
            // ★ D10: the old acknowledgements name no copy, and this build never sends them: counted, never acted on.
            Ok(InterShardFlow::TransferAck(
                TransferAck::BatchAdopted { .. }
                | TransferAck::DropApplied {
                    step_id: TRANSIENT_DROP_STEP,
                    ..
                },
            )) => runtime.transient_old_acks += 1,
            // D-7d PHASES 2 AND 4: a SOURCE's `DropApplied` proof-of-apply advances the tail by the phase its step
            // proves (`drop_applied_event`): RELEASE → `AwaitRelease→AwaitPromote` (promote the dest),
            // COMPLETE → `Done`. ★ D10: phase 3 (the destination's promote) is the `PromoteProof` arm above.
            Ok(InterShardFlow::TransferAck(TransferAck::DropApplied {
                transfer_id,
                step_id,
            })) => {
                deliver(
                    &mut runtime,
                    &mut dir.0,
                    &mut outbox,
                    epoch,
                    now,
                    transfer_id,
                    drop_applied_event(step_id),
                );
            }
            // ★ F6-3 (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): THE SOURCE'S REFUSAL OF ITS FLUSH. A source
            // answers a flush whose crossing is not true any more at once (`stub::saga_arms::answer_not_true`); the
            // hand-over is cancelled where [`flush_refusal_cancels`] says so. Any other `Rejected` falls to the drop below.
            Ok(InterShardFlow::TransferAck(TransferAck::Rejected {
                transfer_id,
                step_id: FLUSH_SOURCE_STEP,
                ..
            })) => {
                if flush_refusal_cancels(&mut runtime, from, transfer_id) {
                    deliver(
                        &mut runtime,
                        &mut dir.0,
                        &mut outbox,
                        epoch,
                        now,
                        transfer_id,
                        SagaEvent::Cancel,
                    );
                }
            }
            // ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (b)): THE DESTINATION'S REFUSAL OF A LOOSE THING'S
            // BATCH. The destination cannot place the batch's thing and holds nothing of it; where
            // [`batch_refusal_keeps`] says so, the saga moves to `KeepAtSource` and tells its source to keep the thing.
            Ok(InterShardFlow::TransferAck(TransferAck::Rejected {
                transfer_id,
                step_id: TRANSIENT_BATCH_STEP,
                ..
            })) => {
                if batch_refusal_keeps(&mut runtime, &dir.0, from, transfer_id) {
                    deliver(
                        &mut runtime,
                        &mut dir.0,
                        &mut outbox,
                        epoch,
                        now,
                        transfer_id,
                        SagaEvent::DestRefused,
                    );
                }
            }
            // The DEST's crossing ack: the dest journal is the exactly-once dedup. Release is NOT
            // gated on this ack — it rides the ordered `PromoteAck` (1d.5b.1) instead. The crossing
            // ack is decoded + dropped here — never a phase transition.
            Ok(InterShardFlow::TransferAck(
                TransferAck::Accepted { .. } | TransferAck::Rejected { .. },
            )) => {}
            // Slice 3f-B: a DURABLE entity crossed a realm boundary — resolve the three heads and START a
            // crossing saga (or count the unresolved/subject-gone outcome). The subject/source/dest/session
            // all come from the directory; the id rides the WIRE fence so it matches the source latch.
            Ok(InterShardFlow::CrossingRequest(req)) => {
                handle_crossing_request(&mut runtime, &dir.0, &mut outbox, req, &retired);
            }
            // Slice 3f-C: a TRANSIENT crossed a realm boundary — resolve the dest realm and GRANT it back to
            // the transport-origin `from` (a transient has no directory owner to look up).
            // ★ D10's request proof (§3.62 item 5): a request that proves a waiting hand-over's promote gives that
            // saga its proof FIRST, so the old hand-over moves on before the new one is granted.
            Ok(InterShardFlow::TransientCrossingRequest(req)) => {
                if request_proves(&runtime, &dir.0, &req, from) {
                    deliver(
                        &mut runtime,
                        &mut dir.0,
                        &mut outbox,
                        epoch,
                        now,
                        req.stay,
                        SagaEvent::DestDropApplied,
                    );
                }
                handle_transient_crossing_request(
                    &dir.0,
                    &mut outbox,
                    &mut runtime,
                    req,
                    from,
                    &retired,
                );
            }
            // The ruler switch, slice 1: a parent asks to move its hull's EXTERIOR.
            Ok(InterShardFlow::ExteriorCrossingRequest(req)) => {
                handle_exterior_crossing_request(
                    &mut runtime,
                    &dir.0,
                    &mut outbox,
                    req,
                    from,
                    &retired,
                );
            }
            // ★ F8-10 (§3.109 part (b)): the source acknowledged the keep of a loose thing ([`keep_acknowledged`]): the
            // saga ends. Each other acknowledgement falls to the durable arm below.
            Ok(InterShardFlow::CrossingAbortedAck(ack))
                if keep_acknowledged(&runtime, from, &ack) =>
            {
                deliver(
                    &mut runtime,
                    &mut dir.0,
                    &mut outbox,
                    epoch,
                    now,
                    ack.transfer,
                    SagaEvent::SourceKept,
                );
            }
            // Slice 3f-D (Mechanism Y): the SOURCE acked a crossing-abort reply — drop the pending entry +
            // stage its persist-DELETE (both ride this tick's group-commit barrier, so a kill after the ack
            // never re-emits). `is_some()`-gated so a REDELIVERED ack (the `ReDriven` class re-sends it on
            // every re-delivered `CrossingAborted`) is an idempotent no-op — never a double-DELETE stage.
            Ok(InterShardFlow::CrossingAbortedAck(ack))
                if runtime
                    .pending_abort_replies
                    .remove(&ack.transfer)
                    .is_some() =>
            {
                runtime
                    .pending_writes
                    .push((StoreKey::AbortReply(ack.transfer).bytes(), None));
            }
            // Everything else (Ghost / Directory / Saga commands / DirectoryReply / FlushSource /
            // CrossingAborted — the orchestrator EMITS the abort reply, never consumes it) and any decode
            // failure: not a saga-driving inbound here.
            _ => {}
        }
    }
    // Slice 2a: fire the due deadlines. ★ F8-16b: behind the line of this tick, so a saga that an answer moved is not due,
    // and a computer that spoke is not dead (CA-1's guarantee too: a crate whose destination said that it took it is never
    // counted as lost with its source, also in the step in which the budget of the loss is over).
    scan_deadlines_with(
        &mut runtime,
        &mut dir.0,
        &mut outbox,
        epoch,
        now,
        &retired,
        &ended,
    );
    // ★ D2a (slice 2; the step 1 plan's §3.61): the loose sagas whose grants this tick sent start now, so this tick's
    // barrier stores them before the outbox sends the grants.
    process_loose_starts(&mut runtime, &mut dir.0, &mut outbox, epoch, now);
    // D-3 Slice 4: the expiry REAPER runs at the HEAD of the barrier — BEFORE the directory reconcile below
    // — so a revoke it makes lands in the SAME tick's `dirty` delta set and is captured by the incremental
    // reconcile + the single commit (the revoke is durable this tick as a DELETE; a reaped record never
    // resurrects on a kill-9 — the COMP-2 guarantee). It mutates the directory in RAM; the reconcile then
    // drains the delta set the mutation recorded.
    reap_lapsed_leases(&mut runtime, &mut dir.0, now, &retired, &mut outbox);
    // D-37 Slice 3: ARM the standing re-homes the reaper just enqueued — SAME tick, still inside the
    // barrier, so the armed parked saga is captured by the commit below
    // (durable this tick; on a kill-9 mid-window the RAM queue is lost but the still-dead record that no saga owns
    // makes the reaper re-detect on reboot — see `PendingReHome`). Must run AFTER the reaper (it drains what
    // the reaper enqueued) and BEFORE the reconcile (so the saga persists this tick). ★ It locks nothing (F8-16c; rule B-11).
    process_rehome_starts(&mut runtime, &mut dir.0, &mut outbox, epoch, now);
    // RLM Step 3e: the D-6 GROUP-COMMIT BARRIER was extracted to the [`commit_barrier`] system (below) so
    // the realm-lifecycle reconciler (`reconcile_realm_lifecycle`) can run BETWEEN this core and the ONE
    // fsync, staging its grant/revoke into the SAME `dir.0.dirty` set. The reaper + rehome-arm above STAY
    // here (they run before the reconcile); ONLY the drain/commit moved — the mutation phases are unchanged,
    // so persist-before-effect + the COMP-2 anti-zombie guarantees hold exactly as before.
}

/// The D-6 GROUP-COMMIT BARRIER body (RLM Step 3e extraction). Drains this tick's staged saga/go-token
/// writes (`pending_writes`), then this tick's incremental DIRECTORY deltas (`dir.dirty` — `Some` ⇒ PUT the
/// new snapshot, `None`/DELETE ⇒ the COMP-2 anti-zombie: a revoked/reaped record is deleted durably so
/// `rehydrate` can't resurrect it), then the directory's water when a revoke raised it (★ F7-3), then the
/// durable clock ceiling, then ONE `commit()`. The `dirty` set
/// accumulates across `serve_directory` + `drive_sagas_core` + `reconcile_realm_lifecycle`, so this single
/// drain — the one place with both the store and the directory — captures every change this tick.
/// `O(changes)`, not `O(directory)`: a quiescent tick stages nothing.
fn group_commit(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    store: &mut (dyn Store + Send + Sync),
    clock_res: &UniverseClockRes,
) {
    for (key, value) in std::mem::take(&mut runtime.pending_writes) {
        match value {
            Some(bytes) => store.put(&key, &bytes),
            None => store.delete(&key),
        }
    }
    for (key, change) in dir.take_dirty() {
        match change {
            Some(record) => {
                let snapshot = DirSnapshot { key, record };
                store.put(&StoreKey::Directory(key).bytes(), &encode(&snapshot));
            }
            None => store.delete(&StoreKey::Directory(key).bytes()),
        }
    }
    // ★ F7-3 (ruling PH65; the step 1 plan's §3.95 item 3 (b)): the water, in the same commit as the revoke that raised
    // it, so a restart never sees the revoke's delete without it.
    if let Some(water) = dir.take_water() {
        store.put(&StoreKey::DirectoryWater.bytes(), &encode(&water));
    }
    store.put(
        &StoreKey::Clock.bytes(),
        &encode(&(clock_res.0.epoch(), clock_res.0.confirmed_ceiling())),
    );
    store.commit();
}

/// The orchestrator's FINAL chained system (RLM Step 3e): the D-6 group-commit barrier. Runs strictly AFTER
/// `drive_sagas_core` (the reaper + rehome-arm) and `reconcile_realm_lifecycle` (the RLM grant/revoke), so
/// ONE fsync captures every state change this tick and no effect leaves the orchestrator before the state
/// authorizing it is durable (persist-before-effect). Splitting the barrier out is a MOVE of the drain/
/// commit only — the mutation order is unchanged, so the D-6 + COMP-2 guarantees are preserved exactly.
pub fn commit_barrier(
    clock_res: Res<UniverseClockRes>,
    mut dir: ResMut<DirectoryRes>,
    mut runtime: ResMut<SagaRuntimeRes>,
    mut store: ResMut<StoreRes>,
) {
    group_commit(&mut runtime, &mut dir.0, &mut *store.0, &clock_res);
}
