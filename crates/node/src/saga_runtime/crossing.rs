//! THE CROSSING: a subject's state on the wire, and the two requests that start one.
//!
//! Owns: the envelope the saga ships to the destination at or after commit, the stash that holds the
//! source's flushed pose until the FSM asks for it, and the consumers of a shard's durable and
//! transient crossing requests — each of which resolves the destination realm's owner and hands the
//! answer back.
//!
//! Does NOT own: the geometry. A shard decided that its subject left; this module never re-judges
//! that, and never asks HOW the subject moves — durable and transient differ in their commit point
//! alone (HR2).

use super::{PendingStart, SagaRuntimeRes};
use vd_core::pose::StampedPose;
use vd_core::{EntityId, EpochId, Fence, NodeId, SessionId, TransferId};
use vd_sim::directory::DirectoryCore;
use vd_sim::io::MsgClass;
use vd_sim::runtime::OutboundBox;
use vd_sim::saga::{BatchHandoffPhase, SagaCtx, SagaState};
use vd_wire::intershard::{
    CrossingRequest, ExteriorCrossingRequest, InterShardFlow, STUB_CROSSING_STEP,
    TRANSFER_SCHEMA_VERSION, TransferEnvelope, TransientCrossingGrant, TransientCrossingRequest,
    TransitionPayload, crossing_transfer_id, transient_batch_id,
};
use vd_wire::seams::directory::{DirectoryKey, DirectoryReply};

/// Build the `StubCrossing` envelope the saga ships to the dest at/after commit (1d.1). Returns
/// `None` (a no-op) for a non-Entity subject or a missing flushed pose — the pose-before-promote
/// gate makes the latter unreachable for an Entity subject. The `fence` is the post-CAS authority
/// fence (fence rule 1: the receiver rejects a stale crossing); `state` is empty (the TLV blob
/// lands at 1d.6). Monomorphic helper so the executor arm stays a branchless dispatch (HR5).
fn build_crossing(
    ctx: &SagaCtx,
    fence: Fence,
    flush_pose: Option<StampedPose>,
    flush_state: &[u8],
    epoch: EpochId,
) -> Option<InterShardFlow> {
    let entity = subject_entity(ctx)?;
    // THE POSE TRAVELS VERBATIM, carrying the SOURCE's own frame tag. The saga is a courier: it holds no
    // ephemeris and knows where no realm sits, so there is nothing here it could correctly convert.
    //
    // This line used to call `rebind_pose_to_dest(.., &IdentityFrames)`, which RELABELS: it stamped the
    // destination's frame onto the pose without moving the number. Measured on the worked example, that
    // turned "3 m from the planet's centre" into "3 m from the star's centre" purely by renaming it — and
    // because the receiver's own conversion then saw a pose already wearing its frame, it took the
    // same-frame shortcut and added nothing. The player arrived at the star. Shipping the source's tag is
    // what makes the receiver's conversion actually fire, so the parent adds its child's placement.
    let pose = flush_pose?;
    Some(InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: ctx.transfer,
        universe_epoch: epoch,
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence,
        step_id: STUB_CROSSING_STEP,
        class: ctx.class,
        payload: TransitionPayload::StubCrossing {
            entity,
            from_realm: ctx.from_realm,
            to_realm: ctx.to_realm,
            pose,
            // The blob the source flushed, verbatim: a hull's exterior, or an occupant's records (S1.9 part 2).
            state: flush_state.to_vec(),
        },
    }))
}

/// ★ THE ENTITY THAT A CROSSING'S OR A RE-HOME'S ENVELOPE NAMES (F1; the step 1 plan's §3.37 item 1): an exterior walk's
/// `Ship` key names its hull; every other subject keeps the per-entity extraction, so an occupant's path can never adopt a
/// hull. `None` for a subject that names no entity. One rule for both envelopes ([`build_crossing`] and
/// `rehome::build_rehome`).
///
/// **Example.** A hull leaves System 7 on its `Ship` key: the crossing and, when the galaxy's shard dies after the commit,
/// the re-home back to System 7 both name the hull's entity. A `Ship` key outside an exterior walk names nothing.
pub(crate) fn subject_entity(ctx: &SagaCtx) -> Option<EntityId> {
    match ctx.subject {
        DirectoryKey::Ship(entity) if ctx.exterior => Some(entity),
        other => other.transfer_subject_entity(),
    }
}

/// Stash the source's flushed pose onto its live saga, BEFORE the `SourceFlushed` event is
/// stepped — so an `EmitCrossing` reachable on the same tick reads it. A flush for an unknown /
/// GC'd saga is a stale reply: dropped (the event deliver is also a no-op).
///
/// ★ The line's words come through [`the_record_came`].
pub(crate) fn stash_flush(
    runtime: &mut SagaRuntimeRes,
    transfer: TransferId,
    pose: StampedPose,
    state: Vec<u8>,
) {
    if let Some(live) = runtime.sagas.get_mut(&transfer) {
        live.flushed_pose = Some(pose);
        live.flushed_state = state;
    }
}

/// ★ THE SOURCE'S RECORD CAME (F8-16a, rule 18): it counts while its hand-over waits for it alone, as the event does. So the
/// record that crosses and the number of the newest input in it ([`SagaState::Freezing`]) are of one flush.
///
/// **Example.** A line brings the answer of System 7's computer twice, and the second time from the next tick. The player comes to
/// the galaxy at the place where the first record left, also where the crossing is said again.
pub(crate) fn the_record_came(
    runtime: &mut SagaRuntimeRes,
    transfer: TransferId,
    pose: StampedPose,
    state: Vec<u8>,
) {
    let live = runtime.sagas.get(&transfer);
    if live.is_some_and(|live| matches!(live.state, SagaState::Freezing { .. })) {
        stash_flush(runtime, transfer, pose, state);
    }
}

/// Push the crossing to the dest if one can be built (Entity subject + a stashed pose), else a
/// LOUD no-op. Holds the Some/None branch (covered both ways by unit tests) so the executor arm
/// stays branchless (HR5). For an Entity subject the pose-before-promote gate guarantees a pose,
/// so the None arm is reached only by the non-Entity subjects the FSM proptests drive.
/// ★ An exterior walk's envelope brings its subject's head right after it (slice 2's part 2d; [`push_head_after`]).
pub(crate) fn emit_crossing(
    ctx: &SagaCtx,
    fence: Fence,
    flush_pose: Option<StampedPose>,
    flush_state: &[u8],
    epoch: EpochId,
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
) {
    match build_crossing(ctx, fence, flush_pose, flush_state, epoch) {
        Some(crossing) => {
            outbox.push_flow(ctx.dest, MsgClass::Saga, &crossing);
            push_head_after(ctx.exterior, ctx.dest, ctx.subject, dir, outbox);
        }
        None => tracing::warn!(
            transfer = ctx.transfer.0,
            "EmitCrossing skipped: non-Entity subject or no flushed pose"
        ),
    }
}

/// ★ THE HEAD RIGHT AFTER A PLACING STEP (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 2 rule 1): when
/// `push`, the directory's head of `key` (the record that the directory holds now, with no record where it holds none)
/// goes to `to` right after the step, on the step's own lane (`MsgClass::Saga`; a lane keeps its order), so the head
/// comes in the step's own delivery. The receiver decides with it a step that meets no row and no state guard there.
/// The orchestrator sends it after a hull's envelope (at the commit and at each re-send) and after each re-home; a
/// player's envelope does not need it, because the player's dot is adopted only on its own grant from the head. No
/// new data: the receiver gets the same reply when it asks. Monomorphic (HR5).
/// ★ THE GATEWAY OF A PLAYER THAT A RE-HOME MOVED gets the same head (F4; the step 1 plan's §3.77), because the commit
/// told it that the shard that then died holds the player.
///
/// **Example.** System 7 hands a hull to the galaxy. The galaxy's shard gets the hull's envelope and, right after it,
/// the hull's head, which names the galaxy's shard at the new fence, so the galaxy places the hull although it holds
/// no row of the hand-over.
pub(crate) fn push_head_after(
    push: bool,
    to: NodeId,
    key: DirectoryKey,
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
) {
    if push {
        push_head(to, key, dir, outbox);
    }
}

/// The directory's head of `key`, as it stands now, to `to` on the saga lane: the reply that `to` gets when it asks.
/// ★ The end of a hand-over whose session ended sends it too (F6-2; the executor's `end_session`).
pub(crate) fn push_head(
    to: NodeId,
    key: DirectoryKey,
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
) {
    outbox.push_flow(
        to,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key,
            record: dir.head(key),
        }),
    );
}

/// Slice 3f-B — consume a DURABLE `CrossingRequest` from a source shard's boundary detector: resolve the
/// subject's current owner, the dest realm's owner, and the client's gateway (from the `Session` head), then
/// START a durable crossing saga on the EXISTING `start_transfer` entry. The saga's `ctx.transfer` is the id
/// the SOURCE latched — `crossing_transfer_id(req.subject, req.subject_fence)` over the WIRE fence — so the
/// eventual `Demote`/abort terminal carries the exact id the source's `RequestInFlight` latch keys on.
/// `ctx.expected_fence` is the CURRENT head fence (the CAS expectation).
///
/// ★ A LATE REQUEST STARTS NOTHING (slice 2's part 2d; ruling PH49; the step 1 plan's §3.68 item 5; ★ CORRECTED: this
/// doc called a head newer than the request "by design"). A request carries the fence at which its source holds the
/// thing, and the holder's fence is the head's fence. So a head that is newer than the request says that the thing
/// moved on after it: the request is a late copy of a finished crossing, counted `crossing_request_late`, with no reply.
/// Example: a player goes from System 7 into the galaxy and comes back, and the head names System 7 at fence 3. A copy
/// of the player's first request, at fence 1, comes: it starts nothing, and the player stays whole in System 7.
/// No reply is needed here: a head never changes the fence of a player that its shard holds (`flip_grant` acts only on
/// a dot that is not granted yet), so the holder's own request always states the head's fence. A hull's holder can hold
/// an older fence, and [`handle_exterior_crossing_request`] answers it.
///
/// ★ A REQUEST THAT IS OVER STARTS NOTHING (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-10). This orchestrator aborted
/// the request's hand-over, and the source did not acknowledge that yet: the abort is on its way, and it goes again until
/// its acknowledgement comes. On one lane each request of that hand-over goes before the acknowledgement. The source hears the
/// abort, gives the thing its own push back, and asks again under its next number. So no hand-over lives whose abort is on
/// its way, and an abort never ends the hold of a second hand-over with the same number. Counted
/// `crossing_request_over`, with no reply (the abort is the reply); one lookup.
/// Example: a player leaves System 7 while System 7's cable is cut. The orchestrator gives the hand-over up, and System 7 asked
/// again before it could hear so. The old request comes with the heal, and nothing starts from it.
///
/// MONOMORPHIC (no generic body): ALL branching is the single `match` on the three head reads (NOT a
/// let-else), so each outcome — redelivered / late / over / dead destination (F1) / start / unresolved / subject-gone — is a
/// covered region (HR5). An
/// unresolved crossing is COUNTED + warned, never replied to (no saga ⇒ no abort machinery to reply
/// from); the SOURCE heals it (D-WORLD-2): its armed ttl re-drive re-presents the SAME id (absorbed
/// by the `contains_key` guard if a dup DID start), and on budget exhaustion it aborts locally,
/// clearing its own latch — so this arm is a bounded retry window, not a strand.
pub(crate) fn handle_crossing_request(
    runtime: &mut SagaRuntimeRes,
    dir: &DirectoryCore,
    _outbox: &mut OutboundBox,
    req: CrossingRequest,
    retired: &dyn Fn(NodeId) -> bool,
) {
    // The id the source latched — derived from the WIRE fence (`req.subject_fence`) + the source's
    // per-attempt counter (`req.attempt`), NOT the head fence, so a terminal carrying it matches the source
    // latch, and a post-abort re-cross's fresh attempt gets a distinct id (H2).
    let transfer = crossing_transfer_id(req.subject, req.subject_fence, req.attempt);
    match (
        dir.head(req.subject),
        dir.head(DirectoryKey::Realm(req.to_realm)),
        dir.head(DirectoryKey::Session(req.session)),
    ) {
        // REDELIVERY GUARD (mirrors `process_starts`' `contains_key`): a re-delivered request for a crossing
        // whose saga is ALREADY live is absorbed — no second enqueue, no re-count — so `crossings_started`
        // reflects DISTINCT started sagas, not requests seen. The source re-drives the request every tick the
        // entity stays over the boundary (`ReDriven`), so this arm is the common steady-state case.
        (Some(_subj), Some(_dest_rec), Some(_sess_rec))
            if runtime.sagas.contains_key(&transfer) => {}
        // ★ A LATE REQUEST (the doc above): the thing moved on after it. Counted only.
        (Some(subj), _, _) if req.subject_fence.is_stale_against(subj.fence) => {
            runtime.crossing_request_late += 1;
        }
        // ★ A REQUEST THAT IS OVER (the doc above): the abort of its hand-over is on its way to the source. Counted only.
        (Some(_), _, _) if runtime.pending_abort_replies.contains_key(&transfer) => {
            runtime.crossing_request_over += 1;
        }
        // ★ NO CROSSING STARTS TOWARD A DEAD SHARD (F1; the step 1 plan's §3.37 item 4): the destination realm's owner
        // is latched dead (a failed delivery set the latch; its next message clears it) ★ or gone for good by the
        // launcher's word (F8-14c). Counted only, no reply and no log line a request (many things can stand at a dead
        // realm's edge, PH35): the source re-drives the same request as for a destination with no head, and the thing
        // stays whole at its source.
        (Some(_subj), Some(dest_rec), Some(_sess_rec))
            if runtime.reads_gone(dest_rec.authority.node(), retired) =>
        {
            runtime.crossing_dest_dead += 1;
        }
        (Some(subj), Some(dest_rec), Some(sess_rec)) => {
            let ctx = SagaCtx {
                transfer,
                session: req.session,
                subject: req.subject,
                // The CURRENT head fence is the CAS expectation (the id keeps the wire fence).
                expected_fence: subj.fence,
                source: subj.authority.node(),
                dest: dest_rec.authority.node(),
                class: vd_core::entity_kind::DurabilityClass::Durable,
                needs_provision: false,
                from_realm: req.from_realm,
                to_realm: req.to_realm,
                // Thread the request's `to_parent` VERBATIM — a ★DEAD wire field kept for shape only
                // (its consumer `rebind_pose_to_dest` is deleted, D-PLACE-1; the dest forms an Area
                // frame from its own roster at adopt). Flag-day removal ledgered D-WIRE-1.
                to_parent: req.to_parent,
                exterior: false,
            };
            let gateway = sess_rec.authority.node();
            // Stage A (rehome_one_mechanism §4u): the request→saga binding line. The FLUSH runs on
            // `flush_source_node` — the subject's CURRENT directory head — not on the shard whose scan
            // fired the request (`from_realm`). When those part company, the flush ships a different
            // realm's frame; this line beside the per-node HAND-OFF lines makes that visible per saga.
            tracing::info!(
                transfer = ?ctx.transfer,
                subject = ?req.subject,
                from_realm = ?req.from_realm,
                to_realm = ?req.to_realm,
                attempt = req.attempt,
                flush_source_node = ?ctx.source,
                dest_node = ?ctx.dest,
                expected_fence = ?ctx.expected_fence,
                "CROSSING SAGA STARTED",
            );
            runtime.start_transfer(ctx, gateway);
            runtime.crossings_started += 1;
        }
        // The subject owner is known but the dest realm OR the session route is unresolved: no saga can start
        // this tick. COUNTED only — no saga exists, so there is no abort machinery to reply from; the
        // SOURCE heals the drop (D-WORLD-2): its armed ttl re-drive re-presents this same request a
        // budgeted number of times, then aborts locally and clears its own latch.
        (Some(subj), _, _) => {
            runtime.crossing_unresolved += 1;
            // Stage A: the unresolved drop (§4u refutation 6 — a permanent strand before the D-WORLD-2
            // cure armed the source re-drive/exhaustion). Still WARN, never silent: a run of these is
            // an unhosted/unresolvable realm being retried, and the source's exhaustion abort is the
            // matching "CROSSING EXHAUSTED" line in its shard log.
            tracing::warn!(
                transfer = ?transfer,
                subject = ?req.subject,
                from_realm = ?req.from_realm,
                to_realm = ?req.to_realm,
                dest_head_missing = dir.head(DirectoryKey::Realm(req.to_realm)).is_none(),
                session_head_missing = dir.head(DirectoryKey::Session(req.session)).is_none(),
                source_node = ?subj.authority.node(),
                "CROSSING UNRESOLVED: dropped with no reply — the source ttl re-drive owns the retry",
            );
        }
        // No directory owner for the subject at all (authority already moved/revoked): a counted drop.
        (None, _, _) => runtime.crossing_subject_gone += 1,
    }
}

/// Slice 3f-C — consume a TRANSIENT `TransientCrossingRequest`: resolve the dest realm's owner and GRANT it
/// back to the transport-origin `from`. A transient is NOT a directory `OwnerRecord` (burst isolation — HR2),
/// so `from` (the connection the request arrived on) is the ONLY authoritative reply address; there is no
/// owner lookup for the source. ★ The `batch` id is `transient_batch_id(req.subject, req.from_realm,
/// req.src_realm_fence, req.stay)` (D-PHYS-1 (jjj)'s cure, ruling PH46; the step 1 plan's §3.56 item 2) —
/// deterministic per STAY, so a redelivered request of one stay re-grants the SAME batch (absorbed at the
/// source's `on_transient_crossing_grant` no-op), and the next stay of the same thing takes its own id (it was
/// one id per subject and fence: every hand-over of one thing between realms at one fence shared it). The grant is
/// `ReDriven` (the source re-requests) ⇒ plain `push_flow` (Ephemeral), never `Retained`. D-43 #9: a new hand-over
/// ALSO starts the `BatchHandoff` saga (keyed on the same `batch`), so the destination's acknowledgement lands on a
/// live `AwaitAdopt`.
///
/// NO DOUBLE-EMIT: the source emits its batch on the GRANT (the `Held→Crossing` flip in
/// `on_transient_crossing_grant`), NOT on the orchestrator-local go-token (`IssueTransientGo` is wire-silent), so a
/// saga that starts at grant time is invisible to the source. The saga takes no directory lock, so a debris burst stays
/// burst-isolated.
///
/// ★ THE ECHO: ONE ID, ONE DESTINATION (slice 2's part 2f; D6 and D-PHYS-1 (kkk); the step 1 plan's §3.73 item 4).
/// Where a hand-over of that id is live, or an earlier request of this tick started one, the grant is that hand-over's
/// own: its node, its realm, its realm's fence. The realm that the later request names is not read: the thing's next
/// stay asks for it under its own id. Before, each request resolved its own destination, so two grants of one id could
/// name two shards; the thing left by the first grant, the acknowledgement came from the other shard, and the saga
/// refused it. Example: a crate in the galaxy stands where System 7 and System 8 are both near its edge. Its first
/// request names System 7 and its second one System 8; both grants name System 7.
///
/// ★ NO LOOSE HAND-OVER STARTS TOWARD A DEAD SHARD (part 2f; §3.73 item 5), as for an occupant and a hull (F1): the
/// destination's owner is latched dead, so no grant goes out and no saga starts, and a live hand-over toward it gets no
/// second grant. Counted only (`crossing_dest_dead`), no reply: the source asks again while the thing is outside, and
/// the thing stays whole there. Before, the thing left toward the dead shard, and the abandon then destroyed it at its
/// living source. Example: the galaxy's shard is dead and a crate flies out of System 7. The crate stays in System 7
/// until the galaxy's shard speaks again, then it crosses.
///
/// ★ A REQUEST STARTS A HAND-OVER ONLY FROM THE COMPUTER THAT HOLDS THE THING'S REALM (F8-16c; ruling PH83; the step 1
/// plan's §3.125, rule B-9), as a hull's request does: the directory names `from` as the holder of the realm that the
/// request says the thing leaves, at no newer fence than the request's ([`holds_its_realm`]). A loose thing's authority is
/// that lease. Counted only (`transient_request_unattested`), no reply: a holder asks again at its own fence. Example:
/// System 7's computer was cut off, and another computer runs System 7 now. The old computer's requests come behind the
/// heal and start nothing.
///
/// ★ ONE THING, ONE OPEN HAND-OVER BETWEEN TWO COMPUTERS (F8-16c; rule B-9): no new hand-over starts toward a computer that
/// can still hold an older copy of the thing, because a live hand-over of the thing left from there. Counted only
/// (`transient_request_waits`), no reply: the thing stays whole where it is, and its shard asks again. Such a hand-over ends
/// at that computer's own word. Before, the thing came back and met its old copy, and the word that ends the old copy took
/// the thing with it. One range read of the index; no walk. Example: a crate went from System 7 into the galaxy while System
/// 7's cable was broken, and it flies back just behind the heal. It waits some ticks, until System 7's old copy is gone.
///
/// ★ A HAND-OVER THAT ONLY WAITS FOR ITS SOURCE'S KEEP GRANTS NOTHING (F8-16c; rule B-9): it takes the thing nowhere, so no
/// request of its id gets a grant, counted as over (`crossing_request_over`), with no reply (the keep is the reply). Behind the
/// keep the thing asks by its new stay. Example: a crate asked twelve times to leave System 7 while System 7's cable was out;
/// behind the heal it goes by its next request.
///
/// MONOMORPHIC (no generic body): every branch is HR5-covered.
pub(crate) fn handle_transient_crossing_request(
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
    runtime: &mut SagaRuntimeRes,
    req: TransientCrossingRequest,
    from: NodeId,
    retired: &dyn Fn(NodeId) -> bool,
) {
    // ★ One id for each hand-over: minted from the stay that the request carries (PH46). This is the one product site
    // of a loose thing's batch id; the source derives the same id to tell its own stay's grant from another's.
    let batch = transient_batch_id(req.subject, req.from_realm, req.src_realm_fence, req.stay);
    // ★ The echo: the hand-over of that id that lives, or that an earlier request of this tick started. Two lookups.
    let running = runtime.sagas.get(&batch);
    // ★ F8-16c (rule B-9): one that only waits for its source's keep grants nothing (the doc above).
    if running.is_some_and(|saga| only_keeps(saga.state)) {
        runtime.crossing_request_over += 1;
        return;
    }
    let live = running
        .map(|saga| saga.ctx)
        .or_else(|| runtime.loose_starts.get(&batch).map(|start| start.ctx));
    let is_new = live.is_none();
    // ★ F8-16c (rule B-9): a new hand-over comes from the holder of its realm (the doc above).
    if is_new & !holds_its_realm(dir, &req, from) {
        runtime.transient_request_unattested += 1;
        return;
    }
    let Some(ctx) = live.or_else(|| loose_ctx(dir, req, batch, from)) else {
        // Unresolved dest realm: emit nothing (the source re-requests; the grant is idempotent, so a later-resolving
        // realm still grants). Counted only.
        runtime.transient_dest_unresolved += 1;
        return;
    };
    // ★ No loose hand-over toward a dead shard (the doc above).
    if runtime.reads_gone(ctx.dest, retired) {
        runtime.crossing_dest_dead += 1;
        return;
    }
    // ★ F8-16c (rule B-9): and never toward a computer that can still hold the thing's old copy (the doc above).
    let meets_an_old_copy = runtime
        .sagas
        .of_thing(ctx.subject)
        .any(|older| older.ctx.source == ctx.dest);
    if is_new & meets_an_old_copy {
        runtime.transient_request_waits += 1;
        return;
    }
    // The grant is read from the hand-over's own record alone, so each grant of one id is the same grant.
    outbox.push_flow(
        from,
        MsgClass::Saga,
        &InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
            subject: ctx.subject,
            dest: ctx.dest,
            to_realm: ctx.to_realm,
            dst_realm_fence: ctx.expected_fence,
            batch: ctx.transfer,
            to_parent: ctx.to_parent,
        }),
    );
    runtime.transient_crossings_granted += 1;
    if is_new {
        // The `gateway` slot is INERT for a Transient (never read, never rendered by `views`): the in-scope `from`
        // stands in it rather than a made-up node. `process_loose_starts` starts the saga in this tick (D2a).
        runtime
            .loose_starts
            .insert(batch, PendingStart { ctx, gateway: from });
    }
}

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): whether a loose hand-over in `state` took its thing nowhere and
/// waits only for its source to say so. Monomorphic (HR5).
fn only_keeps(state: SagaState) -> bool {
    matches!(
        state,
        SagaState::BatchHandoff {
            phase: BatchHandoffPhase::KeepAtSource,
            ..
        }
    )
}

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): whether `from` holds the realm that the thing of `req` leaves:
/// the directory names it, at no newer fence than the request's (the fence discipline: a loose thing's authority is its
/// realm's lease). Monomorphic (HR5).
fn holds_its_realm(dir: &DirectoryCore, req: &TransientCrossingRequest, from: NodeId) -> bool {
    dir.head(DirectoryKey::Realm(req.from_realm))
        .is_some_and(|rec| {
            (rec.authority.node() == from) & !req.src_realm_fence.is_stale_against(rec.fence)
        })
}

/// The record of a new loose hand-over `batch` (D-43 #9): the HR2/HR3 twin of the durable start, with
/// `class: Transient` and no session. `None` where the destination realm has no head. Monomorphic (HR5).
fn loose_ctx(
    dir: &DirectoryCore,
    req: TransientCrossingRequest,
    batch: TransferId,
    from: NodeId,
) -> Option<SagaCtx> {
    let rec = dir.head(DirectoryKey::Realm(req.to_realm))?;
    Some(SagaCtx {
        transfer: batch,
        // INERT — the transient short-path never reads `ctx.session` (no gateway route-swap).
        session: SessionId::NONE,
        // ★ THE THING'S OWN KEY (D10 and D5; ruling PH48; the step 1 plan's §3.62 item 1.4; it was the destination
        // realm's key, never read): the re-solicit names the thing by it, and a request proves the promote by it
        // (item 5). Still never a CAS/lock key — a transient never enters the directory (`locks_directory_key` is
        // false), and the dead-node resolutions read no subject.
        subject: req.subject,
        // The dest realm-lease fence the batched go-token commits at.
        expected_fence: rec.fence,
        // The transport-origin connection = the source shard.
        source: from,
        dest: rec.authority.node(),
        class: vd_core::entity_kind::DurabilityClass::Transient,
        needs_provision: false,
        from_realm: req.from_realm,
        to_realm: req.to_realm,
        // ★DEAD wire field (D-WIRE-1), carried from the request, so a second grant of this hand-over is its first one,
        // byte for byte (the echo). No production code reads it.
        to_parent: req.to_parent,
        exterior: false,
    })
}

/// ★ THE EXTERIOR CROSSING REQUEST (the ruler switch, slice 1; owner-approved 2026-09-03): a parent's
/// swept verdict moved its hull out of its bound or into a sibling, and it asks for the hull's
/// EXTERIOR — the `Ship` key that says who authors its placement — to move to the destination's shard.
/// Two heads, not three: the subject's (it must be held by the SENDER, or the request is unattested
/// and counted) and the destination realm's. No session: an exterior has no client input to cut.
/// A destination that is not running yet answers no head, and the source's ttl re-drive owns the
/// retry — the hull keeps flying in its old parent until the destination boots. A destination whose
/// owner is latched dead starts nothing either (F1), counted `crossing_dest_dead`.
///
/// ★ A LATE REQUEST STARTS NOTHING (slice 2's part 2d; the step 1 plan's §3.68 item 5), as for an occupant
/// ([`handle_crossing_request`]). The sender's check does not see it where the hull came back. Example: the galaxy
/// asked for the hull at fence 2, the hull went into System 7 and came back into the galaxy at fence 4; a copy of the
/// galaxy's first request comes from the hull's true holder, and it starts nothing.
///
/// ★ ITS SENDER GETS THE HULL'S HEAD (★ ADDED after a review of 2d; the step 1 plan's §3.70 item 8): the sender holds the
/// hull (the check before this one), and it can hold it at an older fence, because its lease takes the fence of each
/// head that names it, and a second copy of an older head lowers it. It never asks for the head of a hull that it
/// holds, so without this answer each of its requests would be late, and the hull could not leave it. The head names
/// the sender, so the lease takes the head's own fence, and the sender's next attempt crosses. A parent that holds the
/// true fence changes nothing at it. Example: System 7 holds a hull at fence 3; an old head at fence 1 comes again, and
/// the hull flies out. System 7's first attempt states fence 1: it is refused, and the head at fence 3 goes back. The
/// next attempt states fence 3, and the hull goes into the galaxy.
///
/// ★ A REQUEST THAT IS OVER STARTS NOTHING (F8-16c, rule B-10), as for an occupant ([`handle_crossing_request`]). Example: a ship
/// leaves System 7 behind a cut cable; System 7's old request comes with the heal, behind the abort of its hand-over. The
/// ship keeps its engine in System 7, and System 7's next request takes it into the galaxy.
pub(crate) fn handle_exterior_crossing_request(
    runtime: &mut SagaRuntimeRes,
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
    req: ExteriorCrossingRequest,
    from: NodeId,
    retired: &dyn Fn(NodeId) -> bool,
) {
    let transfer = crossing_transfer_id(req.subject, req.subject_fence, req.attempt);
    match (
        dir.head(req.subject),
        dir.head(DirectoryKey::Realm(req.to_realm)),
    ) {
        (Some(_), Some(_)) if runtime.sagas.contains_key(&transfer) => {}
        (Some(subj), _) if subj.authority.node() != from => {
            runtime.exterior_request_unattested += 1;
            tracing::warn!(
                transfer = ?transfer,
                subject = ?req.subject,
                holder = ?subj.authority.node(),
                sender = ?from,
                "EXTERIOR CROSSING UNATTESTED: the sender does not hold the exterior — dropped",
            );
        }
        // ★ A LATE REQUEST (the doc above): the hull moved on after it, or its holder's lease is older than the head.
        // Counted, and the holder gets the hull's head.
        (Some(subj), _) if req.subject_fence.is_stale_against(subj.fence) => {
            runtime.crossing_request_late += 1;
            push_head(from, req.subject, dir, outbox);
        }
        // ★ A REQUEST THAT IS OVER (the doc above): the abort of its hand-over is on its way to the source. Counted only.
        (Some(_), _) if runtime.pending_abort_replies.contains_key(&transfer) => {
            runtime.crossing_request_over += 1;
        }
        // ★ NO CROSSING STARTS TOWARD A DEAD SHARD (F1; the step 1 plan's §3.37 item 4), as for an occupant: the hull
        // keeps flying in its old parent, which re-drives the request until the destination's realm has a live owner.
        (Some(_), Some(dest_rec)) if runtime.reads_gone(dest_rec.authority.node(), retired) => {
            runtime.crossing_dest_dead += 1;
        }
        (Some(subj), Some(dest_rec)) => {
            let ctx = SagaCtx {
                transfer,
                session: SessionId::NONE,
                subject: req.subject,
                expected_fence: subj.fence,
                source: subj.authority.node(),
                dest: dest_rec.authority.node(),
                class: vd_core::entity_kind::DurabilityClass::Durable,
                exterior: true,
                needs_provision: false,
                from_realm: req.from_realm,
                to_realm: req.to_realm,
                to_parent: None,
            };
            tracing::info!(
                transfer = ?ctx.transfer,
                subject = ?req.subject,
                from_realm = ?req.from_realm,
                to_realm = ?req.to_realm,
                attempt = req.attempt,
                source_node = ?ctx.source,
                dest_node = ?ctx.dest,
                expected_fence = ?ctx.expected_fence,
                "EXTERIOR CROSSING SAGA STARTED",
            );
            // No gateway takes part; the walk sends nothing there. The source node stands in the slot.
            runtime.start_transfer(ctx, from);
            runtime.exterior_crossings_started += 1;
        }
        (Some(_), None) => {
            runtime.crossing_unresolved += 1;
            tracing::warn!(
                transfer = ?transfer,
                subject = ?req.subject,
                to_realm = ?req.to_realm,
                "EXTERIOR CROSSING UNRESOLVED: the destination has no head yet — the source re-drives",
            );
        }
        (None, _) => runtime.crossing_subject_gone += 1,
    }
}
