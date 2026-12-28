//! THE TIMEOUT PRODUCER: what a stalled phase turns into.
//!
//! Owns: the per-phase deadline, the dead-aware variant that shortens a wait once a participant is
//! confirmed gone rather than merely slow, and the per-tick scan that injects the timeout event into
//! every saga past its budget.
//!
//! Does NOT own: what a timeout MEANS. The event goes into the pure FSM and the FSM decides whether
//! this phase compensates, retries or aborts — which is why a stalled transfer can never be stranded
//! by a missing arm here.

use super::{
    BatchGo, Deaths, HeldBy, NoCopyRun, PendingAbortReply, SagaRuntimeRes, StoreKey, deliver,
    goes_on_with_its_realm, note_go, rehome_event_for, rehome_transfer_id, select_rehome_target,
};
use vd_core::{EpochId, Fence, NodeId, SessionId, TransferId, UniverseTick};
use vd_sim::capability::CapRequest;
use vd_sim::directory::DirectoryCore;
use vd_sim::io::MsgClass;
use vd_sim::runtime::OutboundBox;
use vd_sim::saga::{self, SagaCtx, SagaEvent, SagaState, SagaTuning};
use vd_wire::intershard::{InterShardFlow, TRANSIENT_RELEASE_STEP};
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};

/// The deadline a saga's CURRENT phase fires its `Timeout` at (Slice 2a). Pre-freeze/freeze/aborting
/// phases use the LARGE `abort_deadline_ticks` (their Timeout is DESTRUCTIVE — an abort — or re-drives
/// a compensator on the same slow latency profile); committing/post-commit phases use the small
/// `redrive_deadline_ticks` (a cheap idempotent re-drive that may fire "early" at zero correctness
/// cost); terminal phases return `u64::MAX` (never fire). A straight monomorphic match — the ONLY
/// per-phase logic, hoisted out of the phase-agnostic producer scan (HR3).
#[must_use]
pub(crate) fn deadline_for(state: &SagaState, tuning: &SagaTuning) -> u64 {
    match state {
        SagaState::AwaitProvision
        | SagaState::Preparing
        | SagaState::Cutting
        | SagaState::Freezing { .. }
        | SagaState::Aborting { .. } => tuning.abort_deadline_ticks,
        SagaState::CommittingCas { .. }
        | SagaState::BatchCommitting { .. }
        | SagaState::BatchHandoff { .. }
        | SagaState::Swapping { .. }
        | SagaState::Demoting { .. }
        | SagaState::Promoting { .. }
        // D-37: a CAS-in-flight state like CommittingCas. In-process the re-home CAS feedback is
        // synchronous (run_to_quiescence resolves CasWon/CasLost before the tick ends), so a saga never
        // PERSISTS in ReHoming and this deadline is not consulted at runtime; the redrive value is the
        // consistent CAS-in-flight choice (and the D-32 async-routed CAS re-drive home, if it ever persists).
        | SagaState::ReHoming { .. }
        // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A): the re-home of a run of answers in its commit (a
        // CAS-in-flight state, as `ReHoming`), and its wait for the first destination's answer to the order to demote
        // (a cheap re-drive of the order, as `Demoting`).
        | SagaState::ReHomingAfterDemote { .. }
        | SagaState::ReHomeDemoting { .. }
        | SagaState::Releasing { .. } => tuning.redrive_deadline_ticks,
        SagaState::Done { .. } | SagaState::Aborted { .. } => u64::MAX,
    }
}

/// The dead-aware deadline event for a due saga (D-7d transient hand-off + D-3 liveness discriminator +
/// D-37 durable re-home), hoisted out of [`scan_deadlines`] so the scan stays a branchless dispatch and
/// every branch is covered in ONE monomorphic place (HR5). A re-drive toward a LATCHED-DEAD participant
/// (`is_latched_dead` — the evidence-gated run, NOT a single blip; ★ F8-1, ruling PH59, the step 1 plan's §3.89: the
/// latch, past D-3's reassign horizon of the death, never the freshness-gated pulse) becomes a RESOLUTION instead of
/// looping at a corpse forever; a healthy slow peer (no kill ⇒ no NodeUnreachable run ⇒ never confirmed)
/// only ever re-drives via plain `Timeout`. SOURCE-dead is the cheap NON-destructive path (self-promote
/// the already-committed dest/batch — the demote toward the corpse is moot, its claim excluded by the
/// dead-aware oracle). DEST-dead is the DESTRUCTIVE budget gate: resolve only after `abort_deadline_ticks`
/// measured from `dead_observed_since` (the CSCALE-1 cure — a recoverable blip that clears in time never
/// resolves a healthy dest); `dead_observed_since` is the per-saga budget anchor, NOT `since` (which
/// re-armed to `now`), so the budget accrues across re-drives rather than resetting every fire.
/// R-6d3c — the DESTRUCTIVE-resolution budget elapsed for `node`, keyed by the confirmed-dead
/// PARTICIPANT so a CAUSE-SWITCH re-anchors. A single per-saga `Option<(NodeId, UniverseTick)>` times
/// "how long has THIS participant been observed dead"; if the anchor is unset OR held by a DIFFERENT node
/// (the dest was confirmed dead, then RECOVERED, then the source was confirmed dead) it RE-ANCHORS to
/// `now` — so the new participant's `abort_deadline_ticks` budget is never measured from the OTHER
/// participant's stale first-dead observation (the shared-anchor regression the R-6d3c review caught: a
/// destructive source resolution would otherwise fire before its own budget elapsed). Monomorphic — the
/// re-anchor branch is covered ONCE here so both call sites stay branchless (HR5).
pub(crate) fn dead_budget_elapsed(
    anchor: &mut Option<(NodeId, UniverseTick)>,
    node: NodeId,
    now: UniverseTick,
) -> u64 {
    let observed = match *anchor {
        Some((n, t)) if n == node => t,
        _ => {
            *anchor = Some((node, now));
            now
        }
    };
    now.0.saturating_sub(observed.0)
}

/// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): THE END OF ITS SESSION AT A HAND-OVER'S DEADLINE. A hand-over that
/// names a session, in a state that [`saga::ends_with_session`] names, takes [`SagaEvent::SessionEnded`] in place of its
/// deadline `event` where the directory holds no head of that session (the client logged out, or the reaper revoked the
/// lease of its gateway): no gateway answers its walk again, and a log-out ends the thing's stay. Else `event` stands.
/// One directory read for each deadline of such a hand-over, never a walk; no read for any other hand-over. Monomorphic
/// (HR5): each operand's two outcomes are covered by the gates.
///
/// **Example.** A player logs out 5 ticks after the galaxy's shard died, while its hand-over waits in the promote. At
/// the hand-over's next deadline the directory holds no head of the player's session, and the hand-over ends: the
/// player's record goes, and no shard keeps its body.
pub(crate) fn session_event(
    state: &SagaState,
    ctx: &SagaCtx,
    dir: &DirectoryCore,
    event: SagaEvent,
) -> SagaEvent {
    let asks = (ctx.session != SessionId::NONE) & saga::ends_with_session(state);
    if asks && dir.head(DirectoryKey::Session(ctx.session)).is_none() {
        SagaEvent::SessionEnded
    } else {
        event
    }
}

/// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (c)): whether a hand-over in `state` waits for its first
/// destination's promote: `Promoting` with no re-home, its promote acknowledged or not. Only there an answer "no copy"
/// arms the run ([`no_copy_arms`](super::no_copy_arms)), and only there the run acts ([`no_copy_event`]).
#[must_use]
pub(crate) fn waits_for_its_promote(state: &SagaState) -> bool {
    matches!(
        state,
        SagaState::Promoting {
            rehome_target: None,
            ..
        }
    )
}

/// ★ F7-1, THE RUN OF "NO COPY" ANSWERS AT A DEADLINE (ruling PH60; the step 1 plan's §3.90 item 3 (c)): the event of a
/// hand-over's deadline after F8-1's rules gave `event`, and before F6-2's session rule. The run acts only where the
/// hand-over waits for its promote ([`waits_for_its_promote`]) and F8-1's rules gave a plain re-drive (`Timeout`; a
/// latched death past the horizon takes its own event). There:
/// - no answer since the deadline before: the run ends (a silent destination is never read as a refusal: it can hold
///   the thing behind a cut);
/// - an answer since the deadline before, the run as old as `budget` (`abort_deadline_ticks`), and a live owner of the
///   realm of the flushed place (`target`, from [`select_rehome_target`](super::select_rehome_target)): the event is
///   `ReHomeAfterDemote { target }` (★ F8-11, ruling PH80, the step 1 plan's §3.110 part A: the target adopts only when
///   the first destination is fenced; before F8-11 `ReHomeTo`, which adopts at the re-home's commit), and the run ends;
/// - an answer since the deadline before and no target: the re-drive, and the run goes on (no re-home that a receiver
///   must refuse);
/// - else: the re-drive.
///
/// Anywhere else the run ends and `event` stands. Each deadline takes the answers as read. Monomorphic (HR5): each
/// operand's outcomes are covered by the helpers' table.
///
/// **Example.** The galaxy answers "no copy" to a player's promote at ticks 9, 17, 25 and 33 after the hand-over was
/// stored. The deadlines at ticks 16, 24 and 32 re-drive (the run 7, 15 and 23 ticks old); the deadline at tick 40
/// re-homes the player to System 7 (31 ticks old, past the budget of 24). If System 7's realm has no live holder then,
/// the hand-over re-drives until the deadline after its holder comes.
#[must_use]
pub(crate) fn no_copy_event(
    run: &mut NoCopyRun,
    state: &SagaState,
    event: SagaEvent,
    now: UniverseTick,
    budget: u64,
    target: Option<NodeId>,
) -> SagaEvent {
    let goes_on = run.fresh & waits_for_its_promote(state) & (event == SagaEvent::Timeout);
    run.fresh = false;
    run.since = run.since.filter(|_| goes_on);
    let ripe = run
        .since
        .is_some_and(|since| now.0.saturating_sub(since.0) >= budget);
    match target.filter(|_| ripe) {
        Some(target) => {
            run.since = None;
            SagaEvent::ReHomeAfterDemote { target }
        }
        None => event,
    }
}

/// ★ F7-1 PART (d), THE OVERTAKEN END (ruling PH60; the step 1 plan's §3.90 item 3 (d)): the event of a hand-over's
/// deadline after every other rule gave `event`. Where the hand-over waits in `Promoting` with its promote acknowledged
/// and the directory's head of its thing (`head`, the head's fence) names a fence newer than the hand-over's own, a later
/// hand-over of the thing committed: the fence moves only by a hand-over of the thing (its commit, its re-home, or an
/// abort that races a commit), and a hand-over's own re-home moves its own fence with it. So this one may wait for a
/// delivery that never comes: the event is [`SagaEvent::Overtaken`] (★ F6-5: the end is a release, with the head
/// first), whatever the rules before gave, because each of their acts belongs to the later hand-over now. Else `event`
/// stands. No new read: the scan reads the head for D-37's rules already. Monomorphic (HR5): each operand's outcomes are
/// covered by the gates and the helper's table.
///
/// ★ F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (b)): WHERE THE SESSION ENDED, THE SESSION'S END STANDS. A release
/// needs the gateway's session: the gateway drops each command of a session that it does not hold and acknowledges
/// nothing. So the session's end ends the hand-over as a log-out ends; its revoke at its own fence is refused where the
/// record moved on, so nothing else goes.
///
/// **Example.** A player re-homed to System 7 at fence 3 crosses into the galaxy again, and that hand-over commits at
/// fence 4. At the older hand-over's next deadline the head names fence 4, so the event is `Overtaken`. Where the player
/// logged out before that deadline, the event is the session's end.
#[must_use]
pub(crate) fn overtaken_event(
    state: &SagaState,
    head: Option<Fence>,
    event: SagaEvent,
) -> SagaEvent {
    let acknowledged_at = match *state {
        SagaState::Promoting {
            new_fence,
            promote_acked: true,
            ..
        } => Some(new_fence),
        _ => None,
    };
    let overtaken = acknowledged_at
        .zip(head)
        .is_some_and(|(own, head)| own.is_stale_against(head));
    let session_ended = event == SagaEvent::SessionEnded;
    if overtaken & !session_ended {
        SagaEvent::Overtaken
    } else {
        event
    }
}

/// ★ THE MARK OF A LOST THING AT ITS DEADLINE (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-11). The reaper takes each
/// player of a silent computer for lost and marks it with a standing re-home
/// ([`process_rehome_starts`](super::process_rehome_starts)), which waits for the player's saved record (D-37's Slice 4, P7). The
/// player is not lost, and the event is [`SagaEvent::NotLost`]:
/// - where its record went (a log-out);
/// - where its record stands at another fence (a hand-over took it on);
/// - where its lease runs again: only the computer that holds a player renews the player's lease.
///
/// A computer that starts again under the same number holds nothing and renews nothing, so its players' marks stay. The mark is
/// named by its own number: a crossing's re-home can rest in the same state, and that one is no mark. No new read: the scan reads
/// the record for D-37's rules already.
///
/// **Example.** The cable between System 7's computer and the orchestrator is out for eight seconds. At seven the reaper marks
/// each player of System 7. Then the cable is whole again, System 7 renews its players' leases, and their marks go.
#[must_use]
pub(crate) fn mark_event(
    state: &SagaState,
    ctx: &SagaCtx,
    head: Option<OwnerRecord>,
    now: UniverseTick,
    event: SagaEvent,
) -> SagaEvent {
    let marked_at = match *state {
        SagaState::ReHoming { prev_fence, .. } => Some(prev_fence),
        _ => None,
    };
    let mark = marked_at.filter(|fence| ctx.transfer == rehome_transfer_id(ctx.subject, *fence));
    let is_lost = |fence: Fence| {
        head.is_some_and(|record| (record.fence == fence) & (record.lease_expires < now))
    };
    if mark.is_some_and(|fence| !is_lost(fence)) {
        SagaEvent::NotLost
    } else {
        event
    }
}

/// THE Slice 2a TIMEOUT PRODUCER (the R1 cure): inject `SagaEvent::Timeout` into every live saga whose
/// `now - since` reached its phase deadline, so a lost saga-ack RE-DRIVES (post-commit) or ABORTS
/// (pre-freeze) instead of PARKING forever. Phase-agnostic — ONE scan, ONE injected event; the FSM's
/// existing per-phase Timeout arms do all the work. `since` is REFRESHED on fire (BEFORE delivery), so
/// a still-stale saga re-fires at most once per its deadline window, never every tick (no storm).
/// O(live sagas)/tick — matches the existing `views()`/`active_transfers()` scans; a deadline-ordered
/// structure (pop only the due) is a P3/MMO-scale optimization, not built now.
///
/// The scan with no launcher's word (the tests): no node is retired by a launcher. The orchestrator's tick calls
/// [`scan_deadlines_with`] with its launcher.
#[cfg(test)]
pub(crate) fn scan_deadlines(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    outbox: &mut OutboundBox,
    epoch: EpochId,
    now: UniverseTick,
) {
    let nobody = |_node: NodeId| false;
    scan_deadlines_with(runtime, dir, outbox, epoch, now, &nobody, &nobody);
}

/// [`scan_deadlines`] with the launcher's words: `retired` states each node that the launcher minted and that is gone for
/// good (its process ended, or its stop is ordered), `ended` each one of them whose process ended. ★ F8-2 PART (c)
/// (ruling PH61; the step 1 plan's §3.91 item 3 (c)), ★ AMENDED by F8-14c (ruling PH83; the step 1 plan's §3.117 item 3
/// (d)): at each due deadline of a hand-over, each of its parties whose stop is ordered and whose process still closes
/// is latched dead with its anchor at that deadline
/// ([`LivenessTracker::latch_retired`](super::LivenessTracker::latch_retired)); a party whose process ended is read by the
/// word itself ([`Deaths`]), with no latch and no horizon. The parties are its source, its
/// destination, the holder of its thing (where its record names one: ★ F7-7, a missing record reads as no owner) and
/// the owner of the lower realm of its crossing (the realm of the flushed place). So F8-1's dead-shard rules read one
/// death, whether a run of notices or the launcher's word gave it, and a retired node is never a re-home's target.
///
/// **Example.** A ship's crossing into System 7 committed, and System 7's computer died with the cloud's pod; nothing is
/// ever sent to it, so no notice comes. At the hand-over's next deadline the launcher's word latches System 7's dead
/// computer, and past the abort budget and the reassign horizon the hand-over re-homes the ship.
pub(crate) fn scan_deadlines_with(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    outbox: &mut OutboundBox,
    epoch: EpochId,
    now: UniverseTick,
    retired: &dyn Fn(NodeId) -> bool,
    ended: &dyn Fn(NodeId) -> bool,
) {
    let tuning = runtime.tuning;
    // ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): D-3's reassign horizon, read once a scan (0 where the
    // renewals are off). Every dead-shard rule of a hand-over acts only past it.
    let reassign_horizon = dir.tuning().reassign_horizon_ticks();
    // Bound the re-home inputs ONCE outside the loop (BTreeMap is not Copy → shared ref; `req` is the
    // subject's required caps — empty for a P3 bare-point Entity, the D-31 KindDef seam, one home no
    // inline). `&runtime.roster` is a sound disjoint partial borrow alongside `runtime.sagas.iter_mut()`,
    // exactly like `&runtime.liveness` below.
    let roster = &runtime.roster;
    let req = CapRequest::default();
    let mut due: Vec<(TransferId, SagaEvent)> = Vec::new();
    // ★ F7-1: the hand-overs that a run of "no copy" answers re-homes at this scan.
    let mut no_copy_rehomes = 0_u64;
    // ★ F8-16c (rule C-4): the loose hand-overs that go on with their realm's next computer at this scan, each as its new go.
    let mut followed: Vec<BatchGo> = Vec::new();
    for (transfer, live) in runtime.sagas.iter_mut() {
        if now.0.saturating_sub(live.since.0) >= deadline_for(&live.state, &tuning) {
            live.since = now; // re-arm BEFORE delivery — one fire per window, never a per-tick storm
            // The CURRENT directory owner of the subject (the re-home liveness check keys on THIS, not the
            // stale `ctx.dest`, so a re-home fires AT MOST once — the next fire sees the live target). `dir.head` is a
            // shared reborrow disjoint from `runtime.sagas.iter_mut()` (dir is a separate param). ★ F7-7, (uuuuu)'s CURE
            // (ruling PH72; the step 1 plan's §3.102 item 3 (c)): a missing record reads as NO OWNER. The old fallback
            // to `ctx.dest` read a dead first destination as the holder of a thing that no shard holds (a loose thing,
            // for which it was written, never reaches D-37's cell 2, and `ctx.dest` is a party below anyway).
            let head = dir.head(live.ctx.subject);
            let subject_owner = head.map(|r| r.authority.node());
            // The forward-re-home target's ONLY lawful value (see `select_rehome_target`): the live
            // directory owner of the stashed pose's OWN realm — the node whose `place_arriving_pose`
            // accepts that frame. Resolved from the SAME fenced directory as every authority answer.
            let pose_realm_owner = live
                .flushed_pose
                .map(|p| p.frame.realm())
                .and_then(|realm| dir.head(DirectoryKey::Realm(realm)))
                .map(|r| r.authority.node());
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): who holds the realm that a loose thing left.
            let left_realm_owner = matches!(live.state, SagaState::BatchHandoff { .. })
                .then_some(DirectoryKey::Realm(live.ctx.from_realm))
                .and_then(|realm| dir.head(realm))
                .map(|r| r.authority.node());
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): who holds the realm that the thing goes into.
            let entered = dir.head(DirectoryKey::Realm(live.ctx.to_realm));
            followed.extend(goes_on_with_its_realm(live, entered));
            let held = HeldBy {
                thing: subject_owner,
                place: pose_realm_owner,
                left: left_realm_owner,
                entered: entered.map(|r| r.authority.node()),
            };
            // ★ F8-2 PART (c) (ruling PH61; §3.91 item 3 (c)): the launcher's order of a stop latches each party that
            // still closes, before any rule below reads the latch. `liveness` is a field of `runtime` disjoint from
            // `sagas` (a sound partial borrow, as `roster`'s).
            let parties = [live.ctx.source, live.ctx.dest];
            for party in parties
                .into_iter()
                .chain(subject_owner)
                .chain(pose_realm_owner)
            {
                let closes = retired(party) & !ended(party);
                runtime.liveness.latch_retired(party, now, closes);
            }
            // ★ F8-14c (ruling PH83; §3.117 item 3 (d)): what the rules below read about a death.
            let deaths = Deaths {
                liveness: &runtime.liveness,
                ended,
                horizon: reassign_horizon,
            };
            // The dead-aware deadline event: a re-drive toward a CONFIRMED-DEAD participant becomes a
            // RESOLUTION instead of looping at a corpse forever. ALL branching lives in the monomorphic
            // `rehome_event_for` helper (see its doc) so this scan stays a branchless dispatch (HR5). The
            // borrows are disjoint: `liveness`/`roster` are fields of `runtime` disjoint from `sagas` (a
            // sound partial borrow), and `state`/`ctx`/`dead_observed_since` are disjoint fields of `live`.
            let event = rehome_event_for(
                &live.state,
                &live.ctx,
                &deaths,
                &mut live.dead_observed_since,
                &tuning,
                now,
                roster,
                &req,
                &held,
            );
            // ★ F7-1 (ruling PH60; §3.90 item 3 (c)): a run of "no copy" answers re-homes the thing to the live owner of
            // the realm of its flushed place (the lower realm of the crossing: the source when the thing goes up, the
            // destination when it goes down; `stub::conversion`'s two cases). The target is read only where the run is
            // fresh: the one rule of D-37's cell 2 (`select_rehome_target`).
            let target = live
                .no_copy
                .fresh
                .then(|| select_rehome_target(&req, pose_realm_owner, roster, &deaths))
                .flatten();
            let ran = no_copy_event(
                &mut live.no_copy,
                &live.state,
                event,
                now,
                tuning.abort_deadline_ticks,
                target,
            );
            // ★ F6-2: a hand-over whose session ended takes its end in place of the deadline event (a run's re-home
            // too: a log-out ends the thing's stay).
            let ended = session_event(&live.state, &live.ctx, dir, ran);
            // ★ F7-1 PART (d) (ruling PH60; §3.90 item 3 (d)): the overtaken end (no new read).
            let last = overtaken_event(&live.state, head.map(|r| r.fence), ended);
            no_copy_rehomes += u64::from((ran != event) & (ended == ran) & (last == ended));
            // ★ F8-16c (ruling PH83; §3.125, rule B-11): the mark of a thing that is not lost goes (no new read).
            let last = mark_event(&live.state, &live.ctx, head, now, last);
            due.push((*transfer, last));
        }
    }
    runtime.promote_no_copy_rehomes += no_copy_rehomes;
    runtime.hand_overs_followed += followed.len() as u64;
    // Before the deadlines act: where one of them ends a hand-over in this tick, its token's delete comes behind this write.
    for go in followed {
        note_go(runtime, go);
    }
    for (transfer, event) in due {
        // Count the resolution (orchestrator-side anti-vacuity) BEFORE delivery; the resolution arm is
        // terminal-on-first-fire (the saga tombstones), so each resolved batch counts exactly once. (★ F8-16c: a dead
        // source counts once for the promote alone, and once more for the end where it can hold no copy.)
        match event {
            SagaEvent::SourceUnreachable => runtime.source_unreachable_resolutions += 1,
            SagaEvent::DestUnreachable => runtime.dest_unreachable_resolutions += 1,
            // R-6d3c: the never-restart PRE-adopt resolution (accounted loss, discard-to-dest). Counted
            // HERE — this `_ => {}` wildcard is the ONE place a missing counter arm would compile green
            // (unlike every other new SagaEvent/SagaAction, which the total FSM/executor match rejects).
            SagaEvent::SourceUnreachablePreAdopt => runtime.batch_lost_source_crash += 1,
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): a loose thing's source that says nothing.
            SagaEvent::SourceSilent => runtime.source_silent_deadlines += 1,
            // ★ F6-2 (ruling PH56): the end of a hand-over whose session ended (terminal on its first fire).
            SagaEvent::SessionEnded => runtime.sessions_ended += 1,
            // ★ F7-1 part (d) (ruling PH60): the overtaken end (it leaves `Promoting` on its first fire; ★ F6-5: for a
            // release, ruling PH68).
            SagaEvent::Overtaken => runtime.hand_overs_overtaken += 1,
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-11): the mark of a thing that is not lost.
            SagaEvent::NotLost => runtime.standing_rehomes_ended += 1,
            _ => {}
        }
        deliver(runtime, dir, outbox, epoch, now, transfer, event);
    }

    // Slice 3f-D (Mechanism Y): drive the durable crossing-abort replies — a SEPARATE pass (disjoint from
    // `sagas`), run AFTER the `due` drain. Per entry: (1) REAP when the subject NO LONGER belongs to
    // `source` (`dir.head(subject) != source`) — the abort is then MOOT: D-37 has re-homed the dead
    // source's entity, OR it transferred away, so the source's stale crossing latch is irrelevant. This is
    // the SAME "entity left the owner" fact D-37's re-home discharges, NOT a liveness PULSE (one that flips
    // true on a transient blip AND EXPIRES on recovery would reap a briefly-blipped-
    // then-RECOVERED source's live latch-clear obligation BEFORE re-home ever completes, stranding the
    // entity at the boundary; adversary-review HIGH). A recovered source still owns the subject → head
    // stays `source` → the reply keeps re-emitting until that source acks. (2) else RE-EMIT
    // `CrossingAborted` to the source, THROTTLED to `redrive_deadline_ticks` (cheap-idempotent cadence — an
    // alive-but-ack-stalled source must not draw a per-tick egress). The throttle is ONE runtime-level gate
    // (`last_abort_reply_emit`), so `PendingAbortReply` stays a 3-field record (no per-entry stamp, no ABA).
    // COLLECT-then-APPLY into Vecs so mutation happens after the shared borrow ends (determinism +
    // borrow-safety); `dir` is a disjoint param, so `dir.head` inside the `runtime`-values loop is sound.
    let reemit_due =
        now.0.saturating_sub(runtime.last_abort_reply_emit.0) >= tuning.redrive_deadline_ticks;
    let mut reaped: Vec<TransferId> = Vec::new();
    let mut to_emit: Vec<PendingAbortReply> = Vec::new();
    for reply in runtime.pending_abort_replies.values() {
        let owner = dir.head(reply.subject).map(|r| r.authority.node());
        if owner != Some(reply.source) {
            reaped.push(reply.transfer);
        } else if reemit_due {
            to_emit.push(*reply);
        }
    }
    if !to_emit.is_empty() {
        runtime.last_abort_reply_emit = now;
    }
    for reply in to_emit {
        outbox.push_flow(
            reply.source,
            MsgClass::Saga,
            &InterShardFlow::CrossingAborted(vd_wire::intershard::CrossingAborted {
                subject: reply.subject,
                transfer: reply.transfer,
            }),
        );
    }
    for transfer in reaped {
        runtime.pending_abort_replies.remove(&transfer);
        runtime
            .pending_writes
            .push((StoreKey::AbortReply(transfer).bytes(), None));
    }
}

/// Map a `DropApplied` proof-of-apply ack to the [`SagaState::BatchHandoff`] event its `step_id` proves
/// (D-7d). Total over the two steps a SOURCE's `DropApplied` carries — RELEASE (the SOURCE went
/// `Held→Departing`), else COMPLETE (the SOURCE retired its retained `Departing` copy) — each emitted by
/// exactly ONE producer, so both arms are reachable and the `else` is the COMPLETE case, NOT an
/// unexpected-step catch-all (HR5). ★ D10 (ruling PH48; wire minor 54; the step 1 plan's §3.62 item 6.5): the
/// destination's promote is proven by `TransferAck::PromoteProof`, and the old `DropApplied` of the promote's step
/// is counted by the inbox's own arm before this map, so its arm is gone from here. The egress that used to
/// live in the old `handle_drop_applied`/`handle_batch_adopted` is now in the saga's `Emit*` executors
/// (the saga owns the choreography — so a stranded handoff is visible to `scan_deadlines`).
#[must_use]
pub(crate) fn drop_applied_event(step_id: u32) -> SagaEvent {
    if step_id == TRANSIENT_RELEASE_STEP {
        SagaEvent::SourceDropApplied
    } else {
        SagaEvent::SourceRetired
    }
}
