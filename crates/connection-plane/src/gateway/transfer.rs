//! THE TRANSFER-CONTROL CONSUMER: seven phases, each separately acked and separately compensatable.
//!
//! Owns: the gateway's counterpart to the saga runtime — prepare, request-cut, freeze, commit, thaw,
//! abort, release — the seq cut that partitions a session's input across the swap, the standing
//! per-observer delivery watermark that tells the saga when the destination is actually being seen, and
//! ★ the move of a session whose player a re-home gave to another shard (F4), by the commit's own move.
//!
//! Does NOT own: the commit decision. The directory CAS is the only commit point and it is somebody
//! else's; every phase here applies an ordered command, acks it, and is safe to be handed the same
//! command again — which it will be.

use super::{
    GatewayConfig, GatewaySessions, GatewayStats, RosterEdits, SeqCut, Session, SessionPhase,
    SlotWord, SubState, TransferProgress, Waited, avatar_stands_in, push_control, push_input,
    push_to_shard, reply_ack, session_target, store_cut, store_holder,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;
use vd_core::{EntityId, Fence, NodeId, SessionId, TransferId, UniverseTick};
use vd_sim::io::MsgClass;
use vd_sim::runtime::{ClockSample, OutboundBox};
use vd_wire::channels::ServerControlMsg;
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};
use vd_wire::seams::transfer_control::{
    PrepareReject, PrepareResult, TransferControl, TransferControlAck,
};

/// ★ F6-4, THE REPORT OF A HAND-OVER'S PICTURE (ruling PH74; the step 1 plan's §3.104 item 3; it replaces 1d.5a's pass over
/// every watcher of the destination): at the end of each tick, each open hand-over whose session's own picture of its
/// destination forwarded a frame after its commit ([`TransferProgress::own_picture_seen`]) is reported delivered
/// (`DeliveredToObservers`), by its own id. The pass visits the gateway's set of such sessions alone, never every
/// session, and it drops a session that has no such hand-over left (its release, its abort, its end). The report
/// repeats at each tick while the hand-over is open (the saga latches it, and an orchestrator that starts again reads it
/// again; D-24's rising edge stays deferred). Only this session's own picture counts: another player's frames cannot pass
/// a release, and another player's silence cannot hold one back. HR1: the flag is the gateway's own; only the report
/// crosses, on the existing SagaAck arm.
///
/// **Example.** A player walks from System 7 into the galaxy while another player stands there. The other player's
/// frames report nothing; the first frame of the galaxy that reaches the first player reports its hand-over.
pub(crate) fn recompute_delivery_watermarks(
    sessions: &mut GatewaySessions,
    config: &GatewayConfig,
    outbox: &mut OutboundBox,
) {
    let GatewaySessions {
        by_session,
        own_pictures_seen,
        ..
    } = sessions;
    own_pictures_seen.retain(|id| {
        let mut any = false;
        let seen = by_session
            .get(id)
            .into_iter()
            .flat_map(Session::open_progress)
            .filter(|progress| progress.own_picture_seen);
        for progress in seen {
            any = true;
            reply_ack(
                outbox,
                config.orchestrator,
                TransferControlAck::DeliveredToObservers {
                    transfer: progress.transfer,
                },
            );
        }
        any
    });
}

/// ★ A PREPARE IS ANSWERED WHEN THIS GATEWAY HEARS THE DESTINATION (the physics track's F8-16a, ruling PH83; the step 1 plan's
/// §3.124 item 3a, rule 8), at the end of each tick: some window on that computer heard a level of the tick in which the
/// prepare came here, or a newer one. The prepare opened such a window where none stood, so the answer goes with its first
/// level. That level says two things: the words of that computer reach the players at this gateway, and it hears the
/// orchestrator, whose clock its levels carry. An older level says nothing: a computer that stopped half a second ago
/// was heard too, half a second ago.
///
/// A destination that nobody hears gets no answer. The saga says the prepare again some times and takes it back before its
/// commit; the player keeps the stick, the figure and the picture that they have, and the source asks again later. Before,
/// the gateway answered each prepare in its own tick, so the hand-over committed toward a computer that nobody heard, and
/// the player's stick was dead until that computer came back.
///
/// **Example.** The cable between the gateway and the galaxy's computer is cut while a pilot flies out of System 7. The
/// pilot flies on in System 7's frame, a little past its edge, and changes over when the cable is back. The same holds
/// where the cable was cut a moment before the pilot reached the edge.
pub(crate) fn answer_the_prepares(
    config: &GatewayConfig,
    clock: &ClockSample,
    sessions: &mut GatewaySessions,
    outbox: &mut OutboundBox,
) {
    let GatewaySessions {
        by_session,
        windows,
        unanswered,
        ..
    } = sessions;
    let now = clock.universe_tick;
    // Each computer is asked about once: a thousand players can come to one at one time.
    let mut newest: BTreeMap<NodeId, Option<UniverseTick>> = BTreeMap::new();
    unanswered.retain(|(session, transfer), came| {
        let came = *came.get_or_insert(now);
        let session = by_session.get_mut(session);
        let progress = session.and_then(|session| session.progress_mut(*transfer));
        let Some(progress) = progress else {
            return false; // the hand-over ended with no answer, or the session did
        };
        let dest = progress.dest;
        let newest = newest.entry(dest);
        let is_heard = *newest.or_insert_with(|| windows.newest_of(dest)) >= Some(came);
        if is_heard {
            let ready = TransferControlAck::Prepared {
                transfer: *transfer,
                result: PrepareResult::Ready,
            };
            progress.journal(ready.step_id(), ready);
            reply_ack(outbox, config.orchestrator, ready);
        }
        !is_heard
    });
}

/// THE gateway counterpart to the saga runtime: consume one `TransferControl` command.
/// EVERY phase is now LIVE: Prepare/RequestCut/FreezeSource (the cut install, 1c.3)/
/// CommitAuthority (the route swap, 1c.4)/ThawSource/AbortTransfer/ReleaseSubscribe (the demote
/// tail's SUCCESS teardown, 1c.8 — acks `Released` so the saga reaches `Done`). The applied-steps
/// journal gates every command BEFORE any effect (consult-before-effect) and records AFTER
/// (record-after-effect) so an at-least-once redelivery re-sends the recorded ack verbatim and
/// never re-applies.
pub(crate) fn on_transfer_control(
    cmd: TransferControl,
    // `&mut` (was `&`): the one-shot `reject_next_prepare` lever is `.take()`n by `apply_prepare`
    // (3g abort-leg). The borrow is split at the call site — `config.orchestrator` reads and
    // `&mut config.reject_next_prepare` never overlap (distinct statements / a disjoint field).
    config: &mut GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let transfer = cmd.transfer();
    let step = cmd.step_id();
    let session_id = cmd.session(); // the get_mut key; reused for the dest-bound OpenInputSlot/SessionInput
    let Some(session) = sessions.by_session.get_mut(&session_id) else {
        stats.transfer_unroutable += 1; // unknown/absent session: counted, never panic
        return;
    };
    // ★ THE CUT GOES BACK TO THE RECORD (F8-16a, rule 18), before the gate below: the freeze's second word is answered as its
    // first one was.
    if let TransferControl::FreezeSource { marker_seq, .. } = cmd {
        let most = config.tuning.max_buffered_inputs;
        stats.dest_inputs_dropped += the_cut_goes_back(session, transfer, marker_seq, most);
    }
    // REDELIVERY GATE (consult-before-effect): a recorded step for THIS transfer re-sends
    // the recorded ack verbatim, no effect — via the ONE dedup accessor `TransferProgress::
    // recorded`. A let-chain (each link's true/false arm is separately exercised: no-transfer
    // / wrong-transfer / unrecorded-step / recorded-step).
    //
    // S3: `RequestCut` is now SELF-ACKING (`apply_request_cut` returns `CutConfirmed`, journaled
    // at step 1 by the standard record-then-send path below), so it is NO LONGER excluded from
    // this gate — a redelivered `RequestCut` re-serves the recorded `CutConfirmed` verbatim, never
    // re-pushing the client `RequestCut` or re-generating the ack. (The old exclusion existed only
    // because the now-inert cut-marker observer owned the step-1 journal; the server owns it now.)
    // ★ F6-5 (ruling PH68; §3.98 item 4 (a)): the hand-over's own progress, the newest or an earlier one.
    if let Some(tp) = session.progress(transfer)
        && let Some(prior) = tp.recorded(step)
    {
        reply_ack(outbox, config.orchestrator, prior);
        return;
    }
    // The READ-plane subs to close AFTER the ack/journal (the `&mut Session` borrow must end
    // before `GatewaySessions::close_sub` — the sole sub-close primitive — can run).
    // ReleaseSubscribe closes the SOURCE sub (`src` from the command); AbortTransfer closes
    // EXACTLY this transfer's DEST sub (`tp.dest`, captured at PrepareSubscribe) — never an "any
    // sub != config.shard" heuristic (which would close the player's CURRENT live sub on a chained
    // transfer and ALL composited subs in the N-shard end goal). Inert in the 1d.2 happy path
    // (abort runs pre-CAS, before the dest sub exists; `close_sub` no-ops then) but PRECISE for the
    // commit/flip-window-open ordering and the N-shard future.
    let mut subs_to_close: Vec<NodeId> = Vec::new();
    // RLM 5f-4: the runtime routable-roster edits this command produced, applied after the borrow ends
    // (the same deferred-mutation discipline as `subs_to_close` — see [`RosterEdits`]).
    let mut roster = RosterEdits::default();
    // ★ What waited for the commit of a hand-over whose cut leaves here without it (F8-15e part (f); F8-16a, rule 18).
    let player = session.eye.entity;
    let mut waited: Option<Waited> = None;
    // ★ The prepare that opened a hand-over and waits for its answer (F8-16a, rule 8).
    let mut unanswered: Option<(SessionId, TransferId)> = None;
    // Compute the ack (or None for deferred/parked phases), then record-then-send below.
    let ack: Option<TransferControlAck> = match cmd {
        TransferControl::PrepareSubscribe { dest, .. } => {
            // ★ SAID AGAIN while the first one still waits for its answer (F8-16a, rule 8): it stands, and nothing changes.
            if session.progress(transfer).is_some() {
                return;
            }
            // RLM 5f-4: the dest a DEFENSIVE replace is about to displace — captured BEFORE
            // `apply_prepare` overwrites the progress, because that displaced dest's roster claim must be
            // released WITH it or a second Prepare on this session leaks a refcount that pins the old dest
            // on the roster forever.
            // ★ F6-5 (ruling PH68; §3.98 item 4 (a)): only a newest progress BEFORE its commit is displaced; one past its
            // commit stays open in `Session::earlier` with its claims, which its own release or abort hands back.
            let displaced_progress = session.transfer.as_ref().filter(|tp| !tp.committed());
            let displaced = displaced_progress.map(|tp| tp.dest);
            // RLM 5f-4e: and the displaced progress's DEMOTING SOURCE home. A second Prepare on a session
            // that ALREADY committed a crossing (its demote tail still open) would otherwise strand that
            // source claim: the replacement progress starts `demoting_home: None`, so after the overwrite NO
            // holder can name the old source and no terminal will ever release it.
            let displaced_home = displaced_progress.and_then(|tp| tp.demoting_home);
            // ★ F6-5: the picture that the hand-over starts from — the route at its prepare (rule (d) reads it).
            let source = session_target(session, config);
            // Split borrow: `session` from `sessions`, `&mut config.reject_next_prepare` from
            // `config` (disjoint resources / a disjoint field) — the one-shot 3g reject lever.
            let prepare = apply_prepare(
                session,
                transfer,
                dest,
                source,
                stats,
                &mut config.reject_next_prepare,
                &mut waited,
            );
            // RLM 5f-4 — THE CROSSING-DEST ADMISSION. The roster edits ride the SAME condition as the
            // progress write: `apply_prepare` refuses at exactly ONE guard (a not-Active session)
            // and that guard opens NO progress, so a refused prepare must claim nothing (a claim with no
            // terminal to release it IS the leak) and displace nothing. A `Rejected` verdict still opened
            // the progress and still gets the claim — its `AbortTransfer` terminal releases it.
            // BOTH displaced roles ride the SAME gate as the claim: a refused prepare
            // overwrote no progress, so it must hand nothing back either.
            if prepare != Prepare::Refused {
                roster.claim.push(dest);
                roster.release.push(displaced);
                roster.release.push(displaced_home);
            }
            // ★ The answer "ready" goes when the destination is heard ([`answer_the_prepares`]).
            unanswered = (prepare == Prepare::Open).then_some((session_id, transfer));
            match prepare {
                Prepare::Refused | Prepare::Open => None,
                Prepare::Rejected(reject) => Some(TransferControlAck::Prepared {
                    transfer,
                    result: PrepareResult::Rejected(reject),
                }),
            }
        }
        TransferControl::RequestCut { .. } => {
            // S3: self-acking `CutConfirmed` (server-timed cut) — journaled at step 1 below.
            apply_request_cut(session, outbox, transfer, stats)
        }
        TransferControl::FreezeSource {
            marker_seq, dest, ..
        } => apply_freeze(session, transfer, marker_seq, dest, stats),
        TransferControl::ThawSource { .. } => apply_thaw(session, transfer, stats, &mut waited),
        TransferControl::AbortTransfer { .. } => {
            // Close EXACTLY this transfer's dest sub (`tp.dest`), mirroring ReleaseSubscribe's
            // precise `src`; a foreign/absent abort matches no `tp` and closes nothing. `close_sub`
            // no-ops if the dest sub is not (yet) open — the normal pre-CAS abort case.
            // ★ F6-5 (ruling PH68; §3.98 item 4 (a)): the hand-over's own progress, the newest or an earlier one; rule (d)
            // below keeps each picture that another open hand-over names.
            if let Some(tp) = session.progress(transfer) {
                subs_to_close.push(tp.dest);
                // RLM 5f-4e: a POST-CAS abort ALSO closes the DEMOTING SOURCE sub, so the un-route below
                // never outlives its subscription (the invariant the whole `demoting_home` stash exists to
                // hold). `extend` of an `Option` is branchless — `None` (every PRE-CAS abort) is a no-op, so
                // no new region and every existing abort cell is untouched. This arm is not reachable from
                // the shipped sender (`saga.rs post_commit_is_forward_only` proptests no AbortTransfer after
                // CasWon), but it is the one place the rework's own invariant could be violated.
                subs_to_close.extend(tp.demoting_home);
                // RLM 5f-4: the abort terminal RELEASES this transfer's crossing-dest claim — the
                // compensating half of the Prepare-time admission. A pre-CAS abort never re-pointed
                // `home_shard`, so this is the dest's ONLY claim and it leaves the roster here.
                roster.release.push(Some(tp.dest));
                // RLM 5f-4e: …AND the DEMOTING SOURCE home the commit stashed (released in lock-step with the
                // sub close above). For a PRE-CAS abort this is always `None` (no commit ran ⇒ nothing
                // displaced) — the no-op arm of `release_dynamic_shard`, so no new branch. Load-bearing for a
                // POST-CAS abort: `apply_abort` PRUNES `session.transfer`, so a terminal that skipped the
                // stash would strand the source's claim forever with no later holder able to name it.
                roster.release.push(tp.demoting_home);
            }
            apply_abort(session, transfer, &mut waited)
        }
        TransferControl::CommitAuthority {
            new_fence, subject, ..
        } => apply_commit(
            session,
            transfer,
            new_fence,
            subject,
            session_id,
            stats,
            outbox,
            &mut roster,
        ),
        TransferControl::ReleaseSubscribe { src, .. } => {
            // Close the SOURCE sub ONLY for the matching in-flight transfer (mirroring
            // `apply_release`'s prune); a foreign/absent release closes nothing.
            // ★ F6-5 (ruling PH68; §3.98 item 4 (a) and (d)): the hand-over's own progress, the newest or an earlier one.
            // Its end names the release's `src`, its own source and its destination: the route's own picture is refused
            // by `close_sub`, and rule (d) below keeps each picture that another open hand-over names. Example: the first
            // of two hand-overs releases after the second one ended; its destination (the galaxy) is no longer the route,
            // and no other hand-over names it, so its picture closes here.
            if let Some(tp) = session.progress(transfer) {
                subs_to_close.extend([src, tp.source, tp.dest]);
                // RLM 5f-4: the demote tail releases this transfer's crossing-dest claim. The dest stays
                // ROUTABLE because `CommitAuthority` claimed it a SECOND time for the session's new home
                // role — that claim lives until the session exits, so the post-crossing player keeps
                // receiving its dest frames long after the saga reaches `Done`.
                roster.release.push(Some(tp.dest));
                // RLM 5f-4e: the DEMOTING SOURCE's claim is due at the demote tail — the `close_sub` above
                // (same command) stops the client reading the source. Holding the claim until here is what
                // closes the blind window (the source stayed routable across the whole CommitAuthority→here
                // grace). NOTE the routable window ends at the sub's CLOSE, one inbound-batch short of its
                // REMOVAL: `close_sub` deliberately keeps the sub drainable for the rest of this batch + until
                // the next `sweep_draining`, whereas this release lands at the end of THIS command — so a
                // source straggler later in the same batch is dropped/`undecodable` for a demand-spawned
                // source (a `known_shards` source is still served). Tying the release to the sweep instead is
                // OWED (DEFERRED). `None` for a static/never-dynamically-homed session (the no-op arm).
                roster.release.push(tp.demoting_home);
            }
            apply_release(session, transfer, &mut waited)
        }
    };
    // RECORD-then-SEND for the LIVE acking phases. The journal write is GUARDED to the
    // IN-FLIGHT transfer (`tp.transfer == transfer`): an idempotent re-ack of a phase for a
    // NON-in-flight transfer (e.g. a stray Thaw/Abort while a different transfer is live)
    // must never pollute the live transfer's journal — bounding it to its own steps. (A
    // terminal AbortTransfer prunes `session.transfer` inside `apply_abort`, so `as_mut()`
    // is already `None` there — no record, the abort being idempotently re-ackable anyway.)
    if let Some(ack) = ack {
        // ★ F6-5 (ruling PH68; §3.98 item 4 (a)): the hand-over's own journal, the newest or an earlier one.
        if let Some(tp) = session.progress_mut(transfer) {
            tp.journal(step, ack);
        }
        reply_ack(outbox, config.orchestrator, ack);
    }
    // ★ F6-5 RULE (d) (ruling PH68; §3.98 item 4 (d)): an end closes each picture that it names once, except a picture
    // that another open hand-over of the session names; the route's own is refused by `close_sub`, as before.
    let subs_to_close = pictures_to_close(subs_to_close, session);
    // The `&mut Session` borrow has ended. RLM 5f-4: apply the runtime-roster edits FIRST — claims before
    // releases (see [`RosterEdits`]) — so a just-admitted dest is node-class-dispatchable for the REST of
    // this very tick's inbound batch, not only from the next tick.
    sessions.apply_roster(config, roster);
    sessions
        .unanswered
        .extend(unanswered.map(|prepare| (prepare, None)));
    // Then close the collected subs through the sole close primitive (Draining grace; the next-tick sweep
    // removes them). `close_sub` is idempotent and a no-op for a shard this session does not subscribe to.
    for shard in subs_to_close {
        sessions.close_sub(session_id, shard, config, outbox, stats);
    }
    let Some(Waited { head, inputs }) = waited else {
        return;
    };
    if let Some((player, head)) = player.zip(head) {
        on_player_head(player, Some(head), config, sessions, stats, outbox);
    }
    // ★ THE CUT LEAVES BEHIND THE HEAD (F8-16a, rule 18): so the holder that the head names resumes at the cut, and it takes
    // each input that waited behind it.
    let session = sessions.by_session.get(&session_id);
    let session = session.expect("this command found the session, and none of its steps ends one");
    store_cut(&session.hot, None);
    give_the_inputs(session, session_id, inputs, outbox);
}

/// ★ THE INPUTS THAT WAITED BEHIND A CUT GO TO THE COMPUTER THAT HAS THE STICK, in their order, once, before each later one
/// (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18): at a hand-over's commit its destination, and where
/// the cut leaves without a commit the computer that has the player still.
///
/// An input holds a look, and a look is a step: one that is lost leaves the player's body beside the player's view. Before,
/// the inputs of a hand-over that was given up were dropped.
///
/// **Example.** A player runs to the edge of System 7 and turns back at it, 100° in a second. The hand-over begins and is
/// given up four ticks later. The 20° of those ticks turn the body too, so `W` goes where the player looks.
fn give_the_inputs(
    session: &Session,
    session_id: SessionId,
    inputs: VecDeque<Vec<u8>>,
    outbox: &mut OutboundBox,
) {
    let holder = session.hot.route.load().authority;
    for input_bytes in inputs {
        push_input(outbox, holder, session_id, session, input_bytes);
    }
}

/// ★ THE CUT GOES BACK TO THE RECORD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18; FOUND on the real path by M36):
/// the freeze of `transfer` is said a second time, with the newest input that the player's record holds (`held`). The cut
/// stands behind the newest one that this gateway gave the source, and the inputs between the two came there behind the
/// record. They wait for the destination now, before the ones that waited already ([`TransferProgress::goes_back_to`]), and
/// the destination's slot resumes at the record. Where no cut of that hand-over stands behind a later input, nothing
/// changes: a first freeze installs its cut ([`apply_freeze`]) and names no input ([`NO_INPUT_YET`]), and a commit took the
/// cut away. How many inputs went past the bound of `most`.
///
/// **Example.** A player flies out of System 7 and turns the mouse. The gateway cut the stick behind the input 149, and the
/// player's record holds the 148. The galaxy's computer resumes at the 148 and hears the 149, and the look of that tick
/// turns the player there.
fn the_cut_goes_back(session: &mut Session, transfer: TransferId, held: u64, most: usize) -> u64 {
    let cut = session.hot.route.load().cut;
    let progress = session.transfer.as_mut();
    let of_this = cut.zip(progress.filter(|tp| tp.transfer == transfer));
    let Some((cut, progress)) = of_this.filter(|(cut, _)| held < cut.marker_seq) else {
        return 0;
    };
    let past = progress.goes_back_to(held, most);
    let marker_seq = held;
    store_cut(&session.hot, Some(SeqCut { marker_seq, ..cut }));
    past
}

/// ★ F6-5 RULE (d) (ruling PH68; the step 1 plan's §3.98 item 4 (d)): the pictures that an end closes — each picture
/// that it names once, in the order named, except a picture that another open hand-over of the session names
/// ([`Session::names`]; the ending hand-over's own progress is already gone). So the last end among the hand-overs that
/// name a picture closes it. The route's own picture stays `close_sub`'s refusal, as before.
///
/// **Example.** A player crosses from System 7 into the galaxy and turns back into System 7 before the galaxy's picture
/// reached the client. The first hand-over's release keeps System 7's picture, because the second one names it.
fn pictures_to_close(named: Vec<NodeId>, session: &Session) -> Vec<NodeId> {
    let mut close = Vec::with_capacity(named.len());
    for shard in named {
        let keep = close.contains(&shard) | session.names(shard);
        if !keep {
            close.push(shard);
        }
    }
    close
}

/// What a prepare did at this gateway ([`apply_prepare`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prepare {
    /// The session is not in the world: nothing opened, and nobody is answered.
    Refused,
    /// The hand-over is open here, and its answer waits until the destination is heard ([`answer_the_prepares`]).
    Open,
    /// It is open, and the one-shot test lever refuses it at once.
    Rejected(PrepareReject),
}

/// `PrepareSubscribe` (step 0): open the per-session transfer progress. ★ Its `Ready` goes out when this gateway hears the
/// destination ([`answer_the_prepares`], F8-16a). DEFENSIVE replace: overwrite any stale progress.
///
/// REQUIRES the session be ACTIVE (WB-1): a transfer can only run for an attached avatar.
/// This single guard ENFORCES "attach strictly precedes transfer" LOCALLY (rather than
/// borrowing it from saga ordering) and is what makes every downstream route writer safe:
/// `session.transfer` is set Some ONLY here, ONLY when Active; Active is monotonic-until-
/// removal; and the attach path early-returns once Active (never re-storing the route). So a
/// cut installed by `apply_freeze` — or a route swapped by 1c.4 `CommitAuthority` — can never
/// be clobbered by a late `SessionAttached`. A not-Active prepare is counted + un-acked (pins
/// the saga, per WEDGE-1), never a route-touching transfer on a half-attached session.
pub(crate) fn apply_prepare(
    session: &mut Session,
    transfer: TransferId,
    dest: NodeId,
    source: NodeId,
    stats: &mut GatewayStats,
    // 3g abort-leg (INERT test lever): consumed ONCE when this prepare would otherwise reply `Ready`.
    // The not-Active guard below stays ABOVE this and MUST NOT consume it — the lever fires only for a
    // would-be-`Ready` prepare, so a not-Active prepare leaves it armed for the retried (Active) one.
    reject_next_prepare: &mut Option<PrepareReject>,
    // ★ What waited for the commit of a hand-over that this one displaces (F8-15e part (f); F8-16a, rule 18).
    waited: &mut Option<Waited>,
) -> Prepare {
    if !matches!(session.phase, SessionPhase::Active { .. }) {
        stats.transfer_unroutable += 1;
        return Prepare::Refused;
    }
    // ★ F6-5 PART (a) (ruling PH68; the step 1 plan's §3.98 item 4 (a)): a newest progress PAST ITS COMMIT stays open in
    // the session's list of earlier hand-overs (the directory's lock ends at the commit, so this prepare is lawful while
    // that hand-over waits for its promote, its delivery or its release). Only a progress before its commit reaches the
    // replace below.
    let committed = session.transfer.take_if(|tp| tp.committed());
    session.earlier.extend(committed);
    // RACE-1 (pinned to Slice 2 — DEFERRED D-23): replacing a LIVE, different transfer's
    // progress discards its journal. Impossible today — the orchestrator serializes one
    // saga per session-subject (`DirectoryCore::lock_transfer`), and a redelivered SAME
    // transfer is caught by the redelivery gate before reaching here — so any existing
    // progress here is necessarily a stale DIFFERENT transfer. Becomes reachable only once
    // Slice-2 closes the abort-lock leak (D-1); pinned loud so it is never silently relied on.
    if let Some(displaced) = session.transfer.as_ref() {
        tracing::warn!(
            displaced = displaced.transfer.0,
            opening = transfer.0,
            "PrepareSubscribe replaced a stale in-flight transfer's progress — revisit at \
             Slice 2 (the one-saga-per-subject lock makes this benign today; D-23)"
        );
    }
    // ★ A cut that a displaced hand-over left goes with it, and what waited behind it goes on (F8-15e part (f); F8-16a, rule
    // 18): this one has none yet.
    let displaced = session.transfer.replace(TransferProgress {
        transfer,
        source,
        head: None,
        cut_requested: false,
        dest, // captured here for the precise abort-time dest-sub close (1d.2)
        // RLM 5f-4e: a FRESH progress is demoting nothing — the stash is written ONLY by
        // `apply_commit` (the one place a home is displaced). A defensive replace therefore starts
        // `None`, which is why the DISPLACED progress's stash must be handed back at the replace
        // (`on_transfer_control`'s PrepareSubscribe arm) or its source claim would be stranded.
        demoting_home: None,
        // ★ F6-4: no picture of the destination is seen before the commit.
        own_picture_seen: false,
        applied: BTreeMap::new(),
        dest_buffer: VecDeque::new(),
        given: VecDeque::new(),
    });
    *waited = displaced.map(TransferProgress::waited);
    // The dest input slot is opened at CommitAuthority (apply_commit) — the gateway BUFFERS
    // seq>marker locally during the cut, so the dest needs nothing until the commit drain.
    // (An early prepare-time open is a P3 gateway-adoption resilience concern, not 1c.5.)
    // ★ What the prepare does open there is a WINDOW (F8-16a, rule 11): the derivation of this tick reads the progress
    // ([`Session::comes_to`]).
    //
    // 3g abort-leg: the ONE-SHOT reject lever. `None` in every real cluster. `Some(reject)` = reply
    // `Rejected(reject)` and SELF-CLEAR (`.take()`), so the very next prepare is `Ready` again — a way to
    // drive a crossing-origin durable saga into its pre-CAS abort in a cluster (the gateway is the durable
    // Prepare decider).
    let reject = reject_next_prepare.take();
    tracing::debug!(
        transfer = transfer.0,
        ?reject,
        "PrepareSubscribe opened the hand-over here"
    );
    reject.map_or(Prepare::Open, Prepare::Rejected)
}

/// The number of a cut that names no input yet: the placeholder of [`apply_request_cut`]. No input is behind it, so the freeze
/// that carries it never takes a cut back ([`the_cut_goes_back`]), also where a line brings that freeze twice.
pub(crate) const NO_INPUT_YET: u64 = u64::MAX;

/// `RequestCut` (step 1): mark the cut as requested + SELF-ACK `CutConfirmed` (the SERVER-TIMED
/// cut, S3). The cut is now driven ENTIRELY server-side — the saga no longer waits on a client
/// `CUT_MARKER` (which multi-hop breaks: on hop 2+ the client's session is bound to the FIRST
/// shard's port, so the marker never reaches the current authority, and the saga stalls
/// `Cutting`→`CutTimeout`). The gateway still pushes `ServerControlMsg::RequestCut` to the
/// client (harmless/cosmetic — the old client's marker is now an inert ordinary input, S3),
/// but the `CutConfirmed` seq here is a PLACEHOLDER: the REAL input-cut seq is derived ATOMICALLY
/// at cut-install time in [`apply_freeze`] from `last_input_seq` (the leak-free partition point),
/// and rides `SourceFrozen.drained_seq` + the installed `SeqCut.marker_seq` — never this value.
/// So the FSM carries this `marker_seq` unread, until the source's record brings its own number.
///
/// Journaled at step 1 (via the standard record-then-send path in `on_transfer_control`), so a
/// redelivered `RequestCut` re-serves the SAME `CutConfirmed` verbatim (idempotent). Requires the
/// matching progress (`PrepareSubscribe` precedes it); setting `cut_requested` keeps the F1 guard
/// intact for the now-inert marker observer. Returns the ack for the caller to journal + reply.
fn apply_request_cut(
    session: &mut Session,
    outbox: &mut OutboundBox,
    transfer: TransferId,
    stats: &mut GatewayStats,
) -> Option<TransferControlAck> {
    let bound = session
        .transfer
        .as_ref()
        .is_some_and(|tp| tp.transfer == transfer);
    if !bound {
        stats.transfer_unroutable += 1; // RequestCut without a matching Prepared: drop+count
        return None;
    }
    session
        .transfer
        .as_mut()
        .expect("bound implies the in-flight transfer is present")
        .cut_requested = true;
    push_control(
        outbox,
        session.client,
        &ServerControlMsg::RequestCut { transfer },
    );
    // SELF-ACK the cut server-side (S3). The number is a PLACEHOLDER — the FSM carries it
    // unread; the real input-cut seq is `apply_freeze`'s install-time `last_input_seq`.
    Some(TransferControlAck::CutConfirmed {
        transfer,
        marker_seq: NO_INPUT_YET,
    })
}

/// `FreezeSource` (step 2): INSTALL the live cut — `seq <= marker_seq` stays bound to the
/// source, `seq > marker_seq` will buffer toward `dest`. The SOLE `cut: Some(..)` writer; its
/// mirror image is `apply_thaw`'s `cut: None`, both via `store_cut`. The `seq > marker`
/// partition READ lands in 1c.5; 1c.3 installs the latent field only (this hot path reads
/// only `.authority`, so the install is inert to routing until then).
///
/// UNBOUND DIVERGES from `apply_thaw`: freeze is a FORWARD phase (its `SourceFrozen` drives
/// the directory CAS), so an unbound freeze must NOT fabricate an ack — acking a
/// never-installed cut would advance the saga to a CAS / route-swap against a session this
/// gateway no longer holds (the Bye-mid-transfer wedge, WEDGE-1). Returning `None` correctly
/// PINS the saga until the Slice-2 abort producer (D-23). Bound-check FIRST, mirroring
/// `apply_request_cut` (the forward sibling), NOT `apply_thaw` (a compensator that no-ops
/// truthfully when unbound). Self-acking, so a redelivery is re-served by the gate, never
/// re-entered here (the route is never re-touched).
pub(crate) fn apply_freeze(
    session: &mut Session,
    transfer: TransferId,
    _cmd_marker_seq: u64, // S3: the command's marker is a PLACEHOLDER — the gateway derives its own below.
    dest: NodeId,
    stats: &mut GatewayStats,
) -> Option<TransferControlAck> {
    let bound = session
        .transfer
        .as_ref()
        .is_some_and(|tp| tp.transfer == transfer);
    if !bound {
        stats.transfer_unroutable += 1; // no source to freeze: pin the saga (no ack)
        return None;
    }
    // S3 SERVER-TIMED CUT — derive the input-cut seq at INSTALL time from `last_input_seq`, the
    // gateway's per-session high-water. `route_input`'s `fetch_max` advanced `last_input_seq` and
    // then Forwarded EVERY pre-cut input to the current authority (the source), so at the instant
    // this `store_cut` installs the `SeqCut`, `last_input_seq` == "the highest seq forwarded to the
    // source". Everything `<= marker_seq` went to the source; everything `> marker_seq` buffers for
    // the dest, which resumes at `marker_seq + 1`. ★ An input is a datagram, and the last ones come to the
    // source behind its record or never, so at the win the cut goes back to the input that the record holds
    // ([`the_cut_goes_back`], F8-16a). So inputs partition IDENTICALLY across the cut — NONE lost, NONE doubled —
    // which is exactly why the client `CUT_MARKER` is no longer needed (S3). This RETIRES the OLD
    // hazard: the OLD marker came from the client's chosen `CUT_MARKER` seq, which could sit BELOW
    // inputs already Forwarded to the source, so the dest re-applied them (double).
    //
    // PARTITION SAFETY IS BY SERIALIZATION, NOT BY THESE ATOMICS (verify wf review a9946a1c). Today
    // `route_input` (from `on_client_input`) and this `apply_freeze` (from `on_transfer_control`)
    // both run inside the SINGLE `process_gateway_inbound` system on the ONE sim thread, one inbound
    // msg at a time — they never overlap, so the `load(marker)`→`store_cut` pair is effectively
    // atomic w.r.t. the router. **TRIPWIRE (DEFERRED.md D-46):** the "(future) threaded 20 Hz
    // forwarder" would make this a live TOCTOU — a concurrent `route_input` could `fetch_max(X+1)`
    // and Forward X+1 to the source in the window between the load and the store (marker=X), then
    // the dest re-applies X+1 (the dest seeds `last_applied` to `marker_seq`, NOT the source's true
    // last-applied, so it does NOT dedup this cross-shard double). Before threading the forwarder,
    // install the cut FIRST with a sentinel marker then settle it (so a racing input Buffers), or
    // seed the dest watermark from the source's acked last-applied — NOT this gateway high-water.
    let marker_seq = session.hot.last_input_seq.load(Ordering::Relaxed);
    store_cut(&session.hot, Some(SeqCut { marker_seq, dest }));
    // drained_seq = marker_seq (the install-time high-water): the newest input that the gateway gave the
    // source. The FSM threads THIS `SourceFrozen.drained_seq` into `CommittingCas`, beside the newest input that
    // the source's record holds, and the lower of the two seeds the dest's `OpenInputSlot.resume_from_seq` at
    // `apply_commit`.
    Some(TransferControlAck::SourceFrozen {
        transfer,
        drained_seq: marker_seq,
    })
}

/// `CommitAuthority` (step 3): THE route swap. MOVE authority → `dest` (the `SeqCut.dest` the
/// preceding `FreezeSource` installed), CLEAR the cut, in ONE atomic `store_holder`.
///
/// `dest` HAS NO WIRE CARRIER by construction — `CommitAuthority { transfer, session, new_fence }`
/// carries no dest — so the installed `route.cut.dest` is authoritative: the gateway-local
/// crystallization of the saga's durable `SagaCtx.dest` (the SAME value `FreezeSource.dest`
/// rode). FreezeSource strictly precedes commit on reliable+ordered CONTROL (the saga emits
/// CommitAuthority only after `CommittingCas`), so the cut is present at first delivery.
///
/// Bound-check FIRST (mirror `apply_freeze`): a post-CAS forward phase must NOT fabricate
/// `Committed` for a session this gateway no longer holds (WEDGE-1) — pin instead.
///
/// **R-FENCE (DEFERRED D-25): `new_fence` is CARRIED, NOT installed as `route.fence`.** Frames
/// stamp the REALM fence (each sub accepts at its per-shard `SubEntry::accepted` realm fence,
/// checked in `on_shard_frame`), whereas `new_fence` is the per-ENTITY CAS fence
/// (`DirectoryKey::Entity`). Installing the Entity fence here would make the dest's OWN
/// realm-stamped frames stale
/// (`realm_fence.is_stale_against(new_fence) == true`) — a black screen. Fence rule 5 (fence
/// out a demoted REMOTE owner) activates by REALM-fence movement at 1d/mesh when source/dest
/// are distinct realm leases; intra-shard (one realm lease) it correctly does NOT fire.
/// `new_fence` stays threaded through wire+saga (the CAS linearization point); the gateway
/// consumes it without installing it until the dest re-stamps its realm lease (1d/mesh).
/// ★ F4 keeps it on the session beside the route (`Session::holder_fence`): the newest word about the player wins by it,
/// a head's ([`on_player_head`]) or a commit's.
///
/// ★ A COMMIT THAT A NEWER HEAD OVERTOOK MOVES NOBODY (F8-15e part (f), ruling PH83): the destination died after the
/// commit, and the directory gave the player to another shard, whose head came here first. The cut ends, the inputs that
/// waited at it go where the stick goes, and the commit is answered. **Example.** A pilot flies into System 8, whose
/// computer dies in that moment; the pilot is back in System 7, and the older word about System 8 comes last. The ship
/// answers the stick the whole time.
///
/// **RLM 5f-4e — closes D-34's A1 (authority-following detach); the composited-subs clause remains OWED.**
/// Commit is where the session's ROUTING TARGET follows authority: `home_shard` is re-pointed to `dest`.
/// The displaced OLD home's roster claim is **STASHED** in `TransferProgress::demoting_home`, NOT released
/// here — the source's read sub outlives the commit by the whole demote grace (RLM 5f-4e). This re-points
/// only the CURRENT authority; the SOURCE keeps its own sub/ghost until `ReleaseSubscribe`, so D-34's
/// composited-subs half is not yet closed. See step (b2).
#[allow(clippy::too_many_arguments)] // the 8th is the deferred roster carrier (the borrow-discipline seam)
fn apply_commit(
    session: &mut Session,
    transfer: TransferId,
    new_fence: Fence,
    subject: DirectoryKey,
    session_id: SessionId,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
    // RLM 5f-4: the deferred roster edits — `dest` is discovered HERE (from the installed cut), but
    // `dynamic_shards` lives on `GatewaySessions`, which is borrow-locked while `session` is held.
    roster: &mut RosterEdits,
) -> Option<TransferControlAck> {
    let bound = session
        .transfer
        .as_ref()
        .is_some_and(|tp| tp.transfer == transfer);
    if !bound {
        stats.transfer_unroutable += 1; // session/transfer absent: pin (WEDGE-1)
        return None;
    }
    // Capture BOTH `dest` and `marker_seq` from the installed cut BEFORE `store_holder`
    // clears it: `marker_seq` seeds the dest's resume watermark; `dest` is the new authority.
    let Some(SeqCut { dest, marker_seq }) = session.hot.route.load().cut else {
        // BOUND but no cut: FreezeSource must precede commit (ordered CONTROL). Loud,
        // counted, route UNTOUCHED — never a swap to a garbage dest; the saga pins.
        stats.commit_without_cut += 1;
        tracing::error!(
            transfer = transfer.0,
            "CommitAuthority with no installed cut — FreezeSource must precede commit; \
             route untouched, saga pins"
        );
        return None;
    };
    // (a) the input slot, (b) the swap, (b2) the home role: the ONE move ([`move_to_holder`]), which a player's head
    // uses too (F4). It hands back the home that the session leaves:
    // - RLM 5f-4e: the OLD home's claim is **STASHED, NOT RELEASED HERE** (`TransferProgress::
    //   demoting_home`). Commit moves the WRITE authority, but the client's READ subscription on the
    //   SOURCE stays open for the whole demote grace (closed at `ReleaseSubscribe`, a later tick) and the
    //   source keeps shipping frames. Releasing at commit un-routed a DEMAND-SPAWNED source, so its
    //   `Snapshot`/`RealmSnapshot` frames were counted `undecodable` for the entire tail — a BLIND player
    //   right after every crossing. The stash is handed back where the sub actually closes
    //   (`ReleaseSubscribe` / `AbortTransfer`), or at the session's exit if the client quits in the window,
    //   so a chain of crossings still accumulates no refcount per hop.
    let is_overtaken = new_fence.is_stale_against(session.holder_fence);
    let demoting_home = if is_overtaken {
        store_cut(&session.hot, None);
        None
    } else {
        let to = HolderWord {
            holder: dest,
            fence: new_fence,
            resume_from_seq: marker_seq,
            cut: None,
        };
        move_to_holder(session, session_id, to, subject, outbox, roster)
    };
    // ONE `&mut` reach into the in-flight progress serves BOTH remaining steps (the stash write and the
    // buffer take), so the bound-check's unreachable-`None` shape is asserted exactly once.
    // The bound-check above guarantees `session.transfer` is Some (the in-flight transfer);
    // `expect` is the unreachable-arm shape.
    let progress = session
        .transfer
        .as_mut()
        .expect("bound-check above guarantees the in-flight transfer is present");
    progress.demoting_home = demoting_home;
    progress.head = None; // this commit said the same
    // (c) DRAIN the cut buffer to the now-authoritative dest as ordinary SessionInput, in
    // push order (== seq order: route_input's fetch_max dropped seq<=prev BEFORE buffering,
    // so the buffer is strictly increasing). `std::mem::take` empties it — the STRUCTURAL
    // drain-once guarantee: a redelivered CommitAuthority re-serves Committed via the gate
    // (above) AND finds the buffer empty, so it never re-drains. That SAME gate is what keeps the
    // (b2) stash exact under at-least-once delivery: a redelivered commit never re-enters here, so
    // `demoting_home` can never be overwritten with `Some(dest)` (which would strand the real source
    // claim) and `dest` is never claimed a third time.
    // Push order == seq order: `route_input`'s `fetch_max` returns `Deduped` for any
    // `seq <= prev` BEFORE the partition, so only a strictly-increasing subsequence is ever
    // buffered. The dest's own `last_applied_seq` dedup is the backstop regardless of order.
    let buffered = std::mem::take(&mut progress.dest_buffer);
    progress.given.clear(); // the record holds each of them
    give_the_inputs(session, session_id, buffered, outbox);
    Some(TransferControlAck::Committed { transfer })
}

/// Where a player is from now on: what a hand-over's commit and the directory's head of the player both say.
#[derive(Clone, Copy)]
struct HolderWord {
    holder: NodeId,
    /// The fence of the player's own record.
    fence: Fence,
    /// The newest input that the holder does not get any more.
    resume_from_seq: u64,
    /// The cut that stands after the move: none at a commit, and at a head the one that stood before it.
    cut: Option<SeqCut>,
}

/// ★ THE ONE MOVE OF A SESSION TO THE SHARD THAT HOLDS ITS PLAYER (HR3; F4; ruling PH50; the step 1 plan's §3.77 item 5): the
/// commit of a hand-over ([`apply_commit`]) and the head of a re-homed player ([`on_player_head`]) both use it.
/// - (a) AUTHORITATIVE OpenInputSlot: the holder seeds `last_applied_seq` = `resume_from_seq` (the cut's marker at a
///   commit), so the drained resume batch (marker+1..) applies in order and a `seq <= marker` replay is
///   rejected — closing the UnknownSession input-loss hole for the genuinely-distinct dest.
///   1c.8: it ALSO carries the transfer `subject` so the holder ADOPTS the transferred avatar (its Entity becomes
///   the dot's id). `holder_fence` is NOT carried — the holder learns it from its own directory HeadRead (pull-through).
/// - (b) THE swap: authority:=holder, the route's fence carried, the cut as the word leaves it (ONE atomic publish). The
///   session keeps `holder_fence`, the fence of the player's own record.
/// - (b2) RLM 5f-4e — closes D-34's A1 (composited-subs clause OWED): the player is now HOMED on the holder, so the
///   session's ROUTING TARGET ([`super::session_target`]) must follow authority. `Option::replace` points `home_shard` at the
///   holder and hands back the OLD home, whose claim is the caller's to keep or to release. The holder is CLAIMED for
///   the new HOME role. At a commit this is a SECOND claim on top of the Prepare-time crossing
///   claim (the refcount makes it idempotent-by-construction), and it is what keeps the dest routable
///   after `ReleaseSubscribe` releases the crossing one — without it a demand-spawned dest left the
///   roster the instant the demote tail landed and the player went blind again. Before this, `home_shard` was never
///   re-pointed at commit, so a post-crossing `Bye` detached at the SOURCE and leaked the dest's `SessionTable` entry.
/// - ★ What the gateway missed of the player before the move counts no more (F8-17b, [`super::seek`]).
/// - (b3) ★ THE PLAYER STANDS WHERE ITS STICK GOES (F8-15e; ruling PH83; the step 1 plan's §3.123 item 3 (a)): where the
///   holder's picture is open already, the player stands in it from this move on ([`avatar_stands_in`]); else the
///   holder's own word opens the picture, when the input slot reaches the holder. Before, a commit did not look: the
///   holder's word found the picture open and was refused, and the player's chain of realms stayed the older one.
///
/// **Example.** A player flies into the galaxy: the commit moves its stick to the galaxy's shard. The galaxy's shard dies
/// and the player is back in System 7: the head moves the stick to System 7's shard by the same steps. And a player who
/// walks out of the hull and back in at once finds the hull's picture open still: with the commit the player stands in
/// the hull, and the star system round the hull stays in the picture.
fn move_to_holder(
    session: &mut Session,
    session_id: SessionId,
    to: HolderWord,
    subject: DirectoryKey,
    outbox: &mut OutboundBox,
    roster: &mut RosterEdits,
) -> Option<NodeId> {
    let HolderWord {
        holder,
        fence,
        resume_from_seq,
        cut,
    } = to;
    let slot = SlotWord {
        resume_from_seq,
        subject,
        since: None,
    };
    let word = slot.says(session_id, session);
    push_to_shard(outbox, holder, MsgClass::Control, &word);
    session.slot = Some(slot); // said again until its answer (F8-16c)
    store_holder(&session.hot, holder, cut);
    session.holder_fence = fence;
    session.is_there = false; // until that computer says so (F8-16a)
    session.eye.missed = Default::default(); // (F8-17b)
    let open = session.subs.get(&holder);
    let open = open.filter(|record| record.state == SubState::Active);
    let stands = open.copied().zip(subject.transfer_subject_entity());
    if let Some((picture, entity)) = stands {
        avatar_stands_in(session, entity, picture.sub, picture.frame.realm(), outbox);
    }
    roster.claim.push(holder);
    session.home_shard.replace(holder)
}

/// ★ THE DIRECTORY'S HEAD OF A PLAYER: WHERE A RE-HOME TOOK IT (F4; ruling PH50; the step 1 plan's §3.77 item 5; it ends D-36).
/// The commit of a hand-over told this gateway which shard holds the player. When that shard dies, the directory gives the
/// player to another shard, and the orchestrator sends this head at that commit and at each re-drive. The session follows
/// it by the commit's own move ([`move_to_holder`]):
/// - The head is believed on its fence: it acts only where its fence is newer than the fence of the last move. So a late
///   head of an older hand-over moves nothing.
/// - ★ It acts also while a newer hand-over stands before its own commit (F8-15e part (f), ruling PH83; the step 1 plan's
///   §3.123): the player is at the holder, and that hand-over starts there. Its cut stays, and the inputs behind the cut
///   still wait for its destination. (Before, the head did nothing then, and no head came after it: the player saw no
///   picture until the next one opened, and where the hand-over was given up the stick stayed with a dead shard.)
/// - Where it names that hand-over's own destination, it is the news of the commit that comes, and it waits for that
///   commit ([`TransferProgress::head`]).
/// - Each open hand-over past its commit takes the new holder as its destination where the route leaves it, so its wait
///   for the picture reads a living shard ([`recompute_delivery_watermarks`]) and the hand-over ends.
/// - Where the holder's picture is open, the avatar stands in it again (the move's own step). The frames that the open
///   picture delivered before this move do not count for the wait: the holder can be a new process with the number of the
///   old one (★ ADDED, §3.80).
/// - The picture of the shard that the player leaves closes, where one is open.
/// - ★ Where the gateway looks for the player, and the head says that nobody has them, the session ends, and the player reads why (F8-17b, [`super::seek`]).
///
/// The inputs that went to the dead shard are lost with it; the input slot resumes at the newest input that this gateway
/// sent away. ★ Where a cut stands, that is the cut's own marker (F8-15e, a review's finding): the inputs behind the cut
/// still wait here, and this holder gets them where the commit that comes is older than the head ([`apply_commit`]). No
/// walk: the index finds the session by its player. Each head is counted, moved or not.
///
/// **Example.** A player flies from System 7 into the galaxy, the galaxy's shard dies, and the player is back in System 7 at
/// fence 3. This head moves the stick to System 7's shard, and the player stops when its stick is let go.
pub(crate) fn on_player_head(
    entity: EntityId,
    record: Option<OwnerRecord>,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let named = sessions.by_entity.get(&entity).copied();
    let held = named.and_then(|id| sessions.by_session.get(&id));
    let lost = held.filter(|session| super::seek::nobody_has(session, record, config));
    if let Some(client) = lost.map(|session| session.client) {
        super::seek::ends_with_no_body(client, (entity, record), config, sessions, stats, outbox);
        return;
    }
    let session = named.and_then(|id| sessions.by_session.get_mut(&id));
    let (Some(session_id), Some(session), Some(record)) = (named, session, record) else {
        stats.player_heads_idle += 1; // no session of the player is here, or no shard holds it
        return;
    };
    if !session.holder_fence.is_stale_against(record.fence) {
        stats.player_heads_idle += 1; // an older word, or the same one again
        return;
    }
    let holder = record.authority.node();
    if let Some(tp) = session.transfer.as_mut().filter(|tp| !tp.committed()) {
        if tp.dest == holder {
            stats.player_heads_idle += 1;
            let newer = tp
                .head
                .filter(|held| record.fence.is_stale_against(held.fence));
            tp.head = newer.or(Some(record));
            return;
        }
        tp.source = holder;
    }
    stats.player_heads_applied += 1;
    let left = session_target(session, config);
    let cut = session.hot.route.load().cut;
    let read = session.hot.last_input_seq.load(Ordering::Relaxed);
    let to = HolderWord {
        holder,
        fence: record.fence,
        resume_from_seq: cut.map_or(read, |cut| cut.marker_seq),
        cut,
    };
    let subject = DirectoryKey::Entity(entity);
    let mut roster = RosterEdits::default();
    let home_left = move_to_holder(session, session_id, to, subject, outbox, &mut roster);
    roster.release.push(home_left);
    // ★ F6-5 (ruling PH68; §3.98 item 4 (a)): each open hand-over whose destination is the shard that the route leaves
    // takes the holder as its destination (the newest one, as before F6-5, and an earlier one that the same death
    // left); an earlier hand-over toward another shard keeps its own. Example: a player walks from System 7 into the
    // galaxy and on into System 8, and System 8's shard dies: the second hand-over waits for System 7's picture, and the
    // first one still waits for the galaxy's.
    let past = session.open_progress_mut().filter(|tp| tp.committed());
    for progress in past.filter(|tp| tp.dest == left) {
        roster.claim.push(holder);
        let dest_left = std::mem::replace(&mut progress.dest, holder);
        roster.release.push(Some(dest_left));
    }
    // ★ F6-4 (ruling PH74; the step 1 plan's §3.104 item 3 (a)): a frame that reached the session before this move does not
    // count for a hand-over toward the holder (§3.80's rule, on the hand-over's own flag).
    for progress in session.open_progress_mut().filter(|tp| tp.dest == holder) {
        progress.own_picture_seen = false;
    }
    sessions.apply_roster(config, roster);
    if left != holder {
        sessions.close_sub(session_id, left, config, outbox, stats);
    }
}

/// `ThawSource` (step 4): the `FreezeSource` compensator — input resumes to the source, ★ and the inputs that waited behind
/// the cut go there first (F8-16a, rule 18; [`give_the_inputs`]).
/// Clears the cut ONLY for the matching in-flight transfer
/// (ROB-THAW-UNBOUND-STORE): a thaw naming a different/absent transfer must NOT touch the
/// route, else it would clobber the in-flight transfer's LIVE cut (live since 1c.3). A thaw
/// against a never-frozen source is a correct no-op (the source never stopped), so it ALWAYS
/// acks `SourceThawed` (even unbound — counted — so the saga's thaw compensator can always
/// complete), but only the BOUND case stores the route. The live mirror image of `apply_freeze`.
fn apply_thaw(
    session: &mut Session,
    transfer: TransferId,
    stats: &mut GatewayStats,
    waited: &mut Option<Waited>,
) -> Option<TransferControlAck> {
    let thawed = session.transfer.as_mut();
    let thawed = thawed.filter(|tp| tp.transfer == transfer);
    stats.transfer_unroutable += u64::from(thawed.is_none());
    *waited = thawed.map(|tp| Waited {
        head: None, // it stays with the hand-over, which ends at its abort
        inputs: std::mem::take(&mut tp.dest_buffer),
    });
    Some(TransferControlAck::SourceThawed { transfer })
}

/// `AbortTransfer` (step 5, terminal): `PrepareSubscribe`'s compensator — tear down the dest
/// ghost. In 1c.2 `PrepareSubscribe` built no ghost (`Ready` stub), so teardown is inert on
/// session state and the route is untouched (the source stayed authoritative). NOT a
/// disconnect: the `Session`/`phase` are untouched. Prunes ONLY the matching in-flight
/// transfer (CP-1: an abort for transfer B must never clobber a live transfer A). An abort
/// is an IDEMPOTENT terminal: a redelivered abort, or an abort for a transfer this gateway
/// never held, is a benign no-op re-ack — NOT a routing failure (F2: it is uncounted, so
/// `transfer_unroutable` stays about genuine failures). Always acks `Aborted`.
fn apply_abort(
    session: &mut Session,
    transfer: TransferId,
    waited: &mut Option<Waited>,
) -> Option<TransferControlAck> {
    // Prune ONLY the matching transfer: the newest, or ★ F6-5 an earlier one (ruling PH68; §3.98 item 4 (a)), which has
    // no cut of its own (it passed its commit).
    //
    // ROB-1c3: the end of the newest one clears any installed cut LOCALLY (the last step of `on_transfer_control`). The saga
    // emits ThawSource before
    // AbortTransfer over reliable CONTROL, so today the cut is usually already clear —
    // but abort must be LOCALLY fail-safe, not borrow that ordering: once the cut READ
    // goes live (1c.5) a survived cut becomes a live mis-route, and Slice-2/warp abort
    // producers need not preserve Thaw-before-Abort. `store_cut(None)` is idempotent
    // (a no-op when the cut is already clear), so it is safe on every abort path.
    *waited = session.end_progress(transfer);
    tracing::debug!(
        transfer = transfer.0,
        "AbortTransfer tears down the dest ghost (inert in 1c.2 — no ghost) + clears any cut"
    );
    Some(TransferControlAck::Aborted { transfer })
}

/// `ReleaseSubscribe` (step 6, the SUCCESS teardown of the demote tail): close the source
/// subscription after demote grace and ack `Released` so the saga reaches `Done`. The cut is
/// already `None` (cleared at `CommitAuthority`'s `store_holder`) and the dest buffer was
/// take-drained there, so the ONLY post-commit remnant to clear is `session.transfer` — pruned
/// here ONLY when bound to THIS transfer (mirroring `apply_abort`'s prune). A stray re-ack of an
/// absent/torn-down transfer is a clean no-op-and-ack: it touches no state and still acks
/// `Released`, so an at-least-once redelivery is idempotent without polluting the journal (the
/// record-then-send guard sees `session.transfer == None` and skips the write, exactly as on
/// `apply_abort`). NOT a routing failure (uncounted) — `transfer_unroutable` stays about genuine
/// failures. Always acks `Released`.
fn apply_release(
    session: &mut Session,
    transfer: TransferId,
    waited: &mut Option<Waited>,
) -> Option<TransferControlAck> {
    // Prune ONLY the matching transfer (the last remnant): the newest, or ★ F6-5 an earlier one (ruling PH68; §3.98
    // item 4 (a)). Where its commit never came here, its cut leaves with it (F8-15e part (f)).
    *waited = session.end_progress(transfer);
    tracing::debug!(
        transfer = transfer.0,
        "ReleaseSubscribe closes the source subscription (demote tail) + clears session.transfer"
    );
    Some(TransferControlAck::Released { transfer })
}

// S3 — THE CUT-MARKER OBSERVER IS RETIRED. The cut is now driven ENTIRELY server-side:
// `apply_request_cut` self-acks `CutConfirmed` (server-timed advance) and `apply_freeze` derives
// the real input-cut seq from `last_input_seq` at install time. A client's stamped `CUT_MARKER`
// (which the OLD client still emits on a `ServerControlMsg::RequestCut`) no longer drives anything
// — it is an ordinary input routed by `route_input` like any other, so the former `on_cut_marker`
// per-input observer (a cold `peek_is_cut_marker` decode for every mid-transfer input) is DELETED.
//
// This is what makes MULTI-HOP durable crossings work: on hop 2+ the client's session stays bound
// to the FIRST shard's port, so its marker never reaches the current authority's saga — under the
// old marker-driven cut that starved the `Cutting` step into `CutTimeout`→abort. Server-timing the
// cut removes that client dependency entirely. The `TransferProgress::cut_requested` field is kept
// (set by `apply_request_cut`) as the F1 phase-order record, harmless now that no observer reads it.
