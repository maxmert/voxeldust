//! THE STANDING RE-HOME: recovering a subject whose owner is confirmed gone.
//!
//! Owns: the adopt envelope, the target selection (the LIVE directory head of the subject's realm —
//! never a realm-blind pick), the deterministic replay-stable transfer id a recovery mints, and the
//! queue drain that starts one.
//!
//! Does NOT own: the decision that an owner is gone (`liveness`) or the sequence that follows
//! (`execute` runs the same FSM every other transfer runs). A re-home is not a second machinery — it
//! is the same saga started by a different trigger (HR3).

use super::{
    BatchGo, Deaths, LiveSaga, NoCopyRun, PendingReHome, SagaRuntimeRes, before_proof,
    commit_result, dead_budget_elapsed, run_to_quiescence,
};
use std::collections::BTreeMap;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{BatchId, EpochId, Fence, NodeId, SessionId, TransferId, UniverseTick};
use vd_sim::capability::{CapRequest, ShardProfile};
use vd_sim::directory::DirectoryCore;
use vd_sim::io::MsgClass;
use vd_sim::runtime::OutboundBox;
use vd_sim::saga::{self, BatchHandoffPhase, SagaCtx, SagaEvent, SagaState, SagaTuning};
use vd_wire::intershard::{
    InterShardFlow, RE_HOME_STEP, ReHomeCmd, ReHomeState, namespaced_transfer_id,
};
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};

/// Build the `ReHome` adopt envelope the saga ships to a re-home `target` (D-37). Returns `None` (a
/// no-op) for a subject that names no entity or a missing flushed pose. ★ An exterior walk's `Ship` key names its hull
/// (F1; the step 1 plan's §3.37 item 1), by the crossing's own rule (`crossing::subject_entity`). A DEDICATED arm (NOT
/// `Promote`): the target
/// RECONSTRUCTS the subject from the carried [`ReHomeState`], having no pre-existing ghost. `new_fence` is the
/// post-CAS authority fence (fence rule 1). Monomorphic helper so the executor arm stays branchless (HR5).
/// ★ THE THING'S OWN BYTES RIDE WITH ITS POSE (ruling PH33; the step 1 plan's §3.33 item 3): the bytes the source
/// flushed, kept by the saga beside the pose, verbatim, whatever the thing's kind ([`rehome_state`]).
pub(crate) fn build_rehome(
    ctx: &SagaCtx,
    new_fence: Fence,
    flush_pose: Option<StampedPose>,
    flush_state: &[u8],
    epoch: EpochId,
) -> Option<InterShardFlow> {
    let _entity = super::crossing::subject_entity(ctx)?;
    // VERBATIM, in the source's own frame — see `build_crossing` for the whole reason. The re-home adopt is
    // the second place a pose enters a shard, and it is the receiver there that converts.
    let pose = flush_pose?;
    Some(InterShardFlow::ReHome(ReHomeCmd {
        transfer: ctx.transfer,
        universe_epoch: epoch,
        subject: ctx.subject,
        new_fence,
        step_id: RE_HOME_STEP,
        state: rehome_state(pose, flush_state),
        source: ctx.source,
    }))
}

/// ★ THE RE-HOME'S PAYLOAD (ruling PH33; the step 1 plan's §3.33 item 3): the flushed pose with the thing's own flushed bytes,
/// verbatim, when the saga holds bytes; the pose alone when it holds none (a saga an older build wrote). The orchestrator
/// never reads the bytes: it cannot tell a player's records from any other kind's.
///
/// **Example.** A player hovers into a hull's realm and the hull's shard dies after the commit: the saga holds the player's
/// pose and its 104 bytes, and the re-home carries both to the home planet's shard.
#[must_use]
pub(crate) fn rehome_state(pose: StampedPose, flush_state: &[u8]) -> ReHomeState {
    if flush_state.is_empty() {
        ReHomeState::PoseOnly(pose)
    } else {
        ReHomeState::PoseAndState {
            pose,
            state: flush_state.to_vec(),
        }
    }
}

/// Push the re-home adopt to `target` if one can be built (a subject that names an entity + a stashed pose), else a LOUD
/// no-op (mirrors `emit_crossing`). Holds the Some/None branch (covered both ways by unit tests) so the
/// executor arm stays a branchless dispatch (HR5).
/// ★ Each re-home brings its subject's head right after it, whatever the thing is (slice 2's part 2d;
/// `crossing::push_head_after`).
#[allow(clippy::too_many_arguments)] // the envelope's own facts, and the directory that its head is read from
pub(crate) fn emit_rehome(
    ctx: &SagaCtx,
    new_fence: Fence,
    target: NodeId,
    flush_pose: Option<StampedPose>,
    flush_state: &[u8],
    epoch: EpochId,
    dir: &DirectoryCore,
    outbox: &mut OutboundBox,
) {
    match build_rehome(ctx, new_fence, flush_pose, flush_state, epoch) {
        Some(rehome) => {
            outbox.push_flow(target, MsgClass::Saga, &rehome);
            super::crossing::push_head_after(true, target, ctx.subject, dir, outbox);
        }
        None => tracing::warn!(
            transfer = ctx.transfer.0,
            "ReHomeAdopt skipped: a subject that names no entity, or no flushed pose"
        ),
    }
}

/// Whether the DEST is the holder-of-record of a loose hand-over's batch in this phase, so its fate decides
/// and a dead source brings no resolution (the caller's `defer_to_dest`). Total over the phases, so a new
/// phase must be classified here. Monomorphic (HR5).
/// - ★ D2b (slice 2; ruling PH48; the step 1 plan's §3.60 item 3 and §3.61) `PromoteAlone`: always. The saga
///   resolved the dead source once and promotes the dest alone; a dead source there gives a timeout (the
///   promote again), never a second resolution. Example: System 7 died after the galaxy adopted its crate; each
///   later deadline sends the galaxy the promote again until the galaxy proves it, or until the galaxy dies.
/// - The other phases: never (the source's death resolves them). ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part
///   (d)): `KeepAtSource` too: the destination refused the batch and holds nothing of it. ★ F8-16b (ruling PH83; the step 1
///   plan's §3.124 part A2): and `AwaitAdopt`, always: the word of a destination that took the batch moves the saga on in
///   the step that reads it, before a deadline is judged.
pub(crate) fn dest_holds_the_batch(phase: BatchHandoffPhase) -> bool {
    match phase {
        BatchHandoffPhase::PromoteAlone => true,
        BatchHandoffPhase::AwaitAdopt
        | BatchHandoffPhase::AwaitRelease
        | BatchHandoffPhase::AwaitPromote
        | BatchHandoffPhase::AwaitComplete
        | BatchHandoffPhase::KeepAtSource => false,
    }
}

/// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (d)): whether a deadline of a loose hand-over in `phase` reads
/// its destination's death. Not in `KeepAtSource`: the destination refused the batch and holds nothing of it, so its
/// death changes nothing, and no abandon may destroy the thing that the source keeps (the deadline sends the keep
/// again). Monomorphic (HR5).
pub(crate) fn reads_dest_death(phase: BatchHandoffPhase) -> bool {
    match phase {
        BatchHandoffPhase::KeepAtSource => false,
        BatchHandoffPhase::AwaitAdopt
        | BatchHandoffPhase::AwaitRelease
        | BatchHandoffPhase::AwaitPromote
        | BatchHandoffPhase::AwaitComplete
        | BatchHandoffPhase::PromoteAlone => true,
    }
}

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1 (lllllllllllll)): THE EVENT OF A SOURCE THAT IS SILENT
/// past its budget and D-3's horizon, phase by phase. `holds_none`: the source can hold no copy of the thing any more,
/// because its process ended (the launcher's word), or another computer holds the realm that the thing left (a computer that
/// comes back to a realm that is not its own drops the realm's loose things, F8-3). Each other silent source can be a
/// living computer behind a broken cable, and it still holds what it held. Total over the phases, so a new phase must be
/// classified here. Monomorphic (HR5).
/// - The destination said that it holds the batch, and no proof of its promote came: it is promoted alone, whatever became
///   of the source.
/// - The proof came (`AwaitComplete`): the end only where the source can hold no copy.
/// - The source can hold the only copy (`AwaitAdopt`, `KeepAtSource`): the counted loss only where it can hold none.
/// - Else nobody knows: [`SagaEvent::SourceSilent`].
///
/// **Example.** System 7's cable breaks behind its crate, and the galaxy took the crate alone. While nobody hears System 7,
/// the hand-over waits. If the cluster gives System 7's realm to another computer, the hand-over ends: the computer behind
/// the broken cable drops its things when it hears that.
fn event_of_a_silent_source(phase: BatchHandoffPhase, holds_none: bool) -> SagaEvent {
    match (phase, holds_none) {
        (
            BatchHandoffPhase::AwaitRelease
            | BatchHandoffPhase::AwaitPromote
            | BatchHandoffPhase::PromoteAlone,
            _,
        )
        | (BatchHandoffPhase::AwaitComplete, true) => SagaEvent::SourceUnreachable,
        (BatchHandoffPhase::AwaitAdopt | BatchHandoffPhase::KeepAtSource, true) => {
            SagaEvent::SourceUnreachablePreAdopt
        }
        (
            BatchHandoffPhase::AwaitAdopt
            | BatchHandoffPhase::KeepAtSource
            | BatchHandoffPhase::AwaitComplete,
            false,
        ) => SagaEvent::SourceSilent,
    }
}

/// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): WHAT A DEADLINE OF A HAND-OVER READS ABOUT ONE PARTY.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PartyDeath {
    /// The party is not dead: no evidence, a run short of `n`, or an inbound that cleared it, and no word of its end.
    Alive,
    /// The party is dead, but its abort budget or D-3's reassign horizon of its latched death has not passed.
    Waiting,
    /// The party is dead, past its budget, and nothing of it can act any more: a dead-shard rule acts.
    Past,
}

/// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): THE ONE READING OF A PARTY'S DEATH at a hand-over's deadline,
/// for every dead-shard rule, whatever the thing and the realms. The death is the LATCH (never a pulse), and a rule
/// acts only where BOTH terms passed: the abort `budget` from the first deadline that saw the death (the anchor, kept
/// by [`dead_budget_elapsed`]; D-37's cell 1 passes 0), and D-3's reassign `horizon` from the death's first notice
/// ([`Deaths::over`]; 0 where the renewals are off). The anchor is touched only for a dead party, as before. Bitwise
/// `&` (HR5): both terms are always read.
///
/// ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (d)): THE LAUNCHER'S CERTAIN WORD NEEDS NO HORIZON. A party
/// whose process ended is dead without a latch, and nothing of it can act, so only the budget is left. Before, the
/// launcher's word waited for the horizon as a guess does (F8-2), 7 seconds in the cloud set.
///
/// **Example.** The galaxy's shard dies. Its first notice comes at tick 1 007, its latch at tick 1 031: the deadlines from
/// tick 1 032 read `Waiting`, and the first deadline after tick 1 147 reads `Past`.
fn party_death(
    deaths: &Deaths<'_>,
    anchor: &mut Option<(NodeId, UniverseTick)>,
    node: NodeId,
    now: UniverseTick,
    budget: u64,
) -> PartyDeath {
    if !deaths.dead(node) {
        return PartyDeath::Alive;
    }
    let budget_passed = dead_budget_elapsed(anchor, node, now) >= budget;
    let over = deaths.over(node, now);
    if budget_passed & over {
        PartyDeath::Past
    } else {
        PartyDeath::Waiting
    }
}

/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): WHO HOLDS WHAT A HAND-OVER NAMES, as the directory says it in the
/// step of a deadline. No record (`None`) says nothing about a living computer.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HeldBy {
    /// The holder of the thing. A loose thing has no record.
    pub(crate) thing: Option<NodeId>,
    /// The holder of the realm of the thing's flushed place.
    pub(crate) place: Option<NodeId>,
    /// The holder of the realm that a loose thing leaves.
    pub(crate) left: Option<NodeId>,
    /// The holder of the realm that the thing goes into.
    pub(crate) entered: Option<NodeId>,
}

/// Whether the directory names another computer than `node` as the holder ([`HeldBy`]).
fn moved_on(holder: Option<NodeId>, node: NodeId) -> bool {
    holder.is_some_and(|now| now != node)
}

/// The holder of the realm in which a player's or a ship's record stands behind its commit: the realm that it goes into, and behind
/// a re-home (`rehome_target`) the realm of its flushed place.
fn realm_of_the_thing(rehome_target: Option<NodeId>, held: &HeldBy) -> Option<NodeId> {
    if rehome_target.is_some() {
        held.place
    } else {
        held.entered
    }
}

/// The event of a re-home onto `target`; with no living target the hand-over waits.
fn re_home_to(target: Option<NodeId>) -> SagaEvent {
    target.map_or(SagaEvent::Timeout, |target| SagaEvent::ReHomeTo { target })
}

/// ★ THE ADDRESS OF A LOOSE THING'S HAND-OVER FOLLOWS ITS REALM (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4). The
/// hand-over `live` goes into a realm, and `now_with` is that realm's record. While no proof came that the thing lives there
/// ([`before_proof`]), and where another computer has the realm now, that computer is the hand-over's destination from here on, at
/// the realm's new fence. The number of the old computer's copy is forgotten, so the next promote asks the new computer what it
/// holds. It gives back the go-decision for that computer, which the caller writes in place of the first one
/// ([`note_go`](super::note_go)); `None`: the address stays. One record, read at the hand-over's own deadline; no walk.
///
/// A realm goes to another computer only where the old one can act no more (D-3's horizon, or its process ended), and with the
/// realm the old one loses each loose thing in it. The new computer reads the realm's own file, so it alone knows whether the
/// thing came to rest there. So the source neither keeps its copy here nor gives it up: the new computer says which. No record
/// says nothing: a computer that comes back takes its realm again, with its things.
///
/// ★ WHERE THE REALM'S NEXT COMPUTER COMES LATER THAN THE HAND-OVER WAITS, THE CRATE IS GIVEN UP FIRST ([`rehome_event_for`]; D-7d's
/// first choice; D-PHYS-1 (oooo); FOUND by a review): always behind a broken cable, because the hand-over's end and the realm's
/// move read one horizon and the next computer starts behind it; and behind a crash where the next one runs later than about a
/// second.
///
/// **Example.** A ship gives a crate to a star system, and in that moment the star system's program crashes. The next one runs 0.8
/// seconds later, and the orchestrator asks that one for the crate. It has the crate where it lies in the star system's file. If
/// not, the ship gives the crate once more, to that computer.
pub(crate) fn goes_on_with_its_realm(
    live: &mut LiveSaga,
    now_with: Option<OwnerRecord>,
) -> Option<BatchGo> {
    let SagaState::BatchHandoff { phase, .. } = live.state else {
        return None;
    };
    let waits = before_proof(live.state);
    let now = now_with.filter(|now| waits & (now.authority.node() != live.ctx.dest))?;
    let (dest, fence) = (now.authority.node(), now.fence);
    live.ctx.dest = dest;
    live.ctx.expected_fence = fence;
    live.state = SagaState::BatchHandoff {
        phase,
        new_fence: fence,
    };
    live.adopt = None;
    Some(BatchGo {
        batch: BatchId(live.ctx.transfer),
        fence,
        source: live.ctx.source,
        dest,
    })
}

/// ★ A WORD COUNTS ONLY FROM THE COMPUTER THAT HAS THE REALM (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): whether the
/// directory names the computer `from` as the holder of the realm in which the thing of `live` stands. That is the realm that the
/// thing goes into; behind a re-home it is the realm of its flushed place. Where nobody has the realm, no word counts: a computer
/// that lost its realm drops the loose things in it, and it moves no player and no ship. The next deadline asks again. One lookup; no
/// walk.
///
/// **Example.** The planet's computer took a crate and said so into a broken cable. The cable is whole again, and that word comes
/// three ticks after another computer took the planet. It ends nothing: the old computer drops the crate when it hears of the other
/// one.
pub(crate) fn speaks_for_its_realm(dir: &DirectoryCore, live: &LiveSaga, from: NodeId) -> bool {
    let realm = match live.state {
        SagaState::Promoting {
            rehome_target: Some(_),
            ..
        } => live.flushed_pose.map(|pose| pose.frame.realm()),
        _ => Some(live.ctx.to_realm),
    };
    let record = realm.and_then(|realm| dir.head(DirectoryKey::Realm(realm)));
    record.is_some_and(|record| record.authority.node() == from)
}

#[allow(clippy::too_many_arguments)] // the dead-aware decision needs the full saga + liveness + roster context
pub(crate) fn rehome_event_for(
    state: &SagaState,
    ctx: &SagaCtx,
    deaths: &Deaths<'_>,
    dead_observed_since: &mut Option<(NodeId, UniverseTick)>,
    tuning: &SagaTuning,
    now: UniverseTick,
    roster: &BTreeMap<NodeId, ShardProfile>,
    req: &CapRequest,
    held: &HeldBy,
) -> SagaEvent {
    let budget = tuning.abort_deadline_ticks;
    match state {
        // D-7d / R-6d3c transient batch hand-off: dest-dead abandons the source's retained copy; source-
        // dead splits BY PHASE — a POST-adopt phase self-promotes the dest (zero loss), PRE-adopt
        // `AwaitAdopt` discards-to-dest + counts the loss (`SourceUnreachablePreAdopt`, R-6d3c). BOTH the
        // source-dead and dest-dead resolutions are DESTRUCTIVE now (self-promoting an unadopted batch, or
        // discarding+accounting a loss, are both irreversible), so BOTH are budget-gated on
        // `abort_deadline_ticks` measured from `dead_observed_since` — a source that RESTARTS within budget
        // delivers via its durable outbox replay FIRST (the two recoveries race; the budget picks the
        // restart winner). R-6d3c ADDED the source-dead budget-gate (the former immediate self-promote
        // could not lose a race, but the AwaitAdopt discard MUST give the restart a chance).
        // ★ CORRECTED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): a silent source is counted as lost only
        // where it can hold no copy any more. A source that is only cut off keeps the thing (`event_of_a_silent_source`).
        SagaState::BatchHandoff { phase, .. } => {
            // Where the DEST is the holder of the batch, its fate decides and not the source's: a dead source resolves
            // nothing there, or it would do so again at each deadline and the dest's own death would never be read.
            // ★ D2b (slice 2; the step 1 plan's §3.61): `PromoteAlone` defers to the dest (`dest_holds_the_batch`), so the
            // dead-source resolution counts once.
            // ★ F8-16b (ruling PH83; the step 1 plan's §3.124 part A2): CA-1's case (`AwaitAdopt` with an adopted batch) is
            // gone with its flag: the dest's word moves the saga to `AwaitRelease` before the deadlines are judged, so a
            // saga in `AwaitAdopt` is one whose dest never said that it took the batch.
            let defer_to_dest = dest_holds_the_batch(*phase);
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): a source whose realm another computer holds can
            // hold no copy of the thing any more, so it reads as a process that ended: no latch and no horizon, the budget
            // alone. No record of that realm says nothing: a computer that is cut off comes back with its things.
            let moved = moved_on(held.left, ctx.source);
            let holds_none = |node: NodeId| moved | (deaths.ended)(node);
            let of_source = Deaths {
                ended: &holds_none,
                ..*deaths
            };
            // ★ F8-1 (§3.89 item 3): a party's death is its latch, past the budget AND D-3's reassign horizon; the
            // source is never read while the dest holds the batch (reading it would re-anchor the budget and wedge).
            let source = if defer_to_dest {
                PartyDeath::Alive
            } else {
                // Keyed by ctx.source so a dest-dead-then-source-dead cause-switch re-anchors (does NOT
                // measure the source's restart-race budget from the dest's stale first-dead observation).
                party_death(&of_source, dead_observed_since, ctx.source, now, budget)
            };
            match source {
                // PRE-adopt: the dest never said that it took the batch → discard-to-dest + count the source-crash loss.
                // POST-adopt: the dest provably holds the batch → zero-loss self-promote. ★ F8-16c: each phase by
                // [`event_of_a_silent_source`]. A wait keeps its anchor, so the first deadline that knows that the source
                // can hold no copy ends the hand-over.
                PartyDeath::Past => {
                    let event = event_of_a_silent_source(*phase, holds_none(ctx.source));
                    *dead_observed_since =
                        dead_observed_since.filter(|_| event == SagaEvent::SourceSilent);
                    event
                }
                // A cheap re-drive while the restart-race budget and the horizon accrue.
                PartyDeath::Waiting => SagaEvent::Timeout,
                // ★ F8-10 (§3.109 part (d)): in `KeepAtSource` the destination's death is not read; the deadline sends
                // the keep again.
                PartyDeath::Alive if !reads_dest_death(*phase) => {
                    *dead_observed_since = None;
                    SagaEvent::Timeout
                }
                // The dest's death — the DESTRUCTIVE gate (a recoverable blip that clears in time never abandons a
                // healthy dest): it abandons the source's retained copy + tombstones, also where both are dead (via
                // `defer_to_dest`).
                PartyDeath::Alive => {
                    match party_death(deaths, dead_observed_since, ctx.dest, now, budget) {
                        PartyDeath::Past => SagaEvent::DestUnreachable,
                        // A cheap re-drive while the budget and the horizon accrue (a corpse won't ack).
                        PartyDeath::Waiting => SagaEvent::Timeout,
                        PartyDeath::Alive => {
                            *dead_observed_since = None; // neither latched dead (or deferring to a LIVE dest) → re-drive
                            SagaEvent::Timeout
                        }
                    }
                }
            }
        }
        // D-37 CELL 1: a POST-commit `Demoting` saga whose SOURCE is confirmed dead self-promotes the
        // already-committed live dest (the ordered Demote toward the corpse will never ack). NON-destructive
        // — the directory already committed authority to the dest — so the cheap redrive deadline, no
        // budget. A live-but-slow source only re-drives (record_ack clears the evidence before confirmation).
        // ★ F8-1 (§3.89 item 3): no budget (0), but D-3's reassign horizon: the dest takes the thing only when the dead
        // source has fenced its realm by D-3's own bound (before F8-1 it acted inside the pulse: N10's mechanism).
        SagaState::Demoting { .. } => {
            match party_death(deaths, dead_observed_since, ctx.source, now, 0) {
                PartyDeath::Past => {
                    *dead_observed_since = None;
                    SagaEvent::SourceUnreachable
                }
                PartyDeath::Waiting => SagaEvent::Timeout,
                PartyDeath::Alive => {
                    *dead_observed_since = None;
                    SagaEvent::Timeout
                }
            }
        }
        // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A (c)): a re-home of a run of "no copy" answers that
        // waits for its first destination's answer to the order to demote reads that destination's death as D-37's cell
        // 1 reads a dead source in `Demoting`: no budget, D-3's reassign horizon. Past it the dead shard has paused its
        // realm by D-3's own bound (F8-3), so no copy there steps, and the target adopts (`DestUnreachable`). A live
        // destination only re-drives the order.
        SagaState::ReHomeDemoting { .. } => {
            match party_death(deaths, dead_observed_since, ctx.dest, now, 0) {
                PartyDeath::Past => {
                    *dead_observed_since = None;
                    SagaEvent::DestUnreachable
                }
                PartyDeath::Waiting => SagaEvent::Timeout,
                PartyDeath::Alive => {
                    *dead_observed_since = None;
                    SagaEvent::Timeout
                }
            }
        }
        // D-37 CELL 2: a POST-commit `Promoting` saga whose committed DEST is confirmed dead FORWARD
        // re-homes onto a live capability-matched target — the dead dest can never `PromoteAck`, and
        // (unlike CELL 1's Demoting source-death) there is no already-committed live owner to self-promote
        // (the dest IS the committed owner). DESTRUCTIVE-budget gated exactly like the BatchHandoff dest-dead
        // ladder (the CSCALE-1 cure: `dead_observed_since` so a recoverable blip that clears in time never
        // re-homes a healthy dest). Once past budget, `select_rehome_target` picks THE live directory
        // owner of the stashed pose's realm — the one node that can place the pose (Stage-C fix; the
        // old lowest-live-roster pick sent the subject to a shard that refused the foreign frame):
        // Some(target) ⇒ `ReHomeTo` (the FSM bumps the fence to `target`); None (no placeable live
        // owner) ⇒ `Timeout`, the saga stays PARKED (honest RED, never a re-home a receiver refuses).
        //
        // ⚠️ The liveness check is on `subject_owner` — the CURRENT directory owner — NOT `ctx.dest` (the
        // original, now-stale dest). After ONE re-home the directory names the LIVE target, so a later fire
        // sees a LIVE owner ⇒ no re-home ⇒ the fence does NOT run away (the saga then merely re-drives until
        // the target's ack and, for a player, its picture's delivery come; ★ D-36 CURED by F4: each re-drive tells the
        // gateway where the player is). Checking `ctx.dest` would re-home EVERY fire (it stays
        // dead forever), bumping the fence past the journal-gated adopt into a FenceMismatch.
        //
        // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): THE REALM WENT TO ANOTHER COMPUTER. The thing stands in the
        // realm that it goes into, and behind a re-home in the realm of its flushed place. Where another computer than the
        // thing's holder has that realm, the holder has no realm for it, and no word of the holder can end the hand-over, dead
        // or alive. So the thing goes to the living holder of the realm of its flushed place, as where its holder is dead: down,
        // that is the realm's new computer; up, the computer of the realm that it left. One re-home answers one move: behind it
        // the record names the holder of that realm.
        SagaState::Promoting { rehome_target, .. } => match held.thing {
            // ★ F7-7, (uuuuu)'s CURE (ruling PH72; the step 1 plan's §3.102 item 3 (c)): NO RECORD, NO OWNER, so no death
            // to read. While a hand-over names a key no reaper revokes it (F8-2), so the record of a durable thing goes
            // only by its holder's own revoke (a log-out), and F6-2's rule ends the hand-over when the session's head
            // goes too. Before F7-7 the scan read the dead first destination here, re-homed toward the realm of the
            // flushed place, and the commit lost (`Aborted { CasLost }`).
            None => {
                *dead_observed_since = None;
                SagaEvent::Timeout
            }
            Some(owner) if moved_on(realm_of_the_thing(*rehome_target, held), owner) => {
                *dead_observed_since = None;
                re_home_to(select_rehome_target(req, held.place, roster, deaths))
            }
            Some(owner) => match party_death(
                deaths,
                dead_observed_since,
                // Keyed by the owner (the committed dead dest); a Promoting saga only ever times this
                // one participant, but the keyed anchor keeps the budget honest if the owner ever changes.
                owner,
                now,
                budget,
            ) {
                PartyDeath::Past => {
                    re_home_to(select_rehome_target(req, held.place, roster, deaths))
                }
                // A cheap re-drive while the budget and the horizon accrue (a dead dest won't ack).
                PartyDeath::Waiting => SagaEvent::Timeout,
                PartyDeath::Alive => {
                    *dead_observed_since = None; // dest healthy/recovered → clear stale budget, re-drive
                    SagaEvent::Timeout
                }
            },
        },
        // Every other phase (pre-commit + the forward-only Swapping/Releasing tail + the transient ReHoming
        // CAS-in-flight) → the idempotent Timeout re-drive.
        _ => SagaEvent::Timeout,
    }
}

/// D-37 target selection (Stage-C fix of the realm-blind pick): the forward-re-home target is THE
/// LIVE DIRECTORY OWNER OF THE POSE'S OWN REALM — the one node in the world that can lawfully place
/// the stashed pose (the receiver's `place_arriving_pose` accepts only its own frame and its direct
/// children's; the flushed pose is VERBATIM in the SOURCE realm's frame, so the source realm's
/// current owner is the placeable target — usually the source shard itself, or whoever the realm
/// re-homed to since). The old selection — the lowest live roster node satisfying the caps — was
/// realm-blind: for a P3 bare-point entity it degenerated to "the lowest live NodeId", whose shard
/// then rightly REFUSED the foreign-frame pose forever (the audit's HR3 critical).
///
/// ★ CORRECTED by F7-1 (ruling PH60; the step 1 plan's §3.90 item 8): the flushed pose is VERBATIM in the source
/// realm's frame only where the thing goes UP into the parent. Where it goes DOWN into a child, the source subtracts
/// the child's placement and ships the pose in the CHILD's frame (`stub::conversion::flush_pose_for_dest`'s two
/// cases), so the target is the destination's owner (RUN: a walker that leaves System 7 for the planet is re-homed
/// into the planet). Either way the target is the owner of the lower realm of the crossing.
///
/// `pose_realm_owner` is resolved by the caller from the directory head of the pose's frame realm —
/// the SAME fenced source of truth every authority answer comes from (never a peer claim, never a
/// roster guess). `None` (no stashed pose / a frame with no single realm owner / no live record) ⇒
/// the saga stays PARKED (honest RED, never a forced re-home a receiver must refuse); the next scan
/// fire re-resolves, so a demand-respawned realm is picked up as soon as its head lands. The
/// capability match stays: a roster profile that cannot satisfy the subject's caps refuses (HR3 —
/// a capability match, never a shard-kind test); a node absent from the static roster (a
/// demand-spawned shard) carries the strongest capability statement available — it already hosts
/// the realm the pose lives in — so it is accepted. Bitwise `&` (HR5).
pub(crate) fn select_rehome_target(
    req: &CapRequest,
    pose_realm_owner: Option<NodeId>,
    roster: &BTreeMap<NodeId, ShardProfile>,
    deaths: &Deaths<'_>,
) -> Option<NodeId> {
    let node = pose_realm_owner?;
    // ★ F8-1 (ruling PH59; §3.89 item 3): a node latched dead is never a target (the latch, never a pulse). ★ F8-14c
    // (ruling PH83; §3.117 item 3 (d)): nor is a node whose process ended.
    let alive = !deaths.dead(node);
    let capable = roster.get(&node).is_none_or(|p| p.satisfies(req));
    (alive & capable).then_some(node)
}

/// D-37 Slice 3: a DETERMINISTIC, replay-stable `TransferId` for an orchestrator-minted STANDING re-home.
/// FNV-1a over the postcard bytes of `(subject, prev_fence)` into the low 120 bits, tagged with a fixed
/// high byte (`0x37`, the D-37 namespace) so it can NEVER collide with a client/gateway-assigned
/// `TransferId` (those are minted small + sequential in the connection plane, never with this tag). Pure +
/// branchless (HR5: no rng, no default hasher — the byte-identical seed-replay canary forbids both); the
/// same orphan + fence always derives the same id, so a re-attempt after a lost RAM enqueue is idempotent.
/// One orphan has at most one standing re-home per fence (the index of the live hand-overs dedups), so per-`(subject, fence)`
/// uniqueness suffices. ★ F8-16c (rule B-11): a second silence of a living holder marks the thing again under the same id. Slice 3f-D (L2 DRY): the FNV body is the shared [`namespaced_transfer_id`]
/// primitive; only the `0x37` tag + the 2-arg seed are re-home's own.
pub(crate) fn rehome_transfer_id(subject: DirectoryKey, prev_fence: Fence) -> TransferId {
    let seed = postcard::to_allocvec(&(subject, prev_fence)).expect("encode rehome id seed");
    namespaced_transfer_id(0x37, &seed)
}

/// D-37 Slice 3: build the `SagaCtx` for a STANDING re-home. REAL fields carry the recovery: `subject`
/// (the orphan), `expected_fence = prev_fence` (Slice-4's `ReHomeCommit` CAS expectation, `fence+1`),
/// `source = dead_owner` (the `ReHome` envelope's provenance), `dest = target` (the selected live shard),
/// `class = Durable` (a standing re-home is always a durable per-key recovery — transient batches live and
/// die in one realm, never standing-re-homed). PLACEHOLDER fields — the `ReHome` envelope carries NO
/// session/realm and the Slice-4 adopt sources the entity's session/realm/pose from the RealmId-keyed
/// checkpoint reload (D-6/P7), NOT this ctx — so `session`/`from_realm` are NEVER read by the re-home path;
/// they are derived from the entity for replay-determinism + the shared WAL snapshot shape.
///
/// `to_realm` CAVEAT: `build_rehome` ships the flushed pose VERBATIM (the RECEIVER places it —
/// `place_arriving_pose`; the old rebind consumer is deleted, D-PLACE-1), so `to_realm` matters WHEN a
/// pose is present. This standing-reaper path is safe because it ALWAYS parks with `flushed_pose: None`
/// (a pre-flush death has no recoverable pose — see `process_rehome_starts`), so the entity-derived
/// placeholder stays inert. WHEN Slice-4/P7 sources a REAL pose from the RealmId-keyed checkpoint, it
/// MUST supply the true destination realm here (not the `System(entity)` placeholder) or the receiver
/// will place the pose against the wrong realm.
pub(crate) fn rehome_ctx(
    subject: DirectoryKey,
    prev_fence: Fence,
    dead_owner: NodeId,
    target: NodeId,
) -> SagaCtx {
    // Slice 3 only re-homes Entity keys (the reaper leaves Realm/Ship for Slice 4), so this is always Some.
    let entity = subject
        .transfer_subject_entity()
        .expect("a standing re-home subject is an Entity key")
        .0;
    SagaCtx {
        transfer: rehome_transfer_id(subject, prev_fence),
        // PLACEHOLDERS (never read by the re-home — see the doc above): entity-derived for determinism.
        session: SessionId(entity),
        from_realm: RealmId::System(entity as u64),
        to_realm: RealmId::System(entity as u64),
        // REAL recovery fields.
        subject,
        expected_fence: prev_fence,
        source: dead_owner,
        dest: target,
        class: vd_core::entity_kind::DurabilityClass::Durable,
        needs_provision: false,
        // `None`: a ★DEAD wire field either way (its consumer is deleted, D-PLACE-1/D-WIRE-1) — and the
        // standing reaper ALWAYS parks with `flushed_pose: None` (a pre-flush death has no recoverable
        // pose — see the `to_realm` CAVEAT above), so nothing downstream could even reach a pose here.
        to_parent: None,
        exterior: false,
    }
}

/// D-37 Slice 3: drain the standing re-home queue the reaper filled THIS sweep (a same-tick within-barrier
/// hand-off) and ARM each through the ONE machinery. The parked saga names NO forward target (Stage-C
/// fix of the realm-blind pick): a pre-flush death has no recoverable pose, so no node in the world can
/// be named as placeable — the park records the DEAD OWNER (truthful: authority stays at the corpse)
/// and the Slice-4 adopt, which arrives WITH the checkpoint pose, must select its target pose-aware
/// (`select_rehome_target` over the pose realm's live directory owner) at adopt time, never earlier.
/// The saga ARMS via
/// `saga::start_rehome` and PARKS in `ReHoming` (CONSERVATIVE Slice-3 split: no `ReHomeCommit`, no adopt —
/// authority stays at the dead owner because a pre-flush death has no recoverable pose until the
/// RealmId-keyed redb lands, D-6/P7/Slice 4). `run_to_quiescence` + `commit_result` PERSIST the parked saga
/// (durable across kill-9; on reboot it rehydrates, and it keeps the reaper off its key). Runs
/// inside the D-6 group-commit barrier right after the reaper, so the armed saga is durable the
/// SAME tick. NO fabricated pose (HR1: the dead owner's store is sealed; `flushed_pose: None`).
///
/// ★ THE MARK LOCKS NOTHING (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-11). It took the lock of its key, so that
/// the next sweep skipped it. But the reaper cannot tell a dead computer from one whose cable is out, and behind the heal the
/// lock stood for good: no crossing of the player started any more, and a log-out could not remove the body. Now the index of
/// the live hand-overs keeps "one mark for each key" ([`LiveSagas::owns`](super::LiveSagas::owns), which the reaper asks), the
/// player's own hand-overs and its log-out go on beside the mark, and the mark goes at its next deadline
/// ([`mark_event`](super::mark_event)). A commit of P7's re-home needs no lock either: it is the directory's compare and swap at
/// `prev_fence`, and it loses where the player moved on.
///
/// **Example.** The cable of System 7's computer is out for eight seconds. Behind the heal a pilot of System 7 flies into the
/// galaxy. Before, they could never leave System 7 again.
pub(crate) fn process_rehome_starts(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    outbox: &mut OutboundBox,
    epoch: EpochId,
    now: UniverseTick,
) {
    for PendingReHome {
        subject,
        dead_owner,
        prev_fence,
    } in std::mem::take(&mut runtime.pending_rehome)
    {
        // The park's target IS the dead owner — the only truthful value while no pose exists (see
        // the fn doc). Slice 4 re-selects pose-aware; committing any live node here would be the
        // realm-blind pick the Stage-C audit condemned, deferred one slice.
        let target = dead_owner;
        let transfer = rehome_transfer_id(subject, prev_fence);
        let ctx = rehome_ctx(subject, prev_fence, dead_owner, target);
        let (state, actions) = saga::start_rehome(target, prev_fence);
        runtime.sagas.insert(
            transfer,
            LiveSaga {
                ctx,
                state,
                // Nothing reads this slot while the saga is parked, so `dead_owner` is an inert provenance
                // placeholder. ★ THE ADOPT READS IT (F4, ruling PH50): a re-home sends its thing's head to the gateway
                // of the session, so Slice 4 puts that gateway here before the saga leaves the park.
                gateway: dead_owner,
                since: now,
                flushed_pose: None, // HR1: the dead owner's store is sealed; the adopt pose is owed Slice 4
                flushed_state: Vec::new(),
                dead_observed_since: None,
                adopt: None,
                opened: now,
                no_copy: NoCopyRun::default(),
            },
        );
        // Parks immediately (start_rehome emits no actions); run_to_quiescence + commit_result PERSIST the
        // ReHoming snapshot so the armed re-home survives an orchestrator kill-9 (rehydrates parked).
        let (final_state, tombstone, rejected, batch_gos) = run_to_quiescence(
            &ctx,
            dead_owner,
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
            transfer,
            final_state,
            tombstone,
            rejected,
            batch_gos,
            now,
        );
    }
}
