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
    LiveSaga, LivenessTracker, NoCopyRun, PendingReHome, SagaRuntimeRes, commit_result,
    dead_budget_elapsed, run_to_quiescence,
};
use std::collections::BTreeMap;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{EpochId, Fence, NodeId, SessionId, TransferId, UniverseTick};
use vd_sim::capability::{CapRequest, ShardProfile};
use vd_sim::directory::DirectoryCore;
use vd_sim::io::MsgClass;
use vd_sim::runtime::OutboundBox;
use vd_sim::saga::{self, BatchHandoffPhase, SagaCtx, SagaEvent, SagaState, SagaTuning};
use vd_wire::intershard::{
    InterShardFlow, RE_HOME_STEP, ReHomeCmd, ReHomeState, namespaced_transfer_id,
};
use vd_wire::seams::directory::DirectoryKey;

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
/// - `AwaitAdopt`: only once the dest's `BatchAdopted` is latched (CA-1 S3/S4, below).
/// - ★ D2b (slice 2; ruling PH48; the step 1 plan's §3.60 item 3 and §3.61) `PromoteAlone`: always. The saga
///   resolved the dead source once and promotes the dest alone; a dead source there gives a timeout (the
///   promote again), never a second resolution. Example: System 7 died after the galaxy adopted its crate; each
///   later deadline sends the galaxy the promote again until the galaxy proves it, or until the galaxy dies.
/// - The other phases: never (the source's death resolves them). ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part
///   (d)): `KeepAtSource` too: the destination refused the batch and holds nothing of it.
pub(crate) fn dest_holds_the_batch(phase: BatchHandoffPhase, dest_adopted: bool) -> bool {
    match phase {
        BatchHandoffPhase::AwaitAdopt => dest_adopted,
        BatchHandoffPhase::PromoteAlone => true,
        BatchHandoffPhase::AwaitRelease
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

/// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): WHAT A DEADLINE OF A HAND-OVER READS ABOUT ONE PARTY.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PartyDeath {
    /// The party is not latched dead: no evidence, a run short of `n`, or an inbound that cleared it.
    Alive,
    /// The party is latched dead, but its abort budget or D-3's reassign horizon of its death has not passed.
    Waiting,
    /// The party is latched dead, past both its budget and the horizon: a dead-shard rule acts.
    Past,
}

/// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): THE ONE READING OF A PARTY'S DEATH at a hand-over's deadline,
/// for every dead-shard rule, whatever the thing and the realms. The death is the LATCH (never a pulse), and a rule acts
/// only where BOTH terms passed: the abort `budget` from the first deadline that saw the death (the anchor, kept by
/// [`dead_budget_elapsed`]; D-37's cell 1 passes 0), and D-3's reassign `horizon` from the death's first notice
/// ([`LivenessTracker::past_reassign_horizon`]; 0 where the renewals are off). The anchor is touched only for a latched
/// party, as before. Bitwise `&` (HR5): both terms are always read.
///
/// **Example.** The galaxy's shard dies. Its first notice comes at tick 1 007, its latch at tick 1 031: the deadlines from
/// tick 1 032 read `Waiting`, and the first deadline after tick 1 147 reads `Past`.
fn party_death(
    liveness: &LivenessTracker,
    anchor: &mut Option<(NodeId, UniverseTick)>,
    node: NodeId,
    now: UniverseTick,
    budget: u64,
    horizon: u64,
) -> PartyDeath {
    if !liveness.is_latched_dead(node) {
        return PartyDeath::Alive;
    }
    let budget_passed = dead_budget_elapsed(anchor, node, now) >= budget;
    let horizon_passed = liveness.past_reassign_horizon(node, now, horizon);
    if budget_passed & horizon_passed {
        PartyDeath::Past
    } else {
        PartyDeath::Waiting
    }
}

#[allow(clippy::too_many_arguments)] // the dead-aware decision needs the full saga + liveness + roster context
pub(crate) fn rehome_event_for(
    state: &SagaState,
    ctx: &SagaCtx,
    liveness: &LivenessTracker,
    dead_observed_since: &mut Option<(NodeId, UniverseTick)>,
    tuning: &SagaTuning,
    now: UniverseTick,
    roster: &BTreeMap<NodeId, ShardProfile>,
    req: &CapRequest,
    subject_owner: Option<NodeId>,
    pose_realm_owner: Option<NodeId>,
    dest_adopted: bool,
    reassign_horizon: u64,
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
        SagaState::BatchHandoff { phase, .. } => {
            // CA-1 S3/S4 OVER-DISCARD SAFETY (retires the R-6d4-F2 tripwire). Once the dest has ADOPTED an
            // `AwaitAdopt` batch (`dest_adopted`, latched in the PRE-SCAN inbox pass), the DEST is the
            // holder-of-record: its fate decides, NOT the source's. So DEFER to the dest-death ladder for
            // that case and NEVER take the source-death resolution — because the AwaitAdopt re-solicit now
            // makes the source's death reachable in AwaitAdopt (it was inert before), and letting the source's
            // reading win would (a) over-discard a batch the dest holds when the dest is alive, and (b) WEDGE
            // forever when BOTH are dead (the source's arm returns a bare Timeout that the dest's reading can
            // never reach). Deferring restores the pre-CA-1-S3 terminal: dest alive → re-drive
            // (the drain advances the phase off the latched `BatchAdopted`, then the post-adopt self-promote
            // handles the dead source); dest dead → the budget-gated `DestUnreachable` abandon+tombstone
            // (admin-visible via `dest_unreachable_resolutions`). The source-death resolutions
            // (discard-if-never-adopted / self-promote-if-post-adopt) apply only when the dest is NOT the
            // holder — i.e. `!defer_to_dest`.
            // ★ D2b (slice 2; the step 1 plan's §3.61): `PromoteAlone` defers to the dest too
            // (`dest_holds_the_batch`), so the dead-source resolution counts once.
            let defer_to_dest = dest_holds_the_batch(*phase, dest_adopted);
            // ★ F8-1 (§3.89 item 3): a party's death is its latch, past the budget AND D-3's reassign horizon; the
            // source is never read while the dest holds the batch (reading it would re-anchor the budget and wedge).
            let source = if defer_to_dest {
                PartyDeath::Alive
            } else {
                // Keyed by ctx.source so a dest-dead-then-source-dead cause-switch re-anchors (does NOT
                // measure the source's restart-race budget from the dest's stale first-dead observation).
                party_death(
                    liveness,
                    dead_observed_since,
                    ctx.source,
                    now,
                    budget,
                    reassign_horizon,
                )
            };
            match source {
                PartyDeath::Past => {
                    *dead_observed_since = None;
                    match phase {
                        // PRE-adopt (`!defer_to_dest` ⇒ dest never adopted here): the dest never received
                        // the batch → discard-to-dest + count the source-crash loss. ★ F8-10 (§3.109 part (d)):
                        // `KeepAtSource` too: the destination refused the batch, so the dead source held the thing
                        // alone.
                        BatchHandoffPhase::AwaitAdopt | BatchHandoffPhase::KeepAtSource => {
                            SagaEvent::SourceUnreachablePreAdopt
                        }
                        // POST-adopt phase: the dest provably holds the batch → zero-loss self-promote.
                        _ => SagaEvent::SourceUnreachable,
                    }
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
                // healthy dest). Reached for a post-adopt dest-death AND (via `defer_to_dest`) for the
                // AwaitAdopt-adopted-then-dead double-crash: both abandon the source's retained copy + tombstone.
                PartyDeath::Alive => match party_death(
                    liveness,
                    dead_observed_since,
                    ctx.dest,
                    now,
                    budget,
                    reassign_horizon,
                ) {
                    PartyDeath::Past => SagaEvent::DestUnreachable,
                    // A cheap re-drive while the budget and the horizon accrue (a corpse won't ack).
                    PartyDeath::Waiting => SagaEvent::Timeout,
                    PartyDeath::Alive => {
                        *dead_observed_since = None; // neither latched dead (or deferring to a LIVE dest) → re-drive
                        SagaEvent::Timeout
                    }
                },
            }
        }
        // D-37 CELL 1: a POST-commit `Demoting` saga whose SOURCE is confirmed dead self-promotes the
        // already-committed live dest (the ordered Demote toward the corpse will never ack). NON-destructive
        // — the directory already committed authority to the dest — so the cheap redrive deadline, no
        // budget. A live-but-slow source only re-drives (record_ack clears the evidence before confirmation).
        // ★ F8-1 (§3.89 item 3): no budget (0), but D-3's reassign horizon: the dest takes the thing only when the dead
        // source has fenced its realm by D-3's own bound (before F8-1 it acted inside the pulse: N10's mechanism).
        SagaState::Demoting { .. } => match party_death(
            liveness,
            dead_observed_since,
            ctx.source,
            now,
            0,
            reassign_horizon,
        ) {
            PartyDeath::Past => {
                *dead_observed_since = None;
                SagaEvent::SourceUnreachable
            }
            PartyDeath::Waiting => SagaEvent::Timeout,
            PartyDeath::Alive => {
                *dead_observed_since = None;
                SagaEvent::Timeout
            }
        },
        // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A (c)): a re-home of a run of "no copy" answers that
        // waits for its first destination's answer to the order to demote reads that destination's death as D-37's cell
        // 1 reads a dead source in `Demoting`: no budget, D-3's reassign horizon. Past it the dead shard has paused its
        // realm by D-3's own bound (F8-3), so no copy there steps, and the target adopts (`DestUnreachable`). A live
        // destination only re-drives the order.
        SagaState::ReHomeDemoting { .. } => match party_death(
            liveness,
            dead_observed_since,
            ctx.dest,
            now,
            0,
            reassign_horizon,
        ) {
            PartyDeath::Past => {
                *dead_observed_since = None;
                SagaEvent::DestUnreachable
            }
            PartyDeath::Waiting => SagaEvent::Timeout,
            PartyDeath::Alive => {
                *dead_observed_since = None;
                SagaEvent::Timeout
            }
        },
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
        SagaState::Promoting { .. } => match subject_owner {
            // ★ F7-7, (uuuuu)'s CURE (ruling PH72; the step 1 plan's §3.102 item 3 (c)): NO RECORD, NO OWNER, so no death
            // to read. While a hand-over names a key no reaper revokes it (F8-2), so the record of a durable thing goes
            // only by its holder's own revoke (a log-out), and F6-2's rule ends the hand-over when the session's head
            // goes too. Before F7-7 the scan read the dead first destination here, re-homed toward the realm of the
            // flushed place, and the commit lost (`Aborted { CasLost }`).
            None => {
                *dead_observed_since = None;
                SagaEvent::Timeout
            }
            Some(owner) => match party_death(
                liveness,
                dead_observed_since,
                // Keyed by the owner (the committed dead dest); a Promoting saga only ever times this
                // one participant, but the keyed anchor keeps the budget honest if the owner ever changes.
                owner,
                now,
                budget,
                reassign_horizon,
            ) {
                PartyDeath::Past => {
                    match select_rehome_target(req, pose_realm_owner, roster, liveness) {
                        Some(target) => SagaEvent::ReHomeTo { target },
                        None => SagaEvent::Timeout, // no capable live target → stay parked
                    }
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
    liveness: &LivenessTracker,
) -> Option<NodeId> {
    let node = pose_realm_owner?;
    // ★ F8-1 (ruling PH59; §3.89 item 3): a node latched dead is never a target (the latch, never a pulse).
    let alive = !liveness.is_latched_dead(node);
    let capable = roster.get(&node).is_none_or(|p| p.satisfies(req));
    (alive & capable).then_some(node)
}

/// D-37 Slice 3: a DETERMINISTIC, replay-stable `TransferId` for an orchestrator-minted STANDING re-home.
/// FNV-1a over the postcard bytes of `(subject, prev_fence)` into the low 120 bits, tagged with a fixed
/// high byte (`0x37`, the D-37 namespace) so it can NEVER collide with a client/gateway-assigned
/// `TransferId` (those are minted small + sequential in the connection plane, never with this tag). Pure +
/// branchless (HR5: no rng, no default hasher — the byte-identical seed-replay canary forbids both); the
/// same orphan + fence always derives the same id, so a re-attempt after a lost RAM enqueue is idempotent.
/// One orphan re-homes at most once per fence (the `in_transfer` lock dedups), so per-`(subject, fence)`
/// uniqueness suffices. Slice 3f-D (L2 DRY): the FNV body is the shared [`namespaced_transfer_id`]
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
/// `lock_transfer` makes the armed saga the SOLE owner of
/// the key's transfer lifecycle (so the next reaper sweep SKIPS it via the `in_transfer` gate — no
/// re-detection churn); `false` = already locked → skip (one key → one re-home saga). The saga ARMS via
/// `saga::start_rehome` and PARKS in `ReHoming` (CONSERVATIVE Slice-3 split: no `ReHomeCommit`, no adopt —
/// authority stays at the dead owner because a pre-flush death has no recoverable pose until the
/// RealmId-keyed redb lands, D-6/P7/Slice 4). `run_to_quiescence` + `commit_result` PERSIST the parked saga
/// (durable across kill-9; on reboot it rehydrates and the locked record keeps the reaper off it). Runs
/// inside the D-6 group-commit barrier right after the reaper, so the lock + the armed saga are durable the
/// SAME tick. NO fabricated pose (HR1: the dead owner's store is sealed; `flushed_pose: None`).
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
        if !dir.lock_transfer(subject, transfer) {
            continue; // already locked (a concurrent arm / a prior sweep's saga) → one key, one re-home
        }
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
        let (final_state, tombstone, rejected, batch_gos, _won_inside) = run_to_quiescence(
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
